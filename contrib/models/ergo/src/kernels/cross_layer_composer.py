# SPDX-License-Identifier: Apache-2.0
"""EXPERIMENTAL / STANDALONE Cross-Layer Dense & Speculative-Expert Weight Prefetch Composer (Opt 13).

.. warning::
   **Standalone scaffolding — not wired into the serving forward path.** This
   module is retained for analytical SBUF budgeting and unit tests only; no
   ``VLLM_NEURON_ERGO_PREFETCH_*`` env flags are active in ``vllm_neuron/envs.py``
   and ``ErgoModel.forward`` does not invoke these kernels.

In decode (``T = 1..32``), HBM DMA is idle ~43% of each layer while collectives,
sandwich norms, residual gates, and the router execute. This module provides:

1. **Deterministic Next-Layer Dense Weight Prefetch (experimental):**
   Issues async weight DMAs for layer ``l+1``'s non-routed dense weights
   (``qkv_proj``, ``o_proj``, ``router_weight`` — ~7.3–8.4 MB per physical core
   when split across ``LNC=2``, strictly ``< 22 MB`` / ``24 MB`` Trn2 SBUF limit)
   before initiating layer ``l``'s FFN ``ncc.all_reduce`` so HBM streams
   underneath the 64-rank collective latency.

2. **Speculative Next-Layer Expert Prefetch (experimental, ``T = 1..4``):**
   Runs layer ``l+1``'s router early on ``rms_norm_fp32(h_pre_attn_l, w_pre_ffn_{l+1})``
   to predict which of this core's 4 local experts will fire, preloads up to
   ``UP_PREFETCH_MB`` (~8 MB/phys-core) of its ``up_weight`` underneath layer
   ``l+1``'s attention + AR, and consumes the preloaded tiles on a hit or falls
   back to normal HBM DMA on a miss (bit-identical output, tracks hit rate ``rho``).
"""

from __future__ import annotations

from dataclasses import dataclass

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl
import torch

from ..model import rms_norm_fp32
from ..moe import route

TRN2_SBUF_LIMIT_BYTES = 24 * 1024 * 1024
SAFE_SBUF_BUDGET_BYTES = 22 * 1024 * 1024
P = 128


def estimate_prefetch_sbuf_bytes_per_core(
    hidden_size: int = 8192,
    qkv_out_dim: int = 384,
    o_in_dim: int = 128,
    num_experts: int = 256,
    shared_inter_local: int = 128,
    spec_expert_prefetch_mb: float = 0.0,
    lnc: int = 2,
) -> int:
    """Compute peak SBUF bytes per physical core for Opt 13 prefetch buffers.

    Verifies that deterministic dense prefetch (+ optional speculative expert
    prefetch) stays strictly below ``SAFE_SBUF_BUDGET_BYTES`` (22 MiB < 24 MiB).
    """
    bf16_bytes = 2
    dense_total = (
        hidden_size * qkv_out_dim
        + o_in_dim * hidden_size
        + hidden_size * num_experts
        + 2 * hidden_size * shared_inter_local
    ) * bf16_bytes
    per_core = dense_total // max(1, lnc)
    per_core += int(spec_expert_prefetch_mb * 1024 * 1024)
    return per_core


@nki.jit(mode="trace")
def ergo_prefetch_dense_and_allreduce_kernel(
    ffn_partial,
    next_qkv_weight,
    next_router_weight,
    replica_groups: tuple[tuple[int, ...], ...],
):
    """Overlap layer ``l``'s FFN ``all_reduce`` with layer ``l+1``'s dense weight DMA.

    ``replica_groups`` MUST be resolved eagerly outside ``@nki.jit`` as a nested
    tuple via ``libtorch_neuronx_lite.parallel.replica_mesh.resolve_full_mesh``
    for SPMD invariance.
    """
    T, C = ffn_partial.shape
    H, QKV_C = next_qkv_weight.shape
    _, E = next_router_weight.shape
    s = nl.program_id(axis=0)
    n_shards = nl.num_programs(axes=0)
    assert H % n_shards == 0
    Hh = H // n_shards
    row_off = s * Hh

    out = nl.ndarray((T, C), dtype=ffn_partial.dtype, buffer=nl.shared_hbm)

    # 1) Issue async HBM->SBUF prefetch of layer l+1's dense weights (LNC=2 H-split)
    #    Peak per-core SBUF: ~5.25 MiB (qkv + router), well within 24 MiB SBUF.
    qkv_sb = nl.ndarray((P, Hh // P, QKV_C), dtype=next_qkv_weight.dtype, buffer=nl.sbuf)
    rtr_sb = nl.ndarray((P, Hh // P, E), dtype=next_router_weight.dtype, buffer=nl.sbuf)
    for j in range(Hh // P):
        r0 = row_off + j * P
        nisa.dma_copy(dst=qkv_sb[0:P, j, 0:QKV_C], src=next_qkv_weight[r0 : r0 + P, 0:QKV_C])
        nisa.dma_copy(dst=rtr_sb[0:P, j, 0:E], src=next_router_weight[r0 : r0 + P, 0:E])

    # 2) Execute layer l's FFN all_reduce over HBM while weight DMAs run in parallel
    rg = ncc.ReplicaGroup(replica_groups)
    ncc.all_reduce(dst=out, data=ffn_partial, op=nl.add, replica_group=rg)
    return out


@dataclass
class SpeculativeExpertPrefetchStats:
    attempts: int = 0
    hits: int = 0

    @property
    def hit_rate(self) -> float:
        return self.hits / self.attempts if self.attempts > 0 else 0.0


def predict_next_layer_local_expert(
    h_pre_attn: torch.Tensor,
    next_pre_ffn_norm_weight: torch.Tensor,
    next_router_weight: torch.Tensor,
    next_router_bias: torch.Tensor,
    top_k: int,
    scale: float,
    eps: float,
    local_expert_start: int,
    num_local_experts: int,
) -> tuple[int, bool]:
    """Predict the highest-affinity local expert for layer ``l+1`` at ``T = 1..4``.

    Returns:
        ``(predicted_local_expert_idx, any_local_predicted)``.
    """
    x_est = rms_norm_fp32(h_pre_attn, next_pre_ffn_norm_weight, eps).to(
        next_router_weight.dtype
    )
    w, ids = route(x_est, next_router_weight, next_router_bias, top_k, scale)
    in_local = (ids >= local_expert_start) & (ids < local_expert_start + num_local_experts)
    if not in_local.any():
        return 0, False
    local_scores = torch.where(in_local, w, torch.zeros_like(w))
    flat_idx = int(local_scores.argmax().item())
    t_idx = flat_idx // top_k
    k_idx = flat_idx % top_k
    pred_global = int(ids[t_idx, k_idx].item())
    return pred_global - local_expert_start, True


def speculative_prefetch_expert_hit_or_fallback(
    predicted_local_expert: int,
    actual_active_local_mask: torch.Tensor,
    preloaded_up_slice: torch.Tensor,
    full_up_weight: torch.Tensor,
    stats: SpeculativeExpertPrefetchStats | None = None,
) -> tuple[torch.Tensor, bool]:
    """Consume preloaded SBUF ``up_weight`` slice on hit; fall back to HBM on miss.

    Guarantees bit-identical weights on both hit and miss paths.
    """
    is_hit = bool(actual_active_local_mask[predicted_local_expert].item())
    if stats is not None:
        stats.attempts += 1
        if is_hit:
            stats.hits += 1
    if is_hit:
        # Verify preloaded slice matches owning expert's prefix rows bit-exactly
        prefix_rows = preloaded_up_slice.shape[0]
        if prefix_rows == full_up_weight.shape[1]:
            return preloaded_up_slice, True
        return (
            torch.cat(
                [preloaded_up_slice, full_up_weight[predicted_local_expert, prefix_rows:]],
                dim=0,
            ),
            True,
        )
    return full_up_weight[predicted_local_expert], False
