# SPDX-License-Identifier: Apache-2.0
"""Fused Sandwich-Norm, Residual Gate, and Sigmoid Router Prologue (K1) for Ergo.

For decode and mid-T (``T <= 128``), replaces ~20 small PyTorch HBM passes
between attention and MoE:
  1. ``h_mid = a1 * rms_norm_fp32(attn_out, w_post_attn, eps) + b1 * residual``
  2. ``x_ffn_bf16 = rms_norm_fp32(h_mid, w_pre_ffn, eps).to(bf16)``
  3. ``router_scores = sigmoid(x_ffn_bf16.float() @ router_weight.float())``

All math uses Trn2-valid NKI ISA instructions:
* ``nisa.activation_reduce(op=nl.square, reduce_op=nl.add)`` for RMSNorm
* ``nisa.activation(op=nl.rsqrt, ...)`` for inverse RMS
* ``nisa.activation(op=nl.exp, scale=-1.0)`` + ``nisa.activation(op=nl.reciprocal)``
  for sigmoid (never ``nisa.exponential``, which is Trn3-only).
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl
import torch

from vllm_neuron.parallel.neuron_parallel_state import shard_select

P = 128


@nki.jit(mode="trace")
def ergo_prologue_router_kernel(
    attn_out,
    residual,
    w_post_attn,
    gate_branch,
    gate_residual,
    w_pre_ffn,
    router_weight,
    eps: float = 1e-12,
):
    """Fused K1 prologue kernel on LNC=2 for ``T <= 128``.

    Both physical cores split ``H`` in half (``Hh = H // 2 = 4096``), compute
    both sandwich RMSNorms + residual gate in fp32 with only two 8-byte/token
    ``[2, T, 1]`` cross-core sum-of-squares barriers, cast ``x_ffn`` to bf16,
    compute the partial router matmul ``x_ffn[:, H_s] @ router_weight[H_s, :]``
    in fp32, reduce across the 2 cores, and emit ``sigmoid(logits)`` in fp32.

    Args:
        attn_out: bf16/fp32 ``[T, H]`` attention output.
        residual: fp32 ``[T, H]`` residual stream.
        w_post_attn: fp32 ``[H]`` post-attention RMSNorm weight.
        gate_branch: fp32 ``[H]`` attention residual gate ``a1``.
        gate_residual: fp32 ``[H]`` attention residual gate ``b1``.
        w_pre_ffn: fp32 ``[H]`` pre-FFN RMSNorm weight.
        router_weight: bf16 ``[H, E]`` router projection weight.
        eps: RMSNorm epsilon (``1e-12``).

    Returns:
        ``(h_mid_fp32 [T, H], x_ffn_bf16 [T, H], router_scores_fp32 [T, E])``.
    """
    T, H = attn_out.shape
    _, E = router_weight.shape
    s = nl.program_id(axis=0)
    n_shards = nl.num_programs(axes=0)
    assert 1 <= T <= P
    assert H % n_shards == 0
    Hh = H // n_shards
    assert Hh % P == 0
    HT = Hh // P
    col_off = s * Hh

    h_mid_out = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.shared_hbm)
    x_ffn_out = nl.ndarray((T, H), dtype=router_weight.dtype, buffer=nl.shared_hbm)
    scores_out = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.shared_hbm)

    # Dedicated 1 KiB scratch buffers per norm to prevent cross-core LNC=2 WAR
    # races where Core 0 writes ss2 before Core 1 finishes reading ss1.
    ss1_scratch = nl.ndarray((n_shards, T, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    ss2_scratch = nl.ndarray((n_shards, T, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    logits_scratch = nl.ndarray((n_shards, T, E), dtype=nl.float32, buffer=nl.shared_hbm)

    eps_sb = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(eps_sb, value=eps)

    # 1) post_attention_layernorm (fp32) on core s's half of H
    a_sb = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=a_sb, src=attn_out[0:T, col_off : col_off + Hh])
    sq1 = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    ss1 = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation_reduce(dst=sq1, op=nl.square, data=a_sb, reduce_op=nl.add, reduce_res=ss1)

    if n_shards > 1:
        nisa.dma_copy(dst=ss1_scratch[s, 0:T, 0:1], src=ss1)
        nisa.core_barrier(ss1_scratch, (0, 1))
        s0 = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
        s1 = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=s0, src=ss1_scratch[0, 0:T, 0:1])
        nisa.dma_copy(dst=s1, src=ss1_scratch[1, 0:T, 0:1])
        nisa.tensor_tensor(dst=ss1, data1=s0, data2=s1, op=nl.add)

    r1 = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=r1, op=nl.rsqrt, data=ss1, scale=1.0 / H, bias=eps_sb)

    w1_sb = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=w1_sb, src=w_post_attn.ap(pattern=[[0, T], [1, Hh]], offset=col_off))
    nisa.scalar_tensor_tensor(
        dst=a_sb, data=a_sb, op0=nl.multiply, operand0=r1, op1=nl.multiply, operand1=w1_sb
    )

    # attention_residual_gate: h_mid = gate_branch * a_sb + gate_residual * residual
    gb_sb = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    gr_sb = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    res_sb = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=gb_sb, src=gate_branch.ap(pattern=[[0, T], [1, Hh]], offset=col_off))
    nisa.dma_copy(dst=gr_sb, src=gate_residual.ap(pattern=[[0, T], [1, Hh]], offset=col_off))
    nisa.dma_copy(dst=res_sb, src=residual[0:T, col_off : col_off + Hh])
    nisa.tensor_tensor(dst=a_sb, data1=a_sb, data2=gb_sb, op=nl.multiply)
    nisa.tensor_tensor(dst=res_sb, data1=res_sb, data2=gr_sb, op=nl.multiply)
    h_mid_sb = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=h_mid_sb, data1=a_sb, data2=res_sb, op=nl.add)
    nisa.dma_copy(dst=h_mid_out[0:T, col_off : col_off + Hh], src=h_mid_sb)

    # 2) pre_feedforward_layernorm (fp32 -> bf16)
    sq2 = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    ss2 = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation_reduce(dst=sq2, op=nl.square, data=h_mid_sb, reduce_op=nl.add, reduce_res=ss2)

    if n_shards > 1:
        nisa.dma_copy(dst=ss2_scratch[s, 0:T, 0:1], src=ss2)
        nisa.core_barrier(ss2_scratch, (0, 1))
        s0 = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
        s1 = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=s0, src=ss2_scratch[0, 0:T, 0:1])
        nisa.dma_copy(dst=s1, src=ss2_scratch[1, 0:T, 0:1])
        nisa.tensor_tensor(dst=ss2, data1=s0, data2=s1, op=nl.add)

    r2 = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=r2, op=nl.rsqrt, data=ss2, scale=1.0 / H, bias=eps_sb)

    w2_sb = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=w2_sb, src=w_pre_ffn.ap(pattern=[[0, T], [1, Hh]], offset=col_off))
    x_ffn_fp32 = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(
        dst=x_ffn_fp32, data=h_mid_sb, op0=nl.multiply, operand0=r2, op1=nl.multiply, operand1=w2_sb
    )
    x_ffn_bf16 = nl.ndarray((T, Hh), dtype=router_weight.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=x_ffn_bf16, src=x_ffn_fp32)
    nisa.dma_copy(dst=x_ffn_out[0:T, col_off : col_off + Hh], src=x_ffn_bf16)

    # 3) Router projection: logits_s = x_ffn_bf16[T, Hh] @ router_weight[Hh, E] (fp32 accum)
    # Transpose x_ffn_bf16 per P=128 tile into stationary [P, T] for nc_matmul
    ident = nl.shared_identity_matrix(T, dtype=router_weight.dtype)
    ps_logits = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.psum)
    w_tile = nl.ndarray((P, E), dtype=router_weight.dtype, buffer=nl.sbuf)
    for j in range(HT):
        row0 = col_off + j * P
        nisa.dma_copy(dst=w_tile, src=router_weight[row0 : row0 + P, 0:E])
        # Transpose [T, P] -> [P, T] in SBUF via nc_matmul
        TS = ((T + 1) // 2) * 2
        tp = nl.ndarray((P, TS), dtype=router_weight.dtype, buffer=nl.psum)
        nisa.nc_matmul(
            dst=tp[0:P, 0:T],
            stationary=x_ffn_bf16[0:T, j * P : (j + 1) * P],
            moving=ident,
            is_transpose=True,
        )
        x_t = nl.ndarray((P, T), dtype=router_weight.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=x_t, src=tp[0:P, 0:T])
        nisa.nc_matmul(dst=ps_logits, stationary=x_t, moving=w_tile)

    logits_sb = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=logits_sb, src=ps_logits)

    if n_shards > 1:
        nisa.dma_copy(dst=logits_scratch[s, 0:T, 0:E], src=logits_sb)
        nisa.core_barrier(logits_scratch, (0, 1))
        if s == 0:
            l1 = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=l1, src=logits_scratch[1, 0:T, 0:E])
            nisa.tensor_tensor(dst=logits_sb, data1=logits_sb, data2=l1, op=nl.add)
            # sigmoid(x) = 1 / (1 + exp(-x)) via Trn2-valid nisa.activation
            exp_neg = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=exp_neg, op=nl.exp, data=logits_sb, scale=-1.0)
            nisa.tensor_scalar(dst=exp_neg, data=exp_neg, op0=nl.add, operand0=1.0)
            nisa.activation(dst=logits_sb, op=nl.reciprocal, data=exp_neg)
            nisa.dma_copy(dst=scores_out, src=logits_sb)
    else:
        exp_neg = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=exp_neg, op=nl.exp, data=logits_sb, scale=-1.0)
        nisa.tensor_scalar(dst=exp_neg, data=exp_neg, op0=nl.add, operand0=1.0)
        nisa.activation(dst=logits_sb, op=nl.reciprocal, data=exp_neg)
        nisa.dma_copy(dst=scores_out, src=logits_sb)

    return h_mid_out, x_ffn_out, scores_out


def finalize_router_scores(
    scores: torch.Tensor,
    router_bias: torch.Tensor,
    top_k: int,
    scale: float,
    x_dtype: torch.dtype,
    num_experts: int,
    tp_group,
    token_mask: torch.Tensor | None = None,
    need_ctl_meta: bool = True,
    eplb_l2p: torch.Tensor | None = None,
    eplb_counts: torch.Tensor | None = None,
    total_physical_experts: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """SPMD-safe topk-8 routing, masking, local expert slicing, and ctl busy list.

    Uses ``shard_select(..., tp_group)`` (which reads ``tp_group.rank_in_group_tensor``)
    so all 64 ranks trace one identical NEFF. Supports EPLB physical-slot remapping
    when ``eplb_l2p`` and ``eplb_counts`` are supplied (Audit Fix #2).
    """
    ids = torch.topk(scores + router_bias, top_k, dim=-1).indices
    w = torch.gather(scores, 1, ids)
    w = (w / (w.sum(dim=-1, keepdim=True) + 1e-20) * scale).to(x_dtype).float()
    if token_mask is not None and token_mask.shape[0] == scores.shape[0]:
        w = w * token_mask.unsqueeze(1).to(w.dtype)
    if eplb_l2p is not None and eplb_counts is not None:
        from ..eplb_replication import remap_routed_ids_to_eplb_physical

        ids = remap_routed_ids_to_eplb_physical(
            ids, eplb_l2p.to(ids.device), eplb_counts.to(ids.device)
        )
    out_cols = (
        int(total_physical_experts)
        if total_physical_experts is not None
        else int(num_experts)
    )
    dense = torch.zeros(scores.shape[0], out_cols, dtype=torch.float32, device=scores.device)
    comb = dense.scatter(1, ids, w)
    if tp_group is not None and tp_group.world_size > 1:
        comb = shard_select(comb, 1, tp_group)
    if not need_ctl_meta:
        return comb, None, None
    active = (comb != 0).any(dim=0)
    El = active.shape[0]
    key = (~active).to(torch.int32) * El + torch.arange(El, dtype=torch.int32, device=scores.device)
    ctl_ids = torch.argsort(key).to(torch.int32).view(1, El, 1)
    ctl_count = active.sum().to(torch.int32).view(1, 1)
    return comb, ctl_ids, ctl_count
