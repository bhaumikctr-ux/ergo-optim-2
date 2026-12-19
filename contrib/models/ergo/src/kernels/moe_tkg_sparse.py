# SPDX-License-Identifier: Apache-2.0
"""Exact ReLU^2 Zero-Tile-Skipping Decode Kernel & Load-Time Neuron Permutation for Ergo.

Unlike SwiGLU/GeGLU MoE models (0% exact zeros), Amazon Ergo uses ungated
``ReLU^2`` (``max(0, x W_up)^2``), which produces substantial exact zeros in
the intermediate activation vector ``h`` during decode (``T <= 32``).

This module provides two 100% mathematically exact (zero-approximation)
optimizations:
  1. **Load-Time Neuron Co-Activation Permutation**
     (``compute_neuron_coactivation_permutation``, ``apply_neuron_coactivation_permutation``):
     Permutes columns of ``up_weight`` / ``up_scale`` and the identical rows of
     ``down_weight`` per expert so co-firing neurons cluster into the same
     ``P=128`` tiles and inactive tiles become 100% exact zeros. Mathematically
     an exact identity (``(x P) (P^T W_down) == x W_down``).
  2. **LNC=2 Dynamic Zero-Tile-Skipping NKI Down-Projection Kernel**
     (``ergo_moe_tkg_relu2_sparse_down_kernel``):
     Uses ``nl.fori_loop(0, active_tile_count, ...)`` with hardware-DGE indirect
     indexing (``scalar_offset=cur_tile, indirect_dim=0``) to skip HBM DMA loads
     and Tensor-Engine matmuls for every ``P=128`` neuron tile whose ``ReLU^2``
     activations are identically zero across the batch.

Hardware guardrails (Trn2 / NeuronCore-v3):
* Standalone ``nki`` / ``nki.language`` / ``nki.isa`` only.
* Strictly Trn2-valid instructions (no Trn3-only instructions).
* FP8 ``down_weight`` viewed as ``nl.float8_e4m3`` (SA-2 untouched).
"""

from __future__ import annotations

import json
import pathlib
from typing import Sequence

import nki
import nki.isa as nisa
import nki.language as nl
import torch

P = 128


def compute_neuron_coactivation_permutation(
    activations: torch.Tensor,
    tile_size: int = P,
) -> list[int]:
    """Order ``I`` expert neurons so frequently co-firing neurons cluster into
    the same ``tile_size``-wide tiles, maximizing all-zero tiles at decode.

    Args:
        activations: ``[N_samples, I]`` calibration post-ReLU^2 activations.
        tile_size: Hardware partition tile width (128 on Trn2).

    Returns:
        Bijection ``perm`` of length ``I`` (``new_col -> orig_neuron``).
    """
    if activations.dim() != 2:
        raise ValueError(f"Expected 2D [N, I] activations, got {tuple(activations.shape)}")
    I = activations.shape[1]
    nz = (activations > 0).float()  # [N, I]
    freq = nz.mean(dim=0)  # [I]
    # Separate strictly-dead neurons (freq == 0) into trailing tiles so they
    # never dilute active tiles, then cluster active neurons by co-activation.
    active_ids = [i for i in range(I) if float(freq[i]) > 0.0]
    dead_ids = [i for i in range(I) if float(freq[i]) == 0.0]
    remaining = set(active_ids)
    sorted_by_freq = sorted(active_ids, key=lambda i: (-float(freq[i]), i))
    perm: list[int] = []
    co = nz.t() @ nz  # [I, I]
    while remaining:
        seed = next(i for i in sorted_by_freq if i in remaining)
        remaining.remove(seed)
        tile = [seed]
        if remaining and tile_size > 1:
            rem_list = sorted(remaining)
            rem_t = torch.tensor(rem_list, dtype=torch.long, device=co.device)
            # Break co-activation ties by marginal frequency
            scores = co[seed, rem_t] + 1e-3 * freq[rem_t]
            take = min(tile_size - 1, len(rem_list))
            top_idx = torch.topk(scores, k=take, largest=True).indices.tolist()
            for idx in top_idx:
                nid = rem_list[idx]
                remaining.remove(nid)
                tile.append(nid)
        perm.extend(tile)
    perm.extend(dead_ids)
    return perm


def apply_neuron_coactivation_permutation(
    up_weight: torch.Tensor,
    up_scale: torch.Tensor,
    down_weight: torch.Tensor,
    perm: Sequence[int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply an exact neuron permutation ``perm`` to one expert's weights:
      * ``up_weight``: ``[H, I]`` -> ``[:, perm]``
      * ``up_scale``: ``[I]`` -> ``[perm]``
      * ``down_weight``: ``[I, H]`` -> ``[perm, :]``
    """
    I = up_weight.shape[1]
    p = [int(x) for x in perm]
    if len(p) != I or sorted(p) != list(range(I)):
        raise ValueError(f"Invalid neuron permutation of len {len(p)} for I={I}")
    idx = torch.tensor(p, dtype=torch.long, device=up_weight.device)
    return (
        up_weight.index_select(1, idx).contiguous(),
        up_scale.index_select(0, idx).contiguous(),
        down_weight.index_select(0, idx).contiguous(),
    )


def load_neuron_permutations(path: str | pathlib.Path, num_local: int, I: int) -> list[list[int]]:
    raw = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list) or len(raw) != num_local:
        raise ValueError(f"Expected list of {num_local} permutations in {path}")
    for p in raw:
        if len(p) != I or sorted(p) != list(range(I)):
            raise ValueError(f"Invalid permutation in {path} for I={I}")
    return raw


def compact_active_relu2_tiles(
    h_relu2: torch.Tensor,
    tile_size: int = P,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Identify all ``tile_size``-wide neuron tiles with at least one non-zero
    activation across ``T`` tokens.

    Args:
        h_relu2: bf16 ``[T, I]`` post-ReLU^2 activations (``I % tile_size == 0``).

    Returns:
        ``(h_tiled [IT, T, P], active_tile_ids [1, IT, 1] int32, active_count [1, 1] int32)``.
    """
    T, I = h_relu2.shape
    assert I % tile_size == 0
    IT = I // tile_size
    h_tiled = h_relu2.view(T, IT, tile_size).permute(1, 0, 2).contiguous()  # [IT, T, P]
    active = (h_tiled != 0).any(dim=(1, 2))  # [IT]
    key = (~active).to(torch.int32) * IT + torch.arange(IT, dtype=torch.int32, device=h_relu2.device)
    active_ids = torch.argsort(key).to(torch.int32).view(1, IT, 1)
    active_count = active.sum().to(torch.int32).view(1, 1)
    return h_tiled, active_ids, active_count


@nki.jit(mode="trace")
def ergo_moe_tkg_relu2_sparse_down_kernel(
    h_tiled,
    down_weight_tiled,
    active_tile_ids,
    active_tile_count,
):
    """Exact LNC=2 ReLU^2 zero-tile-skipping down-projection kernel (``T <= 128``).

    Splits output ``H`` across the 2 physical cores (``Hh = H // n_shards``) and
    executes ``nl.fori_loop(0, active_tile_count, ...)`` so all-zero ``P=128``
    neuron tiles incur ZERO HBM DMA traffic and ZERO Tensor-Engine compute.

    Args:
        h_tiled: bf16 ``[IT, T, P]`` post-ReLU^2 tiled activations.
        down_weight_tiled: fp8/bf16 ``[IT, P, H]`` expert down-projection weights.
        active_tile_ids: int32 ``[1, IT, 1]`` active tile indices compacted first.
        active_tile_count: int32 ``[1, 1]`` number of non-zero tiles (0..IT).

    Returns:
        fp32 ``[T, H]`` exact down-projection output ``h @ down_weight``.
    """
    IT, T, p_dim = h_tiled.shape
    _, _, H = down_weight_tiled.shape
    s = nl.program_id(axis=0)
    n_shards = nl.num_programs(axes=0)
    assert p_dim == P and 1 <= T <= P
    assert H % n_shards == 0
    Hh = H // n_shards
    tile_c = 512 if (Hh % 512 == 0) else P
    assert Hh % tile_c == 0
    num_ct = Hh // tile_c
    col_off = s * Hh

    dn_w = (
        down_weight_tiled.view(nl.float8_e4m3)
        if down_weight_tiled.dtype == nl.float8_e4m3fn
        else down_weight_tiled
    )
    out = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.shared_hbm)

    ids_sb = nl.ndarray((1, IT, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ids_sb, src=active_tile_ids)
    cnt_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cnt_sb, src=active_tile_count)
    cnt = nisa.register_alloc()
    nisa.register_load(cnt, cnt_sb[0:1, 0:1])
    cur = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)

    ident = nl.shared_identity_matrix(T, dtype=h_tiled.dtype)
    TS = ((T + 1) // 2) * 2

    y_acc = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(y_acc, value=0.0)
    h_tile = nl.ndarray((T, P), dtype=h_tiled.dtype, buffer=nl.sbuf)
    h_t = nl.ndarray((P, T), dtype=h_tiled.dtype, buffer=nl.sbuf)
    w_tile = nl.ndarray((P, tile_c), dtype=dn_w.dtype, buffer=nl.sbuf)
    partial_sb = nl.ndarray((T, tile_c), dtype=nl.float32, buffer=nl.sbuf)
    zero_ps = nl.ndarray((T, tile_c), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(zero_ps, value=0.0)

    def body(i):
        nisa.tensor_copy(dst=cur, src=ids_sb.select(1, i))
        # Load ONLY the active tile's [T, P] activations
        nisa.dma_copy(
            dst=h_tile,
            src=h_tiled.ap(
                pattern=[[P, T], [1, P]],
                offset=0,
                scalar_offset=cur,
                indirect_dim=0,
            ),
        )
        # Allocate only 2 PSUM banks inside nl.fori_loop (1 for transpose, 1 reused
        # across column tiles via SBUF->PSUM zero reset) so Trn2's 8 PSUM banks are
        # never exhausted for any T <= 128 or H.
        tp = nl.ndarray((P, TS), dtype=h_tiled.dtype, buffer=nl.psum)
        nisa.nc_matmul(dst=tp[0:P, 0:T], stationary=h_tile, moving=ident, is_transpose=True)
        nisa.tensor_copy(dst=h_t, src=tp[0:P, 0:T])

        ps = nl.ndarray((T, tile_c), dtype=nl.float32, buffer=nl.psum)
        # Load ONLY the active tile's down_weight columns for core s
        for c_idx in range(num_ct):
            c0 = col_off + c_idx * tile_c
            nisa.dma_copy(
                dst=w_tile,
                src=dn_w.ap(
                    pattern=[[H, P], [1, tile_c]],
                    offset=c0,
                    scalar_offset=cur,
                    indirect_dim=0,
                ),
            )
            if c_idx > 0:
                nisa.tensor_copy(dst=ps, src=zero_ps)
            nisa.nc_matmul(dst=ps, stationary=h_t, moving=w_tile)
            nisa.tensor_copy(dst=partial_sb, src=ps)
            nisa.tensor_tensor(
                dst=y_acc[0:T, c_idx * tile_c : (c_idx + 1) * tile_c],
                data1=y_acc[0:T, c_idx * tile_c : (c_idx + 1) * tile_c],
                data2=partial_sb,
                op=nl.add,
            )

    nl.fori_loop(0, cnt, body)
    nisa.dma_copy(dst=out[0:T, col_off : col_off + Hh], src=y_acc)
    if n_shards > 1:
        nisa.core_barrier(out, (0, 1))
    return out


def relu2_sparse_expert_ffn_reference(
    x: torch.Tensor,
    up_weight: torch.Tensor,
    up_scale: torch.Tensor,
    down_weight: torch.Tensor,
    down_scale: torch.Tensor,
    expert_norm: torch.Tensor,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, float]:
    """Exact PyTorch reference that skips all-zero P=128 tiles and returns
    ``(out_fp32 [T, H], skipped_tile_fraction)``."""
    h = torch.relu((x @ up_weight.to(x.dtype)).float() * up_scale).square().to(x.dtype)
    T, I = h.shape
    H = down_weight.shape[1]
    IT = I // P
    h_tiled, active_ids, active_cnt = compact_active_relu2_tiles(h, tile_size=P)
    cnt = int(active_cnt.item())
    skipped_frac = 1.0 - (cnt / float(max(1, IT)))
    dn_tiled = down_weight.to(x.dtype).view(IT, P, H)
    y = torch.zeros(T, H, dtype=torch.float32, device=x.device)
    for i in range(cnt):
        tid = int(active_ids[0, i, 0].item())
        y = y + (h_tiled[tid] @ dn_tiled[tid]).float()
    y = y * down_scale
    y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps) * expert_norm
    return y, skipped_frac
