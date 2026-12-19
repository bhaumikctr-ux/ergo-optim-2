# SPDX-License-Identifier: Apache-2.0
"""Ragged Paged Decode Attention (K8) for Amazon Ergo global layers on Trainium 2.

In standard batched decode, every request's block table is padded to the batch
maximum context length (e.g. 256K when one long request shares a batch with 15
2K requests). K8 computes per-request active block counts ``n_blocks[b]`` on
device and loops ``nl.fori_loop(0, n_blocks_reg[b], ...)`` per sequence so each
request streams ONLY its own active KV blocks from HBM while keeping all input
tensor shapes static (``block_table`` remains ``[B, max_blocks_bucket]``).

Supports:
* BF16 and FP8 (standard 4-D and packed 5-D) KV caches
* ``DCP = 1`` and ``DCP = 8`` (returns ``(o, m, l)`` for exact CP LSE merge)
* Single-token (``S = 1``) and multi-token speculative (``S >= 1``) decode
* Strictly Trn2-valid NKI ISA (``nisa.activation(op=nl.exp)``, no ``nisa.exponential``).
"""

from __future__ import annotations

import os

import nki
import nki.isa as nisa
import nki.language as nl
import torch
import torch.distributed as dist

P = 128


@nki.jit(mode="trace")
def ergo_ragged_attn_tkg_kernel(
    q_in,
    k_cache,
    v_cache,
    block_table,
    local_filled_slots,
    num_active_blocks,
    softmax_scale: float,
):
    """Per-sequence ragged paged-KV decode attention NKI kernel (LNC=2).

    Args:
        q_in: bf16 ``[B, Hq, S, D]`` query tensor (``D = 128``).
        k_cache: bf16 or fp8 ``[num_blocks, block_size, D]`` (1 KV head/core).
        v_cache: bf16 or fp8 ``[num_blocks, block_size, D]``.
        block_table: int32 ``[B, max_blocks]``.
        local_filled_slots: int32 ``[B, 1]`` valid prior tokens on this rank.
        num_active_blocks: int32 ``[B, 1]`` = ``ceil(local_filled_slots / block_size)``.
        softmax_scale: float (includes ``1 / k_scale_float`` for FP8 KV).

    Returns:
        ``(out_o fp32 [B, Hq, S, D], out_m fp32 [B, Hq, S, 1], out_l fp32 [B, Hq, S, 1])``
        unnormalized online-softmax numerator ``o``, max ``m``, and sum ``l``
        over prior KV blocks (ready to merge with active ``[S, S]`` tokens and
        optional DCP LSE reduction).
    """
    B, Hq, S, D = q_in.shape
    _, block_size, _ = k_cache.shape
    s = nl.program_id(axis=0)
    n_shards = nl.num_programs(axes=0)
    assert 1 <= D <= P and Hq * S <= P and block_size <= P

    out_o = nl.ndarray((B, Hq, S, D), dtype=nl.float32, buffer=nl.shared_hbm)
    out_m = nl.ndarray((B, Hq, S, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    out_l = nl.ndarray((B, Hq, S, 1), dtype=nl.float32, buffer=nl.shared_hbm)

    # Shard batch across LNC=2 cores when B >= 2; core 0 runs B=1
    q_rows = Hq * S
    is_fp8 = k_cache.dtype == nl.float8_e4m3fn or k_cache.dtype == nl.float8_e4m3
    kv_view_dtype = nl.float8_e4m3 if is_fp8 else k_cache.dtype
    k_c = k_cache.view(kv_view_dtype) if is_fp8 else k_cache
    v_c = v_cache.view(kv_view_dtype) if is_fp8 else v_cache

    q_sb = nl.ndarray((q_rows, D), dtype=q_in.dtype, buffer=nl.sbuf)
    q_t = nl.ndarray((D, q_rows), dtype=q_in.dtype, buffer=nl.sbuf)
    ident_q = nl.shared_identity_matrix(q_rows, dtype=q_in.dtype)
    k_sb = nl.ndarray((block_size, D), dtype=kv_view_dtype, buffer=nl.sbuf)
    k_t = nl.ndarray((D, block_size), dtype=q_in.dtype, buffer=nl.sbuf)
    v_sb = nl.ndarray((block_size, D), dtype=kv_view_dtype, buffer=nl.sbuf)
    ident_k = nl.shared_identity_matrix(block_size, dtype=q_in.dtype)

    nblk_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    cur_blk = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    blk_i = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)

    # Per-slot offset ramp [q_rows, block_size] = [0, 1, ..., block_size - 1]
    # and mask fill tile for tail slots beyond local_filled_slots[b].
    slot_offsets = nl.ndarray((q_rows, block_size), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=slot_offsets, pattern=[[1, block_size]], offset=0, channel_multiplier=0)
    neg_inf_tile = nl.ndarray((q_rows, block_size), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=neg_inf_tile, value=-1e9)
    lf_i32_rows = nl.ndarray((q_rows, 1), dtype=nl.int32, buffer=nl.sbuf)
    lf_f32 = nl.ndarray((q_rows, 1), dtype=nl.float32, buffer=nl.sbuf)
    blk_base_f32 = nl.ndarray((q_rows, 1), dtype=nl.float32, buffer=nl.sbuf)
    slot_pos = nl.ndarray((q_rows, block_size), dtype=nl.float32, buffer=nl.sbuf)
    is_invalid = nl.ndarray((q_rows, block_size), dtype=nl.uint8, buffer=nl.sbuf)

    # When B == 1 on LNC=2 (n_shards > 1), sharding across batch would leave core 1
    # with zero loops (1 basic block vs 5 on core 0 -> [NCC_IXGM002] compiler abort!).
    # Instead, shard KV blocks across the 2 cores (core s runs blocks s, s+2, ...),
    # giving identical CFG on both cores AND 2x HBM bandwidth on single-request C1!
    kv_shard_b1 = (B == 1) and (n_shards > 1)
    if kv_shard_b1:
        o_b1_scratch = nl.ndarray((n_shards, q_rows, D), dtype=nl.float32, buffer=nl.shared_hbm)
        m_b1_scratch = nl.ndarray((n_shards, q_rows, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        l_b1_scratch = nl.ndarray((n_shards, q_rows, 1), dtype=nl.float32, buffer=nl.shared_hbm)

    blk_step = n_shards if kv_shard_b1 else 1
    blk_start = s if kv_shard_b1 else 0

    for b in range(B):
        if kv_shard_b1 or n_shards == 1 or (b % n_shards) == s:
            # Load Q[b] as [q_rows, D] and transpose to [D, q_rows]
            nisa.dma_copy(dst=q_sb, src=q_in[b].reshape((q_rows, D)))
            TS_q = ((q_rows + 1) // 2) * 2
            tp_q = nl.ndarray((D, TS_q), dtype=q_in.dtype, buffer=nl.psum)
            nisa.nc_matmul(dst=tp_q[0:D, 0:q_rows], stationary=q_sb, moving=ident_q, is_transpose=True)
            nisa.tensor_copy(dst=q_t, src=tp_q[0:D, 0:q_rows])

            # Initialize online softmax state with -1e4 sink for empty shards
            m_run = nl.ndarray((q_rows, 1), dtype=nl.float32, buffer=nl.sbuf)
            l_run = nl.ndarray((q_rows, 1), dtype=nl.float32, buffer=nl.sbuf)
            o_run = nl.ndarray((q_rows, D), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(m_run, value=-1e4)
            nisa.memset(l_run, value=0.0)
            nisa.memset(o_run, value=0.0)

            nisa.dma_copy(dst=nblk_sb, src=num_active_blocks[b : b + 1, 0:1])
            nisa.dma_copy(
                dst=lf_i32_rows,
                src=local_filled_slots.ap(pattern=[[0, q_rows], [1, 1]], offset=b),
            )
            nisa.tensor_copy(dst=lf_f32, src=lf_i32_rows)
            nisa.memset(dst=blk_base_f32, value=float(blk_start * block_size))
            nblk_reg = nisa.register_alloc()
            if kv_shard_b1:
                # Core s processes blocks s, s+n_shards, ... -> count = (nblk + n_shards - 1 - s) // n_shards
                iters_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
                nisa.tensor_scalar(
                    dst=iters_sb, data=nblk_sb, op0=nl.add, operand0=int(n_shards - 1 - s)
                )
                nisa.tensor_scalar(
                    dst=iters_sb, data=iters_sb, op0=nl.right_shift, operand0=1
                )
                nisa.register_load(nblk_reg, iters_sb[0:1, 0:1])
            else:
                nisa.register_load(nblk_reg, nblk_sb[0:1, 0:1])
            nisa.memset(blk_i, value=blk_start)

            def _blk_body(idx):
                # Indirectly fetch physical block id = block_table[b, blk_i]
                nisa.dma_copy(
                    dst=cur_blk,
                    src=block_table[b : b + 1, :].ap(
                        pattern=[[1, 1], [1, 1]],
                        offset=0,
                        scalar_offset=blk_i,
                        indirect_dim=1,
                    ),
                )
                nisa.dma_copy(
                    dst=k_sb,
                    src=k_c.ap(
                        pattern=[[D, block_size], [1, D]],
                        offset=0,
                        scalar_offset=cur_blk,
                        indirect_dim=0,
                    ),
                )
                nisa.dma_copy(
                    dst=v_sb,
                    src=v_c.ap(
                        pattern=[[D, block_size], [1, D]],
                        offset=0,
                        scalar_offset=cur_blk,
                        indirect_dim=0,
                    ),
                )
                # Transpose K_block [block_size, D] -> [D, block_size]
                k_bf16 = nl.ndarray((block_size, D), dtype=q_in.dtype, buffer=nl.sbuf)
                nisa.tensor_copy(dst=k_bf16, src=k_sb)
                TS_k = ((block_size + 1) // 2) * 2
                tp_k = nl.ndarray((D, TS_k), dtype=q_in.dtype, buffer=nl.psum)
                nisa.nc_matmul(dst=tp_k[0:D, 0:block_size], stationary=k_bf16, moving=ident_k, is_transpose=True)
                nisa.tensor_copy(dst=k_t, src=tp_k[0:D, 0:block_size])

                # Scores: [q_rows, block_size] = (q_t^T @ k_t) * softmax_scale
                ps_s = nl.ndarray((q_rows, block_size), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=ps_s, stationary=q_t, moving=k_t)
                sc = nl.ndarray((q_rows, block_size), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=sc, data=ps_s, op0=nl.multiply, operand0=softmax_scale)

                # Mask invalid tail slots (blk_i * block_size + slot >= local_filled_slots[b])
                # BEFORE online-softmax max/exp/reduction. Full blocks leave all slots unmasked.
                nisa.tensor_scalar(
                    dst=slot_pos, data=slot_offsets, op0=nl.add, operand0=blk_base_f32
                )
                nisa.tensor_scalar(
                    dst=is_invalid, data=slot_pos, op0=nl.greater_equal, operand0=lf_f32
                )
                nisa.tensor_copy_predicated(
                    dst=sc, src=neg_inf_tile, predicate=is_invalid
                )

                # Online softmax update: m_new = max(m_run, max(sc))
                m_blk = nl.ndarray((q_rows, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_reduce(dst=m_blk, op=nl.max, data=sc, axis=1)
                m_new = nl.ndarray((q_rows, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=m_new, data1=m_run, data2=m_blk, op=nl.maximum)

                # alpha = exp(m_run - m_new), p = exp(sc - m_new) (Trn2-valid nisa.activation)
                dm = nl.ndarray((q_rows, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=dm, data1=m_run, data2=m_new, op=nl.subtract)
                alpha = nl.ndarray((q_rows, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=alpha, op=nl.exp, data=dm)

                sc_shift = nl.ndarray((q_rows, block_size), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=sc_shift, data=sc, op0=nl.subtract, operand0=m_new)
                p_sb = nl.ndarray((q_rows, block_size), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=p_sb, op=nl.exp, data=sc_shift)
                l_blk = nl.ndarray((q_rows, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_reduce(dst=l_blk, op=nl.add, data=p_sb, axis=1)

                # Scale running l_run & o_run by alpha
                nisa.tensor_tensor(dst=l_run, data1=l_run, data2=alpha, op=nl.multiply)
                nisa.tensor_tensor(dst=l_run, data1=l_run, data2=l_blk, op=nl.add)
                nisa.tensor_scalar(dst=o_run, data=o_run, op0=nl.multiply, operand0=alpha)

                # Accumulate p @ V into o_run
                p_bf16 = nl.ndarray((q_rows, block_size), dtype=q_in.dtype, buffer=nl.sbuf)
                nisa.tensor_copy(dst=p_bf16, src=p_sb)
                p_t = nl.ndarray((block_size, q_rows), dtype=q_in.dtype, buffer=nl.sbuf)
                tp_p = nl.ndarray((block_size, TS_q), dtype=q_in.dtype, buffer=nl.psum)
                nisa.nc_matmul(dst=tp_p[0:block_size, 0:q_rows], stationary=p_bf16, moving=ident_q, is_transpose=True)
                nisa.tensor_copy(dst=p_t, src=tp_p[0:block_size, 0:q_rows])

                ps_o = nl.ndarray((q_rows, D), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=ps_o, stationary=p_t, moving=v_sb)
                o_blk = nl.ndarray((q_rows, D), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=o_blk, src=ps_o)
                nisa.tensor_tensor(dst=o_run, data1=o_run, data2=o_blk, op=nl.add)

                nisa.tensor_copy(dst=m_run, src=m_new)
                nisa.tensor_scalar(dst=blk_i, data=blk_i, op0=nl.add, operand0=blk_step)
                nisa.tensor_scalar(
                    dst=blk_base_f32,
                    data=blk_base_f32,
                    op0=nl.add,
                    operand0=float(blk_step * block_size),
                )

            nl.fori_loop(0, nblk_reg, _blk_body)

            if kv_shard_b1:
                nisa.dma_copy(dst=o_b1_scratch[s, 0:q_rows, 0:D], src=o_run)
                nisa.dma_copy(dst=m_b1_scratch[s, 0:q_rows, 0:1], src=m_run)
                nisa.dma_copy(dst=l_b1_scratch[s, 0:q_rows, 0:1], src=l_run)
                nisa.core_barrier(o_b1_scratch, (0, 1))
                nisa.core_barrier(m_b1_scratch, (0, 1))
                nisa.core_barrier(l_b1_scratch, (0, 1))
                if s == 0:
                    o1 = nl.ndarray((q_rows, D), dtype=nl.float32, buffer=nl.sbuf)
                    m1 = nl.ndarray((q_rows, 1), dtype=nl.float32, buffer=nl.sbuf)
                    l1 = nl.ndarray((q_rows, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.dma_copy(dst=o1, src=o_b1_scratch[1, 0:q_rows, 0:D])
                    nisa.dma_copy(dst=m1, src=m_b1_scratch[1, 0:q_rows, 0:1])
                    nisa.dma_copy(dst=l1, src=l_b1_scratch[1, 0:q_rows, 0:1])

                    m_comb = nl.ndarray((q_rows, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=m_comb, data1=m_run, data2=m1, op=nl.maximum)
                    dm0 = nl.ndarray((q_rows, 1), dtype=nl.float32, buffer=nl.sbuf)
                    dm1 = nl.ndarray((q_rows, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=dm0, data1=m_run, data2=m_comb, op=nl.subtract)
                    nisa.tensor_tensor(dst=dm1, data1=m1, data2=m_comb, op=nl.subtract)
                    w0 = nl.ndarray((q_rows, 1), dtype=nl.float32, buffer=nl.sbuf)
                    w1 = nl.ndarray((q_rows, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=w0, op=nl.exp, data=dm0)
                    nisa.activation(dst=w1, op=nl.exp, data=dm1)

                    nisa.tensor_tensor(dst=l_run, data1=l_run, data2=w0, op=nl.multiply)
                    nisa.tensor_tensor(dst=l1, data1=l1, data2=w1, op=nl.multiply)
                    nisa.tensor_tensor(dst=l_run, data1=l_run, data2=l1, op=nl.add)

                    nisa.tensor_scalar(dst=o_run, data=o_run, op0=nl.multiply, operand0=w0)
                    nisa.tensor_scalar(dst=o1, data=o1, op0=nl.multiply, operand0=w1)
                    nisa.tensor_tensor(dst=o_run, data1=o_run, data2=o1, op=nl.add)

                    nisa.dma_copy(dst=out_o[0].reshape((q_rows, D)), src=o_run)
                    nisa.dma_copy(dst=out_m[0].reshape((q_rows, 1)), src=m_comb)
                    nisa.dma_copy(dst=out_l[0].reshape((q_rows, 1)), src=l_run)
            else:
                nisa.dma_copy(dst=out_o[b].reshape((q_rows, D)), src=o_run)
                nisa.dma_copy(dst=out_m[b].reshape((q_rows, 1)), src=m_run)
                nisa.dma_copy(dst=out_l[b].reshape((q_rows, 1)), src=l_run)

    return out_o, out_m, out_l


def ragged_global_decode_attention(
    q: torch.Tensor,  # [B, Hq, S, D] bf16
    k_new: torch.Tensor,  # [B, 1, S, D] bf16
    v_new: torch.Tensor,  # [B, 1, S, D] bf16
    k_cache: torch.Tensor,  # [num_blocks, 1, block_size, D] or 5-D packed FP8
    v_cache: torch.Tensor,  # [num_blocks, 1, block_size, D]
    block_table: torch.Tensor,  # [B, max_blocks] int32
    positions: torch.Tensor,  # [B * S] int32
    block_size: int,
    softmax_scale: float,
    k_scale_float: float = 1.0,
    v_scale_float: float = 1.0,
    fp8_packed: bool = False,
    dcp_size: int = 1,
    dcp_group=None,
    tree_ancestor_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Ragged global-layer decode attention wrapper (K8).

    Computes per-request active block counts from ``positions``, attends each
    request ONLY over its own valid prior KV slots (via K8 NKI kernel on Neuron
    or ragged PyTorch reference on CPU), merges the active ``[S, S]`` causal /
    token-tree block, and performs exact online LSE merge across ``dcp_group``
    when ``dcp_size > 1``.
    """
    B, Hq_local, S, D = q.shape
    device = q.device
    if dcp_size > 1:
        # On DCP > 1 (e.g. Ergo TP=64, DCP=8), each rank in dcp_group holds
        # Hq_local DISTINCT query heads sharing the same KV head sharded over
        # tokens. Gather all query heads across dcp_group [B, Hq_local*W, S, D]
        # so every rank attends all shared-KV heads over its local KV shard,
        # then reduce-scatter weighted outputs/denominators back along dim=1.
        q_work = dcp_group.all_gather(q.contiguous(), dim=1)
    else:
        q_work = q
    Hq = q_work.shape[1]

    n = positions.view(B, S)[:, 0:1].to(torch.int64).clamp(min=0)
    if dcp_size > 1:
        W = dcp_size
        R = dcp_group.rank_in_group_tensor.to(torch.int64)
        vblock = block_size * W
        full = torch.div(n, vblock, rounding_mode="trunc")
        rem = n - full * vblock
        local_filled = full * block_size + torch.clamp(
            rem - R * block_size, min=0, max=block_size
        )
        owner = torch.div(rem, block_size, rounding_mode="trunc") % W
        is_owner = (owner == R).float()  # [B, 1]
    else:
        local_filled = n
        is_owner = torch.ones((B, 1), dtype=torch.float32, device=device)

    num_active_blocks = ((local_filled + block_size - 1) // block_size).to(torch.int32)
    use_nki = (
        (device.type != "cpu" or os.environ.get("NKI_SIMULATOR", "0") == "1")
        and not fp8_packed
        and Hq * S <= P
        and block_size <= P
        and (B == 1 or B % 2 == 0)
    )
    if use_nki:
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        kc = k_cache.squeeze(1) if k_cache.dim() == 4 else k_cache
        vc = v_cache.squeeze(1) if v_cache.dim() == 4 else v_cache
        o_prior, m_prior, l_prior = wrap_nki(ergo_ragged_attn_tkg_kernel)[2](
            q_in=q_work,
            k_cache=kc,
            v_cache=vc,
            block_table=block_table.to(torch.int32),
            local_filled_slots=local_filled.to(torch.int32),
            num_active_blocks=num_active_blocks,
            softmax_scale=softmax_scale / k_scale_float,
        )
        if v_scale_float != 1.0:
            o_prior = o_prior / v_scale_float
    else:
        # Exact ragged per-sequence PyTorch path (supports packed FP8 & CPU tests)
        o_prior = torch.zeros((B, Hq, S, D), dtype=torch.float32, device=device)
        m_prior = torch.full((B, Hq, S, 1), -1e4, dtype=torch.float32, device=device)
        l_prior = torch.zeros((B, Hq, S, 1), dtype=torch.float32, device=device)
        for b in range(B):
            nb = int(num_active_blocks[b, 0].item())
            if nb <= 0:
                continue
            lf = int(local_filled[b, 0].item())
            bt = block_table[b, :nb].clamp(min=0).to(torch.long)
            if fp8_packed and k_cache.dim() == 5:
                kb = k_cache.index_select(0, bt)[:, 0].float() / k_scale_float
                kb = kb.permute(0, 1, 3, 2).reshape(nb * block_size, D)[:lf]
            else:
                kc = k_cache.squeeze(1) if k_cache.dim() == 4 else k_cache
                kb = kc.index_select(0, bt).float().reshape(nb * block_size, D)[:lf]
                if k_cache.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                    kb = kb / k_scale_float
            vc = v_cache.squeeze(1) if v_cache.dim() == 4 else v_cache
            vb = vc.index_select(0, bt).float().reshape(nb * block_size, D)[:lf]
            if v_cache.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                vb = vb / v_scale_float
            qb = q_work[b].float()  # [Hq, S, D]
            sc = torch.matmul(qb, kb.t()) * softmax_scale  # [Hq, S, lf]
            mb = sc.max(dim=-1, keepdim=True).values
            pb = torch.exp(sc - mb)
            m_prior[b] = mb
            l_prior[b] = pb.sum(dim=-1, keepdim=True)
            o_prior[b] = torch.matmul(pb, vb)

    # Merge active [S, S] causal (or token-tree ancestor) block on owning DCP rank
    qf = q_work.float()
    ka = k_new.float().expand(B, Hq, S, D)
    va = v_new.float().expand(B, Hq, S, D)
    s_act = torch.matmul(qf, ka.transpose(-2, -1)) * softmax_scale  # [B, Hq, S, S]
    if tree_ancestor_mask is not None:
        act_mask = tree_ancestor_mask.to(torch.bool).unsqueeze(1)  # [B, 1, S, S]
    else:
        act_mask = torch.tril(torch.ones((S, S), dtype=torch.bool, device=device)).view(1, 1, S, S)
    if dcp_size > 1:
        act_valid = act_mask & (is_owner.view(B, 1, 1, 1) > 0.5)
    else:
        act_valid = act_mask
    s_act = s_act.masked_fill(~act_valid, -1e4)

    m_act = s_act.max(dim=-1, keepdim=True).values
    m_loc = torch.maximum(m_prior, m_act)
    w_prior = torch.exp(m_prior - m_loc)
    # Explicitly zero masked/non-owner active probabilities so empty DCP ranks
    # contribute exact 0.0 (never exp(-1e4 - (-1e4)) = 1.0 * va).
    p_act = torch.exp(s_act - m_loc) * act_valid.to(torch.float32)
    l_loc = l_prior * w_prior + p_act.sum(dim=-1, keepdim=True)
    o_loc = o_prior * w_prior + torch.matmul(p_act, va)

    if dcp_size > 1:
        global_m = m_loc.clone()
        dist.all_reduce(global_m, op=dist.ReduceOp.MAX, group=dcp_group.device_group)
        scale_g = torch.exp(m_loc - global_m)
        l_g = l_loc * scale_g  # [B, Hq_local * W, S, 1]
        o_g = o_loc * scale_g  # [B, Hq_local * W, S, D]
        l_local = dcp_group.reduce_scatter(l_g.contiguous(), dim=1)
        o_local = dcp_group.reduce_scatter(o_g.contiguous(), dim=1)
        out = o_local / (l_local + 1e-20)
    else:
        out = o_loc / (l_loc + 1e-20)

    return out.to(q.dtype)
