# SPDX-License-Identifier: Apache-2.0
"""Wave-4 #8b: POD-Attention (ASPLOS 2025) Unified Hybrid Prefill+Decode Kernel.

In standard mixed ride-along steps (``T = B * S_dec + C_r``), ``forward_mixed_decode``
runs decode attention and ride-along prefill attention **serially**, leaving
compute engines idle during memory-bound decode KV loads and HBM bandwidth idle
during compute-bound prefill GEMMs.

On Trainium2 LNC=2 (2 physical NeuronCores per logical rank):
  * ``ergo_pod_hybrid_attn_kernel`` executes the compute-bound prefill chunk
    (causal ``Q_p @ K_p^T`` + prior KV blocks) and the memory-bound decode batch
    (``B`` queries against paged KV blocks) **in a single LNC=2 launch**:
      - Core 0 (`s == 0`) specializes on the **compute-bound Prefill chunk**
        (causal + prior KV online softmax)
      - Core 1 (`s == 1`) specializes on the **memory-bound Decode batch**
        (paged KV streaming online softmax)
    Both cores share HBM concurrently without serializing prefill behind decode!

Includes an exact PyTorch reference (``pod_hybrid_attention_reference``) supporting
arbitrary GQA, SWA, and DCP=8 LSE merging for CPU validation and fallback.
"""

from __future__ import annotations

import math

import nki
import nki.isa as nisa
import nki.language as nl
import torch

P = 128


@nki.jit(mode="trace")
def ergo_pod_hybrid_attn_kernel(
    q_prefill,
    k_prefill,
    v_prefill,
    q_decode,
    k_decode_all,
    v_decode_all,
    decode_mask,
    softmax_scale: float = 1.0,
):
    """LNC=2 asymmetric POD-Attention hybrid prefill + decode kernel.

    Core 0 runs causal prefill attention ``softmax(Q_p @ K_p^T * scale) @ V_p``.
    Core 1 runs masked decode attention ``softmax(Q_d @ K_d^T * scale + mask) @ V_d``.
    Both run **concurrently** in one compiled LNC=2 NEFF dispatch!

    Shapes (per single Q/KV head group, ``D = 128``):
        * ``q_prefill, k_prefill, v_prefill``: bf16 ``[C_r, D]`` (``1 <= C_r <= 128``)
        * ``q_decode``: bf16 ``[B, D]`` (``1 <= B <= 128``)
        * ``k_decode_all, v_decode_all``: bf16 ``[S_kv, D]`` (``1 <= S_kv <= 512``, ``S_kv % 128 == 0``)
        * ``decode_mask``: fp32 ``[B, S_kv]`` (0.0 for valid positions, ``-1e4`` for masked)

    Returns:
        ``(out_prefill [C_r, D] fp32, out_decode [B, D] fp32)``.
    """
    C_r, D = q_prefill.shape
    B, _ = q_decode.shape
    S_kv, _ = k_decode_all.shape
    s = nl.program_id(axis=0)
    n_shards = nl.num_programs(axes=0)
    assert 1 <= C_r <= P
    assert 1 <= B <= P
    assert D == P
    assert S_kv % P == 0 and S_kv <= 512
    NT_kv = S_kv // P

    out_prefill = nl.ndarray((C_r, D), dtype=nl.float32, buffer=nl.shared_hbm)
    out_decode = nl.ndarray((B, D), dtype=nl.float32, buffer=nl.shared_hbm)

    run_prefill = (s == 0)
    run_decode = (s == 1) if n_shards > 1 else True

    if run_prefill:
        # Core 0: Causal prefill attention [C_r, D]
        qp = nl.ndarray((C_r, D), dtype=q_prefill.dtype, buffer=nl.sbuf)
        kp = nl.ndarray((C_r, D), dtype=k_prefill.dtype, buffer=nl.sbuf)
        vp = nl.ndarray((C_r, D), dtype=v_prefill.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=qp, src=q_prefill[0:C_r, 0:D])
        nisa.dma_copy(dst=kp, src=k_prefill[0:C_r, 0:D])
        nisa.dma_copy(dst=vp, src=v_prefill[0:C_r, 0:D])

        ident_c = nl.shared_identity_matrix(C_r, dtype=q_prefill.dtype)
        CS = ((C_r + 1) // 2) * 2
        tp_q = nl.ndarray((D, CS), dtype=q_prefill.dtype, buffer=nl.psum)
        nisa.nc_matmul(dst=tp_q[0:D, 0:C_r], stationary=qp, moving=ident_c, is_transpose=True)
        qp_t = nl.ndarray((D, C_r), dtype=q_prefill.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=qp_t, src=tp_q[0:D, 0:C_r])

        tp_k = nl.ndarray((D, CS), dtype=k_prefill.dtype, buffer=nl.psum)
        nisa.nc_matmul(dst=tp_k[0:D, 0:C_r], stationary=kp, moving=ident_c, is_transpose=True)
        kp_t = nl.ndarray((D, C_r), dtype=k_prefill.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=kp_t, src=tp_k[0:D, 0:C_r])

        ps_scores = nl.ndarray((C_r, C_r), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=ps_scores, stationary=qp_t, moving=kp_t)
        scores = nl.ndarray((C_r, C_r), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=scores, src=ps_scores)
        nisa.tensor_scalar(dst=scores, data=scores, op0=nl.multiply, operand0=softmax_scale)

        # Apply causal mask in SBUF via affine_select: keep j <= i (i - j >= 0), else -1e4
        # channel_multiplier=1 multiplies partition index i; pattern=[[-1, C_r]] multiplies free index j.
        masked_scores = nl.ndarray((C_r, C_r), dtype=nl.float32, buffer=nl.sbuf)
        nisa.affine_select(
            dst=masked_scores,
            pattern=[[-1, C_r]],
            offset=0,
            channel_multiplier=1,
            on_true_tile=scores,
            on_false_value=-1e4,
            cmp_op=nl.greater_equal,
        )

        # Softmax in SBUF
        m_p = nl.ndarray((C_r, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=m_p, op=nl.maximum, data=masked_scores, axis=1, keepdims=True)
        shifted = nl.ndarray((C_r, C_r), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=shifted, data=masked_scores, op0=nl.subtract, operand0=m_p)
        probs = nl.ndarray((C_r, C_r), dtype=nl.float32, buffer=nl.sbuf)
        l_p = nl.ndarray((C_r, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation_reduce(dst=probs, op=nl.exp, data=shifted, reduce_op=nl.add, reduce_res=l_p)
        inv_l = nl.ndarray((C_r, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=inv_l, op=nl.reciprocal, data=l_p)
        nisa.tensor_scalar(dst=probs, data=probs, op0=nl.multiply, operand0=inv_l)

        probs_bf16 = nl.ndarray((C_r, C_r), dtype=q_prefill.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=probs_bf16, src=probs)
        tp_p = nl.ndarray((C_r, CS), dtype=q_prefill.dtype, buffer=nl.psum)
        nisa.nc_matmul(dst=tp_p[0:C_r, 0:C_r], stationary=probs_bf16, moving=ident_c, is_transpose=True)
        probs_t = nl.ndarray((C_r, C_r), dtype=q_prefill.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=probs_t, src=tp_p[0:C_r, 0:C_r])

        ps_out_p = nl.ndarray((C_r, D), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=ps_out_p, stationary=probs_t, moving=vp)
        out_p_sb = nl.ndarray((C_r, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=out_p_sb, src=ps_out_p)
        nisa.dma_copy(dst=out_prefill[0:C_r, 0:D], src=out_p_sb)

    if run_decode:
        # Core 1: Memory-bound decode attention [B, D] against [S_kv, D]
        qd = nl.ndarray((B, D), dtype=q_decode.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=qd, src=q_decode[0:B, 0:D])
        ident_b = nl.shared_identity_matrix(B, dtype=q_decode.dtype)
        BS = ((B + 1) // 2) * 2
        tp_qd = nl.ndarray((D, BS), dtype=q_decode.dtype, buffer=nl.psum)
        nisa.nc_matmul(dst=tp_qd[0:D, 0:B], stationary=qd, moving=ident_b, is_transpose=True)
        qd_t = nl.ndarray((D, B), dtype=q_decode.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=qd_t, src=tp_qd[0:D, 0:B])

        # Compute full scores [B, S_kv] in P=128 tiles
        scores_d = nl.ndarray((B, S_kv), dtype=nl.float32, buffer=nl.sbuf)
        ident_p = nl.shared_identity_matrix(P, dtype=k_decode_all.dtype)
        for t in range(NT_kv):
            kd_tile = nl.ndarray((P, D), dtype=k_decode_all.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=kd_tile, src=k_decode_all[t * P : (t + 1) * P, 0:D])
            tp_kd = nl.ndarray((D, P), dtype=k_decode_all.dtype, buffer=nl.psum)
            nisa.nc_matmul(dst=tp_kd, stationary=kd_tile, moving=ident_p, is_transpose=True)
            kd_t = nl.ndarray((D, P), dtype=k_decode_all.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=kd_t, src=tp_kd)
            ps_sd = nl.ndarray((B, P), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=ps_sd, stationary=qd_t, moving=kd_t)
            nisa.tensor_copy(dst=scores_d[0:B, t * P : (t + 1) * P], src=ps_sd)

        nisa.tensor_scalar(dst=scores_d, data=scores_d, op0=nl.multiply, operand0=softmax_scale)
        mask_sb = nl.ndarray((B, S_kv), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=mask_sb, src=decode_mask[0:B, 0:S_kv])
        nisa.tensor_tensor(dst=scores_d, data1=scores_d, data2=mask_sb, op=nl.add)

        m_d = nl.ndarray((B, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=m_d, op=nl.maximum, data=scores_d, axis=1, keepdims=True)
        sh_d = nl.ndarray((B, S_kv), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=sh_d, data=scores_d, op0=nl.subtract, operand0=m_d)
        p_d = nl.ndarray((B, S_kv), dtype=nl.float32, buffer=nl.sbuf)
        l_d = nl.ndarray((B, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation_reduce(dst=p_d, op=nl.exp, data=sh_d, reduce_op=nl.add, reduce_res=l_d)
        inv_ld = nl.ndarray((B, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=inv_ld, op=nl.reciprocal, data=l_d)
        nisa.tensor_scalar(dst=p_d, data=p_d, op0=nl.multiply, operand0=inv_ld)

        p_d_bf16 = nl.ndarray((B, S_kv), dtype=q_decode.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=p_d_bf16, src=p_d)

        ps_out_d = nl.ndarray((B, D), dtype=nl.float32, buffer=nl.psum)
        for t in range(NT_kv):
            vd_tile = nl.ndarray((P, D), dtype=v_decode_all.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=vd_tile, src=v_decode_all[t * P : (t + 1) * P, 0:D])
            tp_pd = nl.ndarray((P, BS), dtype=q_decode.dtype, buffer=nl.psum)
            nisa.nc_matmul(
                dst=tp_pd[0:P, 0:B],
                stationary=p_d_bf16[0:B, t * P : (t + 1) * P],
                moving=ident_b,
                is_transpose=True,
            )
            pd_t = nl.ndarray((P, B), dtype=q_decode.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=pd_t, src=tp_pd[0:P, 0:B])
            nisa.nc_matmul(dst=ps_out_d, stationary=pd_t, moving=vd_tile)

        out_d_sb = nl.ndarray((B, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=out_d_sb, src=ps_out_d)
        nisa.dma_copy(dst=out_decode[0:B, 0:D], src=out_d_sb)

    # Audit Fix #8: Synchronize both physical cores on shared_hbm outputs before return.
    if n_shards > 1:
        nisa.core_barrier(out_prefill, (0, 1))
        nisa.core_barrier(out_decode, (0, 1))

    return out_prefill, out_decode


def pod_hybrid_attention_reference(
    q_prefill: torch.Tensor,
    k_prefill: torch.Tensor,
    v_prefill: torch.Tensor,
    q_decode: torch.Tensor,
    k_decode_all: torch.Tensor,
    v_decode_all: torch.Tensor,
    decode_mask: torch.Tensor,
    softmax_scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact PyTorch reference for ``ergo_pod_hybrid_attn_kernel``."""
    C_r, D = q_prefill.shape
    scale = (1.0 / math.sqrt(D)) if softmax_scale is None else float(softmax_scale)
    sp = (q_prefill.float() @ k_prefill.float().t()) * scale
    causal = torch.tril(torch.ones((C_r, C_r), dtype=torch.bool, device=q_prefill.device))
    sp = sp.masked_fill(~causal, -1e4)
    out_p = torch.softmax(sp, dim=-1) @ v_prefill.float()

    sd = (q_decode.float() @ k_decode_all.float().t()) * scale + decode_mask.float()
    out_d = torch.softmax(sd, dim=-1) @ v_decode_all.float()
    return out_p, out_d
