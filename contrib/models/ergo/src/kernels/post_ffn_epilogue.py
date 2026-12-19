# SPDX-License-Identifier: Apache-2.0
"""Fused Post-FFN Epilogue + Residual Gate + Next-Layer Input RMSNorm (K1b) for Ergo.

In decode (``T <= 128``), across 62 MoE->layer boundaries, the unfused path
materializes four separate fp32 ``[T, H]`` HBM round-trips per layer:
  1. ``x_ffn = routed + rms_norm_fp32(shared, w_shared_norm, eps)``
  2. ``x_post = rms_norm_fp32(x_ffn, w_post_ffn, eps)``
  3. ``h_next = gate_branch * x_post + gate_residual * residual``
  4. ``x_next_attn = rms_norm_fp32(h_next, w_next_input_norm, eps).to(bf16)``

``ergo_post_ffn_epilogue_kernel`` fuses all four stages in a single LNC=2
H-split SBUF pass (``Hh = H // 2 = 4096`` per physical core, peak SBUF
``<= 2 MiB`` at ``T = 128`` vs 24 MiB limit), exchanging only three tiny
``[2, T, 1]`` (8 B/token) sum-of-squares barriers across the 2 physical cores.

Hardware guardrails (Trn2 / NeuronCore-v3):
* Standalone ``nki`` / ``nki.language`` / ``nki.isa`` only.
* Strictly Trn2-valid instructions (``nisa.activation_reduce``, ``nisa.activation``,
  ``nisa.scalar_tensor_tensor``, ``nisa.tensor_tensor``, ``nisa.core_barrier``).
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl
import torch

P = 128


def _lnc2_rmsnorm_h_split(
    x_sb,
    w_hbm,
    ss_scratch,
    eps_sb,
    s,
    n_shards,
    T: int,
    H: int,
    Hh: int,
    col_off: int,
    dst_sb,
):
    """Exact full-H fp32 RMSNorm on core ``s``'s ``Hh`` slice of ``H``."""
    sq = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    ss = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation_reduce(
        dst=sq, op=nl.square, data=x_sb, reduce_op=nl.add, reduce_res=ss
    )

    if n_shards > 1:
        nisa.dma_copy(dst=ss_scratch[s, 0:T, 0:1], src=ss)
        nisa.core_barrier(ss_scratch, (0, 1))
        s0 = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
        s1 = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=s0, src=ss_scratch[0, 0:T, 0:1])
        nisa.dma_copy(dst=s1, src=ss_scratch[1, 0:T, 0:1])
        nisa.tensor_tensor(dst=ss, data1=s0, data2=s1, op=nl.add)

    r = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=r, op=nl.rsqrt, data=ss, scale=1.0 / H, bias=eps_sb)

    w_sb = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=w_sb, src=w_hbm.ap(pattern=[[0, T], [1, Hh]], offset=col_off))
    nisa.scalar_tensor_tensor(
        dst=dst_sb,
        data=x_sb,
        op0=nl.multiply,
        operand0=r,
        op1=nl.multiply,
        operand1=w_sb,
    )


@nki.jit(mode="trace")
def ergo_post_ffn_epilogue_kernel(
    both,
    residual,
    w_shared_norm,
    w_post_ffn,
    gate_branch,
    gate_residual,
    w_next_input_norm,
    eps: float = 1e-12,
):
    """Fused LNC=2 H-split post-FFN epilogue + next-layer input RMSNorm (``T <= 128``).

    Args:
        both: bf16 ``[T, 2 * H]`` concatenated ``[routed, shared]`` after FFN AR.
        residual: fp32 ``[T, H]`` pre-FFN residual stream.
        w_shared_norm: fp32 ``[H]`` shared-expert output RMSNorm weight.
        w_post_ffn: fp32 ``[H]`` post-feedforward RMSNorm weight.
        gate_branch: fp32 ``[H]`` FFN residual gate branch scale ``a``.
        gate_residual: fp32 ``[H]`` FFN residual gate residual scale ``b``.
        w_next_input_norm: fp32 ``[H]`` next decoder layer's ``input_layernorm`` weight.
        eps: RMSNorm epsilon (``1e-12`` for Ergo).

    Returns:
        ``(h_next_fp32 [T, H], x_next_attn_bf16 [T, H])``.
    """
    T, two_H = both.shape
    H = two_H // 2
    s = nl.program_id(axis=0)
    n_shards = nl.num_programs(axes=0)
    assert 1 <= T <= P
    assert two_H == 2 * H and H % n_shards == 0
    Hh = H // n_shards
    col_off = s * Hh

    h_next_out = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.shared_hbm)
    # Always emit x_next_out in bfloat16 (required by next layer's qkv_proj),
    # keeping K1b compatible if SA-4 promotes ``both`` from bf16 to fp32.
    x_next_out = nl.ndarray((T, H), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    # Dedicated 1 KiB scratch buffers per norm to prevent cross-core WAR hazards
    # when one core enters the next norm before the peer finishes reading.
    ss_scratch_0 = nl.ndarray((n_shards, T, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    ss_scratch_1 = nl.ndarray((n_shards, T, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    ss_scratch_2 = nl.ndarray((n_shards, T, 1), dtype=nl.float32, buffer=nl.shared_hbm)

    eps_sb = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(eps_sb, value=eps)

    # 1) Load routed & shared slices for core s, apply shared_norm, add routed + shared_normed
    routed_sb = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    shared_sb = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=routed_sb, src=both[0:T, col_off : col_off + Hh])
    nisa.dma_copy(dst=shared_sb, src=both[0:T, H + col_off : H + col_off + Hh])

    shared_normed = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    _lnc2_rmsnorm_h_split(
        shared_sb, w_shared_norm, ss_scratch_0, eps_sb, s, n_shards, T, H, Hh, col_off, shared_normed
    )
    ffn_sb = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=ffn_sb, data1=routed_sb, data2=shared_normed, op=nl.add)

    # 2) post_feedforward_layernorm (fp32)
    post_sb = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    _lnc2_rmsnorm_h_split(
        ffn_sb, w_post_ffn, ss_scratch_1, eps_sb, s, n_shards, T, H, Hh, col_off, post_sb
    )

    # 3) feedforward_residual_gate: h_next = gate_branch * post_sb + gate_residual * residual
    gb_sb = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    gr_sb = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    res_sb = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=gb_sb, src=gate_branch.ap(pattern=[[0, T], [1, Hh]], offset=col_off))
    nisa.dma_copy(dst=gr_sb, src=gate_residual.ap(pattern=[[0, T], [1, Hh]], offset=col_off))
    nisa.dma_copy(dst=res_sb, src=residual[0:T, col_off : col_off + Hh])

    nisa.tensor_tensor(dst=post_sb, data1=post_sb, data2=gb_sb, op=nl.multiply)
    nisa.tensor_tensor(dst=res_sb, data1=res_sb, data2=gr_sb, op=nl.multiply)
    h_next_sb = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=h_next_sb, data1=post_sb, data2=res_sb, op=nl.add)
    nisa.dma_copy(dst=h_next_out[0:T, col_off : col_off + Hh], src=h_next_sb)

    # 4) Next layer's input_layernorm (fp32 -> bf16)
    x_next_fp32 = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    _lnc2_rmsnorm_h_split(
        h_next_sb, w_next_input_norm, ss_scratch_2, eps_sb, s, n_shards, T, H, Hh, col_off, x_next_fp32
    )
    x_next_bf16 = nl.ndarray((T, Hh), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=x_next_bf16, src=x_next_fp32)
    nisa.dma_copy(dst=x_next_out[0:T, col_off : col_off + Hh], src=x_next_bf16)

    return h_next_out, x_next_out


def post_ffn_epilogue_reference(
    both: torch.Tensor,
    residual: torch.Tensor,
    w_shared_norm: torch.Tensor,
    w_post_ffn: torch.Tensor,
    gate_branch: torch.Tensor,
    gate_residual: torch.Tensor,
    w_next_input_norm: torch.Tensor,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact PyTorch fp32 reference matching ``ergo_post_ffn_epilogue_kernel``."""
    routed, shared = both.float().chunk(2, dim=-1)
    shared_n = shared * torch.rsqrt(shared.square().mean(-1, keepdim=True) + eps) * w_shared_norm.float()
    ffn = routed + shared_n
    post = ffn * torch.rsqrt(ffn.square().mean(-1, keepdim=True) + eps) * w_post_ffn.float()
    h_next = gate_branch.float() * post + gate_residual.float() * residual.float()
    x_next = (
        h_next * torch.rsqrt(h_next.square().mean(-1, keepdim=True) + eps) * w_next_input_norm.float()
    ).to(torch.bfloat16)
    return h_next, x_next
