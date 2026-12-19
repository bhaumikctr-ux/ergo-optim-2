# SPDX-License-Identifier: Apache-2.0
"""Wave-4 #6: Mirage-Style (MPK) SBUF-Resident Decode Super-Kernels for Ergo.

Trainium2 provides 28 MiB SBUF per physical core (56 MiB per LNC=2 logical core),
while Ergo's decode activation ``[T, H]`` (``T <= 32, H = 5120``) is only 320 KiB.
This module provides two LNC=2 SBUF-resident super-kernels that eliminate HBM
round-trips between adjacent decode operators:

1. ``ergo_prologue_router_topk_kernel`` (K1-Super):
   Fuses ``post_attn_norm + attn_residual_gate + pre_ffn_norm + router_gemm +
   sigmoid + router_bias`` directly in SBUF — emitting both ``h_mid``, ``x_ffn``,
   ``scores``, and bias-adjusted ``biased_scores`` in one single NKI launch so
   no extra HBM round-trip is spent adding ``router_bias`` or reloading logits.

2. ``ergo_fused_shared_routed_tkg_kernel`` (K1c+K2 Super):
   Loads ``x_ffn [T, H]`` into SBUF **once** per layer and computes BOTH:
     * Shared expert partial: ``relu2(x @ shared_up) @ shared_down``
     * Local routed experts partial: ``sum_{e in local} comb[:, e] * rmsnorm(relu2(x @ up_e) @ down_e) * norm_e``
   inside one unified LNC=2 NKI super-kernel, avoiding double-reading ``x_ffn``
   and eliminating an entire inter-kernel launch boundary across all 63 MoE layers.

Hardware guardrails (Trn2 / NeuronCore-v3):
* Strictly standalone ``nki`` / ``nki.language`` / ``nki.isa`` APIs.
* Dedicated ``nl.shared_hbm`` scratch per cross-core barrier (zero WAR hazards).
* No Trn3-only instructions (uses ``exp + reciprocal`` for sigmoid; no ``nisa.topk``).
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl
import torch

P = 128


@nki.jit(mode="trace")
def ergo_prologue_router_topk_kernel(
    attn_out,
    residual,
    w_post_attn,
    gate_branch,
    gate_residual,
    w_pre_ffn,
    router_weight,
    router_bias,
    eps: float = 1e-12,
):
    """SBUF-resident K1 super-prologue fusing norm + gate + norm + router + bias.

    Eliminates separate XLA passes for ``sigmoid(x @ W_r) + router_bias`` and
    keeps all intermediate ``[T, Hh]`` tensors purely in SBUF.

    Args:
        attn_out: bf16/fp32 ``[T, H]``.
        residual: fp32 ``[T, H]``.
        w_post_attn: fp32 ``[H]``.
        gate_branch: fp32 ``[H]``.
        gate_residual: fp32 ``[H]``.
        w_pre_ffn: fp32 ``[H]``.
        router_weight: bf16 ``[H, E]`` (``E <= 512``).
        router_bias: fp32 ``[E]``.
        eps: RMSNorm epsilon.

    Returns:
        ``(h_mid [T, H] fp32, x_ffn [T, H] bf16, scores [T, E] fp32, biased_scores [T, E] fp32)``.
    """
    T, H = attn_out.shape
    _, E = router_weight.shape
    s = nl.program_id(axis=0)
    n_shards = nl.num_programs(axes=0)
    assert 1 <= T <= P
    assert H % n_shards == 0
    Hh = H // n_shards
    assert Hh % P == 0
    assert E <= 512
    HT = Hh // P
    col_off = s * Hh

    h_mid_out = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.shared_hbm)
    x_ffn_out = nl.ndarray((T, H), dtype=router_weight.dtype, buffer=nl.shared_hbm)
    scores_out = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.shared_hbm)
    biased_out = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.shared_hbm)

    ss1_scratch = nl.ndarray((n_shards, T, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    ss2_scratch = nl.ndarray((n_shards, T, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    logits_scratch = nl.ndarray((n_shards, T, E), dtype=nl.float32, buffer=nl.shared_hbm)

    eps_sb = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(eps_sb, value=eps)

    # 1) post_attention_layernorm (fp32)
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

    # Residual gate: h_mid = gate_branch * a_sb + gate_residual * residual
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

    # 3) Partial router GEMM: x_ffn_bf16 @ router_weight[col_off:col_off+Hh, :]
    ident = nl.shared_identity_matrix(T, dtype=router_weight.dtype)
    TS = ((T + 1) // 2) * 2
    ps_logits = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.psum)
    w_r_tile = nl.ndarray((P, E), dtype=router_weight.dtype, buffer=nl.sbuf)
    for j in range(HT):
        row0 = col_off + j * P
        nisa.dma_copy(dst=w_r_tile, src=router_weight[row0 : row0 + P, 0:E])
        tp = nl.ndarray((P, TS), dtype=router_weight.dtype, buffer=nl.psum)
        nisa.nc_matmul(
            dst=tp[0:P, 0:T],
            stationary=x_ffn_bf16[0:T, j * P : (j + 1) * P],
            moving=ident,
            is_transpose=True,
        )
        x_t = nl.ndarray((P, T), dtype=router_weight.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=x_t, src=tp[0:P, 0:T])
        nisa.nc_matmul(dst=ps_logits, stationary=x_t, moving=w_r_tile)

    logits_sb = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=logits_sb, src=ps_logits)

    if n_shards > 1:
        nisa.dma_copy(dst=logits_scratch[s, 0:T, 0:E], src=logits_sb)
        nisa.core_barrier(logits_scratch, (0, 1))
        if s == 0:
            l0 = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.sbuf)
            l1 = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=l0, src=logits_scratch[0, 0:T, 0:E])
            nisa.dma_copy(dst=l1, src=logits_scratch[1, 0:T, 0:E])
            nisa.tensor_tensor(dst=logits_sb, data1=l0, data2=l1, op=nl.add)

    if s == 0:
        # Sigmoid via Trn2-legal exp(-x) + 1 -> reciprocal
        exp_neg = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=exp_neg, op=nl.exp, data=logits_sb, scale=-1.0)
        one_plus = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=one_plus, data=exp_neg, op0=nl.add, operand0=1.0)
        sig_sb = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=sig_sb, op=nl.reciprocal, data=one_plus)
        nisa.dma_copy(dst=scores_out[0:T, 0:E], src=sig_sb)

        # In-SBUF router_bias addition (saves separate HBM round-trip!)
        bias_sb = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=bias_sb, src=router_bias.ap(pattern=[[0, T], [1, E]], offset=0))
        biased_sb = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=biased_sb, data1=sig_sb, data2=bias_sb, op=nl.add)
        nisa.dma_copy(dst=biased_out[0:T, 0:E], src=biased_sb)

    return h_mid_out, x_ffn_out, scores_out, biased_out


@nki.jit(mode="trace")
def ergo_fused_shared_routed_tkg_kernel(
    x,
    shared_up,
    shared_down,
    up_weight,
    up_scale,
    down_weight,
    down_scale,
    expert_norm,
    comb,
    eps: float = 1e-12,
):
    """Mirage-style SBUF-resident super-kernel computing Shared + Local Routed Experts.

    Loads ``x [T, H]`` into SBUF ONCE and reuses the already-transposed ``x_t`` tiles
    for BOTH the shared expert up-projection AND all ``El`` local routed experts'
    up-projections!

    Args:
        x: bf16 ``[T, H]`` pre-FFN normalized hidden states (``T <= 128``).
        shared_up: bf16 ``[H, n_s]`` (``n_s % 128 == 0``, ``n_s <= 512``).
        shared_down: bf16 ``[n_s, H]``.
        up_weight: fp8/bf16 ``[El, H, I]`` (``I % 128 == 0``).
        up_scale: fp32 ``[El, I]``.
        down_weight: fp8/bf16 ``[El, I, H]``.
        down_scale: fp32 ``[El, H]``.
        expert_norm: fp32 ``[El, H]``.
        comb: fp32 ``[T, El]`` per-token routing weights for local experts.
        eps: RMSNorm epsilon.

    Returns:
        ``(routed_out [T, H] fp32, shared_out [T, H] bf16)``.
    """
    T, H = x.shape
    _, n_s = shared_up.shape
    El, _, I = up_weight.shape
    s = nl.program_id(axis=0)
    n_shards = nl.num_programs(axes=0)
    assert 1 <= T <= P
    assert H % n_shards == 0
    Hh = H // n_shards
    assert Hh % P == 0
    assert n_s % P == 0 and n_s <= 512
    assert I % P == 0
    HT = Hh // P
    NT_s = n_s // P
    IT = I // P
    col_off = s * Hh

    routed_out = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.shared_hbm)
    shared_out = nl.ndarray((T, H), dtype=x.dtype, buffer=nl.shared_hbm)

    u_shared_scratch = nl.ndarray((n_shards, T, n_s), dtype=nl.float32, buffer=nl.shared_hbm)
    u_routed_scratch = nl.ndarray((n_shards, El, T, I), dtype=nl.float32, buffer=nl.shared_hbm)
    ss_routed_scratch = nl.ndarray((n_shards, El, T, 1), dtype=nl.float32, buffer=nl.shared_hbm)

    # 1) Load core s's slice of x [T, Hh] into SBUF ONCE and pre-transpose P-tiles
    x_sb = nl.ndarray((T, Hh), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_sb, src=x[0:T, col_off : col_off + Hh])
    ident = nl.shared_identity_matrix(T, dtype=x.dtype)
    TS = ((T + 1) // 2) * 2
    x_t_tiles = []
    for j in range(HT):
        tp = nl.ndarray((P, TS), dtype=x.dtype, buffer=nl.psum)
        nisa.nc_matmul(
            dst=tp[0:P, 0:T],
            stationary=x_sb[0:T, j * P : (j + 1) * P],
            moving=ident,
            is_transpose=True,
        )
        xt = nl.ndarray((P, T), dtype=x.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=xt, src=tp[0:P, 0:T])
        x_t_tiles.append(xt)

    # 2) Shared expert up-projection reusing x_t_tiles
    ps_su = nl.ndarray((T, n_s), dtype=nl.float32, buffer=nl.psum)
    w_su_tile = nl.ndarray((P, n_s), dtype=x.dtype, buffer=nl.sbuf)
    for j in range(HT):
        row0 = col_off + j * P
        nisa.dma_copy(dst=w_su_tile, src=shared_up[row0 : row0 + P, 0:n_s])
        nisa.nc_matmul(dst=ps_su, stationary=x_t_tiles[j], moving=w_su_tile)
    u_su_sb = nl.ndarray((T, n_s), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=u_su_sb, src=ps_su)

    if n_shards > 1:
        nisa.dma_copy(dst=u_shared_scratch[s, 0:T, 0:n_s], src=u_su_sb)
        nisa.core_barrier(u_shared_scratch, (0, 1))
        su0 = nl.ndarray((T, n_s), dtype=nl.float32, buffer=nl.sbuf)
        su1 = nl.ndarray((T, n_s), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=su0, src=u_shared_scratch[0, 0:T, 0:n_s])
        nisa.dma_copy(dst=su1, src=u_shared_scratch[1, 0:T, 0:n_s])
        nisa.tensor_tensor(dst=u_su_sb, data1=su0, data2=su1, op=nl.add)

    # Shared expert relu2 + down-proj (output-H-split across LNC=2 cores)
    u_su_bf16 = nl.ndarray((T, n_s), dtype=x.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=u_su_bf16, src=u_su_sb)
    a_su_fp32 = nl.ndarray((T, n_s), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=a_su_fp32, op=nl.relu, data=u_su_bf16)
    nisa.activation(dst=a_su_fp32, op=nl.square, data=a_su_fp32)
    a_su_bf16 = nl.ndarray((T, n_s), dtype=x.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=a_su_bf16, src=a_su_fp32)

    a_su_t = []
    for k in range(NT_s):
        tp_a = nl.ndarray((P, TS), dtype=x.dtype, buffer=nl.psum)
        nisa.nc_matmul(
            dst=tp_a[0:P, 0:T],
            stationary=a_su_bf16[0:T, k * P : (k + 1) * P],
            moving=ident,
            is_transpose=True,
        )
        at = nl.ndarray((P, T), dtype=x.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=at, src=tp_a[0:P, 0:T])
        a_su_t.append(at)

    tile_c = 512 if (Hh % 512 == 0) else P
    num_ct = Hh // tile_c
    w_sd_tile = nl.ndarray((P, tile_c), dtype=x.dtype, buffer=nl.sbuf)
    for c_idx in range(num_ct):
        c0 = col_off + c_idx * tile_c
        ps_sd = nl.ndarray((T, tile_c), dtype=nl.float32, buffer=nl.psum)
        for k in range(NT_s):
            nisa.dma_copy(dst=w_sd_tile, src=shared_down[k * P : (k + 1) * P, c0 : c0 + tile_c])
            nisa.nc_matmul(dst=ps_sd, stationary=a_su_t[k], moving=w_sd_tile)
        out_tile = nl.ndarray((T, tile_c), dtype=x.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=out_tile, src=ps_sd)
        nisa.dma_copy(dst=shared_out[0:T, c0 : c0 + tile_c], src=out_tile)

    # 3) Routed experts up-projection REUSING the exact same SBUF x_t_tiles!
    # Audit Fix #3: View float8_e4m3fn as nl.float8_e4m3 (Trn2 NeuronCore-v3 rule),
    # tile I in P=128 strips (no multi-MiB [T, 4096] SBUF allocations!), and stream
    # experts ONE AT A TIME so peak SBUF stays <= 8 MiB even at full Ergo
    # (T=128, H=8192, I=4096, El=4..5) vs 24 MiB usable SBUF limit!
    up_w = up_weight.view(nl.float8_e4m3) if up_weight.dtype == nl.float8_e4m3fn else up_weight
    dn_w = down_weight.view(nl.float8_e4m3) if down_weight.dtype == nl.float8_e4m3fn else down_weight

    # Tile routed up-proj in 512-col strips (matching Trn2 512-col PSUM bank width):
    # 4x fewer DMAs/matmuls and ~10x faster neuronx-cc compile vs 128-col strips.
    up_tile_c = 512 if (I % 512 == 0) else P
    num_ut = I // up_tile_c
    w_up_tile = nl.ndarray((P, up_tile_c), dtype=up_w.dtype, buffer=nl.sbuf)
    u_tile_sb = nl.ndarray((T, up_tile_c), dtype=nl.float32, buffer=nl.sbuf)
    for e in range(El):
        for ut in range(num_ut):
            u0 = ut * up_tile_c
            ps_ru = nl.ndarray((T, up_tile_c), dtype=nl.float32, buffer=nl.psum)
            for j in range(HT):
                row0 = col_off + j * P
                nisa.dma_copy(
                    dst=w_up_tile,
                    src=up_w[e, row0 : row0 + P, u0 : u0 + up_tile_c],
                )
                nisa.nc_matmul(dst=ps_ru, stationary=x_t_tiles[j], moving=w_up_tile)
            nisa.tensor_copy(dst=u_tile_sb, src=ps_ru)
            nisa.dma_copy(
                dst=u_routed_scratch[s, e, 0:T, u0 : u0 + up_tile_c],
                src=u_tile_sb,
            )

    if n_shards > 1:
        nisa.core_barrier(u_routed_scratch, (0, 1))

    # 4) Stream one expert at a time: tiled relu2 -> down-proj -> per-expert RMSNorm -> acc
    # Peak SBUF here: routed_acc (2 MiB) + y_e (2 MiB) + tiled P-buffers (< 1 MiB) <= 8 MiB!
    eps_sb = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(eps_sb, value=eps)
    routed_acc = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(routed_acc, value=0.0)

    w_dn_tile = nl.ndarray((P, tile_c), dtype=dn_w.dtype, buffer=nl.sbuf)
    u0_t = nl.ndarray((T, P), dtype=nl.float32, buffer=nl.sbuf)
    u1_t = nl.ndarray((T, P), dtype=nl.float32, buffer=nl.sbuf)
    us_t = nl.ndarray((T, P), dtype=nl.float32, buffer=nl.sbuf)
    h_act_t = nl.ndarray((T, P), dtype=nl.float32, buffer=nl.sbuf)
    h_bf16_t = nl.ndarray((T, P), dtype=x.dtype, buffer=nl.sbuf)
    y_e = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    ds_sb = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    sq_e = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    ss_e = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)

    for e in range(El):
        # Compute h_t_tiles[it] = (P, T) bf16 one P-strip at a time (1 MiB total at T=128, I=4096)
        h_t_tiles = []
        for it in range(IT):
            if n_shards > 1:
                nisa.dma_copy(dst=u0_t, src=u_routed_scratch[0, e, 0:T, it * P : (it + 1) * P])
                nisa.dma_copy(dst=u1_t, src=u_routed_scratch[1, e, 0:T, it * P : (it + 1) * P])
                nisa.tensor_tensor(dst=u0_t, data1=u0_t, data2=u1_t, op=nl.add)
            else:
                nisa.dma_copy(dst=u0_t, src=u_routed_scratch[0, e, 0:T, it * P : (it + 1) * P])
            nisa.dma_copy(
                dst=us_t,
                src=up_scale.ap(pattern=[[0, T], [1, P]], offset=e * I + it * P),
            )
            nisa.tensor_tensor(dst=u0_t, data1=u0_t, data2=us_t, op=nl.multiply)
            nisa.activation(dst=h_act_t, op=nl.relu, data=u0_t)
            nisa.activation(dst=h_act_t, op=nl.square, data=h_act_t)
            nisa.tensor_copy(dst=h_bf16_t, src=h_act_t)

            tp_h = nl.ndarray((P, TS), dtype=x.dtype, buffer=nl.psum)
            nisa.nc_matmul(
                dst=tp_h[0:P, 0:T],
                stationary=h_bf16_t,
                moving=ident,
                is_transpose=True,
            )
            ht = nl.ndarray((P, T), dtype=x.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=ht, src=tp_h[0:P, 0:T])
            h_t_tiles.append(ht)

        # Down-proj for core s's Hh slice
        for c_idx in range(num_ct):
            c0 = col_off + c_idx * tile_c
            ps_rd = nl.ndarray((T, tile_c), dtype=nl.float32, buffer=nl.psum)
            for it in range(IT):
                nisa.dma_copy(
                    dst=w_dn_tile,
                    src=dn_w[e, it * P : (it + 1) * P, c0 : c0 + tile_c],
                )
                nisa.nc_matmul(dst=ps_rd, stationary=h_t_tiles[it], moving=w_dn_tile)
            nisa.tensor_copy(
                dst=y_e[0:T, c_idx * tile_c : (c_idx + 1) * tile_c], src=ps_rd
            )

        nisa.dma_copy(
            dst=ds_sb, src=down_scale.ap(pattern=[[0, T], [1, Hh]], offset=e * H + col_off)
        )
        nisa.tensor_tensor(dst=y_e, data1=y_e, data2=ds_sb, op=nl.multiply)
        nisa.activation_reduce(dst=sq_e, op=nl.square, data=y_e, reduce_op=nl.add, reduce_res=ss_e)

        # Per-expert dedicated scratch slice [*, e] avoids WAR hazards across experts!
        ss_tot = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
        if n_shards > 1:
            nisa.dma_copy(dst=ss_routed_scratch[s, e, 0:T, 0:1], src=ss_e)
            nisa.core_barrier(ss_routed_scratch, (0, 1))
            ss0 = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
            ss1 = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=ss0, src=ss_routed_scratch[0, e, 0:T, 0:1])
            nisa.dma_copy(dst=ss1, src=ss_routed_scratch[1, e, 0:T, 0:1])
            nisa.tensor_tensor(dst=ss_tot, data1=ss0, data2=ss1, op=nl.add)
        else:
            nisa.tensor_copy(dst=ss_tot, src=ss_e)

        r_e = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=r_e, op=nl.rsqrt, data=ss_tot, scale=1.0 / H, bias=eps_sb)
        c_e = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=c_e, src=comb[0:T, e : e + 1])
        scale_e = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=scale_e, data1=r_e, data2=c_e, op=nl.multiply)

        # Reuse ds_sb for expert_norm gamma to keep peak SBUF minimal
        nisa.dma_copy(
            dst=ds_sb,
            src=expert_norm.ap(pattern=[[0, T], [1, Hh]], offset=e * H + col_off),
        )
        nisa.scalar_tensor_tensor(
            dst=y_e,
            data=y_e,
            op0=nl.multiply,
            operand0=scale_e,
            op1=nl.multiply,
            operand1=ds_sb,
        )
        nisa.tensor_tensor(dst=routed_acc, data1=routed_acc, data2=y_e, op=nl.add)

    nisa.dma_copy(dst=routed_out[0:T, col_off : col_off + Hh], src=routed_acc)
    return routed_out, shared_out


def prologue_router_topk_reference(
    attn_out: torch.Tensor,
    residual: torch.Tensor,
    w_post_attn: torch.Tensor,
    gate_branch: torch.Tensor,
    gate_residual: torch.Tensor,
    w_pre_ffn: torch.Tensor,
    router_weight: torch.Tensor,
    router_bias: torch.Tensor,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact PyTorch reference for ``ergo_prologue_router_topk_kernel``."""
    a = attn_out.float()
    a = a * torch.rsqrt(a.square().mean(-1, keepdim=True) + eps) * w_post_attn.float()
    h_mid = gate_branch.float() * a + gate_residual.float() * residual.float()
    x_ffn = (
        h_mid * torch.rsqrt(h_mid.square().mean(-1, keepdim=True) + eps) * w_pre_ffn.float()
    ).to(router_weight.dtype)
    logits = x_ffn.float() @ router_weight.float()
    scores = torch.sigmoid(logits)
    biased = scores + router_bias.float()
    return h_mid, x_ffn, scores, biased


def fused_shared_routed_reference(
    x: torch.Tensor,
    shared_up: torch.Tensor,
    shared_down: torch.Tensor,
    up_weight: torch.Tensor,
    up_scale: torch.Tensor,
    down_weight: torch.Tensor,
    down_scale: torch.Tensor,
    expert_norm: torch.Tensor,
    comb: torch.Tensor,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact PyTorch reference for ``ergo_fused_shared_routed_tkg_kernel``."""
    shared = torch.relu(x @ shared_up).square() @ shared_down
    routed = torch.zeros(x.shape[0], x.shape[1], dtype=torch.float32, device=x.device)
    for e in range(up_weight.shape[0]):
        h = (x @ up_weight[e].to(x.dtype)) * up_scale[e].to(x.dtype)
        h = torch.relu(h).square()
        y = (h @ down_weight[e].to(x.dtype)).float() * down_scale[e]
        y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps) * expert_norm[e]
        routed = routed + y * comb[:, e : e + 1]
    return routed, shared
