# SPDX-License-Identifier: Apache-2.0
"""Ergo MoE decode (TKG) and mid-T (T <= 128) NKI kernels for Trainium 2.

Kernels:
1. ``ergo_moe_tkg_ctl_kernel``: Column-tiled busy-expert decode kernel (unfused
   epilogue, returns ``[n_shards, E, T, H]``) for ``T <= 32``.
2. ``ergo_moe_tkg_ctl_fused_kernel`` (K2): Same column-tiled busy-expert decode
   kernel with an in-kernel LNC=2 H-split epilogue (down_scale -> per-expert
   fp32 RMSNorm across full H -> comb * expert_norm -> accumulate), writing a
   single ``[T, H]`` fp32 tensor to HBM.
3. ``ergo_moe_mid_t_kernel`` (K3): Static 4-expert ("Dense-4") kernel for
   ``T <= 128`` (default crossover ``T >= 33``). Eliminates dynamic ``fori_loop``
   overhead, streams each FP8 weight tile once from HBM and reuses it across all
   ``ceil(T / 32)`` token strips, supports optional W8A8 ``double_row`` up-proj,
   and runs the K2 LNC=2 H-split fused epilogue directly in SBUF.

Hardware guardrails (Trn2 / NeuronCore-v3):
* Standalone ``nki`` / ``nki.language`` / ``nki.isa`` only.
* No Trn3-only instructions (``nc_matmul_mx``, ``quantize_mx``, ``exponential``).
* FP8 expert weights are viewed as ``nl.float8_e4m3`` (lossless for Ergo since
  rebased MXFP4->FP8 magnitudes never exceed ``6 * 2^5 = 192 <= 240``).
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

P = 128          # partitions / PE rows
CT = 32          # PE column tile width (<= 32 tokens per tile)
CT_N = 512       # moving columns per matmul = one 2 KB fp32 PSUM bank
UP_G = 4         # H tiles per up-weight DMA


def _transpose_tiles(dst, src, ident, n, T):
    """dst[p, j, t] = src[t, j * P + p] for j < n: PE transposes, batched so that
    one PSUM bank (2 KB per partition) collects many and one copy drains it.
    PSUM writes must be 4-byte aligned, so a bf16 slot is at least 2 wide."""
    elem_bytes = 1 if src.dtype == nl.float8_e4m3 else 2
    align = 4 // elem_bytes
    TS = ((T + align - 1) // align) * align
    per_bank = min(n, (2048 // elem_bytes) // TS)
    for j0 in range(0, n, per_bank):
        nb = min(per_bank, n - j0)
        tp = nl.ndarray((P, nb, TS), dtype=src.dtype, buffer=nl.psum)
        for jj in range(nb):
            j = j0 + jj
            nisa.nc_matmul(
                dst=tp[0:P, jj, 0:T],
                stationary=src[0:T, j * P : (j + 1) * P],
                moving=ident,
                is_transpose=True,
            )
        nisa.tensor_copy(dst=dst[0:P, j0 : j0 + nb, 0:T], src=tp[0:P, 0:nb, 0:T])


def _resolve_dge(dge: str):
    mode = {
        "auto": nisa.dge_mode.unknown,
        "hw": nisa.dge_mode.hwdge,
        "hw2": nisa.dge_mode.hwdge,
    }[dge]
    engines = (
        [nisa.engine.sync, nisa.engine.scalar]
        if dge == "hw2"
        else [nisa.engine.unknown, nisa.engine.unknown]
    )
    return mode, engines


def _alloc_epilogue_bufs(T, Hh):
    """Pre-allocate compact SBUF scratch for ``_lnc2_epilogue_accumulate``.

    Reuses a single ``tmp_half`` buffer across ``y_other``, ``down_scale``,
    ``sq_half``, and ``expert_norm`` (2 ``[T, Hh]`` SBUF tiles instead of 5,
    saving 48 KB/partition at ``T=32, Hh=4096``) and keeps all SBUF allocations
    outside ``nl.fori_loop`` (required by ``neuronx-cc`` BIR memref liveness).
    """
    return {
        "y_half": nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf),
        "tmp_half": nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf),
        "ss_local": nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf),
        "ss0": nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf),
        "ss1": nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf),
        "ss_tot": nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf),
        "r": nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf),
    }


def _lnc2_epilogue_accumulate(
    y_sb,
    routed_acc,
    y_scratch,
    ss_scratch,
    down_scale,
    expert_norm,
    comb_e,
    eps_sb,
    s,
    n_shards,
    T,
    H,
    expert_offset=None,
    static_expert_idx=None,
    epi_bufs=None,
):
    """K2 in-kernel LNC=2 H-split epilogue for one expert.

    Exchanges the two physical cores' ``[T, H]`` partial down-projection sums
    via a compact single-expert ``y_scratch`` in ``nl.shared_hbm``, then each
    core ``s`` owns half of ``H`` (``Hh = H // n_shards``):
      1. ``y_half = (y_0_half + y_1_half) * down_scale_half``
      2. local sum-of-squares ``ss_s = sum(y_half^2)`` -> exchange ``[2, T, 1]``
      3. ``r = rsqrt((ss_0 + ss_1) / H + eps) * comb_e``
      4. ``routed_acc += y_half * r * expert_norm_half``
    """
    Hh = H // n_shards
    col_off = s * Hh
    if epi_bufs is None:
        epi_bufs = _alloc_epilogue_bufs(T, Hh)

    y_half = epi_bufs["y_half"]
    tmp_half = epi_bufs["tmp_half"]
    ss_local = epi_bufs["ss_local"]
    ss0 = epi_bufs["ss0"]
    ss1 = epi_bufs["ss1"]
    ss_tot = epi_bufs["ss_tot"]
    r = epi_bufs["r"]

    if n_shards > 1:
        nisa.dma_copy(dst=y_scratch[s, 0:T, 0:H], src=y_sb)
        nisa.core_barrier(y_scratch, (0, 1))
        nisa.dma_copy(dst=y_half, src=y_scratch[0, 0:T, col_off : col_off + Hh])
        nisa.dma_copy(dst=tmp_half, src=y_scratch[1, 0:T, col_off : col_off + Hh])
        nisa.tensor_tensor(dst=y_half, data1=y_half, data2=tmp_half, op=nl.add)
    else:
        nisa.tensor_copy(dst=y_half, src=y_sb[0:T, 0:Hh])

    # Load down_scale[e, col_off : col_off + Hh] into tmp_half and apply
    if expert_offset is not None:
        nisa.dma_copy(
            dst=tmp_half,
            src=down_scale.ap(
                pattern=[[0, T], [1, Hh]],
                offset=col_off,
                scalar_offset=expert_offset,
                indirect_dim=0,
            ),
        )
    else:
        e_off = static_expert_idx * H + col_off
        nisa.dma_copy(
            dst=tmp_half,
            src=down_scale.ap(pattern=[[0, T], [1, Hh]], offset=e_off),
        )
    nisa.tensor_tensor(dst=y_half, data1=y_half, data2=tmp_half, op=nl.multiply)

    # Local sum of squares over Hh columns (reuse tmp_half as sq_half)
    nisa.activation_reduce(
        dst=tmp_half,
        op=nl.square,
        data=y_half,
        reduce_op=nl.add,
        reduce_res=ss_local,
    )

    if n_shards > 1:
        nisa.dma_copy(dst=ss_scratch[s, 0:T, 0:1], src=ss_local)
        nisa.core_barrier(ss_scratch, (0, 1))
        nisa.dma_copy(dst=ss0, src=ss_scratch[0, 0:T, 0:1])
        nisa.dma_copy(dst=ss1, src=ss_scratch[1, 0:T, 0:1])
        nisa.tensor_tensor(dst=ss_tot, data1=ss0, data2=ss1, op=nl.add)
    else:
        nisa.tensor_copy(dst=ss_tot, src=ss_local)

    # r = rsqrt(ss_tot / H + eps) * comb_e
    nisa.activation(dst=r, op=nl.rsqrt, data=ss_tot, scale=1.0 / H, bias=eps_sb)
    nisa.tensor_tensor(dst=r, data1=r, data2=comb_e, op=nl.multiply)

    # Load expert_norm[e, col_off : col_off + Hh] into tmp_half and accumulate
    if expert_offset is not None:
        nisa.dma_copy(
            dst=tmp_half,
            src=expert_norm.ap(
                pattern=[[0, T], [1, Hh]],
                offset=col_off,
                scalar_offset=expert_offset,
                indirect_dim=0,
            ),
        )
    else:
        e_off = static_expert_idx * H + col_off
        nisa.dma_copy(
            dst=tmp_half,
            src=expert_norm.ap(pattern=[[0, T], [1, Hh]], offset=e_off),
        )

    # routed_acc += y_half * r * expert_norm_half
    nisa.scalar_tensor_tensor(
        dst=y_half,
        data=y_half,
        op0=nl.multiply,
        operand0=r,
        op1=nl.multiply,
        operand1=tmp_half,
    )
    nisa.tensor_tensor(dst=routed_acc, data1=routed_acc, data2=y_half, op=nl.add)


@nki.jit(mode="trace")
def ergo_moe_tkg_ctl_kernel(
    x,
    ids,
    count,
    up_weight,
    up_scale,
    down_weight,
    dge: str = "hw2",
    nbuf: int = 6,
):
    """Column-tiled decode kernel with one loop over busy experts only (unfused).

    Returns fp32 ``[n_shards, E, T, H]``. Retained as the unfused baseline when
    ``VLLM_NEURON_ERGO_FUSED_EPILOGUE=0``.
    """
    T, H = x.shape
    E, _, I = up_weight.shape
    s = nl.program_id(axis=0)
    n_shards = nl.num_programs(axes=0)
    Ih = I // n_shards
    HT, IT = H // P, Ih // P
    NQ = Ih // CT_N
    HQ = H // CT_N
    QB = P // CT
    assert T <= CT and NQ <= QB and HQ % QB == 0 and HT % UP_G == 0

    f8 = nl.float8_e4m3
    up_w = up_weight.view(f8)
    dn_w = down_weight.view(f8)
    out = nl.ndarray((n_shards, E, T, H), dtype=nl.float32, buffer=nl.shared_hbm)
    mode, engines = _resolve_dge(dge)

    x_sb = nl.ndarray((T, H), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_sb, src=x)
    ident = nl.shared_identity_matrix(T, dtype=x.dtype)
    xT = nl.ndarray((P, HT, T), dtype=x.dtype, buffer=nl.sbuf)
    _transpose_tiles(xT, x_sb, ident, HT, T)

    ids_sb = nl.ndarray((1, E, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ids_sb, src=ids)
    cnt_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cnt_sb, src=count)
    cnt = nisa.register_alloc()
    nisa.register_load(cnt, cnt_sb[0:1, 0:1])
    cur = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)

    wu = [nl.ndarray((P, UP_G, Ih), dtype=f8, buffer=nl.sbuf) for _ in range(nbuf)]
    wd = [nl.ndarray((P, H), dtype=f8, buffer=nl.sbuf) for _ in range(nbuf)]
    usb = nl.ndarray((T, Ih), dtype=nl.float32, buffer=nl.sbuf)
    hpre = nl.ndarray((T, Ih), dtype=nl.float32, buffer=nl.sbuf)
    h = nl.ndarray((T, Ih), dtype=x.dtype, buffer=nl.sbuf)
    hT = nl.ndarray((P, IT, T), dtype=x.dtype, buffer=nl.sbuf)
    y = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.sbuf)

    def body(i):
        nisa.tensor_copy(dst=cur, src=ids_sb.select(1, i))
        nisa.dma_copy(
            dst=usb,
            src=up_scale.ap(
                pattern=[[0, T], [1, Ih]],
                offset=s * Ih,
                scalar_offset=cur,
                indirect_dim=0,
            ),
        )
        ps_up = nl.ndarray((P, CT_N), dtype=nl.float32, buffer=nl.psum)
        for g in range(HT // UP_G):
            buf = wu[g % nbuf]
            nisa.dma_copy(
                dst=buf,
                src=up_w.ap(
                    pattern=[[I, P], [P * I, UP_G], [1, Ih]],
                    offset=g * UP_G * P * I + s * Ih,
                    scalar_offset=cur,
                    indirect_dim=0,
                ),
                dge_mode=mode,
                engine=engines[g % 2],
            )
            for jj in range(UP_G):
                j = g * UP_G + jj
                for q in range(NQ):
                    nisa.nc_matmul(
                        dst=ps_up[q * CT : q * CT + T, 0:CT_N],
                        stationary=xT[0:P, j, 0:T],
                        moving=buf[0:P, jj, q * CT_N : (q + 1) * CT_N],
                        tile_position=(0, q * CT),
                        tile_size=(P, CT),
                    )
        for q in range(NQ):
            cols = slice(q * CT_N, (q + 1) * CT_N)
            nisa.tensor_tensor(
                dst=hpre[0:T, cols],
                data1=ps_up[q * CT : q * CT + T, 0:CT_N],
                data2=usb[0:T, cols],
                op=nl.multiply,
            )
        nisa.activation(dst=hpre, op=nl.relu, data=hpre)
        nisa.activation(dst=h, op=nl.square, data=hpre)
        _transpose_tiles(hT, h, ident, IT, T)

        ps_dn = [
            nl.ndarray((P, CT_N), dtype=nl.float32, buffer=nl.psum)
            for _ in range(HQ // QB)
        ]
        for it in range(IT):
            buf = wd[it % nbuf]
            nisa.dma_copy(
                dst=buf,
                src=dn_w.ap(
                    pattern=[[H, P], [1, H]],
                    offset=(s * Ih + it * P) * H,
                    scalar_offset=cur,
                    indirect_dim=0,
                ),
                dge_mode=mode,
                engine=engines[it % 2],
            )
            for k in range(HQ):
                q = k % QB
                nisa.nc_matmul(
                    dst=ps_dn[k // QB][q * CT : q * CT + T, 0:CT_N],
                    stationary=hT[0:P, it, 0:T],
                    moving=buf[0:P, k * CT_N : (k + 1) * CT_N],
                    tile_position=(0, q * CT),
                    tile_size=(P, CT),
                )
        for k in range(HQ):
            q = k % QB
            nisa.tensor_copy(
                dst=y[0:T, k * CT_N : (k + 1) * CT_N],
                src=ps_dn[k // QB][q * CT : q * CT + T, 0:CT_N],
            )
        nisa.dma_copy(
            dst=out.ap(
                pattern=[[H, T], [1, H]],
                offset=s * E * T * H,
                scalar_offset=cur,
                indirect_dim=1,
            ),
            src=y,
        )

    nl.fori_loop(0, cnt, body)
    return out


@nki.jit(mode="trace")
def ergo_moe_tkg_ctl_fused_kernel(
    x,
    ids,
    count,
    up_weight,
    up_scale,
    down_weight,
    down_scale,
    expert_norm,
    comb,
    eps: float = 1e-12,
    dge: str = "hw2",
    nbuf: int = 6,
):
    """Column-tiled decode kernel with K2 in-kernel LNC=2 H-split epilogue.

    Eliminates the ``[2, E, T, H]`` HBM partial write and ~10 unfused PyTorch
    epilogue passes by reducing each active expert's down-projection across the
    2 physical cores via a single-expert ``[2, T, H]`` scratchpad, applying
    ``down_scale``, full-``H`` fp32 RMSNorm, ``comb``, and ``expert_norm``, and
    accumulating in SBUF before one final ``[T, H]`` DMA write.

    Args:
        x: bf16 ``[T, H]`` tokens, ``T <= 32``.
        ids: int32 ``[1, E, 1]`` busy expert indices first.
        count: int32 ``[1, 1]`` number of busy experts.
        up_weight: FP8 ``[E, H, I]``; up_scale: fp32 ``[E, I]``.
        down_weight: FP8 ``[E, I, H]``; down_scale: fp32 ``[E, H]``.
        expert_norm: fp32 ``[E, H]``.
        comb: fp32 ``[T, E]`` routing weights (0 for inactive/padded).
        eps: RMSNorm epsilon (``1e-12`` for Ergo).
        dge: DGE mode (``"hw2"``, ``"hw"``, ``"auto"``).
        nbuf: weight buffer count per projection.

    Returns:
        fp32 ``[T, H]``: accumulated routed expert output for this core's local experts.
    """
    T, H = x.shape
    E, _, I = up_weight.shape
    s = nl.program_id(axis=0)
    n_shards = nl.num_programs(axes=0)
    Ih = I // n_shards
    Hh = H // n_shards
    HT, IT = H // P, Ih // P
    NQ = Ih // CT_N
    HQ = H // CT_N
    QB = P // CT
    assert T <= CT and NQ <= QB and HQ % QB == 0 and HT % UP_G == 0
    assert H % n_shards == 0

    f8 = nl.float8_e4m3
    up_w = up_weight.view(f8)
    dn_w = down_weight.view(f8)
    mode, engines = _resolve_dge(dge)

    out = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.shared_hbm)
    y_scratch = nl.ndarray((n_shards, T, H), dtype=nl.float32, buffer=nl.shared_hbm)
    ss_scratch = nl.ndarray((n_shards, T, 1), dtype=nl.float32, buffer=nl.shared_hbm)

    x_sb = nl.ndarray((T, H), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_sb, src=x)
    ident = nl.shared_identity_matrix(T, dtype=x.dtype)
    xT = nl.ndarray((P, HT, T), dtype=x.dtype, buffer=nl.sbuf)
    _transpose_tiles(xT, x_sb, ident, HT, T)

    ids_sb = nl.ndarray((1, E, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ids_sb, src=ids)
    cnt_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cnt_sb, src=count)
    cnt = nisa.register_alloc()
    nisa.register_load(cnt, cnt_sb[0:1, 0:1])
    cur = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)

    eps_sb = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(eps_sb, value=eps)
    routed_acc = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(routed_acc, value=0.0)
    comb_e = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    epi_bufs = _alloc_epilogue_bufs(T, Hh)

    wu = [nl.ndarray((P, UP_G, Ih), dtype=f8, buffer=nl.sbuf) for _ in range(nbuf)]
    wd = [nl.ndarray((P, H), dtype=f8, buffer=nl.sbuf) for _ in range(nbuf)]
    usb = nl.ndarray((T, Ih), dtype=nl.float32, buffer=nl.sbuf)
    hpre = nl.ndarray((T, Ih), dtype=nl.float32, buffer=nl.sbuf)
    h = nl.ndarray((T, Ih), dtype=x.dtype, buffer=nl.sbuf)
    hT = nl.ndarray((P, IT, T), dtype=x.dtype, buffer=nl.sbuf)
    y = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.sbuf)

    def body(i):
        nisa.tensor_copy(dst=cur, src=ids_sb.select(1, i))
        nisa.dma_copy(
            dst=usb,
            src=up_scale.ap(
                pattern=[[0, T], [1, Ih]],
                offset=s * Ih,
                scalar_offset=cur,
                indirect_dim=0,
            ),
        )
        ps_up = nl.ndarray((P, CT_N), dtype=nl.float32, buffer=nl.psum)
        for g in range(HT // UP_G):
            buf = wu[g % nbuf]
            nisa.dma_copy(
                dst=buf,
                src=up_w.ap(
                    pattern=[[I, P], [P * I, UP_G], [1, Ih]],
                    offset=g * UP_G * P * I + s * Ih,
                    scalar_offset=cur,
                    indirect_dim=0,
                ),
                dge_mode=mode,
                engine=engines[g % 2],
            )
            for jj in range(UP_G):
                j = g * UP_G + jj
                for q in range(NQ):
                    nisa.nc_matmul(
                        dst=ps_up[q * CT : q * CT + T, 0:CT_N],
                        stationary=xT[0:P, j, 0:T],
                        moving=buf[0:P, jj, q * CT_N : (q + 1) * CT_N],
                        tile_position=(0, q * CT),
                        tile_size=(P, CT),
                    )
        for q in range(NQ):
            cols = slice(q * CT_N, (q + 1) * CT_N)
            nisa.tensor_tensor(
                dst=hpre[0:T, cols],
                data1=ps_up[q * CT : q * CT + T, 0:CT_N],
                data2=usb[0:T, cols],
                op=nl.multiply,
            )
        nisa.activation(dst=hpre, op=nl.relu, data=hpre)
        nisa.activation(dst=h, op=nl.square, data=hpre)
        _transpose_tiles(hT, h, ident, IT, T)

        ps_dn = [
            nl.ndarray((P, CT_N), dtype=nl.float32, buffer=nl.psum)
            for _ in range(HQ // QB)
        ]
        for it in range(IT):
            buf = wd[it % nbuf]
            nisa.dma_copy(
                dst=buf,
                src=dn_w.ap(
                    pattern=[[H, P], [1, H]],
                    offset=(s * Ih + it * P) * H,
                    scalar_offset=cur,
                    indirect_dim=0,
                ),
                dge_mode=mode,
                engine=engines[it % 2],
            )
            for k in range(HQ):
                q = k % QB
                nisa.nc_matmul(
                    dst=ps_dn[k // QB][q * CT : q * CT + T, 0:CT_N],
                    stationary=hT[0:P, it, 0:T],
                    moving=buf[0:P, k * CT_N : (k + 1) * CT_N],
                    tile_position=(0, q * CT),
                    tile_size=(P, CT),
                )
        for k in range(HQ):
            q = k % QB
            nisa.tensor_copy(
                dst=y[0:T, k * CT_N : (k + 1) * CT_N],
                src=ps_dn[k // QB][q * CT : q * CT + T, 0:CT_N],
            )

        # Load this expert's routing weights comb[:, cur] -> [T, 1]
        nisa.dma_copy(
            dst=comb_e,
            src=comb.ap(
                pattern=[[E, T], [1, 1]],
                offset=0,
                scalar_offset=cur,
                indirect_dim=1,
            ),
        )
        _lnc2_epilogue_accumulate(
            y_sb=y,
            routed_acc=routed_acc,
            y_scratch=y_scratch,
            ss_scratch=ss_scratch,
            down_scale=down_scale,
            expert_norm=expert_norm,
            comb_e=comb_e,
            eps_sb=eps_sb,
            s=s,
            n_shards=n_shards,
            T=T,
            H=H,
            expert_offset=cur,
            epi_bufs=epi_bufs,
        )

    nl.fori_loop(0, cnt, body)
    nisa.dma_copy(dst=out[0:T, s * Hh : (s + 1) * Hh], src=routed_acc)
    if n_shards > 1:
        nisa.core_barrier(out, (0, 1))
    return out


@nki.jit(mode="trace")
def ergo_moe_mid_t_kernel(
    x,
    up_weight,
    up_scale,
    down_weight,
    down_scale,
    expert_norm,
    comb,
    eps: float = 1e-12,
    dge: str = "hw2",
    nbuf: int = 6,
    up_fp8: bool = False,
):
    """Mid-T "Dense-4" NKI kernel (K3) covering ``1 <= T <= 128``.

    Eliminates the 6-7x latency cliff for ``T in [33, 128]`` (batched decode,
    speculative verification, and the ``T = 128`` prefill bucket) and replaces
    dynamic ``fori_loop``s with a static loop over all ``E`` local experts:

    * Splits ``T`` into ``NT = ceil(T / 32) <= 4`` strips of up to ``CT = 32``
      tokens and pre-transposes all strips into SBUF.
    * Within each expert ``e``, DMAs each FP8 weight tile ``wu`` and ``wd``
      **once** from HBM and loops ``nt in range(NT)`` across the 4x32 PE column
      tiles while the weight tile stays resident in SBUF.
    * Optional ``up_fp8=True`` dynamically quantizes ``x`` per token row
      (``scale = max(|x_t|) / 224.0``) to ``nl.float8_e4m3`` and runs W8A8
      ``perf_mode=double_row`` on the up-projection so ``T`` up to 128 stays
      HBM-DMA-bound.
    * Runs the K2 LNC=2 H-split epilogue in-kernel, writing a single fp32
      ``[T, H]`` output tensor to HBM.
    """
    T, H = x.shape
    E, _, I = up_weight.shape
    s = nl.program_id(axis=0)
    n_shards = nl.num_programs(axes=0)
    Ih = I // n_shards
    Hh = H // n_shards
    HT, IT = H // P, Ih // P
    NQ = Ih // CT_N
    HQ = H // CT_N
    QB = P // CT
    assert 1 <= T <= P and NQ <= QB and HQ % QB == 0 and HT % UP_G == 0
    assert H % n_shards == 0

    f8 = nl.float8_e4m3
    up_w = up_weight.view(f8)
    dn_w = down_weight.view(f8)
    mode, engines = _resolve_dge(dge)

    out = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.shared_hbm)
    y_scratch = nl.ndarray((n_shards, T, H), dtype=nl.float32, buffer=nl.shared_hbm)
    ss_scratch = nl.ndarray((n_shards, T, 1), dtype=nl.float32, buffer=nl.shared_hbm)

    # Pre-transpose all NT = ceil(T / CT) token strips of x once before the expert loop.
    # Each strip is loaded into a partition-0 SBUF tile [tw, H] so nc_matmul transpose
    # satisfies Trn2's requirement that stationary & moving start at the same partition.
    NT = (T + CT - 1) // CT
    strip_bounds = [(nt * CT, min(CT, T - nt * CT)) for nt in range(NT)]
    idents_dn = [nl.shared_identity_matrix(tw, dtype=x.dtype) for _, tw in strip_bounds]

    xT_strips = []
    xT_fp8 = nl.ndarray((P, HT, T), dtype=f8, buffer=nl.sbuf) if up_fp8 else None
    x_scale_strips = []
    for nt, (t0, tw) in enumerate(strip_bounds):
        x_strip = nl.ndarray((tw, H), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=x_strip, src=x[t0 : t0 + tw, 0:H])
        if up_fp8:
            x_abs = nl.ndarray((tw, H), dtype=nl.float32, buffer=nl.sbuf)
            x_amax = nl.ndarray((tw, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=x_abs, data=x_strip, op0=nl.multiply, operand0=1.0)
            # Trn2 Scalar Engine activation_reduce only fuses 'add', never 'max'.
            nisa.activation(dst=x_abs, op=nl.abs, data=x_abs)
            nisa.tensor_reduce(dst=x_amax, op=nl.max, data=x_abs, axis=1)
            min_scale = nl.ndarray((tw, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(min_scale, value=1e-12)
            x_scale_s = nl.ndarray((tw, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=x_scale_s, data=x_amax, op0=nl.multiply, operand0=1.0 / 224.0
            )
            nisa.tensor_tensor(
                dst=x_scale_s, data1=x_scale_s, data2=min_scale, op=nl.maximum
            )
            x_scale_strips.append(x_scale_s)
            inv_scale = nl.ndarray((tw, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=inv_scale, op=nl.reciprocal, data=x_scale_s)
            # Scale into BF16, transpose in BF16 (2-byte PE stride), then cast to f8.
            x_up_s = nl.ndarray((tw, H), dtype=x.dtype, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=x_up_s, data=x_strip, op0=nl.multiply, operand0=inv_scale)
            xT_bf16 = nl.ndarray((P, HT, tw), dtype=x.dtype, buffer=nl.sbuf)
            _transpose_tiles(xT_bf16, x_up_s, idents_dn[nt], HT, tw)
            nisa.tensor_copy(dst=xT_fp8[0:P, 0:HT, t0 : t0 + tw], src=xT_bf16)
        else:
            xT_nt = nl.ndarray((P, HT, tw), dtype=x.dtype, buffer=nl.sbuf)
            _transpose_tiles(xT_nt, x_strip, idents_dn[nt], HT, tw)
            xT_strips.append(xT_nt)

    eps_sb = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(eps_sb, value=eps)
    routed_acc = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(routed_acc, value=0.0)

    # Load full comb [T, E] once
    comb_sb = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=comb_sb, src=comb)
    comb_e = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)

    n_groups = HQ // QB
    max_groups_per_pass = max(1, 8 // NT)
    wd_cols = min(H, max_groups_per_pass * QB * CT_N)
    wu = [nl.ndarray((P, UP_G, Ih), dtype=f8, buffer=nl.sbuf) for _ in range(nbuf)]
    wd = [nl.ndarray((P, wd_cols), dtype=f8, buffer=nl.sbuf) for _ in range(nbuf)]
    max_tw = max(tw for _, tw in strip_bounds)
    usb = nl.ndarray((max_tw, Ih), dtype=nl.float32, buffer=nl.sbuf)
    hT_strips = [
        nl.ndarray((P, IT, tw), dtype=x.dtype, buffer=nl.sbuf) for _, tw in strip_bounds
    ]
    y = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.sbuf)

    # Static loop over all E local experts (zero dynamic loop overhead)
    for e in range(E):
        # Load up_scale[e, s*Ih:(s+1)*Ih] broadcast to [max_tw, Ih] at partition 0
        nisa.dma_copy(
            dst=usb,
            src=up_scale.ap(pattern=[[0, max_tw], [1, Ih]], offset=e * I + s * Ih),
        )
        # Up projection: DMA wu once, reuse across all NT token strips.
        # For up_fp8=True (Trn2 double_row), ISA requires dst to start at partition 0
        # (no PE column-tiling offset), so allocate NQ=4 full [T, CT_N] PSUM banks.
        if up_fp8:
            ps_up = [
                nl.ndarray((T, CT_N), dtype=nl.float32, buffer=nl.psum) for _ in range(NQ)
            ]
        else:
            ps_up = [
                nl.ndarray((P, CT_N), dtype=nl.float32, buffer=nl.psum) for _ in range(NT)
            ]
        for g in range(HT // UP_G):
            buf = wu[g % nbuf]
            nisa.dma_copy(
                dst=buf,
                src=up_w.ap(
                    pattern=[[I, P], [P * I, UP_G], [1, Ih]],
                    offset=e * H * I + g * UP_G * P * I + s * Ih,
                ),
                dge_mode=mode,
                engine=engines[g % 2],
            )
            if up_fp8:
                # Trn2 double_row FP8: 3D [P, 2, T] stationary and [P, 2, CT_N] moving
                # writing to partition-0 [T, CT_N] PSUM bank (s3d3_mm_valid_dst_partition).
                for jj in range(0, UP_G, 2):
                    j = g * UP_G + jj
                    for q in range(NQ):
                        w_slice = buf[0:P, jj : jj + 2, q * CT_N : (q + 1) * CT_N]
                        nisa.nc_matmul(
                            dst=ps_up[q],
                            stationary=xT_fp8[0:P, j : j + 2, 0:T],
                            moving=w_slice,
                            perf_mode=nisa.matmul_perf_mode.double_row,
                        )
            else:
                for jj in range(UP_G):
                    j = g * UP_G + jj
                    for q in range(NQ):
                        w_slice = buf[0:P, jj, q * CT_N : (q + 1) * CT_N]
                        for nt, (_, tw) in enumerate(strip_bounds):
                            nisa.nc_matmul(
                                dst=ps_up[nt][q * CT : q * CT + tw, 0:CT_N],
                                stationary=xT_strips[nt][0:P, j, 0:tw],
                                moving=w_slice,
                                tile_position=(0, q * CT),
                                tile_size=(P, CT),
                            )

        # Drain PSUM -> apply up_scale (and x_scale if up_fp8) -> ReLU^2 -> transpose
        # per strip at partition 0 so nc_matmul transpose satisfies Trn2 partition alignment.
        for nt, (t0, tw) in enumerate(strip_bounds):
            hpre_s = nl.ndarray((tw, Ih), dtype=nl.float32, buffer=nl.sbuf)
            h_s = nl.ndarray((tw, Ih), dtype=x.dtype, buffer=nl.sbuf)
            for q in range(NQ):
                cols = slice(q * CT_N, (q + 1) * CT_N)
                ps_src = (
                    ps_up[q][t0 : t0 + tw, 0:CT_N]
                    if up_fp8
                    else ps_up[nt][q * CT : q * CT + tw, 0:CT_N]
                )
                nisa.tensor_tensor(
                    dst=hpre_s[0:tw, cols],
                    data1=ps_src,
                    data2=usb[0:tw, cols],
                    op=nl.multiply,
                )
            if up_fp8:
                nisa.tensor_scalar(
                    dst=hpre_s, data=hpre_s, op0=nl.multiply, operand0=x_scale_strips[nt]
                )
            nisa.activation(dst=hpre_s, op=nl.relu, data=hpre_s)
            nisa.activation(dst=h_s, op=nl.square, data=hpre_s)
            _transpose_tiles(hT_strips[nt], h_s, idents_dn[nt], IT, tw)

        # Down projection: stream each wd tile once, reuse across all NT strips.
        # Process HQ_GROUPS = HQ // QB = 4 output banks sequentially per NT? No:
        # to guarantee we stream wd ONCE from HBM while staying within PSUM bank
        # limits (8 PSUM banks on Trn2), we hold NT <= 4 banks at a time for one
        # QB-group (2048 H cols) OR hold all HQ//QB=4 banks when NT <= 2.
        # When NT <= 2, 4 * NT <= 8 PSUM banks fit simultaneously -> 1 DMA pass.
        # When NT in {3, 4}, we loop over 2 half-H groups (4096 cols each = 2
        # banks * NT <= 8 PSUM banks), streaming wd[it] from HBM once per half-H
        # (still <= 2x reuse vs NT=4x, and strictly within the 8-bank PSUM limit).
        n_groups = HQ // QB
        max_groups_per_pass = max(1, 8 // NT)
        for g0 in range(0, n_groups, max_groups_per_pass):
            ng = min(max_groups_per_pass, n_groups - g0)
            ps_dn = [
                [
                    nl.ndarray((P, CT_N), dtype=nl.float32, buffer=nl.psum)
                    for _ in range(ng)
                ]
                for _ in range(NT)
            ]
            col_start = g0 * QB * CT_N
            col_width = ng * QB * CT_N
            for it in range(IT):
                buf = wd[it % nbuf]
                nisa.dma_copy(
                    dst=buf[0:P, 0:col_width],
                    src=dn_w.ap(
                        pattern=[[H, P], [1, col_width]],
                        offset=(e * I + s * Ih + it * P) * H + col_start,
                    ),
                    dge_mode=mode,
                    engine=engines[it % 2],
                )
                for k_local in range(ng * QB):
                    q = k_local % QB
                    gb = k_local // QB
                    w_slice = buf[0:P, k_local * CT_N : (k_local + 1) * CT_N]
                    for nt, (_, tw) in enumerate(strip_bounds):
                        nisa.nc_matmul(
                            dst=ps_dn[nt][gb][q * CT : q * CT + tw, 0:CT_N],
                            stationary=hT_strips[nt][0:P, it, 0:tw],
                            moving=w_slice,
                            tile_position=(0, q * CT),
                            tile_size=(P, CT),
                        )
            for nt, (t0, tw) in enumerate(strip_bounds):
                for k_local in range(ng * QB):
                    q = k_local % QB
                    gb = k_local // QB
                    c0 = col_start + k_local * CT_N
                    nisa.tensor_copy(
                        dst=y[t0 : t0 + tw, c0 : c0 + CT_N],
                        src=ps_dn[nt][gb][q * CT : q * CT + tw, 0:CT_N],
                    )

        # K2 in-kernel LNC=2 H-split epilogue for expert e (static loop ->
        # allocate per-expert epilogue scratch so NKI linear-scan reuses GEMM SBUF)
        nisa.tensor_copy(dst=comb_e, src=comb_sb[0:T, e : e + 1])
        _lnc2_epilogue_accumulate(
            y_sb=y,
            routed_acc=routed_acc,
            y_scratch=y_scratch,
            ss_scratch=ss_scratch,
            down_scale=down_scale,
            expert_norm=expert_norm,
            comb_e=comb_e,
            eps_sb=eps_sb,
            s=s,
            n_shards=n_shards,
            T=T,
            H=H,
            static_expert_idx=e,
        )

    nisa.dma_copy(dst=out[0:T, s * Hh : (s + 1) * Hh], src=routed_acc)
    if n_shards > 1:
        nisa.core_barrier(out, (0, 1))
    return out
