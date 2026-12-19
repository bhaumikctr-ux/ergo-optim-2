# SPDX-License-Identifier: Apache-2.0
"""MXFP4 -> FP8 (e4m3) with one power-of-two scale per output row.

An MXFP4 weight is ``code * 2**s``: ``code`` is FP4 e2m1
(0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6) and ``s`` is one UE8M0 exponent per 32
inputs. Trn2 has no FP4 matmul, but its TensorEngine multiplies an FP8 operand
by a bf16 one directly. So each row is rebased to one exponent ``S``:

    w = code * 2**(s - S) * 2**S,     S = max_b(s) - 5

and ``code * 2**(s - S)`` is stored as FP8. Trn2's e4m3 (max 240, subnormals
down to 2**-9) holds every such value exactly while ``s - S`` lies in [-8, 5],
a window of 14 binades. Blocks whose scale lies further below the row's
largest are counted and set to zero. In the released Ergo checkpoint that is
13,571 of 33.8 billion blocks, all in the ``down_proj`` rows of three experts
(layers 5, 61 and 62), at least 14 binades below their row's largest scale;
every other weight converts exactly.

Layout (as released): ``blocks`` uint8 ``[..., out, in // 2]`` with the even
input in the low nibble, ``scales`` uint8 ``[..., out, in // 32]``, bias 127.
"""

import torch

FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
              -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
MX_BLOCK = 32
# e4m3 window, relative to the row exponent S: s - S in [MIN_SHIFT, MAX_SHIFT]
MAX_SHIFT = 5   # 6 * 2**5 = 192 <= 240 (Trn2 e4m3 max finite)
MIN_SHIFT = -8  # 0.5 * 2**-8 = 2**-9, the smallest e4m3 subnormal


def _fp8_lut(device=None) -> torch.Tensor:
    """FP8 bit patterns of ``code * 2**shift`` for shift in [MIN_SHIFT, MAX_SHIFT].

    Returns uint8 ``[n_shift, 16]``; index with ``[shift - MIN_SHIFT, code]``.
    """
    codes = torch.tensor(FP4_VALUES, dtype=torch.float32, device="cpu")
    shifts = torch.arange(MIN_SHIFT, MAX_SHIFT + 1, dtype=torch.float32, device="cpu")
    vals = codes[None, :] * torch.exp2(shifts)[:, None]
    f8 = vals.to(torch.float8_e4m3fn)
    assert torch.equal(f8.to(torch.float32), vals), "LUT is not exact"
    return f8.view(torch.uint8).to(device)


def mxfp4_to_fp8_rows(
    blocks: torch.Tensor, scales: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Convert MXFP4 to FP8 + per-row scale.

    Args:
        blocks: uint8 ``[..., R, K // 2]``.
        scales: uint8 ``[..., R, K // 32]``.

    Returns:
        ``(w_fp8 [..., R, K] float8_e4m3fn, row_scale [..., R] float32, n_clamped)``
        with ``w = w_fp8.float() * row_scale[..., None]`` equal to the MXFP4
        value, except in 32-blocks that fall outside the window: those are
        set to zero, and ``n_clamped`` counts them.
    """
    assert blocks.dtype == torch.uint8 and scales.dtype == torch.uint8
    *lead, R, Kh = blocks.shape
    K = Kh * 2
    assert scales.shape[-1] * MX_BLOCK == K, (blocks.shape, scales.shape)

    s = scales.to(torch.int16)
    S = s.amax(dim=-1, keepdim=True) - MAX_SHIFT           # [..., R, 1]
    shift = s - S                                          # [..., R, K/32] <= 5
    under = shift < MIN_SHIFT                              # below the window: flush to 0
    n_clamped = int(under.sum())
    shift = shift.clamp(min=MIN_SHIFT)

    lut = _fp8_lut(blocks.device)                          # [14, 16]
    lo = (blocks & 0x0F).to(torch.int64)
    hi = (blocks >> 4).to(torch.int64)
    codes = torch.stack((lo, hi), dim=-1).reshape(*lead, R, K)  # even input = low nibble
    # one shift per 32 inputs
    sh = (shift - MIN_SHIFT).to(torch.int64).repeat_interleave(MX_BLOCK, dim=-1)
    w = lut[sh, codes]                                     # uint8 [..., R, K]
    if n_clamped:
        w = w.masked_fill(under.repeat_interleave(MX_BLOCK, dim=-1), 0)  # 0x00 = +0.0
    row_scale = torch.exp2((S.squeeze(-1) - 127).to(torch.float32))
    return w.view(torch.float8_e4m3fn), row_scale, n_clamped


def mxfp4_dequant_reference(blocks: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Plain float32 MXFP4 dequant (for tests)."""
    lut = torch.tensor(FP4_VALUES, dtype=torch.float32, device=blocks.device)
    lo = lut[(blocks & 0x0F).long()]
    hi = lut[(blocks >> 4).long()]
    *lead, R, Kh = blocks.shape
    vals = torch.stack((lo, hi), dim=-1).reshape(*lead, R, Kh * 2)
    exp = (scales.to(torch.int32) - 127).repeat_interleave(MX_BLOCK, dim=-1)
    return torch.ldexp(vals, exp.to(torch.float32))
