# SPDX-License-Identifier: Apache-2.0
"""CPU tests: the MXFP4 -> FP8 conversion is exact, and routing ignores padding rows."""

import pytest
import torch

from ergo_neuron.moe import dense_routing, route
from ergo_neuron.mxfp4 import mxfp4_dequant_reference, mxfp4_to_fp8_rows


def random_mxfp4(rows, cols, exp_lo, exp_hi, seed=0):
    g = torch.Generator().manual_seed(seed)
    blocks = torch.randint(0, 256, (rows, cols // 2), dtype=torch.uint8, generator=g)
    scales = torch.randint(exp_lo, exp_hi + 1, (rows, cols // 32), dtype=torch.uint8, generator=g)
    return blocks, scales


@pytest.mark.parametrize("spread", [1, 6, 14])
def test_conversion_is_exact_within_the_window(spread):
    # Scales within 14 binades of the row maximum fit e4m3 exactly.
    blocks, scales = random_mxfp4(64, 256, 127 - spread + 1, 127)
    w8, row_scale, clamped = mxfp4_to_fp8_rows(blocks, scales)
    assert clamped == 0
    assert w8.dtype == torch.float8_e4m3fn and w8.shape == (64, 256)
    assert torch.equal(w8.float() * row_scale[:, None], mxfp4_dequant_reference(blocks, scales))


def test_blocks_outside_the_window_are_flushed_to_zero():
    blocks, scales = random_mxfp4(4, 64, 127, 127)
    scales[:, 0] = 100  # 27 binades below the row maximum
    w8, row_scale, clamped = mxfp4_to_fp8_rows(blocks, scales)
    assert clamped == 4
    w = w8.float() * row_scale[:, None]
    assert (w[:, :32] == 0).all()  # the out-of-window block
    assert torch.equal(w[:, 32:], mxfp4_dequant_reference(blocks, scales)[:, 32:])  # the rest stays exact


def test_router_picks_top_k_and_renormalizes():
    torch.manual_seed(0)
    x = torch.randn(5, 16, dtype=torch.bfloat16)
    w = torch.randn(16, 32, dtype=torch.bfloat16)
    bias = torch.zeros(32)
    weights, ids = route(x, w, bias, top_k=4, scale=2.0)
    assert ids.shape == (5, 4) and weights.shape == (5, 4)
    torch.testing.assert_close(weights.sum(-1), torch.full((5,), 2.0), atol=2e-2, rtol=0)
    expected = torch.topk(torch.sigmoid(x.float() @ w.float()), 4, dim=-1).indices
    assert torch.equal(ids.sort(-1).values, expected.sort(-1).values)


def test_padding_rows_route_to_no_expert():
    torch.manual_seed(0)
    x = torch.randn(4, 16, dtype=torch.bfloat16)
    weights, ids = route(x, torch.randn(16, 32, dtype=torch.bfloat16), torch.zeros(32), 4, 1.0)
    mask = torch.tensor([True, True, False, False])  # two padding rows, as in a decode bucket
    comb = dense_routing(weights * mask.unsqueeze(1).float(), ids, 32)
    assert comb.shape == (4, 32)
    assert (comb[2:] == 0).all()
    assert ((comb[:2] != 0).sum(-1) == 4).all()
