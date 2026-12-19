# SPDX-License-Identifier: Apache-2.0
"""Sliding-window decode tables: a whole P_MAX tile per LNC core.

The decode kernel can split the table over the LNC cores; each half must be a
multiple of P_MAX (128), or neuronx-cc fails with NCC_INKI016.

    pytest test/unit/vllm/test_runner_swa_table.py
"""

from types import SimpleNamespace

import pytest

from vllm_neuron.vllm.worker import neuron_model_runner as nmr

swa_blocks = nmr.NeuronModelRunner._compute_swa_num_blocks
runner = SimpleNamespace(max_model_len=524288)


@pytest.fixture
def lnc2(monkeypatch):
    monkeypatch.setattr(nmr, "get_logical_nc_config", lambda: 2)


@pytest.mark.parametrize("bs", [1, 8, 32])
def test_window_512_rounds_to_a_tile_per_core(lnc2, bs):
    # window 512, block 32: 17 blocks -> 20 (P_MAX) -> 24 = 768 tokens, 384 per core
    assert swa_blocks(runner, 512, 32, bs) == 24


@pytest.mark.parametrize("bs", [8, 32])
def test_window_128_unchanged(lnc2, bs):
    # GPT-OSS window: 9 blocks of 16 -> 16 = 256 tokens, already a tile per core
    assert swa_blocks(runner, 128, 16, bs) == 16


def test_clipped_to_full_context(lnc2):
    small = SimpleNamespace(max_model_len=128)
    assert swa_blocks(small, 128, 16, 8) == 8
