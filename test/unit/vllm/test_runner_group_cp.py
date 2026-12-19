# SPDX-License-Identifier: Apache-2.0
"""Per-group DCP in the runner: only full-attention groups shard their slots.

    pytest test/unit/vllm/test_runner_group_cp.py
"""

from types import SimpleNamespace

import pytest
import torch
from vllm.v1 import kv_cache_interface as kci

from vllm_neuron.vllm.worker import neuron_model_runner as nmr
from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

BLOCK = 32
group_cp = NeuronModelRunner._group_cp
check_dcp = NeuronModelRunner._check_dcp_shards_some_kv


def full_spec():
    return kci.FullAttentionSpec(
        block_size=BLOCK, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )


def sliding_spec():
    return kci.SlidingWindowSpec(
        block_size=BLOCK,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        sliding_window=512,
    )


def test_with_dcp_only_full_attention_is_sharded():
    runner = SimpleNamespace(cp_world_size=8, cp_rank=3)
    assert group_cp(runner, full_spec()) == (8, 3)
    assert group_cp(runner, sliding_spec()) == (1, 0)


def test_without_dcp_every_group_uses_cp_size_1():
    runner = SimpleNamespace(cp_world_size=1, cp_rank=0)
    assert group_cp(runner, full_spec()) == (1, 0)
    assert group_cp(runner, sliding_spec()) == (1, 0)


def test_dcp_with_only_sliding_window_kv_is_refused():
    with pytest.raises(ValueError, match="--decode-context-parallel-size 1"):
        check_dcp(SimpleNamespace(cp_world_size=8), [sliding_spec(), sliding_spec()])


def test_dcp_with_some_full_attention_kv_is_allowed():
    check_dcp(SimpleNamespace(cp_world_size=8), [sliding_spec(), full_spec()])
    check_dcp(SimpleNamespace(cp_world_size=1), [sliding_spec()])


def test_sliding_window_table_clip_is_not_divided_by_dcp(monkeypatch):
    monkeypatch.setattr(nmr, "get_logical_nc_config", lambda: 2)
    runner = SimpleNamespace(max_model_len=128, _dcp_size=8, cp_world_size=8)
    # The whole sequence is 8 blocks of 16. Replicated under DCP: 8, not 8 / 8.
    assert NeuronModelRunner._compute_swa_num_blocks(runner, 128, 16, 8) == 8
