# SPDX-License-Identifier: Apache-2.0
"""DCP next to sliding-window KV groups: only full-attention KV is sharded.

    pytest test/unit/vllm/test_dcp_sliding_window_patch.py
"""

from types import SimpleNamespace

import pytest
import torch
import vllm
from vllm.v1 import kv_cache_interface as kci
from vllm.v1.core import kv_cache_utils as kcu
from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator

from vllm_neuron.vllm.patches import dcp_sliding_window_patch as patch

BLOCK = 32
DCP = 8


def full_spec():
    return kci.FullAttentionSpec(
        block_size=BLOCK, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )


def vllm_config(dcp, max_model_len=524288):
    return SimpleNamespace(
        max_in_flight_tokens=2048,
        model_config=SimpleNamespace(max_model_len=max_model_len),
        parallel_config=SimpleNamespace(decode_context_parallel_size=dcp),
    )


def hybrid_coordinator(specs, dcp):
    groups = [kci.KVCacheGroupSpec([f"layers.{i}"], s) for i, s in enumerate(specs)]
    return HybridKVCacheCoordinator(
        kci.KVCacheConfig(num_blocks=64, kv_cache_tensors=[], kv_cache_groups=groups),
        max_model_len=4096,
        max_in_flight_tokens=2048,
        use_eagle=False,
        enable_caching=True,
        enable_kv_cache_events=False,
        dcp_world_size=dcp,
        pcp_world_size=1,
        scheduler_block_size=BLOCK * dcp,
        hash_block_size=BLOCK,
    )


def sliding_spec(window=512):
    return kci.SlidingWindowSpec(
        block_size=BLOCK,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        sliding_window=window,
    )


@pytest.fixture(scope="module", autouse=True)
def patched():
    patch.apply_dcp_sliding_window_patch()


def test_full_attention_block_scales_with_dcp():
    assert kcu.resolve_dcp_kv_block_size(full_spec(), DCP) == BLOCK * DCP


def test_sliding_window_block_is_not_scaled():
    assert kcu.resolve_dcp_kv_block_size(sliding_spec(), DCP) == BLOCK


def test_without_dcp_nothing_changes():
    assert kcu.resolve_dcp_kv_block_size(full_spec(), 1) == BLOCK
    assert kcu.resolve_dcp_kv_block_size(sliding_spec(), 1) == BLOCK


@pytest.mark.parametrize("max_len", [524288, 1000])  # 1000: not a whole number of blocks
def test_sliding_window_table_is_not_divided_by_dcp(max_len):
    assert sliding_spec().max_num_blocks_per_req(vllm_config(DCP), max_len) == -(-max_len // BLOCK)


def test_full_attention_table_is_still_divided_by_dcp():
    assert full_spec().max_num_blocks_per_req(vllm_config(DCP), 524288) == 524288 // (BLOCK * DCP)


def test_sliding_window_memory_does_not_depend_on_dcp():
    spec = sliding_spec()
    assert spec.max_memory_usage_bytes(vllm_config(DCP)) == spec.max_memory_usage_bytes(vllm_config(1))


def test_hybrid_coordinator_accepts_sliding_window_groups_with_dcp():
    coordinator = hybrid_coordinator([full_spec(), sliding_spec()], DCP)
    assert [m.block_size for m in coordinator.single_type_managers] == [BLOCK * DCP, BLOCK]


def test_hybrid_coordinator_still_refuses_other_groups_with_dcp():
    chunked = kci.ChunkedLocalAttentionSpec(
        block_size=BLOCK, num_kv_heads=1, head_size=128, dtype=torch.bfloat16, attention_chunk_size=1024
    )
    with pytest.raises(AssertionError, match="DCP with hybrid KV cache layouts"):
        hybrid_coordinator([full_spec(), chunked], DCP)


def test_skipped_on_other_vllm_versions(monkeypatch):
    sentinel = object()
    monkeypatch.setattr(kcu, "resolve_dcp_kv_block_size", sentinel)
    monkeypatch.setattr(vllm, "__version__", "0.30.0")
    monkeypatch.setattr(patch, "_applied", False)
    patch.apply_dcp_sliding_window_patch()
    assert kcu.resolve_dcp_kv_block_size is sentinel
