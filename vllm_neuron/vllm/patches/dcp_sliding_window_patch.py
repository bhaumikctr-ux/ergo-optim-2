# SPDX-License-Identifier: Apache-2.0
"""Allow decode context parallel (DCP) next to sliding-window KV groups.

vLLM 0.29 already treats sliding-window groups as replicated under DCP:
``dcp_world_size_for_kv_cache_spec`` gives them a DCP size of 1, so their
managers, block sizes and slot mappings are exactly those of a run without
DCP, and only full-attention groups are sharded. Four places disagree (written
before that helper existed):

* two asserts refuse the combination;
* ``resolve_dcp_kv_block_size`` scales every attention group by DCP, so the
  scheduler's hash block size (GCD of group block sizes) comes out DCP times
  too big for the sliding groups;
* ``AttentionSpec.max_num_blocks_per_req`` divides the worker block-table width
  by DCP for sliding groups too, so their tables are DCP times too narrow.

This fixes only those four. It matters for models that mix sliding-window and
full-attention layers: with DCP, only the full-attention KV is sharded, which is
what frees KV memory at long context.

The replaced methods copy vLLM 0.29 code, so the patch is skipped, with a
warning, on any other vLLM version.
"""

import builtins
import logging

logger = logging.getLogger(__name__)

_applied = False


def apply_dcp_sliding_window_patch() -> None:
    global _applied
    if _applied:
        return
    import vllm

    if vllm.__version__.split(".")[:2] != ["0", "29"]:
        logger.warning(
            "dcp_sliding_window_patch is written for vLLM 0.29 and is skipped on "
            "vLLM %s; decode context parallel next to sliding-window layers stays "
            "refused until the patch is checked against this version.",
            vllm.__version__,
        )
        _applied = True
        return
    from vllm.v1 import kv_cache_interface as kci
    from vllm.v1.core import kv_cache_coordinator as kcc
    from vllm.v1.core import kv_cache_utils as kcu

    orig_resolve = kcu.resolve_dcp_kv_block_size

    def resolve_dcp_kv_block_size(spec, dcp_world_size: int) -> int:
        # Scale a group's block only if its KV is actually sharded.
        return orig_resolve(spec, kcu.dcp_world_size_for_kv_cache_spec(spec, dcp_world_size))

    kcu.resolve_dcp_kv_block_size = resolve_dcp_kv_block_size

    def max_memory_usage_bytes(self, vllm_config) -> int:
        # Same as upstream minus the DCP assert: replicated blocks, so the
        # per-rank size does not depend on DCP.
        blocks = self.max_admission_blocks_per_request(
            max_in_flight_tokens=vllm_config.max_in_flight_tokens,
            max_model_len=vllm_config.model_config.max_model_len,
        )
        return blocks * self.page_size_bytes

    kci.SlidingWindowSpec.max_memory_usage_bytes = max_memory_usage_bytes

    def max_num_blocks_per_req(self, vllm_config, max_len: int) -> int:
        return -(-max_len // self.block_size)  # not sharded: no DCP division

    kci.SlidingWindowSpec.max_num_blocks_per_req = max_num_blocks_per_req

    # HybridKVCacheCoordinator.__init__ asserts every group is
    # (FullAttentionSpec, MambaSpec) when DCP > 1. Answer that one check with
    # "yes" for sliding-window groups, for the duration of __init__ only.
    allowed = (kci.FullAttentionSpec, kci.MambaSpec)

    def _isinstance(obj, classinfo):
        if classinfo == allowed and builtins.isinstance(obj, kci.SlidingWindowSpec):
            return True
        return builtins.isinstance(obj, classinfo)

    orig_init = kcc.HybridKVCacheCoordinator.__init__

    def __init__(self, *args, **kwargs):
        kcc.isinstance = _isinstance
        try:
            orig_init(self, *args, **kwargs)
        finally:
            kcc.__dict__.pop("isinstance", None)

    kcc.HybridKVCacheCoordinator.__init__ = __init__
    _applied = True
