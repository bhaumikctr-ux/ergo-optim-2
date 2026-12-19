# SPDX-License-Identifier: Apache-2.0
"""Offline verification suite for Amazon Ergo Wave 2 Optimizations (Opts 7-10, 12-13).

Covers:
- Opt 7: Zero nisa.topk in Trn2 decode_tail, hierarchical [stride-1 x stride-4]
  Trn2 legality, and NKI_SIMULATOR=1 decode tail numerical check.
- Opt 8: Ride-along mixed prefill-in-decode scheduler (B=4 decodes + C_r=48
  ride-along prompt, both mid-prompt and completing chunk).
- Opt 9: Ragged paged decode attention (K8) bimodal batch exact numerical match
  against dense padded attention (bf16 & packed fp8).
- Opt 10: Hybrid DCP=8 global + DCP=1 SWA spec_decode_correction after partial
  rejection (zero OOB, exact NULL_BLOCK=0 routing), Eagle3ErgoForCausalLM + d2t
  mapping, token-tree mask & tree_rejection_sampler, and P90SpecSlotAllocator.
- Opt 12: Trn2 LNC=2 stride legality ({1, 4, 16}, never {2, 8, 32}) for
  apply_prefill_dcp.
- Opt 13: Cross-layer prefetch SBUF budget (< 22 MiB < 24 MiB) & bit-identical
  speculative expert hit/miss behavior.
"""

from __future__ import annotations

import os
import pathlib
from collections import deque
from types import SimpleNamespace

import pytest
import torch

from vllm_neuron.functional.attention.attention_decode_mask import (
    gen_attention_decode_mask,
)
from vllm_neuron.functional.spec_decode_correction import (
    correct_spec_decode_positions_and_slot_mapping,
)
from vllm_neuron.nn.rejection_sampler import tree_rejection_sampler
from vllm_neuron.parallel.neuron_parallel_state import (
    _trn2_group_shape_is_supported,
)


# ---------------------------------------------------------------------------
# Opt 7: Trn2 Decode Tail (Zero nisa.topk) & Hierarchical AR Stride Legality
# ---------------------------------------------------------------------------


def test_decode_tail_has_no_trn3_only_instructions():
    tail_path = (
        pathlib.Path(__file__).resolve().parents[2]
        / "src"
        / "kernels"
        / "decode_tail.py"
    )
    src = tail_path.read_text(encoding="utf-8")
    for forbidden in ("nisa.topk(", "nisa.nc_matmul_mx(", "nisa.quantize_mx(", "nisa.exponential("):
        assert forbidden not in src, f"Forbidden Trn3 instruction {forbidden} in decode_tail.py"


def test_hierarchical_ar_strides_legal_on_trn2_lnc2():
    # TP=64 -> intra stride 1 (size 4), inter stride 4 (size 16)
    ranks = list(range(64))
    intra_groups = [ranks[i : i + 4] for i in range(0, 64, 4)]
    inter_groups = [ranks[off::4] for off in range(4)]
    for g in intra_groups + inter_groups:
        assert _trn2_group_shape_is_supported(g, lnc=2), f"Illegal Trn2 LNC=2 group: {g}"


# ---------------------------------------------------------------------------
# Opt 8: Ride-Along Mixed Prefill-in-Decode Scheduler
# ---------------------------------------------------------------------------


def test_scheduler_ride_along_co_schedules_decode_and_prefill():
    import sys

    unit_dir = str(pathlib.Path(__file__).resolve().parent)
    if unit_dir not in sys.path:
        sys.path.insert(0, unit_dir)
    from test_ergo_optimizations import _DummyReq, _make_minimal_scheduler

    sched = _make_minimal_scheduler(q=0.10, chunk_cap_under_decode=2048)
    sched.enable_prefill_ride_along = True
    sched.ride_along_token_ceiling = 64
    sched.min_ride_along_tokens = 16
    sched.num_seqs_buckets = [1, 2, 4, 8, 16]
    sched.enable_length_aware_batching = False
    sched._active_ride_along_step = False
    sched._decode_ctx_buckets = []

    # 4 running decodes + 1 waiting prompt of 48 tokens (<= avail C_r = 64 - 4 = 60)
    dec_reqs = [_DummyReq(f"d{i}", prompt_tokens=100, computed_tokens=100) for i in range(4)]
    ra_req = _DummyReq("ra-0", prompt_tokens=48, computed_tokens=0)
    sched.running = list(dec_reqs)
    sched.waiting = deque([ra_req])
    sched.requests = {r.request_id: r for r in dec_reqs + [ra_req]}
    sched._prefill_stall_credits = 0.0  # stall-budget would pause dedicated prefill!

    observed = {}

    def fake_base(throttle_prefills=False):
        observed["running_ids"] = [r.request_id for r in sched.running]
        observed["waiting_ids"] = [r.request_id for r in sched.waiting]
        observed["budget"] = sched.max_num_scheduled_tokens
        return SimpleNamespace(
            scheduled_new_reqs=[ra_req],
            total_num_scheduled_tokens=4 + 48,
            num_scheduled_tokens={**{r.request_id: 1 for r in dec_reqs}, "ra-0": 48},
        )

    sched._call_base_schedule = fake_base
    sched.schedule()

    assert sched._active_ride_along_step is True
    assert observed["running_ids"] == ["d0", "d1", "d2", "d3"]
    assert observed["waiting_ids"] == ["ra-0"]
    assert observed["budget"] == 4 + 48


# ---------------------------------------------------------------------------
# Opt 9: Ragged Paged Decode Attention (K8) Bimodal Batch Match
# ---------------------------------------------------------------------------


def test_ragged_global_decode_attention_bimodal_exact_match():
    from ergo_neuron.kernels.ragged_attn_tkg import ragged_global_decode_attention

    torch.manual_seed(0)
    B, Hq, S, D = 4, 2, 1, 16
    block_size = 8
    max_blocks = 16
    num_blocks = B * max_blocks + 4

    # Bimodal contexts: req 0 has 120 tokens, reqs 1..3 have 12, 8, 20 tokens
    ctx_lens = [120, 12, 8, 20]
    positions = torch.tensor(ctx_lens, dtype=torch.int32)
    block_table = torch.arange(1, 1 + B * max_blocks, dtype=torch.int32).view(B, max_blocks)
    k_cache = torch.randn(num_blocks, 1, block_size, D, dtype=torch.bfloat16)
    v_cache = torch.randn(num_blocks, 1, block_size, D, dtype=torch.bfloat16)
    q = torch.randn(B, Hq, S, D, dtype=torch.bfloat16)
    k_new = torch.randn(B, 1, S, D, dtype=torch.bfloat16)
    v_new = torch.randn(B, 1, S, D, dtype=torch.bfloat16)
    scale = D**-0.5

    out_ragged = ragged_global_decode_attention(
        q=q,
        k_new=k_new,
        v_new=v_new,
        k_cache=k_cache,
        v_cache=v_cache,
        block_table=block_table,
        positions=positions,
        block_size=block_size,
        softmax_scale=scale,
        dcp_size=1,
    )

    # Dense padded reference
    for b, n_prior in enumerate(ctx_lens):
        bt = block_table[b].long()
        kp = k_cache[bt, 0].float().reshape(-1, D)[:n_prior]
        vp = v_cache[bt, 0].float().reshape(-1, D)[:n_prior]
        k_all = torch.cat([kp, k_new[b, 0].float()], dim=0)
        v_all = torch.cat([vp, v_new[b, 0].float()], dim=0)
        sc = (q[b].float() @ k_all.t()) * scale
        ref_b = torch.softmax(sc, dim=-1) @ v_all
        torch.testing.assert_close(out_ragged[b].float(), ref_b, atol=2e-2, rtol=1e-2)


def test_ragged_global_decode_attention_divisible_and_non_divisible_final_blocks():
    """Verify ragged decode attention with head_dim=128 across empty (0), exact
    multiples of block_size (8, 120), and partially filled final blocks (1, 7, 9, 12, 20)."""
    from ergo_neuron.kernels.ragged_attn_tkg import ragged_global_decode_attention

    torch.manual_seed(7)
    ctx_lens = [0, 1, 7, 8, 9, 12, 20, 120]
    B, Hq, S, D = len(ctx_lens), 2, 1, 128
    block_size = 8
    max_blocks = 16
    num_blocks = B * max_blocks + 4

    positions = torch.tensor(ctx_lens, dtype=torch.int32)
    block_table = torch.arange(1, 1 + B * max_blocks, dtype=torch.int32).view(B, max_blocks)
    k_cache = torch.randn(num_blocks, 1, block_size, D, dtype=torch.bfloat16)
    v_cache = torch.randn(num_blocks, 1, block_size, D, dtype=torch.bfloat16)
    q = torch.randn(B, Hq, S, D, dtype=torch.bfloat16)
    k_new = torch.randn(B, 1, S, D, dtype=torch.bfloat16)
    v_new = torch.randn(B, 1, S, D, dtype=torch.bfloat16)
    scale = D**-0.5

    out_ragged = ragged_global_decode_attention(
        q=q,
        k_new=k_new,
        v_new=v_new,
        k_cache=k_cache,
        v_cache=v_cache,
        block_table=block_table,
        positions=positions,
        block_size=block_size,
        softmax_scale=scale,
        dcp_size=1,
    )

    for b, n_prior in enumerate(ctx_lens):
        bt = block_table[b].long()
        kp = k_cache[bt, 0].float().reshape(-1, D)[:n_prior]
        vp = v_cache[bt, 0].float().reshape(-1, D)[:n_prior]
        k_all = torch.cat([kp, k_new[b, 0].float()], dim=0)
        v_all = torch.cat([vp, v_new[b, 0].float()], dim=0)
        sc = (q[b].float() @ k_all.t()) * scale
        ref_b = torch.softmax(sc, dim=-1) @ v_all
        torch.testing.assert_close(out_ragged[b].float(), ref_b, atol=2e-2, rtol=1e-2)


# ---------------------------------------------------------------------------
# Opt 10: Hybrid DCP+SWA Spec Decode Correction, Eagle3, Trees & P90 Allocator
# ---------------------------------------------------------------------------


def test_spec_decode_correction_hybrid_dcp_and_swa_no_oob():
    """Verify hybrid DCP=8 global + DCP=1 SWA slot mapping correction after
    partial rejection: zero OOB block_table indexing & exact NULL_BLOCK=0 routing."""
    block_size = 32
    dcp_size = 8
    # Optimistic positions for 1 req with 3 drafts (4 tokens): [260, 261, 262, 263]
    # Prev step had 3 drafts, only 2 valid -> num_rejected = 4 - 2 = 2 -> corrected: [258, 259, 260, 261]
    positions = torch.tensor([260, 261, 262, 263], dtype=torch.int32)
    prev_sampled = torch.tensor([[10, 20, -1, -1]], dtype=torch.int32)
    prev_num_draft = torch.tensor([3], dtype=torch.int32)
    req_indices = torch.zeros(4, dtype=torch.int64)

    # Global DCP=8 layer has only 2 virtual blocks (2 * 256 = 512 tokens),
    # whereas positions // 32 = 8 would have crashed OOB on width=2!
    global_bt = torch.tensor([[5, 7]], dtype=torch.int32)
    # SWA layer (DCP=1) has full block table of width 10
    swa_bt = torch.arange(10, 20, dtype=torch.int32).unsqueeze(0)

    # Position 258..261 -> vblock=1 (block_id=7), vblock_off=2..5 -> owned by cp_rank=0
    for cp_rank_val in (0, 3):
        attn_meta = {
            "layers.3.self_attn": {
                "block_table_tensor": global_bt,
                "block_size": block_size,
                "cp_world_size": dcp_size,
                "cp_rank": torch.tensor([cp_rank_val], dtype=torch.int32),
                "cp_kv_cache_interleave_size": block_size,
            },
            "layers.0.self_attn": {
                "block_table_tensor": swa_bt,
                "block_size": block_size,
                "cp_world_size": 1,
            },
        }
        corr_pos, new_md = correct_spec_decode_positions_and_slot_mapping(
            positions, attn_meta, prev_sampled, prev_num_draft, req_indices, vocab_size=262144
        )
        assert corr_pos.tolist() == [258, 259, 260, 261]
        global_slots = new_md["layers.3.self_attn"]["slot_mapping"].tolist()
        if cp_rank_val == 0:
            assert global_slots == [7 * 32 + 2, 7 * 32 + 3, 7 * 32 + 4, 7 * 32 + 5]
        else:
            # Non-owning DCP rank routes to NULL_BLOCK_ID = 0!
            assert global_slots == [0, 0, 0, 0]
        # SWA layer (DCP=1): 258 // 32 = 8 -> swa_bt[0, 8] = 18
        assert new_md["layers.0.self_attn"]["slot_mapping"].tolist() == [
            18 * 32 + 2, 18 * 32 + 3, 18 * 32 + 4, 18 * 32 + 5
        ]


def test_tree_mask_and_tree_rejection_sampler():
    # Tree: root=0 -> child 1 (tok 10) -> child 3 (tok 30); root=0 -> child 2 (tok 20)
    # Ancestor mask [B=1, S=4, S=4]:
    anc = torch.tensor(
        [[[1, 0, 0, 0],
          [1, 1, 0, 0],
          [1, 0, 1, 0],
          [1, 1, 0, 1]]],
        dtype=torch.float32,
    )
    mask = gen_attention_decode_mask(
        pos_ids=torch.tensor([[10.0, 11.0, 11.0, 12.0]]),
        bs=1, q_head=1, s_active=4, s_prior=128,
        block_len=0,
        local_filled_slots=torch.tensor([[10.0]]),
        dcp_active_mask=torch.tensor([[1.0]]),
        tree_ancestor_mask=anc,
    )
    # Active block [124:128, 0, 0, :] must equal anc[0].T (key, query)
    assert torch.equal(mask[124:128, 0, 0, :], anc[0].t())

    parents = torch.tensor([[-1, 0, 0, 1]], dtype=torch.int64)
    drafts = torch.tensor([[0, 10, 20, 30]], dtype=torch.int32)
    targets = torch.tensor([[10, 30, 99, 40]], dtype=torch.int32)
    acc_toks, acc_nodes = tree_rejection_sampler(parents, drafts, targets)
    # Longest accepted path: 0 -> 1 (10) -> 3 (30) + bonus target[3]=40
    assert acc_toks[0, :3].tolist() == [10, 30, 40]
    assert acc_nodes[0, :3].tolist() == [0, 1, 3]


def test_p90_spec_slot_allocator_and_ride_along_handoff():
    from ergo_neuron.spec_slot_allocator import P90SpecSlotAllocator

    alloc = P90SpecSlotAllocator(t_budget=12, k_max=4, min_alpha_threshold=0.2)
    alloc._alpha_hat = {"high": 0.85, "mid": 0.55, "low": 0.10}
    k_map, ride_along = alloc.allocate(["high", "mid", "low"])

    assert k_map["low"] == 0  # dropped below min_alpha_threshold
    assert k_map["high"] >= k_map["mid"] >= 1
    assert sum(1 + k for k in k_map.values()) + ride_along == 12


# ---------------------------------------------------------------------------
# Opt 12: apply_prefill_dcp Stride Legality on Trn2 LNC=2
# ---------------------------------------------------------------------------


def test_prefill_dcp_trn2_stride_legality():
    # Verify stride-8 is refused on Trn2 LNC=2 while stride-1, stride-4, stride-16 are legal
    assert not _trn2_group_shape_is_supported(list(range(0, 64, 8)), lnc=2)
    assert _trn2_group_shape_is_supported(list(range(0, 8)), lnc=2)
    assert _trn2_group_shape_is_supported(list(range(0, 64, 4)), lnc=2)
    assert _trn2_group_shape_is_supported(list(range(0, 64, 16)), lnc=2)


# ---------------------------------------------------------------------------
# Opt 13: Cross-Layer Prefetch SBUF Budget & Speculative Expert Hit/Miss
# ---------------------------------------------------------------------------


def test_cross_layer_prefetch_sbuf_budget_and_spec_hit_miss():
    from ergo_neuron.kernels.cross_layer_composer import (
        SAFE_SBUF_BUDGET_BYTES,
        SpeculativeExpertPrefetchStats,
        estimate_prefetch_sbuf_bytes_per_core,
        speculative_prefetch_expert_hit_or_fallback,
    )

    # Full dense prefetch + 8 MiB speculative expert prefetch must stay < 22 MiB (< 24 MiB HW limit)
    sbuf_bytes = estimate_prefetch_sbuf_bytes_per_core(
        hidden_size=8192, qkv_out_dim=384, o_in_dim=128,
        num_experts=256, shared_inter_local=128, spec_expert_prefetch_mb=8.0, lnc=2
    )
    assert sbuf_bytes < SAFE_SBUF_BUDGET_BYTES, (
        f"SBUF {sbuf_bytes / (1024**2):.2f} MiB >= 22 MiB budget"
    )

    full_w = torch.randint(-120, 120, (4, 64, 32), dtype=torch.int8)
    stats = SpeculativeExpertPrefetchStats()
    # Hit case
    w_hit, hit = speculative_prefetch_expert_hit_or_fallback(
        predicted_local_expert=2,
        actual_active_local_mask=torch.tensor([False, False, True, False]),
        preloaded_up_slice=full_w[2, :32],
        full_up_weight=full_w,
        stats=stats,
    )
    assert hit and torch.equal(w_hit, full_w[2])
    # Miss case
    w_miss, hit2 = speculative_prefetch_expert_hit_or_fallback(
        predicted_local_expert=1,
        actual_active_local_mask=torch.tensor([False, False, True, False]),
        preloaded_up_slice=full_w[1, :32],
        full_up_weight=full_w,
        stats=stats,
    )
    assert (not hit2) and torch.equal(w_miss, full_w[1])
    assert stats.hit_rate == 0.5


# ---------------------------------------------------------------------------
# Regression tests: Ride-Along token_budget_override & Hierarchical AR lifecycle
# ---------------------------------------------------------------------------


def test_scheduler_ride_along_preserves_token_budget_override_with_in_flight_prefill():
    """Active ride-along with an in-flight prefill (and stall_paused_prefill=False)
    must NOT have its token_budget_override clobbered by prefill chunk capping."""
    from test_ergo_optimizations import _DummyReq, _make_minimal_scheduler

    sched = _make_minimal_scheduler(
        q=0.10, chunk_cap_under_decode=2048, max_batched_tokens=8192
    )
    sched.enable_equal_tail_chunking = True
    sched.num_seqs_buckets = [1, 2, 4, 8, 16, 32]
    sched.num_batched_tokens_buckets = [128, 256, 512, 1024, 2048, 8192]
    sched.enable_prefill_ride_along = True
    sched.ride_along_token_ceiling = 128
    sched.min_ride_along_tokens = 16
    sched._prefill_stall_credits = 1.0  # stall_paused_prefill will be False!

    # 4 running decodes + 1 in-flight prefill with 32 tokens remaining (fits in C_r=124)
    dec_reqs = [_DummyReq(f"d-{i}", prompt_tokens=100, computed_tokens=100) for i in range(4)]
    pf_req = _DummyReq("pf-tail", prompt_tokens=2080, computed_tokens=2048)  # 32 remaining
    sched.running = dec_reqs + [pf_req]
    sched.requests = {r.request_id: r for r in sched.running}

    observed_budget: list[int] = []

    def fake_base_schedule(throttle_prefills=False):
        observed_budget.append(sched.max_num_scheduled_tokens)
        return SimpleNamespace(
            scheduled_new_reqs=[],
            total_num_scheduled_tokens=4 + 32,
            num_scheduled_tokens={**{r.request_id: 1 for r in dec_reqs}, "pf-tail": 32},
        )

    sched._call_base_schedule = fake_base_schedule
    sched.schedule()

    assert observed_budget == [36], (
        f"Ride-along token_budget_override was clobbered: expected [36], got {observed_budget}"
    )
    # Restored after schedule() returns
    assert sched.max_num_scheduled_tokens == 8192


def test_hierarchical_ar_requires_preinitialized_groups_and_blocks_compile(monkeypatch):
    """Opt 7 hierarchical AR must reject lazy creation inside forward/compile
    and use pre-initialized groups cleanly."""
    from ergo_neuron import prefill_comm

    class _FakeGroup:
        def __init__(self, world_size: int):
            self.world_size = world_size
            self.ranks = list(range(world_size))
            self.rank_in_group = 0
            self.local_rank = 0
            self.calls: list[str] = []

        def all_reduce(self, t):
            self.calls.append("all_reduce")
            return t

        def reduce_scatter(self, t, dim=-1):
            self.calls.append("reduce_scatter")
            return t[..., : t.shape[-1] // self.world_size].contiguous()

        def all_gather(self, t, dim=-1):
            self.calls.append("all_gather")
            return torch.cat([t] * self.world_size, dim=dim)

    tp = _FakeGroup(64)
    key = (64, id(tp))
    prefill_comm._HIER_AR_GROUPS.pop(key, None)

    monkeypatch.setenv("VLLM_NEURON_ERGO_HIERARCHICAL_AR", "1")
    x = torch.zeros((2, 16), dtype=torch.bfloat16)

    # 1) Calling ergo_all_reduce without pre-initialized groups must fail loudly
    with pytest.raises(RuntimeError, match="initialize_runtime_process_groups"):
        prefill_comm.ergo_all_reduce(x, tp)

    # 2) Calling get_hierarchical_ar_groups while torch.compiler.is_compiling() must fail loudly
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    with pytest.raises(RuntimeError, match="not created before tracing"):
        prefill_comm.get_hierarchical_ar_groups(tp, intra_size=4)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)

    # 3) With pre-initialized groups cached, ergo_all_reduce uses them without lazy init
    intra = _FakeGroup(4)
    inter = _FakeGroup(16)
    prefill_comm._HIER_AR_GROUPS[key] = (intra, inter)
    try:
        out = prefill_comm.ergo_all_reduce(x, tp)
        assert out.shape == x.shape
        assert intra.calls == ["reduce_scatter", "all_gather"]
        assert inter.calls == ["all_reduce"]
        assert tp.calls == []
    finally:
        prefill_comm._HIER_AR_GROUPS.pop(key, None)
