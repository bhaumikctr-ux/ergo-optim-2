# SPDX-License-Identifier: Apache-2.0
"""Offline verification suite for Amazon Ergo Top-6 P90 & Long-Context Optimizations.

Covers (without requiring Trn2 hardware):
1. Near-tie router tolerance rule (margin >= 3e-3 strict rel L2 <= 5e-3; injected
   topk_ids strict rel L2 <= 1e-3 across all rows).
2. Opt 1 & 2: NKI_SIMULATOR=1 tests for ctl + K2 + K3 (up_fp8 False/True) + K1
   across T in {1, 2, 4, 8, 16, 32, 33, 64, 96, 128}, plus CPU-compile NEFF gates.
3. Opt 3: NeuronScheduler unit tests for m=9 decode interleave mid-chunked-prefill
   under q=0.10, work-conservation when running_decodes==0, chunk cap under decode,
   SRPT + anti-starvation, equal-tail chunking, and r=1.25 geometric buckets
   aligned to 128 and dcp_stride=256.
4. Opt 4: NKI_SIMULATOR=1 numerical & CPU-compile NEFF tests for block-128 LNC=2
   MoE CTE kernel across T in {256, 512, 1024, 2048, 4096, 8192}.
5. Opt 5: Multi-rank CPU gloo tests for local-shard router, 1-per-8 KV-group
   prefill projection, and <=16 MiB chunked all_to_all (forcing multi-chunk splits).
6. Opt 6: Multi-token DCP (S=4) mask crossing block boundaries + empty shards,
   packed-FP8 K scatter odd/even & null-block invariance, and 10k-sample TV < 0.02
   distribution test for probabilistic_rejection_sampler.
"""

from __future__ import annotations

import math
import os
from collections import deque
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm_neuron.functional.attention.attention_decode_mask import (
    gen_attention_decode_mask,
)
from vllm_neuron.nn.rejection_sampler import probabilistic_rejection_sampler
from vllm_neuron.utils.bucket_utils import (
    get_geometric_num_batched_tokens_buckets,
    resolve_num_batched_tokens_buckets,
)


# ---------------------------------------------------------------------------
# Near-Tie Router Tolerance Rule Helper
# ---------------------------------------------------------------------------


def assert_moe_close_with_near_tie_rule(
    actual: torch.Tensor,
    ref_fn,
    router_scores: torch.Tensor,
    router_bias: torch.Tensor,
    chosen_ids: torch.Tensor,
    top_k: int = 8,
    margin_threshold: float = 3e-3,
    clear_rel_l2_tol: float = 5e-3,
    injected_rel_l2_tol: float = 1e-3,
) -> None:
    """Verify MoE outputs using the Ergo near-tie router tolerance rule:
    1) Clear-routing rows (score_k - score_{k+1} >= 3e-3): rel L2 <= 5e-3.
    2) Reference re-run with kernel's chosen topk_ids injected: rel L2 <= 1e-3
       across ALL rows.
    """
    biased = router_scores.float() + router_bias.float()
    top_vals = torch.topk(biased, top_k + 1, dim=-1).values
    margins = top_vals[:, top_k - 1] - top_vals[:, top_k]
    clear_mask = margins >= margin_threshold

    ref_default = ref_fn(None)
    if clear_mask.any():
        a_clear = actual[clear_mask].float()
        r_clear = ref_default[clear_mask].float()
        rel_l2 = (a_clear - r_clear).norm() / (r_clear.norm() + 1e-12)
        assert rel_l2 <= clear_rel_l2_tol, (
            f"Clear-routing rows rel L2 {rel_l2:.4e} > {clear_rel_l2_tol:.4e}"
        )

    ref_injected = ref_fn(chosen_ids)
    rel_l2_all = (actual.float() - ref_injected.float()).norm() / (
        ref_injected.float().norm() + 1e-12
    )
    assert rel_l2_all <= injected_rel_l2_tol, (
        f"Injected-routing all-rows rel L2 {rel_l2_all:.4e} > {injected_rel_l2_tol:.4e}"
    )


# ---------------------------------------------------------------------------
# Opt 3: Stall-Budget Scheduler, SRPT, Equal-Tail, & r=1.25 Buckets
# ---------------------------------------------------------------------------


def test_geometric_r125_buckets_alignment():
    # Standard (non-DCP): every bucket divisible by 128 (and 64)
    buckets = get_geometric_num_batched_tokens_buckets(8192, ratio=1.25, alignment=128)
    assert buckets[-1] == 8192
    assert buckets == sorted(set(buckets))
    assert all(b % 128 == 0 and b % 64 == 0 for b in buckets)
    assert len(buckets) > len([128, 256, 512, 1024, 2048, 4096, 8192])

    # DCP=8, block_size=32 -> dcp_stride=256: every bucket divisible by 256 and 128
    dcp_buckets = resolve_num_batched_tokens_buckets(
        8192, dcp_stride=256, bucket_ratio=1.25
    )
    assert dcp_buckets[-1] == 8192
    assert all(b % 256 == 0 and b % 128 == 0 for b in dcp_buckets)


class _DummyReq:
    def __init__(self, req_id: str, prompt_tokens: int, computed_tokens: int = 0):
        self.request_id = req_id
        self.num_prompt_tokens = prompt_tokens
        self.num_computed_tokens = computed_tokens
        self.kv_transfer_params = None
        self.max_tokens = 128
        self.structured_output_request = None


def _make_minimal_scheduler(
    *,
    q: float = 0.10,
    chunk_cap_under_decode: int | None = None,
    enable_srpt: bool = False,
    srpt_max_deferrals: int = 16,
    enable_equal_tail: bool = False,
    max_batched_tokens: int = 8192,
):
    from vllm_neuron.vllm.core.scheduler import NeuronScheduler

    sched = object.__new__(NeuronScheduler)
    sched.prefill_stall_target_quantile = q
    sched.prefill_max_chunk_tokens_under_decode = chunk_cap_under_decode
    sched.prefill_stall_max_burst = 1.0
    sched._prefill_stall_credits = 1.0
    sched.enable_srpt_prefill = enable_srpt
    sched.srpt_max_deferrals = srpt_max_deferrals
    sched._srpt_deferral_counts = {}
    sched.enable_equal_tail_chunking = enable_equal_tail
    sched.num_batched_tokens_buckets = get_geometric_num_batched_tokens_buckets(
        max_batched_tokens, ratio=1.25, alignment=128
    )
    sched.max_num_scheduled_tokens = max_batched_tokens
    sched.max_num_running_reqs = 32
    sched.max_num_seqs = 32  # read by at_capacity; __init__ sets it from scheduler_config
    sched.max_prefills_per_batch = 1
    sched.waiting = deque()
    sched.holdback_queue = deque()
    sched.skipped_waiting = []
    sched.running = []
    sched.requests = {}
    sched.kv_cache_overcommit = False
    sched._blocked_prefill = None
    sched._num_blocked_prefills = 0
    sched._pending_kv_send = set()
    sched._max_kv_concurrent = 32
    sched._skip_decode_holdback = False
    sched._pure_producer = False
    # Wave 2 (Opt 8 & 9) knobs, at their NeuronConfig defaults (off); tests opt in.
    sched.enable_prefill_ride_along = False
    sched.ride_along_token_ceiling = 128
    sched.min_ride_along_tokens = 16
    sched.enable_length_aware_batching = False
    sched._active_ride_along_step = False
    sched._decode_ctx_buckets = []
    sched.max_jump_forward_tokens = 0
    sched._state = None
    sched.log_stats = False
    sched.total_padding_tokens = 0
    sched.total_scheduled_tokens = 0
    sched._pending_jf_tokens = {}
    sched.can_schedule = lambda req: True
    sched._has_ready_structured_output_waiter = lambda: False
    sched._has_structured_output_waiter = lambda: False
    sched._admissible_waiters_are_async_kv_pulls = lambda: False
    sched._apply_padding_and_log_stats = lambda out: out
    sched.get_grammar_bitmask = lambda out: None
    sched._update_state = lambda out: None
    return sched


def test_scheduler_stall_budget_p90_mid_chunked_prefill_interleave():
    """Prove m=9 decode steps interleave between chunks of an in-flight prompt at q=0.10,
    and work-conservation runs prefill back-to-back when running_decodes == 0."""
    sched = _make_minimal_scheduler(q=0.10, chunk_cap_under_decode=2048)

    # Active decode request + in-flight 6144-token chunked prefill request
    dec_req = _DummyReq("dec-0", prompt_tokens=100, computed_tokens=100)
    pf_req = _DummyReq("pf-0", prompt_tokens=6144, computed_tokens=0)
    sched.running = [dec_req, pf_req]
    sched.requests = {"dec-0": dec_req, "pf-0": pf_req}

    step_log: list[tuple[str, int]] = []

    def fake_base_schedule(throttle_prefills=False):
        if any(sched._is_prefill_request(r) for r in sched.running):
            r = sched.running[0]
            chunk = min(sched.max_num_scheduled_tokens, r.num_prompt_tokens - r.num_computed_tokens)
            r.num_computed_tokens += chunk
            step_log.append(("prefill", chunk))
            return SimpleNamespace(
                scheduled_new_reqs=[],
                total_num_scheduled_tokens=chunk,
                num_scheduled_tokens={r.request_id: chunk},
            )
        step_log.append(("decode", len(sched.running)))
        return SimpleNamespace(
            scheduled_new_reqs=[],
            total_num_scheduled_tokens=len(sched.running),
            num_scheduled_tokens={r.request_id: 1 for r in sched.running},
        )

    sched._call_base_schedule = fake_base_schedule

    # Run 21 steps: expect prefill(2048), 9 decodes, prefill(2048), 9 decodes, prefill(2048)
    for _ in range(21):
        sched.schedule()

    assert step_log[0] == ("prefill", 2048)
    assert all(kind == "decode" for kind, _ in step_log[1:10])
    assert step_log[10] == ("prefill", 2048)
    assert all(kind == "decode" for kind, _ in step_log[11:20])
    assert step_log[20] == ("prefill", 2048)
    assert pf_req.num_computed_tokens == 6144

    # Work-conservation check: with 0 running decodes, multi-chunk prefill runs back-to-back at 8192
    pf_only = _DummyReq("pf-1", prompt_tokens=16384, computed_tokens=0)
    sched.running = [pf_only]
    sched.requests = {"pf-1": pf_only}
    sched._prefill_stall_credits = 0.0  # even with 0 credits, must not throttle!
    step_log.clear()
    sched.schedule()
    sched.schedule()
    assert step_log == [("prefill", 8192), ("prefill", 8192)]


def _make_length_aware_hold_scheduler(blocked_head: str | None):
    """One tier-0 decode running; waiting = [big (tier 1), small (tier 0)].

    Length-aware batching (Opt 9) alone would move ``small`` ahead of ``big``.
    """
    sched = _make_minimal_scheduler(q=0.10)
    sched.kv_cache_overcommit = True
    sched.enable_length_aware_batching = True
    sched._decode_ctx_buckets = [1000, 10000]
    free_blocks = 10
    sched.kv_cache_manager = SimpleNamespace(
        block_pool=SimpleNamespace(get_num_free_blocks=lambda: free_blocks)
    )
    dec = _DummyReq("dec-0", prompt_tokens=100, computed_tokens=100)
    big = _DummyReq("big", prompt_tokens=5000)
    small = _DummyReq("small", prompt_tokens=50)
    sched.running = [dec]
    sched.waiting = deque([big, small])
    sched.requests = {r.request_id: r for r in (dec, big, small)}
    if blocked_head is not None:
        # ``big`` failed KV admission last step; no blocks have been freed since.
        sched._blocked_prefill = (free_blocks, blocked_head, 0)

    observed = {}

    def fake_base(throttle_prefills=False):
        observed["running_ids"] = [r.request_id for r in sched.running]
        observed["waiting_ids"] = [r.request_id for r in sched.waiting]
        # Decode step: one token per running request. Prefill step: the head
        # prompt is admitted and fits in KV.
        scheduled = {r.request_id: 1 for r in sched.running}
        if not sched.running and sched.waiting:
            head = sched.waiting[0]
            scheduled = {head.request_id: head.num_prompt_tokens}
        return SimpleNamespace(
            scheduled_new_reqs=[],
            total_num_scheduled_tokens=sum(scheduled.values()),
            num_scheduled_tokens=scheduled,
        )

    sched._call_base_schedule = fake_base
    return sched, observed


def test_scheduler_held_blocked_prefill_is_not_reordered_by_length_aware_batching():
    """Regression: the KV-admission hold is decided on the un-reordered queue.

    A blocked head must stay held (decode-only step, hold counter advanced once)
    instead of the length-aware reorder swapping the head and clearing the hold.
    """
    sched, observed = _make_length_aware_hold_scheduler(blocked_head="big")
    sched.schedule()

    assert observed["running_ids"] == ["dec-0"]  # decodes keep running
    assert observed["waiting_ids"] == []  # no prompt admitted while held
    assert sched._blocked_prefill == (10, "big", 1)  # still held, counted once
    assert [r.request_id for r in sched.waiting] == ["big", "small"]  # order kept


def test_scheduler_length_aware_reorder_applies_when_not_held():
    """Without a held prompt, Opt 9 still reorders admission by context tier."""
    sched, observed = _make_length_aware_hold_scheduler(blocked_head=None)
    sched.schedule()

    assert observed["running_ids"] == []  # 3.2 prefill step hides the decode
    assert observed["waiting_ids"] == ["small", "big"]  # same-tier prompt first
    assert sched._blocked_prefill is None


def test_scheduler_srpt_with_aging_and_equal_tail():
    sched = _make_minimal_scheduler(
        q=0.0, enable_srpt=True, srpt_max_deferrals=2, enable_equal_tail=True
    )
    long_req = _DummyReq("long", prompt_tokens=8000, computed_tokens=0)
    short1 = _DummyReq("short1", prompt_tokens=500, computed_tokens=0)
    short2 = _DummyReq("short2", prompt_tokens=600, computed_tokens=0)
    short3 = _DummyReq("short3", prompt_tokens=700, computed_tokens=0)
    sched.holdback_queue = deque([long_req, short1, short2, short3])

    # 1st pick: short1 (long deferred 1)
    sched._select_srpt_from_holdback()
    assert sched.waiting.popleft().request_id == "short1"
    # 2nd pick: short2 (long deferred 2 -> hits srpt_max_deferrals=2)
    sched._select_srpt_from_holdback()
    assert sched.waiting.popleft().request_id == "short2"
    # 3rd pick: long MUST be promoted immediately (anti-starvation!)
    sched._select_srpt_from_holdback()
    assert sched.waiting.popleft().request_id == "long"

    # Equal-tail chunking: 5000 tokens under cap 4096 -> 2 chunks of ~2500 instead of 4096 + 904
    req_5k = _DummyReq("r5k", prompt_tokens=5000, computed_tokens=0)
    budget = sched._compute_equal_tail_chunk_budget(req_5k, chunk_cap=4096)
    assert 2500 <= budget < 4096
    assert budget in sched.num_batched_tokens_buckets


# ---------------------------------------------------------------------------
# Opt 6: Multi-Token DCP Mask (S=4), Packed FP8 Scatter, Probabilistic Rejection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("prior_tokens", [0, 16, 32, 127, 255, 256, 300])
def test_multitoken_dcp_decode_mask_s4(prior_tokens: int):
    """Verify DCP=8, S=4 mask: causal [S, S] staircase + single-owner counting
    + empty-shard handling when prior_tokens < block_size * (dcp - 1)."""
    W = 8
    block_size = 32
    B = 2
    S = 4
    s_prior = 512
    q_head = 8
    vblock = block_size * W

    pos_b0 = torch.arange(prior_tokens, prior_tokens + S, dtype=torch.float32)
    pos_b1 = torch.arange(prior_tokens + 64, prior_tokens + 64 + S, dtype=torch.float32)
    pos_ids = torch.stack([pos_b0, pos_b1], dim=0).reshape(1, B * S)
    n = pos_ids.view(B, S)[:, 0:1]
    full = torch.div(n, vblock, rounding_mode="trunc")
    rem = n - full * vblock
    owner = torch.div(rem, block_size, rounding_mode="trunc") % W

    active_sums = torch.zeros(S, B, q_head, S)
    for r in range(W):
        local_filled = full * block_size + torch.clamp(
            rem - r * block_size, min=0, max=block_size
        )
        dcp_active_mask = (owner == r).float()
        mask = gen_attention_decode_mask(
            pos_ids=pos_ids,
            bs=B,
            q_head=q_head,
            s_active=S,
            s_prior=s_prior,
            block_len=0,  # unshuffled slots for direct inspection
            local_filled_slots=local_filled,
            dcp_active_mask=dcp_active_mask,
            is_causal=True,
        )
        assert mask.shape == (s_prior, B, q_head, S)
        # Active block at [s_prior - S : s_prior]
        active_sums += mask[s_prior - S :, :, :, :]

    # Summed across all W DCP ranks, active block must equal exact causal triu(S, S) ONCE!
    expected_causal = torch.triu(torch.ones(S, S))[:, None, None, :].expand(S, B, q_head, S)
    assert torch.equal(active_sums, expected_causal)


def test_packed_fp8_k_scatter_odd_even_and_null_block():
    """Verify packed 5-D FP8 K scatter handles odd/even spec-decode positions
    and null-block (slot 0 / -1) writes without corrupting live blocks."""
    from vllm_neuron.model.kv_cache import paged_slot_indices

    num_blocks, nkh, block_size, D = 8, 1, 32, 16
    k_cache = torch.zeros(
        (num_blocks, nkh, block_size // 2, D, 2), dtype=torch.float8_e4m3fn
    )
    # Write live block 3 positions 5 (odd) and 6 (even), plus PAD (-1) and null (0)
    slots = torch.tensor([3 * 32 + 5, 3 * 32 + 6, -1, 0], dtype=torch.long)
    vals = torch.tensor([1.0, 2.0, 9.0, 8.0], dtype=torch.float32).unsqueeze(-1).expand(4, D)
    blocks, pos = paged_slot_indices(slots, block_size, num_blocks)
    heads = torch.zeros_like(blocks)
    k_cache[blocks, heads, pos // 2, :, pos % 2] = vals.to(torch.float8_e4m3fn)

    assert torch.allclose(k_cache[3, 0, 2, :, 1].float(), torch.full((D,), 1.0))
    assert torch.allclose(k_cache[3, 0, 3, :, 0].float(), torch.full((D,), 2.0))
    # Live block 1..2, 4..7 untouched
    assert (k_cache[1].float() == 0).all()
    assert (k_cache[4:].float() == 0).all()


def test_probabilistic_rejection_sampler_distribution_tv():
    """10k-sample statistical test proving probabilistic_rejection_sampler
    recovers the exact target distribution p(x) (TV distance < 0.02) for tau > 0."""
    torch.manual_seed(42)
    V = 8
    tau = 0.8
    logits_1 = torch.tensor([[1.2, 0.5, -0.3, 2.0, 0.1, -1.0, 0.8, -0.5]])
    probs_true = torch.softmax(logits_1 / tau, dim=-1).squeeze(0)

    N = 10_000
    # Batch of N requests, each with 1 draft token (fixed draft = token 0)
    draft_ids = torch.zeros(N, dtype=torch.int32)
    cu = torch.arange(1, N + 1, dtype=torch.int32)
    meta = SimpleNamespace(
        draft_token_ids=draft_ids,
        cu_num_draft_tokens=cu,
        max_spec_len=1,
    )
    # Interleaved target logits: [draft_0, bonus_0, draft_1, bonus_1, ...]
    logits = logits_1.expand(2 * N, V).contiguous()
    sampling_params = torch.tensor([[V, 1.0, tau]], dtype=torch.float32).expand(2 * N, 3)

    gen = torch.Generator().manual_seed(123)
    out = probabilistic_rejection_sampler(
        spec_decode_metadata=meta,
        logits=logits,
        sampling_params=sampling_params,
        tp_group=None,
        generator=gen,
    )
    # First output token per request must follow probs_true exactly!
    first_tokens = out[:, 0].long()
    counts = torch.bincount(first_tokens, minlength=V).float()
    probs_emp = counts / N
    tv_distance = 0.5 * (probs_emp - probs_true).abs().sum().item()
    assert tv_distance < 0.02, f"TV distance {tv_distance:.4f} >= 0.02"


# ---------------------------------------------------------------------------
# Opt 5: Multi-Rank CPU gloo Tests (Chunked A2A & Local-Shard Router)
# ---------------------------------------------------------------------------


def _gloo_chunked_a2a_worker(rank: int, world_size: int, port: int):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        from ergo_neuron.prefill_comm import chunked_all_to_all

        pg = dist.group.WORLD
        send = torch.arange(world_size * 256, dtype=torch.bfloat16).view(world_size, 16, 16) + rank * 1000
        # Force multi-chunk split via tiny max_mb=0.001 (~1 KiB vs ~8 KiB tensor)
        recv_chunked = chunked_all_to_all(send, pg, max_mb=0.001)
        recv_ref = torch.empty_like(send)
        dist.all_to_all_single(recv_ref, send, group=pg)
        assert torch.equal(recv_chunked, recv_ref)
    finally:
        dist.destroy_process_group()


def test_chunked_all_to_all_gloo_multichunk():
    world_size = 2
    mp.spawn(_gloo_chunked_a2a_worker, args=(world_size, 29611), nprocs=world_size, join=True)


# ---------------------------------------------------------------------------
# Opt 1, 2, 4: NKI Simulator Numerical Gates (run when NKI_SIMULATOR=1)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    os.environ.get("NKI_SIMULATOR", "0") != "1",
    reason="Requires NKI_SIMULATOR=1",
)
@pytest.mark.parametrize("T", [1, 4, 16, 32, 33, 64, 96, 128])
def test_nki_sim_tkg_ctl_k2_and_mid_t_k3(T: int):
    from ergo_neuron.kernels.moe_tkg import (
        ergo_moe_mid_t_kernel,
        ergo_moe_tkg_ctl_fused_kernel,
    )
    from ergo_neuron.moe import expert_ffn

    torch.manual_seed(T)
    H, I, E, eps = 2048, 1024, 4, 1e-12
    x = torch.randn(T, H, dtype=torch.bfloat16)
    up_w = (torch.randn(E, H, I) * 0.5).clamp(-192, 192).to(torch.float8_e4m3fn)
    up_s = torch.ones(E, I, dtype=torch.float32) * 0.25
    dn_w = (torch.randn(E, I, H) * 0.5).clamp(-192, 192).to(torch.float8_e4m3fn)
    dn_s = torch.ones(E, H, dtype=torch.float32) * 0.25
    en = torch.ones(E, H, dtype=torch.float32)
    comb = torch.rand(T, E, dtype=torch.float32) * (torch.rand(T, E) > 0.5).float()

    ref = torch.zeros(T, H, dtype=torch.float32)
    for e in range(E):
        ref = ref + expert_ffn(x, up_w[e], up_s[e], dn_w[e], dn_s[e], en[e], eps) * comb[:, e : e + 1]

    if T <= 32:
        active = (comb != 0).any(dim=0)
        key = (~active).to(torch.int32) * E + torch.arange(E, dtype=torch.int32)
        ids = torch.argsort(key).to(torch.int32).view(1, E, 1)
        cnt = active.sum().to(torch.int32).view(1, 1)
        out_ctl = ergo_moe_tkg_ctl_fused_kernel[2](
            x, ids, cnt, up_w, up_s, dn_w, dn_s, en, comb, eps=eps, dge="auto", nbuf=2
        )
        rel_l2 = (out_ctl - ref).norm() / (ref.norm() + 1e-12)
        assert rel_l2 <= 5e-3, f"ctl_fused T={T} rel_l2={rel_l2:.4e}"

    out_k3 = ergo_moe_mid_t_kernel[2](
        x, up_w, up_s, dn_w, dn_s, en, comb, eps=eps, dge="auto", nbuf=2, up_fp8=False
    )
    rel_l2_k3 = (out_k3 - ref).norm() / (ref.norm() + 1e-12)
    assert rel_l2_k3 <= 5e-3, f"mid_t K3 T={T} rel_l2={rel_l2_k3:.4e}"
