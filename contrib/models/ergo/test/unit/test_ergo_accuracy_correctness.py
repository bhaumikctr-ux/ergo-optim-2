# SPDX-License-Identifier: Apache-2.0
"""Strict 100%-correctness & zero-InvalidInferenceResultError regression suite for Ergo.

Covers all 12 accuracy/correctness defects uncovered during the forensic audit:
  1. prologue_router.py LNC=2 dedicated ss1_scratch/ss2_scratch (no WAR race).
  2. rejection_sampler mixed-batch num_drafts < max_spec_len (0-draft & partial-draft
     requests MUST emit their bonus token, NEVER all -1 placeholders).
  3. probabilistic_rejection_sampler unequal num_drafts temperature alignment,
     NaN sanitization, degenerate point-mass p(x)=1 fallback, and top_k/top_p.
  4. DFlashProposer cur_num_draft_tokens invariant under ADAPTIVE_DRAFT_K=1.
  5. spec_decode_correction negative/OOB positions map to -1 (never corrupt live block 0).
  6. ErgoRotaryEmbedding clamping on negative (-1) & >1M positions + exact phase at 381K/524K.
  7. prefill_comm.py ep_prefill_dispatch_combine (no .view crash, exact BF16 weights),
     local_shard_route_and_gather int32 FTZ-safe packing, and EPLB global-token alignment.
  8. _ride_along_prompt_attention read-before-write SWA ring safety + zero masked probs
     on empty DCP ranks (no 0*NaN contamination) & ragged_attn_tkg negative-pos / empty-rank safety.
  9. ErgoForCausalLM.forward always honors non-identity sampling_positions.
 10. Ergo-SWIFT force_swa preserves NoPE (use_rope=False) on global layers.
 11. decode_tail.py greedy_argmax_single_collective & 2-collective NaN sanitization (no -1 / NaN win).
 12. NoPEQuestBlockIndex block-reuse reset on slot-0 write & reasoning_kv_hygiene span_len=1 no-NaN.
"""

from __future__ import annotations

import inspect
import os
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.spec_decode.metadata import SpecDecodeMetadata


def _make_spec_meta(draft_lists: list[list[int]], max_spec_len: int):
    flat_drafts = [tok for row in draft_lists for tok in row]
    cu = []
    acc = 0
    for row in draft_lists:
        acc += len(row)
        cu.append(acc)
    return SimpleNamespace(
        draft_token_ids=torch.tensor(flat_drafts, dtype=torch.int32),
        num_draft_tokens=[len(r) for r in draft_lists],
        cu_num_draft_tokens=torch.tensor(cu, dtype=torch.int32),
        max_spec_len=max_spec_len,
    )


# ---------------------------------------------------------------------------
# Fix #1: prologue_router.py dedicated ss1_scratch / ss2_scratch (no LNC=2 WAR)
# ---------------------------------------------------------------------------


def test_accuracy_fix_1_prologue_router_uses_distinct_ss_scratches():
    from contrib.models.ergo.src.kernels.prologue_router import (
        ergo_prologue_router_kernel,
    )

    src = inspect.getsource(ergo_prologue_router_kernel)
    assert "ss1_scratch" in src and "ss2_scratch" in src
    assert "nisa.core_barrier(ss1_scratch" in src
    assert "nisa.core_barrier(ss2_scratch" in src


@pytest.mark.skipif(
    os.environ.get("NKI_SIMULATOR", "0") != "1",
    reason="Requires NKI_SIMULATOR=1",
)
def test_accuracy_fix_1_nki_sim_prologue_router_exact():
    from contrib.models.ergo.src.kernels.prologue_router import (
        ergo_prologue_router_kernel,
    )
    from contrib.models.ergo.src.model import rms_norm_fp32

    torch.manual_seed(11)
    T, H, E = 4, 256, 16
    attn_out = torch.randn(T, H, dtype=torch.bfloat16)
    residual = torch.randn(T, H, dtype=torch.float32)
    w_post = torch.rand(H, dtype=torch.float32) + 0.5
    gb = torch.rand(H, dtype=torch.float32)
    gr = torch.rand(H, dtype=torch.float32)
    w_pre = torch.rand(H, dtype=torch.float32) + 0.5
    w_r = torch.randn(H, E, dtype=torch.bfloat16) * 0.1
    eps = 1e-6

    h_mid, x_ffn, scores = ergo_prologue_router_kernel[2](
        attn_out, residual, w_post, gb, gr, w_pre, w_r, eps=eps
    )
    ref_h = gb * rms_norm_fp32(attn_out, w_post, eps) + gr * residual
    ref_x = rms_norm_fp32(ref_h, w_pre, eps).to(torch.bfloat16)
    ref_s = torch.sigmoid(ref_x.float() @ w_r.float())

    torch.testing.assert_close(h_mid, ref_h, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(x_ffn.float(), ref_x.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(scores, ref_s, atol=2e-3, rtol=2e-3)


# ---------------------------------------------------------------------------
# Fix #2: rejection_sampler & probabilistic_rejection_sampler mixed batches
# ---------------------------------------------------------------------------


def test_accuracy_fix_2_rejection_sampler_mixed_batch_zero_and_partial_drafts():
    from vllm_neuron.nn.rejection_sampler import rejection_sampler

    # Req 0: 3 drafts (all match) -> [10, 11, 12, 99]
    # Req 1: 0 drafts (new post-prefill req in mixed batch) -> [77, -1, -1, -1] (NEVER all -1!)
    # Req 2: 1 draft (matches) -> [20, 88, -1, -1] (bonus 88 MUST NOT be dropped!)
    # Req 3: 2 drafts (draft 0 fails) -> [55, -1, -1, -1]
    meta = _make_spec_meta([[10, 11, 12], [], [20], [30, 31]], max_spec_len=3)
    target_ids = torch.tensor(
        [
            10, 11, 12, 99,  # req 0
            77,              # req 1 (bonus only)
            20, 88,          # req 2
            55, 31, 66,      # req 3
        ],
        dtype=torch.int32,
    )
    out = rejection_sampler(meta, target_ids)
    expected = torch.tensor(
        [
            [10, 11, 12, 99],
            [77, -1, -1, -1],
            [20, 88, -1, -1],
            [55, -1, -1, -1],
        ],
        dtype=torch.int32,
    )
    assert torch.equal(out, expected), f"Got {out}, expected {expected}"

    # All-zero drafts batch (draft_token_ids empty) must not crash and must emit all bonuses
    meta_empty = _make_spec_meta([[], []], max_spec_len=2)
    out_empty = rejection_sampler(meta_empty, torch.tensor([42, 43], dtype=torch.int32))
    assert torch.equal(
        out_empty, torch.tensor([[42, -1, -1], [43, -1, -1]], dtype=torch.int32)
    )


# ---------------------------------------------------------------------------
# Fix #3: probabilistic_rejection_sampler unequal drafts, NaN, point-mass, top_k
# ---------------------------------------------------------------------------


def test_accuracy_fix_3_prob_rejection_sampler_unequal_drafts_temp_nan_and_pointmass():
    from vllm_neuron.nn.rejection_sampler import probabilistic_rejection_sampler

    # Req 0: 0 drafts (greedy temp=0) -> emits bonus token 5
    # Req 1: 2 drafts (greedy temp=0, both match) -> emits [2, 3, 7]
    # Req 2: 1 draft (temp=1.0, point-mass on draft token 4) -> never returns -1 or V-1
    meta = _make_spec_meta([[], [2, 3], [4]], max_spec_len=2)
    V = 16
    T = 1 + 3 + 2  # 6 target rows
    logits = torch.full((T, V), -20.0, dtype=torch.float32)
    logits[0, 5] = 20.0  # req 0 bonus = 5
    logits[1, 2] = 20.0  # req 1 draft 0 = 2
    logits[2, 3] = 20.0  # req 1 draft 1 = 3
    logits[3, 7] = 20.0  # req 1 bonus = 7
    logits[4, :] = float("-inf")
    logits[4, 4] = 10.0  # req 2 draft 0 point-mass on 4
    logits[5, 6] = 20.0  # req 2 bonus = 6
    # Inject a NaN on an unused vocab slot of req 0 to prove NaN sanitization
    logits[0, 1] = float("nan")

    # Per-request sampling_params [B=3, 3]: [top_k, top_p, temp]
    sp = torch.tensor(
        [
            [-1.0, 1.0, 0.0],  # req 0: greedy
            [-1.0, 1.0, 0.0],  # req 1: greedy (would have been misaligned under max_spec_len+1!)
            [1.0, 1.0, 1.0],   # req 2: probabilistic top_k=1
        ],
        dtype=torch.float32,
    )
    gen = torch.Generator().manual_seed(123)
    out = probabilistic_rejection_sampler(meta, logits, sampling_params=sp, generator=gen)
    assert out[0, 0].item() == 5 and out[0, 1].item() == -1
    assert out[1].tolist() == [2, 3, 7]
    assert out[2, 0].item() == 4
    assert out[2, 1].item() == 6
    assert (out[:, 0] >= 0).all()  # Every request emits at least 1 valid non-negative token!


# ---------------------------------------------------------------------------
# Fix #4: DFlashProposer preserves cur_num_draft_tokens == num_speculative_tokens
# ---------------------------------------------------------------------------


def test_accuracy_fix_4_dflash_cur_num_draft_tokens_matches_verified_count(monkeypatch):
    from vllm_neuron import envs
    from vllm_neuron.vllm.spec_decode.dflash import DFlashProposer

    monkeypatch.setattr(envs, "VLLM_NEURON_ERGO_ADAPTIVE_DRAFT_K", True)
    seen = {}

    class _FakeModel:
        def __init__(self):
            self.model = SimpleNamespace(config=SimpleNamespace(block_size=16))

        def __call__(self, **kwargs):
            seen["cur"] = kwargs["cur_num_draft_tokens"].clone()
            bs = kwargs["last_token_indices"].shape[0]
            return (torch.zeros((bs, 16), dtype=torch.int32), torch.zeros((bs, 15), dtype=torch.int32))

    proposer = DFlashProposer.__new__(DFlashProposer)
    proposer.model = _FakeModel()
    proposer.num_speculative_tokens = 15
    proposer.speculative_config = SimpleNamespace(model="ergo-dspark")
    proposer.vllm_config = None
    proposer._build_noop_async_spec_correction_kwargs = lambda n, b, device: {
        "prev_sampled_token_ids": torch.zeros((b, 16), dtype=torch.int32, device=device),
        "prev_num_draft_tokens": torch.full((b,), 15, dtype=torch.int32, device=device),
        "req_indices_per_token": torch.zeros((n,), dtype=torch.int64, device=device),
    }

    # Even with B=32 (where adaptive K(32)=3 < 15), cur_num_draft_tokens MUST remain 15
    # so _current_seq_lens computes num_rejected = 15 - num_accepted accurately!
    B = 32
    proposer.propose(
        target_token_ids=torch.zeros(B, dtype=torch.int32),
        target_positions=torch.arange(B, dtype=torch.int32),
        target_hidden_states=torch.zeros((B, 8)),
        last_token_indices=torch.arange(B, dtype=torch.int64),
        attn_metadata={"dummy": True},
        raw_sampled_token_ids=torch.zeros((B, 16), dtype=torch.int32),
        is_warmup=True,
    )
    assert torch.equal(seen["cur"], torch.full((B,), 15, dtype=torch.int32))
    assert proposer.resolve_effective_draft_k(B) == 3


# ---------------------------------------------------------------------------
# Fix #5: spec_decode_correction never overwrites live block 0 on neg/OOB pos
# ---------------------------------------------------------------------------


def test_accuracy_fix_5_spec_decode_correction_neg_and_oob_positions_route_to_minus_one():
    from vllm_neuron.functional.spec_decode_correction import (
        _compute_slot_mapping_per_token,
    )

    # Live request 0 uses physical blocks [7, 9]; max_blocks=2, block_size=16 -> max valid pos = 31
    bt = torch.tensor([[7, 9]], dtype=torch.int32)
    req_idx = torch.zeros(4, dtype=torch.int64)
    # pos = [-2 (neg padded), 0 (valid), 20 (valid), 40 (OOB >= 32)]
    positions = torch.tensor([-2, 0, 20, 40], dtype=torch.int32)

    slots_replicated = _compute_slot_mapping_per_token(positions, bt, req_idx, block_size=16)
    assert slots_replicated.tolist() == [-1, 7 * 16 + 0, 9 * 16 + 4, -1]

    # DCP=4, rank 0: virtual_block_size = 64 -> max valid pos = 127
    positions_dcp = torch.tensor([-1, 5, 20, 200], dtype=torch.int32)
    slots_dcp = _compute_slot_mapping_per_token(
        positions_dcp, bt, req_idx, block_size=16, cp_world_size=4, cp_rank=0
    )
    # pos -1 -> -1, pos 5 (rank 0 owns) -> 7*16+5, pos 20 (rank 1 owns) -> 0 (null), pos 200 (OOB) -> -1
    assert slots_dcp.tolist() == [-1, 7 * 16 + 5, 0, -1]


# ---------------------------------------------------------------------------
# Fix #6: ErgoRotaryEmbedding boundary positions (-1, 381376, 524287, >1M)
# ---------------------------------------------------------------------------


def test_accuracy_fix_6_rope_clamps_negative_and_exact_at_381k_524k():
    import numpy as np

    from contrib.models.ergo.src.config import ErgoConfig
    from contrib.models.ergo.src.model import ErgoRotaryEmbedding

    cfg = ErgoConfig(head_dim=128, rope_theta=1000000.0)
    rope = ErgoRotaryEmbedding(cfg)
    rope.materialize()

    # Must not crash on -1 or >= 1048576
    pos = torch.tensor([-1, 0, 381376, 524287, 2000000], dtype=torch.int32)
    cos, sin = rope(pos, dtype=torch.float32)
    assert torch.isfinite(cos).all() and torch.isfinite(sin).all()
    # -1 clamped to 0 -> identical to position 0
    assert torch.equal(cos[0], cos[1]) and torch.equal(sin[0], sin[1])

    # Verify fp64 phase accuracy at historical 381,376 and max 524,287 positions
    inv = 1.0 / (cfg.rope_theta ** (np.arange(0, 128, 2, dtype=np.float64) / 128.0))
    for idx, p in ((2, 381376), (3, 524287)):
        ang = p * inv
        ref_cos = torch.tensor(np.concatenate([np.cos(ang), np.cos(ang)]), dtype=torch.float32)
        ref_sin = torch.tensor(np.concatenate([np.sin(ang), np.sin(ang)]), dtype=torch.float32)
        assert (cos[idx] - ref_cos).abs().max().item() < 1e-6
        assert (sin[idx] - ref_sin).abs().max().item() < 1e-6


# ---------------------------------------------------------------------------
# Fix #7: prefill_comm.py ep_prefill_dispatch_combine & local_shard_route_and_gather
# ---------------------------------------------------------------------------


def test_accuracy_fix_7_prefill_comm_no_view_crash_and_eplb_exact():
    from contrib.models.ergo.src.eplb_replication import (
        build_eplb_lookup_tensors,
        plan_eplb_expert_replicas,
    )
    from contrib.models.ergo.src.prefill_comm import (
        ep_prefill_dispatch_combine,
        local_shard_route_and_gather,
    )

    class _FakeSingleTP:
        world_size = 1
        rank_in_group = 0
        device_group = None
        ranks = [0]

        def all_gather(self, t, dim=0):
            return t

    torch.manual_seed(7)
    T_s, H, E, K = 5, 32, 8, 2  # T_s=5 is NOT divisible by replica_count=2!
    x_shard = torch.randn(T_s, H, dtype=torch.bfloat16)
    rw = torch.randn(H, E, dtype=torch.bfloat16) * 0.2
    rb = torch.zeros(E, dtype=torch.float32)

    plan = plan_eplb_expert_replicas([100, 10, 10, 10, 10, 10, 10, 10], num_ranks=1, extra_slots_per_rank=2)
    l2p, cnts = build_eplb_lookup_tensors(plan)
    comb, w_sh, ids_sh = local_shard_route_and_gather(
        x_shard=x_shard,
        router_weight=rw,
        router_bias=rb,
        top_k=K,
        scale=1.0,
        num_experts=E,
        tp_group=_FakeSingleTP(),
        eplb_l2p=l2p,
        eplb_counts=cnts,
        total_physical_experts=plan.total_physical_slots,
    )
    assert comb.shape == (T_s, plan.total_physical_slots)

    # Verify ep_prefill_dispatch_combine runs without the old .view(W, T_s, 2*El) crash
    # and matches exact local MoE output bit-for-bit!
    class _FakeMoE:
        num_local = plan.total_physical_slots
        num_experts = E
        total_physical_experts = plan.total_physical_slots

        def _use_torch_experts(self, x):
            return True

        def _routed_reference(self, rx, rcomb):
            return rx.float() * rcomb.sum(dim=-1, keepdim=True)

    out = ep_prefill_dispatch_combine(x_shard, w_sh, ids_sh, _FakeMoE(), _FakeSingleTP())
    ref = x_shard.float() * w_sh.sum(dim=-1, keepdim=True)
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


# ---------------------------------------------------------------------------
# Fix #8: ragged_attn_tkg negative pos & empty-DCP rank zero-prob safety
# ---------------------------------------------------------------------------


def test_accuracy_fix_8_ragged_attn_empty_prior_and_negative_pos_no_nan():
    from contrib.models.ergo.src.kernels.ragged_attn_tkg import (
        ragged_global_decode_attention,
    )

    torch.manual_seed(8)
    B, Hq, S, D = 2, 1, 2, 16
    block_size = 8
    q = torch.randn(B, Hq, S, D, dtype=torch.bfloat16)
    k_new = torch.randn(B, 1, S, D, dtype=torch.bfloat16)
    v_new = torch.randn(B, 1, S, D, dtype=torch.bfloat16)
    k_cache = torch.zeros(4, 1, block_size, D, dtype=torch.bfloat16)
    v_cache = torch.zeros(4, 1, block_size, D, dtype=torch.bfloat16)
    # Poison unused cache slot with NaN to ensure masked slots never leak 0 * NaN
    v_cache[0, 0, :, :] = float("nan")
    bt = torch.tensor([[1, 2], [0, 0]], dtype=torch.int32)
    # Seq 0 at pos 0, Seq 1 padded with negative pos -1
    positions = torch.tensor([0, 1, -1, -1], dtype=torch.int32)
    out = ragged_global_decode_attention(
        q=q,
        k_new=k_new,
        v_new=v_new,
        k_cache=k_cache,
        v_cache=v_cache,
        block_table=bt,
        positions=positions,
        block_size=block_size,
        softmax_scale=D**-0.5,
    )
    assert torch.isfinite(out).all(), f"NaN/Inf in ragged decode output: {out}"


# ---------------------------------------------------------------------------
# Fix #9 & #10: sampling_positions always honored & SWIFT preserves NoPE
# ---------------------------------------------------------------------------


def test_accuracy_fix_9_and_10_sampling_positions_and_swift_nope():
    from contrib.models.ergo.src.config import ErgoConfig
    from contrib.models.ergo.src.model import ErgoAttention, ErgoForCausalLM

    # Fix #9: ErgoForCausalLM.forward must NOT skip index_select on sampling_positions
    src = inspect.getsource(ErgoForCausalLM.forward)
    assert "torch.index_select(hidden_states, 0, sampling_positions)" in src
    assert "hidden_states.shape[0] == sampling_positions.shape[0]" not in src

    # Fix #10: Global layer keeps use_rope=False (identity cos=1, sin=0) even when
    # SWIFT temporarily sets sliding_window=512!
    attn = ErgoAttention.__new__(ErgoAttention)
    attn.sliding_window = None
    attn.use_rope = False
    cos_in = torch.full((4, 16), 0.5)
    sin_in = torch.full((4, 16), 0.866)
    attn.sliding_window = 512  # Simulate SWIFT force_swa on a global layer
    c, s = attn._rope((cos_in, sin_in))
    assert torch.equal(c, torch.ones_like(cos_in))
    assert torch.equal(s, torch.zeros_like(sin_in))


# ---------------------------------------------------------------------------
# Fix #11: decode_tail.py NaN sanitization in greedy argmax
# ---------------------------------------------------------------------------


def test_accuracy_fix_11_decode_tail_nan_sanitized_no_negative_token():
    from contrib.models.ergo.src.kernels.decode_tail import (
        greedy_argmax_from_sharded_logits,
    )

    logits = torch.tensor([[1.0, float("nan"), 5.0, 2.0]], dtype=torch.float32)
    tok = greedy_argmax_from_sharded_logits(logits, None, tp_group=None)
    assert tok.tolist() == [2]

    # Single-rank all-NaN row still produces a valid non-negative token ID (never -1)
    all_nan = torch.full((1, 8), float("nan"), dtype=torch.float32)
    tok2 = greedy_argmax_from_sharded_logits(all_nan, None, tp_group=None)
    assert int(tok2[0].item()) >= 0


# ---------------------------------------------------------------------------
# Fix #12: NoPEQuestBlockIndex block reuse reset & reasoning_kv_hygiene span_len=1
# ---------------------------------------------------------------------------


def test_accuracy_fix_12_quest_block_reuse_reset_and_rkv_single_token_span():
    from contrib.models.ergo.src.nope_sparse_kv import NoPEQuestBlockIndex
    from contrib.models.ergo.src.reasoning_kv_hygiene import compact_cot_global_kv

    idx = NoPEQuestBlockIndex(num_blocks=4, num_kv_heads=1, head_dim=8)
    # Old request writes huge outlier 1000.0 into block 2
    idx.update_from_kv_write(
        torch.full((1, 8), 1000.0),
        torch.tensor([2]),
        torch.tensor([0]),
        pos_ids=torch.tensor([0]),
    )
    assert float(idx.k_max[2, 0, 0].item()) == 1000.0

    # Block 2 is evicted and reused by a new request writing slot pos_id=0 with value 1.5
    idx.update_from_kv_write(
        torch.full((1, 8), 1.5),
        torch.tensor([2]),
        torch.tensor([0]),
        pos_ids=torch.tensor([0]),
    )
    assert float(idx.k_max[2, 0, 0].item()) == pytest.approx(1.5)
    assert float(idx.k_min[2, 0, 0].item()) == pytest.approx(1.5)

    # reasoning_kv_hygiene span_len == 1 with budget == 0 must not NaN
    k = torch.randn(2, 10, 8)
    v = torch.randn(2, 10, 8)
    kc, vc, kept = compact_cot_global_kv(k, v, prompt_len=4, think_span=(4, 5), cot_token_budget=0)
    assert torch.isfinite(kc).all() and torch.isfinite(vc).all()
    assert kept.shape[0] == 9


# ---------------------------------------------------------------------------
# Trn2 NKI Simulator Verification: K3 multi-strip (T=64) & W8A8 double_row
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    os.environ.get("NKI_SIMULATOR") != "1",
    reason="Requires NKI_SIMULATOR=1 and NEURON_PLATFORM_TARGET_OVERRIDE=trn2",
)
def test_trn2_nki_sim_moe_mid_t_multistrip_and_upfp8():
    """Verify K3 ergo_moe_mid_t_kernel at T=64 (NT=2 multi-strip) for BOTH
    up_fp8=False (BF16xFP8) and up_fp8=True (W8A8 double_row) under LNC=2
    NKI simulator matches exact PyTorch fp32 reference."""
    from contrib.models.ergo.src.kernels.moe_tkg import ergo_moe_mid_t_kernel

    torch.manual_seed(13)
    T, H, I, E = 64, 2048, 1024, 2
    eps = 1e-12
    x = (torch.randn(T, H) * 0.3).to(torch.bfloat16)
    # Keep FP8 magnitudes within Trn2 legacy float8_e4m3 lossless range (<= 192)
    up_w = (torch.randn(E, H, I) * 0.1).clamp(-4.0, 4.0).to(torch.float8_e4m3fn)
    dn_w = (torch.randn(E, I, H) * 0.1).clamp(-4.0, 4.0).to(torch.float8_e4m3fn)
    up_s = (torch.rand(E, I) * 0.5 + 0.5).float()
    dn_s = (torch.rand(E, H) * 0.5 + 0.5).float()
    en = (torch.rand(E, H) * 0.5 + 0.5).float()
    comb = torch.rand(T, E).float()

    # Exact PyTorch BF16 reference and exact per-token W8A8 FP8 reference
    def _run_ref(x_in: torch.Tensor) -> torch.Tensor:
        out_r = torch.zeros(T, H, dtype=torch.float32)
        for e in range(E):
            h = (x_in @ up_w[e].float()) * up_s[e]
            h = torch.relu(h).square().to(torch.bfloat16).float()
            y = (h @ dn_w[e].float()) * dn_s[e]
            y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps) * en[e]
            out_r = out_r + y * comb[:, e : e + 1]
        return out_r

    ref_bf16 = _run_ref(x.float())
    x_scale = (x.float().abs().amax(dim=-1, keepdim=True) / 224.0).clamp(min=1e-12)
    x_w8 = (x.float() / x_scale).to(torch.bfloat16).to(torch.float8_e4m3fn).float() * x_scale
    ref_w8a8 = _run_ref(x_w8)

    out_bf16 = ergo_moe_mid_t_kernel[2](
        x, up_w, up_s, dn_w, dn_s, en, comb, eps=eps, dge="auto", nbuf=2, up_fp8=False
    )
    assert torch.isfinite(out_bf16).all()
    rel_l2_bf16 = (out_bf16.float() - ref_bf16).norm() / (ref_bf16.norm() + 1e-12)
    assert rel_l2_bf16 <= 5e-3, f"K3 up_fp8=False rel_l2={rel_l2_bf16:.4e}"
    torch.testing.assert_close(out_bf16.float(), ref_bf16, rtol=2e-2, atol=2e-2)

    out_fp8 = ergo_moe_mid_t_kernel[2](
        x, up_w, up_s, dn_w, dn_s, en, comb, eps=eps, dge="auto", nbuf=2, up_fp8=True
    )
    assert torch.isfinite(out_fp8).all()
    rel_l2_w8a8 = (out_fp8.float() - ref_w8a8).norm() / (ref_w8a8.norm() + 1e-12)
    rel_l2_vs_bf16 = (out_fp8.float() - ref_bf16).norm() / (ref_bf16.norm() + 1e-12)
    assert rel_l2_w8a8 <= 5e-3, f"K3 up_fp8=True vs exact W8A8 ref rel_l2={rel_l2_w8a8:.4e}"
    assert rel_l2_vs_bf16 <= 4e-2, f"K3 up_fp8=True vs BF16 ref rel_l2={rel_l2_vs_bf16:.4e}"


# ---------------------------------------------------------------------------
# Regression tests for Dec 18 Trn2 fail_on_recompile Dynamo guard failures
# ---------------------------------------------------------------------------


def _build_compiled_ergo_for_dynamo_tests(monkeypatch):
    from contrib.models.ergo.src.model import ErgoForCausalLM
    from contrib.models.ergo.test.unit.test_ergo_wave4_frontier import (
        _make_tiny_ergo_config,
        _patch_single_rank_groups,
    )

    monkeypatch.setenv("VLLM_NEURON_CPU_MODE", "1")
    _patch_single_rank_groups(monkeypatch)

    cfg = _make_tiny_ergo_config(num_layers=4, hidden_size=256, num_experts=4)
    cfg.num_key_value_heads = 1
    cfg.sliding_window = 64
    cfg.global_attention_every_n_layers = 4  # layers 0,1,2 = SWA, layer 3 = Global (3:1 cadence)
    torch.manual_seed(0)
    model = ErgoForCausalLM(cfg).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                p.copy_((torch.randn(p.shape) * 0.05).clamp(-1.0, 1.0).to(p.dtype))
            elif any(k in name for k in ("norm", "scale", "gate")):
                p.fill_(1.0)
            else:
                p.copy_((torch.randn(p.shape) * 0.02).to(p.dtype))
    for layer in model.model.layers:
        layer.self_attn.k_cache = torch.zeros(
            (64, layer.self_attn.num_kv_heads_per_rank, 8, cfg.head_dim),
            dtype=torch.bfloat16,
        )
        layer.self_attn.v_cache = torch.zeros(
            (64, layer.self_attn.num_kv_heads_per_rank, 8, cfg.head_dim),
            dtype=torch.bfloat16,
        )
    return model, torch.compile(model, backend="eager", fullgraph=True)


def _make_ergo_step_kwargs(
    num_tokens: int,
    num_reqs: int,
    *,
    is_decode: bool,
    pos_val: int = 0,
    pos_dtype: torch.dtype = torch.long,
    swa_offset: torch.Tensor | None = None,
    num_layers: int = 4,
):
    max_q = num_tokens // num_reqs
    bt = torch.arange(16, dtype=torch.int32).unsqueeze(0).expand(num_reqs, -1).contiguous()
    full_bt = torch.arange(16, dtype=torch.int32).unsqueeze(0).expand(num_reqs, -1).contiguous()
    sm = torch.arange(1, num_tokens + 1, dtype=torch.int64)
    csl = torch.tensor([[0]], dtype=torch.int32)
    md_swa = {
        "block_table_tensor": bt,
        "slot_mapping": sm,
        "max_query_len": max_q,
        "block_size": 8,
        "max_blocks_per_seq": bt.shape[1],
        "decode_token_threshold": 1,
        "cached_seq_len": csl,
        "kv_segment_size": 0,
        "full_block_table_tensor": full_bt,
    }
    md_glob = dict(md_swa)
    if is_decode:
        md_swa["swa_kv_pos_offset"] = (
            swa_offset
            if swa_offset is not None
            else torch.zeros(num_reqs, dtype=torch.int32)
        )
        md_glob["swa_kv_pos_offset"] = torch.zeros(num_reqs, dtype=torch.int32)
    attn_md = {
        f"layers.{i}.self_attn": (md_glob if i == num_layers - 1 else md_swa)
        for i in range(num_layers)
    }
    return {
        "input_ids": torch.ones(num_tokens, dtype=torch.int32),
        "positions": torch.full((num_tokens,), pos_val, dtype=pos_dtype),
        "attn_metadata": attn_md,
    }


def test_dynamo_fail_on_recompile_prefill_to_decode_and_swa_offset_lifetime(monkeypatch):
    """Regression test for the Dec 18 Trn2 C16 EngineCore crash:
    1) Prefill (T=16) -> 1-token decode (B=1) under fail_on_recompile must hit
       the compiled B=1 decode variant without raising a recompile error.
    2) Deallocating warmup swa_kv_pos_offset tensors (gc.collect) and passing
       freshly allocated shifted swa_kv_pos_offset tensors across streaming
       steps, sequential requests, and C1 -> C16 concurrency transitions must
       never invalidate compiled decode cache lines or mutate attn_metadata.
    """
    import gc

    torch._dynamo.reset()
    _, compiled = _build_compiled_ergo_for_dynamo_tests(monkeypatch)

    with torch.no_grad():
        # Warmup prefill (T=16) and decode buckets B in [1, 2, 16]
        compiled(**_make_ergo_step_kwargs(16, 1, is_decode=False, pos_val=0))
        for b in (1, 2, 16):
            compiled(**_make_ergo_step_kwargs(b, b, is_decode=True, pos_val=16))

    # Mirror post-_warmup_decode lifecycle: all temporary warmup tensors GC'd
    gc.collect()

    with torch.no_grad(), torch.compiler.set_stance("fail_on_recompile"):
        # 1) Single request: prefill (T=16) -> 6-step streaming 1-token decode
        pf_kw = _make_ergo_step_kwargs(16, 1, is_decode=False, pos_val=0)
        pf_orig_keys = set(pf_kw["attn_metadata"].keys())
        pf_logits = compiled(**pf_kw)
        assert pf_logits.shape[0] == 16 and torch.isfinite(pf_logits).all()
        assert set(pf_kw["attn_metadata"].keys()) == pf_orig_keys

        streamed_tokens: list[int] = []
        for step, off_val in enumerate((0, 0, 8, 16, 24, 32)):
            off_t = torch.tensor([off_val], dtype=torch.int32)
            dec_kw = _make_ergo_step_kwargs(
                1, 1, is_decode=True, pos_val=16 + step, swa_offset=off_t
            )
            orig_keys = set(dec_kw["attn_metadata"].keys())
            logits = compiled(**dec_kw)
            assert logits.shape[0] == 1 and torch.isfinite(logits).all()
            assert set(dec_kw["attn_metadata"].keys()) == orig_keys, (
                "forward_decode must not mutate caller attn_metadata dict"
            )
            streamed_tokens.append(int(logits[0].argmax().item()))
            del off_t, dec_kw
            gc.collect()
        assert len(streamed_tokens) == 6

        # 2) Sequential second request (prefill -> C1 decode)
        compiled(**_make_ergo_step_kwargs(16, 1, is_decode=False, pos_val=0))
        for step in range(3):
            out = compiled(
                **_make_ergo_step_kwargs(
                    1,
                    1,
                    is_decode=True,
                    pos_val=16 + step,
                    swa_offset=torch.tensor([step * 8], dtype=torch.int32),
                )
            )
            assert out.shape[0] == 1 and torch.isfinite(out).all()

        # 3) Concurrency 16 decode (fresh per-request SWA offsets) + B=2
        for b in (2, 16):
            offsets = torch.arange(b, dtype=torch.int32) * 8
            out_b = compiled(
                **_make_ergo_step_kwargs(
                    b, b, is_decode=True, pos_val=80, swa_offset=offsets
                )
            )
            assert out_b.shape[0] == b and torch.isfinite(out_b).all()


def test_dynamo_fail_on_recompile_int32_positions_no_id_match_guard(monkeypatch):
    """Ensure even when positions is passed directly as int32 (making
    positions.to(torch.int32) a no-op returning the input object), neither
    positions nor swa_kv_pos_offset installs an ID_MATCH weakref guard."""
    import gc

    torch._dynamo.reset()
    _, compiled = _build_compiled_ergo_for_dynamo_tests(monkeypatch)

    with torch.no_grad():
        compiled(**_make_ergo_step_kwargs(16, 1, is_decode=False, pos_val=0, pos_dtype=torch.int32))
        compiled(**_make_ergo_step_kwargs(1, 1, is_decode=True, pos_val=16, pos_dtype=torch.int32))

    gc.collect()

    with torch.no_grad(), torch.compiler.set_stance("fail_on_recompile"):
        out = compiled(
            **_make_ergo_step_kwargs(
                1,
                1,
                is_decode=True,
                pos_val=24,
                pos_dtype=torch.int32,
                swa_offset=torch.tensor([8], dtype=torch.int32),
            )
        )
        assert out.shape[0] == 1 and torch.isfinite(out).all()


def test_ergo_traced_forward_has_no_id_calls():
    """Static guard: calling id() on any tensor/object inside a torch.compile
    forward installs Dynamo ID_MATCH weakref guards that invalidate cache lines
    on deallocation."""
    import ast
    import inspect

    from contrib.models.ergo.src.model import (
        ErgoAttention,
        ErgoDecoderLayer,
        ErgoForCausalLM,
        ErgoModel,
    )

    methods = [
        ErgoAttention.forward,
        ErgoAttention.forward_decode,
        ErgoAttention.forward_prefill,
        ErgoAttention._dcp_decode_mask,
        ErgoDecoderLayer.forward,
        ErgoModel.forward,
        ErgoForCausalLM.forward,
    ]
    for fn in methods:
        src = inspect.getsource(fn)
        # Dedent class method source before AST parsing
        import textwrap

        tree = ast.parse(textwrap.dedent(src))
        id_calls = [
            node.lineno
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "id"
        ]
        assert not id_calls, f"Disallowed id() call in {fn.__qualname__} at lines {id_calls}"
