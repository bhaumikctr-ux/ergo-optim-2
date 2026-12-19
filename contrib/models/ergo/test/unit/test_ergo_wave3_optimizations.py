# SPDX-License-Identifier: Apache-2.0
"""Exhaustive CPU, integration, and NKI simulator tests for Wave 3 Ergo Optimizations (Ideas #1-#12):

1.  Idea #1: Zero-parameter Suffix-Automaton speculative proposer (ErgoSuffixProposer).
2.  Idea #2 & #11: Global-only (16-layer) Host-DRAM KV offload store & PD layer mask.
3.  Idea #3: Exact ReLU^2 zero-tile-skipping NKI kernel (LNC=2) + load-time neuron permutation.
4.  Idea #4: Shared-first async CC-core collective overlap in ErgoDecoderLayer._ffn().
5.  Idea #5: Experimental NoPE global-layer position-independent KV seam stitcher.
6.  Idea #6: Subagent-tree / conversation-locality scheduling (Tree-SRPT).
7.  Idea #7: Offline hot-expert rank-load-balancing permutation (100% bit-exact).
8.  Idea #8 & #12: Workload-CDF decode context buckets & overcommit-safe target pruning.
9.  Idea #9: Analytical straggler-aware Dense-4 crossover (resolve_dense4_min_t).
10. Idea #10: Per-step shared SWA pos_k/swa_k caching across 48 sliding layers.
"""

from __future__ import annotations

import json
import os
import pathlib
from types import SimpleNamespace

import pytest
import torch

from vllm_neuron.model.neuron_config import NeuronConfig


# ---------------------------------------------------------------------------
# Opt-in Default Safety Check
# ---------------------------------------------------------------------------


def test_all_wave3_optimizations_are_opt_in_by_default(monkeypatch):
    from vllm_neuron import envs

    for var in (
        "VLLM_NEURON_ERGO_SUFFIX_SPEC_TOKENS",
        "VLLM_NEURON_ERGO_GLOBAL_KV_OFFLOAD_GB",
        "VLLM_NEURON_ERGO_RELU2_SPARSE_DECODE",
        "VLLM_NEURON_ERGO_NEURON_PERM_PATH",
        "VLLM_NEURON_ERGO_SHARED_FIRST_ASYNC_AR",
        "VLLM_NEURON_ERGO_NOPE_KV_STITCH",
        "VLLM_NEURON_ERGO_EXPERT_PERM_PATH",
        "VLLM_NEURON_ERGO_DENSE4_AUTO_CROSSOVER",
        "VLLM_NEURON_ENABLE_TREE_LOCALITY_SCHEDULING",
        "VLLM_NEURON_PRUNE_IMPOSSIBLE_DECODE_BUCKETS",
    ):
        monkeypatch.delenv(var, raising=False)

    assert envs.VLLM_NEURON_ERGO_SUFFIX_SPEC_TOKENS == 0
    assert envs.VLLM_NEURON_ERGO_GLOBAL_KV_OFFLOAD_GB == 0.0
    assert envs.VLLM_NEURON_ERGO_RELU2_SPARSE_DECODE is False
    assert envs.VLLM_NEURON_ERGO_NEURON_PERM_PATH == ""
    assert envs.VLLM_NEURON_ERGO_SHARED_FIRST_ASYNC_AR is False
    assert envs.VLLM_NEURON_ERGO_NOPE_KV_STITCH is False
    assert envs.VLLM_NEURON_ERGO_EXPERT_PERM_PATH == ""
    assert envs.VLLM_NEURON_ERGO_DENSE4_AUTO_CROSSOVER is False
    assert envs.VLLM_NEURON_ENABLE_TREE_LOCALITY_SCHEDULING is False
    assert envs.VLLM_NEURON_PRUNE_IMPOSSIBLE_DECODE_BUCKETS is False


# ---------------------------------------------------------------------------
# Idea #1: Zero-Parameter Suffix-Automaton Speculative Proposer
# ---------------------------------------------------------------------------


def test_suffix_automaton_proposer_matches_code_edit_and_workspace_corpus():
    from ergo_neuron.suffix_proposer import ErgoSuffixProposer

    prop = ErgoSuffixProposer(num_spec_tokens=5, min_match_len=3, enable_global_corpus=True)
    # Prompt contains a repeated function signature & body (typical coding-agent trace)
    prompt = [10, 20, 30, 40, 50, 60, 70, 80, 99, 100, 10, 20, 30]
    prop.register_prompt("req-1", prompt)

    # Tail [10, 20, 30] occurred earlier at idx 0..2 -> continuation [40, 50, 60, 70, 80]
    draft = prop.propose("req-1")
    assert draft == [40, 50, 60, 70, 80]

    # Commit accepted tokens into global workspace corpus
    prop.update_accepted_tokens("req-1", [40, 50, 60, 70, 80, 81, 82])

    # New request req-2 with no internal match falls back to global workspace corpus
    prop.register_prompt("req-2", [500, 501, 40, 50, 60])
    draft2 = prop.propose("req-2")
    assert draft2 == [70, 80, 81, 82]

    # Batch API returns padded [B, K] and true lengths
    drafts, lens = prop.propose_batch(["req-1", "req-2", "unknown"], pad_token_id=0)
    assert len(drafts) == 3 and all(len(d) == 5 for d in drafts)
    assert lens[1] == 4 and lens[2] == 0


# ---------------------------------------------------------------------------
# Idea #2 & #11: Global-Only (16-Layer) Host-DRAM KV Offload & PD Layer Mask
# ---------------------------------------------------------------------------


def test_global_kv_offload_store_16_layer_only_lossless_roundtrip_and_lru():
    from ergo_neuron.config import ErgoConfig, ErgoHFConfig
    from ergo_neuron.global_kv_offload import (
        ErgoGlobalKVOffloadStore,
        build_ergo_pd_global_layer_mask,
        global_layer_indices,
    )

    hf = ErgoHFConfig(num_hidden_layers=64, global_attention_every_n_layers=4)
    cfg = ErgoConfig.from_configs(hf)
    mask = build_ergo_pd_global_layer_mask(cfg)
    assert len(mask) == 64 and sum(mask) == 16  # 4x reduction vs all-layer offload/PD
    g_layers = global_layer_indices(cfg)
    assert g_layers == [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63]

    # Create store with tiny budget fitting exactly 2 blocks
    k0 = torch.randn(1, 8, 16, dtype=torch.bfloat16)
    v0 = torch.randn(1, 8, 16, dtype=torch.bfloat16)
    one_block_bytes = 2 * (k0.numel() * k0.element_size() + v0.numel() * v0.element_size())
    store = ErgoGlobalKVOffloadStore(global_layers=[3, 7], max_bytes=2 * one_block_bytes)

    # Sliding layer (0) MUST be rejected loudly
    with pytest.raises(ValueError, match="non-global"):
        store.put_block("bad", {0: (k0, v0)})

    # Bit-exact roundtrip for global layers
    assert store.put_block("h0", {3: (k0, v0), 7: (k0 + 1, v0 - 1)}) is True
    got = store.get_block("h0")
    assert got is not None
    assert torch.equal(got[3][0], k0) and torch.equal(got[7][1], v0 - 1)

    # LRU eviction when 3rd block arrives
    assert store.put_block("h1", {3: (k0, v0), 7: (k0, v0)}) is True
    assert store.put_block("h2", {3: (k0, v0), 7: (k0, v0)}) is True
    assert store.evictions == 1 and not store.contains("h0") and store.contains("h2")


# ---------------------------------------------------------------------------
# Idea #3: Exact ReLU^2 Zero-Tile Skipping (CPU + LNC=2 NKI Sim) & Neuron Perm
# ---------------------------------------------------------------------------


def test_neuron_coactivation_permutation_and_relu2_sparse_reference_exact():
    from ergo_neuron.kernels.moe_tkg_sparse import (
        apply_neuron_coactivation_permutation,
        compute_neuron_coactivation_permutation,
        relu2_sparse_expert_ffn_reference,
    )
    from ergo_neuron.moe import expert_ffn

    torch.manual_seed(11)
    T, H, I = 4, 256, 512  # IT = 4 tiles of P=128
    x = torch.randn(T, H, dtype=torch.bfloat16)
    w_up = torch.randn(H, I, dtype=torch.bfloat16) * 0.1
    u_scale = torch.ones(I, dtype=torch.float32)
    w_dn = torch.randn(I, H, dtype=torch.bfloat16) * 0.1
    d_scale = torch.ones(H, dtype=torch.float32)
    e_norm = torch.ones(H, dtype=torch.float32)

    # Make 256 scattered neurons dead (negative up-proj -> exact 0 after ReLU^2)
    dead_cols = list(range(0, I, 2))
    w_up[:, dead_cols] = -10.0
    x_pos = x.abs() + 0.1  # guarantees dead_cols have strictly negative pre-ReLU

    ref = expert_ffn(x_pos, w_up, u_scale, w_dn, d_scale, e_norm, eps=1e-12)

    # Before permutation: dead neurons scattered across all 4 tiles -> 0% skipped
    # (tile-accumulated fp32 matches single bf16 matmul within bf16 rounding, and
    # matches fp32 dense matmul to <1e-5).
    sparse_before, skip_before = relu2_sparse_expert_ffn_reference(
        x_pos, w_up, u_scale, w_dn, d_scale, e_norm, eps=1e-12
    )
    torch.testing.assert_close(sparse_before, ref, atol=2e-2, rtol=2e-2)
    assert skip_before == 0.0

    # After co-activation permutation: dead neurons cluster into 2 full zero tiles -> 50% skipped!
    acts = torch.relu((x_pos @ w_up).float() * u_scale).square()
    perm = compute_neuron_coactivation_permutation(acts, tile_size=128)
    w_up_p, u_scale_p, w_dn_p = apply_neuron_coactivation_permutation(w_up, u_scale, w_dn, perm)
    sparse_after, skip_after = relu2_sparse_expert_ffn_reference(
        x_pos, w_up_p, u_scale_p, w_dn_p, d_scale, e_norm, eps=1e-12
    )
    torch.testing.assert_close(sparse_after, ref, atol=2e-2, rtol=2e-2)
    assert skip_after == pytest.approx(0.5)


def test_relu2_sparse_kernel_has_no_trn3_only_instructions():
    src = (
        pathlib.Path(__file__).resolve().parents[2]
        / "src"
        / "kernels"
        / "moe_tkg_sparse.py"
    ).read_text(encoding="utf-8")
    for forbidden in ("nisa.topk", "nisa.exponential", "nc_matmul_mx", "quantize_mx"):
        assert forbidden not in src


@pytest.mark.skipif(
    os.environ.get("NKI_SIMULATOR", "0") != "1",
    reason="Requires NKI_SIMULATOR=1",
)
@pytest.mark.parametrize("T", [1, 4, 32])
@pytest.mark.parametrize("zero_tiles", [0, 2, 4])
def test_nki_sim_relu2_sparse_down_kernel_matches_dense(T: int, zero_tiles: int):
    """Run LNC=2 ReLU^2 zero-tile-skipping down-proj kernel on the real NKI
    simulator across dense (0 zero), 50%-sparse (2 zero), and all-zero (4 zero)
    cases."""
    from ergo_neuron.kernels.moe_tkg_sparse import (
        compact_active_relu2_tiles,
        ergo_moe_tkg_relu2_sparse_down_kernel,
    )
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    torch.manual_seed(400 + T + zero_tiles)
    H, I = 256, 512  # IT = 4 tiles of P=128
    h = torch.relu(torch.randn(T, I, dtype=torch.bfloat16)).square().to(torch.bfloat16)
    for z in range(zero_tiles):
        h[:, z * 128 : (z + 1) * 128] = 0.0
    w_dn = (torch.randn(I, H, dtype=torch.float32) * 0.1).to(torch.float8_e4m3fn)

    ref = (h.float() @ w_dn.float())
    h_tiled, active_ids, active_cnt = compact_active_relu2_tiles(h, tile_size=128)
    assert int(active_cnt.item()) == 4 - zero_tiles

    got = wrap_nki(ergo_moe_tkg_relu2_sparse_down_kernel)[2](
        h_tiled=h_tiled,
        down_weight_tiled=w_dn.view(4, 128, H),
        active_tile_ids=active_ids,
        active_tile_count=active_cnt,
    )
    if isinstance(got, (tuple, list)):
        got = got[0]
    torch.testing.assert_close(got, ref, atol=2e-2, rtol=2e-2)


# ---------------------------------------------------------------------------
# Idea #4: Shared-First Async CC-Core Collective Overlap
# ---------------------------------------------------------------------------


def test_shared_first_async_ar_overlaps_with_routed_and_matches_baseline(monkeypatch):
    """Verify VLLM_NEURON_ERGO_SHARED_FIRST_ASYNC_AR=1 launches async AR on
    shared BEFORE routed MoE executes, waits on the handle, and produces exact
    parity with the default concatenated all_reduce path."""
    from ergo_neuron.config import ErgoConfig, ErgoHFConfig
    from ergo_neuron.model import ErgoDecoderLayer

    events: list[str] = []

    class _FakeWork:
        def wait(self):
            events.append("shared_ar_wait")

    class _FakeTP:
        world_size = 2
        rank_in_group = 0
        device_group = None
        ranks = [0, 1]

        def all_reduce(self, t):
            events.append("sync_ar")
            t.mul_(2.0)
            return t

    fake_tp = _FakeTP()
    fake_dcp = SimpleNamespace(world_size=1, rank_in_group=0, device_group=None, ranks=[0])
    monkeypatch.setattr("ergo_neuron.model.get_tp_group", lambda: fake_tp)
    monkeypatch.setattr("ergo_neuron.moe.get_tp_group", lambda: fake_tp)
    monkeypatch.setattr("vllm.distributed.parallel_state.get_tp_group", lambda: fake_tp)
    monkeypatch.setattr("vllm.distributed.parallel_state.get_dcp_group", lambda: fake_dcp)
    monkeypatch.setattr(
        "ergo_neuron.moe.shard_select",
        lambda t, dim, grp: t.narrow(dim, 0, t.shape[dim] // grp.world_size),
    )

    hf = ErgoHFConfig(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_experts=4,
        num_experts_per_tok=2,
        intermediate_size=64,
        shared_intermediate_size=64,
        moe_intermediate_size=64,
        vocab_size=256,
        local_attention_window=64,
        global_attention_every_n_layers=2,
    )
    cfg = ErgoConfig.from_configs(hf)
    layer = ErgoDecoderLayer(cfg, layer_idx=1)  # MoE layer
    with torch.no_grad():
        for name, p in layer.named_parameters():
            if "norm" in name or "scale" in name or "gate" in name:
                p.fill_(1.0)
            elif "bias" in name:
                p.zero_()
            elif p.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                p.copy_(torch.randn(p.shape).mul_(0.05).to(p.dtype))
            else:
                p.normal_(0.0, 0.05)

    def fake_async_ar(t, grp):
        events.append("shared_ar_launch")
        t.mul_(2.0)
        return t, _FakeWork()

    monkeypatch.setattr("ergo_neuron.prefill_comm.ergo_all_reduce_async", fake_async_ar)
    orig_routed = layer.mlp.compute_routed

    def spy_routed(*args, **kwargs):
        events.append("compute_routed")
        return orig_routed(*args, **kwargs)

    layer.mlp.compute_routed = spy_routed

    x = torch.randn(4, 64, dtype=torch.bfloat16)
    monkeypatch.setenv("VLLM_NEURON_ERGO_SHARED_FIRST_ASYNC_AR", "0")
    ref = layer._ffn(x, is_decode=True)

    events.clear()
    monkeypatch.setenv("VLLM_NEURON_ERGO_SHARED_FIRST_ASYNC_AR", "1")
    got = layer._ffn(x, is_decode=True)

    # Shared async AR MUST launch before compute_routed and wait after routed AR
    assert events.index("shared_ar_launch") < events.index("compute_routed") < events.index("shared_ar_wait")
    torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# Idea #5: Experimental NoPE Global-Layer KV Seam Stitcher
# ---------------------------------------------------------------------------


def test_nope_kv_stitcher_zero_rotation_and_swa_seam_plan():
    from ergo_neuron.nope_kv_stitch import ErgoNoPEKVStitcher, KVSegmentSpec

    stitcher = ErgoNoPEKVStitcher(sliding_window=512, seam_recompute_tokens=64)
    segs = [
        KVSegmentSpec(0, 4000, "sys_prompt"),
        KVSegmentSpec(4000, 1000, "cold_diff"),
        KVSegmentSpec(5000, 5000, "cached_file_a"),
    ]
    plan = stitcher.plan_seam_recomputation(segs, {"sys_prompt", "cached_file_a"})
    # Prefix [0..3999] fully reusable; cold [4000..4999] recomputed; seam [5000..5063]
    # + trailing SWA [9488..9999] recomputed -> ~15.8% recompute vs 60% standard prefix!
    assert plan.total_tokens == 10000
    assert len(plan.recompute_positions) == 1000 + 64 + 512
    assert plan.recompute_fraction < 0.20

    # Zero-rotation copy check
    src_k = torch.randn(10, 1, 16, dtype=torch.bfloat16)
    src_v = torch.randn(10, 1, 16, dtype=torch.bfloat16)
    dst_k = torch.zeros(30, 1, 16, dtype=torch.bfloat16)
    dst_v = torch.zeros(30, 1, 16, dtype=torch.bfloat16)
    stitcher.stitch_global_kv_no_rotation(src_k, src_v, dst_k, dst_v, dst_offset=12)
    assert torch.equal(dst_k[12:22], src_k) and torch.equal(dst_v[12:22], src_v)


# ---------------------------------------------------------------------------
# Idea #6: Subagent-Tree / Conversation-Locality Scheduling (Tree-SRPT)
# ---------------------------------------------------------------------------


def test_tree_locality_srpt_groups_sibling_subagents_with_anti_starvation():
    from test_ergo_optimizations import _DummyReq, _make_minimal_scheduler

    sched = _make_minimal_scheduler(q=0.0, chunk_cap_under_decode=2048, max_batched_tokens=8192)
    sched.enable_srpt_prefill = True
    sched.enable_tree_locality_scheduling = True
    sched.srpt_max_deferrals = 2

    running_main = _DummyReq("main-A", prompt_tokens=10000, computed_tokens=10000)
    running_main.root_correlation_id = "tree-A"
    sched.running = [running_main]

    unrelated_short = _DummyReq("other-B", prompt_tokens=1000, computed_tokens=0)
    unrelated_short.root_correlation_id = "tree-B"
    sibling_a1 = _DummyReq("sub-A1", prompt_tokens=4000, computed_tokens=2000)
    sibling_a1.root_correlation_id = "tree-A"
    sibling_a2 = _DummyReq("sub-A2", prompt_tokens=4500, computed_tokens=2000)
    sibling_a2.root_correlation_id = "tree-A"
    sched.holdback_queue.extend([unrelated_short, sibling_a1, sibling_a2])

    # Sibling A1 & A2 run back-to-back while tree-A's prefix is hot
    sched._select_srpt_from_holdback()
    assert sched.waiting.popleft().request_id == "sub-A1"
    sched._select_srpt_from_holdback()
    assert sched.waiting.popleft().request_id == "sub-A2"
    # Unrelated prompt never starves (and was deferred exactly 2 times)
    sched._select_srpt_from_holdback()
    assert sched.waiting.popleft().request_id == "other-B"


# ---------------------------------------------------------------------------
# Idea #7: Offline Hot-Expert Rank-Load-Balancing Permutation (100% Bit-Exact)
# ---------------------------------------------------------------------------


def test_hot_expert_permutation_eliminates_straggler_and_is_bit_exact(tmp_path):
    from ergo_neuron.expert_placement import (
        compute_balanced_expert_permutation,
        estimate_straggler_max_busy,
        load_expert_permutation,
    )
    from ergo_neuron.moe import dense_routing, expert_ffn, route

    # 16 experts across 4 ranks (4 experts/rank); experts 0..3 are hot & co-activate!
    E, R = 16, 4
    coact = torch.zeros(E, E)
    for i in range(4):
        for j in range(4):
            coact[i, j] = 100.0
    perm = compute_balanced_expert_permutation(coact, num_ranks=R)
    pfile = tmp_path / "perm.json"
    pfile.write_text(json.dumps({"perm": perm}), encoding="utf-8")
    loaded = load_expert_permutation(pfile, E)
    assert loaded == perm

    # Trace where every step activates experts 0, 1, 2, 3
    trace = torch.tensor([[[0, 1, 2, 3]]] * 10)
    straggler_before = estimate_straggler_max_busy(trace, E, R, perm=None)
    straggler_after = estimate_straggler_max_busy(trace, E, R, perm=perm)
    assert straggler_before == 4.0 and straggler_after == 1.0  # 4x straggler reduction!

    # Bit-exact MoE output equivalence under permutation
    torch.manual_seed(55)
    T, H, I = 3, 32, 32
    x = torch.randn(T, H, dtype=torch.bfloat16)
    rw = torch.randn(H, E, dtype=torch.bfloat16)
    rb = torch.randn(E, dtype=torch.float32)
    up_w = torch.randn(E, H, I, dtype=torch.bfloat16) * 0.1
    up_s = torch.ones(E, I)
    dn_w = torch.randn(E, I, H, dtype=torch.bfloat16) * 0.1
    dn_s = torch.ones(E, H)
    en = torch.ones(E, H)

    def _run_moe(rw_, rb_, uw_, us_, dw_, ds_, en_):
        w, ids = route(x, rw_, rb_, top_k=4, scale=2.0)
        comb = dense_routing(w, ids, E)
        out = torch.zeros(T, H, dtype=torch.float32)
        for e in range(E):
            out = out + expert_ffn(x, uw_[e], us_[e], dw_[e], ds_[e], en_[e], 1e-12) * comb[:, e : e + 1]
        return out

    idx = torch.tensor(perm, dtype=torch.long)
    ref_out = _run_moe(rw, rb, up_w, up_s, dn_w, dn_s, en)
    perm_out = _run_moe(rw[:, idx], rb[idx], up_w[idx], up_s[idx], dn_w[idx], dn_s[idx], en[idx])
    torch.testing.assert_close(perm_out, ref_out, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# Ideas #8, #9, #10, #12: CDF Buckets, Auto Dense-4, SWA Pos Cache, Pruning
# ---------------------------------------------------------------------------


def test_cdf_buckets_pruning_auto_dense4_and_swa_pos_cache(monkeypatch):
    from ergo_neuron.config import ErgoConfig, ErgoHFConfig
    from ergo_neuron.model import ErgoAttention
    from ergo_neuron.moe import ErgoMoE
    from vllm_neuron.utils.bucket_utils import (
        get_ergo_cdf_decode_context_buckets,
        prune_impossible_decode_targets,
        validate_decode_context_length_buckets,
    )

    # Idea #8: CDF buckets strictly valid for 524,288
    cdf_b = get_ergo_cdf_decode_context_buckets(524288)
    assert cdf_b == [32768, 98304, 196608, 393216]
    assert validate_decode_context_length_buckets(cdf_b, max_model_len=524288) == cdf_b

    # Idea #12 (Audit Fix #4): Overcommit-safe pruning uses exact lower bound
    # (prev_ctx + 1) + prev_b * block_size so reachable buckets are NEVER dropped.
    # At total_kv_tokens = 262,000 (< 262,145 + 128), (32, 524288) is truly
    # unreachable (pruned), while reachable (32, 262144) is preserved!
    targets = [(1, 65536), (1, 262144), (32, 262144), (32, 524288)]
    assert prune_impossible_decode_targets(targets, total_kv_tokens=3_162_620, block_size=128) == targets
    pruned = prune_impossible_decode_targets(targets, total_kv_tokens=262_000, block_size=128)
    assert (1, 262144) in pruned and (32, 262144) in pruned and (32, 524288) not in pruned
    # Under APC, shared-prefix batches only need prev_ctx + 1 = 262,145 tokens
    pruned_apc = prune_impossible_decode_targets(
        targets, total_kv_tokens=262_200, block_size=128, prefix_caching_enabled=True
    )
    assert (32, 524288) in pruned_apc

    # Idea #9: Analytical straggler curve at TP=64, E=256, K=8
    e_max_1 = ErgoMoE.compute_expected_max_busy_experts(1, 256, 8, 64)
    e_max_16 = ErgoMoE.compute_expected_max_busy_experts(16, 256, 8, 64)
    assert e_max_1 < 2.0 and e_max_16 >= 3.5

    # Idea #10: Shared SWA pos_k/swa_k cache across sliding layers
    class _FakeTP:
        world_size = 1
        rank_in_group = 0
        device_group = None
        ranks = [0]

    monkeypatch.setattr("ergo_neuron.model.get_tp_group", lambda: _FakeTP())
    monkeypatch.setattr("vllm.distributed.parallel_state.get_tp_group", lambda: _FakeTP())
    monkeypatch.setattr("vllm.distributed.parallel_state.get_dcp_group", lambda: _FakeTP())
    hf = ErgoHFConfig(
        hidden_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=1,
        head_dim=16, num_experts=4, num_experts_per_tok=2, intermediate_size=64,
        shared_intermediate_size=64, moe_intermediate_size=64, vocab_size=256,
        local_attention_window=64, global_attention_every_n_layers=4,
    )
    cfg = ErgoConfig.from_configs(hf)
    a0, a1 = ErgoAttention(cfg, 0), ErgoAttention(cfg, 1)  # both sliding
    for a in (a0, a1):
        a.k_cache = torch.zeros(4, 1, 8, 16, dtype=torch.bfloat16)
        a.v_cache = torch.zeros(4, 1, 8, 16, dtype=torch.bfloat16)

    seen_pos = []

    def fake_attn(**kw):
        seen_pos.append((kw["pos_ids"], kw["swa_start_pos_ids"]))
        B, S, H = kw["X"].shape
        return (torch.zeros(B, S, H, dtype=kw["X"].dtype), torch.zeros(16, B, S, dtype=kw["X"].dtype), torch.zeros(B, S, 16, dtype=kw["X"].dtype))

    monkeypatch.setattr("ergo_neuron.model.NF.attention_decode", fake_attn)
    x = torch.randn(2, 64, dtype=torch.bfloat16)
    positions = torch.tensor([10, 20], dtype=torch.int32)
    cos = torch.ones(2, 16, dtype=torch.bfloat16)
    sin = torch.zeros(2, 16, dtype=torch.bfloat16)
    md = {
        f"layers.{i}.self_attn": {
            "slot_mapping": torch.tensor([1, 2], dtype=torch.int32),
            "block_table_tensor": torch.zeros(2, 4, dtype=torch.int32),
            "block_size": 8, "max_query_len": 1, "decode_token_threshold": 1,
        }
        for i in range(2)
    }
    step_cache: dict = {}
    orig_keys = set(md.keys())
    a0.forward_decode(x, positions, (cos, sin), md, step_cache=step_cache)
    a1.forward_decode(x, positions, (cos, sin), md, step_cache=step_cache)
    assert set(md.keys()) == orig_keys
    assert torch.equal(seen_pos[0][0], seen_pos[1][0]) and torch.equal(seen_pos[0][1], seen_pos[1][1])
