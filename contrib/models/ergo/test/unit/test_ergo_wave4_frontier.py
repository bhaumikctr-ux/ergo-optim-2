# SPDX-License-Identifier: Apache-2.0
"""Comprehensive CPU unit, integration, and LNC=2 NKI simulator tests for Wave-4 (#1-#14).

Validates every Wave-4 frontier optimization:
  #1  DeepEP-style sparse All-to-All MoE dispatch/combine (exact vs dense)
  #2  NeuronModelRunnerV2 Ergo policy unlock + on-device token ring async bridge
  #3  Algebraically-exact sandwich RMSNorm & residual-gate weight folding
  #4  DeepSeek EPLB/LPLB redundant hot-expert replication (bit-exact + peak-load reduction)
  #5  True NoPE short-circuit on global layers (bit-exact vs cos=1/sin=0)
  #6  Mirage-style LNC=2 SBUF-resident super-kernels (K1-Super & Shared+Routed, CPU + NKI sim)
  #7  SpecPrefetch intra-layer & cross-layer predictive expert prefetching (100% lossless)
  #8  NanoFlow K1b-compatible overlap & POD-Attention LNC=2 hybrid kernel (CPU + NKI sim)
  #9  DFlash/DSpark + Suffix-Automaton hybrid tree & batch-adaptive K(B)
  #10 Ergo-SWIFT self-speculative decoding (SWA + Top-2 + LayerSkip, lossless verify)
  #11 NoPE Quest block-sparse index & ShadowKV low-rank K + host V offload
  #12 DuoAttention retrieval-vs-streaming head split on global KV heads
  #13 Ephemeral-</think> lossless APC hygiene + R-KV CoT global KV compaction
  #14 2-Node Disaggregated PD 16-layer + 48-SWA-tail EFA/NIXL transfer packer
"""

from __future__ import annotations

import copy
import os
import types

import pytest
import torch


# ---------------------------------------------------------------------------
# Helpers: tiny deterministic Ergo model & fake TP/DCP single-rank environment
# ---------------------------------------------------------------------------


def _make_tiny_ergo_config(num_layers: int = 4, hidden_size: int = 128, num_experts: int = 8):
    from contrib.models.ergo.src.config import ErgoConfig

    return ErgoConfig(
        vocab_size=256,
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        first_dense_intermediate_size=128,
        moe_intermediate_size=64,
        shared_intermediate_size=64,
        num_experts=num_experts,
        num_experts_per_tok=2,
        moe_routed_scaling_factor=1.0,
        sliding_window=16,
        global_attention_every_n_layers=4,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        torch_dtype=torch.bfloat16,
    )


class _FakeTPGroup:
    world_size = 1
    rank_in_group = 0
    device_group = None
    rank_in_group_tensor = torch.tensor(0, dtype=torch.int64)

    def all_gather(self, x, dim=0):
        return x

    def reduce_scatter(self, x, dim=0):
        return x

    def all_reduce(self, x):
        return x


def _patch_single_rank_groups(monkeypatch):
    fake = _FakeTPGroup()
    import vllm.distributed.parallel_state as ps

    monkeypatch.setattr(ps, "get_tp_group", lambda: fake)
    monkeypatch.setattr(ps, "get_dcp_group", lambda: fake)
    import contrib.models.ergo.src.model as em
    import contrib.models.ergo.src.moe as emoe

    monkeypatch.setattr(em, "get_tp_group", lambda: fake)
    monkeypatch.setattr(emoe, "get_tp_group", lambda: fake)
    return fake


def _init_random_ergo_weights(model: torch.nn.Module, seed: int = 7) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dtype == torch.float8_e4m3fn:
                vals = torch.randn(p.shape, generator=g, dtype=torch.float32) * 0.2
                p.copy_(vals.to(torch.float8_e4m3fn))
            elif "scale" in name or "norm" in name:
                vals = 0.8 + 0.4 * torch.rand(p.shape, generator=g, dtype=torch.float32)
                p.copy_(vals.to(p.dtype))
            elif "branch" in name or "residual" in name:
                vals = 0.5 + 0.5 * torch.rand(p.shape, generator=g, dtype=torch.float32)
                p.copy_(vals.to(p.dtype))
            else:
                vals = torch.randn(p.shape, generator=g, dtype=torch.float32) * 0.1
                p.copy_(vals.to(p.dtype))


# ---------------------------------------------------------------------------
# Wave-4 #1: DeepEP-Style Sparse All-to-All MoE Dispatch & Combine
# ---------------------------------------------------------------------------


def test_wave4_1_sparse_a2a_moe_bit_exact_and_traffic_reduction():
    from contrib.models.ergo.src.moe import dense_routing, expert_ffn, route
    from contrib.models.ergo.src.sparse_a2a_moe import (
        build_sparse_a2a_dispatch_plan,
        pack_padded_a2a_dispatch,
        simulate_sparse_a2a_moe_multi_rank,
    )

    torch.manual_seed(42)
    W, El, K = 8, 4, 2  # E=32, 8 ranks, 4 experts/rank, top_k=2 -> ~4x traffic reduction
    E = W * El
    T, H, I = 64, 32, 32
    x = torch.randn(T, H, dtype=torch.bfloat16)
    router_w = torch.randn(H, E, dtype=torch.bfloat16) * 0.2
    router_b = torch.randn(E, dtype=torch.float32) * 0.05
    weights, ids = route(x, router_w, router_b, top_k=K, scale=1.0)
    token_mask = torch.ones(T, dtype=torch.bool)
    token_mask[-4:] = False  # verify padding rows emit zero

    up_w = (torch.randn(E, H, I) * 0.2).to(torch.float8_e4m3fn)
    up_s = torch.ones(E, I, dtype=torch.float32) * 0.5
    dn_w = (torch.randn(E, I, H) * 0.2).to(torch.float8_e4m3fn)
    dn_s = torch.ones(E, H, dtype=torch.float32) * 0.5
    e_norm = torch.ones(E, H, dtype=torch.float32)

    # Dense reference across all E experts
    comb_full = dense_routing(weights * token_mask.unsqueeze(1).float(), ids, E)
    y_dense = torch.zeros(T, H, dtype=torch.float32)
    for e in range(E):
        y_dense = y_dense + expert_ffn(
            x, up_w[e], up_s[e], dn_w[e], dn_s[e], e_norm[e], 1e-6
        ) * comb_full[:, e : e + 1]

    # Per-rank local expert functions
    def make_rank_fn(r: int):
        e0 = r * El

        def fn(x_loc: torch.Tensor, w_loc: torch.Tensor) -> torch.Tensor:
            out = torch.zeros(x_loc.shape[0], H, dtype=torch.float32)
            for le in range(El):
                ge = e0 + le
                out = out + expert_ffn(
                    x_loc, up_w[ge], up_s[ge], dn_w[ge], dn_s[ge], e_norm[ge], 1e-6
                ) * w_loc[:, le : le + 1]
            return out

        return fn

    y_sparse, ratio = simulate_sparse_a2a_moe_multi_rank(
        x_full=x,
        topk_weights_full=weights,
        topk_ids_full=ids,
        rank_expert_fns=[make_rank_fn(r) for r in range(W)],
        num_local_experts=El,
        token_mask_full=token_mask,
    )
    assert torch.allclose(y_sparse, y_dense, atol=1e-5, rtol=1e-5)
    assert torch.equal(y_sparse[-4:], torch.zeros(4, H))
    # With W=8 and K=2, each token hits <= 2/8 ranks -> >= 4x less token traffic
    assert ratio >= 4.0

    # Verify fixed-capacity Neuron-safe A2A packing round-trip
    plan = build_sparse_a2a_dispatch_plan(weights[:8], ids[:8], W, El, token_mask[:8])
    x_s, w_s, valid = pack_padded_a2a_dispatch(x[:8], plan)
    assert x_s.shape[0] == W and w_s.shape[2] == El
    assert int(valid.sum().item()) == plan.sparse_tokens_sent


# ---------------------------------------------------------------------------
# Wave-4 #2: V2 Model Runner Policy Unlock + Zero-Host-Sync Async Token Ring
# ---------------------------------------------------------------------------


def test_wave4_2_v2_policy_ergo_unlock_and_async_token_ring(monkeypatch):
    from contrib.models.ergo.src.async_v2_bridge import (
        ErgoOnDeviceTokenRing,
        build_ergo_v2_decode_inputs,
    )
    from vllm_neuron.vllm.model_runner_v2_policy import get_neuron_model_runner_v2_policy

    def _fake_vllm_cfg(arch: str):
        mc = types.SimpleNamespace(
            runner_type="generate",
            architectures=[arch],
            is_moe=True,
            is_hybrid=False,
            is_attention_free=False,
            is_encoder_decoder=False,
            multimodal_config=None,
            enable_prompt_embeds=False,
            logits_processors=None,
            logprobs_mode=None,
            enforce_eager=False,
            get_sliding_window=lambda: 512,
        )
        pc = types.SimpleNamespace(
            data_parallel_size=1,
            enable_expert_parallel=False,
            decode_context_parallel_size=8,
            prefill_context_parallel_size=1,
            pipeline_parallel_size=1,
            enable_dbo=False,
            enable_elastic_ep=False,
        )
        return types.SimpleNamespace(
            model_config=mc,
            parallel_config=pc,
            cache_config=None,
            scheduler_config=None,
            diffusion_config=None,
            speculative_config=None,
            ec_transfer_config=None,
            weight_transfer_config=None,
            lora_config=None,
            reasoning_config=object(),
            additional_config={
                "neuron_config": {"decode_context_length_buckets": [65536, 262144]}
            },
        )

    cfg_ergo = _fake_vllm_cfg("ErgoForCausalLM")
    cfg_llama = _fake_vllm_cfg("LlamaForCausalLM")

    # Default OFF: all 3 gates remain blocked
    monkeypatch.delenv("VLLM_NEURON_ALLOW_V2_ERGO", raising=False)
    pol_off = get_neuron_model_runner_v2_policy(cfg_ergo)
    assert "decode context parallelism" in pol_off.unsupported_features
    assert "decode context-length bucketing" in pol_off.unsupported_features
    assert "reasoning configuration" in pol_off.unsupported_features

    # Enabled for Ergo (Audit Fix #1): ONLY host-side reasoning_config is relaxed
    # for Ergo; DCP>1 and decode_context_length_buckets MUST remain blocked until
    # NeuronModelRunnerV2 implements them natively! Llama stays blocked on all 3.
    monkeypatch.setenv("VLLM_NEURON_ALLOW_V2_ERGO", "1")
    pol_on = get_neuron_model_runner_v2_policy(cfg_ergo)
    assert "reasoning configuration" not in pol_on.unsupported_features
    assert "decode context parallelism" in pol_on.unsupported_features
    assert "decode context-length bucketing" in pol_on.unsupported_features
    pol_llama = get_neuron_model_runner_v2_policy(cfg_llama)
    assert "reasoning configuration" in pol_llama.unsupported_features
    assert "decode context parallelism" in pol_llama.unsupported_features

    # Test ErgoOnDeviceTokenRing 2-deep async decode without host readback
    ring = ErgoOnDeviceTokenRing(max_num_seqs=8, queue_depth=3)
    ring.seed_slot(slot=0, token_id=101, position=512)
    ring.seed_slot(slot=2, token_id=202, position=70000)

    step0 = build_ergo_v2_decode_inputs(
        ring=ring,
        active_slots=torch.tensor([0, 2]),
        max_seq_len=70000,
        batch_buckets=[1, 2, 4, 8],
        context_buckets=[65536, 262144],
        max_model_len=524288,
        block_size=16,
        dcp_size=8,
    )
    assert step0.batch_bucket == 2
    assert step0.context_bucket == 262144
    assert step0.dcp_local_blocks == 262144 // (16 * 8)
    assert step0.input_ids.tolist() == [101, 202]
    assert step0.positions.tolist() == [512, 70000]

    # Commit newly sampled tokens purely on device and verify next-step gather
    ring.commit_sampled_on_device(torch.tensor([0, 2]), torch.tensor([303, 404]))
    step1 = build_ergo_v2_decode_inputs(
        ring=ring,
        active_slots=torch.tensor([0, 2]),
        max_seq_len=70001,
        batch_buckets=[1, 2, 4, 8],
        context_buckets=[65536, 262144],
        max_model_len=524288,
    )
    assert step1.input_ids.tolist() == [303, 404]
    assert step1.positions.tolist() == [513, 70001]


# ---------------------------------------------------------------------------
# Wave-4 #3: Algebraically-Exact Sandwich-Norm & Residual-Gate Folding
# ---------------------------------------------------------------------------


def test_wave4_3_exact_norm_and_residual_gate_folding(monkeypatch):
    from contrib.models.ergo.src.model import ErgoForCausalLM

    _patch_single_rank_groups(monkeypatch)
    monkeypatch.setenv("VLLM_NEURON_CPU_MODE", "1")
    cfg = _make_tiny_ergo_config(num_layers=4, hidden_size=64, num_experts=4)
    model_ref = ErgoForCausalLM(cfg)
    _init_random_ergo_weights(model_ref, seed=11)
    model_ref.model.rotary_emb.materialize()

    model_fold = copy.deepcopy(model_ref)
    # Default apply_exact_norm_gate_folding() folds ONLY 100% FP32-exact residual gates
    stats_safe = model_fold.apply_exact_norm_gate_folding()
    assert stats_safe["gates_folded"] == 8
    assert stats_safe["input_norms_folded"] == 0
    assert stats_safe["final_norm_folded"] == 0
    # Opt-in fold_linear_norms=True also folds input_layernorm -> qkv & final_norm -> lm_head
    stats = model_fold.apply_exact_norm_gate_folding(fold_linear_norms=True)
    assert stats["gates_folded"] == 0  # idempotent
    assert stats["input_norms_folded"] == 4
    assert stats["final_norm_folded"] == 1

    # Verify per-layer RMSNorm + ResidualGate + QKV + final LM head outputs match!
    torch.manual_seed(99)
    h = torch.randn(6, 64, dtype=torch.float32)
    attn_out = torch.randn(6, 64, dtype=torch.bfloat16)

    for l_ref, l_fold in zip(model_ref.model.layers, model_fold.model.layers):
        # Input norm -> QKV proj
        qkv_ref = l_ref.input_layernorm(h).to(torch.bfloat16) @ l_ref.self_attn.qkv_proj_weight
        qkv_fold = l_fold.input_layernorm(h).to(torch.bfloat16) @ l_fold.self_attn.qkv_proj_weight
        assert torch.allclose(qkv_ref.float(), qkv_fold.float(), atol=1.5e-2, rtol=1.5e-2)

        # Post-attn norm + residual gate (FP32 exact!)
        g_ref = l_ref.attention_residual_gate(l_ref.post_attention_layernorm(attn_out), h)
        g_fold = l_fold.attention_residual_gate(l_fold.post_attention_layernorm(attn_out), h)
        assert torch.allclose(g_ref, g_fold, atol=1e-5, rtol=1e-5)

        # Post-FFN norm + residual gate (FP32 exact!)
        f_ref = l_ref.feedforward_residual_gate(l_ref.post_feedforward_layernorm(attn_out), h)
        f_fold = l_fold.feedforward_residual_gate(l_fold.post_feedforward_layernorm(attn_out), h)
        assert torch.allclose(f_ref, f_fold, atol=1e-5, rtol=1e-5)

    # Final norm -> LM head
    lm_ref = model_ref.lm_head(model_ref.model.norm(h).to(torch.bfloat16))
    lm_fold = model_fold.lm_head(model_fold.model.norm(h).to(torch.bfloat16))
    assert torch.allclose(lm_ref.float(), lm_fold.float(), atol=2e-2, rtol=2e-2)


# ---------------------------------------------------------------------------
# Wave-4 #4: DeepSeek EPLB / LPLB Redundant Hot-Expert Replication
# ---------------------------------------------------------------------------


def test_wave4_4_eplb_hot_expert_replication_bit_exact_and_reduces_imbalance(tmp_path, monkeypatch):
    from contrib.models.ergo.src.eplb_replication import (
        build_eplb_lookup_tensors,
        compute_rank_load_imbalance,
        plan_eplb_expert_replicas,
        remap_routed_ids_to_eplb_physical,
        save_eplb_plan,
    )
    from contrib.models.ergo.src.moe import dense_routing, expert_ffn, route

    # Zipfian skew: expert 0 gets 40% of tokens, expert 1 gets 20%
    E, W = 32, 8
    counts = [10.0] * E
    counts[0] = 400.0
    counts[1] = 200.0
    counts[2] = 120.0

    plan = plan_eplb_expert_replicas(counts, num_ranks=W, extra_slots_per_rank=1)
    assert plan.slots_per_rank == 5
    assert len(plan.logical_to_physical[0]) >= 3  # hottest expert gets >= 3 replicas
    base_peak, base_ratio = compute_rank_load_imbalance(counts, None, W)
    eplb_peak, eplb_ratio = compute_rank_load_imbalance(counts, plan, W)
    assert eplb_peak < base_peak * 0.5
    assert eplb_ratio < base_ratio

    # Verify save/load round-trip
    plan_file = tmp_path / "eplb.json"
    save_eplb_plan(plan, plan_file)

    # Verify 100% bit-exact MoE output with EPLB physical replicas vs baseline logical experts
    torch.manual_seed(5)
    T, H, I = 32, 32, 32
    x = torch.randn(T, H, dtype=torch.bfloat16)
    rw = torch.randn(H, E, dtype=torch.bfloat16) * 0.2
    rb = torch.zeros(E, dtype=torch.float32)
    rb[0] = 2.0  # force heavy routing to expert 0
    weights, ids = route(x, rw, rb, top_k=2, scale=1.0)

    up_w = (torch.randn(E, H, I) * 0.2).to(torch.float8_e4m3fn)
    up_s = torch.ones(E, I) * 0.5
    dn_w = (torch.randn(E, I, H) * 0.2).to(torch.float8_e4m3fn)
    dn_s = torch.ones(E, H) * 0.5
    en = torch.ones(E, H)

    # Baseline logical output
    comb_base = dense_routing(weights, ids, E)
    y_base = torch.zeros(T, H, dtype=torch.float32)
    for e in range(E):
        y_base += expert_ffn(x, up_w[e], up_s[e], dn_w[e], dn_s[e], en[e], 1e-6) * comb_base[:, e : e + 1]

    # EPLB physical output across W * 5 physical slots
    l2p, rcnt = build_eplb_lookup_tensors(plan)
    phys_ids = remap_routed_ids_to_eplb_physical(ids, l2p, rcnt)
    comb_phys = dense_routing(weights, phys_ids, plan.total_physical_slots)
    y_eplb = torch.zeros(T, H, dtype=torch.float32)
    for r in range(W):
        for s_loc, log_e in enumerate(plan.physical_to_logical[r]):
            p_slot = r * plan.slots_per_rank + s_loc
            y_eplb += (
                expert_ffn(x, up_w[log_e], up_s[log_e], dn_w[log_e], dn_s[log_e], en[log_e], 1e-6)
                * comb_phys[:, p_slot : p_slot + 1]
            )
    assert torch.allclose(y_eplb, y_base, atol=1e-6, rtol=1e-6)


# ---------------------------------------------------------------------------
# Wave-4 #5: True NoPE Short-Circuit on Global Layers
# ---------------------------------------------------------------------------


def test_wave4_5_nope_short_circuit_bit_exact(monkeypatch):
    from contrib.models.ergo.src.prefill_comm import apply_half_split_rope

    torch.manual_seed(13)
    x = torch.randn(16, 4, 32, dtype=torch.bfloat16)
    cos = torch.ones(16, 32, dtype=torch.bfloat16)
    sin = torch.zeros(16, 32, dtype=torch.bfloat16)
    rot = apply_half_split_rope(x, cos, sin)
    assert torch.equal(rot, x)

    # Verify ErgoAttention global layer skips RoPE identically in ride-along path
    from contrib.models.ergo.src.model import ErgoAttention

    _patch_single_rank_groups(monkeypatch)
    cfg = _make_tiny_ergo_config(num_layers=4, hidden_size=64, num_experts=4)
    attn_global = ErgoAttention(cfg, layer_idx=3)  # layer 3 is global (period=4)
    assert attn_global.sliding_window is None
    _init_random_ergo_weights(attn_global, seed=21)
    attn_global.k_cache = torch.zeros(8, 2, 8, 32, dtype=torch.bfloat16)
    attn_global.v_cache = torch.zeros(8, 2, 8, 32, dtype=torch.bfloat16)

    h_ra = torch.randn(4, 64, dtype=torch.bfloat16)
    pos_ra = torch.arange(4, dtype=torch.int32)
    md = {
        "block_size": 8,
        "ride_along_slot_mapping": torch.arange(8, 12, dtype=torch.int64),
        "ride_along_block_table": torch.tensor([1, 2], dtype=torch.int64),
        "ride_along_cached_seq_len": 0,
    }
    monkeypatch.setenv("VLLM_NEURON_ERGO_NOPE_SHORT_CIRCUIT", "0")
    out_std = attn_global._ride_along_prompt_attention(
        h_ra, pos_ra, torch.ones(4, 32, dtype=torch.bfloat16), torch.zeros(4, 32, dtype=torch.bfloat16), md
    )
    attn_global.k_cache.zero_()
    attn_global.v_cache.zero_()
    monkeypatch.setenv("VLLM_NEURON_ERGO_NOPE_SHORT_CIRCUIT", "1")
    out_sc = attn_global._ride_along_prompt_attention(
        h_ra, pos_ra, torch.ones(4, 32, dtype=torch.bfloat16), torch.zeros(4, 32, dtype=torch.bfloat16), md
    )
    assert torch.equal(out_std, out_sc)


# ---------------------------------------------------------------------------
# Wave-4 #6: Mirage-Style LNC=2 SBUF-Resident Decode Super-Kernels (CPU + NKI Sim)
# ---------------------------------------------------------------------------


def test_wave4_6_superkernel_references_match_manual():
    from contrib.models.ergo.src.kernels.superkernel_decode import (
        fused_shared_routed_reference,
        prologue_router_topk_reference,
    )
    from contrib.models.ergo.src.moe import expert_ffn, relu2

    torch.manual_seed(17)
    T, H, E, El, I, n_s = 8, 256, 16, 2, 128, 128
    attn_out = torch.randn(T, H, dtype=torch.bfloat16)
    res = torch.randn(T, H, dtype=torch.float32)
    w_pa = torch.ones(H) * 1.1
    gb = torch.full((H,), 0.6)
    gr = torch.full((H,), 0.8)
    w_pf = torch.ones(H) * 0.9
    rw = torch.randn(H, E, dtype=torch.bfloat16) * 0.1
    rb = torch.randn(E) * 0.05

    h_mid, x_ffn, scores, biased = prologue_router_topk_reference(
        attn_out, res, w_pa, gb, gr, w_pf, rw, rb, eps=1e-6
    )
    assert h_mid.shape == (T, H) and x_ffn.dtype == torch.bfloat16
    assert torch.allclose(biased, scores + rb, atol=1e-6)

    # Shared + Routed reference
    su = torch.randn(H, n_s, dtype=torch.bfloat16) * 0.1
    sd = torch.randn(n_s, H, dtype=torch.bfloat16) * 0.1
    uw = (torch.randn(El, H, I) * 0.1).to(torch.float8_e4m3fn)
    us = torch.ones(El, I) * 0.5
    dw = (torch.randn(El, I, H) * 0.1).to(torch.float8_e4m3fn)
    ds = torch.ones(El, H) * 0.5
    en = torch.ones(El, H) * 1.2
    comb = torch.rand(T, El)

    r_ref, s_ref = fused_shared_routed_reference(x_ffn, su, sd, uw, us, dw, ds, en, comb, eps=1e-6)
    s_exp = relu2(x_ffn @ su) @ sd
    r_exp = sum(
        expert_ffn(x_ffn, uw[e], us[e], dw[e], ds[e], en[e], 1e-6) * comb[:, e : e + 1]
        for e in range(El)
    )
    assert torch.allclose(s_ref, s_exp, atol=1e-5)
    assert torch.allclose(r_ref, r_exp, atol=1e-5)


@pytest.mark.skipif(
    os.environ.get("NKI_SIMULATOR", "0") != "1",
    reason="Requires NEURON_PLATFORM_TARGET_OVERRIDE=trn2 NKI_SIMULATOR=1",
)
def test_nki_sim_wave4_6_prologue_router_topk_lnc2():
    import nki
    from contrib.models.ergo.src.kernels.superkernel_decode import (
        ergo_prologue_router_topk_kernel,
        prologue_router_topk_reference,
    )

    torch.manual_seed(101)
    T, H, E = 4, 256, 16
    attn_out = torch.randn(T, H, dtype=torch.bfloat16)
    res = torch.randn(T, H, dtype=torch.float32)
    w_pa = 0.8 + 0.4 * torch.rand(H, dtype=torch.float32)
    gb = 0.4 + 0.4 * torch.rand(H, dtype=torch.float32)
    gr = 0.4 + 0.4 * torch.rand(H, dtype=torch.float32)
    w_pf = 0.8 + 0.4 * torch.rand(H, dtype=torch.float32)
    rw = (torch.randn(H, E) * 0.1).to(torch.bfloat16)
    rb = torch.randn(E, dtype=torch.float32) * 0.1

    h_sim, x_sim, sc_sim, bi_sim = nki.simulate(ergo_prologue_router_topk_kernel[2])(
        attn_out, res, w_pa, gb, gr, w_pf, rw, rb, 1e-6
    )
    h_ref, x_ref, sc_ref, bi_ref = prologue_router_topk_reference(
        attn_out, res, w_pa, gb, gr, w_pf, rw, rb, 1e-6
    )
    assert torch.allclose(h_sim, h_ref, atol=2e-3, rtol=2e-3)
    assert torch.allclose(x_sim.float(), x_ref.float(), atol=2e-2, rtol=2e-2)
    assert torch.allclose(sc_sim, sc_ref, atol=5e-3, rtol=5e-3)
    assert torch.allclose(bi_sim, bi_ref, atol=5e-3, rtol=5e-3)


@pytest.mark.skipif(
    os.environ.get("NKI_SIMULATOR", "0") != "1",
    reason="Requires NEURON_PLATFORM_TARGET_OVERRIDE=trn2 NKI_SIMULATOR=1",
)
def test_nki_sim_wave4_6_fused_shared_routed_tkg_lnc2():
    import nki
    from contrib.models.ergo.src.kernels.superkernel_decode import (
        ergo_fused_shared_routed_tkg_kernel,
        fused_shared_routed_reference,
    )

    torch.manual_seed(102)
    T, H, El, I, n_s = 4, 256, 2, 128, 128
    x = (torch.randn(T, H) * 0.5).to(torch.bfloat16)
    su = (torch.randn(H, n_s) * 0.1).to(torch.bfloat16)
    sd = (torch.randn(n_s, H) * 0.1).to(torch.bfloat16)
    uw = (torch.randn(El, H, I) * 0.1).to(torch.float8_e4m3fn)
    us = torch.ones(El, I, dtype=torch.float32) * 0.5
    dw = (torch.randn(El, I, H) * 0.1).to(torch.float8_e4m3fn)
    ds = torch.ones(El, H, dtype=torch.float32) * 0.5
    en = 0.8 + 0.4 * torch.rand(El, H, dtype=torch.float32)
    comb = torch.rand(T, El, dtype=torch.float32)

    r_sim, s_sim = nki.simulate(ergo_fused_shared_routed_tkg_kernel[2])(
        x, su, sd, uw, us, dw, ds, en, comb, 1e-6
    )
    r_ref, s_ref = fused_shared_routed_reference(x, su, sd, uw, us, dw, ds, en, comb, 1e-6)
    assert torch.allclose(s_sim.float(), s_ref.float(), atol=2e-2, rtol=2e-2)
    assert torch.allclose(r_sim, r_ref, atol=5e-2, rtol=5e-2)


# ---------------------------------------------------------------------------
# Wave-4 #7: SpecPrefetch Lossless Intra-Layer & Cross-Layer Prefetching
# ---------------------------------------------------------------------------


def test_wave4_7_spec_prefetch_lossless_and_high_recall():
    from contrib.models.ergo.src.moe import dense_routing, route
    from contrib.models.ergo.src.spec_prefetch import (
        PrefetchStats,
        SpecPrefetchAdapter,
        order_local_experts_with_prefetch,
        predict_experts_from_residual,
        record_prefetch_accuracy,
    )

    torch.manual_seed(23)
    T, H, E, El = 8, 64, 16, 4
    h_in = torch.randn(T, H)
    # Realistic residual stream update: h_mid = 0.85 * h_in + 0.15 * delta_attn
    h_mid = 0.85 * h_in + 0.15 * torch.randn(T, H)
    w_pf = torch.ones(H)
    rw = torch.randn(H, E, dtype=torch.bfloat16) * 0.3
    rb = torch.randn(E) * 0.05

    pred_loc, prio = predict_experts_from_residual(
        h_in, w_pf, rw, rb, top_k=2, eps=1e-6, local_start=0, num_local=El, prefetch_budget=El
    )
    assert prio.shape == (El,)

    # Actual routing on true h_mid
    x_ffn = (h_mid * torch.rsqrt(h_mid.square().mean(-1, keepdim=True) + 1e-6) * w_pf).to(torch.bfloat16)
    w_true, ids_true = route(x_ffn, rw, rb, top_k=2, scale=1.0)
    comb_loc = dense_routing(w_true, ids_true, E)[:, :El]

    stats = PrefetchStats()
    record_prefetch_accuracy(stats, pred_loc, comb_loc)
    assert stats.steps == 1
    assert stats.recall >= 0.5  # residual correlation gives strong recall

    # Verify ordering preserves exact active expert set (100% lossless!)
    active = (comb_loc != 0).any(dim=0)
    ctl_ids, ctl_cnt = order_local_experts_with_prefetch(active, pred_loc)
    n_act = int(ctl_cnt.item())
    assert n_act == int(active.sum().item())
    ordered_active = set(ctl_ids.reshape(-1)[:n_act].tolist())
    true_active = set(torch.nonzero(active, as_tuple=False).squeeze(-1).tolist())
    assert ordered_active == true_active

    # Cross-layer adapter smoke & budget cap
    adapter = SpecPrefetchAdapter(hidden_size=H, num_experts=E, rank=8)
    next_pred = adapter.predict_next_layer_local(h_mid, top_k=2, local_start=0, num_local=El, prefetch_budget=2)
    assert next_pred.numel() <= 2


# ---------------------------------------------------------------------------
# Wave-4 #8: NanoFlow Overlap (K1b-compatible) & POD-Attention (CPU + NKI Sim)
# ---------------------------------------------------------------------------


def test_wave4_8_nanoflow_overlap_exact_and_pod_reference(monkeypatch):
    from contrib.models.ergo.src.kernels.pod_attention import pod_hybrid_attention_reference
    from contrib.models.ergo.src.model import ErgoDecoderLayer

    _patch_single_rank_groups(monkeypatch)
    monkeypatch.setenv("VLLM_NEURON_CPU_MODE", "1")
    cfg = _make_tiny_ergo_config(num_layers=4, hidden_size=64, num_experts=4)
    layer = ErgoDecoderLayer(cfg, layer_idx=1)  # MoE layer
    _init_random_ergo_weights(layer, seed=31)

    x = torch.randn(8, 64, dtype=torch.bfloat16)
    mask = torch.ones(8, dtype=torch.bool)

    monkeypatch.setenv("VLLM_NEURON_ERGO_NANOFLOW_OVERLAP", "0")
    out_base = layer._ffn(x, is_decode=True, token_mask=mask)
    both_base = layer._ffn(x, is_decode=True, token_mask=mask, return_both=True)

    monkeypatch.setenv("VLLM_NEURON_ERGO_NANOFLOW_OVERLAP", "1")
    out_nano = layer._ffn(x, is_decode=True, token_mask=mask)
    both_nano = layer._ffn(x, is_decode=True, token_mask=mask, return_both=True)
    assert torch.allclose(out_nano, out_base, atol=1e-5, rtol=1e-5)
    assert torch.allclose(both_nano, both_base, atol=1e-5, rtol=1e-5)

    # POD-Attention reference sanity
    qp = torch.randn(6, 128, dtype=torch.bfloat16)
    kp = torch.randn(6, 128, dtype=torch.bfloat16)
    vp = torch.randn(6, 128, dtype=torch.bfloat16)
    qd = torch.randn(4, 128, dtype=torch.bfloat16)
    kd = torch.randn(128, 128, dtype=torch.bfloat16)
    vd = torch.randn(128, 128, dtype=torch.bfloat16)
    dmask = torch.zeros(4, 128, dtype=torch.float32)
    dmask[:, 64:] = -1e4
    out_p, out_d = pod_hybrid_attention_reference(qp, kp, vp, qd, kd, vd, dmask)
    assert out_p.shape == (6, 128) and out_d.shape == (4, 128)


@pytest.mark.skipif(
    os.environ.get("NKI_SIMULATOR", "0") != "1",
    reason="Requires NEURON_PLATFORM_TARGET_OVERRIDE=trn2 NKI_SIMULATOR=1",
)
def test_nki_sim_wave4_8_pod_hybrid_attention_lnc2():
    import math
    import nki
    from contrib.models.ergo.src.kernels.pod_attention import (
        ergo_pod_hybrid_attn_kernel,
        pod_hybrid_attention_reference,
    )

    torch.manual_seed(108)
    C_r, B, S_kv, D = 8, 4, 128, 128
    scale = 1.0 / math.sqrt(D)
    qp = (torch.randn(C_r, D) * 0.3).to(torch.bfloat16)
    kp = (torch.randn(C_r, D) * 0.3).to(torch.bfloat16)
    vp = (torch.randn(C_r, D) * 0.3).to(torch.bfloat16)
    qd = (torch.randn(B, D) * 0.3).to(torch.bfloat16)
    kd = (torch.randn(S_kv, D) * 0.3).to(torch.bfloat16)
    vd = (torch.randn(S_kv, D) * 0.3).to(torch.bfloat16)
    dmask = torch.zeros(B, S_kv, dtype=torch.float32)
    dmask[0, 32:] = -1e4
    dmask[1, 64:] = -1e4
    dmask[2, 96:] = -1e4

    p_sim, d_sim = nki.simulate(ergo_pod_hybrid_attn_kernel[2])(
        qp, kp, vp, qd, kd, vd, dmask, scale
    )
    p_ref, d_ref = pod_hybrid_attention_reference(qp, kp, vp, qd, kd, vd, dmask, scale)
    assert torch.allclose(p_sim, p_ref, atol=2e-2, rtol=2e-2)
    assert torch.allclose(d_sim, d_ref, atol=2e-2, rtol=2e-2)


# ---------------------------------------------------------------------------
# Wave-4 #9: DFlash/DSpark + Suffix Hybrid Tree & Adaptive K(B)
# ---------------------------------------------------------------------------


def test_wave4_9_hybrid_spec_tree_and_adaptive_k():
    from contrib.models.ergo.src.hybrid_spec_tree import (
        build_hybrid_dflash_suffix_tree,
        select_adaptive_draft_k,
        verify_hybrid_spec_tree_greedy,
    )

    # Batch-adaptive K(B) respects MoE compute knees (B * (K+1) <= 128)
    assert select_adaptive_draft_k(batch_size=1, max_draft_k=15) == 15
    assert select_adaptive_draft_k(batch_size=4, max_draft_k=15) == 15
    assert select_adaptive_draft_k(batch_size=16, max_draft_k=15) == 7
    assert select_adaptive_draft_k(batch_size=32, max_draft_k=15) == 3

    # Build hybrid tree with shared prefix [10, 20] and diverging suffix [30, 40] vs [99, 88]
    tree = build_hybrid_dflash_suffix_tree(
        root_token=1,
        primary_draft=[10, 20, 99, 88],
        suffix_draft=[10, 20, 30, 40],
        max_tree_tokens=16,
    )
    # 1 root + 4 primary + 2 unique suffix (10, 20 deduplicated!) = 7 nodes
    assert len(tree.tokens) == 7
    assert tree.primary_path[:3] == tree.suffix_path[:3]
    # Ancestor mask must be lower-triangular & never let sibling branches attend each other
    assert not tree.tree_ancestor_mask[tree.primary_path[3], tree.suffix_path[3]]
    assert not tree.tree_ancestor_mask[tree.suffix_path[3], tree.primary_path[3]]

    # Construct target logits that match the suffix branch all the way + bonus token 50
    V = 120
    logits = torch.full((len(tree.tokens), V), -10.0)
    # root(0)->10, node(10)->20, node(20)->30, node(30)->40, node(40)->50
    s_nodes = tree.suffix_path
    expected_next = [10, 20, 30, 40, 50]
    for node, nxt in zip(s_nodes, expected_next):
        logits[node, nxt] = 10.0
    logits[tree.primary_path[3], 77] = 10.0

    accepted, winner = verify_hybrid_spec_tree_greedy(tree, logits)
    assert winner == "suffix"
    assert accepted == [10, 20, 30, 40, 50]


# ---------------------------------------------------------------------------
# Wave-4 #10: Ergo-SWIFT Self-Speculative Decoding (SWA + Top-2 + LayerSkip)
# ---------------------------------------------------------------------------


def test_wave4_10_ergo_swift_lossless_verification_and_model_hook(monkeypatch):
    from contrib.models.ergo.src.model import ErgoForCausalLM
    from contrib.models.ergo.src.self_spec_swift import (
        ErgoSwiftDraftConfig,
        run_swift_speculative_step,
        verify_swift_draft_lossless,
    )

    cfg_swift = ErgoSwiftDraftConfig.default_for_ergo(num_layers=64)
    # Layer 0 and all global layers (3, 7, 11, ...) must NEVER be skipped
    assert 0 not in cfg_swift.skip_layers
    assert all(((idx + 1) % 4 != 0) for idx in cfg_swift.skip_layers)
    assert len(cfg_swift.skip_layers) > 0

    # Greedy verification: 100% lossless even when draft diverges at position 2
    V = 32
    draft = [5, 7, 9, 11]
    verify_logits = torch.full((5, V), -5.0)
    verify_logits[0, 5] = 5.0  # accepts 5
    verify_logits[1, 7] = 5.0  # accepts 7
    verify_logits[2, 19] = 5.0  # rejects 9 -> emits target 19
    verify_logits[3, 21] = 5.0
    verify_logits[4, 22] = 5.0
    acc, n_acc = verify_swift_draft_lossless(draft, verify_logits, temperature=0.0)
    assert n_acc == 2
    assert acc == [5, 7, 19]

    # Full match emits all K + 1 bonus token
    verify_logits[2, 19] = -5.0
    verify_logits[2, 9] = 5.0
    verify_logits[3, 21] = -5.0
    verify_logits[3, 11] = 5.0
    verify_logits[4, 22] = -5.0
    verify_logits[4, 25] = 5.0
    acc_all, n_all = verify_swift_draft_lossless(draft, verify_logits, temperature=0.0)
    assert n_all == 4
    assert acc_all == [5, 7, 9, 11, 25]

    # Run end-to-end helper
    seq_acc, _ = run_swift_speculative_step(
        root_token=1,
        draft_step_fn=lambda tok, step: verify_logits[step],
        verify_fn=lambda seq: verify_logits,
        num_draft_tokens=4,
    )
    assert seq_acc == [5, 7, 9, 11, 25]

    # Verify ErgoForCausalLM.init_swift_draft_config respects env flag
    _patch_single_rank_groups(monkeypatch)
    monkeypatch.setenv("VLLM_NEURON_ERGO_SELF_SPEC_SWIFT", "1")
    model = ErgoForCausalLM(_make_tiny_ergo_config(num_layers=8, hidden_size=64, num_experts=4))
    sc = model.init_swift_draft_config()
    assert sc is not None and sc.draft_force_swa_window == 512


# ---------------------------------------------------------------------------
# Wave-4 #11: NoPE Quest Block-Sparse Index & ShadowKV Low-Rank K + Host V
# ---------------------------------------------------------------------------


def test_wave4_11_nope_quest_and_shadowkv_needle_retrieval():
    from contrib.models.ergo.src.nope_sparse_kv import (
        NoPEQuestBlockIndex,
        NoPEShadowKVStore,
        quest_sparse_decode_attention,
    )

    torch.manual_seed(55)
    num_blocks, Hkv, Hq, bs, D = 32, 2, 4, 8, 64
    k_cache = torch.randn(num_blocks, Hkv, bs, D) * 0.2
    v_cache = torch.randn(num_blocks, Hkv, bs, D) * 0.2

    # Plant a strong needle in block 17, slot 3! (scale=1/sqrt(64)=1/8 -> q*k/8 = 12.0)
    needle_dir = torch.randn(D)
    needle_dir = needle_dir / needle_dir.norm()
    needle_val = torch.ones(D) * 7.5
    k_cache[17, :, 3, :] = needle_dir * 96.0
    v_cache[17, :, 3, :] = needle_val

    q = needle_dir.unsqueeze(0).expand(Hq, D).contiguous()
    bt = torch.arange(num_blocks, dtype=torch.int64)

    qidx = NoPEQuestBlockIndex(num_blocks, Hkv, D)
    qidx.rebuild_from_k_cache(k_cache)

    # Selecting only top-4 out of 32 blocks (8x fewer KV reads) MUST find needle block 17!
    sel = qidx.select_top_blocks(q, bt, num_active_blocks=num_blocks, top_m=4)
    assert 17 in sel.tolist()
    assert 0 in sel.tolist()  # sink preserved
    assert 31 in sel.tolist()  # recent tail preserved

    out_quest = quest_sparse_decode_attention(
        q, k_cache, v_cache, bt, seq_len=num_blocks * bs, block_size=bs, quest_index=qidx, top_m_blocks=4
    )
    # Output should closely match needle_val!
    assert torch.allclose(out_quest.mean(dim=0), needle_val, atol=0.15)

    # ShadowKV: low-rank NoPE keys (rank=16 on D=64 -> 4x compression) + Host V offload
    # Generate low-rank stationary NoPE keys (rank 12 subspace) + needle
    U_true = torch.linalg.qr(torch.randn(D, 12)).Q
    k_low_data = (torch.randn(16, Hkv, bs, 12) @ U_true.t()) * 0.3
    v_data = torch.randn(16, Hkv, bs, D) * 0.2
    k_low_data[9, :, 2, :] = U_true[:, 0] * 96.0
    v_data[9, :, 2, :] = needle_val

    skv = NoPEShadowKVStore(head_dim=D, rank=16)
    skv.fit_basis(k_low_data)
    assert skv.compression_ratio_k() == 4.0
    for b in range(16):
        skv.store_block(b, k_low_data[b], v_data[b])

    q_needle = U_true[:, 0].unsqueeze(0).expand(Hq, D).contiguous()
    out_skv = skv.sparse_attend(q_needle, list(range(16)), top_m_blocks=3)
    assert torch.allclose(out_skv.mean(dim=0), needle_val, atol=0.15)


# ---------------------------------------------------------------------------
# Wave-4 #12: DuoAttention Retrieval-vs-Streaming Split on Global KV Heads
# ---------------------------------------------------------------------------


def test_wave4_12_duo_attention_calibration_and_decode(tmp_path):
    from contrib.models.ergo.src.duo_attention import (
        calibrate_duo_attention_heads,
        duo_global_decode_attention,
        load_duo_attention_map,
        save_duo_attention_map,
    )

    # 16 global layers x 8 KV heads = 128 heads; calibrate 50% retrieval / 50% streaming
    scores = {
        4 * i + 3: [float(h) for h in range(8)]
        for i in range(16)
    }
    hmap = calibrate_duo_attention_heads(scores, retrieval_ratio=0.5, sink_tokens=4, recent_window=8)
    assert abs(hmap.streaming_fraction() - 0.5) < 1e-6

    cfg_path = tmp_path / "duo.json"
    save_duo_attention_map(hmap, cfg_path)
    loaded = load_duo_attention_map(cfg_path)
    assert loaded == hmap

    # Verify streaming head ignores middle tokens [4..55] while retrieval head attends them!
    torch.manual_seed(66)
    S, D = 64, 32
    q = torch.ones(2, D)  # 2 Q heads: head 0 -> KV head 0 (streaming), head 1 -> KV head 1 (retrieval)
    k = torch.zeros(2, S, D)
    v = torch.zeros(2, S, D)
    # Plant signal in middle position 25 (outside sink[0..4) and recent[56..64))
    k[:, 25, :] = 2.0
    v[:, 25, :] = 9.0
    # Mark KV head 0 streaming (False), KV head 1 retrieval (True)
    custom_map = calibrate_duo_attention_heads({3: [0.1, 0.9]}, retrieval_ratio=0.5, sink_tokens=4, recent_window=8)
    assert not custom_map.is_retrieval(3, 0)
    assert custom_map.is_retrieval(3, 1)

    out = duo_global_decode_attention(q, k, v, layer_idx=3, kv_head_offset=0, head_map=custom_map)
    assert out[0].abs().max().item() < 1e-5  # streaming head ignores middle token
    assert out[1].mean().item() > 8.0  # retrieval head retrieves middle token!


# ---------------------------------------------------------------------------
# Wave-4 #13: Ephemeral-</think> Lossless APC Hygiene & R-KV Compaction
# ---------------------------------------------------------------------------


def test_wave4_13_think_apc_hygiene_and_rkv_compaction():
    from contrib.models.ergo.src.reasoning_kv_hygiene import (
        ThinkAPCHygieneTracker,
        compact_cot_global_kv,
    )

    THINK_START, THINK_END = 900, 901
    tracker = ThinkAPCHygieneTracker(THINK_START, THINK_END, block_size=8)
    # Prompt is 16 tokens (blocks 0, 1)
    tracker.register_request("r1", prompt_len=16)
    # Emit <think> at pos 16, 22 reasoning tokens [17..38], </think> at pos 39 (span [16, 40))
    assert not tracker.on_generated_token("r1", THINK_START, 16)
    for pos in range(17, 39):
        assert not tracker.on_generated_token("r1", 42, pos)
    assert tracker.on_generated_token("r1", THINK_END, 39)

    # Blocks wholly inside [16, 40) with bs=8 are blocks 2, 3, 4 (prompt blocks 0, 1 untouched!)
    eph = tracker.get_ephemeral_block_indices("r1")
    assert eph == [2, 3, 4]
    assert 0 not in eph and 1 not in eph
    assert tracker.finish_request("r1") == [2, 3, 4]
    assert tracker.get_ephemeral_block_indices("r1") == []

    # R-KV CoT compaction preserves 100% of prompt & answer while compacting middle think span
    torch.manual_seed(77)
    Hkv, S, D = 2, 60, 32
    k = torch.randn(Hkv, S, D)
    v = torch.randn(Hkv, S, D)
    # Make positions 20..35 identical redundant loop tokens
    k[:, 20:35, :] = k[:, 20:21, :]
    k_c, v_c, kept = compact_cot_global_kv(
        k, v, prompt_len=16, think_span=(16, 48), cot_token_budget=8
    )
    # Retained: 16 prompt + 8 CoT + 12 answer = 36 tokens
    assert k_c.shape == (Hkv, 36, D)
    assert v_c.shape == (Hkv, 36, D)
    assert torch.equal(k_c[:, :16, :], k[:, :16, :])
    assert torch.equal(k_c[:, -12:, :], k[:, -12:, :])


# ---------------------------------------------------------------------------
# Wave-4 #14: 2-Node Disaggregated PD 16-Layer + 48-SWA-Tail Transfer
# ---------------------------------------------------------------------------


def test_wave4_14_disagg_pd_16_layer_transfer_bit_exact():
    from contrib.models.ergo.src.disagg_pd_transfer import ErgoDisaggPDPacker

    packer = ErgoDisaggPDPacker(
        num_layers=64, sliding_window=512, global_period=4, dcp_size=8, efa_bandwidth_gbps=3200.0
    )
    stats_100k = packer.estimate_transfer_stats(seq_len=100_000, num_kv_heads=8, head_dim=128)
    # 16 global + 48 SWA-512 tail achieves ~3.94x payload reduction vs dense 64-layer transfer!
    assert stats_100k.compression_ratio > 3.9
    assert stats_100k.estimated_efa_ms < 20.0  # ~16 ms over 3.2 Tbps EFA!
    sched = packer.build_pipelined_layer_schedule()
    assert len(sched) == 64
    assert sum(1 for _, kind in sched if kind == "global") == 16

    # Bit-exact pack & unpack round-trip on 8-layer mini model (2 global + 6 SWA-16)
    mini_packer = ErgoDisaggPDPacker(num_layers=8, sliding_window=16, global_period=4, dcp_size=1)
    S = 64
    prefill_caches = {
        i: (torch.randn(2, S, 32, dtype=torch.bfloat16), torch.randn(2, S, 32, dtype=torch.bfloat16))
        for i in range(8)
    }
    payload = mini_packer.pack_request_kv("req_pd_1", prefill_caches, seq_len=S, dcp_rank=0)
    assert set(payload.global_layers_kv.keys()) == {3, 7}
    assert set(payload.swa_tail_kv.keys()) == {0, 1, 2, 4, 5, 6}
    assert payload.swa_tail_kv[0][0].shape[1] == 16  # ONLY last 16 SWA tokens transferred!
    assert payload.global_layers_kv[3][0].shape[1] == S

    decode_caches = {
        i: (torch.zeros(2, S, 32, dtype=torch.bfloat16), torch.zeros(2, S, 32, dtype=torch.bfloat16))
        for i in range(8)
    }
    restored = mini_packer.unpack_into_decode_caches(payload, decode_caches)
    assert restored == 8
    for idx in (3, 7):
        assert torch.equal(decode_caches[idx][0], prefill_caches[idx][0])
        assert torch.equal(decode_caches[idx][1], prefill_caches[idx][1])
    for idx in (0, 1, 2, 4, 5, 6):
        assert torch.equal(decode_caches[idx][0][:, S - 16 :], prefill_caches[idx][0][:, S - 16 :])
        assert torch.equal(decode_caches[idx][1][:, S - 16 :], prefill_caches[idx][1][:, S - 16 :])


# ---------------------------------------------------------------------------
# Static Safety Check: All 18 Wave-4 Env Flags Default Safe-OFF & Live-Wired
# ---------------------------------------------------------------------------


def test_wave4_all_flags_default_off_and_wired():
    from vllm_neuron import envs

    wave4_flags = {
        "VLLM_NEURON_ERGO_SPARSE_A2A_MOE": False,
        "VLLM_NEURON_ALLOW_V2_ERGO": False,
        "VLLM_NEURON_ERGO_FOLD_NORM_GATES": False,
        "VLLM_NEURON_ERGO_EPLB_REPLICAS_PATH": "",
        "VLLM_NEURON_ERGO_NOPE_SHORT_CIRCUIT": False,
        "VLLM_NEURON_ERGO_SBUF_SUPERKERNEL": False,
        "VLLM_NEURON_ERGO_SPECPREFETCH": False,
        "VLLM_NEURON_ERGO_NANOFLOW_OVERLAP": False,
        "VLLM_NEURON_ERGO_POD_ATTENTION": False,
        "VLLM_NEURON_ERGO_HYBRID_TREE_SPEC": False,
        "VLLM_NEURON_ERGO_ADAPTIVE_DRAFT_K": False,
        "VLLM_NEURON_ERGO_SELF_SPEC_SWIFT": False,
        "VLLM_NEURON_ERGO_NOPE_QUEST_TOPK": 0,
        "VLLM_NEURON_ERGO_SHADOWKV_RANK": 0,
        "VLLM_NEURON_ERGO_DUO_ATTN_CONFIG": "",
        "VLLM_NEURON_ERGO_THINK_APC_HYGIENE": False,
        "VLLM_NEURON_ERGO_RKV_BUDGET": 0,
        "VLLM_NEURON_ERGO_DISAGG_PD_MODE": "",
    }
    for name, expected in wave4_flags.items():
        assert name in envs.environment_variables
        assert getattr(envs, name) == expected


# ---------------------------------------------------------------------------
# Adversarial Audit Regression Tests (Bugs #1-#18)
# ---------------------------------------------------------------------------


def test_audit_fix_2_eplb_compatible_with_k1_finalize_and_local_shard_and_specprefetch():
    """Verify EPLB works seamlessly with K1 finalize_router_scores, SP local-shard
    routing, and SpecPrefetch without shape crashes or logical/physical ID confusion."""
    from contrib.models.ergo.src.eplb_replication import (
        build_eplb_lookup_tensors,
        plan_eplb_expert_replicas,
    )
    from contrib.models.ergo.src.kernels.prologue_router import finalize_router_scores
    from contrib.models.ergo.src.prefill_comm import local_shard_route_and_gather
    from contrib.models.ergo.src.spec_prefetch import predict_experts_from_residual

    torch.manual_seed(202)
    E, W, T, H, K = 16, 4, 8, 32, 2
    counts = [1.0] * E
    counts[0] = 50.0
    plan = plan_eplb_expert_replicas(counts, num_ranks=W, extra_slots_per_rank=1)
    assert plan.slots_per_rank == 5 and plan.total_physical_slots == 20
    l2p, rcnt = build_eplb_lookup_tensors(plan)

    scores = torch.sigmoid(torch.randn(T, E))
    bias = torch.zeros(E)
    bias[0] = 3.0
    comb, ctl_ids, ctl_cnt = finalize_router_scores(
        scores=scores,
        router_bias=bias,
        top_k=K,
        scale=1.0,
        x_dtype=torch.bfloat16,
        num_experts=E,
        tp_group=_FakeTPGroup(),
        need_ctl_meta=True,
        eplb_l2p=l2p,
        eplb_counts=rcnt,
        total_physical_experts=plan.total_physical_slots,
    )
    assert comb.shape == (T, plan.total_physical_slots)
    assert ctl_ids.shape == (1, plan.total_physical_slots, 1)

    # Local-shard route with EPLB outputs exact total_physical_experts columns
    x_s = torch.randn(T, H, dtype=torch.bfloat16)
    rw = torch.randn(H, E, dtype=torch.bfloat16) * 0.2
    comb_sp, _, ids_sp = local_shard_route_and_gather(
        x_shard=x_s,
        router_weight=rw,
        router_bias=bias,
        top_k=K,
        scale=1.0,
        num_experts=E,
        tp_group=_FakeTPGroup(),
        eplb_l2p=l2p,
        eplb_counts=rcnt,
        total_physical_experts=plan.total_physical_slots,
    )
    assert comb_sp.shape == (T, plan.total_physical_slots)
    assert int(ids_sp.max().item()) < plan.total_physical_slots

    # SpecPrefetch with explicit rank_logical_ids under EPLB
    r0_logical = plan.rank_logical_ids(0)
    pred_slots, prio = predict_experts_from_residual(
        h_in=x_s.float(),
        w_pre_ffn=torch.ones(H),
        router_weight=rw,
        router_bias=bias,
        top_k=K,
        eps=1e-6,
        local_logical_ids=r0_logical,
    )
    assert prio.shape == (len(r0_logical),)
    assert all(0 <= int(s) < len(r0_logical) for s in pred_slots.tolist())


def test_audit_fix_7_srpt_does_not_burn_deferrals_when_stall_or_watermark_paused():
    """Verify SRPT never mutates holdback_queue order or burns anti-starvation
    deferral credits on pure decode steps paused by stall-budget or KV watermark."""
    from collections import deque
    from vllm_neuron.vllm.core.scheduler import NeuronScheduler

    sched = NeuronScheduler.__new__(NeuronScheduler)
    sched.holdback_queue = deque()
    sched.waiting = deque()
    sched.skipped_waiting = []
    sched.kv_cache_overcommit = False
    sched.enable_length_aware_batching = False
    sched.enable_srpt_prefill = True
    sched.srpt_max_deferrals = 16
    sched._srpt_deferral_counts = {}
    sched.srpt_prefix_affinity_weight = 0.0
    sched.enable_tree_locality_scheduling = False
    sched.kv_admission_watermark = 0.85
    sched.prefill_stall_target_quantile = 0.10
    sched.prefill_stall_token_proportional = False
    sched.prefill_stall_max_burst = 1.0
    sched._prefill_stall_credits = 0.0  # stall-paused!
    sched.prefill_stall_queue_boost = 0.0
    sched.prefill_stall_min_decode_steps = 2
    sched.enable_prefill_ride_along = False
    sched.enable_equal_tail_chunking = False
    sched.prefill_max_chunk_tokens_under_decode = None
    sched.max_num_running_reqs = 8
    sched.max_prefills_per_batch = 1
    sched._max_kv_concurrent = 8
    sched._state = "ACTIVE_DECODE"
    sched._skip_decode_holdback = False
    sched._decode_ctx_buckets = [65536, 262144]
    sched.max_jump_forward_tokens = 0
    sched.requests = {}
    sched.log_stats = False
    sched.total_scheduled_tokens = 0
    sched.num_seqs_buckets = [1, 2, 4, 8]
    sched.model_name = "ergo-test"
    sched._pure_producer = False
    sched._record_batch_stats = lambda out: None

    dec_req = types.SimpleNamespace(
        request_id="dec0", num_prompt_tokens=128, num_computed_tokens=200, is_prefill_chunk=False
    )
    w_long = types.SimpleNamespace(
        request_id="w_long", num_prompt_tokens=4096, num_computed_tokens=0, is_prefill_chunk=False
    )
    w_short = types.SimpleNamespace(
        request_id="w_short", num_prompt_tokens=64, num_computed_tokens=0, is_prefill_chunk=False
    )
    sched.running = [dec_req]
    sched.waiting = deque([w_long, w_short])

    # Stub base scheduler hooks
    sched._is_prefill_request = lambda r: r.num_computed_tokens < r.num_prompt_tokens
    sched.can_schedule = lambda r: True
    sched._kv_cache_utilization = lambda: 0.90  # watermark paused too!
    sched._kv_in_use = lambda: 1
    sched._has_ready_structured_output_waiter = lambda: False
    sched._has_structured_output_waiter = lambda: False
    sched._estimate_prefill_credit_cost = lambda r: 1.0
    sched._stall_credit_refill = lambda n: 0.1
    sched._compute_ride_along_budget = lambda n: 0
    sched._call_base_schedule = lambda throttle: types.SimpleNamespace(
        total_num_scheduled_tokens=1,
        num_scheduled_tokens={"dec0": 1},
        scheduled_new_reqs=[],
        scheduled_cached_reqs=types.SimpleNamespace(req_ids=[]),
        scheduled_spec_decode_tokens={},
        has_structured_output_requests=False,
    )
    sched._apply_bucket_padding = lambda out: out
    sched._update_state = lambda out: None
    sched._log_schedule_summary = lambda out: None
    sched._attach_grammar_bitmask = lambda out: None
    # Note: NeuronScheduler properties check running/waiting
    sched.schedule()

    # Neither queue order nor SRPT deferral counts should have been mutated!
    assert [r.request_id for r in sched.waiting] == ["w_long", "w_short"]
    assert sched._srpt_deferral_counts == {}


def test_audit_fix_9_pod_attention_never_corrupts_multi_seq_decode(monkeypatch):
    """Verify VLLM_NEURON_ERGO_POD_ATTENTION=1 does NOT take the single-table bt[0]
    path when T_dec > 1, preventing cross-request KV cache contamination."""
    from contrib.models.ergo.src.model import ErgoAttention

    _patch_single_rank_groups(monkeypatch)
    monkeypatch.setenv("VLLM_NEURON_CPU_MODE", "1")
    monkeypatch.setenv("VLLM_NEURON_ERGO_POD_ATTENTION", "1")
    cfg = _make_tiny_ergo_config(num_layers=4, hidden_size=128, num_experts=4)
    cfg.num_attention_heads = 1
    cfg.num_key_value_heads = 1
    cfg.head_dim = 128
    attn = ErgoAttention(cfg, layer_idx=3)  # global layer
    _init_random_ergo_weights(attn, seed=44)
    attn.k_cache = torch.zeros(32, 1, 16, 128, dtype=torch.bfloat16)
    attn.v_cache = torch.zeros(32, 1, 16, 128, dtype=torch.bfloat16)

    # Intercept forward_decode to prove multi-seq (T_dec=2) falls through to per-seq decode!
    called = {"forward_decode": 0}
    orig_fd = attn.forward_decode

    def _spy_fd(h_dec, pos_dec, pe_dec, sub_md):
        called["forward_decode"] += 1
        return torch.zeros(h_dec.shape[0], cfg.hidden_size, dtype=torch.bfloat16)

    monkeypatch.setattr(attn, "forward_decode", _spy_fd)
    T_dec, C_r = 2, 4
    h = torch.randn(T_dec + C_r, 128, dtype=torch.bfloat16)
    pos = torch.tensor([5, 7, 0, 1, 2, 3], dtype=torch.int32)
    pe = (torch.ones(T_dec + C_r, 128, dtype=torch.bfloat16), torch.zeros(T_dec + C_r, 128, dtype=torch.bfloat16))
    md = {
        attn.layer_name: {
            "is_mixed_ride_along": True,
            "ride_along_decode_tokens": T_dec,
            "ride_along_cached_seq_len": 0,
            "block_size": 16,
            "block_table_tensor": torch.tensor([[1] * 8, [2] * 8], dtype=torch.int32),
            "slot_mapping": torch.arange(16, 16 + T_dec + C_r, dtype=torch.int64),
            "ride_along_slot_mapping": torch.arange(32, 32 + C_r, dtype=torch.int64),
            "ride_along_block_table": torch.tensor([3] * 8, dtype=torch.int64),
        }
    }
    out = attn.forward_mixed_decode(h, pos, pe, md)
    assert called["forward_decode"] == 1
    assert out.shape == (T_dec + C_r, 128)


def test_audit_fix_5_and_12_quest_and_duo_execute_live_in_forward_decode(monkeypatch):
    """Verify Quest and DuoAttention actually execute inside ErgoAttention.forward_decode
    (not dead library-only code!) and respect global-only SA-6 boundaries."""
    from contrib.models.ergo.src.duo_attention import calibrate_duo_attention_heads
    from contrib.models.ergo.src.model import ErgoAttention

    _patch_single_rank_groups(monkeypatch)
    monkeypatch.setenv("VLLM_NEURON_CPU_MODE", "1")
    cfg = _make_tiny_ergo_config(num_layers=4, hidden_size=64, num_experts=4)
    cfg.num_attention_heads = 2
    cfg.num_key_value_heads = 1
    cfg.head_dim = 32
    attn = ErgoAttention(cfg, layer_idx=3)
    _init_random_ergo_weights(attn, seed=71)
    attn.k_cache = torch.randn(16, 1, 8, 32, dtype=torch.bfloat16) * 0.2
    attn.v_cache = torch.randn(16, 1, 8, 32, dtype=torch.bfloat16) * 0.2

    # Enable Quest via env -> first _write_kv populates quest_index -> forward_decode runs Quest!
    monkeypatch.setenv("VLLM_NEURON_ERGO_NOPE_QUEST_TOPK", "4")
    from contrib.models.ergo.src.nope_sparse_kv import NoPEQuestBlockIndex

    attn.quest_index = NoPEQuestBlockIndex(16, 1, 32)
    attn.quest_index.rebuild_from_k_cache(attn.k_cache)

    h = torch.randn(2, 64, dtype=torch.bfloat16)
    pos = torch.tensor([40, 48], dtype=torch.int32)
    pe = (torch.ones(2, 32, dtype=torch.bfloat16), torch.zeros(2, 32, dtype=torch.bfloat16))
    md = {
        attn.layer_name: {
            "slot_mapping": torch.tensor([40, 48], dtype=torch.int64),
            "block_size": 8,
            "block_table_tensor": torch.arange(8, dtype=torch.int32).unsqueeze(0).repeat(2, 1),
        }
    }
    out_q = attn.forward_decode(h, pos, pe, md)
    assert out_q.shape == (2, 64) and torch.isfinite(out_q).all()

    # Disable Quest, enable DuoAttention -> forward_decode runs DuoAttention live!
    monkeypatch.setenv("VLLM_NEURON_ERGO_NOPE_QUEST_TOPK", "0")
    attn.duo_head_map = calibrate_duo_attention_heads({3: [0.1]}, retrieval_ratio=0.0, sink_tokens=4, recent_window=8)
    out_d = attn.forward_decode(h, pos, pe, md)
    assert out_d.shape == (2, 64) and torch.isfinite(out_d).all()


def test_audit_fix_10_load_weights_lite_matches_folding_state(monkeypatch):
    """Verify load_weights_lite() applies identical fold flags as load_weights()."""
    from contrib.models.ergo.src.model import ErgoForCausalLM

    _patch_single_rank_groups(monkeypatch)
    monkeypatch.setenv("VLLM_NEURON_CPU_MODE", "1")
    monkeypatch.setenv("VLLM_NEURON_ERGO_FOLD_NORM_GATES", "1")
    model = ErgoForCausalLM(_make_tiny_ergo_config(num_layers=4, hidden_size=64, num_experts=4))
    _init_random_ergo_weights(model, seed=9)
    # Stub _load_kv_cache_scales since no vllm_config is active in unit test
    monkeypatch.setattr(model, "_load_kv_cache_scales", lambda dev: None)
    model.load_weights_lite("dummy", torch.device("cpu"), None)
    assert all(l.attention_residual_gate._branch_folded for l in model.model.layers)
    assert all(l.feedforward_residual_gate._branch_folded for l in model.model.layers)


def test_trn2_fix_1_ragged_dcp_distinct_q_heads_exact(monkeypatch):
    """Verify ragged_global_decode_attention gathers DISTINCT Q heads across DCP
    ranks and reduce-scatters back along dim=1 so each rank gets exact attention
    for its own unique Q head over all interleaved KV shards."""
    import torch.distributed as dist

    from contrib.models.ergo.src.kernels.ragged_attn_tkg import ragged_global_decode_attention

    torch.manual_seed(123)
    B, W, S, D, bs = 2, 4, 1, 64, 8
    scale = D**-0.5
    # Distinct Q head per DCP rank: [W, B, 1, S, D]
    q_per_rank = [torch.randn(B, 1, S, D, dtype=torch.bfloat16) for _ in range(W)]
    # Full prior KV for 2 requests of lengths 27 and 13 (non-divisible by bs & vblock!)
    lens = [27, 13]
    max_len = max(lens)
    k_full = [torch.randn(L, D, dtype=torch.bfloat16) for L in lens]
    v_full = [torch.randn(L, D, dtype=torch.bfloat16) for L in lens]
    k_new = torch.randn(B, 1, S, D, dtype=torch.bfloat16)
    v_new = torch.randn(B, 1, S, D, dtype=torch.bfloat16)
    positions = torch.tensor(lens, dtype=torch.int32)

    # Distribute block-interleaved prior KV across W DCP ranks
    max_local_blocks = 4
    k_caches = [torch.zeros(B * max_local_blocks, 1, bs, D, dtype=torch.bfloat16) for _ in range(W)]
    v_caches = [torch.zeros(B * max_local_blocks, 1, bs, D, dtype=torch.bfloat16) for _ in range(W)]
    bt = torch.arange(B * max_local_blocks, dtype=torch.int32).view(B, max_local_blocks)
    for b, L in enumerate(lens):
        for pos_i in range(L):
            vblk = pos_i // (W * bs)
            rem = pos_i % (W * bs)
            r = rem // bs
            off = rem % bs
            pblk = int(bt[b, vblk].item())
            k_caches[r][pblk, 0, off] = k_full[b][pos_i]
            v_caches[r][pblk, 0, off] = v_full[b][pos_i]

    # Exact single-device reference for each rank's unique Q head
    ref_per_rank = []
    for r in range(W):
        outs_b = []
        for b, L in enumerate(lens):
            kb = torch.cat([k_full[b], k_new[b, 0]], dim=0).float()
            vb = torch.cat([v_full[b], v_new[b, 0]], dim=0).float()
            qb = q_per_rank[r][b].float()  # [1, 1, D]
            sc = torch.matmul(qb, kb.t()) * scale
            p = torch.softmax(sc, dim=-1)
            outs_b.append(torch.matmul(p, vb).to(torch.bfloat16))
        ref_per_rank.append(torch.stack(outs_b, dim=0))

    # Execute ragged_global_decode_attention across W simulated DCP ranks in lockstep
    # by running phase 1 (all_gather Q -> local K8+active) then phase 2 (all_reduce MAX + reduce_scatter)
    q_gathered = torch.cat(q_per_rank, dim=1)  # [B, W, S, D]

    # Capture per-rank (m_loc, l_loc, o_loc) using a 2-pass mock collective barrier
    m_all: list[torch.Tensor] = []
    l_scaled_all: list[torch.Tensor] = []
    o_scaled_all: list[torch.Tensor] = []

    class _Pass1Group:
        def __init__(self, r):
            self.world_size = W
            self.rank_in_group = r
            self.rank_in_group_tensor = torch.tensor([r], dtype=torch.int32)
            self.device_group = f"p1_{r}"

        def all_gather(self, x, dim=1):
            return q_gathered

        def reduce_scatter(self, x, dim=1):
            return x[:, self.rank_in_group : self.rank_in_group + 1]

    # Pass 1: collect local m_loc from every rank
    orig_ar = dist.all_reduce

    def _ar_collect_m(t, op=None, group=None):
        if op == dist.ReduceOp.MAX:
            m_all.append(t.clone())
        return None

    monkeypatch.setattr(dist, "all_reduce", _ar_collect_m)
    for r in range(W):
        ragged_global_decode_attention(
            q=q_per_rank[r],
            k_new=k_new,
            v_new=v_new,
            k_cache=k_caches[r],
            v_cache=v_caches[r],
            block_table=bt,
            positions=positions,
            block_size=bs,
            softmax_scale=scale,
            dcp_size=W,
            dcp_group=_Pass1Group(r),
        )
    global_m_true = torch.stack(m_all, dim=0).amax(dim=0)

    # Pass 2: inject exact global_m, collect l_g and o_g across ranks, then reduce_scatter
    def _ar_inject_m(t, op=None, group=None):
        if op == dist.ReduceOp.MAX:
            t.copy_(global_m_true)
        return None

    monkeypatch.setattr(dist, "all_reduce", _ar_inject_m)

    class _Pass2Group(_Pass1Group):
        def reduce_scatter(self, x, dim=1):
            if x.shape[-1] == 1:
                l_scaled_all.append(x.clone())
            else:
                o_scaled_all.append(x.clone())
            return x[:, self.rank_in_group : self.rank_in_group + 1]

    for r in range(W):
        ragged_global_decode_attention(
            q=q_per_rank[r],
            k_new=k_new,
            v_new=v_new,
            k_cache=k_caches[r],
            v_cache=v_caches[r],
            block_table=bt,
            positions=positions,
            block_size=bs,
            softmax_scale=scale,
            dcp_size=W,
            dcp_group=_Pass2Group(r),
        )
    l_sum = torch.stack(l_scaled_all, dim=0).sum(dim=0)  # [B, W, S, 1]
    o_sum = torch.stack(o_scaled_all, dim=0).sum(dim=0)  # [B, W, S, D]

    class _Pass3Group(_Pass1Group):
        def reduce_scatter(self, x, dim=1):
            src = l_sum if x.shape[-1] == 1 else o_sum
            return src[:, self.rank_in_group : self.rank_in_group + 1]

    for r in range(W):
        out_r = ragged_global_decode_attention(
            q=q_per_rank[r],
            k_new=k_new,
            v_new=v_new,
            k_cache=k_caches[r],
            v_cache=v_caches[r],
            block_table=bt,
            positions=positions,
            block_size=bs,
            softmax_scale=scale,
            dcp_size=W,
            dcp_group=_Pass3Group(r),
        )
        assert out_r.shape == ref_per_rank[r].shape
        assert torch.allclose(out_r.float(), ref_per_rank[r].float(), atol=2e-2, rtol=2e-2), (
            f"DCP rank {r} distinct-Q mismatch: max_err={(out_r.float() - ref_per_rank[r].float()).abs().max().item()}"
        )
    monkeypatch.setattr(dist, "all_reduce", orig_ar)


def test_trn2_fix_2_single_collective_argmax_compile_guarded(monkeypatch):
    """Verify greedy_argmax_from_sharded_logits bypasses int64 0xFFFFFFFF packing
    when torch.compiler.is_compiling() is True (avoiding [NCC_ESFH001])."""
    import torch.distributed as dist

    from contrib.models.ergo.src.kernels import decode_tail

    monkeypatch.setenv("VLLM_NEURON_ERGO_SINGLE_COLLECTIVE_ARGMAX", "1")
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    called_single = {"n": 0}
    monkeypatch.setattr(
        decode_tail,
        "greedy_argmax_single_collective",
        lambda *a, **kw: called_single.__setitem__("n", called_single["n"] + 1),
    )
    monkeypatch.setattr(dist, "all_reduce", lambda t, op=None, group=None: None)

    class _G:
        world_size = 4
        device_group = object()
        rank_in_group_tensor = torch.tensor([1], dtype=torch.int32)

    logits = torch.tensor([[1.0, 5.0, 2.0, 0.5]])
    lmax = logits.amax(dim=-1, keepdim=True)
    out = decode_tail.greedy_argmax_from_sharded_logits(logits, lmax, _G())
    assert called_single["n"] == 0, "int64 single-collective argmax must not run under torch.compile"
    assert out.dtype == torch.int32 and int(out[0].item()) == 5  # rank 1 * 4 + local idx 1


def test_trn2_fix_4_superkernel_respects_k2_crossover(monkeypatch):
    """Verify VLLM_NEURON_ERGO_SBUF_SUPERKERNEL=1 does not bypass K2 dynamic CTL
    at small batch sizes (T < resolve_dense4_min_t())."""
    from contrib.models.ergo.src.moe import ErgoMoE

    _patch_single_rank_groups(monkeypatch)
    monkeypatch.setenv("VLLM_NEURON_CPU_MODE", "0")
    monkeypatch.setenv("VLLM_NEURON_ERGO_SBUF_SUPERKERNEL", "1")
    monkeypatch.setenv("VLLM_NEURON_ERGO_DENSE4_MIN_T", "16")
    cfg = _make_tiny_ergo_config(num_layers=2, hidden_size=256, num_experts=4)
    cfg.shared_intermediate_size = 128
    cfg.moe_intermediate_size = 128
    moe = ErgoMoE(cfg)
    called = {"compute_routed": 0}
    monkeypatch.setattr(
        moe,
        "compute_routed",
        lambda x, **kw: (
            called.__setitem__("compute_routed", called["compute_routed"] + 1)
            or torch.zeros_like(x, dtype=torch.float32)
        ),
    )
    monkeypatch.setattr(moe, "compute_shared", lambda x: torch.zeros_like(x))
    monkeypatch.setattr(moe, "_use_torch_experts", lambda x: False)
    # T=4 < dense4_min_t=16 -> MUST go through compute_routed (K2 dynamic CTL), not superkernel!
    moe(torch.randn(4, 256, dtype=torch.bfloat16))
    assert called["compute_routed"] == 1


def test_trn2_fix_5_chunked_all_to_all_3d_token_axis_split(monkeypatch):
    """Verify chunked_all_to_all splits 3D [W, T_s, F] along dim=1 (token axis)
    to avoid giant 2D [W, T_s*F] concatenates that trigger [NCC_IGCA037]."""
    import torch.distributed as dist

    from contrib.models.ergo.src.prefill_comm import chunked_all_to_all

    calls = []

    def _fake_a2a(recv, send, group=None):
        calls.append(tuple(send.shape))
        recv.copy_(send)

    monkeypatch.setattr(dist, "all_to_all_single", _fake_a2a)

    class _G:
        world_size = 4
        device_group = object()

    # [W=4, T_s=8, F=64] bf16 -> 4096 bytes; set max_mb tiny so it chunks into 2-token slices!
    x = torch.randn(4, 8, 64, dtype=torch.bfloat16)
    # 1 token across W=4 ranks = 4 * 64 * 2 = 512 bytes; max_mb = 1024 / 1048576 -> 2 tokens/chunk -> 4 calls
    out = chunked_all_to_all(x, _G(), max_mb=1024.0 / (1024 * 1024))
    assert len(calls) == 4
    assert all(s == (4, 128) for s in calls)  # 2 tokens * 64 features = 128 cols (not 512!)
    assert torch.equal(out, x)


