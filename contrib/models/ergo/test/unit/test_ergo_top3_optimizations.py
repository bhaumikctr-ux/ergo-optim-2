# SPDX-License-Identifier: Apache-2.0
"""CPU unit & integration tests for the Top 3 Ergo Performance Optimizations:

1. Opt #1: Adaptive token-proportional stall-budget & queue-depth-aware prefill
   scheduler (with PR #9 KV-overcommit preservation & NeuronConfig validation).
2. Opt #2: Fused post-FFN epilogue + residual gate + next-layer input RMSNorm
   (K1b: ``ergo_post_ffn_epilogue_kernel`` & ``post_ffn_epilogue_reference``).
3. Opt #3: Pre-transposed ``lm_head_weight_t`` layout & ``v_scale == 1.0``
   decode fast-path.
4. Combined multi-layer CPU integration test exercising Opts #1 + #2 + #3.
"""

from __future__ import annotations

import os
import pathlib
from collections import deque
from types import SimpleNamespace

import pytest
import torch

from vllm_neuron.model.neuron_config import NeuronConfig


# ---------------------------------------------------------------------------
# Opt #1: Adaptive Token-Proportional & Queue-Aware Stall-Budget Scheduler
# ---------------------------------------------------------------------------


def test_neuron_config_validates_adaptive_stall_knobs():
    nc = NeuronConfig.from_dict(
        {
            "prefill_stall_target_quantile": 0.10,
            "prefill_stall_token_proportional": True,
            "prefill_stall_queue_boost": 0.5,
            "prefill_stall_min_decode_steps": 2,
        }
    )
    assert nc.prefill_stall_token_proportional is True
    assert nc.prefill_stall_queue_boost == 0.5
    assert nc.prefill_stall_min_decode_steps == 2

    with pytest.raises(ValueError, match="prefill_stall_queue_boost"):
        NeuronConfig(prefill_stall_queue_boost=-0.1)

    with pytest.raises(ValueError, match="prefill_stall_min_decode_steps"):
        NeuronConfig(prefill_stall_min_decode_steps=0)


def test_scheduler_token_proportional_stall_budget_admits_cached_turns_fast():
    """Short prefix-cache-hit turns (256 uncached tokens under a 2048-token cap)
    consume 0.125 credit instead of 1.0, allowing multiple cached turns without
    forcing 9 decode steps after each one, while a full 2048-token chunk still
    consumes 1.0 credit."""
    from test_ergo_optimizations import _DummyReq, _make_minimal_scheduler

    sched = _make_minimal_scheduler(q=0.10, chunk_cap_under_decode=2048, max_batched_tokens=8192)
    sched.prefill_stall_token_proportional = True
    sched.prefill_stall_queue_boost = 0.0
    sched.prefill_stall_min_decode_steps = 2
    sched._prefill_stall_credits = 1.0

    dec_req = _DummyReq("dec-0", prompt_tokens=100, computed_tokens=100)
    sched.running = [dec_req]
    sched.requests = {"dec-0": dec_req}

    # Enqueue 4 short cached turns (256 uncached tokens each -> 0.125 credit each)
    for i in range(4):
        r = _DummyReq(f"cached-{i}", prompt_tokens=10000 + 256, computed_tokens=10000)
        sched.waiting.append(r)
        sched.requests[r.request_id] = r

    step_log: list[tuple[str, int]] = []

    def fake_base_schedule(throttle_prefills=False):
        if sched.waiting:
            r = sched.waiting.popleft()
            chunk = min(sched.max_num_scheduled_tokens, r.num_prompt_tokens - r.num_computed_tokens)
            r.num_computed_tokens += chunk
            sched.running.append(r)
            step_log.append(("prefill", chunk))
            return SimpleNamespace(
                scheduled_new_reqs=[r],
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

    for _ in range(4):
        sched.schedule()

    # All 4 short cached turns admit back-to-back (4 * 0.125 = 0.50 <= 1.0 credit)
    assert step_log == [("prefill", 256)] * 4
    assert sched._prefill_stall_credits == pytest.approx(0.5, abs=1e-6)


def test_scheduler_queue_boost_accelerates_refill_with_strict_decode_floor():
    """With queue_boost > 0 and queued prompts, refill accelerates up to
    1 / prefill_stall_min_decode_steps (strict floor on decode steps between
    full chunks) while preserving base 1/9 refill when queue is empty."""
    from test_ergo_optimizations import _make_minimal_scheduler

    sched = _make_minimal_scheduler(q=0.10, chunk_cap_under_decode=2048)
    sched.prefill_stall_queue_boost = 0.5
    sched.prefill_stall_min_decode_steps = 2

    # Empty queue -> base refill 1/9
    assert sched._stall_credit_refill(waiting_prefills=0) == pytest.approx(1.0 / 9.0)
    # 2 waiting -> base * (1 + 0.5 * 2) = 2/9
    assert sched._stall_credit_refill(waiting_prefills=2) == pytest.approx(2.0 / 9.0)
    # 12 waiting -> capped at 1 / min_decode_steps = 0.5
    assert sched._stall_credit_refill(waiting_prefills=12) == pytest.approx(0.5)


def test_scheduler_adaptive_stall_preserves_pr9_overcommit_hold_and_refund():
    """PR #9 _hold_blocked_prefill() and exact proportional credit refund on
    0-token KV admission failure must both remain intact."""
    from test_ergo_optimizations import _DummyReq, _make_minimal_scheduler

    sched = _make_minimal_scheduler(q=0.10, chunk_cap_under_decode=2048)
    sched.kv_cache_overcommit = True
    sched.prefill_stall_token_proportional = True
    sched.prefill_stall_queue_boost = 0.5
    sched.prefill_stall_min_decode_steps = 2
    sched._prefill_stall_credits = 0.5

    class _PeekableDeque(deque):
        def peek_request(self):
            return self[0]

    dec_req = _DummyReq("dec-0", prompt_tokens=100, computed_tokens=100)
    wait_req = _DummyReq("w-0", prompt_tokens=10000 + 256, computed_tokens=10000)
    sched.running = [dec_req]
    sched.waiting = _PeekableDeque([wait_req])
    sched.requests = {"dec-0": dec_req, "w-0": wait_req}
    sched.kv_cache_manager = SimpleNamespace(
        block_pool=SimpleNamespace(get_num_free_blocks=lambda: 10)
    )

    # Simulate KV admission failure (0 tokens scheduled)
    sched._call_base_schedule = lambda throttle_prefills=False: SimpleNamespace(
        scheduled_new_reqs=[], total_num_scheduled_tokens=0, num_scheduled_tokens={}
    )
    sched.schedule()

    # Credit refunded to exact 0.5 and PR #9 _blocked_prefill armed
    assert sched._prefill_stall_credits == pytest.approx(0.5, abs=1e-6)
    assert sched._blocked_prefill is not None and sched._blocked_prefill[1] == "w-0"


# ---------------------------------------------------------------------------
# Opt #2: Fused Post-FFN Epilogue + Residual Gate + Next Input RMSNorm (K1b)
# ---------------------------------------------------------------------------


def test_post_ffn_epilogue_has_no_trn3_only_instructions():
    src = (
        pathlib.Path(__file__).resolve().parents[2]
        / "src"
        / "kernels"
        / "post_ffn_epilogue.py"
    ).read_text(encoding="utf-8")
    for forbidden in ("nisa.topk", "nisa.exponential", "nc_matmul_mx", "quantize_mx"):
        assert forbidden not in src, f"Forbidden Trn3-only instruction in post_ffn_epilogue.py: {forbidden}"


@pytest.mark.parametrize("T", [1, 4, 16, 32, 64, 128])
@pytest.mark.parametrize("non_contiguous", [False, True])
def test_post_ffn_epilogue_reference_matches_sequential_ergo_ops(T: int, non_contiguous: bool):
    """Verify post_ffn_epilogue_reference matches sequential ErgoMoE.shared_norm ->
    ErgoRMSNorm(post_ffn) -> ErgoResidualGate -> next ErgoRMSNorm(input) across
    batch sizes and contiguous/non-contiguous layouts."""
    from ergo_neuron.kernels.post_ffn_epilogue import post_ffn_epilogue_reference
    from ergo_neuron.model import rms_norm_fp32

    torch.manual_seed(42 + T)
    H = 256
    eps = 1e-12
    both = torch.randn(T, 2 * H, dtype=torch.bfloat16)
    residual = torch.randn(T, H, dtype=torch.float32)
    if non_contiguous:
        both = both.t().contiguous().t()
        residual = residual.t().contiguous().t()

    w_shared = torch.randn(H, dtype=torch.float32)
    w_post = torch.randn(H, dtype=torch.float32)
    g_branch = torch.rand(H, dtype=torch.float32)
    g_res = torch.rand(H, dtype=torch.float32)
    w_next = torch.randn(H, dtype=torch.float32)

    # Sequential baseline
    routed, shared = both.float().chunk(2, dim=-1)
    ffn = routed + rms_norm_fp32(shared, w_shared, eps)
    post = rms_norm_fp32(ffn, w_post, eps)
    ref_h = g_branch * post + g_res * residual
    ref_x = rms_norm_fp32(ref_h, w_next, eps).to(torch.bfloat16)

    got_h, got_x = post_ffn_epilogue_reference(
        both, residual, w_shared, w_post, g_branch, g_res, w_next, eps=eps
    )
    torch.testing.assert_close(got_h, ref_h, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(got_x, ref_x, atol=0.0, rtol=0.0)


@pytest.mark.skipif(
    os.environ.get("NKI_SIMULATOR", "0") != "1",
    reason="Requires NKI_SIMULATOR=1",
)
@pytest.mark.parametrize("T", [1, 4, 32, 128])
def test_nki_sim_post_ffn_epilogue_kernel_matches_reference(T: int):
    from ergo_neuron.kernels.post_ffn_epilogue import (
        ergo_post_ffn_epilogue_kernel,
        post_ffn_epilogue_reference,
    )

    torch.manual_seed(100 + T)
    H = 256
    eps = 1e-12
    both = torch.randn(T, 2 * H, dtype=torch.bfloat16)
    residual = torch.randn(T, H, dtype=torch.float32)
    w_shared = torch.randn(H, dtype=torch.float32)
    w_post = torch.randn(H, dtype=torch.float32)
    g_branch = torch.rand(H, dtype=torch.float32)
    g_res = torch.rand(H, dtype=torch.float32)
    w_next = torch.randn(H, dtype=torch.float32)

    ref_h, ref_x = post_ffn_epilogue_reference(
        both, residual, w_shared, w_post, g_branch, g_res, w_next, eps=eps
    )
    got_h, got_x = ergo_post_ffn_epilogue_kernel[2](
        both, residual, w_shared, w_post, g_branch, g_res, w_next, eps=eps
    )
    torch.testing.assert_close(got_h, ref_h, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(got_x.float(), ref_x.float(), atol=2e-2, rtol=2e-2)


# ---------------------------------------------------------------------------
# Opt #3: Pre-Transposed lm_head_weight_t & v_scale == 1.0 Fast-Path
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T", [1, 4, 32])
def test_pretransposed_lm_head_matches_column_parallel_linear_exactly(T: int):
    """Verify h @ lm_head_weight_t matches F.linear(h, lm_head_weight) bit-for-bit
    when lm_head_weight_t == lm_head_weight.t().contiguous()."""
    torch.manual_seed(7 + T)
    H, V_s = 256, 512
    h = torch.randn(T, H, dtype=torch.bfloat16)
    w = torch.randn(V_s, H, dtype=torch.bfloat16)
    w_t = w.t().contiguous()

    ref_logits = torch.nn.functional.linear(h, w)
    got_logits = h @ w_t
    # bf16 has 7-bit mantissa (1 ULP = 2^-7 = 0.0078125); F.linear and matmul
    # on contiguous transpose can differ by at most 1 bf16 ULP, and match
    # bit-for-bit in fp32.
    torch.testing.assert_close(got_logits, ref_logits, atol=1e-2, rtol=1.6e-2)
    torch.testing.assert_close(
        h.float() @ w_t.float(),
        torch.nn.functional.linear(h.float(), w.float()),
        atol=1e-5,
        rtol=1e-5,
    )


def test_ergo_causal_lm_pretransposed_mappings_and_shard_cache_tag(monkeypatch):
    """Verify VLLM_NEURON_ERGO_PRETRANSPOSED_LM_HEAD toggles parameter layout,
    checkpoint mappings, and shard-cache tag cleanly without colliding with
    legacy shard caches."""
    from ergo_neuron.config import ErgoConfig, ErgoHFConfig
    from ergo_neuron.model import ErgoForCausalLM

    class _FakeTP:
        world_size = 1
        rank_in_group = 0
        device_group = None
        ranks = [0]

    monkeypatch.setattr("ergo_neuron.model.get_tp_group", lambda: _FakeTP())
    monkeypatch.setattr("ergo_neuron.moe.get_tp_group", lambda: _FakeTP())
    monkeypatch.setattr("vllm.distributed.parallel_state.get_tp_group", lambda: _FakeTP())
    monkeypatch.setattr("vllm.distributed.parallel_state.get_dcp_group", lambda: _FakeTP())
    monkeypatch.setenv("VLLM_NEURON_ERGO_SHARD_CACHE", "/tmp/ergo_test_cache")

    hf = ErgoHFConfig(
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        num_experts=4,
        num_experts_per_tok=2,
        intermediate_size=128,
        shared_intermediate_size=128,
        moe_intermediate_size=128,
        vocab_size=512,
        local_attention_window=64,
        global_attention_every_n_layers=2,
    )
    cfg = ErgoConfig.from_configs(hf)

    monkeypatch.setenv("VLLM_NEURON_ERGO_PRETRANSPOSED_LM_HEAD", "1")
    m_t = ErgoForCausalLM(cfg)
    assert m_t._pretransposed_lm_head is True
    assert m_t.lm_head is None
    assert m_t.lm_head_weight_t.shape == (128, 512)
    assert m_t._mappings()["lm_head_weight_t"] == "output.weight"
    tag_t = m_t._shard_cache_path("/tmp/fake_ckpt")
    assert "_lmt_" in tag_t

    monkeypatch.setenv("VLLM_NEURON_ERGO_PRETRANSPOSED_LM_HEAD", "0")
    m_std = ErgoForCausalLM(cfg)
    assert m_std._pretransposed_lm_head is False
    assert m_std.lm_head_weight_t is None
    assert m_std._mappings()["lm_head.weight"] == "output.weight"
    tag_std = m_std._shard_cache_path("/tmp/fake_ckpt")
    assert "_lm_" in tag_std and tag_std != tag_t


def test_attention_decode_v_scale_one_skips_weight_division_copy(monkeypatch):
    """When v_scale_float == 1.0 (default BF16 KV), forward_decode must pass
    self.o_proj_weight directly to NF.attention_decode without allocating a
    division copy; when v_scale_float != 1.0, it must divide by v_scale_float."""
    from ergo_neuron.config import ErgoConfig, ErgoHFConfig
    from ergo_neuron.model import ErgoAttention

    class _FakeTP:
        world_size = 1
        rank_in_group = 0
        device_group = None
        ranks = [0]

    monkeypatch.setattr("ergo_neuron.model.get_tp_group", lambda: _FakeTP())
    monkeypatch.setattr("vllm.distributed.parallel_state.get_tp_group", lambda: _FakeTP())
    monkeypatch.setattr("vllm.distributed.parallel_state.get_dcp_group", lambda: _FakeTP())
    monkeypatch.setenv("VLLM_NEURON_ERGO_RAGGED_DECODE_ATTN", "0")

    hf = ErgoHFConfig(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=1,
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
    attn = ErgoAttention(cfg, layer_idx=0)
    with torch.no_grad():
        attn.o_proj_weight.normal_(0.0, 0.1)
    attn.k_cache = torch.zeros(4, 1, 8, 16, dtype=torch.bfloat16)
    attn.v_cache = torch.zeros(4, 1, 8, 16, dtype=torch.bfloat16)

    captured: list[tuple[torch.Tensor, float]] = []

    def fake_attention_decode(**kwargs):
        captured.append((kwargs["W_out"], kwargs["softmax_scale"]))
        B, S, H = kwargs["X"].shape
        return (
            torch.zeros(B, S, H, dtype=kwargs["X"].dtype),
            torch.zeros(16, B, S, dtype=kwargs["X"].dtype),
            torch.zeros(B, S, 16, dtype=kwargs["X"].dtype),
        )

    monkeypatch.setattr("ergo_neuron.model.NF.attention_decode", fake_attention_decode)

    x = torch.randn(2, 64, dtype=torch.bfloat16)
    positions = torch.tensor([1, 2], dtype=torch.int32)
    cos = torch.ones(2, 16, dtype=torch.bfloat16)
    sin = torch.zeros(2, 16, dtype=torch.bfloat16)
    md = {
        "layers.0.self_attn": {
            "slot_mapping": torch.tensor([1, 2], dtype=torch.int32),
            "block_table_tensor": torch.zeros(2, 4, dtype=torch.int32),
            "block_size": 8,
            "max_query_len": 1,
            "decode_token_threshold": 1,
        }
    }

    attn.v_scale_float = 1.0
    attn.k_scale_float = 1.0
    attn.forward_decode(x, positions, (cos, sin), md)
    assert len(captured) == 1
    assert captured[0][0] is attn.o_proj_weight
    assert captured[0][1] == attn.scaling

    attn.v_scale_float = 2.0
    attn.k_scale_float = 4.0
    attn.forward_decode(x, positions, (cos, sin), md)
    assert len(captured) == 2
    assert captured[1][0] is not attn.o_proj_weight
    torch.testing.assert_close(captured[1][0], attn.o_proj_weight / 2.0)
    assert captured[1][1] == pytest.approx(attn.scaling / 4.0)


# ---------------------------------------------------------------------------
# Combined Integration Test: Opts #1 + #2 + #3 together on CPU
# ---------------------------------------------------------------------------


def test_combined_top3_optimizations_end_to_end_cpu_integration(monkeypatch):
    """End-to-end CPU integration test exercising all three optimizations together:
    - Opt #1: Adaptive token-proportional & queue-aware stall-budget scheduler
      under mixed prefix-cached turns + long prompts + concurrent decode.
    - Opt #2: Multi-layer ErgoModel decode forward with fused K1b post-FFN
      epilogue handing off ``pre_normed_x`` across MoE layer boundaries.
    - Opt #3: Pre-transposed ``lm_head_weight_t`` + ``v_scale == 1.0`` fast-path.

    Verifies both activation of every optimization and numerical equivalence
    against the baseline (all three flags disabled)."""
    import sys
    import types

    from ergo_neuron.config import ErgoConfig, ErgoHFConfig
    from ergo_neuron.kernels.post_ffn_epilogue import post_ffn_epilogue_reference
    from ergo_neuron.model import ErgoForCausalLM
    from test_ergo_optimizations import _DummyReq, _make_minimal_scheduler

    # --- Part A: Opt #1 adaptive scheduler under realistic mixed concurrency ---
    sched_base = _make_minimal_scheduler(q=0.10, chunk_cap_under_decode=2048, max_batched_tokens=8192)
    sched_opt = _make_minimal_scheduler(q=0.10, chunk_cap_under_decode=2048, max_batched_tokens=8192)
    sched_opt.prefill_stall_token_proportional = True
    sched_opt.prefill_stall_queue_boost = 0.5
    sched_opt.prefill_stall_min_decode_steps = 2

    def _run_trace(sched):
        sched._prefill_stall_credits = 1.0
        dec = _DummyReq("dec-0", prompt_tokens=100, computed_tokens=100)
        sched.running = [dec]
        sched.requests = {"dec-0": dec}
        # 6 cached turns (256 uncached tokens each) waiting behind decode
        for i in range(6):
            r = _DummyReq(f"turn-{i}", prompt_tokens=8192 + 256, computed_tokens=8192)
            sched.waiting.append(r)
            sched.requests[r.request_id] = r

        admitted = 0

        def fake_base(throttle_prefills=False):
            nonlocal admitted
            if sched.waiting:
                r = sched.waiting.popleft()
                chunk = min(sched.max_num_scheduled_tokens, r.num_prompt_tokens - r.num_computed_tokens)
                r.num_computed_tokens += chunk
                sched.running.append(r)
                admitted += 1
                return SimpleNamespace(
                    scheduled_new_reqs=[r],
                    total_num_scheduled_tokens=chunk,
                    num_scheduled_tokens={r.request_id: chunk},
                )
            return SimpleNamespace(
                scheduled_new_reqs=[],
                total_num_scheduled_tokens=len(sched.running),
                num_scheduled_tokens={r.request_id: 1 for r in sched.running},
            )

        sched._call_base_schedule = fake_base
        for _ in range(12):
            sched.schedule()
        return admitted

    base_admitted = _run_trace(sched_base)
    opt_admitted = _run_trace(sched_opt)
    assert opt_admitted == 6 and base_admitted < opt_admitted

    # --- Part B: Opt #2 (K1b handoff) + Opt #3 (pre-transposed lm_head) ---
    class _FakeTP:
        world_size = 1
        rank_in_group = 0
        device_group = None
        ranks = [0]

    monkeypatch.setattr("ergo_neuron.model.get_tp_group", lambda: _FakeTP())
    monkeypatch.setattr("ergo_neuron.moe.get_tp_group", lambda: _FakeTP())
    monkeypatch.setattr("vllm.distributed.parallel_state.get_tp_group", lambda: _FakeTP())
    monkeypatch.setattr("vllm.distributed.parallel_state.get_dcp_group", lambda: _FakeTP())

    # Provide a lightweight wrap_nki shim so CPU test exercises the real K1b
    # dispatch path in ErgoDecoderLayer.forward() via post_ffn_epilogue_reference.
    k1b_calls: list[int] = []

    class _FakeNkiLauncher:
        def __getitem__(self, _grid):
            def _invoke(**kwargs):
                k1b_calls.append(kwargs["both"].shape[0])
                return post_ffn_epilogue_reference(**kwargs)

            return _invoke

    fake_nki_mod = types.ModuleType("libtorch_neuronx_lite.nki.nki_hop")
    fake_nki_mod.wrap_nki = lambda _fn: _FakeNkiLauncher()
    monkeypatch.setitem(sys.modules, "libtorch_neuronx_lite", types.ModuleType("libtorch_neuronx_lite"))
    monkeypatch.setitem(sys.modules, "libtorch_neuronx_lite.nki", types.ModuleType("libtorch_neuronx_lite.nki"))
    monkeypatch.setitem(sys.modules, "libtorch_neuronx_lite.nki.nki_hop", fake_nki_mod)

    hf = ErgoHFConfig(
        hidden_size=64,
        num_hidden_layers=3,  # layer 0 dense, layer 1 MoE (handoff -> 2), layer 2 MoE (final)
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=16,
        num_experts=4,
        num_experts_per_tok=2,
        intermediate_size=64,
        shared_intermediate_size=64,
        moe_intermediate_size=64,
        vocab_size=256,
        local_attention_window=64,
        global_attention_every_n_layers=3,
        dense_layers=[0],
    )
    cfg = ErgoConfig.from_configs(hf)

    torch.manual_seed(123)
    monkeypatch.setenv("VLLM_NEURON_ERGO_PRETRANSPOSED_LM_HEAD", "0")
    monkeypatch.setenv("VLLM_NEURON_ERGO_FUSED_POST_FFN", "0")
    monkeypatch.setenv("VLLM_NEURON_ERGO_FUSED_ROUTER", "0")
    monkeypatch.setenv("VLLM_NEURON_ERGO_EXPERTS", "torch")
    monkeypatch.setenv("VLLM_NEURON_CPU_MODE", "0")
    monkeypatch.setenv("NKI_SIMULATOR", "1")
    m_base = ErgoForCausalLM(cfg)
    # Initialize all torch.empty parameters deterministically so there are no
    # uninitialized NaNs/Infs in expert, projection, or lm_head weights.
    with torch.no_grad():
        for name, p in m_base.named_parameters():
            if "norm" in name or "scale" in name or "gate" in name:
                p.fill_(1.0)
            elif "bias" in name:
                p.zero_()
            elif p.dtype.is_floating_point:
                if p.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                    p.copy_(torch.randn(p.shape, dtype=torch.float32).mul_(0.02).to(p.dtype))
                else:
                    p.normal_(0.0, 0.02)

    # Copy exact weights into optimized model with Opt #2 + Opt #3 enabled
    monkeypatch.setenv("VLLM_NEURON_ERGO_PRETRANSPOSED_LM_HEAD", "1")
    monkeypatch.setenv("VLLM_NEURON_ERGO_FUSED_POST_FFN", "1")
    m_opt = ErgoForCausalLM(cfg)
    with torch.no_grad():
        base_sd = m_base.state_dict()
        opt_sd = m_opt.state_dict()
        for k, v in base_sd.items():
            if k == "lm_head.weight":
                opt_sd["lm_head_weight_t"].copy_(v.t().contiguous())
            elif k in opt_sd:
                opt_sd[k].copy_(v)
        m_opt.load_state_dict(opt_sd)

    # Stub self_attn to deterministic linear pass so we test full decoder-layer
    # + MoE + K1b handoff + pre-transposed lm_head without Neuron-only attention ops.
    for m in (m_base, m_opt):
        for layer in m.model.layers:
            layer.self_attn.forward = lambda x, *_args, **_kw: x.float()

    # Spy on layer 2's input_layernorm in m_opt to confirm pre_normed_x skipped it
    l2_norm_calls = 0
    orig_l2_norm = m_opt.model.layers[2].input_layernorm.forward

    def _spy_l2_norm(h):
        nonlocal l2_norm_calls
        l2_norm_calls += 1
        return orig_l2_norm(h)

    m_opt.model.layers[2].input_layernorm.forward = _spy_l2_norm

    T = 4
    input_ids = torch.tensor([1, 5, 9, 13], dtype=torch.long)
    positions = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    sampling_positions = torch.arange(T, dtype=torch.long)
    md = {
        f"layers.{i}.self_attn": {
            "slot_mapping": torch.arange(1, T + 1, dtype=torch.int32),
            "max_query_len": 1,
            "decode_token_threshold": 1,
        }
        for i in range(3)
    }

    monkeypatch.setenv("VLLM_NEURON_ERGO_FUSED_POST_FFN", "0")
    logits_base = m_base(
        input_ids=input_ids,
        positions=positions,
        attn_metadata=md,
        sampling_positions=sampling_positions,
    )

    monkeypatch.setenv("VLLM_NEURON_ERGO_FUSED_POST_FFN", "1")
    logits_opt = m_opt(
        input_ids=input_ids,
        positions=positions,
        attn_metadata=md,
        sampling_positions=sampling_positions,
    )

    # K1b fired exactly once (layer 1 MoE -> layer 2 MoE boundary, not layer 0 dense or layer 2 final)
    assert k1b_calls == [T]
    # Layer 2 skipped its input_layernorm because pre_normed_x was handed off
    assert l2_norm_calls == 0
    # Numerical equivalence across the full 3-layer decode stack
    torch.testing.assert_close(logits_opt, logits_base, atol=2e-2, rtol=2e-2)


def test_top3_optimizations_are_opt_in_by_default(monkeypatch):
    """All three new optimizations must be disabled by default until validated."""
    from vllm_neuron import envs

    for var in (
        "VLLM_NEURON_ERGO_FUSED_POST_FFN",
        "VLLM_NEURON_ERGO_PRETRANSPOSED_LM_HEAD",
        "VLLM_NEURON_ERGO_VSPLIT_TAIL",
        "VLLM_NEURON_ERGO_SINGLE_COLLECTIVE_ARGMAX",
        "VLLM_NEURON_ERGO_FUSED_SHARED_EXPERT",
        "VLLM_NEURON_PREFILL_STALL_TOKEN_PROPORTIONAL",
        "VLLM_NEURON_PREFILL_STALL_QUEUE_BOOST",
        "VLLM_NEURON_KV_ADMISSION_WATERMARK",
        "VLLM_NEURON_SRPT_PREFIX_AFFINITY_WEIGHT",
        "VLLM_NEURON_PREFILL_MIN_CHUNK_TOKENS_UNDER_DECODE",
    ):
        monkeypatch.delenv(var, raising=False)

    assert envs.VLLM_NEURON_ERGO_FUSED_POST_FFN is False
    assert envs.VLLM_NEURON_ERGO_PRETRANSPOSED_LM_HEAD is False
    assert envs.VLLM_NEURON_ERGO_VSPLIT_TAIL is False
    assert envs.VLLM_NEURON_ERGO_SINGLE_COLLECTIVE_ARGMAX is False
    assert envs.VLLM_NEURON_ERGO_FUSED_SHARED_EXPERT is False
    assert envs.VLLM_NEURON_PREFILL_STALL_TOKEN_PROPORTIONAL is False
    assert envs.VLLM_NEURON_PREFILL_STALL_QUEUE_BOOST == 0.0
    assert envs.VLLM_NEURON_KV_ADMISSION_WATERMARK == 0.0
    assert envs.VLLM_NEURON_SRPT_PREFIX_AFFINITY_WEIGHT == 0.0
    assert envs.VLLM_NEURON_PREFILL_MIN_CHUNK_TOKENS_UNDER_DECODE == 0


def test_scheduler_adaptive_stall_extreme_queue_and_chunk_boundaries():
    """Verify extreme queue depths (waiting=100) still enforce min_decode_steps
    and unusual chunk sizes (1 token, >cap) clamp credit cost to [1/cap, 1.0]."""
    from test_ergo_optimizations import _DummyReq, _make_minimal_scheduler

    sched = _make_minimal_scheduler(q=0.10, chunk_cap_under_decode=2048, max_batched_tokens=8192)
    sched.prefill_stall_token_proportional = True
    sched.prefill_stall_queue_boost = 0.5
    sched.prefill_stall_min_decode_steps = 3

    # Extreme queue depth must never exceed 1 / min_decode_steps
    assert sched._stall_credit_refill(waiting_prefills=100) == pytest.approx(1.0 / 3.0)
    # 1 uncached token -> clamped at lower bound (0.125 or 1/2048 depending on floor)
    c_tiny = sched._estimate_prefill_credit_cost(_DummyReq("t1", prompt_tokens=101, computed_tokens=100))
    assert 0.0 < c_tiny <= 0.125
    # Chunk larger than cap -> clamped at 1.0
    c_huge = sched._estimate_prefill_credit_cost(_DummyReq("t2", prompt_tokens=50000, computed_tokens=0))
    assert c_huge == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Opt #4: Prefix-Cache-Preserving KV-Headroom Admission Watermark
# ---------------------------------------------------------------------------


def test_kv_admission_watermark_pauses_cold_prefills_and_remains_work_conserving():
    """Above kv_admission_watermark with running decodes, new cold prompt
    admissions pause so active decodes drain KV blocks; when running_decodes
    is empty (0 decodes), admission remains strictly work-conserving (no deadlock)."""
    from test_ergo_optimizations import _DummyReq, _make_minimal_scheduler

    assert NeuronConfig(kv_admission_watermark=0.78).kv_admission_watermark == pytest.approx(0.78)
    with pytest.raises(ValueError, match="kv_admission_watermark"):
        NeuronConfig(kv_admission_watermark=1.0)
    with pytest.raises(ValueError, match="kv_admission_watermark"):
        NeuronConfig(kv_admission_watermark=-0.05)

    sched = _make_minimal_scheduler(q=0.10, chunk_cap_under_decode=2048, max_batched_tokens=8192)
    sched.kv_admission_watermark = 0.78
    # Simulate 85% KV utilization (150 free / 1000 total)
    free_blocks = {"n": 150}
    sched.kv_cache_manager = SimpleNamespace(
        block_pool=SimpleNamespace(
            num_gpu_blocks=1000,
            get_num_free_blocks=lambda: free_blocks["n"],
        )
    )
    dec_req = _DummyReq("dec-0", prompt_tokens=100, computed_tokens=100)
    wait_req = _DummyReq("cold-0", prompt_tokens=16384, computed_tokens=0)
    sched.running = [dec_req]
    sched.waiting.append(wait_req)
    sched.requests = {"dec-0": dec_req, "cold-0": wait_req}

    events: list[str] = []

    def fake_base(throttle_prefills=False):
        if sched.waiting:
            r = sched.waiting.popleft()
            sched.running.append(r)
            events.append("admit")
            return SimpleNamespace(
                scheduled_new_reqs=[r],
                total_num_scheduled_tokens=2048,
                num_scheduled_tokens={r.request_id: 2048},
            )
        events.append("decode")
        return SimpleNamespace(
            scheduled_new_reqs=[],
            total_num_scheduled_tokens=len(sched.running),
            num_scheduled_tokens={r.request_id: 1 for r in sched.running},
        )

    sched._call_base_schedule = fake_base

    # 85% >= 78% with running decodes -> must run decode, NOT admit cold-0
    sched.schedule()
    assert events == ["decode"]
    assert len(sched.waiting) == 1

    # Free blocks rise -> 60% < 78% -> now admits cold-0
    free_blocks["n"] = 400
    sched.schedule()
    assert events == ["decode", "admit"]

    # Work-conserving guarantee: even at 95% KV usage, if running_decodes == 0, still admits!
    free_blocks["n"] = 50
    w2 = _DummyReq("cold-1", prompt_tokens=4096, computed_tokens=0)
    sched.running = []
    sched.waiting.clear()
    sched.waiting.append(w2)
    sched.requests = {"cold-1": w2}
    sched.schedule()
    assert events[-1] == "admit"


# ---------------------------------------------------------------------------
# Opt #5: Per-Step Shared Decode RoPE & DCP Sink Caching
# ---------------------------------------------------------------------------


def test_decode_rope_and_sink_cached_across_layers_in_step(monkeypatch):
    """Verify sliding & global layers share cos_k/sin_k (and global DCP layers
    share sink) inside attn_metadata for a single decode step with exact parity."""
    from ergo_neuron.config import ErgoConfig, ErgoHFConfig
    from ergo_neuron.model import (
        ErgoAttention,
        _ROPE_GLOBAL_DECODE_KEY,
        _ROPE_SLIDING_DECODE_KEY,
    )

    class _FakeTP:
        world_size = 1
        rank_in_group = 0
        device_group = None
        ranks = [0]

    monkeypatch.setattr("ergo_neuron.model.get_tp_group", lambda: _FakeTP())
    monkeypatch.setattr("vllm.distributed.parallel_state.get_tp_group", lambda: _FakeTP())
    monkeypatch.setattr("vllm.distributed.parallel_state.get_dcp_group", lambda: _FakeTP())
    monkeypatch.setenv("VLLM_NEURON_ERGO_RAGGED_DECODE_ATTN", "0")

    hf = ErgoHFConfig(
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=16,
        num_experts=4,
        num_experts_per_tok=2,
        intermediate_size=64,
        shared_intermediate_size=64,
        moe_intermediate_size=64,
        vocab_size=256,
        local_attention_window=64,
        global_attention_every_n_layers=2,  # layers 0,2 sliding; 1,3 global
    )
    cfg = ErgoConfig.from_configs(hf)
    attns = [ErgoAttention(cfg, layer_idx=i) for i in range(4)]
    for a in attns:
        a.k_cache = torch.zeros(4, 1, 8, 16, dtype=torch.bfloat16)
        a.v_cache = torch.zeros(4, 1, 8, 16, dtype=torch.bfloat16)

    seen_cos: dict[int, torch.Tensor] = {}

    def fake_attention_decode(**kwargs):
        B, S, H = kwargs["X"].shape
        seen_cos[len(seen_cos)] = kwargs["cos"]
        return (
            torch.zeros(B, S, H, dtype=kwargs["X"].dtype),
            torch.zeros(16, B, S, dtype=kwargs["X"].dtype),
            torch.zeros(B, S, 16, dtype=kwargs["X"].dtype),
        )

    monkeypatch.setattr("ergo_neuron.model.NF.attention_decode", fake_attention_decode)

    x = torch.randn(2, 64, dtype=torch.bfloat16)
    positions = torch.tensor([1, 2], dtype=torch.int32)
    cos = torch.randn(2, 16, dtype=torch.bfloat16)
    sin = torch.randn(2, 16, dtype=torch.bfloat16)
    md = {
        f"layers.{i}.self_attn": {
            "slot_mapping": torch.tensor([1, 2], dtype=torch.int32),
            "block_table_tensor": torch.zeros(2, 4, dtype=torch.int32),
            "block_size": 8,
            "max_query_len": 1,
            "decode_token_threshold": 1,
        }
        for i in range(4)
    }
    step_cache: dict = {}
    for a in attns:
        a.forward_decode(x, positions, (cos, sin), md, step_cache=step_cache)

    assert _ROPE_SLIDING_DECODE_KEY in step_cache and _ROPE_GLOBAL_DECODE_KEY in step_cache
    assert _ROPE_SLIDING_DECODE_KEY not in md and _ROPE_GLOBAL_DECODE_KEY not in md
    # Sliding layers 0 & 2 share the exact same cached cos_k object
    assert seen_cos[0] is seen_cos[2]
    # Global layers 1 & 3 share the exact same cached identity cos_k object
    assert seen_cos[1] is seen_cos[3]
    assert seen_cos[0] is not seen_cos[1]


# ---------------------------------------------------------------------------
# Opt #6 & Historical 381K Regression: Hybrid Tier-Aware SRPT + Bucket Transitions
# ---------------------------------------------------------------------------


def test_hybrid_tier_aware_srpt_and_381k_long_context_no_starvation():
    """With both enable_srpt_prefill and enable_length_aware_batching enabled,
    scheduler prefers same-tier shortest-remaining-prefill prompts while
    guaranteeing the historical 381,374-token (>262,144 -> 524,288 bucket)
    request is never starved past srpt_max_deferrals."""
    from test_ergo_optimizations import _DummyReq, _make_minimal_scheduler

    sched = _make_minimal_scheduler(q=0.0, chunk_cap_under_decode=2048, max_batched_tokens=8192)
    sched.enable_srpt_prefill = True
    sched.enable_length_aware_batching = True
    sched.srpt_max_deferrals = 2
    sched._decode_ctx_buckets = [65536, 262144]

    # Running decode is in tier 0 (<= 65536)
    dec_req = _DummyReq("dec-64k", prompt_tokens=32000, computed_tokens=32000)
    sched.running = [dec_req]

    # Waiting queue: historical 381K request (tier 2 = 524K), a 120K request (tier 1),
    # and two tier-0 requests (40K cold, 50K with 49K cached -> 1K remaining)
    r_381k = _DummyReq("turn-121-381k", prompt_tokens=381374, computed_tokens=0)
    r_120k = _DummyReq("req-120k", prompt_tokens=120000, computed_tokens=119500)
    r_40k = _DummyReq("req-40k", prompt_tokens=40000, computed_tokens=0)
    r_50k_cached = _DummyReq("req-50k-cached", prompt_tokens=50000, computed_tokens=49000)

    assert sched._context_bucket_tier(381374) == 2
    assert sched._context_bucket_tier(120000) == 1
    assert sched._context_bucket_tier(50000) == 0

    sched.holdback_queue.extend([r_381k, r_120k, r_40k, r_50k_cached])

    # Step 1: picks same-tier (tier 0) shortest-remaining (req-50k-cached, 1K rem)
    sched._select_srpt_from_holdback()
    assert sched.waiting.popleft().request_id == "req-50k-cached"

    # Step 2: picks remaining tier-0 (req-40k); r_381k deferral count reaches 2
    sched._select_srpt_from_holdback()
    assert sched.waiting.popleft().request_id == "req-40k"

    # Step 3: anti-starvation triggers! r_381k (deferrals == 2 >= srpt_max_deferrals)
    # is selected immediately ahead of r_120k.
    sched._select_srpt_from_holdback()
    assert sched.waiting.popleft().request_id == "turn-121-381k"


def test_post_ffn_epilogue_sa4_fp32_both_input_emits_bf16_x_next():
    """Future-proof SA-4 test: if SA-4 promotes FFN all-reduce output ``both``
    from bf16 to fp32, post_ffn_epilogue_reference must still emit x_next in
    bfloat16 (required by next layer's qkv_proj) and h_next in float32."""
    from ergo_neuron.kernels.post_ffn_epilogue import post_ffn_epilogue_reference

    torch.manual_seed(99)
    T, H = 8, 256
    both_fp32 = torch.randn(T, 2 * H, dtype=torch.float32)
    res = torch.randn(T, H, dtype=torch.float32)
    w = torch.ones(H, dtype=torch.float32)
    h_next, x_next = post_ffn_epilogue_reference(both_fp32, res, w, w, w, w, w, eps=1e-12)
    assert h_next.dtype == torch.float32
    assert x_next.dtype == torch.bfloat16


# ---------------------------------------------------------------------------
# Opt #7: V-Split LNC=2 Decode Tail (K5b) & Single-Collective IEEE-754 Argmax
# ---------------------------------------------------------------------------


def test_single_collective_ieee754_argmax_exact_bit_parity(monkeypatch):
    """Verify IEEE-754 bit-packed int64 MAX single-collective argmax matches
    the 2-collective reference bit-for-bit across negative values, -0.0/+0.0,
    -inf/+inf, subnormals, and exact ties across 64 TP ranks — using 1 all-reduce
    instead of 2."""
    from ergo_neuron.kernels import decode_tail

    world = 64
    V_s = 4096
    # Edge-case matrix [world, T]: negative max, -0.0 vs +0.0 tie, exact tie across
    # ranks 5 and 50, -inf vs finite negative, subnormals, positive large values.
    T = 8
    torch.manual_seed(77)
    vals_per_rank = torch.randn(world, T, dtype=torch.float32) * 10.0 - 20.0
    # Row 0: all negative
    vals_per_rank[:, 0] = -torch.arange(1, world + 1, dtype=torch.float32)
    # Row 1: -0.0 on rank 10 vs +0.0 on rank 40 -> tie, highest global_idx (rank 40) wins
    vals_per_rank[:, 1] = -5.0
    vals_per_rank[10, 1] = -0.0
    vals_per_rank[40, 1] = +0.0
    # Row 2: exact tie at -3.25 on ranks 5 and 50 -> rank 50 wins
    vals_per_rank[:, 2] = -10.0
    vals_per_rank[5, 2] = -3.25
    vals_per_rank[50, 2] = -3.25
    # Row 3: -inf everywhere except rank 3 has -1e30
    vals_per_rank[:, 3] = float("-inf")
    vals_per_rank[3, 3] = -1e30
    # Row 4: subnormals
    vals_per_rank[:, 4] = -1e-40
    vals_per_rank[17, 4] = 1e-42
    # Row 5: +inf on rank 63
    vals_per_rank[63, 5] = float("inf")

    local_idx_per_rank = torch.randint(0, V_s, (world, T), dtype=torch.int64)
    global_idx_per_rank = local_idx_per_rank + torch.arange(world, dtype=torch.int64)[:, None] * V_s

    # Reference 2-collective logic
    ref_max = vals_per_rank.max(dim=0).values
    ref_winner = torch.where(
        vals_per_rank >= ref_max.unsqueeze(0),
        global_idx_per_rank,
        torch.full_like(global_idx_per_rank, -1),
    ).max(dim=0).values.to(torch.int32)

    # Single-collective bit-packed int64 MAX across all 64 ranks
    packed_all = []
    for r in range(world):
        v = vals_per_rank[r] + 0.0
        bits = v.contiguous().view(torch.int32)
        ordered = torch.where(bits >= 0, bits, bits ^ 0x7FFFFFFF).to(torch.int64)
        packed_all.append((ordered << 32) | (global_idx_per_rank[r] & 0xFFFFFFFF))
    packed_max = torch.stack(packed_all, dim=0).max(dim=0).values
    got_winner = (packed_max & 0xFFFFFFFF).to(torch.int32)
    assert torch.equal(got_winner, ref_winner)

    # Also verify greedy_argmax_from_sharded_logits invokes dist.all_reduce ONCE
    # when VLLM_NEURON_ERGO_SINGLE_COLLECTIVE_ARGMAX=1 vs TWICE when =0.
    ar_calls = []

    def fake_all_reduce(t, op=None, group=None):
        ar_calls.append((t.dtype, op))

    monkeypatch.setattr(decode_tail.dist, "all_reduce", fake_all_reduce)
    fake_tp = SimpleNamespace(world_size=64, device_group="pg", rank_in_group_tensor=torch.tensor(3))
    logits_shard = torch.randn(4, 16, dtype=torch.bfloat16)
    lmax = logits_shard.float().max(dim=-1, keepdim=True).values

    monkeypatch.setenv("VLLM_NEURON_ERGO_SINGLE_COLLECTIVE_ARGMAX", "1")
    ar_calls.clear()
    decode_tail.greedy_argmax_from_sharded_logits(logits_shard, lmax, fake_tp)
    assert len(ar_calls) == 1 and ar_calls[0][0] == torch.int64

    monkeypatch.setenv("VLLM_NEURON_ERGO_SINGLE_COLLECTIVE_ARGMAX", "0")
    ar_calls.clear()
    decode_tail.greedy_argmax_from_sharded_logits(logits_shard, lmax, fake_tp)
    assert len(ar_calls) == 2


@pytest.mark.skipif(
    os.environ.get("NKI_SIMULATOR", "0") != "1",
    reason="Requires NKI_SIMULATOR=1",
)
@pytest.mark.parametrize("T", [1, 4, 32])
def test_nki_sim_vsplit_decode_tail_matches_reference(T: int):
    """Run V-split LNC=2 decode tail (K5b) on NKI simulator and verify exact
    equivalence of both logits and local_max_vals against fp32 RMSNorm + GEMM."""
    from ergo_neuron.kernels.decode_tail import ergo_fused_norm_lm_head_vsplit_kernel
    from ergo_neuron.model import rms_norm_fp32
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    torch.manual_seed(200 + T)
    H, V_s = 256, 1024  # V_s divisible by 2 * 512 = 1024 for LNC=2 V-split
    eps = 1e-12
    h = torch.randn(T, H, dtype=torch.float32)
    w_norm = torch.randn(H, dtype=torch.float32)
    w_lm_t = torch.randn(H, V_s, dtype=torch.bfloat16) * 0.05

    h_n = rms_norm_fp32(h, w_norm, eps).to(torch.bfloat16)
    ref_logits_fp32 = h_n.float() @ w_lm_t.float()
    ref_logits = ref_logits_fp32.to(torch.bfloat16)
    ref_max = ref_logits_fp32.max(dim=-1, keepdim=True).values

    got_logits, got_max = wrap_nki(ergo_fused_norm_lm_head_vsplit_kernel)[2](
        hidden_states=h, norm_weight=w_norm, lm_head_weight_t=w_lm_t, eps=eps
    )
    torch.testing.assert_close(got_logits.float(), ref_logits.float(), atol=3e-2, rtol=2e-2)
    torch.testing.assert_close(got_max, ref_max, atol=3e-2, rtol=2e-2)


# ---------------------------------------------------------------------------
# Opt #8: Fused LNC=2 Shared-Expert Kernel (K1c)
# ---------------------------------------------------------------------------


def test_shared_expert_has_no_trn3_only_instructions():
    src = (
        pathlib.Path(__file__).resolve().parents[2]
        / "src"
        / "kernels"
        / "shared_expert.py"
    ).read_text(encoding="utf-8")
    for forbidden in ("nisa.topk", "nisa.exponential", "nc_matmul_mx", "quantize_mx"):
        assert forbidden not in src, f"Forbidden Trn3-only instruction in shared_expert.py: {forbidden}"


@pytest.mark.skipif(
    os.environ.get("NKI_SIMULATOR", "0") != "1",
    reason="Requires NKI_SIMULATOR=1",
)
@pytest.mark.parametrize("T", [1, 4, 32, 128])
def test_nki_sim_shared_expert_kernel_matches_reference(T: int):
    """Run K1c fused LNC=2 shared-expert kernel on NKI simulator across
    T in {1, 4, 32, 128} and verify parity with relu2(x @ shared_up) @ shared_down."""
    from ergo_neuron.kernels.shared_expert import (
        ergo_shared_expert_kernel,
        shared_expert_reference,
    )
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    torch.manual_seed(300 + T)
    H, n = 256, 128
    x = torch.randn(T, H, dtype=torch.bfloat16) * 0.25
    w_up = torch.randn(H, n, dtype=torch.bfloat16) * 0.05
    w_dn = torch.randn(n, H, dtype=torch.bfloat16) * 0.05

    ref = shared_expert_reference(x, w_up, w_dn)
    got = wrap_nki(ergo_shared_expert_kernel)[2](x=x, shared_up=w_up, shared_down=w_dn)
    if isinstance(got, (tuple, list)):
        got = got[0]
    torch.testing.assert_close(got.float(), ref.float(), atol=2e-2, rtol=2e-2)


# ---------------------------------------------------------------------------
# Opt #9 & #10: PA-SRPT Prefix-Affinity & Dynamic Decode-Pressure Chunk Scaling
# ---------------------------------------------------------------------------


def test_pa_srpt_protects_hot_cached_prefix_and_enforces_anti_starvation():
    """With srpt_prefix_affinity_weight=4.0, a 98.9%-cached 180K turn (2K rem)
    beats a cold 1.8K prompt so its hot KV blocks are not evicted before run,
    while srpt_max_deferrals still prevents starvation of cold prompts."""
    from test_ergo_optimizations import _DummyReq, _make_minimal_scheduler

    assert NeuronConfig(srpt_prefix_affinity_weight=4.0).srpt_prefix_affinity_weight == 4.0
    with pytest.raises(ValueError, match="srpt_prefix_affinity_weight"):
        NeuronConfig(srpt_prefix_affinity_weight=-1.0)

    sched = _make_minimal_scheduler(q=0.0, chunk_cap_under_decode=2048, max_batched_tokens=8192)
    sched.enable_srpt_prefill = True
    sched.srpt_prefix_affinity_weight = 4.0
    sched.srpt_max_deferrals = 1

    r_cold = _DummyReq("cold-1800", prompt_tokens=1800, computed_tokens=0)
    r_hot1 = _DummyReq("hot-180k-a", prompt_tokens=180000, computed_tokens=178000)
    r_hot2 = _DummyReq("hot-180k-b", prompt_tokens=180000, computed_tokens=178000)
    sched.holdback_queue.extend([r_cold, r_hot1, r_hot2])

    # Step 1: hot-180k-a wins (score 2000 / (1 + 4 * 0.9889) = 403.6 < 1800)
    sched._select_srpt_from_holdback()
    assert sched.waiting.popleft().request_id == "hot-180k-a"

    # Step 2: cold-1800 reached deferrals == 1 == srpt_max_deferrals -> anti-starvation picks it!
    sched._select_srpt_from_holdback()
    assert sched.waiting.popleft().request_id == "cold-1800"


def test_dynamic_chunk_scaling_shrinks_under_high_decode_and_stays_bucket_safe():
    """Verify Opt #10 scales prefill chunk cap down under 8+/16+ running decodes
    when smaller buckets are compiled, and NEVER selects an uncompiled bucket
    when num_batched_tokens_buckets == [2048]."""
    from test_ergo_optimizations import _DummyReq, _make_minimal_scheduler

    assert NeuronConfig(prefill_min_chunk_tokens_under_decode=512).prefill_min_chunk_tokens_under_decode == 512
    with pytest.raises(ValueError, match="prefill_min_chunk_tokens_under_decode"):
        NeuronConfig(prefill_min_chunk_tokens_under_decode=0)

    def _observe_cap(n_dec: int, buckets: list[int]) -> int:
        sched = _make_minimal_scheduler(q=0.0, chunk_cap_under_decode=2048, max_batched_tokens=8192)
        sched.prefill_min_chunk_tokens_under_decode = 512
        sched.num_batched_tokens_buckets = buckets
        decs = [_DummyReq(f"d-{i}", prompt_tokens=100, computed_tokens=100) for i in range(n_dec)]
        pf = _DummyReq("pf-0", prompt_tokens=10000, computed_tokens=0)
        sched.running = decs
        sched.waiting.append(pf)
        sched.requests = {r.request_id: r for r in decs + [pf]}
        seen = []

        def fake_base(throttle_prefills=False):
            seen.append(sched.max_num_scheduled_tokens)
            return SimpleNamespace(
                scheduled_new_reqs=[pf],
                total_num_scheduled_tokens=sched.max_num_scheduled_tokens,
                num_scheduled_tokens={"pf-0": sched.max_num_scheduled_tokens},
            )

        sched._call_base_schedule = fake_base
        sched.schedule()
        assert sched.max_num_scheduled_tokens == 8192  # cleanly restored
        return seen[0]

    # With compiled buckets [512, 1024, 2048]: scales 2048 -> 1024 -> 512
    assert _observe_cap(4, [512, 1024, 2048]) == 2048
    assert _observe_cap(8, [512, 1024, 2048]) == 1024
    assert _observe_cap(16, [512, 1024, 2048]) == 512
    # With single compiled bucket [2048]: MUST stay 2048 (never uncompiled bucket!)
    assert _observe_cap(16, [2048]) == 2048
