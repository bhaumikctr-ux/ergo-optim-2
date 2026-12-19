# SPDX-License-Identifier: Apache-2.0
"""KV-replica process group (Opt 5) post-META initialization lifecycle tests.

Verifies the intended lifecycle:
1. Model construction under ``torch.device("meta")`` creates NO process groups
   and leaves ``ErgoAttention.kv_replica_group`` as ``None``.
2. Post-META ``model.initialize_runtime_process_groups()`` runs outside the
   meta context, creates the shared stride-1 KV-replica group once, distributes
   it to all eligible attention layers, and is idempotent.
3. ``forward_prefill()`` consumes the preinitialized group without creating any
   process group or reading sysfs, raises explicitly if initialization was
   skipped on an eligible layer, and traces fullgraph under TorchDynamo.
4. Communication compatibility (DCP reuse, sliding vs global layers, disabled
   knob, ``num_kv_replicas == 1``, mesh/partition, ``rank_in_group_tensor``,
   and Trn2 LNC=2 group-shape validation) is preserved.

No Neuron hardware: TP/DCP groups are fakes and process-group creation is mocked.
"""

from __future__ import annotations

import builtins
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

import ergo_neuron.model as ergo_model
import ergo_neuron.prefill_comm as prefill_comm
from ergo_neuron.config import ErgoConfig
from vllm_neuron import envs

# Small shapes: TP=8, 8 Q heads, 2 KV heads -> num_kv_replicas = 4.
TP, NQ, NKV, HEAD_DIM, HIDDEN = 8, 8, 2, 16, 64
REPS = TP // NKV
TP_RANK = 5  # -> KV-replica cell [4, 5, 6, 7], rank_in_group 1


class FakeGroup:
    def __init__(self, ranks, rank_in_group, rank_tensor=True):
        self.ranks = list(ranks)
        self.world_size = len(self.ranks)
        self.rank_in_group = rank_in_group
        self.local_rank = rank_in_group
        self.device_group = None
        if rank_tensor:
            self.rank_in_group_tensor = torch.tensor([rank_in_group], dtype=torch.int32)

    def all_gather(self, x, dim=0):  # single-process stand-in for the collective
        return torch.cat([x] * self.world_size, dim=dim)


class _Stop(Exception):
    pass


def _config(num_layers=4):
    return ErgoConfig(
        vocab_size=128,
        hidden_size=HIDDEN,
        num_hidden_layers=num_layers,
        num_attention_heads=NQ,
        num_key_value_heads=NKV,
        head_dim=HEAD_DIM,
        global_attention_every_n_layers=4,  # layers 0-2 sliding, 3 global
    )


class _LightweightLayer(nn.Module):
    def __init__(self, config: ErgoConfig, layer_idx: int):
        super().__init__()
        self.self_attn = ergo_model.ErgoAttention(config, layer_idx)


class _LightweightErgoModel(nn.Module):
    """Minimal ErgoModel-shaped wrapper using real ErgoAttention layers and the
    real ``ErgoModel.initialize_runtime_process_groups`` implementation."""

    def __init__(self, config: ErgoConfig):
        super().__init__()
        self.layers = nn.ModuleList(
            [_LightweightLayer(config, i) for i in range(config.num_hidden_layers)]
        )

    initialize_runtime_process_groups = ergo_model.ErgoModel.initialize_runtime_process_groups


def _build_model_under_meta(num_layers=4):
    """Build ErgoAttention layers inside ``torch.device('meta')`` as
    ``NeuronModelRunner.load_model()`` does."""
    cfg = _config(num_layers)
    with torch.device("meta"):
        model = _LightweightErgoModel(cfg)
    return model


@pytest.fixture
def dist(monkeypatch):
    """Fake TP/DCP groups and a recording process-group factory."""
    tp = FakeGroup(range(TP), TP_RANK)
    state = SimpleNamespace(tp=tp, dcp=FakeGroup([TP_RANK], 0), created=[])

    def fake_init_model_parallel_group(
        group_ranks, local_rank, backend, group_name=None, mesh=None, **kw
    ):
        probe_device = torch.empty(1).device
        state.created.append(
            dict(
                group_ranks=group_ranks,
                group_name=group_name,
                mesh=mesh,
                compiling=torch.compiler.is_compiling(),
                default_device_type=probe_device.type,
            )
        )
        cell = next(c for c in group_ranks if TP_RANK in c)
        return FakeGroup(cell, cell.index(TP_RANK), rank_tensor=False)

    import vllm.distributed.parallel_state as vllm_ps

    monkeypatch.setattr(ergo_model, "get_tp_group", lambda: state.tp)
    monkeypatch.setattr(vllm_ps, "get_dcp_group", lambda: state.dcp)
    monkeypatch.setattr(
        prefill_comm, "init_model_parallel_group", fake_init_model_parallel_group
    )
    monkeypatch.setattr(prefill_comm, "_KV_REPLICA_GROUPS", {})
    monkeypatch.setattr(envs, "get_dist_backend", lambda: "gloo", raising=False)
    monkeypatch.setattr(envs, "VLLM_NEURON_ERGO_KV_GROUP_PREFILL", True, raising=False)
    return state


@pytest.fixture
def no_group_creation_or_sysfs(monkeypatch):
    """Inside the returned context, any PG creation or sysfs open fails the test."""
    import vllm_neuron.utils.hardware_config as hw

    real_open = builtins.open

    def boom(*a, **k):
        raise AssertionError("process-group creation / sysfs read inside forward")

    def guarded_open(file, *a, **k):
        if isinstance(file, str) and file.startswith("/sys/"):
            raise AssertionError(f"sysfs read inside forward: {file}")
        return real_open(file, *a, **k)

    def guard():
        m = pytest.MonkeyPatch()
        m.setattr(prefill_comm, "init_model_parallel_group", boom)
        m.setattr(prefill_comm, "get_kv_replica_group", boom)
        m.setattr(hw, "get_instance_family", boom)
        m.setattr(builtins, "open", guarded_open)
        return m

    return guard


def _prefill_inputs(tokens=512):
    h = torch.randn(tokens, HIDDEN)
    cos, sin = torch.ones(tokens, HEAD_DIM), torch.zeros(tokens, HEAD_DIM)
    return h, (cos, sin)


# --- 1. META construction -------------------------------------------------------


def test_meta_construction_creates_no_kv_replica_group(dist):
    model = _build_model_under_meta(num_layers=4)

    assert dist.created == [], "no process-group factory call during meta construction"
    for layer in model.layers:
        assert layer.self_attn.kv_replica_group is None
        assert layer.self_attn.qkv_proj_weight.device.type == "meta"


# --- 2. Post-META initialization ------------------------------------------------


def test_post_meta_init_creates_once_on_real_device_and_is_idempotent(dist):
    model = _build_model_under_meta(num_layers=4)
    assert dist.created == []

    # Post-META initialization hook (invoked by NeuronModelRunner.load_model)
    model.initialize_runtime_process_groups()

    assert len(dist.created) == 1, "one shared group for all eligible layers"
    call = dist.created[0]
    assert call["compiling"] is False
    assert call["default_device_type"] != "meta", "must run outside meta context"
    assert call["group_ranks"] == [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert call["mesh"] == call["group_ranks"]
    assert call["group_name"] == f"ergo_kv_replica_{REPS}"

    groups = {id(layer.self_attn.kv_replica_group) for layer in model.layers}
    assert len(groups) == 1 and model.layers[0].self_attn.kv_replica_group is not None
    shared = model.layers[0].self_attn.kv_replica_group

    # Idempotent: repeated calls do not create duplicate groups.
    model.initialize_runtime_process_groups()
    assert len(dist.created) == 1
    assert all(layer.self_attn.kv_replica_group is shared for layer in model.layers)

    # Another model instance reuses the _KV_REPLICA_GROUPS cache.
    model2 = _build_model_under_meta(num_layers=4)
    model2.initialize_runtime_process_groups()
    assert len(dist.created) == 1
    assert all(layer.self_attn.kv_replica_group is shared for layer in model2.layers)


def test_kv_replica_group_rank_tensor_semantics(dist):
    model = _build_model_under_meta(num_layers=1)
    model.initialize_runtime_process_groups()
    g = model.layers[0].self_attn.kv_replica_group
    tp_t = dist.tp.rank_in_group_tensor
    assert g.rank_in_group == 1
    assert g.rank_in_group_tensor.dtype == tp_t.dtype == torch.int32
    assert g.rank_in_group_tensor.device == tp_t.device
    assert g.rank_in_group_tensor.device.type != "meta"
    assert g.rank_in_group_tensor.tolist() == [1]


def test_creating_the_group_inside_a_trace_fails_loudly(dist, monkeypatch):
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    with pytest.raises(RuntimeError, match="not created before tracing"):
        prefill_comm.get_kv_replica_group(dist.tp, REPS)
    assert dist.created == []


# --- 3. Forward execution -------------------------------------------------------


def test_forward_prefill_uses_preinitialized_group(
    dist, no_group_creation_or_sysfs, monkeypatch
):
    model = _build_model_under_meta(num_layers=1)
    model.initialize_runtime_process_groups()
    attn = model.layers[0].self_attn
    seen = {}

    def record(hidden_states, cos, sin, kv_group):
        seen["group"] = kv_group
        raise _Stop

    monkeypatch.setattr(attn, "_project_qkv_kv_group_prefill", record)
    h, pe = _prefill_inputs(512)
    md = {attn.layer_name: {"block_size": 32, "slot_mapping": torch.zeros(512, dtype=torch.int64)}}

    guard = no_group_creation_or_sysfs()
    try:
        with pytest.raises(_Stop):
            attn.forward_prefill(h, pe, md)
    finally:
        guard.undo()
    assert seen["group"] is attn.kv_replica_group
    assert len(dist.created) == 1


def test_forward_prefill_raises_if_runtime_groups_not_initialized(
    dist, no_group_creation_or_sysfs
):
    model = _build_model_under_meta(num_layers=1)
    attn = model.layers[0].self_attn
    assert attn.kv_replica_group is None
    h, pe = _prefill_inputs(512)
    md = {attn.layer_name: {"block_size": 32, "slot_mapping": torch.zeros(512, dtype=torch.int64)}}

    guard = no_group_creation_or_sysfs()
    try:
        with pytest.raises(RuntimeError, match="initialize_runtime_process_groups"):
            attn.forward_prefill(h, pe, md)
    finally:
        guard.undo()
    assert dist.created == []


@pytest.mark.skipif(not torch._dynamo.is_dynamo_supported(), reason="TorchDynamo unsupported")
def test_kv_group_projection_traces_fullgraph_with_preinitialized_group(
    dist, no_group_creation_or_sysfs, monkeypatch
):
    cfg = _config(1)
    attn = ergo_model.ErgoAttention(cfg, 0)
    attn.initialize_kv_replica_group()
    with torch.no_grad():
        attn.qkv_proj_weight.normal_()
    h, (cos, sin) = _prefill_inputs(512)
    group = attn.kv_replica_group

    # In VLLM_NEURON_CPU_MODE, vllm_neuron patches current_accelerator() to
    # return cpu while PrivateUse1 is renamed to neuron, which makes PyTorch's
    # Dynamo guard builder raise "cpu doesn't match the current accelerator neuron".
    if envs.VLLM_NEURON_CPU_MODE:
        monkeypatch.setattr(
            torch.accelerator,
            "current_accelerator",
            lambda check_available=False: None,
        )

    torch._dynamo.reset()
    compiled = torch.compile(
        lambda x, c, s: attn._project_qkv_kv_group_prefill(x, c, s, group),
        backend="eager",
        fullgraph=True,  # any untraceable builtin (e.g. open) would raise here
    )
    guard = no_group_creation_or_sysfs()
    try:
        q, k, v = compiled(h, cos, sin)
    finally:
        guard.undo()
    q_ref, k_ref, v_ref = attn._project_qkv_kv_group_prefill(h, cos, sin, group)
    torch.testing.assert_close(q, q_ref)
    torch.testing.assert_close(k, k_ref)
    torch.testing.assert_close(v, v_ref)
    assert len(dist.created) == 1


# --- 4. Communication compatibility ---------------------------------------------


def test_dcp_group_reuse_path_is_kept(dist):
    dcp = FakeGroup([4, 5, 6, 7], 1)
    assert prefill_comm.get_kv_replica_group(dist.tp, REPS, dcp_group=dcp) is dcp
    assert dist.created == []


def test_with_dcp_global_layers_skip_and_sliding_layers_share_one_group(dist):
    dist.dcp = FakeGroup([4, 5, 6, 7], 1)  # DCP=4 on global layers
    model = _build_model_under_meta(num_layers=4)
    assert dist.created == []

    model.initialize_runtime_process_groups()

    assert model.layers[3].self_attn.dcp_size == 4
    assert model.layers[3].self_attn.kv_replica_group is None
    sliding = [layer.self_attn.kv_replica_group for layer in model.layers[:3]]
    assert sliding[0] is not None and all(g is sliding[0] for g in sliding)
    assert len(dist.created) == 1


def test_disabled_kv_group_prefill_creates_no_group_and_uses_qkv_proj(
    dist, no_group_creation_or_sysfs, monkeypatch
):
    monkeypatch.setattr(envs, "VLLM_NEURON_ERGO_KV_GROUP_PREFILL", False, raising=False)
    model = _build_model_under_meta(num_layers=1)
    model.initialize_runtime_process_groups()
    attn = model.layers[0].self_attn
    assert attn.kv_replica_group is None and dist.created == []

    calls = {}

    def fake_qkv_proj(**kw):
        calls["qkv_proj"] = True
        raise _Stop

    monkeypatch.setattr(ergo_model.NF, "qkv_proj", fake_qkv_proj)
    monkeypatch.setattr(
        attn,
        "_project_qkv_kv_group_prefill",
        lambda *a, **k: pytest.fail("KV-group path used while disabled"),
    )
    h, pe = _prefill_inputs(512)
    md = {attn.layer_name: {"block_size": 32, "slot_mapping": torch.zeros(512, dtype=torch.int64)}}
    guard = no_group_creation_or_sysfs()
    try:
        with pytest.raises(_Stop):
            attn.forward_prefill(h, pe, md)
    finally:
        guard.undo()
    assert calls == {"qkv_proj": True}


def test_no_replica_group_when_not_needed(dist):
    # num_kv_replicas == 1 (as many KV heads as TP ranks): nothing to create.
    dist.tp = FakeGroup(range(NKV), 1)
    model = _build_model_under_meta(num_layers=1)
    model.initialize_runtime_process_groups()
    attn = model.layers[0].self_attn
    assert attn.num_kv_replicas == 1 and attn.kv_replica_group is None
    assert dist.created == []


def test_trn2_group_shape_check_runs_post_meta_and_preserves_tp64_topology(
    dist, monkeypatch
):
    """Real init_model_parallel_group: Trn2 LNC=2 shape check runs post-meta."""
    import vllm_neuron.parallel.neuron_parallel_state as nps
    import vllm_neuron.utils.hardware_config as hw

    checked = []
    real_check = nps._check_group_shapes

    def spy_check(group_ranks, group_name):
        checked.append(
            (group_ranks, group_name, torch.compiler.is_compiling(), torch.empty(1).device.type)
        )
        return real_check(group_ranks, group_name)

    class FakeCoordinator(FakeGroup):
        def __init__(self, group_ranks, local_rank, **kw):
            cell = next(c for c in group_ranks if TP_RANK in c)
            super().__init__(cell, cell.index(TP_RANK), rank_tensor=False)

    monkeypatch.setattr(prefill_comm, "init_model_parallel_group", nps.init_model_parallel_group)
    monkeypatch.setattr(nps, "_check_group_shapes", spy_check)
    monkeypatch.setattr(nps, "NeuronGroupCoordinator", FakeCoordinator)
    monkeypatch.setattr(envs, "VLLM_NEURON_CPU_MODE", False, raising=False)
    family_reads = []
    monkeypatch.setattr(hw, "get_instance_family", lambda: family_reads.append(1) or "trn2")
    monkeypatch.setattr(hw, "get_logical_nc_config", lambda: 2)

    model = _build_model_under_meta(num_layers=4)
    assert checked == [] and family_reads == []

    model.initialize_runtime_process_groups()

    assert len(checked) == 1
    group_ranks, name, compiling, dev_type = checked[0]
    assert group_ranks == [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert name == f"ergo_kv_replica_{REPS}"
    assert compiling is False and dev_type != "meta"
    assert family_reads == [1]
    assert all(nps._trn2_group_shape_is_supported(sorted(c), lnc=2) for c in group_ranks)
    shared = model.layers[0].self_attn.kv_replica_group
    assert all(layer.self_attn.kv_replica_group is shared for layer in model.layers)

    # Validated TP=64, 8 KV heads -> 8 contiguous stride-1 cells of 8 ranks.
    cells_64 = [list(range(i, i + 8)) for i in range(0, 64, 8)]
    assert len(cells_64) == 8
    assert all(nps._trn2_group_shape_is_supported(c, lnc=2) for c in cells_64)
