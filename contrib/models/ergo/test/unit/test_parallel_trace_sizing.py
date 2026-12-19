# SPDX-License-Identifier: Apache-2.0
"""Regression tests for NeuronWorker parallel_trace lane sizing (TP64 oversubscription fix)."""

from __future__ import annotations

import os
import sys
import types
from types import SimpleNamespace

import pytest

from vllm_neuron import envs
from vllm_neuron.vllm.worker.neuron_worker import NeuronWorker


def _make_worker(*, local_world_size: int = 64, dp_local: int = 1, rank: int = 0):
    worker = object.__new__(NeuronWorker)
    worker.rank = rank
    worker.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            local_world_size=local_world_size,
            data_parallel_size_local=dp_local,
        )
    )
    return worker


@pytest.fixture
def fake_parallel_trace(monkeypatch):
    calls: list[dict] = []

    def _pt(*, jobs, parent_rank=0, native_compile_only=False):
        calls.append(
            {
                "num_jobs": len(jobs),
                "parent_rank": parent_rank,
                "native_compile_only": native_compile_only,
                "LOCAL_WORLD_SIZE": os.environ.get("LOCAL_WORLD_SIZE"),
                "NEURON_LIBTORCH_PARALLEL_TRACE_WORKERS": os.environ.get(
                    "NEURON_LIBTORCH_PARALLEL_TRACE_WORKERS"
                ),
            }
        )

    mod = types.ModuleType("libtorch_neuronx_lite.compile.parallel_trace")
    mod.parallel_trace = _pt
    monkeypatch.setitem(sys.modules, "libtorch_neuronx_lite.compile.parallel_trace", mod)
    monkeypatch.setattr(envs, "VLLM_NEURON_DISABLE_PARALLEL_TRACE", False, raising=False)
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
    monkeypatch.delenv("NEURON_LIBTORCH_PARALLEL_TRACE_WORKERS", raising=False)
    monkeypatch.delenv("NEURON_COMPILE_SERVICE_SOCKET", raising=False)
    return calls


def test_tp64_on_192_vcpus_caps_lanes_to_3_per_worker(fake_parallel_trace, monkeypatch):
    monkeypatch.setattr(os, "cpu_count", lambda: 192)
    # Windows lacks os.getuid; stub if absent so the native socket path works cross-platform.
    if not hasattr(os, "getuid"):
        monkeypatch.setattr(os, "getuid", lambda: 1000, raising=False)
    worker = _make_worker(local_world_size=64, dp_local=1, rank=0)
    jobs = [(lambda **kw: None, {}) for _ in range(13)]

    ran = worker._run_parallel_trace_jobs(jobs, native_compile_only=True)

    assert ran is True
    assert len(fake_parallel_trace) == 1
    call = fake_parallel_trace[0]
    assert call["num_jobs"] == 13
    assert call["LOCAL_WORLD_SIZE"] == "64"
    assert call["NEURON_LIBTORCH_PARALLEL_TRACE_WORKERS"] == "3"


def test_multi_dp_local_ranks_counted_in_host_budget(fake_parallel_trace, monkeypatch):
    monkeypatch.setattr(os, "cpu_count", lambda: 192)
    if not hasattr(os, "getuid"):
        monkeypatch.setattr(os, "getuid", lambda: 1000, raising=False)
    worker = _make_worker(local_world_size=8, dp_local=2, rank=3)
    jobs = [(lambda **kw: None, {}) for _ in range(13)]

    ran = worker._run_parallel_trace_jobs(jobs, native_compile_only=True)

    assert ran is True
    assert fake_parallel_trace[0]["LOCAL_WORLD_SIZE"] == "16"
    assert fake_parallel_trace[0]["NEURON_LIBTORCH_PARALLEL_TRACE_WORKERS"] == "12"


def test_explicit_parallel_trace_workers_pin_is_preserved(fake_parallel_trace, monkeypatch):
    monkeypatch.setattr(os, "cpu_count", lambda: 192)
    if not hasattr(os, "getuid"):
        monkeypatch.setattr(os, "getuid", lambda: 1000, raising=False)
    monkeypatch.setenv("NEURON_LIBTORCH_PARALLEL_TRACE_WORKERS", "2")
    worker = _make_worker(local_world_size=64, dp_local=1, rank=0)
    jobs = [(lambda **kw: None, {}) for _ in range(13)]

    ran = worker._run_parallel_trace_jobs(jobs, native_compile_only=True)

    assert ran is True
    assert fake_parallel_trace[0]["LOCAL_WORLD_SIZE"] == "64"
    assert fake_parallel_trace[0]["NEURON_LIBTORCH_PARALLEL_TRACE_WORKERS"] == "2"


def test_disable_parallel_trace_returns_false(fake_parallel_trace, monkeypatch):
    monkeypatch.setattr(envs, "VLLM_NEURON_DISABLE_PARALLEL_TRACE", True, raising=False)
    worker = _make_worker(local_world_size=64, dp_local=1, rank=0)
    jobs = [(lambda **kw: None, {}) for _ in range(13)]

    assert worker._run_parallel_trace_jobs(jobs, native_compile_only=True) is False
    assert fake_parallel_trace == []
