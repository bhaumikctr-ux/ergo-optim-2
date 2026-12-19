#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Calibration micro-benchmark for Opt 7: 64-rank 16-64 KB all_reduce latency on Trn2.

Compares:
  1. Flat 64-rank all_reduce (VLLM_NEURON_SWITCH_CC=0)
  2. Flat 64-rank all_reduce (VLLM_NEURON_SWITCH_CC=1)
  3. 2-level hierarchical all_reduce:
     - Intra-chip 4-core reduce_scatter (stride 1, legal on Trn2 LNC=2)
     - Inter-chip 16-rank all_reduce (stride 4, legal on Trn2 LNC=2)
     - Intra-chip 4-core all_gather (stride 1)

Run under torchrun (e.g. ``torchrun --nproc_per_node=64 benchmarks/ergo_cc_latency_bench.py``)
on a trn2.48xlarge node to decide whether to enable ``VLLM_NEURON_ERGO_HIERARCHICAL_AR=1``.
"""

from __future__ import annotations

import os
import statistics
import time

import torch
import torch.distributed as dist


def _hierarchical_ar(x: torch.Tensor, intra_pg, inter_pg, intra_size: int) -> torch.Tensor:
    # x: [T, H], split last dim by intra_size=4
    orig_shape = x.shape
    flat = x.reshape(-1, orig_shape[-1])
    chunk = orig_shape[-1] // intra_size
    rs_out = torch.empty((flat.shape[0], chunk), dtype=x.dtype, device=x.device)
    dist.reduce_scatter_tensor(rs_out, flat.contiguous(), group=intra_pg)
    dist.all_reduce(rs_out, group=inter_pg)
    ag_out = torch.empty_like(flat)
    dist.all_gather_into_tensor(ag_out, rs_out, group=intra_pg)
    return ag_out.view(orig_shape)


def main() -> None:
    backend = os.environ.get("BENCH_BACKEND", "gloo")
    dist.init_process_group(backend=backend)
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device("cpu")

    intra_size = 4 if world_size % 4 == 0 else 1
    intra_pg = None
    inter_pg = None
    if intra_size > 1:
        for base in range(0, world_size, intra_size):
            g = dist.new_group(list(range(base, base + intra_size)))
            if rank in range(base, base + intra_size):
                intra_pg = g
        for off in range(intra_size):
            ranks = list(range(off, world_size, intra_size))
            g = dist.new_group(ranks)
            if rank in ranks:
                inter_pg = g

    warmup = int(os.environ.get("BENCH_WARMUP", "20"))
    iters = int(os.environ.get("BENCH_ITERS", "200"))

    if rank == 0:
        print(
            f"Ergo CC Latency Bench | world_size={world_size} | "
            f"VLLM_NEURON_SWITCH_CC={os.environ.get('VLLM_NEURON_SWITCH_CC', '0')}"
        )
        print(f"{'Bytes':>10} | {'Mode':>16} | {'P50 (us)':>10} | {'P90 (us)':>10} | {'P99 (us)':>10}")
        print("-" * 68)

    for num_bytes in (16384, 32768, 65536):
        numel = num_bytes // 2  # bf16
        cols = 8192 if numel >= 8192 else numel
        rows = max(1, numel // cols)
        x = torch.randn((rows, cols), dtype=torch.bfloat16, device=device)

        # 1) Flat all_reduce
        for _ in range(warmup):
            y = x.clone()
            dist.all_reduce(y)
        times_flat = []
        for _ in range(iters):
            y = x.clone()
            t0 = time.perf_counter()
            dist.all_reduce(y)
            times_flat.append((time.perf_counter() - t0) * 1e6)

        # 2) Hierarchical 2-level all_reduce (stride-1 x stride-4)
        times_hier = []
        if intra_pg is not None and inter_pg is not None:
            for _ in range(warmup):
                _hierarchical_ar(x, intra_pg, inter_pg, intra_size)
            for _ in range(iters):
                t0 = time.perf_counter()
                _hierarchical_ar(x, intra_pg, inter_pg, intra_size)
                times_hier.append((time.perf_counter() - t0) * 1e6)

        if rank == 0:
            for name, samples in (("flat_ar", times_flat), ("hier_s1_s4", times_hier)):
                if not samples:
                    continue
                s = sorted(samples)
                p50 = statistics.median(s)
                p90 = s[int(0.90 * (len(s) - 1))]
                p99 = s[int(0.99 * (len(s) - 1))]
                print(f"{num_bytes:>10} | {name:>16} | {p50:>10.1f} | {p90:>10.1f} | {p99:>10.1f}")
            if times_hier:
                rec = (
                    "GO: set VLLM_NEURON_ERGO_HIERARCHICAL_AR=1"
                    if statistics.median(times_hier) < statistics.median(times_flat)
                    else "NO-GO: keep flat all_reduce (VLLM_NEURON_ERGO_HIERARCHICAL_AR=0)"
                )
                print(f"  -> {num_bytes}B recommendation: {rec}")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
