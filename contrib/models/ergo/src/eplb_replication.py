# SPDX-License-Identifier: Apache-2.0
"""Wave-4 #4: DeepSeek EPLB / LPLB Redundant Hot-Expert Replication for Ergo.

Bijective expert permutation (Wave-3 #7) stops two hot experts from colliding on
the same rank, but a single Zipfian hot expert hit by 25-40% of tokens still makes
its sole owning rank a 2-4x straggler across the TP=64 barrier.

Following DeepSeek-V3 EPLB & LPLB (2025):
  * Allocate ``extra_slots_per_rank`` (e.g., 1 extra slot -> 5 physical slots/rank
    instead of 4) to replicate the hottest experts across cold ranks.
  * Solve optimal integer replica counts ``r_e >= 1`` via greedy minimax
    waterfilling (minimizing ``max_e count_e / r_e``), then pack physical slots
    onto ranks via LPT (Longest-Processing-Time) minimax load balancing so every
    rank holds ``El_phys = E // W + extra_slots_per_rank`` experts with minimum
    peak load ``max_rank load(rank)``.
  * At runtime, tokens routed to a logical expert ``e`` with ``r_e > 1`` replicas
    are deterministically balanced across its physical replicas via
    ``replica_idx = token_idx % r_e`` — **100% mathematically bit-exact** because
    all replicas of logical expert ``e`` carry identical weights!
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import torch


@dataclass(frozen=True)
class EPLBReplicationPlan:
    """Physical slot layout and logical-to-physical replica map."""

    num_logical_experts: int
    num_ranks: int
    slots_per_rank: int
    # physical_to_logical[rank][slot] -> logical expert id in [0, E)
    physical_to_logical: tuple[tuple[int, ...], ...]
    # logical_to_physical[e] -> tuple of global physical slot ids (rank * slots_per_rank + local_slot)
    logical_to_physical: tuple[tuple[int, ...], ...]

    @property
    def total_physical_slots(self) -> int:
        return self.num_ranks * self.slots_per_rank

    @property
    def max_replicas(self) -> int:
        return max(len(v) for v in self.logical_to_physical)

    def rank_logical_ids(self, rank: int) -> list[int]:
        return list(self.physical_to_logical[rank])

    def to_dict(self) -> dict:
        return {
            "num_logical_experts": self.num_logical_experts,
            "num_ranks": self.num_ranks,
            "slots_per_rank": self.slots_per_rank,
            "physical_to_logical": [list(r) for r in self.physical_to_logical],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "EPLBReplicationPlan":
        E = int(data["num_logical_experts"])
        W = int(data["num_ranks"])
        S = int(data["slots_per_rank"])
        p2l_raw = data["physical_to_logical"]
        if len(p2l_raw) != W or any(len(r) != S for r in p2l_raw):
            raise ValueError(
                f"Invalid EPLB plan shape: expected ({W}, {S}), got ({len(p2l_raw)}, ...)"
            )
        p2l = tuple(tuple(int(x) for x in r) for r in p2l_raw)
        l2p_lists: list[list[int]] = [[] for _ in range(E)]
        for rank, row in enumerate(p2l):
            for local_slot, logical_id in enumerate(row):
                if not (0 <= logical_id < E):
                    raise ValueError(f"Logical expert id {logical_id} out of [0, {E})")
                l2p_lists[logical_id].append(rank * S + local_slot)
        missing = [e for e, slots in enumerate(l2p_lists) if not slots]
        if missing:
            raise ValueError(f"Logical experts missing from EPLB plan: {missing[:10]}")
        return cls(
            num_logical_experts=E,
            num_ranks=W,
            slots_per_rank=S,
            physical_to_logical=p2l,
            logical_to_physical=tuple(tuple(s) for s in l2p_lists),
        )


def plan_eplb_expert_replicas(
    expert_counts: list[float] | torch.Tensor,
    num_ranks: int,
    extra_slots_per_rank: int = 1,
) -> EPLBReplicationPlan:
    """Compute a minimax EPLB/LPLB hot-expert replication plan.

    Args:
        expert_counts: Observed activation counts (or weights) of length ``E``.
        num_ranks: EP/TP world size ``W`` (must divide ``E``).
        extra_slots_per_rank: Redundant physical slots added per rank (>= 0).
    """
    counts = (
        expert_counts.detach().cpu().tolist()
        if isinstance(expert_counts, torch.Tensor)
        else [float(c) for c in expert_counts]
    )
    E = len(counts)
    W = int(num_ranks)
    if E <= 0 or W <= 0 or E % W != 0:
        raise ValueError(f"E={E} must be positive and divisible by W={W}")
    if extra_slots_per_rank < 0:
        raise ValueError("extra_slots_per_rank must be >= 0")

    base_slots = E // W
    slots_per_rank = base_slots + int(extra_slots_per_rank)
    total_extra = W * int(extra_slots_per_rank)

    # Step 1: Greedy waterfilling for optimal replica counts r_e >= 1
    # Each extra slot goes to the expert with maximum current per-replica load c_e / r_e.
    replicas = [1] * E
    for _ in range(total_extra):
        best_e = max(range(E), key=lambda e: (counts[e] / replicas[e], -replicas[e], -e))
        replicas[best_e] += 1

    # Step 2: Expand into physical replica items (logical_id, load_per_replica)
    items: list[tuple[int, float]] = []
    for e in range(E):
        per_rep = counts[e] / replicas[e]
        for _ in range(replicas[e]):
            items.append((e, per_rep))
    items.sort(key=lambda kv: (-kv[1], kv[0]))

    # Step 3: LPT minimax packing into W ranks of fixed capacity `slots_per_rank`,
    # preferring ranks that do not already hold a replica of the same logical expert.
    rank_slots: list[list[int]] = [[] for _ in range(W)]
    rank_loads: list[float] = [0.0] * W
    rank_seen: list[set[int]] = [set() for _ in range(W)]

    for logical_id, load in items:
        eligible = [r for r in range(W) if len(rank_slots[r]) < slots_per_rank]
        no_dup = [r for r in eligible if logical_id not in rank_seen[r]]
        pool = no_dup if no_dup else eligible
        chosen = min(pool, key=lambda r: (rank_loads[r], len(rank_slots[r]), r))
        rank_slots[chosen].append(logical_id)
        rank_loads[chosen] += load
        rank_seen[chosen].add(logical_id)

    return EPLBReplicationPlan.from_dict(
        {
            "num_logical_experts": E,
            "num_ranks": W,
            "slots_per_rank": slots_per_rank,
            "physical_to_logical": rank_slots,
        }
    )


def load_eplb_plan(path: str | Path, num_logical_experts: int, num_ranks: int) -> EPLBReplicationPlan:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    plan = EPLBReplicationPlan.from_dict(data)
    if plan.num_logical_experts != num_logical_experts or plan.num_ranks != num_ranks:
        raise ValueError(
            f"EPLB plan mismatch: got (E={plan.num_logical_experts}, W={plan.num_ranks}), "
            f"expected (E={num_logical_experts}, W={num_ranks})"
        )
    return plan


def save_eplb_plan(plan: EPLBReplicationPlan, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(plan.to_dict(), f, indent=2)


def remap_routed_ids_to_eplb_physical(
    topk_ids: torch.Tensor,
    logical_to_physical_table: torch.Tensor,
    replica_counts: torch.Tensor,
) -> torch.Tensor:
    """Deterministically distribute tokens across replicated physical expert slots.

    Args:
        topk_ids: ``[T, K]`` int64 logical expert IDs.
        logical_to_physical_table: ``[E, max_replicas]`` int64 physical slot IDs.
        replica_counts: ``[E]`` int64 replica count ``r_e >= 1`` per logical expert.

    Returns:
        ``[T, K]`` int64 physical expert slot IDs in ``[0, W * slots_per_rank)``.
    """
    T, _ = topk_ids.shape
    ids_i64 = topk_ids.long()
    counts = replica_counts.index_select(0, ids_i64.reshape(-1)).reshape_as(ids_i64)
    tok_idx = torch.arange(T, dtype=torch.int64, device=ids_i64.device).unsqueeze(1)
    rep_choice = torch.remainder(tok_idx, counts)
    return logical_to_physical_table[ids_i64, rep_choice]


def build_eplb_lookup_tensors(
    plan: EPLBReplicationPlan,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build ``(logical_to_physical_table [E, max_r], replica_counts [E])`` tensors."""
    E = plan.num_logical_experts
    max_r = plan.max_replicas
    table = torch.zeros((E, max_r), dtype=torch.int64, device=device)
    counts = torch.zeros((E,), dtype=torch.int64, device=device)
    for e, slots in enumerate(plan.logical_to_physical):
        counts[e] = len(slots)
        for j, s in enumerate(slots):
            table[e, j] = s
    return table, counts


def compute_rank_load_imbalance(
    expert_counts: list[float] | torch.Tensor,
    plan: EPLBReplicationPlan | None,
    num_ranks: int,
) -> tuple[float, float]:
    """Return ``(max_rank_load, peak_to_mean_ratio)`` for baseline vs. EPLB plan."""
    counts = (
        expert_counts.detach().cpu().tolist()
        if isinstance(expert_counts, torch.Tensor)
        else [float(c) for c in expert_counts]
    )
    W = int(num_ranks)
    E = len(counts)
    loads = [0.0] * W
    if plan is None:
        el = E // W
        for r in range(W):
            loads[r] = sum(counts[r * el : (r + 1) * el])
    else:
        rep_counts = [len(plan.logical_to_physical[e]) for e in range(E)]
        for r in range(W):
            for logical_id in plan.physical_to_logical[r]:
                loads[r] += counts[logical_id] / rep_counts[logical_id]
    mean_load = sum(loads) / max(1, W)
    max_load = max(loads)
    return max_load, (max_load / mean_load if mean_load > 0 else 1.0)
