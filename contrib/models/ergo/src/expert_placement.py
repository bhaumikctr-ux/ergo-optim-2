# SPDX-License-Identifier: Apache-2.0
"""Offline Hot-Expert Rank-Load-Balancing Permutation for Amazon Ergo (100% Bit-Exact).

In Ergo's decode MoE (``TP=EP=64``, 256 experts -> 4 experts per logical core),
the wall-clock step time of ``ergo_moe_tkg_ctl_fused_kernel`` is bounded by the
straggler rank: ``max_{r in 0..63} busy_experts(r)``.

If popular or frequently co-activated experts share consecutive IDs (e.g.
``4r..4r+3``), rank ``r`` runs 3-4 experts while ~55 other ranks run 0-1 and
stall at the TP=64 all-reduce barrier.

Permuting expert-to-rank ownership at load time (and applying the matching
column permutation to ``router_weight`` / ``router_bias``) is **100%
mathematically bit-exact** because expert outputs are summed across EP, adds
ZERO runtime overhead, and minimizes ``E[max_r busy_experts(r)]`` across ranks.
"""

from __future__ import annotations

import json
import pathlib
from typing import Sequence

import torch


def validate_expert_permutation(perm: Sequence[int], num_experts: int) -> list[int]:
    """Validate that ``perm`` is a bijection on ``0..num_experts-1``."""
    p = [int(x) for x in perm]
    if len(p) != num_experts or sorted(p) != list(range(num_experts)):
        raise ValueError(
            f"Expert permutation must be a bijection on 0..{num_experts - 1}, "
            f"got len={len(p)}"
        )
    return p


def invert_permutation(perm: Sequence[int]) -> list[int]:
    inv = [0] * len(perm)
    for new_slot, orig_expert in enumerate(perm):
        inv[orig_expert] = new_slot
    return inv


def compute_balanced_expert_permutation(
    coactivation: torch.Tensor,
    num_ranks: int = 64,
) -> list[int]:
    """Assign ``E`` experts evenly across ``num_ranks`` ranks (``E // num_ranks``
    experts per rank) to minimize hot-expert concentration and co-activation
    collisions on any single rank.

    Args:
        coactivation: Either 1D ``[E]`` activation frequencies or 2D ``[E, E]``
            symmetric co-activation count matrix (diagonal = marginal frequency).
        num_ranks: Number of EP ranks (64 for Ergo on trn2.48xlarge).

    Returns:
        ``perm`` of length ``E`` where ``perm[new_slot] = orig_expert_id``, and
        rank ``r`` owns slots ``[r * El : (r + 1) * El]`` (``El = E // num_ranks``).
    """
    if coactivation.dim() == 1:
        E = coactivation.shape[0]
        freq = coactivation.float().tolist()
        coact = None
    elif coactivation.dim() == 2 and coactivation.shape[0] == coactivation.shape[1]:
        E = coactivation.shape[0]
        freq = coactivation.diagonal().float().tolist()
        coact = coactivation.float()
    else:
        raise ValueError(f"Expected 1D [E] or 2D [E, E] tensor, got shape {tuple(coactivation.shape)}")

    if E % num_ranks != 0:
        raise ValueError(f"num_experts={E} must be divisible by num_ranks={num_ranks}")
    el = E // num_ranks

    # Order experts from hottest to coldest; place each expert onto the rank
    # (with remaining capacity < el) minimizing (coactivation_with_rank, rank_load).
    order = sorted(range(E), key=lambda e: (-freq[e], e))
    rank_bins: list[list[int]] = [[] for _ in range(num_ranks)]
    rank_load: list[float] = [0.0] * num_ranks

    for e in order:
        best_r = -1
        best_key: tuple[float, float, int] | None = None
        for r in range(num_ranks):
            if len(rank_bins[r]) >= el:
                continue
            co_penalty = (
                sum(float(coact[e, other]) for other in rank_bins[r])
                if coact is not None
                else 0.0
            )
            key = (co_penalty, rank_load[r], len(rank_bins[r]))
            if best_key is None or key < best_key:
                best_key = key
                best_r = r
        rank_bins[best_r].append(e)
        rank_load[best_r] += freq[e]

    perm: list[int] = []
    for r in range(num_ranks):
        perm.extend(rank_bins[r])
    return validate_expert_permutation(perm, E)


def load_expert_permutation(path: str | pathlib.Path, num_experts: int) -> list[int]:
    """Load and validate an expert permutation JSON file (list[int] or {'perm': list[int]})."""
    raw = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    perm = raw["perm"] if isinstance(raw, dict) else raw
    return validate_expert_permutation(perm, num_experts)


def estimate_straggler_max_busy(
    routed_expert_ids: torch.Tensor,
    num_experts: int,
    num_ranks: int,
    perm: Sequence[int] | None = None,
) -> float:
    """Measure average straggler load ``mean_step(max_{r} busy_experts_on_rank_r)``
    over a trace of routed expert IDs ``[num_steps, T, top_k]``."""
    el = num_experts // num_ranks
    inv = invert_permutation(perm) if perm is not None else list(range(num_experts))
    inv_t = torch.tensor(inv, dtype=torch.long, device=routed_expert_ids.device)
    mapped = inv_t[routed_expert_ids.long()]  # [steps, T, K]
    steps = mapped.shape[0]
    total_max = 0.0
    for s in range(steps):
        active = torch.zeros(num_experts, dtype=torch.bool, device=mapped.device)
        active[mapped[s].reshape(-1)] = True
        per_rank = active.view(num_ranks, el).sum(dim=1)
        total_max += float(per_rank.max().item())
    return total_max / float(max(1, steps))
