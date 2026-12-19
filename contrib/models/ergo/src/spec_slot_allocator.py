# SPDX-License-Identifier: Apache-2.0
"""Online Marginal-K Controller & P90-Weighted Shared Slot Budget Allocator (Opt 10).

Tracks per-request EMA acceptance rate ``alpha_hat[req_id]`` (``beta = 0.9``)
and greedily allocates draft slots ``j = 1..K_max`` across active decode
requests under the DMA-bound token budget ``T_budget`` (e.g. ``128`` for K3)
by P90 tail priority score:

    w_{i, j} = (alpha_hat_i ** j) / (L_hat_i ** 2)

where ``L_hat_i = 1 + sum_{m=1}^{K_i} alpha_hat_i ** m`` is the current
expected accepted tokens per step for request ``i``. Stops allocating a slot
when marginal expected speedup falls below ``step_cost_ratio(T + 1, T)``,
drops low-``alpha`` requests to ``K_i = 0``, and yields leftover
``T_budget - sum(1 + K_i)`` slots to Optimization 8's Ride-Along Prefill.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


@dataclass
class P90SpecSlotAllocator:
    t_budget: int = 128
    k_max: int = 4
    ema_beta: float = 0.9
    default_alpha: float = 0.65
    min_alpha_threshold: float = 0.15
    step_cost_ratio_fn: Callable[[int, int], float] = field(
        default=lambda t_next, t_cur: 1.005
    )
    _alpha_hat: dict[str, float] = field(default_factory=dict)

    def update(self, req_id: str, accepted_drafts: int, proposed_drafts: int) -> float:
        """Update per-request EMA acceptance rate from ``valid_count - 1``."""
        if proposed_drafts <= 0:
            return self.get_alpha(req_id)
        obs = max(0.0, min(1.0, accepted_drafts / float(proposed_drafts)))
        prev = self._alpha_hat.get(req_id, self.default_alpha)
        updated = self.ema_beta * prev + (1.0 - self.ema_beta) * obs
        self._alpha_hat[req_id] = updated
        return updated

    def get_alpha(self, req_id: str) -> float:
        return self._alpha_hat.get(req_id, self.default_alpha)

    def evict(self, req_id: str) -> None:
        self._alpha_hat.pop(req_id, None)

    def allocate(self, active_req_ids: list[str]) -> tuple[dict[str, int], int]:
        """Allocate per-request draft counts ``K_i`` and leftover ride-along budget.

        Returns:
            ``(k_per_req: dict[str, int], ride_along_slots: int)`` where
            ``sum(1 + K_i) + ride_along_slots == max(len(active_req_ids), t_budget)``.
        """
        B = len(active_req_ids)
        k_alloc: dict[str, int] = {rid: 0 for rid in active_req_ids}
        used_tokens = B
        if B == 0 or used_tokens >= self.t_budget:
            return k_alloc, max(0, self.t_budget - used_tokens)

        # Expected accepted tokens per step L_hat_i starts at 1.0 (base token)
        l_hat: dict[str, float] = {rid: 1.0 for rid in active_req_ids}

        while used_tokens < self.t_budget:
            best_rid: str | None = None
            best_score = -1.0
            cost_ratio = self.step_cost_ratio_fn(used_tokens + 1, used_tokens)

            for rid in active_req_ids:
                k_cur = k_alloc[rid]
                if k_cur >= self.k_max:
                    continue
                alpha = self.get_alpha(rid)
                if alpha < self.min_alpha_threshold:
                    continue
                j = k_cur + 1
                marginal_gain = alpha**j
                # Marginal expected speedup check: (L + alpha^j) / L >= cost_ratio
                if (1.0 + marginal_gain / l_hat[rid]) < cost_ratio:
                    continue
                # P90 tail priority score: alpha^j / L^2
                score = marginal_gain / (l_hat[rid] ** 2)
                if score > best_score:
                    best_score = score
                    best_rid = rid

            if best_rid is None:
                break
            k_alloc[best_rid] += 1
            l_hat[best_rid] += self.get_alpha(best_rid) ** k_alloc[best_rid]
            used_tokens += 1

        ride_along_slots = max(0, self.t_budget - used_tokens)
        return k_alloc, ride_along_slots
