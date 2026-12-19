# SPDX-License-Identifier: Apache-2.0
"""Wave-4 #7: SpecPrefetch / Pre-Gated MoE Lossless Predictive Expert Prefetching.

Inspired by SpecPrefetch (2026), Fate (2025), ExpertFlow (2025), and Pre-gated MoE
(ISCA 2024):

Because Ergo's residual stream evolves smoothly through gated updates
(``h_mid = a * post_attn_norm(attn_out) + b * h_in``), the pre-attention residual
``h_in`` correlates strongly with ``h_mid``. We can therefore run a tiny speculative
router prediction **before/concurrent with attention's 64-core TP All-Reduce**:

  * **Intra-layer (zero training):** ``predict_experts_from_residual(h_in, ...)``
    evaluates ``router_weight`` directly on normalized ``h_in`` and emits a
    budgeted list of predicted active local expert IDs for asynchronous HBM->SBUF
    prefetching while attention CC-core collectives run.
  * **Cross-layer (SpecPrefetch adapter):** Optional lightweight low-rank adapter
    (``H -> r -> E``) predicts layer ``L+1``'s expert priorities from layer ``L``'s
    residual stream.
  * **Window-aware prefetch budgeting:** Caps prefetched experts per core to the
    available overlap window so useless DMA traffic is never issued.
  * **100% Bit-Exact Lossless:** The native frozen router still executes on the
    true ``h_mid`` for actual routing; prefetch hints never alter routing weights
    or selected experts.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class PrefetchStats:
    """Cumulative SpecPrefetch hit-rate and window-budget telemetry."""

    total_actual_active: int = 0
    total_prefetched: int = 0
    total_hits: int = 0
    steps: int = 0

    @property
    def recall(self) -> float:
        if self.total_actual_active <= 0:
            return 1.0
        return float(self.total_hits) / float(self.total_actual_active)

    @property
    def precision(self) -> float:
        if self.total_prefetched <= 0:
            return 1.0
        return float(self.total_hits) / float(self.total_prefetched)


def predict_experts_from_residual(
    h_in: torch.Tensor,
    w_pre_ffn: torch.Tensor,
    router_weight: torch.Tensor,
    router_bias: torch.Tensor,
    top_k: int,
    eps: float = 1e-12,
    local_start: int = 0,
    num_local: int | None = None,
    prefetch_budget: int | None = None,
    local_logical_ids: list[int] | tuple[int, ...] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-training intra-layer speculative expert predictor from pre-attention ``h_in``.

    Args:
        h_in: ``[T, H]`` pre-attention residual stream.
        w_pre_ffn: ``[H]`` pre-FFN RMSNorm weight.
        router_weight: ``[H, E]`` frozen native router weights.
        router_bias: ``[E]`` frozen native router bias.
        top_k: Number of routed experts per token.
        eps: RMSNorm epsilon.
        local_start: First global expert ID owned by this rank (used when
            ``local_logical_ids`` is None).
        num_local: Number of local experts owned by this rank (None => all E).
        prefetch_budget: Window-aware maximum number of local experts to prefetch.
        local_logical_ids: Optional explicit mapping ``local_slot -> logical_id``
            for EPLB replication (Audit Fix #2).

    Returns:
        ``(predicted_local_ids [<= budget], predicted_local_scores [El])`` ordered by
        descending priority across the batch.
    """
    x = h_in.float()
    x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * w_pre_ffn.float()
    scores = torch.sigmoid(x @ router_weight.float()) + router_bias.float()
    pred_ids = torch.topk(scores, top_k, dim=-1).indices  # [T, top_k]

    E = router_weight.shape[1]
    if local_logical_ids is not None:
        El = len(local_logical_ids)
        local_priority = torch.zeros(El, dtype=torch.float32, device=h_in.device)
        for slot_idx, log_id in enumerate(local_logical_ids):
            local_priority[slot_idx] = (pred_ids == int(log_id)).float().sum()
        idx_t = torch.tensor(list(local_logical_ids), dtype=torch.long, device=h_in.device)
        max_scores = scores.index_select(1, idx_t).amax(dim=0)
    else:
        El = E if num_local is None else int(num_local)
        local_end = local_start + El
        local_priority = torch.zeros(El, dtype=torch.float32, device=h_in.device)
        in_local = (pred_ids >= local_start) & (pred_ids < local_end)
        if in_local.any():
            loc = (pred_ids[in_local] - local_start).long()
            ones = torch.ones_like(loc, dtype=torch.float32)
            local_priority.scatter_add_(0, loc, ones)
        max_scores = scores[:, local_start:local_end].amax(dim=0)
    # Break ties using max raw biased score across the batch
    combined_prio = local_priority + 1e-3 * torch.sigmoid(max_scores)

    order = torch.argsort(combined_prio, descending=True)
    active_mask = local_priority.index_select(0, order) > 0
    active_ordered = order[active_mask]
    if prefetch_budget is not None and prefetch_budget >= 0:
        active_ordered = active_ordered[: int(prefetch_budget)]
    return active_ordered.to(torch.int32), local_priority


class SpecPrefetchAdapter(nn.Module):
    """Lightweight low-rank cross-layer adapter (SpecPrefetch 2026) predicting L+1 experts."""

    def __init__(self, hidden_size: int, num_experts: int, rank: int = 32):
        super().__init__()
        self.down = nn.Linear(hidden_size, rank, bias=False)
        self.up = nn.Linear(rank, num_experts, bias=True)

    @torch.no_grad()
    def predict_next_layer_local(
        self,
        h_curr: torch.Tensor,
        top_k: int,
        local_start: int,
        num_local: int,
        prefetch_budget: int | None = None,
    ) -> torch.Tensor:
        logits = self.up(torch.relu(self.down(h_curr.float())))
        pred_ids = torch.topk(logits, top_k, dim=-1).indices
        local_end = local_start + num_local
        in_local = (pred_ids >= local_start) & (pred_ids < local_end)
        counts = torch.zeros(num_local, dtype=torch.float32, device=h_curr.device)
        if in_local.any():
            loc = (pred_ids[in_local] - local_start).long()
            counts.scatter_add_(0, loc, torch.ones_like(loc, dtype=torch.float32))
        order = torch.argsort(counts, descending=True)
        picked = order[counts.index_select(0, order) > 0]
        if prefetch_budget is not None and prefetch_budget >= 0:
            picked = picked[: int(prefetch_budget)]
        return picked.to(torch.int32)


def record_prefetch_accuracy(
    stats: PrefetchStats,
    predicted_local_ids: torch.Tensor,
    actual_local_comb: torch.Tensor,
) -> None:
    """Update SpecPrefetch hit/miss telemetry without affecting execution semantics."""
    actual_active = set(
        torch.nonzero((actual_local_comb != 0).any(dim=0), as_tuple=False)
        .squeeze(-1)
        .detach()
        .cpu()
        .tolist()
    )
    pred_set = set(predicted_local_ids.detach().cpu().tolist())
    stats.total_actual_active += len(actual_active)
    stats.total_prefetched += len(pred_set)
    stats.total_hits += len(actual_active.intersection(pred_set))
    stats.steps += 1


def order_local_experts_with_prefetch(
    active_mask: torch.Tensor,
    prefetch_ids: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Order busy local experts placing already-prefetched experts first (bit-exact)."""
    El = int(active_mask.shape[0])
    device = active_mask.device
    base_key = (~active_mask).to(torch.int32) * (2 * El) + torch.arange(
        El, dtype=torch.int32, device=device
    )
    if prefetch_ids is not None and prefetch_ids.numel() > 0:
        # Prefetched active experts get priority tier 0; non-prefetched active get tier El
        is_prefetched = torch.zeros(El, dtype=torch.bool, device=device)
        valid_p = prefetch_ids[(prefetch_ids >= 0) & (prefetch_ids < El)].long()
        if valid_p.numel() > 0:
            is_prefetched[valid_p] = True
        non_pref_active = active_mask & (~is_prefetched)
        base_key = base_key + non_pref_active.to(torch.int32) * El
    ctl_ids = torch.argsort(base_key).to(torch.int32).view(1, El, 1)
    ctl_count = active_mask.sum().to(torch.int32).view(1, 1)
    return ctl_ids, ctl_count
