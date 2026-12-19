# SPDX-License-Identifier: Apache-2.0
"""Wave-4 #1: DeepEP-Style Sparse All-to-All MoE Token Dispatch & Combine.

In standard sequence-parallel (SP) prefill on Amazon Ergo (TP=64, E=256, top_k=8,
El=4 experts/core, T=2048 -> T_local=32 tokens/rank):
  * Dense SP does ``all_gather(x)`` (all 64 cores receive all 2048 tokens) and
    ``reduce_scatter([routed, shared])`` across all 64 cores.
  * Because each token routes to only ``top_k=8`` experts across 64 ranks,
    each rank only needs on average ``8 / 64 = 12.5%`` of tokens (256 of 2048),
    and **87.5% of every rank's ``routed`` rows in ``reduce_scatter`` are zeros**.

This module implements mathematically bit-exact sparse All-to-All dispatch & combine:
  1. Each rank runs ``route()`` on its local ``T_local`` tokens ONLY (64x less routing).
  2. Each token is deduplicated per target rank (if a token picks >=2 experts on the
     same rank, its hidden vector is sent ONCE with its per-local-expert routing weights).
  3. Fixed-capacity Neuron-safe All-to-All (or exact ragged ``all_to_all`` on CPU/Gloo)
     transfers only the active token copies to their destination EP ranks.
  4. Each rank runs ONLY its ``El`` local experts on the compact received tokens.
  5. Reverse All-to-All combines exact partial expert outputs back to each token's
     originating SP rank and sums over its ``<= top_k`` active ranks.

100% mathematically equivalent to dense ``all_gather + routed_moe + reduce_scatter``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class SparseA2ADispatchPlan:
    """Compact deduplicated per-rank dispatch metadata for ``T_local`` tokens."""

    world_size: int
    num_local_experts: int
    send_counts: list[int]
    # Per target rank r: indices into local [0..T_local)
    send_token_indices: list[torch.Tensor]
    # Per target rank r: routing weights [n_r, El] for local experts on rank r
    send_local_weights: list[torch.Tensor]
    # Communication reduction statistics
    dense_tokens_sent: int
    sparse_tokens_sent: int

    @property
    def traffic_reduction_ratio(self) -> float:
        if self.sparse_tokens_sent <= 0:
            return float(self.dense_tokens_sent) if self.dense_tokens_sent > 0 else 1.0
        return float(self.dense_tokens_sent) / float(self.sparse_tokens_sent)


def build_sparse_a2a_dispatch_plan(
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    world_size: int,
    num_local_experts: int,
    token_mask: torch.Tensor | None = None,
) -> SparseA2ADispatchPlan:
    """Build exact deduplicated sparse All-to-All dispatch lists for local tokens.

    Args:
        topk_weights: ``[T_local, K]`` fp32 routing weights.
        topk_ids: ``[T_local, K]`` int64 global expert IDs in ``[0, W * El)``.
        world_size: Number of EP/TP ranks ``W``.
        num_local_experts: Number of experts per rank ``El``.
        token_mask: Optional bool ``[T_local]`` marking real (non-padding) tokens.
    """
    t_local = topk_ids.shape[0]
    device = topk_ids.device
    W = int(world_size)
    El = int(num_local_experts)

    if token_mask is not None:
        w_eff = topk_weights * token_mask.to(topk_weights.dtype).unsqueeze(-1)
    else:
        w_eff = topk_weights

    target_ranks = torch.div(topk_ids, El, rounding_mode="floor")  # [T_local, K]
    local_eids = topk_ids - target_ranks * El  # [T_local, K]

    send_counts: list[int] = []
    send_token_indices: list[torch.Tensor] = []
    send_local_weights: list[torch.Tensor] = []

    for r in range(W):
        hit = (target_ranks == r) & (w_eff != 0)  # [T_local, K]
        tok_has_hit = hit.any(dim=-1)  # [T_local]
        tok_idx = torch.nonzero(tok_has_hit, as_tuple=False).squeeze(-1)
        n_r = int(tok_idx.numel())
        send_counts.append(n_r)
        send_token_indices.append(tok_idx)
        if n_r == 0:
            send_local_weights.append(
                torch.empty((0, El), dtype=torch.float32, device=device)
            )
            continue
        # Accumulate weights for each of the El local experts on rank r
        w_r = torch.zeros((n_r, El), dtype=torch.float32, device=device)
        sub_hit = hit.index_select(0, tok_idx)  # [n_r, K]
        sub_eid = local_eids.index_select(0, tok_idx)  # [n_r, K]
        sub_w = w_eff.index_select(0, tok_idx).float() * sub_hit.float()
        w_r.scatter_add_(1, sub_eid.long(), sub_w)
        send_local_weights.append(w_r)

    return SparseA2ADispatchPlan(
        world_size=W,
        num_local_experts=El,
        send_counts=send_counts,
        send_token_indices=send_token_indices,
        send_local_weights=send_local_weights,
        dense_tokens_sent=t_local * W,
        sparse_tokens_sent=sum(send_counts),
    )


def pack_padded_a2a_dispatch(
    x_local: torch.Tensor,
    plan: SparseA2ADispatchPlan,
    capacity_per_rank: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack deduplicated tokens into a fixed-shape ``[W, cap, H]`` Neuron-safe A2A buffer.

    Fixed-capacity packing lets TorchDynamo / neuronx-cc trace static-shape
    ``all_to_all_single`` without dynamic collective sizes.

    Returns:
        ``(x_send [W, cap, H], w_send [W, cap, El], valid_send [W, cap])``.
    """
    W = plan.world_size
    El = plan.num_local_experts
    H = x_local.shape[-1]
    cap = (
        int(capacity_per_rank)
        if capacity_per_rank is not None
        else max(1, max(plan.send_counts) if plan.send_counts else 1)
    )
    x_send = torch.zeros((W, cap, H), dtype=x_local.dtype, device=x_local.device)
    w_send = torch.zeros((W, cap, El), dtype=torch.float32, device=x_local.device)
    valid = torch.zeros((W, cap), dtype=torch.bool, device=x_local.device)
    for r in range(W):
        n_r = plan.send_counts[r]
        if n_r == 0:
            continue
        if n_r > cap:
            raise ValueError(
                f"Rank {r} requires {n_r} tokens > fixed A2A capacity {cap}"
            )
        x_send[r, :n_r] = x_local.index_select(0, plan.send_token_indices[r])
        w_send[r, :n_r] = plan.send_local_weights[r]
        valid[r, :n_r] = True
    return x_send, w_send, valid


def sparse_a2a_moe_distributed(
    x_local: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    local_expert_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    tp_group,
    num_local_experts: int,
    token_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, SparseA2ADispatchPlan]:
    """Execute exact sparse All-to-All routed MoE across ``tp_group``.

    Args:
        x_local: ``[T_local, H]`` bf16 local sequence-parallel hidden states.
        topk_weights: ``[T_local, K]`` fp32 local routing weights.
        topk_ids: ``[T_local, K]`` int64 global expert IDs.
        local_expert_fn: ``(x_recv [N, H], w_recv [N, El]) -> y_recv [N, H] fp32``.
        tp_group: Parallel group with ``world_size``, ``rank_in_group``, ``device_group``.
        num_local_experts: ``El = E // W``.
        token_mask: Optional bool ``[T_local]``.

    Returns:
        ``(y_local [T_local, H] fp32, plan)``.
    """
    W = int(tp_group.world_size)
    t_local, H = x_local.shape
    device = x_local.device
    plan = build_sparse_a2a_dispatch_plan(
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        world_size=W,
        num_local_experts=num_local_experts,
        token_mask=token_mask,
    )

    if W == 1:
        y = torch.zeros((t_local, H), dtype=torch.float32, device=device)
        idx = plan.send_token_indices[0]
        if idx.numel() > 0:
            x_sub = x_local.index_select(0, idx)
            w_sub = plan.send_local_weights[0]
            y_sub = local_expert_fn(x_sub, w_sub).float()
            y.index_add_(0, idx, y_sub)
        return y, plan

    # Synchronize max per-rank send count for static-shape fixed-capacity A2A
    local_max = torch.tensor(
        [max(1, max(plan.send_counts))], dtype=torch.int64, device=device
    )
    dist.all_reduce(local_max, op=dist.ReduceOp.MAX, group=tp_group.device_group)
    cap = int(local_max.item())

    # Audit Fix #6: Route through Trn2-safe chunked_all_to_all (<= 16 MiB per
    # collective) instead of raw dist.all_to_all_single so transfers never exceed
    # Trn2's 32 MiB op_type 7 abort threshold.
    from .prefill_comm import chunked_all_to_all

    x_send, w_send, _ = pack_padded_a2a_dispatch(x_local, plan, capacity_per_rank=cap)
    x_recv = chunked_all_to_all(x_send, tp_group)
    w_recv = chunked_all_to_all(w_send, tp_group)

    # Compact only active received rows before running local experts
    x_flat = x_recv.reshape(W * cap, H)
    w_flat = w_recv.reshape(W * cap, num_local_experts)
    active_recv = (w_flat != 0).any(dim=-1)
    y_flat = torch.zeros((W * cap, H), dtype=torch.float32, device=device)
    if active_recv.any():
        act_idx = torch.nonzero(active_recv, as_tuple=False).squeeze(-1)
        y_act = local_expert_fn(
            x_flat.index_select(0, act_idx), w_flat.index_select(0, act_idx)
        ).float()
        y_flat.index_copy_(0, act_idx, y_act)

    y_send_back = y_flat.reshape(W, cap, H)
    y_recv_back = chunked_all_to_all(y_send_back, tp_group)

    y_local = torch.zeros((t_local, H), dtype=torch.float32, device=device)
    for r in range(W):
        n_r = plan.send_counts[r]
        if n_r == 0:
            continue
        y_local.index_add_(0, plan.send_token_indices[r], y_recv_back[r, :n_r])
    return y_local, plan


def simulate_sparse_a2a_moe_multi_rank(
    x_full: torch.Tensor,
    topk_weights_full: torch.Tensor,
    topk_ids_full: torch.Tensor,
    rank_expert_fns: list[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]],
    num_local_experts: int,
    token_mask_full: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float]:
    """In-process exact multi-rank simulator for CPU validation of Sparse A2A MoE.

    Splits ``x_full [T, H]`` into ``W = len(rank_expert_fns)`` SP shards, builds
    independent per-rank dispatch plans, simulates All-to-All exchange, runs each
    rank's local experts on ONLY its received tokens, and combines back.

    Returns:
        ``(y_full [T, H] fp32, average_traffic_reduction_ratio)``.
    """
    W = len(rank_expert_fns)
    T, H = x_full.shape
    assert T % W == 0, f"T={T} must be divisible by W={W}"
    t_local = T // W

    x_shards = x_full.chunk(W, dim=0)
    w_shards = topk_weights_full.chunk(W, dim=0)
    id_shards = topk_ids_full.chunk(W, dim=0)
    m_shards = (
        token_mask_full.chunk(W, dim=0) if token_mask_full is not None else [None] * W
    )

    plans = [
        build_sparse_a2a_dispatch_plan(
            w_shards[r], id_shards[r], W, num_local_experts, m_shards[r]
        )
        for r in range(W)
    ]

    # Forward A2A: rank dst receives (x, w) from all src ranks
    y_back: list[list[torch.Tensor]] = [[torch.empty(0) for _ in range(W)] for _ in range(W)]
    for dst in range(W):
        xs = []
        ws = []
        counts = []
        for src in range(W):
            n = plans[src].send_counts[dst]
            counts.append(n)
            if n > 0:
                xs.append(x_shards[src].index_select(0, plans[src].send_token_indices[dst]))
                ws.append(plans[src].send_local_weights[dst])
        if not xs:
            continue
        x_cat = torch.cat(xs, dim=0)
        w_cat = torch.cat(ws, dim=0)
        y_cat = rank_expert_fns[dst](x_cat, w_cat).float()
        offset = 0
        for src, n in enumerate(counts):
            if n > 0:
                y_back[src][dst] = y_cat[offset : offset + n]
                offset += n

    # Reverse A2A combine on each originating rank
    y_shards = []
    for src in range(W):
        y_loc = torch.zeros((t_local, H), dtype=torch.float32, device=x_full.device)
        for dst in range(W):
            n = plans[src].send_counts[dst]
            if n > 0:
                y_loc.index_add_(0, plans[src].send_token_indices[dst], y_back[src][dst])
        y_shards.append(y_loc)

    total_dense = sum(p.dense_tokens_sent for p in plans)
    total_sparse = sum(p.sparse_tokens_sent for p in plans)
    ratio = float(total_dense) / float(max(1, total_sparse))
    return torch.cat(y_shards, dim=0), ratio
