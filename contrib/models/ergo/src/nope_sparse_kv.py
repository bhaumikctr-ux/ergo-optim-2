# SPDX-License-Identifier: Apache-2.0
"""Wave-4 #11: Quest & ShadowKV Exploiting Ergo's Stationary NoPE Global Keys.

In standard RoPE models, position-dependent rotations distort page-level key
bounding boxes and destroy low-rank key structure across long contexts.
Amazon Ergo's 16 global layers are **NoPE (cos=1, sin=0)**, so key vectors live
in a single rotation-invariant subspace across all 524,288 positions!

This module provides two strictly opt-in sparse long-context mechanisms for
Ergo's 16 global layers ONLY (never touching the 48 BF16 SWA layers — SA-6 safe):

1. **``NoPEQuestBlockIndex`` (Quest, ICML 2024):**
   Maintains per-KV-block ``(k_min, k_max)`` summary vectors ``[num_blocks, Hkv, D]``
   (1/16th the size of full K+V for ``block_size=16``) updated incrementally during
   ``_write_kv``. At decode, computes exact upper-bound attention scores
   ``sum_d max(q_d * k_min_d, q_d * k_max_d)`` in microseconds and selects only
   the top-``M`` most relevant blocks (+ mandatory sink block 0 and recent tail).

2. **``NoPEShadowKVStore`` (ShadowKV, ICML 2025):**
   Compresses stationary NoPE keys to rank ``r`` in HBM (``K_low = K @ U_r``,
   4x smaller at ``r=32`` for ``D=128``) while offloading full V blocks to
   Host-DRAM and reconstructing/fetching ONLY the sparse top-``M`` blocks needed
   for each decode query.
"""

from __future__ import annotations

import math

import torch


class NoPEQuestBlockIndex:
    """Exact per-block ``(k_min, k_max)`` bounding-box index for NoPE global KV."""

    def __init__(
        self,
        num_blocks: int,
        num_kv_heads: int,
        head_dim: int,
        device: torch.device | str = "cpu",
    ) -> None:
        self.num_blocks = int(num_blocks)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.device = torch.device(device)
        self.k_min = torch.full(
            (self.num_blocks, self.num_kv_heads, self.head_dim),
            float("inf"),
            dtype=torch.float32,
            device=self.device,
        )
        self.k_max = torch.full(
            (self.num_blocks, self.num_kv_heads, self.head_dim),
            float("-inf"),
            dtype=torch.float32,
            device=self.device,
        )
        self.populated = torch.zeros(self.num_blocks, dtype=torch.bool, device=self.device)

    @torch.no_grad()
    def reset_blocks(self, block_ids: torch.Tensor | list[int]) -> None:
        """Clear cached bounds for evicted/reallocated physical blocks."""
        blks = (
            block_ids.long().to(self.device)
            if isinstance(block_ids, torch.Tensor)
            else torch.tensor(list(block_ids), dtype=torch.long, device=self.device)
        )
        valid = blks[(blks >= 0) & (blks < self.num_blocks)]
        if valid.numel() > 0:
            self.k_min[valid] = float("inf")
            self.k_max[valid] = float("-inf")
            self.populated[valid] = False

    @torch.no_grad()
    def update_from_kv_write(
        self,
        k_rows: torch.Tensor,
        block_ids: torch.Tensor,
        head_ids: torch.Tensor,
        pos_ids: torch.Tensor | None = None,
    ) -> None:
        """Incrementally expand block bounding boxes on every global ``_write_kv``.

        When ``pos_ids`` is supplied, writing slot 0 of a block resets any stale
        bounds from a previously evicted request that owned the same physical block.
        """
        kf = k_rows.float()
        uniq_blocks = torch.unique(block_ids)
        for blk_t in uniq_blocks:
            blk = int(blk_t.item())
            if blk < 0 or blk >= self.num_blocks:
                continue
            mask_b = block_ids == blk
            if pos_ids is not None and bool((mask_b & (pos_ids == 0)).any()):
                self.k_min[blk] = float("inf")
                self.k_max[blk] = float("-inf")
                self.populated[blk] = False
            for h in range(self.num_kv_heads):
                m = mask_b & (head_ids == h)
                if not m.any():
                    continue
                vals = kf[m]
                cur_min = vals.amin(dim=0)
                cur_max = vals.amax(dim=0)
                if not self.populated[blk]:
                    self.k_min[blk, h].copy_(cur_min)
                    self.k_max[blk, h].copy_(cur_max)
                else:
                    torch.minimum(self.k_min[blk, h], cur_min, out=self.k_min[blk, h])
                    torch.maximum(self.k_max[blk, h], cur_max, out=self.k_max[blk, h])
            self.populated[blk] = True

    @torch.no_grad()
    def rebuild_from_k_cache(self, k_cache: torch.Tensor, active_blocks: torch.Tensor | None = None) -> None:
        """Build exact ``(k_min, k_max)`` directly from 4D ``[num_blocks, Hkv, B_sz, D]``."""
        kf = k_cache.float()
        if active_blocks is None:
            self.k_min.copy_(kf.amin(dim=2))
            self.k_max.copy_(kf.amax(dim=2))
            self.populated.fill_(True)
        else:
            blks = active_blocks.long()
            self.k_min[blks] = kf.index_select(0, blks).amin(dim=2)
            self.k_max[blks] = kf.index_select(0, blks).amax(dim=2)
            self.populated[blks] = True

    @torch.no_grad()
    def select_top_blocks(
        self,
        q: torch.Tensor,
        block_table: torch.Tensor,
        num_active_blocks: int,
        top_m: int,
        keep_sink_blocks: int = 1,
        keep_recent_blocks: int = 1,
    ) -> torch.Tensor:
        """Select top-``M`` relevant block indices (into ``block_table``) via Quest upper bound.

        Args:
            q: ``[Hq, D]`` query for one decode sequence (GQA groups share one KV head).
            block_table: ``[max_blocks]`` physical block IDs for this sequence.
            num_active_blocks: Number of populated blocks in ``block_table``.
            top_m: Target total number of blocks to keep.

        Returns:
            Sorted 1D int64 tensor of selected logical block positions in ``[0, num_active_blocks)``.
        """
        n_act = int(num_active_blocks)
        if n_act <= top_m or top_m <= 0:
            return torch.arange(n_act, dtype=torch.int64, device=q.device)

        phys = block_table[:n_act].long().to(self.device)
        kmin = self.k_min.index_select(0, phys)  # [n_act, Hkv, D]
        kmax = self.k_max.index_select(0, phys)  # [n_act, Hkv, D]

        Hq, D = q.shape
        groups = max(1, Hq // self.num_kv_heads)
        qf = q.float().to(self.device).view(self.num_kv_heads, groups, D)
        # Quest upper bound: max_{g in group} sum_d max(q_d * kmin_d, q_d * kmax_d)
        # [n_act, Hkv, groups, D]
        prod_min = kmin.unsqueeze(2) * qf.unsqueeze(0)
        prod_max = kmax.unsqueeze(2) * qf.unsqueeze(0)
        ub = torch.maximum(prod_min, prod_max).sum(dim=-1).amax(dim=(1, 2))  # [n_act]

        # Force-include mandatory sink blocks and recent tail blocks
        ub = ub.clone()
        sink_end = min(n_act, max(0, int(keep_sink_blocks)))
        recent_start = max(0, n_act - max(0, int(keep_recent_blocks)))
        if sink_end > 0:
            ub[:sink_end] = float("inf")
        if recent_start < n_act:
            ub[recent_start:n_act] = float("inf")

        k_sel = min(n_act, int(top_m))
        sel = torch.topk(ub, k=k_sel, largest=True).indices
        sel, _ = torch.sort(sel)
        return sel.to(q.device)


def quest_sparse_decode_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_len: int,
    block_size: int,
    quest_index: NoPEQuestBlockIndex,
    top_m_blocks: int,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """Execute Quest block-sparse decode attention on one global NoPE sequence.

    Args:
        q: ``[Hq, D]``.
        k_cache, v_cache: ``[num_blocks, Hkv, block_size, D]``.
        block_table: ``[max_blocks]`` physical block IDs.
        seq_len: Number of valid tokens currently in the KV cache.
    """
    Hq, D = q.shape
    Hkv = k_cache.shape[1]
    scale = (1.0 / math.sqrt(D)) if softmax_scale is None else float(softmax_scale)
    n_active_blocks = (int(seq_len) + block_size - 1) // block_size
    if n_active_blocks <= 0:
        return torch.zeros_like(q)

    sel_logical = quest_index.select_top_blocks(
        q=q,
        block_table=block_table,
        num_active_blocks=n_active_blocks,
        top_m=top_m_blocks,
    )
    sel_phys = block_table.index_select(0, sel_logical).long()
    # Gather ONLY the selected blocks
    k_sel = k_cache.index_select(0, sel_phys).float()  # [M, Hkv, bs, D]
    v_sel = v_cache.index_select(0, sel_phys).float()
    M = sel_phys.shape[0]
    k_flat = k_sel.permute(1, 0, 2, 3).reshape(Hkv, M * block_size, D)
    v_flat = v_sel.permute(1, 0, 2, 3).reshape(Hkv, M * block_size, D)

    # Mask invalid tail slots in the final active block if selected
    tok_positions = (
        sel_logical.unsqueeze(1) * block_size
        + torch.arange(block_size, device=q.device).unsqueeze(0)
    ).reshape(-1)
    valid_mask = tok_positions < int(seq_len)

    groups = Hq // Hkv
    k_exp = k_flat.repeat_interleave(groups, dim=0)  # [Hq, M*bs, D]
    v_exp = v_flat.repeat_interleave(groups, dim=0)
    scores = torch.einsum("hd,hsd->hs", q.float(), k_exp) * scale
    scores = scores.masked_fill(~valid_mask.unsqueeze(0), -1e9)
    probs = torch.softmax(scores, dim=-1)
    out = torch.einsum("hs,hsd->hd", probs, v_exp)
    return out.to(q.dtype)


class NoPEShadowKVStore:
    """ShadowKV (ICML 2025) low-rank HBM key compression + Host-DRAM V offload for NoPE."""

    def __init__(self, head_dim: int, rank: int = 32) -> None:
        if not (1 <= rank <= head_dim):
            raise ValueError(f"rank={rank} must be in [1, {head_dim}]")
        self.head_dim = int(head_dim)
        self.rank = int(rank)
        # Orthonormal basis U [D, rank] (initialized to truncated identity until fitted)
        self.basis = torch.eye(self.head_dim, self.rank, dtype=torch.float32)
        self._k_low: dict[int, torch.Tensor] = {}  # block_id -> [Hkv, bs, rank]
        self._v_host: dict[int, torch.Tensor] = {}  # block_id -> CPU [Hkv, bs, D]

    @torch.no_grad()
    def fit_basis(self, sample_keys: torch.Tensor) -> None:
        """Fit rank-``r`` right singular basis ``U_r [D, r]`` on stationary NoPE keys."""
        x = sample_keys.reshape(-1, self.head_dim).float()
        _, _, vh = torch.linalg.svd(x, full_matrices=False)
        self.basis = vh[: self.rank].t().contiguous()

    @torch.no_grad()
    def store_block(self, block_id: int, k_block: torch.Tensor, v_block: torch.Tensor) -> None:
        """Compress ``k_block [Hkv, bs, D]`` to rank-``r`` and offload ``v_block`` to CPU."""
        u = self.basis.to(k_block.device)
        self._k_low[int(block_id)] = (k_block.float() @ u).to(k_block.dtype)
        self._v_host[int(block_id)] = v_block.detach().to("cpu", non_blocking=False).contiguous()

    @torch.no_grad()
    def compression_ratio_k(self) -> float:
        return float(self.head_dim) / float(self.rank)

    @torch.no_grad()
    def sparse_attend(
        self,
        q: torch.Tensor,
        block_ids: list[int],
        top_m_blocks: int,
        softmax_scale: float | None = None,
    ) -> torch.Tensor:
        """Score blocks purely in low-rank K space, then fetch ONLY top-``M`` V blocks from host."""
        Hq, D = q.shape
        scale = (1.0 / math.sqrt(D)) if softmax_scale is None else float(softmax_scale)
        u = self.basis.to(q.device)
        q_low = q.float() @ u  # [Hq, rank]

        block_scores: list[float] = []
        for bid in block_ids:
            kl = self._k_low[int(bid)].float().to(q.device)  # [Hkv, bs, rank]
            Hkv = kl.shape[0]
            kl_exp = kl.repeat_interleave(Hq // Hkv, dim=0)
            s = (torch.einsum("hr,hsr->hs", q_low, kl_exp) * scale).amax().item()
            block_scores.append(s)

        n_blk = len(block_ids)
        k_sel = min(n_blk, max(1, int(top_m_blocks)))
        top_idx = sorted(
            range(n_blk), key=lambda i: block_scores[i], reverse=True
        )[:k_sel]
        top_idx.sort()

        # Reconstruct K and fetch V ONLY for the selected top-M blocks
        ks, vs = [], []
        for idx in top_idx:
            bid = int(block_ids[idx])
            k_rec = self._k_low[bid].float().to(q.device) @ u.t()
            v_blk = self._v_host[bid].float().to(q.device)
            ks.append(k_rec)
            vs.append(v_blk)

        k_cat = torch.cat(ks, dim=1)  # [Hkv, M*bs, D]
        v_cat = torch.cat(vs, dim=1)
        Hkv = k_cat.shape[0]
        groups = Hq // Hkv
        k_exp = k_cat.repeat_interleave(groups, dim=0)
        v_exp = v_cat.repeat_interleave(groups, dim=0)
        scores = torch.einsum("hd,hsd->hs", q.float(), k_exp) * scale
        probs = torch.softmax(scores, dim=-1)
        return torch.einsum("hs,hsd->hd", probs, v_exp).to(q.dtype)
