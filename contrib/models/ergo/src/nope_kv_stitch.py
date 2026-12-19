# SPDX-License-Identifier: Apache-2.0
"""Experimental NoPE Global-Layer Position-Independent KV Seam Stitcher for Ergo.

Ergo's 16 global layers have NO Rotary Positional Embeddings (NoPE: cos=1, sin=0),
while its 48 local layers attend strictly within a 512-token sliding window.
Consequently, cached global K/V blocks from a reusable file or tool-output chunk
require ZERO RoPE rotation when placed at a different token offset in a subagent
or RAG prompt — only the seam tokens (up to ``sliding_window`` tokens at each
segment boundary plus optional top-k high-deviation seam tokens per CacheBlend)
need selective recomputation.

NOTE: Strictly opt-in (``VLLM_NEURON_ERGO_NOPE_KV_STITCH=0``) and tagged
experimental/approximate because cross-chunk attention at non-seam interior
tokens is approximated by cached KV. Do NOT enable on strict lossless SA runs
without explicit accuracy sign-off.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class KVSegmentSpec:
    """One contiguous segment in a stitched prompt."""

    start_pos: int
    length: int
    cache_key: str | None  # None => cold segment (must be fully prefilled)


@dataclass(frozen=True)
class SeamPlan:
    """Exact token-index plan for NoPE global stitching + SWA seam refresh."""

    total_tokens: int
    recompute_positions: list[int]
    reusable_global_positions: list[int]
    recompute_fraction: float


class ErgoNoPEKVStitcher:
    """Plans and executes position-independent global-NoPE KV stitching."""

    def __init__(
        self,
        sliding_window: int = 512,
        seam_recompute_tokens: int = 64,
        global_layer_indices: list[int] | None = None,
    ) -> None:
        if sliding_window < 1:
            raise ValueError(f"sliding_window must be >= 1, got {sliding_window}")
        if seam_recompute_tokens < 0:
            raise ValueError(f"seam_recompute_tokens must be >= 0, got {seam_recompute_tokens}")
        self.sliding_window = sliding_window
        self.seam_recompute_tokens = seam_recompute_tokens
        self.global_layer_indices = global_layer_indices

    def plan_seam_recomputation(
        self,
        segments: list[KVSegmentSpec],
        available_cache_keys: set[str],
    ) -> SeamPlan:
        """Determine which token positions can reuse cached global-NoPE KV
        directly vs. which boundary/cold positions must be recomputed.

        Invariants:
          * Segment 0 (if cached) is a true prefix -> 0 seam tokens needed.
          * Any cold segment (``cache_key is None`` or cache miss) is 100% recomputed.
          * Any cached non-prefix segment (index > 0) recomputes its leading
            ``min(length, seam_recompute_tokens)`` seam tokens to patch cross-chunk
            attention while keeping the rest reusable with zero RoPE rotation.
          * The final ``sliding_window`` tokens of the full prompt are always
            marked for SWA window fidelity if preceded by a seam.
        """
        if not segments:
            return SeamPlan(0, [], [], 0.0)

        total = sum(s.length for s in segments)
        recompute_mask = [False] * total
        saw_seam = False

        for idx, seg in enumerate(segments):
            s0 = seg.start_pos
            s1 = s0 + seg.length
            is_hit = seg.cache_key is not None and seg.cache_key in available_cache_keys
            if not is_hit:
                for p in range(s0, s1):
                    recompute_mask[p] = True
                saw_seam = True
            elif idx > 0 and saw_seam:
                # Non-prefix cached chunk after a seam: refresh leading seam tokens
                seam_end = min(s1, s0 + self.seam_recompute_tokens)
                for p in range(s0, seam_end):
                    recompute_mask[p] = True

        # Ensure the trailing SWA window (last <= sliding_window tokens) is refreshed
        # whenever any seam occurred so the 48 SWA layers have exact local KV.
        if saw_seam and total > 0:
            swa_start = max(0, total - self.sliding_window)
            for p in range(swa_start, total):
                recompute_mask[p] = True

        recompute = [i for i, flag in enumerate(recompute_mask) if flag]
        reusable = [i for i, flag in enumerate(recompute_mask) if not flag]
        return SeamPlan(
            total_tokens=total,
            recompute_positions=recompute,
            reusable_global_positions=reusable,
            recompute_fraction=len(recompute) / float(max(1, total)),
        )

    @staticmethod
    def stitch_global_kv_no_rotation(
        cached_k: torch.Tensor,
        cached_v: torch.Tensor,
        dst_k: torch.Tensor,
        dst_v: torch.Tensor,
        dst_offset: int,
    ) -> None:
        """Copy cached global-NoPE K/V segment directly into ``dst_k/dst_v`` at
        ``dst_offset`` with ZERO RoPE rotation (valid strictly for NoPE layers)."""
        seg_len = cached_k.shape[0]
        if dst_offset < 0 or dst_offset + seg_len > dst_k.shape[0]:
            raise ValueError(
                f"Segment [{dst_offset}:{dst_offset + seg_len}] out of bounds for dst len {dst_k.shape[0]}"
            )
        with torch.no_grad():
            dst_k[dst_offset : dst_offset + seg_len].copy_(cached_k)
            dst_v[dst_offset : dst_offset + seg_len].copy_(cached_v)
