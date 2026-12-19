# SPDX-License-Identifier: Apache-2.0
"""Wave-4 #13: Reasoning-Boundary (</think>) CoT KV Hygiene & R-KV Compaction.

SemiAnalysis Claude Code traces (``semianalysis_cc_traces_weka_062126``) are
multi-turn agentic sessions with long ``<think>...</think>`` reasoning blocks.

Provides two cleanly separated capabilities:
  1. **100% Lossless Ephemeral-``<think>`` APC Hygiene (``ThinkAPCHygieneTracker``):**
     In multi-turn clients that omit previous turns' ``<think>...</think>`` text
     from subsequent prompts, KV blocks wholly inside a closed ``<think>`` span
     will NEVER hit Automatic Prefix Caching again — yet they pin global HBM blocks
     and evict real shared repo/system prefixes. Marking those closed CoT blocks
     as priority-reclaimable on request finish is **100% lossless**!

  2. **Opt-In Approximate Intra-Request R-KV / Expected-Attention Compaction
     (``compact_cot_global_kv``):**
     Upon ``</think>`` closure, scores KV tokens inside the closed reasoning span
     on the 16 global layers using closed-form Expected Attention (key norm +
     mean query alignment) minus a cosine-redundancy penalty (R-KV, 2025), retaining
     prompt + sinks + answer + top-budget CoT tokens.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class RequestThinkState:
    """Tracks open/closed ``<think>...</think>`` token spans for one request."""

    prompt_len: int
    in_think: bool = False
    think_start_pos: int | None = None
    closed_think_spans: list[tuple[int, int]] = field(default_factory=list)


class ThinkAPCHygieneTracker:
    """100% lossless tracker identifying KV blocks wholly inside closed ``<think>`` spans."""

    def __init__(
        self,
        think_start_token_id: int,
        think_end_token_id: int,
        block_size: int = 16,
    ) -> None:
        self.think_start_id = int(think_start_token_id)
        self.think_end_id = int(think_end_token_id)
        self.block_size = int(block_size)
        self._requests: dict[str, RequestThinkState] = {}

    def register_request(self, req_id: str, prompt_len: int) -> None:
        self._requests[req_id] = RequestThinkState(prompt_len=int(prompt_len))

    def on_generated_token(self, req_id: str, token_id: int, abs_pos: int) -> bool:
        """Update state on each generated token. Returns True when ``</think>`` closes."""
        st = self._requests.get(req_id)
        if st is None:
            return False
        tid = int(token_id)
        if tid == self.think_start_id and not st.in_think:
            st.in_think = True
            st.think_start_pos = int(abs_pos)
            return False
        if tid == self.think_end_id and st.in_think and st.think_start_pos is not None:
            st.closed_think_spans.append((st.think_start_pos, int(abs_pos) + 1))
            st.in_think = False
            st.think_start_pos = None
            return True
        return False

    def get_ephemeral_block_indices(self, req_id: str) -> list[int]:
        """Return logical KV block indices wholly contained inside closed ``<think>`` spans.

        Prompt blocks and any partially shared prompt/answer boundary blocks are
        **never** marked ephemeral, guaranteeing 100% lossless APC preservation
        for real shared prompt prefixes.
        """
        st = self._requests.get(req_id)
        if st is None or not st.closed_think_spans:
            return []
        bs = self.block_size
        ephemeral: list[int] = []
        for start, end in st.closed_think_spans:
            # First block starting at or after max(start, prompt_len)
            safe_start = max(start, st.prompt_len)
            first_full = (safe_start + bs - 1) // bs
            last_full_excl = end // bs
            for blk in range(first_full, last_full_excl):
                ephemeral.append(blk)
        return sorted(set(ephemeral))

    def finish_request(self, req_id: str) -> list[int]:
        """Return all priority-reclaimable ephemeral block indices and clear state."""
        blks = self.get_ephemeral_block_indices(req_id)
        self._requests.pop(req_id, None)
        return blks


@torch.no_grad()
def compact_cot_global_kv(
    k_seq: torch.Tensor,
    v_seq: torch.Tensor,
    prompt_len: int,
    think_span: tuple[int, int],
    cot_token_budget: int,
    recent_q_mean: torch.Tensor | None = None,
    redundancy_weight: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """R-KV + Expected-Attention compaction of a closed ``<think>`` span on global KV.

    Preserves 100% of ``[0 : prompt_len]`` and 100% of ``[think_end : S]`` (answer
    tokens), and selects the ``cot_token_budget`` most informative, non-redundant
    reasoning tokens inside ``[think_start : think_end]``.

    Args:
        k_seq, v_seq: ``[Hkv, S, D]`` global layer KV sequence.
        prompt_len: Prompt length (never compacted).
        think_span: ``(think_start, think_end)`` closed reasoning span.
        cot_token_budget: Maximum tokens to retain from ``think_span``.
        recent_q_mean: Optional ``[Hkv, D]`` expected/mean query vector.
        redundancy_weight: R-KV cosine-redundancy penalty lambda in ``[0, 1]``.

    Returns:
        ``(k_compacted [Hkv, S', D], v_compacted [Hkv, S', D], kept_indices [S'])``.
    """
    Hkv, S, D = k_seq.shape
    t0 = max(int(prompt_len), int(think_span[0]))
    t1 = min(S, int(think_span[1]))
    span_len = max(0, t1 - t0)
    budget = max(0, int(cot_token_budget))
    if span_len <= budget or span_len == 0:
        idx = torch.arange(S, dtype=torch.int64, device=k_seq.device)
        return k_seq, v_seq, idx

    k_cot = k_seq[:, t0:t1, :].float()  # [Hkv, span_len, D]
    # 1) Expected-Attention importance: query alignment (if provided) + L2 key norm
    if recent_q_mean is not None:
        qm = recent_q_mean.float().to(k_seq.device)  # [Hkv, D]
        importance = torch.einsum("hd,hsd->hs", qm, k_cot).mean(dim=0)  # [span_len]
    else:
        importance = k_cot.norm(dim=-1).mean(dim=0)  # [span_len]

    # 2) R-KV redundancy score: mean cosine similarity to immediate neighbors / span
    k_avg = k_cot.mean(dim=0)  # [span_len, D]
    k_unit = k_avg / (k_avg.norm(dim=-1, keepdim=True) + 1e-8)
    sim = k_unit @ k_unit.t()  # [span_len, span_len]
    sim.fill_diagonal_(0.0)
    redundancy = sim.clamp(min=0.0).mean(dim=-1)  # [span_len]

    # Normalize both terms (unbiased=False so span_len == 1 never yields NaN)
    imp_std = importance.std(unbiased=False).clamp(min=1e-6)
    red_std = redundancy.std(unbiased=False).clamp(min=1e-6)
    score = (importance - importance.mean()) / imp_std - float(redundancy_weight) * (
        (redundancy - redundancy.mean()) / red_std
    )

    if budget > 0:
        sel_rel = torch.topk(score, k=budget, largest=True).indices
        sel_rel, _ = torch.sort(sel_rel)
        sel_cot = sel_rel + t0
    else:
        sel_cot = torch.empty((0,), dtype=torch.int64, device=k_seq.device)

    prefix_idx = torch.arange(0, t0, dtype=torch.int64, device=k_seq.device)
    suffix_idx = torch.arange(t1, S, dtype=torch.int64, device=k_seq.device)
    kept = torch.cat([prefix_idx, sel_cot, suffix_idx], dim=0)
    return k_seq.index_select(1, kept), v_seq.index_select(1, kept), kept
