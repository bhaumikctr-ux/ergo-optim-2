# SPDX-License-Identifier: Apache-2.0
"""Wave-4 #10: Ergo-SWIFT Self-Speculative Decoding (SWA + Top-2 + LayerSkip).

Inspired by SWIFT (2025), LayerSkip (Meta, ACL 2024), Draft & Verify (2024), and
LongSpec (2025):

Requires **zero external draft weights, zero extra KV cache, and zero retraining**.
Exploits three structural fast-paths native to Amazon Ergo during drafting:
  1. **SWA-only drafting:** Temporarily caps the 16 global layers to SWA-512
     during draft steps so drafting runs in **O(1)** attention cost even at
     381K context!
  2. **Top-2 (or shared-only) MoE drafting:** Cuts routed expert weight HBM reads
     by 3-4x per draft step.
  3. **SWIFT middle-layer skipping:** Skips a configurable subset of intermediate
     decoder layers (preserving layer 0 dense + early/late global layers).

Full 64-layer, top-8, full-global Ergo then verifies all ``K`` drafted tokens in
one single parallel forward pass with exact rejection sampling — guaranteeing
**100% lossless target-model equivalence**.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch


@dataclass(frozen=True)
class ErgoSwiftDraftConfig:
    """Configuration for training-free Ergo-SWIFT self-speculative drafting."""

    skip_layers: frozenset[int] = frozenset()
    draft_top_k: int = 2
    draft_force_swa_window: int | None = 512
    num_draft_tokens: int = 4

    @classmethod
    def default_for_ergo(
        cls,
        num_layers: int = 64,
        keep_first: int = 4,
        keep_last: int = 4,
        skip_stride: int = 2,
        draft_top_k: int = 2,
        num_draft_tokens: int = 4,
    ) -> "ErgoSwiftDraftConfig":
        """Build a balanced SWIFT skip mask preserving early/late & global anchor layers."""
        skips: set[int] = set()
        for idx in range(keep_first, max(keep_first, num_layers - keep_last)):
            # Skip every `skip_stride`-th non-global middle layer by default
            is_global = ((idx + 1) % 4 == 0)
            if not is_global and (idx % skip_stride == 1):
                skips.add(idx)
        return cls(
            skip_layers=frozenset(skips),
            draft_top_k=int(draft_top_k),
            draft_force_swa_window=512,
            num_draft_tokens=int(num_draft_tokens),
        )


def verify_swift_draft_lossless(
    draft_tokens: list[int],
    verify_logits: torch.Tensor,
    temperature: float = 0.0,
    draft_probs: list[torch.Tensor] | None = None,
    generator: torch.Generator | None = None,
) -> tuple[list[int], int]:
    """Exact lossless verification of ``K`` SWIFT-drafted tokens against full Ergo.

    Args:
        draft_tokens: Length-``K`` list of drafted token IDs.
        verify_logits: ``[K + 1, V]`` logits from full 64-layer target Ergo at
            positions ``[t, t+1, ..., t+K]``.
        temperature: ``0.0`` for exact greedy verification; ``> 0.0`` for exact
            Leviathan et al. probabilistic rejection sampling.
        draft_probs: Required only when ``temperature > 0.0``: list of ``K``
            ``[V]`` probability tensors from the SWIFT draft passes.

    Returns:
        ``(accepted_tokens, num_draft_accepted)`` where ``len(accepted_tokens) ==
        num_draft_accepted + 1`` (always emitting 1 bonus/correction token).
    """
    K = len(draft_tokens)
    assert verify_logits.shape[0] == K + 1

    if temperature <= 0.0:
        target_preds = verify_logits.argmax(dim=-1).detach().cpu().tolist()
        accepted: list[int] = []
        n_acc = 0
        for i in range(K):
            if int(target_preds[i]) == int(draft_tokens[i]):
                accepted.append(int(draft_tokens[i]))
                n_acc += 1
            else:
                accepted.append(int(target_preds[i]))
                return accepted, n_acc
        # All K draft tokens accepted -> emit bonus token from position K
        accepted.append(int(target_preds[K]))
        return accepted, n_acc

    # Probabilistic exact rejection sampling (Leviathan et al. 2023)
    assert draft_probs is not None and len(draft_probs) == K
    inv_t = 1.0 / float(temperature)
    p_all = torch.softmax(verify_logits.float() * inv_t, dim=-1)
    accepted = []
    n_acc = 0
    for i in range(K):
        tok = int(draft_tokens[i])
        p_t = float(p_all[i, tok].item())
        q_t = max(1e-12, float(draft_probs[i][tok].item()))
        u = float(torch.rand((), generator=generator).item())
        if u <= min(1.0, p_t / q_t):
            accepted.append(tok)
            n_acc += 1
        else:
            # Sample from normalized residual max(0, p - q)
            res = torch.clamp(p_all[i] - draft_probs[i].float(), min=0.0)
            res_sum = float(res.sum().item())
            if res_sum > 1e-12:
                res = res / res_sum
            else:
                res = p_all[i]
            corr = int(torch.multinomial(res, num_samples=1, generator=generator).item())
            accepted.append(corr)
            return accepted, n_acc
    bonus = int(torch.multinomial(p_all[K], num_samples=1, generator=generator).item())
    accepted.append(bonus)
    return accepted, n_acc


def run_swift_speculative_step(
    root_token: int,
    draft_step_fn: Callable[[int, int], torch.Tensor],
    verify_fn: Callable[[list[int]], torch.Tensor],
    num_draft_tokens: int = 4,
) -> tuple[list[int], int]:
    """Execute one full Ergo-SWIFT draft + lossless target verify cycle (greedy)."""
    draft_tokens: list[int] = []
    cur = int(root_token)
    for step in range(int(num_draft_tokens)):
        logits = draft_step_fn(cur, step)
        cur = int(logits.argmax(dim=-1).item())
        draft_tokens.append(cur)
    verify_seq = [int(root_token), *draft_tokens]
    verify_logits = verify_fn(verify_seq)
    return verify_swift_draft_lossless(draft_tokens, verify_logits, temperature=0.0)
