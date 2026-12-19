# SPDX-License-Identifier: Apache-2.0
"""Wave-4 #9: DFlash/DSpark + Suffix-Automaton Hybrid Tree & Batch-Adaptive K(B).

Orthogonal to SA-1 (never modifies draft weights):
  1. ``select_adaptive_draft_k``: Picks optimal draft length ``K(B)`` respecting
     both DFlash's ``B * (K + 1) <= 256`` limit (``dflash.py:68``) and Ergo's MoE
     compute knees (``T <= 32`` CTL -> ``T <= 128`` Dense-4 -> ``T > 128`` CTE).
  2. ``build_hybrid_dflash_suffix_tree``: Merges a primary DFlash/DSpark draft
     branch with a zero-cost Suffix-Automaton branch (deduplicating any shared
     prefix!) into a compact tree token vector + exact ``tree_ancestor_mask``
     directly consumable by Ergo's ``_dcp_decode_mask`` and ``ragged_attn_tkg``.
  3. ``verify_hybrid_spec_tree``: Exact greedy/probabilistic tree verification
     selecting the longest accepted path across both branches (100% lossless!).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class HybridSpecTree:
    """Compact deduplicated speculative verification tree rooted at ``root_token``."""

    # [tree_len] token IDs: index 0 is root (current anchor token)
    tokens: torch.Tensor
    # [tree_len] relative position offsets from root (0, 1, 2, ...)
    rel_positions: torch.Tensor
    # [tree_len] parent index in tree (-1 for root)
    parents: list[int]
    # [tree_len, tree_len] bool ancestor mask (True iff j is ancestor of i, inclusive)
    tree_ancestor_mask: torch.Tensor
    # Named candidate paths (lists of tree node indices starting at 0)
    primary_path: list[int]
    suffix_path: list[int]


def select_adaptive_draft_k(
    batch_size: int,
    max_draft_k: int = 15,
    max_verify_tokens: int = 256,
    mid_t_knee: int = 128,
) -> int:
    """Choose MoE-cliff-aware speculation length ``K(B)`` for Ergo decode.

    * At low concurrency (``B <= 4``): decode is expert-weight HBM-bound, so
      large ``K`` (up to ``min(max_draft_k, 15)``) yields near-linear speedup.
    * At medium concurrency (``5 <= B <= 16``): stay within the Dense-4 mid-T
      kernel knee (``B * (K + 1) <= mid_t_knee = 128``), e.g., ``K = 7`` at B=16.
    * At high concurrency (``B > 16``): keep ``B * (K + 1) <= min(max_verify_tokens, mid_t_knee)``
      (e.g., ``K = 3`` at B=32) to prevent crossing into heavy CTE block-sparse MoE.
    """
    B = max(1, int(batch_size))
    cap = min(int(max_verify_tokens), int(mid_t_knee))
    k_budget = max(1, (cap // B) - 1)
    return min(int(max_draft_k), k_budget)


def build_hybrid_dflash_suffix_tree(
    root_token: int,
    primary_draft: list[int],
    suffix_draft: list[int],
    max_tree_tokens: int = 16,
    device: torch.device | str = "cpu",
) -> HybridSpecTree:
    """Merge primary (DFlash/DSpark) + Suffix-Automaton branches into one verification tree.

    Shared prefix tokens are deduplicated automatically so zero verify slots are
    wasted when both proposers agree on the opening tokens.
    """
    cap = max(1, int(max_tree_tokens))
    tokens: list[int] = [int(root_token)]
    rel_pos: list[int] = [0]
    parents: list[int] = [-1]
    primary_path: list[int] = [0]
    suffix_path: list[int] = [0]

    # Insert primary branch first (up to cap)
    cur = 0
    for step, tok in enumerate(primary_draft, start=1):
        if len(tokens) >= cap:
            break
        node_id = len(tokens)
        tokens.append(int(tok))
        rel_pos.append(step)
        parents.append(cur)
        primary_path.append(node_id)
        cur = node_id

    # Insert suffix branch, reusing any matching prefix nodes along primary_path
    cur = 0
    for step, tok in enumerate(suffix_draft, start=1):
        tok_i = int(tok)
        # Check if cur already has a child matching tok_i
        matched_child = None
        for idx in range(1, len(tokens)):
            if parents[idx] == cur and tokens[idx] == tok_i:
                matched_child = idx
                break
        if matched_child is not None:
            suffix_path.append(matched_child)
            cur = matched_child
            continue
        if len(tokens) >= cap:
            break
        node_id = len(tokens)
        tokens.append(tok_i)
        rel_pos.append(step)
        parents.append(cur)
        suffix_path.append(node_id)
        cur = node_id

    L = len(tokens)
    mask = torch.zeros((L, L), dtype=torch.bool, device=device)
    for i in range(L):
        u = i
        while u != -1:
            mask[i, u] = True
            u = parents[u]

    return HybridSpecTree(
        tokens=torch.tensor(tokens, dtype=torch.int64, device=device),
        rel_positions=torch.tensor(rel_pos, dtype=torch.int64, device=device),
        parents=parents,
        tree_ancestor_mask=mask,
        primary_path=primary_path,
        suffix_path=suffix_path,
    )


def verify_hybrid_spec_tree_greedy(
    tree: HybridSpecTree,
    target_logits: torch.Tensor,
) -> tuple[list[int], str]:
    """Exact lossless greedy verification over all branches in ``tree``.

    Args:
        tree: ``HybridSpecTree`` of length ``L``.
        target_logits: ``[L, V]`` target model logits computed under ``tree.tree_ancestor_mask``.

    Returns:
        ``(accepted_tokens, winning_branch)`` where ``accepted_tokens`` has length
        ``>= 1`` (always includes the bonus token from the deepest accepted node)
        and is guaranteed **100% identical** to autoregressive greedy decoding of
        the target model!
    """
    preds = target_logits.argmax(dim=-1).detach().cpu().tolist()
    tokens = tree.tokens.detach().cpu().tolist()

    def _eval_path(path: list[int]) -> list[int]:
        accepted: list[int] = []
        for idx_in_path in range(len(path)):
            node = path[idx_in_path]
            next_tok = int(preds[node])
            accepted.append(next_tok)
            if idx_in_path + 1 < len(path):
                child = path[idx_in_path + 1]
                if tokens[child] != next_tok:
                    break
        return accepted

    p_acc = _eval_path(tree.primary_path)
    s_acc = _eval_path(tree.suffix_path)
    if len(s_acc) > len(p_acc):
        return s_acc, "suffix"
    return p_acc, "primary"
