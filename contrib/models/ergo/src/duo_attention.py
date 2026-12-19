# SPDX-License-Identifier: Apache-2.0
"""Wave-4 #12: DuoAttention (ICLR 2025) Retrieval-vs-Streaming Head Split on Ergo.

Ergo already compresses 48/64 layers to SWA-512, leaving ONLY 16 global layers
x 8 KV heads = 128 global KV heads across the entire 1.1T model. Moreover, under
TP=64 / DCP=8, each KV head cleanly maps to one contiguous 8-core DCP group.

DuoAttention classifies each of the 128 global KV heads as either:
  * **Retrieval head** (full global context preserved)
  * **Streaming head** (constant-memory attention sinks + local window only!)

Converting 50% of global KV heads to streaming halves Ergo's entire global KV
footprint and long-context decode KV bandwidth — strictly opt-in and SA-6 safe
(never touches the 48 BF16 SWA layers or BF16 Q).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

import torch


@dataclass(frozen=True)
class DuoAttentionHeadMap:
    """Per-(global_layer, kv_head) retrieval vs. streaming classification."""

    # mapping: layer_idx -> tuple of bool (True = retrieval, False = streaming) of len num_kv_heads
    retrieval_mask: dict[int, tuple[bool, ...]]
    sink_tokens: int = 16
    recent_window: int = 512

    def is_retrieval(self, layer_idx: int, kv_head: int) -> bool:
        row = self.retrieval_mask.get(int(layer_idx))
        if row is None:
            return True
        return bool(row[int(kv_head)])

    def streaming_fraction(self) -> float:
        total = sum(len(v) for v in self.retrieval_mask.values())
        if total == 0:
            return 0.0
        streaming = sum(sum(1 for flag in v if not flag) for v in self.retrieval_mask.values())
        return float(streaming) / float(total)

    def to_dict(self) -> dict:
        return {
            "sink_tokens": self.sink_tokens,
            "recent_window": self.recent_window,
            "retrieval_mask": {str(k): list(v) for k, v in self.retrieval_mask.items()},
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DuoAttentionHeadMap":
        rm = {int(k): tuple(bool(x) for x in v) for k, v in data["retrieval_mask"].items()}
        return cls(
            retrieval_mask=rm,
            sink_tokens=int(data.get("sink_tokens", 16)),
            recent_window=int(data.get("recent_window", 512)),
        )


def load_duo_attention_map(path: str | Path) -> DuoAttentionHeadMap:
    with open(path, "r", encoding="utf-8") as f:
        return DuoAttentionHeadMap.from_dict(json.load(f))


def save_duo_attention_map(head_map: DuoAttentionHeadMap, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(head_map.to_dict(), f, indent=2)


def calibrate_duo_attention_heads(
    retrieval_scores: dict[int, list[float]],
    retrieval_ratio: float = 0.5,
    sink_tokens: int = 16,
    recent_window: int = 512,
) -> DuoAttentionHeadMap:
    """Classify the top ``retrieval_ratio`` fraction of global KV heads as retrieval heads.

    Args:
        retrieval_scores: ``layer_idx -> [score_h0, ..., score_h{Hkv-1}]`` measured
            offline on passkey/needle retrieval probes (higher = stronger long-range retrieval).
        retrieval_ratio: Fraction of global KV heads retained as full-context retrieval.
    """
    flat: list[tuple[float, int, int]] = []
    for layer_idx, scores in sorted(retrieval_scores.items()):
        for h, sc in enumerate(scores):
            flat.append((float(sc), int(layer_idx), int(h)))
    total = len(flat)
    n_keep = max(1, min(total, int(round(total * float(retrieval_ratio)))))
    flat.sort(key=lambda item: (-item[0], item[1], item[2]))
    keep_set = {(layer_idx, h) for _, layer_idx, h in flat[:n_keep]}

    mask: dict[int, tuple[bool, ...]] = {}
    for layer_idx, scores in sorted(retrieval_scores.items()):
        mask[int(layer_idx)] = tuple(
            (int(layer_idx), h) in keep_set for h in range(len(scores))
        )
    return DuoAttentionHeadMap(
        retrieval_mask=mask,
        sink_tokens=int(sink_tokens),
        recent_window=int(recent_window),
    )


def duo_global_decode_attention(
    q: torch.Tensor,
    k_seq: torch.Tensor,
    v_seq: torch.Tensor,
    layer_idx: int,
    kv_head_offset: int,
    head_map: DuoAttentionHeadMap,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """Apply DuoAttention (full context for retrieval heads, sink+window for streaming heads).

    Args:
        q: ``[Hq_local, D]`` decode query for this rank.
        k_seq, v_seq: ``[Hkv_local, S, D]`` full sequence keys and values.
        layer_idx: Global layer index.
        kv_head_offset: First global KV head owned by this rank.
        head_map: ``DuoAttentionHeadMap``.
    """
    Hq_local, D = q.shape
    Hkv_local, S, _ = k_seq.shape
    groups = Hq_local // Hkv_local
    scale = (1.0 / math.sqrt(D)) if softmax_scale is None else float(softmax_scale)

    outs = []
    for h_loc in range(Hkv_local):
        q_g = q[h_loc * groups : (h_loc + 1) * groups].float()  # [groups, D]
        k_h = k_seq[h_loc].float()  # [S, D]
        v_h = v_seq[h_loc].float()  # [S, D]
        global_h = kv_head_offset + h_loc
        if head_map.is_retrieval(layer_idx, global_h) or S <= (
            head_map.sink_tokens + head_map.recent_window
        ):
            scores = (q_g @ k_h.t()) * scale
            probs = torch.softmax(scores, dim=-1)
            outs.append(probs @ v_h)
        else:
            # Streaming head: ONLY attend to [0:sink_tokens] U [S-recent_window:S]
            sink_k = k_h[: head_map.sink_tokens]
            sink_v = v_h[: head_map.sink_tokens]
            rec_k = k_h[S - head_map.recent_window :]
            rec_v = v_h[S - head_map.recent_window :]
            k_str = torch.cat([sink_k, rec_k], dim=0)
            v_str = torch.cat([sink_v, rec_v], dim=0)
            scores = (q_g @ k_str.t()) * scale
            probs = torch.softmax(scores, dim=-1)
            outs.append(probs @ v_str)
    return torch.cat(outs, dim=0).to(q.dtype)
