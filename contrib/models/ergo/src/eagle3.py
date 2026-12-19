# SPDX-License-Identifier: Apache-2.0
"""EXPERIMENTAL Eagle3 Draft Model scaffolding for Amazon Ergo (``Eagle3ErgoForCausalLM``).

.. warning::
   **Not serving-ready / intentionally unregistered.** This module is experimental
   scaffolding and is NOT registered in ``ergo_neuron.__init__`` so vLLM's
   ``EagleProposer`` cannot select it as a functional serving architecture yet.
   Full serving integration requires matching ``EagleProposer``'s
   ``from_configs(config=..., start_layer_idx=..., neuron_config=...)``,
   ``load_weights``, ``bind_kv_cache``, post-meta ``draft_group`` initialization,
   and ``SupportsEagle3`` target-model hooks.

Key features (Opt 10):
* Fuses 3 target ``aux_hidden_state_layers`` via ``fc`` (``[3*H -> H]``) plus
  current token embeddings.
* Lightweight 1-layer Ergo-style decoder (GQA + QK-norm + RoPE + sandwich
  RMSNorm & dense ReLU^2 MLP).
* Pruned draft vocabulary (``draft_vocab_size``, e.g. 16K-32K) with ``d2t``
  (``draft_to_target`` int32 offset buffer) mapping draft IDs back to Ergo's
  262,144 target vocabulary (~8x faster draft ``lm_head``).
* Small-group draft sharding (``draft_tp_size = 8``, stride-1 contiguous
  subgroups ``[[0..7], ..., [56..63]]`` on Trn2 LNC=2): replicates the ~25 MB
  draft weights across 8 groups (~3 MB/core) so every draft iteration runs
  8-rank AR instead of 64-rank AR.
"""

from __future__ import annotations

import logging

import torch
import torch.nn as nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

from vllm_neuron.model.kv_cache import KVSpec, LayerSpec
from vllm_neuron.model.neuron_config import NeuronConfig

from .config import ErgoConfig
from .model import ErgoRMSNorm, ErgoRotaryEmbedding, rms_norm_fp32
from .moe import relu2
from .prefill_comm import apply_half_split_rope, get_kv_replica_group

logger = logging.getLogger(__name__)


class Eagle3ErgoDraftLayer(nn.Module):
    """Single lightweight draft decoder layer sharded over ``draft_group`` (e.g. g=8)."""

    def __init__(self, config: ErgoConfig, draft_group, intermediate_size: int):
        super().__init__()
        H = config.hidden_size
        self.hidden_size = H
        self.head_dim = config.head_dim
        self.eps = config.rms_norm_eps
        self.dtype = config.torch_dtype
        self.scaling = self.head_dim**-0.5
        self.draft_group = draft_group
        self.draft_tp = draft_group.world_size

        nq = config.num_attention_heads
        nkv = config.num_key_value_heads
        assert nq % self.draft_tp == 0
        self.num_heads_per_rank = nq // self.draft_tp
        if self.draft_tp >= nkv:
            self.num_kv_heads_per_rank = 1
        else:
            self.num_kv_heads_per_rank = nkv // self.draft_tp
        self.num_kv_groups = self.num_heads_per_rank // self.num_kv_heads_per_rank
        self.q_size = self.num_heads_per_rank * self.head_dim
        self.kv_size = self.num_kv_heads_per_rank * self.head_dim
        self.qkv_split = [self.q_size, self.q_size + self.kv_size]

        self.input_layernorm = ErgoRMSNorm(H, self.eps)
        self.hidden_norm = ErgoRMSNorm(H, self.eps)
        # EAGLE3 concatenates [embed, hidden] -> 2*H input to QKV
        self.qkv_proj = nn.Parameter(
            torch.empty(2 * H, self.q_size + 2 * self.kv_size, dtype=self.dtype)
        )
        self.o_proj = nn.Parameter(torch.empty(self.q_size, H, dtype=self.dtype))
        self.q_norm_weight = nn.Parameter(torch.ones(self.head_dim, dtype=self.dtype))
        self.k_norm_weight = nn.Parameter(torch.ones(self.head_dim, dtype=self.dtype))

        self.post_attention_layernorm = ErgoRMSNorm(H, self.eps)
        assert intermediate_size % self.draft_tp == 0
        inter_local = intermediate_size // self.draft_tp
        self.mlp_up = nn.Parameter(torch.empty(H, inter_local, dtype=self.dtype))
        self.mlp_down = nn.Parameter(torch.empty(inter_local, H, dtype=self.dtype))

    def forward(
        self,
        embeds: torch.Tensor,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_cache: torch.Tensor | None = None,
        v_cache: torch.Tensor | None = None,
    ) -> torch.Tensor:
        residual = hidden_states.float()
        x_in = torch.cat(
            [
                self.input_layernorm(embeds).to(self.dtype),
                self.hidden_norm(hidden_states).to(self.dtype),
            ],
            dim=-1,
        )  # [T, 2*H]
        T = x_in.shape[0]
        qkv = x_in @ self.qkv_proj
        q, k, v = torch.tensor_split(qkv, self.qkv_split, dim=-1)
        q = apply_half_split_rope(
            rms_norm_fp32(
                q.view(T, self.num_heads_per_rank, self.head_dim),
                self.q_norm_weight,
                self.eps,
            ).to(self.dtype),
            cos,
            sin,
        ).transpose(0, 1)  # [Hq, T, D]
        k = apply_half_split_rope(
            rms_norm_fp32(
                k.view(T, self.num_kv_heads_per_rank, self.head_dim),
                self.k_norm_weight,
                self.eps,
            ).to(self.dtype),
            cos,
            sin,
        ).transpose(0, 1)
        v = v.view(T, self.num_kv_heads_per_rank, self.head_dim).transpose(0, 1)

        k_exp = k.repeat_interleave(self.num_kv_groups, dim=0)
        v_exp = v.repeat_interleave(self.num_kv_groups, dim=0)
        scores = torch.bmm(q.float(), k_exp.float().transpose(1, 2)) * self.scaling
        causal = torch.tril(torch.ones((T, T), dtype=torch.bool, device=x_in.device))
        scores = scores.masked_fill(~causal.unsqueeze(0), -1e4)
        attn_out = (
            torch.bmm(torch.softmax(scores, dim=-1), v_exp.float())
            .transpose(0, 1)
            .reshape(T, self.q_size)
            .to(self.dtype)
        )
        out = attn_out @ self.o_proj
        if self.draft_tp > 1:
            self.draft_group.all_reduce(out)
        h = residual + out.float()

        mlp_in = self.post_attention_layernorm(h).to(self.dtype)
        mlp_out = relu2(mlp_in @ self.mlp_up).to(self.dtype) @ self.mlp_down
        if self.draft_tp > 1:
            self.draft_group.all_reduce(mlp_out)
        return h + mlp_out.float()


class Eagle3ErgoForCausalLM(nn.Module):
    """EAGLE3 draft model for Amazon Ergo with small-group ``g=8`` sharding and pruned vocab."""

    def __init__(
        self,
        config: ErgoConfig,
        draft_vocab_size: int = 32768,
        draft_intermediate_size: int | None = None,
        draft_tp_size: int | None = None,
    ):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.target_vocab_size = config.vocab_size
        self.draft_vocab_size = draft_vocab_size
        H = config.hidden_size

        # Small-group draft sharding: default g=8 stride-1 subgroup when TP=64
        req_draft_tp = (
            draft_tp_size
            if draft_tp_size is not None
            else (
                config.neuron_config.draft_tp_size
                if config.neuron_config is not None and config.neuron_config.draft_tp_size
                else (8 if self.tp_group.world_size >= 8 and self.tp_group.world_size % 8 == 0 else self.tp_group.world_size)
            )
        )
        if req_draft_tp < self.tp_group.world_size and self.tp_group.world_size % req_draft_tp == 0:
            self.draft_group = get_kv_replica_group(self.tp_group, req_draft_tp)
        else:
            self.draft_group = self.tp_group
        self.draft_tp = self.draft_group.world_size

        assert draft_vocab_size % self.draft_tp == 0, (
            f"draft_vocab_size ({draft_vocab_size}) must be divisible by draft_tp ({self.draft_tp})"
        )
        self.draft_vocab_per_rank = draft_vocab_size // self.draft_tp

        # Target-to-draft 3-layer aux hidden-state fusion [3*H -> H]
        self.fc = nn.Linear(3 * H, H, bias=False, dtype=config.torch_dtype)
        inter = draft_intermediate_size or config.shared_intermediate_size
        self.layer = Eagle3ErgoDraftLayer(config, self.draft_group, inter)
        self.norm = ErgoRMSNorm(H, config.rms_norm_eps)
        self.rotary_emb = ErgoRotaryEmbedding(config)

        # Pruned draft LM head sharded over draft_group (g=8)
        self.lm_head = nn.Parameter(
            torch.empty(H, self.draft_vocab_per_rank, dtype=config.torch_dtype)
        )
        # draft-to-target vocabulary offset table: target_id = draft_id + d2t[draft_id]
        self.register_buffer(
            "d2t", torch.zeros(draft_vocab_size, dtype=torch.int32), persistent=True
        )
        self.embed_tokens: nn.Module | None = None  # shared from target ErgoModel

    @classmethod
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None = None):
        ergo_cfg = ErgoConfig.from_configs(hf_config, neuron_config)
        draft_vocab = int(getattr(hf_config, "draft_vocab_size", 32768))
        draft_inter = getattr(hf_config, "intermediate_size", None)
        return cls(
            ergo_cfg,
            draft_vocab_size=draft_vocab,
            draft_intermediate_size=draft_inter,
        )

    def map_draft_to_target(self, draft_ids: torch.Tensor) -> torch.Tensor:
        """Map pruned draft token IDs ``[... ]`` back to Ergo's 262,144 target vocab via ``d2t``."""
        idx = draft_ids.to(torch.long).clamp(0, self.draft_vocab_size - 1)
        return (draft_ids.to(torch.int32) + self.d2t[idx]).to(torch.int32)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | torch.Tensor,
        embeds: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one draft step.

        Returns:
            ``(target_token_ids [T] int32, next_hidden_fp32 [T, H])``.
        """
        if isinstance(aux_hidden_states, (list, tuple)):
            fused_in = torch.cat(
                [h.to(self.config.torch_dtype) for h in aux_hidden_states], dim=-1
            )
            hidden = self.fc(fused_in).float()
        else:
            hidden = aux_hidden_states.float()

        if embeds is None:
            if self.embed_tokens is None:
                raise RuntimeError("Eagle3ErgoForCausalLM requires embeds or shared embed_tokens")
            embeds = self.embed_tokens(input_ids).to(self.config.torch_dtype)

        cos, sin = self.rotary_emb(positions.to(torch.int32), dtype=self.config.torch_dtype)
        next_hidden = self.layer(embeds, hidden, cos, sin)
        normed = self.norm(next_hidden).to(self.config.torch_dtype)
        logits_local = normed @ self.lm_head  # [T, draft_vocab_per_rank]

        # Distributed argmax over the lightweight g=8 draft_group
        from vllm_neuron.nn.rejection_sampler import _distributed_argmax_sharded

        draft_ids = _distributed_argmax_sharded(logits_local, tp_group=self.draft_group)
        target_ids = self.map_draft_to_target(draft_ids)
        return target_ids, next_hidden

    def get_kv_spec(self) -> KVSpec:
        return KVSpec(
            layers=[
                LayerSpec(
                    name="draft_layer.0.self_attn",
                    num_kv_heads=self.layer.num_kv_heads_per_rank,
                    head_size=self.layer.head_dim,
                    dtype=self.layer.dtype,
                    sliding_window_size=None,
                    chunk_size=None,
                )
            ]
        )
