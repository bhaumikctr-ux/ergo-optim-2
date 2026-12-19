# SPDX-License-Identifier: Apache-2.0
"""Amazon Ergo (ErgoForCausalLM) for Trainium 2.

Layout on one trn2.48xlarge (TP = 64 logical cores):

* Attention: TP head sharding, one Q head per core, KV heads copied 8x.
  Sliding-window layers (window 512, RoPE) and global layers (every 4th, no
  RoPE). The checkpoint's interleaved-pair RoPE is turned into the half-split
  RoPE the fork's kernels use by permuting each head's Q/K rows at load time
  (``_rope_perm``); q.k is unchanged by a shared permutation.
* Routed experts: expert parallel, 256 / TP experts per core, each expert whole,
  so its output RMSNorm runs locally. MXFP4 experts are stored as exact FP8 +
  one scale per output row (``mxfp4.py``).
* Shared expert and the layer-0 dense MLP: TP over the intermediate dim.
* Residual stream in fp32 with Ergo's sandwich norms and gated residual.
* Prefill runs sequence parallel (tokens split over cores between layers);
  decode keeps tokens replicated.

Reference for the maths: transformers ``models/ergo/modeling_ergo.py``.
"""

import hashlib
import logging
import math
import os

import numpy as np
import torch
from torch import nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from nkilib.core.utils.common_types import NormType
from vllm_neuron import envs
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec, paged_slot_indices
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.dtype_utils import FP8_CLAMP_MAX
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import ErgoConfig
from .moe import ErgoMoE, relu2

logger = logging.getLogger(__name__)

_FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)
_SHARD_LAYOUT = 1  # bump when a weight loader changes its output
_DCP_MASK_KEY = "_ergo_dcp_decode_mask"  # per-step local step_cache key
_ROPE_SLIDING_DECODE_KEY = "_ergo_rope_sliding_decode"  # shared across 48 sliding layers/step
_ROPE_GLOBAL_DECODE_KEY = "_ergo_rope_global_decode"  # shared across 16 global layers/step
_SINK_DECODE_KEY = "_ergo_dcp_decode_sink"  # shared across 16 global DCP layers/step


def _checkpoint_fingerprint(path: str) -> str:
    """Short id of a checkpoint: its real path plus the size and mtime of its config and index."""
    h = hashlib.sha1(os.path.realpath(path).encode())
    for name in ("config.json", "model.safetensors.index.json"):
        f = os.path.join(path, name)
        if os.path.exists(f):
            st = os.stat(f)
            h.update(f"{name}:{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()[:10]


# =============================================================================
# Norms, gates, RoPE
# =============================================================================


def rms_norm_fp32(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    x = x.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return x * weight.float() if weight is not None else x


class ErgoRMSNorm(nn.Module):
    """RMSNorm in fp32 with an fp32 weight (the checkpoint stores fp32)."""

    def __init__(self, hidden_size: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))
        self.eps = eps
        # Wave-4 #3: When weight is algebraically folded into the downstream linear
        # layer (e.g., input_layernorm -> qkv_proj, final_norm -> lm_head), run
        # parameter-free unit RMS scaling with zero weight DMA/multiply.
        self._folded_unit_rms = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._folded_unit_rms:
            return rms_norm_fp32(x, None, self.eps)
        return rms_norm_fp32(x, self.weight, self.eps)


def _gate_loader(which: str) -> SafetensorsWeightLoader:
    """Ergo's residual gate ``a * branch + b * residual`` from the learned
    ``w``: ``a = sigmoid(w)``, ``b = sqrt(1 + a) * exp(-softplus(w) / 2)``.
    Both are constants, so they are computed once at load."""

    def transform(slices, rank):
        w = slices[0][:].to(torch.float64)
        a = torch.sigmoid(w)
        if which == "branch":
            return a.float()
        return (torch.sqrt(1.0 + a) * torch.exp(-0.5 * nn.functional.softplus(w))).float()

    return SafetensorsWeightLoader(transform=transform)


class ErgoResidualGate(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.branch = nn.Parameter(torch.zeros(hidden_size, dtype=torch.float32))
        self.residual = nn.Parameter(torch.zeros(hidden_size, dtype=torch.float32))
        self._branch_folded = False
        set_weight_loader(self.branch, _gate_loader("branch"))
        set_weight_loader(self.residual, _gate_loader("residual"))

    def forward(self, branch: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        if self._branch_folded:
            return branch + self.residual * residual
        return self.branch * branch + self.residual * residual


def _rope_perm(head_dim: int) -> torch.Tensor:
    """Interleaved pairs (0,1),(2,3),... -> halves: new j <- old 2j, new j+D/2 <- old 2j+1.

    Always on CPU: loaders are built in ``__init__``, which the runner calls
    under ``torch.device("meta")``. A meta index silently gives zeros.
    """
    cpu = torch.device("cpu")
    return torch.cat([torch.arange(0, head_dim, 2, device=cpu), torch.arange(1, head_dim, 2, device=cpu)])


def _rope_tables(theta: float, head_dim: int) -> tuple[torch.Tensor, ...]:
    """cos/sin of f_i * (1024 * h) and f_i * l, h, l in [0, 1024), made in float64.

    The device then only multiplies and adds table rows (angle addition), so
    positions up to 1M keep ~1e-7 phase error, like the reference's fp64
    angles, and no large-argument sin/cos runs on the device.
    """
    inv = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
    idx = np.arange(1024, dtype=np.float64)[:, None]
    hi, lo = idx * 1024.0 * inv[None, :], idx * inv[None, :]
    return tuple(
        torch.tensor(t, dtype=torch.float32)
        for t in (np.cos(hi), np.sin(hi), np.cos(lo), np.sin(lo))
    )


class ErgoRotaryEmbedding(nn.Module):
    """Half-split cos/sin ``[T, head_dim]`` (``cat(freqs, freqs)`` layout).

    The tables are buffers (not module-level state) so torch.compile sees plain
    graph inputs and installs no guards on Python containers.
    """

    _NAMES = ("cos_hi", "sin_hi", "cos_lo", "sin_lo")

    def __init__(self, config: ErgoConfig):
        super().__init__()
        self.theta, self.head_dim = config.rope_theta, config.head_dim
        for name, t in zip(self._NAMES, _rope_tables(self.theta, self.head_dim)):
            self.register_buffer(name, t, persistent=False)

    def materialize(self) -> None:
        """(Re)build the tables as real CPU tensors. The runner builds the model
        on the meta device, so the buffers made in __init__ hold no data."""
        for name, t in zip(self._NAMES, _rope_tables(self.theta, self.head_dim)):
            setattr(self, name, t)

    def forward(self, positions: torch.Tensor, dtype: torch.dtype):
        # Clamp to [0, 1024*1024 - 1] so negative padding sentinels (-1) or
        # extreme positions never yield lo < 0 or lo >= 1024 in index_select.
        pos = positions.to(torch.int64).clamp(0, 1024 * 1024 - 1)
        hi = torch.div(pos, 1024, rounding_mode="floor")
        lo = pos - hi * 1024
        ch, sh = self.cos_hi.index_select(0, hi), self.sin_hi.index_select(0, hi)
        cl, sl = self.cos_lo.index_select(0, lo), self.sin_lo.index_select(0, lo)
        cos = ch * cl - sh * sl
        sin = sh * cl + ch * sl
        cos = torch.cat((cos, cos), dim=-1)
        sin = torch.cat((sin, sin), dim=-1)
        return cos.to(dtype), sin.to(dtype)


# =============================================================================
# Attention
# =============================================================================


class ErgoAttention(nn.Module):
    """GQA 64 Q / 8 KV heads, head_dim 128, QK-norm, TP head sharding.

    Sliding layers: window 512, RoPE. Global layers: whole context, no RoPE
    (an identity rotation, cos=1 / sin=0, keeps one kernel path for both).
    """

    def __init__(self, config: ErgoConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_name = f"layers.{layer_idx}.self_attn"
        self.head_dim = config.head_dim
        self.hidden_size = config.hidden_size
        self.dtype = config.torch_dtype
        self.scaling = config.head_dim**-0.5
        self.eps = config.rms_norm_eps
        self.sliding_window = config.sliding_window if config.is_sliding(layer_idx) else None
        # Immutable flag: global layers are ALWAYS NoPE even if SWIFT drafting
        # temporarily enforces a local sliding window during draft steps.
        self.use_rope = self.sliding_window is not None

        self.tp_group = get_tp_group()
        self.world_size = tp = self.tp_group.world_size
        nq, nkv = config.num_attention_heads, config.num_key_value_heads
        assert nq % tp == 0, f"{nq} Q heads do not split over TP={tp}"
        self.num_heads_per_rank = nq // tp
        if tp >= nkv:
            assert tp % nkv == 0
            self.num_kv_heads_per_rank = 1
            self.num_kv_replicas = tp // nkv
        else:
            assert nkv % tp == 0
            self.num_kv_heads_per_rank = nkv // tp
            self.num_kv_replicas = 1
        self.num_kv_groups = self.num_heads_per_rank // self.num_kv_heads_per_rank
        self.q_size = self.num_heads_per_rank * self.head_dim
        self.kv_size = self.num_kv_heads_per_rank * self.head_dim
        self.qkv_split = [self.q_size, self.q_size + self.kv_size]

        # DCP: the TP ranks that share one KV head (consecutive ranks, the vLLM
        # DCP group) each keep 1/dcp of the tokens instead of a full copy.
        # Only global layers: vLLM keeps sliding-window KV replicated.
        from vllm.distributed.parallel_state import get_dcp_group

        dcp = get_dcp_group()
        self.dcp_size = dcp.world_size if self.sliding_window is None else 1
        self.dcp_group = dcp if self.dcp_size > 1 else None
        if self.dcp_size > 1:
            assert self.num_kv_replicas % self.dcp_size == 0
        self.apply_prefill_dcp = bool(
            config.neuron_config is not None
            and config.neuron_config.apply_prefill_dcp
            and self.dcp_size > 1
            and self.sliding_window is None
        )
        # Opt 5 KV-replica group is initialized post-meta via
        # ErgoForCausalLM.initialize_runtime_process_groups(), before weight
        # loading and graph extraction. Never construct process groups under
        # torch.device("meta") or inside a TorchDynamo-traced forward.
        self.kv_replica_group = None
        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, self.q_size + 2 * self.kv_size, dtype=self.dtype)
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(self.q_size, self.hidden_size, dtype=self.dtype)
        )
        # Kernel-side gammas are bf16; the checkpoint's are fp32 (rounded once).
        self.q_norm_weight = nn.Parameter(torch.ones(self.head_dim, dtype=self.dtype))
        self.k_norm_weight = nn.Parameter(torch.ones(self.head_dim, dtype=self.dtype))

        self.k_cache = None
        self.v_cache = None
        self.fp8_packed = False
        self.k_scale = None
        self.v_scale = None
        self.k_scale_float = 1.0
        self.v_scale_float = 1.0
        # Wave-4 #11 & #12: Optional NoPE Quest index, ShadowKV store, DuoAttention map
        self.quest_index = None
        self.shadow_kv_store = None
        self.duo_head_map = None
        self.kv_head_offset = (
            (self.tp_group.rank_in_group // self.num_kv_replicas) * self.num_kv_heads_per_rank
            if self.num_kv_replicas > 1
            else self.tp_group.rank_in_group * self.num_kv_heads_per_rank
        )
        self._setup_weight_loaders(nq, nkv)

    def _setup_weight_loaders(self, nq: int, nkv: int):
        D, hpr, kvpr = self.head_dim, self.num_heads_per_rank, self.num_kv_heads_per_rank
        reps, perm = self.num_kv_replicas, _rope_perm(self.head_dim)

        def qkv(slices, rank):
            # wqkv rows: [Q heads 0..63 | K heads 0..7 | V heads 0..7], each 128 rows.
            w = slices[0]
            q0 = rank * hpr
            kv0 = (rank // reps) * kvpr if reps > 1 else rank * kvpr
            q = w[q0 * D : (q0 + hpr) * D, :]
            k = w[(nq + kv0) * D : (nq + kv0 + kvpr) * D, :]
            v = w[(nq + nkv + kv0) * D : (nq + nkv + kv0 + kvpr) * D, :]
            q = q.reshape(hpr, D, -1)[:, perm].reshape(hpr * D, -1)
            k = k.reshape(kvpr, D, -1)[:, perm].reshape(kvpr * D, -1)
            return torch.cat([q, k, v], dim=0).t().contiguous()

        def o_proj(slices, rank):
            # wo [H, nq*D]: this rank's heads are input columns.
            return slices[0][:, rank * hpr * D : (rank + 1) * hpr * D].t().contiguous()

        def qk_norm(slices, rank):
            return slices[0][:][perm].to(self.dtype)

        set_weight_loader(self.qkv_proj_weight, SafetensorsWeightLoader(transform=qkv))
        set_weight_loader(self.o_proj_weight, SafetensorsWeightLoader(transform=o_proj))
        set_weight_loader(self.q_norm_weight, SafetensorsWeightLoader(transform=qk_norm))
        set_weight_loader(self.k_norm_weight, SafetensorsWeightLoader(transform=qk_norm))

    # -- helpers --------------------------------------------------------------

    def is_kv_group_prefill_eligible(self) -> bool:
        """Return True when this layer is statically eligible for KV-group prefill."""
        return bool(
            envs.VLLM_NEURON_ERGO_KV_GROUP_PREFILL
            and self.dcp_size == 1
            and self.num_kv_replicas > 1
        )

    def initialize_kv_replica_group(self, kv_replica_group=None):
        """Assign or initialize the shared KV-replica group outside meta/tracing.

        Idempotent: returns the existing group if already initialized.
        """
        if not self.is_kv_group_prefill_eligible():
            self.kv_replica_group = None
            return None
        if self.kv_replica_group is not None:
            return self.kv_replica_group
        if kv_replica_group is not None:
            self.kv_replica_group = kv_replica_group
            return self.kv_replica_group
        from .prefill_comm import get_kv_replica_group

        self.kv_replica_group = get_kv_replica_group(
            self.tp_group, self.num_kv_replicas, dcp_group=self.dcp_group
        )
        return self.kv_replica_group

    def _rope(self, position_embeddings):
        cos, sin = position_embeddings
        if not self.use_rope:  # global layer: no RoPE
            return torch.ones_like(cos), torch.zeros_like(sin)
        return cos, sin

    def _write_kv(self, k, v, slot_mapping, block_size: int, prescaled: bool = False):
        """Write rows in head-major (head, token) order into the paged cache.

        Handles both standard 4-D ``[num_blocks, kv_heads, block_size, head_dim]``
        and packed-FP8 5-D ``[num_blocks, kv_heads, block_size // 2, head_dim, 2]``
        K layouts (odd/even positions safely redirected via ``paged_slot_indices``
        so partial-accept spec decode and DCP null-block slot 0 never corrupt live blocks).
        """
        nkh, D = self.num_kv_heads_per_rank, self.head_dim
        if self.k_cache.dtype in _FP8_DTYPES and not prescaled:
            k_in = k.reshape(-1, D)
            v_in = v.reshape(-1, D)
            if self.k_scale is not None:
                k_in = k_in * self.k_scale
            if self.v_scale is not None:
                v_in = v_in * self.v_scale
            k_flat = k_in.clamp(-FP8_CLAMP_MAX, FP8_CLAMP_MAX)
            v_flat = v_in.clamp(-FP8_CLAMP_MAX, FP8_CLAMP_MAX)
        else:
            k_flat, v_flat = k.reshape(-1, D), v.reshape(-1, D)
        blocks, pos = paged_slot_indices(slot_mapping, block_size, self.k_cache.shape[0])
        heads = torch.arange(nkh, dtype=torch.long, device=k.device).repeat_interleave(
            slot_mapping.shape[0]
        )
        blocks_rep = blocks.repeat(nkh)
        pos_rep = pos.repeat(nkh)
        if self.fp8_packed and self.k_cache.dim() == 5:
            # Packed FP8 K layout: [num_blocks, kv_heads, block_size // 2, head_dim, 2].
            # Use Neuron's pair-aligned scatter_packed_k (single-lane k_cache[..., p%2]
            # does not lower on the Neuron backend).
            from vllm_neuron.functional.attention.attention_decode import (
                scatter_packed_k,
            )

            scatter_packed_k(
                self.k_cache,
                k_flat.to(self.k_cache.dtype),
                blocks_rep,
                heads,
                pos_rep,
            )
        else:
            self.k_cache.index_put_((blocks_rep, heads, pos_rep), k_flat.to(self.k_cache.dtype))
        self.v_cache.index_put_((blocks_rep, heads, pos_rep), v_flat.to(self.v_cache.dtype))
        # Wave-4 #11a (Audit Fix #5): Incrementally update NoPE Quest (k_min, k_max)
        # block bounds ONLY outside torch.compile (torch.unique/.item() cannot trace).
        if (
            self.sliding_window is None
            and envs.VLLM_NEURON_ERGO_NOPE_QUEST_TOPK > 0
            and not self.fp8_packed
            and self.k_cache.dim() == 4
            and not torch.compiler.is_compiling()
        ):
            if self.quest_index is None:
                from .nope_sparse_kv import NoPEQuestBlockIndex

                self.quest_index = NoPEQuestBlockIndex(
                    num_blocks=self.k_cache.shape[0],
                    num_kv_heads=self.k_cache.shape[1],
                    head_dim=self.head_dim,
                    device=self.k_cache.device,
                )
            self.quest_index.update_from_kv_write(k_flat, blocks_rep, heads, pos_ids=pos_rep)

    # -- forward --------------------------------------------------------------

    def forward(
        self,
        hidden_states,
        positions,
        position_embeddings,
        attn_metadata,
        is_decode,
        step_cache: dict | None = None,
    ):
        md = attn_metadata[self.layer_name]
        if md.get("is_mixed_ride_along", False):
            return self.forward_mixed_decode(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        if is_decode:
            return self.forward_decode(
                hidden_states,
                positions,
                position_embeddings,
                attn_metadata,
                step_cache=step_cache,
            )
        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return self.forward_prefill(hidden_states, position_embeddings, attn_metadata)

    def _ride_along_prompt_attention(
        self,
        hidden_ra: torch.Tensor,
        positions_ra: torch.Tensor,
        cos_ra: torch.Tensor,
        sin_ra: torch.Tensor,
        md: dict,
    ) -> torch.Tensor:
        """Compute causal + prior-KV attention for the single C_r-token ride-along prompt
        in a mixed decode step (replicated across all 64 cores; supports SWA & DCP=8)."""
        from .prefill_comm import apply_half_split_rope

        C_r = hidden_ra.shape[0]
        D = self.head_dim
        block_size = md["block_size"]
        x = hidden_ra.to(self.dtype)
        qkv = x @ self.qkv_proj_weight
        q, k, v = torch.tensor_split(qkv, self.qkv_split, dim=-1)
        q = q.view(C_r, self.num_heads_per_rank, D)
        k = k.view(C_r, self.num_kv_heads_per_rank, D)
        v = v.view(C_r, self.num_kv_heads_per_rank, D)
        q = rms_norm_fp32(q, self.q_norm_weight, self.eps).to(self.dtype)
        k = rms_norm_fp32(k, self.k_norm_weight, self.eps).to(self.dtype)
        if not (not self.use_rope and envs.VLLM_NEURON_ERGO_NOPE_SHORT_CIRCUIT):
            q = apply_half_split_rope(q, cos_ra, sin_ra)
            k = apply_half_split_rope(k, cos_ra, sin_ra)
        q = q.transpose(0, 1)  # [Hq, C_r, D]
        k = k.transpose(0, 1)  # [Hkv, C_r, D]
        v = v.transpose(0, 1)  # [Hkv, C_r, D]

        # Gather prior KV blocks BEFORE writing the new ride-along tokens so an
        # SWA ring-buffer write can never overwrite live prior tokens in the window.
        ra_bt = md["ride_along_block_table"]  # [1, max_blocks] or [max_blocks]
        ra_bt_1d = ra_bt.reshape(-1).clamp(min=0).to(torch.long)
        n_blocks = ra_bt_1d.shape[0]
        if self.fp8_packed and self.k_cache.dim() == 5:
            # Unpack [n_blocks, Hkv, block_size//2, D, 2] -> [Hkv, n_blocks*block_size, D]
            k_blk = self.k_cache.index_select(0, ra_bt_1d).float() / self.k_scale_float
            k_blk = k_blk.permute(1, 0, 2, 4, 3).reshape(
                self.num_kv_heads_per_rank, n_blocks * block_size, D
            )
        else:
            k_blk = (
                self.k_cache.index_select(0, ra_bt_1d)
                .float()
                .transpose(0, 1)
                .reshape(self.num_kv_heads_per_rank, n_blocks * block_size, D)
            )
            if self.k_cache.dtype in _FP8_DTYPES:
                k_blk = k_blk / self.k_scale_float
        v_blk = (
            self.v_cache.index_select(0, ra_bt_1d)
            .float()
            .transpose(0, 1)
            .reshape(self.num_kv_heads_per_rank, n_blocks * block_size, D)
        )
        if self.v_cache.dtype in _FP8_DTYPES:
            v_blk = v_blk / self.v_scale_float

        ra_slots = md["ride_along_slot_mapping"]
        self._write_kv(k, v, ra_slots, block_size)

        prior_len = max(0, int(md.get("ride_along_cached_seq_len", 0)))
        swa_off = int(md.get("ride_along_swa_kv_pos_offset", 0))
        if self.dcp_size > 1:
            W = self.dcp_size
            R = self.dcp_group.rank_in_group_tensor.to(torch.int64)
            vblock = block_size * W
            full = prior_len // vblock
            rem = prior_len - full * vblock
            local_filled = full * block_size + torch.clamp(
                rem - R * block_size, min=0, max=block_size
            )
            owner = (rem // block_size) % W
            is_owner = (owner == R).float()
        else:
            local_filled = torch.tensor(
                max(0, prior_len - swa_off), dtype=torch.int64, device=x.device
            )
            is_owner = torch.tensor(1.0, dtype=torch.float32, device=x.device)

        S_kv = k_blk.shape[1]
        k_prior = k_blk.repeat_interleave(self.num_kv_groups, dim=0)  # [Hq, S_kv, D]
        v_prior = v_blk.repeat_interleave(self.num_kv_groups, dim=0)
        k_act = k.float().repeat_interleave(self.num_kv_groups, dim=0)
        v_act = v.float().repeat_interleave(self.num_kv_groups, dim=0)
        qf = q.float()

        # Scores against prior KV + causal active [C_r, C_r]
        s_prior = torch.bmm(qf, k_prior.transpose(1, 2)) * self.scaling  # [Hq, C_r, S_kv]
        kv_pos = torch.arange(S_kv, device=x.device, dtype=torch.int64)
        valid_prior = (kv_pos.unsqueeze(0) < local_filled.reshape(1, 1)).expand(C_r, S_kv)
        if self.sliding_window is not None:
            # Keep only tokens within [pos_q - window + 1, pos_q]
            q_pos = positions_ra.to(torch.int64).unsqueeze(1)  # [C_r, 1]
            abs_kv_pos = kv_pos.unsqueeze(0) + swa_off
            valid_prior = valid_prior & (abs_kv_pos >= (q_pos - self.sliding_window + 1))
        s_prior = s_prior.masked_fill(~valid_prior.unsqueeze(0), -1e4)

        s_act = torch.bmm(qf, k_act.transpose(1, 2)) * self.scaling  # [Hq, C_r, C_r]
        causal = torch.tril(torch.ones((C_r, C_r), dtype=torch.bool, device=x.device))
        if self.dcp_size > 1:
            valid_act = causal & (is_owner > 0.5)
        else:
            valid_act = causal
        s_act = s_act.masked_fill(~valid_act.unsqueeze(0), -1e4)

        scores = torch.cat([s_prior, s_act], dim=-1)  # [Hq, C_r, S_kv + C_r]
        valid_all = torch.cat([valid_prior, valid_act], dim=-1).unsqueeze(0)  # [1, C_r, S_kv + C_r]
        vals = torch.cat([v_prior, v_act], dim=1)  # [Hq, S_kv + C_r, D]

        if self.dcp_size > 1:
            # Exact online LSE merge across DCP group; explicitly zero masked
            # weights so empty ranks (local_filled == 0, is_owner == 0) never
            # multiply exp(0)=1.0 against uninitialized v_prior slots.
            local_m = scores.max(dim=-1, keepdim=True).values  # [Hq, C_r, 1]
            local_exp = torch.exp(scores - local_m) * valid_all.to(torch.float32)
            local_l = local_exp.sum(dim=-1, keepdim=True)  # [Hq, C_r, 1]
            local_o = torch.bmm(local_exp, vals)  # [Hq, C_r, D]

            global_m = local_m.clone()
            torch.distributed.all_reduce(
                global_m, op=torch.distributed.ReduceOp.MAX, group=self.dcp_group.device_group
            )
            scale_m = torch.exp(local_m - global_m)
            l_scaled = local_l * scale_m
            o_scaled = local_o * scale_m
            torch.distributed.all_reduce(
                l_scaled, op=torch.distributed.ReduceOp.SUM, group=self.dcp_group.device_group
            )
            torch.distributed.all_reduce(
                o_scaled, op=torch.distributed.ReduceOp.SUM, group=self.dcp_group.device_group
            )
            attn_out = (o_scaled / (l_scaled + 1e-20)).transpose(0, 1).reshape(C_r, self.q_size)
        else:
            row_m = scores.max(dim=-1, keepdim=True).values
            exp_s = torch.exp(scores - row_m) * valid_all.to(torch.float32)
            probs = exp_s / (exp_s.sum(dim=-1, keepdim=True) + 1e-20)
            attn_out = torch.bmm(probs, vals).transpose(0, 1).reshape(C_r, self.q_size)

        return (attn_out.to(self.dtype) @ self.o_proj_weight)

    def forward_mixed_decode(self, hidden_states, positions, position_embeddings, attn_metadata):
        """Opt 8 (K9): Mixed decode + ride-along prefill step (T = T_dec + C_r <= 128)."""
        md = attn_metadata[self.layer_name]
        T_dec = int(md["ride_along_decode_tokens"])
        cos, sin = self._rope(position_embeddings)

        # Wave-4 #8b (Audit Fix #9): POD-Attention unified hybrid prefill+decode path.
        # Strictly guarded to T_dec == 1 because the single-table POD kernel reads
        # bt[0]; multi-sequence batches (T_dec > 1) MUST use per-sequence block tables!
        if (
            envs.VLLM_NEURON_ERGO_POD_ATTENTION
            and T_dec == 1
            and self.dcp_size == 1
            and self.sliding_window is None
            and int(md.get("ride_along_cached_seq_len", 0)) == 0
            and md["block_table_tensor"].shape[0] == T_dec
            and self.num_heads_per_rank == self.num_kv_heads_per_rank == 1
            and self.head_dim == 128
            and (md["block_table_tensor"].shape[1] * md["block_size"]) % 128 == 0
            and (md["block_table_tensor"].shape[1] * md["block_size"]) <= 512
        ):
            from .kernels.pod_attention import (
                ergo_pod_hybrid_attn_kernel,
                pod_hybrid_attention_reference,
            )

            C_r = hidden_states.shape[0] - T_dec
            bs = md["block_size"]
            bt = md["block_table_tensor"]
            S_kv = bt.shape[1] * bs
            x_all = hidden_states.to(self.dtype)
            qkv = x_all @ self.qkv_proj_weight
            q_all, k_all, v_all = torch.tensor_split(qkv, self.qkv_split, dim=-1)
            q_all = rms_norm_fp32(
                q_all.view(-1, 1, self.head_dim), self.q_norm_weight, self.eps
            ).to(self.dtype).squeeze(1)
            k_all = rms_norm_fp32(
                k_all.view(-1, 1, self.head_dim), self.k_norm_weight, self.eps
            ).to(self.dtype).squeeze(1)
            v_all = v_all.view(-1, self.head_dim)
            # Write new KV for both decode and ride-along
            self._write_kv(k_all.unsqueeze(0), v_all.unsqueeze(0), md["slot_mapping"], bs)
            # Gather decode KV rows (uniform single-table view for POD kernel)
            bt_flat = bt[0].clamp(min=0).to(torch.long)
            k_dec_kv = self.k_cache.index_select(0, bt_flat).squeeze(1).reshape(S_kv, self.head_dim)
            v_dec_kv = self.v_cache.index_select(0, bt_flat).squeeze(1).reshape(S_kv, self.head_dim)
            kv_idx = torch.arange(S_kv, device=x_all.device).unsqueeze(0)
            dec_valid = kv_idx <= positions[:T_dec].to(torch.int64).unsqueeze(1)
            dec_mask = torch.where(dec_valid, 0.0, -1e4).to(torch.float32)

            use_nki_pod = (
                not envs.VLLM_NEURON_CPU_MODE
                and (x_all.device.type != "cpu" or os.environ.get("NKI_SIMULATOR", "0") == "1")
            )
            if use_nki_pod:
                from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

                out_p, out_d = wrap_nki(ergo_pod_hybrid_attn_kernel)[2](
                    q_prefill=q_all[T_dec:].contiguous(),
                    k_prefill=k_all[T_dec:].contiguous(),
                    v_prefill=v_all[T_dec:].contiguous(),
                    q_decode=q_all[:T_dec].contiguous(),
                    k_decode_all=k_dec_kv.to(self.dtype).contiguous(),
                    v_decode_all=v_dec_kv.to(self.dtype).contiguous(),
                    decode_mask=dec_mask.contiguous(),
                    softmax_scale=self.scaling,
                )
            else:
                out_p, out_d = pod_hybrid_attention_reference(
                    q_prefill=q_all[T_dec:],
                    k_prefill=k_all[T_dec:],
                    v_prefill=v_all[T_dec:],
                    q_decode=q_all[:T_dec],
                    k_decode_all=k_dec_kv.to(self.dtype),
                    v_decode_all=v_dec_kv.to(self.dtype),
                    decode_mask=dec_mask,
                    softmax_scale=self.scaling,
                )
            out_pod = torch.cat([out_d, out_p], dim=0).to(self.dtype) @ self.o_proj_weight
            if self.world_size > 1:
                from .prefill_comm import ergo_all_reduce

                out_pod = ergo_all_reduce(out_pod, self.tp_group)
            return out_pod

        # Slice decode tokens [0 : T_dec] and ride-along prompt tokens [T_dec : T]
        h_dec = hidden_states[:T_dec]
        pos_dec = positions[:T_dec]
        pe_dec = (position_embeddings[0][:T_dec], position_embeddings[1][:T_dec])
        # Temporarily build decode-only metadata slice (skipping inner all_reduce)
        dec_md = dict(md)
        dec_md["slot_mapping"] = md["slot_mapping"][:T_dec]
        dec_md["is_mixed_ride_along"] = False
        dec_md["_skip_tp_all_reduce"] = True
        sub_attn_md = {self.layer_name: dec_md}
        out_dec = self.forward_decode(h_dec, pos_dec, pe_dec, sub_attn_md)

        out_ra = self._ride_along_prompt_attention(
            hidden_ra=hidden_states[T_dec:],
            positions_ra=positions[T_dec:],
            cos_ra=cos[T_dec:],
            sin_ra=sin[T_dec:],
            md=md,
        )
        out = torch.cat([out_dec, out_ra], dim=0)
        if self.world_size > 1:
            from .prefill_comm import ergo_all_reduce

            out = ergo_all_reduce(out, self.tp_group)
        return out

    def _project_qkv_kv_group_prefill(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_group,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """1-per-8 head-group K/V projection in prefill (Opt 5).

        Each rank projects its unique Q head over all ``T`` tokens, slices
        ``1 / num_kv_replicas`` of the tokens dynamically via
        ``kv_group.rank_in_group_tensor``, projects ``[K_shard, V_shard]``,
        applies pre-RoPE Q/K RMSNorm + RoPE, and all-gathers ``[K, V]`` across
        the stride-1 KV-replica group (staged in HBM).
        """
        from vllm_neuron.parallel.neuron_parallel_state import shard_select

        from .prefill_comm import apply_half_split_rope

        tokens = hidden_states.shape[0]
        x = hidden_states.to(self.dtype)
        w_q = self.qkv_proj_weight[:, : self.q_size]
        w_kv = self.qkv_proj_weight[:, self.q_size :]

        # Unique Q head(s) over all T tokens
        q = (x @ w_q).view(tokens, self.num_heads_per_rank, self.head_dim)
        q = rms_norm_fp32(q, self.q_norm_weight, self.eps).to(self.dtype)
        q = apply_half_split_rope(q, cos, sin).transpose(0, 1).contiguous()

        # 1/num_kv_replicas token shard for shared K/V head(s)
        x_shard = shard_select(x, 0, kv_group)
        cos_shard = shard_select(cos, 0, kv_group)
        sin_shard = shard_select(sin, 0, kv_group)
        t_shard = x_shard.shape[0]

        kv_shard = x_shard @ w_kv
        k_s, v_s = torch.split(kv_shard, [self.kv_size, self.kv_size], dim=-1)
        k_s = k_s.view(t_shard, self.num_kv_heads_per_rank, self.head_dim)
        k_s = rms_norm_fp32(k_s, self.k_norm_weight, self.eps).to(self.dtype)
        k_s = apply_half_split_rope(k_s, cos_shard, sin_shard).reshape(
            t_shard, self.kv_size
        )
        kv_packed = torch.cat([k_s, v_s], dim=-1).contiguous()
        kv_full = kv_group.all_gather(kv_packed, dim=0)
        k, v = torch.split(kv_full, [self.kv_size, self.kv_size], dim=-1)
        k = k.view(tokens, self.num_kv_heads_per_rank, self.head_dim).transpose(0, 1)
        v = v.view(tokens, self.num_kv_heads_per_rank, self.head_dim).transpose(0, 1)
        return q, k, v

    def forward_prefill(self, hidden_states, position_embeddings, attn_metadata):
        md = attn_metadata[self.layer_name]
        tokens = hidden_states.shape[0]
        cos, sin = self._rope(position_embeddings)

        use_kv_group = (
            envs.VLLM_NEURON_ERGO_KV_GROUP_PREFILL
            and self.dcp_size == 1
            and self.num_kv_replicas > 1
            and tokens >= 512
            and tokens % self.num_kv_replicas == 0
        )
        # Opt 12: Prefill DCP (apply_prefill_dcp=True on global layers):
        # Project K/V only on this cp_rank's block-interleaved T / DCP owned tokens
        # (8x less K/V work on global layers) using Trn2-legal stride-1 dcp_group.
        if (
            self.apply_prefill_dcp
            and tokens >= md["block_size"] * self.dcp_size
            and tokens % (md["block_size"] * self.dcp_size) == 0
        ):
            from .prefill_comm import apply_half_split_rope

            bs = md["block_size"]
            W = self.dcp_size
            R = self.dcp_group.rank_in_group_tensor.to(torch.int64)
            x = hidden_states.to(self.dtype)
            w_q = self.qkv_proj_weight[:, : self.q_size]
            w_kv = self.qkv_proj_weight[:, self.q_size :]

            # Unique Q head over all T tokens
            q = (x @ w_q).view(tokens, self.num_heads_per_rank, self.head_dim)
            q = rms_norm_fp32(q, self.q_norm_weight, self.eps).to(self.dtype)
            # Wave-4 #5: apply_prefill_dcp ONLY runs on global NoPE layers (cos=1, sin=0);
            # skip identity RoPE rotation when VLLM_NEURON_ERGO_NOPE_SHORT_CIRCUIT=1!
            if not (not self.use_rope and envs.VLLM_NEURON_ERGO_NOPE_SHORT_CIRCUIT):
                q = apply_half_split_rope(q, cos, sin)
            q = q.transpose(0, 1).contiguous()

            # Select only this cp_rank's block-interleaved T/W owned tokens for K/V
            n_vblocks = tokens // (W * bs)
            x_vb = x.view(n_vblocks, W, bs, self.hidden_size)
            slots_vb = md["slot_mapping"].view(n_vblocks, W, bs)

            idx_r = R.reshape(1)
            x_owned = x_vb.index_select(1, idx_r).reshape(-1, self.hidden_size)
            slots_owned = slots_vb.index_select(1, idx_r).reshape(-1)
            t_owned = x_owned.shape[0]

            kv_owned = x_owned @ w_kv
            k_o, v_o = torch.split(kv_owned, [self.kv_size, self.kv_size], dim=-1)
            k_o = rms_norm_fp32(
                k_o.view(t_owned, self.num_kv_heads_per_rank, self.head_dim),
                self.k_norm_weight,
                self.eps,
            ).to(self.dtype)
            if not (not self.use_rope and envs.VLLM_NEURON_ERGO_NOPE_SHORT_CIRCUIT):
                cos_vb = cos.view(n_vblocks, W, bs, self.head_dim)
                sin_vb = sin.view(n_vblocks, W, bs, self.head_dim)
                cos_owned = cos_vb.index_select(1, idx_r).reshape(-1, self.head_dim)
                sin_owned = sin_vb.index_select(1, idx_r).reshape(-1, self.head_dim)
                k_o = apply_half_split_rope(k_o, cos_owned, sin_owned)
            k_o = k_o.transpose(0, 1)
            v_o = v_o.view(t_owned, self.num_kv_heads_per_rank, self.head_dim).transpose(0, 1)
            self._write_kv(k_o, v_o, slots_owned, bs)
            k = v = None
        elif use_kv_group:
            if self.kv_replica_group is None:
                raise RuntimeError(
                    f"{self.layer_name}: KV-replica group is not initialized. "
                    "Call model.initialize_runtime_process_groups() after exiting "
                    "the meta device context and before graph tracing/forward."
                )
            q, k, v = self._project_qkv_kv_group_prefill(
                hidden_states, cos, sin, self.kv_replica_group
            )
        else:
            qkv = NF.qkv_proj(
                hidden=hidden_states.to(self.dtype).unsqueeze(0),
                qkv_weights=self.qkv_proj_weight,
                bias=None,
                d_head=self.head_dim,
                cos_cache=cos.unsqueeze(0),
                sin_cache=sin.unsqueeze(0),
                num_q_heads=self.num_heads_per_rank,
                num_kv_heads=self.num_kv_heads_per_rank,
                qk_norm_pre_rope_q_norm=NormType.RMS_NORM,
                qk_norm_pre_rope_k_norm=NormType.RMS_NORM,
                qk_norm_pre_rope_eps=self.eps,
                qk_norm_pre_rope_q_gamma=self.q_norm_weight.view(1, -1),
                qk_norm_pre_rope_k_gamma=self.k_norm_weight.view(1, -1),
            ).squeeze(0)
            q, k, v = torch.tensor_split(qkv, self.qkv_split, dim=-1)
            q = q.view(tokens, self.num_heads_per_rank, self.head_dim).transpose(0, 1)
            k = k.view(tokens, self.num_kv_heads_per_rank, self.head_dim).transpose(0, 1)
            v = v.view(tokens, self.num_kv_heads_per_rank, self.head_dim).transpose(0, 1)

        if k is not None and v is not None:
            self._write_kv(k, v, md["slot_mapping"], md["block_size"])

        kv_segment_size = md.get("kv_segment_size")
        fp8_kv = self.k_cache.dtype in _FP8_DTYPES
        if self.dcp_size > 1:
            # Non-owned tokens were written to the null block (slot mapping);
            # attend gathered Q heads to the local token shard, LSE-merge.
            prior = md.get("cached_seq_len")
            out = NF.segmented_attention_cp(
                q=q,
                k_cache=self.k_cache,
                v_cache=self.v_cache,
                block_tables=md["block_table_tensor"],
                prior_tokens=prior // self.dcp_size if prior is not None else None,
                block_size=md["block_size"],
                cp_rank=self.dcp_group.rank_in_group_tensor.reshape(1, 1).to(torch.int32),
                cp_world_size=self.dcp_size,
                cp_kv_cache_interleave_size=md["block_size"],
                cp_group=self.dcp_group,
                scale=self.scaling / self.k_scale_float,
                tp_q=True,
                tp_out=True,
                fp8_packed=self.fp8_packed,
                k_scale=self.k_scale if fp8_kv else None,
                v_scale=self.v_scale if fp8_kv else None,
            )
            if self.v_scale_float != 1.0:
                out = out / self.v_scale_float
        elif kv_segment_size:
            out = NF.segmented_attention(
                q,
                k_cache=self.k_cache,
                v_cache=self.v_cache,
                block_tables=md["block_table_tensor"],
                prior_tokens=md.get("cached_seq_len"),
                block_size=md["block_size"],
                kv_segment_size=kv_segment_size,
                scale=self.scaling / self.k_scale_float,
                sliding_window=self.sliding_window,
                tp_q=True,
                tp_out=True,
                fp8_packed=self.fp8_packed,
            )
            if self.v_scale_float != 1.0:
                out = out / self.v_scale_float
        else:
            k = k.repeat_interleave(self.num_kv_groups, dim=0)
            v = v.repeat_interleave(self.num_kv_groups, dim=0)
            out = NF.flash_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v,
                scale=self.scaling,
                sliding_window=self.sliding_window,
                tp_q=False,
                tp_out=True,
            )

        out = NF.o_proj(out.unsqueeze(0), self.o_proj_weight, None).squeeze(0)
        if self.world_size > 1:
            out = self.tp_group.reduce_scatter(out, dim=0)
        return out

    def _dcp_decode_mask(
        self, positions, attn_metadata, B, S, block_size, s_prior, step_cache: dict | None = None
    ):
        """Prior-slot mask for this rank's interleaved token shard; shared by
        all global layers of a step via the local ``step_cache`` (never mutating
        caller ``attn_metadata``)."""
        if step_cache is not None:
            mask = step_cache.get(_DCP_MASK_KEY)
            if mask is not None:
                return mask
        n = positions.view(B, S)[:, 0:1].to(torch.float32)  # prior tokens per line
        W = self.dcp_size
        R = self.dcp_group.rank_in_group_tensor.to(torch.float32)
        vblock = block_size * W
        full = torch.div(n, vblock, rounding_mode="trunc")
        rem = n - full * vblock
        local_filled = full * block_size + torch.clamp(rem - R * block_size, min=0, max=block_size)
        owner = torch.div(rem, block_size, rounding_mode="trunc") % W
        mask = NF.gen_attention_decode_mask(
            pos_ids=positions.view(1, B * S).to(torch.float32),
            bs=B,
            q_head=self.num_heads_per_rank * W,
            s_active=S,
            s_prior=s_prior,
            start_pos=None,
            block_len=block_size,
            local_filled_slots=local_filled,
            dcp_active_mask=(owner == R).float(),
            tree_ancestor_mask=attn_metadata[self.layer_name].get("tree_ancestor_mask"),
        )
        if step_cache is not None:
            step_cache[_DCP_MASK_KEY] = mask
        return mask

    def forward_decode(
        self,
        hidden_states,
        positions,
        position_embeddings,
        attn_metadata,
        step_cache: dict | None = None,
    ):
        md = attn_metadata[self.layer_name]
        slot_mapping = md["slot_mapping"]
        block_size = md["block_size"]
        block_table = md["block_table_tensor"]
        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S = tokens // B
        assert tokens == B * S
        half_d = self.head_dim // 2

        rope_key = (
            _ROPE_SLIDING_DECODE_KEY
            if self.use_rope
            else _ROPE_GLOBAL_DECODE_KEY
        )
        rope_sig = (B, S, half_d, self.dtype, hidden_states.device)
        cached_rope = step_cache.get(rope_key) if step_cache is not None else None
        if cached_rope is not None and cached_rope[0] == rope_sig:
            cos_k, sin_k = cached_rope[1], cached_rope[2]
        else:
            cos, sin = self._rope(position_embeddings)
            cos_k = cos[:, :half_d].view(B, S, half_d).permute(2, 0, 1).contiguous().to(self.dtype)
            sin_k = sin[:, :half_d].view(B, S, half_d).permute(2, 0, 1).contiguous().to(self.dtype)
            if step_cache is not None:
                step_cache[rope_key] = (rope_sig, cos_k, sin_k)

        if self.sliding_window is not None:
            # NEVER call id(positions) or id(off) inside a torch.compile-traced
            # forward: Dynamo turns id(input_tensor) into an ID_MATCH weakref
            # guard that invalidates every warmup decode cache entry as soon as
            # the temporary warmup swa_kv_pos_offset tensor is garbage-collected.
            # XLA CSE deduplicates these 5 tiny [B, S] elementwise ops across
            # all SWA layers sharing the same swa_kv_pos_offset placeholder.
            off = md.get("swa_kv_pos_offset")
            pos_ids = positions.view(1, B * S)
            if off is not None:
                pos_ids = pos_ids - off.view(B, 1).expand(B, S).reshape(1, B * S)
                pos_ids = torch.clamp(pos_ids, min=0)
            start_pos = torch.clamp(pos_ids - self.sliding_window + 1, min=0)
            pos_k = pos_ids.view(B, S).to(torch.float32)
            swa_k = start_pos.view(B, S).to(torch.float32)
        else:
            pos_k = positions.view(B, S).to(torch.float32)
            swa_k = None
        mask = sink = None
        if self.dcp_size > 1:
            # Multi-token DCP decode (S = 1 + K >= 1, K7): all W DCP ranks share
            # W_k/W_v and replicated hidden_states, so active [S, S] causal
            # attention is gated to a single designated DCP owner per request
            # (dcp_active_mask) and merged once via CP LSE.
            mask = self._dcp_decode_mask(
                positions,
                attn_metadata,
                B,
                S,
                block_size,
                block_table.shape[1] * block_size,
                step_cache=step_cache,
            )
            pos_k = None  # the full mask replaces on-chip mask generation
            # A rank can hold no keys yet (fewer than block * (dcp - 1) tokens):
            # its softmax max is -inf and the merge turns that into NaN. A sink
            # logit of -1e4 gives every rank a finite max and adds exp(-1e4 - m)
            # = 0 (fp32) to every real sum, so it changes nothing else.
            sink_sig = (self.num_heads_per_rank * self.dcp_size, self.dtype, hidden_states.device)
            cached_sink = step_cache.get(_SINK_DECODE_KEY) if step_cache is not None else None
            if cached_sink is not None and cached_sink[0] == sink_sig:
                sink = cached_sink[1]
            else:
                sink = torch.full(
                    (self.num_heads_per_rank * self.dcp_size, 1), -1e4,
                    dtype=self.dtype, device=hidden_states.device,
                )
                if step_cache is not None:
                    step_cache[_SINK_DECODE_KEY] = (sink_sig, sink)

        fp8_kv = self.k_cache.dtype in _FP8_DTYPES
        # For packed FP8 KV (5-D K_cache), use in-kernel update_cache=True so
        # odd/even single-lane decode writes happen inside the NKI kernel
        # (single-lane index_put_ does not lower on Neuron).
        use_in_kernel_update = self.fp8_packed and self.k_cache.dim() == 5
        if use_in_kernel_update:
            k_cache = self.k_cache
            v_cache = self.v_cache
            max_slot = self.k_cache.shape[0] * block_size
            safe_slots = torch.where(
                (slot_mapping < 0) | (slot_mapping >= max_slot),
                torch.zeros_like(slot_mapping),
                slot_mapping,
            )
            kv_update_idx = safe_slots.view(B, S).to(torch.uint32)
        else:
            k_cache = self.k_cache.squeeze(1) if self.k_cache.dim() == 4 else self.k_cache
            v_cache = self.v_cache.squeeze(1) if self.v_cache.dim() == 4 else self.v_cache
            kv_update_idx = None
        assert self.num_kv_heads_per_rank == 1, "decode path assumes 1 KV head per core"

        # Wave-4 #11a & #12 (Audit Fix #5 / P3 wiring): Eager/CPU NoPE Quest
        # block-sparse & DuoAttention streaming-head decode execution on global layers.
        use_quest_decode = (
            self.sliding_window is None
            and envs.VLLM_NEURON_ERGO_NOPE_QUEST_TOPK > 0
            and self.quest_index is not None
            and S == 1
            and self.dcp_size == 1
            and not fp8_kv
            and self.k_cache.dim() == 4
            and not torch.compiler.is_compiling()
        )
        use_duo_decode = (
            self.sliding_window is None
            and self.duo_head_map is not None
            and S == 1
            and self.dcp_size == 1
            and not fp8_kv
            and self.k_cache.dim() == 4
            and not torch.compiler.is_compiling()
        )
        if use_quest_decode or use_duo_decode:
            x_bf16 = hidden_states.to(self.dtype)
            qkv = x_bf16 @ self.qkv_proj_weight
            q_s, k_s, v_s = torch.tensor_split(qkv, self.qkv_split, dim=-1)
            q_s = rms_norm_fp32(
                q_s.view(B, self.num_heads_per_rank, self.head_dim),
                self.q_norm_weight,
                self.eps,
            ).to(self.dtype)
            k_s = rms_norm_fp32(
                k_s.view(B, 1, self.head_dim), self.k_norm_weight, self.eps
            ).to(self.dtype)
            v_s = v_s.view(B, 1, self.head_dim)
            # Write new token into KV cache (also updates Quest index) before attending
            self._write_kv(
                k_s.reshape(B, self.head_dim),
                v_s.reshape(B, self.head_dim),
                slot_mapping,
                block_size,
                prescaled=False,
            )
            per_seq_out = []
            max_kv_slots = block_table.shape[1] * block_size
            for b in range(B):
                seq_len_b = max(1, min(int(positions[b].item()) + 1, max_kv_slots))
                if use_quest_decode:
                    from .nope_sparse_kv import quest_sparse_decode_attention

                    o_b = quest_sparse_decode_attention(
                        q=q_s[b],
                        k_cache=self.k_cache,
                        v_cache=self.v_cache,
                        block_table=block_table[b],
                        seq_len=seq_len_b,
                        block_size=block_size,
                        quest_index=self.quest_index,
                        top_m_blocks=int(envs.VLLM_NEURON_ERGO_NOPE_QUEST_TOPK),
                        softmax_scale=self.scaling,
                    )
                else:
                    from .duo_attention import duo_global_decode_attention

                    n_blks = (seq_len_b + block_size - 1) // block_size
                    phys = block_table[b, :n_blks].clamp(min=0).to(torch.long)
                    k_seq = (
                        self.k_cache.index_select(0, phys)
                        .permute(1, 0, 2, 3)
                        .reshape(1, n_blks * block_size, self.head_dim)[:, :seq_len_b, :]
                    )
                    v_seq = (
                        self.v_cache.index_select(0, phys)
                        .permute(1, 0, 2, 3)
                        .reshape(1, n_blks * block_size, self.head_dim)[:, :seq_len_b, :]
                    )
                    o_b = duo_global_decode_attention(
                        q=q_s[b],
                        k_seq=k_seq,
                        v_seq=v_seq,
                        layer_idx=self.layer_idx,
                        kv_head_offset=self.kv_head_offset,
                        head_map=self.duo_head_map,
                        softmax_scale=self.scaling,
                    )
                per_seq_out.append(o_b.reshape(1, self.q_size))
            out = torch.cat(per_seq_out, dim=0) @ self.o_proj_weight
            if self.world_size > 1 and not md.get("_skip_tp_all_reduce", False):
                from .prefill_comm import ergo_all_reduce

                out = ergo_all_reduce(out, self.tp_group)
            return out

        # Opt 9 (K8): Ragged paged decode attention on global layers (streams only
        # each request's own active KV blocks, eliminating bimodal P90 tail).
        # Under fullgraph torch.compile, require NKI kernel shape/dtype eligibility
        # so we never fall into the eager PyTorch .item() fallback inside a trace.
        can_use_ragged = (
            envs.VLLM_NEURON_ERGO_RAGGED_DECODE_ATTN
            and self.sliding_window is None
            and (
                not torch.compiler.is_compiling()
                or (
                    not self.fp8_packed
                    and self.num_heads_per_rank * self.dcp_size * S <= 128
                    and block_size <= 128
                    and (B == 1 or B % 2 == 0)
                )
            )
        )
        if can_use_ragged:
            from .kernels.ragged_attn_tkg import ragged_global_decode_attention
            from .prefill_comm import apply_half_split_rope

            x_bf16 = hidden_states.to(self.dtype)
            qkv = x_bf16 @ self.qkv_proj_weight
            q_r, k_r, v_r = torch.tensor_split(qkv, self.qkv_split, dim=-1)
            q_r = rms_norm_fp32(
                q_r.view(tokens, self.num_heads_per_rank, self.head_dim),
                self.q_norm_weight,
                self.eps,
            ).to(self.dtype)
            k_r = rms_norm_fp32(
                k_r.view(tokens, 1, self.head_dim), self.k_norm_weight, self.eps
            ).to(self.dtype)
            if not (not self.use_rope and envs.VLLM_NEURON_ERGO_NOPE_SHORT_CIRCUIT):
                cos_r, sin_r = self._rope(position_embeddings)
                q_r = apply_half_split_rope(q_r, cos_r, sin_r)
                k_r = apply_half_split_rope(k_r, cos_r, sin_r)
            q_r = q_r.view(B, S, self.num_heads_per_rank, self.head_dim).transpose(1, 2)
            k_r = k_r.view(B, S, 1, self.head_dim).transpose(1, 2)
            v_r = v_r.view(B, S, 1, self.head_dim).transpose(1, 2)
            attn_r = ragged_global_decode_attention(
                q=q_r,
                k_new=k_r,
                v_new=v_r,
                k_cache=self.k_cache,
                v_cache=self.v_cache,
                block_table=block_table,
                positions=positions,
                block_size=block_size,
                softmax_scale=self.scaling,
                k_scale_float=self.k_scale_float,
                v_scale_float=self.v_scale_float,
                fp8_packed=self.fp8_packed,
                dcp_size=self.dcp_size,
                dcp_group=self.dcp_group,
                tree_ancestor_mask=md.get("tree_ancestor_mask"),
            )
            out = attn_r.transpose(1, 2).reshape(tokens, self.q_size) @ self.o_proj_weight
            self._write_kv(k_r.transpose(1, 2).reshape(tokens, self.head_dim), v_r.transpose(1, 2).reshape(tokens, self.head_dim), slot_mapping, block_size, prescaled=False)
            if self.world_size > 1 and not md.get("_skip_tp_all_reduce", False):
                from .prefill_comm import ergo_all_reduce

                out = ergo_all_reduce(out, self.tp_group)
            return out

        softmax_scale = (
            self.scaling if self.k_scale_float == 1.0 else (self.scaling / self.k_scale_float)
        )
        w_out = (
            self.o_proj_weight
            if self.v_scale_float == 1.0
            else (self.o_proj_weight / self.v_scale_float)
        )
        attn_res = NF.attention_decode(
            X=hidden_states.to(self.dtype).view(B, S, hidden),
            X_hidden_dim_actual=self.hidden_size,
            rmsnorm_X_enabled=False,
            W_qkv=self.qkv_proj_weight,
            bias_qkv=None,
            rmsnorm_QK_pre_rope_enabled=True,
            rmsnorm_QK_pre_rope_eps=self.eps,
            rmsnorm_QK_pre_rope_W_Q=self.q_norm_weight.view(1, -1),
            rmsnorm_QK_pre_rope_W_K=self.k_norm_weight.view(1, -1),
            rmsnorm_QK_post_rope_enabled=False,
            cos=cos_k,
            sin=sin_k,
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            active_blocks_table=block_table.to(torch.int32),
            K_cache=k_cache,
            V_cache=v_cache,
            attention_mask=mask,
            pos_ids=pos_k,
            swa_start_pos_ids=swa_k,
            softmax_scale=softmax_scale,
            sink=sink,
            update_cache=use_in_kernel_update,
            kv_cache_update_idx=kv_update_idx,
            fp8_packed=self.fp8_packed,
            W_out=w_out,
            bias_out=None,
            transposed_out=False,
            out_in_sb=False,
            k_scale=self.k_scale if fp8_kv else None,
            v_scale=self.v_scale if fp8_kv else None,
            attention_dp=1,
            attention_dp_group=None,
            attention_dp_rank=0,
            kv_needs_a2a=False,
            dcp_size=self.dcp_size,
            dcp_group=self.dcp_group,
        )
        if use_in_kernel_update:
            out = attn_res
        else:
            out, K_new, V_new = attn_res
            # New tokens: K_new [D, B, S], V_new [B, 1, S, D] -> rows in (b, s) order.
            k_rows = K_new.permute(1, 2, 0).reshape(B * S, self.head_dim)
            v_rows = V_new.reshape(B * S, self.head_dim)
            self._write_kv(k_rows, v_rows, slot_mapping, block_size, prescaled=fp8_kv)
        if self.world_size > 1 and not md.get("_skip_tp_all_reduce", False):
            from .prefill_comm import ergo_all_reduce

            out = ergo_all_reduce(out, self.tp_group)
        return out


# =============================================================================
# Layer-0 dense MLP (ReLU^2, no gate), TP over the intermediate dim
# =============================================================================


class ErgoDenseMLP(nn.Module):
    def __init__(self, config: ErgoConfig):
        super().__init__()
        self.tp_group = get_tp_group()
        tp = self.tp_group.world_size
        inter = config.first_dense_intermediate_size // tp
        self.up_weight = nn.Parameter(torch.empty(config.hidden_size, inter, dtype=config.torch_dtype))
        self.down_weight = nn.Parameter(torch.empty(inter, config.hidden_size, dtype=config.torch_dtype))
        # checkpoint: up [I, H] (out, in), down [H, I]
        set_weight_loader(
            self.up_weight,
            sharding_weight_loader(shard_dim=1, shard_size=inter, num_shards=tp, is_storage_transposed=True),
        )
        set_weight_loader(
            self.down_weight,
            sharding_weight_loader(shard_dim=0, shard_size=inter, num_shards=tp, is_storage_transposed=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [T, H] bf16 (all tokens). Returns the partial sum [T, H]."""
        return relu2(x @ self.up_weight).to(x.dtype) @ self.down_weight


# =============================================================================
# Decoder layer
# =============================================================================


class ErgoDecoderLayer(nn.Module):
    def __init__(self, config: ErgoConfig, layer_idx: int):
        super().__init__()
        H, eps = config.hidden_size, config.rms_norm_eps
        self.layer_idx = layer_idx
        self.dtype = config.torch_dtype
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.self_attn = ErgoAttention(config, layer_idx)
        self.dense = config.is_dense(layer_idx)
        self.mlp = ErgoDenseMLP(config) if self.dense else ErgoMoE(config)
        self.input_layernorm = ErgoRMSNorm(H, eps)
        self.post_attention_layernorm = ErgoRMSNorm(H, eps)
        self.pre_feedforward_layernorm = ErgoRMSNorm(H, eps)
        self.post_feedforward_layernorm = ErgoRMSNorm(H, eps)
        self.attention_residual_gate = ErgoResidualGate(H)
        self.feedforward_residual_gate = ErgoResidualGate(H)

    def _ffn(
        self,
        x: torch.Tensor,
        is_decode: bool,
        token_mask=None,
        precomputed_comb: torch.Tensor | None = None,
        ctl_ids: torch.Tensor | None = None,
        ctl_count: torch.Tensor | None = None,
        return_both: bool = False,
        prefetch_ids: torch.Tensor | None = None,
        top_k_override: int | None = None,
    ) -> torch.Tensor:
        """x: this core's tokens (all tokens in decode, a token shard in prefill)."""
        sp = not is_decode and self.world_size > 1
        # Wave-4 #1 (Audit Fix #6): DeepEP-style sparse All-to-All MoE dispatch/combine
        # in eager/CPU/Gloo SP prefill; under fullgraph torch.compile fall back cleanly
        # to the static-shape chunked A2A / dense SP path so neuronx-cc never breaks.
        if (
            sp
            and not self.dense
            and precomputed_comb is None
            and envs.VLLM_NEURON_ERGO_SPARSE_A2A_MOE
            and not torch.compiler.is_compiling()
        ):
            routed_local, shared_local = self.mlp.forward_sparse_a2a(x, token_mask=token_mask)
            return routed_local + self.mlp.shared_norm(shared_local)

        if sp and not self.dense and precomputed_comb is None and envs.VLLM_NEURON_ERGO_LOCAL_SHARD_ROUTER:
            from .prefill_comm import (
                ep_prefill_dispatch_combine,
                local_shard_route_and_gather,
            )

            T_total = x.shape[0] * self.world_size
            precomputed_comb, w_shard, ids_shard = local_shard_route_and_gather(
                x_shard=x,
                router_weight=self.mlp.router_weight,
                router_bias=self.mlp.router_bias,
                top_k=self.mlp.top_k,
                scale=self.mlp.scale,
                num_experts=self.mlp.num_experts,
                tp_group=self.tp_group,
                token_mask=token_mask,
                eplb_l2p=self.mlp._eplb_l2p,
                eplb_counts=self.mlp._eplb_counts,
                total_physical_experts=self.mlp.total_physical_experts,
            )
            # Opt 5.3: Chunked (<= 16 MiB) EP All-to-All FFN dispatch/combine
            if envs.VLLM_NEURON_ERGO_PREFILL_A2A and T_total >= 1024:
                routed_shard = ep_prefill_dispatch_combine(
                    x_shard=x,
                    weights_shard=w_shard,
                    ids_shard=ids_shard,
                    moe_module=self.mlp,
                    tp_group=self.tp_group,
                )
                x_full = self.tp_group.all_gather(x, dim=0)
                shared_full = relu2(x_full @ self.mlp.shared_up) @ self.mlp.shared_down
                shared_shard = self.tp_group.reduce_scatter(shared_full, dim=0)
                return routed_shard + self.mlp.shared_norm(shared_shard)

        # Wave-4 #8a: NanoFlow dual-microbatch overlap (K1b-compatible, supports return_both).
        # Under fullgraph torch.compile, ergo_all_reduce_async falls back to synchronous AR,
        # which doubles MoE kernel launches and collectives with zero overlap (and bloats
        # the 64-layer BIR graph). Guard off under torch.compiler.is_compiling().
        if (
            is_decode
            and not self.dense
            and x.shape[0] >= 4
            and x.shape[0] % 2 == 0
            and envs.VLLM_NEURON_ERGO_NANOFLOW_OVERLAP
            and not torch.compiler.is_compiling()
        ):
            t0 = x.shape[0] // 2
            x0, x1 = x[:t0], x[t0:]
            m0 = token_mask[:t0] if token_mask is not None else None
            m1 = token_mask[t0:] if token_mask is not None else None
            c0 = precomputed_comb[:t0] if precomputed_comb is not None else None
            c1 = precomputed_comb[t0:] if precomputed_comb is not None else None
            r0, s0 = self.mlp(x0, m0, precomputed_comb=c0, prefetch_ids=prefetch_ids, top_k_override=top_k_override)
            both0 = torch.cat([r0.to(self.dtype), s0.to(self.dtype)], dim=-1).contiguous()
            work0 = None
            if self.world_size > 1:
                from .prefill_comm import ergo_all_reduce_async

                both0, work0 = ergo_all_reduce_async(both0, self.tp_group)
            r1, s1 = self.mlp(x1, m1, precomputed_comb=c1, prefetch_ids=prefetch_ids, top_k_override=top_k_override)
            both1 = torch.cat([r1.to(self.dtype), s1.to(self.dtype)], dim=-1).contiguous()
            if work0 is not None:
                work0.wait()
            if self.world_size > 1:
                from .prefill_comm import ergo_all_reduce

                both1 = ergo_all_reduce(both1, self.tp_group)
            both = torch.cat([both0, both1], dim=0)
            if return_both:
                return both
            routed, shared = both.float().chunk(2, dim=-1)
            return routed + self.mlp.shared_norm(shared)

        # Opt 7: 2-micro-batch decode ping-pong overlap (B >= 2 / T >= 4).
        # Uses dist.all_reduce(..., async_op=True) which is eager-only; guard off
        # under fullgraph torch.compile.
        if (
            is_decode
            and not self.dense
            and self.world_size > 1
            and x.shape[0] >= 4
            and envs.VLLM_NEURON_ERGO_DECODE_MICROBATCH_OVERLAP
            and not torch.compiler.is_compiling()
        ):
            t0 = x.shape[0] // 2
            x0, x1 = x[:t0], x[t0:]
            m0 = token_mask[:t0] if token_mask is not None else None
            m1 = token_mask[t0:] if token_mask is not None else None
            c0 = precomputed_comb[:t0] if precomputed_comb is not None else None
            c1 = precomputed_comb[t0:] if precomputed_comb is not None else None
            r0, s0 = self.mlp(x0, m0, precomputed_comb=c0)
            both0 = torch.cat([r0.to(self.dtype), s0.to(self.dtype)], dim=-1).contiguous()
            work0 = torch.distributed.all_reduce(
                both0, group=self.tp_group.device_group, async_op=True
            )
            r1, s1 = self.mlp(x1, m1, precomputed_comb=c1)
            both1 = torch.cat([r1.to(self.dtype), s1.to(self.dtype)], dim=-1).contiguous()
            work0.wait()
            self.tp_group.all_reduce(both1)
            both = torch.cat([both0, both1], dim=0)
            routed, shared = both.float().chunk(2, dim=-1)
            return routed + self.mlp.shared_norm(shared)

        # Opt 7: 2-micro-chunk SP prefill overlap (T >= 2048, (T // 2) % 128 == 0).
        # Under fullgraph torch.compile, synchronous all_gather/reduce_scatter doubles
        # MoE/collective count, holds both halves live simultaneously, and halves
        # block-128 packing efficiency; guard off under torch.compiler.is_compiling().
        if (
            sp
            and not self.dense
            and (x.shape[0] * self.world_size) >= 2048
            and ((x.shape[0] * self.world_size) // 2) % 128 == 0
            and x.shape[0] % 2 == 0
            and envs.VLLM_NEURON_ERGO_PREFILL_MICROCHUNK_OVERLAP
            and not torch.compiler.is_compiling()
        ):
            W = self.world_size
            ts_half = x.shape[0] // 2
            x_g0 = self.tp_group.all_gather(x[:ts_half].contiguous(), dim=0)
            x_g1 = self.tp_group.all_gather(x[ts_half:].contiguous(), dim=0)
            m0 = (
                token_mask.view(W, 2, ts_half)[:, 0, :].reshape(-1)
                if token_mask is not None
                else None
            )
            m1 = (
                token_mask.view(W, 2, ts_half)[:, 1, :].reshape(-1)
                if token_mask is not None
                else None
            )
            c0 = (
                precomputed_comb.view(W, 2, ts_half, -1)[:, 0, :, :].reshape(W * ts_half, -1)
                if precomputed_comb is not None
                else None
            )
            c1 = (
                precomputed_comb.view(W, 2, ts_half, -1)[:, 1, :, :].reshape(W * ts_half, -1)
                if precomputed_comb is not None
                else None
            )
            r0, s0 = self.mlp(x_g0, m0, precomputed_comb=c0)
            both0 = torch.cat([r0.to(self.dtype), s0.to(self.dtype)], dim=-1).contiguous()
            out0 = self.tp_group.reduce_scatter(both0, dim=0)
            r1, s1 = self.mlp(x_g1, m1, precomputed_comb=c1)
            both1 = torch.cat([r1.to(self.dtype), s1.to(self.dtype)], dim=-1).contiguous()
            out1 = self.tp_group.reduce_scatter(both1, dim=0)
            both = torch.cat([out0, out1], dim=0)
            routed, shared = both.float().chunk(2, dim=-1)
            return routed + self.mlp.shared_norm(shared)

        if sp:
            x = self.tp_group.all_gather(x, dim=0)
        if self.dense:
            out = self.mlp(x)
            if self.world_size > 1:
                if sp:
                    out = self.tp_group.reduce_scatter(out, dim=0)
                else:
                    from .prefill_comm import ergo_all_reduce

                    out = ergo_all_reduce(out, self.tp_group)
            return out.float()
        # Idea #4 (Audit Fix #12/#18): Shared-first async CC-core collective overlap in decode.
        # Under fullgraph torch.compile, ergo_all_reduce_async falls back to synchronous AR,
        # which would turn 1 fused AR into 2 sequential ARs (a net latency regression).
        # Guard off under torch.compiler.is_compiling() so fullgraph compile keeps 1 fused AR!
        if (
            not sp
            and is_decode
            and self.world_size > 1
            and envs.VLLM_NEURON_ERGO_SHARED_FIRST_ASYNC_AR
            and not torch.compiler.is_compiling()
        ):
            from .prefill_comm import ergo_all_reduce, ergo_all_reduce_async

            shared = self.mlp.compute_shared(x).to(self.dtype).contiguous()
            shared, shared_work = ergo_all_reduce_async(shared, self.tp_group)
            routed = self.mlp.compute_routed(
                x,
                token_mask=token_mask,
                precomputed_comb=precomputed_comb,
                ctl_ids=ctl_ids,
                ctl_count=ctl_count,
            )
            routed_bf16 = routed.to(self.dtype).contiguous()
            routed_bf16 = ergo_all_reduce(routed_bf16, self.tp_group)
            if shared_work is not None:
                shared_work.wait()
            if return_both:
                return torch.cat([routed_bf16, shared], dim=-1)
            return routed_bf16.float() + self.mlp.shared_norm(shared.float())

        # MoE: routed partial (EP) and shared partial (TP) reduced in one collective
        routed, shared = self.mlp(
            x,
            token_mask,
            precomputed_comb=precomputed_comb,
            ctl_ids=ctl_ids,
            ctl_count=ctl_count,
            prefetch_ids=prefetch_ids,
            top_k_override=top_k_override,
        )
        both = torch.cat([routed.to(self.dtype), shared.to(self.dtype)], dim=-1)
        if self.world_size > 1:
            if sp:
                both = self.tp_group.reduce_scatter(both, dim=0)
            else:
                from .prefill_comm import ergo_all_reduce

                both = ergo_all_reduce(both, self.tp_group)
        if return_both:
            return both
        routed, shared = both.float().chunk(2, dim=-1)
        return routed + self.mlp.shared_norm(shared)

    def forward(
        self,
        hidden_states,
        positions,
        position_embeddings,
        attn_metadata,
        is_decode,
        token_mask=None,
        pre_normed_x: torch.Tensor | None = None,
        next_input_norm_weight: torch.Tensor | None = None,
        top_k_override: int | None = None,
        step_cache: dict | None = None,
    ):
        residual = hidden_states
        # Wave-4 #7 (Audit Fix #2): SpecPrefetch intra-layer lossless predictive expert
        # prefetching from pre-attention residual h_in (never alters actual routing).
        # Guarded off under fullgraph torch.compile (uses dynamic active_mask indexing
        # and eager CPU telemetry).
        prefetch_ids: torch.Tensor | None = None
        if (
            is_decode
            and not self.dense
            and envs.VLLM_NEURON_ERGO_SPECPREFETCH
            and not torch.compiler.is_compiling()
        ):
            from .spec_prefetch import predict_experts_from_residual

            rank_i = int(self.tp_group.rank_in_group)
            local_logical_ids = None
            if self.mlp.eplb_plan is not None:
                local_logical_ids = self.mlp.eplb_plan.rank_logical_ids(rank_i)
            elif self.mlp.expert_perm is not None:
                s0 = rank_i * self.mlp.num_local
                local_logical_ids = self.mlp.expert_perm[s0 : s0 + self.mlp.num_local]
            prefetch_ids, _ = predict_experts_from_residual(
                h_in=residual,
                w_pre_ffn=self.pre_feedforward_layernorm.weight,
                router_weight=self.mlp.router_weight,
                router_bias=self.mlp.router_bias,
                top_k=self.mlp.top_k if top_k_override is None else int(top_k_override),
                eps=self.mlp.eps,
                local_start=rank_i * self.mlp.num_local,
                num_local=self.mlp.num_local,
                prefetch_budget=self.mlp.num_local,
                local_logical_ids=local_logical_ids,
            )

        x = (
            pre_normed_x
            if pre_normed_x is not None
            else self.input_layernorm(hidden_states).to(self.dtype)
        )
        attn_out = self.self_attn(
            x,
            positions,
            position_embeddings,
            attn_metadata,
            is_decode,
            step_cache=step_cache,
        )

        # K1b: Fused post-FFN shared_norm + post_ffn_norm + residual gate + next
        # layer's input_layernorm for decode MoE layers (T <= 128).
        use_fused_post_ffn = (
            is_decode
            and not self.dense
            and next_input_norm_weight is not None
            and attn_out.shape[0] <= 128
            and envs.VLLM_NEURON_ERGO_FUSED_POST_FFN
            and not envs.VLLM_NEURON_ERGO_DECODE_MICROBATCH_OVERLAP
            and not envs.VLLM_NEURON_CPU_MODE
            and (attn_out.device.type != "cpu" or os.environ.get("NKI_SIMULATOR", "0") == "1")
        )

        # K1: Fused post-attn norm + attention residual gate + pre-ffn norm + sigmoid router
        # for decode / mid-T MoE layers (T <= 128).
        use_fused_prologue = (
            is_decode
            and not self.dense
            and top_k_override is None
            and attn_out.shape[0] <= 128
            and envs.VLLM_NEURON_ERGO_FUSED_ROUTER
            and not envs.VLLM_NEURON_CPU_MODE
            and (attn_out.device.type != "cpu" or os.environ.get("NKI_SIMULATOR", "0") == "1")
        )
        if use_fused_prologue:
            from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

            from .kernels.prologue_router import (
                ergo_prologue_router_kernel,
                finalize_router_scores,
            )

            eff_attn_gb = (
                torch.ones_like(self.attention_residual_gate.branch)
                if self.attention_residual_gate._branch_folded
                else self.attention_residual_gate.branch
            )
            if envs.VLLM_NEURON_ERGO_SBUF_SUPERKERNEL:
                from .kernels.superkernel_decode import ergo_prologue_router_topk_kernel

                h_mid, x_ffn, scores, _ = wrap_nki(ergo_prologue_router_topk_kernel)[2](
                    attn_out=attn_out,
                    residual=residual,
                    w_post_attn=self.post_attention_layernorm.weight,
                    gate_branch=eff_attn_gb,
                    gate_residual=self.attention_residual_gate.residual,
                    w_pre_ffn=self.pre_feedforward_layernorm.weight,
                    router_weight=self.mlp.router_weight,
                    router_bias=self.mlp.router_bias,
                    eps=self.mlp.eps,
                )
            else:
                h_mid, x_ffn, scores = wrap_nki(ergo_prologue_router_kernel)[2](
                    attn_out=attn_out,
                    residual=residual,
                    w_post_attn=self.post_attention_layernorm.weight,
                    gate_branch=eff_attn_gb,
                    gate_residual=self.attention_residual_gate.residual,
                    w_pre_ffn=self.pre_feedforward_layernorm.weight,
                    router_weight=self.mlp.router_weight,
                    eps=self.mlp.eps,
                )
            # Audit Fix #2 & #11: honor resolve_dense4_min_t() (DENSE4_AUTO_CROSSOVER)
            # AND pass EPLB physical-slot tables into finalize_router_scores!
            dense4_min_t = self.mlp.resolve_dense4_min_t()
            comb, ctl_ids, ctl_count = finalize_router_scores(
                scores=scores,
                router_bias=self.mlp.router_bias,
                top_k=self.mlp.top_k,
                scale=self.mlp.scale,
                x_dtype=self.dtype,
                num_experts=self.mlp.num_experts,
                tp_group=self.tp_group,
                token_mask=token_mask,
                need_ctl_meta=(x_ffn.shape[0] < dense4_min_t and x_ffn.shape[0] <= 32),
                eplb_l2p=self.mlp._eplb_l2p,
                eplb_counts=self.mlp._eplb_counts,
                total_physical_experts=self.mlp.total_physical_experts,
            )
            residual = h_mid
            x = self._ffn(
                x_ffn,
                is_decode,
                token_mask,
                precomputed_comb=comb,
                ctl_ids=ctl_ids,
                ctl_count=ctl_count,
                return_both=use_fused_post_ffn,
                prefetch_ids=prefetch_ids,
                top_k_override=top_k_override,
            )
        else:
            x = self.post_attention_layernorm(attn_out)
            hidden_states = self.attention_residual_gate(x, residual)

            residual = hidden_states
            x = self.pre_feedforward_layernorm(hidden_states).to(self.dtype)
            x = self._ffn(
                x,
                is_decode,
                token_mask,
                return_both=use_fused_post_ffn,
                prefetch_ids=prefetch_ids,
                top_k_override=top_k_override,
            )

        if use_fused_post_ffn:
            from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

            from .kernels.post_ffn_epilogue import ergo_post_ffn_epilogue_kernel

            eff_ffn_gb = (
                torch.ones_like(self.feedforward_residual_gate.branch)
                if self.feedforward_residual_gate._branch_folded
                else self.feedforward_residual_gate.branch
            )
            h_next, x_next = wrap_nki(ergo_post_ffn_epilogue_kernel)[2](
                both=x.contiguous(),
                residual=residual,
                w_shared_norm=self.mlp.shared_norm_weight,
                w_post_ffn=self.post_feedforward_layernorm.weight,
                gate_branch=eff_ffn_gb,
                gate_residual=self.feedforward_residual_gate.residual,
                w_next_input_norm=next_input_norm_weight,
                eps=self.mlp.eps,
            )
            return h_next, x_next

        x = self.post_feedforward_layernorm(x)
        return self.feedforward_residual_gate(x, residual)


# =============================================================================
# Backbone + LM head
# =============================================================================


class ErgoModel(nn.Module):
    def __init__(self, config: ErgoConfig):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        embed_dtype = (
            config.torch_dtype if envs.VLLM_NEURON_ERGO_BF16_EMBED else torch.float32
        )
        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=embed_dtype,
            tp_group=self.tp_group.device_group,
        )  # bf16 (opt 7) or fp32 table, vocab-sharded; upcast to fp32 immediately after AR
        self.layers = nn.ModuleList(
            [ErgoDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = ErgoRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = ErgoRotaryEmbedding(config)
        self.global_kv_offload_store = None

    def init_global_kv_offload_store(self, max_gb: float | None = None):
        """Initialize the 16-global-layer-only Host-DRAM KV offload store (Idea #2)."""
        gb = (
            float(max_gb)
            if max_gb is not None
            else float(envs.VLLM_NEURON_ERGO_GLOBAL_KV_OFFLOAD_GB)
        )
        if gb <= 0.0:
            self.global_kv_offload_store = None
            return None
        from .global_kv_offload import ErgoGlobalKVOffloadStore, global_layer_indices

        self.global_kv_offload_store = ErgoGlobalKVOffloadStore(
            global_layers=global_layer_indices(self.config),
            max_bytes=int(gb * (1024**3)),
        )
        return self.global_kv_offload_store

    def init_shadow_kv_stores(self, rank: int | None = None):
        """Wave-4 #11b: Initialize ShadowKV low-rank NoPE key stores on global layers."""
        r = int(rank) if rank is not None else int(envs.VLLM_NEURON_ERGO_SHADOWKV_RANK)
        if r <= 0:
            return {}
        from .nope_sparse_kv import NoPEShadowKVStore

        stores = {}
        for i, layer in enumerate(self.layers):
            if layer.self_attn.sliding_window is None:
                store = NoPEShadowKVStore(head_dim=self.config.head_dim, rank=r)
                layer.self_attn.shadow_kv_store = store
                stores[i] = store
        return stores

    def init_duo_attention(self, config_path: str | None = None):
        """Wave-4 #12: Load DuoAttention retrieval-vs-streaming map onto global layers."""
        path = config_path if config_path is not None else envs.VLLM_NEURON_ERGO_DUO_ATTN_CONFIG
        if not path:
            return None
        from .duo_attention import load_duo_attention_map

        head_map = load_duo_attention_map(path)
        for layer in self.layers:
            if layer.self_attn.sliding_window is None:
                layer.self_attn.duo_head_map = head_map
        return head_map

    def init_reasoning_kv_hygiene(
        self,
        think_start_token_id: int = 128000,
        think_end_token_id: int = 128001,
        block_size: int = 16,
    ):
        """Wave-4 #13: Initialize lossless ephemeral-</think> APC tracker and R-KV budget."""
        tracker = None
        if envs.VLLM_NEURON_ERGO_THINK_APC_HYGIENE:
            from .reasoning_kv_hygiene import ThinkAPCHygieneTracker

            tracker = ThinkAPCHygieneTracker(
                think_start_token_id=think_start_token_id,
                think_end_token_id=think_end_token_id,
                block_size=block_size,
            )
        rkv_budget = int(envs.VLLM_NEURON_ERGO_RKV_BUDGET)
        self.think_hygiene_tracker = tracker
        self.rkv_cot_budget = rkv_budget
        return tracker, rkv_budget

    def init_disagg_pd_packer(self, mode: str | None = None):
        """Wave-4 #14: Initialize 2-node Disaggregated PD 16-layer EFA/NIXL KV packer."""
        m = (mode if mode is not None else envs.VLLM_NEURON_ERGO_DISAGG_PD_MODE).strip().lower()
        if m not in ("prefill", "decode"):
            self.disagg_pd_packer = None
            return None
        from .disagg_pd_transfer import ErgoDisaggPDPacker

        self.disagg_pd_packer = ErgoDisaggPDPacker(
            num_layers=len(self.layers),
            sliding_window=self.config.sliding_window,
            global_period=self.config.global_attention_every_n_layers,
            dcp_size=max(
                1,
                next(
                    (l.self_attn.dcp_size for l in self.layers if l.self_attn.sliding_window is None),
                    1,
                ),
            ),
        )
        return self.disagg_pd_packer

    def create_nope_kv_stitcher(self, seam_recompute_tokens: int = 64):
        """Create an experimental NoPE global-layer KV stitcher when enabled (Idea #5)."""
        if not envs.VLLM_NEURON_ERGO_NOPE_KV_STITCH:
            return None
        from .global_kv_offload import global_layer_indices
        from .nope_kv_stitch import ErgoNoPEKVStitcher

        return ErgoNoPEKVStitcher(
            sliding_window=self.config.sliding_window,
            seam_recompute_tokens=seam_recompute_tokens,
            global_layer_indices=global_layer_indices(self.config),
        )

    def initialize_runtime_process_groups(self) -> None:
        """Pre-create and distribute shared KV-replica and hierarchical AR groups
        outside meta/tracing.

        Traverses attention layers in deterministic order, obtains each shared
        group once, and assigns it to every eligible layer. Idempotent.
        """
        from .prefill_comm import get_hierarchical_ar_groups, get_kv_replica_group

        if (
            envs.VLLM_NEURON_ERGO_HIERARCHICAL_AR
            and self.world_size > 4
            and self.world_size % 4 == 0
        ):
            get_hierarchical_ar_groups(self.tp_group, intra_size=4)

        shared_groups: dict[tuple[int, int, int], object] = {}
        for layer in self.layers:
            attn = layer.self_attn
            if not attn.is_kv_group_prefill_eligible():
                attn.kv_replica_group = None
                continue
            key = (id(attn.tp_group), attn.num_kv_replicas, id(attn.dcp_group))
            if attn.kv_replica_group is not None:
                shared_groups.setdefault(key, attn.kv_replica_group)
                continue
            kv_group = shared_groups.get(key)
            if kv_group is None:
                kv_group = get_kv_replica_group(
                    attn.tp_group, attn.num_kv_replicas, dcp_group=attn.dcp_group
                )
                shared_groups[key] = kv_group
            attn.initialize_kv_replica_group(kv_group)

    def forward(
        self,
        input_ids,
        positions,
        attn_metadata,
        rank,
        is_decode,
        aux_hidden_state_layers: list[int] | None = None,
        skip_final_norm: bool = False,
        swift_draft_config=None,
    ):
        sp = not is_decode and self.world_size > 1
        hidden_states = self.embed_tokens(input_ids, scatter_tokens=sp, rank=rank).float()
        position_embeddings = self.rotary_emb(positions, dtype=self.config.torch_dtype)
        # Bucket padding rows write to the null block (slot 0). Layer 0 is a
        # sliding-window layer, never DCP-sharded, so every real token there has
        # a real slot. The MoE drops padding rows from routing, so they wake no
        # expert (decode skips idle experts; prefill runs routed blocks only).
        md0 = attn_metadata.get(self.layers[0].self_attn.layer_name) if attn_metadata else None
        token_mask = md0["slot_mapping"] > 0 if md0 is not None else None
        aux_set = set(aux_hidden_state_layers) if aux_hidden_state_layers else None
        aux_outputs: list[torch.Tensor] = []
        pre_normed_x: torch.Tensor | None = None
        step_cache: dict = {}
        num_layers = len(self.layers)
        skip_layers = swift_draft_config.skip_layers if swift_draft_config is not None else ()
        top_k_override = swift_draft_config.draft_top_k if swift_draft_config is not None else None
        force_swa = (
            swift_draft_config.draft_force_swa_window
            if swift_draft_config is not None
            else None
        )
        for idx, layer in enumerate(self.layers):
            if idx in skip_layers:
                pre_normed_x = None
                continue
            next_norm_w = None
            if idx + 1 < num_layers and (idx + 1) not in skip_layers:
                next_ln = self.layers[idx + 1].input_layernorm
                next_norm_w = (
                    torch.ones_like(next_ln.weight)
                    if next_ln._folded_unit_rms
                    else next_ln.weight
                )
            override_swa = (
                force_swa is not None
                and layer.self_attn.sliding_window is None
                and layer.self_attn.dcp_size == 1
            )
            if override_swa:
                layer.self_attn.sliding_window = force_swa
                try:
                    layer_out = layer(
                        hidden_states,
                        positions,
                        position_embeddings,
                        attn_metadata,
                        is_decode,
                        token_mask,
                        pre_normed_x=pre_normed_x,
                        next_input_norm_weight=next_norm_w,
                        top_k_override=top_k_override,
                        step_cache=step_cache,
                    )
                finally:
                    layer.self_attn.sliding_window = None
            else:
                layer_out = layer(
                    hidden_states,
                    positions,
                    position_embeddings,
                    attn_metadata,
                    is_decode,
                    token_mask,
                    pre_normed_x=pre_normed_x,
                    next_input_norm_weight=next_norm_w,
                    top_k_override=top_k_override,
                    step_cache=step_cache,
                )
            if isinstance(layer_out, tuple):
                hidden_states, pre_normed_x = layer_out
            else:
                hidden_states = layer_out
                pre_normed_x = None
            if aux_set is not None and idx in aux_set:
                h_aux = (
                    self.tp_group.all_gather(hidden_states, dim=0)
                    if sp
                    else hidden_states
                )
                aux_outputs.append(h_aux.to(self.config.torch_dtype))
        if not skip_final_norm:
            hidden_states = self.norm(hidden_states)
        if sp:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        if aux_set is not None:
            return hidden_states, aux_outputs
        return hidden_states


class ErgoForCausalLM(nn.Module):
    def __init__(self, config: ErgoConfig):
        super().__init__()
        self.config = config
        self.model = ErgoModel(config)
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        nc = config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        self._gather_logits = nc is not None and (
            nc.max_logprobs != 0 or nc.debug_logits_dir is not None
        )
        self._pretransposed_lm_head = envs.VLLM_NEURON_ERGO_PRETRANSPOSED_LM_HEAD
        vocab_per_rank = config.vocab_size // self.world_size
        if self._pretransposed_lm_head:
            # Store lm_head pre-transposed [H, V_s] once at load time to eliminate
            # the 67 MB/core .t().contiguous() transpose on every decode step.
            self.lm_head = None
            self.lm_head_weight_t = nn.Parameter(
                torch.empty(config.hidden_size, vocab_per_rank, dtype=config.torch_dtype)
            )
            set_weight_loader(
                self.lm_head_weight_t,
                sharding_weight_loader(
                    shard_dim=1,
                    shard_size=vocab_per_rank,
                    num_shards=self.world_size,
                    is_storage_transposed=True,
                ),
            )
        else:
            self.lm_head_weight_t = None
            self.lm_head = neuron_nn.ColumnParallelLinear(
                config.hidden_size,
                config.vocab_size,
                bias=False,
                dtype=config.torch_dtype,
                gather_output=not self.on_device_sampling_config,
                tp_group=self.tp_group.device_group,
            )
            set_weight_loader(
                self.lm_head.weight,
                sharding_weight_loader(
                    shard_dim=0,
                    shard_size=vocab_per_rank,
                    num_shards=self.world_size,
                    is_storage_transposed=False,
                ),
            )
        if self.on_device_sampling_config is not None:
            self.sampler = Sampler(
                self.on_device_sampling_config, process_group=self.tp_group.device_group
            )

    @classmethod
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig):
        return cls(ErgoConfig.from_configs(hf_config, neuron_config))

    def initialize_runtime_process_groups(self) -> None:
        """Initialize Ergo runtime process groups after meta construction."""
        self.model.initialize_runtime_process_groups()

    def init_swift_draft_config(self):
        """Wave-4 #10: Build Ergo-SWIFT self-speculative draft config when enabled."""
        if not envs.VLLM_NEURON_ERGO_SELF_SPEC_SWIFT:
            self.swift_draft_config = None
            return None
        from .self_spec_swift import ErgoSwiftDraftConfig

        self.swift_draft_config = ErgoSwiftDraftConfig.default_for_ergo(
            num_layers=len(self.model.layers)
        )
        return self.swift_draft_config

    @torch.no_grad()
    def apply_exact_norm_gate_folding(
        self,
        bf16_max_abs: float = 1e4,
        fold_linear_norms: bool = False,
    ) -> dict[str, int]:
        """Wave-4 #3 (Audit Fix #10): Algebraically fold sandwich RMSNorm & residual-gate weights.

        1. Residual-gate branch absorption (100% FP32-exact, FP64 intermediate — ALWAYS safe):
           ``post_attn.weight <- attn_gate.branch * post_attn.weight``
           ``post_ffn.weight  <- ffn_gate.branch  * post_ffn.weight``
        2. Optional BF16 linear gamma absorption (``fold_linear_norms=True`` only,
           opt-in to avoid 64-layer compounding BF16 rounding on outlier norm gammas):
           ``qkv_proj_weight <- diag(input_layernorm.weight) @ qkv_proj_weight``
           ``lm_head_weight  <- lm_head_weight @ diag(final_norm.weight)``
        """
        counts = {"gates_folded": 0, "input_norms_folded": 0, "final_norm_folded": 0}
        for layer in self.model.layers:
            if not layer.attention_residual_gate._branch_folded:
                eff_a = (
                    layer.attention_residual_gate.branch.double()
                    * layer.post_attention_layernorm.weight.double()
                ).float()
                layer.post_attention_layernorm.weight.data.copy_(eff_a)
                layer.attention_residual_gate.branch.data.fill_(1.0)
                layer.attention_residual_gate._branch_folded = True
                counts["gates_folded"] += 1

            if not layer.feedforward_residual_gate._branch_folded:
                eff_f = (
                    layer.feedforward_residual_gate.branch.double()
                    * layer.post_feedforward_layernorm.weight.double()
                ).float()
                layer.post_feedforward_layernorm.weight.data.copy_(eff_f)
                layer.feedforward_residual_gate.branch.data.fill_(1.0)
                layer.feedforward_residual_gate._branch_folded = True
                counts["gates_folded"] += 1

            if fold_linear_norms and not layer.input_layernorm._folded_unit_rms:
                gamma = layer.input_layernorm.weight.double().unsqueeze(1)
                folded_qkv = gamma * layer.self_attn.qkv_proj_weight.double()
                if torch.isfinite(folded_qkv).all() and float(folded_qkv.abs().max().item()) <= bf16_max_abs:
                    layer.self_attn.qkv_proj_weight.data.copy_(
                        folded_qkv.to(layer.self_attn.qkv_proj_weight.dtype)
                    )
                    layer.input_layernorm.weight.data.fill_(1.0)
                    layer.input_layernorm._folded_unit_rms = True
                    counts["input_norms_folded"] += 1

        if fold_linear_norms and not self.model.norm._folded_unit_rms:
            gamma_f = self.model.norm.weight.double()
            if self._pretransposed_lm_head and self.lm_head_weight_t is not None:
                folded_lm = gamma_f.unsqueeze(1) * self.lm_head_weight_t.double()
                if torch.isfinite(folded_lm).all() and float(folded_lm.abs().max().item()) <= bf16_max_abs:
                    self.lm_head_weight_t.data.copy_(folded_lm.to(self.lm_head_weight_t.dtype))
                    self.model.norm.weight.data.fill_(1.0)
                    self.model.norm._folded_unit_rms = True
                    counts["final_norm_folded"] = 1
            elif self.lm_head is not None:
                folded_lm = self.lm_head.weight.double() * gamma_f.unsqueeze(0)
                if torch.isfinite(folded_lm).all() and float(folded_lm.abs().max().item()) <= bf16_max_abs:
                    self.lm_head.weight.data.copy_(folded_lm.to(self.lm_head.weight.dtype))
                    self.model.norm.weight.data.fill_(1.0)
                    self.model.norm._folded_unit_rms = True
                    counts["final_norm_folded"] = 1
        return counts

    def init_suffix_proposer(self, num_spec_tokens: int | None = None):
        """Create a zero-parameter Suffix-Automaton proposer when enabled (Idea #1)."""
        k = (
            int(num_spec_tokens)
            if num_spec_tokens is not None
            else int(envs.VLLM_NEURON_ERGO_SUFFIX_SPEC_TOKENS)
        )
        if k <= 0:
            self.suffix_proposer = None
            return None
        from .suffix_proposer import ErgoSuffixProposer

        self.suffix_proposer = ErgoSuffixProposer(num_spec_tokens=k)
        return self.suffix_proposer

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
        attn_metadata: object | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        **kwargs,
    ):
        positions = positions.to(torch.int32)
        md0 = attn_metadata["layers.0.self_attn"]
        max_query_len = md0["max_query_len"]
        is_mixed_ride_along = bool(md0.get("is_mixed_ride_along", False))
        is_decode = (max_query_len <= md0["decode_token_threshold"]) or is_mixed_ride_along
        T = input_ids.shape[0]
        if not is_decode and self.world_size > 1 and T % self.world_size:
            raise ValueError(f"prefill bucket {T} must be a multiple of TP={self.world_size}")

        aux_layers = (
            self.config.neuron_config.aux_hidden_state_layers
            if self.config.neuron_config is not None
            else None
        )
        lm_vocab_local = (
            self.lm_head_weight_t.shape[1]
            if self._pretransposed_lm_head
            else self.lm_head.weight.shape[0]
        )
        use_fused_tail = (
            is_decode
            and envs.VLLM_NEURON_ERGO_TAIL_KERNEL
            and self.on_device_sampling_config is not None
            and not self._gather_logits
            and logit_mask is None
            and spec_decode_metadata is None
            and sampling_positions is not None
            and sampling_positions.shape[0] <= 128
            and lm_vocab_local % 512 == 0
            and not envs.VLLM_NEURON_CPU_MODE
            and (input_ids.device.type != "cpu" or os.environ.get("NKI_SIMULATOR", "0") == "1")
        )
        model_out = self.model(
            input_ids,
            positions,
            attn_metadata,
            rank,
            is_decode,
            aux_hidden_state_layers=aux_layers,
            skip_final_norm=use_fused_tail,
            swift_draft_config=kwargs.get("swift_draft_config"),
        )
        if aux_layers:
            hidden_states, aux_hidden_states = model_out
        else:
            hidden_states = model_out
            aux_hidden_states = None

        if sampling_positions is not None:
            h = torch.index_select(hidden_states, 0, sampling_positions)
        else:
            h = hidden_states

        if use_fused_tail:
            from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

            from .kernels.decode_tail import (
                ergo_fused_norm_lm_head_kernel,
                ergo_fused_norm_lm_head_vsplit_kernel,
                greedy_argmax_from_sharded_logits,
            )

            lm_w_t = (
                self.lm_head_weight_t
                if self._pretransposed_lm_head
                else self.lm_head.weight.t().contiguous()
            )
            tail_kernel = (
                ergo_fused_norm_lm_head_vsplit_kernel
                if (envs.VLLM_NEURON_ERGO_VSPLIT_TAIL and lm_vocab_local % 1024 == 0)
                else ergo_fused_norm_lm_head_kernel
            )
            logits, local_max = wrap_nki(tail_kernel)[2](
                hidden_states=h.float(),
                norm_weight=self.model.norm.weight,
                lm_head_weight_t=lm_w_t,
                eps=self.model.norm.eps,
            )
            if self.on_device_sampling_config.all_greedy:
                sampled = greedy_argmax_from_sharded_logits(
                    logits, local_max, self.tp_group, tp_rank=rank
                )
            else:
                sampled = self.sampler(logits, sampling_params, logit_mask=None, tp_rank=rank)
            if aux_hidden_states is not None:
                return sampled, None, aux_hidden_states
            return sampled, None

        if self._pretransposed_lm_head:
            logits = h.to(self.config.torch_dtype) @ self.lm_head_weight_t
            if self.on_device_sampling_config is None and self.world_size > 1:
                logits = self.tp_group.all_gather(logits, dim=-1)
        else:
            logits = self.lm_head(h.to(self.config.torch_dtype))

        if self.on_device_sampling_config is None:
            return (logits.float(), aux_hidden_states) if aux_hidden_states is not None else logits.float()

        if spec_decode_metadata is not None:
            from vllm_neuron.nn.rejection_sampler import (
                probabilistic_rejection_sampler,
                rejection_sampler,
                resolve_synthetic_conditional_rates,
            )

            synthetic_rates = resolve_synthetic_conditional_rates()
            use_prob_rejection = (
                synthetic_rates is None
                and envs.VLLM_NEURON_ERGO_PROBABILISTIC_REJECTION_SAMPLER
                and not self.on_device_sampling_config.all_greedy
                and sampling_params is not None
            )
            if use_prob_rejection:
                rejected = probabilistic_rejection_sampler(
                    spec_decode_metadata=spec_decode_metadata,
                    logits=logits,
                    sampling_params=sampling_params,
                    tp_group=self.tp_group,
                    tp_rank=rank,
                )
            else:
                sampled = self.sampler(logits, sampling_params, logit_mask=logit_mask, tp_rank=rank)
                rejected = rejection_sampler(
                    spec_decode_metadata,
                    sampled,
                    synthetic_conditional_rates=synthetic_rates,
                )
            return (rejected, aux_hidden_states) if aux_hidden_states is not None else rejected

        sampled = self.sampler(logits, sampling_params, logit_mask=logit_mask, tp_rank=rank)
        gathered = self.tp_group.all_gather(logits, dim=1) if self._gather_logits else None
        if aux_hidden_states is not None:
            return sampled, gathered, aux_hidden_states
        return sampled, gathered

    # -- KV cache -------------------------------------------------------------

    def get_kv_spec(self) -> KVSpec:
        return KVSpec(
            layers=[
                LayerSpec(
                    name=f"layers.{i}.self_attn",
                    num_kv_heads=layer.self_attn.num_kv_heads_per_rank,
                    head_size=layer.self_attn.head_dim,
                    dtype=layer.self_attn.dtype,
                    sliding_window_size=layer.self_attn.sliding_window,
                    chunk_size=None,
                )
                for i, layer in enumerate(self.model.layers)
            ]
        )

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]):
        for i, layer in enumerate(self.model.layers):
            name = f"layers.{i}.self_attn"
            if name not in kv_caches:
                raise KeyError(f"KV cache for layer {name} not initialized")
            layer.self_attn.k_cache = kv_caches[name][0]
            layer.self_attn.v_cache = kv_caches[name][1]
            layer.self_attn.fp8_packed = (
                layer.self_attn.k_cache.dim() == layer.self_attn.v_cache.dim() + 1
            )
            if layer.self_attn.k_cache.dtype in _FP8_DTYPES:
                if layer.self_attn.k_scale is None:
                    layer.self_attn.k_scale = torch.ones(
                        1, dtype=torch.float32, device=layer.self_attn.k_cache.device
                    )
                if layer.self_attn.v_scale is None:
                    layer.self_attn.v_scale = torch.ones(
                        1, dtype=torch.float32, device=layer.self_attn.v_cache.device
                    )

    # -- weights --------------------------------------------------------------

    def _mappings(self) -> dict:
        m = {
            "model.embed_tokens.weight": "tok_embeddings.weight",
            "model.norm.weight": "norm.weight",
            ("lm_head_weight_t" if self._pretransposed_lm_head else "lm_head.weight"): "output.weight",
        }
        for i, layer in enumerate(self.model.layers):
            p, c = f"model.layers.{i}", f"layers.{i}"
            m[f"{p}.self_attn.qkv_proj_weight"] = f"{c}.attention.wqkv.weight"
            m[f"{p}.self_attn.o_proj_weight"] = f"{c}.attention.wo.weight"
            m[f"{p}.self_attn.q_norm_weight"] = f"{c}.attention.q_norm.weight"
            m[f"{p}.self_attn.k_norm_weight"] = f"{c}.attention.k_norm.weight"
            m[f"{p}.input_layernorm.weight"] = f"{c}.attention_norm.weight"
            m[f"{p}.post_attention_layernorm.weight"] = f"{c}.post_attention_norm.weight"
            m[f"{p}.pre_feedforward_layernorm.weight"] = f"{c}.ffn_norm.weight"
            m[f"{p}.post_feedforward_layernorm.weight"] = f"{c}.post_ffn_norm.weight"
            for g, key in (
                ("attention_residual_gate", "post_attention_residual"),
                ("feedforward_residual_gate", "post_ffn_residual"),
            ):
                m[f"{p}.{g}.branch"] = f"{c}.{key}.scale"
                m[f"{p}.{g}.residual"] = f"{c}.{key}.scale"
            if layer.dense:
                m[f"{p}.mlp.up_weight"] = f"{c}.feed_forward.up.weight"
                m[f"{p}.mlp.down_weight"] = f"{c}.feed_forward.down.weight"
            else:
                m.update(layer.mlp.mappings(p, c))
        return m

    def _shard_cache_path(self, checkpoint_path: str) -> str | None:
        """Per-rank cache of converted weights (MXFP4->FP8 done once), opt-in
        via VLLM_NEURON_ERGO_SHARD_CACHE=<dir>. Keyed by the checkpoint, so
        another checkpoint never loads these. Bump _SHARD_LAYOUT when a loader
        changes what it produces."""
        root = os.environ.get("VLLM_NEURON_ERGO_SHARD_CACHE")
        if not root:
            return None
        embed_tag = "bf16e" if envs.VLLM_NEURON_ERGO_BF16_EMBED else "fp32e"
        lm_tag = "lmt" if self._pretransposed_lm_head else "lm"
        ep_path = envs.VLLM_NEURON_ERGO_EXPERT_PERM_PATH
        eplb_path = envs.VLLM_NEURON_ERGO_EPLB_REPLICAS_PATH
        ep_tag = (
            "_eplb" + hashlib.sha1(os.path.realpath(eplb_path).encode()).hexdigest()[:6]
            if eplb_path
            else (
                "_ep" + hashlib.sha1(os.path.realpath(ep_path).encode()).hexdigest()[:6]
                if ep_path
                else ""
            )
        )
        tag = (
            f"tp{self.world_size}_L{len(self.model.layers)}_v{_SHARD_LAYOUT}"
            f"_{embed_tag}_{lm_tag}{ep_tag}_{_checkpoint_fingerprint(checkpoint_path)}"
        )
        return os.path.join(root, tag, f"rank{self.rank:02d}.safetensors")

    def load_weights(self, checkpoint_path: str, device: torch.device, cache_dir: str | None) -> None:
        from safetensors.torch import load_file, save_file

        self.model.rotary_emb.materialize()
        cached = self._shard_cache_path(checkpoint_path)
        if cached and os.path.exists(cached):
            state = load_file(cached, device=str(device) if device.type == "cpu" else "cpu")
            logger.info("[ergo] rank %d: weights from shard cache %s", self.rank, cached)
        else:
            checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
            state = checkpoint.load_sharded_pipelined(
                self.rank, self.world_size, self, self._mappings(), device
            ).state_dict
            flushed = sum(
                getattr(layer.mlp, "load_stats", {}).get("clamped", 0) for layer in self.model.layers
            )
            if flushed:
                logger.info(
                    "[ergo] rank %d: set %d MXFP4 blocks to zero (scale more than 13 binades below "
                    "their row's largest; see mxfp4.py)", self.rank, flushed,
                )
            if cached:
                os.makedirs(os.path.dirname(cached), exist_ok=True)
                save_file({k: v.detach().cpu().contiguous() for k, v in state.items()}, cached + ".tmp")
                os.replace(cached + ".tmp", cached)
        self._load_kv_cache_scales(device)
        missing, unexpected = self.load_state_dict(state, strict=False, assign=True)
        for layer in self.model.layers:
            if not layer.dense and hasattr(layer.mlp, "apply_loaded_permutations"):
                layer.mlp.apply_loaded_permutations()
        if envs.VLLM_NEURON_ERGO_FOLD_NORM_GATES:
            fold_stats = self.apply_exact_norm_gate_folding()
            logger.info("[ergo] Wave-4 #3 norm/gate folding applied: %s", fold_stats)
        # P3 Serving Wiring: initialize enabled optional runtime subsystems cleanly
        self._init_optional_runtime_subsystems()
        missing = [k for k in missing if "k_cache" not in k and "v_cache" not in k]
        if missing:
            logger.warning("[ergo] params without checkpoint data: %s", missing[:20])
        logger.info("[ergo] loaded %d tensors on rank %d", len(state), self.rank)

    def _init_optional_runtime_subsystems(self) -> None:
        """Initialize opt-in Wave-3/Wave-4 runtime subsystems when their env flags are set."""
        self.model.init_global_kv_offload_store()
        self.model.init_shadow_kv_stores()
        self.model.init_duo_attention()
        self.model.init_reasoning_kv_hygiene()
        self.model.init_disagg_pd_packer()
        self.init_suffix_proposer()
        self.init_swift_draft_config()

    def load_weights_lite(self, checkpoint_path: str, device: torch.device, cache_dir: str | None) -> None:
        self.model.rotary_emb.materialize()
        self._load_kv_cache_scales(device)
        # Audit Fix #10: Keep graph-tracing fold flags identical between driverless
        # compile (load_weights_lite) and serving (load_weights)!
        if envs.VLLM_NEURON_ERGO_FOLD_NORM_GATES:
            self.apply_exact_norm_gate_folding()
        self._init_optional_runtime_subsystems()

    def _load_kv_cache_scales(self, device):
        from vllm.config import get_current_vllm_config
        from vllm_neuron.utils.dtype_utils import QUANTIZED_KV_CACHE_DTYPES

        if get_current_vllm_config().cache_config.cache_dtype not in QUANTIZED_KV_CACHE_DTYPES:
            return
        for layer in self.model.layers:
            attn = layer.self_attn
            attn.k_scale = torch.ones(1, 1, dtype=torch.bfloat16, device=device)
            attn.v_scale = torch.ones(1, 1, dtype=torch.bfloat16, device=device)
            attn.k_scale_float = attn.v_scale_float = 1.0
