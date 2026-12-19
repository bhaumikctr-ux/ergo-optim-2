# SPDX-License-Identifier: Apache-2.0
"""Ergo mixture of experts: sigmoid router, 256 non-gated ReLU^2 experts each
followed by its own RMSNorm, and a shared expert with its own RMSNorm.

Layout (TP world of W cores):

* Router weights on every core; each core routes all tokens (fp32 maths).
* Routed experts: expert parallel, ``E / W`` whole experts per core, so the
  per-expert RMSNorm (applied to each expert's output before the weighted sum)
  needs nothing from other cores. Weights are FP8 (e4m3) plus one fp32 scale
  per output row: the exact image of the MXFP4 checkpoint (``mxfp4.py``).
* Shared expert: TP over its intermediate dim; returns a partial sum.

``forward`` returns two partial sums, ``(routed, shared)``: the caller reduces
both over the cores in one collective, then applies ``shared_norm`` to the
shared part (its RMSNorm needs the full sum) and adds the two.
"""

import logging
import os

import torch
from torch import nn
from vllm.distributed.parallel_state import get_tp_group

from vllm_neuron import envs
from vllm_neuron.parallel.neuron_parallel_state import shard_select
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import ErgoConfig

# Routed experts run on three NKI kernels:
# - T < dense4_min_t (default 33, max 32): busy-expert decode kernel (ctl, K2 fused)
# - dense4_min_t <= T <= 128: static 4-expert mid-T "Dense-4" kernel (K3, K2 fused)
# - T > 128: block-sparse prefill kernel (kernels/moe_cte.py, block 128 or 256)
# Dense torch fallback is only used under VLLM_NEURON_CPU_MODE=1,
# VLLM_NEURON_ERGO_MOE_REFERENCE=1, or VLLM_NEURON_ERGO_EXPERTS=torch.
_REFERENCE = os.environ.get("VLLM_NEURON_ERGO_MOE_REFERENCE", "0") == "1"
_TKG_MAX_T = 32
_MID_T_MAX_T = 128
_PREFILL_MIN_T = 129
_PREFILL_BLOCK = 256
from .mxfp4 import MAX_SHIFT, mxfp4_to_fp8_rows

logger = logging.getLogger(__name__)


def relu2(x: torch.Tensor) -> torch.Tensor:
    return torch.relu(x).square()


def route(
    x: torch.Tensor,
    router_weight: torch.Tensor,
    router_bias: torch.Tensor,
    top_k: int,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ergo's router. Returns ``(topk_weights fp32 [T, k], topk_ids [T, k])``.

    Same maths as the reference: fp32 logits from bf16 operands, sigmoid,
    the bias only picks the experts, renormalise, scale, round to bf16.
    """
    logits = x.float() @ router_weight.float()
    scores = torch.sigmoid(logits)
    ids = torch.topk(scores + router_bias, top_k, dim=-1).indices
    w = torch.gather(scores, 1, ids)
    w = w / (w.sum(dim=-1, keepdim=True) + 1e-20) * scale
    return w.to(x.dtype).float(), ids


def dense_routing(weights: torch.Tensor, ids: torch.Tensor, num_experts: int) -> torch.Tensor:
    """``[T, E]`` fp32 with each token's routing weight on its chosen experts, 0 elsewhere."""
    dense = torch.zeros(ids.shape[0], num_experts, dtype=torch.float32, device=ids.device)
    return dense.scatter(1, ids, weights)


def expert_ffn(
    x: torch.Tensor,
    up_w: torch.Tensor,
    up_s: torch.Tensor,
    down_w: torch.Tensor,
    down_s: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """One expert on all tokens: ``rmsnorm(relu2(x Wu) Wd) * g``, fp32 ``[T, H]``.

    ``up_w [H, I]`` / ``down_w [I, H]`` are FP8 with per-output-column scales
    (powers of two, so scaling the bf16 product is exact).
    """
    h = (x @ up_w.to(x.dtype)) * up_s.to(x.dtype)
    h = relu2(h)
    y = (h @ down_w.to(x.dtype)).float() * down_s
    y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps)
    return y * norm_w


# ---------------------------------------------------------------------------
# Weight loaders (rank is a Python int at load time)
# ---------------------------------------------------------------------------


def _ep_rows(
    slice_obj,
    rank: int,
    n: int,
    expert_perm: list[int] | None = None,
    eplb_plan=None,
) -> torch.Tensor:
    if eplb_plan is not None:
        ids = eplb_plan.rank_logical_ids(rank)
        return torch.stack([slice_obj[i] for i in ids])
    if expert_perm is None:
        return slice_obj[rank * n : (rank + 1) * n]
    ids = expert_perm[rank * n : (rank + 1) * n]
    return torch.stack([slice_obj[i] for i in ids])


def _expert_fp8_loader(
    n_local: int,
    stats: dict,
    expert_perm: list[int] | None = None,
    eplb_plan=None,
) -> SafetensorsWeightLoader:
    """[blocks, scales] -> FP8 ``[n_local, in, out]`` (transposed for ``x @ W``)."""

    def transform(slices, rank):
        blocks = _ep_rows(slices[0], rank, n_local, expert_perm, eplb_plan)
        scales = _ep_rows(slices[1], rank, n_local, expert_perm, eplb_plan)
        out = []
        for e in range(n_local):  # one expert at a time keeps host memory small
            w, _, n_clamped = mxfp4_to_fp8_rows(blocks[e], scales[e])
            stats["clamped"] = stats.get("clamped", 0) + n_clamped
            out.append(w.t().contiguous())
        return torch.stack(out)

    return SafetensorsWeightLoader(transform=transform)


def _expert_scale_loader(
    n_local: int,
    expert_perm: list[int] | None = None,
    eplb_plan=None,
) -> SafetensorsWeightLoader:
    """scales -> fp32 ``[n_local, out]`` row scale ``2 ** (max(s) - 5 - 127)``."""

    def transform(slices, rank):
        s = _ep_rows(slices[0], rank, n_local, expert_perm, eplb_plan).to(torch.int32)
        S = s.amax(dim=-1) - MAX_SHIFT
        return torch.exp2((S - 127).to(torch.float32))

    return SafetensorsWeightLoader(transform=transform)


def _ep_loader(
    n_local: int,
    dtype: torch.dtype,
    expert_perm: list[int] | None = None,
    eplb_plan=None,
) -> SafetensorsWeightLoader:
    return SafetensorsWeightLoader(
        transform=lambda slices, rank: _ep_rows(
            slices[0], rank, n_local, expert_perm, eplb_plan
        ).to(dtype)
    )


# ---------------------------------------------------------------------------
# Module
# ---------------------------------------------------------------------------


class ErgoMoE(nn.Module):
    def __init__(self, config: ErgoConfig):
        super().__init__()
        self.tp_group = get_tp_group()
        tp = self.tp_group.world_size
        H, E, I = config.hidden_size, config.num_experts, config.moe_intermediate_size
        Is = config.shared_intermediate_size
        assert E % tp == 0, f"{E} experts do not split over {tp} cores"
        assert Is % tp == 0
        self.num_experts = E
        self.num_local = El = E // tp
        self.top_k = config.num_experts_per_tok
        self.scale = float(config.moe_routed_scaling_factor)
        self.eps = config.rms_norm_eps
        self.dtype = config.torch_dtype
        self.load_stats: dict = {}
        fp8 = torch.float8_e4m3fn

        # Wave-4 #4: Optional DeepSeek EPLB/LPLB redundant hot-expert replication plan
        # (100% mathematically bit-exact; replicates hot experts onto cold ranks).
        self.eplb_plan = None
        self.register_buffer("_eplb_l2p", None, persistent=False)
        self.register_buffer("_eplb_counts", None, persistent=False)
        eplb_path = envs.VLLM_NEURON_ERGO_EPLB_REPLICAS_PATH
        if eplb_path:
            from .eplb_replication import build_eplb_lookup_tensors, load_eplb_plan

            self.eplb_plan = load_eplb_plan(eplb_path, E, tp)
            self.num_local = El = self.eplb_plan.slots_per_rank
            l2p, cnts = build_eplb_lookup_tensors(self.eplb_plan)
            self.register_buffer("_eplb_l2p", l2p, persistent=False)
            self.register_buffer("_eplb_counts", cnts, persistent=False)
        self.total_physical_experts = (
            self.eplb_plan.total_physical_slots if self.eplb_plan is not None else E
        )
        self.prefetch_stats = None

        # Idea #7: Optional load-time hot-expert rank-load-balancing permutation
        # (100% mathematically bit-exact; permutes router cols & EP expert slices).
        self.expert_perm: list[int] | None = None
        perm_path = envs.VLLM_NEURON_ERGO_EXPERT_PERM_PATH
        if perm_path and self.eplb_plan is None:
            from .expert_placement import load_expert_permutation

            self.expert_perm = load_expert_permutation(perm_path, E)

        # Router: gate_kernel is stored (in, out) = [H, E].
        self.router_weight = nn.Parameter(torch.empty(H, E, dtype=self.dtype))
        self.router_bias = nn.Parameter(torch.zeros(E, dtype=torch.float32))
        if self.expert_perm is not None:
            perm_idx = list(self.expert_perm)
            set_weight_loader(
                self.router_weight,
                SafetensorsWeightLoader(
                    transform=lambda slices, _rank, _p=perm_idx: slices[0][:, _p].contiguous()
                ),
            )
            set_weight_loader(
                self.router_bias,
                SafetensorsWeightLoader(
                    transform=lambda slices, _rank, _p=perm_idx: slices[0][_p].contiguous()
                ),
            )

        # Routed experts, this core's slice.
        self.up_weight = nn.Parameter(torch.empty(El, H, I, dtype=fp8))
        self.up_scale = nn.Parameter(torch.empty(El, I, dtype=torch.float32))
        self.down_weight = nn.Parameter(torch.empty(El, I, H, dtype=fp8))
        self.down_scale = nn.Parameter(torch.empty(El, H, dtype=torch.float32))
        self.expert_norm = nn.Parameter(torch.ones(El, H, dtype=torch.float32))
        set_weight_loader(self.up_weight, _expert_fp8_loader(El, self.load_stats, self.expert_perm, self.eplb_plan))
        set_weight_loader(self.down_weight, _expert_fp8_loader(El, self.load_stats, self.expert_perm, self.eplb_plan))
        set_weight_loader(self.up_scale, _expert_scale_loader(El, self.expert_perm, self.eplb_plan))
        set_weight_loader(self.down_scale, _expert_scale_loader(El, self.expert_perm, self.eplb_plan))
        set_weight_loader(self.expert_norm, _ep_loader(El, torch.float32, self.expert_perm, self.eplb_plan))

        # Shared expert: stored (in, out); TP over the intermediate dim.
        n = Is // tp
        self.shared_up = nn.Parameter(torch.empty(H, n, dtype=self.dtype))
        self.shared_down = nn.Parameter(torch.empty(n, H, dtype=self.dtype))
        self.shared_norm_weight = nn.Parameter(torch.ones(H, dtype=torch.float32))
        set_weight_loader(self.shared_up, sharding_weight_loader(shard_dim=1, shard_size=n, num_shards=tp))
        set_weight_loader(self.shared_down, sharding_weight_loader(shard_dim=0, shard_size=n, num_shards=tp))

    def mappings(self, prefix: str, ckpt: str) -> dict:
        f = f"{ckpt}.feed_forward"
        p = f"{prefix}.mlp"
        return {
            f"{p}.router_weight": f"{f}.gate_kernel",
            f"{p}.router_bias": f"{f}.router_bias",
            f"{p}.up_weight": [f"{f}.up_proj", f"{f}.up_proj_scale"],
            f"{p}.up_scale": f"{f}.up_proj_scale",
            f"{p}.down_weight": [f"{f}.down_proj", f"{f}.down_proj_scale"],
            f"{p}.down_scale": f"{f}.down_proj_scale",
            f"{p}.expert_norm": f"{f}.expert_output_norm.scale",
            f"{p}.shared_up": f"{f}.shared_up_proj",
            f"{p}.shared_down": f"{f}.shared_down_proj",
            f"{p}.shared_norm_weight": f"{f}.shared_expert_output_norm.scale",
        }

    def shared_norm(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps)
        return x * self.shared_norm_weight

    def _use_torch_experts(self, x: torch.Tensor) -> bool:
        return (
            _REFERENCE
            or envs.VLLM_NEURON_CPU_MODE
            or envs.VLLM_NEURON_ERGO_EXPERTS == "torch"
            or (x.device.type == "cpu" and os.environ.get("NKI_SIMULATOR", "0") != "1")
        )

    def _routed_tkg(
        self,
        x: torch.Tensor,
        comb: torch.Tensor,
        ctl_ids: torch.Tensor | None = None,
        ctl_count: torch.Tensor | None = None,
        prefetch_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Local experts at decode (T <= 32), skipping experts no token picked. fp32 ``[T, H]``."""
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from .kernels.moe_tkg import (
            ergo_moe_tkg_ctl_fused_kernel,
            ergo_moe_tkg_ctl_kernel,
        )

        dge = envs.VLLM_NEURON_ERGO_TKG_DGE
        nbuf = envs.VLLM_NEURON_ERGO_TKG_NBUF
        fused_epilogue = envs.VLLM_NEURON_ERGO_FUSED_EPILOGUE

        active = None
        if ctl_ids is None or ctl_count is None:
            active = (comb != 0).any(dim=0)                               # [El]
            if prefetch_ids is not None and not torch.compiler.is_compiling():
                from .spec_prefetch import order_local_experts_with_prefetch

                ctl_ids, ctl_count = order_local_experts_with_prefetch(active, prefetch_ids)
            else:
                El = active.shape[0]
                key = (~active).to(torch.int32) * El + torch.arange(
                    El, dtype=torch.int32, device=x.device
                )
                ctl_ids = torch.argsort(key).to(torch.int32).view(1, El, 1)   # busy experts first
                ctl_count = active.sum().to(torch.int32).view(1, 1)

        if fused_epilogue:
            out = wrap_nki(ergo_moe_tkg_ctl_fused_kernel)[2](
                x=x,
                ids=ctl_ids,
                count=ctl_count,
                up_weight=self.up_weight,
                up_scale=self.up_scale,
                down_weight=self.down_weight,
                down_scale=self.down_scale,
                expert_norm=self.expert_norm,
                comb=comb.contiguous(),
                eps=self.eps,
                dge=dge,
                nbuf=nbuf,
            )
            return out[0] if isinstance(out, (tuple, list)) else out

        out = wrap_nki(ergo_moe_tkg_ctl_kernel)[2](
            x=x,
            ids=ctl_ids,
            count=ctl_count,
            up_weight=self.up_weight,
            up_scale=self.up_scale,
            down_weight=self.down_weight,
            dge=dge,
            nbuf=nbuf,
        )
        out = out[0] if isinstance(out, (tuple, list)) else out
        if active is None:
            active = (comb != 0).any(dim=0)
        y = out.sum(0).transpose(1, 2) * self.down_scale.unsqueeze(2)    # [El, H, T]
        y = torch.where(active.view(-1, 1, 1), y, 0.0)  # skipped: never written
        r = torch.rsqrt(y.square().mean(dim=1) + self.eps)                # [El, T]
        w = comb.t() * r                                                  # [El, T]
        return (y * w.unsqueeze(1) * self.expert_norm.unsqueeze(2)).sum(0).t()

    def _routed_mid_t(self, x: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
        """Local experts for mid-T (T <= 128) via K3 static Dense-4 NKI kernel. fp32 ``[T, H]``."""
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from .kernels.moe_tkg import ergo_moe_mid_t_kernel

        out = wrap_nki(ergo_moe_mid_t_kernel)[2](
            x=x,
            up_weight=self.up_weight,
            up_scale=self.up_scale,
            down_weight=self.down_weight,
            down_scale=self.down_scale,
            expert_norm=self.expert_norm,
            comb=comb.contiguous(),
            eps=self.eps,
            dge=envs.VLLM_NEURON_ERGO_TKG_DGE,
            nbuf=envs.VLLM_NEURON_ERGO_TKG_NBUF,
            up_fp8=envs.VLLM_NEURON_ERGO_DENSE4_UP_FP8,
        )
        return out[0] if isinstance(out, (tuple, list)) else out

    def _select_prefill_block_size(self, T: int) -> int:
        mode = envs.VLLM_NEURON_ERGO_MOE_PREFILL_BLOCK
        if mode == "128":
            return 128
        if mode == "256":
            return 256
        # "auto": block-128 for 128 < T <= 4096 (cuts 2-8x padding waste), 256 for T > 4096.
        return 128 if T <= 4096 else 256

    def _routed_blocksparse(self, x: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
        """Local experts on their routed tokens only (prefill). fp32 ``[T, H]``."""
        import vllm_neuron.functional as NF
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from .kernels.moe_cte import ergo_moe_cte_b128_kernel, ergo_moe_cte_kernel

        block_size = self._select_prefill_block_size(x.shape[0])
        aff, tok, blk, cond = NF.build_blockwise_mapping(
            expert_affinities=comb,
            num_local_experts=self.num_local,
            num_experts_per_token=self.top_k,
            block_size=block_size,
            moe_group=self.tp_group,
            tp_degree=1,
        )
        cond = torch.cat([cond, cond.new_zeros(2)])
        if block_size == 128:
            out = wrap_nki(ergo_moe_cte_b128_kernel)[2](
                hidden_states=x,
                expert_affinities_masked=aff.float(),
                up_weight=self.up_weight,
                up_scale=self.up_scale,
                down_weight=self.down_weight,
                down_scale=self.down_scale,
                expert_norm=self.expert_norm,
                token_position_to_id=tok,
                block_to_expert=blk,
                conditions=cond,
                block_size=128,
                eps=self.eps,
            )
            out = out[0] if isinstance(out, (tuple, list)) else out
            return out.float()

        # The block-256 nkilib kernel reads gate/up scale as [E, 2, I]; Ergo has no gate.
        up_s = torch.stack([torch.zeros_like(self.up_scale), self.up_scale], dim=1)
        out = wrap_nki(ergo_moe_cte_kernel)[2](
            hidden_states=x,
            expert_affinities_masked=aff.to(x.dtype),
            up_weight=self.up_weight,
            up_scale=up_s,
            down_weight=self.down_weight,
            down_scale=self.down_scale.view(self.num_local, 1, -1),
            expert_norm=self.expert_norm,
            token_position_to_id=tok,
            block_to_expert=blk,
            conditions=cond,
            block_size=block_size,
            num_static_block=0,
            eps=self.eps,
        )
        out = out[0] if isinstance(out, (tuple, list)) else out
        return out.float()

    def apply_loaded_permutations(self) -> None:
        """Apply optional load-time neuron co-activation permutation (Idea #3)
        after weights are loaded. Mathematically bit-exact identity."""
        nperm_path = envs.VLLM_NEURON_ERGO_NEURON_PERM_PATH
        if not nperm_path:
            return
        from .kernels.moe_tkg_sparse import (
            apply_neuron_coactivation_permutation,
            load_neuron_permutations,
        )

        perms = load_neuron_permutations(nperm_path, self.num_local, self.up_weight.shape[2])
        with torch.no_grad():
            for e, p in enumerate(perms):
                uw, us, dw = apply_neuron_coactivation_permutation(
                    self.up_weight.data[e], self.up_scale.data[e], self.down_weight.data[e], p
                )
                self.up_weight.data[e].copy_(uw)
                self.up_scale.data[e].copy_(us)
                self.down_weight.data[e].copy_(dw)

    @staticmethod
    def compute_expected_max_busy_experts(
        T: int, num_experts: int = 256, top_k: int = 8, num_ranks: int = 64
    ) -> float:
        """Analytical expected straggler ``E[max_{r in 0..R-1} busy_experts(r)]``
        for uniform top-k routing across ``num_ranks`` EP ranks (Idea #9)."""
        el = num_experts // num_ranks
        if T <= 0 or el <= 0:
            return 0.0
        p_busy = 1.0 - (1.0 - top_k / float(num_experts)) ** T
        # Exact CDF of max of `num_ranks` i.i.d. Binomial(el, p_busy) variables
        import math

        pmf = [
            math.comb(el, k) * (p_busy**k) * ((1.0 - p_busy) ** (el - k))
            for k in range(el + 1)
        ]
        cdf = []
        acc = 0.0
        for p in pmf:
            acc += p
            cdf.append(min(1.0, acc))
        # E[max] = sum_{k=1..el} (1 - P(Bin <= k-1)^R)
        return sum(1.0 - (cdf[k - 1] ** num_ranks) for k in range(1, el + 1))

    def resolve_dense4_min_t(self) -> int:
        """Return decode T crossover from dynamic CTL (K2) to static Dense-4 (K3)."""
        if envs.VLLM_NEURON_ERGO_DENSE4_AUTO_CROSSOVER:
            for t in range(1, _TKG_MAX_T + 1):
                if (
                    self.compute_expected_max_busy_experts(
                        t, self.num_experts, self.top_k, max(1, self.tp_group.world_size)
                    )
                    >= self.num_local - 0.5
                ):
                    return t
        return max(1, min(_TKG_MAX_T + 1, envs.VLLM_NEURON_ERGO_DENSE4_MIN_T))

    def compute_shared(self, x: torch.Tensor) -> torch.Tensor:
        """Compute TP-sharded shared expert (using K1c NKI kernel when enabled)."""
        T = x.shape[0]
        n_shared = self.shared_up.shape[1]
        use_fused_shared = (
            envs.VLLM_NEURON_ERGO_FUSED_SHARED_EXPERT
            and T <= _MID_T_MAX_T
            and n_shared % 128 == 0
            and n_shared <= 512
            and x.shape[1] % 256 == 0
            and not self._use_torch_experts(x)
        )
        if use_fused_shared:
            from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

            from .kernels.shared_expert import ergo_shared_expert_kernel

            shared_out = wrap_nki(ergo_shared_expert_kernel)[2](
                x=x.contiguous(),
                shared_up=self.shared_up,
                shared_down=self.shared_down,
            )
            return shared_out[0] if isinstance(shared_out, (tuple, list)) else shared_out
        return relu2(x @ self.shared_up) @ self.shared_down

    def _routed_relu2_sparse(self, x: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
        """Exact ReLU^2 zero-tile-skipping decode MoE (Idea #3)."""
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from .kernels.moe_tkg_sparse import (
            compact_active_relu2_tiles,
            ergo_moe_tkg_relu2_sparse_down_kernel,
        )

        T, H = x.shape
        I = self.up_weight.shape[2]
        IT = I // 128
        routed = torch.zeros(T, H, dtype=torch.float32, device=x.device)
        for e in range(self.num_local):
            h = torch.relu((x @ self.up_weight[e].to(x.dtype)).float() * self.up_scale[e]).square().to(x.dtype)
            h_tiled, active_ids, active_cnt = compact_active_relu2_tiles(h, tile_size=128)
            dn_tiled = self.down_weight[e].view(IT, 128, H)
            y = wrap_nki(ergo_moe_tkg_relu2_sparse_down_kernel)[2](
                h_tiled=h_tiled,
                down_weight_tiled=dn_tiled,
                active_tile_ids=active_ids,
                active_tile_count=active_cnt,
            )
            y = y[0] if isinstance(y, (tuple, list)) else y
            y = y * self.down_scale[e]
            y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + self.eps) * self.expert_norm[e]
            routed = routed + y * comb[:, e : e + 1]
        return routed

    def compute_routed(
        self,
        x: torch.Tensor,
        token_mask=None,
        precomputed_comb: torch.Tensor | None = None,
        ctl_ids: torch.Tensor | None = None,
        ctl_count: torch.Tensor | None = None,
        prefetch_ids: torch.Tensor | None = None,
        top_k_override: int | None = None,
    ) -> torch.Tensor:
        """Compute EP-sharded routed expert partial sum fp32 ``[T, H]``."""
        eff_top_k = self.top_k if top_k_override is None else int(top_k_override)
        if eff_top_k <= 0 and precomputed_comb is None:
            return torch.zeros(x.shape[0], x.shape[1], dtype=torch.float32, device=x.device)

        if precomputed_comb is not None:
            comb = precomputed_comb
        else:
            weights, ids = route(x, self.router_weight, self.router_bias, eff_top_k, self.scale)
            if token_mask is not None and token_mask.shape[0] == x.shape[0]:
                weights = weights * token_mask.unsqueeze(1).to(weights.dtype)
            if self.eplb_plan is not None and self._eplb_l2p is not None and self._eplb_counts is not None:
                from .eplb_replication import remap_routed_ids_to_eplb_physical

                ids = remap_routed_ids_to_eplb_physical(
                    ids, self._eplb_l2p.to(ids.device), self._eplb_counts.to(ids.device)
                )
            comb = dense_routing(weights, ids, self.total_physical_experts)
            if self.tp_group.world_size > 1:
                comb = shard_select(comb, 1, self.tp_group)

        if prefetch_ids is not None and not torch.compiler.is_compiling():
            from .spec_prefetch import PrefetchStats, record_prefetch_accuracy

            if self.prefetch_stats is None:
                self.prefetch_stats = PrefetchStats()
            record_prefetch_accuracy(self.prefetch_stats, prefetch_ids, comb)

        T = x.shape[0]
        dense4_min_t = self.resolve_dense4_min_t()
        if self._use_torch_experts(x):
            return self._routed_reference(x, comb)
        if T >= _PREFILL_MIN_T:
            return self._routed_blocksparse(x, comb)
        if envs.VLLM_NEURON_ERGO_RELU2_SPARSE_DECODE and T <= _TKG_MAX_T and self.up_weight.shape[2] % 128 == 0:
            return self._routed_relu2_sparse(x, comb)
        if T < dense4_min_t and T <= _TKG_MAX_T:
            return self._routed_tkg(
                x, comb, ctl_ids=ctl_ids, ctl_count=ctl_count, prefetch_ids=prefetch_ids
            )
        if T <= _MID_T_MAX_T:
            return self._routed_mid_t(x, comb)
        return self._routed_reference(x, comb)

    def forward_sparse_a2a(
        self,
        x_local: torch.Tensor,
        token_mask=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Wave-4 #1: DeepEP-style sparse All-to-All routed MoE + TP shared expert on SP shards."""
        from .sparse_a2a_moe import sparse_a2a_moe_distributed

        weights, ids = route(x_local, self.router_weight, self.router_bias, self.top_k, self.scale)
        if self.eplb_plan is not None and self._eplb_l2p is not None and self._eplb_counts is not None:
            from .eplb_replication import remap_routed_ids_to_eplb_physical

            ids = remap_routed_ids_to_eplb_physical(
                ids, self._eplb_l2p.to(ids.device), self._eplb_counts.to(ids.device)
            )
        local_mask = token_mask
        if local_mask is not None and local_mask.shape[0] != x_local.shape[0] and self.tp_group.world_size > 1:
            local_mask = shard_select(local_mask, 0, self.tp_group)

        def _run_local(x_recv: torch.Tensor, w_recv: torch.Tensor) -> torch.Tensor:
            return self.compute_routed(x_recv, precomputed_comb=w_recv)

        routed_local, _ = sparse_a2a_moe_distributed(
            x_local=x_local,
            topk_weights=weights,
            topk_ids=ids,
            local_expert_fn=_run_local,
            tp_group=self.tp_group,
            num_local_experts=self.num_local,
            token_mask=local_mask,
        )
        # Shared expert is TP-sharded over intermediate dim: compute on local SP shard
        # and all-gather/reduce-scatter or reduce across TP
        if self.tp_group.world_size > 1:
            x_all = self.tp_group.all_gather(x_local, dim=0)
            shared_full = self.compute_shared(x_all).to(x_local.dtype)
            shared_local = self.tp_group.reduce_scatter(shared_full, dim=0)
        else:
            shared_local = self.compute_shared(x_local)
        return routed_local, shared_local

    def forward(
        self,
        x: torch.Tensor,
        token_mask=None,
        precomputed_comb: torch.Tensor | None = None,
        ctl_ids: torch.Tensor | None = None,
        ctl_count: torch.Tensor | None = None,
        prefetch_ids: torch.Tensor | None = None,
        top_k_override: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """x: bf16 ``[T, H]``, every token; token_mask: bool ``[T]``, False for
        bucket padding. Returns partial sums (fp32 routed, bf16 shared)."""
        # Wave-4 #6: Mirage-style SBUF-resident Shared + Routed super-kernel.
        # Only dispatch at T >= dense4_min_t (where all local experts are statistically
        # busy) so small batches (B=1,2,4,8) NEVER bypass K2 dynamic CTL expert skipping!
        T = x.shape[0]
        if (
            envs.VLLM_NEURON_ERGO_SBUF_SUPERKERNEL
            and top_k_override is None
            and self.resolve_dense4_min_t() <= T <= _MID_T_MAX_T
            and x.shape[1] % 256 == 0
            and self.shared_up.shape[1] % 128 == 0
            and self.shared_up.shape[1] <= 512
            and self.up_weight.shape[2] % 128 == 0
            and not self._use_torch_experts(x)
        ):
            from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

            from .kernels.superkernel_decode import ergo_fused_shared_routed_tkg_kernel

            if precomputed_comb is not None:
                comb = precomputed_comb
            else:
                weights, ids = route(x, self.router_weight, self.router_bias, self.top_k, self.scale)
                if token_mask is not None and token_mask.shape[0] == x.shape[0]:
                    weights = weights * token_mask.unsqueeze(1).to(weights.dtype)
                if self.eplb_plan is not None and self._eplb_l2p is not None and self._eplb_counts is not None:
                    from .eplb_replication import remap_routed_ids_to_eplb_physical

                    ids = remap_routed_ids_to_eplb_physical(
                        ids, self._eplb_l2p.to(ids.device), self._eplb_counts.to(ids.device)
                    )
                comb = dense_routing(weights, ids, self.total_physical_experts)
                if self.tp_group.world_size > 1:
                    comb = shard_select(comb, 1, self.tp_group)
            return wrap_nki(ergo_fused_shared_routed_tkg_kernel)[2](
                x=x.contiguous(),
                shared_up=self.shared_up,
                shared_down=self.shared_down,
                up_weight=self.up_weight,
                up_scale=self.up_scale,
                down_weight=self.down_weight,
                down_scale=self.down_scale,
                expert_norm=self.expert_norm,
                comb=comb.contiguous(),
                eps=self.eps,
            )

        routed = self.compute_routed(
            x,
            token_mask=token_mask,
            precomputed_comb=precomputed_comb,
            ctl_ids=ctl_ids,
            ctl_count=ctl_count,
            prefetch_ids=prefetch_ids,
            top_k_override=top_k_override,
        )
        shared = self.compute_shared(x)
        return routed, shared

    def _routed_reference(self, x: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
        """Every local expert on every token, in torch. fp32 ``[T, H]``."""
        routed = torch.zeros(x.shape[0], x.shape[1], dtype=torch.float32, device=x.device)
        for e in range(self.num_local):
            y = expert_ffn(
                x,
                self.up_weight[e],
                self.up_scale[e],
                self.down_weight[e],
                self.down_scale[e],
                self.expert_norm[e],
                self.eps,
            )
            routed = routed + y * comb[:, e : e + 1]
        return routed
