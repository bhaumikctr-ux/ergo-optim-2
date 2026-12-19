# SPDX-License-Identifier: Apache-2.0
"""Prefill communication and redundant-compute elimination helpers for Amazon Ergo.

Provides:
1. ``get_kv_replica_group``: Stride-1 contiguous KV-replica subgroup
   (``[[0..7], [8..15], ..., [56..63]]`` at TP=64, 8 KV heads) built via
   ``init_model_parallel_group`` with full replica mesh (legal on Trn2 LNC=2).
2. ``apply_half_split_rope``: Exact half-split RoPE + pre-RoPE RMSNorm matching
   ``NF.qkv_proj`` for the 1-per-8 head-group K/V prefill projection.
3. ``chunked_all_to_all``: Hardware-safe cross-device ``all_to_all`` that
   automatically splits any transfer exceeding ``VLLM_NEURON_ERGO_A2A_MAX_MB``
   (default 16 MiB) into sequential ``<= 16 MiB`` chunks so Trn2 never triggers
   the ``>= 32 MiB`` ``__select_mesh_subtype ... op_type 7`` runtime abort.
4. ``local_shard_route_and_gather``: Routes only ``[T/W, H]`` per core in SP
   prefill, packs ``(topk_weights_bf16, topk_ids_int16)`` into ``[T/W, 2*K]``
   bf16 (32 B/tok vs 16 KB/tok), and all-gathers in one tiny collective.
5. ``ep_prefill_dispatch_combine``: Deduplicated EP all-to-all dispatch, local
   expert + per-expert RMSNorm + routing-weight sum, and chunked combine back
   to ``[T/W, H]``.
"""

from __future__ import annotations

import math

import torch
import torch.distributed as dist

from vllm_neuron import envs
from vllm_neuron.parallel.neuron_parallel_state import (
    init_model_parallel_group,
    shard_select,
)

from .moe import dense_routing, route

# Cache of contiguous KV-replica groups keyed by (world_size, num_kv_replicas, group_id)
_KV_REPLICA_GROUPS: dict[tuple[int, int, int], object] = {}
# Cache of 2-level hierarchical AR groups (intra-chip stride-1, inter-chip stride-4)
_HIER_AR_GROUPS: dict[tuple[int, int], tuple[object, object]] = {}


def get_hierarchical_ar_groups(tp_group, intra_size: int = 4):
    """Return Trn2-LNC=2-legal 2-level hierarchical AR subgroups:
    * ``intra_group``: stride 1 (``[[0,1,2,3], [4,5,6,7], ...]``)
    * ``inter_group``: stride 4 (``[[0,4,8,...], [1,5,9,...], ...]``)
    Both strides ``{1, 4}`` are strictly legal on Trn2 LNC=2.
    """
    W = tp_group.world_size
    if W <= intra_size or W % intra_size != 0:
        return None, None
    key = (W, id(tp_group))
    cached = _HIER_AR_GROUPS.get(key)
    if cached is not None:
        return cached
    if torch.compiler.is_compiling():
        # Creating a process group is a collective plus host I/O (the Trn2
        # group-shape check reads sysfs); it cannot run inside a traced forward.
        raise RuntimeError(
            f"Hierarchical AR groups (world_size={W}, intra_size={intra_size}) were "
            "not created before tracing. Call model.initialize_runtime_process_groups() "
            "after exiting the meta device context, not in forward."
        )

    ranks = list(tp_group.ranks)
    intra_ranks = [ranks[i : i + intra_size] for i in range(0, W, intra_size)]
    inter_ranks = [ranks[off::intra_size] for off in range(intra_size)]
    local_rank = getattr(tp_group, "local_rank", tp_group.rank_in_group)
    backend = envs.get_dist_backend()
    intra_g = init_model_parallel_group(
        group_ranks=intra_ranks,
        local_rank=local_rank,
        backend=backend,
        group_name=f"ergo_hier_intra_{intra_size}",
        mesh=intra_ranks,
    )
    inter_g = init_model_parallel_group(
        group_ranks=inter_ranks,
        local_rank=local_rank,
        backend=backend,
        group_name=f"ergo_hier_inter_{W // intra_size}",
        mesh=inter_ranks,
    )
    _HIER_AR_GROUPS[key] = (intra_g, inter_g)
    return intra_g, inter_g


def ergo_all_reduce(tensor: torch.Tensor, tp_group) -> torch.Tensor:
    """All-reduce over ``tp_group``, using pre-initialized 2-level [stride-1 x stride-4]
    hierarchical AR when ``VLLM_NEURON_ERGO_HIERARCHICAL_AR=1``."""
    if tp_group.world_size <= 1:
        return tensor
    if (
        envs.VLLM_NEURON_ERGO_HIERARCHICAL_AR
        and tp_group.world_size % 4 == 0
        and tp_group.world_size > 4
        and tensor.shape[-1] % 4 == 0
    ):
        cached = _HIER_AR_GROUPS.get((tp_group.world_size, id(tp_group)))
        if cached is None:
            raise RuntimeError(
                "VLLM_NEURON_ERGO_HIERARCHICAL_AR=1 requires pre-initialized "
                "hierarchical AR process groups. Call "
                "model.initialize_runtime_process_groups() after exiting the "
                "meta device context and before graph tracing/forward."
            )
        intra_g, inter_g = cached
        if intra_g is not None and inter_g is not None:
            shard = intra_g.reduce_scatter(tensor, dim=-1)
            inter_g.all_reduce(shard)
            return intra_g.all_gather(shard, dim=-1)
    tp_group.all_reduce(tensor)
    return tensor


def ergo_all_reduce_async(tensor: torch.Tensor, tp_group):
    """Launch an asynchronous all-reduce on ``tp_group`` so autonomous Trn2
    CC-cores execute the collective concurrently with local compute.

    Returns ``(tensor, work)`` where ``work`` is a PyTorch distributed ``Work``
    handle (or ``None`` when ``world_size <= 1`` or async is unsupported).
    Callers MUST call ``work.wait()`` (if not None) before reading ``tensor``.
    """
    if tp_group.world_size <= 1:
        return tensor, None
    pg = getattr(tp_group, "device_group", None)
    if pg is not None and not torch.compiler.is_compiling():
        work = dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=pg, async_op=True)
        return tensor, work
    # Inside fullgraph compile or mock TP groups without a torch ProcessGroup:
    # fall back to synchronous ergo_all_reduce (CC-core overlap handled by compiler).
    return ergo_all_reduce(tensor, tp_group), None


def get_kv_replica_group(tp_group, num_kv_replicas: int, dcp_group=None):
    """Return the stride-1 contiguous ``num_kv_replicas``-rank KV-replica group.

    Reuses ``dcp_group`` directly when ``dcp_group.world_size == num_kv_replicas``.
    Otherwise creates and caches a ``NeuronGroupCoordinator`` with full mesh
    ``[[0..R-1], [R..2R-1], ..., [W-R..W-1]]`` (stride 1 — valid on Trn2 LNC=2)
    and stamps its SPMD ``rank_in_group_tensor``.
    """
    if num_kv_replicas <= 1 or tp_group.world_size <= 1:
        return None
    if dcp_group is not None and dcp_group.world_size == num_kv_replicas:
        return dcp_group

    W = tp_group.world_size
    assert W % num_kv_replicas == 0
    key = (W, num_kv_replicas, id(tp_group))
    cached = _KV_REPLICA_GROUPS.get(key)
    if cached is not None:
        return cached
    if torch.compiler.is_compiling():
        # Creating a process group is a collective plus host I/O (the Trn2
        # group-shape check reads sysfs); it cannot run inside a traced forward.
        raise RuntimeError(
            f"KV-replica group (num_kv_replicas={num_kv_replicas}) was not created "
            "before tracing. Call model.initialize_runtime_process_groups() after "
            "exiting the meta device context, not in forward."
        )

    ranks = list(tp_group.ranks)
    group_ranks = [
        ranks[i : i + num_kv_replicas] for i in range(0, W, num_kv_replicas)
    ]
    local_rank = getattr(tp_group, "local_rank", tp_group.rank_in_group)
    backend = envs.get_dist_backend()
    kv_group = init_model_parallel_group(
        group_ranks=group_ranks,
        local_rank=local_rank,
        backend=backend,
        group_name=f"ergo_kv_replica_{num_kv_replicas}",
        mesh=group_ranks,
    )
    # Stamp SPMD rank tensor on the same device as tp_group.rank_in_group_tensor
    if hasattr(tp_group, "rank_in_group_tensor"):
        tp_rank_t = tp_group.rank_in_group_tensor
        kv_group.rank_in_group_tensor = torch.tensor(
            [kv_group.rank_in_group],
            dtype=tp_rank_t.dtype,
            device=tp_rank_t.device,
        )
    _KV_REPLICA_GROUPS[key] = kv_group
    return kv_group


def build_trn2_legal_prefill_dcp_groups(tp_group, dcp_size: int):
    """Build prefill DCP subgroups verified against Trn2 LNC=2 legal strides ``{1, 4, 16}``.

    Never creates a group with a refused Trn2 LNC=2 stride (``{2, 8, 32}``):
    * ``cp_kv_group`` (size ``dcp_size``): contiguous stride-1 blocks
      ``[[0..dcp-1], [dcp..2*dcp-1], ...]``.
    * ``dcp_tp_group``: uses stride ``dcp_size`` when ``dcp_size in {1, 4, 16}``;
      when ``dcp_size == 8`` (stride 8 is refused on Trn2 LNC=2), returns
      ``tp_group`` (stride 1) + a 2-hop ``(stride-4, stride-16)`` legality flag
      so no collective ever instantiates a stride-8 process group.
    """
    from vllm_neuron.parallel.neuron_parallel_state import (
        _trn2_group_shape_is_supported,
    )

    W = tp_group.world_size
    assert W % dcp_size == 0
    ranks = list(tp_group.ranks)
    cp_ranks = [ranks[i : i + dcp_size] for i in range(0, W, dcp_size)]
    for grp in cp_ranks:
        assert _trn2_group_shape_is_supported(sorted(grp), lnc=2), (
            f"cp_kv_group {grp} violates Trn2 LNC=2 stride rule"
        )
    cp_kv_group = get_kv_replica_group(tp_group, dcp_size)

    # Check if direct strided dcp_tp_group is Trn2-LNC=2 legal
    dcp_tp_ranks = [ranks[off::dcp_size] for off in range(dcp_size)]
    if all(_trn2_group_shape_is_supported(sorted(grp), lnc=2) for grp in dcp_tp_ranks):
        local_rank = getattr(tp_group, "local_rank", tp_group.rank_in_group)
        backend = envs.get_dist_backend()
        dcp_tp_group = init_model_parallel_group(
            group_ranks=dcp_tp_ranks,
            local_rank=local_rank,
            backend=backend,
            group_name=f"ergo_prefill_dcp_tp_{W // dcp_size}",
            mesh=dcp_tp_ranks,
        )
        return cp_kv_group, dcp_tp_group, True

    # Stride (e.g. 8 at DCP=8, TP=64) is refused on Trn2 LNC=2: fall back to
    # full stride-1 tp_group for output reduction (100% Trn2-legal).
    return cp_kv_group, tp_group, False


def apply_half_split_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply half-split RoPE to ``x`` of shape ``[T, num_heads, head_dim]``."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    rot = torch.cat((-x2, x1), dim=-1)
    return (x * cos.unsqueeze(1) + rot * sin.unsqueeze(1)).to(x.dtype)


def chunked_all_to_all(
    send_tensor: torch.Tensor,
    group,
    max_mb: float | None = None,
) -> torch.Tensor:
    """Trn2-safe ``all_to_all`` that splits transfers exceeding ``max_mb`` MiB.

    ``send_tensor`` has shape ``[W, *payload_shape]`` where ``W = group.world_size``
    and ``send_tensor[r]`` is the slice destined for rank ``r`` in ``group``.
    Whenever the total buffer size exceeds ``max_mb`` MiB (default
    ``VLLM_NEURON_ERGO_A2A_MAX_MB = 16.0``, strictly below Trn2's 32 MiB
    ``op_type 7`` crash threshold), the payload is split along its flattened
    last axis into ``ceil(total_bytes / max_bytes)`` sequential ``all_to_all``
    calls carrying the exact same bytes to the exact same ranks.

    Returns:
        Tensor with the same shape and dtype as ``send_tensor``, where
        ``out[r]`` is the slice received from rank ``r``.
    """
    pg = getattr(group, "device_group", group)
    world_size = (
        group.world_size if hasattr(group, "world_size") else dist.get_world_size(pg)
    )
    if world_size == 1:
        return send_tensor.clone()

    orig_shape = send_tensor.shape
    assert orig_shape[0] == world_size, (
        f"chunked_all_to_all expects dim 0 == world_size ({world_size}), got {orig_shape}"
    )

    limit_mb = float(envs.VLLM_NEURON_ERGO_A2A_MAX_MB if max_mb is None else max_mb)
    max_bytes = max(1, int(limit_mb * 1024 * 1024))
    total_bytes = send_tensor.numel() * send_tensor.element_size()

    if total_bytes <= max_bytes:
        flat = send_tensor.contiguous().view(world_size, -1)
        recv = torch.empty_like(flat)
        dist.all_to_all_single(recv, flat, group=pg)
        return recv.view(orig_shape)

    # Prefer splitting along dim 1 (e.g. token axis T_s of [W, T_s, F]) when the
    # tensor is >= 3D so we never flatten (T_s, F) into a giant 2D column axis
    # whose torch.cat(..., dim=1) exceeds Trn2's 212 KiB/partition SBUF limit
    # ([NCC_IGCA037]). Fall back to flattened dim-1 slicing for 2D inputs.
    if send_tensor.dim() >= 3 and orig_shape[1] > 1:
        row_tail_elems = 1
        for d in orig_shape[2:]:
            row_tail_elems *= d
        bytes_per_t = world_size * row_tail_elems * send_tensor.element_size()
        if bytes_per_t <= max_bytes:
            t_per_chunk = max(1, max_bytes // bytes_per_t)
            recv_chunks_t: list[torch.Tensor] = []
            for t0 in range(0, orig_shape[1], t_per_chunk):
                t1 = min(orig_shape[1], t0 + t_per_chunk)
                sub = send_tensor[:, t0:t1].contiguous()
                sub_flat = sub.view(world_size, -1)
                recv_flat = torch.empty_like(sub_flat)
                dist.all_to_all_single(recv_flat, sub_flat, group=pg)
                recv_chunks_t.append(recv_flat.view(sub.shape))
            return torch.cat(recv_chunks_t, dim=1)

    flat = send_tensor.contiguous().view(world_size, -1)
    cols = flat.shape[1]
    if cols == 1:
        recv = torch.empty_like(flat)
        dist.all_to_all_single(recv, flat, group=pg)
        return recv.view(orig_shape)

    # Split along the flattened feature/payload axis so every single all_to_all
    # transfer stays strictly <= max_bytes.
    bytes_per_col_all_ranks = world_size * send_tensor.element_size()
    cols_per_chunk = max(1, max_bytes // bytes_per_col_all_ranks)
    recv_chunks: list[torch.Tensor] = []
    for c0 in range(0, cols, cols_per_chunk):
        c1 = min(cols, c0 + cols_per_chunk)
        send_c = flat[:, c0:c1].contiguous()
        recv_c = torch.empty_like(send_c)
        dist.all_to_all_single(recv_c, send_c, group=pg)
        recv_chunks.append(recv_c)

    return torch.cat(recv_chunks, dim=1).view(orig_shape)


def local_shard_route_and_gather(
    x_shard: torch.Tensor,
    router_weight: torch.Tensor,
    router_bias: torch.Tensor,
    top_k: int,
    scale: float,
    num_experts: int,
    tp_group,
    token_mask: torch.Tensor | None = None,
    eplb_l2p: torch.Tensor | None = None,
    eplb_counts: torch.Tensor | None = None,
    total_physical_experts: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Route only this rank's SP token shard ``[T/W, H]`` and all-gather compact top-K.

    Packs ``(weights_bf16, ids_int16.view(bf16))`` into ``[T/W, 2 * top_k]``
    bf16 (32 bytes/token at ``top_k=8``) and gathers across ``tp_group`` in one
    collective, eliminating 64x redundant FP32 router compute in prefill.

    Returns:
        ``(comb_local [T, El], weights_shard [T/W, K], ids_shard [T/W, K])``.
    """
    out_cols = (
        int(total_physical_experts)
        if total_physical_experts is not None
        else int(num_experts)
    )
    if out_cols > 32767:
        raise ValueError(
            f"local_shard_route_and_gather packs expert IDs as int16 (max 32767); got {out_cols}"
        )
    weights_shard, ids_shard = route(
        x_shard, router_weight, router_bias, top_k, scale
    )
    if token_mask is not None:
        if token_mask.shape[0] == x_shard.shape[0]:
            mask_shard = token_mask
        elif tp_group.world_size > 1:
            mask_shard = shard_select(token_mask, 0, tp_group)
        else:
            mask_shard = token_mask
        weights_shard = weights_shard * mask_shard.unsqueeze(1).to(weights_shard.dtype)

    if tp_group.world_size > 1:
        # Pack fp32 routing weights + int32 expert IDs as torch.int32 (64 B/tok vs
        # 16 KB/tok for dense hidden states). Using an integer collective avoids
        # reinterpreting small expert IDs (0..127) as bf16 subnormals where HW
        # FTZ/DAZ could flush expert IDs to 0.
        w_as_i32 = weights_shard.float().contiguous().view(torch.int32)
        ids_i32 = ids_shard.to(torch.int32).contiguous()
        packed = torch.cat([w_as_i32, ids_i32], dim=-1).contiguous()
        gathered = tp_group.all_gather(packed, dim=0)
        w_all = gathered[:, :top_k].contiguous().view(torch.float32)
        ids_all = gathered[:, top_k:].to(torch.int64)
    else:
        w_all = weights_shard
        ids_all = ids_shard

    if eplb_l2p is not None and eplb_counts is not None:
        from .eplb_replication import remap_routed_ids_to_eplb_physical

        ids_all = remap_routed_ids_to_eplb_physical(
            ids_all, eplb_l2p.to(ids_all.device), eplb_counts.to(ids_all.device)
        )
        # Derive ids_shard from the globally-indexed ids_all so replica choices
        # (token_idx % replica_count) are 100% identical between ids_all & ids_shard!
        ids_shard = (
            shard_select(ids_all, 0, tp_group)
            if tp_group.world_size > 1
            else ids_all
        )

    comb = dense_routing(w_all, ids_all, out_cols)
    if tp_group.world_size > 1:
        comb = shard_select(comb, 1, tp_group)
    return comb, weights_shard, ids_shard


def ep_prefill_dispatch_combine(
    x_shard: torch.Tensor,
    weights_shard: torch.Tensor,
    ids_shard: torch.Tensor,
    moe_module,
    tp_group,
    max_mb: float | None = None,
) -> torch.Tensor:
    """Dropless, deduplicated EP All-to-All prefill routed-expert FFN.

    Each rank holds ``x_shard`` (``[T_s, H]`` bf16) and its local routing
    ``(weights_shard [T_s, K], ids_shard [T_s, K])``:
      1. Deduplicates each token's ``K`` expert IDs by destination EP rank
         ``dest_rank = expert_id // El`` and builds a ``[W, T_s, El]`` per-rank
         local routing table (0 for non-routed tokens -> dropped by local MoE).
      2. Dispatches ``[W, T_s, H + 2 * El]`` bf16 payload (hidden states +
         fp32-as-2x-bf16 local routing weights) via ``chunked_all_to_all``
         (automatically chunked to ``<= 16 MiB`` on Trn2).
      3. Runs ``moe_module``'s local experts + **per-expert fp32 RMSNorm +
         routing-weight sum** on the owning EP rank over the ``W * T_s``
         received rows (skipping 0-weight rows in block-sparse / TKG kernels).
      4. Combines the ``[W, T_s, H]`` bf16 results back to the originating
         ranks via ``chunked_all_to_all`` and sums across destination EP ranks
         to produce ``[T_s, H]`` fp32.
    """
    W = tp_group.world_size
    T_s, H = x_shard.shape
    El = moe_module.num_local

    # Dense [T_s, W * El] -> [W, T_s, El] (each destination rank gets its El weights)
    # Audit Fix #2: use total_physical_experts so EPLB (W * El > num_experts) works!
    total_phys = int(getattr(moe_module, "total_physical_experts", moe_module.num_experts))
    dense_local = dense_routing(weights_shard, ids_shard, total_phys)
    dest_comb = dense_local.view(T_s, W, El).permute(1, 0, 2).contiguous()  # [W, T_s, El]
    dest_active = (dest_comb != 0).any(dim=-1, keepdim=True)  # [W, T_s, 1]

    # Mask inactive token copies to zero before packing. route() already rounds
    # routing weights to bfloat16 (moe.py:73), so packing dest_comb directly as
    # [W, T_s, El] bfloat16 is 100% lossless, halves metadata bandwidth, and
    # eliminates fp32-bits-as-bf16 NaN/subnormal corruption and view mismatches.
    x_rep = x_shard.to(torch.bfloat16).unsqueeze(0).expand(W, T_s, H)
    x_masked = torch.where(dest_active, x_rep, torch.zeros_like(x_rep))
    comb_bf16 = dest_comb.to(torch.bfloat16).contiguous()
    send_payload = torch.cat([x_masked, comb_bf16], dim=-1).contiguous()

    # Step 1: Chunked EP All-to-All dispatch (<= 16 MiB per collective)
    recv_payload = chunked_all_to_all(send_payload, tp_group, max_mb=max_mb)
    recv_x = recv_payload[:, :, :H].reshape(W * T_s, H).contiguous()
    recv_comb = recv_payload[:, :, H:].float().reshape(W * T_s, El).contiguous()

    # Step 2: Run owning EP rank's local experts + per-expert RMSNorm + weighted sum
    T_recv = recv_x.shape[0]
    if moe_module._use_torch_experts(recv_x):
        recv_out = moe_module._routed_reference(recv_x, recv_comb)
    elif T_recv >= 129:
        recv_out = moe_module._routed_blocksparse(recv_x, recv_comb)
    elif T_recv <= 32 and T_recv < max(1, min(33, envs.VLLM_NEURON_ERGO_DENSE4_MIN_T)):
        recv_out = moe_module._routed_tkg(recv_x, recv_comb)
    elif T_recv <= 128:
        recv_out = moe_module._routed_mid_t(recv_x, recv_comb)
    else:
        recv_out = moe_module._routed_reference(recv_x, recv_comb)

    # Step 3: Chunked EP All-to-All combine back to originating shards
    send_back = recv_out.to(torch.bfloat16).view(W, T_s, H).contiguous()
    recv_back = chunked_all_to_all(send_back, tp_group, max_mb=max_mb)

    # Sum across all W EP ranks in fp32 -> [T_s, H]
    return recv_back.float().sum(dim=0)
