# SPDX-License-Identifier: Apache-2.0
import torch
from vllm.v1.spec_decode.metadata import SpecDecodeMetadata

PLACEHOLDER_TOKEN_ID = -1
# Maximum number of speculative draft tokens allowed per request in a single
# step. This value is chosen to be large enough to handle typical use cases.
MAX_SPEC_LEN = 128


def unconditional_to_conditional_rates(rates: list[float]) -> list[float]:
    """Per-position unconditional acceptance rates -> conditional rates c_i = p_i / p_{i-1}.

    Mirrors ``vllm.v1.spec_decode.utils.unconditional_to_conditional_rates``.

    Example:
        >>> unconditional_to_conditional_rates([1.0, 0.58, 0.0])
        [1.0, 0.58, 0.0]
    """
    prev = [1.0, *rates[:-1]]
    return [p / q if q > 0.0 else 0.0 for p, q in zip(rates, prev)]


def resolve_synthetic_conditional_rates() -> list[float] | None:
    """Per-position conditional acceptance rates for the current vLLM config.

    Reads ``speculative_config`` from the ambient vLLM config, so synthetic
    rejection sampling needs no plumbing through ``NeuronConfig``. vLLM has
    already validated and populated the unconditional rates by model-init time
    (``SpeculativeConfig._resolve_synthetic_acceptance_rates``).

    Returns ``None`` when synthetic sampling is not requested (standard greedy
    rejection), and raises if it is requested without usable rates.

    Example:
        >>> # under a vLLM config with rejection_sample_method="synthetic"
        >>> resolve_synthetic_conditional_rates()
        [1.0, 0.58, 0.0]
    """
    from vllm.config import get_current_vllm_config_or_none

    vllm_config = get_current_vllm_config_or_none()
    spec_config = getattr(vllm_config, "speculative_config", None)
    if spec_config is None:
        return None
    if getattr(spec_config, "rejection_sample_method", "standard") != "synthetic":
        return None
    rates = getattr(spec_config, "synthetic_acceptance_rates", None)
    if not rates:
        raise ValueError(
            "rejection_sample_method='synthetic' requires "
            "synthetic_acceptance_rates (or synthetic_acceptance_length, which "
            f"vLLM resolves into them); got {rates!r}."
        )
    return unconditional_to_conditional_rates(list(rates))


@torch.no_grad()
def rejection_sampler(
    spec_decode_metadata: SpecDecodeMetadata,
    target_token_ids: torch.Tensor,  # [num_target_tokens] - sampled token IDs for all positions including bonus
    synthetic_conditional_rates: list[float] | None = None,
) -> torch.Tensor:
    """
    Perform greedy rejection sampling by comparing draft and target token IDs.

    On-device rejection sampler for speculative decoding. Performs deterministic
    rejection sampling by comparing draft tokens with target tokens. Accepts tokens
    sequentially until the first mismatch.

    The sampling step is performed externally by the Sampler module.
    This function only handles the rejection logic.

    When ``synthetic_conditional_rates`` is provided, accept/reject is drawn
    synthetically (``u < rate[pos]``) instead of by draft/target agreement,
    pinning acceptance length to a calibrated target for throughput benchmarking.
    Mirrors upstream vLLM's ``rejection_sample_method="synthetic"``.

    Args:
        spec_decode_metadata: Object containing:
            - draft_token_ids: Flattened draft tokens [num_draft_tokens]
            - num_draft_tokens: Actual number of draft tokens per request (list of ints)
            - max_spec_len: Maximum number of speculative draft tokens per request
            - cu_num_draft_tokens: Cumulative number of draft tokens [batch_size]
        target_token_ids: Sampled token IDs from all positions [num_target_tokens]
            where num_target_tokens = sum(num_draft_tokens) + batch_size
            Positions are interleaved: [drafts_0, bonus_0, drafts_1, bonus_1, ...]
        synthetic_conditional_rates: Optional ``max_spec_len`` per-position
            *conditional* rates ``c_i = P(accept i | accept i-1)``; enables
            synthetic mode. ``None`` (default) => standard greedy.

    Returns:
        ``[batch_size, max_spec_len+1]`` int32 with ``-1`` for rejected
        positions. The last accepted token per request (used by the
        async-spec-decode pipeline) is extracted by the
        ``@async_speculative_decoding`` decorator's epilogue, not here,
        to keep this kernel free of pipeline-specific concerns.

    Example:
        >>> # spec_decode_metadata contains draft_token_ids, cu_num_draft_tokens, etc.
        >>> # target_token_ids: [num_target_tokens] sampled tokens including bonus positions
        >>> result = rejection_sampler(spec_decode_metadata, target_token_ids)
        >>> # result[0] might be [5, 10, 15, 99] if all drafts accepted + bonus
        >>> # or [5, 11, -1, -1] if second position rejected
    """

    assert spec_decode_metadata.max_spec_len <= MAX_SPEC_LEN

    device = target_token_ids.device
    max_spec_len = spec_decode_metadata.max_spec_len
    draft_ids = spec_decode_metadata.draft_token_ids
    cu = spec_decode_metadata.cu_num_draft_tokens
    batch_size = cu.shape[0]

    # Extract bonus tokens from interleaved structure: [drafts_0, bonus_0, drafts_1, bonus_1, ...]
    batch_idx = torch.arange(batch_size, device=device)
    bonus_tokens = target_token_ids[cu + batch_idx]  # [batch_size]

    # Setup 2D indexing: [batch_size, max_spec_len]
    pos = torch.arange(max_spec_len, device=device).unsqueeze(0)  # [1, max_spec_len]
    num_drafts = torch.diff(
        cu, prepend=torch.zeros(1, device=device, dtype=cu.dtype)
    )  # [batch_size]
    valid = pos < num_drafts.unsqueeze(1)  # [batch_size, max_spec_len]

    # Convert flattened draft tokens to 2D (guard empty draft_ids when all num_drafts==0)
    cu_start = torch.cat(
        [torch.zeros(1, device=device, dtype=cu.dtype), cu[:-1]]
    )  # [batch_size]
    if draft_ids.shape[0] > 0:
        draft_idx = (cu_start.unsqueeze(1) + pos).clamp(
            min=0, max=draft_ids.shape[0] - 1
        )
        drafts_2d = torch.where(valid, draft_ids[draft_idx], PLACEHOLDER_TOKEN_ID)
    else:
        drafts_2d = torch.full(
            (batch_size, max_spec_len),
            PLACEHOLDER_TOKEN_ID,
            device=device,
            dtype=draft_ids.dtype,
        )

    # Convert flattened target tokens to 2D
    target_idx = (cu_start.unsqueeze(1) + batch_idx.unsqueeze(1) + pos).clamp(
        max=target_token_ids.shape[0] - 1
    )
    targets_2d = torch.where(valid, target_token_ids[target_idx], PLACEHOLDER_TOKEN_ID)

    # Per-position acceptance mask. Both modes mask invalid positions to False so
    # the sequential early-termination below treats padding as a rejection.
    if synthetic_conditional_rates is not None:
        # Synthetic: accept iff u < rate[pos]. One coin/request broadcast across
        # positions (the step-function schedule needs only one); a [batch,
        # spec_len] draw degenerates in the full graph. Rates via per-scalar
        # torch.full + cat, not torch.tensor(list): the full-graph tracer rejects
        # a lifted list constant but traces scalar-fill factory ops cleanly.
        uniform_probs = torch.rand((batch_size, 1), dtype=torch.float32, device=device)
        rates_row = torch.cat(
            [
                torch.full((1,), r, dtype=torch.float32, device=device)
                for r in synthetic_conditional_rates
            ]
        ).unsqueeze(0)  # [1, max_spec_len]
        matches = (uniform_probs < rates_row) & valid
    else:
        # Standard greedy mode: accept[pos] iff draft matches the target argmax.
        matches = (drafts_2d == targets_2d) & valid

    # Accept until the first non-accepting position: argmax on the inverted mask
    # finds it (sentinel column => all-accepting rows resolve to max_spec_len),
    # then pos-masking enforces early termination. Same for both modes; only
    # `matches` differs.
    mismatches = ~matches  # [batch_size, max_spec_len]
    mismatches_with_sentinel = torch.cat(
        [mismatches, torch.ones(cu.shape[0], 1, device=device, dtype=torch.bool)], dim=1
    )  # [batch_size, max_spec_len + 1]
    first_mismatch_pos = mismatches_with_sentinel.float().argmax(dim=1)  # [batch_size]
    pos_indices = torch.arange(max_spec_len, device=device).unsqueeze(
        0
    )  # [1, max_spec_len]
    # Emit draft on accepted positions, target at the reject boundary, -1 beyond
    # (matches upstream). Greedy: draft == target on accepts, so equivalent to
    # emitting target; synthetic: yields the pretended-accepted draft tokens.
    strictly_accepted = (pos_indices < first_mismatch_pos.unsqueeze(1)) & valid
    boundary = (pos_indices == first_mismatch_pos.unsqueeze(1)) & valid
    output = torch.where(
        strictly_accepted,
        drafts_2d,
        torch.where(boundary, targets_2d, PLACEHOLDER_TOKEN_ID),
    )

    # Add bonus token if all valid drafts for a request were accepted
    # (vacuously True when num_drafts == 0 in a mixed batch so the bonus token
    # is NEVER dropped and a request NEVER emits all -1 placeholders!).
    all_accepted = (matches | ~valid).all(dim=1)
    result = torch.cat(
        [
            output,
            torch.full(
                (batch_size, 1), PLACEHOLDER_TOKEN_ID, device=device, dtype=torch.int32
            ),
        ],
        dim=1,
    )
    result[batch_idx, num_drafts.long()] = torch.where(
        all_accepted, bonus_tokens, PLACEHOLDER_TOKEN_ID
    )

    return result


def _distributed_argmax_sharded(
    scores: torch.Tensor,
    tp_group=None,
    tp_rank: torch.Tensor | None = None,
) -> torch.Tensor:
    """SPMD-safe distributed argmax over vocab-sharded ``scores`` ``[T, V_shard]``.

    Returns global token IDs ``[T]`` int32 with zero host round-trips.
    Sanitizes NaN entries so an all-NaN or partially-NaN row never emits an
    invalid ``-1`` token ID.
    """
    import torch.distributed as dist

    T, V_shard = scores.shape
    clean_scores = torch.nan_to_num(scores.float(), nan=-1e38)
    local_vals, local_idx = clean_scores.max(dim=-1)  # [T], [T]
    if tp_group is None:
        return local_idx.to(torch.int32)

    pg = getattr(tp_group, "device_group", tp_group)
    world_size = (
        tp_group.world_size
        if hasattr(tp_group, "world_size")
        else dist.get_world_size(pg)
    )
    if world_size <= 1:
        return local_idx.to(torch.int32)

    rank_t = (
        tp_rank.to(torch.int64).reshape(1)
        if tp_rank is not None
        else tp_group.rank_in_group_tensor.to(torch.int64).reshape(1)
    )
    global_idx = local_idx.to(torch.int64) + rank_t * V_shard

    # All-reduce MAX of local_vals to find global maximum value per row
    global_max = local_vals.clone()
    dist.all_reduce(global_max, op=dist.ReduceOp.MAX, group=pg)

    # Only the winning shard(s) contribute their global index; take MAX for deterministic tie-break
    is_winner = local_vals >= global_max
    winner_idx = torch.where(
        is_winner, global_idx, torch.full_like(global_idx, -1)
    )
    dist.all_reduce(winner_idx, op=dist.ReduceOp.MAX, group=pg)
    return winner_idx.clamp(min=0).to(torch.int32)


@torch.no_grad()
def probabilistic_rejection_sampler(
    spec_decode_metadata: SpecDecodeMetadata,
    logits: torch.Tensor,  # [num_target_tokens, V_shard]
    sampling_params: torch.Tensor | None = None,  # [num_target_tokens, 3] -> [top_k, top_p, temp]
    tp_group=None,
    tp_rank: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """On-device probabilistic rejection sampler over vocab-sharded logits.

    Supports ``temperature > 0`` (and optional ``top_k`` / ``top_p``) for
    greedy-drafter (``q = delta_x``, e.g. N-gram / EAGLE) verification with
    zero host round-trips:

    1. Scales ``l = logits.float() / tau`` and computes distributed row-max
       ``m_j`` via ``all_reduce(MAX)``.
    2. Computes ``Z_local = exp(l - m_j).sum(-1, keepdim=True)`` and local
       drafted-token ``exp(l_{x_j} - m_j)`` on its owning vocab shard
       ``(x_j // V_shard) == tp_rank``; combines both in ONE ``[T, 2]``
       ``all_reduce(SUM)``.
    3. Draws ``u ~ U(0, 1)`` on-device, accepts draft ``x_j`` iff
       ``u < p(x_j)``, and finds the first rejection ``r_i``.
    4. Samples the correction token from ``p \\ {x_{r_i}}`` via masked
       Gumbel-max (``l_v + G_v`` with ``v = x_{r_i}`` masked to ``-inf`` on its
       owning shard) + distributed argmax, and samples bonus tokens from full
       ``p`` via Gumbel-max + distributed argmax.

    For greedy rows (``tau <= 0``), falls back cleanly to exact greedy target
    comparison (``draft == argmax(logits)``).

    Returns:
        ``[batch_size, max_spec_len + 1]`` int32 with ``-1`` beyond the
        rejection boundary (or bonus token if all drafts accepted).
    """
    import torch.distributed as dist

    assert spec_decode_metadata.max_spec_len <= MAX_SPEC_LEN
    device = logits.device
    T, V_shard = logits.shape
    max_spec_len = spec_decode_metadata.max_spec_len
    draft_ids = spec_decode_metadata.draft_token_ids
    cu = spec_decode_metadata.cu_num_draft_tokens
    batch_size = cu.shape[0]

    pg = getattr(tp_group, "device_group", tp_group) if tp_group is not None else None
    if tp_group is None:
        world_size = 1
    elif hasattr(tp_group, "world_size"):
        world_size = tp_group.world_size
    else:
        world_size = dist.get_world_size(pg)
    if world_size > 1:
        rank_t = (
            tp_rank.to(torch.int64).reshape(1)
            if tp_rank is not None
            else tp_group.rank_in_group_tensor.to(torch.int64).reshape(1)
        )
    else:
        rank_t = torch.zeros(1, dtype=torch.int64, device=device)

    # Map each target position in [0, T) to its corresponding draft token (-1 for bonus slots)
    batch_idx = torch.arange(batch_size, device=device)
    pos = torch.arange(max_spec_len, device=device).unsqueeze(0)  # [1, max_spec_len]
    num_drafts = torch.diff(
        cu, prepend=torch.zeros(1, device=device, dtype=cu.dtype)
    )  # [batch_size]
    valid = pos < num_drafts.unsqueeze(1)  # [batch_size, max_spec_len]
    cu_start = torch.cat(
        [torch.zeros(1, device=device, dtype=cu.dtype), cu[:-1]]
    )  # [batch_size]
    if draft_ids.shape[0] > 0:
        draft_idx = (cu_start.unsqueeze(1) + pos).clamp(
            min=0, max=draft_ids.shape[0] - 1
        )
        drafts_2d = torch.where(valid, draft_ids[draft_idx], PLACEHOLDER_TOKEN_ID)
    else:
        drafts_2d = torch.full(
            (batch_size, max_spec_len),
            PLACEHOLDER_TOKEN_ID,
            device=device,
            dtype=draft_ids.dtype,
        )
    target_idx = (cu_start.unsqueeze(1) + batch_idx.unsqueeze(1) + pos).clamp(
        min=0, max=T - 1
    )

    # Extract per-row sampling parameters (aligned to exact per-request num_drafts + 1!)
    top_k_row: torch.Tensor | None = None
    top_p_row: torch.Tensor | None = None
    if sampling_params is not None:
        if sampling_params.shape[0] == T:
            sp_rows = sampling_params
        else:
            # Broadcast per-request sampling_params [batch_size, 3] using exact
            # per-request row counts (num_drafts + 1), NOT uniform max_spec_len + 1!
            sp_rows = sampling_params.repeat_interleave(num_drafts.long() + 1, dim=0)
        top_k_row = sp_rows[:, 0].to(torch.int64)
        top_p_row = sp_rows[:, 1].float()
        temp = sp_rows[:, 2].float()
    else:
        temp = torch.ones(T, dtype=torch.float32, device=device)

    is_greedy_row = temp <= 1e-6
    safe_tau = torch.where(is_greedy_row, torch.ones_like(temp), temp).unsqueeze(-1)
    l = torch.nan_to_num(logits.float(), nan=-1e38) / safe_tau  # [T, V_shard]

    # Exact top_k / top_p filtering on single-rank eager logits when requested
    if (
        world_size == 1
        and not torch.compiler.is_compiling()
        and (top_k_row is not None or top_p_row is not None)
    ):
        has_topk = top_k_row is not None and bool(((top_k_row > 0) & (top_k_row < V_shard)).any())
        has_topp = top_p_row is not None and bool(((top_p_row > 0.0) & (top_p_row < 1.0)).any())
        if has_topk or has_topp:
            l = l.clone()
            for r in range(T):
                if bool(is_greedy_row[r]):
                    continue
                row_l = l[r]
                if top_k_row is not None:
                    k_val = int(top_k_row[r].item())
                    if 0 < k_val < V_shard:
                        kth = torch.topk(row_l, k_val).values[-1]
                        row_l = torch.where(row_l < kth, torch.full_like(row_l, float("-inf")), row_l)
                if top_p_row is not None:
                    p_val = float(top_p_row[r].item())
                    if 0.0 < p_val < 1.0:
                        s_vals, s_idx = torch.sort(row_l, descending=True)
                        s_probs = torch.softmax(s_vals, dim=-1)
                        cum = torch.cumsum(s_probs, dim=-1)
                        remove = cum > p_val
                        remove[1:] = remove[:-1].clone()
                        remove[0] = False
                        s_vals = s_vals.masked_fill(remove, float("-inf"))
                        row_l = torch.empty_like(row_l).scatter_(0, s_idx, s_vals)
                l[r] = row_l

    # Step 1: Distributed row-max m_j [T, 1]
    row_max = l.max(dim=-1, keepdim=True).values
    if world_size > 1:
        dist.all_reduce(row_max, op=dist.ReduceOp.MAX, group=pg)

    # Build flat draft token ID per target row [T] (-1 for bonus/unused rows).
    # Scatter invalid entries into a sentinel slot at index T, then slice [:T]
    # (100% branchless for torch.compile fullgraph traceability).
    row_draft_padded = torch.full(
        (T + 1,), PLACEHOLDER_TOKEN_ID, dtype=torch.int64, device=device
    )
    valid_flat = valid.reshape(-1)
    t_idx_flat = target_idx.reshape(-1)
    d_tok_flat = drafts_2d.reshape(-1).to(torch.int64)
    safe_idx = torch.where(valid_flat, t_idx_flat, torch.full_like(t_idx_flat, T))
    safe_tok = torch.where(
        valid_flat, d_tok_flat, torch.full_like(d_tok_flat, PLACEHOLDER_TOKEN_ID)
    )
    row_draft_padded.scatter_(0, safe_idx, safe_tok)
    row_draft = row_draft_padded[:T]

    # Step 2: Local Z and local drafted-token exp(l_{x_j} - m_j), reduced in ONE [T, 2] all_reduce
    exp_l = torch.exp(l - row_max)  # [T, V_shard]
    z_local = exp_l.sum(dim=-1, keepdim=True)  # [T, 1]

    owner_rank = torch.div(row_draft, V_shard, rounding_mode="floor")
    is_owner = (row_draft >= 0) & (owner_rank == rank_t)
    local_col = (row_draft % V_shard).clamp(min=0, max=V_shard - 1).unsqueeze(-1)
    gathered_exp = torch.gather(exp_l, 1, local_col)
    exp_draft_local = torch.where(
        is_owner.unsqueeze(-1), gathered_exp, torch.zeros_like(gathered_exp)
    )

    packed_stats = torch.cat([z_local, exp_draft_local], dim=-1).contiguous()  # [T, 2]
    if world_size > 1:
        dist.all_reduce(packed_stats, op=dist.ReduceOp.SUM, group=pg)
    z_total = packed_stats[:, 0]
    exp_draft_total = packed_stats[:, 1]
    p_draft = (exp_draft_total / (z_total + 1e-20)).clamp(0.0, 1.0)  # [T]
    p_draft = torch.where(row_draft >= 0, p_draft, torch.zeros_like(p_draft))

    # Step 3: Sample bonus tokens (unmasked Gumbel-max) & correction tokens (masked Gumbel-max)
    eps = 1e-10
    u_gumbel = torch.rand(
        (T, V_shard), dtype=torch.float32, device=device, generator=generator
    ).clamp(min=eps, max=1.0 - eps)
    gumbel = -torch.log(-torch.log(u_gumbel))

    # Full p sample (used for bonus tokens and greedy comparison)
    full_scores = torch.where(is_greedy_row.unsqueeze(-1), l, l + gumbel)
    full_sampled = _distributed_argmax_sharded(full_scores, tp_group=tp_group, tp_rank=tp_rank)

    # Residual p \ {x_j} sample via masked Gumbel-max (mask v == x_j on its owning shard)
    vocab_local = torch.arange(V_shard, dtype=torch.int64, device=device).unsqueeze(0)
    mask_draft = is_owner.unsqueeze(-1) & (vocab_local == local_col)
    residual_scores = torch.where(
        mask_draft, torch.full_like(full_scores, float("-inf")), full_scores
    )
    residual_sampled = _distributed_argmax_sharded(
        residual_scores, tp_group=tp_group, tp_rank=tp_rank
    )
    # For greedy rows or degenerate point-mass rows (p_draft >= 1 - 1e-6 where
    # masking x_j leaves all -inf), fall back cleanly to full_sampled.
    use_full_corr = is_greedy_row | (p_draft >= 1.0 - 1e-6)
    correction_tokens = torch.where(use_full_corr, full_sampled, residual_sampled)

    # Step 4: Per-position acceptance decision u < p_draft (or exact match for greedy rows)
    u_accept = torch.rand(
        (batch_size, max_spec_len),
        dtype=torch.float32,
        device=device,
        generator=generator,
    )
    if world_size > 1:
        # Broadcast u_accept from rank 0 so all TP ranks agree on accept/reject decisions
        dist.broadcast(u_accept, src=tp_group.ranks[0] if hasattr(tp_group, "ranks") else 0, group=pg)

    p_draft_2d = p_draft[target_idx]
    greedy_2d = is_greedy_row[target_idx]
    full_2d = full_sampled[target_idx]
    corr_2d = correction_tokens[target_idx]

    prob_accept = u_accept < p_draft_2d
    greedy_accept = drafts_2d == full_2d
    matches = torch.where(greedy_2d, greedy_accept, prob_accept) & valid

    # Step 5: Assemble [batch_size, max_spec_len + 1] output
    mismatches_with_sentinel = torch.cat(
        [~matches, torch.ones(batch_size, 1, device=device, dtype=torch.bool)], dim=1
    )
    first_mismatch_pos = mismatches_with_sentinel.float().argmax(dim=1)
    pos_indices = torch.arange(max_spec_len, device=device).unsqueeze(0)
    strictly_accepted = (pos_indices < first_mismatch_pos.unsqueeze(1)) & valid
    boundary = (pos_indices == first_mismatch_pos.unsqueeze(1)) & valid
    output = torch.where(
        strictly_accepted,
        drafts_2d.to(torch.int32),
        torch.where(boundary, corr_2d.to(torch.int32), PLACEHOLDER_TOKEN_ID),
    )

    bonus_tokens = full_sampled[cu + batch_idx]
    all_accepted = (matches | ~valid).all(dim=1)
    result = torch.cat(
        [
            output,
            torch.full(
                (batch_size, 1), PLACEHOLDER_TOKEN_ID, device=device, dtype=torch.int32
            ),
        ],
        dim=1,
    )
    result[batch_idx, num_drafts.long()] = torch.where(
        all_accepted, bonus_tokens.to(torch.int32), PLACEHOLDER_TOKEN_ID
    )
    return result


@torch.no_grad()
def tree_rejection_sampler(
    tree_parent_indices: torch.Tensor,  # [batch_size, S] int64 (-1 for root at col 0)
    draft_token_ids: torch.Tensor,  # [batch_size, S] int32 (col 0 = root / last accepted token)
    target_token_ids: torch.Tensor,  # [batch_size, S] int32 (target sampled token at each node)
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract the longest accepted root-to-leaf path + bonus token for token-tree verification.

    Node ``j > 0`` with parent ``p = tree_parent_indices[b, j]`` is accepted iff
    its parent is accepted AND ``draft_token_ids[b, j] == target_token_ids[b, p]``.
    Returns:
        ``(accepted_tokens [batch_size, max_depth + 1] int32, accepted_node_indices [batch_size, max_depth + 1] int32)``
        padded with ``PLACEHOLDER_TOKEN_ID = -1``.
    """
    B, S = draft_token_ids.shape
    device = draft_token_ids.device
    accepted_paths = torch.full((B, S + 1), PLACEHOLDER_TOKEN_ID, dtype=torch.int32, device=device)
    accepted_nodes = torch.full((B, S + 1), PLACEHOLDER_TOKEN_ID, dtype=torch.int32, device=device)

    for b in range(B):
        parents = tree_parent_indices[b].tolist()
        drafts = draft_token_ids[b].tolist()
        targets = target_token_ids[b].tolist()

        # Root (node 0) is always active; trace longest matching chain from root
        valid_chain: dict[int, list[int]] = {0: [0]}
        best_chain = [0]
        for j in range(1, S):
            p = int(parents[j])
            if p in valid_chain and drafts[j] == targets[p]:
                chain = valid_chain[p] + [j]
                valid_chain[j] = chain
                if len(chain) > len(best_chain):
                    best_chain = chain

        # Emit accepted draft tokens along best_chain[1:] + bonus target token at leaf
        out_tokens = [drafts[node] for node in best_chain[1:]] + [targets[best_chain[-1]]]
        for k, tok in enumerate(out_tokens):
            accepted_paths[b, k] = int(tok)
        for k, node in enumerate(best_chain):
            accepted_nodes[b, k] = int(node)

    return accepted_paths, accepted_nodes
