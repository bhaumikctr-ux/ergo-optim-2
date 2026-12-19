# SPDX-License-Identifier: Apache-2.0
"""Wave-4 #2: Zero-Host-Sync V2 Async Decode Bridge for Amazon Ergo + DCP=8.

``vllm_neuron`` ships a standalone V2 model runner (``neuron_model_runner_v2.py``)
that avoids host<->device synchronization stalls by maintaining an on-device
sampled-token store and pipelining up to 4 batches asynchronously. Ergo was
previously forced back to V1 by three narrow policy gates:
  1. ``decode_context_length_buckets is not None``
  2. ``decode_context_parallel_size > 1``
  3. ``reasoning_config is not None`` (purely host-side output parsing)

With ``VLLM_NEURON_ALLOW_V2_ERGO=1``, ``model_runner_v2_policy.py`` admits Ergo
to V2, and this module provides the Ergo-specific V2 decode bridge:
  * ``ErgoOnDeviceTokenRing``: persistent slot-indexed device-side sampled-token
    store supporting 2..4 in-flight async decode batches without host readback.
  * ``select_ergo_decode_context_bucket``: selects the smallest compiled decode
    context bucket (respecting DCP=8 block-table geometry) for a live batch.
  * ``build_ergo_v2_decode_inputs``: constructs next-step ``input_ids`` directly
    from the on-device ring (zero ``.item()`` / host sync) along with DCP-safe
    positions and bucket metadata.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from vllm_neuron.vllm.model_runner_v2_policy import (
    NEURON_MAX_BATCH_QUEUE_DEPTH,
    NEURON_MIN_BATCH_QUEUE_DEPTH,
)


@dataclass(frozen=True)
class ErgoV2DecodeStepInput:
    """Graph-stable decode inputs built without host-device token sync."""

    step_id: int
    batch_bucket: int
    context_bucket: int
    dcp_local_blocks: int
    input_ids: torch.Tensor
    positions: torch.Tensor
    active_mask: torch.Tensor


class ErgoOnDeviceTokenRing:
    """Persistent on-device sampled-token ring for async pipelined decode.

    Tracks ``max_num_seqs`` persistent request slots and up to
    ``queue_depth`` (in ``[2, 4]``) in-flight steps so step ``t+1`` gathers its
    decode ``input_ids`` directly from the device tensor written by step ``t``
    without waiting for host materialization.
    """

    def __init__(
        self,
        max_num_seqs: int,
        queue_depth: int = 2,
        device: torch.device | str = "cpu",
    ) -> None:
        if not (NEURON_MIN_BATCH_QUEUE_DEPTH <= queue_depth <= NEURON_MAX_BATCH_QUEUE_DEPTH):
            raise ValueError(
                f"queue_depth={queue_depth} must be in "
                f"[{NEURON_MIN_BATCH_QUEUE_DEPTH}, {NEURON_MAX_BATCH_QUEUE_DEPTH}]"
            )
        self.max_num_seqs = int(max_num_seqs)
        self.queue_depth = int(queue_depth)
        self.device = torch.device(device)
        # Ring buffer of last sampled tokens per slot [queue_depth, max_num_seqs]
        self._ring = torch.zeros(
            (self.queue_depth, self.max_num_seqs), dtype=torch.int64, device=self.device
        )
        self._positions = torch.zeros(
            (self.max_num_seqs,), dtype=torch.int64, device=self.device
        )
        self._step_counter = 0

    @property
    def current_step(self) -> int:
        return self._step_counter

    def seed_slot(self, slot: int, token_id: int, position: int) -> None:
        """Seed a newly admitted request slot after prefill completes."""
        slot_idx = int(slot)
        if not (0 <= slot_idx < self.max_num_seqs):
            raise IndexError(f"slot {slot_idx} out of range [0, {self.max_num_seqs})")
        ring_idx = self._step_counter % self.queue_depth
        self._ring[ring_idx, slot_idx] = int(token_id)
        self._positions[slot_idx] = int(position)

    def commit_sampled_on_device(
        self,
        slots: torch.Tensor,
        sampled_tokens: torch.Tensor,
    ) -> int:
        """Write newly sampled tokens into the next ring slot purely on-device."""
        next_step = self._step_counter + 1
        prev_idx = self._step_counter % self.queue_depth
        next_idx = next_step % self.queue_depth
        # Carry forward untouched slots so concurrent async batches stay coherent
        self._ring[next_idx].copy_(self._ring[prev_idx])
        slots_i64 = slots.to(device=self.device, dtype=torch.int64)
        toks_i64 = sampled_tokens.to(device=self.device, dtype=torch.int64).reshape(-1)
        self._ring[next_idx].index_copy_(0, slots_i64, toks_i64)
        self._positions.index_add_(
            0, slots_i64, torch.ones_like(slots_i64, dtype=torch.int64)
        )
        self._step_counter = next_step
        return next_step

    def gather_next_inputs(
        self,
        active_slots: torch.Tensor,
        batch_bucket: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gather padded ``(input_ids, positions, active_mask)`` purely on-device."""
        ring_idx = self._step_counter % self.queue_depth
        n_active = int(active_slots.numel())
        if n_active > batch_bucket:
            raise ValueError(
                f"n_active={n_active} exceeds batch_bucket={batch_bucket}"
            )
        slots_i64 = active_slots.to(device=self.device, dtype=torch.int64)
        input_ids = torch.zeros((batch_bucket,), dtype=torch.int64, device=self.device)
        positions = torch.zeros((batch_bucket,), dtype=torch.int64, device=self.device)
        active_mask = torch.zeros((batch_bucket,), dtype=torch.bool, device=self.device)
        if n_active > 0:
            input_ids[:n_active] = self._ring[ring_idx].index_select(0, slots_i64)
            positions[:n_active] = self._positions.index_select(0, slots_i64)
            active_mask[:n_active] = True
        return input_ids, positions, active_mask


def select_ergo_decode_context_bucket(
    max_seq_len: int,
    context_buckets: list[int] | tuple[int, ...],
    max_model_len: int,
) -> int:
    """Pick the smallest compiled decode context bucket covering ``max_seq_len``."""
    ordered = sorted(int(b) for b in context_buckets if int(b) > 0)
    for b in ordered:
        if max_seq_len <= b:
            return b
    return int(max_model_len)


def build_ergo_v2_decode_inputs(
    ring: ErgoOnDeviceTokenRing,
    active_slots: torch.Tensor,
    max_seq_len: int,
    batch_buckets: list[int] | tuple[int, ...],
    context_buckets: list[int] | tuple[int, ...],
    max_model_len: int,
    block_size: int = 16,
    dcp_size: int = 8,
) -> ErgoV2DecodeStepInput:
    """Build zero-host-sync Ergo V2 decode inputs with DCP-aware bucket geometry."""
    n_active = int(active_slots.numel())
    b_sorted = sorted(int(b) for b in batch_buckets)
    batch_bucket = next((b for b in b_sorted if n_active <= b), b_sorted[-1])
    ctx_bucket = select_ergo_decode_context_bucket(
        max_seq_len=max_seq_len,
        context_buckets=context_buckets,
        max_model_len=max_model_len,
    )
    vblock = max(1, int(block_size) * max(1, int(dcp_size)))
    dcp_local_blocks = (ctx_bucket + vblock - 1) // vblock
    input_ids, positions, active_mask = ring.gather_next_inputs(
        active_slots=active_slots,
        batch_bucket=batch_bucket,
    )
    return ErgoV2DecodeStepInput(
        step_id=ring.current_step,
        batch_bucket=batch_bucket,
        context_bucket=ctx_bucket,
        dcp_local_blocks=dcp_local_blocks,
        input_ids=input_ids,
        positions=positions,
        active_mask=active_mask,
    )
