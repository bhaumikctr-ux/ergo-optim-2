# SPDX-License-Identifier: Apache-2.0
"""Global-Only (16-Layer) Host-DRAM KV Offload Store & Disaggregated PD Mask for Ergo.

Ergo is a 3:1 hybrid architecture (48 sliding-window-512 layers + 16 global layers).
Only the 16 global layers retain long-context history beyond 512 tokens:
  * Total global KV across 16 Trn2 chips = 16 * 2 * 8 * 128 * 2 B = 64 KiB/token
    (4x smaller than a 64-layer dense transformer!).
  * On ``trn2.48xlarge`` (2 TiB Host DRAM), reserving 1 TiB holds ~16M global KV
    tokens (>5x the 3.16M HBM KV pool), eliminating C24/C32 prefix-cache thrashing
    without altering any SA-6 KV cache dtype (preserves BF16 and FP8 global KV).

Also provides ``build_ergo_pd_global_layer_mask`` for Disaggregated Prefill/Decode
(NIXL/EFA) so only the 16 global layers transfer across nodes (4x fewer EFA bytes).
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Iterable

import torch


def build_ergo_pd_global_layer_mask(config) -> list[bool]:
    """Return a boolean mask of length ``num_hidden_layers`` where True marks
    global (full-attention) layers that require long-context KV transfer/offload.

    For Ergo (64 layers, 3:1 hybrid), exactly 16 of 64 entries are True (4x
    smaller transfer/offload volume vs all-layer KV offload or PD NIXL transfer).
    """
    return [not config.is_sliding(i) for i in range(config.num_hidden_layers)]


def global_layer_indices(config) -> list[int]:
    """Return sorted indices of global (non-sliding) layers in Ergo."""
    return [i for i in range(config.num_hidden_layers) if not config.is_sliding(i)]


@dataclass
class _OffloadedBlockEntry:
    block_hash: str
    layer_kv: dict[int, tuple[torch.Tensor, torch.Tensor]]  # layer_idx -> (k_cpu, v_cpu)
    nbytes: int


class ErgoGlobalKVOffloadStore:
    """Lossless LRU Host-DRAM KV block store restricted strictly to Ergo's 16 global layers.

    Guarantees:
      * Exact bit-for-bit round-trip fidelity (preserves dtype: BF16 or FP8 per SA-6).
      * Strictly skips all sliding-window layers (raises ValueError if a sliding
        layer is passed, preventing accidental 4x DRAM/PCIe bloat).
      * Enforces a hard ``max_bytes`` Host-DRAM budget with O(1) LRU eviction.
    """

    def __init__(
        self,
        global_layers: Iterable[int],
        max_bytes: int = 64 * 1024**3,
        pin_memory: bool = False,
    ) -> None:
        if max_bytes <= 0:
            raise ValueError(f"max_bytes must be > 0, got {max_bytes}")
        self.global_layers: frozenset[int] = frozenset(int(i) for i in global_layers)
        if not self.global_layers:
            raise ValueError("global_layers must be non-empty")
        self.max_bytes = int(max_bytes)
        self.pin_memory = bool(pin_memory)
        self._entries: OrderedDict[str, _OffloadedBlockEntry] = OrderedDict()
        self._used_bytes: int = 0
        self.hits: int = 0
        self.misses: int = 0
        self.evictions: int = 0

    @property
    def used_bytes(self) -> int:
        return self._used_bytes

    def __len__(self) -> int:
        return len(self._entries)

    def contains(self, block_hash: str) -> bool:
        return block_hash in self._entries

    def put_block(
        self,
        block_hash: str,
        layer_kv: dict[int, tuple[torch.Tensor, torch.Tensor]],
    ) -> bool:
        """Offload one logical block's global-layer ``(k, v)`` slices to Host DRAM.

        Returns True if stored, False if the single block exceeds ``max_bytes``.
        """
        non_global = [l for l in layer_kv if l not in self.global_layers]
        if non_global:
            raise ValueError(
                f"Refusing to offload non-global (sliding-window) layers {non_global}; "
                f"only global layers {sorted(self.global_layers)} belong in Host-DRAM offload."
            )
        if block_hash in self._entries:
            self._entries.move_to_end(block_hash)
            return True

        staged: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        nbytes = 0
        for layer_idx, (k_t, v_t) in layer_kv.items():
            k_cpu = k_t.detach().to(device="cpu", copy=True).contiguous()
            v_cpu = v_t.detach().to(device="cpu", copy=True).contiguous()
            if self.pin_memory and torch.cuda.is_available():
                k_cpu = k_cpu.pin_memory()
                v_cpu = v_cpu.pin_memory()
            nbytes += k_cpu.numel() * k_cpu.element_size() + v_cpu.numel() * v_cpu.element_size()
            staged[layer_idx] = (k_cpu, v_cpu)

        if nbytes > self.max_bytes:
            return False

        while self._entries and (self._used_bytes + nbytes > self.max_bytes):
            _, evicted = self._entries.popitem(last=False)
            self._used_bytes -= evicted.nbytes
            self.evictions += 1

        self._entries[block_hash] = _OffloadedBlockEntry(
            block_hash=block_hash, layer_kv=staged, nbytes=nbytes
        )
        self._used_bytes += nbytes
        return True

    def get_block(
        self,
        block_hash: str,
        device: torch.device | str | None = None,
    ) -> dict[int, tuple[torch.Tensor, torch.Tensor]] | None:
        """Fetch an offloaded global block by hash (updating LRU recency)."""
        entry = self._entries.get(block_hash)
        if entry is None:
            self.misses += 1
            return None
        self.hits += 1
        self._entries.move_to_end(block_hash)
        if device is None:
            return entry.layer_kv
        return {
            l: (k.to(device=device, non_blocking=self.pin_memory), v.to(device=device, non_blocking=self.pin_memory))
            for l, (k, v) in entry.layer_kv.items()
        }

    def offload_from_model_caches(
        self,
        model,
        block_hash: str,
        physical_block_id: int,
    ) -> bool:
        """Copy physical block ``physical_block_id`` from every global layer's
        KV cache on ``model`` into Host DRAM."""
        layer_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for idx in sorted(self.global_layers):
            attn = model.layers[idx].self_attn
            if attn.k_cache is None or attn.v_cache is None:
                continue
            layer_kv[idx] = (attn.k_cache[physical_block_id], attn.v_cache[physical_block_id])
        if not layer_kv:
            return False
        return self.put_block(block_hash, layer_kv)

    def restore_into_model_caches(
        self,
        model,
        block_hash: str,
        physical_block_id: int,
    ) -> bool:
        """Restore offloaded global block ``block_hash`` into ``physical_block_id``
        of every global layer's KV cache on ``model``. Returns True on hit."""
        entry = self._entries.get(block_hash)
        if entry is None:
            self.misses += 1
            return False
        self.hits += 1
        self._entries.move_to_end(block_hash)
        with torch.no_grad():
            for idx, (k_cpu, v_cpu) in entry.layer_kv.items():
                attn = model.layers[idx].self_attn
                if attn.k_cache is None or attn.v_cache is None:
                    continue
                attn.k_cache[physical_block_id].copy_(k_cpu.to(attn.k_cache.device))
                attn.v_cache[physical_block_id].copy_(v_cpu.to(attn.v_cache.device))
        return True
