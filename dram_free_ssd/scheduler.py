"""Scheduler-side metadata & HMA prefix index for DramFreeSSDConnector.

In vLLM runtime, subclasses vLLM's native SimpleCPUOffloadScheduler (inheriting
full HybridKVCacheCoordinator + DeepSeek-V4 compress_ratio HMA support) while
adding:
  1. Synchronous same-step load mode (is_async=False) for Theorem 1 layerwise
     pipelining (sync_layerwise / sync_bulk) alongside async_prefetch (W > 0).
  2. Clean per-request ID forwarding into connector metadata for telemetry.
  3. A pure-Python StandaloneLRUDiskIndex for zero-dependency unit testing.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Sequence

try:
    from vllm.distributed.kv_transfer.kv_connector.v1.base import (
        KVConnectorMetadata as _KVConnectorMetadataBase,
    )
except ImportError:  # pragma: no cover - local CPU-only unit tests without vllm

    class _KVConnectorMetadataBase:  # type: ignore[no-redef]
        pass


@dataclass
class DramFreeStepMetadata(_KVConnectorMetadataBase):
    """Scheduler -> Worker step metadata."""

    # Sync same-step eager blocks required before preprocess_mamba (e.g. 1 Mamba state block).
    sync_eager_disk_slots: list[int] = field(default_factory=list)
    sync_eager_gpu_blocks: list[int] = field(default_factory=list)

    # Sync same-step layerwise load (executed via start_load_kv + wait_for_layer_load).
    sync_load_req_ids: list[str] = field(default_factory=list)
    sync_load_disk_slots: list[int] = field(default_factory=list)
    sync_load_gpu_blocks: list[int] = field(default_factory=list)

    # Async inter-step prefetch load (executed in background, reported via get_finished).
    async_load_event: int = -1
    async_load_req_ids: list[str] = field(default_factory=list)
    async_load_disk_slots: list[int] = field(default_factory=list)
    async_load_gpu_blocks: list[int] = field(default_factory=list)

    # Background store (GPU -> pinned write buffer -> SSD).
    store_event: int = -1
    store_req_ids: list[str] = field(default_factory=list)
    store_gpu_blocks: list[int] = field(default_factory=list)
    store_disk_slots: list[int] = field(default_factory=list)

    # Preemption / finished req tracking.
    finished_load_req_ids: list[str] = field(default_factory=list)


@dataclass
class DramFreeWorkerMetadata:
    """Worker -> Scheduler step feedback (completed async stores & loads)."""

    completed_store_events: dict[int, int] = field(default_factory=dict)

    def aggregate(self, other: "DramFreeWorkerMetadata") -> "DramFreeWorkerMetadata":
        merged = dict(self.completed_store_events)
        for ev_id, cnt in other.completed_store_events.items():
            merged[ev_id] = merged.get(ev_id, 0) + cnt
        return DramFreeWorkerMetadata(completed_store_events=merged)


class StandaloneLRUDiskIndex:
    """Minimal standalone LRU slot allocator & prefix-hash index (for unit tests)."""

    def __init__(self, num_slots: int) -> None:
        self.num_slots = int(num_slots)
        self._free_slots: list[int] = list(range(num_slots - 1, -1, -1))
        # OrderedDict[block_hash, slot_id] in LRU order (oldest first).
        self._hash_to_slot: OrderedDict[Any, int] = OrderedDict()
        self._slot_refcount: dict[int, int] = {}
        self._pending_commits: dict[int, list[tuple[Any, int]]] = {}

    def match_prefix(self, block_hashes: Sequence[Any]) -> list[int]:
        """Return contiguous prefix of committed disk slot IDs."""
        matched: list[int] = []
        for h in block_hashes:
            slot = self._hash_to_slot.get(h)
            if slot is None:
                break
            self._hash_to_slot.move_to_end(h)
            matched.append(slot)
        return matched

    def pin_slots(self, slots: Sequence[int]) -> None:
        for s in slots:
            self._slot_refcount[s] = self._slot_refcount.get(s, 0) + 1

    def unpin_slots(self, slots: Sequence[int]) -> None:
        for s in slots:
            rc = self._slot_refcount.get(s, 0) - 1
            if rc <= 0:
                self._slot_refcount.pop(s, None)
            else:
                self._slot_refcount[s] = rc

    def allocate_for_store(
        self, event_id: int, block_hashes: Sequence[Any]
    ) -> list[tuple[int, int]]:
        """Allocate disk slots for new hashes; returns list of (idx_in_req, slot_id)."""
        allocs: list[tuple[int, int]] = []
        pending: list[tuple[Any, int]] = []
        for idx, h in enumerate(block_hashes):
            if h in self._hash_to_slot:
                self._hash_to_slot.move_to_end(h)
                continue
            slot = self._pop_slot_or_evict()
            if slot is None:
                break
            self.pin_slots([slot])
            allocs.append((idx, slot))
            pending.append((h, slot))
        if pending:
            self._pending_commits[event_id] = pending
        return allocs

    def commit_store(self, event_id: int) -> None:
        """Publish slots into the lookup index once SSD pwrite finishes."""
        pending = self._pending_commits.pop(event_id, [])
        for h, slot in pending:
            self._hash_to_slot[h] = slot
            self._hash_to_slot.move_to_end(h)
            self.unpin_slots([slot])

    def _pop_slot_or_evict(self) -> int | None:
        if self._free_slots:
            return self._free_slots.pop()
        for h, slot in list(self._hash_to_slot.items()):
            if self._slot_refcount.get(slot, 0) == 0:
                del self._hash_to_slot[h]
                return slot
        return None


def create_vllm_hma_scheduler(
    vllm_config: Any,
    kv_cache_config: Any,
    disk_capacity_bytes: int,
    async_load: bool,
    lazy_offload: bool = False,
) -> Any:
    """Build a vLLM V1 HMA scheduler backed by SimpleCPUOffloadScheduler.

    Wraps vLLM's native HybridKVCacheCoordinator so all DeepSeek-V4 HMA groups
    (compress_ratio=4/128, SWA, Indexer) match and map identically to GPU blocks,
    while allowing `async_load=False` for same-step layerwise pipelining.
    """
    from vllm.utils.math_utils import cdiv
    from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes
    from vllm.v1.kv_cache_interface import MambaSpec
    from vllm.v1.simple_kv_offload.manager import (
        LoadRequestState,
        SimpleCPUOffloadScheduler,
        StoreRequestState,
        TransferMeta,
    )

    scheduler_block_size, hash_block_size = resolve_kv_cache_block_sizes(
        kv_cache_config, vllm_config
    )

    class _DramFreeHMAScheduler(SimpleCPUOffloadScheduler):
        def __init__(self) -> None:
            super().__init__(
                vllm_config=vllm_config,
                kv_cache_config=kv_cache_config,
                cpu_capacity_bytes=disk_capacity_bytes,
                scheduler_block_size=scheduler_block_size,
                hash_block_size=hash_block_size,
                lazy_offload=lazy_offload,
                disk_capacity_bytes=disk_capacity_bytes,
            )
            self._async_load = async_load
            # Track exact local GPU computed tokens from get_num_new_matched_tokens
            # (fixes upstream double-counting when delay_cache_blocks=False in sync mode).
            self._req_local_computed_tokens: dict[str, int] = {}
            # Per-request tail Mamba state block that preprocess_mamba() copies before Layer 0.
            self._req_eager_mamba_blocks: dict[str, tuple[list[int], list[int]]] = {}
            # Track sync-load pinned blocks to release on the next step boundary.
            self._prev_sync_pins: list[tuple[list[int], list[int]]] = []

        def get_num_new_matched_tokens(
            self, request: Any, num_computed_tokens: int
        ) -> tuple[int | None, bool]:
            hit_len, _ = super().get_num_new_matched_tokens(
                request, num_computed_tokens
            )
            if hit_len and hit_len > 0:
                self._req_local_computed_tokens[request.request_id] = int(
                    num_computed_tokens
                )
                return hit_len, self._async_load
            self._req_local_computed_tokens.pop(request.request_id, None)
            return 0, False

        def update_state_after_alloc(
            self, request: Any, blocks: Any, num_external_tokens: int
        ) -> None:
            if self._async_load or num_external_tokens == 0:
                self._req_local_computed_tokens.pop(request.request_id, None)
                super().update_state_after_alloc(request, blocks, num_external_tokens)
                return

            req_id = request.request_id
            block_ids_by_group = blocks.get_block_ids()
            num_groups = len(block_ids_by_group)
            num_local_computed = self._req_local_computed_tokens.pop(req_id, 0)

            if not self._lazy_mode and req_id not in self._reqs_to_store:
                self._reqs_to_store[req_id] = StoreRequestState(
                    request=request,
                    block_ids=tuple([] for _ in range(num_groups)),
                    num_stored_blocks=[0] * num_groups,
                )

            pending = self._pending_cpu_hits.pop(req_id, None)
            if pending is None:
                return

            cpu_hit_blocks_full, _ = pending
            total_computed_tokens = num_local_computed + num_external_tokens
            kv_cache_groups = self.cpu_kv_cache_config.kv_cache_groups

            gpu_block_ids: list[int] = []
            cpu_block_ids: list[int] = []
            eager_gpu_ids: list[int] = []
            eager_cpu_ids: list[int] = []
            cpu_blocks_to_touch: list[Any] = []

            for g in range(num_groups):
                g_spec = kv_cache_groups[g].kv_cache_spec
                g_block_size = self._group_block_size(g_spec)
                n_take_g = num_external_tokens // g_block_size
                cpu_blocks_g = cpu_hit_blocks_full[g][:n_take_g]
                if not cpu_blocks_g:
                    continue

                n_computed_g = cdiv(total_computed_tokens, g_block_size)
                gpu_ext_start = n_computed_g - n_take_g
                group_gpu_ids = block_ids_by_group[g]
                is_mamba = isinstance(g_spec, MambaSpec)

                group_pairs: list[tuple[int, int]] = []
                for i, cpu_blk in enumerate(cpu_blocks_g):
                    if cpu_blk.is_null:
                        continue
                    g_id = group_gpu_ids[gpu_ext_start + i]
                    c_id = cpu_blk.block_id
                    group_pairs.append((g_id, c_id))
                    cpu_blocks_to_touch.append(cpu_blk)

                if is_mamba and group_pairs:
                    # Only the tail Mamba state block is read by preprocess_mamba()
                    # before Layer 0; load it eagerly in handle_preemptions() while
                    # streaming all remaining blocks layerwise!
                    tail_g, tail_c = group_pairs[-1]
                    eager_gpu_ids.append(tail_g)
                    eager_cpu_ids.append(tail_c)
                    for g_id, c_id in group_pairs[:-1]:
                        gpu_block_ids.append(g_id)
                        cpu_block_ids.append(c_id)
                else:
                    for g_id, c_id in group_pairs:
                        gpu_block_ids.append(g_id)
                        cpu_block_ids.append(c_id)

            all_gpu_ids = eager_gpu_ids + gpu_block_ids
            all_cpu_ids = eager_cpu_ids + cpu_block_ids
            if eager_gpu_ids:
                self._req_eager_mamba_blocks[req_id] = (eager_gpu_ids, eager_cpu_ids)

            self.cpu_block_pool.touch(cpu_blocks_to_touch)
            self._free_pending_cpu_hit(pending)

            assert self._gpu_block_pool is not None
            self._gpu_block_pool.touch(
                [self._gpu_block_pool.blocks[bid] for bid in all_gpu_ids]
            )

            assert self._reqs_to_load.get(req_id) is None
            self._reqs_to_load[req_id] = LoadRequestState(
                request=request,
                transfer_meta=TransferMeta(all_gpu_ids, all_cpu_ids),
            )

        def build_dram_free_meta(self, scheduler_output: Any) -> DramFreeStepMetadata:
            # Release disk & GPU pins from the previous synchronous step (already completed).
            if self._prev_sync_pins:
                for gpu_ids, disk_ids in self._prev_sync_pins:
                    if self._gpu_block_pool is not None and gpu_ids:
                        self._gpu_block_pool.free_blocks(
                            [self._gpu_block_pool.blocks[b] for b in gpu_ids]
                        )
                    if disk_ids:
                        self.cpu_block_pool.free_blocks(
                            [self.cpu_block_pool.blocks[b] for b in disk_ids]
                        )
                self._prev_sync_pins.clear()

            base_meta = super().build_connector_meta(scheduler_output)
            meta = DramFreeStepMetadata()

            # Store metadata (same for both sync & async modes).
            if base_meta.store_event >= 0 and base_meta.store_gpu_blocks:
                meta.store_event = base_meta.store_event
                meta.store_gpu_blocks = list(base_meta.store_gpu_blocks)
                meta.store_disk_slots = list(base_meta.store_cpu_blocks)
                meta.store_req_ids = list(
                    self._store_event_to_reqs.get(base_meta.store_event, [])
                )

            # Load metadata: split sync same-step vs async inter-step cleanly.
            if base_meta.load_event >= 0 and base_meta.load_gpu_blocks:
                ev_id = base_meta.load_event
                req_ids = [
                    rid
                    for rid, st in self._reqs_to_load.items()
                    if st.load_event == ev_id
                ]
                if self._async_load:
                    meta.async_load_event = ev_id
                    meta.async_load_req_ids = req_ids
                    meta.async_load_gpu_blocks = list(base_meta.load_gpu_blocks)
                    meta.async_load_disk_slots = list(base_meta.load_cpu_blocks)
                else:
                    eager_g: list[int] = []
                    eager_c: list[int] = []
                    eager_set: set[int] = set()
                    for rid in req_ids:
                        pair = self._req_eager_mamba_blocks.pop(rid, None)
                        if pair is not None:
                            eager_g.extend(pair[0])
                            eager_c.extend(pair[1])
                            eager_set.update(pair[0])

                    meta.sync_eager_gpu_blocks = eager_g
                    meta.sync_eager_disk_slots = eager_c
                    meta.sync_load_req_ids = req_ids
                    if eager_set:
                        layer_g: list[int] = []
                        layer_c: list[int] = []
                        for g_id, c_id in zip(
                            base_meta.load_gpu_blocks, base_meta.load_cpu_blocks
                        ):
                            if g_id not in eager_set:
                                layer_g.append(g_id)
                                layer_c.append(c_id)
                        meta.sync_load_gpu_blocks = layer_g
                        meta.sync_load_disk_slots = layer_c
                    else:
                        meta.sync_load_gpu_blocks = list(base_meta.load_gpu_blocks)
                        meta.sync_load_disk_slots = list(base_meta.load_cpu_blocks)
                    # Sync load finishes within this forward step; pop from async
                    # pending maps and defer pin release to next step boundary.
                    self._load_event_to_reqs.pop(ev_id, None)
                    for rid in req_ids:
                        self._reqs_to_load.pop(rid, None)
                    self._prev_sync_pins.append(
                        (
                            list(base_meta.load_gpu_blocks),
                            list(base_meta.load_cpu_blocks),
                        )
                    )

            return meta

        def reset(self) -> bool:
            if self._prev_sync_pins:
                for gpu_ids, disk_ids in self._prev_sync_pins:
                    if self._gpu_block_pool is not None and gpu_ids:
                        self._gpu_block_pool.free_blocks(
                            [self._gpu_block_pool.blocks[b] for b in gpu_ids]
                        )
                    if disk_ids:
                        self.cpu_block_pool.free_blocks(
                            [self.cpu_block_pool.blocks[b] for b in disk_ids]
                        )
                self._prev_sync_pins.clear()
            return super().reset()

    return _DramFreeHMAScheduler()
