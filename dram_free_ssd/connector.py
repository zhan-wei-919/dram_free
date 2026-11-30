"""Minimal native vLLM V1 KVConnector for DRAM-Free SSD prefix caching.

Usage with vLLM (zero modifications to vLLM's KVConnectorFactory required):
  PYTHONPATH=/path/to/dram_free vllm serve ... \
    --enable-prefix-caching \
    --kv-transfer-config '{
      "kv_connector": "DramFreeSSDConnector",
      "kv_connector_module_path": "dram_free_ssd.connector",
      "kv_role": "kv_both",
      "kv_connector_extra_config": {
        "mode": "sync_layerwise",
        "disk_path": "/data1/dram_free_exp/kv_pool/kv_rank_{rank}.bin",
        "disk_capacity_bytes": 107374182400,
        "pipeline_segments": 43,
        "ring_slots": 3,
        "read_io_threads": 12,
        "write_io_threads": 4,
        "pin_numa_start_cpu": 32,
        "pin_numa_num_cpus": 32,
        "use_odirect": true,
        "trace_path": "/data1/dram_free_exp/logs/kv_trace_rank_{rank}.jsonl"
      }
    }'
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch

from vllm.config import VllmConfig
from vllm.distributed.kv_events import KVCacheEvent
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    SupportsHMA,
)
from vllm.logger import init_logger
from vllm.v1.attention.backend import AttentionMetadata
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request

from .layout import extract_layer_index
from .pipeline_backend import DramFreePipelineBackend
from .scheduler import (
    DramFreeStepMetadata,
    DramFreeWorkerMetadata,
    create_vllm_hma_scheduler,
)

logger = init_logger("vllm.dram_free_ssd")

DEFAULT_DISK_CAPACITY_BYTES = 100 * (1024**3)


def _dedup_raw_kv_caches(
    kv_caches: dict[str, torch.Tensor], num_blocks: int
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Deduplicate aliased KV cache storages into [num_blocks, bpb] uint8 views.

    Mirrors vLLM's SimpleCPUOffloadWorker storage resolution while preserving
    ALL layer aliases for shared HMA backing storages (e.g. Qwen3.5/3.6 GDN +
    Full-Attention pools). Each unique storage is named after its EARLIEST
    transformer layer index so layerwise pipelining always finishes loading
    a shared storage before the first layer that reads it.
    """
    ptr_to_entries: dict[int, list[tuple[str, torch.Tensor]]] = {}
    for name, value in kv_caches.items():
        tensors = (
            [value]
            if isinstance(value, torch.Tensor)
            else list(value)
        )
        for sub_i, tensor in enumerate(tensors):
            ptr = tensor.untyped_storage().data_ptr()
            entry_name = name if sub_i == 0 else f"{name}.sub{sub_i}"
            ptr_to_entries.setdefault(ptr, []).append((entry_name, tensor))

    unique_views: dict[str, torch.Tensor] = {}
    layer_aliases: dict[str, str] = {}

    for entries in ptr_to_entries.values():
        # Pick the alias with the smallest transformer layer index as representative
        # so DP segment partitioning schedules this storage before its earliest reader.
        def _sort_key(item: tuple[str, torch.Tensor]) -> tuple[int, str]:
            idx = extract_layer_index(item[0])
            return (idx if idx is not None else 1_000_000, item[0])

        entries_sorted = sorted(entries, key=_sort_key)
        rep_name, tensor = entries_sorted[0]

        storage = tensor.untyped_storage()
        raw = torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
            storage, 0, (storage.nbytes(),)
        )
        el = tensor.element_size()
        page_size_bytes = storage.nbytes() // num_blocks
        outer_dims = [
            d for d in range(tensor.ndim) if tensor.stride(d) * el > page_size_bytes
        ]
        if not outer_dims:
            unique_views[rep_name] = raw.view(num_blocks, -1)
            rep_key = rep_name
        else:
            seg_stride = tensor.stride(outer_dims[0]) * el
            for idx in range(tensor.shape[outer_dims[0]]):
                offset = idx * seg_stride
                chunk = raw[offset : offset + seg_stride]
                unique_views[f"{rep_name}.{idx}"] = chunk.view(num_blocks, -1)
            rep_key = f"{rep_name}.0"

        for alias_name, _ in entries_sorted:
            layer_aliases[alias_name] = rep_key
            if ".sub" in alias_name:
                layer_aliases[alias_name.split(".sub", 1)[0]] = rep_key

    return unique_views, layer_aliases


class DramFreeSSDConnector(KVConnectorBase_V1, SupportsHMA):
    """Native minimal vLLM V1 connector implementing free_dram.md's 3-stage pipeline."""

    @property
    def requires_kv_delivery(self) -> bool:
        return False

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ) -> None:
        super().__init__(vllm_config, role, kv_cache_config)

        extra = self._kv_transfer_config.kv_connector_extra_config or {}
        self.mode: str = str(extra.get("mode", "sync_layerwise"))
        self.disk_capacity_bytes: int = int(
            extra.get("disk_capacity_bytes", DEFAULT_DISK_CAPACITY_BYTES)
        )
        self.pipeline_segments: int = int(extra.get("pipeline_segments", 0))
        self.ring_slots: int = int(extra.get("ring_slots", 3))
        self.max_staging_bytes: int = int(
            extra.get("max_staging_bytes", 256 * 1024 * 1024)
        )
        self.max_write_buf_bytes: int = int(
            extra.get("max_write_buf_bytes", 512 * 1024 * 1024)
        )
        self.read_io_threads: int = int(extra.get("read_io_threads", 12))
        self.write_io_threads: int = int(extra.get("write_io_threads", 4))
        self.pin_numa_start_cpu: int = int(extra.get("pin_numa_start_cpu", -1))
        self.pin_numa_num_cpus: int = int(extra.get("pin_numa_num_cpus", 0))
        self.use_odirect: bool = bool(extra.get("use_odirect", True))
        self.lazy_offload: bool = bool(extra.get("lazy_offload", False))
        self.disk_path_tpl: str = str(
            extra.get("disk_path", "/data1/dram_free_exp/kv_pool/kv_rank_{rank}.bin")
        )
        self.trace_path_tpl: str | None = extra.get("trace_path", None)

        self._scheduler: Any = None
        self._backend: DramFreePipelineBackend | None = None
        self._rank: int = 0

        # Worker-side event -> req_id tracking for get_finished() & worker_meta.
        self._async_load_event_to_reqs: dict[int, list[str]] = {}
        self._launched_async_load_events: set[int] = set()
        self._store_event_to_reqs: dict[int, list[str]] = {}
        self._completed_ssd_stores_for_sched: dict[int, int] = {}
        self._sync_load_launched_for_step: bool = False

        if not vllm_config.cache_config.enable_prefix_caching:
            logger.warning(
                "DramFreeSSDConnector: prefix caching is disabled; connector inactive."
            )
            return

        if role == KVConnectorRole.SCHEDULER:
            self._scheduler = create_vllm_hma_scheduler(
                vllm_config=vllm_config,
                kv_cache_config=kv_cache_config,
                disk_capacity_bytes=self.disk_capacity_bytes,
                async_load=(self.mode == "async_prefetch"),
                lazy_offload=self.lazy_offload,
            )
            logger.info(
                "DramFreeSSDConnector[SCHEDULER]: mode=%s, disk=%.2f GiB, async_load=%s",
                self.mode,
                self.disk_capacity_bytes / (1024**3),
                self.mode == "async_prefetch",
            )
        elif role == KVConnectorRole.WORKER:
            try:
                from vllm.distributed import get_world_group

                self._rank = get_world_group().rank
            except Exception:
                self._rank = 0
            logger.info(
                "DramFreeSSDConnector[WORKER r=%d]: mode=%s, segments=%d, odirect=%s",
                self._rank,
                self.mode,
                self.pipeline_segments,
                self.use_odirect,
            )

    # ==============================
    # Worker-side methods
    # ==============================

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        if self._role != KVConnectorRole.WORKER or not kv_caches:
            return
        assert self._kv_cache_config is not None
        num_blocks = self._kv_cache_config.num_blocks
        unique_views, layer_aliases = _dedup_raw_kv_caches(kv_caches, num_blocks)

        # Match SimpleCPUOffloadScheduler._derive_cpu_config slot count exactly
        # (raw unpadded bpb) so every disk_slot from scheduler is guaranteed in-bounds,
        # while the backing file expands slightly (~1-3%) for strict 4KB O_DIRECT padding.
        raw_total_bpb = sum(int(t.shape[1]) for t in unique_views.values())
        matched_disk_slots = max(1, self.disk_capacity_bytes // raw_total_bpb)

        disk_path = self.disk_path_tpl.format(rank=self._rank)
        trace_path = (
            self.trace_path_tpl.format(rank=self._rank)
            if self.trace_path_tpl
            else None
        )
        self._backend = DramFreePipelineBackend(
            gpu_caches=unique_views,
            disk_path=disk_path,
            disk_capacity_bytes=self.disk_capacity_bytes,
            mode=self.mode,
            pipeline_segments=self.pipeline_segments,
            ring_slots=self.ring_slots,
            max_staging_bytes=self.max_staging_bytes,
            max_write_buf_bytes=self.max_write_buf_bytes,
            read_io_threads=self.read_io_threads,
            write_io_threads=self.write_io_threads,
            pin_numa_start_cpu=self.pin_numa_start_cpu,
            pin_numa_num_cpus=self.pin_numa_num_cpus,
            use_odirect=self.use_odirect,
            rank=self._rank,
            trace_path=trace_path,
            explicit_num_slots=matched_disk_slots,
            layer_aliases=layer_aliases,
        )
        logger.info(
            "DramFreeSSDConnector[WORKER r=%d] initialized: %d kv_caches -> %d unique storages "
            "(%d aliases) -> %d segments, %d disk slots (%.2f GiB), raw_bpb=%d B, aligned_bpb=%d B",
            self._rank,
            len(kv_caches),
            len(unique_views),
            len(layer_aliases),
            self._backend.layout.num_segments,
            self._backend.layout.num_disk_slots,
            self._backend.layout.total_file_bytes / (1024**3),
            self._backend.layout.total_raw_bpb,
            self._backend.layout.total_disk_stride_bpb,
        )

    def _maybe_launch_async_load(self, meta: DramFreeStepMetadata) -> None:
        if (
            self._backend is not None
            and meta.async_load_event >= 0
            and meta.async_load_gpu_blocks
            and meta.async_load_event not in self._launched_async_load_events
        ):
            self._launched_async_load_events.add(meta.async_load_event)
            self._async_load_event_to_reqs[meta.async_load_event] = list(
                meta.async_load_req_ids
            )
            self._backend.submit_async_load(
                event_idx=meta.async_load_event,
                req_ids=meta.async_load_req_ids,
                disk_slots=meta.async_load_disk_slots,
                gpu_blocks=meta.async_load_gpu_blocks,
            )

    def handle_preemptions(self, kv_connector_metadata: KVConnectorMetadata) -> None:
        """Run before preprocess_mamba() in gpu_model_runner.execute_model().

        1. Synchronously load any tail Mamba state blocks (`sync_eager_*`) so
           preprocess_mamba() copies valid restored recurrent states into the
           running slot.
        2. Immediately kick off the background 3-stage layerwise pipeline for all
           remaining attention KV blocks (`sync_load_*`) for an early head-start!
        """
        if self._backend is None or not isinstance(
            kv_connector_metadata, DramFreeStepMetadata
        ):
            return
        if kv_connector_metadata.sync_eager_gpu_blocks:
            self._backend.load_blocks_blocking(
                disk_slots=kv_connector_metadata.sync_eager_disk_slots,
                gpu_blocks=kv_connector_metadata.sync_eager_gpu_blocks,
            )
        if (
            kv_connector_metadata.sync_load_gpu_blocks
            and not self._sync_load_launched_for_step
        ):
            self._sync_load_launched_for_step = True
            self._backend.start_sync_load(
                req_ids=kv_connector_metadata.sync_load_req_ids,
                disk_slots=kv_connector_metadata.sync_load_disk_slots,
                gpu_blocks=kv_connector_metadata.sync_load_gpu_blocks,
            )

    def start_load_kv(self, forward_context: Any, **kwargs: Any) -> None:
        if self._backend is None or not self.has_connector_metadata():
            return
        meta = self._get_connector_metadata()
        assert isinstance(meta, DramFreeStepMetadata)

        if meta.sync_load_gpu_blocks and not self._sync_load_launched_for_step:
            self._sync_load_launched_for_step = True
            self._backend.start_sync_load(
                req_ids=meta.sync_load_req_ids,
                disk_slots=meta.sync_load_disk_slots,
                gpu_blocks=meta.sync_load_gpu_blocks,
            )

        self._maybe_launch_async_load(meta)

    def wait_for_layer_load(self, layer_name: str) -> None:
        if self._backend is not None:
            self._backend.wait_for_layer_load(layer_name)

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: AttentionMetadata,
        **kwargs: Any,
    ) -> None:
        # Background D2H + SSD write is launched cleanly post-forward in get_finished()
        # so it never interferes with active compute streams.
        return

    def wait_for_save(self) -> None:
        self._sync_load_launched_for_step = False
        if self._backend is not None:
            self._backend.finish_sync_load()

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[set[str] | None, set[str] | None]:
        self._sync_load_launched_for_step = False
        if self._backend is None:
            return None, None

        # Finish any sync load if wait_for_save was skipped.
        self._backend.finish_sync_load()

        # On kv_connector_no_forward steps (0 running tokens, only async prefetching),
        # start_load_kv() is skipped by vLLM, so ensure async load is launched here.
        if self.has_connector_metadata():
            meta = self._get_connector_metadata()
            assert isinstance(meta, DramFreeStepMetadata)
            self._maybe_launch_async_load(meta)
            if meta.store_event >= 0 and meta.store_gpu_blocks:
                self._store_event_to_reqs[meta.store_event] = list(meta.store_req_ids)
                self._backend.submit_store(
                    event_idx=meta.store_event,
                    req_ids=meta.store_req_ids,
                    gpu_blocks=meta.store_gpu_blocks,
                    disk_slots=meta.store_disk_slots,
                )

        # Poll completed async loads & stores.
        recving_done: set[str] = set()
        for ev_id in self._backend.poll_completed_async_loads():
            self._launched_async_load_events.discard(ev_id)
            recving_done.update(self._async_load_event_to_reqs.pop(ev_id, ()))

        d2h_done, ssd_done = self._backend.poll_completed_stores()
        for ev_id in ssd_done:
            # Report store completions ONLY via build_connector_worker_meta()
            # (SimpleCPUOffloadWorkerMetadata), matching SimpleCPUOffloadScheduler's
            # refcount-based lifecycle (request_finished always returns False).
            self._store_event_to_reqs.pop(ev_id, None)
            self._completed_ssd_stores_for_sched[ev_id] = (
                self._completed_ssd_stores_for_sched.get(ev_id, 0) + 1
            )
        _ = d2h_done

        return None, (recving_done or None)

    def build_connector_worker_meta(self) -> Any:
        if not self._completed_ssd_stores_for_sched:
            return None
        events = dict(self._completed_ssd_stores_for_sched)
        self._completed_ssd_stores_for_sched.clear()
        try:
            from vllm.v1.simple_kv_offload.metadata import (
                SimpleCPUOffloadWorkerMetadata,
            )

            return SimpleCPUOffloadWorkerMetadata(completed_store_events=events)
        except ImportError:
            return DramFreeWorkerMetadata(completed_store_events=events)

    def shutdown(self) -> None:
        if self._backend is not None:
            self._backend.shutdown()

    # ==============================
    # Scheduler-side methods (HMA)
    # ==============================

    def bind_gpu_block_pool(self, gpu_block_pool: BlockPool) -> None:
        if self._scheduler is not None:
            self._scheduler.bind_gpu_block_pool(gpu_block_pool)

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        if self._scheduler is None:
            return 0, False
        return self._scheduler.get_num_new_matched_tokens(request, num_computed_tokens)

    def update_state_after_alloc(
        self, request: Request, blocks: KVCacheBlocks, num_external_tokens: int
    ) -> None:
        if self._scheduler is not None:
            self._scheduler.update_state_after_alloc(
                request, blocks, num_external_tokens
            )

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        if self._scheduler is None:
            return DramFreeStepMetadata()
        return self._scheduler.build_dram_free_meta(scheduler_output)

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        if self._scheduler is not None:
            self._scheduler.update_connector_output(connector_output)

    def request_finished(
        self, request: Request, block_ids: list[int]
    ) -> tuple[bool, dict[str, Any] | None]:
        return self.request_finished_all_groups(request, (block_ids,))

    def request_finished_all_groups(
        self, request: Request, block_ids: tuple[list[int], ...]
    ) -> tuple[bool, dict[str, Any] | None]:
        if self._scheduler is None:
            return False, None
        return self._scheduler.request_finished_all_groups(request, block_ids)

    def take_events(self) -> Iterable[KVCacheEvent]:
        if self._scheduler is None:
            return ()
        return self._scheduler.take_events()
