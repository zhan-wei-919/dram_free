"""Lightweight structured JSONL telemetry aligned with free_dram.md symbols."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
import threading
import time
from typing import Any


@dataclass
class TransferRecord:
    """One load or store transfer event recorded for Theorem 1-4 analysis."""

    ts: float
    op: str  # "load" | "store"
    mode: str  # "sync_layerwise" | "sync_bulk" | "async_prefetch" | "dram_cache"
    rank: int
    req_ids: list[str]
    num_blocks: int
    n_segments: int
    payload_bytes: int
    disk_bytes: int
    ssd_io_ms: float  # Sum of Stage-1 SSD O_DIRECT I/O time (T_v)
    h2d_launch_ms: float  # Stage-2 H2D/D2H kernel enqueue time
    wall_ms: float  # End-to-end wall time seen by worker
    layer_wait_ms: float = 0.0  # Cumulative GPU-side wait in wait_for_layer_load
    num_extents: int = 0  # Coalesced O_DIRECT I/O extents (checks chunk coalescing)
    write_buf_inflight_bytes: int = 0  # Tracks B(t) write-buffer occupancy (§7.1)
    extra: dict[str, Any] = field(default_factory=dict)


class TelemetryLogger:
    """Thread-safe JSONL writer + in-memory summary accumulator."""

    def __init__(self, trace_path: str | None = None, rank: int = 0) -> None:
        self.trace_path = trace_path
        self.rank = rank
        self._lock = threading.Lock()
        self._records: list[TransferRecord] = []
        self._fp = None
        if trace_path:
            parent = os.path.dirname(trace_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            self._fp = open(trace_path, "a", encoding="utf-8", buffering=1)

    def record(self, rec: TransferRecord) -> None:
        with self._lock:
            self._records.append(rec)
            if self._fp is not None:
                self._fp.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")

    def snapshot(self) -> list[TransferRecord]:
        with self._lock:
            return list(self._records)

    def summary(self) -> dict[str, Any]:
        with self._lock:
            loads = [r for r in self._records if r.op == "load"]
            stores = [r for r in self._records if r.op == "store"]

        def _agg(items: list[TransferRecord]) -> dict[str, Any]:
            if not items:
                return {"count": 0}
            tot_bytes = sum(r.disk_bytes for r in items)
            tot_ssd_s = sum(r.ssd_io_ms for r in items) / 1000.0
            return {
                "count": len(items),
                "total_blocks": sum(r.num_blocks for r in items),
                "total_payload_mb": round(sum(r.payload_bytes for r in items) / 1e6, 2),
                "total_disk_mb": round(tot_bytes / 1e6, 2),
                "avg_ssd_io_ms": round(sum(r.ssd_io_ms for r in items) / len(items), 3),
                "avg_wall_ms": round(sum(r.wall_ms for r in items) / len(items), 3),
                "avg_layer_wait_ms": round(
                    sum(r.layer_wait_ms for r in items) / len(items), 3
                ),
                "eff_ssd_gb_s": round((tot_bytes / 1e9) / tot_ssd_s, 3)
                if tot_ssd_s > 0
                else 0.0,
                "max_write_buf_mb": round(
                    max((r.write_buf_inflight_bytes for r in items), default=0) / 1e6, 2
                ),
            }

        return {"rank": self.rank, "loads": _agg(loads), "stores": _agg(stores)}

    def close(self) -> None:
        with self._lock:
            if self._fp is not None:
                self._fp.close()
                self._fp = None

    @staticmethod
    def now_ts() -> float:
        return time.time()
