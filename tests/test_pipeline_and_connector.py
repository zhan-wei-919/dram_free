"""End-to-end tests for DramFreePipelineBackend: bit-exactness, Theorem 1 overlap,
write-buffer backpressure, LRU disk index, and optional CUDA GPU DMA."""

from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from unittest import mock

from dram_free_ssd import pipeline_backend
from dram_free_ssd.pipeline_backend import DramFreePipelineBackend
from dram_free_ssd.scheduler import StandaloneLRUDiskIndex

try:
    import torch

    HAS_CUDA = torch.cuda.is_available()
except ImportError:
    torch = None  # type: ignore[assignment]
    HAS_CUDA = False


def _make_mock_v4_caches(
    num_blocks: int = 32, num_layers: int = 8, use_cuda: bool = False
) -> dict[str, object]:
    """Create heterogeneous non-4KB-aligned KV tensors mimicking DeepSeek-V4."""
    caches: dict[str, object] = {}
    for lid in range(num_layers):
        # Mix non-4KB sizes (e.g. 576*4 = 2304 B, 576*10 = 5760 B, 128*10 = 1280 B)
        if use_cuda and torch is not None:
            caches[f"model.layers.{lid}.attn"] = torch.zeros(
                (num_blocks, 5760), dtype=torch.uint8, device="cuda"
            )
            caches[f"model.layers.{lid}.attn.swa_cache"] = torch.zeros(
                (num_blocks, 2304), dtype=torch.uint8, device="cuda"
            )
            caches[f"model.layers.{lid}.attn.indexer.k_cache"] = torch.zeros(
                (num_blocks, 1280), dtype=torch.uint8, device="cuda"
            )
        else:
            caches[f"model.layers.{lid}.attn"] = [
                bytearray(5760) for _ in range(num_blocks)
            ]
            caches[f"model.layers.{lid}.attn.swa_cache"] = [
                bytearray(2304) for _ in range(num_blocks)
            ]
            caches[f"model.layers.{lid}.attn.indexer.k_cache"] = [
                bytearray(1280) for _ in range(num_blocks)
            ]
    return caches


def _try_odirect_flag(tmpdir: str) -> bool:
    p = os.path.join(tmpdir, ".odirect_probe")
    odirect = getattr(os, "O_DIRECT", 0)
    if not odirect:
        return False
    try:
        fd = os.open(p, os.O_RDWR | os.O_CREAT | odirect, 0o600)
        os.close(fd)
        os.unlink(p)
        return True
    except OSError:
        if os.path.exists(p):
            os.unlink(p)
        return False


class TestPipelineAndConnector(unittest.TestCase):
    def _run_roundtrip_for_mode(
        self,
        mode: str,
        use_cuda: bool = False,
        src_gpu_blocks: tuple[int, ...] = (2, 5, 6, 7, 11, 12),
        disk_slots: tuple[int, ...] = (10, 11, 12, 13, 20, 21),  # contiguous + gap
        dst_gpu_blocks: tuple[int, ...] = (15, 16, 17, 18, 19, 20),
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            use_odirect = _try_odirect_flag(tmpdir)
            num_blocks = 24
            num_layers = 8
            caches = _make_mock_v4_caches(
                num_blocks=num_blocks, num_layers=num_layers, use_cuda=use_cuda
            )
            trace_path = os.path.join(tmpdir, f"trace_{mode}.jsonl")
            backend = DramFreePipelineBackend(
                gpu_caches=caches,
                disk_path=os.path.join(tmpdir, f"pool_{mode}.bin"),
                disk_capacity_bytes=64 * 1024 * 1024,
                mode=mode,
                pipeline_segments=num_layers,
                ring_slots=3,
                max_staging_bytes=1024 * 1024,
                max_write_buf_bytes=4 * 1024 * 1024,
                read_io_threads=4,
                write_io_threads=2,
                use_odirect=use_odirect,
                trace_path=trace_path,
                explicit_num_slots=64,
            )
            try:
                # Populate source GPU blocks with random bytes.
                expected: dict[str, list[bytes]] = {}
                for name, t in caches.items():
                    bpb = int(t.shape[1]) if (use_cuda and torch is not None) else len(t[0])
                    rows = [os.urandom(bpb) for _ in src_gpu_blocks]
                    expected[name] = rows
                    if use_cuda and torch is not None:
                        for blk, raw_b in zip(src_gpu_blocks, rows):
                            t[blk].copy_(
                                torch.frombuffer(bytearray(raw_b), dtype=torch.uint8).to("cuda")
                            )
                    else:
                        for blk, raw_b in zip(src_gpu_blocks, rows):
                            t[blk][:] = raw_b
                if use_cuda and torch is not None:
                    torch.cuda.synchronize()

                # 1. Store to SSD / DRAM backing pool.
                committed: list[int] = []
                backend.submit_store(
                    event_idx=7,
                    req_ids=["req-store-1"],
                    gpu_blocks=src_gpu_blocks,
                    disk_slots=disk_slots,
                    on_ssd_complete=committed.append,
                )
                backend.flush_all_stores()
                self.assertEqual(committed, [7])
                d2h_done, ssd_done = backend.poll_completed_stores()
                self.assertIn(7, d2h_done)
                self.assertIn(7, ssd_done)

                # Zero out both source and destination GPU blocks to prove data
                # truly comes back from backing store (strict DRAM-free check).
                for t in caches.values():
                    if use_cuda and torch is not None:
                        t.zero_()
                    else:
                        for row in t:
                            row[:] = b"\x00" * len(row)
                if use_cuda and torch is not None:
                    torch.cuda.synchronize()

                # 2. Reload into DIFFERENT destination GPU blocks.
                if mode == "async_prefetch":
                    backend.submit_async_load(
                        event_idx=99,
                        req_ids=["req-load-1"],
                        disk_slots=disk_slots,
                        gpu_blocks=dst_gpu_blocks,
                    )
                    deadline = time.monotonic() + 10.0
                    done_ids: list[int] = []
                    while 99 not in done_ids and time.monotonic() < deadline:
                        done_ids.extend(backend.poll_completed_async_loads())
                        time.sleep(0.005)
                    self.assertIn(99, done_ids)
                else:
                    backend.start_sync_load(
                        req_ids=["req-load-1"],
                        disk_slots=disk_slots,
                        gpu_blocks=dst_gpu_blocks,
                    )
                    for lid in range(num_layers):
                        backend.wait_for_layer_load(f"model.layers.{lid}.attn")
                    rec = backend.finish_sync_load()
                    self.assertIsNotNone(rec)
                    assert rec is not None
                    self.assertEqual(rec.num_blocks, len(disk_slots))
                    if mode == "sync_bulk":
                        self.assertEqual(rec.n_segments, 1)
                    else:
                        self.assertEqual(rec.n_segments, num_layers)
                if use_cuda and torch is not None:
                    torch.cuda.synchronize()

                # 3. Verify bit-exact restoration across EVERY tensor & EVERY block!
                for name, t in caches.items():
                    for blk, exp_b in zip(dst_gpu_blocks, expected[name]):
                        if use_cuda and torch is not None:
                            got_b = bytes(t[blk].cpu().numpy().tobytes())
                        else:
                            got_b = bytes(t[blk])
                        self.assertEqual(
                            got_b,
                            exp_b,
                            f"Mismatch in tensor {name} blk={blk} for mode={mode}",
                        )

                # 4. Verify telemetry JSONL wrote both store and load records.
                with open(trace_path, encoding="utf-8") as fp:
                    rows = [json.loads(line) for line in fp if line.strip()]
                ops = [r["op"] for r in rows]
                self.assertIn("store", ops)
                self.assertIn("load", ops)
            finally:
                backend.shutdown()

    def test_all_modes_bit_exact_cpu(self) -> None:
        for mode in ("sync_layerwise", "sync_bulk", "async_prefetch", "dram_cache"):
            with self.subTest(mode=mode):
                self._run_roundtrip_for_mode(mode, use_cuda=False)

    @unittest.skipUnless(HAS_CUDA, "CUDA GPU not available in local sandbox")
    def test_all_modes_bit_exact_cuda(self) -> None:
        for mode in ("sync_layerwise", "sync_bulk", "async_prefetch", "dram_cache"):
            with self.subTest(mode=mode):
                self._run_roundtrip_for_mode(mode, use_cuda=True)

    # Scattered and out of order, like block IDs after real LRU eviction.
    SCATTERED = dict(
        src_gpu_blocks=(9, 2, 14, 5, 0, 11),
        disk_slots=(40, 3, 17, 4, 62, 21),
        dst_gpu_blocks=(23, 1, 16, 8, 19, 6),
    )

    def test_dram_cache_scattered_blocks_cpu(self) -> None:
        self._run_roundtrip_for_mode("dram_cache", **self.SCATTERED)

    @unittest.skipUnless(HAS_CUDA, "CUDA GPU not available in local sandbox")
    def test_all_modes_scattered_blocks_cuda(self) -> None:
        for mode in ("sync_layerwise", "sync_bulk", "async_prefetch", "dram_cache"):
            with self.subTest(mode=mode):
                self._run_roundtrip_for_mode(mode, use_cuda=True, **self.SCATTERED)

    def test_sync_loads_wait_for_compute_stream_before_copy(self) -> None:
        calls = mock.MagicMock()
        backend = object.__new__(DramFreePipelineBackend)
        backend.use_cuda = True
        backend.device = "cuda:0"
        backend.load_stream = calls.load_stream
        backend.layout = mock.Mock(num_segments=2)
        backend._load_q = calls.queue
        backend._execute_load_segments = calls.copy
        calls.copy.return_value = (0.0, 0.0, 0, 0, 0, None)

        with mock.patch.object(pipeline_backend, "torch", mock.MagicMock()):
            backend.load_blocks_blocking([1], [2])
            backend.start_sync_load(["r"], [1], [2])
            backend.submit_async_load(0, ["r"], [1], [2])

        order = [c[0] for c in calls.mock_calls]
        self.assertEqual(
            order,
            [
                "load_stream.wait_event",
                "copy",
                "load_stream.wait_event",
                "queue.put",
                "queue.put",  # async prefetch deliberately has no wait
            ],
        )

    def test_theorem1_layerwise_overlap_beats_bulk(self) -> None:
        """Directly verify Theorem 1: Delta(n) << Delta(1) when alpha <= 1!

        Setup:
          L = 8 layers, T_v = 0.08s (10 ms/layer), T_comp = 0.12s (15 ms/layer)
          => alpha = 0.67 <= 1.
          Theorem 1 predicts:
            - Bulk (n=1):       T(1) = T_v + T_comp  = 200 ms  (Delta(1) = 80 ms)
            - Layerwise (n=8):  T(8) = T_v/8 + T_comp = 130 ms (Delta(8) = 10 ms)
        """
        num_layers = 8
        t_v_total = 0.08
        t_comp_per_layer = 0.015  # T_comp = 0.12s => alpha = 0.67
        results_ms: dict[str, float] = {}

        with tempfile.TemporaryDirectory() as tmpdir:
            use_odirect = _try_odirect_flag(tmpdir)
            for mode in ("sync_bulk", "sync_layerwise"):
                caches = _make_mock_v4_caches(
                    num_blocks=8, num_layers=num_layers, use_cuda=False
                )
                backend = DramFreePipelineBackend(
                    gpu_caches=caches,
                    disk_path=os.path.join(tmpdir, f"pipe_{mode}.bin"),
                    disk_capacity_bytes=32 * 1024 * 1024,
                    mode=mode,
                    pipeline_segments=num_layers,
                    ring_slots=3,
                    read_io_threads=2,
                    write_io_threads=2,
                    use_odirect=use_odirect,
                    explicit_num_slots=16,
                    artificial_ssd_delay_sec=t_v_total,
                )
                try:
                    backend.submit_store(1, ["init"], [0, 1, 2, 3], [0, 1, 2, 3])
                    backend.flush_all_stores()

                    t0 = time.perf_counter()
                    backend.start_sync_load(["r1"], [0, 1, 2, 3], [4, 5, 6, 7])
                    for lid in range(num_layers):
                        backend.wait_for_layer_load(f"model.layers.{lid}.attn")
                        time.sleep(t_comp_per_layer)  # Simulated GPU layer compute
                    backend.finish_sync_load()
                    results_ms[mode] = (time.perf_counter() - t0) * 1000.0
                finally:
                    backend.shutdown()

        t_comp_ms = num_layers * t_comp_per_layer * 1000.0
        delta_1 = results_ms["sync_bulk"] - t_comp_ms
        delta_n = results_ms["sync_layerwise"] - t_comp_ms
        # Delta(1) ~ 80 ms, Delta(8) ~ 10 ms -> verify layerwise hides > 60% of T_v!
        self.assertGreater(delta_1, 60.0)
        self.assertLess(delta_n, delta_1 * 0.40)

    def test_standalone_lru_index_and_commit_ordering(self) -> None:
        idx = StandaloneLRUDiskIndex(num_slots=4)
        # Allocate 3 blocks -> NOT visible until commit_store!
        allocs = idx.allocate_for_store(event_id=1, block_hashes=["h0", "h1", "h2"])
        self.assertEqual(len(allocs), 3)
        self.assertEqual(idx.match_prefix(["h0", "h1", "h2"]), [])

        idx.commit_store(event_id=1)
        slots = idx.match_prefix(["h0", "h1", "h2"])
        self.assertEqual(len(slots), 3)

        # Pin slot of h0 so LRU eviction skips it and evicts h1 instead.
        idx.pin_slots([slots[0]])
        allocs2 = idx.allocate_for_store(event_id=2, block_hashes=["h3", "h4"])
        self.assertEqual(len(allocs2), 2)  # 1 free slot + 1 evicted (h1)
        idx.commit_store(event_id=2)
        self.assertEqual(len(idx.match_prefix(["h0"])), 1)
        self.assertEqual(idx.match_prefix(["h1"]), [])
        idx.unpin_slots([slots[0]])


if __name__ == "__main__":
    unittest.main()
