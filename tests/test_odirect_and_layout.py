"""Unit tests for C O_DIRECT threadpool, extent coalescing, and DeepSeek-V4 layout."""

from __future__ import annotations

import os
import tempfile
import unittest

from dram_free_ssd.layout import build_disk_pool_layout, extract_layer_index
from dram_free_ssd.odirect_io import (
    ALIGNMENT,
    ODirectIOPool,
    align_up,
    coalesce_slot_extents,
)
from dram_free_ssd.patches.patch_deepseek_v4_attention import (
    MARKER,
    patch_attention_source,
)
from dram_free_ssd.pipeline_backend import AlignedHostBuffer


def _try_odirect_pool(path: str, total_bytes: int, num_threads: int = 4) -> ODirectIOPool:
    """Prefer O_DIRECT; fall back to buffered I/O only if test FS (e.g. tmpfs) rejects it."""
    try:
        return ODirectIOPool(
            path=path,
            total_bytes=total_bytes,
            num_threads=num_threads,
            use_odirect=True,
            unlink_on_close=True,
        )
    except OSError:
        return ODirectIOPool(
            path=path,
            total_bytes=total_bytes,
            num_threads=num_threads,
            use_odirect=False,
            unlink_on_close=True,
        )


class TestODirectAndLayout(unittest.TestCase):
    def test_extract_layer_index(self) -> None:
        self.assertEqual(extract_layer_index("model.layers.0.attn"), 0)
        self.assertEqual(extract_layer_index("model.layers.2.attn.swa_cache"), 2)
        self.assertEqual(extract_layer_index("model.layers.41.attn.indexer.k_cache"), 41)
        self.assertEqual(extract_layer_index("model.layers.15.self_attn.attn.1"), 15)
        self.assertIsNone(extract_layer_index("embed_tokens"))

    def test_coalesce_slot_extents(self) -> None:
        stride = 4096 * 4  # 16 KiB
        base = 1024 * 1024
        buf = 0x100000
        # Two contiguous runs: [5,6,7] and [20,21] plus singleton [2]
        slots = [5, 6, 7, 20, 21, 2]
        offs, ptrs, sizes = coalesce_slot_extents(
            slots, base, stride, buf, max_extent_bytes=16 * 1024 * 1024
        )
        self.assertEqual(len(offs), 3)
        self.assertEqual(offs, [base + 5 * stride, base + 20 * stride, base + 2 * stride])
        self.assertEqual(ptrs, [buf + 0 * stride, buf + 3 * stride, buf + 5 * stride])
        self.assertEqual(sizes, [3 * stride, 2 * stride, 1 * stride])

        # Verify max_extent_bytes cap splits a long contiguous run cleanly.
        long_slots = list(range(10))
        offs2, ptrs2, sizes2 = coalesce_slot_extents(
            long_slots, 0, stride, buf, max_extent_bytes=4 * stride
        )
        self.assertEqual(sizes2, [4 * stride, 4 * stride, 2 * stride])
        self.assertEqual(offs2, [0, 4 * stride, 8 * stride])
        self.assertEqual(ptrs2, [buf, buf + 4 * stride, buf + 8 * stride])

    def test_deepseek_v4_43_layer_layout_and_alignment(self) -> None:
        """Mirror actual DeepSeek-V4-Flash-NVFP4 43-layer heterogeneous KV layout."""
        # Non-4KB-aligned bpb (e.g. FlashMLA alignment=576 bytes * 64 slots = 36864,
        # or arbitrary 576 * 3 = 1728 bytes) to verify strict 4KB O_DIRECT padding.
        tensor_bpb: dict[str, int] = {}
        compress_ratios = [0, 0] + [4 if i % 2 == 0 else 128 for i in range(41)]
        for lid, cr in enumerate(compress_ratios):
            tensor_bpb[f"model.layers.{lid}.attn.swa_cache"] = 576 * 16  # 9216 B
            if cr == 4:
                tensor_bpb[f"model.layers.{lid}.attn"] = 576 * 64  # 36864 B
                tensor_bpb[f"model.layers.{lid}.attn.indexer.k_cache"] = 128 * 64
            elif cr == 128:
                tensor_bpb[f"model.layers.{lid}.attn"] = 576 * 2  # 1152 B
                tensor_bpb[f"model.layers.{lid}.attn.indexer.k_cache"] = 128 * 2

        # Per-layer pipelining (n = 43)
        lay_43 = build_disk_pool_layout(
            tensor_bpb, disk_capacity_bytes=1024 * 1024 * 1024, pipeline_segments=43
        )
        self.assertEqual(lay_43.num_segments, 43)
        for seg in lay_43.segments:
            self.assertEqual(seg.disk_slot_stride % ALIGNMENT, 0)
            self.assertEqual(seg.disk_base_offset % ALIGNMENT, 0)
            self.assertGreaterEqual(seg.disk_slot_stride, seg.raw_bpb)
        # All 3 sub-tensors of layer 2 resolve to segment 2!
        self.assertEqual(lay_43.resolve_segment("model.layers.2.attn"), 2)
        self.assertEqual(lay_43.resolve_segment("model.layers.2.attn.swa_cache"), 2)
        self.assertEqual(lay_43.resolve_segment("model.layers.2.attn.indexer.k_cache"), 2)
        # SWA-only layer 0 prefix resolves to segment 0!
        self.assertEqual(lay_43.resolve_segment("model.layers.0.attn"), 0)

        # Bulk single-segment mode (n = 1)
        lay_1 = build_disk_pool_layout(
            tensor_bpb, disk_capacity_bytes=1024 * 1024 * 1024, pipeline_segments=1
        )
        self.assertEqual(lay_1.num_segments, 1)
        self.assertEqual(lay_1.resolve_segment("model.layers.42.attn"), 0)

        # Grouped mode (n = 8)
        lay_8 = build_disk_pool_layout(
            tensor_bpb, disk_capacity_bytes=1024 * 1024 * 1024, pipeline_segments=8
        )
        self.assertEqual(lay_8.num_segments, 8)

    def test_c_odirect_pool_roundtrip_and_substriping(self) -> None:
        """Compile libodirect_io.so, write & read 10 MiB (triggers 4 MiB sub-striping)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            pool_path = os.path.join(tmpdir, "test_pool.bin")
            nbytes = 10 * 1024 * 1024  # 10 MiB (> 4 MiB sub-stripe threshold!)
            pool = _try_odirect_pool(pool_path, total_bytes=nbytes, num_threads=4)
            try:
                wbuf = AlignedHostBuffer(nbytes, pin_cuda=False)
                rbuf = AlignedHostBuffer(nbytes, pin_cuda=False)
                assert wbuf.mv is not None and rbuf.mv is not None
                payload = os.urandom(nbytes)
                wbuf.mv[:] = payload
                rbuf.mv[:] = b"\x00" * nbytes

                dt_w = pool.pwrite_batch([0], [wbuf.ptr], [nbytes], fdatasync=True)
                dt_r = pool.pread_batch([0], [rbuf.ptr], [nbytes])
                self.assertGreaterEqual(dt_w, 0.0)
                self.assertGreaterEqual(dt_r, 0.0)
                self.assertEqual(bytes(rbuf.mv), payload)

                # Also test scattered multi-extent batch
                stride = align_up(12 * 1024, ALIGNMENT)
                offs = [0, 3 * stride, 7 * stride]
                ptrs_w = [wbuf.ptr + i * stride for i in range(3)]
                ptrs_r = [rbuf.ptr + i * stride for i in range(3)]
                sizes = [stride, stride, stride]
                rbuf.mv[: 3 * stride] = b"\x00" * (3 * stride)
                pool.pwrite_batch(offs, ptrs_w, sizes, fdatasync=False)
                pool.pread_batch(offs, ptrs_r, sizes)
                self.assertEqual(bytes(rbuf.mv[: 3 * stride]), bytes(wbuf.mv[: 3 * stride]))
                wbuf.close()
                rbuf.close()
            finally:
                pool.close()
            self.assertFalse(os.path.exists(pool_path))

    def test_attention_patcher_idempotent(self) -> None:
        sample = (
            "    @eager_break_during_capture\n"
            "    def _sparse_indexer_and_attn(\n"
            "        self,\n"
            "        out: torch.Tensor,\n"
            "    ) -> None:\n"
            "        if self.indexer is not None and index_q is not None:\n"
            "            pass\n"
        )
        p1 = patch_attention_source(sample)
        self.assertIn(MARKER, p1)
        self.assertIn("wait_for_layer_load(self.prefix)", p1)
        p2 = patch_attention_source(p1)
        self.assertEqual(p1, p2)


if __name__ == "__main__":
    unittest.main()
