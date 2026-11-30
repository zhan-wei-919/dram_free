"""ctypes wrapper around libodirect_io.so + contiguous extent coalescer."""

from __future__ import annotations

import ctypes
import os
import subprocess
from pathlib import Path
from typing import Sequence

ALIGNMENT = 4096

_LIB: ctypes.CDLL | None = None


def align_up(n: int, alignment: int = ALIGNMENT) -> int:
    return (n + alignment - 1) & ~(alignment - 1)


def _load_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB

    pkg_dir = Path(__file__).resolve().parent
    src_path = pkg_dir / "_odirect_io.c"
    so_path = pkg_dir / "libodirect_io.so"

    # Compile on demand if missing or stale.
    need_build = not so_path.exists() or (
        src_path.exists() and src_path.stat().st_mtime > so_path.stat().st_mtime
    )
    if need_build:
        cmd = [
            "gcc",
            "-O3",
            "-Wall",
            "-Wextra",
            "-shared",
            "-fPIC",
            "-pthread",
            str(src_path),
            "-o",
            str(so_path),
        ]
        subprocess.run(cmd, check=True)

    lib = ctypes.CDLL(str(so_path))
    lib.io_pool_create.argtypes = [
        ctypes.c_char_p,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.io_pool_create.restype = ctypes.c_void_p

    lib.io_pool_pread_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.io_pool_pread_batch.restype = ctypes.c_int

    lib.io_pool_pwrite_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.io_pool_pwrite_batch.restype = ctypes.c_int

    lib.io_pool_destroy.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.io_pool_destroy.restype = None

    _LIB = lib
    return lib


def coalesce_slot_extents(
    disk_slots: Sequence[int],
    base_disk_offset: int,
    slot_stride_bytes: int,
    buf_base_ptr: int,
    max_extent_bytes: int = 16 * 1024 * 1024,
) -> tuple[list[int], list[int], list[int]]:
    """Coalesce contiguous disk slots into large multi-MB aligned extents.

    Since the staging buffer rows [0..M-1] are laid out sequentially at
    ``buf_base_ptr + i * slot_stride_bytes``, any contiguous run of disk slots
    ``disk_slots[i..i+k-1]`` where ``disk_slots[j] == disk_slots[j-1] + 1``
    maps to a single contiguous (disk_offset, buf_ptr, size) I/O extent.
    """
    n = len(disk_slots)
    if n == 0:
        return [], [], []

    offsets: list[int] = []
    bufs: list[int] = []
    sizes: list[int] = []

    run_start_i = 0
    run_start_slot = disk_slots[0]
    run_len = 1

    for i in range(1, n):
        slot = disk_slots[i]
        next_bytes = (run_len + 1) * slot_stride_bytes
        if slot == run_start_slot + run_len and next_bytes <= max_extent_bytes:
            run_len += 1
        else:
            offsets.append(base_disk_offset + run_start_slot * slot_stride_bytes)
            bufs.append(buf_base_ptr + run_start_i * slot_stride_bytes)
            sizes.append(run_len * slot_stride_bytes)
            run_start_i = i
            run_start_slot = slot
            run_len = 1

    offsets.append(base_disk_offset + run_start_slot * slot_stride_bytes)
    bufs.append(buf_base_ptr + run_start_i * slot_stride_bytes)
    sizes.append(run_len * slot_stride_bytes)
    return offsets, bufs, sizes


class ODirectIOPool:
    """Persistent multi-threaded O_DIRECT file pool backed by libodirect_io.so."""

    def __init__(
        self,
        path: str,
        total_bytes: int,
        num_threads: int = 8,
        pin_start_cpu: int = -1,
        pin_num_cpus: int = 0,
        use_odirect: bool = True,
        unlink_on_close: bool = True,
    ) -> None:
        self._lib = _load_lib()
        self.path = path
        self.total_bytes = total_bytes
        self.num_threads = num_threads
        self.use_odirect = use_odirect
        self.unlink_on_close = unlink_on_close

        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)

        handle = self._lib.io_pool_create(
            path.encode("utf-8"),
            ctypes.c_uint64(total_bytes),
            ctypes.c_int(num_threads),
            ctypes.c_int(pin_start_cpu),
            ctypes.c_int(pin_num_cpus),
            ctypes.c_int(1 if use_odirect else 0),
        )
        if not handle:
            raise OSError(
                f"Failed to open ODirectIOPool at {path!r} "
                f"(total_bytes={total_bytes}, use_odirect={use_odirect})"
            )
        self._handle = handle

    def pread_batch(
        self,
        offsets: Sequence[int],
        buf_ptrs: Sequence[int],
        sizes: Sequence[int],
    ) -> float:
        """Execute a batch of aligned pread calls; returns wall elapsed seconds."""
        count = len(offsets)
        if count == 0:
            return 0.0
        c_offs = (ctypes.c_uint64 * count)(*offsets)
        c_bufs = (ctypes.c_void_p * count)(*buf_ptrs)
        c_sizes = (ctypes.c_uint64 * count)(*sizes)
        elapsed = ctypes.c_double(0.0)
        rc = self._lib.io_pool_pread_batch(
            self._handle, c_offs, c_bufs, c_sizes, count, ctypes.byref(elapsed)
        )
        if rc != 0:
            raise OSError(rc, f"io_pool_pread_batch failed: {os.strerror(rc)}")
        return float(elapsed.value)

    def pwrite_batch(
        self,
        offsets: Sequence[int],
        buf_ptrs: Sequence[int],
        sizes: Sequence[int],
        fdatasync: bool = False,
    ) -> float:
        """Execute a batch of aligned pwrite calls; returns wall elapsed seconds."""
        count = len(offsets)
        if count == 0:
            return 0.0
        c_offs = (ctypes.c_uint64 * count)(*offsets)
        c_bufs = (ctypes.c_void_p * count)(*buf_ptrs)
        c_sizes = (ctypes.c_uint64 * count)(*sizes)
        elapsed = ctypes.c_double(0.0)
        rc = self._lib.io_pool_pwrite_batch(
            self._handle,
            c_offs,
            c_bufs,
            c_sizes,
            count,
            1 if fdatasync else 0,
            ctypes.byref(elapsed),
        )
        if rc != 0:
            raise OSError(rc, f"io_pool_pwrite_batch failed: {os.strerror(rc)}")
        return float(elapsed.value)

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.io_pool_destroy(self._handle, 1 if self.unlink_on_close else 0)
            self._handle = None

    def __del__(self) -> None:
        self.close()
