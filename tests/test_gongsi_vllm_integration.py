"""Real-hardware vLLM integration & 43-layer DeepSeek-V4 Theorem 1 benchmark on gongsi.

Run inside `deepseek-v4-flash-auto:v1.0.0` with GPU 5 (NUMA 1 local to NVMe):
  docker run --rm --network none --gpus "device=5" \
    -v /data1/dram_free_exp:/exp \
    -e PYTHONPATH=/exp/src -e MICROBENCH_OUT=/exp/results/<run_id>/microbench.json \
    --entrypoint python3 deepseek-v4-flash-auto:v1.0.0 \
    /exp/tests/test_gongsi_vllm_integration.py
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
import py_compile
import tempfile
import time
import unittest

try:
    import torch
except ImportError:
    if __name__ != "__main__":
        raise unittest.SkipTest("torch/CUDA required for gongsi integration tests")
    raise

from dram_free_ssd.patches.patch_deepseek_v4_attention import (
    MARKER,
    patch_attention_source,
)
from dram_free_ssd.pipeline_backend import (
    DramFreePipelineBackend,
    _resolve_cudart_memcpy,
)


def test_real_v4_attention_patch() -> None:
    print("=== [1/3] Testing DeepseekV4Attention patch against container vLLM ===")
    attn_path = Path(
        "/usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4/attention.py"
    )
    assert attn_path.exists(), f"Missing {attn_path}"
    orig = attn_path.read_text(encoding="utf-8")
    patched = patch_attention_source(orig)
    assert MARKER in patched
    assert patch_attention_source(patched) == patched  # idempotent

    # Write patched copy to /exp/patches and verify syntax compiles cleanly.
    out_path = Path("/exp/patches/deepseek_v4_attention.py")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(patched, encoding="utf-8")
    py_compile.compile(str(out_path), doraise=True)
    print(f"  PASS: patched & compiled cleanly -> {out_path} ({len(patched)} B)")


def test_vllm_kv_connector_factory_registration() -> None:
    print("\n=== [2/3] Testing vLLM KVConnectorFactory dynamic loading & HMA check ===")
    from vllm.config.kv_transfer import KVTransferConfig
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

    cfg = KVTransferConfig(
        kv_connector="DramFreeSSDConnector",
        kv_connector_module_path="dram_free_ssd.connector",
        kv_role="kv_both",
        kv_connector_extra_config={"mode": "sync_layerwise"},
    )
    cls = KVConnectorFactory.get_connector_class(cfg)
    assert cls.__name__ == "DramFreeSSDConnector", f"Got {cls}"
    assert KVConnectorFactory.supports_hma_config(cfg), "Must support HMA for DeepSeek-V4!"
    print(f"  PASS: dynamically loaded {cls} (supports_hma=True, zero factory.py edits)")


def _make_realistic_dsv4_gpu_caches(num_blocks: int = 520) -> dict[str, torch.Tensor]:
    """Build 43-layer DeepSeek-V4-Flash KV caches (block_size=256) on CUDA GPU.

    Matches real config.json:
      - Layers 0, 1: compress_ratio=0 (SWA only)
      - 21 even layers (2..42): compress_ratio=4 (64 compressed MLA slots + 64 indexer slots)
      - 20 odd layers  (3..41): compress_ratio=128 (2 compressed MLA slots + 2 indexer slots)
      - Each MLA compressed slot = 576 B (fp8_ds_mla packed), Indexer slot = 132 B (fp8+scale)
      - Plus SWA slots for sliding window layers
    """
    compress_ratios = [0, 0] + [4 if i % 2 == 0 else 128 for i in range(41)]
    caches: dict[str, torch.Tensor] = {}
    for lid, cr in enumerate(compress_ratios):
        # SWA cache: e.g. 256 tokens * 576 B (for SWA window blocks; use compact 32*576 for bench)
        caches[f"model.layers.{lid}.attn.swa_cache"] = torch.empty(
            (num_blocks, 16 * 576), dtype=torch.uint8, device="cuda"
        )
        if cr == 4:
            caches[f"model.layers.{lid}.attn"] = torch.empty(
                (num_blocks, 64 * 576), dtype=torch.uint8, device="cuda"
            )
            caches[f"model.layers.{lid}.attn.indexer.k_cache"] = torch.empty(
                (num_blocks, 64 * 132), dtype=torch.uint8, device="cuda"
            )
        elif cr == 128:
            caches[f"model.layers.{lid}.attn"] = torch.empty(
                (num_blocks, 2 * 576), dtype=torch.uint8, device="cuda"
            )
            caches[f"model.layers.{lid}.attn.indexer.k_cache"] = torch.empty(
                (num_blocks, 2 * 132), dtype=torch.uint8, device="cuda"
            )
    return caches


def test_real_nvme_5090_theorem1_benchmark() -> None:
    print("\n=== [3/3] Real RTX 5090 + O_DIRECT NVMe 43-Layer Theorem 1 Benchmark ===")
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    fn1, fn2 = _resolve_cudart_memcpy()
    print(f"  cudart DMA resolved: 1D={fn1 is not None}, 2D={fn2 is not None}")
    assert fn1 is not None and fn2 is not None, "Failed to resolve libcudart 1D/2D async memcpy!"

    # 256 blocks * 256 tok/block = 65,536 tokens (64K prefix) -> ~352 MB raw payload
    # across 43 layers; allocate 520 blocks (~720 MB VRAM total, ultra-safe).
    num_prefix_blocks = 256
    caches = _make_realistic_dsv4_gpu_caches(num_blocks=num_prefix_blocks * 2 + 8)
    src_blocks = list(range(0, num_prefix_blocks))
    dst_blocks = list(range(num_prefix_blocks, 2 * num_prefix_blocks))
    disk_slots = list(range(0, num_prefix_blocks))

    # Every block gets different random bytes, so a block restored to the wrong
    # position fails the check (a per-tensor constant could not detect that).
    gen = torch.Generator(device="cuda").manual_seed(20261130)
    for t in caches.values():
        t[:num_prefix_blocks].random_(0, 256, generator=gen)
    torch.cuda.synchronize()

    # Build a realistic GPU compute op per layer (BF16 GEMM on RTX 5090)
    a_mat = torch.randn((4096, 4096), dtype=torch.bfloat16, device="cuda")
    b_mat = torch.randn((4096, 4096), dtype=torch.bfloat16, device="cuda")
    for _ in range(10):
        _ = a_mat @ b_mat
    torch.cuda.synchronize()

    def run_layer_compute(iters_per_layer: int) -> None:
        for _ in range(iters_per_layer):
            _ = a_mat @ b_mat

    kv_dir = Path("/exp/kv_pool/test_bench")
    kv_dir.mkdir(parents=True, exist_ok=True)

    def timed_compute_ms(iters: int) -> float:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(43):
            run_layer_compute(iters)
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0

    out_path = Path(os.environ["MICROBENCH_OUT"])
    assert not out_path.exists(), f"refusing to overwrite {out_path}"
    # Each replicate writes a NEW pool file, because where a file lands on the SSD may
    # change read speed. Trials on one file are repeats, not independent samples.
    num_trials = int(os.environ.get("MICROBENCH_TRIALS", "4"))
    num_replicates = int(os.environ.get("MICROBENCH_REPLICATES", "5"))
    nvme_dev = os.environ.get("NVME_DEV", "nvme0n1")

    def nvme_bytes_written() -> int | None:
        """Total bytes written to the shared SSD by anyone (None if not visible)."""
        for line in Path("/proc/diskstats").read_text().splitlines():
            fields = line.split()
            if fields[2] == nvme_dev:
                return int(fields[9]) * 512
        return None

    result: dict = {
        "schema": 2,
        "gpu": torch.cuda.get_device_name(0),
        "trials_per_file": num_trials,
        "replicates": num_replicates,
        "runs": [],
    }

    # Both Theorem 1 regimes: ~160 ms of compute (alpha < 1) and ~27 ms (alpha > 1).
    # The fine-grained n sweep measures how read bandwidth v depends on n.
    regimes = [("A_compute_bound", 6), ("B_io_bound", 1)]
    configs = [("dram_cache", 43), ("sync_bulk", 1)]
    configs += [("sync_layerwise", n) for n in (2, 4, 8, 12, 16, 24, 32, 43)]

    rng = random.Random(20261130)
    position = 0
    for replicate in range(num_replicates):
        # Shuffle every replicate so slow drift over time is not mistaken for an n effect.
        jobs = [(reg, cfg) for reg in regimes for cfg in configs]
        rng.shuffle(jobs)
        print(f"\n  --- replicate {replicate} ---")
        for (regime_name, iters_per_layer), (mode, segs) in jobs:
            position += 1
            pool_file = kv_dir / f"bench_{os.getpid()}_{position}.bin"
            backend = DramFreePipelineBackend(
                gpu_caches=caches,
                disk_path=str(pool_file),
                disk_capacity_bytes=4 * 1024 * 1024 * 1024,
                mode=mode,
                pipeline_segments=segs,
                ring_slots=3,
                max_staging_bytes=512 * 1024 * 1024,
                max_write_buf_bytes=1024 * 1024 * 1024,
                read_io_threads=12,
                write_io_threads=4,
                pin_numa_start_cpu=32,
                pin_numa_num_cpus=32,
                use_odirect=True,
                explicit_num_slots=num_prefix_blocks + 16,
                unlink_on_close=True,
            )
            try:
                backend.submit_store(1, ["store-64k"], src_blocks, disk_slots)
                backend.flush_all_stores()
                time.sleep(2.0)  # let the SSD settle after writing the pool file
                disk_gb = num_prefix_blocks * backend.layout.total_disk_stride_bpb / 1e9

                trials: list[dict] = []
                for trial in range(-1, num_trials):  # trial -1 is an untimed warm-up
                    for t in caches.values():
                        t[num_prefix_blocks : 2 * num_prefix_blocks].zero_()
                    t0_ms = timed_compute_ms(iters_per_layer)  # paired T_0

                    written0 = nvme_bytes_written()
                    t_w0 = time.perf_counter()
                    backend.start_sync_load([f"req-{trial}"], disk_slots, dst_blocks)
                    for lid in range(43):
                        backend.wait_for_layer_load(f"model.layers.{lid}.attn")
                        run_layer_compute(iters_per_layer)
                    rec = backend.finish_sync_load()
                    torch.cuda.synchronize()
                    wall_ms = (time.perf_counter() - t_w0) * 1000.0
                    # This benchmark only reads here, so any writes come from elsewhere.
                    written1 = nvme_bytes_written()
                    background = (
                        None
                        if written0 is None or written1 is None
                        else written1 - written0
                    )

                    # Byte-for-byte check on every trial, outside the timed region.
                    for name, t in caches.items():
                        assert torch.equal(
                            t[:num_prefix_blocks],
                            t[num_prefix_blocks : 2 * num_prefix_blocks],
                        ), f"Bit mismatch in {name} mode={mode} n={segs} trial={trial}"
                    assert rec is not None
                    if trial < 0:
                        continue
                    trials.append(
                        {
                            "t0_ms": t0_ms,
                            "wall_ms": wall_ms,
                            "delta_ms": wall_ms - t0_ms,
                            "ssd_io_ms": rec.ssd_io_ms,
                            "h2d_launch_ms": rec.h2d_launch_ms,
                            "layer_wait_ms": rec.layer_wait_ms,
                            "num_extents": rec.num_extents,
                            "background_write_bytes": background,
                        }
                    )

                result["runs"].append(
                    {
                        "replicate": replicate,
                        "position": position,
                        "regime": regime_name,
                        "mode": mode,
                        "n": backend.layout.num_segments,
                        "disk_bytes": int(disk_gb * 1e9),
                        "trials": trials,
                    }
                )
                out_path.write_text(json.dumps(result, indent=1), encoding="utf-8")

                def avg(key: str) -> float:
                    return sum(t[key] for t in trials) / len(trials)

                tv = avg("ssd_io_ms")
                bw = disk_gb / (tv / 1e3) if tv > 0 else 0.0
                print(
                    f"  {regime_name:15s} mode={mode:14s} n={segs:2d} | T_0={avg('t0_ms'):6.1f}ms "
                    f"T_v={tv:6.1f}ms ({bw:4.2f}GB/s) Wall={avg('wall_ms'):6.1f}ms "
                    f"Delta={avg('delta_ms'):6.1f}ms Wait={avg('layer_wait_ms'):6.1f}ms "
                    f"[{num_trials + 1}/{num_trials + 1} trials bit-exact]"
                )
            finally:
                backend.shutdown()

    result["complete"] = True
    out_path.write_text(json.dumps(result, indent=1), encoding="utf-8")

    # Clean up empty bench dir
    try:
        kv_dir.rmdir()
    except OSError:
        pass


if __name__ == "__main__":
    test_real_v4_attention_patch()
    test_vllm_kv_connector_factory_registration()
    test_real_nvme_5090_theorem1_benchmark()
    print("\nALL GONGSI HARDWARE & VLLM INTEGRATION TESTS PASSED!")
