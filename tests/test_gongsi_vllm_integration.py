"""Real-hardware vLLM integration & 43-layer DeepSeek-V4 Theorem 1 benchmark on gongsi.

Run inside `deepseek-v4-flash-auto:v1.0.0` with GPU 5 (NUMA 1 local to NVMe):
  docker run --rm --network none --gpus "device=5" \
    -v /data1/dram_free_exp:/exp \
    -e PYTHONPATH=/exp/src \
    --entrypoint python3 deepseek-v4-flash-auto:v1.0.0 \
    /exp/tests/test_gongsi_vllm_integration.py
"""

from __future__ import annotations

import os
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

    # Fill source blocks with deterministic pattern on GPU for bit-exactness check
    for idx, t in enumerate(caches.values()):
        t[:num_prefix_blocks].fill_((idx * 17 + 31) % 251)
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

    # Sweep both Theorem 1 regimes:
    #   Regime A (alpha < 1): compute-bound (T_0 ~ 160 ms, T_v ~ 60-75 ms -> Delta(n) -> 0)
    #   Regime B (alpha > 1): I/O-bound     (T_0 ~ 27 ms,  T_v ~ 60-75 ms -> Delta(n) -> T_v - T_0)
    regimes = [
        (
            "Regime A (alpha < 1: Compute-Bound Prefill)",
            6,
            [
                ("dram_cache", 43),
                ("sync_bulk", 1),
                ("sync_layerwise", 4),
                ("sync_layerwise", 8),
                ("sync_layerwise", 16),
                ("sync_layerwise", 43),
            ],
        ),
        (
            "Regime B (alpha > 1: SSD-Bound Short-New-Token Prefill)",
            1,
            [
                ("dram_cache", 43),
                ("sync_bulk", 1),
                ("sync_layerwise", 8),
                ("sync_layerwise", 16),
            ],
        ),
    ]

    for regime_name, iters_per_layer, configs in regimes:
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(43):
            run_layer_compute(iters_per_layer)
        e1.record()
        torch.cuda.synchronize()
        t0_ms = e0.elapsed_time(e1)
        print(f"\n  --- {regime_name} | Baseline GPU T_0 (HBM KV): {t0_ms:.2f} ms ---")

        for mode, segs in configs:
            pool_file = str(kv_dir / f"bench_{mode}_n{segs}_i{iters_per_layer}.bin")
            backend = DramFreePipelineBackend(
                gpu_caches=caches,
                disk_path=pool_file,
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
                t_st0 = time.perf_counter()
                backend.submit_store(1, ["store-64k"], src_blocks, disk_slots)
                backend.flush_all_stores()
                st_wall_ms = (time.perf_counter() - t_st0) * 1000.0
                st_recs = [r for r in backend.telemetry.snapshot() if r.op == "store"]
                st_bw = (
                    (st_recs[-1].disk_bytes / 1e9) / (st_recs[-1].ssd_io_ms / 1e3)
                    if st_recs and st_recs[-1].ssd_io_ms > 0
                    else 0.0
                )

                wall_trials: list[float] = []
                tv_trials: list[float] = []
                h2d_trials: list[float] = []
                wait_trials: list[float] = []
                extents_last = 0
                for trial in range(4):
                    for t in caches.values():
                        t[num_prefix_blocks : 2 * num_prefix_blocks].zero_()
                    torch.cuda.synchronize()

                    t_w0 = time.perf_counter()
                    backend.start_sync_load([f"req-{trial}"], disk_slots, dst_blocks)
                    for lid in range(43):
                        backend.wait_for_layer_load(f"model.layers.{lid}.attn")
                        run_layer_compute(iters_per_layer)
                    rec = backend.finish_sync_load()
                    torch.cuda.synchronize()
                    t_wall_ms = (time.perf_counter() - t_w0) * 1000.0

                    if trial == 0:
                        for idx, (name, t) in enumerate(caches.items()):
                            exp_val = (idx * 17 + 31) % 251
                            got = t[num_prefix_blocks : 2 * num_prefix_blocks]
                            assert bool((got == exp_val).all().item()), (
                                f"Bit mismatch in {name} mode={mode} n={segs}!"
                            )
                    else:
                        assert rec is not None
                        wall_trials.append(t_wall_ms)
                        tv_trials.append(rec.ssd_io_ms)
                        h2d_trials.append(rec.h2d_launch_ms)
                        wait_trials.append(rec.layer_wait_ms)
                        extents_last = rec.num_extents

                avg_wall = sum(wall_trials) / len(wall_trials)
                avg_tv = sum(tv_trials) / len(tv_trials)
                avg_h2d = sum(h2d_trials) / len(h2d_trials)
                avg_wait = sum(wait_trials) / len(wait_trials)
                delta_ms = avg_wall - t0_ms
                disk_mb = (num_prefix_blocks * backend.layout.total_disk_stride_bpb) / 1e6
                payload_mb = (num_prefix_blocks * backend.layout.total_raw_bpb) / 1e6
                eff_rd_bw = (disk_mb / 1e3) / (avg_tv / 1e3) if avg_tv > 0 else 0.0
                alpha = avg_tv / t0_ms
                print(
                    f"  mode={mode:14s} n={segs:2d} | raw={payload_mb:5.1f}MB disk={disk_mb:5.1f}MB ext={extents_last:3d} | "
                    f"Store={st_bw:4.2f}GB/s ({st_wall_ms:5.1f}ms) | "
                    f"T_v={avg_tv:5.1f}ms ({eff_rd_bw:4.2f}GB/s) H2D_q={avg_h2d:4.1f}ms a={alpha:.2f} | "
                    f"Wall={avg_wall:6.1f}ms Delta={delta_ms:6.1f}ms Wait={avg_wait:5.1f}ms [OK]"
                )
            finally:
                backend.shutdown()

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
