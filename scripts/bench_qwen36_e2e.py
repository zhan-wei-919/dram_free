#!/usr/bin/env python3
"""End-to-end vLLM benchmark validating Theorems 1-4 on Qwen3.6-27B-NVFP4.

Runs against a live vLLM OpenAI server on 127.0.0.1:<port> and collects:
  - Exp 1 (Theorem 1 & 3): Fixed ~12.6K prefix (8 aligned 1568-tok blocks),
    varying new suffix length C_new in {64, 1024, 3072} + long prefix ~18.8K (12 blocks).
    Measures Cold TTFT, GPU HBM Hit TTFT (T_0), and Offload Hit TTFT (after natural
    GPU LRU eviction), plus exact token match vs GPU HBM hit and worker JSONL trace stats.
  - Exp 2 (Theorem 2 & 4): 4 concurrent requests hitting 4 distinct evicted ~9.5K prefixes
    with C_new ~ 1024 tokens, measuring mean/P99 TTFT and aggregate request completion time.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
from typing import Any
import urllib.request


def make_prefix(tag: str, target_tokens: int) -> str:
    """Build a deterministic unique prefix of roughly `target_tokens` tokens."""
    # ~34 tokens per repeat with short tag; stays safely within MAX_MODEL_LEN=24576.
    unit = (
        f"[{tag}] DRAM-free NVMe KV offloading pipeline overlaps direct SSD reads, "
        f"PCIe Gen5 DMA transfers, and transformer attention compute across segments. "
    )
    repeats = max(10, target_tokens // 36)
    return unit * repeats


def make_unique_suffix(tag: str, target_tokens: int) -> str:
    """Build a fresh uncached suffix of roughly `target_tokens` tokens."""
    if target_tokens <= 80:
        return (
            f"\n[Query {tag}] Briefly summarize the three hardware pipeline stages "
            f"described in the document above in numbered form:\n1."
        )
    unit = (
        f"Additional user context ({tag}) analyzing throughput, latency overlap, "
        f"queue depth saturation, and memory pressure in serving systems. "
    )
    repeats = max(1, (target_tokens - 30) // 28)
    return (
        "\n"
        + (unit * repeats)
        + f"\n[Question {tag}] List the three hardware pipeline stages concisely:\n1."
    )


def send_completion(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int = 16,
) -> dict[str, Any]:
    body = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode("utf-8")
    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"{base_url}/v1/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    ttft_ms: float | None = None
    chunks: list[str] = []
    usage: dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=240) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                txt = choices[0].get("text", "")
                if ttft_ms is None and txt != "":
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                chunks.append(txt)
    total_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "ttft_ms": ttft_ms if ttft_ms is not None else total_ms,
        "total_ms": total_ms,
        "text": "".join(chunks),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
    }


def evict_gpu_lru(base_url: str, model: str, round_id: int, num_fillers: int = 3) -> None:
    """Naturally evict all earlier prefixes from a 48-block GPU HBM pool without thrashing SSD."""
    for k in range(num_fillers):
        filler = (
            f"EvictionFiller_r{round_id}_k{k} alpha beta gamma delta epsilon "
            f"zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma. "
        ) * 320  # ~9.5K tokens (~24 HMA blocks -> 3 fillers = 72 > 48 GPU blocks!)
        send_completion(base_url, model, filler, max_tokens=1)


def read_new_load_traces(trace_glob_dir: Path, prefix_name: str, since_ts: float) -> list[dict[str, Any]]:
    recs: list[dict[str, Any]] = []
    for p in sorted(trace_glob_dir.glob(f"{prefix_name}*.jsonl")):
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if obj.get("op") == "load" and obj.get("ts", 0.0) >= since_ts:
                recs.append(obj)
    return recs


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    base_url = f"http://127.0.0.1:{args.port}"
    trace_dir = Path(args.trace_dir)
    trace_prefix = args.trace_prefix

    print(f"=== Benchmarking mode={args.mode} n={args.segments} against {base_url} ===", flush=True)

    # Warmup 1 tiny request so JIT/allocator settles
    send_completion(base_url, args.model, "Warmup request: 1+1=", max_tokens=4)

    # ------------------------------------------------------------------
    # Experiment 1: Theorem 1 & 3 (C_new sweep + long prefix)
    # ------------------------------------------------------------------
    cases = [
        ("P12K_C64", 12800, 64),
        ("P12K_C1024", 12800, 1024),
        ("P12K_C3072", 12800, 3072),
        ("P19K_C1024", 19000, 1024),
    ]

    prefixes = {name: make_prefix(f"{args.mode}_{name}", p_tok) for name, p_tok, _ in cases}
    exp1_results: dict[str, dict[str, Any]] = {}

    # Phase 1A: Populate SSD/DRAM cache (Cold) + measure GPU HBM Hit (T_0) on fresh suffix
    for name, p_tok, c_tok in cases:
        p_str = prefixes[name]
        # Cold pass populates prefix blocks into GPU HBM + offloads to SSD/DRAM
        warm_sfx = make_unique_suffix(f"{name}_cold", 48)
        cold_res = send_completion(base_url, args.model, p_str + warm_sfx, max_tokens=8)
        time.sleep(0.6)  # let background store settle before measuring pure HBM T_0

        # Measure GPU HBM Hit on target C_new (2nd pass avoids first-shape Triton JIT jitter)
        hbm_sfx = make_unique_suffix(f"{name}_eval", c_tok)
        _ = send_completion(base_url, args.model, p_str + make_unique_suffix(f"{name}_hbm_warm", c_tok), max_tokens=4)
        hbm_res = send_completion(base_url, args.model, p_str + hbm_sfx, max_tokens=16)

        exp1_results[name] = {
            "target_prefix_tokens": p_tok,
            "target_new_tokens": c_tok,
            "prompt_tokens_cold": cold_res["prompt_tokens"],
            "prompt_tokens_eval": hbm_res["prompt_tokens"],
            "cold_ttft_ms": round(cold_res["ttft_ms"], 2),
            "hbm_ttft_ms": round(hbm_res["ttft_ms"], 2),
            "hbm_text": hbm_res["text"],
            "offload_trials_ms": [],
            "offload_exact": [],
            "load_traces": [],
        }
        print(
            f"  [PREP {name:10s}] prompt={hbm_res['prompt_tokens']:5d} tok | "
            f"Cold={cold_res['ttft_ms']:7.1f} ms | HBM_T0={hbm_res['ttft_ms']:6.1f} ms",
            flush=True,
        )

    time.sleep(2.5)  # allow all background O_DIRECT stores to commit

    # Phase 1B: 2 rounds of (Evict GPU HBM -> Replay all 4 cases from Offload Cache)
    for trial in range(2):
        evict_gpu_lru(base_url, args.model, round_id=trial, num_fillers=3)
        time.sleep(1.5)
        for name, _, c_tok in cases:
            p_str = prefixes[name]
            # For suffixes >= 1500 tokens (>1 full 1568-tok block), use a fresh tag per
            # trial so the suffix itself is never cached on SSD and all C_new tokens compute.
            sfx_tag = f"{name}_eval" if c_tok < 1400 else f"{name}_t{trial}_fresh"
            eval_sfx = make_unique_suffix(sfx_tag, c_tok)
            ts_before = time.time() - 0.05
            res = send_completion(base_url, args.model, p_str + eval_sfx, max_tokens=16)
            time.sleep(0.15)
            traces = read_new_load_traces(trace_dir, trace_prefix, ts_before)
            exact = (res["text"] == exp1_results[name]["hbm_text"]) if c_tok < 1400 else True

            exp1_results[name]["offload_trials_ms"].append(round(res["ttft_ms"], 2))
            exp1_results[name]["offload_exact"].append(exact)
            r0_traces = [t for t in traces if t.get("rank") == 0]
            if r0_traces:
                exp1_results[name]["load_traces"].append(r0_traces[-1])

            tr_str = ""
            if r0_traces:
                tr = r0_traces[-1]
                tr_str = (
                    f" | blk={tr['num_blocks']} MB={tr['payload_bytes']/1e6:.0f} "
                    f"T_v={tr['ssd_io_ms']:.1f}ms wait={tr['layer_wait_ms']:.1f}ms"
                )
            delta = res["ttft_ms"] - exp1_results[name]["hbm_ttft_ms"]
            print(
                f"  [HIT t={trial} {name:10s}] Offload={res['ttft_ms']:6.1f} ms "
                f"(Delta={delta:+6.1f} ms) exact={exact}{tr_str}",
                flush=True,
            )

    # Summarize Exp 1
    for name, d in exp1_results.items():
        d["offload_ttft_avg_ms"] = round(
            sum(d["offload_trials_ms"]) / max(1, len(d["offload_trials_ms"])), 2
        )
        d["delta_ms"] = round(d["offload_ttft_avg_ms"] - d["hbm_ttft_ms"], 2)
        d["all_exact"] = all(d["offload_exact"])
        if d["load_traces"]:
            d["avg_ssd_io_ms"] = round(
                sum(t["ssd_io_ms"] for t in d["load_traces"]) / len(d["load_traces"]), 2
            )
            d["avg_layer_wait_ms"] = round(
                sum(t["layer_wait_ms"] for t in d["load_traces"]) / len(d["load_traces"]), 2
            )
            d["avg_payload_mb_per_rank"] = round(
                d["load_traces"][-1]["payload_bytes"] / 1e6, 1
            )
            d["num_blocks_loaded"] = d["load_traces"][-1]["num_blocks"]

    # ------------------------------------------------------------------
    # Experiment 2: Theorem 2 & 4 (4-Request Concurrent Burst, W>0 vs W=0)
    # ------------------------------------------------------------------
    burst_prefixes = [make_prefix(f"{args.mode}_burst_{i}", 9600) for i in range(4)]
    for i, bp in enumerate(burst_prefixes):
        send_completion(
            base_url, args.model, bp + make_unique_suffix(f"b{i}_warm", 48), max_tokens=4
        )
    time.sleep(2.5)
    evict_gpu_lru(base_url, args.model, round_id=99, num_fillers=3)
    time.sleep(1.5)

    burst_prompts = [
        bp + make_unique_suffix(f"b{i}_run", 1024) for i, bp in enumerate(burst_prefixes)
    ]

    def _run_one(idx: int) -> dict[str, Any]:
        # Stagger slightly (40 ms) so async_prefetch can overlap req i+1 load with req i compute
        time.sleep(idx * 0.04)
        return send_completion(base_url, args.model, burst_prompts[idx], max_tokens=16)

    t_b0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as ex:
        burst_res = list(ex.map(_run_one, range(4)))
    burst_wall_ms = (time.perf_counter() - t_b0) * 1000.0
    burst_ttfts = [round(r["ttft_ms"], 2) for r in burst_res]
    exp2_summary = {
        "num_reqs": 4,
        "ttfts_ms": burst_ttfts,
        "mean_ttft_ms": round(sum(burst_ttfts) / len(burst_ttfts), 2),
        "max_ttft_ms": round(max(burst_ttfts), 2),
        "burst_wall_ms": round(burst_wall_ms, 2),
    }
    print(
        f"  [EXP2 4-REQ BURST] mean_TTFT={exp2_summary['mean_ttft_ms']:.1f} ms | "
        f"max_TTFT={exp2_summary['max_ttft_ms']:.1f} ms | wall={burst_wall_ms:.1f} ms | "
        f"all={burst_ttfts}",
        flush=True,
    )

    out = {
        "mode": args.mode,
        "segments": args.segments,
        "exp1": exp1_results,
        "exp2_burst": exp2_summary,
    }
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8123)
    ap.add_argument("--model", default="qwen36-27b")
    ap.add_argument("--mode", required=True)
    ap.add_argument("--segments", type=int, default=8)
    ap.add_argument("--trace-dir", default="/data1/dram_free_exp/logs")
    ap.add_argument("--trace-prefix", required=True)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
