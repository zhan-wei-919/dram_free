#!/usr/bin/env python3
"""Paired, token-exact end-to-end benchmark for Qwen3.6-27B on a live vLLM server.

What makes runs comparable across modes:
  - Prompts are sent as token IDs and never contain the mode name. Every mode gets
    byte-identical prompts (SHA-256 of the IDs is stored for cross-checking).
  - The reused prefix H is an exact multiple of the KV block size, and every timed
    request uses a fresh suffix, so exactly H tokens can hit and exactly C are computed.
  - Each trial measures an offload hit and then an HBM hit with the same H and C, so
    Delta is a paired difference instead of being relative to one T_0 sample.
  - A trial is `valid` only if the server reports cached_tokens == H AND the rank-0
    trace shows the expected load (offload) or no load at all (HBM).
  - Every case has its own prefix, so one GPU eviction per round serves all cases:
    measuring one case never brings another case's prefix back into GPU memory. The
    case order is shuffled each round (same order in every mode) to spread out drift.
  - Output equality is tested separately from timing, with an HBM-vs-HBM control.

Requires the server flag --enable-prompt-tokens-details (set by the serve script).
Note: the queueing lead time W of Theorem 2 is NOT measured directly here.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import time
from typing import Any
import urllib.request

# (name, prefix blocks, new tokens C)
CASES = [
    *[(f"H8_C{c}", 8, c) for c in (16, 64, 128, 256, 512, 1024, 1500, 3072)],
    ("H14_C64", 14, 64),
    ("H14_C1024", 14, 1024),
]
BURST_REQS = 4
BURST_PREFIX_BLOCKS = 6
BURST_NEW_TOKENS = 1024
EXACT_PREFIX_BLOCKS = (8, 14)
EXACT_NEW_TOKENS = 512  # < 1 block, so a repeated suffix never becomes cacheable
MAMBA_TAIL_BLOCKS = 3  # async_prefetch traces include these; sync traces do not


def ids_sha256(ids: list[int]) -> str:
    return hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()


def expected_load_blocks(mode: str, prefix_blocks: int) -> int:
    return prefix_blocks + (MAMBA_TAIL_BLOCKS if mode == "async_prefetch" else 0)


def check_hit(
    kind: str,
    cached_tokens: int | None,
    expected_cached: int,
    load_blocks: list[int],
    expected_blocks: int,
) -> list[str]:
    """Return the reasons a timed request is unusable (empty list = valid)."""
    problems = []
    if cached_tokens != expected_cached:
        problems.append(f"cached_tokens={cached_tokens}, expected {expected_cached}")
    if kind == "hbm" and load_blocks:
        problems.append(f"HBM hit unexpectedly loaded blocks {load_blocks}")
    if kind == "offload" and load_blocks != [expected_blocks]:
        problems.append(f"loaded blocks {load_blocks}, expected [{expected_blocks}]")
    return problems


class PromptBuilder:
    """Builds deterministic token-ID sequences of an exact length."""

    def __init__(self, tokenize: Any) -> None:
        self._tokenize = tokenize
        self._question = tokenize(
            "\nList the three hardware pipeline stages described above:\n1."
        )

    def text_ids(self, tag: str, n: int) -> list[int]:
        repeats = max(4, n // 16)
        while True:
            text = "".join(
                f"[{tag}:{i}] The pipeline overlaps direct SSD reads, PCIe transfers "
                f"and attention compute across layer segments. "
                for i in range(repeats)
            )
            ids = self._tokenize(text)
            if len(ids) >= n:
                return ids[:n]
            repeats *= 2

    def suffix(self, tag: str, n: int) -> list[int]:
        q = self._question
        if n <= len(q):
            return q[-n:]
        return self.text_ids(tag, n - len(q)) + q


class Client:
    def __init__(self, port: int, model: str) -> None:
        self.base = f"http://127.0.0.1:{port}"
        self.model = model

    def _post(self, path: str, body: dict[str, Any]) -> Any:
        req = urllib.request.Request(
            self.base + path,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        return urllib.request.urlopen(req, timeout=240)

    def tokenize(self, text: str) -> list[int]:
        body = {"model": self.model, "prompt": text, "add_special_tokens": False}
        with self._post("/tokenize", body) as resp:
            return json.load(resp)["tokens"]

    def complete(self, ids: list[int], max_tokens: int = 16) -> dict[str, Any]:
        t0 = time.perf_counter()
        ttft_ms: float | None = None
        chunks: list[str] = []
        usage: dict[str, Any] = {}
        body = {
            "model": self.model,
            "prompt": ids,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "ignore_eos": True,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        with self._post("/v1/completions", body) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                obj = json.loads(line[6:])
                if "error" in obj:
                    raise RuntimeError(f"server error: {obj['error']}")
                usage = obj.get("usage") or usage
                if obj.get("choices"):
                    # The first choice chunk is the first token, even if it decodes to "".
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    chunks.append(obj["choices"][0].get("text", ""))
        if ttft_ms is None:
            raise RuntimeError("server returned no tokens")
        if usage.get("prompt_tokens") != len(ids):
            raise RuntimeError(
                f"sent {len(ids)} tokens, server counted {usage.get('prompt_tokens')}"
            )
        details = usage.get("prompt_tokens_details") or {}
        return {
            "ttft_ms": round(ttft_ms, 3),
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "text": "".join(chunks),
            "prompt_tokens": len(ids),
            "cached_tokens": details.get("cached_tokens"),
        }


class Traces:
    """Reads new records appended to the connector's JSONL traces."""

    def __init__(self, directory: Path, prefix: str) -> None:
        self._dir, self._prefix = directory, prefix
        self._pos: dict[Path, int] = {}

    def _files(self) -> list[Path]:
        return sorted(self._dir.glob(f"{self._prefix}*.jsonl"))

    def new_loads(self) -> list[dict[str, Any]]:
        out = []
        for path in self._files():
            with path.open("rb") as fp:
                fp.seek(self._pos.get(path, 0))
                data = fp.read()
            end = data.rfind(b"\n") + 1  # leave a half-written line for next time
            self._pos[path] = self._pos.get(path, 0) + end
            records = [json.loads(x) for x in data[:end].splitlines() if x.strip()]
            out += [r for r in records if r["op"] == "load"]
        return out

    def wait_idle(self, quiet_s: float = 1.0, timeout_s: float = 60.0) -> None:
        """Wait until no store/load record has been appended for `quiet_s`."""
        deadline = time.monotonic() + timeout_s
        last, since = None, time.monotonic()
        while time.monotonic() < deadline:
            sizes = [p.stat().st_size for p in self._files()]
            if sizes != last:
                last, since = sizes, time.monotonic()
            elif time.monotonic() - since >= quiet_s:
                return
            time.sleep(0.1)
        raise TimeoutError("connector I/O did not become idle")


class Bench:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.block = args.block_size
        self.client = Client(args.port, args.model)
        self.prompts = PromptBuilder(self.client.tokenize)
        self.traces = Traces(Path(args.trace_dir), args.trace_prefix)
        self._evictions = 0

    def preflight(self) -> None:
        """Fail early if the server cannot report how many tokens were cached."""
        ids = self.prompts.text_ids("preflight", self.block) + self.prompts.suffix("p", 64)
        self.client.complete(ids, 1)
        res = self.client.complete(ids, 1)
        if res["cached_tokens"] != self.block:
            raise SystemExit(
                f"preflight: cached_tokens={res['cached_tokens']}, expected {self.block}. "
                "Check --enable-prompt-tokens-details and --block-size."
            )

    def evict(self) -> None:
        """Fill GPU KV memory with unique prompts, then wait for background writes."""
        self._evictions += 1
        for k in range(self.args.fillers):
            tag = f"filler-{self._evictions}-{k}"
            self.client.complete(self.prompts.text_ids(tag, 6 * self.block + 64), 1)
        self.traces.wait_idle()
        self.traces.new_loads()

    def seed(self, prefix: list[int], tag: str) -> dict[str, Any]:
        """Compute a prefix once so that its blocks reach the offload pool."""
        res = self.client.complete(prefix + self.prompts.suffix(f"{tag}-seed", 64), 1)
        self.traces.wait_idle()
        return res

    def timed(self, kind: str, ids: list[int], prefix_blocks: int) -> dict[str, Any]:
        self.traces.new_loads()
        res = self.client.complete(ids)
        time.sleep(0.2)
        loads = [r for r in self.traces.new_loads() if r["rank"] == 0]
        problems = check_hit(
            kind,
            res["cached_tokens"],
            prefix_blocks * self.block,
            [r["num_blocks"] for r in loads],
            expected_load_blocks(self.args.mode, prefix_blocks),
        )
        cached = res["cached_tokens"]
        return {
            **res,
            "computed_tokens": None if cached is None else len(ids) - cached,
            "prompt_sha256": ids_sha256(ids),
            "load_traces_rank0": loads,
            "valid": not problems,
            "problems": problems,
        }

    def run_exp1(self, cases: list[tuple[str, int, int]]) -> dict[str, Any]:
        prefixes: dict[str, list[int]] = {}
        out: dict[str, Any] = {}
        for name, blocks, c in cases:
            prefixes[name] = self.prompts.text_ids(f"case-{name}", blocks * self.block)
            cold = self.seed(prefixes[name], name)
            out[name] = {
                "prefix_tokens": len(prefixes[name]),
                "new_tokens": c,
                "cold_single_run": cold,
                "trials": [],
            }
        rng = random.Random(20261130)
        # Round -1 is a warm-up for JIT / first-shape effects and is not stored.
        for t in range(-1, self.args.trials):
            order = rng.sample(cases, len(cases))
            self.evict()
            for position, (name, blocks, c) in enumerate(order):
                pair = {}
                for kind in ("offload", "hbm"):
                    ids = prefixes[name] + self.prompts.suffix(f"{name}-{t}-{kind}", c)
                    pair[kind] = self.timed(kind, ids, blocks)
                    self.traces.wait_idle()
                if t < 0:
                    continue
                problems = pair["offload"]["problems"] + pair["hbm"]["problems"]
                delta = pair["offload"]["ttft_ms"] - pair["hbm"]["ttft_ms"]
                out[name]["trials"].append(
                    {
                        "trial": t,
                        "position": position,
                        **pair,
                        "valid": not problems,
                        "delta_ms": round(delta, 3),
                    }
                )
                print(f"  {name} t={t} delta={delta:+.1f} ms {problems or 'ok'}", flush=True)
        return out

    def run_exact(self) -> dict[str, list[dict[str, Any]]]:
        """Offload output vs HBM output, plus HBM vs HBM to expose nondeterminism.

        Independent of the EXP1 cases: the suffix length is fixed, so only H matters.
        """
        prompts = {}
        for blocks in EXACT_PREFIX_BLOCKS:
            prefix = self.prompts.text_ids(f"exact-{blocks}", blocks * self.block)
            self.seed(prefix, f"exact-{blocks}")
            suffix = self.prompts.suffix(f"exact-{blocks}", EXACT_NEW_TOKENS)
            prompts[blocks] = prefix + suffix
        out: dict[str, list[dict[str, Any]]] = {f"H{b}": [] for b in prompts}
        for t in range(self.args.exact_trials):
            self.evict()
            for blocks, ids in prompts.items():
                off = self.timed("offload", ids, blocks)
                hbm = [self.timed("hbm", ids, blocks) for _ in range(2)]
                rec = {
                    "trial": t,
                    "valid": off["valid"] and all(h["valid"] for h in hbm),
                    "offload_equals_hbm": off["text"] == hbm[0]["text"],
                    "hbm_equals_hbm": hbm[0]["text"] == hbm[1]["text"],
                    "offload": off,
                    "hbm": hbm,
                }
                out[f"H{blocks}"].append(rec)
                print(
                    f"  exact H{blocks} t={t} valid={rec['valid']} "
                    f"offload==hbm:{rec['offload_equals_hbm']} "
                    f"hbm==hbm:{rec['hbm_equals_hbm']}",
                    flush=True,
                )
        return out

    def run_burst(self) -> dict[str, Any]:
        n = BURST_REQS
        blocks = BURST_PREFIX_BLOCKS
        prefixes = [
            self.prompts.text_ids(f"burst-{i}", blocks * self.block) for i in range(n)
        ]
        for i, prefix in enumerate(prefixes):
            self.seed(prefix, f"burst-{i}")
        rounds = []
        for t in range(-1, self.args.trials):
            # Build (and tokenize) prompts before the clock starts.
            prompts = [
                p + self.prompts.suffix(f"burst-{t}-{i}", BURST_NEW_TOKENS)
                for i, p in enumerate(prefixes)
            ]
            self.evict()

            def run_one(i: int) -> dict[str, Any]:
                time.sleep(i * 0.04)
                return self.client.complete(prompts[i])

            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=n) as pool:
                res = list(pool.map(run_one, range(n)))
            wall_ms = (time.perf_counter() - t0) * 1000.0
            time.sleep(0.2)
            all_loads = self.traces.new_loads()
            if t < 0:
                continue
            loaded = sum(r["num_blocks"] for r in all_loads if r["rank"] == 0)
            want = n * expected_load_blocks(self.args.mode, blocks)
            problems = [
                f"req {i}: cached_tokens={r['cached_tokens']}"
                for i, r in enumerate(res)
                if r["cached_tokens"] != blocks * self.block
            ]
            # One load record may cover several requests, so compare the total.
            if loaded != want:
                problems.append(f"loaded {loaded} blocks on rank 0, expected {want}")
            ttfts = [r["ttft_ms"] for r in res]
            rounds.append(
                {
                    "round": t,
                    "ttfts_ms": ttfts,
                    "mean_ttft_ms": round(sum(ttfts) / n, 3),
                    "max_ttft_ms": max(ttfts),
                    "burst_wall_ms": round(wall_ms, 3),
                    "requests": res,
                    "prompt_sha256": [ids_sha256(p) for p in prompts],
                    "load_traces": all_loads,
                    "valid": not problems,
                    "problems": problems,
                }
            )
            print(f"  burst t={t} wall={wall_ms:.0f} ms {problems or 'ok'}", flush=True)
        return {
            "num_reqs": n,
            "prefix_tokens": blocks * self.block,
            "new_tokens": BURST_NEW_TOKENS,
            "rounds": rounds,
        }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8123)
    ap.add_argument("--model", default="qwen36-27b")
    ap.add_argument("--mode", required=True)
    ap.add_argument("--segments", type=int, default=8)
    ap.add_argument("--block-size", type=int, default=1568)
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--exact-trials", type=int, default=5)
    ap.add_argument("--fillers", type=int, default=4)
    ap.add_argument("--cases", default="", help="comma-separated subset of case names")
    ap.add_argument("--skip-burst", action="store_true")
    ap.add_argument("--trace-dir", required=True)
    ap.add_argument("--trace-prefix", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    out_path = Path(args.out_json)
    if out_path.exists():
        raise SystemExit(f"refusing to overwrite {out_path}")
    wanted = set(filter(None, args.cases.split(",")))
    unknown = wanted - {c[0] for c in CASES}
    if unknown:
        raise SystemExit(f"unknown cases: {sorted(unknown)}")

    bench = Bench(args)
    bench.preflight()
    result: dict[str, Any] = {"schema": 3, "config": vars(args)}

    def save() -> None:  # after each section, so an interrupted run keeps its data
        out_path.write_text(json.dumps(result, indent=1, ensure_ascii=False), "utf-8")

    result["exp1"] = bench.run_exp1([c for c in CASES if not wanted or c[0] in wanted])
    save()
    result["exact"] = bench.run_exact()
    save()
    if not args.skip_burst:
        result["exp2_burst"] = bench.run_burst()
    result["complete"] = True
    save()


if __name__ == "__main__":
    main()
