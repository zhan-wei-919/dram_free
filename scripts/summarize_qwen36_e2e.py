#!/usr/bin/env python3
"""Check that per-mode benchmark results are comparable, then summarize them.

Usage: summarize_qwen36_e2e.py results/<run_id>/e2e_*.json
Exits non-zero if prompts differ between modes, any run is incomplete, or any
trial is invalid. Invalid trials are excluded from statistics, never hidden.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import statistics
import sys
from typing import Any


def mean_ci(xs: list[float], n_boot: int = 5000) -> tuple[float, float, float]:
    """Mean with a 95% percentile-bootstrap confidence interval."""
    rng = random.Random(0)
    means = sorted(statistics.fmean(rng.choices(xs, k=len(xs))) for _ in range(n_boot))
    return (
        statistics.fmean(xs),
        means[int(0.025 * n_boot)],
        means[int(0.975 * n_boot) - 1],
    )


def fmt(xs: list[float]) -> str:
    if not xs:
        return "no valid data"
    if len(xs) < 2:
        return f"{xs[0]:.1f} (n=1, no CI)"
    m, lo, hi = mean_ci(xs)
    return f"{m:.1f} [{lo:.1f}, {hi:.1f}]"


def prompt_hashes(run: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, case in run["exp1"].items():
        for t in case["trials"]:
            for kind in ("offload", "hbm"):
                out[f"{name}/{t['trial']}/{kind}"] = t[kind]["prompt_sha256"]
    for name, items in run.get("exact", {}).items():
        for t in items:
            out[f"exact/{name}/{t['trial']}"] = t["offload"]["prompt_sha256"]
    for r in run.get("exp2_burst", {}).get("rounds", []):
        out[f"burst/{r['round']}"] = r["prompt_sha256"]
    return out


def find_problems(runs: dict[str, dict[str, Any]]) -> list[str]:
    problems = []
    reference_mode = next(iter(runs))
    reference = prompt_hashes(runs[reference_mode])
    for mode, run in runs.items():
        if not run.get("complete"):
            problems.append(f"{mode}: run is incomplete")
        if prompt_hashes(run) != reference:
            problems.append(f"{mode}: prompts differ from {reference_mode}")
        groups = [(n, c["trials"]) for n, c in run["exp1"].items()]
        groups += [(f"exact {n}", x) for n, x in run.get("exact", {}).items()]
        groups.append(("burst", run.get("exp2_burst", {}).get("rounds", [])))
        for name, items in groups:
            bad = sum(not x["valid"] for x in items)
            if bad:
                problems.append(f"{mode}/{name}: {bad}/{len(items)} invalid")
    return problems


def print_summary(runs: dict[str, dict[str, Any]]) -> None:
    print("## EXP1: mean [95% CI], ms; Delta is paired (offload - HBM)\n")
    print("| case | mode | valid | offload TTFT | HBM T0 | Delta | layer_wait | ssd_io |")
    print("|---|---|---|---|---|---|---|---|")
    cases = list(dict.fromkeys(n for run in runs.values() for n in run["exp1"]))
    for name in cases:
        for mode, run in runs.items():
            case = run["exp1"].get(name)
            if case is None:
                continue
            ok = [t for t in case["trials"] if t["valid"]]
            loads = [t["offload"]["load_traces_rank0"][0] for t in ok]
            cells = [
                name,
                mode,
                f"{len(ok)}/{len(case['trials'])}",
                fmt([t["offload"]["ttft_ms"] for t in ok]),
                fmt([t["hbm"]["ttft_ms"] for t in ok]),
                fmt([t["delta_ms"] for t in ok]),
                fmt([x["layer_wait_ms"] for x in loads]),
                fmt([x["ssd_io_ms"] for x in loads]),
            ]
            print("| " + " | ".join(cells) + " |")

    print("\n## Output equality (valid comparisons only)\n")
    print("| prefix | mode | valid | offload = HBM | HBM = HBM (control) |")
    print("|---|---|---|---|---|")
    for mode, run in runs.items():
        for name, items in run.get("exact", {}).items():
            ok = [t for t in items if t["valid"]]
            off = sum(t["offload_equals_hbm"] for t in ok)
            ctl = sum(t["hbm_equals_hbm"] for t in ok)
            print(
                f"| {name} | {mode} | {len(ok)}/{len(items)} "
                f"| {off}/{len(ok)} | {ctl}/{len(ok)} |"
            )

    print("\n## EXP2 burst: mean of rounds [95% CI], ms\n")
    print("| mode | valid | first request TTFT | mean TTFT | max TTFT | wall |")
    print("|---|---|---|---|---|---|")
    for mode, run in runs.items():
        rounds = run.get("exp2_burst", {}).get("rounds", [])
        ok = [r for r in rounds if r["valid"]]
        cells = [mode, f"{len(ok)}/{len(rounds)}", fmt([r["ttfts_ms"][0] for r in ok])]
        cells += [
            fmt([r[k] for r in ok])
            for k in ("mean_ttft_ms", "max_ttft_ms", "burst_wall_ms")
        ]
        print("| " + " | ".join(cells) + " |")


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    runs: dict[str, dict[str, Any]] = {}
    for p in sys.argv[1:]:
        run = json.loads(Path(p).read_text("utf-8"))
        mode = run["config"]["mode"]
        if mode in runs:
            print(f"duplicate mode: {mode}", file=sys.stderr)
            return 2
        runs[mode] = run
    print_summary(runs)
    problems = find_problems(runs)
    print("\n## Checks\n")
    print("\n".join(f"- PROBLEM: {p}" for p in problems) or "All checks passed.")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
