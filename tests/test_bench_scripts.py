"""CPU-only tests for the benchmark's prompt construction, validity checks and summary."""

from __future__ import annotations

import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import bench_qwen36_e2e as bench  # noqa: E402
import summarize_qwen36_e2e as summary  # noqa: E402


def fake_tokenize(text: str) -> list[int]:
    return [ord(c) for c in text[::3]]


def make_run(mode: str) -> dict:
    load = {"layer_wait_ms": 1.0, "ssd_io_ms": 2.0}

    def req(tag: str) -> dict:
        return {"ttft_ms": 10.0, "prompt_sha256": tag, "load_traces_rank0": [load]}

    trials = [
        {"trial": i, "valid": True, "delta_ms": 1.0 + i,
         "offload": req(f"o{i}"), "hbm": req(f"h{i}")}
        for i in range(3)
    ]
    exact = [{"trial": 0, "valid": True, "offload_equals_hbm": True,
              "hbm_equals_hbm": True, "offload": req("e")}]
    rounds = [{"round": 0, "valid": True, "ttfts_ms": [1.0], "mean_ttft_ms": 1.0,
               "max_ttft_ms": 1.0, "burst_wall_ms": 2.0, "prompt_sha256": ["b"]}]
    return {"config": {"mode": mode}, "complete": True,
            "exp1": {"c": {"trials": trials}},
            "exact": {"H8": exact},
            "exp2_burst": {"rounds": rounds}}


class TestBench(unittest.TestCase):
    def test_prompt_lengths_are_exact_and_deterministic(self) -> None:
        a, b = bench.PromptBuilder(fake_tokenize), bench.PromptBuilder(fake_tokenize)
        for n in (1, 16, 64, 1500, 3072, 8 * 1568):
            self.assertEqual(len(a.suffix("x", n)), n)
            self.assertEqual(len(a.text_ids("x", n)), n)
        self.assertEqual(a.suffix("x", 512), b.suffix("x", 512))
        self.assertNotEqual(a.suffix("x", 512), a.suffix("y", 512))

    def test_cases_fit_model_length_and_exact_suffix_is_uncacheable(self) -> None:
        for _, blocks, c in bench.CASES:
            self.assertLessEqual(blocks * 1568 + c + 16, 24576)
        self.assertLess(bench.EXACT_NEW_TOKENS + 16, 1568)
        self.assertLess(bench.BURST_NEW_TOKENS + 16, 1568)

    def test_case_names_are_unique(self) -> None:
        # Names seed the prefixes; a shared prefix would break shared-eviction rounds.
        names = [c[0] for c in bench.CASES]
        self.assertEqual(len(names), len(set(names)))
        builder = bench.PromptBuilder(fake_tokenize)
        first_blocks = {tuple(builder.text_ids(f"case-{n}", 1568)) for n in names}
        self.assertEqual(len(first_blocks), len(names))

    def test_check_hit(self) -> None:
        self.assertEqual(bench.check_hit("offload", 100, 100, [8], 8), [])
        self.assertEqual(bench.check_hit("hbm", 100, 100, [], 8), [])
        self.assertTrue(bench.check_hit("offload", 100, 100, [7], 8))
        self.assertTrue(bench.check_hit("offload", 100, 100, [], 8))
        self.assertTrue(bench.check_hit("hbm", 100, 100, [8], 8))
        self.assertTrue(bench.check_hit("hbm", None, 100, [], 8))

    def test_traces_skip_half_written_lines(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "t_r0.jsonl"
            line = json.dumps({"op": "load", "rank": 0})
            path.write_text(line + "\n" + line[:5])
            traces = bench.Traces(Path(d), "t_")
            self.assertEqual(len(traces.new_loads()), 1)
            with path.open("a") as fp:
                fp.write(line[5:] + "\n")
            self.assertEqual(len(traces.new_loads()), 1)
            self.assertEqual(traces.new_loads(), [])


class TestSummary(unittest.TestCase):
    def test_matching_runs_pass(self) -> None:
        runs = {m: make_run(m) for m in ("a", "b")}
        self.assertEqual(summary.find_problems(runs), [])
        with contextlib.redirect_stdout(io.StringIO()) as out:
            summary.print_summary(runs)
        self.assertIn("| H8 | a | 1/1 | 1/1 | 1/1 |", out.getvalue())

    def test_mismatch_invalid_and_incomplete_are_reported(self) -> None:
        good = make_run("a")
        bad = copy.deepcopy(good)
        bad["exp1"]["c"]["trials"][0]["hbm"]["prompt_sha256"] = "different"
        bad["exp1"]["c"]["trials"][1]["valid"] = False
        bad["complete"] = False
        text = " ".join(summary.find_problems({"a": good, "b": bad}))
        for expected in ("incomplete", "prompts differ", "1/3 invalid"):
            self.assertIn(expected, text)

    def test_mean_ci(self) -> None:
        m, lo, hi = summary.mean_ci([1.0, 2.0, 3.0])
        self.assertEqual(m, 2.0)
        self.assertTrue(1.0 <= lo <= m <= hi <= 3.0)


if __name__ == "__main__":
    unittest.main()
