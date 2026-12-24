#!/usr/bin/env python3
"""Unit tests for spacemit_check.py (standard library only)."""

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import spacemit_check as sc
import spacemit_head2head as h2h


def _make_csv(rows):
    header = "n_prompt,n_gen,n_depth,avg_ts\n"
    return header + "".join(f"{p},{g},{d},{ts}\n" for p, g, d, ts in rows)


class SpacemitCheckTest(unittest.TestCase):
    def setUp(self):
        sc.results.clear()
        sc.warnings_count = 0
        sc.summary = io.StringIO()

    def tearDown(self):
        sc.summary = None

    def _run_bench(self, td, run_side_effect, depth=False, perf_baseline="", save_perf_baseline="",
                   perf_floor=0.95, bench_gen=128, model_name="Qwen3-4B-Q4_0.gguf"):
        tdp = Path(td)
        bdir = tdp / "build"
        (bdir / "bin").mkdir(parents=True, exist_ok=True)
        model = tdp / model_name
        model.write_bytes(b"GGUF")
        logs = tdp / "logs"
        logs.mkdir(exist_ok=True)
        with mock.patch.object(sc, "run", side_effect=run_side_effect):
            sc.llama_bench(bdir, logs, str(model), depth=depth, perf_baseline=perf_baseline,
                           save_perf_baseline=save_perf_baseline, perf_floor=perf_floor, bench_gen=bench_gen)

    def test_bench_failure_fails_acceptance_without_baseline(self):
        with tempfile.TemporaryDirectory() as td:
            self._run_bench(td, lambda *a, **kw: (1, "", "crash"))
            self.assertEqual(sc.results, [False])

    def test_bench_missing_generation_fails(self):
        csv_only_pp = _make_csv([(128, 0, 0, 100.0)])
        with tempfile.TemporaryDirectory() as td:
            self._run_bench(td, lambda *a, **kw: (0, csv_only_pp, ""))
            self.assertEqual(sc.results, [False])

    def test_bench_nonfinite_zero_negative_fails(self):
        for bad in ("nan", "inf", "-inf", "0", "-5.0", "abc"):
            sc.results.clear()
            csv_bad = _make_csv([(128, 0, 0, bad), (0, 128, 0, 10.0)])
            with tempfile.TemporaryDirectory() as td:
                self._run_bench(td, lambda *a, **kw: (0, csv_bad, ""))
                self.assertEqual(sc.results, [False], f"expected failure for avg_ts={bad!r}")

    def test_baseline_empty_malformed_zero_nonnumeric_model_mismatch(self):
        good_csv = _make_csv([(128, 0, 0, 100.0), (0, 128, 0, 10.0)])
        cases = [
            ("empty_metrics", {"model": "Qwen3-4B-Q4_0.gguf", "metrics": {}}),
            ("malformed_root", [1, 2, 3]),
            ("malformed_metrics_type", {"model": "Qwen3-4B-Q4_0.gguf", "metrics": "bad"}),
            ("wrong_model", {"model": "Other-Model.gguf", "metrics": {"pp128": 100.0, "tg128": 10.0}}),
            ("zero_baseline", {"model": "Qwen3-4B-Q4_0.gguf", "metrics": {"pp128": 0.0, "tg128": 10.0}}),
            ("neg_baseline", {"model": "Qwen3-4B-Q4_0.gguf", "metrics": {"pp128": -10.0, "tg128": 10.0}}),
            ("nan_baseline", {"model": "Qwen3-4B-Q4_0.gguf", "metrics": {"pp128": "nan", "tg128": 10.0}}),
            ("bool_baseline", {"model": "Qwen3-4B-Q4_0.gguf", "metrics": {"pp128": True, "tg128": 10.0}}),
            ("str_baseline", {"model": "Qwen3-4B-Q4_0.gguf", "metrics": {"pp128": "fast", "tg128": 10.0}}),
            ("huge_int_baseline", {"model": "Qwen3-4B-Q4_0.gguf", "metrics": {"pp128": 10**400, "tg128": 10.0}}),
            ("partial_pp_only", {"model": "Qwen3-4B-Q4_0.gguf", "metrics": {"pp128": 100.0}}),
            ("mismatched_gen_key", {"model": "Qwen3-4B-Q4_0.gguf", "metrics": {"pp128": 100.0, "tg32": 10.0}}),
        ]
        for name, payload in cases:
            sc.results.clear()
            with tempfile.TemporaryDirectory() as td:
                bp = Path(td) / "base.json"
                bp.write_text(json.dumps(payload))
                self._run_bench(td, lambda *a, **kw: (0, good_csv, ""), perf_baseline=str(bp))
                self.assertIn(False, sc.results, f"expected gate failure for case {name}")

    def test_save_perf_baseline_protected_on_bench_or_regression_failure(self):
        # Case 1: failed benchmark must not overwrite existing baseline
        with tempfile.TemporaryDirectory() as td:
            bp = Path(td) / "base.json"
            orig = json.dumps({"model": "Qwen3-4B-Q4_0.gguf", "metrics": {"pp128": 20.0, "tg128": 10.0}})
            bp.write_text(orig)
            self._run_bench(td, lambda *a, **kw: (1, "", "err"), save_perf_baseline=str(bp))
            self.assertEqual(bp.read_text(), orig)
            self.assertIn(False, sc.results)

        # Case 2: regression gate failure (pp128 drops 20 -> 10) must not overwrite existing baseline
        sc.results.clear()
        regressed_csv = _make_csv([(128, 0, 0, 10.0), (0, 128, 0, 10.0)])
        with tempfile.TemporaryDirectory() as td:
            bp = Path(td) / "base.json"
            orig = json.dumps({"model": "Qwen3-4B-Q4_0.gguf", "metrics": {"pp128": 20.0, "tg128": 10.0}})
            bp.write_text(orig)
            self._run_bench(td, lambda *a, **kw: (0, regressed_csv, ""),
                            perf_baseline=str(bp), save_perf_baseline=str(bp), perf_floor=0.95)
            self.assertEqual(bp.read_text(), orig)
            self.assertIn(False, sc.results)

        # Case 3: passing run updates baseline atomically
        sc.results.clear()
        good_csv = _make_csv([(128, 0, 0, 22.0), (0, 128, 0, 10.5)])
        with tempfile.TemporaryDirectory() as td:
            bp = Path(td) / "base.json"
            bp.write_text(json.dumps({"model": "Qwen3-4B-Q4_0.gguf", "metrics": {"pp128": 20.0, "tg128": 10.0}}))
            self._run_bench(td, lambda *a, **kw: (0, good_csv, ""),
                            perf_baseline=str(bp), save_perf_baseline=str(bp), perf_floor=0.95)
            self.assertTrue(all(sc.results))
            saved = json.loads(bp.read_text())
            self.assertAlmostEqual(saved["metrics"]["pp128"], 22.0)
            self.assertAlmostEqual(saved["metrics"]["tg128"], 10.5)

    def test_cpu_ppl_cache_key_fingerprints_libs_shards_and_flags(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            bdir = tdp / "build"
            (bdir / "bin").mkdir(parents=True)
            (bdir / "lib").mkdir(parents=True)
            exe = bdir / "bin" / "llama-perplexity"
            impl = bdir / "bin" / "libllama-perplexity-impl.so"
            common = bdir / "lib" / "libllama-common.dylib"
            ggml_cpu = bdir / "bin" / "libggml-cpu.so.0"
            exe.write_bytes(b"exe-v1")
            impl.write_bytes(b"impl-v1")
            common.write_bytes(b"common-v1")
            ggml_cpu.write_bytes(b"cpu-v1")
            # Symlink pointing to same library must not break deduplication
            (bdir / "bin" / "libggml-cpu.so").symlink_to(ggml_cpu)

            shard1 = tdp / "Qwen4-Q4_K_M-00001-of-00002.gguf"
            shard2 = tdp / "Qwen4-Q4_K_M-00002-of-00002.gguf"
            shard1.write_bytes(b"shard1-v1")
            shard2.write_bytes(b"shard2-v1")
            corpus = tdp / "ppl.txt"
            corpus.write_text("sample perplexity text")

            k0 = sc.build_cpu_ppl_cache_key(bdir, str(shard1), str(corpus), chunks=4, cpu_threads=8, lazy_mmap=False)
            # Rebuilding libllama-perplexity-impl invalidates key
            impl.write_bytes(b"impl-v2")
            k_impl = sc.build_cpu_ppl_cache_key(bdir, str(shard1), str(corpus), chunks=4, cpu_threads=8, lazy_mmap=False)
            self.assertNotEqual(k0, k_impl)
            # Mutating sibling shard 2 invalidates key
            shard2.write_bytes(b"shard2-v2-changed")
            k_shard = sc.build_cpu_ppl_cache_key(bdir, str(shard1), str(corpus), chunks=4, cpu_threads=8, lazy_mmap=False)
            self.assertNotEqual(k_impl, k_shard)
            # Toggling lazy_mmap invalidates key
            k_lm = sc.build_cpu_ppl_cache_key(bdir, str(shard1), str(corpus), chunks=4, cpu_threads=8, lazy_mmap=True)
            self.assertNotEqual(k_shard, k_lm)
            # Changing cpu_threads invalidates key
            k_thr = sc.build_cpu_ppl_cache_key(bdir, str(shard1), str(corpus), chunks=4, cpu_threads=1, lazy_mmap=True)
            self.assertNotEqual(k_lm, k_thr)

    def test_combined_ppl_and_kld_parsers(self):
        kld_out = (
            "chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence\n"
            "   1       3.7512 ±    0.2981       -0.00643 ±    0.00412        0.02110 ±    0.00310\n"
            "   2       4.8748 ±    0.3512       -0.00585 ±    0.00380        0.02250 ±    0.00290\n"
            "Mean PPL(Q)                   :   5.501123 ±   0.431000\n"
            "Mean    KLD:   0.023946 ±   0.002426\n"
        )
        self.assertAlmostEqual(sc.parse_ppl_output(kld_out), 5.501123)
        self.assertAlmostEqual(sc.parse_chunk2_ppl(kld_out), 4.8748)
        mean_kld, unc = sc.parse_mean_kld(kld_out)
        self.assertAlmostEqual(mean_kld, 0.023946)
        self.assertEqual(unc, "0.002426")

    def test_depth_truncated_csv_and_duplicate_nan_row_fail(self):
        good_main = _make_csv([(128, 0, 0, 100.0), (0, 128, 0, 10.0)])
        truncated_depth = "n_prompt,n_gen,n_depth,avg_ts\n0,32\n"
        good_depth_pp = _make_csv([(512, 0, 4096, 50.0)])

        def run_truncated(cmd, *_a, **_kw):
            if "-d" in cmd and "0,1024,4096" in cmd:
                return (0, truncated_depth, "")
            if "-d" in cmd and "4096" in cmd:
                return (0, good_depth_pp, "")
            return (0, good_main, "")

        with tempfile.TemporaryDirectory() as td:
            self._run_bench(td, run_truncated, depth=True)
            self.assertEqual(sc.results, [True, False])

        sc.results.clear()
        dup_nan_depth = _make_csv([
            (0, 32, 0, 20.0),
            (0, 32, 0, "nan"),
            (0, 32, 1024, 15.0),
            (0, 32, 4096, 10.0),
        ])

        def run_dup_nan(cmd, *_a, **_kw):
            if "-d" in cmd and "0,1024,4096" in cmd:
                return (0, dup_nan_depth, "")
            if "-d" in cmd and "4096" in cmd:
                return (0, good_depth_pp, "")
            return (0, good_main, "")

        with tempfile.TemporaryDirectory() as td:
            self._run_bench(td, run_dup_nan, depth=True)
            self.assertEqual(sc.results, [True, False])

    def test_head2head_parse_op_stats_separates_devices(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "op_stats.jsonl"
            records = [
                {"device": "FlagOS:SpacemiT:0", "launch": "per-split", "rows": 1, "n_kv": 128, "structure": "abcd",
                 "first": 0, "label": "(all)", "graphs": 10, "wall_us": 100.0, "kernel_us": 80.0, "busy_us": 80.0, "launch_us": 5.0},
                {"device": "FlagOS:SpacemiT:0", "launch": "per-split", "rows": 1, "n_kv": 128, "structure": "abcd",
                 "first": 0, "label": "ADD", "n": 1, "wall_us": 90.0, "kernel_us": 75.0, "busy_us": 75.0},
                {"device": "FlagOS:Iluvatar:0", "launch": "per-split", "rows": 1, "n_kv": 128, "structure": "abcd",
                 "first": 0, "label": "(all)", "graphs": 20, "wall_us": 500.0, "kernel_us": 450.0, "busy_us": 450.0, "launch_us": 10.0},
                {"device": "FlagOS:Iluvatar:0", "launch": "per-split", "rows": 1, "n_kv": 128, "structure": "abcd",
                 "first": 0, "label": "MUL_MAT", "n": 1, "wall_us": 480.0, "kernel_us": 440.0, "busy_us": 440.0},
            ]
            p.write_text("\n".join(json.dumps(r) for r in records) + "\n")
            parsed = h2h.parse_op_stats_top(p)
            self.assertEqual(parsed["device"], "FlagOS:Iluvatar:0")
            self.assertEqual(len(parsed["top"]), 1)
            self.assertEqual(parsed["top"][0]["label"], "MUL_MAT")
            self.assertLessEqual(parsed["top"][0]["pct_wall"], 100.0)


if __name__ == "__main__":
    unittest.main()
