"""CPU checks for experiment inputs, summary arithmetic and failure handling."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from reproduce import FROZEN, ROOT, fifth
from scripts import govreport, metrics
from scripts.diagnostics import half_threshold, running_max, thresholds


class ProtocolTest(unittest.TestCase):
    def test_fifth_only_changes_second_fronting_decode(self):
        before = metrics.load(FROZEN)["params"]
        after = fifth(FROZEN)["params"]
        for phase in ("prefill", "first", "blasst"):
            self.assertEqual(before[phase], after[phase])
        self.assertEqual(len(after["ours"]), 36)
        for i, row in after["ours"].items():
            self.assertEqual(row["lambda"], before["blasst"][i]["lambda"] / 5)
            self.assertEqual(row["splits"], before["blasst"][i]["splits"])
            self.assertEqual(row["prefix_tiles"], before["ours"][i]["prefix_tiles"])

    def test_gsm8k_inputs(self):
        prompts = metrics.load(ROOT / "data/gsm8k16k.json")
        self.assertEqual([p["prompt_id"] for p in prompts], list(range(10)))
        self.assertTrue(all(len(p["input_ids"]) == 16386 for p in prompts))
        problems = [i for p in prompts for i in p["example_indices"]]
        self.assertEqual(len(problems), 892)
        self.assertEqual(len(set(problems)), 892)

    def test_diagnostic_split_and_threshold_ties(self):
        x = np.array([[4, 2, 6, 1, 3, 1, 2]])
        np.testing.assert_array_equal(running_max(x, 3), [[4, 4, 6, 1, 3, 3, 2]])
        weights = np.array([0.1, 0.2, 0.2, 0.2, 0.5, 1], dtype=np.float32)
        self.assertEqual(int((weights < half_threshold(weights)).sum()), 4)
        self.assertEqual(half_threshold(np.ones(10, dtype=np.float32)), 1)

    def test_tile_skip_requires_every_head_in_a_group(self):
        # One of four heads gives the final partial tile a stronger score than the second tile.
        scores = np.zeros((1, 32, 257), dtype=np.float32)
        scores[:, :, 128:256] = -2
        scores[:, :, 256] = -4
        scores[:, ::4, 256] = -1
        running_tile, _, global_tile, _ = thresholds(scores)
        self.assertAlmostEqual(running_tile, np.exp(-1))
        self.assertAlmostEqual(global_tile, np.exp(-1))
        scores[:, :, 256] = -4
        self.assertAlmostEqual(thresholds(scores)[0], np.exp(-2))

    def test_scores_exclude_padding_and_heldout_excludes_pilot(self):
        rows = [
            {
                "valid_rows": 8,
                "per_example_rougeL": [10] * 8,
                "decode_seconds": 1,
                "decode_steps": 10,
                "end_to_end_seconds": 2,
                "valid_truncated": 0,
            },
            {
                "valid_rows": 2,
                "per_example_rougeL": [20, 40] + [99] * 6,
                "decode_seconds": 5,
                "decode_steps": 20,
                "end_to_end_seconds": 7,
                "valid_truncated": 1,
            },
        ]
        self.assertEqual(
            metrics.aggregate(rows),
            {
                "examples": 10,
                "rouge": 14,
                "heldout": 30,
                "seconds": 6,
                "steps": 30,
                "ms": 200,
                "total": 9,
                "truncated": 1,
            },
        )

    def test_paired_devices(self):
        with patch.object(govreport, "run_batch") as batch:
            govreport.run_full(ROOT, ["GPU-A", "GPU-B"], 1)
            self.assertCountEqual(
                [c.args[1:4] for c in batch.call_args_list],
                [
                    ("blasst", 0, "GPU-A"),
                    ("ours", 1, "GPU-B"),
                    ("dense_gpu0", 0, "GPU-A"),
                    ("dense_gpu1", 1, "GPU-B"),
                ],
            )
        with patch.object(govreport, "run_batch") as batch:
            govreport.run_full(ROOT, ["4"], 1)
            self.assertEqual(
                [c.args[1:4] for c in batch.call_args_list],
                [("blasst", 0, "4"), ("ours", 0, "4"), ("dense_gpu0", 0, "4")],
            )

    def test_failed_or_incomplete_batch_stops_run(self):
        for status in (0, 1):
            with (
                self.subTest(status=status),
                tempfile.TemporaryDirectory() as folder,
                patch(
                    "scripts.govreport.subprocess.run",
                    return_value=subprocess.CompletedProcess([], status),
                ) as worker,
            ):
                with self.assertRaisesRegex(RuntimeError, "worker.log"):
                    govreport.run_full(Path(folder), ["0"], 2)
                self.assertEqual(worker.call_count, 1)

    def test_fixed_thresholds_require_native_logits(self):
        stats = [1, 2]
        times = {"stats": stats, "median_ms": 1}
        timing = {arm: times for arm in ("blasst", "ours", "ours_with_front")}
        kernel = {"layers": [{"layer": i, "timing": timing, "matched_ctas": 8} for i in range(36)]}
        arm = {
            "per_layer": [{"layer": i, "stats": stats} for i in range(36)],
            "samples_ms": [1],
            "error_vs_dense": {"relative_l2": 0.2},
        }
        model = {"arms": {"blasst": arm, "ours": arm}, "fixed_thresholds": "thresholds.json"}
        with self.assertRaisesRegex(KeyError, "native_dense_errors"):
            metrics.matched(kernel, model)
        model["native_dense_errors"] = {name: {"relative_l2": 0.1} for name in model["arms"]}
        self.assertEqual(metrics.matched(kernel, model)["blasst"]["error"], 0.1)
        model["fixed_thresholds"] = None
        self.assertEqual(metrics.matched(kernel, model)["blasst"]["error"], 0.2)

    def test_no_archived_fields_in_new_measurement(self):
        raw = {
            "phase": "decode",
            "batch": 2,
            "kv_len": 300,
            "stats": [1, 3],
            "timing": {"original_default": {"median_ms": 5}, "blasst_sparse": {"median_ms": 2}},
        }
        text = metrics.tables({"source": "Unit test", "table1": metrics.microbenchmark([raw])})
        self.assertIn("2.5000× | — | —", text)
        self.assertNotIn("Table 2", text)
        self.assertNotIn("5090", text)

    def test_output_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            result = subprocess.run(
                [sys.executable, ROOT / "reproduce.py", "figures", "--output", folder],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("already exists", result.stderr)
            self.assertEqual(list(Path(folder).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
