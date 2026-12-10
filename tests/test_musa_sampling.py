"""Regression cases for the MP31 sampling dispatch and its CPU analysis entry point."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.analyze_musa_sampling import analyze_sampling_call
from scripts.sampling_dispatch import (
    ARCHITECTURE,
    KERNEL_SOURCE_COMMIT,
    resolve_sampling,
)

REPO = Path(__file__).resolve().parents[1]
DATA = json.loads(
    (REPO / "tests/fixtures/sampling/s5000_holdout.json").read_text(encoding="utf-8")
)
CASES = DATA["cases"]


def resolve_case(case):
    work = case["workload"]
    return resolve_sampling(
        work["operator"], work["batch"], work["vocab"], work["dtype"]
    )


def activity_for(case, dispatch):
    return {
        "schema_version": 1,
        "architecture": ARCHITECTURE,
        "kernel_source_commit": KERNEL_SOURCE_COMMIT,
        "workload": dispatch.workload_arguments(),
        "distribution": "normal",
        "k": case.get("k"),
        "p": case.get("p"),
        "scenario": case["scenario"],
    }


class SamplingDispatchTests(unittest.TestCase):
    def test_archive_launches_match_default_mp31_dispatch(self):
        self.assertEqual(DATA["kernel_source_commit"], KERNEL_SOURCE_COMMIT)
        self.assertEqual(len(CASES), 14)
        for case in CASES:
            with self.subTest(workload=case["workload"], k=case.get("k")):
                dispatch = resolve_case(case)
                launch = case["launch"]
                self.assertEqual(list(dispatch.grid), launch["grid"])
                self.assertEqual(list(dispatch.block), launch["block"])
                self.assertEqual(dispatch.kernel, launch["kernel"])
                self.assertEqual(dispatch.kernel_config, launch["config"])
                for name, value in case["workload"].items():
                    self.assertEqual(getattr(dispatch, name), value)

    def test_topk_slots_and_width_limit_follow_dtype(self):
        half = resolve_sampling("topk", 1, 128_256, "float16")
        single = resolve_sampling("topk", 1, 128_256, "float32")
        self.assertEqual((half.slots, single.slots), (16, 32))
        self.assertEqual((half.vector_elements, single.vector_elements), (1, 1))
        with self.assertRaisesRegex(ValueError, "single-CTA radix"):
            resolve_sampling("topk", 1, 153_600, "float32")

    def test_topp_split_grid_and_dtype_dependent_passes(self):
        float32 = resolve_sampling("topp", 1, 128_256, "float32")
        float16 = resolve_sampling("topp", 1, 128_256, "float16")
        bfloat16 = resolve_sampling("topp", 1, 128_256, "bfloat16")
        self.assertEqual(float32.block, (512, 1, 1))
        self.assertEqual(float32.parts, 60)
        self.assertEqual(float32.grid, (60, 1, 1))
        self.assertEqual(
            float32.kernel_config, {"reg_tiles": 1, "smem_tiles": 18, "pace": 8}
        )
        self.assertEqual((float32.passes, float16.passes, bfloat16.passes), (4, 3, 2))
        self.assertEqual(float32.grid_barriers, 9)
        self.assertEqual(float32.streamed_elements, 0)

    def test_non_aligned_vocabulary_uses_scalar_topp_io(self):
        work = resolve_sampling("topp", 72, 32_769, "float16")
        self.assertEqual(work.vector_elements, 1)
        self.assertEqual(work.parts, 1)
        self.assertEqual(work.passes, 3)
        self.assertEqual(work.grid_barriers, 0)

    def test_activity_bound_to_matched_call_and_compiler_features(self):
        case = next(c for c in CASES if c["workload"]["operator"] == "topk")
        dispatch = resolve_case(case)
        activity = activity_for(case, dispatch)
        activity["workload"]["vocab"] += 1
        with self.assertRaisesRegex(ValueError, "workload does not match"):
            analyze_sampling_call(
                dispatch, tilesight_root=Path("unused"), k=case["k"], activity=activity
            )
        activity = activity_for(case, dispatch)
        activity["scenario"] = dict(activity["scenario"])
        del activity["scenario"]["search_private_site_bytes"]
        with self.assertRaisesRegex(ValueError, "search_private_site_bytes"):
            analyze_sampling_call(
                dispatch, tilesight_root=Path("unused"), k=case["k"], activity=activity
            )


class SamplingAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.tilesight_root = os.environ.get("MUSA_SAMPLING_TILESIGHT_ROOT")
        if not self.tilesight_root:
            self.skipTest(
                "Set MUSA_SAMPLING_TILESIGHT_ROOT to the pinned TileSight checkout"
            )

    def run_cli(self, dispatch, extra=()):
        command = [
            sys.executable,
            "-m",
            "scripts.analyze_musa_sampling",
            dispatch.operator,
            "--batch",
            str(dispatch.batch),
            "--vocab",
            str(dispatch.vocab),
            "--dtype",
            dispatch.dtype,
            "--tilesight-root",
            self.tilesight_root,
            *extra,
        ]
        result = subprocess.run(
            command, cwd=REPO, capture_output=True, text=True, check=False
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_shape_only_uses_native_tail_schedule(self):
        dispatch = resolve_sampling("topk_topp", 72, 98_304, "float32")
        estimate = self.run_cli(dispatch)
        self.assertEqual(estimate["branch"], "conditional")
        self.assertEqual(estimate["calibration"], {"status": "activity_required"})
        self.assertEqual(
            (estimate["wave_capacity"], estimate["waves"], estimate["tail_work_units"]),
            (60, 2, 12),
        )
        full_wave = self.run_cli(
            dispatch, ("--tail-policy", "full_wave_costs", "--k", str(dispatch.vocab))
        )
        self.assertEqual(full_wave["branch"], "weighted_only")
        self.assertGreater(full_wave["logical_io_us"], estimate["logical_io_us"])

    def test_recomputes_frozen_baselines_and_holdout_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "activity.json"
            for case in CASES:
                with self.subTest(workload=case["workload"], k=case.get("k")):
                    dispatch = resolve_case(case)
                    manifest.write_text(
                        json.dumps(activity_for(case, dispatch)), encoding="utf-8"
                    )
                    args = ["--activity", str(manifest)]
                    for option in ("k", "p"):
                        if option in case:
                            args.extend((f"--{option}", str(case[option])))
                    actual = self.run_cli(dispatch, args)["calibration"]
                    self.assertEqual(actual["status"], "estimated")
                    self.assertAlmostEqual(
                        actual["analytical_us"], case["analytical_us"], places=7
                    )
                    self.assertAlmostEqual(
                        actual["predicted_us"], case["expected_us"], places=7
                    )
                    self.assertLess(
                        abs(actual["predicted_us"] / case["observed_us"] - 1), 0.20
                    )


if __name__ == "__main__":
    unittest.main()
