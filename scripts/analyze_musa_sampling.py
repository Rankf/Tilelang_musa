"""Analyze a default S5000 sampling dispatch using the pinned TileSight Program API."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any

from scripts.sampling_dispatch import (
    ARCHITECTURE,
    DTYPE_BYTES,
    KERNEL_NAMES,
    KERNEL_SOURCE_COMMIT,
    SM_COUNT,
    SamplingDispatch,
    resolve_sampling,
)

REPO = Path(__file__).resolve().parents[1]
TILESIGHT_COMMIT = "6e8db90ff51e344d97273f318bbecc47f49f6235"
CALIBRATION_TAIL_POLICY = "full_wave_costs"


def _bind_tilesight(root: Path) -> None:
    root = root.resolve()
    package = root / "tilesight"
    if not (package / "modeling" / "program" / "sampling_s5000.py").is_file():
        raise ValueError(
            "--tilesight-root must point to the pinned Rankf/TileSight checkout"
        )
    try:
        revision = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.PIPE,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise ValueError("Cannot verify the TileSight checkout with Git") from error
    if revision != TILESIGHT_COMMIT:
        raise ValueError(
            f"Expected Rankf/TileSight {TILESIGHT_COMMIT}, found {revision}"
        )
    status = subprocess.run(
        ["git", "-C", str(root), "diff", "--quiet", "HEAD", "--", "tilesight"],
        check=False,
    )
    if status.returncode != 0:
        raise ValueError("The pinned TileSight source must be clean")
    loaded = sys.modules.get("tilesight")
    if loaded is not None and Path(loaded.__file__).resolve().parent != package:
        raise ValueError(
            "Run sampling analysis in a process without the bundled legacy TileSight"
        )
    if loaded is None:
        sys.path[:0] = [str(root), str(REPO / "DeepStack-ae" / "src")]


def _validate_call(dispatch: SamplingDispatch, k: int | None, p: float | None) -> None:
    if k is not None and (type(k) is not int or not 1 <= k <= 2**31 - 1):
        raise ValueError("k must be a positive int32")
    if p is not None and (not math.isfinite(p) or not 0 <= p <= 1):
        raise ValueError("p must be finite and in [0, 1]")
    if dispatch.operator == "topk_topp" and p is not None and not 0 < p < 1:
        raise ValueError("The fused MUSA kernel requires p in (0, 1)")


def _activity_for(
    evidence: dict[str, Any], dispatch: SamplingDispatch, k: int | None, p: float | None
) -> dict[str, Any]:
    identity = {
        "schema_version": 1,
        "architecture": ARCHITECTURE,
        "kernel_source_commit": KERNEL_SOURCE_COMMIT,
        "workload": dispatch.workload_arguments(),
        "k": k,
        "p": p,
    }
    for name, expected in identity.items():
        if evidence.get(name) != expected:
            raise ValueError(
                f"Sampling activity {name} does not match the resolved call"
            )
    if (
        not isinstance(evidence.get("distribution"), str)
        or not evidence["distribution"].strip()
    ):
        raise ValueError("Sampling activity requires a distribution label")
    activity = evidence.get("scenario")
    if not isinstance(activity, dict):
        raise ValueError("Sampling activity requires a scenario object")
    required = set()
    if dispatch.operator == "topk":
        required.add("bypass_private_site_bytes")
        if k is not None and k < dispatch.vocab:
            required.update(
                (
                    "radix_rounds",
                    "padded_visits",
                    "radix_hot",
                    "search_private_site_bytes",
                )
            )
    elif dispatch.operator == "topp":
        required.add("weighted_updates")
    elif k is not None and k >= dispatch.vocab:
        required.update(("weighted_rounds", "weighted_updates", "weighted_hot"))
    if missing := sorted(required.difference(activity)):
        raise ValueError(
            f"Sampling scenario is missing activity fields: {', '.join(missing)}"
        )
    return activity


def analyze_sampling_call(
    dispatch: SamplingDispatch,
    *,
    tilesight_root: Path,
    k: int | None = None,
    p: float | None = None,
    activity: dict[str, Any] | None = None,
    tail_policy: str = "tail_active_sms",
) -> dict[str, Any]:
    """Price logical I/O and scheduling, adding a calibrated residual when bound."""
    _validate_call(dispatch, k, p)
    scenario = None if activity is None else _activity_for(activity, dispatch, k, p)
    _bind_tilesight(tilesight_root)

    from deepstack.mosaic.arch.s5000 import S5000
    import tilesight as ts
    from tilesight.modeling.program.sampling_s5000 import predict_s5000_sampling

    arch = S5000()
    if arch.sm_count != SM_COUNT:
        raise ValueError(
            "S5000 architecture profile and MP31 dispatch disagree on SM count"
        )
    work = ts.SamplingWorkload(**dispatch.workload_arguments())

    def native(policy: str):
        options = ts.Options(
            cache="none",
            missing_traffic_policy="assume_miss",
            kernel_launch_s=0,
            tail_policy=policy,
        )
        return ts.analyze_sampling(work, arch, k=k, options=options)

    analysis = native(tail_policy)
    launch = analysis.io.launches["mask"]
    report = {
        "architecture": ARCHITECTURE,
        "kernel_source_commit": KERNEL_SOURCE_COMMIT,
        "tilesight_commit": TILESIGHT_COMMIT,
        "workload": dispatch.workload_arguments(),
        "kernel": dispatch.kernel,
        "kernel_config": dispatch.kernel_config,
        "grid": list(dispatch.grid),
        "block": list(dispatch.block),
        "vector_elements": dispatch.vector_elements,
        "branch": analysis.branch,
        "logical_read_bytes_per_cta": analysis.logical_read_bytes_per_cta,
        "logical_write_bytes_per_cta": analysis.logical_write_bytes_per_cta,
        "physical_ctas": launch.physical_ctas,
        "wave_capacity": launch.slots,
        "waves": launch.waves,
        "tail_work_units": launch.tail_work_units,
        "tail_policy": tail_policy,
        "logical_io_us": launch.kernel_body_s * 1e6,
        "calibration": {"status": "activity_required"},
    }
    if scenario is not None:
        # The published residuals were fitted against the full-wave I/O policy.
        # Price that baseline separately if the caller requested native tail pricing.
        baseline = (
            launch
            if tail_policy == CALIBRATION_TAIL_POLICY
            else (native(CALIBRATION_TAIL_POLICY).io.launches["mask"])
        )
        prediction = predict_s5000_sampling(
            work,
            ts.SamplingScenario(**scenario),
            architecture=ARCHITECTURE,
            kernel_source_commit=KERNEL_SOURCE_COMMIT,
            analytical_us=baseline.kernel_body_s * 1e6,
            k=k,
            p=p,
            distribution=activity["distribution"],
        )
        report["calibration"] = {
            "status": "estimated",
            "distribution": activity["distribution"],
            "tail_policy": CALIBRATION_TAIL_POLICY,
            "analytical_us": prediction.analytical_us,
            "residual_us": prediction.residual_us,
            "predicted_us": prediction.predicted_us,
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operator", choices=KERNEL_NAMES)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--vocab", type=int, required=True)
    parser.add_argument("--dtype", choices=DTYPE_BYTES, required=True)
    parser.add_argument("--tilesight-root", type=Path, required=True)
    parser.add_argument("--residency", type=int, default=1, help="Resident CTAs per SM")
    parser.add_argument("--k", type=int, help="Uniform TopK threshold parameter")
    parser.add_argument("--p", type=float, help="Uniform TopP probability threshold")
    parser.add_argument("--activity", type=Path, help="Call-bound scenario JSON")
    parser.add_argument(
        "--tail-policy",
        choices=("tail_active_sms", "full_wave_costs"),
        default="tail_active_sms",
    )
    args = parser.parse_args()
    try:
        activity = (
            json.loads(args.activity.read_text(encoding="utf-8"))
            if args.activity
            else None
        )
        if activity is not None and not isinstance(activity, dict):
            raise ValueError("--activity expects a JSON object")
        dispatch = resolve_sampling(
            args.operator, args.batch, args.vocab, args.dtype, residency=args.residency
        )
        report = analyze_sampling_call(
            dispatch,
            tilesight_root=args.tilesight_root,
            k=args.k,
            p=args.p,
            activity=activity,
            tail_policy=args.tail_policy,
        )
    except (ValueError, TypeError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
