"""Compose verified S5000 observations with the same profile used for static output."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def _read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path else None


def joint_estimate(profile, observation, baseline_us, *, joint_work):
    """Select by resource demand alone. Timing receipts are not an input."""
    # build_report has validated the kernel, physical counters and zero-atomic
    # claims. Never replace its protected estimate for global atomic traffic.
    if observation.counters.atomic_requests:
        return "C0", baseline_us, "global_atomic_static"
    sustained = joint_work(profile, observation, step="J-D-sustained")
    cal = profile.chip_calibration
    if (sustained.sustained_tensor_us > 0
            and sustained.sustained_tensor_us >= sustained.other_compute_us / cal.compute_util_scale):
        return "J-D-sustained", sustained.predict_us(cal), "sustained_tensor_bound"
    return "C0", baseline_us, "standard_service"


def build(args, profile=None):
    from tilesight.tilelang import evidence, mcu_joint

    observations = evidence.read_mcu(args.mcu_log, args.manifest) if args.mcu_log else ()
    tiles = evidence.read_tiles(args.tiles) if args.tiles else ()
    # The evidence API validates all associations and preserves static_us.
    result = evidence.build_report(profile, observations=observations, tiles=tiles,
                                   review=_read(args.review))
    if profile is not None:
        file, _ = args.entry.rsplit(":", 1)
        result["source_file_sha256"] = hashlib.sha256(Path(file).read_bytes()).hexdigest()
        if observations:
            key = mcu_joint.kernel_identity(profile)
            matched, = (o for o in observations if o.kernel == key)
            step, estimate, reason = joint_estimate(
                profile, matched, result["mcu"]["joint_us"], joint_work=mcu_joint.joint_work
            )
            result["mcu"].update(step=step, joint_us=estimate, reason=reason)
        if args.timing:
            result["mode"] = "joint"
            evidence.compare_time(result, _read(args.timing))
    return result
