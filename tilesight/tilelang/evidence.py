"""Offline S5000 model, online TileOp session and MCU evidence.

The collector counts issue cycles, the model estimates completion, and MCU
observes a whole launch. Keep all three scopes distinct even after joining.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import re

from . import mcu, mcu_joint
from .api import profile_source_file
from .diagnose import _deviation
from .report import write_bundle


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_mcu(log, manifest):
    """Require the ordered uninstrumented kernel identities, including batch peers."""
    keys = [mcu.Kernel(k["symbol"], tuple(k["grid"]), tuple(k["block"]), k["source_sha256"])
            for k in _read(manifest)]
    return mcu.read_capture(log, keys)


def _pairs(folder, rows):
    base = _read(folder / "baseline_manifest.json")
    plan = _read(folder / "instrumentation_plan.json")
    lineage = _read(folder / "compiler_lineage.json")
    _require(base["kernel_id"] == folder.name and
             base["primfunc_sha256"] == plan["baseline_primfunc_sha256"] == lineage["baseline_primfunc_sha256"]
             and plan["plan_sha256"] == lineage["plan_sha256"]
             and plan["launch_context"] == base["launch_context"], "inconsistent baseline or lineage")
    slots = {s["slot"]: s for s in plan["slot_layout"]}
    _require(slots and len(slots) == len(plan["slot_layout"]), "invalid slot layout")
    launches = {}
    for r in rows:
        key = tuple(r[k] for k in ("process_id", "device_id", "stream_id", "launch_index", "generation"))
        launch = launches.setdefault(key, {})
        slot = r["slot"]
        _require(r["valid"] is True and r["schema"] == "online-tile-trace-v1"
                 and r["plan_sha256"] == plan["plan_sha256"] and slot in slots and slot not in launch
                 and all(r[k] == v for k, v in slots[slot].items())
                 and r["tileop"]["op_id"] == r["op_id"] and r["tileop"]["kind"] == r["source_kind"]
                 and len(r["block"]) == 3
                 and all(type(v) is int and 0 <= v < base["launch_context"]["block_axes"]["blockIdx." + a]
                         for a, v in zip("xyz", r["block"]))
                 and type(r["clock_cycles"]) is int and r["clock_cycles"] >= 0, "invalid or duplicate trace slot")
        launch[slot] = r
    for launch in launches.values():
        _require(launch.keys() == slots.keys(), "incomplete launch")
        pending = {}
        for slot in sorted(launch):
            r = launch[slot]
            key = (r["op_id"], tuple(r["block"]), r["lowered_instance_index"])
            if r["boundary"] == "begin":
                _require(key not in pending, "ambiguous begin")
                pending[key] = r
                continue
            begin = pending.pop(key, None)
            _require(begin and r["boundary"] == "end" and r["tileop"] == begin["tileop"]
                     and r["interval_semantics"] == "lane0_issue_boundary_envelope"
                     and type(r["interval_cycles"]) is int
                     and r["interval_cycles"] == r["clock_cycles"] - begin["clock_cycles"] >= 0,
                     "unmatched or invalid issue interval")
            context = base["launch_context"]
            yield dict(kernel_id=folder.name, source_sha256=base["kernel_source_sha256"],
                       grid=[context["block_axes"]["blockIdx." + axis] for axis in "xyz"],
                       block_dims=[context["thread_axes"]["threadIdx." + axis] for axis in "xyz"],
                       issue_cycles=r["interval_cycles"], begin_cycles=begin["clock_cycles"],
                       **{k: r[k] for k in ("plan_sha256", "op_id", "process_id", "launch_index", "generation",
                                            "device_id", "stream_id", "block", "lowered_instance_index",
                                            "source_kind", "tileop", "interval_semantics")})
        _require(not pending, "missing interval end")


def read_tiles(session):
    root = Path(session)
    check = _read(root / "session_validation.json")
    _require(check["status"] == "complete" and check["independent_audit"] == "pass"
             and check["application_correctness_status"] == "pass" and check["audit_violation_count"] == 0,
             "session has not passed audit and correctness")
    groups = {}
    with (root / "trace_enriched.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            kid = row["kernel_id"]
            _require(re.fullmatch(r"kernel_[0-9a-f]+", kid), "invalid kernel id")
            groups.setdefault(kid, []).append(row)
    _require(groups and sum(map(len, groups.values())) == check["trace_record_count"], "trace count mismatch")
    return [event for kid, rows in groups.items() for event in _pairs(root / "kernels" / kid, rows)]


def _match(event, payload, kernel, review):
    """Only accept unique straight-line GEMM/reduce with matching input and output geometry."""
    dims = (tuple(event["grid"]), tuple(event["block_dims"]))
    if dims != (kernel.grid, kernel.block):
        return {"association": "geometry_mismatch"}
    same = event["source_sha256"] == kernel.source_sha256
    if not same:
        if not review or (review["model_sha256"], review["capture_sha256"], review["plan_sha256"]) != (
                kernel.source_sha256, event["source_sha256"], event["plan_sha256"]):
            return {"association": "source_mismatch"}
    op = event["tileop"]
    if op["kind"] not in ("gemm", "reduce") or op["loop_context"] or op["condition_context"]:
        return {"association": "unsupported_pattern"}
    program = payload["program"]
    buffers = {**program["tensors"], **program["buffers"]}
    names = [b["buffer"] for b in op["writes"]]
    reads = [b["buffer"] for b in op["reads"] if b["buffer"] not in names]
    if any(list(map(str, buffers.get(b["buffer"], {}).get("shape", ()))) != list(map(str, b["shape"]))
           for b in op["reads"] + op["writes"]):
        return {"association": "buffer_mismatch"}
    paths = {x["op"] for x in program["items"] if x.get("kind") == op["kind"]
             and x["inputs"] == reads and [x["output"]] == names}
    matches = [x for x in payload["ops"] if x["path"].rsplit("/", 1)[-1] in paths]
    if len(matches) != 1:
        return {"association": "ambiguous_or_missing"}
    path = matches[0]["path"]
    if not same and review["paths"].get(event["op_id"]) != path:
        return {"association": "unreviewed_path"}
    return dict(association="same_build" if same else "reviewed_cross_build",
                path=path, completion_estimate_s=matches[0]["latency_s"])


def summarize_tiles(events):
    """Group issue windows without adding overlapping intervals or mixing launches."""
    groups = defaultdict(list)
    for event in events:
        key = (event["kernel_id"], event["plan_sha256"], event["process_id"], event["device_id"],
               event["stream_id"], event["launch_index"], event["generation"], event["op_id"])
        groups[key].append(event)
    result = []
    for key, rows in groups.items():
        by_block = defaultdict(list)
        for event in rows:
            by_block[tuple(event["block"])].append(event["issue_cycles"])
        result.append(dict(kernel_id=key[0], plan_sha256=key[1], process_id=key[2], device_id=key[3],
                           stream_id=key[4], launch_index=key[5], generation=key[6], op_id=key[7],
                           source_kind=rows[0]["source_kind"], observed_blocks=len(by_block),
                           grid_blocks=math.prod(rows[0]["grid"]), intervals=len(rows),
                           blocks=[dict(block=block, count=len(values), min_cycles=min(values),
                                        max_cycles=max(values), mean_cycles=sum(values)/len(values))
                                   for block, values in sorted(by_block.items())]))
    return result


def compare_time(report, timing):
    """Attach an independently measured MUPTI receipt only after both predictions."""
    meta = timing["meta"]
    measured = timing["us"]
    _require(json.loads(json.dumps(report["kernel"])) == json.loads(json.dumps(timing["kernel"]))
             and timing["status"] == "ok" and meta["timing"] == "mupti"
             and meta["drop_counter_proven_live"] is True and meta["dropped_records"] == 0
             and meta["all_iterations_attributed"] is True and type(measured) in (float, int)
             and math.isfinite(measured) and measured > 0, "unmatched or unreliable timing")
    estimates = {"static": report["static_us"]}
    if "mcu" in report:
        estimates[report["mcu"]["step"]] = report["mcu"]["joint_us"]
    report["comparison"] = dict(measured_us=measured, meta=meta, case=timing.get("case"),
                                ape_pct={k: abs(x / measured - 1) * 100 for k, x in estimates.items()})
    observation = dict(kernel_time_s=measured * 1e-6, association={"status": "matched"},
                       steps=[], adopted=[])
    report["diagnoses"] = [_deviation(observation, report["static_us"] * 1e-6)
                           if d["kind"] == "model_deviation" else d for d in report["diagnoses"]]


def build_report(profile=None, *, observations=(), tiles=(), review=None, timing=None, step="C0"):
    _require(profile is not None or observations or tiles, "missing evidence")
    if step != "C0":
        _require(profile is not None and observations and step == "J-D-sustained",
                 "J-D-sustained requires a model and MCU capture")
    mode = "capture" if profile is None else "joint" if observations or tiles or timing is not None else "model"
    report = dict(schema="tilesight-s5000-evidence/v1", mode=mode, tiles=[],
                  scopes=dict(counters="kernel", issue_cycles="lane0 issue envelope",
                              completion_estimate_s="modeled completion, not comparable to issue cycles"))
    if profile is not None:
        kernel = mcu_joint.kernel_identity(profile)
        payload = profile.payload()
        report.update(kernel=asdict(kernel), static_us=profile.predicted_s * 1e6,
                      diagnoses=payload["diagnoses"], index=[x["path"] for x in payload["ops"]])
    if observations:
        if profile is None:
            report["mcu"] = [asdict(x) for x in observations]
        else:
            matched = [x for x in observations if x.kernel == kernel]
            _require(len(matched) == 1, "expected exactly one matching MCU submission")
            report["mcu"] = dict(**asdict(matched[0]), step=step,
                                 joint_us=mcu_joint.predict_us(profile, matched[0], step=step))
    if timing is not None:
        _require(profile is not None, "timing comparison requires a model")
        compare_time(report, timing)
    for event in tiles:
        item = {k: v for k, v in event.items() if k != "tileop"}
        if profile is not None:
            item.update(_match(event, payload, kernel, review))
        report["tiles"].append(item)
    report["tile_summary"] = summarize_tiles(report["tiles"])
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", metavar="FILE:FUNCTION")
    parser.add_argument("--factory-args", default="{}")
    parser.add_argument("--tiles", type=Path, help="audited online collector session")
    parser.add_argument("--review", type=Path, help="explicit cross-build mapping")
    parser.add_argument("--step", choices=("C0", "J-D-sustained"), default="C0")
    parser.add_argument("--timing", type=Path, help="independent MUPTI receipt with matching kernel identity")
    parser.add_argument("--mcu-log", type=Path)
    parser.add_argument("--manifest", type=Path, help="ordered MCU kernel identities")
    parser.add_argument("--out", required=True, type=Path, help="new output directory")
    a = parser.parse_args(argv)
    if bool(a.mcu_log) != bool(a.manifest) or (a.review and not (a.tiles and a.model)):
        parser.error("pair --mcu-log with --manifest; --review needs --model and --tiles")
    if a.out.exists():
        parser.error("use a fresh output directory")
    try:
        profile = None
        if a.model:
            file, function = a.model.rsplit(":", 1)
            profile = profile_source_file(file, function, factory_args=json.loads(a.factory_args),
                                          target_arch="mp_31", arch="S5000")
            _require(profile.status == "complete", str(profile.refusal))
        result = build_report(profile, step=a.step, timing=_read(a.timing) if a.timing else None,
                              observations=read_mcu(a.mcu_log, a.manifest) if a.mcu_log else (),
                              tiles=read_tiles(a.tiles) if a.tiles else (), review=_read(a.review) if a.review else None)
        if profile is not None:
            result["source_file_sha256"] = hashlib.sha256(Path(file).read_bytes()).hexdigest()
        content = json.dumps(result, indent=2, allow_nan=False)
    except (KeyError, ValueError, TypeError, OSError) as error:
        parser.error(str(error))
    a.out.mkdir(parents=True)
    if profile is not None:
        write_bundle(profile, a.out)
    (a.out / "evidence.json").write_text(content + "\n", encoding="utf-8")
    if profile is not None and any("path" not in row for row in result["tiles"]):
        print("Partial match: inspect association in evidence.json")
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
