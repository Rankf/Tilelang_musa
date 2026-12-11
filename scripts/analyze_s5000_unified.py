"""Analyze a TileLang-MUSA kernel on CPU using the pinned S5000 TileSight frontend."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
import shutil
from pathlib import Path
import sys
import tempfile
from typing import Any, Sequence

from scripts.tilesight_checkout import TILESIGHT_COMMIT, bind_tilesight


_ROOT_ENV = "MUSA_TILESIGHT_ROOT"


def _entry(value: str) -> tuple[str, str]:
    file, separator, function = value.rpartition(":")
    if not separator or not file or not function:
        raise ValueError("entry must be FILE:FUNCTION")
    return file, function


@dataclass
class _Report:
    profile: Any

    @property
    def result(self):
        return self.profile.result

    def payload(self) -> dict[str, Any]:
        return {**self.profile.payload(), "tilesight_commit": TILESIGHT_COMMIT}


def _profile(entry: Any, tilesight_root: str | Path | None, **options: Any) -> _Report:
    source = _entry(entry) if isinstance(entry, str) else None
    root = tilesight_root or os.environ.get(_ROOT_ENV)
    if not root:
        raise ValueError(f"Set --tilesight-root or {_ROOT_ENV} to the pinned TileSight checkout")
    bind_tilesight(root)
    from tilesight.tilelang import profile_primfunc, profile_source_file

    if source is not None:
        return _Report(profile_source_file(*source, **options))
    return _Report(profile_primfunc(entry, **options))


def analyze_s5000_unified(
    entry: Any,
    *,
    tilesight_root: str | Path | None = None,
    target_arch: str = "mp_31",
    arch: str = "S5000",
    arch_profile: str = "set_to_microbench",
    use_mcc: bool | None = None,
    **options: Any,
) -> dict[str, Any]:
    """Profile a PrimFunc or FILE:FUNCTION and return its structured report.

    Additional keyword options are forwarded to the matching TileSight API.
    """
    return _profile(entry, tilesight_root, target_arch=target_arch, arch=arch,
                    arch_profile=arch_profile, use_mcc=use_mcc, **options).payload()


def _json_object(value: str | None) -> dict[str, Any] | None:
    if value is None:
        return None

    def finite_float(token: str) -> float:
        number = float(token)
        if not math.isfinite(number):
            raise ValueError(f"non-finite JSON number {token}")
        return number

    source = Path(value[1:]).expanduser().read_text(encoding="utf-8") if value.startswith("@") else value
    result = json.loads(source, parse_float=finite_float, parse_constant=finite_float)
    if not isinstance(result, dict):
        raise ValueError("expected a JSON object")
    return result


def _publish_bundle(report: _Report, destination: Path) -> None:
    from tilesight.tilelang.report import write_bundle

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as folder:
        staged = Path(folder) / "bundle"
        write_bundle(report, staged)
        destination.mkdir(exist_ok=True)
        tables = destination / "tables"
        if tables.is_symlink() or tables.is_file():
            tables.unlink()
        elif tables.is_dir():
            shutil.rmtree(tables)
        trace = "trace.perfetto.json"
        if not (staged / trace).exists():
            (destination / trace).unlink(missing_ok=True)
        for artifact in staged.iterdir():
            artifact.replace(destination / artifact.name)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entry", metavar="FILE:FUNCTION")
    parser.add_argument("--tilesight-root", type=Path, help=f"pinned checkout (default: {_ROOT_ENV})")
    parser.add_argument("--target", default="mp_31")
    parser.add_argument("--arch", default="S5000")
    parser.add_argument("--arch-profile", default="set_to_microbench")
    parser.add_argument("--no-mcc", action="store_true")
    for option in ("factory-args", "specialization", "pass-configs", "bindings"):
        parser.add_argument(f"--{option}", metavar="JSON|@FILE")
    parser.add_argument("--prim-func", help="PrimFunc name for an IRModule with multiple functions")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report-dir", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    output = None
    try:
        target = args.output.expanduser().resolve()
        if target.exists() and (not args.overwrite or not target.is_file()):
            raise ValueError("--output already exists (use --overwrite to replace a file)")
        bundle = args.report_dir.expanduser().resolve() if args.report_dir else None
        if bundle is not None and (bundle == target or bundle in target.parents or target in bundle.parents):
            raise ValueError("--output and --report-dir must be separate")
        output = target
        if bundle is not None and bundle.exists():
            if not bundle.is_dir() or (not args.overwrite and any(bundle.iterdir())):
                raise ValueError("--report-dir must be empty (or use --overwrite with a directory)")
        report = _profile(
            args.entry, args.tilesight_root, target_arch=args.target, arch=args.arch,
            arch_profile=args.arch_profile, use_mcc=False if args.no_mcc else None,
            factory_args=_json_object(args.factory_args), specialization=_json_object(args.specialization),
            pass_configs=_json_object(args.pass_configs), bindings=_json_object(args.bindings),
            prim_func_name=args.prim_func,
        )
        from tilesight.tilelang.report import write_json

        write_json(report, output)
        if bundle is not None:
            _publish_bundle(report, bundle)
    except Exception as error:
        payload = {"status": "failed", "required_tilesight_commit": TILESIGHT_COMMIT,
                   "error": {"type": type(error).__name__, "message": str(error)}}
        if output is not None:
            try:
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            except OSError as output_error:
                print(f"could not write failure report: {output_error}", file=sys.stderr)
        print(f"failed: {error}", file=sys.stderr)
        return 2
    if report.profile.status != "complete":
        code, message = (report.profile.refusal[key] for key in ("code", "message"))
        print(f"refused: {code}: {message}", file=sys.stderr)
        return 3
    print(f"{report.profile.capture.device.symbol}: {report.profile.predicted_s * 1e6:.2f} us")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
