"""CPU integration tests for the pinned MP31 TileSight frontend."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts import tilesight_checkout
from scripts.tilesight_checkout import TILESIGHT_COMMIT


REPO = Path(__file__).resolve().parents[1]
KERNELS = '''
from tilelang import language as T

def build_add(n=4096):
    @T.prim_func
    def add(A: T.Tensor((n,), "float32"), B: T.Tensor((n,), "float32")):
        with T.Kernel(n // 128, threads=128) as bx:
            for i in T.Parallel(128):
                B[bx * 128 + i] = A[bx * 128 + i] + 1
    return add

@T.prim_func
def gemm(A: T.Tensor((64, 64), "float16"), B: T.Tensor((64, 64), "float16"),
         C: T.Tensor((64, 64), "float32")):
    with T.Kernel(1, threads=128):
        lhs = T.alloc_shared((64, 64), "float16")
        rhs = T.alloc_shared((64, 64), "float16")
        acc = T.alloc_fragment((64, 64), "float32")
        T.copy(A, lhs)
        T.copy(B, rhs)
        T.clear(acc)
        T.gemm(lhs, rhs, acc)
        T.copy(acc, C)
'''


class UnifiedEntryTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.folder = Path(work.name)
        self.legacy = self.folder / "other"
        (self.legacy / "tilesight").mkdir(parents=True)
        (self.legacy / "tilesight" / "__init__.py").touch()
        self.source = self.folder / "kernels.py"
        self.source.write_text(KERNELS, encoding="utf-8")
        self.output = self.folder / "report.json"
        self.env = os.environ.copy()
        self.env.pop("MUSA_TILESIGHT_ROOT", None)
        self.root = str(REPO / "TileSight")

    def invoke(self, entry, *options, root=True):
        args = [sys.executable, "-m", "scripts.analyze", entry,
                "--output", str(self.output)]
        if root:
            args.extend(("--tilesight-root", self.root))
        return subprocess.run([*args, *options], cwd=REPO, env=self.env,
                              capture_output=True, text=True, check=False)

    def cli(self, entry, *options, code=0, root=True):
        result = self.invoke(entry, *options, root=root)
        self.assertEqual(result.returncode, code, result.stdout + result.stderr)
        return json.loads(self.output.read_text(encoding="utf-8"))

    def assert_complete(self, payload, use_mcc):
        self.assertEqual(payload["status"], "complete")
        self.assertEqual(payload["tilesight_commit"], TILESIGHT_COMMIT)
        self.assertEqual(payload["identity"]["target_arch"], "mp_31")
        self.assertEqual(payload["identity"]["arch"], "S5000")
        self.assertGreater(payload["estimate"]["predicted_s"], 0)
        self.assertGreater(payload["estimate"]["kernel_body_s"], 0)
        self.assertGreater(payload["residency"]["hardware_limits"]["thread_limit"], 0)
        self.assertTrue(payload["diagnoses"])
        self.assertNotIn("compiler_refusal", payload)
        if use_mcc:
            self.assertGreater(payload["compiler_facts"]["registers_per_thread"], 0)
        else:
            self.assertNotIn("compiler_facts", payload)

    def test_elementwise_offline_mcc(self):
        self.assert_complete(self.cli(f"{self.source}:build_add"), True)

    def test_elementwise_tir_only_accepts_json_flags_and_writes_bundle(self):
        binding = self.folder / "bindings.json"
        binding.write_text("{}", encoding="utf-8")
        bundle = self.folder / "bundle"
        payload = self.cli(f"{self.source}:build_add", "--no-mcc", "--factory-args", '{"n":2048}',
                           "--pass-configs", "{}", "--bindings", f"@{binding}",
                           "--report-dir", str(bundle))
        self.assert_complete(payload, False)
        self.assertEqual(payload["launch"]["device_grid"], [16, 1, 1])
        self.assertEqual(json.loads((bundle / "report.json").read_text()), payload)
        self.assertTrue((bundle / "report.html").is_file())

    def test_gemm_offline_mcc(self):
        payload = self.cli(f"{self.source}:gemm")
        self.assert_complete(payload, True)
        self.assertIn("mma", payload["launch"]["mechanisms"])

    def test_gemm_tir_only_via_environment_with_legacy_on_import_path(self):
        self.env["MUSA_TILESIGHT_ROOT"] = self.root
        self.env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(self.legacy), self.env.get("PYTHONPATH")]))
        self.assert_complete(self.cli(f"{self.source}:gemm", "--no-mcc", root=False), False)

    def test_mismatched_architecture_refuses_before_source_import(self):
        payload = self.cli("missing.py:kernel", "--arch", "H200_SXM", code=3)
        self.assertEqual(payload["status"], "refused")
        self.assertEqual(payload["refusal"]["code"], "TARGET_ARCH_MISMATCH")
        self.assertEqual(payload["tilesight_commit"], TILESIGHT_COMMIT)

    def test_bundled_checkout_is_the_default(self):
        self.assert_complete(self.cli(f"{self.source}:build_add", "--no-mcc", root=False), False)

    def test_bundled_package_integrity(self):
        top = REPO.resolve()
        with patch.object(subprocess, "check_output", side_effect=[f"{top}\n{'0'*40}\n", ""]):
            with self.assertRaisesRegex(ValueError, "pinned source tree"):
                tilesight_checkout.bind_tilesight(self.root)
        with patch.object(subprocess, "check_output", side_effect=[
                f"{top}\n{tilesight_checkout.PACKAGE_TREE}\n", " M TileSight/tilesight/__init__.py"]):
            with self.assertRaisesRegex(ValueError, "clean"):
                tilesight_checkout.bind_tilesight(self.root)

    def test_bad_entry_is_an_error(self):
        payload = self.cli("missing_separator", root=False, code=2)
        self.assertEqual(payload["status"], "failed")
        self.assertIn("FILE:FUNCTION", payload["error"]["message"])

    def test_missing_symbol_preserves_upstream_refusal(self):
        payload = self.cli(f"{self.source}:absent", code=3)
        self.assertEqual(payload["refusal"]["code"], "ENTRY_SYMBOL_NOT_FOUND")

    def test_python_helper_can_profile_a_primfunc(self):
        command = '''
import importlib.util, json, sys
from pathlib import Path
from scripts.analyze import analyze_s5000_unified
spec = importlib.util.spec_from_file_location("synthetic_s5000_kernel", sys.argv[1])
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
report = analyze_s5000_unified(module.gemm, tilesight_root=sys.argv[2], use_mcc=False)
import tilesight
assert Path(tilesight.__file__).resolve().is_relative_to(Path(sys.argv[2]).resolve())
from scripts.tilesight_checkout import bind_tilesight
assert bind_tilesight(sys.argv[2]) == report["tilesight_commit"]
Path(sys.argv[3]).write_text(json.dumps(report, default=str), encoding="utf-8")
'''
        result = subprocess.run([sys.executable, "-c", command, str(self.source), self.root, str(self.output)],
                                cwd=REPO, env=self.env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assert_complete(json.loads(self.output.read_text(encoding="utf-8")), False)

    def test_loaded_legacy_package_is_preserved(self):
        command = '''
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import tilesight as legacy
assert Path(legacy.__file__).resolve().is_relative_to(Path(sys.argv[1]).resolve())
from scripts.analyze import analyze_s5000_unified
try:
    analyze_s5000_unified("missing.py:kernel", tilesight_root=sys.argv[2])
except ValueError as error:
    assert "already loaded" in str(error)
else:
    raise AssertionError("Expected a package conflict")
assert sys.modules["tilesight"] is legacy
'''
        result = subprocess.run([sys.executable, "-c", command, str(self.legacy), self.root],
                                cwd=REPO, env=self.env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


    def test_same_path_preload_requires_verified_binding(self):
        command = '''
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import tilesight
from scripts.tilesight_checkout import bind_tilesight
assert Path(tilesight.__file__).resolve().is_relative_to(Path(sys.argv[1]).resolve())
try:
    bind_tilesight(sys.argv[1])
except ValueError as error:
    assert "fresh process" in str(error), error
else:
    raise AssertionError("An unverified same-path preload was accepted")
assert sys.modules["tilesight"] is tilesight
'''
        result = subprocess.run([sys.executable, "-c", command, self.root],
                                cwd=REPO, env=self.env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_refused_overwrite_removes_previous_bundle_artifacts(self):
        bundle = self.folder / "bundle"
        self.assert_complete(self.cli(f"{self.source}:build_add", "--no-mcc",
                                      "--report-dir", str(bundle)), False)
        self.assertTrue((bundle / "trace.perfetto.json").is_file())
        self.assertTrue((bundle / "tables" / "ops.csv").is_file())
        unrelated = bundle / "notes.txt"
        unrelated.write_text("Keep this file", encoding="utf-8")
        payload = self.cli(f"{self.source}:absent", "--overwrite",
                           "--report-dir", str(bundle), code=3)
        self.assertEqual(json.loads((bundle / "report.json").read_text()), payload)
        self.assertFalse((bundle / "trace.perfetto.json").exists())
        self.assertEqual([p.name for p in (bundle / "tables").glob("*.csv")], ["diagnoses.csv"])
        self.assertEqual(unrelated.read_text(encoding="utf-8"), "Keep this file")

    def fake_checkout(self, nested=False):
        checkout = self.folder / "checkout"
        checkout.mkdir()
        root = checkout / "nested" if nested else checkout
        api = root / "tilesight" / "tilelang" / "api.py"
        api.parent.mkdir(parents=True)
        api.write_text("raise RuntimeError('must not import this')\n", encoding="utf-8")
        git = ["git", "-C", str(checkout)]
        for args in (("init", "-q"), ("add", "."),
                     ("-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                      "commit", "-qm", "unverified test checkout")):
            subprocess.run([*git, *args], check=True, capture_output=True)
        return root

    def test_checkout_revision_policy(self):
        root = self.folder.resolve()
        for source in ("tilelang/api.py", "modeling/program/sampling.py"):
            path = root / "tilesight" / source
            path.parent.mkdir(parents=True)
            path.touch()
        self.assertEqual(TILESIGHT_COMMIT, "a56c6f3ebf93cd9e199339c22402d47e10c9fbed")
        with patch.object(sys, "path", sys.path.copy()), patch.object(tilesight_checkout, "_bound_checkout", None):
            for revision in (TILESIGHT_COMMIT, "9739de616aef2b4a9f93851195ae6b128492bf07", "37a57b4315ae56169097459589340bd9a6b8652d",
                             "6e8db90ff51e344d97273f318bbecc47f49f6235", "0" * 40):
                for sampling in (False, True):
                    with self.subTest(revision=revision, sampling=sampling), patch.object(
                        subprocess, "check_output", side_effect=[f"{root}\n{revision}\n", ""]
                    ):
                        if revision == TILESIGHT_COMMIT:
                            self.assertEqual(tilesight_checkout.bind_tilesight(root, sampling=sampling), revision)
                        else:
                            with self.assertRaisesRegex(ValueError, "Expected TileSight"):
                                tilesight_checkout.bind_tilesight(root, sampling=sampling)

    def test_wrong_commit_is_an_error(self):
        payload = self.cli("missing.py:kernel", "--tilesight-root", str(self.fake_checkout()), root=False, code=2)
        self.assertIn(f"Expected TileSight {TILESIGHT_COMMIT}", payload["error"]["message"])

    def test_nested_git_root_is_an_error(self):
        payload = self.cli("missing.py:kernel", "--tilesight-root", str(self.fake_checkout(nested=True)),
                           root=False, code=2)
        self.assertIn("Git checkout root", payload["error"]["message"])

    def test_malformed_or_non_object_json(self):
        for value, message in (("{", "Expecting"), ("[]", "JSON object")):
            with self.subTest(value=value):
                payload = self.cli("missing.py:kernel", "--factory-args", value,
                                   "--overwrite", root=False, code=2)
                self.assertIn(message, payload["error"]["message"])

    def test_non_finite_json_float_in_each_argument(self):
        pairs = (
            ("--factory-args", '{"n": 1e400}'),
            ("--specialization", '{"nested": [-1e400]}'),
            ("--pass-configs", '{"nan": NaN}'),
            ("--bindings", '{"nested": {"infinity": Infinity}}'),
        )
        for option, value in pairs:
            with self.subTest(option=option):
                payload = self.cli("missing.py:kernel", option, value, "--overwrite", root=False, code=2)
                self.assertIn("non-finite JSON number", payload["error"]["message"])

    def test_missing_json_file(self):
        path = self.folder / "missing.json"
        payload = self.cli("missing.py:kernel", "--bindings", f"@{path}", root=False, code=2)
        self.assertEqual(payload["error"]["type"], "FileNotFoundError")

    def test_invalid_output_or_report_path(self):
        invalid = "~tilesight_no_such_user_ef18/report.json"
        for option in ("--output", "--report-dir"):
            with self.subTest(option=option):
                result = self.invoke("missing.py:kernel", option, invalid, "--overwrite", root=False)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("failed:", result.stderr)
                self.assertNotIn("Traceback", result.stderr)
        self.output.write_text("keep", encoding="utf-8")
        result = self.invoke("missing.py:kernel", root=False)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(self.output.read_text(encoding="utf-8"), "keep")

        bad_bundle = self.folder / "bundle-file"
        bad_bundle.write_text("keep", encoding="utf-8")
        payload = self.cli("missing.py:kernel", "--report-dir", str(bad_bundle),
                           "--overwrite", root=False, code=2)
        self.assertIn("--report-dir", payload["error"]["message"])
        self.assertEqual(bad_bundle.read_text(encoding="utf-8"), "keep")


if __name__ == "__main__":
    unittest.main()
