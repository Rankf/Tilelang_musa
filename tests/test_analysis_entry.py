"""Tests for the single MP31 entry and conservative MCU policy."""
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from scripts import _evidence, analyze


@pytest.mark.parametrize("options", [
    ["capture"], ["capture", "--timing", "wrong"],
    ["capture", "--tiles", "session", "--review", "review"],
    ["k.py:main", "--mcu-log", "run.log"],
    ["k.py:main", "--manifest", "manifest.json"],
    ["k.py:main", "--tiles", "session", "--output", "report.json"],
    ["k.py:main", "--out", "session", "--overwrite"],
])
def test_invalid_combinations(options):
    with pytest.raises(SystemExit) as err:
        analyze.main(options)
    assert err.value.code == 2


def test_preserve_directory(tmp_path):
    marker = tmp_path / "marker"
    marker.write_text("keep")
    assert analyze.main(["missing.py:main", "--out", str(tmp_path)]) == 2
    assert marker.read_text() == "keep"


def test_sampling_and_model_share_revision():
    from scripts.tilesight_checkout import TILESIGHT_COMMIT
    cmd = [sys.executable, "scripts/analyze.py", "topk_topp", "--batch", "72",
           "--vocab", "98304", "--dtype", "float32"]
    payload = json.loads(subprocess.check_output(cmd, cwd=Path(__file__).resolve().parents[1]))
    assert payload["tilesight_commit"] == TILESIGHT_COMMIT
    assert payload["logical_io_us"] == pytest.approx(35.3898)


@pytest.mark.parametrize("atomic,tensor,other,step", [
    (1, 90, 1, "C0"), (0, 0, 0, "C0"), (0, 10, 8, "C0"),
    (0, 90, 1, "J-D-sustained"),
])
def test_joint_policy(atomic, tensor, other, step):
    profile = NS(chip_calibration=NS(compute_util_scale=0.5))
    obs = NS(counters=NS(atomic_requests=atomic))
    work = NS(sustained_tensor_us=tensor, other_compute_us=other,
              predict_us=lambda cal: 7.0)
    price = Mock(return_value=work)
    method, value, _ = _evidence.joint_estimate(profile, obs, 13.0, joint_work=price)
    assert method == step
    assert value == (13.0 if step == "C0" else 7.0)
    if atomic:
        price.assert_not_called()
