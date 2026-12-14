from dataclasses import replace
import sqlite3
from types import SimpleNamespace

import pytest

from tilesight.tilelang.mcu import Kernel, METRICS, parse_metrics, read_capture, read_sections
from tilesight.tilelang.mcu_joint import measured_work, predict_us
from tilesight.tilelang.s5000_chip import S5000InnerWork


KEY = Kernel("f", (4, 2, 1), (128, 1, 1), "a" * 64)
SECTION = """Section: Command line profiler metrics
ddr__read_bytes.sum bytes 1401600.000000
ddr__write_bytes.sum bytes 1401600.000000
l1__downstream_read_bytes.sum bytes 2451456.000000
l1__downstream_write_bytes.sum bytes 0.000000
l1__atomic_requests.sum request 0.000000
l2pu__sector_hit_rate.pct % 50.000000
mp__data_bank_conflicts_shared_mem.sum 0.000000
mp__inst_executed_op_shared_atom.sum 0.000000
"""


def test_mcu_units_optional_hit_and_integer_precision():
    assert parse_metrics(SECTION).l2_hit_pct == 50
    assert parse_metrics(SECTION.replace("l2pu__sector_hit_rate.pct % 50.000000", "")).l2_hit_pct is None
    values = parse_metrics(SECTION.replace("1401600", "9007199254740993"))
    assert values.ddr_read == 9007199254740993


@pytest.mark.parametrize("field", [
    "gpu__time_duration.max", "mp__cycles_active.max", "mp__cycles_elapsed.max",
    "device__mp_frequency", "ddr__bytes.sum.per_second", "family", "case", "symbol", METRICS[0],
])
def test_mcu_closed_schema(field):
    with pytest.raises(ValueError):
        parse_metrics(SECTION + field + " 1.0")


@pytest.mark.parametrize("bad", ["-1", "inf", "NaN", "0.5", "18446744073709551616"])
def test_mcu_invalid_counts(bad):
    with pytest.raises(ValueError):
        parse_metrics(SECTION.replace("1401600.000000", bad))


def test_mcu_bad_unit_range_or_missing():
    for faulty in (SECTION.replace("bytes ", "MB "), SECTION.replace("50.000000", "101"),
                   SECTION.rsplit("\n", 2)[0]):
        with pytest.raises(ValueError):
            parse_metrics(faulty)


@pytest.fixture
def capture(tmp_path):
    log = tmp_path / "sample.log"
    log.write_text(f"""==PROF== 'app' started, pid:80
BEGIN 2 {KEY.source_sha256}
==PROF== Profiling "1:0:f" - 0: Application replay pass 0
END 2
==PROF== 'app' exit, exit code(0)
==PROF== Capture finished.
  19 - f (4, 2, 1)x(128, 1, 1), Context 1, Stream 0, Device 0
{SECTION}""")
    db = sqlite3.connect(log.with_suffix(".mcu-rep"))
    db.executescript("""
        CREATE TABLE kernel_info(name,coId,submId,procId);
        INSERT INTO kernel_info VALUES('f',19,7,80);
        CREATE TABLE counter_datas(gpu_id,pass_id,pid);
        INSERT INTO counter_datas VALUES(0,0,80);
        CREATE TABLE profile_info(data);
        INSERT INTO profile_info VALUES(CAST('0000:ca:00.0' AS BLOB));
    """)
    db.close()
    return log


def test_mcu_capture(capture):
    assert read_capture(capture, [KEY])[0].counters == parse_metrics(SECTION)


@pytest.mark.parametrize("change", [dict(grid=(2, 4, 1)), dict(block=(64, 2, 1)),
                                    dict(symbol="g"), dict(source_sha256="b" * 64)])
def test_mcu_rejects_equal_products_and_other_sources(capture, change):
    expected = [replace(KEY, **change)]
    assert read_sections(capture, expected) == [None]
    with pytest.raises(ValueError, match="UNMATCHED"):
        read_capture(capture, expected)


@pytest.mark.parametrize("before,after", [("pass 0", "pass 1"), ("exit code(0)", "exit code(6)"),
                                           ("Capture finished.", "pfm counter overflow"),
                                           ("19 - f", "20 - f"), ("Device 0", "Device 1")])
def test_mcu_requires_complete_replay(capture, before, after):
    capture.write_text(capture.read_text().replace(before, after))
    with pytest.raises(ValueError):
        read_capture(capture, [KEY])


def test_mcu_replaces_visible_service_once():
    work = S5000InnerWork(11, 8, 6, 1, 2, 3, 0, 4)
    c = parse_metrics(SECTION)
    a = measured_work(work, c, ctas=60, step="J-A")
    b = measured_work(work, c, ctas=60, step="J-B")
    assert (a.body_us, a.ddr_us, a.l2_us, a.local_l2_us) == pytest.approx((9, 2, 6, 3))
    assert (b.body_us, b.ddr_us, b.l2_us, b.local_l2_us) == pytest.approx((5, 2, 1, 0))
    assert measured_work(work, replace(c, l2_hit_pct=0), ctas=60, step="J-C") == b
    assert work.body_us == 11


@pytest.mark.parametrize("pressure", ["bank_conflicts", "shared_atomics", "atomic_requests"])
def test_mcu_serial_service_is_a_bound(pressure):
    work = S5000InnerWork(4, 2, 2, 1, 0, 0, 0, 1)
    c = replace(parse_metrics(SECTION), **{pressure: 10000000})
    b = measured_work(work, c, ctas=60, step="J-B")
    result = measured_work(work, c, ctas=60, step="J-C")
    assert result.body_us > b.body_us
    assert replace(result, body_us=b.body_us) == b


def test_no_counter_static_passthrough():
    profile = SimpleNamespace(predicted_s=3.14159e-6)
    assert predict_us(profile) == profile.predicted_s * 1e6



def test_mcu_bad_pass_invalidates_launch(capture):
    assert read_sections(capture, [KEY])[0][METRICS[0]] == 1401600
    capture.write_text(capture.read_text().replace("1:0:f", "1:0:g"))
    assert read_sections(capture, [KEY]) == [None]


def test_joint_preserves_the_static_profile():
    pytest.importorskip("tilelang")
    from tilelang import language as T, tvm
    from tilesight.tilelang.api import profile_primfunc
    from tilesight.tilelang.mcu import Observation
    from tilesight.tilelang.mcu_joint import kernel_identity

    try:
        tvm.target.Target({"kind": "musa", "arch": "mp_31"})
    except (ValueError, RuntimeError):
        pytest.skip("TileLang-MUSA is required")

    @T.prim_func
    def add(A: T.Tensor((4096,), "float32"), B: T.Tensor((4096,), "float32")):
        with T.Kernel(32, threads=128) as bx:
            for i in T.Parallel(128):
                B[bx * 128 + i] = A[bx * 128 + i] + 1

    profile = profile_primfunc(add, target_arch="mp_31", arch="S5000", use_mcc=False)
    key = kernel_identity(profile)
    original = profile.predicted_s
    obs = Observation(key, parse_metrics(SECTION))
    for step in ("J-A", "J-B", "J-C", "J-D", "J-D-sustained", "C0", "C01", "B12C01"):
        assert predict_us(profile, obs, step=step) > 0
        assert profile.predicted_s == original
        assert predict_us(profile) == original * 1e6
    with pytest.raises(ValueError, match="UNMATCHED"):
        predict_us(profile, replace(obs, kernel=replace(key, grid=(1, 32, 1))))


def test_sustained_tensor_avoids_second_discount_but_keeps_scalar_efficiency():
    from tilesight.tilelang.s5000_chip import S5000ChipCalibration
    from tilesight.tilelang.mcu_joint import JointWork

    model = S5000ChipCalibration(compute_util_scale=0.5)
    w = S5000InnerWork(8, 1, 1, 8, 0, 0, 0, 1)
    assert JointWork(w).predict_us(model) == 16
    assert JointWork(w, 8, 1).predict_us(model) == 8
    assert JointWork(w, 8, 6).predict_us(model) == 12
