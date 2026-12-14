import json
from pathlib import Path
from dataclasses import fields, replace

import pytest

from tilesight.tilelang import mcu
from tilesight.tilelang.service_phases import Phase, engines
from tilesight.tilelang.s5000_chip import DEFAULT_CALIBRATION, S5000InnerWork

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "s5000_work.jsonl"


def test_frozen_launch_order_and_identity():
    errors = []
    for row in map(json.loads, FIXTURE.read_text().splitlines()):
        stages = tuple(S5000InnerWork(**x) for x in row["features"])
        value = sum(DEFAULT_CALIBRATION.predict_us(x) for x in stages)
        errors.append(abs(value / row["default_us"] - 1))
    assert len(errors) == 321 and max(errors) <= 1e-12


def test_no_label_or_timing_channel():
    assert {f.name for f in fields(mcu.Physical)} == {
        "ddr_read", "ddr_write", "downstream_read", "downstream_write",
        "bank_conflicts", "atomic_requests", "shared_atomics"}
    assert not {"case", "family", "actual_us", "kernel", "symbol", "path", "name"} & {
        f.name for f in fields(Phase)}
    for bad in ["duration", "cycles", "label", "family", "case", "l2_hit_pct"]:
        with pytest.raises(TypeError):
            mcu.Physical(*([0] * 7), **{bad: 1})


def test_cross_pass_binding():
    key = mcu.Kernel("x", (1, 1, 1), (32, 1, 1), "0" * 64)
    identity = mcu.Binding(key, 0, "1" * 64, "2" * 64, "3" * 64)
    metric = mcu.METRICS[4]
    flow = {k: 1 for k in mcu.METRICS if k not in (metric, mcu.METRICS[5])}
    parts = [(identity, flow), (identity, {metric: 2})]
    assert mcu.join_passes(identity, parts).atomic_requests == 2
    for invalid in (parts[:1], parts + parts, parts + [(identity, {mcu.METRICS[5]: 3})]):
        with pytest.raises(ValueError):
            mcu.join_passes(identity, invalid)
    for field in fields(identity):
        new = {"kernel": replace(key, symbol="y"), "dynamic_shared": 128}.get(field.name, "4" * 64)
        wrong = replace(identity, **{field.name: new})
        with pytest.raises(ValueError):
            mcu.join_passes(identity, [parts[0], (wrong, {metric: 2})])


def site(**changes):
    return replace(Phase(0, (), "tir", "gemm", 0, "internal", "", 1, 32., 1., 60,
                         (("tensor", 10.), ("cuda", 5.), ("sfu", 2.)), 0.,
                         (0.,) * 6, (), 0., 0., False, False, "fp16", 1, -1, 0., 1.), **changes)


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
def test_fixed_schedule_crossing(dtype):
    from tilesight.arch.s5000 import S5000
    from tilesight.tilelang.service_phases import decouple
    from tilesight.tilelang.s5000_chip import S5000ChipCalibration
    work = S5000InnerWork(12, 2, 3, 10, 1, 0, .5, 4)
    cal = S5000ChipCalibration(compute_util_scale=.7, low_occupancy_latency_factor=3)
    # Tensor and calibrated scalar service intersect at 301.056.
    rates = [215.04, 300, 301.055999, 301.056001, 413.3, 430.07, 430.09, 431.0864, 431.09]
    values = []
    for rate in rates:
        arch = S5000().set_to_phase_experiment(rate)
        result = decouple(work, [site(tensor_dtype=dtype)], arch, .5, True)
        assert result.sustained_us == pytest.approx(10 * 215.04 / rate)
        values.append(cal.predict_us(result))
    assert all(y <= x for x, y in zip(values, values[1:]))
    assert values[0] > values[-1]
    assert values[-1] == pytest.approx(2 + 5 / .7)
    assert values[2] - values[3] < 1e-6


@pytest.mark.parametrize("dtype", ["fp8", "int8"])
def test_unmeasured_types_and_schedule_untouched(dtype):
    from tilesight.arch.s5000 import S5000
    from tilesight.tilelang.service_phases import decouple
    a = S5000().set_to_microbench()
    b = S5000().set_to_phase_experiment()
    assert a.fp8_tensor_flops == b.fp8_tensor_flops and a.int8_tensor_flops == b.int8_tensor_flops
    w = S5000InnerWork(12, 2, 3, 10, 1, 0, .5, 4)
    assert decouple(w, [site(tensor_dtype=dtype)], b, .5, False) is w
    assert not b.set_to_microbench().sustained_tensor_rates


def test_disjoint_mir_remainder():
    scalar = site(site=1, origin="mir_excess", ports_us=(("cuda", 3.),))
    assert engines([site(), scalar]) == engines([scalar, site()]) == dict(cuda=8., tensor=10., sfu=2.)


@pytest.mark.parametrize("axes,rank,slots", [
    ((-5, 2, 4, -3, 2), 2, 4), ((3, -4, 2, 2), 3, 5),
    ((-4, -3, 2, -4), 2, 7), ((2, 3, 4), 2, 4), ((-2, 3, -3, 2), 2, 2)])
def test_periodic_vs_explicit_wave(axes, rank, slots):
    import itertools
    from tilesight.modeling.program.cache_binding import mp31_window
    grid = list(itertools.product(*(range(abs(n)) for n in axes[:rank])))
    seen, misses, requests = set(), 0, 0
    for i in range(0, len(grid), slots):
        wave = set()
        for coord in grid[i:i + slots]:
            for inner in itertools.product(*(range(abs(n)) for n in axes[rank:])):
                identity = tuple(x for x, n in zip(coord + inner, axes) if n > 0)
                wave.add(identity)
                requests += 1
        misses += len(wave)
        seen.update(wave)
    assert mp31_window(axes, rank, slots, 32, 65536) == dict(
        requests=requests, first=len(seen), refetch=misses - len(seen), reused=requests - misses,
        l2_bytes=requests * 32, next_bytes=misses * 32)


def test_large_projection_capacity_and_sectors():
    from tilesight.modeling.program.cache_binding import mp31_window, mp31_sectors
    w = mp31_window((-128, 16, 256, 32, 128), 2, 60, 4, 60 << 20)
    assert w["requests"] == 2**31 and w["next_bytes"] < w["l2_bytes"]
    assert mp31_window((2, -8, 16), 1, 2, 32, 64) is None
    assert mp31_sectors([0, 0, 4, 28], 8) == (2, 2)
    assert mp31_sectors([None, None], 4) == (1, 4)


def test_cache_keeps_unknown_bypass_and_global_atomic():
    from tilesight.arch.s5000 import S5000
    from tilesight.tilelang.service_phases import cache_work
    w = S5000InnerWork(8, 7, 6, 3, 0, 0, 0, 1)
    a = site(route="tme", requests=(0, 0, 4096, 0, 0, 0))
    r = site(site=1, route="rmw", atomic_space="global", count=8, slots=4, projection=(-8,),
             bounded=True, tile_bytes=4, requests=(32, 0, 32, 0, 0, 0))
    work, audit = cache_work(w, [a, r], S5000().set_to_microbench())
    assert work is w and audit["shadow_ddr_us"] < w.ddr_us
    assert audit["l2_us"][0] < audit["l2_us"][1] == w.l2_us
    assert audit["windows"][0]["first"] == 1


def test_phase_dependencies_and_reservations():
    from tilesight.tilelang.service_phases import Job, schedule, distribute
    a, b = Job((("a", 4.),)), Job((("b", 3.),))
    assert schedule([a, b]) == 4
    assert schedule([a, replace(b, predecessors=(0,))]) == 7
    assert schedule([a, Job((("a", 3.),))]) == 7
    assert schedule([a, Job((("a", 0.),)), b]) == 4
    assert schedule([Job((("a", 2.), ("a", 2.), ("b", 1.))), Job((("b", 5.),))]) == 6
    assert schedule([Job(ready_us=3, credit_us=5)]) == 5
    assert distribute(18, [2, 1, 0]) == ((12, 6, 0), 0)
    assert distribute(18, [0, 0]) == ((0, 0), 18)
    with pytest.raises(ValueError):
        schedule([replace(a, predecessors=(0,))])


@pytest.mark.parametrize("dag", [False, True])
def test_global_guard_preserves_fold_and_shadow(dag):
    from tilesight.tilelang.mcu_joint import phase_joint
    work = S5000InnerWork(12, 2, 3, 10, 1, 0, .5, 4)
    p = [site(atomic_space="global")]
    counts = mcu.Physical(1, 0, 1, 0, 80, 0, 0)
    cal = replace(DEFAULT_CALIBRATION, kernel_launch_us=2.)
    kwargs = dict(ctas=60, calibration=cal, reference=replace(work, body_us=18), dag=dag)
    result = phase_joint(work, p, counts, **kwargs)
    assert result.prediction_us == cal.predict_us(work) != result.shadow_us
    assert phase_joint(work, p, None, **kwargs).prediction_us == result.prediction_us
    with pytest.raises(ValueError, match="unverified"):
        phase_joint(work, p, replace(counts, atomic_requests=0), **kwargs)


@pytest.mark.parametrize("bank,atom", [(20000000, 0), (0, 10000000)])
def test_contention_is_never_reexposed(bank, atom):
    from tilesight.tilelang.mcu_joint import phase_joint
    from tilesight.tilelang.s5000_chip import S5000ChipCalibration
    work = S5000InnerWork(12, 2, 3, 10, 0, 0, .7, 4)
    counts = mcu.Physical(1, 1, 1, 1, 0, bank, atom)
    for u in [0., 1., 3.]:
        result = phase_joint(work, [site()], counts, ctas=60,
                             calibration=S5000ChipCalibration(low_occupancy_latency_factor=u),
                             reference=None)
        assert result.prediction_us == max(result.resources_us["bank"], result.resources_us["atomic"])


def test_real_trace_identity_and_renaming():
    pytest.importorskip("tilelang")
    from tilelang import language as T
    from tilesight.arch.s5000 import S5000
    from tilesight.tilelang.api import profile_primfunc
    from tilesight.tilelang.service_phases import replay, trace, static_experiment

    @T.prim_func
    def copying(A: T.Tensor((4096,), "float32"), B: T.Tensor((4096,), "float32")):
        with T.Kernel(32, threads=128) as bx:
            for i in T.Parallel(128):
                B[bx * 128 + i] = A[bx * 128 + i] + 1

    arch = S5000().set_to_microbench()
    profile = profile_primfunc(copying, target_arch="mp_31", arch="S5000", use_mcc=False)
    before = profile.predicted_s
    phases = tuple(trace(profile, arch))
    assert phases and replay(profile, arch, phases) == profile.s5000_work()
    first = static_experiment(profile, tensor_tflops=431.0864, cache=True)
    profile.capture = replace(profile.capture, device=replace(profile.capture.device, symbol="anonymous"))
    assert first == static_experiment(profile, tensor_tflops=431.0864, cache=True)
    assert profile.predicted_s == before


def test_crossing_is_continuous_on_both_sides():
    from tilesight.arch.s5000 import S5000
    from tilesight.tilelang.service_phases import decouple
    from tilesight.tilelang.s5000_chip import S5000ChipCalibration

    cal = S5000ChipCalibration(low_occupancy_latency_factor=3.)
    w = S5000InnerWork(12, 8, 3, 10, 0, 0, .7, 4)
    values = []
    for rate in (215.04, 300, 413.3, 430.08 - 1e-7, 430.08, 430.08 + 1e-7, 431.09):
        result = decouple(w, [site()], S5000().set_to_phase_experiment(rate), .7, False)
        values.append(cal.predict_us(result))
    assert values == sorted(values, reverse=True)
    assert max(values[3:]) - min(values[3:]) < 1e-6


def test_equivalent_fold_permutation_and_no_duplicate_bytes():
    from tilesight.tilelang.mcu_joint import phase_joint
    from tilesight.tilelang.s5000_chip import S5000ChipCalibration

    a = site(kind="load", route="lsu", ports_us=(), requests=(20, 0, 25, 0, 0, 0))
    b = replace(a, site=1, requests=(10, 0, 15, 0, 0, 0))
    counts = mcu.Physical(1401600, 0, 2451456, 0, 0, 0, 0)
    work = S5000InnerWork(5, 3, 5, 0, 0, 5, .5, 4)
    for phases in ([a, b], [b, a]):
        result = phase_joint(work, phases, counts, ctas=60, calibration=S5000ChipCalibration(
            low_occupancy_latency_factor=3, local_spill_l2_multiplier=4), reference=None)
        assert result.prediction_us == pytest.approx(1)


def test_bounded_no_atom_lsu_credits_and_ports():
    from tilesight.arch.s5000 import S5000
    from tilesight.tilelang.service_phases import cache_work
    arch = S5000().set_to_microbench()
    w = S5000InnerWork(12, 10, 8, 1, 0, 0, 0, 4)
    p = site(kind="load", route="lsu", count=16, slots=4, projection=(-16,),
             bounded=True, tile_bytes=32, requests=(512, 0, 512, 0, 0, 0))
    new, audit = cache_work(w, [p], arch)
    assert new.ddr_us < w.ddr_us and new.l2_us == w.l2_us
    assert audit["windows"][0]["next_bytes"] == 128
    unknown = replace(p, projection=())
    retained, audit = cache_work(w, [unknown], arch)
    assert retained is w and audit["unresolved"] == [(0, 0., 512)]
