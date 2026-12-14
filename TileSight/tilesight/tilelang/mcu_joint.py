"""Opt-in S5000 joint estimates. No observation changes the static Profile."""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import math

from . import backend
from .api import Profile, builder
from .mcu import Counters, Kernel, Observation, physical
from .s5000_chip import S5000ChipCalibration, S5000InnerWork, _compute_services


def kernel_identity(profile: Profile) -> Kernel:
    if (profile.status != "complete" or profile.arch_name != "S5000"
            or profile.arch_profile != "set_to_microbench" or not profile.static_precision
            or profile.chip_calibration is None or profile.context.get("clock_overrides")
            or profile.capture.target_arch.removeprefix("musa:") != "mp_31"):
        raise ValueError("requires a complete MP31 static precision profile")
    device = profile.capture.device

    def extent(expr):
        if isinstance(expr, int):
            return expr
        from tilelang import tvm
        bindings = dict(profile.program.bindings)
        names = {}

        def collect(node):
            if isinstance(node, tvm.tirx.Var) and node.name in bindings:
                names[node] = tvm.tirx.IntImm(node.dtype, bindings[node.name])

        tvm.tirx.stmt_functor.post_order_visit(expr, collect)
        value = tvm.arith.Analyzer().simplify(tvm.tirx.stmt_functor.substitute(expr, names))
        if not isinstance(value, tvm.tirx.IntImm):
            raise ValueError("unresolved device grid")
        return int(value)

    return Kernel(device.symbol, tuple(map(extent, device.grid)), device.threads,
                  hashlib.sha256(profile.capture.kernel_source.encode()).hexdigest())


def measured_work(work: S5000InnerWork, counters: Counters, *, ctas: int,
                  step: str) -> S5000InnerWork:
    """Reprice the visible resource service, preserving scheduled residuals.

    A retains the independent static L2 path. B and later replace that path
    including private traffic. L1 downstream may miss bypassing TME requests.
    The bank and atomic models are competing service estimates, not extra bytes.
    """
    if step not in ("J-A", "J-B", "J-C", "J-D") or ctas <= 0:
        raise ValueError("invalid joint step or CTA count")
    chip = backend.arch("S5000", "set_to_microbench")
    ddr = (counters.ddr_read + counters.ddr_write) * 1e6 / (chip.ddr_bandwidth * chip.ddr_max_util)
    l2, local = work.l2_us, work.local_l2_us
    if step != "J-A":
        l2 = (counters.downstream_read + counters.downstream_write) * 1e6 / (
            chip.l2_bandwidth * chip.l2_max_util)
        local = 0.0
    prior = max(work.ddr_us, work.l2_us, work.compute_us)
    visible = min(1.0, work.body_us / prior) if prior else 1.0
    body = work.body_us + visible * (max(ddr, l2, work.compute_us) - prior)
    if step in ("J-C", "J-D"):
        active = min(ctas, chip.sm_count)
        # A stride-eight smoke produced seven extra conflicts per warp.
        # Task 10 stride-16 sustained 0.8941 TB/s of useful payload.
        bank = counters.bank_conflicts * 128 / (16 * 0.8941e6) * chip.sm_count / active
        # Sensitivity model: one serialized lane update or one global
        # atomic request per MP tick. Neither counter identifies addresses.
        atomic = max(counters.shared_atomics * chip.occupancy_warp_size,
                     counters.atomic_requests) * 1e6 / (active * chip.base_freq)
        body = max(body, bank, atomic)
    return replace(work, body_us=body, ddr_us=ddr, l2_us=l2, local_l2_us=local)


@dataclass(frozen=True)
class JointWork:
    """Only service estimates cross into the calibration step."""

    work: S5000InnerWork
    sustained_tensor_us: float = 0.0
    other_compute_us: float = 0.0

    def predict_us(self, calibration: S5000ChipCalibration) -> float:
        # In the sustained-rate sensitivity run the measured engine already
        # includes issue efficiency. Keep the usual discount on other engines.
        if self.sustained_tensor_us > 0:
            service = max(self.sustained_tensor_us, self.other_compute_us / calibration.compute_util_scale)
            calibration = replace(calibration, compute_util_scale=self.work.compute_us / service)
        return calibration.predict_us(self.work)


def _services(profile, arch):
    priced = profile.estimate.shared or profile.estimate.single
    return _compute_services(priced, priced.launches["main"], arch)


def joint_work(profile: Profile, observation: Observation, *, step: str) -> JointWork:
    """J-D reruns scheduling. J-D-sustained also removes a second tensor discount."""
    key = kernel_identity(profile)
    if key != observation.kernel:
        raise ValueError("UNMATCHED MCU kernel")
    tensor = other = 0.0
    if step in ("J-D", "J-D-sustained"):
        arch = backend.arch(profile.arch_name, profile.arch_profile)
        before = _services(profile, arch)
        arch.fp16_tensor_flops = 431.0864e12
        estimate = backend.estimate(builder(profile), arch, profile.estimate.residency)
        profile = replace(profile, estimate=estimate)
        after = _services(profile, arch)
        if step == "J-D-sustained" and 0 < after["tensor"] < before["tensor"]:
            tensor = after["tensor"]
            other = max(after["cuda"], after["sfu"])
        step = "J-D"
    work = measured_work(profile.s5000_work(), physical(observation.counters), ctas=math.prod(key.grid), step=step)
    return JointWork(work, tensor, other)


def predict_us(profile: Profile, observation: Observation | None = None, *, step: str = "C0") -> float:
    """Predict with the profile's calibration, or return the unchanged static prediction."""
    if observation is None:
        return profile.predicted_s * 1e6
    if step in ("C0", "C01", "B12C01"):
        return phase_prediction(profile, observation, step=step).prediction_us
    work = joint_work(profile, observation, step=step)
    return work.predict_us(profile.chip_calibration)


@dataclass(frozen=True)
class JointResult:
    prediction_us: float
    shadow_us: float
    reason: str
    resources_us: dict
    interval_us: tuple[float, float]


def _dag(work, phases, counts, ctas, cal, tensor_scale):
    """Two simultaneous bounds: streaming ports and a dependent resident wave.

    Each phase can recur across waves. Within one wave RAW edges are
    preserved; there is no invented grid-wide barrier between CTA operations.
    For mixed or unattributed counter sources retain an aggregate constraint.
    """
    from collections import Counter, defaultdict
    from .service_phases import Job, distribute, schedule
    from .s5000_chip import PhaseWork

    chip = backend.arch("S5000", "set_to_microbench")
    active = min(ctas, chip.sm_count)
    ddr_rate = chip.ddr_bandwidth * chip.ddr_max_util * cal.ddr_rw_util_scale
    l2_rate = chip.l2_bandwidth * chip.l2_max_util
    bank = counts.bank_conflicts * 128 / (16 * .8941e6) * chip.sm_count / active
    atomic = counts.shared_atomics * chip.occupancy_warp_size * 1e6 / (active * chip.base_freq)
    allocations = defaultdict(list)
    unresolved = Counter()
    total = Counter()
    edges = {}
    bypass = any(p.route in ("tme", "async_unknown") for p in phases)
    mixed = bypass or work.local_l2_us > 0

    def bind(port, duration, weights):
        shares, remainder = distribute(duration, weights)
        unresolved[port] += remainder
        total[port] += duration
        for p, amount in zip(phases, shares, strict=True):
            if amount:
                allocations[p.site].append((port, amount))

    for i, count in enumerate((counts.ddr_read, counts.ddr_write,
                               counts.downstream_read, counts.downstream_write)):
        rate, port = (ddr_rate, "ddr") if i < 2 else (l2_rate, "l2")
        bind(port, count * 1e6 / rate,
             [0 if (mixed and i >= 2) or p.issue_fraction != 1 else p.requests[i] for p in phases])
    # Task 11 sensitivity bounds compete for the same replay events.
    # Put the larger one on the shared path, never charge both.
    shared_weights = [sum(p.requests[4:]) for p in phases]
    atomic_weights = [p.count if p.atomic_space.startswith("shared") and p.kind == "elementwise" else 0
                      for p in phases]
    bind("shared", max(bank, atomic), shared_weights if bank >= atomic else atomic_weights)
    if bypass:
        # Unknown downstream/TME overlap. Retain the independent static L2
        # floor and report the additive extreme separately.
        bind("l2", max(0., work.l2_us - total["l2"]), [0.] * len(phases))
    for p in phases:
        edges[p.site] = p.predecessors
        for port, t in p.ports_us:
            if port not in ("cuda", "tensor", "sfu"):
                continue
            duration = t * tensor_scale if port == "tensor" else t / cal.compute_util_scale
            allocations[p.site].append((port, duration))
            total[port] += duration
    slots = max(p.slots for p in phases)
    waves = max(1, math.ceil(ctas / slots))
    order = sorted(edges)
    index = {site: i for i, site in enumerate(order)}
    jobs = [Job(tuple((k, v / waves) for k, v in allocations[site]),
                tuple(index[i] for i in edges[site] if i in index)) for site in order]
    critical = schedule(jobs)
    # Do not infer ordering of unassigned events. Bound them in the common
    # port envelope; keep a separate serial extreme for diagnosis.
    original = max(work.ddr_us, work.l2_us, work.compute_us)
    residual = max(0., work.body_us - original)
    # Only issue retains an occupancy budget here. Memory, contention
    # and the already scheduled wait are outside this adjustment.
    issue = max(total["cuda"], total["sfu"])
    if not isinstance(work, PhaseWork):
        issue = max(issue, total["tensor"])
    exposed = (min(work.wait_budget_us, issue) if isinstance(work, PhaseWork)
               else work.underfill * issue)
    issue += exposed * cal.low_occupancy_latency_factor
    service = schedule((Job(tuple(total.items()), ready_us=critical, credit_us=issue),))
    fixed = cal.kernel_launch_us
    barrier = work.barrier_wave_sites * cal.barrier_sync_us_per_wave_site
    dispatch = work.ctas_per_active_mp * cal.cta_dispatch_ns / 1000
    # Admission and barriers of other CTAs can hide behind streaming work. Neither
    # the port bound nor dispatch itself is shortened by this overlap.
    visible = min(1., work.body_us / original) if original else 1.
    stream = max(issue, total["tensor"], total["ddr"], total["l2"])
    hidden = min(dispatch + barrier, (1 - visible) * stream)
    body = max(service, residual + stream) + dispatch + barrier - hidden
    upper = max(body, dispatch + barrier + residual + sum(total.values()) + (work.l2_us if bypass else 0.)
                + issue - max(total["cuda"], total["sfu"]))
    report = dict(total, bank=bank, atomic=atomic, critical=critical, wait=residual, issue=issue,
                  unassigned=sum(unresolved.values()), startup=fixed, barrier=barrier, dispatch=dispatch, overlap=hidden)
    return JointResult(fixed + body, fixed + body, "dag", report, (fixed + body, fixed + upper))


def phase_joint(work, phases, counts, *, ctas, calibration, reference, dag=True,
                zero_atomic_verified=False):
    """C0 protects the entire same-fold estimate, including startup and waits.

    reference is the unprotected J-D work vector, never a timing value.
    """
    from .mcu import Physical
    from .s5000_chip import PhaseWork
    from .service_phases import engines

    static = calibration.predict_us(work)
    if counts is None:
        return JointResult(static, static, "unobserved", {}, (static, static))
    if type(counts) is not Physical or ctas <= 0 or not phases:
        raise ValueError("expected a physical capture and nonempty ledger")
    if not counts.atomic_requests and not zero_atomic_verified and any(
            p.atomic_space == "global" for p in phases):
        raise ValueError("unverified zero global atomic count")
    if dag:
        tensor = engines(phases)["tensor"]
        if isinstance(work, PhaseWork):
            scale = work.sustained_us / tensor
        else:
            scale = 1 / calibration.compute_util_scale
            # C1 alone retains the Task 11 J-D engine rates.
            if tensor and all(p.tensor_dtype in ("fp16", "bf16") for p in phases
                              if any(k == "tensor" and t for k, t in p.ports_us)):
                scale *= backend.arch("S5000", "set_to_microbench").fp16_tensor_flops / 431.0864e12
        result = _dag(work, phases, counts, ctas, calibration, scale)
    else:
        shadow = calibration.predict_us(reference)
        result = JointResult(shadow, shadow, "J-D", {}, (shadow, shadow))
    if counts.atomic_requests:
        return replace(result, prediction_us=static, reason="global_atomic_static",
                       interval_us=(static, static))
    if (dag and any(p.pipeline and p.route == "lsu" and not p.projection for p in phases)
            and any(p.issue_fraction != 1 for p in phases)):
        # Conditional indirect pipelines lack proven route weights.
        return replace(result, prediction_us=static, reason="conditional_route_static")
    return result


def phase_prediction(profile, observation, *, step="C0", zero_atomic_verified=False):
    """Check the capture outside anonymous pricing. J-D is a historical comparator."""
    from .service_phases import static_experiment, trace

    key = kernel_identity(profile)
    if key != observation.kernel or step not in ("C0", "C01", "B12C01"):
        raise ValueError("UNMATCHED MCU kernel or invalid mode")
    phases = tuple(trace(profile, backend.arch("S5000")))
    work = profile.s5000_work()
    if step == "B12C01":
        work, _ = static_experiment(profile, tensor_tflops=431.0864, cache=True)
    reference = joint_work(profile, observation, step="J-D").work if step == "C0" else None
    return phase_joint(work, phases, physical(observation.counters), ctas=math.prod(key.grid),
                       calibration=profile.chip_calibration, reference=reference, dag=step != "C0",
                       zero_atomic_verified=zero_atomic_verified)
