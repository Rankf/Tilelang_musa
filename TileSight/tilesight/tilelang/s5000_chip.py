"""Interpretable S5000 service terms. Feature extraction and prediction are label-free."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
import math
from typing import ClassVar

from ..modeling.program.contract import Pipeline
from .emit import lane_enumeration_ids, match_mir_components


@dataclass(frozen=True)
class S5000InnerWork:
    body_us: float
    ddr_us: float
    l2_us: float
    compute_us: float
    barrier_wave_sites: float
    local_l2_us: float
    underfill: float
    ctas_per_active_mp: float


@dataclass(frozen=True)
class S5000ChipCalibration:
    """Calibrate the scheduled body, with compiler instructions already priced inside it."""

    kernel_launch_us: float = 0.0
    ddr_rw_util_scale: float = 1.0
    compute_util_scale: float = 1.0
    barrier_sync_us_per_wave_site: float = 0.0
    local_spill_l2_multiplier: float = 0.0
    low_occupancy_latency_factor: float = 0.0
    cta_dispatch_ns: float = 0.0

    BOUNDS: ClassVar = ((0.0, 10.0), (0.15, 1.0), (0.15, 1.0), (0.0, 0.15),
                        (0.0, 4.0), (0.0, 3.0), (0.0, 250.0))
    DESCRIPTIONS: ClassVar = (
        "Fixed device startup in microseconds",
        "Efficiency multiplier on sustained DDR read and write service",
        "Efficiency multiplier on sustained CUDA, SFU and tensor service",
        "Additional microseconds per static sync site per resident CTA wave",
        "Multiplier on recurrent private traffic at measured L2 bandwidth",
        "Fractional body penalty for exposed issue latency",
        "MP-local CTA dispatch and retirement budget in nanoseconds per CTA",
    )

    def __post_init__(self):
        for field, (low, high) in zip(fields(self), self.BOUNDS):
            value = getattr(self, field.name)
            if not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f"{field.name} must be in [{low}, {high}]")

    def predict_us(self, work: S5000InnerWork) -> float:
        if isinstance(work, PhaseWork):
            return work.compose(self)
        # Only calibrate the resource service visible inside the scheduled
        # body. L2 and DDR form one overlapping path and spills enter at L2.
        original = max(work.ddr_us, work.l2_us, work.compute_us)
        service = max(work.ddr_us / self.ddr_rw_util_scale,
                      work.l2_us + work.local_l2_us * self.local_spill_l2_multiplier,
                      work.compute_us / self.compute_util_scale)
        visible = min(1.0, work.body_us / original) if original else 1.0
        body = work.body_us + visible * (service - original)
        return (self.kernel_launch_us + body * (1 + work.underfill * self.low_occupancy_latency_factor)
                + work.barrier_wave_sites * self.barrier_sync_us_per_wave_site
                + self.cta_dispatch_ns * work.ctas_per_active_mp / 1000)


def _compute_services(priced, launch, arch):
    """Per-engine microseconds, with the same residency and tail as the schedule."""
    active = min(launch.physical_ctas, arch.sm_count)
    tail = (max(1, min(arch.sm_count, launch.tail_work_units))
            if launch.spatial_scope == "list_schedule_tail_active_sms" else active)
    services = dict(cuda=0.0, tensor=0.0, sfu=0.0)
    for site in priced.ops.values():
        for group in site.cost_groups:
            slots = (tail if group.key.wave_kind == "tail" else active) * launch.residency
            for resource, duration in group.service_s:
                if resource in services:
                    services[resource] += duration * group.count / slots * 1e6
    return services


def inner_work_from_profile(profile, arch, *, services=None) -> S5000InnerWork:
    estimate = profile.estimate
    if profile.status != "complete" or estimate is None:
        raise ValueError("a complete unified profile is required")
    priced = estimate.shared or estimate.single
    launch = priced.launches["main"]
    residency = estimate.effective_residency
    ctas = launch.physical_ctas
    active = min(ctas, arch.sm_count)
    waves = math.ceil(ctas / (arch.sm_count * residency))
    if services is None:
        services = _compute_services(priced, launch, arch)
    traffic = launch.traffic_total
    ddr = (traffic.ddr_read_bytes + traffic.ddr_write_bytes) / (arch.ddr_bandwidth * arch.ddr_max_util) * 1e6
    l2_rate = arch.l2_bandwidth * arch.l2_max_util
    l2 = (traffic.l2_read_request_bytes + traffic.l2_write_request_bytes) / l2_rate * 1e6
    facts = profile.compiler_facts
    sites = 0
    local_bytes = 0
    if facts:
        sites = facts.non_loop_sync_sites + facts.loop_sync_sites
        local_bytes = max(facts.local_bytes or 0, (facts.spill_load_bytes or 0) + (facts.spill_store_bytes or 0))
    threads = profile.capture.device.thread_count
    warps = math.ceil(threads / arch.occupancy_warp_size) * min(ctas, active * residency) / active
    exposure = max(0.0, 1.0 - warps / (4 * arch.warp_schedulers_per_sm))
    return S5000InnerWork(estimate.kernel_body_s * 1e6, ddr, l2, max(services.values()), sites * waves,
                          local_bytes * threads * ctas / l2_rate * 1e6, exposure, ctas / active)


# Frozen Task 6 calibration for archived baselines.
REFERENCE_CALIBRATION = S5000ChipCalibration(
    kernel_launch_us=6.269566243918576,
    ddr_rw_util_scale=0.8901532226709217,
    compute_util_scale=0.7009046351202431,
    barrier_sync_us_per_wave_site=0.14999999999999994,
    local_spill_l2_multiplier=3.9999999999999996,
    low_occupancy_latency_factor=2.999999999999279,
    cta_dispatch_ns=32.62058862802478,
)

def private_traffic(facts, launch, lane_loops, actor_threads):
    """Separate path-weighted once traffic and per-iteration private accesses."""
    if not facts or not facts.total_bb_count:
        return None
    components = facts.loop_components
    loop_bytes = sum(part.private_bytes for part in components)
    spills = (facts.spill_load_bytes or 0) + (facts.spill_store_bytes or 0)
    # Spill accounting and serialized MIR memory operands can describe the
    # same transactions. Avoid summing the two proxies.
    once = max(facts.expected_acyclic_private_bytes, spills if not loop_bytes else 0)
    units = launch.effective_work_units()
    counts = units.group_counts()
    by_id = {loop.loop_id: loop for loop in launch.loops()}

    def trips(loop):
        return sum(counts[key] * launch.bound_trip_count(loop, grp)
                   for key, grp in units.groups) / sum(counts.values())

    mapping = match_mir_components(launch, components, lane_loops=lane_loops, actor_threads=actor_threads)
    proven = {id(part): (trips(by_id[name]), actor_threads.get(role, launch.threads))
              for name, role, part in mapping}
    repeated = 0.0
    for part in components:
        geometric = part.latch_expected_iterations or 1.0
        repeat, lanes = proven.get(id(part), (geometric, launch.threads))
        repeated += part.private_bytes * repeat * lanes / launch.threads
    return once, repeated, len(mapping)


def with_private_traffic(work, facts, profile, launch, arch):
    lanes = lane_enumeration_ids(profile.program.items)
    estimate = private_traffic(facts, launch, lanes, dict(profile.program.actor_threads))
    if estimate is None:
        return work, None
    once, cyclic, matched = estimate
    to_l2_service = math.prod(launch.physical_grid) * profile.capture.device.thread_count * 1e6 / (
        arch.l2_bandwidth * arch.l2_max_util)
    once_us, cyclic_us = once * to_l2_service, cyclic * to_l2_service
    # Resource service is already concurrent. The first physical pass enters
    # the L2 pipe; the calibrated multiplier models extra cyclic refetch.
    previous = max(work.ddr_us, work.l2_us, work.compute_us)
    requested_l2 = work.l2_us + once_us + cyclic_us
    visible = min(1.0, work.body_us / previous) if previous else 1.0
    body = work.body_us + visible * (max(previous, requested_l2) - previous)
    updated = replace(work, body_us=body, l2_us=requested_l2, local_l2_us=cyclic_us)
    return updated, dict(acyclic_bytes_per_thread=once, cyclic_bytes_per_thread=cyclic,
                         matched_private_loops=matched)


def with_pipeline_overlap(work, facts, profile, launch, arch):
    """Exclude pipeline bookkeeping from extra blocking service."""
    if not facts or not set(profile.capture.device.mechanisms) & {"tma", "tme", "cp_async"}:
        return work
    depth = max((loop.body.stages or 1 for loop in launch.loops() if isinstance(loop.body, Pipeline)),
                default=1)
    if depth <= 1 and not profile.program.warp_specialized:
        return work
    counts = facts.machine_opcode_counts or {}
    hidden = sum(count for opcode, count in counts.items() if opcode.removeprefix("MTGPU_").startswith(
        ("ASYNC_INIT_ARRIVAL", "ASYNC_ARRIVE", "ASYNC_ADD_TRANS", "ASYNC_WAIT")))
    waves = math.ceil(math.prod(launch.physical_grid) / (arch.sm_count * profile.estimate.effective_residency))
    tensor = bool((facts.instruction_family_counts or {}).get("tensor"))
    return replace(work, barrier_wave_sites=max(0.0, work.barrier_wave_sites - hidden * waves),
                   underfill=work.underfill / max(depth, 2) if tensor else work.underfill)


def tensor_exposure(work: S5000InnerWork, *, asynchronous: bool,
                    scalar_dominant: bool) -> S5000InnerWork:
    """Limit additional latency to exposed service in a tensor schedule.

    An async copy can overlap execution but cannot remove L2 requests. For
    tensor/SFU dominated work, charge only the memory interval left after
    scheduled serialization and (only for async copies) compute overlap.
    Scalar issue can still be latency-bound at low warp occupancy.
    """
    body = max(work.body_us, work.l2_us) if asynchronous else work.body_us
    if scalar_dominant or not work.underfill or body <= 0:
        return replace(work, body_us=body)
    memory = max(work.ddr_us, work.l2_us)
    serialized = max(0.0, body - max(memory, work.compute_us))
    overlap = work.compute_us if asynchronous else 0.0
    exposed = max(0.0, memory - serialized - overlap)
    fraction = min(1.0, exposed / body)
    return replace(work, body_us=body, underfill=work.underfill * fraction)


def static_work_from_profile(profile, launch, arch, *, services=None) -> S5000InnerWork:
    """Apply private traffic and async overlap to the scheduled body."""
    work = inner_work_from_profile(profile, arch, services=services)
    facts = profile.compiler_facts
    if facts is None:
        return work
    work, _ = with_private_traffic(work, facts, profile, launch, arch)
    work = with_pipeline_overlap(work, facts, profile, launch, arch)
    if not (facts.instruction_family_counts or {}).get("tensor"):
        return work
    priced = profile.estimate.shared or profile.estimate.single
    if services is None:
        services = _compute_services(priced, priced.launches["main"], arch)
    asynchronous = bool(set(profile.capture.device.mechanisms) & {"tme", "tma", "cp_async"})
    return tensor_exposure(
        work, asynchronous=asynchronous,
        scalar_dominant=services["cuda"] > max(services["tensor"], services["sfu"]),
    )


# Tensor exposure global fit on 187 fixed cases. No new-shape timings entered the fit.
DEFAULT_CALIBRATION = S5000ChipCalibration(
    kernel_launch_us=8.789768599009921,
    ddr_rw_util_scale=0.8830908818091059,
    compute_util_scale=0.6834275736858612,
    barrier_sync_us_per_wave_site=0.14999999999846814,
    local_spill_l2_multiplier=2.093633577901919,
    low_occupancy_latency_factor=2.9999999999999996,
    cta_dispatch_ns=28.380864044432624,
)

# Compatibility for callers of the Task 6 opt-in study.
S5000InnerCalibration = S5000ChipCalibration


@dataclass(frozen=True)
class PhaseWork(S5000InnerWork):
    """Fixed-order continuous service envelope, in microseconds."""
    sustained_us: float
    scalar_us: float
    sfu_us: float
    serialized_us: float
    wait_budget_us: float

    def compose(self, cal):
        resource = max(self.sustained_us, self.scalar_us / cal.compute_util_scale,
                       self.sfu_us / cal.compute_util_scale, self.ddr_us / cal.ddr_rw_util_scale,
                       self.l2_us + self.local_l2_us * cal.local_spill_l2_multiplier)
        wait = self.wait_budget_us * cal.low_occupancy_latency_factor
        return (cal.kernel_launch_us + self.serialized_us + resource + wait
                + self.barrier_wave_sites * cal.barrier_sync_us_per_wave_site
                + self.ctas_per_active_mp * cal.cta_dispatch_ns / 1000)
