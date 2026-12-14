"""MP31 service ledger. Only anonymous physical quantities reach pricing."""
from __future__ import annotations

from dataclasses import dataclass
import math

from ..modeling.program.contract import expected_issue_fraction
from .backend import priced_groups
from .emit import operation_facts
from .s5000_chip import static_work_from_profile


@dataclass(frozen=True)
class Phase:
    site: int
    predecessors: tuple[int, ...]
    origin: str
    kind: str
    role: int
    route: str
    atomic_space: str
    count: int
    effective_lanes: float
    warp_issues: float
    slots: int
    ports_us: tuple[tuple[str, float], ...]
    latency_us: float
    requests: tuple[float, ...]  # DDR r/w, L2 r/w, shared r/w
    projection: tuple[int, ...]  # positive retained extents, negative repeated
    tile_bytes: float
    element_bytes: float
    bounded: bool
    pipeline: bool
    tensor_dtype: str
    grid_rank: int
    tensor_slot: int
    valid_bytes: float
    issue_fraction: float
    unique_bytes: float | None = None
    sector_range: tuple[int, int] | None = None


def trace(profile, arch):
    """Retain the native schedule. MIR contributes only inject_mir's uncovered issues."""
    from .api import builder
    launch = builder(profile)(profile.estimate.effective_residency).launches[0]
    ir = dict(operation_facts(profile.program.items))
    actors = dict(profile.program.actor_threads)
    sites, writers, roles = {}, {}, {}
    tensors = {}
    sync = None
    for i, site in enumerate(launch.op_sites()):
        op = site.op
        dependencies = {writers[x] for x in op.reads if x in writers}
        if sync is not None:
            dependencies.add(sync)
        if op.kind == "sync":
            dependencies.update(writers.values())
            sync = i
        writers.update(dict.fromkeys(op.writes, i))
        semantic = ir.get(op.op_id)
        if semantic and semantic.output and semantic.accumulate:
            writers[semantic.output] = i
        sites[site.path] = (i, site, tuple(sorted(dependencies)))
    loops = {x.loop_id: x for x in launch.loops()}
    groups = dict(launch.effective_work_units().groups)
    warp = arch.occupancy_warp_size
    for result, cost, slots in priced_groups(profile.estimate, arch):
        i, site, deps = sites[result.path]
        op = site.op
        meta = dict(op.metadata)
        semantic = ir.get(op.op_id)
        atomic = semantic.atomic_space if semantic else ""
        role = meta.get("mir_role", op.actor)
        lanes = actors.get(role, launch.threads)
        fraction = expected_issue_fraction(op)
        excess = meta.get("mir_excess_lane_issues")
        if excess is not None:
            issues = excess / warp
        elif hasattr(op, "spec") and hasattr(op.spec, "work_items"):
            issues = sum(w.count for w in op.spec.work_items) * fraction / warp
        else:
            issues = math.ceil(lanes / warp) * fraction
        traffic = cost.traffic_per_execution
        requests = (traffic.ddr_read_bytes, traffic.ddr_write_bytes, traffic.l2_read_request_bytes,
                    traffic.l2_write_request_bytes, traffic.smem_read_bytes, traffic.smem_write_bytes)
        route = "internal"
        if any(requests[:4]):
            route = ("rmw" if atomic == "global" else "tme" if semantic and semantic.engine == "tma"
                     else "async_unknown" if getattr(op, "engine", "") in ("tma", "tme") else "lsu")
        access = getattr(op, "access", None)
        axes = [(a.name, a.extent) for a in launch.work_axes]
        axes.extend((key, launch.bound_trip_count(loops[key], groups[cost.key.work_group_id]))
                    for key, where in site.chain if where == "body")
        projection = tuple(n if k in access.index_map.work_axes else -n for k, n in axes) if access else ()
        dtype = ""
        if semantic and semantic.kind == "gemm":
            dtype = profile.program.buffers[semantic.inputs[0]].dtype
        valid = access.payload_bytes / access.executed_bytes if access and access.executed_bytes else 1.
        unique = None
        sectors = None
        if access and projection and math.prod(map(abs, projection)) == cost.count:
            unique = math.prod(n for n in projection if n > 0) * access.payload_bytes
            # Contiguous transaction range with unknown base alignment.
            from ..modeling.program.cache_binding import mp31_sectors
            sectors = mp31_sectors([None], math.ceil(access.executed_bytes))
        yield Phase(i, deps, "mir_excess" if excess is not None else "tir",
                    semantic.kind if semantic else op.kind, roles.setdefault(role, len(roles)), route,
                    atomic, cost.count, lanes * fraction * valid, issues * cost.count, slots,
                    tuple((r, t * cost.count / slots * 1e6) for r, t in cost.service_s),
                    cost.latency_extra_s * 1e6, tuple(x * cost.count for x in requests), projection,
                    access.executed_bytes if access else 0, access.element_bytes if access else 0,
                    cost.traffic_source == "assumed_all_miss_no_cache_model", site.in_pipeline,
                    dtype, len(launch.work_axes),
                    tensors.setdefault(access.tensor, len(tensors)) if access else -1,
                    access.payload_bytes if access else 0, fraction, unique, sectors)


def engines(phases):
    totals = dict(cuda=0., tensor=0., sfu=0.)
    for phase in phases:
        for port, duration in phase.ports_us:
            if port in totals:
                totals[port] += duration
    return totals


def replay(profile, arch, phases):
    from .api import builder
    launch = builder(profile, include_mir=False)(profile.estimate.effective_residency).launches[0]
    return static_work_from_profile(profile, launch, arch, services=engines(phases))


def cache_work(work, phases, arch):
    """Post-bind MP31 only. Keep the full L2 bill until bypass is measured."""
    from dataclasses import replace
    from ..modeling.program.cache_binding import mp31_window

    if arch.core != "S5000":
        raise ValueError("MP31 cache experiment only")
    tme = sum(sum(p.requests[2:4]) for p in phases if p.route == "tme")
    rate = arch.l2_bandwidth * arch.l2_max_util
    bounds = (max(0., work.l2_us - tme / rate * 1e6), work.l2_us)
    audit = dict(l2_us=bounds, tme_bytes=tme, windows=[], unresolved=[])
    bounded = [p for p in phases if p.bounded]
    if not bounded:
        return work, audit
    # Partition the cache by per-step live footprint. Only a self-contained
    # projection can consume a proven share. Unknown portions retain old service.
    live = sum(p.tile_bytes * p.slots for p in bounded)
    saved = 0.
    for p in bounded:
        old = sum(p.requests[:2])
        window = mp31_window(p.projection, p.grid_rank, p.slots, p.tile_bytes,
                             arch.l2_capacity * p.tile_bytes * p.slots / live) if live else None
        if (window is None or window["requests"] != p.count or p.issue_fraction != 1
                or not math.isclose(window["l2_bytes"], old, rel_tol=1e-12)):
            audit["unresolved"].append((p.site, 0., old))
            continue
        window.update(site=p.site, route=p.route, writeback=window["next_bytes"] if p.requests[1] else 0.)
        audit["windows"].append(window)
        saved += old - window["next_bytes"]
    ddr = max(0., work.ddr_us - saved / (arch.ddr_bandwidth * arch.ddr_max_util) * 1e6)
    audit["shadow_ddr_us"] = ddr
    if any(p.atomic_space == "global" for p in phases):
        audit["fallback"] = "unverified global RMW coherence"
        return work, audit
    if not saved:
        return work, audit
    before = max(work.ddr_us, work.l2_us, work.compute_us)
    after = max(ddr, work.l2_us, work.compute_us)
    return replace(work, ddr_us=ddr, body_us=work.body_us - min(1., work.body_us / before)
                   * (before - after)), audit


def decouple(work, phases, arch, occupancy_gap, asynchronous):
    """Freeze the reference issue order, exposing wait once on the consumer.

    The independent overlap window belongs to the fixed schedule. Repricing
    a port never changes its ready edge or grants new overlap. All rate
    dependence is confined to nonnegative work divided by throughput.
    """
    from dataclasses import asdict
    from .s5000_chip import PhaseWork

    rates = arch.sustained_tensor_rates
    tensor = [(p.tensor_dtype, t) for p in phases for k, t in p.ports_us if k == "tensor" and t]
    if not tensor or any(dtype not in rates for dtype, _ in tensor):
        return work
    # Partial resident groups and fractional service visibility do not
    # define a steady-state overlap interval. Keep the complete reference
    # schedule until a wave/credit model exists (independent of new rate).
    if (work.ctas_per_active_mp * arch.sm_count < max(p.slots for p in phases)
            or work.body_us < max(work.ddr_us, work.l2_us, work.compute_us)):
        return work
    svc = engines(phases)
    memory = max(work.ddr_us, work.l2_us)
    serialized = max(0., work.body_us - max(memory, work.compute_us))
    overlap = work.compute_us if asynchronous else 0.
    ready = max(0., memory - serialized - overlap)
    issue = max(0., svc["cuda"] - max(svc["sfu"], svc["tensor"]))
    wait = occupancy_gap * min(work.body_us, max(ready, issue))
    sustained = sum(t * arch.fp16_tensor_flops / rates[dtype] for dtype, t in tensor)
    return PhaseWork(**asdict(work), sustained_us=sustained, scalar_us=svc["cuda"],
                     sfu_us=svc["sfu"], serialized_us=serialized, wait_budget_us=wait)


def experiment(work, phases, arch, *, occupancy_gap, asynchronous, cache=False):
    audit = {}
    if cache:
        work, audit = cache_work(work, phases, arch)
    if arch.sustained_tensor_rates:
        work = decouple(work, phases, arch, occupancy_gap, asynchronous)
    return work, audit


def static_experiment(profile, *, tensor_tflops=None, cache=False):
    """Explicit entry point. Preserve the baseline profile and its resident schedule."""
    from .api import builder
    from ..arch.s5000 import S5000
    from .s5000_chip import inner_work_from_profile, with_pipeline_overlap

    if (profile.arch_name != "S5000" or profile.arch_profile != "set_to_microbench"
            or not profile.static_precision or profile.capture.target_arch.removeprefix("musa:") != "mp_31"):
        raise ValueError("requires MP31 static precision")
    arch = S5000().set_to_microbench()
    if tensor_tflops is not None:
        arch.set_to_phase_experiment(tensor_tflops)
    launch = builder(profile, include_mir=False)(profile.estimate.effective_residency).launches[0]
    raw = with_pipeline_overlap(inner_work_from_profile(profile, arch), profile.compiler_facts,
                                profile, launch, arch)
    phases = tuple(trace(profile, arch))
    return experiment(replay(profile, arch, phases), phases, arch, occupancy_gap=raw.underfill,
                      asynchronous=bool(set(profile.capture.device.mechanisms) & {"tme", "tma", "cp_async"}),
                      cache=cache)


@dataclass(frozen=True)
class Job:
    ports: tuple[tuple[str, float], ...] = ()
    predecessors: tuple[int, ...] = ()
    ready_us: float = 0.
    credit_us: float = 0.


def schedule(jobs):
    """Fixed topological order, per-port reservations and dependency release."""
    from collections import Counter
    finish, free = [], {}
    for job in jobs:
        if any(i < 0 or i >= len(finish) for i in job.predecessors):
            raise ValueError("non-topological edge")
        start = max((finish[i] for i in job.predecessors), default=0.)
        ports = Counter()
        for key, value in job.ports:
            if value < 0 or not math.isfinite(value):
                raise ValueError("invalid service")
            if value:
                ports[key] += value
        start = max(start, max((free.get(k, 0.) for k in ports), default=0.))
        for key, duration in ports.items():
            free[key] = start + duration
        finish.append(start + max(job.ready_us, job.credit_us, max(ports.values(), default=0.)))
    return max(finish, default=0.)


def distribute(total, weights):
    """Proportional executable demand, with unassigned service kept explicit."""
    if total < 0 or not math.isfinite(total) or any(x < 0 or not math.isfinite(x) for x in weights):
        raise ValueError("invalid demand")
    norm = math.fsum(weights)
    if not norm:
        return (0.,) * len(weights), total
    return tuple(total * (x / norm) for x in weights), 0.
