"""Strict MCU 1.3.0 MP31 application-replay reader.

Only the eight requested physical counters can cross this boundary. The
launcher prints BEGIN <ordinal> <source sha256> and END <ordinal> around
each launch. The ordinal is local to the capture and never reaches pricing.
"""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
import re
import sqlite3


METRICS = (
    "ddr__read_bytes.sum",
    "ddr__write_bytes.sum",
    "l1__downstream_read_bytes.sum",
    "l1__downstream_write_bytes.sum",
    "l1__atomic_requests.sum",
    "l2pu__sector_hit_rate.pct",
    "mp__data_bank_conflicts_shared_mem.sum",
    "mp__inst_executed_op_shared_atom.sum",
)
_UNITS = ("bytes", "bytes", "bytes", "bytes", "request", "%", "", "")


@dataclass(frozen=True)
class Counters:
    ddr_read: int
    ddr_write: int
    downstream_read: int
    downstream_write: int
    atomic_requests: int
    l2_hit_pct: float | None
    bank_conflicts: int
    shared_atomics: int

    def __post_init__(self):
        for name, value in vars(self).items():
            if name == "l2_hit_pct":
                if value is not None and (type(value) not in (int, float) or not 0 <= value <= 100):
                    raise ValueError("invalid L2PU sector hit percentage")
            elif type(value) is not int or not 0 <= value < 2**64:
                raise ValueError(f"invalid count for {name}")


@dataclass(frozen=True)
class Kernel:
    symbol: str
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    source_sha256: str

    def __post_init__(self):
        if not self.symbol or not re.fullmatch("[0-9a-f]{64}", self.source_sha256):
            raise ValueError("missing kernel identity")
        for dims in (self.grid, self.block):
            if len(dims) != 3 or any(type(x) is not int or x <= 0 for x in dims):
                raise ValueError("expected positive xyz dimensions")


@dataclass(frozen=True)
class Observation:
    kernel: Kernel
    counters: Counters


def _parse_section(section: str) -> dict:
    values = {}
    for line in section.splitlines():
        row = line.split()
        if not row or set("".join(row)) == {"-"} or " ".join(row) in (
            "Metric Name Metric Unit Metric Value", "Section: Command line profiler metrics"
        ):
            continue
        key = row[0]
        if key not in METRICS or key in values:
            raise ValueError(f"unexpected or duplicate metric {key}")
        unit = _UNITS[METRICS.index(key)]
        if len(row) != 2 + bool(unit) or (unit and row[1] != unit):
            raise ValueError(f"invalid units for {key}")
        try:
            value = Decimal(row[-1])
        except InvalidOperation as exc:
            raise ValueError(f"malformed {key}") from exc
        if not value.is_finite() or not 0 <= value < 2**64:
            raise ValueError(f"invalid measurement for {key}")
        if unit == "%":
            if value > 100:
                raise ValueError("impossible hit rate")
            values[key] = float(value)
        elif value == int(value):
            values[key] = int(value)
        else:
            raise ValueError(f"fractional count for {key}")
    if not values:
        raise ValueError("empty MCU section")
    return values


def parse_metrics(section: str) -> Counters:
    return combine(_parse_section(section))


def combine(values: dict) -> Counters:
    """Hit rate is diagnostic. All seven service inputs are mandatory."""
    if set(values) - set(METRICS) or set(METRICS) - set(values) - {METRICS[5]}:
        raise ValueError("missing or unexpected MCU metric")
    return Counters(*(values.get(k) for k in METRICS))


_HEADER = re.compile(
    r"^ +(\d+) - (\S+) \((\d+, \d+, \d+)\)x\((\d+, \d+, \d+)\), "
    r"Context 1, Stream 0, Device 0 *$", re.M)
_PASS = re.compile(
    r"^BEGIN (\d+) ([a-f0-9]{64})\n==PROF== Profiling "
    r'"1:0:(\S+)" - (\d+): Application replay pass (\d+) *\nEND \1$', re.M)


def read_sections(log_path, expected: list[Kernel], *, tokens_expected=None) -> list[dict | None]:
    """Validate a capture or return None at each identifiable mismatched launch.

    Partial sections can be joined only after matching the same kernel
    and frozen fixture across runs. A coId is local to a process.
    """

    path = Path(log_path)
    text = path.read_text()
    if ("Capture finished." not in text or not expected or
            re.search(r"==ERROR==|==WARNING==|overflow|dropped|Traceback", text, re.I)):
        raise ValueError("failed, incomplete or overflowed MCU capture")
    if text.count("Capture finished.") != 1 or text.count("BEGIN ") != text.count("Profiling "):
        raise ValueError("inconsistent capture boundaries")
    db = path.with_suffix(".mcu-rep").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(db, uri=True)) as conn:
        rows = conn.execute("SELECT name,coId,submId,procId FROM kernel_info ORDER BY submId").fetchall()
        passes = conn.execute("SELECT DISTINCT gpu_id,pass_id,pid FROM counter_datas ORDER BY pass_id").fetchall()
        info, = conn.execute("SELECT data FROM profile_info").fetchall()
        buses = re.findall(rb"[\da-f]{4}:[\da-f]{2}:[\da-f]{2}\.\d", info[0])
        if buses != [b"0000:ca:00.0"]:
            raise ValueError("unexpected MCU device")
    pids = list(map(int, re.findall(r"started, pid:(\d+)", text)))
    if (not pids or passes != [(0, i, pid) for i, pid in enumerate(pids)]
            or text.count("exit code(0)") != len(pids)):
        raise ValueError("invalid MCU pass provenance")
    records = _PASS.findall(text)
    n = len(expected)
    if len(records) != n * len(pids) or text.count("Profiling ") != len(records):
        raise ValueError("incomplete application replay")
    tokens = [r[0] for r in records[:n]]
    if tokens_expected is not None and tokens != list(map(str, tokens_expected)):
        raise ValueError("unexpected replay tokens")
    if len(set(tokens)) != n or text.count("END ") != len(records):
        raise ValueError("ambiguous replay tokens")
    heads = list(_HEADER.finditer(text))
    if (len(rows) != n or len(heads) != n or len({r[1] for r in rows}) != n
            or len({r[2] for r in rows}) != n or text.count("Section: Command line profiler metrics") != n):
        raise ValueError("ambiguous submissions")
    result = []
    for i, (head, row, key) in enumerate(zip(heads, rows, expected)):
        name, correlation, _, pid = row
        co_id, symbol, grid, block = head.groups()
        for pass_id in range(len(pids)):
            token, _, _, order, number = records[pass_id * n + i]
            if (token, order, number) != (tokens[i], str(i), str(pass_id)):
                raise ValueError("ambiguous application replay order")
        end = heads[i + 1].start() if i + 1 < n else len(text)
        metrics = _parse_section(text[head.end():end])
        # Reject only this submission if its position is unambiguous.
        matched = (pid == pids[0] and correlation == int(co_id) and name == symbol == key.symbol
                   and tuple(map(int, grid.split(","))) == key.grid
                   and tuple(map(int, block.split(","))) == key.block
                   and all(r[1:3] == (key.source_sha256, symbol) for r in records[i::n]))
        result.append(metrics if matched else None)
    return result


def read_capture(log_path, expected: list[Kernel]) -> list[Observation]:
    sections = read_sections(log_path, expected)
    if None in sections:
        raise ValueError("UNMATCHED launch")
    return [Observation(key, combine(row)) for key, row in zip(expected, sections)]


@dataclass(frozen=True)
class Physical:
    """Exactly seven service inputs. Diagnostics cannot enter the predictor."""
    ddr_read: int
    ddr_write: int
    downstream_read: int
    downstream_write: int
    atomic_requests: int
    bank_conflicts: int
    shared_atomics: int

    def __post_init__(self):
        if any(type(v) is not int or not 0 <= v < 2**64 for v in vars(self).values()):
            raise ValueError("invalid physical demand")


def physical(counters: Counters) -> Physical:
    return Physical(**{name: getattr(counters, name) for name in Physical.__annotations__})


@dataclass(frozen=True)
class Binding:
    kernel: Kernel
    dynamic_shared: int
    binary_sha256: str
    arguments_sha256: str
    protocol_sha256: str

    def __post_init__(self):
        if (type(self.dynamic_shared) is not int or self.dynamic_shared < 0
                or not all(re.fullmatch("[0-9a-f]{64}", v) for v in (
                    self.binary_sha256, self.arguments_sha256, self.protocol_sha256))):
            raise ValueError("invalid pass identity")


def join_passes(expected: Binding, parts) -> Physical:
    """Join disjoint, independently ordered validated passes by full identity."""
    merged = {}
    for binding, section in parts:
        if expected != binding or not section or merged.keys() & section.keys():
            raise ValueError("mismatched or duplicate pass")
        if METRICS[5] in section:
            raise ValueError("diagnostics excluded from pricing")
        merged.update(section)
    return physical(combine(merged))
