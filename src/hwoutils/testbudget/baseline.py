"""Committed per-lane baselines and the gate that compares a run with them.

A baseline records what one run of the quick tier measured. The gated count is
the number of unique programs: distinct lowered modules (hashed without debug
info) sent to the backend by all test processes together. It does not depend on
cache state, worker assignment, the files that ran before, or the runner CPU,
provided hypothesis is seeded. Programs per file are stored and reported with
their changes, but not gated: without ``clear_caches`` a file is charged only
for programs no earlier file on its worker already built. The baseline also
holds lowered module size per file (reported) and the execution seconds
(setup plus call time minus backend compile time), set from the median of
several CI runs.

Limits are derived, never stored: the tier may use the baseline unique programs
times ``UNIQUE_HEADROOM``, and execution seconds may reach the baseline times
``EXEC_MULTIPLE``. Wall time and real-compile counts are never compared because
they measure the cache and the runner.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

UNIQUE_HEADROOM = 1.05
# Hosted runners ran identical work 1.84 times apart in wall time (compile
# seconds included) and 1.38 times apart between CPU types; twice the baseline
# catches gross regressions and leaves room for that spread.
EXEC_MULTIPLE = 2.0


def programs_by_file(summary: dict) -> dict[str, int]:
    """Return programs per test file, compiled plus loaded from the cache.

    Args:
        summary: A ``--budget-json`` payload.

    Returns:
        Programs per module node id.
    """
    loads = summary.get("module_cache_loads", {})
    files = set(summary.get("module_compiles", {})) | set(loads)
    return {
        name: summary.get("module_compiles", {}).get(name, 0) + loads.get(name, 0)
        for name in sorted(files)
    }


def execution_seconds(summary: dict) -> float:
    """Return the tier's execution seconds, backend compile time excluded.

    Args:
        summary: A ``--budget-json`` payload.

    Returns:
        Sum over tests of setup plus call time minus backend compile time [s].
    """
    return float(sum(rec.get("exec_s", 0.0) for rec in summary.get("records", [])))


def make_baseline(summary: dict, lane: str = "") -> dict:
    """Build a baseline from one run.

    Args:
        summary: A ``--budget-json`` payload.
        lane: Precision lane name stored for the reader.

    Returns:
        A JSON-ready baseline.
    """
    files = {n: c for n, c in programs_by_file(summary).items() if c}
    return {
        "lane": lane,
        "files": files,
        "programs_total": sum(files.values()),
        "lowered_kb": {
            n: round(b / 1024)
            for n, b in sorted(summary.get("module_lowered_bytes", {}).items())
            if n in files
        },
        "unique_programs": int(summary.get("unique_programs", 0)),
    }


EXEC_RUNS_MIN = 5


def set_execution_baseline(baseline: dict, summaries: list[dict]) -> dict:
    """Return a baseline with ``exec_s`` set to the median over several runs.

    Execution seconds vary by runner, so one run cannot set the baseline; the
    counts come from ``--budget-baseline-write`` and the seconds from CI runs.

    Args:
        baseline: Baseline with counts.
        summaries: ``--budget-json`` payloads of at least ``EXEC_RUNS_MIN`` runs.

    Returns:
        A copy of the baseline carrying the median execution seconds.

    Raises:
        ValueError: If fewer than ``EXEC_RUNS_MIN`` runs are given.
    """
    if len(summaries) < EXEC_RUNS_MIN:
        raise ValueError(
            f"need at least {EXEC_RUNS_MIN} runs for the execution baseline, "
            f"got {len(summaries)}"
        )
    seconds = sorted(execution_seconds(s) for s in summaries)
    median = seconds[len(seconds) // 2]
    if len(seconds) % 2 == 0:
        median = (seconds[len(seconds) // 2 - 1] + median) / 2
    return {**baseline, "exec_s": round(median, 1)}


def write_baseline(path: Path, baseline: dict) -> None:
    """Write a baseline with stable key order so diffs show only real changes.

    Args:
        path: Baseline file to write.
        baseline: Baseline from ``make_baseline``.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(baseline, indent=1, sort_keys=True) + "\n")


def read_baseline(path: Path) -> dict:
    """Read a baseline file.

    Args:
        path: Baseline file.

    Returns:
        The baseline, or an empty dict when the file does not exist.
    """
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else {}


@dataclass
class Verdict:
    """Outcome of comparing a run with a baseline.

    Attributes:
        failures: One message per gated quantity over its limit.
        deltas: Rows ``(file, baseline, measured)`` for every file whose count
            differs, including new and removed files (reported, not gated).
        measured: Measured quantities: programs, unique, unique_limit, exec_s, ratio.
    """

    failures: list[str] = field(default_factory=list)
    deltas: list[tuple[str, int, int]] = field(default_factory=list)
    measured: dict = field(default_factory=dict)


def compare(
    baseline: dict,
    summary: dict,
    *,
    exec_multiple: float = EXEC_MULTIPLE,
    exec_gate: bool = True,
) -> Verdict:
    """Compare one run with a committed baseline.

    Args:
        baseline: Baseline from ``read_baseline``; empty means nothing to gate.
        summary: A ``--budget-json`` payload of the run.
        exec_multiple: Execution seconds may reach this multiple of the baseline.
        exec_gate: If false, measure execution time without failing on it.

    Returns:
        The verdict: failures, count deltas and measured quantities.
    """
    verdict = Verdict()
    measured = programs_by_file(summary)
    old = baseline.get("files", {})
    for name in sorted(set(old) | {n for n, c in measured.items() if c}):
        before, after = old.get(name, 0), measured.get(name, 0)
        if before != after:
            verdict.deltas.append((name, before, after))
    unique = int(summary.get("unique_programs", 0))
    base_unique = baseline.get("unique_programs")
    limit = round((base_unique or 0) * UNIQUE_HEADROOM)
    verdict.measured.update(
        programs=sum(measured.values()), unique=unique, unique_limit=limit
    )
    if baseline and verdict.measured["programs"] and not unique:
        verdict.failures.append(
            "no program of this run could be identified, so the count of unique "
            "programs says nothing. The hook on the compiler of JAX no longer fits."
        )
    if base_unique is not None and unique > limit:
        top = sorted(verdict.deltas, key=lambda r: r[2] - r[1], reverse=True)[:3]
        where = "; ".join(f"{n} {a} -> {b}" for n, a, b in top)
        verdict.failures.append(
            f"the tier built {unique} unique programs, over its limit of {limit} "
            f"(baseline {base_unique}). A numeric value is probably a static jit "
            f"key; make it an array. Largest per-file increases: {where}."
        )
    exec_s = execution_seconds(summary)
    base_exec = baseline.get("exec_s", 0.0)
    verdict.measured.update(exec_s=exec_s, exec_base_s=base_exec)
    if base_exec:
        verdict.measured["exec_ratio"] = exec_s / base_exec
        if exec_gate and exec_s > base_exec * exec_multiple:
            verdict.failures.append(
                f"execution time {exec_s:.0f} s (setup plus call, backend compile "
                f"excluded) is {exec_s / base_exec:.2f} times the baseline "
                f"{base_exec:.0f} s, over {exec_multiple:g} times."
            )
    return verdict


def format_deltas(deltas: list[tuple[str, int, int]]) -> list[str]:
    """Format count changes, one line each, largest change first.

    Args:
        deltas: Rows from ``Verdict.deltas``.

    Returns:
        Lines such as ``tests/test_a.py: 120 -> 140 (+20)``.
    """
    rows = sorted(deltas, key=lambda row: abs(row[2] - row[1]), reverse=True)
    return [f"{n}: {a} -> {b} ({b - a:+d})" for n, a, b in rows]
