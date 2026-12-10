"""Committed per-lane baselines and the gate that compares a run with them.

A baseline records what one run of the quick tier measured: programs per test
file (compiled plus loaded from the persistent cache, so the count does not
depend on cache state), the tier total, lowered module size per file, and the
execution seconds (setup plus call time minus backend compile time). It is
committed beside the tests, one file per precision lane, and changes only in a
reviewed diff.

Limits are derived, never stored: a file may use its baseline count times
``COUNT_HEADROOM`` plus ``COUNT_SLACK`` programs, the tier may use the baseline
total times ``TOTAL_HEADROOM``, and execution seconds may reach the baseline
times ``EXEC_MULTIPLE``. Wall time and real-compile counts are never compared
because they measure the cache and the runner.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

COUNT_HEADROOM = 1.15
COUNT_SLACK = 10
TOTAL_HEADROOM = 1.10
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
    probe = summary.get("probe_s") or []
    return {
        "lane": lane,
        "files": files,
        "programs_total": sum(files.values()),
        "lowered_kb": {
            n: round(b / 1024)
            for n, b in sorted(summary.get("module_lowered_bytes", {}).items())
            if n in files
        },
        "exec_s": round(execution_seconds(summary), 1),
        "probe_s": round(sum(probe) / len(probe), 4) if probe else 0.0,
    }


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


def count_limit(baseline_count: int) -> int:
    """Return the programs one file may use given its baseline count.

    Args:
        baseline_count: Programs in the baseline (zero for a new file).

    Returns:
        The derived limit.
    """
    return round(baseline_count * COUNT_HEADROOM + COUNT_SLACK)


@dataclass
class Verdict:
    """Outcome of comparing a run with a baseline.

    Attributes:
        failures: One message per gated quantity over its limit.
        deltas: Rows ``(file, baseline, measured)`` for every file whose count
            differs, including new and removed files.
        measured: Measured quantities: programs, exec_s, exec_ratio, total limit.
    """

    failures: list[str] = field(default_factory=list)
    deltas: list[tuple[str, int, int]] = field(default_factory=list)
    measured: dict = field(default_factory=dict)


def compare(
    baseline: dict,
    summary: dict,
    *,
    exec_multiple: float = EXEC_MULTIPLE,
    use_probe: bool = False,
) -> Verdict:
    """Compare one run with a committed baseline.

    Args:
        baseline: Baseline from ``read_baseline``; empty means nothing to gate.
        summary: A ``--budget-json`` payload of the run.
        exec_multiple: Execution seconds may reach this multiple of the baseline.
        use_probe: Scale the execution seconds by the probe ratio, so a slow
            runner is not read as a slow commit. Needs a probe in both.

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
        if after > count_limit(before):
            verdict.failures.append(
                f"{name} used {after} programs, over its limit of "
                f"{count_limit(before)} (baseline {before}). A numeric value is "
                "probably a static jit key; make it an array."
            )
    total = sum(measured.values())
    total_limit = round(sum(old.values()) * TOTAL_HEADROOM)
    verdict.measured.update(programs=total, programs_limit=total_limit)
    if old and total > total_limit:
        verdict.failures.append(
            f"the tier used {total} programs, over its limit of {total_limit} "
            f"(baseline {sum(old.values())})."
        )
    exec_s = execution_seconds(summary)
    probe = summary.get("probe_s") or []
    if use_probe and probe and baseline.get("probe_s"):
        exec_s *= baseline["probe_s"] / (sum(probe) / len(probe))
    base_exec = baseline.get("exec_s", 0.0)
    verdict.measured.update(exec_s=exec_s, exec_base_s=base_exec)
    if base_exec:
        verdict.measured["exec_ratio"] = exec_s / base_exec
        if exec_s > base_exec * exec_multiple:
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
