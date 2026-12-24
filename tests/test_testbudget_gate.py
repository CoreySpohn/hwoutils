"""Tests for the cache-independent quick-tier gate (baseline, exec time, summary)."""

import importlib.util
import json
from pathlib import Path

import pytest

from hwoutils.testbudget import baseline

pytest_plugins = ["pytester"]

SUMMARY_SCRIPT = Path(__file__).parents[1] / ".github" / "scripts" / "ci_summary.py"

JUNIT = (
    '<testsuites><testsuite name="pytest" tests="1" time="{wall}">'
    '<testcase classname="t" name="test_a" time="1.0"/></testsuite></testsuites>'
)


def _load_summary_script():
    spec = importlib.util.spec_from_file_location(
        "ci_summary_under_test", SUMMARY_SCRIPT
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _summary(files, *, loaded=0, exec_s=100.0, backend_s=30.0, wall=500.0):
    """Return a --budget-json payload: ``files`` maps file to programs compiled."""
    return {
        "compiles": sum(files.values()),
        "unique_programs": sum(files.values()),
        "cache_loads": loaded,
        "backend_s": backend_s,
        "lowered_bytes": 4 * 1024**2,
        "peak_rss_gb": 1.0,
        "wall_s": wall,
        "module_compiles": dict(files),
        "module_cache_loads": {},
        "module_lowered_bytes": {n: 1024 for n in files},
        "records": [{"nodeid": "t::a", "exec_s": exec_s}],
    }


BASE = baseline.set_execution_baseline(
    baseline.make_baseline(_summary({"a.py": 100, "b.py": 50}), "float64"),
    [_summary({}, exec_s=100.0)] * 5,
)


@pytest.fixture
def gate(tmp_path, capsys, monkeypatch):
    """Return ``run(summary, wall=..., **flags)`` giving ``(exit_status, text)``."""
    monkeypatch.delenv("TESTBUDGET_TIMING", raising=False)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    script = _load_summary_script()
    base_path = tmp_path / "baseline.json"
    baseline.write_baseline(base_path, BASE)

    def run(summary, *flags, wall=500.0, with_baseline=True):
        junit = tmp_path / "junit.xml"
        junit.write_text(JUNIT.format(wall=wall))
        budget = tmp_path / "budget.json"
        budget.write_text(json.dumps(summary))
        argv = [str(junit), "--budget-json", str(budget), *flags]
        if with_baseline:
            argv += ["--baseline", str(base_path)]
        capsys.readouterr()
        status = script.main(argv)
        return status, capsys.readouterr().out

    return run


def test_a_count_of_zero_is_a_limit_and_no_count_is_a_failure():
    """Fails if a baseline of zero programs gates nothing, or if a run whose programs
    could not be told apart passes as one with none."""
    run = _summary({"a.py": 5})
    assert baseline.compare({"unique_programs": 0}, run).failures
    lost = {**run, "unique_programs": 0}
    assert baseline.compare(BASE, lost).failures
    assert not any(baseline.compare({}, each).failures for each in (run, lost))


def test_run_matching_the_baseline_passes(gate):
    """Fails if the gate rejects a run that reproduces the committed baseline."""
    status, text = gate(_summary({"a.py": 100, "b.py": 50}))
    assert status == 0
    assert "cold wall time: 500.0 s (reported only" in text


@pytest.mark.parametrize("flags", [(), ("--timing", "report")])
def test_seeded_extra_compiles_fail_the_count_gate(gate, flags):
    """Fails if a numeric static key (40 more unique programs) passes."""
    status, text = gate(_summary({"a.py": 140, "b.py": 50}), *flags)
    assert status == 1
    assert "the tier built 190 unique programs, over its limit of 158" in text
    assert "a.py: 100 -> 140 (+40)" in text


@pytest.mark.parametrize(
    "env, flags, expected",
    [
        (None, (), 1),
        ("report", (), 0),
        ("report", ("--timing", "enforce"), 1),
        ("enforce", ("--timing", "report"), 0),
    ],
)
def test_seeded_slower_execution_follows_timing_mode(
    gate, monkeypatch, env, flags, expected
):
    """Fails if a 2.5x execution regression is hidden or gated in the wrong mode."""
    if env:
        monkeypatch.setenv("TESTBUDGET_TIMING", env)
    status, text = gate(_summary({"a.py": 100, "b.py": 50}, exec_s=250.0), *flags)
    assert status == expected
    assert "2.50 times the baseline" in text
    if expected:
        assert "execution time 250 s" in text
    else:
        assert "reported only (judged on the cluster)" in text
        assert "Over the gate" not in text


def test_execution_report_keeps_measurements_and_unique_gate():
    """Fails if disabling execution failures drops ratios or accepts extra programs."""
    summary = _summary({"a.py": 190}, exec_s=250.0)
    verdict = baseline.compare(BASE, summary, exec_gate=False)
    assert verdict.measured["exec_s"] == 250.0
    assert verdict.measured["exec_base_s"] == 100.0
    assert verdict.measured["exec_ratio"] == 2.5
    assert len(verdict.failures) == 1
    assert "190 unique programs" in verdict.failures[0]


def test_execution_within_the_multiple_passes(gate):
    """Fails if ordinary runner spread (1.8 times) is read as a regression."""
    status, _ = gate(_summary({"a.py": 100, "b.py": 50}, exec_s=180.0))
    assert status == 0


def test_cold_cache_passes_and_matches_a_warm_run(gate):
    """Fails if cache state, compile seconds or a 3x wall time can fail the gate."""
    files = {"a.py": 100, "b.py": 50}
    cold = _summary(files, backend_s=600.0, wall=1500.0)
    warm = _summary({"a.py": 0, "b.py": 0}, backend_s=2.0, wall=200.0)
    warm["module_cache_loads"] = dict(files)
    warm["cache_loads"] = warm["unique_programs"] = 150
    assert gate(cold, wall=1500.0)[0] == 0
    assert gate(warm, wall=200.0)[0] == 0
    assert baseline.programs_by_file(cold) == baseline.programs_by_file(warm)


def test_creep_spread_over_every_file_still_fails_the_total(gate):
    """Fails if 24 percent creep spread across files passes the tier gate."""
    status, text = gate(_summary({"a.py": 124, "b.py": 62}))
    assert status == 1
    assert "the tier built 186 unique programs" in text


def test_order_dependent_file_counts_are_reported_not_gated(gate):
    """Fails if moving programs between files (no clear_caches) fails the job."""
    summary = _summary({"a.py": 60, "b.py": 90})
    summary["unique_programs"] = 150
    status, text = gate(summary)
    assert status == 0
    assert "a.py: 100 -> 60 (-40)" in text


def test_missing_baseline_fails_unless_report_only(gate, tmp_path):
    """Fails if a missing baseline passes silently in gate mode."""
    script = _load_summary_script()
    junit = tmp_path / "junit.xml"
    junit.write_text(JUNIT.format(wall=1))
    budget = tmp_path / "budget.json"
    budget.write_text(json.dumps(_summary({"a.py": 5})))
    argv = [str(junit), "--budget-json", str(budget)]
    argv += ["--baseline", str(tmp_path / "none.json")]
    assert script.main(argv) == 1
    assert script.main([*argv, "--report-only"]) == 0


def test_report_only_never_fails_on_the_gate(gate):
    """Fails if report mode turns a count regression into a red job."""
    status, text = gate(_summary({"a.py": 500, "b.py": 50}), "--report-only")
    assert status == 0
    assert "Over the gate" in text


def test_execution_baseline_needs_five_runs_and_takes_the_median():
    """Fails if one noisy run can set the execution baseline."""
    runs = [_summary({"a.py": 1}, exec_s=e) for e in (90.0, 100.0, 300.0, 95.0, 105.0)]
    base = baseline.set_execution_baseline({"files": {}}, runs)
    assert base["exec_s"] == 100.0
    with pytest.raises(ValueError, match="at least 5"):
        baseline.set_execution_baseline({}, runs[:4])


def test_baseline_reproduces_on_its_own_run():
    """Fails if a baseline built from a run rejects that run, or counts what the
    files do not hold (programs outside any file made 26,868 differ from 27,0xx)."""
    summary = _summary({"a.py": 100, "b.py": 50})
    summary["compiles"] += 168  # compiled in session fixtures, outside any file
    base = baseline.make_baseline(summary, "float64")
    assert base["programs_total"] == 150
    assert base["unique_programs"] == 150
    verdict = baseline.compare(base, summary)
    assert verdict.failures == [] and verdict.deltas == []


def test_skip_fails_the_job(tmp_path, capsys):
    """Fails if a skipped test no longer fails the quick tier."""
    script = _load_summary_script()
    junit = tmp_path / "junit.xml"
    junit.write_text(
        '<testsuite time="1"><testcase classname="t" name="x" time="0.1">'
        '<skipped type="pytest.skip"/></testcase></testsuite>'
    )
    assert script.main([str(junit)]) == 1
    assert script.main([str(junit), "--allow-skips"]) == 0


def test_baseline_is_stable_to_rewrite(tmp_path):
    """Fails if rewriting an unchanged baseline changes bytes (noisy diffs)."""
    path = tmp_path / "b.json"
    baseline.write_baseline(path, BASE)
    first = path.read_bytes()
    baseline.write_baseline(path, baseline.read_baseline(path))
    assert path.read_bytes() == first


# Plugin behaviour: fake backend events stand in for real compiles and cache loads.

EVENTS = """
import time
import jax.monitoring

COMPILE = "/jax/core/compile/backend_compile_duration"
HIT = "/jax/compilation_cache/cache_hits"

def test_a():
    time.sleep(0.3)
    {events}
"""
COLD = "\n    ".join(["jax.monitoring.record_event_duration_secs(COMPILE, 0.05)"] * 4)
WARM = "\n    ".join(
    [
        "jax.monitoring.record_event(HIT)",
        "jax.monitoring.record_event_duration_secs(COMPILE, 0.05)",
    ]
    * 4
)


def _budget_run(pytester, tmp_path, body, *args, table=""):
    pytester.makepyprojecttoml(
        '[project]\nname = "demo"\n[tool.testbudget]\n'
        f"trend = false\nrss_poll_s = 0\n{table}\n"
    )
    pytester.makepyfile(test_demo=body)
    out = tmp_path / "budget.json"
    result = pytester.runpytest_inprocess(
        "-p",
        "no:hwoutils.testing.precision",
        "-p",
        "hwoutils.testbudget.plugin",
        "--rootdir",
        str(pytester.path),
        "--budget-json",
        str(out),
        *args,
    )
    return result, json.loads(out.read_text())


def test_execution_seconds_exclude_backend_compile(pytester, tmp_path):
    """Fails if execution time keeps backend compile seconds, or drops the sleep."""
    _, data = _budget_run(pytester, tmp_path, EVENTS.format(events=COLD))
    rec = data["records"][0]
    assert rec["backend_s"] == pytest.approx(0.2)
    assert rec["exec_s"] == pytest.approx(rec["call_s"] - 0.2, abs=0.01)
    assert rec["exec_s"] >= 0.09


def test_counts_agree_between_cold_and_warm_runs(pytester, tmp_path):
    """Fails if programs per file or execution time depend on cache state."""
    _, cold = _budget_run(pytester, tmp_path, EVENTS.format(events=COLD))
    _, warm = _budget_run(pytester, tmp_path, EVENTS.format(events=WARM))
    assert cold["compiles"] == 4
    assert warm["compiles"] == 0
    assert baseline.programs_by_file(cold) == baseline.programs_by_file(warm)
    assert baseline.programs_by_file(cold) == {"test_demo.py": 4}
    assert warm["cache_loads"] == 4


def test_time_budget_can_exclude_compile_time(pytester, tmp_path, monkeypatch):
    """Fails if a test over its budget only through backend compile still fails."""
    monkeypatch.delenv("TESTBUDGET_TIMING", raising=False)
    body = EVENTS.format(events=COLD).replace("0.3", "0.9").replace("0.05", "0.2")
    table = 'mode = "enforce"\nunit_s = 0.45\nexclude_compile_time = true'
    result, _ = _budget_run(pytester, tmp_path, body, table=table)
    result.assert_outcomes(passed=1)
    result, _ = _budget_run(
        pytester, tmp_path, body, table=table.replace("true", "false")
    )
    result.assert_outcomes(failed=1)


def test_lowered_size_counts_every_module_compiled_or_loaded(pytester, tmp_path):
    """Fails if the lowered module size is missing for a real jit compile."""
    body = (
        "import jax, jax.numpy as jnp\n"
        "def test_a():\n"
        "    jax.jit(lambda x: x * 3.0 + 1.0)(jnp.ones(5))\n"
    )
    _, data = _budget_run(pytester, tmp_path, body)
    assert data["module_lowered_bytes"]["test_demo.py"] > 100
    assert data["lowered_bytes"] >= data["module_lowered_bytes"]["test_demo.py"]


def test_baseline_regeneration_prints_count_deltas(pytester, tmp_path):
    """Fails if rewriting the baseline hides which files changed and by how much."""
    path = tmp_path / "baseline.json"
    flags = ("--budget-baseline", str(path))
    result, _ = _budget_run(
        pytester,
        tmp_path,
        EVENTS.format(events=COLD),
        *flags,
        "--budget-baseline-write",
    )
    result.stdout.fnmatch_lines(
        ["*baseline rewritten; 1 files differ*", "*test_demo.py: 0 -> 4 (+4)*"]
    )
    assert baseline.read_baseline(path)["files"] == {"test_demo.py": 4}
    more = EVENTS.format(
        events=COLD + "\n    jax.monitoring.record_event_duration_secs(COMPILE, 0.1)"
    )
    result, _ = _budget_run(pytester, tmp_path, more, *flags)
    result.stdout.fnmatch_lines(
        ["*baseline unchanged; 1 files differ*", "*test_demo.py: 4 -> 5 (+1)*"]
    )
    assert baseline.read_baseline(path)["files"] == {"test_demo.py": 4}


def test_fingerprints_are_unique_programs_across_requests(pytester, tmp_path):
    """Fails if the same program requested twice is counted as two fingerprints."""
    body = (
        "import jax, jax.numpy as jnp\n"
        "def test_a():\n"
        "    for _ in range(2):\n"
        "        jax.jit(lambda x: x * 3.0 + 1.0)(jnp.ones(5))\n"
        "        jax.clear_caches()\n"
    )
    _, data = _budget_run(
        pytester,
        tmp_path,
        body,
        "--budget-fingerprints",
        "--testbudget-clear-caches",
        "off",
    )
    assert (
        data["module_compiles"]["test_demo.py"]
        + data["module_cache_loads"].get("test_demo.py", 0)
        >= 2
    )
    assert data["unique_programs"] == len(data["fingerprints"])
    assert data["unique_programs"] < data["compiles"] + data["cache_loads"]
    assert set(data["module_fingerprints"]["test_demo.py"]) <= set(data["fingerprints"])


def test_baseline_write_keeps_the_ci_execution_seconds(pytester, tmp_path):
    """Fails if regenerating counts overwrites the median execution seconds."""
    path = tmp_path / "baseline.json"
    baseline.write_baseline(path, {"files": {}, "exec_s": 321.0})
    _budget_run(
        pytester,
        tmp_path,
        EVENTS.format(events=COLD),
        "--budget-baseline",
        str(path),
        "--budget-baseline-write",
    )
    written = baseline.read_baseline(path)
    assert written["exec_s"] == 321.0
    assert written["files"] == {"test_demo.py": 4}


def test_cli_sets_the_execution_baseline_from_runs(tmp_path, capsys):
    """Fails if the exec-baseline command does not write the median in place."""
    from hwoutils.testbudget.cli import main

    path = tmp_path / "b.json"
    baseline.write_baseline(path, {"files": {"a.py": 3}, "unique_programs": 3})
    runs = []
    for i, exec_s in enumerate((10.0, 20.0, 30.0, 40.0, 50.0)):
        run = tmp_path / f"run{i}.json"
        run.write_text(json.dumps(_summary({}, exec_s=exec_s)))
        runs.append(str(run))
    assert main(["exec-baseline", str(path), *runs]) == 0
    assert baseline.read_baseline(path) == {
        "files": {"a.py": 3},
        "unique_programs": 3,
        "exec_s": 30.0,
    }
