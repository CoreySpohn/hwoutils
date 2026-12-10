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


BASE = baseline.make_baseline(_summary({"a.py": 100, "b.py": 50}), "float64")


@pytest.fixture
def gate(tmp_path, capsys):
    """Return ``run(summary, wall=..., **flags)`` giving ``(exit_status, text)``."""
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


def test_run_matching_the_baseline_passes(gate):
    """Fails if the gate rejects a run that reproduces the committed baseline."""
    status, text = gate(_summary({"a.py": 100, "b.py": 50}))
    assert status == 0
    assert "cold wall time: 500.0 s (reported only" in text


def test_seeded_extra_compiles_fail_the_count_gate(gate):
    """Fails if a numeric static key (40 more programs in one file) passes."""
    status, text = gate(_summary({"a.py": 140, "b.py": 50}))
    assert status == 1
    assert "a.py used 140 programs, over its limit of 125" in text
    assert "a.py: 100 -> 140 (+40)" in text


def test_seeded_slower_execution_fails_the_time_gate(gate):
    """Fails if execution 2.5 times the baseline passes the 2x gate."""
    status, text = gate(_summary({"a.py": 100, "b.py": 50}, exec_s=250.0))
    assert status == 1
    assert "execution time 250 s" in text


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
    warm["cache_loads"] = 150
    assert gate(cold, wall=1500.0)[0] == 0
    assert gate(warm, wall=200.0)[0] == 0
    assert baseline.programs_by_file(cold) == baseline.programs_by_file(warm)


def test_tier_total_catches_small_creep_in_every_file(gate):
    """Fails if per-file headroom lets 24 percent creep through the tier total."""
    status, text = gate(_summary({"a.py": 124, "b.py": 62}))
    assert status == 1
    assert "the tier used 186 programs" in text
    assert "a.py used" not in text


def test_new_file_gets_the_slack_only(gate):
    """Fails if a new file with more than the slack passes without a baseline row."""
    assert gate(_summary({"a.py": 100, "b.py": 50, "c.py": 8}))[0] == 0
    status, text = gate(_summary({"a.py": 100, "b.py": 50, "c.py": 30}))
    assert status == 1
    assert "c.py used 30 programs" in text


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


def test_probe_is_off_unless_requested(gate):
    """Fails if a slow probe changes the verdict without --probe."""
    summary = _summary({"a.py": 100, "b.py": 50}, exec_s=250.0)
    summary["probe_s"] = [0.5]
    base = baseline.make_baseline({**_summary({"a.py": 100}), "probe_s": [0.1]})
    assert base["probe_s"] == 0.1
    assert baseline.compare(BASE, summary).failures
    scaled = baseline.compare(base, summary, use_probe=True)
    assert scaled.measured["exec_s"] == pytest.approx(50.0)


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


def test_time_budget_can_exclude_compile_time(pytester, tmp_path):
    """Fails if a test over its budget only through backend compile still fails."""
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


def test_probe_records_start_and_end(pytester, tmp_path):
    """Fails if --budget-probe records nothing or the probe compiles per test file."""
    _, data = _budget_run(
        pytester, tmp_path, "def test_a():\n    pass\n", "--budget-probe"
    )
    assert len(data["probe_s"]) == 2
    assert all(p > 0 for p in data["probe_s"])
    assert data["module_compiles"].get("test_demo.py", 0) == 0
