"""Tests for the pytest test budget guard (hwoutils.testbudget)."""

import json
import sys
import types

import pytest

from hwoutils.precision import float_dtype
from hwoutils.testbudget import trend
from hwoutils.testbudget.cli import main as cli_main
from hwoutils.testbudget.config import BudgetConfig, load_config
from hwoutils.testbudget.plugin import module_budget_violations

pytest_plugins = ["pytester"]


@pytest.fixture(autouse=True)
def _clear_timing_override(monkeypatch):
    """Let nested pytest sessions choose their own timing policy on CI."""
    monkeypatch.delenv("TESTBUDGET_TIMING", raising=False)


def _run_budget(pytester, *args):
    # A nested run shares the outer process's JAX precision.
    return pytester.runpytest_inprocess(
        "-p", "no:hwoutils.testing.precision", "-p", "hwoutils.testbudget.plugin", *args
    )


@pytest.fixture
def project(pytester, tmp_path):
    """Return a helper that writes a pyproject with a budget table and runs pytest."""
    trend_file = tmp_path / "trend.jsonl"

    def make(table="", body="", args=()):
        pytester.makepyprojecttoml(
            '[project]\nname = "demo"\n[tool.testbudget]\n'
            f'trend_file = "{trend_file}"\nrss_poll_s = 0\n{table}\n'
        )
        pytester.makepyfile(test_demo=body)
        return _run_budget(pytester, *args)

    make.trend_file = trend_file
    return make


SLEEPY = """
import time
def test_sleepy():
    time.sleep(0.3)
"""


def test_subtests_share_one_budget(project, tmp_path):
    """Charge the enclosing call once even when it reports subtests."""
    out = tmp_path / "budget.json"
    body = """
import pytest

@pytest.fixture
def cases(subtests):
    with subtests.test(phase="setup"):
        assert True
    yield range(2)
    with subtests.test(phase="teardown"):
        assert True

def test_cases(cases, subtests):
    for i in cases:
        with subtests.test(i=i):
            assert i < 2
"""
    result = project(body=body, args=("--budget-json", str(out)))
    assert result.ret == 0
    records = json.loads(out.read_text())["records"]
    assert [record["nodeid"] for record in records] == ["test_demo.py::test_cases"]


def test_over_budget_fails_in_enforce_mode(project):
    """Fails if an over-budget unit test passes silently under enforce."""
    result = project('mode = "enforce"\nunit_s = 0.1', SLEEPY)
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["*over its budget of 0.1 s*"])


def test_over_budget_only_reported_in_report_mode(project):
    """Fails if report mode changes the test outcome."""
    result = project("unit_s = 0.1", SLEEPY)
    result.assert_outcomes(passed=1)
    result.stdout.fnmatch_lines(["*violations=1*", "*over budget:*took*"])


def test_tier_marker_selects_budget(project):
    """Fails if a medium marker does not get the medium budget."""
    body = SLEEPY.replace("def test", "import pytest\n@pytest.mark.medium\ndef test")
    result = project('mode = "enforce"\nunit_s = 0.1\nmedium_s = 5', body)
    result.assert_outcomes(passed=1)


@pytest.mark.parametrize(
    "configured, env, args, expected",
    [
        ("", "", (), "report"),
        ("enforce", "", (), "enforce"),
        ("enforce", "report", (), "report"),
        ("", "report", ("--testbudget-timing", "enforce"), "enforce"),
    ],
)
def test_cli_mode_overrides_pyproject(
    project, tmp_path, monkeypatch, configured, env, args, expected
):
    """Fails if timing overrides lose precedence or ignore the effective mode."""
    monkeypatch.setenv("TESTBUDGET_TIMING", env)
    out = tmp_path / "budget.json"
    table = f'mode = "enforce"\nunit_s = 0.1\ntiming_mode = "{configured}"'
    flags = ("--testbudget-mode", "report", "--budget-json", str(out), *args)
    result = project(table, SLEEPY, args=flags)
    assert result.ret == (1 if expected == "enforce" else 0)
    data = json.loads(out.read_text())
    assert data["mode"] == "report"
    assert data["timing_mode"] == expected
    assert data["timing_violations"] == ["test_demo.py::test_sleepy"]


def test_invalid_timing_environment_raises(monkeypatch, pytestconfig):
    """Fails if a typo in the timing override silently disables enforcement."""
    from hwoutils.testbudget.plugin import BudgetGuard

    monkeypatch.setenv("TESTBUDGET_TIMING", "enforced")
    with pytest.raises(ValueError, match="TESTBUDGET_TIMING"):
        BudgetGuard(pytestconfig)


@pytest.mark.parametrize("mode, timing", [("enforce", "report"), ("report", "enforce")])
def test_compile_budget_marker_counts_distinct_programs(
    project, tmp_path, monkeypatch, mode, timing
):
    """Fails if reporting time changes the compile gate or vice versa."""
    monkeypatch.setenv("TESTBUDGET_TIMING", timing)
    body = """
import jax, jax.numpy as jnp, functools, pytest

@pytest.mark.time_budget(0)
def test_timed():
    pass

@pytest.mark.compile_budget(1)
def test_static_keys():
    @functools.partial(jax.jit, static_argnums=0)
    def scale(k, x):
        return x * k
    x = jnp.ones(3)
    for k in (2, 3, 4):
        scale(k, x)

@pytest.mark.time_budget(0)
@pytest.mark.compile_budget(0)
def test_both():
    jax.monitoring.record_event_duration_secs(
        "/jax/core/compile/backend_compile_duration", 1.0
    )
"""
    out = tmp_path / "budget.json"
    result = project(f'mode = "{mode}"', body, args=("--budget-json", str(out)))
    result.assert_outcomes(passed=1, failed=2)
    result.stdout.fnmatch_lines(["*compiled [345] programs*"])
    data = json.loads(out.read_text())
    assert {r["nodeid"]: r["passed"] for r in data["records"]} == {
        "test_demo.py::test_static_keys": mode == "report",
        "test_demo.py::test_timed": timing == "report",
        "test_demo.py::test_both": False,
    }
    assert data["timing_violations"] == [
        "test_demo.py::test_both",
        "test_demo.py::test_timed",
    ]
    assert len(data["violations"]) == 4
    assert any("test_timed: testbudget:" in v for v in data["violations"])


def test_module_compile_budget_fails_module_teardown(project, monkeypatch):
    """Fails if a per-module compile budget does not turn into an error."""
    monkeypatch.setenv("TESTBUDGET_TIMING", "report")
    body = """
import jax, jax.numpy as jnp

def test_a():
    x = jnp.ones(2)
    jax.jit(lambda x: x + 1)(x)
    jax.jit(lambda x: x + 2)(x)
"""
    result = project('mode = "enforce"\nmodule_compile_budget = 1', body)
    result.assert_outcomes(passed=1, errors=1)
    result.stdout.fnmatch_lines(["*test_demo.py compiled * programs*"])


FAKE_EVENTS = """
import jax.monitoring

COMPILE = "/jax/core/compile/backend_compile_duration"
HIT = "/jax/compilation_cache/cache_hits"

def test_a():
    jax.monitoring.record_event_duration_secs(COMPILE, 2.0)
    jax.monitoring.record_event_duration_secs(COMPILE, 0.5)
    jax.monitoring.record_event(HIT)
    jax.monitoring.record_event_duration_secs(COMPILE, 9.0)
    jax.monitoring.record_event_duration_secs(COMPILE, 1.0)
"""


def test_compile_seconds_exclude_cache_hits(project):
    """Fails if a cache load is counted as a compile or its time is added."""
    result = project("", FAKE_EVENTS, args=("--budget-report",))
    result.assert_outcomes(passed=1)
    result.stdout.fnmatch_lines(
        ["*compiles=3 violations=0 compile_s=3.5", "*3*3.5 s  test_demo.py"]
    )


def test_summary_line_keeps_field_order_and_appends_compile_s(project, precision):
    """Fails if compile_s is not appended after the existing summary fields."""
    result = project("", "def test_a():\n    pass\n")
    result.stdout.fnmatch_lines(
        [
            "mode=report tests=1 wall=*s peak_rss=*GiB compiles=* violations=0 "
            "compile_s=*"
        ]
    )
    assert float_dtype() == precision


def test_module_compile_seconds_fails_in_enforce_mode(project):
    """Fails if a module over its compile-seconds budget is not an error."""
    result = project('mode = "enforce"\nmodule_compile_seconds = 1', FAKE_EVENTS)
    result.assert_outcomes(passed=1, errors=1)
    result.stdout.fnmatch_lines(["*test_demo.py spent 3.5 s compiling 3 programs*"])


@pytest.mark.parametrize("mode", ["report", "enforce"])
def test_module_compile_seconds_only_reported_in_report_mode(
    project, monkeypatch, mode
):
    """Fails if report mode changes the outcome of a compile-seconds violation."""
    monkeypatch.setenv("TESTBUDGET_TIMING", "report")
    result = project(f'mode = "{mode}"\nmodule_compile_seconds = 1', FAKE_EVENTS)
    result.assert_outcomes(passed=1)
    result.stdout.fnmatch_lines(["*violations=1*", "*over budget:*spent 3.5 s*"])


def test_module_compile_seconds_per_file_override(project):
    """Fails if the per-file value does not override the global budget."""
    table = (
        'mode = "enforce"\nmodule_compile_seconds = 1\n'
        'module_compile_seconds_by_file = {"test_demo.py" = 10}'
    )
    result = project(table, FAKE_EVENTS)
    result.assert_outcomes(passed=1)


def test_reentrant_hits_pair_with_their_durations():
    """Fails if nested cache loads leave a hit unpaired and count a false compile."""
    from hwoutils.testbudget import compiles

    compiles.reset_pending()
    before = compiles.compile_count()
    compiles._on_event(compiles._CACHE_HIT)
    compiles._on_event(compiles._CACHE_HIT)
    compiles._on_duration(compiles._BACKEND_COMPILE, 1.0)
    compiles._on_duration(compiles._BACKEND_COMPILE, 1.0)
    assert compiles.compile_count() == before
    compiles._on_duration(compiles._BACKEND_COMPILE, 1.0)
    assert compiles.compile_count() == before + 1


def test_stranded_hit_does_not_leak_across_tests(project):
    """Fails if a hit whose duration never arrived hides the next test's compile."""
    body = """
import jax.monitoring

def test_a():
    jax.monitoring.record_event("/jax/compilation_cache/cache_hits")

def test_b():
    jax.monitoring.record_event_duration_secs(
        "/jax/core/compile/backend_compile_duration", 1.0
    )
"""
    result = project("", body)
    result.stdout.fnmatch_lines(["*compiles=1 violations=0 compile_s=1.0"])


SPLIT = """
import jax.monitoring

def _compile():
    jax.monitoring.record_event_duration_secs(
        "/jax/core/compile/backend_compile_duration", 2.0
    )

def test_a():
    _compile()

def test_b():
    _compile()
"""


@pytest.mark.parametrize(
    "module_mode, timing, count_limit, expected",
    [
        ("enforce", "report", 1, 1),
        ("report", "enforce", 1, 1),
        ("enforce", "report", 2, 0),
        ("report", "report", 1, 0),
    ],
)
def test_xdist_module_budget_uses_totals_across_workers(
    project, tmp_path, module_mode, timing, count_limit, expected
):
    """Fails if a module split over workers is judged on one worker's share."""
    pytest.importorskip("xdist")
    table = (
        f'module_mode = "{module_mode}"\ntiming_mode = "{timing}"\n'
        f"module_compile_seconds = 3\nmodule_compile_budget = {count_limit}"
    )
    serial = project(table, SPLIT)
    serial.assert_outcomes(passed=2, errors=expected)
    out = tmp_path / "budget.json"
    flags = ("-n", "2", "--dist", "load", "--budget-json", str(out))
    split = project(table, SPLIT, args=flags)
    assert split.ret == expected
    data = json.loads(out.read_text())
    assert data["timing_mode"] == timing
    assert data["timing_violations"] == []
    messages = data["violations"]
    assert any("test_demo.py spent 4.0 s compiling 2 programs" in m for m in messages)
    if count_limit == 1:
        assert any("test_demo.py compiled 2 programs" in m for m in messages)
    else:
        assert len(messages) == 1


def test_background_cache_load_spanning_a_test_boundary_is_excluded(project):
    """Fails if a background cache load spanning a boundary counts as a compile."""
    body = """
import threading
import jax.monitoring

release = threading.Event()
started = threading.Event()

def _load():
    jax.monitoring.record_event("/jax/compilation_cache/cache_hits")
    started.set()
    release.wait(10)
    jax.monitoring.record_event_duration_secs(
        "/jax/core/compile/backend_compile_duration", 1.0
    )

thread = threading.Thread(target=_load)

def test_a():
    thread.start()
    assert started.wait(10)

def test_b():
    release.set()
    thread.join(10)
"""
    result = project("", body)
    result.assert_outcomes(passed=2)
    result.stdout.fnmatch_lines(["*compiles=0 violations=0 compile_s=0.0"])


def test_same_basename_in_two_directories_is_two_modules(pytester, tmp_path):
    """Fails if modules sharing a file name merge into one budget under xdist."""
    pytest.importorskip("xdist")
    pytester.makepyprojecttoml(
        '[project]\nname = "demo"\n[tool.testbudget]\n'
        f'trend_file = "{tmp_path / "t.jsonl"}"\nrss_poll_s = 0\n'
        'mode = "enforce"\nmodule_compile_seconds = 3\n'
        'module_compile_seconds_by_file = {"test_same.py" = 3}\n'
    )
    for sub in ("a", "b"):
        pytester.mkpydir(sub)
        (pytester.path / sub / "test_same.py").write_text(SPLIT.split("def test_b")[0])
    result = _run_budget(pytester, "-n", "2", "--dist", "load")
    result.assert_outcomes(passed=2)
    assert result.ret == 0


def _two_modules(pytester, tmp_path, table):
    pytester.makepyprojecttoml(
        '[project]\nname = "demo"\n[tool.testbudget]\n'
        f'trend_file = "{tmp_path / "t.jsonl"}"\nrss_poll_s = 0\n{table}\n'
    )
    (pytester.path / "sub").mkdir(exist_ok=True)
    (pytester.path / "sub" / "__init__.py").touch()
    (pytester.path / "sub" / "test_m.py").write_text(SPLIT)
    return _run_budget(pytester)


def test_by_file_key_matches_basename_of_nested_module(pytester, tmp_path):
    """Fails if a bare file name stops matching a module in a subdirectory."""
    table = 'mode = "enforce"\nmodule_compile_seconds_by_file = {"test_m.py" = 1}'
    result = _two_modules(pytester, tmp_path, table)
    result.assert_outcomes(passed=2, errors=1)


def test_by_file_relative_path_wins_over_basename(pytester, tmp_path):
    """Fails if the bare file name overrides the relative path key."""
    loose = 'module_compile_seconds_by_file = {"sub/test_m.py" = 10, "test_m.py" = 1}'
    result = _two_modules(pytester, tmp_path, 'mode = "enforce"\n' + loose)
    result.assert_outcomes(passed=2)
    tight = 'module_compile_seconds_by_file = {"sub/test_m.py" = 1, "test_m.py" = 10}'
    result = _two_modules(pytester, tmp_path, 'mode = "enforce"\n' + tight)
    result.assert_outcomes(passed=2, errors=1)
    for budget, over in ((1, 1), (9, 0)):  # the same for programs, without a session
        programs = {"sub/test_m.py": budget, "test_m.py": 10 - budget}
        config = BudgetConfig(module_compile_budget_by_file=programs)
        counts, _ = module_budget_violations(config, "sub/test_m.py", 5, 0.0)
        assert len(counts) == over


def test_revisit_violation_is_listed_once(pytester, tmp_path):
    """Fails if a module checked at two teardowns lists its violation twice."""
    pytester.makepyprojecttoml(
        '[project]\nname = "demo"\n[tool.testbudget]\n'
        f'trend_file = "{tmp_path / "t.jsonl"}"\nrss_poll_s = 0\n'
        "module_compile_seconds = 1\n"
    )
    pytester.makeconftest(
        "def pytest_collection_modifyitems(items):\n"
        "    order = ['test_a', 'test_b1', 'test_b']\n"
        "    items.sort(key=lambda i: order.index(i.name))\n"
    )
    pytester.makepyfile(test_a=SPLIT, test_other="def test_b1():\n    pass\n")
    result = _run_budget(pytester)
    result.stdout.fnmatch_lines(["*violations=1 *"])


def test_module_revisits_are_judged_cumulatively(pytester, tmp_path):
    """Fails if a module run in two fixture lifetimes passes on each part alone."""
    pytester.makepyprojecttoml(
        '[project]\nname = "demo"\n[tool.testbudget]\n'
        f'trend_file = "{tmp_path / "t.jsonl"}"\nrss_poll_s = 0\n'
        'mode = "enforce"\nmodule_compile_seconds = 3\n'
    )
    pytester.makeconftest(
        "def pytest_collection_modifyitems(items):\n"
        "    order = ['test_a1', 'test_b1', 'test_a2']\n"
        "    items.sort(key=lambda i: order.index(i.name))\n"
    )
    pytester.makepyfile(
        test_a=SPLIT.replace("test_a", "test_a1").replace("test_b", "test_a2"),
        test_b="def test_b1():\n    pass\n",
    )
    result = _run_budget(pytester)
    result.assert_outcomes(passed=3, errors=1)
    result.stdout.fnmatch_lines(["*test_a.py spent 4.0 s*"])


def test_clear_caches_is_opt_in(project, monkeypatch):
    """Fails if the module fixture clears caches without the config switch."""
    import hwoutils.testbudget.plugin as plugin

    calls = []
    monkeypatch.setattr(plugin, "clear_jax_caches", lambda: calls.append(1))
    project("", "def test_a():\n    pass\n")
    assert calls == []
    project("clear_caches = true", "def test_a():\n    pass\n")
    assert calls == [1]


def test_rss_ceiling_stops_session(project):
    """Fails if a session over the memory ceiling keeps running."""
    body = "def test_a():\n    pass\ndef test_b():\n    pass\n"
    result = project("rss_ceiling_gb = 0.001", body)
    assert result.ret == 97
    result.stdout.fnmatch_lines(["*passed the 0.0 GiB ceiling*"])


def test_rss_growth_reported(project):
    """Fails if a test that allocates memory is missing from the growth report."""
    body = (
        "keep = []\n"
        "def test_big():\n"
        "    buf = bytearray(200 * 1024**2)\n"
        "    buf[::4096] = b'x' * len(buf[::4096])\n"
        "    keep.append(buf)\n"
    )
    result = project("rss_growth_report_mb = 50", body, args=("--budget-report",))
    result.stdout.fnmatch_lines(["*MiB  *test_big*"])


def test_trend_line_is_written(project):
    """Fails if a session does not append one parseable summary line."""
    project("", "def test_a():\n    pass\n")
    lines = project.trend_file.read_text().splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["library"] == "demo"
    assert rec["tests"] == 1
    assert rec["slowest"][0][0].endswith("test_a")


def test_compile_cache_dir_gets_gitignore(pytester, project):
    """Fails if the persistent cache directory is not self-ignoring."""
    project("compile_cache = true", "def test_a():\n    pass\n")
    assert (pytester.path / ".jax_cache" / ".gitignore").read_text() == "*\n"


def test_unknown_config_key_is_an_error(tmp_path):
    """Fails if a misspelled key silently leaves a budget at its default."""
    (tmp_path / "pyproject.toml").write_text("[tool.testbudget]\nunit_secs = 1\n")
    with pytest.raises(ValueError, match="unit_secs"):
        load_config(tmp_path)


def test_xdist_workers_are_aggregated(project, tmp_path):
    """Fails if worker results are lost from the controller summary."""
    pytest.importorskip("xdist")
    body = "def test_b():\n    pass\ndef test_a():\n    pass\n"
    out = tmp_path / "budget.json"
    result = project("unit_s = 0", body, args=("-n", "2", "--budget-json", str(out)))
    result.assert_outcomes(passed=2)
    assert json.loads(project.trend_file.read_text())["tests"] == 2
    assert json.loads(out.read_text())["timing_violations"] == [
        "test_demo.py::test_a",
        "test_demo.py::test_b",
    ]


def _rec(wall, args="x"):
    return {
        "wall_s": wall,
        "peak_rss_gb": 1.0,
        "compiles": 10,
        "tests": 5,
        "args": args,
    }


def test_growth_flag_needs_20_percent_over_prior_mean():
    """Fails if growth is flagged below 20 percent or missed above it."""
    history = [_rec(10.0)] * 5
    assert trend.growth_flags([*history, _rec(11.5)]) == {}
    assert set(trend.growth_flags([*history, _rec(13.0)])) == {"wall_s"}


def test_growth_compares_only_matching_invocations():
    """Fails if a one-file run is compared against full-suite runs."""
    history = [_rec(100.0, "all")] * 5
    assert trend.growth_flags([*history, _rec(1.0, "one"), _rec(2.0, "one")]) == {}


def test_cli_exit_code_follows_flags(tmp_path, capsys):
    """Fails if the CLI does not print the table and exit 1 on a flag."""
    path = tmp_path / "lib.jsonl"
    for rec in [*[_rec(10.0)] * 4, _rec(20.0)]:
        trend.append_record(path, {**rec, "time": "2026-01-01T00:00:00", "sha": "abc"})
    assert cli_main(["trend", str(path)]) == 1
    assert "FLAG wall_s" in capsys.readouterr().out


@pytest.mark.parametrize("tier", ["unit", "slow"])
def test_watchdog_kills_a_runaway_test(pytester, tier):
    """Fails if a single test that never returns can exceed the ceiling unnoticed,
    also where only slow tests have one."""
    pytester.makepyprojecttoml(
        '[project]\nname = "demo"\n[tool.testbudget]\ntrend = false\n'
        f"rss_ceiling_gb = {100 if tier == 'unit' else 0}\n"
        "slow_rss_ceiling_gb = 100\nrss_poll_s = 0.05\n"
    )
    mark = "@pytest.mark.slow\n" if tier == "slow" else ""
    # Memory passes the ceiling once the test runs, however slow the start is.
    pytester.makepyfile(
        test_demo="import pytest, time\nfrom hwoutils.testbudget import plugin\n"
        f"{mark}def test_hang():\n"
        "    plugin.current_rss_bytes = lambda: 10**12\n    time.sleep(20)\n"
    )
    result = pytester.runpytest_subprocess("-p", "hwoutils.testbudget.plugin")
    assert result.ret == 97
    result.stderr.fnmatch_lines(["*ceiling during*test_hang*"])


SINGLE_USE_FIXTURE = """
import time
import pytest

@pytest.fixture
def built():
    time.sleep(0.4)
    return 1

def test_uses_built(built):
    assert built == 1
"""


def test_single_use_fixture_setup_counts_against_its_test(project):
    """Fails if moving work into a one-test fixture escapes the tier budget."""
    table = 'mode = "enforce"\nunit_s = 0.2\ncharge_fixture_setup = true'
    result = project(table, SINGLE_USE_FIXTURE)
    result.assert_outcomes(passed=1)
    assert result.ret != 0
    result.stdout.fnmatch_lines(
        ["*over budget:*test_uses_built*with its share of fixture setup*'built'*"]
    )
    off = project('mode = "enforce"\nunit_s = 0.2', SINGLE_USE_FIXTURE)
    assert off.ret == 0


@pytest.mark.parametrize(
    "mode, timing, expected", [("enforce", "report", 0), ("report", "enforce", 1)]
)
def test_fixture_charge_follows_timing_mode(
    project, tmp_path, monkeypatch, mode, timing, expected
):
    """Fails if fixture charges use the general mode or miss the rerun list."""
    monkeypatch.setenv("TESTBUDGET_TIMING", timing)
    out = tmp_path / "budget.json"
    table = f'mode = "{mode}"\nunit_s = 0.2\ncharge_fixture_setup = true'
    result = project(table, SINGLE_USE_FIXTURE, args=("--budget-json", str(out)))
    assert result.ret == expected
    result.stdout.fnmatch_lines(["*violations=1*"])
    assert json.loads(out.read_text())["timing_violations"] == [
        "test_demo.py::test_uses_built"
    ]


SHARED_FIXTURE = """
import fake_clock
import pytest

@pytest.fixture(scope="module")
def built():
    fake_clock.advance(0.4)
    return 1

@pytest.mark.parametrize("k", range(4))
def test_uses_built(built, k):
    assert built == 1
"""


def test_shared_fixture_setup_is_split_among_its_users(project, tmp_path, fake_clock):
    """Fails if a fixture shared by four tests charges its whole setup to one."""
    out = tmp_path / "budget.json"
    table = 'mode = "enforce"\nunit_s = 0.2\ncharge_fixture_setup = true'
    result = project(table, SHARED_FIXTURE, args=("--budget-json", str(out)))
    result.assert_outcomes(passed=4)
    assert result.ret == 0
    shares = [r["setup_share_s"] for r in json.loads(out.read_text())["records"]]
    assert len(shares) == 4
    assert shares == pytest.approx([0.1] * 4)


DYNAMIC_FIXTURE = """
import time
import pytest

@pytest.fixture
def inner():
    time.sleep(0.4)

@pytest.fixture
def outer(request):
    request.getfixturevalue("inner")

def test_uses_outer(outer):
    pass
"""


def test_fixture_pulled_in_by_name_lookup_is_charged(project):
    """Fails if getfixturevalue hides a fixture's setup from the test using it."""
    table = 'mode = "enforce"\nunit_s = 0.2\ncharge_fixture_setup = true'
    result = project(table, DYNAMIC_FIXTURE)
    assert result.ret != 0
    result.stdout.fnmatch_lines(["*test_uses_outer*'inner'*"])


def test_xdist_fixture_charge_fails_the_session(project, tmp_path):
    """Fails if a fixture charge found on a worker leaves the session green."""
    pytest.importorskip("xdist")
    table = 'timing_mode = "enforce"\nunit_s = 0.2\ncharge_fixture_setup = true'
    out = tmp_path / "budget.json"
    result = project(
        table, SINGLE_USE_FIXTURE, args=("-n", "2", "--budget-json", str(out))
    )
    assert result.ret == 1
    result.stdout.fnmatch_lines(["*over budget:*with its share of fixture setup*"])
    assert json.loads(out.read_text())["timing_violations"] == [
        "test_demo.py::test_uses_built"
    ]


TIER_MARKS = """
import pytest

@pytest.mark.medium
def test_no_reason():
    pass

@pytest.mark.medium(reason="one study, both executors")
def test_keyword_reason():
    pass

@pytest.mark.slow("200 worlds")
def test_positional_reason():
    pass
"""


def test_tier_mark_without_reason_is_a_violation(project, monkeypatch):
    """Fails if a medium mark with no reason passes when reasons are required."""
    monkeypatch.setenv("TESTBUDGET_TIMING", "report")
    result = project('mode = "enforce"\nrequire_tier_reason = true', TIER_MARKS)
    result.assert_outcomes(passed=2, failed=1)
    result.stdout.fnmatch_lines(["*test_no_reason*medium mark gives no reason*"])
    assert project('mode = "enforce"', TIER_MARKS).ret == 0


def test_module_mode_reports_while_tests_are_enforced(project):
    """Fails if module_mode cannot keep module count budgets report-only."""
    table = 'mode = "enforce"\nmodule_mode = "report"\nmodule_compile_budget = 1'
    result = project(table, FAKE_EVENTS)
    result.assert_outcomes(passed=1)
    assert result.ret == 0
    result.stdout.fnmatch_lines(
        ["*violations=1*", "*over budget:*compiled 4 programs*"]
    )
    strict = project('module_mode = "enforce"\nmodule_compile_budget = 1', FAKE_EVENTS)
    strict.assert_outcomes(passed=1, errors=1)


@pytest.mark.parametrize("key", ["module_mode", "timing_mode"])
def test_mode_override_must_be_known(tmp_path, key):
    """Fails if a misspelt mode override is accepted silently."""
    (tmp_path / "pyproject.toml").write_text(f'[tool.testbudget]\n{key} = "enforced"\n')
    with pytest.raises(ValueError, match=key):
        load_config(tmp_path)


def test_budget_json_and_tier_counts(project, tmp_path):
    """Fails if the JSON dump or the tier line loses module compiles or tiers."""
    out = tmp_path / "sub" / "budget.json"
    result = project("", FAKE_EVENTS + TIER_MARKS, args=("--budget-json", str(out)))
    result.stdout.fnmatch_lines(["tiers: unit=1 medium=2 slow=1"])
    data = json.loads(out.read_text())
    assert data["module_compiles"] == {"test_demo.py": 3}
    assert data["module_compile_s"]["test_demo.py"] == pytest.approx(3.5)
    assert data["tiers"] == {"unit": 1, "medium": 2, "slow": 1}
    assert len(data["records"]) == 4
    assert "fixtures" not in data["records"][0]
    trend_line = json.loads(project.trend_file.read_text().splitlines()[-1])
    assert trend_line["tiers"] == {"unit": 1, "medium": 2, "slow": 1}


@pytest.fixture
def fake_clock(monkeypatch):
    """Drive the plugin's timer by hand so fixture setup costs exact seconds.

    Nested test files ``import fake_clock`` and call ``fake_clock.advance(s)``
    where a real run would sleep. The plugin reads ``time.perf_counter`` from its
    own ``time`` name, which is replaced here, so every duration it records is the
    sum of the advances and no machine load can change an assertion.
    """
    from hwoutils.testbudget import plugin

    now = [0.0]

    def advance(seconds):
        now[0] += seconds

    monkeypatch.setattr(
        plugin, "time", types.SimpleNamespace(perf_counter=lambda: now[0])
    )
    module = types.ModuleType("fake_clock")
    module.advance = advance
    monkeypatch.setitem(sys.modules, "fake_clock", module)
    return module


CHARGED = 'mode = "enforce"\nunit_s = 0.2\ncharge_fixture_setup = true'


def _charges(project, tmp_path, body):
    out = tmp_path / "charges.json"
    result = project(
        CHARGED, body, args=("--budget-json", str(out), "-p", "no:randomly")
    )
    records = json.loads(out.read_text())["records"]
    return result, {r["nodeid"].split("::")[-1]: r["setup_share_s"] for r in records}


OVERRIDE_CHAIN = """
import time
import pytest

@pytest.fixture
def costly():
    time.sleep(0.4)

class TestChild:
    @pytest.fixture
    def costly(self, costly):
        return 1

    def test_uses_child(self, costly):
        pass
"""


def test_override_parent_setup_is_charged(project, tmp_path):
    """Fails if a fixture overriding its own name hides the parent's setup."""
    result, shares = _charges(project, tmp_path, OVERRIDE_CHAIN)
    assert result.ret != 0
    assert shares["test_uses_child"] > 0.35


NESTED_BOTH_NAMED = """
import fake_clock
import pytest

@pytest.fixture
def inner():
    fake_clock.advance(0.3)

@pytest.fixture
def outer(request):
    request.getfixturevalue("inner")

def test_both(outer, inner):
    pass
"""


def test_nested_dynamic_setup_is_charged_once(project, tmp_path, fake_clock):
    """Fails if a fixture set up inside another is charged twice to one test."""
    _, shares = _charges(project, tmp_path, NESTED_BOTH_NAMED)
    assert shares["test_both"] == pytest.approx(0.3)


SHARED_INNER = """
import fake_clock
import pytest

@pytest.fixture(scope="module")
def inner():
    fake_clock.advance(0.3)

@pytest.fixture
def outer(request):
    request.getfixturevalue("inner")

def test_a(outer):
    pass

def test_b(outer):
    pass
"""


def test_shared_inner_behind_dynamic_wrappers_is_split(project, tmp_path, fake_clock):
    """Fails if a shared fixture reached by name lookup charges only its first user."""
    result, shares = _charges(project, tmp_path, SHARED_INNER)
    assert result.ret == 0
    assert shares["test_a"] == pytest.approx(0.15)
    assert shares["test_b"] == pytest.approx(0.15)


BODY_LOOKUP = """
import fake_clock
import pytest

@pytest.fixture(scope="module")
def costly():
    fake_clock.advance(0.3)

def test_first(request):
    request.getfixturevalue("costly")

def test_second(costly):
    pass
"""


def test_fixture_set_up_in_a_test_body_is_not_charged_again(
    project, tmp_path, fake_clock
):
    """Fails if setup already inside one test's call time is charged to another."""
    _, shares = _charges(project, tmp_path, BODY_LOOKUP)
    assert shares["test_second"] == pytest.approx(0.0)


def test_rerun_attempts_count_as_one_user():
    """Fails if two attempts of one test halve that test's fixture share."""
    from hwoutils.testbudget.plugin import fixture_charges

    records = [
        {"nodeid": "t.py::a", "call_s": 0.0, "fixtures": [1]},
        {"nodeid": "t.py::a", "call_s": 0.0, "fixtures": [1]},
    ]
    fixture_charges(records, {1: {"name": "f", "scope": "module", "setup_s": 0.3}})
    assert [r["setup_share_s"] for r in records] == [0.3, 0.3]


def test_items_with_a_fixture_request_attribute_are_charged():
    """Fails if an item that keeps its request as fixture_request is skipped."""
    from types import SimpleNamespace

    from hwoutils.testbudget.plugin import _resolved_fixturedefs

    fd = SimpleNamespace(argname="costly", argnames=())
    request = SimpleNamespace(_fixture_defs={"costly": fd})
    item = SimpleNamespace(
        fixture_request=request, session=SimpleNamespace(_fixturemanager=None)
    )
    assert _resolved_fixturedefs(item) == [fd]


def test_module_program_budget_counts_cache_loads(project, tmp_path):
    """Fails if a warm cache lets a module pass a program budget it fails cold."""
    out = tmp_path / "loads.json"
    table = 'mode = "enforce"\nmodule_compile_budget = 3'
    result = project(table, FAKE_EVENTS, args=("--budget-json", str(out)))
    result.assert_outcomes(passed=1, errors=1)
    result.stdout.fnmatch_lines(["*compiled 4 programs (1 from the cache)*"])
    assert json.loads(out.read_text())["module_cache_loads"] == {"test_demo.py": 1}


DYNAMIC_OVERRIDE = """
import time
import pytest

@pytest.fixture
def costly():
    time.sleep(0.4)

class TestChild:
    @pytest.fixture
    def costly(self, request):
        return request.getfixturevalue("costly")

    def test_uses_child(self, costly):
        pass
"""


def test_parent_reached_by_name_lookup_in_an_override_is_charged(project, tmp_path):
    """Fails if an override that looks its parent up by name hides the parent."""
    result, shares = _charges(project, tmp_path, DYNAMIC_OVERRIDE)
    assert result.ret != 0
    assert shares["test_uses_child"] > 0.35


CACHED_DYNAMIC_DEPENDENCY = """
import fake_clock
import pytest

@pytest.fixture(scope="module")
def inner():
    fake_clock.advance(0.3)

@pytest.fixture(scope="module")
def outer(request):
    request.getfixturevalue("inner")

def test_a(outer):
    pass

def test_b(outer):
    pass
"""


def test_cached_fixture_shares_what_it_set_up_inside(project, tmp_path, fake_clock):
    """Fails if a later user of a cached fixture escapes what it pulled in."""
    result, shares = _charges(project, tmp_path, CACHED_DYNAMIC_DEPENDENCY)
    assert result.ret == 0
    assert shares["test_a"] == pytest.approx(0.15)
    assert shares["test_b"] == pytest.approx(0.15)


def test_users_are_taken_before_another_plugin_tears_down(pytester, tmp_path):
    """Fails if a teardown hook that finishes fixtures early erases the charge."""
    pytester.makepyprojecttoml(
        '[project]\nname = "demo"\n[tool.testbudget]\nrss_poll_s = 0\n'
        f'trend_file = "{tmp_path / "t.jsonl"}"\n{CHARGED}\n'
    )
    pytester.makeconftest(
        """
import pytest

@pytest.hookimpl(tryfirst=True)
def pytest_runtest_teardown(item, nextitem):
    item.session._setupstate.teardown_exact(None)
"""
    )
    pytester.makepyfile(test_demo=SINGLE_USE_FIXTURE)
    result = _run_budget(pytester)
    assert result.ret != 0
    result.stdout.fnmatch_lines(["*with its share of fixture setup*'built'*"])


def test_cache_load_is_counted_when_its_duration_closes_it():
    """Fails if a load counts at its hit event instead of with its duration."""
    import jax.monitoring

    from hwoutils.testbudget import compiles

    compiles.install()
    compiles.reset_pending()
    before = compiles.cache_hit_count()
    jax.monitoring.record_event("/jax/compilation_cache/cache_hits")
    assert compiles.cache_hit_count() == before
    jax.monitoring.record_event_duration_secs(
        "/jax/core/compile/backend_compile_duration", 0.1
    )
    assert compiles.cache_hit_count() == before + 1


ALREADY_CACHED_DEPENDENCY = """
import fake_clock
import pytest

@pytest.fixture(scope="module")
def inner():
    fake_clock.advance(0.3)

@pytest.fixture(scope="module")
def outer(request):
    request.getfixturevalue("inner")

def test_a(inner):
    pass

def test_b(outer):
    pass

def test_c(outer):
    pass
"""


def test_cached_dependency_looked_up_by_a_fixture_is_shared(
    project, tmp_path, fake_clock
):
    """Fails if a dependency cached before a fixture looked it up skips later users."""
    result, shares = _charges(project, tmp_path, ALREADY_CACHED_DEPENDENCY)
    assert result.ret == 0
    assert shares["test_a"] == pytest.approx(0.1)
    assert shares["test_c"] == pytest.approx(0.1)


def test_program_growth_fails_only_above_backend_limit(project, pytester, capsys):
    """A larger sort needs a larger temporary even with the same scalar output."""
    import jax

    path = pytester.path / "tests" / "testbudget-programs.json"
    path.parent.mkdir()
    backend = jax.default_backend()
    budgets = {backend: {"sort": {"temp_bytes": 4096}}}
    path.write_text(json.dumps(budgets))
    assert cli_main(["memory-mib", str(path), backend, "--overhead-mib", "512"]) == 0
    assert capsys.readouterr().out.strip() == "513"
    result = project(
        'mode = "enforce"',
        """
import jax
import jax.numpy as jnp
import pytest

@pytest.mark.parametrize("size", [64, 16384])
def test_sort(program_budget, size):
    compiled = jax.jit(lambda x: jnp.sort(x).sum()).lower(jnp.ones(size)).compile()
    program_budget("sort", compiled)
""",
        args=("--budget-json", "report.json"),
    )
    result.assert_outcomes(passed=1, failed=1)
    result.stdout.fnmatch_lines(["*sort on *temp_bytes=*budget=4096*"])
    records = json.loads((pytester.path / "report.json").read_text())["records"]
    assert all(r["programs"][0]["backend"] == backend for r in records)
    assert sorted(r["passed"] for r in records) == [False, True]
