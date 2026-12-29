"""Configuration for the test budget guard, read from ``[tool.testbudget]``."""

import os
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

MODES = ("report", "enforce")


def timing_mode_from_env() -> str:
    """Read the timing override shared by pytest and the CI summary.

    Returns:
        The selected mode or an empty string when unset.

    Raises:
        ValueError: If a nonempty value is not a known mode.
    """
    timing = os.environ.get("TESTBUDGET_TIMING", "")
    if timing and timing not in MODES:
        raise ValueError(f"TESTBUDGET_TIMING must be one of {MODES}, got {timing!r}")
    return timing


@dataclass(frozen=True)
class BudgetConfig:
    """Budgets and switches; every field maps to a ``[tool.testbudget]`` key.

    Attributes:
        library: Name used in the trend file name. Defaults to the project name.
        mode: ``report`` records and prints violations; ``enforce`` also fails
            the offending test (or module teardown).
        unit_s: Call-time budget for an unmarked test, seconds. Includes the
            first compile of the jitted functions the test exercises.
        medium_s: Call-time budget for a ``medium`` test, seconds.
        slow_s: Call-time budget for a ``slow`` test, seconds.
        rss_ceiling_gb: Hard abort when one process exceeds this resident size,
            GiB (2**30 bytes). Applies in every mode. Zero disables the ceiling.
        slow_rss_ceiling_gb: Ceiling while a ``slow`` test runs, GiB. Zero
            means use ``rss_ceiling_gb``.
        rss_poll_s: Watchdog polling period, seconds.
        rss_growth_report_mb: Tests that grow resident memory by at least this
            much, MiB (2**20 bytes), are listed in the report.
        module_compile_budget: Maximum programs one test module compiles or
            loads from the persistent compilation cache, so the count does not
            depend on whether the cache is warm. Zero disables the check.
        module_compile_budget_by_file: Per-file overrides keyed by the module
            path relative to the rootdir (``tests/test_foo.py``) or by the bare
            file name. The path wins when both match.
        module_compile_seconds: Maximum backend compile seconds in one test
            module, real compiles only (persistent-cache loads are excluded).
            Zero disables the check. The value is used as written: the plugin
            applies no scale factor to any budget.
        module_compile_seconds_by_file: Per-file overrides keyed like
            ``module_compile_budget_by_file``.
        module_mode: Mode for module compile counts. Empty follows ``mode``.
        charge_fixture_setup: Judge each test on its call time plus the setup
            time of the fixtures it uses: all of a function-scoped fixture's
            setup and an equal share of a wider-scoped fixture's setup among
            the tests that use it. A compile moved into a fixture that only one
            test uses then still counts against that test.
        require_tier_reason: A ``medium`` or ``slow`` mark must give a reason,
            as ``reason="..."`` or a first string argument; a mark without one
            is a violation of that test.
        exclude_compile_time: Judge each test's time budget on execution time:
            setup plus call time minus backend compile seconds (real compiles
            and persistent-cache loads). Trace and lowering time stay in,
            because no cache removes them. Off keeps the call-time budget.
        clear_caches: Run ``equinox.clear_caches()`` (when Equinox is
            installed), ``jax.clear_caches()`` and ``gc.collect()`` after each
            test module.
        compile_cache: Enable the persistent JAX compilation cache, for programs
            that took at least 0.5 s to compile.
        compile_cache_dir: Cache directory, relative to the project root. The
            ``TESTBUDGET_CACHE_DIR`` environment variable overrides it.
        trend: Append a session summary line to the trend file.
        trend_file: Trend file path. ``TESTBUDGET_TREND_FILE`` overrides it.
            Empty means ``~/hwo-data/testbudget/<library>.jsonl``.
        timing_mode: Mode for tier time, fixture charges and module compile
            seconds. Empty follows ``mode``. ``TESTBUDGET_TIMING`` and then
            ``--testbudget-timing`` override it.
    """

    library: str = ""
    mode: str = "report"
    unit_s: float = 5.0
    medium_s: float = 30.0
    slow_s: float = 300.0
    rss_ceiling_gb: float = 12.0
    slow_rss_ceiling_gb: float = 0.0
    rss_poll_s: float = 0.5
    rss_growth_report_mb: float = 500.0
    module_compile_budget: int = 0
    module_compile_budget_by_file: dict = field(default_factory=dict)
    module_compile_seconds: float = 0.0
    module_compile_seconds_by_file: dict = field(default_factory=dict)
    module_mode: str = ""
    charge_fixture_setup: bool = False
    require_tier_reason: bool = False
    exclude_compile_time: bool = False
    clear_caches: bool = False
    compile_cache: bool = False
    compile_cache_dir: str = ".jax_cache"
    trend: bool = True
    trend_file: str = ""
    timing_mode: str = ""

    def tier_budget_s(self, tier: str) -> float:
        """Return the call-time budget for a tier name.

        Args:
            tier: Tier name: ``unit``, ``medium`` or ``slow``.

        Returns:
            Call-time budget [s] of the tier.
        """
        return {"unit": self.unit_s, "medium": self.medium_s, "slow": self.slow_s}[tier]

    def module_enforced(self) -> bool:
        """Return whether module compile counts can fail the session.

        Returns:
            True when the module compile counts are in ``enforce`` mode.
        """
        return (self.module_mode or self.mode) == "enforce"

    def timing_enforced(self) -> bool:
        """Return whether time budgets can fail a test or the session.

        Returns:
            True when the time budgets are in ``enforce`` mode.
        """
        return (self.timing_mode or self.mode) == "enforce"

    def ceiling_gb(self, tier: str) -> float:
        """Return the resident-size ceiling that applies while a tier runs.

        Args:
            tier: Tier name: ``unit``, ``medium`` or ``slow``.

        Returns:
            Resident-size ceiling [GiB] while the tier runs; zero means no
            ceiling.
        """
        if tier == "slow" and self.slow_rss_ceiling_gb > 0:
            return self.slow_rss_ceiling_gb
        return self.rss_ceiling_gb

    def resolved_trend_file(self) -> Path:
        """Return the trend file path after the environment override.

        Returns:
            Trend file path with the user directory expanded.
        """
        override = os.environ.get("TESTBUDGET_TREND_FILE") or self.trend_file
        if override:
            return Path(override).expanduser()
        return Path("~/hwo-data/testbudget").expanduser() / f"{self.library}.jsonl"

    def resolved_cache_dir(self, root: Path) -> Path:
        """Return the compilation cache directory after the environment override.

        Args:
            root: Project root against which a relative cache directory resolves.

        Returns:
            Absolute or root-relative compilation cache directory.
        """
        override = os.environ.get("TESTBUDGET_CACHE_DIR") or self.compile_cache_dir
        path = Path(override).expanduser()
        return path if path.is_absolute() else root / path


def load_config(root: Path) -> BudgetConfig:
    """Read ``[tool.testbudget]`` from ``root/pyproject.toml``.

    Unknown keys and a bad mode raise ``ValueError`` so a typo does not
    silently leave a budget at its default.

    Args:
        root: Project root holding ``pyproject.toml``.

    Returns:
        The configuration, with defaults where the file or table is missing.
    """
    pyproject = Path(root) / "pyproject.toml"
    data = {}
    project_name = ""
    if pyproject.is_file():
        with pyproject.open("rb") as handle:
            parsed = tomllib.load(handle)
        data = dict(parsed.get("tool", {}).get("testbudget", {}))
        project_name = parsed.get("project", {}).get("name", "")
    known = {f.name for f in fields(BudgetConfig)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ValueError(f"unknown [tool.testbudget] keys: {', '.join(unknown)}")
    cfg = BudgetConfig(**data)
    if cfg.mode not in MODES:
        raise ValueError(
            f"[tool.testbudget] mode must be one of {MODES}, got {cfg.mode!r}"
        )
    for key, value in (
        ("module_mode", cfg.module_mode),
        ("timing_mode", cfg.timing_mode),
    ):
        if value not in ("", *MODES):
            raise ValueError(
                f"[tool.testbudget] {key} must be empty or one of {MODES}, "
                f"got {value!r}"
            )
    if not cfg.library:
        cfg = BudgetConfig(**{**data, "library": project_name or Path(root).name})
    return cfg
