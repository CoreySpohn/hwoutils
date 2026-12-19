# Test budget guard

`hwoutils.testbudget` is a pytest plugin that keeps a JAX test suite cheap. It
fails or reports tests that run too long, counts JAX compiles, watches resident
memory with a hard ceiling, optionally clears JAX caches between modules, and
appends one summary line per session to a trend file.

## Adopting it

Add the plugin to the top-level `conftest.py`:

```python
pytest_plugins = ["hwoutils.testbudget.plugin"]
```

Add a budget table to `pyproject.toml`. Start in report mode so nothing fails
while the suite is measured:

```toml
[tool.testbudget]
mode = "report"          # "enforce" fails the offending test
unit_s = 5.0
medium_s = 30.0
slow_s = 300.0
rss_ceiling_gb = 12.0
clear_caches = true
```

Run the suite with `--budget-report` to see the slowest tests, tests that grew
resident memory, and compiles per module. `--testbudget-mode report` or
`--testbudget-mode enforce` overrides the file for one run, and
`--testbudget-off` disables the guard.

## Tiers

Each test carries one tier. A test with no marker is unit.

| Tier | Marker | Call-time budget | Meaning |
|---|---|---|---|
| unit | none | `unit_s` (5 s, includes first compile) | tiny grids, closed forms, contracts, regressions |
| medium | `@pytest.mark.medium` | `medium_s` (30 s) | integration across modules, small convergence ladders |
| slow | `@pytest.mark.slow` | `slow_s` (300 s) | production-size grids and campaigns |

A test over its tier budget fails in enforce mode with a message naming the
time and the budget. The remedy is to shrink the test or reuse a compiled
fixture, not to raise the budget. `@pytest.mark.time_budget(seconds)`
overrides the tier for one test and should carry a comment giving the reason.

With `require_tier_reason = true`, a `medium` or `slow` mark must say why the
test cannot be cheaper, as `@pytest.mark.medium(reason="one study, both
executors")` or a first string argument. A mark without one is a violation of
that test, so the slower tiers stay a list of explained exceptions.

### Fixture setup

The tier budget times the call phase. Work moved into a fixture leaves the
call phase, so a test can look cheap while the fixture that only it uses
carries the cost. With `charge_fixture_setup = true` each test is judged on
its cost: its call time plus the setup time of every fixture it uses, where a
fixture instance's setup is split equally among the tests that used it. A
function-scoped fixture has one user and is charged in full; a module-scoped
fixture shared by thirty tests charges each a thirtieth. Sharing one expensive
structure across many tests therefore passes, and a fixture built for one test
does not hide that test's cost.

A test's fixtures are the ones it resolved: requested as arguments, by other
fixtures, or by name with `request.getfixturevalue`, including the fixture an
override chain reaches when a fixture requests its own name. Each fixture is
charged its own setup time, without the fixtures set up inside it; a test
that uses a fixture also uses every fixture set up inside that fixture's
setup, so a later test reusing the cached value shares those too. The users
are taken as the call phase ends, before any teardown, and a test rerun counts
as one user. A fixture first set up inside a test body is already
part of that test's call time and carries no further charge. The charge is judged when the session ends, because
the number of users is known only then: in enforce mode the session exits
nonzero and lists each test under over-budget items. `--budget-report` lists
the tests with the largest fixture charge and the fixture behind it.

## Memory

The plugin samples resident memory for each process (each xdist worker is its
own process). A watchdog thread polls every `rss_poll_s` seconds and exits the
process with code 97 when it passes `rss_ceiling_gb`, in any mode, so a runaway
test stops long before the machine freezes. `slow_rss_ceiling_gb` sets a higher
ceiling while a slow test runs. The report lists every test whose resident
growth reaches `rss_growth_report_mb`.

## Compiles

The plugin counts XLA programs compiled in each test and adds up the backend
compile seconds. Only real compiles count: a program loaded from the persistent
cache is excluded from both the count and the seconds. A warm cache therefore
reports little or no compile cost, so compile budgets are meaningful on a cold
cache: a cold CI runner, or a run with `TESTBUDGET_CACHE_DIR` pointed at an
empty directory. Trend counts recorded before this accounting are not
comparable, because a cache hit used to count as 2. The numbers come from the
JAX monitoring events `/jax/core/compile/backend_compile_duration` (which also
fires for a cache load) and `/jax/compilation_cache/cache_hits` (which marks
that load). JAX records no event that only a real compile emits, so the plugin
pairs each cache-hit event with the duration event that follows it on the same
thread, and clears the pytest thread's pending hits at the start of every test. A cache
load running on a background thread across a test boundary still pairs
correctly. The one assumption is that other monitoring listeners neither raise
nor compile inside a compile; a raising listener makes the compiling call
raise, so the test errors visibly, and it can leave an unpaired hit on a
background thread, which the plugin does not clean up.
The summary line ends with `compile_s=`, and `--budget-report` lists compile
count and seconds per module, top ten by seconds.

- `@pytest.mark.compile_budget(n)` fails a test that compiles more than `n`
  programs. Use it as a cache-hit test: call a jitted entry point with two
  value-different objects and require one compile.
- `module_compile_budget` and `module_compile_budget_by_file` cap the programs
  a test module compiles or loads from the persistent compilation cache. A
  cache load counts as a program, so the count is the same with a warm or a
  cold cache. A program already compiled in the same process by an earlier
  module is not counted again; `clear_caches = true` makes each module start
  empty, so its count no longer depends on which modules ran before it. A
  module over budget reports an error in the teardown of its last test
  (enforce mode). A jump usually means a numeric value became a static jit
  key.
- Modules are keyed by their path relative to the pytest rootdir, for example
  `tests/test_foo.py`, so two files with the same name in different
  directories keep separate totals. In the `_by_file` mappings a key may be
  that relative path or the bare file name; the relative path wins when both
  match. A module that pytest enters more than once (reordered tests) is judged
  on its cumulative total, the same under xdist.
- `module_compile_seconds` and `module_compile_seconds_by_file` cap the compile
  seconds in a test module the same way. Count is a weak proxy, since a 0.1 s
  compile and an 18 s compile count the same, so a seconds budget catches a
  regression that adds a few expensive programs. The budget is off by default,
  follows `mode` (reported in `report`, an error in the last test's teardown in
  `enforce`), and is used as written: the plugin applies no scale factor to any
  budget, so set a looser value for a slower runner. Under xdist the module
  counts and seconds are summed over workers and checked once at the end of the
  session, so a module split across workers is judged on its total; in enforce
  mode the session then exits nonzero and lists the module under over-budget
  items, because no test is left to fail.

`module_mode` sets the mode of the module budgets alone; empty follows `mode`.
A library that enforces its test budgets can add module budgets with
`module_mode = "report"`, read the violations for a few runs, and then switch
them to `enforce`.

## Session JSON

`--budget-json PATH` writes the merged session summary as JSON: totals, test
counts per tier, violations, compile counts, compile seconds and cache loads
per module, and one
record per test attempt that reached its call phase (tier, call time,
compiles, compile seconds and, with fixture charging on, the fixture share and
total cost). A test skipped or failed in setup has no record and is not in the
tier counts; a rerun test has one record per attempt and counts once. Under xdist the controller
writes it with the workers' figures summed. Budgets can be set from this file
after a run on the machine that enforces them.

## Baseline and gate

Wall time and real-compile counts measure the cache and the runner, not the
commit, so the CI gate uses quantities that depend on neither:

- **Unique programs** (gated): the number of distinct lowered modules, hashed
  without debug info, sent to the backend by all test processes together
  (`unique_programs` in `--budget-json`; the union of the xdist workers). It is
  the same on a cold and a warm run, for any worker assignment and any runner
  CPU, with no `clear_caches`. Seed hypothesis (`derandomize=True` in the
  settings profile, or `--hypothesis-seed=0`), because drawn shapes are
  programs.
- **Programs per file** (reported, not gated): requests compiled plus loaded
  from the cache. Without `clear_caches` a file is charged only for programs no
  earlier file on its worker built, so these depend on assignment; they show
  where a change in the total came from.
- **Lowered module size** per file (reported).
- **Execution seconds**: setup plus call time minus `backend_compile_duration`
  (real compiles and cache loads). Trace and lowering time stay in, because no
  cache removes them. Each record in `--budget-json` carries `exec_s` and
  `backend_s`. Set `exclude_compile_time = true` to judge the per-test budgets
  (`unit_s` and the other tiers) on this time instead of call time.
  `--budget-fingerprints` adds every fingerprint, per file and in total, to the
  JSON for diffing two runs.

One committed JSON file per precision lane holds the counts and the execution
baseline. Regenerate the counts with the whole tier, never a selection:

```bash
pytest tests -m "not slow" -n 2 --dist loadfile --precision=float64 \
    --budget-baseline tests/testbudget-baseline-float64.json --budget-baseline-write
```

The run prints every file whose count changed (`tests/test_a.py: 120 -> 140
(+20)`), so a regeneration shows what it accepted. It keeps the existing
`exec_s`, which comes from CI instead: run the tier at least 5 times on the
runner and set the median with

```bash
testbudget exec-baseline tests/testbudget-baseline-float64.json budget-1.json ... budget-5.json
```

`.github/scripts/ci_summary.py` compares a run with the baseline and fails on
unique programs over 1.05 times the baseline, execution seconds over 2 times
the baseline (a guard against gross regressions), and any skip. It reports cold
wall time and never fails on it.

## Fixture and compilation cache

With `clear_caches = true` an autouse module-scoped fixture calls
`jax.clear_caches()` and `gc.collect()` after each module. Set
`compile_cache = true` to enable the persistent compilation cache in
`compile_cache_dir` (default `.jax_cache` under the project root; a
`.gitignore` containing `*` is written inside). `TESTBUDGET_CACHE_DIR`
overrides the directory.

## Trend file

Each session appends a JSON line (library, commit, invocation, tests, wall
time, peak resident GB, compiles, compile seconds, violations, tests per
tier, slowest five) to
`~/hwo-data/testbudget/<library>.jsonl`. `trend_file` or
`TESTBUDGET_TREND_FILE` changes the path, and `trend = false` turns it off.

```bash
testbudget trend hwoutils            # a library name or a path to a .jsonl file
```

The command prints the latest runs and flags any metric (wall time, peak
resident memory, compiles, test count) more than 20 percent above the mean of
the previous 10 runs with the same invocation. It exits 1 when something is
flagged.

## Configuration keys

All keys live under `[tool.testbudget]`. An unknown key is an error.

| Key | Default | Meaning |
|---|---|---|
| `library` | project name | trend file name |
| `mode` | `report` | `report` or `enforce` |
| `unit_s`, `medium_s`, `slow_s` | 5, 30, 300 | call-time budgets in seconds |
| `rss_ceiling_gb` | 12 | per-process hard abort; 0 disables |
| `slow_rss_ceiling_gb` | 0 | ceiling during slow tests; 0 means the same as above |
| `rss_poll_s` | 0.5 | watchdog period |
| `rss_growth_report_mb` | 500 | growth threshold for the report |
| `module_compile_budget` | 0 | programs compiled or loaded per module; 0 disables |
| `module_compile_budget_by_file` | empty | per-file overrides |
| `module_compile_seconds` | 0 | compile seconds per module; 0 disables |
| `module_compile_seconds_by_file` | empty | per-file overrides |
| `exclude_compile_time` | `false` | judge tier budgets on execution time, backend compile excluded |
| `module_mode` | empty | mode of the module budgets; empty follows `mode` |
| `charge_fixture_setup` | false | judge each test with its share of fixture setup |
| `require_tier_reason` | false | `medium` and `slow` marks must give a reason |
| `clear_caches` | false | clear JAX caches after each module |
| `compile_cache`, `compile_cache_dir` | false, `.jax_cache` | persistent cache |
| `trend`, `trend_file` | true, empty | trend file switch and path |

## Compiled program budgets

Request the `program_budget` fixture in a test and pass a stable name and a
compiled JAX executable. For example, `program_budget("sort-f32", compiled)`
returns temporary bytes. Each call adds an entry to the test's `programs`
in `--budget-json`. Include precision and shape in the name when they vary.
Use an executable with at least one array output and memory analysis support.

Commit `tests/testbudget-programs.json` with ceilings by backend and program.
Start with `{}`, measure in report mode, and check the spread across supported
compilers before choosing limits. For example,

```json
{"cpu": {"sort-f32": {"temp_bytes": 4096, "flops": 12000}}}
```

FLOPs are optional. A missing backend records measurements only. A missing
program on a configured backend is an error. In enforce mode a cost above
its ceiling fails the test. Use a small input mutation to confirm the gate.

For sequential CPU programs, `testbudget memory-mib tests/testbudget-programs.json
cpu --overhead-mib 1024` prints the largest temporary ceiling rounded up to MiB
plus 1024 MiB. Choose overhead from the observed process footprint, allowing
for compilation, arguments, outputs and other live buffers. Device temporary
bytes alone cannot predict host memory.
