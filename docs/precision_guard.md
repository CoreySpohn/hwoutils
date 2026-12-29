# Precision guard

`hwoutils.precision_guard` scans the tracked Python files under `src/` and
`tests/` of a repository for precision-contract violations. It uses only the
standard library, so the pre-commit hook runs it without installing JAX, and it
doubles as a pytest plugin (`pytest_plugins = ["hwoutils.precision_guard"]`)
that adds one test named `precision-guard`. Findings fail the run with
`--precision-guard-enforce`, or when `precision_guard_enforce = true` is set in
the pytest configuration. Otherwise the test passes and keeps the findings in a
report section, which `pytest -rP` prints.

## Rules

Each rule has an id of the form `PREC-<n>`, which a waiver names. The ids number
a longer list of precision rules for the libraries that use hwoutils. The guard
checks eight of them, so the numbers skip.

| Rule | Id | Refuses |
| --- | --- | --- |
| `x64-flag` | PREC-1 | Reading or setting the x64 flag (`jax_enable_x64`, `jax_default_dtype_bits`, `JAX_ENABLE_X64`) outside `hwoutils.precision` |
| `jnp-dtype` | PREC-3 | `float`, `complex`, `float64`, `complex128`, `double` (as a name or the string `"float64"`, `"complex128"`, `"double"`) as a `jnp` dtype, a `jnp.float64(...)` style constructor call, or an alias such as `W = jnp.float64` |
| `small-tolerance` | PREC-12 | An untagged float literal of 1e-5 or below used as a tolerance |
| `default-close` | PREC-13 | `allclose` or `isclose` with a default tolerance |
| `enable-x64` | PREC-14 | Any `enable_x64` scope or call in library `src/` |
| `test-x64` | PREC-17 | Setting the x64 flag or entering an `enable_x64` scope anywhere in a `conftest.py`, or outside any function of a test module. Reading the flag is allowed, and so is a scope inside a test function |
| `jax-poisson` | PREC-21 | `jax.random.poisson` in `src/`: draw with `hwoutils.random.poisson`, which refuses a mean above 2.147e9 unless x64 is on |
| `jax-linalg` | PREC-22 | `eigh`, `eigvalsh`, `svd`, `svdvals` and `pinv` of `jax.numpy.linalg`, `jax.scipy.linalg` and `jax.lax.linalg` in `src/`: decompose with `hwoutils.linalg` (`eigh`, `eigvalsh`, `svd`, `pinv`), which keeps a NaN; for singular values use `hwoutils.linalg.svd(a, compute_uv=False)` |

In `tests/` only `test-x64` applies. The other seven rules are checked in `src/`
only.

## Waivers

A waiver is a comment on the finding's line or on the first or last line of the
call that holds it:

```text
# precision-ok: PREC-<n> <condition>
```

The id must be the id of the rule that fired, and the condition, which says why
the line meets the exception, must not be empty. Anything else waives nothing
and is itself reported: `waiver-grammar` for a bare reason, an empty condition
or a missing id, `waiver-id` for an id that is not the finding's rule or is not
on the allow-list. A well-formed waiver on a line where nothing needs it is reported
as `waiver-unused`, so dead waivers do not accumulate.

Only PREC-3 accepts waivers: a wide dtype that is the declared target of an
explicit width conversion, or a host-side value that never enters a traced path.
The other rules allow no exception. Tag a tolerance constant with
`# tol: physical|statistical|algorithm, <unit and magnitude>` instead of waiving
PREC-12, give `isclose` both tolerances for PREC-13, and select the precision lane
with the pytest plugin for PREC-1 and PREC-17.

## The enable_x64 rule

`jax.enable_x64`, `jax.experimental.enable_x64`, `jax.experimental.disable_x64`,
`hwoutils.enable_x64` and their `False` forms (`jax.enable_x64(False)`) are refused
in library `src/` with no waiver. Any reference counts, not only a call:
`f = jax.enable_x64`, `functools.partial(jax.enable_x64)`,
`getattr(jax, "enable_x64")` and `importlib.import_module("jax").enable_x64()` are
all findings. A one-time float64
precomputation goes through `hwoutils.host_build`, which refuses tracers and
casts its product to the consumer's dtype. The modules that implement precision,
`hwoutils.precision` (including `host_build`) and the lane plugin
`hwoutils.testing.precision`, are exempt by module, not by waiver.

## What it cannot see

The scan is static. A flag key held in a variable (`key = "jax_enable_x64"` then
`jax.config.update(key, True)`), a call through a local alias of a setter (`f = ...`
is reported at the assignment, not at `f()`), and `cfg = jax.config` aliases are not
caught. Review covers these.

## Running it

```bash
python -m hwoutils.precision_guard --enforce            # tracked src and tests
python -m hwoutils.precision_guard --enforce FILE ...   # given files
```

Without `--enforce` it prints findings and exits zero.
