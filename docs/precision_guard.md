# Precision guard

`hwoutils.precision_guard` scans the tracked Python files under `src/` and
`tests/` of a repository for precision-contract violations. It uses only the
standard library, so the pre-commit hook runs it without installing JAX, and it
doubles as a pytest plugin (`pytest_plugins = ["hwoutils.precision_guard"]`)
that adds one test named `precision-guard`. Findings fail the run when
`precision_guard_enforce = true` is set in the pytest configuration.

## Rules

Each rule enforces one numbered rule of the stack contract:

| Rule | Id | Refuses |
| --- | --- | --- |
| `x64-flag` | PREC-1 | Reading or setting the x64 flag outside `hwoutils.precision` |
| `jnp-dtype` | PREC-3 | `float`, `complex`, `float64` or `complex128` as a `jnp` dtype |
| `small-tolerance` | PREC-12 | An untagged float literal of 1e-5 or below used as a tolerance |
| `default-close` | PREC-13 | `allclose` or `isclose` with a default tolerance |
| `enable-x64` | PREC-14 | Any `enable_x64` scope or call in library `src/` |
| `test-x64` | PREC-17 | A test module or conftest that sets or reads the x64 flag |

## Waivers

A waiver is a comment on the finding's line (or on a line of the call that holds
it):

```text
# precision-ok: PREC-<n> <condition>
```

The id must be the id of the rule that fired, and the condition, which says why
the line meets the exception, must not be empty. Anything else waives nothing
and is itself reported: `waiver-grammar` for a bare reason, an empty condition
or a missing id, `waiver-id` for an id that is not the finding's rule or is not
on the allow-list.

Only PREC-3 accepts waivers: a wide dtype that is the declared target of an
explicit width conversion, or a host-side value that never enters a traced path.
The other rules allow no exception. Tag a tolerance constant with
`# tol: physical|statistical|algorithm, <unit and magnitude>` instead of waiving
PREC-12, give `isclose` both tolerances for PREC-13, and select the precision lane
with the pytest plugin for PREC-1 and PREC-17.

## The enable_x64 rule

`jax.enable_x64`, `jax.experimental.enable_x64`, `hwoutils.enable_x64` and their
`False` forms are refused in library `src/` with no waiver. A one-time float64
precomputation goes through `hwoutils.host_build`, which refuses tracers and
casts its product to the consumer's dtype. The modules that implement precision,
`hwoutils.precision` (including `host_build`) and the lane plugin
`hwoutils.testing.precision`, are exempt by module, not by waiver.

## Running it

```bash
python -m hwoutils.precision_guard --enforce            # tracked src and tests
python -m hwoutils.precision_guard --enforce FILE ...   # given files
```

Without `--enforce` it prints findings and exits zero.
