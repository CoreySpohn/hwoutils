# Leaves of a model

An Equinox model is a tree. Its leaves are what `jax.jit` traces, `jax.grad` differentiates and a fit
frees, so they must be arrays of one precision. `hwoutils.leaves` states that rule and gives the helpers
that keep a model to it. It needs the `jax` extra.

## The rule

Every leaf of an owned model is a `jax.Array`. A model is owned by a library when its class, or any class
it inherits from, is defined in one of the library's top-level packages. `is_owned(module, packages)` in
`hwoutils.leaves` makes this test. Floating leaves have one strong working precision per model,
float32 or float64, with a matching complex dtype. Integer and boolean leaves keep their kind. A NumPy array, a NumPy
scalar or a Python number is never a leaf: a Python number lives on a `static=True` field, or it is converted.

## Convert on the field

Declare the conversion on the field, so every construction obeys the rule.

```python
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from hwoutils import enable_x64
from hwoutils.leaves import as_float_leaf, as_leaf, check_tree

enable_x64()  # before the first array of the script


class Disk(eqx.Module):
    radius_au: jax.Array = eqx.field(converter=as_float_leaf)
    mask: jax.Array = eqx.field(converter=as_leaf)


disk = Disk(1.5, np.array([True, False]))
print(disk.radius_au.dtype, disk.mask.dtype)
print(check_tree(disk))
```

`as_float_leaf` keeps the dtype of a strong JAX float32 or float64 array, including a tracer.
Python numbers, NumPy values, nested sequences, weak arrays, float16, bfloat16 and integers take
the construction default (float64 with x64 enabled, float32 otherwise). `as_complex_leaf` applies
the same rule with the matching complex dtype. Both converters require x64 when given a strong
input with 64-bit real precision. `as_leaf` applies the same rule to numbers of any kind, keeps that
kind and checks that an integer fits JAX's integer width.

Declare a large real or complex table with `as_bulk_leaf` to preserve narrow storage. A float32 or
complex64 table stays narrow under x64. Its reader uses `hwoutils.like(table, owner)` to cast it to
the owner's working precision at use. Bulk fields do not determine that precision.

A concrete finite value that would become infinite in the target dtype is refused:

```python
import jax
import numpy as np

from hwoutils.leaves import as_float_leaf

with jax.enable_x64(False):
    try:
        as_float_leaf(np.array([1e300]))
    except ValueError as error:
        print(error)
```

A nonzero value that would underflow to zero (1e-50 under x32) and a Python integer beyond the float range
are refused the same way. A typed PRNG key is not a number: `as_leaf` and `as_float_leaf` raise `TypeError`
for one, so declare a key field without a converter (a key is already a valid leaf).

Tracers pass through unchecked.

## Check a model

`eqx.tree_at` bypasses converters, so a replacement made through it can break the rule. `check_tree` lists
the leaves that do, and `require_tree` raises on them. Call `require_tree` where a model enters a fit or an
exposure.

```python
import equinox as eqx
import numpy as np

from hwoutils.leaves import check_tree, require_tree


class Held(eqx.Module):
    value: object


model = Held(np.ones(2))
for violation in check_tree(model):
    print(violation.path, violation.reason)
try:
    require_tree(model)
except TypeError as error:
    print(str(error).splitlines()[0][:40])
```

A model can use float32 with x64 enabled. Once the leaf types are valid, both checks raise
`hwoutils.PrecisionError` if strong non-bulk floating or complex leaves disagree on real precision.
Use `canonical(model, precision="float32")` or `canonical(model, precision="float64")` from
`hwoutils.leaves` to cast the model. An explicit precision caps the width of bulk tables.
Omitting `precision` keeps their storage dtype and chooses the construction default for working
leaves. Narrowing checks each real and imaginary component for range loss. Widening float32 values
to float64 is exact and requires x64.

The check flags NumPy leaves, Python numbers, weakly typed arrays, and unsupported working dtypes
(including float16 and bfloat16). Typed PRNG keys and integer and boolean arrays
are valid. Both enter every Module except those of the third-party packages in `hwoutils.leaves.FOREIGN_PACKAGES`:
Equinox as a whole (its `nn` layers and wrappers, but not `eqx.Partial`, whose bound arguments are checked),
Diffrax, Interpax, Lineax and Optimistix. Their own fields are not ours to constrain. Name others in `foreign=`. The public `is_foreign(node, foreign=())` predicate identifies these opaque Modules.

## Three predicates

`is_data` selects what to slice, stack, copy or serialize, `is_param` what a fit may free, and `is_traced`
what host-only guards must skip. Nothing else should test array types.

`is_none` is the `is_leaf` that keeps the places of a tree that hold nothing.

Five helpers build on `is_traced`. `holds_tracer(values)` looks through nested lists and tuples.
`is_concrete(*trees)` is true when no leaf of any pytree is a tracer; a Python number is concrete.
`require_range(name, value, low, high)` raises `ValueError` for a concrete nonfinite or out-of-range
value and does nothing on a traced one; `open_low` and `open_high` make an end exclusive, and an infinite bound always prints open, as in `[0.0, inf)`. In a
container that mixes traced and concrete leaves, the concrete leaves are checked. Values are compared
in their own dtype, so a float64 `1 + 1e-12` is refused against a bound of 1. A value that is not a real
number or array (`None`, a string, a PRNG key) raises a `TypeError` that names the argument.
`require_increasing(name, values)` is the same for times or knots, which must be finite, 1D and strictly
increasing, and returns them on the host. `refuse_if(fault, value, why)` refuses at once when the fault is
concrete, and otherwise when the compiled function runs.

## Static grids

Data that a host build depends on, such as a wavelength grid an operator is built on, is held as a
`HostGrid`: an immutable float64 host array, compared by a digest and stored on a static field. A fit
cannot free it, and nothing built from it can go stale.

```python
from hwoutils.leaves import HostGrid

grid = HostGrid([400.0, 500.0, 700.0])
print(grid, grid.array().dtype)
```

A host declaration that only host code reads (admission checks, digests, layout, plots), of any shape, is a
`HostTable`: float64 by default, a float32 input kept as float32, NaN and infinity allowed, compared by the
SHA-256 of its dtype, shape and bytes. A tracer is refused. `HostGrid` is its finite 1D float64 case.

```python
from hwoutils.leaves import HostTable

limits = HostTable([[400.0, 700.0], [500.0, float("nan")]])
print(limits, limits[0], float(HostTable(0.5)))
```

## The pytest plugin

A library suite refuses every violation of the rule that its tests construct. Load the plugin from the
suite's `tests/conftest.py`:

```python notest
pytest_plugins = ["hwoutils.leaves_contract"]
```

A Module of the library that carries a NumPy leaf, a Python number, a weak array, an unsupported floating
dtype or mixed working precision raises `LeafContractError` from its construction. A library `try` or a
`pytest.raises` can swallow that error, so the plugin also fails the test whose phase built the Module, even
when the error was caught. The terminal summary lists each violating field once with the number of
constructions, and `--leaf-report PATH` writes the records as JSON. Set the packages to check with the
`leaf_contract_packages` ini option; the default is the project name.

With `file_contract = true` the plugin also sends the first Module of every kind through a file and fails the
test if it does not come back equal. See [Files](files.md).
