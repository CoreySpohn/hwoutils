# Model paths

A fit in the simulation suite frees some quantities of a model and holds the rest.
`hwoutils.model_paths` names a node of a model by a string, so that the libraries have one
vocabulary for that. It needs the `jax` extra.

## A path names a node

A tuple or list member with a unique string `name` can be reached by that name.
Names are case-sensitive. They start with an ASCII letter or underscore and
can then contain ASCII letters, digits, underscores and hyphens. Keys have
no quoting or escaping. Use an index for an empty, duplicated or otherwise
unaddressable name. A key consisting entirely of digits is always an index.
Keys chain from left to right, as in `groups[inner][2]`.

An entry of a mapping is reached by its key, a string or an integer, as in
`observers[jwst].instruments[f444w].optics`. A key is written as it is, so it can hold
spaces and dots but no brackets. It has only this one spelling, so `canonical_path` leaves it.

```python
import jax.numpy as jnp
from hwoutils.model_paths import assign, resolve

observers = {"jwst": {"f444w": jnp.zeros(3)}, "HIP 1.2": 7}
assert resolve(observers, "[HIP 1.2]") == 7
moved = assign(observers, "[jwst][f444w]", jnp.ones(3))
assert float(moved["jwst"]["f444w"][0]) == 1.0
```

```python
import equinox as eqx
import jax
from hwoutils.leaves import as_float_leaf
from hwoutils.model_paths import assign_many, canonical_path, resolve


class Shift(eqx.Module):
    shift: jax.Array = eqx.field(converter=as_float_leaf)


class Stage(eqx.Module):
    name: str = eqx.field(static=True)
    op: Shift


class OpticalPath(eqx.Module):
    stages: tuple[Stage, ...]


optics = OpticalPath(
    (
        Stage("entrance", Shift(1.0)),
        Stage("mask", Shift(2.0)),
        Stage("stop", Shift(3.0)),
    )
)
path = "stages[mask].op.shift"
assert float(resolve(optics, path)) == 2.0
assert canonical_path(optics, path) == "stages[1].op.shift"

changed = assign_many(optics, {"stages[0].op.shift": 5.0, path: 6.0}, convert=True)
assert float(resolve(changed, "stages[entrance].op.shift")) == 5.0
assert float(resolve(changed, path)) == 6.0

try:
    assign_many(optics, {path: 5.0, "stages[1].op.shift": 6.0})
except ValueError as error:
    assert path in str(error) and "stages[1].op.shift" in str(error)
else:
    raise AssertionError("both paths select the same node")
```

| Function | Use |
|---|---|
| `canonical_path` | Resolve names and numeric aliases to plain indices before comparing paths. |
| `assign` | Replace one node, with optional field conversion. Use `None` to clear an optional slot. |
| `assign_many` | Replace disjoint nodes together using the original model for all lookups. |

A model is an Equinox module, often nested. Here a star and a tuple of planets stand in for
the scene of a real fit.

```python
import equinox as eqx
import jax
import jax.numpy as jnp

from hwoutils.model_paths import assign, join, paths_overlap, resolve

jax.config.update("jax_enable_x64", True)


class Star(eqx.Module):
    mass_Msun: jax.Array


class Planet(eqx.Module):
    radius_Rearth: jax.Array


class Scene(eqx.Module):
    star: Star
    planets: tuple[Planet, ...]


scene = Scene(
    Star(jnp.asarray(1.0)),
    (Planet(jnp.asarray(1.0)), Planet(jnp.asarray(2.5))),
)
print(resolve(scene, "planets[1].radius_Rearth"))
```

A path is a dotted chain of attribute names, and `[k]` selects from a mapping, a tuple or a
list (never an array axis). The empty path `""` names the model itself. `resolve` reads the node at a
path and `assign` returns a copy of the model with that node replaced.

```python continuation
bigger = assign(scene, "planets[1].radius_Rearth", jnp.asarray(3.0))
print(
    resolve(bigger, "planets[1].radius_Rearth"),
    resolve(scene, "planets[1].radius_Rearth"),
)
```

`join` builds a path from a prefix and a path relative to it, so that code written for a
star at the root also works on a star nested inside a larger model. `paths_overlap` says
whether two paths name the same node or one contains the other.

```python continuation
print(
    join("", "star.mass_Msun"), join("scene", "star.mass_Msun"), join("planets", "[1]")
)
print(paths_overlap("planets", "planets[1].radius_Rearth"))
print(paths_overlap("star", "planets"))
```
