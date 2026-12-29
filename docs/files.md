# Files

`hwoutils.files` writes a model to a file and reads it again: a sky, a telescope, a set of
frames, a finished fit, or the state of a fit that is still running. It needs the `jax` extra.

```python
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
from hwoutils.epoch import Epoch
from hwoutils.files import FileError, load, origins, save

flat = jnp.linspace(0.9, 1.1, 1000)
night = {
    "start": Epoch(2461041.5),
    "cameras": {"short": {"flat": flat}, "long": {"flat": flat, "key": jax.random.key(0)}},
    "step": 12,
}
path = Path(tempfile.mkdtemp()) / "night.fit"
save(path, night)

everything = load(path)
assert everything["start"] == Epoch(2461041.5)
assert jnp.array_equal(everything["cameras"]["short"]["flat"], flat)
```

What comes back is equal to the last bit, with the same types, dtypes and order. An array
that stands in two places, like the flat field here, is stored once and stands in both places
again. JAX arrays come back on the default device.

A file records whether JAX ran with 64 bits when it was written. A JAX array of a 64-bit
dtype, such as float64, cannot be read with x64 off: `load` raises `FileError` until
`hwoutils.enable_x64()` is called.

## One part of a file

The second argument of `load` is a [model path](model_paths.md). Only the arrays of that part
are read from the disk.

```python continuation
camera = load(path, "[cameras][long]")
assert list(camera) == ["flat", "key"]
```

In a tree of modules the path goes on with field names, for example
`[observatory].instruments[f444w].optics`.

## What a tree may hold

| Value | Rule |
|---|---|
| Equinox modules, dataclasses, named tuples | Stored by import name and fields. The class has to stand at the top of a module |
| Tuples, lists, dicts, `OrderedDict`, `MappingProxyType` | Order and key types are kept |
| JAX arrays, random keys, NumPy arrays and scalars, `HostTable` | Dtype, shape and bits are kept |
| Functions and classes as values | Stored by import name, so only those that a module holds by name |
| Enum members, `functools.partial`, NumPy dtypes that are not structured | Stored by import name and value |
| Lambdas, functions inside functions, open files, sets, arrays of Python objects | Refused |

`save` lists what it refuses, each with its place (the first 20, then how many more), and
writes nothing.

```python continuation
try:
    save(path, {"fit": [0, lambda x: x]})
except FileError as error:
    assert "[fit][1]: the function" in str(error)
assert load(path, "[step]") == 12  # the old file is as it was
```

To make a model storable, replace a lambda by a function at the top of a module, or by the
path of the value that it picks.

## No code comes from a file

A file holds names and numbers. `load` imports the packages of the [suite](index.md), JAX, Equinox and a
few beside them (`hwoutils.files.PACKAGES`), and nothing else that a file may name. If a class
is your own, import its module before you load the file. Functions of the standard library are
refused.

## When a class has changed

The file holds the fields of each class, and the version of the library that it came from. A
library that runs from a git checkout adds its commit, because its version stays the same from
commit to commit:

```python continuation
print(origins(path))  # library version and, in a checkout, the commit
```

`load` looks at the classes that are installed now, and refuses

- a class or a function that is no longer there,
- a class with a field that the file has not, or the other way round,
- a class whose converters or checks refuse the stored values today, although they took them
  when the file was written.

The message names the class, its fields and both versions. Either read the file with the
versions that wrote it, or say what the old fields mean today. This is a function from a dict
of the stored fields to an object:

```python continuation
def from_old_file(fields):
    return Epoch(fields["jd1"], fields["jd2"], "utc")


start = load(path, "[start]", changed={"hwoutils.epoch:Epoch": from_old_file})
assert start.scale == "utc"
```

`load` asks the converters and checks of the classes only at the x64 setting that wrote the
file. At the other setting it does not ask them, and warns with
`hwoutils.provenance.UnverifiedWarning`.

**What this cannot find:** a field that kept its name and its type but means something else,
for example arcseconds where it was milliarcseconds. If you change what a field means, give it
a new name.

An object that its own constructor would refuse can be stored too, such as a stack of orbits
from `jax.vmap`, or a model with `None` for what is not fitted. Its class is compared by
fields only.

## State of a long run

`save` writes a new file beside the old one, waits until it is on the disk, and then puts it
in the place of the old one in a single step. So a program can save its state every few steps
into one file, and whenever it is stopped, the file holds one whole state. A program that is
killed while it writes can leave a hidden `.<name>.<random>.part` in the folder. It is safe to
delete.

A damaged file is refused: every array and the text carry a checksum.

## The format

A file is an uncompressed zip archive that `numpy.load` opens as well. There is one `.npy`
member for each array, and `tree.json` holds everything else. The same tree gives the same
bytes on the same versions.

## Classes that have to be storable

The [leaf contract](leaves.md) of a test suite can send each kind of module that the tests
build through a file, and fail the test if it does not come back equal:

```toml
[tool.pytest.ini_options]
file_contract = true
file_contract_exempt = ["yourpackage.live:OpenPackage  it holds open files"]
```
