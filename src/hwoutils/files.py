"""Write any tree of models to one file, and read it again.

::

    from hwoutils.files import load, save

    save("star.fit", {"observers": observers, "frames": frames})
    everything = load("star.fit")
    camera = load("star.fit", "[observers][jwst].instruments[f444w]")

A tree is made of Equinox modules, dataclasses, named tuples, tuples, lists,
mappings, JAX and NumPy arrays and plain values. It comes back equal to the last
bit, with the same types, dtypes and order. An array that stands in several places
is stored once and stands in the same places again.

**No code is stored, and none is run from a file.** A class or a function is stored
by its import name. A lambda, a function made inside a function and any object that
no rule here covers are refused by :func:`save`, all at once and each with its place.
:func:`load` imports nothing outside :data:`PACKAGES`. A class of your own module is
found if you have imported that module before.

**A class that has changed is refused, not guessed.** The file holds the fields of
every class and the version of the library that it came from (:func:`origins`). If a
class has other fields today, or if it refuses the values that it took when they were
written, :func:`load` says which class it is and what is different. It has no way to
find a field that kept its name and its type and got another meaning, so an author
who changes what a field means has to rename it.

**A file is whole or it is not there.** :func:`save` writes beside the old file and
then takes its place in one step. A run that is stopped in the middle of writing
leaves the old file as it was.

The file is an uncompressed zip archive that ``numpy.load`` opens too: one ``.npy``
member for each array, and ``tree.json`` with everything else, the checksum of each
array among it.
"""

import builtins
import collections
import dataclasses
import enum
import functools
import importlib
import importlib.metadata
import io
import json
import math
import os
import platform
import secrets
import subprocess
import sys
import types
import warnings
import zipfile
from collections.abc import Callable, Mapping
from contextlib import contextmanager, suppress
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from hwoutils.leaves import HostTable, is_traced
from hwoutils.model_paths import _index, _key, _segments
from hwoutils.precision import float_dtype
from hwoutils.provenance import UnverifiedWarning, _array_buffer

__all__ = ["PACKAGES", "FileError", "difference", "load", "origins", "save"]

PACKAGES = {
    "chargedup",
    "coronachrome",
    "coronagraphoto",
    "diffrax",
    "equinox",
    "hwoutils",
    "instrumentarium",
    "interpax",
    "jax",
    "jaxedith",
    "lineax",
    "numpy",
    "optimistix",
    "optixstuff",
    "orbix",
    "photomancy",
    "physicaloptix",
    "priorities",
    "sinchole",
    "skyscapes",
    "spaceodyssey",
    "tiptilt",
    "yippy",
}
"""The packages that :func:`load` may import because a file names them."""

FORMAT = 1
_TREE = "tree.json"
_SHOWN = 20  # tol: display, refusals written out in one message


class FileError(ValueError):
    """A tree that no file can hold, or a file that cannot be read as it was written."""


# ---------------------------------------------------------------- names


def _find(name: str) -> Any:
    """Return the class or function of an import name, from a trusted module only."""
    module, _, path = name.partition(":")
    if module == "builtins":  # float as a type is data, print is not
        found = getattr(builtins, path, None)
        if isinstance(found, type):
            return found
        raise FileError(f"{name} is no type, and a file may not name it")
    if _top(module) in PACKAGES:
        try:
            found = importlib.import_module(module)
        except ImportError as error:
            raise FileError(f"{module} cannot be imported: {error}") from error
    elif _is_open(module):
        found = sys.modules[module]
    else:
        raise FileError(
            f"{name} is not of a package that a file may import. If it is yours, "
            f"import {module} first"
        )
    for part in path.split("."):
        found = getattr(found, part, None)
    if found is None:
        raise FileError(f"{module} has no {path} here")
    # A name may lead through a module into another one, such as os.
    home = getattr(found, "__module__", None) or module
    if _top(home) not in PACKAGES and not _is_open(home):
        raise FileError(f"{name} leads to {home}, which is not of the suite")
    return found


def _is_open(module: str) -> bool:
    """Whether the user has imported this module; the standard library never counts."""
    return module in sys.modules and _top(module) not in sys.stdlib_module_names


def _name(x: Any) -> str | None:
    """Return the import name that gives this very object back, or None."""
    module, path = getattr(x, "__module__", None), getattr(x, "__qualname__", None)
    if type(module) is not str or type(path) is not str:
        return None
    try:
        return f"{module}:{path}" if _find(f"{module}:{path}") is x else None
    except FileError:
        return None


@functools.cache
def _version(package: str) -> str:
    """Return the version of a top-level package, with its commit if it is a checkout.

    The version that a package states is written when it is installed, so in a checkout
    it stays the same from commit to commit.
    """
    if package == "builtins":
        return platform.python_version()
    module = sys.modules.get(package)
    version = getattr(module, "__version__", "unknown")
    if version == "unknown":
        with suppress(importlib.metadata.PackageNotFoundError):
            version = importlib.metadata.version(package)
    commit = _commit(getattr(module, "__file__", None))
    return f"{version} at {commit}" if commit else str(version)


def _commit(file: str | None) -> str | None:
    """Return the commit of the checkout that tracks a file, or None."""
    if file is None:
        return None
    folder, name = os.path.split(os.path.realpath(file))
    git = functools.partial(
        subprocess.run, cwd=folder, capture_output=True, text=True, check=True
    )
    try:
        # A package that is only installed below a checkout is not part of it.
        git(["git", "ls-files", "--error-unmatch", name])
        found = git(["git", "describe", "--always", "--dirty", "--exclude=*"])
    except (OSError, subprocess.CalledProcessError):
        return None
    return found.stdout.strip()


def _top(name: str) -> str:
    """Return the top-level package of an import name."""
    return name.partition(":")[0].partition(".")[0]


def _class_name(cls: type) -> str:
    return f"{cls.__module__}:{cls.__qualname__}"


def _is_record(cls: type) -> bool:
    return issubclass(cls, tuple) and hasattr(cls, "_fields")


def _field_names(cls: type) -> tuple[str, ...]:
    if _is_record(cls):
        return tuple(cls._fields)
    return tuple(field.name for field in dataclasses.fields(cls))


def _attributes(x: Any) -> list[str]:
    """Return the names of everything that an object holds."""
    slots = [
        # Python stores the private slot __a of a class C under the name _C__a.
        f"_{cls.__name__.lstrip('_')}{name}"
        if name.startswith("__") and not name.endswith("__")
        else name
        for cls in type(x).__mro__
        for name in np.atleast_1d(cls.__dict__.get("__slots__", ())).tolist()
        if name not in ("__dict__", "__weakref__")
    ]
    slots = [name for name in slots if hasattr(x, name)]
    return [*getattr(x, "__dict__", ()), *slots]


def _x64() -> bool:
    return float_dtype() == np.float64


def _is_key(x: Any) -> bool:
    return jax.dtypes.issubdtype(x.dtype, jax.dtypes.prng_key)


# ---------------------------------------------------------------- comparing


def difference(a: Any, b: Any) -> str | None:
    """Say where two trees first differ, or return None if they are equal.

    Equal means the same types everywhere, the same order in mappings, and the same
    dtype, shape and bits in arrays. A NaN equals a NaN, and 0.0 is not -0.0.

    Args:
        a: The first tree.
        b: The second tree.

    Returns:
        The place and what differs there, or None.
    """
    if a is b:
        return None
    if type(a) is not type(b):
        return f": {_class_name(type(a))} and {_class_name(type(b))}"
    if isinstance(a, jax.Array | np.ndarray | np.generic):
        return _array_difference(a, b)
    if type(a) is complex:
        same = not (difference(a.real, b.real) or difference(a.imag, b.imag))
        return None if same else f": {a!r} and {b!r}"
    if type(a) is float:
        same = np.array(a).tobytes() == np.array(b).tobytes()
        return None if same or (a != a and b != b) else f": {a!r} and {b!r}"
    if isinstance(a, HostTable):
        return None if a == b else f": {a!r} and {b!r}"
    if dataclasses.is_dataclass(a) and not isinstance(a, type):
        names = _field_names(type(a))
        pairs = [
            (f".{n}", getattr(a, n, _MISSING), getattr(b, n, _MISSING)) for n in names
        ]
    elif isinstance(a, tuple | list):
        if len(a) != len(b):
            return f": lengths {len(a)} and {len(b)}"
        pairs = [(f"[{i}]", *both) for i, both in enumerate(zip(a, b, strict=True))]
    elif isinstance(a, Mapping):
        if difference(list(a), list(b)):  # True and 1 are one key to a dict
            return f": keys {list(a)} and {list(b)}"
        both = zip(a.items(), b.values(), strict=True)
        pairs = [(f"[{key}]", mine, theirs) for (key, mine), theirs in both]
    elif isinstance(a, functools.partial):
        pairs = [
            (f".{name}", getattr(a, name), getattr(b, name))
            for name in ("func", "args", "keywords")
        ]
    else:
        return None if a == b else f": {a!r} and {b!r}"[:200]
    for step, left, right in pairs:
        found = difference(left, right)
        if found:
            return step + found
    return None


_MISSING = type("Missing", (), {"__repr__": lambda self: "nothing"})()


def _array_difference(a, b) -> str | None:
    if a.dtype != b.dtype or a.shape != b.shape:
        return f": {a.dtype}{list(a.shape)} and {b.dtype}{list(b.shape)}"
    if isinstance(a, jax.Array):
        if _is_key(a):
            a, b = jax.random.key_data(a), jax.random.key_data(b)
        if a.weak_type != b.weak_type:
            return f": weak type {a.weak_type} and {b.weak_type}"
    a, b = np.asarray(a), np.asarray(b)
    if np.array_equal(_array_buffer(a), _array_buffer(b)):
        return None
    return ": the values differ"


# ---------------------------------------------------------------- what a class accepts


def _bare(cls: type, fields: Mapping[str, Any]) -> Any:
    """Make an object from its fields without running its constructor."""
    if _is_record(cls):
        return tuple.__new__(cls, fields.values())
    out = object.__new__(cls)
    for name, value in fields.items():
        object.__setattr__(out, name, value)
    return out


def _own(x: Any) -> Any:
    """Copy what a constructor could change in place, at any depth of containers."""
    if type(x) in (list, tuple):
        return type(x)(map(_own, x))
    if type(x) is dict:
        return {key: _own(value) for key, value in x.items()}
    return x.copy() if type(x) is np.ndarray and x.flags.writeable else x


def _refusal(cls: type, fields: Mapping[str, Any]) -> str | None:
    """Say why the constructor of a class would not leave these fields as they are.

    A tree may hold objects that no constructor would make: a stack of orbits, or a
    model with None for the arrays that are not fitted. So this is asked when an object
    is written and again when it is read, and only a change between the two is an error.
    """
    if _is_record(cls):
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for field in dataclasses.fields(cls):
                convert = field.metadata.get("converter")
                if convert is not None:
                    value = fields[field.name]
                    changed = difference(value, convert(_own(value)))
                    if changed:
                        return f"the converter of {field.name} changes it{changed}"
            # What a constructor changes in place must not reach the user's own object.
            trial = _bare(cls, {name: _own(value) for name, value in fields.items()})
            if issubclass(cls, eqx.Module):  # frozen, so only its checks can run
                for base in cls.__mro__:
                    if "__check_init__" in base.__dict__:
                        base.__dict__["__check_init__"](trial)
            elif hasattr(cls, "__post_init__"):
                trial.__post_init__()
                changed = difference(_bare(cls, fields), trial)
                if changed:
                    return f"__post_init__ changes it{changed}"
    except Exception as error:
        return f"{type(error).__name__}: {error}"
    return None


# ---------------------------------------------------------------- writing


class _Writer:
    """Turns a tree into JSON nodes and a list of arrays."""

    def __init__(self):
        self.arrays = []  # entries of the table in the file
        self.held = []  # the arrays themselves, which keeps their ids unique
        self.known = {}
        self.names = set()  # of every class and function
        self.classes = {}  # the fields of those that have fields
        self.inside = set()
        self.refused = []

    def refuse(self, where, why):
        self.refused.append(f"{where or 'the tree itself'}: {why}")

    def node(self, x, where):
        """Return the JSON form of one value; ``where`` is its place in the tree."""
        if x is None or type(x) in (bool, int, str):
            return x
        if type(x) is float:
            return x if math.isfinite(x) else {"float": repr(x)}
        if type(x) is complex:
            return {"complex": [self.node(x.real, where), self.node(x.imag, where)]}
        if isinstance(x, jax.Array | np.ndarray | np.generic | HostTable):
            return self.array(x, where)
        if isinstance(x, np.dtype) and x.names is None and x.subdtype is None:
            return {"dtype": _dtype_name(x)}
        if isinstance(x, enum.Enum):
            return self.member(x, where)
        name = _name(x)
        if name is not None:
            self.names.add(name)
            return {"import": name}
        if id(x) in self.inside:
            return self.refuse(where, "it holds itself")
        self.inside.add(id(x))
        try:
            return self.container(x, where)
        finally:
            self.inside.remove(id(x))

    def container(self, x, where):
        for kind in (tuple, list):
            if type(x) is kind:
                items = [self.node(v, f"{where}[{i}]") for i, v in enumerate(x)]
                return {kind.__name__: items}
        for kind, cls in _MAPPINGS.items():
            if type(x) is cls:
                return {
                    kind: [
                        [self.node(k, f"{where} key"), self.node(v, f"{where}[{k}]")]
                        for k, v in x.items()
                    ]
                }
        if type(x) is functools.partial:
            parts = (x.func, x.args, x.keywords)
            return {"partial": [self.node(part, where) for part in parts]}
        if dataclasses.is_dataclass(x) or _is_record(type(x)):
            return self.object(x, where)
        if callable(x) and getattr(x, "__qualname__", None):
            return self.refuse(
                where,
                f"the function {x.__module__}:{x.__qualname__} cannot be found again "
                "by its name. Use a function at the top of a module of your own",
            )
        return self.refuse(where, f"no rule to write a {_class_name(type(x))}")

    def named(self, cls, where):
        name = _name(cls)
        if name is None:
            self.refuse(where, f"the class {_class_name(cls)} cannot be imported")
        self.names.add(name)
        return name

    def member(self, x, where):
        cls = type(x)
        if cls.__members__.get(x.name) is not x:
            return self.refuse(where, f"{x!r} is not one member of {_class_name(cls)}")
        name = self.named(cls, where)
        return {"enum": name, "member": x.name, "value": self.node(x.value, where)}

    def object(self, x, where):
        cls = type(x)
        name = self.named(cls, where)
        if name is None:
            return None
        names = _field_names(cls)
        self.classes[name] = names
        fields = {n: getattr(x, n) for n in names if hasattr(x, n)}
        more = [
            key
            for key in _attributes(x)
            if key not in names
            and not isinstance(getattr(cls, key, None), functools.cached_property)
        ]
        if more:
            return self.refuse(where, f"{name} holds {more}, which are not its fields")
        try:
            _bare(cls, fields)
        except TypeError as error:
            return self.refuse(where, f"{name} cannot be made from fields: {error}")
        nodes = {n: self.node(v, f"{where}.{n}") for n, v in fields.items()}
        out = {"class": name, "fields": nodes}
        if _refusal(cls, fields) is not None:
            out["unusual"] = True  # its constructor would not make it like this
        return out

    def array(self, x, where):
        if id(x) in self.known:
            return {"array": self.known[id(x)]}
        entry = {}
        if isinstance(x, HostTable):
            entry["as"], entry["class"] = "table", self.named(type(x), where)
        elif isinstance(x, jax.Array):
            if is_traced(x):
                return self.refuse(where, "a traced value; save outside jit")
            entry["as"] = "jax"
            if _is_key(x):
                entry["as"], entry["impl"] = "key", str(jax.random.key_impl(x))
            elif x.weak_type:
                entry["weak"] = True
                if _weak_zero(x.dtype).dtype != x.dtype:
                    return self.refuse(where, f"a weakly typed {x.dtype} array")
        elif isinstance(x, np.generic):
            entry["as"] = "scalar"
        elif type(x) is np.ndarray:
            entry["as"] = "numpy"
            if not x.flags.writeable:
                entry["frozen"] = True
        else:
            return self.refuse(where, f"no rule to write a {_class_name(type(x))}")
        values = jax.random.key_data(x) if entry["as"] == "key" else x
        if values.dtype.hasobject:
            return self.refuse(where, "an array of Python objects")
        entry["dtype"], entry["shape"] = _dtype_name(values.dtype), list(values.shape)
        self.known[id(x)] = len(self.arrays)
        self.arrays.append(entry)
        self.held.append(x)
        return {"array": len(self.arrays) - 1}


_MAPPINGS = {
    "dict": dict,
    "mapping": types.MappingProxyType,
    "ordered": collections.OrderedDict,
}


def _is_extra(dtype: np.dtype) -> bool:
    """Whether a dtype is one that JAX adds to NumPy, such as bfloat16."""
    return dtype.kind == "V" and dtype.type is not np.void


def _dtype_name(dtype: np.dtype) -> str:
    return dtype.name if _is_extra(dtype) else dtype.str


def _host(x: Any) -> np.ndarray:
    """Return the values of an array on the host, as plain NumPy can write them."""
    if isinstance(x, jax.Array) and _is_key(x):
        x = jax.random.key_data(x)
    x = np.asarray(x)
    return x.view(f"u{x.dtype.itemsize}") if _is_extra(x.dtype) else x


def save(path: str | os.PathLike, tree: Any) -> None:
    """Write a tree of models, arrays and plain values to one file.

    The file at ``path`` is replaced in one step when the new one is complete. So a
    program that is stopped at any moment leaves the old file or the new one.

    Args:
        path: Where to write. The name is used as it is, with no suffix added.
        tree: What to write. See the module page for what a tree may hold.

    Raises:
        FileError: If something in the tree has no form in a file. The message has
            the place of each such thing, and the file at ``path`` is left alone.
    """
    writer, header = _encoded(tree)
    path = os.path.realpath(path)
    folder, name = os.path.split(path)
    part = os.path.join(folder, f".{name}.{secrets.token_hex(8)}.part")
    try:
        with open(part, "xb") as stream:
            _write(stream, writer, header)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(part, path)
    except BaseException:
        if os.path.exists(part):
            os.unlink(part)
        raise
    with suppress(
        OSError
    ):  # the new name reaches the disk now, where that can be asked
        handle = os.open(folder, os.O_RDONLY)
        try:
            os.fsync(handle)
        finally:
            os.close(handle)


def _encoded(tree):
    """Return the writer that holds the arrays, and the description of the tree."""
    writer = _Writer()
    node = writer.node(tree, "")
    if writer.refused:
        shown = writer.refused[:_SHOWN]
        if len(writer.refused) > _SHOWN:
            shown.append(f"and {len(writer.refused) - _SHOWN} more")
        raise FileError("this tree cannot be written:\n  " + "\n  ".join(shown))
    names = sorted(writer.names)
    header = {
        "format": FORMAT,
        "x64": _x64(),
        "packages": {top: _version(top) for top in map(_top, ("hwoutils", *names))},
        "names": names,
        "classes": writer.classes,
        "arrays": writer.arrays,
        "tree": node,
    }
    return writer, header


def _write(stream, writer, header):
    """Write the archive; the same tree gives the same bytes.

    The description holds the checksum that the archive makes of each array, so that an
    array that was put in the place of another one is noticed.
    """
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_STORED, allowZip64=True) as archive:
        for i, x in enumerate(writer.held):
            with archive.open(
                zipfile.ZipInfo(f"{i}.npy"), "w", force_zip64=True
            ) as member:
                np.lib.format.write_array(member, _host(x), allow_pickle=False)
        for i, entry in enumerate(header["arrays"]):
            entry["crc"] = archive.getinfo(f"{i}.npy").CRC
        archive.writestr(zipfile.ZipInfo(_TREE), json.dumps(header, allow_nan=False))


def _copied(tree):
    """Send a tree through a file in memory; for tests of what can be stored."""
    stream = io.BytesIO()
    _write(stream, *_encoded(tree))
    return load(stream)


# ---------------------------------------------------------------- reading


class _Reader:
    """Turns JSON nodes back into values, and reads only the arrays that they name."""

    def __init__(self, archive, header, changed):
        self.archive = archive
        self.header = header
        self.changed = changed
        self.arrays = {}
        # A converter that takes the precision in force would change every value here.
        self.asks = header["x64"] == _x64()

    def value(self, node, where):
        if type(node) is not dict:
            return node
        kind = next(iter(node))
        inside = node[kind]
        if kind in ("tuple", "list"):
            items = [self.value(v, f"{where}[{i}]") for i, v in enumerate(inside)]
            return tuple(items) if kind == "tuple" else items
        if kind in _MAPPINGS:
            items = {}
            for k, v in inside:
                key = self.value(k, where)
                items[key] = self.value(v, f"{where}[{key}]")
            return items if kind == "dict" else _MAPPINGS[kind](items)
        if kind == "array":
            return self.array(inside, where)
        if kind == "class":
            return self.object(node, where)
        if kind == "float":
            return float(inside)
        if kind == "complex":
            return complex(*(self.value(part, where) for part in inside))
        if kind == "dtype":
            return jnp.dtype(inside)
        if kind == "import":
            return _found(inside, where)
        if kind == "enum":
            return self.member(node, where)
        if kind == "partial":
            func, args, keywords = (self.value(part, where) for part in inside)
            return functools.partial(func, *args, **keywords)
        raise FileError(f"{where}: unknown kind of value {kind!r}")

    def member(self, node, where):
        cls = _found(node["enum"], where)
        found = cls.__members__.get(node["member"])
        value = self.value(node["value"], where)
        if found is None or difference(found.value, value):
            raise FileError(
                f"{where}: {node['enum']} has no member {node['member']} of the value "
                f"{value!r} here"
            )
        return found

    def object(self, node, where):
        name = node["class"]
        fields = {n: self.value(v, f"{where}.{n}") for n, v in node["fields"].items()}
        if name in self.changed:
            return self.changed[name](fields)
        cls = _find(name)
        fields = {n: fields[n] for n in _field_names(cls) if n in fields}
        if self.asks and "unusual" not in node:
            why = _refusal(cls, fields)
            if why:
                raise FileError(
                    f"{where or 'the tree itself'}: {name} took these values when they "
                    f"were written with {_origin(self.header, name)}, and refuses them "
                    f"here with {_version(_top(name))}: {why}.\n{_WAYS}"
                )
        return _bare(cls, fields)

    def array(self, index, where):
        if index not in self.arrays:
            entry = self.header["arrays"][index]
            try:
                if self.archive.getinfo(f"{index}.npy").CRC != entry["crc"]:
                    raise ValueError("its values are not those that were written")
                with self.archive.open(f"{index}.npy") as member:
                    raw = np.lib.format.read_array(member, allow_pickle=False)
            except (KeyError, ValueError) as error:
                raise FileError(
                    f"{where}: array {index} cannot be read: {error}"
                ) from error
            if raw.dtype.str != entry["dtype"] and raw.dtype.kind == "u":
                raw = raw.view(jnp.dtype(entry["dtype"]))
            if [_dtype_name(raw.dtype), list(raw.shape)] != [
                entry["dtype"],
                entry["shape"],
            ]:
                raise FileError(f"{where}: the file is damaged, its parts do not fit")
            self.arrays[index] = self.wrapped(raw, entry, where)
        return self.arrays[index]

    def wrapped(self, raw, entry, where):
        """Return stored values as the kind of array that they were."""
        kind = entry["as"]
        if kind == "scalar":
            return raw[()]
        if kind == "numpy":
            raw.setflags(write="frozen" not in entry)
            return raw
        if kind == "table":
            cls = _found(entry["class"], where)
            try:
                table = cls(raw)
                changed = difference(raw, table.values)
            except Exception as error:
                changed = f": {error}"
            if changed:
                raise FileError(
                    f"{where}: {entry['class']} refuses or changes its values, written "
                    f"with {_origin(self.header, entry['class'])}{changed}"
                )
            return table
        out = _on_device(raw, "weak" in entry)
        return (
            jax.random.wrap_key_data(out, impl=entry["impl"]) if kind == "key" else out
        )


def _on_device(raw, weak):
    if jax.dtypes.canonicalize_dtype(raw.dtype) != raw.dtype:
        raise FileError(
            f"the file holds {raw.dtype} arrays, and JAX runs with 32 bits here. Call "
            "hwoutils.enable_x64() before you read it"
        )
    out = jnp.asarray(raw)
    if weak:
        zero = _weak_zero(raw.dtype)
        out = jax.lax.full_like(zero, 0, shape=raw.shape).at[...].set(out)
    if out.dtype != raw.dtype or out.weak_type != weak:
        raise FileError(
            f"no {'weakly typed ' * weak}{raw.dtype} array can be made with JAX at "
            f"{64 if _x64() else 32} bits"
        )
    return out


def _weak_zero(dtype):
    """Return a weakly typed zero of the kind of a dtype, at the width in force."""
    return jnp.asarray(dtype.type(0).item())


def _found(name, where):
    try:
        return _find(name)
    except FileError as error:
        raise FileError(f"{where or 'the tree itself'}: {error}") from error


def _origin(header, name):
    return f"{_top(name)} {header['packages'][_top(name)]}"


_WAYS = (
    "Read the file with the versions that wrote it, or give load a function for each "
    "such class that makes today's object from a dict of the stored fields: "
    "changed={'package.module:Class': function}"
)


def _class_changes(header, node, changed):
    """Refuse the classes under a node that have other fields than in the file."""
    found, stack = set(), [node]
    while stack:
        one = stack.pop()
        if type(one) is list:
            stack.extend(one)
        elif type(one) is dict:
            if "class" in one:
                found.add(one["class"])
            stack.extend(one.values())
    lines = []
    for name in sorted(found - set(changed)):
        try:
            cls = _find(name)
        except FileError as error:
            lines.append(str(error))
            continue
        if not isinstance(cls, type) or not (
            dataclasses.is_dataclass(cls) or _is_record(cls)
        ):
            lines.append(f"{name} is no class with fields here")
            continue
        then, now = header["classes"][name], _field_names(cls)
        gone = [n for n in then if n not in now]
        new = [n for n in now if n not in then]
        if gone or new:
            lines.append(
                f"{name} was written with {_origin(header, name)}, and here is "
                f"{_version(_top(name))}."
                + f" The file has {gone}, which the class has not." * bool(gone)
                + f" The class has {new}, which the file has not." * bool(new)
            )
    if lines:
        raise FileError(
            "classes in this file have changed:\n  " + "\n  ".join(lines) + "\n" + _WAYS
        )


def _step(node, segment, path):
    """Follow one step of a model path from node to node."""
    kind = next(iter(node)) if type(node) is dict else None
    if segment.startswith("["):
        key = segment[1:-1]
        if kind in _MAPPINGS:
            plain = {k: v for k, v in node[kind] if type(k) is not dict}
            return plain[_key(plain, key, path)]
        if kind in ("tuple", "list"):
            names = [
                one.get("fields", {}).get("name") if type(one) is dict else None
                for one in node[kind]
            ]
            index = _index(names, key, path)
            if index < len(names):
                return node[kind][index]
    elif kind == "class" and segment in node["fields"]:
        return node["fields"][segment]
    raise ValueError(f"model path {path!r}: the file has no {segment} there")


@contextmanager
def _opened(source):
    """Open an archive and give it with its header; a broken one is refused."""
    try:
        with zipfile.ZipFile(source) as archive:
            if _TREE not in archive.namelist():
                raise FileError(f"{source} was not written by hwoutils.files")
            header = json.loads(archive.read(_TREE))
            if header["format"] != FORMAT:
                raise FileError(
                    f"{source} has format {header['format']}, written with hwoutils "
                    f"{header['packages']['hwoutils']}. This hwoutils reads {FORMAT}"
                )
            yield archive, header
    except zipfile.BadZipFile as error:
        raise FileError(f"{source} is damaged or not such a file: {error}") from error


def load(
    path: str | os.PathLike,
    part: str = "",
    *,
    changed: Mapping[str, Callable[[dict], Any]] | None = None,
) -> Any:
    """Read a tree, or one part of it, from a file that :func:`save` wrote.

    Args:
        path: The file.
        part: Model path of the part to read, as for
            :func:`hwoutils.model_paths.resolve`, for example
            ``"[observers][jwst].instruments[f444w]"``. Only the arrays of that part
            are read from the disk. The empty path reads everything.
        changed: For classes that are not today what they were when the file was
            written: the import name of the class in the file, and a function. It gets a
            dict of the stored fields, and what it returns stands in the tree.

    Returns:
        The tree, equal to the last bit to the one that was written. JAX arrays are on
        the default device.

    Raises:
        FileError: If the file is damaged, if a class or function that it names is not
            there, if a class has changed, or if JAX cannot hold the stored dtypes. The
            message names the class or the place.
        ValueError: If the file has no such part.
    """
    with _opened(path) as (archive, header):
        node = header["tree"]
        for segment in _segments(part):
            node = _step(node, segment, part)
        reader = _Reader(archive, header, dict(changed or {}))
        _class_changes(header, node, reader.changed)
        if not reader.asks:
            warnings.warn(
                f"{path} was written with JAX at {64 if header['x64'] else 32} bits "
                "and is read at another setting, so no class was asked whether it "
                "still takes its values",
                UnverifiedWarning,
                stacklevel=2,
            )
        return reader.value(node, part)


def origins(path: str | os.PathLike) -> dict[str, str]:
    """Return which library and version each class and function of a file came from.

    Args:
        path: The file.

    Returns:
        The library and its version by import name, for example
        ``{"optixstuff.grids:PixelGrid": "optixstuff 0.4.1"}``. A library that ran
        from a git checkout has its commit as well, as in ``"optixstuff 0.4.1 at
        0f3ce4c"``, with ``-dirty`` if tracked files had changes.
    """
    with _opened(path) as (_, header):
        return {name: _origin(header, name) for name in header["names"]}
