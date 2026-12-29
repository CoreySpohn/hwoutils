"""Leaf converters, leaf checks and the static host tables for Equinox models.

Every numeric leaf of a model is a ``jax.Array``. Floating leaves share
the model precision and have a strong type;
integer and boolean leaves keep their kind. NumPy arrays, NumPy scalars and
Python numbers are never leaves: a Python number lives on a ``static=True``
field or is converted. Conversion is declared on the field::

    class Disk(eqx.Module):
        radius_au: jax.Array = eqx.field(converter=as_float_leaf)
        mask: jax.Array = eqx.field(converter=as_leaf)

Equinox runs converters after ``__init__``, so a custom ``__init__`` that
derives from a field converts its local first. ``eqx.tree_at`` bypasses
converters: pass replacement values through :func:`as_float_leaf`, and call
:func:`require_tree` where a model enters a fit or an exposure.

Three predicates decide what a leaf is, and nothing else tests array types:
:func:`is_data` (slice, stack, copy or serialize it), :func:`is_param` (free,
read, perturb or differentiate it) and :func:`is_traced` (host-only guards).
Both array predicates include NumPy, so a NumPy leaf that slips through is
still found and refused.

Data that a host build or a static layout depends on, such as a wavelength
grid an operator is built on, is a :class:`HostGrid`: immutable float64 on
the host, hashed and compared by a digest, stored on a static field. A host
declaration of any shape that only host code reads (admission, digests,
layout, plotting) is a :class:`HostTable`, of which ``HostGrid`` is the 1D
finite float64 case.
"""

import contextlib
import dataclasses
import hashlib
import reprlib
from collections.abc import Callable, Iterable, Iterator
from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from hwoutils.precision import (
    PrecisionError,
    _as_inexact_array,
    _precision_of_leaves,
    _strong_array,
    complex_of,
    float_dtype,
    require_float64,
)

__all__ = [
    "FOREIGN_PACKAGES",
    "HostGrid",
    "HostTable",
    "LeafViolation",
    "as_array_leaf",
    "as_bulk_leaf",
    "as_complex_leaf",
    "as_float64",
    "as_float_leaf",
    "as_leaf",
    "canonical",
    "check_tree",
    "holds_tracer",
    "is_concrete",
    "is_data",
    "is_foreign",
    "is_key",
    "is_none",
    "is_owned",
    "is_param",
    "is_traced",
    "optional",
    "refuse_if",
    "require_increasing",
    "require_index",
    "require_range",
    "require_tree",
]

FOREIGN_PACKAGES = frozenset({"diffrax", "equinox", "interpax", "lineax", "optimistix"})
"""Third-party packages whose Modules the leaf rule does not enter.

An entry may be a dotted module path. Equinox is exempt as a whole (its
wrappers such as ``eqx.filter_jit`` and ``eqx.filter_grad``, and ``eqx.nn``)
except ``eqx.Partial``, which holds user leaves and is entered."""

_PYTHON_NUMBERS = (bool, int, float, complex)


def is_data(x: Any) -> bool:
    """Return True for a leaf that is data: a JAX or NumPy array or scalar.

    Use it to slice, stack, copy or serialize leaves.

    Args:
        x: Any pytree leaf.

    Returns:
        ``eqx.is_array(x)``.
    """
    return eqx.is_array(x)


def is_param(x: Any) -> bool:
    """Return True for a floating or complex array leaf, which a fit may free.

    Use it to free, read, hold, perturb or differentiate leaves.

    Args:
        x: Any pytree leaf.

    Returns:
        ``eqx.is_inexact_array(x)``.
    """
    return eqx.is_inexact_array(x)


def is_none(x: Any) -> bool:
    """Return True for None.

    Pass it as ``is_leaf`` so that a tree keeps the places that hold nothing.

    Args:
        x: Any pytree node.

    Returns:
        ``x is None``.
    """
    return x is None


def is_traced(x: Any) -> bool:
    """Return True for a value under a JAX trace; for host-only guards.

    Args:
        x: Any value.

    Returns:
        ``isinstance(x, jax.core.Tracer)``.
    """
    return isinstance(x, jax.core.Tracer)


def is_key(x: Any) -> bool:
    """Return True for an array of typed PRNG keys, which are not numbers.

    Args:
        x: Any value.

    Returns:
        Whether it has a dtype, and that is one of a key.
    """
    dtype = getattr(x, "dtype", None)
    return dtype is not None and jax.dtypes.issubdtype(dtype, jax.dtypes.prng_key)


def _refuse_key(x, helper: str) -> None:
    if is_key(x):
        raise TypeError(
            "a typed PRNG key is not a number; declare the field without a "
            f"converter (a key is already a valid leaf) instead of {helper}"
        )


def _source_dtype(x) -> np.dtype:
    """Dtype of an array, scalar or nested sequence, without a device copy."""
    dtype = getattr(x, "dtype", None)
    if dtype is not None:
        return np.dtype(dtype)
    # A nested sequence can contain tracers even though it has no dtype itself.
    if not is_concrete(x):
        return jnp.result_type(*jax.tree.leaves(x))
    return np.asarray(x).dtype


def _refuse_lossy_narrowing(host, got, target) -> None:
    """Raise if narrowing ``host`` to ``got`` overflowed or underflowed a value."""
    real = np.finfo(target)
    # Check real and imaginary parts separately: a surviving real part can
    # hide an imaginary part that underflowed, and conversely.
    components = [(host.real, got.real)]
    if np.iscomplexobj(host):
        components.append((host.imag, got.imag))
    for before, after in components:
        finite = np.isfinite(before)
        if (finite & ~np.isfinite(after)).any():
            raise ValueError(
                f"finite values do not fit {target.name}, which holds up to "
                f"{float(real.max):.3e}; choose a wider precision or rescale "
                "the quantity"
            )
        if (finite & (before != 0) & (after == 0)).any():
            raise ValueError(
                f"nonzero values underflow to zero in {target.name}, whose "
                f"smallest positive value is {float(real.smallest_subnormal):.3e}; "
                "choose a wider precision or rescale the quantity"
            )


def _cast_inexact(x, source, target):
    """Cast to a strong real or complex dtype and check concrete narrowing."""
    if source == np.dtype(object):
        try:
            x = np.asarray(x, dtype=np.complex128 if target.kind == "c" else np.float64)
        except (OverflowError, TypeError, ValueError) as err:
            raise ValueError(
                f"{reprlib.repr(x)} does not fit a {target.name} leaf: {err}"
            ) from err
        source = x.dtype
    with np.errstate(over="ignore", under="ignore"):
        out = _as_inexact_array(x, target)
    if source == target or is_traced(out) or not jnp.issubdtype(source, jnp.inexact):
        return out
    real = jnp.finfo(target)
    if jnp.finfo(source).bits <= real.bits:
        return out
    _refuse_lossy_narrowing(np.asarray(x), np.asarray(out), target)
    return out


def as_float_leaf(x: Any) -> jax.Array:
    """Convert a physical quantity to a strong real floating leaf.

    Strong JAX float32 and float64 arrays and tracers retain their dtype.
    Other real inputs take the construction default.

    Args:
        x: The value to store.

    Returns:
        A strongly typed floating JAX array.

    Raises:
        TypeError: If the input is complex or a typed PRNG key.
        PrecisionError: If a strong float64 input requires x64.
        ValueError: If a concrete finite value overflows or underflows to zero.
    """
    _refuse_key(x, "as_float_leaf")
    source = _source_dtype(x)
    if np.issubdtype(source, np.complexfloating):
        raise TypeError(
            "a complex value cannot be stored on a real field; declare the "
            "field with as_complex_leaf"
        )
    if _strong_array(x) and source in (np.float32, np.float64):
        if source == np.float64:
            require_float64("as_float_leaf")
        return x
    return _cast_inexact(x, source, float_dtype())


def as_float64(x: Any) -> jax.Array:
    """Convert a real value to a strong float64 array, widening a narrower one.

    For the entry of code that needs 64 bits, such as a sum over many pixels or a log
    density.

    Args:
        x: The value to convert.

    Returns:
        A strongly typed float64 JAX array.

    Raises:
        PrecisionError: If x64 is not enabled.
        TypeError: If the input is complex or a typed PRNG key.
    """
    require_float64("as_float64")
    return as_float_leaf(x).astype(float_dtype())


def as_complex_leaf(x: Any) -> jax.Array:
    """Convert a value to a strong complex leaf at its construction precision.

    Strong JAX complex arrays retain their dtype. A strong JAX float32 or
    float64 array takes its complex partner. Other inputs use the default.

    Args:
        x: The value to store, real or complex.

    Returns:
        A strongly typed complex JAX array.
    """
    _refuse_key(x, "as_complex_leaf")
    source = _source_dtype(x)
    target = float_dtype()
    if _strong_array(x):
        if source in (np.float64, np.complex128):
            require_float64("as_complex_leaf")
        if np.issubdtype(source, np.complexfloating):
            return x
        if source in (np.float32, np.float64):
            target = source
    return _cast_inexact(x, source, complex_of(target))


def _check_integer_range(x, target: np.dtype) -> None:
    """Refuse a concrete integer input that does not fit the target dtype."""
    if is_traced(x):
        return
    values = np.asarray(x)
    if values.size == 0:
        return
    info = np.iinfo(target)
    low, high = values.min(), values.max()
    if low < info.min or high > info.max:
        raise ValueError(
            f"integer values from {reprlib.repr(int(low))} to "
            f"{reprlib.repr(int(high))} do not fit {target.name}, which "
            f"holds {info.min} to {info.max}; enable x64, or store an identifier "
            "that is not an index as static metadata"
        )


def as_leaf(x: Any) -> jax.Array:
    """Convert a value to a strong leaf, keeping its kind.

    Booleans stay boolean and integers stay integer, in JAX's canonical width;
    a concrete integer that does not fit that width is refused rather than
    wrapped. Strong JAX arrays of float32 or float64 precision retain their
    dtype, complex ones too, as under :func:`as_float_leaf`. Other floats go to
    the active float dtype and other complex values to the active complex dtype.
    For indices, masks, optical amplitudes and generic data.

    Args:
        x: The value to store.

    Returns:
        A strongly typed ``jax.Array`` of the same kind as ``x``.

    Raises:
        ValueError: If a concrete integer (a Python integer included) does not
            fit the canonical integer dtype (int32 or uint32 without x64).
        TypeError: If ``x`` is a typed PRNG key; declare the field without a
            converter.
        PrecisionError: If a strong input of 64-bit real precision requires x64.
    """
    if _strong_array(x) and jnp.issubdtype(x.dtype, jnp.inexact):
        precision = jnp.finfo(x.dtype).dtype
        if precision == np.float64:
            require_float64("as_leaf")
        if precision in (np.float32, np.float64):
            return x
    return _as_leaf(x, float_dtype())


as_array_leaf = as_leaf
"""The same function as :func:`as_leaf`, under the name that ``hwoutils`` exports."""


def _as_leaf(x, precision, *, bulk=False):
    _refuse_key(x, "as_leaf")
    source = _source_dtype(x)
    if bulk and jnp.issubdtype(source, jnp.inexact):
        return _as_bulk_leaf(x, source, precision)
    if precision is None:
        precision = float_dtype()
    if source == np.dtype(object) and not is_traced(x):
        values = np.asarray(x, dtype=object)
        if values.size and all(isinstance(v, int) for v in values.ravel()):
            target = np.dtype(jax.dtypes.canonicalize_dtype(np.int64))
            _check_integer_range(x, target)
            source = np.dtype(np.int64)
    if source == np.bool_:
        target = np.dtype(np.bool_)
    elif np.issubdtype(source, np.integer):
        target = np.dtype(jax.dtypes.canonicalize_dtype(source))
        if target.itemsize < source.itemsize or (
            np.issubdtype(source, np.unsignedinteger)
            != np.issubdtype(target, np.unsignedinteger)
        ):
            _check_integer_range(x, target)
    elif np.issubdtype(source, np.complexfloating):
        return _cast_inexact(x, source, complex_of(precision))
    else:
        return _cast_inexact(x, source, precision)
    return jnp.asarray(x, dtype=target)


def as_bulk_leaf(x: Any) -> jax.Array:
    """Store a real or complex bulk table, preserving a narrower input dtype.

    Readers cast the stored table with ``like(table, owner)`` at use. None
    stays None, so an optional table can declare this converter and keep its
    bulk waiver.

    Args:
        x: The table to store, or None.

    Returns:
        A strongly typed floating or complex JAX array, or None.
    """
    if x is None:
        return None
    _refuse_key(x, "as_bulk_leaf")
    return _as_bulk_leaf(x, _source_dtype(x), float_dtype())


def _as_bulk_leaf(x, source, precision):
    """Retain floating storage when no narrower precision was requested."""
    if jnp.issubdtype(source, jnp.inexact):
        storage = jnp.finfo(source).dtype
        if precision is None or storage.itemsize <= precision.itemsize:
            if _strong_array(x):
                return x
            if storage == np.float64:
                require_float64("64-bit bulk storage")
            return _cast_inexact(x, source, source)
    target = float_dtype() if precision is None else precision
    if np.issubdtype(source, np.complexfloating):
        target = complex_of(target)
    return _cast_inexact(x, source, target)


class LeafViolation(NamedTuple):
    """A leaf that breaks the leaf rule.

    Attributes:
        path: Key path of the leaf, as ``jax.tree_util.keystr`` writes it.
        type: Type name of the leaf.
        dtype: Dtype name of the leaf, or ``""`` for a Python number.
        reason: What is wrong with it.
    """

    path: str
    type: str
    dtype: str
    reason: str


def _package(cls: type) -> str:
    return cls.__module__.partition(".")[0]


def is_owned(module: Any, packages: Iterable[str]) -> bool:
    """Return True when any class in the Module's MRO is defined in ``packages``.

    A user's subclass of an owned abstract class is owned, since it inherits
    the contract.

    Args:
        module: An ``eqx.Module`` instance.
        packages: Top-level package names.

    Returns:
        Whether the Module is owned by one of the packages.
    """
    packages = frozenset(packages)
    return any(_package(cls) in packages for cls in type(module).__mro__)


def _children(node):
    """Direct children of a pytree node with their keys, or None for a leaf."""
    flat, _ = jax.tree_util.tree_flatten_with_path(
        node, is_leaf=lambda x: x is not node
    )
    if len(flat) == 1 and flat[0][0] == () and flat[0][1] is node:
        return None
    return flat


def _bulk_fields(module) -> frozenset[str]:
    return frozenset(
        field.name
        for field in dataclasses.fields(module)
        if field.metadata.get("converter") is as_bulk_leaf
    )


def _walk(
    tree, enter: Callable[[Any], bool], bulk: frozenset[str]
) -> Iterator[tuple[tuple, Any, bool]]:
    """Yield ``(key path, leaf, bulk allowed)`` for the leaves to check.

    A Module for which ``enter`` is False is skipped with its whole subtree.
    A leaf under a field declared with ``as_bulk_leaf``, or under a path in
    ``bulk``, may keep its storage dtype.
    """
    stack = [((), tree, False)]
    while stack:
        path, node, allowed = stack.pop()
        if bulk and not allowed:
            allowed = jax.tree_util.keystr(path) in bulk
        fields = frozenset()
        if isinstance(node, eqx.Module):
            if path and not enter(node):
                continue
            fields = _bulk_fields(node)
        children = _children(node)
        if children is None:
            yield path, node, allowed
            continue
        for key_path, child in reversed(children):
            if child is None:
                continue
            name = getattr(key_path[0], "name", None) if key_path else None
            stack.append((path + key_path, child, allowed or name in fields))


def _violation(path, leaf, allowed: bool) -> LeafViolation | None:
    """Return the violation of one leaf against the leaf type rules, or None."""
    name = jax.tree_util.keystr(path)
    kind = type(leaf).__name__
    if isinstance(leaf, np.ndarray | np.generic):
        return LeafViolation(name, kind, leaf.dtype.name, "NumPy leaf")
    if isinstance(leaf, _PYTHON_NUMBERS):
        return LeafViolation(name, kind, "", "Python number leaf")
    if not isinstance(leaf, jax.Array | jax.core.Tracer):
        return None
    if is_key(leaf):
        return None
    dtype = np.dtype(leaf.dtype)
    if getattr(leaf, "weak_type", False):
        return LeafViolation(name, kind, dtype.name, "weakly typed leaf")
    if (
        not allowed
        and jnp.issubdtype(dtype, jnp.inexact)
        and dtype not in (np.float32, np.float64, np.complex64, np.complex128)
    ):
        return LeafViolation(name, kind, dtype.name, "unsupported floating dtype")
    return None


def _check(tree, enter, bulk, *, report_mixed=False) -> tuple[LeafViolation, ...]:
    leaves = list(_walk(tree, enter, frozenset(bulk)))
    found = [
        issue
        for path, leaf, allowed in leaves
        if (issue := _violation(path, leaf, allowed)) is not None
    ]
    if found and not report_mixed:
        return tuple(found)
    try:
        _precision_of_leaves(leaf for _, leaf, allowed in leaves if not allowed)
    except PrecisionError as error:
        if not report_mixed:
            raise
        found.append(LeafViolation("", type(tree).__name__, "", str(error)))
    return tuple(found)


def check_tree(
    tree: Any, *, bulk: Iterable[str] = (), foreign: Iterable[str] = ()
) -> tuple[LeafViolation, ...]:
    """Return the leaves of a tree that break the leaf rule.

    A violation is a NumPy array or scalar, a Python number, a weakly typed
    array, or an unsupported floating dtype (including float16 and bfloat16).
    A typed PRNG key is a valid leaf.
    A leaf under a field declared with ``as_bulk_leaf``, or at a path named in
    ``bulk``, may keep its storage dtype. The walk enters every Module except
    those that :func:`is_foreign` names, so a user's own Module is checked too.

    Args:
        tree: Any pytree, usually a model.
        bulk: Key paths (``jax.tree_util.keystr`` form) of waived bulk cubes.
        foreign: Extra third-party package names whose Modules are skipped.

    Returns:
        The violations, in tree order; empty when the tree follows the rule.

    Raises:
        PrecisionError: If non-bulk leaves disagree on precision.
    """
    foreign = frozenset(foreign)
    if is_foreign(tree, foreign):
        return ()
    return _check(tree, lambda module: not is_foreign(module, foreign), bulk)


def is_foreign(module: Any, foreign: Iterable[str] = ()) -> bool:
    """Return whether a Module is opaque to canonicalization and entry checks.

    Args:
        module: Any pytree node.
        foreign: Extra package or dotted module names to skip.

    Returns:
        Whether the Module belongs to a foreign package. Equinox Partial
        always exposes its bound arguments.
    """
    if not isinstance(module, eqx.Module) or isinstance(module, eqx.Partial):
        return False
    name = type(module).__module__
    return any(
        name == f or name.startswith(f + ".")
        for f in FOREIGN_PACKAGES | frozenset(foreign)
    )


def require_tree(
    tree: Any, *, bulk: Iterable[str] = (), foreign: Iterable[str] = ()
) -> None:
    """Refuse a tree with any leaf that :func:`check_tree` finds.

    The entry check of a fit or an exposure build.

    Args:
        tree: The model or scene to check.
        bulk: Key paths (``jax.tree_util.keystr`` form) of waived bulk cubes.
        foreign: Extra third-party package names whose Modules are skipped.

    Raises:
        TypeError: If a leaf breaks the type rules, naming each path.
        PrecisionError: If non-bulk leaves disagree on precision.
    """
    found = check_tree(tree, bulk=bulk, foreign=foreign)
    if found:
        lines = "\n".join(
            f"  {v.path or '<root>'}: {v.type}"
            + (f" {v.dtype}" if v.dtype else "")
            + f" ({v.reason})"
            for v in found
        )
        raise TypeError(
            "the model holds leaves that are not strong JAX arrays of supported "
            "precision; build it through its constructors, or pass replacement "
            f"values through as_float_leaf or as_leaf:\n{lines}"
        )


def _is_number(x) -> bool:
    return isinstance(x, _PYTHON_NUMBERS) or (is_data(x) and not is_key(x))


def canonical(
    tree: Any, *, precision=None, device: Any = None, foreign: Iterable[str] = ()
) -> Any:
    """Cast numeric leaves to strong JAX arrays, preserving narrow bulk storage.

    Working leaves share the requested real precision. Bulk tables retain their
    storage dtype unless an explicit precision narrows them. Integers and
    booleans keep their kind. Typed keys and foreign Modules pass through.

    Args:
        tree: Any pytree.
        precision: Float32 or float64 dtype or name. Defaults to the
            construction precision.
        device: Device or sharding on which to stage and place the arrays.
        foreign: Extra third-party package names whose Modules are kept as is.

    Returns:
        The tree with canonical leaves.

    Raises:
        PrecisionError: If the requested precision is unsupported or unavailable.
        ValueError: If a concrete value overflows or underflows to zero.
    """
    try:
        dtype = float_dtype() if precision is None else np.dtype(precision)
    except TypeError as error:
        raise PrecisionError(
            f"Expected float32 or float64, got {precision!r}."
        ) from error
    if dtype not in (np.float32, np.float64):
        raise PrecisionError(f"Expected float32 or float64, got {dtype}.")
    if dtype == np.float64:
        require_float64("canonical")
    foreign = frozenset(foreign)

    def stop(x):
        return is_foreign(x, foreign)

    if device is None:
        staging = contextlib.nullcontext()
    else:
        if isinstance(device, jax.Device):
            stage = device
        else:
            stage = min(device.device_set, key=lambda d: d.id)
        staging = jax.default_device(stage)

    if stop(tree):
        return tree
    bulk_paths = {
        path
        for path, _, bulk in _walk(tree, lambda node: not stop(node), frozenset())
        if bulk
    }

    requested = None if precision is None else dtype

    def convert(path, leaf):
        if stop(leaf) or not _is_number(leaf):
            return leaf
        with staging:
            out = _as_leaf(leaf, requested, bulk=path in bulk_paths)
        return out if device is None else jax.device_put(out, device)

    return jax.tree.map_with_path(convert, tree, is_leaf=stop)


def holds_tracer(values) -> bool:
    """Whether a value, or an element of a nested list or tuple, is traced.

    Only Python sequences are entered: an array (an ndarray subclass with a
    pytree registration included) is concrete by type, and walking it as a
    pytree could build host tables again.

    Args:
        values: A value, or a nested list or tuple of values.

    Returns:
        True when any entry is a JAX tracer.
    """
    if is_traced(values):
        return True
    if isinstance(values, (list, tuple)):
        return any(holds_tracer(item) for item in values)
    return False


def is_concrete(*trees: Any) -> bool:
    """Whether no leaf of any tree is a tracer, so a host check can read them.

    Every leaf is walked, not arrays only, so a tracer held in a tuple, a dict
    or a Module is found. Python numbers, NumPy values and ``None`` are
    concrete.

    Args:
        *trees: Any pytrees.

    Returns:
        True when no leaf is a JAX tracer (also when no tree is given).
    """
    return not any(is_traced(leaf) for leaf in jax.tree.leaves(trees))


def require_range(
    name: str,
    value: Any,
    low: float = -float("inf"),
    high: float = float("inf"),
    *,
    open_low: bool = False,
    open_high: bool = False,
) -> None:
    """Refuse a concrete value that is nonfinite or outside a range.

    A construction-time check for host values. A traced value is not checked,
    so a constructor can call it under ``jit``. A container that mixes traced
    and concrete leaves has its concrete leaves checked and its traced leaves
    skipped.

    Each element is compared in the dtype of the value itself, with no
    narrowing or widening first: a float64 value of ``1 + 1e-12`` against a
    bound of ``1`` is refused, while the same Python float held as float32 is
    not. A bool counts as the number 0 or 1.

    Args:
        name: The parameter name used in the message.
        value: A number or an array, or a pytree of them; every element is
            checked. For concrete values, a plain list or tuple is read as one
            array, as NumPy reads it, and any other container is read leaf by leaf.
        low: Lower bound, inclusive unless ``open_low``.
        high: Upper bound, inclusive unless ``open_high``.
        open_low: Exclude ``low`` itself.
        open_high: Exclude ``high`` itself.

    Raises:
        ValueError: If any element is NaN, infinite, complex or outside the
            range. The message reads ``"<name> must be finite and in [low,
            high]"``, with ``(`` or ``)`` for an open end. An infinite bound is
            never included, so it always prints with an open bracket, as in
            ``[0.0, inf)``.
        TypeError: If a concrete leaf is not a real number or an array of real
            numbers (``None``, a string, a PRNG key, a ragged list). The
            message names the argument.
    """
    if is_concrete(value):
        leaves = jax.tree.leaves(
            value, is_leaf=lambda x: x is None or type(x) in (list, tuple)
        )
    else:
        leaves = [
            leaf
            for leaf in jax.tree.leaves(value, is_leaf=is_none)
            if not is_traced(leaf)
        ]
    for leaf in leaves:
        _require_range_leaf(name, leaf, low, high, open_low, open_high)


def _require_range_leaf(name, leaf, low, high, open_low, open_high):
    """Check one concrete leaf for ``require_range``."""
    try:
        array = np.asarray(leaf)
    except (TypeError, ValueError) as err:
        raise TypeError(
            f"{name} must be a real number or an array of real numbers, "
            f"got {type(leaf).__name__}"
        ) from err
    if array.dtype.kind not in "biufc":
        raise TypeError(
            f"{name} must be a real number or an array of real numbers, "
            f"got {type(leaf).__name__}"
        )
    if np.iscomplexobj(array):
        inside = np.zeros(array.shape, dtype=bool)
    else:
        inside = np.isfinite(array) & (array > low if open_low else array >= low)
        inside &= array < high if open_high else array <= high
    if not bool(np.all(inside)):
        left = "(" if open_low or np.isinf(low) else "["
        right = ")" if open_high or np.isinf(high) else "]"
        raise ValueError(f"{name} must be finite and in {left}{low}, {high}{right}")


def require_increasing(name: str, value: Any) -> Any:
    """Refuse concrete values that are not finite, strictly increasing and 1D.

    A traced value is not checked, as by :func:`require_range`.

    Args:
        name: The parameter name used in the message.
        value: At least one number, such as times or the knots of a table.

    Returns:
        The values as a float64 NumPy array, or a traced value as it is.

    Raises:
        ValueError: If the values are empty, not 1D, not finite or do not increase.
    """
    if not is_concrete(value):
        return value
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 1 or not array.size:
        raise ValueError(f"{name} must be a nonempty 1D array, got shape {array.shape}")
    if not (np.all(np.isfinite(array)) and np.all(np.diff(array) > 0)):
        raise ValueError(f"{name} must be finite and strictly increasing")
    return array


def require_index(name: str, index: Any, count: int) -> None:
    """Refuse a concrete index that is no place on an axis.

    JAX does not: beyond the end it reads the last entry or NaN, and drops what is
    written there. A traced index is not checked, as by :func:`require_range`.

    Args:
        name: The parameter name used in the message.
        index: An integer or an array of them, from the end where negative.
        count: Length of the axis.

    Raises:
        IndexError: If an index is ``count`` or more, or below ``-count``.
    """
    if is_concrete(index):
        places = np.asarray(index)
        if np.any((places >= count) | (places < -count)):
            raise IndexError(f"{name} must be below {count}, got {index}")


def refuse_if(fault: Any, value: Any, why: str) -> Any:
    """Return a value, and refuse a fault: now if it is known, or when a program runs.

    Args:
        fault: Boolean, or an array of them of which none may be true.
        value: Array or pytree of arrays to return. Use the returned one: under a trace
            the check hangs on it.
        why: The message of the error.

    Returns:
        The value.

    Raises:
        ValueError: If the fault is concrete and true. A traced one raises an error when
            the compiled function runs.
    """
    if not is_concrete(fault):
        return eqx.error_if(value, fault, why)
    if np.any(np.asarray(fault)):
        raise ValueError(why)
    return value


class HostTable:
    """An immutable host array of any shape, hashed and compared by its digest.

    For host declarations that admission, digests, layout or plotting read but
    no traced computation does, such as a delivered table of wavelengths, a
    tolerance or a check image: store it on a ``static=True`` field. It is never
    a leaf, so no fit can free it, ``canonical`` leaves it alone, and a Module
    passed to ``eqx.filter_jit`` does not carry it as a traced input.

    The values are float64 by default; a float32 input keeps float32 (a
    delivered check image) unless ``dtype`` says otherwise. NaN and infinity
    are allowed. ``-0.0`` is stored as ``0.0`` and every NaN as the quiet NaN
    of the dtype, so equal values always have one digest. Equality tests
    identity first and then the full SHA-256 of the dtype, the shape and the
    bytes, never the array.

    Construct it on the host from any concrete real array-like; a tracer is
    refused. Indexing returns NumPy values. NumPy ufuncs read the values,
    except ``np.equal`` and ``np.not_equal``, which compare tables as
    ``==`` does, so an array or NumPy scalar on the left never compares
    element by element.
    """

    __slots__ = ("_sha", "_values")

    def __init__(self, values: Any, dtype: Any = None):
        """Copy concrete values into a read-only float32 or float64 array.

        Args:
            values: A concrete real array-like of any shape, 0-D included.
            dtype: Float32 or float64. When None, a float32 or float64 input
                keeps its dtype and anything else becomes float64.

        Raises:
            TypeError: If ``values`` is traced or complex, or ``dtype`` is
                not float32 or float64.
            ValueError: If the values do not suit the class, or a finite
                value overflows or a nonzero value underflows to zero in
                ``dtype``.
        """
        if isinstance(values, HostTable):
            source = values._values
        else:
            if holds_tracer(values):
                raise TypeError(
                    f"a {type(self).__name__} must be concrete; build it on the "
                    "host, outside any traced function"
                )
            source = np.asarray(values)
        if np.issubdtype(source.dtype, np.complexfloating):
            raise TypeError(f"a {type(self).__name__} holds real values")
        if dtype is None:
            target = (
                source.dtype
                if source.dtype in (np.float32, np.float64)
                else np.dtype(np.float64)
            )
        else:
            target = np.dtype(dtype)
            if target not in (np.float32, np.float64):
                raise TypeError(
                    f"a {type(self).__name__} is float32 or float64, not {target}"
                )
        if isinstance(values, HostTable) and source.dtype == target:
            array = source
        else:
            with np.errstate(over="ignore", under="ignore"):
                array = np.array(source, dtype=target)
            if source.dtype != target:
                _refuse_lossy_narrowing(source, array, target)
            array += target.type(0.0)
            array[np.isnan(array)] = np.nan
            array.setflags(write=False)
        self._validate(array)
        object.__setattr__(self, "_values", array)
        object.__setattr__(self, "_sha", self._hash(array))

    def _validate(self, array: np.ndarray) -> None:
        """Check the stored array; any shape and value is valid here."""

    @staticmethod
    def _hash(array: np.ndarray) -> bytes:
        """SHA-256 of the dtype, the shape and the bytes."""
        sha = hashlib.sha256()
        sha.update(array.dtype.str.encode())
        sha.update(repr(array.shape).encode())
        sha.update(np.ascontiguousarray(array))
        return sha.digest()

    def __setattr__(self, name, value) -> None:
        """Refuse assignment: the table is immutable.

        Args:
            name: Attribute name.
            value: Attribute value.

        Raises:
            AttributeError: Always.
        """
        raise AttributeError(f"{type(self).__name__} is immutable")

    def __delattr__(self, name) -> None:
        """Refuse deletion: the table is immutable.

        Args:
            name: Attribute name.

        Raises:
            AttributeError: Always.
        """
        raise AttributeError(f"{type(self).__name__} is immutable")

    def __reduce__(self):
        """Pickle by value, rebuilding through the constructor.

        Returns:
            The class and its constructor arguments.
        """
        return type(self), (self._values, self._values.dtype)

    @property
    def values(self) -> np.ndarray:
        """The read-only array."""
        return self._values

    @property
    def shape(self) -> tuple[int, ...]:
        """The shape of the array."""
        return self._values.shape

    @property
    def dtype(self) -> np.dtype:
        """The dtype of the array, float32 or float64."""
        return self._values.dtype

    @property
    def size(self) -> int:
        """The number of values."""
        return self._values.size

    @property
    def ndim(self) -> int:
        """The number of dimensions."""
        return self._values.ndim

    @property
    def digest(self) -> str:
        """The first 16 hex digits of the SHA-256."""
        return self._sha.hex()[:16]

    def tolist(self) -> Any:
        """Return the values as nested Python floats.

        Returns:
            ``values.tolist()``.
        """
        return self._values.tolist()

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        """Return the values for ``np.asarray``, read-only unless copied.

        Args:
            dtype: Requested dtype; the stored dtype when None.
            copy: NumPy's copy request: True always copies, False never does.

        Returns:
            The values as a NumPy array.

        Raises:
            ValueError: If ``copy`` is False and ``dtype`` needs a cast.
        """
        if dtype is None or np.dtype(dtype) == self._values.dtype:
            return self._values.copy() if copy else self._values
        if copy is False:
            raise ValueError(
                f"changing the dtype of a {type(self).__name__} needs a copy"
            )
        return self._values.astype(dtype)

    def __len__(self) -> int:
        """Return the length of the first axis.

        Returns:
            ``len(values)``.

        Raises:
            TypeError: For a 0-D table.
        """
        return len(self._values)

    def __getitem__(self, index) -> Any:
        """Index the values; the result is NumPy.

        Args:
            index: Any NumPy index.

        Returns:
            The indexed values, a NumPy array or scalar.
        """
        return self._values[index]

    def __float__(self) -> float:
        """Return the value of a 0-D table as a Python float.

        Returns:
            The value.

        Raises:
            TypeError: If the table is not 0-D.
        """
        if self._values.ndim:
            raise TypeError(
                f"only a 0-D {type(self).__name__} converts to float, "
                f"not shape {self._values.shape}"
            )
        return float(self._values)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs) -> Any:
        """Apply a NumPy ufunc to the values; compare tables only by digest.

        Args:
            ufunc: The ufunc NumPy dispatches.
            method: The ufunc method, such as ``"__call__"``.
            *inputs: The operands, this table among them.
            **kwargs: The ufunc keywords.

        Returns:
            For ``np.equal`` and ``np.not_equal`` of two operands, the bool
            ``==`` gives; otherwise the ufunc of the operands' values.
        """
        if (
            method == "__call__"
            and ufunc in (np.equal, np.not_equal)
            and len(inputs) == 2
            and not kwargs
        ):
            a, b = inputs
            same = a.__eq__(b) if isinstance(a, HostTable) else b.__eq__(a)
            return same if ufunc is np.equal else not same
        values = tuple(x._values if isinstance(x, HostTable) else x for x in inputs)
        return getattr(ufunc, method)(*values, **kwargs)

    def __eq__(self, other) -> bool:
        """Compare by identity, then by the full SHA-256; never by array.

        Args:
            other: The object compared.

        Returns:
            Whether both are tables of one class with equal digests; False
            for any other object, a scalar or an array included.
        """
        if self is other:
            return True
        if type(other) is not type(self):
            return False
        return self._sha == other._sha

    def __ne__(self, other) -> bool:
        """Negate ``__eq__``, so no comparison falls back to the values.

        Args:
            other: The object compared.

        Returns:
            Whether the two differ.
        """
        return not self == other

    def __hash__(self) -> int:
        """Hash the full SHA-256.

        Returns:
            The hash.
        """
        return hash(self._sha)

    def __repr__(self) -> str:
        """Show the shape, the dtype and the digest, not every value.

        Returns:
            The representation.
        """
        v = self._values
        return f"{type(self).__name__}(shape {v.shape}, {v.dtype.name}, {self.digest})"


class HostGrid(HostTable):
    """An immutable finite 1D float64 host array, hashed and compared by its digest.

    For data that a host-built operator or a static layout depends on, such as
    a native wavenumber grid: store it on a ``static=True`` field. It is never
    a leaf, so no fit can free it and no digest of it can go stale. Equality
    tests identity first and then the full SHA-256 of the float64 bytes, never
    the array, so ``eqx.filter_jit`` pays a constant cost per dispatch for it.
    ``-0.0`` is stored as ``0.0``.

    Construct it on the host from any concrete array-like; a tracer is
    refused. ``values`` is the read-only float64 array and ``digest`` the
    first 16 hex digits of its SHA-256.
    """

    __slots__ = ()

    def __init__(self, values: Any):
        """Copy concrete values into a read-only float64 array.

        Args:
            values: A concrete, finite 1D array-like.

        Raises:
            TypeError: If ``values`` is traced.
            ValueError: If ``values`` is not a finite 1D array.
        """
        super().__init__(values, dtype=np.float64)

    def _validate(self, array: np.ndarray) -> None:
        """Require a finite 1D array."""
        if array.ndim != 1 or not np.all(np.isfinite(array)):
            raise ValueError(f"a {type(self).__name__} must be a finite 1D array")

    @staticmethod
    def _hash(array: np.ndarray) -> bytes:
        """SHA-256 of the float64 bytes."""
        return hashlib.sha256(np.ascontiguousarray(array)).digest()

    def __reduce__(self):
        """Pickle by value, rebuilding through the constructor.

        Returns:
            The class and its constructor arguments.
        """
        return type(self), (self._values,)

    def array(self, dtype: Any = None) -> jax.Array:
        """Return the values as a JAX constant, by default in the active dtype.

        Not memoized, so a value made under a trace is never kept.

        Args:
            dtype: Dtype of the result; ``float_dtype()`` when None.

        Returns:
            The values as a ``jax.Array``.
        """
        return jnp.asarray(
            self._values, dtype=float_dtype() if dtype is None else dtype
        )

    def __len__(self) -> int:
        """Return the number of values.

        Returns:
            The size of the array.
        """
        return self._values.size

    def __repr__(self) -> str:
        """Show the size, the ends and the digest, not every value.

        Returns:
            The representation.
        """
        v = self._values
        span = f"{float(v[0])!r} to {float(v[-1])!r}" if v.size else "empty"
        return f"{type(self).__name__}({v.size} values, {span}, {self.digest})"


def optional(converter: Callable) -> Callable:
    """Adapt a field converter for optional optics and detector quantities.

    Args:
        converter: Single-value converter defining the units and dtype.

    Returns:
        A converter that leaves None unchanged and delegates every other value.
    """

    def convert(value):
        return None if value is None else converter(value)

    return convert
