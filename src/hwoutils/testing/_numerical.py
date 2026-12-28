"""Numerical assertions for tests of dtype-closed computations."""

from collections.abc import Callable, Iterator
from inspect import unwrap

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.extend.core import ClosedJaxpr, Jaxpr
from jax.extend.source_info_util import SourceInfo, summarize

from hwoutils.leaves import canonical, is_param, is_traced, require_range
from hwoutils.numerics import roundoff
from hwoutils.precision import float_dtype, require_float64

_WIDE_DTYPES = {np.dtype("float64"), np.dtype("complex128")}


def ulps(n: int, like: jax.typing.ArrayLike) -> jax.Array:
    """Allow n rounding operations at the magnitude and precision of a value.

    Args:
        n: Number of rounding operations to allow.
        like: Scalar or array setting the scale and dtype.

    Returns:
        Absolute roundoff bound of :func:`hwoutils.numerics.roundoff`. A known value is
        worked out in NumPy, so that a tolerance costs no compiled program.
    """
    if is_traced(like) or is_traced(n):
        return roundoff(jnp.abs(like), n_ops=n)
    size = np.abs(np.asarray(like))
    known = np.issubdtype(size.dtype, np.floating)
    dtype = jax.dtypes.canonicalize_dtype(size.dtype) if known else float_dtype()
    return np.asarray(n, dtype) * np.finfo(dtype).eps * size.astype(dtype)


def _subjaxprs(value) -> Iterator[Jaxpr]:
    if isinstance(value, ClosedJaxpr):
        yield value.jaxpr
    elif isinstance(value, Jaxpr):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from _subjaxprs(child)
    elif isinstance(value, tuple | list):
        for child in value:
            yield from _subjaxprs(child)


def _wide_dtype(variables) -> np.dtype | None:
    for var in variables:
        dtype = getattr(var.aval, "dtype", None)
        if dtype in _WIDE_DTYPES:
            return dtype
    return None


def _first_wide(jaxpr: Jaxpr) -> tuple[SourceInfo | None, np.dtype] | None:
    for eqn in jaxpr.eqns:
        for child in _subjaxprs(eqn.params):
            if hit := _first_wide(child):
                return hit[0] or eqn.source_info, hit[1]
        if dtype := _wide_dtype((*eqn.invars, *eqn.outvars)):
            return eqn.source_info, dtype
    # A returned literal or captured constant can bypass all equations.
    if dtype := _wide_dtype(jaxpr.outvars):
        return None, dtype
    return None


def assert_precision_closed(fn: Callable, *args) -> None:
    """Trace a function on float32 inputs and reject float64 or complex128 values.

    Args:
        fn: JAX-traceable computation with scalar, array, or pytree outputs.
        *args: Example inputs with inexact array leaves in float32 or complex64.
            Abstract arrays such as `jax.ShapeDtypeStruct` work as well.

    Raises:
        PrecisionError: If the process does not have x64 enabled.
        AssertionError: If a traced value or array output has wide precision.
    """
    require_float64("assert_precision_closed")
    trace, _, _ = eqx.filter_make_jaxpr(fn)(*args)
    code = getattr(unwrap(fn), "__code__", None)
    source = (
        f"{code.co_filename}:{code.co_firstlineno}" if code else type(fn).__qualname__
    )
    hit = _first_wide(trace.jaxpr)
    if hit is not None:
        source_info, dtype = hit
        location = summarize(source_info) if source_info is not None else ""
        raise AssertionError(f"{location or source}: precision widened to {dtype}")


def precision_pair(
    fn: Callable, args64: tuple, *, bound: float, scale: float | None = None
) -> None:
    """Compare the float64 reference with a float32 run, element by element.

    Integer and boolean results have to be equal.

    Args:
        fn: Computation returning a pytree of numeric results.
        args64: Positional arguments with float64 or complex128 array leaves.
        bound: Maximum error as a fraction of the larger of the reference
            element's magnitude and the comparison scale.
        scale: Nonnegative comparison scale in the units of the output.
            Defaults to the maximum reference magnitude within each leaf.

    Raises:
        PrecisionError: If the process does not have x64 enabled.
        ValueError: If the bound or scale is negative or nonfinite, or if no argument
            holds float64 or complex128, so that both runs are the same.
        AssertionError: If the shape, structure, finiteness, or bound check fails, or
            if the computation returns nothing.
    """
    require_float64("precision_pair")
    require_range("The relative error bound", bound, 0.0)
    if scale is not None:
        require_range("The comparison scale", scale, 0.0)

    def wide(x):
        return isinstance(x, float | complex) or (
            is_param(x) and x.dtype in _WIDE_DTYPES
        )

    if not any(map(wide, jax.tree.leaves(args64))):
        raise ValueError("precision_pair needs an argument in float64 or complex128")
    reference, structure = jax.tree.flatten_with_path(fn(*args64))
    args32 = canonical(args64, precision="float32")
    candidate, candidate_structure = jax.tree.flatten(fn(*args32))
    if structure != candidate_structure:
        raise AssertionError("The float32 and float64 outputs have different pytrees.")
    if not reference:
        raise AssertionError("The computation returns nothing to compare.")
    for (path, expected), actual in zip(reference, candidate, strict=True):
        label = jax.tree_util.keystr(path) or "<output>"
        expected, actual = np.asarray(expected), np.asarray(actual)
        if expected.shape != actual.shape:
            raise AssertionError(f"{label}: float32 and float64 output shapes differ.")
        if not (np.all(np.isfinite(expected)) and np.all(np.isfinite(actual))):
            raise AssertionError(f"{label}: relative error requires finite outputs.")
        if expected.dtype.kind in "biu" and actual.dtype.kind in "biu":
            message = f"{label}: whole numbers differ between float32 and float64"
            np.testing.assert_array_equal(actual, expected, err_msg=message)
            continue
        dtype = np.result_type(expected, actual, np.float64)
        expected = expected.astype(dtype)
        magnitude = np.abs(expected)
        leaf_scale = magnitude.max(initial=0) if scale is None else scale
        error = np.abs(actual.astype(dtype) - expected)
        np.testing.assert_array_equal(
            error <= bound * np.maximum(magnitude, leaf_scale),
            True,
            err_msg=f"{label}: float32 relative error against float64 exceeds {bound}",
        )
