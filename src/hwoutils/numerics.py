"""Floating-point error bounds and host comparisons for structural decisions."""

import math
from functools import partial
from typing import overload

import jax
import jax.numpy as jnp
import numpy as np

from hwoutils.precision import float_dtype, precision_of, require_float64

COARSEST = np.float32
"""Coarsest precision supported by structural comparisons."""


def _working_dtype(*values, dtype=None):
    """Choose the least precise floating operand, ignoring integer counts."""
    if dtype is not None:
        dtype = np.dtype(dtype)
        if dtype == np.float64:
            require_float64("An explicit float64 tolerance")
        return dtype
    dtypes = (jnp.asarray(x).dtype for x in values)
    real = (jnp.finfo(d).dtype for d in dtypes if jnp.issubdtype(d, jnp.inexact))
    return min(real, key=lambda d: d.itemsize, default=float_dtype())


def eps(x_or_dtype) -> float:
    """Return the relative spacing at one for a value or dtype.

    Args:
        x_or_dtype: A floating or complex value or dtype.

    Returns:
        Machine epsilon for the corresponding real dtype.
    """
    if isinstance(x_or_dtype, str | type | np.dtype):
        dtype = np.dtype(x_or_dtype)
    elif isinstance(x_or_dtype, np.ndarray | np.generic) and np.issubdtype(
        x_or_dtype.dtype, np.inexact
    ):
        dtype = x_or_dtype.dtype
    else:
        dtype = precision_of(x_or_dtype)
    return float(jnp.finfo(dtype).eps)


def ulp(x, dtype=None) -> jax.Array:
    """Return the spacing at the magnitude of each input.

    Args:
        x: Input value or array.
        dtype: Real precision in which to measure spacing. Defaults to that of x.

    Returns:
        Distance to the next larger representable magnitude.

    Raises:
        PrecisionError: If the requested precision is unavailable.
    """
    dtype = _working_dtype(x, dtype=dtype)
    value = jnp.asarray(x)
    if jnp.iscomplexobj(value):
        value = jnp.abs(value)
    magnitude = jnp.abs(value.astype(dtype))
    # XLA can flush the subtraction inside spacing() when the gap is subnormal.
    # In that range the gap is 2**(biased_exponent - 1) subnormal units,
    # with a minimum of one unit for zero and subnormal inputs.
    mantissa_bits = jnp.finfo(dtype).nmant
    unsigned = np.dtype(f"u{dtype.itemsize}")
    exponent = magnitude.view(unsigned) >> mantissa_bits
    gap_bits = jnp.left_shift(jnp.ones_like(exponent), jnp.maximum(exponent, 1) - 1)
    return jnp.where(
        exponent <= mantissa_bits, gap_bits.view(dtype), jnp.spacing(magnitude)
    )


def roundoff(scale, *, n_ops=1, dtype=None):
    """Bound the absolute roundoff at a given scale.

    Args:
        scale: Nonnegative magnitude in the units of the result.
        n_ops: Number of rounding operations along a computation path.
        dtype: Precision for the allowance. Defaults to the coarser input precision.

    Returns:
        The scale times machine epsilon times the operation count.

    Raises:
        PrecisionError: If the requested precision is unavailable.
    """
    dtype = _working_dtype(scale, n_ops, dtype=dtype)
    return (
        jnp.asarray(n_ops, dtype=dtype) * eps(dtype) * jnp.asarray(scale, dtype=dtype)
    )


def sum_roundoff(scale, n_terms, *, dtype=None):
    """Bound roundoff along the longest path of a balanced pairwise sum.

    Args:
        scale: Nonnegative magnitude in the units of the sum.
        n_terms: Integer number of terms.
        dtype: Precision for the allowance. Defaults to the precision of the scale.

    Returns:
        Roundoff for ceil(log2(n_terms)) additions, zero for zero or one term.

    Raises:
        PrecisionError: If the requested precision is unavailable.
    """
    count = jnp.asarray(n_terms)
    # The bit length of n - 1 is exact even just above a large power of two.
    bits = jnp.iinfo(count.dtype).bits
    depth = bits - jax.lax.clz(jnp.maximum(count, 1) - 1)
    return roundoff(scale, n_ops=depth, dtype=dtype)


def within(x, low, high, *, ulps=4):
    """Test inclusive bounds with roundoff slack at the interval's scale.

    Args:
        x: Value to test.
        low: Lower endpoint.
        high: Upper endpoint.
        ulps: Number of machine epsilons allowed at the comparison scale.

    Returns:
        Elementwise boolean JAX array, including both endpoints.
    """
    x, low, high = jnp.asarray(x), jnp.asarray(low), jnp.asarray(high)
    magnitude = jnp.maximum(
        jnp.abs(x),
        jnp.maximum(
            jnp.where(jnp.isfinite(low), jnp.abs(low), 0),
            jnp.where(jnp.isfinite(high), jnp.abs(high), 0),
        ),
    )
    slack = (
        ulps
        * eps(_working_dtype(x, low, high))
        * jnp.where(jnp.isfinite(x), magnitude, 0)
    )
    return (low <= high) & (low - slack <= x) & (x <= high + slack)


def same_tolerance(a, *, ulps=4, floor=0.0):
    """Return the host merge threshold at the magnitude of each value.

    Args:
        a: Real scalar or array.
        ulps: Number of spacings in the coarsest supported precision.
        floor: Minimum absolute threshold in the units of the input.

    Returns:
        Float64 tolerance with the shape of the input.
    """
    magnitude = np.abs(np.asarray(a, dtype=np.float64)).astype(COARSEST)
    spacing = np.spacing(magnitude).astype(np.float64)
    return np.maximum(ulps * spacing, floor)


@overload
def same(a: float, b: float, *, ulps=4, floor=0.0) -> bool: ...


@overload
def same(a: np.ndarray, b, *, ulps=4, floor=0.0) -> bool | np.ndarray: ...


@overload
def same(a, b: np.ndarray, *, ulps=4, floor=0.0) -> bool | np.ndarray: ...


def same(a, b, *, ulps=4, floor=0.0):
    """Compare host values at the resolution of the coarsest supported float.

    Args:
        a: First real value.
        b: Second real value.
        ulps: Spacings at the larger magnitude giving the strict merge threshold.
        floor: Minimum absolute merge threshold in the units of the operands.

    Returns:
        A bool for scalars, or a boolean array for broadcast operands.
    """
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    tolerance = same_tolerance(np.maximum(np.abs(a), np.abs(b)), ulps=ulps, floor=floor)
    result = (a == b) | (np.abs(a - b) < tolerance)
    return bool(result) if result.ndim == 0 else result


@partial(jax.jit, inline=jax.Inline.JAX_EARLY)
def safe_sqrt(x) -> jax.Array:
    """Return the square root, with a derivative of zero where the argument is zero.

    Args:
        x: Real values, zero or more.

    Returns:
        Square roots, NaN below zero, so that an impossible variance is seen. The
        derivative of ``jnp.sqrt`` is infinite at zero, and the product with a zero
        that comes before it is NaN.
    """
    zero = x == 0
    return jnp.where(zero, 0, jnp.sqrt(jnp.where(zero, 1, x)))


@partial(jax.jit, inline=jax.Inline.JAX_EARLY)
def safe_hypot(x, y) -> jax.Array:
    """Return ``hypot(x, y)``, with a derivative of zero where both are zero.

    Args:
        x: Real values.
        y: Real values in the same unit, broadcast against ``x``.

    Returns:
        Lengths of the vectors ``(x, y)``.
    """
    zero = (x == 0) & (y == 0)
    return jnp.where(zero, 0, jnp.hypot(jnp.where(zero, 1, x), y))


@partial(jax.jit, static_argnames="axis", inline=jax.Inline.JAX_EARLY)
def safe_norm(x, axis: int | tuple[int, ...] | None = -1) -> jax.Array:
    """Return the length of vectors, with a derivative of zero at the zero vector.

    Where a square would leave the range of the dtype, the entries are scaled by a power
    of two first, which is exact.

    Args:
        x: Floating or complex values.
        axis: The axes along which the entries of one vector lie, None for all.

    Returns:
        Real lengths, without these axes.
    """
    size = jnp.abs(x)
    peak = jnp.max(size, axis, keepdims=True, initial=0)
    limits = jnp.finfo(size.dtype)
    extreme = peak < math.sqrt(limits.tiny)
    extreme |= peak >= math.sqrt(float(limits.max) / max(size.size, 1))
    extreme &= (peak > 0) & jnp.isfinite(peak)
    # The reciprocal of a large peak is subnormal, and the CPU flushes it to zero.
    power = jnp.where(extreme, jnp.frexp(peak)[1], 0)
    # abs(z) has singular curvature at a dark sample even if the rest of
    # the field is bright. Square the scaled components separately.
    if jnp.iscomplexobj(x):
        square = jnp.ldexp(x.real, -power) ** 2 + jnp.ldexp(x.imag, -power) ** 2
    else:
        square = jnp.ldexp(size, -power) ** 2
    root = safe_sqrt(jnp.sum(square, axis))
    return jnp.ldexp(root, jnp.squeeze(power, axis))


def split_host(x, dtype=np.float32) -> tuple[np.ndarray, np.ndarray]:
    """Split host float64 values into the nearest narrower number and the rest.

    A date or a phase loses its last digits in float32. The two parts keep them, and
    code that subtracts the first part from a near value and then the rest is exact.

    Args:
        x: Concrete real values.
        dtype: Floating dtype of the first part.

    Returns:
        The values rounded to ``dtype``, and what is left, in float64. The rest is zero
        where a value is not finite. The sum is ``x``.
    """
    x = np.asarray(x, dtype=np.float64)
    high = x.astype(dtype)
    return high, np.subtract(x, high, where=np.isfinite(x), out=np.zeros_like(x))


def round_up(x, dtype=np.float32) -> np.ndarray:
    """Round host float64 values to the next number of a narrower dtype, not below.

    A bound that is rounded this way still holds. Round down with
    ``-round_up(-x, dtype)``.

    Args:
        x: Concrete real values.
        dtype: Floating dtype of the result.

    Returns:
        The smallest numbers of ``dtype`` at or above ``x``.
    """
    # A Python number would take the narrower dtype below, and equal its cast.
    x = np.asarray(x, dtype=np.float64)
    near = x.astype(dtype)
    return np.where(near < x, np.nextafter(near, near.dtype.type(np.inf)), near)


def is_uniform(axis, *, ulps=8) -> bool:
    """Test host axis increments at the roundoff scale of its coordinates.

    Args:
        axis: One-dimensional real coordinates.
        ulps: Machine epsilons of the coarsest precision at the largest coordinate.

    Returns:
        Whether the coordinates are finite and the steps agree within roundoff.

    Raises:
        ValueError: If the coordinates are not one-dimensional.
    """
    values = np.asarray(axis, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("axis must be one-dimensional")
    if not np.all(np.isfinite(values)):
        return False
    if values.size <= 2:
        return True
    steps = np.diff(values)
    tolerance = ulps * eps(COARSEST) * np.max(np.abs(values))
    return bool(np.all(np.abs(steps - steps[0]) <= tolerance))
