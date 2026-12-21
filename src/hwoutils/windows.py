"""Stationary exponential kernel integrals in any consistent time unit."""

from math import factorial

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from hwoutils.numerics import _checked
from hwoutils.precision import promoted_dtype


def _moment(x, order):
    """First or second integral of exp(-x), divided by x**order."""
    # After removing the zero at the origin the Taylor coefficients are
    # 1/(k+order)!. At |x| <= 1/8 the omitted term is below 3e-18.
    small = jnp.abs(x) <= 0.125
    z = jnp.where(small, 1, x)
    value = -jnp.expm1(-z) / z
    if order == 2:
        value = (1 - value) / z
    polynomial = 0.0
    argument = jnp.where(small, -x, 0)
    for k in range(11, -1, -1):
        polynomial = polynomial * argument + 1 / factorial(k + order)
    return jnp.where(small, polynomial, value)


def _decay(tau, rate, dtype):
    """Check the common kernel domain before evaluating either window."""
    tau = jnp.asarray(tau, dtype=dtype)
    rate = jnp.asarray(rate, dtype=dtype)
    valid = jnp.isfinite(tau) & (tau > 0) & jnp.isfinite(rate) & (rate >= 0)
    tau = _checked(
        tau, jnp.all(valid), "Expected positive window tau and nonnegative rate"
    )
    return rate / tau


def exponential_window_integral(
    duration: ArrayLike, tau: ArrayLike, rate: ArrayLike = 1.0
) -> jax.Array:
    """Integrate ``exp(-rate * abs(t - s) / tau)`` over one square window.

    Args:
        duration: Nonnegative window length.
        tau: Positive decay time in the same units.
        rate: Nonnegative dimensionless rate multiplier.

    Returns:
        Double integral, tending to duration squared at zero rate.
    """
    dtype = promoted_dtype(duration, rate, tau)
    duration = jnp.asarray(duration, dtype=dtype)
    duration = _checked(
        duration,
        jnp.all(jnp.isfinite(duration) & (duration >= 0)),
        "Expected a finite nonnegative window duration",
    )
    return 2 * duration**2 * _moment(duration * _decay(tau, rate, dtype), 2)


def exponential_window_pair(
    first: tuple[ArrayLike, ArrayLike],
    second: tuple[ArrayLike, ArrayLike],
    tau: ArrayLike,
    rate: ArrayLike = 1.0,
) -> jax.Array:
    """Integrate ``exp(-rate * abs(t - s) / tau)`` over two windows that may overlap.

    Args:
        first: Ordered start and end coordinates of the first window.
        second: Ordered start and end coordinates of the second window.
        tau: Positive decay time in the same units as both windows.
        rate: Nonnegative dimensionless rate multiplier.

    Returns:
        Double integral in squared time units.
    """
    dtype = promoted_dtype(first, second, tau, rate)
    a, b = (jnp.asarray(t, dtype=dtype) for t in first)
    c, d = (jnp.asarray(t, dtype=dtype) for t in second)
    valid = (
        jnp.isfinite(a)
        & jnp.isfinite(b)
        & (a <= b)
        & jnp.isfinite(c)
        & jnp.isfinite(d)
        & (c <= d)
    )
    a = _checked(a, jnp.all(valid), "Expected finite ordered window endpoints")
    decay = _decay(tau, rate, dtype)

    # Break ties consistently across all rectangles, including the gap.
    # Averaging derivatives of min and max mixes two different partitions.
    first_starts = a <= c
    first_ends = b <= d
    start = jnp.where(first_starts, c, a)
    end = jnp.where(first_ends, b, d)
    intersects = start <= end
    overlap = jnp.where(intersects, end - start, 0)
    left = jnp.where(intersects, start, end) - jnp.where(first_starts, a, c)
    right = jnp.where(first_ends, d, b) - jnp.where(intersects, end, start)
    gap = jnp.where(intersects, end - start, start - end)
    l_mass = left * _moment(left * decay, 1)
    r_mass = right * _moment(right * decay, 1)
    common = overlap * _moment(overlap * decay, 1)
    # In nested windows both end pieces belong to the same interval.
    cross = l_mass * r_mass * jnp.exp(-gap * decay)
    return (
        2 * overlap**2 * _moment(overlap * decay, 2)
        + common * (l_mass + r_mass)
        + jnp.where(first_starts == first_ends, cross, 0)
    )
