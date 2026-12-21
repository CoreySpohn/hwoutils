"""Stationary exponential kernel integrals in any consistent time unit."""

from math import factorial

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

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


def exponential_window_integral(
    duration: ArrayLike, tau: ArrayLike, rate: ArrayLike = 1.0
) -> jax.Array:
    """Integrate exp(-rate |t-s| / tau) over one square window.

    Args:
        duration: Nonnegative window length.
        tau: Positive decay time in the same units.
        rate: Nonnegative dimensionless rate multiplier.

    Returns:
        Double integral, tending to duration squared at zero rate.
    """
    dtype = promoted_dtype(duration, rate, tau)
    duration = jnp.asarray(duration, dtype=dtype)
    return 2 * duration**2 * _moment(duration * rate / tau, 2)


def exponential_window_pair(
    first: tuple[ArrayLike, ArrayLike],
    second: tuple[ArrayLike, ArrayLike],
    tau: ArrayLike,
    rate: ArrayLike = 1.0,
) -> jax.Array:
    """Integrate exp(-rate |t-s| / tau) over two possibly overlapping windows.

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
    # Split into a common square and disjoint rectangles. Exponential
    # separation factors each rectangle, even when its gap is very large.
    start = jnp.maximum(a, c)
    end = jnp.minimum(b, d)
    overlap = jnp.maximum(end - start, 0)
    left = jnp.minimum(start, end) - jnp.minimum(a, c)
    right = jnp.maximum(b, d) - jnp.maximum(start, end)
    decay = rate / jnp.asarray(tau, dtype=dtype)
    l_mass = left * _moment(left * decay, 1)
    r_mass = right * _moment(right * decay, 1)
    common = overlap * _moment(overlap * decay, 1)
    # In nested windows both end pieces belong to the same interval.
    opposite = ((a <= c) & (b <= d)) | ((c <= a) & (d <= b))
    cross = l_mass * r_mass * jnp.exp(-jnp.abs(start - end) * decay)
    return (
        exponential_window_integral(overlap, tau, rate)
        + common * (l_mass + r_mass)
        + jnp.where(opposite, cross, 0)
    )
