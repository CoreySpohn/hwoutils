"""Absolute truncation bounds for Gaussian quadrature on finite intervals."""

from math import lgamma, log

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from hwoutils.precision import promoted_dtype


def gauss_legendre_bound(
    order: int, rho: float, maximum: ArrayLike, *, width: ArrayLike = 2.0
) -> jax.Array:
    """Bound an order-n Gauss-Legendre error using a Bernstein ellipse.

    On [-1, 1], Chebyshev coefficient k is bounded by 2 M rho**(-k).
    The rule integrates through degree 2n-1 and all odd terms exactly.
    Both positive measures have mass width, so the remaining even tail
    costs at most 4 width M rho**(-2n) / (1 - rho**(-2)).

    Args:
        order: Positive number of nodes.
        rho: Static ellipse parameter greater than one, with foci at +/-1.
        maximum: Bound on the analytic continuation after mapping the
            interval to [-1, 1].
        width: Nonnegative length of the original interval.

    Returns:
        Absolute error bound excluding floating-point roundoff.
    """
    if order < 1 or not rho > 1:
        raise ValueError("Expected a positive order and rho > 1")
    width = jnp.asarray(width, dtype=promoted_dtype(width, maximum))
    return 4 * width * maximum * rho ** (-2 * order) / (1 - rho**-2)


def gauss_legendre_cauchy_bound(
    order: int, radius: float, log_maximum: ArrayLike, *, width: ArrayLike
) -> jax.Array:
    """Bound one panel using disks around all real abscissas.

    Cauchy's estimate bounds the derivative of order 2n divided by
    (2n)! by M / radius**(2n). The remaining integral of the squared
    monic Legendre polynomial is width**(2n+1) / ((2n+1) binom(2n,n)**2).
    Sum the bounds of individual panels for a composite rule.

    Args:
        order: Positive number of nodes per panel.
        radius: Positive static disk radius in the original coordinates.
        log_maximum: Upper bound on log absolute value on every disk.
        width: Nonnegative panel length in the original coordinates.

    Returns:
        Absolute error bound excluding floating-point roundoff.
    """
    if order < 1 or not radius > 0:
        raise ValueError("Expected a positive order and radius")
    coefficient = 4 * lgamma(order + 1) - 2 * lgamma(2 * order + 1) - log(2 * order + 1)
    dtype = promoted_dtype(width, log_maximum)
    width = jnp.asarray(width, dtype=dtype)
    log_maximum = jnp.asarray(log_maximum, dtype=dtype)
    ratio = jnp.where(width == 0, 1, width) / radius
    return width * jnp.exp(coefficient + log_maximum + 2 * order * jnp.log(ratio))
