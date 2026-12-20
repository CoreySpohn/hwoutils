"""Unit-area reconstruction kernels in sample spacings.

The default backend is JAX. Pass xp=numpy to build static host tables with
the same polynomials. Stencils leave edge handling to the caller.
"""

import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike
from scipy.interpolate import CubicSpline

from hwoutils.leaves import HostGrid


def hat(u: ArrayLike, *, xp=jnp):
    """Evaluate the centered linear basis used by lattice and grid readers.

    Args:
        u: Signed distance in sample spacings.
        xp: Array backend.

    Returns:
        Dimensionless tent weights with support [-1, 1].
    """
    return xp.maximum(1.0 - xp.abs(u), 0.0)


def hat_primitive(u: ArrayLike, *, xp=jnp):
    """Integrate the grid and lattice hat from negative infinity.

    Args:
        u: Upper limit in sample spacings.
        xp: Array backend.

    Returns:
        Cumulative mass, from zero to one.
    """
    t = xp.clip(u, -1, 1)
    return xp.where(t < 0, (1 + t) ** 2 / 2, 1 - (1 - t) ** 2 / 2)


def keys_cubic(u: ArrayLike, *, xp=jnp):
    """Evaluate the interpolating cubic used in prescription map reads.

    Args:
        u: Signed distance in sample spacings.
        xp: Array backend.

    Returns:
        Dimensionless Keys weights at tension -0.5, including negative lobes.
    """
    d = xp.minimum(xp.abs(u), 2.0)
    return xp.where(d < 1, 1 + d**2 * (1.5 * d - 2.5), (1 - d) * (2 - d) ** 2 / 2)


def keys_primitive(u: ArrayLike, *, xp=jnp):
    """Integrate the grid's Keys cubic at -0.5 from negative infinity.

    Args:
        u: Upper limit in sample spacings.
        xp: Array backend.

    Returns:
        Signed cumulative mass, with total area one.
    """
    t = xp.clip(u, -2, 2)
    d = xp.abs(t)
    inner = 0.5 + t * (1 + t**2 * (3 * d / 8 - 5 / 6))
    # Evaluate the small negative lobe from the support edge.
    edge = 2 - d
    tail = edge**3 * (edge / 8 - 1 / 6)
    return xp.where(d < 1, inner, xp.where(t < 0, tail, 1 - tail))


def cardinal_cubic(u: ArrayLike, *, xp=jnp):
    """Evaluate the cubic B-spline used for grid and mask coefficients.

    Args:
        u: Signed distance in knot spacings.
        xp: Array backend.

    Returns:
        Dimensionless unit-partition weights with peak 2/3. Multiply by
        3/2 per dimension for a unit-peak mask basis.
    """
    d = xp.minimum(xp.abs(u), 2.0)
    return xp.where(d < 1, 2 / 3 + d**2 * (d / 2 - 1), (2 - d) ** 3 / 6)


def cardinal_cubic_primitive(u: ArrayLike, *, xp=jnp):
    """Integrate the grid's cardinal B-spline from negative infinity.

    Args:
        u: Upper limit in knot spacings.
        xp: Array backend.

    Returns:
        Cumulative mass, from zero to one.
    """
    t = xp.clip(u, -2, 2)
    d = xp.abs(t)
    inner = 0.5 + t * (2 / 3 + t**2 * (d / 8 - 1 / 3))
    tail = (2 - d) ** 4 / 24
    return xp.where(d < 1, inner, xp.where(t < 0, tail, 1 - tail))


def hat_stencil(u: ArrayLike, *, xp=jnp):
    """Build the two-tap linear image sampling stencil.

    Args:
        u: Coordinate in sample spacings.
        xp: Array backend.

    Returns:
        Integer floor and unit-sum weights on offsets (0, 1), taps last.
    """
    base = xp.floor(u)
    t = u - base
    return base.astype(np.int32), xp.stack((1 - t, t), axis=-1)


def _keys_taps(t):
    """Keep the image sampler's evaluation order for fractional offsets."""
    t2 = t * t
    t3 = t2 * t
    return (
        -0.5 * t + t2 - 0.5 * t3,
        1.0 - 2.5 * t2 + 1.5 * t3,
        0.5 * t + 2.0 * t2 - 1.5 * t3,
        -0.5 * t2 + 0.5 * t3,
    )


def keys_stencil(u: ArrayLike, *, xp=jnp):
    """Build the four-tap Keys image sampling stencil at tension -0.5.

    Args:
        u: Coordinate in sample spacings.
        xp: Array backend.

    Returns:
        Integer floor and unit-sum weights on (-1, 0, 1, 2), taps last.
    """
    base = xp.floor(u)
    return base.astype(np.int32), xp.stack(_keys_taps(u - base), axis=-1)


def cardinal_cubic_stencil(u: ArrayLike, *, xp=jnp):
    """Build the four-tap coefficient stencil for disk and stop splines.

    Args:
        u: Coordinate in knot spacings.
        xp: Array backend.

    Returns:
        Integer floor and unit-sum weights on (-1, 0, 1, 2), taps last.
    """
    base = xp.floor(u)
    t = u - base
    taps = (
        (1 - t) ** 3,
        4 - 6 * t**2 + 3 * t**3,
        1 + 3 * t + 3 * t**2 - 3 * t**3,
        t**3,
    )
    return base.astype(np.int32), xp.stack(taps, axis=-1) / 6


def not_a_knot_operator(knots: ArrayLike | HostGrid) -> np.ndarray:
    """Build the host spline operator for diameter and spectral tables.

    Args:
        knots: K increasing, finite coordinates in one common unit, K >= 2.

    Returns:
        Float64 weights (interval, power, knot) for descending powers of
        displacement from the interval's left knot. Two knots give a line,
        three a parabola.
    """
    x = HostGrid(knots).values
    return np.ascontiguousarray(CubicSpline(x, np.eye(len(x))).c.transpose(1, 0, 2))
