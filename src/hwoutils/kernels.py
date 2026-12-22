"""Unit-area reconstruction kernels in sample spacings.

The default backend is JAX. Pass xp=numpy to build static host tables with
the same formulas. Stencils leave edge handling to the caller.
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike
from scipy.interpolate import CubicSpline

from hwoutils.leaves import HostGrid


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


def kaiser_sinc(u: ArrayLike, half: int, beta: ArrayLike, *, xp=jnp):
    """Evaluate a sinc under a Kaiser window, to read band-limited samples.

    A read at ``t`` is the sum of ``kaiser_sinc(t - n) * sample[n]`` over the
    ``2 * half`` samples nearest to ``t``. For samples of waves of up to ``c`` cycles
    per sample, ``c < 0.5``, a good shape is ``beta = pi * half * (1 - 2 * c)``. The
    largest error over all these waves is then 0.4 to 1.2 times ``exp(-beta)``, as a
    share of a wave's amplitude.

    The weights of one read add to 1 only to that accuracy. Divide them by their sum
    where an even value has to come out as itself.

    Args:
        u: Distance from the read to each sample, in sample spacings.
        half: Samples on each side, a whole number: the sinc is then zero where the
            window ends. The weight is zero at this distance and beyond.
        beta: Shape of the window. A larger one has a deeper stopband and needs more
            samples per wave.
        xp: Array backend.

    Returns:
        Dimensionless weights with peak 1, shaped like ``u``.
    """
    active = xp.abs(u) < half
    # A distance outside the window must not reach the root, or its slope is NaN.
    inside = xp.where(active, 1.0 - (u / half) ** 2, 1.0)
    beta = xp.asarray(beta, inside.dtype)
    window = xp.i0(beta * xp.sqrt(inside)) / xp.i0(beta)
    return xp.where(active, xp.sinc(u) * window, 0.0)


@jax.custom_jvp
def i0_sqrt(inside: ArrayLike, beta: ArrayLike):
    """Evaluate ``I0(beta * sqrt(inside))``, smooth down to ``inside = 0``.

    It is the numerator of a Kaiser window for ``inside = 1 - (u / half)**2``. The
    function is a power series in ``inside``, but its derivatives through the root
    cancel near zero. A kernel that is this window alone, without a sinc that vanishes
    at its edge, needs them.

    Args:
        inside: Values of zero or more, of a floating dtype.
        beta: Shape of the window, of a floating dtype.

    Returns:
        Values of 1 or more, in the broadcast shape of the arguments.
    """
    return jnp.i0(beta * jnp.sqrt(inside))


@i0_sqrt.defjvp
def _i0_sqrt_jvp(primals, tangents):
    """Differentiate in s = beta**2 * inside / 4 to avoid edge cancellation."""
    inside, beta = primals
    d_inside, d_beta = tangents
    factor = (0.5 * beta) ** 2
    s = factor * inside
    # d I0(2 sqrt(s)) / ds = I1(2 sqrt(s)) / sqrt(s). Near zero use
    # sum s**k / (k! (k+1)!) so the next derivative stays well conditioned.
    small = s < 0.25
    x = jnp.where(small, s, 0.0)
    series = 1.0
    for k in range(10, 0, -1):
        series = 1.0 + x * series / (k * (k + 1))
    root = jnp.sqrt(jnp.where(small, 1.0, s))
    slope = jnp.where(small, series, jax.scipy.special.i1(2.0 * root) / root)
    ds = factor * d_inside + 0.5 * beta * inside * d_beta
    return i0_sqrt(inside, beta), slope * ds
