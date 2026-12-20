"""Degree arithmetic for sky orientations and projected image axes."""

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from hwoutils.constants import deg2rad
from hwoutils.precision import promoted_dtype


def wrapped_difference_deg(a: ArrayLike, b: ArrayLike):
    """Take the signed roll difference used in image orientation checks.

    Args:
        a: First angle in degrees.
        b: Reference angle in degrees.

    Returns:
        The shortest a minus b in (-180, 180] degrees. Host comparisons use
        float64 so small differences survive even with device x64 disabled.
    """
    if isinstance(a, jax.Array) or isinstance(b, jax.Array):
        xp = jnp
        dtype = promoted_dtype(a, b)
    else:
        xp = np
        dtype = np.dtype(np.float64)
    # A signed remainder avoids rounding small negative offsets up to 360.
    delta = xp.fmod(xp.asarray(a, dtype) - xp.asarray(b, dtype), dtype.type(360))
    return xp.where(
        delta <= -180, delta + 360, xp.where(delta > 180, delta - 360, delta)
    )


def same_angle_deg(a: ArrayLike, b: ArrayLike, *, atol_deg: ArrayLike):
    """Compare image rolls modulo a turn for a caller's orientation rule.

    Args:
        a: First angle in degrees.
        b: Reference angle in degrees.
        atol_deg: Inclusive absolute tolerance in degrees. Use zero for identity.

    Returns:
        A Boolean per broadcast pair, a Python bool for host scalars.
    """
    match = abs(wrapped_difference_deg(a, b)) <= atol_deg
    return bool(match) if isinstance(match, np.bool_) else match


def position_angle_basis(position_angle_deg: ArrayLike) -> jax.Array:
    """Project east and north onto directed disk and profile axes.

    Args:
        position_angle_deg: Major-axis position angle east of north in degrees.

    Returns:
        Dimensionless matrices (..., 2, 2) with rows (sin PA, cos PA) and
        (-cos PA, sin PA). Detector parity belongs to the caller.
    """
    degrees = jnp.asarray(position_angle_deg)
    quadrant = jnp.rint(degrees / 90.0)
    angle = (degrees - 90.0 * quadrant) * deg2rad
    sine, cosine = jnp.sin(angle), jnp.cos(angle)
    quarter = (quadrant % 4).astype(jnp.int32)
    odd = quarter % 2 == 1
    east = jnp.where(odd, cosine, sine)
    north = jnp.where(odd, sine, cosine)
    east = jnp.where(quarter < 2, east, -east)
    north = jnp.where((quarter == 0) | (quarter == 3), north, -north)
    major = jnp.stack((east, north), axis=-1)
    minor = jnp.stack((-north, east), axis=-1)
    return jnp.stack((major, minor), axis=-2)
