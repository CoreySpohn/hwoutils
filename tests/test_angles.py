"""Signed orientation checks in degrees and east/north order."""

import jax
import numpy as np

from hwoutils.angles import position_angle_basis, same_angle_deg, wrapped_difference_deg
from hwoutils.constants import deg2rad
from hwoutils.testing import assert_precision_closed, ulps


def test_wrapped_angle_predicates(precision):
    """Fails if the wrap reverses sign or a tolerance is silently imposed."""
    a = np.array([359, 1, 180, -180, 0, 720], dtype=precision)
    b = np.array([1, 359, 0, 0, 360, 0], dtype=precision)
    np.testing.assert_array_equal(
        jax.jit(wrapped_difference_deg)(a, b), [-2, 2, 180, 180, 0, 0]
    )
    if precision == np.float64:
        assert_precision_closed(
            wrapped_difference_deg, a.astype(np.float32), b.astype(np.float32)
        )
    # The redundant orientation check uses one float32 spacing at the larger angle.
    spacing = np.spacing(np.float32(360)).item()
    for delta in (0, spacing, -spacing, 2 * spacing):
        source = abs((360 + delta + 180) % 360 - 180) <= spacing
        assert same_angle_deg(360 + delta, 0, atol_deg=spacing) == source
        assert same_angle_deg(360 + delta, 0, atol_deg=0) == (delta == 0)
    assert not same_angle_deg(-1e-6, 0, atol_deg=0)
    assert same_angle_deg(-1e-6, 0, atol_deg=1e-6)


def test_directed_major_axis(precision):
    """Fails if a basis axis is flipped or east and north are exchanged."""
    pa = np.array([0, 90, 180, 270], dtype=precision)
    if precision == np.float64:
        assert_precision_closed(position_angle_basis, pa.astype(np.float32))
    axes = np.asarray(jax.jit(position_angle_basis)(pa))
    # An asymmetric east,north point fixes both signs independently.
    np.testing.assert_array_equal(axes @ [2, 3], [[3, -2], [2, 3], [-3, 2], [-2, -3]])


def test_quadrant_slope(precision):
    """Fails if exact quadrants freeze the PA derivative.

    Four roundings cover degree scaling and the sine/cosine products.
    """
    x = precision.type(90)
    derivative = jax.jit(jax.jacfwd(position_angle_basis))(x)
    np.testing.assert_allclose(
        derivative,
        [[0, -deg2rad], [deg2rad, 0]],
        atol=float(ulps(4, precision.type(deg2rad))),
        rtol=0,
    )
