"""Signed orientation checks in degrees and east/north order."""

import jax
import numpy as np

from hwoutils.angles import same_angle_deg, wrapped_difference_deg


def test_wrapped_angle_predicates(precision):
    """Fails if the wrap reverses sign or a tolerance is silently imposed."""
    a = np.array([359, 1, 180, -180, 0, 720], dtype=precision)
    b = np.array([1, 359, 0, 0, 360, 0], dtype=precision)
    np.testing.assert_array_equal(
        jax.jit(wrapped_difference_deg)(a, b), [-2, 2, 180, 180, 0, 0]
    )
    # The redundant orientation check uses one float32 spacing at the larger angle.
    spacing = np.spacing(np.float32(360)).item()
    for delta in (0, spacing, -spacing, 2 * spacing):
        source = abs((360 + delta + 180) % 360 - 180) <= spacing
        assert same_angle_deg(360 + delta, 0, atol_deg=spacing) == source
        assert same_angle_deg(360 + delta, 0, atol_deg=0) == (delta == 0)
    assert not same_angle_deg(-1e-6, 0, atol_deg=0)
    assert same_angle_deg(-1e-6, 0, atol_deg=1e-6)
