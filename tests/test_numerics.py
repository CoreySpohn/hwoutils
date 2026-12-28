"""Roundoff bounds and precision-independent layout decisions."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hwoutils import numerics


def test_roundoff_depth_and_spacing(precision):
    """Fails if epsilon replaces spacing or a pairwise sum uses a linear bound."""
    dtype = precision.type
    scale = dtype(8)
    unit = np.spacing(scale)
    assert numerics.eps(dtype) == np.finfo(dtype).eps
    assert numerics.eps(jnp.asarray(scale) * 1j) == np.finfo(dtype).eps
    for host in (np.float32, np.float64):  # a NumPy value has a width of its own
        assert numerics.eps(host(1)) == numerics.eps(np.ones(2, host) * 1j)
        assert numerics.eps(host(1)) == np.finfo(host).eps
    tiny = dtype(8) * np.finfo(dtype).tiny
    np.testing.assert_array_equal(jax.jit(numerics.ulp)(tiny), np.spacing(tiny))
    assert numerics.ulp(-scale) == unit
    assert numerics.ulp(-scale, np.float32) == np.spacing(np.float32(8))
    assert numerics.ulp(jnp.asarray(scale) * 1j) == unit
    assert numerics.roundoff(scale, n_ops=3) == 3 * unit
    assert numerics.sum_roundoff(scale, 5) == 3 * unit
    assert numerics.sum_roundoff(scale, 8) == 3 * unit
    assert numerics.sum_roundoff(scale, 1) == 0
    assert numerics.roundoff(scale, dtype=np.float32) == np.spacing(np.float32(8))


def test_comparison_slack():
    """Fails if inclusive endpoints or their roundoff slack are lost."""
    ref = jnp.asarray(1.0)
    unit = np.finfo(ref.dtype).eps
    offsets = jnp.asarray([0, 4, 8]) * unit
    bounded = jax.jit(numerics.within)
    for sign in (-1, 1):
        np.testing.assert_array_equal(
            bounded(sign * (1 + offsets), -ref, ref), [1, 1, 0]
        )
    wide = np.float64(1 + 3 * np.finfo(np.float32).eps)
    assert numerics.within(wide, np.float32(0), np.float64(1))


def test_host_structure():
    """Fails if host layout changes with the flag or resolves subthreshold steps."""
    assert numerics.COARSEST is np.float32
    wave = 600.0
    step = float(np.spacing(np.float32(wave)))
    assert numerics.same(wave, wave + 2 * step) is True
    assert numerics.same(wave, wave + 1e-3) is False
    assert not numerics.same(wave, wave + 4 * step)
    assert numerics.same(0.0, 0.5e-9, floor=1e-9)
    axis = np.linspace(600, 601, 21, dtype=np.float32)
    assert numerics.is_uniform(axis) is True
    axis[10] += 32 * step
    assert numerics.is_uniform(axis) is False


def test_within_unbounded_and_inverted_intervals():
    """An infinite endpoint leaves the opposite endpoint effective."""
    x = [-2.0, 0.0, 2.0]
    np.testing.assert_array_equal(numerics.within(x, -np.inf, 1), [True, True, False])
    np.testing.assert_array_equal(numerics.within(x, -1, np.inf), [False, True, True])
    assert not numerics.within(1.0, 1.0 + np.finfo(np.float32).eps, 1.0)


def test_same_broadcasts_at_the_larger_magnitude():
    """Each pair uses float32 spacing at its larger absolute operand."""
    unit = float(np.spacing(np.float32(1.0)))
    a = np.array([[1.0], [-1.0]])
    b = np.array([1 - 3 * unit, 1 + 4 * unit, -1 + 3 * unit])
    np.testing.assert_array_equal(
        numerics.same(a, b), [[True, False, False], [False, False, True]]
    )
    threshold = numerics.same_tolerance([-1.0, 0.0], ulps=3, floor=1e-9)
    assert threshold.dtype == np.float64
    np.testing.assert_array_equal(threshold, [3 * unit, 1e-9])


def test_uniform_axis_degenerate_and_invalid_inputs():
    """Short finite axes are uniform and non-finite coordinates are refused."""
    for axis in ([], [1], [3, 1]):
        assert numerics.is_uniform(axis)
    for value in (np.nan, np.inf, -np.inf):
        assert not numerics.is_uniform([value])
    with pytest.raises(ValueError, match="one-dimensional"):
        numerics.is_uniform([[1, 2]])


def test_safe_roots_have_values_and_slopes_everywhere(precision):
    """Fails if a slope at zero is not zero, or a square leaves the range of the dtype.

    Also if a leg of zero takes the other one with it, or if the root of a negative
    number is a number.

    Truth: a 3, 4, 5 triangle at lengths whose squares are too small and too large for
    the dtype, and the unit vector as its slope. The zero vector stands in the same
    batch.
    """
    info = np.finfo(precision)
    sizes = np.array([1, info.tiny, info.max / 8], dtype=precision)
    x = np.zeros((4, 2), dtype=precision)
    x[:3] = sizes[:, None] * np.array([3, 4], dtype=precision)
    length, slope = jax.vmap(jax.value_and_grad(numerics.safe_norm))(jnp.asarray(x))
    assert length.dtype == precision
    np.testing.assert_allclose(length[:3] / sizes, 5, rtol=4 * info.eps)
    np.testing.assert_allclose(slope[:3], [[0.6, 0.8]] * 3, rtol=4 * info.eps)
    assert length[3] == 0 and not slope[3].any()
    np.testing.assert_array_equal(numerics.safe_norm(x.T, axis=0), length)
    assert numerics.safe_norm(jnp.array([jnp.inf, 1.0])) == jnp.inf
    # Four squares that the dtype holds one by one, and not their sum.
    edge = jnp.full(4, 0.9 * np.sqrt(info.max), dtype=precision)
    np.testing.assert_allclose(numerics.safe_norm(edge), 2 * edge[0], rtol=info.eps)
    # Every axis at once, with complex entries of squared size 2, 4, 4 and 10.
    z = jnp.array([[1 + 1j, 2], [2j, 3 - 1j]])
    np.testing.assert_allclose(numerics.safe_norm(z, axis=None) ** 2, 20, rtol=1e-6)
    np.testing.assert_allclose(numerics.safe_norm(z, axis=(0, 1)) ** 2, 20, rtol=1e-6)

    # sqrt(1 + x**2) has unit curvature even at a dark complex sample.
    def amplitude(x):
        return numerics.safe_norm(jnp.array([1j, x]))

    assert jax.hessian(amplitude)(0.0) == 1

    leg, other = jnp.asarray(x).T
    pair = jax.vmap(jax.value_and_grad(numerics.safe_hypot, argnums=(0, 1)))
    length, slope = pair(leg, other)
    np.testing.assert_allclose(length[:3] / sizes, 5, rtol=4 * info.eps)
    np.testing.assert_allclose(slope[0][:3], 0.6, rtol=4 * info.eps)
    assert length[3] == slope[0][3] == slope[1][3] == 0
    assert jax.grad(numerics.safe_hypot)(0.0, 0.0) == 0
    assert numerics.safe_hypot(0.0, -3.0) == numerics.safe_hypot(3.0, 0.0) == 3

    root = jax.vmap(jax.value_and_grad(numerics.safe_sqrt))
    value, slope = root(jnp.array([0, 4], dtype=precision))
    assert value.tolist() == [0, 2] and slope.tolist() == [0, 0.25]
    assert jnp.isnan(numerics.safe_sqrt(-0.01))


def test_host_values_in_two_parts_and_rounded_up():
    """Fails if a digit of a date is lost, or a bound is rounded below its value.

    Truth: the exact sum of the parts in float64, and the spacing of float32 numbers.
    """
    dates = np.array([2461000.123456789, -0.1, 16777217.0, 0.5, np.inf, np.nan])
    high, rest = numerics.split_host(dates)
    assert high.dtype == np.float32 and rest.dtype == np.float64
    np.testing.assert_array_equal(high + rest, dates)
    assert rest[2] == 1 and rest[3:].tolist() == [0, 0, 0]
    assert numerics.split_host(0.1, np.float64)[1] == 0

    up = numerics.round_up(dates)
    assert up.dtype == np.float32
    np.testing.assert_array_equal(up[2:], [16777218, 0.5, np.inf, np.nan])
    down = -numerics.round_up(-dates)
    np.testing.assert_array_equal(up[:3] - down[:3], np.spacing(np.abs(down[:3])))
    assert np.all((down[:3] < dates[:3]) & (dates[:3] < up[:3]))
    # A Python number has no dtype of its own, and is rounded as an array is.
    assert float(numerics.round_up(0.7)) > 0.7
    assert -float(numerics.round_up(-0.1)) < 0.1
