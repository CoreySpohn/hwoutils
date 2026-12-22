"""Parity of reconstruction weights and integrated footprints."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.interpolate import CubicSpline
from scipy.special import i1

from hwoutils import kernels as k
from hwoutils.testing import ulps


def _grid_reference(t):
    """Source expressions transcribed once from the grid footprint integrals."""
    t2 = t * t
    t3 = t2 * t
    t4 = t2 * t2
    hat = np.select(
        [t < -1, t < 0, t < 1],
        [0, 0.5 * (t + 1) ** 2, 1 - 0.5 * (1 - t) ** 2],
        default=1,
    )
    pieces = [t < -2, t < -1, t < 0, t < 1, t < 2]
    keys = np.select(
        pieces,
        [
            0,
            t4 / 8 + 5 * t3 / 6 + 2 * t2 + 2 * t + 2 / 3,
            0.5 + t - 5 * t3 / 6 - 3 * t4 / 8,
            0.5 + t - 5 * t3 / 6 + 3 * t4 / 8,
            1 / 3 + 2 * t - 2 * t2 + 5 * t3 / 6 - t4 / 8,
        ],
        default=1,
    )
    spline = np.select(
        pieces,
        [
            0,
            (2 + t) ** 3 / 6,
            2 / 3 - t2 - t3 / 2,
            2 / 3 - t2 + t3 / 2,
            (2 - t) ** 3 / 6,
        ],
    )
    integral = np.select(
        pieces,
        [
            0,
            (2 + t) ** 4 / 24,
            0.5 + 2 * t / 3 - t3 / 3 - t4 / 8,
            0.5 + 2 * t / 3 - t3 / 3 + t4 / 8,
            1 - (2 - t) ** 4 / 24,
        ],
        default=1,
    )
    return hat, keys, spline, integral


def _evaluate(x):
    integrals = (k.hat_primitive, k.keys_primitive, k.cardinal_cubic_primitive)
    mass, density = jax.jvp(
        lambda t: tuple(f(t) for f in integrals), (x,), (jnp.ones_like(x),)
    )
    return mass, density, k.cardinal_cubic(x), k.cardinal_cubic_stencil(x)


def test_kernel_identities(precision):
    """Fails for a swapped tap, peak normalization, lost lobe or wrong primitive.

    Allow 12 operations at unit weight for cubics and derivatives, and 24 for
    quartic source sums with cancellation. References use host double arithmetic.
    """
    x = np.array(
        [-3, -2, -1.7, -1, -0.63, -0.5, 0, 0.3, 0.5, 1, 1.25, 2, 3], dtype=precision
    )
    mass, density, weights, (base, taps) = jax.jit(_evaluate)(x)
    tol = float(ulps(12, precision.type(1)))
    u = x.astype(np.float64)
    hat, keys, spline, integral = _grid_reference(u)
    np.testing.assert_allclose(mass, (hat, keys, integral), rtol=0, atol=2 * tol)
    np.testing.assert_array_equal(np.asarray(mass)[:, [0, 6, -1]], [[0, 0.5, 1]] * 3)
    assert mass[1][2] < 0
    # Transcribed from the prescription convolution and unit-peak mask.
    d = np.abs(u)
    k0 = np.where(d <= 1, d * d * (2 * d - 3) + 1, 0)
    k1 = np.where(
        d <= 1, d * d * (d - 1), np.where(d <= 2, d * (d * d - 5 * d + 8) - 4, 0)
    )
    d = np.minimum(d, 2)
    peak = np.where(d <= 1, 1 + 0.75 * d**2 * (d - 2), 0.25 * (2 - d) ** 3)
    expected = (np.maximum(1 - d, 0), k0 - 0.5 * k1, spline)
    np.testing.assert_allclose(density, expected, rtol=0, atol=tol)
    np.testing.assert_allclose(weights, spline, rtol=0, atol=tol)
    np.testing.assert_allclose(1.5 * np.asarray(weights), peak, rtol=0, atol=tol)
    # Fractional taps copied from the disk/stop basis.
    t = u - np.floor(u)
    reference = (
        (1 - t) ** 3 / 6,
        (3 * t**3 - 6 * t**2 + 4) / 6,
        (-3 * t**3 + 3 * t**2 + 3 * t + 1) / 6,
        t**3 / 6,
    )
    np.testing.assert_array_equal(base, np.floor(u))
    np.testing.assert_allclose(taps, np.stack(reference, axis=-1), rtol=0, atol=tol)
    np.testing.assert_allclose(np.asarray(taps).sum(-1), 1, rtol=0, atol=tol)
    # The drawing reader uses a clipped form on the host.
    s = np.clip(u, -1, 1)
    drawing = np.where(s < 0, (s + 1) ** 2 / 2, 0.5 + s - s**2 / 2)
    np.testing.assert_allclose(k.hat_primitive(u, xp=np), drawing, atol=tol, rtol=0)


def test_not_a_knot(precision):
    """Fails for power-first storage or a different spline boundary condition.

    Compare the source unit basis and line, quadratic and cubic reproduction.
    Allow 64 operations at the data peak for the solve, contraction and Horner.
    """
    for n in (2, 3, 5):
        x = np.array([0, 0.5, 1.5, 2, 4], dtype=precision)[:n]
        operator = k.not_a_knot_operator(x)
        assert operator.dtype == np.float64
        ref = CubicSpline(x, np.eye(n)).c.transpose(1, 0, 2)
        np.testing.assert_array_equal(operator, ref)
        power = min(n - 1, 3)
        samples = x**power
        coeff = operator @ samples
        delta = np.diff(x) / 2
        y = np.polyval(coeff.T, delta)
        np.testing.assert_allclose(
            y, (x[:-1] + delta) ** power, rtol=0, atol=float(ulps(64, samples.max()))
        )


@pytest.mark.parametrize(
    ("half", "cycles"), [(16, 0.375), (8, 0.225), (6, 0.225), (3, 0.3)]
)
def test_a_windowed_sinc_reads_waves_to_its_promise(half, cycles):
    """The worst wave up to ``cycles`` per sample misses 0.4 to 1.2 times exp(-beta).

    Fails for a window of another width or shape, or a sinc of another period. The
    waves are the truth. Both backends give the weights to rounding.
    """
    beta = np.pi * half * (1 - 2 * cycles)
    at = np.linspace(0, 1, 33)
    samples = np.arange(-half, half + 2)
    u = at[:, None] - samples
    weights = k.kaiser_sinc(u, half, beta, xp=np)
    np.testing.assert_allclose(
        k.kaiser_sinc(jnp.asarray(u), half, beta), weights, rtol=0, atol=ulps(16, 1.0)
    )
    np.testing.assert_array_equal(weights[np.abs(u) >= half], 0)
    np.testing.assert_allclose(weights[0], samples == 0, atol=ulps(4, 1.0))
    turn = 2j * np.pi * np.linspace(0, cycles, 101)[:, None]
    missed = np.abs(np.exp(turn * samples) @ weights.T - np.exp(turn * at)).max()
    assert 0.4 < missed / np.exp(-beta) < 1.2


def test_the_kaiser_numerator_keeps_its_slopes_at_the_edge():
    """Slopes of I0(beta sqrt(s)) at s = 0, from sum((beta^2 s / 4)^k / k!^2).

    Fails if a derivative goes through the root, which gives NaN there.
    """
    slopes, step = [], k.i0_sqrt
    for _ in range(3):
        step = jax.grad(step)
        slopes.append(step(jnp.array(0.0), jnp.array(12.0)))
    np.testing.assert_allclose(slopes, [36, 36**2 / 2, 36**3 / 6], rtol=ulps(8, 1.0))
    in_beta = jax.grad(k.i0_sqrt, 1)(jnp.array(0.7), jnp.array(3.0))
    root = np.sqrt(0.7)
    np.testing.assert_allclose(in_beta, root * i1(3 * root), rtol=ulps(16, 1.0))
