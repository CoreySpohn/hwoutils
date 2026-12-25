"""Parity of reconstruction weights and integrated footprints."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from scipy.interpolate import CubicSpline
from scipy.special import i1

from hwoutils import kernels as k
from hwoutils.testing import ulps


def _grid_reference(t):
    """Source expressions transcribed once from the grid footprint integrals."""
    t2 = t * t
    t3 = t2 * t
    t4 = t2 * t2
    pieces = [t < -2, t < -1, t < 0, t < 1, t < 2]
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
    return spline, integral


def _evaluate(x):
    mass, density = jax.jvp(k.cardinal_cubic_primitive, (x,), (jnp.ones_like(x),))
    return mass, density, k.cardinal_cubic(x), k.cardinal_cubic_stencil(x)


def test_kernel_identities(precision):
    """Fails for a swapped tap, peak normalization or wrong primitive.

    Allow 12 operations at unit weight for cubics and derivatives, and 24 for
    quartic source sums with cancellation. References use host double arithmetic.
    """
    x = np.array(
        [-3, -2, -1.7, -1, -0.63, -0.5, 0, 0.3, 0.5, 1, 1.25, 2, 3], dtype=precision
    )
    mass, density, weights, (base, taps) = jax.jit(_evaluate)(x)
    tol = float(ulps(12, precision.type(1)))
    u = x.astype(np.float64)
    spline, integral = _grid_reference(u)
    np.testing.assert_allclose(mass, integral, rtol=0, atol=2 * tol)
    np.testing.assert_array_equal(np.asarray(mass)[[0, 6, -1]], [0, 0.5, 1])
    # Transcribed from the unit-peak mask.
    d = np.minimum(np.abs(u), 2)
    peak = np.where(d <= 1, 1 + 0.75 * d**2 * (d - 2), 0.25 * (2 - d) ** 3)
    np.testing.assert_allclose(density, spline, rtol=0, atol=tol)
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


def test_a_kaiser_window_does_not_overflow(precision):
    """A window of shape 1000 is exp(1000 (r - 1)) / sqrt(r) to 1/8000 at root r.

    Fails if the window is a ratio of two Bessel functions that overflow, or if the sign
    of the shape, of which it is an even function, turns it over.
    """
    u = np.array([0.0, 0.5, 2.5], precision)
    root = np.sqrt(1 - (u.astype(float) / 320) ** 2)
    expected = np.sinc(u) * np.exp(1000 * (root - 1)) / np.sqrt(root)
    for xp in (np, jnp):
        weights = k.kaiser_sinc(xp.asarray(u), 320, 1000.0, xp=xp)
        np.testing.assert_allclose(weights, expected, rtol=2e-4)
        other = k.kaiser_sinc(xp.asarray(u), 320, -1000.0, xp=xp)
        np.testing.assert_array_equal(other, weights)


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
    # Just before the series ends and the Bessel function begins, at s = 1/4.
    beside, root = jax.grad(k.i0_sqrt)(jnp.array(0.11), jnp.array(3.0)), np.sqrt(0.11)
    np.testing.assert_allclose(beside, 1.5 * i1(3 * root) / root, rtol=ulps(16, 1.0))


@pytest.mark.float64_only(reason="1e-12 before the edge is the edge in 32 bits")
def test_a_bump_and_its_slopes_up_to_its_edge(precision):
    """The value on both backends, and the curvature just inside of the edge.

    Reference: differentiate sum(s**k / k!**2) / I0(12) twice in 72-digit arithmetic at
    s = 36 * (1 - (a / 4)**2). 32 ulps are for the division. Fails if a weight beyond
    the edge is not zero, or if a slope there is not finite.
    """
    u = np.array([-4.0, -3.99, -1.3, 0.0, 0.7, 4.0, 5.0], precision)
    host = k.kaiser_bessel(u, 8, 12, xp=np)
    np.testing.assert_allclose(k.kaiser_bessel(jnp.asarray(u), 8, 12), host, rtol=1e-5)
    np.testing.assert_array_equal(host[[0, 5, 6]], 0)
    np.testing.assert_allclose(host[3], 1, rtol=ulps(4, precision.type(1)))
    offset = jnp.array([4 - 1e-12, 4.0, 4.5], precision)
    bend = jax.vmap(jax.grad(jax.grad(k.kaiser_bessel)), (0, None, None))(offset, 8, 12)
    due = precision.type(0.00831181700796027)
    np.testing.assert_array_max_ulp(bend[0], due, maxulp=32)
    np.testing.assert_array_equal(bend[1:], 0.0)


@pytest.mark.float64_only(reason="finite differences at eps=1e-4")
def test_a_bump_has_a_slope_in_its_shape():
    """A smooth place inside, in the distance and in beta, twice."""
    at = jnp.array(0.75), jnp.array(12.0)
    bump = lambda u, beta: k.kaiser_bessel(u, 8, beta)  # noqa: E731
    check_grads(bump, at, 2, modes=("rev",), eps=1e-4, rtol=1e-6, atol=1e-6)
