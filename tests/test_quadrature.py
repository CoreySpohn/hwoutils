"""Independent quadrature checks for analytic error bounds and kernel integrals."""

from math import comb

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from scipy.integrate import quad

from hwoutils import (
    exponential_window_integral,
    exponential_window_pair,
    gauss_legendre_bound,
    gauss_legendre_cauchy_bound,
)
from hwoutils.testing import assert_precision_closed, precision_pair, ulps


def test_gauss_legendre_bounds():
    """Fails if either certificate misses the error on the first omitted degree."""
    nodes, weights = np.polynomial.legendre.leggauss(3)
    error = 2 / 7 - weights @ nodes**6
    # x**6 has constant sixth derivative. The Cauchy coefficient times
    # width**7 is exact for the monic polynomial (derivative / 6! = 1).
    coefficient = gauss_legendre_cauchy_bound(3, 1.0, 0.0, width=2.0)
    np.testing.assert_allclose(coefficient, error, rtol=0, atol=float(ulps(64, 1.0)))
    # Max |z| on this ellipse is the semimajor axis.
    bound = gauss_legendre_bound(3, 4.0, (17 / 8) ** 6)
    assert error < bound < 0.25
    # The midpoint rule on T_2 misses 4/3. Omitting the factor four
    # from the even Chebyshev tail gives a bound below that error.
    assert gauss_legendre_bound(1, 4.0, (16 + 1 / 16) / 2) >= 4 / 3
    with pytest.raises(ValueError, match="rho"):
        gauss_legendre_bound(3, 1.0, 1.0)


def test_scaled_bounds(precision):
    """Fails if an intermediate underflows before applying the panel scale."""
    order, exponent = (70, 100) if precision == "float32" else (600, 1000)
    maximum = jnp.asarray(2.0**exponent, dtype=precision)
    bound = gauss_legendre_bound(order, 2.0, maximum)
    # Leading term of 2**(exponent-2n) T_2n times the monic Legendre norm.
    error = 2 ** (exponent + 2 * order) / (
        (2 * order + 1) * comb(2 * order, order) ** 2
    )
    assert error <= bound <= 7 * error
    width = jnp.asarray(1.0e20, dtype=jnp.float32)
    disk = gauss_legendre_cauchy_bound(1, 1.0e20, -100.0, width=width)
    expected = 1.0e20 * np.exp(-100) / 12
    np.testing.assert_allclose(disk, expected, rtol=0, atol=float(ulps(128, disk)))


def test_bound_limits():
    """Fails if zero panel width leaves a linear term or bounds turn negative."""

    def disk(w):
        return gauss_legendre_cauchy_bound(1, 1.0, 0.0, width=w)

    assert disk(0.0) == jax.grad(disk)(0.0) == 0
    slope = jax.grad(lambda m: gauss_legendre_bound(1, 2.0, m))(0.0)
    np.testing.assert_allclose(slope, 8 / 3, rtol=0, atol=float(ulps(4, slope)))
    with pytest.raises(ValueError, match="maximum"):
        gauss_legendre_bound(1, 2.0, -1.0)
    with pytest.raises(ValueError, match="width"):
        gauss_legendre_bound(1, 2.0, 1.0, width=-1.0)
    with pytest.raises(ValueError, match="width"):
        disk(-1.0)


def test_window_integrals():
    """Fails if short windows cancel or overlap is counted twice."""
    first = (0.0, 2.0)
    tau = 0.7
    rate = 1.25
    for second in (first, (0.5, 1.0), (1.0, 3.0), (3.0, 4.0)):

        def inner(t, second=second):
            return quad(
                lambda s: np.exp(-rate * abs(t - s) / tau), *second, points=[t]
            )[0]

        expected = quad(inner, *first, points=second)[0]
        actual = exponential_window_pair(first, second, tau, rate)
        np.testing.assert_allclose(
            actual, expected, rtol=0, atol=float(ulps(32, actual))
        )
        if first == second:
            square = exponential_window_integral(2.0, tau, rate)
            np.testing.assert_allclose(
                square, expected, rtol=0, atol=float(ulps(32, square))
            )
    rates = jnp.array([0.0, 1.0e-12, 0.1, 1.0])
    integral = jax.jit(jax.vmap(exponential_window_integral, in_axes=(None, None, 0)))
    result = integral(2.0, 1.0, rates)
    expected = [
        quad(lambda x, r=float(r): 2 * (2 - x) * np.exp(-r * x), 0, 2)[0] for r in rates
    ]
    np.testing.assert_allclose(result, expected, rtol=0, atol=float(ulps(16, 4.0)))
    slope = jax.grad(exponential_window_integral, argnums=2)(2.0, 1.0, 0.0)
    np.testing.assert_allclose(slope, -8 / 3, rtol=0, atol=float(ulps(4, 4.0)))

    def pair(b, rate):
        return exponential_window_pair((0.0, b), (1.0, 2.0), 1.0, rate)

    # The endpoint derivative is the single integral at that endpoint.
    endpoint_slope = jax.jit(jax.grad(pair))
    for b, rate in ((1.0, 1.0), (2.0, 1.0), (2.0, 0.0)):
        expected = 1 - np.exp(-1) if rate else 1.0
        np.testing.assert_allclose(
            endpoint_slope(b, rate), expected, rtol=0, atol=float(ulps(8, 1.0))
        )


def test_window_domain():
    """Fails if invalid decay or reversed intervals become plausible integrals."""
    for args in ((1.0, 0.0, 1.0), (-1.0, 1.0, 1.0), (1.0, 1.0, -1.0)):
        with pytest.raises(ValueError, match="window"):
            exponential_window_integral(*args)
    assert exponential_window_integral(0.0, 1.0, 0.0) == 0
    with pytest.raises(ValueError, match="window"):
        exponential_window_pair((2.0, 1.0), (1.0, 3.0), 1.0)
    with pytest.raises(eqx.EquinoxRuntimeError, match="window"):
        eqx.filter_jit(exponential_window_pair)(
            (0.0, 1.0), (1.0, jnp.array(0.0)), 1.0
        ).block_until_ready()


@pytest.mark.float64_only(
    reason="finite differences at eps=1e-4 and precision comparison"
)
def test_window_derivatives():
    """Fails if the removable singularity drops a derivative or widens precision."""

    def evaluate(x):
        return jnp.stack(
            (
                exponential_window_integral(x, 1.0, 0.05),
                exponential_window_pair((0.0, x), (0.4, 2.0), 1.0, 1.0),
                gauss_legendre_bound(3, 2.0, x),
                gauss_legendre_cauchy_bound(3, 1.0, x, width=x),
            )
        )

    assert_precision_closed(evaluate, jnp.asarray(1.0, dtype=jnp.float32))
    args = (jnp.array(1.0),)
    precision_pair(evaluate, args, bound=2.0e-6)
    check_grads(
        jax.jit(evaluate),
        args,
        order=2,
        modes=("fwd", "rev"),
        eps=1.0e-4,
        atol=1.0e-4,
        rtol=1.0e-4,
    )
