"""Quadrature rules on the host."""

import numpy as np

from hwoutils.quadrature import gauss_legendre_rule


def test_gauss_legendre_rule_is_exact_for_polynomials_on_its_interval():
    """Fails if the nodes or the weights are not scaled to the interval.

    Truth: the integral of x**k from -1 to 3, in closed form, up to degree 2 n - 1.
    """
    x, w = gauss_legendre_rule(-1.0, 3.0, 4)
    powers = np.arange(8)
    exact = (3.0 ** (powers + 1) - (-1.0) ** (powers + 1)) / (powers + 1)
    np.testing.assert_allclose(w @ x[:, None] ** powers, exact, rtol=1e-13)
    assert np.all(np.diff(x) > 0) and x.dtype == w.dtype == np.float64
