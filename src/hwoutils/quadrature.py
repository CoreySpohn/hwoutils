"""Quadrature rules on the host."""

import numpy as np


def gauss_legendre_rule(low, high, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the Gauss-Legendre rule with ``n`` nodes on an interval.

    Args:
        low: Lower end of the interval.
        high: Upper end, in the same unit.
        n: Number of nodes. The rule is exact for polynomials up to degree ``2 n - 1``.

    Returns:
        The nodes, which increase, and their weights, which add to ``high - low``.
        Both are float64 arrays of shape (n,).
    """
    x, w = np.polynomial.legendre.leggauss(n)
    half = 0.5 * (high - low)
    return low + half * (x + 1.0), half * w
