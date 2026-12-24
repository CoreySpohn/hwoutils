"""The solve of a few whitened modes against a dense one."""

import jax.numpy as jnp
import numpy as np

from hwoutils.lowrank import solve_modes
from hwoutils.testing import ulps


def test_solve_modes_matches_a_dense_solve(precision):
    """Fails for a missing transpose. Allow 80 roundings at the peak of the result."""
    w = np.random.default_rng(0).normal(scale=0.2, size=(30, 3)).astype(precision)
    system = np.eye(3, dtype=precision) + w.T @ w
    right = np.arange(6.0, dtype=precision).reshape(3, 2)
    expected = np.linalg.solve(system.astype(np.float64), right)
    actual = solve_modes(jnp.linalg.cholesky(system), right)
    bound = float(ulps(80, precision.type(np.max(np.abs(expected)))))
    np.testing.assert_allclose(actual, expected, rtol=0, atol=bound)
