"""Small Gaussian systems against a pixel-space reference."""

import jax
import jax.numpy as jnp
import numpy as np

from hwoutils.lowrank import factor_modes, solve_modes
from hwoutils.testing import assert_precision_closed, ulps


def _fit(w, z):
    lower, log_det, failed = factor_modes(w.T @ w)
    a = solve_modes(lower, w.T @ z)
    inverse = solve_modes(lower, jnp.eye(w.shape[1], dtype=w.dtype))
    return log_det, failed, a, inverse, ((z - w @ a) ** 2).sum() + a @ a


def test_lowrank_matches_dense_gaussian(precision):
    """Fails for a missing identity, determinant factor, penalty or transpose.

    Allow two length-30 reductions plus the small triangular solves (80
    roundings at the peak of each result) for well-scaled repeated modes.
    """
    rng = np.random.default_rng(0)
    image = rng.normal(size=(6, 5)).astype(precision)
    w = rng.normal(scale=0.2, size=(image.size, 3)).astype(precision)
    w[:, 2] = w[:, 0]
    z = image.ravel()
    if precision == np.float64:
        assert_precision_closed(_fit, w.astype(np.float32), z.astype(np.float32))
    logdet, failed, a, inverse, penalty = jax.jit(_fit)(w, z)
    assert not failed
    empty = np.empty((z.size, 0), dtype=precision)
    empty_log, failed, _, _, empty_penalty = jax.jit(_fit)(empty, z)
    assert not failed and empty_log == 0
    np.testing.assert_allclose(
        empty_penalty, z @ z, rtol=0, atol=float(ulps(30, z @ z))
    )
    dense = np.eye(z.size) + w @ w.T
    solved = np.linalg.solve(dense, z)
    for actual, expected in (
        (logdet, np.linalg.slogdet(dense)[1]),
        (a, w.T @ solved),
        (penalty, z @ solved),
        (inverse, np.linalg.inv(np.eye(3) + w.T @ w)),
    ):
        peak = precision.type(np.max(np.abs(expected)))
        np.testing.assert_allclose(actual, expected, atol=float(ulps(80, peak)), rtol=0)


def test_failed_modes(precision):
    """Fails if a singular or nonfinite probe poisons the factor or its gradient."""
    gram = np.array([[[-1.0]], [[np.inf]], [[np.nan]]], dtype=precision)

    @jax.jit
    def probe(g):
        return jax.vmap(factor_modes)(g), jax.vmap(
            jax.grad(lambda x: factor_modes(x)[1])
        )(g)

    (lower, logdet, failed), grad = probe(gram)
    np.testing.assert_array_equal(failed, True)
    np.testing.assert_array_equal(lower, 1)
    np.testing.assert_array_equal(logdet, 0)
    np.testing.assert_array_equal(grad, 0)
