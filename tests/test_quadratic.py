"""Dense references for compressed linear models."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hwoutils import Layout, Quadratic
from hwoutils.testing import ulps

pytestmark = pytest.mark.float64_only(reason="Square-root inference requires float64")


def test_combine_and_profile():
    """Catch score, constant, permutation and prior errors over two QR passes."""
    rng = np.random.default_rng(42)
    a, y, g = rng.normal(size=(12, 3)), rng.normal(size=12), rng.normal(size=3)
    layout = Layout(("x", "y", "z"))
    data = Quadratic.from_whitened(a, y, layout=layout, g=g)
    prior = Quadratic.from_whitened(np.eye(3), layout=layout)
    model = data.add(prior)
    h = a.T @ a + np.eye(3)
    cov = np.linalg.inv(h)
    order = [2, 0]
    info = Quadratic.from_information(h, g, c0=y @ y / 2)
    # Two 12-term reductions, QR and dense solves. Allow 128 peak roundings.
    for result, expected in [
        (model.H, h),
        (model.step()[0], cov @ g),
        (model.step()[1], g @ cov @ g / 2),
        (model.logdet_gain(prior), np.linalg.slogdet(h)[1] / 2),
        (model.resolution(data), cov @ a.T @ a),
        (model.condition(order).H, h[order][:, order]),
        (
            data.principal_cosines([0], [1]),
            abs(a[:, 0] @ a[:, 1]) / np.linalg.norm(a[:, 0]) / np.linalg.norm(a[:, 1]),
        ),
    ]:
        np.testing.assert_allclose(result, expected, rtol=0, atol=float(ulps(128, 1.0)))
    for q in (model, info):
        sub = q.marginalize(order)
        for result, expected in [
            (sub.covariance(), cov[order][:, order]),
            (sub.step()[0], (cov @ g)[order]),
            (sub.c0, (y @ y - g[1] ** 2 / h[1, 1]) / 2),
        ]:
            np.testing.assert_allclose(
                result, expected, rtol=0, atol=float(ulps(128, 1.0))
            )
    with pytest.raises(ValueError, match="root"):
        info.rank()
    with pytest.raises(ValueError, match="root"):
        info.principal_cosines([0], [1])


def test_root_rank():
    """A Gram subtraction loses the small column. A double nuisance loses no rows."""
    a = jnp.array([[1.0, 1.0], [0.0, 2.0**-30]])
    q = Quadratic.from_whitened(a)
    assert q.rank() == 2
    assert q.marginalize((1,)).H[0, 0] == 2.0**-60
    q = Quadratic.from_whitened(
        jnp.diag(jnp.array([1.0, 0.0, 3.0])), jnp.array([1.0, 2.0, 3.0])
    )
    sub = q.marginalize((2,))
    assert q.rank() == 2 and sub.c0 == 6.5 and sub.rho == 2
    assert sub.H[0, 0] == 9


def test_transformed_gain():
    """Check the log determinant derivative through a batched elimination."""

    def gain(x):
        q = Quadratic.from_whitened(jnp.diag(jnp.stack((x, x))), prior_root=jnp.eye(2))
        return q.marginalize((0,)).logdet()

    x = jnp.array([1.0, 2.0])
    derivative = eqx.filter_jit(eqx.filter_vmap(jax.grad(gain)))(x)
    np.testing.assert_allclose(
        derivative, 2 * x / (1 + x * x), rtol=0, atol=float(ulps(32, 1.0))
    )
