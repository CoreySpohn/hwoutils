"""Dense references for compressed linear models."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hwoutils import Layout, Quadratic
from hwoutils.testing import ulps

pytestmark = pytest.mark.float64_only(reason="Square-root inference requires float64")


def test_blocks_combine_into_one_model():
    """Fails if a score, a constant or a prior row is lost over two QR passes."""
    rng = np.random.default_rng(42)
    a, y, g = rng.normal(size=(12, 3)), rng.normal(size=12), rng.normal(size=3)
    layout = Layout(("x", "y", "z"))
    data = Quadratic.from_whitened(a, y, layout=layout, g=g)
    model = data.add(Quadratic.from_whitened(np.eye(3), layout=layout))
    h = a.T @ a + np.eye(3)
    info = Quadratic.from_information(h, g, c0=y @ y / 2)
    rescaled, scale = model.equilibrate()
    # Two 12-term reductions, QR and dense solves. Allow 128 peak roundings.
    for q in (model, info):
        for result, expected in [
            (q.H, h),
            (q.covariance(), np.linalg.inv(h)),
            (q.solve(q.g), np.linalg.solve(h, g)),
            (q.logdet(), np.linalg.slogdet(h)[1]),
            (q.c0, y @ y / 2),
        ]:
            np.testing.assert_allclose(
                result, expected, rtol=0, atol=float(ulps(128, 10.0))
            )
    np.testing.assert_allclose(jnp.diag(rescaled.H), 1, rtol=float(ulps(32, 1.0)))
    np.testing.assert_allclose(rescaled.g * scale, g, rtol=float(ulps(4, 1.0)))


def test_batched_gradient():
    """A block with fewer rows than parameters must have finite derivatives."""
    prior = Quadratic.from_whitened(jnp.eye(2))

    def loss(x):
        data = Quadratic.from_whitened(jnp.stack((x, jnp.ones_like(x)))[None])
        return data.add(prior).logdet()

    x = jnp.array([1.0, 2.0])
    grad = eqx.filter_jit(jax.grad(lambda xs: jax.vmap(loss)(xs).sum()))(x)
    np.testing.assert_allclose(
        grad, 2 * x / (2 + x * x), rtol=0, atol=float(ulps(64, 3.0))
    )


def test_streaming_rows():
    """Adding blocks in a scan preserves the structure of the carry."""
    block = Quadratic.from_whitened(jnp.eye(2))
    result, _ = jax.lax.scan(lambda q, _: (q.add(block), None), block, None, length=3)
    np.testing.assert_allclose(
        result.H, 4 * np.eye(2), rtol=0, atol=float(ulps(16, 4.0))
    )
