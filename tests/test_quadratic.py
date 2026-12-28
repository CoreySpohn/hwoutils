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
    with pytest.raises(ValueError, match="unique"):
        Layout(("x", "y", "x"))
    data = Quadratic.from_whitened(a, y, layout=layout, g=g)
    model = data.add(Quadratic.from_whitened(np.eye(3), layout=layout))
    h = a.T @ a + np.eye(3)
    info = Quadratic.from_information(h, g, c0=y @ y / 2)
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
    # Prior rows are rows like any other.
    known = Quadratic.from_whitened(a, y, prior_root=h, prior_rhs=g)
    stacked = Quadratic.from_whitened(np.vstack((a, h)), np.concatenate((y, g)))
    pairs = zip(jax.tree.leaves(known), jax.tree.leaves(stacked), strict=True)
    for one, other in pairs:
        np.testing.assert_array_equal(one, other)
    for wrong, message in (
        (dict(residual=y[:1]), "one residual per row"),
        (dict(prior_root=h, prior_rhs=g[:1]), "one prior target per prior row"),
        (dict(prior_rhs=g), "needs prior_root"),
    ):
        with pytest.raises(ValueError, match=message):
            Quadratic.from_whitened(a, **wrong)
    with pytest.raises(ValueError, match="Inconsistent square-root"):
        Quadratic(layout, data.R, data.z, data.g, info.H, data.c0)
    turned = Quadratic.from_whitened(np.eye(3), layout=Layout(("y", "x", "z")))
    with pytest.raises(ValueError, match="layouts differ"):
        data.add(turned)


def test_whole_numbers_of_information_keep_a_cost_between_them():
    """Fails if the cost takes the type of an identity matrix of integers."""
    model = Quadratic.from_information(np.eye(2, dtype=int), c0=0.75)
    assert (model.c0, model.H.dtype) == (0.75, np.float64)


def test_one_cutoff_drops_the_same_directions_in_both_forms():
    """The eigenvalues are 1, 1e-6 and 1e-12, so a cutoff of 1e-9 drops the last.

    Fails if the cutoff applies to the root's own singular values: it keeps all three.
    """
    root = jnp.diag(jnp.array([1.0, 1e-3, 1e-6]))
    rows, info = Quadratic.from_whitened(root), Quadratic.from_information(root**2)
    for model in (rows, info):
        np.testing.assert_allclose(
            model.covariance(rtol=1e-9), np.diag([1, 1e6, 0]), rtol=float(ulps(64, 1.0))
        )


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


def test_the_curvature_of_the_cost_of_an_exact_fit():
    """Fails if a residual that is zero at the place loses its square beside it."""

    def cost(x):
        rows = jnp.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
        return Quadratic.from_whitened(rows, jnp.array([0.0, 0.0, x])).c0

    assert jax.hessian(cost)(0.0) == 1.0


def test_score_derivative_at_a_zero_column():
    """A.T @ y has a derivative even when the rank of A changes."""

    def score(x):
        rows = jnp.diag(jnp.array([1.0, x]))
        return Quadratic.from_whitened(rows, jnp.array([2.0, 3.0])).g[1]

    assert jax.jit(jax.grad(score))(0.0) == 3.0
