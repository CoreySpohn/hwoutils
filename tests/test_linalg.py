"""The decompositions of hwoutils.linalg keep a NaN and change nothing else."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hwoutils import linalg
from hwoutils.testing import assert_precision_closed

# JAX's function, the matrix shape, and our call of it.
CASES = [
    ("eigh", (3, 3), linalg.eigh, {}),
    ("eigvalsh", (3, 3), linalg.eigvalsh, {}),
    ("svd", (4, 3), linalg.svd, {"full_matrices": False}),
    ("svd", (3, 4), linalg.svd, {"compute_uv": False}),
    ("pinv", (4, 3), linalg.pinv, {}),
]


def batch(shape):
    """Three matrices, the first finite, the others with a NaN and an inf."""
    a = jax.random.normal(jax.random.key(0), (3, *shape))
    if shape[0] == shape[1]:
        a = a + jnp.swapaxes(a, -1, -2)
    return a.at[1, 0, 0].set(jnp.nan).at[2, 1, 1].set(jnp.inf)


def hide_nan(monkeypatch, name):
    """Make JAX's function answer a bad matrix with numbers, as a GPU can."""
    real = getattr(jnp.linalg, name)
    monkeypatch.setattr(
        jnp.linalg, name, lambda a, **k: real(jnp.nan_to_num(a, posinf=1.0), **k)
    )


@pytest.mark.parametrize("name,shape,ours,options", CASES)
def test_nan_stays_and_finite_bits_do_not_change(
    monkeypatch, name, shape, ours, options
):
    """Fails if a bad matrix gets a number, or a finite one other bits than JAX's."""
    a = batch(shape)
    theirs = jax.tree.leaves(getattr(jnp.linalg, name)(a[:1], **options))
    hide_nan(monkeypatch, name)
    stand_in = jax.tree.leaves(getattr(jnp.linalg, name)(a, **options))
    assert all(np.isfinite(x[1:]).all() for x in stand_in)
    for call in (ours, jax.jit(lambda m: ours(m, **options))):
        got = call(a, **options) if call is ours else call(a)
        for x, expected in zip(jax.tree.leaves(got), theirs, strict=True):
            assert np.isnan(x[1:]).all()
            np.testing.assert_array_equal(x[:1], expected)
    mapped = jax.vmap(lambda m: ours(m, **options))(a)
    for x in jax.tree.leaves(mapped):
        assert np.isnan(x[1:]).all() and np.isfinite(x[0]).all()


@pytest.mark.parametrize("name,shape,ours,options", CASES)
def test_slopes(monkeypatch, name, shape, ours, options):
    """Fails if a finite matrix gets another slope than JAX's, or a bad one a number."""
    a = batch(shape)

    def total(function, m):
        # Squares, so that the signs of the singular vectors do not matter.
        leaves = jax.tree.leaves(function(m, **options))
        return sum(jnp.sum(x**2 * jnp.arange(1.0, x.size + 1).reshape(x.shape))
                   for x in leaves)  # fmt: skip

    theirs = getattr(jnp.linalg, name)
    expected = jax.grad(total, argnums=1)(theirs, a[0])
    tangent = jax.jvp(lambda m: total(theirs, m), (a[0],), (a[0],))[1]
    hide_nan(monkeypatch, name)
    slope = jax.vmap(jax.grad(total, argnums=1), in_axes=(None, 0))(ours, a)
    np.testing.assert_array_equal(slope[0], expected)
    assert np.isnan(slope[1:]).any(axis=(1, 2)).all()
    forward = jax.vmap(lambda m: jax.jvp(lambda x: total(ours, x), (m,), (m,))[1])(a)
    assert np.isnan(forward[1:]).all()
    np.testing.assert_allclose(forward[0], tangent, rtol=1e-10, atol=0)


def test_hermitian_pinv_of_a_bad_matrix(monkeypatch):
    """Fails if the options do not reach JAX, or the mask forgets the batch axes."""
    a = batch((3, 3)).reshape(3, 1, 3, 3)
    expected = jnp.linalg.pinv(a[0], rtol=1e-3, hermitian=True)
    hide_nan(monkeypatch, "pinv")
    got = linalg.pinv(a, rtol=1e-3, hermitian=True)
    assert np.isnan(got[1:]).all()
    np.testing.assert_array_equal(got[0], expected)


# Without pinv: that of JAX itself computes in float64 here.
@pytest.mark.parametrize("name,shape,ours,options", CASES[:-1])
def test_float32_stays_float32(name, shape, ours, options):
    """Fails if the NaN rule brings a wide value into a float32 program."""
    a = batch(shape).astype("float32")
    assert_precision_closed(lambda m: ours(m, **options), a)
