"""Matrix decompositions that keep a NaN.

On a GPU, JAX 0.12 can return ordinary numbers for a small matrix of a batch that
holds a NaN. These are the decompositions of ``jax.numpy.linalg`` with one rule
added: every output of a matrix that is not finite is NaN, and so is its slope.
For a finite matrix, values and slopes are JAX's, bit for bit.
"""

import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

__all__ = ["eigh", "eigvalsh", "pinv", "svd"]


def eigh(a: ArrayLike, **options):
    """``jax.numpy.linalg.eigh``, NaN for a matrix that is not finite.

    Args:
        a: Symmetric or Hermitian matrices, shape ``(..., N, N)``.
        **options: Keyword arguments of ``jax.numpy.linalg.eigh``.

    Returns:
        The eigenvalues and eigenvectors, as JAX returns them.
    """
    a = jnp.asarray(a)
    return _keep_nan(a, jnp.linalg.eigh(a, **options))


def eigvalsh(a: ArrayLike, **options) -> Array:
    """``jax.numpy.linalg.eigvalsh``, NaN for a matrix that is not finite.

    Args:
        a: Symmetric or Hermitian matrices, shape ``(..., N, N)``.
        **options: Keyword arguments of ``jax.numpy.linalg.eigvalsh``.

    Returns:
        The eigenvalues, shape ``(..., N)``.
    """
    a = jnp.asarray(a)
    return _keep_nan(a, jnp.linalg.eigvalsh(a, **options))


def svd(a: ArrayLike, **options):
    """``jax.numpy.linalg.svd``, NaN for a matrix that is not finite.

    Args:
        a: Matrices, shape ``(..., M, N)``.
        **options: Keyword arguments of ``jax.numpy.linalg.svd``.

    Returns:
        The factors, or with ``compute_uv=False`` the singular values, as JAX
        returns them.
    """
    a = jnp.asarray(a)
    return _keep_nan(a, jnp.linalg.svd(a, **options))


def pinv(a: ArrayLike, **options) -> Array:
    """``jax.numpy.linalg.pinv``, NaN for a matrix that is not finite.

    Args:
        a: Matrices, shape ``(..., M, N)``.
        **options: Keyword arguments of ``jax.numpy.linalg.pinv``.

    Returns:
        The pseudoinverses, shape ``(..., N, M)``.
    """
    a = jnp.asarray(a)
    return _keep_nan(a, jnp.linalg.pinv(a, **options))


def _keep_nan(a, result):
    finite = jnp.all(jnp.isfinite(a), axis=(-2, -1))

    def keep(x):
        mine = finite.reshape(finite.shape + (1,) * (x.ndim - finite.ndim))
        # The factor makes the slope NaN as well. It is 1 for a finite matrix,
        # so that no NaN reaches its slope through the branch that is not taken.
        one, nan = (jnp.full((), v, x.real.dtype) for v in (1.0, jnp.nan))
        return jnp.where(mine, x, x * jnp.where(mine, one, nan))

    return jax.tree.map(keep, result)
