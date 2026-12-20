"""Small real Gaussian systems in whitened mode coordinates."""

import jax
import jax.numpy as jnp
from jax.scipy.linalg import cho_solve


def factor_modes(gram: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Factor the mode system shared by detector and likelihood calculations.

    Args:
        gram: Dimensionless symmetric (M, M) Gram matrix of whitened modes.

    Returns:
        Lower Cholesky factor of I + gram, its system's natural log
        determinant and a failure flag. A nonfinite or singular factor
        gives the identity and zero log determinant, with zero derivative.
        A failed score must be rejected by the caller.
    """
    if gram.ndim != 2 or gram.shape[0] != gram.shape[1]:
        raise ValueError("gram must be a square matrix")
    identity = jnp.eye(gram.shape[0], dtype=gram.dtype)
    system = identity + gram
    probe = jnp.linalg.cholesky(jax.lax.stop_gradient(system))
    failed = ~jnp.all(jnp.isfinite(probe)) | jnp.any(jnp.diag(probe) <= 0)
    lower = jnp.linalg.cholesky(jnp.where(failed, identity, system))
    return lower, 2 * jnp.log(jnp.diag(lower)).sum(), failed


def solve_modes(lower: jax.Array, projected: jax.Array) -> jax.Array:
    """Solve the Gaussian mode fit or inverse action from a cached factor.

    Args:
        lower: Dimensionless (M, M) lower factor from factor_modes.
        projected: Whitened projections (M,) or column right sides (M, K).

    Returns:
        Coefficients in the units and shape of projected. For a fit, add
        their squared norm to the squared norm of the corrected residual.
    """
    return cho_solve((lower, True), projected)
