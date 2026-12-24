"""Small real Gaussian systems in whitened mode coordinates."""

import jax
from jax.scipy.linalg import cho_solve


def solve_modes(lower: jax.Array, projected: jax.Array) -> jax.Array:
    """Solve the Gaussian mode fit or inverse action from a cached factor.

    Args:
        lower: Dimensionless (M, M) lower Cholesky factor of the identity plus
            the Gram matrix of the whitened modes.
        projected: Whitened projections (M,) or column right sides (M, K).

    Returns:
        Coefficients in the units and shape of projected. For a fit, add
        their squared norm to the squared norm of the corrected residual.
    """
    return cho_solve((lower, True), projected)
