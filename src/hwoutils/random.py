"""Random draws that are right at every size."""

from functools import partial

import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike

__all__ = ["poisson"]

_FEW = 7.0  # tol: algorithm, mean below which JAX's approximate draw ends at 19 counts


def poisson(key: Array, mean: ArrayLike, shape: tuple[int, ...] | None = None) -> Array:
    """Draw Poisson counts, right for a faint pixel and for a bright one.

    Neither method of ``jax.random.poisson`` is right everywhere:

    - The default accepts its draws in 32 bits. Their scatter is 2 percent too large at
      a mean of 1e6, 11 percent too small at 1e7 and 32 percent too large at 1e9.
    - ``method="approximate"`` never returns more than 19 counts if the mean is below 7.
      At a mean of 6.5 that takes away every pixel above 5 times its scatter, and these
      are the false alarms of a dark hole.

    This is the second method, and for a mean below 7 the sum of two draws of half of
    it, which is a Poisson count too.

    Args:
        key: PRNG key.
        mean: Expected counts.
        shape: Shape of the draw, that of ``mean`` if None.

    Returns:
        The counts, as integers.
    """
    mean = jnp.asarray(mean)
    few = mean < _FEW
    first, second = jax.random.split(key)
    draw = partial(jax.random.poisson, shape=shape, method="approximate")
    counts = draw(first, jnp.where(few, mean / 2, mean))
    return counts + draw(second, jnp.where(few, mean / 2, 0.0))
