"""Random draws that are right at every size."""

from functools import partial

import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from hwoutils.leaves import refuse_if
from hwoutils.precision import float_dtype

__all__ = ["poisson"]

_MOST_32 = 2.147e9  # ten times its scatter below the last integer of 32 bits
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

    A mean below zero counts as zero. An image from a Fourier transform has pixels at
    minus the rounding error, and for them JAX returns -1, its code for a refused mean.

    Without 64 bits a count is an integer of 32, which ends at 2.1e9. JAX returns this
    last number for every larger one, so such a mean is refused.

    Args:
        key: PRNG key.
        mean: Expected counts.
        shape: Shape of the draw, that of ``mean`` if None.

    Returns:
        The counts, as integers.
    """
    mean = jnp.maximum(jnp.asarray(mean), 0)
    if float_dtype() == jnp.float32:
        why = "counts above 2.1e9 need 64 bits: call hwoutils.enable_x64() first"
        mean = refuse_if(mean > _MOST_32, mean, why)
    half = jnp.where(mean < _FEW, mean / 2, jnp.zeros_like(mean))
    first, second = jax.random.split(key)
    draw = partial(jax.random.poisson, shape=shape, method="approximate")
    return draw(first, mean - half) + draw(second, half)
