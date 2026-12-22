"""Status words: what is wrong with a value, one bit per reason.

Status 0 means known, and combining values combines their words bit by bit.
There are two kinds of bits:

- *Unknown*: the value cannot be computed, so a read of it stops. Bits 0 to 15 are of
  this kind, and so is bit 31.
- *Left out*: the value is right for everything it includes, and something is not
  included. A read goes on and reports it. Bits 16 to 30 are of this kind.

A reason that nobody has named yet therefore still has a kind. The library that finds a
reason names its bit. ``NONFINITE`` is here because every library can find it.
"""

import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

NONFINITE = 1 << 4
"""A NaN or infinite value was read. This bit is of the kind unknown."""
LEFT_OUT_BITS = 0x7FFF0000
"""The bits, 16 to 30, that report something left out and do not stop a read."""


def is_unknown(status: ArrayLike) -> Array:
    """Return where a status word stops a read.

    Args:
        status: Status words, int32, of any shape.

    Returns:
        Boolean array of the shape of ``status``.
    """
    return (jnp.asarray(status) & ~LEFT_OUT_BITS) != 0


def is_left_out(status: ArrayLike) -> Array:
    """Return where a status word reports that something is not included.

    Args:
        status: Status words, int32, of any shape.

    Returns:
        Boolean array of the shape of ``status``.
    """
    return (jnp.asarray(status) & LEFT_OUT_BITS) != 0
