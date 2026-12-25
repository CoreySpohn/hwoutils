"""Status words: what is wrong with a value, one bit per reason.

Status 0 means known, and combining values combines their words bit by bit.
There are two kinds of bits:

- *Unknown*: the value cannot be computed, so a read of it stops. Bits 0 to 15 and 24
  to 31 are of this kind.
- *Left out*: the value is right for everything it includes, and something is not
  included. A read goes on and reports it. Bits 16 to 23 are of this kind.

A reason that nobody has named yet therefore still has a kind.

**This module is the register of all bits.** A library takes its bits from here and
writes no number of its own, so that one bit means one thing in a word that has passed
through several libraries. To add a reason, add a constant with the next free bit of
its kind and a comment with the library that finds the reason and what it means.
"""

import enum

import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from hwoutils.leaves import is_concrete, refuse_if

LEFT_OUT_BITS = 0x00FF0000
"""The bits, 16 to 23, that report something left out and do not stop a read."""

# optixstuff: a rate is negative
INFEASIBLE_RATE = 1 << 0
# optixstuff: the sums of a detector's law do not reach their accuracy
HEAD_ACCURACY = 1 << 1
# optixstuff: a calibration is read outside the range it was made for
OUT_OF_CALIBRATION_DOMAIN = 1 << 2
# optixstuff: a linear model is used beyond its error bound
OUT_OF_LINEAR_RANGE = 1 << 3
# every library: a NaN or infinite value was read
NONFINITE = 1 << 4
# optixstuff: a linear model without an error bound was used
NO_LINEAR_BOUND = 1 << 5
# chargedup: a detector setting or a number of frames is impossible
INVALID_SETTING = 1 << 6
# chargedup: the flags leave no difference between groups of this pixel
NO_SLOPE = 1 << 7
# optixstuff: a source that the optics cannot place may put light on this pixel
SOURCE_UNKNOWN = 1 << 8
# optixstuff: the data of the optics end before this pixel
PIXEL_UNKNOWN = 1 << 9
# priorities: the noise of a pixel has a negative variance, or none at all
INVALID_VARIANCE = 1 << 10
# priorities: a log density may be off by more than its stated error
INACCURATE = 1 << 11
# photomancy: the draws of an object do not resolve its integral
OBJECT_UNRESOLVED = 1 << 12
# photomancy: the draws of a search do not cover the population
REACH_UNRESOLVED = 1 << 13
# photomancy: a shared quantity is outside the range a result is valid for
OUTSIDE_RANGE = 1 << 14
# photomancy: a rate, chance, weight or index is impossible
INVALID_INPUT = 1 << 15
# optixstuff: the light of a source that the optics cannot place is missing
SOURCE_LEFT_OUT = 1 << 16
# instrumentarium: the slope of a pixel leaves out a part of its ramps, and its noise
# says so
GROUPS_LEFT_OUT = 1 << 17
# photomancy: the errors do not include how badly the data fitted
MISFIT_LEFT_OUT = 1 << 18
# a blur that the answer leaves out: a source moves farther than the resolution within a
# time bin, or a detector spreads charge that published numbers know nothing of
BLUR_LEFT_OUT = 1 << 19
# instrumentarium: the archive flags a pixel without rejecting it
SUSPECT = 1 << 20
# coronagraphoto: a planet is not seen in time where it is, and would be where the mask
# is clear
HIDDEN = 1 << 21
# coronagraphoto: a planet is not seen in time, wherever it is
TOO_FAINT = 1 << 22
# coronagraphoto: what stays of the starlight is stated as a share of it, and the model
# has next to none, so nothing stays
FLOOR_LEFT_OUT = 1 << 23
# coronagraphoto: the record itself says that it is bad
REJECTED = 1 << 24
# chargedup: more electrons come to a pixel in one frame than it can hold
SATURATED = 1 << 25

_NAMES = {
    word.bit_length() - 1: name
    for name, word in tuple(vars().items())
    if name.isupper() and name != "LEFT_OUT_BITS"
}


def _status(status: ArrayLike) -> Array:
    """Refuse words that are no status, whose bits mean something else."""
    words = jnp.asarray(status)
    foreign = isinstance(status, enum.Enum)
    if foreign or jnp.issubdtype(words.dtype, jnp.unsignedinteger):
        raise TypeError(
            "status words are signed. An unsigned word or a member of an enum has a "
            f"register of its own, got {type(status).__name__} of {words.dtype}"
        )
    return words


def is_unknown(status: ArrayLike) -> Array:
    """Return where a status word stops a read.

    Args:
        status: Status words, int32, of any shape.

    Returns:
        Boolean array of the shape of ``status``.

    Raises:
        TypeError: For an unsigned word or a member of an enum, which is no status.
    """
    return (_status(status) & ~LEFT_OUT_BITS) != 0


def is_left_out(status: ArrayLike) -> Array:
    """Return where a status word reports that something is not included.

    Args:
        status: Status words, int32, of any shape.

    Returns:
        Boolean array of the shape of ``status``.

    Raises:
        TypeError: For an unsigned word or a member of an enum, which is no status.
    """
    return (_status(status) & LEFT_OUT_BITS) != 0


def as_status(words: ArrayLike) -> Array:
    """Store integer status words in 32 bits.

    Args:
        words: Integers of any shape, with 0 for known.

    Returns:
        The words as int32.

    Raises:
        TypeError: If they are not integers. A boolean mask does not say which of its
            values is good.
        ValueError: If a concrete word does not fit in 32 bits. A traced one raises an
            error when the compiled function runs.
    """
    # On the host if it can be: JAX itself drops the high bits when it has no int64.
    words = np.asarray(words) if is_concrete(words) else jnp.asarray(words)
    if not jnp.issubdtype(words.dtype, jnp.integer):
        raise TypeError("status must hold integer words, with 0 for known")
    if words.dtype.itemsize > 4:
        lost = abs(words >> 31) > 1
        words = refuse_if(lost, words, "a status word must fit in 32 bits")
    return jnp.asarray(words.astype(np.int32))


def nonfinite_status(values: ArrayLike) -> Array:
    """Return ``NONFINITE`` where a value is NaN or infinite, and 0 elsewhere.

    Args:
        values: Numbers of any shape.

    Returns:
        Status words, int32, of the shape of ``values``.
    """
    return jnp.where(jnp.isfinite(values), 0, NONFINITE).astype(jnp.int32)


def status_names(status: int) -> tuple[str, ...]:
    """Name the bits that are set in one concrete word, for a message.

    Args:
        status: One word, a Python integer or a concrete scalar array.

    Returns:
        The names in the order of the bits, with ``"bit <n>"`` for one without a name.

    Raises:
        ValueError: If ``status`` is not a scalar.
    """
    if np.ndim(status):
        raise ValueError("status_names reads one scalar word")
    word = int(np.asarray(status))
    return tuple(_NAMES.get(i, f"bit {i}") for i in range(32) if word >> i & 1)
