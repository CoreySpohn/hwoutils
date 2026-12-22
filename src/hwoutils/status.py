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
its kind and a line in ``REGISTER``.
"""

from typing import Literal, NamedTuple

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from hwoutils.leaves import is_concrete

LEFT_OUT_BITS = 0x00FF0000
"""The bits, 16 to 23, that report something left out and do not stop a read."""

INFEASIBLE_RATE = 1 << 0
HEAD_ACCURACY = 1 << 1
OUT_OF_CALIBRATION_DOMAIN = 1 << 2
OUT_OF_LINEAR_RANGE = 1 << 3
NONFINITE = 1 << 4
NO_LINEAR_BOUND = 1 << 5
INVALID_SETTING = 1 << 6
NO_SLOPE = 1 << 7
SOURCE_UNKNOWN = 1 << 8
PIXEL_UNKNOWN = 1 << 9
INVALID_VARIANCE = 1 << 10
INACCURATE = 1 << 11
OBJECT_UNRESOLVED = 1 << 12
REACH_UNRESOLVED = 1 << 13
OUTSIDE_RANGE = 1 << 14
INVALID_INPUT = 1 << 15
SOURCE_LEFT_OUT = 1 << 16
GROUPS_LEFT_OUT = 1 << 17
MISFIT_LEFT_OUT = 1 << 18
BLUR_LEFT_OUT = 1 << 19
SUSPECT = 1 << 20
HIDDEN = 1 << 21
TOO_FAINT = 1 << 22
REJECTED = 1 << 24


class Bit(NamedTuple):
    """One entry of the register.

    Attributes:
        name: Name of the constant in this module.
        word: The status word that holds this bit alone.
        library: The library that finds this reason.
        meaning: The reason in words.
    """

    name: str
    word: int
    library: str
    meaning: str

    @property
    def number(self) -> int:
        """Place of the bit in the word, from 0."""
        return self.word.bit_length() - 1

    @property
    def kind(self) -> Literal["unknown", "left out"]:
        """Whether the bit stops a read or only reports something."""
        return "left out" if self.word & LEFT_OUT_BITS else "unknown"


REGISTER = (
    Bit("INFEASIBLE_RATE", INFEASIBLE_RATE, "optixstuff", "a rate is negative"),
    Bit(
        "HEAD_ACCURACY",
        HEAD_ACCURACY,
        "optixstuff",
        "the sums of a detector's law do not reach their accuracy",
    ),
    Bit(
        "OUT_OF_CALIBRATION_DOMAIN",
        OUT_OF_CALIBRATION_DOMAIN,
        "optixstuff",
        "a calibration is read outside the range it was made for",
    ),
    Bit(
        "OUT_OF_LINEAR_RANGE",
        OUT_OF_LINEAR_RANGE,
        "optixstuff",
        "a linear model is used beyond its error bound",
    ),
    Bit("NONFINITE", NONFINITE, "every library", "a NaN or infinite value was read"),
    Bit(
        "NO_LINEAR_BOUND",
        NO_LINEAR_BOUND,
        "optixstuff",
        "a linear model without an error bound was used",
    ),
    Bit(
        "INVALID_SETTING",
        INVALID_SETTING,
        "chargedup",
        "a detector setting or a number of frames is impossible",
    ),
    Bit(
        "NO_SLOPE",
        NO_SLOPE,
        "chargedup",
        "the flags leave no difference between groups of this pixel",
    ),
    Bit(
        "SOURCE_UNKNOWN",
        SOURCE_UNKNOWN,
        "optixstuff",
        "a source that the optics cannot place may put light on this pixel",
    ),
    Bit(
        "PIXEL_UNKNOWN",
        PIXEL_UNKNOWN,
        "optixstuff",
        "the data of the optics end before this pixel",
    ),
    Bit(
        "INVALID_VARIANCE",
        INVALID_VARIANCE,
        "priorities",
        "the noise of a pixel has a negative variance, or none at all",
    ),
    Bit(
        "INACCURATE",
        INACCURATE,
        "priorities",
        "a log density may be off by more than its stated error",
    ),
    Bit(
        "OBJECT_UNRESOLVED",
        OBJECT_UNRESOLVED,
        "photomancy",
        "the draws of an object do not resolve its integral",
    ),
    Bit(
        "REACH_UNRESOLVED",
        REACH_UNRESOLVED,
        "photomancy",
        "the draws of a search do not cover the population",
    ),
    Bit(
        "OUTSIDE_RANGE",
        OUTSIDE_RANGE,
        "photomancy",
        "a shared quantity is outside the range a result is valid for",
    ),
    Bit(
        "INVALID_INPUT",
        INVALID_INPUT,
        "photomancy",
        "a rate, chance, weight or index is impossible",
    ),
    Bit(
        "SOURCE_LEFT_OUT",
        SOURCE_LEFT_OUT,
        "optixstuff",
        "the light of a source that the optics cannot place is missing",
    ),
    Bit(
        "GROUPS_LEFT_OUT",
        GROUPS_LEFT_OUT,
        "instrumentarium",
        "the slope of a pixel leaves out a part of its ramps, and its noise says so",
    ),
    Bit(
        "MISFIT_LEFT_OUT",
        MISFIT_LEFT_OUT,
        "photomancy",
        "the errors do not include how badly the data fitted",
    ),
    Bit(
        "BLUR_LEFT_OUT",
        BLUR_LEFT_OUT,
        "coronagraphoto",
        "a source moves farther than the resolution within a time bin",
    ),
    Bit(
        "SUSPECT",
        SUSPECT,
        "instrumentarium",
        "the archive flags a pixel without rejecting it",
    ),
    Bit(
        "HIDDEN",
        HIDDEN,
        "coronagraphoto",
        "a planet is not seen in time where it is, and would be where the mask is clear",
    ),
    Bit(
        "TOO_FAINT",
        TOO_FAINT,
        "coronagraphoto",
        "a planet is not seen in time, wherever it is",
    ),
    Bit(
        "REJECTED", REJECTED, "coronagraphoto", "the record itself says that it is bad"
    ),
)
"""Every named bit, in the order of the words."""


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
        if not is_concrete(words):
            words = eqx.error_if(words, lost, "a status word must fit in 32 bits")
        elif np.any(lost):
            raise ValueError("a status word must fit in 32 bits")
    return jnp.asarray(words.astype(np.int32))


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
    names = {bit.number: bit.name for bit in REGISTER}
    return tuple(names.get(i, f"bit {i}") for i in range(32) if word >> i & 1)
