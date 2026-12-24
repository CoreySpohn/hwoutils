"""The status bits, and the two kinds of them."""

import enum

import jax
import numpy as np
import pytest

from hwoutils import status
from hwoutils.status import (
    BLUR_LEFT_OUT,
    NONFINITE,
    PIXEL_UNKNOWN,
    as_status,
    is_left_out,
    is_unknown,
    nonfinite_status,
    status_names,
)


def test_every_bit_has_one_kind_and_words_combine():
    """Bits 16 to 23 are left out, all others unknown, alone and together.

    Fails if a bit has no kind or two, if the sign bit is taken for something left out,
    or if one kind hides the other in a combined word.
    """
    bits = np.arange(32)
    words = np.left_shift(np.uint32(1), bits.astype(np.uint32)).view(np.int32)
    reported = (bits >= 16) & (bits <= 23)
    np.testing.assert_array_equal(jax.jit(is_left_out)(words), reported)
    np.testing.assert_array_equal(jax.jit(is_unknown)(words), ~reported)
    np.testing.assert_array_equal(is_left_out(words | 1 << 20), np.full(32, True))
    np.testing.assert_array_equal(is_unknown(words | 1 << 20), ~reported)
    assert not is_unknown(0) and not is_left_out(0)
    assert is_unknown(NONFINITE) and not is_left_out(NONFINITE)


def test_words_of_another_register_are_refused():
    """Fails if an unsigned word or a flag passes for a status, inside jit too."""

    class Flag(enum.IntFlag):
        ODD = 1 << 17

    for ask in (is_unknown, is_left_out, jax.jit(is_unknown)):
        with pytest.raises(TypeError, match="register of its own"):
            ask(np.uint32(1 << 17))
    with pytest.raises(TypeError, match="Flag"):
        is_unknown(Flag.ODD)


def test_every_reason_has_a_bit_of_its_own():
    """Fails if two reasons share a bit, one holds several, or a name is lost."""
    constants = {
        name: value
        for name, value in vars(status).items()
        if name.isupper() and isinstance(value, int) and name != "LEFT_OUT_BITS"
    }
    assert sum(constants.values()) == np.bitwise_or.reduce(list(constants.values()))
    for name, word in constants.items():
        assert status_names(word) == (name,)


def test_words_are_stored_in_32_bits_and_read_as_names():
    """Fails if a mask or a wide word passes, or the sign bit or a name is lost."""
    top = as_status(np.uint32(1 << 31))
    assert top.dtype == np.int32 and top == np.iinfo(np.int32).min
    with pytest.raises(TypeError, match="integer words"):
        as_status(np.ones(3, bool))
    for wide in (np.int64(1 << 32), np.int64(-(1 << 31) - 1), np.uint64(1 << 63)):
        with pytest.raises(ValueError, match="32 bits"):
            as_status(wide)
    compiled = jax.jit(as_status)
    if jax.config.jax_enable_x64:
        for word in (0, (1 << 32) - 1, -(1 << 31)):
            assert compiled(np.int64(word)) == as_status(np.int64(word))
        for wide in (np.int64(1 << 40), np.uint64((1 << 64) - 1)):
            with pytest.raises(Exception, match="32 bits"):
                compiled(wide)
    word = PIXEL_UNKNOWN | BLUR_LEFT_OUT | 1 << 30
    assert status_names(word) == ("PIXEL_UNKNOWN", "BLUR_LEFT_OUT", "bit 30")
    assert status_names(top) == ("bit 31",) and status_names(0) == ()
    with pytest.raises(ValueError, match="scalar"):
        status_names([1, 2])


def test_values_that_are_not_finite_are_marked():
    """Fails if NaN or either infinity passes, or the word is not of 32 bits."""
    words = jax.jit(nonfinite_status)(np.array([1.0, np.nan, np.inf, -np.inf]))
    assert words.dtype == np.int32
    assert words.tolist() == [0, NONFINITE, NONFINITE, NONFINITE]
