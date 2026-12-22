"""The register of status bits, and the two kinds of them."""

import jax
import numpy as np
import pytest

from hwoutils import status
from hwoutils.status import (
    BLUR_LEFT_OUT,
    NONFINITE,
    PIXEL_UNKNOWN,
    REGISTER,
    as_status,
    is_left_out,
    is_unknown,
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


def test_the_register_holds_every_bit_once():
    """Fails if two reasons share a bit, or a constant is missing from the register.

    The kind of an entry has to be what a read makes of the bit.
    """
    constants = {
        name: value
        for name, value in vars(status).items()
        if name.isupper() and isinstance(value, int) and name != "LEFT_OUT_BITS"
    }
    assert {bit.name: bit.word for bit in REGISTER} == constants
    numbers = [bit.number for bit in REGISTER]
    assert numbers == sorted(set(numbers))
    for bit in REGISTER:
        assert bit.word == 1 << bit.number and bit.number < 32
        assert (bit.kind == "left out") == bool(is_left_out(bit.word))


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
