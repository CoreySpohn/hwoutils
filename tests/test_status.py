"""The two kinds of bits in a status word."""

import jax
import numpy as np

from hwoutils.status import NONFINITE, is_left_out, is_unknown


def test_every_bit_has_one_kind_and_words_combine():
    """Bits 16 to 30 are left out, all others unknown, alone and together.

    Fails if a bit has no kind or two, if the sign bit is taken for something left out,
    or if one kind hides the other in a combined word.
    """
    bits = np.arange(32)
    words = np.left_shift(np.uint32(1), bits.astype(np.uint32)).view(np.int32)
    reported = (bits >= 16) & (bits <= 30)
    np.testing.assert_array_equal(jax.jit(is_left_out)(words), reported)
    np.testing.assert_array_equal(jax.jit(is_unknown)(words), ~reported)
    np.testing.assert_array_equal(is_left_out(words | 1 << 20), np.full(32, True))
    np.testing.assert_array_equal(is_unknown(words | 1 << 20), ~reported)
    assert not is_unknown(0) and not is_left_out(0)
    assert is_unknown(NONFINITE) and not is_left_out(NONFINITE)
