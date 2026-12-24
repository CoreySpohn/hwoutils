"""Stored outputs of the image turn.

The cases are right angles, residual angles, a nondefault center, a center more than
half a padded period from the middle, wider padding and a complex image. The values
pin the output of an earlier implementation, with one exception:
``rot/16/far_center`` was stored with a shift that is reduced modulo the padded period
before the phase ramp is formed. The unreduced ramp differs by about ``1e-14``
relative and is the less accurate.

Bounds. The Mac values reproduce bit for bit, but the Linux runner differs in the
last bits (its FFT and fused multiply-add), and a zero bound failed nearly every key
there. Each bound is four times the largest Linux difference, measured in ulps of the
stored peak (``hwoutils.testing.ulps(1, peak)``):

- 4.61 peak ulps (``rot/15/center``), so ``PeakUlps(19)``.
- ``rot/16/far_center``: the stored values (from the Mac) differ on Linux by
  3.952e-14, 38.4 peak ulps, because the phase ramp of a shift about three periods
  out amplifies the last-bit differences of the FFT. Four times that is
  ``PeakUlps(155)``.

Regenerate the values by running this file with ``HWOUTILS_FFT_REGEN=1``.
"""

from pathlib import Path

import jax.numpy as jnp
import numpy as np

from hwoutils.testing import PeakUlps, stored_reference
from hwoutils.transforms import rotate_image

STORED = Path(__file__).parent / "data" / "fft_stored.npz"
REGEN = "HWOUTILS_FFT_REGEN"
# tol: algorithm, 4x the largest Linux difference in peak ulps (4.61)
PEAK_ULPS = 19
# tol: algorithm, 4x the Linux difference of rot/16/far_center in peak ulps (38.4)
FAR_CENTER_ULPS = 155


def _bound(key):
    """Return the bound of one key."""
    return PeakUlps(FAR_CENTER_ULPS if key == "rot/16/far_center" else PEAK_ULPS)


def _image(shape, dtype, seed=0, complex_=False):
    rng = np.random.default_rng(seed)
    out = rng.normal(size=shape) + 2.0
    if complex_:
        out = out + 1j * rng.normal(size=shape)
    return jnp.asarray(out, dtype)


def _rotation_cases(dtype):
    out = {}
    for n in (15, 16):
        image = _image((n, n), dtype, seed=n)
        for angle in (0.0, 90.0, 17.3, -133.0, 200.0):
            out[f"rot/{n}/{angle}"] = rotate_image(image, angle)
        out[f"rot/{n}/wide"] = rotate_image(image, 31.0, pad_factor=1.5)
        out[f"rot/{n}/center"] = rotate_image(image, 31.0, center=(5.0, 9.5))
    # A center about 3 padded periods out: the shift is reduced modulo the period.
    out["rot/16/far_center"] = rotate_image(
        _image((16, 16), dtype, seed=16), 31.0, center=(40.0, -30.0)
    )
    image = _image((16, 16), jnp.result_type(dtype, jnp.complex64), 4, complex_=True)
    out["rot/complex"] = rotate_image(image, 23.0)
    return out


def test_rotations_match_stored_values(precision):
    """Fails if any image turn differs from the stored array."""
    values = {k: np.asarray(v) for k, v in _rotation_cases(precision).items()}
    stored_reference(STORED, precision, values, _bound, REGEN)
