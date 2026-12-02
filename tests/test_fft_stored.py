"""Stored outputs of the FFT shift and rotation entry points, in both lanes.

The cases are the JAX shifts along each axis (odd, even and rectangular images,
fractional, wrapped, integer and half-period shifts, with and without the
clamp, a complex image), the NumPy shift along each axis, and image rotation
(right angles, residual angles, a nondefault center, a center more than half a
padded period from the middle, wider padding, a complex image). The values were
stored from the implementation before the shifts were folded into one per-axis
primitive, so they pin its output, with one exception: ``rot/16/far_center`` was
stored from the folded primitive, which reduces a shift modulo the padded period
before forming the phase ramp. The earlier unreduced ramp differs by about
``1e-5`` relative in float32 and ``1e-14`` in float64 and is the less accurate.

Bounds. The Mac values reproduce bit for bit, but the Linux runner differs in the
last bits (its FFT and fused multiply-add), and a zero bound failed all 97 keys of
both lanes there. Each bound is four times the largest Linux difference, measured
in ulps of the stored peak (``hwoutils.testing.ulps(1, peak)``):

- float64: 4.61 peak ulps (``rot/15/center``), so ``PeakUlps(19)``.
- float32: 5.06 peak ulps (``rot/15/0.0``), so ``PeakUlps(21)``. The NumPy shifts
  keep float64 storage in this lane and differed by 1.7e-9 of the peak, so they
  take ``PeakRtol(7e-9)``.
- ``rot/16/far_center`` in float64: the stored values (from the Mac) differ on
  Linux by 3.952e-14, 38.4 peak ulps, because the phase ramp of a shift about
  three periods out amplifies the last-bit differences of the FFT. Four times
  that is ``PeakUlps(155)``. Its float32 key stayed within the lane bound.
- The ``even/wrap`` keys shift the image out of the frame, so the stored array is
  roundoff (peak 3e-6 in float32, 5e-15 in float64) and a bound set by that peak
  would mean nothing. They take ulps of the input scale instead (``InputUlps``):
  the Linux maximum was 1.0 (float32) and 1.5 (float64) ulps of 4, so
  ``InputUlps(4)`` and ``InputUlps(6)``.

Regenerate one lane's values by running this file under that lane with
``HWOUTILS_FFT_REGEN=1``; the other lane's keys stay as they are.
"""

from pathlib import Path

import jax.numpy as jnp
import numpy as np

from hwoutils.fft import fft_shift_1d, fft_shift_x, fft_shift_y
from hwoutils.testing import PeakRtol, PeakUlps, stored_reference, ulps
from hwoutils.transforms import rotate_image

STORED = Path(__file__).parent / "data" / "fft_stored.npz"
REGEN = "HWOUTILS_FFT_REGEN"
INPUT_SCALE = 4.0  # image values lie in about [-2, 4]
# tol: algorithm, 4x the largest Linux difference in peak ulps (4.61, 5.06)
PEAK_ULPS = {"float64": 19, "float32": 21}
# tol: algorithm, 4x the Linux difference of rot/16/far_center in peak ulps (38.4)
FAR_CENTER_ULPS = {"float64": 155, "float32": PEAK_ULPS["float32"]}
# tol: algorithm, 4x the largest Linux difference in input-scale ulps (1.5, 1.0)
INPUT_ULPS = {"float64": 6, "float32": 4}
# tol: algorithm, 4x the largest Linux relative difference (1.7e-9), NumPy keys
NUMPY_RTOL = {"float64": None, "float32": 7e-9}


class InputUlps:
    """Allow ``n`` rounding operations at the scale of the input image.

    For a key whose exact value is zero (a shift out of the frame) the stored
    array is roundoff, so only the input magnitude sets the error.
    """

    def __init__(self, n):
        self.n = n

    def __call__(self, peak):
        return float(ulps(self.n, peak.dtype.type(INPUT_SCALE)))


def _bounds(lane):
    """Return the per-key bound of a lane."""

    def bound(key):
        if "even/wrap" in key:
            return InputUlps(INPUT_ULPS[lane])
        if key.startswith("np/") and NUMPY_RTOL[lane] is not None:
            return PeakRtol(NUMPY_RTOL[lane])
        if key == "rot/16/far_center":
            return PeakUlps(FAR_CENTER_ULPS[lane])
        return PeakUlps(PEAK_ULPS[lane])

    return bound


def _image(shape, dtype, seed=0, complex_=False):
    rng = np.random.default_rng(seed)
    out = rng.normal(size=shape) + 2.0
    if complex_:
        out = out + 1j * rng.normal(size=shape)
    return jnp.asarray(out, dtype)


def _shift_cases(dtype):
    out = {}
    for name, shape in (("odd", (17, 17)), ("even", (16, 16)), ("rect", (12, 20))):
        image = _image(shape, dtype, seed=len(name))
        for tag, shift in (
            ("frac", 0.37),
            ("neg", -2.6),
            ("half", 0.5),
            ("wrap", 1.0e3),
            ("int", 5),
            ("i32", np.int32(-7)),
        ):
            for clamp in (True, False):
                suffix = "clamp" if clamp else "free"
                out[f"x/{name}/{tag}/{suffix}"] = fft_shift_x(image, shift, clamp)
                out[f"y/{name}/{tag}/{suffix}"] = fft_shift_y(image, shift, clamp)
    complex_dtype = jnp.result_type(dtype, jnp.complex64)
    image = _image((14, 18), complex_dtype, seed=9, complex_=True)
    out["x/complex"] = fft_shift_x(image, 0.41, clamp=False)
    out["y/complex"] = fft_shift_y(image, -0.41, clamp=False)
    return out


def _numpy_cases(dtype):
    out = {}
    for name, shape in (("odd", (17, 17)), ("rect", (12, 20))):
        image = np.asarray(_image(shape, dtype, seed=3))
        for axis in (0, 1):
            out[f"np/{name}/{axis}"] = fft_shift_1d(image, 0.37, axis)
            out[f"np/{name}/{axis}/neg"] = fft_shift_1d(image, -2.6, axis)
    return out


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


def test_fft_outputs_match_stored_values(precision):
    """Fails if any shift or rotation output differs from the stored array."""
    values = {
        **_shift_cases(precision),
        **_numpy_cases(precision),
        **_rotation_cases(precision),
    }
    values = {key: np.asarray(value) for key, value in values.items()}
    stored_reference(
        STORED, precision, values, _bounds(np.dtype(precision).name), REGEN
    )
