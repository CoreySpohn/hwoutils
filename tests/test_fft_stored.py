"""Stored outputs of the FFT shift and rotation entry points, in both lanes.

The cases are the JAX shifts along each axis (odd, even and rectangular images,
fractional, wrapped, integer and half-period shifts, with and without the
clamp, a complex image), the NumPy shift along each axis, and image rotation
(right angles, residual angles, a nondefault center, wider padding, a complex
image). The values were stored from the implementation before the shifts were
folded into one per-axis primitive, so they pin its output.

Regenerate one lane's values by running this file under that lane with
``HWOUTILS_FFT_REGEN=1``; the other lane's keys stay as they are.
"""

from pathlib import Path

import jax.numpy as jnp
import numpy as np

from hwoutils.fft import fft_shift_1d, fft_shift_x, fft_shift_y
from hwoutils.testing import PeakUlps, stored_reference
from hwoutils.transforms import rotate_image

STORED = Path(__file__).parent / "data" / "fft_stored.npz"
REGEN = "HWOUTILS_FFT_REGEN"
# tol: stored from the same code path, so only an FFT backend change moves it
BOUND = PeakUlps(0)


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
    stored_reference(STORED, precision, values, BOUND, REGEN)
