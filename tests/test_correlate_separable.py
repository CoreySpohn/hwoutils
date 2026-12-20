"""Checks for separable cross-correlation and its image adjoint."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.signal import correlate2d

import hwoutils
from hwoutils.testing import ulps


def test_matches_scipy(precision):
    rng = np.random.default_rng(42)
    image, ky, kx = (rng.normal(size=s).astype(precision) for s in [(7, 8), 3, 5])
    taps = np.outer(ky, kx)
    expected = correlate2d(image, taps, mode="same", boundary="fill")
    scale = correlate2d(abs(image), abs(taps), mode="same", boundary="fill")
    actual = hwoutils.correlate_separable(image, ky, kx)
    assert actual.dtype == precision
    # Two summation orders differ by rounding of the sum of absolute terms.
    rtol = 1e-13 if precision.itemsize == 8 else 1e-5
    assert np.all(abs(actual - expected) <= rtol * scale)


def _correlation_matrix(shape, ky, kx, mode):
    ny, nx = shape
    indices = np.arange(ny * nx).reshape(shape)
    radii = len(ky) // 2, len(kx) // 2
    kwargs = {"constant_values": -1} if mode == "constant" else {}
    padded = np.pad(indices, [(r, r) for r in radii], mode=mode, **kwargs)
    weights = np.outer(ky, kx)
    matrix = np.zeros((indices.size, indices.size))
    for y, x in np.ndindex(shape):
        window = padded[y : y + len(ky), x : x + len(kx)]
        valid = window >= 0
        np.add.at(matrix[indices[y, x]], window[valid], weights[valid])
    return matrix


@pytest.mark.parametrize("mode", ["constant", "edge", "reflect", "wrap"])
def test_dense_operator_and_adjoint(mode, precision):
    image = np.random.default_rng(23).normal(size=(3, 4)).astype(precision)
    ky = np.array([2, -1, 3], dtype=precision)
    kx = np.array([-1, 1, 4, 2, 1], dtype=precision)
    matrix = _correlation_matrix(image.shape, ky, kx, mode)
    expected = matrix @ image.ravel()
    actual = hwoutils.correlate_separable(image, ky, kx, mode=mode)
    np.testing.assert_allclose(
        actual,
        expected.reshape(image.shape),
        rtol=1e-13 if precision.itemsize == 8 else 1e-5,
        atol=0,
    )

    def sum_squares(source):
        return jnp.square(hwoutils.correlate_separable(source, ky, kx, mode=mode)).sum()

    np.testing.assert_allclose(
        jax.grad(sum_squares)(image).ravel(),
        2 * matrix.T @ expected,
        rtol=1e-12 if precision.itemsize == 8 else 1e-5,
        atol=0,
    )


def test_charge_conservation(precision):
    core = np.random.default_rng(17).uniform(size=(7, 8)).astype(precision)
    image = np.pad(core, ((1, 1), (2, 2)))
    ky = np.array([0.1, 0.7, 0.2], dtype=precision)
    kx = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=precision)
    result = hwoutils.correlate_separable(image, ky, kx)
    np.testing.assert_array_max_ulp(np.asarray(result).sum(), image.sum(), maxulp=3)


def test_stationary_filter_preserves_band_limit(precision):
    n = 32
    y, x = np.mgrid[:n, :n]
    image = (2 + np.cos(2 * np.pi * (9 * x + 7 * y) / n)).astype(precision)
    result = hwoutils.correlate_separable(
        image, [0.25, 0.5, 0.25], [0.1, 0.7, 0.2], mode="wrap"
    )
    power = abs(np.fft.fft2(np.asarray(result))) ** 2
    freq = np.fft.fftfreq(n)
    outside = np.hypot(freq[:, None], freq[None, :]) > 0.38
    assert power[outside].sum() / power.sum() < np.finfo(precision).eps ** 2


def test_impulse_samples_taps_in_input_offset_order(precision):
    image = np.zeros((7, 9), dtype=precision)
    image[3, 4] = 1
    ky, kx = [1, 3, 2], [4, -2, 3, 1, -1]
    result = hwoutils.correlate_separable(image, ky, kx)
    # At output (3 - dy, 4 - dx), the impulse is at input offset (dy, dx).
    expected = np.zeros_like(image)
    dy = np.arange(-1, 2)
    dx = np.arange(-2, 3)
    expected[np.ix_(3 - dy, 4 - dx)] = np.outer(ky, kx)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("dtype", [jnp.float16, jnp.bfloat16, jnp.float32])
def test_identity_and_single_tap_scaling(dtype, precision):
    image = jnp.asarray([[-0.0, 1.25], [-2.5, 0.5]], dtype=dtype)
    unit = jnp.ones(1, dtype=precision)
    result = hwoutils.correlate_separable(image, unit, unit)
    assert result.dtype == image.dtype
    assert np.asarray(result).tobytes() == np.asarray(image).tobytes()
    scaled = hwoutils.correlate_separable(image, 2 * unit, -3 * unit)
    np.testing.assert_array_equal(scaled, -6 * image)


def test_centered_identity_taps(precision):
    image = np.random.default_rng(42).normal(size=(6, 7)).astype(precision)
    result = hwoutils.correlate_separable(image, [0, 1, 0], [0, 0, 1, 0, 0])
    assert np.asarray(result).tobytes() == image.tobytes()


def test_jit_and_vmap(precision):
    rng = np.random.default_rng(42)
    images, ky, kx = (rng.normal(size=s).astype(precision) for s in [(3, 8, 7), 5, 3])
    correlate = hwoutils.correlate_separable
    eager = correlate(images[0], ky, kx)
    np.testing.assert_array_equal(jax.jit(correlate)(images[0], ky, kx), eager)
    batched = jax.vmap(correlate, in_axes=(0, None, None))(images, ky, kx)
    np.testing.assert_array_equal(
        batched, np.stack([correlate(im, ky, kx) for im in images])
    )


@pytest.mark.parametrize(
    ("shape", "ky", "kx", "mode", "match"),
    [
        ((3,), [1], [1], "edge", "image"),
        ((1, 2, 3), [1], [1], "edge", "image"),
        ((2, 3), [[1]], [1], "edge", "kernel_y"),
        ((2, 3), [1], 1, "edge", "kernel_x"),
        ((2, 3), [], [1], "edge", "kernel_y"),
        ((2, 3), [1, 1], [1], "edge", "kernel_y"),
        ((2, 3), [1], [1, 1], "edge", "kernel_x"),
        ((2, 3), [1], [1], "symmetric", "mode"),
    ],
)
def test_invalid_arguments(shape, ky, kx, mode, match, precision):
    with pytest.raises(ValueError, match=match):
        hwoutils.correlate_separable(np.ones(shape, dtype=precision), ky, kx, mode=mode)


@pytest.mark.parametrize("dtype", [np.int32, np.bool_])
def test_non_floating_image_is_refused(dtype):
    """A float kernel cast to an integer image would truncate to zero."""
    with pytest.raises(ValueError, match="floating-point"):
        hwoutils.correlate_separable(np.ones((3, 4), dtype=dtype), [0.5], [0.5])


def test_filter_edges(precision):
    """Fails if symmetric Gaussian taps see zero padding instead of reflection.

    Compare to the two source valid convolutions, allowing six roundings per
    three-term pass at the ramp peak.
    """
    ramp = np.arange(12, dtype=precision).reshape(3, 4)
    kernel = np.array([1, 2, 1], dtype=precision) / 4
    expected = ramp
    for axis in (1, 0):
        expected = np.apply_along_axis(
            lambda row: np.convolve(
                np.pad(row, 1, mode="reflect"), kernel, mode="valid"
            ),
            axis,
            expected,
        )
    actual = hwoutils.correlate_separable(ramp, kernel, kernel, mode="reflect")
    np.testing.assert_allclose(
        actual, expected, rtol=0, atol=float(ulps(12, ramp.max()))
    )
