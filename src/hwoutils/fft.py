"""Shears and shifts of an image by phase ramps in Fourier space.

They are the steps of ``hwoutils.transforms.rotate_image``. Each works on the lines of
one axis.
"""

import jax.numpy as jnp

# Default padding per side of the shears, as a fraction of the height.
_DEFAULT_PAD_FACTOR = 1.5


def get_pad_info(image, pad_factor):
    """Compute the padding per side of an image.

    Args:
        image: 2D input image (JAX or NumPy array).
        pad_factor: Padding on each side as a fraction of the input height.
            For example, 1.5 adds 150% per side, giving width 4N for even N.

    Returns:
        The number of padded pixels on each side, ``int(pad_factor * N)``.
    """
    return int(pad_factor * image.shape[0])


def _fft_shift_axis(image, shift_pixels, axis):
    """Shift an image that has its padding along one axis, by a real shift."""
    n = image.shape[axis]
    # A shift of many periods would lose its digits in the ramp.
    shift_pixels = shift_pixels - n * jnp.round(shift_pixels / n)
    freqs = jnp.fft.fftfreq(n, dtype=image.real.dtype)
    ramp = jnp.exp(-2j * jnp.pi * freqs * shift_pixels)
    out = jnp.fft.fft(image, axis=axis) * (ramp if axis == 1 else ramp[:, None])
    out = jnp.fft.ifft(out, axis=axis)
    return out if jnp.iscomplexobj(image) else jnp.real(out)


def fft_shear_setup(image, pad_factor=_DEFAULT_PAD_FACTOR):
    """Precompute per-axis Fourier frequencies and center distances for shears.

    Frequencies use native FFT ordering. A horizontal shear pairs column
    frequencies with row distances; a vertical shear uses the converse.

    Args:
        image: 2D input image.
        pad_factor: Padding per side as a fraction of input height. Use the
            same value in the shear calls; zero operates on an already padded
            array without cropping intermediate results.

    Returns:
        Tuple ``(x_freqs, x_dists, y_freqs, y_dists)`` for the shear phase ramps.
    """
    if pad_factor < 0:
        raise ValueError("pad_factor must be nonnegative")
    n_pad = get_pad_info(image, pad_factor)
    ny, nx = (size + 2 * n_pad for size in image.shape)
    dtype = jnp.result_type(image.real.dtype, jnp.float32)
    x_freqs = jnp.fft.fftfreq(nx, dtype=dtype)[None, :]
    x_dists = (jnp.arange(ny, dtype=dtype) - (ny - 1) / 2)[:, None]
    y_freqs = jnp.fft.fftfreq(ny, dtype=dtype)[:, None]
    y_dists = (jnp.arange(nx, dtype=dtype) - (nx - 1) / 2)[None, :]
    return x_freqs, x_dists, y_freqs, y_dists


def fft_shear_x(image, shear_factor, x_freqs, x_dists, pad_factor=_DEFAULT_PAD_FACTOR):
    """Shear an image along the x-axis via a Fourier-domain phase ramp.

    Args:
        image: 2D input image.
        shear_factor: Shear coefficient (e.g. ``tan(theta/2)`` for rotation).
        x_freqs: x frequencies from ``fft_shear_setup``.
        x_dists: Row distances from center from ``fft_shear_setup``.
        pad_factor: Padding fraction per side, matching ``fft_shear_setup``.

    Returns:
        Sheared image, same shape as input. For real input the real part is
        taken after inversion, choosing the cosine interpolant at the even
        grid's Nyquist frequency. Complex input retains its imaginary part.
    """
    n_pad = get_pad_info(image, pad_factor)
    padded = jnp.pad(image, n_pad, mode="constant")
    padded = jnp.fft.fft(padded, axis=1)
    padded = jnp.exp(-2j * jnp.pi * shear_factor * x_freqs * x_dists) * padded
    padded = jnp.fft.ifft(padded, axis=1)
    if not jnp.iscomplexobj(image):
        padded = padded.real
    return padded[n_pad : n_pad + image.shape[0], n_pad : n_pad + image.shape[1]]


def fft_shear_y(image, shear_factor, y_freqs, y_dists, pad_factor=_DEFAULT_PAD_FACTOR):
    """Shear an image along the y-axis via a Fourier-domain phase ramp.

    Args:
        image: 2D input image.
        shear_factor: Shear coefficient (e.g. ``-sin(theta)`` for rotation).
        y_freqs: y frequencies from ``fft_shear_setup``.
        y_dists: Column distances from center from ``fft_shear_setup``.
        pad_factor: Padding fraction per side, matching ``fft_shear_setup``.

    Returns:
        Sheared image, same shape as input. Real input uses the same Nyquist
        cosine convention as ``fft_shear_x``.
    """
    n_pad = get_pad_info(image, pad_factor)
    padded = jnp.pad(image, n_pad, mode="constant")
    padded = jnp.fft.fft(padded, axis=0)
    padded = jnp.exp(-2j * jnp.pi * shear_factor * y_freqs * y_dists) * padded
    padded = jnp.fft.ifft(padded, axis=0)
    if not jnp.iscomplexobj(image):
        padded = padded.real
    return padded[n_pad : n_pad + image.shape[0], n_pad : n_pad + image.shape[1]]
