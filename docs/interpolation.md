# Interpolation, rebinning, and rotation

Choose the operation according to what the samples mean:

| Operation | Input model | Flux behavior |
| --- | --- | --- |
| `map_coordinates` | Point samples reconstructed with nearest, linear, or Keys cubic interpolation | No pixel integration |
| `ShortRead` | Band-limited samples, filtered once and then read anywhere with a few of them. It states its error | The transpose, `deposit`, keeps the sum of the light to that error |
| `kernels.kaiser_sinc` | Weights of band-limited samples for a read between them: a sinc under a Kaiser window | The weights of one read add to 1 only to the error of the kernel. Divide by their sum for an exact total |
| `correlate_separable` | Image samples weighted by centered row and column kernels | Unit-sum kernels preserve total flux with periodic padding, or with zero padding when the filtered support fits inside the frame |
| `optixstuff.grids.resample` | An optixstuff `Image` read on another `PixelGrid`, also a turned one | Smooth where pixels get smaller. Keeps the sum where they get larger or are turned |
| `resample_flux` | Surface brightness sampled at target pixel centers, then scaled by target area | For smaller pixels only. It does not keep the sum where they get larger or are turned |
| `optixstuff.grids.integrate_footprints` | Piecewise-constant density on an optixstuff `PixelGrid`; it lives in optixstuff | Sums covered source flux within each target cell |
| `rotate_image` | Periodic Fourier interpolation on a zero-padded grid | Finite-grid, Nyquist, and cropping errors require convergence checks |

`map_coordinates` is in `hwoutils.map_coordinates`. `resample_flux`, `rotate_image` and
`shift_image` are in `hwoutils.transforms`. `ShortRead`, `correlate_separable` and `kernels`
are importable from `hwoutils`. The two `optixstuff` rows belong to the separate package
optixstuff, which no extra of hwoutils installs.

## Reads between band-limited samples

An image behind a pupil has no detail finer than a wavelength over the diameter. Samples
closer than half of that hold everything, and `ShortRead` gives the value at any place
between them:

```python
import jax.numpy as jnp
from hwoutils import ShortRead

samples = jnp.ones((69, 69))
x, y = 33.5, 34.25

read = ShortRead(cycles=0.375, count=69)  # samples 0.375 of the finest wave apart
table = read.filtered(samples)  # (..., y, x), once
values = read.at(table, x, y)  # places in samples from the first one
read.error  # 4e-5: the worst wave, anywhere between the margins
```

`cycles` is the highest frequency of the samples, in cycles per sample. For an image
behind a pupil it is the sample spacing divided by the wavelength over the diameter, so
samples 0.375 of lambda/D apart have `cycles=0.375`.

A read weighs `points` by `points` samples, 10 by 10 by default, and is right to
`read.error`. A sinc under a window needs
26 by 26 for that. `read.deposit(light, x, y)` puts light at any places onto the samples:
it is the exact transpose, so an optic that knows the images of the samples gives the
image of that light.

The first and last `margin` samples of each axis, 7 by default, only serve the reads
further in. The places between them are the room. A place outside of this room is read
as zero, and `read.holds(x, y)` tells it from a dark one.
Finer detail than `cycles` is read wrongly without a sign.

`ShortRead` raises `ValueError` for `cycles` outside 0 to 0.5 (both excluded), an odd
`points`, a `margin` below `points / 2`, and a `count` of `2 * margin` or fewer.

## Keys cubic interpolation

For `order=3`, `map_coordinates` uses the four-tap Keys cubic convolution
kernel with a=-0.5 (Catmull-Rom), without a spline prefilter. It reproduces
samples at integer coordinates, including boundary pixels, and reproduces
constant, linear, and quadratic fields where the stencil is wholly inside
the input. The four weights are computed from the fractional coordinate's
square and cube and combined over the tensor-product stencil.

The weights sum to one at each target point. This is a condition for
reproducing constants, not for conserving the sum across a different target
grid. In particular, integer-ratio downsampling is not generally conservative:
a 3x center-sampling reduction can miss a single-pixel source entirely or
multiply its flux by nine. Smooth, adequately sampled PSFs usually have much
smaller errors, but their photometry must be checked for the chosen sampling.

Boundary modes are `constant`, `nearest`, `wrap`, `mirror`, and `reflect`.
Orders 0, 1, and 3 exist. Any other order or mode raises `NotImplementedError`.
`constant` substitutes `cval` for individual out-of-bounds stencil samples.
Coordinates are real and retain fractional values even for integer input.
Integer results are rounded back to the input dtype; cast the input to float
when fractional outputs are required. Complex samples are supported with real
coordinates. Floating and complex outputs retain the input dtype.

A NaN or infinite sample reaches every place whose stencil holds it, also where its
weight is zero, as at a neighboring sample. Fill bad pixels before the read.

Cubic interpolation has negative lobes. Clipping negative values changes the
integral and should be an explicit downstream decision.

## Smooth resampling versus pixel integration

Use `optixstuff.grids.resample` for the light of an image. For smaller pixels
`resample_flux` gives the same numbers. For pixels 1.5 times as large it does
not: a Gaussian with a sigma of 2 pixels differs by 3 percent of its peak. One
with a full width at half maximum of 2 pixels differs by half of its peak, and
its sum is 13 percent too large.

`resample_flux` centers both grids geometrically and performs inverse affine
mapping for scaling and rotation. Its output equals interpolation of the
source pixel values multiplied by `(pixscale_tgt / pixscale_src)**2`.
This is algebraically equivalent to conversion to surface brightness before
interpolation and back afterward. Neither formulation integrates the target
pixel footprint or suppresses aliasing automatically.

Use this operation when a smooth reconstructed image is needed, such as
aperture-boundary oversampling. Check convergence of the aperture measurement;
conserving a global sum alone does not establish correct local photometry.

## Fourier rotation

`rotate_image(image, rotation_deg, *, pad_factor=0.5, center=None)` rotates
counter-clockwise when displayed with `origin="lower"`. The default center is
`((N-1)/2, (N-1)/2)`. FITS optical centers can differ, so pass `center=(row, column)`
explicitly when rotating around the optical axis. An image that is not square raises
`ValueError`.

The implementation applies right-angle array turns followed by three shears
with native FFT frequency ordering. Horizontal shears pair column frequencies
with row distances, and vertical shears pair row frequencies with column
distances. All shears share one padded image and only the final result is cropped.

For real input, each shear retains the real part of its inverse transform.
On even FFT grids this uses the real cosine interpolant of the Nyquist mode;
fractional shifts can attenuate that mode. Complex input retains both parts.
No clipping or flux renormalization is applied. This choice is explicitly tested
with an alternating-pixel pattern and is not a promise of exact unitarity.

`pad_factor` is the padding **per side** divided by the input width. The default
0.5 produces width 2N for even images and 2N-1 for odd images; 1.5 gives 4N or
4N-1. Larger padding remains available for precision wings and edge content.
A geometric buffer suppresses wrap-around but does not guarantee zero error
from finite periodic interpolation. Compare increasing padding for the science
measurement of interest. The shear helpers of `hwoutils.fft` (`fft_shear_setup`,
`fft_shear_x`, `fft_shear_y`) default to `pad_factor=1.5`.

The residual shear path executes even at zero angle, preserving the local angle
derivative at multiples of 90 degrees. Identity outputs therefore agree to FFT
roundoff rather than necessarily bitwise. At decomposition boundaries, finite
sampled images can differ between the two shear factorizations. JAX derivatives
are local to the chosen factorization. Rebinning similarly has piecewise scale
derivatives at pixel boundaries; JAX compatibility does not imply global smoothness.
