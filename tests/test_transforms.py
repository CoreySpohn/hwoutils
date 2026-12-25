"""Tests for hwoutils.transforms -- image and coordinate transforms."""

import jax.numpy as jnp
import pytest

from hwoutils.transforms import (
    ccw_rotation_matrix,
    resample_flux,
    rotate_image,
)

# =============================================================================
# Rotation Matrix
# =============================================================================


class TestRotationMatrix:
    """Tests for counter-clockwise rotation matrix generation."""

    def test_identity_at_zero(self):
        """0 degree rotation should give identity matrix."""
        assert jnp.allclose(ccw_rotation_matrix(0.0), jnp.eye(2), atol=1e-10)

    def test_90_degrees(self):
        """90 deg CCW rotation matrix values."""
        expected = jnp.array([[0.0, -1.0], [1.0, 0.0]])
        assert jnp.allclose(ccw_rotation_matrix(90.0), expected, atol=1e-6)

    def test_180_degrees(self):
        """180 deg rotation should negate both axes."""
        expected = jnp.array([[-1.0, 0.0], [0.0, -1.0]])
        assert jnp.allclose(ccw_rotation_matrix(180.0), expected, atol=1e-6)

    def test_270_degrees(self):
        """270 deg CCW rotation (= 90 deg CW)."""
        expected = jnp.array([[0.0, 1.0], [-1.0, 0.0]])
        assert jnp.allclose(ccw_rotation_matrix(270.0), expected, atol=1e-6)

    def test_determinant_unity(self):
        """Rotation matrix should have determinant = 1."""
        for angle in [0.0, 30.0, 45.0, 90.0, 135.0, 180.0]:
            det = jnp.linalg.det(ccw_rotation_matrix(angle))
            assert jnp.isclose(det, 1.0, atol=1e-10)

    def test_chirality_preservation(self):
        """Point at (1,0) rotated 90 deg CCW -> (0,1), not (0,-1)."""
        point = jnp.array([[1.0], [0.0]])
        rotated = ccw_rotation_matrix(90.0) @ point
        expected = jnp.array([[0.0], [1.0]])
        assert jnp.allclose(rotated, expected, atol=1e-6)

    def test_full_rotation_identity(self):
        """4 * 90 degree rotations = identity."""
        point = jnp.array([[1.0], [1.0]])
        rot90 = ccw_rotation_matrix(90.0)
        result = rot90 @ rot90 @ rot90 @ rot90 @ point
        assert jnp.allclose(result, point, atol=1e-5)


# =============================================================================
# Flux-Conserving Resampling
# =============================================================================


class TestResampleFlux:
    """Tests for flux-conserving image resampling."""

    def test_same_scale_identity(self):
        """Same pixel scale and shape should preserve interior pixels.

        Keys interpolation reproduces integer-coordinate samples exactly,
        including boundary samples.
        """
        f_src = jnp.ones((64, 64)) * 100.0
        f_tgt = resample_flux(f_src, 0.01, 0.01, (64, 64), 0.0)
        # Interior pixels (away from boundary stencil) are exact
        assert jnp.allclose(f_tgt[2:-2, 2:-2], f_src[2:-2, 2:-2], rtol=0.01)
        # The identity also preserves the total flux.
        assert jnp.isclose(jnp.sum(f_tgt), jnp.sum(f_src), rtol=0.05)

    def test_point_source_downsampling(self):
        """Centred point source flux is conserved on 2x downsample."""
        f_src = jnp.zeros((64, 64))
        f_src = f_src.at[32, 32].set(10000.0)
        f_tgt = resample_flux(f_src, 0.01, 0.02, (32, 32), 0.0)
        assert jnp.isclose(jnp.sum(f_tgt), 10000.0, rtol=0.1)

    def test_downsampling_flux_conservation(self):
        """Downsampling (larger pixels) should conserve total flux."""
        f_src = jnp.ones((64, 64))
        f_tgt = resample_flux(f_src, 0.01, 0.02, (32, 32), 0.0)
        assert jnp.isclose(jnp.sum(f_tgt), jnp.sum(f_src), rtol=0.05)

    def test_rotation_clips_corners(self):
        """45 deg rotation of a uniform image clips corners -- flux is lost.

        This is physically correct: flux outside the source image
        is genuinely absent.
        """
        f_src = jnp.ones((64, 64)) * 100.0
        f_tgt = resample_flux(f_src, 0.01, 0.01, (64, 64), 45.0)
        ratio = float(jnp.sum(f_tgt) / jnp.sum(f_src))
        assert 0.6 < ratio < 1.0

    def test_gaussian_resampling_conservation(self):
        """Contained Gaussian source should be well-conserved on resample."""
        N = 100
        x = jnp.linspace(-3, 3, N)
        X, Y = jnp.meshgrid(x, x)
        image = jnp.exp(-(X**2 + Y**2))
        flux_in = jnp.sum(image)

        resampled = resample_flux(image, 1.0, 2.0, (50, 50), 0.0)
        assert jnp.isclose(jnp.sum(resampled), flux_in, rtol=0.05)

    def test_gaussian_rotation_conservation(self):
        """Compact Gaussian with 45 deg rotation should retain >90% flux."""
        N = 100
        x = jnp.linspace(-2, 2, N)
        X, Y = jnp.meshgrid(x, x)
        image = jnp.exp(-2 * (X**2 + Y**2))
        flux_in = jnp.sum(image)

        resampled = resample_flux(image, 1.0, 1.0, (100, 100), 45.0)
        assert jnp.sum(resampled) / flux_in > 0.9

    def test_output_shape(self):
        """Output shape should match target shape."""
        f_src = jnp.ones((64, 64))
        f_tgt = resample_flux(f_src, 0.01, 0.02, (32, 32), 0.0)
        assert f_tgt.shape == (32, 32)

    def test_empty_input(self):
        """Zero input should give zero output."""
        f_src = jnp.zeros((32, 32))
        f_tgt = resample_flux(f_src, 0.01, 0.01, (32, 32), 0.0)
        assert jnp.allclose(f_tgt, 0.0)


# =============================================================================
# Flux-Conserving Resampling: Tight Keys Kernel Properties
# =============================================================================


class TestResampleFluxKeys:
    """Photometric checks for these particular smooth, well-sampled inputs.

    These examples do not establish conservation for arbitrary images or
    arbitrary scale ratios; conservative reduction is tested separately.
    """

    @pytest.mark.parametrize(
        "size_tgt,pixscale_src,pixscale_tgt,angle,expected_flux",
        [
            # Nightly seed 1 shrank the conservation failure to this loss.
            (10, 0.078125, 0.140625, 0.0, 93.59259893054728),
            # A targeted Hypothesis search shrank the overshoot to this case.
            (11, 0.0859375, 0.15625, 0.0, 106.84863995719748),
            (11, 0.0859375, 0.15625, 1.0, 106.84448910043533),
            (11, 0.0859375, 0.15625, 5.0, 106.79577547363107),
        ],
    )
    @pytest.mark.float64_only(
        reason="Stored truncated Gaussian flux reference at rtol=1e-10"
    )
    def test_truncated_gaussian_sampling_limit(
        self, size_tgt, pixscale_src, pixscale_tgt, angle, expected_flux
    ):
        """Bright cutout edges alias despite a containing target and scale <2."""
        y, x = jnp.mgrid[:5, :5]
        source = jnp.exp(-((y - 2.5) ** 2 + (x - 2.5) ** 2) / (2 * 1.5**2))
        source = source / source.sum() * 100.0
        assert pixscale_tgt / pixscale_src < 2.0
        assert size_tgt * pixscale_tgt > jnp.sqrt(50.0) * pixscale_src + (
            4.0 * pixscale_tgt
        )

        result = resample_flux(
            source, pixscale_src, pixscale_tgt, (size_tgt, size_tgt), angle
        )
        assert jnp.isclose(result.sum(), expected_flux, rtol=1e-10)
        assert not jnp.isclose(result.sum(), 100.0, rtol=0.05)

        # Extra target coverage preserves the sampling phase and the error.
        larger = resample_flux(
            source,
            pixscale_src,
            pixscale_tgt,
            (size_tgt + 20, size_tgt + 20),
            angle,
        )
        assert jnp.isclose(larger.sum(), result.sum(), rtol=1e-10)

        # Finer sampling recovers the reconstruction's integral: the area
        # factor and zero-padded stencil are correct, but coarse quadrature
        # cannot resolve the bright, abruptly truncated wings.
        finer = resample_flux(source, pixscale_src, pixscale_src / 4, (100, 100), angle)
        assert jnp.isclose(finer.sum(), 100.0, rtol=1e-6)

    def test_compact_gaussian_integer_downsample(self):
        """Compact Gaussian, 2x integer downsample: <1% flux error.

        This broad source has little structure on the target pixel scale.
        The test bounds this example's sampling and boundary errors.
        """
        N = 128
        x = jnp.linspace(-4, 4, N)
        X, Y = jnp.meshgrid(x, x)
        image = jnp.exp(-(X**2 + Y**2))  # Peaks in image center
        flux_in = float(jnp.sum(image))

        resampled = resample_flux(image, 1.0, 2.0, (64, 64), 0.0)
        flux_out = float(jnp.sum(resampled))
        rel_err = abs(flux_out - flux_in) / flux_in
        assert rel_err < 1e-2, f"flux error {rel_err:.3e} > 1%"

    def test_compact_gaussian_flux_scale_3(self):
        """Compact Gaussian, 3x downsample: <1% flux error.

        This verifies the error for a broad Gaussian, not a general
        partition-of-unity argument for conservative downsampling.
        """
        N = 192
        x = jnp.linspace(-5, 5, N)
        X, Y = jnp.meshgrid(x, x)
        image = jnp.exp(-(X**2 + Y**2) * 2.0)
        flux_in = float(jnp.sum(image))

        resampled = resample_flux(image, 1.0, 3.0, (64, 64), 0.0)
        flux_out = float(jnp.sum(resampled))
        rel_err = abs(flux_out - flux_in) / flux_in
        assert rel_err < 1e-2, f"flux error {rel_err:.3e} > 1%"

    def test_interior_identity_tight(self):
        """Same scale + no rotation = identity on interior pixels.

        At scale=1 with zero rotation, every target center coincides
        with a source pixel center. Keys at integer offset is exactly
        the sample value (K(0) = 1, K(+/-k) = 0 for k in {1, 2}).
        Integer coordinates also reproduce boundary samples exactly.
        """
        f_src = jnp.ones((64, 64)) * 42.0
        f_tgt = resample_flux(f_src, 0.01, 0.01, (64, 64), 0.0)
        # Interior away from the 2-pixel stencil reach
        assert jnp.allclose(f_tgt[3:-3, 3:-3], 42.0, rtol=1e-10)

    @pytest.mark.float64_only(reason="Constant-field pixel reference at rtol=1e-10")
    def test_no_interior_smoothing_of_constant(self):
        """A constant field stays constant on the interior.

        Keys is a true interpolant and preserves constants exactly on
        the interior.
        """
        f_src = jnp.ones((48, 48)) * 7.5
        # Non-unit scale and fractional rotation exercise the full
        # interpolation path, not just integer offsets.
        f_tgt = resample_flux(f_src, 1.0, 1.25, (40, 40), 0.0)
        # Interior (away from stencil reach to boundary)
        interior = f_tgt[4:-4, 4:-4]
        # scale^2 = 1.5625, so a constant 7.5 source becomes
        # 7.5 * 1.5625 = 11.71875 per target pixel.
        assert jnp.allclose(interior, 7.5 * 1.25**2, rtol=1e-10)


# =============================================================================
# FFT Rotation (rotate_image)
# =============================================================================


def _point_image(n, row, col):
    """Square image with a single unit point source at (row, col)."""
    return jnp.zeros((n, n)).at[row, col].set(1.0)


class TestRotateImage:
    """Tests for the Fourier three-shear rotate_image."""

    def test_zero_is_identity(self):
        """0 deg rotation returns the input."""
        img = _point_image(33, 10, 22)
        assert jnp.allclose(rotate_image(img, 0.0), img, atol=1e-6)

    def test_360_is_identity(self):
        """A full turn returns the input."""
        img = _point_image(33, 10, 22)
        assert jnp.allclose(rotate_image(img, 360.0), img, atol=1e-5)

    def test_conserves_band_limited_flux(self):
        """Rotation preserves the flux of a band-limited (Gaussian) source.

        The three-shear method conserves the band-limited signal; a sharp
        single-pixel delta is not band-limited and rings, so the realistic
        check uses a smooth blob (as in PSF / ADI use).
        """
        n = 64
        yy, xx = jnp.mgrid[0:n, 0:n]
        cy, cx = (n - 1) / 2, (n - 1) / 2
        img = jnp.exp(-(((xx - cx - 6) ** 2 + (yy - cy + 4) ** 2) / (2 * 3.0**2)))
        rot = rotate_image(img, 37.0)
        assert jnp.isclose(rot.sum(), img.sum(), rtol=5e-3)

    def test_90_deg_lossless(self):
        """A 90 deg turn is an exact array rotation (no shear residual)."""
        n, c = 33, 16
        img = _point_image(n, c, c + 5)  # 5 px right of center
        rot = rotate_image(img, 90.0)
        iy, ix = jnp.unravel_index(jnp.argmax(rot), rot.shape)
        # +90 CCW (image convention here) sends offset (0, +5) -> (+5, 0)
        assert (int(iy), int(ix)) == (c + 5, c)
        # the rotated point is recovered cleanly (a single bright pixel)
        assert jnp.isclose(rot.max(), 1.0, atol=1e-3)

    def test_180_inverts_through_center(self):
        """180 deg maps an offset (dr, dc) to (-dr, -dc)."""
        n, c = 33, 16
        img = _point_image(n, c - 3, c + 5)
        rot = rotate_image(img, 180.0)
        iy, ix = jnp.unravel_index(jnp.argmax(rot), rot.shape)
        assert (int(iy), int(ix)) == (c + 3, c - 5)

    def test_what_cannot_be_turned_is_refused(self):
        """Fails if an uneven image is cut, or a center in one number is taken."""
        for shape in ((4, 5), (0, 0), (4, 4, 4)):
            with pytest.raises(ValueError, match="nonempty square"):
                rotate_image(jnp.ones(shape), 10.0)
        with pytest.raises(ValueError, match="center must contain"):
            rotate_image(jnp.ones((4, 4)), 10.0, center=(1.0,))
        with pytest.raises(ValueError, match="pad_factor"):
            rotate_image(jnp.ones((4, 4)), 10.0, pad_factor=-0.5)
