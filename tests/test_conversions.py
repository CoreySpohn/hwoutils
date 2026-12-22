"""Tests for hwoutils.conversions -- unit conversion functions."""

import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hwoutils import constants as const
from hwoutils import conversions as conv

PLANCK_CONSTANT_SI = 6.62607015e-34  # CODATA Planck constant [J*s]
JANSKY_SI = 1e-26  # Definition of 1 Jy [W*m^-2*Hz^-1]

# =============================================================================
# Flux Conversions
# =============================================================================


class TestFluxConversions:
    """Tests for flux conversion functions."""

    def test_jy_conversion_constants(self):
        assert const.h == PLANCK_CONSTANT_SI
        assert const.Jy == JANSKY_SI

    @pytest.mark.parametrize("flux_jy", [1e-13, 1e-20])
    def test_faint_jy_float32(self, flux_jy):
        wavelength_nm = jnp.asarray(550.0, dtype=jnp.float32)
        flux = jnp.asarray(flux_jy, dtype=jnp.float32)
        expected = np.float64(flux_jy) * JANSKY_SI / (550.0 * PLANCK_CONSTANT_SI)
        actual = conv.jy_to_photons_per_nm_per_m2(flux, wavelength_nm)
        assert actual.dtype == jnp.float32
        assert np.isfinite(actual) and actual > 0
        np.testing.assert_array_max_ulp(np.asarray(actual), np.float32(expected), 4)

        # Use independent photon input so errors in the two directions cannot cancel.
        reverse = conv.photons_per_nm_per_m2_to_jy(
            jnp.asarray(expected, dtype=jnp.float32), wavelength_nm
        )
        assert reverse.dtype == jnp.float32
        assert np.isfinite(reverse) and reverse > 0
        np.testing.assert_array_max_ulp(np.asarray(reverse), np.float32(flux_jy), 4)

    @pytest.mark.parametrize("flux_jy", [1.0, 1e-13])
    def test_jy_wavelength_gradient_float32(self, flux_jy):
        flux = jnp.asarray(flux_jy, dtype=jnp.float32)
        wavelength_nm = jnp.asarray(550.0, dtype=jnp.float32)
        derivative = jax.grad(conv.jy_to_photons_per_nm_per_m2, argnums=1)(
            flux, wavelength_nm
        )
        # Analytic derivative is -value / wavelength.
        value = np.float64(flux_jy) * JANSKY_SI / (550.0 * PLANCK_CONSTANT_SI)
        expected = -value / 550.0
        assert derivative.dtype == jnp.float32
        assert np.isfinite(derivative)
        np.testing.assert_allclose(derivative, expected, rtol=1e-6, atol=0)

    @pytest.mark.parametrize(
        "backend",
        [
            pytest.param(np, id="numpy"),
            pytest.param(
                jnp,
                id="jax",
                marks=pytest.mark.float64_only(
                    reason="Float64 conversion operation order"
                ),
            ),
        ],
    )
    def test_jy_float64_matches_base_operation_order(self, backend):
        # Freeze the operation order of the original conversion formulas.
        flux = backend.asarray(np.logspace(-20, 20, 9))[:, None]
        wavelength_nm = backend.asarray(np.logspace(2, 4, 5))[None, :]
        expected_phot = flux * JANSKY_SI / (wavelength_nm * PLANCK_CONSTANT_SI)
        expected_jy = flux * (wavelength_nm * PLANCK_CONSTANT_SI) / JANSKY_SI
        actual_phot = conv.jy_to_photons_per_nm_per_m2(flux, wavelength_nm)
        actual_jy = conv.photons_per_nm_per_m2_to_jy(flux, wavelength_nm)
        np.testing.assert_array_max_ulp(
            np.asarray(actual_phot), np.asarray(expected_phot), 2
        )
        np.testing.assert_array_max_ulp(
            np.asarray(actual_jy), np.asarray(expected_jy), 2
        )

    def test_jy_to_photons_roundtrip(self):
        """Verify Jy to photons conversion is reversible."""
        wavelength_nm = jnp.array([500.0, 600.0, 700.0])
        flux_jy = jnp.array([[1.0, 1.0, 1.0]])

        flux_phot = conv.jy_to_photons_per_nm_per_m2(flux_jy, wavelength_nm)
        flux_jy_back = conv.photons_per_nm_per_m2_to_jy(flux_phot, wavelength_nm)

        assert jnp.allclose(flux_jy, flux_jy_back, rtol=1e-6)

    def test_jy_to_photons_wavelength_dependence(self):
        """Per-nm flux: longer wavelengths have fewer photons/nm."""
        wavelength_nm = jnp.array([400.0, 800.0])
        flux_jy = jnp.array([[1.0, 1.0]])

        flux_phot = conv.jy_to_photons_per_nm_per_m2(flux_jy, wavelength_nm)

        assert flux_phot[0, 0] > flux_phot[0, 1]

    def test_mag_to_jy_conversion(self):
        """Verify AB magnitude to Jy conversion: 0 mag = 3631 Jy."""
        flux_jy = conv.mag_to_flux_jy(0.0)
        assert jnp.isclose(flux_jy, 3631.0, rtol=1e-3)

    def test_jy_to_photons_consistency(self):
        """Verify Jy -> photons/s/m^2/nm against independent first-principles calc.

        Physics: F_photons = F_nu * Jy * c / (h * lam^2) (per nm).
        """
        FLUX_JY = 3631.0
        WAVELENGTH_NM = 550.0

        flux_phot = conv.jy_to_photons_per_nm_per_m2(FLUX_JY, WAVELENGTH_NM)

        wavelength_m = WAVELENGTH_NM * 1e-9
        energy_per_photon = PLANCK_CONSTANT_SI * const.c / wavelength_m
        c_over_lambda_sq_per_nm = const.c / (wavelength_m**2) * 1e-9
        flux_power_per_nm = FLUX_JY * JANSKY_SI * c_over_lambda_sq_per_nm
        expected = flux_power_per_nm / energy_per_photon

        assert jnp.isclose(flux_phot, expected, rtol=0.01)

    def test_stellar_flux_order_of_magnitude(self):
        """A 0 mag star should produce ~10^7 ph/s/m^2/nm at V-band."""
        flux_phot = conv.jy_to_photons_per_nm_per_m2(3631.0, 550.0)
        assert 1e6 < flux_phot < 1e9

    def test_spectral_binning_wide_vs_narrow(self):
        """Wide bin vs N narrow bins should give consistent total flux."""
        FLUX_JY = 1000.0
        BANDWIDTH = 100.0

        wide = conv.jy_to_photons_per_nm_per_m2(FLUX_JY, 550.0) * BANDWIDTH

        wavelengths = jnp.linspace(505.0, 595.0, 10)
        narrow_fluxes = conv.jy_to_photons_per_nm_per_m2(FLUX_JY, wavelengths)
        narrow = jnp.sum(narrow_fluxes) * (BANDWIDTH / 10)

        assert jnp.abs(narrow - wide) / wide < 0.05


# =============================================================================
# Length Conversions
# =============================================================================


class TestLengthConversions:
    """Tests for length conversion functions."""

    def test_nm_um_roundtrip(self):
        """Verify nm to um conversion is reversible."""
        assert jnp.isclose(conv.um_to_nm(conv.nm_to_um(550.0)), 550.0)

    def test_nm_to_um_value(self):
        """1000 nm = 1 um."""
        assert jnp.isclose(conv.nm_to_um(1000.0), 1.0)


# =============================================================================
# Angular Conversions
# =============================================================================


class TestAngularConversions:
    """Tests for angular conversion functions."""

    def test_arcsec_rad_roundtrip(self):
        """Verify arcsec to rad conversion is reversible."""
        assert jnp.isclose(conv.rad_to_arcsec(conv.arcsec_to_rad(1.0)), 1.0)

    def test_arcsec_to_rad_value(self):
        """1 arcsec = pi / (180 * 3600) rad."""
        expected = jnp.pi / (180.0 * 3600.0)
        assert jnp.isclose(conv.arcsec_to_rad(1.0), expected)

    def test_mas_arcsec_roundtrip(self):
        """Verify mas to arcsec conversion is reversible."""
        assert jnp.isclose(conv.arcsec_to_mas(conv.mas_to_arcsec(100.0)), 100.0)

    def test_lambda_d_arcsec_roundtrip(self):
        """Verify lambda/D to arcsec conversion is reversible."""
        angle_arcsec = conv.lambda_d_to_arcsec(5.0, 600.0, 6.0)
        angle_lod_back = conv.arcsec_to_lambda_d(angle_arcsec, 600.0, 6.0)
        assert jnp.isclose(angle_lod_back, 5.0, rtol=1e-6)

    def test_lambda_d_wavelength_scaling(self):
        """lambda/D angular size must scale linearly with wavelength."""
        lod_blue = conv.lambda_d_to_arcsec(1.0, 500.0, 6.0)
        lod_red = conv.lambda_d_to_arcsec(1.0, 1000.0, 6.0)
        assert jnp.isclose(lod_red / lod_blue, 2.0, rtol=1e-6)


# =============================================================================
# Time Conversions
# =============================================================================


class TestTimeConversions:
    """Tests for time conversion functions."""

    def test_years_days_roundtrip(self):
        """Verify years to days conversion is reversible."""
        t = jnp.array([1.0])
        assert jnp.allclose(conv.days_to_years(conv.years_to_days(t)), t)

    def test_years_to_days_value(self):
        """1 year = 365.25 days."""
        assert jnp.isclose(conv.years_to_days(jnp.array([1.0]))[0], 365.25)


# =============================================================================
# Distance Conversions
# =============================================================================


class TestDistanceConversions:
    """Tests for distance conversion functions."""

    def test_au_arcsec_roundtrip(self):
        """Verify AU to arcsec conversion is reversible."""
        d = jnp.array([1.0])
        assert jnp.allclose(conv.arcsec_to_au(conv.au_to_arcsec(d, 10.0), 10.0), d)

    def test_au_arcsec_at_10pc(self):
        """1 AU at 10 pc = 0.1 arcsec."""
        assert jnp.isclose(conv.au_to_arcsec(jnp.array([1.0]), 10.0)[0], 0.1)


# =============================================================================
# Mass Conversions
# =============================================================================


class TestMassConversions:
    """Tests for mass conversion functions."""

    def test_msun_to_kg(self):
        """1 Msun approximately 1.989e30 kg."""
        assert jnp.isclose(conv.Msun_to_kg(1.0), const.Msun2kg, rtol=1e-3)


# =============================================================================
# AB Magnitude <-> Jansky Conversions
# =============================================================================


def test_ab_mag_zero_point():
    """mag_to_flux_jy(0) equals the astropy-exact AB zero point in Jy."""
    from hwoutils.conversions import AB_ZERO_POINT_JY, mag_to_flux_jy

    assert abs(float(mag_to_flux_jy(0.0)) - AB_ZERO_POINT_JY) < 1e-9
    assert abs(AB_ZERO_POINT_JY - 3630.7805477010028) < 1e-9


# =============================================================================
# Surface Brightness
# =============================================================================


@pytest.mark.float64_only(reason="Exact definitions at rtol=1e-12")
@pytest.mark.parametrize("xp", [np, jnp], ids=["numpy", "jax"])
def test_surface_brightness_definitions(xp):
    """Fails for a wrong power of ten, wavelength or solid angle.

    At 1250 nm, 1 W m^-2 um^-1 is 521193.89874711254 MJy (astropy 7.2.2,
    ``spectral_density``). AB magnitude zero per arcsec^2 is the AB zero point
    per arcsec^2. A photon of 500 nm carries h c / 500 nm.
    """
    wave = xp.asarray(1250.0)
    radiance = xp.asarray(1e-3)
    mjy = conv.w_per_nm_per_m2_per_sr_to_mjy_per_sr(radiance, wave)
    np.testing.assert_allclose(mjy, 521193.89874711254, rtol=1e-12, atol=0)
    jy_per_arcsec2 = mjy * 1e6 / const.rad2arcsec**2
    mag = conv.w_per_nm_per_m2_per_sr_to_ab_mag_per_arcsec2(radiance, wave)
    expected = -2.5 * np.log10(jy_per_arcsec2 / const.AB_ZERO_POINT_JY)
    np.testing.assert_allclose(mag, expected, rtol=1e-12, atol=0)
    back = conv.ab_mag_per_arcsec2_to_w_per_nm_per_m2_per_sr(mag, wave)
    np.testing.assert_allclose(back, radiance, rtol=1e-12, atol=0)
    photons = conv.w_per_nm_per_m2_to_photons_per_nm_per_m2(1.0, xp.asarray(500.0))
    np.testing.assert_allclose(photons, 500e-9 / (const.h * const.c), rtol=1e-12)
    ratio = conv.power_to_photon_ratio_factor(xp.asarray(1000.0), 500.0)
    np.testing.assert_allclose(ratio, 2.0, rtol=1e-12)


def test_logarithms_run_on_numpy_without_jax():
    """Fails if a conversion loads JAX for a host input, or warns at zero."""
    code = """
import sys
import warnings

import numpy as np

warnings.simplefilter("error")
from hwoutils import conversions as conv

flux = np.array([1.0, 0.01, 0.0, -1.0], dtype=np.float32)
delta = conv.contrast_to_delta_mag(flux)
assert delta.dtype == np.float32
np.testing.assert_allclose(delta, [-0.0, 5.0, np.inf, np.nan], rtol=2.4e-7)
assert conv.w_per_nm_per_m2_per_sr_to_ab_mag_per_arcsec2(0.0, 550.0) == np.inf
assert "jax" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True)
