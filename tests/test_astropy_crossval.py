"""Cross-validation tests against astropy to guarantee machine-precision correctness."""

import numpy as np
from astropy import constants as astropy_const
from astropy import units as u

from hwoutils import constants as hwo_const
from hwoutils import conversions as hwo_conv

# =============================================================================
# Constants Validation
# =============================================================================


class TestConstantsValidation:
    """Ensure hardcoded constants match astropy's SI values to extreme precision."""

    def test_speed_of_light(self):
        """Verify c is exact in SI."""
        np.testing.assert_allclose(hwo_const.c, astropy_const.c.value, rtol=1e-12)

    def test_planck_constant(self):
        """Verify h is exact in SI (2019 redefinition)."""
        np.testing.assert_allclose(hwo_const.h, astropy_const.h.value, rtol=1e-12)

    def test_boltzmann_constant(self):
        """Verify k_B is exact in SI (2019 redefinition)."""
        np.testing.assert_allclose(hwo_const.k_B, astropy_const.k_B.value, rtol=1e-12)

    def test_stefan_boltzmann(self):
        """Verify sigma_SB matches astropy."""
        np.testing.assert_allclose(
            hwo_const.sigma_SB, astropy_const.sigma_sb.value, rtol=1e-12
        )

    def test_gravitational_constant(self):
        """Verify G matches astropy, in SI and in AU, kg and days."""
        np.testing.assert_allclose(hwo_const.G_si, astropy_const.G.value, rtol=1e-12)
        of_orbits = astropy_const.G.to_value(u.AU**3 / (u.kg * u.day**2))
        np.testing.assert_allclose(hwo_const.G, of_orbits, rtol=1e-12)

    def test_masses(self):
        """Verify solar, Earth, and Jupiter masses match astropy."""
        np.testing.assert_allclose(
            hwo_const.Msun2kg, astropy_const.M_sun.value, rtol=1e-12
        )
        np.testing.assert_allclose(
            hwo_const.Mearth2kg, astropy_const.M_earth.value, rtol=1e-12
        )
        np.testing.assert_allclose(
            hwo_const.Mjup2kg, astropy_const.M_jup.value, rtol=1e-12
        )

    def test_solar_gravitational_parameter(self):
        """Verify GM_SUN_AU3_PER_D2 is G times the solar mass."""
        assert hwo_const.GM_SUN_AU3_PER_D2 == hwo_const.G * hwo_const.Msun2kg

    def test_distances(self):
        """Verify AU, parsec, and Earth and solar radii match astropy."""
        np.testing.assert_allclose(hwo_const.AU2m, astropy_const.au.value, rtol=1e-12)
        np.testing.assert_allclose(hwo_const.pc2m, astropy_const.pc.value, rtol=1e-12)
        np.testing.assert_allclose(
            hwo_const.Rearth2m, astropy_const.R_earth.value, rtol=1e-12
        )
        np.testing.assert_allclose(
            hwo_const.Rsun2m, astropy_const.R_sun.value, rtol=1e-12
        )


# =============================================================================
# Conversions Validation
# =============================================================================


class TestConversionsValidation:
    """Ensure hwoutils conversion equations match astropy.units equivalencies."""

    def test_jy_to_photons_nm_astropy_equiv(self):
        """Cross-validate Jy to photons/s/m^2/nm using astropy.units."""
        # 1.0 Jy at 550 nm
        flux_jy = 1.0 * u.Jy
        wavelength = 550.0 * u.nm

        # Astropy conversion to spectral photon flux density
        equiv = u.spectral_density(wavelength)
        astropy_flux = flux_jy.to(u.photon / (u.s * u.m**2 * u.nm), equivalencies=equiv)

        # hwoutils conversion
        hwo_flux = hwo_conv.jy_to_photons_per_nm_per_m2(1.0, 550.0)

        np.testing.assert_allclose(hwo_flux, astropy_flux.value, rtol=1e-12)

    def test_mag_to_jy(self):
        """Cross-validate AB Magnitude to Jansky."""
        mag = 15.0 * u.ABmag
        astropy_jy = mag.to(u.Jy)

        hwo_jy = hwo_conv.mag_to_flux_jy(15.0)

        np.testing.assert_allclose(hwo_jy, astropy_jy.value, rtol=1e-12)

    def test_mjy_per_sr_to_jy(self):
        """Cross-validate a surface brightness times a pixel solid angle."""
        pixel_sr = 9.3e-14  # order of a NIRCam long-wave pixel
        astropy_val = ((12.5 * u.MJy / u.sr) * (pixel_sr * u.sr)).to(u.Jy).value

        hwo_val = hwo_conv.mjy_per_sr_to_jy(12.5, pixel_sr)

        assert np.isclose(hwo_val, astropy_val, rtol=1e-12, atol=0.0)
