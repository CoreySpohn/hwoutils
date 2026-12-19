"""Unit conversion functions using centralized constants.

Arithmetic functions accept Python scalars, NumPy arrays and JAX arrays.
Only logarithmic and calendar functions load JAX, on first call. Functions
are not JIT-compiled so JAX can fuse them into larger computation graphs.
"""

from hwoutils import constants as const
from hwoutils.constants import AB_ZERO_POINT_JY as AB_ZERO_POINT_JY

JY_OVER_H = const.Jy / const.h
H_OVER_JY = const.h / const.Jy

# ---------------------------------------------------------------------------
# Flux conversions
# ---------------------------------------------------------------------------


def jy_to_photons_per_nm_per_m2(flux_jy, wavelength_nm):
    """Convert flux density from Janskys to photons/s/nm/m^2.

    Supports float32 and float64 inputs with representable intermediates.

    Args:
        flux_jy: Flux density in Janskys.
        wavelength_nm: Wavelength in nanometers.

    Returns:
        Flux density in photons/s/nm/m^2.
    """
    return flux_jy * JY_OVER_H / wavelength_nm


def photons_per_nm_per_m2_to_jy(flux_phot, wavelength_nm):
    """Convert flux density from photons/s/nm/m^2 to Janskys.

    Supports float32 and float64 inputs with representable intermediates.

    Args:
        flux_phot: Flux density in photons/s/nm/m^2.
        wavelength_nm: Wavelength in nanometers.

    Returns:
        Flux density in Janskys.
    """
    return flux_phot * wavelength_nm * H_OVER_JY


def photons_per_nm_per_m2_to_w_per_nm_per_m2(flux_phot, wavelength_nm):
    """Convert photons/s/nm/m^2 to W/nm/m^2, retaining any per-sr factor.

    Args:
        flux_phot: Flux density [photons/s/nm/m^2], or per sr if a per-sr density.
        wavelength_nm: Wavelength [nm], broadcast against ``flux_phot``.

    Returns:
        Flux density [W/nm/m^2], with the same per-sr factor as the input.
    """
    return flux_phot * (const.h * const.c / const.nm2m) / wavelength_nm


def w_per_nm_per_m2_to_photons_per_nm_per_m2(flux_w, wavelength_nm):
    """Convert W/nm/m^2 to photons/s/nm/m^2, retaining any per-sr factor.

    Args:
        flux_w: Flux density [W/nm/m^2], or per sr if a per-sr density.
        wavelength_nm: Wavelength [nm], broadcast against ``flux_w``.

    Returns:
        Flux density [photons/s/nm/m^2], with the same per-sr factor as the input.
    """
    return flux_w * wavelength_nm / (const.h * const.c / const.nm2m)


def w_per_nm_per_m2_to_cgs_per_wavenumber(flux_w, wavelength_nm):
    """Convert W/m^2/nm to erg/s/cm^2/(cm^-1), retaining any per-sr factor.

    Apply ``|d(lambda_nm)/d(nu_cm)| = lambda_nm^2 / cm2nm``.
    This changes the density coordinate only, with no solid-angle integral.

    Args:
        flux_w: Flux density [W/m^2/nm], or per sr if a per-sr density.
        wavelength_nm: Wavelength [nm], broadcast against ``flux_w``.

    Returns:
        Flux density [erg/s/cm^2/(cm^-1)], with the same per-sr factor as the input.
    """
    return flux_w * (const.J2erg * const.cm22m2 / const.cm2nm) * wavelength_nm**2


def cgs_per_wavenumber_to_w_per_nm_per_m2(flux_cgs, wavelength_nm):
    """Convert erg/s/cm^2/(cm^-1) to W/m^2/nm, retaining any per-sr factor.

    Args:
        flux_cgs: Flux density [erg/s/cm^2/(cm^-1)], or per sr if a per-sr density.
        wavelength_nm: Wavelength [nm], broadcast against ``flux_cgs``.

    Returns:
        Flux density [W/m^2/nm], with the same per-sr factor as the input.
    """
    return flux_cgs / wavelength_nm**2 / (const.J2erg * const.cm22m2 / const.cm2nm)


def mag_to_flux_jy(mag):
    """AB magnitude to flux density in Jansky.

    Args:
        mag: AB magnitude.

    Returns:
        Flux density [Jy].
    """
    return AB_ZERO_POINT_JY * 10.0 ** (-0.4 * mag)


def contrast_to_delta_mag(contrast):
    """Convert a flux ratio F / F_ref to m - m_ref (same photometric band).

    Zero gives +inf and negative ratios give NaN, without clipping. Callers
    requiring a finite floor must apply it explicitly. JAX loads on first call.

    Args:
        contrast: Flux ratio F / F_ref, dimensionless.

    Returns:
        Magnitude difference m - m_ref, a JAX array.
    """
    import jax.numpy as jnp

    return -2.5 * jnp.log10(contrast)


def delta_mag_to_contrast(delta_mag):
    """Convert m - m_ref to the flux ratio F / F_ref in the same band.

    Args:
        delta_mag: Magnitude difference m - m_ref.

    Returns:
        Flux ratio F / F_ref, dimensionless.
    """
    return 10.0 ** (-0.4 * delta_mag)


def mag_per_arcsec2_to_jy_per_arcsec2(mag_per_arcsec2):
    """Convert surface brightness from mag/arcsec^2 to Jy/arcsec^2 (AB).

    Args:
        mag_per_arcsec2: Surface brightness in magnitudes per arcsec^2.

    Returns:
        Surface brightness in Jy/arcsec^2.
    """
    return mag_to_flux_jy(mag_per_arcsec2)


def mjy_per_sr_to_jy(surface_brightness, solid_angle_sr):
    """Flux density in Jy of a uniform MJy/sr surface brightness over a solid angle.

    Args:
        surface_brightness: Surface brightness in MJy/sr.
        solid_angle_sr: Solid angle in steradians (e.g. one detector pixel).

    Returns:
        Flux density in Jy.
    """
    return surface_brightness * 1e6 * solid_angle_sr


# ---------------------------------------------------------------------------
# Length conversions
# ---------------------------------------------------------------------------


def nm_to_um(length_nm):
    """Convert nanometers to micrometers.

    Args:
        length_nm: Length [nm].

    Returns:
        Length [um].
    """
    return length_nm * const.nm2um


def um_to_nm(length_um):
    """Convert micrometers to nanometers.

    Args:
        length_um: Length [um].

    Returns:
        Length [nm].
    """
    return length_um * const.um2nm


def nm_to_wavenumber_cm(wavelength_nm):
    """Convert wavelength [nm] to wavenumber [cm^-1] (nu = 1 / lambda).

    Args:
        wavelength_nm: Wavelength in nanometers.

    Returns:
        Wavenumber in inverse centimeters.
    """
    return const.cm2nm / wavelength_nm


def wavenumber_cm_to_nm(wavenumber_cm):
    """Convert wavenumber [cm^-1] to wavelength [nm].

    Args:
        wavenumber_cm: Wavenumber in inverse centimeters.

    Returns:
        Wavelength in nanometers.
    """
    return const.cm2nm / wavenumber_cm


# ---------------------------------------------------------------------------
# Angular conversions
# ---------------------------------------------------------------------------


def arcsec_to_rad(angle_arcsec):
    """Convert arcseconds to radians.

    Args:
        angle_arcsec: Angle [arcsec].

    Returns:
        Angle [rad].
    """
    return angle_arcsec * const.arcsec2rad


def rad_to_arcsec(angle_rad):
    """Convert radians to arcseconds.

    Args:
        angle_rad: Angle [rad].

    Returns:
        Angle [arcsec].
    """
    return angle_rad * const.rad2arcsec


def mas_to_arcsec(angle_mas):
    """Convert milliarcseconds to arcseconds.

    Args:
        angle_mas: Angle [mas].

    Returns:
        Angle [arcsec].
    """
    return angle_mas * const.mas2arcsec


def arcsec_to_mas(angle_arcsec):
    """Convert arcseconds to milliarcseconds.

    Args:
        angle_arcsec: Angle [arcsec].

    Returns:
        Angle [mas].
    """
    return angle_arcsec * const.arcsec2mas


def angular_diameter_arcsec(radius_m, distance_pc):
    """Small-angle diameter 2 R / d in arcsec, for radius [m], distance [pc].

    Inputs broadcast through ordinary arithmetic; radius may be zero and
    distance must be positive. No finite-distance arcsine correction is used.

    Args:
        radius_m: Physical radius [m], zero or positive.
        distance_pc: Distance [pc], positive.

    Returns:
        Angular diameter [arcsec].
    """
    return rad_to_arcsec(2.0 * radius_m / (distance_pc * const.pc2m))


def angular_diameter_mas(radius_m, distance_pc):
    """Small-angle diameter 2 R / d in mas, for radius [m], distance [pc].

    Args:
        radius_m: Physical radius [m], zero or positive.
        distance_pc: Distance [pc], positive.

    Returns:
        Angular diameter [mas].
    """
    return arcsec_to_mas(angular_diameter_arcsec(radius_m, distance_pc))


def arcsec_to_lambda_d(angle_arcsec, wavelength_nm, diameter_m):
    """Convert angular separation to lambda/D units.

    Args:
        angle_arcsec: Angular separation in arcseconds.
        wavelength_nm: Wavelength in nanometers.
        diameter_m: Telescope diameter in meters.

    Returns:
        Angular separation in lambda/D.
    """
    angle_rad = angle_arcsec * const.arcsec2rad
    wavelength_m = wavelength_nm * const.nm2m
    lambda_d_rad = wavelength_m / diameter_m
    return angle_rad / lambda_d_rad


def lambda_d_to_arcsec(angle_lambda_d, wavelength_nm, diameter_m):
    """Convert lambda/D units to angular separation in arcseconds.

    Args:
        angle_lambda_d: Angular separation in lambda/D.
        wavelength_nm: Wavelength in nanometers.
        diameter_m: Telescope diameter in meters.

    Returns:
        Angular separation in arcseconds.
    """
    wavelength_m = wavelength_nm * const.nm2m
    lambda_d_rad = wavelength_m / diameter_m
    angle_rad = angle_lambda_d * lambda_d_rad
    return angle_rad * const.rad2arcsec


# ---------------------------------------------------------------------------
# Mass conversions
# ---------------------------------------------------------------------------


def Msun_to_kg(mass_solar):
    """Convert solar masses to kilograms.

    Args:
        mass_solar: Mass [solar masses].

    Returns:
        Mass [kg].
    """
    return mass_solar * const.Msun2kg


# ---------------------------------------------------------------------------
# Distance conversions
# ---------------------------------------------------------------------------


def au_to_arcsec(distance_au, distance_pc):
    """Convert physical distance in AU to angular separation.

    Args:
        distance_au: Physical distance in AU.
        distance_pc: Distance to system in parsecs.

    Returns:
        Angular separation in arcseconds.
    """
    return distance_au / distance_pc


def arcsec_to_au(angle_arcsec, distance_pc):
    """Convert angular separation to physical distance.

    Args:
        angle_arcsec: Angular separation in arcseconds.
        distance_pc: Distance to system in parsecs.

    Returns:
        Physical distance in AU.
    """
    return angle_arcsec * distance_pc


# ---------------------------------------------------------------------------
# Time conversions
# ---------------------------------------------------------------------------


def mjd_to_jd(time_mjd):
    """Convert Modified Julian Date to Julian Date without changing time scale.

    Args:
        time_mjd: Modified Julian date [d].

    Returns:
        Julian date [d], on the same time scale.
    """
    return time_mjd + const.MJD_ZERO_JD


def years_to_days(time_years):
    """Convert years to days.

    Args:
        time_years: Duration [yr], Julian years of 365.25 d.

    Returns:
        Duration [d].
    """
    return time_years * 365.25


def days_to_years(time_days):
    """Convert days to years.

    Args:
        time_days: Duration [d].

    Returns:
        Duration [yr], Julian years of 365.25 d.
    """
    return time_days / 365.25


def is_leap_year(year):
    """Determine if a year is a leap year.

    Args:
        year: The year to check.

    Returns:
        True if the year is a leap year.
    """
    return (year % 4 == 0) & ((year % 100 != 0) | (year % 400 == 0))


def gregorian_to_jd(year, month, day):
    """Convert a Gregorian date to a Julian day.

    Args:
        year: The year.
        month: The month.
        day: The day.

    Returns:
        The Julian day.
    """
    import jax.numpy as jnp

    a = jnp.floor((14 - month) / 12)
    y = year + 4800 - a
    m = month + 12 * a - 3
    jdn = (
        day
        + jnp.floor((153 * m + 2) / 5)
        + 365 * y
        + jnp.floor(y / 4)
        - jnp.floor(y / 100)
        + jnp.floor(y / 400)
        - 32045
    )
    return jdn - 0.5


# ---------------------------------------------------------------------------
# Albedo conventions
# ---------------------------------------------------------------------------

# Lambertian-sphere ratio of geometric to spherical (Bond) albedo.
# Seager 2010, eq 3.36: a uniformly Lambertian sphere has A_g = (2/3) A_S.
SPHERICAL_TO_GEOMETRIC_ALBEDO_LAMBERTIAN: float = 2.0 / 3.0


def spherical_to_geometric_albedo(A_S):
    """Convert spherical albedo to geometric albedo (Lambertian sphere).

    Args:
        A_S: Spherical (Bond) albedo, dimensionless.

    Returns:
        Geometric albedo A_g, dimensionless.

    Notes:
        Exact for a uniformly Lambertian-reflecting sphere
        (Seager 2010, eq 3.36): A_g = (2/3) * A_S. For atmospheres
        with anisotropic scattering (Mie clouds, etc.) the actual
        A_g / A_S ratio depends on the scattering phase function;
        this is the leading-order approximation that the ExoJaxPhysicalModel
        uses to convert its 2-stream plane-parallel reflectivity to a
        disk-integrated geometric albedo.
    """
    return SPHERICAL_TO_GEOMETRIC_ALBEDO_LAMBERTIAN * A_S
