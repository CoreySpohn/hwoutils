# Constants, conversions and the epoch

Every library in the suite reads its physical constants, unit factors and time
origin from here, so a number such as the Julian date of J2000 or the solar
gravitational parameter has one value everywhere. These three modules need only
NumPy.

## A constant is a plain float

The orbital period of a body at 1 AU around the Sun follows from Kepler's third
law and the solar gravitational parameter, which `hwoutils.constants` holds in
AU and days.

```python
import numpy as np

from hwoutils import constants as const

period_d = 2 * np.pi * np.sqrt(1.0**3 / const.GM_SUN_AU3_PER_D2)
print(f"{period_d:.2f} d")
assert abs(period_d - 365.257) < 0.01
```

`GM_SUN_AU3_PER_D2` is `G * Msun2kg`, the product of the gravitational constant
in AU, kilograms and days and the solar mass. The module groups its names by what
they hold:

| Group | Names |
| --- | --- |
| Mathematical | `two_pi`, `log_sqrt_2pi`, `GAUSSIAN_FWHM_FACTOR` |
| Physical, SI | `h`, `c`, `k_B`, `sigma_SB`, `G_si`, `Jy` |
| Orbital (AU, kg, day) | `G`, `GM_SUN_AU3_PER_D2` |
| Photometric zero points | `AB_ZERO_POINT_JY`, `JOHNSON_V_VEGA_ZERO_POINT_JY` |
| Length | `nm2m`, `m2nm`, `um2m`, `AU2m`, `m2AU`, `pc2m`, `pc2AU`, `Rearth2m`, `Rsun2m`, `PLANCK_C2_UM_K` |
| Mass | `Msun2kg`, `Mearth2kg`, `Mjup2kg` |
| Angle | `rad2arcsec`, `arcsec2rad`, `mas2arcsec`, `arcsec2mas`, `deg2rad`, `rad2deg`, `deg2arcsec`, `arcmin2arcsec` |
| Time | `d2s`, `hour2s`, `yr2d`, `yr2s`, `J2000_JD`, `MJD_ZERO_JD` |
| Pressure | `bar2dyn_cm2` |

The physical constants are SI, except `G`, which is in AU^3 kg^-1 d^-2. Conversion
factors state their units in their names. A name such as `AU2m` reads "AU to
metres": multiply a length in AU by it to get metres.

## A conversion is a function

`hwoutils.conversions` turns a quantity in one unit into another, where the
factor alone is not enough because the conversion needs a second quantity. Angles
need a wavelength and an aperture to become multiples of $\lambda/D$, and a
separation in AU needs a distance to become an angle.

```python continuation
from hwoutils import conversions as conv

# 0.1 arcsec for a 6 m telescope at 550 nm, in units of lambda over D
separation_lod = conv.arcsec_to_lambda_d(0.1, 550.0, 6.0)
# 1 AU at 10 pc, in arcsec
separation_arcsec = conv.au_to_arcsec(1.0, 10.0)
print(f"{separation_lod:.2f} lambda/D, {separation_arcsec:.2f} arcsec")
assert abs(separation_arcsec - 0.1) < 1e-6
```

An AB magnitude becomes a flux density in Jy through the AB zero point, so the
conversion and the constant cannot disagree. A surface brightness in magnitudes per
square arcsecond becomes Jy per square arcsecond in the same way.

```python continuation
flux_jy = conv.mag_to_flux_jy(22.0)
assert abs(flux_jy - const.AB_ZERO_POINT_JY * 10 ** (-0.4 * 22.0)) < 1e-15
```

Surface brightness, as the dust in and around a planetary system is quoted, goes
between AB magnitudes per square arcsecond, power units, photon units and MJy per
steradian. The power and photon units are per nanometer. MJy per steradian is per
hertz. None of it loads JAX.

```python continuation
radiance_w = conv.ab_mag_per_arcsec2_to_w_per_nm_per_m2_per_sr(22.0, 550.0)
photons = conv.w_per_nm_per_m2_to_photons_per_nm_per_m2(radiance_w, 550.0)
mjy_per_sr = conv.w_per_nm_per_m2_per_sr_to_mjy_per_sr(radiance_w, 550.0)
mag = conv.w_per_nm_per_m2_per_sr_to_ab_mag_per_arcsec2(radiance_w, 550.0)
assert abs(mag - 22.0) < 1e-12
```

## An epoch is where time offsets start

The libraries compute with JAX, which works in float32 unless 64 bits are enabled, and
their compiled functions carry times as plain arrays of days from a day zero. In float32 such a
time steps by less than a second for the first 128 days and by 42 seconds after 20
years, where an absolute Julian date steps by a quarter of a day. The day zero is an
`hwoutils.epoch.Epoch`, a two-part Julian date on one time scale, and it turns
Julian dates into offsets once, on the host in float64.

```python continuation
from hwoutils.epoch import Epoch

epoch = Epoch(const.J2000_JD)
time_d = epoch.days(jd=const.J2000_JD + 365.25)
print(time_d)
assert float(time_d) == 365.25
assert float(epoch.jd(time_d)) == const.J2000_JD + 365.25
```

A bare number is refused with `TypeError`, because a Julian date and a modified Julian
date cannot be told apart: name it `jd=` or `mjd=`.

An epoch carries a time scale label, `tdb` by default, and never converts between
scales. Handing it a time object such as an `astropy.time.Time` on a different scale
raises, instead of treating the two scales as one.

`read_date("2023-11-04T03:12:00Z")` makes an epoch from a written date, and
`seconds_between(epoch, start)` counts from one to another across scales, leap
seconds included. Both are in `hwoutils.epoch` and need astropy, which
`pip install "hwoutils[dates]"` brings.
