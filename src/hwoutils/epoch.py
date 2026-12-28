"""A reference epoch: the day zero that time offsets are measured from.

Traced code carries times as plain arrays of days from an epoch (``time_d``).
The epoch itself is host-side metadata. Subtracting it from a Julian date
happens once, in NumPy float64, before any array reaches a device. In float32 an
offset steps by less than a second for the first 128 days and by 42 seconds after 20
years, and an absolute Julian date by a quarter of a day.

The epoch is a two-part Julian date (``jd1 + jd2``), the convention of the
SOFA/ERFA libraries, which keeps the subtraction exact well below a
microsecond. ``scale`` labels the time scale; no conversion between scales
is applied, and mixing scales raises.

``read_date`` makes an epoch from a written date, and ``seconds_between`` counts from
one to another across scales and leap seconds. They need astropy, which knows both:
install ``hwoutils[dates]``.
"""

from __future__ import annotations

import math
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from hwoutils.constants import MJD_ZERO_JD

if TYPE_CHECKING:
    from astropy.time import Time

_SCALES = ("tdb", "tt", "tcb", "tai", "utc")


@dataclass(frozen=True)
class Epoch:
    """Day zero for time offsets, as a two-part Julian date on one time scale.

    Frozen and hashable, so it can be a static (non-traced) field of a model.

    The split is canonical: ``jd1`` is integer-valued and ``jd2`` lies in
    ``[-0.5, 0.5)``, formed with an error-free two-sum so the instant is
    preserved. The stored parts therefore need not echo the arguments, and two
    epochs on the same scale are equal exactly when they name the same instant.
    Epochs on different scales are never equal; no scale conversion is applied.

    Attributes:
        jd1: Integer-valued part of the Julian date [d].
        jd2: Remainder of the Julian date in ``[-0.5, 0.5)`` [d].
        scale: Time scale label, one of ``tdb``, ``tt``, ``tcb``, ``tai``, ``utc``.
    """

    jd1: float = 0.0
    jd2: float = 0.0
    scale: str = "tdb"

    def __post_init__(self):
        """Store the canonical split as host floats and validate the scale label.

        Raises:
            ValueError: If a part is not finite or the scale is unknown.
        """
        jd1, jd2 = float(self.jd1), float(self.jd2)
        if not (math.isfinite(jd1) and math.isfinite(jd2)):
            raise ValueError(f"jd1 and jd2 must be finite, got {jd1!r} and {jd2!r}")
        s = jd1 + jd2
        bb = s - jd1
        e = (jd1 - (s - bb)) + (jd2 - bb)
        day = math.floor(s + 0.5)
        frac = (s - day) + e
        if frac >= 0.5:
            day, frac = day + 1.0, frac - 1.0
        elif frac < -0.5:
            day, frac = day - 1.0, frac + 1.0
        object.__setattr__(self, "jd1", float(day))
        object.__setattr__(self, "jd2", frac)
        if self.scale not in _SCALES:
            raise ValueError(f"scale must be one of {_SCALES}, got {self.scale!r}")

    def _check_scale(self, time):
        scale = getattr(time, "scale", None)
        if isinstance(scale, str) and scale != self.scale:
            raise ValueError(
                f"time is on scale {scale!r} but the epoch is on {self.scale!r}"
            )

    def days(self, time=None, *, jd=None, mjd=None) -> np.ndarray:
        """Offset of a date from the epoch [d], NumPy float64 on the host.

        Exactly one of ``time``, ``jd`` and ``mjd`` is given. A bare number is
        never accepted positionally, because a Julian date and a modified
        Julian date differ by 2400000.5 d and the two cannot be told apart.
        Name the dialect: ``jd=`` for a Julian date, ``mjd=`` for a modified
        Julian date (JD - 2400000.5). The ``mjd=`` offset subtracts the epoch
        parts from the date in an order that keeps float64 precision: the
        shift ``jd1 - 2400000.5`` is exact for any ``jd1`` that is a multiple
        of 0.5 d, so the only rounding is that of the final differences.

        On the scale "utc" this counts calendar days, and a day with a leap second has
        86401 s. :func:`seconds_between` gives the elapsed time.

        Args:
            time: Object exposing ``jd1`` and ``jd2`` [d] (for example
                ``astropy.time.Time``), which keeps sub-day precision. An
                object with a ``scale`` attribute that differs from the
                epoch's raises ``ValueError``.
            jd: Julian date [d] as a number or array.
            mjd: Modified Julian date [d] (JD - 2400000.5) as a number or array.

        Returns:
            Offset from the epoch [d], float64, with the shape of the date.

        Raises:
            ValueError: If not exactly one of ``time``, ``jd`` and ``mjd`` is
                given, or if the time scales differ.
            TypeError: If ``time`` is a bare number or array.
        """
        if sum(x is not None for x in (time, jd, mjd)) != 1:
            raise ValueError("give exactly one of time, jd= or mjd=")
        if time is not None:
            if not (hasattr(time, "jd1") and hasattr(time, "jd2")):
                raise TypeError(
                    "a bare number is ambiguous between Julian and modified Julian "
                    "dates; name the dialect with jd= or mjd=, or pass an object "
                    "with jd1 and jd2 (for example astropy Time)"
                )
            self._check_scale(time)
            return (np.asarray(time.jd1, dtype=np.float64) - self.jd1) + (
                np.asarray(time.jd2, dtype=np.float64) - self.jd2
            )
        if jd is not None:
            return (np.asarray(jd, dtype=np.float64) - self.jd1) - self.jd2
        shift = self.jd1 - MJD_ZERO_JD
        return (np.asarray(mjd, dtype=np.float64) - shift) - self.jd2

    def jd(self, time_d) -> np.ndarray:
        """Julian date of an offset in days, NumPy float64 on the host.

        Args:
            time_d: Offset from the epoch [d], scalar or array.

        Returns:
            Julian date [d], float64, with the shape of ``time_d``.
        """
        return (np.asarray(time_d, dtype=np.float64) + self.jd2) + self.jd1

    def days_between(self, other: Epoch) -> float:
        """Days from ``other`` to this epoch, so ``t_other = t_self + result``.

        Args:
            other: The epoch to measure from. Its scale must match this epoch's.

        Returns:
            Difference between the two epochs [d].
        """
        self._check_scale(other)
        return (self.jd1 - other.jd1) + (self.jd2 - other.jd2)


@contextmanager
def _refuse_guesses(what):
    """Turn a bad date, or one whose leap seconds nobody knows, into a short error."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            yield
    except (ValueError, Warning) as error:
        raise ValueError(
            f"cannot read {what}. Write 2023-11-04T03:12:00Z for UTC, or leave out "
            "the Z and give the scale. UTC in the far future has leap seconds that "
            "nobody knows yet: use TDB or TT there"
        ) from error


def read_date(date: Any, *, scale: str | None = None) -> Epoch:
    """Return the instant of a date, on a stated time scale.

    Args:
        date: ISO 8601 such as ``"2023-11-04T03:12:00.125Z"``, where Z says UTC, or
            without the Z if ``scale`` is given. An ``astropy.time.Time`` or an
            ``Epoch`` states its scale itself.
        scale: Time scale: ``"utc"``, ``"tai"``, ``"tt"``, ``"tdb"`` or ``"tcb"``.

    Returns:
        The instant on that scale. Leap seconds are kept.
    """
    from astropy.time import Time

    stated = getattr(date, "scale", None)
    if isinstance(date, str) and date.endswith("Z"):
        date, stated = date[:-1], "utc"
    if stated and scale and stated != scale:
        raise ValueError(f"{date} is {stated}, and the scale is given as {scale}")
    scale = stated or scale
    if scale is None:
        raise ValueError(
            f"say on which time scale {date} is, for example "
            'with scale="utc"; UTC and TDB differ by more than a minute'
        )
    if hasattr(date, "jd1"):
        return Epoch(date.jd1, date.jd2, scale)
    with _refuse_guesses(f"{date!r} on the scale {scale!r}"):
        instant = Time(date, scale=scale)
        return Epoch(instant.jd1, instant.jd2, scale)


def seconds_between(first: Epoch, last: Epoch) -> float:
    """Return the seconds from one instant to another, on the scale of the first.

    A difference of two UTC times is one of TAI, so it counts the leap seconds.

    Args:
        first: The instant to count from.
        last: The instant to count to, on any scale.

    Returns:
        Elapsed seconds, negative if ``last`` is earlier.
    """
    with _refuse_guesses(f"the time from {first} to {last}"):
        return float((getattr(as_time(last), first.scale) - as_time(first)).sec)


def as_time(instant: Epoch) -> Time:
    """Return an instant as an ``astropy.time.Time``, which converts between scales.

    Args:
        instant: The instant.

    Returns:
        The same instant on the same scale.
    """
    from astropy.time import Time

    return Time(instant.jd1, instant.jd2, format="jd", scale=instant.scale)
