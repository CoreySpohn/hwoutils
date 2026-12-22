"""A reference epoch: the day zero that time offsets are measured from.

Traced code carries times as plain arrays of days from an epoch (``time_d``).
The epoch itself is host-side metadata. Subtracting it from a Julian date
happens once, in NumPy float64, before any array reaches a device, so that
float32 code keeps sub-second resolution over decades instead of the quarter
day that an absolute Julian date resolves in float32.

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

from hwoutils.constants import d2s

if TYPE_CHECKING:
    import jax
    from astropy.time import Time

_MJD_OFFSET_D = 2400000.5  # JD - MJD [d]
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
        shift = self.jd1 - _MJD_OFFSET_D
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


def read_date(
    date: Any = None, *, mjd: float | None = None, scale: str | None = None
) -> Epoch:
    """Return the instant of a date, on a stated time scale.

    Args:
        date: ISO 8601 such as ``"2023-11-04T03:12:00.125Z"``, where Z says UTC, or
            without the Z if ``scale`` is given. An ``astropy.time.Time`` or an
            ``Epoch`` states its scale itself.
        mjd: Modified Julian date, in place of ``date``. A 64-bit one is rounded to
            about a microsecond.
        scale: Time scale: ``"utc"``, ``"tai"``, ``"tt"``, ``"tdb"`` or ``"tcb"``.

    Returns:
        The instant on that scale. Leap seconds are kept.
    """
    from astropy.time import Time

    if (date is None) == (mjd is None):
        raise ValueError("give either a date or mjd=")
    stated = getattr(date, "scale", None)
    if isinstance(date, str) and date.endswith("Z"):
        date, stated = date[:-1], "utc"
    if stated and scale and stated != scale:
        raise ValueError(f"{date} is {stated}, and the scale is given as {scale}")
    scale = stated or scale
    if scale is None:
        raise ValueError(
            f"say on which time scale {mjd if date is None else date} is, for example "
            'with scale="utc"; UTC and TDB differ by more than a minute'
        )
    if hasattr(date, "jd1"):
        return Epoch(date.jd1, date.jd2, scale)
    with _refuse_guesses(f"{mjd if date is None else date!r} on the scale {scale!r}"):
        if date is None:
            instant = Time(mjd, format="mjd", scale=scale)
        else:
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


def days_to_seconds(time_d):
    """Convert an offset in days to seconds (works on traced arrays).

    Args:
        time_d: Offset [d].

    Returns:
        The offset [s].
    """
    return time_d * d2s


def elapsed_seconds(
    time_d, *, origin_d: float, reference=None, what: str = "elapsed_seconds"
) -> jax.Array:
    """Convert days to seconds from a static origin, subtracting in binary64.

    Args:
        time_d: Scalar or array of days on the caller's clock.
        origin_d: Origin [d], a Python float fixed during tracing.
        reference: Optional array or pytree whose strong floating leaves
            supply precision for weak times when the origin is zero, complex
            leaves through their real precision.
        what: Name of the elapsed-seconds input in error messages.

    Returns:
        Strong JAX array of seconds from the origin. At zero origin, explicit
        float32 and float64 inputs keep their available precision. For a host
        subtraction, the active precision determines the output dtype.

    Raises:
        TypeError: If the origin is not a Python float.
        PrecisionError: If a nonzero origin receives a narrow floating time,
            or if a traced subtraction cannot use float64.
        ValueError: If a nonzero origin receives an unsupported time dtype,
            or any origin receives a complex time.
    """
    import jax
    import jax.numpy as jnp

    from hwoutils.leaves import is_traced
    from hwoutils.precision import float_dtype, require_float64

    if type(origin_d) is not float:
        name = "epoch_d" if what == "elapsed_s" else "origin_d"
        raise TypeError(f"{name} must be a static host float, not a leaf")
    if origin_d == 0.0:
        if isinstance(time_d, (tuple, list)):
            time_d = jnp.asarray(time_d)
        given = getattr(time_d, "dtype", None)
        given = np.dtype(np.result_type(time_d) if given is None else given)
        if given.kind == "c":
            _reject_time_dtype(given, origin_d, what)
        dtype = getattr(getattr(time_d, "dtype", None), "type", None)
        if dtype in (np.float32, np.float64) and not getattr(
            time_d, "weak_type", False
        ):
            dtype = jax.dtypes.canonicalize_dtype(dtype)
        elif reference is None:
            dtype = float_dtype()
        else:
            # A complex leaf supplies its real partner, as in precision_of.
            leaves = (
                jnp.finfo(leaf.dtype).dtype
                for leaf in jax.tree.leaves(reference)
                if isinstance(leaf, jax.Array)
                and not getattr(leaf, "weak_type", False)
                and jnp.issubdtype(leaf.dtype, jnp.inexact)
            )
            dtype = jax.dtypes.canonicalize_dtype(jnp.result_type(*leaves, time_d, 1.0))
        return days_to_seconds(jnp.asarray(time_d, dtype=dtype))

    dtype = float_dtype()
    if isinstance(time_d, jax.Array):
        if time_d.dtype != np.float64:
            _reject_time_dtype(time_d.dtype, origin_d, what)
        if is_traced(time_d) or dtype == np.float64:
            require_float64(
                f"Traced epoch subtraction (or pass {what} formed on the host)"
            )
            return days_to_seconds(jnp.asarray(time_d, dtype=dtype) - origin_d)
    host = np.asarray(time_d)
    kind, size = host.dtype.kind, host.dtype.itemsize
    if not (kind in "iu" or (kind == "f" and size == 8)):
        _reject_time_dtype(host.dtype, origin_d, what)
    return jnp.asarray(days_to_seconds(host.astype(np.float64) - origin_d), dtype=dtype)


def _reject_time_dtype(dtype: np.dtype, origin_d: float, what: str):
    from jax.numpy import floating, issubdtype

    from hwoutils.precision import PrecisionError

    name = "epoch_d" if what == "elapsed_s" else "origin_d"
    if dtype.itemsize < 8 and issubdtype(dtype, floating):
        raise PrecisionError(
            f"time_d of dtype {dtype} may have lost its offset from "
            f"{name}={origin_d!r}. Pass {what} formed on the host from "
            "the original times, or rebuild time_d in float64 from those times."
        )
    raise ValueError(f"unsupported time_d dtype {dtype} for {name}={origin_d!r}")
