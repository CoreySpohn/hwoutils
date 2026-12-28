"""Compare a computation with outputs stored in an ``.npz`` file."""

import os
import zipfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hwoutils.testing._stored_report import record


@dataclass(frozen=True)
class PeakUlps:
    """Allow ``n`` rounding operations at the peak magnitude of a stored key.

    The rounding is that of the stored array. Outputs that NumPy worked out in float64
    are held to float64 in the float32 lane too.

    Attributes:
        n: Number of rounding operations.
    """

    n: int

    def __call__(self, peak: np.generic) -> float:
        """Return the absolute bound for a key.

        Args:
            peak: Largest magnitude of the stored array, in its dtype.

        Returns:
            The absolute bound.
        """
        return float(self.n * np.finfo(peak.dtype).eps * peak)


@dataclass(frozen=True)
class PeakRtol:
    """Allow a stated fraction of the peak magnitude of a stored key.

    Attributes:
        rtol: Relative bound, written next to the measurement that sets it.
    """

    rtol: float

    def __call__(self, peak: np.generic) -> float:
        """Return the absolute bound for a key.

        Args:
            peak: Largest magnitude of the stored array, in its dtype.

        Returns:
            The absolute bound.
        """
        return float(self.rtol * peak)


Bound = PeakUlps | PeakRtol


def _lane_name(lane) -> str | None:
    return None if lane is None else np.dtype(lane).name


def _same_values(actual, expected):
    """Elementwise equality in which NaN equals NaN, per real and imaginary part."""
    if expected.dtype.kind == "c":
        return _same_values(actual.real, expected.real) & _same_values(
            actual.imag, expected.imag
        )
    return (actual == expected) | (np.isnan(actual) & np.isnan(expected))


def _compare(key, actual, expected, bound) -> tuple[str | None, float]:
    """Return a failure description (or None) and the worst difference in bounds."""
    actual = np.asarray(actual)
    kind = expected.dtype.kind
    if actual.shape != expected.shape:
        return f"shape {actual.shape}, stored {expected.shape}", np.inf
    if kind in "US" and actual.dtype.kind == kind:
        pass  # string width is not part of the value
    elif actual.dtype != expected.dtype:
        return f"dtype {actual.dtype}, stored {expected.dtype}", np.inf
    if kind in "biuUS":
        wrong = int(np.count_nonzero(actual != expected))
        return (f"{wrong} exact mismatches" if wrong else None), float(wrong)
    if kind in "mM":
        wrong = int(np.count_nonzero(actual.view("i8") != expected.view("i8")))
        return (f"{wrong} exact mismatches" if wrong else None), float(wrong)
    if kind not in "fc":
        raise TypeError(f"stored key {key!r} has unsupported dtype {expected.dtype}")
    finite = np.isfinite(actual) & np.isfinite(expected)
    problems, ratio = [], 0.0
    wrong = int(np.count_nonzero(~finite & ~_same_values(actual, expected)))
    if wrong:
        problems.append(f"{wrong} non-finite or mismatched non-finite entries")
        ratio = np.inf
    worst = float(np.max(np.abs(actual[finite] - expected[finite]), initial=0.0))
    stored_finite = np.isfinite(expected)
    peak = np.max(np.abs(expected[stored_finite]), initial=0.0)
    allowed = bound(peak.astype(expected.real.dtype))
    if not 0 <= allowed < np.inf:
        raise ValueError(f"the bound of {key!r} is {allowed}, and it has to be finite")
    shift = worst / allowed if allowed > 0 else (0.0 if worst == 0 else np.inf)
    if shift > 1:
        problems.append(f"{worst:.3e} against bound {allowed:.3e}")
    return ("; ".join(problems) or None), max(ratio, shift)


def _write(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    """Write a compressed ``.npz`` at exactly ``path``, whatever the keys are called.

    ``np.savez_compressed`` takes the keys as keywords, so a key named ``file`` collides
    with its own argument, and it appends ``.npz`` to a path without that suffix.
    """
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for key, value in arrays.items():
            with archive.open(f"{key}.npy", "w", force_zip64=True) as member:
                np.lib.format.write_array(member, value, allow_pickle=False)


def stored_reference(
    path: str | os.PathLike,
    lane: "str | np.dtype | type | None",
    values: Mapping[str, object],
    bounds: "Bound | Callable[[str], Bound]",
    regen_env: str,
) -> dict[str, float]:
    """Check outputs against the stored values of the running precision lane.

    The file holds one key set per lane, stored as ``"<lane>/<key>"`` with the lane
    named as the pytest precision plugin names it (``float32`` or ``float64``).
    Integer, boolean, string and datetime leaves compare exactly (string width is
    ignored). Floating leaves compare against the
    bound of their key, applied to the largest finite magnitude of the stored array;
    non-finite entries must match in position and value (NaN equals NaN). Every
    key is checked before the call fails, and the failure lists each failing key
    with its worst difference.

    Setting the environment variable ``regen_env`` to ``1`` first rewrites the keys
    of this lane from ``values`` (compressed) and leaves every other lane in the file
    untouched. Only ``1`` regenerates; any other non-empty value raises.

    Args:
        path: ``.npz`` file of stored references.
        lane: Running lane: a name, dtype or the ``precision`` fixture's value. None
            for a file that holds a single lane with unprefixed keys, which
            regeneration then replaces whole.
        values: Computed outputs by key, without the lane prefix.
        bounds: A :class:`PeakUlps` or :class:`PeakRtol` for every float key, or a
            function from key to that bound. State the basis of each bound in the
            test's docstring.
        regen_env: Name of the environment variable that regenerates the lane.

    Every passing call also records its worst ratio per file and lane; the pytest
    precision plugin prints them in a "stored references" section of the terminal
    summary, so the margin of a passing run is visible in CI logs.

    Returns:
        Each float or integer key's worst difference in units of its bound (the
        count of mismatches for an integer key); every entry is at most one.

    Raises:
        TypeError: If ``bounds`` is neither a bound nor a function.
        ValueError: If ``regen_env`` is set to anything but ``1`` or the empty string,
            or if a bound is negative or not finite.
        AssertionError: If keys are missing or extra, if there are none, or if any leaf
            leaves its bound.
    """
    if not isinstance(bounds, PeakUlps | PeakRtol) and not callable(bounds):
        raise TypeError(
            "bounds must be a PeakUlps, a PeakRtol or a function from key to one of "
            f"them, not {type(bounds).__name__}"
        )
    path = Path(path)
    name = _lane_name(lane)
    prefix = "" if name is None else f"{name}/"
    computed = {f"{prefix}{key}": np.asarray(value) for key, value in values.items()}
    regen = os.environ.get(regen_env, "")
    if regen not in ("", "1"):
        raise ValueError(
            f"{regen_env}={regen!r}: set it to 1 to regenerate or leave it unset"
        )
    if regen == "1":
        kept = {}
        if path.exists() and name is not None:
            with np.load(path) as old:
                kept = {k: old[k] for k in old.files if not k.startswith(prefix)}
        path.parent.mkdir(parents=True, exist_ok=True)
        _write(path, {**kept, **computed})
    pick = (
        bounds
        if callable(bounds) and not isinstance(bounds, PeakUlps | PeakRtol)
        else None
    )
    failures, ratios = [], {}
    with np.load(path) as stored:
        expected = {k for k in stored.files if k.startswith(prefix)}
        if not expected | computed.keys():
            raise AssertionError(f"{path.name} gives nothing to compare")
        for key in sorted(expected | computed.keys()):
            short = key.removeprefix(prefix)
            if key not in expected:
                failures.append(f"{short}: computed but not stored")
            elif key not in computed:
                failures.append(f"{short}: stored but not computed")
            else:
                bound = pick(short) if pick else bounds
                problem, ratios[short] = _compare(
                    short, computed[key], stored[key], bound
                )
                if problem:
                    failures.append(
                        f"{short}: {problem} (worst {ratios[short]:.3g} bounds)"
                    )
    if failures:
        where = f"{path.name}" + ("" if name is None else f" lane {name}")
        raise AssertionError(
            f"{len(failures)} of {len(expected | computed.keys())} keys left the "
            "stored reference "
            f"({where}):\n" + "\n".join(failures)
        )
    record(str(path), name, ratios)
    return ratios
