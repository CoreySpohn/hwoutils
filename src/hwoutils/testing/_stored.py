"""Compare a computation with outputs stored in an ``.npz`` file."""

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hwoutils.testing._numerical import ulps


@dataclass(frozen=True)
class PeakUlps:
    """Allow ``n`` rounding operations at the peak magnitude of a stored key.

    Attributes:
        n: Number of rounding operations, as in :func:`hwoutils.testing.ulps`.
    """

    n: int

    def __call__(self, peak: np.generic) -> float:
        """Return the absolute bound for a key.

        Args:
            peak: Largest magnitude of the stored array, in its dtype.

        Returns:
            The absolute bound.
        """
        return float(ulps(self.n, peak))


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


def _compare(key, actual, expected, bound) -> tuple[str | None, float]:
    """Return a failure description (or None) and the worst difference in bounds."""
    actual = np.asarray(actual)
    if actual.shape != expected.shape:
        return f"shape {actual.shape}, stored {expected.shape}", np.inf
    if actual.dtype != expected.dtype:
        return f"dtype {actual.dtype}, stored {expected.dtype}", np.inf
    if expected.dtype.kind in "biu":
        wrong = int(np.count_nonzero(actual != expected))
        return (f"{wrong} exact mismatches" if wrong else None), float(wrong)
    if expected.dtype.kind not in "fc":
        raise TypeError(f"stored key {key!r} has unsupported dtype {expected.dtype}")
    diff = np.abs(actual - expected)
    worst = float(np.max(diff, initial=0.0))
    peak = np.max(np.abs(expected), initial=0.0).astype(expected.real.dtype)
    allowed = bound(peak)
    if np.isnan(worst):
        return "not a number where the stored value is finite", np.inf
    ratio = worst / allowed if allowed > 0 else (0.0 if worst == 0 else np.inf)
    return (f"{worst:.3e} against bound {allowed:.3e}" if ratio > 1 else None), ratio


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
    Integer and boolean leaves compare exactly. Floating leaves compare against the
    bound of their key, applied to the largest magnitude of the stored array. Every
    key is checked before the call fails, and the failure lists each failing key
    with its worst difference.

    Setting the environment variable ``regen_env`` to ``1`` first rewrites the keys
    of this lane from ``values`` and leaves every other lane in the file untouched.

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

    Returns:
        Each float or integer key's worst difference in units of its bound (the
        count of mismatches for an integer key); every entry is at most one.

    Raises:
        AssertionError: If keys are missing or extra, or any leaf leaves its bound.
    """
    path = Path(path)
    name = _lane_name(lane)
    prefix = "" if name is None else f"{name}/"
    computed = {f"{prefix}{key}": np.asarray(value) for key, value in values.items()}
    if os.environ.get(regen_env) == "1":
        kept = {}
        if path.exists() and name is not None:
            with np.load(path) as old:
                kept = {k: old[k] for k in old.files if not k.startswith(prefix)}
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **kept, **computed)
    with np.load(path) as stored:
        expected = {
            k: stored[k]
            for k in stored.files
            if k.startswith(prefix) and (name is not None or "/" not in k)
        }
    pick = (
        bounds
        if callable(bounds) and not isinstance(bounds, PeakUlps | PeakRtol)
        else None
    )
    failures, ratios = [], {}
    for key in sorted(set(expected) | set(computed)):
        short = key.removeprefix(prefix)
        if key not in expected:
            failures.append(f"{short}: computed but not stored")
        elif key not in computed:
            failures.append(f"{short}: stored but not computed")
        else:
            bound = pick(short) if pick else bounds
            problem, ratios[short] = _compare(
                short, computed[key], expected[key], bound
            )
            if problem:
                failures.append(
                    f"{short}: {problem} (worst {ratios[short]:.3g} bounds)"
                )
    if failures:
        where = f"{path.name}" + ("" if name is None else f" lane {name}")
        raise AssertionError(
            f"{len(failures)} of {len(ratios)} keys left the stored reference "
            f"({where}):\n" + "\n".join(failures)
        )
    return ratios
