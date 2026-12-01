"""Stored-reference helper: exact ints, per-key bounds, all-key reports, regen."""

import numpy as np
import pytest

from hwoutils.testing import PeakRtol, PeakUlps, stored_reference, ulps

ENV = "HWOUTILS_TEST_REGEN"


@pytest.fixture
def store(tmp_path, precision):
    """A file with this lane's keys and an unrelated lane's keys."""
    other = "float32" if precision == np.float64 else "float64"
    path = tmp_path / "ref.npz"
    np.savez(
        path,
        **{
            f"{precision.name}/x": np.array([1.0, 2.0, 4.0], precision),
            f"{precision.name}/n": np.array([1, 2, 3]),
            f"{precision.name}/flag": np.array([True, False]),
            f"{other}/x": np.array([9.0], other),
        },
    )
    return path


def _values(precision, **change):
    out = {
        "x": np.array([1.0, 2.0, 4.0], precision),
        "n": np.array([1, 2, 3]),
        "flag": np.array([True, False]),
    }
    out.update(change)
    return out


def test_matching_values_pass_and_report_zero(store, precision):
    """Fails if identical outputs do not pass or report a nonzero difference."""
    ratios = stored_reference(store, precision, _values(precision), PeakUlps(4), ENV)
    assert ratios == {"x": 0.0, "n": 0.0, "flag": 0.0}


def test_lane_accepts_a_name_or_a_dtype(store, precision):
    """Fails if the lane cannot be given as a string, dtype or scalar type."""
    for lane in (precision.name, precision, precision.type):
        stored_reference(store, lane, _values(precision), PeakUlps(4), ENV)


def test_integers_and_booleans_compare_exactly(store, precision):
    """Fails if an integer or boolean leaf is allowed any difference."""
    values = _values(precision, n=np.array([1, 2, 4]), flag=np.array([True, True]))
    with pytest.raises(AssertionError) as error:
        stored_reference(store, precision, values, PeakUlps(10**6), ENV)
    assert "n: 1 exact mismatches" in str(error.value)
    assert "flag: 1 exact mismatches" in str(error.value)


def test_ulps_bound_is_the_ulps_of_the_peak(store, precision):
    """Fails if a shift just inside the ulps bound fails or one just outside passes."""
    bound = float(ulps(4, np.asarray(4.0, precision)))
    inside = _values(precision, x=np.array([1.0, 2.0, 4.0 + 0.9 * bound], precision))
    stored_reference(store, precision, inside, PeakUlps(4), ENV)
    outside = _values(precision, x=np.array([1.0, 2.0, 4.0 + 3.0 * bound], precision))
    with pytest.raises(AssertionError, match="x: "):
        stored_reference(store, precision, outside, PeakUlps(4), ENV)


def test_relative_bound_scales_with_the_peak(store, precision):
    """Fails if a stated relative bound is not applied to the peak of the key."""
    shifted = _values(precision, x=np.array([1.0, 2.0, 4.0 + 0.04], precision))
    stored_reference(
        store, precision, shifted, PeakRtol(0.02), ENV
    )  # tol: algorithm, 2% of peak
    with pytest.raises(AssertionError):
        stored_reference(
            store, precision, shifted, PeakRtol(0.005), ENV
        )  # tol: algorithm, 0.5% of peak


def test_bounds_may_depend_on_the_key(store, precision):
    """Fails if a function from key to bound is not consulted per key."""
    shifted = _values(precision, x=np.array([1.0, 2.0, 4.0 + 0.04], precision))

    def loose_x(key):
        return (
            PeakRtol(0.02) if key == "x" else PeakUlps(1)
        )  # tol: algorithm, 2% of peak

    stored_reference(store, precision, shifted, loose_x, ENV)
    with pytest.raises(AssertionError):
        stored_reference(store, precision, shifted, lambda key: PeakUlps(1), ENV)


def test_every_key_is_checked_and_reported_in_units_of_its_bound(store, precision):
    """Fails if checking stops at the first bad key or the report omits a key."""
    values = _values(
        precision, x=np.array([1.0, 2.0, 4.5], precision), n=np.array([0, 2, 3])
    )
    with pytest.raises(AssertionError) as error:
        stored_reference(
            store, precision, values, PeakRtol(0.05), ENV
        )  # tol: algorithm, 5% of peak
    text = str(error.value)
    assert text.startswith("2 of 3 keys left the stored reference")
    assert "x: " in text
    assert "(worst 2.5 bounds)" in text  # 0.5 against 0.05 * 4 = 0.2
    assert "n: 1 exact mismatches" in text
    assert "flag" not in text


def test_shape_dtype_and_key_set_must_match(store, precision):
    """Fails if a wrong shape or dtype, an extra or missing key goes unreported."""
    values = _values(precision, x=np.zeros(2, precision), n=np.array([1, 2, 3.0]))
    values["extra"] = np.zeros(1)
    del values["flag"]
    with pytest.raises(AssertionError) as error:
        stored_reference(store, precision, values, PeakUlps(4), ENV)
    text = str(error.value)
    assert "x: shape (2,), stored (3,)" in text
    assert "n: dtype float64, stored int64" in text
    assert "extra: computed but not stored" in text
    assert "flag: stored but not computed" in text


def test_nan_fails(store, precision):
    """Fails if a NaN in a computed output passes any bound."""
    values = _values(precision, x=np.array([1.0, np.nan, 4.0], precision))
    with pytest.raises(AssertionError, match="x: "):
        stored_reference(
            store, precision, values, PeakRtol(0.5), ENV
        )  # tol: algorithm, half of peak


def test_regeneration_rewrites_only_the_running_lane(store, precision, monkeypatch):
    """Fails if regeneration drops or alters another lane, or leaves this lane stale."""
    other = "float32" if precision == np.float64 else "float64"
    before = np.load(store)[f"{other}/x"]
    new = _values(precision, x=np.array([7.0, 8.0], precision))
    new["fresh"] = np.array([5])
    monkeypatch.setenv(ENV, "1")
    stored_reference(store, precision, new, PeakUlps(4), ENV)
    monkeypatch.delenv(ENV)
    with np.load(store) as stored:
        assert set(stored.files) == {
            f"{precision.name}/{k}" for k in ("x", "n", "flag", "fresh")
        } | {f"{other}/x"}
        np.testing.assert_array_equal(stored[f"{other}/x"], before)
        assert stored[f"{other}/x"].dtype == before.dtype
    stored_reference(store, precision, new, PeakUlps(4), ENV)


def test_nothing_is_written_unless_the_variable_is_one(store, precision, monkeypatch):
    """Fails if a differing run rewrites the file without the variable set to 1."""
    monkeypatch.setenv(ENV, "0")
    bad = _values(precision, x=np.array([1.0, 2.0, 5.0], precision))
    with pytest.raises(AssertionError):
        stored_reference(store, precision, bad, PeakUlps(4), ENV)
    assert np.load(store)[f"{precision.name}/x"][2] == 4.0


def test_single_lane_file_has_unprefixed_keys(tmp_path, monkeypatch):
    """Fails if a lane of None reads prefixed keys or regeneration keeps stale keys."""
    path = tmp_path / "single.npz"
    np.savez(path, a=np.array([1.0, 2.0]), stale=np.array([1]))
    with pytest.raises(AssertionError, match="stale: stored but not computed"):
        stored_reference(path, None, {"a": np.array([1.0, 2.0])}, PeakUlps(4), ENV)
    monkeypatch.setenv(ENV, "1")
    stored_reference(path, None, {"a": np.array([1.0, 3.0])}, PeakUlps(4), ENV)
    monkeypatch.delenv(ENV)
    assert np.load(path).files == ["a"]
    stored_reference(path, None, {"a": np.array([1.0, 3.0])}, PeakUlps(4), ENV)
