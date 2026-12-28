"""Stored-reference helper: exact ints, per-key bounds, all-key reports, regen."""

import zipfile

import numpy as np
import pytest

from hwoutils.testing import PeakRtol, PeakUlps, _stored_report, stored_reference, ulps

pytest_plugins = ["pytester"]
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
    """Fails if an integer or boolean leaf is allowed any difference, or its order."""
    values = _values(precision, n=np.array([1, 3, 2]), flag=np.array([True, True]))
    with pytest.raises(AssertionError) as error:
        stored_reference(store, precision, values, PeakUlps(10**6), ENV)
    assert "n: 2 exact mismatches" in str(error.value)
    assert "flag: 1 exact mismatches" in str(error.value)


def _bound_probe(store, precision, bound, allowed):
    """Pass at 0.95 of the bound and fail at 1.1 of it, so a wrong bound shows."""
    inside = _values(precision, x=np.array([1.0, 2.0, 4.0 + 0.95 * allowed], precision))
    stored_reference(store, precision, inside, bound, ENV)
    outside = _values(precision, x=np.array([1.0, 2.0, 4.0 + 1.1 * allowed], precision))
    with pytest.raises(AssertionError, match="x: "):
        stored_reference(store, precision, outside, bound, ENV)


def test_ulps_bound_is_the_ulps_of_the_peak(store, precision):
    """Fails if a shift of 0.95 of the ulps bound fails or 1.1 of it passes."""
    allowed = float(ulps(100, np.asarray(4.0, precision)))
    _bound_probe(store, precision, PeakUlps(100), allowed)


def test_ulps_are_those_of_the_stored_precision(tmp_path):
    """Fails if a float64 output is held to the rounding of a float32 lane.

    One ULP of 1 is 2**-52 in float64 and 2**-23 in float32. The change of 2**-30 lies
    between the two.
    """
    path = tmp_path / "host.npz"
    np.savez(path, v=np.float64(1.0))
    stored_reference(path, None, {"v": np.float64(1 + 2**-52)}, PeakUlps(1), ENV)
    with pytest.raises(AssertionError, match="v: "):
        stored_reference(path, None, {"v": np.float64(1 + 2**-30)}, PeakUlps(1), ENV)


def test_relative_bound_scales_with_the_peak(store, precision):
    """Fails if a shift of 0.95 of the relative bound fails or 1.1 of it passes."""
    # tol: algorithm, 2% of peak
    _bound_probe(store, precision, PeakRtol(0.02), 0.02 * 4.0)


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


def test_every_key_of_a_file_without_lanes_is_checked(tmp_path):
    """Fails if a stored key with a slash in it can go missing without a word."""
    path = tmp_path / "one.npz"
    values = {"a": np.array(1), "camera/gain": np.array(2)}
    np.savez(path, **values)
    stored_reference(path, None, values, PeakUlps(1), ENV)
    with pytest.raises(AssertionError, match="camera/gain: stored but not computed"):
        stored_reference(path, None, {"a": np.array(1)}, PeakUlps(1), ENV)


def test_a_comparison_of_nothing_fails(store):
    """Fails if a lane that the file does not hold passes with no outputs."""
    with pytest.raises(AssertionError, match="nothing to compare"):
        stored_reference(store, "float16", {}, PeakUlps(1), ENV)


def test_shape_dtype_and_key_set_must_match(store, precision):
    """Fails if a wrong shape, a narrower dtype or an extra or missing key passes."""
    values = _values(
        precision, x=np.zeros(2, precision), n=np.array([1, 2, 3], np.int32)
    )
    values["extra"] = np.zeros(1)
    del values["flag"]
    with pytest.raises(AssertionError) as error:
        stored_reference(store, precision, values, PeakUlps(4), ENV)
    text = str(error.value)
    assert "x: shape (2,), stored (3,)" in text
    assert "n: dtype int32, stored int64" in text
    assert "extra: computed but not stored" in text
    assert "flag: stored but not computed" in text
    assert text.startswith("4 of 4 keys left the stored reference")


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
    bad = _values(precision, x=np.array([1.0, 2.0, 5.0], precision))
    with pytest.raises(AssertionError):
        stored_reference(store, precision, bad, PeakUlps(4), ENV)
    monkeypatch.setenv(ENV, "")
    with pytest.raises(AssertionError):
        stored_reference(store, precision, bad, PeakUlps(4), ENV)
    assert np.load(store)[f"{precision.name}/x"][2] == 4.0


@pytest.mark.parametrize("value", ["0", "true", "yes", "2"])
def test_a_regeneration_value_other_than_one_raises(
    store, precision, monkeypatch, value
):
    """Fails if a typo in the variable is silent or rewrites the file."""
    monkeypatch.setenv(ENV, value)
    with pytest.raises(ValueError, match=ENV):
        stored_reference(store, precision, _values(precision), PeakUlps(4), ENV)
    assert np.load(store)[f"{precision.name}/x"][2] == 4.0


def test_single_lane_file_has_unprefixed_keys(tmp_path, monkeypatch):
    """Fails if a lane of None reads prefixed keys or regeneration keeps stale keys."""
    path = tmp_path / "single.npz"
    # A stored-only key must be reported without loading its object array.
    np.savez(path, a=np.array([1.0, 2.0]), stale=np.array([None]))
    with pytest.raises(AssertionError, match="stale: stored but not computed"):
        stored_reference(path, None, {"a": np.array([1.0, 2.0])}, PeakUlps(4), ENV)
    monkeypatch.setenv(ENV, "1")
    stored_reference(path, None, {"a": np.array([1.0, 3.0])}, PeakUlps(4), ENV)
    monkeypatch.delenv(ENV)
    assert np.load(path).files == ["a"]
    stored_reference(path, None, {"a": np.array([1.0, 3.0])}, PeakUlps(4), ENV)


def test_strings_and_other_non_numeric_leaves_compare_exactly(tmp_path):
    """Fails if a string or datetime leaf is rejected, ignored or compared loosely."""
    path = tmp_path / "text.npz"
    stored = {
        "names": np.array(["a", "bc"]),
        "raw": np.array([b"x", b"yz"]),
        "when": np.array(["2026-01-01"], "datetime64[D]"),
    }
    np.savez(path, **stored)
    ratios = stored_reference(path, None, dict(stored), PeakUlps(4), ENV)
    assert ratios == {"names": 0.0, "raw": 0.0, "when": 0.0}
    wider = {**stored, "names": np.array(["a", "bc"], "U9")}
    stored_reference(path, None, wider, PeakUlps(4), ENV)  # width is not a value
    changed = {
        "names": np.array(["a", "bd"]),
        "raw": np.array([b"x", b"yz"]),
        "when": np.array(["2026-01-02"], "datetime64[D]"),
    }
    with pytest.raises(AssertionError) as error:
        stored_reference(path, None, changed, PeakUlps(4), ENV)
    assert "names: 1 exact mismatches" in str(error.value)
    assert "when: 1 exact mismatches" in str(error.value)
    assert "raw" not in str(error.value)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex128])
def test_non_finite_entries_match_by_position_and_value(tmp_path, dtype, recwarn):
    """Fails if inf or NaN cannot be pinned, mismatches pass, or the peak counts inf."""
    path = tmp_path / "inf.npz"
    stored = np.array([1.0, np.inf, -np.inf, np.nan, 4.0]).astype(dtype)
    np.savez(path, v=stored)
    stored_reference(path, None, {"v": stored.copy()}, PeakUlps(4), ENV)
    # The bound comes from the finite peak, 4, not from the infinite entries.
    allowed = 100 * np.finfo(dtype).eps * 4.0
    near = stored.copy()
    near[4] += 0.95 * allowed
    stored_reference(path, None, {"v": near}, PeakUlps(100), ENV)
    near[4] = stored[4] + 1.1 * allowed
    with pytest.raises(AssertionError, match="v: "):
        stored_reference(path, None, {"v": near}, PeakUlps(100), ENV)
    for index, replacement in ((1, -np.inf), (2, np.inf), (3, np.inf), (0, np.nan)):
        wrong = stored.copy()
        wrong[index] = replacement
        with pytest.raises(AssertionError, match="non-finite"):
            stored_reference(path, None, {"v": wrong}, PeakRtol(1.0), ENV)
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]


def test_regeneration_is_compressed_and_keeps_awkward_names(tmp_path, monkeypatch):
    """Fails if regeneration is uncompressed, drops a key named file or the suffix."""
    path = tmp_path / "ref"  # no .npz suffix
    values = {"file": np.zeros(10_000), "allow_pickle": np.arange(3)}
    monkeypatch.setenv(ENV, "1")
    stored_reference(path, None, values, PeakUlps(4), ENV)
    monkeypatch.delenv(ENV)
    assert path.exists()
    assert not path.with_suffix(".npz").exists()
    with zipfile.ZipFile(path) as archive:
        sizes = {i.filename: i for i in archive.infolist()}
    assert sizes["file.npy"].compress_size < sizes["file.npy"].file_size // 10
    stored_reference(path, None, values, PeakUlps(4), ENV)


@pytest.mark.parametrize("bad", [1e-6, 4, None, "ulps"])
def test_a_bound_that_is_not_a_bound_raises_a_clear_error(store, precision, bad):
    """Fails if a bare number or other non-bound gives an obscure error."""
    with pytest.raises(TypeError, match=r"PeakUlps.*PeakRtol"):
        stored_reference(store, precision, _values(precision), bad, ENV)


@pytest.mark.parametrize("rtol", [np.inf, np.nan, -0.1])
def test_a_bound_that_no_difference_can_leave_is_refused(store, precision, rtol):
    """Fails if a bound without an end lets a change of sign pass."""
    turned = _values(precision, x=-np.array([1.0, 2.0, 4.0], precision))
    with pytest.raises(ValueError, match="has to be finite"):
        stored_reference(store, precision, turned, PeakRtol(rtol), ENV)


_REPORT_TESTS = """
import numpy as np
from hwoutils.testing import PeakUlps, stored_reference

def test_a(tmp_path, precision):
    path = tmp_path / "ref.npz"
    np.savez(path, **{f"{precision.name}/x": np.array([1.0, 2.0, 4.0], precision),
                      f"{precision.name}/y": np.array([1.0, 2.0, 4.0], precision)})
    base = np.array([1.0, 2.0, 4.0], precision)
    one = np.spacing(base[-1])
    x = base + np.array([0, 0, 1]) * one
    stored_reference(path, precision, {"x": x, "y": base}, PeakUlps(4), "REGEN")
"""


@pytest.mark.parametrize("xdist", [False, True])
def test_pass_reports_worst_ratio_per_file_and_lane(pytester, monkeypatch, xdist):
    """Fails if a green run hides the worst ratio or prints when nothing ran."""
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    pytester.makepyfile(test_report=_REPORT_TESTS, test_quiet="def test_b(): pass")
    args = ["-p", "hwoutils.testing.precision", "--precision=float64"]
    if xdist:
        monkeypatch.delenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD")
        args += ["-n", "2", "-p", "xdist"]
    result = pytester.runpytest_subprocess(*args, "test_report.py")
    result.assert_outcomes(passed=1)
    result.stdout.fnmatch_lines(
        ["*stored references*", "*ref.npz  float64   worst 0.25 of bound  (key x)"]
    )
    quiet = pytester.runpytest_subprocess(*args[:3], "test_quiet.py")
    quiet.assert_outcomes(passed=1)
    assert "stored references" not in quiet.stdout.str()


def test_the_worst_of_all_workers_is_kept(monkeypatch):
    """Fails if the summary shows the ratio of the worker that ended last."""
    monkeypatch.setattr(_stored_report, "_WORST", {})
    for ratio, key in ((0.5, "a"), (0.9, "b"), (0.1, "c")):
        _stored_report.merge([["ref.npz", "float64", ratio, key]])
    assert _stored_report.export() == [["ref.npz", "float64", 0.9, "b"]]
