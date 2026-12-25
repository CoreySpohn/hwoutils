"""Contract tests for the leaf converters, checks, host grid and pytest plugin.

Truth sources are dtype and type identities and the documented integer ranges,
so every comparison is exact. Classes that stand in for an owned library or a
third-party package set ``__module__`` to a name in that package; the checks
decide ownership from module names, so the stand-ins exercise the same path.
"""

import json
import os
import subprocess
import sys

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hwoutils import PrecisionError, like, precision_of
from hwoutils.jax_config import float_dtype
from hwoutils.leaves import (
    HostGrid,
    HostTable,
    as_bulk_leaf,
    as_complex_leaf,
    as_float64,
    as_float_leaf,
    as_leaf,
    canonical,
    check_tree,
    holds_tracer,
    is_concrete,
    is_foreign,
    is_none,
    is_owned,
    optional,
    refuse_if,
    require_increasing,
    require_index,
    require_range,
    require_tree,
)

pytest_plugins = ["pytester"]


class Held(eqx.Module):
    """An owned Module whose single field stores what it is given."""

    __module__ = "skyscapes._standin"
    value: object


class Cube(eqx.Module):
    """An owned Module with a declared bulk field."""

    __module__ = "skyscapes._standin"
    cube: jax.Array = eqx.field(converter=as_bulk_leaf)


class ForeignInterpolator(eqx.Module):
    """Stands in for a third-party interpolator holding a Python bool leaf."""

    __module__ = "interpax._standin"
    x: jax.Array
    extrap: bool


class OwnedBase(eqx.Module):
    """Stands in for an owned abstract class."""

    __module__ = "skyscapes._standin"
    value: eqx.AbstractVar[object]


class UserSubclass(OwnedBase):
    """A user's subclass of the owned abstract class, defined in user code."""

    value: object


class UserModule(eqx.Module):
    """A user's Module with no owned base."""

    value: object


def _strong(x, dtype):
    return isinstance(x, jax.Array) and x.dtype == dtype and not x.weak_type


def test_float_dtype_follows_lane(precision):
    """The default dtype agrees with the selected lane."""
    assert float_dtype() == precision


def test_as_float_leaf_is_strong_and_active(precision):
    """Exact type and dtype basis (test a).

    Fails if a NumPy, list, NumPy scalar, Python int or weak input keeps its
    own dtype or weak type, or if complex input is accepted on a real field.
    """
    x64 = precision == np.float64
    inputs = [
        np.array([1.0, 2.0]),
        [1.0, 2.0],
        np.float64(1.5),
        3,
        jnp.asarray(1.0),
        np.array([1.0, 2.0], dtype=np.float32),
        jnp.float16(1),
        jnp.bfloat16(1),
    ]
    for value in inputs:
        assert _strong(as_float_leaf(value), float_dtype()), value
    with pytest.raises(TypeError, match="complex"):
        as_float_leaf(np.array([1 + 1j]))
    assert _strong(
        as_complex_leaf([1 + 1j]), np.dtype(np.complex128 if x64 else np.complex64)
    )


def test_as_leaf_keeps_kind_and_refuses_wrap(precision):
    """Exact kind basis and the int32 range (test b).

    Fails if integers or booleans become floats, or if 3e9 is wrapped to
    -1294967296 under x32 instead of refused.
    """
    x64 = precision == np.float64
    assert _strong(as_leaf(np.array([1, 2])), np.dtype(np.int64 if x64 else np.int32))
    assert _strong(as_leaf(np.array([True])), np.dtype(np.bool_))
    assert _strong(as_leaf(True), np.dtype(np.bool_))
    assert _strong(as_leaf(jnp.asarray(2)), np.dtype(np.int64 if x64 else np.int32))
    assert _strong(as_leaf(np.array([1.5])), float_dtype())
    big = np.array([3_000_000_000], dtype=np.int64)
    if x64:
        assert int(as_leaf(big)[0]) == 3_000_000_000
    else:
        with pytest.raises(ValueError, match="do not fit int32"):
            as_leaf(big)
        with pytest.raises(ValueError, match="do not fit int32"):
            as_leaf(3_000_000_000)


def test_check_tree_finds_each_violation_once():
    """Exact count basis (test c).

    One violation each for a NumPy array, a NumPy scalar, a Python float, a
    weak scalar; none after ``canonical``.
    Fails if any kind is missed or counted twice, or if ``canonical`` leaves
    one behind.
    """
    bad = [
        np.ones(2),
        np.float64(1.0),
        1.0,
        jnp.asarray(1.0),
    ]
    reasons = [
        "NumPy leaf",
        "NumPy leaf",
        "Python number leaf",
        "weakly typed leaf",
    ]
    for value, reason in zip(bad, reasons, strict=True):
        found = check_tree(Held(value))
        assert [v.reason for v in found] == [reason], value
        assert found[0].path == ".value"
        assert check_tree(canonical(Held(value))) == ()


def test_numpy_leaf_in_float32_model():
    """The NumPy violation reaches the entry point with its full field path."""
    model = Held((jnp.float32(1), np.ones(2, dtype=np.float64)))
    assert [(v.path, v.reason) for v in check_tree(model)] == [
        (".value[1]", "NumPy leaf")
    ]
    with pytest.raises(TypeError, match=r"\.value\[1\].*\(NumPy leaf\)"):
        require_tree(model)


def test_unavailable_strong_precision():
    """A wide array built in an earlier scope needs x64 on reconstruction."""
    with jax.enable_x64(True):
        real, field = jnp.float64(1), jnp.complex128(1j)
    with jax.enable_x64(False):
        for convert, value in [
            (as_float_leaf, real),
            (as_complex_leaf, real),
            (as_complex_leaf, field),
        ]:
            with pytest.raises(PrecisionError, match="x64"):
                convert(value)


def test_converter_preserves_strong_arrays_and_tracers(precision):
    """Strong fields retain their dtype when an Equinox model is rebuilt."""
    x64 = precision == np.float64
    for fn, dtype in [(as_float_leaf, jnp.float32), (as_complex_leaf, jnp.complex64)]:
        value = jnp.ones(2, dtype=dtype)
        assert _strong(fn(value), dtype)
        assert _strong(jax.jit(fn)(value), dtype)
    assert _strong(as_complex_leaf(jnp.float32(3)), np.complex64)
    with pytest.raises(TypeError, match="complex"):
        jax.jit(lambda x: as_float_leaf([x, x]))(jnp.complex64(1j))
    for dtype in ["int32", "unrecognized"]:
        with pytest.raises(PrecisionError, match="Expected float32 or float64"):
            canonical(1.0, precision=dtype)
    assert _strong(
        as_complex_leaf(np.complex64(3j)), np.complex128 if x64 else np.complex64
    )
    assert (
        jax.jit(lambda x: as_float_leaf([x, x]))(jnp.float32(1)).dtype == float_dtype()
    )


class _OptionalCube(eqx.Module):
    """An owned Module with an optional declared bulk field."""

    __module__ = "skyscapes._standin"
    cube: jax.Array | None = eqx.field(converter=as_bulk_leaf)
    scale: jax.Array = eqx.field(converter=as_float_leaf)


def test_optional_bulk_field_keeps_none_and_its_waiver(precision):
    """Exact type basis. Fails if None becomes a NaN table, or if a narrow
    cube on an optional bulk field is reported as mixed precision."""
    assert _OptionalCube(None, 1.0).cube is None
    held = _OptionalCube(np.ones(2, dtype=np.float32), 1.0)
    assert held.cube.dtype == np.float32 and held.scale.dtype == precision
    assert check_tree(held) == ()


def test_bulk_reader_and_owner_precision(precision):
    """A narrow complex table keeps both components and follows its reader."""
    x64 = precision == np.float64
    data = np.array([1.25 - 0.5j], np.complex64)
    cube = Cube(data)
    tree = (cube, as_float_leaf(2.0), HostGrid([1.0]))
    assert _strong(cube.cube, np.complex64)
    assert precision_of(tree) == float_dtype()
    assert check_tree(tree) == ()
    require_tree(tree)
    read = like(cube.cube, tree)
    assert _strong(read, np.complex128 if x64 else np.complex64)
    np.testing.assert_array_equal(read, data)
    mask = eqx.tree_at(lambda module: module.cube, cube, np.array([True]))
    assert _strong(canonical(mask).cube, np.bool_)
    for table in (data, data.real):
        packed = Cube(table)
        mixed = (packed, packed.cube)
        for requested in (None, float_dtype()):
            stored, working = canonical(mixed, precision=requested)
            assert _strong(stored.cube, table.dtype)
            assert working.dtype == (
                read.dtype if np.iscomplexobj(table) else float_dtype()
            )
            np.testing.assert_array_equal(stored.cube, table)
        if x64:
            wide = Cube(
                table.astype(np.complex128 if np.iscomplexobj(table) else np.float64)
            )
            with jax.enable_x64(False):
                assert canonical(wide).cube.dtype == wide.cube.dtype
            narrowed = canonical(wide, precision="float32").cube
            assert _strong(narrowed, table.dtype)
            np.testing.assert_array_equal(narrowed, table)


def test_mixed_tree_and_explicit_canonical_round_trip(precision):
    """Exactly representable inputs survive a narrow and wide round trip."""
    x64 = precision == np.float64
    host = (np.array([1.25, -0.5]), np.array([-2.25 + 0.5j]), 7, True)
    narrow = canonical(host, precision="float32")
    assert [x.dtype.kind for x in narrow] == ["f", "c", "i", "b"]
    assert all(not x.weak_type for x in narrow)
    assert precision_of(narrow) == np.float32
    require_tree(narrow)
    if not x64:
        with pytest.raises(PrecisionError, match="x64"):
            canonical(narrow, precision="float64")
        return
    wide = canonical(narrow, precision="float64")
    assert _strong(wide[0], np.float64) and _strong(wide[1], np.complex128)
    for result, expected in zip(wide, host, strict=True):
        np.testing.assert_array_equal(result, expected)
    # Include the bottom of the float32 range, where a device cast can flush.
    tiny = float(np.finfo(np.float32).smallest_subnormal)
    values = np.array([complex(tiny, -tiny), complex(-0.0, 3.5)], np.complex128)
    for cast in [canonical, jax.jit(canonical, static_argnames="precision")]:
        packed = cast(jnp.asarray(values), precision="float32")
        restored = cast(packed, precision="float64")
        np.testing.assert_array_equal(
            np.asarray(restored).view(np.uint64), values.view(np.uint64)
        )
    # Between two of the smallest numbers the nearest one is taken, and the even one.
    between = tiny * np.array([1.6, -2.5, 3.5])
    np.testing.assert_array_equal(
        np.asarray(canonical(jnp.asarray(between), precision="float32")) / tiny,
        [2, -2, 4],
    )
    assert jax.grad(lambda x: canonical(x, precision="float64"))(jnp.float32(0)) == 1
    mixed = (narrow[0], wide[1])
    for check in [precision_of, check_tree, require_tree]:
        with pytest.raises(PrecisionError, match=r"canonical\(tree, precision="):
            check(mixed)
    for table in (narrow[0], (narrow[0], {"a": narrow[0]})):
        require_tree((table, wide[1]), bulk=("[0]",))
        assert check_tree((table, wide[1]), bulk=("[0]",)) == ()


def test_range_refusal_checks_each_component(precision):
    """A representable component cannot mask overflow or loss of the other."""
    x64 = precision == np.float64
    for value, message in [(1e100, "do not fit"), (1e-100, "underflow")]:
        for data in [np.array([value]), np.array([complex(3, value)])]:
            inputs = [data, jnp.asarray(data)] if x64 else [data]
            if x64:
                with pytest.raises(ValueError, match=message):
                    canonical(Cube(data), precision="float32")
            for value_to_cast in inputs:
                with pytest.raises(ValueError, match=message):
                    canonical(value_to_cast, precision="float32")
            if not x64:
                for cast in [as_bulk_leaf, as_complex_leaf]:
                    with pytest.raises(ValueError, match=message):
                        cast(data)


def test_foreign_modules_are_not_entered():
    """Exact count basis (test c, third-party boundary).

    Fails if the check walks into a third-party Module (its Python bool leaf
    would be reported), or if ``canonical`` converts that leaf.
    """
    inner = ForeignInterpolator(jnp.ones(2), True)
    model = Held(inner)
    assert check_tree(model) == ()
    require_tree(model)
    assert canonical(model).value is inner
    assert is_foreign(inner)
    assert not is_foreign(eqx.Partial(print, 1.0))
    assert not is_foreign(jnp.asarray(1.0))
    alike = type("Law", (UserModule,), {"__module__": "equinoxtools.law"})
    assert not is_foreign(alike(np.ones(2)))
    custom = UserModule(np.ones(2))
    assert not is_foreign(custom)
    assert is_foreign(custom, [__name__])
    require_tree(custom, foreign=[__name__])
    assert canonical(custom, foreign=[__name__]) is custom


def test_ownership_is_decided_by_the_mro():
    """A user's subclass of an owned abstract class is owned.

    Fails if ownership is read from the class's own package.
    """
    assert is_owned(UserSubclass(1.0), {"skyscapes"})
    assert not is_owned(UserModule(1.0), {"skyscapes"})


@pytest.mark.parametrize("package", ["orbix", "priorities", "sinchole", "my_study"])
def test_a_check_and_a_refusal_enter_the_same_modules(package):
    """Both find a NumPy leaf inside a module of any package but a third party's.

    Fails if one of them keeps a list of packages of its own: a law of a package that
    the list does not name then passes with a leaf that the other refuses.
    """
    law = type("Law", (UserModule,), {"__module__": f"{package}._law"})(np.ones(2))
    assert [v.path for v in check_tree(Held(law))] == [".value.value"]
    with pytest.raises(TypeError, match=r"\.value\.value: ndarray float64"):
        require_tree(Held(law))
    assert check_tree(Held(law), foreign=[package]) == ()
    assert check_tree(Held(ForeignInterpolator(jnp.ones(2), True))) == ()


def test_host_grid_identity():
    """Exact digest basis (test e).

    Equal arrays compare and hash equal; one changed bit does not; the array
    is read-only and a tracer is refused. Fails if equality compares arrays
    loosely, if the stored array can be written, or if traced knots are kept.
    """
    values = np.array([400.0, 450.1, 520.3, 700.0])
    a, b = HostGrid(values), HostGrid(values.tolist())
    assert a == b and hash(a) == hash(b) and a.digest == b.digest
    moved = values.copy()
    moved[1] = np.nextafter(moved[1], np.inf)
    assert HostGrid(moved) != a
    assert HostGrid([-0.0, 1.0]) == HostGrid([0.0, 1.0])
    with pytest.raises(ValueError, match="read-only"):
        a.values[0] = 1.0
    values[0] = 1.0
    assert a.values[0] == 400.0
    assert np.asarray(a) is a.values
    assert np.asarray(a, dtype=np.float32).dtype == np.float32
    with pytest.raises(TypeError, match="concrete"):
        jax.jit(lambda x: HostGrid(x).digest)(jnp.ones(2))


def test_host_table_refuses_a_tracer():
    """Exact type basis. Fails if a traced value is kept as a host table."""
    with pytest.raises(TypeError, match="concrete"):
        jax.jit(lambda x: HostTable(x).digest)(jnp.ones((2, 2)))
    with pytest.raises(TypeError, match="concrete"):
        jax.jit(lambda x: HostTable([x, 1.0]).digest)(jnp.float32(1))


class _Rolls(np.ndarray):
    """An ndarray subclass registered as a pytree whose flatten builds a grid."""


jax.tree_util.register_pytree_node(
    _Rolls,
    lambda rolls: ((), HostGrid(rolls)),
    lambda grid, _: np.asarray(grid).view(_Rolls),
)


def test_host_table_does_not_walk_a_registered_array():
    """Exact basis. Fails if a host table walks an array as a pytree: the
    subclass's flatten builds a ``HostGrid`` of itself, so a walk recurses."""
    rolls = np.array([1.0, 2.0, 3.0]).view(_Rolls)
    assert HostGrid(rolls) == HostGrid([1.0, 2.0, 3.0])
    assert HostTable(rolls).shape == (3,)
    assert jax.tree.leaves(rolls) == []


def test_host_table_identity():
    """Exact digest basis: SHA-256 of dtype, shape and bytes.

    Equal values compare and hash equal; one ULP, another shape or another
    dtype does not. Fails if equality compares arrays loosely or ignores the
    shape or the dtype.
    """
    values = np.array([[400.0, 450.1], [520.3, np.inf]])
    a, b = HostTable(values), HostTable(values.tolist())
    assert a == b and hash(a) == hash(b) and a.digest == b.digest
    moved = values.copy()
    moved[0, 1] = np.nextafter(moved[0, 1], np.inf)
    assert HostTable(moved) != a
    assert HostTable(values.reshape(4)) != a
    assert HostTable(values, dtype=np.float32) != HostTable(values)
    assert HostTable(np.float32([1.0])).dtype == np.float32
    assert HostTable([1, 2]).dtype == np.float64
    assert HostTable([-0.0]) == HostTable([0.0])
    scalar = HostTable(2.5)
    assert scalar.shape == () and scalar.ndim == 0 and float(scalar) == 2.5
    assert isinstance(a[0], np.ndarray) and a.size == 4 and len(a) == 2
    with pytest.raises(ValueError, match="read-only"):
        a.values[0, 0] = 1.0
    for change in (lambda: setattr(a, "_sha", b""), lambda: delattr(a, "_sha")):
        with pytest.raises(AttributeError, match="immutable"):
            change()
    with pytest.raises(TypeError, match="real"):
        HostTable([1j])
    with pytest.raises(TypeError, match="only a 0-D"):
        float(HostTable([2.5]))


def test_host_table_compares_only_with_tables():
    """Exact basis. Fails if a table equals a scalar or an array of its values,
    or compares an array element by element."""
    table = HostTable([1.0, 2.0])
    assert (table == np.array([1.0, 2.0])) is False
    assert (table != np.array([1.0, 2.0])) is True
    assert (HostTable(2.0) == 2.0) is False
    assert (HostGrid([1.0, 2.0]) == table) is False
    assert (table != HostTable([1.0, 2.0])) is False
    assert (np.array([1.0, 2.0]) == table) is False
    assert (np.array([1.0, 2.0]) != table) is True
    assert (np.float64(2.0) == HostTable(2.0)) is False
    assert (np.float32(2.0) == HostTable(2.0, dtype=np.float32)) is False
    np.testing.assert_array_equal(np.asarray(table), [1.0, 2.0])
    assert bool(np.all(np.isfinite(table))) and np.sum(table) == 3.0


def test_host_table_refuses_lossy_narrowing():
    """Exact basis, as ``as_float_leaf``. Fails if a finite value narrows to
    infinity or a nonzero value to zero without an error."""
    with pytest.raises(ValueError, match="do not fit float32"):
        HostTable([1e39], dtype=np.float32)
    with pytest.raises(ValueError, match="underflow"):
        HostTable([1e-50], dtype=np.float32)
    kept = HostTable([np.inf, np.nan, 1.0], dtype=np.float32)
    assert kept.dtype == np.float32 and np.isinf(kept[0])


def test_host_table_nan_payloads_share_a_digest():
    """Exact digest basis. Two NaN bit patterns are one stored value.

    Fails if a NaN payload reaches the bytes that are hashed, which would give
    one declaration two identities.
    """
    quiet = np.array([np.nan, 1.0])
    payload = np.array([0x7FF8000000000001, 0x3FF0000000000000], dtype=np.uint64)
    other = payload.view(np.float64)
    assert quiet.tobytes() != other.tobytes()
    assert HostTable(other) == HostTable(quiet)
    assert HostTable(other).digest == HostTable(quiet).digest


class _Declared(eqx.Module):
    """An owned Module with a host declaration beside a working leaf."""

    __module__ = "hwoutils._standin"
    table: HostTable = eqx.field(static=True, converter=HostTable)
    scale: jax.Array = eqx.field(converter=as_float_leaf)


def test_static_host_table_is_no_leaf_and_compiles_once(precision):
    """Exact count basis: two equal tables are one static key.

    Built under the leaves contract plugin, which refuses a violation at
    construction. Fails if the table is a leaf, if ``check_tree`` flags it, or
    if ``eqx.filter_jit`` retraces for a second Module whose table is equal
    but not identical.
    """
    traces = []

    @eqx.filter_jit
    def scaled(module):
        traces.append(None)
        return module.scale * 2

    first = _Declared(np.array([[1.0, np.nan], [3.0, 4.0]]), 1.0)
    second = _Declared([[1.0, np.nan], [3.0, 4.0]], 2.0)
    assert check_tree(first) == ()
    leaves = jax.tree.leaves(first)
    assert len(leaves) == 1 and leaves[0] is first.scale
    assert canonical(first).table is first.table
    assert scaled(first).dtype == precision
    scaled(second)
    assert len(traces) == 1


def test_host_grid_and_table_digests_are_pinned():
    """Exact digest basis, pinned from the release before ``HostTable``.

    A ``HostGrid`` digest is the SHA-256 of its float64 bytes alone, so grids
    stored in caches and provenance stamps keep their identities. Fails if the
    grid digest takes the dtype or shape, or the table digest drops them.
    """
    grid = HostGrid([400.0, 450.1, 520.3, 700.0])
    assert grid.digest == "4d3c142a0e45d724"
    assert isinstance(grid, HostTable)
    assert HostTable(grid) != grid
    assert HostTable(grid).digest != grid.digest
    with pytest.raises(ValueError, match="finite 1D"):
        HostGrid([[1.0]])
    with pytest.raises(ValueError, match="finite 1D"):
        HostGrid([np.nan])


_PLUGIN_TESTS = """
import jax.numpy as jnp
import numpy as np
import pytest
import equinox as eqx


class Raw(eqx.Module):
    value: object


def library_call():
    try:
        return Raw(np.ones(2))
    except Exception:
        return None


def test_inside_raises():
    with pytest.raises(TypeError):
        Raw(np.ones(2))


def test_inside_library_try():
    assert library_call() is None


def test_mixed_fields():
    Raw((jnp.float32(1), jnp.float64(2)))


def test_clean():
    Raw(jnp.ones(2))


@pytest.fixture
def swallowed():
    return library_call()


def test_inside_a_fixture(swallowed):
    pass
"""


def test_plugin_refuses_and_fails_swallowed_constructions(pytester, monkeypatch):
    """Exact count basis (test d).

    A raw NumPy field built inside ``pytest.raises(TypeError)`` and inside a
    library ``try/except Exception``, also in a fixture, and a mixed-precision Module,
    each fail their test; a clean Module passes. Fails if the check does not raise, or
    if a swallowed construction lets its test pass.
    """
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    # Under xdist the worker name would suffix the report file the nested run writes.
    monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)
    pytester.makeconftest('pytest_plugins = ["hwoutils.leaves_contract"]')
    pytester.makeini("[pytest]\nleaf_contract_packages = test_plugin_cases\n")
    pytester.makepyfile(test_plugin_cases=_PLUGIN_TESTS)
    report = pytester.path / "leaves.json"
    result = pytester.runpytest_subprocess(
        "-p",
        "hwoutils.testing.precision",
        "--precision=float64",
        f"--leaf-report={report}",
    )
    result.assert_outcomes(passed=1, failed=3, errors=1)
    data = json.loads(report.read_text())
    assert not data["errors"]
    mixed, numpy_leaf = data["violations"]
    assert mixed["path"] == "" and "canonical(tree, precision=" in mixed["reason"]
    assert (numpy_leaf["path"], numpy_leaf["reason"], numpy_leaf["constructions"]) == (
        ".value",
        "NumPy leaf",
        3,
    )
    assert sorted(data["tests"]) == [
        "test_plugin_cases.py::test_inside_a_fixture",
        "test_plugin_cases.py::test_inside_library_try",
        "test_plugin_cases.py::test_inside_raises",
        "test_plugin_cases.py::test_mixed_fields",
    ]
    result.stdout.fnmatch_lines(["*test_plugin_cases.Raw.value: ndarray float64*x3"])
    result.stdout.fnmatch_lines(
        ["*leaf contract: a Module was built with a refused leaf*"]
    )
    # The construction itself raises, not only the report phase afterwards.
    result.stdout.fnmatch_lines(["*LeafContractError*breaks the leaf rule*"])


_FILE_TESTS = """
import equinox as eqx
import jax
import jax.numpy as jnp
import pytest


class Curve(eqx.Module):
    form: object
    scale: jax.Array


class Live(eqx.Module):
    handle: object = eqx.field(static=True)


@pytest.fixture
def curve():
    return Curve(lambda x: x, jnp.ones(2))


def test_open_function(curve):
    pass


def test_the_same_kind_again(curve):
    pass


def test_exempt():
    Live(open)


def test_named_function_and_a_trace():
    jax.jit(lambda x: Curve(jnp.exp, x).scale)(jnp.ones(2))
    Curve(jnp.exp, jnp.ones(2))
"""


def test_plugin_sends_each_kind_of_module_through_a_file(pytester, monkeypatch):
    """Exact count basis. Fails if a Module that no file can hold passes, or if a class
    on the list, a traced object or a kind that was already seen fails a test."""
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    pytester.makeconftest('pytest_plugins = ["hwoutils.leaves_contract"]')
    pytester.makeini(
        "[pytest]\nleaf_contract_packages = test_file_cases\nfile_contract = true\n"
        "file_contract_exempt =\n    test_file_cases:Live  it holds an open handle\n"
    )
    pytester.makepyfile(test_file_cases=_FILE_TESTS)
    result = pytester.runpytest_subprocess()
    result.assert_outcomes(passed=3, errors=1)
    result.stdout.fnmatch_lines(["test_file_cases:Curve: *", "*.form: the function*"])
    result.stdout.fnmatch_lines(["2 kinds of Module*, 1 classes cannot be stored"])


class Keyed(eqx.Module):
    key: jax.Array
    value: jax.Array


def test_typed_key_is_a_valid_leaf():
    """Exact count basis. Fails if a typed PRNG key crashes or is flagged."""
    model = Keyed(jax.random.key(0), jnp.ones(2))
    assert check_tree(model) == ()
    require_tree(model)
    assert canonical(model).key.dtype == model.key.dtype


def test_equinox_modules_are_foreign():
    """Exact count basis. Fails if an ``eqx.nn`` module is entered: it holds a
    Python float and bool that the leaf rule would report."""
    held = Held(eqx.nn.Dropout(0.5))
    assert check_tree(held) == ()
    require_tree(held)
    assert canonical(held).value.p == 0.5


def test_as_float_leaf_refuses_overflow(precision):
    """Exact basis: float32 holds up to 3.4028235e38. Fails if a finite
    float64 above it silently becomes inf under x32, or if x64, NaN, inf or a
    tracer is refused."""
    if precision == np.float32:
        with pytest.raises(ValueError, match="do not fit float32"):
            as_float_leaf(np.array([1.0, 1e300]))
        assert np.isinf(as_float_leaf(np.array([np.inf]))[0])
        assert np.isnan(as_float_leaf(np.array([np.nan]))[0])
        assert as_float_leaf(1e30) == jnp.float32(1e30)
        assert jax.jit(as_float_leaf)(jnp.ones(2)).dtype == jnp.float32
    else:
        assert as_float_leaf(np.array([1e300]))[0] == 1e300


def test_equinox_partial_with_numpy_is_flagged():
    """Exact count basis. Fails if all of equinox is exempt: an ``eqx.Partial``
    holding a NumPy array must be refused, while ``eqx.nn.Dropout`` and the wrappers
    ``eqx.filter_grad`` and ``eqx.filter_jit`` stay accepted."""
    held = Held(eqx.Partial(print, np.ones(2)))
    with pytest.raises(TypeError, match="ndarray"):
        require_tree(held)
    require_tree(Held(eqx.filter_grad(lambda x: x)))
    require_tree(Held(eqx.filter_jit(lambda x: x)))
    assert check_tree(Held(eqx.nn.Dropout(0.5))) == ()


def test_converters_refuse_values_that_do_not_fit(precision):
    """Exact basis: int32 and float32 ranges, float32 smallest subnormal 1.4e-45.
    Fails if a huge Python integer wraps, overflows to inf or underflows
    silently under x32, or if x64 refuses what float64 holds."""
    if precision == np.float32:
        with pytest.raises(ValueError, match="do not fit int32"):
            as_leaf(2**70)
        with pytest.raises(ValueError, match="do not fit"):
            as_float_leaf(2**200)
        with pytest.raises(ValueError, match="underflow"):
            as_float_leaf(1e-50)
        assert as_float_leaf(0.0) == 0.0
    else:
        with pytest.raises(ValueError) as huge:
            as_float_leaf(2**2000)
        assert len(str(huge.value)) < 300
        with pytest.raises(ValueError, match="do not fit int64"):
            as_leaf(2**70)
        assert as_float_leaf(2**200) == float(2**200)
        assert as_float_leaf(1e-50) == 1e-50


def test_converters_name_the_key_refusal():
    """Exact basis: a typed key has no numeric dtype. Fails if a key crashes
    with an opaque dtype error instead of a clear TypeError."""
    for convert in (as_leaf, as_float_leaf):
        with pytest.raises(TypeError, match="PRNG key"):
            convert(jax.random.key(0))


def test_bfloat16_is_flagged_like_float16():
    """Exact count basis. Fails if a bfloat16 leaf passes as a float."""
    for dtype in (jnp.float16, jnp.bfloat16):
        found = check_tree(Held(jnp.ones(2, dtype=dtype)))
        assert [v.reason for v in found] == ["unsupported floating dtype"], dtype


_TWO_CPUS = """
import jax, numpy as np
from hwoutils.leaves import canonical
cpu0, cpu1 = jax.devices("cpu")[:2]
tree = {"x": np.arange(5.0), "n": np.arange(3), "k": [1.5, 2]}
staged = []
put = jax.device_put
jax.device_put = lambda x, *a, **k: (staged.append(x.devices()), put(x, *a, **k))[1]
with jax.default_device(cpu1):
    before = len([a for a in jax.live_arrays() if a.devices() == {cpu1}])
    out = canonical(tree, device=cpu0)
    after = len([a for a in jax.live_arrays() if a.devices() == {cpu1}])
leaves = jax.tree.leaves(out)
assert leaves and all(x.devices() == {cpu0} for x in leaves)
assert after == before
assert staged == [{cpu0}] * len(leaves)
# A sharding target stages on its own device and needs no other backend.
jax.devices = lambda *a: (_ for _ in ()).throw(RuntimeError("Unknown backend"))
staged.clear()
with jax.default_device(cpu1):
    out = canonical(tree, device=jax.sharding.make_single_device_sharding(cpu0))
assert all(x.devices() == {cpu0} for x in jax.tree.leaves(out))
assert staged == [{cpu0}] * len(leaves)
"""


def test_canonical_places_once_without_staging_on_the_default_device():
    """Fails if a leaf is first built on the default device, then moved.

    Truth: with two CPU devices and the second as the default, every array
    handed to ``device_put`` must already be on the target device (a leaf built
    on the default device would show there), every output leaf sits on the
    target, and no buffer remains on the default device. A sharding target
    stages on its own device without querying another backend (a host started
    with only an accelerator platform has no CPU backend). Exact, no tolerance.
    A subprocess sets the device count before JAX starts.
    """
    env = dict(os.environ, XLA_FLAGS="--xla_force_host_platform_device_count=2")
    subprocess.run([sys.executable, "-c", _TWO_CPUS], check=True, env=env)


class _Box(eqx.Module):
    """A Module with one field, for tracer-in-Module checks."""

    v: object


def _traced_probe(fn):
    """Run ``fn`` on a traced scalar and return what it saw."""
    seen = []

    def run(x):
        seen.append(fn(x))
        return x

    jax.jit(run)(jnp.asarray(1.0))
    return seen[0]


def test_holds_tracer_enters_sequences_only():
    assert not holds_tracer(1.0)
    assert not holds_tracer([1.0, (2.0, np.arange(3))])
    assert _traced_probe(holds_tracer)
    assert _traced_probe(lambda x: holds_tracer([1.0, (2.0, x)]))
    assert not _traced_probe(lambda x: holds_tracer({"a": x}))


def test_is_none_keeps_the_empty_places_of_a_tree():
    """Fails if a tree map with it as ``is_leaf`` drops a place that holds None."""
    assert jax.tree.leaves((1, None, (None,)), is_leaf=is_none) == [1, None, None]


def test_is_concrete_walks_every_leaf():
    assert is_concrete()
    assert is_concrete(1.0, None, (2, [3.0]), {"a": np.ones(2)}, jnp.ones(2))
    assert not _traced_probe(is_concrete)
    assert not _traced_probe(lambda x: is_concrete(1.0, {"k": (2, [x])}))
    assert not _traced_probe(
        lambda x: is_concrete(eqx.tree_at(lambda m: m.v, _Box(0.0), x))
    )


def test_require_range_inclusive_bounds():
    require_range("p", 0.0, 0.0, 1.0)
    require_range("p", 1.0, 0.0, 1.0)
    require_range("p", [0.0, 0.5, 1.0], 0.0, 1.0)
    require_range("p", jnp.asarray([0.2, 0.9]), 0.0, 1.0)
    require_range("p", 1e30)
    with pytest.raises(ValueError, match=r"p must be finite and in \[0.0, 1.0\]"):
        require_range("p", 1.0 + 0.5, 0.0, 1.0)
    with pytest.raises(ValueError, match="p must be finite"):
        require_range("p", [0.5, -0.5], 0.0, 1.0)


@pytest.mark.parametrize("as_module", [False, True], ids=["dict", "module"])
def test_require_range_checks_concrete_pytrees(as_module):
    """Fails if a concrete pytree is checked as a whole or skips invalid leaves.

    Truth: arrays of different shapes pass when all values are in range. An
    out-of-range value raises ValueError and a nonnumeric leaf raises TypeError,
    both naming the argument.
    """

    class Bounds(eqx.Module):
        a: np.ndarray
        b: np.ndarray

    container = Bounds if as_module else dict
    a = np.array([0.0, 1.0])
    require_range("scores", container(a=a, b=np.array([[0.5]])), 0.0, 1.0)
    with pytest.raises(ValueError, match="scores must be finite"):
        require_range("scores", container(a=a, b=np.array([[1.5]])), 0.0, 1.0)
    for bad in (None, "0.5"):
        with pytest.raises(TypeError, match="scores must be a real number"):
            require_range("scores", container(a=a, b=bad), 0.0, 1.0)


def test_require_range_exclusive_bounds():
    require_range("s", 1.0, 0.0, open_low=True)
    require_range("s", 0.5, 0.0, 1.0, open_low=True, open_high=True)
    with pytest.raises(ValueError, match=r"s must be finite and in \(0.0, inf\)"):
        require_range("s", 0.0, 0.0, open_low=True)
    with pytest.raises(ValueError, match=r"in \[0.0, 1.0\)"):
        require_range("s", 1.0, 0.0, 1.0, open_high=True)


def test_require_range_prints_an_infinite_bound_open():
    with pytest.raises(ValueError, match=r"in \[0.0, inf\)"):
        require_range("s", -1.0, 0.0)
    with pytest.raises(ValueError, match=r"in \(-inf, 1.0\]"):
        require_range("s", 2.0, high=1.0)
    with pytest.raises(ValueError, match=r"in \(-inf, 1.0\)"):
        require_range("s", 2.0, high=1.0, open_high=True)
    with pytest.raises(ValueError, match=r"in \(-inf, inf\)"):
        require_range("s", float("inf"))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), 1j])
def test_require_range_refuses_nonfinite_and_complex(bad):
    with pytest.raises(ValueError, match="must be finite"):
        require_range("v", bad)
    with pytest.raises(ValueError, match="must be finite"):
        require_range("v", [1.0, bad])


def test_require_range_is_a_noop_on_traced_values():
    assert _traced_probe(lambda x: require_range("v", x * 100.0, 0.0, 1.0)) is None
    assert _traced_probe(lambda x: require_range("v", [x, 0.5], 0.0, 1.0)) is None
    with pytest.raises(ValueError):
        jax.jit(lambda x: require_range("v", 5.0, 0.0, 1.0) or x)(1.0)


def test_require_range_checks_the_concrete_leaves_of_a_mixed_container():
    with pytest.raises(ValueError, match="v must be finite"):
        _traced_probe(lambda x: require_range("v", [x, 5.0], 0.0, 1.0))
    with pytest.raises(ValueError, match="v must be finite"):
        _traced_probe(lambda x: require_range("v", {"a": x, "b": np.nan}, 0.0, 1.0))
    with pytest.raises(TypeError, match="v must be a real number"):
        _traced_probe(lambda x: require_range("v", {"a": x, "b": None}, 0.0, 1.0))


def test_require_range_compares_in_the_values_own_dtype():
    with pytest.raises(ValueError, match="p must be finite"):
        require_range("p", np.float64(1.0 + 1e-12), 0.0, 1.0)
    require_range("p", np.float32(1.0 + 1e-12), 0.0, 1.0)
    require_range("p", True, 0.0, 1.0)


@pytest.mark.parametrize(
    "bad",
    [None, "1.0", [1.0, "a"], jax.random.key(0), np.array([1.0, None], dtype=object)],
    ids=["none", "string", "mixed-list", "typed-key", "object-array"],
)
def test_require_range_names_the_argument_for_a_non_number(bad):
    with pytest.raises(TypeError, match="n_things must be a real number"):
        require_range("n_things", bad, 0.0, 1.0)


def test_require_increasing():
    """Fails if a NaN between two knots passes, which no difference refuses.

    ``diff(x) <= 0`` is False for a NaN, so a table with one was read as NaN.
    """
    times = require_increasing("times_s", [0, 1, 3])
    assert isinstance(times, np.ndarray) and times.dtype == np.float64
    assert require_increasing("times_s", 2 * np.ones(1)).tolist() == [2]
    for bad in ([0, np.nan, 2], [np.nan], [1, np.inf], [0, 1, 1], [1, 0]):
        with pytest.raises(ValueError, match="times_s must be finite and strictly"):
            require_increasing("times_s", bad)
    for bad in ([], 3.0, np.ones((2, 2))):
        with pytest.raises(ValueError, match="times_s must be a nonempty 1D array"):
            require_increasing("times_s", bad)
    assert jax.jit(lambda t: require_increasing("t", t) * 2)(jnp.ones(2)).tolist() == [
        2,
        2,
    ]


def test_require_index():
    """Fails if a place beyond an axis passes, or a traced one is looked at."""
    for good in (0, 2, -3, [0, 1], np.arange(3)):
        require_index("planet", good, 3)
    for bad in (3, -4, [0, 3], jnp.array(5)):
        with pytest.raises(IndexError, match="planet must be below 3"):
            require_index("planet", bad, 3)
    jax.jit(lambda i: require_index("planet", i, 3))(7)


def test_refuse_if():
    """Fails if a fault passes, on the host or in a compiled function."""
    assert refuse_if(False, 2.0, "no") == 2.0
    with pytest.raises(ValueError, match="too far"):
        refuse_if(np.array([False, True]), 2.0, "too far")
    known = jnp.array([False])
    assert jax.jit(lambda x: refuse_if(known, x, "no"))(2.0) == 2.0
    compiled = jax.jit(lambda x: refuse_if(x > 1, x, "too far"))
    assert compiled(jnp.ones(2)).tolist() == [1, 1]
    with pytest.raises(Exception, match="too far"):
        compiled(jnp.array([0.0, 2.0]))


@pytest.mark.float64_only(reason="the point is the conversion to 64 bits")
def test_as_float64_widens_and_is_strong():
    """Fails if a narrow or weak value keeps its type, or a complex one is cut."""
    for value in (1, 0.5, np.float32(0.5), jnp.float32(0.5), [0.5, 1]):
        wide = as_float64(value)
        assert wide.dtype == np.float64 and not wide.weak_type
    with pytest.raises(TypeError, match="complex"):
        as_float64(1j)


def test_leaf_converters(precision):
    """Fails if an optional converter widens a pupil, loses masks or wraps counts."""
    convert = optional(as_leaf)
    assert convert(None) is None
    for dtype in (np.float32, np.complex64):
        pupil = jnp.ones(2, dtype=dtype)
        assert convert(pupil) is pupil
    # So a model may hold it beside a leaf of as_float_leaf.
    assert as_float_leaf(jnp.ones(2, jnp.float32)).dtype == np.float32
    assert convert(jnp.ones(2, jnp.float16)).dtype == precision
    weak = convert(jnp.asarray(1.0))
    assert weak.dtype == precision and not weak.weak_type
    assert convert([True, False]).dtype == np.bool_
    assert optional(as_float_leaf)(2).dtype == precision
    with pytest.raises(ValueError, match="do not fit"):
        convert(2**80)
    with pytest.raises(TypeError, match="PRNG"):
        convert(jax.random.key(0))
