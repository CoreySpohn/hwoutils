"""Piecewise-linear table values, weights, and working precision."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hwoutils.interpolation import host_knot_coordinates, interp_linear
from hwoutils.leaves import HostGrid
from hwoutils.testing import ulps


@pytest.fixture
def table(precision):
    # Slopes 4 and -2 on unequal intervals.
    return tuple(
        jnp.asarray(values, dtype=precision)
        for values in ([-1, 0, 0.5, 2, 3, 6, 7], [0, 2, 6], [2, 10, 2])
    )


@pytest.mark.parametrize(
    ("left", "right", "ends"),
    [(None, None, [2, 2]), (-5.0, 13.0, [-5, 13]), ("extrapolate", None, [-2, 2])],
)
def test_table_values(table, left, right, ends):
    x, xp, fp = table
    expected = [ends[0], 2, 4, 10, 8, 2, ends[1]]
    np.testing.assert_array_equal(interp_linear(x, xp, fp, left, right), expected)


@pytest.mark.parametrize(
    ("table_kind", "fills"),
    [("real", (None, None)), ("complex", (-2.5, 1.25)), ("weak", (None, None))],
)
def test_jax_compatibility(precision, table_kind, fills):
    xp = jnp.asarray([0.5, 3.25, 7.75], dtype=precision)
    x = jnp.asarray([-1, 0.5, 1.45, 3.25, 5.35, 7.75, 8], dtype=precision)
    fp = jnp.asarray([1.27, 3.78, 2.11], dtype=precision)
    if table_kind == "complex":
        fp = fp + 1j * fp[::-1]
    elif table_kind == "weak":
        xp = xp.astype(jnp.float32)
        x = x.astype(jnp.float32)
        fp = jnp.full(fp.shape, 3.78)
    actual = interp_linear(x, xp, fp, *fills)
    reference = jnp.interp(x, xp, fp, *fills)
    assert actual.dtype == reference.dtype
    # Two rounding operations, because the value starts from the closer knot here.
    assert jnp.all(jnp.abs(actual - reference) <= ulps(2, reference))


@pytest.mark.parametrize("sequence", [list, tuple])
@pytest.mark.parametrize("host_grid", [False, True], ids=["array-grid", "host-grid"])
def test_interp_linear_accepts_sample_sequences(precision, sequence, host_grid):
    """Fails if a list or tuple of samples is refused or changes the result.

    Truth: the sequence and the same samples as an array give identical
    values and dtype on both array and host grids.
    """
    x = jnp.asarray([-0.5, 0.5, 1.5], dtype=precision)
    xp = HostGrid([0.0, 1.0]) if host_grid else jnp.asarray([0.0, 1.0], dtype=precision)
    fp = sequence([1.0, 2.0])
    expected = interp_linear(x, xp, jnp.asarray(fp, dtype=precision))
    actual = interp_linear(x, xp, fp)
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("sequence", [list, tuple])
def test_interp_linear_accepts_knot_sequences(precision, sequence):
    """Fails if a list or tuple of knots is refused or changes the result.

    Truth: the sequence and the same knots as an array give identical values
    and dtype for the same queries and samples.
    """
    x = jnp.asarray([-0.5, 0.5, 1.5], dtype=precision)
    xp = sequence([0.0, 1.0])
    fp = jnp.asarray([1.0, 2.0], dtype=precision)
    expected = interp_linear(x, jnp.asarray(xp, dtype=precision), fp)
    actual = interp_linear(x, xp, fp)
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("fill", [None, 0.0])
def test_table_transpose(table, fill):
    x, xp, fp = table
    edge = 1 if fill is None else 0
    weights = [
        [edge, 0, 0],
        [1, 0, 0],
        [0.75, 0.25, 0],
        [0, 1, 0],
        [0, 0.75, 0.25],
        [0, 0, 1],
        [0, 0, edge],
    ]
    transpose = jax.linear_transpose(lambda f: interp_linear(x, xp, f, fill, fill), fp)
    (rows,) = jax.vmap(transpose)(jnp.eye(x.size, dtype=x.dtype))
    np.testing.assert_array_equal(rows, weights)


@pytest.mark.parametrize("complex_table", [False, True])
def test_jit_and_vmap(table, complex_table):
    x, xp, fp = table
    if complex_table:
        fp = fp + 1j * fp[::-1] * 2
    eager = interp_linear(x, xp, fp)
    np.testing.assert_array_equal(jax.jit(interp_linear)(x, xp, fp), eager)
    np.testing.assert_array_equal(
        jax.vmap(interp_linear, (0, None, None))(x, xp, fp), eager
    )
    rows = jax.vmap(interp_linear, (None, None, 0))(x, xp, jnp.stack([fp, -fp]))
    np.testing.assert_array_equal(rows, jnp.stack([eager, -eager]))
    if complex_table:
        np.testing.assert_array_equal(eager.imag, [4, 4, 8, 20, 16, 4, 4])


def test_gradients(table):
    x, xp, fp = table
    dx, df = jax.grad(lambda q, f: interp_linear(q, xp, f).sum(), (0, 1))(x, fp)
    np.testing.assert_array_equal(dx, [0, 4, 4, -2, -2, -2, 0])
    np.testing.assert_array_equal(df, [2.75, 2, 2.25])


@pytest.mark.parametrize("singleton", [False, True])
def test_degenerate_interval(precision, singleton):
    width = np.spacing(np.finfo(precision).eps)
    xp = jnp.asarray([0] if singleton else [0, width], dtype=precision)
    fp = jnp.asarray([2] if singleton else [2, 6], dtype=jnp.int16)
    x = jnp.asarray([-1, 0, width / 2, width, 1], dtype=precision)
    result = interp_linear(x, xp, fp)
    assert result.dtype == precision
    np.testing.assert_array_equal(result, [2] * 5 if singleton else [2, 2, 4, 6, 6])


def test_equal_knots():
    """Fails if equal knots pass unseen, or give a NaN under a trace.

    Truth: knots that are known are refused. Traced ones cannot be, and there the value
    steps from one sample to the other.
    """
    xp, fp = jnp.array([0.0, 1.0, 1.0]), jnp.array([2.0, 4.0, 8.0])
    x = jnp.array([0.5, 1.0, 2.0])
    with pytest.raises(ValueError, match="strictly increasing"):
        interp_linear(x, xp, fp)
    read = jax.value_and_grad(lambda k, f: interp_linear(x, k, f)[1], (0, 1))
    value, slopes = jax.jit(read)(xp, fp)
    assert value in (4.0, 8.0)
    assert all(np.all(np.isfinite(slope)) for slope in slopes)
    np.testing.assert_array_equal(jax.jit(interp_linear)(x, xp, fp)[::2], [3.0, 8.0])


# Knots that float32 cannot hold: their residuals are nonzero in both signs.
HOST_KNOTS = np.array([400.1, 450.7, 520.3, 700.123])
HOST_VALUES = np.array([0.2, 0.8, 0.4, 0.9])


def test_host_knot_split_rebuilds_the_knots(precision):
    """Fails if anchor plus residual does not rebuild the float64 knots.

    The residual is held in the working dtype, so the sum is off by at most
    that dtype's epsilon times the residual, itself under half an ulp of the
    knot; that is the bound.
    """
    anchor, residual, lower, _, exact = host_knot_coordinates(HOST_KNOTS, precision)
    rebuilt = np.asarray(anchor, np.float64) + np.asarray(residual, np.float64)
    bound = np.spacing(precision.type(HOST_KNOTS.max())) * np.finfo(precision).eps
    np.testing.assert_allclose(rebuilt, HOST_KNOTS, rtol=0, atol=float(bound))
    assert anchor.dtype == residual.dtype == lower.dtype == precision
    assert np.all(np.asarray(exact) == (precision == np.float64))
    # No query below the lower bound of a knot reaches that knot in float64.
    assert np.all(np.asarray(lower, np.float64) >= HOST_KNOTS)


def test_host_grid_leaves_the_working_dtype_to_the_samples():
    """Fails if float64 knots promote a narrower query and table."""
    x = jnp.asarray([450.7, 500.0], dtype=jnp.float32)
    fp = jnp.asarray(HOST_VALUES, dtype=jnp.float32)
    out = interp_linear(x, HostGrid(HOST_KNOTS), fp, left=0, right=0)
    assert out.dtype == jnp.float32


def test_host_grid_places_the_support_edge_on_the_float64_knot():
    """Fails if a query below the float64 first knot is read as inside the table.

    ``520.3`` rounds down in float32, so the float32 query equal to the rounded
    knot lies below the true knot and takes the left fill, while its upper
    neighbour is inside.
    """
    knot = np.float32(520.3)
    assert float(knot) < 520.3
    grid = HostGrid([520.3, 600.0])
    x = jnp.asarray([knot, np.nextafter(knot, np.float32(np.inf))], jnp.float32)
    out = interp_linear(x, grid, jnp.asarray([0.5, 0.7], jnp.float32), left=0, right=0)
    assert float(out[0]) == 0.0
    assert float(out[1]) > 0.0


def test_host_grid_reads_offsets_from_the_float64_knots(precision):
    """Fails if the value strays from a float64 read of the same table.

    Queries are the working-dtype values; the reference interpolates them in
    float64 against the float64 knots. Bound: 8 ulps of the largest value
    (rounding of the offset, the width ratio and the sum).
    """
    x = np.linspace(401.0, 699.0, 57).astype(precision)
    out = interp_linear(
        jnp.asarray(x), HostGrid(HOST_KNOTS), jnp.asarray(HOST_VALUES, precision)
    )
    reference = np.interp(x.astype(np.float64), HOST_KNOTS, HOST_VALUES)
    peak = np.asarray(HOST_VALUES.max(), precision)
    np.testing.assert_allclose(out, reference, rtol=0, atol=float(ulps(8, peak)))


def test_host_grid_matches_the_array_path_on_exact_knots(precision):
    """Fails if exactly representable knots read differently as a host grid.

    The two paths share the formula; the bound is two roundings of the largest
    value for differences in the compiled form.
    """
    xp = np.array([400.0, 600.0, 800.0])
    fp = jnp.asarray([0.2, 0.8, 0.4], precision)
    x = jnp.asarray(np.linspace(380.0, 820.0, 45), precision)
    host = interp_linear(x, HostGrid(xp), fp, left=-1.0, right=2.0)
    plain = interp_linear(x, jnp.asarray(xp, precision), fp, left=-1.0, right=2.0)
    assert host.dtype == plain.dtype
    assert jnp.all(jnp.abs(host - plain) <= ulps(2, jnp.asarray(2.0, precision)))


def test_host_grid_extrapolates_and_has_finite_gradients(precision):
    """Fails if extrapolation is zeroed or the gradient is not finite."""
    grid = HostGrid(HOST_KNOTS)
    fp = jnp.asarray(HOST_VALUES, precision)
    x = jnp.asarray([390.0, 500.0, 710.0], precision)
    out = interp_linear(x, grid, fp, left="extrapolate", right="extrapolate")
    slope = (HOST_VALUES[1] - HOST_VALUES[0]) / (HOST_KNOTS[1] - HOST_KNOTS[0])
    np.testing.assert_allclose(float(out[0]), HOST_VALUES[0] - 10.1 * slope, rtol=1e-4)
    dx, df = jax.grad(
        lambda q, f: interp_linear(q, grid, f, left=0, right=0).sum(), (0, 1)
    )(x, fp)
    assert np.all(np.isfinite(dx)) and np.all(np.isfinite(df))
    assert float(dx[0]) == 0.0 and float(dx[2]) == 0.0


def test_host_grid_refuses_a_mismatched_table():
    """Fails if a sample table of another length is accepted."""
    with pytest.raises(ValueError, match="match a nonempty vector"):
        interp_linear(1.0, HostGrid(HOST_KNOTS), jnp.zeros(3))


@pytest.mark.parametrize("last_knot", [520.3, 450.7], ids=["rounds-down", "rounds-up"])
def test_host_grid_places_the_upper_support_edge_on_the_float64_knot(
    precision, last_knot
):
    """Fails if a query is read as inside or outside the table on the wrong side.

    The last knot rounds down in float32 for ``520.3`` and up for ``450.7``
    (float64 knots are their own anchors). The queries are the values of the
    dtype one step below, at and one step above the rounded knot; a query is
    inside exactly when it does not exceed the float64 knot, and the right
    fill is zero. Float32 is read in either lane.
    """
    assert (float(np.float32(last_knot)) < last_knot) == (last_knot == 520.3)
    for dtype in dict.fromkeys((precision, np.dtype(np.float32))):
        knot, far = dtype.type(last_knot), dtype.type(np.inf)
        queries = np.array(
            [np.nextafter(knot, -far), knot, np.nextafter(knot, far)], dtype
        )
        out = interp_linear(
            jnp.asarray(queries),
            HostGrid([300.0, last_knot]),
            jnp.asarray([0.5, 1.0], dtype),
            right=0,
        )
        inside = queries.astype(np.float64) <= last_knot
        np.testing.assert_array_equal(np.asarray(out) != 0, inside)


def test_host_grid_default_fills_clamp_to_the_end_samples(precision):
    """Fails if the default fills of a host grid are anything but the end samples."""
    fp = jnp.asarray(HOST_VALUES, precision)
    x = jnp.asarray([390.0, 710.0], precision)
    out = interp_linear(x, HostGrid(HOST_KNOTS), fp)
    np.testing.assert_array_equal(out, fp[jnp.asarray([0, -1])])


@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param(np.float32, id="type"),
        pytest.param("float32", id="str"),
        pytest.param(np.dtype("float32"), id="dtype"),
    ],
)
def test_host_knot_coordinates_accepts_what_numpy_calls_a_dtype(dtype):
    """Fails if a dtype class or name is refused where a dtype instance works."""
    anchor, *_ = host_knot_coordinates(HOST_KNOTS, dtype)
    assert anchor.dtype == np.float32


def test_host_knot_coordinates_names_itself_for_a_non_floating_dtype():
    """Fails if a dtype that has no floating NumPy form raises an unrelated error."""
    with pytest.raises(ValueError, match="host_knot_coordinates"):
        host_knot_coordinates(HOST_KNOTS, np.int32)


def test_compensated_bracket(precision):
    """Fails if a host residual disappears, the wrong interval supplies the
    derivative, or cancellation erases a small complex endpoint.

    Midpoints and slopes are dyadic, so exact equality is expected.
    """
    gap = np.spacing(np.float32(1)).item()
    table = jnp.asarray([[4, 8, 0], [2, 6, 10]], dtype=precision) * (1 + 1j)
    query = np.array([1 + gap / 2, 1 + 1.5 * gap])
    knots = np.array([1, 1 + gap, 1 + 2 * gap])
    tight = HostGrid([1 - gap / 4, 1 + gap / 4, 1 + gap / 2])
    x = jnp.asarray(1, dtype=precision)

    @jax.jit
    def reads(q, device_knots, samples):
        return (
            interp_linear(query, HostGrid(knots), samples, axis=-1, tail="clamp"),
            interp_linear(query, device_knots, samples, axis=-1, tail="clamp"),
            interp_linear(q, tight, samples, axis=1, tail="clamp"),
        )

    host, mixed, narrow = reads(x, knots.astype(precision), table)
    for actual in (host, mixed):
        np.testing.assert_array_equal(actual, np.array([[6, 4], [4, 8]]) * (1 + 1j))
    np.testing.assert_array_equal(narrow, np.array([6, 4]) * (1 + 1j))

    @jax.jit
    def read(q, f):
        return interp_linear(q, HostGrid([0, 1, 3]), f, axis=1, tail="clamp")

    _, slope = jax.jvp(read, (x, table), (jnp.ones_like(x), jnp.zeros_like(table)))
    np.testing.assert_array_equal(slope, np.array([-4, 2]) * (1 + 1j))
    small = precision.type(np.finfo(precision).eps / 8)
    np.testing.assert_array_equal(read(3, np.array([[1, 1, small]])), [small])
    _, tangent = jax.jvp(lambda f: read(x, f), (table,), (table,))
    np.testing.assert_array_equal(tangent, table[:, 1])
    # In 32 bits, whatever the lane: nearer to the lower knot and to the upper one.
    ramp = jnp.asarray([[0, 4]], jnp.float32)
    for part in (0.25, 0.75):
        around = HostGrid([1 - part * gap, 1 + (1 - part) * gap])
        got = interp_linear(jnp.float32(1), around, ramp, axis=1, tail="clamp")
        np.testing.assert_array_equal(got, [4 * part])


def test_actuator_gather(precision):
    """Fails if adjacent actuators share a bracket or lose trailing channels.

    Compare the source pointwise gather to separate scalar reads. Six roundings
    cover local differences, the quotient and the weighted sum.
    """
    q = np.array([[0.25, 2.5], [-1, 4]], dtype=precision)
    knots = np.array([0, 1, 3], dtype=precision)
    table = np.arange(24, dtype=precision).reshape(3, 2, 2, 2)

    @jax.jit
    def gather(x, xp, y):
        return interp_linear(x, xp, y, axis=0, pointwise=True, tail="clamp")

    actual = gather(q, knots, table)
    expected = np.empty_like(table[0])
    for y, x, c in np.ndindex(expected.shape):
        expected[y, x, c] = np.interp(q[y, x], knots, table[:, y, x, c])
    np.testing.assert_allclose(
        actual, expected, rtol=0, atol=float(ulps(6, table.max()))
    )
    singleton = gather(q, knots[:1], table[:1])
    np.testing.assert_array_equal(singleton, table[0])


def test_axis_tails(precision):
    """Fails for implicit tails, swapped fills or extrapolation from a flat clamp.

    One side that raises says nothing of the other one. A query beside the table by
    less than 32 bits resolve is outside all the same.
    """
    knots = [0, 1]
    samples = np.array([[2, 4], [1, 5]], dtype=precision)
    q = [-1, 2]
    actual = interp_linear(q, knots, samples, axis=1, left=-2, right="extrapolate")
    np.testing.assert_array_equal(actual, [[-2, -2], [6, 9]])
    for side, at, fine in (("left", -1, 2), ("right", 2, -1)):
        with pytest.raises(ValueError, match="outside"):
            interp_linear([0, at], knots, samples, axis=1, **{side: "raise"})
        end = interp_linear(fine, knots, samples, axis=1, **{side: "raise"})
        np.testing.assert_array_equal(end, samples[:, int(fine > 0)])
    single = jnp.asarray([1, 2], jnp.float32), samples.astype(np.float32)
    beside = interp_linear([1 - 1e-9, 1, 2, 2 + 1e-9], *single, axis=1, tail=0)
    np.testing.assert_array_equal(beside, [[0, 0], [2, 1], [4, 5], [0, 0]])
    tiny = float(np.finfo(precision).tiny) / 2
    for at, table, options, message in (
        (q, knots, {}, "policy"),
        (q, knots, {"tail": "wrap"}, "Unknown tail policy"),
        (q, knots, {"tail": 0, "left": 0}, "tail or separate"),
        (q, [1, 1], {"tail": 0}, "increasing"),
        (q, [0, tiny], {"tail": 0}, "resolvable"),
        (np.array(q) * 1j, knots, {"tail": 0}, "must be real"),
        (q, knots, {"tail": 0, "pointwise": True}, "match the query shape"),
    ):
        table = jnp.asarray(table, precision) if message == "resolvable" else table
        with pytest.raises(ValueError, match=message):
            interp_linear(at, table, samples[[0, 1, 0]], axis=1, **options)
    with pytest.raises(ValueError, match="axis of its knots"):
        interp_linear(q, knots, samples)
