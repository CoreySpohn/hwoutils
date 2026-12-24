"""Piecewise-linear interpolation on a one-dimensional grid."""

import functools

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from hwoutils.leaves import HostGrid, holds_tracer, is_traced
from hwoutils.precision import promoted_dtype


def host_knot_coordinates(knots, dtype):
    """Split host knots into working anchors and binary64 differences.

    A float64 grid read in a narrower dtype is not rounded as a whole: each knot
    is the working-dtype ``anchor`` plus a ``residual`` kept in the working
    dtype, so a query minus its anchor, less the residual, is the offset from
    the true knot. The comparison bounds are the first representable query on
    or above each knot and the last representable query on or below the upper
    endpoint.

    Args:
        knots: Increasing host knots, float64 NumPy array of shape (N,).
        dtype: Working floating dtype of the queries, anything ``numpy.dtype``
            accepts (``float32``, ``"float32"``, ``numpy.dtype('float32')``).

    Returns:
        Tuple of the working-dtype ``anchor`` array, the ``residual`` array,
        the ``lower`` comparison bounds, the ``upper`` bound of the last
        knot, and a boolean ``exact`` array that is True where the knot is
        representable in ``dtype``.

    Raises:
        ValueError: If ``dtype`` is not a NumPy floating dtype (``float16``,
            ``float32`` or ``float64``).
    """
    dtype = np.dtype(dtype)
    if dtype.kind != "f":
        raise ValueError(
            f"host_knot_coordinates needs a NumPy floating dtype, got {dtype}."
        )
    anchor = knots.astype(dtype)
    residual = knots - anchor
    following = np.nextafter(anchor, dtype.type(np.inf))
    preceding = np.nextafter(anchor[-1], dtype.type(-np.inf))
    # Compare against the first representable query on or above each knot
    # and the last representable query on or below the upper endpoint.
    lower = np.where(residual > 0, following, anchor)
    upper = preceding if residual[-1] < 0 else anchor[-1]
    return (
        jnp.asarray(anchor),
        jnp.asarray(residual, dtype=dtype),
        jnp.asarray(lower),
        jnp.asarray(upper),
        jnp.asarray(residual == 0),
    )


def interp_linear(
    x: ArrayLike,
    xp: "ArrayLike | HostGrid",
    fp: ArrayLike,
    left: ArrayLike | str | None = None,
    right: ArrayLike | str | None = None,
    *,
    axis: int | None = None,
    tail: ArrayLike | str | None = None,
    pointwise: bool = False,
) -> jax.Array:
    """Interpolate real or complex table values on a finite, increasing grid.

    The interval and its weights depend only on the coordinates, so the
    endpoint-clamped interpolation can be transposed with respect to ``fp``.

    A value is evaluated from the closer end of its interval, with the right
    slope at an interior knot. Supply axis and a tail policy for
    multidimensional spectral or actuator calibration reads. NumPy coordinates
    then stay exact and do not set the dtype of the result. Without an axis the
    table is one-dimensional, both tails clamp by default, and the dtypes of x
    and of xp count as in ``jnp.interp``.

    A :class:`~hwoutils.leaves.HostGrid` of at least two knots reads a table whose
    knots are static float64 host data. The result takes its dtype from ``x``
    and ``fp`` alone, as the knots never promote it, and the knots are held as
    working-dtype anchors plus residuals (:func:`host_knot_coordinates`), so a
    knot that the working dtype cannot represent still places the support edge
    and the interval offsets exactly.

    Args:
        x: Real query coordinates of any shape.
        xp: Nonempty one-dimensional array of finite, strictly increasing knots,
            or a host grid of them.
        fp: Real or complex samples with one entry per knot on axis.
        left: Fill below the first knot. Defaults to the first sample. Use
            ``"extrapolate"`` to extend the first segment.
        right: Fill above the last knot. Defaults to the last sample. Use
            ``"extrapolate"`` to extend the last segment.
        axis: Knot axis of fp, None for a one-dimensional table. Coordinates x
            and xp use the same units.
        tail: Both tails, either "clamp", "extrapolate", "raise" or a fill
            value in sample units. For axis reads give tail or specify left
            or right separately (the other side then clamps).
        pointwise: Match the leading dimensions after removing the knot axis
            to the query shape, gathering one ordinate per query.

    Returns:
        Values in sample units with query shape followed by remaining sample
        dimensions (excluding the pointwise axes). A singleton table is
        constant, subject to any supplied boundary fills.

    Raises:
        ValueError: If the table shapes are invalid, the coordinates are
            complex, a tail policy is unrecognized, or concrete knots do not
            increase. Traced knots are not checked. Where two of them are equal,
            the value is one of their two samples.
    """
    if tail is not None:
        if left is not None or right is not None:
            raise ValueError("Specify tail or separate left and right fills.")
        left = right = tail
    elif (axis is not None or pointwise) and left is None and right is None:
        raise ValueError("Specify a tail policy for axis interpolation.")
    if axis is None and not pointwise:
        x, fp = jnp.asarray(x), jnp.asarray(fp)
        xp = xp if isinstance(xp, HostGrid) else jnp.asarray(xp)
        if fp.ndim != 1:
            raise ValueError("A table with several axes needs the axis of its knots.")
    return _interp_axis(x, xp, fp, axis or 0, pointwise, left, right)


def _host_places(x, knots, dtype):
    """Find the interval and the signed distances on the host, in float64."""
    i = np.clip(np.searchsorted(knots, x, side="right") - 1, 0, max(knots.size - 2, 0))
    after = np.minimum(i + 1, knots.size - 1)
    return (
        i.astype(np.int32),
        (x - knots[i]).astype(dtype),
        (x - knots[after]).astype(dtype),
        (knots[after] - knots[i]).astype(dtype),
        x < knots[0],
        x > knots[-1],
    )


def _split_query(x, dtype):
    """Split host queries into a working part, the rest and a key for comparisons."""
    high = x.astype(dtype)
    low = np.subtract(x, high, where=np.isfinite(x), out=np.zeros_like(high))
    return high, low, np.where(x < high, np.nextafter(high, dtype.type(-np.inf)), high)


def _places(x, knots, dtype):
    """Find the interval and the signed distances in the working width.

    Each of the two is an array, or the parts that hold host values exactly.
    """
    if isinstance(knots, tuple):
        anchor, residual, keys, upper, widths = knots
    else:
        anchor = keys = knots.astype(dtype)
        residual, upper = jnp.zeros_like(anchor), anchor[-1]
        widths = jnp.diff(anchor, append=upper)
    if isinstance(x, tuple):
        high, low, query = x
        above = (high - upper) + low > 0
    else:
        query = high = x.astype(dtype)
        low, above = 0, query > upper
    i = jnp.searchsorted(keys, query, side="right") - 1
    i = jnp.clip(i, 0, max(keys.size - 2, 0))
    after = jnp.minimum(i + 1, keys.size - 1)
    dl = (high - anchor[i]) + (low - residual[i])
    dr = (high - anchor[after]) + (low - residual[after])
    return i, dl, dr, widths[i], query < keys[0], above


@functools.partial(jax.jit, static_argnames=("policies", "pointwise"))
def _read(places, samples, fills, policies, pointwise):
    """Read a table, whose knot axis is the first, at queries or at places in it.

    Compiled as one, because a read outside jit would compile each operation for each
    new shape.
    """
    if len(places) == 2:
        places = _places(*places, np.dtype(jnp.finfo(samples.dtype).dtype))
    i, dl, dr, width, below, above = places
    matched = i.ndim if pointwise else 0
    shape = i.shape + (1,) * (samples.ndim - 1 - matched)
    indices = jnp.indices(i.shape, dtype=jnp.int32, sparse=True) if pointwise else ()
    lo = samples[(i, *indices)]
    hi = samples[(jnp.minimum(i + 1, samples.shape[0] - 1), *indices)]
    near = jnp.abs(dl) <= jnp.abs(dr)
    offset = jnp.where(near, dl, dr)
    sides = tuple(zip(policies, fills, (below, above), (0, -1), strict=True))
    for policy, _, mask, _ in sides:
        if policy != "extrapolate":
            offset = jnp.where(mask, 0, offset)
    # A single knot has no width, and two traced ones can be equal.
    slope = jnp.where(width == 0, 0, offset / jnp.where(width == 0, 1, width))
    value = jnp.where(near.reshape(shape), lo, hi) + slope.reshape(shape) * (hi - lo)
    for policy, fill, mask, end in sides:
        if policy in ("clamp", "fill"):
            fill = samples[end] if policy == "clamp" else fill
            value = jnp.where(mask.reshape(shape), fill, value)
    return value, below, above


def _interp_axis(x, xp, fp, axis, pointwise, left, right):
    """Check a table and its knots, and read it."""
    for fill in (left, right):
        if isinstance(fill, str) and fill not in ("clamp", "extrapolate", "raise"):
            raise ValueError(f"Unknown tail policy {fill!r}.")
    named = ("clamp" if fill is None else fill for fill in (left, right))
    policies = tuple(fill if isinstance(fill, str) else "fill" for fill in named)
    if jnp.iscomplexobj(x) or jnp.iscomplexobj(xp):
        raise ValueError("Interpolation coordinates must be real.")
    if holds_tracer(x):
        x = jnp.asarray(x)
    if holds_tracer(xp):
        xp = jnp.asarray(xp)
    fp = jnp.asarray(fp)
    device = [v for v in (x, xp) if isinstance(v, jax.Array)]
    work = promoted_dtype(fp, *device)
    dtype = np.dtype(jnp.finfo(work).dtype)
    samples = jnp.moveaxis(fp.astype(work), axis, 0)
    if not isinstance(x, jax.Array):
        x = np.asarray(x, dtype=np.float64)
    if not isinstance(xp, jax.Array):
        xp = (xp if isinstance(xp, HostGrid) else HostGrid(xp)).values
    if xp.ndim != 1 or xp.size == 0 or samples.shape[0] != xp.size:
        raise ValueError("The knot axis must match a nonempty vector of knots.")
    if not is_traced(xp):
        grid = np.asarray(xp, dtype=dtype if isinstance(xp, jax.Array) else np.float64)
        widths = np.diff(grid)
        if not np.all(np.isfinite(grid)) or np.any(widths <= 0):
            raise ValueError("Knots must be finite and strictly increasing.")
        if np.any(widths < np.finfo(dtype).tiny):
            raise ValueError("Knot widths must be resolvable at the working precision.")
    if pointwise and samples.shape[1 : 1 + x.ndim] != x.shape:
        raise ValueError("Pointwise sample axes must match the query shape.")
    if not device:
        places = _host_places(x, xp, dtype)
    else:
        knots = xp
        if not isinstance(xp, jax.Array):
            widths = np.diff(xp, append=xp[-1]).astype(dtype)
            knots = (*host_knot_coordinates(xp, dtype)[:4], widths)
        places = (x if isinstance(x, jax.Array) else _split_query(x, dtype), knots)
    fills = [None if isinstance(fill, str) else fill for fill in (left, right)]
    # A number has no precision. Cast here, it brings no float64 into a float32 trace.
    fills = tuple(
        jnp.asarray(fill, work) if isinstance(fill, (int, float)) else fill
        for fill in fills
    )
    value, below, above = _read(places, samples, fills, policies, pointwise)
    for policy, mask in zip(policies, (below, above), strict=True):
        if policy == "raise":
            message = "Query outside knot range."
            if is_traced(mask):
                value = eqx.error_if(value, jnp.any(mask), message)
            elif np.any(mask):
                raise ValueError(message)
    return value
