"""Piecewise-linear interpolation on a one-dimensional grid."""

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


def _bracket(x, knots, dtype):
    """Find the right interval and signed distances in the working width."""
    host_x = not isinstance(x, jax.Array)
    host_knots = not isinstance(knots, jax.Array)
    if host_x and host_knots:
        i = np.clip(np.searchsorted(knots, x, side="right") - 1, 0, knots.size - 2)
        return (
            jnp.asarray(i, dtype=jnp.int32),
            jnp.asarray(x - knots[i], dtype),
            jnp.asarray(x - knots[i + 1], dtype),
            jnp.asarray(np.diff(knots)[i], dtype),
            jnp.asarray(x < knots[0]),
            jnp.asarray(x > knots[-1]),
        )

    if host_knots:
        anchor, residual, keys, upper, _ = host_knot_coordinates(knots, dtype)
        widths = jnp.asarray(np.diff(knots), dtype)
    else:
        anchor = keys = jnp.asarray(knots, dtype)
        residual = jnp.zeros_like(anchor)
        widths = jnp.diff(anchor)
        upper = anchor[-1]

    if host_x:
        rounded = x.astype(dtype)
        downward = np.nextafter(rounded, dtype.type(-np.inf))
        query = jnp.asarray(np.where(x < rounded, downward, rounded))
        high = jnp.asarray(rounded)
        low = jnp.asarray(
            np.subtract(x, rounded, where=np.isfinite(x), out=np.zeros_like(rounded))
        )
        below = query < keys[0]
        above = (high - upper) + low > 0
    else:
        query = high = jnp.asarray(x, dtype)
        low = 0.0
        below, above = query < keys[0], query > upper
    i = jnp.clip(jnp.searchsorted(keys, query, side="right") - 1, 0, keys.size - 2)
    dl = (high - anchor[i]) + (low - residual[i])
    dr = (high - anchor[i + 1]) + (low - residual[i + 1])
    return i, dl, dr, widths[i], below, above


def _interp_axis(x, xp, fp, axis, pointwise, left, right):
    """Share interval selection between ordinary and pointwise table reads."""
    for fill in (left, right):
        if isinstance(fill, str) and fill not in ("clamp", "extrapolate", "raise"):
            raise ValueError(f"Unknown tail policy {fill!r}.")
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
    matched = x.ndim if pointwise else 0
    if pointwise and samples.shape[1 : 1 + matched] != x.shape:
        raise ValueError("Pointwise sample axes must match the query shape.")
    shape = x.shape + (1,) * (samples.ndim - 1 - matched)
    if xp.size == 1:
        value = jnp.broadcast_to(samples[0], x.shape + samples.shape[1 + matched :])
        if isinstance(x, jax.Array) and not isinstance(xp, jax.Array):
            _, _, lower, upper, _ = host_knot_coordinates(xp, dtype)
            below, above = x < lower[0], x > upper
        elif not isinstance(x, jax.Array) and isinstance(xp, jax.Array):
            rounded = x.astype(dtype)
            delta = (jnp.asarray(rounded) - xp[0]) + jnp.asarray(x - rounded, dtype)
            below, above = delta < 0, delta > 0
        else:
            below, above = x < xp[0], x > xp[0]
    else:
        i, dl, dr, width, below, above = _bracket(x, xp, dtype)
        indices = (
            jnp.indices(x.shape, dtype=jnp.int32, sparse=True) if pointwise else ()
        )
        lo, hi = samples[(i, *indices)], samples[(i + 1, *indices)]
        near = jnp.abs(dl) <= jnp.abs(dr)
        offset = jnp.where(near, dl, dr)
        for fill, mask in ((left, below), (right, above)):
            if not isinstance(fill, str) or fill != "extrapolate":
                offset = jnp.where(mask, 0, offset)
        # Two traced knots can be equal. Their offset is zero then, and so is the step.
        width = jnp.where(width == 0, 1, width)
        base = jnp.where(near.reshape(shape), lo, hi)
        value = base + (offset / width).reshape(shape) * (hi - lo)
    for fill, mask, endpoint in (
        (left, below, samples[0]),
        (right, above, samples[-1]),
    ):
        if isinstance(fill, str):
            if fill == "extrapolate":
                continue
            if fill == "raise":
                message = "Query outside knot range."
                if is_traced(mask):
                    value = eqx.error_if(value, jnp.any(mask), message)
                elif np.any(mask):
                    raise ValueError(message)
                continue
            fill = None
        value = jnp.where(
            mask.reshape(shape), endpoint if fill is None else fill, value
        )
    return value
