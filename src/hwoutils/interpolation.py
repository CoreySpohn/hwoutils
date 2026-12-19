"""Piecewise-linear interpolation on a one-dimensional grid."""

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from hwoutils.leaves import HostGrid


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


def _as_inexact(value, *peers):
    """Cast to the common inexact dtype, retaining weak scalar promotion."""
    dtype, weak = jax.dtypes.result_type(value, *peers, return_weak_type_flag=True)
    if weak:
        # An explicit dtype would turn a weak table into a strong operand.
        value = jnp.asarray(value)
        if not jnp.issubdtype(value.dtype, jnp.inexact):
            value = value * 1.0
        if jnp.issubdtype(dtype, jnp.complexfloating) and not jnp.iscomplexobj(value):
            value = jax.lax.complex(value, jnp.zeros_like(value))
        return value
    if not jnp.issubdtype(dtype, jnp.inexact):
        dtype = np.float64 if dtype.itemsize == 8 else np.float32
    return jnp.asarray(value, dtype=dtype)


@jax.jit
def _interpolate(x, xp, fp):
    """Weight adjacent samples using only the interval coordinates."""
    if xp.size == 1:
        return jnp.broadcast_to(_as_inexact(fp[0], x), x.shape)

    upper = jnp.clip(jnp.searchsorted(xp, x, side="right"), 1, xp.size - 1)
    x_lo, f_lo = xp[upper - 1], fp[upper - 1]
    width = xp[upper] - x_lo
    # Guard both the quotient and its gradient on nearly coincident knots.
    tiny = jnp.abs(width) <= np.spacing(jnp.finfo(xp.dtype).eps)
    fraction = (x - x_lo) / jnp.where(tiny, jnp.ones_like(width), width)
    return jnp.where(tiny, f_lo, f_lo + fraction * (fp[upper] - f_lo))


def _interpolate_host_grid(x, grid, fp, left, right):
    """Read a table on a host float64 grid in the dtype of the queries and values.

    The grid never promotes the result: the working dtype comes from ``x`` and
    ``fp``, and the knots enter as anchors and residuals. Returns the working
    ``x`` and ``fp``, the value, and the two out-of-support masks.
    """
    if isinstance(x, (list, tuple)):
        x = jnp.asarray(x)
    if jnp.iscomplexobj(x):
        raise ValueError("Interpolation coordinates must be real.")
    work = jnp.result_type(x, fp, 1.0)
    coordinate = np.dtype(jnp.finfo(work).dtype)
    knots = grid.values
    if knots.size < 2 or jnp.shape(fp) != knots.shape:
        raise ValueError("a host grid and its samples must share shape (N,), N >= 2.")
    x = jnp.asarray(x, dtype=coordinate)
    fp = jnp.asarray(fp, dtype=work)
    anchor, residual, lower, upper, _ = host_knot_coordinates(knots, coordinate)
    widths = jnp.asarray(np.diff(knots), dtype=coordinate)
    i = jnp.clip(jnp.searchsorted(lower, x, side="right") - 1, 0, knots.size - 2)
    delta = (x - anchor[i]) - residual[i]
    # Guard degenerate widths for finite gradients when a tiny host interval
    # is too small for the working dtype.
    tiny = widths[i] <= np.spacing(np.finfo(coordinate).eps)
    below, above = x < lower[0], x > upper
    frozen = tiny
    if not isinstance(left, str):
        frozen = frozen | below
    if not isinstance(right, str):
        frozen = frozen | above
    fraction = jnp.where(frozen, 0, delta) / jnp.where(tiny, 1, widths[i])
    value = fp[i] + fraction * (fp[i + 1] - fp[i])
    return x, fp, value, (below, above)


def interp_linear(
    x: ArrayLike,
    xp: "ArrayLike | HostGrid",
    fp: ArrayLike,
    left: ArrayLike | str | None = None,
    right: ArrayLike | str | None = None,
) -> jax.Array:
    """Interpolate real or complex table values on a finite, increasing grid.

    The interval and its weights depend only on the coordinates, so the
    endpoint-clamped interpolation can be transposed with respect to ``fp``.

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
        fp: Sample values at the knots, with the same shape as ``xp``.
        left: Fill below the first knot. Defaults to the first sample. Use
            ``"extrapolate"`` to extend the first segment.
        right: Fill above the last knot. Defaults to the last sample. Use
            ``"extrapolate"`` to extend the last segment.

    Returns:
        Interpolated values with the shape of ``x``. A singleton table is
        constant, subject to any supplied boundary fills.

    Raises:
        ValueError: If the table shapes are invalid, the coordinates are
            complex, or an extrapolation string is unrecognized.
    """
    for fill in (left, right):
        if isinstance(fill, str) and fill != "extrapolate":
            raise ValueError(f"Unknown extrapolation mode {fill!r}.")
    if isinstance(fp, (list, tuple)):
        fp = jnp.asarray(fp)
    if isinstance(xp, HostGrid):
        x, fp, value, (below, above) = _interpolate_host_grid(x, xp, fp, left, right)
    else:
        if isinstance(xp, (list, tuple)):
            xp = jnp.asarray(xp)
        x, xp = _as_inexact(x, xp), _as_inexact(xp, x)
        if jnp.iscomplexobj(x):
            raise ValueError("Interpolation coordinates must be real.")
        fp = _as_inexact(fp)
        if xp.ndim != 1 or xp.size == 0 or fp.shape != xp.shape:
            raise ValueError("xp and fp must be nonempty 1-D arrays of equal shape.")
        value = _interpolate(x, xp, fp)
        below, above = x < xp[0], x > xp[-1]
    for fill, mask, endpoint in ((left, below, fp[0]), (right, above, fp[-1])):
        if isinstance(fill, str):
            continue
        fill = endpoint if fill is None else fill
        value = jnp.where(mask, _as_inexact(fill, value), value)
    return value
