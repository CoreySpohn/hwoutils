"""Image coordinate mapping with sub-pixel interpolation for JAX.

Adapted from the JAX project (PR #14218 by Louis Desdoigts); Apache 2.0.

At ``order=3`` the kernel is the Keys cubic convolution (``a = -0.5``,
Catmull-Rom), a true 4-tap interpolant. See ``hwoutils/docs/interpolation.md``
for details.

Original JAX source:
    https://github.com/google/jax/blob/main/jax/_src/scipy/ndimage.py
"""

import functools
import itertools
import operator
from collections.abc import Callable, Sequence

import jax.numpy as jnp
from jax import Array, jit, lax
from jax.typing import ArrayLike

from hwoutils.kernels import _keys_taps


def _nonempty_prod(arrs: Sequence[Array]) -> Array:
    return functools.reduce(operator.mul, arrs)


def _nonempty_sum(arrs: Sequence[Array]) -> Array:
    return functools.reduce(operator.add, arrs)


def _mirror_index_fixer(index: Array, size: int) -> Array:
    if size == 1:
        return jnp.zeros_like(index)
    s = size - 1
    return jnp.abs((index + s) % (2 * s) - s)


def _reflect_index_fixer(index: Array, size: int) -> Array:
    return jnp.floor_divide(_mirror_index_fixer(2 * index + 1, 2 * size + 1) - 1, 2)


_INDEX_FIXERS: dict[str, Callable[[Array, int], Array]] = {
    "constant": lambda index, size: index,
    "nearest": lambda index, size: jnp.clip(index, 0, size - 1),
    "wrap": lambda index, size: index % size,
    "mirror": _mirror_index_fixer,
    "reflect": _reflect_index_fixer,
}


def _round_half_away_from_zero(a: Array) -> Array:
    return a if jnp.issubdtype(a.dtype, jnp.integer) else lax.round(a)


def _nearest_indices_and_weights(coordinate: Array) -> list[tuple[Array, Array]]:
    index = _round_half_away_from_zero(coordinate).astype(jnp.int32)
    return [(index, 1)]  # no float weight, which would round a large integer


def _linear_indices_and_weights(coordinate: Array) -> list[tuple[Array, Array]]:
    lower = jnp.floor(coordinate)
    upper_weight = coordinate - lower
    lower_weight = coordinate.dtype.type(1) - upper_weight
    index = lower.astype(jnp.int32)
    return [(index, lower_weight), (index + 1, upper_weight)]


def _cubic_indices_and_weights(coordinate: Array) -> list[tuple[Array, Array]]:
    """Keys taps (a = -0.5, Catmull-Rom) at floor(x) + (-1, 0, 1, 2).

    The weights sum to one and recover each sample at its grid point.
    They reproduce linear and quadratic data on a uniform interior grid.
    Negative lobes can cause undershoot, and downsampling need not conserve flux.
    """
    lower = jnp.floor(coordinate)
    idx = lower.astype(jnp.int32)
    taps = _keys_taps(coordinate - lower)
    return [
        (idx + offset, tap) for offset, tap in zip((-1, 0, 1, 2), taps, strict=True)
    ]


def _map_coordinates(
    input: ArrayLike,
    coordinates: Sequence[ArrayLike],
    order: int,
    mode: str,
    cval: ArrayLike,
) -> Array:
    input_arr = jnp.asarray(input)
    coordinates_arr = [jnp.asarray(c) for c in coordinates]
    if any(jnp.iscomplexobj(c) for c in coordinates_arr):
        raise ValueError("coordinates must be real")
    coord_dtype = jnp.result_type(input_arr.real.dtype, *coordinates_arr, 1.0)
    coordinates_arr = [c.astype(coord_dtype) for c in coordinates_arr]
    cval = jnp.asarray(cval, input_arr.dtype)

    if len(coordinates_arr) != input_arr.ndim:
        raise ValueError(
            f"coordinates must be a sequence of length input.ndim = {input_arr.ndim}, "
            f"got {len(coordinates_arr)}"
        )

    index_fixer = _INDEX_FIXERS.get(mode)
    if index_fixer is None:
        raise NotImplementedError(
            f"jax.scipy.ndimage.map_coordinates does not support mode {mode!r}"
        )

    if mode == "constant":

        def is_valid(index, size):
            return (index >= 0) & (index < size)
    else:

        def is_valid(index, size):
            return True

    if order == 0:
        interp_fun = _nearest_indices_and_weights
    elif order == 1:
        interp_fun = _linear_indices_and_weights
    elif order == 3:
        interp_fun = _cubic_indices_and_weights
    else:
        raise NotImplementedError(
            f"map_coordinates only supports order 0, 1, or 3, got {order}"
        )

    valid_1d_interpolations = []
    for coordinate, size in zip(coordinates_arr, input_arr.shape, strict=True):
        interp_nodes = interp_fun(coordinate)
        valid_interp = []
        for index, weight in interp_nodes:
            fixed_index = index_fixer(index, size)
            valid = is_valid(index, size)
            valid_interp.append((fixed_index, weight, valid))
        valid_1d_interpolations.append(valid_interp)

    outputs = []
    for items in itertools.product(*valid_1d_interpolations):
        indices = []
        validities = []
        weights = []
        for index, weight, valid in items:
            indices.append(index)
            weights.append(weight)
            validities.append(valid)

        weight = _nonempty_prod(weights)
        if all(v is True for v in validities):
            contribution = input_arr[tuple(indices)]
        else:
            all_valid = _nonempty_prod(validities) if validities else True
            # An exterior neighbour with zero weight adds nothing, so a NaN or
            # infinite cval cannot reach a sample at an edge pixel centre.
            # Finite fills still contribute to the derivative of a zero tap.
            skip = (weight == 0) & ~jnp.isfinite(cval)
            fill = jnp.where(skip, jnp.zeros_like(cval), cval)
            contribution = jnp.where(all_valid, input_arr[tuple(indices)], fill)

        outputs.append(weight * contribution)

    result = _nonempty_sum(outputs)
    if jnp.issubdtype(input_arr.dtype, jnp.integer):
        result = _round_half_away_from_zero(result).astype(input_arr.dtype)
    return result.astype(input_arr.dtype)


def map_coordinates(
    input: ArrayLike,
    coordinates: Sequence[ArrayLike],
    order: int,
    mode: str = "constant",
    cval: ArrayLike = 0.0,
) -> Array:
    """Map an input array onto new coordinates via sub-pixel interpolation.

    Args:
        input: The input array.
        coordinates: Sequence of coordinate arrays for each dimension.
        order: Interpolation order:

            - 0: nearest neighbor.
            - 1: linear.
            - 3: Keys cubic convolution (``a = -0.5``, Catmull-Rom). A
              true 4-tap interpolant with partition of unity at integer
              grid spacing, preserving samples at integer offsets and
              constant fields in the interior. It does not integrate pixel
              footprints. See ``docs/interpolation.md``.

        mode: Boundary handling ('constant', 'nearest', 'wrap', 'mirror',
            'reflect').
        cval: Value for 'constant' mode outside boundaries.

    Returns:
        Interpolated values at the given coordinates. Integer inputs are
        interpolated with floating-point coordinates, then rounded to the
        input dtype. Cast the input to float to retain fractional outputs.
    """
    return jit(_map_coordinates, static_argnums=(2, 3))(
        input, coordinates, order, mode, cval
    )
