"""Values between samples of something that has no waves finer than a cutoff.

A sum of the samples under a sinc gives them, and that needs many samples. A short read
does the same with a few: the samples are filtered once, and each read weighs the few
filtered samples around its place with a smooth bump. The filter undoes in advance what
the bump does to a wave. This is the interpolation of a nonuniform fast Fourier
transform (Dutt and Rokhlin 1993; Fessler and Sutton 2003; Barnett, Magland and af
Klinteberg 2019), with the division by the transform of the kernel done among the
samples.

:class:`ShortRead` is what a caller needs. :func:`filtered_kernel` is the design below
it, for a reader that keeps its samples in a way of its own.
"""

import math
from functools import cached_property, lru_cache

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike
from scipy.special import i0

from hwoutils.kernels import kaiser_bessel
from hwoutils.leaves import require_range
from hwoutils.numerics import eps
from hwoutils.precision import like

__all__ = ["FilteredKernel", "ShortRead", "filtered_kernel"]

# Trial shapes: beta = factor * pi * points * (1 - cycles).
_BETA_FACTORS = tuple(0.5 + 0.04 * step for step in range(16))
_FIT_FREQUENCIES = 400
_CHECK_FREQUENCIES = 301
_REACH = 8.0
"""Samples on each side that a filter takes, times ``1 - 2 * cycles``. With half of that
the worst wave is read 100 times worse near the ends. With twice as many the noise of
the samples grows there by factors of 10 to 1000."""
_AT_ONCE = 2**21  # weights of filters, 16 MiB of them
_REGISTERED = 1e-9  # tol: algorithm, a place on the rim of the room, in samples


class FilteredKernel:
    """A short kernel for waves up to a cutoff, and the filters that undo its blur.

    A read at the place ``t`` sums ``kaiser_bessel(t - k, points, beta) / scale * c_k``.
    The coefficients ``c_k`` are the samples under the filter of the sample ``k``, which
    depends on how many samples there are on each side of it. Made by
    :func:`filtered_kernel`, on the host and in 64 bits.

    Attributes:
        points: Filtered samples that a read weighs.
        reach: Samples on each side that a filter takes where there are enough.
        cycles: Highest frequency of the samples, in cycles per sample.
        beta: Shape of the kernel.
        scale: Mean sum of the kernel over the points of a read.
    """

    def __init__(self, points, reach, cycles, beta):
        """Take a shape of the kernel. The filters are made when they are asked for."""
        self.points, self.reach, self.cycles, self.beta = points, reach, cycles, beta
        place = (8.0 * np.arange(64) + 0.5) / 512.0
        offsets = np.arange(-points, points + 1)
        weights = kaiser_bessel(place[:, None] - offsets, points, beta, xp=np)
        self.scale = float(np.mean(np.sum(weights, 1)))
        self._filters = {}

    def transform(self, frequency) -> np.ndarray:
        """Return the Fourier transform of the kernel at cycles per sample.

        It is ``points * sinh(z) / (z * I0(beta))`` with
        ``z**2 = beta**2 - (pi * points * frequency)**2``, and ``sin(z) / z`` beyond the
        main lobe.
        """
        frequency = np.asarray(frequency, dtype=np.float64)
        square = self.beta**2 - (np.pi * self.points * frequency) ** 2
        root = np.sqrt(np.abs(square))
        safe = np.where(root > 0, root, 1.0)
        lobe = np.where(square >= 0, np.sinh(safe), np.sin(safe)) / safe
        return self.points * np.where(root > 0, lobe, 1.0) / i0(self.beta)

    def filter(self, left: int, right: int) -> np.ndarray:
        """Return the filter of a sample with so many samples on each side of it.

        It is the least-squares fit of ``scale / transform`` over the waves up to the
        cutoff, and the shortest vector of those that fit as well. Nothing is asked of
        finer waves, which keeps the filter short. On a narrow band the system lacks
        rank, and singular values below the rounding of 64 bits are left out.

        Args:
            left: Number of samples on the low side.
            right: Number of samples on the high side.

        Returns:
            Weights of the samples ``-left`` to ``right``.
        """
        key = (left, right)
        if key not in self._filters:
            if left < right:
                value = self.filter(right, left)[::-1]
            else:
                value = self._fit(left, right)
                if left == right:
                    value = 0.5 * (value + value[::-1])
            self._filters[key] = value
        return self._filters[key]

    def _fit(self, left, right):
        offsets = np.arange(-left, right + 1)
        frequency = np.linspace(0.0, self.cycles, _FIT_FREQUENCIES)
        phase = 2 * np.pi * frequency[:, None] * offsets[None, :]
        system = np.concatenate([np.cos(phase), np.sin(phase)])
        target = np.concatenate(
            [self.scale / self.transform(frequency), np.zeros(_FIT_FREQUENCIES)]
        )
        rcond = eps(np.float64) * max(system.shape)
        return np.linalg.lstsq(system, target, rcond=rcond)[0]

    def transfer(self, left: int, right: int, frequency) -> np.ndarray:
        """Return what :meth:`filter` makes of waves, relative to its own sample."""
        offsets = np.arange(-left, right + 1)
        phase = 2j * np.pi * frequency[:, None] * offsets[None, :]
        return np.exp(phase) @ self.filter(left, right)

    def terms(self, places, frequency) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return what each coefficient adds to a read of waves, before their filter.

        Args:
            places: Places of reads between two samples, from 0 to 1, shape (P,).
            frequency: Waves in cycles per sample, shape (F,).

        Returns:
            Offsets (K,) of the samples, the weights (P, K) of the kernel over its
            scale, and these times the wave from each place to each sample, (P, K, F).
        """
        half = self.points // 2
        offsets = np.arange(-half - 1, half + 2)
        away = places[:, None] - offsets
        weight = kaiser_bessel(away, self.points, self.beta, xp=np) / self.scale
        shift = offsets[None, :, None] - places[:, None, None]
        wave = np.exp(2j * np.pi * shift * frequency[None, None, :])
        return offsets, weight, weight[:, :, None] * wave

    def _worst(self) -> float:
        """Return the largest error of a wave, read far from the ends."""
        frequency = np.linspace(0.0, self.cycles, _CHECK_FREQUENCIES)
        _, _, terms = self.terms((8.0 * np.arange(64) + 0.5) / 512.0, frequency)
        read = terms.sum(1) * self.transfer(self.reach, self.reach, frequency)
        return float(np.max(np.abs(read - 1.0)))

    def matrix(self, count: int) -> np.ndarray:
        """Return the matrix that filters ``count`` samples, a row for each sample."""
        matrix = np.zeros((count, count))
        for row in range(count):
            left, right = min(self.reach, row), min(self.reach, count - 1 - row)
            matrix[row, row - left : row + right + 1] = self.filter(left, right)
        return matrix

    @cached_property
    def polynomials(self) -> np.ndarray:
        """Return one polynomial for the weight of each point of a read.

        A place between two samples is at ``x`` from -1 to 1. The weights at
        ``points / 2`` samples on each side, the lowest first, are the sum of
        ``polynomials[n] * x**n``, to 2e-9 of the peak for 6 points and to 4e-12 for 8
        and more. They cost a tenth of the time of the Bessel functions. ``points`` has
        to be even.
        """
        x = np.cos(np.pi * (np.arange(4 * self.points) + 0.5) / (4 * self.points))
        away = (x[:, None] + 1) / 2 + self.points // 2 - 1 - np.arange(self.points)
        weights = kaiser_bessel(away, self.points, self.beta, xp=np) / self.scale
        return np.polynomial.polynomial.polyfit(x, weights, self.points + 3)


@lru_cache(maxsize=64)
def filtered_kernel(points: int, reach: int, cycles: float) -> FilteredKernel:
    """Choose the shape of a short kernel that reads the worst wave best.

    Args:
        points: Filtered samples that a read weighs.
        reach: Samples on each side that a filter takes.
        cycles: Highest frequency of the samples, in cycles per sample, below 0.5.

    Returns:
        The kernel. It is kept, and the filters that were made for it with it.
    """
    require_range("The design band", cycles, 0.0, 0.5, open_low=True, open_high=True)
    trials = (
        FilteredKernel(
            points, reach, cycles, factor * math.pi * points * (1.0 - cycles)
        )
        for factor in _BETA_FACTORS
    )
    return min(trials, key=FilteredKernel._worst)


def _pair(kind):
    """Return a converter of one value, or of two, to two values of a kind."""
    return lambda x: tuple(kind(one) for one in np.broadcast_to(x, 2).tolist())


class ShortRead(eqx.Module):
    """Values between the samples of a table that has no waves finer than a cutoff.

    ::

        read = ShortRead(cycles=0.375, count=69)
        table = read.filtered(samples)  # (..., y, x), once
        values = read.at(table, x, y)  # as often as you like
        light_on_samples = read.deposit(light, x, y)  # the transpose

    Places ``x`` and ``y`` count in samples from the first one, along the last axis of
    the samples and along the one before it. Everything can be differentiated in the
    samples, the light and the places.

    **How well it reads.** :attr:`error` states the largest error of any wave up to the
    cutoff, anywhere in the room, and :attr:`noise` how much of an independent scatter
    of the samples goes into a value. With a margin of 7:

    ================================= ====== ====== ====== ====== ======
    Cycles per sample                 0.25   0.3    0.35   0.375  0.4
    ================================= ====== ====== ====== ====== ======
    Error, 10 points                  6e-8   1e-6   1e-5   4e-5   1.3e-4
    Error, 8 points                   6e-7   3e-6   2e-5   5e-5   1.8e-4
    Noise in a corner of the room     1.2    1.5    2.7    4.3    11
    Noise in the middle               0.90   0.92   0.95   0.97   0.98
    ================================= ====== ====== ====== ====== ======

    An image is read better than that, since little of it is at the cutoff. A wave
    beyond the cutoff is read wrongly at once. Samples that scatter need a wider margin,
    or zeros laid around them where they end in nothing.

    The numbers are for 69 samples and more. In a short table both ends cut the filters.
    At 0.375 cycles the error is then 1e-4 for 27 samples and 7e-4 for 21, and the noise
    in a corner is up to 140 for 41 to 47 samples. Rounding is all the noise that a
    computed table has.

    **The room.** The first and the last ``margin`` samples of an axis only serve the
    reads of places further in. A place outside is read as zero, with a slope of zero,
    and so is one that is not finite. :meth:`holds` tells which.

    **In 32 bits** the filter loses what cancels in it. At 0.375 cycles an image keeps
    1e-5 of its peak, and light that :meth:`deposit` puts there from single places 2e-3,
    or 2e-4 with 8 points. Filter in 64 bits and read in 32 where that is too much.

    **One value that is not finite** spoils the whole table: the filter carries it into
    every sample. Put a number there first.

    A read costs ``points**2`` products for each table, and holds that many numbers at a
    time: read many places of many tables in parts. The filter costs ``2 * count**3``
    for each table. For a few places in a table that is read once, :meth:`weights` costs
    less.

    Attributes:
        cycles: Highest frequency of the samples along (y, x), in cycles per sample,
            below 0.5. One number stands for both.
        count: Samples along (y, x). One number stands for both.
        points: Filtered samples along each axis that a read weighs, an even number.
        margin: Samples at each end that no place lies between. At least half of
            ``points``. More of them make the error smaller.
        reach: Samples on each side that the filter takes, or None for the length that
            the cutoff asks for. A shorter one keeps to itself what a wrong sample does,
            and reads worse.
    """

    cycles: tuple[float, float] = eqx.field(static=True, converter=_pair(float))
    count: tuple[int, int] = eqx.field(static=True, converter=_pair(int))
    points: int = eqx.field(static=True, default=10)
    margin: int = eqx.field(static=True, default=7)
    reach: int | None = eqx.field(static=True, default=None)

    def __check_init__(self):
        """Refuse waves that the samples do not hold, and a table without a room."""
        for cycles in self.cycles:
            if not 0 < cycles < 0.5:
                raise ValueError(
                    f"samples hold waves of less than 0.5 cycles per sample, and these "
                    f"have {cycles:.3g}"
                )
        if self.points < 2 or self.points % 2:
            raise ValueError("points must be even and at least 2")
        if self.margin < self.points // 2:
            raise ValueError("the margin must be at least half of points")
        if self.reach is not None and self.reach < 1:
            raise ValueError("the filter must reach at least 1 sample")
        if min(self.count) <= 2 * self.margin:
            raise ValueError(
                f"{self.count} samples leave no room for a place with {self.margin} at "
                "each end"
            )

    def _kernel(self, axis) -> FilteredKernel:
        # Rounded, so that 0.3 and 3 * 0.1 have one design.
        cycles = round(self.cycles[axis], 12)
        reach = self.reach or math.ceil(_REACH / (1 - 2 * cycles))
        return filtered_kernel(self.points, reach, cycles)

    def _filter(self, axis) -> np.ndarray:
        return _matrix(self._kernel(axis), self.count[axis])

    def filtered(self, samples: ArrayLike, known: np.ndarray | None = None) -> Array:
        """Return the table that :meth:`at` reads, of the same shape (..., y, x).

        Args:
            samples: Real or complex samples, shape (..., y, x).
            known: Which samples there are, fixed and of shape (y, x), or None for all.
                A table over a disk needs no corners. The samples of each row and of
                each column have to lie side by side. The others are not used, and the
                room ends as far before them as before the end of a table. Lay a disk
                ``sqrt(2) * margin`` samples larger than the places. The waves of an
                image, up to the cutoff in any direction, are then read to twice
                :attr:`error`, and those at the cutoff along both axes to five times it.
        """
        samples = _ending_in(self.count, "samples", samples)
        if known is None:
            up, across = (like(self._filter(axis), samples) for axis in (0, 1))
            return up @ samples @ across.T
        known = np.asarray(known, dtype=bool)
        if known.shape != self.count:
            raise ValueError(f"known must have the shape {self.count}")
        samples = jnp.where(known, samples, jnp.zeros_like(samples))
        part = _filter_lines(self._kernel(1), known, samples)
        part = _filter_lines(self._kernel(0), known.T, jnp.swapaxes(part, -2, -1))
        return jnp.swapaxes(part, -2, -1)

    def holds(self, x: ArrayLike, y: ArrayLike) -> Array:
        """Return whether places lie in the room, those on its rim included."""
        return self._held(jnp.asarray(x), 1) & self._held(jnp.asarray(y), 0)

    def _held(self, at, axis) -> Array:
        # A place on the rim that was worked out in 32 bits is off by a few roundings.
        slack = max(_REGISTERED, 4 * self.count[axis] * eps(jnp.result_type(at, 0.0)))
        rim = self.margin - slack
        return (at >= rim) & (at <= self.count[axis] - 1 - rim)

    def near(self, at: ArrayLike, axis: int = 0) -> tuple[Array, Array]:
        """Return the filtered samples that a read weighs along one axis.

        For a table that is kept in a way of its own.

        Args:
            at: Places along the axis, of any shape.
            axis: 0 along y, 1 along x.

        Returns:
            The first sample of each read, and the weights of ``points`` of them from
            there on, with these as the last axis. All zero outside the room.
        """
        at = 1.0 * jnp.asarray(at)
        held = self._held(at, axis)
        # A place that cannot be read must not reach the weights: it may be infinite.
        at = jnp.where(held, at, jnp.full_like(at, self.margin))
        low = jnp.floor(at)
        x = (2 * (at - low) - 1)[..., None]
        *rest, weights = self._kernel(axis).polynomials.astype(at.dtype)
        for row in reversed(rest):
            weights = weights * x + row
        first = low.astype(jnp.int32) - (self.points // 2 - 1)
        return first, jnp.where(held[..., None], weights, jnp.zeros_like(weights))

    def at(self, table: ArrayLike, x: ArrayLike, y: ArrayLike) -> Array:
        """Read a filtered table.

        Args:
            table: What :meth:`filtered` returns, real or complex, shape (..., y, x).
            x: Places along the last axis, in samples from the first one.
            y: The same along the axis before it. It broadcasts with ``x``.

        Returns:
            Values, shape ``(..., *places)``. Zero outside the room.
        """
        table = _ending_in(self.count, "table", table)
        x, y = jnp.broadcast_arrays(1.0 * jnp.asarray(x), 1.0 * jnp.asarray(y))

        def one(x, y):
            (row, up), (column, across) = self.near(y, 0), self.near(x, 1)
            start = *(jnp.int32(0),) * (table.ndim - 2), row, column
            block = (*table.shape[:-2], self.points, self.points)
            part = jax.lax.dynamic_slice(table, start, block)
            # One axis at a time: a product of all three at once was wrong on some CPUs.
            return (part @ across) @ up

        values = jax.vmap(one, out_axes=-1)(jnp.ravel(x), jnp.ravel(y))
        return values.reshape(*table.shape[:-2], *x.shape)

    def deposit(self, light: ArrayLike, x: ArrayLike, y: ArrayLike) -> Array:
        """Put light at some places onto the samples.

        It is the transpose of ``at(filtered(samples), x, y)``, so the sum of the light
        stays the same to :attr:`error`. Light on a sample can be negative. That of a
        place outside the room is left out.

        Args:
            light: Real or complex light, shape ``(..., *places)``.
            x: Places as for :meth:`at`.
            y: Places as for :meth:`at`.

        Returns:
            Light on the samples, shape (..., y, x).
        """
        places = jnp.broadcast_shapes(jnp.shape(x), jnp.shape(y))
        light = _ending_in(places, "light", light)
        light = light.astype(jnp.result_type(light, x, y))
        lead = light.shape[: light.ndim - len(places)]
        samples = jax.ShapeDtypeStruct((*lead, *self.count), light.dtype)
        read = lambda samples: self.at(self.filtered(samples), x, y)  # noqa: E731
        return jax.linear_transpose(read, samples)(light)[0]

    def weights(self, at: ArrayLike, axis: int = 0) -> Array:
        """Return the weight of every sample of one axis in reads along it.

        For places on the crossings of a few rows and columns, or a few places in a
        table that is read once:
        ``read.weights(y, 0) @ samples @ read.weights(x, 1).T``.

        Args:
            at: Places along the axis, of any shape.
            axis: 0 along y, 1 along x.

        Returns:
            Weights of the samples before the filter, shape ``(*places, count)``. Those
            of a place outside the room are zero.
        """
        first, weights = self.near(at, axis)
        rows = like(self._filter(axis), weights)[
            first[..., None] + jnp.arange(self.points, dtype=jnp.int32)
        ]
        return jnp.einsum("...k,...kn->...n", weights, rows)

    @property
    def error(self) -> float:
        """Largest error of a wave up to the cutoff along both axes, in its amplitudes.

        It is that of the worst wave in the worst place of the room, worked out from the
        weights. Along one axis it is half as large.
        """
        one, other = (figure[0] for figure in self._figures)
        return one + other + one * other

    @property
    def noise(self) -> float:
        """Largest scatter of a value whose samples have an independent scatter of 1.

        It is that of the worst place, on the rim of the room. In the middle of a table
        it is below 1, like that of a sinc.
        """
        one, other = (figure[1] for figure in self._figures)
        return one * other

    @property
    def _figures(self):
        """Return error and noise along each axis."""
        rest = self.points, self.margin
        return [_figures(self._kernel(i), self.count[i], *rest) for i in (0, 1)]


@lru_cache(maxsize=32)
def _matrix(kernel, count) -> np.ndarray:
    matrix = kernel.matrix(count)
    matrix.setflags(write=False)
    return matrix


def _filter_lines(kernel, known, samples) -> Array:
    """Filter each line of a table (..., M, N) that has gaps at its ends."""
    # The filters of all lines at once would be (M, N, N) numbers.
    lines, parts = max(1, _AT_ONCE // known.shape[1] ** 2), []
    for k in range(0, len(known), lines):
        filters = like(_filters(kernel, known[k : k + lines]), samples)
        some = samples[..., k : k + lines, :]
        parts.append(jnp.einsum("mjn,...mn->...mj", filters, some))
    return jnp.concatenate(parts, axis=-2)


def _filters(kernel, known) -> np.ndarray:
    """Return the filter of each line of a table (M, N) with gaps at its ends."""
    filters = np.zeros((*known.shape, known.shape[1]))
    for line, some in zip(filters, known, strict=True):
        at = np.flatnonzero(some)
        if at.size:
            first, last = at[0], at[-1] + 1
            if at.size < last - first:
                raise ValueError("the known samples of a line must lie side by side")
            line[first:last, first:last] = _matrix(kernel, at.size)
    return filters


@lru_cache(maxsize=64)
def _figures(kernel, count, points, margin) -> tuple[float, float]:
    """Return the largest error of a wave and the largest rms weight in the room."""
    # The two halves of a room are alike, and beyond the longest filter nothing changes.
    steps = min((count - 1) // 2 - margin, kernel.reach + points) + 1
    part = (1 - np.cos(np.pi * np.arange(17) / 16)) / 2
    at = (margin + np.arange(steps)[:, None] + part * (1 - 2e-9) + 1e-9).ravel()
    at = np.minimum(at, count - 1 - margin)
    # At an integer the read takes one endpoint of the bump. The
    # strict support test on the analytic bump would omit both.
    low = np.floor(at).astype(int)
    columns = low[:, None] + np.arange(points) - (points // 2 - 1)
    x = 2 * (at - low) - 1
    weights = np.zeros((len(at), count))
    weights[np.arange(len(at))[:, None], columns] = np.polynomial.polynomial.polyval(
        x, kernel.polynomials
    ).T
    weights = weights @ _matrix(kernel, count)
    turn = 2j * np.pi * np.linspace(0, kernel.cycles, _CHECK_FREQUENCIES)[:, None]
    missed = np.exp(turn * np.arange(count)) @ weights.T - np.exp(turn * at)
    noise = np.sqrt(np.sum(weights**2, axis=1))
    return float(np.abs(missed).max()), float(noise.max())


def _ending_in(shape, name, values) -> Array:
    """Return values as floats, or refuse those whose last axes have another shape."""
    values = 1.0 * jnp.asarray(values)
    if values.shape[values.ndim - len(shape) :] != tuple(shape):
        raise ValueError(f"{name} must end in the shape {shape}, got {values.shape}")
    return values
