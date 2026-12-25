"""Reads between band-limited samples against waves, whose values are known anywhere."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from hwoutils import ShortRead
from hwoutils.short_read import filtered_kernel
from hwoutils.testing import assert_precision_closed, precision_pair, ulps

READ = ShortRead(cycles=(0.375, 0.3), count=(41, 47))
"""A table whose axes differ in length and in their finest wave."""


def waves(read, count=200):
    """Draw waves (y, x) up to the cutoff of each axis, those of its corners first."""
    part = np.random.default_rng(1).uniform(-1, 1, (count, 2))
    part[:4] = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    return part * read.cycles


def values(waves, x, y):
    """Return waves of amplitude 1 at places, one row for each wave."""
    turn = np.multiply.outer(waves[:, 1], x) + np.multiply.outer(waves[:, 0], y)
    return np.exp(2j * np.pi * turn)


def places(read, count=300):
    """Draw places x and y all over the room: its corners, samples and beside them."""
    part = np.random.default_rng(0).uniform(-1, 1, (count, 2))
    part[:4] = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    ny, nx = read.count
    at = (np.array([nx, ny]) - 1) / 2
    at = at + part * (at - read.margin)
    at[4:20] = np.round(at[4:20])
    at[20:36] = np.round(at[20:36]) - 1e-9
    return at.T


def table(read, seed=2, lead=()):
    """Return the sum of some waves on the samples, a table without finer ones."""
    rng = np.random.default_rng(seed)
    y, x = np.indices(read.count)
    size = rng.normal(size=(*lead, 200))
    return np.tensordot(size, values(waves(read), x, y).real, 1)


@pytest.mark.float64_only(reason="the error is below the rounding of 32 bits")
@pytest.mark.parametrize(
    ("read", "most"),
    [
        (READ, 2.5e-5),
        (ShortRead(0.25, 33), 5e-8),
        (ShortRead(0.375, 60, points=8), 3e-5),
        (ShortRead(0.1, 15, points=4), 2.5e-4),
        (ShortRead(0.3, 15), 4e-8),
        (ShortRead(0.25, 40, points=6, reach=6), 1e-4),
    ],
    ids=[
        "two axes",
        "10 points",
        "8 points",
        "one place",
        "one place at cutoff",
        "short filter",
    ],
)
def test_the_worst_wave_is_read_as_well_as_stated(read, most):
    """Waves in closed form, everywhere in the room, against the error it states.

    ``most`` is the promise for one axis, half of the error for both. Fails if a filter
    is short, misplaced or mirrored at one end, if x and y change places, or if the
    error leaves out the rim, where it is 10 times that in the middle.
    """
    y, x = np.indices(read.count)
    at, some = places(read), waves(read)
    got = read.at(read.filtered(values(some, x, y)), *at)
    missed = np.abs(got - values(some, *at)).max()
    assert 0.5 * read.error < missed < 1.01 * read.error
    assert read.error < 2 * most


@pytest.mark.float64_only(reason="the error is below the rounding of 32 bits")
def test_a_table_over_a_disk_needs_no_corners(monkeypatch):
    """Waves on a disk of points alone, read up to the margin before its edge.

    A corner of the points of a read may come closer to the edge than to a straight end,
    which costs up to twice the error (spike: 1.4 times).

    Fails if a sample that is not known counts, if the filters end at the end of the
    table and not at the edge of the disk (0.3), or if lines that are filtered in parts
    get the filters of others.
    """
    monkeypatch.setattr("hwoutils.short_read._AT_ONCE", 50_000)  # 11 lines at once
    read = ShortRead(0.3, (61, 65))
    y, x = np.indices(read.count)
    away = np.hypot(x - 32, y - 30)
    known, some = away <= 28.0, waves(read)
    samples = np.where(known, values(some, x, y), np.nan)
    turn, part = np.random.default_rng(0).uniform(0, 1, (2, 300))
    out = (28 - np.sqrt(2) * read.margin) * np.where(turn < 0.5, 1, np.sqrt(part))
    at = 32 + out * np.cos(9 * turn), 30 + out * np.sin(9 * turn)
    missed = np.abs(read.at(read.filtered(samples, known), *at) - values(some, *at))
    assert 0.1 * read.error < missed.max() < 2 * read.error
    with pytest.raises(ValueError, match="side by side"):
        read.filtered(samples, known & (away > 3))
    with pytest.raises(ValueError, match="known must have"):
        read.filtered(samples, known.T)


@pytest.mark.float64_only(reason="reads cancel large coefficients of white noise")
def test_white_noise_goes_into_a_value_as_stated():
    """Values of single samples of 1 give the weights, and their squares the noise.

    The rule by which the weights are found is not used. Fails if the scatter is that of
    the coefficients, which is thousands of times that of the samples, or if a long
    table lets more noise through in its middle than the samples have.
    """
    read = ShortRead(0.375, 33)
    along = np.linspace(7, 25, 145)
    each = jnp.eye(33 * 33).reshape(-1, 33, 33)
    weights = read.at(read.filtered(each), along, along)
    rms = np.sqrt(np.sum(np.asarray(weights) ** 2, axis=0))
    np.testing.assert_allclose(rms.max(), read.noise, rtol=0.02)
    for cycles in (0.1, 0.25, 0.375):
        assert ShortRead(cycles, 161, margin=79).noise < 1


@pytest.mark.parametrize("kind", [float, complex])
def test_the_transpose_and_the_weights_are_those_of_the_read(kind):
    """The sum of light times values is the same on the samples and at the places.

    Fails if a filter is not transposed, the light of a complex wave is conjugated, a
    place outside the room keeps its light, or one of the three uses other weights.
    """
    rng = np.random.default_rng(0)
    x, y = places(READ, 24).reshape(2, 4, 6)
    x[0, 5], y[1, 5] = 6.9, np.nan
    light = rng.normal(size=(2, 3, 4, 6)).astype(kind)
    samples = table(READ, lead=(2, 3)).astype(kind)
    if kind is complex:
        light, samples = light * (1 + 2j), samples * (2 - 1j)
    read = READ.at(READ.filtered(samples), x, y)
    onto = READ.deposit(light, x, y)
    assert read.shape == light.shape
    assert onto.shape == samples.shape
    scale = float(jnp.sum(jnp.abs(read * light)))
    tol = ulps(64, scale)
    np.testing.assert_allclose(jnp.sum(onto * samples), jnp.sum(read * light), atol=tol)
    np.testing.assert_array_equal(read[..., [0, 1], [5, 5]], 0)
    across, up = READ.weights(x[2], 1), READ.weights(y[2], 0)
    by_weights = jnp.einsum("sy,...yx,sx->...s", up, samples, across)
    tol = ulps(256, np.abs(samples).max())
    np.testing.assert_allclose(by_weights, read[..., 2, :], atol=tol)


@pytest.mark.medium(reason="second derivatives of a read and its transpose, 7 s")
@pytest.mark.float64_only(reason="finite differences at eps=1e-4")
def test_slopes_in_the_place():
    """Both derivatives between samples, and one-sided ones on a sample and the rim.

    A value jumps by the edge of the kernel where its samples change, so a difference
    across a sample says nothing. Fails if the slope there is that of the other side or
    lacks a sample, or if a place that cannot be read spoils that of another.
    """
    samples = jnp.asarray(table(READ))
    light = jnp.array([0.3, -1.1, 0.7])

    @jax.jit
    def both(at):
        onto = READ.deposit(light, *at)
        return READ.at(READ.filtered(samples), *at), jnp.sum(onto * samples)

    between = jnp.array([[7.4, 20.3, 38.7], [32.6, 7.2, 19.9]])
    check_grads(both, (between,), 2, modes=("fwd", "rev"), eps=1e-4, rtol=1e-5)
    on = jnp.array([[7.0, 20.0, 38.0], [7.0, 19.0, 7.0]])
    slope = jax.jvp(both, (on,), (jnp.ones((2, 3)),))[1][0]
    step = 1e-4
    now, one, two = (both(on + k * step)[0] for k in (0, 1, 2))
    np.testing.assert_allclose(slope, (4 * one - 3 * now - two) / 2 / step, rtol=1e-5)
    wrong = jnp.array([[jnp.nan, 6.0, 20.0], [20.0, 20.0, jnp.inf]])
    both_ways = jnp.concatenate((between, wrong), axis=1)
    grad = jax.grad(lambda at: jnp.sum(READ.at(READ.filtered(samples), *at)))(both_ways)
    np.testing.assert_array_equal(grad[:, 3:], 0)
    np.testing.assert_array_equal(READ.holds(*both_ways), [1, 1, 1, 0, 0, 0])
    alone = jax.grad(lambda at: jnp.sum(READ.at(READ.filtered(samples), *at)))(between)
    np.testing.assert_allclose(grad[:, :3], alone, rtol=1e-12)


def test_single_precision_loses_what_it_must():
    """Fails if a table in 32 bits is widened, or loses more than its rounding.

    A place 40 samples along is known to 4e-6 of a sample there, and the finest wave
    turns by 2.4 for each: 1e-5 of its amplitude. (basis: spike, 4e-6 of the peak)
    """
    x, y = places(READ, 40)
    samples = table(READ)

    def read(samples, x, y):
        return READ.at(READ.filtered(samples), x, y)

    if jax.config.jax_enable_x64:
        assert_precision_closed(read, *map(np.float32, (samples, x, y)))
        precision_pair(read, (samples, x, y), bound=1e-5 * np.abs(samples).max())
    # The rim itself, worked out from an angle and a step: it is 2.4e-7 samples off.
    step = np.linspace(0.01, 1.0, 100, dtype=np.float32)
    rim = np.float32(-16) * step / step + np.float32(23)
    rim = np.concatenate((rim, np.float32([6.9999995, 39.000004])))
    assert np.all(READ.holds(rim, np.full(rim.shape, 20, np.float32)))
    past = [6.5, 39.5, 20.0, 20.0], [20.0, 20.0, 6.5, 33.5]
    assert not np.any(READ.holds(*past))


@pytest.mark.float64_only(reason="host quadrature is compared to 1e-8")
@pytest.mark.parametrize("points", [6, 7, 8])
def test_the_transform_and_the_polynomials_of_the_kernel(points):
    """The kernel from its definition with ``np.i0``, integrated and at random places.

    Fails if the transform that a filter undoes is that of another kernel, or if the
    polynomials of a read are fitted too low, or in another order of its samples.
    """
    kernel = filtered_kernel(points, 12, 0.3)

    def bump(u):
        inside = np.maximum(1 - (2 * u / points) ** 2, 0)
        return np.i0(kernel.beta * np.sqrt(inside)) / np.i0(kernel.beta)

    along = np.linspace(-points / 2, points / 2, 40001)
    shape = bump(along)
    shape[[0, -1]] /= 2
    frequency = np.array([0.0, 0.11, 0.3, 0.45])
    due = np.cos(2 * np.pi * frequency[:, None] * along) @ shape * (along[1] - along[0])
    np.testing.assert_allclose(kernel.transform(frequency), due, rtol=1e-8)
    if points % 2:
        return
    part = np.random.default_rng(0).uniform(size=50)
    away = part[:, None] + points // 2 - 1 - np.arange(points)
    power = (2 * part[:, None] - 1) ** np.arange(points + 4)
    np.testing.assert_allclose(
        power @ kernel.polynomials, bump(away) / kernel.scale, rtol=0, atol=1e-9
    )


def test_a_short_filter_keeps_a_wrong_sample_to_itself():
    """A sample counts up to ``reach + points / 2`` from it, and not beyond.

    Fails if ``reach`` is not that of the filter.
    """
    read = ShortRead(0.25, 41, points=6, reach=6)
    table = read.filtered(jnp.zeros((41, 41)).at[20, 20].set(1.0))
    away = jnp.array([10.9, 11.1, 28.9, 29.1])
    np.testing.assert_array_equal(read.at(table, away, 20.3) != 0, [0, 1, 1, 0])


def test_a_read_that_cannot_hold_its_waves_is_refused():
    """Fails if a table is read that lacks samples, or whose shape is another one."""
    for wrong, message in (
        (dict(cycles=0.5), "less than 0.5 cycles"),
        (dict(cycles=np.nan), "less than 0.5 cycles"),
        (dict(cycles=(0.3, 0.0)), "less than 0.5 cycles"),
        (dict(points=7), "even"),
        (dict(margin=4), "at least half"),
        (dict(reach=0), "at least 1"),
        (dict(count=(40, 14)), "no room"),
    ):
        with pytest.raises(ValueError, match=message):
            ShortRead(**(dict(cycles=0.3, count=40) | wrong))
    for call in (READ.filtered, lambda t: READ.at(t, 9.0, 9.0)):
        with pytest.raises(ValueError, match="must end in the shape"):
            call(jnp.ones((47, 41)))
    with pytest.raises(ValueError, match="light must end in"):
        READ.deposit(jnp.ones(3), jnp.ones(4), 9.0)
    for band in (0.0, 0.5, np.nan):
        with pytest.raises(ValueError, match="design band must"):
            filtered_kernel(8, 3, band)


def test_a_read_is_a_setting():
    """Fails if a read cannot be a static field, or a second one compiles again."""
    calls = []

    @eqx.filter_jit
    def one(read, table, x):
        calls.append(1)
        return read.at(table, x, 9.5)

    for cycles in (0.3, 3 * 0.1):
        one(ShortRead(cycles, 21), jnp.ones((21, 21)), 9.2)
    assert len(calls) <= 2
    assert hash(ShortRead(0.3, 21)) == hash(ShortRead((0.3, 0.3), (21, 21)))
