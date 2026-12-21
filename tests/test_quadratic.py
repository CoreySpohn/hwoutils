"""Dense references for compressed linear models."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hwoutils import Layout, Quadratic
from hwoutils.testing import ulps

pytestmark = pytest.mark.float64_only(reason="Square-root inference requires float64")


def test_combine_and_profile():
    """Catch score, constant, permutation and prior errors over two QR passes."""
    rng = np.random.default_rng(42)
    a, y, g = rng.normal(size=(12, 3)), rng.normal(size=12), rng.normal(size=3)
    layout = Layout(("x", "y", "z"))
    data = Quadratic.from_whitened(a, y, layout=layout, g=g)
    prior = Quadratic.from_whitened(np.eye(3), layout=layout)
    model = data.add(prior)
    h = a.T @ a + np.eye(3)
    cov = np.linalg.inv(h)
    order = [2, 0]
    info = Quadratic.from_information(h, g, c0=y @ y / 2)
    # Two 12-term reductions, QR and dense solves. Allow 128 peak roundings.
    for result, expected in [
        (model.H, h),
        (model.step()[0], cov @ g),
        (model.step()[1], g @ cov @ g / 2),
        (model.logdet_gain(prior), np.linalg.slogdet(h)[1] / 2),
        (model.resolution(data), cov @ a.T @ a),
        (model.condition(order).H, h[order][:, order]),
        (
            data.principal_cosines([0], [1]),
            abs(a[:, 0] @ a[:, 1]) / np.linalg.norm(a[:, 0]) / np.linalg.norm(a[:, 1]),
        ),
    ]:
        np.testing.assert_allclose(result, expected, rtol=0, atol=float(ulps(128, 1.0)))
    for q in (model, info):
        sub = q.profile(order)
        for result, expected in [
            (sub.covariance(), cov[order][:, order]),
            (sub.step()[0], (cov @ g)[order]),
            (sub.c0, (y @ y - g[1] ** 2 / h[1, 1]) / 2),
        ]:
            np.testing.assert_allclose(
                result, expected, rtol=0, atol=float(ulps(128, 1.0))
            )
    with pytest.raises(ValueError, match="root"):
        info.rank()
    with pytest.raises(ValueError, match="root"):
        info.principal_cosines([0], [1])


def test_root_rank():
    """A Gram subtraction loses the small column. A double nuisance loses no rows."""
    a = jnp.array([[1.0, 1.0], [0.0, 2.0**-30]])
    q = Quadratic.from_whitened(a)
    assert q.rank() == 2
    weak = Quadratic.from_whitened([[1.0, 1.0], [0.0, 1.0e-9]])
    np.testing.assert_allclose(
        weak.profile((1,)).H[0, 0], 1.0e-18, rtol=0, atol=float(ulps(4, 1.0e-18))
    )
    for factor in (1.0, 1.0e-20, 1.0e20):
        row = jnp.array([1.0, factor])
        flat = Quadratic.from_whitened(row[None])
        assert flat.rank() == 1
        assert jnp.isinf(flat.variance(jnp.array([1.0, 0.0])))
        np.testing.assert_allclose(
            flat.variance(row), 1.0, rtol=0, atol=float(ulps(8, 1.0))
        )
        with pytest.raises(ValueError, match="proper"):
            flat.integrate(())
    assert q.profile((1,)).H[0, 0] == 2.0**-60
    q = Quadratic.from_whitened(
        jnp.diag(jnp.array([1.0, 0.0, 3.0])), jnp.array([1.0, 2.0, 3.0])
    )
    sub = q.profile((2,))
    assert q.rank() == 2 and sub.c0 == 6.5 and sub.rho == 2
    assert sub.H[0, 0] == 9


def test_transformed_gain():
    """Check the log determinant derivative through a batched elimination."""

    def gain(x):
        q = Quadratic.from_whitened(jnp.diag(jnp.stack((x, x))), prior_root=jnp.eye(2))
        return jnp.stack((q.profile((0,)).logdet(), q.integrate((0,)).c0))

    x = jnp.array([1.0, 2.0])
    derivative = eqx.filter_jit(eqx.filter_vmap(jax.jacrev(gain)))(x)
    slope = x / (1 + x * x)
    np.testing.assert_allclose(
        derivative,
        jnp.column_stack((2 * slope, slope)),
        rtol=0,
        atol=float(ulps(32, 1.0)),
    )


def test_nuisance_reference_scale():
    """A unit change or a second elimination must not change the projection."""
    a = jnp.array([[1.0, 0.0, 0.0], [0.0, 1.0e-20, 1.0], [0.0, 0.0, 1.0]])
    q = Quadratic.from_whitened(a)
    assert q.profile((2,)).H[0, 0] == 1.0
    np.testing.assert_allclose(
        q.integrate((2,)).c0,
        np.log(1.0e-20 / (2 * np.pi)),
        rtol=0,
        atol=float(ulps(8, 48.0)),
    )
    a = jnp.array([[1.0, 1.0, 2.0], [2.0, 2.0, 1.0], [3.0, 3.0, 0.0]])
    q = Quadratic.from_whitened(a)
    once = q.profile((2,))
    twice = q.profile((1, 2)).profile((1,))
    np.testing.assert_allclose(twice.H, once.H, rtol=0, atol=float(ulps(64, 5.0)))


def test_flat_substitution():
    """Fails if cancellation noise sets the scale for a transformed column."""
    q = Quadratic.from_whitened([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    line = Layout(("u",))
    flat = q.substitute([0.0, 0.0], [[1.0], [-1.0]], layout=line)
    identity = q.profile((1,)).substitute([0.0], [[1.0]], layout=line)
    for model in (flat, identity):
        assert model.rank() == 0
        with pytest.raises(ValueError, match="proper"):
            model.integrate(())


def test_flat_schur_complement():
    """Fails if a zero Schur complement acquires a finite integral."""
    q = Quadratic.from_information([[9.0, 21.0], [21.0, 49.0]])
    for model in (
        q,
        q.integrate((1,)),
        q.substitute([0, 0], [[7], [-3]], layout=Layout(("u",))),
    ):
        with pytest.raises(ValueError, match="proper"):
            model.integrate(())


def test_rank_cutoff():
    """Fails if a negative or nonfinite tolerance admits a flat direction."""
    q = Quadratic.from_whitened([[0.0]])
    for cutoff in (-0.1, np.nan, np.inf):
        with pytest.raises(ValueError, match="cutoff"):
            q.integrate((), rtol=cutoff)


def test_profile_support():
    """Fails if an unsupported force, coupling or negative curvature is ignored."""
    for model in (
        Quadratic.from_whitened([[1.0, 0.0]], g=[0.0, 1.0]),
        Quadratic.from_information(np.diag([1.0, -1.0]), g=[0.0, 2.0]),
        Quadratic.from_information([[1.0, 1.0], [1.0, 0.0]]),
        Quadratic.from_information(np.diag([1.0, 0.0]), g=[0.0, 1.0]),
    ):
        with pytest.raises(ValueError, match="unbounded"):
            model.profile((0,))
    # Negative retained curvature is permitted. The redundant pair
    # enters only via (y+z), with optimum y+z = 2-x.
    h = np.ones((3, 3))
    h[0, 0] = -1
    sub = Quadratic.from_information(h, [1.0, 2.0, 2.0]).profile((0,))
    np.testing.assert_allclose(
        [sub.c0, sub.g[0], sub.H[0, 0]], [-2, -1, -2], rtol=0, atol=float(ulps(16, 2.0))
    )


def test_structural_null_weights():
    """Fails if rescaling an unobserved coordinate makes its variance finite."""
    q = Quadratic.from_whitened([[1.0, 0.0]])
    embedded = Quadratic.from_whitened([[1.0]]).embed(q.layout)
    for model in (q, embedded):
        assert jnp.isinf(model.variance([1.0, 1.0e-20]))
    unit = Quadratic.from_whitened(np.eye(2))
    for weights in ([1.0, np.nan], [1j, 0.0]):
        with pytest.raises(ValueError, match="weights"):
            unit.variance(weights)


def test_gaussian_derivatives():
    """Fails if flat retained columns or repeated singular values spoil AD."""

    def evaluate(x):
        flat = Quadratic.from_whitened(jnp.array([[x, 0.0]]))
        unit = Quadratic.from_whitened(jnp.diag(jnp.array([x, 1.0])))
        return jnp.stack((flat.integrate((1,)).c0, unit.variance([1.0, 0.0])))

    for derivative in (jax.jacfwd, jax.jacrev):
        np.testing.assert_allclose(
            jax.jit(derivative(evaluate))(2.0),
            [0.5, -0.25],
            rtol=0,
            atol=float(ulps(8, 1.0)),
        )
    np.testing.assert_allclose(
        jax.jit(jax.jacfwd(jax.jacrev(evaluate)))(2.0),
        [-0.25, 0.375],
        rtol=0,
        atol=float(ulps(16, 1.0)),
    )


def test_batched_gradient():
    """Unused rank branches and a wide independent block must have finite VJPs."""
    prior = Quadratic.from_whitened(jnp.eye(2))

    def loss(x):
        data = Quadratic.from_whitened(jnp.stack((x, jnp.ones_like(x)))[None])
        base = Quadratic.from_whitened(jnp.diag(jnp.array([1.0, 1.0, x])))
        return data.add(prior).logdet() + base.profile((2,)).logdet()

    x = jnp.array([1.0, 2.0])
    grad = jax.grad(lambda xs: jax.vmap(loss)(xs).sum())(x)
    np.testing.assert_allclose(
        grad, 2 * x / (2 + x * x) + 2 / x, rtol=0, atol=float(ulps(64, 3.0))
    )


def test_streaming_rows():
    """Adding blocks in a scan preserves the carry structure and rank."""
    block = Quadratic.from_whitened(jnp.eye(2))
    result, _ = jax.lax.scan(lambda q, _: (q.add(block), None), block, None, length=3)
    assert result.rank() == 2
    np.testing.assert_allclose(
        result.H, 4 * np.eye(2), rtol=0, atol=float(ulps(16, 4.0))
    )


def test_affine_models():
    """Fails if a substitution changes volume or a pushforward loses mass."""
    a = np.array([[2.0, -1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 3.0], [2.0, 1.0, 2.0]])
    y = np.arange(4.0)
    g = np.array([1.0, 3.0, -2.0])
    h = a.T @ a
    c0 = y @ y / 2 + 2
    delta = np.array([1.0, -2.0, 0.5])
    t = np.array([[2.0, 3.0], [1.0, -1.0], [0.0, 2.0]])
    offset = np.array([1.0, -0.5])
    output = Layout(("p", "q"))
    cov = np.linalg.inv(h)
    mean = t.T @ cov @ g + offset
    out_cov = t.T @ cov @ t
    # Completing the square gives the negative log of the total mass.
    cost = c0 - g @ cov @ g / 2 - np.log(np.linalg.det(2 * np.pi * cov)) / 2
    density = cost + np.log(np.linalg.det(2 * np.pi * out_cov)) / 2
    for model in (
        Quadratic.from_whitened(a, y, g=g, c0_offset=2.0),
        Quadratic.from_information(h, g, c0=c0),
    ):
        sub = model.substitute(delta, t, layout=output)
        embedded = sub.embed(Layout(("q", "new", "p")))
        pushed = model.pushforward(t.T, layout=output, offset=offset)
        extended = t[:, [1, 0, 0]].copy()
        extended[:, 1] = 0
        for result, expected in [
            (sub.H, t.T @ h @ t),
            (sub.g, t.T @ (g - h @ delta)),
            (sub.c0, c0 - g @ delta + delta @ h @ delta / 2),
            (embedded.H, extended.T @ h @ extended),
            (embedded.g, extended.T @ (g - h @ delta)),
            (embedded.c0, sub.c0),
            (pushed.covariance(), out_cov),
            (pushed.step()[0], mean),
            (pushed.c0, density + mean @ np.linalg.solve(out_cov, mean) / 2),
        ]:
            scale = max(1.0, np.max(np.abs(expected)))
            np.testing.assert_allclose(
                result, expected, rtol=0, atol=float(ulps(64, scale))
            )
        with pytest.raises(ValueError, match="independent"):
            model.pushforward(np.ones((2, 3)), layout=output)


def test_translated_mass():
    """Fails if subtracting large squared norms loses the input normalizer."""
    q = Quadratic.from_whitened([[3.0]], [1.0e9 + 0.2], c0_offset=3.0)
    expected = 3 + np.log(3) - np.log(2 * np.pi) / 2
    np.testing.assert_allclose(
        q.integrate(()).c0, expected, rtol=0, atol=float(ulps(4, expected))
    )


def test_projected_mass():
    """Fails if a projection subtracts a large decrease from the combined cost."""
    q = Quadratic.from_whitened(np.eye(2), [1.0e9, 0.0], c0_offset=3.0)
    projected = q.pushforward([[0.0, 1.0]], layout=Layout(("y",)))
    expected = 3 - np.log(2 * np.pi) / 2
    np.testing.assert_allclose(
        [projected.c0, q.integrate((1,)).c0],
        expected,
        rtol=0,
        atol=float(ulps(4, expected)),
    )


def test_integer_design():
    """Fails if integral designs truncate a fractional normalization."""
    expected = 0.75 - np.log(2 * np.pi) / 2
    for model in (
        Quadratic.from_whitened([[1]], c0_offset=0.75),
        Quadratic.from_information([[1]], c0=0.75),
    ):
        np.testing.assert_allclose(
            model.integrate(()).c0, expected, rtol=0, atol=float(ulps(4, 1.0))
        )


def test_integrated_cost():
    """Fails if successive eliminations lose a determinant or a score offset."""
    a = np.array([[1.0, 2.0, 0.0], [1.0, 0.0, 2.0], [0.0, 1.0, 3.0]])
    g = np.array([1.0, -1.0, 2.0])
    h = a.T @ a
    x = np.array([0.4])
    precision = h[:2, :2]
    rhs = g[:2] - h[:2, 2:] @ x
    mean = np.linalg.solve(precision, rhs)
    constant = 7.0 - g[2:] @ x + x @ h[2:, 2:] @ x / 2
    expected = (
        constant - mean @ rhs / 2 + np.log(np.linalg.det(precision / (2 * np.pi))) / 2
    )
    for model in (
        Quadratic.from_whitened(a, g=g, c0_offset=7.0),
        Quadratic.from_information(h, g, c0=7.0),
    ):
        once = model.integrate((2,))
        twice = model.integrate((2, 0)).integrate((0,))
        recovered, cov = model.conditional((2,), x)
        with pytest.warns(DeprecationWarning, match="profile"):
            legacy = model.marginalize((2,))
        for result, reference in [
            (recovered, mean),
            (cov, np.linalg.inv(precision)),
            (legacy.recenter(x).c0, constant - mean @ rhs / 2),
            (once.recenter(x).c0, expected),
            (twice.c0, once.c0),
            (twice.H, once.H),
            (twice.g, once.g),
            (
                twice.integrate(()).c0,
                7
                - g @ np.linalg.solve(h, g) / 2
                + np.log(np.linalg.det(h / (2 * np.pi))) / 2,
            ),
        ]:
            np.testing.assert_allclose(
                result, reference, rtol=0, atol=float(ulps(64, 7.0))
            )
    with pytest.raises(ValueError, match="proper"):
        Quadratic.from_information(-np.eye(2)).integrate(())


def test_named_absorption():
    """Fails if penalties enter signal power or survive prior replacement."""
    layout = Layout(("x", "y", "a", "b"))
    a = np.array([[1.0, 3.0, 1.0, 0.0], [2.0, 0.0, 1.0, 2.0], [0.0, -1.0, 0.0, 1.0]])
    y = np.array([1.0, -1.0, 2.0])
    prior = np.diag([3.0, 2.0, 1.0, 4.0])
    target = np.arange(4.0)
    g = np.array([1.0, 5.0, -2.0, 3.0])
    model = Quadratic.from_whitened(
        a, y, g=g, layout=layout, prior_root=prior, prior_rhs=target
    )
    data = model.data
    assert data.rank() == 3 and model.rank() == 4
    new = data.with_prior(Quadratic.from_whitened(np.eye(4), layout=layout))
    fractions = model.absorbed_fraction(("y", "x"), ("a", "b"))
    attached = data.with_prior(Quadratic.from_whitened(prior, layout=layout))
    reordered = attached.condition((1, 0, 3, 2)).absorbed_fraction(("y",), ("a", "b"))
    latent = a[:, 2:]
    projection = latent @ np.linalg.solve(
        latent.T @ latent + np.diag([1.0, 16.0]), latent.T
    )
    for result, expected in [
        (data.H, a.T @ a),
        (data.g, g - prior.T @ target),
        (data.c0, y @ y / 2),
        (new.H, a.T @ a + np.eye(4)),
        (new.add(model).data.H, 2 * a.T @ a),
        (model.recenter(target).data.g, g - prior.T @ target - a.T @ a @ target),
        (fractions["x"], a[:, 0] @ projection @ a[:, 0] / 5),
        (fractions["y"], a[:, 1] @ projection @ a[:, 1] / 10),
        (reordered["y"], a[:, 1] @ projection @ a[:, 1] / 10),
    ]:
        np.testing.assert_allclose(result, expected, rtol=0, atol=float(ulps(64, 8.0)))
    with pytest.raises(ValueError, match="before reducing"):
        _ = model.profile((0,)).data


def test_nuisance_projection():
    """Fails if discarded modes absorb signal or a weak mode is amplified."""
    rows = [[1.0, 1.0, 1.0], [2.0, 2.0, 0.0], [3.0, 3.0, 1.0]]
    q = Quadratic.from_whitened(rows).profile((1, 2))
    assert q.condition((0,)).rank() == 0
    assert q.absorbed_fraction(("2",), ("1",))["2"] == 0
    q = Quadratic.from_whitened([[1.0, 1.0, 1.0], [0.0, 1.0e-14, 1.0]])
    absorbed = q.absorbed_fraction(("2",), ("0", "1"))["2"]
    np.testing.assert_allclose(absorbed, 1.0, rtol=0, atol=float(ulps(8, 1.0)))


def test_candidate_gain():
    """Fails if profiling replaces an independent score with the row score."""
    rng = np.random.default_rng(20261221)
    base = rng.normal(size=(100, 6))
    y = rng.normal(size=100)
    score = rng.normal(size=6)
    candidate = rng.normal(size=(100, 3))
    prior = np.diag(np.sqrt([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 1.0, 1.0, 1.0]))
    joint = Quadratic.from_whitened(
        np.column_stack((base, candidate)),
        y,
        g=np.concatenate((score, candidate.T @ y)),
        prior_root=prior,
    )
    gain = joint.profile((6, 7, 8)).step()[1]
    h = base.T @ base + np.diag(np.arange(6.0))
    cross = base.T @ candidate
    b = candidate.T @ y - cross.T @ np.linalg.solve(h, score)
    reduced = np.eye(3) + candidate.T @ candidate - cross.T @ np.linalg.solve(h, cross)
    dense = b @ np.linalg.solve(reduced, b) / 2
    expected = 0.06453943075591184
    np.testing.assert_allclose(dense, expected, rtol=0, atol=float(ulps(128, expected)))
    np.testing.assert_allclose(gain, expected, rtol=0, atol=float(ulps(128, expected)))
