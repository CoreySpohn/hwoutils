"""Check the numerical testing helpers on small traceable functions."""

import inspect

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hwoutils.numerics import roundoff
from hwoutils.testing import assert_precision_closed, precision_pair, ulps


def test_ulps_matches_roundoff(precision):
    """Fails if ulps loses the input dtype or rounds at the wrong scale."""
    like = jnp.asarray([-2, 4], dtype=precision)
    allowance = ulps(3, like)
    assert allowance.dtype == precision
    np.testing.assert_array_equal(allowance, roundoff(jnp.abs(like), n_ops=3))


@pytest.mark.parametrize(
    ("narrow_dtype", "wide_dtype"),
    [(np.float32, np.float64), (np.complex64, np.complex128)],
)
@pytest.mark.float64_only(reason="Wide intermediate detection requires x64")
def test_precision_closed_checks_nested_intermediates(narrow_dtype, wide_dtype):
    """Fails if the walk misses a wide intermediate or loses its source line."""

    @jax.jit
    def inner(x):
        wide = x.astype(wide_dtype)
        return wide.astype(x.dtype)

    x = jax.ShapeDtypeStruct((), narrow_dtype)
    assert_precision_closed(lambda v: v * 2, x)
    line = inspect.getsourcelines(inner)[1] + 2
    dtype = np.dtype(wide_dtype).name
    with pytest.raises(AssertionError, match=rf"test_testing.py:{line}\b.*{dtype}"):
        assert_precision_closed(lambda v: inner(v), x)


@pytest.mark.float64_only(reason="Wide output detection requires x64")
def test_precision_closed_checks_equation_free_output():
    """Fails if wide array outputs escape or static metadata is flagged."""
    x = jax.ShapeDtypeStruct((), np.float32)
    assert_precision_closed(lambda v: (v, {"scale": 1.0, "phase": 1j}), x)
    wide = jnp.asarray(1.0)
    with pytest.raises(AssertionError, match="float64"):
        assert_precision_closed(lambda v: wide, x)


@pytest.mark.parametrize("as_array", [True, False])
@pytest.mark.float64_only(
    reason="Precision pair compares float64 and float32 in one process"
)
def test_precision_pair_enforces_relative_bound(as_array):
    """Fails if both evaluations use one precision or the bound is absolute."""
    original = 1 + 2**-25
    if as_array:
        original = jnp.asarray(original, dtype=np.float64)
    args = ({"value": original},)
    precision_pair(lambda tree: tree["value"] * 1024, args, bound=2**-24)
    with pytest.raises(AssertionError, match="relative"):
        precision_pair(lambda tree: tree["value"] * 1024, args, bound=2**-26)


@pytest.mark.float64_only(
    reason="Precision pair compares float64 and float32 in one process"
)
def test_precision_pair_uses_a_scale_for_near_zeros():
    """Float32 sine at a null is compared at the scale of its output leaf."""
    bound = 2**-23
    null = jnp.asarray(jnp.pi)
    samples = jnp.stack((null, null / 2))
    precision_pair(jnp.sin, (samples,), bound=bound)
    precision_pair(jnp.sin, (null,), bound=bound, scale=1.0)
    with pytest.raises(AssertionError, match="relative"):
        precision_pair(jnp.sin, (null,), bound=bound)
    with pytest.raises(AssertionError, match=r"\['null'\].*relative"):
        precision_pair(
            lambda x: {"null": jnp.sin(x[0]), "peak": jnp.sin(x[1])},
            (samples,),
            bound=bound,
        )

    def faint(x):
        return x * (1 + 1e-4 * (x.dtype == np.float32) * jnp.asarray([0, 1], x.dtype))

    # A hundred-thousandth of the peak hides a fault of the faint value, a scale not.
    values = (jnp.array([1.0, 1e-3]),)
    precision_pair(faint, values, bound=1e-5)
    with pytest.raises(AssertionError, match="relative"):
        precision_pair(faint, values, bound=1e-5, scale=1e-4)
    for broken in (np.float32, np.float64):
        with pytest.raises(AssertionError, match="finite outputs"):
            precision_pair(
                lambda x: x / (x.dtype != broken),  # noqa: B023
                values,
                bound=1.0,
            )


@pytest.mark.float64_only(
    reason="Precision pair compares float64 and float32 in one process"
)
@pytest.mark.parametrize("last", [1, 10**6, 2**53])
def test_precision_pair_compares_whole_numbers_exactly(last):
    """Fails if an index or a flag that is off by one hides below the largest one.

    A bound of 1e-5 of 10**6 is 10. The numbers 2**53 and 2**53 + 1 are one in float64.
    """

    def places(x):
        return np.array([0, last]) + (x.dtype == np.float32)

    with pytest.raises(AssertionError, match="whole numbers differ"):
        precision_pair(places, (jnp.ones(2),), bound=1e-5)
    precision_pair(lambda x: x > 0, (jnp.ones(2),), bound=0.0)


@pytest.mark.float64_only(
    reason="Precision pair compares float64 and float32 in one process"
)
def test_precision_pair_refuses_to_compare_nothing():
    """Fails if one run is held against itself, or a computation without a result."""
    for same in (jnp.ones(2, np.float32), np.arange(3), None):
        with pytest.raises(ValueError, match="needs an argument in float64"):
            precision_pair(lambda x: jnp.ones(2), (same,), bound=0.0)
    with pytest.raises(AssertionError, match="nothing to compare"):
        precision_pair(lambda x: None, (jnp.ones(2),), bound=0.0)


@pytest.mark.float64_only(
    reason="Precision pair compares float64 and float32 in one process"
)
@pytest.mark.parametrize("bad", [-1e-30, np.nan, np.inf, -np.inf])
def test_precision_pair_refuses_a_bad_bound_or_scale(bad):
    """Fails if a negative or nonfinite bound or scale reaches the comparison."""
    args = (jnp.asarray(1.0, dtype=np.float64),)
    with pytest.raises(ValueError, match="relative error bound must be finite"):
        precision_pair(lambda x: x, args, bound=bad)
    with pytest.raises(ValueError, match="comparison scale must be finite"):
        precision_pair(lambda x: x, args, bound=0.0, scale=bad)


@pytest.mark.float64_only(
    reason="Precision pair compares float64 and float32 in one process"
)
def test_precision_pair_accepts_zero_bound_and_scale():
    """Fails if the closed lower end of the bound or scale range is refused."""
    args = (jnp.asarray(1.0, dtype=np.float64),)
    precision_pair(lambda x: x, args, bound=0.0)
    precision_pair(lambda x: x, args, bound=0.0, scale=0.0)
    precision_pair(lambda x: x, args, bound=1.0, scale=1.0)
