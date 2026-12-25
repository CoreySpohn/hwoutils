"""Random draws against the closed form of their distribution."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import poisson as law

from hwoutils.random import poisson
from hwoutils.testing import assert_precision_closed

COUNT = 1_000_000


@pytest.mark.parametrize("mean", [1e2, 1e6, 1e7, 1e9])
def test_the_scatter_of_many_counts(mean):
    """Fails if draws are accepted in 32 bits: off by 0.02 to 0.32 from 1e6 on."""
    drawn = np.asarray(poisson(jax.random.key(0), mean, (COUNT,)), dtype=float)
    miss = (drawn - mean) / mean**0.5
    assert abs(miss.mean()) < 5 / COUNT**0.5
    assert abs(miss.std() - 1) < 5 / (2 * COUNT) ** 0.5


@pytest.mark.parametrize("mean", [4.0, 5.0, 6.5, 6.99, 7.01, 12.0])
def test_the_brightest_of_many_faint_pixels(mean):
    """Fails if a draw ends before its law does: 0 pixels of 20 counts for 64 at 6.5."""
    high = int(law.isf(2e-5, mean)) + 1
    draws = [poisson(jax.random.key(seed), mean, (COUNT,)) for seed in range(4)]
    found = sum(int(np.sum(np.asarray(one) >= high)) for one in draws)
    wanted = 4 * COUNT * law.sf(high - 1, mean)
    assert abs(found - wanted) < 5 * wanted**0.5


@pytest.mark.parametrize("mean", [0.0, 0.01, 0.3, 3.0, 6.9, 7.1, 11.0, 40.0])
def test_few_counts_have_the_exact_distribution(mean):
    """Fails if the approximation shows where the counts can be told apart."""
    drawn = np.asarray(poisson(jax.random.key(1), mean, (COUNT,)))
    top = int(law.isf(1e-5, mean)) + 1
    wanted = COUNT * np.append(law.pmf(np.arange(top), mean), law.sf(top - 1, mean))
    found = np.bincount(np.minimum(drawn, top), minlength=top + 1)
    enough = wanted > 10
    parts = (found - wanted)[enough] ** 2 / wanted[enough]
    assert parts.sum() < enough.sum() + 5 * (2 * enough.sum()) ** 0.5


def test_a_mean_below_zero_counts_as_zero():
    """Fails if a pixel at minus the rounding error gets the code of an error."""
    mean = jnp.array([-0.5, -1e-9, 0.0])
    np.testing.assert_array_equal(poisson(jax.random.key(0), mean, (100, 3)), 0)


@pytest.mark.float64_only(reason="Traces a float32 mean with x64 enabled.")
def test_a_mean_in_single_precision_stays_so(monkeypatch):
    """What the function does around JAX's own draw keeps the precision of the mean.

    Fails if a constant of the split into two draws is made in float64.
    """
    monkeypatch.setattr(jax.random, "poisson", lambda key, mean, **_: mean)
    assert_precision_closed(poisson, jax.random.key(0), jnp.ones(3, dtype=jnp.float32))


@pytest.mark.float32_only(reason="counts are integers of 64 bits otherwise")
def test_more_counts_than_an_integer_holds_are_refused():
    """Fails if a mean of 1e10 gives 2147483647 in every pixel, without a word."""
    assert poisson(jax.random.key(0), 2.146e9) < 2**31 - 1
    with pytest.raises(ValueError, match="64 bits"):
        poisson(jax.random.key(0), 1e10)
