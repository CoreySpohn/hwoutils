"""Random draws against the closed form of their distribution."""

import jax
import numpy as np
import pytest
from scipy.stats import poisson as law

from hwoutils.random import poisson

COUNT = 1_000_000


@pytest.mark.parametrize("mean", [1e2, 1e6, 1e7, 1e9])
def test_the_scatter_of_many_counts(mean):
    """Fails if draws are accepted in 32 bits: off by 0.02 to 0.32 from 1e6 on."""
    drawn = np.asarray(poisson(jax.random.key(0), mean, (COUNT,)), dtype=float)
    miss = (drawn - mean) / mean**0.5
    assert abs(miss.mean()) < 5 / COUNT**0.5
    assert abs(miss.std() - 1) < 5 / (2 * COUNT) ** 0.5


@pytest.mark.parametrize("mean", [0.01, 0.3, 3.0, 9.0, 11.0, 40.0])
def test_few_counts_have_the_exact_distribution(mean):
    """Fails if the approximation shows where the counts can be told apart."""
    drawn = np.asarray(poisson(jax.random.key(1), mean, (COUNT,)))
    top = int(law.isf(1e-5, mean)) + 1
    wanted = COUNT * np.append(law.pmf(np.arange(top), mean), law.sf(top - 1, mean))
    found = np.bincount(np.minimum(drawn, top), minlength=top + 1)
    enough = wanted > 10
    parts = (found - wanted)[enough] ** 2 / wanted[enough]
    assert parts.sum() < enough.sum() + 5 * (2 * enough.sum()) ** 0.5
