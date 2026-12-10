"""A short runner-speed probe: Python tracing plus small eager kernels.

The probe resembles the gated work (tracing dominates, kernels are small) and
never compiles after its first warm-up, so it does not depend on the compile
cache. It is optional: the gate uses it only when asked, and only if a pilot
shows it lowers the spread of execution seconds across runners.
"""

import time

import jax
import jax.numpy as jnp


def _trace_once(depth: int) -> None:
    def fn(x):
        for i in range(depth):
            x = jnp.sin(x) * (1.0 + 0.01 * i) + jnp.cos(x) * x
        return x.sum()

    jax.make_jaxpr(fn)(jnp.ones((8, 8)))


def measure(repeats: int = 3, depth: int = 150) -> float:
    """Return the best-of-``repeats`` time of the probe workload.

    Args:
        repeats: Number of timed repetitions; the fastest is returned.
        depth: Equation count of the traced function.

    Returns:
        Probe time [s].
    """
    _trace_once(4)
    x = jnp.ones((128, 128))
    (x @ x).block_until_ready()
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        _trace_once(depth)
        for _ in range(20):
            (x @ x).block_until_ready()
        best = min(best, time.perf_counter() - start)
    return best
