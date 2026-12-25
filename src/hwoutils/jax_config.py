"""JAX runtime configuration helpers.

Centralizes JAX platform and precision settings so that
every library in the workspace uses the same API and stays current with
upstream deprecations.
"""

import os

import jax

from hwoutils.precision import enable_x64 as enable_x64
from hwoutils.precision import float_dtype as float_dtype


def set_platform(platform: str | None = None) -> None:
    """Select the JAX compute platform.

    Must be called before any JAX computation; a later call is ignored.

    Args:
        platform: JAX's name of a platform, such as ``'cpu'``, ``'cuda'`` or
            ``'tpu'``, or several with commas between them. JAX starts all of them
            and uses the first. ``'gpu'`` stands for CUDA, ROCm and oneAPI together
            and fails where one is missing; ``'cuda,cpu'`` takes an NVIDIA GPU if
            there is one. Defaults to the ``JAX_PLATFORMS`` environment variable,
            or ``'cpu'`` if unset.
    """
    if platform is None:
        platform = os.getenv("JAX_PLATFORMS", "cpu")
    jax.config.update("jax_platforms", platform)
