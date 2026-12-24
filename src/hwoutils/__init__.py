"""hwoutils -- Shared utilities for the HWO simulation suite.

Constants, conversions and ``Epoch`` need only NumPy. The JAX modules, including
the Equinox-based ``model_paths`` among them, need the ``hwoutils[jax]`` extra and
import JAX themselves.
"""

from importlib import import_module as _import_module

try:
    from hwoutils._version import version as __version__
except ModuleNotFoundError:
    __version__ = "unknown"

_EXPORTS = {
    "Layout": "quadratic",
    "Quadratic": "quadratic",
    "PrecisionError": "precision",
    "angles": "angles",
    "apply_writes": "model_paths",
    "as_array_leaf": "leaves",
    "cardinal_cubic": "kernels",
    "cardinal_cubic_primitive": "kernels",
    "cardinal_cubic_stencil": "kernels",
    "complex_of": "precision",
    "correlate_separable": "transforms",
    "elapsed_seconds": "epoch",
    "enable_x64": "precision",
    "factor_modes": "lowrank",
    "files": "files",
    "float_dtype": "precision",
    "hat_primitive": "kernels",
    "host_build": "precision",
    "i0_sqrt": "kernels",
    "interp_linear": "interpolation",
    "kaiser_sinc": "kernels",
    "kernels": "kernels",
    "keys_primitive": "kernels",
    "like": "precision",
    "lowrank": "lowrank",
    "not_a_knot_operator": "kernels",
    "optional": "leaves",
    "precision_of": "precision",
    "promoted_dtype": "precision",
    "provenance": "provenance",
    "require_float64": "precision",
    "same_angle_deg": "angles",
    "set_host_device_count": "jax_config",
    "set_platform": "jax_config",
    "solve_modes": "lowrank",
    "stamp_tree": "provenance",
    "wrapped_difference_deg": "angles",
}

__all__ = ["__version__", *_EXPORTS]


def __getattr__(name):
    """Load the JAX helpers only when requested.

    Args:
        name: Attribute name looked up on the package.

    Returns:
        The requested public attribute.

    Raises:
        AttributeError: If ``name`` is not a lazy public export.
    """
    if name in _EXPORTS:
        module = _import_module(f"hwoutils.{_EXPORTS[name]}")
        value = module if name == _EXPORTS[name] else getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    """Include lazy public exports in interactive discovery.

    Returns:
        Sorted names of the module globals and the lazy public exports.
    """
    return sorted(set(globals()) | set(__all__))
