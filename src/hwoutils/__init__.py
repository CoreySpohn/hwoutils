"""hwoutils -- Shared utilities for the HWO simulation suite.

Constants, conversions and ``Epoch`` need only NumPy. The JAX modules, including
the Equinox-based ``model_paths`` among them, need the ``hwoutils[jax]`` extra and
import JAX themselves.
"""

from hwoutils.lazy import lazy_names as _lazy_names

try:
    from hwoutils._version import version as __version__
except ModuleNotFoundError:
    __version__ = "unknown"

_EXPORTS = {
    "Layout": "quadratic",
    "Quadratic": "quadratic",
    "PrecisionError": "precision",
    "ShortRead": "short_read",
    "as_array_leaf": "leaves",
    "cardinal_cubic": "kernels",
    "cardinal_cubic_primitive": "kernels",
    "cardinal_cubic_stencil": "kernels",
    "complex_of": "precision",
    "correlate_separable": "transforms",
    "enable_x64": "precision",
    "files": "files",
    "float_dtype": "precision",
    "host_build": "precision",
    "interp_linear": "interpolation",
    "kaiser_bessel": "kernels",
    "kaiser_sinc": "kernels",
    "kernels": "kernels",
    "like": "precision",
    "lowrank": "lowrank",
    "not_a_knot_operator": "kernels",
    "optional": "leaves",
    "precision_of": "precision",
    "promoted_dtype": "precision",
    "provenance": "provenance",
    "require_float64": "precision",
    "set_platform": "jax_config",
    "solve_modes": "lowrank",
    "stamp_tree": "provenance",
}

__all__ = ["__version__", *_EXPORTS]

__getattr__, __dir__ = _lazy_names(__name__, _EXPORTS)
