"""Numerical test helpers and the pytest precision plugin."""

from typing import TYPE_CHECKING

from hwoutils.lazy import lazy_names

if TYPE_CHECKING:
    from hwoutils.testing._numerical import (
        assert_precision_closed,
        precision_pair,
        ulps,
    )
    from hwoutils.testing._stored import PeakRtol, PeakUlps, stored_reference

__all__ = [
    "PeakRtol",
    "PeakUlps",
    "assert_precision_closed",
    "precision_pair",
    "stored_reference",
    "ulps",
]
_STORED = {"PeakRtol", "PeakUlps", "stored_reference"}

# Loaded on demand, so the plugin works without Equinox.
__getattr__, __dir__ = lazy_names(
    __name__,
    {name: "_stored" if name in _STORED else "_numerical" for name in __all__},
)
