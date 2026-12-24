"""Names of a package that load their module at the first use.

A package that offers plots does not import matplotlib with itself::

    _LAZY = {"plot_disk": "disk", "plot_zodi": "zodi"}
    __all__ = sorted(_LAZY)
    __getattr__, __dir__ = lazy_names(__name__, _LAZY, needs="eyepiece")
"""

import sys
from collections.abc import Callable, Mapping
from importlib import import_module
from typing import Any

__all__ = ["lazy_names"]


def lazy_names(
    package: str,
    table: Mapping[str, str],
    *,
    needs: str | None = None,
    plain: Mapping[str, str] | None = None,
) -> tuple[Callable[[str], Any], Callable[[], list[str]]]:
    """Return the ``__getattr__`` and the ``__dir__`` of a package with lazy names.

    Args:
        package: Name of the package, its ``__name__``.
        table: The module below the package that holds each name. A name that is equal
            to its module stands for the module itself.
        needs: An optional dependency that every name of ``table`` asks for first. If it
            is missing, the error names the extra that brings it. The extra has the name
            of the package below the top one: ``skyscapes[viz]`` for ``skyscapes.viz``.
        plain: More names, which do not ask for ``needs``.

    Returns:
        The two functions, to be assigned to these names in the package.
    """
    plain = {} if plain is None else plain
    places = {**table, **plain}

    def __getattr__(name: str) -> Any:
        if name not in places:
            raise AttributeError(f"module {package!r} has no attribute {name!r}")
        if needs is not None and name not in plain:
            try:
                import_module(needs)
            except ImportError as error:
                top, _, extra = package.partition(".")
                raise ImportError(
                    f"{package} requires {needs}: pip install '{top}[{extra}]'"
                ) from error
        module = import_module(f"{package}.{places[name]}")
        return module if name == places[name] else getattr(module, name)

    def __dir__() -> list[str]:
        return sorted({*vars(sys.modules[package]), *places})

    return __getattr__, __dir__
