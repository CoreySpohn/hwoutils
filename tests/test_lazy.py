"""Packages whose names load their module at the first use."""

import sys

import pytest

_PACKAGE = """
from hwoutils.lazy import lazy_names

__getattr__, __dir__ = lazy_names(
    __name__,
    {"plot_a": "a", "a": "a"},
    needs="a_missing_dependency",
    plain={"trace": "b"},
)
"""


def test_lazy_names(tmp_path, monkeypatch):
    """Fails if a module loads early, or a missing dependency has no word of help.

    Truth: a package that is written here. The name ``a`` is that of its own module.
    """
    package = tmp_path / "lazy_example" / "viz"
    package.mkdir(parents=True)
    (package.parent / "__init__.py").touch()
    (package / "__init__.py").write_text(_PACKAGE)
    (package / "a.py").write_text("plot_a = 1")
    (package / "b.py").write_text("trace = 2")
    monkeypatch.syspath_prepend(str(tmp_path))
    from lazy_example import viz

    loaded = ("lazy_example.viz.a", "lazy_example.viz.b")
    assert not any(name in sys.modules for name in loaded)
    assert {"plot_a", "trace", "__name__"} <= set(dir(viz))
    with pytest.raises(AttributeError, match=r"'lazy_example\.viz' has no .* 'other'"):
        viz.other  # noqa: B018
    assert viz.trace == 2
    hint = r"lazy_example\.viz requires .*: pip install 'lazy_example\[viz\]'"
    with pytest.raises(ImportError, match=hint):
        viz.plot_a  # noqa: B018
    assert loaded[0] not in sys.modules
    monkeypatch.setitem(sys.modules, "a_missing_dependency", sys)
    assert viz.plot_a == 1 and viz.a is sys.modules[loaded[0]]
