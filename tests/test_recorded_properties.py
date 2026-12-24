"""Exercise the record_property guard in fresh pytest runs."""

import json
import os
import tomllib
from pathlib import Path

import pytest

pytest_plugins = ["pytester"]

_CONFTEST = """
import json
import pytest

def pytest_runtest_logreport(report):
    if report.when == "call":
        props = [(k, type(v).__name__, v) for k, v in report.user_properties]
        with open("props.jsonl", "a") as handle:
            handle.write(json.dumps(props) + "\\n")
"""


def _run(pytester, monkeypatch, body, xdist):
    pytester.makeconftest(_CONFTEST)
    pytester.makepyfile(test_probe=body)
    options = ["-p", "hwoutils.testing.recorded_properties", "-p", "no:cacheprovider"]
    if xdist:
        # Source-tree tests do not install the new distribution metadata.
        project = Path(__file__).resolve().parents[1] / "pyproject.toml"
        points = tomllib.loads(project.read_text())["project"]["entry-points"]
        dist_info = pytester.path / "probe-0.dist-info"
        dist_info.mkdir()
        (dist_info / "METADATA").write_text("Name: probe\nVersion: 0\n")
        (dist_info / "entry_points.txt").write_text(
            "[pytest11]\n"
            + "".join(f"{k} = {v}\n" for k, v in points["pytest11"].items())
        )
        search = [str(pytester.path)]
        if existing := os.environ.get("PYTHONPATH"):
            search.append(existing)
        monkeypatch.setenv("PYTHONPATH", os.pathsep.join(search))
        monkeypatch.delenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", raising=False)
        options += ["-n", "2"]
    return pytester.runpytest_subprocess(*options)


@pytest.mark.parametrize("xdist", [False, True])
def test_numpy_values_are_coerced(pytester, monkeypatch, xdist):
    """Fails if a NumPy scalar or array in record_property crashes an xdist worker.

    Before the guard, numpy.float64 raised an INTERNALERROR in the worker and its
    remaining tests were dropped from the count.
    """
    result = _run(
        pytester,
        monkeypatch,
        """
        import numpy as np

        def test_a(record_property):
            record_property("scalar", np.float64(1.5))
            record_property("array", np.arange(3))
            record_property("nested", {"a": [np.arange(2)], 1: "keys of two types"})

        def test_b():
            pass

        def test_c():
            pass
        """,
        xdist,
    )
    result.assert_outcomes(passed=3)
    first = (pytester.path / "props.jsonl").read_text().splitlines()
    props = [p for line in first for p in json.loads(line)]
    assert ["scalar", "float", 1.5] in props
    assert ["array", "list", [0, 1, 2]] in props
    nested = {"a": [[0, 1]], "1": "keys of two types"}
    assert ["nested", "dict", nested] in props


def test_plain_values_pass_unchanged(pytester, monkeypatch):
    """Fails if the guard rewrites or drops values that are already builtins."""
    result = _run(
        pytester,
        monkeypatch,
        """
        def test_a(record_property):
            record_property("x", 2.5)
            record_property("name", "abc")
        """,
        False,
    )
    result.assert_outcomes(passed=1)
    line = (pytester.path / "props.jsonl").read_text().splitlines()[0]
    assert '["x", "float", 2.5]' in line
    assert '["name", "str", "abc"]' in line
