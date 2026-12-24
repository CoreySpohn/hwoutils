"""Pytest plugin: refuse the leaf-rule violations of every Module a suite builds.

Load it from a library's ``tests/conftest.py``::

    pytest_plugins = ["hwoutils.leaves_contract"]

For the test session it installs a check on ``eqx.Module.__check_init__``,
which Equinox runs for every Module constructed, including subclasses with
their own ``__check_init__``. The check inspects the non-static fields of
each instance owned by the library under test (any class of its MRO defined
in one of the library's packages) with :func:`hwoutils.leaves.check_tree`'s
rule: a NumPy leaf, a Python number, a weakly typed array, an unsupported
floating dtype, or mixed working precision. Nested Modules are checked when
they are built, not again inside their parent.

A violation raises :class:`LeafContractError` from the construction. Because a
library ``try/except`` can swallow that error, the plugin also records every
violation against the running test and fails the test at its report when it
would otherwise pass. The terminal summary lists each violating field once with
the number of constructions; ``--leaf-report PATH`` also writes every record and
the concrete classes no test built as JSON (one file per xdist worker, suffixed
with the worker id).

With the ini option ``file_contract = true`` a Module must also come back equal from a
file (:mod:`hwoutils.files`). The first object of every kind that a test builds, by its
class and the types in its fields, is sent through one, and the test fails if that is
not possible. A class that is not meant for files is named in ``file_contract_exempt``,
one line for each, with the reason::

    file_contract_exempt = ["yourpackage.live:OpenPackage  it holds open files"]

The library under test is the ``leaf_contract_packages`` ini option, or the
``[project] name`` of the root ``pyproject.toml`` when that is unset.
"""

import dataclasses
import inspect
import json
import os
import tomllib
from collections import Counter, defaultdict
from collections.abc import Generator, Iterator
from pathlib import Path

import equinox as eqx
import pytest

from hwoutils import files
from hwoutils.leaves import _check, _package, is_concrete, is_owned

_KEY = "leaf-contract"


class LeafContractError(TypeError):
    """A Module of the library under test was built with a leaf the rule refuses."""


def pytest_addoption(parser):
    """Register the package setting and the report option.

    Args:
        parser: The pytest option parser.
    """
    parser.addini(
        "leaf_contract_packages",
        type="args",
        default=[],
        help="top-level packages whose Modules the leaf contract records",
    )
    parser.addini(
        "file_contract",
        type="bool",
        default=False,
        help="fail a test that builds a Module which no file can hold",
    )
    parser.addini(
        "file_contract_exempt",
        type="linelist",
        default=[],
        help="Modules that no file has to hold: package.module:Class, then the reason",
    )
    parser.getgroup("leaf-contract").addoption(
        "--leaf-report",
        default=None,
        metavar="PATH",
        help="write the leaf-contract records as JSON to PATH",
    )


def _project_packages(config) -> list[str]:
    path = Path(config.rootpath) / "pyproject.toml"
    if not path.is_file():
        return []
    name = tomllib.loads(path.read_text()).get("project", {}).get("name")
    return [name.replace("-", "_")] if name else []


def pytest_configure(config):
    """Install the construction check for the session.

    Args:
        config: The pytest configuration object.
    """
    packages = config.getini("leaf_contract_packages") or _project_packages(config)
    exempt = [line.split()[0] for line in config.getini("file_contract_exempt")]
    plugin = LeafContract(
        frozenset(packages),
        config.getoption("--leaf-report"),
        exempt if config.getini("file_contract") else None,
    )
    config.pluginmanager.register(plugin, _KEY)
    plugin.install()


def pytest_unconfigure(config):
    """Remove the construction check.

    Args:
        config: The pytest configuration object.
    """
    plugin = config.pluginmanager.get_plugin(_KEY)
    if plugin is not None:
        plugin.uninstall()
        config.pluginmanager.unregister(plugin)


def _is_abstract(cls) -> bool:
    return (
        inspect.isabstract(cls)
        or bool(getattr(cls, "__abstractvars__", ()))
        or bool(getattr(cls, "__abstractclassvars__", ()))
    )


def _subclasses(cls):
    seen, stack = set(), [cls]
    while stack:
        for sub in stack.pop().__subclasses__():
            if sub not in seen:
                seen.add(sub)
                stack.append(sub)
    return seen


def _name(cls) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


def _file_fault(module) -> str | None:
    """Say why a Module does not come back equal from a file, or return None."""
    try:
        found = files.difference(module, files._copied(module))
    except Exception as error:
        return f"{type(error).__name__}: {error}"
    return f"comes back with a difference at {found}" if found else None


class LeafContract:
    """Refuses leaf-rule violations and records them by test and by class field."""

    def __init__(
        self,
        packages: frozenset[str],
        report_path: str | None,
        file_exempt: list[str] | None = None,
    ):
        """Start an empty record.

        Args:
            packages: Top-level packages of the library under test.
            report_path: Where to write the JSON report, or None.
            file_exempt: Import names of the classes that no file has to hold. None
                sends nothing through a file.
        """
        self.packages = packages
        self.report_path = report_path
        self.current = "<collection>"
        self.by_test = defaultdict(list)
        self.by_field = Counter()
        self.errors = Counter()
        self.seen = Counter()
        self.constructed = set()
        self.file_exempt = file_exempt
        self.kinds = set()  # what has been sent through a file, or waits for it
        self.waiting = []
        self.filed = 0
        self.unstorable = {}
        self._filing = False
        self._previous = None
        self._installed = False

    def install(self) -> None:
        """Put the check on ``eqx.Module`` for the session."""
        if not self.packages or self._installed:
            return
        self._previous = eqx.Module.__dict__.get("__check_init__")
        plugin = self

        def __check_init__(module):
            plugin.record(module)

        eqx.Module.__check_init__ = __check_init__
        self._installed = True

    def uninstall(self) -> None:
        """Restore ``eqx.Module`` as it was before the session."""
        if not self._installed:
            return
        if self._previous is None:
            del eqx.Module.__check_init__
        else:
            eqx.Module.__check_init__ = self._previous
        self._installed = False

    def record(self, module) -> None:
        """Check one constructed Module, record what it breaks and refuse it.

        Args:
            module: The Module just constructed.

        Raises:
            LeafContractError: If a field breaks the leaf rule.
        """
        if self._filing:
            return  # an object that a file made to ask the class about its values
        try:
            if not is_owned(module, self.packages):
                return
            cls = type(module)
            self.constructed.add(cls)
            found = [
                (_name(cls), v.path, v.type, v.dtype, v.reason)
                for v in _check(module, lambda _: False, (), report_mixed=True)
            ]
        except Exception as error:
            self.errors[f"{type(error).__name__}: {error}"] += 1
            return
        for entry in found:
            self.by_field[entry] += 1
            self.by_test[self.current].append(entry)
        if found:
            lines = "\n".join("  " + " ".join(map(str, entry[1:])) for entry in found)
            raise LeafContractError(f"{found[0][0]} breaks the leaf rule:\n{lines}")
        self._keep(module)

    def _keep(self, module) -> None:
        """Keep the first object of a kind until its test ends, to send it to a file.

        An object is still under construction here, and the test may be inside a trace.
        """
        cls = type(module)
        if self.file_exempt is None or _package(cls) not in self.packages:
            return
        types = (type(getattr(module, f.name)) for f in dataclasses.fields(cls))
        kind = (cls, *types)
        if kind not in self.kinds and is_concrete(module):
            self.kinds.add(kind)
            self.waiting.append(module)

    def _file_all(self) -> list[str]:
        """Send what waits through a file and return a line for each failure."""
        waiting, self.waiting = self.waiting, []
        faults = []
        self._filing = True
        try:
            for module in waiting:
                name = files._class_name(type(module))
                if name in self.file_exempt:
                    continue
                self.filed += 1
                fault = _file_fault(module)
                if fault:
                    self.unstorable[name] = fault
                    faults.append(f"{name}: {fault}")
        finally:
            self._filing = False
        return faults

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_protocol(self, item, nextitem) -> Iterator[None]:
        """Attribute constructions to the running test.

        Args:
            item: The test item.
            nextitem: The next test item; unused.

        Yields:
            Control to the test protocol.
        """
        self.current = item.nodeid
        yield
        self.current = "<between tests>"

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_makereport(self, item, call) -> Generator[None, object, object]:
        """Fail a phase that built a violating Module, even if a caller swallowed it.

        Args:
            item: The test item.
            call: The call information.

        Returns:
            The report, failed when the phase built a refused Module.
        """
        report = yield
        found = self.by_test.get(item.nodeid, [])
        fresh = found[self.seen[item.nodeid] :]
        self.seen[item.nodeid] = len(found)
        if fresh and report.passed:
            report.outcome = "failed"
            report.longrepr = (
                "leaf contract: a Module was built with a refused leaf\n"
                + ("\n".join(" ".join(map(str, entry)) for entry in sorted(set(fresh))))
            )
        faults = self._file_all()
        if faults and report.passed:
            report.outcome = "failed"
            report.longrepr = "file contract: a Module cannot be stored\n" + "\n".join(
                faults
            )
        return report

    def unconstructed(self) -> list[str]:
        """Concrete Module classes of the library that nothing built.

        Returns:
            Their qualified names, sorted. Only imported classes are known.
        """
        return sorted(
            _name(cls)
            for cls in _subclasses(eqx.Module)
            if cls.__module__.partition(".")[0] in self.packages
            and not _is_abstract(cls)
            and cls not in self.constructed
        )

    def pytest_sessionfinish(self, session) -> None:
        """Write the JSON report when asked.

        Args:
            session: The pytest session.
        """
        if not self.report_path:
            return
        path = self.report_path
        worker = os.environ.get("PYTEST_XDIST_WORKER")
        if worker:
            path = f"{path}.{worker}"
        fields = ("class", "path", "type", "dtype", "reason")
        report = {
            "packages": sorted(self.packages),
            "violations": [
                dict(zip(fields, entry, strict=True), constructions=count)
                for entry, count in sorted(self.by_field.items())
            ],
            "tests": {k: sorted(map(list, set(v))) for k, v in self.by_test.items()},
            "constructed": sorted(map(_name, self.constructed)),
            "unconstructed": self.unconstructed(),
            "errors": dict(self.errors),
            "unstorable": self.unstorable,
        }
        Path(path).write_text(json.dumps(report, indent=1))

    def pytest_terminal_summary(self, terminalreporter) -> None:
        """Print each violating field once, with its construction count.

        Args:
            terminalreporter: The terminal reporter.
        """
        if not self._installed and not self.by_field:
            return
        write = terminalreporter.write_line
        terminalreporter.section("leaf contract")
        fields = {entry[:2] for entry in self.by_field}
        write(
            f"{len(fields)} violating fields in {len(dict(fields))} classes; "
            f"{len(self.constructed)} classes constructed; "
            f"{len(self.unconstructed())} concrete classes not constructed"
        )
        for (cls, path, kind, dtype, reason), count in sorted(self.by_field.items()):
            write(f"  {cls}{path}: {kind} {dtype} ({reason}) x{count}")
        for error, count in self.errors.items():
            write(f"  check failed: {error} x{count}")
        if self.file_exempt is not None:
            write(
                f"{self.filed} kinds of Module sent through a file, "
                f"{len(self.unstorable)} classes cannot be stored"
            )
