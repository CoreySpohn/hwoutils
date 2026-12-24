"""Keep ``record_property`` values serializable for pytest-xdist.

A worker sends each test report to the controller through execnet, which only
carries Python builtins. A NumPy or JAX scalar or array passed to
``record_property`` crashes the worker with an INTERNALERROR and the rest of its
tests silently drop from the count. Serial runs never notice.

This plugin converts such values on the report with a public hook wrapper:
anything array-like, also inside a list, a tuple or a dict, becomes ``.tolist()``
(a NumPy scalar becomes the matching Python scalar), so the junit properties stay
readable and the key is unchanged.

Pytest loads it through the installed entry point. Use
``-p hwoutils.testing.recorded_properties`` when automatic discovery is
unavailable.
"""

import pytest


def _builtin(value):
    """Return ``value`` with array-likes converted to Python builtins.

    Args:
        value: Any object recorded with ``record_property``.

    Returns:
        The value itself, or its ``tolist()`` form for NumPy and JAX scalars
        and arrays, also inside lists, tuples and dicts.
    """
    if hasattr(value, "tolist") and hasattr(value, "dtype"):
        return value.tolist()
    if type(value) in (list, tuple):
        return type(value)(map(_builtin, value))
    if type(value) is dict:
        return {key: _builtin(item) for key, item in value.items()}
    return value


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """Coerce array-like user properties on the report before it is sent.

    Args:
        item: The test item.
        call: The phase call info.

    The report is adjusted after the other hooks have built it.
    """
    outcome = yield
    report = outcome.get_result()
    report.user_properties = [
        (key, _builtin(value)) for key, value in report.user_properties
    ]
