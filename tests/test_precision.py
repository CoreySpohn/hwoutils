"""Precision follows the floating leaves of an owner."""

import os
import subprocess
import sys

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import hwoutils
from hwoutils.leaves import HostGrid


def test_owner_precision(precision):
    """Fails if a complex partner, index, or metadata changes owner precision."""
    x64 = precision == np.float64
    real = precision.type
    partner = np.complex128 if x64 else np.complex64
    tree = {
        "field": jnp.ones(2, partner),
        "index": jnp.int32(1),
        "metadata": ("a", np.float32),
    }
    assert hwoutils.float_dtype() == real
    assert hwoutils.precision_of(tree) == real
    for array in (tree["field"], tree["index"], jnp.asarray(1.0)):
        assert hwoutils.precision_of(array) == hwoutils.precision_of((array,))
    assert hwoutils.complex_of(real) == partner
    host = (np.ones(1, np.float32 if x64 else np.float64), 1.0, jnp.asarray(1.0))
    assert hwoutils.precision_of(host) == real
    for value in host:
        assert hwoutils.precision_of((jnp.float32(1), value)) == np.float32
    if x64:
        tree["other"] = jnp.ones(1, np.float32)
        with pytest.raises(hwoutils.PrecisionError, match="canonical"):
            hwoutils.precision_of(tree)


def test_like_follows_reference(precision):
    """Fails if host constants widen a narrow owner or lose the imaginary part."""
    x64 = precision == np.float64
    if not x64:
        with jax.enable_x64(True):
            wide_ref = jnp.float64(1)
        with pytest.raises(hwoutils.PrecisionError, match="x64"):
            hwoutils.like(1, wide_ref)
    for real in [np.float32, np.float64] if x64 else [np.float32]:
        ref = jnp.ones(2, real)
        c = jax.jit(hwoutils.like)(2 + 3j, ref)
        r = hwoutils.like([1, 2], c)
        assert c.dtype == (np.complex64 if real == np.float32 else np.complex128)
        assert r.dtype == real
        assert c == 2 + 3j
        np.testing.assert_array_equal(r, [1, 2])


def test_float64_refusal(precision):
    """Fails if an unavailable or narrow owner passes a float64-only entry."""
    wide = np.ones(1, np.float64)
    if precision == np.float64:
        hwoutils.require_float64("curvature", wide)
        hwoutils.require_float64("curvature")
        remedy = "canonical"
    else:
        remedy = "x64"
    with pytest.raises(hwoutils.PrecisionError, match=f"curvature.*{remedy}"):
        hwoutils.require_float64("curvature", wide, jnp.float32(2))


def test_configuration_compatibility():
    """Fails if either re-export loses the process setting or environment fallback."""
    script = """
import os
import jax
from hwoutils import precision, jax_config
assert precision.enable_x64 is jax_config.enable_x64
assert precision.float_dtype is jax_config.float_dtype
for flag in (True, False):
    jax_config.enable_x64(flag)
    assert precision.float_dtype().itemsize == (8 if flag else 4)
os.environ["JAX_ENABLE_X64"] = "1"
jax_config.enable_x64(False)
assert precision.float_dtype().itemsize == 8
for word in ("0", "False", "off", "n", "NO"):
    os.environ["JAX_ENABLE_X64"] = word
    jax_config.enable_x64(False)
    assert precision.float_dtype().itemsize == 4
os.environ["JAX_PLATFORMS"] = "cuda"
for asked, given in ((None, "cuda"), ("cpu", "cpu")):
    jax_config.set_platform(asked)
    assert jax.config.jax_platforms == given
"""
    env = os.environ.copy()
    env.pop("JAX_ENABLE_X64", None)
    subprocess.run([sys.executable, "-c", script], env=env, check=True)


def _wide_build(x):
    """A float64 build whose intermediate needs more than float32 resolves."""
    n = np.asarray(x)
    return {
        "sum": jnp.asarray(n, dtype=np.float64) + 1e-12,
        "host": n.astype(np.float64) + 1e-12,
        "index": jnp.arange(3),
        "flag": True,
        "name": "kept",
    }


def test_host_build_refuses_tracer():
    """Fails if a traced input reaches a one-time float64 build."""
    with pytest.raises(hwoutils.PrecisionError, match="traced input"):
        jax.jit(lambda x: hwoutils.host_build(_wide_build, x, dtype="float32"))(
            jnp.ones(2)
        )
    with pytest.raises(hwoutils.PrecisionError, match="traced"):
        jax.jit(lambda: hwoutils.host_build(lambda: jnp.ones(2), dtype="float32"))()


def test_host_build_target_rules():
    """Fails if two targets, a NumPy-only ref or an odd dtype are accepted."""
    with pytest.raises(TypeError, match="at most one"):
        hwoutils.host_build(_wide_build, np.ones(2), dtype="float32", ref=jnp.ones(1))
    with pytest.raises(hwoutils.PrecisionError, match="no strong JAX"):
        hwoutils.host_build(_wide_build, np.ones(2), ref=np.ones(1))
    foreign = eqx.nn.Linear(1, 1, key=jax.random.key(0), dtype=jnp.float32)
    with pytest.raises(hwoutils.PrecisionError, match="no strong JAX"):
        hwoutils.host_build(_wide_build, np.ones(2), ref=foreign)
    with pytest.raises(hwoutils.PrecisionError, match="float32 or float64"):
        hwoutils.host_build(_wide_build, np.ones(2), dtype="float16")


def test_host_build_without_target_returns_the_product_as_built():
    """Fails if the no-cast form widens, narrows or converts a mixed product."""

    def build():
        return {
            "f32": np.ones(2, np.float32),
            "c64": np.ones(2, np.complex64),
            "f64": np.ones(2, np.float64),
            "jax32": jnp.ones(2, np.float32),
        }

    out = hwoutils.host_build(build)
    assert out["f32"].dtype == np.float32 and out["c64"].dtype == np.complex64
    assert out["f64"].dtype == np.float64 and isinstance(out["f64"], np.ndarray)
    assert out["jax32"].dtype == np.float32


def test_host_build_casts_floating_leaves_only():
    """Fails if the product keeps the wide dtype or alters non-float leaves."""
    half = jnp.ones(2, jnp.bfloat16)
    assert hwoutils.host_build(lambda: half, dtype="float32").dtype == np.float32
    out = hwoutils.host_build(_wide_build, np.ones(2), dtype="float32")
    assert out["sum"].dtype == np.float32 and isinstance(out["sum"], jax.Array)
    assert out["host"].dtype == np.float32 and isinstance(out["host"], np.ndarray)
    assert np.issubdtype(out["index"].dtype, np.integer)
    assert out["flag"] is True and out["name"] == "kept"


def test_host_build_runs_wide_inside(precision):
    """Fails if the body loses float64 or the product ignores the owner."""
    x64 = precision == np.float64
    ref = jnp.ones(1, precision.type)
    seen = {}

    def build(x):
        seen["dtype"] = jnp.asarray(x).dtype
        return jnp.asarray(x) + 1e-12

    out = hwoutils.host_build(build, np.ones(2), ref=ref)
    assert seen["dtype"] == np.float64
    assert out.dtype == precision
    assert jax.config.jax_enable_x64 == x64
    if x64:
        assert float(out[0]) == 1.0 + 1e-12
        narrow = hwoutils.host_build(build, np.ones(2), dtype="float32")
        assert narrow.dtype == np.float32
    else:
        wide = hwoutils.host_build(build, np.ones(2), dtype="float64")
        assert wide.dtype == np.float64


def test_host_build_refuses_overflow():
    """Fails if narrowing silently turns a finite value into infinity."""
    with pytest.raises(ValueError, match="float32"):
        hwoutils.host_build(lambda: np.array([1e300]), dtype="float32")
    with pytest.raises(ValueError, match="float32"):
        hwoutils.host_build(lambda: jnp.asarray([1e300]), dtype="float32")


def test_host_build_refuses_underflow():
    """Fails if narrowing silently flushes a nonzero value to zero."""
    with pytest.raises(ValueError, match="underflow"):
        hwoutils.host_build(lambda: np.array([1e-300]), dtype="float32")


def test_operand_width(precision):
    """Fails if a count, weak sequence or static grid widens a computation."""
    field = jnp.ones(2, dtype=np.float32)
    assert hwoutils.promoted_dtype() == precision
    assert (
        hwoutils.promoted_dtype(field, [1.0, 2.0], np.int64(3), HostGrid([1, 2]))
        == np.float32
    )
    assert hwoutils.promoted_dtype(field, [1j, 2]) == np.complex64
    assert hwoutils.promoted_dtype(field, np.float64(2)) == precision
    assert hwoutils.precision_of(()) == precision
    assert hwoutils.precision_of((field, jnp.ones(1, np.complex64))) == np.float32
