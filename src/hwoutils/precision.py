"""Floating precision of arrays and model pytrees."""

import os
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np


class PrecisionError(RuntimeError):
    """An operation requires a different or a uniform floating precision."""


def enable_x64(use_x64: bool = True, *, use_env: bool = True) -> None:
    """Enable 64-bit floating-point precision in JAX.

    By default JAX uses 32-bit precision. Call this before any array
    operations to switch to 64-bit (NumPy-compatible) precision.

    Args:
        use_x64: When True, JAX arrays use 64-bit precision.
        use_env: Honor ``JAX_ENABLE_X64`` when ``use_x64`` is False. The words
            that JAX reads as off (such as ``0`` and ``false``) are off here too.
    """
    if not use_x64 and use_env:
        word = os.getenv("JAX_ENABLE_X64", "").lower()
        use_x64 = word not in ("", "0", "n", "no", "f", "false", "off")
    jax.config.update("jax_enable_x64", use_x64)


def float_dtype() -> np.dtype:
    """Return the active float dtype: float64 under x64, else float32.

    Read it when an object is built, not at import, so that a test which
    scopes ``jax.enable_x64()`` around a construction sees the precision in
    force there.

    Returns:
        The NumPy dtype that JAX uses for a default float array.
    """
    return np.dtype(jax.dtypes.canonicalize_dtype(np.float64))


def precision_of(tree) -> np.dtype:
    """Find the common real precision outside bulk fields and foreign Modules.

    Args:
        tree: An array or pytree. Only strong JAX floating and complex leaves
            supply a precision.

    Returns:
        The real dtype, or the construction default when no leaf supplies one.

    Raises:
        PrecisionError: If floating leaves have different real precisions.
    """
    return _precision_of_leaves(_own_leaves(tree))


def _own_leaves(tree) -> list:
    """Return the leaves outside bulk fields and foreign Modules."""
    if isinstance(tree, jax.Array):
        return [tree]
    from hwoutils.leaves import _walk, is_foreign

    if is_foreign(tree):
        return []
    leaves = _walk(tree, lambda module: not is_foreign(module), frozenset())
    return [leaf for _, leaf, bulk in leaves if not bulk]


def _strong_array(x):
    return isinstance(x, jax.Array) and not getattr(x, "weak_type", False)


def _strong_float(x):
    return _strong_array(x) and jnp.issubdtype(x.dtype, jnp.inexact)


def _precision_of_leaves(leaves) -> np.dtype:
    precisions = {jnp.finfo(leaf.dtype).dtype for leaf in leaves if _strong_float(leaf)}
    if len(precisions) > 1:
        raise PrecisionError(
            "Mixed floating precisions. Use canonical(tree, precision=...) "
            "to choose one precision."
        )
    return precisions.pop() if precisions else float_dtype()


def complex_of(dtype) -> np.dtype:
    """Return the complex partner of a supported real dtype.

    Args:
        dtype: The real float32 or float64 dtype.

    Returns:
        The corresponding complex64 or complex128 dtype.

    Raises:
        PrecisionError: If the dtype has no supported complex partner.
    """
    dtype = np.dtype(dtype)
    if dtype == np.float32:
        return np.dtype(np.complex64)
    if dtype == np.float64:
        return np.dtype(np.complex128)
    raise PrecisionError(f"Expected float32 or float64, got {dtype}.")


@jax.custom_jvp
@jax.jit
def _convert_float_width(x):
    """Convert float32 to float64 or vice versa, retaining subnormals."""
    single = np.finfo(np.float32)
    step = float(single.smallest_subnormal)
    if x.dtype == np.float32:
        # Bits 0..22 count subnormal units. Arithmetic in float64 is exact.
        bits = jnp.abs(x).view(jnp.uint32)
        wide = x.astype(
            jnp.float64  # precision-ok: PREC-3 width converter, exact widening
        )
        units = bits.astype(
            jnp.float64  # precision-ok: PREC-3 width converter, exact subnormal units
        )
        subnormal = jnp.copysign(units * step, wide)
        return jnp.where(bits < (1 << single.nmant), subnormal, wide)
    # Round the magnitude to the nearest subnormal significand, ties to even.
    magnitude = jnp.minimum(jnp.abs(x), float(single.tiny))
    units = jnp.rint(magnitude / step).astype(jnp.uint32)
    subnormal = jnp.copysign(units.view(jnp.float32), x.astype(jnp.float32))
    return jnp.where(jnp.abs(x) < float(single.tiny), subnormal, x.astype(jnp.float32))


@_convert_float_width.defjvp
def _convert_float_width_jvp(primals, tangents):
    result = _convert_float_width(*primals)
    return result, tangents[0].astype(result.dtype)


def _as_inexact_array(x, dtype):
    """Cast arrays between working precisions without flushing subnormals."""
    if not isinstance(x, jax.Array) or not jnp.issubdtype(x.dtype, jnp.inexact):
        return jnp.asarray(x, dtype=dtype)
    source = jnp.finfo(x.dtype).dtype
    target = jnp.finfo(dtype).dtype
    if source == target or {source.name, target.name} != {"float32", "float64"}:
        return jnp.asarray(x, dtype=dtype)
    if float_dtype() != np.float64:
        # A concrete float64 array can outlive the scope that constructed it.
        return jnp.asarray(np.asarray(x), dtype=dtype)
    if jnp.issubdtype(x.dtype, jnp.complexfloating):
        return jax.lax.complex(
            _convert_float_width(x.real), _convert_float_width(x.imag)
        )
    return jnp.asarray(_convert_float_width(x), dtype=dtype)


def like(x, ref) -> jax.Array:
    """Cast a value to the precision of its owner, preserving complex values.

    Args:
        x: A real or complex value to cast.
        ref: An array or pytree supplying the working precision.

    Returns:
        A real or complex JAX array at the reference precision.

    Raises:
        PrecisionError: If the reference has mixed or unavailable precision.
    """
    dtype = precision_of(ref)
    if dtype == np.float64:
        require_float64("like")
    return _as_inexact_array(x, complex_of(dtype) if jnp.iscomplexobj(x) else dtype)


def require_float64(what: str, *trees) -> None:
    """Require float64 availability and float64 floating leaves on every owner.

    Args:
        what: Name of the operation requiring float64.
        *trees: Optional owner arrays or model pytrees to check.

    Raises:
        PrecisionError: If float64 is unavailable or an owner is not float64.
    """
    if float_dtype() != np.float64:
        raise PrecisionError(f"{what} requires float64. Enable x64 with enable_x64().")
    if not trees:
        return
    remedy = f"{what} requires float64. Use canonical(tree, precision='float64')."
    try:
        dtype = precision_of(trees)
    except PrecisionError as exc:
        raise PrecisionError(remedy) from exc
    if dtype != np.float64:
        raise PrecisionError(remedy)


def _is_float_leaf(x) -> bool:
    # NumPy does not count bfloat16 and the other floats of JAX as inexact.
    return isinstance(x, np.ndarray | np.generic | jax.Array) and jnp.issubdtype(
        x.dtype, jnp.inexact
    )


def _cast_host_leaf(x, dtype: np.dtype):
    """Cast one floating leaf, keeping NumPy leaves NumPy, refusing overflow."""
    target = complex_of(dtype) if np.iscomplexobj(x) else dtype
    if x.dtype == target:
        return x
    if isinstance(x, jax.Array):
        from hwoutils.leaves import _cast_inexact

        return _cast_inexact(x, x.dtype, target)
    with np.errstate(over="ignore", under="ignore"):
        out = np.asarray(x).astype(target)
    if np.finfo(out.dtype).bits < jnp.finfo(x.dtype).bits:
        from hwoutils.leaves import _refuse_lossy_narrowing

        _refuse_lossy_narrowing(np.asarray(x), out, out.dtype)
    return out[()] if isinstance(x, np.generic) else out


def host_build(
    build: Callable[..., Any],
    *args: Any,
    dtype=None,
    ref: Any = None,
    what: str = "host build",
) -> Any:
    """Run a one-time float64 build on concrete values, optionally casting it.

    The body runs once under ``jax.enable_x64()``, so float64 and the
    quantities that need it (an epoch, a long baseline, a 1e-10 leakage sum)
    stay exact. With ``dtype`` or ``ref`` the product then leaves at its
    consumer's precision, so the build adds no second dtype to the computation
    it feeds; with neither it is returned as built (a host table kept at the
    precision it was made in, mixed precisions untouched). Values created
    with ``jnp`` inside ``build`` live on the default device. Close over
    nothing that can be traced: pass every input as an argument.

    Args:
        build: Function of ``*args`` returning an array or pytree.
        *args: Inputs of ``build``. A traced value among them is refused.
        dtype: Real dtype (``float32`` or ``float64``) for the floating leaves
            of the product. Give at most one of ``dtype`` and ``ref``. A float64
            target also widens float32 leaves.
        ref: Array or pytree holding a strong JAX floating leaf outside bulk
            fields and foreign Modules, whose precision (``precision_of``) the
            product takes. With neither
            ``dtype`` nor ``ref`` there is no cast.
        what: Name of the build, used in error messages.

    Returns:
        The product of ``build``; with a target, floating and complex leaves
        are cast to it. NumPy leaves stay NumPy, JAX leaves stay JAX, and
        integer, boolean and non-array leaves are returned unchanged. A float64
        JAX leaf was made inside the scope and stays float64 when the process
        has x64 off, as any array a scope leaves behind does.

    Raises:
        PrecisionError: If a traced input or product is found, if the
            precision is not float32 or float64, or if ``ref`` has no strong
            JAX floating leaf to take a precision from.
        TypeError: If both ``dtype`` and ``ref`` are given.
        ValueError: If narrowing overflows or underflows a finite value.
    """
    from hwoutils.leaves import is_concrete

    if dtype is not None and ref is not None:
        raise TypeError("host_build takes at most one of dtype and ref")
    if not is_concrete(args):
        raise PrecisionError(
            f"{what} runs once on concrete values; a traced input was given. "
            "Build it before jit, vmap or grad and pass the product in."
        )
    if ref is not None:
        if not any(map(_strong_float, _own_leaves(ref))):
            raise PrecisionError(
                f"{what}: ref has no strong JAX floating leaf, so it names no "
                "precision. Pass dtype= or a JAX array."
            )
        dtype = precision_of(ref)
    target = None if dtype is None else np.dtype(dtype)
    if target not in (None, np.float32, np.float64):
        raise PrecisionError(f"Expected float32 or float64, got {target}.")
    with jax.enable_x64():
        product = build(*args)
        if not is_concrete(product):
            raise PrecisionError(
                f"{what} was called under a trace and produced traced values; "
                "run it on the host before jit."
            )
        if target is None:
            return product
        return jax.tree.map(
            lambda x: _cast_host_leaf(x, target) if _is_float_leaf(x) else x,
            product,
        )


def promoted_dtype(*operands) -> np.dtype:
    """Choose a computation dtype for spectral, field or timing arithmetic.

    Args:
        *operands: Selected numeric inputs in any units. Python sequences
            retain weak scalar promotion. Integer counts, masks and static
            host grids do not set the precision.

    Returns:
        JAX promotion of inexact operands with a weak real fallback.
        Complex operands retain their complex kind.
    """
    selected = []
    for value in jax.tree.leaves(operands):
        if isinstance(value, (float, complex)) or (
            isinstance(value, (jax.Array, np.ndarray, np.generic))
            and jnp.issubdtype(value.dtype, jnp.inexact)
        ):
            selected.append(value)
    return jnp.result_type(0.0, *selected)
