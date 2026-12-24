"""Dotted paths into a model pytree: read, replace and compare.

A path is a dotted attribute chain. Bracket keys select an entry of a mapping by its
key, and a member of a tuple or list by index or by its unique string name, for example
``"observers[jwst].instruments[f444w].optics"``. The empty path ``""`` names the model
itself. Needs the ``hwoutils[jax]`` extra.
"""

import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import fields, is_dataclass
from itertools import combinations
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp

from hwoutils.leaves import canonical as canonical_tree
from hwoutils.leaves import is_none

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_-]*")
_KEY = r"\[[^\[\]]+\]"
_FIRST = re.compile(rf"([A-Za-z_]\w*)|{_KEY}")
_NEXT = re.compile(rf"\.([A-Za-z_]\w*)|{_KEY}")


def _segments(path: str) -> Iterator[str]:
    """Yield the attribute names and the bracketed keys of a path, in order."""
    at = 0
    while at < len(path):
        found = (_NEXT if at else _FIRST).match(path, at)
        if found is None:
            raise ValueError(f"malformed model path {path!r}")
        yield found.group(1) or found.group()
        at = found.end()


def _key(mapping, key: str, path: str) -> str | int:
    """Return the key of a mapping that a bracket spells, a string or an integer."""
    plain = [k for k in mapping if isinstance(k, (str, int))]
    matches = [k for k in plain if str(k) == key]
    if not matches:
        raise ValueError(f"model path {path!r}: no key {key!r}; keys present: {plain}")
    if len(matches) > 1:
        raise ValueError(f"model path {path!r}: ambiguous key {key!r} in {plain}")
    return matches[0]


def _index(names, key: str, path: str) -> int:
    """Return the index that a bracket gives, or that of the member with this name."""
    if key.isdecimal():
        return int(key)
    present = [name for name in names if isinstance(name, str)]
    matches = [
        index
        for index, name in enumerate(names)
        if isinstance(name, str) and name == key
    ]
    if not matches or _NAME.fullmatch(key) is None:
        # Keep the refusal recognizable for paths on sequences with no names.
        title = "model path" if present else "malformed model path"
        raise ValueError(
            f"{title} {path!r}: no key {key!r}; names present: {present!r}"
        )
    if len(matches) > 1:
        raise ValueError(f"model path {path!r}: ambiguous name key {key!r}")
    return matches[0]


def _follow(value, segment: str, path: str) -> tuple[Any, str]:
    """Return the next node and the plain spelling of the step that leads there."""
    if not segment.startswith("["):
        return getattr(value, segment), segment
    if isinstance(value, Mapping):
        key = _key(value, segment[1:-1], path)
    elif isinstance(value, (tuple, list)):
        names = [getattr(item, "name", None) for item in value]
        key = _index(names, segment[1:-1], path)
    else:
        raise ValueError(
            f"malformed model path {path!r}: [k] selects from a mapping, "
            "tuple or list, not an array axis"
        )
    return value[key], f"[{key}]"


def resolve(model, path: str) -> Any:
    """Read the value at a dotted path of ``model``.

    Args:
        model: The pytree to read.
        path: Dotted attribute path with bracket keys: the key of a mapping, or
            the index or name of a member of a tuple or list. The empty path
            names the model.

    Returns:
        The value at the path.

    Raises:
        ValueError: If the path is malformed, a key follows something that is no
            mapping, tuple or list, or a key is missing or ambiguous.
    """
    for segment in _segments(path):
        model, _ = _follow(model, segment, path)
    return model


def canonical_path(model, path: str) -> str:
    """Resolve a path and spell every member of a sequence by its decimal index.

    Args:
        model: The pytree that gives the path meaning.
        path: Dotted attribute path, as for :func:`resolve`.

    Returns:
        The path with name keys and numeric aliases normalized. The key of a
        mapping is its only spelling and stays.
    """
    spelling = ""
    for segment in _segments(path):
        model, step = _follow(model, segment, path)
        spelling = join(spelling, step)
    return spelling


def _converted(model, path: str, value):
    prefix, _, attr = path.rpartition(".")
    if not attr or attr.endswith("]"):
        return value
    owner = resolve(model, prefix)
    if is_dataclass(owner):
        for field in fields(owner):
            if field.name == attr:
                converter = field.metadata.get("converter")
                return converter(value) if converter is not None else value
    return value


def assign(model, path: str, value, *, convert: bool = False):
    """Return a copy of the model with one node replaced.

    Args:
        model: The pytree to update.
        path: Dotted attribute path, as for :func:`resolve`.
        value: Replacement node, including None for an optional slot.
        convert: Apply the final attribute's field converter if it has one.

    Returns:
        The updated model, or the value itself for an empty path.
    """
    if not path:
        return value
    canonical = canonical_path(model, path)
    replacement = _converted(model, canonical, value) if convert else value
    return eqx.tree_at(
        lambda tree: resolve(tree, canonical), model, replacement, is_leaf=is_none
    )


def assign_many(model, mapping: Mapping[str, Any], *, convert: bool = False):
    """Replace disjoint nodes together, selecting every node on the input model.

    Args:
        model: The pytree to update.
        mapping: Paths and their replacement nodes.
        convert: Apply field converters to replacements where available.

    Returns:
        The updated model, or the input model for an empty mapping.

    Raises:
        ValueError: If two paths name the same node or overlapping nodes.
    """
    if not mapping:
        return model
    entries = _disjoint_entries(model, mapping)
    replacements = tuple(
        _converted(model, path, value) if convert else value
        for _, path, value in entries
    )
    return _replace_entries(model, entries, replacements)


def _disjoint_entries(model, mapping):
    entries = [
        (path, canonical_path(model, path), value) for path, value in mapping.items()
    ]
    for (first, a, _), (second, b, _) in combinations(entries, 2):
        if paths_overlap(a, b):
            raise ValueError(f"replacement paths {first!r} and {second!r} overlap")
    return entries


def _replace_entries(model, entries, replacements):
    return eqx.tree_at(
        lambda tree: tuple(resolve(tree, path) for _, path, _ in entries),
        model,
        replacements,
        is_leaf=is_none,
    )


def _destination_node(previous, value):
    """Match leaves by relative path while retaining replacement metadata."""
    destinations = dict(jax.tree.leaves_with_path(previous))
    leaves, tree = jax.tree.flatten_with_path(value)
    converted = None
    result = []
    for key, leaf in leaves:
        destination = destinations.get(key)
        if eqx.is_array(destination) and eqx.is_array_like(leaf):
            leaf = jnp.asarray(leaf, dtype=destination.dtype)
        else:
            if converted is None:
                converted = dict(jax.tree.leaves_with_path(canonical_tree(value)))
            leaf = converted[key]
        result.append(leaf)
    return jax.tree.unflatten(tree, result)


def apply_writes(
    model, writes: Mapping[str, Any], *, scope: Iterable[str] | None, conversion: str
):
    """Apply a fit or field block's disjoint replacements simultaneously.

    Args:
        model: Original model for every path lookup, including name keys.
        writes: Replacement nodes by path, in the destination's physical units.
        scope: Allowed paths and their descendants, or None for unrestricted
            writes. The empty path permits the entire model.
        conversion: "destination" casts matching leaves to their original
            dtypes and canonicalizes new leaves. "prepared" uses values as
            supplied. Neither runs field constructors.

    Returns:
        Updated model, or the model itself for empty writes.

    Raises:
        ValueError: For unknown conversion, overlap, aliases or escaped scope.
    """
    if conversion not in ("destination", "prepared"):
        raise ValueError(f"unknown write conversion {conversion!r}")
    if not writes:
        return model
    entries = _disjoint_entries(model, writes)
    if scope is not None:
        if isinstance(scope, str):
            scope = (scope,)
        allowed = tuple(canonical_path(model, path) for path in scope)
        for original, path, _ in entries:
            if not any(
                len(root) <= len(path) and paths_overlap(root, path) for root in allowed
            ):
                raise ValueError(f"write {original!r} outside declared scope {allowed}")
    replacements = tuple(
        _destination_node(resolve(model, path), value)
        if conversion == "destination"
        else value
        for _, path, value in entries
    )
    return _replace_entries(model, entries, replacements)


def paths_overlap(a: str, b: str) -> bool:
    """Whether two model paths are equal or one names a node containing the other.

    The empty path (the model) overlaps every path.
    ``"dynamics.orbits"`` overlaps ``"dynamics.orbits"`` and ``"dynamics.orbits[0].ex"``
    but not ``"dynamics.orbits_extra"``.

    Args:
        a: First model path.
        b: Second model path.

    Returns:
        True when the paths are equal or one contains the other.
    """
    short, long = sorted((a, b), key=len)
    if not short:
        return True
    return long == short or (long.startswith(short) and long[len(short)] in (".", "["))


def ancestors(model, path: str) -> Iterator[tuple[str, object]]:
    """Yield ``(prefix, node)`` for every proper prefix of ``path``, root first.

    The root comes first as ``("", model)``; ``[k]`` steps count as steps, so
    ``"planets[1].mass"`` yields ``""``, ``"planets"`` and ``"planets[1]"``. The
    path itself is not yielded.

    Args:
        model: The pytree the path reads.
        path: Dotted attribute path, as for :func:`resolve`.

    Yields:
        Pairs of a proper prefix of ``path`` and the node of ``model`` at it.

    Raises:
        ValueError: As for :func:`resolve`.
    """
    segments = tuple(_segments(path))
    if not segments:
        return
    prefix = ""
    yield prefix, model
    for segment in segments[:-1]:
        model, _ = _follow(model, segment, path)
        prefix = join(prefix, segment)
        yield prefix, model


def join(prefix: str, path: str) -> str:
    """Join two model paths, where either may be empty or start with an index.

    ``join("", "star.mass")`` is ``"star.mass"``, ``join("scene", "")`` is ``"scene"``,
    ``join("planets", "[1].mass")`` is ``"planets[1].mass"`` and
    ``join("scene", "star.mass")`` is ``"scene.star.mass"``.

    Args:
        prefix: Leading model path, possibly empty.
        path: Model path appended to ``prefix``, possibly empty or starting with an
            index such as ``"[1]"``.

    Returns:
        The joined model path.
    """
    if not prefix:
        return path
    if not path:
        return prefix
    return prefix + path if path.startswith("[") else f"{prefix}.{path}"
