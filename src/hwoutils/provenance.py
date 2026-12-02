"""Host-side build facts and owner-relative reads for model products."""

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from hashlib import sha256
from math import isnan
from typing import NamedTuple

import jax
import numpy as np

from hwoutils import model_paths
from hwoutils.leaves import HostGrid, is_concrete, is_traced

Stamps = tuple[tuple[str, str], ...]
UNKNOWN = "unknown"
DIGEST_WORDS = 8
_LABEL = re.compile(r"[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)*")
_OWNER = re.compile(r"[A-Za-z_]\w*")
_SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class Digest:
    """A native SHA-256 digest, ready for use as a build fact.

    Attributes:
        hex: Full SHA-256 digest in lowercase hexadecimal.
    """

    hex: str

    def __post_init__(self):
        """Refuse incomplete or noncanonical digests."""
        if not isinstance(self.hex, str) or _SHA256.fullmatch(self.hex) is None:
            raise ValueError("digest hex must contain 64 lowercase hexadecimal digits")


def stamp_value(value: object, *, label: str = "") -> str:
    """Encode one concrete build fact as typed text.

    Args:
        value: Scalar, digest, host grid, concrete array or tuple of facts.
            Use None for an unknown fact.
        label: Fact label used in errors.

    Returns:
        Typed fact string with exact float encodings and full array digests.

    Raises:
        TypeError: If the value is traced or has an unsupported type.
        ValueError: If a floating scalar is NaN.
    """
    if value is None:
        return UNKNOWN
    if isinstance(value, bool):
        return "bool:true" if value else "bool:false"
    if isinstance(value, (int, np.integer)):
        return f"int:{int(value)}"
    if isinstance(value, (float, np.float64, np.float32)):
        number = float(value)
        if isnan(number):
            raise ValueError(f"NaN is not a build fact for {label!r}")
        width = "f32" if isinstance(value, np.float32) else "f64"
        return f"{width}:{(number or 0.0).hex()}"
    if isinstance(value, str):
        return f"str:{value}"
    if isinstance(value, Digest):
        return f"sha256:{value.hex}"
    if isinstance(value, HostGrid):
        return f"grid:{len(value.values)}:sha256:{value._sha.hex()}"
    if isinstance(value, (np.ndarray, jax.Array)) and not is_traced(value):
        array = np.asarray(value)
        digest = sha256(array.tobytes()).hexdigest()
        return f"array:{array.dtype.str}:{array.shape}:sha256:{digest}"
    if isinstance(value, tuple):
        items = ",".join(stamp_value(item, label=label) for item in value)
        return f"tuple:({items})"
    raise TypeError(f"unsupported build fact for {label!r}: {type(value).__name__}")


def stamp_tree(tree: object, *, label: str = "") -> str:
    """Digest every leaf of a pytree as one typed build fact.

    Each leaf contributes its key path, dtype, shape and raw bytes, so the
    digest changes with any leaf value (bitwise, ``-0.0`` and NaN payloads
    included), dtype or shape, and with the tree's field names and leaf order.
    Python numbers are digested as the arrays NumPy makes of them and strings
    by their UTF-8 bytes. Static (non-leaf) fields are not part of the digest.

    The digest needs concrete bytes. When any leaf is traced it cannot be
    computed and the result is ``UNKNOWN``, the same "not verifiable here"
    value the comparison helpers already treat as unverified.

    Args:
        tree: Any pytree whose leaves are arrays, Python numbers or strings.
        label: Fact label used in errors.

    Returns:
        ``tree:<leaf count>:sha256:<hex>``, or ``UNKNOWN`` when a leaf is
        traced.

    Raises:
        TypeError: If a leaf is not an array, number or string, or is an
            object-dtype array, an integer too large for 64 bits, or a typed
            PRNG key.
    """
    entries, _ = jax.tree_util.tree_flatten_with_path(tree)
    if not is_concrete(tree):
        return UNKNOWN
    digest = sha256()
    for path, leaf in entries:
        key = jax.tree_util.keystr(path)
        if isinstance(leaf, str):
            kind, shape, data = "str", (), leaf.encode()
        elif isinstance(
            leaf, (bool, int, float, complex, np.generic, np.ndarray, jax.Array)
        ):
            if isinstance(leaf, jax.Array) and jax.dtypes.issubdtype(
                leaf.dtype, jax.dtypes.prng_key
            ):
                raise TypeError(
                    f"unsupported leaf for {label!r} at {key!r}: a typed PRNG key "
                    "(digest jax.random.key_data(key) instead)"
                )
            array = np.asarray(leaf)
            if array.dtype.hasobject:
                raise TypeError(
                    f"unsupported leaf for {label!r} at {key!r}: "
                    f"{type(leaf).__name__} has no fixed-width array form"
                )
            kind, shape, data = array.dtype.str, array.shape, array.tobytes()
        else:
            raise TypeError(
                f"unsupported leaf for {label!r} at {key!r}: {type(leaf).__name__}"
            )
        digest.update(f"{key}|{kind}|{shape}|{len(data)}|".encode() + data)
    return f"tree:{len(entries)}:sha256:{digest.hexdigest()}"


def _check_label(label: str):
    if not isinstance(label, str) or _LABEL.fullmatch(label) is None:
        raise ValueError(f"invalid stamp label {label!r}")


def build_stamps(**facts: object) -> Stamps:
    """Encode build facts in sorted label order.

    Args:
        **facts: Label-to-value build facts with lowercase dotted labels.

    Returns:
        Sorted, hashable pairs of labels and typed fact strings.
    """
    for label in facts:
        _check_label(label)
    return tuple(
        (label, stamp_value(value, label=label))
        for label, value in sorted(facts.items())
    )


def prefix_stamps(prefix: str, stamps: Stamps) -> Stamps:
    """Give a child's build stamps a common dotted prefix.

    Args:
        prefix: Lowercase dotted label for the child.
        stamps: The child's sorted build stamps.

    Returns:
        The sorted build stamps with each label prefixed.
    """
    _check_label(prefix)
    return tuple((f"{prefix}.{label}", value) for label, value in stamps)


def merge_stamps(*stamps: Stamps) -> Stamps:
    """Combine build stamps that agree on shared labels.

    Args:
        *stamps: Zero or more sorted stamp collections.

    Returns:
        Sorted union of the stamps.

    Raises:
        ValueError: If a label has two different values.
    """
    merged: dict[str, str] = {}
    for collection in stamps:
        for label, value in collection:
            if label in merged and merged[label] != value:
                raise ValueError(f"conflicting build stamps for {label!r}")
            merged[label] = value
    return tuple(sorted(merged.items()))


def display_key(stamps: Stamps) -> str:
    """Produce a short identifier for messages and representations.

    Args:
        stamps: Sorted build stamps.

    Returns:
        The first 16 hexadecimal digits of the SHA-256 of the stamp text.
    """
    text = "\n".join(f"{label}={value}" for label, value in stamps)
    return sha256(text.encode()).hexdigest()[:16]


class StampComparison(NamedTuple):
    """Three-way comparison of build facts, in label order.

    Attributes:
        matched: Labels with the same known value on both sides.
        unverified: Labels missing or unknown on either side.
        mismatched: Triples of label, left value and right value for conflicts.
    """

    matched: tuple[str, ...]
    unverified: tuple[str, ...]
    mismatched: tuple[tuple[str, str, str], ...]


class StampMismatchError(ValueError):
    """Two builds recorded incompatible values for a known fact."""


def compare_stamps(
    left: Stamps, right: Stamps, *, labels: Iterable[str] | None = None
) -> StampComparison:
    """Compare build facts by their complete typed values.

    Args:
        left: First collection of build stamps.
        right: Second collection of build stamps.
        labels: Optional selection, defaulting to the union of labels.

    Returns:
        Matched, unverified and mismatched facts, each in sorted label order.
    """
    a, b = dict(left), dict(right)
    selected = a.keys() | b.keys() if labels is None else set(labels)
    matched, unverified, mismatched = [], [], []
    for label in sorted(selected):
        left_value, right_value = a.get(label, UNKNOWN), b.get(label, UNKNOWN)
        if UNKNOWN in (left_value, right_value):
            unverified.append(label)
        elif left_value == right_value:
            matched.append(label)
        else:
            mismatched.append((label, left_value, right_value))
    return StampComparison(tuple(matched), tuple(unverified), tuple(mismatched))


def require_stamps(
    left: Stamps, right: Stamps, *, what: str, labels: Iterable[str] | None = None
) -> tuple[str, ...]:
    """Require agreement on known facts and return those still unverified.

    Args:
        left: First collection of build stamps.
        right: Second collection of build stamps.
        what: Product or operation being checked, for error messages.
        labels: Optional selection, defaulting to the union of labels.

    Returns:
        Sorted labels missing or unknown on either side.

    Raises:
        StampMismatchError: If both sides know a fact and its values differ.
    """
    result = compare_stamps(left, right, labels=labels)
    if result.mismatched:
        details = ", ".join(
            f"{label} ({a!r} vs {b!r})" for label, a, b in result.mismatched
        )
        raise StampMismatchError(f"{what} has incompatible build stamps: {details}")
    return result.unverified


def stamp_words(stamps: Stamps) -> np.ndarray:
    """Read each stamp as the words of its SHA-256, for a leaf that varies by batch.

    A fact shared by a whole stack stays a static stamp. A fact that differs
    along a batch axis and is only ever compared is carried as these words
    instead, so each batch element names its own value.

    Args:
        stamps: Build stamps, in the order the rows are wanted.

    Returns:
        A ``(len(stamps), DIGEST_WORDS)`` ``uint32`` array. A row is the
        SHA-256 of the stamp's typed text read as big-endian words, and zeros
        for ``UNKNOWN``. ``uint32`` keeps the leaf valid without x64.
    """
    rows = np.zeros((len(stamps), DIGEST_WORDS), dtype=np.uint32)
    for i, (_, value) in enumerate(stamps):
        if value != UNKNOWN:
            rows[i] = np.frombuffer(sha256(value.encode()).digest(), dtype=">u4")
    return rows


def require_stamp_words(
    built, current, *, labels: Iterable[str], what: str
) -> tuple[str, ...]:
    """Require agreement on known digest words and return the unverified labels.

    Args:
        built: Words recorded at build time, broadcastable to
            ``(..., len(labels), DIGEST_WORDS)``.
        current: Words of the present value, same shape rule.
        labels: One label per row, in row order.
        what: Product or operation being checked, for error messages.

    Returns:
        The labels, in the order given, whose row is all zeros on either side
        in any batch element; every label when either array is traced.

    Raises:
        StampMismatchError: If a label has known rows that differ, naming the
            label, the batch index and both rows in hexadecimal.
    """
    labels = tuple(labels)
    if not is_concrete(built, current):
        return labels
    a, b = np.broadcast_arrays(np.asarray(built), np.asarray(current))
    if a.ndim < 2 or a.shape[-2:] != (len(labels), DIGEST_WORDS):
        raise ValueError(
            f"{what} digest words have shape {a.shape}; expected "
            f"(..., {len(labels)}, {DIGEST_WORDS})"
        )
    unknown = ~a.any(axis=-1) | ~b.any(axis=-1)
    differ = (a != b).any(axis=-1) & ~unknown
    for index in np.argwhere(differ):
        *batch, row = (int(i) for i in index)
        hex_a = "".join(f"{int(w):08x}" for w in a[(*batch, row)])
        hex_b = "".join(f"{int(w):08x}" for w in b[(*batch, row)])
        where = f" at batch index {tuple(batch)}" if batch else ""
        raise StampMismatchError(
            f"{what} has incompatible build stamps: {labels[row]}{where} "
            f"({hex_a} vs {hex_b})"
        )
    stale = unknown.reshape(-1, len(labels)).any(axis=0)
    return tuple(label for label, flag in zip(labels, stale, strict=True) if flag)


def qualify(owner: str, reads: Iterable[str]) -> tuple[str, ...]:
    """Prefix relative read paths with their owner.

    Args:
        owner: Bare identifier for the owner.
        reads: Model paths relative to the owner, including "" for its root.

    Returns:
        Owner-qualified model paths in input order.
    """
    if not owner.isidentifier():
        raise ValueError(f"invalid read owner {owner!r}")
    return tuple(model_paths.join(owner, read) for read in reads)


def bind_reads(
    reads: Iterable[str], roots: Mapping[str, str | None]
) -> tuple[str, ...]:
    """Rewrite owner-qualified reads as paths on a single model.

    Args:
        reads: Owner-qualified model paths.
        roots: Model path of each owner, "" for the model root, or None for
            an owner held outside the model.

    Returns:
        Bound paths in input order, omitting reads of held owners.

    Raises:
        ValueError: If a read names an owner absent from roots.
    """
    bound = []
    for read in reads:
        match = _OWNER.match(read)
        owner = match.group() if match else read
        relative = read[len(owner) :].removeprefix(".")
        if owner not in roots:
            raise ValueError(
                f"unknown read owner {owner!r}; known owners: {sorted(roots)}"
            )
        root = roots[owner]
        if root is not None:
            bound.append(model_paths.join(root, relative))
    return tuple(bound)


def stale_reads(
    reads: Iterable[str], writes: Iterable[str]
) -> tuple[tuple[str, str], ...]:
    """Find writes that overlap a product's reads.

    Args:
        reads: Paths the product read on a model.
        writes: Paths written on the same model. Canonicalize both inputs
            first when they may use more than one spelling for the same node.

    Returns:
        Every overlapping (write, read) pair in write order, then read order.
    """
    reads = tuple(reads)
    return tuple(
        (write, read)
        for write in writes
        for read in reads
        if model_paths.paths_overlap(write, read)
    )
