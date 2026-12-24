"""Host-side build facts of model products."""

import dataclasses
import enum
import inspect
import os
import re
import warnings
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from hashlib import file_digest, sha256
from math import isnan
from typing import NamedTuple

import jax
import numpy as np

from hwoutils.leaves import HostGrid, HostTable, is_concrete, is_key, is_traced

Stamps = tuple[tuple[str, str], ...]
UNKNOWN = "unknown"


class _Absent(str):
    """The type of ``ABSENT``; ``stamp_value`` tells it from an ordinary string."""

    __slots__ = ()


ABSENT = _Absent("absent")
DIGEST_WORDS = 8
_TREE = "tree:v2:"
_TREE_WORD = int.from_bytes(b"tree")
_LABEL = re.compile(r"[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)*")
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


def file_sha256(path: str | os.PathLike) -> str:
    """Return the SHA-256 of the bytes of a file, read in blocks.

    Args:
        path: File to hash.

    Returns:
        The digest in lowercase hexadecimal.
    """
    with open(path, "rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _array_buffer(array: np.ndarray) -> np.ndarray | bytes:
    """Expose C-order bytes, including padding in strided structured records."""
    if array.dtype.hasobject:
        # The addresses of the objects, which cannot be viewed as bytes.
        return array.tobytes()
    # View each element before packing so even datetime and padded fields keep
    # their raw bytes. The extra byte axis also works for zero-dimensional inputs.
    return np.ascontiguousarray(array.view((np.uint8, array.itemsize)))


def stamp_value(value: object, *, label: str = "") -> str:
    """Encode one concrete build fact as typed text.

    Tuple items are length-prefixed so a string item cannot forge a tuple boundary.

    Args:
        value: Scalar, digest, host grid, concrete array or tuple of facts.
            Use None for an unknown fact and ``ABSENT`` for a fact the
            product does not have. A plain string, even ``"absent"``, is a
            value and stamps as ``str:<text>``; only ``ABSENT`` itself stamps
            as the absent word, which no other input can produce.
        label: Fact label used in errors.

    Returns:
        Typed fact string with exact float encodings and full array digests.

    Raises:
        TypeError: If the value is traced or has an unsupported type.
        ValueError: If a floating scalar is NaN.
    """
    if value is None:
        return UNKNOWN
    if isinstance(value, _Absent):
        return str(ABSENT)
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
        if array.dtype.hasobject:  # its bytes are addresses, which change with the run
            raise TypeError(f"unsupported build fact for {label!r}: array of objects")
        digest = sha256(_array_buffer(array)).hexdigest()
        return f"array:{array.dtype.str}:{array.shape}:sha256:{digest}"
    if isinstance(value, tuple):
        items = (stamp_value(item, label=label) for item in value)
        encoded = ",".join(f"{len(item)}:{item}" for item in items)
        return f"tuple:({encoded})"
    raise TypeError(f"unsupported build fact for {label!r}: {type(value).__name__}")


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


class UnverifiedWarning(UserWarning):
    """A product was read although some of its build facts could not be verified.

    Turn it into an error for a strict run with
    ``warnings.simplefilter("error", hwoutils.provenance.UnverifiedWarning)``.
    """


def warn_unverified(
    labels: tuple[str, ...],
    *,
    what: str,
    stacklevel: int | None = None,
    skip_file_prefixes: tuple[str, ...] = (),
) -> None:
    """Warn that a read used a product with unverified build facts.

    A check never warns; a user-facing read calls its check and passes the
    returned labels here. Call it only when the read's inputs are concrete: a
    warning under a trace would fire for callers who already checked on the host.

    Args:
        labels: Unverified labels returned by a check. Nothing happens when empty.
        what: Product or operation being read, for the message.
        stacklevel: Frame to blame. The default, 3, points at the caller of the
            function that called this one; with ``skip_file_prefixes`` the
            default is 2, the first frame outside the named files.
        skip_file_prefixes: Path prefixes of files whose frames are never
            blamed, for example ``(os.path.join(os.path.dirname(pkg.__file__), ""),)``.
            The warning then points at the first frame outside them, whatever
            the call depth, so a library names itself once instead of counting
            frames. Python forces ``stacklevel`` to at least 2 when this is
            given, and the frames are skipped from that level outward, so pass
            no ``stacklevel`` of your own with it; end each
            directory prefix with a separator so a sibling directory with the
            same leading name is not skipped.
    """
    if not labels:
        return
    if stacklevel is None:
        stacklevel = 2 if skip_file_prefixes else 3
    warnings.warn(
        f"{what} has unverified build stamps: {', '.join(labels)}. Build the "
        "product on the host, outside jit, from the owners it is read beside",
        UnverifiedWarning,
        stacklevel=stacklevel,
        skip_file_prefixes=skip_file_prefixes,
    )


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


_OLD_FORM = (
    "; one side is in an older form of tree digests, which is not compared: build and "
    "write the product again"
)


def _old(value: str) -> bool:
    return value.startswith("tree:") and not value.startswith(_TREE)


def check_stamps(
    left: Stamps, right: Stamps, *, what: str, labels: Iterable[str] | None = None
) -> tuple[str, ...]:
    """Raise on a known mismatch of build facts and return those still unverified.

    Args:
        left: First collection of build stamps.
        right: Second collection of build stamps.
        what: Product or operation being checked, for error messages.
        labels: Optional selection, defaulting to the union of labels.

    Returns:
        Sorted labels missing or unknown on either side.

    Raises:
        hwoutils.provenance.StampMismatchError: If both sides know a fact and
            its values differ.
    """
    result = compare_stamps(left, right, labels=labels)
    if result.mismatched:
        details = ", ".join(
            f"{label} ({a!r} vs {b!r}{_OLD_FORM if _old(a) != _old(b) else ''})"
            for label, a, b in result.mismatched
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
        for ``UNKNOWN``. In the row of a ``stamp_tree`` the first word is the text
        ``tree`` instead, which tells it from one that was written in an older
        form. ``uint32`` keeps the leaf valid without x64.
    """
    rows = np.zeros((len(stamps), DIGEST_WORDS), dtype=np.uint32)
    for i, (_, value) in enumerate(stamps):
        if value != UNKNOWN:
            rows[i] = np.frombuffer(sha256(value.encode()).digest(), dtype=">u4")
        if value.startswith(_TREE):
            rows[i, 0] = _TREE_WORD
    return rows


def check_stamp_words(
    built, current, *, labels: Iterable[str], what: str
) -> tuple[str, ...]:
    """Raise on known digest words that differ and return the unverified labels.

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
        TypeError: If a concrete array is not of integer dtype. Words scaled by
            arithmetic would lose bits, or read as unverified when scaled to zero.
        ValueError: If the arrays do not broadcast to ``(..., len(labels), 8)``.
        hwoutils.provenance.StampMismatchError: If a label has known rows that
            differ, naming the first such row (the first batch element, then
            the first label), its batch index and both rows in hexadecimal.
    """
    labels = tuple(labels)
    if not is_concrete(built, current):
        return labels
    a, b = np.asarray(built), np.asarray(current)
    for words in (a, b):
        if words.dtype.kind not in "iu":
            raise TypeError(
                f"{what} digest words must be an integer array, not {words.dtype}"
            )
    a, b = np.broadcast_arrays(a, b)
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
        trees = {int(w[(*batch, row, 0)]) == _TREE_WORD for w in (a, b)}
        raise StampMismatchError(
            f"{what} has incompatible build stamps: {labels[row]}{where} "
            f"({hex_a} vs {hex_b}{_OLD_FORM if len(trees) == 2 else ''})"
        )
    stale = unknown.any(axis=tuple(range(unknown.ndim - 1)))
    return tuple(label for label, flag in zip(labels, stale, strict=True) if flag)


def _record(tag: str, *parts: bytes) -> bytes:
    """Frame type and payloads independently, including empty fields."""
    return b"".join(len(p).to_bytes(8) + p for p in (tag.encode(), *parts))


def _qualified(cls) -> bytes:
    return _record("name", cls.__module__.encode(), cls.__qualname__.encode())


def _array_record(value, include_data):
    """Describe numeric storage and optionally hash its bytes in C order.

    None for an array of objects, whose bytes are addresses.
    """
    impl = b""
    if is_key(value):
        impl = str(jax.random.key_impl(value)).encode()
        value = jax.random.key_data(value)
    array = value if isinstance(value, jax.Array) else np.asarray(value)
    if array.dtype.hasobject:
        return None
    kind = "scalar" if type(value) in (bool, int, float, complex) else "array"
    descriptor = _record(
        kind,
        impl,
        array.dtype.str.encode(),
        str(array.dtype.descr).encode(),
        array.dtype.name.encode(),
        _record("shape", *(size.to_bytes(8) for size in array.shape)),
        bytes([getattr(value, "weak_type", False)]),
    )
    if not include_data:
        return descriptor, None
    payload = sha256(_array_buffer(np.asarray(array))).digest()
    return descriptor, _record("content", descriptor, payload)


class _TracedFact(Exception):
    """A selected fact has no concrete bytes in this trace."""


def _tree_record(tree, coverage, producer_version, label):
    """Encode typed structure and/or path-keyed dynamic leaf records."""
    values = []

    def refuse(node, where, why, data="leaf"):
        raise TypeError(
            f"unsupported {data} for {label!r} at {where!r}: "
            f"{type(node).__name__} {why}"
        )

    def encode(node, path, where, *, static=False):
        if is_traced(node):
            raise _TracedFact
        cls = type(node)
        if node is None:
            return _record("none")
        if isinstance(node, HostTable):
            return _record("table", _qualified(cls), node._sha)
        if isinstance(node, enum.Enum):
            return _record("enum", _qualified(cls), node.name.encode())
        if isinstance(node, type):
            return _record("type", _qualified(node))
        if isinstance(node, np.dtype):
            return _record("dtype", node.str.encode(), str(node.descr).encode())
        if isinstance(node, Mapping):
            items = sorted(
                ((encode(k, b"", where, static=True), k, v) for k, v in node.items()),
                key=lambda item: item[0],
            )
            children = []
            for key, name, child in items:
                step = _record("key", key)
                data = encode(child, path + step, f"{where}[{name!r}]", static=static)
                children.append(_record("entry", key, data))
            return _record("mapping", _qualified(cls), *children)
        if isinstance(node, (list, tuple)):
            children = [
                encode(
                    child,
                    path + _record("index", i.to_bytes(8)),
                    f"{where}[{i}]",
                    static=static,
                )
                for i, child in enumerate(node)
            ]
            return _record("sequence", _qualified(cls), *children)
        if dataclasses.is_dataclass(node):
            # A registered static dataclass carries itself as its aux data.
            data = jax.tree.structure(node, is_leaf=lambda x: x is not node).node_data()
            static = static or (data is not None and data[1] is node)
            children = []
            for field in dataclasses.fields(node):
                name = field.name.encode()
                fixed = static or field.metadata.get("static", False)
                data = encode(
                    getattr(node, field.name),
                    path + _record("field", name),
                    f"{where}.{field.name}",
                    static=fixed,
                )
                children.append(_record("static" if fixed else "field", name, data))
            return _record("dataclass", _qualified(cls), *children)
        if callable(node):
            if (
                not (inspect.isfunction(node) or inspect.isbuiltin(node))
                or not node.__module__
                or not node.__qualname__.isidentifier()
                or getattr(node, "__closure__", None)
                or not isinstance(producer_version, str)
                or not producer_version.strip()
                or producer_version == UNKNOWN
            ):
                refuse(
                    node,
                    where,
                    "has no value that is stable between processes. A module-level "
                    "function needs a producer_version. For other callables select a "
                    "declared identity or exclude the callback.",
                    "static data" if static else "leaf",
                )
            return _record("function", _qualified(node), producer_version.encode())

        if isinstance(node, (str, bytes)):
            payload = node.encode() if isinstance(node, str) else node
            descriptor = _record("text", _qualified(cls))
            full = _record("content", descriptor, payload)
        elif isinstance(
            node, (bool, int, float, complex, np.generic, np.ndarray, jax.Array)
        ):
            encoded = _array_record(node, static or coverage != "structure")
            if encoded is None:
                refuse(node, where, "has no fixed-width array form")
            descriptor, full = encoded
        else:
            refuse(
                node,
                where,
                "has no value that is stable between processes",
                "static data" if static else "leaf",
            )
        if static:
            return full
        if coverage != "structure":
            values.append(_record("leaf", path, full))
        return descriptor

    structure = encode(tree, b"", "")
    return _record("tree", structure if coverage != "values" else b"", *values)


def stamp_tree(
    tree: object,
    *,
    label: str = "",
    coverage: str = "full",
    producer_version: str | None = None,
) -> str:
    """Digest selected model, calibration or checkpoint facts on the host.

    Every leaf adds its place, dtype, shape, weak type and raw bytes. Every
    container, module and dataclass adds its type and the names of its fields.
    The static data of a module are encoded by value: numbers, strings, enums,
    classes, containers, host tables, arrays and dataclasses. Each part is framed
    by its length, so no text can pass for two. The order of the keys of a
    mapping does not count. Units are recorded only when supplied as facts.

    Args:
        tree: Concrete arrays, scalars, containers, host tables or dataclasses.
        label: Name of the tree in errors. It is no part of the digest.
        coverage: "structure" includes containers, static fields and dynamic
            leaf descriptors. "values" includes keyed dynamic descriptors
            and bytes. "full" includes both.
        producer_version: Producer release identifying module-level functions.
            Replace closures and partials with declared identities in the
            selected facts, or explicitly omit noncomputational callbacks.

    Returns:
        ``tree:v2:<coverage>:sha256:<hex>``, or ``UNKNOWN`` for traced inputs.
        Digests that begin with ``tree:<leaf count>:`` are of an older form, which
        gave one digest to some trees that differ. A check refuses them by name.

    Raises:
        ValueError: For unknown coverage.
        TypeError: For unsupported facts or unidentified executable inputs, with
            the label and the place in the tree.
    """
    if coverage not in ("structure", "values", "full"):
        raise ValueError(f"unknown stamp coverage {coverage!r}")
    try:
        encoded = _tree_record(tree, coverage, producer_version, label)
    except _TracedFact:
        return UNKNOWN
    data = _record("hwoutils.tree.v2", b"", coverage.encode(), encoded)
    return f"{_TREE}{coverage}:sha256:{sha256(data).hexdigest()}"
