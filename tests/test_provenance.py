"""Contract tests for build stamps and owner-relative reads."""

import dataclasses
import enum
import hashlib
import os
import subprocess
import sys
import warnings
from collections import namedtuple
from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hwoutils import provenance as prov
from hwoutils.leaves import HostGrid, HostTable


def test_stamp_value_table():
    """Fails if a fact loses its type, exact value, or unknown status.

    Truth: the specified strings, with exact equality. The second binary64
    value next to one is one ULP away and must have a different encoding.
    """
    adjacent = np.nextafter(1.0, 2.0)
    assert prov.stamp_value(1.0) != prov.stamp_value(adjacent)
    digest = "0123456789abcdef" * 4
    grid = HostGrid([1.0, 2.0])
    grid_sha = hashlib.sha256(grid.values.tobytes()).hexdigest()
    table = (
        (None, "unknown"),
        (True, "bool:true"),
        (False, "bool:false"),
        (-3, "int:-3"),
        (np.uint16(7), "int:7"),
        (0.0, "f64:0x0.0p+0"),
        (-0.0, "f64:0x0.0p+0"),
        (1.0, "f64:0x1.0000000000000p+0"),
        (adjacent, "f64:0x1.0000000000001p+0"),
        (0.1, "f64:0x1.999999999999ap-4"),
        (np.float32(0.1), "f32:0x1.99999a0000000p-4"),
        (np.float32(-0.0), "f32:0x0.0p+0"),
        ("unknown", "str:unknown"),
        (prov.Digest(digest), f"sha256:{digest}"),
        (grid, f"grid:2:sha256:{grid_sha}"),
        ((1, (None, "star")), "tuple:(5:int:1,28:tuple:(7:unknown,8:str:star))"),
    )
    for value, expected in table:
        assert prov.stamp_value(value) == expected
    assert prov.UNKNOWN == "unknown"
    for value in (float("nan"), np.float32("nan")):
        with pytest.raises(ValueError, match="flux"):
            prov.stamp_value(value, label="flux")
    for value in (eqx.nn.Identity(), np.float16(1), object()):
        with pytest.raises(TypeError, match="flux"):
            prov.stamp_value(value, label="flux")
    for value in (digest.upper(), digest[:-1], "g" + digest[1:]):
        with pytest.raises(ValueError, match="hex"):
            prov.Digest(value)


def test_stamp_value_distinguishes_tuple_item_boundaries():
    """Fails if a string can be encoded as multiple tuple items.

    Truth: a tuple containing one string stamps differently from a tuple
    containing two strings, even when the first string contains a separator.
    """
    assert prov.stamp_value(("a,str:b",)) != prov.stamp_value(("a", "b"))


def test_array_stamps_cover_bytes_dtype_and_shape():
    """Fails if array stamps lose their bytes, dtype, shape, or host boundary.

    Truth: hashlib of the C-order bytes and the hand-written shape formats.
    All encodings and refusals are checked exactly.
    """
    host = np.array([17, 53], dtype=np.int32)
    device = jnp.asarray(host)
    sha = hashlib.sha256(host.tobytes()).hexdigest()
    dtype = host.dtype.str
    other_dtype = host.view(np.uint32)
    assert prov.stamp_value(host) == f"array:{dtype}:(2,):sha256:{sha}"
    assert prov.stamp_value(device) == f"array:{dtype}:(2,):sha256:{sha}"
    assert (
        prov.stamp_value(other_dtype)
        == f"array:{other_dtype.dtype.str}:(2,):sha256:{sha}"
    )
    assert prov.stamp_value(host.reshape(1, 2)) == f"array:{dtype}:(1, 2):sha256:{sha}"

    # Fill padding bytes too. A field-wise copy of strided records loses them.
    records = np.empty(6, dtype=np.dtype([("a", "u1"), ("b", "i4")], align=True))
    records.view(np.uint8)[:] = np.arange(records.nbytes)
    for array in (np.array("2000-01-01", dtype="datetime64[D]"), records[::-2]):
        sha = hashlib.sha256(array.tobytes()).hexdigest()
        expected = f"array:{array.dtype.str}:{array.shape}:sha256:{sha}"
        assert prov.stamp_value(array) == expected
        assert prov.stamp_tree(array) == _tree_digest_by_hand([("", array)])

    stamp = partial(prov.stamp_value, label="pixels")
    with pytest.raises(TypeError, match="pixels"):
        jax.jit(stamp).lower(device)


def test_build_stamps_sorts_and_checks_labels():
    """Fails if keyword order leaks into stamps or invalid labels enter them.

    Truth: the label grammar and exact sorted tuple.
    """
    expected = (
        ("aperture_1", "int:2"),
        ("stellar.radius", "unknown"),
        ("z", "bool:true"),
    )
    assert (
        prov.build_stamps(z=True, **{"stellar.radius": None}, aperture_1=2) == expected
    )
    assert (
        prov.build_stamps(aperture_1=2, **{"stellar.radius": None}, z=True) == expected
    )
    for label in ("", "Flux", "star..flux", "1star", "star-flux", "_star"):
        with pytest.raises(ValueError, match="label"):
            prov.build_stamps(**{label: 0})


def test_compare_stamps_distinguishes_unverified_from_mismatch():
    """Fails if absence or unknown becomes a match or mismatch.

    Truth: a hand-written union of facts and exact three-way comparison.
    """
    left = (
        ("absent_right", "int:1"),
        ("different", "int:2"),
        ("equal", "str:star"),
        ("unknown_both", "unknown"),
        ("unknown_left", "unknown"),
    )
    right = (
        ("absent_left", "int:1"),
        ("different", "int:3"),
        ("equal", "str:star"),
        ("unknown_both", "unknown"),
        ("unknown_left", "f64:0x0.0p+0"),
    )
    assert prov.compare_stamps(left, right) == prov.StampComparison(
        ("equal",),
        ("absent_left", "absent_right", "unknown_both", "unknown_left"),
        (("different", "int:2", "int:3"),),
    )
    assert prov.compare_stamps(left, right, labels=("equal", "absent_both")) == (
        ("equal",),
        ("absent_both",),
        (),
    )
    assert prov.compare_stamps(prov.build_stamps(flux=None), (("flux", "int:0"),)) == (
        (),
        ("flux",),
        (),
    )


def test_check_stamps_reports_conflicts_and_returns_unverified():
    """Fails if a mismatch is silent or an unknown fact raises.

    Truth: the exact labels and values of a mismatch and an unverified fact.
    """
    left = (("band", "int:2"), ("source", "unknown"))
    right = (("band", "int:3"), ("source", "str:calibration"))
    with pytest.raises(prov.StampMismatchError, match=r"exposure.*band.*int:2.*int:3"):
        prov.check_stamps(left, right, what="exposure")
    assert prov.check_stamps(left, right, what="exposure", labels=("source",)) == (
        "source",
    )


def test_prefix_and_merge_stamps_keep_children_without_overwriting_conflicts():
    """Fails if child labels collide or duplicate facts hide a conflict.

    Truth: exact expected child labels and the conflict contract.
    """
    left = prov.build_stamps(radius=1)
    right = prov.build_stamps(radius=2)
    with pytest.raises(ValueError, match="radius"):
        prov.merge_stamps(left, right)
    with pytest.raises(ValueError, match="label"):
        prov.prefix_stamps("Bad", left)
    stellar = prov.prefix_stamps("stellar", left)
    planet = prov.prefix_stamps("planet", right)
    assert prov.merge_stamps(stellar, planet, stellar) == (
        ("planet.radius", "int:2"),
        ("stellar.radius", "int:1"),
    )


def test_bind_reads_rewrites_root_nested_and_held_owners():
    """Fails if reads lose their owner or bind to an absent or held owner.

    Truth: the owner-to-model mapping and the exact paths written by hand.
    """
    scene = prov.qualify("scene", ("star", "dynamics.frame", ""))
    indexed = prov.qualify("scene", ("[0].x", "[1]", "a[2].y"))
    assert indexed == ("scene[0].x", "scene[1]", "scene.a[2].y")
    assert prov.bind_reads(indexed, {"scene": "children[3]"}) == (
        "children[3][0].x",
        "children[3][1]",
        "children[3].a[2].y",
    )
    assert prov.bind_reads(indexed, {"scene": ""}) == ("[0].x", "[1]", "a[2].y")
    instrument = prov.qualify("instrument", ("band", ""))
    held = prov.qualify("sampling", ("grid",))
    assert scene == ("scene.star", "scene.dynamics.frame", "scene")
    assert instrument == ("instrument.band", "instrument")
    roots = {"scene": "", "instrument": "instruments[0]", "sampling": None}
    assert prov.bind_reads((*scene, *instrument, *held), roots) == (
        "star",
        "dynamics.frame",
        "",
        "instruments[0].band",
        "instruments[0]",
    )
    with pytest.raises(ValueError, match=r"exposure.*instrument.*sampling.*scene"):
        prov.bind_reads(("exposure",), roots)


def test_stale_reads_matches_only_whole_nodes():
    """Fails if string prefixes alone count as path overlaps.

    Truth: exact whole-node ancestry in both directions.
    """
    reads = ("star", "star.spectrum.flux", "star_b")
    write = "star.spectrum"
    assert prov.stale_reads(iter(reads), (write, "star")) == (
        (write, "star"),
        (write, "star.spectrum.flux"),
        ("star", "star"),
        ("star", "star.spectrum.flux"),
    )


def test_compare_stamps_names_the_changed_fact_with_both_values():
    """Fails if a changed fact is not named or an unchanged one is reported.

    Truth: the exact matched and mismatched triples.
    """
    left = prov.build_stamps(a=1, b=3)
    changed_a = prov.build_stamps(a=2, b=3)
    assert prov.compare_stamps(left, changed_a) == (
        ("b",),
        (),
        (("a", "int:1", "int:2"),),
    )


def _tree_digest_by_hand(entries, prefix=b""):
    """SHA-256 of the documented preimage, built without the helper."""
    digest = hashlib.sha256(prefix)
    for key, array in entries:
        data = array.tobytes()
        digest.update(f"{key}|{array.dtype.str}|{array.shape}|{len(data)}|".encode())
        digest.update(data)
    return f"tree:{len(entries)}:sha256:{digest.hexdigest()}"


class _Mode(enum.Enum):
    FAST = 1
    SLOW = 2


@dataclasses.dataclass(frozen=True)
class _Band:
    low: float
    high: float


@jax.tree_util.register_static
@dataclasses.dataclass(frozen=True)
class _Geometry:
    shape: tuple
    band: _Band


class _WithStatic(eqx.Module):
    x: jax.Array
    mode: _Mode = eqx.field(static=True, default=_Mode.FAST)
    band: _Band = eqx.field(static=True, default=_Band(1.0, 2.0))
    knots: HostTable = eqx.field(static=True, default=HostTable([1.0, 2.0]))
    geometry: _Geometry = eqx.field(default=_Geometry((2, 3), _Band(0.0, 1.0)))
    note: object = eqx.field(static=True, default=None)


@pytest.mark.parametrize(
    "edit",
    [
        {"mode": _Mode.SLOW},
        {"band": _Band(1.0, 2.5)},
        {"knots": HostTable([1.0, 2.0000000001])},
        {"geometry": _Geometry((2, 3), _Band(0.0, 2.0))},
        {"geometry": _Geometry((3, 3), _Band(0.0, 1.0))},
        {"note": ("a", 1, None)},
    ],
    ids=[
        "enum",
        "dataclass",
        "host-table",
        "static-node",
        "static-node-shape",
        "tuple",
    ],
)
def test_stamp_tree_sees_static_fields(edit):
    """Fails if a change of a static field leaves the digest unchanged.

    Truth: every module here has the same leaves; the static field, whatever it
    holds (an enum, a dataclass, a host table, a registered static object, a
    tuple), is part of the digest, so each edit gives a different string and the
    same value rebuilt gives the same one.
    """
    base = _WithStatic(jnp.ones(2))
    changed = dataclasses.replace(base, **edit)
    assert jax.tree.leaves(changed) == jax.tree.leaves(base) or all(
        np.array_equal(a, b)
        for a, b in zip(jax.tree.leaves(changed), jax.tree.leaves(base), strict=True)
    )
    assert prov.stamp_tree(changed) != prov.stamp_tree(base)
    twin = dataclasses.replace(base, **edit)
    assert prov.stamp_tree(twin) == prov.stamp_tree(changed)
    assert prov.stamp_tree(changed).startswith("tree:")


@pytest.mark.parametrize("static", [False, True], ids=["dynamic", "static"])
def test_stamp_tree_distinguishes_module_types(static):
    """Fails if two module classes with equal fields have the same digest.

    Truth: the module type changes the digest for both dynamic and static
    fields. Two instances of the same class with equal fields stamp equally.
    """

    class Scale(eqx.Module):
        v: float = eqx.field(static=static)

    class Offset(eqx.Module):
        v: float = eqx.field(static=static)

    stamp = prov.stamp_tree(Scale(2.0))
    assert stamp == prov.stamp_tree(Scale(2.0))
    assert stamp != prov.stamp_tree(Offset(2.0))


def test_stamp_tree_includes_namedtuple_type():
    """Fails if a namedtuple omits its type record from the digest.

    Truth: the namedtuple digests its type before its leaf and differs from
    the plain tuple with the same leaf.
    """
    Point = namedtuple("Point", "v")
    name = f"{Point.__module__}.{Point.__qualname__}"
    expected = _tree_digest_by_hand(
        [(".v", np.asarray(2.0))], f"|type|{len(name)}|{name}".encode()
    )
    stamp = prov.stamp_tree(Point(2.0))
    assert stamp != prov.stamp_tree((2.0,))
    assert stamp == expected


def test_stamp_tree_of_a_module_without_static_data_includes_its_type():
    """Fails if a nested module with no static fields omits its type record.

    Truth: the module's key path and type precede its leaves in the hand-built
    preimage, and the plain dict and tuple add no type records.
    """

    class Plain(eqx.Module):
        a: jax.Array
        b: tuple

    a, ones = jnp.arange(3.0), jnp.ones(2)
    tree = {"p": Plain(a, (ones, None))}
    name = f"{Plain.__module__}.{Plain.__qualname__}"
    expected = _tree_digest_by_hand(
        [("['p'].a", np.asarray(a)), ("['p'].b[0]", np.asarray(ones))],
        f"['p']|type|{len(name)}|{name}".encode(),
    )
    assert prov.stamp_tree(tree) == expected


@pytest.mark.parametrize(
    ("static", "kind"),
    [(lambda v: v, "function"), (object(), "object")],
    ids=["callable", "object"],
)
def test_stamp_tree_refuses_static_data_with_no_stable_value(static, kind):
    """Fails if a function or an address-based object is digested.

    Truth: a lambda or a bare object has no value that survives a new process,
    so the digest refuses it with the static-data message naming the label, the
    node path and the field.
    """
    tree = {"k": _WithStatic(jnp.ones(2), note=static)}
    with pytest.raises(
        TypeError, match=rf"static data for 'scene' at .*\.note.*: {kind}"
    ):
        prov.stamp_tree(tree, label="scene")


def test_stamp_tree_is_unknown_under_a_trace_with_static_data():
    """Fails if a traced leaf of a module with static fields raises or digests.

    Truth: the result is ``UNKNOWN`` whatever the static data holds.
    """
    seen = []

    @jax.jit
    def staged(x):
        seen.append(prov.stamp_tree(_WithStatic(x, note=lambda: 0)))
        return x

    staged(jnp.ones(2))
    assert seen == [prov.UNKNOWN]


def test_stamp_tree_matches_an_independent_digest():
    """Fails if the tree digest drops a leaf's key, dtype, shape or bytes.

    Truth: SHA-256 of the stated preimage for a known tree, exact equality.
    """
    tree = {
        "a": np.arange(3, dtype=np.float32),
        "b": (np.eye(2, dtype=np.float32), np.int32(7)),
    }
    expected = _tree_digest_by_hand(
        [
            ("['a']", np.arange(3, dtype=np.float32)),
            ("['b'][0]", np.eye(2, dtype=np.float32)),
            ("['b'][1]", np.asarray(7, dtype=np.int32)),
        ]
    )
    assert prov.stamp_tree(tree) == expected
    assert prov.stamp_tree(jax.tree.map(jnp.asarray, tree)) == (
        prov.stamp_tree(jax.tree.map(np.asarray, tree))
    )


def test_stamp_tree_is_sensitive_to_value_dtype_shape_and_structure():
    """Fails if a one-ULP, dtype, shape, key or sign-of-zero change is not seen.

    Truth: any change of what the digest covers gives a different string.
    """
    base = {"x": np.array([1.0, 2.0]), "y": np.zeros(2)}
    ref = prov.stamp_tree(base)
    ulp = np.nextafter(2.0, 3.0)
    variants = (
        {**base, "x": np.array([1.0, ulp])},
        {**base, "x": np.array([1.0, 2.0], dtype=np.float32)},
        {**base, "x": np.array([[1.0, 2.0]])},
        {**base, "y": np.array([-0.0, 0.0])},
        {"x2": base["x"], "y": base["y"]},
        {"x": base["x"]},
    )
    digests = {prov.stamp_tree(v) for v in variants}
    assert ref not in digests and len(digests) == len(variants)
    assert prov.stamp_tree(dict(base)) == ref
    assert prov.stamp_tree({"k": "a"}) != prov.stamp_tree({"k": "b"})
    with pytest.raises(TypeError, match=r"scene.*'k'"):
        prov.stamp_tree({"k": object()}, label="scene")


@pytest.mark.parametrize(
    ("leaf", "reason"),
    [
        (2**70, "no fixed-width array form"),
        (np.array([object()], dtype=object), "no fixed-width array form"),
        (jax.random.key(0), "typed PRNG key"),
    ],
    ids=["huge-int", "object-array", "typed-key"],
)
def test_stamp_tree_refuses_leaves_with_no_stable_bytes(leaf, reason):
    """Fails if a leaf whose bytes are not a value is digested or raises another error.

    Truth: an object array would digest pointer bytes that change between
    processes, and a typed key has no NumPy form, so both are refused with the
    unsupported-leaf message naming the label and path.
    """
    with pytest.raises(TypeError, match=rf"scene.*'k'.*{reason}"):
        prov.stamp_tree({"k": leaf}, label="scene")


def test_stamp_tree_is_unknown_when_a_leaf_is_traced():
    """Fails if a traced leaf is digested or raises instead of reporting unknown.

    Truth: under a trace the digest cannot be computed, so the result is
    ``UNKNOWN`` and a comparison against a known digest is unverified.
    """
    seen = []

    @jax.jit
    def staged(x):
        seen.append(prov.stamp_tree({"x": x, "y": np.ones(1)}))
        return x

    staged(jnp.ones(2))
    assert seen == [prov.UNKNOWN]
    known = prov.stamp_tree({"x": np.ones(2)})
    result = prov.compare_stamps((("t", known),), (("t", prov.UNKNOWN),))
    assert result.unverified == ("t",)


def test_stamp_words_are_big_endian_sha256_words_and_unknown_is_zero():
    """Fails if the words are not the big-endian reading of the SHA-256 digest.

    Truth: row i is ``sha256(value.encode())`` read as eight big-endian
    unsigned 32-bit words; ``UNKNOWN`` is a row of zeros.
    """
    stamps = (("a", "int:1"), ("b", prov.UNKNOWN))
    words = prov.stamp_words(stamps)
    assert words.shape == (2, prov.DIGEST_WORDS) and words.dtype == np.uint32
    digest = hashlib.sha256(b"int:1").digest()
    expected = [int.from_bytes(digest[4 * i : 4 * i + 4], "big") for i in range(8)]
    assert words[0].tolist() == expected
    assert not words[1].any()
    assert prov.stamp_words(()).shape == (0, prov.DIGEST_WORDS)


def test_check_stamp_words_has_three_outcomes_and_names_the_batch_index():
    """Fails if a mismatch passes, an unknown raises, or the index is lost.

    Truth: known equal rows verify, a zero row on either side in any element is
    unverified, known differing rows raise naming label, index and both rows,
    and a trace reports every label unverified.
    """
    labels = ("scene.a", "scene.b")
    mine = prov.stamp_words((("scene.a", "x:1"), ("scene.b", "x:2")))
    other = prov.stamp_words((("scene.a", "x:3"), ("scene.b", "x:2")))
    kw = {"labels": labels, "what": "record"}
    assert prov.check_stamp_words(mine, mine, **kw) == ()
    unknown = prov.stamp_words((("scene.a", "x:1"), ("scene.b", prov.UNKNOWN)))
    assert prov.check_stamp_words(mine, unknown, **kw) == ("scene.b",)
    stack = np.stack([mine, other])
    assert prov.check_stamp_words(stack, stack, **kw) == ()
    with pytest.raises(prov.StampMismatchError) as caught:
        prov.check_stamp_words(stack, np.stack([mine, mine]), **kw)
    message = str(caught.value)
    hex_other = "".join(f"{int(w):08x}" for w in other[0])
    hex_mine = "".join(f"{int(w):08x}" for w in mine[0])
    assert message.endswith(f"scene.a at batch index (1,) ({hex_other} vs {hex_mine})")
    # a mismatch in one element is not hidden by an unknown in another
    mixed = np.stack([unknown, mine])
    same = np.stack([mine, mine])
    assert prov.check_stamp_words(same, mixed, **kw) == ("scene.b",)
    with pytest.raises(prov.StampMismatchError, match=r"scene\.a"):
        prov.check_stamp_words(stack, mixed, **kw)
    seen = []

    @jax.jit
    def staged(x):
        seen.append(prov.check_stamp_words(x, mine, **kw))
        return x

    staged(jnp.asarray(mine))
    assert seen == [labels]
    with pytest.raises(ValueError, match="expected"):
        prov.check_stamp_words(mine[:1], mine[:1], **kw)
    # two differing labels: the first, in label order, is the one named
    both = prov.stamp_words((("scene.a", "x:9"), ("scene.b", "x:8")))
    with pytest.raises(prov.StampMismatchError, match=r"scene\.a \(") as first:
        prov.check_stamp_words(both, mine, **kw)
    assert "scene.b" not in str(first.value)


def test_check_stamp_words_refuses_float_words():
    """Fails if words scaled by float arithmetic are compared or read as unverified.

    Truth: a float array has lost the bits of a digest word or, scaled to zero,
    would read as unverified; both are refused with ``TypeError``.
    """
    mine = prov.stamp_words((("scene.a", "x:1"),))
    kw = {"labels": ("scene.a",), "what": "record"}
    with pytest.raises(TypeError, match="integer array"):
        prov.check_stamp_words(mine * 1.0, mine, **kw)
    with pytest.raises(TypeError, match="integer array"):
        prov.check_stamp_words(mine, mine * 0.0, **kw)


def _read(labels):
    prov.warn_unverified(labels, what="rates")


def test_warn_unverified_names_labels_blames_the_caller_and_is_silent_when_empty():
    """Fails if an empty result warns, or the warning hides the labels or the caller.

    Truth: the exact message, the category and the file the warning points to.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        prov.warn_unverified((), what="rates")
    with pytest.warns(prov.UnverifiedWarning) as seen:
        _read(("layout", "scene.star"))
    assert (
        str(seen[0].message)
        == "rates has unverified build stamps: layout, scene.star. Build the "
        "product on the host, outside jit, from the owners it is read beside"
    )
    assert seen[0].filename == __file__
    assert issubclass(prov.UnverifiedWarning, UserWarning)
    assert not issubclass(prov.UnverifiedWarning, prov.StampMismatchError)


def _deep_read(labels, depth):
    if depth:
        return _deep_read(labels, depth - 1)
    prov.warn_unverified(
        labels,
        what="rates",
        skip_file_prefixes=(os.path.dirname(__file__) + os.sep,),
    )


def test_skip_file_prefixes_blames_the_first_frame_outside_the_named_files():
    """Fails if the blame depends on call depth, or the message changes.

    Truth: with this file named, the warning cannot point here, so it points at
    the pytest frame that called the test, at any depth.
    """
    with pytest.warns(prov.UnverifiedWarning) as shallow:
        _deep_read(("layout",), 0)
    with pytest.warns(prov.UnverifiedWarning) as deep:
        _deep_read(("layout",), 5)
    assert shallow[0].filename == deep[0].filename != __file__
    assert str(shallow[0].message) == str(deep[0].message)


class _Warns(eqx.Module):
    a: int

    def __check_init__(self):
        prov.warn_unverified(
            ("layout",),
            what="rates",
            skip_file_prefixes=(os.path.dirname(__file__) + os.sep,),
        )


def test_skip_file_prefixes_blames_the_first_outside_frame_not_one_further():
    """Fails if the default level skips past the first frame outside the named files.

    Truth: an equinox constructor frame sits between this file and the check, and
    with only this directory named it is the frame the warning must blame.
    """
    with pytest.warns(prov.UnverifiedWarning) as seen:
        _Warns(1)
    assert os.path.dirname(eqx.__file__) in seen[0].filename


def test_unverified_warning_becomes_an_error_under_a_strict_filter():
    """Fails if the strict run cannot turn the warning into an exception.

    Truth: the filter alone raises, with no keyword.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error", prov.UnverifiedWarning)
        with pytest.raises(prov.UnverifiedWarning, match=r"scene\.star"):
            _read(("scene.star",))


def test_absent_is_a_known_value():
    """``ABSENT`` is known: it matches itself, differs from a value, and ``None``
    stays unknown.

    Truth: a fact the product does not have is not a fact that cannot be
    verified; the comparison, the check and the digest words all treat it as
    a value, while UNKNOWN is unverified against anything.
    """
    absent = prov.build_stamps(a=prov.ABSENT, b=prov.ABSENT, c=prov.ABSENT, d=None)
    assert dict(absent)["a"] == prov.ABSENT != prov.UNKNOWN
    assert dict(absent)["d"] == prov.UNKNOWN
    other = prov.build_stamps(a=prov.ABSENT, b=1.0, c=None, d=prov.ABSENT)
    result = prov.compare_stamps(absent, other)
    assert result.matched == ("a",)
    assert result.mismatched == (("b", prov.ABSENT, "f64:0x1.0000000000000p+0"),)
    assert result.unverified == ("c", "d")
    assert prov.check_stamps(absent, absent, what="p", labels=("a", "b")) == ()
    with pytest.raises(prov.StampMismatchError, match="b"):
        prov.check_stamps(absent, other, what="p", labels=("b",))
    words = prov.stamp_words(absent)
    assert words[0].any() and not words[3].any()
    assert (words[0] == words[1]).all()
    assert (
        prov.check_stamp_words(words[:2], words[:2], labels=("a", "b"), what="p") == ()
    )


def test_absent_is_not_an_ordinary_string():
    """A string fact named ``absent`` is a value, never the absent sentinel.

    Truth: only ``ABSENT`` stamps as the absent word; ``stamp_value`` of any
    plain string is prefixed, so no ordinary input can claim "not present".
    """
    assert prov.stamp_value("absent") == "str:absent" != prov.ABSENT
    assert prov.stamp_value(prov.ABSENT) == prov.ABSENT
    named = prov.build_stamps(instrument="absent")
    sentinel = prov.build_stamps(instrument=prov.ABSENT)
    assert named != sentinel
    with pytest.raises(prov.StampMismatchError, match="instrument"):
        prov.check_stamps(named, sentinel, what="p")


def test_identity_coverage():
    """Fails if typed leaf bytes and static structure cannot be checked separately."""
    base = _WithStatic(jnp.ones(2))
    values = dataclasses.replace(base, x=jnp.zeros(2))
    structure = dataclasses.replace(base, knots=HostGrid([1, 2]))
    for coverage in ("structure", "values", "full"):
        stamp = partial(prov.stamp_tree, coverage=coverage)
        assert (stamp(base) == stamp(values)) == (coverage == "structure")
        assert (stamp(base) == stamp(structure)) == (coverage == "values")
        assert stamp({"a": base}) != stamp({"b": base})
        assert stamp(base, label="a") != stamp(base, label="b")
    geometry = dataclasses.replace(base, geometry=_Geometry((3, 2), _Band(0.0, 1.0)))
    assert prov.stamp_tree(base, coverage="structure") != prov.stamp_tree(
        geometry, coverage="structure"
    )
    full = partial(prov.stamp_tree, coverage="full")
    assert full(base) != prov.stamp_tree(base)
    assert len({full(x) for x in ([], (), {}, None, {"a": None}, {"a": []})}) == 6
    assert full({1: "a", "1": "b"}) == full({"1": "b", 1: "a"})
    assert full({1: "a"}) != full({"1": "a"})
    assert full(("a,b", "c")) != full(("a", "b,c"))
    assert full(jnp.asarray(1.0)) != full(jnp.ones(()))
    assert full(np.array([1], ">i4")) != full(np.array([1], "<i4"))
    key = jax.random.key(0)
    assert full(key) != full(jax.random.key_data(key))
    assert full(key) != full(jax.random.key(1))
    assert full(dataclasses.replace(base, note=prov.ABSENT)) != full(
        dataclasses.replace(base, note="absent")
    )
    seen = []

    def trace(x):
        seen.append(full(dataclasses.replace(base, note=_Band(1.0, x))))
        return x

    jax.eval_shape(trace, base.x)
    assert seen == [prov.UNKNOWN]


def test_stamp_restart():
    """Fails if a callable lacks a version or the digest depends on process state."""
    stamp = partial(prov.stamp_tree, coverage="full", label="example")
    facts = {1: prov.stamp_value, "key": jax.random.key(0), "empty": ()}
    expected = stamp(facts, producer_version="1")
    child = """
import jax
from hwoutils import provenance as p
facts = {"key":jax.random.key(0), "empty":(), 1:p.stamp_value}
print(p.stamp_tree(facts,coverage="full",label="example",producer_version="1"))
"""
    assert (
        subprocess.check_output([sys.executable, "-c", child], text=True).strip()
        == expected
    )
    assert stamp(facts, producer_version="2") != expected
    assert stamp({**facts, 1: prov.stamp_tree}, producer_version="1") != expected
    with pytest.raises(TypeError, match="producer_version"):
        stamp(facts)

    def closure():
        return facts

    for unknown in (lambda: 0, closure, partial(prov.stamp_value, label="x")):
        with pytest.raises(TypeError, match="identity"):
            stamp(unknown, producer_version="1")
