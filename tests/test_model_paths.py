"""Dotted model paths: ``[k]`` indexes a tuple or list, never an array axis."""

import re
from types import MappingProxyType
from typing import ClassVar, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

from hwoutils.leaves import as_float_leaf
from hwoutils.model_paths import (
    ancestors,
    apply_writes,
    assign,
    assign_many,
    canonical_path,
    join,
    paths_overlap,
    resolve,
)


class _Planet(eqx.Module):
    radius: jnp.ndarray


class _Model(eqx.Module):
    planets: tuple
    names: list


def _model():
    return _Model(
        planets=(_Planet(jnp.array([1.0, 2.0])), _Planet(jnp.array([3.0, 4.0]))),
        names=["a", "b"],
    )


def test_resolve_indexes_tuple_and_list():
    """Fails if a tuple or list element cannot be read through ``[k]``."""
    model = _model()
    assert resolve(model, "planets[1].radius") is model.planets[1].radius
    assert resolve(model, "names[1]") == "b"


def test_assign_replaces_tuple_element():
    """Fails if assign does not replace the addressed node only."""
    new = assign(_model(), "planets[0].radius", jnp.array([9.0, 9.0]))
    assert float(new.planets[0].radius[0]) == 9.0
    assert float(new.planets[1].radius[0]) == 3.0


@pytest.mark.parametrize("path", ["planets[0].radius[0]", "planets[0].radius[1]"])
def test_array_axis_index_is_refused_with_the_path(path):
    """Fails if an array-axis index is accepted by resolve or assign."""
    with pytest.raises(ValueError, match="tuple or list, not an array axis") as err:
        resolve(_model(), path)
    assert path in str(err.value)
    with pytest.raises(ValueError, match="tuple or list, not an array axis"):
        assign(_model(), path, jnp.asarray(0.0))


class _Shift(eqx.Module):
    shift: jax.Array = eqx.field(converter=as_float_leaf)


class _Stage(eqx.Module):
    name: str | int = eqx.field(static=True)
    op: _Shift


class _Group(NamedTuple):
    entrance: _Stage
    stop: _Stage
    exit: _Stage

    @property
    def name(self):
        return "inner"


class _NamedModel(eqx.Module):
    stages: tuple
    groups: tuple
    invalid_names: list
    unnamed: tuple
    count: jax.Array
    optional: object = None
    spare: object = None


@pytest.fixture(scope="module")
def named_model():
    return _NamedModel(
        stages=(
            _Stage("clear", _Shift(1.0)),
            _Stage("mask", _Shift(2.0)),
            _Stage("mask_extra", _Shift(3.0)),
        ),
        groups=(
            (_Shift(4.0),),
            _Group(
                _Stage("a", _Shift(5.0)),
                _Stage("b", _Shift(6.0)),
                _Stage("c", _Shift(7.0)),
            ),
        ),
        invalid_names=[
            _Stage(name, _Shift(8.0)) for name in ("bad name", "3", "dup", "dup", "", 7)
        ],
        unnamed=(_Shift(9.0),),
        count=jnp.asarray(3, dtype="int32"),
    )


def test_named_resolution_preserves_element_identity(named_model):
    """Fails if a name resolves by prefix or unwraps an element.

    Truth: exact object identity to the fixture's own nodes and prefixes.
    """
    model = named_model
    assert resolve(model, "stages[mask]") is model.stages[1]
    assert resolve(model, "stages[1]") is model.stages[1]
    assert resolve(model, "stages[mask].op.shift") is model.stages[1].op.shift
    assert resolve(model, "groups[inner][2].op") is model.groups[1][2].op
    path = "groups[inner][2].op.shift"
    assert tuple(ancestors(model, path))[-1][0] == "groups[inner][2].op"
    assert tuple(ancestors(model, path))[-1][1] is model.groups[1][2].op


def test_name_key_refusals_and_numeric_precedence(named_model):
    """Fails if invalid names resolve or digit-only keys address names.

    Truth: exact grammar, case, ambiguity and lookup error contract.
    """
    model = named_model
    missing = "stages[missing]"
    with pytest.raises(ValueError, match=re.escape(missing)) as error:
        resolve(model, missing)
    assert all(name in str(error.value) for name in ("clear", "mask", "mask_extra"))
    duplicate = "invalid_names[dup]"
    with pytest.raises(ValueError, match=re.escape(duplicate) + ".*ambiguous"):
        resolve(model, duplicate)
    for path in (
        "stages[mask].op.shift[mask]",
        "unnamed[clear]",
        "stages[]",
        "invalid_names[bad name]",
        "stages[MASK]",
    ):
        with pytest.raises(ValueError, match=re.escape(path)):
            resolve(model, path)
    assert resolve(model, "invalid_names[0]") is model.invalid_names[0]
    assert model.invalid_names[1].name == "3"
    assert resolve(model, "invalid_names[3]") is model.invalid_names[3]


def test_canonical_path_normalizes_aliases_with_traced_leaves(named_model):
    """Fails if aliases remain in the canonical spelling or tracing reads a value.

    Truth: exact paths written by hand and the corresponding fixture leaf.
    """
    path = "groups[inner][02].op.shift"
    expected = "groups[1][2].op.shift"
    assert canonical_path(named_model, path) == expected
    assert canonical_path(named_model, expected) == expected
    assert canonical_path(named_model, "stages[01].op.shift") == "stages[1].op.shift"

    @jax.jit
    def resolve_canonical(model):
        canonical = canonical_path(model, path)
        assert canonical == expected
        return resolve(model, canonical)

    assert resolve_canonical(named_model) == named_model.groups[1][2].op.shift


def test_a_key_selects_an_entry_of_a_mapping(named_model):
    """Fails if an entry is missed, taken for a member, or two keys pass for one.

    Truth: exact identity with the entries, and hand-written canonical paths.
    """
    inner = {"f444w": named_model, 7: "seven", "2.1 um": "a dot", "3": "a", 3: "b"}
    model = _Model(planets=({"jwst": MappingProxyType(inner)},), names=[])
    path = "planets[0][jwst][f444w].stages[mask].op.shift"
    assert resolve(model, path) is named_model.stages[1].op.shift
    plain = "planets[0][jwst][f444w].stages[1].op.shift"
    assert canonical_path(model, path) == plain and paths_overlap("planets[0]", plain)
    assert resolve(model, "planets[0][jwst][7]") == "seven"
    assert (
        canonical_path(model, "planets[0][jwst][2.1 um]") == "planets[0][jwst][2.1 um]"
    )
    assert resolve({"jwst": model}, "[jwst].names") is model.names
    assert [p for p, _ in ancestors({"a": [1]}, "[a][0]")] == ["", "[a]"]
    for bad, words in (
        ("planets[0][hst]", "keys present: \\['jwst'\\]"),
        ("planets[0][jwst][07]", "no key '07'"),
        ("planets[0][jwst][3]", "ambiguous"),
        ("planets[0][jwst][f444w", "malformed"),
        ("planets[0][jwst]f444w", "malformed"),
    ):
        with pytest.raises(ValueError, match=words):
            resolve(model, bad)


def test_an_entry_of_a_mapping_is_replaced_alone(named_model):
    """Fails if a write into a mapping is lost, reaches another entry or adds one."""
    model = _Model(planets=(), names={"a": named_model, "b": named_model})
    path = "names[a].stages[mask].op.shift"
    new = assign_many(model, {path: 5.0, "names[b]": None}, convert=True)
    assert resolve(new, path) == 5.0 and new.names["b"] is None
    assert list(new.names) == ["a", "b"]
    assert resolve(model, path) == 2.0 and model.names["b"] is named_model
    with pytest.raises(ValueError, match="no key 'c'"):
        assign(model, "names[c]", 1.0)
    with pytest.raises(ValueError, match="overlap"):
        assign_many(model, {"names[a]": 1.0, path: 2.0})


def test_assign_preserves_raw_values_and_applies_an_opt_in_field_converter(
    named_model, precision
):
    """Fails if raw writes cast values or conversion runs for a sequence member.

    Truth: exact Python type and the dtype of the fixture's field converter.
    """
    path = "stages[mask].op.shift"
    raw = resolve(assign(named_model, path, 5.0), path)
    assert type(raw) is float and raw == 5.0
    converted = resolve(assign(named_model, path, 5.0, convert=True), path)
    assert isinstance(converted, jax.Array)
    assert converted.dtype == precision and not converted.weak_type and converted == 5.0
    replaced = assign(named_model, "stages[mask]", 5.0, convert=True)
    assert type(replaced.stages[1]) is float and replaced.stages[1] == 5.0


def test_assign_populates_and_clears_a_structural_none(named_model):
    """Fails if None cannot be selected or a second slot is also updated.

    Truth: exact equality of the untouched tree and the restored tree.
    """
    value = named_model.stages[1].op.shift
    populated = assign(named_model, "optional", value)
    assert populated.optional is value and populated.spare is None
    assert populated.stages[1].op.shift is value
    assert eqx.tree_equal(assign(populated, "optional", None), named_model)


def test_assign_many_validates_and_updates_against_the_original_tree(named_model):
    """Fails if aliases overlap or one write changes another write's selector.

    Truth: exact sequential parity for disjoint writes, explicit original
    indices for interacting names, and exact overlap and atomicity contracts.
    """
    model = named_model
    first, second = "stages[clear].op.shift", "stages[mask].op.shift"
    assert eqx.tree_equal(
        assign_many(model, {first: 11.0, second: 12.0}),
        assign(assign(model, first, 11.0), second, 12.0),
    )
    assert assign_many(model, {}) is model
    assert assign_many(model, {"": 13.0}) == 13.0
    converted = assign_many(model, {first: 11.0, "optional": 12.0}, convert=True)
    assert resolve(converted, first).dtype == resolve(model, first).dtype
    assert converted.optional == 12.0 and converted.spare is None
    for a, b in (
        ("stages[1]", "stages[mask]"),
        ("stages[01]", "stages[1]"),
        ("stages[mask]", second),
        ("", first),
    ):
        with pytest.raises(ValueError) as error:
            assign_many(model, {a: 1.0, b: 2.0})
        assert repr(a) in str(error.value) and repr(b) in str(error.value)

    original = resolve(model, first)
    with pytest.raises(ValueError, match=re.escape("stages[]")):
        assign_many(model, {first: 11.0, "stages[]": 12.0})
    assert resolve(model, first) is original

    # This replacement introduces a second "mask"; the original selects index 1.
    replacement = _Stage("mask", model.stages[0].op)
    result = assign_many(model, {"stages[0]": replacement, second: 12.0})
    assert eqx.tree_equal(result.stages[0], replacement)
    assert result.stages[1].op.shift == 12.0


def test_atomic_writes(named_model):
    """Fails if aliases, scope escapes or insertion order permit an overwrite."""
    model = named_model
    scope = ("stages[mask].op", "optional")
    write = "stages[1].op.shift"

    def apply(writes):
        return apply_writes(model, writes, scope=scope, conversion="prepared")

    assert apply({}) is model
    assert apply_writes(model, {"": None}, scope=("",), conversion="prepared") is None
    left = apply({write: 4.0, "optional": 5})
    right = apply({"optional": 5, write: 4.0})
    assert eqx.tree_equal(left, right)
    assert resolve(left, write) == 4 and left.optional == 5 and left.spare is None
    for other in ("stages[mask].op.shift", "stages[mask].op"):
        for a, b in ((write, other), (other, write)):
            with pytest.raises(ValueError, match="overlap"):
                apply({a: 1, b: 2})
    for escaped in ("stages[1]", "stages[mask_extra].op"):
        with pytest.raises(ValueError, match="outside"):
            apply({escaped: 1})


def test_destination_conversion(named_model, precision):
    """Fails if subtree writes widen existing leaves or lose a fit derivative."""
    node = {"real": jnp.float32(1), "nested": (jnp.complex64(1j),)}
    model = assign(named_model, "optional", node)

    def replace(x):
        value = {"nested": (x * 1j,), "real": x, "new": 2.0}
        return apply_writes(
            model, {"optional": value}, scope=("optional",), conversion="destination"
        ).optional

    x = jnp.asarray(3, dtype=precision)
    result, tangent = jax.jvp(replace, (x,), (jnp.ones_like(x),))
    assert result["nested"][0].dtype == jnp.complex64
    assert result["real"].dtype == jnp.float32
    assert result["new"].dtype == precision
    assert tangent["nested"][0] == 1j and tangent["real"] == 1
    assert tangent["new"] == 0


class _Star(eqx.Module):
    mass_Msun: jnp.ndarray


class _Scene(eqx.Module):
    star: _Star
    planets: tuple


def _scene():
    return _Scene(_Star(jnp.asarray(1.0)), (jnp.asarray(2.0), jnp.asarray(3.0)))


def test_resolve_reads_attributes_and_tuple_indices():
    """Fails if a dotted path or a tuple index is read wrongly."""
    model = _scene()
    assert resolve(model, "star.mass_Msun") == 1.0
    assert resolve(model, "planets[1]") == 3.0
    assert resolve(model, "star") is model.star


def test_resolve_refuses_malformed_paths():
    """Fails if a path with an empty step or a bare index is accepted."""
    for path in ("star..mass_Msun", "[0]", "planets[x]", ".star"):
        with pytest.raises(ValueError, match="malformed"):
            resolve(_scene(), path)


def test_assign_replaces_one_node_and_leaves_the_rest():
    """Fails if assign mutates the model or moves another leaf."""
    model = _scene()
    new = assign(assign(model, "star.mass_Msun", jnp.asarray(5.0)), "planets[0]", 7.0)
    assert new.star.mass_Msun == 5.0 and new.planets[0] == 7.0
    assert new.planets[1] == 3.0 and model.star.mass_Msun == 1.0


def test_paths_overlap_matches_whole_nodes_only():
    """Fails if a path prefix is confused with a longer name."""
    assert paths_overlap("dynamics.orbits", "dynamics.orbits")
    assert paths_overlap("dynamics.orbits", "dynamics.orbits[0].ex")
    assert paths_overlap("dynamics.frame.dist_pc", "dynamics.frame")
    assert not paths_overlap("dynamics.orbits", "dynamics.orbits_extra")
    assert not paths_overlap("planets[0].Rp_Rearth", "planets[1].Rp_Rearth")


def test_the_empty_path_is_the_model_and_overlaps_everything():
    """Fails if the empty path does not read, replace or overlap as the model root."""
    model = _scene()
    assert resolve(model, "") is model
    assert assign(model, "", 5) == 5
    assert paths_overlap("", "star.mass_Msun") and paths_overlap("planets[0]", "")
    assert paths_overlap("", "")


def test_join_handles_empty_and_indexed_segments():
    """Fails if a join leaves a stray dot or drops a segment."""
    assert join("", "star.mass_Msun") == "star.mass_Msun"
    assert join("scene", "") == "scene"
    assert join("", "") == ""
    assert join("planets", "[1].mass") == "planets[1].mass"
    assert join("scene", "star.mass") == "scene.star.mass"
    model = _scene()
    assert resolve(model, join("", join("planets", "[1]"))) == 3.0


class _Derived(eqx.Module):
    x: jnp.ndarray


class _TiedNode(eqx.Module):
    """``b`` is derived from ``a``: a free ``a`` needs a writer of ``b`` reading it."""

    tied_fields: ClassVar[MappingProxyType] = MappingProxyType({"b": ("a",)})
    a: jnp.ndarray
    b: _Derived


class _Parent(eqx.Module):
    node: _TiedNode


def _tied():
    return _TiedNode(jnp.asarray(1.0), _Derived(jnp.asarray(2.0)))


def test_ancestors_start_at_the_root_and_stop_before_the_path():
    """Fails if the root or an indexed step is skipped, or the path is yielded."""
    model = _Parent(_tied())
    assert [p for p, _ in ancestors(model, "node.b.x")] == ["", "node", "node.b"]
    assert next(ancestors(model, "node.b.x"))[1] is model
    assert list(ancestors(model, "")) == []
    found = [p for p, _ in ancestors(_scene(), "planets[1]")]
    assert found == ["", "planets"]
