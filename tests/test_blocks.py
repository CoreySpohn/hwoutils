"""Model paths and the block base: reading, writing, refusal and order."""

import re
from types import MappingProxyType
from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

from hwoutils.blocks import (
    AbstractBlock,
    Tie,
    block_order,
    check_ties,
    check_writers,
    resolve_blocks,
)
from hwoutils.model_paths import ancestors, assign, join, paths_overlap, resolve


class _Star(eqx.Module):
    mass_Msun: jnp.ndarray


class _Model(eqx.Module):
    star: _Star
    planets: tuple


def _model():
    return _Model(_Star(jnp.asarray(1.0)), (jnp.asarray(2.0), jnp.asarray(3.0)))


def test_resolve_reads_attributes_and_tuple_indices():
    """Fails if a dotted path or a tuple index is read wrongly."""
    model = _model()
    assert resolve(model, "star.mass_Msun") == 1.0
    assert resolve(model, "planets[1]") == 3.0
    assert resolve(model, "star") is model.star


def test_resolve_refuses_malformed_paths():
    """Fails if a path with an empty step or a bare index is accepted."""
    for path in ("star..mass_Msun", "[0]", "planets[x]", ".star"):
        with pytest.raises(ValueError, match="malformed"):
            resolve(_model(), path)


def test_assign_replaces_one_node_and_leaves_the_rest():
    """Fails if assign mutates the model or moves another leaf."""
    model = _model()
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


class _Block(AbstractBlock):
    owns: str = eqx.field(static=True)
    reads: tuple[str, ...] = eqx.field(static=True, default=())
    writes: tuple[str, ...] = eqx.field(static=True, default=())
    coordinate_names: tuple[str, ...] = eqx.field(static=True, default=("a", "b"))

    def forward(self, x, model):
        return {}

    def inverse(self, model):
        return {}

    def log_prob(self, x, model):
        return jnp.zeros(())

    def sample(self, key, model):
        return {}

    def same_layout(self, other):
        return type(other) is type(self) and other.owns == self.owns

    def same_map(self, other):
        return self.same_layout(other)


def _orbit():
    return _Block("dynamics.orbits", ("dynamics.star.mass_Msun",), ("dynamics.orbits",))


def _mass():
    return _Block("dynamics.star.mass_Msun", (), ("dynamics.star.mass_Msun",))


def test_a_block_must_define_its_contract():
    """Fails if a block missing a method (same_layout included) can be built."""

    class NoLayout(_Block):
        same_layout = AbstractBlock.same_layout

    with pytest.raises(TypeError, match="same_layout"):
        NoLayout("a")

    class Incomplete(AbstractBlock):
        owns: str = "a"

    with pytest.raises(TypeError):
        Incomplete()


def test_two_writers_of_one_path_are_refused():
    """Fails if two entries may write one path, or a key is not the owned node."""
    orbit, mass = _orbit(), _mass()
    check_writers({"dynamics.orbits": orbit})
    check_writers({"dynamics.orbits": orbit}, leaf_paths=["dynamics.star.mass_Msun"])
    with pytest.raises(ValueError, match=r"dynamics\.orbits.*two writers"):
        check_writers({"dynamics.orbits": orbit}, leaf_paths=["dynamics.orbits.ex"])
    two = _Block("dynamics.orbits", writes=("dynamics.orbits", mass.owns))
    with pytest.raises(ValueError, match=r"dynamics\.star\.mass_Msun.*two writers"):
        check_writers({"dynamics.orbits": two, mass.owns: mass})
    with pytest.raises(ValueError, match="must be keyed by the path it owns"):
        check_writers({"orbits": orbit})


def test_blocks_run_after_the_blocks_that_write_what_they_read():
    """Fails if a reader precedes its writer or ready blocks lose mapping order."""
    orbit, mass = _orbit(), _mass()
    expected = (mass.owns, "dynamics.orbits")
    assert block_order({"dynamics.orbits": orbit, mass.owns: mass}) == expected
    assert block_order({mass.owns: mass, "dynamics.orbits": orbit}) == expected
    # Once mass runs, orbit wins the tie with the already ready block.
    other = _Block("other", writes=("other",))
    blocks = {block.owns: block for block in (orbit, mass, other)}
    assert block_order(blocks) == (*expected, other.owns)


def test_a_read_cycle_is_refused():
    """Fails if two blocks reading each other's writes are ordered."""
    a = _Block("a", ("b",), ("a",))
    b = _Block("b", ("a",), ("b",))
    with pytest.raises(ValueError, match="cycle"):
        block_order({"a": a, "b": b})


def test_a_block_defaults_to_no_periods_walls_or_optional_maps():
    """Fails if a plain block claims a period, wall, unit-cube map or colouring."""
    block = _orbit()
    assert block.walls == ()
    assert block.periods == (None, None)
    assert block.unit_size is None
    assert block.has_colouring is False
    with pytest.raises(NotImplementedError, match="no unit-cube map"):
        block.from_unit(jnp.zeros(1), _model())
    with pytest.raises(NotImplementedError, match="_Block has no Gaussian colouring"):
        block.coloured({"a": jnp.zeros(()), "b": jnp.zeros(())}, _model())


def test_periods_are_static_and_aligned_with_the_coordinate_names():
    """Fails if a subclass cannot declare periods aligned with its names."""

    class Wrapped(_Block):
        @property
        def periods(self):
            return (None, 6.283185307179586)

    block = Wrapped("a", coordinate_names=("x", "phase"))
    assert dict(zip(block.coordinate_names, block.periods, strict=True)) == {
        "x": None,
        "phase": 6.283185307179586,
    }


def test_the_empty_path_is_the_model_and_overlaps_everything():
    """Fails if the empty path does not read, replace or overlap as the model root."""
    model = _model()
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
    model = _model()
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


@pytest.mark.parametrize("prefix", ["node", ""], ids=["under-a-parent", "at-the-root"])
def test_tied_fields_refuse_a_path_inside_and_a_lone_source(prefix):
    """Fails if a tie can be broken by a path inside the derived field or a lone source.

    The toy node declares ``b`` derived from ``a``. Refused: a law inside ``b``, a law
    on ``a`` alone, a block keyed inside ``b``, a law on ``a`` beside an entry that
    writes ``b`` without reading ``a``. Accepted: ``a`` with a block that writes ``b``
    and reads ``a``, a block that owns ``b``, a block that writes the node whole. Each
    case runs with the node under a parent and as the model itself (the root is an
    ancestor).
    """
    model = _Parent(_tied()) if prefix else _tied()
    a, b, bx = (join(prefix, p) for p in ("a", "b", "b.x"))
    with pytest.raises(ValueError, match=r"inside .*tied together.*block"):
        check_ties(model, {bx: (bx,)})
    with pytest.raises(ValueError, match=r"source of .*no entry that reads it.*block"):
        check_ties(model, {a: (a,)})
    with pytest.raises(ValueError, match=r"inside .*tied together"):
        check_ties(model, {bx: (bx, a)})
    with pytest.raises(ValueError, match=r"source of .*no entry that reads it"):
        check_ties(model, {a: (a,), b: (b,)})
    with pytest.raises(ValueError, match=r"source of .*no entry that reads it"):
        check_ties(model, {a: (a,), "blk": (b,)}, reads={"blk": (bx,)})
    check_ties(model, {a: (a,), "blk": (b,)}, reads={"blk": (a,)})
    check_ties(model, {b: (b,)})
    check_ties(model, {prefix: (prefix,)})


def test_ancestors_start_at_the_root_and_stop_before_the_path():
    """Fails if the root or an indexed step is skipped, or the path is yielded."""
    model = _Parent(_tied())
    assert [p for p, _ in ancestors(model, "node.b.x")] == ["", "node", "node.b"]
    assert next(ancestors(model, "node.b.x"))[1] is model
    assert list(ancestors(model, "")) == []
    found = [p for p, _ in ancestors(_model(), "planets[1]")]
    assert found == ["", "planets"]


class _NamedTiedNode(_TiedNode):
    name: str = eqx.field(static=True)


class _NamedParent(eqx.Module):
    nodes: tuple[_NamedTiedNode, ...]


@pytest.fixture(scope="module")
def named_parent():
    node = _tied()
    return _NamedParent(
        (
            _NamedTiedNode(node.a, node.b, "first"),
            _NamedTiedNode(node.a, node.b, "second"),
        )
    )


def test_block_checks_compare_aliases_with_a_model(named_parent):
    """Fails if aliases hide a second writer or a read dependency.

    Truth: exact canonical overlap of index and name paths.
    """
    named, indexed = "nodes[first].a", "nodes[0].a"
    reader_path = "nodes[second].a"
    writer = _Block(indexed, writes=(indexed,))
    alias_writer = _Block(named, writes=(named,))
    both = {indexed: writer, named: alias_writer}
    check_writers(both)
    check_writers({indexed: writer}, leaf_paths=(named,))
    check_writers({named: writer}, model=named_parent)
    for blocks, leaves in ((both, ()), ({indexed: writer}, (named,))):
        with pytest.raises(ValueError, match="two writers") as error:
            check_writers(blocks, leaf_paths=leaves, model=named_parent)
        assert indexed in str(error.value) and named in str(error.value)
    reader = _Block(reader_path, reads=(named,), writes=(reader_path,))
    along = {reader_path: reader, indexed: writer}
    assert block_order(along) == (reader_path, indexed)
    assert block_order(along, model=named_parent) == (indexed, reader_path)


def test_check_ties_follows_name_keys_and_canonical_reads(named_parent):
    """Fails if an alias permits a write inside a tie or hides a covering read.

    Truth: exact derived-field rule declared on the named fixture node.
    """
    inside = "nodes[first].b.x"
    with pytest.raises(ValueError, match=re.escape(inside) + ".*tied together"):
        check_ties(named_parent, {inside: (inside,)})
    writes = {"source": ("nodes[first].a",), "derived": ("nodes[0].b",)}
    check_ties(named_parent, writes, reads={"derived": ("nodes[00].a",)})


class _Gauss(eqx.Module):
    """A minimal scalar-event law with the distribution interface a Tie reads."""

    mean: jnp.ndarray
    scale: float = 0.5
    event_dim = 0
    bounds = "real"

    def support(self):
        return jnp.full_like(self.mean, -jnp.inf), jnp.full_like(self.mean, jnp.inf)

    def log_prob(self, value):
        return -0.5 * ((value - self.mean) / self.scale) ** 2

    def coloured(self, u):
        return self.mean + self.scale * u

    def sample(self, key, sample_shape=()):
        shape = (*sample_shape, *self.mean.shape)
        return self.coloured(jax.random.normal(key, shape))


def test_block_can_forward_colouring_to_a_model_dependent_law():
    """Fails if the block drops the location read from the model."""

    class GaussianBlock(_Block):
        @property
        def has_colouring(self):
            return True

        def coloured(self, u, model):
            law = _Gauss(resolve(model, self.owns))
            return {"a": law.coloured(u["a"])}

    block = GaussianBlock("star.mass_Msun", coordinate_names=("a",))
    assert block.has_colouring is True
    u = {"a": jnp.asarray(0.5)}
    model = _model()
    assert block.coloured(u, model) == {"a": 1.25}
    assert block.coloured(u, assign(model, block.owns, 2.0)) == {"a": 2.25}


class _Leaves(eqx.Module):
    cams: tuple


def _tie_model(first=0.9, second=0.9, shape=()):
    return _Leaves(
        (
            jnp.full(shape, first),
            jnp.full(shape, second),
            jnp.full(shape, 0.5),
        )
    )


def _tie(shape=(), **kwargs):
    law = _Gauss(jnp.full(shape, 1.0))
    return Tie("cams[0]", ("cams[1]",), law, **kwargs)


def test_tie_forward_writes_the_value_to_every_path():
    """Fails if the value reaches only the owned path, or reaches a path not tied.

    Truth: exact copies of the coordinate on ``writes`` and nothing else.
    """
    tie = Tie("cams[0]", ["cams[1]"], _Gauss(jnp.asarray(1.0)))
    assert tie.writes == ("cams[0]", "cams[1]") and tie.reads == ()
    model = _tie_model()
    written = tie.forward({"value": jnp.asarray(1.25)}, model)
    assert set(written) == {"cams[0]", "cams[1]"}
    for path, value in written.items():
        model = assign(model, path, value)
    assert [float(leaf) for leaf in model.cams] == [1.25, 1.25, 0.5]
    with pytest.raises(ValueError, match="shape"):
        tie.forward({"value": jnp.ones(3)}, model)


def test_tie_inverse_reads_the_owned_leaf_and_refuses_unequal_leaves():
    """Fails if inverse accepts a model whose tied leaves differ.

    Truth: the shared value on equal leaves; a refusal, or NaN under a trace.
    """
    tie = _tie()
    assert float(tie.inverse(_tie_model())["value"]) == pytest.approx(0.9)
    unequal = _tie_model(0.9, 0.8)
    with pytest.raises(ValueError, match="different values"):
        tie.inverse(unequal)
    with pytest.raises(ValueError, match="different values"):
        jax.eval_shape(lambda: tie.inverse(unequal))
    assert not jnp.isfinite(jax.jit(lambda m: tie.inverse(m)["value"])(unequal))
    assert jnp.isfinite(jax.jit(lambda m: tie.inverse(m)["value"])(_tie_model()))
    with pytest.raises(ValueError, match="shape"):
        tie.inverse(_Leaves((jnp.zeros(()), jnp.zeros(2), jnp.zeros(()))))


def test_tie_round_trips_an_array_leaf_and_samples_its_shape():
    """Fails if the density, draw or round trip ignore the leaf shape.

    Truth: sum of the law over the leaf; one independent draw per element.
    """
    tie = _tie(shape=(3,))
    model = _tie_model(shape=(3,))
    x = tie.inverse(model)
    assert x["value"].shape == (3,)
    assert float(tie.log_prob(x, model)) == pytest.approx(3 * -0.5 * (0.1 / 0.5) ** 2)
    draw = tie.sample(jax.random.key(0), model)["value"]
    assert draw.shape == (3,) and len(set(map(float, draw))) == 3
    scalar = Tie("cams[0]", ("cams[1]",), _Gauss(jnp.asarray(1.0)))
    assert scalar.sample(jax.random.key(0), model)["value"].shape == (3,)


def test_tie_is_refused_when_it_is_not_a_tie():
    """Fails if an empty, repeated or vector-event tie can be built."""
    law = _Gauss(jnp.asarray(1.0))
    with pytest.raises(ValueError, match="at least one"):
        Tie("cams[0]", (), law)
    with pytest.raises(ValueError, match="twice"):
        Tie("cams[0]", ("cams[0]",), law)
    vector = _Gauss(jnp.ones(2))
    object.__setattr__(vector, "event_dim", 1)
    with pytest.raises(ValueError, match="scalar events"):
        Tie("cams[0]", ("cams[1]",), vector)


def test_tie_claims_every_path_and_compares_by_layout():
    """Fails if a second entry on a tied path is allowed or layouts compare wrongly.

    Truth: the writers check names the tied path; layout is type, owns and also.
    """
    tie = _tie()
    with pytest.raises(ValueError, match=r"cams\[1\].*two writers"):
        check_writers({"cams[0]": tie}, leaf_paths=["cams[1]"])
    other = _Block("cams[1]", writes=("cams[1]",))
    with pytest.raises(ValueError, match=r"cams\[1\].*two writers"):
        check_writers({"cams[0]": tie, "cams[1]": other})
    assert tie.same_layout(Tie("cams[0]", ("cams[1]",), _Gauss(jnp.asarray(2.0))))
    assert not tie.same_layout(Tie("cams[0]", ("cams[2]",), tie.law))
    assert not tie.same_layout(other)
    assert tie.same_map(Tie("cams[0]", ("cams[1]",), _Gauss(jnp.asarray(2.0))))
    assert tie.walls == ()
    bounded = _Gauss(jnp.asarray(1.0))
    object.__setattr__(bounded, "bounds", "lower")
    walled = Tie("cams[0]", ("cams[1]",), bounded)
    assert walled.walls == ("value",) and not tie.same_map(walled)


def test_resolved_block_paths(named_parent):
    """Fails if ownership, read order or a writer conflict depends on spelling."""
    first = "nodes[first].a"
    second = "nodes[second].a"
    indexed = "nodes[0].a"
    reader = _Block(second, reads=(first,), writes=(second,))
    writer = _Block(indexed, writes=(first,))
    entries = resolve_blocks(named_parent, {second: reader, first: writer})
    assert entries[1].key == first and entries[1].canonical_key == indexed
    assert entries[0].reads == (first,) and entries[0].canonical_reads == (indexed,)
    assert block_order(entries) == (first, second)
    with pytest.raises(ValueError, match="two writers"):
        check_writers(entries, (indexed,))
    with pytest.raises(ValueError, match="first"):
        resolve_blocks(named_parent, {first: _Block(first, writes=(second, first))})
    cyclic = _Block(first, reads=(second,), writes=(indexed,))
    with pytest.raises(ValueError, match="cycle"):
        block_order(resolve_blocks(named_parent, {first: cyclic, second: reader}))
