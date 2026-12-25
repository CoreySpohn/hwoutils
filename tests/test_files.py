"""A tree of models through a file: what comes back, what is refused, what survives."""

import collections
import enum
import functools
import io
import json
import os
import subprocess
import sys
import types
import zipfile
from dataclasses import dataclass
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hwoutils import files
from hwoutils.epoch import Epoch
from hwoutils.files import FileError, difference, load, origins, save
from hwoutils.leaves import HostGrid, HostTable, as_float_leaf, is_key
from hwoutils.model_paths import resolve
from hwoutils.provenance import UnverifiedWarning

HERE = __name__


class Lens(eqx.Module):
    """Two fields of one type and shape, so that only their names tell them apart."""

    focus_m: jax.Array = eqx.field(converter=as_float_leaf)
    width_m: jax.Array = eqx.field(converter=as_float_leaf)
    name: str = eqx.field(static=True)
    curve: object = None

    def __check_init__(self):
        if self.width_m.ndim != 1 or self.focus_m.ndim != 1:
            raise ValueError("focus and width are lists")


@dataclass(frozen=True)
class Frame:
    """A host value with a constructor that converts."""

    step: float

    def __post_init__(self):
        object.__setattr__(self, "step", float(self.step))


class Kind(enum.IntEnum):
    """An enumeration whose values stand in arrays elsewhere."""

    SKY = 3


class Keeper:
    """A base with a private place that no field names."""

    __slots__ = ("__note",)


@dataclass
class Kept(Keeper):
    """A dataclass that inherits a private place."""

    x: float = 1.0


def _sorted_in_place(values):
    values[0].sort()
    return values


class Sorter(eqx.Module):
    """A module whose converter works on the caller's own list."""

    parts: tuple = eqx.field(converter=_sorted_in_place)


class Pair(NamedTuple):
    """A named tuple."""

    left: object
    right: object


def _lens(name="a", curve=None):
    return Lens(jnp.array([1.0, 2.0]), jnp.array([3.0, 4.0]), name, curve)


def _tree():
    shared = jnp.linspace(0.0, 1.0, 1000)
    frozen = np.arange(3)
    frozen.setflags(write=False)
    return {
        "plain": (None, True, 2**80, 0.1, -0.0, float("nan"), -float("inf"), 1 - 0.0j),
        "text": ["x", {3: "integer key", ("a", 1): "tuple key"}],
        "proxy": types.MappingProxyType({"b": 1, "a": 2}),
        "ordered": collections.OrderedDict(b=1, a=2),
        "shared": (shared, {"again": shared}),
        "weak": (jnp.asarray(2.0), jnp.broadcast_to(jnp.asarray(2), (3,))),
        "narrow": [
            jnp.ones(2, d) for d in ("bfloat16", "float16", "float32", "int4", "uint8")
        ],
        "complex": jnp.array([1 + 2j]),
        "empty": jnp.zeros((2, 0, 3), dtype=bool),
        "keys": (jax.random.key(3), jax.random.split(jax.random.key(1, impl="rbg"), 2)),
        "host": [
            np.asfortranarray(np.arange(6.0).reshape(2, 3)),
            np.arange(3, dtype=">f4"),
            np.array(["ab", "c"]),
            np.zeros(2, dtype=[("a", "<f4"), ("b", "<i8", (2,))]),
            np.array(1.0),
            frozen,
        ],
        "scalars": (np.float32(0.1), np.bool_(True), np.datetime64("2026-01-01")),
        "types": (np.dtype("float32"), jnp.dtype("bfloat16"), jnp.float32, float),
        "tables": (HostGrid([1.0, 2.0]), HostTable(np.eye(2, dtype=np.float32))),
        "enum": Kind.SKY,
        "record": Pair(1, Frame(0.5)),
        "epoch": Epoch(2461041.5, 0.25),
        "lenses": (_lens("a", jnp.exp), _lens("b", functools.partial(jnp.sum, axis=0))),
        # Neither of these is an object that its constructor would make.
        "stack": jax.vmap(lambda x: Lens(x, 2 * x, "stack"))(jnp.ones((3, 2))),
        "holes": eqx.filter(_lens(), lambda x: False),
    }


@pytest.fixture
def path(tmp_path):
    return tmp_path / "tree.fit"


def test_a_tree_comes_back_equal_to_the_last_bit(path):
    """Fails if a type, dtype, bit, order or shared array is lost on the way.

    Truth: the tree itself, compared by the walk of the files and, sharing no code with
    it, by the leaves and the structure that JAX sees.
    """
    tree = _tree()
    save(path, tree)
    back = load(path)
    assert difference(tree, back) is None

    del tree["text"], back["text"]  # JAX cannot sort keys of several types
    ours, theirs = jax.tree.flatten(tree), jax.tree.flatten(back)
    assert ours[1] == theirs[1]
    for a, b in zip(ours[0], theirs[0], strict=True):
        assert type(a) is type(b)
        if eqx.is_array(a) and not is_key(a):
            assert a.dtype == b.dtype and np.asarray(a).tobytes() == b.tobytes()

    assert back["shared"][0] is back["shared"][1]["again"]
    with zipfile.ZipFile(path) as archive:
        large = [one for one in archive.infolist() if one.file_size > 3000]
    assert len([one for one in large if one.filename != "tree.json"]) == 1
    assert back["host"][0].flags.f_contiguous and back["host"][0].flags.writeable
    assert not back["host"][-1].flags.writeable
    assert back["lenses"][0].curve is jnp.exp


def test_a_file_names_the_commit_of_a_checkout(tmp_path):
    """Fails if two commits of one checkout look alike, or if an installed package takes
    the commit of the checkout that it lies in."""
    package = tmp_path / "package.py"
    package.write_text("a = 1")
    run = functools.partial(subprocess.run, cwd=tmp_path, check=True)
    who = ["-c", "user.name=a", "-c", "user.email=a@b.c", "-c", "commit.gpgsign=false"]
    run(["git", "init", "-q"])
    run(["git", *who, "commit", "-q", "--allow-empty", "-m", "first"])
    assert files._commit(str(package)) is None
    run(["git", "add", "package.py"])
    run(["git", *who, "commit", "-q", "-m", "second"])
    second = files._commit(str(package))
    package.write_text("a = 2")
    assert second and files._commit(str(package)) == f"{second}-dirty"


def test_writing_a_model_leaves_it_alone(path):
    """Fails if a constructor that works in place reaches the user's own list."""
    model = eqx.tree_at(lambda m: m.parts, Sorter(([1, 3],)), ([3, 1],))
    save(path, model)
    assert model.parts == ([3, 1],) and load(path).parts == ([3, 1],)


def test_two_writes_of_one_tree_give_the_same_bytes(tmp_path):
    """Fails if the time or an address enters the file, so that no digest can hold."""
    save(tmp_path / "a", _tree())
    save(tmp_path / "b", _tree())
    assert (tmp_path / "a").read_bytes() == (tmp_path / "b").read_bytes()


def test_difference_sees_what_equality_overlooks():
    """Fails if two trees that differ in kind, order or the last bit pass as equal."""
    x = jnp.array([1.0, 2.0])
    for a, b in (
        (1, True),
        (1, 1.0),
        (0.0, -0.0),
        ((1,), [1]),
        ({"a": 1, "b": 2}, {"b": 2, "a": 1}),
        (x, np.asarray(x)),
        (x, x.astype(jnp.complex64)),
        (x, x.at[1].multiply(1 + jnp.finfo(x.dtype).eps)),
        (jnp.asarray(2.0), jnp.asarray(2.0, dtype=jnp.asarray(2.0).dtype)),
        (jax.random.key(0), jax.random.key(1)),
        (_lens("a"), _lens("b")),
        (HostGrid([1.0]), HostTable([1.0])),
        ({True: 1}, {1: 1}),
        (complex(np.nan, 1.0), complex(np.nan, 2.0)),
    ):
        assert difference(a, b), (a, b)
    for same in (lambda: complex(np.nan, 1.0), lambda: {float("nan"): 1}):
        assert difference(same(), same()) is None
    assert difference({"a": (x, _lens())}, {"a": (x, _lens("b"))}).startswith(
        "[a][1].name"
    )


def test_what_has_no_form_is_refused_with_its_place(path):
    """Fails if a tree is written in part, or if the message leaves a place out."""

    def inside(x):
        return x

    class Local(eqx.Module):
        x: int

    def other(x):
        return x

    other.__module__, other.__qualname__ = "jax.numpy", "exp"  # a name that is taken
    kept = Kept()
    kept._Keeper__note = "lost"
    loop = []
    loop.append(loop)
    save(path, "as it was")
    bad = {
        "a": (0, _lens(curve=lambda x: x)),
        "b": [inside, Local(1), os.system, eval],
        "c": {1, 2},
        "d": np.array([object()]),
        "e": loop,
        "f": np.ma.array([1.0]),
        "g": other,
        "h": np.dtype((np.float32, 3)),
        "i": kept,
    }
    with pytest.raises(FileError) as error:
        save(path, bad)
    places = ("[a][1].curve", "[b][0]", "[b][1]", "[b][2]", "[b][3]")
    for place in (*places, "[c]", "[d]", "[e][0]", "[f]", "[g]", "[h]", "[i]"):
        assert f"\n  {place}: " in str(error.value)
    with pytest.raises(FileError, match="outside jit"):
        jax.jit(lambda x: save(path, {"x": x}))(1.0)
    assert load(path) == "as it was"


@pytest.fixture
def today(monkeypatch):
    """Put a class, or nothing, in the place of the one that a file names."""

    def put(name, new):
        if new is not None:
            new.__qualname__, new.__module__ = name, HERE
        monkeypatch.setattr(sys.modules[HERE], name, new)

    return put


def test_a_class_that_has_changed_is_refused_or_translated(path, today):
    """Fails if a file is read into a class that has other fields than were written."""
    save(path, {"lens": _lens(), "other": 1})
    package = HERE.partition(".")[0]
    assert origins(path)[f"{HERE}:Lens"].startswith(f"{package} unknown")

    class Renamed(eqx.Module):
        focus_m: jax.Array
        diameter_m: jax.Array
        name: str = eqx.field(static=True)
        curve: object = None

    class Longer(Lens):
        tilt: float = 0.0

    today("Lens", Renamed)
    with pytest.raises(FileError) as error:
        load(path)
    for word in (f"{HERE}:Lens", "['width_m']", "['diameter_m']", "changed="):
        assert word in str(error.value)
    assert load(path, "[other]") == 1  # the part without that class can be read

    def translate(fields):
        return Renamed(fields["focus_m"], fields["width_m"] / 2, fields["name"])

    lens = load(path, "[lens]", changed={f"{HERE}:Lens": translate})
    assert type(lens) is Renamed and lens.diameter_m.tolist() == [1.5, 2.0]

    today("Lens", Longer)
    with pytest.raises(FileError, match=r"The class has \['tilt'\]"):
        load(path)

    today("Lens", None)
    with pytest.raises(FileError, match="has no Lens here"):
        load(path)


def test_a_class_that_takes_other_values_today_is_refused(path, today):
    """Fails if an old value is put where today's class wants something else."""

    class Strict(Lens):
        def __check_init__(self):
            if self.focus_m[0] < 1.5:
                raise ValueError("a focus below 1.5 m")

    class Typed(eqx.Module):
        focus_m: jax.Array
        width_m: tuple = eqx.field(converter=lambda x: tuple(np.asarray(x).tolist()))
        name: str = eqx.field(static=True)
        curve: object = None

    save(path, [_lens(), _tree()["stack"], _tree()["holes"]])
    for new, words in ((Strict, "a focus below 1.5 m"), (Typed, "width_m changes it")):
        today("Lens", new)
        with pytest.raises(FileError, match=words):
            load(path, "[0]")
        # These two broke the rules of the class when they were written, and still may.
        load(path, "[1]")
        load(path, "[2]")

    save(path, (Frame(0.5), Kind.SKY, HostGrid([1.0])))
    today("Frame", dataclass(frozen=True)(type("Frame", (), _FRAME_OF_TODAY)))
    with pytest.raises(FileError, match="__post_init__ changes it"):
        load(path)
    today("Kind", enum.IntEnum("Kind", {"SKY": 4}))
    with pytest.raises(FileError, match="no member SKY of the value 3"):
        load(path, "[1]")


def _in_mm(self):
    if isinstance(self.step, float):
        object.__setattr__(self, "step", (self.step, "mm"))


_FRAME_OF_TODAY = {"__annotations__": {"step": object}, "__post_init__": _in_mm}


def test_a_file_runs_no_code_and_imports_no_stranger(path, tmp_path, monkeypatch):
    """Fails if a forged file can import a module or name a function of the system."""
    (tmp_path / "stranger.py").write_text("raise SystemExit('the file ran this')")
    monkeypatch.syspath_prepend(tmp_path)
    save(path, jnp.exp)
    with zipfile.ZipFile(path) as archive:
        header = json.loads(archive.read("tree.json"))
    for name in (
        "stranger:run",
        "os:system",
        "builtins:eval",
        "hwoutils.files:os.system",
    ):
        header["tree"] = {"import": name}
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("tree.json", json.dumps(header))
        with pytest.raises(FileError):
            load(path)
    assert "stranger" not in sys.modules


def test_a_file_of_another_form_is_refused(path):
    """Fails if a later form, another archive or a shape that is not true is read, or if
    a list of refusals ends without saying that there are more."""
    save(path, np.arange(3.0))
    with zipfile.ZipFile(path) as archive:
        parts = {name: archive.read(name) for name in archive.namelist()}
    header = json.loads(parts["tree.json"])
    narrower = {**header, "arrays": [header["arrays"][0] | {"shape": [1]}]}
    for other, words in (
        (json.dumps({**header, "format": 2}), "has format 2, .* reads 1"),
        (json.dumps(narrower), "its parts do not fit"),
        (None, "was not written by hwoutils.files"),
    ):
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("0.npy", parts["0.npy"])
            if other is not None:
                archive.writestr("tree.json", other)
        with pytest.raises(FileError, match=words):
            load(path)
    with pytest.raises(FileError, match=r"\[19\].*\n  and 3 more$"):
        save(path, [{1}] * 23)


def test_an_array_that_is_not_the_one_that_was_written_is_refused(path):
    """Fails if two arrays of one shape are exchanged, or one is missing or a pickle."""
    save(path, {"x": np.arange(3.0), "y": np.arange(3.0) + 5})
    with zipfile.ZipFile(path) as archive:
        parts = {name: archive.read(name) for name in archive.namelist()}
    pickled = io.BytesIO()
    np.save(pickled, np.array([{}], dtype=object), allow_pickle=True)
    for other in (
        {"0.npy": parts["1.npy"], "1.npy": parts["0.npy"]},
        {"0.npy": pickled.getvalue()},
        {"0.npy": None},
    ):
        with zipfile.ZipFile(path, "w") as archive:
            for name, data in {**parts, **other}.items():
                if data is not None:
                    archive.writestr(name, data)
        with pytest.raises(FileError, match=r"\[x\]: array 0 cannot be read"):
            load(path)


def test_one_part_is_read_without_the_rest(path):
    """Fails if a part needs other arrays: here every other array is damaged."""
    tree = {"sky 1.0": _tree()["shared"][0], "optics": {"lenses": _tree()["lenses"]}}
    save(path, tree)
    raw = bytearray(path.read_bytes())
    raw[2000] ^= 1  # inside the first array
    path.write_bytes(raw)
    for part in ("[optics]", "[optics][lenses][b].width_m", "[optics][lenses][0]"):
        assert difference(load(path, part), resolve(tree, part)) is None
    for part in ("", "[sky 1.0]"):
        with pytest.raises(FileError, match="damaged"):
            load(path, part)
    for part in (
        "[sky]",
        "[optics][lenses][2]",
        "[optics].lenses",
        "[optics][lenses][a].x",
    ):
        with pytest.raises(ValueError, match="model path"):
            load(path, part)


def test_a_write_that_is_stopped_leaves_the_old_file(path, monkeypatch):
    """Fails if the file at the path is ever a part of a tree."""
    save(path, _lens("old"))
    whole = np.lib.format.write_array
    left = [1]

    def stops(*args, **kwargs):
        if not left:
            raise KeyboardInterrupt
        left.pop()
        whole(*args, **kwargs)

    monkeypatch.setattr(np.lib.format, "write_array", stops)
    with pytest.raises(KeyboardInterrupt):
        save(path, _lens("new"))
    assert difference(load(path), _lens("old")) is None
    assert os.listdir(path.parent) == [path.name]
    path.write_bytes(path.read_bytes()[:-100])
    with pytest.raises(FileError, match="damaged"):
        load(path)


@pytest.mark.float64_only(reason="the file has to hold 64-bit arrays")
def test_the_precision_of_a_file_is_kept_or_refused(path):
    """Fails if a float64 array becomes float32 because JAX runs with 32 bits."""
    save(path, {"wide": jnp.ones(2), "narrow": jnp.ones(2, dtype=jnp.float32)})
    with jax.enable_x64(False):
        with (
            pytest.warns(UnverifiedWarning, match="64 bits"),
            pytest.raises(FileError, match=r"enable_x64\(\)"),
        ):
            load(path)
        with pytest.warns(UnverifiedWarning):
            assert load(path, "[narrow]").dtype == jnp.float32
