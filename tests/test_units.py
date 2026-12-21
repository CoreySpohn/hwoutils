"""Host unit labels at input and output."""

import equinox as eqx
import jax
import pytest

from hwoutils import Unit


def test_unit_boundary():
    """Fails if aliases recompile a model or different scales compare equal."""

    class Column(eqx.Module):
        unit: Unit = eqx.field(static=True)

    rate = Unit.parse(" ELECTRONS / sec / pix ")
    assert str(rate) == "electron/s/pixel"
    rate.require_equal(Unit.parse(str(rate)))
    alias = Unit("e-/s/pixel")
    assert {rate, alias} == {rate}
    assert jax.tree.structure(Column(rate)) == jax.tree.structure(Column(alias))
    assert not jax.tree.leaves(Column(rate))
    for other in ("photon/s/pixel", "electron/pixel", "electron/s"):
        with pytest.raises(ValueError, match="Unit mismatch"):
            rate.require_equal(Unit(other))
    assert Unit("MJy/sr") != Unit("mJy/sr")
    assert Unit("ph") == Unit("PHOTONS")
    with pytest.raises(ValueError, match="Unit mismatch"):
        Unit("pH").require_equal(Unit("ph"))
    with pytest.raises(ValueError, match="nonempty"):
        Unit.parse("electron/ ")
