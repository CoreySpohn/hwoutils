# Build stamps and model reads

A product is a value that a library builds from one or more models, its owners,
and reads later beside them, such as a table of count rates built for a
telescope. A build stamp records a fact about a product at the time it was built. The
`hwoutils.provenance` helpers encode facts as typed text and collect them as
sorted `(label, value)` pairs. On an Equinox module, store these pairs as static
metadata. A label can be dotted to keep each child's facts under its own prefix.

Compare stamps when assembling products that share a build requirement, a fact
such as a wavelength band that both must have been built with. A fact
is matched when both builds record the same known value, and mismatched when
they record different known values. A missing label or a value recorded as
`None` is unverified. The caller decides whether it has enough information to
proceed. Use `check_stamps` to raise on mismatches and get the unverified labels
back.

To stamp a whole subtree of a model, such as the star a product froze, use
`stamp_tree`. It digests each leaf's place, dtype, shape and bytes, so any
change of value, dtype, shape or field name changes the stamp. Every part is framed
by its length, so no text can pass for two. It digests static
data too: the `static=True` fields of an Equinox module, a dataclass registered
with `jax.tree_util.register_static`, a host table. Numbers, strings, enums,
classes, tuples, dicts, host tables, arrays and dataclasses are encoded by value.
A function defined at the top
level of a module is encoded by its module, its name and the `producer_version=`
argument of `stamp_tree`, which is then required. A lambda, a closure, a partial, a
bound method, or any other object whose text would include an address, has no value
that survives a new process, so `stamp_tree` raises `TypeError` naming the path.
Under a trace the bytes do not exist, so it returns `UNKNOWN` and a later
comparison reports the label as unverified.

## Facts that vary along a batch axis

A stack is a batch of products along a leading axis, as `jax.vmap` makes it.
Static stamps must be equal across a stack, so they hold only what every
element shares: hardware, layout, sampling, the producer. A fact that differs
between the elements is a leaf instead. When the reader needs the value and it
is small, the leaf is the value. When the value is only compared, the leaf is
its digest words: `stamp_words` returns one row of eight `uint32` words per
stamp (the SHA-256 of the typed text, big-endian; zeros for `UNKNOWN`), and a
batch of them stacks to `(N, L, 8)` with the ordinary tree map. The row of a
`stamp_tree` begins with the word `tree` in place of the first of the eight.

Digests that begin with `tree:<number>:` are of an older form, which `stamp_tree`
does not write. A product that was written with them is refused
beside its owner, and the message says so. Build it again.

`check_stamp_words(built, current, labels=..., what=...)` compares two such
arrays that broadcast to `(..., L, 8)`. A label is unverified when its row is
all zeros on either side in any batch element, and every label is unverified
when either array is traced. The first label whose known rows differ (first
batch element, then label order) raises
`hwoutils.provenance.StampMismatchError` naming it, the batch index and both
rows in hex. The words must be an integer array; a float array
raises `TypeError`. The words are an integer leaf: arithmetic on them makes the
product read as stale, or as unverified where it produces a zero row.

## Reading a product beside its owner

A derived product never stores the owner it was built from. It is read product first, beside the live owner, and the pair is checked. Facts shared by a stack are static stamps, by convention on a field named `built_at`; facts that differ per element are leaves, as values or as digest words. By the same convention, the library that builds a product gives it a function `check_<product>(product, *owners)`, which hwoutils does not provide: it runs static facts and shapes, then stamps, then values; it raises `ValueError` or `hwoutils.provenance.StampMismatchError` on a known mismatch and returns the labels it could not verify. A check never warns. A read on concrete inputs passes those labels to `warn_unverified`, which emits `UnverifiedWarning`; under a trace it is silent, so call the check on the host first. Turn the warning into an error for a strict run. A library that reads through several internal layers passes `skip_file_prefixes` (its package directory, ending in a separator) so the warning points at the first caller outside the library at any depth, instead of a hand-counted `stacklevel`. A library skips its own package directory and any wrapper package whose frames sit between the user and the call, such as equinox's metaclass construction or jaxtyping's checked wrappers. If every frame is skipped, Python attributes the warning to `sys`, line 1. In the names of such functions, `compare_*` never raises, `check_*` raises and returns labels, and `require_*` raises or returns nothing. The functions of this kind in `hwoutils.provenance` are `compare_stamps`, `check_stamps` and `check_stamp_words`.

A fact a product does not have, such as a wavelength on a band-built product or
an id the source never declared, is stamped `provenance.ABSENT`. `ABSENT` is a
known value: it matches only `ABSENT` and differs from every other value.
`UNKNOWN` (what `None` encodes) means "cannot verify here", for traced values
and products built before stamps. Stamp `ABSENT` explicitly; `None` stays unknown.
`ABSENT` is a distinct object of its own type: `stamp_value("absent")` is
`str:absent`, so no ordinary value can pass for "not present".

A stamp is a bitwise digest of what the product was built from. A product that
is changed after it was built (narrowed to another precision, or any other
edit of its values) no longer matches its owners, and the check refuses the pair
rather than guess. Rebuild the product from the changed owners instead of
narrowing it, and keep the rebuild on the host, outside `jit`, so the stamps are
known.

```python
import warnings

from hwoutils import provenance

with warnings.catch_warnings():
    warnings.simplefilter("error", provenance.UnverifiedWarning)
    try:
        provenance.warn_unverified(("scene.star",), what="rates")
    except provenance.UnverifiedWarning as warning:
        assert "scene.star" in str(warning)
```

`compare_stamps` says which facts differ and which cannot be compared.

```python
from hwoutils import provenance

built = provenance.build_stamps(band_nm=550, source=None)
requested = provenance.build_stamps(band_nm=600, source="calibration")
comparison = provenance.compare_stamps(built, requested)
assert comparison.mismatched == (("band_nm", "int:550", "int:600"),)
assert comparison.unverified == ("source",)
```

### An owner that no read receives

The pair check is owed for each owner that a read receives. Some products are read where one of their owners is never present: a table of count rates built for a telescope and handed to a fit that holds only the planetary system. Nothing there can compare the table with the telescope, so there is no check for that owner and no warning. The product stands in for the absent owner, and pairing it with data is the caller's statement, like any other argument. A builder that knows the absent owner's stamps still records them in `built_at`, so that a caller who does hold the owner can run `check_stamps`.

The exemption is narrow. It is granted for one owner, never for a whole product: an owner that any read of the product receives is stamped and checked as above, even when another owner of the same product is exempt. It never covers an owner whose live values the read combines with the product. An owner must not be removed from a read's arguments to avoid the check.
