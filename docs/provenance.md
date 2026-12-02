# Build stamps and model reads

A build stamp records a fact about a product at the time it was built. The
`hwoutils.provenance` helpers encode facts as typed text and collect them as
sorted `(label, value)` pairs. On an Equinox module, store these pairs as static
metadata. A label can be dotted to keep each child's facts under its own prefix.

Compare stamps when assembling products that share a build requirement. A fact
is matched when both builds record the same known value, and mismatched when
they record different known values. A missing label or a value recorded as
`None` is unverified. The caller decides whether it has enough information to
proceed. Use `require_stamps` to raise on mismatches and get the unverified labels
back. The short `display_key` is suitable for messages.

To stamp a whole subtree of a model, such as the star a product froze, use
`stamp_tree`. It digests each leaf's key path, dtype, shape and bytes, so any
change of value, dtype, shape or field name changes the stamp. It digests static
data too: the `static=True` fields of an Equinox module, a `register_static`
object, a host table. Numbers, strings, enums, classes, tuples, dicts, host
tables, arrays and dataclasses are encoded by value. A function, or any object
whose text would include an address, has no value that survives a new process, so
`stamp_tree` raises `TypeError` naming the path. Under a trace the
bytes do not exist, so it returns `UNKNOWN` and a later comparison reports the
label as unverified.

## Facts that vary along a batch axis

Static stamps must be equal across a stack, so they hold only what every
element shares: hardware, layout, sampling, the producer. A fact that differs
between the elements is a leaf instead. When the reader needs the value and it
is small, the leaf is the value. When the value is only compared, the leaf is
its digest words: `stamp_words` returns one row of eight `uint32` words per
stamp (the SHA-256 of the typed text, big-endian; zeros for `UNKNOWN`), and a
batch of them stacks to `(N, L, 8)` with the ordinary tree map.

`require_stamp_words(built, current, labels=..., what=...)` compares two such
arrays that broadcast to `(..., L, 8)`. A label is unverified when its row is
all zeros on either side in any batch element, and every label is unverified
when either array is traced. The first label whose known rows differ (first
batch element, then label order) raises `StampMismatchError` naming it, the batch
index and both rows in hex. The words must be an integer array; a float array
raises `TypeError`. The words are an integer leaf: arithmetic on them makes the
product read as stale, or as unverified where it produces a zero row.

A product can also record the model nodes it read during construction. Qualify each
path with the owner's name. To check whether a write makes the product stale, bind
those reads to their paths on the model. An owner held outside that model has no
writable path, so use `None` for its root.

```python
from hwoutils import provenance

built = provenance.build_stamps(band_nm=550, source=None)
requested = provenance.build_stamps(band_nm=600, source="calibration")
comparison = provenance.compare_stamps(built, requested)
assert comparison.mismatched == (("band_nm", "int:550", "int:600"),)
assert comparison.unverified == ("source",)

reads = provenance.qualify("scene", ("star.spectrum",))
reads += provenance.qualify("sampling", ("grid",))
bound = provenance.bind_reads(reads, {"scene": "", "sampling": None})
assert bound == ("star.spectrum",)
assert provenance.stale_reads(bound, ("star",)) == (("star", "star.spectrum"),)
```
