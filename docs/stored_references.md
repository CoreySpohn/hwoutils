# Stored reference outputs

`hwoutils.testing.stored_reference` compares a computation with outputs saved in an
`.npz` file. Store a reference only when no other code in the library computes the same
outputs for a live comparison; otherwise compare against that code.

```python
import numpy as np

from hwoutils.testing import PeakUlps, stored_reference


def test_outputs_match_stored(precision):
    outputs = {"position": position(), "step_count": steps()}
    stored_reference(
        "tests/reference/outputs.npz",
        precision,
        outputs,
        PeakUlps(4),
        "MYLIB_REGEN_GOLDEN",
    )
```

## What it checks

- The file holds one key set per precision lane, stored as `float32/<key>` and
  `float64/<key>`. `lane` is the pytest `precision` fixture's value, a lane name or a
  dtype; the lanes are named as in {doc}`jax_configuration`. Pass `lane=None` for a
  file that holds a single lane with plain keys.
- Integer, boolean, string (`str` or `bytes`) and datetime leaves compare exactly, so
  there is no need to encode text as integers; string width is not part of the value.
  Shape and dtype must match. Object arrays are not supported.
- A floating leaf passes when its largest absolute difference is within the bound of
  its key. `PeakUlps(n)` allows `n` rounding operations at the largest magnitude and in
  the precision of the stored array. `PeakRtol(r)` allows the fraction `r`
  of that magnitude, for a bound measured on another machine. Give one bound for all
  keys, or a function from key to bound; anything else raises `TypeError`.
- Non-finite entries (`inf`, `-inf`, `nan`) of a floating leaf must match in position
  and value, with `nan` equal to `nan` and `inf` equal only to `inf` of the same sign.
  The bound applies to the finite entries only, and the peak is taken over the finite
  entries of the stored array.
- Every key is checked before the test fails. The failure lists each failing key with
  its worst difference, and the returned dictionary holds each key's worst difference
  in units of its bound (a value above one fails).
- Keys that are computed but not stored, or stored but not computed, fail. So does a
  comparison without any key.

## Margin on a passing run

Every passing call records its worst ratio per file and lane. The `hwoutils.testing.precision`
pytest plugin prints them at the end of the run, so the CI log of a green run shows the margin:

```text
============================== stored references ===============================
tests/reference/outputs.npz  float64   worst 0.25 of bound  (key position)
```

Read it on a machine other than the one that wrote the file: a ratio near 0.25 means the
bound is four times the observed maximum, and a ratio above that means the difference
there was larger than the one the bound was sized for. Failing calls print their ratios in the failure instead,
and nothing is printed when no stored reference ran. Consumers need nothing beyond the
precision plugin they already load (the installed entry point, or `-p
hwoutils.testing.precision`); under pytest-xdist the workers' ratios are merged on the
controller.

## Choosing a bound

A bitwise pin made on one machine can fail on another, because XLA vectorizes
differently. Run the test on the machine that wrote the file and on each other machine
that runs it. Take `n` as four times the largest difference observed on any of them, in
units of `eps * peak`: the machine epsilon of the stored dtype times the largest finite
magnitude of the stored key. Write that basis in the test's docstring. A bound that comes
from amplified round-off (a Kalman update, say) is better stated with `PeakRtol` and
its measurement.

## Regenerating

Set the named environment variable to `1` and run the test under the lane to
regenerate. Only `1` regenerates: an unset or empty variable compares, and any other
value (`0`, `true`) raises `ValueError` so a typo is never silent.

```bash
MYLIB_REGEN_GOLDEN=1 pytest tests/test_outputs.py --precision=float64
```

Only the running lane's keys are rewritten; the other lane keeps its stored values.
With `lane=None` the whole file is replaced. The file is written compressed, at
exactly the path given (a path without the `.npz` suffix is kept as written), and keys
may have any name, including `file`. Review the diff of the `.npz` file as
you would any change of a reference value.
