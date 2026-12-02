# Moving from 3.0 to 4.0

hwoutils 4.0 has two breaking changes: `hwoutils.epoch.Epoch` stores a canonical
split of its Julian date, and `hwoutils.fft.get_pad_info` returns the pad size per
side rather than a four-tuple.

## Epoch stores a canonical split

`Epoch.jd1` is now integer-valued and `Epoch.jd2` lies in `[-0.5, 0.5)`. The split
is formed with an error-free sum, so the instant is preserved exactly, but the
stored parts no longer echo the constructor arguments. Two epochs on the same time
scale are equal, and hash alike, exactly when they name the same instant. Epochs on
different scales are never equal, and no scale conversion is applied. A part that is
not finite raises `ValueError`.

What to change:

- Do not read `jd1` and `jd2` back expecting the values you passed in. Compare epochs
  with `==`, or keep the original values yourself.
- Remove code that compared the two parts by hand to decide whether two epochs were
  the same day. Equality now does it.
- Guard any construction from untrusted input against `ValueError`.

```python notest
from hwoutils.epoch import Epoch

a = Epoch(2460000.0, 0.75)
b = Epoch(2460001.0, -0.25)

# 3.0: a.jd1 == 2460000.0, a.jd2 == 0.75, and a == b is False
# 4.0: both store jd1 == 2460001.0 and jd2 == -0.25, and a == b is True
```

## get_pad_info returns the pad size

`get_pad_info(image, pad_factor)` returns one integer, the number of padded pixels
on each side, `int(pad_factor * N)` for an image of height `N`. It used to return
four values. Code that unpacks it fails with
`TypeError: cannot unpack non-iterable int`.

What to change: rebuild the other three values from the pad size and the image
height when you need them.

```python notest
from hwoutils.fft import get_pad_info

# 3.0: n, n_pad, edge, n_final = get_pad_info(img, 1.5)
# 4.0:
n = img.shape[0]
n_pad = get_pad_info(img, 1.5)
edge = n_pad + n
n_final = n + 2 * n_pad
```

## The stamp checks are named check_*

`hwoutils.provenance.require_stamps` is now `check_stamps`, and
`require_stamp_words` is now `check_stamp_words`. The arguments and returns are
unchanged, and no alias remains. Calling the old names raises `AttributeError`.

`hwoutils.provenance.display_key` is removed. It shortened a stamp collection to
sixteen hex digits for messages and is not a replacement for comparing stamps. Use
`compare_stamps` or `check_stamps` to see which labels differ.

What to change:

- Rename each call of `require_stamps` and `require_stamp_words`.
- Replace a message built from `display_key` with the labels from
  `compare_stamps(...).mismatched`.

The fence shows the old call beside the new one, with no stamps to run it on.

```python notest
from hwoutils import provenance

# 3.0: provenance.require_stamps(built, current, what="table")
# 4.0:
provenance.check_stamps(built, current, what="table")
```

## Rotation about a distant center

`rotate_image(..., center=...)` reduces its translation modulo the padded period
before forming the phase ramp. The result is the same in exact arithmetic and
more accurate in floating point, but it is no longer bitwise equal to 3.0 once the
center lies more than half a padded period from the geometric center (about 1e-5
relative in float32, 1e-14 in float64). Centers inside half a period, and every
`fft_shift_x` and `fft_shift_y` call, are unchanged bit for bit.
