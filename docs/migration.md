# Moving from 3.0 to 4.0

hwoutils 4.0 has one breaking change: `hwoutils.epoch.Epoch` stores a canonical
split of its Julian date.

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
