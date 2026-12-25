# JAX Configuration Guide

hwoutils provides two functions for configuring the JAX runtime.
Both are re-exported from the top-level `hwoutils` namespace.

```python
from hwoutils import enable_x64, set_platform
```

---

## The Golden Rule: Configure Before Computing

JAX starts its platforms on the **first JAX operation**, which can
happen as early as the first `import` that makes an array. A platform that is
named later is ignored without a word, the number of CPU devices raises a
`RuntimeError`, and `enable_x64()` holds only for arrays made after it.

Run this startup preamble in a fresh Python process before any JAX computation.

```python notest
# CORRECT -- configure immediately after import
import jax
from hwoutils import enable_x64, set_platform

enable_x64()
set_platform("cpu")

import jax.numpy as jnp  # safe: config is already set

x = jnp.ones(10)  # uses float64 on CPU
```

This deliberately incorrect startup order is shown for comparison only.

```python notest
# WRONG -- an array is made before the switch
import jax.numpy as jnp

x = jnp.ones(10)

from hwoutils import enable_x64

enable_x64()  # x stays float32, new arrays are float64
```

> [!CAUTION]
> The import of a library can make arrays too. Always configure JAX
> at the very top of your entry point.

### Environment variables (safest approach)

Setting environment variables guarantees the configuration is active
before Python even starts:

```bash
JAX_ENABLE_X64=True JAX_PLATFORMS=cpu python my_script.py
```

Or in a shell profile / CI config:

```bash
export JAX_ENABLE_X64=True
export JAX_PLATFORMS=cpu
```

### Keep compiled programs between sessions

JAX compiles a function when it runs first, and forgets the program when Python ends. So
every session waits again: 56 s for an example that makes a first image, and 188 s for
one that fits two frames, on one core of a server. Two lines in the shell profile keep the
programs in a folder:

```bash
export JAX_COMPILATION_CACHE_DIR=$HOME/.cache/jax
export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0
```

The second session then takes 26 s and 58 s, and its numbers are the same to the last
bit. By default JAX keeps only what took a second to compile. Most programs here are
small, and there are hundreds, so the second line counts too. The folder grows by 2 to
15 MB for each script. It can be deleted at any time.

A program belongs to one kind of processor and one version of JAX. If different machines
share a home folder, give each its own. Keep the folder where nobody else can write: JAX
runs what it finds there.

---

## Pytest precision lanes

An installed `hwoutils` registers its precision plugin with pytest. Select a
lane with `pytest --precision=float32` or `pytest --precision=float64`. The
`default_precision` pytest setting defaults to `float32`. Pytest applies the
selected lane before importing its initial `conftest.py` files, including in
xdist workers.

For source checkouts or when plugin auto-loading is disabled, use
`pytest -p hwoutils.testing.precision --precision=float64`.

## `enable_x64`

Switches JAX from 32-bit (default) to 64-bit floating-point precision.

```python
from hwoutils import enable_x64

enable_x64()  # enable float64
enable_x64(False)  # float32, unless JAX_ENABLE_X64 is set to true
```

### The `jax.enable_x64()` context manager (JAX >= 0.8.0)

As of JAX 0.8.0 (Oct 2025), there is a built-in context manager for
temporarily enabling 64-bit precision:

```python
import jax
import jax.numpy as jnp

# Default 32-bit
x = jnp.ones(3)  # float32

with jax.enable_x64():
    y = jnp.ones(3)  # float64 inside the block

z = jnp.ones(3)  # back to float32
```

This is useful for tests or isolated calculations that need double
precision without affecting the rest of the program.

> [!NOTE]
> Old code may use `jax.experimental.enable_x64()`, which JAX no longer
> has. Update it to `jax.enable_x64()`.

### When to use which

| Scenario | Approach |
|---|---|
| Entire program needs float64 | `enable_x64()` at top of entry point |
| One test or function needs float64 | `with jax.enable_x64():` block |
| CI / batch jobs | `JAX_ENABLE_X64=True` env var |

---

## `set_platform`

Selects the compute backend (CPU, GPU, or TPU).

This example requires a GPU and a fresh Python process.

```python notest
from hwoutils import set_platform

set_platform("cpu")  # force CPU even if GPU is available
set_platform("cuda")  # use an NVIDIA GPU
set_platform()  # read JAX_PLATFORMS env var, default "cpu"
```

### Common gotcha: `gpu` is not one platform

JAX starts every platform that is named, and raises an error at the first
computation if one is missing. The name `gpu` stands for `cuda`, `rocm`, and `oneapi`
together, so it fails also on a machine with one of them. Name the one you have.

`cuda,cpu` takes an NVIDIA GPU if there is one and the CPU otherwise. It needs a fresh
Python process:

```python notest
set_platform("cuda,cpu")
```

Without any of this, neither `set_platform` nor `JAX_PLATFORMS`, JAX takes a GPU that it
can use and the CPU otherwise.

---

## Several CPU devices

JAX sees all cores of a CPU as one device. Its own option splits them, before any JAX
computation in a fresh Python process:

```python notest
import jax

jax.config.update("jax_num_cpu_devices", 4)
```

---

## Quick Reference

This incomplete preamble requires application-specific libraries and imports.

```python notest
# Standard preamble for application scripts
import jax
from hwoutils import enable_x64, set_platform

enable_x64()
set_platform("cpu")

# Now safe to import JAX-based libraries and do work
import jax.numpy as jnp
from yippy import open_yip
from orbix import ...
```

### Debugging checklist

| Symptom | Likely cause |
|---|---|
| Arrays are float32 despite `enable_x64()` | They were made before the call |
| `RuntimeError: Unable to initialize backend` | A named platform is missing: name `"cuda,cpu"`, not `"gpu"` |
| `RuntimeError` for `jax_num_cpu_devices` | Set after the first JAX operation |
| `ImportError: enable_x64` | `jax.experimental.enable_x64` is gone, use `jax.enable_x64()` |
