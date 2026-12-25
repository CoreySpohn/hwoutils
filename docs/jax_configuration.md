# JAX Configuration Guide

hwoutils provides two functions for configuring the JAX runtime.
Both are re-exported from the top-level `hwoutils` namespace.

```python
from hwoutils import enable_x64, set_platform
```

---

## The Golden Rule: Configure Before Computing

JAX initializes its backends on the **first JAX operation**, which can
happen as early as the first `import` that triggers array creation.
Configuration set after initialization is either silently ignored or
raises a `RuntimeError`.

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
# WRONG -- too late, JAX already initialized
import jax.numpy as jnp

x = jnp.ones(10)  # triggers backend init with float32

from hwoutils import enable_x64

enable_x64()  # may be silently ignored!
```

> [!CAUTION]
> Library imports can trigger JAX initialization. If your project imports
> a JAX-based library (orbix, coronagraphoto, etc.) before calling
> `enable_x64()`, the flag may not take effect. Always configure JAX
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
enable_x64(False)  # revert to float32 (or read JAX_ENABLE_X64 env var)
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
> The context manager replaces the deprecated
> `jax.experimental.enable_x64()`. If you see the experimental
> version in old code, update it to `jax.enable_x64()`.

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
set_platform("gpu")  # use GPU
set_platform()  # read JAX_PLATFORMS env var, default "cpu"
```

> [!IMPORTANT]
> This uses the modern `jax_platforms` config key. Older code using
> `jax_platform_name` (singular) will trigger a deprecation warning
> in recent JAX versions.

### Common gotcha: "No GPU/TPU found"

If you call `set_platform("gpu")` but no GPU is available, JAX will
raise an error at the first computation rather than falling back to
CPU. To allow fallback:

```bash
# Allow GPU with CPU fallback
export JAX_PLATFORMS=gpu,cpu
```

Or in code:

This fallback configuration requires a fresh Python process.

```python notest
set_platform("gpu,cpu")
```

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
| Arrays are float32 despite `enable_x64()` | Called too late (after first JAX op) |
| `RuntimeError: Couldn't initialize backend` | `set_platform("gpu")` with no GPU, use `"gpu,cpu"` |
| Only one CPU device | `jax_num_cpu_devices` set after JAX init |
| `DeprecationWarning: jax_platform_name` | Old code using deprecated key, switch to `hwoutils.set_platform` |
| `DeprecationWarning: jax.experimental.enable_x64` | Replace with `jax.enable_x64()` context manager |
