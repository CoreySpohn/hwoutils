<p align="center">
  <a href="https://pypi.org/project/hwoutils/"><img src="https://img.shields.io/pypi/v/hwoutils.svg?style=flat-square&logo=pypi" alt="PyPI"/></a>
  <a href="https://hwoutils.readthedocs.io"><img src="https://readthedocs.org/projects/hwoutils/badge/?version=latest&style=flat-square" alt="Documentation Status"/></a>
  <a href="https://github.com/CoreySpohn/hwoutils/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/CoreySpohn/hwoutils/ci.yml?branch=main&style=flat-square&logo=github&label=tests" alt="Tests"/></a>
  <a href="https://github.com/CoreySpohn/hwoutils/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square" alt="License"/></a>
  <a href="https://github.com/CoreySpohn/hwoutils/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/python-3.12%2B-blue.svg?style=flat-square&logo=python" alt="Python 3.12+"/></a>
  <a href="https://doi.org/10.5281/zenodo.20819387"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.20819387-blue?style=flat-square" alt="DOI"/></a>
</p>

---

# hwoutils

**hwoutils** is the shared utility foundation for the HWO direct imaging simulation suite. It provides physical constants, unit conversions and a reference epoch that need only NumPy, plus JAX image transforms behind the `jax` extra. It is used across:

- **[yippy](https://github.com/CoreySpohn/yippy)**: Coronagraph performance modeling
- **[orbix](https://github.com/CoreySpohn/orbix)**: Orbital dynamics and target scheduling
- **[coronagraphoto](https://github.com/CoreySpohn/coronagraphoto)**: Image simulation for coronagraphic observations
- **[photomancy](https://github.com/CoreySpohn/photomancy)**: Post-processing, detection statistics and inference
- **[spaceodyssey](https://github.com/CoreySpohn/spaceodyssey)**: End-to-end mission simulations

## Key Features

- **Physical Constants**: Single source of truth for SI constants, conversion factors, and astronomical quantities
- **Unit Conversions**: Conversion functions (angular, flux, distance, time) with zero astropy overhead; NumPy arrays and JAX arrays both work
- **Image Transforms**: Resampling at pixel centers, sub-pixel shifts and rotations, and cubic interpolation
- **JAX Extra**: The image transforms are JIT-compilable, differentiable, and GPU-accelerated (`pip install "hwoutils[jax]"`)
- **Model Paths**: Dotted paths that read and replace a node of a model (`hwoutils.model_paths`), behind the `jax` extra
- **Files**: Any tree of models in one file that comes back equal to the last bit (`hwoutils.files`), behind the `jax` extra

## Installation

With [uv](https://docs.astral.sh/uv/) (recommended):

```bash
uv pip install hwoutils          # NumPy only
uv pip install "hwoutils[jax]"   # with the JAX modules
```

Or with pip:

```bash
pip install hwoutils
```

## Quick Start

This example uses a point source in one pixel. It requires
[optixstuff](https://github.com/CoreySpohn/optixstuff), which owns images on pixel grids.

```python
import jax.numpy as jnp
from hwoutils import conversions as conv
from optixstuff.grids import Image, Measure, PixelGrid, resample

# Convert 5 arcsec to lambda/D for a 6m telescope at 550nm
sep_lod = conv.arcsec_to_lambda_d(5.0, 550.0, 6.0)

# Resample a PSF onto pixels ten times as large. The sum of the light stays the same
psf = jnp.zeros((640, 640)).at[320, 320].set(1.0)
fine = PixelGrid.regular(psf.shape, 0.01, "arcsec")
image = Image(psf, fine, (), Measure.integral(), "flux", "cubic")
resampled = resample(image, PixelGrid.regular((64, 64), 0.1, "arcsec")).data
```

## Test budget guard

`hwoutils.testbudget` is an opt-in pytest plugin for time, memory and compile
budgets. Add `pytest_plugins = ["hwoutils.testbudget.plugin"]` to the top-level
`conftest.py` and a `[tool.testbudget]` table to `pyproject.toml`; see
`docs/testbudget.md`.

## Documentation

For model paths and the block contract, see the
[model paths guide](docs/model_paths.md). For models in files, see the
[files guide](docs/files.md). For the shared
repository text guard and pytest plugin, see the
[internal reference guard guide](docs/internal_refs.md).

Full documentation is available at [hwoutils.readthedocs.io](https://hwoutils.readthedocs.io).
