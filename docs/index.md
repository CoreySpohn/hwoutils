# hwoutils

Shared utilities for the HWO direct imaging simulation suite.

## Overview

hwoutils provides common building blocks used across the HWO simulation
libraries (yippy, orbix, coronagraphoto, photomancy):

- **JAX configuration** -- helpers to set precision, platform, and device
  count before JAX initializes
- **Constants** -- physical and mission constants (NumPy only)
- **Conversions** -- unit and coordinate transforms (NumPy only)
- **Epoch** -- the reference day zero for time offsets
- **Image transforms** -- resampling at pixel centers, rotations and
  subpixel shifts via JAX
- **Array centers** -- the zero-indexed geometric center of an array
- **Map coordinates** -- nearest, linear or Keys cubic interpolation on regular grids
- **Random draws** -- Poisson counts whose scatter is right for bright light too
- **Decompositions** -- `eigh`, `eigvalsh`, `svd` and `pinv` of JAX that keep a NaN
- **Size checks** -- estimate, batch or refuse before a large allocation
- **Files** -- write any tree of models to one file, and read it or a part of it again
- **Model paths and blocks** -- dotted paths into a model, and the contract of a
  free entry that owns a node of a model and writes it from its own coordinates

## Installation

```bash
pip install hwoutils          # constants, conversions, Epoch: NumPy only
pip install "hwoutils[jax]"   # adds the JAX modules
```

## Guides

```{toctree}
:maxdepth: 2

constants_and_conversions
jax_configuration
interpolation
model_paths
files
provenance
leaves
memory
testbudget
internal_refs
precision_guard
stored_references
```

## API Reference

```{toctree}
:maxdepth: 2

autoapi/index
```
