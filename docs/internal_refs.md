# Internal reference guard

`hwoutils.internal_refs` owns the shared repository text guard. It uses the
Python standard library; the optional pytest integration requires pytest.
Install hwoutils in the environment that runs pytest.

Add these three lines beside an existing `pytest_plugins` list in `conftest.py`:

```python notest
import importlib.util

if importlib.util.find_spec("hwoutils.internal_refs") is not None:
    pytest_plugins.append("hwoutils.internal_refs")
```

Create `pytest_plugins = []` first if the file does not already define it.
The plugin adds one test named `internal-refs`, including when pytest selects individual files.
It scans existing tracked text files under the pytest root directory, ignores
unstaged deletions, and skips `CHANGELOG.md`. Supported suffixes are `.py`,
`.md`, `.rst`, `.toml`, `.yaml`, `.yml`, `.cff`, `.ipynb`, and `.txt`.
With xdist's default scheduling, the item executes on one worker.

Use `--deselect=internal-refs` to deselect the item, or
`-p no:hwoutils.internal_refs` to disable the plugin.

The guard reports each line that matches one of the regular expressions in
`hwoutils.internal_refs.PATTERNS`. Appending `internal-ref-ok` to a line waives
it. `python -m hwoutils.internal_refs [FILE ...]` scans the given files, or the
tracked text files of the current directory when no file is given, and exits
with status 1 when it finds a match.

Add the hook to `.pre-commit-config.yaml`. It runs the module as a
standard-library script from the hwoutils repository, so pre-commit installs
nothing (and no JAX) to run it; pin `rev` to a hwoutils release tag or commit:

```yaml
repos:
  - repo: https://github.com/CoreySpohn/hwoutils
    rev: <tag or commit>
    hooks:
      - id: no-internal-refs
```
