---
tags: [python, paths, data-structures, trie]
category: implementation
module: status
symptoms: ["false positive path overlaps", "directory vs file path confusion", "incorrect dependency detection"]
---

# Path Overlap Detection Requires Trie, Not String Matching

## Problem

When detecting overlapping output paths (e.g., one stage outputs a directory `data/` while another outputs a file `data/file.csv`), naive string prefix matching produces incorrect results:

```python
# Naive approach - WRONG
def paths_overlap(a: str, b: str) -> bool:
    return a.startswith(b) or b.startswith(a)

paths_overlap("data/train.csv", "data/")  # True - correct
paths_overlap("data/train.csv", "data/t")  # True - FALSE POSITIVE!
```

The problem: `"data/train.csv".startswith("data/t")` is `True`, but `data/t` is not a parent directory of `data/train.csv`. String matching doesn't understand path component boundaries.

Similarly, `data-backup/` would falsely overlap with `data/` because `"data-backup/".startswith("data")` is `True` at the character level.

## Solution

Use pygtrie's `Trie` with path components (from `Path.parts`) as keys. The trie naturally handles component boundaries because each path segment is a separate key element:

```python
import pathlib
from pygtrie import Trie

def build_output_trie(outputs: list[tuple[str, str]]) -> Trie[tuple[str, str]]:
    """Build trie mapping output paths to (stage_name, path) tuples."""
    trie: Trie[tuple[str, str]] = Trie()

    for stage_name, path in outputs:
        key = pathlib.Path(path).parts  # ("data", "train.csv")

        # Check for exact duplicate
        if key in trie:
            existing_stage, _ = trie[key]
            raise OutputDuplicationError(f"'{path}' produced by both '{stage_name}' and '{existing_stage}'")

        # Check if new output is parent of existing outputs
        if trie.has_subtrie(key):
            child_stage, child_path = next(iter(trie.values(prefix=key)))
            raise OverlappingOutputPathsError(f"'{path}' overlaps with child '{child_path}'")

        # Check if new output is child of existing output
        prefix_item = trie.shortest_prefix(key)
        if prefix_item is not None and prefix_item.value is not None:
            parent_stage, parent_path = prefix_item.value
            raise OverlappingOutputPathsError(f"'{path}' overlaps with parent '{parent_path}'")

        trie[key] = (stage_name, path)

    return trie
```

With path components as keys:
- `("data", "train.csv")` does NOT have `("data", "t")` as a prefix
- `("data-backup",)` does NOT have `("data",)` as a prefix
- `("data", "file.csv")` DOES have `("data",)` as a prefix (correct overlap detection)

## Key Insight

Path relationships are defined by **component boundaries**, not character positions. A trie with `Path.parts` as keys inherently enforces component-level matching because each path segment becomes a distinct node in the trie structure.

The pygtrie library provides efficient O(k) operations where k is the number of path components:
- `has_subtrie(key)` - check if key is a prefix of any stored path
- `shortest_prefix(key)` - find if any stored path is a prefix of key
- Standard dict operations for exact matches

Pivot uses this in several places. `StageRegistry.add_existing` (`registry.py`) keeps a `pygtrie.Trie` of every registered output's workspace path and raises `OutputPathConflictError` when a new output equals, contains, or lies inside another's; each worker resolves paths in its own `WorkspaceStore`, so the registry is the only place that sees all outputs. Once every output is registered, `Pipeline._check_inputs_against_outputs` runs each input binding through `StageRegistry.check_input_path` against the same trie, so an input cannot read an output file, or a directory that holds one, without a DAG edge. `status.py` builds a trie of tracked (`.pvt`) paths and `explain.py` finds the tracked directory that contains a dependency. `storage/path_forms.py` holds the two forms of a path, its normalized and its resolved path (`resolved`, `forms`), the tries keyed by their parts (`parts_trie`, `forms_trie`) and the questions asked of them (`enclosing`, `held`, `overlapping`), and each caller asks in its own order: `engine/graph.py` (the tracked-file pass of `get_runnable_stages`, `_tracked_file_errors`) asks whether a dependency is or lies inside a tracked path, by either form, before it asks which ones it holds, and `tracked_output_refusal` (`storage/ownership.py`) asks the normalized form of a missing tracked file whether it is, lies inside or holds a stage output before it asks the resolved form. Every check of missing tracked files against stage outputs builds its error in `tracked_output_refusal`: the run's pre-flight (`executor/core.py` `verify_tracked_files`) and the check of a mapped stage's instances (`expansion.plan_reached`), which every prediction takes through the run's own start and expansion step. For a prediction with `--checkout-missing`, `_restore_creates` decides which missing dependencies the restore creates: a trie of the restorable tracked paths, each keyed by both its forms and built at the first missing dependency it is asked about, then a set lookup of the dependency's parts relative to each restorable path that holds it (`executor.core.MissingTrackedFiles.restored`). A dependency that the restore creates, or that holds a path the restore creates, counts as present (`validate_dependency_sources`' `created`), so a directory among them still goes through the contains pass. The prediction then hashes a directory on disk that holds a restorable path as the restore leaves it: `explain.RestoredTracked` keys each restorable path by its resolved directory and its name (`parts_trie`), and a directory holds it when that key lies inside the directory's resolved path.
