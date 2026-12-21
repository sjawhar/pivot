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

Pivot uses component tries wherever paths can overlap:

- `StageRegistry.add_existing` (`registry.py`) keeps every registered output's workspace path
  in one trie. It raises `OutputPathConflictError` for equal, containing or contained paths.
  Workers resolve paths in their own `WorkspaceStore`, so only the registry sees all outputs.
- After output registration, `Pipeline._check_inputs_against_outputs` checks each input binding
  against the same trie. An input cannot read an output file or a directory holding one without
  a DAG edge.
- `status.py` indexes tracked `.pvt` paths; `explain.find_tracked_hash` finds the tracked
  directory containing a dependency.

`storage/path_forms.py` keeps normalized and view-resolved forms (`forms`), component tries
(`parts_trie`, `forms_trie`) and containment questions (`enclosing`, `held`, `overlapping`).
Callers choose their question order. `engine.graph._tracked_file_errors` checks whether a
dependency lies inside a tracked path before checking which tracked paths it holds.
`ownership.tracked_output_refusal` checks a missing tracked file's normalized form against
stage outputs before its resolved form. That one formatter serves the run's tracked preflight
and mapped-instance checks (`executor.core.verify_tracked_files`, `expansion.plan_reached`).

With `--checkout-missing`, the stage walk reads the ordered workspace record
(`workspace.Foreseen`), which holds each restore's entry. A restored entry is keyed where its
parent resolves, followed by its name; later removals delete it. `View.restored` answers reads
of that entry, its members and a directory the restore creates on the way to it, and
`View.writes_inside` gives the writes inside a directory, in their order, which the hash applies
to that directory's listing in place of its disk listing. Containment compares path components,
not string prefixes, and a directory hash follows no symlink below its root.
