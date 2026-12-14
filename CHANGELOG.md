# Changelog

The release notes of every version are on the GitHub Releases page:
https://github.com/sjawhar/pivot/releases

## Unreleased

### Features

- `core.keyed_index_distributions` opts named package-index distributions into installed-file
  `dist:` keys, using the same hashing and RECORD refusals as version-control installs.
  Names must be valid PEP 508 distribution names and compare after PEP 503 normalisation.
  The default empty list leaves existing manifests unchanged.

### Performance

- Skip shared-value aggregation in non-recording fingerprint projections that cannot
  contain two binding holders. Ordinary traversal and cache validation are unchanged.

### Bug Fixes

- Retain `Annotated` metadata when pairing observations under shared fingerprint keys.
  Unreadable relation state uses a per-object fallback and warns instead of leaving a stale
  result cached; readable metadata remains portable.
- Keep collected deep enum-value refusals at their original value-root paths while
  retaining the enum's identity relationships.
- Keep deferred TUI header title updates within the App and Header pump lifetimes,
  including initial callbacks during partial Header removal. A missing title
  in a live, attached Header still reports its error.
