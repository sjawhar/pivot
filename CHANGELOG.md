# Changelog

The release notes of every version are on the GitHub Releases page:
https://github.com/sjawhar/pivot/releases

## Unreleased

### Features

- `core.keyed_index_distributions` opts named package-index distributions into installed-file
  `dist:` keys, using the same hashing and RECORD refusals as version-control installs.
  Names must be valid PEP 508 distribution names and compare after PEP 503 normalisation.
  The default empty list leaves existing manifests unchanged.

### Bug Fixes

- Keep deferred TUI header title updates within the title widget's mounted lifetime,
  so an update queued before shutdown cannot query a removed child.
