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

- A stage that reaches several objects under one fingerprint key, such as a function name
  defined twice, reruns when a value of any of them changes, including a swap of values between
  them. Where Pivot cannot read the state that tells those objects apart, the stage reruns on
  every run and logs a warning.
- Keep deferred TUI header title updates within the App and Header pump lifetimes,
  including initial callbacks during partial Header removal. A missing title
  in a live, attached Header still reports its error.
