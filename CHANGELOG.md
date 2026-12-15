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
  them. Where only state Pivot cannot read, or a copy of their values, tells those objects
  apart, the stage reruns in every new process and after every watch reload, and logs a warning
  naming the stage, the key and the two objects; a second run against one loaded pipeline is
  cached, except for a `Pipeline.map` instance, which reruns on every run. Each run in a new
  process or after a watch reload writes its lock with new bytes, and `pivot verify` fails the
  stage and every stage downstream of it.
- Keep deferred TUI header title updates within the App and Header pump lifetimes,
  including initial callbacks during partial Header removal. A missing title
  in a live, attached Header still reports its error.
