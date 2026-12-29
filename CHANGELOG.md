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

- Keep deferred TUI header title updates within the App and Header pump lifetimes,
  including initial callbacks during partial Header removal. A missing title
  in a live, attached Header still reports its error.
- A lock guards the metric table every thread of a process records into, so a name one thread
  records for the first time no longer lands while another iterates the table, which raised
  `RuntimeError: dictionary changed size during iteration`. `metrics.count` now records only
  while metrics are on, as `start` and `end` do, so `PIVOT_METRICS=0`, which turns metrics off,
  no longer prints a block of counters.
- Each S3 client takes the current project's `remote.retries` and `remote.connect_timeout`, so
  a `pivot.api` call that reads another project in the same process, and a watch run after a
  config reload, no longer use the settings of the first project read.
- An edit in place that leaves a file its size and modification time (`cp -p` from a file with the
  same time, `tar --overwrite`, `touch -r` after an edit) is no longer taken for the
  file as it was: `pivot repro` runs the stages that read it. An output that is edited while its
  stage commits is no longer recorded as the stage's. Each file is read once again by the first
  command after the upgrade, because an entry of an earlier version does not hold the change time
  this needs.
- A copy with other bytes than the output had when it was hashed is no longer stored in the cache:
  the stage fails, and so does `pivot track`. Before, every later run and every project
  that shares the cache took such a copy for the output. One that an earlier version stored stays
  wrong.
- A cache object that a program changed through an output that links to it is no longer restored
  as the output: a warning names it, the stage runs again or `pivot pull` fetches it, and the
  right file takes its place. `pivot checkout` and `pivot get` no longer hand it out, `pivot
  push` no longer sends it, and `pivot verify` reports it.
- The next run of a watch or a server reads a `code_deps` file of a `@no_fingerprint` stage again
  after an edit in place that keeps its size and sets its modification time back, and a watch no
  longer takes such an edit of an output for its own write.
- A result is no longer kept if one of the stage's inputs changed while the stage ran, also if the
  old bytes are back afterwards: Pivot names the file in a warning, and the next run reruns the
  stage. **A stage that writes to its own input, even the same bytes, now runs every time**; let it
  write to a copy.
- Pivot no longer remembers the hash of a file that a program has open for writing as Pivot reads
  it, and hashes the copy of such an output before it stores it. Before, a write call that was
  still running, or a second write through mapped memory (`mmap`, `numpy.memmap`), could change the
  bytes unseen. Linux can tell this for your own files on most local disks. Elsewhere Pivot hashes
  each copy before it stores it, but such a write can still leave it with a wrong remembered hash.
