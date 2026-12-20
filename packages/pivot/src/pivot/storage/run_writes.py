"""The generation of the run's writes to the workspace in this process. Each restore, removal,
output checkout or completed worker's output batch drops the import system's caches, so the
run's next module lookup reads the disk as a new process does, and starts a new generation, at
which the run's memo asks a disk read made at an earlier one again (`fingerprint`)."""

from __future__ import annotations

import importlib
import threading

# Process-wide, as the import system's caches it goes with are: the run's writes and the
# fingerprints that read the disk after them run on different threads.
_lock = threading.Lock()
_generation = 0


def disk_written() -> None:
    """Note a batch of the run's writes to the workspace: drop the import system's caches of
    directories it listed and of path entries it found missing (`importlib.invalidate_caches`),
    then start a new generation (`disk_writes`). One note at a time: `invalidate_caches` deletes
    entries of `sys.path_importer_cache` from a copy of it, so a second call meanwhile raises
    `KeyError`, and a count two threads raise at once can lose one. A prediction writes nothing,
    so it never calls this."""
    global _generation
    with _lock:
        importlib.invalidate_caches()
        _generation += 1


def disk_writes() -> int:
    """The generation of the run's writes (`disk_written`): a disk read made at an earlier one
    may no longer answer as it did."""
    return _generation
