"""The generation of the run's writes to the workspace in this process. Each restore, removal,
output checkout or completed worker's output batch drops the import system's caches, so the
run's next module lookup reads the disk as a new process does, and starts a new generation, at
which the run's memo asks a disk read made at an earlier one again (`fingerprint`)."""

from __future__ import annotations

import contextlib
import importlib
import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

# Process-wide, as the import system's caches it goes with are: the run's writes and the
# fingerprints that read the disk after them run on different threads.
_lock = threading.Lock()
_generation = 0


def disk_written() -> None:
    """Note a batch of the run's writes to the workspace: drop the import system's caches of
    directories it listed and of path entries it found missing (`importlib.invalidate_caches`),
    then start a new generation (`disk_writes`), also when a finder's drop raises. The drop
    comes first: a read on another thread that takes the new generation is then made through
    caches already dropped. One note at a time: `invalidate_caches` deletes entries of
    `sys.path_importer_cache` from a copy of it, so a second call meanwhile raises `KeyError`,
    and a count two threads raise at once can lose one. A prediction writes nothing, so it never
    calls this."""
    global _generation
    with _lock:
        try:
            importlib.invalidate_caches()
        finally:
            _generation += 1


@contextlib.contextmanager
def noting() -> Iterator[None]:
    """Note the block's writes at its end (`disk_written`), whatever it raises: a write that
    fails may have written before it. A failure of the note is raised only when the block
    raised nothing, so a failed write keeps its own error."""
    completed = False
    try:
        yield
        completed = True
    finally:
        try:
            disk_written()
        except BaseException:
            if completed:
                raise


def disk_writes() -> int:
    """The generation of the run's writes (`disk_written`): a disk read made at an earlier one
    may no longer answer as it did."""
    return _generation
