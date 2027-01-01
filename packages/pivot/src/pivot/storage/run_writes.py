"""The generation of the run's writes to the workspace in this process, and the paths each batch
wrote. Each restore, removal, output checkout or completed worker's output batch drops the import
system's caches, so the run's next module lookup reads the disk as a new process does, and
starts a new generation, at which the run's memo asks a disk read made at an earlier one again
(`fingerprint`); a reader that keeps the paths each answer read asks which of them a later batch
wrote instead (`writes_since`)."""

from __future__ import annotations

import collections
import contextlib
import importlib
import os
import threading
from typing import TYPE_CHECKING, Final, final

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

STAGED: Final = ".pivot-staged"
"""How the name of an output begins while its stage writes it, beside the output's own place."""

# The most batches, and the most paths, the log keeps (`writes_since`): a long watch session
# writes without end, and a reader whose answer predates the oldest batch kept reads it again.
_LOG_BATCHES = 1024
_LOG_PATHS = 16384


@final
class _Log:
    """Each batch's generation and the paths it wrote (`_entry`), oldest first; None for a batch
    whose paths are not known."""

    __slots__ = ("batches", "paths")

    def __init__(self) -> None:
        self.batches = collections.deque[tuple[int, tuple[str, ...] | None]]()
        self.paths = 0  # how many paths `batches` holds

    def add(self, generation: int, written: tuple[str, ...] | None) -> None:
        self.batches.append((generation, written))
        self.paths += 0 if written is None else len(written)
        while len(self.batches) > _LOG_BATCHES or self.paths > _LOG_PATHS:
            _, dropped = self.batches.popleft()
            self.paths -= 0 if dropped is None else len(dropped)

    def since(self, generation: int, now: int) -> tuple[str, ...] | None:
        if generation >= now:
            return ()
        if not self.batches or self.batches[0][0] > generation + 1:
            return None
        found = list[str]()
        for logged, written in reversed(self.batches):
            if logged <= generation:
                break
            if written is None:
                return None
            found.extend(written)
        return tuple(found)


# Process-wide, as the import system's caches it goes with are: the run's writes and the
# fingerprints that read the disk after them run on different threads.
_lock = threading.Lock()
_generation = 0
_log = _Log()


def disk_written(paths: Iterable[str | os.PathLike[str]] | None = None) -> None:
    """Note a batch of the run's writes to the workspace at `paths`, each the path a write
    names (a file, a directory a restore or a removal wrote whole), not the directories above it
    that the write made where they were missing: a reader of `writes_since` takes a write as
    reaching a path it found missing above it. None where the paths are not known, which every
    reader takes as reaching each answer it kept. Drop the import system's caches of directories
    it listed and of path entries it found missing (`importlib.invalidate_caches`), then start a
    new generation (`disk_writes`) and log the paths, also when a finder's drop raises. The drop
    comes first: a read on another thread that takes the new generation is then made through
    caches already dropped. One note at a time: `invalidate_caches` deletes entries of
    `sys.path_importer_cache` from a copy of it, so a second call meanwhile raises `KeyError`, and
    a count two threads raise at once can lose one. A prediction writes nothing, so it never
    calls this."""
    global _generation
    written: tuple[str, ...] | None = None
    if paths is not None:
        resolved = dict[str, str]()
        try:
            written = tuple(_entry(path, resolved) for path in paths)
        except ValueError:  # a NUL character: no path to compare
            written = None
    with _lock:
        try:
            importlib.invalidate_caches()
        finally:
            _generation += 1
            _log.add(_generation, written)


def disk_changed() -> None:
    """Start a new generation for a change that a fingerprint met between two of its reads
    (`fingerprint.until_current`), whoever made it: each answer kept from before is asked again.
    It writes nothing and leaves the import system's caches as they are, so a prediction may
    call it: a fingerprint's module lookup lists each directory itself
    (`restored_load.py`'s `_directory_spec`) and asks no finder that could hold an old list."""
    global _generation
    with _lock:
        _generation += 1
        _log.add(_generation, None)


def _entry(path: str | os.PathLike[str], resolved: dict[str, str]) -> str:
    """The absolute `path` with its directory resolved and its last name kept: the entry a write
    made or removed, not what a symbolic link it made names, as a reader keeps the paths it
    read. `resolved` holds each directory the batch resolved already, as `os.path.realpath`
    reads each name of one."""
    directory, name = os.path.split(os.path.abspath(path))
    real = resolved.get(directory)
    if real is None:
        real = resolved[directory] = os.path.realpath(directory)
    return os.path.join(real, name)


@contextlib.contextmanager
def noting(paths: Iterable[str | os.PathLike[str]] | None = None) -> Iterator[None]:
    """Note the block's writes at `paths` at its end (`disk_written`), whatever it raises: a
    write that fails may have written before it. A failure of the note is raised only when the
    block raised nothing, so a failed write keeps its own error."""
    written = None if paths is None else list(paths)
    completed = False
    try:
        yield
        completed = True
    finally:
        try:
            disk_written(written)
        except BaseException:
            if completed:
                raise


def disk_writes() -> int:
    """The generation of the run's writes (`disk_written`): a disk read made at an earlier one
    may no longer answer as it did."""
    return _generation


def writes_since(generation: int) -> tuple[str, ...] | None:
    """Each path the run's writes after its `generation` wrote, as `disk_written` logged it;
    None where one of those batches named no paths, or the log no longer holds every batch since
    then (it keeps at most `_LOG_BATCHES` batches and `_LOG_PATHS` paths)."""
    with _lock:
        return _log.since(generation, _generation)
