from __future__ import annotations

import importlib
import sys
import threading
import time
from typing import TYPE_CHECKING

import pytest

from pivot.storage import run_writes

if TYPE_CHECKING:
    import pathlib

_THREADS = 16
_NOTES = 200


class _RefusingFinder:
    """A meta path finder whose cache drop raises, as a third-party finder's can."""

    def find_spec(self, *_args: object) -> None:
        return None

    def invalidate_caches(self) -> None:
        raise RuntimeError("finder refused invalidation")


class _WriteFailedError(Exception):
    pass


def test_notes_from_many_threads_each_count_and_never_overlap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Notes of the run's writes made from many threads at once, as the checkout restores make
    them, each start a generation of their own, and no two drop the import caches at the same
    time, which `importlib.invalidate_caches` cannot take: it deletes entries of
    `sys.path_importer_cache` from a copy of it."""
    inside = list[int]()
    overlaps = list[int]()

    def invalidate_caches() -> None:
        inside.append(1)
        if len(inside) > 1:
            overlaps.append(len(inside))
        time.sleep(0)
        inside.pop()

    monkeypatch.setattr(importlib, "invalidate_caches", invalidate_caches)
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        before = run_writes.disk_writes()
        threads = [
            threading.Thread(target=lambda: [run_writes.disk_written() for _ in range(_NOTES)])
            for _ in range(_THREADS)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    finally:
        sys.setswitchinterval(interval)

    assert overlaps == []
    assert run_writes.disk_writes() - before == _THREADS * _NOTES


def test_a_note_whose_cache_drop_raises_still_starts_a_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A finder that refuses to drop its caches fails the note, and the write it notes still
    starts a new generation: a memo entry read before the write is asked again."""
    monkeypatch.setattr(sys, "meta_path", [*sys.meta_path, _RefusingFinder()])
    before = run_writes.disk_writes()

    with pytest.raises(RuntimeError, match="finder refused invalidation"):
        run_writes.disk_written()

    assert run_writes.disk_writes() == before + 1


@pytest.mark.parametrize("refused", [False, True], ids=["note-holds", "note-refused"])
def test_a_block_that_raises_keeps_its_error_and_is_noted(
    monkeypatch: pytest.MonkeyPatch, refused: bool
) -> None:
    """A write that fails part way may have written before it: its block is noted, and its own
    error is the one raised, also where the note itself fails."""
    if refused:
        monkeypatch.setattr(sys, "meta_path", [*sys.meta_path, _RefusingFinder()])
    failure = _WriteFailedError("restore failed part way")
    before = run_writes.disk_writes()

    with pytest.raises(_WriteFailedError) as raised, run_writes.noting():
        raise failure

    assert raised.value is failure
    assert run_writes.disk_writes() == before + 1


def test_a_block_that_completes_raises_the_notes_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With nothing raised by the block, a note that fails is the error raised, after the
    generation moved."""
    monkeypatch.setattr(sys, "meta_path", [*sys.meta_path, _RefusingFinder()])
    before = run_writes.disk_writes()
    written = list[str]()

    with pytest.raises(RuntimeError, match="finder refused invalidation"), run_writes.noting():
        written.append("restored")

    assert written == ["restored"]
    assert run_writes.disk_writes() == before + 1


def test_a_block_that_completes_is_noted_once() -> None:
    """A block that completes starts exactly one generation, after its writes."""
    before = run_writes.disk_writes()
    seen = list[int]()

    with run_writes.noting():
        seen.append(run_writes.disk_writes())

    assert seen == [before]
    assert run_writes.disk_writes() == before + 1


def test_each_batch_resolves_the_directories_it_wrote_in_as_they_stand(
    tmp_path: pathlib.Path,
) -> None:
    """A batch notes each path with its directory resolved, as it stands when noted, two paths
    of one directory alike; a later batch resolves that directory again, here once it is a link
    to another directory."""
    base = tmp_path.resolve()
    directory, other = base / "d", base / "other"
    directory.mkdir()
    other.mkdir()
    before = run_writes.disk_writes()

    run_writes.disk_written([directory / "a", directory / "b"])
    directory.rmdir()
    directory.symlink_to(other, target_is_directory=True)
    run_writes.disk_written([directory / "a"])

    assert run_writes.writes_since(before) == (
        str(other / "a"),
        str(directory / "a"),
        str(directory / "b"),
    )
