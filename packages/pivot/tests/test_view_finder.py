"""The parent's side of a child that imports through the run's earlier writes (`view_finder`):
the records it gives the child of each path those writes change (`overlay_records`), the bytes
of an object only a download publishes, which it gives each ask of the child
(`object_answers.ObjectBytes`, `object_answers.asked`) until the child ended, and its own lookups
through a prediction's view."""

import contextlib
import errno
import importlib.machinery
import logging
import os
import pathlib
import sys
import threading
import tracemalloc
import zipfile
import zipimport
from typing import TYPE_CHECKING

import pytest
import xxhash

from pivot import (
    config,
    fingerprint,
    object_answers,
    path_walk,
    read_warnings,
    restored_archive,
    restored_records,
    view_finder,
)
from pivot import types as pivot_types
from pivot.storage import cache, lock, restore_record, workspace

if TYPE_CHECKING:
    from collections.abc import Callable

    from _typeshed.importlib import PathEntryFinderProtocol
    from pytest_mock import MockerFixture

_EXTENSION = importlib.machinery.EXTENSION_SUFFIXES[0]
_DATA = b"\x7fELF not a real extension, never loaded\n"
_KEY = xxhash.xxh64(_DATA).hexdigest()


def _helper_link(root: pathlib.Path, key: str) -> restore_record.Restored:
    """A restored file of object `key`, checked out as a symlink to that object in the cache under
    `root`."""
    return restore_record.Restored(
        pivot_types.FileHash(hash=key, isexec=False),
        None,
        size=len(_DATA),
        checkouts={
            "": restore_record.Checkout(
                config.CheckoutMode.SYMLINK, cache.get_cache_path(root / "cache", key)
            )
        },
    )


def _helper_downloaded(root: pathlib.Path, objects: dict[str, bytes]) -> cache.Published:
    """The cache under `root`, which lacks each object of `objects` (by key) that a download of
    the run publishes, its bytes read from the remote."""
    published = cache.Published(root / "cache", read_object=objects.get)
    published.add_row(list(objects), {})
    return published


def _helper_extension_read(
    root: pathlib.Path, published: cache.Published, view: workspace.Foreseen
) -> bytes | None:
    """The bytes of the private copy a child given the records of `view` creates the extension
    module of `_KEY`'s object in the cache from; None where its records give it none."""
    target = str(cache.get_cache_path(root / "cache", _KEY))
    with contextlib.ExitStack() as scratch:
        changes = view_finder.overlay_records(lock.ForeseenStores(published, view), scratch)
        copy = restored_records.RecordsBackend(changes.records, path_walk).extension(target)
        return None if copy is None else pathlib.Path(copy).read_bytes()


@pytest.mark.parametrize(
    "other",
    [
        pytest.param("_x.so.orig", id="a-second-name-from-a-shallower-restore"),
        pytest.param(None, id="one-name"),
    ],
)
def test_an_object_only_a_download_publishes_is_an_extension_under_any_of_its_link_names(
    tmp_path: pathlib.Path, other: str | None
) -> None:
    """A restore links `proj/lib/_x<extension suffix>` to an object only a download of the run
    publishes; another, with a shallower root, links `_x.so.orig` to it too, or there is no other
    link. The run downloads the object, makes the links and loads `_x` from it: the child's
    records give the object as an extension module, created from a private copy of the
    downloaded bytes, under either name."""
    root = tmp_path.resolve()
    published = _helper_downloaded(root, {_KEY: _DATA})
    view = workspace.Foreseen.empty()
    view.restore(root / "proj" / "lib" / f"_x{_EXTENSION}", _helper_link(root, _KEY))
    if other is not None:
        view.restore(root / other, _helper_link(root, _KEY))

    assert _helper_extension_read(root, published, view) == _DATA


def test_an_extension_linked_to_an_object_that_stands_gets_no_private_copy(
    tmp_path: pathlib.Path, mocker: "MockerFixture"
) -> None:
    """A restore links `proj/_x<extension suffix>` to its object, which the cache holds: a child
    creates the module from that object where it stands, as the run does through the link, so
    the parent makes no private copy of it."""
    root = tmp_path.resolve()
    target = cache.get_cache_path(root / "cache", _KEY)
    target.parent.mkdir(parents=True)
    target.write_bytes(_DATA)
    view = workspace.Foreseen.empty()
    view.restore(root / "proj" / f"_x{_EXTENSION}", _helper_link(root, _KEY))
    placed = mocker.spy(view_finder._Extensions, "place")

    with contextlib.ExitStack() as scratch:
        changes = view_finder.overlay_records(
            lock.ForeseenStores(cache.Published(root / "cache"), view), scratch
        )

    assert placed.call_count == 0
    assert changes.fds == ()
    assert (
        restored_records.RecordsBackend(changes.records, path_walk).extension(str(target)) is None
    )


def _helper_child(
    root: pathlib.Path, keys: list[str], ask: tuple[int, int] | None
) -> restored_records.RecordsBackend:
    """A child's records of `proj/<key>.bin` for each of `keys`, a file of that object named by
    its digest alone, asking this process for its bytes on `ask`."""
    records = {
        str(root / "proj" / f"{key}.bin"): restored_records.record(
            0o100444, restored_records.digest_payload(key)
        )
        for key in keys
    }
    return restored_records.RecordsBackend(records, path_walk, ask)


def _helper_failing_reads(
    objects: dict[str, bytes], error: type[Exception]
) -> "cache.ObjectReader":
    def read(key: str) -> bytes | None:
        if key not in objects:
            raise error(f"no reader for {key}")
        return objects[key]

    return read


@pytest.mark.parametrize("error", [ValueError, OSError], ids=["value-error", "os-error"])
def test_an_ask_whose_read_raises_is_answered_as_failed_and_the_next_ask_served(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture, error: type[Exception]
) -> None:
    """A child asks for the bytes of two objects only a download of the run publishes. The
    remote read of the first raises. Pivot logs the error and answers that ask as failed, then
    serves the second ask."""
    root = tmp_path.resolve()
    broken, kept = "0123456789abcdef", xxhash.xxh64(b"kept\n").hexdigest()
    published = cache.Published(
        root / "cache", read_object=_helper_failing_reads({kept: b"kept\n"}, error)
    )
    published.add_row([broken, kept], {})

    with object_answers.asked(
        object_answers.ObjectBytes(published, frozenset({broken, kept}))
    ) as ask:
        child = _helper_child(root, [broken, kept], ask)
        with pytest.raises(OSError, match="could not read"):
            child.read_bytes(str(root / "proj" / f"{broken}.bin"))
        read = child.read_bytes(str(root / "proj" / f"{kept}.bin"))

    assert read == b"kept\n"
    assert f"no reader for {broken}" in caplog.text


_HELD_LOGGER = read_warnings.holdable_logger("tests.test_view_finder.remote")


def _helper_warned_reads(key: str) -> bytes | None:
    _HELD_LOGGER.warning("Could not read object %s from the remote", key)
    return None


@pytest.mark.parametrize(
    ("held", "warned"),
    [
        pytest.param(True, False, id="a-context-that-holds-warnings-back"),
        pytest.param(False, True, id="a-context-that-shows-them"),
    ],
)
def test_a_childs_ask_warns_in_the_context_that_made_the_child(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture, held: bool, warned: bool
) -> None:
    """A child asks for the bytes of an object whose remote read fails and warns. Made where the
    command holds back the warnings of a stage it does not show (`pivot status` of a target, RPC
    `explain`), the ask's read warns nothing, as the same read in that context does; made where
    warnings show, it warns."""
    root = tmp_path.resolve()
    published = cache.Published(root / "cache", read_object=_helper_warned_reads)
    published.add_row([_KEY], {})
    caplog.set_level(logging.WARNING, logger=_HELD_LOGGER.name)

    with read_warnings.held_back_in_context() if held else contextlib.nullcontext():
        objects = object_answers.ObjectBytes(published, frozenset({_KEY}))
        with (
            object_answers.asked(objects) as ask,
            pytest.raises(OSError, match="could not read"),
        ):
            _helper_child(root, [_KEY], ask).read_bytes(str(root / "proj" / f"{_KEY}.bin"))

    assert (f"Could not read object {_KEY}" in caplog.text) is warned


def test_a_copy_of_a_childs_ask_end_left_open_does_not_hold_the_block(
    tmp_path: pathlib.Path,
) -> None:
    """A process a child's import started and left running holds a copy of the child's end of
    the pipe it asks on, which nothing closes until that process exits. The child asks once and
    ends; the block ends then, its serve with it, without waiting for the copy to close."""
    root = tmp_path.resolve()
    objects = object_answers.ObjectBytes(_helper_downloaded(root, {_KEY: _DATA}), frozenset({_KEY}))
    copies = list[int]()
    reads = list[bytes]()
    ended = threading.Event()

    def child_ends() -> None:
        with object_answers.asked(objects) as ask:
            assert ask is not None
            copies.append(os.dup(ask[0]))
            reads.append(
                _helper_child(root, [_KEY], ask).read_bytes(str(root / "proj" / f"{_KEY}.bin"))
            )
        ended.set()

    block = threading.Thread(target=child_ends, daemon=True)
    block.start()
    try:
        assert ended.wait(5), "the block waited for the copy of the child's end to close"
    finally:
        for fd in copies:
            os.close(fd)
        block.join(5)

    assert reads == [_DATA]


def test_a_block_whose_end_of_the_serve_is_interrupted_still_closes_its_ends_and_the_serve(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ctrl-C reaches the block while it ends the serve (`object_answers._end_serve`): the block
    still closes its own ends of the pipes, so the serve, whose asks then end, ends and closes
    its ends too, and the interrupt goes on."""
    root = tmp_path.resolve()
    objects = object_answers.ObjectBytes(_helper_downloaded(root, {_KEY: _DATA}), frozenset({_KEY}))
    running = set(threading.enumerate())
    held = list[int]()

    def interrupted(asked: int, answer: int) -> None:
        del asked, answer
        raise KeyboardInterrupt

    monkeypatch.setattr(object_answers, "_end_serve", interrupted)
    with pytest.raises(KeyboardInterrupt), object_answers.asked(objects) as ask:
        assert ask is not None
        held.extend(ask)
    serves = [thread for thread in threading.enumerate() if thread not in running]
    for thread in serves:
        thread.join(5)

    assert [thread.name for thread in serves if thread.is_alive()] == []
    for fd in held:
        with pytest.raises(OSError, match="Bad file descriptor"):
            os.fstat(fd)


@pytest.mark.parametrize("refused", ["second-pipe", "serve-thread"])
def test_a_child_whose_asks_cannot_be_served_gives_no_report_and_leaves_no_descriptor_open(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, refused: str
) -> None:
    """The system refuses the second pipe of a child's asks, or the thread that answers them
    (`asked`): the child is not started, its report is none, with why, and no descriptor made
    for it stays open."""
    root = tmp_path.resolve()
    objects = object_answers.ObjectBytes(_helper_downloaded(root, {_KEY: _DATA}), frozenset({_KEY}))
    pipe, start = os.pipe, threading.Thread.start
    made = list[int]()

    def refusing_pipe() -> tuple[int, int]:
        if made:
            raise OSError(errno.EMFILE, "Too many open files")
        pair = pipe()
        made.extend(pair)
        return pair

    def refusing_start(thread: threading.Thread) -> None:
        if thread.name == "pivot-object-bytes":
            raise RuntimeError("can't start new thread")
        start(thread)

    opened = sorted(os.listdir("/proc/self/fd"))
    if refused == "second-pipe":
        monkeypatch.setattr(os, "pipe", refusing_pipe)
    else:
        monkeypatch.setattr(threading.Thread, "start", refusing_start)
    try:
        report, why = view_finder.overlay_child(
            [sys.executable, "-c", "raise SystemExit(5)"],
            view_finder.OverlayRecords({}, (), objects),
            [],
            [],
            env=dict(os.environ),
        )
    finally:
        monkeypatch.undo()

    assert (report, sorted(os.listdir("/proc/self/fd"))) == (None, opened)
    assert why is not None and why.startswith("OSError: "), why


def test_archive_byte_checks_reuse_a_digest_without_retaining_the_archive_bytes(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lookup through a prediction's view reads the archive. Its byte fact is checked across
    stage scopes through that view, retaining a digest rather than the archive's bytes; a
    16 MiB archive therefore occupies less than 1 MiB once those reads return."""
    root = tmp_path.resolve()
    archive = root / "lib.zip"
    with zipfile.ZipFile(archive, "w") as written:
        written.writestr("vr_za.py", "A = 1\n")
        written.writestr("vr_zb.py", "B = 1\n")
        written.writestr("large.bin", b"x" * 2**24)
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    sys.path_importer_cache.pop(str(archive), None)
    stores = lock.ForeseenStores(cache.Published(root / "cache"), workspace.Foreseen.empty())

    tracemalloc.start()
    try:
        found = view_finder.find_spec("vr_za", [str(archive)], stores)
        assert found is not None and found.origin == str(archive / "vr_za.py")
        del found
        with fingerprint.stage_fingerprint_scope("p/one", stores):
            first = fingerprint.import_read("bytes", str(archive))
        with fingerprint.stage_fingerprint_scope("p/two", stores):
            second = fingerprint.import_read("bytes", str(archive))
        retained, _peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert first == second == xxhash.xxh64(archive.read_bytes()).hexdigest()
    assert retained < 2**20, retained


def test_later_lookups_through_a_view_read_only_the_members_of_a_search_path_archive(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first lookup through a prediction's view reads a search path archive whole, for the
    digest its bytes fact answers; each later lookup through that view keeps that digest and the
    archive's table, and reads only the members it selects: a 16 MiB archive peaks below 1 MiB
    in each."""
    root = tmp_path.resolve()
    archive = root / "lib.zip"
    with zipfile.ZipFile(archive, "w") as written:
        written.writestr("vr_za.py", "A = 1\n")
        written.writestr("large.bin", b"x" * 2**24)
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    sys.path_importer_cache.pop(str(archive), None)
    stores = lock.ForeseenStores(cache.Published(root / "cache"), workspace.Foreseen.empty())
    first = view_finder.find_spec("vr_za", [str(archive)], stores)
    assert first is not None and first.origin == str(archive / "vr_za.py")
    del first

    tracemalloc.start()
    try:
        for _ in range(3):
            found = view_finder.find_spec("vr_za", [str(archive)], stores)
            assert found is not None and found.origin == str(archive / "vr_za.py")
            del found
        _retained, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < 2**20, peak


class _HeldArchiveFinder(zipimport.zipimporter):
    """zipimport's finder, held for an archive where no hook of `sys.path_hooks` makes it."""


def test_a_held_zipimporters_lookup_keeps_no_directory_a_later_lookup_lacks(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """A lookup through a prediction's view of `vr_zk` in `lib.zip`, which the run's writes leave
    untouched, asks the zipimporter this process holds for it, which reads the archive's directory
    itself: the lookup records the digest of the archive's bytes and reads no directory. A later
    lookup through that view, with no finder held, reads the directory and finds the module."""
    root = tmp_path.resolve()
    archive = root / "lib.zip"
    with zipfile.ZipFile(archive, "w") as written:
        written.writestr("vr_zk.py", "VALUE = 1\n")
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    sys.path_importer_cache[str(archive)] = _HeldArchiveFinder(str(archive))
    stores = lock.ForeseenStores(cache.Published(root / "cache"), workspace.Foreseen.empty())
    tables = mocker.spy(restored_archive, "table")
    facts = dict[tuple[str, str], object]()

    def observe(op: str, key: str, answer: object) -> None:
        facts.setdefault((op, key), answer)

    held = view_finder.find_spec("vr_zk", [str(archive)], stores, observe=observe)
    read_by_held = tables.call_count
    del sys.path_importer_cache[str(archive)]
    hooked = view_finder.find_spec("vr_zk", [str(archive)], stores)

    assert held is not None and isinstance(held.loader, _HeldArchiveFinder)
    assert facts[("bytes", str(archive))] == xxhash.xxh64(archive.read_bytes()).hexdigest()
    assert read_by_held == 0
    assert hooked is not None and hooked.origin == str(archive / "vr_zk.py")
    assert tables.call_count == 1


def _helper_directory(root: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """The project root `root`, holding `vr_ff.py`, as a search path entry."""
    del monkeypatch
    root.mkdir()
    (root / "vr_ff.py").write_text("VALUE = 1\n")
    return root


def _helper_inside_archive(root: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """The directory `sub` inside the archive `root/a.zip`, holding `vr_ff.py`, as a search path
    entry, which zipimport's hook takes."""
    del monkeypatch
    root.mkdir()
    with zipfile.ZipFile(root / "a.zip", "w") as archive:
        archive.writestr("sub/vr_ff.py", "VALUE = 1\n")
    return root / "a.zip" / "sub"


class _SourceOnlyFinder(importlib.machinery.FileFinder):
    """A subclass of Python's filesystem finder that keeps its lookup."""


def _helper_subclass_hooked(root: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """`_helper_directory`, with a hook `_SourceOnlyFinder.path_hook` made first in
    `sys.path_hooks`."""
    hook = _SourceOnlyFinder.path_hook((importlib.machinery.SourceFileLoader, [".py"]))
    monkeypatch.setattr(sys, "path_hooks", [hook, *sys.path_hooks])
    return _helper_directory(root, monkeypatch)


def _helper_bytecode_finder(entry: pathlib.Path) -> "PathEntryFinderProtocol":
    """Python's own filesystem finder of `entry` that loads bytecode alone, which no hook of
    `sys.path_hooks` makes."""
    return importlib.machinery.FileFinder(
        str(entry),
        (importlib.machinery.SourcelessFileLoader, importlib.machinery.BYTECODE_SUFFIXES),
    )


def _helper_hooked_finder(entry: pathlib.Path) -> "PathEntryFinderProtocol":
    """The finder `PathFinder` makes and holds for `entry` as an import through it asks for one,
    which reads no module."""
    importlib.machinery.PathFinder.find_spec("vr_ff", [str(entry)])
    made = sys.path_importer_cache[str(entry)]
    assert made is not None
    return made


def _helper_subclass_finder(entry: pathlib.Path) -> "PathEntryFinderProtocol":
    """`_helper_hooked_finder`, which the hook of `_helper_subclass_hooked` makes."""
    made = _helper_hooked_finder(entry)
    assert type(made) is _SourceOnlyFinder, made
    return made


@pytest.mark.parametrize(
    ("entry", "held", "alike"),
    [
        pytest.param(
            _helper_directory, _helper_hooked_finder, True, id="the-finder-the-path-hooks-make"
        ),
        pytest.param(
            _helper_inside_archive,
            _helper_hooked_finder,
            True,
            id="zipimports-finder-of-a-directory-inside-an-archive",
        ),
        pytest.param(
            _helper_subclass_hooked,
            _helper_subclass_finder,
            True,
            id="the-finder-a-filefinder-subclasss-hook-makes",
        ),
        pytest.param(
            _helper_directory, _helper_bytecode_finder, False, id="a-finder-no-hook-makes"
        ),
    ],
)
def test_the_finder_fact_of_an_entry_answers_alike_before_and_after_this_process_holds_one(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    entry: "Callable[[pathlib.Path, pytest.MonkeyPatch], pathlib.Path]",
    held: "Callable[[pathlib.Path], PathEntryFinderProtocol]",
    alike: bool,
) -> None:
    """`sys.path_importer_cache` holds no finder for a search path entry (an import session's end
    dropped it), until an import through it makes the one the path hooks make: Python's own
    finder of the project root, zipimport's of a directory inside an archive, or the finder a
    hook of a `FileFinder` subclass makes. A lookup's fact of the entry's finder answers the same
    before and after, so a fingerprint that reads it on either side of that import is current.
    A held finder no hook makes (one that loads bytecode alone) is the lookup's own, and its fact
    names it."""
    path = entry(tmp_path.resolve() / "root", monkeypatch)
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    sys.path_importer_cache.pop(str(path), None)

    before = view_finder.lookup_fact("finder", str(path), None)
    sys.path_importer_cache[str(path)] = held(path)
    after = view_finder.lookup_fact("finder", str(path), None)

    assert (before == after) is alike, (before, after)
