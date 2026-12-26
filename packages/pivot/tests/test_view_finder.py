"""The parent's side of a child that imports through the run's earlier writes (`view_finder`):
the records it gives the child of each path those writes change (`overlay_records`), the child
it starts with them (`overlay_child`), and its own lookups through a prediction's view."""

import contextlib
import errno
import functools
import importlib.machinery
import os
import pathlib
import sys
import threading
import tracemalloc
import zipimport
from typing import TYPE_CHECKING

import pytest
import xxhash

from pivot import (
    config,
    fingerprint,
    object_answers,
    path_walk,
    restored_archive,
    restored_records,
    view_finder,
)
from pivot import types as pivot_types
from pivot.storage import cache, lock, restore_record, workspace
from tests import test_restored_archive_replacements as replacement_rows

if TYPE_CHECKING:
    from collections.abc import Callable

    from _typeshed.importlib import PathEntryFinderProtocol
    from pytest_mock import MockerFixture

    # A search path archive of the memory rows (`_ARCHIVES`) under a root, holding the members
    # given: its path, the digest of its bytes and a prediction's view of the run's writes
    type ArchiveOf = Callable[
        [pathlib.Path, dict[str, bytes]], tuple[pathlib.Path, str, lock.ForeseenStores]
    ]

_EXTENSION = importlib.machinery.EXTENSION_SUFFIXES[0]
_DATA = b"\x7fELF not a real extension, never loaded\n"
_KEY = xxhash.xxh64(_DATA).hexdigest()
_SIZE = len(_DATA)


def _helper_link(root: pathlib.Path, key: str, size: int = _SIZE) -> restore_record.Restored:
    """A restored file of object `key`, `size` bytes, checked out as a symlink to that object in
    the cache under `root`."""
    return restore_record.Restored(
        pivot_types.FileHash(hash=key, isexec=False),
        None,
        size=size,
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


@pytest.mark.parametrize("refused", ["second-pipe", "serve-thread"])
def test_a_child_whose_asks_cannot_be_served_gives_no_report_and_leaves_no_descriptor_open(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, refused: str
) -> None:
    """The system refuses the second pipe of a child's asks, or the thread that answers them
    (`object_answers.asked`): the child is not started (`overlay_child`), its report is none,
    with why, and no descriptor made for it stays open."""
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


def _helper_restored_archive(
    root: pathlib.Path, members: dict[str, bytes]
) -> tuple[pathlib.Path, str, lock.ForeseenStores]:
    """`<root>/lib.zip` as a stage's restore leaves it, holding `members`, checked out as a link
    to its object in the cache under `root`; that object's key; and a prediction's view of that
    restore. No archive stands at that path on the disk."""
    data = replacement_rows._helper_stored(members)
    key = xxhash.xxh64(data).hexdigest()
    target = cache.get_cache_path(root / "cache", key)
    target.parent.mkdir(parents=True)
    target.write_bytes(data)
    view = workspace.Foreseen.empty()
    archive = root / "lib.zip"
    view.restore(archive, _helper_link(root, key, len(data)))
    return archive, key, lock.ForeseenStores(cache.Published(root / "cache"), view)


def _helper_untouched_archive(
    root: pathlib.Path, members: dict[str, bytes]
) -> tuple[pathlib.Path, str, lock.ForeseenStores]:
    """`<root>/lib.zip` on the disk, holding `members`, which the run's writes leave as it
    stands; the digest of its bytes; and a prediction's view of those writes."""
    data = replacement_rows._helper_stored(members)
    archive = root / "lib.zip"
    archive.write_bytes(data)
    stores = lock.ForeseenStores(cache.Published(root / "cache"), workspace.Foreseen.empty())
    return archive, xxhash.xxh64(data).hexdigest(), stores


# Each search path archive of the memory rows: one a restore leaves, and one the run's writes
# leave as it stands
_ARCHIVES = (
    pytest.param(_helper_restored_archive, id="restored"),
    pytest.param(_helper_untouched_archive, id="untouched"),
)


@pytest.mark.parametrize("archive_of", _ARCHIVES)
def test_archive_byte_checks_reuse_a_digest_without_retaining_the_archive_bytes(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    archive_of: "ArchiveOf",
) -> None:
    """A lookup through a prediction's view of a search path archive, one a restore leaves or
    one the run's writes leave as it stands, reads it with Pivot's own loader. Its byte fact is
    checked across stage scopes through that view, retaining a digest rather than the archive's
    bytes; a 16 MiB archive therefore occupies less than 1 MiB once those reads return."""
    root = tmp_path.resolve()
    archive, key, stores = archive_of(
        root, {"vr_za.py": b"A = 1\n", "vr_zb.py": b"B = 1\n", "large.bin": b"x" * 2**24}
    )
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    sys.path_importer_cache.pop(str(archive), None)

    tracemalloc.start()
    try:
        found = view_finder.find_spec("vr_za", [str(archive)], stores)
        assert found is not None and found.origin == str(archive / "vr_za.py")
        assert type(found.loader) is restored_archive.Loader
        del found
        with fingerprint.stage_fingerprint_scope("p/one", stores):
            first = fingerprint.import_read("bytes", str(archive))
        with fingerprint.stage_fingerprint_scope("p/two", stores):
            second = fingerprint.import_read("bytes", str(archive))
        retained, _peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert first == second == key
    assert retained < 2**20, retained


@pytest.mark.parametrize("archive_of", _ARCHIVES)
def test_later_lookups_through_a_view_read_only_the_members_of_a_search_path_archive(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    archive_of: "ArchiveOf",
) -> None:
    """The first lookup through a prediction's view of a search path archive, one a restore
    leaves or one the run's writes leave as it stands, reads its directory; each later lookup
    through that view keeps that directory and reads, with Pivot's own loader over a table of
    the lookup's own, only the members it selects: a 16 MiB archive peaks below 1 MiB in each."""
    root = tmp_path.resolve()
    archive, _key, stores = archive_of(root, {"vr_za.py": b"A = 1\n", "large.bin": b"x" * 2**24})
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    sys.path_importer_cache.pop(str(archive), None)
    first = view_finder.find_spec("vr_za", [str(archive)], stores)
    assert first is not None and first.origin == str(archive / "vr_za.py")
    del first

    tracemalloc.start()
    try:
        for _ in range(3):
            found = view_finder.find_spec("vr_za", [str(archive)], stores)
            assert found is not None and found.origin == str(archive / "vr_za.py")
            assert type(found.loader) is restored_archive.Loader
            del found
        _retained, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < 2**20, peak


def _helper_bytes_read() -> int:
    """The bytes this process has read through system calls so far (Linux's `rchar`)."""
    with open("/proc/self/io") as counts:
        return int(counts.readline().split()[1])


def _helper_through_the_disk(stores: lock.ForeseenStores) -> None:
    """No prediction's view: a lookup reads the disk, as the pool's start check asks it."""
    del stores


def _helper_through_the_view(stores: lock.ForeseenStores) -> lock.ForeseenStores:
    """The prediction's view `stores` itself."""
    return stores


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads Linux's /proc/self/io")
@pytest.mark.parametrize(
    "foresee_of",
    [
        pytest.param(_helper_through_the_disk, id="disk"),
        pytest.param(_helper_through_the_view, id="view"),
    ],
)
def test_a_lookup_in_a_large_untouched_archive_reads_its_directory_not_the_whole_archive(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    foresee_of: "Callable[[lock.ForeseenStores], lock.ForeseenStores | None]",
) -> None:
    """A lookup of `vr_za` through a search path archive the run's writes leave untouched, of
    16 MiB and 2,000 other members, with no observer of its facts, through the disk or through a
    prediction's view, reads the archive's end and its directory, not the whole archive: under
    1 MiB."""
    root = tmp_path.resolve()
    members = {f"vr_pad/{index}.txt": b"" for index in range(2000)}
    members |= {"vr_za.py": b"A = 1\n", "large.bin": b"x" * 2**24}
    archive, _key, stores = _helper_untouched_archive(root, members)
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    sys.path_importer_cache.pop(str(archive), None)
    foresee = foresee_of(stores)

    before = _helper_bytes_read()
    found = view_finder.find_spec("vr_za", [str(archive)], foresee)
    read = _helper_bytes_read() - before

    assert found is not None and found.origin == str(archive / "vr_za.py")
    assert type(found.loader) is restored_archive.Loader
    assert read < 2**20, read


def _helper_rewriting_before(
    backend: view_finder.ViewBackend,
    path: str,
    *,
    held: "Callable[[view_finder.ViewBackend, str], bytes]",
    archive: pathlib.Path,
    data: bytes,
    read: list[bytes],
) -> bytes:
    """`ViewBackend.read_bytes`, where `archive` is rewritten as `data`, of another length, just
    before the read, and the returned bytes are recorded in `read`."""
    if path == str(archive):
        archive.write_bytes(data)
    answer = held(backend, path)
    if path == str(archive):
        read.append(answer)
    return answer


def _helper_rewriting_after(
    backend: view_finder.ViewBackend,
    path: str,
    *,
    held: "Callable[[view_finder.ViewBackend, str], bytes]",
    archive: pathlib.Path,
    data: bytes,
    read: list[bytes],
) -> bytes:
    """`ViewBackend.read_bytes`, where `archive` is rewritten as `data`, of another length, just
    after the read, and the returned bytes are recorded in `read`."""
    answer = held(backend, path)
    if path == str(archive):
        read.append(answer)
        archive.write_bytes(data)
    return answer


@pytest.mark.parametrize(
    ("rewriting", "source"),
    [
        pytest.param(_helper_rewriting_before, "A = 2\n", id="before-the-read"),
        pytest.param(_helper_rewriting_after, "A = 1\n", id="after-the-read"),
    ],
)
def test_an_observed_lookup_through_the_disk_reads_an_archive_rewritten_as_it_reads_as_one_file(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    rewriting: "Callable[..., bytes]",
    source: str,
) -> None:
    """An observed lookup of `vr_za` through the disk, as a worker's lookup makes it, through a
    search path archive the run's writes leave untouched, which is rewritten with another length
    just before or just after the lookup reads its bytes, takes the archive's size, directory,
    member and bytes fact from that one read: it finds the module, its source and the bytes it
    records in the archive as that read gave it, never one file read at the other's size, nor the
    new file's directory and source beside the old file's bytes."""
    root = tmp_path.resolve()
    archive, _key, _stores = _helper_untouched_archive(root, {"vr_za.py": b"A = 1\n"})
    rewritten = replacement_rows._helper_stored({"vr_pad.txt": b"x" * 1000, "vr_za.py": b"A = 2\n"})
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    sys.path_importer_cache.pop(str(archive), None)
    read = list[bytes]()
    monkeypatch.setattr(
        view_finder.ViewBackend,
        "read_bytes",
        functools.partialmethod(
            rewriting,
            held=view_finder.ViewBackend.read_bytes,
            archive=archive,
            data=rewritten,
            read=read,
        ),
    )
    facts = dict[tuple[str, str], object]()

    found = view_finder.find_spec(
        "vr_za", [str(archive)], None, observe=functools.partial(_helper_noting_fact, facts)
    )

    assert found is not None and isinstance(found.loader, restored_archive.Loader)
    assert (
        found.origin,
        found.loader.get_source("vr_za"),
        [facts[("bytes", str(archive))]],
    ) == (
        str(archive / "vr_za.py"),
        source,
        read,
    )


class _HeldArchiveFinder(zipimport.zipimporter):
    """zipimport's finder, held for an archive where no hook of `sys.path_hooks` makes it."""


def _helper_noting_fact(
    facts: dict[tuple[str, str], object], op: str, key: str, answer: object
) -> None:
    """An observer of a lookup's facts that keeps the first answer of each in `facts`."""
    facts.setdefault((op, key), answer)


@pytest.mark.parametrize(
    "foresee_of",
    [
        pytest.param(_helper_through_the_disk, id="disk"),
        pytest.param(_helper_through_the_view, id="view"),
    ],
)
def test_an_observed_lookup_in_an_untouched_archive_reads_it_with_pivots_loader(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    foresee_of: "Callable[[lock.ForeseenStores], lock.ForeseenStores | None]",
) -> None:
    """A lookup of `vr_za` with an observer of its facts, as the predictions' module lookups
    make it, through the disk or a prediction's view, through a search path archive the run's
    writes leave untouched and for which this process holds no finder, reads the archive with
    Pivot's own loader and records as its bytes fact the archive's bytes, through the disk, or
    their digest, through the view: the digest of those bytes in the fingerprint's form."""
    root = tmp_path.resolve()
    archive, key, stores = _helper_untouched_archive(root, {"vr_za.py": b"A = 1\n"})
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    sys.path_importer_cache.pop(str(archive), None)
    facts = dict[tuple[str, str], object]()

    found = view_finder.find_spec(
        "vr_za",
        [str(archive)],
        foresee_of(stores),
        observe=functools.partial(_helper_noting_fact, facts),
    )

    assert found is not None and found.origin == str(archive / "vr_za.py")
    assert type(found.loader) is restored_archive.Loader
    assert fingerprint.import_answer("bytes", facts[("bytes", str(archive))]) == key


def test_an_observed_lookup_through_a_view_reads_the_directory_of_the_bytes_it_records(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Through one prediction's view, a lookup of `vr_za` with no observer reads lib.zip, which
    the run's writes leave untouched, as the pool's start check reads it. lib.zip is then
    rewritten outside the run, `vr_za` dropped, `vr_zb` added, another length. Each later lookup
    through that view with an observer records the new file's digest as its bytes fact and gives
    what a new worker gives for the new file: the directory it reads is kept under the answer it
    records, never the one the unobserved lookup kept."""
    root = tmp_path.resolve()
    archive, _key, stores = _helper_untouched_archive(root, {"vr_za.py": b"A = 1\n"})
    rewritten = replacement_rows._helper_stored({"vr_pad.txt": b"x" * 500, "vr_zb.py": b"B = 1\n"})
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    sys.path_importer_cache.pop(str(archive), None)
    unobserved = view_finder.find_spec("vr_za", [str(archive)], stores)
    archive.write_bytes(rewritten)
    answers = dict[str, object]()

    for name in ("vr_za", "vr_zb"):
        facts = dict[tuple[str, str], object]()
        found = view_finder.find_spec(
            name, [str(archive)], stores, observe=functools.partial(_helper_noting_fact, facts)
        )
        answers[name] = (None if found is None else found.origin, facts[("bytes", str(archive))])

    digest = xxhash.xxh64(rewritten).hexdigest()
    assert unobserved is not None
    assert answers == {"vr_za": (None, digest), "vr_zb": (str(archive / "vr_zb.py"), digest)}


def _helper_counting_open(
    view: workspace.Foreseen,
    path: "str | os.PathLike[str]",
    *,
    held: "Callable[[workspace.Foreseen, str | os.PathLike[str]], int]",
    opened: list[str],
) -> int:
    """`workspace.Foreseen.open_regular`, noting the path of each open in `opened`."""
    opened.append(os.fspath(path))
    return held(view, path)


def test_an_observed_lookup_through_a_view_opens_an_archive_as_often_as_an_unobserved_one(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A first lookup of `vr_za` through a prediction's view of lib.zip, which the run's writes
    leave untouched, opens the archive through the view (`View.open_regular`), and as many times
    with an observer of its facts as without one: the observed lookup takes the archive's size
    from the read that digests its bytes, and opens it for no size of its own."""
    root = tmp_path.resolve()
    archive, _key, _stores = _helper_untouched_archive(root, {"vr_za.py": b"A = 1\n"})
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    sys.path_importer_cache.pop(str(archive), None)
    opened = list[str]()
    monkeypatch.setattr(
        workspace.Foreseen,
        "open_regular",
        functools.partialmethod(
            _helper_counting_open, held=workspace.Foreseen.open_regular, opened=opened
        ),
    )
    answers = dict[bool, tuple[object, int]]()

    for observed in (False, True):
        stores = lock.ForeseenStores(cache.Published(root / "cache"), workspace.Foreseen.empty())
        facts = dict[tuple[str, str], object]()
        observe = functools.partial(_helper_noting_fact, facts) if observed else None
        opened.clear()
        found = view_finder.find_spec("vr_za", [str(archive)], stores, observe=observe)
        answers[observed] = (None if found is None else found.origin, opened.count(str(archive)))

    origin = str(archive / "vr_za.py")
    assert [answers[False][0], answers[True][0]] == [origin, origin]
    assert answers[True][1] == answers[False][1] > 0, answers


def test_a_held_zipimporters_lookup_keeps_no_directory_a_later_lookup_lacks(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """A lookup through a prediction's view of `vr_zk` in `lib.zip`, which the run's writes leave
    untouched, asks the zipimporter this process holds for it, which reads the archive's directory
    itself: the lookup records the digest of the archive's bytes and reads no directory through
    Pivot's table (`restored_archive.table`). A later lookup through that view, with no finder
    held, reads the archive through the view with Pivot's own loader, as every lookup of the
    parent through the path hooks does, reading that table once, and finds the module."""
    root = tmp_path.resolve()
    archive = root / "lib.zip"
    archive.write_bytes(replacement_rows._helper_stored({"vr_zk.py": b"VALUE = 1\n"}))
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    sys.path_importer_cache[str(archive)] = _HeldArchiveFinder(str(archive))
    stores = lock.ForeseenStores(cache.Published(root / "cache"), workspace.Foreseen.empty())
    tables = mocker.spy(restored_archive, "table")
    facts = dict[tuple[str, str], object]()

    held = view_finder.find_spec(
        "vr_zk", [str(archive)], stores, observe=functools.partial(_helper_noting_fact, facts)
    )
    held_tables = tables.call_count
    del sys.path_importer_cache[str(archive)]
    hooked = view_finder.find_spec("vr_zk", [str(archive)], stores)

    assert held is not None and isinstance(held.loader, _HeldArchiveFinder)
    assert facts[("bytes", str(archive))] == xxhash.xxh64(archive.read_bytes()).hexdigest()
    assert hooked is not None and hooked.origin == str(archive / "vr_zk.py")
    assert type(hooked.loader) is restored_archive.Loader
    assert (held_tables, tables.call_count) == (0, 1)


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
    (root / "a.zip").write_bytes(replacement_rows._helper_stored({"sub/vr_ff.py": b"VALUE = 1\n"}))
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
