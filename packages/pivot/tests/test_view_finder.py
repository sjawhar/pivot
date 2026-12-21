"""The parent's side of a child that imports through the run's earlier writes (`view_finder`):
the records it gives the child of each path those writes change (`overlay_records`), the bytes
of an object only a download publishes, which it gives each ask of the child (`ObjectBytes`,
`asked`) until the child ended, and its own lookups through a prediction's view."""

import contextlib
import importlib.machinery
import logging
import os
import pathlib
import sys
import threading
import zipfile
from typing import TYPE_CHECKING

import pytest
import xxhash

from pivot import config, path_walk, read_warnings, restored_records, view_finder
from pivot import types as pivot_types
from pivot.storage import cache, lock, restore_record, workspace

if TYPE_CHECKING:
    from collections.abc import Callable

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


def _helper_failing_reads(objects: dict[str, bytes]) -> "cache.ObjectReader":
    def read(key: str) -> bytes | None:
        if key not in objects:
            raise ValueError(f"no reader for {key}")
        return objects[key]

    return read


def test_an_ask_whose_read_raises_is_answered_as_failed_and_the_next_ask_served(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A child asks for the bytes of two objects only a download of the run publishes; the
    remote read of the first raises an error that is no `OSError`. That ask fails, as a read the
    parent cannot answer does, Pivot names the error, and the second ask gets its bytes."""
    root = tmp_path.resolve()
    broken, kept = "0123456789abcdef", xxhash.xxh64(b"kept\n").hexdigest()
    published = cache.Published(
        root / "cache", read_object=_helper_failing_reads({kept: b"kept\n"})
    )
    published.add_row([broken, kept], {})

    with view_finder.asked(view_finder.ObjectBytes(published, frozenset({broken, kept}))) as ask:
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
        objects = view_finder.ObjectBytes(published, frozenset({_KEY}))
        with (
            view_finder.asked(objects) as ask,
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
    objects = view_finder.ObjectBytes(_helper_downloaded(root, {_KEY: _DATA}), frozenset({_KEY}))
    copies = list[int]()
    reads = list[bytes]()
    ended = threading.Event()

    def child_ends() -> None:
        with view_finder.asked(objects) as ask:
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


class _CountedOpens:
    """`open`, for `view_finder`, each path it opens noted."""

    def __init__(self) -> None:
        self.opened: list[str] = []

    def __call__(self, path: str, mode: str = "r") -> object:
        self.opened.append(str(path))
        return open(path, mode)  # noqa: SIM115 - the caller closes what it opened


def test_an_archive_no_finder_holds_is_read_once_for_every_lookup_through_one_view(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`lib.zip`, a search path entry that no finder of this process holds, holds the modules
    `vr_za` and `vr_zb`. A lookup through a prediction's view asks no path hook: it reads the
    archive through the view, which keeps its bytes while it stands as it is, so two lookups read
    it once, and each finds its module in it."""
    root = tmp_path.resolve()
    archive = root / "lib.zip"
    with zipfile.ZipFile(archive, "w") as written:
        written.writestr("vr_za.py", "A = 1\n")
        written.writestr("vr_zb.py", "B = 1\n")
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    sys.path_importer_cache.pop(str(archive), None)
    counted = _CountedOpens()
    monkeypatch.setattr(view_finder, "open", counted, raising=False)
    stores = lock.ForeseenStores(cache.Published(root / "cache"), workspace.Foreseen.empty())

    found = [view_finder.find_spec(name, [str(archive)], stores) for name in ("vr_za", "vr_zb")]

    assert [None if spec is None else spec.origin for spec in found] == [
        str(archive / "vr_za.py"),
        str(archive / "vr_zb.py"),
    ]
    assert counted.opened.count(str(archive)) == 1


def _helper_bytecode_finder(entry: pathlib.Path) -> importlib.machinery.FileFinder:
    """Python's own filesystem finder of `entry` that loads bytecode alone, which no hook of
    `sys.path_hooks` makes."""
    return importlib.machinery.FileFinder(
        str(entry),
        (importlib.machinery.SourcelessFileLoader, importlib.machinery.BYTECODE_SUFFIXES),
    )


def _helper_hooked_finder(entry: pathlib.Path) -> importlib.machinery.FileFinder:
    """The finder `PathFinder` makes and holds for `entry` as an import through it asks for one,
    which reads no module."""
    importlib.machinery.PathFinder.find_spec("vr_ff", [str(entry)])
    made = sys.path_importer_cache[str(entry)]
    assert isinstance(made, importlib.machinery.FileFinder), made
    return made


@pytest.mark.parametrize(
    ("held", "alike"),
    [
        pytest.param(_helper_hooked_finder, True, id="the-finder-the-path-hooks-make"),
        pytest.param(_helper_bytecode_finder, False, id="a-finder-no-hook-makes"),
    ],
)
def test_the_finder_fact_of_an_entry_answers_alike_before_and_after_this_process_holds_one(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    held: "Callable[[pathlib.Path], importlib.machinery.FileFinder]",
    alike: bool,
) -> None:
    """`sys.path_importer_cache` holds no finder for the project root `root` (an import session's
    end dropped it), until an import through it makes the one the path hooks make. A lookup's
    fact of the root's finder answers the same before and after, so a fingerprint that reads it
    on either side of that import is current. A held finder no hook makes (one that loads
    bytecode alone) is the lookup's own, and its fact names it."""
    root = tmp_path.resolve() / "root"
    root.mkdir()
    (root / "vr_ff.py").write_text("VALUE = 1\n")
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    sys.path_importer_cache.pop(str(root), None)

    before = view_finder.lookup_fact("finder", str(root), None)
    sys.path_importer_cache[str(root)] = held(root)
    after = view_finder.lookup_fact("finder", str(root), None)

    assert (before == after) is alike, (before, after)
