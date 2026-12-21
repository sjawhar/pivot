"""A child Pivot starts reads the run's earlier writes through its records (`restored_records`):
the pipes it asks the parent for an object's bytes on (`serve`, through `view_finder.asked`), the
reads of either end (`_Reader`), and the bytecode a file it reads may have cached beside it,
which the parent's lookup and the child's import take only for a file no write changes, and
which the run's restore of that file removes, as its prediction foresees."""

import contextlib
import errno
import importlib
import importlib.machinery
import importlib.util
import marshal
import os
import pathlib
import struct
import subprocess
import sys
import tracemalloc
from typing import NamedTuple

import pytest
import xxhash

from pivot import (
    config,
    loaded_source,
    path_walk,
    restored_archive,
    restored_load,
    restored_records,
    view_finder,
)
from pivot import types as pivot_types
from pivot.storage import cache, lock, restore_record, workspace


def _helper_objects(root: pathlib.Path, objects: dict[str, bytes]) -> view_finder.ObjectBytes:
    """The bytes of each object of `objects`, by key, which only a download of the run publishes
    into the cache under `root`."""
    published = cache.Published(root / "cache", read_object=objects.get)
    published.add_row(list(objects), {})
    return view_finder.ObjectBytes(published, frozenset(objects))


def test_an_ask_that_is_no_text_is_answered_as_failed_and_the_next_ask_served(
    tmp_path: pathlib.Path,
) -> None:
    """A child's end of the ask pipe carries a line that is no UTF-8 text (a process the child
    left wrote it): it names no object, so it is answered as failed, and the child's next ask gets
    its object's bytes."""
    data = b"VALUE = 1\n"
    key = xxhash.xxh64(data).hexdigest()
    placed = tmp_path / "proj" / "gen_mod.py"
    records = {str(placed): restored_records.record(0o100444, restored_records.digest_payload(key))}

    with view_finder.asked(_helper_objects(tmp_path, {key: data})) as ask:
        assert ask is not None
        os.write(ask[0], b"\xff\xfe\n")
        answer = os.read(ask[1], 2)
        read = restored_records.RecordsBackend(records, path_walk, ask).read_bytes(str(placed))

    assert answer == b"-\n"
    assert read == data


def test_an_ask_line_of_32_mib_is_held_in_part_answered_as_failed_and_the_next_ask_served(
    tmp_path: pathlib.Path,
) -> None:
    """A process the child left writes 32 MiB on the child's end of the ask pipe before its
    newline: the serve, which holds no more of a line than an ask can need, holds none of those
    megabytes at once, answers the line as failed, and the child's next ask gets its object's
    bytes."""
    data = b"VALUE = 1\n"
    key = xxhash.xxh64(data).hexdigest()
    placed = tmp_path / "proj" / "gen_mod.py"
    records = {str(placed): restored_records.record(0o100444, restored_records.digest_payload(key))}
    chunk = memoryview(b"x" * 65536)

    tracemalloc.start()
    try:
        with view_finder.asked(_helper_objects(tmp_path, {key: data})) as ask:
            assert ask is not None
            for _ in range(512):
                written = 0
                while written < len(chunk):
                    written += os.write(ask[0], chunk[written:])
            os.write(ask[0], b"\n")
            answer = os.read(ask[1], 2)
            read = restored_records.RecordsBackend(records, path_walk, ask).read_bytes(str(placed))
        _size, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert answer == b"-\n"
    assert read == data
    assert peak < 4 * 2**20, peak


def test_a_reader_keeps_a_buffered_answer_after_its_pipe_has_no_more_data() -> None:
    """The pipe holds a size line, its bytes, and another answer. Once the size line is read,
    close the descriptor: the bytes and second line remain available from that buffered read."""
    held, written = os.pipe()
    os.write(written, b"10\n0123456789-\n")
    os.close(written)
    reader = restored_records._Reader(held)
    try:
        size = reader.line()
    finally:
        os.close(held)

    assert (size, reader.exactly(10), reader.line()) == (b"10", b"0123456789", b"-")


def test_a_reader_whose_pipe_ends_mid_answer_fails() -> None:
    """The parent's end closes after 3 of the 10 bytes its answer names: the read fails as a read
    of a file that cannot be read does, and a line cut short is no line."""
    held, written = os.pipe()
    try:
        os.write(written, b"10\nabc")
        os.close(written)
        reader = restored_records._Reader(held)
        size = reader.line()
        with pytest.raises(OSError, match="ended early"):
            reader.exactly(10)
    finally:
        os.close(held)
    cut, cut_written = os.pipe()
    try:
        os.write(cut_written, b"abc")
        os.close(cut_written)
        line = restored_records._Reader(cut).line()
    finally:
        os.close(cut)

    assert size == b"10"
    assert line is None


# Three sources of one size: the disk's before the run, the restore's, and the one the cached
# bytecode is compiled from, so a module loaded from that bytecode says so.
_OLD = b"VALUE = 'old'\n"
_NEW = b"VALUE = 'new'\n"
_CACHED = b"VALUE = 'pyc'\n"
_RESTORED = pivot_types.FileHash(hash=xxhash.xxh64(_NEW).hexdigest(), isexec=False)


class _Stale(NamedTuple):
    """`vr_pyc.py` on the search path `search`, beside bytecode its header says is current."""

    search: pathlib.Path
    source: pathlib.Path
    cached: pathlib.Path
    stores: lock.ForeseenStores


def _helper_stale(root: pathlib.Path, restored: bool) -> _Stale:
    """`search/vr_pyc.py` holding `_OLD`, and `__pycache__`'s bytecode of it compiled from
    `_CACHED` with the disk source's mtime and size in its header, so an import that checks those
    two alone takes it; the cache under `root` holds `_NEW`, of the same size, as an object at
    that same mtime (`_RESTORED`). With `restored`, the view's copy checkout of the run's earlier
    writes replaces the source with that object: the worst case, where the header names the
    restored file as it stands."""
    search = root / "search"
    search.mkdir()
    source = search / "vr_pyc.py"
    source.write_bytes(_OLD)
    mtime = int(source.stat().st_mtime)
    os.utime(source, (mtime, mtime))
    cached = pathlib.Path(importlib.util.cache_from_source(str(source)))
    cached.parent.mkdir()
    code = marshal.dumps(compile(_CACHED, str(source), "exec"))
    cached.write_bytes(
        importlib.util.MAGIC_NUMBER + struct.pack("<III", 0, mtime, len(_OLD)) + code
    )
    target = cache.get_cache_path(root / "cache", _RESTORED["hash"])
    target.parent.mkdir(parents=True)
    target.write_bytes(_NEW)
    os.utime(target, (mtime, mtime))
    view = workspace.Foreseen.empty()
    if restored:
        view.restore(
            source,
            restore_record.Restored(
                _RESTORED,
                None,
                size=len(_NEW),
                checkouts={
                    "": restore_record.Checkout(config.CheckoutMode.COPY, target, mtime=mtime)
                },
            ),
        )
    return _Stale(
        search, source, cached, lock.ForeseenStores(cache.Published(root / "cache"), view)
    )


@pytest.fixture
def importing(monkeypatch: pytest.MonkeyPatch) -> None:
    """This process's import system as it stood before the test once it ends, writing no
    bytecode, which would replace the bytecode a row lays out."""
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    monkeypatch.delitem(sys.modules, "vr_pyc", raising=False)


@pytest.mark.usefixtures("importing")
@pytest.mark.parametrize(
    ("restored", "read"),
    [
        pytest.param(True, xxhash.xxh64(_NEW).hexdigest(), id="restored-at-the-bytecodes-mtime"),
        pytest.param(False, None, id="no-write-control"),
    ],
)
def test_a_parent_lookup_locates_a_restored_source_beside_stale_bytecode_as_that_source(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, restored: bool, read: str | None
) -> None:
    """A prediction's lookup of `vr_pyc`, whose source the run's earlier writes replace at the
    mtime and size the cached bytecode's header names, or which no write changes: it places the
    module at its source, loaded by a source loader that would check the bytecode it names, and
    reads nothing of that bytecode; the source's bytes it reads are the restored object's, where a
    restore writes the source, and none of the disk's."""
    stale = _helper_stale(tmp_path.resolve(), restored)
    monkeypatch.syspath_prepend(str(stale.search))
    facts = list[tuple[str, str, object]]()

    found = loaded_source.find_worker_spec(
        "vr_pyc", stale.stores, observe=lambda op, path, answer: facts.append((op, path, answer))
    )
    spec = view_finder.find_spec("vr_pyc", [str(stale.search)], stale.stores)

    assert found == loaded_source.WorkerSpec(("file", str(stale.source)), str(stale.source))
    assert spec is not None and type(spec.loader) is importlib.machinery.SourceFileLoader
    assert spec.cached == str(stale.cached)
    assert [path for _op, path, _answer in facts if str(stale.cached.parent) in path] == []
    assert [answer for op, path, answer in facts if (op, path) == ("bytes", str(stale.source))] == (
        [] if read is None else [read]
    )


@pytest.mark.usefixtures("importing")
@pytest.mark.parametrize(
    ("restored", "value"),
    [
        pytest.param(True, "new", id="restored-at-the-bytecodes-mtime"),
        pytest.param(False, "pyc", id="no-write-control"),
    ],
)
def test_a_child_imports_a_restored_source_beside_stale_bytecode_from_that_source(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, restored: bool, value: str
) -> None:
    """A confirming child imports `vr_pyc` through its records of the run's earlier writes, as it
    imports a package above a module it confirms. Where a restore replaces the source at the
    mtime and size the cached bytecode's header names, the child compiles the restored source
    (`VALUE` 'new'), as the run's worker must import it; where no write changes the source, it
    loads that bytecode (`VALUE` 'pyc', compiled from other source than the disk's)."""
    stale = _helper_stale(tmp_path.resolve(), restored)
    monkeypatch.syspath_prepend(str(stale.search))

    with contextlib.ExitStack() as scratch:
        changes = view_finder.overlay_records(stale.stores, scratch)
        overlay = restored_load.Overlay(
            restored_records.RecordsBackend(changes.records, path_walk),
            path_walk,
            restored_archive,
        )
        overlay.install(importlib.machinery.PathFinder)
        try:
            module = importlib.import_module("vr_pyc")
        finally:
            overlay.close()
            sys.modules.pop("vr_pyc", None)

    assert (module.VALUE, module.__file__) == (value, str(stale.source))


@pytest.mark.parametrize(
    ("mode", "value"),
    [
        pytest.param(config.CheckoutMode.COPY, "new", id="copy-restore"),
        pytest.param(config.CheckoutMode.HARDLINK, "new", id="hardlink-restore"),
        pytest.param(config.CheckoutMode.SYMLINK, "new", id="symlink-restore"),
        pytest.param(None, "pyc", id="no-write-control"),
    ],
)
def test_a_worker_imports_a_source_the_run_restores_beside_stale_bytecode_from_that_source(
    tmp_path: pathlib.Path, mode: config.CheckoutMode | None, value: str
) -> None:
    """The run's restore (`cache.restore_from_cache`) replaces `vr_pyc.py` with an object whose
    mtime and size are those the cached bytecode's header names, as each checkout mode leaves
    the object's mtime on the restored file; then a new interpreter imports `vr_pyc` with the
    source's directory first on its `sys.path`, as the run's worker does. It must run the
    restored source (`VALUE` 'new'), as the prediction's lookup and its confirming child take it;
    with no restore, it loads that bytecode (`VALUE` 'pyc')."""
    root = tmp_path.resolve()
    stale = _helper_stale(root, restored=False)
    (header_mtime,) = struct.unpack("<I", stale.cached.read_bytes()[8:12])
    if mode is not None:
        assert cache.restore_from_cache(stale.source, _RESTORED, root / "cache", checkout_mode=mode)
        assert (stale.source.read_bytes(), int(stale.source.stat().st_mtime)) == (
            _NEW,
            header_mtime,
        )

    worker = subprocess.run(
        [sys.executable, "-E", "-c", "import vr_pyc; print(vr_pyc.VALUE)"],
        cwd=stale.search,
        capture_output=True,
        text=True,
        check=True,
    )

    assert worker.stdout == f"{value}\n"


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads and writes a directory whatever its mode")
@pytest.mark.parametrize(
    "mode", [config.CheckoutMode.COPY, config.CheckoutMode.HARDLINK, config.CheckoutMode.SYMLINK]
)
def test_a_restore_beside_bytecode_it_cannot_remove_is_refused_alike_in_the_run_and_a_prediction(
    tmp_path: pathlib.Path, mode: config.CheckoutMode
) -> None:
    """The stale bytecode of `vr_pyc.py` lies in a `__pycache__` this user cannot search, so the
    run's restore of the source cannot remove it: the restore writes the source, then fails on
    the bytecode with `EACCES`, naming it; a prediction of that restore (`cache.restore_problem`)
    gives the same error, and its view then reads the source the restore wrote."""
    root = tmp_path.resolve()
    stale = _helper_stale(root, restored=False)
    stale.cached.parent.chmod(0)
    view = stale.stores.view

    foreseen = cache.restore_problem(
        stale.source,
        _RESTORED,
        root / "cache",
        cache.ForeseenRestores({}, view, root / ".pivot"),
        published=stale.stores.published,
        checkout_modes=[mode],
    )
    predicted = workspace.read_bytes(view, stale.source, stale.stores.published)
    with pytest.raises(OSError) as raised:
        cache.restore_from_cache(stale.source, _RESTORED, root / "cache", checkout_mode=mode)

    assert isinstance(foreseen, PermissionError)
    assert type(raised.value) is PermissionError
    assert (foreseen.errno, foreseen.filename) == (errno.EACCES, str(stale.cached))
    assert (raised.value.errno, raised.value.filename) == (errno.EACCES, str(stale.cached))
    assert predicted == stale.source.read_bytes() == _NEW
