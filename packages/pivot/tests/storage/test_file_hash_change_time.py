"""A recorded file hash answers only while the file is the one that was read. The entry holds the
file's change time, which every write moves and no program can set back; only a read-only file
with two or more links, which is what a linked output is, answers without it, because each
further link moves it."""

from __future__ import annotations

import errno
import fcntl
import mmap
import os
import pathlib
import stat
import subprocess
import sys
import time
from typing import TYPE_CHECKING

import pytest
import xxhash

from pivot.storage import cache, disk, mounts, regular_file, state

if TYPE_CHECKING:
    from collections.abc import Callable

    from _typeshed import ReadableBuffer
    from pytest_mock import MockerFixture


def _helper_edit_and_set_back(path: pathlib.Path, content: bytes) -> None:
    """Write ``content``, of the same size, over ``path``'s bytes in place, and give the file its
    mode and modification time back, as ``cp -p`` or ``touch -r`` does."""
    before = path.stat()
    path.chmod(0o644)
    with path.open("r+b") as file:
        file.write(content)
    path.chmod(stat.S_IMODE(before.st_mode))
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = path.stat()
    assert (after.st_ino, after.st_size, after.st_mtime_ns, after.st_mode) == (
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
        before.st_mode,
    ), "only the bytes and the change time differ"


@pytest.mark.parametrize(
    ("mode", "links"),
    [
        pytest.param(0o644, 1, id="writable"),
        pytest.param(0o644, 2, id="writable-with-two-links"),
        pytest.param(0o444, 1, id="read-only-with-one-link"),
    ],
)
def test_an_edit_whose_modification_time_was_set_back_is_read_again(
    tmp_path: pathlib.Path, mode: int, links: int
) -> None:
    path = tmp_path / "input.csv"
    path.write_bytes(b"old!")
    path.chmod(mode)
    for number in range(1, links):
        os.link(path, tmp_path / f"link{number}")
    with state.StateDB(tmp_path / ".pivot") as state_db:
        old_hash, _ = cache.hash_file(path, state_db)

        _helper_edit_and_set_back(path, b"new!")

        found, _ = cache.hash_file(path, state_db)
    assert found == cache.hash_file(path)[0], "the hash is the one of the bytes on disk"
    assert found != old_hash


def test_a_linked_output_is_not_read_again_after_another_checkout_links_it(
    tmp_path: pathlib.Path, mocker: MockerFixture
) -> None:
    """Each checkout that shares the store adds a link to the same read-only file, which moves
    its change time and changes none of its bytes."""
    output = tmp_path / "output.csv"
    output.write_bytes(b"made by a stage")
    output.chmod(0o444)
    os.link(output, tmp_path / "object")
    with state.StateDB(tmp_path / ".pivot") as state_db:
        recorded, before = cache.hash_file(output, state_db)
        while output.stat().st_ctime_ns == before.st_ctime_ns:
            (tmp_path / "elsewhere.csv").unlink(missing_ok=True)
            os.link(output, tmp_path / "elsewhere.csv")
        reads = mocker.spy(cache, "_hash_contents")

        found, _ = cache.hash_file(output, state_db)

    assert found == recorded
    assert reads.call_count == 0, "a further link of a linked output costs no read"


@pytest.mark.parametrize("linked", [False, True])
def test_a_file_written_again_just_after_it_was_read_is_read_again(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, linked: bool
) -> None:
    """The kernel stamps files with a clock that moves in steps of some milliseconds: two writes
    inside one step leave the same times. A hash read between them must not outlive the second,
    not even of a read-only file with two links, whose entry holds the modification time alone.
    A file system that can't tell of the open writer shows it."""
    monkeypatch.setattr(cache, "_has_writer", _helper_cannot_tell)
    pending = list[tuple[pathlib.Path, os.stat_result, str]]()
    for number in range(100):
        path = tmp_path / f"{number}.csv"
        descriptor = os.open(path, os.O_RDWR | os.O_CREAT)
        try:
            if linked:
                os.link(path, tmp_path / f"{number}.stored")
                os.fchmod(descriptor, 0o444)
            os.pwrite(descriptor, b"old!", 0)
            cache.hash_file(path, pending=pending)
            os.pwrite(descriptor, b"new!", 0)
        finally:
            os.close(descriptor)
    with state.StateDB(tmp_path / ".pivot") as state_db:
        state_db.save_many(pending)
        found = state_db.get_many([(path, path.stat()) for path, _, _ in pending])
    stale = sum(found[path] == old_hash for path, _, old_hash in pending)
    assert len(pending) == 100, "each hash is recorded, after a wait for the next step at most"
    assert stale == 0, f"{stale} of 100 rewritten files kept the hash of their old bytes"


def _helper_cannot_tell(descriptor: int, path: object) -> None:
    del descriptor, path


class _HelperMappedWriter:
    """A process that writes to a file through ``mmap``: after its first write to a page the
    kernel moves no time for the next ones."""

    def __init__(self, path: pathlib.Path) -> None:
        with path.open("r+b") as file:
            self._mapped: mmap.mmap = mmap.mmap(file.fileno(), 0)

    def write(self, content: bytes) -> None:
        self._mapped[: len(content)] = content

    def close(self) -> None:
        self._mapped.close()


def _helper_during_the_read(monkeypatch: pytest.MonkeyPatch, action: Callable[[], None]) -> None:
    """Run ``action`` once, after ``cache`` opened a file to hash it and before it reads a byte."""
    hasher = xxhash.xxh64
    actions = [action]

    def acting(data: ReadableBuffer = b"") -> xxhash.xxh64:
        if actions:
            actions.pop()()
        return hasher(data)

    monkeypatch.setattr(xxhash, "xxh64", acting)


def _helper_on_a_local_disk(table: mounts.Mounts, device: int, path: object) -> bool:
    del table, device, path
    return True


def _helper_no_mount_table() -> mounts.Mounts:
    nothing = frozenset[int]()
    return mounts.Mounts(allowed=nothing, refused=nothing, tmpfs=nothing, points=())


@pytest.mark.skipif(sys.platform != "linux", reason="only Linux tells of a writer")
@pytest.mark.parametrize("mount_table", [True, False], ids=["local-disk", "no-mount-table"])
def test_a_file_a_writer_had_open_as_its_read_began_is_not_recorded(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mount_table: bool
) -> None:
    """The writer changes the bytes during the read and closes the file before its end. No time
    moved, so only a question asked before the first byte is read shows it. The answer counts too
    where the mount table can't be read, as in a process with no descriptor left."""
    path = tmp_path / "input.csv"
    path.write_bytes(b"first")
    writer = _HelperMappedWriter(path)
    writer.write(b"old!!")
    before = path.stat()

    def write_and_close() -> None:
        writer.write(b"new!!")
        writer.close()

    _helper_during_the_read(monkeypatch, write_and_close)
    if mount_table:
        monkeypatch.setattr(mounts, "device_allowed", _helper_on_a_local_disk)
    else:
        monkeypatch.setattr(mounts, "read_mounts", _helper_no_mount_table)
    with state.StateDB(tmp_path / ".pivot") as state_db:
        cache.hash_file(path, state_db)

        after = path.stat()
        assert (after.st_mtime_ns, after.st_ctime_ns) == (before.st_mtime_ns, before.st_ctime_ns)
        assert state_db.get(path, after) is None

        file_hash, _ = cache.hash_file(path, state_db)

        assert state_db.get(path, path.stat()) == file_hash, "recorded once nobody writes"


@pytest.mark.skipif(sys.platform != "linux", reason="only Linux tells of a writer")
def test_a_lease_that_the_kernel_took_back_tells_of_a_writer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The kernel takes a lease back where a process that opens the file for writing waited for
    its release too long (this process was stopped, say); the release then fails."""
    path = tmp_path / "input.csv"
    path.write_bytes(b"first")
    control = fcntl.fcntl

    def taken_back(descriptor: int, command: int, argument: int = 0) -> int:
        answer = control(descriptor, command, argument)
        if (command, argument) == (fcntl.F_SETLEASE, fcntl.F_UNLCK):
            raise BlockingIOError(errno.EAGAIN, os.strerror(errno.EAGAIN))
        return answer

    monkeypatch.setattr(fcntl, "fcntl", taken_back)
    monkeypatch.setattr(mounts, "device_allowed", _helper_on_a_local_disk)
    with state.StateDB(tmp_path / ".pivot") as state_db:
        file_hash, _ = cache.hash_file(path, state_db)

        assert file_hash == xxhash.xxh64(b"first").hexdigest()
        assert state_db.get(path, path.stat()) is None


def test_a_file_a_writer_opens_during_its_read_is_read_again(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Such a writer moves the change time, also if it sets the modification time back."""
    path = tmp_path / "input.csv"
    path.write_bytes(b"old!")
    _helper_during_the_read(monkeypatch, lambda: _helper_edit_and_set_back(path, b"new!"))
    with state.StateDB(tmp_path / ".pivot") as state_db:
        cache.hash_file(path, state_db)

        assert state_db.get(path, path.stat()) is None


@pytest.mark.parametrize("directory", [False, True], ids=["file", "directory"])
@pytest.mark.parametrize("linked", [False, True], ids=["writable", "linked"])
def test_a_file_is_read_only_once_the_clock_is_past_its_change_time(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, linked: bool, directory: bool
) -> None:
    """A write in the clock step of the last change leaves that change time. The modification time
    is an old one here, so only the change time tells, which the store and a watch compare of a
    linked file as well."""
    path = tmp_path / "output" / "file.csv"
    path.parent.mkdir()
    path.write_bytes(b"content")
    if linked:
        os.link(path, tmp_path / "stored")
        path.chmod(0o444)
    os.utime(path, ns=(0, 0))
    changed = path.stat().st_ctime_ns
    steps = [changed, changed, changed + 4_000_000]
    shown = list[int]()

    def held_clock() -> int:
        shown.append(steps[min(len(shown), 2)])
        return shown[-1]

    monkeypatch.setattr(cache, "_file_clock_ns", held_clock)
    at_read = list[int]()
    _helper_during_the_read(monkeypatch, lambda: at_read.extend(shown[-1:]))
    pending = list[tuple[pathlib.Path, os.stat_result, str]]()

    if directory:
        cache.hash_directory(path.parent, view=disk.DISK, published=None, pending=pending)
    else:
        cache.hash_file(path, pending=pending)

    assert at_read == steps[-1:], "read in the clock step of the file's last change"
    assert [(read, found.st_ctime_ns) for read, found, _ in pending] == [(path, changed)]


_MEETS_THE_LEASE = """
import fcntl, os, pathlib, sys
from pivot.storage import cache

path, control, met = pathlib.Path(sys.argv[1]), fcntl.fcntl, []

def meeting(descriptor, command, argument=0):
    answer = control(descriptor, command, argument)
    if (command, argument) == (fcntl.F_SETLEASE, fcntl.F_RDLCK):
        try:
            os.close(os.open(path, os.O_WRONLY | os.O_NONBLOCK))
        except BlockingIOError:
            met.append("met")
    return answer

fcntl.fcntl = meeting
cache.hash_file(path, pending=[])
print(*met, "hashed")
"""


@pytest.mark.skipif(sys.platform != "linux", reason="only Linux tells of a writer")
def test_a_writer_that_opens_a_file_while_it_is_leased_ends_no_process(
    tmp_path: pathlib.Path,
) -> None:
    """The kernel signals a process whose lease an open for writing meets. Its own choice of
    signal would end the process."""
    path = tmp_path / "input.csv"
    path.write_bytes(b"content")
    hashing = subprocess.run(
        [sys.executable, "-c", _MEETS_THE_LEASE, str(path)], capture_output=True, text=True
    )
    assert (hashing.returncode, hashing.stdout) == (0, "met hashed\n"), hashing.stderr


@pytest.mark.parametrize(
    ("age_ns", "whole_second", "recorded"),
    [
        pytest.param(10_000_000_000, True, True, id="whole-second-long-past"),
        pytest.param(0, True, False, id="whole-second-now"),
        pytest.param(-60_000_000_000, False, False, id="ahead-of-the-clock"),
    ],
)
def test_a_change_time_a_later_write_may_repeat_is_not_recorded(
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    age_ns: int,
    whole_second: bool,
    recorded: bool,
) -> None:
    """A file system that keeps whole seconds gives every write of a second one change time, and
    one whose clock is ahead (a file server's) may repeat it for as long: such a file is read
    again until its change time is past."""
    path = tmp_path / "input.csv"
    path.write_bytes(b"content")
    changed = time.time_ns() - age_ns
    changed -= changed % 1_000_000_000 if whole_second else 0
    real = path.stat()
    found = os.stat_result(
        tuple(real),
        {
            "st_atime_ns": real.st_atime_ns,
            "st_mtime_ns": real.st_mtime_ns,
            "st_ctime_ns": changed,
        },
    )

    with state.StateDB(tmp_path / ".pivot") as state_db:
        mocker.patch.object(disk.Disk, "stat", autospec=True, return_value=found)
        mocker.patch.object(os, "fstat", autospec=True, return_value=found)
        file_hash, _ = cache.hash_file(path, state_db)

        assert state_db.get(path, found) == (file_hash if recorded else None)


def test_a_hash_read_from_another_file_than_the_stat_is_not_recorded(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Something points a link elsewhere between its stat and its read, and back after: the hash
    is the other file's, and the file the link names was never written to."""
    link, other = tmp_path / "input.csv", tmp_path / "other.csv"
    (tmp_path / "file.csv").write_bytes(b"old!")
    other.write_bytes(b"else")
    link.symlink_to(tmp_path / "file.csv")
    opened = regular_file.open_regular_file

    def open_other(_path: str | os.PathLike[str]) -> int:
        return opened(other)

    with state.StateDB(tmp_path / ".pivot") as state_db:
        with monkeypatch.context() as patch:
            patch.setattr(regular_file, "open_regular_file", open_other)
            found, _ = cache.hash_file(link, state_db)
        assert found == xxhash.xxh64(b"else").hexdigest(), "the read reached the other file"

        assert state_db.get(link, link.stat()) is None


def _helper_replace_later(monkeypatch: pytest.MonkeyPatch, then: Callable[[], object]) -> None:
    """Have each staged file wait past the clock step of its last change before its rename puts
    it in place, and run ``then`` right after the rename."""
    replace = pathlib.Path.replace

    def later(self: pathlib.Path, target: pathlib.Path) -> pathlib.Path:
        time.sleep(0.02)
        placed = replace(self, target)
        then()
        return placed

    monkeypatch.setattr(pathlib.Path, "replace", later)


def test_a_copy_written_as_it_was_put_in_place_is_not_recorded(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its stat then shows another file than the one that was staged."""
    files = tmp_path / "files"
    source = tmp_path / "source.csv"
    source.write_bytes(b"old!")
    record = cache.save_to_cache(source, files, checkout_mode=cache.CheckoutMode.COPY)
    copy = tmp_path / "copy.csv"
    recorded = list[tuple[pathlib.Path, os.stat_result, str]]()
    _helper_replace_later(monkeypatch, lambda: copy.write_bytes(b"new!"))

    cache.restore_from_cache(
        copy, record, files, checkout_mode=cache.CheckoutMode.COPY, recorded=recorded
    )

    with state.StateDB(tmp_path / ".pivot") as state_db:
        state_db.save_many(recorded)
        assert state_db.get(copy, copy.stat()) is None


def test_a_copy_of_a_new_object_written_as_soon_as_it_is_restored_is_read_again(
    tmp_path: pathlib.Path,
) -> None:
    """The object's modification time is its source's, which can be of the clock step in which its
    copy is put in place and written: the entry has to hold another one."""
    files = tmp_path / "files"
    recorded = list[tuple[pathlib.Path, os.stat_result, str]]()
    kept = 0
    for number in range(100):
        source, copy = tmp_path / f"{number}.source", tmp_path / f"{number}.csv"
        source.write_bytes(b"old %03d" % number)
        record = cache.save_to_cache(source, files, checkout_mode=cache.CheckoutMode.COPY)
        cache.restore_from_cache(
            copy, record, files, checkout_mode=cache.CheckoutMode.COPY, recorded=recorded
        )
        cached = cache.get_cache_path(files, record["hash"])
        kept += recorded[-1][1].st_mtime_ns == cached.stat().st_mtime_ns
        copy.write_bytes(b"new %03d" % number)
    with state.StateDB(tmp_path / ".pivot") as state_db:
        state_db.save_many(recorded)
        found = state_db.get_many([(path, path.stat()) for path, _, _ in recorded])

    stale = sum(found[path] is not None for path, _, _ in recorded)
    assert len(recorded) == 100
    assert stale == 0, f"{stale} of 100 rewritten copies kept the hash of the object"
    assert kept == 0, "a write in the clock step of the object's time would leave its entry's time"


def test_a_restored_copy_is_recorded_and_an_edit_set_back_is_read_again(
    tmp_path: pathlib.Path, mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The rename that puts a copy in place moves its change time; its entry holds the time it
    has there, so the copy is not read, and an edit with its modification time set back is."""
    files = tmp_path / "files"
    source = tmp_path / "source.csv"
    source.write_bytes(b"old!")
    record = cache.save_to_cache(source, files, checkout_mode=cache.CheckoutMode.COPY)
    copy = tmp_path / "copy.csv"
    recorded = list[tuple[pathlib.Path, os.stat_result, str]]()
    _helper_replace_later(monkeypatch, lambda: None)

    assert cache.restore_from_cache(
        copy, record, files, checkout_mode=cache.CheckoutMode.COPY, recorded=recorded
    )

    with state.StateDB(tmp_path / ".pivot") as state_db:
        state_db.save_many(recorded)
        reads = mocker.spy(cache, "_hash_contents")
        assert cache.hash_file(copy, state_db)[0] == record["hash"]
        assert reads.call_count == 0, "the restored copy is not read"

        _helper_edit_and_set_back(copy, b"new!")

        assert cache.hash_file(copy, state_db)[0] == cache.hash_file(copy)[0]
