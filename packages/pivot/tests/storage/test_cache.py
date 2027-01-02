from __future__ import annotations

import concurrent.futures
import errno
import fcntl
import functools
import importlib.machinery
import importlib.util
import logging
import mmap
import multiprocessing
import os
import pathlib
import py_compile
import queue
import re
import shutil
import stat
import sys
import tempfile
import time
from typing import TYPE_CHECKING, Any, NoReturn, cast

import pytest
import xxhash

from pivot import exceptions, project
from pivot.storage import (
    cache,
    dir_entries,
    disk,
    listing,
    mounts,
    ownership,
    regular_file,
    removal,
    restore_record,
    state,
    track,
    workspace,
)
from pivot.types import DirHash, DirManifestEntry, FileHash, HashInfo, is_dir_hash
from tests import deep_input_support, helpers, recursion_gc_cases, recursion_gc_support

if TYPE_CHECKING:
    import io
    from collections.abc import Callable

    from pytest_mock import MockerFixture

    from pivot import state_dir


def _helper_entries(directory: pathlib.Path) -> list[str]:
    """The sorted names in a cache prefix directory, less its lock files, which persist."""
    return sorted(
        p.name
        for p in directory.iterdir()
        if p.name != cache._PREFIX_LOCK and not p.name.endswith(cache._TREE_LOCK_SUFFIX)
    )


def _helper_assert_no_temp_dirs(
    parent: pathlib.Path,
    *,
    allow_lock_files: bool = True,
    state_dir: pathlib.Path | None = None,
) -> None:
    """Assert no restore/backup temp directories exist.

    Lock files live in state_dir/locks/, not next to data files.
    When allow_lock_files=False, also checks the locks dir for leftover lock files.
    """
    unexpected = list[pathlib.Path]()
    for p in parent.iterdir():
        if p.name.startswith(cache._RESTORE_TEMP_PREFIX) or p.name.startswith(
            cache._BACKUP_TEMP_PREFIX
        ):
            unexpected.append(p)
    if not allow_lock_files and state_dir is not None:
        lock_dir = state_dir / "locks"
        if lock_dir.exists():
            for p in lock_dir.iterdir():
                if p.name.startswith(cache._RESTORE_LOCK_PREFIX):
                    unexpected.append(p)
    assert len(unexpected) == 0, f"Found unexpected temp artifacts: {unexpected}"


def _helper_cached_listing(cache_dir: pathlib.Path, record: DirHash) -> listing.DirListing:
    """Return a directory record's cached listing, which every saved directory must have."""
    members = cache.cached_listing(cache_dir, record, published=None)
    assert members is not None
    return members


if TYPE_CHECKING:
    from collections.abc import Generator
    from multiprocessing.managers import SyncManager
    from threading import Barrier, Event


@pytest.fixture
def mp_manager() -> Generator[SyncManager]:
    """Provide a multiprocessing Manager with automatic cleanup."""
    manager = multiprocessing.get_context("spawn").Manager()
    yield manager
    manager.shutdown()


# === Hash File Tests ===


def test_hash_file(tmp_path: pathlib.Path) -> None:
    """hash_file returns consistent xxhash64 hash."""
    test_file = tmp_path / "file.txt"
    test_file.write_text("hello world")

    hash1, stat1 = cache.hash_file(test_file)
    hash2, stat2 = cache.hash_file(test_file)

    assert hash1 == hash2
    assert len(hash1) == 16  # xxhash64 hex is 16 chars
    assert stat1.st_size == stat2.st_size


def test_hash_file_different_content(tmp_path: pathlib.Path) -> None:
    """Different content produces different hash."""
    file1 = tmp_path / "file1.txt"
    file2 = tmp_path / "file2.txt"
    file1.write_text("hello")
    file2.write_text("world")

    hash1, _ = cache.hash_file(file1)
    hash2, _ = cache.hash_file(file2)
    assert hash1 != hash2


def test_hash_file_uses_state_cache(tmp_path: pathlib.Path) -> None:
    """hash_file uses state cache to skip rehashing."""
    test_file = tmp_path / "file.txt"
    test_file.write_text("content")
    db_path = tmp_path

    with state.StateDB(db_path) as db:
        cache.hash_file(test_file, state_db=db)  # First hash populates cache
        db.save(test_file, test_file.stat(), "cached_hash")
        hash2, _ = cache.hash_file(test_file, state_db=db)

    assert hash2 == "cached_hash"


def test_hash_file_binary(tmp_path: pathlib.Path) -> None:
    """hash_file works with binary content."""
    test_file = tmp_path / "binary.bin"
    test_file.write_bytes(b"\x00\x01\x02\xff\xfe")

    file_hash, _ = cache.hash_file(test_file)

    assert len(file_hash) == 16


def test_hash_file_large_uses_mmap(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Large files (>=MMAP_THRESHOLD) use mmap and produce valid hashes."""
    # Monkeypatch threshold to 100 bytes to avoid writing large files
    monkeypatch.setattr(cache, "MMAP_THRESHOLD", 100)

    small_file = tmp_path / "small.bin"
    small_file.write_bytes(b"x" * 50)  # Below threshold

    large_file = tmp_path / "large.bin"
    large_file.write_bytes(b"x" * 150)  # Above threshold

    # Both should produce valid hashes
    small_hash, _ = cache.hash_file(small_file)
    large_hash, _ = cache.hash_file(large_file)

    assert len(small_hash) == 16
    assert len(large_hash) == 16
    # Hashes should be different (different content sizes)
    assert small_hash != large_hash


def test_hash_file_mmap_consistent(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Mmap and buffered read produce identical hashes for same content."""
    # Use small content but monkeypatch threshold to test both paths
    content = b"test content for mmap consistency check"
    test_file = tmp_path / "test.bin"
    test_file.write_bytes(content)

    # Set threshold below content size to force mmap path
    monkeypatch.setattr(cache, "MMAP_THRESHOLD", 10)
    mmap_hash, _ = cache.hash_file(test_file)

    # Set threshold above content size to force buffered path
    monkeypatch.setattr(cache, "MMAP_THRESHOLD", len(content) + 100)
    buffered_hash, _ = cache.hash_file(test_file)

    # Both methods must produce identical hash
    assert mmap_hash == buffered_hash


def test_hash_file_mmap_fallback(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Falls back to buffered read when mmap fails."""
    # Use small content with low threshold to trigger mmap path
    content = b"test content for mmap fallback testing"
    test_file = tmp_path / "test.bin"
    test_file.write_bytes(content)

    # Set threshold below content size to trigger mmap path
    monkeypatch.setattr(cache, "MMAP_THRESHOLD", 10)

    # Get expected hash via normal path first (mmap succeeds)
    expected_hash, _ = cache.hash_file(test_file)

    # Now make mmap fail
    def failing_mmap(*args: object, **kwargs: object) -> mmap.mmap:
        raise OSError("mmap failed")

    monkeypatch.setattr(mmap, "mmap", failing_mmap)

    # Should fall back to buffered read and produce same hash
    fallback_hash, _ = cache.hash_file(test_file)
    assert fallback_hash == expected_hash


@pytest.mark.parametrize(
    ("kind", "named"),
    [
        pytest.param("fifo", "a FIFO", id="fifo"),
        pytest.param("socket", "a socket", id="socket"),
        pytest.param("symlink_to_fifo", "a FIFO", id="symlink_to_fifo"),
        pytest.param("symlink_to_device", "a device", id="symlink_to_device"),
    ],
)
def test_hash_file_refuses_an_entry_that_is_not_a_regular_file_at_once(
    tmp_path: pathlib.Path, kind: str, named: str
) -> None:
    """A FIFO, a socket or a device, or a symlink to one, is never opened: ``hash_file`` raises
    ``NotAFileError`` at once, naming what its ``stat`` follows to (never the symlink), where an
    open of the FIFO would wait for a writer and a read of ``/dev/null`` would hash it as empty.
    Each call must return within the hard timeout of ``helpers.call_without_waiting``."""
    path = tmp_path / "input"
    helpers.occupy(path, kind)

    with pytest.raises(exceptions.NotAFileError) as raised:
        helpers.call_without_waiting(
            lambda: cache.hash_file(path), lambda: helpers.free_fifo(path), timeout=10
        )

    assert (raised.value.kind, raised.value.filename) == (named, str(path))
    assert str(raised.value) == f"Is {named}, not a regular file: {path}"


@pytest.mark.parametrize(
    ("kind", "content"),
    [
        pytest.param("regular_file", b"data", id="regular_file"),
        pytest.param("symlink_to_file", b"target", id="symlink_to_file"),
    ],
)
def test_hash_file_hashes_a_regular_file_and_a_symlink_to_one(
    tmp_path: pathlib.Path, kind: str, content: bytes
) -> None:
    """A regular file, or a symlink to one, hashes to its bytes' xxhash64 as before."""
    path = tmp_path / "input"
    helpers.occupy(path, kind)

    file_hash, file_stat = cache.hash_file(path)

    assert (file_hash, file_stat.st_size) == (xxhash.xxh64(content).hexdigest(), len(content))


def test_hash_file_raises_for_a_directory_and_a_missing_path_as_before(
    tmp_path: pathlib.Path,
) -> None:
    """A directory raises ``IsADirectoryError``, as an open of one does, and a dependency read
    as a file there stays "a directory, not a file"; a missing path raises
    ``FileNotFoundError``, a missing dependency."""
    with pytest.raises(IsADirectoryError) as directory:
        cache.hash_file(tmp_path)
    with pytest.raises(FileNotFoundError):
        cache.hash_file(tmp_path / "absent")

    assert (directory.value.errno, directory.value.filename) == (errno.EISDIR, str(tmp_path))


def test_hash_file_refuses_a_fifo_swapped_in_after_its_stat_at_once(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The read checks the descriptor it reads (``regular_file.open_regular_file``), not the
    ``stat`` before it: a regular file replaced by a FIFO between ``hash_file``'s ``stat`` and its
    open (here inside the state-cache lookup, which runs between them) is refused at once, never
    waited on."""
    path = tmp_path / "input"
    path.write_text("data")
    (tmp_path / "state").mkdir()
    with state.StateDB(tmp_path / "state") as db:
        lookup = db.get

        def _swap_for_a_fifo(file_path: pathlib.Path, file_stat: os.stat_result) -> str | None:
            path.unlink()
            os.mkfifo(path, 0o600)
            return lookup(file_path, file_stat)

        monkeypatch.setattr(db, "get", _swap_for_a_fifo)
        with pytest.raises(exceptions.NotAFileError) as raised:
            helpers.call_without_waiting(
                lambda: cache.hash_file(path, db, pending=[]),
                lambda: helpers.free_fifo(path),
                timeout=10,
            )

    assert raised.value.kind == "a FIFO"
    assert stat.S_ISFIFO(os.lstat(path).st_mode), "the swap happened before the read"


# === Hash Directory Tests ===


def test_hash_directory(tmp_path: pathlib.Path) -> None:
    """hash_directory returns a record, listing, and the bytes that produced the record."""
    test_dir = tmp_path / "mydir"
    test_dir.mkdir()
    (test_dir / "a.txt").write_text("content a")
    (test_dir / "b.txt").write_text("content b")

    hashed = cache.hash_directory(test_dir, view=disk.DISK, published=None)

    assert len(hashed["record"]["hash"]) == 16
    assert hashed["record"]["nfiles"] == 2
    assert hashed["record"]["size"] == len("content a") + len("content b")
    assert len(hashed["listing"]["files"]) == 2
    assert listing.decode(hashed["data"]) == hashed["listing"]


def test_hash_directory_warns_about_left_out_symlinks(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A recorded directory names each user symlink it leaves out, in one warning."""
    test_dir = tmp_path / "artifact"
    (test_dir / "nested").mkdir(parents=True)
    target = test_dir / "target.txt"
    target.write_text("target")
    (test_dir / "link.txt").symlink_to(target)
    (test_dir / "nested" / "other.txt").symlink_to(target)

    with caplog.at_level(logging.WARNING, logger="pivot.storage.cache"):
        members = cache.hash_directory(
            test_dir, warn_left_out_symlinks=True, view=disk.DISK, published=None
        )["listing"]

    assert [entry["relpath"] for entry in members["files"]] == ["target.txt"]
    assert [record.getMessage() for record in caplog.records] == [
        f"Directory artifact {test_dir} leaves out symlinks link.txt, nested/other.txt "
        + "(a symlink inside a directory artifact is not stored); "
        + "replace each with a real file or directory"
    ]


def test_hash_directory_rehash_is_silent_about_left_out_symlinks(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Status and skip checks re-hash a directory without repeating the warning."""
    test_dir = tmp_path / "artifact"
    test_dir.mkdir()
    (test_dir / "target.txt").write_text("target")
    (test_dir / "link.txt").symlink_to(test_dir / "target.txt")

    with caplog.at_level(logging.WARNING, logger="pivot.storage.cache"):
        cache.hash_directory(test_dir, view=disk.DISK, published=None)

    assert caplog.records == []


def test_hash_directory_hashes_cache_object_links_by_target(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A symlink checkout's link to a cache object counts as the file it points to."""
    source = tmp_path / "source"
    source.mkdir()
    (source / "keep.txt").write_text("keep")
    cache_dir = tmp_path / "cache"
    expected = cache.hash_directory(source, view=disk.DISK, published=None)
    cache.save_to_cache(source, cache_dir, checkout_mode=cache.CheckoutMode.COPY)
    linked = tmp_path / "linked"
    linked.mkdir()
    (linked / "keep.txt").symlink_to(
        cache.get_cache_path(cache_dir, expected["listing"]["files"][0]["hash"])
    )

    with caplog.at_level(logging.WARNING, logger="pivot.storage.cache"):
        result = cache.hash_directory(
            linked,
            cache_dir=cache_dir,
            warn_left_out_symlinks=True,
            view=disk.DISK,
            published=None,
        )

    assert result == expected
    assert caplog.records == []


def test_hash_directory_leaves_out_links_to_hash_named_files_outside_the_cache(
    tmp_path: pathlib.Path,
) -> None:
    """Only a link into the given cache root is content, however its target is named."""
    source = tmp_path / "source"
    source.mkdir()
    (source / "keep.txt").write_text("keep")
    cache_dir = tmp_path / "cache"
    members = cache.hash_directory(source, view=disk.DISK, published=None)["listing"]
    cache.save_to_cache(source, cache_dir, checkout_mode=cache.CheckoutMode.COPY)
    linked = tmp_path / "linked"
    linked.mkdir()
    (linked / "keep.txt").symlink_to(cache.get_cache_path(cache_dir, members["files"][0]["hash"]))

    assert cache.hash_directory(
        linked, cache_dir=tmp_path / "other-cache", view=disk.DISK, published=None
    )["listing"] == (listing.DirListing(files=[], empty_dirs=[]))
    assert cache.hash_directory(linked, view=disk.DISK, published=None)[
        "listing"
    ] == listing.DirListing(files=[], empty_dirs=[])


def test_hash_directory_relative_paths(tmp_path: pathlib.Path) -> None:
    """The listing contains relative paths only."""
    test_dir = tmp_path / "mydir"
    test_dir.mkdir()
    (test_dir / "file.txt").write_text("content")
    subdir = test_dir / "subdir"
    subdir.mkdir()
    (subdir / "nested.txt").write_text("nested")
    members = cache.hash_directory(test_dir, view=disk.DISK, published=None)["listing"]

    relpaths = [e["relpath"] for e in members["files"]]
    assert "file.txt" in relpaths
    assert "subdir/nested.txt" in relpaths
    assert not any(str(tmp_path) in p for p in relpaths)


def test_hash_directory_sorted_listing(tmp_path: pathlib.Path) -> None:
    """Listing entries are sorted by relpath."""
    test_dir = tmp_path / "mydir"
    test_dir.mkdir()
    (test_dir / "z.txt").write_text("z")
    (test_dir / "a.txt").write_text("a")
    (test_dir / "m.txt").write_text("m")
    members = cache.hash_directory(test_dir, view=disk.DISK, published=None)["listing"]

    relpaths = [e["relpath"] for e in members["files"]]
    assert relpaths == sorted(relpaths)


def test_hash_directory_deterministic(tmp_path: pathlib.Path) -> None:
    """Same directory content produces same hash."""
    dir1 = tmp_path / "dir1"
    dir2 = tmp_path / "dir2"
    for d in [dir1, dir2]:
        d.mkdir()
        (d / "file.txt").write_text("same content")

    hash1 = cache.hash_directory(dir1, view=disk.DISK, published=None)["record"]["hash"]
    hash2 = cache.hash_directory(dir2, view=disk.DISK, published=None)["record"]["hash"]

    assert hash1 == hash2


def test_hash_directory_includes_size(tmp_path: pathlib.Path) -> None:
    """Listing entries include file size."""
    test_dir = tmp_path / "mydir"
    test_dir.mkdir()
    (test_dir / "file.txt").write_text("hello")
    members = cache.hash_directory(test_dir, view=disk.DISK, published=None)["listing"]

    assert members["files"][0]["size"] == 5


def test_hash_directory_skips_symlinks(tmp_path: pathlib.Path) -> None:
    """Symlinks in directory are skipped."""
    test_dir = tmp_path / "mydir"
    test_dir.mkdir()
    (test_dir / "real.txt").write_text("content")
    (test_dir / "link.txt").symlink_to(test_dir / "real.txt")
    members = cache.hash_directory(test_dir, view=disk.DISK, published=None)["listing"]

    relpaths = [e["relpath"] for e in members["files"]]
    assert "real.txt" in relpaths
    assert "link.txt" not in relpaths, "Symlinks should be skipped"


def test_hash_directory_marks_executable(tmp_path: pathlib.Path) -> None:
    """Executable files are marked in listing entries."""
    test_dir = tmp_path / "mydir"
    test_dir.mkdir()
    regular = test_dir / "regular.txt"
    regular.write_text("content")
    executable = test_dir / "script.sh"
    executable.write_text("#!/bin/bash")
    executable.chmod(executable.stat().st_mode | stat.S_IXUSR)

    members = cache.hash_directory(test_dir, view=disk.DISK, published=None)["listing"]

    members_by_path = {e["relpath"]: e for e in members["files"]}
    assert members_by_path["regular.txt"]["isexec"] is False
    assert members_by_path["script.sh"]["isexec"] is True


def test_hash_directory_raises_on_unreadable_subdirs(tmp_path: pathlib.Path) -> None:
    """Unreadable subdirectories raise PermissionError (fail-fast, no partial hashes)."""
    test_dir = tmp_path / "mydir"
    test_dir.mkdir()
    (test_dir / "readable.txt").write_text("content")
    unreadable = test_dir / "unreadable"
    unreadable.mkdir()
    (unreadable / "hidden.txt").write_text("hidden")
    unreadable.chmod(0o000)

    try:
        with pytest.raises(PermissionError):
            cache.hash_directory(test_dir, view=disk.DISK, published=None)
    finally:
        unreadable.chmod(0o755)


def test_hash_directory_handles_deleted_file(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Files deleted between scan and hash are gracefully skipped."""
    test_dir = tmp_path / "mydir"
    test_dir.mkdir()
    (test_dir / "keep.txt").write_text("keep")
    to_delete = test_dir / "delete.txt"
    to_delete.write_text("delete")

    original_hash_contents = cache._hash_contents

    def hash_contents_after_delete(
        path: pathlib.Path, file_stat: os.stat_result, view: state_dir.View, recordable: bool
    ) -> tuple[str, bool]:
        if os.fspath(path) == os.fspath(to_delete):
            to_delete.unlink()
        return original_hash_contents(path, file_stat, view, recordable)

    monkeypatch.setattr(cache, "_hash_contents", hash_contents_after_delete)
    members = cache.hash_directory(test_dir, view=disk.DISK, published=None)["listing"]
    assert len(members["files"]) == 1
    assert members["files"][0]["relpath"] == "keep.txt"


def test_hash_file_permission_error(tmp_path: pathlib.Path) -> None:
    """hash_file raises PermissionError for unreadable files (fail-fast)."""
    test_file = tmp_path / "unreadable.txt"
    test_file.write_text("content")
    test_file.chmod(0o000)

    try:
        with pytest.raises(PermissionError):
            cache.hash_file(test_file)
    finally:
        # Cleanup
        test_file.chmod(0o644)


def test_hash_file_state_cache_invalidation(tmp_path: pathlib.Path) -> None:
    """State cache correctly invalidates when file mtime or size changes."""
    test_file = tmp_path / "file.txt"
    test_file.write_text("original")
    db_path = tmp_path

    with state.StateDB(db_path) as db:
        # First hash - cache miss
        hash1, _ = cache.hash_file(test_file, state_db=db)

        # Second hash - cache hit (should return cached value)
        cached_hash, _ = cache.hash_file(test_file, state_db=db)
        assert cached_hash == hash1

        # Modify file content (changes both mtime and size)
        import time

        time.sleep(0.01)  # Ensure mtime changes
        test_file.write_text("modified content")

        # Third hash - cache should be invalidated
        hash2, _ = cache.hash_file(test_file, state_db=db)
        assert hash2 != hash1, "Hash should change when file content changes"


# === Save to Cache Tests ===


def test_save_to_cache_creates_cache_file(tmp_path: pathlib.Path) -> None:
    """save_to_cache creates file in cache directory."""
    test_file = tmp_path / "file.txt"
    test_file.write_text("content")
    cache_dir = tmp_path / "cache"

    output_hash = cache.save_to_cache(test_file, cache_dir)
    assert output_hash is not None

    cache_path = cache_dir / output_hash["hash"][:2] / output_hash["hash"][2:]
    assert cache_path.exists()


def test_save_to_cache_read_only(tmp_path: pathlib.Path) -> None:
    """Cached files are read-only (mode 0o444)."""
    test_file = tmp_path / "file.txt"
    test_file.write_text("content")
    cache_dir = tmp_path / "cache"

    output_hash = cache.save_to_cache(test_file, cache_dir)
    assert output_hash is not None

    cache_path = cache_dir / output_hash["hash"][:2] / output_hash["hash"][2:]
    mode = cache_path.stat().st_mode & 0o777
    assert mode == 0o444


def test_save_to_cache_creates_symlink(tmp_path: pathlib.Path) -> None:
    """Original file is replaced with symlink to cache when SYMLINK mode used."""
    test_file = tmp_path / "file.txt"
    test_file.write_text("content")
    cache_dir = tmp_path / "cache"

    cache.save_to_cache(test_file, cache_dir, checkout_mode=cache.CheckoutMode.SYMLINK)

    assert test_file.is_symlink()


def test_save_to_cache_directory(tmp_path: pathlib.Path) -> None:
    """save_to_cache stores a directory record and its listing."""
    test_dir = tmp_path / "mydir"
    test_dir.mkdir()
    (test_dir / "file.txt").write_text("content")
    cache_dir = tmp_path / "cache"

    output_hash = cache.save_to_cache(test_dir, cache_dir)

    assert is_dir_hash(output_hash)
    assert output_hash["nfiles"] == 1
    assert output_hash["size"] == len("content")
    assert cache.cached_listing(cache_dir, output_hash, published=None) == listing.DirListing(
        files=[
            {
                "relpath": "file.txt",
                "hash": cache.hash_file(test_dir / "file.txt")[0],
                "size": len("content"),
                "isexec": False,
            }
        ],
        empty_dirs=[],
    )
    assert test_dir.is_symlink() or test_dir.is_dir()


def test_save_to_cache_deduplicates(tmp_path: pathlib.Path) -> None:
    """Identical files share cache entry."""
    file1 = tmp_path / "file1.txt"
    file2 = tmp_path / "file2.txt"
    file1.write_text("same content")
    file2.write_text("same content")
    cache_dir = tmp_path / "cache"

    hash1 = cache.save_to_cache(file1, cache_dir)
    hash2 = cache.save_to_cache(file2, cache_dir)
    assert hash1 is not None and hash2 is not None

    assert hash1["hash"] == hash2["hash"]


def test_save_atomic_no_partial(tmp_path: pathlib.Path) -> None:
    """No partial files on failure."""
    test_file = tmp_path / "file.txt"
    test_file.write_text("content")
    cache_dir = tmp_path / "cache"

    cache.save_to_cache(test_file, cache_dir)

    tmp_files = [*cache_dir.rglob("*.tmp"), *cache_dir.rglob(f"{cache._CACHE_TEMP_PREFIX}*")]
    assert len(tmp_files) == 0


# === Restore from Cache Tests ===


def test_restore_from_cache_creates_link(tmp_path: pathlib.Path) -> None:
    """restore_from_cache creates symlink to cached file when SYMLINK mode used."""
    test_file = tmp_path / "file.txt"
    test_file.write_text("content")
    cache_dir = tmp_path / "cache"

    output_hash = cache.save_to_cache(
        test_file, cache_dir, checkout_mode=cache.CheckoutMode.SYMLINK
    )
    test_file.unlink()

    restored = cache.restore_from_cache(
        test_file, output_hash, cache_dir, checkout_mode=cache.CheckoutMode.SYMLINK
    )

    assert restored is True
    assert test_file.is_symlink()
    assert test_file.read_text() == "content"


def test_restore_from_cache_missing(tmp_path: pathlib.Path) -> None:
    """restore_from_cache returns False if cache entry missing."""
    test_file = tmp_path / "file.txt"
    cache_dir = tmp_path / "cache"
    missing_hash: FileHash = {"hash": "0" * 16, "isexec": False}

    restored = cache.restore_from_cache(test_file, missing_hash, cache_dir)

    assert restored is False


def test_restore_directory_from_cache(tmp_path: pathlib.Path) -> None:
    """restore_from_cache restores directories."""
    test_dir = tmp_path / "mydir"
    test_dir.mkdir()
    (test_dir / "file.txt").write_text("content")
    cache_dir = tmp_path / "cache"

    output_hash = cache.save_to_cache(test_dir, cache_dir)
    cache.remove_output(test_dir)  # Use remove_output to handle symlinks

    restored = cache.restore_from_cache(test_dir, output_hash, cache_dir)

    assert restored is True
    assert (test_dir / "file.txt").exists()


# === A restore of a module source removes its bytecode ===


def _helper_cached_source(tmp_path: pathlib.Path, text: str, mtime: float) -> FileHash:
    """Save ``text`` to the cache at tmp_path/cache, its object's mtime set to ``mtime``."""
    staged = tmp_path / "staging" / "source.py"
    staged.parent.mkdir(exist_ok=True)
    staged.write_text(text)
    record = cache.save_to_cache(staged, tmp_path / "cache", checkout_mode=cache.CheckoutMode.COPY)
    assert "nfiles" not in record
    os.utime(cache.get_cache_path(tmp_path / "cache", record["hash"]), (mtime, mtime))
    removal.clear_path(staged.parent)
    return record


def _helper_bytecode(source: pathlib.Path) -> list[pathlib.Path]:
    """Where an import caches the bytecode of ``source``, at each optimization level."""
    return [
        pathlib.Path(importlib.util.cache_from_source(os.fspath(source), optimization=level))
        for level in ("", 1, 2)
    ]


def _helper_loaded_value(source: pathlib.Path) -> object:
    """``VALUE`` of the module ``source`` as an import loads it, its cached bytecode included."""
    loader = importlib.machinery.SourceFileLoader("restored_module", os.fspath(source))
    spec = importlib.util.spec_from_loader("restored_module", loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return cast("object", module.VALUE)


@pytest.mark.parametrize(
    "mode", [cache.CheckoutMode.COPY, cache.CheckoutMode.HARDLINK, cache.CheckoutMode.SYMLINK]
)
def test_a_restored_module_source_loads_its_own_code_not_the_bytecode_before_it(
    tmp_path: pathlib.Path, mode: cache.CheckoutMode
) -> None:
    """out/mod.py is restored holding ``VALUE = 1`` and compiled, then restored holding
    ``VALUE = 2``. Both objects have one size and one mtime, which each checkout leaves on
    mod.py, so the first's bytecode header matches the second: the second restore removes that
    bytecode, and an import of mod.py runs ``VALUE = 2``."""
    cache_dir = tmp_path / "cache"
    first = _helper_cached_source(tmp_path, "VALUE = 1\n", 1_700_000_000)
    second = _helper_cached_source(tmp_path, "VALUE = 2\n", 1_700_000_000)
    module = tmp_path / "out" / "mod.py"
    cache.restore_from_cache(module, first, cache_dir, checkout_mode=mode)
    py_compile.compile(
        os.fspath(module),
        cfile=os.fspath(_helper_bytecode(module)[0]),
        doraise=True,
        invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP,
    )
    assert _helper_loaded_value(module) == 1

    cache.restore_from_cache(module, second, cache_dir, checkout_mode=mode)

    assert _helper_loaded_value(module) == 2


def test_a_restore_removes_a_sources_bytecode_at_each_optimization_and_nothing_else(
    tmp_path: pathlib.Path,
) -> None:
    """out/__pycache__ holds bytecode of mod.py at each optimization level, of other.py, and of
    the name data.txt. Restoring mod.py removes its three; restoring data.txt, no module source,
    removes nothing; other.py's stays."""
    cache_dir = tmp_path / "cache"
    record = _helper_cached_source(tmp_path, "VALUE = 1\n", 1_700_000_000)
    out = tmp_path / "out"
    held = [
        *_helper_bytecode(out / "mod.py"),
        *_helper_bytecode(out / "other.py"),
        *_helper_bytecode(out / "data.txt"),
    ]
    for path in held:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"bytecode")

    for name in ("mod.py", "data.txt"):
        cache.restore_from_cache(out / name, record, cache_dir)

    assert [path.exists() for path in held] == [False] * 3 + [True] * 6


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads and writes a directory whatever its mode")
def test_a_restore_whose_bytecode_cannot_be_removed_fails_with_the_source_restored(
    tmp_path: pathlib.Path,
) -> None:
    """out/__pycache__, which this user cannot search, may hold mod.py's bytecode: the restore of
    mod.py writes it, then fails on the ``lstat`` of that bytecode, naming it."""
    cache_dir = tmp_path / "cache"
    record = _helper_cached_source(tmp_path, "VALUE = 1\n", 1_700_000_000)
    module = tmp_path / "out" / "mod.py"
    (module.parent / "__pycache__").mkdir(parents=True)
    (module.parent / "__pycache__").chmod(0)

    with pytest.raises(PermissionError) as raised:
        cache.restore_from_cache(module, record, cache_dir)

    assert (raised.value.errno, raised.value.filename) == (
        errno.EACCES,
        os.fspath(_helper_bytecode(module)[0]),
    )
    assert module.read_text() == "VALUE = 1\n"


def test_a_directory_restore_removes_its_sources_bytecode_only_outside_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With a bytecode prefix (``sys.pycache_prefix``), the bytecode of the directory's member
    pkg/mod.py lies outside it: a restore of the directory removes it. Without one it lies in
    pkg/__pycache__, which the restore writes as the listing holds it: the bytecode the
    listing names stays."""
    source = tmp_path / "pkg"
    (source / "__pycache__").mkdir(parents=True)
    (source / "mod.py").write_text("VALUE = 1\n")
    listed = _helper_bytecode(source / "mod.py")[0]
    listed.write_bytes(b"listed bytecode")
    cache_dir = tmp_path / "cache"
    record = cache.save_to_cache(source, cache_dir, checkout_mode=cache.CheckoutMode.COPY)
    cache.remove_output(source)
    cache.restore_from_cache(source, record, cache_dir)
    assert listed.read_bytes() == b"listed bytecode"
    monkeypatch.setattr(sys, "pycache_prefix", os.fspath(tmp_path / "prefix"))
    outside = _helper_bytecode(source / "mod.py")
    for path in outside:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"stale bytecode")
    cache.remove_output(source)

    cache.restore_from_cache(source, record, cache_dir)

    assert [path.exists() for path in outside] == [False] * 3
    assert listed.read_bytes() == b"listed bytecode"


def _helper_bytecode_reads(view: state_dir.View, module: pathlib.Path) -> tuple[bool, bool, int]:
    """Through ``view``: whether ``module`` stands, whether its bytecode does, and the
    permission bits of the directory holding that bytecode."""
    compiled = _helper_bytecode(module)[0]
    return (
        view.lexists(module),
        view.lexists(compiled),
        stat.S_IMODE(view.stat(compiled.parent).st_mode),
    )


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads and writes a directory whatever its mode")
@pytest.mark.parametrize(
    "bytecode_mode", [0o755, 0o555, 0o000], ids=["writable", "read-only", "unsearchable"]
)
@pytest.mark.parametrize(
    "mode", [cache.CheckoutMode.COPY, cache.CheckoutMode.HARDLINK, cache.CheckoutMode.SYMLINK]
)
def test_a_prediction_foresees_a_restores_removal_of_its_sources_bytecode(
    tmp_path: pathlib.Path, bytecode_mode: int, mode: cache.CheckoutMode
) -> None:
    """out/__pycache__ holds mod.py's bytecode, with ``bytecode_mode``: the removal deletes it;
    makes the directory writable, then deletes it; or fails, as the restore of mod.py does
    after writing mod.py. The prediction of that restore (``restore_problem``) meets what the
    restore meets, and through its view mod.py, its bytecode and that directory then read as
    the disk does."""
    cache_dir = tmp_path / "cache"
    record = _helper_cached_source(tmp_path, "VALUE = 1\n", 1_700_000_000)
    module = tmp_path / "out" / "mod.py"
    compiled = _helper_bytecode(module)[0]
    compiled.parent.mkdir(parents=True)
    compiled.write_bytes(b"stale bytecode")
    compiled.parent.chmod(bytecode_mode)
    view = workspace.Foreseen.empty()

    foreseen = cache.restore_problem(
        module,
        record,
        cache_dir,
        cache.ForeseenRestores({}, view, tmp_path / ".pivot"),
        published=cache.Published(cache_dir),
        checkout_modes=[mode],
    )
    if isinstance(foreseen, restore_record.Restored):
        view.restore(module, foreseen)
        foreseen = None
    predicted = _helper_bytecode_reads(view, module)
    try:
        cache.restore_from_cache(module, record, cache_dir, checkout_modes=[mode])
    except OSError as error:
        met = error
    else:
        met = None

    assert _helper_words(foreseen) == _helper_words(met)
    assert predicted == _helper_bytecode_reads(disk.DISK, module)


def _helper_restore_again(
    path: pathlib.Path, output_hash: HashInfo, cache_dir: pathlib.Path
) -> bool:
    """Remove the output at ``path`` and restore it from the cache through its tree."""
    cache.remove_output(path)
    return cache.restore_from_cache(
        path, output_hash, cache_dir, checkout_mode=cache.CheckoutMode.SYMLINK
    )


def _helper_tree_warnings(caplog: pytest.LogCaptureFixture, tree: pathlib.Path) -> list[str]:
    return [record.getMessage() for record in caplog.records if str(tree) in record.getMessage()]


def test_a_restore_names_a_tree_whose_marker_holds_another_listing_once_until_it_changes(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A restore that passes over a whole-directory tree, whose marker holds the bytes of another
    listing, for the tree's files restores them one by one and names the tree once while its
    marker is unchanged on disk, however many restores read it, and again once it changes."""
    test_dir = tmp_path / "mydir"
    test_dir.mkdir()
    (test_dir / "file.txt").write_text("content")
    cache_dir = tmp_path / "cache"
    output_hash = cache.save_to_cache(test_dir, cache_dir, checkout_mode=cache.CheckoutMode.SYMLINK)
    assert is_dir_hash(output_hash)
    tree = cache.tree_path(cache_dir, output_hash["hash"])
    helpers.mark_for_another_listing(tree)
    marker = tree.with_name(tree.name + cache.TREE_MARKER_SUFFIXES[0])
    os.utime(marker, ns=(1_000_000_000, 1_000_000_000))

    with caplog.at_level(logging.WARNING, logger="pivot.storage.cache"):
        restored = [_helper_restore_again(test_dir, output_hash, cache_dir) for _ in range(2)]
        once = _helper_tree_warnings(caplog, tree)
        os.utime(marker, ns=(2_000_000_000, 2_000_000_000))
        restored.append(_helper_restore_again(test_dir, output_hash, cache_dir))

    assert restored == [True] * 3
    assert (test_dir / "file.txt").read_text() == "content"
    assert len(once) == 1, once
    assert _helper_tree_warnings(caplog, tree) == once * 2


def test_a_restore_names_a_damaged_tree_again_once_a_restore_found_it_whole(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A restore that passes over an unmarked whole-directory tree holding a file its listing
    does not names the tree. A restore that finds the tree whole again shows that problem
    gone, so one that finds the same damage again names it again, though its marker is again
    missing, as it was the first time."""
    test_dir = tmp_path / "mydir"
    test_dir.mkdir()
    (test_dir / "file.txt").write_text("content")
    cache_dir = tmp_path / "cache"
    output_hash = cache.save_to_cache(test_dir, cache_dir, checkout_mode=cache.CheckoutMode.SYMLINK)
    assert is_dir_hash(output_hash)
    tree = cache.tree_path(cache_dir, output_hash["hash"])
    marker = tree.with_name(tree.name + cache.TREE_MARKER_SUFFIXES[0])
    stray = tree / "stray.txt"
    tree.chmod(0o755)

    with caplog.at_level(logging.WARNING, logger="pivot.storage.cache"):
        marker.unlink()
        stray.write_text("stray")
        restored = [_helper_restore_again(test_dir, output_hash, cache_dir) for _ in range(2)]
        once = _helper_tree_warnings(caplog, tree)
        stray.unlink()
        restored.append(_helper_restore_again(test_dir, output_hash, cache_dir))
        marker.unlink()
        stray.write_text("stray")
        restored.append(_helper_restore_again(test_dir, output_hash, cache_dir))

    assert restored == [True] * 4
    assert sorted(path.name for path in test_dir.iterdir()) == ["file.txt"]
    assert len(once) == 1, once
    assert _helper_tree_warnings(caplog, tree) == once * 2


def test_restore_directory_hardlink_mode(tmp_path: pathlib.Path) -> None:
    """restore_from_cache restores directories with hardlink mode."""
    test_dir = tmp_path / "mydir"
    test_dir.mkdir()
    subdir = test_dir / "subdir"
    subdir.mkdir()
    (test_dir / "file.txt").write_text("content")
    (subdir / "nested.txt").write_text("nested")
    cache_dir = tmp_path / "cache"

    output_hash = cache.save_to_cache(
        test_dir, cache_dir, checkout_mode=cache.CheckoutMode.HARDLINK
    )
    cache.remove_output(test_dir)

    restored = cache.restore_from_cache(
        test_dir, output_hash, cache_dir, checkout_mode=cache.CheckoutMode.HARDLINK
    )

    assert restored is True
    assert (test_dir / "file.txt").read_text() == "content"
    assert (subdir / "nested.txt").read_text() == "nested"


# === Atomic Directory Restore Tests ===


def test_restore_directory_atomic_no_temp_dirs_on_success(tmp_path: pathlib.Path) -> None:
    """Atomic restore leaves no temp directories on success."""
    test_dir = tmp_path / "mydir"
    test_dir.mkdir()
    (test_dir / "file.txt").write_text("content")
    cache_dir = tmp_path / "cache"

    output_hash = cache.save_to_cache(
        test_dir, cache_dir, checkout_mode=cache.CheckoutMode.HARDLINK
    )
    cache.remove_output(test_dir)

    restored = cache.restore_from_cache(
        test_dir, output_hash, cache_dir, checkout_mode=cache.CheckoutMode.HARDLINK
    )

    assert restored is True
    assert (test_dir / "file.txt").read_text() == "content"
    _helper_assert_no_temp_dirs(tmp_path)


def test_restore_directory_atomic_cleans_up_on_cache_miss(
    tmp_path: pathlib.Path,
) -> None:
    """Atomic restore returns False without creating temp dirs when cache missing."""
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True)
    target = tmp_path / "mydir"

    # Create hash with non-existent cache entry
    missing_hash = DirHash(hash="1234567890abcdef", size=7, nfiles=1)

    result = cache.restore_from_cache(
        target, missing_hash, cache_dir, checkout_mode=cache.CheckoutMode.HARDLINK
    )

    assert result is False
    assert not target.exists()
    _helper_assert_no_temp_dirs(tmp_path, allow_lock_files=False, state_dir=tmp_path / ".pivot")


def test_restore_directory_atomic_cleans_up_on_exception(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Atomic restore cleans up temp directory on exception."""
    test_dir = tmp_path / "mydir"
    test_dir.mkdir()
    (test_dir / "file.txt").write_text("content")
    cache_dir = tmp_path / "cache"

    output_hash = cache.save_to_cache(
        test_dir, cache_dir, checkout_mode=cache.CheckoutMode.HARDLINK
    )
    cache.remove_output(test_dir)

    # Make checkout fail after temp dir is created
    def failing_checkout(*args: object, **kwargs: object) -> None:
        raise OSError("simulated failure")

    monkeypatch.setattr(cache, "_checkout_with_fallback", failing_checkout)

    with pytest.raises(OSError, match="simulated failure"):
        cache.restore_from_cache(
            test_dir, output_hash, cache_dir, checkout_mode=cache.CheckoutMode.HARDLINK
        )

    assert not test_dir.exists()
    _helper_assert_no_temp_dirs(tmp_path)


def test_restore_directory_preserves_original_on_rename_failure(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two-phase rename preserves original if swap fails."""
    test_dir = tmp_path / "mydir"
    test_dir.mkdir()
    (test_dir / "original.txt").write_text("original content")
    cache_dir = tmp_path / "cache"

    # Save a version to cache
    output_hash = cache.save_to_cache(test_dir, cache_dir, checkout_mode=cache.CheckoutMode.COPY)

    # Modify the original
    (test_dir / "original.txt").write_text("modified content")

    # Make the final replace fail
    original_replace = pathlib.Path.replace

    def failing_replace(self: pathlib.Path, target: pathlib.Path) -> pathlib.Path:
        if self.name.startswith(cache._RESTORE_TEMP_PREFIX):
            raise OSError("simulated replace failure")
        return original_replace(self, target)

    monkeypatch.setattr(pathlib.Path, "replace", failing_replace)

    with pytest.raises(OSError, match="simulated replace failure"):
        cache.restore_from_cache(
            test_dir, output_hash, cache_dir, checkout_mode=cache.CheckoutMode.COPY
        )

    # Original should be restored (or still present)
    assert test_dir.exists()
    # The test_dir should have original.txt (though content may vary based on when failure occurred)


def _helper_local_directory(
    tmp_path: pathlib.Path, mode: cache.CheckoutMode
) -> tuple[pathlib.Path, pathlib.Path, HashInfo]:
    """data/out cached (as a whole tree for SYMLINK), then a real directory with a local edit."""
    target = tmp_path / "data" / "out"
    target.mkdir(parents=True)
    (target / "result.txt").write_text("cached")
    cache_dir = tmp_path / "cache"
    output_hash = cache.save_to_cache(target, cache_dir, checkout_mode=mode)
    cache.remove_output(target)
    target.mkdir()
    (target / "result.txt").write_text("local edit")
    return target, cache_dir, output_hash


_SWAP_MODES = [
    pytest.param(cache.CheckoutMode.COPY, id="file-by-file"),
    pytest.param(cache.CheckoutMode.SYMLINK, id="whole-tree-symlink"),
]


@pytest.mark.parametrize("mode", _SWAP_MODES)
def test_directory_restore_checks_the_old_directory_once_it_is_moved_aside(
    tmp_path: pathlib.Path, mode: cache.CheckoutMode
) -> None:
    """With ``before_swap``, a directory restore builds its replacement, renames the old
    directory aside, beside it, and passes where it is to the check, then swaps and removes it."""
    target, cache_dir, output_hash = _helper_local_directory(tmp_path, mode)
    seen = list[tuple[pathlib.Path, str]]()

    def check(entry: pathlib.Path) -> None:
        assert not target.exists(), "the old directory is still at its path"
        seen.append((entry, (entry / "result.txt").read_text()))

    assert cache.restore_from_cache(
        target,
        output_hash,
        cache_dir,
        checkout_mode=mode,
        state_dir=tmp_path / ".pivot",
        before_swap=check,
    )

    ((entry, content),) = seen
    assert entry.parent == target.parent
    assert content == "local edit"
    assert (target / "result.txt").read_text() == "cached"
    _helper_assert_no_temp_dirs(target.parent)


@pytest.mark.parametrize("mode", _SWAP_MODES)
def test_directory_restore_puts_the_old_directory_back_when_its_check_refuses(
    tmp_path: pathlib.Path, mode: cache.CheckoutMode
) -> None:
    """A ``before_swap`` that raises leaves the old directory at its path, unchanged, and the
    error propagates; no temporary or backup entry is left."""
    target, cache_dir, output_hash = _helper_local_directory(tmp_path, mode)

    def refuse(_entry: pathlib.Path) -> None:
        raise exceptions.OutputOwnershipError("refused")

    with pytest.raises(exceptions.OutputOwnershipError, match="refused"):
        cache.restore_from_cache(
            target,
            output_hash,
            cache_dir,
            checkout_mode=mode,
            state_dir=tmp_path / ".pivot",
            before_swap=refuse,
        )

    assert not target.is_symlink()
    assert sorted(p.name for p in target.iterdir()) == ["result.txt"]
    assert (target / "result.txt").read_text() == "local edit"
    _helper_assert_no_temp_dirs(target.parent)


def test_refused_directory_that_cannot_go_back_is_kept_under_a_name_no_restore_removes(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """When a new directory with a file in it took the path while the old one was checked, the
    refused old one cannot go back: it is renamed to `<name>.pivot-kept-<hex>` beside it, never
    left under the backup name the next restore of the path removes, and a warning names it."""
    target, cache_dir, output_hash = _helper_local_directory(tmp_path, cache.CheckoutMode.COPY)

    def refuse_after_a_writer_took_the_path(_entry: pathlib.Path) -> None:
        target.mkdir()
        (target / "new.txt").write_text("written meanwhile")
        raise exceptions.OutputOwnershipError("refused")

    with (
        caplog.at_level(logging.WARNING, logger="pivot.storage.cache"),
        pytest.raises(exceptions.OutputOwnershipError, match="refused"),
    ):
        cache.restore_from_cache(
            target,
            output_hash,
            cache_dir,
            checkout_mode=cache.CheckoutMode.COPY,
            state_dir=tmp_path / ".pivot",
            before_swap=refuse_after_a_writer_took_the_path,
        )

    assert (target / "new.txt").read_text() == "written meanwhile"
    (kept,) = target.parent.glob("out.pivot-kept-*")
    assert (kept / "result.txt").read_text() == "local edit"
    assert str(kept) in caplog.text
    _helper_assert_no_temp_dirs(target.parent)


def test_directory_restore_calls_no_check_when_nothing_is_at_its_path(
    tmp_path: pathlib.Path,
) -> None:
    """A restore to an empty path removes nothing, so ``before_swap`` is not called."""
    target, cache_dir, output_hash = _helper_local_directory(tmp_path, cache.CheckoutMode.COPY)
    cache.remove_output(target)

    def unexpected(entry: pathlib.Path) -> None:
        raise AssertionError(f"checked {entry}, but nothing was at the path")

    assert cache.restore_from_cache(
        target,
        output_hash,
        cache_dir,
        checkout_mode=cache.CheckoutMode.COPY,
        state_dir=tmp_path / ".pivot",
        before_swap=unexpected,
    )
    assert (target / "result.txt").read_text() == "cached"


def test_file_restore_checks_a_file_in_place_and_a_directory_moved_aside(
    tmp_path: pathlib.Path,
) -> None:
    """A file that replaces a file is checked at its path, just before the atomic rename; a
    directory at a file output's path is renamed aside first, and put back when refused."""
    source = tmp_path / "source.txt"
    source.write_text("cached")
    cache_dir = tmp_path / "cache"
    output_hash = cache.save_to_cache(source, cache_dir, checkout_mode=cache.CheckoutMode.COPY)
    target = tmp_path / "data" / "out.txt"
    target.parent.mkdir()
    target.write_text("local edit")
    seen = list[pathlib.Path]()

    assert cache.restore_from_cache(
        target,
        output_hash,
        cache_dir,
        checkout_mode=cache.CheckoutMode.COPY,
        state_dir=tmp_path / ".pivot",
        before_swap=seen.append,
    )
    assert seen == [target]
    assert target.read_text() == "cached"

    cache.remove_output(target)
    target.mkdir()
    (target / "inner.txt").write_text("user bytes")

    def refuse(entry: pathlib.Path) -> None:
        assert entry != target
        assert (entry / "inner.txt").read_text() == "user bytes"
        raise exceptions.OutputOwnershipError("refused")

    with pytest.raises(exceptions.OutputOwnershipError, match="refused"):
        cache.restore_from_cache(
            target,
            output_hash,
            cache_dir,
            checkout_mode=cache.CheckoutMode.COPY,
            state_dir=tmp_path / ".pivot",
            before_swap=refuse,
        )
    assert (target / "inner.txt").read_text() == "user bytes"
    _helper_assert_no_temp_dirs(target.parent)


def test_a_siblings_sweep_never_removes_a_backup_under_its_check(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two outputs side by side, untouched for two hours. A user's tracked file lands in one's
    `sub/`, which leaves that output's own mtime old. While its restore checks it, renamed aside,
    a sibling restore starts and sweeps the parent: the sweep removes no backup, so the check sees
    the file and refuses, and the file is kept."""
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    data = tmp_path / "data"
    cache_dir = tmp_path / "cache"
    hashes = dict[str, HashInfo]()
    for name in ("one", "two"):
        out = data / name
        (out / "sub").mkdir(parents=True)
        (out / "sub" / "g.txt").write_text(name)
        hashes[name] = cache.save_to_cache(out, cache_dir, checkout_mode=cache.CheckoutMode.COPY)
        (out / "sub" / "g.txt").write_text("local edit")
    one = data / "one"
    (one / "sub" / "u.txt").write_text("user bytes")
    (one / "sub" / "u.txt.pvt").write_text("path: u.txt\nhash: abcdef0000000002\nsize: 10\n")
    two_hours_ago = time.time() - 7200
    for name in ("one", "two"):
        os.utime(data / name, (two_hours_ago, two_hours_ago))
    target = ownership.ForcedRestore(
        replacement=ownership.stage_output(one, "b/one"),
        restored=hashes["one"],
        claims=None,
        published=cache.Published(cache_dir),
        view=disk.DISK,
    )

    def sibling_sweeps_then_check(entry: pathlib.Path) -> None:
        cache._cleanup_stale_restore_temps(data)
        refusal = ownership.swap_refusal(tmp_path, target, entry)
        if refusal is not None:
            raise refusal

    with pytest.raises(exceptions.OutputOwnershipError, match="u.txt.pvt"):
        cache.restore_from_cache(
            one,
            hashes["one"],
            cache_dir,
            checkout_mode=cache.CheckoutMode.COPY,
            state_dir=tmp_path / ".pivot",
            before_swap=sibling_sweeps_then_check,
        )

    assert (one / "sub" / "u.txt").read_text() == "user bytes"
    assert (one / "sub" / "u.txt.pvt").is_file()
    _helper_assert_no_temp_dirs(data)


def test_file_restore_checks_a_directory_made_after_its_check(tmp_path: pathlib.Path) -> None:
    """A file target is checked in place. When a directory holding a user's sidecar takes its
    path before the rename, that directory is renamed aside and checked as well, never removed
    unchecked; refused, it stays at the path."""
    source = tmp_path / "source.txt"
    source.write_text("cached")
    cache_dir = tmp_path / "cache"
    output_hash = cache.save_to_cache(source, cache_dir, checkout_mode=cache.CheckoutMode.COPY)
    target = tmp_path / "data" / "out.txt"
    target.parent.mkdir()
    target.write_text("local edit")
    seen = list[pathlib.Path]()

    def check(entry: pathlib.Path) -> None:
        seen.append(entry)
        if entry == target:
            # The check in place passes; then a writer makes a directory at the path
            target.unlink()
            target.mkdir()
            (target / "u.txt.pvt").write_text("user sidecar")
            return
        if (entry / "u.txt.pvt").exists():
            raise exceptions.OutputOwnershipError("refused")

    with pytest.raises(exceptions.OutputOwnershipError, match="refused"):
        cache.restore_from_cache(
            target,
            output_hash,
            cache_dir,
            checkout_mode=cache.CheckoutMode.COPY,
            state_dir=tmp_path / ".pivot",
            before_swap=check,
        )

    assert seen[0] == target
    assert seen[1] != target
    assert (target / "u.txt.pvt").read_text() == "user sidecar"
    _helper_assert_no_temp_dirs(target.parent)


def test_restore_directory_validates_all_entries_before_writing(
    tmp_path: pathlib.Path,
) -> None:
    """All listing entries are validated before any files are written."""
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True)
    target = tmp_path / "mydir"

    # Create a real cached file for the first entry
    first_file = tmp_path / "first.txt"
    first_file.write_text("first")
    first_hash, _ = cache.hash_file(first_file)
    cache_path = cache.get_cache_path(cache_dir, first_hash)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    first_file.rename(cache_path)

    # Create a listing with a cached first entry and missing second entry.
    members = listing.DirListing(
        files=[
            {"relpath": "first.txt", "hash": first_hash, "size": 5, "isexec": False},
            {
                "relpath": "second.txt",
                "hash": "deadbeef12345678",
                "size": 6,
                "isexec": False,
            },
        ],
        empty_dirs=[],
    )
    partial_hash = listing.record_of(members, listing.encode(members))

    result = cache.restore_from_cache(
        target,
        partial_hash,
        cache_dir,
        checkout_mode=cache.CheckoutMode.COPY,
        members=members,
    )

    assert result is False
    # No files should have been written (validation happens before any writes)
    assert not target.exists()


def test_cleanup_removes_old_temps(tmp_path: pathlib.Path) -> None:
    """Temps older than max age are cleaned."""
    # Create an old temp directory
    old_temp = tmp_path / f"{cache._RESTORE_TEMP_PREFIX}old_test"
    old_temp.mkdir()
    (old_temp / "file.txt").write_text("old")

    # Set mtime to 2 hours ago
    old_mtime = time.time() - 7200
    os.utime(old_temp, (old_mtime, old_mtime))

    cache._cleanup_stale_restore_temps(tmp_path)

    assert not old_temp.exists()


def test_cleanup_removes_stale_prefixed_file(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stale file staged for restore is cleaned up like a stale directory."""
    stale_file = tmp_path / f"{cache._RESTORE_TEMP_PREFIX}old.file"
    stale_file.write_text("orphan")
    monkeypatch.setattr(cache, "_RESTORE_TEMP_MAX_AGE", -1)

    cache._cleanup_stale_restore_temps(tmp_path)

    assert not stale_file.exists()


def _crash_save_after_staging(path: pathlib.Path, cache_dir: pathlib.Path) -> None:
    """Exit after save staged its workspace replacement, before its atomic rename."""

    def _replace_and_crash(self: pathlib.Path, destination: pathlib.Path) -> pathlib.Path:
        os._exit(73)

    pathlib.Path.replace = _replace_and_crash  # pyright: ignore[reportAttributeAccessIssue]
    _ = cache.save_to_cache(path, cache_dir, checkout_mode=cache.CheckoutMode.COPY)


def test_save_file_cleans_staging_left_by_killed_save(tmp_path: pathlib.Path) -> None:
    """A later save clears the deterministic file staging path an interrupted save left."""
    target = tmp_path / "data" / "out.txt"
    target.parent.mkdir(parents=True)
    target.write_text("stage output\n")
    cache_dir = tmp_path / "cache"
    _ = cache.save_to_cache(target, cache_dir, checkout_mode=cache.CheckoutMode.COPY)
    target.unlink()
    target.write_text("stage output\n")

    process = multiprocessing.get_context("spawn").Process(
        target=_crash_save_after_staging, args=(target, cache_dir)
    )
    process.start()
    process.join(timeout=60)

    staging_path = target.parent / (
        f"{cache._RESTORE_TEMP_PREFIX}{cache._restore_target_token(target)}.file"
    )
    assert process.exitcode == 73
    assert staging_path.exists()

    _ = cache.save_to_cache(target, cache_dir, checkout_mode=cache.CheckoutMode.COPY)

    assert not staging_path.exists()
    assert target.read_text() == "stage output\n"


def test_save_directory_uses_target_tagged_staging_paths(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Directory saves use deterministic staging names for each workspace file."""
    target = tmp_path / "data" / "out"
    target.mkdir(parents=True)
    (target / "root.txt").write_text("root")
    (target / "sub").mkdir()
    (target / "sub" / "nested.txt").write_text("nested")
    staging_paths = list[pathlib.Path | None]()
    original_checkout = cache._checkout_with_fallback

    def _record_staging(
        path: pathlib.Path,
        cache_path: pathlib.Path,
        checkout_modes: list[cache.CheckoutMode],
        *,
        executable: bool = False,
        staging_path: pathlib.Path | None = None,
        keep_existing_copy: bool = False,
    ) -> None:
        staging_paths.append(staging_path)
        original_checkout(
            path,
            cache_path,
            checkout_modes,
            executable=executable,
            staging_path=staging_path,
            keep_existing_copy=keep_existing_copy,
        )

    monkeypatch.setattr(cache, "_checkout_with_fallback", _record_staging)

    _ = cache.save_to_cache(target, tmp_path / "cache", checkout_mode=cache.CheckoutMode.COPY)

    workspace_files = [target / "root.txt", target / "sub" / "nested.txt"]
    assert staging_paths == [
        path.parent / f"{cache._RESTORE_TEMP_PREFIX}{cache._restore_target_token(path)}.file"
        for path in workspace_files
    ]


def _save_file_while_restore_lock_is_held(
    path: pathlib.Path,
    cache_dir: pathlib.Path,
    state_dir: pathlib.Path,
    result_queue: multiprocessing.Queue[str],
) -> None:
    """Save one workspace file under the target's restore lock."""
    _ = cache.save_to_cache(
        path,
        cache_dir,
        checkout_mode=cache.CheckoutMode.COPY,
        state_dir=state_dir,
    )
    result_queue.put("saved")


def test_save_waits_for_target_restore_lock(tmp_path: pathlib.Path) -> None:
    """A save cannot clear a checkout's staging file while that checkout holds the lock."""
    target = tmp_path / "data" / "out.txt"
    target.parent.mkdir(parents=True)
    target.write_text("stage output\n")
    cache_dir = tmp_path / "cache"
    state_dir = tmp_path / ".pivot"
    results = multiprocessing.get_context("spawn").Queue()
    process = multiprocessing.get_context("spawn").Process(
        target=_save_file_while_restore_lock_is_held,
        args=(target, cache_dir, state_dir, results),
    )

    with cache.restore_lock(target, state_dir):
        process.start()
        with pytest.raises(queue.Empty):
            results.get(timeout=0.5)

    process.join(timeout=10)
    assert process.exitcode == 0
    assert results.get(timeout=1) == "saved"


def test_cleanup_preserves_recent_temps(tmp_path: pathlib.Path) -> None:
    """Recent temps are preserved."""
    # Create a recent temp directory
    recent_temp = tmp_path / f"{cache._RESTORE_TEMP_PREFIX}recent_test"
    recent_temp.mkdir()
    (recent_temp / "file.txt").write_text("recent")
    # mtime is now, which is recent

    cache._cleanup_stale_restore_temps(tmp_path)

    assert recent_temp.exists()
    # Cleanup
    removal.clear_path(recent_temp)


def test_cleanup_skips_symlinks_via_is_dir(tmp_path: pathlib.Path) -> None:
    """is_dir(follow_symlinks=False) skips symlinks safely."""
    # Create a real directory to link to
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    (real_dir / "important.txt").write_text("do not delete")

    # Create a symlink with our temp prefix pointing to it
    symlink = tmp_path / f"{cache._RESTORE_TEMP_PREFIX}symlink_attack"
    symlink.symlink_to(real_dir)

    cache._cleanup_stale_restore_temps(tmp_path)

    # The real directory should still exist
    assert real_dir.exists()
    assert (real_dir / "important.txt").exists()
    # Cleanup
    symlink.unlink()


def test_get_lock_path_lives_under_state_dir_locks(tmp_path: pathlib.Path) -> None:
    """Lock files are created under state_dir/locks/, not next to data."""
    state_dir = tmp_path / ".pivot"
    state_dir.mkdir(parents=True)
    target = tmp_path / "data" / "mydir"

    result = cache._get_lock_path(target, state_dir)

    assert result.parent == state_dir / "locks"
    assert result.name.startswith(cache._RESTORE_LOCK_PREFIX)


def test_get_lock_path_uses_hash_of_resolved_path(tmp_path: pathlib.Path) -> None:
    """Lock filename is a hash so any target path length is safe."""
    state_dir = tmp_path / ".pivot"
    state_dir.mkdir(parents=True)
    target = tmp_path / ("a" * 300)

    result = cache._get_lock_path(target, state_dir)

    assert len(result.name) <= 255, "Lock filename must fit filesystem limit"
    hash_portion = result.name[len(cache._RESTORE_LOCK_PREFIX) :]
    assert len(hash_portion) == 32
    assert all(c in "0123456789abcdef" for c in hash_portion)


def test_get_lock_path_is_stable_when_target_becomes_symlink(tmp_path: pathlib.Path) -> None:
    """The lock identifies the workspace path, not the cache target it currently points to."""
    state_dir = tmp_path / ".pivot"
    target = tmp_path / "data" / "output.txt"
    target.parent.mkdir(parents=True)
    before = cache._get_lock_path(target, state_dir)

    cache_target = tmp_path / "cache" / "output.txt"
    cache_target.parent.mkdir()
    cache_target.write_text("cached")
    target.symlink_to(cache_target)

    assert cache._get_lock_path(target, state_dir) == before


def test_directory_restore_keeps_lock_file(tmp_path: pathlib.Path) -> None:
    """A waiting restorer must continue to contend on the same lock inode."""
    target = tmp_path / "data" / "out"
    target.mkdir(parents=True)
    (target / "result.txt").write_text("content")
    cache_dir = tmp_path / "cache"
    state_dir = tmp_path / ".pivot"
    output_hash = cache.save_to_cache(target, cache_dir, checkout_mode=cache.CheckoutMode.COPY)

    assert cache.restore_from_cache(
        target,
        output_hash,
        cache_dir,
        checkout_mode=cache.CheckoutMode.COPY,
        state_dir=state_dir,
    )
    assert cache._get_lock_path(target, state_dir).exists()


def test_get_lock_path_different_targets_different_locks(tmp_path: pathlib.Path) -> None:
    """Different target paths produce different lock files."""
    state_dir = tmp_path / ".pivot"
    state_dir.mkdir(parents=True)

    lock_a = cache._get_lock_path(tmp_path / "dir_a", state_dir)
    lock_b = cache._get_lock_path(tmp_path / "dir_b", state_dir)

    assert lock_a != lock_b


def _restore_worker(
    test_dir: pathlib.Path,
    output_hash: DirHash,
    cache_dir: pathlib.Path,
    state_dir: pathlib.Path,
    result_queue: multiprocessing.Queue[tuple[str, str | bool]],
) -> None:
    """Worker function for concurrent restore test (must be module-level for pickling)."""
    try:
        result = cache.restore_from_cache(
            test_dir,
            output_hash,
            cache_dir,
            checkout_mode=cache.CheckoutMode.HARDLINK,
            state_dir=state_dir,
        )
        result_queue.put(("success", result))
    except Exception as e:
        result_queue.put(("error", str(e)))


def test_concurrent_restore_uses_locking(
    tmp_path: pathlib.Path,
    mp_manager: SyncManager,
) -> None:
    """Concurrent restores to same path are serialized by lock."""
    test_dir = tmp_path / "mydir"
    test_dir.mkdir()
    (test_dir / "file.txt").write_text("content")
    cache_dir = tmp_path / "cache"

    output_hash = cache.save_to_cache(
        test_dir, cache_dir, checkout_mode=cache.CheckoutMode.HARDLINK
    )
    cache.remove_output(test_dir)

    # Use Manager().Queue() for cross-process communication (cast via object for type safety)
    result_queue = cast(
        "multiprocessing.Queue[tuple[str, str | bool]]",
        cast("object", mp_manager.Queue()),
    )
    state_dir = tmp_path / ".pivot"
    ctx = multiprocessing.get_context("spawn")
    p1 = ctx.Process(
        target=_restore_worker, args=(test_dir, output_hash, cache_dir, state_dir, result_queue)
    )
    p2 = ctx.Process(
        target=_restore_worker, args=(test_dir, output_hash, cache_dir, state_dir, result_queue)
    )
    p1.start()
    p2.start()
    p1.join()
    p2.join()

    # Both should succeed (second waits for first due to lock)
    results = [result_queue.get(timeout=60), result_queue.get(timeout=60)]
    assert all(r[0] == "success" for r in results), f"Got errors: {results}"
    assert (test_dir / "file.txt").read_text() == "content"


_SHARED_PARENT_FILES = 6
_SHARED_PARENT_DIRS = 4
_FILES_PER_DIR = 10


def _helper_cache_shared_parent_outputs(root: pathlib.Path) -> dict[str, HashInfo]:
    """Cache file and directory outputs that all live in one parent directory."""
    cache_dir = root / "cache"
    parent = root / "data" / "shared"
    parent.mkdir(parents=True)
    hashes = dict[str, HashInfo]()
    for i in range(_SHARED_PARENT_FILES):
        path = parent / f"file{i}.txt"
        path.write_text(f"file {i}\n")
        hashes[str(path)] = cache.save_to_cache(
            path, cache_dir, checkout_mode=cache.CheckoutMode.COPY
        )
    for i in range(_SHARED_PARENT_DIRS):
        path = parent / f"dir{i}"
        (path / "sub").mkdir(parents=True)
        for j in range(_FILES_PER_DIR):
            (path / "sub" / f"f{j}.txt").write_text(f"dir {i} file {j}\n")
        hashes[str(path)] = cache.save_to_cache(
            path, cache_dir, checkout_mode=cache.CheckoutMode.COPY
        )
    return hashes


def _helper_assert_shared_parent_outputs(parent: pathlib.Path) -> None:
    for i in range(_SHARED_PARENT_FILES):
        assert (parent / f"file{i}.txt").read_text() == f"file {i}\n"
    for i in range(_SHARED_PARENT_DIRS):
        sub = parent / f"dir{i}" / "sub"
        assert sorted(p.name for p in sub.iterdir()) == sorted(
            f"f{j}.txt" for j in range(_FILES_PER_DIR)
        )
        for j in range(_FILES_PER_DIR):
            assert (sub / f"f{j}.txt").read_text() == f"dir {i} file {j}\n"
    _helper_assert_no_temp_dirs(parent)


def _helper_restore_all_at_barrier(
    hashes: dict[str, HashInfo],
    cache_dir: pathlib.Path,
    state_dir: pathlib.Path,
    checkout_modes: list[cache.CheckoutMode],
    barrier: Barrier,
) -> list[str]:
    """Restore every output from 8 threads at once; return one line per failed restore."""
    barrier.wait()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures = [
            pool.submit(
                cache.restore_from_cache,
                pathlib.Path(path),
                output_hash,
                cache_dir,
                checkout_modes=checkout_modes,
                state_dir=state_dir,
            )
            for path, output_hash in hashes.items()
        ]
    failures = list[str]()
    for future in futures:
        exc = future.exception()
        if exc is not None:
            failures.append(f"{type(exc).__name__}: {exc}")
        elif future.result() is not True:
            failures.append("restore_from_cache returned False")
    return failures


@pytest.mark.parametrize(
    "checkout_modes",
    [
        pytest.param([cache.CheckoutMode.COPY], id="copy"),
        pytest.param(cache.DEFAULT_CHECKOUT_MODE_ORDER, id="default-order"),
        pytest.param([cache.CheckoutMode.SYMLINK], id="symlink"),
    ],
)
def test_concurrent_restores_into_shared_parent(
    tmp_path: pathlib.Path, checkout_modes: list[cache.CheckoutMode]
) -> None:
    """Processes restoring the same outputs into one parent directory all succeed (#461)."""
    hashes = _helper_cache_shared_parent_outputs(tmp_path)
    cache_dir = tmp_path / "cache"
    state_dir = tmp_path / ".pivot"
    parent = tmp_path / "data" / "shared"
    n_procs = 4
    ctx = multiprocessing.get_context("spawn")
    failures = list[str]()
    with ctx.Manager() as manager, ctx.Pool(n_procs) as pool:
        barrier = manager.Barrier(n_procs, timeout=60)
        for _ in range(5):
            for path in hashes:
                cache.remove_output(pathlib.Path(path))
            results = pool.starmap(
                _helper_restore_all_at_barrier,
                [(hashes, cache_dir, state_dir, checkout_modes, barrier)] * n_procs,
            )
            failures.extend(f for result in results for f in result)
            _helper_assert_shared_parent_outputs(parent)

    assert failures == []


def _helper_restore_repeatedly_at_barrier(
    path: pathlib.Path,
    output_hash: HashInfo,
    cache_dir: pathlib.Path,
    state_dir: pathlib.Path,
    times: int,
    barrier: Barrier,
) -> list[str]:
    barrier.wait()
    failures = list[str]()
    for _ in range(times):
        try:
            restored = cache.restore_from_cache(
                path,
                output_hash,
                cache_dir,
                checkout_mode=cache.CheckoutMode.COPY,
                state_dir=state_dir,
            )
        except OSError as e:
            failures.append(f"{type(e).__name__}: {e}")
        else:
            if not restored:
                failures.append("restore_from_cache returned False")
    return failures


def test_concurrent_repeated_restores_of_one_directory(tmp_path: pathlib.Path) -> None:
    """The per-path restore lock excludes every concurrent restorer, not just the first (#461).

    Deleting the lock file on release lets a third process lock a fresh file while a
    waiter still holds the old one; both then swap the directory at once.
    """
    target = tmp_path / "data" / "out"
    target.mkdir(parents=True)
    for j in range(5):
        (target / f"f{j}.txt").write_text(f"{j}\n")
    cache_dir = tmp_path / "cache"
    output_hash = cache.save_to_cache(target, cache_dir, checkout_mode=cache.CheckoutMode.COPY)
    n_procs = 8
    ctx = multiprocessing.get_context("spawn")
    with ctx.Manager() as manager, ctx.Pool(n_procs) as pool:
        barrier = manager.Barrier(n_procs, timeout=60)
        results = pool.starmap(
            _helper_restore_repeatedly_at_barrier,
            [(target, output_hash, cache_dir, tmp_path / ".pivot", 40, barrier)] * n_procs,
        )

    assert [f for result in results for f in result] == []
    assert sorted(p.name for p in target.iterdir()) == [f"f{j}.txt" for j in range(5)]
    _helper_assert_no_temp_dirs(target.parent)


def _helper_commit_same_new_outputs_at_barrier(
    root: pathlib.Path,
    worker: int,
    kind: str,
    mode: cache.CheckoutMode,
    rounds: int,
    barrier: Barrier,
) -> list[str]:
    """Each round, write an output every worker writes byte for byte, none of it cached yet,
    then commit it as a stage does; return one line per failed commit."""
    cache_dir = root / "cache"
    failures = list[str]()
    for r in range(rounds):
        content = f"round {r}\n"
        out = root / f"worker{worker}" / f"out{r}"
        output_hash: FileHash | listing.HashedDirectory
        if kind == "file":
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(content)
            output_hash = FileHash(hash=cache.hash_file(out)[0], isexec=False)
        else:
            (out / "sub").mkdir(parents=True)
            (out / "sub" / "tool").write_text(content)
            executable = kind == "dir-mixed-exec" and worker % 2 == 0
            (out / "sub" / "tool").chmod(0o755 if executable else 0o644)
            output_hash = cache.hash_directory(out, view=disk.DISK, published=None)
        barrier.wait()
        try:
            cache.store_hashed_output(
                out,
                output_hash,
                cache_dir,
                [mode, cache.CheckoutMode.COPY],
                state_dir=root / ".pivot",
            )
        except OSError as e:
            failures.append(f"round {r}: {type(e).__name__}: {e}")
    return failures


@pytest.mark.parametrize(
    ("kind", "mode"),
    [
        pytest.param("file", cache.CheckoutMode.HARDLINK, id="file-hardlink"),
        pytest.param("dir-mixed-exec", cache.CheckoutMode.HARDLINK, id="dir-hardlink-mixed-exec"),
        pytest.param("dir", cache.CheckoutMode.SYMLINK, id="dir-symlink"),
    ],
)
def test_concurrent_commits_of_the_same_new_output(
    tmp_path: pathlib.Path, kind: str, mode: cache.CheckoutMode
) -> None:
    """Parallel stages whose outputs hold the same new bytes all commit them.

    Each finds no cache object and publishes one. A writer that renamed its copy over an
    object another had just published took that object's last name while the other was
    hardlinking it, and link() failed with ENOENT; two writers copying one directory tree to
    its cache name collided with EEXIST.
    """
    n_procs = 8
    rounds = 50
    ctx = multiprocessing.get_context("spawn")
    with ctx.Manager() as manager, ctx.Pool(n_procs) as pool:
        barrier = manager.Barrier(n_procs, timeout=60)
        results = pool.starmap(
            _helper_commit_same_new_outputs_at_barrier,
            [(tmp_path, worker, kind, mode, rounds, barrier) for worker in range(n_procs)],
        )

    assert [f for result in results for f in result] == []
    for worker in range(n_procs):
        for r in range(rounds):
            out = tmp_path / f"worker{worker}" / f"out{r}"
            read = out if kind == "file" else out / "sub" / "tool"
            assert read.read_text() == f"round {r}\n"
            executable = kind == "dir-mixed-exec" and worker % 2 == 0
            assert os.access(read, os.X_OK) is executable, f"worker {worker} round {r}"


def _helper_crash_after_backup_rename(
    path: pathlib.Path,
    output_hash: HashInfo,
    cache_dir: pathlib.Path,
    state_dir: pathlib.Path,
) -> None:
    """Simulate a kill after the original output moves to the backup location."""
    original_rename = pathlib.Path.rename

    def _rename_and_crash(source: pathlib.Path, target: pathlib.Path) -> pathlib.Path:
        result = original_rename(source, target)
        if source == path and target.name.startswith(cache._BACKUP_TEMP_PREFIX):
            os._exit(73)
        return result

    pathlib.Path.rename = _rename_and_crash  # pyright: ignore[reportAttributeAccessIssue]
    _ = cache.restore_from_cache(
        path,
        output_hash,
        cache_dir,
        checkout_mode=cache.CheckoutMode.COPY,
        state_dir=state_dir,
    )


def test_directory_restore_recovers_fresh_crash_orphans(tmp_path: pathlib.Path) -> None:
    """The next restore removes its fresh temp and backup dirs after a process crash (#228)."""
    target = tmp_path / "data" / "out"
    target.mkdir(parents=True)
    (target / "result.txt").write_text("cached content")
    cache_dir = tmp_path / "cache"
    state_dir = tmp_path / ".pivot"
    output_hash = cache.save_to_cache(target, cache_dir, checkout_mode=cache.CheckoutMode.COPY)
    (target / "result.txt").write_text("old workspace content")

    ctx = multiprocessing.get_context("spawn")
    process = ctx.Process(
        target=_helper_crash_after_backup_rename,
        args=(target, output_hash, cache_dir, state_dir),
    )
    process.start()
    process.join(timeout=60)

    assert process.exitcode == 73
    assert not target.exists()

    assert cache.restore_from_cache(
        target,
        output_hash,
        cache_dir,
        checkout_mode=cache.CheckoutMode.COPY,
        state_dir=state_dir,
    )

    assert (target / "result.txt").read_text() == "cached content"
    _helper_assert_no_temp_dirs(target.parent)


def test_directory_restore_keeps_a_fresh_backup_that_gained_a_tracked_file(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The next directory restore leaves a killed restore's backup when its swap check finds a
    user file and sidecar in it, names the sidecar in a warning, and restores its new output."""
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    target = tmp_path / "data" / "out"
    target.mkdir(parents=True)
    (target / "cached.txt").write_text("cached content")
    cache_dir = tmp_path / "cache"
    state_dir = tmp_path / ".pivot"
    output_hash = cache.save_to_cache(target, cache_dir, checkout_mode=cache.CheckoutMode.COPY)
    (target / "cached.txt").write_text("old workspace content")

    ctx = multiprocessing.get_context("spawn")
    process = ctx.Process(
        target=_helper_crash_after_backup_rename,
        args=(target, output_hash, cache_dir, state_dir),
    )
    process.start()
    process.join(timeout=60)
    assert process.exitcode == 73

    (backup,) = target.parent.glob(f"{cache._BACKUP_TEMP_PREFIX}*")
    user_file = backup / "user.txt"
    user_file.write_text("user bytes")
    track.write_pvt_file(
        track.get_pvt_path(user_file),
        track.PvtData(path="user.txt", hash="0123456789abcdef", size=10),
    )
    forced = ownership.ForcedRestore(
        replacement=ownership.stage_output(target, "stage/out"),
        restored=output_hash,
        claims=None,
        published=cache.Published(cache_dir),
        view=disk.DISK,
    )

    def check(entry: pathlib.Path) -> None:
        refusal = ownership.swap_refusal(tmp_path, forced, entry)
        if refusal is not None:
            raise refusal

    with caplog.at_level(logging.WARNING, logger="pivot.storage.cache"):
        assert cache.restore_from_cache(
            target,
            output_hash,
            cache_dir,
            checkout_mode=cache.CheckoutMode.COPY,
            state_dir=state_dir,
            before_swap=check,
        )

    assert (backup / "user.txt").read_text() == "user bytes"
    assert track.get_pvt_path(backup / "user.txt").is_file()
    assert "user.txt.pvt" in caplog.text
    assert (target / "cached.txt").read_text() == "cached content"


# === Remove Output Tests ===


def test_remove_output_file(tmp_path: pathlib.Path) -> None:
    """remove_output deletes regular file."""
    test_file = tmp_path / "file.txt"
    test_file.write_text("content")

    cache.remove_output(test_file)

    assert not test_file.exists()


def test_remove_output_directory(tmp_path: pathlib.Path) -> None:
    """remove_output deletes directory recursively."""
    test_dir = tmp_path / "mydir"
    test_dir.mkdir()
    (test_dir / "file.txt").write_text("content")

    cache.remove_output(test_dir)

    assert not test_dir.exists()


def test_remove_output_symlink(tmp_path: pathlib.Path) -> None:
    """remove_output removes symlink without following."""
    target = tmp_path / "target.txt"
    target.write_text("content")
    link = tmp_path / "link.txt"
    link.symlink_to(target)

    cache.remove_output(link)

    assert not link.exists()
    assert target.exists()


def test_remove_output_missing_ok(tmp_path: pathlib.Path) -> None:
    """remove_output does nothing if path doesn't exist."""
    missing = tmp_path / "missing.txt"

    cache.remove_output(missing)


def _helper_checks_nothing(path: pathlib.Path) -> None:
    """A removal's check that refuses nothing."""
    del path


def test_a_foreseen_removal_names_its_backup_as_the_run_does_after_the_removals_before(
    tmp_path: pathlib.Path, mocker: MockerFixture
) -> None:
    """The output ``via/out`` is reached through the symlink ``via``, which the run removes
    before it removes the output. The prediction looks for a killed removal's backup under the
    name the run's removal looks for once ``via`` is gone (the restore token of ``via/out``
    with that directory resolved then), not under the name ``via``'s old target gives. No
    outcome tells the two apart: past a removed link nothing stands beside the output, under
    either name, so only the name looked for shows it."""
    real = tmp_path / "real"
    real.mkdir()
    via = tmp_path / "via"
    via.symlink_to(real, target_is_directory=True)
    output = via / "out"
    state_dir = tmp_path / ".pivot"
    view = workspace.Foreseen.empty()
    view.remove([via])
    backups = mocker.spy(cache, "_locked_backup_path")

    foreseen = cache.remove_output_problem(
        output,
        _helper_checks_nothing,
        cache.ForeseenRestores({}, view, state_dir),
        [],
        state_dir=state_dir,
    )
    cache.remove_output_checked(output, _helper_checks_nothing, state_dir)
    via.unlink()
    cache.remove_output_checked(output, _helper_checks_nothing, state_dir)

    predicted, before_removal, after_removal = backups.spy_return_list
    assert (foreseen, predicted) == (None, after_removal)
    assert before_removal != after_removal, "the link's removal renames the backup"


def test_remove_output_readonly_file(tmp_path: pathlib.Path) -> None:
    """remove_output deletes read-only file (as in hardlinked cache).

    When outputs are hardlinked to the cache, they become read-only (0o444).
    remove_output must be able to delete these files so stages can re-run.
    """
    test_file = tmp_path / "readonly.txt"
    test_file.write_text("content")
    os.chmod(test_file, 0o444)

    cache.remove_output(test_file)

    assert not test_file.exists()


def test_remove_output_readonly_directory(tmp_path: pathlib.Path) -> None:
    """remove_output deletes directory containing read-only files.

    Directory outputs with HARDLINK mode have individual files hardlinked
    to read-only cache. remove_output must handle this recursively.
    """
    test_dir = tmp_path / "readonly_dir"
    test_dir.mkdir()
    (test_dir / "file1.txt").write_text("content1")
    (test_dir / "file2.txt").write_text("content2")

    # Make all files read-only (simulating hardlinks to cache)
    os.chmod(test_dir / "file1.txt", 0o444)
    os.chmod(test_dir / "file2.txt", 0o444)

    cache.remove_output(test_dir)

    assert not test_dir.exists()


def test_remove_output_readonly_nested_directory(tmp_path: pathlib.Path) -> None:
    """remove_output handles nested directories with read-only files.

    Tests the scenario from the user bug report where outputs were in
    nested directories like plots/bar_chart_weighted_scores/headline.png.
    """
    test_dir = tmp_path / "plots"
    nested_dir = test_dir / "bar_chart_weighted_scores"
    nested_dir.mkdir(parents=True)
    (nested_dir / "headline.png").write_bytes(b"PNG")
    (nested_dir / "other.png").write_bytes(b"PNG")

    # Make all files read-only
    os.chmod(nested_dir / "headline.png", 0o444)
    os.chmod(nested_dir / "other.png", 0o444)

    cache.remove_output(test_dir)

    assert not test_dir.exists()


@pytest.mark.parametrize("mode", [cache.CheckoutMode.COPY, cache.CheckoutMode.HARDLINK])
def test_save_directory_with_read_only_subdirectory(
    tmp_path: pathlib.Path, mode: cache.CheckoutMode
) -> None:
    """A directory output holding a read-only subdirectory saves and checks out.

    File checkouts stage a temp file beside the target; the stage must not fail on a
    parent the stage's own code made read-only.
    """
    out = tmp_path / "out"
    (out / "sub").mkdir(parents=True)
    (out / "sub" / "f.txt").write_text("content\n")
    (out / "top.txt").write_text("top\n")
    os.chmod(out / "sub", 0o555)
    try:
        output_hash = cache.save_to_cache(out, tmp_path / "cache", checkout_mode=mode)

        assert is_dir_hash(output_hash)
        assert (out / "sub" / "f.txt").read_text() == "content\n"
        _helper_assert_no_temp_dirs(out / "sub")
    finally:
        os.chmod(out / "sub", 0o755)


def test_remove_output_hardlinked_file_preserves_cache_permissions(tmp_path: pathlib.Path) -> None:
    """Removing hardlinked output file does not corrupt cache permissions.

    When outputs are hardlinked to the cache, they share the same inode.
    chmod on the output would also change the cache file's permissions.
    This test verifies that remove_output does not chmod the file.
    """
    # Create cache file (read-only)
    cache_dir = tmp_path / "cache"
    cache_file = cache_dir / "ab" / "content_hash"
    cache_file.parent.mkdir(parents=True)
    cache_file.write_text("cached content")
    os.chmod(cache_file, 0o444)

    # Create output as hardlink to cache
    output_file = tmp_path / "output.txt"
    os.link(cache_file, output_file)

    # Verify setup
    assert cache_file.stat().st_ino == output_file.stat().st_ino, "Should be hardlinked"
    assert cache_file.stat().st_mode & 0o777 == 0o444

    # Remove output
    cache.remove_output(output_file)

    # Cache should still exist and be read-only
    assert not output_file.exists()
    assert cache_file.exists()
    assert cache_file.stat().st_mode & 0o777 == 0o444, "Cache should remain read-only"


def test_remove_output_hardlinked_directory_preserves_cache_permissions(
    tmp_path: pathlib.Path,
) -> None:
    """Removing directory with hardlinked files does not corrupt cache permissions.

    When directory outputs are cached with HARDLINK mode, individual files are
    hardlinked to the cache. This test verifies that removing the directory
    does not change permissions on the cached files.
    """
    # Create cache files (read-only)
    cache_dir = tmp_path / "cache"
    cache_file1 = cache_dir / "ab" / "hash1"
    cache_file2 = cache_dir / "cd" / "hash2"
    cache_file1.parent.mkdir(parents=True)
    cache_file2.parent.mkdir(parents=True)
    cache_file1.write_text("content1")
    cache_file2.write_text("content2")
    os.chmod(cache_file1, 0o444)
    os.chmod(cache_file2, 0o444)

    # Create output directory with hardlinked files
    output_dir = tmp_path / "output_dir"
    output_dir.mkdir()
    os.link(cache_file1, output_dir / "file1.txt")
    os.link(cache_file2, output_dir / "file2.txt")

    # Make directory read-only to force onexc handler
    os.chmod(output_dir, 0o555)

    # Verify setup
    assert cache_file1.stat().st_mode & 0o777 == 0o444
    assert cache_file2.stat().st_mode & 0o777 == 0o444

    # Remove output directory
    cache.remove_output(output_dir)

    # Cache files should still exist and be read-only
    assert not output_dir.exists()
    assert cache_file1.exists()
    assert cache_file2.exists()
    assert cache_file1.stat().st_mode & 0o777 == 0o444, "Cache file 1 should remain read-only"
    assert cache_file2.stat().st_mode & 0o777 == 0o444, "Cache file 2 should remain read-only"


# === Protection Tests ===


def test_protect(tmp_path: pathlib.Path) -> None:
    """protect makes file read-only."""
    test_file = tmp_path / "file.txt"
    test_file.write_text("content")

    cache.protect(test_file)

    mode = test_file.stat().st_mode & 0o777
    assert mode == 0o444


def test_unprotect(tmp_path: pathlib.Path) -> None:
    """unprotect restores write permission."""
    test_file = tmp_path / "file.txt"
    test_file.write_text("content")
    cache.protect(test_file)

    cache.unprotect(test_file)

    mode = test_file.stat().st_mode & 0o777
    assert mode & stat.S_IWUSR


# === Checkout Mode Tests ===


def test_checkout_mode_symlink(tmp_path: pathlib.Path) -> None:
    """SYMLINK mode creates symlinks."""
    test_file = tmp_path / "file.txt"
    test_file.write_text("content")
    cache_dir = tmp_path / "cache"

    cache.save_to_cache(test_file, cache_dir, checkout_mode=cache.CheckoutMode.SYMLINK)

    assert test_file.is_symlink()


def test_checkout_mode_hardlink(tmp_path: pathlib.Path) -> None:
    """HARDLINK mode creates hardlinks."""
    test_file = tmp_path / "file.txt"
    test_file.write_text("content")
    cache_dir = tmp_path / "cache"

    output_hash = cache.save_to_cache(
        test_file, cache_dir, checkout_mode=cache.CheckoutMode.HARDLINK
    )
    assert output_hash is not None

    cache_path = cache_dir / output_hash["hash"][:2] / output_hash["hash"][2:]
    assert test_file.stat().st_ino == cache_path.stat().st_ino


def test_checkout_mode_copy(tmp_path: pathlib.Path) -> None:
    """COPY mode creates separate copies."""
    test_file = tmp_path / "file.txt"
    test_file.write_text("content")
    cache_dir = tmp_path / "cache"

    output_hash = cache.save_to_cache(test_file, cache_dir, checkout_mode=cache.CheckoutMode.COPY)
    assert output_hash is not None

    cache_path = cache_dir / output_hash["hash"][:2] / output_hash["hash"][2:]
    assert not test_file.is_symlink()
    assert test_file.stat().st_ino != cache_path.stat().st_ino
    assert test_file.read_text() == "content"


# === Idempotency Tests (BUG-006) ===


def test_save_to_cache_idempotent_file(tmp_path: pathlib.Path) -> None:
    """Second save_to_cache on symlinked file is idempotent."""
    test_file = tmp_path / "file.txt"
    test_file.write_text("content")
    cache_dir = tmp_path / "cache"

    h1 = cache.save_to_cache(test_file, cache_dir, checkout_mode=cache.CheckoutMode.SYMLINK)
    assert test_file.is_symlink()
    h2 = cache.save_to_cache(
        test_file, cache_dir, checkout_mode=cache.CheckoutMode.SYMLINK
    )  # Should NOT raise ELOOP

    assert h1 == h2
    assert test_file.read_text() == "content"


def test_save_to_cache_idempotent_directory(tmp_path: pathlib.Path) -> None:
    """Second save_to_cache on symlinked directory is idempotent."""
    test_dir = tmp_path / "dir"
    test_dir.mkdir()
    (test_dir / "a.txt").write_text("a")
    cache_dir = tmp_path / "cache"

    h1 = cache.save_to_cache(test_dir, cache_dir, checkout_mode=cache.CheckoutMode.SYMLINK)
    assert h1 is not None
    assert test_dir.is_symlink()
    h2 = cache.save_to_cache(
        test_dir, cache_dir, checkout_mode=cache.CheckoutMode.SYMLINK
    )  # Should NOT raise ELOOP
    assert h2 is not None

    assert h1["hash"] == h2["hash"]
    assert (test_dir / "a.txt").read_text() == "a"


def test_checkout_from_cache_idempotent_symlink(tmp_path: pathlib.Path) -> None:
    """_checkout_from_cache skips if already correctly symlinked."""
    test_file = tmp_path / "file.txt"
    test_file.write_text("content")
    cache_dir = tmp_path / "cache"

    output_hash = cache.save_to_cache(test_file, cache_dir)
    assert output_hash is not None
    cache_path = cache.get_cache_path(cache_dir, output_hash["hash"])

    # Call _checkout_from_cache again - should be idempotent
    cache._checkout_from_cache(test_file, cache_path, cache.CheckoutMode.SYMLINK, executable=False)

    assert test_file.is_symlink()
    assert test_file.read_text() == "content"


def test_checkout_from_cache_idempotent_hardlink(tmp_path: pathlib.Path) -> None:
    """_checkout_from_cache skips if already correctly hardlinked."""
    test_file = tmp_path / "file.txt"
    test_file.write_text("content")
    cache_dir = tmp_path / "cache"

    output_hash = cache.save_to_cache(
        test_file, cache_dir, checkout_mode=cache.CheckoutMode.HARDLINK
    )
    assert output_hash is not None
    cache_path = cache.get_cache_path(cache_dir, output_hash["hash"])
    original_inode = test_file.stat().st_ino

    # Call _checkout_from_cache again - should be idempotent
    cache._checkout_from_cache(test_file, cache_path, cache.CheckoutMode.HARDLINK, executable=False)

    assert test_file.stat().st_ino == original_inode


def test_save_to_cache_broken_symlink(tmp_path: pathlib.Path) -> None:
    """Broken symlink triggers re-cache (not idempotent skip)."""
    test_file = tmp_path / "file.txt"
    test_file.write_text("content")
    cache_dir = tmp_path / "cache"

    h1 = cache.save_to_cache(test_file, cache_dir, checkout_mode=cache.CheckoutMode.SYMLINK)
    assert h1 is not None
    cache_path = cache.get_cache_path(cache_dir, h1["hash"])

    # Break the symlink by removing cache entry
    cache_path.unlink()

    # Re-create the original file content
    test_file.unlink()
    test_file.write_text("content")

    # Save again - should re-cache since symlink is broken
    h2 = cache.save_to_cache(test_file, cache_dir, checkout_mode=cache.CheckoutMode.SYMLINK)
    assert h2 is not None
    assert h2["hash"] == h1["hash"]
    assert test_file.is_symlink()
    assert cache_path.exists()


def test_save_to_cache_symlink_wrong_hash(tmp_path: pathlib.Path) -> None:
    """Symlink to wrong cache location triggers re-cache."""
    test_file = tmp_path / "file.txt"
    test_file.write_text("content")
    cache_dir = tmp_path / "cache"

    h1 = cache.save_to_cache(test_file, cache_dir)
    assert h1 is not None

    # Replace with symlink to wrong location (fake hash)
    test_file.unlink()
    wrong_cache = cache_dir / "aa" / "bbccddee11223344"
    wrong_cache.parent.mkdir(parents=True, exist_ok=True)
    wrong_cache.write_text("wrong content")
    test_file.symlink_to(wrong_cache)

    # Create fresh file with original content
    test_file.unlink()
    test_file.write_text("content")

    # Save again - should use correct hash
    h2 = cache.save_to_cache(test_file, cache_dir)
    assert h2 is not None
    assert h2["hash"] == h1["hash"]


def test_get_symlink_cache_hash_extracts_hash(tmp_path: pathlib.Path) -> None:
    """_get_symlink_cache_hash extracts hash from valid symlink."""
    test_file = tmp_path / "file.txt"
    test_file.write_text("content")
    cache_dir = tmp_path / "cache"

    output_hash = cache.save_to_cache(
        test_file, cache_dir, checkout_mode=cache.CheckoutMode.SYMLINK
    )
    assert output_hash is not None

    extracted = cache._get_symlink_cache_hash(test_file, cache_dir)
    assert extracted == output_hash["hash"]


def test_get_symlink_cache_hash_returns_none_for_regular_file(tmp_path: pathlib.Path) -> None:
    """_get_symlink_cache_hash returns None for non-symlink."""
    test_file = tmp_path / "file.txt"
    test_file.write_text("content")
    cache_dir = tmp_path / "cache"

    result = cache._get_symlink_cache_hash(test_file, cache_dir)
    assert result is None


def test_get_symlink_cache_hash_returns_none_for_outside_cache(tmp_path: pathlib.Path) -> None:
    """_get_symlink_cache_hash returns None for symlink outside cache."""
    target = tmp_path / "target.txt"
    target.write_text("content")
    link = tmp_path / "link.txt"
    link.symlink_to(target)
    cache_dir = tmp_path / "cache"

    result = cache._get_symlink_cache_hash(link, cache_dir)
    assert result is None


# === Link Mode Fallback Tests ===


def test_checkout_with_fallback_uses_first_successful_mode(tmp_path: pathlib.Path) -> None:
    """_checkout_with_fallback uses first mode that succeeds."""
    cache_dir = tmp_path / "cache"
    cache_path = cache_dir / "ab" / "cdef0123456789"
    cache_path.parent.mkdir(parents=True)
    cache_path.write_text("content")

    target = tmp_path / "target.txt"

    cache._checkout_with_fallback(
        target, cache_path, [cache.CheckoutMode.HARDLINK, cache.CheckoutMode.COPY], executable=False
    )

    assert target.exists()
    assert not target.is_symlink()
    # Hardlink should share inode with cache
    assert target.stat().st_ino == cache_path.stat().st_ino


def test_checkout_with_fallback_falls_back_on_exdev(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_checkout_with_fallback falls back to next mode on EXDEV error."""
    import errno
    import os

    cache_dir = tmp_path / "cache"
    cache_path = cache_dir / "ab" / "cdef0123456789"
    cache_path.parent.mkdir(parents=True)
    cache_path.write_text("content")

    target = tmp_path / "target.txt"

    # Mock os.link to raise EXDEV
    def mock_link(src: str, dst: str) -> None:
        raise OSError(errno.EXDEV, "Cross-device link")

    monkeypatch.setattr(os, "link", mock_link)

    cache._checkout_with_fallback(
        target, cache_path, [cache.CheckoutMode.HARDLINK, cache.CheckoutMode.COPY], executable=False
    )

    assert target.exists()
    # Should have fallen back to COPY, so different inode
    assert target.stat().st_ino != cache_path.stat().st_ino
    assert target.read_text() == "content"


def test_checkout_with_fallback_raises_on_last_mode_failure(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_checkout_with_fallback raises error when all modes fail."""
    import errno
    import os
    import shutil

    cache_dir = tmp_path / "cache"
    cache_path = cache_dir / "ab" / "cdef0123456789"
    cache_path.parent.mkdir(parents=True)
    cache_path.write_text("content")

    target = tmp_path / "target.txt"

    # Mock both os.link and shutil.copy2 to fail
    def mock_link(src: str, dst: str) -> None:
        raise OSError(errno.EPERM, "Permission denied")

    def mock_copy2(src: str, dst: str) -> None:
        raise OSError(errno.EACCES, "Access denied")

    monkeypatch.setattr(os, "link", mock_link)
    monkeypatch.setattr(shutil, "copy2", mock_copy2)

    with pytest.raises(OSError) as exc_info:
        cache._checkout_with_fallback(
            target,
            cache_path,
            [cache.CheckoutMode.HARDLINK, cache.CheckoutMode.COPY],
            executable=False,
        )

    assert exc_info.value.errno == errno.EACCES


def test_restore_from_cache_with_checkout_modes_list(tmp_path: pathlib.Path) -> None:
    """restore_from_cache accepts checkout_modes list."""
    test_file = tmp_path / "file.txt"
    test_file.write_text("content")
    cache_dir = tmp_path / "cache"

    output_hash = cache.save_to_cache(test_file, cache_dir)

    # Remove original
    test_file.unlink()

    # Restore with modes list
    result = cache.restore_from_cache(
        test_file,
        output_hash,
        cache_dir,
        checkout_modes=[
            cache.CheckoutMode.HARDLINK,
            cache.CheckoutMode.SYMLINK,
            cache.CheckoutMode.COPY,
        ],
    )

    assert result is True
    assert test_file.exists()


def test_restore_from_cache_single_mode_raises_on_non_recoverable_error(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """restore_from_cache raises error for non-recoverable failures."""
    import errno
    import os

    test_file = tmp_path / "file.txt"
    test_file.write_text("content")
    cache_dir = tmp_path / "cache"

    output_hash = cache.save_to_cache(test_file, cache_dir)
    test_file.unlink()

    # Mock os.link to fail with EPERM (not in fallback list for _checkout_from_cache)
    def mock_link(src: str, dst: str) -> None:
        raise OSError(errno.EPERM, "Permission denied")

    monkeypatch.setattr(os, "link", mock_link)

    # EPERM is not handled internally by _checkout_from_cache for HARDLINK
    with pytest.raises(OSError) as exc_info:
        cache.restore_from_cache(
            test_file,
            output_hash,
            cache_dir,
            checkout_mode=cache.CheckoutMode.HARDLINK,
        )

    assert exc_info.value.errno == errno.EPERM


def test_save_to_cache_with_checkout_modes_list(tmp_path: pathlib.Path) -> None:
    """save_to_cache accepts checkout_modes list."""
    test_file = tmp_path / "file.txt"
    test_file.write_text("content")
    cache_dir = tmp_path / "cache"

    output_hash = cache.save_to_cache(
        test_file,
        cache_dir,
        checkout_modes=[cache.CheckoutMode.HARDLINK, cache.CheckoutMode.SYMLINK],
    )

    assert output_hash is not None
    assert "hash" in output_hash


# === Directory artifacts include every file ===

# Names a code-fingerprinting or watch ignore list would skip; a declared directory artifact
# holds them like any other file.
_TOOLING_RELPATHS = [
    "__pycache__/x.pyc",
    "build/y",
    "dist/artifact",
    "node_modules/artifact",
    ".git/config",
    ".hg/store",
    ".svn/entries",
    ".venv/pyvenv.cfg",
    "venv/pyvenv.cfg",
    ".idea/settings.json",
    ".vscode/settings.json",
    ".pivot/state.lmdb",
    "module.pyc",
    "module.pyo",
    "file.txt.swp",
    "file.txt.swo",
    "file.txt~",
    ".#file.txt",
]


def _helper_write_tree(root: pathlib.Path) -> None:
    (root / "keep.txt").write_text("keep")
    for relpath in _TOOLING_RELPATHS:
        path = root / relpath
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"content of {relpath}")


def _helper_tree_contents(root: pathlib.Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): path.read_text()
        for path in root.rglob("*")
        if path.is_file()
    }


def test_hash_directory_includes_every_file(tmp_path: pathlib.Path) -> None:
    test_dir = tmp_path / "mydir"
    test_dir.mkdir()
    _helper_write_tree(test_dir)

    members = cache.hash_directory(test_dir, view=disk.DISK, published=None)["listing"]

    relpaths = {entry["relpath"] for entry in members["files"]}
    assert relpaths == {"keep.txt", *_TOOLING_RELPATHS}


@pytest.mark.parametrize("relpath", _TOOLING_RELPATHS)
def test_editing_any_file_changes_directory_hash(tmp_path: pathlib.Path, relpath: str) -> None:
    test_dir = tmp_path / "mydir"
    test_dir.mkdir()
    _helper_write_tree(test_dir)
    before = cache.hash_directory(test_dir, view=disk.DISK, published=None)["record"]["hash"]

    (test_dir / relpath).write_text("edited")
    after = cache.hash_directory(test_dir, view=disk.DISK, published=None)["record"]["hash"]

    assert after != before, f"editing {relpath} must change the directory hash"


@pytest.mark.parametrize(
    "mode",
    [cache.CheckoutMode.COPY, cache.CheckoutMode.HARDLINK, cache.CheckoutMode.SYMLINK],
)
def test_directory_output_keeps_every_file_through_cache_and_restore(
    tmp_path: pathlib.Path, mode: cache.CheckoutMode
) -> None:
    output = tmp_path / "out"
    output.mkdir()
    _helper_write_tree(output)
    expected = _helper_tree_contents(output)
    cache_dir = tmp_path / "cache"

    output_hash = cache.save_to_cache(output, cache_dir, checkout_modes=[mode])
    assert _helper_tree_contents(output) == expected, "saving must keep every file in place"

    cache.remove_output(output)
    assert cache.restore_from_cache(output, output_hash, cache_dir, checkout_mode=mode)

    assert _helper_tree_contents(output) == expected


@pytest.mark.parametrize(
    "mode",
    [cache.CheckoutMode.HARDLINK, cache.CheckoutMode.SYMLINK, cache.CheckoutMode.COPY],
)
def test_directory_output_executable_survives_cache_and_restore(
    tmp_path: pathlib.Path, mode: cache.CheckoutMode
) -> None:
    """An executable file in a directory output keeps its executable bit through
    save_to_cache and restore_from_cache, under every checkout mode.

    Regression: HARDLINK and SYMLINK checkout read their mode straight from the cache
    object, which ``copy_to_cache`` used to chmod to 0o444 unconditionally. A consumer
    stage then re-hashed the checked-out file as non-executable, so its recorded
    dependency hash never matched the producer's recorded output hash and `pivot status`
    reported it stale forever.
    """
    output = tmp_path / "out"
    output.mkdir()
    script = output / "run.sh"
    script.write_text("#!/bin/sh\necho hi\n")
    script.chmod(0o755)
    (output / "data.txt").write_text("data\n")
    cache_dir = tmp_path / "cache"

    output_hash = cache.save_to_cache(output, cache_dir, checkout_modes=[mode])
    assert os.access(output / "run.sh", os.X_OK), "checkout must keep the executable bit"
    assert not os.access(output / "data.txt", os.X_OK)

    cache.remove_output(output)
    assert cache.restore_from_cache(output, output_hash, cache_dir, checkout_mode=mode)

    assert os.access(output / "run.sh", os.X_OK), "restore must keep the executable bit"
    assert not os.access(output / "data.txt", os.X_OK)


def test_directory_output_isexec_collision_falls_back_to_copy(tmp_path: pathlib.Path) -> None:
    """Two files with identical content but different executable bits hash the same and
    share one cache object. HARDLINK/SYMLINK checkout has no mode of its own, so it can only
    ever reproduce whatever executable bit the shared object already carries; checkout for
    whichever file disagrees with that falls back to COPY instead of silently serving the
    wrong permissions, and the shared object is never changed to suit it.
    """
    cache_dir = tmp_path / "cache"
    modes = [cache.CheckoutMode.HARDLINK, cache.CheckoutMode.SYMLINK, cache.CheckoutMode.COPY]

    non_exec_dir = tmp_path / "non_exec"
    non_exec_dir.mkdir()
    (non_exec_dir / "shared.sh").write_text("#!/bin/sh\necho hi\n")

    exec_dir = tmp_path / "exec"
    exec_dir.mkdir()
    shared_in_exec = exec_dir / "shared.sh"
    shared_in_exec.write_text("#!/bin/sh\necho hi\n")
    shared_in_exec.chmod(0o755)

    cache.save_to_cache(non_exec_dir, cache_dir, checkout_modes=modes)
    assert not os.access(non_exec_dir / "shared.sh", os.X_OK)

    cache.save_to_cache(exec_dir, cache_dir, checkout_modes=modes)
    assert os.access(exec_dir / "shared.sh", os.X_OK), (
        "the second save shares a cache object with the first, stored non-executable; "
        "the collision must not leave exec_dir's own file non-executable"
    )
    assert not os.access(non_exec_dir / "shared.sh", os.X_OK), "the first save is unaffected"


def test_restore_from_cache_restores_file_by_file_past_legacy_symlink_tree_isexec(
    tmp_path: pathlib.Path,
) -> None:
    """A legacy SYMLINK tree with the wrong executable bit is not trusted. Restore uses the
    individual objects, so the workspace file has the executable bit the listing records."""
    cache_dir = tmp_path / "cache"
    modes = [cache.CheckoutMode.SYMLINK]

    output = tmp_path / "out"
    output.mkdir()
    (output / "run.sh").write_text("#!/bin/sh\necho hi\n")
    (output / "run.sh").chmod(0o755)

    output_hash = cache.save_to_cache(output, cache_dir, checkout_modes=modes)
    assert is_dir_hash(output_hash)

    # Simulate a tree an older pivot built: make each file in the tree cache dir a private copy,
    # as pivot 0.12.8 left it, with mode 0o444, as pivot 0.3.2 forced regardless of isexec, and
    # drop the mark this pivot gives a tree it built. The listing's record is unchanged.
    tree_path = cache.tree_path(cache_dir, output_hash["hash"])
    for f in list(tree_path.rglob("*")):
        if f.is_file() and not f.is_symlink():
            helpers.copy_tree_member(f, 0o444)
    cache._tree_layout_marker(tree_path).unlink()

    cache.remove_output(output)
    assert cache.restore_from_cache(output, output_hash, cache_dir, checkout_modes=modes)
    assert not output.is_symlink()

    assert os.access(output / "run.sh", os.X_OK), (
        "restoring from a legacy tree cache must still see the listing entry's executable bit"
    )


def test_save_to_cache_symlink_repairs_legacy_tree_isexec(tmp_path: pathlib.Path) -> None:
    """`_store_directory`'s SYMLINK branch must repair a legacy tree directory's isexec bits
    even when it already exists (so the ``not cache_dir_path.exists()`` build step is
    skipped): a file with the wrong bit becomes a hard link of its cache object."""
    cache_dir = tmp_path / "cache"
    modes = [cache.CheckoutMode.SYMLINK]

    first_output = tmp_path / "first"
    first_output.mkdir()
    (first_output / "run.sh").write_text("#!/bin/sh\necho hi\n")
    (first_output / "run.sh").chmod(0o755)
    output_hash = cache.save_to_cache(first_output, cache_dir, checkout_modes=modes)
    assert is_dir_hash(output_hash)

    # Each file a private copy with mode 0o444, as pivot 0.12.8 left it, so no cache object's
    # mode changes
    tree_path = cache.tree_path(cache_dir, output_hash["hash"])
    for f in list(tree_path.rglob("*")):
        if f.is_file() and not f.is_symlink():
            helpers.copy_tree_member(f, 0o444)
    cache._tree_layout_marker(tree_path).unlink()

    second_output = tmp_path / "second"
    second_output.mkdir()
    (second_output / "run.sh").write_text("#!/bin/sh\necho hi\n")
    (second_output / "run.sh").chmod(0o755)
    cache.save_to_cache(second_output, cache_dir, checkout_modes=modes)

    assert os.access(second_output / "run.sh", os.X_OK), (
        "saving against an existing legacy tree must still produce an executable checkout"
    )
    run_sh = next(
        entry
        for entry in _helper_cached_listing(cache_dir, output_hash)["files"]
        if entry["relpath"] == "run.sh"
    )
    assert (
        os.lstat(tree_path / "run.sh").st_ino
        == os.lstat(cache.get_cache_path(cache_dir, run_sh["hash"])).st_ino
    ), "the repaired file is a hard link of its cache object"


def test_repair_tree_dir_isexec_rejects_path_traversal(tmp_path: pathlib.Path) -> None:
    """The executable-bit repair refuses a listing entry that resolves outside the cache tree
    before it can replace the file there."""
    from pivot import exceptions
    from pivot.types import DirManifestEntry

    cache_dir = tmp_path / "cache"
    modes = [cache.CheckoutMode.SYMLINK]

    output = tmp_path / "out"
    output.mkdir()
    (output / "run.sh").write_text("#!/bin/sh\necho hi\n")
    output_hash = cache.save_to_cache(output, cache_dir, checkout_modes=modes)
    assert is_dir_hash(output_hash)

    victim = tmp_path / "victim.txt"
    victim.write_text("do not touch")
    victim.chmod(0o644)

    tree_path = cache.tree_path(cache_dir, output_hash["hash"])
    relpath = os.path.relpath(victim, tree_path)
    malicious_members = [
        DirManifestEntry(
            relpath=relpath, hash="a" * cache.XXHASH64_HEX_LENGTH, size=100, isexec=True
        )
    ]

    with pytest.raises(exceptions.SecurityValidationError, match="which resolves outside the tree"):
        cache._repair_tree_dir_isexec(tree_path, malicious_members, cache_dir)

    assert victim.stat().st_mode & 0o777 == 0o644, "victim file must be untouched"


def test_restore_from_cache_symlink_fast_path_rejects_listing_traversal(
    tmp_path: pathlib.Path,
) -> None:
    """The symlink fast path names a listing member that resolves outside an unmarked tree
    before it checks or repairs that tree."""
    from pivot import exceptions
    from pivot.types import DirManifestEntry

    cache_dir = tmp_path / "cache"
    modes = [cache.CheckoutMode.SYMLINK]

    output = tmp_path / "out"
    output.mkdir()
    (output / "run.sh").write_text("#!/bin/sh\necho hi\n")
    output_hash = cache.save_to_cache(output, cache_dir, checkout_modes=modes)
    assert is_dir_hash(output_hash)

    victim = tmp_path / "victim.txt"
    victim.write_text("do not touch")
    victim.chmod(0o644)

    tree_path = cache.tree_path(cache_dir, output_hash["hash"])
    cache._tree_layout_marker(tree_path).unlink()
    relpath = os.path.relpath(victim, tree_path)
    members = _helper_cached_listing(cache_dir, output_hash)
    tampered_members = listing.DirListing(
        files=[
            *members["files"],
            DirManifestEntry(
                relpath=relpath, hash="a" * cache.XXHASH64_HEX_LENGTH, size=100, isexec=True
            ),
        ],
        empty_dirs=members["empty_dirs"],
    )

    cache.remove_output(output)
    with pytest.raises(exceptions.SecurityValidationError, match="which resolves outside the tree"):
        cache.restore_from_cache(
            output, output_hash, cache_dir, checkout_modes=modes, members=tampered_members
        )

    assert victim.stat().st_mode & 0o777 == 0o644, "victim file must be untouched"


@pytest.mark.parametrize("check", [cache._tree_matches, cache._repair_tree_dir_layout])
def test_tree_checks_name_an_empty_directory_that_resolves_outside_the_tree(
    tmp_path: pathlib.Path,
    check: Callable[[pathlib.Path, listing.DirListing, tuple[list[str], list[str]]], object],
) -> None:
    """A listed empty directory reached through a symlink gets the cache-tree refusal."""
    tree = tmp_path / "tree"
    tree.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (tree / "escape").symlink_to(outside)
    members = listing.DirListing(files=[], empty_dirs=["escape"])

    with pytest.raises(exceptions.SecurityValidationError) as error:
        check(tree, members, ([], []))

    assert str(error.value) == (
        f"The listing of cache tree {tree} names 'escape', which resolves outside the tree"
    )
    assert outside.is_dir()


def test_directory_output_restore_isexec_mismatch_without_copy_fallback_raises(
    tmp_path: pathlib.Path,
) -> None:
    """A pure restore (no local bytes to repair the cache object from — the situation after
    `pivot pull`, or a tree an older pivot cached) with no COPY in checkout_modes has nowhere
    safe to fall back to when the cache object's mode disagrees with the listing: checkout
    raises a clear error instead of silently producing the wrong executable bit."""
    from pivot import exceptions
    from pivot.types import DirManifestEntry

    cache_dir = tmp_path / "cache"
    content = b"#!/bin/sh\necho hi\n"
    file_hash = xxhash.xxh64(content).hexdigest()
    cache_path = cache.get_cache_path(cache_dir, file_hash)
    cache_path.parent.mkdir(parents=True)
    cache_path.write_bytes(content)
    cache_path.chmod(0o444)  # as a cold `pivot pull` would leave it: no isexec in scope

    members = listing.DirListing(
        files=[DirManifestEntry(relpath="run.sh", hash=file_hash, size=len(content), isexec=True)],
        empty_dirs=[],
    )
    output_hash = listing.record_of(members, listing.encode(members))

    with pytest.raises(exceptions.CacheModeCollisionError, match="isexec"):
        cache.restore_from_cache(
            tmp_path / "out",
            output_hash,
            cache_dir,
            checkout_modes=[cache.CheckoutMode.HARDLINK],
            members=members,
        )


_SHARED_SCRIPT = "#!/bin/sh\necho hi\n"


@pytest.mark.parametrize(
    ("first_mode", "first_bit", "second_mode", "second_bit", "object_mode"),
    [
        pytest.param(0o755, True, 0o644, False, 0o555, id="executable-first"),
        pytest.param(0o644, False, 0o755, True, 0o444, id="non-executable-first"),
    ],
)
def test_single_files_with_the_same_bytes_and_other_bits_each_keep_their_bit(
    tmp_path: pathlib.Path,
    first_mode: int,
    first_bit: bool,
    second_mode: int,
    second_bit: bool,
    object_mode: int,
) -> None:
    """Two single files with the same bytes and other owner execute bits, saved in the default
    mode order: each record holds its own file's bit and each file keeps it. The first file
    publishes the object with its bit and is linked to it; the second, needing the other bit, is
    a copy, and the object keeps its mode."""
    cache_dir = tmp_path / "cache"
    first, second = tmp_path / "first.sh", tmp_path / "second.sh"
    for path, mode in ((first, first_mode), (second, second_mode)):
        path.write_text(_SHARED_SCRIPT)
        path.chmod(mode)
    file_hash = xxhash.xxh64(_SHARED_SCRIPT.encode()).hexdigest()
    object_path = cache.get_cache_path(cache_dir, file_hash)

    first_record = cache.save_to_cache(first, cache_dir)
    second_record = cache.save_to_cache(second, cache_dir)

    assert (first_record, second_record) == (
        {"hash": file_hash, "isexec": first_bit},
        {"hash": file_hash, "isexec": second_bit},
    )
    assert stat.S_IMODE(object_path.stat().st_mode) == object_mode
    assert first.stat().st_ino == object_path.stat().st_ino, "the first file links the object"
    assert stat.S_IMODE(first.stat().st_mode) == object_mode
    assert not second.is_symlink()
    assert second.stat().st_ino != object_path.stat().st_ino, "the second file is a copy"
    assert stat.S_IMODE(second.stat().st_mode) == second_mode
    assert second.read_text() == _SHARED_SCRIPT


@pytest.mark.parametrize(
    "mode", [cache.CheckoutMode.HARDLINK, cache.CheckoutMode.SYMLINK], ids=["hardlink", "symlink"]
)
@pytest.mark.parametrize(
    ("first_mode", "first_bit", "second_mode", "object_mode"),
    [
        pytest.param(0o755, True, 0o644, 0o555, id="executable-object"),
        pytest.param(0o644, False, 0o755, 0o444, id="non-executable-object"),
    ],
)
def test_a_single_file_needing_another_bit_than_its_object_raises_without_copy(
    tmp_path: pathlib.Path,
    mode: cache.CheckoutMode,
    first_mode: int,
    first_bit: bool,
    second_mode: int,
    object_mode: int,
) -> None:
    """With no COPY in the mode order, a single file whose bytes already have an object of the
    other owner execute bit cannot be linked to it without taking that object's mode: saving it
    raises ``CacheModeCollisionError`` naming the file, and leaves the file as it stood."""
    cache_dir = tmp_path / "cache"
    first, second = tmp_path / "first.sh", tmp_path / "second.sh"
    for path, path_mode in ((first, first_mode), (second, second_mode)):
        path.write_text(_SHARED_SCRIPT)
        path.chmod(path_mode)
    file_hash = xxhash.xxh64(_SHARED_SCRIPT.encode()).hexdigest()
    object_path = cache.get_cache_path(cache_dir, file_hash)

    first_record = cache.save_to_cache(first, cache_dir, checkout_modes=[mode])

    assert first_record == {"hash": file_hash, "isexec": first_bit}
    assert stat.S_IMODE(object_path.stat().st_mode) == object_mode
    with pytest.raises(exceptions.CacheModeCollisionError, match=re.escape(str(second))):
        cache.save_to_cache(second, cache_dir, checkout_modes=[mode])
    assert not second.is_symlink()
    assert second.stat().st_ino != object_path.stat().st_ino
    assert stat.S_IMODE(second.stat().st_mode) == second_mode
    assert second.read_text() == _SHARED_SCRIPT
    assert stat.S_IMODE(object_path.stat().st_mode) == object_mode


@pytest.mark.parametrize(
    ("file_mode", "isexec", "object_mode"),
    [
        pytest.param(0o755, True, 0o555, id="executable"),
        pytest.param(0o644, False, 0o444, id="non-executable"),
    ],
)
def test_save_to_cache_of_a_link_to_its_object_keeps_the_bit(
    tmp_path: pathlib.Path, file_mode: int, isexec: bool, object_mode: int
) -> None:
    """A SYMLINK save of an output that is already a symlink to its cache object, as a second
    commit in symlink mode finds it, records the owner execute bit of that object."""
    cache_dir = tmp_path / "cache"
    out = tmp_path / "run.sh"
    out.write_text(_SHARED_SCRIPT)
    out.chmod(file_mode)
    modes = [cache.CheckoutMode.SYMLINK]
    file_hash = xxhash.xxh64(_SHARED_SCRIPT.encode()).hexdigest()
    object_path = cache.get_cache_path(cache_dir, file_hash)
    cache.save_to_cache(out, cache_dir, checkout_modes=modes)
    assert out.is_symlink()

    record = cache.save_to_cache(out, cache_dir, checkout_modes=modes)

    assert record == {"hash": file_hash, "isexec": isexec}
    assert stat.S_IMODE(object_path.stat().st_mode) == object_mode
    assert out.resolve() == object_path.resolve()


# === _resolve_checkout_modes Tests ===


def test_resolve_checkout_modes_single_mode() -> None:
    """Single checkout_mode returns list with that mode."""
    result = cache._resolve_checkout_modes(cache.CheckoutMode.COPY, None)
    assert result == [cache.CheckoutMode.COPY]


def test_resolve_checkout_modes_list_returned_as_is() -> None:
    """checkout_modes list is returned unchanged."""
    modes = [cache.CheckoutMode.HARDLINK, cache.CheckoutMode.COPY]
    result = cache._resolve_checkout_modes(None, modes)
    assert result == modes


def test_resolve_checkout_modes_empty_list_raises() -> None:
    """Empty checkout_modes list raises ValueError."""
    with pytest.raises(ValueError, match="cannot be empty"):
        cache._resolve_checkout_modes(None, [])


def test_resolve_checkout_modes_both_none_uses_default() -> None:
    """Both None uses default order."""
    result = cache._resolve_checkout_modes(None, None)
    assert result == cache.DEFAULT_CHECKOUT_MODE_ORDER


# === get_cache_path Validation Tests ===


def test_get_cache_path_wrong_length_raises(tmp_path: pathlib.Path) -> None:
    """Hash with wrong length raises SecurityValidationError."""
    from pivot import exceptions

    # Too short
    with pytest.raises(exceptions.SecurityValidationError, match="exactly"):
        cache.get_cache_path(tmp_path, "abc123")

    # Too long
    with pytest.raises(exceptions.SecurityValidationError, match="exactly"):
        cache.get_cache_path(tmp_path, "a" * 20)


def test_get_cache_path_invalid_hex_raises(tmp_path: pathlib.Path) -> None:
    """Hash with invalid hex chars raises SecurityValidationError."""
    from pivot import exceptions

    # 16 chars but not hex (contains 'g')
    with pytest.raises(exceptions.SecurityValidationError, match="invalid characters"):
        cache.get_cache_path(tmp_path, "0123456789abcdeg")


def test_get_cache_path_valid_returns_path(tmp_path: pathlib.Path) -> None:
    """Valid hash returns correct cache path structure."""
    result = cache.get_cache_path(tmp_path, "0123456789abcdef")
    assert result == tmp_path / "01" / "23456789abcdef"


# === atomic_write_file Tests ===


def test_atomic_write_file_normal_write(tmp_path: pathlib.Path) -> None:
    """atomic_write_file writes file atomically."""
    dest = tmp_path / "output.txt"

    def write_fn(fd: int) -> None:
        with os.fdopen(fd, "w") as f:
            f.write("test content")

    cache.atomic_write_file(dest, write_fn)

    assert dest.exists()
    assert dest.read_text() == "test content"
    _helper_assert_no_temp_dirs(tmp_path)


def test_atomic_write_file_cleans_up_on_exception(tmp_path: pathlib.Path) -> None:
    """atomic_write_file cleans up temp file on exception."""
    dest = tmp_path / "output.txt"

    def failing_write_fn(fd: int) -> None:
        # Don't close fd, let exception propagate
        raise RuntimeError("write failed")

    with pytest.raises(RuntimeError, match="write failed"):
        cache.atomic_write_file(dest, failing_write_fn)

    assert not dest.exists()
    # No temp files should remain
    tmp_files = list(tmp_path.glob("*.tmp"))
    assert len(tmp_files) == 0


def test_atomic_write_file_fd_closed_on_exception(tmp_path: pathlib.Path) -> None:
    """File descriptor is closed even on exception before fdopen."""
    dest = tmp_path / "output.txt"

    def write_fn_raises_before_fdopen(fd: int) -> None:
        _ = fd  # Mark as intentionally unused
        # Simulate exception before taking ownership via fdopen
        raise RuntimeError("early failure")

    # The fd should be closed in the finally block
    with pytest.raises(RuntimeError, match="early failure"):
        cache.atomic_write_file(dest, write_fn_raises_before_fdopen)

    # No temp files should remain
    tmp_files = list(tmp_path.glob("*.tmp"))
    assert len(tmp_files) == 0


# === copy_to_cache Tests ===


def test_copy_to_cache_creates_read_only_file(tmp_path: pathlib.Path) -> None:
    """copy_to_cache creates file with mode 0o444."""
    src = tmp_path / "source.txt"
    src.write_text("content")
    cache_path = tmp_path / "cache" / "ab" / "cdef"
    cache_path.parent.mkdir(parents=True)

    cache.copy_to_cache(src, cache_path)

    assert cache_path.exists()
    mode = cache_path.stat().st_mode & 0o777
    assert mode == 0o444


def test_copy_to_cache_skips_if_exists(tmp_path: pathlib.Path) -> None:
    """copy_to_cache is idempotent - skips if cache path exists."""
    src = tmp_path / "source.txt"
    src.write_text("content")
    cache_path = cache.get_cache_path(
        tmp_path / "cache", xxhash.xxh64(b"existing content").hexdigest()
    )
    cache_path.parent.mkdir(parents=True)

    # Create existing cache entry
    cache_path.write_text("existing content")

    # Should skip, not overwrite
    cache.copy_to_cache(src, cache_path)

    assert cache_path.read_text() == "existing content"


def test_copy_to_cache_keeps_a_non_executable_object_when_executable_requested(
    tmp_path: pathlib.Path,
) -> None:
    """An object cached non-executable (by an older pivot, by a cold `pivot pull`, or by a
    non-executable file with the same bytes) is kept when an executable copy of the same bytes
    is cached: a symlink checkout of that other file reads its mode through the object's name,
    and a hardlink checkout may be linking the object right then."""
    cache_path = cache.get_cache_path(tmp_path / "cache", xxhash.xxh64(b"content").hexdigest())
    cache_path.parent.mkdir(parents=True)
    cache_path.write_bytes(b"content")
    cache_path.chmod(0o444)
    inode = cache_path.stat().st_ino

    src = tmp_path / "source.txt"
    src.write_text("content")

    cache.copy_to_cache(src, cache_path, executable=True)

    assert cache_path.stat().st_ino == inode
    assert cache_path.stat().st_mode & 0o777 == 0o444
    assert _helper_entries(cache_path.parent) == [cache_path.name], "no temp file left"


def test_copy_to_cache_leaves_executable_object_alone_when_non_executable_requested(
    tmp_path: pathlib.Path,
) -> None:
    """An object already cached executable is never demoted by a later non-executable
    request."""
    cache_path = cache.get_cache_path(tmp_path / "cache", xxhash.xxh64(b"content").hexdigest())
    cache_path.parent.mkdir(parents=True)
    cache_path.write_bytes(b"content")
    cache_path.chmod(0o555)

    src = tmp_path / "source.txt"
    src.write_text("content")

    cache.copy_to_cache(src, cache_path, executable=False)

    assert cache_path.stat().st_mode & 0o777 == 0o555


def test_copy_to_cache_keeps_an_object_another_writer_published_first(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two writers caching the same new bytes both find no object, and both copy them. The
    one that finishes second leaves the first one's object in place instead of renaming its
    own copy over it: a checkout may be hardlinking that object right then, and link() fails
    with ENOENT once a rename has taken the object's last name."""
    src = tmp_path / "out.txt"
    src.write_text("same bytes")
    cache_path = tmp_path / "cache" / "ab" / "cdef0123456789"
    real_copy = regular_file.copy_open_file
    published = list[int]()

    def _copy_while_another_writer_publishes(
        opened: io.FileIO, source: str | os.PathLike[str], dest: str | os.PathLike[str]
    ) -> None:
        if not published:
            published.append(-1)
            cache.copy_to_cache(src, cache_path)
            published[0] = cache_path.stat().st_ino
        real_copy(opened, source, dest)

    monkeypatch.setattr(regular_file, "copy_open_file", _copy_while_another_writer_publishes)

    cache.copy_to_cache(src, cache_path)

    assert cache_path.stat().st_ino == published[0]
    assert _helper_entries(cache_path.parent) == [cache_path.name], "no temp file left"


@pytest.mark.parametrize(
    ("kind", "named"),
    [
        pytest.param("fifo", "a FIFO", id="fifo"),
        pytest.param("symlink_to_fifo", "a FIFO", id="symlink_to_fifo"),
        pytest.param("symlink_to_device", "a device", id="symlink_to_device"),
    ],
)
def test_copy_to_cache_refuses_a_source_that_is_not_a_regular_file_at_once(
    tmp_path: pathlib.Path, kind: str, named: str
) -> None:
    """The copy reads its source through ``regular_file.open_regular_file``, however a caller
    hashed it before: a FIFO, or a symlink to a FIFO or to a device, raises ``NotAFileError`` at
    once (``shutil.copy2`` waits on a FIFO swapped in after its own ``stat``, and copies
    ``/dev/null`` as an empty object), and nothing is published."""
    src = tmp_path / "out.txt"
    helpers.occupy(src, kind)
    cache_path = tmp_path / "cache" / "ab" / "cdef0123456789"

    with pytest.raises(exceptions.NotAFileError) as raised:
        helpers.call_without_waiting(
            lambda: cache.copy_to_cache(src, cache_path),
            lambda: helpers.free_fifo(src),
            timeout=10,
        )

    assert raised.value.kind == named
    assert _helper_entries(cache_path.parent) == [], "nothing published, no temp file left"


def test_symlink_save_of_a_directory_holding_a_fifo_fails_naming_its_kind(
    tmp_path: pathlib.Path,
) -> None:
    """A SYMLINK save of a directory holding a FIFO, which its listing leaves out, fails with
    ``exceptions.NotAFileError``, whose message names its kind ("Is a FIFO, not a regular file",
    where ``shutil.copy2``'s says "is a named pipe"), before any tree is published, and the FIFO
    stays where it is."""
    out = tmp_path / "out"
    out.mkdir()
    (out / "a.txt").write_text("a")
    fifo = out / "pipe"
    helpers.occupy(fifo, "fifo")

    with pytest.raises(exceptions.NotAFileError) as raised:
        helpers.call_without_waiting(
            lambda: cache.save_to_cache(
                out, tmp_path / "cache", checkout_mode=cache.CheckoutMode.SYMLINK
            ),
            lambda: helpers.free_fifo(fifo),
            timeout=10,
        )

    assert f"Is a FIFO, not a regular file: {fifo}" in str(raised.value)
    assert stat.S_ISFIFO(os.lstat(fifo).st_mode), "the FIFO stays"
    trees = cache.tree_root(tmp_path / "cache")
    assert not [
        tree for tree in trees.glob("*/*") if cache.is_valid_hash(tree.parent.name + tree.name)
    ]


@pytest.mark.parametrize("link_errno", [errno.EPERM, errno.ENOTSUP, errno.ENOSYS])
@pytest.mark.parametrize(
    ("existing_mode", "executable", "expected_mode"),
    [
        pytest.param(None, False, 0o444, id="absent"),
        pytest.param(None, True, 0o555, id="absent-executable"),
        pytest.param(0o444, True, 0o444, id="present"),
    ],
)
def test_copy_to_cache_without_hard_links(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    link_errno: int,
    existing_mode: int | None,
    executable: bool,
    expected_mode: int,
) -> None:
    """On a filesystem that refuses link() (vfat, many SMB and FUSE mounts; a FUSE mount with
    no link handler returns ENOSYS before Linux 6.15), a new object is renamed into place and
    an existing one is kept."""
    src = tmp_path / "out.txt"
    src.write_text("content")
    cache_path = cache.get_cache_path(tmp_path / "cache", xxhash.xxh64(b"content").hexdigest())
    inode = None
    if existing_mode is not None:
        cache_path.parent.mkdir(parents=True)
        cache_path.write_text("content")
        cache_path.chmod(existing_mode)
        inode = cache_path.stat().st_ino

    def _refuse_link(source: object, dest: object) -> None:
        raise OSError(link_errno, os.strerror(link_errno))

    monkeypatch.setattr(os, "link", _refuse_link)

    cache.copy_to_cache(src, cache_path, executable=executable)

    assert cache_path.read_text() == "content"
    assert cache_path.stat().st_mode & 0o777 == expected_mode
    if inode is not None:
        assert cache_path.stat().st_ino == inode
    assert _helper_entries(cache_path.parent) == [cache_path.name], "no temp file left"


@pytest.mark.parametrize("link_errno", [errno.EIO, errno.ENOSPC])
def test_copy_to_cache_raises_a_failed_link(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, link_errno: int
) -> None:
    """A link() that fails for any reason but missing hard-link support is an error, and
    publishes nothing."""
    src = tmp_path / "out.txt"
    src.write_text("content")
    cache_path = tmp_path / "cache" / "ab" / "cdef0123456789"

    def _fail_link(source: object, dest: object) -> None:
        raise OSError(link_errno, os.strerror(link_errno))

    monkeypatch.setattr(os, "link", _fail_link)

    with pytest.raises(OSError) as raised:
        cache.copy_to_cache(src, cache_path)

    assert raised.value.errno == link_errno
    assert _helper_entries(cache_path.parent) == [], "nothing published, no temp file left"


@pytest.mark.parametrize("link_errno", [errno.ENOSYS, errno.ENOTSUP])
def test_hardlink_checkout_falls_through_a_link_the_filesystem_cannot_make(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, link_errno: int
) -> None:
    """A filesystem without hard-link support (ENOSYS, ENOTSUP) moves checkout on to the next
    mode, as EXDEV does."""
    cache_path = tmp_path / "cache" / "ab" / "cdef0123456789"
    cache_path.parent.mkdir(parents=True)
    cache_path.write_text("content")
    target = tmp_path / "target.txt"

    def _refuse_link(source: object, dest: object) -> None:
        raise OSError(link_errno, os.strerror(link_errno))

    monkeypatch.setattr(os, "link", _refuse_link)

    cache._checkout_with_fallback(
        target, cache_path, [cache.CheckoutMode.HARDLINK, cache.CheckoutMode.COPY], executable=False
    )

    assert target.read_text() == "content"
    assert target.stat().st_ino != cache_path.stat().st_ino


_FULL_OBJECT_CONTENT = "#!/bin/sh\necho full\n"


def _helper_restore_with_one_link_refused(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    link_errno: int,
    modes: list[cache.CheckoutMode] | None,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Cache a file output, or a directory output holding an executable full.sh and other.txt,
    remove it, then restore it with every link to full.sh's object refused with link_errno.

    Returns the restored full.sh entry and its cache object.
    """
    cache_dir = tmp_path / "cache"
    if kind == "file":
        output = full = tmp_path / "full.sh"
        full.write_text(_FULL_OBJECT_CONTENT)
    else:
        output = tmp_path / "out"
        output.mkdir()
        full = output / "full.sh"
        full.write_text(_FULL_OBJECT_CONTENT)
        full.chmod(0o755)
        (output / "other.txt").write_text("other\n")
    full_hash, _ = cache.hash_file(full)
    output_hash = cache.save_to_cache(output, cache_dir, checkout_mode=cache.CheckoutMode.COPY)
    cache.remove_output(output)
    full_object = cache.get_cache_path(cache_dir, full_hash)
    helpers.refuse_links_to(monkeypatch, full_object, link_errno)

    assert cache.restore_from_cache(
        output, output_hash, cache_dir, checkout_modes=modes, state_dir=tmp_path / ".pivot"
    )

    if kind == "directory":
        other = output / "other.txt"
        other_object = cache.get_cache_path(cache_dir, cache.hash_file(other)[0])
        assert other.stat().st_ino == other_object.stat().st_ino, "other entries still hardlink"
    return full, full_object


@pytest.mark.parametrize(
    "modes",
    [
        pytest.param(None, id="default-order"),
        pytest.param([cache.CheckoutMode.HARDLINK], id="hardlink-only"),
        pytest.param([cache.CheckoutMode.HARDLINK, cache.CheckoutMode.COPY], id="hardlink-copy"),
    ],
)
@pytest.mark.parametrize("kind", ["file", "directory"])
def test_restore_copies_a_cache_object_at_the_hard_link_limit(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    modes: list[cache.CheckoutMode] | None,
) -> None:
    """A hard link refused with EMLINK means that one object already has as many links as the
    filesystem allows (65,000 on ext4). That entry is checked out as a copy: a regular file
    with the object's bytes and its mode, never a symlink into the cache, whether symlink,
    copy or nothing comes next in the order."""
    full, full_object = _helper_restore_with_one_link_refused(
        tmp_path, monkeypatch, kind, errno.EMLINK, modes
    )

    entry = os.lstat(full)
    assert stat.S_ISREG(entry.st_mode), "an object at the link limit is copied, not symlinked"
    assert entry.st_ino != full_object.stat().st_ino
    assert full.read_text() == _FULL_OBJECT_CONTENT
    # A directory entry keeps its recorded executable bit; a single file's mode is not hashed.
    assert stat.S_IMODE(entry.st_mode) == (0o755 if kind == "directory" else 0o644)


@pytest.mark.parametrize("kind", ["file", "directory"])
def test_restore_symlinks_when_a_hard_link_crosses_devices(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """EXDEV says the workspace cannot hardlink into the cache at all, so the default order
    still moves on to symlink."""
    full, full_object = _helper_restore_with_one_link_refused(
        tmp_path, monkeypatch, kind, errno.EXDEV, None
    )

    assert full.is_symlink()
    assert full.resolve() == full_object.resolve()


@pytest.mark.parametrize("operation", ["restore", "save"])
def test_copy_at_the_hard_link_limit_is_staged_under_the_targets_restore_name(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    """The copy made at the link limit is built under the target's deterministic restore name,
    which the next restore or save of the target clears if this one is killed mid-copy, and
    then renamed over the target."""
    cache_dir = tmp_path / "cache"
    state_dir = tmp_path / ".pivot"
    target = tmp_path / "data" / "out.txt"
    target.parent.mkdir(parents=True)
    target.write_text("content\n")
    output_hash = cache.save_to_cache(target, cache_dir, checkout_mode=cache.CheckoutMode.COPY)
    if operation == "restore":
        target.unlink()
    helpers.refuse_links_to(
        monkeypatch, cache.get_cache_path(cache_dir, output_hash["hash"]), errno.EMLINK
    )
    copied = list[pathlib.Path]()
    renamed = list[tuple[pathlib.Path, pathlib.Path]]()
    real_copy2 = shutil.copy2
    real_replace = pathlib.Path.replace

    def _copy2(source: str, dest: str, **kwargs: Any) -> object:
        copied.append(pathlib.Path(dest))
        return real_copy2(source, dest, **kwargs)

    def _replace(self: pathlib.Path, dest: pathlib.Path) -> pathlib.Path:
        renamed.append((self, pathlib.Path(dest)))
        return real_replace(self, dest)

    monkeypatch.setattr(shutil, "copy2", _copy2)
    monkeypatch.setattr(pathlib.Path, "replace", _replace)

    if operation == "restore":
        assert cache.restore_from_cache(target, output_hash, cache_dir, state_dir=state_dir)
    else:
        cache.save_to_cache(target, cache_dir, state_dir=state_dir)

    staging = cache.restore_staging_path(target)
    assert [p for p in copied if p.parent == target.parent] == [staging]
    assert renamed == [(staging, target)]
    assert stat.S_ISREG(os.lstat(target).st_mode)
    assert target.read_text() == "content\n"
    assert not staging.exists()


def test_commit_keeps_a_written_output_whose_cache_object_is_at_the_hard_link_limit(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stage output whose cache object is at the hard-link limit stays the regular file the
    stage wrote, with the default order, instead of becoming a symlink into the cache."""
    cache_dir = tmp_path / "cache"
    output = tmp_path / "out.txt"
    output.write_text("")
    output_hash, written = cache.hash_file(output)
    helpers.refuse_links_to(monkeypatch, cache.get_cache_path(cache_dir, output_hash), errno.EMLINK)

    cache.store_hashed_output(
        output,
        FileHash(hash=output_hash, isexec=False),
        cache_dir,
        state_dir=tmp_path / ".pivot",
    )

    kept = os.lstat(output)
    assert stat.S_ISREG(kept.st_mode)
    assert kept.st_ino == written.st_ino, "the file the stage wrote is kept, not replaced"
    assert output.read_text() == ""


def test_symlinked_entry_keeps_its_mode_when_the_same_bytes_are_cached_executable(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the cache on another device, the default checkout order symlinks each directory
    entry, and the entry reads its mode through the cache object's name. A later directory
    output holding the same bytes as an executable leaves that object alone: the earlier
    entry stays non-executable and its directory keeps its hash, and the executable gets a
    copy of its own."""
    cache_dir = tmp_path / "cache"
    real_link = os.link

    def _cross_device_link(source: str, dest: str, **kwargs: Any) -> None:
        if not pathlib.Path(dest).is_relative_to(cache_dir):
            raise OSError(errno.EXDEV, os.strerror(errno.EXDEV))
        real_link(source, dest, **kwargs)

    monkeypatch.setattr(os, "link", _cross_device_link)
    content = "#!/bin/sh\necho hi\n"

    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "run.sh").write_text(content)
    plain_hash = cache.save_to_cache(plain, cache_dir)
    assert (plain / "run.sh").is_symlink()

    tool = tmp_path / "tool"
    tool.mkdir()
    (tool / "run.sh").write_text(content)
    (tool / "run.sh").chmod(0o755)
    cache.save_to_cache(tool, cache_dir)

    assert not os.access(plain / "run.sh", os.X_OK)
    assert (
        cache.hash_directory(plain, cache_dir=cache_dir, view=disk.DISK, published=None)["record"]
        == plain_hash
    )
    assert os.access(tool / "run.sh", os.X_OK)
    assert not (tool / "run.sh").is_symlink()


def _helper_same_tree_twice(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    first, second = tmp_path / "first", tmp_path / "second"
    for out in (first, second):
        (out / "sub").mkdir(parents=True)
        (out / "sub" / "f.txt").write_text("same")
        (out / "run.sh").write_text("#!/bin/sh\n")
        (out / "run.sh").chmod(0o755)
    return first, second


def test_symlink_tree_keeps_a_tree_another_writer_published_first(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two outputs with the same directory content, saved in SYMLINK mode at once, both find
    no cache tree and both build one. The one that finishes second neither fails on nor
    touches the tree the first published."""
    cache_dir = tmp_path / "cache"
    first, second = _helper_same_tree_twice(tmp_path)
    tree = cache.tree_path(
        cache_dir,
        cache.hash_directory(second, view=disk.DISK, published=None)["record"]["hash"],
    )
    real_rename = pathlib.Path.rename
    published = list[int]()

    def _rename_once_another_writer_published(
        self: pathlib.Path, target: str | os.PathLike[str]
    ) -> pathlib.Path:
        if not published and pathlib.Path(target) == tree:
            published.append(-1)
            cache.save_to_cache(first, cache_dir, checkout_mode=cache.CheckoutMode.SYMLINK)
            published[0] = tree.stat().st_ino
        return real_rename(self, target)

    monkeypatch.setattr(pathlib.Path, "rename", _rename_once_another_writer_published)

    cache.save_to_cache(second, cache_dir, checkout_mode=cache.CheckoutMode.SYMLINK)

    assert tree.stat().st_ino == published[0]
    assert first.resolve() == second.resolve() == tree.resolve()
    assert (second / "sub" / "f.txt").read_text() == "same"
    assert os.access(second / "run.sh", os.X_OK)
    assert _helper_entries(tree.parent) == sorted(
        [tree.name, cache._tree_layout_marker(tree).name]
    ), "no temporary tree left"


def test_symlink_tree_appears_only_once_complete(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A restore that finds a tree's cache name symlinks to it at once, so the name exists
    only once every file is in place with its final mode, each file a hard link of its cache
    object."""
    cache_dir = tmp_path / "cache"
    out, _ = _helper_same_tree_twice(tmp_path)
    hashed = cache.hash_directory(out, view=disk.DISK, published=None)
    tree = cache.tree_path(cache_dir, hashed["record"]["hash"])
    objects = {
        entry["relpath"]: cache.get_cache_path(cache_dir, entry["hash"])
        for entry in hashed["listing"]["files"]
    }
    real_place = cache._place_tree_member
    placed = list[pathlib.Path]()
    tree_named_after_build = list[bool]()

    def _place_then_look(target: pathlib.Path, *args: Any, **kwargs: Any) -> None:
        real_place(target, *args, **kwargs)
        placed.append(target)
        if len(placed) == len(objects):  # the last member
            tree_named_after_build.append(tree.exists())

    monkeypatch.setattr(cache, "_place_tree_member", _place_then_look)

    cache.save_to_cache(out, cache_dir, checkout_mode=cache.CheckoutMode.SYMLINK)

    assert tree_named_after_build == [False]
    assert out.resolve() == tree.resolve()
    assert (tree / "run.sh").stat().st_mode & 0o777 == 0o555
    assert (tree / "sub" / "f.txt").stat().st_mode & 0o777 == 0o444
    assert os.lstat(tree / "run.sh").st_ino == os.lstat(objects["run.sh"]).st_ino
    assert os.lstat(tree / "sub" / "f.txt").st_ino == os.lstat(objects["sub/f.txt"]).st_ino


def _helper_crash_during_tree_build(out: pathlib.Path, cache_dir: pathlib.Path) -> None:
    """Simulate a kill once a directory output's SYMLINK tree is built in the cache, before it
    is renamed into place."""
    real_rename = pathlib.Path.rename

    def _crash(self: pathlib.Path, target: str | os.PathLike[str]) -> pathlib.Path:
        if self.name.startswith(cache._CACHE_TEMP_PREFIX):  # the tree, built but not renamed
            os._exit(73)
        return real_rename(self, target)

    pathlib.Path.rename = _crash
    _ = cache.save_to_cache(out, cache_dir, checkout_mode=cache.CheckoutMode.SYMLINK)


def test_symlink_tree_publish_removes_a_killed_publishers_copy(tmp_path: pathlib.Path) -> None:
    """A process killed while building a tree in the cache leaves its build beside the tree's
    cache name, never under it; the next publish into that directory removes the build."""
    cache_dir = tmp_path / "cache"
    out, _ = _helper_same_tree_twice(tmp_path)
    tree = cache.tree_path(
        cache_dir, cache.hash_directory(out, view=disk.DISK, published=None)["record"]["hash"]
    )
    process = multiprocessing.get_context("spawn").Process(
        target=_helper_crash_during_tree_build, args=(out, cache_dir)
    )
    process.start()
    process.join(timeout=60)

    assert process.exitcode == 73
    assert not tree.exists()
    left = _helper_entries(tree.parent)
    assert len(left) == 1 and left[0].startswith(cache._CACHE_TEMP_PREFIX), "the killed build"
    # The sweep of one prefix directory runs at most once per _CACHE_SWEEP_INTERVAL.
    os.utime(tree.parent / cache._PREFIX_LOCK, (0, 0))

    cache.save_to_cache(out, cache_dir, checkout_mode=cache.CheckoutMode.SYMLINK)

    assert out.resolve() == tree.resolve()
    assert _helper_entries(tree.parent) == sorted([tree.name, cache._tree_layout_marker(tree).name])


def _helper_publish_tree_unseen(
    src: pathlib.Path,
    tree: pathlib.Path,
    hashed: listing.HashedDirectory,
    cache_dir: pathlib.Path,
    unseen_pid: int,
    built: Event,
    release: Event,
) -> None:
    """Publish ``tree`` as a process the caller cannot see: one whose PID, from the caller's PID
    namespace or host, belongs to no running process. It pauses once its build is complete,
    before renaming it into place, until ``release`` is set."""
    os.getpid = lambda: unseen_pid
    real_rename = pathlib.Path.rename

    def _pause_then_rename(self: pathlib.Path, target: str | os.PathLike[str]) -> pathlib.Path:
        if pathlib.Path(target) == tree:
            built.set()
            assert release.wait(60)
        return real_rename(self, target)

    pathlib.Path.rename = _pause_then_rename
    cache._publish_tree(src, tree, hashed["listing"], cache_dir)


def test_symlink_tree_publish_keeps_a_live_publishers_copy_it_cannot_see(
    tmp_path: pathlib.Path,
) -> None:
    """A publisher in another PID namespace (a bwrap or `unshare --pid` sandbox), or on another
    host sharing the cache, has a PID this process sees as dead. Another tree published into the
    same prefix directory meanwhile leaves its copy alone, and its tree is published whole."""
    cache_dir = tmp_path / "cache"
    prefix = cache_dir / "ab"
    prefix.mkdir(parents=True)
    src = tmp_path / "theirs"
    for i in range(200):
        (src / f"d{i % 10}").mkdir(parents=True, exist_ok=True)
        (src / f"d{i % 10}" / f"f{i}.txt").write_text(f"{i}\n")
    theirs = cache.hash_directory(src, view=disk.DISK, published=None)
    ours_src, _ = _helper_same_tree_twice(tmp_path)
    ours = cache.hash_directory(ours_src, view=disk.DISK, published=None)
    ctx = multiprocessing.get_context("spawn")
    exited = ctx.Process(target=int)
    exited.start()
    exited.join(timeout=60)
    with ctx.Manager() as manager:
        built, release = manager.Event(), manager.Event()
        publisher = ctx.Process(
            target=_helper_publish_tree_unseen,
            args=(src, prefix / "cdef0123456789", theirs, cache_dir, exited.pid) + (built, release),
        )
        publisher.start()
        assert built.wait(60)
        cache._publish_tree(ours_src, prefix / "99990123456789", ours["listing"], cache_dir)
        release.set()
        publisher.join(timeout=60)

    assert publisher.exitcode == 0
    assert (
        cache.hash_directory(prefix / "cdef0123456789", view=disk.DISK, published=None)["record"]
        == theirs["record"]
    )
    assert (
        cache.hash_directory(prefix / "99990123456789", view=disk.DISK, published=None)["record"]
        == ours["record"]
    )
    assert not [p for p in prefix.iterdir() if p.name.startswith(cache._CACHE_TEMP_PREFIX)]


def _helper_tree_with_files_missing(
    tmp_path: pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path, DirHash]:
    """A SYMLINK cache tree as an older pivot left it when killed while copying it straight to its
    cache name: one file missing, one cut short, no layout marker. Its file objects are cached."""
    cache_dir = tmp_path / "cache"
    out = tmp_path / "out"
    out.mkdir()
    for name in ("a.txt", "b.txt", "c.txt"):
        (out / name).write_text(f"{name} " * 100)
    output_hash = cache.save_to_cache(out, cache_dir, checkout_mode=cache.CheckoutMode.COPY)
    assert is_dir_hash(output_hash)
    tree = cache.tree_path(cache_dir, output_hash["hash"])
    tree.mkdir(parents=True)
    (tree / "a.txt").write_text("a.txt " * 100)
    (tree / "b.txt").write_text("b.txt ")
    shutil.rmtree(out)
    return cache_dir, tree, output_hash


def test_symlink_restore_goes_file_by_file_past_a_tree_left_with_files_missing(
    tmp_path: pathlib.Path,
) -> None:
    """A restore's supplied listing may be forged, so it never repairs an unmarked tree; it
    restores from the individual objects instead."""
    cache_dir, tree, output_hash = _helper_tree_with_files_missing(tmp_path)
    out = tmp_path / "out"

    assert cache.restore_from_cache(
        out, output_hash, cache_dir, checkout_modes=[cache.CheckoutMode.SYMLINK]
    )

    assert not out.is_symlink()
    assert (
        cache.hash_directory(out, cache_dir=cache_dir, view=disk.DISK, published=None)["record"]
        == output_hash
    )
    assert not (tree / "c.txt").exists()
    assert not cache._tree_layout_marker(tree).exists()


def test_symlink_restore_reports_a_cache_miss_past_a_tree_missing_an_object(
    tmp_path: pathlib.Path,
) -> None:
    """With a missing file's object gone too, neither the tree nor the file objects can restore
    the output; the restore reports a cache miss instead of symlinking to the tree."""
    cache_dir, tree, output_hash = _helper_tree_with_files_missing(tmp_path)
    members = _helper_cached_listing(cache_dir, output_hash)
    c_hash = next(e["hash"] for e in members["files"] if e["relpath"] == "c.txt")
    cache.get_cache_path(cache_dir, c_hash).unlink()
    out = tmp_path / "out"

    assert not cache.restore_from_cache(
        out, output_hash, cache_dir, checkout_modes=[cache.CheckoutMode.SYMLINK]
    )

    assert not out.exists()
    assert not cache._tree_layout_marker(tree).exists()


@pytest.mark.parametrize("refused", [False, True], ids=["links_allowed", "links_refused"])
def test_missing_cache_objects_reads_a_whole_tree_where_the_restore_starts_from_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, refused: bool
) -> None:
    """A directory's whole tree in the cache, complete and marked, whose member b.txt's object
    is gone, restored with SYMLINK, HARDLINK and COPY. With links into the cache allowed, the
    restore links the tree as it is, so nothing is missing and it brings the directory back.
    Where this process could not register in the cache (``cache.refuse_links_from``), the
    restore links nothing and copies each file, and lacks b.txt's object: the restore fails and
    ``missing_cache_objects`` names that object, where pivot 0.10.4 read the tree as complete
    and named nothing, so `pivot get` downloaded nothing and `checkout --force` named no missing
    object."""
    monkeypatch.setattr(cache, "_UNREGISTERED_ROOTS", dict[str, str]())
    cache_root = tmp_path / "cache"
    cache_dir = cache_root / "files"
    twin = tmp_path / "twin"
    twin.mkdir()
    (twin / "a.txt").write_text("a")
    (twin / "b.txt").write_text("b")
    modes = [cache.CheckoutMode.SYMLINK, cache.CheckoutMode.HARDLINK, cache.CheckoutMode.COPY]
    output_hash = cache.save_to_cache(twin, cache_dir, checkout_modes=modes)
    assert is_dir_hash(output_hash)
    tree = cache.tree_path(cache_dir, output_hash["hash"])
    assert twin.resolve() == tree.resolve(), "a SYMLINK commit links the whole tree"
    members = _helper_cached_listing(cache_dir, output_hash)
    b_hash = next(entry["hash"] for entry in members["files"] if entry["relpath"] == "b.txt")
    cache.get_cache_path(cache_dir, b_hash).unlink()
    if refused:
        cache.refuse_links_from(cache_root, (cache_root,))
    out = tmp_path / "out"

    missing = cache.missing_cache_objects(output_hash, members, cache_dir, modes)
    restored = cache.restore_from_cache(
        out, output_hash, cache_dir, checkout_modes=modes, members=members
    )

    assert missing == ([b_hash] if refused else [])
    assert restored is not refused
    if refused:
        assert not out.exists()
    else:
        assert out.resolve() == tree.resolve(), "the restore links the tree as it is"


@pytest.mark.parametrize(
    "old_suffix",
    [
        pytest.param(".layout-checked", id="pivot-0.3.4-layout-checked"),
        pytest.param(".verified", id="pivot-0.5.11-size-checked"),
    ],
)
def test_symlink_restore_goes_file_by_file_past_a_tree_an_older_pivot_marked(
    tmp_path: pathlib.Path, old_suffix: str
) -> None:
    """An old empty marker does not hold canonical listing bytes, so a restore leaves its tree
    alone and restores each file object."""
    cache_dir, tree, output_hash = _helper_tree_with_files_missing(tmp_path)
    old_mark = tree.with_name(tree.name + old_suffix)
    old_mark.touch()
    out = tmp_path / "out"

    assert cache.restore_from_cache(
        out, output_hash, cache_dir, checkout_modes=[cache.CheckoutMode.SYMLINK]
    )

    assert not out.is_symlink()
    assert (
        cache.hash_directory(out, cache_dir=cache_dir, view=disk.DISK, published=None)["record"]
        == output_hash
    )
    assert old_mark.exists()
    assert not cache._tree_layout_marker(tree).exists()


def test_symlink_restore_goes_file_by_file_past_stale_bytes_in_an_old_marked_tree(
    tmp_path: pathlib.Path,
) -> None:
    """A tree with a size-only old mark is not trusted, even when stale bytes keep the recorded
    size: restore copies the verified file objects and leaves the old tree alone."""
    cache_dir, tree, output_hash = _helper_tree_with_files_missing(tmp_path)
    (tree / "b.txt").write_text("b.txt " * 100)
    (tree / "c.txt").write_text("C.TXT " * 100)
    old_mark = tree.with_name(tree.name + ".verified")
    old_mark.touch()
    out = tmp_path / "out"

    assert cache.restore_from_cache(
        out, output_hash, cache_dir, checkout_modes=[cache.CheckoutMode.SYMLINK]
    )

    assert not out.is_symlink()
    assert (out / "c.txt").read_text() == "c.txt " * 100
    assert (tree / "c.txt").read_text() == "C.TXT " * 100
    assert old_mark.exists()
    assert not cache._tree_layout_marker(tree).exists()


def test_symlink_restore_records_file_by_file_bytes_not_stale_same_size_bytes(
    tmp_path: pathlib.Path,
) -> None:
    """A restore through an unmarked tree with a same-size stale member does not trust or repair
    the tree. It restores file by file, so every recorded hash vouches for the bytes on disk."""
    cache_dir, tree, output_hash = _helper_tree_with_files_missing(tmp_path)
    (tree / "b.txt").write_text("b.txt " * 100)
    (tree / "c.txt").write_text("C.TXT " * 100)  # stale bytes of the recorded size, tree unmarked
    assert not cache._tree_layout_marker(tree).exists()
    out = tmp_path / "out"
    recorded = list[tuple[pathlib.Path, os.stat_result, str]]()

    assert cache.restore_from_cache(
        out,
        output_hash,
        cache_dir,
        checkout_modes=[cache.CheckoutMode.SYMLINK],
        recorded=recorded,
    )

    assert (out / "c.txt").read_text() == "c.txt " * 100
    assert not out.is_symlink()
    assert (
        cache.hash_directory(out, cache_dir=cache_dir, view=disk.DISK, published=None)["record"]
        == output_hash
    )
    recorded_names = {path.name for path, _, _ in recorded}
    assert recorded_names == {"a.txt", "b.txt", "c.txt"}, recorded_names
    with state.StateDB(tmp_path / "state") as state_db:
        state_db.save_many(recorded)
    with state.StateDB(tmp_path / "state", readonly=True) as state_db:
        for name in ("a.txt", "b.txt", "c.txt"):
            member = out / name
            assert state_db.get(member, member.stat()) == cache.hash_file(member)[0], (
                f"{name}'s recorded hash vouches for the bytes it now holds, not stale bytes"
            )


def test_symlink_restore_goes_file_by_file_past_a_tree_with_a_file_cut_short(
    tmp_path: pathlib.Path,
) -> None:
    """A tree holding a cut-short member has no canonical mark, so restore does not repair it."""
    cache_dir, tree, output_hash = _helper_tree_with_files_missing(tmp_path)
    (tree / "c.txt").write_text("c.txt " * 100)
    out = tmp_path / "out"

    assert cache.restore_from_cache(
        out, output_hash, cache_dir, checkout_modes=[cache.CheckoutMode.SYMLINK]
    )

    assert not out.is_symlink()
    assert (
        cache.hash_directory(out, cache_dir=cache_dir, view=disk.DISK, published=None)["record"]
        == output_hash
    )


def test_symlink_restore_goes_file_by_file_past_a_damaged_tree_it_cannot_lock(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A damaged tree this user can neither lock nor so repair (another user's, in a shared
    cache) is not used: the output is restored file by file from the cached objects, and the
    tree is left unmarked."""
    cache_dir, tree, output_hash = _helper_tree_with_files_missing(tmp_path)
    real_open = cache._open_cache_lock

    def _tree_lock_not_writable(path: pathlib.Path) -> int:
        if path.name.endswith(cache._TREE_LOCK_SUFFIX) and path.name != cache._PREFIX_LOCK:
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
        return real_open(path)

    monkeypatch.setattr(cache, "_open_cache_lock", _tree_lock_not_writable)
    out = tmp_path / "out"

    assert cache.restore_from_cache(
        out, output_hash, cache_dir, checkout_modes=[cache.CheckoutMode.SYMLINK]
    )

    assert not out.is_symlink()
    assert (
        cache.hash_directory(out, cache_dir=cache_dir, view=disk.DISK, published=None)["record"]
        == output_hash
    )
    assert not (tree / "c.txt").exists()
    assert not cache._tree_layout_marker(tree).exists()


def test_symlink_commit_repairs_a_tree_that_lost_a_file_while_it_was_copied(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tree build that loses a file before it is renamed into place (a sweep on another host
    whose flock is not coherent with this one's) is not marked complete; the commit then checks
    the tree and repairs it from the file objects, linking the lost file back to its object,
    before it symlinks the output to it."""
    out, _ = _helper_same_tree_twice(tmp_path)
    cache_dir = tmp_path / "cache"
    real_rename = pathlib.Path.rename

    def _lose_a_file_then_rename(
        self: pathlib.Path, target: str | os.PathLike[str]
    ) -> pathlib.Path:
        if self.name.startswith(cache._CACHE_TEMP_PREFIX):  # the tree, built but not renamed
            (self / "sub" / "f.txt").unlink()
        return real_rename(self, target)

    monkeypatch.setattr(pathlib.Path, "rename", _lose_a_file_then_rename)

    output_hash = cache.save_to_cache(out, cache_dir, checkout_mode=cache.CheckoutMode.SYMLINK)

    tree = cache.tree_path(cache_dir, output_hash["hash"])
    assert out.resolve() == tree.resolve()
    assert (tree / "sub" / "f.txt").read_text() == "same"
    assert (
        cache.hash_directory(out, cache_dir=cache_dir, view=disk.DISK, published=None)["record"]
        == output_hash
    )
    assert cache._tree_layout_marker(tree).exists()
    lost_object = cache.get_cache_path(cache_dir, xxhash.xxh64(b"same").hexdigest())
    assert os.lstat(tree / "sub" / "f.txt").st_ino == os.lstat(lost_object).st_ino


def test_symlink_tree_refuses_forged_listing_bytes_that_share_its_xxh64_name(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tree marker contains the canonical listing bytes, not only their XXH64 path. A forged
    listing can share that short hash but cannot select the tree unless its bytes match the mark."""
    source = tmp_path / "source"
    source.mkdir()
    (source / "a.txt").write_text("a")
    cache_dir = tmp_path / "cache"
    output_hash = cache.save_to_cache(source, cache_dir, checkout_mode=cache.CheckoutMode.SYMLINK)
    assert is_dir_hash(output_hash)
    members = _helper_cached_listing(cache_dir, output_hash)
    tree = cache.tree_path(cache_dir, output_hash["hash"])
    canonical = listing.encode(members)
    assert cache._tree_layout_marker(tree).read_bytes() == canonical
    forged = canonical.replace(b"a.txt", b"b.txt")

    def forged_encoding(_members: listing.DirListing) -> bytes:
        return forged

    monkeypatch.setattr(listing, "encode", forged_encoding)

    assert not cache._ensure_tree_complete(tree, members, cache_dir, repair=False, prediction=None)
    assert not cache._ensure_tree_complete(tree, members, cache_dir, repair=True, prediction=None)
    assert cache._tree_layout_marker(tree).read_bytes() == canonical


def _helper_hash_target(tmp_path: pathlib.Path, what: str) -> pathlib.Path:
    """A file, or a directory holding one file, to hash."""
    target = tmp_path / "target"
    if what == "file":
        target.write_bytes(b"content")
    else:
        target.mkdir()
        (target / "a.txt").write_bytes(b"content")
    return target


def _helper_hash(target: pathlib.Path, what: str, state_db: state.StateDB | None = None) -> str:
    if what == "file":
        return cache.hash_file(target, state_db)[0]
    return cache.hash_directory(target, state_db, view=disk.DISK, published=None)["record"]["hash"]


@pytest.mark.parametrize("what", ["file", "directory"])
def test_hashing_with_a_writable_state_database_never_fails_on_its_save(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, what: str
) -> None:
    """`hash_file` and `hash_directory` save what they read to a writable StateDB at once; that
    save is best-effort, so a write that fails (here a full map) leaves the hash to return."""
    target = _helper_hash_target(tmp_path, what)
    expected = _helper_hash(target, what)

    def full_save_many(*_: object, **__: object) -> None:
        raise state.DatabaseFullError("state database is full")

    monkeypatch.setattr(state.StateDB, "save_many", full_save_many)
    with state.StateDB(tmp_path / "state") as state_db:
        found = _helper_hash(target, what, state_db)

    assert found == expected


@pytest.mark.parametrize("what", ["file", "directory"])
def test_a_best_effort_save_waits_at_most_the_best_effort_timeout(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, what: str
) -> None:
    """`hash_file`'s and `hash_directory`'s save-on-read waits at most `_WRITE_BACK_TIMEOUT` for
    the write lock, as `save_best_effort` does, then drops the save, instead of stalling the
    command for the database's own 30 s."""
    target = _helper_hash_target(tmp_path, what)
    expected = _helper_hash(target, what)
    waited = list[float]()

    def busy_write_lock(_self: state.StateDB, *, timeout: float) -> None:
        waited.append(timeout)
        raise exceptions.PivotDBWriteTimeoutError("another process holds the write lock")

    monkeypatch.setattr(state.StateDB, "_write_transaction", busy_write_lock)
    with state.StateDB(tmp_path / "state") as state_db:
        found = _helper_hash(target, what, state_db)

    assert found == expected
    assert waited == [state._WRITE_BACK_TIMEOUT]


def test_hardlink_no_op_check_compares_the_device_too(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A workspace file holding other bytes but whose inode number equals the cache object's, on
    another device, is a different file. The HARDLINK no-op check must not keep the stale bytes
    and record the cached hash for them; it replaces the file."""
    content = b"cached bytes"
    cache_dir = tmp_path / "cache"
    src = tmp_path / "src.bin"
    src.write_bytes(content)
    file_hash = cache.hash_file(src)[0]
    cache_object = cache.get_cache_path(cache_dir, file_hash)
    cache.copy_to_cache(src, cache_object)
    out = tmp_path / "out.csv"
    out.write_bytes(b"stale bytes!")
    object_inode = cache_object.stat().st_ino
    real_stat = pathlib.Path.stat

    def same_inode_on_another_device(
        self: pathlib.Path, *, follow_symlinks: bool = True
    ) -> os.stat_result:
        found = real_stat(self, follow_symlinks=follow_symlinks)
        if self != out:
            return found
        fields = list(found)
        fields[stat.ST_INO] = object_inode
        fields[stat.ST_DEV] = found.st_dev + 1
        return os.stat_result(fields)

    monkeypatch.setattr(pathlib.Path, "stat", same_inode_on_another_device)
    recorded = list[tuple[pathlib.Path, os.stat_result, str]]()
    assert cache.restore_from_cache(
        out,
        FileHash(hash=file_hash, isexec=False),
        cache_dir,
        checkout_modes=[cache.CheckoutMode.HARDLINK, cache.CheckoutMode.COPY],
        recorded=recorded,
    )
    monkeypatch.undo()

    assert out.read_bytes() == content, "the stale file was replaced"
    assert [(path, recorded_hash) for path, _, recorded_hash in recorded] == [(out, file_hash)]


def test_a_concurrent_sweep_cannot_drop_a_mark_a_check_reported(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`_mark_tree` stages the marker in the tree's prefix directory under that directory's shared
    lock (`_staging_in`), so a concurrent sweep (another process taking the lock exclusively)
    cannot run while the marker is staged, and a tree `_ensure_tree_complete` reports complete
    keeps its mark."""
    source = tmp_path / "source"
    source.mkdir()
    (source / "a.txt").write_bytes(b"AAAA")
    cache_dir = tmp_path / "cache"
    output_hash = cache.save_to_cache(source, cache_dir, checkout_mode=cache.CheckoutMode.SYMLINK)
    assert is_dir_hash(output_hash)
    members = _helper_cached_listing(cache_dir, output_hash)
    tree = cache.tree_path(cache_dir, output_hash["hash"])
    marker = cache._tree_layout_marker(tree)
    marker.unlink()
    prefix_dir = tree.parent
    real_replace = os.replace
    sweeps = list[bool]()

    def replace_after_a_concurrent_sweep(
        src: str | os.PathLike[str], dst: str | os.PathLike[str]
    ) -> None:
        if pathlib.Path(dst) == marker:
            fd = os.open(prefix_dir / cache._PREFIX_LOCK, os.O_RDWR | os.O_CREAT, 0o666)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                sweeps.append(False)
            else:
                cache._sweep_cache_temps(prefix_dir)
                sweeps.append(True)
            finally:
                os.close(fd)
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", replace_after_a_concurrent_sweep)
    assert cache._ensure_tree_complete(tree, members, cache_dir, repair=False, prediction=None)
    monkeypatch.undo()

    assert marker.read_bytes() == listing.encode(members), "the reported mark is in place"
    assert sweeps == [False], "no sweep took the prefix lock while the marker was staged"


def test_a_repair_whose_result_differs_from_the_listing_is_not_marked(
    tmp_path: pathlib.Path,
) -> None:
    """After a commit repairs an unmarked tree, the tree is hashed again and its listing bytes
    must equal the commit's before the tree is marked. A cache object holding other bytes than
    its name (a corrupt object) is copied in by the repair; the tree is then left unmarked rather
    than vouched for."""
    cache_dir, tree, output_hash = _helper_tree_with_files_missing(tmp_path)
    members = _helper_cached_listing(cache_dir, output_hash)
    c_hash = next(e["hash"] for e in members["files"] if e["relpath"] == "c.txt")
    c_object = cache.get_cache_path(cache_dir, c_hash)
    c_object.chmod(0o644)
    c_object.write_text("not the bytes its name says")

    assert not cache._ensure_tree_complete(tree, members, cache_dir, repair=True, prediction=None)

    assert not cache._tree_layout_marker(tree).exists()


def _helper_damaged_tree(root: pathlib.Path, files: int) -> tuple[pathlib.Path, DirHash]:
    """A flat tree of ``files`` cached files as an older pivot left it: every file but one
    missing, a read-only root, no mark. Return the cache dir and the output's hash."""
    cache_dir = root / "cache"
    src = root / "src"
    src.mkdir()
    for i in range(files):
        (src / f"f{i:03d}.txt").write_text(f"file {i}\n" * 50)
    output_hash = cache.save_to_cache(src, cache_dir, checkout_mode=cache.CheckoutMode.COPY)
    assert is_dir_hash(output_hash)
    tree = cache.tree_path(cache_dir, output_hash["hash"])
    tree.mkdir(parents=True)
    shutil.copy2(src / "f000.txt", tree / "f000.txt")
    (tree / "f000.txt").chmod(0o444)
    tree.chmod(0o555)
    return cache_dir, output_hash


def _helper_restore_at_barrier(
    out: pathlib.Path, output_hash: DirHash, cache_dir: pathlib.Path, barrier: Barrier
) -> str:
    barrier.wait()
    try:
        restored = cache.restore_from_cache(
            out, output_hash, cache_dir, checkout_modes=[cache.CheckoutMode.SYMLINK]
        )
    except OSError as e:
        return f"{type(e).__name__}: {e}"
    return "ok" if restored else "not restored"


def test_concurrent_restores_go_file_by_file_past_one_damaged_tree(tmp_path: pathlib.Path) -> None:
    """Concurrent restores leave an unmarked tree untouched and independently restore the
    verified file objects, so no supplied listing can repair shared cache state."""
    n_procs = 8
    ctx = multiprocessing.get_context("spawn")
    with ctx.Manager() as manager, ctx.Pool(n_procs) as pool:
        for r in range(3):
            root = tmp_path / f"round{r}"
            root.mkdir()
            cache_dir, output_hash = _helper_damaged_tree(root, 400)
            tree = cache.tree_path(cache_dir, output_hash["hash"])
            barrier = manager.Barrier(n_procs, timeout=60)
            results = pool.starmap(
                _helper_restore_at_barrier,
                [(root / f"out{i}", output_hash, cache_dir, barrier) for i in range(n_procs)],
            )

            assert results == ["ok"] * n_procs
            assert [p.name for p in tree.iterdir()] == ["f000.txt"]
            assert not cache._tree_layout_marker(tree).exists()
            for i in range(n_procs):
                assert (
                    cache.hash_directory(
                        root / f"out{i}",
                        cache_dir=cache_dir,
                        view=disk.DISK,
                        published=None,
                    )["record"]
                    == output_hash
                )


def _helper_repair_at_barrier(
    tree: pathlib.Path, members: listing.DirListing, cache_dir: pathlib.Path, barrier: Barrier
) -> str:
    barrier.wait()
    try:
        complete = cache._ensure_tree_complete(
            tree, members, cache_dir, repair=True, prediction=None
        )
    except OSError as e:
        return f"{type(e).__name__}: {e}"
    return "ok" if complete else "not complete"


def test_concurrent_commits_repair_one_damaged_tree_once(tmp_path: pathlib.Path) -> None:
    """Several processes committing one output through one damaged tree with a read-only root
    (each the commit's `_ensure_tree_complete(..., repair=True)`) repair it one at a time: each
    succeeds, the tree ends exactly what its listing records, marked, its root read-only again,
    with no repair's temporary file left inside it."""
    n_procs = 8
    ctx = multiprocessing.get_context("spawn")
    with ctx.Manager() as manager, ctx.Pool(n_procs) as pool:
        for r in range(3):
            root = tmp_path / f"round{r}"
            root.mkdir()
            cache_dir, output_hash = _helper_damaged_tree(root, 400)
            members = _helper_cached_listing(cache_dir, output_hash)
            tree = cache.tree_path(cache_dir, output_hash["hash"])
            barrier = manager.Barrier(n_procs, timeout=60)
            results = pool.starmap(
                _helper_repair_at_barrier,
                [(tree, members, cache_dir, barrier) for _ in range(n_procs)],
            )

            assert results == ["ok"] * n_procs
            assert sorted(p.name for p in tree.iterdir()) == sorted(
                e["relpath"] for e in members["files"]
            )
            assert (
                cache.hash_directory(tree, view=disk.DISK, published=None)["record"] == output_hash
            )
            assert cache._tree_layout_marker(tree).read_bytes() == listing.encode(members)
            assert tree.stat().st_mode & 0o777 == 0o555


def _helper_hashed_tree(src: pathlib.Path) -> listing.HashedDirectory:
    (src / "sub").mkdir(parents=True)
    (src / "sub" / "f.txt").write_text(f"{src.name}\n")
    return cache.hash_directory(src, view=disk.DISK, published=None)


def test_tree_publish_uses_a_prefix_lock_this_user_cannot_write(tmp_path: pathlib.Path) -> None:
    """A shared cache directory can hold lock files another user created, which this user can
    read but not write. A tree publish into that directory still works: a lock file this user
    cannot write is locked read-only."""
    cache_dir = tmp_path / "cache"
    prefix = cache_dir / "ab"
    first, second = tmp_path / "first", tmp_path / "second"
    first_hashed = _helper_hashed_tree(first)
    cache._publish_tree(first, prefix / "00000000000001", first_hashed["listing"], cache_dir)
    for lock in prefix.glob("*.lock"):
        lock.chmod(0o444)

    second_hashed = _helper_hashed_tree(second)
    cache._publish_tree(second, prefix / "00000000000002", second_hashed["listing"], cache_dir)

    assert (
        cache.hash_directory(prefix / "00000000000002", view=disk.DISK, published=None)["record"]
        == second_hashed["record"]
    )


def test_prefix_lock_is_writable_by_whoever_can_write_its_directory(
    tmp_path: pathlib.Path,
) -> None:
    """The lock file a publish creates carries its directory's write bits, so every user who
    can create entries in a shared prefix directory can also take its exclusive lock (NFS locks
    exclusively only a file opened for writing)."""
    cache_dir = tmp_path / "cache"
    prefix = cache_dir / "ab"
    prefix.mkdir(parents=True)
    prefix.chmod(0o777)
    src = tmp_path / "src"
    hashed = _helper_hashed_tree(src)

    cache._publish_tree(src, prefix / "00000000000001", hashed["listing"], cache_dir)

    (lock,) = prefix.glob("*.lock")
    assert lock.stat().st_mode & 0o777 == 0o666


def test_sweep_reports_and_skips_a_temporary_entry_it_cannot_remove(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A temporary tree another user's killed pivot left cannot be removed; the sweep reports it
    and the publish goes on."""
    cache_dir = tmp_path / "cache"
    prefix = cache_dir / "ab"
    stuck = prefix / f"{cache._CACHE_TEMP_PREFIX}theirs"
    (stuck / "sub").mkdir(parents=True)
    real_clear = removal.clear_path

    def _clear_unless_theirs(path: pathlib.Path) -> None:
        if path == stuck:
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path / "sub"))
        real_clear(path)

    monkeypatch.setattr(removal, "clear_path", _clear_unless_theirs)
    src = tmp_path / "src"
    hashed = _helper_hashed_tree(src)

    with caplog.at_level(logging.WARNING, logger="pivot.storage.cache"):
        cache._publish_tree(src, prefix / "00000000000001", hashed["listing"], cache_dir)

    assert (
        cache.hash_directory(prefix / "00000000000001", view=disk.DISK, published=None)["record"]
        == hashed["record"]
    )
    assert stuck.is_dir()
    assert str(stuck) in caplog.text


def _helper_crash_during_object_copy(src: pathlib.Path, cache_path: pathlib.Path) -> None:
    """Simulate a kill while copying a file into the cache."""
    real_copy = regular_file.copy_open_file

    def _copy_and_crash(
        opened: io.FileIO, source: str | os.PathLike[str], dest: str | os.PathLike[str]
    ) -> NoReturn:
        real_copy(opened, source, dest)
        os._exit(73)

    regular_file.copy_open_file = _copy_and_crash
    cache.copy_to_cache(src, cache_path)


def test_copy_to_cache_removes_a_killed_copy_beside_its_objects(tmp_path: pathlib.Path) -> None:
    """A process killed while copying a file into the cache leaves its temporary file in the
    prefix directory; a later copy into that directory removes it."""
    src = tmp_path / "out.txt"
    src.write_text("content")
    prefix = tmp_path / "cache" / "ab"
    process = multiprocessing.get_context("spawn").Process(
        target=_helper_crash_during_object_copy, args=(src, prefix / "00000000000001")
    )
    process.start()
    process.join(timeout=60)
    assert process.exitcode == 73
    assert [n[: len(cache._CACHE_TEMP_PREFIX)] for n in _helper_entries(prefix)] == [
        cache._CACHE_TEMP_PREFIX
    ]
    # The sweep of one prefix directory runs at most once per _CACHE_SWEEP_INTERVAL.
    os.utime(prefix / cache._PREFIX_LOCK, (0, 0))

    cache.copy_to_cache(src, prefix / "00000000000002")

    assert _helper_entries(prefix) == ["00000000000002"]


def test_sweep_removes_an_older_pivots_temporary_files_once_untouched_for_an_hour(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An older pivot made its temporaries without the lock, so one may belong to a copy still
    running: it is removed only once untouched for the sweep interval."""
    src = tmp_path / "out.txt"
    src.write_text("content")
    prefix = tmp_path / "cache" / "ab"
    prefix.mkdir(parents=True)
    legacy = ["tmpk3j2h1g0.tmp", ".pivot_download_x9y8z7"]
    for name in legacy:
        (prefix / name).write_text("partial")

    cache.copy_to_cache(src, prefix / "00000000000001")
    assert _helper_entries(prefix) == sorted([*legacy, "00000000000001"])

    os.utime(prefix / cache._PREFIX_LOCK, (0, 0))
    later = time.time() + 2 * cache._CACHE_SWEEP_INTERVAL
    monkeypatch.setattr(time, "time", lambda: later)
    cache.copy_to_cache(src, prefix / "00000000000002")

    assert _helper_entries(prefix) == ["00000000000001", "00000000000002"]


def test_sweep_skips_an_older_pivots_temporary_file_that_vanishes(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """An older pivot sharing the cache renames its temporary file into place whenever its copy
    is done, so the file can vanish between the sweep listing it and looking at it; the sweep
    moves on without asking anyone to remove it, and the copy is published."""
    src = tmp_path / "out.txt"
    src.write_text("content")
    prefix = tmp_path / "cache" / "ab"
    prefix.mkdir(parents=True)
    legacy = prefix / "tmpk3j2h1g0.tmp"
    legacy.write_text("partial")
    real_scandir = os.scandir
    renamed = list[bool]()

    def _list_then_rename_away(path: Any) -> Any:
        if path != prefix or renamed:
            return real_scandir(path)
        with real_scandir(path) as listing:
            entries = list(listing)
        legacy.rename(prefix / "0000000000000f")
        renamed.append(True)
        return iter(entries)

    monkeypatch.setattr(os, "scandir", _list_then_rename_away)

    with caplog.at_level(logging.WARNING, logger="pivot.storage.cache"):
        cache.copy_to_cache(src, prefix / "00000000000001")

    assert renamed == [True], "the sweep listed the directory"
    assert _helper_entries(prefix) == ["00000000000001", "0000000000000f"]
    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING] == []


@pytest.mark.parametrize("flock_errno", [errno.ENOLCK, errno.ENOSYS, errno.EOPNOTSUPP])
def test_cache_writes_go_on_where_the_filesystem_refuses_flock(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, flock_errno: int
) -> None:
    """A cache on a filesystem that refuses flock() (Lustre without `flock`, an NFS mount whose
    lock manager does not answer) still takes new file objects and SYMLINK trees: nothing there
    can take the exclusive lock to sweep, so staging goes on without the shared one."""

    def _refuse(fd: int, operation: int) -> None:
        raise OSError(flock_errno, os.strerror(flock_errno))

    monkeypatch.setattr(fcntl, "flock", _refuse)
    src = tmp_path / "out.txt"
    src.write_text("content")
    cache_path = tmp_path / "cache" / "ab" / "00000000000001"
    out, _ = _helper_same_tree_twice(tmp_path)

    cache.copy_to_cache(src, cache_path)
    output_hash = cache.save_to_cache(
        out, tmp_path / "cache", checkout_mode=cache.CheckoutMode.SYMLINK
    )

    assert cache_path.read_text() == "content"
    tree = cache.tree_path(tmp_path / "cache", output_hash["hash"])
    assert out.resolve() == tree.resolve()
    assert (
        cache.hash_directory(out, cache_dir=tmp_path / "cache", view=disk.DISK, published=None)[
            "record"
        ]
        == output_hash
    )


def test_cache_write_raises_a_flock_failure_that_is_not_a_refusal(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only a filesystem's refusal of flock() is passed over; any other failure of the shared
    lock is raised, and nothing is published."""
    real_flock = fcntl.flock

    def _shared_fails(fd: int, operation: int) -> None:
        if operation == fcntl.LOCK_SH:
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        real_flock(fd, operation)

    monkeypatch.setattr(fcntl, "flock", _shared_fails)
    src = tmp_path / "out.txt"
    src.write_text("content")
    cache_path = tmp_path / "cache" / "ab" / "00000000000001"

    with pytest.raises(OSError, match="Input/output error"):
        cache.copy_to_cache(src, cache_path)

    assert not cache_path.exists()


# === _make_writable_and_retry Tests ===


def test_make_writable_and_retry_makes_parent_writable(tmp_path: pathlib.Path) -> None:
    """_make_writable_and_retry makes parent directory writable before retrying."""
    # Create a read-only directory with a file
    ro_dir = tmp_path / "readonly"
    ro_dir.mkdir()
    test_file = ro_dir / "file.txt"
    test_file.write_text("content")

    # Make directory read-only (can't delete files inside)
    os.chmod(ro_dir, 0o555)

    try:
        # Should make parent writable and allow deletion
        def mock_unlink(path: str) -> None:
            pathlib.Path(path).unlink()

        # The retry should succeed after chmod
        removal._make_writable_and_retry(mock_unlink, str(test_file), OSError("test"))
        assert not test_file.exists()
    finally:
        # Cleanup
        os.chmod(ro_dir, 0o755)


def test_make_writable_and_retry_handles_directory(tmp_path: pathlib.Path) -> None:
    """_make_writable_and_retry handles read-only directories."""
    # Create a read-only directory
    ro_dir = tmp_path / "readonly_dir"
    ro_dir.mkdir()
    os.chmod(ro_dir, 0o555)

    try:
        call_count = 0

        def mock_rmdir(path: str) -> None:
            nonlocal call_count
            call_count += 1
            pathlib.Path(path).rmdir()

        # Should make directory writable and allow rmdir
        removal._make_writable_and_retry(mock_rmdir, str(ro_dir), OSError("test"))
        assert call_count == 1
        assert not ro_dir.exists()
    finally:
        if ro_dir.exists():
            os.chmod(ro_dir, 0o755)


def test_make_writable_and_retry_reraises_the_real_error_for_os_open(
    tmp_path: pathlib.Path,
) -> None:
    """shutil.rmtree's fd walk hands os.open to the handler for a directory it cannot enter.
    Retrying it as func(path) would omit the flags argument and raise TypeError; the handler
    raises the real OSError instead, so a caller sees why the removal failed."""
    unreadable = tmp_path / "noread"
    unreadable.mkdir()
    os.chmod(unreadable, 0o000)
    original = PermissionError("cannot open directory")
    try:
        with pytest.raises(OSError) as excinfo:
            removal._make_writable_and_retry(os.open, str(unreadable), original)  # pyright: ignore[reportArgumentType] - shutil.rmtree hands os.open here at runtime; the test exercises that mismatch
        assert excinfo.value is original
    finally:
        os.chmod(unreadable, 0o755)


# === Path Traversal Security Tests ===


# === Symlink Fast Path Tests ===


def test_restore_directory_symlink_fast_path(tmp_path: pathlib.Path) -> None:
    """_restore_directory_from_cache uses symlink fast path when cache dir exists."""

    # Create source directory with files
    src_dir = tmp_path / "source"
    src_dir.mkdir()
    (src_dir / "file1.txt").write_text("content1")
    (src_dir / "sub").mkdir()
    (src_dir / "sub" / "file2.txt").write_text("content2")

    # Create cache directory
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()

    # Save to cache with SYMLINK mode - this creates the cache tree and its listing object.
    dir_hash_info = cache.save_to_cache(
        src_dir, cache_dir, state_db=None, checkout_mode=cache.CheckoutMode.SYMLINK
    )
    assert is_dir_hash(dir_hash_info)
    members = _helper_cached_listing(cache_dir, dir_hash_info)

    # Now src_dir is a symlink - remove it to test restore
    src_dir.unlink()

    # Restore to a different location using SYMLINK mode (should use fast path)
    output_dir = tmp_path / "restored"
    result = cache._restore_directory_from_cache(
        output_dir, dir_hash_info, members, cache_dir, [cache.CheckoutMode.SYMLINK]
    )

    assert result is True
    # Output should be a symlink to cache dir
    assert output_dir.is_symlink()
    # Contents should be accessible
    assert (output_dir / "file1.txt").read_text() == "content1"
    assert (output_dir / "sub" / "file2.txt").read_text() == "content2"


def test_restore_directory_symlink_fallback_on_failure(
    tmp_path: pathlib.Path, mocker: MockerFixture
) -> None:
    """_restore_directory_from_cache falls back to file-by-file when symlink fails."""
    # Create source directory with a file
    src_dir = tmp_path / "source"
    src_dir.mkdir()
    (src_dir / "file.txt").write_text("content")

    # Create cache directory
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()

    # Save to cache with SYMLINK mode - this creates the cache tree and its listing object.
    output_hash = cache.save_to_cache(
        src_dir, cache_dir, state_db=None, checkout_mode=cache.CheckoutMode.SYMLINK
    )
    assert is_dir_hash(output_hash)
    members = _helper_cached_listing(cache_dir, output_hash)

    # Now src_dir is a symlink - remove it to test restore
    src_dir.unlink()

    # Restore to a different location, but make symlink creation fail
    output_dir = tmp_path / "restored"

    # Mock Path.symlink_to to fail, forcing fallback to file-by-file
    original_symlink_to = pathlib.Path.symlink_to

    def failing_symlink_to(self: pathlib.Path, target: pathlib.Path) -> None:
        if "symlink_" in str(self):  # Only fail for temp symlinks
            raise OSError("Simulated symlink failure")
        original_symlink_to(self, target)

    mocker.patch.object(pathlib.Path, "symlink_to", failing_symlink_to)
    result = cache._restore_directory_from_cache(
        output_dir,
        output_hash,
        members,
        cache_dir,
        [cache.CheckoutMode.SYMLINK, cache.CheckoutMode.COPY],
    )

    assert result is True
    # Output should NOT be a symlink (fell back to COPY)
    assert not output_dir.is_symlink()
    # Contents should still be accessible
    assert (output_dir / "file.txt").read_text() == "content"


def test_restore_directory_copy_mode(tmp_path: pathlib.Path) -> None:
    """_restore_directory_from_cache works with COPY mode."""
    import shutil

    # Create source directory with a file
    src_dir = tmp_path / "source"
    src_dir.mkdir()
    (src_dir / "file.txt").write_text("content")

    # Create cache directory
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()

    # Hash and cache individual files (not using SYMLINK mode).
    hashed = cache.hash_directory(src_dir, view=disk.DISK, published=None)
    output_hash = hashed["record"]
    members = hashed["listing"]

    # Cache each listing member individually.
    for entry in members["files"]:
        file_path = src_dir / entry["relpath"]
        cache_path = cache.get_cache_path(cache_dir, entry["hash"])
        cache.copy_to_cache(file_path, cache_path)

    # Remove the source directory
    shutil.rmtree(src_dir)

    # Restore using COPY mode
    output_dir = tmp_path / "restored"
    result = cache._restore_directory_from_cache(
        output_dir, output_hash, members, cache_dir, [cache.CheckoutMode.COPY]
    )

    assert result is True
    # Output should NOT be a symlink
    assert not output_dir.is_symlink()
    # Contents should be accessible
    assert (output_dir / "file.txt").read_text() == "content"


def test_restore_directory_rejects_path_traversal(tmp_path: pathlib.Path) -> None:
    """_restore_directory_from_cache rejects listing members with path traversal."""
    from pivot import exceptions
    from pivot.types import DirManifestEntry

    # Create fake cache dir
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()

    # Create a directory to restore to
    output_dir = tmp_path / "output"

    # Create a malicious listing member with path traversal.
    listing_entry = DirManifestEntry(
        relpath="../../../etc/passwd",  # Path traversal attempt
        hash=xxhash.xxh64(b"fake content").hexdigest(),
        size=100,
        isexec=False,
    )
    members = listing.DirListing(files=[listing_entry], empty_dirs=[])
    malicious_hash = DirHash(hash="a" * cache.XXHASH64_HEX_LENGTH, size=100, nfiles=1)

    # First, create the cache file so we get past the cache-presence check.
    cache_path = cache.get_cache_path(cache_dir, listing_entry["hash"])
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text("fake content")
    os.chmod(cache_path, 0o444)

    # Should raise SecurityValidationError.
    with pytest.raises(exceptions.SecurityValidationError, match="path traversal"):
        cache._restore_directory_from_cache(
            output_dir, malicious_hash, members, cache_dir, [cache.CheckoutMode.COPY]
        )


# === Empty directories ===

_ALL_MODES = [cache.CheckoutMode.HARDLINK, cache.CheckoutMode.SYMLINK, cache.CheckoutMode.COPY]


def _helper_write_pinned_tree(root: pathlib.Path) -> None:
    (root / "sub").mkdir(parents=True)
    (root / "a.txt").write_text("alpha\n")
    (root / "sub" / "b.bin").write_bytes(b"\x00\x01beta")
    os.chmod(root / "sub" / "b.bin", 0o755)


def _helper_add_empty_dirs(root: pathlib.Path) -> None:
    (root / "bundle" / "classifier_source").mkdir(parents=True)
    (root / "sub" / "x" / "y").mkdir(parents=True)


def _helper_dir_set(root: pathlib.Path) -> set[str]:
    """Every directory under root (following root itself if it is a symlink, nothing below)."""
    return {
        str(pathlib.Path(dirpath, name).relative_to(root))
        for dirpath, dirnames, _ in os.walk(root)
        for name in dirnames
        if not pathlib.Path(dirpath, name).is_symlink()
    }


def test_hash_directory_without_empty_dirs_records_an_empty_directory_list(
    tmp_path: pathlib.Path,
) -> None:
    """A directory without empty members has a record and a listing whose empty-dir list is empty."""
    tree = tmp_path / "out"
    _helper_write_pinned_tree(tree)
    empty = tmp_path / "empty"
    empty.mkdir()

    hashed = cache.hash_directory(tree, view=disk.DISK, published=None)
    empty_hashed = cache.hash_directory(empty, view=disk.DISK, published=None)

    assert hashed["listing"]["empty_dirs"] == []
    assert hashed["record"]["nfiles"] == 2
    assert hashed["record"]["size"] == len("alpha\n") + len(b"\x00\x01beta")
    assert empty_hashed["data"] == b""
    assert empty_hashed["listing"] == listing.DirListing(files=[], empty_dirs=[])
    assert empty_hashed["record"]["size"] == 0
    assert empty_hashed["record"]["nfiles"] == 0


def test_hash_directory_records_deepest_empty_dirs(tmp_path: pathlib.Path) -> None:
    """An empty directory is part of a listing: only the deepest of a chain is recorded."""
    tree = tmp_path / "out"
    _helper_write_pinned_tree(tree)
    before = cache.hash_directory(tree, view=disk.DISK, published=None)
    _helper_add_empty_dirs(tree)

    hashed = cache.hash_directory(tree, view=disk.DISK, published=None)

    assert hashed["listing"]["empty_dirs"] == ["bundle/classifier_source", "sub/x/y"]
    assert [entry["relpath"] for entry in hashed["listing"]["files"]] == ["a.txt", "sub/b.bin"]
    assert hashed["record"]["hash"] != before["record"]["hash"]


def test_hash_directory_counts_directory_holding_only_left_out_symlink_as_empty(
    tmp_path: pathlib.Path,
) -> None:
    """A user symlink is not stored, so a directory holding only one restores empty; its hash
    records it as the empty directory it restores as."""
    tree = tmp_path / "out"
    (tree / "links").mkdir(parents=True)
    (tree / "keep.txt").write_text("keep")
    (tree / "links" / "keep.txt").symlink_to(tree / "keep.txt")

    hashed = cache.hash_directory(tree, view=disk.DISK, published=None)

    assert hashed["listing"]["empty_dirs"] == ["links"]


@pytest.mark.parametrize("mode", _ALL_MODES)
@pytest.mark.parametrize("drop_tree", [False, True], ids=["cached-tree", "file-objects-only"])
def test_directory_output_keeps_empty_dirs_through_cache_and_restore(
    tmp_path: pathlib.Path, mode: cache.CheckoutMode, drop_tree: bool
) -> None:
    """A directory output restored from the cache is the tree that was saved: its empty
    directories come back and it hashes to the hash recorded for it.

    ``file-objects-only`` restores without a whole-directory SYMLINK cache tree, as after
    `pivot pull`, which fetches file objects only.
    """
    output = tmp_path / "out"
    _helper_write_pinned_tree(output)
    _helper_add_empty_dirs(output)
    expected_dirs = _helper_dir_set(output)
    cache_dir = tmp_path / "cache"

    output_hash = cache.save_to_cache(output, cache_dir, checkout_modes=[mode])
    assert _helper_dir_set(output) == expected_dirs, "saving must keep every directory in place"

    cache.remove_output(output)
    if drop_tree:
        cache.remove_output(cache.tree_path(cache_dir, output_hash["hash"]))
    assert cache.restore_from_cache(output, output_hash, cache_dir, checkout_mode=mode)

    assert _helper_dir_set(output) == expected_dirs
    assert (
        cache.hash_directory(output, cache_dir=cache_dir, view=disk.DISK, published=None)["record"]
        == output_hash
    )


def test_restore_directory_rejects_empty_dir_path_traversal(tmp_path: pathlib.Path) -> None:
    """A listing's empty directory must not create a path outside the output."""
    cache_dir = tmp_path / "cache"
    output = tmp_path / "out"
    output.mkdir()
    (output / "keep.txt").write_text("keep")
    saved = cache.save_to_cache(output, cache_dir, checkout_mode=cache.CheckoutMode.COPY)
    assert is_dir_hash(saved)
    members = _helper_cached_listing(cache_dir, saved)
    cache.remove_output(output)
    malicious_members = listing.DirListing(files=members["files"], empty_dirs=["../escaped"])

    with pytest.raises(exceptions.SecurityValidationError, match="path traversal"):
        cache.restore_from_cache(
            output,
            saved,
            cache_dir,
            checkout_mode=cache.CheckoutMode.COPY,
            members=malicious_members,
        )

    assert not (tmp_path / "escaped").exists()


def _helper_add_stale_dir_to_tree(tree_path: pathlib.Path) -> None:
    """Make a whole-directory SYMLINK cache tree look built by an older pivot: an empty
    directory its hash does not record (it hashed without them but copied them into the tree),
    and no record that this pivot checked the tree."""
    tree_path.chmod(0o755)
    (tree_path / "stale" / "deep").mkdir(parents=True)
    tree_path.chmod(0o555)
    cache._tree_layout_marker(tree_path).unlink()


def test_restore_from_cache_restores_file_by_file_past_legacy_tree_extra_empty_dirs(
    tmp_path: pathlib.Path,
) -> None:
    """A legacy SYMLINK tree with extra empty directories is not trusted. Restore leaves that
    tree unchanged and builds a workspace directory with only the recorded entries."""
    cache_dir = tmp_path / "cache"
    modes = [cache.CheckoutMode.SYMLINK]
    output = tmp_path / "out"
    output.mkdir()
    (output / "keep.txt").write_text("keep")
    output_hash = cache.save_to_cache(output, cache_dir, checkout_modes=modes)
    tree_path = cache.tree_path(cache_dir, output_hash["hash"])
    _helper_add_stale_dir_to_tree(tree_path)

    cache.remove_output(output)
    assert cache.restore_from_cache(output, output_hash, cache_dir, checkout_modes=modes)

    assert _helper_dir_set(output) == set()
    assert (
        cache.hash_directory(output, cache_dir=cache_dir, view=disk.DISK, published=None)["record"]
        == output_hash
    )
    assert _helper_dir_set(tree_path) == {"stale", "stale/deep"}


def test_save_to_cache_symlink_repairs_legacy_tree_empty_dirs(tmp_path: pathlib.Path) -> None:
    """Saving an output whose hash names an existing legacy tree repairs that tree too."""
    cache_dir = tmp_path / "cache"
    modes = [cache.CheckoutMode.SYMLINK]
    first = tmp_path / "first"
    first.mkdir()
    (first / "keep.txt").write_text("keep")
    output_hash = cache.save_to_cache(first, cache_dir, checkout_modes=modes)
    _helper_add_stale_dir_to_tree(cache.tree_path(cache_dir, output_hash["hash"]))

    second = tmp_path / "second"
    second.mkdir()
    (second / "keep.txt").write_text("keep")
    assert cache.save_to_cache(second, cache_dir, checkout_modes=modes) == output_hash

    assert _helper_dir_set(second) == set()
    assert (
        cache.hash_directory(second, cache_dir=cache_dir, view=disk.DISK, published=None)["record"]
        == output_hash
    )


def _helper_tree_listing(root: pathlib.Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


def test_symlink_tree_leaves_out_user_symlinks(tmp_path: pathlib.Path) -> None:
    """A whole-directory SYMLINK cache tree holds what the hash records: a user symlink, which
    is not stored, does not come back as a copy of its target, and a directory holding only
    one comes back empty, as it does from a file-by-file restore."""
    cache_dir = tmp_path / "cache"
    modes = [cache.CheckoutMode.SYMLINK]
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "big.bin").write_text("big")
    output = tmp_path / "out"
    (output / "links").mkdir(parents=True)
    (output / "keep.txt").write_text("keep")
    (output / "link.txt").symlink_to(output / "keep.txt")
    (output / "links" / "elsewhere").symlink_to(elsewhere)

    output_hash = cache.save_to_cache(output, cache_dir, checkout_modes=modes)
    cache.remove_output(output)
    assert cache.restore_from_cache(output, output_hash, cache_dir, checkout_modes=modes)

    assert _helper_tree_listing(output) == ["keep.txt", "links"]
    assert (
        cache.hash_directory(output, cache_dir=cache_dir, view=disk.DISK, published=None)["record"]
        == output_hash
    )


def test_restore_from_cache_restores_file_by_file_past_legacy_tree_unlisted_files(
    tmp_path: pathlib.Path,
) -> None:
    """A legacy SYMLINK tree can hold files that its listing omits. Restore leaves the tree
    unchanged and omits those files from the workspace."""
    cache_dir = tmp_path / "cache"
    modes = [cache.CheckoutMode.SYMLINK]
    output = tmp_path / "out"
    output.mkdir()
    (output / "keep.txt").write_text("keep")
    output_hash = cache.save_to_cache(output, cache_dir, checkout_modes=modes)
    tree_path = cache.tree_path(cache_dir, output_hash["hash"])
    tree_path.chmod(0o755)
    (tree_path / "link.txt").write_text("keep")
    (tree_path / "link.txt").chmod(0o444)
    (tree_path / "linked").mkdir()
    (tree_path / "linked" / "big.bin").write_text("big")
    tree_path.chmod(0o555)
    cache._tree_layout_marker(tree_path).unlink()

    cache.remove_output(output)
    assert cache.restore_from_cache(output, output_hash, cache_dir, checkout_modes=modes)

    assert _helper_tree_listing(output) == ["keep.txt"]
    assert (
        cache.hash_directory(output, cache_dir=cache_dir, view=disk.DISK, published=None)["record"]
        == output_hash
    )
    assert _helper_tree_listing(tree_path) == ["keep.txt", "link.txt", "linked", "linked/big.bin"]


@pytest.mark.parametrize("with_empty_dir", [False, True], ids=["no-empty-dirs", "empty-dirs"])
def test_symlink_restore_does_not_walk_a_tree_this_pivot_built(
    tmp_path: pathlib.Path, mocker: MockerFixture, with_empty_dir: bool
) -> None:
    """The SYMLINK fast path stays a symlink swap: a tree this pivot built already holds what
    its hash records, so restoring through it does not walk it (that walk took about 0.5 s on
    20k files)."""
    cache_dir = tmp_path / "cache"
    modes = [cache.CheckoutMode.SYMLINK]
    output = tmp_path / "out"
    output.mkdir()
    (output / "keep.txt").write_text("keep")
    if with_empty_dir:
        (output / "empty").mkdir()
    output_hash = cache.save_to_cache(output, cache_dir, checkout_modes=modes)
    scan = mocker.spy(cache, "_scan_entries")

    for _ in range(2):
        cache.remove_output(output)
        assert cache.restore_from_cache(output, output_hash, cache_dir, checkout_modes=modes)

    assert scan.call_count == 0


def test_symlink_restore_goes_file_by_file_past_a_legacy_tree(
    tmp_path: pathlib.Path, mocker: MockerFixture
) -> None:
    cache_dir = tmp_path / "cache"
    modes = [cache.CheckoutMode.SYMLINK]
    output = tmp_path / "out"
    output.mkdir()
    (output / "keep.txt").write_text("keep")
    output_hash = cache.save_to_cache(output, cache_dir, checkout_modes=modes)
    tree = cache.tree_path(cache_dir, output_hash["hash"])
    _helper_add_stale_dir_to_tree(tree)
    scan = mocker.spy(cache, "_scan_entries")

    for _ in range(2):
        cache.remove_output(output)
        assert cache.restore_from_cache(output, output_hash, cache_dir, checkout_modes=modes)
        assert not output.is_symlink()

    assert scan.call_count == 2
    assert _helper_dir_set(output) == set()
    assert _helper_dir_set(tree) == {"stale", "stale/deep"}


def test_restore_missing_in_directory_recreates_missing_empty_dir(tmp_path: pathlib.Path) -> None:
    cache_dir = tmp_path / "cache"
    output = tmp_path / "out"
    (output / "empty").mkdir(parents=True)
    (output / "keep.txt").write_text("keep")
    output_hash = cache.save_to_cache(output, cache_dir, checkout_mode=cache.CheckoutMode.COPY)
    assert is_dir_hash(output_hash)
    members = _helper_cached_listing(cache_dir, output_hash)
    (output / "empty").rmdir()

    outcome = cache.restore_missing_in_directory(
        output, members, cache_dir, [cache.CheckoutMode.COPY]
    )

    assert outcome == cache.MissingRestore(restored=0, missing=0, local_changes=[], replace=False)
    assert (output / "empty").is_dir()
    assert cache.hash_directory(output, view=disk.DISK, published=None)["record"] == output_hash


def test_only_missing_refuses_a_tracked_member_that_lands_after_its_scan(
    tmp_path: pathlib.Path,
) -> None:
    """The in-place `--only-missing` write rechecks the output after its scan, so a user file
    and sidecar that land at a missing member are kept and named."""
    output = tmp_path / "out"
    output.mkdir()
    member = output / "result.txt"
    member.write_text("cached")
    cache_dir = tmp_path / "cache"
    output_hash = cache.save_to_cache(output, cache_dir, checkout_mode=cache.CheckoutMode.COPY)
    assert is_dir_hash(output_hash)
    members = _helper_cached_listing(cache_dir, output_hash)
    member.unlink()
    target = ownership.ForcedRestore(
        replacement=ownership.stage_output(output, "p/out"),
        restored=output_hash,
        claims=None,
        published=cache.Published(cache_dir),
        view=disk.DISK,
        restored_members=members,
    )
    landed = False

    def land_then_refuse() -> None:
        nonlocal landed
        if not landed:
            member.write_text("user bytes")
            track.write_pvt_file(
                track.get_pvt_path(member),
                track.PvtData(path="result.txt", hash="0123456789abcdef", size=10),
            )
            landed = True
        refusal = ownership.forced_restore_refusal(tmp_path, [target])
        assert refusal is not None
        raise refusal

    with pytest.raises(exceptions.OutputOwnershipError, match="result.txt.pvt"):
        cache.restore_missing_in_directory(
            output,
            members,
            cache_dir,
            [cache.CheckoutMode.COPY],
            before_write=land_then_refuse,
        )

    assert landed
    assert member.read_text() == "user bytes"
    assert track.get_pvt_path(member).is_file()


def test_restore_missing_in_directory_replaces_directory_holding_extra_empty_dir(
    tmp_path: pathlib.Path,
) -> None:
    """An extra empty directory holds nothing the swap could lose, so the directory is
    replaced whole to reach the target."""
    cache_dir = tmp_path / "cache"
    output = tmp_path / "out"
    (output / "recorded").mkdir(parents=True)
    (output / "keep.txt").write_text("keep")
    output_hash = cache.save_to_cache(output, cache_dir, checkout_mode=cache.CheckoutMode.COPY)
    assert is_dir_hash(output_hash)
    members = _helper_cached_listing(cache_dir, output_hash)
    (output / "extra" / "deep").mkdir(parents=True)

    outcome = cache.restore_missing_in_directory(
        output, members, cache_dir, [cache.CheckoutMode.COPY]
    )

    assert outcome == cache.MissingRestore(restored=0, missing=0, local_changes=[], replace=True)


def test_restore_missing_in_directory_keeps_recorded_empty_dirs(
    tmp_path: pathlib.Path,
) -> None:
    """A listing's recorded empty directory is not an extra local directory."""
    cache_dir = tmp_path / "cache"
    output = tmp_path / "out"
    (output / "cls" / "src").mkdir(parents=True)
    (output / "keep.txt").write_text("keep")
    saved = cache.save_to_cache(output, cache_dir, checkout_mode=cache.CheckoutMode.COPY)
    assert is_dir_hash(saved)
    members = _helper_cached_listing(cache_dir, saved)

    outcome = cache.restore_missing_in_directory(
        output, members, cache_dir, [cache.CheckoutMode.COPY]
    )

    assert outcome == cache.MissingRestore(restored=0, missing=0, local_changes=[], replace=False)
    assert (output / "cls" / "src").is_dir()


def test_symlink_restore_succeeds_when_layout_marker_cannot_be_written(
    tmp_path: pathlib.Path,
) -> None:
    """The layout marker only saves a walk: a cache directory the restoring user cannot write
    (another user's cache, a read-only mount) still restores, as it did before the marker."""
    cache_dir = tmp_path / "cache"
    modes = [cache.CheckoutMode.SYMLINK]
    output = tmp_path / "out"
    output.mkdir()
    (output / "keep.txt").write_text("keep")
    output_hash = cache.save_to_cache(output, cache_dir, checkout_modes=modes)
    tree_path = cache.tree_path(cache_dir, output_hash["hash"])
    cache._tree_layout_marker(tree_path).unlink()
    shard = tree_path.parent
    shard.chmod(0o555)
    try:
        cache.remove_output(output)
        assert cache.restore_from_cache(output, output_hash, cache_dir, checkout_modes=modes)
    finally:
        shard.chmod(0o755)

    assert (output / "keep.txt").read_text() == "keep"


def test_walk_artifact_members_deep_directory_refuses_by_name(tmp_path: pathlib.Path) -> None:
    root = tmp_path / "d"
    with recursion_gc_cases._helper_storage_directory(root, 1200) as leaf:
        with pytest.raises(exceptions.CacheError) as error:
            cache.walk_artifact_members(
                str(root), "", None, [], [], [], view=disk.DISK, published=None
            )
        assert str(error.value) == f"Directory '{root}' is nested too deep to scan"
        deep_input_support.assert_no_generic_report(str(error.value))
        assert leaf.read_bytes() == b"keep"
        assert not (tmp_path / "d.pvt").exists()
        assert not (tmp_path / "d.pvt.listing").exists()


def test_walk_artifact_members_stack_allowed_directory_keeps_members(
    tmp_path: pathlib.Path,
) -> None:
    depth = sys.getrecursionlimit() - recursion_gc_support._helper_stack_depth() - 60
    root = tmp_path / "d"
    with recursion_gc_cases._helper_storage_directory(root, depth):
        files = list[tuple[str, cache.Member]]()
        dirs = list[str]()
        cache.walk_artifact_members(
            str(root), "", None, files, dirs, [], view=disk.DISK, published=None
        )
        assert [name for name, _ in files] == ["a/" * depth + "leaf.txt"]
        assert len(dirs) == depth


def _helper_kind_read_by_lstat(entry: os.DirEntry[str]) -> int:
    """The entry kind on a filesystem with no listing type, whose type read needs ``lstat``."""
    kind = stat.S_IFMT(os.lstat(entry.path).st_mode)
    return kind if kind in (stat.S_IFDIR, stat.S_IFLNK, stat.S_IFREG) else 0


def _helper_kind_read_by_lstat_lenient(entry: os.DirEntry[str]) -> int:
    try:
        return _helper_kind_read_by_lstat(entry)
    except OSError:
        return 0


def _helper_writing_inside(*directories: pathlib.Path) -> workspace.Foreseen:
    """A prediction's view whose record holds a write inside each of ``directories``, a removal
    of a name nothing stands at, so that the view lists each through its record."""
    view = workspace.Foreseen.empty()
    view.remove([directory / "gone.txt" for directory in directories])
    return view


@pytest.mark.skipif(os.geteuid() == 0, reason="root searches a directory whatever its mode")
@pytest.mark.parametrize("foreseen", [False, True], ids=["run", "prediction"])
def test_a_hash_walk_raises_the_error_of_an_entry_type_it_cannot_read(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, foreseen: bool
) -> None:
    """The listing gives no entry's type, so the walk reads each one: in d, which this user can
    list but not search, that read of x.txt fails. The hash of d raises that read's ``EACCES``,
    naming x.txt, in the run and through a prediction's view whose record holds a write inside d
    and e, rather than hash d without x.txt. In e, a FIFO beside f.txt stays out of e's hash."""
    monkeypatch.setattr(dir_entries, "entry_kind_strict", _helper_kind_read_by_lstat)
    monkeypatch.setattr(dir_entries, "entry_kind", _helper_kind_read_by_lstat_lenient)
    locked = tmp_path / "d"
    locked.mkdir()
    (locked / "x.txt").write_text("x")
    special = tmp_path / "e"
    special.mkdir()
    (special / "f.txt").write_text("f")
    os.mkfifo(special / "pipe")
    view: state_dir.View = disk.DISK
    if foreseen:
        view = _helper_writing_inside(locked, special)
        assert view.within(locked) is view
        assert view.within(special) is view
    locked.chmod(0o444)

    with pytest.raises(PermissionError) as raised:
        cache.hash_directory(locked, view=view, published=None)
    hashed = cache.hash_directory(special, view=view, published=None)

    assert (raised.value.errno, raised.value.filename) == (
        errno.EACCES,
        os.fspath(locked / "x.txt"),
    )
    assert [entry["relpath"] for entry in hashed["listing"]["files"]] == ["f.txt"]


@pytest.mark.parametrize("number", [errno.EACCES, errno.EIO], ids=["permission", "io-error"])
def test_a_hash_raises_a_links_type_error_after_its_bytes_were_read(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, number: int
) -> None:
    """A cache-object link hashes successfully but its subsequent type read fails. That
    failure must not disappear merely because the listing had classified the link earlier."""
    cache_dir = tmp_path / "cache" / "files"
    source = tmp_path / "source"
    source.write_bytes(b"content")
    record = cache.save_to_cache(source, cache_dir, checkout_mode=cache.CheckoutMode.COPY)
    directory = tmp_path / "data"
    directory.mkdir()
    link = directory / "member"
    link.symlink_to(cache.get_cache_path(cache_dir, record["hash"]))
    real_hash, real_lstat = cache._hash_contents, os.lstat
    read = False

    def hashing(
        path: pathlib.Path, file_stat: os.stat_result, view: state_dir.View, recordable: bool
    ) -> tuple[str, bool]:
        nonlocal read
        result = real_hash(path, file_stat, view, recordable)
        read = True
        return result

    def lstat(path: str | os.PathLike[str], *, dir_fd: int | None = None) -> os.stat_result:
        if read and os.fspath(path) == os.fspath(link):
            raise OSError(number, os.strerror(number), os.fspath(path))
        return real_lstat(path, dir_fd=dir_fd)

    monkeypatch.setattr(cache, "_hash_contents", hashing)
    monkeypatch.setattr(os, "lstat", lstat)

    with pytest.raises(OSError) as raised:
        cache.hash_directory(directory, view=disk.DISK, cache_dir=cache_dir, published=None)

    assert (type(raised.value), raised.value.errno, raised.value.filename) == (
        type(OSError(number, "")),
        number,
        os.fspath(link),
    )


# =============================================================================
# What staging an object in the cache meets, foreseen
# =============================================================================


def _helper_object_path(tmp_path: pathlib.Path) -> pathlib.Path:
    """Where the cache whose object root is ``tmp_path/cache/files``, made with no prefix
    directory in it, keeps an object."""
    files = tmp_path / "cache" / "files"
    files.mkdir(parents=True)
    return cache.get_cache_path(files, "a7661f1db14d7e65")


def _helper_object_root_replaced(kind: str, path: pathlib.Path) -> None:
    """An entry of ``kind`` (``helpers.occupy``) in place of the object root above ``path``."""
    files = path.parent.parent
    files.rmdir()
    helpers.occupy(files, kind)


def _helper_lock_occupied(kind: str, path: pathlib.Path) -> None:
    """``path``'s prefix directory made, with an entry of ``kind`` (``helpers.occupy``) at its
    lock's path."""
    path.parent.mkdir()
    helpers.occupy(path.parent / cache.PREFIX_LOCK, kind)


def _helper_unreadable_lock(path: pathlib.Path) -> None:
    _helper_lock_occupied("regular_file", path)
    (path.parent / cache.PREFIX_LOCK).chmod(0)


def _helper_unreadable_prefix(path: pathlib.Path) -> None:
    """``path``'s prefix directory made with no lock and no read bit: the new lock records no
    sweep, so staging sweeps the directory first, and its read of the directory fails."""
    path.parent.mkdir()
    path.parent.chmod(0o300)


def _helper_pivot_temporary(age: float, path: pathlib.Path) -> None:
    """``path``'s prefix directory, this user's at mode 0o555, holding its lock, which records no
    sweep within the hour, untouched for two hours, and a temporary of pivot's untouched for
    ``age`` seconds: a killed pivot's, whatever its age, as no live process holds the lock."""
    prefix = path.parent
    prefix.mkdir()
    lock = prefix / cache.PREFIX_LOCK
    lock.write_text("")
    swept = time.time() - 2 * 3600
    os.utime(lock, (swept, swept))
    temporary = prefix / ".pivot_tmp_killed0123"
    temporary.write_text("")
    touched = time.time() - age
    os.utime(temporary, (touched, touched))
    prefix.chmod(0o555)


_STAGING_FAULTS: dict[str, Callable[[pathlib.Path], object]] = {
    "nothing": lambda _: None,
    "a file at the prefix": lambda path: helpers.occupy(path.parent, "regular_file"),
    "a symlink loop at the prefix": lambda path: helpers.occupy(path.parent, "symlink_loop"),
    "a file at the object root": functools.partial(_helper_object_root_replaced, "regular_file"),
    "a symlink loop at the object root": functools.partial(
        _helper_object_root_replaced, "symlink_loop"
    ),
    "an object root this user cannot write": lambda path: path.parent.parent.chmod(0o555),
    "a directory at the lock": functools.partial(_helper_lock_occupied, "directory"),
    "a socket at the lock": functools.partial(_helper_lock_occupied, "socket"),
    "a symlink to nothing at the lock": functools.partial(
        _helper_lock_occupied, "dangling_symlink"
    ),
    "a lock this user cannot read": _helper_unreadable_lock,
    "a prefix this user cannot read": _helper_unreadable_prefix,
    "a killed pivot's temporary in a prefix this user cannot write": functools.partial(
        _helper_pivot_temporary, 2 * 3600
    ),
    "a killed pivot's temporary made a moment ago in a prefix this user cannot write": (
        functools.partial(_helper_pivot_temporary, 0)
    ),
}
# The faults the staging passes: the sweep of a killed pivot's temporary, whatever its age, sets
# the owner write bit of a prefix directory this user owns
_STAGING_PASSES = frozenset(
    {
        "nothing",
        "a killed pivot's temporary in a prefix this user cannot write",
        "a killed pivot's temporary made a moment ago in a prefix this user cannot write",
    }
)


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads and writes whatever the faults deny")
@pytest.mark.parametrize("fault", list(_STAGING_FAULTS))
def test_staging_problem_is_the_error_staging_the_object_meets(
    tmp_path: pathlib.Path, fault: str
) -> None:
    """A download into the cache stages each object it brings (``staged_cache_file``), and a
    prediction, which downloads nothing, foresees what that staging meets (``staging_problem``):
    the same error, naming the same path, and none where the staging succeeds. Where the prefix
    directory's lock records no sweep within the hour, the staging first sweeps the temporaries
    killed pivots left there, and removing one sets the directory's owner write bit, so the
    prediction reads that bit (``workspace.Foreseen``) as the staging finds it."""
    path = _helper_object_path(tmp_path)
    _STAGING_FAULTS[fault](path)

    foreseen = cache.staging_problem(path, workspace.Foreseen.empty())
    met: OSError | None = None
    try:
        with cache.staged_cache_file(path):
            pass
    except OSError as error:
        met = error

    assert [
        None if error is None else (error.errno, str(error.filename)) for error in (foreseen, met)
    ] == [None if met is None else (met.errno, str(met.filename))] * 2
    assert (met is None) == (fault in _STAGING_PASSES), met


@pytest.mark.parametrize("effect", ["removed", "restored", "untouched"])
def test_a_sweep_probe_opens_only_the_resolved_inode_the_view_leaves_on_disk(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, effect: str
) -> None:
    lock = tmp_path / "lock"
    lock.write_text("")
    link = tmp_path / "link"
    link.symlink_to(lock)
    view = workspace.Foreseen.empty()
    if effect == "removed":
        view.remove([lock])
    elif effect == "restored":
        view.restore(lock, restore_record.Restored(FileHash(hash="0" * 16, isexec=False), None))
    opened = list[pathlib.Path]()
    real_open = os.open

    def open_lock(path: pathlib.Path, flags: int) -> int:
        opened.append(path)
        return real_open(path, flags)

    monkeypatch.setattr(os, "open", open_lock)

    assert cache._sweep_lock_free(link, view) is True
    assert opened == ([lock] if effect == "untouched" else [])


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes in a directory whatever its mode")
def test_staging_problem_foresees_no_sweep_where_the_filesystem_refuses_flock(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A filesystem that refuses flock() (ENOSYS) lets staging take no exclusive lock, so it
    skips the sweep, though the prefix lock records none within the hour, and goes on without
    the shared lock. The killed pivot's temporary stays, the prefix directory, this user's at
    mode 0o555, keeps its owner write bit clear, and the temporary file cannot be made (EACCES).
    The prediction tries the same exclusive lock (``cache._sweep_lock_free``), is refused, and
    foresees no sweep and the same error, named by the directory, as the file's own name is
    random."""
    path = _helper_object_path(tmp_path)
    _helper_pivot_temporary(2 * 3600, path)

    def _refuse(fd: int, operation: int) -> None:
        raise OSError(errno.ENOSYS, os.strerror(errno.ENOSYS))

    monkeypatch.setattr(fcntl, "flock", _refuse)

    foreseen = cache.staging_problem(path, workspace.Foreseen.empty())
    met: OSError | None = None
    try:
        with cache.staged_cache_file(path):
            pass
    except OSError as error:
        met = error

    assert foreseen is not None and met is not None, (foreseen, met)
    assert (foreseen.errno, foreseen.filename) == (errno.EACCES, str(path.parent))
    assert (met.errno, pathlib.Path(met.filename).parent) == (errno.EACCES, path.parent)
    assert sorted(os.listdir(path.parent)) == [cache.PREFIX_LOCK, ".pivot_tmp_killed0123"]


def _helper_refuse_flock(_fd: int, _operation: int) -> None:
    """``fcntl.flock`` on a filesystem that refuses it (Lustre without `flock`), for staging's
    locks and a prediction's probe of the filesystem alike."""
    raise OSError(errno.ENOSYS, os.strerror(errno.ENOSYS))


def test_staging_problem_foresees_no_sweep_under_a_new_lock_where_the_filesystem_refuses_flock(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The prefix directory holds a killed pivot's temporary, untouched for two hours, and no
    lock, on a filesystem that refuses flock() (ENOSYS). Staging makes the lock, which records no
    sweep, but cannot take its exclusive lock, so it sweeps nothing: the temporary stays beside
    the new lock. The prediction, which makes no lock, reads that refusal on a file of the
    directory (``artifact_lock.flock_refused``) and foresees no sweep: its view still holds the
    temporary."""
    path = _helper_object_path(tmp_path)
    path.parent.mkdir()
    temporary = path.parent / ".pivot_tmp_killed0123"
    temporary.write_text("")
    touched = time.time() - 2 * 3600
    os.utime(temporary, (touched, touched))
    monkeypatch.setattr(fcntl, "flock", _helper_refuse_flock)
    view = workspace.Foreseen.empty()

    foreseen = cache.staging_problem(path, view)
    with cache.staged_cache_file(path):
        pass

    assert (foreseen, view.lexists(temporary)) == (None, True)
    assert sorted(os.listdir(path.parent)) == [cache.PREFIX_LOCK, temporary.name]


def _helper_staging_met(path: pathlib.Path) -> OSError | None:
    """The error staging an object at ``path`` meets (``staged_cache_file``), or None."""
    try:
        with cache.staged_cache_file(path):
            pass
    except OSError as error:
        return error
    return None


def _helper_nfs_flock(real: Callable[[int, int], None], fd: int, operation: int) -> None:
    """``fcntl.flock`` as an NFS mount takes it: it locks a whole file as a byte-range lock, so an
    exclusive lock on a file open read-only is refused (EBADF); any other lock is taken."""
    if operation & fcntl.LOCK_EX and fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE == os.O_RDONLY:
        raise OSError(errno.EBADF, os.strerror(errno.EBADF))
    real(fd, operation)


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes in a directory whatever its mode")
def test_staging_problem_foresees_no_sweep_where_nfs_refuses_an_exclusive_lock_on_a_read_only_lock(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The prefix lock records no sweep within the hour, and this user cannot write it, on an NFS
    mount, which refuses an exclusive lock on a file open read-only (EBADF) and takes a shared
    one. Staging opens the lock read-only, so its exclusive try is refused: it skips the sweep and
    holds the lock shared. The killed pivot's temporary stays, the prefix directory, this user's
    at mode 0o555, keeps its owner write bit clear, and the temporary file cannot be made
    (EACCES). The prediction tries the same exclusive lock on the lock opened as staging opens it
    (``cache._sweep_lock_free``), is refused, and foresees no sweep and the same error."""
    path = _helper_object_path(tmp_path)
    _helper_pivot_temporary(2 * 3600, path)
    (path.parent / cache.PREFIX_LOCK).chmod(0o444)
    monkeypatch.setattr(fcntl, "flock", functools.partial(_helper_nfs_flock, fcntl.flock))

    foreseen = cache.staging_problem(path, workspace.Foreseen.empty())
    met = _helper_staging_met(path)

    assert foreseen is not None and met is not None, (foreseen, met)
    assert (foreseen.errno, foreseen.filename) == (errno.EACCES, str(path.parent))
    assert (met.errno, pathlib.Path(met.filename).parent) == (errno.EACCES, path.parent)
    assert sorted(os.listdir(path.parent)) == [cache.PREFIX_LOCK, ".pivot_tmp_killed0123"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes in a directory whatever its mode")
def test_staging_problem_foresees_no_sweep_where_a_live_process_holds_the_lock_shared(
    tmp_path: pathlib.Path,
) -> None:
    """The prefix lock records no sweep within the hour, and a live process holds it shared, as
    each staging does while its temporaries stand. Staging's exclusive try finds it held, so it
    skips the sweep and holds the lock shared beside it: the killed pivot's temporary stays, and
    the temporary file cannot be made in the prefix directory, this user's at mode 0o555
    (EACCES). The prediction's try of the same exclusive lock (``cache._sweep_lock_free``) finds
    it held too, and foresees no sweep and the same error."""
    path = _helper_object_path(tmp_path)
    _helper_pivot_temporary(2 * 3600, path)
    holder = os.open(path.parent / cache.PREFIX_LOCK, os.O_RDONLY)
    try:
        fcntl.flock(holder, fcntl.LOCK_SH)
        foreseen = cache.staging_problem(path, workspace.Foreseen.empty())
        met = _helper_staging_met(path)
    finally:
        os.close(holder)

    assert foreseen is not None and met is not None, (foreseen, met)
    assert (foreseen.errno, foreseen.filename) == (errno.EACCES, str(path.parent))
    assert (met.errno, pathlib.Path(met.filename).parent) == (errno.EACCES, path.parent)
    assert sorted(os.listdir(path.parent)) == [cache.PREFIX_LOCK, ".pivot_tmp_killed0123"]


def test_staging_problem_on_a_read_only_mount_names_the_lock(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a filesystem mounted read-only, staging an object fails at the open of its prefix
    directory's lock, which it makes where none is: EROFS, naming the lock, whether one is there
    or not."""
    path = _helper_object_path(tmp_path)
    path.parent.mkdir()
    helpers.mount_read_only(monkeypatch, path.parent.parent)
    lock_path = path.parent / cache.PREFIX_LOCK

    absent = cache.staging_problem(path, workspace.Foreseen.empty())
    lock_path.write_text("")
    present = cache.staging_problem(path, workspace.Foreseen.empty())

    assert [
        None if problem is None else (problem.errno, problem.filename)
        for problem in (absent, present)
    ] == [(errno.EROFS, str(lock_path))] * 2


def _helper_stored_file(tmp_path: pathlib.Path) -> tuple[pathlib.Path, FileHash, pathlib.Path]:
    """A file stored in the cache at ``tmp_path/cache/files``, not executable, the record of it,
    and the path data/skip/consume.txt it is restored to, which does not exist."""
    cache_dir = tmp_path / "cache" / "files"
    source = tmp_path / "source.txt"
    source.write_text("content")
    source.chmod(0o644)
    stored = cache.save_to_cache(source, cache_dir, checkout_mode=cache.CheckoutMode.COPY)
    record: FileHash = {"hash": stored["hash"], "isexec": False}
    return tmp_path / "data" / "skip" / "consume.txt", record, cache_dir


def _helper_met(restore: Callable[[], object]) -> OSError | exceptions.CacheError:
    """The error ``restore`` raises, which must raise one."""
    try:
        restore()
    except (OSError, exceptions.CacheError) as error:
        return error
    raise AssertionError("the restore succeeded")


def _helper_words(
    error: BaseException | bool | None | restore_record.Restored,
) -> tuple[str, object, object] | bool | None | restore_record.Restored:
    """What a restore error says: its class and, for an ``OSError``, its number and the path it
    names, else its message; a return value stays unchanged."""
    if error is None or isinstance(error, (bool, restore_record.Restored)):
        return error
    if isinstance(error, OSError):
        return type(error).__name__, error.errno, str(error.filename)
    return type(error).__name__, str(error), None


@pytest.mark.parametrize("dangling", ["data", "data/skip"], ids=["above", "own-directory"])
def test_restore_problem_foresees_a_symlink_to_nothing_on_the_way_as_the_restore_meets_it(
    tmp_path: pathlib.Path, dangling: str
) -> None:
    """A symlink to nothing stands at a directory the restore makes on its way to the output,
    above it or the output's own directory: the restore's make of that directory fails on it
    with EEXIST, naming it, and so does the prediction of the restore."""
    path, stored, cache_dir = _helper_stored_file(tmp_path)
    link = tmp_path / dangling
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(tmp_path / "nowhere")

    foreseen = cache.restore_preflight_problem(path, stored, cache_dir, None)
    met = _helper_met(lambda: cache.restore_from_cache(path, stored, cache_dir))

    assert (
        _helper_words(foreseen)
        == _helper_words(met)
        == ("FileExistsError", errno.EEXIST, str(link))
    )


@pytest.mark.parametrize(
    "modes",
    [[cache.CheckoutMode.HARDLINK], [cache.CheckoutMode.SYMLINK, cache.CheckoutMode.HARDLINK]],
    ids=["hardlink", "symlink-hardlink"],
)
@pytest.mark.parametrize("held", [True, False], ids=["held", "downloaded"])
def test_restore_problem_foresees_a_link_to_an_object_of_another_executable_bit(
    tmp_path: pathlib.Path, modes: list[cache.CheckoutMode], held: bool
) -> None:
    """The output is recorded executable and its object is not, and no COPY is among the
    checkout modes: a link would give the file the object's bit, so the restore refuses it
    (``CacheModeCollisionError``) before it changes the output, and so does the prediction. An
    object the cache does not hold yet is foreseen as the download publishes it, read-only and
    not executable."""
    path, stored, cache_dir = _helper_stored_file(tmp_path)
    recorded: FileHash = {"hash": stored["hash"], "isexec": True}
    object_path = cache.get_cache_path(cache_dir, stored["hash"])
    content = object_path.read_bytes()
    if not held:
        object_path.chmod(0o644)
        object_path.unlink()

    foreseen = cache.restore_problem(
        path,
        recorded,
        cache_dir,
        cache.ForeseenRestores({}, workspace.Foreseen.empty(), tmp_path / ".pivot"),
        published=cache.Published(cache_dir, objects=set() if held else {recorded["hash"]}),
        checkout_modes=modes,
    )
    if not held:
        with cache.staged_cache_file(object_path) as staged:
            staged.write_bytes(content)
            staged.chmod(0o444)
            cache.publish_cache_object(staged, object_path)
    met = _helper_met(
        lambda: cache.restore_from_cache(path, recorded, cache_dir, checkout_modes=modes)
    )

    assert isinstance(met, exceptions.CacheModeCollisionError), met
    assert _helper_words(foreseen) == _helper_words(met)
    assert not path.exists()


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a mode-000 object")
@pytest.mark.parametrize(
    "modes",
    [
        [cache.CheckoutMode.COPY],
        [cache.CheckoutMode.HARDLINK, cache.CheckoutMode.COPY],
        [cache.CheckoutMode.HARDLINK],
    ],
    ids=["copy", "hardlink-copy", "hardlink"],
)
def test_restore_problem_foresees_an_unreadable_member_of_a_directory_restored_file_by_file(
    tmp_path: pathlib.Path, modes: list[cache.CheckoutMode]
) -> None:
    """A directory restored file by file opens each member's object (a copy reads it, a link's
    staged entry is opened through it): one member object this user cannot read fails the
    restore with EACCES, naming that object, as the prediction names it."""
    source = tmp_path / "source"
    source.mkdir()
    (source / "a.txt").write_text("a")
    (source / "b.txt").write_text("b")
    cache_dir = tmp_path / "cache" / "files"
    stored = cache.save_to_cache(source, cache_dir, checkout_mode=cache.CheckoutMode.COPY)
    assert is_dir_hash(stored)
    members = cache.cached_listing(cache_dir, stored, published=None)
    assert members is not None
    unreadable = cache.get_cache_path(cache_dir, members["files"][1]["hash"])
    unreadable.chmod(0)
    path = tmp_path / "data" / "out"

    foreseen = cache.restore_problem(
        path,
        stored,
        cache_dir,
        cache.ForeseenRestores({}, workspace.Foreseen.empty(), tmp_path / ".pivot"),
        published=cache.Published(cache_dir),
        members=members,
        checkout_modes=modes,
    )
    met = _helper_met(
        lambda: cache.restore_from_cache(
            path, stored, cache_dir, checkout_modes=modes, members=members
        )
    )

    assert (
        _helper_words(foreseen)
        == _helper_words(met)
        == ("PermissionError", errno.EACCES, str(unreadable))
    )
    assert not path.exists()


@pytest.mark.parametrize(
    "modes",
    [[cache.CheckoutMode.HARDLINK], [cache.CheckoutMode.SYMLINK]],
    ids=["hardlink", "symlink"],
)
@pytest.mark.parametrize("inside", [True, False], ids=["object-inside", "object-outside"])
def test_restore_problem_foresees_a_link_refusal_only_where_the_object_lies_in_the_refused_cache(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    modes: list[cache.CheckoutMode],
    inside: bool,
) -> None:
    """The run's registration refused this process's links into one cache: with no COPY among
    its modes, the restore refuses a link to an object inside that cache
    (``refuse_unregistered_link``) and links an object outside it. A prediction given the same
    refused roots (``unregistered_roots``) foresees the refusal, in the run's words, in the first
    case and none in the second."""
    path, stored, cache_dir = _helper_stored_file(tmp_path)
    refused_root = cache_dir.parent if inside else tmp_path / "other-cache"
    refused_root.mkdir(exist_ok=True)
    refused = cache.unregistered_roots(refused_root, [refused_root])
    monkeypatch.setattr(cache, "_UNREGISTERED_ROOTS", dict[str, str]())

    foreseen = cache.restore_problem(
        path,
        stored,
        cache_dir,
        cache.ForeseenRestores(refused, workspace.Foreseen.empty(), tmp_path / ".pivot"),
        published=cache.Published(cache_dir),
        checkout_modes=modes,
    )
    cache.refuse_links_from(refused_root, [refused_root])
    if not inside:
        assert isinstance(foreseen, restore_record.Restored), foreseen
        assert cache.restore_from_cache(path, stored, cache_dir, checkout_modes=modes)
        return
    met = _helper_met(
        lambda: cache.restore_from_cache(path, stored, cache_dir, checkout_modes=modes)
    )

    assert type(met) is exceptions.CacheError, met
    assert _helper_words(foreseen) == _helper_words(met)
    assert not path.exists()


@pytest.mark.parametrize(
    "modes",
    [[cache.CheckoutMode.HARDLINK], [cache.CheckoutMode.HARDLINK, cache.CheckoutMode.COPY]],
    ids=["hardlink", "hardlink-copy"],
)
@pytest.mark.parametrize("outside", [0, 1], ids=["first-outside", "second-outside"])
def test_restore_problem_takes_each_member_on_its_side_of_the_refused_cache(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    modes: list[cache.CheckoutMode],
    outside: int,
) -> None:
    """A directory of two files is restored file by file from a cache whose links the run's
    registration refuses, and one member's object lies outside that cache (its prefix directory
    links to another place): the restore decides each object by where it lies, linking the one
    outside and, for the one inside, copying it where COPY is among the modes, else refusing the
    link at that member, after the members before it. The prediction decides each member alike
    and ends where and as the restore ends."""
    path, stored, members, cache_dir = _helper_stored_directory(tmp_path, cache.CheckoutMode.COPY)
    prefixes = [cache.get_cache_path(cache_dir, entry["hash"]).parent for entry in members["files"]]
    assert prefixes[0] != prefixes[1], "each member's object has a prefix directory of its own"
    elsewhere = tmp_path / "elsewhere" / prefixes[outside].name
    elsewhere.parent.mkdir()
    shutil.move(prefixes[outside], elsewhere)
    prefixes[outside].symlink_to(elsewhere)
    refused_root = cache_dir.parent
    refused = cache.unregistered_roots(refused_root, [refused_root])
    monkeypatch.setattr(cache, "_UNREGISTERED_ROOTS", dict[str, str]())

    foreseen = cache.restore_problem(
        path,
        stored,
        cache_dir,
        cache.ForeseenRestores(refused, workspace.Foreseen.empty(), tmp_path / ".pivot"),
        published=cache.Published(cache_dir),
        members=members,
        checkout_modes=modes,
    )
    cache.refuse_links_from(refused_root, [refused_root])
    if cache.CheckoutMode.COPY in modes:
        assert isinstance(foreseen, restore_record.Restored), foreseen
        assert cache.restore_from_cache(
            path, stored, cache_dir, checkout_modes=modes, members=members
        )
        return
    met = _helper_met(
        lambda: cache.restore_from_cache(
            path, stored, cache_dir, checkout_modes=modes, members=members
        )
    )

    inside = cache.get_cache_path(cache_dir, members["files"][1 - outside]["hash"])
    assert type(met) is exceptions.CacheError, met
    assert str(inside) in str(met)
    assert _helper_words(foreseen) == _helper_words(met)
    assert not path.exists()


@pytest.mark.parametrize("bound", [True, False], ids=["two-mount-points", "one-mount-point"])
def test_restore_problem_foresees_a_hard_link_across_mount_points_of_one_filesystem(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, bound: bool
) -> None:
    """The kernel refuses a hard link between two mount points even of one filesystem (bind
    mounts share a device), with EXDEV. Where the mount table puts the cache and the output's
    directory on two mount points of one device, a hardlink-only restore meets that, as the
    mount table tells (``mounts.mount_point``): the prediction names the object and the link as
    the checkout does. On one mount point it links."""
    path, stored, cache_dir = _helper_stored_file(tmp_path)
    path.parent.mkdir(parents=True)
    device = os.stat(tmp_path).st_dev
    points = [tmp_path / "cache", tmp_path / "data"] if bound else [tmp_path]
    table = tmp_path / "mountinfo"
    table.write_text(
        "".join(
            f"{index} 1 {os.major(device)}:{os.minor(device)} / {os.path.realpath(point)} rw"
            + " - ext4 /dev/bound rw\n"
            for index, point in enumerate(points, start=2)
        )
    )
    monkeypatch.setattr(mounts, "_MOUNTINFO", table)
    monkeypatch.setattr(mounts, "_MOUNTS_MEMO", mounts._MountsMemo())

    foreseen = cache.restore_problem(
        path,
        stored,
        cache_dir,
        cache.ForeseenRestores({}, workspace.Foreseen.empty(), tmp_path / ".pivot"),
        published=cache.Published(cache_dir),
        checkout_modes=[cache.CheckoutMode.HARDLINK],
    )

    if bound:
        assert isinstance(foreseen, OSError)
        object_path = cache.get_cache_path(cache_dir, stored["hash"])
        assert (foreseen.errno, foreseen.filename, foreseen.filename2) == (
            errno.EXDEV,
            str(object_path),
            str(path),
        )
    else:
        assert isinstance(foreseen, restore_record.Restored), foreseen


@pytest.mark.skipif(os.geteuid() == 0, reason="root renames any entry of a sticky directory")
@pytest.mark.parametrize("kind", ["file", "directory"])
def test_restore_problem_foresees_a_sticky_directory_refusing_the_swap(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """The output's directory is sticky, and another user owns both it and the entry the restore
    replaces: the kernel refuses the restore's rename of its staged file over that entry, or of
    that directory aside (EPERM), so the restore fails, naming the output, not a random staging
    name, and changes nothing. The prediction foresees that error in the same words. Without
    root no test makes another user own an entry, so the prediction reads another user as the
    owner of the directory and of the entry (``os.stat``, ``os.lstat``), and the run's rename
    meets EPERM."""
    stored: HashInfo
    members = None
    if kind == "file":
        path, stored, cache_dir = _helper_stored_file(tmp_path)
        path.parent.mkdir(parents=True)
        path.write_text("old")
        method = "replace"
    else:
        path, stored, members, cache_dir = _helper_stored_directory(
            tmp_path, cache.CheckoutMode.COPY
        )
        (path / "old").mkdir(parents=True)
        method = "rename"
    path.parent.chmod(0o1777)
    real = getattr(pathlib.Path, method)

    def refused(self: pathlib.Path, target: str | os.PathLike[str]) -> pathlib.Path:
        moved = pathlib.Path(target) if method == "replace" else self
        if moved == path:
            # As the kernel's rename error, with both names (the fourth argument is winerror)
            raise PermissionError(
                errno.EPERM, os.strerror(errno.EPERM), str(self), None, str(target)
            )
        return real(self, target)

    modes = [cache.CheckoutMode.COPY]
    with monkeypatch.context() as other_user:
        helpers.stat_names_another_owner(other_user, path.parent, path)
        foreseen = cache.restore_problem(
            path,
            stored,
            cache_dir,
            cache.ForeseenRestores({}, workspace.Foreseen.empty(), tmp_path / ".pivot"),
            published=cache.Published(cache_dir),
            members=members,
            checkout_modes=modes,
        )
    monkeypatch.setattr(pathlib.Path, method, refused)
    met = _helper_met(
        lambda: cache.restore_from_cache(
            path, stored, cache_dir, checkout_modes=modes, members=members
        )
    )

    assert _helper_words(met) == ("PermissionError", errno.EPERM, str(path))
    assert str(foreseen) == str(met)
    assert [entry.name for entry in path.parent.iterdir()] == [path.name]
    if kind == "file":
        assert path.read_text() == "old"
    else:
        assert [entry.name for entry in path.iterdir()] == ["old"]


def test_restore_replaces_a_symlink_output_into_a_read_only_cache_as_foreseen(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The output is a symlink into a cache on a filesystem mounted read-only, and its record now
    names another object that cache holds. A COPY restore stages its copy beside the link and
    renames it over the link, writes in the output's own directory, so it replaces the link, and
    the stage's preflight and the prediction foresee nothing: the read-only check reads where the
    write lands, not the link's target."""
    path, stored, cache_dir = _helper_stored_file(tmp_path)
    old = tmp_path / "old.txt"
    old.write_text("old")
    linked = cache.save_to_cache(old, cache_dir, checkout_mode=cache.CheckoutMode.COPY)
    path.parent.mkdir(parents=True)
    path.symlink_to(cache.get_cache_path(cache_dir, linked["hash"]))
    helpers.mount_read_only(monkeypatch, tmp_path / "cache")
    modes = [cache.CheckoutMode.COPY]
    state_dir = tmp_path / ".pivot"
    foreseen = cache.ForeseenRestores({}, workspace.Foreseen.empty(), state_dir)

    preflight = cache.restore_preflight_problem(
        path,
        stored,
        cache_dir,
        foreseen,
        checkout_modes=modes,
    )
    predicted = cache.restore_problem(
        path,
        stored,
        cache_dir,
        foreseen,
        published=cache.Published(cache_dir),
        checkout_modes=modes,
    )
    restored = cache.restore_from_cache(
        path, stored, cache_dir, checkout_modes=modes, state_dir=state_dir
    )

    assert isinstance(predicted, restore_record.Restored), predicted
    assert (preflight, restored) == (None, True)
    assert not path.is_symlink()
    assert path.read_text() == "content"


def test_restore_removes_a_killed_symlink_restore_s_link_into_a_read_only_cache_as_foreseen(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A killed SYMLINK-mode restore left its staging entry beside the output as a symlink into a
    cache on a filesystem mounted read-only. The restore's cleanup unlinks that link, a write in
    the output's own directory, then restores, and the prediction foresees the removal passing,
    not the cache's read-only mount."""
    path, stored, cache_dir = _helper_stored_file(tmp_path)
    path.parent.mkdir(parents=True)
    staging = cache.restore_staging_path(path)
    staging.symlink_to(cache.get_cache_path(cache_dir, stored["hash"]))
    helpers.mount_read_only(monkeypatch, tmp_path / "cache")
    modes = [cache.CheckoutMode.COPY]
    state_dir = tmp_path / ".pivot"

    predicted = cache.restore_problem(
        path,
        stored,
        cache_dir,
        cache.ForeseenRestores({}, workspace.Foreseen.empty(), state_dir),
        published=cache.Published(cache_dir),
        checkout_modes=modes,
    )
    restored = cache.restore_from_cache(
        path, stored, cache_dir, checkout_modes=modes, state_dir=state_dir
    )

    assert isinstance(predicted, restore_record.Restored), predicted
    assert restored is True
    assert not os.path.lexists(staging)
    assert path.read_text() == "content"


@pytest.fixture
def other_device_dir(tmp_path: pathlib.Path) -> Generator[pathlib.Path]:
    """A directory on another device than ``tmp_path``, removed afterwards; skips where this
    machine has none (``/dev/shm`` on the same device, or none to write)."""
    shm = pathlib.Path("/dev/shm")
    if not os.access(shm, os.W_OK) or os.stat(shm).st_dev == os.stat(tmp_path).st_dev:
        pytest.skip("no writable directory on another device than the test's")
    made = pathlib.Path(tempfile.mkdtemp(dir=shm))
    try:
        yield made
    finally:
        shutil.rmtree(made, ignore_errors=True)


@pytest.mark.parametrize(
    "modes",
    [[cache.CheckoutMode.HARDLINK], [cache.CheckoutMode.HARDLINK, cache.CheckoutMode.COPY]],
    ids=["hardlink", "hardlink-copy"],
)
def test_restore_problem_foresees_a_hard_link_across_devices(
    tmp_path: pathlib.Path, other_device_dir: pathlib.Path, modes: list[cache.CheckoutMode]
) -> None:
    """The cache is on another device than the output: a hard link fails there with EXDEV, so the
    restore copies where COPY comes next, and else fails, naming the object and the output, as
    the prediction of the restore says."""
    source = tmp_path / "source.txt"
    source.write_text("content")
    cache_dir = other_device_dir / "files"
    stored = cache.save_to_cache(source, cache_dir, checkout_mode=cache.CheckoutMode.COPY)
    record: FileHash = {"hash": stored["hash"], "isexec": False}
    path = tmp_path / "data" / "out.txt"

    foreseen = cache.restore_problem(
        path,
        record,
        cache_dir,
        cache.ForeseenRestores({}, workspace.Foreseen.empty(), tmp_path / ".pivot"),
        published=cache.Published(cache_dir),
        checkout_modes=modes,
    )
    if cache.CheckoutMode.COPY in modes:
        assert isinstance(foreseen, restore_record.Restored), foreseen
        assert cache.restore_from_cache(path, record, cache_dir, checkout_modes=modes)
        return
    met = _helper_met(
        lambda: cache.restore_from_cache(path, record, cache_dir, checkout_modes=modes)
    )

    assert isinstance(met, OSError) and isinstance(foreseen, OSError), (met, foreseen)
    assert [(error.errno, error.filename, error.filename2) for error in (foreseen, met)] == [
        (errno.EXDEV, str(cache.get_cache_path(cache_dir, record["hash"])), str(path))
    ] * 2
    assert not path.exists()


def test_restore_problem_takes_where_links_land_from_the_directory_the_run_leaves(
    tmp_path: pathlib.Path, other_device_dir: pathlib.Path
) -> None:
    """data/T@x, an old instance's output the run removes first, is a symlink to a directory on
    another device than the cache. Once the run removed the link, a HARDLINK restore of
    data/T@x/f.txt makes data/T@x a directory beside the cache's device and links there. The
    prediction, whose view records the removal, takes where the links land from the nearest
    directory that stands then, data (``cache._link_place``), not from the link's target, and
    foresees the link, not EXDEV."""
    source = tmp_path / "source.txt"
    source.write_text("content")
    source.chmod(0o644)
    cache_dir = tmp_path / "cache" / "files"
    stored = cache.save_to_cache(source, cache_dir, checkout_mode=cache.CheckoutMode.COPY)
    record: FileHash = {"hash": stored["hash"], "isexec": False}
    old = tmp_path / "data" / "T@x"
    old.parent.mkdir()
    old.symlink_to(other_device_dir)
    path = old / "f.txt"
    view = workspace.Foreseen.empty()
    view.remove([old])
    modes = [cache.CheckoutMode.HARDLINK]
    state_dir = tmp_path / ".pivot"

    foreseen = cache.restore_problem(
        path,
        record,
        cache_dir,
        cache.ForeseenRestores({}, view, state_dir),
        published=cache.Published(cache_dir),
        checkout_modes=modes,
    )
    old.unlink()
    restored = cache.restore_from_cache(
        path, record, cache_dir, checkout_modes=modes, state_dir=state_dir
    )

    assert isinstance(foreseen, restore_record.Restored), foreseen
    assert restored is True
    assert os.path.samefile(path, cache.get_cache_path(cache_dir, record["hash"]))


def _helper_restores_beside_a_refused_rename(
    monkeypatch: pytest.MonkeyPatch,
    path: pathlib.Path,
    record: FileHash,
    cache_dir: pathlib.Path,
    modes: list[cache.CheckoutMode],
    state_dir: pathlib.Path,
) -> tuple[
    restore_record.Restored | OSError | exceptions.CacheError | bool, bool, frozenset[pathlib.Path]
]:
    """With ``path``'s directory made sticky, the prediction of a restore of ``record`` at
    ``path`` with ``modes``, reading another user as the owner of that directory and of ``path``
    (``os.stat``, ``os.lstat``), where a rename of ``path`` meets EPERM; then the restore itself,
    and the bits the prediction foresees. Without root no test makes another user own an entry,
    so only what the prediction reads is another user's."""
    path.parent.chmod(0o1777)
    foreseen = cache.ForeseenRestores({}, workspace.Foreseen.empty(), state_dir)
    with monkeypatch.context() as other_user:
        helpers.stat_names_another_owner(other_user, path.parent, path)
        predicted = cache.restore_problem(
            path,
            record,
            cache_dir,
            foreseen,
            published=cache.Published(cache_dir),
            checkout_modes=modes,
        )
    restored = cache.restore_from_cache(
        path, record, cache_dir, checkout_modes=modes, state_dir=state_dir
    )
    return predicted, restored, foreseen.workspace.bits()


@pytest.mark.skipif(os.geteuid() == 0, reason="root renames any entry of a sticky directory")
def test_restore_problem_foresees_no_rename_of_a_hard_link_the_restore_leaves_in_place(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The output is already a hard link of its object, in a sticky directory where a rename of
    it would be refused: a HARDLINK-first restore leaves it as it is, staging and renaming
    nothing (``cache._already_checked_out``), and the prediction reads the same test, so it
    foresees no refusal of a rename the restore never makes."""
    path, record, cache_dir = _helper_stored_file(tmp_path)
    path.parent.mkdir(parents=True)
    target = cache.get_cache_path(cache_dir, record["hash"])
    os.link(target, path)
    modes = [cache.CheckoutMode.HARDLINK, cache.CheckoutMode.COPY]

    predicted, restored, bits = _helper_restores_beside_a_refused_rename(
        monkeypatch, path, record, cache_dir, modes, tmp_path / ".pivot"
    )

    assert isinstance(predicted, restore_record.Restored), predicted
    assert (restored, bits) == (True, set())
    assert os.path.samefile(path, target)
    assert [entry.name for entry in path.parent.iterdir()] == [path.name]


@pytest.mark.skipif(os.geteuid() == 0, reason="root renames any entry of a sticky directory")
def test_restore_problem_foresees_a_symlink_left_in_place_after_a_hard_link_across_devices(
    tmp_path: pathlib.Path, other_device_dir: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cache is on another device than the output, which is already a symlink to its object,
    in a sticky directory where a rename of it would be refused. A HARDLINK-then-SYMLINK
    restore's hard link fails with EXDEV; its SYMLINK checkout then finds the symlink already in
    place and leaves it as it is (``cache._already_checked_out``, read at each mode the restore
    tries, not only its first). The prediction reads the same test at the same mode, so it
    foresees no refusal of a rename the restore never makes."""
    source = tmp_path / "source.txt"
    source.write_text("content")
    cache_dir = other_device_dir / "files"
    stored = cache.save_to_cache(source, cache_dir, checkout_mode=cache.CheckoutMode.COPY)
    record: FileHash = {"hash": stored["hash"], "isexec": False}
    target = cache.get_cache_path(cache_dir, record["hash"])
    path = tmp_path / "data" / "out.txt"
    path.parent.mkdir()
    path.symlink_to(target)
    linked = os.lstat(path)
    modes = [cache.CheckoutMode.HARDLINK, cache.CheckoutMode.SYMLINK]

    predicted, restored, bits = _helper_restores_beside_a_refused_rename(
        monkeypatch, path, record, cache_dir, modes, tmp_path / ".pivot"
    )

    assert isinstance(predicted, restore_record.Restored), predicted
    assert (restored, bits) == (True, set())
    assert (os.readlink(path), os.lstat(path).st_ino) == (str(target), linked.st_ino)
    assert [entry.name for entry in path.parent.iterdir()] == [path.name]


def _helper_stored_directory(
    tmp_path: pathlib.Path, mode: cache.CheckoutMode
) -> tuple[pathlib.Path, DirHash, listing.DirListing, pathlib.Path]:
    """A directory of two files stored in the cache at ``tmp_path/cache/files`` with ``mode``
    (SYMLINK also makes its whole tree), its record, its listing, and the path data/out it is
    restored to, which does not exist."""
    source = tmp_path / "source"
    source.mkdir()
    (source / "a.txt").write_text("a")
    (source / "b.txt").write_text("b")
    cache_dir = tmp_path / "cache" / "files"
    stored = cache.save_to_cache(source, cache_dir, checkout_mode=mode)
    assert is_dir_hash(stored)
    members = cache.cached_listing(cache_dir, stored, published=None)
    assert members is not None
    return tmp_path / "data" / "out", stored, members, cache_dir


@pytest.mark.skipif(os.geteuid() == 0, reason="root searches a mode-000 directory")
@pytest.mark.parametrize("fault", ["a directory at its lock", "its tree unsearchable"])
def test_restore_problem_foresees_what_a_directory_restore_meets_before_its_checkouts(
    tmp_path: pathlib.Path, fault: str
) -> None:
    """A directory restore looks its whole tree up first, then takes its restore lock in the state
    directory's ``locks``: a directory standing at its lock file, or a tree directory this user
    cannot search, fails it before it writes, and the prediction of the restore meets the same
    error, naming the same path."""
    path, stored, members, cache_dir = _helper_stored_directory(
        tmp_path, cache.CheckoutMode.SYMLINK
    )
    state_dir = tmp_path / ".pivot"
    unsearchable = cache.tree_path(cache_dir, stored["hash"]).parent
    if fault == "a directory at its lock":
        (state_dir / "locks" / f".pivot_restore_lock_{cache._restore_target_token(path)}").mkdir(
            parents=True
        )
    else:
        unsearchable.chmod(0)
    modes = [cache.CheckoutMode.SYMLINK]
    try:
        foreseen = cache.restore_problem(
            path,
            stored,
            cache_dir,
            cache.ForeseenRestores({}, workspace.Foreseen.empty(), state_dir),
            published=cache.Published(cache_dir),
            members=members,
            checkout_modes=modes,
        )
        met = _helper_met(
            lambda: cache.restore_from_cache(
                path, stored, cache_dir, checkout_modes=modes, members=members, state_dir=state_dir
            )
        )
    finally:
        unsearchable.chmod(0o755)

    assert _helper_words(foreseen) == _helper_words(met), (foreseen, met)
    assert isinstance(met, OSError), met


@pytest.mark.skipif(os.geteuid() == 0, reason="root lists a directory without its read bit")
def test_restore_problem_foresees_a_directory_restore_into_a_directory_it_cannot_list(
    tmp_path: pathlib.Path,
) -> None:
    """A directory restore lists the directory its path goes in for stale temporaries before it
    writes: where this user can write in and search that directory but not list it, the restore
    fails there, and the prediction of the restore names that directory as the restore does."""
    path, stored, members, cache_dir = _helper_stored_directory(tmp_path, cache.CheckoutMode.COPY)
    path.parent.mkdir()
    path.parent.chmod(0o300)
    modes = [cache.CheckoutMode.COPY]
    try:
        foreseen = cache.restore_problem(
            path,
            stored,
            cache_dir,
            cache.ForeseenRestores({}, workspace.Foreseen.empty(), tmp_path / ".pivot"),
            published=cache.Published(cache_dir),
            members=members,
            checkout_modes=modes,
        )
        met = _helper_met(
            lambda: cache.restore_from_cache(
                path, stored, cache_dir, checkout_modes=modes, members=members
            )
        )
    finally:
        path.parent.chmod(0o755)

    assert (
        _helper_words(foreseen)
        == _helper_words(met)
        == (
            "PermissionError",
            errno.EACCES,
            str(path.parent),
        )
    )


# =============================================================================
# Hashing the workspace as the run's downloads leave the cache (a prediction)
# =============================================================================


def _helper_links_to_lost_objects(
    tmp_path: pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path, dict[str, DirManifestEntry]]:
    """A cache at ``tmp_path/cache`` and, beside it, a directory whose two files are symlinks to
    their objects, as a file-by-file symlink checkout leaves them, and a single file that is such
    a link; then the cache loses every object. Returns the cache, the workspace and each lost
    object's listing entry, by relpath."""
    files = tmp_path / "cache"
    work = tmp_path / "work"
    (work / "dir").mkdir(parents=True)
    entries = dict[str, DirManifestEntry]()
    for relpath, data in (("dir/a.txt", b"a\n"), ("dir/b.txt", b"bb\n"), ("single.txt", b"c\n")):
        source = tmp_path / "source"
        source.write_bytes(data)
        record = cache.save_to_cache(source, files, checkout_mode=cache.CheckoutMode.COPY)
        assert not is_dir_hash(record)
        target = cache.get_cache_path(pathlib.Path(os.path.realpath(files)), record["hash"])
        (work / relpath).symlink_to(target)
        entries[relpath] = DirManifestEntry(
            relpath=relpath.removeprefix("dir/"), hash=record["hash"], size=len(data), isexec=False
        )
    shutil.rmtree(files)
    files.mkdir()
    return files, work, entries


def test_a_link_to_an_object_a_download_publishes_is_hashed_as_that_objects_file(
    tmp_path: pathlib.Path,
) -> None:
    """The run's download of a remote row publishes each object the row names that the cache
    lacks, read-only, where nothing stands at its path; a symlink checkout's link to such an
    object is then that object's file. A prediction's hash given what the downloads publish
    (``cache.Published``) counts each link so: a directory member with the size its listing
    records and no execute bit, a single file by its object. A link to an object no download
    publishes, or one whose listing size nobody read, stays out of the hash, as it does now."""
    files, work, entries = _helper_links_to_lost_objects(tmp_path)
    members = [entries["dir/a.txt"], entries["dir/b.txt"]]
    listed = listing.DirListing(files=members, empty_dirs=[])
    published = cache.Published(files)
    published.add_row(
        [entry["hash"] for entry in entries.values()],
        {"0123456789abcdef": listed},
    )
    sizeless = cache.Published(files)
    sizeless.add_row([entry["hash"] for entry in members], {})

    now = cache.hash_directory(work / "dir", cache_dir=files, view=disk.DISK, published=None)
    foreseen = cache.hash_directory(
        work / "dir", cache_dir=files, published=published, view=workspace.Foreseen.empty()
    )
    unsized = cache.hash_directory(
        work / "dir", cache_dir=files, published=sizeless, view=workspace.Foreseen.empty()
    )
    single = cache.hash_file_record(
        work / "single.txt", published=published, view=workspace.Foreseen.empty()
    )
    with pytest.raises(FileNotFoundError):
        cache.hash_file_record(
            work / "single.txt", published=sizeless, view=workspace.Foreseen.empty()
        )

    assert now["listing"]["files"] == []
    assert foreseen["listing"] == listed
    assert unsized["listing"]["files"] == []
    assert single == FileHash(hash=entries["single.txt"]["hash"], isexec=False)


def test_a_link_to_an_object_whose_path_an_entry_holds_is_not_foreseen(
    tmp_path: pathlib.Path,
) -> None:
    """A download keeps an entry that stands at its object's path (``publish_cache_object``), a
    symlink to nothing here, so the link stays a link to no object after it: a prediction's hash
    of the file fails as the run's does."""
    files, work, entries = _helper_links_to_lost_objects(tmp_path)
    single = entries["single.txt"]["hash"]
    held = cache.get_cache_path(files, single)
    held.parent.mkdir()
    held.symlink_to(tmp_path / "nothing")
    published = cache.Published(files)
    published.add_row([single], {})

    with pytest.raises(FileNotFoundError):
        cache.hash_file_record(
            work / "single.txt", published=published, view=workspace.Foreseen.empty()
        )


def test_a_published_object_takes_its_size_from_a_download_then_the_checked_listing_then_the_remote(
    tmp_path: pathlib.Path,
) -> None:
    """A link to an object a remote row names takes the size a listing that row's read
    downloaded records for it; else the one the listing the caller compares with records, read
    only where a downloaded listing leaves a key unsized; else the remote's. An absent remote
    object stays without a size. Nothing keeps a size."""
    downloaded, checked, remote, absent = "1" * 16, "2" * 16, "3" * 16, "4" * 16
    asked = list[list[str]]()

    def read_sizes(hashes: list[str]) -> dict[str, int | None]:
        asked.append(sorted(hashes))
        return {content_hash: 7 if content_hash == remote else None for content_hash in hashes}

    reads_of_listing = list[str]()

    def listed() -> listing.DirListing:
        reads_of_listing.append("read")
        return listing.DirListing(
            files=[DirManifestEntry(relpath="b", hash=checked, size=6, isexec=False)],
            empty_dirs=[],
        )

    published = cache.Published(tmp_path / "files", read_sizes=read_sizes)
    members = listing.DirListing(
        files=[DirManifestEntry(relpath="a", hash=downloaded, size=5, isexec=False)],
        empty_dirs=[],
    )
    published.add_row([downloaded, checked, remote, absent], {"0123456789abcdef": members})

    alone = published.sizes_of({downloaded}, listed)
    every = published.sizes_of({downloaded, checked, remote, absent}, listed)

    assert alone == {downloaded: 5}
    assert every == {downloaded: 5, checked: 6, remote: 7}
    assert reads_of_listing == ["read"]
    assert asked == [sorted([remote, absent])]


@pytest.fixture
def no_cache_refuses_links(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cache, "_UNREGISTERED_ROOTS", {})


@pytest.mark.usefixtures("no_cache_refuses_links")
@pytest.mark.parametrize("modes", [["hardlink", "copy"], ["copy"]])
def test_a_directory_that_is_a_link_to_its_cache_tree_leaves_the_tree_as_it_is(
    tmp_path: pathlib.Path, modes: list[str]
) -> None:
    """Its files are the cache's own: a copy in the place of one could be written through it."""
    output, cache_dir = tmp_path / "output", tmp_path / "store" / "files"
    output.mkdir()
    (output / "one.txt").write_bytes(b"made")
    hashed = cache.hash_directory(output, view=disk.DISK, published=None)
    cache.store_hashed_output(output, hashed, cache_dir, [cache.CheckoutMode.SYMLINK])
    assert output.is_symlink()
    before = (output / "one.txt").stat()
    cache.refuse_links_from(cache_dir.parent, [cache_dir.parent])

    cache.store_hashed_output(
        output, hashed, cache_dir, [cache.CheckoutMode(mode) for mode in modes]
    )

    after = (output / "one.txt").stat()
    assert (after.st_ino, after.st_mode) == (before.st_ino, before.st_mode)


@pytest.mark.usefixtures("no_cache_refuses_links")
def test_an_output_below_a_link_to_a_cache_tree_leaves_the_tree_as_it_is(
    tmp_path: pathlib.Path,
) -> None:
    """The link leads to the tree of another output, which holds a file of the same bytes."""
    other, cache_dir = tmp_path / "other", tmp_path / "store" / "files"
    (other / "below").mkdir(parents=True)
    (other / "below" / "one.txt").write_bytes(b"made")
    hashed = cache.hash_directory(other, view=disk.DISK, published=None)
    cache.store_hashed_output(other, hashed, cache_dir, [cache.CheckoutMode.SYMLINK])
    (tmp_path / "mine").symlink_to(other.resolve())
    output = tmp_path / "mine" / "below"
    own = cache.hash_directory(output, view=disk.DISK, published=None)
    before = (output / "one.txt").stat()
    cache.refuse_links_from(cache_dir.parent, [cache_dir.parent])

    cache.store_hashed_output(
        output, own, cache_dir, [cache.CheckoutMode.HARDLINK, cache.CheckoutMode.COPY]
    )

    after = (output / "one.txt").stat()
    assert (after.st_ino, after.st_mode) == (before.st_ino, before.st_mode)


@pytest.mark.usefixtures("no_cache_refuses_links")
@pytest.mark.parametrize("above", ["cache", "."])
@pytest.mark.parametrize("kind", ["file", "directory"])
def test_a_link_into_the_cache_becomes_a_copy_where_no_link_may_be(
    tmp_path: pathlib.Path, kind: str, above: str
) -> None:
    """The run left it since it has the same bytes, and its commit finds the cache read-only. The
    register lies in the cache, or above the store, where the output is too."""
    output, cache_dir = tmp_path / "output", tmp_path / "cache"
    file = output if kind == "file" else output / "one.txt"
    file.parent.mkdir(exist_ok=True)
    file.write_bytes(b"made")
    hashed: FileHash | listing.HashedDirectory = (
        FileHash(hash=cache.hash_file(file)[0], isexec=False)
        if kind == "file"
        else cache.hash_directory(output, view=disk.DISK, published=None)
    )
    cache.store_hashed_output(output, hashed, cache_dir, [cache.CheckoutMode.HARDLINK])
    assert file.stat().st_nlink == 2
    cache.refuse_links_from(cache_dir, [cache_dir, tmp_path / above])

    cache.store_hashed_output(
        output, hashed, cache_dir, [cache.CheckoutMode.HARDLINK, cache.CheckoutMode.COPY]
    )

    assert file.read_bytes() == b"made"
    assert file.stat().st_nlink == 1
    assert os.access(file, os.W_OK)
