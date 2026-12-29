"""A cache object that something outside Pivot wrote to is not used as the content its name says.

A checkout links an output to its cache object, so a program that writes to the output in place
changes the object too. Each case here writes through such a link, or to the object itself."""

from __future__ import annotations

import logging
import os
import pathlib
import subprocess
import sys
import time
import types
from typing import TYPE_CHECKING

import pytest
import xxhash

from pivot import exceptions
from pivot.storage import cache, disk, listing, regular_file, written_since
from pivot.types import FileHash, is_dir_hash
from tests import helpers

if TYPE_CHECKING:
    import io

_PIVOT = str(pathlib.Path(sys.executable).with_name("pivot"))

_PIPELINE = """\
import pathlib
import tempfile

from pivot import Pipeline, stage


@stage
def shout(words: str) -> str:
    return words.upper()


@stage
def spread(words: str) -> pathlib.Path:
    out = pathlib.Path(tempfile.mkdtemp()) / "out"
    out.mkdir()
    for word in words.split():
        (out / f"{word}.txt").write_text(word)
    return out


with Pipeline("p") as pipeline:
    words = pipeline.input("words.txt", t=str)
    shout(words)
    spread(words)
"""


def _helper_write(path: pathlib.Path, text: str, *, mode_back: bool) -> None:
    """Write ``text`` over the bytes of ``path`` in place, as a program that made it writable
    does; with ``mode_back`` it takes its write permission away again."""
    mode = path.stat().st_mode & 0o777
    path.chmod(mode | 0o200)
    path.write_text(text)
    if mode_back:
        path.chmod(mode)


def _helper_needs_creation_times(directory: pathlib.Path) -> None:
    probe = directory / "probe"
    probe.write_text("")
    probe.chmod(0o444)
    if written_since.look(probe).unwritten:
        pytest.skip("this file system keeps no creation time, so only a file's mode tells")


def _helper_cache(root: pathlib.Path) -> pathlib.Path:
    cache_dir = root / ".pivot" / "cache" / "files"
    cache_dir.mkdir(parents=True)
    return cache_dir


def _helper_stored(root: pathlib.Path, cache_dir: pathlib.Path) -> tuple[pathlib.Path, str]:
    """The object of a stored file that holds ``right``, and its hash."""
    source = root / "source.txt"
    source.write_text("right")
    key = xxhash.xxh64(b"right").hexdigest()
    stored = cache.get_cache_path(cache_dir, key)
    cache.copy_to_cache(source, stored)
    return stored, key


@pytest.mark.parametrize(
    ("created", "mode", "unwritten"),
    [
        pytest.param(0.0, 0o444, True, id="the-time-macos-keeps-of-a-copy"),
        pytest.param(5.0, 0o444, True, id="created-after-its-content"),
        pytest.param(-0.001, 0o444, False, id="written-1-ms-after-its-creation"),
        pytest.param(5.0, 0o644, False, id="writable"),
        pytest.param(None, 0o444, True, id="no-creation-time"),
    ],
)
def test_the_look_where_the_system_tells_the_creation_time_in_a_stat(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    created: float | None,
    mode: int,
    unwritten: bool,
) -> None:
    """``created`` is seconds after the file's modification time."""
    path = tmp_path / "object"
    path.write_text("right")
    path.chmod(mode)
    found = path.stat()
    told = types.SimpleNamespace(st_mode=found.st_mode, st_mtime_ns=found.st_mtime_ns)
    if created is not None:
        told.st_birthtime = found.st_mtime_ns / 1_000_000_000 + created

    def lstat(_path: pathlib.Path) -> types.SimpleNamespace:
        return told

    monkeypatch.setattr(written_since, "_STATX", None)
    monkeypatch.setattr(os, "lstat", lstat)

    assert written_since.look(path).unwritten is unwritten


@pytest.mark.parametrize("mode_back", [False, True], ids=["writable", "mode-back"])
def test_a_changed_object_is_absent_and_named_in_one_warning(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture, mode_back: bool
) -> None:
    if mode_back:
        _helper_needs_creation_times(tmp_path)
    cache_dir = _helper_cache(tmp_path)
    stored, key = _helper_stored(tmp_path, cache_dir)
    assert cache.resolve_cache_object_path(cache_dir, key) == stored
    assert cache.has_cache_object(cache_dir, key)
    assert not cache.is_damaged_object(stored)

    _helper_write(stored, "wrong", mode_back=mode_back)

    with caplog.at_level(logging.WARNING):
        assert cache.resolve_cache_object_path(cache_dir, key) is None
        assert not cache.has_cache_object(cache_dir, key)
        assert cache.is_damaged_object(stored)
    (record,) = caplog.records
    assert str(stored) in record.getMessage()


def test_an_object_written_with_its_own_bytes_is_used(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    cache_dir = _helper_cache(tmp_path)
    stored, key = _helper_stored(tmp_path, cache_dir)

    _helper_write(stored, "right", mode_back=False)

    assert cache.has_cache_object(cache_dir, key)
    assert not caplog.records


def test_a_second_write_after_the_object_was_read_is_seen(tmp_path: pathlib.Path) -> None:
    cache_dir = _helper_cache(tmp_path)
    stored, key = _helper_stored(tmp_path, cache_dir)
    _helper_write(stored, "right", mode_back=False)
    assert cache.has_cache_object(cache_dir, key)

    _helper_write(stored, "wrong", mode_back=False)

    assert not cache.has_cache_object(cache_dir, key)


def test_a_store_puts_the_right_object_in_place_of_a_changed_one_alone(
    tmp_path: pathlib.Path,
) -> None:
    cache_dir = _helper_cache(tmp_path)
    stored, key = _helper_stored(tmp_path, cache_dir)
    first = stored.stat().st_ino
    cache.copy_to_cache(tmp_path / "source.txt", stored)
    assert stored.stat().st_ino == first, "a checkout may be about to link the object it found"

    _helper_write(stored, "wrong", mode_back=False)
    cache.copy_to_cache(tmp_path / "source.txt", stored)

    assert stored.read_text() == "right"
    assert cache.has_cache_object(cache_dir, key)


@pytest.mark.parametrize("links", [True, False], ids=["links", "no-links"])
def test_a_published_file_replaces_a_changed_object_alone(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, links: bool
) -> None:
    cache_dir = _helper_cache(tmp_path)
    stored, _ = _helper_stored(tmp_path, cache_dir)
    if not links:

        def _refuse(*_args: object, **_kwargs: object) -> None:
            raise PermissionError(1, "Operation not permitted")

        monkeypatch.setattr(os, "link", _refuse)
    staged = tmp_path / "staged"
    staged.write_text("right")
    assert not cache.publish_cache_object(staged, stored)

    _helper_write(stored, "wrong", mode_back=False)

    assert cache.publish_cache_object(staged, stored)
    assert stored.read_text() == "right"


@pytest.mark.parametrize("state", ["changed", "missing", "right"])
def test_a_prediction_knows_that_a_download_replaces_a_changed_object(
    tmp_path: pathlib.Path, state: str
) -> None:
    cache_dir = _helper_cache(tmp_path)
    stored, key = _helper_stored(tmp_path, cache_dir)
    if state == "changed":
        _helper_write(stored, "wrong", mode_back=False)
    elif state == "missing":
        stored.unlink()

    def _remote(asked: str) -> bytes:
        assert asked == key
        return b"right"

    without = cache.Published(cache_dir, read_object=_remote)
    planned = cache.Published(cache_dir, read_object=_remote, objects={key})

    assert (without.holds(key), planned.holds(key)) == (state == "right", True)
    assert planned.object_bytes(key) == (None if state == "right" else b"right")
    staged = tmp_path / "staged"
    staged.write_bytes(b"right")
    assert cache.publish_cache_object(staged, stored) is (state != "right"), "as predicted"
    assert planned.file_bytes(key) == stored.read_bytes() == b"right"


def test_a_changed_listing_is_refused_in_the_listings_own_words(tmp_path: pathlib.Path) -> None:
    cache_dir = _helper_cache(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    (out / "a.txt").write_text("right")
    record = cache.save_to_cache(out, cache_dir, checkout_modes=[cache.CheckoutMode.COPY])
    assert is_dir_hash(record)

    _helper_write(cache.get_cache_path(cache_dir, record["hash"]), "wrong", mode_back=False)

    with pytest.raises(exceptions.CachedListingHashError, match="not to"):
        cache.cached_listing(cache_dir, record, published=None)


def test_a_file_stored_in_the_clock_tick_it_was_written_in_counts_as_unwritten(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its copy then has a modification time equal to its creation, as a later write gives it."""
    _helper_needs_creation_times(tmp_path)
    copy_open_file = regular_file.copy_open_file

    def copy_in_one_tick(source: io.FileIO, src: pathlib.Path, dst: pathlib.Path) -> None:
        copy_open_file(source, src, dst)
        written_since.sign(dst)
        os.utime(dst, ns=(0, dst.stat().st_mtime_ns + 1))
        assert not written_since.look(dst).unwritten
        os.utime(src, ns=(0, time.time_ns() + 3_600_000_000_000))  # As new as the copy, or newer

    monkeypatch.setattr(regular_file, "copy_open_file", copy_in_one_tick)
    stored, _ = _helper_stored(tmp_path, _helper_cache(tmp_path))

    assert written_since.look(stored).unwritten


def test_a_stored_listing_counts_as_unwritten(tmp_path: pathlib.Path) -> None:
    cache_dir = _helper_cache(tmp_path)
    data = b"a listing"
    key = xxhash.xxh64(data).hexdigest()

    listing.store_object(cache_dir, key, data)

    assert written_since.look(cache.get_cache_path(cache_dir, key)).unwritten


def test_a_commit_records_no_hash_for_a_linked_file_written_since(tmp_path: pathlib.Path) -> None:
    """A committed file is its cache object, so its hash is known without a read, until something
    writes to it."""
    _helper_needs_creation_times(tmp_path)
    cache_dir = _helper_cache(tmp_path)
    stored, key = _helper_stored(tmp_path, cache_dir)
    output = tmp_path / "output.txt"
    output.hardlink_to(stored)
    record = FileHash(hash=key, isexec=False)

    known = cache.known_file_hashes(output, record, cache_dir=cache_dir, hashed={})
    helpers.write_in_place(output, b"other", hidden=False)
    since = cache.known_file_hashes(output, record, cache_dir=cache_dir, hashed={})

    assert [(path, file_hash) for path, _, file_hash in known] == [(str(output), key)]
    assert not since


def test_the_quick_answer_refuses_what_the_long_one_refuses(tmp_path: pathlib.Path) -> None:
    """The directory is one that nobody may write, older than its creation: like an object that
    nothing wrote to, in all but its kind."""
    cache_dir = _helper_cache(tmp_path)
    _, key = _helper_stored(tmp_path, cache_dir)
    link = cache.get_cache_path(cache_dir, "f" * 16)
    link.parent.mkdir()
    link.symlink_to(cache.get_cache_path(cache_dir, key))
    directory = cache.get_cache_path(cache_dir, "e" * 16)
    directory.mkdir(parents=True)
    directory.chmod(0o555)
    os.utime(directory, ns=(0, 0))
    assert written_since.look(directory).unwritten

    for absent in ("f" * 16, "e" * 16, "d" * 16):
        assert not cache.has_cache_object(cache_dir, absent)
        assert cache.resolve_cache_object_path(cache_dir, absent) is None


@pytest.mark.parametrize("mode_back", [False, True], ids=["writable", "mode-back"])
def test_a_linked_tree_with_a_changed_file_is_not_linked_again(
    tmp_path: pathlib.Path, mode_back: bool
) -> None:
    if mode_back:
        _helper_needs_creation_times(tmp_path)
    cache_dir = _helper_cache(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    (out / "a.txt").write_text("right")
    symlinks = [cache.CheckoutMode.SYMLINK]
    record = cache.save_to_cache(out, cache_dir, checkout_modes=symlinks)
    assert is_dir_hash(record)
    members = cache.cached_listing(cache_dir, record, published=None)
    assert members is not None
    assert cache.linked_tree(record, members, cache_dir, symlinks) is not None

    _helper_write(out / "a.txt", "wrong", mode_back=mode_back)

    assert cache.linked_tree(record, members, cache_dir, symlinks) is None


def test_a_save_of_a_link_to_a_changed_object_records_the_bytes_it_reads(
    tmp_path: pathlib.Path,
) -> None:
    cache_dir = _helper_cache(tmp_path)
    out = tmp_path / "out.txt"
    out.write_text("right")
    symlinks = [cache.CheckoutMode.SYMLINK]
    first = cache.save_to_cache(out, cache_dir, checkout_modes=symlinks)
    assert out.is_symlink()

    _helper_write(out, "other", mode_back=False)

    second = cache.save_to_cache(out, cache_dir, checkout_modes=symlinks)
    assert (first["hash"], second["hash"]) == (
        xxhash.xxh64(b"right").hexdigest(),
        xxhash.xxh64(b"other").hexdigest(),
    )


def _helper_pivot(root: pathlib.Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [_PIVOT, *args],
        cwd=root,
        env=os.environ | {"COLUMNS": "1000"},
        capture_output=True,
        text=True,
        timeout=300,
    )


@pytest.mark.parametrize("mode_back", [False, True], ids=["writable", "mode-back"])
@pytest.mark.parametrize("checkout", ["hardlink", "symlink"])
def test_a_run_makes_an_output_again_whose_object_changed(
    tmp_path: pathlib.Path, checkout: str, mode_back: bool
) -> None:
    if mode_back:
        _helper_needs_creation_times(tmp_path)
    root = tmp_path / "project"
    (root / "data" / "raw").mkdir(parents=True)
    (root / ".git").mkdir()
    (root / "pipeline.py").write_text(_PIPELINE)
    (root / "data" / "raw" / "words.txt").write_text("one two")
    for command in (["init"], ["config", "set", "cache.checkout_mode", checkout], ["repro"]):
        done = _helper_pivot(root, *command)
        assert done.returncode == 0, done.stdout + done.stderr
    shouted = root / "data" / "p" / "shout.txt"
    one = root / "data" / "p" / "spread.dat" / "one.txt"
    assert (shouted.read_text(), one.read_text()) == ("ONE TWO", "one")

    _helper_write(shouted, "wrong", mode_back=mode_back)
    _helper_write(one, "wrong", mode_back=mode_back)
    done = _helper_pivot(root, "repro")

    assert done.returncode == 0, done.stdout + done.stderr
    assert (shouted.read_text(), one.read_text()) == ("ONE TWO", "one"), done.stdout
    assert "2 ran, 0 cached" in done.stdout + done.stderr
    assert "was changed outside Pivot" in done.stdout + done.stderr
    assert disk.DISK.lstat(shouted).st_mode & 0o222 == 0 or shouted.is_symlink()
