"""The committed directory listing: its bytes, the hash it gives a directory, and its path."""

from __future__ import annotations

import errno
import functools
import logging
import os
import pathlib
import shutil
from typing import TYPE_CHECKING, NamedTuple
from unittest import mock

import hypothesis
import hypothesis.strategies as st
import pytest
import xxhash

from pivot import exceptions, types
from pivot.storage import cache, listing, lock, workspace
from tests import xxh64_forge

if TYPE_CHECKING:
    from collections.abc import Callable

    from pytest_mock import MockerFixture

_A = xxhash.xxh64(b"a").hexdigest()
_RUN = xxhash.xxh64(b"#!/bin/sh\n").hexdigest()


def _helper_files(*rows: tuple[str, str, int, bool]) -> list[types.DirManifestEntry]:
    return [
        types.DirManifestEntry(relpath=relpath, hash=digest, size=size, isexec=isexec)
        for relpath, digest, size, isexec in rows
    ]


def _helper_record(data: bytes, size: int, nfiles: int) -> types.DirHash:
    return types.DirHash(hash=xxhash.xxh64(data).hexdigest(), size=size, nfiles=nfiles)


# =============================================================================
# Bytes
# =============================================================================


def test_encode_writes_a_line_per_file_and_per_empty_directory_sorted_by_path_bytes() -> None:
    data = listing.encode(
        listing.DirListing(
            files=_helper_files(
                ("bin/run.sh", _RUN, 10, True), ("a.txt", _A, 1, False), ("bin-z", _A, 1, False)
            ),
            empty_dirs=["empty", "bin/sub"],
        )
    )

    assert (
        data
        == (
            f"{_A} 1 - a.txt\n"
            + f"{_A} 1 - bin-z\n"
            + f"{_RUN} 10 x bin/run.sh\n"
            + "- - - bin/sub/\n"
            + "- - - empty/\n"
        ).encode()
    )


def test_an_empty_directory_listing_is_empty() -> None:
    assert listing.encode(listing.DirListing(files=[], empty_dirs=[])) == b""


@pytest.mark.parametrize(
    ("name", "field"),
    [
        pytest.param("plain name.txt", b"plain name.txt", id="inner-space"),
        pytest.param("caf\u00e9.txt", "caf\u00e9.txt".encode(), id="utf-8"),
        pytest.param('mid"quote', b'mid"quote', id="inner-quote"),
        pytest.param("new\nline", b'"new\\nline"', id="newline"),
        pytest.param("tab\tname", b'"tab\\tname"', id="tab"),
        pytest.param("cr\rname", b'"cr\\rname"', id="carriage-return"),
        pytest.param(" lead", b'" lead"', id="leading-space"),
        pytest.param("trail ", b'"trail "', id="trailing-space"),
        pytest.param("a\\b", b'"a\\\\b"', id="backslash"),
        pytest.param('"q', b'"\\"q"', id="leading-quote"),
        pytest.param("bell\x07", b'"bell\\007"', id="control"),
        pytest.param("del\x7f", b'"del\\177"', id="delete"),
        pytest.param(os.fsdecode(b"\xff.bin"), b'"\\377.bin"', id="not-utf-8"),
    ],
)
def test_a_name_round_trips_and_the_listing_stays_utf8(name: str, field: bytes) -> None:
    files = _helper_files((name, _A, 1, False))
    empty = [f"{name}-dir"]

    data = listing.encode(listing.DirListing(files=files, empty_dirs=empty))

    assert f"{_A} 1 - ".encode() + field + b"\n" in data
    data.decode("utf-8")
    assert listing.decode(data) == listing.DirListing(files=files, empty_dirs=empty)


_NAME_SEGMENTS = st.text(
    alphabet=st.characters(codec=None, exclude_characters="/\x00", exclude_categories=("Cs",))
    | st.sampled_from([os.fsdecode(b"\xff"), os.fsdecode(b"\x80"), "\udcfe", " ", '"', "\\"]),
    min_size=1,
    max_size=6,
).filter(lambda segment: segment not in (".", ".."))


@hypothesis.given(
    names=st.lists(
        st.lists(_NAME_SEGMENTS, min_size=1, max_size=3).map("/".join),
        min_size=1,
        max_size=8,
        unique=True,
    )
)
def test_encode_writes_every_name_as_its_quoted_field_in_path_byte_order(
    names: list[str],
) -> None:
    """The fast path for plain UTF-8 names and the general path agree: each line's field is
    `_field` of the path's bytes, and lines sort by those bytes."""
    files = _helper_files(*((name, _A, 1, False) for name in names))

    data = listing.encode(listing.DirListing(files=files, empty_dirs=[]))

    expected = b"".join(
        f"{_A} 1 - {listing._field(raw)}\n".encode()
        for raw in sorted(os.fsencode(name) for name in names)
    )
    assert data == expected


@pytest.mark.parametrize(
    "data",
    [
        pytest.param(b"0123456789abcde 1 - a\n", id="short-hash"),
        pytest.param(b"0123456789ABCDEF 1 - a\n", id="upper-case-hash"),
        pytest.param(f"{_A} 1 - a".encode(), id="no-final-newline"),
        pytest.param(f"{_A} 1 - b\n{_A} 1 - a\n".encode(), id="unsorted"),
        pytest.param(f"{_A} 1 - a\n{_A} 1 - a\n".encode(), id="duplicate"),
        pytest.param(f"{_A} 1 - ../a\n".encode(), id="traversal"),
        pytest.param(f"{_A} 1 - /a\n".encode(), id="absolute"),
        pytest.param(f"{_A} one - a\n".encode(), id="bad-size"),
        pytest.param(f"{_A} -1 - a\n".encode(), id="negative-size"),
        pytest.param(f"{_A} 1 y a\n".encode(), id="bad-exec-flag"),
        pytest.param(b"- - - a\n", id="empty-dir-without-slash"),
        pytest.param(f'{_A} 1 - "a\n'.encode(), id="unterminated-quote"),
        pytest.param(f"{_A} 1 - a/\n".encode(), id="file-with-slash"),
        pytest.param(b"\xff\n", id="not-utf-8"),
        pytest.param(f'{_A} 1 - "a"\n'.encode(), id="quoted-plain-path"),
        pytest.param(f'{_A} 1 - "a\\011b"\n'.encode(), id="octal-for-named-escape"),
        pytest.param(f"{_A} 1 - a\tb\n".encode(), id="unquoted-tab"),
        pytest.param(f"{_A} 1 - a \n".encode(), id="unquoted-trailing-space"),
        pytest.param(f"{_A} 1 - a\\b\n".encode(), id="unquoted-backslash"),
        pytest.param(f"{_A} 1 - a\n- - - a/\n".encode(), id="file-and-empty-dir-same-path"),
        pytest.param(f"{_A} 1 - a\n{_A} 1 - a/b\n".encode(), id="file-inside-a-file"),
        pytest.param(f"- - - a/\n{_A} 1 - a/b\n".encode(), id="file-inside-an-empty-dir"),
        pytest.param(b"- - - a/\n- - - a/b/\n", id="empty-dir-inside-an-empty-dir"),
    ],
)
def test_decode_refuses_a_malformed_listing(data: bytes) -> None:
    with pytest.raises(exceptions.CorruptListingError):
        listing.decode(data)


def test_a_directory_hash_is_the_hash_of_its_listing(tmp_path: pathlib.Path) -> None:
    root = tmp_path / "x"
    (root / "bin").mkdir(parents=True)
    (root / "empty").mkdir()
    (root / "a.txt").write_bytes(b"a")
    (root / "bin" / "run.sh").write_bytes(b"#!/bin/sh\n")
    (root / "bin" / "run.sh").chmod(0o755)

    hashed = cache.hash_directory(root, view=workspace.DISK, published=None)

    expected = f"{_A} 1 - a.txt\n{_RUN} 10 x bin/run.sh\n- - - empty/\n".encode()
    assert hashed["data"] == expected
    assert hashed["record"] == _helper_record(expected, size=11, nfiles=2)
    assert listing.decode(hashed["data"]) == hashed["listing"]


# =============================================================================
# Reading a listing: the committed file, else the cache object, checked against the record
# =============================================================================


def test_read_takes_the_committed_file_and_refuses_one_that_does_not_hash_to_the_record(
    tmp_path: pathlib.Path,
) -> None:
    data = f"{_A} 1 - a.txt\n".encode()
    record = _helper_record(data, size=1, nfiles=1)
    committed = tmp_path / "s=k.listing"
    committed.write_bytes(data)

    assert listing.read(
        committed, record, tmp_path / "cache", view=workspace.DISK, published=None
    ) == listing.decode(data)

    committed.write_bytes(data.replace(b" 1 - ", b" 2 - "))
    with pytest.raises(exceptions.CorruptListingError, match=r"s=k\.listing") as info:
        listing.read(committed, record, tmp_path / "cache", view=workspace.DISK, published=None)
    assert record["hash"] in str(info.value)


@pytest.mark.parametrize("committed_state", ["valid", "missing", "stale"])
@pytest.mark.parametrize("downloaded_as", ["object", "listing"])
def test_read_uses_downloads_only_when_the_committed_listing_cannot_supply_its_members(
    tmp_path: pathlib.Path, committed_state: str, downloaded_as: str
) -> None:
    """A valid committed listing stays readable even if the pending remote object is damaged.
    A missing or stale listing still uses the earlier row's download.
    """
    data = f"{_A} 1 - a.txt\n".encode()
    record = _helper_record(data, size=1, nfiles=1)
    cache_dir = tmp_path / "files"
    committed = tmp_path / "s=k.listing"
    if committed_state != "missing":
        committed.write_bytes(data if committed_state == "valid" else b"stale\n")
    remote_reads = list[str]()

    def read_object(key: str) -> bytes:
        remote_reads.append(key)
        assert key == record["hash"]
        return b"damaged remote object" if committed_state == "valid" else data

    published = cache.Published(cache_dir, read_object=read_object)
    members = listing.DirListing(files=_helper_files(("a.txt", _A, 1, False)), empty_dirs=[])
    published.add_row(
        [record["hash"]], {record["hash"]: members} if downloaded_as == "listing" else {}
    )

    found = listing.read(
        committed, record, cache_dir, view=workspace.Foreseen.empty(), published=published
    )

    assert found == members
    assert remote_reads == (
        [record["hash"]] if downloaded_as == "object" and committed_state != "valid" else []
    )
    assert not cache.get_cache_path(cache_dir, record["hash"]).exists()


def test_read_falls_back_to_the_cache_object_at_the_directory_hash(
    tmp_path: pathlib.Path,
) -> None:
    data = f"{_A} 1 - a.txt\n".encode()
    record = _helper_record(data, size=1, nfiles=1)
    cache_dir = tmp_path / "files"
    listing.store_object(cache_dir, record["hash"], data)

    absent = tmp_path / "absent.listing"
    assert listing.read(
        absent, record, cache_dir, view=workspace.DISK, published=None
    ) == listing.decode(data)
    assert listing.read(
        None, record, cache_dir, view=workspace.DISK, published=None
    ) == listing.decode(data)


def test_a_listing_that_does_not_match_its_record_falls_back_to_the_cache_object_unless_strict(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A shared input listing a later run moved on, or a lock reverted without its listing,
    reads the immutable cache object at the record's hash, warning once while the listing file is
    unchanged on disk and again once it changes; `pivot verify` reads strictly, since a fresh
    clone has no cache to fall back on."""
    old_data = f"{_A} 1 - a.txt\n".encode()
    record = _helper_record(old_data, size=1, nfiles=1)
    cache_dir = tmp_path / "files"
    committed = tmp_path / "=inputs" / "data.listing"
    committed.parent.mkdir()
    committed.write_bytes(f"{_A} 1 - b.txt\n".encode())
    os.utime(committed, ns=(1_000_000_000, 1_000_000_000))

    with pytest.raises(exceptions.CorruptListingError, match=r"data\.listing"):
        listing.read(committed, record, cache_dir, view=workspace.DISK, published=None)

    listing.store_object(cache_dir, record["hash"], old_data)
    with caplog.at_level(logging.WARNING):
        first = listing.read(committed, record, cache_dir, view=workspace.DISK, published=None)
        second = listing.read(committed, record, cache_dir, view=workspace.DISK, published=None)
        once = [r.getMessage() for r in caplog.records if "data.listing" in r.getMessage()]
        os.utime(committed, ns=(2_000_000_000, 2_000_000_000))
        listing.read(committed, record, cache_dir, view=workspace.DISK, published=None)
    with pytest.raises(exceptions.CorruptListingError, match=r"data\.listing"):
        listing.read(
            committed,
            record,
            cache_dir,
            view=workspace.DISK,
            on_stale=listing.OnStale.REFUSE,
            published=None,
        )

    assert first == second == listing.decode(old_data)
    assert len(once) == 1, once
    warnings = [r.getMessage() for r in caplog.records if "data.listing" in r.getMessage()]
    assert len(warnings) == 2, warnings


def test_a_committed_listing_that_cannot_be_read_again_after_a_clean_read_is_named_again(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A committed listing that cannot be read (a symbolic link to itself, whose state reads as
    the same each time) is passed over for the cache's copy with a warning; a read that finds
    the file readable shows that problem gone, so the loop put back is named again."""
    data = f"{_A} 1 - a.txt\n".encode()
    record = _helper_record(data, size=1, nfiles=1)
    cache_dir = tmp_path / "files"
    listing.store_object(cache_dir, record["hash"], data)
    committed = tmp_path / "=inputs" / "data.listing"
    committed.parent.mkdir()

    with caplog.at_level(logging.WARNING, logger="pivot.storage.listing"):
        read = list[listing.DirListing]()
        for looped in (True, True, False, True):
            committed.unlink(missing_ok=True)
            if looped:
                committed.symlink_to(committed.name)
            else:
                committed.write_bytes(data)
            read.append(
                listing.read(committed, record, cache_dir, view=workspace.DISK, published=None)
            )

    assert read == [listing.decode(data)] * 4
    warnings = [r.getMessage() for r in caplog.records if "data.listing" in r.getMessage()]
    assert len(warnings) == 2, warnings
    assert len(set(warnings)) == 1, warnings
    assert "cannot be read" in warnings[0]


def test_store_object_refuses_bytes_that_do_not_hash_to_the_directory_hash(
    tmp_path: pathlib.Path,
) -> None:
    data = f"{_A} 1 - a.txt\n".encode()
    record = _helper_record(data, size=1, nfiles=1)
    cache_dir = tmp_path / "files"

    with pytest.raises(ValueError, match=record["hash"]):
        listing.store_object(cache_dir, record["hash"], data.replace(b"a.txt", b"b.txt"))

    assert not cache.get_cache_path(cache_dir, record["hash"]).exists(), (
        "No cache object should be published under a hash its bytes do not have"
    )


def test_read_refuses_forged_listing_bytes_that_collide_with_the_cache(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The directory hash is only an index: a committed listing whose forged bytes have the same
    XXH64 as the cached canonical listing is refused unless the bytes agree."""
    canonical = f"{_A} 1 - a.txt\n".encode()
    forged = f"{_A} 1 - b.txt\n".encode()
    record = _helper_record(canonical, size=1, nfiles=1)
    cache_dir = tmp_path / "files"
    committed = tmp_path / "s=k.listing"
    listing.store_object(cache_dir, record["hash"], canonical)
    committed.write_bytes(forged)

    def forged_digest(_data: bytes) -> str:
        return record["hash"]

    monkeypatch.setattr(listing, "digest", forged_digest)

    with pytest.raises(exceptions.CorruptListingError, match=r"canonical cache listing"):
        listing.read(committed, record, cache_dir, view=workspace.DISK, published=None)


def test_read_names_both_places_when_neither_holds_the_listing(tmp_path: pathlib.Path) -> None:
    record = _helper_record(b"", size=0, nfiles=0)

    with pytest.raises(
        exceptions.ListingMissingError,
        match=rf"neither \S*absent\.listing nor the cache object {record['hash']} exists$",
    ):
        listing.read(
            tmp_path / "absent.listing",
            record,
            tmp_path / "files",
            view=workspace.DISK,
            published=None,
        )


def test_read_without_a_cache_says_the_listing_file_does_not_exist(
    tmp_path: pathlib.Path,
) -> None:
    record = _helper_record(b"", size=0, nfiles=0)

    with pytest.raises(exceptions.ListingMissingError, match=r"absent\.listing does not exist$"):
        listing.read(tmp_path / "absent.listing", record, None, view=workspace.DISK, published=None)


def test_a_listing_read_with_no_cache_refuses_bytes_that_do_not_hash_as_they_are(
    tmp_path: pathlib.Path,
) -> None:
    """A read with no cache, as `pivot gc` reads a cache object's own bytes, refuses bytes that
    do not hash to the record with that refusal itself, a plain ``CorruptListingError``. With a
    cache that holds no copy, the same bytes are an unavailable listing
    (``ListingUnavailableError``): only a cache could have given it."""
    data = f"{_A} 1 - a.txt\n".encode()
    record = _helper_record(data, size=1, nfiles=1)
    stale = data.replace(b" 1 - ", b" 2 - ")

    with pytest.raises(exceptions.CorruptListingError) as without_cache:
        listing.read_found(stale, "some.listing", record, None, commit="c0ffee")
    with pytest.raises(exceptions.ListingUnavailableError) as with_cache:
        listing.read_found(stale, "some.listing", record, tmp_path / "files", commit="c0ffee")

    assert type(without_cache.value) is exceptions.CorruptListingError
    assert str(without_cache.value) == str(with_cache.value)
    assert str(without_cache.value).startswith("some.listing: its bytes hash to ")


def test_a_stale_listing_read_at_a_revision_is_named_once_per_commit(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A listing read at a git revision that does not hash to its record, passed over for the
    cache's copy, is named once for each commit it was read at: the revision as given
    (``HEAD``) names the file, and the commit keys it, since a symbolic revision moves."""
    data = f"{_A} 1 - a.txt\n".encode()
    record = _helper_record(data, size=1, nfiles=1)
    cache_dir = tmp_path / "files"
    listing.store_object(cache_dir, record["hash"], data)
    stale = data.replace(b" 1 - ", b" 2 - ")

    with caplog.at_level(logging.WARNING, logger="pivot.storage.listing"):
        read = [
            listing.read_found(stale, "data.listing at HEAD", record, cache_dir, commit=commit)
            for commit in ("c0ffee", "c0ffee", "decade", "c0ffee")
        ]
    warnings = [r.getMessage() for r in caplog.records if "data.listing at HEAD" in r.getMessage()]

    assert read == [listing.decode(data)] * 4
    assert len(warnings) == 2, warnings
    assert len(set(warnings)) == 1, warnings


def test_write_replaces_a_listing_atomically_and_leaves_identical_bytes_alone(
    tmp_path: pathlib.Path,
) -> None:
    target = tmp_path / "stages" / "p" / "a=k.listing"
    data = f"{_A} 1 - a.txt\n".encode()

    listing.write(target, data)
    first = target.stat()
    listing.write(target, data)

    assert target.read_bytes() == data
    assert target.stat().st_mtime_ns == first.st_mtime_ns, "unchanged bytes must not be rewritten"


# =============================================================================
# What a read finds at the listing path: each entry it cannot use named as what it is
# =============================================================================

_DATA = f"{_A} 1 - a.txt\n".encode()
_RECORD = _helper_record(_DATA, size=1, nfiles=1)
_LISTED = listing.DirListing(files=_helper_files(("a.txt", _A, 1, False)), empty_dirs=[])
_JUNK = b"junk\n"
_WORDS = "the mount went away"
_IN_THE_WAY = (
    "a directory where pivot keeps a listing file; move anything in it aside and remove it "
    + "before anything else (a stage run refuses it, and `git checkout` deletes what it holds)"
)
_ROOT_READS_MODE_000 = pytest.mark.skipif(
    os.geteuid() == 0, reason="root reads a file at mode 0o000"
)
_REAL_READ_BYTES = pathlib.Path.read_bytes
_REAL_READLINK = os.readlink

_NEITHER = "No listing for directory {h}: neither {path} nor the cache object {h} exists"
_DANGLING_NO_CACHE = (
    "No listing for directory {h}: {path} is a symlink whose target {target} does not exist"
)
_DANGLING = _DANGLING_NO_CACHE + ", and the cache object {h} does not exist"
_LINK_TO_DIRECTORY = (
    "{path}: a symlink to the directory {target}, where pivot keeps a listing file; move the "
    + "link aside before anything else"
)
_DIRECTORY = "{path}: {in_the_way}"
_PATH_DENIED = "{path}: cannot be read ({denied})"
_OBJECT_DENIED = "{object}: cannot be read ({denied})"
_LOOP = "{path}: cannot be read ({loop})"
_TAKEN_FROM_THE_CACHE = "; using the cache's copy of that listing. {remedy}"


class _Layout(NamedTuple):
    """What a row put on disk for a read, and how a message prints the entry."""

    committed: pathlib.Path | None
    cache_dir: pathlib.Path | None
    path: str
    """The listing path, as a message prints it."""
    target: str = ""
    """The link's target, as a message prints it."""


type _Build = Callable[[pathlib.Path, MockerFixture], _Layout]


class _Outcome(NamedTuple):
    """What ``listing.read`` gives: the listing, or its refusal's class, whole message and the
    class of its ``__cause__``."""

    returned: listing.DirListing | None
    error: type[BaseException] | None
    message: str
    cause: object
    """The class of the refusal's ``__cause__``; ``mock.ANY`` where the row names none."""


_RETURNS = _Outcome(_LISTED, None, "", None)


class _Expected(NamedTuple):
    """A row's outcome under one ``OnStale`` mode."""

    outcome: _Outcome
    warnings: tuple[str, ...] = ()
    """Each WARNING record's message, in order: a text with the fields of ``_helper_fields``."""


class _ReadRow(NamedTuple):
    """A row: what is at the listing path and in the cache, and the outcome under each
    ``OnStale`` mode."""

    name: str
    build: _Build
    warn: _Expected
    quiet: _Expected
    refuse: _Expected
    locked: bool = False
    """Whether the row needs an entry at mode 000, which root reads anyway."""


def _helper_raises(error: type[BaseException], message: str, cause: object = mock.ANY) -> _Outcome:
    return _Outcome(None, error, message, cause)


def _helper_row(name: str, build: _Build, outcome: _Outcome, *, locked: bool = False) -> _ReadRow:
    """A row with one outcome, and no warning, under every ``OnStale`` mode."""
    return _ReadRow(name, build, _Expected(outcome), _Expected(outcome), _Expected(outcome), locked)


def _helper_refused_row(
    name: str, build: _Build, message: str, *, locked: bool = False
) -> _ReadRow:
    """A row whose committed entry is refused with ``message`` and the cache holds no copy: a
    ``ListingUnavailableError`` under ``WARN`` and ``QUIET``, the ``CorruptListingError``
    itself under ``REFUSE``."""
    unavailable = _Expected(_helper_raises(exceptions.ListingUnavailableError, message))
    refused = _Expected(_helper_raises(exceptions.CorruptListingError, message))
    return _ReadRow(name, build, unavailable, unavailable, refused, locked)


def _helper_passed_over_row(
    name: str, build: _Build, message: str, warning: str, *, locked: bool = False
) -> _ReadRow:
    """A row whose committed entry is passed over for the cache's good copy: with ``warning``
    under ``WARN``, without a word under ``QUIET``, and refused with ``message`` under
    ``REFUSE``."""
    return _ReadRow(
        name,
        functools.partial(_helper_beside_the_object, build),
        _Expected(_RETURNS, (warning,)),
        _Expected(_RETURNS),
        _Expected(_helper_raises(exceptions.CorruptListingError, message)),
        locked,
    )


def _helper_listing_path(tmp_path: pathlib.Path) -> pathlib.Path:
    return tmp_path / "s=k.listing"


def _helper_cache_dir(tmp_path: pathlib.Path) -> pathlib.Path:
    return tmp_path / "files"


def _helper_object(tmp_path: pathlib.Path) -> pathlib.Path:
    """Where the cache keeps the listing object at the record's hash."""
    return cache.get_cache_path(_helper_cache_dir(tmp_path), _RECORD["hash"])


def _helper_store(tmp_path: pathlib.Path) -> pathlib.Path:
    """The record's listing object, published in the cache as pivot publishes it."""
    listing.store_object(_helper_cache_dir(tmp_path), _RECORD["hash"], _DATA)
    return _helper_object(tmp_path)


def _helper_object_slot(tmp_path: pathlib.Path) -> pathlib.Path:
    """The listing object's path, with its prefix directory made and nothing at it."""
    cached = _helper_object(tmp_path)
    cached.parent.mkdir(parents=True)
    return cached


def _helper_at(tmp_path: pathlib.Path, committed: pathlib.Path, target: str = "") -> _Layout:
    """A read of ``committed`` with the cache; ``target`` is the link's target as printed."""
    return _Layout(committed, _helper_cache_dir(tmp_path), str(committed), target)


def _helper_fields(tmp_path: pathlib.Path, layout: _Layout) -> dict[str, str]:
    """The values a row's expected texts name: the entry as printed, and the words they spell."""
    return {
        "h": _RECORD["hash"],
        "path": layout.path,
        "target": layout.target,
        "object": str(_helper_object(tmp_path)),
        "junk": xxhash.xxh64(_JUNK).hexdigest(),
        "empty": xxhash.xxh64(b"").hexdigest(),
        "denied": os.strerror(errno.EACCES),
        "eacces": str(errno.EACCES),
        "eio": os.strerror(errno.EIO),
        "loop": os.strerror(errno.ELOOP),
        "notdir": os.strerror(errno.ENOTDIR),
        "words": _WORDS,
        "in_the_way": _IN_THE_WAY,
        "remedy": exceptions.CorruptListingError.REMEDY,
    }


def _helper_fail_at(
    path: pathlib.Path,
    error: OSError,
    real: Callable[..., object],
    at: str | os.PathLike[str],
    *args: object,
    **kwargs: object,
) -> object:
    """``real``'s answer, but ``error`` for ``path``: a file system that fails that one call."""
    if os.fspath(at) == os.fspath(path):
        raise error
    return real(at, *args, **kwargs)


def _helper_fail_reads(mocker: MockerFixture, path: pathlib.Path, error: OSError) -> None:
    """Every ``pathlib.Path.read_bytes`` of ``path`` raises ``error``."""
    mocker.patch.object(
        pathlib.Path,
        "read_bytes",
        autospec=True,
        side_effect=functools.partial(_helper_fail_at, path, error, _REAL_READ_BYTES),
    )


def _helper_fail_readlink(mocker: MockerFixture, path: pathlib.Path, error: OSError) -> None:
    """Every ``os.readlink`` of ``path`` raises ``error``."""
    mocker.patch.object(
        os,
        "readlink",
        autospec=True,
        side_effect=functools.partial(_helper_fail_at, path, error, _REAL_READLINK),
    )


def _helper_beside_the_object(
    build: _Build, tmp_path: pathlib.Path, mocker: MockerFixture
) -> _Layout:
    """``build``'s entry at the listing path, the record's good listing object in the cache."""
    _helper_store(tmp_path)
    return build(tmp_path, mocker)


def _helper_dangling_link(tmp_path: pathlib.Path, _mocker: MockerFixture) -> _Layout:
    """Row 1: a symlink to an absolute path that does not exist."""
    target = str(tmp_path / "nowhere" / "gone.listing")
    link = _helper_listing_path(tmp_path)
    link.symlink_to(target)
    return _helper_at(tmp_path, link, target)


def _helper_dangling_link_and_no_cache(tmp_path: pathlib.Path, mocker: MockerFixture) -> _Layout:
    """Row 1b: row 1's link, read with no cache."""
    return _helper_dangling_link(tmp_path, mocker)._replace(cache_dir=None)


def _helper_dangling_relative_link(tmp_path: pathlib.Path, _mocker: MockerFixture) -> _Layout:
    """Row 1c: a symlink to a relative name that does not exist beside it."""
    link = _helper_listing_path(tmp_path)
    link.symlink_to("gone.listing")
    return _helper_at(tmp_path, link, "gone.listing")


def _helper_dangling_link_to_a_name_with_controls(
    tmp_path: pathlib.Path, _mocker: MockerFixture
) -> _Layout:
    """Row 1d: a symlink to a name, holding an ESC and a newline, that does not exist."""
    link = _helper_listing_path(tmp_path)
    link.symlink_to("gone\x1b[2J\n.listing")
    return _helper_at(tmp_path, link, r"gone\x1b[2J\x0a.listing")


def _helper_dangling_link_removed_since(tmp_path: pathlib.Path, mocker: MockerFixture) -> _Layout:
    """Row 1e: row 1's link, removed after the read and before ``os.readlink``."""
    layout = _helper_dangling_link(tmp_path, mocker)
    link = _helper_listing_path(tmp_path)
    gone = FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(link))
    _helper_fail_readlink(mocker, link, gone)
    return layout


def _helper_dangling_link_replaced_by_a_file_since(
    tmp_path: pathlib.Path, mocker: MockerFixture
) -> _Layout:
    """Row 1e: row 1's link, replaced by a regular file after the read and before
    ``os.readlink``."""
    layout = _helper_dangling_link(tmp_path, mocker)
    link = _helper_listing_path(tmp_path)
    _helper_fail_readlink(mocker, link, OSError(errno.EINVAL, os.strerror(errno.EINVAL), str(link)))
    return layout


def _helper_link_to_a_dangling_link(tmp_path: pathlib.Path, _mocker: MockerFixture) -> _Layout:
    """Row 1f: a symlink to a second symlink, whose target does not exist."""
    second = tmp_path / "second.listing"
    second.symlink_to(tmp_path / "nowhere" / "gone.listing")
    link = _helper_listing_path(tmp_path)
    link.symlink_to(second)
    return _helper_at(tmp_path, link, str(second))


def _helper_nothing(tmp_path: pathlib.Path, _mocker: MockerFixture) -> _Layout:
    """Row 3: no entry at the listing path."""
    return _helper_at(tmp_path, _helper_listing_path(tmp_path))


def _helper_no_listing_path(tmp_path: pathlib.Path, _mocker: MockerFixture) -> _Layout:
    """Row 3b: a read that names no listing path, only the cache."""
    return _Layout(None, _helper_cache_dir(tmp_path), "")


def _helper_listing_file(tmp_path: pathlib.Path, _mocker: MockerFixture) -> _Layout:
    """Row 4: a readable listing file whose bytes hash to the record."""
    committed = _helper_listing_path(tmp_path)
    listing.write(committed, _DATA)
    return _helper_at(tmp_path, committed)


def _helper_listing_file_and_an_unreadable_object(
    tmp_path: pathlib.Path, mocker: MockerFixture
) -> _Layout:
    """Row 4a-unreadable: row 4's file; the record's listing object at mode 000."""
    _helper_store(tmp_path).chmod(0)
    return _helper_listing_file(tmp_path, mocker)


def _helper_listing_file_and_an_object_of_other_bytes(
    tmp_path: pathlib.Path, mocker: MockerFixture
) -> _Layout:
    """Row 4a-hash: row 4's file; the record's listing object overwritten with bytes that hash
    to another value."""
    cached = _helper_store(tmp_path)
    cached.unlink()
    cached.write_bytes(_JUNK)
    return _helper_listing_file(tmp_path, mocker)


def _helper_listing_file_and_a_colliding_object(
    tmp_path: pathlib.Path, mocker: MockerFixture
) -> _Layout:
    """Row 4a-collision: row 4's file; a listing object of other bytes at the record's hash."""
    forged = xxh64_forge.forge_listing(_RECORD["hash"])
    listing.store_object(_helper_cache_dir(tmp_path), _RECORD["hash"], forged)
    return _helper_listing_file(tmp_path, mocker)


def _helper_empty_file(tmp_path: pathlib.Path, _mocker: MockerFixture) -> _Layout:
    """Row 4e: an empty regular file."""
    committed = _helper_listing_path(tmp_path)
    committed.write_bytes(b"")
    return _helper_at(tmp_path, committed)


def _helper_unreadable_file(tmp_path: pathlib.Path, mocker: MockerFixture) -> _Layout:
    """Row 5: row 4's file at mode 000."""
    layout = _helper_listing_file(tmp_path, mocker)
    _helper_listing_path(tmp_path).chmod(0)
    return layout


def _helper_link_to_an_unreadable_file(tmp_path: pathlib.Path, _mocker: MockerFixture) -> _Layout:
    """Row 6: a symlink to a listing file at mode 000."""
    locked = tmp_path / "locked.listing"
    listing.write(locked, _DATA)
    locked.chmod(0)
    link = _helper_listing_path(tmp_path)
    link.symlink_to(locked)
    return _helper_at(tmp_path, link, str(locked))


def _helper_unreadable_object(tmp_path: pathlib.Path, mocker: MockerFixture) -> _Layout:
    """Row 8: no entry at the listing path; the record's listing object at mode 000."""
    _helper_store(tmp_path).chmod(0)
    return _helper_nothing(tmp_path, mocker)


def _helper_object_whose_read_fails(tmp_path: pathlib.Path, mocker: MockerFixture) -> _Layout:
    """Row 9: no entry at the listing path; the record's listing object, whose read fails with
    an I/O error."""
    cached = _helper_store(tmp_path)
    _helper_fail_reads(mocker, cached, OSError(errno.EIO, os.strerror(errno.EIO), str(cached)))
    return _helper_nothing(tmp_path, mocker)


def _helper_file_whose_read_fails(tmp_path: pathlib.Path, mocker: MockerFixture) -> _Layout:
    """Row 9w: row 4's file, whose read fails with an I/O error."""
    layout = _helper_listing_file(tmp_path, mocker)
    committed = _helper_listing_path(tmp_path)
    _helper_fail_reads(
        mocker, committed, OSError(errno.EIO, os.strerror(errno.EIO), str(committed))
    )
    return layout


def _helper_object_whose_read_fails_in_words(
    tmp_path: pathlib.Path, mocker: MockerFixture
) -> _Layout:
    """Row 9s-object: row 9, the read failing with an OSError of words and no strerror."""
    _helper_fail_reads(mocker, _helper_store(tmp_path), OSError(_WORDS))
    return _helper_nothing(tmp_path, mocker)


def _helper_file_whose_read_fails_in_words(
    tmp_path: pathlib.Path, mocker: MockerFixture
) -> _Layout:
    """Row 9s-file: row 9w, the read failing with an OSError of words and no strerror."""
    layout = _helper_listing_file(tmp_path, mocker)
    _helper_fail_reads(mocker, _helper_listing_path(tmp_path), OSError(_WORDS))
    return layout


def _helper_directory(tmp_path: pathlib.Path, _mocker: MockerFixture) -> _Layout:
    """Row 10: an empty directory."""
    committed = _helper_listing_path(tmp_path)
    committed.mkdir()
    return _helper_at(tmp_path, committed)


def _helper_link_to_a_directory(tmp_path: pathlib.Path, _mocker: MockerFixture) -> _Layout:
    """Row 11: a symlink to a directory that holds a file."""
    directory = tmp_path / "directory"
    directory.mkdir()
    (directory / "a.txt").write_bytes(b"a")
    link = _helper_listing_path(tmp_path)
    link.symlink_to(directory)
    return _helper_at(tmp_path, link, str(directory))


def _helper_link_to_a_directory_changed_since(
    tmp_path: pathlib.Path, mocker: MockerFixture
) -> _Layout:
    """Row 11e: row 11's link, no longer a link when ``os.readlink`` looks: it changed since."""
    layout = _helper_link_to_a_directory(tmp_path, mocker)
    link = _helper_listing_path(tmp_path)
    _helper_fail_readlink(mocker, link, OSError(errno.EINVAL, os.strerror(errno.EINVAL), str(link)))
    return layout


def _helper_link_to_a_directory_named_with_controls(
    tmp_path: pathlib.Path, _mocker: MockerFixture
) -> _Layout:
    """Row 11d: a symlink to a directory whose name holds an ESC and a newline."""
    directory = tmp_path / "d\x1b[2J\nir"
    directory.mkdir()
    link = _helper_listing_path(tmp_path)
    link.symlink_to(directory)
    return _helper_at(tmp_path, link, str(tmp_path) + r"/d\x1b[2J\x0air")


def _helper_link_loop(tmp_path: pathlib.Path, _mocker: MockerFixture) -> _Layout:
    """Row 12: a symlink to itself."""
    link = _helper_listing_path(tmp_path)
    link.symlink_to(link)
    return _helper_at(tmp_path, link)


def _helper_link_loop_named_with_controls(
    tmp_path: pathlib.Path, _mocker: MockerFixture
) -> _Layout:
    """Row 12d: a symlink to itself, whose name, the listing path read, holds an ESC and a
    newline."""
    link = tmp_path / "s\x1b[2J\n.listing"
    link.symlink_to(link)
    return _Layout(link, _helper_cache_dir(tmp_path), str(tmp_path) + r"/s\x1b[2J\x0a.listing")


def _helper_directory_at_the_object_path(tmp_path: pathlib.Path, mocker: MockerFixture) -> _Layout:
    """Row 14: no entry at the listing path; a directory at the listing object's path."""
    _helper_object_slot(tmp_path).mkdir()
    return _helper_nothing(tmp_path, mocker)


def _helper_dangling_link_at_the_object_path(
    tmp_path: pathlib.Path, mocker: MockerFixture
) -> _Layout:
    """Row 14: no entry at the listing path; a dangling symlink at the listing object's path."""
    _helper_object_slot(tmp_path).symlink_to(tmp_path / "nowhere")
    return _helper_nothing(tmp_path, mocker)


def _helper_link_to_a_directory_at_the_object_path(
    tmp_path: pathlib.Path, mocker: MockerFixture
) -> _Layout:
    """Row 14: no entry at the listing path; a symlink to a directory at the listing object's
    path."""
    directory = tmp_path / "directory"
    directory.mkdir()
    _helper_object_slot(tmp_path).symlink_to(directory)
    return _helper_nothing(tmp_path, mocker)


def _helper_link_loop_at_the_object_path(tmp_path: pathlib.Path, mocker: MockerFixture) -> _Layout:
    """Row 14: no entry at the listing path; a symlink to itself at the listing object's path."""
    cached = _helper_object_slot(tmp_path)
    cached.symlink_to(cached)
    return _helper_nothing(tmp_path, mocker)


def _helper_unsearchable_object_prefix(tmp_path: pathlib.Path, mocker: MockerFixture) -> _Layout:
    """Row 14p: no entry at the listing path; the listing object's prefix directory at mode
    000."""
    _helper_store(tmp_path).parent.chmod(0)
    return _helper_nothing(tmp_path, mocker)


_READ_ROWS = [
    _helper_row(
        "1", _helper_dangling_link, _helper_raises(exceptions.ListingMissingError, _DANGLING)
    ),
    _helper_row(
        "1b",
        _helper_dangling_link_and_no_cache,
        _helper_raises(exceptions.ListingMissingError, _DANGLING_NO_CACHE),
    ),
    _helper_row(
        "1c",
        _helper_dangling_relative_link,
        _helper_raises(exceptions.ListingMissingError, _DANGLING),
    ),
    _helper_row(
        "1d",
        _helper_dangling_link_to_a_name_with_controls,
        _helper_raises(exceptions.ListingMissingError, _DANGLING),
    ),
    _helper_row(
        "1e-removed",
        _helper_dangling_link_removed_since,
        _helper_raises(exceptions.ListingMissingError, _NEITHER),
    ),
    _helper_row(
        "1e-replaced",
        _helper_dangling_link_replaced_by_a_file_since,
        _helper_raises(exceptions.ListingMissingError, _NEITHER),
    ),
    _helper_row(
        "1f",
        _helper_link_to_a_dangling_link,
        _helper_raises(exceptions.ListingMissingError, _DANGLING),
    ),
    _helper_row("2", functools.partial(_helper_beside_the_object, _helper_dangling_link), _RETURNS),
    _helper_row("3", _helper_nothing, _helper_raises(exceptions.ListingMissingError, _NEITHER)),
    _helper_row(
        "3b",
        _helper_no_listing_path,
        _helper_raises(
            exceptions.ListingMissingError,
            "No listing for directory {h}: the cache object {h} does not exist",
        ),
    ),
    _helper_row("4-no-object", _helper_listing_file, _RETURNS),
    _helper_row(
        "4-object", functools.partial(_helper_beside_the_object, _helper_listing_file), _RETURNS
    ),
    _helper_row(
        "4a-unreadable",
        _helper_listing_file_and_an_unreadable_object,
        _helper_raises(exceptions.ListingUnavailableError, _OBJECT_DENIED, PermissionError),
        locked=True,
    ),
    _helper_row(
        "4a-hash",
        _helper_listing_file_and_an_object_of_other_bytes,
        _helper_raises(
            exceptions.CachedListingHashError,
            "{object}: its bytes hash to {junk}, not to the directory hash {h} its lock or .pvt "
            + "records",
        ),
    ),
    _helper_row(
        "4a-collision",
        _helper_listing_file_and_a_colliding_object,
        _helper_raises(
            exceptions.ListingCollisionError,
            "{path}: its bytes differ from the canonical cache listing {object}, though both "
            + "hash to directory {h}; refuse an XXH64 collision",
        ),
    ),
    _helper_refused_row(
        "4e",
        _helper_empty_file,
        "{path}: its bytes hash to {empty}, not to the directory hash {h} its lock or .pvt records",
    ),
    _helper_refused_row("5", _helper_unreadable_file, _PATH_DENIED, locked=True),
    _helper_refused_row("6", _helper_link_to_an_unreadable_file, _PATH_DENIED, locked=True),
    _helper_passed_over_row(
        "7-file",
        _helper_unreadable_file,
        _PATH_DENIED,
        _PATH_DENIED + _TAKEN_FROM_THE_CACHE,
        locked=True,
    ),
    _helper_passed_over_row(
        "7-link",
        _helper_link_to_an_unreadable_file,
        _PATH_DENIED,
        _PATH_DENIED + _TAKEN_FROM_THE_CACHE,
        locked=True,
    ),
    _helper_row(
        "8",
        _helper_unreadable_object,
        _helper_raises(exceptions.ListingUnavailableError, _OBJECT_DENIED, PermissionError),
        locked=True,
    ),
    _helper_row(
        "9",
        _helper_object_whose_read_fails,
        _helper_raises(
            exceptions.ListingUnavailableError, "{object}: cannot be read ({eio})", OSError
        ),
    ),
    _helper_refused_row("9w", _helper_file_whose_read_fails, "{path}: cannot be read ({eio})"),
    _helper_row(
        "9s-object",
        _helper_object_whose_read_fails_in_words,
        _helper_raises(
            exceptions.ListingUnavailableError, "{object}: cannot be read ({words})", OSError
        ),
    ),
    _helper_refused_row(
        "9s-file", _helper_file_whose_read_fails_in_words, "{path}: cannot be read ({words})"
    ),
    _helper_refused_row("10", _helper_directory, _DIRECTORY),
    _helper_refused_row("11", _helper_link_to_a_directory, _LINK_TO_DIRECTORY),
    _helper_refused_row("11e", _helper_link_to_a_directory_changed_since, _DIRECTORY),
    _helper_refused_row("11d", _helper_link_to_a_directory_named_with_controls, _LINK_TO_DIRECTORY),
    _helper_refused_row("12", _helper_link_loop, _LOOP),
    _helper_refused_row("12d", _helper_link_loop_named_with_controls, _LOOP),
    _helper_passed_over_row(
        "13-dir", _helper_directory, _DIRECTORY, _DIRECTORY + _TAKEN_FROM_THE_CACHE
    ),
    _helper_passed_over_row(
        "13-link",
        _helper_link_to_a_directory,
        _LINK_TO_DIRECTORY,
        _LINK_TO_DIRECTORY + _TAKEN_FROM_THE_CACHE,
    ),
    _helper_passed_over_row("13-loop", _helper_link_loop, _LOOP, _LOOP + _TAKEN_FROM_THE_CACHE),
    _helper_row(
        "14-directory",
        _helper_directory_at_the_object_path,
        _helper_raises(exceptions.ListingMissingError, _NEITHER),
    ),
    _helper_row(
        "14-dangling-link",
        _helper_dangling_link_at_the_object_path,
        _helper_raises(exceptions.ListingMissingError, _NEITHER),
    ),
    _helper_row(
        "14-directory-link",
        _helper_link_to_a_directory_at_the_object_path,
        _helper_raises(exceptions.ListingMissingError, _NEITHER),
    ),
    _helper_row(
        "14-loop",
        _helper_link_loop_at_the_object_path,
        _helper_raises(exceptions.ListingMissingError, _NEITHER),
    ),
    _helper_row(
        "14p",
        _helper_unsearchable_object_prefix,
        _helper_raises(PermissionError, "[Errno {eacces}] {denied}: '{object}'"),
        locked=True,
    ),
]

_READ_PARAMS = [
    pytest.param(
        row.build,
        on_stale,
        expected,
        id=f"{row.name}-{on_stale.value}",
        marks=[_ROOT_READS_MODE_000] if row.locked else [],
    )
    for row in _READ_ROWS
    for on_stale, expected in (
        (listing.OnStale.WARN, row.warn),
        (listing.OnStale.QUIET, row.quiet),
        (listing.OnStale.REFUSE, row.refuse),
    )
]


def _helper_read(
    layout: _Layout, on_stale: listing.OnStale, view: workspace.Disk | workspace.Foreseen
) -> _Outcome:
    """What ``listing.read`` gives for ``layout`` under ``on_stale``, read through ``view``."""
    try:
        returned = listing.read(
            layout.committed,
            _RECORD,
            layout.cache_dir,
            view=view,
            on_stale=on_stale,
            published=None,
        )
    except (exceptions.PivotError, OSError) as e:
        return _Outcome(None, type(e), str(e), type(e.__cause__))
    return _Outcome(returned, None, "", None)


def _helper_entries_under(root: pathlib.Path) -> dict[pathlib.Path, tuple[int, int, int, int]]:
    """Each entry under ``root``, symlinks not followed: its inode, mode, size and mtime, which a
    removal, a replacement or a write changes."""
    entries = dict[pathlib.Path, tuple[int, int, int, int]]()
    for path in root.rglob("*"):
        info = path.lstat()
        entries[path.relative_to(root)] = (
            info.st_ino,
            info.st_mode,
            info.st_size,
            info.st_mtime_ns,
        )
    return entries


@pytest.mark.parametrize(("build", "on_stale", "expected"), _READ_PARAMS)
def test_read_names_what_is_at_the_listing_path(
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    caplog: pytest.LogCaptureFixture,
    build: _Build,
    on_stale: listing.OnStale,
    expected: _Expected,
) -> None:
    """Each row of the table of what is at a listing path and in the cache, under each
    ``OnStale`` mode. ``listing.read`` takes the listing from where it took it before, or refuses
    with the row's class and whole message: a symlink whose target is gone is named as one, with
    its target, a symlink to a directory as one, and a file or cache object that cannot give its
    bytes with the system's reason; a path or target read from disk prints escaped, on one line.
    It warns only when ``WARN`` passes a committed entry over for the cache's copy."""
    caplog.set_level(logging.WARNING)
    layout = build(tmp_path, mocker)
    fields = _helper_fields(tmp_path, layout)

    outcome = _helper_read(layout, on_stale, workspace.DISK)

    assert outcome == expected.outcome._replace(message=expected.outcome.message.format(**fields))
    warned = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert warned == [text.format(**fields) for text in expected.warnings]


@pytest.mark.parametrize(
    ("build", "reason"),
    [
        pytest.param(
            _helper_unreadable_file,
            os.strerror(errno.EACCES),
            id="mode-000",
            marks=[_ROOT_READS_MODE_000],
        ),
        pytest.param(_helper_dangling_link, os.strerror(errno.ENOENT), id="dangling-link"),
    ],
)
def test_read_bytes_if_matching_passes_over_an_entry_it_cannot_read(
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    caplog: pytest.LogCaptureFixture,
    build: _Build,
    reason: str,
) -> None:
    """Row 15: ``listing.read_bytes_if_matching`` passes over a listing file it cannot read, a
    file at mode 000 or a symlink whose target is gone: it returns None, and logs one debug
    record naming the path and the system's reason."""
    caplog.set_level(logging.DEBUG, logger=listing.logger.name)
    layout = build(tmp_path, mocker)

    found = listing.read_bytes_if_matching(
        _helper_listing_path(tmp_path), _RECORD, layout.cache_dir, view=workspace.DISK
    )

    assert found is None
    assert [(r.levelno, r.getMessage()) for r in caplog.records] == [
        (logging.DEBUG, f"{layout.path}: cannot be read ({reason}); passed over")
    ]


def _helper_link_into_gone(tmp_path: pathlib.Path) -> _Layout:
    """The listing path is a symlink to a copy of the listing inside gone/."""
    (tmp_path / "gone").mkdir()
    listing.write(tmp_path / "gone" / "s.listing", _DATA)
    link = _helper_listing_path(tmp_path)
    link.symlink_to("gone/s.listing")
    return _helper_at(tmp_path, link, "gone/s.listing")


def _helper_link_through_gone(tmp_path: pathlib.Path) -> _Layout:
    """The listing path is a symlink to gone/hop, a symlink to kept/s.listing, a copy of the
    listing outside gone/: what the whole resolution reaches stays, but a link on the way goes
    with gone/."""
    (tmp_path / "kept").mkdir()
    listing.write(tmp_path / "kept" / "s.listing", _DATA)
    (tmp_path / "gone").mkdir()
    (tmp_path / "gone" / "hop").symlink_to("../kept/s.listing")
    link = _helper_listing_path(tmp_path)
    link.symlink_to("gone/hop")
    return _helper_at(tmp_path, link, "gone/hop")


def _helper_file_in_gone(tmp_path: pathlib.Path) -> _Layout:
    """The listing file itself lies inside gone/."""
    (tmp_path / "gone").mkdir()
    committed = tmp_path / "gone" / "s=k.listing"
    listing.write(committed, _DATA)
    return _helper_at(tmp_path, committed)


def _helper_link_in_gone(tmp_path: pathlib.Path) -> _Layout:
    """The listing path, inside gone/, is a symlink to kept/s.listing, a copy of the listing
    outside gone/: the link goes with gone/, though its target stays."""
    (tmp_path / "kept").mkdir()
    listing.write(tmp_path / "kept" / "s.listing", _DATA)
    (tmp_path / "gone").mkdir()
    link = tmp_path / "gone" / "s=k.listing"
    link.symlink_to("../kept/s.listing")
    return _helper_at(tmp_path, link)


def _helper_link_beside_gone(tmp_path: pathlib.Path) -> _Layout:
    """The listing path is a symlink to kept/s.listing, a copy of the listing beside gone/."""
    (tmp_path / "kept").mkdir()
    listing.write(tmp_path / "kept" / "s.listing", _DATA)
    (tmp_path / "gone").mkdir()
    link = _helper_listing_path(tmp_path)
    link.symlink_to("kept/s.listing")
    return _helper_at(tmp_path, link, "kept/s.listing")


@pytest.mark.parametrize(
    ("build", "cached", "expected", "matching"),
    [
        pytest.param(_helper_link_into_gone, True, _RETURNS, None, id="link-into-cached"),
        pytest.param(
            _helper_link_into_gone,
            False,
            _helper_raises(exceptions.ListingMissingError, _DANGLING),
            None,
            id="link-into",
        ),
        pytest.param(_helper_link_through_gone, True, _RETURNS, None, id="link-through-cached"),
        pytest.param(
            _helper_link_through_gone,
            False,
            _helper_raises(exceptions.ListingMissingError, _DANGLING),
            None,
            id="link-through",
        ),
        pytest.param(_helper_file_in_gone, True, _RETURNS, None, id="file-inside-cached"),
        pytest.param(
            _helper_file_in_gone,
            False,
            _helper_raises(exceptions.ListingMissingError, _NEITHER),
            None,
            id="file-inside",
        ),
        pytest.param(
            _helper_link_in_gone,
            False,
            _helper_raises(exceptions.ListingMissingError, _NEITHER),
            None,
            id="link-inside",
        ),
        pytest.param(_helper_link_beside_gone, False, _RETURNS, _DATA, id="link-beside"),
    ],
)
def test_a_read_through_a_view_that_removes_what_the_listing_path_reaches_reads_as_the_run(
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
    build: Callable[[pathlib.Path], _Layout],
    cached: bool,
    expected: _Outcome,
    matching: bytes | None,
) -> None:
    """A read of a listing path through a prediction's view that records the removal of gone/
    gives what the run's read of the disk gives once gone/ is removed: a symlink whose target,
    or a link on whose way, lies in gone/ is one left dangling, named with its target where
    neither it nor the cache (``cached``) gives the listing, and a listing file or a symlink
    inside gone/ is none; the cache's copy is taken in their place with no warning, and
    ``read_bytes_if_matching`` passes each over. A link to a file beside gone/ reads that file."""
    caplog.set_level(logging.WARNING)
    if cached:
        _helper_store(tmp_path)
    layout = build(tmp_path)
    assert layout.committed is not None
    gone = tmp_path / "gone"
    view = workspace.Foreseen.empty()
    view.remove([gone])

    predicted = _helper_read(layout, listing.OnStale.WARN, view)
    predicted_bytes = listing.read_bytes_if_matching(
        layout.committed, _RECORD, layout.cache_dir, view=view
    )
    shutil.rmtree(gone)
    ran = _helper_read(layout, listing.OnStale.WARN, workspace.DISK)
    ran_bytes = listing.read_bytes_if_matching(
        layout.committed, _RECORD, layout.cache_dir, view=workspace.DISK
    )

    fields = _helper_fields(tmp_path, layout)
    assert predicted == ran == expected._replace(message=expected.message.format(**fields))
    assert predicted_bytes == ran_bytes == matching
    assert [r.getMessage() for r in caplog.records] == []


@pytest.mark.parametrize(
    ("build", "message"),
    [
        pytest.param(_helper_link_to_a_directory, _LINK_TO_DIRECTORY, id="W1"),
        pytest.param(
            _helper_link_to_a_directory_changed_since, _DIRECTORY + " ({notdir})", id="W1e"
        ),
    ],
)
def test_write_refuses_a_symlink_to_a_directory_naming_the_link(
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    build: _Build,
    message: str,
) -> None:
    """Row W1: ``listing.write`` to a symlink to a directory refuses it with row 11's text
    alone, raised from ``rmdir``'s error, so no tip follows, and touches neither the link nor
    the directory. W1e: when ``os.readlink`` fails, the entry having changed since, it gives the
    directory text with ``rmdir``'s reason, as W2, raised from that error too, so no tip
    follows."""
    layout = build(tmp_path, mocker)
    before = _helper_entries_under(tmp_path)

    with pytest.raises(exceptions.CorruptListingError) as info:
        listing.write(_helper_listing_path(tmp_path), _DATA)

    assert type(info.value) is exceptions.CorruptListingError
    assert str(info.value) == message.format(**_helper_fields(tmp_path, layout))
    assert type(info.value.__cause__) is NotADirectoryError, "raised from rmdir's error"
    assert info.value.get_suggestion() == ""
    assert _helper_entries_under(tmp_path) == before, "the link and its directory are untouched"


def test_write_refuses_a_directory_that_holds_anything(tmp_path: pathlib.Path) -> None:
    """Row W2: ``listing.write`` to a directory that holds a file refuses it, naming it with
    ``rmdir``'s reason, raised from ``rmdir``'s error, so no tip follows: `pivot repro --force`
    would meet the same directory. The directory and what it holds are untouched."""
    path = _helper_listing_path(tmp_path)
    path.mkdir()
    (path / "kept.txt").write_bytes(b"kept\n")
    before = _helper_entries_under(tmp_path)

    with pytest.raises(exceptions.CorruptListingError) as info:
        listing.write(path, _DATA)

    assert type(info.value) is exceptions.CorruptListingError
    assert str(info.value) == f"{path}: {_IN_THE_WAY} ({os.strerror(errno.ENOTEMPTY)})"
    assert type(info.value.__cause__) is OSError, "raised from rmdir's error"
    assert info.value.get_suggestion() == "", "`pivot repro --force` would meet the same directory"
    assert _helper_entries_under(tmp_path) == before, (
        "the directory and what it holds are untouched"
    )


# =============================================================================
# Paths
# =============================================================================


@pytest.mark.parametrize(
    ("stage", "key", "expected"),
    [
        pytest.param("p/a", None, "p/a=.listing", id="return-value"),
        pytest.param("p/a", "parts", "p/a=parts.listing", id="typed-dict-field"),
        pytest.param("p/a", "b.c", "p/a=b.c.listing", id="dotted-key"),
        pytest.param("p/a.b", "c", "p/a.b=c.listing", id="dotted-stage"),
        pytest.param(
            "cg-regions/package@r97@production",
            "parts/train.csv",
            "cg-regions/package@r97@production=parts%2Ftrain.csv.listing",
            id="variant-and-slash",
        ),
        pytest.param("p/a", "50% off", "p/a=50%25%20off.listing", id="percent-and-space"),
    ],
)
def test_an_output_listing_sits_beside_its_writers_lock(
    stage: str, key: str | None, expected: str
) -> None:
    stages = pathlib.Path("/project/.pivot/stages")

    path = listing.output_listing_path(stages, types.ArtifactIdentity(stage, key))

    assert path == stages / expected
    assert path.parent == lock.StageLock(stage, stages).path.parent


def _helper_valid_key(key: str) -> bool:
    try:
        types.validate_artifact_identity(types.ArtifactIdentity("p", key))
    except ValueError:
        return False
    return True


_STAGE_NAMES = st.from_regex(r"[a-zA-Z0-9_@.\-]{1,6}(/[a-zA-Z0-9_@.\-]{1,6}){0,2}", fullmatch=True)
_OUTPUTS = st.tuples(
    _STAGE_NAMES.filter(lambda name: lock.stage_name_error(name) is None),
    st.none() | st.text(min_size=1, max_size=10).filter(_helper_valid_key),
)


@hypothesis.given(first=_OUTPUTS, second=_OUTPUTS)
def test_two_outputs_never_share_a_listing_path_and_no_listing_meets_a_lock(
    first: tuple[str, str | None], second: tuple[str, str | None]
) -> None:
    stages = pathlib.Path("/project/.pivot/stages")
    first_path = listing.output_listing_path(stages, types.ArtifactIdentity(*first))
    second_path = listing.output_listing_path(stages, types.ArtifactIdentity(*second))

    assert (first_path == second_path) == (first == second)
    for stage_name in (first[0], second[0]):
        lock_path = lock.StageLock(stage_name, stages).path
        assert lock_path != first_path
        assert not lock_path.is_relative_to(first_path)
        assert not first_path.is_relative_to(lock_path)


@pytest.mark.parametrize(
    ("input_path", "expected"),
    [
        pytest.param("data/raw/x", "=inputs/data%2Fraw%2Fx.listing", id="default-input"),
        pytest.param(
            "data/raw/x.listing/y", "=inputs/data%2Fraw%2Fx.listing%2Fy.listing", id="nested"
        ),
        pytest.param(
            "data/external/box/bundles/F19",
            "=inputs/data%2Fexternal%2Fbox%2Fbundles%2FF19.listing",
            id="bet-bundle",
        ),
    ],
)
def test_an_input_directory_listing_is_named_by_its_path_once_per_project(
    input_path: str, expected: str
) -> None:
    stages = pathlib.Path("/project/.pivot/stages")

    assert listing.input_listing_path(stages, input_path) == stages / expected


@hypothesis.given(first=st.text(min_size=1, max_size=20), second=st.text(min_size=1, max_size=20))
def test_two_input_directories_never_share_a_listing_path(first: str, second: str) -> None:
    stages = pathlib.Path("/project/.pivot/stages")

    same = listing.input_listing_path(stages, first) == listing.input_listing_path(stages, second)

    assert same == (first == second)


def test_a_listing_name_longer_than_a_file_name_uses_a_deterministic_short_name() -> None:
    key = "k" * 250
    assert (
        listing.output_listing_path(pathlib.Path("/s"), types.ArtifactIdentity("p/a", key))
        == pathlib.Path("/s") / f"p/a=~{xxhash.xxh64(key.encode()).hexdigest()}.listing"
    )


def test_a_tracked_directory_listing_sits_beside_its_pvt_file() -> None:
    assert listing.tracked_listing_path(pathlib.Path("data/raw/corpus.pvt")) == pathlib.Path(
        "data/raw/corpus.pvt.listing"
    )
