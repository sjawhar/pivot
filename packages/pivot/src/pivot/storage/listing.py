"""Directory listings: the file a directory's hash is computed from, committed beside the lock
or ``.pvt`` that records the directory.

A lock or ``.pvt`` records a directory by ``DirHash`` (its hash, total size and file count).
The directory's members live in its listing, one line per file and one per deepest empty
directory, sorted by the raw bytes of the path. The directory's hash is the xxhash64 of the
listing's bytes. The listing is written in two places: a committed file a person can diff
(``output_listing_path``, ``input_listing_path``, ``tracked_listing_path``), and a cache object
at the directory's hash, so a restore, push or pull finds it even where the committed file is
absent. ``read`` takes either, and refuses bytes that do not hash to the recorded hash.

Line format::

    <hash> <size> <x|-> <path>\\n      a file (``x``: its owner may execute it)
    - - - <path>/\\n                   a deepest empty directory

A path is written as is when it is plain: valid UTF-8, no byte below 0x20, no 0x7f, no ``\\``,
not starting with ``"``, and not starting or ending with a space. Any other path is written
``"`` + escaped + ``"``, with ``\\\\``, ``\\"``, ``\\t``, ``\\n``, ``\\r``, and a three-digit
octal ``\\ooo`` for every other control byte, 0x7f, and every byte that is not part of valid
UTF-8; an empty directory's ``/`` goes inside the quotes. The listing is always valid UTF-8.
"""

from __future__ import annotations

import contextlib
import enum
import logging
import operator
import os
import re
from typing import TYPE_CHECKING, NamedTuple, NewType, TypedDict, cast

import xxhash

from pivot import display, exceptions, read_warnings
from pivot import state_dir as state_dir_mod
from pivot.storage import cache, workspace
from pivot.types import ArtifactIdentity, DirHash, DirManifestEntry

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable

logger = logging.getLogger(__name__)

SUFFIX = ".listing"
INPUTS_DIR = "=inputs"
_NAME_MAX = 255
_HASH = re.compile(r"[0-9a-f]{16}")
_SIZE = re.compile(r"0|[1-9][0-9]*")
_ENC_KEEP = frozenset(b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.@-")
_NAMED_ESCAPES = {"\\": "\\\\", '"': '\\"', "\t": "\\t", "\n": "\\n", "\r": "\\r"}
_UNESCAPES = {"\\": 0x5C, '"': 0x22, "t": 0x09, "n": 0x0A, "r": 0x0D}
# A path field written as is: no control byte, DEL or backslash, no leading quote or space, no
# trailing space. Checked by the regex engine, not byte by byte in Python, since hashing a
# directory encodes every member's path.
_PLAIN = re.compile(rb'(?![" ])[^\x00-\x1f\x7f\\]*(?<! )')


class DirListing(TypedDict):
    """A directory's members: its files and its deepest empty directories."""

    files: list[DirManifestEntry]
    empty_dirs: list[str]  # relpaths, no trailing "/"


class HashedDirectory(TypedDict):
    """A directory as hashed: the record a lock keeps, its listing, and the listing's bytes."""

    record: DirHash
    listing: DirListing
    data: bytes  # encode(listing); digest(data) == record["hash"]


# =============================================================================
# Bytes
# =============================================================================


def digest(data: bytes) -> str:
    """The directory hash a listing's bytes give."""
    return xxhash.xxh64(data).hexdigest()


def record_of(listing: DirListing, data: bytes) -> DirHash:
    """The ``DirHash`` a lock records for ``listing``, whose bytes are ``data``."""
    return DirHash(
        hash=digest(data),
        size=sum(entry["size"] for entry in listing["files"]),
        nfiles=len(listing["files"]),
    )


def _field(raw: bytes) -> str:
    """The path field for a path whose bytes are ``raw``."""
    if _PLAIN.fullmatch(raw):
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            pass
    out = ['"']
    for char in raw.decode("utf-8", "surrogateescape"):
        code = ord(char)
        if 0xDC80 <= code <= 0xDCFF:
            out.append(f"\\{code - 0xDC00:03o}")
        elif char in _NAMED_ESCAPES:
            out.append(_NAMED_ESCAPES[char])
        elif code < 0x20 or code == 0x7F:
            out.append(f"\\{code:03o}")
        else:
            out.append(char)
    out.append('"')
    return "".join(out)


# In the NUL-joined paths of a listing: a byte that forces a path to be quoted, a leading quote
# or space, or a trailing space. NUL never occurs in a path.
_NEEDS_QUOTING = re.compile(r'[\x01-\x1f\x7f\\]|(?:\A|\x00)[" ]| (?:\x00|\Z)')


def _all_plain(paths: list[str]) -> bool:
    """Whether every path is valid UTF-8 needing no quotes, checked in two C passes over all
    of them: for these, sorting by ``str`` is sorting by UTF-8 bytes."""
    joined = "\0".join(paths)
    try:
        joined.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return _NEEDS_QUOTING.search(joined) is None


def encode(listing: DirListing) -> bytes:
    """The listing's bytes: one line per file and per empty directory, sorted by path bytes."""
    files = listing["files"]
    empty_dirs = listing["empty_dirs"]
    keys = [entry["relpath"] for entry in files]
    keys.extend(f"{relpath}/" for relpath in empty_dirs)
    if _all_plain(keys):
        plain = [
            (key, f"{entry['hash']} {entry['size']} {'x' if entry['isexec'] else '-'} {key}\n")
            for key, entry in zip(keys, files, strict=False)
        ]
        plain.extend((key, f"- - - {key}\n") for key in keys[len(files) :])
        plain.sort(key=operator.itemgetter(0))
        return "".join(line for _, line in plain).encode("utf-8")
    lines = list[tuple[bytes, str]]()
    for entry in files:
        raw = os.fsencode(entry["relpath"])
        flag = "x" if entry["isexec"] else "-"
        lines.append((raw, f"{entry['hash']} {entry['size']} {flag} {_field(raw)}\n"))
    for relpath in empty_dirs:
        raw = os.fsencode(relpath) + b"/"
        lines.append((raw, f"- - - {_field(raw)}\n"))
    lines.sort(key=operator.itemgetter(0))
    return "".join(line for _, line in lines).encode("utf-8")


def _unquote(field: str) -> bytes:
    """The path bytes a quoted field names."""
    if len(field) < 2 or not field.endswith('"'):
        raise exceptions.CorruptListingError(f"unterminated quoted path {field!r}")
    body = field[1:-1]
    out = bytearray()
    index = 0
    while index < len(body):
        char = body[index]
        if char == '"':
            raise exceptions.CorruptListingError(f"unescaped quote in path {field!r}")
        if char != "\\":
            out += char.encode("utf-8")
            index += 1
            continue
        escape = body[index + 1 : index + 2]
        if escape in _UNESCAPES:
            out.append(_UNESCAPES[escape])
            index += 2
        elif re.fullmatch(r"[0-3][0-7][0-7]", body[index + 1 : index + 4]):
            out.append(int(body[index + 1 : index + 4], 8))
            index += 4
        else:
            raise exceptions.CorruptListingError(f"bad escape in path {field!r}")
    return bytes(out)


def _relpath_error(raw: bytes) -> str | None:
    if not raw:
        return "an empty path"
    if b"\0" in raw:
        return "a NUL byte"
    if raw.startswith(b"/"):
        return "an absolute path"
    if any(segment in (b"", b".", b"..") for segment in raw.split(b"/")):
        return "an empty, '.' or '..' segment"
    return None


def decode(data: bytes) -> DirListing:
    """Parse a listing, refusing any that ``encode`` could not have written: so one set of
    members has one listing, and so one hash. A path is written as ``encode`` writes it, and no
    member lies inside a file or an empty directory the listing records."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as e:
        raise exceptions.CorruptListingError(f"not valid UTF-8 ({e.reason})") from e
    if text and not text.endswith("\n"):
        raise exceptions.CorruptListingError("the last line has no final newline")
    files = list[DirManifestEntry]()
    empty_dirs = list[str]()
    previous: bytes | None = None
    seen = set[bytes]()  # every member path so far; sorting puts an ancestor first
    for number, line in enumerate(text.split("\n")[:-1], start=1):
        parts = line.split(" ", 3)
        if len(parts) != 4:
            raise exceptions.CorruptListingError(f"line {number}: expected 4 fields")
        file_hash, size, flag, field = parts
        raw = _unquote(field) if field.startswith('"') else field.encode("utf-8")
        if _field(raw) != field:
            raise exceptions.CorruptListingError(
                f"line {number}: path {field!r} is not written as pivot writes it"
            )
        is_dir = file_hash == "-"
        if is_dir:
            if size != "-" or flag != "-" or not raw.endswith(b"/"):
                raise exceptions.CorruptListingError(
                    f"line {number}: an empty directory is '- - - <path>/'"
                )
            member = raw[:-1]
        else:
            if not _HASH.fullmatch(file_hash):
                raise exceptions.CorruptListingError(f"line {number}: bad hash {file_hash!r}")
            if not _SIZE.fullmatch(size):
                raise exceptions.CorruptListingError(f"line {number}: bad size {size!r}")
            if flag not in ("x", "-"):
                raise exceptions.CorruptListingError(f"line {number}: bad flag {flag!r}")
            if raw.endswith(b"/"):
                raise exceptions.CorruptListingError(f"line {number}: a file path ends in '/'")
            member = raw
        if error := _relpath_error(member):
            raise exceptions.CorruptListingError(f"line {number}: {error}")
        if previous is not None and raw <= previous:
            raise exceptions.CorruptListingError(f"line {number}: paths are not sorted and unique")
        previous = raw
        segments = member.split(b"/")
        for depth in range(1, len(segments) + 1):
            if (inner := b"/".join(segments[:depth])) in seen:
                raise exceptions.CorruptListingError(
                    f"line {number}: {os.fsdecode(member)!r} is inside, or is, "
                    + f"{os.fsdecode(inner)!r}, which the listing records as a file or an "
                    + "empty directory"
                )
        seen.add(member)
        relpath = os.fsdecode(member)
        if is_dir:
            empty_dirs.append(relpath)
        else:
            files.append(
                DirManifestEntry(
                    relpath=relpath, hash=file_hash, size=int(size), isexec=flag == "x"
                )
            )
    return DirListing(files=files, empty_dirs=empty_dirs)


def from_inline(raw_files: object, raw_dirs: object) -> DirListing | None:
    """The listing an older pivot recorded inline (a lock entry's or a ``.pvt``'s ``manifest``
    and ``empty_dirs``), or None when it is malformed or names a path outside its directory."""
    if not isinstance(raw_files, list) or not isinstance(raw_dirs, list):
        return None
    files = list[DirManifestEntry]()
    for raw in cast("list[object]", raw_files):
        if not isinstance(raw, dict):
            return None
        entry = cast("dict[str, object]", raw)
        relpath, file_hash = entry.get("relpath"), entry.get("hash")
        size, isexec = entry.get("size"), entry.get("isexec", False)
        if not (
            isinstance(relpath, str)
            and isinstance(file_hash, str)
            and _HASH.fullmatch(file_hash)
            and isinstance(size, int)
            and not isinstance(size, bool)
            and size >= 0
            and isinstance(isexec, bool)
        ):
            return None
        files.append(DirManifestEntry(relpath=relpath, hash=file_hash, size=size, isexec=isexec))
    empty_dirs = cast("list[object]", raw_dirs)
    if not all(isinstance(relpath, str) for relpath in empty_dirs):
        return None
    members = DirListing(files=files, empty_dirs=cast("list[str]", empty_dirs))
    try:
        return decode(encode(members))  # refuses traversal, absolute paths and duplicates
    except exceptions.CorruptListingError:
        return None


# =============================================================================
# Paths
# =============================================================================


def _enc(value: str) -> str:
    """``value``'s UTF-8 bytes with ``[A-Za-z0-9_.@-]`` kept and every other byte ``%XX``."""
    return "".join(
        chr(byte) if byte in _ENC_KEEP else f"%{byte:02X}"
        for byte in value.encode("utf-8", "surrogateescape")
    )


def _short(value: str) -> str:
    """A deterministic XXH64 abbreviation for an overlong listing name.

    The original value remains in the lock or ``.pvt``; only its sidecar's name changes.
    """
    return f"~{xxhash.xxh64(os.fsencode(value)).hexdigest()}"


def _checked(path: pathlib.Path, fallback: Callable[[], pathlib.Path]) -> pathlib.Path:
    """``path`` if its final name fits NAME_MAX, else its deterministic ``fallback()``."""
    return path if len(os.fsencode(path.name)) <= _NAME_MAX else fallback()


def output_listing_path(stages_dir: pathlib.Path, identity: ArtifactIdentity) -> pathlib.Path:
    """``<stages_dir>/<stage_name>=<enc(key)>.listing``, beside the writing stage's lock.

    A key whose encoded bytes would exceed NAME_MAX uses ``~`` plus its XXH64 digest instead;
    the original key remains in the lock, so this changes no artifact identity.
    """
    key = identity.key or ""
    return _checked(
        stages_dir / f"{identity.producer}={_enc(key)}{SUFFIX}",
        lambda: stages_dir / f"{identity.producer}={_short(key)}{SUFFIX}",
    )


def input_listing_path(stages_dir: pathlib.Path, input_path: str) -> pathlib.Path:
    """``<stages_dir>/=inputs/<enc(project-relative path)>.listing``, one per project input.

    An encoded path beyond NAME_MAX uses ``~`` plus its XXH64 digest.
    """
    inputs = stages_dir / INPUTS_DIR
    return _checked(
        inputs / f"{_enc(input_path)}{SUFFIX}",
        lambda: inputs / f"{_short(input_path)}{SUFFIX}",
    )


def tracked_listing_path(pvt_path: pathlib.Path) -> pathlib.Path:
    """``<path>.pvt.listing``, beside a tracked directory's ``.pvt``; a name that would exceed
    NAME_MAX uses ``.~<XXH64>.pvt.listing`` in the same directory."""
    direct = pvt_path.with_name(pvt_path.name + SUFFIX)
    return _checked(
        direct,
        lambda: pvt_path.with_name(f".{_short(pvt_path.name)}.pvt{SUFFIX}"),
    )


# =============================================================================
# Reading and writing
# =============================================================================


CheckedBytes = NewType("CheckedBytes", bytes)
"""Listing bytes known to hash to the directory hash they were read for (``check_hash``,
``check``, ``read_bytes``); only these reach ``decode_from`` and ``parse``."""

LOCK_OR_PVT_RECORDS = "its lock or .pvt records"
RUN_CACHE_ROW_RECORDS = "its run-cache row records"


def check_hash(
    data: bytes, expected: str, source: pathlib.Path | str, *, recorded_by: str
) -> CheckedBytes:
    """``data`` as listing bytes for directory hash ``expected``, refused, naming ``source``
    and ``recorded_by``, unless they hash to ``expected``. A non-empty ``recorded_by`` follows
    the hash after one space; an empty one ends the message at the hash."""
    actual = digest(data)
    if actual != expected:
        refusal = f"{source}: its bytes hash to {actual}, not to the directory hash {expected}"
        raise exceptions.CorruptListingError(f"{refusal} {recorded_by}" if recorded_by else refusal)
    return CheckedBytes(data)


def check(
    data: bytes,
    record: DirHash,
    source: pathlib.Path | str,
    *,
    recorded_by: str = LOCK_OR_PVT_RECORDS,
) -> CheckedBytes:
    """``data`` as listing bytes for ``record``, refused, naming ``source`` and ``recorded_by``
    (who records the directory), unless they hash to ``record["hash"]``."""
    return check_hash(data, record["hash"], source, recorded_by=recorded_by)


class OnStale(enum.Enum):
    """What a listing read does with a committed listing that does not hash to its record."""

    WARN = "warn"
    """Use the cache's copy, with one warning naming the file (``_warn_stale``)."""
    QUIET = "quiet"
    """Use the cache's copy without a word, for a reader of a stage the command does not run;
    the cache object found only in the legacy state directory draws no notice either."""
    REFUSE = "refuse"
    """Refuse it at once, for ``pivot verify``: a fresh clone has no cache to fall back on."""


# The check of a committed listing a read takes, keying the warning about one it passes over
# (``read_warnings.warn_once``): a read that takes the file, or finds none, forgets it.
_COMMITTED_CHECK = "committed listing"


def _warn_stale(source: pathlib.Path | str, problem: str, commit: str | None) -> None:
    """Warn about the committed listing at ``source`` that a read had to pass over, naming what
    puts it right, once per process while that file is unchanged on disk, and again when the
    problem comes back after a read took the file (``_read_clean``). A file read at a git
    revision (``source`` given as text, which names the revision as given) is keyed on the
    commit it was read at (``commit``), which never changes, so a revision that moves to another
    commit (``HEAD``, a branch) is warned about again."""
    message = (
        f"{problem}; using the cache's copy of that listing. "
        + exceptions.CorruptListingError.REMEDY
    )
    if isinstance(source, str):
        assert commit is not None, "bytes read at a revision come from a commit"
        read_warnings.warn_once_at_commit(logger, source, commit, message, check=_COMMITTED_CHECK)
    else:
        read_warnings.warn_once(
            logger, source, read_warnings.mtime_ns(source), message, check=_COMMITTED_CHECK
        )


def _read_clean(source: pathlib.Path | str | None) -> None:
    """A read found nothing to pass over in the committed listing at ``source`` (it took the
    file, or found none): forget a warning given before about that workspace file, so it is
    given again if its problem comes back (``_COMMITTED_CHECK``). A file at a commit never
    changes."""
    if source is not None and not isinstance(source, str):
        read_warnings.forget(logger, source, _COMMITTED_CHECK)


_DIRECTORY_IN_THE_WAY = (
    "a directory where pivot keeps a listing file; move anything in it aside and remove it "
    + "before anything else (a stage run refuses it, and `git checkout` deletes what it holds)"
)


def _unreadable_reason(
    path: pathlib.Path,
    error: OSError,
    view: state_dir_mod.View,
    *,
    removal: OSError | None = None,
) -> str:
    """The message for the entry at ``path``, a listing path or a cache object, whose read
    raised ``error``. A directory there is named as one, and a symlink to a directory as a link,
    with its target as ``view`` reads it (``View.readlink``: the run's writes before the read
    leave it); any other entry by the operating system's reason (``strerror``, else the error's
    words). An entry the readlink refuses, a directory or a link changed since the read, is named
    as a directory. ``removal`` is the error that ``rmdir`` of the entry raised (``write``): its
    reason follows a directory's text, never a link's, since ``rmdir`` of a link fails whatever
    it points to. Each path, target and reason prints escaped (``display.escape_control``), so
    the message stays on one line."""
    shown = display.escape_control(str(path))
    if not isinstance(error, IsADirectoryError):
        return f"{shown}: cannot be read ({display.escape_control(error.strerror or str(error))})"
    with contextlib.suppress(OSError):
        target = display.escape_control(view.readlink(path))
        return (
            f"{shown}: a symlink to the directory {target}, where pivot keeps a listing file; "
            + "move the link aside before anything else"
        )
    directory = f"{shown}: {_DIRECTORY_IN_THE_WAY}"
    if removal is None:
        return directory
    return f"{directory} ({display.escape_control(removal.strerror or str(removal))})"


class _CachedListing(NamedTuple):
    """The cache's listing object at a record's hash (``_read_cached``)."""

    data: CheckedBytes
    """Its bytes, checked against the record."""
    path: pathlib.Path


def _check_cached(
    data: bytes, record: DirHash, path: pathlib.Path, *, recorded_by: str
) -> _CachedListing:
    """``data``, the bytes of the cache's listing object at ``path``, checked against ``record``
    (``check``, naming ``path`` and ``recorded_by``). Bytes of another hash raise
    ``CachedListingHashError`` with ``check``'s message."""
    try:
        return _CachedListing(check(data, record, path, recorded_by=recorded_by), path)
    except exceptions.CorruptListingError as e:
        raise exceptions.CachedListingHashError(str(e)) from e


def _downloaded(
    cache_dir: pathlib.Path, record: DirHash, data: bytes, *, recorded_by: str
) -> _CachedListing:
    """``data``, the bytes a remote read downloaded at ``record``'s hash, as the cache object
    that download puts at its path in the configured cache (``cache.get_cache_path``), checked
    as the run's read of that object checks it (``_check_cached``)."""
    path = cache.get_cache_path(cache_dir, record["hash"])
    return _check_cached(data, record, path, recorded_by=recorded_by)


def _downloaded_bytes(published: cache.Published, directory_hash: str) -> bytes | None:
    """The bytes the run's downloads put at ``directory_hash`` in the cache, which lacks that
    object now, as ``published`` foresees them: the listing a row's read downloaded
    (``cache.Published.listings``), else the bytes of any object a download publishes there,
    read from the remote (``cache.Published.object_bytes``), such as an empty file at an empty
    directory's hash; None where no download puts one there or those bytes cannot be read."""
    members = published.listings.get(directory_hash)
    return encode(members) if members is not None else published.object_bytes(directory_hash)


def _read_cached(
    cache_dir: pathlib.Path | None,
    record: DirHash,
    *,
    notice: bool,
    recorded_by: str = LOCK_OR_PVT_RECORDS,
    published: cache.Published,
) -> _CachedListing | None:
    """The cache's listing object at ``record``'s hash (``cache.resolve_cache_object_path``), its
    bytes read as ``published`` models the cache (``cache.Published.object_read``) and checked
    against ``record`` (``_check_cached``), or None with no cache or no such object. Where neither
    the configured nor the legacy cache holds it, what the run's downloads put there
    (``published``, ``_downloaded_bytes``) is that object, as the run reads it once the download
    put it there (``_downloaded``).
    The lookup's ``OSError`` (a prefix directory this user cannot search) is raised as it is.
    An object that cannot be read raises ``ListingUnavailableError`` from the ``OSError``,
    naming the object and the operating system's reason (``_unreadable_reason``). An object
    whose bytes do not hash to ``record`` raises ``CachedListingHashError``, with ``check``'s
    message, which names ``recorded_by``."""
    if cache_dir is None:
        return None
    cached = cache.resolve_cache_object_path(cache_dir, record["hash"], notice=notice)
    if cached is None:
        downloaded = _downloaded_bytes(published, record["hash"])
        if downloaded is None:
            return None
        return _downloaded(cache_dir, record, downloaded, recorded_by=recorded_by)
    try:
        data = published.object_read(cached)
    except FileNotFoundError:
        # Removed since it was found
        return None
    except OSError as e:
        raise exceptions.ListingUnavailableError(
            _unreadable_reason(cached, e, workspace.DISK)
        ) from e
    return _check_cached(data, record, cached, recorded_by=recorded_by)


def _cache_object_name(record: DirHash) -> str:
    """How ``parse`` names the cache's listing object at ``record``'s hash, wherever it sits."""
    return f"cache object {record['hash']}"


def _resolve(
    found: bytes | None,
    source: pathlib.Path | str | None,
    record: DirHash,
    cache_dir: pathlib.Path | None,
    *,
    on_stale: OnStale,
    problem: exceptions.CorruptListingError | None = None,
    dangling_target: str | None = None,
    recorded_by: str = LOCK_OR_PVT_RECORDS,
    commit: str | None = None,
    published: cache.Published | None,
) -> tuple[CheckedBytes, pathlib.Path | str]:
    """The checked bytes of ``record``'s listing and the name ``parse`` gives where they came
    from, by the one rule every reader follows.

    ``found`` is the committed listing's bytes (at ``source``: a workspace file, or a file at
    a git revision, read at the git commit ``commit``), None when there is none; ``problem``
    says why a file there could not be read. Committed bytes that hash to ``record`` are taken,
    once the cache object at ``record``'s hash, when there is one, is checked to hold the same
    bytes. Bytes that do not, or a file that cannot be read, are passed over for the cache
    object, which is checked and never changes (``on_stale`` says whether with a warning, or
    refuses them at once): a shared input listing that a later run of another stage moved on, a
    lock reverted without its listing, a merge, or a run interrupted between writing the listing
    and the lock. Only when the cache lacks that object too is the committed file refused.

    ``published`` is what the run's downloads put into the cache before this read
    (``cache.Published``; None, the run's own read, models the cache as it stands). Where the
    cache lacks the object, what a row's read downloaded at its hash stands in for it
    (``_read_cached``): a committed file that is missing or passed over gives way to it, with the
    same warning, as it gives way to that cache object in the run. Committed bytes that hash to
    ``record`` are compared with that object too, as the run compares them with the object its
    download left in the cache.

    ``dangling_target`` is the target the view's readlink gave for a symlink at ``source`` whose
    target does not exist, or does not once the run's writes before the read ran
    (``_read_located``). Such a link gives no bytes, as when no file is there: it is never a
    ``problem``, so under every ``on_stale`` the cache's object is taken in its place with no
    warning. Only the ``ListingMissingError`` raised when no place gives the listing uses it,
    naming the link and its target where it would say ``source`` does not exist.

    With a cache (``cache_dir``), a refusal where the cache could not give the listing is a
    ``ListingUnavailableError`` (whose docstring says where); without one, the committed file's
    own refusal is raised. The cache object's lookup raises its ``OSError`` as it is
    (``_read_cached``). Every other refusal, a collision (``ListingCollisionError``), a cache
    object whose bytes do not hash to ``record`` (``CachedListingHashError``), or a committed
    file refused at once, is a ``CorruptListingError`` of its own kind. A refusal of bytes that
    do not hash to ``record`` names ``recorded_by``, who records the directory.
    """
    notice = on_stale is not OnStale.QUIET
    # The run's own read, which no download precedes, models the cache as it stands
    model = cache.Published(cache_dir) if published is None else published
    if found is not None:
        assert source is not None, "committed bytes come from a named file"
        try:
            checked = check(found, record, source, recorded_by=recorded_by)
        except exceptions.CorruptListingError as e:
            problem = e
        else:
            cached = _read_cached(
                cache_dir, record, notice=notice, recorded_by=recorded_by, published=model
            )
            _read_clean(source)
            if cached is None:
                return checked, source
            if cached.data != checked:
                raise exceptions.ListingCollisionError(
                    f"{source}: its bytes differ from the canonical cache listing {cached.path}, "
                    + f"though both hash to directory {record['hash']}; refuse an XXH64 collision"
                )
            return checked, source
    if problem is None:
        _read_clean(source)
    if problem is not None and on_stale is OnStale.REFUSE:
        raise problem
    cached = _read_cached(
        cache_dir, record, notice=notice, recorded_by=recorded_by, published=model
    )
    if cached is not None:
        if problem is not None:
            if notice:
                assert source is not None, "only a named file gives a problem"
                _warn_stale(source, str(problem), commit)
            else:
                logger.debug("%s; using the cache's copy of that listing", problem)
        return cached.data, _cache_object_name(record)
    if problem is not None:
        if cache_dir is None:
            raise problem
        raise exceptions.ListingUnavailableError(str(problem)) from problem
    cache_object = None if cache_dir is None else f"the cache object {record['hash']}"
    if dangling_target is not None:
        # The link itself exists, so "neither <source> nor ..." would send its reader looking
        # for an entry that is there; what is missing is its target
        link = display.escape_control(str(source))
        target = display.escape_control(dangling_target)
        reason = f"{link} is a symlink whose target {target} does not exist"
        if cache_object is not None:
            reason += f", and {cache_object} does not exist"
    else:
        # Each place the listing could have come from, all of them missing
        where = list[str]() if source is None else [str(source)]
        if cache_object is not None:
            where.append(cache_object)
        if not where:
            reason = "no listing file and no cache"
        elif len(where) == 1:
            reason = f"{where[0]} does not exist"
        else:
            reason = f"neither {' nor '.join(where)} exists"
    raise exceptions.ListingMissingError(f"No listing for directory {record['hash']}: {reason}")


def _read_located(
    committed: pathlib.Path | None,
    record: DirHash,
    cache_dir: pathlib.Path | None,
    *,
    view: state_dir_mod.View,
    on_stale: OnStale = OnStale.WARN,
    recorded_by: str = LOCK_OR_PVT_RECORDS,
    published: cache.Published | None,
) -> tuple[CheckedBytes, pathlib.Path | str]:
    """``_resolve`` for the listing file at ``committed`` in the workspace, read through ``view``
    (the run's, ``workspace.DISK``, or a prediction's walk's) with ``published``
    (``workspace.read_bytes``: one a restore of the run's earlier writes leaves reads as its
    cache object once the run's downloads ran). An entry there that cannot give its bytes (a
    directory or a symlink to one, a file this user cannot read, a symlink loop) is treated as a
    file that does not hash to its record, named by ``_unreadable_reason``. A symlink whose
    target does not exist, or whose resolution meets an entry the run's writes before the read
    remove (``View.removed``), is read as no entry there, as is an entry those writes remove;
    ``_resolve`` names a link left standing, with its target, only when no place gives the
    listing."""
    found: bytes | None = None
    problem: exceptions.CorruptListingError | None = None
    dangling_target: str | None = None
    if committed is not None:
        try:
            found = workspace.read_bytes(view, committed, published)
        except FileNotFoundError:
            # No entry, or a symlink whose target is gone: only a link left standing has a target
            # to name. One removed, or replaced by a file, since the read leaves the plain message
            if view.lexists(committed):
                with contextlib.suppress(OSError):
                    dangling_target = view.readlink(committed)
        except OSError as e:
            problem = exceptions.CorruptListingError(_unreadable_reason(committed, e, view))
    return _resolve(
        found,
        committed,
        record,
        cache_dir,
        on_stale=on_stale,
        problem=problem,
        dangling_target=dangling_target,
        recorded_by=recorded_by,
        published=published,
    )


def read_bytes(
    committed: pathlib.Path | None,
    record: DirHash,
    cache_dir: pathlib.Path | None,
    *,
    view: state_dir_mod.View,
    on_stale: OnStale = OnStale.WARN,
    recorded_by: str = LOCK_OR_PVT_RECORDS,
) -> CheckedBytes:
    """The listing bytes checked against ``record``'s hash, the file at ``committed`` read
    through ``view`` (``_read_located``); a hash refusal names ``recorded_by``, who records the
    directory."""
    data, _ = _read_located(
        committed,
        record,
        cache_dir,
        view=view,
        on_stale=on_stale,
        recorded_by=recorded_by,
        published=None,
    )
    return data


def read_bytes_if_matching(
    committed: pathlib.Path,
    record: DirHash,
    cache_dir: pathlib.Path | None,
    *,
    view: state_dir_mod.View,
    recorded_by: str = LOCK_OR_PVT_RECORDS,
) -> CheckedBytes | None:
    """The bytes of the listing file at ``committed``, read through ``view``
    (``workspace.read_bytes``: one a restore of the run's earlier writes leaves reads as the
    cache's own object), when they hash to ``record``, else None. A path whose read fails (no
    entry, a symlink whose target does not exist, one whose resolution meets an entry the run's
    writes before the read remove (``View.removed``), a directory, no permission), or whose
    bytes do not hash, is passed over with one debug record naming it and why, a failed read as
    ``_unreadable_reason`` names it. Matching bytes still go through ``_resolve``: bytes that
    differ from the cache's object at the same hash raise ``CorruptListingError`` (an XXH64
    collision), a cache object whose bytes do not hash to ``record`` is refused naming
    ``recorded_by``, and its cache lookup may report the legacy state directory."""
    try:
        found = workspace.read_bytes(view, committed, None)
    except OSError as e:
        # The reason for a directory costs a readlink, which only debug output needs
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("%s; passed over", _unreadable_reason(committed, e, view))
        return None
    if digest(found) != record["hash"]:
        logger.debug("%s: does not hash to directory %s; passed over", committed, record["hash"])
        return None
    return _resolve(
        found,
        committed,
        record,
        cache_dir,
        on_stale=OnStale.WARN,
        recorded_by=recorded_by,
        published=None,
    )[0]


def decode_from(data: CheckedBytes, source: pathlib.Path | str) -> DirListing:
    """Decode checked listing bytes, naming ``source`` on error."""
    try:
        return decode(data)
    except exceptions.CorruptListingError as e:
        raise exceptions.CorruptListingError(f"{source}: {e}") from e


def parse(
    data: CheckedBytes,
    record: DirHash,
    source: pathlib.Path | str,
    *,
    recorded_by: str = LOCK_OR_PVT_RECORDS,
) -> DirListing:
    """Decode listing bytes checked against ``record``, naming ``source`` on error. A listing
    that does not decode, or whose file count or size is not the one ``record`` holds, is
    refused (``ListingRecordMismatchError``); a count or size refusal gives ``recorded_by``
    (the words that name who records the directory) before the recorded count and size."""
    try:
        parsed = decode_from(data, source)
    except exceptions.CorruptListingError as e:
        raise exceptions.ListingRecordMismatchError(str(e)) from e
    sizes = sum(entry["size"] for entry in parsed["files"])
    if len(parsed["files"]) != record["nfiles"] or sizes != record["size"]:
        raise exceptions.ListingRecordMismatchError(
            f"{source}: lists {len(parsed['files'])} files of {sizes} bytes, but {recorded_by} "
            + f"{record['nfiles']} files of {record['size']} bytes"
        )
    return parsed


def read(
    committed: pathlib.Path | None,
    record: DirHash,
    cache_dir: pathlib.Path | None,
    *,
    view: state_dir_mod.View,
    on_stale: OnStale = OnStale.WARN,
    recorded_by: str = LOCK_OR_PVT_RECORDS,
    published: cache.Published | None,
) -> DirListing:
    """The listing ``record`` names, by the workspace file at ``committed`` read through ``view``
    (``_read_located``: the run's, ``workspace.DISK``, or a prediction's walk's, where what the
    run's writes before the read remove is absent) or the cache as the run's downloads leave it
    (``published``, ``_resolve``; None answers as an empty one, the run's), parsed. Each refusal
    of its hash, count or size names ``recorded_by``, who records the directory:
    ``LOCK_OR_PVT_RECORDS``, or ``RUN_CACHE_ROW_RECORDS`` for a row's."""
    data, source = _read_located(
        committed,
        record,
        cache_dir,
        view=view,
        on_stale=on_stale,
        recorded_by=recorded_by,
        published=published,
    )
    return parse(data, record, source, recorded_by=recorded_by)


def read_downloaded(
    members: DirListing, record: DirHash, cache_dir: pathlib.Path, *, recorded_by: str
) -> DirListing:
    """``members``, a listing a remote read downloaded at ``record``'s hash, as ``read`` reads
    the cache object that download leaves under the object root ``cache_dir``: its hash checked
    by ``_read_cached``'s rule (``_downloaded``, naming the object's path in the cache), then its
    file count and size by ``parse``, naming the object as ``_resolve`` names it. So each
    refusal, which names ``recorded_by``, reads as the run's read of that object reads."""
    cached = _downloaded(cache_dir, record, encode(members), recorded_by=recorded_by)
    return parse(cached.data, record, _cache_object_name(record), recorded_by=recorded_by)


def read_found(
    found: bytes | None,
    source: str,
    record: DirHash,
    cache_dir: pathlib.Path | None,
    *,
    commit: str | None,
    recorded_by: str = LOCK_OR_PVT_RECORDS,
) -> DirListing:
    """The listing ``record`` names, by committed bytes read at a git revision (``found``, the
    file named ``source`` at ``commit``; None when there is none, and ``commit`` None when the
    revision names no commit) or the cache (``_resolve``), parsed; hash, count and size
    refusals name ``recorded_by``."""
    data, where = _resolve(
        found,
        source,
        record,
        cache_dir,
        on_stale=OnStale.WARN,
        recorded_by=recorded_by,
        commit=commit,
        published=None,
    )
    return parse(data, record, where, recorded_by=recorded_by)


def write(path: pathlib.Path, data: bytes) -> None:
    """Write a committed listing file atomically, leaving one that holds ``data`` untouched.

    No listing name is ever a directory of pivot's (a stage name holds no ``=``), so an empty
    directory at ``path`` is replaced. One that holds anything, or a symlink to a directory, is
    refused (CorruptListingError, raised from ``rmdir``'s error), as ``_unreadable_reason``
    names it: a directory with ``rmdir``'s reason, a link as a link, with its target. A file
    that cannot be read is replaced.
    """
    try:
        if path.read_bytes() == data:
            return
    except FileNotFoundError:
        pass
    except IsADirectoryError as e:
        try:
            path.rmdir()
        except OSError as removal:
            raise exceptions.CorruptListingError(
                _unreadable_reason(path, e, workspace.DISK, removal=removal)
            ) from removal
    except OSError:
        pass

    def write_bytes(fd: int) -> None:
        with os.fdopen(fd, "wb") as f:
            f.write(data)

    cache.atomic_write_file(path, write_bytes)


def store_object(cache_dir: pathlib.Path, directory_hash: str, data: bytes) -> None:
    """Put a listing in the cache as the object at its directory's hash, read-only.

    Bytes that do not hash to ``directory_hash`` are refused. An existing object must have the
    same bytes: XXH64 is only an index, so two different listings with the same digest are a
    collision, not interchangeable cache objects. The existing object is the configured cache's,
    or when it has none the legacy cache's (``cache.resolve_cache_object_path``), whose bytes a
    reader takes for that hash; equal bytes from the legacy cache are still copied into the
    configured cache. An existing object whose bytes hash to another value raises
    ``CachedListingHashError``, and one of other bytes at the same hash
    ``ListingCollisionError``, each naming the object, so each prints its own remedy. Those
    checks come before the staging (``held_object``).
    """
    published = cache.Published(cache_dir)
    if held_object(cache_dir, directory_hash, data, published):
        return
    cache_path = cache.get_cache_path(cache_dir, directory_hash)
    with cache.staged_cache_file(cache_path) as staged:
        staged.write_bytes(data)
        os.chmod(staged, 0o444)
        if cache.publish_cache_object(staged, cache_path):
            return
    _ = _holds(cache_path, directory_hash, data, published)


def held_object(
    cache_dir: pathlib.Path, directory_hash: str, data: bytes, published: cache.Published
) -> bool:
    """Whether the configured cache holds ``data`` as the object at ``directory_hash`` already, so
    ``store_object`` stages nothing: its checks before the staging, which only read, each object
    read as ``published`` models the cache (``_holds``). Bytes that do not hash to
    ``directory_hash`` raise ``ValueError``; the configured cache's object, and, where the
    configured cache holds none, the legacy cache's, raise what ``_holds`` raises."""
    cache_path = cache.get_cache_path(cache_dir, directory_hash)
    actual = digest(data)
    if actual != directory_hash:
        raise ValueError(
            f"Listing bytes hash to {actual}, not to directory hash {directory_hash}; not cached"
        )
    if _holds(cache_path, directory_hash, data, published):
        return True
    legacy_path = cache.resolve_cache_object_path(cache_dir, directory_hash)
    if legacy_path is not None and legacy_path != cache_path:
        _ = _holds(legacy_path, directory_hash, data, published)
    return False


def _holds(
    existing_path: pathlib.Path, directory_hash: str, data: bytes, published: cache.Published
) -> bool:
    """Whether the object at ``existing_path``, read as ``published`` models the cache
    (``cache.Published.object_read``), holds ``data``, the bytes of the listing at
    ``directory_hash``: False where there is none. One whose bytes hash to another value raises
    ``CachedListingHashError``, and one of other bytes at the same hash ``ListingCollisionError``,
    each naming the object."""
    try:
        existing = published.object_read(existing_path)
    except FileNotFoundError:
        return False
    if existing == data:
        return True
    existing_hash = digest(existing)
    if existing_hash != directory_hash:
        raise exceptions.CachedListingHashError(
            f"{existing_path}: its bytes hash to {existing_hash}, not to directory hash "
            + f"{directory_hash}"
        )
    raise exceptions.ListingCollisionError(
        f"{existing_path}: its bytes differ from a listing that also hashes to directory "
        + f"{directory_hash}; refuse an XXH64 collision"
    )
