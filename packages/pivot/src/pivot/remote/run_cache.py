"""Run-cache rows on a remote: the rows a remote holds beside its cache objects, one per stage and
64-hex run key, at ``keys.run_cache_key``.

``RemoteRef`` names the remote a command reads run-cache rows from or sends them to.
``fetch_row`` reads a stage's row and brings into the local cache every object it names, for the
worker to restore the stage from (``executor.worker``); ``lookup_row`` reads and checks the row
the same way and downloads nothing into the cache, reading the listings it needs into memory,
for the walk of ``pivot status``, the dry runs and ``pivot pull`` (``status.walk_run_cache``), a
prediction of the run foreseeing each download into the cache ``fetch_row`` makes (``_staged``),
and ``fetch_hit`` brings into the cache the objects of a row the walk found,
for ``pivot pull`` to file it; ``describe_miss`` says why a row could not restore it.
``stage_row`` reads what a push of a stage sends, from its lock and its local row, and
``push_stage`` (``push_row``) sends it: the objects first, then the row, create-only;
``preview_stage`` says what that push would name, sending only reads and writing nothing, for
its dry run. Both decide a row already at the key by one rule (``_existing_row``).
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import pathlib
from typing import TYPE_CHECKING, Literal, NamedTuple, cast

import yaml

from pivot import display, exceptions, gc_guard, run_history, skip, types, yaml_config
from pivot.remote import batch, blobs, keys
from pivot.remote import config as remote_config
from pivot.storage import cache, listing, lock, state

if TYPE_CHECKING:
    import threading
    from collections.abc import Callable, Collection, Coroutine, Iterable, Mapping

    from pivot.remote import protocol

# At most this many objects are named in one miss; the rest are counted
_NAMED_OBJECTS = 10
# How often a row read looks at its run's stop flag
_STOP_POLL_SECONDS = 0.1


class RemoteRef(NamedTuple):
    """The remote whose run-cache rows a command reads or sends: its configured name, and its URL
    as its backend normalizes it (``RemoteStorage.url``). ``protocol.open_remote(url)`` opens it
    again, in any process: a tuple of two strings pickles."""

    name: str
    url: str


def configured_remote(
    flag: bool | None,
    *,
    remote_name: str | None = None,
    option: str = "--remote-run-cache",
    key: str = "remote.run_cache",
    configured: Callable[[], bool] | None = None,
) -> RemoteRef | None:
    """Resolve an opted-in remote, naming the flag or configuration that requires it."""
    from pivot import config
    from pivot.remote import sync

    if flag is None:
        if not (config.get_remote_run_cache if configured is None else configured)():
            return None
        asked_by = (
            f"{key} is true and needs a usable remote (turn it off with "
            + f"--no-{option.removeprefix('--')} or 'pivot config set {key} false')"
        )
    elif flag:
        asked_by = f"{option} needs a usable remote"
    else:
        return None
    try:
        remote, name = sync.create_remote_from_name(remote_name)
    except exceptions.RemoteError as error:
        raise exceptions.RemoteError(f"{asked_by}: {error.format_user_message()}") from error
    return RemoteRef(name, remote.url)


class RowHit(NamedTuple):
    """A row that can restore its stage: the stage's 64-hex run key it was read at, the row as
    the remote holds it, and every object it names (each output, each directory's listing and
    its members, each object its run read), sorted, each of which the remote holds."""

    run_key: str
    entry: run_history.RunCacheEntry
    objects: list[str]


type MissKind = Literal[
    "no_row",
    "unreadable",
    "other_outputs",
    "object_missing",
    "object_corrupt",
    "refused",
    "unreachable",
    "error",
]


class RowMiss(NamedTuple):
    """Why a remote row restores nothing: its kind, and the cause on one line, its URLs'
    credentials redacted."""

    kind: MissKind
    detail: str


def safe_detail(text: str) -> str:
    """``text`` on one line, without the full stop supplied by its surrounding sentence.

    Its URLs' user-info is hidden first (``display.redact_url_credentials``), before its
    whitespace is folded: folded first, a tab or a line break inside a credential would become a
    space, which ends a URL's authority, and leave the rest of the secret shown. Then lone
    surrogates are escaped so it encodes, its whitespace is folded to single spaces, and
    ``display.safe_message`` escapes controls.
    """
    masked = display.redact_url_credentials(text)
    encodable = masked.encode("utf-8", "backslashreplace").decode("utf-8")
    return display.safe_message(" ".join(encodable.split())).rstrip(".")


def _unreadable(why: str) -> RowMiss:
    return RowMiss("unreadable", safe_detail(f"the row cannot be read: {why}"))


def _named(hashes: list[str]) -> str:
    """``hashes``, comma-separated, the first ``_NAMED_OBJECTS`` of them, then how many more."""
    shown = ", ".join(hashes[:_NAMED_OBJECTS])
    rest = len(hashes) - _NAMED_OBJECTS
    return f"{shown} and {rest} more" if rest > 0 else shown


def parse_row(body: bytes) -> run_history.RunCacheEntry | RowMiss:
    """The run-cache row ``body`` holds, or why this pivot cannot read it (``unreadable``): bytes
    that are not JSON; JSON that is not a row this pivot reads (``run_history.run_cache_entry_error``,
    which also refuses a field this pivot does not know, as a newer pivot's row may hold); or an
    output hash that is not a content hash (that check only asks for a string)."""
    try:
        parsed: object = json.loads(body)
    except (ValueError, RecursionError) as e:  # JSONDecodeError and UnicodeDecodeError among them
        return _unreadable(str(e))
    error = run_history.run_cache_entry_error(parsed)
    if error is not None:
        return _unreadable(error)
    entry = cast("run_history.RunCacheEntry", parsed)
    for index, output in enumerate(entry["output_hashes"]):
        if not cache.is_valid_hash(output["hash"]):
            return _unreadable(f"output_hashes[{index}].hash is not a content hash")
    return entry


def _named_objects(
    entry: run_history.RunCacheEntry,
) -> tuple[set[str], list[types.DirHash]] | RowMiss:
    """What ``entry`` names that can be known without its directories' listings: each object it
    read and each output's object (a directory's listing among them); and the record of each
    directory whose files its listing names. Or why it cannot be read: an output is a directory
    without its size, or an older pivot's directory that lists its files inline, which no pivot
    files at a key this one computes."""
    named = set[str](entry["reads"] if "reads" in entry else [])
    listings = list[types.DirHash]()
    for output in entry["output_hashes"]:
        if "manifest" in cast("Mapping[str, object]", output):
            return _unreadable(f"the directory {output['path']} lists its files inline")
        record = run_history.entry_to_output_hash(output)
        if record is None:
            return _unreadable(f"the directory {output['path']} has no size")
        named.add(record["hash"])
        if types.is_dir_hash(record):
            listings.append(record)
    return named, listings


def request_miss(error: exceptions.RemoteError) -> RowMiss:
    """The miss a failed request to the remote is: ``unreadable`` for a row over the size a row
    may hold (``keys.MAX_ROW_BYTES``), ``unreachable`` for ``RemoteUnreachableError`` (no
    connection, a row read timeout, or an OS error that broke its connection before the answer
    began), ``refused`` when the remote refused it (403), ``error`` otherwise."""
    if isinstance(error, exceptions.RemoteRowTooLargeError):
        return _unreadable(exceptions.describe_error(error))
    detail = safe_detail(exceptions.describe_error(error))
    if isinstance(error, exceptions.RemoteUnreachableError):
        return RowMiss("unreachable", detail)
    if isinstance(error, exceptions.RemoteAccessDeniedError):
        return RowMiss("refused", detail)
    return RowMiss("error", detail)


def _cached(cache_dir: pathlib.Path, content_hash: str) -> pathlib.Path | None:
    """The cache's object ``content_hash`` (the configured or the legacy cache), or None."""
    return cache.resolve_cache_object_path(cache_dir, content_hash, notice=False)


def uncached(cache_dir: pathlib.Path, hashes: Iterable[str]) -> list[str]:
    """Each of ``hashes`` the cache at ``cache_dir`` (the object root) lacks, in their order
    (``_cached``)."""
    return [content_hash for content_hash in hashes if _cached(cache_dir, content_hash) is None]


async def _held(
    remote: protocol.RemoteStorage, hashes: list[str], cache_dir: pathlib.Path, jobs: int
) -> list[str] | RowMiss:
    """Each of ``hashes`` the cache at ``cache_dir`` lacks, once the remote itself says it holds
    every one (``batch.absent``, ``jobs`` requests at once); else the miss."""
    lacking = uncached(cache_dir, hashes)
    absent = await batch.absent(remote, lacking, jobs)
    if isinstance(absent, exceptions.RemoteError):
        return request_miss(absent)
    if absent:
        noun = "object" if len(absent) == 1 else "objects"
        return RowMiss(
            "object_missing", f"the remote lacks the {noun} {_named(absent)} that the row names"
        )
    return lacking


async def _download_batch(
    remote: protocol.RemoteStorage,
    hashes: list[str],
    files_dir: pathlib.Path,
    jobs: int,
    *,
    downloaded: list[str] | None = None,
) -> list[types.TransferResult]:
    """Download ``hashes`` in a verified batch, recording successes in ``downloaded`` if given."""
    if not hashes:
        return []
    results = await remote.download_batch(
        [(content_hash, cache.get_cache_path(files_dir, content_hash)) for content_hash in hashes],
        concurrency=jobs,
        readonly=True,
    )
    if downloaded is not None:
        downloaded.extend(result["hash"] for result in results if result["success"])
    return results


async def _download(
    remote: protocol.RemoteStorage,
    hashes: list[str],
    files_dir: pathlib.Path,
    downloaded: list[str],
    jobs: int,
) -> RowMiss | None:
    """Download a row's objects, ``jobs`` at once; report a connection failure before other
    transfer failures (``_transfer_miss``)."""
    try:
        results = await _download_batch(remote, hashes, files_dir, jobs, downloaded=downloaded)
    except exceptions.RemoteError as e:
        return request_miss(e)
    return _transfer_miss(results)


def _transfer_miss(results: list[types.TransferResult]) -> RowMiss | None:
    """The miss of a batch whose transfers gave ``results``: the first connection failure, else
    the first failure, in their order (``unreachable`` or ``error``); None when none failed."""
    first = None
    for result in results:
        if result["success"]:
            continue
        if "connection_failed" in result:
            first = result
            break
        if first is None:
            first = result
    if first is None:
        return None
    error = first["error"] if "error" in first else "the download failed"
    return not_downloaded(
        "unreachable" if "connection_failed" in first else "error", first["hash"], error
    )


def not_downloaded(kind: MissKind, content_hash: str, error: str) -> RowMiss:
    """The miss of a row one of whose objects, ``content_hash``, could not be downloaded."""
    return RowMiss(kind, safe_detail(f"object {content_hash} could not be downloaded: {error}"))


def _staged(hashes: list[str], files_dir: pathlib.Path) -> tuple[list[str], RowMiss | None]:
    """Each of ``hashes`` that ``_download`` into the object root ``files_dir`` stages there, and
    the miss it meets staging the others before their bytes arrive, as reads tell
    (``cache.staging_problem``), or None: the first such object's, in their order, as
    ``_download`` names the first that failed."""
    staged = list[str]()
    miss = None
    for content_hash in hashes:
        problem = cache.staging_problem(cache.get_cache_path(files_dir, content_hash))
        if problem is None:
            staged.append(content_hash)
        elif miss is None:
            miss = not_downloaded("error", content_hash, exceptions.describe_error(problem))
    return staged, miss


def _row_entry(
    body: bytes, declared: list[str]
) -> tuple[run_history.RunCacheEntry, set[str], list[types.DirHash]] | RowMiss:
    """The row ``body`` holds, as a restore reads it: when it parses (``parse_row``) and names
    exactly the outputs ``declared`` (their identity keys), with what it names before its
    directories' listings are read (``_named_objects``); else the miss (``other_outputs`` for a
    row that names other outputs). A push and its dry run read another writer's row through it
    too (``_existing_row``), so a push keeps no row that a restore would not read."""
    entry = parse_row(body)
    if isinstance(entry, RowMiss):
        return entry
    expected = sorted(declared)
    held = sorted(output["path"] for output in entry["output_hashes"])
    if held != expected:
        return RowMiss(
            "other_outputs",
            safe_detail(
                f"the row names the outputs {', '.join(held) or 'none'}, and the stage "
                + f"declares {', '.join(expected) or 'none'}"
            ),
        )
    named_objects = _named_objects(entry)
    if isinstance(named_objects, RowMiss):
        return named_objects
    return entry, *named_objects


async def _read_entry(
    remote: protocol.RemoteStorage,
    stage_name: str,
    run_key: str,
    stage_outs: list[types.ArtifactRef],
) -> tuple[run_history.RunCacheEntry, set[str], list[types.DirHash]] | RowMiss:
    """The row of ``stage_name`` at ``run_key`` on ``remote`` (its bytes alone,
    ``get_run_cache_body``), read as ``_row_entry`` reads it against the stage's outputs
    (``stage_outs``); else the miss (``no_row`` when the remote holds no row at the key)."""
    try:
        body = await remote.get_run_cache_body(stage_name, run_key)
    except exceptions.RemoteError as e:
        return request_miss(e)
    if body is None:
        return RowMiss("no_row", "the remote holds no row at the stage's run key")
    return _row_entry(body, [types.identity_key(ref.identity) for ref in stage_outs])


def _unreadable_listing(record: types.DirHash, error: Exception) -> RowMiss:
    """The miss of a row the listing of whose directory at ``record`` cannot be read: ``error``
    says why."""
    return RowMiss(
        "object_corrupt",
        safe_detail(
            f"the listing {record['hash']} of a directory the row names cannot be "
            + f"read: {exceptions.describe_error(error)}"
        ),
    )


def _members(record: types.DirHash, files_dir: pathlib.Path) -> listing.DirListing | RowMiss:
    """The listing of a directory a row names, at ``record``, from the object root
    ``files_dir``; or why it cannot be read. Hash, count and size refusals name the run-cache
    row."""
    try:
        return listing.read(None, record, files_dir, recorded_by=listing.RUN_CACHE_ROW_RECORDS)
    except (exceptions.CorruptListingError, exceptions.ListingMissingError) as e:
        return _unreadable_listing(record, e)


def _parsed(
    record: types.DirHash, data: bytes, recorded_by: str
) -> listing.DirListing | exceptions.CorruptListingError:
    """The listing at ``record`` from ``data``, its bytes held in memory, checked as a read of the
    same bytes as the cache object at ``record``'s hash checks them (``listing.check``,
    ``listing.parse``: its hash, file count and size, a refusal naming ``recorded_by``, who
    records the directory); or the refusal."""
    source = f"cache object {record['hash']}"
    try:
        checked = listing.check(data, record, source, recorded_by=recorded_by)
        return listing.parse(checked, record, source, recorded_by=recorded_by)
    except exceptions.CorruptListingError as e:
        return e


def _row_members(
    record: types.DirHash, parsed: listing.DirListing | exceptions.CorruptListingError
) -> listing.DirListing | RowMiss:
    """The members of a directory a row names, at ``record``, as ``parsed`` gives them, or the
    miss of a refusal (``_unreadable_listing``)."""
    if isinstance(parsed, exceptions.CorruptListingError):
        return _unreadable_listing(record, parsed)
    return parsed


class ListingRead(NamedTuple):
    """A directory listing read from the remote into memory (``read_listings``); its bytes are
    not kept."""

    checked: dict[tuple[int, int], listing.DirListing | exceptions.CorruptListingError]
    """Against each record it was read for, by that record's file count and size: its members,
    or why they cannot be read (``_parsed``)."""
    decoded: listing.DirListing | None
    """Its members as its bytes decode, whatever its records say; None for bytes that do not
    decode."""

    def members(self, record: types.DirHash) -> listing.DirListing | exceptions.CorruptListingError:
        """Its members against ``record``, one of the records it was read for, or the refusal."""
        return self.checked[(record["nfiles"], record["size"])]


class _ListingReading:
    """The read into memory (``keys.Reading``) of the listing at ``content_hash`` for
    ``records``, the records of the directories it lists, refusals naming ``recorded_by``.

    Its bytes are held while they start no more lines that are not an empty directory's (those
    start with ``-``) than the most files one of its records holds: past that, every record
    refuses the listing (``listing.parse``), so they are dropped and the rest only count to its
    length, and its result is None (``read_listings`` reads such a listing again). With
    ``length``, its bytes are held whatever they list, and bytes past ``length`` end the read."""

    def __init__(
        self,
        content_hash: str,
        records: Collection[types.DirHash],
        recorded_by: str,
        *,
        length: int | None = None,
    ) -> None:
        self._source: str = f"cache object {content_hash}"
        self._records: dict[tuple[int, int], types.DirHash] = {
            (record["nfiles"], record["size"]): record for record in records
        }
        self._most: int | None = (
            None if length is not None else max(nfiles for nfiles, _ in self._records)
        )
        self._limit: int | None = length
        self._recorded_by: str = recorded_by
        self._data: bytearray | None = bytearray()
        self._files: int = 0
        self.length: int = 0

    def start(self) -> None:
        self._data = bytearray()
        self._files = 0
        self.length = 0

    def received(self, chunk: bytes) -> None:
        self.length += len(chunk)
        if self._limit is not None and self.length > self._limit:
            raise exceptions.RemoteError(
                f"{self._source}: more than the {self._limit} bytes an earlier read found came"
            )
        if self._data is None:
            return
        start = len(self._data)
        self._data += chunk
        if self._most is None:
            return
        # Each new line start is a newline's next byte: count those whose next byte is not '-'
        low = max(start - 1, 0)
        self._files += self._data.count(b"\n", low, len(self._data) - 1)
        self._files -= self._data.count(b"\n-", low)
        if start == 0 and not self._data.startswith(b"-"):
            self._files += 1
        if self._files > self._most:
            self._data = None

    def result(self) -> ListingRead | None:
        if self._data is None:
            return None
        data = bytes(self._data)
        self._data = None
        checked = {
            key: _parsed(record, data, self._recorded_by) for key, record in self._records.items()
        }
        decoded = next(
            (
                members
                for members in checked.values()
                if not isinstance(members, exceptions.CorruptListingError)
            ),
            None,
        )
        if decoded is None:
            try:
                decoded = listing.decode(data)
            except exceptions.CorruptListingError:
                decoded = None
        return ListingRead(checked, decoded)


async def read_listings(
    remote: protocol.RemoteStorage,
    records: Mapping[str, Collection[types.DirHash]],
    recorded_by: Mapping[str, str],
    jobs: int,
) -> tuple[list[types.TransferResult], dict[str, ListingRead]]:
    """Read from the remote into memory the listing at each hash of ``records``, for the records
    there (``read_batch``, ``jobs`` at once), writing nothing to disk: each one checked against
    its hash, then against its records (``_ListingReading``; ``recorded_by`` names who records
    the listing at each hash), and its bytes dropped. Returns each read's result and each
    listing read, by hash. A request that fails before any read raises its ``RemoteError``.

    A listing whose bytes listed more files than any of its records holds before they all came
    is not held; if they hash to its key all the same, it is read again, held whole up to the
    length the first read found, as a download of it would be kept and read whole."""
    if not records:
        return [], {}
    readings = {
        content_hash: _ListingReading(content_hash, wanted, recorded_by[content_hash])
        for content_hash, wanted in records.items()
    }
    results, read = await remote.read_batch(readings, concurrency=jobs)
    over = {
        content_hash: _ListingReading(
            content_hash,
            records[content_hash],
            recorded_by[content_hash],
            length=readings[content_hash].length,
        )
        for content_hash, listed in read.items()
        if listed is None
    }
    if over:
        again_results, again = await remote.read_batch(over, concurrency=jobs)
        by_hash = {result["hash"]: result for result in again_results}
        results = [by_hash.get(result["hash"], result) for result in results]
        read.update(again)
    return results, {
        content_hash: listed for content_hash, listed in read.items() if listed is not None
    }


class _Listed(NamedTuple):
    """A row read up to its directories' listings (``_listed_row``)."""

    entry: run_history.RunCacheEntry
    named: set[str]  # each object it names that is known without its directories' listings
    records: list[types.DirHash]  # each directory whose files its listing names
    lacking: list[str]  # each of those listings the cache lacks, all on the remote, sorted


async def _listed_row(
    remote: protocol.RemoteStorage,
    stage_name: str,
    run_key: str,
    stage_outs: list[types.ArtifactRef],
    cache_dir: pathlib.Path,
    jobs: int,
) -> _Listed | RowMiss:
    """The row of ``stage_name`` at ``run_key`` on ``remote``, which must parse
    (``parse_row``) and name exactly the stage's outputs, ``stage_outs`` (``_read_entry``), with
    each of its directories' listings the cache at ``cache_dir`` (the object root) lacks, once
    the remote itself says it holds every one (``_held``, ``jobs`` requests at once); else the
    miss (``no_row`` when the remote holds no row at the key)."""
    read = await _read_entry(remote, stage_name, run_key, stage_outs)
    if isinstance(read, RowMiss):
        return read
    entry, named, records = read
    lacking = await _held(remote, sorted({record["hash"] for record in records}), cache_dir, jobs)
    if isinstance(lacking, RowMiss):
        return lacking
    return _Listed(entry, named, records, lacking)


async def _checked_files(  # noqa: PLR0913 - the row so far, the stores, and its listings read
    remote: protocol.RemoteStorage,
    run_key: str,
    listed: _Listed,
    cache_dir: pathlib.Path,
    jobs: int,
    *,
    held: Mapping[str, ListingRead],
    listings: dict[str, listing.DirListing] | None,
) -> tuple[RowHit, list[str]] | RowMiss:
    """``listed``, the row at ``run_key`` (its 64-hex run key) read up to its listings, checked
    for a restore into the cache at ``cache_dir`` (the object root) with every object it names.

    Each directory's listing is checked against its record first, as a directory's members are
    known only from it: as ``held`` (listings read into memory, by hash) gives it where it holds
    it, each one put in ``listings`` by its hash when that is given; else from the cache
    (``_members``). Then the remote must hold every other object the row names that the cache
    lacks (``_held``, ``jobs`` requests at once). Returns the hit and the non-listing objects the
    cache lacked that the remote confirmed, or the miss that names why the row restores
    nothing."""
    named = listed.named
    for record in listed.records:
        read = held.get(record["hash"])
        members = (
            _members(record, cache_dir)
            if read is None
            else _row_members(record, read.members(record))
        )
        if isinstance(members, RowMiss):
            return members
        if read is not None and listings is not None:
            listings[record["hash"]] = members
        named.update(member["hash"] for member in members["files"])
    listing_hashes = {record["hash"] for record in listed.records}
    lacking = await _held(remote, sorted(named.difference(listing_hashes)), cache_dir, jobs)
    if isinstance(lacking, RowMiss):
        return lacking
    return RowHit(run_key, listed.entry, sorted(named)), lacking


def _by_hash(
    records: Iterable[types.DirHash], hashes: Iterable[str]
) -> dict[str, list[types.DirHash]]:
    """Each of ``hashes`` with the records of ``records`` at it."""
    wanted = dict[str, list[types.DirHash]]((content_hash, []) for content_hash in hashes)
    for record in records:
        if record["hash"] in wanted:
            wanted[record["hash"]].append(record)
    return wanted


async def _read_row_listings(
    remote: protocol.RemoteStorage,
    listed: _Listed,
    cache_dir: pathlib.Path,
    jobs: int,
    *,
    foresee: bool,
) -> tuple[dict[str, ListingRead], list[str], RowMiss | None]:
    """Read into memory (``read_listings``) each listing of ``listed`` that the run's read
    downloads into the cache at ``cache_dir`` (the object root, ``_download``): each one read
    that such a download leaves in the cache, by hash; each one such a download lands, in its
    order; and the miss that download meets (``_transfer_miss``, ``request_miss``), or None.

    With ``foresee``, a prediction of that download, a listing whose staging in the cache meets a
    problem (``cache.staging_problem``) is not read, and fails as the download of it fails; and
    one at whose path in the cache an entry stands is read, and not held, as the download keeps
    that entry."""
    problems = dict[str, OSError]()
    if foresee:
        for content_hash in listed.lacking:
            problem = cache.staging_problem(cache.get_cache_path(cache_dir, content_hash))
            if problem is not None:
                problems[content_hash] = problem
    wanted = _by_hash(
        listed.records,
        [content_hash for content_hash in listed.lacking if content_hash not in problems],
    )
    try:
        results, read = await read_listings(
            remote, wanted, dict.fromkeys(wanted, listing.RUN_CACHE_ROW_RECORDS), jobs
        )
    except exceptions.RemoteError as e:
        return {}, [], request_miss(e)
    by_hash = {result["hash"]: result for result in results}
    miss = _transfer_miss(
        [
            types.TransferResult(
                hash=content_hash,
                success=False,
                error=exceptions.describe_error(problems[content_hash]),
            )
            if content_hash in problems
            else by_hash[content_hash]
            for content_hash in listed.lacking
        ]
    )
    landed = [
        content_hash
        for content_hash in listed.lacking
        if content_hash not in problems and by_hash[content_hash]["success"]
    ]
    held = {
        content_hash: listed_read
        for content_hash, listed_read in read.items()
        if not (foresee and os.path.lexists(cache.get_cache_path(cache_dir, content_hash)))
    }
    return held, landed, miss


def _decoded_rest(held: Mapping[str, ListingRead], listings: dict[str, listing.DirListing]) -> None:
    """Put in ``listings`` each listing of ``held`` (read into memory, by hash) that it lacks and
    whose bytes decode: those a row's check refused for its record or did not reach, which the
    run's read leaves in the cache all the same."""
    for content_hash, listed_read in held.items():
        if content_hash not in listings and listed_read.decoded is not None:
            listings[content_hash] = listed_read.decoded


async def fetch_row(
    remote: protocol.RemoteStorage,
    stage_name: str,
    run_key: str,
    stage_outs: list[types.ArtifactRef],
    cache_dir: pathlib.Path,
    *,
    stop: threading.Event | None = None,
) -> tuple[RowHit | RowMiss, list[str]]:
    """Read the row of ``stage_name`` at ``run_key`` (its 64-hex run key) on ``remote``, and bring
    into the cache at ``cache_dir`` (the object root) every object it names, so the stage, whose
    outputs are ``stage_outs``, can be restored from it.

    The row is read and checked as ``lookup_row`` checks it (``_listed_row``,
    ``_checked_files``), each directory's listing the cache lacks downloaded into the cache before
    its check; then the exact list of other objects that checked read confirmed on the remote is
    downloaded (``_download``). Each batch sends the backends' default number of requests at once
    (``batch.DEFAULT_CONCURRENCY``). Returns the hit, or the miss that names why the row restores
    nothing (``no_row`` when the remote holds no row at the key), and each object downloaded into
    the cache, in order, the listings first, a miss's too. Once ``stop`` is set, the read's
    requests are cancelled and it raises ``exceptions.RunStopped``: a row read can wait out a
    remote's timeouts and retries.
    """
    fetching = _fetch_row(remote, stage_name, run_key, stage_outs, cache_dir)
    if stop is None:
        return await fetching
    return await _until_stopped(fetching, stop)


async def _until_stopped[T](work: Coroutine[object, object, T], stop: threading.Event) -> T:
    """What ``work`` returns, or ``exceptions.RunStopped`` once ``stop`` is set, ``work``
    cancelled and ended first."""
    task = asyncio.ensure_future(work)
    while not stop.is_set():
        done, _ = await asyncio.wait({task}, timeout=_STOP_POLL_SECONDS)
        if done:
            return task.result()
    task.cancel()
    await asyncio.wait({task})
    raise exceptions.RunStopped("stopped while reading a run-cache row from the remote")


async def _fetch_row(
    remote: protocol.RemoteStorage,
    stage_name: str,
    run_key: str,
    stage_outs: list[types.ArtifactRef],
    cache_dir: pathlib.Path,
) -> tuple[RowHit | RowMiss, list[str]]:
    """``fetch_row``'s read, which nothing stops."""
    downloaded = list[str]()
    jobs = batch.DEFAULT_CONCURRENCY
    listed = await _listed_row(remote, stage_name, run_key, stage_outs, cache_dir, jobs)
    if isinstance(listed, RowMiss):
        return listed, downloaded
    miss = await _download(remote, listed.lacking, cache_dir, downloaded, jobs)
    if miss is not None:
        return miss, downloaded
    checked = await _checked_files(
        remote, run_key, listed, cache_dir, jobs, held=dict[str, ListingRead](), listings=None
    )
    if isinstance(checked, RowMiss):
        return checked, downloaded
    hit, to_download = checked
    miss = await _download(remote, to_download, cache_dir, downloaded, jobs)
    return (hit if miss is None else miss), downloaded


async def lookup_row(
    remote: protocol.RemoteStorage,
    stage_name: str,
    run_key: str,
    stage_outs: list[types.ArtifactRef],
    cache_dir: pathlib.Path,
    *,
    jobs: int = batch.DEFAULT_CONCURRENCY,
    listings: dict[str, listing.DirListing] | None = None,
    foresee: bool = False,
    downloaded: list[str] | None = None,
) -> RowHit | RowMiss:
    """Whether the row of ``stage_name`` at ``run_key`` on ``remote`` could restore the stage: the
    row read and checked as ``fetch_row`` reads it (``_listed_row``, ``_checked_files``, ``jobs``
    requests at once: a pull's limit, else the backends' default), writing nothing to disk.

    Each directory's listing the cache at ``cache_dir`` (the object root) lacks is read from the
    remote into memory (``_read_row_listings``) and checked as the run checks it in the cache; no
    other object is fetched. ``listings`` gets, by hash, each listing so read that the run's read
    leaves in the cache and whose bytes decode, also where the row misses after they came. With
    ``foresee``, a prediction of the run's read, each download that read makes into the cache is
    foreseen, the listings' and then the other objects', and what staging an object there meets
    is the miss, as ``fetch_row`` names it (``_staged``). ``downloaded`` gets each object the
    run's read downloads into the cache, in ``fetch_row``'s order, a miss's too: each listing
    read, then, where the row is a hit, each other object it lacks, with ``foresee`` each one
    whose staging meets no problem. Returns the hit, or the miss, as ``fetch_row`` does."""
    listed = await _listed_row(remote, stage_name, run_key, stage_outs, cache_dir, jobs)
    if isinstance(listed, RowMiss):
        return listed
    held, landed, miss = await _read_row_listings(remote, listed, cache_dir, jobs, foresee=foresee)
    if downloaded is not None:
        downloaded.extend(landed)
    checked = (
        miss
        if miss is not None
        else await _checked_files(
            remote, run_key, listed, cache_dir, jobs, held=held, listings=listings
        )
    )
    if listings is not None:
        _decoded_rest(held, listings)
    if isinstance(checked, RowMiss):
        return checked
    hit, to_download = checked
    staged, miss = _staged(to_download, cache_dir) if foresee else (to_download, None)
    if downloaded is not None:
        downloaded.extend(staged)
    return hit if miss is None else miss


async def fetch_hit(
    remote: protocol.RemoteStorage, hit: RowHit, cache_dir: pathlib.Path, *, jobs: int
) -> tuple[RowMiss | None, list[str]]:
    """Download into the cache at ``cache_dir`` (the object root) each object ``hit`` names that
    the cache lacks (``uncached``), ``jobs`` at once, each checked against its hash
    (``_download``), without reading the row again. A pull scans the cache again, so it can also
    fetch and check an object that was local during the walk and whose remote existence was not
    checked then. Returns None when the cache then holds every object, else the miss; and each
    object downloaded, in order, a miss's too."""
    downloaded = list[str]()
    miss = await _download(remote, uncached(cache_dir, hit.objects), cache_dir, downloaded, jobs)
    return miss, downloaded


def describe_miss(stage_name: str, remote: RemoteRef, run_key: str, miss: RowMiss) -> str:
    """The one line that names ``miss`` of the row of ``stage_name`` at ``run_key`` on
    ``remote``, its URL's credentials redacted: the row and the cause, and that the stage runs;
    for an unreachable remote, the remote, and that no more rows are read from it this run."""
    url = display.redact_url_credentials(remote.url)
    if miss.kind == "unreachable":
        return (
            f"Remote '{remote.name}' ({url}) cannot be reached: {miss.detail}. Pivot reads no "
            + "more run-cache rows from it in this run; each stage runs."
        )
    return (
        f"Stage '{stage_name}': remote run cache miss at {row_url(remote.url, stage_name, run_key)}: "
        + f"{miss.detail}. The stage runs."
    )


# =============================================================================
# Pushing a stage's row
# =============================================================================

# A push writes its row over another writer's at most this many times
_WRITE_ATTEMPTS = 3
# Why a stage has no row to push
_NO_LOCAL_ROW = "the local run cache holds no row at its lock's run key"
_METRIC_OUTPUT = "the stage has a metric output, and no restore reads the row of such a stage"
_OTHER_OUTPUTS = "the local row at the lock's run key names other outputs than the lock"
_NO_EXECUTABLE_BITS = (
    "the lock records no executable bits (an older Pivot wrote it), so the stage runs again "
    + "before it has a row to push"
)
_OTHER_READS = "the local row at the lock's run key names other reads than the lock"
# The command that deletes an object, per backend
_DELETE_COMMANDS = {
    remote_config.RemoteScheme.S3: "aws s3 rm",
    remote_config.RemoteScheme.GS: "gcloud storage rm",
}


class RowPush(NamedTuple):
    """What a push of one stage's row did: its outcome, how many objects it uploaded, and the
    cause of an ``unreadable``, ``no_row`` or ``failed`` outcome (empty for any other).

    ``created``: no row was at the key, and this one was written once the remote held every
    object it names. ``already``: a row was there whose objects the remote all holds, and none
    of them was sent. ``repaired``: a row was there, objects it names that the remote had lost
    were sent again, and that row was kept. ``replaced``: a row was there that names an object no
    one can send again, and this push's row replaced it. ``unreadable``: a row was there that no
    restore reads (this pivot cannot read it, so its objects cannot be known, or it names other
    outputs than the stage declares); it was left. ``no_row``: the stage's objects were pushed,
    and it has no row to push. ``not_committed``: a ``--no-commit`` run ran or restored the
    stage, so nothing of it was committed and nothing was pushed. ``failed``: the push could not
    read the stage's records or the row at its key, check the objects that row names, send an
    object or write the row. A push's dry run (``preview_stage``) gives the ``failed`` or
    ``unreadable`` push the push would give, with no object sent."""

    outcome: Literal[
        "created",
        "already",
        "repaired",
        "replaced",
        "unreadable",
        "no_row",
        "not_committed",
        "failed",
    ]
    objects_sent: int
    detail: str


class StageRow(NamedTuple):
    """What a push of one stage sends, read from its lock (``stage_row``): its 64-hex run key,
    rebuilt from the lock (empty when the lock records no hash of a dependency the stage
    declares); its local row at that key, or None when it has none to push, and then why
    (``cause``, empty otherwise); and its objects (``blobs.stage_objects``)."""

    run_key: str
    entry: run_history.RunCacheEntry | None
    objects: list[str]
    cause: str


def _unreadable_lock(path: pathlib.Path) -> str | None:
    """Why this pivot reads the lock at ``path`` as no lock, as ``StageLock.read`` decides it
    (``lock.unread_reason``): it does not parse as YAML, cannot be read, was written by a newer
    pivot, or is not a lock this pivot reads. None when there is no lock at ``path``."""
    try:
        with open(path) as f, gc_guard.pause_gc():
            document: object = yaml.load(f, Loader=yaml_config.Loader)  # noqa: S506 - a safe loader
    except (FileNotFoundError, NotADirectoryError):
        return None
    except (yaml.YAMLError, UnicodeDecodeError) as e:
        return safe_detail(
            f"the lock {path} does not parse as YAML: {yaml_config.parse_problem(e)}"
        )
    except RecursionError:
        return safe_detail(f"the lock {path} does not parse as YAML: YAML is nested too deep")
    except OSError as e:
        return safe_detail(f"the lock {path} cannot be read: {exceptions.describe_error(e)}")
    reason = lock.unread_reason(document)
    if reason is None:
        # A lock this pivot reads: it was rewritten after the read found none
        return safe_detail(f"the lock {path} changed while this push read it")
    return safe_detail(f"the lock {path} {reason}")


def stage_row(
    stage_name: str,
    deps: Iterable[types.ArtifactRef],
    outs: list[types.ArtifactRef],
    state_dir: pathlib.Path,
    cache_dir: pathlib.Path,
    *,
    unstored: blobs.Unstored | None = None,
) -> StageRow | RowPush | None:
    """What a push of ``stage_name`` sends, as its lock in ``state_dir`` (the stage's state
    directory) records it: its run key, rebuilt from the lock's code manifest, params and
    dependency hashes with the stage's declared ``deps`` and ``outs`` (the key the worker computed
    in the run that wrote the lock); its objects (``blobs.stage_objects``, at ``cache_dir``, the
    object root; ``unstored`` as there); and its local row at that key. A stage with a metric
    output has no row to push: no restore reads one. Nor has a stage whose lock records a single
    file with no executable bit (``skip.records_no_executable_bits``): its next run runs it. Nor
    has a stage whose local row at that key names outputs (each by its hash and executable bit)
    or reads other than its lock's: the push confirms the lock's objects alone, so that row would
    name objects the remote may lack, or restore an output with another bit than the lock's.

    None when the stage has no lock: nothing of it is pushed. A ``failed`` push, naming what and
    why, when its lock, a directory listing it records or its local row cannot be read."""
    stage_lock = lock.StageLock(stage_name, lock.get_stages_dir(state_dir))
    lock_data = stage_lock.read(cache_dir=cache_dir)
    if lock_data is None:
        why = _unreadable_lock(lock.resolve_stage_lock_path(stage_lock.stages_dir, stage_name))
        return None if why is None else RowPush("failed", 0, why)
    try:
        objects = blobs.stage_objects(lock_data, outs, stage_lock, cache_dir, unstored=unstored)
    except (exceptions.CorruptListingError, exceptions.ListingMissingError) as e:
        return RowPush("failed", 0, safe_detail(exceptions.describe_error(e)))
    declared = list(deps)
    unrecorded = sorted(
        types.identity_key(ref.identity)
        for ref in declared
        if ref.identity not in lock_data["dep_hashes"]
    )
    if unrecorded:
        why = f"its lock records no hash of the dependency {', '.join(unrecorded)}"
        return StageRow("", None, objects, safe_detail(why))
    try:
        with gc_guard.pause_gc():
            run_key = run_history.stage_run_key(
                lock_data["code_manifest"],
                lock_data["params"],
                declared,
                lock_data["dep_hashes"],
                outs,
            )
    except RecursionError:
        lock_path = lock.resolve_stage_lock_path(stage_lock.stages_dir, stage_name)
        return RowPush(
            "failed",
            0,
            safe_detail(
                f"the lock {lock_path} for stage '{stage_name}' "
                + "has parameters nested too deep to hash"
            ),
        )
    if not run_history.run_cache_restores(outs):
        return StageRow(run_key, None, objects, _METRIC_OUTPUT)
    if skip.records_no_executable_bits(lock_data):
        return StageRow(run_key, None, objects, _NO_EXECUTABLE_BITS)
    input_hash = run_history.local_run_cache_key(run_key)
    with state.open_readonly(state_dir, create=False) as db:
        try:
            entry = None if db is None else db.lookup_run_cache(stage_name, input_hash)
        except ValueError as e:  # JSONDecodeError and UnicodeDecodeError among them
            why = f"the local run-cache row {stage_name}:{input_hash} cannot be read: {e}"
            return RowPush("failed", 0, safe_detail(why))
    if entry is None:
        return StageRow(run_key, None, objects, _NO_LOCAL_ROW)
    recorded = {
        types.identity_key(identity): types.hash_and_bit(hash_info)
        for identity, hash_info in lock_data["output_hashes"].items()
    }
    held = {output["path"]: types.entry_hash_and_bit(output) for output in entry["output_hashes"]}
    if held != recorded:
        return StageRow(run_key, None, objects, _OTHER_OUTPUTS)
    entry_reads = entry["reads"] if "reads" in entry else []
    if set(entry_reads) != set(lock_data["reads"] if "reads" in lock_data else []):
        return StageRow(run_key, None, objects, _OTHER_READS)
    return StageRow(run_key, entry, objects, "")


def row_url(url: str, stage_name: str, run_key: str) -> str:
    """The row of ``stage_name`` at ``run_key`` on the remote at ``url``, as a message names it:
    its object key (``keys.run_cache_key``) under the URL, its credentials redacted."""
    return keys.run_cache_key(f"{display.redact_url_credentials(url)}/", stage_name, run_key)


async def _lacking(
    remote: protocol.RemoteStorage, hashes: list[str], jobs: int, whose: str
) -> list[str] | str:
    """Which of ``hashes`` the remote itself says it lacks (``batch.absent``), or why it could
    not say; ``whose`` names the objects."""
    absent = await batch.absent(remote, hashes, jobs)
    if isinstance(absent, exceptions.RemoteError):
        why = exceptions.describe_error(absent)
        return safe_detail(f"the remote could not say which of {whose} it holds: {why}")
    return absent


def _in_cache(
    cache_dir: pathlib.Path, hashes: list[str]
) -> tuple[list[tuple[pathlib.Path, str]], list[str]]:
    """Each of ``hashes`` the cache at ``cache_dir`` holds, as the (cache file, hash) an upload
    sends, and each one it lacks, in their order (``_cached``)."""
    uploads = list[tuple[pathlib.Path, str]]()
    lacking = list[str]()
    for content_hash in hashes:
        path = _cached(cache_dir, content_hash)
        if path is None:
            lacking.append(content_hash)
        else:
            uploads.append((path, content_hash))
    return uploads, lacking


async def _upload(
    remote: protocol.RemoteStorage,
    uploads: list[tuple[pathlib.Path, str]],
    jobs: int,
    sent: set[str],
) -> str | None:
    """Upload each (cache file, hash) of ``uploads``, adding each one sent to ``sent``; why the
    first that failed was not sent, or None."""
    if not uploads:
        return None
    try:
        results = await remote.upload_batch(uploads, concurrency=jobs)
    except exceptions.RemoteError as e:
        return safe_detail(f"the objects could not be uploaded: {exceptions.describe_error(e)}")
    sent.update(result["hash"] for result in results if result["success"])
    failed = [result for result in results if not result["success"]]
    if not failed:
        return None
    first = failed[0]
    error = first["error"] if "error" in first else "the upload failed"
    return safe_detail(f"object {first['hash']} could not be uploaded: {error}")


async def stage_object_uploads(
    remote: protocol.RemoteStorage,
    cache_dir: pathlib.Path,
    hashes: list[str],
    jobs: int,
    *,
    unstored: Collection[str] = (),
) -> list[tuple[pathlib.Path, str]] | str:
    """The uploads that leave the remote holding each of ``hashes`` (a stage's objects): the
    (cache file, hash) of each one the remote itself says it lacks (``_lacking``, ``jobs``
    requests at once, never the ``remote:`` index) and the cache at ``cache_dir`` (the object
    root) holds; or why they cannot all be sent: the remote could not say, or one is in neither.
    A hash of ``unstored``, a directory listing a dry run leaves out of the cache that the push
    stores there from its committed file first (``blobs.stage_objects``), counts as the cache's
    and gives no upload. A row push sends these uploads (``push_row``), and its dry run
    (``preview_stage``) names the same cause."""
    lacking = await _lacking(remote, hashes, jobs, "the stage's objects")
    if isinstance(lacking, str):
        return lacking
    uploads, absent = _in_cache(
        cache_dir, [content_hash for content_hash in lacking if content_hash not in unstored]
    )
    if absent:
        noun, verb = ("object", "is") if len(absent) == 1 else ("objects", "are")
        return f"{noun} {_named(absent)} {verb} in neither the local cache nor the remote"
    return uploads


async def _send_stage_objects(
    remote: protocol.RemoteStorage,
    cache_dir: pathlib.Path,
    hashes: list[str],
    jobs: int,
    sent: set[str],
) -> str | None:
    """Send from the cache each of ``hashes`` (a stage's objects) the remote lacks: None once
    the remote holds them all, else why not (``stage_object_uploads``). Nothing is sent when one
    is in neither."""
    uploads = await stage_object_uploads(remote, cache_dir, hashes, jobs)
    if isinstance(uploads, str):
        return uploads
    return await _upload(remote, uploads, jobs, sent)


class _Repair(NamedTuple):
    """What a push does about another writer's row whose objects can be known (``_repair``):
    every object the row names that can be known; the (cache file, hash) of each one the remote
    lacks and the cache holds, which the push sends again; and each one no one can send again
    (the remote lacks it, and the cache neither holds it nor gets it from a committed listing;
    for a directory listing, its files are then unknown)."""

    named: set[str]
    uploads: list[tuple[pathlib.Path, str]]
    lost: list[str]


async def _fetch_repair_listings(  # noqa: PLR0913 - the listings, their records, and the stores
    remote: protocol.RemoteStorage,
    hashes: list[str],
    records: list[types.DirHash],
    cache_dir: pathlib.Path,
    jobs: int,
    *,
    download: bool,
) -> dict[str, ListingRead] | str:
    """Bring the listings ``hashes`` from the remote for a repair, ``jobs`` at once, each checked
    against its hash: with ``download`` (a push), downloaded into the cache at ``cache_dir`` (the
    object root), none held; else (its dry run) read into memory and checked against the records
    of ``records`` at its hash (``read_listings``), each one held by its hash. Returns what is
    held, or names the first failure in batch order."""
    if not hashes:
        return dict[str, ListingRead]()
    held = dict[str, ListingRead]()
    try:
        if download:
            results = await _download_batch(remote, hashes, cache_dir, jobs)
        else:
            results, held = await read_listings(
                remote,
                _by_hash(records, hashes),
                dict.fromkeys(hashes, listing.RUN_CACHE_ROW_RECORDS),
                jobs,
            )
    except exceptions.RemoteError as e:
        why = exceptions.describe_error(e)
        return safe_detail(f"the row's directory listings could not be downloaded: {why}")
    for result in results:
        if not result["success"]:
            error = result["error"] if "error" in result else "the download failed"
            return safe_detail(f"listing {result['hash']} could not be downloaded: {error}")
    return held


async def _repair(  # noqa: PLR0913 - the row's objects, the stores, and what the push confirmed
    remote: protocol.RemoteStorage,
    cache_dir: pathlib.Path,
    named: set[str],
    listings: list[types.DirHash],
    jobs: int,
    confirmed: set[str],
    *,
    download: bool,
    local: Mapping[str, bytes],
) -> _Repair | str:
    """What a push sends again of another writer's row, sending nothing itself: each object the
    row names that the remote lacks and the cache holds, of ``named`` and the files of each
    directory of ``listings``, as ``_named_objects`` reads them from the row. The remote is not
    asked again for an object of ``confirmed``, which this push found it holds or sends it.

    A listing of ``local`` (by hash, its bytes) is one the push stores in the cache from its
    committed file before its row step, which its dry run leaves out of the cache
    (``blobs.blob_hashes``): it counts as the cache's and is never asked of the remote. A
    directory's files are read from its listing in the cache or ``local``, else from the
    remote's (``_fetch_repair_listings``, with hash verification): with ``download`` (a push)
    downloaded into the cache, else (its dry run) read into memory, writing nothing. Each listing
    is checked against the row's record of its directory as a restore checks it (``_members``,
    ``_parsed``), one of ``confirmed`` too. A push passes nothing in ``local``; its dry run the
    listings it left out. Returns what to send and what remains lost, or why the check failed."""
    recorded = sorted({record["hash"] for record in listings})
    remote_listings = uncached(
        cache_dir, [content_hash for content_hash in recorded if content_hash not in local]
    )
    lost = await _lacking(
        remote,
        [content_hash for content_hash in remote_listings if content_hash not in confirmed],
        jobs,
        "the row's objects",
    )
    if isinstance(lost, str):
        return lost
    fetched = await _fetch_repair_listings(
        remote,
        [content_hash for content_hash in remote_listings if content_hash not in lost],
        listings,
        cache_dir,
        jobs,
        download=download,
    )
    if isinstance(fetched, str):
        return fetched
    for record in listings:
        if record["hash"] in lost:
            continue
        read, data = fetched.get(record["hash"]), local.get(record["hash"])
        if read is not None:
            members = _row_members(record, read.members(record))
        elif data is not None:
            members = _row_members(record, _parsed(record, data, listing.RUN_CACHE_ROW_RECORDS))
        else:
            members = _members(record, cache_dir)
        if isinstance(members, RowMiss):
            return members.detail
        named.update(member["hash"] for member in members["files"])
    lacking = await _lacking(
        remote, sorted(named.difference(lost, confirmed)), jobs, "the row's objects"
    )
    if isinstance(lacking, str):
        return lacking
    uploads, gone = _in_cache(
        cache_dir, [content_hash for content_hash in lacking if content_hash not in local]
    )
    lost.extend(gone)
    return _Repair(named, uploads, lost)


def _left_unreadable(remote: protocol.RemoteStorage, url: str, sent: int, why: str) -> RowPush:
    """The ``unreadable`` push of a row already at ``url`` that no restore reads (``why``, the
    detail of an ``unreadable`` or an ``other_outputs`` miss), which the push leaves, naming the
    command that deletes it; ``sent`` objects were sent."""
    scheme, _, _ = remote_config.validate_remote_url(remote.url)
    return RowPush(
        "unreadable",
        sent,
        f"{why} at {url}, so this push leaves it; delete it with "
        + f"'{_DELETE_COMMANDS[scheme]} {url}' and push again",
    )


def _unread_row(
    remote: protocol.RemoteStorage, url: str, sent: int, error: exceptions.RemoteError
) -> RowPush:
    """The push of the row at ``url`` whose read failed with ``error``, ``sent`` objects sent: a
    row over the size a row may hold (``keys.MAX_ROW_BYTES``) is left (``_left_unreadable``);
    any other failure fails the push, naming the row and why."""
    if isinstance(error, exceptions.RemoteRowTooLargeError):
        return _left_unreadable(remote, url, sent, request_miss(error).detail)
    why = exceptions.describe_error(error)
    return RowPush("failed", sent, safe_detail(f"the row {url} could not be read: {why}"))


async def _existing_row(  # noqa: PLR0913 - both rows, the stores, and what the push confirmed
    remote: protocol.RemoteStorage,
    cache_dir: pathlib.Path,
    url: str,
    existing: bytes,
    body: bytes,
    declared: list[str],
    confirmed: set[str],
    jobs: int,
    sent: int,
    *,
    download: bool,
    local: Mapping[str, bytes],
) -> RowPush | _Repair | None:
    """What a push of the row ``body``, which names the outputs ``declared``, does about the row
    ``existing`` already at ``url``: the one rule a push (``push_row``) and its dry run
    (``preview_stage``) follow, ``sent`` objects sent so far.

    None when ``existing`` is ``body``: the push keeps it. Other bytes are read as a restore
    reads them (``_row_entry``): a row no restore reads (it does not parse, it names other
    outputs than the stage declares, or its objects cannot be named) is left (``unreadable``),
    naming the command that deletes it. Any other has its objects checked (``_repair``, with
    ``confirmed``, ``download`` and ``local`` as there): what the push sends again and what
    remains lost, which the push replaces, or the ``failed`` push that names why the check
    failed."""
    if existing == body:
        return None
    read = _row_entry(existing, declared)
    if isinstance(read, RowMiss):
        return _left_unreadable(remote, url, sent, read.detail)
    _, named, listings = read
    repair = await _repair(
        remote,
        cache_dir,
        named,
        listings,
        jobs,
        confirmed,
        download=download,
        local=local,
    )
    if isinstance(repair, str):
        return RowPush("failed", sent, repair)
    return repair


async def push_row(
    remote: protocol.RemoteStorage,
    cache_dir: pathlib.Path,
    stage_name: str,
    run_key: str,
    entry: run_history.RunCacheEntry | None,
    objects: list[str],
    *,
    jobs: int,
) -> RowPush:
    """Push the row of ``stage_name`` at ``run_key`` (its 64-hex run key) to ``remote``: first each
    of ``objects`` (``blobs.stage_objects``), confirmed by the remote itself (``bulk_exists``,
    never the ``remote:`` index) and uploaded from the cache at ``cache_dir`` (the object root)
    when it lacks one; then, once the remote holds them all, ``entry`` as a create-only row (None:
    the stage has no row, ``no_row``, and ``run_key`` is not read). ``jobs`` bounds the requests
    at once.

    A row already at the key is read with its version, then decided as ``_existing_row`` decides
    it, against the outputs ``entry`` names, which are the stage's (``stage_row`` builds it from
    the lock). The same bytes are ``already`` there (``repaired`` when this push sent objects
    they name). A row no restore reads is left (``unreadable``), naming the command that deletes
    it. Any other has each object it names confirmed, but for those of ``objects``, just
    confirmed, and each one the remote lacks and the cache holds sent again (``repaired``, or
    ``already`` when none of theirs was sent); each directory listing it names that the cache
    lacks is downloaded into the cache. A row that still names an object no one can send again
    is replaced by this one at the version read (``replaced``), and a replace that finds it
    rewritten reads it again; one deleted since is created again. A row rewritten before each of
    ``_WRITE_ATTEMPTS`` writes, a request the remote fails, or an object in neither the cache nor
    the remote fails the push (``failed``), naming the row or the object and why."""
    sent = set[str]()
    confirmed = set(objects)
    failure = await _send_stage_objects(remote, cache_dir, sorted(confirmed), jobs, sent)
    if failure is not None:
        return RowPush("failed", len(sent), failure)
    if entry is None:
        # A stage with no row may have no run key either (``stage_row``): no URL is built for it
        return RowPush("no_row", len(sent), "")
    url = row_url(remote.url, stage_name, run_key)
    body = run_history.serialize_to_bytes(entry)
    declared = [output["path"] for output in entry["output_hashes"]]
    try:
        if await remote.put_run_cache_entry(stage_name, run_key, body):
            return RowPush("created", len(sent), "")
    except exceptions.RemoteError as e:
        why = exceptions.describe_error(e)
        return RowPush(
            "failed", len(sent), safe_detail(f"the row {url} could not be written: {why}")
        )
    attempts = 0
    while True:
        try:
            row = await remote.get_run_cache_entry(stage_name, run_key)
        except exceptions.RemoteError as e:
            return _unread_row(remote, url, len(sent), e)
        if row is not None:
            decided = await _existing_row(
                remote,
                cache_dir,
                url,
                row.body,
                body,
                declared,
                confirmed,
                jobs,
                len(sent),
                download=True,
                local=dict[str, bytes](),
            )
            if isinstance(decided, RowPush):
                return decided
            if decided is None:
                return RowPush("repaired" if sent else "already", len(sent), "")
            failure = await _upload(remote, decided.uploads, jobs, sent)
            if failure is not None:
                return RowPush("failed", len(sent), failure)
            if not decided.lost:
                outcome = "repaired" if decided.named & sent else "already"
                return RowPush(outcome, len(sent), "")
        attempts += 1
        try:
            if row is None:
                # Deleted since the create found it there: create it again
                written = await remote.put_run_cache_entry(stage_name, run_key, body)
            else:
                written = await remote.replace_run_cache_entry(
                    stage_name, run_key, body, row.version
                )
        except exceptions.RemoteError as e:
            why = exceptions.describe_error(e)
            return RowPush(
                "failed", len(sent), safe_detail(f"the row {url} could not be written: {why}")
            )
        if written:
            return RowPush("created" if row is None else "replaced", len(sent), "")
        if attempts == _WRITE_ATTEMPTS:
            return RowPush(
                "failed",
                len(sent),
                f"the row {url} was rewritten by another writer before each of "
                + f"{_WRITE_ATTEMPTS} attempts to write it",
            )


async def push_stage(
    remote: protocol.RemoteStorage,
    cache_dir: pathlib.Path,
    stage_name: str,
    row: StageRow | RowPush,
    *,
    jobs: int,
) -> RowPush:
    """Push ``stage_name``'s objects and row as ``stage_row`` read them (``push_row``), a stage
    with no row naming why (``StageRow.cause``); a ``failed`` push ``stage_row`` returned (its
    records cannot be read) is returned as it is, nothing sent. `pivot push --remote-run-cache`
    and `pivot repro --push` both push a stage through this, as many at once and each with the
    ``jobs`` that ``push_slots`` gives them."""
    if isinstance(row, RowPush):
        return row
    pushed = await push_row(
        remote, cache_dir, stage_name, row.run_key, row.entry, row.objects, jobs=jobs
    )
    return pushed._replace(detail=row.cause) if pushed.outcome == "no_row" else pushed


async def preview_stage(
    remote: protocol.RemoteStorage,
    cache_dir: pathlib.Path,
    stage_name: str,
    row: StageRow | RowPush,
    *,
    jobs: int,
    unstored: Mapping[str, bytes],
) -> RowPush | None:
    """What ``push_stage`` of ``stage_name``'s objects and row as ``stage_row`` read them would
    name, for `pivot push --remote-run-cache --dry-run`: its ``failed`` or ``unreadable`` push,
    with the detail the push gives, or None when it would name neither (it would create, keep,
    repair or replace the row, or the stage has no row to push). It sends only reads, ``jobs``
    at once, and writes nothing in the cache at ``cache_dir`` (the object root) or on the remote.

    A ``failed`` push ``stage_row`` returned is returned as it is. The stage's objects are asked
    of the remote and the cache as the push sends them (``stage_object_uploads``; ``unstored``
    holds the bytes, by hash, of each listing the push stores in the cache from its committed
    file first), and the push fails when one cannot be sent. Then, for a stage with a row to
    push, the row at its key is read, its bytes alone (``get_run_cache_body``): a failed read is
    named as the push names it (``_unread_row``); no row there is one the push creates; a row
    there is decided as the push decides it (``_existing_row``), each directory listing it names
    that the cache lacks taken from ``unstored`` or read from the remote into memory, writing
    nothing to disk. It predicts no failure of a later upload or write, and no row another writer
    writes in the meantime."""
    if isinstance(row, RowPush):
        return row
    uploads = await stage_object_uploads(remote, cache_dir, row.objects, jobs, unstored=unstored)
    if isinstance(uploads, str):
        return RowPush("failed", 0, uploads)
    if row.entry is None:
        # A stage with no row may have no run key either (``stage_row``): no URL is built for it
        return None
    url = row_url(remote.url, stage_name, row.run_key)
    try:
        existing = await remote.get_run_cache_body(stage_name, row.run_key)
    except exceptions.RemoteError as e:
        return _unread_row(remote, url, 0, e)
    if existing is None:
        return None
    decided = await _existing_row(
        remote,
        cache_dir,
        url,
        existing,
        run_history.serialize_to_bytes(row.entry),
        [output["path"] for output in row.entry["output_hashes"]],
        set(row.objects),
        jobs,
        0,
        download=False,
        local=unstored,
    )
    return decided if isinstance(decided, RowPush) else None


class PushSlots(NamedTuple):
    """How the pushes of many stages share ``remote.jobs`` requests at once (``push_slots``)."""

    stages: int  # the stages pushed at once
    jobs: int  # the requests at once of each (``push_stage``'s ``jobs``)


def push_slots(jobs: int) -> PushSlots:
    """How the pushes of many stages share ``jobs`` (``remote.jobs``, at least 1) requests at
    once: ``isqrt(jobs)`` stages at once, each with as many requests at once as its share allows,
    so the requests at once never exceed ``jobs`` and fall short of it by less than its square
    root. A stage of few objects and a stage of many both push at a fair speed."""
    stages = math.isqrt(jobs)
    return PushSlots(stages, jobs // stages)
