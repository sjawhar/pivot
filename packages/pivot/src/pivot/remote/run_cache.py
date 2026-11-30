"""Run-cache rows on a remote: the rows a remote holds beside its cache objects, one per stage and
64-hex run key, at ``keys.run_cache_key``.

``RemoteRef`` names the remote a command reads run-cache rows from or sends them to.
``fetch_row`` reads a stage's row and brings into the local cache every object it names, for the
worker to restore the stage from (``executor.worker``); ``describe_miss`` says why a row could not
restore it.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Literal, NamedTuple, cast

from pivot import display, exceptions, run_history, types
from pivot.storage import cache, listing

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Mapping

    from pivot.remote import protocol

# At most this many objects are named in one miss; the rest are counted
_NAMED_OBJECTS = 10


class RemoteRef(NamedTuple):
    """The remote whose run-cache rows a command reads or sends: its configured name, and its URL
    as its backend normalizes it (``RemoteStorage.url``). ``protocol.open_remote(url)`` opens it
    again, in any process: a tuple of two strings pickles."""

    name: str
    url: str


class RowHit(NamedTuple):
    """A row that can restore its stage: the row as the remote holds it, and every object it
    names (each output, each directory's listing and its members, each object its run read),
    sorted, each of which the remote holds."""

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


def _one_line(text: str) -> str:
    """``text`` on one line, safe to print (``display.safe_message``: control characters escaped,
    URL credentials redacted), without a closing full stop: the message it goes in ends the
    sentence."""
    return display.safe_message(" ".join(text.split())).rstrip(".")


def _unreadable(why: str) -> RowMiss:
    return RowMiss("unreadable", _one_line(f"the row cannot be read: {why}"))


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


def _request_miss(error: exceptions.RemoteError) -> RowMiss:
    """The miss a failed request to the remote is: ``unreachable`` when no connection could be
    made, ``refused`` when the remote refused it (403), ``error`` otherwise."""
    detail = _one_line(exceptions.describe_error(error))
    if isinstance(error, exceptions.RemoteUnreachableError):
        return RowMiss("unreachable", detail)
    if isinstance(error, exceptions.RemoteAccessDeniedError):
        return RowMiss("refused", detail)
    return RowMiss("error", detail)


async def _fetch_objects(
    remote: protocol.RemoteStorage,
    hashes: list[str],
    cache_dir: pathlib.Path,
    downloaded: list[str],
) -> RowMiss | None:
    """Download into the cache at ``cache_dir`` each of ``hashes`` it lacks, once the remote
    itself says it holds every one (``bulk_exists``; the ``remote:`` index is never read), and
    append each one downloaded to ``downloaded``. Each download checks its bytes against the hash
    before it publishes them (``keys.atomic_download``). None when the cache then holds them all;
    else the miss."""
    lacking = [
        content_hash
        for content_hash in hashes
        if cache.resolve_cache_object_path(cache_dir, content_hash, notice=False) is None
    ]
    if not lacking:
        return None
    try:
        held = await remote.bulk_exists(lacking)
    except exceptions.RemoteError as e:
        return _request_miss(e)
    # A hash the answer leaves out counts as absent
    absent = [content_hash for content_hash in lacking if not held.get(content_hash, False)]
    if absent:
        noun = "object" if len(absent) == 1 else "objects"
        return RowMiss(
            "object_missing", f"the remote lacks the {noun} {_named(absent)} that the row names"
        )
    try:
        results = await remote.download_batch(
            [
                (content_hash, cache.get_cache_path(cache_dir, content_hash))
                for content_hash in lacking
            ],
            readonly=True,
        )
    except exceptions.RemoteError as e:
        return _request_miss(e)
    downloaded.extend(result["hash"] for result in results if result["success"])
    failed = [result for result in results if not result["success"]]
    if not failed:
        return None
    # No connection could be made for one of them: the remote is unreachable, whatever the others
    unreachable = [result for result in failed if "connection_failed" in result]
    first = (unreachable or failed)[0]
    error = first["error"] if "error" in first else "the download failed"
    return RowMiss(
        "unreachable" if unreachable else "error",
        _one_line(f"object {first['hash']} could not be downloaded: {error}"),
    )


async def fetch_row(
    remote: protocol.RemoteStorage,
    stage_name: str,
    run_key: str,
    stage_outs: list[types.ArtifactRef],
    cache_dir: pathlib.Path,
) -> tuple[RowHit | RowMiss, list[str]]:
    """Read the row of ``stage_name`` at ``run_key`` (its 64-hex run key) on ``remote``, and bring
    into the cache at ``cache_dir`` (the object root) every object it names, so the stage, whose
    outputs are ``stage_outs``, can be restored from it.

    The row must parse (``parse_row``) and name exactly the stage's outputs. Each directory's
    listing is fetched first, as a directory's members are known only from it (an older pivot's
    directory lists them inline, and has no listing object on the remote), then every other
    object; in each step the remote is asked for every object the cache lacks before any is
    downloaded. Returns the hit, or the miss that names why the row restores nothing (``no_row``
    when the remote holds no row at the key), and each object downloaded into the cache, in
    order, a miss's too.
    """
    downloaded = list[str]()
    try:
        row = await remote.get_run_cache_entry(stage_name, run_key)
    except exceptions.RemoteError as e:
        return _request_miss(e), downloaded
    if row is None:
        return RowMiss("no_row", "the remote holds no row at the stage's run key"), downloaded
    entry = parse_row(row.body)
    if isinstance(entry, RowMiss):
        return entry, downloaded
    declared = sorted(types.identity_key(ref.identity) for ref in stage_outs)
    held = sorted(output["path"] for output in entry["output_hashes"])
    if held != declared:
        return (
            RowMiss(
                "other_outputs",
                _one_line(
                    f"the row names the outputs {', '.join(held) or 'none'}, and the stage "
                    + f"declares {', '.join(declared) or 'none'}"
                ),
            ),
            downloaded,
        )

    named = set[str](entry["reads"] if "reads" in entry else [])
    listings = list[types.DirHash]()
    for output in entry["output_hashes"]:
        raw = cast("Mapping[str, object]", output)
        if "manifest" in raw:
            # An older pivot's directory: its members inline (`worker._run_cache_output_hash`),
            # with no empty directory when it lists none
            inline = listing.from_inline(raw["manifest"], raw.get("empty_dirs", []))
            if inline is None:
                why = f"the inline listing of the directory {output['path']} is malformed"
                return _unreadable(why), downloaded
            named.update(member["hash"] for member in inline["files"])
            continue
        record = run_history.entry_to_output_hash(output)
        if record is None:
            return _unreadable(f"the directory {output['path']} has no size"), downloaded
        named.add(record["hash"])
        if types.is_dir_hash(record):
            listings.append(record)

    listing_hashes = sorted({record["hash"] for record in listings})
    miss = await _fetch_objects(remote, listing_hashes, cache_dir, downloaded)
    if miss is not None:
        return miss, downloaded
    for record in listings:
        try:
            members = listing.read(None, record, cache_dir)
        except (exceptions.CorruptListingError, exceptions.ListingMissingError) as e:
            return (
                RowMiss(
                    "object_corrupt",
                    _one_line(
                        f"the listing {record['hash']} of a directory the row names cannot be "
                        + f"read: {exceptions.describe_error(e)}"
                    ),
                ),
                downloaded,
            )
        named.update(member["hash"] for member in members["files"])
    miss = await _fetch_objects(
        remote, sorted(named.difference(listing_hashes)), cache_dir, downloaded
    )
    if miss is not None:
        return miss, downloaded
    return RowHit(entry, sorted(named)), downloaded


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
        f"Stage '{stage_name}': remote run cache miss at {url}/ac/{stage_name}/{run_key}.json: "
        + f"{miss.detail}. The stage runs."
    )
