from __future__ import annotations

import datetime
import functools
import hashlib
import json
import re
import uuid
from typing import TYPE_CHECKING, Any, Literal, NotRequired, TypedDict, cast

from pivot import gc_guard
from pivot.storage import cache
from pivot.types import (
    ArtifactTag,
    DepEntry,
    DirHash,
    FileHash,
    HashInfo,
    StageStatus,
    ensure_completion_type,
    identity_key,
    is_dir_hash,
    recorded_bit,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

    from pivot.types import ArtifactIdentity, ArtifactRef


class StageRunRecord(TypedDict):
    """Record of a stage execution within a run."""

    input_hash: str | None
    status: Literal[
        StageStatus.RAN,
        StageStatus.CACHED,
        StageStatus.BLOCKED,
        StageStatus.CANCELLED,
        StageStatus.FAILED,
    ]
    reason: str
    duration_ms: int


class RunManifest(TypedDict):
    """Record of a complete pipeline run."""

    run_id: str
    started_at: str  # ISO 8601
    ended_at: str
    targeted_stages: list[str]
    execution_order: list[str]
    stages: dict[str, StageRunRecord]


class RunCacheEntry(TypedDict):
    """Run cache entry for skip detection. ``reads`` lists the objects the run read by hash
    (``pivot.read_by_hash``), sorted, each once, when it read any: a restore writes them into
    the lock it writes, and an entry whose objects are gone restores nothing."""

    run_id: str
    output_hashes: list[OutputHashEntry]
    reads: NotRequired[list[str]]


class OutputHashEntry(TypedDict):
    """Single output hash entry in run cache. A directory carries ``size`` and ``nfiles``; its
    listing is the cache object at its hash. A file carries ``isexec``, its owner execute bit,
    absent in an entry written before Pivot recorded the bit."""

    path: str
    hash: str
    size: NotRequired[int]
    nfiles: NotRequired[int]
    isexec: NotRequired[bool]


# Part of every run-cache key this pivot files under (compute_run_key). An older pivot reads a
# run-cache output that lists no files inline as one file, so it would restore a directory's
# listing in the directory's place; keyed apart, it never finds an entry this pivot wrote.
_DIRECTORY_RECORD = "listing"
# Part of every run-cache key this pivot files under (compute_run_key), beside each file
# dependency's executable bit. An older pivot keyed a run by its file dependencies' bytes alone,
# so its key of a run on a file without the bit is its key of a run on the same bytes with it;
# keyed apart, no entry it filed, local or remote, is ever read.
_FILE_RECORD = "isexec"


def output_hash_to_entry(path: str, oh: HashInfo) -> OutputHashEntry:
    """Convert internal HashInfo to serializable OutputHashEntry. A file whose bit is unknown
    (``isexec`` None) gets no ``isexec``."""
    entry = OutputHashEntry(path=path, hash=oh["hash"])
    if is_dir_hash(oh):
        entry["size"] = oh["size"]
        entry["nfiles"] = oh["nfiles"]
    elif (bit := recorded_bit(oh)) is not None:
        entry["isexec"] = bit
    return entry


def entry_to_output_hash(entry: OutputHashEntry) -> FileHash | DirHash | None:
    """Convert serialized OutputHashEntry back to internal HashInfo; None for an entry an older
    pivot filed for a directory, which lists its files inline (``pivot gc`` alone reads its
    files, ``storage.gc._row_keys``; no restore reads one), and for a directory entry without its
    size, which no pivot writes. A file entry written before Pivot recorded the executable bit
    has ``isexec`` None."""
    if "manifest" in cast("Mapping[str, object]", entry):
        return None
    if "nfiles" in entry:
        if "size" not in entry:
            return None
        return DirHash(hash=entry["hash"], size=entry["size"], nfiles=entry["nfiles"])
    return FileHash(hash=entry["hash"], isexec=entry["isexec"] if "isexec" in entry else None)


# The keys of an output entry an older pivot filed for a directory, listing its files inline
# (``entry_to_output_hash`` returns None for one; ``listing.from_inline`` reads it).
OLDER_DIRECTORY_KEYS = frozenset({"manifest", "empty_dirs"})
# Every key `pivot gc` accepts in a run-cache row and in one of its output entries, written out
# rather than read from ``RunCacheEntry`` and ``OutputHashEntry``: gc keeps the object at an
# output's ``hash``, every file of a directory's listing, and every object the row's ``reads``
# lists, and nothing else. A field added to either TypedDict that can name a cache object must
# be added here and rooted in ``storage/gc.py`` in the same change; until then gc refuses a row
# that holds it. ``tests/test_run_history.py`` pins these to the TypedDicts.
RUN_CACHE_ROW_KEYS = frozenset({"run_id", "output_hashes"})
RUN_CACHE_ROW_OPTIONAL_KEYS = frozenset({"reads"})
OUTPUT_ENTRY_REQUIRED_KEYS = frozenset({"path", "hash"})
OUTPUT_ENTRY_OPTIONAL_KEYS = frozenset({"size", "nfiles", "isexec"})


def _is_count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def run_cache_entry_error(row: object) -> str | None:
    """Why a parsed run-cache row does not hold ``RUN_CACHE_ROW_KEYS`` with any of
    ``RUN_CACHE_ROW_OPTIONAL_KEYS`` (``reads``, a list of content hashes), each output exactly
    ``OUTPUT_ENTRY_REQUIRED_KEYS`` with any of ``OUTPUT_ENTRY_OPTIONAL_KEYS`` (counts, and a
    boolean ``isexec``) or an older pivot's inline directory (``OLDER_DIRECTORY_KEYS``), or None.

    For a reader that must not skip what it cannot read (`pivot gc`): a key outside the schema
    may be a newer pivot's record of objects. ``deserialize_run_cache_entry`` checks only what a
    lookup needs.
    """
    if not isinstance(row, dict):
        return f"its JSON is {type(row).__name__}, not an object"
    fields = cast("dict[object, object]", row)
    held = {str(key) for key in fields}
    unknown = sorted(held - RUN_CACHE_ROW_KEYS - RUN_CACHE_ROW_OPTIONAL_KEYS)
    missing = sorted(RUN_CACHE_ROW_KEYS - held)
    if unknown or missing:
        expected = " and ".join(sorted(RUN_CACHE_ROW_KEYS))
        return (
            f"its keys are {', '.join(sorted(held)) or 'none'}, not {expected} (and optionally "
            + f"{', '.join(sorted(RUN_CACHE_ROW_OPTIONAL_KEYS))})"
        )
    if not isinstance(fields["run_id"], str):
        return "its run_id is not a string"
    if "reads" in fields:
        read = fields["reads"]
        if not isinstance(read, list) or not all(
            cache.is_valid_hash(item) for item in cast("list[object]", read)
        ):
            return "its reads is not a list of content hashes"
    outputs = fields["output_hashes"]
    if not isinstance(outputs, list):
        return "its output_hashes is not a list"
    allowed = OUTPUT_ENTRY_REQUIRED_KEYS | OUTPUT_ENTRY_OPTIONAL_KEYS | OLDER_DIRECTORY_KEYS
    for index, raw in enumerate(cast("list[object]", outputs)):
        if not isinstance(raw, dict):
            return f"output_hashes[{index}] is not an object"
        output = cast("dict[object, object]", raw)
        keys = {str(key) for key in output}
        extra = sorted(keys - allowed)
        if extra:
            return (
                f"output_hashes[{index}] holds the key {', '.join(extra)}, which this pivot does "
                + "not know"
            )
        missing = sorted(OUTPUT_ENTRY_REQUIRED_KEYS - keys)
        if missing:
            return f"output_hashes[{index}] has no {', '.join(missing)}"
        if not isinstance(output["path"], str) or not isinstance(output["hash"], str):
            return f"output_hashes[{index}] has a path or hash that is not a string"
        for count in ("size", "nfiles"):
            if count in output and not _is_count(output[count]):
                return f"output_hashes[{index}].{count} is not a count"
        if "isexec" in output and not isinstance(output["isexec"], bool):
            return f"output_hashes[{index}].isexec is not a boolean"
    return None


# A run ID ``generate_run_id`` makes: the UTC time it was made, then 8 hex digits. IDs of this
# form sort by that time.
_RUN_ID = re.compile(r"([0-9]{8}_[0-9]{6})_[0-9a-f]{8}")


def generate_run_id() -> str:
    """Generate unique run ID: YYYYMMDD_HHMMSS_<uuid8>."""
    timestamp = datetime.datetime.now(datetime.UTC).strftime("%Y%m%d_%H%M%S")
    short_uuid = uuid.uuid4().hex[:8]
    return f"{timestamp}_{short_uuid}"


def run_id_time(run_id: str) -> str | None:
    """The UTC time (``YYYYMMDD_HHMMSS``) a ``generate_run_id`` ID carries; None for any other."""
    match = _RUN_ID.fullmatch(run_id)
    return match[1] if match else None


def run_cache_keeps(kept_run_ids: frozenset[str]) -> Callable[[str], bool]:
    """Whether a prune of run history that keeps the runs ``kept_run_ids`` keeps a run-cache row,
    by the run ID the row is filed under: a row no run filed (``__`` prefix, as an old database's
    ``__committed__``), a kept run's row, or a row whose run ID carries a time (``run_id_time``)
    no older than the oldest kept run's. `pivot commit`, and a run still going in another
    process, file rows under the ID of no recorded run; the age rule keeps each such row as long
    as the rows of runs of its age. ``StateDB.prune_run_cache`` deletes the other rows, and the
    plan of ``pivot gc`` counts them as deleted (``storage.gc._run_cache_keys``). The IDs are a
    frozenset, as the rule reads their oldest time once."""
    oldest_time = min(filter(None, map(run_id_time, kept_run_ids)), default=None)
    return functools.partial(_run_cache_row_kept, kept_run_ids, oldest_time)


def _run_cache_row_kept(kept_run_ids: frozenset[str], oldest_time: str | None, run_id: str) -> bool:
    """``run_cache_keeps``'s rule, given the oldest time of the kept runs' IDs."""
    if run_id.startswith("__") or run_id in kept_run_ids:
        return True
    time = run_id_time(run_id)
    return time is not None and oldest_time is not None and time >= oldest_time


# The run id of a run-cache row restored from the remote. No run has it; no prune of run history
# drops a row whose run id starts with ``__`` (``run_cache_keeps``), and ``pivot gc`` keeps such a
# row's objects (``gc._run_cache_keys``).
REMOTE_RUN_ID = "__remote__"


def as_remote_row(entry: RunCacheEntry) -> RunCacheEntry:
    """``entry``, a row read from the remote, as the local run cache files it: with the run id
    ``REMOTE_RUN_ID`` (``is_remote_row``)."""
    filed = entry.copy()
    filed["run_id"] = REMOTE_RUN_ID
    return filed


def is_remote_row(entry: RunCacheEntry) -> bool:
    """Whether ``entry`` is filed as a row read from the remote (``as_remote_row``)."""
    return entry["run_id"] == REMOTE_RUN_ID


def compute_run_key(
    code_manifest: dict[str, str],
    params: dict[str, object],
    deps: list[DepEntry],
    out_specs: list[tuple[str, bool]],
) -> str:
    """Compute the run key: the SHA-256, 64 lower-case hex characters, of a stage's inputs.

    The key is computed from code manifest, params, dependency hashes, and output specs.
    Output specs include both path and cache flag to ensure cache invalidation when
    an output's cache property changes (e.g., Out -> Metric). Each dependency holds its
    executable bit (``isexec``; None for a directory, whose listing records its files' bits,
    and for a file recorded before Pivot recorded the bit), and the key holds
    ``_DIRECTORY_RECORD`` and ``_FILE_RECORD``.
    The remote names a run-cache row by the whole key; the local run cache by its first 16
    characters (``local_run_cache_key``).
    """
    return _run_key(
        code_manifest,
        params,
        [
            (d["producer"], d["key"], d["hash"], d["isexec"] if "isexec" in d else None)
            for d in deps
        ],
        out_specs,
    )


# One dependency of a run key: its producer, its key, its hash and its executable bit (None for
# a directory, and for a file recorded before Pivot recorded the bit)
type _DepRecord = tuple[str, str | None, str, bool | None]


def _run_key(
    code_manifest: dict[str, str],
    params: dict[str, object],
    deps: list[_DepRecord],
    out_specs: list[tuple[str, bool]],
) -> str:
    """The one encoder ``compute_run_key`` and ``stage_run_key`` share, so their keys of the same
    inputs agree. ``deps`` is the caller's fresh list, which this sorts in place."""
    deps.sort()
    data: dict[str, object] = {
        "code_manifest": code_manifest,
        "params": params,
        "deps": deps,
        "out_specs": sorted(out_specs),
        "directories": _DIRECTORY_RECORD,
        "files": _FILE_RECORD,
    }
    content = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(content.encode()).hexdigest()


def run_cache_restores(outs: Iterable[ArtifactRef]) -> bool:
    """Whether a run-cache row may restore a stage with the outputs ``outs``: never one with a
    metric output, from the local run cache or the remote's (a push sends no row for it)."""
    return not any(out.tag is ArtifactTag.METRIC for out in outs)


def local_run_cache_key(run_key: str) -> str:
    """The local run cache's key for a run key (``compute_run_key``): its first 16 characters.
    The remote names a row by the whole run key."""
    return run_key[:16]


def stage_run_key(
    code_manifest: dict[str, str],
    params: dict[str, object],
    deps: Iterable[ArtifactRef],
    dep_hashes: Mapping[ArtifactIdentity, HashInfo],
    outs: Iterable[ArtifactRef],
) -> str:
    """Compute a stage's run key from its registered deps and outs (``compute_run_key``).

    One entry per distinct dependency artifact, so a stage that reads one artifact through
    several parameters gets the same key from every caller (worker, coordinator, commit).
    """
    dep_records = list[_DepRecord]()
    for identity in {ref.identity for ref in deps}:
        hash_info = dep_hashes[identity]
        dep_records.append(
            (identity.producer, identity.key, hash_info["hash"], recorded_bit(hash_info))
        )
    out_specs = [(identity_key(ref.identity), ref.tag is not ArtifactTag.METRIC) for ref in outs]
    return _run_key(code_manifest, params, dep_records, out_specs)


def stage_input_hash(
    code_manifest: dict[str, str],
    params: dict[str, object],
    deps: Iterable[ArtifactRef],
    dep_hashes: Mapping[ArtifactIdentity, HashInfo],
    outs: Iterable[ArtifactRef],
) -> str:
    """Compute a stage's local run-cache key (``local_run_cache_key`` of ``stage_run_key``)."""
    return local_run_cache_key(stage_run_key(code_manifest, params, deps, dep_hashes, outs))


def serialize_to_bytes(data: RunManifest | RunCacheEntry) -> bytes:
    """Serialize TypedDict to bytes for LMDB storage."""
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode()


def deserialize_run_manifest(data: bytes) -> RunManifest:
    """Deserialize bytes to RunManifest with validation."""
    parsed: dict[str, Any] = json.loads(data.decode())
    required = {"run_id", "started_at", "ended_at", "targeted_stages", "execution_order", "stages"}
    missing = required - parsed.keys()
    if missing:
        msg = f"Invalid RunManifest: missing keys {missing}"
        raise ValueError(msg)

    stages: dict[str, StageRunRecord] = {}
    for stage_name, record in parsed["stages"].items():
        raw_status = record["status"]
        if raw_status == "skipped":
            raw_status = "cached"
        try:
            status = StageStatus(raw_status)
        except ValueError:
            msg = f"Invalid status '{record['status']}' for stage '{stage_name}'"
            raise ValueError(msg) from None
        stages[stage_name] = StageRunRecord(
            input_hash=record["input_hash"],
            status=ensure_completion_type(status),
            reason=record["reason"],
            duration_ms=record["duration_ms"],
        )

    execution_order = parsed["execution_order"]

    return RunManifest(
        run_id=parsed["run_id"],
        started_at=parsed["started_at"],
        ended_at=parsed["ended_at"],
        targeted_stages=parsed["targeted_stages"],
        execution_order=execution_order,
        stages=stages,
    )


def deserialize_run_cache_entry(data: bytes) -> RunCacheEntry:
    """Deserialize bytes to RunCacheEntry with validation."""
    try:
        with gc_guard.pause_gc():
            parsed: dict[str, Any] = json.loads(data.decode())
    except RecursionError:
        raise ValueError("run-cache entry is nested too deep to parse") from None
    required = {"run_id", "output_hashes"}
    missing = required - parsed.keys()
    if missing:
        msg = f"Invalid RunCacheEntry: missing keys {missing}"
        raise ValueError(msg)
    entry = RunCacheEntry(run_id=parsed["run_id"], output_hashes=parsed["output_hashes"])
    if "reads" in parsed:
        reads = parsed["reads"]
        if not isinstance(reads, list) or not all(
            cache.is_valid_hash(item) for item in cast("list[object]", reads)
        ):
            msg = f"Invalid RunCacheEntry: reads is not a list of content hashes: {reads!r}"
            raise ValueError(msg)
        entry["reads"] = cast("list[str]", reads)
    return entry
