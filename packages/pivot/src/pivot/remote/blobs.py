"""The cache objects that store an output: what a push sends, a pull fetches and a run-cache row
names; and a stage's, as its lock records them (``stage_objects``)."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from pivot import exceptions, types
from pivot import state_dir as state_dir_mod
from pivot.storage import cache, disk, listing, lock

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable

logger = logging.getLogger(__name__)

# The directory listings a push, or its dry run, or a pull's dry run, leaves out of the cache
# that neither cache holds (``blob_hashes``): their hashes, or, for a caller that reads them (a
# push, which sends them from memory, and its dry run), their bytes read from their committed
# files, by hash
type Unstored = set[str] | dict[str, bytes]


def blob_hashes(
    hash_info: types.HashInfo,
    read_members: Callable[[types.DirHash], listing.DirListing],
    files_dir: pathlib.Path,
    *,
    require_members: bool = False,
    unlisted: dict[str, types.DirHash] | None = None,
    unstored: Unstored | None = None,
) -> set[str]:
    """The cache objects that store an output: a file's object, or a directory's listing object
    and its files' objects.

    ``read_members`` reads a directory's listing (its committed listing file, else the cache's
    object). A listing neither the configured cache nor the legacy one holds is stored from the
    committed file, for a pull to read it there; with ``unstored`` (a push, which sends it from
    memory, or a dry run) it is recorded there instead, its hash in a set or its bytes in a
    dict, and nothing is written, for the caller to count it as the cache's. A directory whose
    listing neither holds, or whose committed listing cannot be used and the cache lacks, gives
    its listing object alone, and is added to ``unlisted`` by its hash: a pull fetches the
    listing first, then names the files.

    With ``require_members`` the caller (push) needs the member objects it would transfer, so a
    directory whose listing can be read from neither the committed file nor the cache raises
    (``CorruptListingError``/``ListingMissingError``, naming the file) rather than naming a
    listing object that is not there — there is nothing to send for it, and reporting it
    skipped would read as success.
    """
    if not types.is_dir_hash(hash_info):
        return {hash_info["hash"]}
    try:
        members = read_members(hash_info)
    except exceptions.ListingMissingError:
        if require_members:
            raise
        if unlisted is not None:
            unlisted[hash_info["hash"]] = hash_info
        return {hash_info["hash"]}
    except exceptions.CorruptListingError as e:
        if require_members:
            raise
        logger.warning("%s; only the cache's copy of that listing is transferred", e)
        if unlisted is not None:
            unlisted[hash_info["hash"]] = hash_info
        return {hash_info["hash"]}
    if cache.resolve_cache_object_path(files_dir, hash_info["hash"], any_bytes=True) is None:
        if unstored is None:
            listing.store_object(files_dir, hash_info["hash"], listing.encode(members))
        elif isinstance(unstored, dict):
            unstored[hash_info["hash"]] = listing.encode(members)
        else:
            unstored.add(hash_info["hash"])
    return {hash_info["hash"], *(entry["hash"] for entry in members["files"])}


def output_blobs(
    hash_info: types.HashInfo,
    stage_lock: lock.StageLock,
    identity: types.ArtifactIdentity,
    files_dir: pathlib.Path,
    lock_data: types.LockData | None,
    *,
    require_members: bool = False,
    unlisted: dict[str, types.DirHash] | None = None,
    unstored: Unstored | None = None,
) -> set[str]:
    """The cache objects of a stage output, a directory's listing read beside the lock
    ``stage_lock`` read. When that listing is missing, the other stages directory's file is
    used only if its bytes hash to the record; otherwise the cache's copy is read, silently.
    A file output needs no listing."""

    def read_members(record: types.DirHash) -> listing.DirListing:
        committed = stage_lock.output_listing_path(identity)
        if lock_data is not None:
            committed = lock.committed_listing(lock_data, committed)
        if committed is not None and not committed.is_file():
            other_stages_dir = (
                stage_lock.stages_dir
                if stage_lock.read_elsewhere
                else state_dir_mod.other_stages_dir_for(stage_lock.stages_dir)
            )
            if other_stages_dir is not None:
                other = listing.output_listing_path(other_stages_dir, identity)
                data = listing.read_bytes_if_matching(other, record, files_dir, view=disk.DISK)
                if data is not None:
                    state_dir_mod.report_legacy_state_dir(stage_lock.stages_dir.parent)
                    return listing.parse(data, record, other)
        return listing.read(committed, record, files_dir, view=disk.DISK, published=None)

    return blob_hashes(
        hash_info,
        read_members,
        files_dir,
        require_members=require_members,
        unlisted=unlisted,
        unstored=unstored,
    )


def stage_objects(
    lock_data: types.LockData,
    outs: list[types.ArtifactRef],
    stage_lock: lock.StageLock,
    cache_dir: pathlib.Path,
    *,
    require_members: bool = True,
    unlisted: dict[str, types.DirHash] | None = None,
    unstored: Unstored | None = None,
) -> list[str]:
    """A stage's objects as its lock records them, sorted: each output but a metric (metrics are
    git-tracked), each directory's listing (its committed listing file beside ``stage_lock``,
    else the cache's object at ``cache_dir``, the object root) and the files it lists, and each
    object the run read by hash. ``outs`` are the stage's declared outputs.

    A listing the cache lacks is stored in it from the committed file; with ``unstored`` (a push,
    which sends it from memory, or its dry run) it is recorded there instead. A directory whose
    listing neither holds raises (``CorruptListingError``, ``ListingMissingError``) with
    ``require_members``; without it, it names its listing alone and is added to ``unlisted``
    (``blob_hashes``). A push of a stage's row sends these (``run_cache.stage_row``), and
    ``sync.get_target_hashes`` takes a stage target's objects from them."""
    metrics = {
        types.identity_key(out.identity) for out in outs if out.tag is types.ArtifactTag.METRIC
    }
    hashes = set[str]()
    for identity, output_hash in lock_data["output_hashes"].items():
        if types.identity_key(identity) not in metrics:
            hashes |= output_blobs(
                output_hash,
                stage_lock,
                identity,
                cache_dir,
                lock_data,
                require_members=require_members,
                unlisted=unlisted,
                unstored=unstored,
            )
    # The objects the stage read by hash are always cache objects
    if "reads" in lock_data:
        hashes.update(lock_data["reads"])
    return sorted(hashes)
