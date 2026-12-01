"""The cache objects that store an output: what a push sends, a pull fetches and a run-cache row
names."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from pivot import exceptions
from pivot import state_dir as state_dir_mod
from pivot.storage import cache, listing, lock
from pivot.types import is_dir_hash

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable

    from pivot import types
    from pivot.types import HashInfo, LockData

logger = logging.getLogger(__name__)


def blob_hashes(
    hash_info: HashInfo,
    read_members: Callable[[types.DirHash], listing.DirListing],
    files_dir: pathlib.Path,
    *,
    require_members: bool = False,
    unlisted: dict[str, types.DirHash] | None = None,
    unstored: set[str] | None = None,
) -> set[str]:
    """The cache objects that store an output: a file's object, or a directory's listing object
    and its files' objects.

    ``read_members`` reads a directory's listing (its committed listing file, else the cache's
    object). A listing neither the configured cache nor the legacy one holds is stored from the
    committed file, so push sends it; with ``unstored`` (a dry run) its hash is added there
    instead and nothing is written, for the caller to count it as the cache's. A directory whose
    listing neither holds, or whose committed listing cannot be used and the cache lacks, gives
    its listing object alone, and is added to ``unlisted`` by its hash: a pull fetches the
    listing first, then names the files.

    With ``require_members`` the caller (push) needs the member objects it would transfer, so a
    directory whose listing can be read from neither the committed file nor the cache raises
    (``CorruptListingError``/``ListingMissingError``, naming the file) rather than naming a
    listing object that is not there — there is nothing to send for it, and reporting it
    skipped would read as success.
    """
    if not is_dir_hash(hash_info):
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
    if cache.resolve_cache_object_path(files_dir, hash_info["hash"]) is None:
        if unstored is None:
            listing.store_object(files_dir, hash_info["hash"], listing.encode(members))
        else:
            unstored.add(hash_info["hash"])
    return {hash_info["hash"], *(entry["hash"] for entry in members["files"])}


def output_blobs(
    hash_info: HashInfo,
    stages_dir: pathlib.Path,
    identity: types.ArtifactIdentity,
    files_dir: pathlib.Path,
    lock_data: LockData | None,
    *,
    require_members: bool = False,
    unlisted: dict[str, types.DirHash] | None = None,
    unstored: set[str] | None = None,
) -> set[str]:
    """The cache objects of a stage output, a directory's listing read beside its lock."""
    committed = listing.output_listing_path(stages_dir, identity)
    if lock_data is not None:
        committed = lock.committed_listing(lock_data, committed)
    if committed is not None and not committed.is_file():
        other_stages_dir = state_dir_mod.other_stages_dir_for(stages_dir)
        if other_stages_dir is not None:
            legacy = listing.output_listing_path(other_stages_dir, identity)
            if legacy.is_file():
                state_dir_mod.report_legacy_state_dir(stages_dir.parent)
                committed = legacy
    return blob_hashes(
        hash_info,
        lambda record: listing.read(committed, record, files_dir),
        files_dir,
        require_members=require_members,
        unlisted=unlisted,
        unstored=unstored,
    )
