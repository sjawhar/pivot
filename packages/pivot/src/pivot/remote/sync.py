from __future__ import annotations

import asyncio
import logging
import os
import pathlib
from typing import TYPE_CHECKING, NamedTuple, NotRequired, TypedDict

from pivot import config, exceptions, expansion, metrics, names, project, registry, types
from pivot import state_dir as state_dir_mod
from pivot.remote import batch, blobs, protocol, used
from pivot.remote import config as remote_config
from pivot.remote import run_cache as run_cache_mod
from pivot.storage import cache, disk, listing, lock, member_skip, track
from pivot.storage import store as store_mod
from pivot.types import RemoteStatus, TransferSummary

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from pivot.registry import MapTemplate, RegistryStageInfo
    from pivot.storage import state as state_mod

logger = logging.getLogger(__name__)


def get_local_cache_hashes(cache_dir: pathlib.Path) -> set[str]:
    """Scan configured and legacy cache roots for locally available content hashes."""
    _t = metrics.start()
    files_dirs = [cache_dir / "files"]
    if (other_files_dir := state_dir_mod.other_cache_files_dir_for(files_dirs[0])) is not None:
        files_dirs.append(other_files_dir)

    hashes = set[str]()
    for index, files_dir in enumerate(files_dirs):
        if not files_dir.is_dir():
            continue
        with os.scandir(files_dir) as prefix_entries:
            for prefix_entry in prefix_entries:
                if not prefix_entry.is_dir() or len(prefix_entry.name) != 2:
                    continue
                with os.scandir(prefix_entry.path) as hash_entries:
                    for hash_entry in hash_entries:
                        if not hash_entry.is_file(follow_symlinks=False):
                            continue
                        full_hash = prefix_entry.name + hash_entry.name
                        if cache.is_valid_hash(full_hash):
                            hashes.add(full_hash)
                            if index:
                                state_dir_mod.report_legacy_state_dir(cache_dir.parent)

    metrics.end("sync.get_local_cache_hashes", _t)
    return hashes


def damaged_locally(cache_dir: pathlib.Path, hashes: set[str]) -> set[str]:
    """The ones of ``hashes``, each named by a file of the caches, whose file something outside
    Pivot changed, so the cache doesn't hold them (``cache.has_cache_object``)."""
    files_dir = cache_dir / "files"
    return {hash_ for hash_ in hashes if not cache.has_cache_object(files_dir, hash_, notice=False)}


def _tracked_blobs(
    data_path: pathlib.Path,
    pvt_data: track.PvtData,
    files_dir: pathlib.Path,
    *,
    require_members: bool = False,
    unlisted: dict[str, types.DirHash] | None = None,
    unstored: blobs.Unstored | None = None,
) -> set[str]:
    """The cache objects of a tracked file or directory."""
    return blobs.blob_hashes(
        track.pvt_to_hash_info(pvt_data),
        lambda _record: track.tracked_members(
            data_path,
            pvt_data,
            files_dir,
            published=cache.Published(files_dir),
            view=disk.DISK,
        ),
        files_dir,
        require_members=require_members,
        unlisted=unlisted,
        unstored=unstored,
    )


def _get_file_hash_from_stages(
    target_identity_key: str,
    state_dir: pathlib.Path,
    files_dir: pathlib.Path,
    all_stages: dict[str, RegistryStageInfo] | None = None,
    *,
    require_members: bool = False,
    unlisted: dict[str, types.DirHash] | None = None,
    unstored: blobs.Unstored | None = None,
) -> set[str] | None:
    """The cache objects of a stage output named by its identity key, from the lock files."""
    if all_stages is not None:
        for stage_name, stage_info in all_stages.items():
            stage_state_dir = registry.get_stage_state_dir(stage_info, state_dir)
            stages_dir = lock.get_stages_dir(stage_state_dir)
            stage_lock = lock.StageLock(stage_name, stages_dir)
            lock_data = stage_lock.read(cache_dir=files_dir, foresee=None)
            if lock_data is None:
                continue
            non_cached_paths = {
                types.identity_key(out.identity)
                for out in stage_info["outs"]
                if out.tag is types.ArtifactTag.METRIC
            }
            for out_path, out_hash in lock_data["output_hashes"].items():
                identity_key = types.identity_key(out_path)
                if identity_key == target_identity_key and identity_key not in non_cached_paths:
                    return blobs.output_blobs(
                        out_hash,
                        stage_lock,
                        out_path,
                        files_dir,
                        lock_data,
                        require_members=require_members,
                        unlisted=unlisted,
                        unstored=unstored,
                    )
        return None

    from pivot.cli import helpers as cli_helpers

    stages_dir = lock.get_stages_dir(state_dir)
    stage_names = _locked_stage_names(stages_dir)

    for stage_name in sorted(stage_names):
        try:
            stage_info = cli_helpers.get_stage(stage_name)
            non_cached_paths = {
                types.identity_key(out.identity)
                for out in stage_info["outs"]
                if out.tag is types.ArtifactTag.METRIC
            }
        except (KeyError, exceptions.PivotError) as exc:
            logger.debug("Stage %s not available for cache filtering: %s", stage_name, exc)
            non_cached_paths = set[str]()

        stage_lock = lock.StageLock(stage_name, stages_dir)
        lock_data = stage_lock.read(cache_dir=files_dir, foresee=None)
        if lock_data is None:
            continue

        for out_path, out_hash in lock_data["output_hashes"].items():
            identity_key = types.identity_key(out_path)
            if identity_key == target_identity_key and identity_key not in non_cached_paths:
                return blobs.output_blobs(
                    out_hash,
                    stage_lock,
                    out_path,
                    files_dir,
                    lock_data,
                    require_members=require_members,
                    unlisted=unlisted,
                    unstored=unstored,
                )

    return None


def _get_file_hash_from_pvt(
    rel_path: str,
    proj_root: pathlib.Path,
    files_dir: pathlib.Path,
    *,
    skip: track.PvtSkip | None,
    require_members: bool = False,
    unlisted: dict[str, types.DirHash] | None = None,
    unstored: blobs.Unstored | None = None,
) -> set[str] | None:
    """The cache objects of a path tracked by a .pvt file; None when ``skip`` leaves that .pvt
    out (a stage's own member of its output, which tracks nothing)."""
    pvt_path = proj_root / (rel_path + ".pvt")
    if not pvt_path.exists():
        return None

    track_data = track.read_pvt_file(pvt_path)
    if track_data is None:
        return None
    if skip is not None and skip(pvt_path, track_data):
        return None

    return _tracked_blobs(
        proj_root / rel_path,
        track_data,
        files_dir,
        require_members=require_members,
        unlisted=unlisted,
        unstored=unstored,
    )


def _mapped_source_listing(
    stage_name: str,
    templates: Mapping[str, MapTemplate],
    all_stages: dict[str, RegistryStageInfo],
    state_dir: pathlib.Path,
    files_dir: pathlib.Path,
    *,
    require_members: bool,
    unstored: blobs.Unstored | None,
    source_listings: dict[str, set[str]],
) -> set[str]:
    """The listing object of the directory output that ``stage_name``, an instance of a mapped
    stage (``Pipeline.map``), is mapped over; empty for any other stage.

    A clone without the producer's committed listing fetches this object to expand the mapped
    stage before it can pull or check out the instance, so the instance's set holds it. It is
    stored from the committed listing when the cache lacks it, or recorded in ``unstored`` (a
    push, which sends it from memory, or a dry run). ``source_listings`` holds the answer for
    each mapped stage already asked about, by its name: every instance of one mapped stage has
    the same answer, so the producer's lock and listing are read once, not once per instance.
    """
    template = registry.template_of(stage_name, templates)
    if template is None:
        return set()
    if template in source_listings:
        return source_listings[template]
    source_listings[template] = set()
    source = templates[template]["source"]
    if source.producer not in all_stages:
        return source_listings[template]
    stages_dir = lock.get_stages_dir(
        registry.get_stage_state_dir(all_stages[source.producer], state_dir)
    )
    stage_lock = lock.StageLock(source.producer, stages_dir)
    lock_data = stage_lock.read(cache_dir=files_dir, foresee=None)
    record = expansion.recorded_directory(source, lock_data)
    if record is None:
        return source_listings[template]
    blobs.output_blobs(
        record,
        stage_lock,
        source,
        files_dir,
        lock_data,
        require_members=require_members,
        unstored=unstored,
    )
    source_listings[template] = {record["hash"]}
    return source_listings[template]


def _relative_target(target: str, proj_root: pathlib.Path) -> tuple[str, str]:
    """The data target in its original spelling and relative to ``proj_root``."""
    target_path = project.normalize_path(target, base=proj_root)
    data_path = track.data_path_for(target_path, view=disk.DISK)
    if data_path is not None and data_path != target_path:
        original = pathlib.Path(target)
        target = str(original.with_name(data_path.name))
    return target, project.to_relative_path(
        project.normalize_path(target, base=proj_root), proj_root
    )


def _output_identities(
    proj_root: pathlib.Path, all_stages: dict[str, RegistryStageInfo]
) -> dict[str, types.ArtifactIdentity]:
    """Each declared output of ``all_stages``, by its workspace path."""
    # Display paths depend only on qualified stage names, not the pipeline name.
    workspace = store_mod.WorkspaceStore(proj_root, "", {})
    return workspace.output_identities_by_path(
        out for stage_info in all_stages.values() for out in stage_info["outs"]
    )


def get_target_hashes(
    targets: list[str],
    state_dir: pathlib.Path,
    all_stages: dict[str, RegistryStageInfo] | None = None,
    cache_dir: pathlib.Path | None = None,
    *,
    require_members: bool = False,
    templates: Mapping[str, MapTemplate] | None = None,
    unlisted: dict[str, types.DirHash] | None = None,
    unstored: blobs.Unstored | None = None,
) -> set[str]:
    """The cache objects of ``targets`` (stage names or file paths): the objects that
    ``pivot pull`` of them and then ``pivot checkout`` of them use in a fresh clone, and the
    objects a stage's lock records it read. ``pivot push``, ``fetch`` and ``pull`` of targets
    all transfer this set, so a push of a target sends every object a pull of it asks for.

    A stage names its cached outputs (metrics are git-tracked) and the objects its lock records
    under ``reads`` (``pivot.read_by_hash``); a stage output or tracked path names its own
    objects; a directory names its listing object and its files' objects. No target names its
    stage's dependencies or tracked inputs: checkout does not restore them, and without them a
    later run recomputes the upstream stages or stops naming a missing tracked input. They are
    targets of their own; an untargeted pull fetches the objects of every stage and tracked path
    (``_pull_hashes``). An instance of a mapped stage of ``templates`` also names the listing
    object of the directory it is mapped over, which a clone fetches to expand it
    (``_mapped_source_listing``). A registered stage, or a declared output, with no recorded
    hash names nothing.

    ``cache_dir`` is the cache root (``config.locate_cache_dir()`` when None). With
    ``require_members`` (push), a directory whose committed listing cannot be read and whose
    listing object the cache lacks raises rather than naming an object that is not there
    (``blobs.blob_hashes``); without it, such a directory names its listing object alone and is
    added to ``unlisted``. A directory listing the cache lacks is stored in it from the committed
    listing; with ``unstored`` (a push, which sends it from memory, or a dry run) it is recorded
    there instead (``blobs.blob_hashes``), and the committed listing is not written to the cache.
    Reading a lock an older pivot wrote stores the listings it holds inline in the cache in a
    push and a dry run too (``lock.StageLock.read``).
    A ``*.pvt`` file a stage wrote as its own member resolves nothing
    (``member_skip.own_member_skip``: the stages of ``all_stages`` by the registry, any other by
    its lock or its ``--no-commit`` record in ``state_dir``).

    Raises:
        UnknownTargetError: Naming each target that is not a stage, stage output or tracked
            path, project-relative for a path.
    """
    _t = metrics.start()
    proj_root = project.get_project_root()
    files_dir = (cache_dir if cache_dir is not None else config.locate_cache_dir()) / "files"
    hashes = set[str]()
    output_identities: dict[str, types.ArtifactIdentity] | None = None
    unresolved = list[str]()
    skip: track.PvtSkip | None = None
    source_listings = dict[str, set[str]]()

    for target in targets:
        original_target = target
        target_identity = types.identity_from_key(target)
        stage_name: str | None = None
        if all_stages is not None:
            stage_name = names.resolve_target(target_identity.producer, all_stages, ())

        if stage_name is not None and all_stages is not None:
            stage_info = all_stages[stage_name]
            if templates is not None:
                hashes |= _mapped_source_listing(
                    stage_name,
                    templates,
                    all_stages,
                    state_dir,
                    files_dir,
                    require_members=require_members,
                    unstored=unstored,
                    source_listings=source_listings,
                )
            if target_identity.key is None:
                target_state_dir = registry.get_stage_state_dir(stage_info, state_dir)
                stage_lock = lock.StageLock(stage_name, lock.get_stages_dir(target_state_dir))
                lock_data = stage_lock.read(cache_dir=files_dir, foresee=None)
                if lock_data is not None:
                    hashes.update(
                        blobs.stage_objects(
                            lock_data,
                            stage_info["outs"],
                            stage_lock,
                            files_dir,
                            require_members=require_members,
                            unlisted=unlisted,
                            unstored=unstored,
                        )
                    )
                continue
            resolved_identity = types.ArtifactIdentity(stage_name, target_identity.key)
            out_blobs = _get_file_hash_from_stages(
                types.identity_key(resolved_identity),
                state_dir,
                files_dir,
                all_stages,
                require_members=require_members,
                unlisted=unlisted,
                unstored=unstored,
            )
            if out_blobs is not None:
                hashes |= out_blobs
            elif not any(out.identity == resolved_identity for out in stage_info["outs"]):
                unresolved.append(original_target)
            continue

        target, rel_path = _relative_target(target, proj_root)
        target_identity = types.identity_from_key(target)

        # A workspace path of a stage output stands for that output's identity.
        if all_stages is not None:
            if output_identities is None:
                output_identities = _output_identities(proj_root, all_stages)
            target_identity = output_identities.get(rel_path, target_identity)

        out_blobs = _get_file_hash_from_stages(
            types.identity_key(target_identity),
            state_dir,
            files_dir,
            all_stages,
            require_members=require_members,
            unlisted=unlisted,
            unstored=unstored,
        )
        if out_blobs is not None:
            hashes |= out_blobs
            if templates is not None and all_stages is not None:
                hashes |= _mapped_source_listing(
                    target_identity.producer,
                    templates,
                    all_stages,
                    state_dir,
                    files_dir,
                    require_members=require_members,
                    unstored=unstored,
                    source_listings=source_listings,
                )
            continue

        if skip is None:
            skip = member_skip.own_member_skip(
                proj_root,
                all_stages or {},
                state_dir,
                files_dir,
                refuse_unreadable_lock=True,
                foresee=None,
            )
        pvt_blobs = _get_file_hash_from_pvt(
            rel_path,
            proj_root,
            files_dir,
            skip=skip,
            require_members=require_members,
            unlisted=unlisted,
            unstored=unstored,
        )
        if pvt_blobs is not None:
            hashes |= pvt_blobs
            continue

        if output_identities is None or rel_path not in output_identities:
            unresolved.append(rel_path)

    metrics.end("sync.get_target_hashes", _t)
    if unresolved:
        raise exceptions.UnknownTargetError(unresolved)
    return hashes


def check_remote_url(
    state_db: state_mod.StateDB,
    remote_name: str,
    remote: protocol.RemoteStorage,
) -> None:
    """Detect remote URL change and clear stale index."""
    current_url = remote.url
    stored_url = state_db.remote_get_url(remote_name)
    if stored_url is None:
        # First use — record URL, don't clear (fail-open)
        state_db.remote_set_url(remote_name, current_url)
    elif stored_url != current_url:
        logger.warning(
            "Remote '%s' URL changed (%s → %s), clearing cached index",
            remote_name,
            stored_url,
            current_url,
        )
        state_db.remote_index_clear(remote_name)
        state_db.remote_set_url(remote_name, current_url)
    else:
        logger.debug("Remote '%s' URL unchanged: %s", remote_name, current_url)


async def compare_status(
    local_hashes: set[str],
    remote: protocol.RemoteStorage,
    state_db: state_mod.StateDB,
    remote_name: str,
) -> RemoteStatus:
    """Compare the local cache with the remote's listing, then correct the remote's whole index
    to that listing.

    An object counts as on the remote only when the listing holds it, whatever the index records:
    ``common`` holds the cached objects the listing holds; ``local_only`` the other cached
    objects, which an untargeted push uploads; ``remote_only`` the listed objects the cache lacks,
    of which an untargeted pull downloads those the checkout references (``pull_dry_run``'s
    ``listed``). Then each of the remote's index entries the listing lacks is dropped, also for
    an object the cache lacks, and each object of ``common`` is recorded. A listing that fails
    raises before the index is read or written.
    """
    _t = metrics.start()
    remote_hashes = await remote.list_hashes()
    entries = state_db.remote_hashes_all(remote_name)
    common = local_hashes & remote_hashes
    state_db.remote_hashes_remove(remote_name, entries - remote_hashes)
    state_db.remote_hashes_add(remote_name, common - entries)
    metrics.end("sync.compare_status", _t)
    return RemoteStatus(
        local_only=local_hashes - common,
        remote_only=remote_hashes - local_hashes,
        common=common,
    )


class _PushPlan(TypedDict):
    """What a push of a set of cache objects does, by the remote's own answer."""

    upload: list[tuple[pathlib.Path | bytes, str]]  # (cache file or bytes, hash) it uploads
    on_remote: set[str]  # the objects the remote says it holds
    unavailable: list[str]  # the objects the remote lacks and the cache does not hold
    absent: set[str]  # the objects the remote says it lacks


def _push_hashes(
    cache_dir: pathlib.Path,
    state_dir: pathlib.Path,
    targets: list[str] | None,
    all_stages: dict[str, RegistryStageInfo] | None,
    templates: Mapping[str, MapTemplate] | None,
    unstored: dict[str, bytes],
) -> set[str]:
    """The objects a push of ``targets`` sends when the remote lacks them: their objects
    (``get_target_hashes``, which reads into ``unstored`` each directory listing the cache lacks
    from its committed file, by hash, and stores none), or every cached object when there are
    no targets.

    Raises:
        UnknownTargetError: A target is not a stage, stage output or tracked path.
        CorruptListingError, ListingMissingError: A directory to push has no readable listing and
            no cache object for it, so the cache holds none of its files to send.
    """
    if targets:
        return get_target_hashes(
            targets,
            state_dir,
            all_stages=all_stages,
            cache_dir=cache_dir,
            require_members=True,
            templates=templates,
            unstored=unstored,
        )
    return get_local_cache_hashes(cache_dir)


async def _plan_push(
    cache_dir: pathlib.Path,
    hashes: set[str],
    remote: protocol.RemoteStorage,
    jobs: int,
    unstored: Mapping[str, bytes],
) -> _PushPlan:
    """What pushing ``hashes`` does, by what the remote itself says of every one of them
    (``batch.absent``, ``jobs`` requests at once; the ``remote:`` index is never read): each one
    it lacks is uploaded from the cache, or, for a listing of ``unstored`` (its bytes read from
    its committed file, by hash), from memory, or is unavailable when the configured and legacy
    caches hold no regular file for it and ``unstored`` lacks it; it holds each other one.

    Raises:
        RemoteError: The remote could not answer.
    """
    lacked = await batch.absent(remote, sorted(hashes), jobs)
    if isinstance(lacked, exceptions.RemoteError):
        raise lacked
    absent = set(lacked)

    files_dir = cache_dir / "files"
    upload = list[tuple[pathlib.Path | bytes, str]]()
    unavailable = list[str]()
    for hash_ in lacked:
        cache_path = cache.resolve_cache_object_path(files_dir, hash_)
        if cache_path is not None:
            upload.append((cache_path, hash_))
        elif hash_ in unstored:
            upload.append((unstored[hash_], hash_))
        else:
            unavailable.append(hash_)
    return _PushPlan(
        upload=upload, on_remote=hashes - absent, unavailable=unavailable, absent=absent
    )


def _unavailable_errors(remote_name: str, unavailable: list[str]) -> list[str]:
    return [
        f"Cannot push {hash_}: remote '{remote_name}' lacks it and the local cache does not hold it"
        for hash_ in unavailable
    ]


class PushSummary(TransferSummary):
    """What ``push`` did: its object transfer, and, with ``run_cache``, each stage's row push
    (``run_cache.push_stage``), by stage, in target order."""

    rows: NotRequired[dict[str, run_cache_mod.RowPush]]


class RowsToPush(NamedTuple):
    """What a push's row step would do (``push_dry_run``), each in target order: the stages whose
    rows it would push (it would create, keep, repair or replace each one's row on the remote),
    and the push of each stage it would name on stderr, as ``run_cache.preview_stage`` decides it
    by the push's own rules: ``failed`` (its records cannot be read, one of its objects is in
    neither the local cache nor the remote, or the row at its key cannot be read or its objects
    checked) or ``unreadable`` (the row at its key is one no restore reads, which the push
    leaves). ``push`` returns each of these too, naming what and why in the same words."""

    stages: list[str]
    errors: dict[str, run_cache_mod.RowPush]


class PushDryRunSummary(TransferSummary):
    """What ``push`` would do: its object transfer, and, with ``run_cache``, its row step
    (``RowsToPush``)."""

    rows: NotRequired[RowsToPush]


def row_stages(targets: list[str] | None, all_stages: dict[str, RegistryStageInfo]) -> list[str]:
    """The stages whose rows a push of ``targets`` sends, or a pull fetches, each once, in
    target order: every stage when there are none, else each target's (``target_row_stages``)."""
    if not targets:
        return list(all_stages)
    return list(
        dict.fromkeys(
            stage for stage in target_row_stages(targets, all_stages) if stage is not None
        )
    )


def target_row_stages(
    targets: list[str], all_stages: dict[str, RegistryStageInfo]
) -> list[str | None]:
    """The stage whose row a push of each of ``targets`` sends, or a pull fetches, in target
    order: for a stage, or an output of one named by its identity or by its workspace path, that
    stage, resolved as ``get_target_hashes`` resolves the target; for a tracked path, None, as it
    has no row. The map of the outputs' paths is built once, for the first target that is a
    path."""
    proj_root = project.get_project_root()
    output_identities: dict[str, types.ArtifactIdentity] | None = None
    stages = list[str | None]()
    for target in targets:
        stage_name = names.resolve_target(types.identity_from_key(target).producer, all_stages, ())
        if stage_name is None:
            if output_identities is None:
                output_identities = _output_identities(proj_root, all_stages)
            _, rel_path = _relative_target(target, proj_root)
            identity = output_identities.get(rel_path)
            if identity is not None:
                stage_name = names.resolve_target(identity.producer, all_stages, ())
        stages.append(stage_name)
    return stages


def _stage_row(
    stage_name: str,
    all_stages: dict[str, RegistryStageInfo],
    state_dir: pathlib.Path,
    cache_dir: pathlib.Path,
    *,
    unstored: dict[str, bytes],
) -> run_cache_mod.StageRow | run_cache_mod.RowPush | None:
    """What a push of ``stage_name`` sends (``run_cache.stage_row``, which reads into
    ``unstored`` each listing the cache lacks from its committed file), read in its own state
    directory (``state_dir`` unless the stage keeps its records elsewhere) and the cache at
    ``cache_dir`` (its root)."""
    stage_info = all_stages[stage_name]
    return run_cache_mod.stage_row(
        stage_name,
        stage_info["deps"].values(),
        stage_info["outs"],
        registry.get_stage_state_dir(stage_info, state_dir),
        cache_dir / "files",
        unstored=unstored,
    )


def _read_stage_rows(
    stages: list[str],
    all_stages: dict[str, RegistryStageInfo],
    state_dir: pathlib.Path,
    cache_dir: pathlib.Path,
    *,
    unstored: dict[str, bytes],
    errors: dict[str, Exception] | None = None,
) -> dict[str, run_cache_mod.StageRow | run_cache_mod.RowPush]:
    """Read every selected stage before row decisions, making its listings available to all:
    each listing the cache lacks that any of them names, read from its committed file into
    ``unstored``, which every stage's row holds (``StageRow.unstored``).

    A preview raises immediately; a push collects discovery errors in ``errors`` to raise after
    the unaffected stages finish pushing.
    """
    read = dict[str, run_cache_mod.StageRow | run_cache_mod.RowPush]()
    for stage_name in stages:
        try:
            row = _stage_row(stage_name, all_stages, state_dir, cache_dir, unstored=unstored)
        except Exception as e:  # noqa: BLE001 - the push reraises after unaffected stages finish
            if errors is None:
                raise
            errors[stage_name] = e
            continue
        if row is not None:
            read[stage_name] = row
    return read


async def _push_rows(  # noqa: PLR0913 - the stores, the targets, and the listings read so far
    cache_dir: pathlib.Path,
    state_dir: pathlib.Path,
    remote: protocol.RemoteStorage,
    targets: list[str] | None,
    all_stages: dict[str, RegistryStageInfo],
    jobs: int,
    unstored: dict[str, bytes],
) -> dict[str, run_cache_mod.RowPush]:
    """Discover all selected stages (``_read_stage_rows``, adding to ``unstored`` each listing
    the cache lacks that one names), then push each one's row and objects through
    ``run_cache.push_stage``, the stages at once as ``run_cache.push_slots`` shares ``jobs``
    between them; a stage whose records cannot be read fails alone. The pushes are returned in
    ``row_stages`` order, and a discovery or push error is raised once every push has ended,
    the first stage's in that order."""
    stages = row_stages(targets, all_stages)
    discovery_errors = dict[str, Exception]()
    read = await asyncio.to_thread(
        _read_stage_rows,
        stages,
        all_stages,
        state_dir,
        cache_dir,
        unstored=unstored,
        errors=discovery_errors,
    )
    slots = run_cache_mod.push_slots(jobs)
    limiter = asyncio.Semaphore(slots.stages)

    async def push_one(stage_name: str) -> run_cache_mod.RowPush | None:
        async with limiter:
            row = read.get(stage_name)
            if row is None:
                return None
            return await run_cache_mod.push_stage(
                remote, cache_dir / "files", stage_name, row, jobs=slots.jobs
            )

    async with remote.one_client():
        results = await asyncio.gather(*map(push_one, stages), return_exceptions=True)
    pushed = dict[str, run_cache_mod.RowPush]()
    for stage_name, result in zip(stages, results, strict=True):
        if stage_name in discovery_errors:
            raise discovery_errors[stage_name]
        if isinstance(result, BaseException):
            raise result
        if result is not None:
            pushed[stage_name] = result
    return pushed


async def _push_objects(  # noqa: PLR0913 - the stores, the targets, and the listings read so far
    cache_dir: pathlib.Path,
    state_dir: pathlib.Path,
    remote: protocol.RemoteStorage,
    state_db: state_mod.StateDB,
    remote_name: str,
    targets: list[str] | None,
    jobs: int,
    callback: Callable[[int, int, str], None] | None,
    all_stages: dict[str, RegistryStageInfo] | None,
    templates: Mapping[str, MapTemplate] | None,
    unstored: dict[str, bytes],
) -> TransferSummary:
    """Push the objects of ``targets``, or every cached object, that the remote itself says it
    lacks (``_plan_push``), a directory listing the cache lacks from memory, read from its
    committed file into ``unstored``. Before any upload, the index entry of each object
    considered is made to agree with the remote's answer; then each object sent is recorded,
    none whose upload failed.
    """
    _t = metrics.start()
    hashes = _push_hashes(cache_dir, state_dir, targets, all_stages, templates, unstored)
    if not hashes:
        metrics.end("sync.push_async", _t)
        return TransferSummary(transferred=0, skipped=0, failed=0, errors=[])

    check_remote_url(state_db, remote_name, remote)
    # Read only to write what the remote's answer changes: it decides nothing
    indexed = state_db.remote_hashes_intersection(remote_name, hashes)
    plan = await _plan_push(cache_dir, hashes, remote, jobs, unstored)
    # Before any upload, so a push that stops part way leaves listed only what the remote held
    state_db.remote_hashes_remove(remote_name, plan["absent"] & indexed)
    state_db.remote_hashes_add(remote_name, plan["on_remote"] - indexed)
    results = (
        await remote.upload_batch(plan["upload"], concurrency=jobs, callback=callback)
        if plan["upload"]
        else []
    )

    transferred = [r for r in results if r["success"]]
    failed = [r for r in results if not r["success"]]

    state_db.remote_hashes_add(remote_name, [r["hash"] for r in transferred])
    errors = _unavailable_errors(remote_name, plan["unavailable"])
    errors += [r["error"] for r in failed if "error" in r]

    metrics.end("sync.push_async", _t)
    return TransferSummary(
        transferred=len(transferred),
        skipped=len(plan["on_remote"]),
        failed=len(failed) + len(plan["unavailable"]),
        errors=errors,
    )


async def _push_async(
    cache_dir: pathlib.Path,
    state_dir: pathlib.Path,
    remote: protocol.RemoteStorage,
    state_db: state_mod.StateDB,
    remote_name: str,
    targets: list[str] | None = None,
    jobs: int | None = None,
    callback: Callable[[int, int, str], None] | None = None,
    all_stages: dict[str, RegistryStageInfo] | None = None,
    *,
    templates: Mapping[str, MapTemplate] | None = None,
    run_cache: bool = False,
) -> PushSummary:
    """The objects (``_push_objects``), then, with ``run_cache``, the rows (``_push_rows``), else,
    with ``core.watch_undeclared`` on, what the runs that made each stage's result used
    (``used.push_all``), which a row's push sends itself (``run_cache.push_stage``):
    a directory listing the cache lacks is read from its committed file into memory, into one
    mapping both steps send it from, and never stored in the cache."""
    jobs = jobs if jobs is not None else config.get_remote_jobs()
    unstored = dict[str, bytes]()
    objects = await _push_objects(
        cache_dir,
        state_dir,
        remote,
        state_db,
        remote_name,
        targets,
        jobs,
        callback,
        all_stages,
        templates,
        unstored,
    )
    unsent = list[str]()
    if all_stages is not None and not run_cache and config.get_watch_undeclared():
        results = used.recorded(
            row_stages(targets, all_stages), all_stages, state_dir, cache_dir / "files"
        )
        unsent = await used.push_all(remote, results, cache_dir / "files", jobs)
    summary = PushSummary(
        transferred=objects["transferred"],
        skipped=objects["skipped"],
        failed=objects["failed"] + len(unsent),
        errors=objects["errors"] + unsent,
    )
    if run_cache:
        summary["rows"] = (
            {}
            if all_stages is None
            else await _push_rows(cache_dir, state_dir, remote, targets, all_stages, jobs, unstored)
        )
    return summary


def push(
    cache_dir: pathlib.Path,
    state_dir: pathlib.Path,
    remote: protocol.RemoteStorage,
    state_db: state_mod.StateDB,
    remote_name: str,
    targets: list[str] | None = None,
    jobs: int | None = None,
    callback: Callable[[int, int, str], None] | None = None,
    all_stages: dict[str, RegistryStageInfo] | None = None,
    *,
    templates: Mapping[str, MapTemplate] | None = None,
    run_cache: bool = False,
) -> PushSummary:
    """Push the objects of ``targets``, or every cached object, that the remote lacks, asking the
    remote itself about every one (``_push_objects``) and trusting no index entry. An object the
    remote lacks and the cache does not hold fails, naming it. ``templates`` are the pipeline's
    mapped stages (``get_target_hashes``).

    With ``run_cache`` (`pivot push --remote-run-cache`), then push the row of each stage of
    ``targets`` (every stage of ``all_stages`` with none) that has a lock: its objects, which the
    remote itself confirms again, trusting no index entry either, then its row
    (``run_cache.push_stage``); ``rows`` holds each stage's outcome."""
    return asyncio.run(
        _push_async(
            cache_dir,
            state_dir,
            remote,
            state_db,
            remote_name,
            targets,
            jobs,
            callback,
            all_stages,
            templates=templates,
            run_cache=run_cache,
        )
    )


def push_dry_run(
    cache_dir: pathlib.Path,
    state_dir: pathlib.Path,
    remote: protocol.RemoteStorage,
    remote_name: str,
    targets: list[str] | None = None,
    jobs: int | None = None,
    all_stages: dict[str, RegistryStageInfo] | None = None,
    *,
    templates: Mapping[str, MapTemplate] | None = None,
    run_cache: bool = False,
) -> PushDryRunSummary:
    """What ``push`` would do, uploading nothing and reading or writing no remote index entry:
    ``transferred`` counts the objects it would upload, ``failed`` and ``errors`` the objects
    it could not send, and, with ``run_cache``, ``rows`` the stages whose rows it would push and
    each whose row push would fail or leave the remote's row unreadable (``_rows_to_push``).

    It asks the remote itself about every object, as ``push`` does (``_plan_push``). The row step
    asks the remote itself too, as ``push``'s does, and reads the row already at each stage's key.
    A directory listing the cache lacks is read from its committed file into memory, as ``push``
    reads the listing it sends from memory, and counts as one it would upload unless the remote
    holds it; the row step
    checks a row that names it with those bytes. Reading a lock an older pivot wrote stores the
    listings it holds inline in the cache, creating the cache directory when there is none, as
    every command that reads such a lock does.
    """
    unstored = dict[str, bytes]()
    hashes = _push_hashes(cache_dir, state_dir, targets, all_stages, templates, unstored)
    summary = PushDryRunSummary(transferred=0, skipped=0, failed=0, errors=[])
    if hashes:
        plan = asyncio.run(
            _plan_push(
                cache_dir,
                hashes,
                remote,
                jobs if jobs is not None else config.get_remote_jobs(),
                unstored,
            )
        )
        summary = PushDryRunSummary(
            transferred=len(plan["upload"]),
            skipped=len(plan["on_remote"]),
            failed=len(plan["unavailable"]),
            errors=_unavailable_errors(remote_name, plan["unavailable"]),
        )
    if run_cache:
        summary["rows"] = (
            RowsToPush([], {})
            if all_stages is None
            else asyncio.run(
                _rows_to_push(
                    targets,
                    all_stages,
                    state_dir,
                    cache_dir,
                    remote,
                    jobs if jobs is not None else config.get_remote_jobs(),
                    unstored,
                )
            )
        )
    return summary


async def _rows_to_push(
    targets: list[str] | None,
    all_stages: dict[str, RegistryStageInfo],
    state_dir: pathlib.Path,
    cache_dir: pathlib.Path,
    remote: protocol.RemoteStorage,
    jobs: int,
    unstored: dict[str, bytes],
) -> RowsToPush:
    """What a push of the rows of ``targets`` (``row_stages``) would do, writing nothing. Each
    stage is read as ``push`` reads it (``_read_stage_rows``; ``unstored`` takes the bytes of each
    listing the cache lacks, which the push sends from memory), every stage before any is
    previewed, so a listing that any target or stage of the push names counts for every stage.
    Then each stage with a lock, with or without a row to push, is previewed as ``push`` would
    push it (``run_cache.preview_stage``: its objects asked of the remote and the cache, then the
    row at its key read and checked by the push's rules), the stages at once as
    ``run_cache.push_slots`` shares ``jobs`` between them. It would push the row of a stage with
    a lock and a local row at its lock's key that the preview names nothing of."""
    read = _read_stage_rows(
        row_stages(targets, all_stages), all_stages, state_dir, cache_dir, unstored=unstored
    )
    slots = run_cache_mod.push_slots(jobs)
    limiter = asyncio.Semaphore(slots.stages)
    files_dir = cache_dir / "files"
    previews = await asyncio.gather(
        *(
            _preview_stage(limiter, remote, files_dir, stage_name, row, slots.jobs)
            for stage_name, row in read.items()
        )
    )
    stages = list[str]()
    errors = dict[str, run_cache_mod.RowPush]()
    for (stage_name, row), named in zip(read.items(), previews, strict=True):
        if named is not None:
            errors[stage_name] = named
        elif isinstance(row, run_cache_mod.StageRow) and row.entry is not None:
            stages.append(stage_name)
    return RowsToPush(stages, errors)


async def _preview_stage(  # noqa: PLR0913 - the stage, the stores, and its share of the requests
    limiter: asyncio.Semaphore,
    remote: protocol.RemoteStorage,
    files_dir: pathlib.Path,
    stage_name: str,
    row: run_cache_mod.StageRow | run_cache_mod.RowPush,
    jobs: int,
) -> run_cache_mod.RowPush | None:
    """What a push of ``stage_name``'s ``row`` would name (``run_cache.preview_stage``, ``jobs``
    requests at once, from the cache at ``files_dir``), once ``limiter`` lets the stage go."""
    async with limiter:
        return await run_cache_mod.preview_stage(remote, files_dir, stage_name, row, jobs=jobs)


def _locked_stage_names(stages_dir: pathlib.Path) -> set[str]:
    """The stage of each lock file under ``stages_dir`` and its legacy counterpart
    (``state_dir_mod.other_stages_dir_for``), an instance of a mapped stage included
    (``lock.stage_lock_files``, which leaves out an entry that is no lock file or whose name
    cannot name a stage); ``lock.StageLock`` reads each from ``stages_dir``, the legacy one
    beside it."""
    names = set[str]()
    for scanned_dir in (stages_dir, state_dir_mod.other_stages_dir_for(stages_dir)):
        if scanned_dir is not None:
            names.update(lock.stage_lock_files(scanned_dir, disk.DISK))
    return names


def _pull_hashes(
    cache_dir: pathlib.Path,
    state_dir: pathlib.Path,
    targets: list[str] | None,
    all_stages: dict[str, RegistryStageInfo] | None,
    templates: Mapping[str, MapTemplate] | None,
    unlisted: dict[str, types.DirHash] | None = None,
    unstored: set[str] | None = None,
) -> set[str]:
    """The objects a pull of ``targets`` fetches when the cache lacks them: their objects
    (``get_target_hashes``, which adds each directory whose listing is not local to
    ``unlisted``, and to ``unstored`` a listing it would store).

    With no targets, what is committed on disk, read without loading or expanding a pipeline:
    the outputs and ``reads`` of every lock file in the stages directory of ``state_dir`` and
    its legacy counterpart (an instance of a mapped stage, and a stage the pipeline no longer
    has, included; every stage of a project keeps its lock there, since ``discovery`` refuses a
    stage whose own ``state_dir`` is not the project's), the path every ``.pvt`` file tracks (a
    stage's own member of its output left out, as ``pivot checkout`` leaves it), and, for each
    of those locks this pivot can read, the outputs its stage's lock records at git HEAD
    (``_head_output_blobs``). A metric, which git tracks, is named too and is on no remote. An
    object on the remote that none of these names is not fetched.

    Raises:
        UnknownTargetError: A target is not a stage, stage output or tracked path.
    """
    if targets:
        return get_target_hashes(
            targets,
            state_dir,
            all_stages=all_stages,
            cache_dir=cache_dir,
            templates=templates,
            unlisted=unlisted,
            unstored=unstored,
        )
    files_dir = cache_dir / "files"
    stages_dir = lock.get_stages_dir(state_dir)
    hashes = set[str]()
    locked = list[str]()
    for stage_name in sorted(_locked_stage_names(stages_dir)):
        # A lock an older pivot wrote holds its directory listings inline; reading it stores
        # them in the cache, in a dry run too, as every other lock read does, so the dry run
        # names the same files the pull fetches. The warning that the next lock write uses this
        # format belongs to the command that writes it; this walk reads a lock only to collect
        # its hashes, and reads the lock of a stage the pipeline no longer has, which is never
        # written again. A lock a newer pivot wrote reads as missing, with the warning that
        # says so, since its objects are then not fetched.
        stage_lock = lock.StageLock(stage_name, stages_dir)
        lock_data = stage_lock.read(cache_dir=files_dir, warn_old_format=False, foresee=None)
        if lock_data is None:
            continue
        locked.append(stage_name)
        for identity, out_hash in lock_data["output_hashes"].items():
            hashes |= blobs.output_blobs(
                out_hash,
                stage_lock,
                identity,
                files_dir,
                lock_data,
                unlisted=unlisted,
                unstored=unstored,
            )
        if "reads" in lock_data:
            hashes.update(lock_data["reads"])
    proj_root = project.get_project_root()
    skip = member_skip.own_member_skip(
        proj_root, all_stages or {}, state_dir, files_dir, refuse_unreadable_lock=True, foresee=None
    )
    tracked = track.discover_pvt_files(proj_root, skip=skip, view=disk.DISK, published=None)
    for data_path, pvt_data in tracked.items():
        hashes |= _tracked_blobs(
            pathlib.Path(data_path), pvt_data, files_dir, unlisted=unlisted, unstored=unstored
        )
    return hashes | _head_output_blobs(locked, files_dir, unlisted, unstored)


def _head_output_blobs(
    stage_names: list[str],
    files_dir: pathlib.Path,
    unlisted: dict[str, types.DirHash] | None,
    unstored: set[str] | None,
) -> set[str]:
    """The cache objects of the outputs each of ``stage_names``' locks records at git HEAD. A run
    since the last commit changes the workspace's lock, and ``pivot diff`` compares the
    workspace's outputs with git HEAD's, telling the user to run ``pivot fetch`` when the cache
    lacks HEAD's content: an untargeted fetch or pull gets it. A directory's listing is read
    from the lock itself (an older pivot's) or the cache, else its object is named alone and
    added to ``unlisted``, for the pull to fetch its files next. Without a lock at HEAD (no
    commit yet) this names nothing, and where the git history cannot be read (a state
    directory outside the project, a repository format this reader does not know) it warns and
    names nothing, leaving the rest of the transfer as it is.

    ``show.common`` is imported here, not at module level: it loads the whole ``show`` package
    and ``tabulate``, which every command that imports this module would otherwise pay for at
    startup, a pull or not."""
    from pivot.show import common as show_common

    try:
        committed_locks = show_common.read_lock_files_from_head(stage_names)
    except exceptions.ConfigError as e:
        logger.warning("Not fetching what git HEAD's locks record: %s", e)
        return set()
    hashes = set[str]()
    for at_head in committed_locks.values():
        if at_head is None:
            continue
        committed = at_head.committed
        for entry in committed.data["outs"]:
            inline = committed.listings.get(entry["key"])
            hashes |= blobs.blob_hashes(
                lock.entry_hash_info(entry),
                lambda record, inline=inline: (
                    inline
                    if inline is not None
                    else listing.read(None, record, files_dir, view=disk.DISK, published=None)
                ),
                files_dir,
                unlisted=unlisted,
                unstored=unstored,
            )
    return hashes


def _listed_files(unlisted: Mapping[str, types.DirHash], files_dir: pathlib.Path) -> set[str]:
    """The file objects named by each listing of ``unlisted`` the cache holds now that a pull's
    first round fetched it; a listing still missing, or not matching its hash, names none."""
    files = set[str]()
    for record in unlisted.values():
        try:
            members = listing.read(None, record, files_dir, view=disk.DISK, published=None)
        except (exceptions.ListingMissingError, exceptions.CorruptListingError):
            continue
        files.update(entry["hash"] for entry in members["files"])
    return files


async def _pull_async(
    cache_dir: pathlib.Path,
    state_dir: pathlib.Path,
    remote: protocol.RemoteStorage,
    state_db: state_mod.StateDB,
    remote_name: str,
    targets: list[str] | None = None,
    jobs: int | None = None,
    callback: Callable[[int, int, str], None] | None = None,
    all_stages: dict[str, RegistryStageInfo] | None = None,
    *,
    templates: Mapping[str, MapTemplate] | None = None,
    prefetched: frozenset[str] | None = None,
) -> TransferSummary:
    """Pull cache files from remote (async implementation)."""
    _t = metrics.start()
    prefetched = prefetched or frozenset[str]()
    jobs = jobs if jobs is not None else config.get_remote_jobs()

    check_remote_url(state_db, remote_name, remote)
    unlisted = dict[str, types.DirHash]()
    needed_hashes = _pull_hashes(cache_dir, state_dir, targets, all_stages, templates, unlisted)

    if not needed_hashes:
        metrics.end("sync.pull_async", _t)
        return TransferSummary(transferred=len(prefetched), skipped=0, failed=0, errors=[])

    local_hashes = get_local_cache_hashes(cache_dir)
    local_hashes -= damaged_locally(cache_dir, needed_hashes & local_hashes)
    # An untargeted pull asks only for the objects the remote lists: one neither the cache nor
    # the remote holds is no failure here, and checkout reports the file it cannot restore. A
    # targeted pull fails naming it.
    on_remote = None if targets else await remote.list_hashes()
    if on_remote is not None:
        needed_hashes -= needed_hashes - local_hashes - on_remote
    missing_locally = needed_hashes - local_hashes

    if not missing_locally:
        metrics.end("sync.pull_async", _t)
        return TransferSummary(
            transferred=len(prefetched),
            skipped=len(needed_hashes - prefetched),
            failed=0,
            errors=[],
        )

    files_dir = cache_dir / "files"
    items = list[tuple[str, pathlib.Path]]()
    for hash_ in missing_locally:
        cache_path = cache.get_cache_path(files_dir, hash_)
        items.append((hash_, cache_path))

    results = await remote.download_batch(items, concurrency=jobs, callback=callback, readonly=True)
    downloaded = set(missing_locally)
    if unlisted and any(r["success"] for r in results):
        # A directory whose listing was neither committed nor cached named only its listing
        # object; with the listing now cached, its files can be named and fetched. Only those
        # listings are read again: every other object was named in the first round.
        local_now = get_local_cache_hashes(cache_dir)
        named_now = _listed_files(unlisted, files_dir)
        if on_remote is not None:
            named_now -= named_now - local_now - on_remote
        second = sorted(named_now - needed_hashes - local_now)
        if second:
            needed_hashes |= named_now
            downloaded.update(second)
            results += await remote.download_batch(
                [(hash_, cache.get_cache_path(files_dir, hash_)) for hash_ in second],
                concurrency=jobs,
                callback=callback,
                readonly=True,
            )

    transferred = [r for r in results if r["success"]]
    failed = [r for r in results if not r["success"]]

    state_db.remote_hashes_add(remote_name, [r["hash"] for r in transferred])
    errors = [r["error"] for r in failed if "error" in r]

    metrics.end("sync.pull_async", _t)
    return TransferSummary(
        transferred=len(transferred) + len(prefetched),
        skipped=len(needed_hashes - downloaded - prefetched),
        failed=len(failed),
        errors=errors,
    )


def pull(
    cache_dir: pathlib.Path,
    state_dir: pathlib.Path,
    remote: protocol.RemoteStorage,
    state_db: state_mod.StateDB,
    remote_name: str,
    targets: list[str] | None = None,
    jobs: int | None = None,
    callback: Callable[[int, int, str], None] | None = None,
    all_stages: dict[str, RegistryStageInfo] | None = None,
    *,
    templates: Mapping[str, MapTemplate] | None = None,
    prefetched: frozenset[str] | None = None,
    used_stages: Callable[[], dict[str, RegistryStageInfo]] | None = None,
) -> TransferSummary:
    """Pull from remote storage the objects of ``targets`` the cache lacks (and, with
    ``core.watch_undeclared`` on, what the run that made the result of each stage of
    ``row_stages`` used, ``used.pull_all``), or with no targets
    those of every committed lock file, every tracked path, and the locks at git HEAD of the
    stages whose lock on disk this pivot can read (``_pull_hashes``). ``templates`` are the
    pipeline's mapped stages, read for ``targets`` only (``get_target_hashes``). ``prefetched``
    are the objects this command downloaded before the pull (``fetch_objects``: listings mapped
    stages expand over); the summary counts them transferred, never skipped. ``used_stages``
    gives, once the objects came, the stages whose records come in place of ``all_stages``: with
    no targets, the instances of each mapped stage, which a listing that came can first name."""
    summary = asyncio.run(
        _pull_async(
            cache_dir,
            state_dir,
            remote,
            state_db,
            remote_name,
            targets,
            jobs,
            callback,
            all_stages,
            templates=templates,
            prefetched=prefetched,
        )
    )
    if not config.get_watch_undeclared():
        return summary
    stages = all_stages if used_stages is None else used_stages()
    if stages is not None:
        object_root = cache_dir / "files"
        results = used.recorded(row_stages(targets, stages), stages, state_dir, object_root)
        jobs = jobs if jobs is not None else config.get_remote_jobs()
        missed = asyncio.run(used.pull_all(remote, results, object_root, jobs))
        summary["failed"] += len(missed)
        summary["errors"] += missed
    return summary


async def _held_by(remote: protocol.RemoteStorage, hashes: set[str], jobs: int) -> set[str]:
    """The objects of ``hashes`` the remote holds."""
    if not hashes:
        return set()
    existence = await remote.bulk_exists(sorted(hashes), concurrency=jobs)
    return {hash_ for hash_, exists in existence.items() if exists}


async def _read_remote_listings_async(
    remote: protocol.RemoteStorage,
    records: Mapping[str, types.DirHash],
    jobs: int,
    *,
    recorded_by: Mapping[str, str] | None = None,
) -> tuple[dict[str, listing.DirListing], list[str]]:
    listings = dict[str, listing.DirListing]()
    if not records:
        return listings, []
    words: Mapping[str, str] = {} if recorded_by is None else recorded_by
    ordered = sorted(records)
    results, read = await run_cache_mod.read_listings(
        remote,
        {hash_: [records[hash_]] for hash_ in ordered},
        {hash_: words.get(hash_, listing.LOCK_OR_PVT_RECORDS) for hash_ in ordered},
        jobs,
    )
    errors = [r["error"] for r in results if not r["success"] and "error" in r]
    for hash_, record in records.items():
        if hash_ not in read:
            continue
        members = read[hash_].members(record)
        if isinstance(members, exceptions.CorruptListingError):
            errors.append(str(members))
        else:
            listings[hash_] = members
    return listings, errors


def read_remote_listings(
    remote: protocol.RemoteStorage,
    records: Mapping[str, types.DirHash],
    jobs: int | None = None,
    *,
    recorded_by: Mapping[str, str] | None = None,
) -> tuple[dict[str, listing.DirListing], list[str]]:
    """The directory listings at ``records`` (by hash), read from the remote into memory,
    checked against their records, and dropped: nothing is written to disk, the cache or the
    remote index (a dry run's read). Returns those read, and why each other one was not. A
    hash, count or size refusal uses the words ``recorded_by`` holds at the directory's hash
    (``listing.RUN_CACHE_ROW_RECORDS`` for a row's). A hash it lacks, or no mapping, keeps
    ``listing.LOCK_OR_PVT_RECORDS``."""
    return asyncio.run(
        _read_remote_listings_async(
            remote,
            records,
            jobs if jobs is not None else config.get_remote_jobs(),
            recorded_by=recorded_by,
        )
    )


async def _pull_dry_run_async(
    cache_dir: pathlib.Path,
    state_dir: pathlib.Path,
    remote: protocol.RemoteStorage,
    remote_name: str,
    targets: list[str] | None,
    jobs: int,
    all_stages: dict[str, RegistryStageInfo] | None,
    templates: Mapping[str, MapTemplate] | None,
    listed: set[str] | None,
) -> TransferSummary:
    unlisted = dict[str, types.DirHash]()
    unstored = set[str]()
    needed = _pull_hashes(cache_dir, state_dir, targets, all_stages, templates, unlisted, unstored)
    # A listing the pull would store from its committed file is not stored, and counts as local.
    local = get_local_cache_hashes(cache_dir)
    local = (local - damaged_locally(cache_dir, needed & local)) | unstored
    missing = needed - local
    if targets:
        listed = None
        on_remote = await _held_by(remote, missing, jobs)
    else:
        # An untargeted pull asks only for the objects the remote lists (``_pull_async``)
        listed = listed if listed is not None else await remote.list_hashes()
        on_remote = missing & listed
        needed -= missing - on_remote
        missing = on_remote
    # A directory whose listing is neither committed nor cached names its listing object alone;
    # the pull fetches that listing, then the files it names, so they are counted too.
    listings, _ = await _read_remote_listings_async(
        remote, {hash_: record for hash_, record in unlisted.items() if hash_ in on_remote}, jobs
    )
    files = {entry["hash"] for members in listings.values() for entry in members["files"]}
    extra = files - needed - local
    if listed is not None:
        extra &= listed
    needed |= extra
    missing |= extra
    on_remote |= extra if listed is not None else await _held_by(remote, extra, jobs)
    absent = sorted(missing - on_remote)
    return TransferSummary(
        transferred=len(on_remote),
        skipped=len(needed - missing),
        failed=len(absent),
        errors=[f"Cannot fetch {hash_}: remote '{remote_name}' lacks it" for hash_ in absent],
    )


def pull_dry_run(
    cache_dir: pathlib.Path,
    state_dir: pathlib.Path,
    remote: protocol.RemoteStorage,
    remote_name: str,
    targets: list[str] | None = None,
    jobs: int | None = None,
    all_stages: dict[str, RegistryStageInfo] | None = None,
    *,
    templates: Mapping[str, MapTemplate] | None = None,
    listed: set[str] | None = None,
) -> TransferSummary:
    """What ``pull`` would download, downloading nothing into the cache and leaving the remote
    index as it is: ``transferred`` counts the objects the cache lacks and the remote holds,
    the files of a listing only the remote holds included (read into memory and
    dropped), and ``failed`` and ``errors`` the objects of ``targets`` the remote lacks too.
    Without targets, a referenced object the remote does not list is neither counted nor
    failed, as ``pull`` leaves it for checkout; ``listed`` is the remote's objects the cache
    lacks when the caller has listed them already (``compare_status``'s ``remote_only``), else
    the remote is listed here. A directory listing ``pull`` would store in the cache from its
    committed file is not stored, and counts as the cache's. Reading a lock an older pivot
    wrote stores the listings it holds inline in the cache, creating the cache directory when
    there is none, as every command that reads such a lock does."""
    return asyncio.run(
        _pull_dry_run_async(
            cache_dir,
            state_dir,
            remote,
            remote_name,
            targets,
            jobs if jobs is not None else config.get_remote_jobs(),
            all_stages,
            templates,
            listed,
        )
    )


async def _fetch_objects_async(
    cache_dir: pathlib.Path,
    remote: protocol.RemoteStorage,
    state_db: state_mod.StateDB,
    remote_name: str,
    hashes: set[str],
    jobs: int | None,
) -> tuple[TransferSummary, frozenset[str]]:
    check_remote_url(state_db, remote_name, remote)
    files_dir = cache_dir / "files"
    local = get_local_cache_hashes(cache_dir)
    missing = sorted((hashes - local) | damaged_locally(cache_dir, hashes & local))
    if not missing:
        return TransferSummary(transferred=0, skipped=len(hashes), failed=0, errors=[]), frozenset()
    results = await remote.download_batch(
        [(hash_, cache.get_cache_path(files_dir, hash_)) for hash_ in missing],
        concurrency=jobs if jobs is not None else config.get_remote_jobs(),
        readonly=True,
    )
    transferred = frozenset(r["hash"] for r in results if r["success"])
    state_db.remote_hashes_add(remote_name, transferred)
    summary = TransferSummary(
        transferred=len(transferred),
        skipped=len(hashes) - len(missing),
        failed=len(results) - len(transferred),
        errors=[r["error"] for r in results if not r["success"] and "error" in r],
    )
    return summary, transferred


def fetch_objects(
    cache_dir: pathlib.Path,
    remote: protocol.RemoteStorage,
    state_db: state_mod.StateDB,
    remote_name: str,
    hashes: set[str],
    jobs: int | None = None,
) -> tuple[TransferSummary, frozenset[str]]:
    """Download the cache objects at ``hashes`` the cache lacks, and nothing else: a
    directory's listing, so a pull can name its files (and expand a mapped stage over them)
    before it fetches any. Returns the summary and the hashes downloaded, for the pull that
    follows to count (``pull``'s ``prefetched``)."""
    return asyncio.run(_fetch_objects_async(cache_dir, remote, state_db, remote_name, hashes, jobs))


def create_remote_from_name(name: str | None = None) -> tuple[protocol.RemoteStorage, str]:
    """Open the configured remote by name (default if None). Returns (remote, name)."""
    url = remote_config.get_remote_url(name)
    resolved_name = name
    if resolved_name is None:
        resolved_name = remote_config.get_default_remote()
        if resolved_name is None:
            remotes = remote_config.list_remotes()
            if len(remotes) == 1:
                resolved_name = next(iter(remotes.keys()))
            else:
                raise exceptions.RemoteNotFoundError("Could not determine remote name")

    return protocol.open_remote(url), resolved_name
