from __future__ import annotations

import asyncio
import functools
import pathlib
from typing import TYPE_CHECKING, Literal, NotRequired, TypedDict

import click

from pivot import config, display, exceptions, project, registry, types
from pivot import skip as skip_mod
from pivot import state_dir as state_dir_mod
from pivot import status as status_mod
from pivot.cli import completion, console
from pivot.cli import decorators as cli_decorators
from pivot.cli import helpers as cli_helpers
from pivot.remote import config as remote_config
from pivot.remote import sync as transfer
from pivot.storage import cache, disk, listing, lock, ownership, track, workspace
from pivot.types import HashInfo, LockData, PipelineStatus, PipelineStatusInfo, is_dir_hash

if TYPE_CHECKING:
    from collections.abc import Callable

    from pivot.remote import protocol

    # The project's tracked files by data path (``track.discover_pvt_files``), read when first
    # asked for, and once for all of verify's own checks (the status explanations verify reads
    # scan once more, in ``status``)
    TrackedFiles = Callable[[], dict[str, track.PvtData]]


def _project_tracked_files(skip: track.PvtSkip | None) -> TrackedFiles:
    """The project's tracked files, scanned for ``.pvt`` files once, when first asked for.
    ``skip`` leaves out a stage's own ``*.pvt`` member of its output, which tracks nothing."""

    @functools.cache
    def read() -> dict[str, track.PvtData]:
        unreadable = list[tuple[pathlib.Path, str]]()
        tracked = track.discover_pvt_files(
            project.get_project_root(),
            skip=skip,
            unreadable=unreadable,
            view=disk.DISK,
            published=None,
        )
        track.refuse_unreadable_pvt_files(
            unreadable,
            tracked,
            config.locate_cache_dir() / "files",
            view=disk.DISK,
            published=cache.Published(config.locate_cache_dir() / "files"),
        )
        return tracked

    return read


VerifyStatus = Literal["passed", "failed"]


class StageVerifyInfo(TypedDict):
    """Verification info for a single stage, or for a tracked directory whose committed listing
    verify refuses (named by its path)."""

    name: str
    status: VerifyStatus
    reason: str
    missing_files: list[str]
    unknown: NotRequired[list[str]]  # as `StageExplanation`'s, of a stage that passed
    excused: NotRequired[list[str]]  # as `StageExplanation`'s


class VerifyOutput(TypedDict):
    """JSON output structure for verify command."""

    passed: bool
    stages: list[StageVerifyInfo]


def _object_hashes(
    path: str,
    hash_info: HashInfo,
    committed: pathlib.Path | None,
    files_dir: pathlib.Path,
    stores: lock.ForeseenStores,
) -> dict[str, str]:
    """The cache objects an output or dependency at ``path`` needs, by workspace path.

    A directory needs its listing object (keyed by the directory's path) and each file's
    object, named by its listing (``committed``, read through the walk's view, else the cache's
    object, as the walk's model of the cache gives it: ``stores``). A committed listing that does
    not hash to its record, or cannot be read, is refused (CorruptListingError, naming it): a
    fresh clone would have no cache to restore from.
    """
    result = {path: hash_info["hash"]}
    if not is_dir_hash(hash_info):
        return result
    try:
        members = listing.read(
            committed,
            hash_info,
            files_dir,
            view=stores.view,
            on_stale=listing.OnStale.REFUSE,
            published=stores.published,
        )
    except exceptions.ListingMissingError:
        return result
    for entry in members["files"]:
        result[str(pathlib.Path(path) / entry["relpath"])] = entry["hash"]
    return result


def _check_tracked_listing(
    data_path: pathlib.Path,
    pvt_data: track.PvtData | None,
    files_dir: pathlib.Path,
    published: cache.Published,
) -> None:
    """Refuse a tracked directory's committed ``.pvt.listing`` that does not hash to its
    ``.pvt``'s record (``pvt_data``) or cannot be read (CorruptListingError, naming it), the
    ``.pvt`` and listing read as the run's start reads them at its step 4: verify's walk predicts
    a run that restores nothing there, so the workspace with nothing removed
    (``workspace.Foreseen.empty()``), and the cache as the walk's model of it gives it
    (``published``)."""
    if pvt_data is None or "nfiles" not in pvt_data:
        return
    try:
        track.tracked_members(
            data_path,
            pvt_data,
            files_dir,
            on_stale=listing.OnStale.REFUSE,
            published=published,
            view=workspace.Foreseen.empty(),
        )
    except exceptions.ListingMissingError:
        return


def _tracked_listing_failures(
    files_dir: pathlib.Path, tracked_files: TrackedFiles, published: cache.Published
) -> list[StageVerifyInfo]:
    """A failed result, named by its path, for each tracked directory in the project whose
    committed ``.pvt.listing`` cannot be used (``_check_tracked_listing``), whether or not a
    stage reads it: a fresh clone would have no cache to restore it from. ``tracked_files``
    leaves out a stage's own ``*.pvt`` member of its output, which tracks nothing and whose
    directory a restore of that output reads from the lock's listing."""
    project_root = project.get_project_root()
    failures = list[StageVerifyInfo]()
    for path, pvt_data in sorted(tracked_files().items()):
        try:
            _check_tracked_listing(pathlib.Path(path), pvt_data, files_dir, published)
        except exceptions.CorruptListingError as e:
            failures.append(
                StageVerifyInfo(
                    name=project.to_relative_path(path, project_root),
                    status="failed",
                    reason=e.with_remedy(),
                    missing_files=[],
                )
            )
    return failures


def _tracked_input_objects(
    input_path: str,
    tracked: dict[str, track.PvtData],
    files_dir: pathlib.Path,
    published: cache.Published,
) -> dict[str, str]:
    """The cache objects that restore the tracked data holding the pipeline input at
    ``input_path`` (project-relative), by workspace path: every tracked file or directory at,
    under or above it, a directory's listing object and each file it lists, each listing read as
    ``_check_tracked_listing`` reads it.

    These are what pull fetches for the input (``sync.get_target_hashes``) and what checkout
    restores it from. The lock's dependency hash of a directory input leaves out what
    ``.pivotignore`` names, and its listing object is written only to the cache of the machine
    that ran the stage; it is derived from the whole listing wherever it is needed
    (``WorkspaceStore.recorded_input_hash``), so it is never required from a remote. Imports
    are left out, as pull leaves them out. Raises CorruptListingError for a ``.pvt.listing``
    that cannot be used.
    """
    target = pathlib.PurePosixPath(input_path)
    objects = dict[str, str]()
    for data_path, pvt_data in tracked.items():
        if track.is_import(pvt_data):
            continue
        relpath = pathlib.PurePosixPath(project.to_relative_path(data_path))
        if not (relpath.is_relative_to(target) or target.is_relative_to(relpath)):
            continue
        record = track.pvt_to_hash_info(pvt_data)
        objects[str(relpath)] = record["hash"]
        if not is_dir_hash(record):
            continue
        try:
            members = track.tracked_members(
                pathlib.Path(data_path),
                pvt_data,
                files_dir,
                on_stale=listing.OnStale.REFUSE,
                published=published,
                view=workspace.Foreseen.empty(),
            )
        except exceptions.ListingMissingError:
            continue
        for entry in members["files"]:
            objects[str(relpath / entry["relpath"])] = entry["hash"]
    return objects


def _get_stage_lock_hashes(
    stage_name: str, tracked_files: TrackedFiles, stores: lock.ForeseenStores
) -> tuple[dict[str, str], dict[str, str]]:
    """Get output and dep cache-object hashes from a stage's lock file and listings.

    Returns (output_hashes, dep_hashes) where each is {path: hash}.

    For both outputs and deps, a directory contributes its listing object and its files. A
    directory input held by tracked data contributes what restores that data instead
    (``_tracked_input_objects``, over ``tracked_files``); a directory input `pivot import`
    wrote has its ``.pvt.listing`` checked, its ``.pvt`` read as the run reads it once its writes
    ran (``ownership.read_sidecar``). Non-cached outputs (e.g. Metric with cache=False) are
    excluded — they are git-tracked, not in cache. Raises CorruptListingError, naming the file,
    for a listing that cannot be used. Each lock and committed listing is read with ``stores``,
    the walk's: through its view, as the run's writes leave the workspace, and each listing from
    its model of the cache (``lock.ForeseenStores.published``).
    """
    stage_info = cli_helpers.get_stage(stage_name)
    default_state_dir = config.locate_state_dir()
    state_dir = registry.get_stage_state_dir(stage_info, default_state_dir)
    files_dir = config.locate_cache_dir() / "files"
    stage_lock = lock.StageLock(stage_name, lock.get_stages_dir(state_dir))
    lock_data = stage_lock.read(cache_dir=files_dir, foresee=stores)
    if lock_data is None:
        return {}, {}

    # Filter non-cached outputs — they're git-tracked, not in cache
    workspace_store = cli_helpers.get_workspace_store()
    output_refs = {types.identity_key(out.identity): out for out in stage_info["outs"]}
    cached_identity_keys = {
        identity_key
        for identity_key, out in output_refs.items()
        if out.tag is not types.ArtifactTag.METRIC
    }
    output_hashes = dict[str, str]()
    for identity, hash_info in lock_data["output_hashes"].items():
        identity_key = types.identity_key(identity)
        if identity_key in cached_identity_keys:
            if workspace_store is not None and identity_key in output_refs:
                display_path = workspace_store.resolve_display_path(output_refs[identity_key])
                resolved_path = project.to_relative_path(display_path)
            else:
                resolved_path = identity_key
            output_hashes.update(
                _object_hashes(
                    resolved_path,
                    hash_info,
                    lock.committed_listing(lock_data, stage_lock.output_listing_path(identity)),
                    files_dir,
                    stores,
                )
            )

    # Key deps by workspace path: upstream stage outputs at their output path,
    # raw inputs at their input binding (data/raw/<name> by default). A producer's listing is
    # read beside the producer's own lock, which alone says whether that file is its listing.
    all_stages = cli_helpers.get_all_stages()
    dep_refs = {ref.identity: ref for ref in stage_info["deps"].values()}
    producer_locks = dict[str, tuple[lock.StageLock, LockData | None]]()
    dep_hashes = dict[str, str]()
    for identity, hash_info in lock_data["dep_hashes"].items():
        ref = dep_refs.get(identity)
        if workspace_store is None or ref is None:
            dep_hashes[types.identity_key(identity)] = hash_info["hash"]
            continue
        if identity.producer in all_stages:
            dep_path = workspace_store.resolve_display_path(ref)
            committed = None
            if is_dir_hash(hash_info):
                if identity.producer not in producer_locks:
                    producer_dir = lock.get_stages_dir(
                        registry.get_stage_state_dir(
                            all_stages[identity.producer], default_state_dir
                        )
                    )
                    producer_lock = lock.StageLock(identity.producer, producer_dir)
                    producer_locks[identity.producer] = (
                        producer_lock,
                        producer_lock.read(cache_dir=files_dir, foresee=stores),
                    )
                producer_lock, producer_data = producer_locks[identity.producer]
                committed = producer_lock.output_listing_path(identity)
                if producer_data is not None:
                    committed = lock.committed_listing(producer_data, committed)
        else:
            dep_path = workspace_store.checkout(ref)
            if is_dir_hash(hash_info):
                restore_objects = _tracked_input_objects(
                    project.to_relative_path(dep_path),
                    tracked_files(),
                    files_dir,
                    stores.published,
                )
                if restore_objects:
                    dep_hashes.update(restore_objects)
                    continue
            committed = lock.committed_listing(
                lock_data,
                stage_lock.input_listing_path(workspace_store.input_relpath(ref)),
            )
            if is_dir_hash(hash_info):
                data_path = project.normalize_path(dep_path)
                _check_tracked_listing(
                    data_path,
                    ownership.read_sidecar(
                        track.get_pvt_path(data_path), stores.published, stores.view
                    ),
                    files_dir,
                    stores.published,
                )
        dep_hashes.update(
            _object_hashes(
                project.to_relative_path(dep_path),
                hash_info,
                committed,
                files_dir,
                stores,
            )
        )

    return output_hashes, dep_hashes


def _get_stage_missing_workspace_files(
    stage_name: str,
    project_root: pathlib.Path,
    tracked_files: TrackedFiles,
    stores: lock.ForeseenStores,
    view: state_dir_mod.View,
) -> list[str]:
    """Get output workspace files that are missing for a non-stale stage, read through ``view``
    (``_verify_stages``), its lock read with the walk's ``stores``.

    Returns list of relative paths for output files that don't exist there.
    Excludes metric outputs (git-tracked, not workspace files).
    """
    output_hashes, _ = _get_stage_lock_hashes(stage_name, tracked_files, stores)
    missing = list[str]()
    for rel_path in output_hashes:
        if not state_dir_mod.exists(view, project_root / rel_path):
            missing.append(rel_path)
    return missing


def _get_stage_misplaced_directory_outputs(stage_name: str, view: state_dir_mod.View) -> list[str]:
    """Get the paths of a stage's directory outputs that hold something other than a directory,
    read through ``view`` (``_verify_stages``).

    ``pivot commit`` records whatever sits at an output's path, so a file there can carry a
    valid lock and cache entry while every consumer of the directory fails to read it.
    """
    stage_info = cli_helpers.get_stage(stage_name)
    workspace_store = cli_helpers.require_workspace_store()
    misplaced = list[str]()
    for out in stage_info["outs"]:
        if out.tag is not types.ArtifactTag.DIRECTORY:
            continue
        path = workspace_store.resolve_display_path(out)
        if state_dir_mod.exists(view, path) and not state_dir_mod.is_dir_lenient(view, path):
            misplaced.append(project.to_relative_path(path))
    return misplaced


def _get_stage_missing_hashes(
    stage_name: str,
    local_hashes: set[str],
    allow_missing: bool,
    project_root: pathlib.Path,
    tracked_files: TrackedFiles,
    stores: lock.ForeseenStores,
) -> dict[str, list[str]]:
    """Get hashes missing from local cache for a stage.

    Returns {hash: [paths]} for hashes not in local cache.
    When allow_missing=True, also includes deps missing locally: absent from the workspace, read
    through the walk's view (``stores``), and from the cache.
    """
    output_hashes, dep_hashes = _get_stage_lock_hashes(stage_name, tracked_files, stores)
    hash_to_paths = dict[str, list[str]]()
    named = {*output_hashes.values(), *(dep_hashes.values() if allow_missing else ())}
    damaged = transfer.damaged_locally(
        config.locate_cache_dir(), (named & local_hashes) - stores.published.objects
    )

    # Check outputs: must be in local cache or (with allow_missing) on remote
    for path, hash_val in output_hashes.items():
        if hash_val not in local_hashes or hash_val in damaged:
            hash_to_paths.setdefault(hash_val, []).append(path)

    # Check deps only when allow_missing: must exist in the workspace OR in cache OR on remote
    if allow_missing:
        for path, hash_val in dep_hashes.items():
            # Skip if file exists in the workspace
            if state_dir_mod.exists(stores.view, project_root / path):
                continue
            # Skip if hash is in local cache (can be restored)
            if hash_val in local_hashes and hash_val not in damaged:
                continue
            # File missing from disk and cache - need to check remote
            hash_to_paths.setdefault(hash_val, []).append(path)
        info = cli_helpers.get_stage(stage_name)
        stage_dir = registry.get_stage_state_dir(info, config.locate_state_dir())
        record = lock.StageLock(stage_name, lock.get_stages_dir(stage_dir)).read(
            cache_dir=config.locate_cache_dir() / "files", foresee=stores
        )
        if record is not None and "reads" in record:
            for content_hash in record["reads"]:
                if content_hash not in local_hashes:
                    hash_to_paths.setdefault(content_hash, []).append(content_hash)

    return hash_to_paths


def _create_remote_if_needed(allow_missing: bool) -> protocol.RemoteStorage | None:
    """Create remote connection if allow_missing mode requires it."""
    if not allow_missing:
        return None

    remotes = remote_config.list_remotes()
    if not remotes:
        raise exceptions.RemoteNotConfiguredError(
            "No remotes configured. --allow-missing requires a remote to check for files."
        )

    try:
        remote, _ = transfer.create_remote_from_name(None)
    except exceptions.RemoteError:
        raise
    except Exception as e:
        # pivot's own error: its cause keeps the library's text, as before
        raise exceptions.RemoteError(f"Failed to create remote connection: {e}") from e
    return remote


def _status_from_explanations(
    explanations: list[types.StageExplanation], *, allow_missing: bool = False
) -> list[PipelineStatusInfo]:
    """Convert rich explanations to verification status, retaining changed dep identities. A
    stage that will run (``will_run``) is stale, one whose step failed with its error, whatever
    outcome it keeps: the run fails it."""
    statuses = list[PipelineStatusInfo]()
    for explanation in explanations:
        assert "outcome" in explanation, "verify consumes walked stage decisions"
        reason = explanation["reason"]
        taken = not explanation["will_run"]
        resolved_by_row = taken and explanation["outcome"] == "run_cache"
        current = (taken and explanation["outcome"] in ("skip", "restore")) or (
            allow_missing
            and explanation["outcome"] == "run"
            and "recovery" in explanation
            and explanation["recovery"] in (types.Recovery.PULL_OUTPUTS, types.Recovery.PULL_READS)
        )
        if resolved_by_row:
            # A row restores the stage and replaces its lock: say what the lock does not match
            reason = skip_mod.lock_change_reason(explanation) or reason
        if reason == "Input dependencies changed" and explanation["dep_changes"]:
            changed = ", ".join(
                types.identity_key(change["identity"]) for change in explanation["dep_changes"]
            )
            reason = f"{reason}: {changed}"
        if resolved_by_row:
            reason = f"Lock does not match: {reason}"
        status = PipelineStatusInfo(
            name=explanation["stage_name"],
            status=PipelineStatus.CACHED if current else PipelineStatus.STALE,
            reason=reason,
            upstream_stale=explanation["upstream_stale"],
        )
        if current and "unknown" in explanation:
            status["unknown"] = explanation["unknown"]
        if "excused" in explanation:
            status["excused"] = explanation["excused"]
        statuses.append(status)
    return statuses


def _verify_stages(
    pipeline_status: list[PipelineStatusInfo],
    cache_dir: pathlib.Path,
    allow_missing: bool,
    tracked_files: TrackedFiles,
    stores: lock.ForeseenStores,
    unrestored: state_dir_mod.View,
) -> tuple[bool, list[StageVerifyInfo]]:
    """Verify all stages and return pass/fail status with details.

    Batches all remote existence checks into a single call for performance. The local cache
    holds what it holds on disk and each object the walk's model of the cache adds
    (``stores.published``): the listings a lock an older pivot wrote holds inline, which the
    run's read of that lock stores. Each stage's outputs are read through ``unrestored``, the
    walk's view before any restore of a stage (``WalkResult.unrestored``), so an output its own
    restore must bring back is missing.
    """
    remote = _create_remote_if_needed(allow_missing)
    local_hashes = transfer.get_local_cache_hashes(cache_dir) | stores.published.objects
    project_root = project.get_project_root()

    # Phase 1: Collect missing hashes from all non-stale stages. A listing that cannot be used
    # fails its own stage, naming the file, and no other.
    stage_hash_to_paths = dict[str, dict[str, list[str]]]()
    listing_problems = dict[str, str]()
    all_missing_hashes = set[str]()

    for stage_info in pipeline_status:
        if stage_info["status"] == PipelineStatus.STALE:
            continue
        try:
            hash_to_paths = _get_stage_missing_hashes(
                stage_info["name"],
                local_hashes,
                allow_missing,
                project_root,
                tracked_files,
                stores,
            )
        except exceptions.CorruptListingError as e:
            listing_problems[stage_info["name"]] = e.with_remedy()
            continue
        stage_hash_to_paths[stage_info["name"]] = hash_to_paths
        all_missing_hashes.update(hash_to_paths.keys())

    # Phase 2: Single batched remote existence check for all hashes
    remote_exists = dict[str, bool]()
    if all_missing_hashes and remote is not None:
        try:
            remote_exists = asyncio.run(remote.bulk_exists(list(all_missing_hashes)))
        except exceptions.RemoteError:
            raise
        except Exception as e:
            raise exceptions.RemoteError(f"Failed to check remote existence: {e}") from e

    # Phase 3: Build results using cached remote existence info
    results = list[StageVerifyInfo]()

    for stage_info in pipeline_status:
        stage_name = stage_info["name"]

        # Stale stages always fail
        if stage_info["status"] == PipelineStatus.STALE:
            results.append(
                StageVerifyInfo(
                    name=stage_name,
                    status="failed",
                    reason=stage_info["reason"] or "Stage is stale",
                    missing_files=[],
                )
            )
            continue

        misplaced = _get_stage_misplaced_directory_outputs(stage_name, unrestored)
        if misplaced:
            results.append(
                StageVerifyInfo(
                    name=stage_name,
                    status="failed",
                    reason=f"Not a directory, but a directory output: {', '.join(misplaced)}",
                    missing_files=[],
                )
            )
            continue

        if stage_name in listing_problems:
            results.append(
                StageVerifyInfo(
                    name=stage_name,
                    status="failed",
                    reason=listing_problems[stage_name],
                    missing_files=[],
                )
            )
            continue

        hash_to_paths = stage_hash_to_paths[stage_name]

        # Determine missing files based on mode
        if not hash_to_paths:
            missing_files = list[str]()
        elif allow_missing and remote is not None:
            # With allow_missing, only files absent from remote are truly missing
            missing_files = [
                path
                for hash_val, paths in hash_to_paths.items()
                if not remote_exists.get(hash_val, False)
                for path in paths
            ]
        else:
            # Without allow_missing, all locally missing hashes are failures
            missing_files = [p for paths in hash_to_paths.values() for p in paths]
        # Check workspace output files exist, as the run's writes leave the workspace (even if
        # hash is in cache). This catches the case where outputs were deleted from the workspace,
        # or the run removes them before the stage, but the hash is still in the local cache.
        if not missing_files and not allow_missing:
            missing_workspace = _get_stage_missing_workspace_files(
                stage_name, project_root, tracked_files, stores, unrestored
            )
            if missing_workspace:
                missing_files = missing_workspace

        # Create result based on whether any files are missing
        if missing_files:
            results.append(
                StageVerifyInfo(
                    name=stage_name,
                    status="failed",
                    reason=f"Missing files: {', '.join(missing_files)}",
                    missing_files=missing_files,
                )
            )
        else:
            result = StageVerifyInfo(name=stage_name, status="passed", reason="", missing_files=[])
            if "unknown" in stage_info:
                result["unknown"] = stage_info["unknown"]
            results.append(result)

    for stage_info, result in zip(pipeline_status, results, strict=True):
        if "excused" in stage_info:
            result["excused"] = stage_info["excused"]
    all_passed = all(r["status"] == "passed" for r in results)
    return all_passed, results


def _output_text(passed: bool, results: list[StageVerifyInfo], quiet: bool) -> None:
    """Output verification results as formatted text."""
    if quiet:
        return

    click.echo("Verification passed" if passed else "Verification failed")
    click.echo()
    for stage in results:
        status_icon = "✓" if stage["status"] == "passed" else "✗"
        click.echo(f"  {status_icon} {display.escape_control(stage['name'])}: {stage['status']}")
        if stage["reason"]:
            shown = display.safe_line(stage["reason"])
            click.echo(f"      {shown}")
    unknown = [stage["unknown"] for stage in results if "unknown" in stage]
    notes = display.noted_lines(stage["excused"] for stage in results if "excused" in stage)
    if unknown or notes:
        click.echo()
    for line in (*console.not_known_lines(unknown, "passed"), *notes):
        click.echo(line)


def _output_json(passed: bool, results: list[StageVerifyInfo]) -> None:
    """Output verification results as JSON."""
    output = VerifyOutput(
        passed=passed,
        stages=[
            {**stage, "reason": display.redact_url_credentials(stage["reason"])}
            for stage in results
        ],
    )
    click.echo(display.to_json(output, indent=2))


@cli_decorators.pivot_command(allow_all=True, refuse_unusable_state_dir=True)
@click.argument("stages", nargs=-1, shell_complete=completion.complete_stages)
@click.option("--allow-missing", is_flag=True, help="Allow missing local files if on remote")
@click.option("--json", "output_json", is_flag=True, help="Output as JSON")
@click.pass_context
def verify(
    ctx: click.Context,
    stages: tuple[str, ...],
    allow_missing: bool,
    output_json: bool,
) -> None:
    """Verify pipeline was reproduced and outputs are available.

    Checks that all stages are cached (code, params, deps match lock files)
    and output files exist locally or on remote. With no stage named, it also
    checks that every tracked directory's committed listing hashes to its .pvt.

    With --allow-missing, both stage dependencies and outputs are verified
    to exist on the remote cache, enabling CI verification without local data.

    Use in CI pre-merge gates to ensure pipeline is reproducible.

    Exit codes:
      0 - Verification passed
      1 - Verification failed (stale stages or missing files)
    """
    cli_ctx = cli_helpers.get_cli_context(ctx)
    quiet = cli_ctx["quiet"]

    # Each mapped stage expands into its instances when its producer is current, as a run would
    # expand it; one that cannot fails verification, since its instances cannot be checked. With
    # --allow-missing a stage a pull brings up to date counts as current.
    pipeline = cli_helpers.get_pipeline()
    targets = cli_helpers.stages_to_list(stages)
    resolved = status_mod.decision_targets(pipeline, targets, single_stage=False)
    _, walked = status_mod.walk_decisions(
        pipeline,
        targets,
        resolved,
        None,
        single_stage=False,
        force=False,
        allow_missing=allow_missing,
        pull_current=allow_missing,
    )

    # Check if any stages are registered
    all_stages = cli_helpers.get_all_stages()
    if not all_stages:
        raise click.ClickException("No stages registered. Nothing to verify.")

    cache_dir = config.locate_cache_dir()

    # Rich explanations, so lock-only dependency mismatches identify the producer artifact in
    # verification output
    explanations = status_mod.explanations_shown(pipeline, walked, resolved, None)
    pipeline_status = _status_from_explanations(explanations, allow_missing=allow_missing)

    if not pipeline_status:
        raise click.ClickException("No stages to verify.")

    # verify only checks, so it writes nothing in the cache: its own reads of locks after the walk
    # keep the listings a lock an older pivot wrote holds inline in the walk's model of the cache,
    # where the run's reads store them. A stage's own .pvt member of its output, in any pipeline,
    # is no tracked file or directory; verify's own checks share one scan of the .pvt files.
    stores = walked.stores
    tracked_files = _project_tracked_files(
        cli_helpers.own_member_skip(
            cache_dir / "files", refuse_unreadable_lock=True, foresee=stores
        )
    )
    passed, results = _verify_stages(
        pipeline_status, cache_dir, allow_missing, tracked_files, stores, walked.unrestored
    )
    not_expanded = status_mod.not_expanded_status(walked.mapped)
    results.extend(
        StageVerifyInfo(name=row["name"], status="failed", reason=row["reason"], missing_files=[])
        for row in not_expanded
    )
    passed = passed and not not_expanded
    if targets is None:
        tracked_failures = _tracked_listing_failures(
            cache_dir / "files", tracked_files, stores.published
        )
        results.extend(tracked_failures)
        passed = passed and not tracked_failures

    # Output results
    if output_json:
        _output_json(passed, results)
    else:
        _output_text(passed, results, quiet)

    # Set exit code
    if not passed:
        raise SystemExit(1)
