from __future__ import annotations

import asyncio
import contextlib
import enum
import functools
import logging
import os
import pathlib
import shlex
from typing import TYPE_CHECKING, Literal, NamedTuple

import click
import lmdb

from pivot import config, display, exceptions, project, registry, types
from pivot.cli import completion
from pivot.cli import decorators as cli_decorators
from pivot.cli import helpers as cli_helpers
from pivot.cli import targets as cli_targets
from pivot.storage import cache, listing, lock, ownership, state, track
from pivot.types import HashInfo, is_dir_hash

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Generator, Iterable, Mapping


RestoreResult = Literal["restored", "skipped", "missing", "failed"]
MAX_CONCURRENT_RESTORES = 32

logger = logging.getLogger(__name__)


@contextlib.contextmanager
def _open_hash_cache_for_checkout(
    state_dir: pathlib.Path | None,
) -> Generator[state.StateDB | None]:
    """Yield the optional checkout hash cache without preventing a restore.

    Checkout worked before file-hash caching, so a damaged or otherwise inaccessible database
    falls back to reading the files and restoring from cache objects. The helper delegates the
    read-only mount policy to ``state.open_readonly`` and catches only the open; failures inside
    the caller's block still propagate.
    """
    with contextlib.ExitStack() as stack:
        try:
            state_db = stack.enter_context(state.open_readonly(state_dir, create=False))
        except (OSError, lmdb.Error) as error:
            logger.debug("Restoring without the state database in %s: %s", state_dir, error)
            state_db = None
        yield state_db


class RestoreOutcome(NamedTuple):
    """What restoring one tracked file or stage output did, counted in files.

    A directory counts each file of its listing; a partial in-place restore counts the files
    it wrote as restored, the ones already on disk as skipped and the ones it could not get
    from the cache as missing. A ``failed`` target restored nothing and carries the ``error``
    the command reports for it after the summary. A missing import carries its sidecar's
    project-relative path (``import_sidecar``), which the summary names for ``pivot update``.
    """

    result: RestoreResult
    name: str
    restored_files: int = 0
    skipped_files: int = 0
    missing_files: int = 0
    error: str | None = None
    import_sidecar: str | None = None


class Expected(NamedTuple):
    """What a tracked path or stage output should hold: its recorded hash and, for a directory,
    how to read its listing (the committed listing file, else the cache's object). The reader
    reads once per command: the ownership checks and the restore share its listing. An import
    carries the project-relative path of the ``.pvt`` it was parsed from (``import_sidecar``)."""

    output_hash: HashInfo
    read_members: Callable[[], listing.DirListing] | None = None
    import_sidecar: str | None = None


def _file_count(output_hash: HashInfo) -> int:
    return output_hash["nfiles"] if is_dir_hash(output_hash) else 1


class CheckoutBehavior(enum.StrEnum):
    """How to handle existing files during checkout."""

    ERROR = "error"  # Error if file already exists (default)
    SKIP_EXISTING = "skip_existing"  # Skip files that already exist (--only-missing)
    FORCE = "force"  # Overwrite existing files (--force)


def _get_stage_output_info(
    cache_dir: pathlib.Path,
) -> tuple[dict[str, Expected], dict[str, pathlib.Path]]:
    """Get what each cached stage output should hold, from lock files and their listings.

    Non-cached outputs (e.g. Metric with cache=False) are excluded —
    they are git-tracked and not Pivot's responsibility to restore.

    Uses per-stage state_dir from the registry for lock file lookup. Also returns each
    output's stage state_dir, whose StateDB holds the file hashes the stage's runs and
    ``pivot status`` look up.
    """
    result = dict[str, Expected]()
    state_dirs = dict[str, pathlib.Path]()
    store = cli_helpers.get_workspace_store()
    if store is None:
        return result, state_dirs

    for stage_name in cli_helpers.list_stages():
        stage_info = cli_helpers.get_stage(stage_name)
        ref_by_identity = {out.identity: out for out in stage_info["outs"]}
        cached_identities = {
            out.identity for out in stage_info["outs"] if out.tag is not types.ArtifactTag.METRIC
        }

        stage_state_dir = registry.get_stage_state_dir(stage_info, config.locate_state_dir())
        stage_lock = lock.StageLock(stage_name, lock.get_stages_dir(stage_state_dir))
        lock_data = stage_lock.read(cache_dir=cache_dir)
        if lock_data:
            for identity, out_hash in lock_data["output_hashes"].items():
                if identity not in cached_identities:
                    continue
                ref = ref_by_identity.get(identity)
                if ref is None:
                    continue
                resolved = str(store.resolve_display_path(ref))
                read_members = None
                if is_dir_hash(out_hash):
                    read_members = functools.cache(
                        functools.partial(
                            listing.read,
                            lock.committed_listing(
                                lock_data, stage_lock.output_listing_path(identity)
                            ),
                            out_hash,
                            cache_dir,
                        )
                    )
                result[resolved] = Expected(out_hash, read_members)
                state_dirs[resolved] = stage_state_dir

    return result, state_dirs


def _tracked_expected(
    data_path: str,
    pvt_data: track.PvtData,
    cache_dir: pathlib.Path,
    sidecar: pathlib.Path | None = None,
) -> Expected:
    """What the tracked path ``data_path`` should hold, from its parsed ``.pvt`` (at ``sidecar``,
    else beside the path)."""
    output_hash = track.pvt_to_hash_info(pvt_data)
    read_members = None
    if is_dir_hash(output_hash):
        read_members = functools.cache(
            functools.partial(track.tracked_members, pathlib.Path(data_path), pvt_data, cache_dir)
        )
    import_sidecar = None
    if "source" in pvt_data:
        import_sidecar = os.path.relpath(
            sidecar if sidecar is not None else track.get_pvt_path(pathlib.Path(data_path)),
            project.get_project_root(),
        )
    return Expected(output_hash, read_members, import_sidecar)


_DIFFERENT_CONTENT = "with different content"


def _listing_failure(path: pathlib.Path, error: OSError) -> RestoreOutcome:
    """The failure of the target at ``path`` whose directory listing lookup raised ``error``."""
    name = os.path.relpath(path, project.get_project_root())
    return RestoreOutcome(
        "failed",
        name,
        error=display.compose(
            "Cannot restore '{target}': {why}",
            target=name,
            why=exceptions.describe_error(error),
        ),
    )


def _on_disk_difference(
    path: pathlib.Path,
    expected_hash: HashInfo,
    cache_dir: pathlib.Path,
    state_db: state.StateDB | None,
    pending: list[tuple[pathlib.Path, os.stat_result, str]],
) -> str | None:
    """How the entry at ``path`` differs from ``expected_hash``, as the refusal to overwrite it
    names it, or None when it matches. A single file whose bytes match and whose executable bit
    does not (``types.bits_agree``: a record written before Pivot recorded the bit, ``isexec``
    None, compares by its bytes alone) is named by its bit."""
    if "nfiles" in expected_hash:
        if not path.is_dir():
            return _DIFFERENT_CONTENT
        actual = cache.hash_directory(path, state_db, cache_dir=cache_dir, pending=pending)
        return None if actual["record"]["hash"] == expected_hash["hash"] else _DIFFERENT_CONTENT
    if not path.is_file():
        return _DIFFERENT_CONTENT
    actual_file = cache.hash_file_record(path, state_db, pending=pending)
    if actual_file["hash"] != expected_hash["hash"]:
        return _DIFFERENT_CONTENT
    if types.bits_agree(expected_hash["isexec"], actual_file["isexec"]):
        return None
    return (
        "with the recorded content but "
        + ("without" if expected_hash["isexec"] else "with")
        + " the executable bit"
    )


def _stage_claims_readers(
    stage_outputs: Mapping[str, Expected], cache_dir: pathlib.Path
) -> dict[str, Callable[[], ownership.StageClaims]]:
    """For each stage output path, a reader of its stage's claims (``ownership.StageClaims``):
    the hashes its lock records (``stage_outputs``), its ``nocommit:`` record, and the cache
    object root ``cache_dir``. Each reads once, on its first call, from any thread: a restore
    runs in a worker thread, where the command's click context is not available."""
    store = cli_helpers.get_workspace_store()
    if store is None:
        return {}
    default_state_dir = config.get_state_dir()
    project_root = project.get_project_root()
    readers: dict[str, Callable[[], ownership.StageClaims]] = {}
    for stage_name in cli_helpers.list_stages():
        stage_info = cli_helpers.get_stage(stage_name)
        paths = [str(store.resolve_display_path(out)) for out in stage_info["outs"]]
        reader = functools.cache(
            functools.partial(
                ownership.read_stage_claims,
                project_root,
                stage_name,
                registry.get_stage_state_dir(stage_info, default_state_dir),
                {
                    pathlib.Path(path): stage_outputs[path].output_hash
                    for path in paths
                    if path in stage_outputs
                },
                cache_dir=cache_dir,
                listing_readers={
                    pathlib.Path(path): read_members
                    for path in paths
                    if path in stage_outputs
                    and (read_members := stage_outputs[path].read_members) is not None
                },
            )
        )
        readers.update(dict.fromkeys(paths, reader))
    return readers


def _restore_targets(
    files: Mapping[str, Expected],
    stage_output_paths: Mapping[str, str | None],
    claims: Mapping[str, Callable[[], ownership.StageClaims]],
    behavior: CheckoutBehavior,
    *,
    failed: Collection[str] = (),
) -> dict[str, ownership.ForcedRestore]:
    """What restoring each file replaces, for ``ownership.forced_restore_refusal``: a stage
    output (path -> the stage, when the target named it) as that stage's output, with its claims;
    any other path as a tracked path's own restore. In-place directory restores validate their
    listing before the metadata walk, so an escaping member keeps its path-traversal error.

    ``failed`` also includes selected undecided sidecars with no expected content. The control-path
    refusal covers them too; they get no target, so no later preflight or restore.
    """
    if behavior is CheckoutBehavior.SKIP_EXISTING:
        for value, expected in files.items():
            path = pathlib.Path(value)
            if (
                value in failed
                or expected.read_members is None
                or path.is_symlink()
                or not path.is_dir()
            ):
                continue
            try:
                members = expected.read_members()
            except (exceptions.ListingMissingError, exceptions.CorruptListingError):
                # The restore reports an unavailable listing; metadata paths still refuse.
                continue
            cache.validate_restore_members(path, members)
    targets = dict[str, ownership.ForcedRestore]()
    for path, expected in files.items():
        target = ownership.ForcedRestore(
            replacement=(
                ownership.stage_output(pathlib.Path(path), stage_output_paths[path])
                if path in stage_output_paths
                else ownership.tracked_restore(pathlib.Path(path))
            ),
            restored=expected.output_hash,
            claims=claims.get(path) if path in stage_output_paths else None,
        )
        if expected.read_members is not None:
            target["read_restored_members"] = expected.read_members
        targets[path] = target
    replacements = [target["replacement"] for target in targets.values()]
    replacements.extend(
        ownership.tracked_restore(pathlib.Path(path)) for path in failed if path not in targets
    )
    refusal = ownership.control_path_refusal(project.get_project_root(), replacements)
    if refusal is not None:
        raise click.ClickException(display.text_of(refusal))
    return {path: target for path, target in targets.items() if path not in failed}


def _refuse(targets: Iterable[ownership.ForcedRestore]) -> None:
    """Fail, naming every refused target, if restoring these would remove a user's file."""
    refusal = ownership.forced_restore_refusal(project.get_project_root(), targets)
    if refusal is not None:
        raise click.ClickException(display.text_of(refusal))


def _refuse_swap(target: ownership.ForcedRestore, entry: pathlib.Path) -> None:
    """Raise the refusal, naming the target, if the entry its swap removes, now at ``entry``,
    holds a user's file (``ownership.swap_refusal``). It stays the ``OutputOwnershipError`` it is,
    so a restore's cleanup of a backup a killed command left keeps that backup with a warning
    (``cache._remove_backup_left``); ``_checkout_files_async`` reports a swap's refusal like the
    others."""
    refusal = ownership.swap_refusal(project.get_project_root(), target, entry)
    if refusal is not None:
        raise refusal


def _restore_path_sync(
    path: pathlib.Path,
    expected: Expected,
    cache_dir: pathlib.Path,
    checkout_modes: list[cache.CheckoutMode],
    behavior: CheckoutBehavior,
    state_dir: pathlib.Path | None = None,
    hash_state_dir: pathlib.Path | None = None,
    *,
    target: ownership.ForcedRestore,
    batch: state.FileHashBatch | None = None,
) -> RestoreOutcome:
    """Restore a file or directory from cache (sync version).

    Holds the restore lock for path across the existence check, the ownership checks and the
    restore, so a concurrent checkout never compares against, or deletes, a half-restored output.
    ``target`` is what the restore replaces (``_restore_targets``). ``hash_state_dir``
    (``state_dir`` when None) is the state directory whose StateDB the path's file hashes are
    looked up in and recorded in: a stage output's own state directory. The hashes of the files it
    restores or reads go into ``batch``, which the command saves once (``state.FileHashBatch``);
    without one nothing is recorded.

    Returns:
        What the restore did, for the caller to count and report.

    Raises:
        click.ClickException: For immediate failures (path traversal, unknown target,
            "already exists" without --force, a stage output that holds user-owned files).
            Cache misses return ("missing", name) instead of raising, as does a directory whose
            committed listing cannot be used while the cache lacks its copy (logged, naming the
            file); nothing is written.
        exceptions.OutputOwnershipError: The entry the swap removes holds a user's file.
    """
    with cache.restore_lock(path, state_dir) as lock_token:
        return _restore_path_locked(
            path,
            expected,
            cache_dir,
            checkout_modes,
            behavior,
            state_dir,
            lock_token,
            hash_state_dir if hash_state_dir is not None else state_dir,
            target=target,
            batch=batch,
        )


def _restore_path_locked(
    path: pathlib.Path,
    expected: Expected,
    cache_dir: pathlib.Path,
    checkout_modes: list[cache.CheckoutMode],
    behavior: CheckoutBehavior,
    state_dir: pathlib.Path | None,
    lock_token: str | None,
    hash_state_dir: pathlib.Path | None,
    *,
    target: ownership.ForcedRestore,
    batch: state.FileHashBatch | None,
) -> RestoreOutcome:
    """Body of _restore_path_sync; the caller holds the restore lock for path."""
    output_hash = expected.output_hash

    def record(entries: list[tuple[pathlib.Path, os.stat_result, str]]) -> None:
        if batch is not None and hash_state_dir is not None:
            batch.add(hash_state_dir, entries)

    total = _file_count(output_hash)
    members: listing.DirListing | None = None
    if expected.read_members is not None:
        try:
            members = expected.read_members()
        except exceptions.ListingMissingError:
            return RestoreOutcome("missing", path.name, missing_files=total)
        except exceptions.CorruptListingError as e:
            logger.warning("Cannot restore %s: %s", path, e.with_remedy())
            return RestoreOutcome("missing", path.name, missing_files=total)
        except OSError as error:
            return _listing_failure(path, error)
        # The ownership checks read the restored directory's files from the listing just read
        target = target.copy()
        target["restored_members"] = members
    if path.exists():
        match behavior:
            case CheckoutBehavior.ERROR:
                read = list[tuple[pathlib.Path, os.stat_result, str]]()
                with _open_hash_cache_for_checkout(hash_state_dir) as state_db:
                    difference = _on_disk_difference(path, output_hash, cache_dir, state_db, read)
                record(read)
                if difference is None:
                    return RestoreOutcome("skipped", path.name, skipped_files=total)
                raise click.ClickException(
                    f"'{path.name}' already exists {difference}. "
                    + "Use --force to overwrite or --only-missing to skip existing files."
                )
            case CheckoutBehavior.SKIP_EXISTING:
                # Existing real directories can fill missing files in place, or swap to the
                # target when every differing or extra file is pivot's own cached output.
                # Never overwrite content the cache lacks (a local change).
                if members is None or path.is_symlink() or not path.is_dir():
                    return RestoreOutcome("skipped", path.name, skipped_files=total)
                settled = list[tuple[pathlib.Path, os.stat_result, str]]()
                with _open_hash_cache_for_checkout(hash_state_dir) as state_db:
                    outcome = cache.restore_missing_in_directory(
                        path,
                        members,
                        cache_dir,
                        checkout_modes,
                        state_db,
                        settled,
                        before_write=lambda: _refuse([target]),
                    )
                record(settled)
                if outcome["local_changes"]:
                    raise click.ClickException(
                        f"'{path.name}' has local changes that are not in the cache: "
                        + f"{', '.join(outcome['local_changes'])}. Use --force to overwrite."
                    )
                if not outcome["replace"]:
                    if outcome["missing"]:
                        return RestoreOutcome(
                            "missing",
                            path.name,
                            skipped_files=total - outcome["missing"],
                            missing_files=outcome["missing"],
                        )
                    return RestoreOutcome(
                        "restored" if outcome["restored"] else "skipped",
                        path.name,
                        restored_files=outcome["restored"],
                        skipped_files=total - outcome["restored"],
                    )
            case CheckoutBehavior.FORCE:
                missing = cache.missing_cache_objects(
                    output_hash, members, cache_dir, checkout_modes
                )
                if missing:
                    raise click.ClickException(
                        f"Cannot overwrite '{path.name}': cache object missing: {', '.join(missing)}. "
                        + "The workspace output was not changed."
                    )
            case _:  # pyright: ignore[reportUnnecessaryComparison] - defensive for future enum values
                raise ValueError(f"Unhandled checkout behavior: {behavior}")  # pyright: ignore[reportUnreachable]

    # Checked here, under the restore lock, before the replacement is built: for --force again
    # after the check of every target before the first restore, so a user file that appeared in
    # the meantime refuses this target alone; for an --only-missing swap once it is decided. The
    # swap checks once more, over the entry it removes, once the replacement is built.
    if path.exists() or path.is_symlink():
        _refuse([target])
    restored = list[tuple[pathlib.Path, os.stat_result, str]]()
    success = cache.restore_from_cache(
        path,
        output_hash,
        cache_dir,
        checkout_modes=checkout_modes,
        state_dir=state_dir,
        lock_token=lock_token,
        members=members,
        before_swap=functools.partial(_refuse_swap, target),
        recorded=restored,
    )
    if not success:
        return RestoreOutcome("missing", path.name, missing_files=total)

    record(restored)
    return RestoreOutcome("restored", path.name, restored_files=total)


async def _checkout_files_async(
    files: Mapping[str, Expected],
    cache_dir: pathlib.Path,
    checkout_modes: list[cache.CheckoutMode],
    behavior: CheckoutBehavior,
    callback: Callable[[int, int, str], None] | None = None,
    state_dir: pathlib.Path | None = None,
    hash_state_dirs: Mapping[str, pathlib.Path] | None = None,
    *,
    targets: Mapping[str, ownership.ForcedRestore],
    batch: state.FileHashBatch | None = None,
    collect_failures: bool = False,
) -> list[RestoreOutcome]:
    """Restore files in parallel and return what each restore did.

    ``targets`` says what each file's restore replaces (``_restore_targets``).
    ``hash_state_dirs`` maps a stage output's path to its stage's state directory, which
    holds its file hashes; every other path's are in ``state_dir``. With ``collect_failures``,
    each immediate failure is returned as a ``failed`` outcome instead of raised.

    Raises:
        click.ClickException: For immediate failures (aggregated if multiple), without
            ``collect_failures``.
    """
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_RESTORES)
    outcomes = list[RestoreOutcome]()
    immediate_errors = list[RestoreOutcome]()

    async def restore_one(abs_path_str: str, expected: Expected) -> None:
        path = pathlib.Path(abs_path_str)
        try:
            async with semaphore:
                outcome = await asyncio.to_thread(
                    _restore_path_sync,
                    path,
                    expected,
                    cache_dir,
                    checkout_modes,
                    behavior,
                    state_dir,
                    (hash_state_dirs or {}).get(abs_path_str),
                    target=targets[abs_path_str],
                    batch=batch,
                )
            if outcome.result == "missing" and expected.import_sidecar is not None:
                outcome = outcome._replace(import_sidecar=expected.import_sidecar)
            outcomes.append(outcome)
            if callback:
                callback(len(outcomes), len(files), outcome.name)
        except click.ClickException as e:
            immediate_errors.append(RestoreOutcome("failed", path.name, error=e.message))
        except exceptions.OutputOwnershipError as e:
            # A swap's refusal (_refuse_swap), reported with the other immediate failures
            immediate_errors.append(RestoreOutcome("failed", path.name, error=display.text_of(e)))

    # Anything else a restore raises leaves as an exception group, which the command's error
    # handler words (cli/decorators.py).
    async with asyncio.TaskGroup() as tg:
        for abs_path_str, expected in files.items():
            _ = tg.create_task(restore_one(abs_path_str, expected))

    # Re-raise immediate failures (all of them, aggregated)
    if immediate_errors and not collect_failures:
        raise click.ClickException(
            display.join("\n", [outcome.error for outcome in immediate_errors if outcome.error])
        )
    outcomes.extend(immediate_errors)

    return outcomes


def _all_stages_in_context() -> dict[str, registry.RegistryStageInfo]:
    pipeline = cli_decorators.get_pipeline_from_context()
    return {} if pipeline is None else cli_helpers.get_all_stages()


def _dedupe_targets(targets: tuple[str, ...], failed: Collection[pathlib.Path] = ()) -> list[str]:
    """Deduplicate targets: stage outputs by resolved identity, files by normalized path.

    Handles both data paths (data.txt) and .pvt paths (data.txt.pvt) resolving to the same file,
    except an undecided sidecar in ``failed``, which remains its own failed target.
    """
    all_stages = _all_stages_in_context()
    seen = set[str]()
    unique = list[str]()
    for target in targets:
        # Convert .pvt to data path
        target_path = pathlib.Path(target)
        if target_path.suffix == ".pvt" and project.normalize_path(target_path) not in failed:
            target = str(track.get_data_path(target_path))

        resolved = cli_targets.resolve_cli_target(target, all_stages)
        if resolved is not None:
            dedupe_key = types.identity_key(resolved["identity"])
        else:
            dedupe_key = str(project.normalize_path(target))
        if dedupe_key not in seen:
            seen.add(dedupe_key)
            unique.append(target)
    return unique


def _validate_and_build_files(
    targets: list[str],
    tracked_files: dict[str, track.PvtData],
    stage_outputs: dict[str, Expected],
    cache_dir: pathlib.Path,
    import_sidecars: Mapping[str, pathlib.Path] | None = None,
    listing_errors: Mapping[pathlib.Path, OSError] | None = None,
) -> tuple[dict[str, Expected], dict[str, str | None], set[str]]:
    """Validate targets and build the files dict for checkout, with the stage output restores
    among them (path -> the stage, when the target named it).

    A restore requested through a stage is that stage's output restore, whatever else the path
    is. A path target restores the tracked path's own content when the path is tracked, and the
    stage output otherwise.

    Targets should already have .pvt suffixes converted by _dedupe_targets(), except sidecars
    whose listing lookup failed. Those remain known failed targets, returned separately for
    control-path validation, never preflight or restore.

    Raises:
        click.ClickException: For path traversal or unknown targets.
    """
    files = dict[str, Expected]()
    stage_output_paths = dict[str, str | None]()
    failed = set[str]()
    all_stages = _all_stages_in_context()

    for target in targets:
        resolved = cli_targets.resolve_cli_target(target, all_stages)
        if resolved is not None:
            store = cli_helpers.require_workspace_store()
            cached = {
                path: stage_outputs[path]
                for ref in resolved["refs"]
                if ref.tag is not types.ArtifactTag.METRIC
                and (path := str(store.resolve_display_path(ref))) in stage_outputs
            }
            if not cached:
                stage_name = resolved["stage_name"]
                raise click.ClickException(
                    f"Stage '{stage_name}' has no cached outputs. "
                    + f"Run 'pivot repro {stage_name}' first."
                )
            files.update(cached)
            stage_output_paths.update(dict.fromkeys(cached, resolved["stage_name"]))
            continue

        # Use normalized path (preserve symlinks) to match keys in tracked_files/stage_outputs;
        # a target typed through a symlink to the project is placed under the project root
        project_root = project.get_project_root()
        relative = project.relative_within(project.normalize_path(target), project_root)
        if relative is None:
            raise click.ClickException(f"Target '{target}' resolves outside project root")
        abs_path_str = str(project_root / relative)

        # Check if it's a tracked file
        if abs_path_str in tracked_files:
            files[abs_path_str] = _tracked_expected(
                abs_path_str,
                tracked_files[abs_path_str],
                cache_dir,
                (import_sidecars or {}).get(abs_path_str),
            )
            continue

        # Check if it's a stage output
        if abs_path_str in stage_outputs:
            files[abs_path_str] = stage_outputs[abs_path_str]
            stage_output_paths.setdefault(abs_path_str, None)
            continue

        if listing_errors is not None and pathlib.Path(abs_path_str) in listing_errors:
            failed.add(abs_path_str)
            continue

        # Unknown target
        raise click.ClickException(
            f"'{target}' is not a tracked file or stage output. "
            + "Use 'pivot list' to see stages or 'pivot track' to track files."
        )

    return files, stage_output_paths, failed


async def _checkout_main_async(
    targets: tuple[str, ...],
    tracked_files: dict[str, track.PvtData],
    stage_outputs: dict[str, Expected],
    cache_dir: pathlib.Path,
    checkout_modes: list[cache.CheckoutMode],
    behavior: CheckoutBehavior,
    callback: Callable[[int, int, str], None] | None = None,
    state_dir: pathlib.Path | None = None,
    output_state_dirs: dict[str, pathlib.Path] | None = None,
    batch: state.FileHashBatch | None = None,
    unreadable: list[tuple[pathlib.Path, str]] | None = None,
    listing_errors: dict[pathlib.Path, OSError] | None = None,
    import_sidecars: Mapping[str, pathlib.Path] | None = None,
    *,
    explicit_targets: bool = False,
) -> list[RestoreOutcome]:
    """Main async checkout logic: what restoring each tracked file and stage output did.

    ``--force`` replaces every existing target, so every target is checked before any is
    changed: if one would remove a user's file, nothing is restored and the command fails,
    naming every refused target and the files that block it. Each target is checked again before
    its replacement is built, and at its swap (``_restore_path_locked``).

    Every other expected failure fails its target alone, and the restores of both groups finish:
    a target that differs from its record, and a target whose directory listing lookup raised an
    ``OSError``. ``listing_errors`` holds the lookups that failed before this call, by path
    (discovery's and the expansion's). Only selected failures become outcomes; undecided sidecars
    inside a selected target are selected too. Failed targets reach no ownership preflight or
    restore, but the whole-command control-path refusal still covers them. ``explicit_targets``
    keeps an empty selection after mapped expansion distinct from an untargeted checkout.
    ``import_sidecars`` maps an import's restored path to the ``.pvt`` it was parsed from.

    ``output_state_dirs`` maps each stage output's path to its stage's state directory.
    """
    errors = listing_errors if listing_errors is not None else {}
    claims = _stage_claims_readers(stage_outputs, cache_dir)
    sidecars = import_sidecars if import_sidecars is not None else dict[str, pathlib.Path]()
    select_all = not targets and not explicit_targets
    if not select_all:
        files, stage_output_paths, selected_failed = _validate_and_build_files(
            _dedupe_targets(targets, errors),
            tracked_files,
            stage_outputs,
            cache_dir,
            sidecars,
            errors,
        )
        selected_paths = {pathlib.Path(value) for value in files.keys() | selected_failed}
        errors = {
            path: error
            for path, error in errors.items()
            if any(path.is_relative_to(selected) for selected in selected_paths)
        }
        await _record_listing_lookup_errors(files, behavior, errors)
        groups = [
            _restore_group(
                files,
                stage_output_paths,
                claims,
                behavior,
                errors,
                output_state_dirs,
                failed=selected_failed,
            )
        ]
    else:
        tracked_expected = {
            path: _tracked_expected(path, pvt, cache_dir, sidecars.get(path))
            for path, pvt in tracked_files.items()
        }
        await _record_listing_lookup_errors(tracked_expected, behavior, errors)
        tracked_group = _restore_group(tracked_expected, {}, claims, behavior, errors, None)
        await _record_listing_lookup_errors(stage_outputs, behavior, errors)
        groups = [
            tracked_group,
            _restore_group(
                stage_outputs,
                dict.fromkeys(stage_outputs),
                claims,
                behavior,
                errors,
                output_state_dirs,
            ),
        ]
    if behavior is CheckoutBehavior.FORCE:
        _refuse(target for group in groups for target in group.targets.values())
    if select_all and unreadable:
        track.refuse_unreadable_pvt_files(
            unreadable, tracked_files, cache_dir, listing_errors=errors
        )
        groups = [_without_failed(group, errors) for group in groups]
    combined_total = sum(len(group.files) for group in groups)
    shared_completed = 0

    def shared_callback(_completed: int, _total: int, filename: str) -> None:
        nonlocal shared_completed
        shared_completed += 1
        if callback:
            callback(shared_completed, combined_total, filename)

    # Both groups report every expected per-target failure in their outcomes, so neither can
    # cancel the other before the summary. An unexpected exception still propagates.
    results = await asyncio.gather(
        *(
            _checkout_files_async(
                group.files,
                cache_dir,
                checkout_modes,
                behavior,
                shared_callback if callback else None,
                state_dir=state_dir,
                hash_state_dirs=group.hash_state_dirs,
                targets=group.targets,
                batch=batch,
                collect_failures=True,
            )
            for group in groups
        )
    )
    failed = [_listing_failure(path, error) for path, error in errors.items()]
    return failed + [outcome for outcomes in results for outcome in outcomes]


class _RestoreGroup(NamedTuple):
    """Targets restored together, with what each replaces (``_restore_targets``)."""

    files: dict[str, Expected]
    targets: dict[str, ownership.ForcedRestore]
    hash_state_dirs: Mapping[str, pathlib.Path] | None


def _listing_lookup_error(expected: Expected) -> OSError | None:
    """The ``OSError`` of looking up ``expected``'s directory listing, or None. A missing or
    corrupt listing is left to the restore, which reports it as before."""
    if expected.read_members is None:
        return None
    try:
        expected.read_members()
    except (exceptions.ListingMissingError, exceptions.CorruptListingError):
        return None
    except OSError as error:
        return error
    return None


async def _guarded_listing_lookup_error(
    semaphore: asyncio.Semaphore, expected: Expected
) -> OSError | None:
    """``_listing_lookup_error`` in a worker thread, once ``semaphore`` admits it."""
    async with semaphore:
        return await asyncio.to_thread(_listing_lookup_error, expected)


async def _record_listing_lookup_errors(
    files: Mapping[str, Expected],
    behavior: CheckoutBehavior,
    errors: dict[pathlib.Path, OSError],
) -> None:
    """Record in ``errors``, in ``files`` order, each directory target whose listing lookup
    raised an ``OSError``. ``--force`` and ``--only-missing`` read a directory's listing before
    any restore, for the ownership preflight and the in-place selection, so the lookups run here,
    ``MAX_CONCURRENT_RESTORES`` at once in worker threads as the restores read them. A plain
    checkout reads the listing in the restore itself (``_restore_path_locked``)."""
    if behavior is CheckoutBehavior.ERROR:
        return
    pending = [
        (path, expected)
        for value, expected in files.items()
        if expected.read_members is not None and (path := pathlib.Path(value)) not in errors
    ]
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_RESTORES)
    found = await asyncio.gather(
        *(_guarded_listing_lookup_error(semaphore, expected) for _, expected in pending)
    )
    for (path, _), error in zip(pending, found, strict=True):
        if error is not None:
            errors[path] = error


def _restore_group(
    files: Mapping[str, Expected],
    stage_output_paths: Mapping[str, str | None],
    claims: Mapping[str, Callable[[], ownership.StageClaims]],
    behavior: CheckoutBehavior,
    errors: Mapping[pathlib.Path, OSError],
    hash_state_dirs: Mapping[str, pathlib.Path] | None,
    *,
    failed: Collection[str] = (),
) -> _RestoreGroup:
    """The targets of ``files`` whose listing lookup has not failed (``errors``), and what each
    replaces. A failed target fails alone and reaches no ownership preflight or restore; the
    control-path refusal still covers it (``_restore_targets``)."""
    failed = set(failed) | {value for value in files if pathlib.Path(value) in errors}
    return _RestoreGroup(
        {value: expected for value, expected in files.items() if value not in failed},
        _restore_targets(files, stage_output_paths, claims, behavior, failed=failed),
        hash_state_dirs,
    )


def _without_failed(group: _RestoreGroup, errors: Mapping[pathlib.Path, OSError]) -> _RestoreGroup:
    """``group`` without the targets whose listing lookup failed (``errors``)."""
    return _RestoreGroup(
        {value: e for value, e in group.files.items() if pathlib.Path(value) not in errors},
        {value: t for value, t in group.targets.items() if pathlib.Path(value) not in errors},
        group.hash_state_dirs,
    )


def _print_summary(outcomes: list[RestoreOutcome], quiet: bool) -> bool:
    """Print checkout summary, counting every unit in files.

    Returns:
        True if no file was missing, False if any were.
    """
    restored = sum(outcome.restored_files for outcome in outcomes)
    skipped = sum(outcome.skipped_files for outcome in outcomes)
    missing_outcomes = [outcome for outcome in outcomes if outcome.result == "missing"]
    plain = [outcome for outcome in missing_outcomes if outcome.import_sidecar is None]
    imports = [outcome for outcome in missing_outcomes if outcome.import_sidecar is not None]
    missing = sum(outcome.missing_files for outcome in plain)
    failures = [outcome.name for outcome in plain]
    if not quiet and (restored or skipped):
        if restored:
            click.echo(f"Restored {restored} file(s)")
        if skipped:
            click.echo(f"Skipped {skipped} file(s) (already exist)")

    if failures:
        if restored or skipped:
            click.echo("")  # Add blank line after success summary
        click.echo(f"Missing {missing} file(s) from:")
        for name in failures[:15]:
            click.echo(f"  {display.escape_control(name)}")
        if len(failures) > 15:
            click.echo(f"  ... and {len(failures) - 15} more")
        click.echo("")
        click.echo("Run 'pivot pull' to fetch from remote storage.")
    if imports:
        if restored or skipped or failures:
            click.echo("")
        names = display.join(
            "\n", [display.compose("  {name}", name=outcome.name) for outcome in imports]
        )
        commands = display.join(
            "\n",
            [
                display.compose(
                    "  pivot update -- {sidecar}", sidecar=shlex.quote(str(outcome.import_sidecar))
                )
                for outcome in imports
            ],
        )
        click.echo(
            display.terminal_message(
                display.compose(
                    "Missing {count} imported file(s) from:\n{names}\n\n"
                    + "Run 'pivot update' on each import's .pvt file. It downloads the version "
                    + "the import's recorded ref names now, which may differ from the recorded "
                    + "bytes:\n{commands}",
                    count=sum(outcome.missing_files for outcome in imports),
                    names=names,
                    commands=commands,
                )
            )
        )
    return not missing_outcomes


@cli_decorators.pivot_command(allow_all=True)
@click.argument("targets", nargs=-1, shell_complete=completion.complete_targets)
@cli_decorators.checkout_mode_option
@click.option("--force", "-f", is_flag=True, help="Overwrite existing files")
@click.option(
    "--only-missing",
    is_flag=True,
    help="Only restore files that don't exist on disk (safe for local modifications)",
)
@click.pass_context
def checkout(
    ctx: click.Context,
    targets: tuple[str, ...],
    checkout_mode: str | None,
    force: bool,
    only_missing: bool,
) -> None:
    """Restore tracked files and stage outputs from cache.

    If no targets specified, restores all tracked files and stage outputs.
    Use --only-missing to skip files that already exist (safe for local modifications).
    A stage mapped over a directory output restores its instances' outputs once its producer
    is current; naming one whose producer is not current is refused. Without targets, a
    tracked file the checkout restores counts as present for that.
    """
    if force and only_missing:
        raise click.ClickException("--force and --only-missing are mutually exclusive")

    # Convert CLI flags to behavior enum
    if force:
        behavior = CheckoutBehavior.FORCE
    elif only_missing:
        behavior = CheckoutBehavior.SKIP_EXISTING
    else:
        behavior = CheckoutBehavior.ERROR

    cli_ctx = cli_helpers.get_cli_context(ctx)
    quiet = cli_ctx["quiet"]

    project_root = project.get_project_root()
    explicit_targets = bool(targets)
    cache_dir = config.get_cache_dir() / "files"

    # Determine checkout modes - CLI flag overrides config (single mode, no fallback, except
    # that a hard link refused with EMLINK is copied whatever the order is)
    checkout_modes = (
        [cache.CheckoutMode(checkout_mode)] if checkout_mode else config.get_checkout_mode_order()
    )

    # Discover tracked files once: a stage's own .pvt member of its output, in any pipeline, is
    # none. This runs before the mapped stages expand, so the registry holds no instance yet: an
    # instance's own members are those its lock or, after a --no-commit run, its nocommit:
    # record lists (``member_skip.own_member_skip``).
    unreadable = list[tuple[pathlib.Path, str]]()
    listing_errors = dict[pathlib.Path, OSError]()
    import_sidecars = dict[str, pathlib.Path]()
    member_skip = cli_helpers.own_member_skip(cache_dir, attribute_listing_errors=True)

    def skip(path: pathlib.Path, data: track.PvtData | None) -> bool:
        try:
            own = member_skip(path, data)
        except ownership.ListingLookupError as error:
            # Undecided membership: the .pvt is neither the user's data nor the stage's member
            listing_errors[error.output_path] = error.error
            listing_errors[path] = error.error
            return True
        if not own and data is not None and "source" in data:
            target, _ = track.restore_target(path, data["path"], project_root)
            if target is not None:
                import_sidecars[str(project.normalize_path(target))] = path
        return own

    tracked_files = track.discover_pvt_files(
        project_root,
        skip=skip,
        unreadable=unreadable,
        warned=cli_helpers.warned_in_context(),
    )

    # Get stage output info from lock files (cached outputs only), each mapped stage expanded
    # into its instances when its producer is current, as a run would expand it. A checkout with
    # no targets restores the tracked files the workspace lacks before any stage reads them, so
    # a producer that reads one is explained as if it were there, as the run after it would be.
    pipeline = cli_decorators.get_pipeline_from_context()
    stage_outputs = dict[str, Expected]()
    output_state_dirs = dict[str, pathlib.Path]()
    unexpanded = list[RestoreOutcome]()
    if pipeline is not None:
        restorable = (
            cli_helpers.restorable_tracked_files(
                cache_dir, tracked_files, listing_errors=listing_errors
            )
            if not targets and pipeline.list_templates()
            else None
        )
        source_errors = dict[types.ArtifactIdentity, OSError]()
        result, _ = cli_helpers.expand_mapped_stages(
            restorable=restorable, listing_errors=source_errors
        )
        named = cli_helpers.mapped_target_names(list(targets), result)
        source_paths = dict[types.ArtifactIdentity, pathlib.Path]()
        failed_mapped = {
            name
            for name in result["not_expanded"]
            if pipeline.get_template(name)["source"] in source_errors
        }
        if source_errors:
            store = cli_helpers.require_workspace_store()
            for identity, error in source_errors.items():
                producer = cli_helpers.get_stage(identity.producer)
                ref = next(out for out in producer["outs"] if out.identity == identity)
                source_paths[identity] = store.resolve_display_path(ref)
                listing_errors[source_paths[identity]] = error
            unexpanded = [
                RestoreOutcome(
                    "failed",
                    name,
                    error=display.compose("Stage '{name}' not restored: {why}", name=name, why=why),
                )
                for name, why in result["not_expanded"].items()
                if name in failed_mapped and (not explicit_targets or name in named)
            ]
        targets = cli_helpers.require_expanded_targets(
            tuple(name for name in named if name not in failed_mapped), result
        )
        if explicit_targets:
            # Keep each failed selected source in the normal selection and control-path checks.
            targets += tuple(
                str(source_paths[pipeline.get_template(name)["source"]])
                for name in dict.fromkeys(named)
                if name in failed_mapped
            )
        stage_outputs, output_state_dirs = _get_stage_output_info(cache_dir)

    state_dir = config.locate_state_dir()
    # Checkout links objects from records already on disk, outside a publishing naming unit,
    # so the project must be in the cache register before any link exists (`pull` comes here).
    config.register_cache_use()

    # Every target adds its read or restored file hashes to one thread-safe batch. Saving once
    # per state directory keeps a many-target checkout from serializing one LMDB write per file.
    batch = state.FileHashBatch()
    try:
        with cli_helpers.TransferProgress("Restoring", quiet=quiet) as progress:
            outcomes = asyncio.run(
                _checkout_main_async(
                    targets,
                    tracked_files,
                    stage_outputs,
                    cache_dir,
                    checkout_modes,
                    behavior,
                    callback=progress.callback,
                    state_dir=state_dir,
                    output_state_dirs=output_state_dirs,
                    batch=batch,
                    unreadable=unreadable,
                    listing_errors=listing_errors,
                    import_sidecars=import_sidecars,
                    explicit_targets=explicit_targets,
                )
            )
    finally:
        batch.save()

    outcomes.extend(unexpanded)
    success = _print_summary(outcomes, quiet)
    errors = [outcome.error for outcome in outcomes if outcome.error is not None]
    if errors:
        raise click.ClickException(display.join("\n", errors))
    if not success:
        ctx.exit(1)
