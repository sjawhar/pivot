from __future__ import annotations

import asyncio
import contextlib
import enum
import functools
import logging
import os
import pathlib
from typing import TYPE_CHECKING, Literal, NamedTuple

import click
import lmdb

from pivot import config, display, exceptions, project, registry, types
from pivot.cli import helpers as cli_helpers
from pivot.storage import cache, ownership, state, workspace
from pivot.types import HashInfo, is_dir_hash

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Generator, Iterable, Mapping

    from pivot.storage import listing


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
        actual = cache.hash_directory(
            path,
            state_db,
            cache_dir=cache_dir,
            pending=pending,
            view=workspace.DISK,
            published=None,
        )
        return None if actual["record"]["hash"] == expected_hash["hash"] else _DIFFERENT_CONTENT
    if not path.is_file():
        return _DIFFERENT_CONTENT
    actual_file = cache.hash_file_record(
        path, state_db, pending=pending, view=workspace.DISK, published=None
    )
    if actual_file["hash"] != expected_hash["hash"]:
        return _DIFFERENT_CONTENT
    if types.bits_agree(expected_hash["isexec"], actual_file["isexec"]):
        return None
    return (
        "with the recorded content but "
        + ("without" if expected_hash["isexec"] else "with")
        + " the executable bit"
    )


def stage_claims_readers(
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
    cache_dir: pathlib.Path,
) -> dict[str, ownership.ForcedRestore]:
    """What restoring each file replaces, for ``ownership.forced_restore_refusal``: a stage
    output (path -> the stage, when the target named it) as that stage's output, with its claims;
    any other path as a tracked path's own restore. Each reads its ``.pvt`` files in the cache at
    ``cache_dir`` (the object root) as it stands. In-place directory restores validate their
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
    published = cache.Published(cache_dir)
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
            published=published,
            view=workspace.DISK,
        )
        if expected.read_members is not None:
            target["read_restored_members"] = expected.read_members
        targets[path] = target
    replacements = [target["replacement"] for target in targets.values()]
    replacements.extend(
        ownership.tracked_restore(pathlib.Path(path)) for path in failed if path not in targets
    )
    refusal = ownership.control_path_refusal(
        project.get_project_root(), replacements, workspace.DISK
    )
    if refusal is not None:
        raise click.ClickException(display.text_of(refusal))
    return {path: target for path, target in targets.items() if path not in failed}


def refuse(targets: Iterable[ownership.ForcedRestore]) -> None:
    """Fail, naming every refused target, if restoring these would remove a user's file."""
    refusal = ownership.forced_restore_refusal(project.get_project_root(), targets)
    if refusal is not None:
        raise click.ClickException(display.text_of(refusal))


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
                        before_write=lambda: refuse([target]),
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
        refuse([target])
    restored = list[tuple[pathlib.Path, os.stat_result, str]]()
    success = cache.restore_from_cache(
        path,
        output_hash,
        cache_dir,
        checkout_modes=checkout_modes,
        state_dir=state_dir,
        lock_token=lock_token,
        members=members,
        before_swap=functools.partial(ownership.refuse_swap, project.get_project_root(), target),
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
) -> list[RestoreOutcome]:
    """Restore files in parallel and return what each restore did.

    ``targets`` says what each file's restore replaces (``_restore_targets``).
    ``hash_state_dirs`` maps a stage output's path to its stage's state directory, which
    holds its file hashes; every other path's are in ``state_dir``. Each immediate failure is
    returned as a ``failed`` outcome.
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
            # A swap's refusal (ownership.refuse_swap), reported with the other immediate failures
            immediate_errors.append(RestoreOutcome("failed", path.name, error=display.text_of(e)))

    # Anything else a restore raises leaves as an exception group, which the command's error
    # handler words (cli/decorators.py).
    async with asyncio.TaskGroup() as tg:
        for abs_path_str, expected in files.items():
            _ = tg.create_task(restore_one(abs_path_str, expected))

    outcomes.extend(immediate_errors)

    return outcomes


class RestoreGroup(NamedTuple):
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


async def record_listing_lookup_errors(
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


def restore_group(
    files: Mapping[str, Expected],
    stage_output_paths: Mapping[str, str | None],
    claims: Mapping[str, Callable[[], ownership.StageClaims]],
    behavior: CheckoutBehavior,
    errors: Mapping[pathlib.Path, OSError],
    hash_state_dirs: Mapping[str, pathlib.Path] | None,
    *,
    failed: Collection[str] = (),
    cache_dir: pathlib.Path,
) -> RestoreGroup:
    """The targets of ``files`` whose listing lookup has not failed (``errors``), and what each
    replaces, each reading its ``.pvt`` files in the cache at ``cache_dir`` (the object root). A
    failed target fails alone and reaches no ownership preflight or restore; the control-path
    refusal still covers it (``_restore_targets``)."""
    failed = set(failed) | {value for value in files if pathlib.Path(value) in errors}
    return RestoreGroup(
        {value: expected for value, expected in files.items() if value not in failed},
        _restore_targets(
            files, stage_output_paths, claims, behavior, failed=failed, cache_dir=cache_dir
        ),
        hash_state_dirs,
    )


def without_failed(group: RestoreGroup, errors: Mapping[pathlib.Path, OSError]) -> RestoreGroup:
    """``group`` without the targets whose listing lookup failed (``errors``)."""
    return RestoreGroup(
        {value: e for value, e in group.files.items() if pathlib.Path(value) not in errors},
        {value: t for value, t in group.targets.items() if pathlib.Path(value) not in errors},
        group.hash_state_dirs,
    )


async def restore_groups(
    groups: list[RestoreGroup],
    errors: Mapping[pathlib.Path, OSError],
    cache_dir: pathlib.Path,
    checkout_modes: list[cache.CheckoutMode],
    behavior: CheckoutBehavior,
    *,
    callback: Callable[[int, int, str], None] | None,
    state_dir: pathlib.Path | None,
    batch: state.FileHashBatch | None,
    in_order: bool = False,
) -> list[RestoreOutcome]:
    """Restore each group's targets together, counting progress over all of them, and return
    what each did: the failure of each target in ``errors`` first, then each group's outcomes in
    group order. Every expected per-target failure is an outcome, so a group that fails a target
    still lets the other groups finish; an unexpected exception propagates.

    ``in_order`` runs the groups one after another, else all at once. An untargeted checkout's
    tracked group runs first where its restores are foreseen to set a write bit
    (``cli.helpers.restorable_tracked_files``' ``writable``): a stage output's
    restore may then write in that directory, as the run after a checkout finds it and as the
    checkout's expansion of the mapped stages foresees it. Where they set none, no stage output's
    restore needs them, so the stage outputs neither wait for the slowest tracked restore nor stay
    unstarted when a tracked restore raises."""
    combined_total = sum(len(group.files) for group in groups)
    shared_completed = 0

    def shared_callback(_completed: int, _total: int, filename: str) -> None:
        nonlocal shared_completed
        shared_completed += 1
        if callback:
            callback(shared_completed, combined_total, filename)

    async def restore(group: RestoreGroup) -> list[RestoreOutcome]:
        return await _checkout_files_async(
            group.files,
            cache_dir,
            checkout_modes,
            behavior,
            shared_callback if callback else None,
            state_dir=state_dir,
            hash_state_dirs=group.hash_state_dirs,
            targets=group.targets,
            batch=batch,
        )

    if in_order:
        results = [await restore(group) for group in groups]
    else:
        results = await asyncio.gather(*(restore(group) for group in groups))
    failed = [_listing_failure(path, error) for path, error in errors.items()]
    return failed + [outcome for outcomes in results for outcome in outcomes]
