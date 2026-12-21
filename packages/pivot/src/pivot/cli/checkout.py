from __future__ import annotations

import asyncio
import functools
import os
import pathlib
import shlex
from typing import TYPE_CHECKING

import click

from pivot import config, display, project, registry, types
from pivot.cli import _checkout_restore, completion
from pivot.cli import decorators as cli_decorators
from pivot.cli import helpers as cli_helpers
from pivot.cli import targets as cli_targets
from pivot.storage import cache, listing, lock, ownership, state, track, workspace
from pivot.types import is_dir_hash

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping


def _get_stage_output_info(
    cache_dir: pathlib.Path,
) -> tuple[dict[str, _checkout_restore.Expected], dict[str, pathlib.Path]]:
    """Get what each cached stage output should hold, from lock files and their listings.

    Non-cached outputs (e.g. Metric with cache=False) are excluded —
    they are git-tracked and not Pivot's responsibility to restore.

    Uses per-stage state_dir from the registry for lock file lookup. Also returns each
    output's stage state_dir, whose StateDB holds the file hashes the stage's runs and
    ``pivot status`` look up.
    """
    result = dict[str, _checkout_restore.Expected]()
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
        lock_data = stage_lock.read(cache_dir=cache_dir, foresee=None)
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
                            view=workspace.DISK,
                            published=None,
                        )
                    )
                result[resolved] = _checkout_restore.Expected(out_hash, read_members)
                state_dirs[resolved] = stage_state_dir

    return result, state_dirs


def _tracked_expected(
    data_path: str,
    pvt_data: track.PvtData,
    cache_dir: pathlib.Path,
    sidecar: pathlib.Path | None = None,
) -> _checkout_restore.Expected:
    """What the tracked path ``data_path`` should hold, from its parsed ``.pvt`` (at ``sidecar``,
    else beside the path)."""
    output_hash = track.pvt_to_hash_info(pvt_data)
    read_members = None
    if is_dir_hash(output_hash):
        read_members = functools.cache(
            functools.partial(
                track.tracked_members,
                pathlib.Path(data_path),
                pvt_data,
                cache_dir,
                published=cache.Published(cache_dir),
                view=workspace.DISK,
            )
        )
    import_sidecar = None
    if "source" in pvt_data:
        import_sidecar = os.path.relpath(
            sidecar if sidecar is not None else track.get_pvt_path(pathlib.Path(data_path)),
            project.get_project_root(),
        )
    return _checkout_restore.Expected(output_hash, read_members, import_sidecar)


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
        target_path = pathlib.Path(target)
        if target_path.name.endswith(".pvt"):
            normalized = project.normalize_path(target_path)
            if (
                normalized not in failed
                and (data_path := track.data_path_for(normalized, view=workspace.DISK)) is not None
                and data_path != normalized
            ):
                target = str(target_path.with_name(data_path.name))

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
    stage_outputs: dict[str, _checkout_restore.Expected],
    cache_dir: pathlib.Path,
    import_sidecars: Mapping[str, pathlib.Path] | None = None,
    listing_errors: Mapping[pathlib.Path, OSError] | None = None,
) -> tuple[dict[str, _checkout_restore.Expected], dict[str, str | None], set[str]]:
    """Validate targets and build the files dict for checkout, with the stage output restores
    among them (path -> the stage, when the target named it).

    A restore requested through a stage is that stage's output restore, whatever else the path
    is. A path target restores the tracked path's own content when the path is tracked, and the
    stage output otherwise.

    Sidecar targets with usable data filenames should already be converted by _dedupe_targets().
    Targets with no usable derived filename remain literal for ordinary target validation.
    Sidecars whose listing lookup failed stay known failed targets, returned separately for
    control-path validation, never preflight or restore.

    Raises:
        click.ClickException: For path traversal or unknown targets.
    """
    files = dict[str, _checkout_restore.Expected]()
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
    stage_outputs: dict[str, _checkout_restore.Expected],
    cache_dir: pathlib.Path,
    checkout_modes: list[cache.CheckoutMode],
    behavior: _checkout_restore.CheckoutBehavior,
    callback: Callable[[int, int, str], None] | None = None,
    state_dir: pathlib.Path | None = None,
    output_state_dirs: dict[str, pathlib.Path] | None = None,
    batch: state.FileHashBatch | None = None,
    unreadable: list[tuple[pathlib.Path, str]] | None = None,
    listing_errors: dict[pathlib.Path, OSError] | None = None,
    import_sidecars: Mapping[str, pathlib.Path] | None = None,
    *,
    explicit_targets: bool = False,
    tracked_first: bool = False,
) -> list[_checkout_restore.RestoreOutcome]:
    """Main async checkout logic: what restoring each tracked file and stage output did.

    ``--force`` replaces every existing target, so every target is checked before any is
    changed: if one would remove a user's file, nothing is restored and the command fails,
    naming every refused target and the files that block it. Each target is checked again before
    its replacement is built, and at its swap (``_checkout_restore._restore_path_locked``).

    Every other expected failure fails its target alone, and the restores of both groups finish:
    a target that differs from its record, and a target whose directory listing lookup raised an
    ``OSError``. ``listing_errors`` holds the lookups that failed before this call, by path
    (discovery's and the expansion's). Only selected failures become outcomes; undecided sidecars
    inside a selected target are selected too. Failed targets reach no ownership preflight or
    restore, but the whole-command control-path refusal still covers them. ``explicit_targets``
    keeps an empty selection after mapped expansion distinct from an untargeted checkout.
    ``import_sidecars`` maps an import's restored path to the ``.pvt`` it was parsed from.
    ``tracked_first`` says that an untargeted checkout's tracked restores set a write bit that a
    stage output's restore may need, so the tracked group runs first
    (``_checkout_restore.restore_groups``).

    ``output_state_dirs`` maps each stage output's path to its stage's state directory.
    """
    errors = listing_errors if listing_errors is not None else {}
    claims = _checkout_restore.stage_claims_readers(stage_outputs, cache_dir)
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
        await _checkout_restore.record_listing_lookup_errors(files, behavior, errors)
        groups = [
            _checkout_restore.restore_group(
                files,
                stage_output_paths,
                claims,
                behavior,
                errors,
                output_state_dirs,
                failed=selected_failed,
                cache_dir=cache_dir,
            )
        ]
    else:
        tracked_expected = {
            path: _tracked_expected(path, pvt, cache_dir, sidecars.get(path))
            for path, pvt in tracked_files.items()
        }
        await _checkout_restore.record_listing_lookup_errors(tracked_expected, behavior, errors)
        tracked_group = _checkout_restore.restore_group(
            tracked_expected, {}, claims, behavior, errors, None, cache_dir=cache_dir
        )
        await _checkout_restore.record_listing_lookup_errors(stage_outputs, behavior, errors)
        groups = [
            tracked_group,
            _checkout_restore.restore_group(
                stage_outputs,
                dict.fromkeys(stage_outputs),
                claims,
                behavior,
                errors,
                output_state_dirs,
                cache_dir=cache_dir,
            ),
        ]
    if behavior is _checkout_restore.CheckoutBehavior.FORCE:
        _checkout_restore.refuse(target for group in groups for target in group.targets.values())
    if select_all and unreadable:
        track.refuse_unreadable_pvt_files(
            unreadable,
            tracked_files,
            cache_dir,
            listing_errors=errors,
            view=workspace.DISK,
            published=cache.Published(cache_dir),
        )
        groups = [_checkout_restore.without_failed(group, errors) for group in groups]
    return await _checkout_restore.restore_groups(
        groups,
        errors,
        cache_dir,
        checkout_modes,
        behavior,
        callback=callback,
        state_dir=state_dir,
        batch=batch,
        in_order=tracked_first,
    )


def _raise_failures(outcomes: list[_checkout_restore.RestoreOutcome]) -> None:
    """Raise any restore errors together, in outcome order."""
    errors = [outcome.error for outcome in outcomes if outcome.error is not None]
    if errors:
        raise click.ClickException(display.join("\n", errors))


def _print_summary(outcomes: list[_checkout_restore.RestoreOutcome], quiet: bool) -> bool:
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
        behavior = _checkout_restore.CheckoutBehavior.FORCE
    elif only_missing:
        behavior = _checkout_restore.CheckoutBehavior.SKIP_EXISTING
    else:
        behavior = _checkout_restore.CheckoutBehavior.ERROR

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
    member_skip = cli_helpers.own_member_skip(
        cache_dir, attribute_listing_errors=True, refuse_unreadable_lock=True, foresee=None
    )

    def skip(path: pathlib.Path, data: track.PvtData | None) -> bool:
        try:
            own = member_skip(path, data)
        except ownership.ListingLookupError as error:
            # Undecided membership: the .pvt is neither the user's data nor the stage's member
            listing_errors[error.output_path] = error.error
            listing_errors[path] = error.error
            return True
        if not own and data is not None and "source" in data:
            target, _ = track.restore_target(path, data["path"], project_root, view=workspace.DISK)
            if target is not None:
                import_sidecars[str(project.normalize_path(target))] = path
        return own

    tracked_files = track.discover_pvt_files(
        project_root, skip=skip, unreadable=unreadable, view=workspace.DISK, published=None
    )

    # A checkout with no targets restores the tracked files with the stage outputs, so what those
    # restores bring back and the write bits they set are foreseen for every such checkout of a
    # pipeline (``cli_helpers.restorable_tracked_files``); where they set a bit, the stage outputs
    # wait for them (``_checkout_restore.restore_groups``). With no pipeline no stage output
    # waits for them, so nothing is foreseen. Each mapped stage is expanded into its instances
    # when its producer is current, as a run would expand it, a producer that reads a tracked file
    # the checkout restores explained as if it were there, a directory the restore links as the
    # cache's whole tree being the symlink it becomes.
    pipeline = cli_decorators.get_pipeline_from_context()
    restorable = (
        cli_helpers.restorable_tracked_files(
            cache_dir,
            tracked_files,
            checkout_modes=checkout_modes,
            force=behavior is _checkout_restore.CheckoutBehavior.FORCE,
            listing_errors=listing_errors,
            view=workspace.Foreseen.empty(),
        )
        if not targets and pipeline is not None
        else None
    )
    stage_outputs = dict[str, _checkout_restore.Expected]()
    output_state_dirs = dict[str, pathlib.Path]()
    unexpanded = list[_checkout_restore.RestoreOutcome]()
    if pipeline is not None:
        source_errors = dict[types.ArtifactIdentity, OSError]()
        result, _ = cli_helpers.expand_mapped_stages(
            restorable=restorable,
            listing_errors=source_errors,
            pullable=True,
        )
        named = cli_helpers.mapped_target_names(list(targets), result)
        source_paths = dict[types.ArtifactIdentity, pathlib.Path]()
        # A template the expansion refused is not restored, and the checkout fails it with the
        # refusal's reason, as the run fails it
        failed_mapped = {name for name in result["not_expanded"] if name in result["refused"]}
        if source_errors:
            store = cli_helpers.require_workspace_store()
            for identity, error in source_errors.items():
                producer = cli_helpers.get_stage(identity.producer)
                ref = next(out for out in producer["outs"] if out.identity == identity)
                source_paths[identity] = store.resolve_display_path(ref)
                listing_errors[source_paths[identity]] = error
        unexpanded = [
            _checkout_restore.RestoreOutcome(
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
            # Keep each selected source whose listing failed in the normal selection and
            # control-path checks.
            targets += tuple(
                str(source_paths[source])
                for name in dict.fromkeys(named)
                if name in failed_mapped
                and (source := pipeline.get_template(name)["source"]) in source_paths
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
                    tracked_first=restorable is not None and bool(restorable.writable),
                )
            )
    finally:
        batch.save()

    outcomes.extend(unexpanded)
    success = _print_summary(outcomes, quiet)
    _raise_failures(outcomes)
    if not success:
        ctx.exit(1)
