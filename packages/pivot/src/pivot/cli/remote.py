from __future__ import annotations

import asyncio
import dataclasses
import functools
import pathlib
from typing import TYPE_CHECKING, NamedTuple

import click

from pivot import config, display, explain, names, project, registry, run_history, types
from pivot.cli import completion
from pivot.cli import decorators as cli_decorators
from pivot.cli import helpers as cli_helpers
from pivot.engine import graph as engine_graph
from pivot.remote import config as remote_config
from pivot.remote import run_cache
from pivot.remote import sync as transfer
from pivot.storage import cache, state, track

if TYPE_CHECKING:
    from collections.abc import Callable

    from pivot.expansion import Expansion
    from pivot.registry import MapTemplate, PipelineLike
    from pivot.remote import protocol
    from pivot.remote.run_cache import RemoteRef
    from pivot.status import WalkResult
    from pivot.storage import listing
    from pivot.types import StageExplanation

# Gets the listings at the records given (by hash): those read for expansion (a dry run's), the
# hashes downloaded into the cache (a fetch's or pull's), and why each one missing was not had
type _ListingFetch = Callable[
    [dict[str, types.DirHash]], tuple[dict[str, listing.DirListing], frozenset[str], list[str]]
]


@click.group()
def remote() -> None:
    """Manage remote storage for cache synchronization."""


@remote.command("list")
@cli_decorators.with_error_handling
def remote_list() -> None:
    """List configured remote storage locations."""
    remotes = remote_config.list_remotes()
    default = remote_config.get_default_remote()

    if not remotes:
        click.echo("No remotes configured.")
        click.echo("Use 'pivot config set remotes.<name> <url>' to add one.")
        return

    for name, url in remotes.items():
        marker = " (default)" if name == default else ""
        shown_url = display.redact_url_credentials(display.escape_control(url))
        click.echo(f"  {display.escape_control(name)}: {shown_url}{marker}")


def _get_targets_list(targets: tuple[str, ...]) -> list[str] | None:
    """Convert targets tuple to list, or None if empty."""
    return list(targets) if targets else None


# The key an instance output's path is placed with, to find where a key goes in that path. A
# key holds no NUL (``lock.variant_name_error``), so it is never mistaken for one.
_OPEN_KEY = "\x00"


def _instance_output(target: str, pipeline: PipelineLike) -> str | None:
    """The instance of a mapped stage (``Pipeline.map``) that writes output path ``target``,
    from the working directory, or a file inside it when the output is a directory:
    ``data/p/cut@a.yaml`` is written by ``p/cut@a``. None for any other path. The instances
    need not be expanded: the path is matched against where each output of the mapped stage is
    placed (``store.relative_output_path``), the key left open, so the key need not exist."""
    from pivot.storage import store as store_mod

    relative = project.relative_within(
        project.normalize_path(target, base=pathlib.Path.cwd()), project.get_project_root()
    )
    if relative is None:
        return None
    path = relative.as_posix()
    for name in pipeline.list_templates():
        for out in pipeline.get_template(name)["info"]["outs"]:
            open_identity = types.ArtifactIdentity(f"{name}@{_OPEN_KEY}", out.identity.key)
            placed = store_mod.relative_output_path(
                dataclasses.replace(out, identity=open_identity)
            )
            head, _, tail = placed.as_posix().partition(_OPEN_KEY)
            if not path.startswith(head):
                continue
            segment, slash, inner = path[len(head) :].partition("/")
            if not tail or tail.startswith("/"):
                # A directory or keyed output: the key is a whole directory name
                key = segment
                after = slash + inner
                matched = after == tail or (
                    out.tag is types.ArtifactTag.DIRECTORY and after.startswith(tail + "/")
                )
            else:
                # A single file: the key runs up to the output's extension
                key = segment.removesuffix(tail)
                matched = not slash and segment.endswith(tail)
            if matched and key and registry.template_of(f"{name}@{key}", [name]) == name:
                return f"{name}@{key}"
    return None


def _mapped_targets(
    targets: tuple[str, ...], pipeline: PipelineLike
) -> dict[str, tuple[str, str | None]]:
    """Each target that names a mapped stage (``Pipeline.map``), by the mapped stage's name, an
    instance's (``cli_helpers.mapped_name``) or an output path an instance writes
    (``_instance_output``): the mapped stage, and the instance named (None for the mapped
    stage itself)."""
    templates = pipeline.list_templates()
    mapped = dict[str, tuple[str, str | None]]()
    for target in targets:
        name = cli_helpers.mapped_name(target, templates) or _instance_output(target, pipeline)
        if name in templates:
            mapped[target] = (name, None)
        elif name is not None and (template := registry.template_of(name, templates)):
            mapped[target] = (template, name)
    return mapped


def _refuse_mapped_targets(mapped: dict[str, tuple[str, str | None]], result: Expansion) -> None:
    """Refuse each target of ``mapped`` (``_mapped_targets``) whose mapped stage did not
    expand, saying why, and each one naming an instance the expansion did not add.

    Raises:
        click.ClickException: Naming each such target.
    """
    refusals = dict[str, None]()
    for target, (template, instance) in mapped.items():
        if template in result["not_expanded"]:
            refusals[f"'{template}' is not yet expanded: {result['not_expanded'][template]}"] = None
        elif instance is not None and instance not in result["expanded"][template]:
            refusals[f"'{target}': mapped stage '{template}' has no instance '{instance}'"] = None
    if refusals:
        raise click.ClickException("; ".join(refusals))


def _expand_mapped_targets(
    targets: tuple[str, ...],
    pipeline: PipelineLike | None,
    *,
    fetch_listings: _ListingFetch | None = None,
    remote: RemoteRef | None = None,
) -> tuple[tuple[str, ...], frozenset[str], WalkResult | None]:
    """``targets`` with each mapped stage (``Pipeline.map``) named in them replaced by its
    instances, its producer current (``cli_helpers.expand_mapped_stages``). Without targets
    nothing is expanded: every cached object, or every remote one, is transferred.

    ``fetch_listings`` gets the listings this clone lacks of the directories that the targets'
    mapped stages are mapped over: the mapped stages the targets name (``_mapped_targets``) and
    those these are mapped over (``cli_helpers.templates_and_upstream``), no other. A fetch or
    pull downloads them into the cache, a dry run reads them into a temporary directory. Then
    the mapped stages expand again. Returns the targets and the hashes downloaded, which the
    transfer that follows counts (``transfer.pull``'s ``prefetched``).

    With ``remote`` (`pivot pull --remote-run-cache`), the run-cache walk on it decides whether
    each producer is current (``cli_helpers.expand_mapped_stages_walked``), also with no
    targets, so every instance is walked; the walk is returned third (None without ``remote``).

    Raises:
        click.ClickException: A target names a mapped stage that is not expanded, saying why;
            one whose listing could not be fetched, naming the listing; or an instance the
            expansion does not add.
    """
    if pipeline is None or (not targets and remote is None):
        return targets, frozenset(), None
    walked: WalkResult | None = None
    if remote is None:
        result, _ = cli_helpers.expand_mapped_stages()
    else:
        result, walked = cli_helpers.expand_mapped_stages_walked(remote)
    if not targets:
        return targets, frozenset(), walked
    mapped = _mapped_targets(targets, pipeline)
    needed = cli_helpers.templates_and_upstream(
        dict.fromkeys(template for template, _ in mapped.values()), pipeline
    )
    records = {
        result["listings"][name]["hash"]: result["listings"][name]
        for name in needed
        if name in result["listings"]
    }
    downloaded = frozenset[str]()
    if records and fetch_listings is not None:
        fetched, downloaded, errors = fetch_listings(records)
        if remote is None:
            result, _ = cli_helpers.expand_mapped_stages(fetched=fetched)
        else:
            result, walked = cli_helpers.expand_mapped_stages_walked(remote, fetched=fetched)
        unfetched = sorted(name for name in needed if name in result["listings"])
        if unfetched:
            cli_helpers.print_transfer_errors(errors)
            raise click.ClickException(
                "; ".join(
                    f"'{name}' cannot expand: the listing of "
                    + f"'{types.identity_key(pipeline.get_template(name)['source'])}' "
                    + f"({result['listings'][name]['hash']}) could not be fetched from the remote"
                    for name in unfetched
                )
            )
    _refuse_mapped_targets(mapped, result)
    return cli_helpers.require_expanded_targets(targets, result), downloaded, walked


def _templates(pipeline: PipelineLike | None) -> dict[str, MapTemplate] | None:
    """The pipeline's mapped stages (``Pipeline.map``), by name, for ``transfer``'s target set."""
    if pipeline is None:
        return None
    return {name: pipeline.get_template(name) for name in pipeline.list_templates()}


def _fetch_listings(
    cache_dir: pathlib.Path,
    state_dir: pathlib.Path,
    remote_storage: protocol.RemoteStorage,
    remote_name: str,
    jobs: int,
    records: dict[str, types.DirHash],
) -> tuple[dict[str, listing.DirListing], frozenset[str], list[str]]:
    """Download the directory listings at ``records`` from the remote into the cache, where
    expansion reads them (``_ListingFetch``)."""
    with state.StateDB(state_dir) as state_db:
        summary, downloaded = transfer.fetch_objects(
            cache_dir, remote_storage, state_db, remote_name, set(records), jobs
        )
    return {}, downloaded, summary["errors"]


def _read_listings(
    remote_storage: protocol.RemoteStorage, jobs: int, records: dict[str, types.DirHash]
) -> tuple[dict[str, listing.DirListing], frozenset[str], list[str]]:
    """Read the directory listings at ``records`` from the remote into a temporary directory,
    for a dry run's expansion: nothing is written to the cache (``_ListingFetch``)."""
    listings, errors = transfer.read_remote_listings(remote_storage, records, jobs)
    return listings, frozenset(), errors


class _Unlocked(NamedTuple):
    """The stages of a pull's targets that have no lock, as the run-cache walk decides them."""

    stages: list[str]  # in target order (``transfer.row_stages``)
    walked: WalkResult
    explained: dict[str, StageExplanation]  # each one's explanation, its upstream counted


def _walk_unlocked(
    targets: list[str] | None,
    remote: RemoteRef,
    walked: WalkResult | None,
    state_dir: pathlib.Path,
    cache_dir: pathlib.Path,
) -> _Unlocked:
    """The stages of ``targets`` (every stage with none; ``transfer.row_stages``) that have no
    lock, each decided with the stages above it by the run-cache walk on ``remote``
    (``status.walk_run_cache``), from what the expansion's walk (``walked``) decided.

    Raises:
        click.ClickException: The walk could not reach the remote, with the cause (the walk
            named the remote on stderr).
    """
    from pivot import status as status_mod

    pipeline = cli_helpers.get_pipeline()
    all_stages = cli_helpers.get_all_stages()
    stages = transfer.row_stages(targets, all_stages)
    locks = explain.read_locks(stages, all_stages, state_dir, cache_dir / "files")
    unlocked = [name for name in stages if locks[name] is None]
    if not unlocked:
        return _Unlocked([], walked or status_mod.WalkResult({}, {}, {}, {}, {}), {})
    graph = engine_graph.build_graph(all_stages)
    order = engine_graph.get_execution_order(
        engine_graph.get_stage_dag(graph), unlocked, single_stage=False
    )
    result = status_mod.walk_run_cache(
        order, all_stages, pipeline, remote, force=False, allow_missing=False, known=walked
    )
    for miss in result.misses.values():
        if miss.kind == "unreachable":
            raise click.ClickException(miss.detail)
    explained = status_mod.get_pipeline_explanations(
        unlocked, False, all_stages, pipeline, graph=graph, remote=remote, walked=result
    )
    return _Unlocked(unlocked, result, {exp["stage_name"]: exp for exp in explained})


def _not_fetched(stage: str, explanation: StageExplanation) -> str:
    """The line that says why a pull fetches no row for ``stage``: the stage above it that runs
    first, so its key is not known yet, or its own reason."""
    from pivot import status as status_mod

    upstream = explanation["upstream_stale"]
    reason = (
        f"{status_mod.UPSTREAM_STALE_REASON_PREFIX} ({', '.join(upstream)})"
        if upstream
        else explanation["reason"]
    )
    return f"  {stage}: {display.escape_control(reason, keep_newlines=True)}"


def _row_run_key(stage: str, walked: WalkResult) -> str:
    """The 64-hex run key of the row the walk resolved ``stage`` from: the key of the lock a
    restore of it writes (``WalkResult.restored_locks``)."""
    restored = walked.restored_locks[stage]
    info = cli_helpers.get_stage(stage)
    return run_history.stage_run_key(
        restored["code_manifest"],
        restored["params"],
        info["deps"].values(),
        restored["dep_hashes"],
        info["outs"],
    )


def _is_remote_hit(explanation: StageExplanation) -> bool:
    return "source" in explanation and explanation["source"] == "remote"


class _RowsPulled(NamedTuple):
    """What the row step of `pivot pull --remote-run-cache` did."""

    lines: list[str]  # its lines of output: the count line, then one per stage
    unlocked: list[str]  # the target stages with no lock, which it checks out nothing for
    failed: bool  # a row or an object it named could not be fetched


def _pull_rows(  # noqa: PLR0913 - the targets, the remote as both sides name it, and the stores
    targets: list[str] | None,
    remote: RemoteRef,
    remote_storage: protocol.RemoteStorage,
    walked: WalkResult | None,
    state_dir: pathlib.Path,
    cache_dir: pathlib.Path,
) -> _RowsPulled:
    """Fetch the run-cache row of each target stage with no lock that the walk resolves from the
    remote (``_walk_unlocked``), and each object it names that the cache lacks, checked against
    its hash (``run_cache.fetch_row``), and file the row locally with the run id
    ``run_history.REMOTE_RUN_ID`` (``StateDB.apply_deferred_writes``), so `pivot repro` restores
    the stage with no run and no network. No lock is written. No line when no target stage
    lacks a lock."""
    unlocked = _walk_unlocked(targets, remote, walked, state_dir, cache_dir)
    if not unlocked.stages:
        return _RowsPulled([], [], False)
    files_dir = cache_dir / "files"
    shown = display.escape_control(remote.name)
    lines = list[str]()
    fetched = 0
    failed = False
    with state.StateDB(state_dir) as project_db:
        for stage in unlocked.stages:
            explanation = unlocked.explained[stage]
            if not _is_remote_hit(explanation):
                lines.append(_not_fetched(stage, explanation))
                continue
            run_key = _row_run_key(stage, unlocked.walked)
            info = cli_helpers.get_stage(stage)
            hit, downloaded = asyncio.run(
                run_cache.fetch_row(remote_storage, stage, run_key, info["outs"], files_dir)
            )
            project_db.remote_hashes_add(remote.name, downloaded)
            if isinstance(hit, run_cache.RowMiss):
                failed = True
                detail = display.escape_control(hit.detail)
                lines.append(f"  {stage}: remote run cache: {detail}")
                continue
            entry = hit.entry.copy()
            entry["run_id"] = run_history.REMOTE_RUN_ID
            with state.StateDB(registry.get_stage_state_dir(info, state_dir)) as stage_db:
                stage_db.apply_deferred_writes(
                    stage,
                    [types.identity_key(out.identity) for out in info["outs"]],
                    types.DeferredWrites(run_cache_input_hash=run_key[:16], run_cache_entry=entry),
                )
            fetched += 1
            lines.append(f"  {stage}: row fetched; pivot repro restores it with no run")
    without = len(unlocked.stages) - fetched
    head = f"Run-cache rows from '{shown}': {fetched} fetched, {without} without a row"
    return _RowsPulled([head, *lines], unlocked.stages, failed)


def _pull_rows_dry_run(
    targets: list[str] | None,
    remote: RemoteRef,
    remote_storage: protocol.RemoteStorage,
    walked: WalkResult | None,
    state_dir: pathlib.Path,
    cache_dir: pathlib.Path,
) -> list[str]:
    """What ``_pull_rows`` would fetch, fetching and filing nothing: for each target stage with
    no lock, the row it would fetch and how many objects that row names that the cache lacks
    (``run_cache.lookup_row``), or why it would fetch none."""
    unlocked = _walk_unlocked(targets, remote, walked, state_dir, cache_dir)
    files_dir = cache_dir / "files"
    shown = display.escape_control(remote.name)
    lines = list[str]()
    for stage in unlocked.stages:
        explanation = unlocked.explained[stage]
        if not _is_remote_hit(explanation):
            lines.append(_not_fetched(stage, explanation))
            continue
        hit = asyncio.run(
            run_cache.lookup_row(
                remote_storage,
                stage,
                _row_run_key(stage, unlocked.walked),
                cli_helpers.get_stage(stage)["outs"],
                files_dir,
            )
        )
        if isinstance(hit, run_cache.RowMiss):
            lines.append(f"  {stage}: remote run cache: {display.escape_control(hit.detail)}")
            continue
        lacking = [
            content_hash
            for content_hash in hit.objects
            if cache.resolve_cache_object_path(files_dir, content_hash, notice=False) is None
        ]
        lines.append(
            f"Would fetch the run-cache row of {stage} from '{shown}' ({len(lacking)} objects)"
        )
    return lines


def _checked_out_targets(targets: tuple[str, ...], unlocked: list[str]) -> tuple[str, ...]:
    """``targets`` without each whose stage has no lock (``unlocked``): a pull checks out
    nothing for such a stage, whose row it fetched or whose reason it named."""
    if not unlocked:
        return targets
    all_stages = cli_helpers.get_all_stages()
    left_out = set(unlocked)
    return tuple(
        target
        for target in targets
        if not (stages := transfer.row_stages([target], all_stages))
        or not left_out.issuperset(stages)
    )


def _normalize_cli_targets(
    targets: tuple[str, ...],
    known_stages: set[str] | None = None,
) -> tuple[str, ...]:
    """Normalize CLI file targets by resolving from cwd and stripping .pvt suffixes.

    Stage names (matched against known_stages) are passed through unchanged.
    File paths are resolved relative to cwd (not project root) and .pvt
    suffixes are stripped to get the data file path.
    """
    normalized = list[str]()
    project_root = project.get_project_root()

    for target in targets:
        if known_stages is not None:
            identity = types.identity_from_key(target)
            stage_name = names.resolve_stage_name(identity.producer, dict.fromkeys(known_stages))
            if stage_name in known_stages:
                normalized.append(
                    types.identity_key(types.ArtifactIdentity(stage_name, identity.key))
                )
                continue

        original = target
        target_path = pathlib.Path(target)
        if target_path.suffix == ".pvt":
            target = str(track.get_data_path(target_path))

        relative = project.relative_within(
            project.normalize_path(target, base=pathlib.Path.cwd()), project_root
        )
        if relative is None:
            raise click.ClickException(f"Target '{original}' resolves outside project root")

        normalized.append(str(project_root / relative))

    return tuple(normalized)


@cli_decorators.pivot_command(allow_all=True)
@click.argument("targets", nargs=-1, shell_complete=completion.complete_targets)
@click.option("-r", "--remote", "remote_name", help="Remote name (uses default if not specified)")
@click.option("--dry-run", "-n", is_flag=True, help="Show what would be pushed")
@click.option("-j", "--jobs", type=click.IntRange(min=1), default=None, help="Parallel upload jobs")
@click.option(
    "--remote-run-cache/--no-remote-run-cache",
    "remote_run_cache",
    default=None,
    help="Also push the run-cache row of each stage pushed that has a lock and a local row at its "
    + "key, once the remote itself holds every object the row names, so that `pivot repro "
    + "--remote-run-cache` in another clone restores the stage with no run. Default: the "
    + "remote.run_cache config key.",
)
@click.pass_context
def push(
    ctx: click.Context,
    targets: tuple[str, ...],
    remote_name: str | None,
    dry_run: bool,
    jobs: int | None,
    remote_run_cache: bool | None,
) -> None:
    """Push cached outputs to remote storage.

    TARGETS can be stage names or file paths. If specified, pushes those outputs: what
    'pivot pull' of the same targets fetches. Otherwise, pushes all cached files. An object the
    remote lacks and the local cache does not hold fails the push, naming it. With
    --remote-run-cache, the run-cache row of each stage pushed follows its objects; a row that
    cannot be pushed fails the push, naming its stage.
    """
    cli_ctx = cli_helpers.get_cli_context(ctx)
    quiet = cli_ctx["quiet"]
    jobs = jobs if jobs is not None else config.get_remote_jobs()

    # A dry run uploads and caches nothing and leaves the remote index as it is; it locates the
    # cache and state directories without creating them. Expanding the mapped stages
    # (Pipeline.map) its targets name opens the state database, which creates state.lmdb in the
    # state directory when it has none.
    cache_dir = config.locate_cache_dir() if dry_run else config.get_cache_dir()
    state_dir = config.locate_state_dir() if dry_run else config.get_state_dir()
    # The rows go where the objects go, with -r NAME too
    rows_on = (
        cli_helpers.remote_run_cache_ref(remote_run_cache, remote_name=remote_name) is not None
    )
    remote_storage, resolved_name = transfer.create_remote_from_name(remote_name)

    # Per-stage state_dir lookup when pipeline is available (e.g., --all mode)
    pipeline = cli_decorators.get_pipeline_from_context()
    targets, _, _ = _expand_mapped_targets(targets, pipeline)
    all_stages = cli_helpers.get_all_stages() if pipeline is not None else None
    templates = _templates(pipeline)

    stage_names = set(all_stages) if all_stages is not None else None
    normalized = _normalize_cli_targets(targets, known_stages=stage_names)
    targets_list = _get_targets_list(normalized)

    shown = display.escape_control(resolved_name)
    # Under the option: the row line, whether any stage has a row to push, each row's error,
    # and whether a row push failed
    row_line: str | None = None
    has_rows = False
    row_errors = list[str]()
    rows_failed = False
    if dry_run:
        with state.open_readonly(state_dir, create=False) as readonly_db:
            result = transfer.push_dry_run(
                cache_dir,
                state_dir,
                remote_storage,
                readonly_db,
                resolved_name,
                targets_list,
                jobs,
                all_stages=all_stages,
                templates=templates,
                run_cache=rows_on,
            )
        if "rows" in result:
            staged = result["rows"]
            has_rows = bool(staged)
            row_line = (
                f"Would push run-cache rows to '{shown}': "
                + ", ".join(display.escape_control(stage) for stage in staged)
                if staged
                else f"Would push no run-cache rows to '{shown}'"
            )
    else:
        # Remote hash tracking is project-level (not per-stage), so use the
        # project-level StateDB regardless of --all mode.
        with (
            state.StateDB(state_dir) as state_db,
            cli_helpers.TransferProgress("Uploaded", quiet=quiet) as progress,
        ):
            pushed = transfer.push(
                cache_dir,
                state_dir,
                remote_storage,
                state_db,
                resolved_name,
                targets_list,
                jobs,
                progress.callback,
                all_stages=all_stages,
                templates=templates,
                run_cache=rows_on,
            )
        result = pushed
        if "rows" in pushed:
            rows = pushed["rows"]
            has_rows = bool(rows)
            row_line = cli_helpers.row_pushes_line(
                f"Run-cache rows to '{shown}'", rows.values(), not_committed=False
            )
            row_errors = [
                f"{stage}: {row.detail}"
                for stage, row in rows.items()
                if row.outcome in ("unreadable", "failed")
            ]
            rows_failed = any(row.outcome == "failed" for row in rows.values())

    transferred = result["transferred"]
    skipped = result["skipped"]
    failed = result["failed"]
    if not transferred + skipped + failed:
        if not quiet:
            click.echo("No files to push")
        # With no file to push, a row to push still goes
        if not has_rows:
            return
    elif not quiet:
        if dry_run:
            click.echo(f"Would push {transferred} file(s) to '{shown}'")
        else:
            click.echo(
                f"Pushed to '{shown}': {transferred} transferred, {skipped} skipped, "
                + f"{failed} failed"
            )
    if row_line is not None and not quiet:
        click.echo(row_line)

    # Always print errors to stderr and exit non-zero on failures
    cli_helpers.print_transfer_errors(result["errors"])
    cli_helpers.print_transfer_errors(row_errors)
    if failed > 0 or rows_failed:
        raise SystemExit(1)


@cli_decorators.pivot_command(allow_all=True)
@click.argument("targets", nargs=-1, shell_complete=completion.complete_targets)
@click.option("-r", "--remote", "remote_name", help="Remote name (uses default if not specified)")
@click.option("--dry-run", "-n", is_flag=True, help="Show what would be fetched")
@click.option(
    "-j", "--jobs", type=click.IntRange(min=1), default=None, help="Parallel download jobs"
)
@click.pass_context
def fetch(
    ctx: click.Context,
    targets: tuple[str, ...],
    remote_name: str | None,
    dry_run: bool,
    jobs: int | None,
) -> None:
    """Fetch cached outputs from remote storage to local cache.

    TARGETS can be stage names or file paths. If specified, fetches those
    outputs: what 'pivot checkout' of the same targets restores. Otherwise,
    fetches all available files from remote.

    This command only downloads to the local cache. Use 'pivot pull' to also
    restore files to your workspace, or 'pivot checkout' to restore from cache.
    """
    cli_ctx = cli_helpers.get_cli_context(ctx)
    quiet = cli_ctx["quiet"]
    jobs = jobs if jobs is not None else config.get_remote_jobs()

    # A dry run downloads and caches nothing and leaves the remote index as it is; it locates the
    # cache and state directories without creating them, and reads a listing it needs from the
    # remote into a temporary directory (_read_listings). Expanding the mapped stages
    # (Pipeline.map) its targets name opens the state database, which creates state.lmdb in the
    # state directory when it has none.
    cache_dir = config.locate_cache_dir() if dry_run else config.get_cache_dir()
    state_dir = config.locate_state_dir() if dry_run else config.get_state_dir()
    remote_storage, resolved_name = transfer.create_remote_from_name(remote_name)

    # Per-stage state_dir lookup when pipeline is available (e.g., --all mode). A mapped stage
    # whose producer is current but whose listing this clone lacks expands once fetch fetched it.
    pipeline = cli_decorators.get_pipeline_from_context()
    targets, prefetched, _ = _expand_mapped_targets(
        targets,
        pipeline,
        fetch_listings=functools.partial(_read_listings, remote_storage, jobs)
        if dry_run
        else functools.partial(
            _fetch_listings, cache_dir, state_dir, remote_storage, resolved_name, jobs
        ),
    )
    all_stages = cli_helpers.get_all_stages() if pipeline is not None else None
    templates = _templates(pipeline)

    stage_names = set(all_stages) if all_stages is not None else None
    normalized = _normalize_cli_targets(targets, known_stages=stage_names)
    targets_list = _get_targets_list(normalized)

    if dry_run:
        result = transfer.pull_dry_run(
            cache_dir,
            state_dir,
            remote_storage,
            resolved_name,
            targets_list,
            jobs,
            all_stages=all_stages,
            templates=templates,
        )
        if not quiet:
            shown = display.escape_control(resolved_name)
            click.echo(f"Would fetch {result['transferred']} file(s) from '{shown}'")
        cli_helpers.print_transfer_errors(result["errors"])
        if result["failed"] > 0:
            raise SystemExit(1)
        return

    with (
        state.StateDB(state_dir) as state_db,
        cli_helpers.TransferProgress("Downloaded", quiet=quiet) as progress,
    ):
        result = transfer.pull(
            cache_dir,
            state_dir,
            remote_storage,
            state_db,
            resolved_name,
            targets_list,
            jobs,
            progress.callback,
            all_stages=all_stages,
            templates=templates,
            prefetched=prefetched,
        )

    if not quiet:
        transferred = result["transferred"]
        skipped = result["skipped"]
        failed = result["failed"]
        shown = display.escape_control(resolved_name)
        click.echo(
            f"Fetched from '{shown}': {transferred} transferred, {skipped} skipped, {failed} failed"
        )

    cli_helpers.print_transfer_errors(result["errors"])
    if result["failed"] > 0:
        raise SystemExit(1)


@cli_decorators.pivot_command(allow_all=True)
@click.argument("targets", nargs=-1, shell_complete=completion.complete_targets)
@click.option("-r", "--remote", "remote_name", help="Remote name (uses default if not specified)")
@click.option("--dry-run", "-n", is_flag=True, help="Show what would be pulled")
@click.option(
    "-j", "--jobs", type=click.IntRange(min=1), default=None, help="Parallel download jobs"
)
@click.option("--force", "-f", is_flag=True, help="Overwrite existing workspace files")
@click.option(
    "--only-missing",
    is_flag=True,
    help="Only restore files that don't exist in workspace",
)
@click.option(
    "--remote-run-cache/--no-remote-run-cache",
    "remote_run_cache",
    default=None,
    help="Also fetch the run-cache row of each stage pulled that has no lock and that the remote's "
    + "rows resolve at its current key (as `pivot status --remote-run-cache` decides it), with "
    + "each object it names, and file it locally, so that `pivot repro` restores the stage with "
    + "no run; no lock is written and nothing of such a stage is checked out. Default: the "
    + "remote.run_cache config key.",
)
@cli_decorators.checkout_mode_option
@click.pass_context
def pull(  # noqa: PLR0913 - one value per option
    ctx: click.Context,
    targets: tuple[str, ...],
    remote_name: str | None,
    dry_run: bool,
    jobs: int | None,
    force: bool,
    only_missing: bool,
    remote_run_cache: bool | None,
    checkout_mode: str | None,
) -> None:
    """Pull cached outputs from remote and restore to workspace.

    Combines 'fetch' (download from remote) and 'checkout' (restore to workspace).
    This matches the behavior of 'git pull' and 'dvc pull'.

    TARGETS can be stage names or file paths. If specified, pulls those
    outputs: what 'pivot checkout' of the same targets restores. Otherwise,
    pulls all available files. With --remote-run-cache, a stage pulled that has no
    lock gets its run-cache row from the remote when the remote holds one for it.
    """
    if force and only_missing:
        raise click.ClickException("--force and --only-missing are mutually exclusive")

    cli_ctx = cli_helpers.get_cli_context(ctx)
    quiet = cli_ctx["quiet"]
    jobs = jobs if jobs is not None else config.get_remote_jobs()

    # A dry run downloads, caches and restores nothing and leaves the remote index as it is; it
    # locates the cache and state directories without creating them, and reads a listing it
    # needs from the remote into a temporary directory (_read_listings). Expanding the mapped
    # stages (Pipeline.map) its targets name opens the state database, which creates state.lmdb
    # in the state directory when it has none.
    cache_dir = config.locate_cache_dir() if dry_run else config.get_cache_dir()
    state_dir = config.locate_state_dir() if dry_run else config.get_state_dir()
    # The rows come from where the objects come from, with -r NAME too
    rows_from = cli_helpers.remote_run_cache_ref(remote_run_cache, remote_name=remote_name)
    remote_storage, resolved_name = transfer.create_remote_from_name(remote_name)

    # Per-stage state_dir lookup when pipeline is available (e.g., --all mode). A mapped stage
    # whose producer is current but whose listing this clone lacks expands once pull fetched it.
    pipeline = cli_decorators.get_pipeline_from_context()
    targets, prefetched, walked = _expand_mapped_targets(
        targets,
        pipeline,
        fetch_listings=functools.partial(_read_listings, remote_storage, jobs)
        if dry_run
        else functools.partial(
            _fetch_listings, cache_dir, state_dir, remote_storage, resolved_name, jobs
        ),
        remote=rows_from,
    )
    all_stages = cli_helpers.get_all_stages() if pipeline is not None else None
    templates = _templates(pipeline)
    # Rows are a stage's: with no pipeline there is none to fetch
    if pipeline is None:
        rows_from = None

    stage_names = set(all_stages) if all_stages is not None else None
    normalized = _normalize_cli_targets(targets, known_stages=stage_names)
    targets_list = _get_targets_list(normalized)

    # Fail early if no pipeline and no targets specified (unless --all was used)
    use_all = cli_decorators.get_all_pipelines_from_context()
    if pipeline is None and not targets_list and not use_all:
        raise click.UsageError(
            "No pipeline found. Use --all to pull from all pipelines, or specify file targets."
        )

    # Dry-run: show what would be fetched, don't proceed to checkout
    if dry_run:
        result = transfer.pull_dry_run(
            cache_dir,
            state_dir,
            remote_storage,
            resolved_name,
            targets_list,
            jobs,
            all_stages=all_stages,
            templates=templates,
        )
        if not quiet:
            shown = display.escape_control(resolved_name)
            click.echo(f"Would pull {result['transferred']} file(s) from '{shown}'")
        if rows_from is not None:
            row_lines = _pull_rows_dry_run(
                targets_list, rows_from, remote_storage, walked, state_dir, cache_dir
            )
            if not quiet:
                for line in row_lines:
                    click.echo(line)
        cli_helpers.print_transfer_errors(result["errors"])
        if result["failed"] > 0:
            raise SystemExit(1)
        return

    # Step 1: Fetch from remote to cache
    with (
        state.StateDB(state_dir) as state_db,
        cli_helpers.TransferProgress("Downloaded", quiet=quiet) as progress,
    ):
        fetch_result = transfer.pull(
            cache_dir,
            state_dir,
            remote_storage,
            state_db,
            resolved_name,
            targets_list,
            jobs,
            progress.callback,
            all_stages=all_stages,
            templates=templates,
            prefetched=prefetched,
        )

    if not quiet:
        transferred = fetch_result["transferred"]
        skipped = fetch_result["skipped"]
        failed = fetch_result["failed"]
        shown = display.escape_control(resolved_name)
        click.echo(
            f"Fetched from '{shown}': {transferred} transferred, {skipped} skipped, {failed} failed"
        )

    # Step 1b, with --remote-run-cache: the run-cache row of each stage pulled with no lock
    rows = (
        _RowsPulled([], [], False)
        if rows_from is None
        else _pull_rows(targets_list, rows_from, remote_storage, walked, state_dir, cache_dir)
    )
    if not quiet:
        for line in rows.lines:
            click.echo(line)

    cli_helpers.print_transfer_errors(fetch_result["errors"])

    # If fetch had failures, exit without checkout
    if fetch_result["failed"] > 0 or rows.failed:
        raise SystemExit(1)

    # A stage with no lock has nothing to check out; with every target such a stage, nothing is
    checked_out = _checked_out_targets(normalized, rows.unlocked)
    if normalized and not checked_out:
        return

    # Step 2: Checkout from cache to workspace
    # Import here to avoid circular imports at module level
    from pivot.cli import checkout as checkout_mod

    # Default to only_missing=True to avoid "already exists" errors
    if not force and not only_missing:
        only_missing = True

    ctx.invoke(
        checkout_mod.checkout,
        targets=checked_out,
        checkout_mode=checkout_mode,
        force=force,
        only_missing=only_missing,
    )
