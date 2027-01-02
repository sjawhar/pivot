from __future__ import annotations

import asyncio
import functools
import pathlib
from typing import TYPE_CHECKING, NamedTuple

import click

from pivot import config, display, names, project, registry, run_history, types
from pivot.cli import completion
from pivot.cli import decorators as cli_decorators
from pivot.cli import helpers as cli_helpers
from pivot.remote import batch, protocol, run_cache
from pivot.remote import config as remote_config
from pivot.remote import sync as transfer
from pivot.storage import disk, state, track

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping

    from pivot.expansion import Expansion, MissingListing
    from pivot.registry import MapTemplate, PipelineLike, RegistryStageInfo
    from pivot.status import WalkResult
    from pivot.storage import listing
    from pivot.types import StageExplanation

# Gets the listings at the records given (by hash), each with who records it: those read for
# expansion (a dry run's), the hashes downloaded into the cache (a fetch's or pull's), and why
# each one missing was not had
type _ListingFetch = Callable[
    [dict[str, MissingListing]], tuple[dict[str, listing.DirListing], frozenset[str], list[str]]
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
        shown_url = display.safe_line(url)
        click.echo(f"  {display.escape_control(name)}: {shown_url}{marker}")


def _get_targets_list(targets: tuple[str, ...]) -> list[str] | None:
    """Convert targets tuple to list, or None if empty."""
    return list(targets) if targets else None


def _instance_output(target: str, pipeline: PipelineLike) -> str | None:
    """The instance of a mapped stage (``Pipeline.map``) that writes output path ``target``,
    from the working directory, or a file inside it when the output is a directory:
    ``data/p/cut@a.yaml`` is written by ``p/cut@a``. None for any other path. The instances
    need not be expanded: the path is matched against where each output of the mapped stage is
    placed with the key left open (``store.instance_placement``), so the key need not exist."""
    from pivot import registry
    from pivot.storage import store as store_mod

    relative = project.relative_within(
        project.normalize_path(target, base=pathlib.Path.cwd()), project.get_project_root()
    )
    if relative is None:
        return None
    path = relative.as_posix()
    for name in pipeline.list_templates():
        for out in pipeline.get_template(name)["info"]["outs"]:
            placement = store_mod.instance_placement(name, out)
            head = f"{placement['directory'].as_posix()}/{placement['name_prefix']}"
            tail = placement["tail"]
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
    instance's (``names.resolve_target``) or an output path an instance writes
    (``_instance_output``): the mapped stage, and the instance named (None for the mapped
    stage itself)."""
    templates = pipeline.list_templates()
    stages = dict.fromkeys(pipeline.list_stages())
    mapped = dict[str, tuple[str, str | None]]()
    for target in targets:
        name = names.resolve_target(target, stages, templates) or _instance_output(target, pipeline)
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
            refusals[cli_helpers.not_expanded_target_message(template, result)] = None
        elif instance is not None and instance not in result["expanded"][template]:
            refusals[f"'{target}': mapped stage '{template}' has no instance '{instance}'"] = None
    if refusals:
        raise click.ClickException(display.join("; ", refusals))


def _expand_mapped_targets(
    targets: tuple[str, ...],
    pipeline: PipelineLike | None,
    *,
    fetch_listings: _ListingFetch | None = None,
    remote: run_cache.RemoteRef | None = None,
    jobs: int = batch.DEFAULT_CONCURRENCY,
) -> tuple[tuple[str, ...], frozenset[str], WalkResult | None]:
    """``targets`` with each mapped stage (``Pipeline.map``) named in them replaced by its
    instances, its producer current or brought up to date by a pull
    (``cli_helpers.expand_mapped_stages``'s ``pullable``: a transfer moves what a pull
    brings, so a clone that lacks the producer's outputs still names the instances). Without
    targets nothing is expanded: a fetch or pull reads every committed lock, an instance's
    included (``transfer.pull``), and a push sends every cached object.

    ``fetch_listings`` gets the listings this clone lacks of the directories that the targets'
    mapped stages are mapped over: the mapped stages the targets name (``_mapped_targets``) and
    those these are mapped over (``cli_helpers.templates_and_upstream``), no other. A fetch or
    pull downloads them into the cache, a dry run reads them into memory; then
    the mapped stages expand again. Returns the targets and the hashes downloaded, which the
    transfer that follows counts (``transfer.pull``'s ``prefetched``).

    With ``remote`` (`pivot pull --remote-run-cache`), the run-cache walk on it decides whether
    each producer is current (``cli_helpers.expand_mapped_stages``, ``jobs`` requests at once,
    the pull's limit), also with no targets, so every instance is walked. The expansion after a
    fetch keeps what that walk settled (``WalkResult.settled``): it reads again no row the first
    walk found, and decides again each stage a missing listing left stale. The walk is returned
    third (None without ``remote``).

    Raises:
        click.ClickException: A target names a mapped stage that is not expanded, saying why;
            one whose listing could not be fetched, naming the listing; or an instance the
            expansion does not add.
    """
    if pipeline is None or (not targets and remote is None):
        return targets, frozenset(), None
    result, expanded_walk = cli_helpers.expand_mapped_stages(remote, jobs=jobs, pullable=True)
    walked = None if remote is None else expanded_walk
    if not targets:
        return targets, frozenset(), walked
    mapped = _mapped_targets(targets, pipeline)
    needed = cli_helpers.templates_and_upstream(
        dict.fromkeys(template for template, _ in mapped.values()), pipeline
    )
    records = {
        result["listings"][name].record["hash"]: result["listings"][name]
        for name in needed
        if name in result["listings"]
    }
    downloaded = frozenset[str]()
    if records and fetch_listings is not None:
        fetched, downloaded, errors = fetch_listings(records)
        result, expanded_walk = cli_helpers.expand_mapped_stages(
            remote,
            fetched=fetched,
            known=None if walked is None else walked.settled(),
            jobs=jobs,
            pullable=True,
        )
        walked = None if remote is None else expanded_walk
        unfetched = sorted(name for name in needed if name in result["listings"])
        if unfetched:
            cli_helpers.print_transfer_errors(errors)
            raise click.ClickException(
                "; ".join(
                    f"'{name}' cannot expand: the listing of "
                    + f"'{types.identity_key(pipeline.get_template(name)['source'])}' "
                    + f"({result['listings'][name].record['hash']}) could not be fetched from "
                    + "the remote"
                    for name in unfetched
                )
            )
    _refuse_mapped_targets(mapped, result)
    return cli_helpers.require_expanded_targets(targets, result), downloaded, walked


def _unmoved(*, rows: bool) -> str:
    """What a transfer without targets moves of each stage beside its objects: its run-cache row
    (``rows``), and with ``core.watch_undeclared`` on, what the runs that made its result used."""
    records = "records of what their runs used"
    if not config.get_watch_undeclared():
        return "run-cache rows"
    return f"run-cache rows and the {records}" if rows else records


def _instances_once_pulled(
    targets: tuple[str, ...], pipeline: PipelineLike | None, done: str
) -> Callable[[], dict[str, RegistryStageInfo]] | None:
    """For a fetch or pull without targets, the stages whose records come, read once the objects
    came (``transfer.pull``'s ``used_stages``): a listing that came with them can first name a
    mapped stage's instances (``_expand_every_instance``)."""
    if targets or pipeline is None:
        return None
    return functools.partial(_expand_every_instance, pipeline, _unmoved(rows=False), done)


def _expand_every_instance(
    pipeline: PipelineLike, what: str, done: str
) -> dict[str, RegistryStageInfo]:
    """Every stage of the pipeline, each mapped stage's instances included, for a transfer
    without targets of the run-cache rows or, with ``core.watch_undeclared`` on, of what each
    result's run used (``used.push_all``, ``used.pull_all``): the objects travel without it, as
    they are read from every lock, but a row or record is a stage's, and a pipeline lists an
    instance only once expanded (``cli_helpers.expand_mapped_stages``'s ``pullable``, as `pivot
    pull --remote-run-cache` expands). A mapped stage that cannot expand is named, with why: the
    ``what`` of its instances are not ``done``. Where what a run used travels, so is one that waits
    for a stage before it: whoever gets its results would miss a change that this record shows."""
    expanded, _ = cli_helpers.expand_mapped_stages(pullable=True)
    watching = config.get_watch_undeclared()
    for name in pipeline.list_templates():
        if name in (expanded["not_expanded"] if watching else expanded["refused"]):
            click.echo(
                display.terminal_message(
                    display.compose(
                        "Warning: '{name}' cannot expand, so the {what} of its instances are "
                        + "not {done}: {why}",
                        name=name,
                        what=what,
                        done=done,
                        why=expanded["not_expanded"][name],
                    )
                ),
                err=True,
            )
    return cli_helpers.get_all_stages()


def _templates(pipeline: PipelineLike | None) -> dict[str, MapTemplate] | None:
    """The pipeline's mapped stages (``Pipeline.map``), by name, for ``transfer``'s target set."""
    if pipeline is None:
        return None
    return {name: pipeline.get_template(name) for name in pipeline.list_templates()}


def _listing_fetch(
    dry_run: bool,
    cache_dir: pathlib.Path,
    state_dir: pathlib.Path,
    remote_storage: protocol.RemoteStorage,
    remote_name: str,
    jobs: int,
) -> _ListingFetch:
    """How a fetch or pull gets a listing it lacks: a dry run reads it (``_read_listings``),
    any other downloads it into the cache (``_fetch_listings``)."""
    if dry_run:
        return functools.partial(_read_listings, remote_storage, jobs)
    return functools.partial(
        _fetch_listings, cache_dir, state_dir, remote_storage, remote_name, jobs
    )


def _fetch_listings(
    cache_dir: pathlib.Path,
    state_dir: pathlib.Path,
    remote_storage: protocol.RemoteStorage,
    remote_name: str,
    jobs: int,
    records: dict[str, MissingListing],
) -> tuple[dict[str, listing.DirListing], frozenset[str], list[str]]:
    """Download the directory listings at ``records`` from the remote into the cache, where
    expansion reads them (``_ListingFetch``)."""
    with state.StateDB(state_dir) as state_db:
        summary, downloaded = transfer.fetch_objects(
            cache_dir, remote_storage, state_db, remote_name, set(records), jobs
        )
    return {}, downloaded, summary["errors"]


def _read_listings(
    remote_storage: protocol.RemoteStorage, jobs: int, records: dict[str, MissingListing]
) -> tuple[dict[str, listing.DirListing], frozenset[str], list[str]]:
    """Read the directory listings at ``records`` from the remote into memory,
    for a dry run's expansion: nothing is written to the cache (``_ListingFetch``). Hash, count
    and size refusals use each record's words (``MissingListing.recorded_by``)."""
    listings, errors = transfer.read_remote_listings(
        remote_storage,
        {hash_: missing.record for hash_, missing in records.items()},
        jobs,
        recorded_by={hash_: missing.recorded_by for hash_, missing in records.items()},
    )
    return listings, frozenset(), errors


class _Unlocked(NamedTuple):
    """The stages of a pull's targets that have no lock, as the run-cache walk decides them."""

    stages: list[str]  # in target order (``transfer.row_stages``)
    walked: WalkResult
    explained: dict[str, StageExplanation]  # each one's explanation, its upstream counted


def _walk_unlocked(  # noqa: PLR0913 - the targets, the remote, the walk so far, the stores, jobs
    targets: list[str] | None,
    remote: run_cache.RemoteRef,
    walked: WalkResult | None,
    state_dir: pathlib.Path,
    cache_dir: pathlib.Path,
    jobs: int,
) -> _Unlocked:
    """The stages of ``targets`` (every stage with none; ``transfer.row_stages``) that have no
    lock, each decided with the stages above it by the run-cache walk on ``remote``
    (``status.walk_run_cache``, ``jobs`` requests at once), from what the expansion's walk
    (``walked``) decided.

    Raises:
        click.ClickException: The walk could not reach the remote, with the cause (the walk
            named the remote on stderr).
    """
    from pivot import explain
    from pivot import status as status_mod
    from pivot.engine import graph as engine_graph

    pipeline = cli_helpers.get_pipeline()
    all_stages = cli_helpers.get_all_stages()
    stages = transfer.row_stages(targets, all_stages)
    locks = explain.read_locks(stages, all_stages, state_dir, cache_dir / "files")
    unlocked = [name for name in stages if locks[name] is None]
    if not unlocked:
        return _Unlocked([], walked or status_mod.no_walk(), {})
    graph = engine_graph.build_graph(all_stages)
    stage_dag = engine_graph.get_stage_dag(graph)
    order = engine_graph.get_execution_order(stage_dag, unlocked, single_stage=False)
    result = status_mod.walk_run_cache(
        order,
        all_stages,
        pipeline,
        remote,
        stage_dag=stage_dag,
        force=False,
        known=walked,
        jobs=jobs,
    )
    for miss in result.misses.values():
        if miss.kind == "unreachable":
            raise click.ClickException(miss.detail)
    return _Unlocked(
        unlocked, result, {name: result.explanations[name].copy() for name in unlocked}
    )


def _not_fetched(stage: str, explanation: StageExplanation) -> str:
    """The line that says why a pull fetches no row for ``stage``: the stage above it that runs
    first, so its key is not known yet, or its own reason. Its layout is kept until the pull
    renders it with ``display.terminal_message``, which also hides its URLs' credentials."""
    from pivot import skip

    upstream = explanation["upstream_stale"]
    reason = (
        display.compose(
            "{prefix} ({stages})",
            prefix=skip.UPSTREAM_STALE_REASON_PREFIX,
            stages=display.join(", ", upstream),
        )
        if upstream
        else explanation["reason"]
    )
    return display.compose("  {stage}: {reason}", stage=stage, reason=reason)


def _unlocked_rows(unlocked: _Unlocked) -> Iterator[tuple[str, run_cache.RowHit | None]]:
    """Each stage of ``unlocked``, in its order, with the remote's row the walk resolves it from,
    as the walk read it at its run key (``WalkResult.hits``); None for a stage the walk resolves
    from no remote row, or that the run does not take as current (``WalkResult.current``: its
    step failed after the row was read), whose reason ``_not_fetched`` gives."""
    for stage in unlocked.stages:
        explanation = unlocked.explained[stage]
        if unlocked.walked.current(explanation) and types.is_remote_hit(explanation):
            yield stage, unlocked.walked.hits[stage]
        else:
            yield stage, None


class _RowsPulled(NamedTuple):
    """What the row step of `pivot pull --remote-run-cache` did."""

    lines: list[str]  # its lines of output: the count line, then one per stage
    unlocked: list[str]  # the target stages with no lock, which it checks out nothing for
    failed: bool  # a row was found whose objects could not be fetched


def _pull_rows(  # noqa: PLR0913 - the targets, the remote as both sides name it, the stores, jobs
    targets: list[str] | None,
    remote: run_cache.RemoteRef,
    remote_storage: protocol.RemoteStorage,
    walked: WalkResult | None,
    state_dir: pathlib.Path,
    cache_dir: pathlib.Path,
    jobs: int,
) -> _RowsPulled:
    """Fetch the run-cache row of each target stage with no lock that the walk resolves from the
    remote (``_walk_unlocked``): each object the row names that the cache lacks, checked against
    its hash (``run_cache.fetch_hit``: the walk read the row and asked the remote for those
    objects), then the row as the walk read it, filed locally with the run id
    ``run_history.REMOTE_RUN_ID`` (``StateDB.apply_deferred_writes``), so `pivot repro` restores
    the stage with no run and no network. The walk and each download send ``jobs`` requests at
    once, the limit of the pull's own transfer. No lock is written. No line when no target stage
    lacks a lock. The count line counts the stages whose rows it fetched, those with no row it
    can fetch, and those whose row it found and whose objects it could not fetch."""
    unlocked = _walk_unlocked(targets, remote, walked, state_dir, cache_dir, jobs)
    if not unlocked.stages:
        return _RowsPulled([], [], False)
    files_dir = cache_dir / "files"
    shown = display.escape_control(remote.name)
    fetched = without = failed = 0
    lines = list[str]()
    with state.StateDB(state_dir) as project_db:
        for stage, hit in _unlocked_rows(unlocked):
            if hit is None:
                without += 1
                lines.append(_not_fetched(stage, unlocked.explained[stage]))
                continue
            miss, downloaded = asyncio.run(
                run_cache.fetch_hit(remote_storage, hit, files_dir, jobs=jobs)
            )
            project_db.remote_hashes_add(remote.name, downloaded)
            if miss is not None:
                failed += 1
                lines.append(
                    display.compose(
                        "  {stage}: remote run cache: {detail}", stage=stage, detail=miss.detail
                    )
                )
                continue
            _file_remote_row(stage, hit, state_dir)
            fetched += 1
            lines.append(
                display.compose(
                    "  {stage}: row fetched; pivot repro restores it with no run", stage=stage
                )
            )
    head = (
        f"Run-cache rows from '{shown}': {fetched} fetched, {without} without a row, "
        + f"{failed} failed"
    )
    return _RowsPulled([head, *lines], unlocked.stages, failed > 0)


def _file_remote_row(stage: str, hit: run_cache.RowHit, state_dir: pathlib.Path) -> None:
    """File ``hit``, the remote's row of ``stage`` as the walk read it, in the stage's local run
    cache at the local key of its run key, with the run id ``run_history.REMOTE_RUN_ID``."""
    info = cli_helpers.get_stage(stage)
    with state.StateDB(registry.get_stage_state_dir(info, state_dir)) as stage_db:
        stage_db.apply_deferred_writes(
            stage,
            types.DeferredWrites(
                run_cache_input_hash=run_history.local_run_cache_key(hit.run_key),
                run_cache_entry=run_history.as_remote_row(hit.entry),
            ),
        )


def _pull_rows_dry_run(  # noqa: PLR0913 - the targets, the remote, the walk, the stores, jobs
    targets: list[str] | None,
    remote: run_cache.RemoteRef,
    walked: WalkResult | None,
    state_dir: pathlib.Path,
    cache_dir: pathlib.Path,
    jobs: int,
) -> list[str]:
    """What ``_pull_rows`` would fetch, fetching, filing and reading again nothing: for each
    target stage with no lock, the row it would fetch and how many objects that row names that
    the cache lacks (``run_cache.uncached`` of the row the walk read), or why it would fetch
    none. The walk sends ``jobs`` requests at once, as ``_pull_rows``'s does."""
    unlocked = _walk_unlocked(targets, remote, walked, state_dir, cache_dir, jobs)
    files_dir = cache_dir / "files"
    lines = list[str]()
    for stage, hit in _unlocked_rows(unlocked):
        if hit is None:
            lines.append(_not_fetched(stage, unlocked.explained[stage]))
            continue
        lacking = run_cache.uncached(files_dir, hit.objects)
        lines.append(
            display.compose(
                "Would fetch the run-cache row of {stage} from '{remote}' ({count} objects)",
                stage=stage,
                remote=remote.name,
                count=len(lacking),
            )
        )
    return lines


def _checked_out_targets(targets: tuple[str, ...], unlocked: list[str]) -> tuple[str, ...]:
    """``targets`` without each whose stage has no lock (``unlocked``): a pull checks out
    nothing for such a stage, whose row it fetched or whose reason it named."""
    if not unlocked:
        return targets
    all_stages = cli_helpers.get_all_stages()
    left_out = set(unlocked)
    stages = transfer.target_row_stages(list(targets), all_stages)
    return tuple(
        target
        for target, stage in zip(targets, stages, strict=True)
        if stage is None or stage not in left_out
    )


def untargeted_pull_count(
    cache_dir: pathlib.Path,
    remote_storage: protocol.RemoteStorage,
    remote_name: str,
    listed: set[str],
) -> int:
    """How many objects ``pivot pull`` with no targets downloads into the cache at
    ``cache_dir``, as its dry run counts them, given ``listed``, the objects the remote lists
    that the cache lacks: the count ``pivot status --remote`` reports. It reads the committed
    locks and ``.pvt`` files, so it needs no pipeline (``transfer.pull``)."""
    pipeline = cli_decorators.get_pipeline_from_context()
    result = transfer.pull_dry_run(
        cache_dir,
        config.locate_state_dir(),
        remote_storage,
        remote_name,
        all_stages=cli_helpers.get_all_stages() if pipeline is not None else None,
        listed=listed,
    )
    return result["transferred"]


def _normalize_cli_targets(
    targets: tuple[str, ...],
    known_stages: set[str] | None = None,
) -> tuple[str, ...]:
    """Normalize data-or-sidecar file targets from cwd, preserving stage identities."""
    normalized = list[str]()
    project_root = project.get_project_root()

    for target in targets:
        if known_stages is not None:
            identity = types.identity_from_key(target)
            stage_name = names.resolve_target(identity.producer, known_stages, ())
            if stage_name is not None:
                normalized.append(
                    types.identity_key(types.ArtifactIdentity(stage_name, identity.key))
                )
                continue

        target_path = project.normalize_path(target, base=pathlib.Path.cwd())
        data_path = track.data_path_for(target_path, view=disk.DISK)
        relative = project.relative_within(
            data_path if data_path is not None else target_path, project_root
        )
        if relative is None:
            raise click.ClickException(f"Target '{target}' resolves outside project root")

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
    --remote-run-cache, the run-cache row of each stage pushed follows its objects: each stage
    whose row cannot be pushed is named on stderr and fails the push, and each whose row on the
    remote this pivot cannot read is named there and left as it is. With no targets, a mapped
    stage that cannot expand is named there too, with why, and its instances' rows stay out. With
    --dry-run too, the dry run asks the remote itself for each stage's objects, reads the row
    already at the stage's key and checks it as the push does, and writes nothing: it names on
    stderr each stage the push would name, in the same words, and fails where the push would
    fail: a stage's records cannot be read, one of its objects is in neither the local cache nor
    the remote, or the row at its key cannot be read or its objects checked.
    """
    cli_ctx = cli_helpers.get_cli_context(ctx)
    quiet = cli_ctx["quiet"]
    jobs = jobs if jobs is not None else config.get_remote_jobs()

    # A dry run uploads nothing and reads or writes no remote index entry, as it asks the remote
    # itself; it locates the cache and state directories without creating them. Reading a lock an
    # older pivot wrote stores the listings it holds inline in the cache, creating the cache
    # directory when there is none, as every command that reads such a lock does. Expanding the
    # mapped stages (Pipeline.map) its targets name opens the state database, which creates
    # state.lmdb in the state directory when it has none.
    cache_dir = config.locate_cache_dir() if dry_run else config.get_cache_dir()
    state_dir = config.locate_state_dir() if dry_run else config.get_state_dir()
    # The rows go where the objects go, with -r NAME too: the remote the resolver opened
    rows_to = cli_helpers.remote_run_cache_ref(remote_run_cache, remote_name=remote_name)
    if rows_to is None:
        remote_storage, resolved_name = transfer.create_remote_from_name(remote_name)
    else:
        remote_storage, resolved_name = protocol.open_remote(rows_to.url), rows_to.name
    rows_on = rows_to is not None

    # Per-stage state_dir lookup when pipeline is available (e.g., --all mode)
    pipeline = cli_decorators.get_pipeline_from_context()
    targets, _, _ = _expand_mapped_targets(targets, pipeline)
    if not targets and pipeline is not None and (rows_on or config.get_watch_undeclared()):
        _expand_every_instance(pipeline, _unmoved(rows=rows_on), "pushed")
    all_stages = cli_helpers.get_all_stages() if pipeline is not None else None
    templates = _templates(pipeline)

    stage_names = set(all_stages) if all_stages is not None else None
    normalized = _normalize_cli_targets(targets, known_stages=stage_names)
    targets_list = _get_targets_list(normalized)

    shown = display.escape_control(resolved_name)
    result: types.TransferSummary
    # Under --remote-run-cache alone, what it says of its rows
    rows: _RowReport | None = None
    if dry_run:
        would_push = transfer.push_dry_run(
            cache_dir,
            state_dir,
            remote_storage,
            resolved_name,
            targets_list,
            jobs,
            all_stages=all_stages,
            templates=templates,
            run_cache=rows_on,
        )
        if "rows" in would_push:
            rows = _dry_run_row_report(would_push["rows"], shown)
        result = would_push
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
        if "rows" in pushed:
            rows = _push_row_report(pushed["rows"], shown)
        result = pushed

    transferred = result["transferred"]
    skipped = result["skipped"]
    failed = result["failed"]
    if not transferred + skipped + failed:
        if not quiet:
            click.echo("No files to push")
        # Under the option the row line follows, whatever it counts
        if rows is None:
            return
    elif not quiet:
        if dry_run:
            click.echo(f"Would push {transferred} file(s) to '{shown}'")
        else:
            click.echo(
                f"Pushed to '{shown}': {transferred} transferred, {skipped} skipped, "
                + f"{failed} failed"
            )
    if rows is not None and not quiet:
        click.echo(rows.line)

    # Always print errors to stderr and exit non-zero on failures
    cli_helpers.print_transfer_errors(result["errors"])
    if rows is not None:
        # Each stage whose row push failed, would fail, or was left unreadable is named
        cli_helpers.print_transfer_errors(rows.errors, max_shown=len(rows.errors))
    if failed > 0 or (rows is not None and rows.failed):
        raise SystemExit(1)


class _RowReport(NamedTuple):
    """What `pivot push --remote-run-cache` says of its rows."""

    line: str  # its row line, after its object line
    errors: list[str]  # its error lines (``_row_errors``)
    failed: bool  # whether a row push failed, or would


def _row_errors(rows: Mapping[str, run_cache.RowPush]) -> list[str]:
    """The error of each of ``rows`` (by stage) that failed or whose row on the remote this pivot
    cannot read, with the detail ``run_cache.stage_row``, ``run_cache.push_stage`` or
    ``run_cache.preview_stage`` gave it: a push and its dry run name each such stage by the same
    words."""
    return [
        f"{stage}: {row.detail}"
        for stage, row in rows.items()
        if row.outcome in ("unreadable", "failed")
    ]


def _dry_run_row_report(rows: transfer.RowsToPush, shown: str) -> _RowReport:
    """What `pivot push --remote-run-cache --dry-run` says of its rows (``transfer.RowsToPush``):
    a line naming the stages whose rows it would push to the remote shown as ``shown``, or that
    it would push none, and the error of each stage whose row push would fail or leave the row
    on the remote unreadable, in stage order; only a failure fails the dry run, as it fails the
    push."""
    line = (
        f"Would push run-cache rows to '{shown}': "
        + ", ".join(display.escape_control(stage) for stage in rows.stages)
        if rows.stages
        else f"Would push no run-cache rows to '{shown}'"
    )
    return _RowReport(
        line,
        _row_errors(rows.errors),
        any(row.outcome == "failed" for row in rows.errors.values()),
    )


def _push_row_report(rows: dict[str, run_cache.RowPush], shown: str) -> _RowReport:
    """What `pivot push --remote-run-cache` says of its rows (``transfer.PushSummary``'s, by
    stage): a line counting each outcome (``row_pushes_line``) on the remote shown as ``shown``,
    and the error of each that failed or that it left unreadable."""
    line = cli_helpers.row_pushes_line(
        f"Run-cache rows to '{shown}'", rows.values(), not_committed=False
    )
    return _RowReport(
        line, _row_errors(rows), any(row.outcome == "failed" for row in rows.values())
    )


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
    fetches what the .pvt files and stage locks reference: what 'pivot checkout'
    restores, and the objects the stages read by hash.

    This command only downloads to the local cache. Use 'pivot pull' to also
    restore files to your workspace, or 'pivot checkout' to restore from cache.
    """
    cli_ctx = cli_helpers.get_cli_context(ctx)
    quiet = cli_ctx["quiet"]
    jobs = jobs if jobs is not None else config.get_remote_jobs()

    # A dry run downloads nothing into the cache and leaves the remote index as it is; it locates
    # the cache and state directories without creating them, and reads a listing it needs from
    # the remote into memory (_read_listings). Reading a lock an older pivot wrote
    # stores the listings it holds inline in the cache, creating the cache directory when there
    # is none, as every command that reads such a lock does. Expanding the mapped stages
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
        fetch_listings=_listing_fetch(
            dry_run, cache_dir, state_dir, remote_storage, resolved_name, jobs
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
            used_stages=_instances_once_pulled(targets, pipeline, "fetched"),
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
    pulls what the .pvt files and stage locks reference: what 'pivot checkout'
    restores, and the objects the stages read by hash. With --remote-run-cache, a
    stage pulled that has no lock gets its run-cache row from the remote when the
    remote holds one for it.
    """
    if force and only_missing:
        raise click.ClickException("--force and --only-missing are mutually exclusive")

    cli_ctx = cli_helpers.get_cli_context(ctx)
    quiet = cli_ctx["quiet"]
    jobs = jobs if jobs is not None else config.get_remote_jobs()

    # A dry run downloads nothing into the cache, restores nothing and leaves the remote index as
    # it is; it locates the cache and state directories without creating them, and reads a
    # listing it needs from the remote into memory (_read_listings). Reading a
    # lock an older pivot wrote stores the listings it holds inline in the cache, creating the
    # cache directory when there is none, as every command that reads such a lock does.
    # Expanding the mapped stages (Pipeline.map) its targets name opens the state database,
    # which creates state.lmdb in the state directory when it has none.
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
        fetch_listings=_listing_fetch(
            dry_run, cache_dir, state_dir, remote_storage, resolved_name, jobs
        ),
        remote=rows_from,
        jobs=jobs,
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
                targets_list, rows_from, walked, state_dir, cache_dir, jobs
            )
            if not quiet:
                for line in row_lines:
                    click.echo(display.terminal_message(line))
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
            used_stages=_instances_once_pulled(targets, pipeline, "pulled"),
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
        else _pull_rows(targets_list, rows_from, remote_storage, walked, state_dir, cache_dir, jobs)
    )
    if not quiet:
        for line in rows.lines:
            click.echo(display.terminal_message(line))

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
