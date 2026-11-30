from __future__ import annotations

import dataclasses
import functools
import pathlib
from typing import TYPE_CHECKING

import click

from pivot import config, display, exceptions, names, project, types
from pivot.cli import completion
from pivot.cli import decorators as cli_decorators
from pivot.cli import helpers as cli_helpers
from pivot.remote import config as remote_config
from pivot.remote import sync as transfer
from pivot.storage import state, track

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

    from pivot.expansion import Expansion
    from pivot.registry import MapTemplate, PipelineLike
    from pivot.remote import protocol
    from pivot.storage import listing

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
    from pivot import registry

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


def _expand_fetching_listings(
    templates: Iterable[str],
    fetch_listings: _ListingFetch | None,
    *,
    restorable: Mapping[str, track.PvtData] | None = None,
) -> tuple[Expansion, frozenset[str], list[str]]:
    """Expand the mapped stages (``Pipeline.map``) of the Pipeline in context whose producer is
    current (``cli_helpers.expand_mapped_stages``, the missing tracked files of ``restorable``
    counted as present), after ``fetch_listings`` got the listings this clone lacks of the
    directories that ``templates`` are mapped over, no other. A fetch or pull downloads them
    into the cache, a dry run reads them into a temporary directory. Returns the expansion, the
    hashes downloaded, and why each listing missing was not had."""
    result, _ = cli_helpers.expand_mapped_stages(restorable=restorable)
    records = {
        result["listings"][name]["hash"]: result["listings"][name]
        for name in templates
        if name in result["listings"]
    }
    if not records or fetch_listings is None:
        return result, frozenset(), []
    fetched, downloaded, errors = fetch_listings(records)
    result, _ = cli_helpers.expand_mapped_stages(fetched=fetched, restorable=restorable)
    return result, downloaded, errors


def _expand_mapped_targets(
    targets: tuple[str, ...],
    pipeline: PipelineLike | None,
    *,
    fetch_listings: _ListingFetch | None = None,
) -> tuple[tuple[str, ...], frozenset[str]]:
    """``targets`` with each mapped stage (``Pipeline.map``) named in them replaced by its
    instances, its producer current (``cli_helpers.expand_mapped_stages``). Without targets
    nothing is expanded.

    ``fetch_listings`` gets the listings this clone lacks of the directories that the targets'
    mapped stages are mapped over: the mapped stages the targets name (``_mapped_targets``) and
    those these are mapped over (``cli_helpers.templates_and_upstream``), no other
    (``_expand_fetching_listings``). Returns the targets and the hashes downloaded, which the
    transfer that follows counts (``transfer.pull``'s ``prefetched``).

    Raises:
        click.ClickException: A target names a mapped stage that is not expanded, saying why;
            one whose listing could not be fetched, naming the listing; or an instance the
            expansion does not add.
    """
    if not targets or pipeline is None:
        return targets, frozenset()
    mapped = _mapped_targets(targets, pipeline)
    needed = cli_helpers.templates_and_upstream(
        dict.fromkeys(template for template, _ in mapped.values()), pipeline
    )
    result, downloaded, errors = _expand_fetching_listings(needed, fetch_listings)
    unfetched = sorted(name for name in needed if name in result["listings"])
    if unfetched and fetch_listings is not None:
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
    return cli_helpers.require_expanded_targets(targets, result), downloaded


def _expand_every_mapped_stage(
    pipeline: PipelineLike | None, fetch_listings: _ListingFetch
) -> frozenset[str]:
    """For a fetch or pull with no targets, expand every mapped stage (``Pipeline.map``) whose
    producer is current, as ``pivot checkout`` with no targets expands it once the tracked files
    are restored, after ``fetch_listings`` got each listing this clone lacks that one is mapped
    over (``_expand_fetching_listings``): the stages then listed hold the instances whose
    objects the transfer fetches. A tracked file the workspace lacks counts as present at the
    hash its ``.pvt`` records, since the transfer fetches it and checkout restores it before
    anything reads it; so a producer that reads one is current when only that file is missing.
    A mapped stage whose listing could not be got stays unexpanded, as checkout leaves it, and
    checkout reports the producer's output missing. When deciding whether a producer is current
    fails (a stage whose fingerprint cannot be taken), every mapped stage stays unexpanded,
    with a warning naming why, and the transfer goes on without their instances; checkout and a
    run report the error. Returns the hashes downloaded."""
    if pipeline is None:
        return frozenset()
    tracked = track.discover_pvt_files(
        project.get_project_root(),
        skip=cli_helpers.own_member_skip(config.locate_cache_dir() / "files"),
    )
    restorable = {path: data for path, data in tracked.items() if not pathlib.Path(path).exists()}
    try:
        _, downloaded, _ = _expand_fetching_listings(
            pipeline.list_templates(), fetch_listings, restorable=restorable
        )
    except exceptions.PivotError as e:
        pipeline.reset_expansions()
        click.echo(
            f"Warning: mapped stages are not expanded, so their instances are left out: {e}",
            err=True,
        )
        return frozenset()
    return downloaded


def _expand_transfer_targets(
    targets: tuple[str, ...], pipeline: PipelineLike | None, fetch_listings: _ListingFetch
) -> tuple[tuple[str, ...], frozenset[str]]:
    """The targets of a fetch or pull with their mapped stages expanded
    (``_expand_mapped_targets``), or with no targets every mapped stage expanded
    (``_expand_every_mapped_stage``), and the hashes downloaded doing so."""
    if targets:
        return _expand_mapped_targets(targets, pipeline, fetch_listings=fetch_listings)
    return targets, _expand_every_mapped_stage(pipeline, fetch_listings)


def _refuse_untargeted_without_pipeline(
    command: str, targets: tuple[str, ...], pipeline: PipelineLike | None
) -> None:
    """Refuse a fetch or pull with no targets when no pipeline was found and ``--all`` was not
    given: it would read no stage lock, and so leave out every stage output.

    Raises:
        click.UsageError: Suggesting ``--all`` or file targets.
    """
    if pipeline is None and not targets and not cli_decorators.get_all_pipelines_from_context():
        raise click.UsageError(
            f"No pipeline found. Use --all to {command} from all pipelines, "
            + "or specify file targets."
        )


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


def untargeted_pull_count(
    cache_dir: pathlib.Path,
    remote_storage: protocol.RemoteStorage,
    remote_name: str,
    listed: set[str],
) -> int:
    """How many objects ``pivot pull`` with no targets downloads into the cache at
    ``cache_dir``, as its dry run counts them, given ``listed``, the objects the remote lists
    that the cache lacks: the count ``pivot status --remote`` reports."""
    jobs = config.get_remote_jobs()
    pipeline = cli_decorators.get_pipeline_from_context()
    _expand_every_mapped_stage(pipeline, functools.partial(_read_listings, remote_storage, jobs))
    result = transfer.pull_dry_run(
        cache_dir,
        config.locate_state_dir(),
        remote_storage,
        remote_name,
        None,
        jobs,
        all_stages=cli_helpers.get_all_stages() if pipeline is not None else None,
        templates=_templates(pipeline),
        listed=listed,
    )
    return result["transferred"]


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
@click.pass_context
def push(
    ctx: click.Context,
    targets: tuple[str, ...],
    remote_name: str | None,
    dry_run: bool,
    jobs: int | None,
) -> None:
    """Push cached outputs to remote storage.

    TARGETS can be stage names or file paths. If specified, pushes those outputs: what
    'pivot pull' of the same targets fetches. Otherwise, pushes all cached files. An object the
    remote lacks and the local cache does not hold fails the push, naming it.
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
    remote_storage, resolved_name = transfer.create_remote_from_name(remote_name)

    # Per-stage state_dir lookup when pipeline is available (e.g., --all mode)
    pipeline = cli_decorators.get_pipeline_from_context()
    targets, _ = _expand_mapped_targets(targets, pipeline)
    all_stages = cli_helpers.get_all_stages() if pipeline is not None else None
    templates = _templates(pipeline)

    stage_names = set(all_stages) if all_stages is not None else None
    normalized = _normalize_cli_targets(targets, known_stages=stage_names)
    targets_list = _get_targets_list(normalized)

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
            )
    else:
        # Remote hash tracking is project-level (not per-stage), so use the
        # project-level StateDB regardless of --all mode.
        with (
            state.StateDB(state_dir) as state_db,
            cli_helpers.TransferProgress("Uploaded", quiet=quiet) as progress,
        ):
            result = transfer.push(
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
            )

    transferred = result["transferred"]
    skipped = result["skipped"]
    failed = result["failed"]
    if not transferred + skipped + failed:
        if not quiet:
            click.echo("No files to push")
        return

    if not quiet:
        shown = display.escape_control(resolved_name)
        if dry_run:
            click.echo(f"Would push {transferred} file(s) to '{shown}'")
        else:
            click.echo(
                f"Pushed to '{shown}': {transferred} transferred, {skipped} skipped, "
                + f"{failed} failed"
            )

    # Always print errors to stderr and exit non-zero on failures
    cli_helpers.print_transfer_errors(result["errors"])
    if failed > 0:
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
    fetches what the .pvt files and stage locks reference: what 'pivot checkout'
    restores, and the objects the stages read by hash.

    This command only downloads to the local cache. Use 'pivot pull' to also
    restore files to your workspace, or 'pivot checkout' to restore from cache.
    """
    cli_ctx = cli_helpers.get_cli_context(ctx)
    quiet = cli_ctx["quiet"]
    jobs = jobs if jobs is not None else config.get_remote_jobs()

    # A dry run downloads and caches nothing and leaves the remote index as it is; it locates the
    # cache and state directories without creating them, and reads a listing it needs from the
    # remote into a temporary directory (_read_listings). Expanding the mapped stages
    # (Pipeline.map) its targets name, or every one without targets, opens the state database,
    # which creates state.lmdb in the state directory when it has none.
    cache_dir = config.locate_cache_dir() if dry_run else config.get_cache_dir()
    state_dir = config.locate_state_dir() if dry_run else config.get_state_dir()
    remote_storage, resolved_name = transfer.create_remote_from_name(remote_name)

    # Per-stage state_dir lookup when pipeline is available (e.g., --all mode). A mapped stage
    # whose producer is current but whose listing this clone lacks expands once fetch fetched it.
    pipeline = cli_decorators.get_pipeline_from_context()
    _refuse_untargeted_without_pipeline("fetch", targets, pipeline)
    targets, prefetched = _expand_transfer_targets(
        targets,
        pipeline,
        _listing_fetch(dry_run, cache_dir, state_dir, remote_storage, resolved_name, jobs),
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
@cli_decorators.checkout_mode_option
@click.pass_context
def pull(
    ctx: click.Context,
    targets: tuple[str, ...],
    remote_name: str | None,
    dry_run: bool,
    jobs: int | None,
    force: bool,
    only_missing: bool,
    checkout_mode: str | None,
) -> None:
    """Pull cached outputs from remote and restore to workspace.

    Combines 'fetch' (download from remote) and 'checkout' (restore to workspace).
    This matches the behavior of 'git pull' and 'dvc pull'.

    TARGETS can be stage names or file paths. If specified, pulls those
    outputs: what 'pivot checkout' of the same targets restores. Otherwise,
    pulls what the .pvt files and stage locks reference: what 'pivot checkout'
    restores, and the objects the stages read by hash.
    """
    if force and only_missing:
        raise click.ClickException("--force and --only-missing are mutually exclusive")

    cli_ctx = cli_helpers.get_cli_context(ctx)
    quiet = cli_ctx["quiet"]
    jobs = jobs if jobs is not None else config.get_remote_jobs()

    # A dry run downloads, caches and restores nothing and leaves the remote index as it is; it
    # locates the cache and state directories without creating them, and reads a listing it
    # needs from the remote into a temporary directory (_read_listings). Expanding the mapped
    # stages (Pipeline.map) its targets name, or every one without targets, opens the state
    # database, which creates state.lmdb in the state directory when it has none.
    cache_dir = config.locate_cache_dir() if dry_run else config.get_cache_dir()
    state_dir = config.locate_state_dir() if dry_run else config.get_state_dir()
    remote_storage, resolved_name = transfer.create_remote_from_name(remote_name)

    # Per-stage state_dir lookup when pipeline is available (e.g., --all mode). A mapped stage
    # whose producer is current but whose listing this clone lacks expands once pull fetched it.
    pipeline = cli_decorators.get_pipeline_from_context()
    _refuse_untargeted_without_pipeline("pull", targets, pipeline)
    targets, prefetched = _expand_transfer_targets(
        targets,
        pipeline,
        _listing_fetch(dry_run, cache_dir, state_dir, remote_storage, resolved_name, jobs),
    )
    all_stages = cli_helpers.get_all_stages() if pipeline is not None else None
    templates = _templates(pipeline)

    stage_names = set(all_stages) if all_stages is not None else None
    normalized = _normalize_cli_targets(targets, known_stages=stage_names)
    targets_list = _get_targets_list(normalized)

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

    cli_helpers.print_transfer_errors(fetch_result["errors"])

    # If fetch had failures, exit without checkout
    if fetch_result["failed"] > 0:
        raise SystemExit(1)

    # Step 2: Checkout from cache to workspace
    # Import here to avoid circular imports at module level
    from pivot.cli import checkout as checkout_mod

    # Default to only_missing=True to avoid "already exists" errors
    if not force and not only_missing:
        only_missing = True

    ctx.invoke(
        checkout_mod.checkout,
        targets=normalized,
        checkout_mode=checkout_mode,
        force=force,
        only_missing=only_missing,
    )
