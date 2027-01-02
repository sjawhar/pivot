from __future__ import annotations

import collections
import contextlib
import functools
import logging
import sys
from typing import TYPE_CHECKING, NamedTuple

import click
import tqdm

from pivot import (
    config,
    display,
    exceptions,
    gc_guard,
    project,
    read_warnings,
    types,
)
from pivot import status as status_mod
from pivot.cli import completion, console
from pivot.cli import decorators as cli_decorators
from pivot.cli import helpers as cli_helpers
from pivot.cli import remote as cli_remote
from pivot.remote import config as remote_config
from pivot.storage import lock, ownership
from pivot.types import (
    ExplainOutput,
    ExplainStageJson,
    ImportCheckStatus,
    ImportStatusInfo,
    PipelineStatus,
    PipelineStatusInfo,
    Recovery,
    RemoteSyncInfo,
    StageExplanation,
    StatusOutput,
    TrackedFileInfo,
    TrackedFileStatus,
    dep_change_to_json,
)

if TYPE_CHECKING:
    from collections.abc import Collection, Iterator, Sequence

    from pivot.engine.start import Start
    from pivot.registry import PipelineLike
    from pivot.remote.run_cache import RemoteRef


NOT_EXPANDED_ROW = console.ExplainRowKind(
    "NOT YET EXPANDED", "cyan", "not yet expanded", waits_label="WAITS"
)
"""A mapped stage (``Pipeline.map``) not yet expanded, which the run expands once what it waits
for is current, with what it waits for."""
REFUSED_ROW = console.ExplainRowKind("WILL FAIL", "red", "will fail")
"""A mapped stage the run refuses to expand: it fails the stage with the reason and runs none
of its instances."""
BLOCKED_ROW = console.ExplainRowKind("WILL BE BLOCKED", "red", "will be blocked")
"""A mapped stage the run blocks and never expands: it reads the output of a stage or mapped
stage the run fails or blocks (``status.WalkResult.held_back``), such as a mapped stage the run
refuses that it is mapped over, directly or through other mapped stages."""
ORPHANED_ROW = console.ExplainRowKind("ORPHANED (WILL BE REMOVED)", "red", "orphaned")
"""An instance of a mapped stage whose key left its producer's listing: the run that expands
the mapped stage removes it. Or an instance a stage keeps from when it was mapped: the run of
the stage removes it."""


class DryRunShown(NamedTuple):
    """How ``pivot repro --dry-run`` lists a row of one kind among its stages."""

    would_run: bool
    """The row's ``would_run`` in the JSON document."""
    words: str
    """What the row's line of text says the run would do."""


DRY_RUN_SHOWN = {
    NOT_EXPANDED_ROW: DryRunShown(would_run=True, words="would expand"),
    REFUSED_ROW: DryRunShown(would_run=True, words="would fail"),
    BLOCKED_ROW: DryRunShown(would_run=True, words="would be blocked"),
}
"""Each kind of row that ``pivot repro --dry-run`` lists among its stages, in the order it lists
them, which is the order ``--explain`` shows the same rows in too (``Explained.rows``), with how
the dry run lists that kind: the run expands a mapped stage not yet expanded once what it waits
for is current and runs its instances (``NOT_EXPANDED_ROW``), fails one it refuses to expand and
runs none of its instances (``REFUSED_ROW``), and blocks one behind a stage or mapped stage it
fails or blocks (``BLOCKED_ROW``). ``would_run`` is true for each, as for a stage the run fails
(``cannot_run``) and for one that waits below it (``waits``)."""


class Explained(NamedTuple):
    """What ``pivot repro --explain`` and ``--dry-run`` show (``explained``)."""

    explanations: list[StageExplanation]
    rows: list[console.ExplainRow]
    """A row for each mapped stage shown that does not expand, of the kinds ``explain_rows``
    gives."""
    orphans: dict[str, str]
    """Each orphaned instance the run would remove, mapped to its stage or mapped stage."""
    left_out_targets: dict[str, exceptions.DependencyNotFoundError]
    """Each target the run leaves out (leave-out mode), as given, with its cause."""


@contextlib.contextmanager
def _warnings_held_back() -> Iterator[None]:
    """Hold back each warning pivot logs inside the block, so a read that only feeds `pivot
    status`'s reports (the run's start, ``_left_by_the_run``) names no lock or listing again, and
    none of a stage the command does not show: each read's warning through
    ``read_warnings.held_back``, whatever level its logger has, and counted as not given, and
    every other warning through ``pivot`` and each of its child loggers with a level of its own
    (an embedder's), which take ERROR as their level and get their own back after the block."""
    named = [
        logger
        for name, logger in list(logging.Logger.manager.loggerDict.items())
        if name.startswith("pivot.")
        and isinstance(logger, logging.Logger)
        and logger.level != logging.NOTSET
    ]
    levels = [(logger, logger.level) for logger in (logging.getLogger("pivot"), *named)]
    for logger, level in levels:
        logger.setLevel(max(level, logging.ERROR))
    try:
        with read_warnings.held_back():
            yield
    finally:
        for logger, level in levels:
            logger.setLevel(level)


def _left_by_the_run(
    pipeline: PipelineLike, targets: list[str] | None, walked: status_mod.WalkResult
) -> status_mod.WalkResult | None:
    """What a ``pivot repro`` of ``targets`` leaves, as the command's walk of that run
    (``walked``, which keeps its state at the pool start) and the run's own checks before and
    while it starts decide it, each asked read-only, as its dry run asks it, holding back their
    warnings: the run's start, walking nothing (``cli_helpers.predicted_start``, on a copy of
    the pipeline, as a start resets the expansions the walk registered), where it refuses before
    any stage, a file it cannot read (``OSError``) among the refusals, leaves every file as it
    stands, so None; where the run's pool refuses to start
    (``cli_helpers.refuse_as_the_pool_start``), the state of the walk at that point
    (``WalkResult.pool_start_state``); else the walk. As the run, it takes only the pool check's
    refusal (``exceptions.HiddenDependencyError``) as one, and raises any other error of that
    check."""
    try:
        with _warnings_held_back():
            cli_helpers.predicted_start(
                targets,
                single_stage=False,
                force=False,
                on_error=types.OnError.FAIL,
                all_pipelines=cli_decorators.get_all_pipelines_from_context(),
                allow_uncached_incremental=False,
                checkout_missing=False,
                resource_capacity={},
                watching=False,
                warn=False,
                pipeline=pipeline.expansion_copy(),
            )
    except (exceptions.PivotError, OSError):
        return None
    try:
        with _warnings_held_back():
            cli_helpers.refuse_as_the_pool_start(pipeline, walked)
    except exceptions.HiddenDependencyError:
        at_pool_start = walked.pool_start_state
        assert isinstance(at_pool_start, status_mod.WalkResult), "the pool refuses where it starts"
        return at_pool_start
    return walked


def _refused_upstream(
    template: str, refused: Collection[str], pipeline: PipelineLike
) -> str | None:
    """The first, sorted, of the mapped stages ``refused`` (``expansion.Expansion``'s) that
    mapped stage ``template`` is mapped over, directly or through other mapped stages
    (``cli_helpers.templates_and_upstream``), or None. The run fails each refused one, which
    blocks ``template``."""
    if not refused:
        return None
    upstream = set(cli_helpers.templates_and_upstream([template], pipeline)) - {template}
    found = sorted(upstream.intersection(refused))
    return found[0] if found else None


def explain_rows(walked: status_mod.WalkResult, pipeline: PipelineLike) -> list[console.ExplainRow]:
    """The rows ``pivot repro --dry-run`` and ``--explain`` show: one for each mapped stage the
    walk ``walked`` leaves unexpanded, of the kind the run's decision about it gives, with the
    outcome ``status.template_decision`` gives it: one its expansion refuses, which the run
    fails, with the reason the expansion gives; one the walk holds back
    (``status.WalkResult.held_back``), which the run blocks, with the stages it waits on, naming
    the refused mapped stage it is mapped over where there is one (``_refused_upstream``), else
    with what it waits for; any other one, which the run expands once what it waits for is
    current, with what it waits for. In the order of the kinds of ``DRY_RUN_SHOWN``, each kind's
    rows in the order the pipeline holds them."""
    result = walked.mapped
    refused = result["refused"]
    rows = list[console.ExplainRow]()
    for name in result["not_expanded"]:
        decided = status_mod.template_decision(result, name)
        if name in refused:
            rows.append(
                console.ExplainRow(REFUSED_ROW, name, decided.reason, outcome=decided.outcome)
            )
        elif name in walked.held_back:
            upstream = _refused_upstream(name, refused, pipeline)
            rows.append(
                console.ExplainRow(
                    BLOCKED_ROW,
                    name,
                    decided.reason if upstream is None else f"upstream '{upstream}' would fail",
                    outcome=decided.outcome,
                    waits_on=tuple(decided.waits_on),
                )
            )
        else:
            rows.append(
                console.ExplainRow(NOT_EXPANDED_ROW, name, decided.reason, outcome=decided.outcome)
            )
    kinds = list(DRY_RUN_SHOWN)
    return sorted(rows, key=lambda row: kinds.index(row.kind))


def explained(  # noqa: PLR0913 - the run's options beside its start
    started: Start,
    targets: list[str] | None,
    *,
    force: bool,
    allow_missing: bool,
    watching: bool,
    remote: RemoteRef | None = None,
) -> Explained:
    """What a ``pivot repro`` of ``targets`` that starts as ``started`` would do: the walk of its
    plan (``status.walk_plan``), which writes nothing, each mapped stage expanding where the walk
    reaches it, with ``remote``'s rows too when given; each stage's explanation in the order
    ``status.explanations_shown`` gives; a row for each mapped stage the walk left unexpanded
    (``explain_rows``), one whose expansion lacks an instance the targets name among them, which
    the run fails; each instance no plan holds that the run removes, as the walk decides its
    removals, mapped to its stage or mapped stage (``status.removed_instances``), none when it
    commits nothing; and each target the run leaves out. Outside a watch session (``watching``),
    it refuses where the run refuses to start its workers
    (``cli_helpers.refuse_as_the_pool_start``).
    """
    pipeline = cli_helpers.get_pipeline()
    walked = status_mod.walk_plan(
        pipeline,
        started,
        remote,
        force=force,
        allow_missing=allow_missing,
        writes=False,
        pool_start=not watching,
    )
    if not watching:
        cli_helpers.refuse_as_the_pool_start(pipeline, walked)
    return Explained(
        explanations=status_mod.explanations_shown(pipeline, walked, targets, remote),
        rows=explain_rows(walked, pipeline),
        orphans=status_mod.removed_instances(pipeline, walked),
        left_out_targets=started.left_out_targets,
    )


@cli_decorators.pivot_command(
    allow_all=True, fail_on_partial_discovery=True, refuse_unusable_state_dir=True
)
@click.argument("stages", nargs=-1, shell_complete=completion.complete_stages)
@click.option("--verbose", "-v", is_flag=True, help="Show all stages, not just stale")
@click.option(
    "--explain", "-e", is_flag=True, help="Show detailed breakdown of why stages would run"
)
@click.option(
    "--json",
    "output_json",
    is_flag=True,
    help="Output as JSON. Writes one document to stdout; notes go to stderr.",
)
@click.option("--stages-only", is_flag=True, help="Show only pipeline status")
@click.option("--tracked-only", is_flag=True, help="Show only tracked files")
@click.option("--remote-only", is_flag=True, help="Show only remote status")
@click.option("--remote", "-r", is_flag=True, help="Include remote sync status")
@click.option(
    "--check-imports",
    is_flag=True,
    help="Check for import updates (requires network). JSON adds an imports field.",
)
@click.option(
    "--remote-run-cache/--no-remote-run-cache",
    "remote_run_cache",
    default=None,
    help="Decide each stage as `pivot repro --remote-run-cache` would: a stage that no lock "
    + "matches and that a local run-cache row, or the default remote's, would restore is "
    + "cached, and JSON names its source (local or remote); nothing is restored and nothing "
    + "from the remote enters the cache (a directory listing the cache lacks is read from the "
    + "remote into memory). Default: the remote.run_cache config key.",
)
@click.pass_context
def status(  # noqa: PLR0913 - one value per option
    ctx: click.Context,
    stages: tuple[str, ...],
    verbose: bool,
    explain: bool,
    output_json: bool,
    stages_only: bool,
    tracked_only: bool,
    remote_only: bool,
    remote: bool,
    check_imports: bool,
    remote_run_cache: bool | None,
) -> None:
    """Show pipeline, tracked files, and remote status."""
    cli_ctx = cli_helpers.get_cli_context(ctx)
    quiet = cli_ctx["quiet"]
    project_root = project.get_project_root()
    # The remote whose run-cache rows the walk reads, resolved once (None: no walk)
    run_cache_remote = cli_helpers.remote_run_cache_ref(remote_run_cache)

    stages_list = cli_helpers.stages_to_list(stages)
    pipeline = cli_decorators.get_pipeline_from_context()

    show_all = not (stages_only or tracked_only or remote_only)
    show_stages = show_all or stages_only
    show_tracked = show_all or tracked_only
    show_remote = remote_only or remote

    # The remote status corrects the remote index to the remote's listing (``compare_status``),
    # and a stage's decision counts an object the index records as on the remote: correcting it
    # first decides each stage on the index as the command leaves it, as the next run reads it
    resolved_cache_dir = config.locate_cache_dir()
    remote_status: RemoteSyncInfo | None = None
    if show_remote:
        try:
            remote_status = status_mod.get_remote_status(
                None,
                resolved_cache_dir,
                functools.partial(cli_remote.untargeted_pull_count, resolved_cache_dir),
            )
        except exceptions.RemoteNotConfiguredError:
            if remote_only:
                raise click.ClickException(
                    "No remotes configured. Use `pivot config set remotes.<name> <url>`."
                ) from None
            if not quiet:
                click.echo("No remotes configured", err=output_json)
        except exceptions.RemoteError as e:
            raise click.ClickException(f"Remote error: {e}") from e

    # The run makes its state directory before a stage reads a lock, so a notice the walk gives
    # about locks in the other state directory reads the disk as the run's does
    state_dir = config.get_state_dir() if pipeline is not None and not quiet else None
    # The stages are decided through the walk of the plan that refuses nothing, each mapped stage
    # expanding where the walk reaches it, as a run would expand it, so the stages shown hold its
    # instances and a target may name a mapped stage or one of its instances.
    walked = status_mod.no_walk()
    resolved: list[str] | None = None
    if pipeline is not None:
        resolved = status_mod.decision_targets(pipeline, stages_list, single_stage=False)
        if show_stages:
            _, walked = status_mod.walk_decisions(
                pipeline,
                stages_list,
                resolved,
                run_cache_remote,
                single_stage=False,
                force=False,
                pool_start=True,
            )
    expansion_result = walked.mapped

    if state_dir is not None:
        # Warn, refusing nothing, about a tracked file saved in an output before track refused it,
        # as the run's start warns before any of its writes
        for warning in ownership.saved_input_warnings(
            project_root,
            cli_helpers.get_all_stages(),
            cli_helpers.require_workspace_store(),
            state_dir,
            resolved_cache_dir / "files",
            lock.ForeseenStores.empty(resolved_cache_dir / "files"),
        ):
            click.echo(display.terminal_message(warning), err=True)

    # A stage's own .pvt member of its output, in any pipeline, is no tracked file or import; the
    # tracked files are reported as the disk holds them now, through the start's foresight
    # before any write
    started = lock.ForeseenStores.empty(resolved_cache_dir / "files")
    skip = (
        cli_helpers.own_member_skip(resolved_cache_dir / "files", foresee=started)
        if show_tracked or check_imports
        else None
    )

    # When --explain is used, fetch detailed explanations instead of basic status
    pipeline_status = list[PipelineStatusInfo]()
    pipeline_explanations = list[StageExplanation]()
    not_expanded = list[PipelineStatusInfo]()
    unexpanded_rows = list[console.ExplainRow]()
    orphaned = list[PipelineStatusInfo]()
    tracked_status = list[TrackedFileInfo]()

    orphaned_locks = list[str]()

    if show_stages and pipeline is not None:
        not_expanded = status_mod.not_expanded_status(expansion_result)
        unexpanded_rows = explain_rows(walked, pipeline)
        # The orphan rows and the lock-file report read what the run of the targets leaves
        # (``_left_by_the_run``): the instances it removes, the workspace its writes leave and the
        # stages and mapped stages it expands, none where it refuses before any stage. A mapped
        # stage that run does not expand is judged by its producer's lock as that run leaves it
        # (``status.find_orphaned_lock_files``); an old instance whose removal the run refuses is
        # counted among the lock files, so neither report hides one.
        left = _left_by_the_run(pipeline, resolved, walked)
        orphaned = status_mod.orphaned_status(
            pipeline, {} if left is None else status_mod.removed_instances(pipeline, left)
        )
        orphaned_locks = status_mod.find_orphaned_lock_files(pipeline, left)
        explanations = status_mod.explanations_shown(pipeline, walked, resolved, run_cache_remote)
        if explain:
            pipeline_explanations = explanations
        else:
            pipeline_status = status_mod.explanations_to_status(explanations)

    if show_tracked:
        # Show progress bar only on TTY and not in quiet/JSON mode
        use_progress = sys.stderr.isatty() and not quiet and not output_json
        pbar: tqdm.tqdm[None] | None = (
            tqdm.tqdm(
                total=None, desc="Checking tracked files", file=sys.stderr, dynamic_ncols=True
            )
            if use_progress
            else None
        )

        def on_progress(_completed: int, total: int) -> None:
            if pbar is None:
                return
            if pbar.total is None:
                pbar.total = total
                pbar.refresh()
            pbar.update(1)

        try:
            tracked_status = status_mod.get_tracked_files_status(
                project_root,
                on_progress,
                skip=skip,
                refuse_unreadable=tracked_only,
                view=started.view,
                published=started.published,
            )
        finally:
            if pbar is not None:
                pbar.close()

    import_statuses = list[ImportStatusInfo]()
    if check_imports:
        import_statuses = status_mod.get_import_status(
            project_root, skip=skip, view=started.view, published=started.published
        )

    # Compute counts once for suggestions and output; a stage that will run counts stale, as its
    # status row does
    if explain and pipeline_explanations:
        stale_count = sum(1 for e in pipeline_explanations if e["will_run"])
        recoveries = [e["recovery"] for e in pipeline_explanations if "recovery" in e]
    else:
        stale_count = sum(1 for s in pipeline_status if s["status"] == PipelineStatus.STALE)
        recoveries = [s["recovery"] for s in pipeline_status if "recovery" in s]
    # Pull restores missing outputs, and fetches missing objects stages read by hash, without
    # recomputing; skip the count when there is no remote to pull from. A stage's recovery is set
    # only when it brings the stage up to date with everything upstream of it
    # (`status.walk_run_cache`), so the count reads nothing else.
    missing_outputs_count = 0
    missing_reads_count = 0
    if remote_config.list_remotes():
        missing_outputs_count = recoveries.count(Recovery.PULL_OUTPUTS)
        missing_reads_count = recoveries.count(Recovery.PULL_READS)
    modified_count = sum(1 for f in tracked_status if f["status"] == TrackedFileStatus.MODIFIED)
    push_count = remote_status["push_count"] if remote_status else 0
    pull_count = remote_status["pull_count"] if remote_status else 0
    suggestions = status_mod.get_suggestions(
        stale_count,
        modified_count,
        push_count,
        pull_count,
        len(orphaned_locks),
        missing_outputs_count=missing_outputs_count,
        missing_reads_count=missing_reads_count,
        remote_configured=missing_outputs_count + missing_reads_count > 0,
        orphaned_instances=len(orphaned),
        # A bare pull with no pipeline found refuses without --all, and with --all here the
        # counts cover every pipeline: the suggested pull covers what status counted.
        pull_command="pivot pull --all"
        if pipeline is None or cli_decorators.get_all_pipelines_from_context()
        else "pivot pull",
    )

    # Quiet mode: no output, exit 1 if there are issues needing attention
    if quiet and not output_json:
        if stale_count > 0 or modified_count > 0 or not_expanded or orphaned:
            raise SystemExit(1)
        return

    if output_json:
        imports = import_statuses if check_imports else None
        if explain:
            _output_explain_json(
                pipeline_explanations,
                not_expanded,
                orphaned,
                tracked_status,
                remote_status,
                imports,
                suggestions,
                show_stages,
                show_tracked,
                show_remote,
            )
        else:
            _output_json(
                [*pipeline_status, *not_expanded, *orphaned],
                tracked_status,
                remote_status,
                imports,
                suggestions,
                show_stages,
                show_tracked,
                show_remote,
            )
    else:
        if explain:
            output_explain_text(
                pipeline_explanations,
                tracked_status,
                remote_status,
                suggestions,
                show_tracked,
                rows=[
                    *unexpanded_rows,
                    *(
                        console.ExplainRow(ORPHANED_ROW, row["name"], row["reason"])
                        for row in orphaned
                    ),
                ],
                will_run=stale_count,
            )
        else:
            _output_text(
                [*pipeline_status, *not_expanded, *orphaned],
                tracked_status,
                remote_status,
                suggestions,
                verbose,
                show_stages,
                show_tracked,
            )

        if import_statuses:
            _print_import_section(import_statuses)


def _output_json(
    pipeline_status: list[PipelineStatusInfo],
    tracked_status: list[TrackedFileInfo],
    remote_status: RemoteSyncInfo | None,
    imports: list[ImportStatusInfo] | None,
    suggestions: list[str],
    show_stages: bool,
    show_tracked: bool,
    show_remote: bool,
) -> None:
    """Output status as JSON."""
    data = StatusOutput()

    if show_stages:
        data["stages"] = [
            {**row, "reason": display.redact_url_credentials(row["reason"])}
            for row in pipeline_status
        ]

    if show_tracked:
        data["tracked_files"] = tracked_status

    if show_remote and remote_status:
        data["remote"] = remote_status

    if imports is not None:
        data["imports"] = imports

    if suggestions:
        data["suggestions"] = suggestions

    click.echo(display.to_json(data, indent=2))


def _output_explain_json(
    explanations: list[StageExplanation],
    not_expanded: list[PipelineStatusInfo],
    orphaned: list[PipelineStatusInfo],
    tracked_status: list[TrackedFileInfo],
    remote_status: RemoteSyncInfo | None,
    imports: list[ImportStatusInfo] | None,
    suggestions: list[str],
    show_stages: bool,
    show_tracked: bool,
    show_remote: bool,
) -> None:
    """Output status with detailed explanations as JSON. A stage that will run is stale,
    whatever outcome it keeps."""
    data = ExplainOutput()

    if show_stages:
        # Convert explanations to JSON-serializable format with name field
        stages = list[ExplainStageJson]()
        for exp in explanations:
            stage_data = ExplainStageJson(
                name=exp["stage_name"],
                status="stale" if exp["will_run"] else "cached",
                reason=display.redact_url_credentials(exp["reason"]),
                will_run=exp["will_run"],
                is_forced=exp["is_forced"],
                code_changes=exp["code_changes"],
                param_changes=exp["param_changes"],
                dep_changes=[dep_change_to_json(change) for change in exp["dep_changes"]],
                upstream_stale=exp["upstream_stale"],
            )
            if "outcome" in exp:
                stage_data["outcome"] = exp["outcome"]
            if "run_key" in exp:
                stage_data["run_key"] = exp["run_key"]
            if "recovery" in exp:
                stage_data["recovery"] = exp["recovery"]
            if "unknown" in exp:
                stage_data["unknown"] = exp["unknown"]
            if "uncounted" in exp:
                stage_data["uncounted"] = exp["uncounted"]
            if "excused" in exp:
                stage_data["excused"] = exp["excused"]
            if "source" in exp:
                stage_data["source"] = exp["source"]
            stages.append(stage_data)
        # A mapped stage not yet expanded: a run would expand it and run its instances
        for row in not_expanded:
            stage_data = ExplainStageJson(
                name=row["name"],
                status="not_expanded",
                reason=display.redact_url_credentials(row["reason"]),
                will_run=True,
                is_forced=False,
                code_changes=[],
                param_changes=[],
                dep_changes=[],
                upstream_stale=row["upstream_stale"],
            )
            if "outcome" in row:
                stage_data["outcome"] = row["outcome"]
            if "run_key" in row:
                stage_data["run_key"] = row["run_key"]
            stages.append(stage_data)
        # An instance whose key left its producer's listing: the run removes it, runs nothing
        stages.extend(
            ExplainStageJson(
                name=row["name"],
                status="orphaned",
                reason=display.redact_url_credentials(row["reason"]),
                will_run=False,
                is_forced=False,
                code_changes=[],
                param_changes=[],
                dep_changes=[],
                upstream_stale=row["upstream_stale"],
            )
            for row in orphaned
        )
        data["stages"] = stages

    if show_tracked:
        data["tracked_files"] = tracked_status

    if show_remote and remote_status:
        data["remote"] = remote_status

    if imports is not None:
        data["imports"] = imports

    if suggestions:
        data["suggestions"] = suggestions

    try:
        with gc_guard.pause_gc():
            rendered = display.to_json(data, indent=2)
    except RecursionError:
        for exp in explanations:
            stage_name = exp["stage_name"]
            for change in exp["param_changes"]:
                # Match ``data``'s 4-level wrapper depth so boundary depths still name the key.
                display.to_json(
                    {"s": [{"p": [change]}]},
                    indent=2,
                    source=f"Parameter '{change['key']}' of stage '{stage_name}'",
                )
        raise exceptions.PivotError(
            "Status explanation is nested too deep to encode as JSON"
        ) from None
    click.echo(rendered)


def _output_text(
    pipeline_status: list[PipelineStatusInfo],
    tracked_status: list[TrackedFileInfo],
    remote_status: RemoteSyncInfo | None,
    suggestions: list[str],
    verbose: bool,
    show_stages: bool,
    show_tracked: bool,
) -> None:
    """Output status as formatted text."""
    sections_printed = 0

    if show_stages:
        _print_pipeline_section(pipeline_status, verbose)
        sections_printed += 1

    if show_tracked:
        if sections_printed > 0:
            click.echo()
        _print_tracked_section(tracked_status, verbose)
        sections_printed += 1

    if remote_status:
        if sections_printed > 0:
            click.echo()
        _print_remote_section(remote_status)
        sections_printed += 1

    if suggestions:
        if sections_printed > 0:
            click.echo()
        _print_suggestions_section(suggestions)


def output_explain_text(
    explanations: list[StageExplanation],
    tracked_status: list[TrackedFileInfo] | None = None,
    remote_status: RemoteSyncInfo | None = None,
    suggestions: list[str] | None = None,
    show_tracked: bool = False,
    *,
    rows: Sequence[console.ExplainRow] = (),
    will_run: int,
) -> None:
    """Output detailed stage explanations as formatted text, then each of ``rows`` (a mapped
    stage, ``Pipeline.map``, or an instance of one) in its order, then a summary that counts
    ``will_run`` of the explanations among those that will run, the rest unchanged or not known
    (``StageExplanation``'s ``unknown``), and the rows by kind, in the order the kinds first come.
    `pivot status` and a run's prediction both count each explanation whose ``will_run`` is set."""
    sections_printed = 0

    # Always show stage explanations section
    if not explanations and not rows:
        click.echo("No stages to run")
    else:
        con = console.Console()
        for exp in explanations:
            con.explain_stage(exp)
        counts = collections.Counter[console.ExplainRowKind]()
        for row in rows:
            con.explain_row(row)
            counts[row.kind] += 1

        unknown = sum(1 for exp in explanations if "unknown" in exp and not exp["will_run"])
        con.explain_summary(will_run, len(explanations) - will_run - unknown, unknown, counts)
    sections_printed += 1

    if show_tracked and tracked_status is not None:
        if sections_printed > 0:
            click.echo()
        _print_tracked_section(tracked_status, verbose=False)
        sections_printed += 1

    if remote_status:
        if sections_printed > 0:
            click.echo()
        _print_remote_section(remote_status)
        sections_printed += 1

    if suggestions:
        if sections_printed > 0:
            click.echo()
        _print_suggestions_section(suggestions)


def _print_pipeline_section(pipeline_status: list[PipelineStatusInfo], verbose: bool) -> None:
    """Print pipeline status section. A mapped stage not yet expanded, and an orphaned instance
    of one, is always shown. Under ``--remote-run-cache``, the cached stages the remote's
    run-cache rows resolve are named after the counts; a stale one, whose step failed, is not."""
    click.echo("Pipeline Status")

    if not pipeline_status:
        click.echo("  No stages registered")
        return

    not_expanded = sum(1 for s in pipeline_status if s["status"] == PipelineStatus.NOT_EXPANDED)
    orphaned = sum(1 for s in pipeline_status if s["status"] == PipelineStatus.ORPHANED)
    total = len(pipeline_status) - not_expanded - orphaned
    stale = sum(1 for s in pipeline_status if s["status"] == PipelineStatus.STALE)
    click.echo(f"  {total} stages: {total - stale} cached, {stale} stale")
    remote_hits = [
        s["name"]
        for s in pipeline_status
        if s["status"] == PipelineStatus.CACHED and types.is_remote_hit(s)
    ]
    if remote_hits:
        names = ", ".join(display.escape_control(name) for name in remote_hits)
        click.echo(f"  \u21e3 {len(remote_hits)} stages in the remote run cache: {names}")
    if not_expanded:
        noun = "stage" if not_expanded == 1 else "stages"
        click.echo(f"  {not_expanded} mapped {noun} not yet expanded")
    if orphaned:
        noun = "instance" if orphaned == 1 else "instances"
        click.echo(f"  {orphaned} orphaned {noun} of mapped stages")
    unknown = (
        s["unknown"]
        for s in pipeline_status
        if s["status"] == PipelineStatus.CACHED and "unknown" in s
    )
    for line in console.not_known_lines(unknown, "cached"):
        click.echo(line)
    for line in display.noted_lines(s["excused"] for s in pipeline_status if "excused" in s):
        click.echo(line)
    click.echo()

    stages_to_show = (
        pipeline_status
        if verbose
        else [s for s in pipeline_status if s["status"] != PipelineStatus.CACHED]
    )

    icons = {
        PipelineStatus.CACHED: "\u2713",
        PipelineStatus.STALE: "\u26a0",
        PipelineStatus.NOT_EXPANDED: "\u2026",
        PipelineStatus.ORPHANED: "\u2212",
    }
    for stage in stages_to_show:
        reason = display.safe_line(stage["reason"]) or "-"
        click.echo(f"  {icons[stage['status']]} {stage['name']:<20} {reason}")


def _print_tracked_section(tracked_status: list[TrackedFileInfo], verbose: bool) -> None:
    """Print tracked files section."""
    click.echo("Tracked Files")

    if not tracked_status:
        click.echo("  No tracked files")
        return

    total = len(tracked_status)
    counts = collections.Counter(f["status"] for f in tracked_status)

    parts = [
        f"{counts[TrackedFileStatus.CLEAN]} clean",
        f"{counts[TrackedFileStatus.MODIFIED]} modified",
    ]
    for kind in (TrackedFileStatus.MISSING, TrackedFileStatus.UNREADABLE):
        if counts[kind] > 0:
            parts.append(f"{counts[kind]} {kind}")
    click.echo(f"  {total} files: {', '.join(parts)}")
    click.echo()

    files_to_show = (
        tracked_status
        if verbose
        else [f for f in tracked_status if f["status"] != TrackedFileStatus.CLEAN]
    )

    for file in files_to_show:
        match file["status"]:
            case TrackedFileStatus.CLEAN:
                icon = "\u2713"
            case TrackedFileStatus.MODIFIED:
                icon = "\u26a0"
            case TrackedFileStatus.MISSING | TrackedFileStatus.UNREADABLE:
                icon = "\u2717"
        click.echo(f"  {icon} {display.escape_control(file['path']):<30} {file['status']}")


def _print_remote_section(remote_status: RemoteSyncInfo) -> None:
    """Print remote status section."""
    name = display.escape_control(remote_status["name"])
    url = display.escape_control(remote_status["url"])
    click.echo(f"Remote Status ({name} \u2192 {url})")
    click.echo(f"  \u2191 {remote_status['push_count']} to push")
    click.echo(f"  \u2193 {remote_status['pull_count']} to pull")


def _print_import_section(import_statuses: list[ImportStatusInfo]) -> None:
    """Print import status section."""
    click.echo()
    click.echo("Imports")

    for info in import_statuses:
        path = display.escape_control(info["path"])
        if info["status"] is ImportCheckStatus.UPDATE_AVAILABLE:
            current = display.escape_control(info["current_rev"] or "")
            latest = display.escape_control(info["latest_rev"] or "")
            click.echo(f"  \u26a0 {path}: update available ({current}.. \u2192 {latest}..)")
        elif info["status"] is ImportCheckStatus.ERROR:
            click.echo(
                f"  \u2717 {path}: check failed ({display.escape_control(info['error'] or '')})"
            )
        else:
            click.echo(f"  \u2713 {path}: up to date")


def _print_suggestions_section(suggestions: list[str]) -> None:
    """Print suggestions section."""
    click.echo("Suggestions")
    for suggestion in suggestions:
        click.echo(f"  {suggestion}")
