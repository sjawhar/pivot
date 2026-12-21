from __future__ import annotations

import logging

import click

from pivot import exceptions, names
from pivot.cli import decorators as cli_decorators
from pivot.cli import helpers as cli_helpers
from pivot.executor import commit

logger = logging.getLogger(__name__)


def _split_targets(stages: tuple[str, ...]) -> tuple[list[str] | None, list[str] | None]:
    """The stages to commit first, then the mapped stages (``Pipeline.map``) and instances to
    commit once their producers are committed (``names.resolve_target``); None for every one
    of each when no target is given.

    Raises:
        StageNotFoundError: Naming every target that names no stage, mapped stage or instance.
    """
    if not stages:
        return None, None
    pipeline = cli_helpers.get_pipeline()
    registered = dict.fromkeys(pipeline.list_stages())
    templates = pipeline.list_templates()
    first = list[str]()
    mapped = list[str]()
    unknown = list[str]()
    for target in stages:
        name = names.resolve_target(target, registered, templates)
        if name in registered:
            first.append(name)
        elif name is not None:
            mapped.append(name)
        else:
            unknown.append(target)
    if unknown:
        raise exceptions.StageNotFoundError(unknown, available_stages=[*registered, *templates])
    return first, mapped


def _report(committed: list[str], failed: list[str]) -> None:
    if committed:
        click.echo(f"Committed {len(committed)} stage(s):")
        for stage_name in committed:
            click.echo(f"  {stage_name}")
    if failed:
        click.echo(f"Failed {len(failed)} stage(s):")
        for stage_name in failed:
            click.echo(f"  {stage_name}")
    if not committed and not failed:
        click.echo("Nothing to commit")


@cli_decorators.pivot_command("commit", allow_all=True, refuse_unusable_state_dir=True)
@click.argument("stages", nargs=-1)
@click.pass_context
def commit_command(ctx: click.Context, stages: tuple[str, ...]) -> None:
    """Commit current workspace state for stages.

    Hashes current deps and outputs, writes lock files and cache.
    Without arguments, commits each stage whose decision from the workspace as it stands, each
    stage decided alone, is not skip or restore, and each skipped or restored stage whose
    outputs a `--no-commit` run wrote (its `nocommit:` record); a stage that cannot run fails,
    with its reason. A stage mapped over a directory output (`pipeline.map`) is committed as
    its instances once its producer is current, so its producer is committed first; a target
    may name the mapped stage or one of its instances.
    Without arguments, a mapped stage whose producer is current but which cannot expand (its
    listing cannot be read or looked up, or another refusal) fails, with the reason.
    """
    cli_ctx = cli_helpers.get_cli_context(ctx)
    quiet = cli_ctx["quiet"]
    pipeline = cli_helpers.get_pipeline()

    first, mapped = _split_targets(stages)
    committed, failed = (
        commit.commit_stages(pipeline, first, warn_left_out_symlinks=not quiet)
        if first is None or first
        else (list[str](), list[str]())
    )
    try:
        if (mapped is None or mapped) and pipeline.list_templates():
            from pivot import status
            from pivot.engine import start

            # The producers are committed now: expand as a run would, through the walk of the
            # plan that refuses nothing, then commit the instances (every stale one, or those
            # the targets name). Commit removes no instance, so the walk removes none either,
            # or it would decide a producer on a file still on disk as one already gone; and it
            # runs no stage, so it deletes no output: an incremental output or one over a
            # missing tracked file, which the run's expansion refuses to delete, is committed
            _, walked = status.walk_decisions(
                pipeline,
                mapped,
                mapped,
                None,
                single_stage=False,
                force=False,
                options=start.PredictedRunOptions(committing=True),
            )
            result = walked.mapped
            instances = (
                [name for added in result["expanded"].values() for name in added]
                if mapped is None
                else list(cli_helpers.require_expanded_targets(tuple(mapped), result))
            )
            if instances:
                more_committed, more_failed = commit.commit_stages(
                    pipeline,
                    instances,
                    stale_only=mapped is None,
                    warn_left_out_symlinks=not quiet,
                )
                committed.extend(more_committed)
                failed.extend(more_failed)
            if mapped is None:
                for name in pipeline.list_templates():
                    if name in result["refused"]:
                        logger.error(
                            "Stage '%s': %s — skipping", name, result["not_expanded"][name]
                        )
                        failed.append(name)
    except (exceptions.PivotError, click.ClickException):
        # What was committed before the refusal stays committed: say so before the error
        if not quiet and (committed or failed):
            _report(committed, failed)
        raise

    if not quiet:
        _report(committed, failed)

    if failed:
        ctx.exit(1)
