from __future__ import annotations

import pathlib
import sys
import time
from typing import TYPE_CHECKING

import click

from pivot import config, display, exceptions, project
from pivot.cli import decorators as cli_decorators
from pivot.cli import helpers as cli_helpers
from pivot.storage import gc, naming, state

if TYPE_CHECKING:
    from pivot.storage.gc import GcResult, Plan, ProjectScope, Roots


def _echo(message: str, *, to_stderr: bool) -> None:
    click.echo(message, err=to_stderr)


def _plan_prune(state_dir: pathlib.Path, retention: int) -> state.PrunePlan | None:
    """What a run-history prune would do, without mutating anything (``StateDB.plan_prune``), so
    the plan drops the run-cache rows a confirmed run's prune drops (``StateDB.prune_run_cache``).
    None when no run is beyond the retention, and the prune drops no row.
    """
    if not (state_dir / "state.lmdb").exists():
        return None
    with state.StateDB(state_dir, readonly=True) as db:
        return db.plan_prune(retention)


def _apply_prune(state_dir: pathlib.Path, retention: int) -> int:
    """Prune this project's run history to the retention and return the number of runs removed.

    Pruning also drops the run-cache rows the kept runs do not keep
    (``run_history.run_cache_keeps``), the policy every pipeline run already applies
    (``StateDB.prune_runs``). This mutates, so it runs only in a confirmed, non-dry collection,
    after the plan and the prompt.
    """
    if not (state_dir / "state.lmdb").exists():
        return 0
    with state.StateDB(state_dir) as db:
        return db.prune_runs(retention)


def _format_grace(hours: float) -> str:
    """Format a grace period so a small one is not rounded to a misleading ``0.0h``."""
    if hours == 0 or hours >= 0.1:
        return f"{hours:.1f}"
    return f"{hours:g}"


def _summary_lines(
    result: GcResult,
    roots: Roots,
    scopes: list[ProjectScope],
    object_root: pathlib.Path,
    grace_hours: float,
) -> list[str]:
    """The two lines every collection prints before saying what it removed.

    ``.pvt`` files name objects exactly as a lock does and are counted with the locks. A run
    whose ``unfollowed`` count is not zero prints its unfollowed-link reason in place of the
    per-reason counts. A keep-everything run of a cache that holds no objects counts none as
    unfollowed, so it prints the per-reason counts, each reason keeping 0 objects.
    """
    kept = result["kept"]
    by = kept["by"]
    counts = roots["counts"]
    reasons = (
        "every object was kept because a symlink this run could not follow may hide records"
        if by["unfollowed"]
        else (
            f"{by['locks'] + by['run_cache']:,} named by {counts['locks']:,} locks and "
            + f"{counts['rows']:,} run-cache entries in {len(scopes)} projects,\n"
            + f"  {by['links']:,} by {counts['links']:,} workspace links, "
            + f"{by['grace']:,} by the {_format_grace(grace_hours)}h grace, "
            + f"{by['hardlinked']:,} still hardlinked elsewhere"
        )
    )
    return [
        f"Scanned {result['scanned']['objects']:,} objects "
        + f"({gc.format_bytes(result['scanned']['bytes'])}) in "
        + f"{display.escape_control(str(object_root))}.",
        f"Kept {kept['objects']:,} objects ({gc.format_bytes(kept['bytes'])}): " + f"{reasons}.",
    ]


def _warn_unfollowed(roots: Roots) -> None:
    """Warn that unfollowed symlinks keep every cache object (``Roots.outward_dirs``)."""
    _echo(
        "Warning: could not follow symlinked directories that leave the project, "
        + "classify a symlink as a cache object, or follow a symlink whose target is "
        + "missing: "
        + ", ".join(display.escape_control(d) for d in roots["outward_dirs"])
        + ". The records under them are invisible, so this run keeps every cache "
        + "object and removes nothing. Move the directory inside the project, point "
        + "the link at a path inside the project, repair the link, or mount its "
        + "target. Nothing was removed.",
        to_stderr=True,
    )


def _linked_disclosure(plan: Plan) -> str:
    """What ``--remove-linked`` removes that the default run would keep."""
    linked = plan["linked"]
    return (
        f"--remove-linked: {linked['objects']:,} of the {len(plan['doomed']):,} objects to "
        + f"remove ({gc.format_bytes(linked['bytes'])}) are still hardlinked outside this "
        + "cache or in a tree this run keeps; removing them frees nothing until that other "
        + "entry goes."
    )


def _confirm(plan: Plan, object_root: pathlib.Path, *, assume_yes: bool) -> None:
    """Ask before removing anything.

    Raises:
        click.ClickException: stdin is not a terminal and ``--yes`` was not given.
        click.Abort: the user answered no.
    """
    if assume_yes:
        return
    if not sys.stdin.isatty():
        raise click.ClickException(
            f"Refusing to remove {len(plan['doomed']):,} objects "
            + f"({gc.format_bytes(plan['doomed_bytes'])}) from {object_root} without "
            + "confirmation: stdin is not a terminal. Re-run with --yes, or with --dry-run to "
            + "see the plan. Nothing was removed."
        )
    click.confirm(
        f"Remove {len(plan['doomed']):,} objects "
        + f"({gc.format_bytes(plan['doomed_bytes'])}) from "
        + f"{display.escape_control(str(object_root))}?",
        abort=True,
        err=True,
    )


@cli_decorators.pivot_command("gc", auto_discover=False)
@click.option("--dry-run", is_flag=True, help="Print the plan and remove nothing.")
@click.option(
    "--yes",
    "-y",
    "assume_yes",
    is_flag=True,
    help="Remove without asking. Required when stdin is not a terminal.",
)
@click.option(
    "--projects",
    "project_paths",
    multiple=True,
    type=click.Path(exists=True, file_okay=False, path_type=pathlib.Path),
    help=(
        "Another project that shares this cache. Repeatable. Each is recorded in the cache's "
        "register, so later runs need no flag."
    ),
)
@click.option(
    "--grace-hours",
    type=click.FloatRange(min=0),
    default=gc.DEFAULT_GRACE_HOURS,
    show_default=True,
    help=(
        "Keep every object published, or whose hard links changed, in the last N hours, named "
        "or not."
    ),
)
@click.option(
    "--remove-linked",
    is_flag=True,
    help=(
        "Also remove objects a directory entry outside the cache, or a tree this run keeps, "
        "still hardlinks."
    ),
)
@click.option(
    "--json",
    "output_json",
    is_flag=True,
    help="Output as JSON. Writes one document to stdout; notes go to stderr.",
)
@click.pass_context
def gc_cmd(
    ctx: click.Context,
    dry_run: bool,
    assume_yes: bool,
    project_paths: tuple[pathlib.Path, ...],
    grace_hours: float,
    remove_linked: bool,
    output_json: bool,
) -> None:
    """Remove the cache objects no record names.

    Pivot keeps every object named by a stage lock, a `.pvt` file, a run-cache row or a
    workspace link, in this project and in every project the cache records;
    every object published, or whose hard links changed, in the last --grace-hours; and every
    object a directory entry outside the cache, or a file of a tree this run keeps, still
    hardlinks. It removes the rest, and first prunes this project's run history to
    core.run_history_retention, as every pipeline run does.

    A cache outside the project root may hold another project's outputs, whose records this
    project cannot read. Pivot records each project that uses a cache under <cache>/projects/
    and refuses to collect an external cache that records none; --projects names them.

    A real run asks before it removes anything, and needs --yes when stdin is not a terminal.
    """
    started = time.monotonic()
    notes_to_stderr = output_json
    quiet = cli_helpers.get_cli_context(ctx)["quiet"]
    project_root = project.get_project_root()
    # Reads the register as earlier runs left it: this project's own entry, written by every
    # other command, would otherwise make an unrecorded cache look recorded.
    cache_dir = config.get_cache_dir()
    object_root = cache_dir / naming.OBJECTS_DIR
    state_dir = config.get_state_dir()
    # The layout is resolved once, for every step of this collection (RP), and its directories
    # stay open until the command ends.
    snapshot = ctx.with_resource(gc.store_snapshot(cache_dir))

    scopes = gc.resolve_scopes(snapshot, project_root, state_dir, project_paths, dry_run=dry_run)
    if not dry_run:
        naming.register_project(cache_dir, project_root, state_dir, layout=snapshot.layout)

    if not cache_dir.is_dir():
        # A cache that has never stored anything has nothing to collect. Pivot does not create
        # it just to lock it; it reports nothing to remove and exits 0.
        empty = gc.result_document(
            cache_dir,
            gc.empty_plan(),
            gc.ObjectCount(objects=0, bytes=0),
            scopes,
            dry_run=dry_run,
        )
        if output_json:
            click.echo(display.to_json(empty, indent=2))
            return
        if not quiet:
            click.echo(
                f"{display.escape_control(str(object_root))} does not exist, so this cache has "
                + "stored nothing; there is nothing to remove."
            )
        return

    retention = config.get_run_history_retention()
    prune_plan = _plan_prune(state_dir, retention)

    with gc.collection_lock(snapshot):
        # The plan and the prompt stay OUTSIDE the naming lock, so a dry run and a prompted
        # user do not block writers. The confirmed non-dry path takes the naming lock
        # exclusively to re-read the register, prune, collect roots and delete.
        try:
            roots = gc.collect_roots(
                scopes,
                snapshot,
                prune_state_dir=state_dir,
                valid_run_ids=None if prune_plan is None else prune_plan.to_keep,
            )
            keep_all = bool(roots["outward_dirs"])
            if roots["outward_dirs"]:
                _warn_unfollowed(roots)
            plan = gc.build_plan(
                snapshot, roots, grace_hours=grace_hours, remove_linked=remove_linked
            )

            removed = gc.ObjectCount(objects=len(plan["doomed"]), bytes=plan["doomed_bytes"])
            if dry_run:
                if prune_plan is not None and not keep_all:
                    _echo(
                        f"Would prune {len(prune_plan.to_delete):,} runs beyond the retention of "
                        + f"{retention} (core.run_history_retention).",
                        to_stderr=notes_to_stderr,
                    )
            else:
                if plan["doomed"]:
                    if remove_linked and plan["linked"]["objects"]:
                        _echo(_linked_disclosure(plan), to_stderr=notes_to_stderr)
                    _confirm(plan, object_root, assume_yes=assume_yes)
                # Confirmed. Everything a deletion depends on is read here, under the exclusive
                # naming lock, so nothing a run named while the plan was built or the prompt
                # waited can be missed: the register, every record, and, after the prune,
                # the run-cache rows that remain. The plan read before the lock only limits
                # which objects are candidates; it never licenses a deletion on its own.
                with gc.naming_exclusive(snapshot):
                    scopes = gc.resolve_scopes(snapshot, project_root, state_dir, project_paths)
                    roots = gc.collect_roots(scopes, snapshot)
                    removed = gc.ObjectCount(objects=0, bytes=0)
                    if roots["outward_dirs"]:
                        if not keep_all:
                            _warn_unfollowed(roots)
                        plan = gc.keep_everything(plan["scanned"])
                    else:
                        pruned = _apply_prune(state_dir, retention)
                        if pruned:
                            _echo(
                                f"Pruned {pruned:,} runs beyond the retention of {retention} "
                                + "(core.run_history_retention).",
                                to_stderr=notes_to_stderr,
                            )
                            gc.reread_run_cache(roots, scopes, snapshot)
                        if plan["doomed"]:
                            removed = gc.execute_plan(plan, snapshot=snapshot, roots=roots)
                        gc.collect_used_records(snapshot, roots, grace_hours=grace_hours)
        except gc.ProjectUnreadableError as e:
            raise exceptions.CacheCollectionRefusedError(
                gc.refusal_unreadable(
                    cache_dir, len(scopes), [(gc.scope_label(e.scope), e.reason)], e.remedy
                )
            ) from e

    result = gc.result_document(cache_dir, plan, removed, scopes, dry_run=dry_run)
    if output_json:
        click.echo(display.to_json(result, indent=2))
        return
    if quiet:
        return

    lines = _summary_lines(result, roots, scopes, object_root, grace_hours)
    if dry_run:
        lines.append(
            f"Would remove {removed['objects']:,} objects "
            + f"({gc.format_bytes(removed['bytes'])}). Nothing was removed (--dry-run)."
        )
        if remove_linked and plan["linked"]["objects"]:
            lines.append(_linked_disclosure(plan))
    else:
        lines.append(
            f"Removed {removed['objects']:,} objects ({gc.format_bytes(removed['bytes'])}) "
            + f"in {time.monotonic() - started:.1f}s."
        )
    for line in lines:
        click.echo(line)
