from __future__ import annotations

from typing import TYPE_CHECKING

import click

from pivot import config, display
from pivot import state_dir as state_dir_mod
from pivot.cli import decorators as cli_decorators
from pivot.cli import helpers as cli_helpers
from pivot.storage import state
from pivot.types import StageStatus

if TYPE_CHECKING:
    import pathlib

    from pivot.run_history import RunManifest


def _run_history_dirs() -> list[pathlib.Path]:
    """The directories whose ``state.lmdb`` can hold this project's runs, the command's first.

    A run record is read where it was written, and a project can have runs in both of its state
    directories (``state_dir.other_state_dir_for``): in the configured one, and in ``.pivot`` from
    a run made before ``core.state_dir`` was set or while the configured path could not be
    written, whether or not it can be written now. Reading needs no write permission, so both are
    read whenever both hold a database, and the commands merge their runs newest first.
    """
    state_dir = config.locate_state_dir()
    dirs = [state_dir]
    other = state_dir_mod.other_state_dir_for(state_dir)
    if other is not None and (other / "state.lmdb").is_dir():
        dirs.append(other)
    return dirs


def _list_runs(limit: int) -> list[RunManifest]:
    """The project's most recent runs, newest first, from every directory that holds runs."""
    runs: dict[str, RunManifest] = {}
    for state_dir in _run_history_dirs():
        with state.StateDB(state_dir) as state_db:
            for run in state_db.list_runs(limit=limit):
                runs.setdefault(run["run_id"], run)
    # Run IDs are timestamp-prefixed, so sorting them orders the runs by time.
    return sorted(runs.values(), key=lambda run: run["run_id"], reverse=True)[:limit]


def _read_run(run_id: str) -> RunManifest | None:
    """One run by ID, from whichever of the project's directories recorded it."""
    for state_dir in _run_history_dirs():
        with state.StateDB(state_dir) as state_db:
            run = state_db.read_run(run_id)
        if run is not None:
            return run
    return None


def _shown_run(run: RunManifest) -> RunManifest:
    """``run`` as ``--json`` prints it: a new record whose each stage's reason has its URL
    user-info hidden; ``run`` itself is not changed."""
    return {
        **run,
        "stages": {
            name: {**record, "reason": display.redact_url_credentials(record["reason"])}
            for name, record in run["stages"].items()
        },
    }


@cli_decorators.pivot_command(auto_discover=False)
@click.option(
    "--limit",
    "-n",
    type=click.IntRange(min=1),
    default=10,
    help="Number of runs to show (at least 1)",
)
@click.option("--json", "output_json", is_flag=True, help="Output as JSON")
@click.pass_context
def history(ctx: click.Context, limit: int, output_json: bool) -> None:
    """List recent pipeline runs."""
    cli_ctx = cli_helpers.get_cli_context(ctx)
    quiet = cli_ctx["quiet"]

    runs = _list_runs(limit)

    if output_json:
        click.echo(display.to_json([_shown_run(run) for run in runs], indent=2))
        return

    if quiet:
        return

    if not runs:
        click.echo("No runs recorded")
        return

    click.echo("Run ID                      Ran  Skipped  Failed  Duration")
    click.echo("-" * 60)

    for run in runs:
        _print_run_summary(run)


def _print_run_summary(run: RunManifest) -> None:
    """Print single-line summary of a run as table row."""
    stages = run["stages"]
    ran = sum(1 for s in stages.values() if s["status"] == StageStatus.RAN)
    skipped = sum(
        1
        for s in stages.values()
        if s["status"] in (StageStatus.CACHED, StageStatus.BLOCKED, StageStatus.CANCELLED)
    )
    failed = sum(1 for s in stages.values() if s["status"] == StageStatus.FAILED)

    total_duration_ms = sum(s["duration_ms"] for s in stages.values())
    duration_str = _format_duration(total_duration_ms)

    run_id = display.escape_control(run["run_id"])
    click.echo(f"{run_id:<26}  {ran:>3}  {skipped:>7}  {failed:>6}  {duration_str:>8}")


@cli_decorators.pivot_command("show", auto_discover=False)
@click.argument("run_id", required=False)
@click.option("--json", "output_json", is_flag=True, help="Output as JSON")
@click.pass_context
def show_cmd(ctx: click.Context, run_id: str | None, output_json: bool) -> None:
    """Show details of a specific run.

    If RUN_ID is not provided, shows the most recent run.
    """
    cli_ctx = cli_helpers.get_cli_context(ctx)
    quiet = cli_ctx["quiet"]

    if run_id:
        run = _read_run(run_id)
        if run is None:
            raise click.ClickException(f"Run not found: {run_id}")
    else:
        runs = _list_runs(1)
        if not runs:
            raise click.ClickException("No runs recorded")
        run = runs[0]

    if output_json:
        click.echo(display.to_json(_shown_run(run), indent=2))
        return

    if not quiet:
        _print_run_detail(run)


def _print_run_detail(run: RunManifest) -> None:
    """Print detailed view of a run."""
    click.echo(f"Run:     {display.escape_control(run['run_id'])}")
    click.echo(f"Started: {display.escape_control(run['started_at'])}")
    click.echo(f"Ended:   {display.escape_control(run['ended_at'])}")

    if run["targeted_stages"]:
        click.echo("Targets:")
        for target in run["targeted_stages"]:
            click.echo(f"  - {display.escape_control(target)}")

    click.echo()
    click.echo("Stages:")

    stages = run["stages"]
    if not stages:
        click.echo("  No stages")
        return

    click.echo(f"  {'Stage':<25} {'Status':<8} {'Duration':>8}  Reason")
    click.echo(f"  {'-' * 70}")

    for name in run["execution_order"]:
        record = stages[name]
        status = record["status"]
        reason = record["reason"]
        duration_str = _format_duration(record["duration_ms"])

        match status:
            case StageStatus.RAN:
                icon = "\u2713"
            case StageStatus.CACHED | StageStatus.BLOCKED | StageStatus.CANCELLED:
                icon = "\u2022"
            case StageStatus.FAILED:
                icon = "\u2717"

        shown_name = display.escape_control(name)
        shown_reason = display.safe_line(reason)
        click.echo(f"  {icon} {shown_name:<24} {status:<8} {duration_str:>8}  {shown_reason}")


def _format_duration(duration_ms: int) -> str:
    """Format duration in human-readable form."""
    if duration_ms < 1000:
        return f"{duration_ms}ms"
    if duration_ms < 60000:
        return f"{duration_ms / 1000:.1f}s"
    minutes = duration_ms // 60000
    seconds = (duration_ms % 60000) / 1000
    return f"{minutes}m{seconds:.0f}s"
