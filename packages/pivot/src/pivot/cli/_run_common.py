"""Shared helpers for run and repro CLI commands."""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import datetime
import functools
import logging
import sys
import threading
from collections.abc import (  # noqa: TC003 - used in function signatures
    Callable,
    Collection,
    Coroutine,
    Mapping,
)
from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
    NotRequired,
    TextIO,
    TypedDict,
    cast,
    override,
)

import anyio
import click

from pivot import config, discovery, display, exceptions, hooks, orphans
from pivot.cli import _own_emit
from pivot.cli import decorators as cli_decorators
from pivot.cli import helpers as cli_helpers
from pivot.engine import engine, sinks
from pivot.executor import core as executor_core
from pivot.types import (
    DecisionOutcome,
    InstancesRemovedEvent,
    OnError,
    RunCacheSource,
    RunEventType,
    StageCompleteEvent,
    StageExplanation,
    StagesExpandedEvent,
    StageStatus,
)

if TYPE_CHECKING:
    import concurrent.futures
    import pathlib
    from collections.abc import Generator, Sequence

    import networkx as nx

    from pivot.cli.console import ExplainRow
    from pivot.cli.status import Explained
    from pivot.engine import sources as engine_sources
    from pivot.engine.types import OutputEvent, StageCompleted
    from pivot.executor import ExecutionSummary
    from pivot.registry import PipelineLike


logger = logging.getLogger(__name__)

_POLLER_CONNECT_ATTEMPTS = 30
_POLLER_CONNECT_RETRY_S = 1.0
_POLLER_STOP_CHECK_S = 0.05
_ENGINE_STOP_CHECK_S = 0.05
POLLER_THREAD_NAME = "pivot-tui-event-poller"
JSONL_SCHEMA_VERSION = 4


def _record_key(record: logging.LogRecord) -> tuple[object, ...]:
    """Return the user-visible identity of a log record, uniquely if it cannot format."""
    try:
        exception = logging.Formatter().formatException(record.exc_info) if record.exc_info else ""
        return (record.name, record.levelno, record.getMessage(), exception, record.stack_info)
    except Exception:
        # Handler.handle() reports bad records through handleError. The deferral must never
        # interrupt the thread that logged one, and this unique object cannot be reused.
        return (object(),)


class _HoldWhileTuiRuns(logging.Filter):
    """Filter one console handler before, during and after the TUI owns the terminal."""

    _lock: threading.RLock
    _tui_started: threading.Event
    _own_handle: bool  # Whether the wrapped handle is an own handle, decided once at attach.
    _printed: set[tuple[object, ...]]
    _held: dict[tuple[object, ...], logging.LogRecord]
    _released: bool

    def __init__(self, tui_started: threading.Event, *, own_handle: bool) -> None:
        super().__init__()
        self._lock = threading.RLock()
        self._tui_started = tui_started
        self._own_handle = own_handle
        self._printed = set[tuple[object, ...]]()
        self._held = dict[tuple[object, ...], logging.LogRecord]()
        self._released = False

    @staticmethod
    def _condition(record: logging.LogRecord) -> tuple[str, object] | None:
        """Return only the condition protocol owned by Pivot's loggers."""
        if record.name == "pivot" or record.name.startswith("pivot."):
            return getattr(record, "pivot_condition", None)
        return None

    def _key(self, record: logging.LogRecord) -> tuple[object, ...]:
        """Include a Pivot-owned condition so a later pipeline error cannot replace an earlier one.

        In an own handle's filter, where no handler lock comes first, call it before taking
        ``_lock``: the key runs the record's own code, which can log through another handler.
        The native paths hold ``_lock`` while logging's handle filters.
        """
        key = _record_key(record)
        condition = self._condition(record)
        return (*key, condition) if condition is not None else key

    @override
    def filter(self, record: logging.LogRecord) -> bool:
        """Before and after the TUI, pass each record but a warning or error equal to one
        already printed; during it, hold new warning-or-higher records."""
        # A record with a traceback (--verbose logs a failed stage's at DEBUG) is held for after
        # the TUI like a warning; any other sub-warning record prints only outside the TUI.
        keyed = (
            record.levelno >= logging.WARNING or record.exc_info is not None
        ) and record.name.partition(".")[0] != "pivot_tui"
        key = self._key(record) if keyed else None
        # An own handle runs its filter with no deferral lock held, perhaps on another thread,
        # beside other calls' filters and release, so the decision takes the lock itself.
        with self._lock:
            printing = self._released or not self._tui_started.is_set()
            if key is None:
                return printing
            if printing:
                if key in self._printed:
                    return False
                if record.levelno >= logging.WARNING:
                    # _own_emit.handle_record, Pivot's Handler.handle hook, marks this key
                    # printed once it has written the record (mark_printed).
                    _own_emit.note_passed(self.mark_printed, key)
                return True
            if key not in self._printed:
                self._held.setdefault(key, record)
            return False

    def mark_printed(self, key: tuple[object, ...]) -> None:
        """Mark a written warning's key printed, unless released or holding that key."""
        with self._lock:
            if not self._released and key not in self._held:
                self._printed.add(key)

    def _take_held(self, conditions: Mapping[str, object]) -> list[logging.LogRecord]:
        """Mark the deferral released, and take the held records that still describe the engine
        state at TUI exit."""
        with self._lock:
            self._released = True
            records = [
                record
                for record in self._held.values()
                if (condition := self._condition(record)) is None
                or conditions.get(condition[0], condition[1]) == condition[1]
            ]
            self._held.clear()
            return records

    def handle_with(
        self,
        handler: logging.Handler,
        original_handle: Callable[[logging.LogRecord], bool],
        record: logging.LogRecord,
    ) -> bool:
        """Run the wrapped handle: an own handle with no lock, logging's own under two locks.

        An own handle of the handler runs with no lock held, as logging calls it, and is counted
        so that takeover waits for it. Logging's own handle, or Pivot's hook, runs under
        handler-then-deferral locks, and takeover takes the deferral lock, so that no passing
        native write or flush runs while takeover marks the TUI started. The handler's own lock
        comes first: Pivot's hook takes it again inside, around emit, and a thread may already
        hold it here, when an emit logs through this handler again, so every path takes it
        before the deferral's. Either way the wrapped handle runs with the handle_record call of
        an outer record hidden, so its filters note into its own call.
        """
        if self._own_handle:
            with _own_emit.counted_call(handler), _own_emit.hidden_write_call():
                return original_handle(record)
        # As Python 3.13's Handler.handle takes the handler's lock: a with statement, never
        # acquire or release (/usr/lib/python3.13/logging/__init__.py).
        with handler.lock, self._lock, _own_emit.hidden_write_call():  # pyright: ignore[reportOptionalContextManager] - Python 3.13's Handler.handle
            return original_handle(record)

    @property
    def filter_lock(self) -> threading.RLock:
        """The lock that guards filter decisions and warning bookkeeping."""
        return self._lock

    def release(
        self,
        handler: logging.Handler,
        original_handle: Callable[[logging.LogRecord], bool],
        conditions: Mapping[str, object],
    ) -> None:
        """Print held records that still describe the engine state at TUI exit.

        An own handle prints each collected as a route's call of its handle would be, with no
        lock held. Logging's own handle, or Pivot's hook, prints under handler-then-deferral
        locks, the handler's first, as ``handle_with`` takes them.
        """
        if self._own_handle:
            for record in self._take_held(conditions):
                _own_emit.collect_handle(handler, record, original_handle)
            return
        with handler.lock, self._lock:  # pyright: ignore[reportOptionalContextManager] - as handle_with takes it
            for record in self._take_held(conditions):
                original_handle(record)


# A console handler that the deferral wraps: the handler, its hold, the handle it saved and the
# wrapper that it put in that handle's place.
type _Wrapped = tuple[
    logging.Handler,
    _HoldWhileTuiRuns,
    Callable[[logging.LogRecord], bool],
    functools.partial[bool],
]


@contextlib.contextmanager
def _hold_every_deferral_lock(locks: Sequence[threading.RLock]) -> Generator[None]:
    """Hold every deferral lock at once, never waiting on one while holding another.

    A native handle holds its deferral lock while its emit can log through another handler, so
    taking the locks one by one in a fixed order can deadlock against it. As C++'s ``std::lock``
    does, block on one lock and try each other without blocking; on a miss, let every lock go
    and block first on the one missed. ``held`` owns each lock from the moment it is taken, so an
    interrupt between locks lets every lock taken go.
    """
    with contextlib.ExitStack() as held:
        first = 0
        while locks:
            held.enter_context(locks[first])
            for index, lock in enumerate(locks):
                if index == first:
                    continue
                # Pivot's own RLocks: a try without blocking is always valid.
                if not lock.acquire(False):
                    held.close()
                    first = index
                    break
                held.callback(lock.release)
            else:
                break
        yield


class _ConsoleDeferral:
    """Attach console filters, and start the Textual TUI only after every write they passed."""

    _tui_started: threading.Event
    _conditions: Callable[[], Mapping[str, object]]
    _handlers: list[_Wrapped]

    def __init__(self, conditions: Callable[[], Mapping[str, object]]) -> None:
        self._tui_started = threading.Event()
        self._conditions = conditions
        self._handlers = list[_Wrapped]()

    def attach(self) -> None:
        """Wrap each console handler so that starting the Textual TUI waits for its writes."""
        for handler in logging.getLogger().handlers:
            if not isinstance(handler, logging.StreamHandler):
                continue
            stream_handler = cast("logging.StreamHandler[TextIO]", handler)
            # Through process_stream: a collecting call on another thread has a collector in its
            # place.
            if _own_emit.process_stream(stream_handler) not in (sys.stderr, sys.stdout):
                continue
            original_handle = stream_handler.handle
            hold = _HoldWhileTuiRuns(
                self._tui_started,
                own_handle=_own_emit.is_own_handle(stream_handler, original_handle),
            )
            wrapper = functools.partial(hold.handle_with, stream_handler, original_handle)

            stream_handler.addFilter(hold)
            # _own_emit.handle_record, Pivot's Handler.handle hook, has the hold mark printed
            # each warning that its filter passed and that the handler then wrote.
            _own_emit.listen_for_writes(stream_handler, hold.mark_printed)
            # Registered before it is put in place, so that a route call that finds the wrapper
            # reads through it to the handle it saved.
            _own_emit.register_deferral_wrapper(stream_handler, wrapper, original_handle)
            stream_handler.handle = wrapper  # atomic wrapper
            self._handlers.append((stream_handler, hold, original_handle, wrapper))

    def start_holding(self) -> None:
        """Let Textual take the terminal once every write that passed before it has finished.

        First, under every deferral lock (_hold_every_deferral_lock), so that no passing native
        write or flush, which logging's own handle makes under its deferral lock (handle_with),
        is running: set "TUI started" and note a cutoff under the count's lock, then let every
        lock go. Takeover takes no handler lock. Then, holding no lock, wait until no own-handle
        or collecting call of these handlers that started before the cutoff still runs; a
        collecting call's final write and flush take no deferral lock, so this wait is what
        covers them. A later call sees "TUI started" in its filter and holds its record, so it
        cannot keep takeover waiting, and an older call that waits on a newer one cannot
        deadlock it.
        """
        handlers = [handler for handler, _, _, _ in self._handlers]
        with _hold_every_deferral_lock([hold.filter_lock for _, hold, _, _ in self._handlers]):
            cutoff = _own_emit.start_after(self._tui_started.set)
        _own_emit.wait_for_calls_before(handlers, cutoff)

    def release(self) -> None:
        """Stop held replay at its first error; restore every handler, then propagate that error."""
        conditions = self._conditions()
        failure: BaseException | None = None
        for handler, hold, original_handle, wrapper in self._handlers:
            if failure is None:
                try:
                    # The held records print with the hold released, so none is marked printed.
                    hold.release(handler, original_handle, conditions)
                except BaseException as error:
                    failure = error
            handler.removeFilter(hold)
            _own_emit.stop_listening_for_writes(handler, hold.mark_printed)
            handler.handle = original_handle  # pyright: ignore[reportAttributeAccessIssue] - restore original
            _own_emit.unregister_deferral_wrapper(handler, wrapper)
        if failure is not None:
            raise failure


@contextlib.contextmanager
def defer_console_logging(
    conditions: Callable[[], Mapping[str, object]] = dict,
    *,
    hold_now: bool = True,
) -> Generator[_ConsoleDeferral]:
    """Keep console records off Textual's terminal, then print held diagnostics after exit.

    With ``hold_now=False``, records print until ``start_holding()``. ``run_tui_with_engine``
    uses that so a record printed before the TUI starts is remembered, not printed again later.
    """
    deferral = _ConsoleDeferral(conditions)
    deferral.attach()
    if hold_now:
        deferral.start_holding()
    try:
        yield deferral
    finally:
        deferral.release()


def compute_dag_levels(graph: nx.DiGraph[str]) -> dict[str, int]:
    """Compute DAG level for each stage.

    Level 0: stages with no dependencies
    Level N: stages whose dependencies are all at level < N

    Stages at the same level can run in parallel - there's no ordering between them.
    """
    import networkx as nx

    levels = dict[str, int]()
    # Process in topological order (dependencies before dependents)
    for stage in nx.dfs_postorder_nodes(graph):
        # successors = what this stage depends on (edges go consumer -> producer)
        dep_levels = [levels[dep] for dep in graph.successors(stage) if dep in levels]
        levels[stage] = max(dep_levels, default=-1) + 1
    return levels


def sort_for_display(execution_order: list[str], graph: nx.DiGraph[str]) -> list[str]:
    """Sort stages for TUI display: group matrix variants while respecting DAG structure.

    Uses DAG levels (not arbitrary execution order) so parallel-capable stages
    are treated as equals. Matrix variants are grouped at the level of their
    earliest member.
    """
    from pivot.types import parse_stage_name

    levels = compute_dag_levels(graph)

    # Compute minimum level for each base_name (group position)
    group_min_level: dict[str, int] = {}
    for name in execution_order:
        base, _ = parse_stage_name(name)
        level = levels.get(name, 0)
        if base not in group_min_level or level < group_min_level[base]:
            group_min_level[base] = level

    def display_sort_key(name: str) -> tuple[int, str, int, str]:
        base, variant = parse_stage_name(name)
        individual_level = levels.get(name, 0)
        # Sort by: group level, then base_name (to keep groups together),
        # then individual level, then variant name
        return (group_min_level[base], base, individual_level, variant)

    return sorted(execution_order, key=display_sort_key)


def ensure_stages_registered(*, all_pipelines: bool = False) -> None:
    """Ensure a Pipeline is discovered and in context.

    If no Pipeline is in context, attempts discovery and stores the result.

    Args:
        all_pipelines: If True, discover all pipelines recursively.
    """
    if cli_decorators.get_pipeline_from_context() is not None:
        return
    try:
        pipeline: PipelineLike | None = discovery.discover_pipeline(
            all_pipelines=all_pipelines,
        )
        if pipeline is not None:
            cli_decorators.store_pipeline_in_context(pipeline)
            logger.info(f"Loaded pipeline: {pipeline.name}")
    except discovery.DiscoveryError as e:
        raise click.ClickException(display.text_of(e)) from e


def validate_tui_log(
    tui_log: pathlib.Path | None,
    as_json: bool,
    tui_flag: bool,
    dry_run: bool = False,
) -> pathlib.Path | None:
    """Validate --tui-log option and resolve path if valid.

    A log inside a configured state directory that does not exist yet is the first thing
    written there, so its parent comes from the common creator, which makes that directory
    with its ignore file.
    """
    if not tui_log:
        return None
    if as_json:
        raise click.ClickException("--tui-log cannot be used with --jsonl/--json")
    if not tui_flag:
        raise click.ClickException("--tui-log requires --tui")
    if dry_run:
        raise click.ClickException("--tui-log cannot be used with --dry-run")
    # Validate path upfront (fail fast)
    resolved = tui_log.expanduser().resolve()
    try:
        config.make_dirs(resolved.parent)
        resolved.touch()  # Verify writable
    except OSError as e:
        raise click.ClickException(f"Cannot write to {resolved}: {e}") from e
    return resolved


def validate_show_output(show_output: bool, tui_flag: bool, as_json: bool, quiet: bool) -> None:
    """Validate --show-output mutual exclusions."""
    if show_output and tui_flag:
        raise click.ClickException("--show-output and --tui are mutually exclusive")
    if show_output and as_json:
        raise click.ClickException("--show-output and --jsonl/--json are mutually exclusive")
    if show_output and quiet:
        raise click.ClickException("--show-output and --quiet are mutually exclusive")


def validate_display_mode(tui_flag: bool, as_json: bool) -> None:
    """Validate --tui and --jsonl are mutually exclusive."""
    if tui_flag and as_json:
        raise click.ClickException("--tui and --jsonl are mutually exclusive")


def resolve_on_error(fail_fast: bool, keep_going: bool, *, explain: bool = False) -> OnError:
    """The run's ``OnError`` of --fail-fast and --keep-going: keep-going with --keep-going alone,
    else fail-fast (the default). The pair is a usage error (exit 2), except with
    ``explain`` (``pivot repro --explain``), which takes it as the run that fails fast."""
    if fail_fast and keep_going and not explain:
        raise click.UsageError("--fail-fast and --keep-going are mutually exclusive")
    return OnError.KEEP_GOING if keep_going and not fail_fast else OnError.FAIL


class PlannedRun(NamedTuple):
    """What a ``repro`` or ``run`` command runs after its ``before_run`` hook (``planned_run``)."""

    targets: list[str] | None
    refused: dict[str, str]
    hook_planned: bool


def planned_run(
    stages_list: list[str] | None,
    *,
    force: bool,
    single_stage: bool,
    refused_dependencies: Callable[[list[str], Collection[str]], list[str]] | None = None,
) -> PlannedRun:
    """The targets a ``repro`` (``single_stage`` False) or ``run`` starts its run with, each
    target an embedder's ``before_run`` hook refused (``pivot.api.Hooks``), with why, printed on
    stderr, and whether a hook planned the run. With no hook, ``stages_list`` runs and nothing
    is refused.

    A plan that would still run a refused target is refused itself (``click.ClickException``):
    a target both kept and refused, refusals beside ``targets=None`` (the whole pipeline), a
    ``run`` plan with no target list, a target the request did not name, and, for ``repro``,
    a refused target that a kept target depends on (``refused_dependencies``)."""
    current = hooks.current()
    if "before_run" not in current:
        return PlannedRun(stages_list, {}, hook_planned=False)
    request_targets = None if stages_list is None else list(stages_list)
    plan = current["before_run"](
        hooks.RunRequest(targets=request_targets, force=force, single_stage=single_stage)
    )
    # A hook may give any sequence; the commands read an empty list as "run nothing"
    targets = None if plan["targets"] is None else list(plan["targets"])
    refused = dict(plan["refused"])
    if targets is None and (single_stage or refused):
        raise click.ClickException(
            "The before_run hook's plan names no targets"
            + (" for 'pivot run'" if single_stage else f" beside refusing {sorted(refused)}")
        )
    if targets is not None:
        if both := sorted(set(targets) & set(refused)):
            raise click.ClickException(f"The before_run hook both kept and refused {both}")
        if stages_list is not None and (added := sorted(set(targets) - set(stages_list))):
            raise click.ClickException(f"The before_run hook added targets {added}")
        if (
            refused
            and targets
            and refused_dependencies is not None
            and (needed := refused_dependencies(targets, refused))
        ):
            raise click.ClickException(
                f"The before_run hook refused {needed}, which a target it kept depends on"
            )
    for target, reason in refused.items():
        click.echo(display.safe_line(f"{target}: refused: {reason}"), err=True)
    return PlannedRun(targets, refused, hook_planned=True)


def emit_refused(refused: Mapping[str, str]) -> None:
    """A failed ``stage_complete`` JSONL event for each target the ``before_run`` hook refused."""
    now = datetime.datetime.now(datetime.UTC).isoformat()
    for target, reason in refused.items():
        cli_helpers.emit_jsonl(
            StageCompleteEvent(
                type=RunEventType.STAGE_COMPLETE,
                stage=target,
                status=StageStatus.FAILED,
                reason=display.redact_url_credentials(reason),
                duration_ms=0.0,
                timestamp=now,
            )
        )


def refused_results(refused: Mapping[str, str]) -> dict[str, ExecutionSummary]:
    """Each refused target as a failed result, which the run's summary counts and which makes
    the command exit 1."""
    return {
        target: executor_core.ExecutionSummary(
            status=StageStatus.FAILED, reason=reason, input_hash=None
        )
        for target, reason in refused.items()
    }


class DryRunJsonStageOutput(TypedDict):
    """JSON output for a single stage in dry-run mode. ``source`` (under ``--remote-run-cache``
    alone) says where a stage that would skip is resolved from (``StageExplanation.source``).
    ``unknown``, ``uncounted`` and ``excused``: as ``StageExplanation``'s.
    ``waits_on``: for a mapped stage the run blocks behind one it fails, the stages it waits on,
    as ``stage_decisions`` names them."""

    would_run: bool
    reason: str
    outcome: NotRequired[DecisionOutcome]
    run_key: NotRequired[str | None]
    waits_on: NotRequired[list[str]]
    unknown: NotRequired[list[str]]
    uncounted: NotRequired[list[str]]
    excused: NotRequired[list[str]]
    source: NotRequired[RunCacheSource]


class DryRunJsonOutput(TypedDict):
    """JSON output for pivot run --dry-run --json. ``would_remove`` maps each instance no plan
    holds that the run removes, whose key left its producer's listing or which a stage keeps from
    when it was mapped, as the walk decides each removal (``status.removed_instances``), to why;
    absent when the run would remove none."""

    stages: dict[str, DryRunJsonStageOutput]
    would_remove: NotRequired[dict[str, str]]


def output_dry_run(
    explanations: list[StageExplanation],
    rows: Sequence[ExplainRow],
    removals: Mapping[str, str],
    *,
    as_json: bool,
) -> None:
    """Render run and repro predictions as one JSON document or plain text. A stage's word in
    the text, like its ``outcome`` in the JSON, follows its decision's outcome, with its reason in
    parentheses: a stage whose step failed keeps its outcome, with the error as its reason. Only
    ``would_run`` follows ``will_run``, whether the run does not take the stage as current."""
    from pivot.cli import status as status_cli

    if not (explanations or rows or removals):
        if as_json:
            click.echo(display.to_json(DryRunJsonOutput(stages={})))
        else:
            click.echo("No stages to run")
        return
    if as_json:
        stages = dict[str, DryRunJsonStageOutput]()
        for explanation in explanations:
            stage = DryRunJsonStageOutput(
                would_run=explanation["will_run"],
                reason=display.redact_url_credentials(explanation["reason"]),
            )
            if "outcome" in explanation:
                stage["outcome"] = explanation["outcome"]
            if "run_key" in explanation:
                stage["run_key"] = explanation["run_key"]
            if "unknown" in explanation:
                stage["unknown"] = explanation["unknown"]
            if "uncounted" in explanation:
                stage["uncounted"] = explanation["uncounted"]
            if "excused" in explanation:
                stage["excused"] = explanation["excused"]
            if "source" in explanation:
                stage["source"] = explanation["source"]
            stages[explanation["stage_name"]] = stage
        for row in rows:
            stage = DryRunJsonStageOutput(
                would_run=status_cli.DRY_RUN_SHOWN[row.kind].would_run,
                reason=display.redact_url_credentials(row.reason),
            )
            if row.outcome is not None:
                stage["outcome"] = row.outcome
                stage["run_key"] = None
            if row.waits_on:
                stage["waits_on"] = list(row.waits_on)
            stages[row.name] = stage
        output = DryRunJsonOutput(stages=stages)
        if removals:
            output["would_remove"] = dict(removals)
        click.echo(display.to_json(output, indent=2))
        return
    click.echo("Would run:")
    words: dict[DecisionOutcome, str] = {
        "skip": "would skip",
        "restore": "would restore",
        "run_cache": "would restore",
        "run": "would run",
        "cannot_run": "would fail",
        "waits": "would wait",
    }
    for explanation in explanations:
        shown = (
            words[explanation["outcome"]]
            if "outcome" in explanation
            else "would run"
            if explanation["will_run"]
            else "would skip"
        )
        name = display.escape_control(explanation["stage_name"])
        reason = display.terminal_message(explanation["reason"])
        click.echo(f"  {name}: {shown} ({reason})")
    for row in rows:
        reason = display.terminal_message(row.reason)
        name = display.escape_control(row.name)
        click.echo(f"  {name}: {status_cli.DRY_RUN_SHOWN[row.kind].words} ({reason})")
    for line in display.noted_lines(exp["excused"] for exp in explanations if "excused" in exp):
        click.echo(line)
    if removals:
        click.echo("Would remove:")
        for name, reason in removals.items():
            click.echo(f"  {display.escape_control(name)}: {display.terminal_message(reason)}")


def output_prediction(explained: Explained, *, explain: bool, as_json: bool, quiet: bool) -> None:
    """Show what ``pivot run`` or ``pivot repro`` would do (``explained``). With ``explain``
    (``--explain``), each stage's explanation, then each row, then a row for each orphaned
    instance the run would remove. Else the dry run (``output_dry_run``), its JSON document under
    ``as_json``, else its text, which ``quiet`` silences: each stage with what the run would do,
    each row with its kind's words (``status_cli.DRY_RUN_SHOWN``), and each orphaned instance the
    run would remove, with why (``orphans.orphan_reason``); nothing is removed.

    Raises:
        TargetsLeftOutError: In leave-out mode, after the output, naming each target the run
            would leave out, as the run does; under ``quiet`` too.
    """
    from pivot import status as status_mod
    from pivot.cli import console
    from pivot.cli import status as status_cli

    pipeline = cli_helpers.get_pipeline()
    if explain:
        status_cli.output_explain_text(
            explained.explanations,
            rows=[
                *explained.rows,
                *(
                    console.ExplainRow(status_cli.ORPHANED_ROW, row["name"], row["reason"])
                    for row in status_mod.orphaned_status(pipeline, explained.orphans)
                ),
            ],
            will_run=sum(1 for exp in explained.explanations if exp["will_run"]),
        )
    elif not quiet or as_json:
        removals = {
            instance: orphans.orphan_reason(pipeline, stage)
            for instance, stage in explained.orphans.items()
        }
        output_dry_run(explained.explanations, explained.rows, removals, as_json=as_json)
    if explained.left_out_targets:
        raise exceptions.TargetsLeftOutError(explained.left_out_targets)


# ---------------------------------------------------------------------------
# Shared utilities for run.py and repro.py
# ---------------------------------------------------------------------------


class JsonlSink:
    """Async sink that calls a callback for each stage event.

    Converts internal engine events to the documented JSONL schema (pivot/types.py).
    """

    _callback: Callable[[dict[str, object]], None]

    def __init__(self, callback: Callable[[dict[str, object]], None]) -> None:
        self._callback = callback

    async def handle(self, event: OutputEvent) -> None:
        """Convert stage events to JSONL records.

        Note: Engine uses "stage_started"/"stage_completed" internally, but
        JSONL schema (pivot/types.py) uses "stage_start"/"stage_complete".
        We convert to match the documented public API.
        """
        match event["type"]:
            case "stage_started":
                # Convert to documented JSONL schema type
                self._callback(
                    {
                        "type": "stage_start",  # Matches RunEventType.STAGE_START
                        "stage": event["stage"],
                        "index": event["index"],
                        "total": event["total"],
                    }
                )
            case "stage_completed":
                record: dict[str, object] = {
                    "type": "stage_complete",
                    "stage": event["stage"],
                    "status": event["status"].value,
                    "reason": display.redact_url_credentials(event["reason"]),
                }
                if "outcome" in event:
                    record["outcome"] = event["outcome"]
                if "run_key" in event:
                    record["run_key"] = event["run_key"]
                if "excused" in event:
                    record["excused"] = event["excused"]
                record.update(
                    duration_ms=event["duration_ms"], index=event["index"], total=event["total"]
                )
                self._callback(record)
            case "pipeline_reloaded":
                # All fields are JSON-serializable (strings and lists of strings). A new record:
                # the event other sinks get keeps its error as it is
                error = event["error"]
                shown = None if error is None else display.redact_url_credentials(error)
                self._callback({**event, "error": shown})
            case "stages_expanded":
                expanded = StagesExpandedEvent(
                    type=RunEventType.STAGES_EXPANDED,
                    template=event["template"],
                    stages=event["stages"],
                )
                if "removed" in event:
                    expanded["removed"] = event["removed"]
                self._callback(dict(expanded))
            case "instances_removed":
                self._callback(
                    dict(
                        InstancesRemovedEvent(
                            type=RunEventType.INSTANCES_REMOVED,
                            stage=event["stage"],
                            removed=event["removed"],
                        )
                    )
                )
            case "engine_state_changed":
                # Convert state enum to string for JSON serialization
                self._callback(
                    {
                        "type": "engine_state_changed",
                        "state": event["state"].value,
                    }
                )
            case _:
                pass  # Ignore other event types (log_line, stage_state_changed)

    async def close(self) -> None:
        """No cleanup needed."""


def configure_result_collector(eng: engine.Engine) -> sinks.ResultCollectorSink:
    """Add ResultCollectorSink to collect execution results."""
    result_sink = sinks.ResultCollectorSink()
    eng.add_sink(result_sink)
    return result_sink


def configure_output_sink(
    eng: engine.Engine,
    *,
    quiet: bool,
    as_json: bool,
    use_console: bool,
    jsonl_callback: Callable[[dict[str, object]], None] | None,
    show_output: bool = False,
) -> None:
    """Configure output sinks based on display mode."""
    import rich.console

    # JSON sink is always added when as_json=True, regardless of quiet mode
    if as_json and jsonl_callback:
        eng.add_sink(JsonlSink(callback=jsonl_callback))
        return

    if quiet:
        return

    if use_console:
        console = rich.console.Console()
        if console.is_terminal:
            eng.add_sink(sinks.LiveConsoleSink(console=console, show_output=show_output))
        else:
            eng.add_sink(sinks.StaticConsoleSink(console=console, show_output=show_output))


def convert_results(
    stage_results: dict[str, StageCompleted],
) -> dict[str, ExecutionSummary]:
    """Convert StageCompleted events to ExecutionSummary.

    This is used to translate engine event results into the ExecutionSummary
    format expected by the CLI commands.
    """
    from pivot.executor import core as executor_core

    return {name: executor_core.completion_summary(event) for name, event in stage_results.items()}


# ---------------------------------------------------------------------------
# TUI + Engine threading helper
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class _EngineRecord:
    """What the engine thread records: the value ``engine_fn`` returned, or the exception that
    ended the engine other than a stop's cancel, raised once the TUI has exited; and whether
    ``engine_fn``'s task has ended, which ends the stop check."""

    results: list[Any] = dataclasses.field(default_factory=list[Any])
    errors: list[BaseException] = dataclasses.field(default_factory=list[BaseException])
    ended: bool = False


async def _run_engine_fn(
    engine_fn: Callable[[threading.Event], Coroutine[Any, Any, Any]],
    socket_ready: threading.Event,
    record: _EngineRecord,
) -> None:
    """Record what ``engine_fn`` returns or raises, and that it has ended."""
    try:
        record.results.append(await engine_fn(socket_ready))
    except Exception as e:
        # Kept here, so the task group wraps no exception group around it
        record.errors.append(e)
    finally:
        record.ended = True


async def _cancel_on_stop(
    stop_engine: threading.Event, record: _EngineRecord, scope: anyio.CancelScope
) -> None:
    """Cancel ``scope`` once ``stop_engine`` is set, unless ``engine_fn`` has ended first."""
    # Started after engine_fn's task, and checks it before each sleep: an engine_fn that ends
    # before this task first runs keeps no sleep waiting.
    while not record.ended:
        if stop_engine.is_set():
            scope.cancel()
            return
        await anyio.sleep(_ENGINE_STOP_CHECK_S)


def _finish_watch_tui(
    poller_stop: threading.Event,
    stop_engine: threading.Event,
    poller_thread: threading.Thread,
    watch_source: engine_sources.FilesystemSource | None,
) -> KeyboardInterrupt | None:
    """Request watch-engine cancellation and wait for the poller and owned watcher.

    Repeats both waits through any further ``KeyboardInterrupt`` so the owned native watcher
    closes before return, without joining the watch engine thread. Returns the first interrupt
    caught during cleanup, if any.
    """
    poller_stop.set()
    stop_engine.set()
    cleanup_interrupt: KeyboardInterrupt | None = None
    pending_poller: threading.Thread | None = (
        poller_thread if poller_thread.ident is not None else None
    )
    pending_source = watch_source
    while pending_poller is not None or pending_source is not None:
        try:
            if pending_poller is not None:
                pending_poller.join()
                pending_poller = None
            if pending_source is not None:
                pending_source.stop_and_wait()
                pending_source = None
        except KeyboardInterrupt as interrupt:
            if cleanup_interrupt is None:
                cleanup_interrupt = interrupt
    return cleanup_interrupt


async def _run_engine(
    engine_fn: Callable[[threading.Event], Coroutine[Any, Any, Any]],
    socket_ready: threading.Event,
    stop_engine: threading.Event,
    record: _EngineRecord,
) -> None:
    """Run ``engine_fn`` until it ends or ``stop_engine`` is set, which cancels it."""
    async with anyio.create_task_group() as tg:
        tg.start_soon(_run_engine_fn, engine_fn, socket_ready, record)
        tg.start_soon(_cancel_on_stop, stop_engine, record, tg.cancel_scope)
    if not (record.results or record.errors or tg.cancel_scope.cancelled_caught):
        # A cancel that no stop asked for ended engine_fn, which left no result
        raise RuntimeError("The engine was cancelled before its run ended")


def run_tui_with_engine(
    app: Any,
    engine_fn: Callable[[threading.Event], Coroutine[Any, Any, Any]],
    socket_path: pathlib.Path,
    *,
    result_future: concurrent.futures.Future[Any] | None = None,
    conditions: Callable[[], Mapping[str, object]] = dict,
    oneshot: bool = True,
    suppress_keyboard_interrupt: bool = False,
    watch_source: engine_sources.FilesystemSource | None = None,
) -> None:
    """Run the TUI, engine and event poller on their required three threads.

    - Main thread: Textual TUI (required for signal handlers).
    - Engine thread: its own AnyIO loop runs ``engine_fn`` and the RPC server.
    - Poller thread: its own AnyIO loop polls engine events and posts TUI updates.

    ``poller_stop`` is set when the engine finishes or the TUI exits. It stops a connected
    poller and ends retries when a one-shot engine has already removed its socket.

    In run mode (``result_future`` given), once the TUI has exited the command waits for the
    engine thread with no time limit, so no stage runs on after it returns. It stops the engine
    first only on a person's quit (``app.exit_message`` set, or ``app.quit_requested`` true), an
    exception from ``app.run()``, or a KeyboardInterrupt while it waits: the engine thread then
    cancels ``engine_fn``, and the engine stops its running stages as on Ctrl+C. After such a
    stop it raises ``KeyboardInterrupt`` (or the engine's own error, or the app's exception), so
    each command ends as it ends on Ctrl+C; after a confirmed quit it first prints
    ``exit_message`` on stderr.

    In watch mode (``result_future`` is None), every exit requests watch-engine cancellation via
    ``stop_engine``, joins the poller if it started, and waits for ``watch_source`` (if given) to
    close its native watcher through any further KeyboardInterrupt, without joining the engine
    thread. Engine errors are snapshotted before setting ``stop_engine``, so a pre-quit crash
    still fails the command while a later teardown error does not change the outcome.

    Args:
        app: PivotApp instance (connects its own client on mount)
        engine_fn: Async function that runs the engine. Receives socket_ready Event.
                   Must call ``socket_ready.set()`` after RPC socket is listening.
        socket_path: Path to Unix socket
        result_future: Run mode. Gets what ``engine_fn`` returned or raised, unless already
                       done; it is done when this function returns.
        conditions: Current engine conditions used to leave out superseded held records.
        oneshot: If True, poller stops on connection close (run mode).
                 If False, poller retries on disconnect (watch mode).
        suppress_keyboard_interrupt: If True, suppress KeyboardInterrupt around app.run().
        watch_source: Watch mode's owned filesystem source, stopped and awaited on TUI exit.
    """
    import pivot_tui.run as tui_run
    from pivot_tui.event_poller import EventPoller
    from pivot_tui.rpc_client_impl import RpcPivotClient

    cli_helpers.refuse_as_the_tui_starts(tui=True)
    executor_core.start_resource_trackers()
    socket_ready = threading.Event()
    poller_stop = threading.Event()
    # Setting stop_engine asks the engine thread to cancel engine_fn.
    stop_engine = threading.Event()
    engine_record = _EngineRecord()

    def engine_thread_target() -> None:
        """Run the async Engine in a background thread with its own event loop."""
        try:
            anyio.run(_run_engine, engine_fn, socket_ready, stop_engine, engine_record)
        except BaseException as e:
            engine_record.errors.append(e)
        finally:
            if result_future is not None and not result_future.done():
                if engine_record.errors:
                    result_future.set_exception(engine_record.errors[0])
                elif engine_record.results:
                    result_future.set_result(engine_record.results[0])
            socket_ready.set()  # Unblock main thread even on failure
            poller_stop.set()
            error = engine_record.errors[0] if engine_record.errors else None
            error_text = None if error is None else f"{type(error).__name__}: {error}"
            # Signal TUI to exit when engine completes (success or failure)
            with contextlib.suppress(Exception):
                app.post_message(tui_run.TuiShutdown(error=error_text))

    async def wait_for_poller_stop(timeout: float) -> bool:
        """Wait up to ``timeout`` seconds for the stop signal; True once it is set."""
        with anyio.move_on_after(timeout):
            while not poller_stop.is_set():
                await anyio.sleep(_POLLER_STOP_CHECK_S)
        return poller_stop.is_set()

    async def stop_poller_on_signal(poller: EventPoller) -> None:
        while not poller_stop.is_set():
            await anyio.sleep(_POLLER_STOP_CHECK_S)
        poller.stop()

    def poller_thread_target() -> None:
        async def poller_main() -> None:
            poller_client = RpcPivotClient()
            for _attempt in range(_POLLER_CONNECT_ATTEMPTS):
                try:
                    await poller_client.connect(socket_path)
                    break
                except OSError:
                    if await wait_for_poller_stop(_POLLER_CONNECT_RETRY_S):
                        # A one-shot engine can finish and remove its socket first.
                        logger.debug("Engine finished before the event poller connected")
                        return
            else:
                logger.error("Poller failed to connect after %d attempts", _POLLER_CONNECT_ATTEMPTS)
                return
            poller = EventPoller(
                poller_client,
                lambda msg: app.post_message(tui_run.TuiUpdate(msg)),
                oneshot=oneshot,
            )
            app.set_event_poller(poller)
            try:
                async with anyio.create_task_group() as tg:
                    tg.start_soon(stop_poller_on_signal, poller)
                    await poller.run()
                    tg.cancel_scope.cancel()
            finally:
                with contextlib.suppress(Exception):
                    await poller_client.disconnect()

        try:
            anyio.run(poller_main)
        except Exception:
            logger.debug("Event poller stopped", exc_info=True)

    # The engine thread runs in this context, so the state-directory warnings it reports belong
    # to this invocation (and stay silent under --quiet), as on the main thread.
    engine_thread = threading.Thread(
        target=contextvars.copy_context().run, args=(engine_thread_target,), daemon=True
    )
    # A ContextVar does not cross into a new thread, so this one runs with no invocation
    # record: it only polls events. A thread added here that reads project state copies the
    # context as the engine thread above does.
    poller_thread = threading.Thread(
        target=poller_thread_target, name=POLLER_THREAD_NAME, daemon=True
    )
    # In run mode, the exception app.run() raised: raised again once the engine has stopped.
    app_error: BaseException | None = None
    # Console handlers print as usual until the TUI starts and remember what they printed, so a
    # warning the engine logs both before the TUI starts and while it runs reaches the terminal
    # once. A "Pipeline invalid" record held while the TUI ran prints only if ``conditions``
    # still reports that error when it exits.
    try:
        with defer_console_logging(conditions, hold_now=False) as console_logging:
            engine_thread.start()
            if not socket_ready.wait(timeout=10.0):
                logger.warning("Engine socket not ready after 10s, poller will retry connect")
            poller_thread.start()

            # Run TUI in main thread (required for signal handlers). This waits for every console
            # write that passed the filter before Textual redirects stderr.
            console_logging.start_holding()
            try:
                if suppress_keyboard_interrupt:
                    with contextlib.suppress(KeyboardInterrupt):
                        app.run()
                else:
                    app.run()
            except BaseException as e:
                if result_future is None:
                    raise
                app_error = e
            finally:
                poller_stop.set()
    except BaseException:
        if result_future is None:
            _finish_watch_tui(poller_stop, stop_engine, poller_thread, watch_source)
        raise

    if result_future is None:
        # Watch mode: snapshot pre-quit errors before requesting cancellation, then wait only for
        # the poller and owned watcher; unrelated engine work ends with the process.
        pre_quit_errors = list(engine_record.errors)
        cleanup_interrupt = _finish_watch_tui(poller_stop, stop_engine, poller_thread, watch_source)
        if cleanup_interrupt is not None:
            raise cleanup_interrupt
        if pre_quit_errors:
            raise pre_quit_errors[0]
    else:
        # Only a person's quit stops the run: a confirmed quit prompt sets exit_message, and the
        # TUI sets quit_requested as it exits on a quit. A TUI that ended on TuiShutdown, crashed
        # or ended on its own, or a pivot-tui without quit_requested, leaves the run to end.
        exit_message: str | None = getattr(app, "exit_message", None)
        quit_requested = exit_message is not None or bool(getattr(app, "quit_requested", False))
        if quit_requested or app_error is not None:
            stop_engine.set()
        try:
            poller_thread.join()
            engine_thread.join()
        except KeyboardInterrupt:
            # Ctrl+C while the command waits (poller_stop is set already): stop the engine and
            # wait for both threads through each further Ctrl+C, so the engine stops its stages
            # before the command ends as it ends on Ctrl+C.
            stop_engine.set()
            for thread in (poller_thread, engine_thread):
                while thread.is_alive():
                    with contextlib.suppress(KeyboardInterrupt):
                        thread.join()
            if exit_message is not None:
                click.echo(display.safe_line(exit_message), err=True)
            raise
        if app_error is not None:
            raise app_error
        if exit_message is not None:
            click.echo(display.safe_line(exit_message), err=True)
        # A quit ends as Ctrl+C does, after a confirmed prompt whether or not the run ended first,
        # else when the quit's cancel stopped the run; the engine's error, raised below, wins
        stopped_by_quit = exit_message is not None or (quit_requested and not engine_record.results)
        if stopped_by_quit and not engine_record.errors:
            raise KeyboardInterrupt
        # A crashed engine fails the command with its own error, not the TUI's return code.
        if engine_record.errors:
            raise engine_record.errors[0]

    # Textual sets a non-zero return code when the app exits on an unhandled exception;
    # surface it so callers (scripts, agents) can tell the TUI died.
    return_code = app.return_code
    if return_code:
        raise SystemExit(return_code)
