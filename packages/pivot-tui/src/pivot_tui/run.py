from __future__ import annotations

import asyncio
import atexit
import collections
import contextlib
import json
import logging
import os
import pathlib
import threading
import time
from typing import (
    IO,
    TYPE_CHECKING,
    ClassVar,
    Literal,
    Protocol,
    cast,
    override,
)

import anyio
import anyio.lowlevel
import textual  # for textual.work decorator
import textual.app
import textual.binding
import textual.containers
import textual.css.query
import textual.dom
import textual.events
import textual.message
import textual.timer
import textual.widget
import textual.widgets
import textual.worker

from pivot import display
from pivot.types import (
    StageStatus,
    TuiLogMessage,
    TuiMessageType,
    TuiReloadMessage,
    TuiStatusMessage,
    TuiWatchMessage,
    WatchStatus,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable

    from pivot_tui.client import PivotClient
    from pivot_tui.event_poller import EventPoller
from pivot_tui.diff_panels import InputDiffPanel, OutputDiffPanel
from pivot_tui.screens import (
    ConfirmKillWorkersScreen,
    HelpScreen,
    HistoryListScreen,
)
from pivot_tui.stats import DebugStats, MessageStatsTracker, get_memory_mb
from pivot_tui.types import (
    ExecutionHistoryEntry,
    LogEntry,
    PendingHistoryState,
    StageInfo,
    TuiExpandedMessage,
    TuiMessage,
)
from pivot_tui.widgets import (
    DebugPanel,
    FooterContext,
    PivotFooter,
    StageListPanel,
    StageLogPanel,
    TabbedDetailPanel,
)
from pivot_tui.widgets import status as status_utils

__all__ = [
    "MessagePoster",
    "PivotApp",
    "TuiShutdown",
    "TuiUpdate",
    "format_reload_summary",
]


def format_reload_summary(
    stages_added: list[str],
    stages_removed: list[str],
    stages_modified: list[str],
) -> str | None:
    """Format a summary message for pipeline reload changes.

    Returns None if there are no changes to report.
    """
    parts = list[str]()

    if stages_added:
        parts.append(f"{len(stages_added)} added")
    if stages_removed:
        parts.append(f"{len(stages_removed)} removed")
    if stages_modified:
        parts.append(f"{len(stages_modified)} modified")

    if not parts:
        return None

    return f"Reloaded: {', '.join(parts)}"


class MessagePoster(Protocol):
    """Protocol for posting messages to a Textual app.

    Textual's post_message() is thread-safe and can be called from any thread.
    See: https://textual.textualize.io/guide/workers/#posting-messages
    """

    def post_message(self, message: textual.message.Message) -> bool:
        """Post a message to the app's message queue."""
        ...


class TuiUpdate(textual.message.Message):
    """Custom message for executor updates."""

    msg: TuiMessage

    def __init__(self, msg: TuiMessage) -> None:
        self.msg = msg
        super().__init__()


class TuiShutdown(textual.message.Message):
    """Message sent when the engine thread finishes.

    Used by both run mode and watch mode. ``error`` describes the exception that ended the
    engine, or is None when it finished normally.
    """

    error: str | None

    def __init__(self, error: str | None = None) -> None:
        self.error = error
        super().__init__()


_TUI_BINDINGS: list[textual.binding.BindingType] = [
    textual.binding.Binding("q", "quit", "Quit"),
    textual.binding.Binding("c", "commit", "Commit"),
    textual.binding.Binding("?", "show_help", "Help"),
    textual.binding.Binding("escape", "escape_action", "Cancel/Close", show=False),
    textual.binding.Binding("enter", "toggle_group", "Toggle Group", show=False),
    # Stage navigation (always navigates stage list)
    textual.binding.Binding("j", "nav_down", "Down"),
    textual.binding.Binding("k", "nav_up", "Up"),
    textual.binding.Binding("down", "nav_down", "Down", show=False),
    textual.binding.Binding("up", "nav_up", "Up", show=False),
    # Tab navigation
    textual.binding.Binding("tab", "next_tab", "Next Tab"),
    textual.binding.Binding("h", "prev_tab", "Prev Tab", show=False),
    textual.binding.Binding("l", "next_tab", "Next Tab", show=False),
    textual.binding.Binding("left", "prev_tab", "Prev Tab", show=False),
    textual.binding.Binding("right", "next_tab", "Next Tab", show=False),
    # Detail content scrolling
    textual.binding.Binding("ctrl+j", "scroll_detail_down", "Scroll Down", show=False),
    textual.binding.Binding("ctrl+k", "scroll_detail_up", "Scroll Up", show=False),
    # Changed-item navigation
    textual.binding.Binding("n", "next_changed", "Next Change", show=False),
    textual.binding.Binding("N", "prev_changed", "Prev Change", show=False),
    # Group collapse/expand
    textual.binding.Binding("-", "collapse_all_groups", "Collapse All", show=False),
    textual.binding.Binding("=", "expand_all_groups", "Expand All", show=False),
    # Stage filtering
    textual.binding.Binding("/", "focus_filter", "Filter", show=False),
    # Log search (Logs tab only)
    textual.binding.Binding("ctrl+f", "log_search", "Search Logs", show=False),
    # History navigation (works in all tabs, watch mode only)
    textual.binding.Binding("[", "history_older", "Older", show=False),
    textual.binding.Binding("]", "history_newer", "Newer", show=False),
    textual.binding.Binding("G", "history_live", "Live View", show=False),
    textual.binding.Binding("H", "show_history_list", "History", show=False),
    # Tab mnemonic keys (shift+letter)
    textual.binding.Binding("L", "goto_tab_logs", "Logs Tab", show=False),
    textual.binding.Binding("I", "goto_tab_input", "Input Tab", show=False),
    textual.binding.Binding("O", "goto_tab_output", "Output Tab", show=False),
    # Debug panel toggle
    textual.binding.Binding("~", "toggle_debug", "Debug"),
    # Keep-going toggle (watch mode only)
    textual.binding.Binding("g", "toggle_keep_going", "Keep-going"),
    # Force re-run (watch mode only)
    textual.binding.Binding("r", "force_rerun_stage", "Force Re-run", show=False),
    textual.binding.Binding("R", "force_rerun_all", "Force All", show=False),
]

_logger = logging.getLogger(__name__)

# Shown when an RPC reply times out in the client (the engine is busy or gone)
_NO_REPLY = "Engine did not answer in time"
# Shown when the engine closed the RPC connection (for example after a server-side error)
_CONNECTION_LOST = "Engine closed the connection"
_CONNECTION_ERRORS = (anyio.EndOfStream, anyio.BrokenResourceError, anyio.ClosedResourceError)

# The engine's error modes, as the client sends them in set_on_error
type _OnErrorMode = Literal["fail", "keep_going"]

# Minimum terminal size for proper display
_MIN_TERMINAL_WIDTH = 80
_MIN_TERMINAL_HEIGHT = 24

# Constants for commit lock acquisition
_COMMIT_LOCK_POLL_INTERVAL = 5.0  # seconds between lock attempts
_COMMIT_LOCK_TIMEOUT = 60.0  # total seconds before giving up

_QUIT_END_S = 1.5
_QUIT_CANCEL_REPLY_S = 1.0


async def _rpc_failure(call: Awaitable[bool]) -> str | None:
    """Await ``call``, a request whose reply says whether the engine accepted it. Return None
    when it did, else why not: ``"no reply"`` (the reply timed out), ``"connection lost"``, the
    engine's error message, or ``"the engine did not accept it"``."""
    from pivot_tui.rpc_client_impl import RpcError

    try:
        accepted = await call
    except TimeoutError:
        return "no reply"
    except _CONNECTION_ERRORS:
        return "connection lost"
    except RpcError as exc:
        return exc.message
    return None if accepted else "the engine did not accept it"


async def _wait_rpc_worker(worker: textual.worker.Worker[object]) -> None:
    """Wait without propagating a timeout's cancellation into the worker's own task."""
    with contextlib.suppress(textual.worker.WorkerError):
        _ = await worker.wait()


def _read_cancel_reply(task: asyncio.Task[str | None]) -> None:
    """Observe a cancel request that outlived the quit budget."""
    if not task.cancelled():
        _ = task.result()


class _PivotHeader(textual.widgets.Header):
    """Discard deferred title rendering only after the app stops."""

    @override
    def _on_mount(self, _: textual.events.Mount) -> None:
        # Match Textual Header._on_mount's parameter name; prevent duplicate base registration.
        event = _
        event.prevent_default()
        app = cast("textual.app.App[object]", self.app)
        self.watch(app, "title", self._update_title)
        self.watch(app, "sub_title", self._update_title)
        self.watch(self.screen, "title", self._update_title)
        self.watch(self.screen, "sub_title", self._update_title)
        textual.widget.Widget._on_mount(self, event)

    async def _update_title(self) -> None:
        app = cast("textual.app.App[object]", self.app)
        if not app.is_running:
            return
        with contextlib.suppress(textual.dom.NoScreen):
            self.query_one("HeaderTitle", textual.widgets.Static).update(self.format_title())


class PivotApp(textual.app.App[None]):
    """Unified TUI application for both run and watch modes."""

    CSS_PATH: ClassVar[str | pathlib.PurePath | list[str | pathlib.PurePath] | None] = (
        pathlib.Path(__file__).parent / "styles" / "pivot.tcss"
    )
    BINDINGS: ClassVar[list[textual.binding.BindingType]] = _TUI_BINDINGS
    _TAB_IDS: ClassVar[tuple[str, str, str]] = ("tab-logs", "tab-input", "tab-output")

    # Instance attributes (annotated for type checking since class is not @final)
    _client: PivotClient | None
    _socket_path: pathlib.Path | None
    _stages: dict[str, StageInfo]
    _stage_order: list[str]
    _pending_history: dict[str, PendingHistoryState]

    def __init__(
        self,
        stage_names: list[str] | None = None,
        tui_log: pathlib.Path | None = None,
        *,
        watch_mode: bool = False,
        no_commit: bool = False,
        serve: bool = False,
        socket_path: pathlib.Path | None = None,
        client: PivotClient | None = None,
    ) -> None:
        """Initialize TUI app.

        TUI is a pure display client. Engine is always managed externally by CLI.
        TUI waits for TuiShutdown message to exit (run mode) or user quit (watch mode).
        If socket_path is provided and client is None, the app connects on mount.
        """
        super().__init__()

        self._watch_mode: bool = watch_mode

        # Core state
        self._stages = dict[str, StageInfo]()
        self._stage_order = list[str]()
        self._selected_idx: int = 0
        self._selected_stage_name: str | None = None
        self._shutdown_event: threading.Event = threading.Event()
        self._log_file: IO[str] | None = None

        # Debug panel stats tracking
        self._message_stats: MessageStatsTracker = MessageStatsTracker("tui_messages")
        self._start_time: float = 0.0
        self._debug_timer: textual.timer.Timer | None = None
        self._stats_log_timer: textual.timer.Timer | None = None

        # Run mode state
        self._exit_message: str | None = None
        self._quit_requested: bool = False

        # Watch mode state
        self._no_commit: bool = no_commit
        self._commit_in_progress: bool = False
        self._cancel_commit: bool = False
        self._viewing_history_index: int | None = None
        self._pending_history = dict[str, PendingHistoryState]()
        self._current_run_id: str | None = None
        self._serve: bool = serve
        self._quitting: bool = False
        self._quit_committed: bool = False
        self._kept_shutdown: TuiShutdown | None = None
        self._quit_lock: threading.Lock = threading.Lock()
        self._client = client
        self._socket_path = socket_path
        self._event_poller: EventPoller | None = None
        self._log_file_lock: threading.Lock = threading.Lock()
        # Why the watched pipeline is invalid, shown until a reload loads a good pipeline
        self._pipeline_error: str | None = None
        # The keep-going toggle. The TUI cannot learn the mode the command line set, so it
        # starts at fail. `_accepted_on_error` is the mode the engine last accepted;
        # `_sent_on_error` is the mode of the newest set_on_error still waiting for its reply
        # (None when none waits), and `_on_error_waiting` counts the requests that wait.
        self._accepted_on_error: _OnErrorMode = "fail"
        self._sent_on_error: _OnErrorMode | None = None
        self._on_error_waiting: int = 0

        # Open log file if configured
        if tui_log:
            log_file = open(tui_log, "w", encoding="utf-8", buffering=1)  # noqa: SIM115
            # set_inheritable failure is non-fatal, just means child processes
            # might inherit the fd (harmless for a log file)
            with contextlib.suppress(OSError):
                os.set_inheritable(log_file.fileno(), False)
            self._log_file = log_file
            atexit.register(self._close_log_file)

        # Initialize stages
        if stage_names:
            for i, name in enumerate(stage_names, 1):
                info = StageInfo(name, i, len(stage_names))
                self._stages[name] = info
                self._stage_order.append(name)
            self._select_stage(0)

    @property
    def selected_stage_name(self) -> str | None:
        """Return name of currently selected stage, or None if no stages."""
        return self._selected_stage_name

    @property
    def exit_message(self) -> str | None:
        """Return the message to print after the TUI exits: the cancelled run's note after a
        confirmed quit, or None."""
        return self._exit_message

    @property
    def quit_requested(self) -> bool:
        """Whether the person quit the TUI in run mode: after a confirmed prompt, or on ``q``
        with no stage running. It stays False after a declined prompt, so a later end of the
        TUI does not cancel the run."""
        return self._quit_requested

    def set_event_poller(self, poller: EventPoller) -> None:
        """Set the event poller for clean shutdown.

        Called by CLI after creating the poller, so the TUI can stop it on exit.
        """
        self._event_poller = poller

    @property
    def _has_running_stages(self) -> bool:
        """Check if any stages are currently in progress."""
        return any(s.status == StageStatus.IN_PROGRESS for s in self._stages.values())

    def _close_log_file(self) -> None:
        """Close the log file if open (thread-safe)."""
        with self._log_file_lock:
            log_file = self._log_file
            self._log_file = None
        if log_file:
            atexit.unregister(self._close_log_file)
            log_file.close()

    def _select_stage(self, idx: int) -> None:
        """Update selection by index, keeping both index and name in sync."""
        if 0 <= idx < len(self._stage_order):
            self._selected_idx = idx
            self._selected_stage_name = self._stage_order[idx]

    def _recompute_selection_idx(self) -> None:
        """Recompute index from name after stage list changes."""
        if self._selected_stage_name and self._selected_stage_name in self._stage_order:
            self._selected_idx = self._stage_order.index(self._selected_stage_name)
        else:
            self._selected_idx = 0
            self._selected_stage_name = self._stage_order[0] if self._stage_order else None

    def _try_query_one[W: textual.widget.Widget](
        self, selector: str, widget_type: type[W]
    ) -> W | None:
        """Query for a widget, returning None if not found."""
        try:
            return self.query_one(selector, widget_type)
        except textual.css.query.NoMatches:
            return None

    def _write_to_log(self, data: str) -> None:  # pragma: no cover
        """Write a line to the log file (thread-safe)."""
        with self._log_file_lock:
            if self._log_file:
                try:
                    self._log_file.write(data)
                except OSError as e:
                    _logger.warning(f"TUI log write failed: {e}")
                    # Close the file to avoid fd leak before clearing reference
                    with contextlib.suppress(OSError):
                        self._log_file.close()
                    self._log_file = None

    @override
    def compose(self) -> textual.app.ComposeResult:  # pragma: no cover
        yield _PivotHeader()
        yield textual.widgets.Static(id="pipeline-error", markup=False)

        with textual.containers.Horizontal(id="main-split"):
            yield StageListPanel(list(self._stages.values()), id="stage-list")
            yield TabbedDetailPanel(id="detail-panel")

        yield DebugPanel(id="debug-panel")
        yield PivotFooter(id="pivot-footer")

    async def on_mount(self) -> None:  # pragma: no cover
        """Initialize TUI on mount."""
        self._start_time = time.monotonic()
        if self._client is None and self._socket_path is not None:
            from pivot_tui.rpc_client_impl import RpcPivotClient

            self._client = RpcPivotClient()
            try:
                await self._client.connect(self._socket_path)
            except Exception:
                _logger.error(
                    "Failed to connect to engine socket at %s",
                    self._socket_path,
                    exc_info=True,
                )
                self._client = None
        if self._client is not None:
            self._load_templates(self._client, add_missing=False)
        if self._log_file is not None:
            self._stats_log_timer = self.set_interval(1.0, self._write_stats_to_log)
        self.call_after_refresh(self._update_detail_panel)

        if self._watch_mode:
            prefix = self._get_keep_going_prefix()
            self.title = f"{prefix}[●] Watching for changes..."  # pyright: ignore[reportUnannotatedClassAttribute] - inherited from App
        # Run mode: TUI waits for TuiShutdown from external engine

    def on_resize(self, event: textual.events.Resize) -> None:  # pragma: no cover
        """Handle terminal resize - warn if too small."""
        if event.size.width < _MIN_TERMINAL_WIDTH or event.size.height < _MIN_TERMINAL_HEIGHT:
            msg = (
                f"Terminal too small ({event.size.width}x{event.size.height}). "
                f"Minimum: {_MIN_TERMINAL_WIDTH}x{_MIN_TERMINAL_HEIGHT}"
            )
            self.notify(msg, severity="warning", timeout=5, markup=False)

    # =========================================================================
    # Message handling
    # =========================================================================

    def on_tui_update(self, event: TuiUpdate) -> None:  # pragma: no cover
        """Handle executor/engine updates."""
        self._message_stats.record_message()
        self._write_to_log(json.dumps(event.msg, default=str) + "\n")
        msg = event.msg
        try:
            match msg["type"]:
                case TuiMessageType.LOG:
                    self._handle_log(msg)
                case TuiMessageType.STATUS:
                    self._handle_status(msg)
                case TuiMessageType.WATCH:
                    self._handle_watch(msg)
                case TuiMessageType.RELOAD:
                    self._handle_reload(msg)
                case TuiMessageType.EXPANDED:
                    self._handle_expanded(msg)
        except Exception:
            _logger.exception("Error handling TUI update for %s: %s", msg["type"], msg)

    async def on_tui_shutdown(self, event: TuiShutdown) -> None:  # pragma: no cover
        """Handle the engine finishing (both run and watch modes).

        In run mode: execution is complete; exit with a bell notification.
        In watch mode: a normal finish keeps the TUI up until the user quits; an engine
        crash exits with return code 1 so the command fails.
        """
        self._write_to_log('{"type": "shutdown"}\n')
        if self._watch_mode and event.error is None:
            return
        with self._quit_lock:
            if self._quitting:
                if not self._quit_committed:
                    self._kept_shutdown = event
                return
            self._quitting = True
            self._quit_committed = True
        await self._exit_on_shutdown(event, time.monotonic() + _QUIT_END_S)

    async def _exit_on_shutdown(
        self, event: TuiShutdown, deadline: float
    ) -> None:  # pragma: no cover
        """Finish an engine shutdown, including one kept until a quit prompt was declined."""
        if event.error is None:
            self.bell()
        if self._event_poller is not None:
            self._event_poller.stop()
        await self._end_rpc(deadline)
        self._shutdown_event.set()
        self._close_log_file()
        if event.error is None:
            self.exit()
        else:
            self.exit(return_code=1)

    def _handle_log(self, msg: TuiLogMessage) -> None:  # pragma: no cover
        """Handle log message."""
        stage = msg["stage"]
        line = msg["line"]
        is_stderr = msg["is_stderr"]
        timestamp = msg["timestamp"]

        log_entry = LogEntry(line, is_stderr, timestamp)

        # Create stage if it doesn't exist yet (logs can arrive before status)
        if stage not in self._stages:
            info = StageInfo(stage, 0, 0)  # Placeholder values, updated by status
            self._stages[stage] = info
            self._stage_order.append(stage)

        self._stages[stage].logs.append(log_entry)

        # Update stage-specific log panel if this stage is selected
        if self._selected_stage_name == stage and (
            stage_log_panel := self._try_query_one("#stage-logs", StageLogPanel)
        ):
            stage_log_panel.add_log(line, is_stderr, timestamp)

        # Watch mode: accumulate logs for history
        if self._watch_mode and stage in self._pending_history:
            self._pending_history[stage].logs.append(log_entry)

    def _handle_status(self, msg: TuiStatusMessage) -> None:  # pragma: no cover
        """Handle status update."""
        stage = msg["stage"]
        status = msg["status"]
        run_id = msg["run_id"]
        is_new_stage = stage not in self._stages

        # Watch mode: detect new pipeline run and manage history
        if self._watch_mode and run_id and run_id != self._current_run_id:
            if self._pending_history:
                _logger.debug(
                    "New run %s detected, clearing %d stale pending entries",
                    run_id,
                    len(self._pending_history),
                )
                self._pending_history.clear()
            for stage_info in self._stages.values():
                stage_info.live_input_snapshot = None
                stage_info.live_output_snapshot = None
            self._current_run_id = run_id
            self._update_detail_panel()

        if is_new_stage:
            info = StageInfo(stage, msg["index"], msg["total"])
            self._stages[stage] = info
            self._stage_order.append(stage)
        else:
            info = self._stages[stage]

        info.status = status
        info.reason = msg["reason"]
        info.elapsed = msg["elapsed"]
        # Only update index/total for dynamically discovered stages (watch mode).
        # Pre-initialized stages already have correct display indices.
        if is_new_stage:
            info.index = msg["index"]
            info.total = msg["total"]

        # Store live snapshots from engine events for diff panels and history
        if "explanation" in msg:
            info.live_input_snapshot = msg["explanation"]
        if "output_summary" in msg:
            info.live_output_snapshot = msg["output_summary"]
        if info.is_template and status == StageStatus.FAILED:
            self._show_template_failure(info)
        if info.is_template and status in (StageStatus.FAILED, StageStatus.BLOCKED):
            self._drop_template_rows(info)

        # Watch mode: history capture
        if self._watch_mode:
            if status == StageStatus.IN_PROGRESS:
                self._create_history_entry(stage, run_id)
            elif status in (
                StageStatus.RAN,
                StageStatus.COMPLETED,
                StageStatus.CACHED,
                StageStatus.BLOCKED,
                StageStatus.CANCELLED,
                StageStatus.FAILED,
            ):
                self._finalize_history_entry(stage, status, msg["reason"], msg["elapsed"], run_id)

        # Update UI: a stage the list does not show yet (a new stage, an instance whose expansion
        # was missed, a stage only its logs announced) needs the rows rebuilt.
        stage_list = self._try_query_one("#stage-list", StageListPanel)
        if stage_list is not None and not stage_list.has_stage(stage):
            self._rebuild_stage_list()
        elif stage_list is not None:
            # Pass info to sync row's StageInfo reference (fixes reference divergence)
            stage_list.update_stage(stage, self._selected_stage_name, info=info)
        if stage == self._selected_stage_name or not self._watch_mode:
            self._update_detail_panel()
        self._update_run_title()

    def _update_run_title(self) -> None:  # pragma: no cover
        """Run mode: show how many stages have finished."""
        if self._watch_mode:
            return
        completed = sum(
            1
            for s in self._stages.values()
            if s.status
            in (
                StageStatus.COMPLETED,
                StageStatus.RAN,
                StageStatus.CACHED,
                StageStatus.BLOCKED,
                StageStatus.CANCELLED,
                StageStatus.FAILED,
            )
        )
        self.title = f"pivot run ({completed}/{len(self._stages)})"

    # =========================================================================
    # Mapped stages (Pipeline.map): a template stands for its instances until it expands
    # =========================================================================

    def _handle_expanded(self, msg: TuiExpandedMessage) -> None:  # pragma: no cover
        """Add a template's instance rows under it and rebuild the list."""
        template = msg["template"]
        selected = self._selected_stage_name
        self._expand_template_rows(template, msg["stages"])
        self._show_stage_list_changes(selected)
        if self._selected_stage_name == template:
            self._update_detail_panel()
        self._update_run_title()

    def _expand_template_rows(self, template: str, instances: list[str]) -> None:
        """Record ``template``'s expansion into ``instances``, placed right after it.

        Instance names are ``<template>@<key>``, so the stage list groups them under the
        template. A later expansion (a later watch run) replaces this one: an instance it keeps
        keeps its state and history, an instance it lacks loses its row.
        """
        info = self._stages.get(template)
        if info is None:
            info = StageInfo(template, 0, 0)
            self._stages[template] = info
            self._stage_order.append(template)
        dropped = set(info.instances or ()) - set(instances)
        for name in dropped:
            _ = self._stages.pop(name, None)
            _ = self._pending_history.pop(name, None)
        info.is_template = True
        info.instances = list(instances)
        info.status = StageStatus.COMPLETED
        info.reason = ""
        moved = dropped.union(instances)
        order = [name for name in self._stage_order if name not in moved]
        position = order.index(template) + 1
        order[position:position] = instances
        self._stage_order = order
        for name in instances:
            if name not in self._stages:
                self._stages[name] = StageInfo(name, 0, 0)

    def _drop_template_rows(self, info: StageInfo) -> None:
        """A template that failed or was blocked in this run added no instance: drop the rows
        its last expansion added, so the list shows no instance this run does not have, and the
        template row reads why it has none."""
        dropped = set(info.instances or ())
        info.instances = None
        if not dropped:
            return
        for name in dropped:
            _ = self._stages.pop(name, None)
            _ = self._pending_history.pop(name, None)
        self._stage_order = [name for name in self._stage_order if name not in dropped]
        self._show_stage_list_changes(self._selected_stage_name)

    def _show_template_failure(self, info: StageInfo) -> None:  # pragma: no cover
        """Show a refused expansion's reason in the template's log, where a failed stage shows
        its own output: a template runs nothing, so the reason is all it has."""
        if not info.reason:
            return
        entry = LogEntry(info.reason, True, time.time())
        info.logs.append(entry)
        if self._selected_stage_name == info.name and (
            stage_log_panel := self._try_query_one("#stage-logs", StageLogPanel)
        ):
            stage_log_panel.add_log(entry.line, entry.is_stderr, entry.timestamp)

    @textual.work(group="rpc")
    async def _load_templates(
        self, client: PivotClient, *, add_missing: bool
    ) -> None:  # pragma: no cover
        """Ask the engine which stages are templates and how far each has expanded.

        Without the answer a template row still reads its expansion once the event arrives, so
        an engine already gone (a short run ends first) is not worth a warning.
        """
        from pivot_tui.rpc_client_impl import RpcError

        try:
            answer = await client.stages()
        except (TimeoutError, *_CONNECTION_ERRORS):
            _logger.debug("Could not ask the engine for its templates", exc_info=True)
            return
        except RpcError as exc:
            _logger.warning("Could not ask the engine for its templates: %s", exc)
            return
        self._apply_templates(answer["templates"], add_missing=add_missing)

    def _apply_templates(self, templates: dict[str, list[str]], *, add_missing: bool) -> None:
        """Mark the template rows from the engine's ``stages`` answer.

        A template the answer shows expanded gets its instance rows, unless the expansion event
        already gave it them. With ``add_missing`` (after a reload, whose list is the whole
        pipeline's) the answer is every template: a template the list lacks gets a row, and a
        template row the answer no longer names goes.
        """
        selected = self._selected_stage_name
        if add_missing:
            for name in [
                n for n, s in self._stages.items() if s.is_template and n not in templates
            ]:
                del self._stages[name]
                _ = self._pending_history.pop(name, None)
            self._stage_order = [name for name in self._stage_order if name in self._stages]
        for name, instances in templates.items():
            info = self._stages.get(name)
            if info is None:
                if not add_missing:
                    continue  # not one of this run's stages
                info = StageInfo(name, 0, 0)
                self._stages[name] = info
                self._stage_order.append(name)
            if not info.is_template:
                info.is_template = True
                if info.status == StageStatus.FAILED:
                    self._show_template_failure(info)
            if instances and info.instances is None:
                self._expand_template_rows(name, instances)
        self._show_stage_list_changes(selected)
        self._update_run_title()

    def _show_stage_list_changes(self, selected: str | None) -> None:  # pragma: no cover
        """Number the stages by their place in the list and rebuild its rows; refresh the detail
        panel if the selection had to move off ``selected``."""
        total = len(self._stage_order)
        for index, name in enumerate(self._stage_order, 1):
            self._stages[name].index = index
            self._stages[name].total = total
        self._recompute_selection_idx()
        self._rebuild_stage_list()
        if self._selected_stage_name != selected:
            self._update_detail_panel()

    def _handle_watch(self, msg: TuiWatchMessage) -> None:  # pragma: no cover
        """Handle watch status update (watch mode only)."""
        if not self._watch_mode:
            return
        prefix = self._get_keep_going_prefix()
        match msg["status"]:
            case WatchStatus.WAITING:
                if self._pipeline_error is None:
                    self.title = f"{prefix}[●] Watching for changes..."
            case WatchStatus.RESTARTING:
                self.title = f"{prefix}[↻] Reloading code..."
            case WatchStatus.DETECTING:
                self.title = f"{prefix}[▶] {display.escape_control(msg['message'])}"
            case WatchStatus.ERROR:
                self.title = f"{prefix}[!] {display.escape_control(msg['message'])}"

    def _show_pipeline_error(self) -> None:
        """Show why the pipeline is invalid under the header, or hide the line once it is fixed."""
        line = self.query_one("#pipeline-error", textual.widgets.Static)
        prefix = self._get_keep_going_prefix()
        if self._pipeline_error is None:
            line.display = False
            self.title = f"{prefix}[●] Watching for changes..."
        else:
            error = display.safe_message(self._pipeline_error)
            line.update(f"Pipeline invalid - waiting for fix\n{error}")
            line.display = True
            self.title = f"{prefix}[!] Pipeline invalid - waiting for fix"

    def _handle_reload(self, msg: TuiReloadMessage) -> None:  # pragma: no cover
        """Handle registry reload (watch mode only)."""
        if not self._watch_mode:
            return

        self._pipeline_error = msg["error"]
        self._show_pipeline_error()
        if msg["error"] is not None:
            # The engine kept the pipeline it had; the stage list is unchanged.
            return

        new_stages = msg["stages"]
        # A reload's list holds no template: keep the template rows, each before the first
        # instance the list holds, and ask the engine how far the new pipeline expanded them.
        templates = [name for name in self._stage_order if self._stages[name].is_template]
        old_stages = set(self._stage_order)
        new_stage_set = set(new_stages).union(templates)

        for name in old_stages - new_stage_set:
            if name in self._stages:
                del self._stages[name]
            self._pending_history.pop(name, None)
            if self._viewing_history_index is not None and self._selected_stage_name == name:
                self._viewing_history_index = None

        for name in new_stage_set - old_stages:
            info = StageInfo(name, len(self._stages) + 1, len(new_stages))
            self._stages[name] = info

        order = list(new_stages)
        for name in templates:
            info = self._stages[name]
            info.instances = None
            info.status = StageStatus.READY
            info.reason = ""
            first_instance = next(
                (i for i, stage in enumerate(order) if self._stages[stage].base_name == name),
                len(order),
            )
            order.insert(first_instance, name)
        self._stage_order = order

        self._show_stage_list_changes(self._selected_stage_name)
        self._update_detail_panel()
        if self._client is not None:
            self._load_templates(self._client, add_missing=True)

        # Show notification with reload summary
        summary = format_reload_summary(
            stages_added=msg["stages_added"],
            stages_removed=msg["stages_removed"],
            stages_modified=msg["stages_modified"],
        )
        if summary:
            self.notify(summary, markup=False)

    # =========================================================================
    # History tracking (watch mode only)
    # =========================================================================

    def _create_history_entry(self, stage_name: str, run_id: str) -> None:
        """Create a new history entry when stage starts executing."""
        # Input snapshot comes from events (live_input_snapshot on StageInfo)
        input_snapshot = (
            self._stages[stage_name].live_input_snapshot if stage_name in self._stages else None
        )

        self._pending_history[stage_name] = PendingHistoryState(
            run_id=run_id,
            timestamp=time.time(),
            input_snapshot=input_snapshot,
        )

        if self._viewing_history_index is None and stage_name in self._stages:
            self._stages[stage_name].live_input_snapshot = input_snapshot

    def _finalize_history_entry(
        self,
        stage_name: str,
        status: StageStatus,
        reason: str,
        elapsed: float | None,
        run_id: str | None = None,
    ) -> None:
        """Finalize history entry when stage completes."""
        if stage_name not in self._stages:
            return

        info = self._stages[stage_name]
        pending = self._pending_history.pop(stage_name, None)

        if pending is None:
            if (
                status in (StageStatus.CACHED, StageStatus.BLOCKED, StageStatus.CANCELLED)
                and run_id
            ):
                entry = ExecutionHistoryEntry(
                    run_id=run_id,
                    stage_name=stage_name,
                    timestamp=time.time(),
                    duration=None,
                    status=status,
                    reason=reason,
                    logs=[],
                    input_snapshot=None,
                    output_snapshot=None,
                )
            else:
                return
        else:
            # Output snapshot comes from events (live_output_snapshot on StageInfo)
            output_snapshot = (
                self._stages[stage_name].live_output_snapshot
                if stage_name in self._stages
                else None
            )

            if self._viewing_history_index is None:
                info.live_output_snapshot = output_snapshot

            entry = ExecutionHistoryEntry(
                run_id=pending.run_id,
                stage_name=stage_name,
                timestamp=pending.timestamp,
                duration=elapsed,
                status=status,
                reason=reason,
                logs=list(pending.logs),
                input_snapshot=pending.input_snapshot,
                output_snapshot=output_snapshot,
            )

        was_at_capacity = len(info.history) == info.history.maxlen
        info.history.append(entry)

        if (
            was_at_capacity
            and stage_name == self._selected_stage_name
            and self._viewing_history_index is not None
        ):
            if self._viewing_history_index == 0:
                self._viewing_history_index = None
            else:
                self._viewing_history_index -= 1

        if stage_name == self._selected_stage_name:
            try:
                detail = self.query_one("#detail-panel", TabbedDetailPanel)
                detail.refresh_header()
            except (textual.css.query.NoMatches, textual.app.ScreenStackError):
                _logger.debug("Detail panel not present during history finalization")

    def _get_current_stage_history(self) -> collections.deque[ExecutionHistoryEntry]:
        """Get the history deque for the currently selected stage."""
        if self._selected_stage_name and self._selected_stage_name in self._stages:
            return self._stages[self._selected_stage_name].history
        return collections.deque[ExecutionHistoryEntry]()

    def _navigate_history_prev(self) -> bool:  # pragma: no cover
        """Navigate to previous (older) history entry."""
        history = self._get_current_stage_history()
        if not history:
            return False

        if self._viewing_history_index is None:
            self._viewing_history_index = len(history) - 1
        elif self._viewing_history_index > 0:
            self._viewing_history_index -= 1
        else:
            return False

        self._update_history_view()
        return True

    def _navigate_history_next(self) -> bool:  # pragma: no cover
        """Navigate to next (newer) history entry or live view."""
        history = self._get_current_stage_history()

        if self._viewing_history_index is None:
            return False

        if self._viewing_history_index < len(history) - 1:
            self._viewing_history_index += 1
        else:
            self._viewing_history_index = None

        self._update_history_view()
        return True

    def _update_history_view(self) -> None:  # pragma: no cover
        """Update the detail panel to show the current history view."""
        detail = self._try_query_one("#detail-panel", TabbedDetailPanel)
        if detail is None:
            return

        history = self._get_current_stage_history()
        total = len(history)

        input_panel = self._try_query_one("#input-panel", InputDiffPanel)
        output_panel = self._try_query_one("#output-panel", OutputDiffPanel)

        if self._viewing_history_index is None:
            stage = (
                self._stages.get(self._selected_stage_name) if self._selected_stage_name else None
            )
            detail.set_history_view(None, total, None)
            if log_panel := self._try_query_one("#stage-logs", StageLogPanel):
                log_panel.set_stage(stage)
            if input_panel:
                input_panel.set_stage(self._selected_stage_name)
            if output_panel:
                output_panel.set_stage(
                    self._selected_stage_name, status=stage.status if stage else None
                )
        else:
            if 0 <= self._viewing_history_index < total:
                entry = history[self._viewing_history_index]
                detail.set_history_view(self._viewing_history_index, total, entry)
                if input_panel:
                    if entry.input_snapshot:
                        input_panel.set_from_snapshot(entry.input_snapshot)
                    else:
                        input_panel.set_stage(None)
                if output_panel:
                    if entry.output_snapshot:
                        output_panel.set_from_snapshot(
                            entry.stage_name, entry.output_snapshot, status=entry.status
                        )
                    else:
                        output_panel.set_stage(None)

    # =========================================================================
    # UI updates
    # =========================================================================

    def _update_detail_panel(self) -> None:  # pragma: no cover
        """Update detail panel for current stage."""
        if self._watch_mode:
            self._viewing_history_index = None
        stage = self._stages.get(self._selected_stage_name) if self._selected_stage_name else None
        detail = self._try_query_one("#detail-panel", TabbedDetailPanel)
        if detail:
            detail.set_stage(stage)

    def _update_stage_list_selection(self) -> None:  # pragma: no cover
        """Update stage list panel to reflect current selection."""
        if self._selected_stage_name:
            stage_list = self._try_query_one("#stage-list", StageListPanel)
            if stage_list:
                stage_list.set_selection(self._selected_idx, self._selected_stage_name)

    def _rebuild_stage_list(self) -> None:  # pragma: no cover
        """Rebuild the stage list panel after stages change."""
        stage_list = self._try_query_one("#stage-list", StageListPanel)
        if stage_list:
            ordered_stages = [
                self._stages[name] for name in self._stage_order if name in self._stages
            ]
            stage_list.rebuild(ordered_stages)

    def _update_footer_context(self) -> None:  # pragma: no cover
        """Update footer context based on focus and active tab."""
        footer = self._try_query_one("#pivot-footer", PivotFooter)
        if footer is None:
            return

        # Check if stage list has focus
        stage_list = self._try_query_one("#stage-list", StageListPanel)
        if stage_list is not None and stage_list.has_focus:
            footer.set_context(FooterContext.STAGE_LIST)
            return

        # Otherwise, base context on active tab
        tabs = self._try_query_one("#detail-tabs", textual.widgets.TabbedContent)
        if tabs is None:
            footer.set_context(FooterContext.STAGE_LIST)
            return

        match tabs.active:
            case "tab-logs":
                footer.set_context(FooterContext.LOGS)
            case "tab-input" | "tab-output":
                footer.set_context(FooterContext.DIFF)
            case _:
                footer.set_context(FooterContext.STAGE_LIST)

    def on_descendant_focus(
        self, _event: textual.events.DescendantFocus
    ) -> None:  # pragma: no cover
        """Update footer context when focus changes."""
        self._update_footer_context()

    def _get_keep_going_prefix(self) -> str:
        """Return the title prefix for the mode the engine last accepted: keep-going or none."""
        return "[keep-going] " if self._accepted_on_error == "keep_going" else ""

    # =========================================================================
    # Actions
    # =========================================================================

    def _get_active_diff_panel(self) -> InputDiffPanel | OutputDiffPanel | None:  # pragma: no cover
        """Get the diff panel for the active tab, if any."""
        tabs = self._try_query_one("#detail-tabs", textual.widgets.TabbedContent)
        if tabs is None:
            return None
        match tabs.active:
            case "tab-input":
                return self._try_query_one("#input-panel", InputDiffPanel)
            case "tab-output":
                return self._try_query_one("#output-panel", OutputDiffPanel)
            case _:
                return None

    def action_nav_down(self) -> None:  # pragma: no cover
        """Navigate down in stage list, skipping collapsed rows."""
        self._navigate_stage(1)

    def action_nav_up(self) -> None:  # pragma: no cover
        """Navigate up in stage list, skipping collapsed rows."""
        self._navigate_stage(-1)

    def _navigate_stage(self, direction: int) -> None:  # pragma: no cover
        """Navigate stage list by direction (+1 or -1), skipping collapsed/filtered stages."""
        stage_list = self._try_query_one("#stage-list", StageListPanel)
        if stage_list is None:
            return  # Can't navigate without knowing visibility state

        # Get visible stages (not collapsed and not filtered)
        visible_names = stage_list.get_visible_stage_names()
        if not visible_names:
            return  # No visible stages to navigate

        # Find current position in visible list
        current_visible_idx = -1
        if self._selected_stage_name in visible_names:
            current_visible_idx = visible_names.index(self._selected_stage_name)

        # Calculate new visible index
        if current_visible_idx == -1:
            # Current selection is hidden, go to first/last visible
            new_visible_idx = 0 if direction > 0 else len(visible_names) - 1
        else:
            new_visible_idx = current_visible_idx + direction

        # Bounds check
        if not (0 <= new_visible_idx < len(visible_names)):
            return  # At boundary, stay at current

        # Find the actual index in _stage_order
        new_name = visible_names[new_visible_idx]
        if new_name in self._stage_order:
            new_idx = self._stage_order.index(new_name)
            self._select_stage(new_idx)
            self._update_stage_list_selection()
            self._update_detail_panel()

    def _navigate_tab(self, direction: int) -> None:  # pragma: no cover
        """Navigate tabs by direction (+1 for next, -1 for prev)."""
        tabs = self._try_query_one("#detail-tabs", textual.widgets.TabbedContent)
        if tabs is None or tabs.active not in self._TAB_IDS:
            return
        current_idx = self._TAB_IDS.index(tabs.active)
        new_idx = (current_idx + direction) % len(self._TAB_IDS)
        tabs.active = self._TAB_IDS[new_idx]
        self._update_footer_context()

    def action_prev_tab(self) -> None:  # pragma: no cover
        """Navigate to previous tab."""
        self._navigate_tab(-1)

    def action_next_tab(self) -> None:  # pragma: no cover
        """Navigate to next tab."""
        self._navigate_tab(1)

    def on_tabbed_content_tab_activated(
        self, _event: textual.widgets.TabbedContent.TabActivated
    ) -> None:  # pragma: no cover
        """Update footer context when tab is clicked."""
        self._update_footer_context()

    def _goto_tab(self, tab_id: str) -> None:  # pragma: no cover
        """Jump to a specific tab."""
        tabs = self._try_query_one("#detail-tabs", textual.widgets.TabbedContent)
        if tabs:
            tabs.active = tab_id
            self._update_footer_context()

    def action_goto_tab_logs(self) -> None:  # pragma: no cover
        self._goto_tab("tab-logs")

    def action_goto_tab_input(self) -> None:  # pragma: no cover
        self._goto_tab("tab-input")

    def action_goto_tab_output(self) -> None:  # pragma: no cover
        self._goto_tab("tab-output")

    def action_escape_action(self) -> None:  # pragma: no cover
        """Esc: cancel commit, clear filter, or collapse detail expansion."""
        if self._watch_mode and self._commit_in_progress:
            self._cancel_commit = True
            return
        # Clear filter if active
        stage_list = self._try_query_one("#stage-list", StageListPanel)
        if stage_list and stage_list.has_active_filter:
            stage_list.clear_filter()
            return
        # Collapse detail expansion if expanded
        panel = self._get_active_diff_panel()
        if panel and panel.is_detail_expanded:
            panel.collapse_details()

    def action_focus_filter(self) -> None:  # pragma: no cover
        """Focus the stage filter input."""
        stage_list = self._try_query_one("#stage-list", StageListPanel)
        if stage_list:
            stage_list.focus_filter()

    def action_toggle_group(self) -> None:  # pragma: no cover
        """Toggle collapse for group containing selected stage."""
        stage_list = self._try_query_one("#stage-list", StageListPanel)
        if stage_list:
            group_base = stage_list.get_group_at_selection()
            if group_base:
                stage_list.toggle_group(group_base)

    def action_collapse_all_groups(self) -> None:  # pragma: no cover
        """Collapse all stage groups."""
        stage_list = self._try_query_one("#stage-list", StageListPanel)
        if stage_list:
            stage_list.collapse_all_groups()

    def action_expand_all_groups(self) -> None:  # pragma: no cover
        """Expand all stage groups."""
        stage_list = self._try_query_one("#stage-list", StageListPanel)
        if stage_list:
            stage_list.expand_all_groups()

    def action_scroll_detail_down(self) -> None:  # pragma: no cover
        """Scroll detail panel content down."""
        panel = self._get_active_diff_panel()
        if panel:
            panel.select_next()

    def action_scroll_detail_up(self) -> None:  # pragma: no cover
        """Scroll detail panel content up."""
        panel = self._get_active_diff_panel()
        if panel:
            panel.select_prev()

    def action_next_changed(self) -> None:  # pragma: no cover
        """Move selection to next changed item in detail panel."""
        # Don't intercept if an Input widget has focus (let it type the character)
        if isinstance(self.focused, textual.widgets.Input):
            return
        # On Logs tab with active search, navigate to next match
        if self._is_log_search_active():
            log_panel = self._try_query_one("#stage-logs", StageLogPanel)
            if log_panel:
                log_panel.next_match()
                self._update_search_count()
            return

        panel = self._get_active_diff_panel()
        if panel:
            panel.select_next_changed()

    def action_prev_changed(self) -> None:  # pragma: no cover
        """Move selection to previous changed item in detail panel."""
        # Don't intercept if an Input widget has focus (let it type the character)
        if isinstance(self.focused, textual.widgets.Input):
            return
        # On Logs tab with active search, navigate to previous match
        if self._is_log_search_active():
            log_panel = self._try_query_one("#stage-logs", StageLogPanel)
            if log_panel:
                log_panel.prev_match()
                self._update_search_count()
            return

        panel = self._get_active_diff_panel()
        if panel:
            panel.select_prev_changed()

    def action_log_search(self) -> None:  # pragma: no cover
        """Activate log search (Logs tab only)."""
        tabs = self._try_query_one("#detail-tabs", textual.widgets.TabbedContent)
        if tabs is None or tabs.active != "tab-logs":
            return
        detail_panel = self._try_query_one("#detail-panel", TabbedDetailPanel)
        if detail_panel:
            detail_panel.show_log_search()

    def _is_log_search_active(self) -> bool:  # pragma: no cover
        """Check if we're on Logs tab with active search."""
        tabs = self._try_query_one("#detail-tabs", textual.widgets.TabbedContent)
        if tabs is None or tabs.active != "tab-logs":
            return False
        log_panel = self._try_query_one("#stage-logs", StageLogPanel)
        return log_panel is not None and log_panel.is_search_active

    def _update_search_count(self) -> None:  # pragma: no cover
        """Update the search match count display."""
        detail_panel = self._try_query_one("#detail-panel", TabbedDetailPanel)
        if detail_panel:
            detail_panel.update_search_count()

    def action_toggle_debug(self) -> None:  # pragma: no cover
        """Toggle debug panel visibility."""
        debug_panel = self._try_query_one("#debug-panel", DebugPanel)
        if debug_panel is None:
            return
        if self._debug_timer is None:
            debug_panel.add_class("visible")
            self._debug_timer = self.set_interval(0.5, self._update_debug_stats)
        else:
            debug_panel.remove_class("visible")
            self._debug_timer.stop()
            self._debug_timer = None

    def action_toggle_keep_going(self) -> None:
        """Ask the engine for the other error mode (watch mode only).

        The other mode is that of the newest request still waiting for its reply, else that of
        the mode the engine last accepted, so quick presses alternate. The title changes only
        when the engine accepts.
        """
        if not self._watch_mode:
            return
        if self._client is None:
            self.notify("No client connection", severity="warning")
            return
        current = self._sent_on_error or self._accepted_on_error
        mode: _OnErrorMode = "fail" if current == "keep_going" else "keep_going"
        self._sent_on_error = mode
        self._on_error_waiting += 1
        self._send_on_error(self._client, mode)

    @textual.work(group="rpc")
    async def _send_on_error(self, client: PivotClient, mode: _OnErrorMode) -> None:
        """Send ``set_on_error`` off the message loop; show the mode the engine accepts in the
        title, or the error when it does not accept it.

        Each press starts its worker in press order, and the client sends one request at a time,
        so the requests go out and their replies come back in press order.
        """
        try:
            failure = await _rpc_failure(client.set_on_error(mode))
        finally:
            self._on_error_waiting -= 1
            if self._on_error_waiting == 0:
                self._sent_on_error = None
        if failure is not None:
            self.notify(
                f"Keep-going toggle failed: {display.escape_control(failure, keep_newlines=True)}",
                severity="error",
                markup=False,
            )
            return
        title = self.title.removeprefix(self._get_keep_going_prefix())
        self._accepted_on_error = mode
        self.title = self._get_keep_going_prefix() + title

    def action_show_help(self) -> None:  # pragma: no cover
        """Show help screen with all keybindings."""
        self.push_screen(HelpScreen())

    def action_history_older(self) -> None:  # pragma: no cover
        """Navigate to older history entry (watch mode only)."""
        if not self._watch_mode:
            return
        self._navigate_history_prev()

    def action_history_newer(self) -> None:  # pragma: no cover
        """Navigate to newer history entry (watch mode only)."""
        if not self._watch_mode:
            return
        self._navigate_history_next()

    def action_history_live(self) -> None:  # pragma: no cover
        """Jump directly to live view (watch mode only)."""
        if not self._watch_mode:
            return
        if self._viewing_history_index is not None:
            self._viewing_history_index = None
            self._update_history_view()

    @textual.work
    async def action_show_history_list(self) -> None:  # pragma: no cover
        """Show modal with history list (watch mode only)."""
        if not self._watch_mode or not self._selected_stage_name:
            return
        history = self._get_current_stage_history()
        if not history:
            self.notify("No history for this stage")
            return
        result = await self.push_screen_wait(
            HistoryListScreen(self._selected_stage_name, history, self._viewing_history_index)
        )
        self._viewing_history_index = result
        self._update_history_view()

    def action_commit(self) -> None:  # pragma: no cover
        """Commit current workspace state (watch mode only)."""
        if not self._watch_mode or self._commit_in_progress:
            return
        if self._has_running_stages:
            self.notify("Cannot commit while stages are running", severity="warning")
            return
        if self._cancel_commit:
            self._cancel_commit = False
            return
        if self._client is None:
            self.notify("No client connection", severity="warning")
            return

        self._commit_in_progress = True
        self.notify("Committing...")
        self._send_commit(self._client)

    @textual.work(group="rpc")
    async def _send_commit(self, client: PivotClient) -> None:  # pragma: no cover
        """Commit off the message loop: the reply waits for the engine's startup snapshot."""
        from pivot_tui.rpc_client_impl import RpcError

        try:
            result = await client.commit()
        except TimeoutError:
            self.notify(f"Commit failed: {_NO_REPLY}", severity="error", markup=False)
            return
        except _CONNECTION_ERRORS:
            self.notify(f"Commit failed: {_CONNECTION_LOST}", severity="error", markup=False)
            return
        except RpcError as exc:
            self.notify(
                f"Commit failed: {display.escape_control(exc.message, keep_newlines=True)}",
                severity="error",
                markup=False,
            )
            return
        finally:
            self._commit_in_progress = False
        committed = result["committed"]
        failed = result["failed"]
        if failed:
            self.notify(
                f"Committed {len(committed)}, failed {len(failed)} stage(s)",
                severity="warning",
                markup=False,
            )
        elif committed:
            self.notify(f"Committed {len(committed)} stage(s)", markup=False)
        else:
            self.notify("Nothing to commit")

    def action_force_rerun_stage(self) -> None:  # pragma: no cover
        """Force re-run the currently selected stage (watch mode only)."""
        if not self._watch_mode:
            return
        if self._selected_stage_name is None:
            self.notify("No stage selected", severity="warning")
            return
        if self._has_running_stages:
            self.notify("Cannot re-run while stages are running", severity="warning")
            return
        if self._client is None:
            self.notify("No client connection", severity="warning")
            return

        stage_name = self._selected_stage_name
        self.notify(f"Forcing re-run of {stage_name}...", markup=False)
        self._send_run(self._client, [stage_name])

    def action_force_rerun_all(self) -> None:  # pragma: no cover
        """Force re-run all stages (watch mode only)."""
        if not self._watch_mode:
            return
        if self._has_running_stages:
            self.notify("Cannot re-run while stages are running", severity="warning")
            return
        if self._client is None:
            self.notify("No client connection", severity="warning")
            return

        self.notify("Forcing re-run of all stages...")
        self._send_run(self._client, None)

    @textual.work(group="rpc")
    async def _send_run(
        self, client: PivotClient, stages: list[str] | None
    ) -> None:  # pragma: no cover
        """Send a forced run off the message loop; show the engine's refusal if it declines."""
        from pivot_tui.rpc_client_impl import RpcError

        try:
            if stages is None:
                success = await client.run(force=True)
            else:
                success = await client.run(stages=stages, force=True)
        except TimeoutError:
            self.notify(f"Re-run failed: {_NO_REPLY}", severity="error", markup=False)
            return
        except _CONNECTION_ERRORS:
            self.notify(f"Re-run failed: {_CONNECTION_LOST}", severity="error", markup=False)
            return
        except RpcError as exc:
            self.notify(
                display.escape_control(exc.message, keep_newlines=True),
                severity="error",
                markup=False,
            )
            return
        if not success:
            self.notify("Failed to send re-run command", severity="error")

    # =========================================================================
    # Debug stats
    # =========================================================================

    def _update_debug_stats(self) -> None:  # pragma: no cover
        """Update debug panel with current stats."""
        try:
            stats = self._collect_debug_stats()
            debug_panel = self._try_query_one("#debug-panel", DebugPanel)
            if debug_panel:
                debug_panel.update_stats(stats)
        except Exception:
            _logger.debug("Failed to update debug stats", exc_info=True)

    def _collect_debug_stats(self) -> DebugStats:  # pragma: no cover
        """Collect current debug statistics."""
        counts = status_utils.count_statuses(self._stages.values())
        return DebugStats(
            tui_messages=self._message_stats.get_stats(),
            active_workers=counts["running"],
            memory_mb=get_memory_mb(),
            uptime_seconds=time.monotonic() - self._start_time,
        )

    def _write_stats_to_log(self) -> None:  # pragma: no cover
        """Write periodic stats snapshot to log file."""
        if self._log_file is None:
            return
        try:
            stats = self._collect_debug_stats()
            log_entry = {
                "type": "stats_snapshot",
                "timestamp": time.time(),
                **stats,
            }
            self._write_to_log(json.dumps(log_entry, default=str) + "\n")
        except Exception:
            _logger.debug("Failed to write stats to log", exc_info=True)

    # =========================================================================
    # Quit
    # =========================================================================

    @override
    async def action_quit(self) -> None:  # pragma: no cover
        """Quit the app."""
        if self._debug_timer is not None:
            self._debug_timer.stop()
            self._debug_timer = None
        if self._stats_log_timer is not None:
            self._stats_log_timer.stop()
            self._stats_log_timer = None

        # Prevent re-entry from rapid quit presses
        with self._quit_lock:
            if self._quitting:
                return
            self._quitting = True

        if self._watch_mode:
            self._quit_with_commit_prompt()
        else:
            self._quit_run_mode()

    @textual.work
    async def _quit_run_mode(self) -> None:
        """Worker to handle quit in run mode (may show confirmation dialog).

        A confirmed prompt sends ``cancel`` once, so the engine starts no new stage, and leaves
        the exit message that the command prints once it has stopped the running stages. A
        declined prompt sends nothing and keeps the TUI open unless the engine already ended.
        """
        should_cancel = self._has_running_stages
        if should_cancel:
            should_quit = await self.push_screen_wait(ConfirmKillWorkersScreen())
            if not should_quit:
                kept, self._kept_shutdown = self._kept_shutdown, None
                if kept is None:
                    self._quitting = False  # Allow retry after cancel
                    return
                self._quit_committed = True
                await self._exit_on_shutdown(kept, time.monotonic() + _QUIT_END_S)
                return
        self._quit_committed = True
        self._kept_shutdown = None
        deadline = time.monotonic() + _QUIT_END_S
        if should_cancel:
            running = sum(1 for s in self._stages.values() if s.status == StageStatus.IN_PROGRESS)
            message = f"Run cancelled: {running} running stage(s) stopped."
            failure = await self._cancel_run(deadline)
            if failure is not None:
                message = f"{message} The cancel request failed: {failure}."
            self._exit_message = message
        self._quit_requested = True
        # Exit cleanly - Textual restores terminal, loky cleanup skipped
        if self._event_poller is not None:
            self._event_poller.stop()
        await self._end_rpc(deadline)
        self._shutdown_event.set()
        self._close_log_file()
        self.exit()

    async def _end_rpc(self, deadline: float) -> None:
        """End socket waits before Textual cancels workers, sharing the quit's deadline."""
        client, self._client = self._client, None
        if client is None:
            return
        client.end_calls()
        # A key from the preceding loop turn may have created a worker not yet started.
        await anyio.lowlevel.checkpoint()
        waiters = {
            asyncio.create_task(_wait_rpc_worker(worker))
            for worker in self.workers
            if worker.group == "rpc" and not worker.is_finished
        }
        if waiters:
            _ = await asyncio.wait(waiters, timeout=max(0, deadline - time.monotonic()))
        with contextlib.suppress(Exception):
            await client.disconnect()

    async def _cancel_run(self, deadline: float) -> str | None:
        """Send ``cancel`` once, allowing at most one second for the engine's reply."""
        client = self._client
        if client is None:
            return "no client connection"
        task = asyncio.create_task(_rpc_failure(client.cancel()))
        done, _ = await asyncio.wait(
            {task}, timeout=max(0, min(_QUIT_CANCEL_REPLY_S, deadline - time.monotonic()))
        )
        if done:
            return task.result()
        client.end_calls()
        done, _ = await asyncio.wait({task}, timeout=max(0, deadline - time.monotonic()))
        if done:
            _ = task.result()
        else:
            task.add_done_callback(_read_cancel_reply)
        return "no reply"

    @textual.work
    async def _quit_with_commit_prompt(self) -> None:  # pragma: no cover
        """Worker to handle quit with commit prompt (watch mode)."""
        self._quit_committed = True
        self._kept_shutdown = None
        deadline = time.monotonic() + _QUIT_END_S
        # Stop event poller before exiting (daemon thread will die with process as fallback)
        if self._event_poller is not None:
            self._event_poller.stop()
        await self._end_rpc(deadline)
        # Engine is managed externally (by CLI) - just exit TUI
        self.exit()
