"""Shared log, title, notification and data-table drivers for TUI tests."""

# pyright: reportMissingImports=false

from __future__ import annotations

import contextlib
import dataclasses
import gc
import time
from typing import TYPE_CHECKING, override

import anyio
import pytest
import rich.cells
import rich.style
import textual.app
import textual.content
import textual.widgets

import markup_rows
import pivot_tui_rpc_test_helpers
from pivot.types import (
    ChangeType,
    DataDiffResult,
    RowChange,
    SchemaChange,
    StageStatus,
    TuiMessageType,
    TuiStatusMessage,
    TuiWatchMessage,
    WatchStatus,
)
from pivot_tui import diff as data_tui
from pivot_tui import run as run_tui
from pivot_tui import testing
from pivot_tui.screens import confirm_dialog
from pivot_tui.widgets import logs

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Awaitable, Callable, Iterator

    from textual.pilot import Pilot

    from pivot_tui.types import TuiMessage

APP_STAGES = ["demo/a", "demo/b", "demo/c"]
WAIT_SECONDS = 10.0
LOG_TIMESTAMP = 1_700_000_000.0
# The timestamp the log shows before a line, in local time.
LOG_STAMP = time.strftime("[%H:%M:%S]", time.localtime(LOG_TIMESTAMP))
# A generic JSON-RPC server-error code for the fake server.
_SERVER_ERROR = -32000


def status_update(
    stage: str, status: StageStatus, *, index: int = 1, total: int = 1
) -> run_tui.TuiUpdate:
    """Build the status message shared by the app's real-RPC and action tests."""
    return run_tui.TuiUpdate(
        TuiStatusMessage(
            type=TuiMessageType.STATUS,
            stage=stage,
            index=index,
            total=total,
            status=status,
            reason="",
            elapsed=None,
            run_id="run-1",
        )
    )


def prompting(app: run_tui.PivotApp) -> bool:
    return isinstance(app.screen, confirm_dialog.ConfirmKillWorkersScreen)


async def wait_until(pilot: Pilot[None], done: Callable[[], bool], what: str) -> None:
    deadline = time.monotonic() + 10
    while not done():
        assert time.monotonic() < deadline, f"Timed out after 10 s waiting for {what}"
        await pilot.pause(0.05)


class LogApp(textual.app.App[None]):
    """A headless app that holds the stage log alone."""

    @override
    def compose(self) -> textual.app.ComposeResult:
        yield logs.StageLogPanel()


def log_segments(panel: logs.StageLogPanel, text: str) -> list[tuple[str, str]] | None:
    """The text and style of each segment of the line the log shows as ``text``, or None."""
    for strip in panel.lines:
        if strip.text == text:
            return [(segment.text, str(segment.style)) for segment in strip]
    return None


async def settle(app: run_tui.PivotApp, pilot: Pilot[None]) -> None:
    """Let the app finish mounting, including the ``stages`` query its mount sends."""
    await pilot.pause()
    await app.workers.wait_for_complete()


def watch(status: WatchStatus, message: str) -> TuiWatchMessage:
    return TuiWatchMessage(type=TuiMessageType.WATCH, status=status, message=message)


def posting(*messages: TuiMessage) -> Callable[[run_tui.PivotApp], Awaitable[None]]:
    """A title change: post ``messages`` to the app, as the event poller does."""

    async def post(app: run_tui.PivotApp) -> None:
        for message in messages:
            app.post_message(run_tui.TuiUpdate(message))

    return post


@dataclasses.dataclass(frozen=True)
class WatchTitle:
    """A watch status whose message the window title shows, after the title's own mark."""

    status: WatchStatus
    mark: str


WATCH_TITLES = {
    "detecting": WatchTitle(WatchStatus.DETECTING, "[▶] "),
    "error": WatchTitle(WatchStatus.ERROR, "[!] "),
}


@contextlib.contextmanager
def collector_paused() -> Iterator[None]:
    """The cyclic garbage collector off inside the block, and back on after it if it was on.

    It keeps a collection over the objects that earlier tests left out of a timed window. The
    window counts the route's own computation, but no automatic collection, including one the
    route's own allocations would trigger.
    """
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


async def watch_title_shown(
    status: WatchStatus, message: str
) -> tuple[float, textual.content.Content]:
    """Measure a posted watch message through the title drawn by the mounted header."""
    app = run_tui.PivotApp(stage_names=APP_STAGES, watch_mode=True)
    async with app.run_test(size=(120, 40)) as pilot:
        await settle(app, pilot)
        with collector_paused():
            start = time.perf_counter()
            await posting(watch(status, message))(app)
            await pilot.pause()
            title = app.query_one("HeaderTitle", textual.widgets.Static).visual
            seconds = time.perf_counter() - start
    assert isinstance(title, textual.content.Content), f"the header draws {title!r}"
    return seconds, title


@dataclasses.dataclass(frozen=True)
class Refusal:
    """An action's RPC method and the notification words before its server error text."""

    method: str
    action: str
    words: str


REFUSALS = {
    "on-error": Refusal("set_on_error", "toggle_keep_going", "Keep-going toggle failed: "),
    "commit": Refusal("commit", "commit", "Commit failed: "),
    "run": Refusal("run", "force_rerun_stage", ""),
}


async def error_notification(
    socket_path: pathlib.Path, refusal: Refusal, text: str
) -> tuple[float, textual.content.Content]:
    """Measure a fake server's refusal through the mounted error Toast's rendered content."""
    server = testing.FakeRpcServer()
    server.inject_error(refusal.method, _SERVER_ERROR, text)
    await server.start(socket_path)
    try:
        await pivot_tui_rpc_test_helpers.wait_for_socket(socket_path)
        app = run_tui.PivotApp(stage_names=APP_STAGES, watch_mode=True, socket_path=socket_path)
        async with app.run_test(size=(120, 40), notifications=True) as pilot:
            await settle(app, pilot)
            with collector_paused():
                start = time.perf_counter()
                await app.run_action(refusal.action)
                await app.workers.wait_for_complete()
                # Wait for ToastRack to mount the Toast, before the compositor wraps long text.
                deadline = time.monotonic() + WAIT_SECONDS
                toasts = list(app.screen.query("Toast.-error"))
                while not toasts:
                    if time.monotonic() > deadline:
                        pytest.fail(f"Timed out after {WAIT_SECONDS} s waiting for error toast")
                    await anyio.sleep(0)
                    toasts = list(app.screen.query("Toast.-error"))
                drawn = [toast.render() for toast in toasts]
                seconds = time.perf_counter() - start
    finally:
        await server.stop()
    assert len(drawn) == 1, f"one error notification, got {drawn!r}"
    notification = drawn[0]
    assert isinstance(notification, textual.content.Content), f"it draws {notification!r}"
    return seconds, notification


@dataclasses.dataclass(frozen=True)
class TableCell:
    """A table cell or column label (row=None), its expected text and its change style."""

    table: type[data_tui.SchemaChangesTable | data_tui.RowChangesTable]
    row: int | None
    column: int
    shown: str
    style: str


def table_result(
    schema_changes: list[SchemaChange], row_changes: list[RowChange], columns: list[str]
) -> DataDiffResult:
    """A changed data file of one row, whose two versions have ``columns``."""
    return DataDiffResult(
        path="data.csv",
        change_type=ChangeType.MODIFIED,
        old_rows=1,
        new_rows=1,
        old_cols=columns,
        new_cols=columns,
        schema_changes=schema_changes,
        row_changes=row_changes,
        reorder_only=False,
        truncated=False,
        summary_only=False,
    )


def _schema(row: markup_rows.Row) -> tuple[DataDiffResult, list[TableCell]]:
    """A column named with the row's text; an empty or absent dtype shows as ``-``."""
    change = SchemaChange(
        column=row.text, old_dtype=row.text, new_dtype=row.text, change_type=ChangeType.MODIFIED
    )
    dtype = row.shown or "-"
    return table_result([change], [], ["c"]), [
        TableCell(data_tui.SchemaChangesTable, 0, 1, row.shown, ""),
        TableCell(data_tui.SchemaChangesTable, 0, 2, dtype, ""),
        TableCell(data_tui.SchemaChangesTable, 0, 3, dtype, ""),
    ]


def _column_label(row: markup_rows.Row) -> tuple[DataDiffResult, list[TableCell]]:
    """A data column named with the row's text, in a row that is added."""
    change = RowChange(
        key="k", change_type=ChangeType.ADDED, old_values=None, new_values={row.text: "v"}
    )
    return table_result([], [change], [row.text]), [
        TableCell(data_tui.RowChangesTable, None, 2, row.shown, "")
    ]


def _row_key(row: markup_rows.Row) -> tuple[DataDiffResult, list[TableCell]]:
    """An added row whose key is the row's text."""
    change = RowChange(
        key=row.text, change_type=ChangeType.ADDED, old_values=None, new_values={"c": "v"}
    )
    return table_result([], [change], ["c"]), [
        TableCell(data_tui.RowChangesTable, 0, 1, row.shown, "")
    ]


def _added(row: markup_rows.Row) -> tuple[DataDiffResult, list[TableCell]]:
    """An added row whose value is the row's text."""
    change = RowChange(
        key="k", change_type=ChangeType.ADDED, old_values=None, new_values={"c": row.text}
    )
    return table_result([], [change], ["c"]), [
        TableCell(data_tui.RowChangesTable, 0, 2, row.shown, "green")
    ]


def _removed(row: markup_rows.Row) -> tuple[DataDiffResult, list[TableCell]]:
    """A removed row whose value is the row's text."""
    change = RowChange(
        key="k", change_type=ChangeType.REMOVED, old_values={"c": row.text}, new_values=None
    )
    return table_result([], [change], ["c"]), [
        TableCell(data_tui.RowChangesTable, 0, 2, row.shown, "red")
    ]


def _modified(row: markup_rows.Row) -> tuple[DataDiffResult, list[TableCell]]:
    """A row with the row's text on the old side of one column and the new side of another."""
    change = RowChange(
        key="k",
        change_type=ChangeType.MODIFIED,
        old_values={"a": row.text, "b": "o"},
        new_values={"a": "n", "b": row.text},
    )
    return table_result([], [change], ["a", "b"]), [
        TableCell(data_tui.RowChangesTable, 0, 2, f"{row.shown} -> n", "yellow"),
        TableCell(data_tui.RowChangesTable, 0, 3, f"o -> {row.shown}", "yellow"),
    ]


def _unchanged(row: markup_rows.Row) -> tuple[DataDiffResult, list[TableCell]]:
    """A modified row whose value in one column is the row's text in both versions."""
    change = RowChange(
        key="k",
        change_type=ChangeType.MODIFIED,
        old_values={"a": row.text, "b": "o"},
        new_values={"a": row.text, "b": "n"},
    )
    return table_result([], [change], ["a", "b"]), [
        TableCell(data_tui.RowChangesTable, 0, 2, row.shown, "")
    ]


# Changed cells close their change colour immediately after the text.
_CHANGED_ROWS = [row for row in markup_rows.ROWS if "close" in row.places]
TABLE_KINDS = {
    "schema": (markup_rows.AT_THE_END, _schema),
    "column-label": (markup_rows.AT_THE_END, _column_label),
    "row-key": (markup_rows.AT_THE_END, _row_key),
    "added": (_CHANGED_ROWS, _added),
    "removed": (_CHANGED_ROWS, _removed),
    "modified": (_CHANGED_ROWS, _modified),
    "unchanged": (markup_rows.AT_THE_END, _unchanged),
}


def drawn_table_cell(
    app: textual.app.App[None], cell: TableCell
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Read a cell's rendered runs and the expected runs over the table's own cell style."""
    table = app.query_one(cell.table)
    row_key = table._header_row_key if cell.row is None else table.ordered_rows[cell.row].key
    _, lines = table._render_line_in_row(
        row_key,
        0,
        table.rich_style,
        cursor_location=table.cursor_coordinate,
        hover_location=table.hover_coordinate,
    )
    segments = lines[cell.column]
    base = segments[0].style
    assert base is not None, f"the table draws no style of its own: {segments}"
    fill = table.ordered_columns[cell.column].get_render_width(table) - 1
    fill -= rich.cells.cell_len(cell.shown)
    drawn = markup_rows.merged((segment.text, str(segment.style)) for segment in segments)
    styled = base + rich.style.Style.parse(cell.style)
    expected = markup_rows.merged(
        [(" ", str(base)), (cell.shown, str(styled)), (" " * fill, str(base))]
    )
    return drawn, expected


class FileDiffApp(textual.app.App[None]):
    """A headless app that shows one file's diff, as the data-diff app shows it."""

    _result: DataDiffResult

    def __init__(self, result: DataDiffResult) -> None:
        super().__init__()
        self._result = result

    @override
    def compose(self) -> textual.app.ComposeResult:
        yield data_tui.FileDiffScreen(self._result)
