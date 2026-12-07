from __future__ import annotations

import dataclasses
from typing import override

import pytest
import rich.cells
import rich.style
import textual.app
import textual.widgets

import markup_rows
from pivot.types import ChangeType, DataDiffResult, RowChange, SchemaChange
from pivot_tui import diff as data_tui

# =============================================================================
# DiffSummaryPanel Tests
# =============================================================================


def test_diff_summary_panel_basic() -> None:
    """DiffSummaryPanel should initialize without error."""
    result = DataDiffResult(
        path="data.csv",
        change_type=ChangeType.MODIFIED,
        old_rows=100,
        new_rows=150,
        old_cols=["id", "name"],
        new_cols=["id", "name", "age"],
        schema_changes=[],
        row_changes=[],
        reorder_only=False,
        truncated=False,
        summary_only=False,
    )
    panel = data_tui.DiffSummaryPanel(result)
    # Verify panel is correct widget type
    assert isinstance(panel, data_tui.DiffSummaryPanel)


def test_diff_summary_panel_reorder_only() -> None:
    """DiffSummaryPanel should handle reorder-only case."""
    result = DataDiffResult(
        path="data.csv",
        change_type=ChangeType.MODIFIED,
        old_rows=100,
        new_rows=100,
        old_cols=["id", "name"],
        new_cols=["id", "name"],
        schema_changes=[],
        row_changes=[],
        reorder_only=True,
        truncated=False,
        summary_only=False,
    )
    panel = data_tui.DiffSummaryPanel(result)
    assert isinstance(panel, data_tui.DiffSummaryPanel)


class _SummaryPanelApp(textual.app.App[None]):
    _result: DataDiffResult

    def __init__(self, result: DataDiffResult) -> None:
        super().__init__()
        self._result = result

    @override
    def compose(self) -> textual.app.ComposeResult:
        yield data_tui.DiffSummaryPanel(self._result)


_CACHE_NOTE = "Its git HEAD content is not in the local cache; run pivot fetch to compare it"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("change_type", "old_rows", "new_rows", "rows_line", "note"),
    [
        pytest.param(ChangeType.MODIFIED, None, 3, "Rows: unknown -> 3", True, id="modified-miss"),
        pytest.param(ChangeType.REMOVED, None, None, "Rows: unknown", True, id="removed-miss"),
        pytest.param(ChangeType.MODIFIED, 2, 3, "Rows: 2 -> 3", False, id="modified-known"),
        pytest.param(ChangeType.REMOVED, 2, None, "Rows: 2", False, id="removed-known"),
        pytest.param(ChangeType.ADDED, None, 3, "Rows: 3", False, id="added"),
    ],
)
async def test_diff_summary_panel_shows_the_cache_note_only_for_an_unknown_head_side(
    change_type: ChangeType,
    old_rows: int | None,
    new_rows: int | None,
    rows_line: str,
    note: bool,
) -> None:
    """A HEAD side whose rows are unknown (a cache miss) shows the `pivot fetch` note; a known
    HEAD side, and an added file, which has no HEAD side, do not."""
    result = DataDiffResult(
        path="data.csv",
        change_type=change_type,
        old_rows=old_rows,
        new_rows=new_rows,
        old_cols=None if old_rows is None else ["v"],
        new_cols=None if new_rows is None else ["v"],
        schema_changes=[],
        row_changes=[],
        reorder_only=False,
        truncated=False,
        summary_only=True,
    )
    app = _SummaryPanelApp(result)
    async with app.run_test() as pilot:
        await pilot.pause()
        panel = app.query_one(data_tui.DiffSummaryPanel)
        text = str(panel.query_one(textual.widgets.Static).content)

    assert rows_line in text, text
    assert (_CACHE_NOTE in text) is note, text


# =============================================================================
# SchemaChangesTable Tests
# =============================================================================


def test_schema_changes_table_init() -> None:
    """SchemaChangesTable should initialize without error."""
    changes = [
        SchemaChange(column="age", old_dtype=None, new_dtype="int64", change_type=ChangeType.ADDED),
        SchemaChange(
            column="status", old_dtype="str", new_dtype=None, change_type=ChangeType.REMOVED
        ),
    ]
    table = data_tui.SchemaChangesTable(changes)
    assert isinstance(table, data_tui.SchemaChangesTable)


# =============================================================================
# RowChangesTable Tests
# =============================================================================


def test_row_changes_table_init() -> None:
    """RowChangesTable should initialize without error."""
    changes = [
        RowChange(
            key="1",
            change_type=ChangeType.ADDED,
            old_values=None,
            new_values={"id": "1", "name": "alice"},
        ),
        RowChange(
            key="2",
            change_type=ChangeType.MODIFIED,
            old_values={"id": "2", "name": "bob"},
            new_values={"id": "2", "name": "bobby"},
        ),
    ]
    columns = ["id", "name"]
    table = data_tui.RowChangesTable(changes, columns)
    assert isinstance(table, data_tui.RowChangesTable)


# =============================================================================
# FileDiffScreen Tests
# =============================================================================


def test_file_diff_screen_init() -> None:
    """FileDiffScreen should initialize with result."""
    result = DataDiffResult(
        path="test.csv",
        change_type=ChangeType.MODIFIED,
        old_rows=10,
        new_rows=12,
        old_cols=["a", "b"],
        new_cols=["a", "b"],
        schema_changes=[],
        row_changes=[],
        reorder_only=False,
        truncated=False,
        summary_only=False,
    )
    screen = data_tui.FileDiffScreen(result)
    assert screen._result == result


# =============================================================================
# DataDiffApp Tests
# =============================================================================


def test_data_diff_app_init() -> None:
    """DataDiffApp should initialize with pre-computed results."""
    results = [
        DataDiffResult(
            path="data.csv",
            change_type=ChangeType.MODIFIED,
            old_rows=100,
            new_rows=110,
            old_cols=["id", "name"],
            new_cols=["id", "name"],
            schema_changes=[],
            row_changes=[],
            reorder_only=False,
            truncated=False,
            summary_only=False,
        ),
    ]
    app = data_tui.DataDiffApp(results)
    assert app._results == results
    assert app._current_idx == 0


def test_data_diff_app_multiple_results() -> None:
    """DataDiffApp should store multiple results."""
    results = [
        DataDiffResult(
            path="a.csv",
            change_type=ChangeType.MODIFIED,
            old_rows=10,
            new_rows=20,
            old_cols=["x"],
            new_cols=["x"],
            schema_changes=[],
            row_changes=[],
            reorder_only=False,
            truncated=False,
            summary_only=False,
        ),
        DataDiffResult(
            path="b.csv",
            change_type=ChangeType.MODIFIED,
            old_rows=5,
            new_rows=5,
            old_cols=["y"],
            new_cols=["y"],
            schema_changes=[],
            row_changes=[],
            reorder_only=True,
            truncated=False,
            summary_only=False,
        ),
    ]
    app = data_tui.DataDiffApp(results)
    assert len(app._results) == 2
    assert app._results[0]["path"] == "a.csv"
    assert app._results[1]["path"] == "b.csv"


# =============================================================================
# run_diff_app Tests
# =============================================================================


def test_run_diff_app_callable() -> None:
    """run_diff_app should be callable."""
    # Just verify the function exists and has correct signature
    assert callable(data_tui.run_diff_app)


# =============================================================================
# The data's own text in the two tables
# =============================================================================


class _FileDiffApp(textual.app.App[None]):
    """A headless app that shows one file's diff, as the data-diff app shows it."""

    _result: DataDiffResult

    def __init__(self, result: DataDiffResult) -> None:
        super().__init__()
        self._result = result

    @override
    def compose(self) -> textual.app.ComposeResult:
        yield data_tui.FileDiffScreen(self._result)


@dataclasses.dataclass(frozen=True)
class _Cell:
    """A cell of one of the two tables, or its column label when ``row`` is None, the text it
    must show, and the change style that text must show in over the table's own style."""

    table: type[data_tui.SchemaChangesTable | data_tui.RowChangesTable]
    row: int | None
    column: int
    shown: str
    style: str


def _helper_result(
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


def _helper_schema(row: markup_rows.Row) -> tuple[DataDiffResult, list[_Cell]]:
    """A column whose name and old and new dtype are the row's text. An empty dtype shows as
    ``-``, as a dtype that is None does."""
    change = SchemaChange(
        column=row.text, old_dtype=row.text, new_dtype=row.text, change_type=ChangeType.MODIFIED
    )
    dtype = row.shown or "-"
    return _helper_result([change], [], ["c"]), [
        _Cell(data_tui.SchemaChangesTable, 0, 1, row.shown, ""),
        _Cell(data_tui.SchemaChangesTable, 0, 2, dtype, ""),
        _Cell(data_tui.SchemaChangesTable, 0, 3, dtype, ""),
    ]


def _helper_column_label(row: markup_rows.Row) -> tuple[DataDiffResult, list[_Cell]]:
    """A data column named with the row's text, in a row that is added."""
    change = RowChange(
        key="k", change_type=ChangeType.ADDED, old_values=None, new_values={row.text: "v"}
    )
    return _helper_result([], [change], [row.text]), [
        _Cell(data_tui.RowChangesTable, None, 2, row.shown, "")
    ]


def _helper_row_key(row: markup_rows.Row) -> tuple[DataDiffResult, list[_Cell]]:
    """An added row whose key is the row's text."""
    change = RowChange(
        key=row.text, change_type=ChangeType.ADDED, old_values=None, new_values={"c": "v"}
    )
    return _helper_result([], [change], ["c"]), [
        _Cell(data_tui.RowChangesTable, 0, 1, row.shown, "")
    ]


def _helper_added(row: markup_rows.Row) -> tuple[DataDiffResult, list[_Cell]]:
    """An added row whose value is the row's text."""
    change = RowChange(
        key="k", change_type=ChangeType.ADDED, old_values=None, new_values={"c": row.text}
    )
    return _helper_result([], [change], ["c"]), [
        _Cell(data_tui.RowChangesTable, 0, 2, row.shown, "green")
    ]


def _helper_removed(row: markup_rows.Row) -> tuple[DataDiffResult, list[_Cell]]:
    """A removed row whose value is the row's text."""
    change = RowChange(
        key="k", change_type=ChangeType.REMOVED, old_values={"c": row.text}, new_values=None
    )
    return _helper_result([], [change], ["c"]), [
        _Cell(data_tui.RowChangesTable, 0, 2, row.shown, "red")
    ]


def _helper_modified(row: markup_rows.Row) -> tuple[DataDiffResult, list[_Cell]]:
    """A modified row whose value in one column was the row's text, and in another is now."""
    change = RowChange(
        key="k",
        change_type=ChangeType.MODIFIED,
        old_values={"a": row.text, "b": "o"},
        new_values={"a": "n", "b": row.text},
    )
    return _helper_result([], [change], ["a", "b"]), [
        _Cell(data_tui.RowChangesTable, 0, 2, f"{row.shown} -> n", "yellow"),
        _Cell(data_tui.RowChangesTable, 0, 3, f"o -> {row.shown}", "yellow"),
    ]


def _helper_unchanged(row: markup_rows.Row) -> tuple[DataDiffResult, list[_Cell]]:
    """A modified row whose value in one column is the row's text in both versions."""
    change = RowChange(
        key="k",
        change_type=ChangeType.MODIFIED,
        old_values={"a": row.text, "b": "o"},
        new_values={"a": row.text, "b": "n"},
    )
    return _helper_result([], [change], ["a", "b"]), [
        _Cell(data_tui.RowChangesTable, 0, 2, row.shown, "")
    ]


# A plain cell and a column label hold the text whole, with nothing after it; a changed cell
# holds it inside its change colour, which closes right after it
_CHANGED_ROWS = [row for row in markup_rows.ROWS if "close" in row.places]
_KINDS = {
    "schema": (markup_rows.AT_THE_END, _helper_schema),
    "column-label": (markup_rows.AT_THE_END, _helper_column_label),
    "row-key": (markup_rows.AT_THE_END, _helper_row_key),
    "added": (_CHANGED_ROWS, _helper_added),
    "removed": (_CHANGED_ROWS, _helper_removed),
    "modified": (_CHANGED_ROWS, _helper_modified),
    "unchanged": (markup_rows.AT_THE_END, _helper_unchanged),
}
_TABLE_CASES = [
    *(
        pytest.param(*build(row), id=f"{kind}-{row.row}")
        for kind, (rows, build) in _KINDS.items()
        for row in rows
    ),
    # A value that is None in both versions shows as nothing
    pytest.param(
        _helper_result(
            [],
            [
                RowChange(
                    key="k",
                    change_type=ChangeType.MODIFIED,
                    old_values={"a": None, "b": "o"},
                    new_values={"a": None, "b": "n"},
                )
            ],
            ["a", "b"],
        ),
        [_Cell(data_tui.RowChangesTable, 0, 2, "", "")],
        id="unchanged-none",
    ),
]


def _helper_drawn(
    app: textual.app.App[None], cell: _Cell
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """What the table draws in ``cell`` through its own row render, and what it must draw there,
    each as runs of text in one style.

    The table draws one space, the cell's text, and spaces to the column's width, each in its own
    style for the cell, which the first space shows; the text must show in that style with the
    cell's change style over it.
    """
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


@pytest.mark.parametrize(("result", "cells"), _TABLE_CASES)
async def test_a_diff_table_shows_the_data_as_given(
    result: DataDiffResult, cells: list[_Cell]
) -> None:
    """Each cell and column label shows the data's text as given, in its cell's change colour,
    with each control character, a line break included, as ``\\xNN`` text, and no text makes a
    table raise."""
    app = _FileDiffApp(result)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        drawn = [_helper_drawn(app, cell) for cell in cells]

    assert [shown for shown, _ in drawn] == [expected for _, expected in drawn], (
        "each cell's text and styles, as the table draws them"
    )
