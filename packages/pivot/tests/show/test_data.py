from __future__ import annotations

import inspect
import json
import math
import random
import struct
import sys
import typing
from typing import TYPE_CHECKING

import numpy
import pandas
import pytest

from pivot import loaders
from pivot.registry import PipelineLike, RegistryStageInfo
from pivot.show import data
from pivot.show import selection as selection_module
from pivot.types import (
    ArtifactIdentity,
    ArtifactRef,
    ArtifactTag,
    ChangeType,
    DataDiffResult,
    DataFileFormat,
    OutputFormat,
    RowChange,
    SchemaChange,
)
from tests import deep_input_support, recursion_gc_support

if TYPE_CHECKING:
    from pathlib import Path

    from pivot.compose import Pipeline

# =============================================================================
# Format Detection Tests
# =============================================================================


@pytest.mark.parametrize(
    ("filename", "expected_format"),
    [
        pytest.param("data.csv", DataFileFormat.CSV, id="csv"),
        pytest.param("data.json", DataFileFormat.JSON, id="json"),
        pytest.param("data.jsonl", DataFileFormat.JSONL, id="jsonl"),
        pytest.param("data.parquet", DataFileFormat.UNKNOWN, id="unknown"),
        pytest.param("data.CSV", DataFileFormat.CSV, id="csv_uppercase"),
    ],
)
def test_detect_format(tmp_path: Path, filename: str, expected_format: DataFileFormat) -> None:
    """Format detection correctly identifies file types."""
    path = tmp_path / filename
    assert data.detect_format(path) == expected_format


# =============================================================================
# DataFrame Loading Tests
# =============================================================================


def test_load_dataframe_csv(tmp_path: Path) -> None:
    """Load CSV file as DataFrame."""
    csv_file = tmp_path / "data.csv"
    csv_file.write_text("id,name,value\n1,alice,10\n2,bob,20\n")

    df = data.load_dataframe(csv_file, DataFileFormat.CSV)

    assert len(df) == 2
    assert list(df.columns) == ["id", "name", "value"]
    assert df.iloc[0]["name"] == "alice"


def test_load_dataframe_json(tmp_path: Path) -> None:
    """Load JSON file as DataFrame."""
    json_file = tmp_path / "data.json"
    json_file.write_text(json.dumps([{"id": 1, "name": "alice"}, {"id": 2, "name": "bob"}]))

    df = data.load_dataframe(json_file, DataFileFormat.JSON)

    assert len(df) == 2
    assert "id" in df.columns
    assert "name" in df.columns


def test_load_dataframe_reads_a_json_object_of_plain_values_as_one_record(tmp_path: Path) -> None:
    """A JSON object of plain values, such as a summary, loads as the list holding it does: one
    record. pandas alone reads an object as columns and refuses one of plain values."""
    json_object = tmp_path / "object.json"
    json_object.write_text(json.dumps({"rows": 3, "ok": True, "name": "summary"}))
    json_list = tmp_path / "list.json"
    json_list.write_text(json.dumps([{"rows": 3, "ok": True, "name": "summary"}]))

    df = data.load_dataframe(json_object, DataFileFormat.JSON)

    pandas.testing.assert_frame_equal(df, data.load_dataframe(json_list, DataFileFormat.JSON))
    assert df.to_dict("records") == [{"rows": 3, "ok": True, "name": "summary"}]


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("3", id="number"),
        pytest.param("{not json", id="malformed"),
        pytest.param("[" * 100_000 + "]" * 100_000, id="deeper-than-the-parser"),
    ],
)
def test_load_dataframe_refuses_json_that_is_no_table(tmp_path: Path, text: str) -> None:
    """JSON that holds no table, and is no object of plain values, is refused with pandas' own
    error."""
    json_file = tmp_path / "data.json"
    json_file.write_text(text)

    with pytest.raises(ValueError) as refused:
        data.load_dataframe(json_file, DataFileFormat.JSON)

    assert not isinstance(refused.value, json.JSONDecodeError), refused.value


def test_load_dataframe_reads_every_double_of_a_headerless_jsonl_file_exactly(
    tmp_path: Path,
) -> None:
    """A float, subnormal ones included, is read as the exact double the file holds."""
    rng = random.Random(1901)
    doubles = [5e-324, 1e-310, -2.2250738585072014e-308, 1.7976931348623157e308, 0.1]
    while len(doubles) < 2000:
        [value] = struct.unpack("<d", rng.getrandbits(64).to_bytes(8, "little"))
        if math.isfinite(value):
            doubles.append(value)
    jsonl_file = tmp_path / "doubles.jsonl"
    jsonl_file.write_text("".join(json.dumps({"v": value}) + "\n" for value in doubles))

    read = data.load_dataframe(jsonl_file, DataFileFormat.JSONL)["v"].tolist()

    assert [struct.pack("<d", value) for value in read] == [
        struct.pack("<d", value) for value in doubles
    ], "each double must be read bit for bit"


_VALUES_OLD = (
    '{"acc": 0.3, "date": "2023-01-01", "n": "1.10", "id": "0042", "updated_at": 1700000000}'
)
_VALUES_NEW = (
    '{"acc": 0.30000000000000004, "date": "2023-01-01T00:00:00", "n": "1.1", "id": "0042",'
    ' "updated_at": 1700000000}'
)


_HISTORY_OLD = '{"train": [1, 2, 3], "val": [1, 2]}'
_HISTORY_NEW = '{"train": [1, 2, 3], "val": [1, 3]}'


@pytest.mark.parametrize(
    ("data_format", "old", "new", "key_columns", "columns", "changes"),
    [
        pytest.param(
            DataFileFormat.JSON,
            _VALUES_OLD,
            _VALUES_NEW,
            None,
            ["acc", "date", "n", "id", "updated_at"],
            [(0, json.loads(_VALUES_OLD), json.loads(_VALUES_NEW))],
            id="json-values",
        ),
        pytest.param(
            DataFileFormat.JSONL,
            _VALUES_OLD + "\n",
            _VALUES_NEW + "\n",
            None,
            ["acc", "date", "n", "id", "updated_at"],
            [(0, json.loads(_VALUES_OLD), json.loads(_VALUES_NEW))],
            id="headerless-jsonl-values",
        ),
        *[
            pytest.param(
                DataFileFormat.JSON,
                json.dumps({first: 1, second: 2}),
                json.dumps({first: 1, second: 3}),
                None,
                [first, second],
                [(0, {first: 1, second: 2}, {first: 1, second: 3})],
                id=f"json-keys-{first}-{second}",
            )
            for first, second in [
                ("0.5", "01"),
                ("01", "1"),
                ("nan", "1"),
                ("02134", "007"),
                ("2023-01-01", "2023-01-02"),
            ]
        ],
        pytest.param(
            DataFileFormat.JSON,
            '[{"0.5": 1, "1": 1}]',
            '[{"0.5": 1, "1": 2}]',
            ["0.5"],
            ["0.5", "1"],
            [("[1]", {"0.5": 1, "1": 1}, {"0.5": 1, "1": 2})],
            id="key-named-like-a-number",
        ),
        pytest.param(
            DataFileFormat.JSON,
            '{"accuracy": 0.90, "rows": 3, "warnings": []}',
            '{"accuracy": 0.95, "rows": 3, "warnings": []}',
            None,
            ["accuracy", "rows", "warnings"],
            [
                (
                    0,
                    {"accuracy": 0.9, "rows": 3, "warnings": list[str]()},
                    {"accuracy": 0.95, "rows": 3, "warnings": list[str]()},
                )
            ],
            id="summary-with-empty-list",
        ),
        pytest.param(
            DataFileFormat.JSON,
            '{"accuracy": 0.90, "rows": 3, "warnings": {}}',
            '{"accuracy": 0.95, "rows": 3, "warnings": {}}',
            None,
            ["accuracy", "rows", "warnings"],
            [
                (
                    0,
                    {"accuracy": 0.9, "rows": 3, "warnings": dict[str, str]()},
                    {"accuracy": 0.95, "rows": 3, "warnings": dict[str, str]()},
                )
            ],
            id="summary-with-empty-object",
        ),
        pytest.param(
            DataFileFormat.JSON,
            '{"accuracy": 0.90, "rows": 3, "warnings": ["slow"]}',
            '{"accuracy": 0.95, "rows": 3, "warnings": ["slow"]}',
            None,
            ["accuracy", "rows", "warnings"],
            [
                (
                    0,
                    {"accuracy": 0.9, "rows": 3, "warnings": ["slow"]},
                    {"accuracy": 0.95, "rows": 3, "warnings": ["slow"]},
                )
            ],
            id="summary-with-list",
        ),
        pytest.param(
            DataFileFormat.JSON,
            '{"a": 1, "tags": ["x", "y"]}',
            '{"a": 1, "tags": ["y", "x"]}',
            None,
            ["a", "tags"],
            [(0, {"a": 1, "tags": ["x", "y"]}, {"a": 1, "tags": ["y", "x"]})],
            id="reordered-list-value",
        ),
        pytest.param(
            DataFileFormat.JSON,
            '{"a": [1, 2], "b": [3, 4]}',
            '{"a": [1, 2], "b": [3, 5]}',
            None,
            ["a", "b"],
            [(1, {"a": 2, "b": 4}, {"a": 2, "b": 5})],
            id="control-columns-of-lists",
        ),
        pytest.param(
            DataFileFormat.JSON,
            _HISTORY_OLD,
            _HISTORY_NEW,
            None,
            ["train", "val"],
            [(0, json.loads(_HISTORY_OLD), json.loads(_HISTORY_NEW))],
            id="history-of-unequal-lists",
        ),
        pytest.param(
            DataFileFormat.JSON,
            '{"a": {"x": 1}, "b": {"x": 2}}',
            '{"a": {"x": 1}, "b": {"x": 3}}',
            None,
            ["a", "b"],
            [(0, {"a": 1, "b": 2}, {"a": 1, "b": 3})],
            id="control-columns-of-objects",
        ),
    ],
)
def test_diff_data_files_compares_keys_and_values_as_the_file_holds_them(
    tmp_path: Path,
    data_format: DataFileFormat,
    old: str,
    new: str,
    key_columns: list[str] | None,
    columns: list[str],
    changes: list[tuple[str | int, dict[str, object], dict[str, object]]],
) -> None:
    """No key or value is guessed into another type: a date, a number-like text and a float's
    last digit stay as written, a summary holding a list or object is one record, and an
    object of all lists or all objects is a table of columns, as pandas reads it."""
    old_file = tmp_path / "old"
    new_file = tmp_path / "new"
    old_file.write_text(old)
    new_file.write_text(new)

    result = data.diff_data_files(
        old_file,
        new_file,
        "out",
        data_format=data_format,
        change_type=ChangeType.MODIFIED,
        key_columns=key_columns,
    )

    assert (result["old_cols"], result["new_cols"]) == (columns, columns), result
    assert result["reorder_only"] is False, result
    assert result["row_changes"] == [
        RowChange(key=key, change_type=ChangeType.MODIFIED, old_values=old_row, new_values=new_row)
        for key, old_row, new_row in changes
    ], "each changed value must be shown as the file holds it"


_FINISHED_NS = 1732982400123456789
_METRICS = [{"metric": "loss", "value": 0.5}, {"metric": "finished_ns", "value": _FINISHED_NS}]
_METRICS_LATER = [
    {"metric": "loss", "value": 0.5},
    {"metric": "finished_ns", "value": _FINISHED_NS + 1},
]


def _helper_write_records(path: Path, data_format: DataFileFormat, records: list[object]) -> None:
    if data_format is DataFileFormat.JSON:
        path.write_text(json.dumps(records))
    else:
        path.write_text("".join(json.dumps(record) + "\n" for record in records))


@pytest.mark.parametrize("data_format", [DataFileFormat.JSON, DataFileFormat.JSONL])
@pytest.mark.parametrize(
    ("old", "new", "changes"),
    [
        pytest.param(
            _METRICS,
            _METRICS_LATER,
            [(1, _METRICS[1], _METRICS_LATER[1])],
            id="long-format-metrics",
        ),
        pytest.param(
            [{"x": 1}, {"x": 1.5}],
            [{"x": 2}, {"x": 1.5}],
            [(0, {"x": 1}, {"x": 2})],
            id="int-and-float-in-one-column",
        ),
    ],
)
def test_diff_data_files_keeps_an_int_in_a_column_that_also_holds_a_float(
    tmp_path: Path,
    data_format: DataFileFormat,
    old: list[object],
    new: list[object],
    changes: list[tuple[int, dict[str, object], dict[str, object]]],
) -> None:
    """A column that holds an int and a float keeps each value as written, so the int is not
    shown as a float and an int above 2**53 is not rounded; such a column's dtype is object."""
    old_file = tmp_path / "old"
    new_file = tmp_path / "new"
    _helper_write_records(old_file, data_format, old)
    _helper_write_records(new_file, data_format, new)

    result = data.diff_data_files(
        old_file, new_file, "out", data_format=data_format, change_type=ChangeType.MODIFIED
    )

    assert result["reorder_only"] is False, result
    expected = [
        {"key": key, "change_type": "modified", "old_values": old_row, "new_values": new_row}
        for key, old_row, new_row in changes
    ]
    # Compared as JSON text, so 1.0 for an int 1 fails
    assert json.dumps(result["row_changes"], default=data.json_default, sort_keys=True) == (
        json.dumps(expected, sort_keys=True)
    ), result
    column = list(changes[0][1])[-1]
    assert data.get_schema(new_file, data_format)[column] == "object", (
        "a column of ints and floats keeps the object dtype"
    )


@pytest.mark.parametrize("data_format", [DataFileFormat.JSON, DataFileFormat.JSONL])
def test_diff_data_files_reads_a_reorder_of_ints_and_floats_as_a_reorder(
    tmp_path: Path, data_format: DataFileFormat
) -> None:
    """Records of ints and floats in one column that only changed order read as a reorder."""
    old_file = tmp_path / "old"
    new_file = tmp_path / "new"
    _helper_write_records(old_file, data_format, list(_METRICS))
    _helper_write_records(new_file, data_format, list(reversed(_METRICS)))

    result = data.diff_data_files(
        old_file, new_file, "out", data_format=data_format, change_type=ChangeType.MODIFIED
    )

    assert (result["reorder_only"], result["row_changes"]) == (True, []), result


@pytest.mark.parametrize("data_format", [DataFileFormat.JSON, DataFileFormat.JSONL])
@pytest.mark.parametrize(
    ("old", "new", "key_columns", "changes"),
    [
        pytest.param(
            [{"x": 1}, {"x": True}, {"x": 2}],
            [{"x": True}, {"x": True}, {"x": 2}],
            None,
            [(0, {"x": 1}, {"x": True})],
            id="int-to-true-in-a-mixed-column",
        ),
        pytest.param(
            [{"k": "a", "x": 1}, {"k": "b", "x": True}],
            [{"k": "a", "x": True}, {"k": "b", "x": True}],
            None,
            [(0, {"k": "a", "x": 1}, {"k": "a", "x": True})],
            id="int-to-true-by-position",
        ),
        pytest.param(
            [{"k": "a", "x": 1}, {"k": "b", "x": True}],
            [{"k": "a", "x": True}, {"k": "b", "x": True}],
            ["k"],
            [('["a"]', {"k": "a", "x": 1}, {"k": "a", "x": True})],
            id="int-to-true-by-key",
        ),
        pytest.param(
            [{"n": 3, "v": [1]}],
            [{"n": 3, "v": [True]}],
            None,
            [(0, {"n": 3, "v": [1]}, {"n": 3, "v": [True]})],
            id="int-to-true-in-a-list-cell",
        ),
    ],
)
def test_diff_data_files_tells_a_bool_from_an_int(
    tmp_path: Path,
    data_format: DataFileFormat,
    old: list[object],
    new: list[object],
    key_columns: list[str] | None,
    changes: list[tuple[str | int, dict[str, object], dict[str, object]]],
) -> None:
    """Python's ``True == 1`` does not hide a change from 1 to true, in a column or a list."""
    old_file = tmp_path / "old"
    new_file = tmp_path / "new"
    _helper_write_records(old_file, data_format, old)
    _helper_write_records(new_file, data_format, new)

    result = data.diff_data_files(
        old_file,
        new_file,
        "out",
        data_format=data_format,
        change_type=ChangeType.MODIFIED,
        key_columns=key_columns,
    )

    assert result["reorder_only"] is False, result
    expected = [
        {"key": key, "change_type": "modified", "old_values": old_row, "new_values": new_row}
        for key, old_row, new_row in changes
    ]
    # Compared as JSON text, so true for an int 1 fails
    assert json.dumps(result["row_changes"], default=data.json_default, sort_keys=True) == (
        json.dumps(expected, sort_keys=True)
    ), result


@pytest.mark.parametrize("data_format", [DataFileFormat.JSON, DataFileFormat.JSONL])
def test_diff_data_files_reads_a_reorder_of_ints_and_bools_as_a_reorder(
    tmp_path: Path, data_format: DataFileFormat
) -> None:
    """Ints and bools in one column that only changed order read as a reorder."""
    old_file = tmp_path / "old"
    new_file = tmp_path / "new"
    _helper_write_records(old_file, data_format, [{"x": 1}, {"x": True}, {"x": 2}])
    _helper_write_records(new_file, data_format, [{"x": 2}, {"x": True}, {"x": 1}])

    result = data.diff_data_files(
        old_file, new_file, "out", data_format=data_format, change_type=ChangeType.MODIFIED
    )

    assert (result["reorder_only"], result["row_changes"]) == (True, []), result


def test_diff_data_files_compares_an_int_and_its_float_as_equal(tmp_path: Path) -> None:
    """A CSV column that gains a null turns its ints into floats; 10 and 10.0 stay equal, so
    only the row that changed is reported."""
    old_file = tmp_path / "old.csv"
    new_file = tmp_path / "new.csv"
    old_file.write_text("id,v\n1,10\n2,20\n")
    new_file.write_text("id,v\n1,10\n2,\n")

    result = data.diff_data_files(
        old_file,
        new_file,
        "out.csv",
        data_format=DataFileFormat.CSV,
        change_type=ChangeType.MODIFIED,
    )

    assert [change["key"] for change in result["row_changes"]] == [1], result


@pytest.mark.parametrize("data_format", [DataFileFormat.JSON, DataFileFormat.JSONL])
@pytest.mark.parametrize(
    ("new", "reorder_only"),
    [
        pytest.param([{"x": 1}, {"x": 2.0}], False, id="in-place"),
        pytest.param([{"x": 2.0}, {"x": 1}], True, id="moved"),
    ],
)
def test_diff_data_files_reads_a_type_change_as_a_reorder_only_when_a_row_moved(
    tmp_path: Path, data_format: DataFileFormat, new: list[object], reorder_only: bool
) -> None:
    """Values that only changed type (2 -> 2.0) are the same rows: they read as a reorder only
    when a row moved, and the dtype change shows either way."""
    old_file = tmp_path / "old"
    new_file = tmp_path / "new"
    _helper_write_records(old_file, data_format, [{"x": 1}, {"x": 2}])
    _helper_write_records(new_file, data_format, new)

    result = data.diff_data_files(
        old_file, new_file, "out", data_format=data_format, change_type=ChangeType.MODIFIED
    )

    assert (result["reorder_only"], result["row_changes"]) == (reorder_only, []), result
    summary = data.format_diff_summary(result)
    assert ("REORDER ONLY" in summary) is reorder_only, summary
    assert "~ x: int64 -> object" in summary, summary


def test_get_schema_and_row_count_read_a_json_object_as_one_record(tmp_path: Path) -> None:
    """The summary path reads a JSON object of plain values as one record too."""
    json_file = tmp_path / "summary.json"
    json_file.write_text(json.dumps({"rows": 3, "ok": True}))

    assert data.get_schema(json_file, DataFileFormat.JSON) == {"rows": "int64", "ok": "bool"}, (
        "the object's keys must be the columns"
    )
    assert data.get_row_count(json_file, DataFileFormat.JSON) == 1, "the object must be one row"


def test_load_dataframe_jsonl(tmp_path: Path) -> None:
    """Load JSONL file as DataFrame."""
    jsonl_file = tmp_path / "data.jsonl"
    jsonl_file.write_text('{"id": 1, "name": "alice"}\n{"id": 2, "name": "bob"}\n')

    df = data.load_dataframe(jsonl_file, DataFileFormat.JSONL)

    assert len(df) == 2
    assert df.iloc[0]["name"] == "alice"


def test_dataframe_jsonl_metadata_is_excluded_from_data_readers(tmp_path: Path) -> None:
    jsonl_file = tmp_path / "pivot.jsonl"
    frame = pandas.DataFrame(
        {
            "timestamp": pandas.to_datetime(pandas.Series(["2024-03-04 12:34:56.123456789", None])),
            "value": [1, 2],
        }
    )
    loaders.DataFrameJSONL().save(frame, jsonl_file)

    loaded = data.load_dataframe(jsonl_file, DataFileFormat.JSONL)

    pandas.testing.assert_frame_equal(loaded, frame)
    assert data.get_schema(jsonl_file, DataFileFormat.JSONL) == {
        "timestamp": "datetime64[ns]",
        "value": "int64",
    }
    assert data.get_row_count(jsonl_file, DataFileFormat.JSONL) == 2


def test_dataframe_jsonl_schema_and_count_are_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    jsonl_file = tmp_path / "large.jsonl"
    frame = pandas.DataFrame(
        {
            "timestamp": pandas.to_datetime(pandas.Series(["2024-03-04 12:34:56.123456789"] * 101)),
            "value": list(range(101)),
        }
    )
    loaders.DataFrameJSONL().save(frame, jsonl_file)
    original_load = loaders.DataFrameJSONL.load

    def load_without_full_read(
        self: loaders.DataFrameJSONL, path: Path, *, max_rows: int | None = None
    ) -> pandas.DataFrame:
        if max_rows is None:
            raise AssertionError("schema must not load the full JSONL artifact")
        assert max_rows == 100
        return original_load(self, path, max_rows=max_rows)

    monkeypatch.setattr(loaders.DataFrameJSONL, "load", load_without_full_read)
    assert data.get_schema(jsonl_file, DataFileFormat.JSONL) == {
        "timestamp": "datetime64[ns]",
        "value": "int64",
    }

    def fail_load(*args: object, **kwargs: object) -> pandas.DataFrame:
        raise AssertionError("row count must stream JSONL without loading it")

    monkeypatch.setattr(loaders.DataFrameJSONL, "load", fail_load)
    assert data.get_row_count(jsonl_file, DataFileFormat.JSONL) == 101


def test_load_dataframe_unsupported(tmp_path: Path) -> None:
    """Unsupported format raises DataError."""
    file = tmp_path / "data.parquet"
    file.write_bytes(b"fake parquet data")

    with pytest.raises(data.DataError, match="Unsupported data format"):
        data.load_dataframe(file, DataFileFormat.UNKNOWN)


# =============================================================================
# Schema Tests
# =============================================================================


def test_get_schema_csv(tmp_path: Path) -> None:
    """Get schema from CSV file."""
    csv_file = tmp_path / "data.csv"
    csv_file.write_text("id,name,value\n1,alice,10.5\n2,bob,20.5\n")

    schema = data.get_schema(csv_file, DataFileFormat.CSV)

    assert "id" in schema
    assert "name" in schema
    assert "value" in schema


def test_get_schema_json(tmp_path: Path) -> None:
    """Get schema from JSON file."""
    json_file = tmp_path / "data.json"
    json_file.write_text(json.dumps([{"id": 1, "name": "alice"}]))

    schema = data.get_schema(json_file, DataFileFormat.JSON)

    assert "id" in schema
    assert "name" in schema


def test_get_row_count_csv(tmp_path: Path) -> None:
    """Get row count from CSV without loading all data."""
    csv_file = tmp_path / "data.csv"
    csv_file.write_text("id,name\n1,alice\n2,bob\n3,charlie\n")

    count = data.get_row_count(csv_file, DataFileFormat.CSV)

    assert count == 3


def test_get_row_count_jsonl(tmp_path: Path) -> None:
    """Get row count from JSONL."""
    jsonl_file = tmp_path / "data.jsonl"
    jsonl_file.write_text('{"id": 1}\n{"id": 2}\n')

    count = data.get_row_count(jsonl_file, DataFileFormat.JSONL)

    assert count == 2


# =============================================================================
# Reorder Detection Tests
# =============================================================================


def test_check_reorder_only_same_order() -> None:
    """Same data same order is not reorder-only."""
    old_df = pandas.DataFrame({"id": [1, 2, 3], "name": ["a", "b", "c"]})
    new_df = pandas.DataFrame({"id": [1, 2, 3], "name": ["a", "b", "c"]})

    result = data.check_reorder_only(old_df, new_df)

    assert result is True, "Identical dataframes should be detected"


def test_check_reorder_only_different_order() -> None:
    """Same data different order is reorder-only."""
    old_df = pandas.DataFrame({"id": [1, 2, 3], "name": ["a", "b", "c"]})
    new_df = pandas.DataFrame({"id": [3, 1, 2], "name": ["c", "a", "b"]})

    result = data.check_reorder_only(old_df, new_df)

    assert result is True, "Reordered dataframes should be detected"


def test_check_reorder_only_different_content() -> None:
    """Different content is not reorder-only."""
    old_df = pandas.DataFrame({"id": [1, 2, 3], "name": ["a", "b", "c"]})
    new_df = pandas.DataFrame({"id": [1, 2, 4], "name": ["a", "b", "d"]})

    result = data.check_reorder_only(old_df, new_df)

    assert result is False, "Different content should not be reorder-only"


def test_check_reorder_only_different_shape() -> None:
    """Different shape is not reorder-only."""
    old_df = pandas.DataFrame({"id": [1, 2, 3], "name": ["a", "b", "c"]})
    new_df = pandas.DataFrame({"id": [1, 2], "name": ["a", "b"]})

    result = data.check_reorder_only(old_df, new_df)

    assert result is False, "Different row count should not be reorder-only"


def test_check_reorder_only_different_columns() -> None:
    """Different columns is not reorder-only."""
    old_df = pandas.DataFrame({"id": [1, 2], "name": ["a", "b"]})
    new_df = pandas.DataFrame({"id": [1, 2], "value": [10, 20]})

    result = data.check_reorder_only(old_df, new_df)

    assert result is False, "Different columns should not be reorder-only"


# =============================================================================
# Schema Diff Tests
# =============================================================================


def test_diff_schema_no_changes() -> None:
    """No schema changes returns empty list."""
    old_cols = ["id", "name"]
    new_cols = ["id", "name"]
    old_dtypes = {"id": "int64", "name": "object"}
    new_dtypes = {"id": "int64", "name": "object"}

    changes = data._diff_schema(old_cols, new_cols, old_dtypes, new_dtypes)

    assert changes == []


@pytest.mark.parametrize(
    (
        "old_cols",
        "new_cols",
        "old_dtypes",
        "new_dtypes",
        "expected_col",
        "expected_type",
        "expected_old_dtype",
        "expected_new_dtype",
    ),
    [
        pytest.param(
            ["id", "name"],
            ["id", "name", "value"],
            {"id": "int64", "name": "object"},
            {"id": "int64", "name": "object", "value": "float64"},
            "value",
            "added",
            None,
            "float64",
            id="added_column",
        ),
        pytest.param(
            ["id", "name", "value"],
            ["id", "name"],
            {"id": "int64", "name": "object", "value": "float64"},
            {"id": "int64", "name": "object"},
            "value",
            "removed",
            "float64",
            None,
            id="removed_column",
        ),
        pytest.param(
            ["id", "value"],
            ["id", "value"],
            {"id": "int64", "value": "int64"},
            {"id": "int64", "value": "float64"},
            "value",
            "modified",
            "int64",
            "float64",
            id="modified_dtype",
        ),
    ],
)
def test_diff_schema_change(
    old_cols: list[str],
    new_cols: list[str],
    old_dtypes: dict[str, str],
    new_dtypes: dict[str, str],
    expected_col: str,
    expected_type: str,
    expected_old_dtype: str | None,
    expected_new_dtype: str | None,
) -> None:
    """_diff_schema detects added/removed/modified columns."""
    changes = data._diff_schema(old_cols, new_cols, old_dtypes, new_dtypes)
    assert len(changes) == 1
    assert changes[0]["column"] == expected_col
    assert changes[0]["change_type"] == expected_type
    assert changes[0]["old_dtype"] == expected_old_dtype
    assert changes[0]["new_dtype"] == expected_new_dtype


# =============================================================================
# Row Diff Tests (Key-based)
# =============================================================================


def test_diff_rows_by_key_no_changes() -> None:
    """No row changes with key matching."""
    old_df = pandas.DataFrame({"id": [1, 2], "name": ["alice", "bob"]})
    new_df = pandas.DataFrame({"id": [1, 2], "name": ["alice", "bob"]})

    changes, truncated = data._diff_rows_by_key(
        old_df, new_df, key_columns=["id"], common_cols=["id", "name"], max_rows=100
    )

    assert changes == []
    assert truncated is False


def test_diff_rows_by_key_added() -> None:
    """Added row detected with key matching."""
    old_df = pandas.DataFrame({"id": [1, 2], "name": ["alice", "bob"]})
    new_df = pandas.DataFrame({"id": [1, 2, 3], "name": ["alice", "bob", "charlie"]})

    changes, truncated = data._diff_rows_by_key(
        old_df, new_df, key_columns=["id"], common_cols=["id", "name"], max_rows=100
    )

    assert len(changes) == 1
    assert changes[0]["change_type"] == ChangeType.ADDED
    # Key is JSON-serialized from the row's own values, so an int key reads as an int
    assert changes[0]["key"] == "[3]"


def test_diff_rows_by_key_removed() -> None:
    """Removed row detected with key matching."""
    old_df = pandas.DataFrame({"id": [1, 2, 3], "name": ["alice", "bob", "charlie"]})
    new_df = pandas.DataFrame({"id": [1, 2], "name": ["alice", "bob"]})

    changes, truncated = data._diff_rows_by_key(
        old_df, new_df, key_columns=["id"], common_cols=["id", "name"], max_rows=100
    )

    assert len(changes) == 1
    assert changes[0]["change_type"] == ChangeType.REMOVED
    # Key is JSON-serialized from the row's own values, so an int key reads as an int
    assert changes[0]["key"] == "[3]"


def test_diff_rows_by_key_modified() -> None:
    """Modified row detected with key matching."""
    old_df = pandas.DataFrame({"id": [1, 2], "name": ["alice", "bob"]})
    new_df = pandas.DataFrame({"id": [1, 2], "name": ["alice", "bobby"]})

    changes, truncated = data._diff_rows_by_key(
        old_df, new_df, key_columns=["id"], common_cols=["id", "name"], max_rows=100
    )

    assert len(changes) == 1
    assert changes[0]["change_type"] == "modified"
    assert changes[0]["old_values"] is not None
    assert changes[0]["new_values"] is not None
    assert changes[0]["old_values"]["name"] == "bob"
    assert changes[0]["new_values"]["name"] == "bobby"


def test_diff_rows_by_key_truncated() -> None:
    """Truncation when max_rows exceeded."""
    old_df = pandas.DataFrame({"id": range(100), "value": range(100)})
    new_df = pandas.DataFrame({"id": range(100, 200), "value": range(100, 200)})

    changes, truncated = data._diff_rows_by_key(
        old_df, new_df, key_columns=["id"], common_cols=["id", "value"], max_rows=10
    )

    assert len(changes) == 10
    assert truncated is True


def test_diff_rows_by_key_duplicate_old() -> None:
    """Error when old file has duplicate keys."""
    old_df = pandas.DataFrame({"id": [1, 1, 2], "name": ["a", "b", "c"]})
    new_df = pandas.DataFrame({"id": [1, 2], "name": ["a", "c"]})

    with pytest.raises(data.DataError, match="Duplicate key.*old file"):
        data._diff_rows_by_key(
            old_df, new_df, key_columns=["id"], common_cols=["id", "name"], max_rows=100
        )


def test_diff_rows_by_key_duplicate_new() -> None:
    """Error when new file has duplicate keys."""
    old_df = pandas.DataFrame({"id": [1, 2], "name": ["a", "c"]})
    new_df = pandas.DataFrame({"id": [1, 1, 2], "name": ["a", "b", "c"]})

    with pytest.raises(data.DataError, match="Duplicate key.*new file"):
        data._diff_rows_by_key(
            old_df, new_df, key_columns=["id"], common_cols=["id", "name"], max_rows=100
        )


def test_row_to_dict_with_nan() -> None:
    """NaN values converted to None in row dict."""
    import numpy

    row = pandas.Series({"id": 1, "value": numpy.nan, "name": "test"})
    result = data._row_to_dict(row, ["id", "value", "name"])

    assert result["id"] == 1
    assert result["value"] is None
    assert result["name"] == "test"


# =============================================================================
# Row Diff Tests (Positional)
# =============================================================================


def test_diff_rows_positional_no_changes() -> None:
    """No row changes with positional matching."""
    old_df = pandas.DataFrame({"id": [1, 2], "name": ["alice", "bob"]})
    new_df = pandas.DataFrame({"id": [1, 2], "name": ["alice", "bob"]})

    changes, truncated = data._diff_rows_positional(
        old_df, new_df, common_cols=["id", "name"], max_rows=100
    )

    assert changes == []
    assert truncated is False


def test_diff_rows_positional_added() -> None:
    """Added rows detected with positional matching."""
    old_df = pandas.DataFrame({"id": [1, 2], "name": ["alice", "bob"]})
    new_df = pandas.DataFrame({"id": [1, 2, 3], "name": ["alice", "bob", "charlie"]})

    changes, truncated = data._diff_rows_positional(
        old_df, new_df, common_cols=["id", "name"], max_rows=100
    )

    assert len(changes) == 1
    assert changes[0]["change_type"] == "added"
    assert changes[0]["key"] == 2  # Row index


def test_diff_rows_positional_removed() -> None:
    """Removed rows detected with positional matching."""
    old_df = pandas.DataFrame({"id": [1, 2, 3], "name": ["alice", "bob", "charlie"]})
    new_df = pandas.DataFrame({"id": [1, 2], "name": ["alice", "bob"]})

    changes, truncated = data._diff_rows_positional(
        old_df, new_df, common_cols=["id", "name"], max_rows=100
    )

    assert len(changes) == 1
    assert changes[0]["change_type"] == "removed"
    assert changes[0]["key"] == 2


def test_diff_rows_positional_modified() -> None:
    """Modified rows detected with positional matching."""
    old_df = pandas.DataFrame({"id": [1, 2], "name": ["alice", "bob"]})
    new_df = pandas.DataFrame({"id": [1, 2], "name": ["alice", "bobby"]})

    changes, truncated = data._diff_rows_positional(
        old_df, new_df, common_cols=["id", "name"], max_rows=100
    )

    assert len(changes) == 1
    assert changes[0]["change_type"] == "modified"


def test_diff_rows_positional_truncated() -> None:
    """Truncation when max_rows exceeded in positional diff."""
    old_df = pandas.DataFrame({"id": range(100), "value": range(100)})
    new_df = pandas.DataFrame({"id": range(100, 200), "value": range(100, 200)})

    changes, truncated = data._diff_rows_positional(
        old_df, new_df, common_cols=["id", "value"], max_rows=10
    )

    assert len(changes) == 10
    assert truncated is True


# =============================================================================
# Full Diff Tests
# =============================================================================


def test_diff_data_files_new_file(tmp_path: Path) -> None:
    """Diff with new file (old is None)."""
    new_file = tmp_path / "data.csv"
    new_file.write_text("id,name\n1,alice\n2,bob\n")

    result = data.diff_data_files(
        None, new_file, "data.csv", data_format=DataFileFormat.CSV, change_type=ChangeType.ADDED
    )

    assert result["old_rows"] is None
    assert result["new_rows"] == 2
    assert result["old_cols"] is None
    assert result["new_cols"] is not None
    assert len(result["new_cols"]) == 2
    assert result["summary_only"] is True


def test_diff_data_files_deleted_file(tmp_path: Path) -> None:
    """Diff with deleted file (new is None)."""
    old_file = tmp_path / "data.csv"
    old_file.write_text("id,name\n1,alice\n2,bob\n")

    result = data.diff_data_files(
        old_file, None, "data.csv", data_format=DataFileFormat.CSV, change_type=ChangeType.REMOVED
    )

    assert result["old_rows"] == 2
    assert result["new_rows"] is None
    assert result["summary_only"] is True


@pytest.mark.parametrize(
    ("new_text", "change_type", "new_rows", "new_cols"),
    [
        pytest.param("id\n1\n2\n3\n", ChangeType.MODIFIED, 3, ["id"], id="modified"),
        pytest.param(None, ChangeType.REMOVED, None, None, id="removed"),
    ],
)
def test_diff_data_files_reports_an_unreadable_old_side_as_unknown(
    tmp_path: Path,
    new_text: str | None,
    change_type: ChangeType,
    new_rows: int | None,
    new_cols: list[str] | None,
) -> None:
    """An old side that exists but could not be read keeps its change type, with unknown
    counts and no schema changes, and its text summary says the HEAD rows are unknown."""
    new_file = None
    if new_text is not None:
        new_file = tmp_path / "data.csv"
        new_file.write_text(new_text)

    result = data.diff_data_files(
        None, new_file, "data.csv", data_format=DataFileFormat.CSV, change_type=change_type
    )

    assert result["change_type"] == change_type
    assert (result["old_rows"], result["new_rows"]) == (None, new_rows)
    assert (result["old_cols"], result["new_cols"]) == (None, new_cols)
    assert result["schema_changes"] == []
    rows_line = "  Rows: unknown -> 3" if new_rows else "  Rows: unknown (removed)"
    assert data.format_diff_summary(result) == f"data.csv:\n{rows_line}"


def test_diff_data_files_reorder_only(tmp_path: Path) -> None:
    """Detect reorder-only diff."""
    old_file = tmp_path / "old.csv"
    new_file = tmp_path / "new.csv"
    old_file.write_text("id,name\n1,alice\n2,bob\n3,charlie\n")
    new_file.write_text("id,name\n3,charlie\n1,alice\n2,bob\n")

    result = data.diff_data_files(
        old_file,
        new_file,
        "data.csv",
        data_format=DataFileFormat.CSV,
        change_type=ChangeType.MODIFIED,
    )

    assert result["reorder_only"] is True
    assert result["row_changes"] == []


def test_diff_data_files_with_key(tmp_path: Path) -> None:
    """Diff using key columns."""
    old_file = tmp_path / "old.csv"
    new_file = tmp_path / "new.csv"
    old_file.write_text("id,name\n1,alice\n2,bob\n")
    new_file.write_text("id,name\n1,alice\n2,bobby\n")

    result = data.diff_data_files(
        old_file,
        new_file,
        "data.csv",
        data_format=DataFileFormat.CSV,
        change_type=ChangeType.MODIFIED,
        key_columns=["id"],
    )

    assert result["reorder_only"] is False
    assert len(result["row_changes"]) == 1
    assert result["row_changes"][0]["change_type"] == "modified"


def test_diff_data_files_missing_key_column_old(tmp_path: Path) -> None:
    """Error when key column missing in old file."""
    old_file = tmp_path / "old.csv"
    new_file = tmp_path / "new.csv"
    old_file.write_text("id,name\n1,alice\n")
    new_file.write_text("id,name,extra\n1,alice,x\n")

    with pytest.raises(data.DataError, match="Key column.*not in old file"):
        data.diff_data_files(
            old_file,
            new_file,
            "data.csv",
            data_format=DataFileFormat.CSV,
            change_type=ChangeType.MODIFIED,
            key_columns=["extra"],
        )


def test_diff_data_files_missing_key_column_new(tmp_path: Path) -> None:
    """Error when key column missing in new file."""
    old_file = tmp_path / "old.csv"
    new_file = tmp_path / "new.csv"
    old_file.write_text("id,name,extra\n1,alice,x\n")
    new_file.write_text("id,name\n1,alice\n")

    with pytest.raises(data.DataError, match="Key column.*not in new file"):
        data.diff_data_files(
            old_file,
            new_file,
            "data.csv",
            data_format=DataFileFormat.CSV,
            change_type=ChangeType.MODIFIED,
            key_columns=["extra"],
        )


def test_diff_data_files_large_file_summary_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Large files without key columns return summary-only result."""
    old_file = tmp_path / "old.csv"
    new_file = tmp_path / "new.csv"
    old_file.write_text("id,name\n1,alice\n2,bob\n")
    new_file.write_text("id,name,age\n1,alice,30\n")

    # Monkeypatch the size threshold to trigger large file path
    monkeypatch.setattr(data, "_MAX_IN_MEMORY_SIZE", 1)

    result = data.diff_data_files(
        old_file,
        new_file,
        "data.csv",
        data_format=DataFileFormat.CSV,
        change_type=ChangeType.MODIFIED,
        key_columns=None,
    )

    assert result["summary_only"] is True
    assert result["row_changes"] == []
    assert result["old_rows"] == 2
    assert result["new_rows"] == 1
    assert result["old_cols"] == ["id", "name"]
    assert result["new_cols"] == ["id", "name", "age"]
    assert len(result["schema_changes"]) == 1
    assert result["schema_changes"][0]["column"] == "age"
    assert result["schema_changes"][0]["change_type"] == ChangeType.ADDED


def test_diff_data_files_summarises_large_json_objects_as_one_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Past the in-memory size, two JSON objects of plain values are summarised as one record
    each, with their keys as columns."""
    old_file = tmp_path / "old.json"
    new_file = tmp_path / "new.json"
    old_file.write_text(json.dumps({"rows": 3, "ok": True}))
    new_file.write_text(json.dumps({"rows": 4, "ok": True}))
    monkeypatch.setattr(data, "_MAX_IN_MEMORY_SIZE", 1)

    result = data.diff_data_files(
        old_file,
        new_file,
        "summary.json",
        data_format=DataFileFormat.JSON,
        change_type=ChangeType.MODIFIED,
    )

    assert result["summary_only"] is True
    assert (result["old_cols"], result["new_cols"]) == (["rows", "ok"], ["rows", "ok"])
    assert (result["old_rows"], result["new_rows"]) == (1, 1)


@pytest.mark.parametrize(
    ("limit", "summary_only"),
    [
        pytest.param(100 * 1024 * 1024, False, id="in-memory"),
        pytest.param(1, True, id="summary"),
    ],
)
def test_diff_data_files_reads_both_sides_in_the_format_it_is_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: int, summary_only: bool
) -> None:
    """A plain JSONL output is written as .dat, and its HEAD side is restored to a temp file
    with that suffix, so the caller's format, not either path, decides how both are read."""
    old_file = tmp_path / "old.dat"
    new_file = tmp_path / "new.dat"
    old_file.write_text('{"id": 1, "name": "alice"}\n')
    new_file.write_text('{"id": 1, "name": "alice"}\n{"id": 2, "name": "bob"}\n')
    monkeypatch.setattr(data, "_MAX_IN_MEMORY_SIZE", limit)

    result = data.diff_data_files(
        old_file,
        new_file,
        "data/p/lines.dat",
        data_format=DataFileFormat.JSONL,
        change_type=ChangeType.MODIFIED,
    )

    assert (result["old_rows"], result["new_rows"]) == (1, 2)
    assert result["new_cols"] == ["id", "name"]
    assert result["summary_only"] is summary_only


@pytest.mark.parametrize(
    ("key_columns", "key"),
    [pytest.param(None, 0, id="positional"), pytest.param(["id"], "[1]", id="by-key")],
)
@pytest.mark.parametrize(
    ("old_tags", "new_tags"),
    [
        pytest.param(["a", "b"], ["a", "c"], id="lists"),
        pytest.param([], ["a"], id="empty-list"),
        pytest.param([None], ["a"], id="list-holding-null"),
    ],
)
def test_diff_data_files_compares_list_values_as_values(
    tmp_path: Path,
    key_columns: list[str] | None,
    key: str | int,
    old_tags: list[str | None],
    new_tags: list[str],
) -> None:
    """A JSONL record may hold a list; the diff shows it as it is, not tested as a missing value."""
    old_file = tmp_path / "old.dat"
    new_file = tmp_path / "new.dat"
    loaders.JSONL().save([{"id": 1, "tags": old_tags}], old_file)
    loaders.JSONL().save([{"id": 1, "tags": new_tags}], new_file)

    result = data.diff_data_files(
        old_file,
        new_file,
        "data/p/lines.dat",
        data_format=DataFileFormat.JSONL,
        change_type=ChangeType.MODIFIED,
        key_columns=key_columns,
    )

    assert result["row_changes"] == [
        RowChange(
            key=key,
            change_type=ChangeType.MODIFIED,
            old_values={"id": 1, "tags": old_tags},
            new_values={"id": 1, "tags": new_tags},
        )
    ], "each side's list must be shown as written"


def test_diff_data_files_keys_rows_by_a_column_of_lists(tmp_path: Path) -> None:
    """A key column may hold lists, an empty one too; each is a key, not tested as a missing
    value."""
    old_file = tmp_path / "old.dat"
    new_file = tmp_path / "new.dat"
    loaders.JSONL().save([{"tags": ["a", "b"], "v": 1}, {"tags": [], "v": 2}], old_file)
    loaders.JSONL().save([{"tags": ["a", "b"], "v": 3}, {"tags": [], "v": 2}], new_file)

    result = data.diff_data_files(
        old_file,
        new_file,
        "data/p/lines.dat",
        data_format=DataFileFormat.JSONL,
        change_type=ChangeType.MODIFIED,
        key_columns=["tags"],
    )

    assert result["row_changes"] == [
        RowChange(
            key='[["a", "b"]]',
            change_type=ChangeType.MODIFIED,
            old_values={"tags": ["a", "b"], "v": 1},
            new_values={"tags": ["a", "b"], "v": 3},
        )
    ], result


@pytest.mark.parametrize(
    ("loader", "data_format", "old", "new"),
    [
        pytest.param(
            loaders.JSON[object](),
            DataFileFormat.JSON,
            {"2023": 5, "2024": 7},
            {"2023": 5, "2024": 8},
            id="json-object",
        ),
        pytest.param(
            loaders.JSONL(),
            DataFileFormat.JSONL,
            [{"2023": 5, "2024": 7}],
            [{"2023": 5, "2024": 8}],
            id="plain-jsonl",
        ),
        pytest.param(
            loaders.DataFrameJSONL(),
            DataFileFormat.JSONL,
            pandas.DataFrame({2023: [5], 2024: [7]}),
            pandas.DataFrame({2023: [5], 2024: [8]}),
            id="dataframe-int-labels",
        ),
    ],
)
def test_diff_data_files_names_number_like_columns_by_their_text(
    tmp_path: Path,
    loader: loaders.Writer[object],
    data_format: DataFileFormat,
    old: object,
    new: object,
) -> None:
    """A column named like a number, such as a year key that pandas reads as an int, is
    compared and shown under its text."""
    old_file = tmp_path / "old"
    new_file = tmp_path / "new"
    loader.save(old, old_file)
    loader.save(new, new_file)

    result = data.diff_data_files(
        old_file, new_file, "counts", data_format=data_format, change_type=ChangeType.MODIFIED
    )

    assert result["new_cols"] == ["2023", "2024"], result
    assert result["row_changes"] == [
        RowChange(
            key=0,
            change_type=ChangeType.MODIFIED,
            old_values={"2023": 5, "2024": 7},
            new_values={"2023": 5, "2024": 8},
        )
    ], "each changed value must be shown under its column's text"


def test_diff_data_files_positional_diff(tmp_path: Path) -> None:
    """Positional diff when no key columns specified."""
    old_file = tmp_path / "old.csv"
    new_file = tmp_path / "new.csv"
    old_file.write_text("id,name\n1,alice\n2,bob\n")
    new_file.write_text("id,name\n1,alice\n2,bobby\n3,carol\n")

    result = data.diff_data_files(
        old_file,
        new_file,
        "data.csv",
        data_format=DataFileFormat.CSV,
        change_type=ChangeType.MODIFIED,
        key_columns=None,
    )

    assert result["reorder_only"] is False
    assert result["summary_only"] is False
    # Row 2 modified (bob -> bobby), row 3 added
    assert len(result["row_changes"]) == 2
    changes_by_key = {c["key"]: c for c in result["row_changes"]}
    assert changes_by_key[1]["change_type"] == ChangeType.MODIFIED
    assert changes_by_key[2]["change_type"] == ChangeType.ADDED


def test_diff_data_files_positional_truncation(tmp_path: Path) -> None:
    """Positional diff truncates at max_rows."""
    old_file = tmp_path / "old.csv"
    new_file = tmp_path / "new.csv"
    # Create files with many different rows
    old_file.write_text("id,name\n1,a\n2,b\n3,c\n4,d\n5,e\n")
    new_file.write_text("id,name\n1,x\n2,y\n3,z\n4,w\n5,v\n")

    result = data.diff_data_files(
        old_file,
        new_file,
        "data.csv",
        data_format=DataFileFormat.CSV,
        change_type=ChangeType.MODIFIED,
        key_columns=None,
        max_rows=2,
    )

    assert result["truncated"] is True
    # Should only have 2 changes due to max_rows
    assert len(result["row_changes"]) == 2


# =============================================================================
# Hash Diff Tests
# =============================================================================


def test_diff_data_hashes_no_changes() -> None:
    """No changes when hashes match."""
    old = {"data.csv": "abc123"}
    new = {"data.csv": "abc123"}

    result = data.diff_data_hashes(old, new)

    assert result == []


@pytest.mark.parametrize(
    ("old_hashes", "new_hashes", "expected_change_type", "expected_old", "expected_new"),
    [
        pytest.param(
            {"data.csv": "abc123"},
            {"data.csv": "def456"},
            "modified",
            "abc123",
            "def456",
            id="modified",
        ),
        pytest.param({}, {"data.csv": "abc123"}, "added", None, "abc123", id="added"),
        pytest.param({"data.csv": "abc123"}, {}, "removed", "abc123", None, id="removed"),
    ],
)
def test_diff_data_hashes_change(
    old_hashes: dict[str, str | None],
    new_hashes: dict[str, str | None],
    expected_change_type: str,
    expected_old: str | None,
    expected_new: str | None,
) -> None:
    """diff_data_hashes detects added/modified/removed files."""
    result = data.diff_data_hashes(old_hashes, new_hashes)
    assert len(result) == 1
    assert result[0]["change_type"] == expected_change_type
    if expected_old is not None:
        assert result[0]["old_hash"] == expected_old
    if expected_new is not None:
        assert result[0]["new_hash"] == expected_new


# =============================================================================
# Workspace Selection Tests
# =============================================================================


def _select(targets: list[str]) -> selection_module.DataSelection:
    selection = selection_module.select_data_files(targets)
    assert selection is not None
    return selection


def test_select_data_files_hashes_a_workspace_output(
    mock_discovery: PipelineLike, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A registered data output present in the workspace is hashed and its file recorded."""
    _register_csv_stage(mock_discovery)
    _mock_head_lock(monkeypatch, None)
    output = mock_discovery.root / "data" / "process_data.csv"
    output.parent.mkdir(parents=True)
    output.write_text("id,name\n1,alice\n")

    selection = _select(["process_data"])

    assert len(selection["workspace_hashes"]["data/process_data.csv"]) == 16  # xxhash64 hex
    assert selection["workspace_paths"] == {"data/process_data.csv": output}


def test_select_data_files_hashes_stage_outputs_in_the_resolved_state_dir(
    mock_discovery: PipelineLike, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The diff fallback is the configured state directory, never a hard-coded `.pivot`."""
    _register_csv_stage(mock_discovery)
    _mock_head_lock(monkeypatch, None)
    output = mock_discovery.root / "data" / "process_data.csv"
    output.parent.mkdir(parents=True)
    output.write_text("id,name\n1,alice\n")
    resolved = mock_discovery.root / ".state"
    seen = list[object]()

    def hash_in(state_dir: object, hasher: typing.Any) -> object:
        seen.append(state_dir)
        return hasher(None, [])

    monkeypatch.setattr("pivot.config.locate_state_dir", lambda: resolved)
    monkeypatch.setattr("pivot.storage.cache.hash_read_only", hash_in)

    _ = _select(["process_data"])

    assert seen == [resolved]


def test_select_data_files_leaves_a_missing_workspace_output_absent(
    mock_discovery: PipelineLike, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A registered output missing from the workspace has no workspace hash and no path."""
    _register_csv_stage(mock_discovery)
    _mock_head_lock(monkeypatch, None)

    selection = _select(["data/process_data.csv"])

    assert selection["head_hashes"] == {"data/process_data.csv": None}
    assert selection["workspace_hashes"] == {}
    assert selection["workspace_paths"] == {}


def test_select_data_files_expands_a_path_directory_output(
    mock_discovery: PipelineLike, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A directory output contributes a hash for each data file, not one for the directory."""
    _register_stage(
        mock_discovery,
        "results",
        [_ref("results", None, ArtifactTag.DATA, loaders.PathOnly())],
    )
    _mock_head_lock(monkeypatch, None)
    directory = mock_discovery.root / "data" / "results.dat"
    directory.mkdir(parents=True)
    (directory / "one.csv").write_text("id\n1\n")
    (directory / "notes.yaml").write_text("n: 1\n")

    selection = _select(["."])

    assert list(selection["workspace_hashes"]) == ["data/results.dat/one.csv"]


def test_select_data_files_gives_each_path_the_format_its_output_is_read_in(
    mock_discovery: PipelineLike, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file output's format is its loader's, also when its path names none (a plain JSONL
    output is written as .dat); a directory output's member takes its own extension's."""
    _register_stage(
        mock_discovery, "lines", [_ref("lines", None, ArtifactTag.DATA, loaders.JSONL())]
    )
    _register_stage(
        mock_discovery,
        "results",
        [_ref("results", None, ArtifactTag.DATA, loaders.PathOnly())],
    )
    _mock_head_lock(monkeypatch, None)
    lines = mock_discovery.root / "data" / "lines.dat"
    lines.parent.mkdir(parents=True)
    lines.write_text('{"id": 1}\n')
    directory = mock_discovery.root / "data" / "results.dat"
    directory.mkdir()
    (directory / "one.csv").write_text("id\n1\n")

    selection = _select(["."])

    assert selection["formats"] == {
        "data/lines.dat": DataFileFormat.JSONL,
        "data/results.dat/one.csv": DataFileFormat.CSV,
    }


def test_select_data_files_warns_about_a_target_that_names_no_output(
    mock_discovery: PipelineLike,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A path that is no stage output is named in a warning and not compared."""
    _register_csv_stage(mock_discovery)
    _mock_head_lock(monkeypatch, None)
    (mock_discovery.root / "loose.csv").write_text("id\n1\n")

    selection = _select(["loose.csv"])

    assert selection["head_hashes"] == {}
    assert selection["workspace_hashes"] == {}
    assert "No CSV, JSON or JSONL stage output matches 'loose.csv'" in caplog.text


# =============================================================================
# Formatting Tests
# =============================================================================


def test_format_diff_summary_basic(tmp_path: Path) -> None:
    """Format basic diff summary."""
    result = DataDiffResult(
        path="data.csv",
        change_type=ChangeType.MODIFIED,
        old_rows=100,
        new_rows=110,
        old_cols=["id", "name"],
        new_cols=["id", "name", "value"],
        schema_changes=[
            SchemaChange(
                column="value", old_dtype=None, new_dtype="float64", change_type=ChangeType.ADDED
            )
        ],
        row_changes=[],
        reorder_only=False,
        truncated=False,
        summary_only=True,
    )

    output = data.format_diff_summary(result)

    assert "data.csv" in output
    assert "100" in output
    assert "110" in output
    assert "value" in output
    assert "float64" in output


def test_format_diff_summary_reorder_only() -> None:
    """Format reorder-only summary."""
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

    output = data.format_diff_summary(result)

    assert "REORDER ONLY" in output
    assert "Same content, different row order" in output


def test_format_diff_table_json() -> None:
    """JSON output format."""
    diffs = [
        DataDiffResult(
            path="data.csv",
            change_type=ChangeType.MODIFIED,
            old_rows=10,
            new_rows=10,
            old_cols=["id"],
            new_cols=["id"],
            schema_changes=[],
            row_changes=[],
            reorder_only=True,
            truncated=False,
            summary_only=False,
        )
    ]

    output = data.format_diff_table(diffs, OutputFormat.JSON)

    parsed = json.loads(output)
    assert len(parsed) == 1
    assert parsed[0]["reorder_only"] is True


def test_format_diff_table_empty() -> None:
    """Empty diff list shows no changes."""
    output = data.format_diff_table([], None)
    assert "No data file changes" in output


def test_format_diff_table_plain_output() -> None:
    """Plain output shows summaries for each diff."""
    diffs = [
        DataDiffResult(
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
        ),
        DataDiffResult(
            path="train.csv",
            change_type=ChangeType.MODIFIED,
            old_rows=50,
            new_rows=50,
            old_cols=["x", "y"],
            new_cols=["x", "y"],
            schema_changes=[],
            row_changes=[],
            reorder_only=True,
            truncated=False,
            summary_only=False,
        ),
    ]

    output = data.format_diff_table(diffs, None)

    # Should contain summaries for both files
    assert "data.csv" in output
    assert "train.csv" in output
    assert "100" in output
    assert "150" in output
    assert "REORDER ONLY" in output


def test_format_row_changes_table() -> None:
    """Format row changes as table."""
    changes = [
        RowChange(
            key="1",
            change_type=ChangeType.ADDED,
            old_values=None,
            new_values={"id": 1, "name": "alice"},
        ),
        RowChange(
            key="2",
            change_type=ChangeType.MODIFIED,
            old_values={"id": 2, "name": "bob"},
            new_values={"id": 2, "name": "bobby"},
        ),
    ]

    output = data.format_row_changes_table(changes, columns=["id", "name"], output_format=None)

    assert "+" in output
    assert "~" in output
    assert "alice" in output
    assert "bobby" in output


# =============================================================================
# Cache Restore Tests
# =============================================================================


def test_restore_data_from_cache(
    tmp_path: Path,
    set_project_root: Path,
) -> None:
    """Restore data file from cache."""
    # Use valid 16-character xxhash64 format (hash validation requires it)
    file_hash = "abc1234567890def"
    cache_dir = tmp_path / ".pivot" / "cache" / "files" / file_hash[:2]
    cache_dir.mkdir(parents=True)
    cached_file = cache_dir / file_hash[2:]
    cached_file.write_text("id,name\n1,alice\n")

    temp_path = data.restore_data_from_cache("data.csv", file_hash)

    assert temp_path is not None
    assert temp_path.exists()
    assert temp_path.read_text() == "id,name\n1,alice\n"
    temp_path.unlink()  # Cleanup


def test_restore_data_from_cache_not_found(
    tmp_path: Path,
    set_project_root: Path,
) -> None:
    """Return None when cache file not found."""
    # Use valid hash format, but file doesn't exist
    result = data.restore_data_from_cache("data.csv", "0123456789abcdef")
    assert result is None


def test_restore_data_from_cache_invalid_hash(
    tmp_path: Path,
    set_project_root: Path,
) -> None:
    """Return None when hash format is invalid (security check)."""
    # Invalid: too short
    assert data.restore_data_from_cache("data.csv", "abc123") is None
    # Invalid: contains path traversal attempt
    assert data.restore_data_from_cache("data.csv", "../../../etc/pass") is None
    # Invalid: contains non-hex characters
    assert data.restore_data_from_cache("data.csv", "abc123ghijklmnop") is None


def test_restore_data_from_cache_symlink_blocked(
    tmp_path: Path,
    set_project_root: Path,
) -> None:
    """Return None when cached file is a symlink (security check)."""
    file_hash = "abc1234567890def"
    cache_dir = tmp_path / ".pivot" / "cache" / "files" / file_hash[:2]
    cache_dir.mkdir(parents=True)

    # Create a real file and a symlink to it
    real_file = tmp_path / "real_file.csv"
    real_file.write_text("id,name\n1,alice\n")
    symlink_file = cache_dir / file_hash[2:]
    symlink_file.symlink_to(real_file)

    # Should return None because it's a symlink
    result = data.restore_data_from_cache("data.csv", file_hash)
    assert result is None


# =============================================================================
# JSON encoding of diff values
# =============================================================================


def test_json_default_integer() -> None:
    """Encode numpy integer types."""
    import numpy

    result = json.dumps({"value": numpy.int64(42)}, default=data.json_default)
    assert json.loads(result) == {"value": 42}


def test_json_default_floating() -> None:
    """Encode numpy floating types (float32 needs the default, float64 is native)."""
    import numpy

    # numpy.float32 needs the default (numpy.float64 serializes natively)
    result = json.dumps({"value": numpy.float32(3.14)}, default=data.json_default)
    parsed = json.loads(result)
    assert abs(parsed["value"] - 3.14) < 0.001


def test_json_default_bool() -> None:
    """Encode numpy boolean types."""
    import numpy

    result = json.dumps({"value": numpy.bool_(True)}, default=data.json_default)
    assert json.loads(result) == {"value": True}


def test_json_default_array() -> None:
    """Encode numpy arrays."""
    import numpy

    result = json.dumps({"value": numpy.array([1, 2, 3])}, default=data.json_default)
    assert json.loads(result) == {"value": [1, 2, 3]}


def test_json_default_timestamp() -> None:
    """Encode pandas Timestamp."""
    result = json.dumps({"value": pandas.Timestamp("2024-01-01")}, default=data.json_default)
    parsed = json.loads(result)
    assert "2024-01-01" in parsed["value"]


def test_json_default_timedelta() -> None:
    """Encode pandas Timedelta."""
    result = json.dumps({"value": pandas.Timedelta(days=1)}, default=data.json_default)
    parsed = json.loads(result)
    assert "1 day" in parsed["value"]


def test_json_default_pandas_na() -> None:
    """Encode pandas.NA as None."""
    result = json.dumps({"value": pandas.NA}, default=data.json_default)
    assert json.loads(result) == {"value": None}


def test_json_default_nat() -> None:
    """Encode NaT as None."""
    result = json.dumps({"value": pandas.NaT}, default=data.json_default)
    assert json.loads(result) == {"value": None}


# =============================================================================
# Row Count Edge Cases
# =============================================================================


def test_get_row_count_json(tmp_path: Path) -> None:
    """Get row count from JSON file (needs full load)."""
    json_file = tmp_path / "data.json"
    json_file.write_text(json.dumps([{"id": 1}, {"id": 2}, {"id": 3}]))

    count = data.get_row_count(json_file, DataFileFormat.JSON)

    assert count == 3


def test_get_row_count_csv_empty(tmp_path: Path) -> None:
    """Empty CSV returns 0 rows."""
    csv_file = tmp_path / "data.csv"
    csv_file.write_text("")

    count = data.get_row_count(csv_file, DataFileFormat.CSV)

    assert count == 0


def test_get_row_count_csv_header_only(tmp_path: Path) -> None:
    """CSV with header only returns 0 rows."""
    csv_file = tmp_path / "data.csv"
    csv_file.write_text("id,name\n")

    count = data.get_row_count(csv_file, DataFileFormat.CSV)

    assert count == 0


def test_get_row_count_csv_embedded_newlines(tmp_path: Path) -> None:
    """CSV with embedded newlines in quoted fields counts correctly."""
    csv_file = tmp_path / "data.csv"
    csv_file.write_text('id,note\n1,"line1\nline2"\n2,"simple"\n')

    count = data.get_row_count(csv_file, DataFileFormat.CSV)

    assert count == 2, "Embedded newlines should not inflate row count"


# =============================================================================
# Reorder Detection Edge Cases
# =============================================================================


def test_check_reorder_only_unsortable_with_counter() -> None:
    """Unsortable columns use Counter fallback."""
    # Create dataframes with mixed types that can't be sorted but can be hashed
    old_df = pandas.DataFrame({"id": [1, 2], "name": ["a", "b"]})
    new_df = pandas.DataFrame({"id": [2, 1], "name": ["b", "a"]})

    # This should work via Counter fallback if sort fails
    result = data.check_reorder_only(old_df, new_df)
    assert result is True


def test_check_reorder_only_reads_rows_with_list_cells_as_a_reorder() -> None:
    """Rows whose cells hold lists, as JSON records may, compare by value, so a reorder of them
    is a reorder."""
    old_df = pandas.DataFrame({"id": [1, 2], "data": [[1, 2], [3, 4]]})
    new_df = pandas.DataFrame({"id": [2, 1], "data": [[3, 4], [1, 2]]})

    assert data.check_reorder_only(old_df, new_df) is True


def test_check_reorder_only_unhashable_returns_false() -> None:
    """A cell with no comparable form, such as an array, returns False."""
    old_df = pandas.DataFrame({"id": [1, 2], "data": [numpy.array([1, 2]), numpy.array([3])]})
    new_df = pandas.DataFrame({"id": [2, 1], "data": [numpy.array([3]), numpy.array([1, 2])]})

    assert data.check_reorder_only(old_df, new_df) is False


def test_check_reorder_only_tells_a_bool_column_from_an_int_column() -> None:
    """A bool column is not an int column of the same values in another order."""
    old_df = pandas.DataFrame({"x": [1, 0]})
    new_df = pandas.DataFrame({"x": [False, True]})

    assert data.check_reorder_only(old_df, new_df) is False


def test_check_reorder_only_reads_a_reorder_of_missing_values_as_a_reorder() -> None:
    """NaN, None and NaT are each one missing value, so rows that hold them can move."""
    old_df = pandas.DataFrame(
        {
            "id": [1, 2],
            "v": [0.5, numpy.nan],
            "s": [None, "x"],
            "t": pandas.to_datetime(pandas.Series(["2024-01-01", None])),
        }
    )
    new_df = pandas.DataFrame(
        {
            "id": [2, 1],
            "v": [numpy.nan, 0.5],
            "s": ["x", numpy.nan],
            "t": pandas.to_datetime(pandas.Series([None, "2024-01-01"])),
        }
    )

    assert data.check_reorder_only(old_df, new_df) is True


# =============================================================================
# Format Summary Edge Cases
# =============================================================================


def test_format_diff_summary_removed_file() -> None:
    """Format summary for removed file."""
    result = DataDiffResult(
        path="data.csv",
        change_type=ChangeType.REMOVED,
        old_rows=50,
        new_rows=None,
        old_cols=["id", "name"],
        new_cols=None,
        schema_changes=[],
        row_changes=[],
        reorder_only=False,
        truncated=False,
        summary_only=True,
    )

    output = data.format_diff_summary(result)

    assert "50" in output
    assert "(removed)" in output


def test_format_diff_summary_added_file() -> None:
    """Format summary for added file."""
    result = DataDiffResult(
        path="data.csv",
        change_type=ChangeType.ADDED,
        old_rows=None,
        new_rows=100,
        old_cols=None,
        new_cols=["id", "name"],
        schema_changes=[],
        row_changes=[],
        reorder_only=False,
        truncated=False,
        summary_only=True,
    )

    output = data.format_diff_summary(result)

    assert "100" in output
    assert "(added)" in output


def test_format_diff_summary_with_schema_changes() -> None:
    """Format summary with various schema changes."""
    result = DataDiffResult(
        path="data.csv",
        change_type=ChangeType.MODIFIED,
        old_rows=100,
        new_rows=100,
        old_cols=["id", "old_col", "modified_col"],
        new_cols=["id", "new_col", "modified_col"],
        schema_changes=[
            SchemaChange(
                column="new_col", old_dtype=None, new_dtype="int64", change_type=ChangeType.ADDED
            ),
            SchemaChange(
                column="old_col",
                old_dtype="float64",
                new_dtype=None,
                change_type=ChangeType.REMOVED,
            ),
            SchemaChange(
                column="modified_col",
                old_dtype="int64",
                new_dtype="float64",
                change_type=ChangeType.MODIFIED,
            ),
        ],
        row_changes=[],
        reorder_only=False,
        truncated=False,
        summary_only=False,
    )

    output = data.format_diff_summary(result)

    assert "+" in output and "new_col" in output
    assert "-" in output and "old_col" in output
    assert "~" in output and "modified_col" in output


def test_format_diff_summary_with_row_changes() -> None:
    """Format summary with row changes."""
    result = DataDiffResult(
        path="data.csv",
        change_type=ChangeType.MODIFIED,
        old_rows=100,
        new_rows=105,
        old_cols=["id", "name"],
        new_cols=["id", "name"],
        schema_changes=[],
        row_changes=[
            RowChange(key="1", change_type=ChangeType.ADDED, old_values=None, new_values={}),
            RowChange(key="2", change_type=ChangeType.ADDED, old_values=None, new_values={}),
            RowChange(key="3", change_type=ChangeType.REMOVED, old_values={}, new_values=None),
            RowChange(key="4", change_type=ChangeType.MODIFIED, old_values={}, new_values={}),
        ],
        reorder_only=False,
        truncated=True,
        summary_only=False,
    )

    output = data.format_diff_summary(result)

    assert "+2 added" in output
    assert "-1 removed" in output
    assert "~1 modified" in output
    assert "(truncated)" in output


# =============================================================================
# Format Row Changes Table Tests
# =============================================================================


def test_format_row_changes_table_json() -> None:
    """Format row changes as JSON."""
    changes = [
        RowChange(
            key="1",
            change_type=ChangeType.ADDED,
            old_values=None,
            new_values={"id": 1, "name": "alice"},
        ),
    ]

    output = data.format_row_changes_table(
        changes, columns=["id", "name"], output_format=OutputFormat.JSON
    )

    parsed = json.loads(output)
    assert len(parsed) == 1
    assert parsed[0]["key"] == "1"


def test_format_row_changes_table_empty() -> None:
    """Format empty row changes."""
    output = data.format_row_changes_table([], columns=["id"], output_format=None)
    assert "No row changes" in output


def test_format_row_changes_table_removed_row() -> None:
    """Format table with removed row shows old values."""
    changes = [
        RowChange(
            key="1",
            change_type=ChangeType.REMOVED,
            old_values={"id": 1, "name": "alice"},
            new_values=None,
        ),
    ]

    output = data.format_row_changes_table(changes, columns=["id", "name"], output_format=None)

    assert "-" in output
    assert "alice" in output


def test_format_row_changes_table_markdown() -> None:
    """Format row changes as markdown."""
    changes = [
        RowChange(
            key="1",
            change_type=ChangeType.ADDED,
            old_values=None,
            new_values={"id": 1, "name": "alice"},
        ),
    ]

    output = data.format_row_changes_table(
        changes, columns=["id", "name"], output_format=OutputFormat.MD
    )

    # Markdown table has | separators
    assert "|" in output


# =============================================================================
# Schema Tests (JSONL)
# =============================================================================


def test_get_schema_jsonl(tmp_path: Path) -> None:
    """Get schema from JSONL file."""
    jsonl_file = tmp_path / "data.jsonl"
    jsonl_file.write_text('{"id": 1, "name": "alice"}\n{"id": 2, "name": "bob"}\n')

    schema = data.get_schema(jsonl_file, DataFileFormat.JSONL)

    assert "id" in schema
    assert "name" in schema


def test_get_schema_unsupported(tmp_path: Path) -> None:
    """Unsupported format raises DataError."""
    file = tmp_path / "data.parquet"
    file.write_bytes(b"fake parquet")

    with pytest.raises(data.DataError, match="Unsupported data format"):
        data.get_schema(file, DataFileFormat.UNKNOWN)


# =============================================================================
# select_data_files HEAD-side Tests (registered stages, mocked git HEAD)
# =============================================================================


def _register_stage(test_pipeline: PipelineLike, name: str, outs: list[ArtifactRef]) -> None:
    def _stage_func() -> None:
        pass

    pipeline = typing.cast("Pipeline", test_pipeline)
    pipeline._registry._stages[name] = RegistryStageInfo(
        func=_stage_func,
        name=name,
        deps={},
        outs=outs,
        incremental_inputs={},
        params=None,
        resources={},
        variant=None,
        signature=inspect.signature(_stage_func),
        fingerprint={"_code": "fake_hash"},
        params_arg_name=None,
        state_dir=None,
        collection_params={},
        no_fingerprint=False,
        code_deps=[],
        input_paths={},
        unsafe_fingerprint=False,
    )


def _ref(
    stage: str, key: str | None, tag: ArtifactTag, fmt: loaders.Writer[typing.Any]
) -> ArtifactRef:
    return ArtifactRef(
        identity=ArtifactIdentity(stage, key), format=fmt, python_type=object, tag=tag
    )


def _register_csv_stage(test_pipeline: PipelineLike) -> None:
    """Register process_data with one CSV output, written by pivot to data/process_data.csv."""
    _register_stage(
        test_pipeline,
        "process_data",
        [_ref("process_data", None, ArtifactTag.DATA, loaders.CSV())],
    )


def _mock_head_lock(monkeypatch: pytest.MonkeyPatch, content: bytes | None) -> None:
    from pivot import git

    files = {} if content is None else {".pivot/stages/process_data.lock": content}

    def _read_files_at_commit(paths: list[str], rev: str) -> tuple[dict[str, bytes], str]:
        return files, "4b825dc642cb6eb9a060e54bf8d69288fbee4904"

    monkeypatch.setattr(git, "read_files_at_commit", _read_files_at_commit)


def test_select_data_files_only_includes_data_outputs_at_head(
    mock_discovery: PipelineLike,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CSV/JSON data outputs are diffable; metric, plot and unknown-format outputs are not."""
    _register_csv_stage(mock_discovery)
    _register_stage(
        mock_discovery,
        "train_model",
        [
            _ref("train_model", "model", ArtifactTag.DATA, loaders.Pickle()),
            _ref("train_model", "score", ArtifactTag.METRIC, loaders.JSON()),
            _ref("train_model", "chart", ArtifactTag.PLOT, loaders.MatplotlibFigure()),
        ],
    )
    _mock_head_lock(monkeypatch, None)

    result = _select(["."])["head_hashes"]

    assert result == {"data/process_data.csv": None}


def test_select_data_files_reads_head_hash(
    mock_discovery: PipelineLike,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The HEAD lock's hash is returned under the output's workspace path."""
    _register_csv_stage(mock_discovery)
    lock_content = b"""
schema_version: 3
code_manifest:
  func:main: abc123
params: {}
deps: []
outs:
  - key: null
    hash: deadbeef00000000
    tag: data
"""
    _mock_head_lock(monkeypatch, lock_content)

    result = _select(["."])["head_hashes"]

    assert result == {"data/process_data.csv": "deadbeef00000000"}


def test_select_data_files_head_no_lock_file(
    mock_discovery: PipelineLike,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Handle missing lock file gracefully."""
    _register_csv_stage(mock_discovery)
    _mock_head_lock(monkeypatch, None)

    result = _select(["."])["head_hashes"]

    assert result == {"data/process_data.csv": None}


def test_select_data_files_head_invalid_yaml(
    mock_discovery: PipelineLike,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Handle invalid YAML in lock file gracefully."""
    _register_csv_stage(mock_discovery)
    _mock_head_lock(monkeypatch, b"invalid: yaml: content: [")

    result = _select(["."])["head_hashes"]

    assert result == {"data/process_data.csv": None}


def test_select_data_files_head_missing_outs_key(
    mock_discovery: PipelineLike,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Handle lock file missing outs key."""
    _register_csv_stage(mock_discovery)
    _mock_head_lock(monkeypatch, b"fingerprint: abc123\n")

    result = _select(["."])["head_hashes"]

    assert result == {"data/process_data.csv": None}


def test_select_data_files_head_outs_not_list(
    mock_discovery: PipelineLike,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Handle lock file where outs is not a list."""
    _register_csv_stage(mock_discovery)
    _mock_head_lock(monkeypatch, b"outs: not_a_list\n")

    result = _select(["."])["head_hashes"]

    assert result == {"data/process_data.csv": None}


def _helper_assert_nested_cell(value: object, depth: int, leaf: int) -> None:
    for _ in range(depth):
        assert isinstance(value, list)
        items = typing.cast("list[object]", value)
        assert len(items) == 1
        value = items[0]
    assert value == leaf


def test_read_jsonl_keeps_decoder_boundary(tmp_path: Path) -> None:
    # CPython 3.13 C JSON decoder limit is 10 * sys.getrecursionlimit() (measured base max 9982 at
    # stack depth 31 under pytest, 9997 standalone); margin 10 keeps the boundary close to base.
    path = tmp_path / "deep.jsonl"
    depth = 10 * sys.getrecursionlimit() - recursion_gc_support._helper_stack_depth() - 10
    path.write_text('{"val":' + "[" * depth + "1" + "]" * depth + "}\n")
    frame = data.load_dataframe(path, DataFileFormat.JSONL)
    assert (len(frame), list(frame.columns)) == (1, ["val"])
    _helper_assert_nested_cell(frame.at[0, "val"], depth, 1)


@pytest.mark.parametrize("suffix", ["json", "jsonl"])
def test_diff_data_files_keeps_stack_safe_deep_rows(tmp_path: Path, suffix: str) -> None:
    depth = (sys.getrecursionlimit() - recursion_gc_support._helper_stack_depth() - 60) // 2
    old = tmp_path / f"old.{suffix}"
    new = tmp_path / f"new.{suffix}"
    record = '{"id":1,"val":' + "[" * depth + "LEAF" + "]" * depth + "}"
    text = "[" + record + "]" if suffix == "json" else record + "\n"
    old.write_text(text.replace("LEAF", "1"))
    new.write_text(text.replace("LEAF", "2"))
    result = data.diff_data_files(
        old,
        new,
        "data/p/deep." + suffix,
        data_format=data.detect_format(old),
        change_type=ChangeType.MODIFIED,
    )
    assert (result["old_rows"], result["new_rows"], result["reorder_only"]) == (1, 1, False)
    assert [change["change_type"] for change in result["row_changes"]] == [ChangeType.MODIFIED]
    change = result["row_changes"][0]
    assert change["old_values"] is not None
    assert change["new_values"] is not None
    _helper_assert_nested_cell(change["old_values"]["val"], depth, 1)
    _helper_assert_nested_cell(change["new_values"]["val"], depth, 2)


def test_format_diff_table_deep_value_refuses_naming_file() -> None:
    value: object = 1
    for _ in range(1000):
        value = [value]
    result = DataDiffResult(
        path="data/p/deep.json",
        change_type=ChangeType.MODIFIED,
        old_rows=1,
        new_rows=1,
        old_cols=["val"],
        new_cols=["val"],
        schema_changes=[],
        row_changes=[
            RowChange(
                key=0,
                change_type=ChangeType.MODIFIED,
                old_values={"val": value},
                new_values={"val": 1},
            )
        ],
        reorder_only=False,
        truncated=False,
        summary_only=False,
    )
    with pytest.raises(data.DataError) as refused:
        data.format_diff_table([result], OutputFormat.JSON)
    assert str(refused.value) == "Data file data/p/deep.json is nested too deep to format"
    deep_input_support.assert_no_generic_report(str(refused.value))


def test_diff_keeps_shallow_value_error_quoting_depth_message(tmp_path: Path) -> None:
    old = tmp_path / "old.jsonl"
    new = tmp_path / "new.jsonl"
    old.write_text('{"x":"2026-01-01"}\n')
    header = {
        "__pivot_dataframe_metadata__": {
            "version": 1,
            "columns": [{"name": "x", "dtype": "object"}],
            "temporal_columns": {"x": {"kind": "Reached object decoding depth limit"}},
        }
    }
    new.write_text(json.dumps(header) + '\n{"x":"2026-01-01"}\n')
    with pytest.raises(
        ValueError,
        match="Unsupported DataFrameJSONL temporal metadata kind: 'Reached object decoding depth limit'",
    ):
        data.diff_data_files(
            old,
            new,
            "data/p/make_data.jsonl",
            data_format=DataFileFormat.JSONL,
            change_type=ChangeType.MODIFIED,
        )


def test_diff_keeps_invalid_json_when_path_holds_depth_message(tmp_path: Path) -> None:
    root = tmp_path / "Reached object decoding depth limit"
    root.mkdir()
    old = root / "old.jsonl"
    new = root / "new.jsonl"
    old.write_text('{"x":1}\n')
    new.write_text("not-json\n")
    with pytest.raises(ValueError, match="Invalid JSON at .*new.jsonl:1"):
        data.diff_data_files(
            old,
            new,
            "data/p/make_data.jsonl",
            data_format=DataFileFormat.JSONL,
            change_type=ChangeType.MODIFIED,
        )


def _helper_raise_pandas_three(*_args: object, **_kwargs: object) -> pandas.DataFrame:
    raise ValueError("Reached object decoding depth limit at position 1027")


def test_diff_refuses_pandas_three_depth_error_naming_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """pandas 3 adds " at position <n>" to its depth error; the refusal still names the file."""
    monkeypatch.setattr(pandas, "read_json", _helper_raise_pandas_three)
    old = tmp_path / "old.json"
    new = tmp_path / "new.json"
    old.write_text('[{"x":1}]')
    new.write_text('[{"x":' + "[" * 15000 + "1" + "]" * 15000 + "}]")
    with pytest.raises(data.DataError, match="^Data file data/p/make_data.json is nested too deep"):
        data.diff_data_files(
            old,
            new,
            "data/p/make_data.json",
            data_format=DataFileFormat.JSON,
            change_type=ChangeType.MODIFIED,
        )
