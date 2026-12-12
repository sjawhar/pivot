from __future__ import annotations

import collections
import csv
import io
import json
import logging
import os
import pathlib
import re
from typing import TYPE_CHECKING, Any, TypedDict, cast

import tabulate

from pivot import config, display, exceptions, gc_guard, loaders
from pivot.storage import cache
from pivot.types import (
    ChangeType,
    DataDiffResult,
    DataFileFormat,
    OutputFormat,
    RowChange,
    SchemaChange,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping

    import pandas

# Status symbols for diff display (plain text)
STATUS_SYMBOLS: dict[ChangeType, str] = {
    ChangeType.ADDED: "+",
    ChangeType.REMOVED: "-",
    ChangeType.MODIFIED: "~",
}

logger = logging.getLogger(__name__)


_DATA_EXTENSIONS: dict[str, DataFileFormat] = {
    ".csv": DataFileFormat.CSV,
    ".json": DataFileFormat.JSON,
    ".jsonl": DataFileFormat.JSONL,
}

# Default threshold for in-memory comparison (100MB)
_MAX_IN_MEMORY_SIZE = 100 * 1024 * 1024

# Hash validation pattern for xxhash64 (16 hex characters)
_HASH_PATTERN = re.compile(r"^[0-9a-f]{16}$")


def json_default(o: object) -> object:
    """Encode the numpy and pandas values a diff result holds as plain JSON values.

    ``pivot diff --json`` and the ``diff_output`` RPC both encode through this, so a row value
    reads the same in each: a numpy scalar as its Python value, a timestamp or timedelta as its
    text, and NaN, NaT or NA as null.
    """
    import numpy
    import pandas

    if isinstance(o, numpy.integer):
        return int(o)  # pyright: ignore[reportUnknownArgumentType] - numpy.integer stub is generic
    if isinstance(o, numpy.floating):
        return float(o)  # pyright: ignore[reportUnknownArgumentType] - numpy.floating stub is generic
    if isinstance(o, numpy.bool_):
        return bool(o)
    if isinstance(o, numpy.ndarray):
        return o.tolist()
    if isinstance(o, (pandas.Timestamp, pandas.Timedelta)):
        return str(o)
    # Handle NaN/NaT values (float, numpy.floating, pandas.NaT, etc.)
    # Cast to Any for pandas.isna() which accepts dynamic types from JSON
    try:
        if pandas.isna(cast("Any", o)):
            return None
    except (TypeError, ValueError):  # pragma: no cover
        pass
    raise TypeError(  # pragma: no cover
        f"Object of type {type(o).__name__} is not JSON serializable"
    )


class DataDiffEntry(TypedDict):
    """High-level entry for file-level diff (hash changed or not)."""

    path: str
    old_hash: str | None
    new_hash: str | None
    change_type: ChangeType


class DataError(exceptions.PivotError):
    """Error loading or processing data files."""


class _DeepDataError(DataError):
    """Internal marker so ``diff_data_files`` rewrites temp cache paths to ``path_display``."""


_PANDAS_DEPTH_LIMIT_MESSAGE = "Reached object decoding depth limit"


def detect_format(path: pathlib.Path) -> DataFileFormat:
    """Detect data file format from extension."""
    suffix = path.suffix.lower()
    return _DATA_EXTENSIONS.get(suffix, DataFileFormat.UNKNOWN)


def _parsed_frame(data: list[object] | dict[str, object]) -> pandas.DataFrame:
    """A frame of parsed JSON values, each value as parsed.

    Each column takes the dtype its values infer, except a column that holds an int beside
    a null or a float: float64 would turn its ints into floats, and round those above 2**53.
    """
    import pandas

    frame = pandas.DataFrame(data, dtype=object)
    for column in frame.columns:
        values = frame[column]
        ints = [isinstance(item, int) and not isinstance(item, bool) for item in values]
        if any(ints) and not all(ints):
            continue
        frame[column] = values.infer_objects()
    return frame


def _json_frame(value: object) -> pandas.DataFrame | None:
    """The table a parsed JSON value holds, or None for one that holds no table."""
    if isinstance(value, list):
        return _parsed_frame(cast("list[object]", value))
    if not isinstance(value, dict):
        return None
    fields = cast("dict[str, object]", value)
    items = list(fields.values())
    if all(isinstance(item, dict) for item in items) or (
        all(isinstance(item, list) for item in items)
        and len({len(cast("list[object]", item)) for item in items}) == 1
    ):
        return _parsed_frame(fields)
    return _parsed_frame([fields])


def _read_json(path: pathlib.Path) -> pandas.DataFrame:
    """Read a JSON data file with its keys and values as the file holds them."""
    import pandas

    text = path.read_text(encoding="utf-8")
    try:
        frame = _json_frame(json.loads(text))
    except (json.JSONDecodeError, RecursionError):
        frame = None
    if frame is not None:
        return frame
    return pandas.read_json(
        io.StringIO(text), dtype=False, convert_axes=False, convert_dates=False, precise_float=True
    )


def _read_jsonl(path: pathlib.Path, max_rows: int | None = None) -> pandas.DataFrame:
    """Read a JSONL data file: one with Pivot's metadata header as its loader restores it, any
    other line by line with its keys and values as the file holds them (see ``_read_json``),
    at most ``max_rows`` records."""
    records = list[object]()
    line_num = 0
    try:
        with path.open(encoding="utf-8") as f, gc_guard.pause_gc():
            for line_num, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    record = cast("object", json.loads(line))
                except json.JSONDecodeError as e:
                    raise ValueError(f"Invalid JSON at {path}:{line_num}: {e}") from e
                if line_num == 1 and loaders._parse_jsonl_header(record, path) is not None:  # pyright: ignore[reportPrivateUsage] - the loader's own header rule, without changing loaders.py
                    try:
                        return loaders.DataFrameJSONL().load(path, max_rows=max_rows)
                    except RecursionError:
                        raise _DeepDataError(
                            f"Data file {path} is nested too deep to parse"
                        ) from None
                    except ValueError as e:
                        if _PANDAS_DEPTH_LIMIT_MESSAGE in str(e):
                            raise _DeepDataError(
                                f"Data file {path} is nested too deep to parse"
                            ) from None
                        raise
                records.append(record)
                if max_rows is not None and len(records) >= max_rows:
                    break
    except RecursionError:
        raise _DeepDataError(
            f"Data file {path} is nested too deep to parse (line {line_num})"
        ) from None
    return _parsed_frame(records)


def load_dataframe(path: pathlib.Path, data_format: DataFileFormat) -> pandas.DataFrame:
    """Load a data file of ``data_format`` as a pandas DataFrame whose column labels are text."""
    import pandas

    match data_format:
        case DataFileFormat.CSV:
            df = pandas.read_csv(path)  # pyright: ignore[reportUnknownMemberType] - pandas-stubs incomplete
        case DataFileFormat.JSON:
            df = _read_json(path)
        case DataFileFormat.JSONL:
            df = _read_jsonl(path)
        case _:
            raise DataError(f"Unsupported data format: {path.suffix}")
    df.columns = df.columns.map(str)
    return df


def get_schema(path: pathlib.Path, data_format: DataFileFormat) -> dict[str, str]:
    """Get column name -> dtype mapping without loading full data.

    A CSV or JSONL file gives its first rows; a JSON file is read whole, as one value.
    """
    import pandas

    match data_format:
        case DataFileFormat.CSV:
            df = pandas.read_csv(path, nrows=100)  # pyright: ignore[reportUnknownMemberType]
        case DataFileFormat.JSON:
            df = _read_json(path)
        case DataFileFormat.JSONL:
            df = _read_jsonl(path, max_rows=100)
        case _:
            raise DataError(f"Unsupported data format: {path.suffix}")
    return {str(col): str(dtype) for col, dtype in df.dtypes.items()}


def get_row_count(path: pathlib.Path, data_format: DataFileFormat) -> int:
    """Get row count without loading full data."""
    match data_format:
        case DataFileFormat.CSV:
            # Use csv.reader to handle embedded newlines in quoted fields
            with open(path, newline="") as f:
                reader = csv.reader(f)
                count = sum(1 for _ in reader)
            # Subtract header row, but don't go negative for empty files
            return max(0, count - 1)
        case DataFileFormat.JSONL:
            return loaders.DataFrameJSONL().row_count(path)
        case _:
            # For JSON, we need to load it
            df = load_dataframe(path, data_format)
            return len(df)


def _comparer() -> Callable[[object], object]:
    """The function that gives a value a hashable form that compares as the file's values do.

    Python's ``True == 1``, so a bool is tagged apart from the numbers, inside list and object
    cells too; ``1 == 1.0`` stays, as JSON and a column that gains a null do not separate them.
    A missing value is None.
    """
    import pandas

    is_bool = pandas.api.types.is_bool
    is_scalar = pandas.api.types.is_scalar
    isna = pandas.isna

    def comparable(value: object) -> object:
        if isinstance(value, str):
            return value
        if is_bool(value):
            return ("bool", bool(value))
        if isinstance(value, list):
            return ("list", tuple(comparable(item) for item in cast("list[object]", value)))
        if isinstance(value, dict):
            items = cast("dict[object, object]", value).items()
            return (
                "dict",
                tuple(
                    (str(key), comparable(item))
                    for key, item in sorted(items, key=lambda entry: str(entry[0]))
                ),
            )
        if is_scalar(value) and isna(cast("Any", value)):
            return None
        return value

    return comparable


def _comparable_column(column: pandas.Series[Any]) -> list[object]:
    """A column's values as ``_comparer`` gives them, which for numbers, dates and durations
    are the values with each missing one made None."""
    values = cast("list[object]", column.tolist())
    if column.dtype.kind not in "iufcmM":
        comparable = _comparer()
        return [comparable(value) for value in values]
    if not column.hasnans:
        return values
    missing = column.isna().tolist()
    return [
        None if is_missing else value for value, is_missing in zip(values, missing, strict=True)
    ]


def _comparable_rows(df: pandas.DataFrame) -> Iterator[tuple[object, ...]]:
    """Each row of ``df`` as the tuple of its values as ``_comparer`` gives them."""
    return zip(*(_comparable_column(column) for _, column in df.items()), strict=True)


def check_reorder_only(old_df: pandas.DataFrame, new_df: pandas.DataFrame) -> bool:
    """Check if two dataframes hold the same rows, counting duplicates, in any order."""
    if old_df.shape != new_df.shape:
        return False
    if list(old_df.columns) != list(new_df.columns):
        return False

    try:
        unmatched = collections.Counter(_comparable_rows(old_df))
        for row in _comparable_rows(new_df):
            if not unmatched[row]:
                return False
            unmatched[row] -= 1
    except TypeError:
        return False
    return True


def _rows_in_place(old_df: pandas.DataFrame, new_df: pandas.DataFrame) -> bool:
    """Whether each row of two frames that hold the same rows (``check_reorder_only``)
    compares equal to the row at its position."""
    return all(
        _comparable_column(old_column) == _comparable_column(new_column)
        for (_, old_column), (_, new_column) in zip(old_df.items(), new_df.items(), strict=True)
    )


def _diff_schema(
    old_cols: list[str],
    new_cols: list[str],
    old_dtypes: dict[str, str],
    new_dtypes: dict[str, str],
) -> list[SchemaChange]:
    """Compare schemas and return list of changes."""
    changes = list[SchemaChange]()
    all_cols = set(old_cols) | set(new_cols)

    for col in sorted(all_cols):
        if col not in old_cols:
            changes.append(
                SchemaChange(
                    column=col,
                    old_dtype=None,
                    new_dtype=new_dtypes.get(col),
                    change_type=ChangeType.ADDED,
                )
            )
        elif col not in new_cols:
            changes.append(
                SchemaChange(
                    column=col,
                    old_dtype=old_dtypes.get(col),
                    new_dtype=None,
                    change_type=ChangeType.REMOVED,
                )
            )
        elif old_dtypes.get(col) != new_dtypes.get(col):
            changes.append(
                SchemaChange(
                    column=col,
                    old_dtype=old_dtypes.get(col),
                    new_dtype=new_dtypes.get(col),
                    change_type=ChangeType.MODIFIED,
                )
            )

    return changes


def _row_to_dict(row: pandas.Series[Any], columns: list[str]) -> dict[str, Any]:
    """Convert pandas row to dict, handling NaN values."""
    import pandas

    result = dict[str, Any]()
    for col in columns:
        val = row[col]
        if pandas.api.types.is_scalar(val) and pandas.isna(val):
            result[col] = None
        else:
            result[col] = val
    return result


def _make_row_key(row: pandas.Series[Any], key_columns: list[str]) -> str:
    """Create a collision-free key from row values using JSON serialization."""
    import pandas

    # Convert to list, handling NaN values explicitly
    vals = [
        None if pandas.api.types.is_scalar(value) and pandas.isna(value) else value
        for value in (row[k] for k in key_columns)
    ]
    return display.to_json(vals, default=str, sort_keys=True)


def _diff_rows_by_key(
    old_df: pandas.DataFrame,
    new_df: pandas.DataFrame,
    key_columns: list[str],
    common_cols: list[str],
    max_rows: int,
) -> tuple[list[RowChange], bool]:
    """Diff rows using key columns for matching. Returns (changes, truncated)."""
    changes = list[RowChange]()
    # A row taken from a typed frame has one dtype, so an int beside a float would read as a
    # float (rounded above 2**53); an object copy keeps each value's own type
    old_df = old_df.astype(object)
    new_df = new_df.astype(object)
    comparable = _comparer()

    # Build key -> row index mapping, checking for duplicates
    old_keys = dict[str, int]()
    for i in range(len(old_df)):
        row = old_df.iloc[i]
        key = _make_row_key(row, key_columns)
        if key in old_keys:
            msg = f"Duplicate key {key} in old file at rows {old_keys[key]} and {i}. Key columns must be unique for key-based diff."
            raise DataError(msg)
        old_keys[key] = i

    new_keys = dict[str, int]()
    for i in range(len(new_df)):
        row = new_df.iloc[i]
        key = _make_row_key(row, key_columns)
        if key in new_keys:
            msg = f"Duplicate key {key} in new file at rows {new_keys[key]} and {i}. Key columns must be unique for key-based diff."
            raise DataError(msg)
        new_keys[key] = i

    all_keys = set(old_keys.keys()) | set(new_keys.keys())
    truncated = False

    for key in sorted(all_keys):
        if len(changes) >= max_rows:
            truncated = True
            break

        if key not in old_keys:
            # Added row
            new_row = new_df.iloc[new_keys[key]]
            changes.append(
                RowChange(
                    key=key,
                    change_type=ChangeType.ADDED,
                    old_values=None,
                    new_values=_row_to_dict(new_row, common_cols),
                )
            )
        elif key not in new_keys:
            # Removed row
            old_row = old_df.iloc[old_keys[key]]
            changes.append(
                RowChange(
                    key=key,
                    change_type=ChangeType.REMOVED,
                    old_values=_row_to_dict(old_row, common_cols),
                    new_values=None,
                )
            )
        else:
            # Check if modified
            old_row = old_df.iloc[old_keys[key]]
            new_row = new_df.iloc[new_keys[key]]
            old_dict = _row_to_dict(old_row, common_cols)
            new_dict = _row_to_dict(new_row, common_cols)
            if comparable(old_dict) != comparable(new_dict):
                changes.append(
                    RowChange(
                        key=key,
                        change_type=ChangeType.MODIFIED,
                        old_values=old_dict,
                        new_values=new_dict,
                    )
                )

    return changes, truncated


def _diff_rows_positional(
    old_df: pandas.DataFrame,
    new_df: pandas.DataFrame,
    common_cols: list[str],
    max_rows: int,
) -> tuple[list[RowChange], bool]:
    """Diff rows by position (row-by-row). Returns (changes, truncated)."""
    changes = list[RowChange]()
    old_df = old_df.astype(object)
    new_df = new_df.astype(object)
    comparable = _comparer()
    truncated = False

    max_len = max(len(old_df), len(new_df))
    for i in range(max_len):
        if len(changes) >= max_rows:
            truncated = True
            break

        if i >= len(old_df):
            # Added row
            new_row = new_df.iloc[i]
            changes.append(
                RowChange(
                    key=i,
                    change_type=ChangeType.ADDED,
                    old_values=None,
                    new_values=_row_to_dict(new_row, common_cols),
                )
            )
        elif i >= len(new_df):
            # Removed row
            old_row = old_df.iloc[i]
            changes.append(
                RowChange(
                    key=i,
                    change_type=ChangeType.REMOVED,
                    old_values=_row_to_dict(old_row, common_cols),
                    new_values=None,
                )
            )
        else:
            # Check if modified
            old_row = old_df.iloc[i]
            new_row = new_df.iloc[i]
            old_dict = _row_to_dict(old_row, common_cols)
            new_dict = _row_to_dict(new_row, common_cols)
            if comparable(old_dict) != comparable(new_dict):
                changes.append(
                    RowChange(
                        key=i,
                        change_type=ChangeType.MODIFIED,
                        old_values=old_dict,
                        new_values=new_dict,
                    )
                )

    return changes, truncated


def diff_data_files(
    old_path: pathlib.Path | None,
    new_path: pathlib.Path | None,
    path_display: str,
    *,
    data_format: DataFileFormat,
    change_type: ChangeType,
    key_columns: list[str] | None = None,
    max_rows: int = 10000,
) -> DataDiffResult:
    """Compare two data files, both read as ``data_format``, and return detailed diff result.

    A None path is a side that does not exist, or one that ``change_type`` says exists but
    could not be read, such as a git HEAD object missing from the local cache; that side's
    rows and columns are None.
    """
    try:
        with gc_guard.pause_gc():
            return _diff_data_files_inner(
                old_path,
                new_path,
                path_display,
                data_format=data_format,
                change_type=change_type,
                key_columns=key_columns,
                max_rows=max_rows,
            )
    except (_DeepDataError, RecursionError):
        raise DataError(f"Data file {path_display} is nested too deep to compare") from None
    except ValueError as e:
        if _PANDAS_DEPTH_LIMIT_MESSAGE in str(e):
            raise DataError(f"Data file {path_display} is nested too deep to compare") from None
        raise


def _diff_data_files_inner(
    old_path: pathlib.Path | None,
    new_path: pathlib.Path | None,
    path_display: str,
    *,
    data_format: DataFileFormat,
    change_type: ChangeType,
    key_columns: list[str] | None = None,
    max_rows: int = 10000,
) -> DataDiffResult:
    if old_path is None or new_path is None:
        old_df = None if old_path is None else load_dataframe(old_path, data_format)
        new_df = None if new_path is None else load_dataframe(new_path, data_format)
        schema_changes = list[SchemaChange]()
        if change_type == ChangeType.ADDED and new_df is not None:
            new_dtypes = {col: str(dtype) for col, dtype in new_df.dtypes.items()}
            schema_changes = [
                SchemaChange(
                    column=col,
                    old_dtype=None,
                    new_dtype=new_dtypes[col],
                    change_type=ChangeType.ADDED,
                )
                for col in new_df.columns
            ]
        elif change_type == ChangeType.REMOVED and old_df is not None:
            old_dtypes = {col: str(dtype) for col, dtype in old_df.dtypes.items()}
            schema_changes = [
                SchemaChange(
                    column=col,
                    old_dtype=old_dtypes[col],
                    new_dtype=None,
                    change_type=ChangeType.REMOVED,
                )
                for col in old_df.columns
            ]
        return DataDiffResult(
            path=path_display,
            change_type=change_type,
            old_rows=None if old_df is None else len(old_df),
            new_rows=None if new_df is None else len(new_df),
            old_cols=None if old_df is None else list(old_df.columns),
            new_cols=None if new_df is None else list(new_df.columns),
            schema_changes=schema_changes,
            row_changes=[],
            reorder_only=False,
            truncated=False,
            summary_only=True,
        )

    # Check file sizes for large file handling - BEFORE loading
    old_size = old_path.stat().st_size
    new_size = new_path.stat().st_size
    total_size = old_size + new_size

    # For large files without key columns, return summary only without loading full data
    if total_size > _MAX_IN_MEMORY_SIZE and not key_columns:
        old_dtypes = get_schema(old_path, data_format)
        new_dtypes = get_schema(new_path, data_format)
        old_cols = list(old_dtypes.keys())
        new_cols = list(new_dtypes.keys())
        schema_changes = _diff_schema(old_cols, new_cols, old_dtypes, new_dtypes)
        return DataDiffResult(
            path=path_display,
            change_type=change_type,
            old_rows=get_row_count(old_path, data_format),
            new_rows=get_row_count(new_path, data_format),
            old_cols=old_cols,
            new_cols=new_cols,
            schema_changes=schema_changes,
            row_changes=[],
            reorder_only=False,
            truncated=False,
            summary_only=True,
        )

    # Load dataframes for full comparison
    old_df = load_dataframe(old_path, data_format)
    new_df = load_dataframe(new_path, data_format)

    old_cols = [str(col) for col in old_df.columns]
    new_cols = [str(col) for col in new_df.columns]
    old_dtypes = {str(col): str(dtype) for col, dtype in old_df.dtypes.items()}
    new_dtypes = {str(col): str(dtype) for col, dtype in new_df.dtypes.items()}

    # Validate key columns early (before any computation)
    if key_columns:
        missing_old = [k for k in key_columns if k not in old_cols]
        missing_new = [k for k in key_columns if k not in new_cols]
        if missing_old:
            raise DataError(f"Key column(s) not in old file: {missing_old}")
        if missing_new:
            raise DataError(f"Key column(s) not in new file: {missing_new}")

    # Compute schema changes
    schema_changes = _diff_schema(old_cols, new_cols, old_dtypes, new_dtypes)

    # Check for reorder-only case
    if check_reorder_only(old_df, new_df):
        return DataDiffResult(
            path=path_display,
            change_type=change_type,
            old_rows=len(old_df),
            new_rows=len(new_df),
            old_cols=old_cols,
            new_cols=new_cols,
            schema_changes=schema_changes,
            row_changes=[],
            reorder_only=not _rows_in_place(old_df, new_df),
            truncated=False,
            summary_only=False,
        )

    # Compute row-level diff
    common_cols = [c for c in old_cols if c in new_cols]

    if key_columns:
        row_changes, truncated = _diff_rows_by_key(
            old_df, new_df, key_columns, common_cols, max_rows
        )
    else:
        row_changes, truncated = _diff_rows_positional(old_df, new_df, common_cols, max_rows)

    return DataDiffResult(
        path=path_display,
        change_type=change_type,
        old_rows=len(old_df),
        new_rows=len(new_df),
        old_cols=old_cols,
        new_cols=new_cols,
        schema_changes=schema_changes,
        row_changes=row_changes,
        reorder_only=False,
        truncated=truncated,
        summary_only=False,
    )


def diff_data_hashes(
    old_hashes: Mapping[str, str | None],
    new_hashes: Mapping[str, str | None],
) -> list[DataDiffEntry]:
    """Compare data file hashes between old (HEAD) and new (workspace)."""
    diffs = list[DataDiffEntry]()
    all_paths = set(old_hashes.keys()) | set(new_hashes.keys())

    for path in sorted(all_paths):
        old_hash = old_hashes.get(path)
        new_hash = new_hashes.get(path)

        if old_hash is None and new_hash is not None:
            diffs.append(
                DataDiffEntry(
                    path=path, old_hash=None, new_hash=new_hash, change_type=ChangeType.ADDED
                )
            )
        elif old_hash is not None and new_hash is None:
            diffs.append(
                DataDiffEntry(
                    path=path, old_hash=old_hash, new_hash=None, change_type=ChangeType.REMOVED
                )
            )
        elif old_hash != new_hash:
            diffs.append(
                DataDiffEntry(
                    path=path, old_hash=old_hash, new_hash=new_hash, change_type=ChangeType.MODIFIED
                )
            )

    return diffs


def restore_data_from_cache(
    rel_path: str,
    file_hash: str,
) -> pathlib.Path | None:
    """Restore data file from cache to a temp location. Returns temp path or None.

    Note: Caller is responsible for cleaning up the returned temp file.
    """
    import tempfile

    # Validate hash format to prevent path traversal attacks
    if not _HASH_PATTERN.fullmatch(file_hash.lower()):
        return None

    cache_dir = config.locate_cache_dir() / "files"
    cached_path = cache.resolve_cache_object_path(cache_dir, file_hash)

    if cached_path is None:
        return None

    # Create temp file with same extension
    suffix = pathlib.Path(rel_path).suffix
    fd, temp_path_str = tempfile.mkstemp(suffix=suffix)
    temp_path = pathlib.Path(temp_path_str)

    try:
        # Set restrictive permissions before writing any data
        os.fchmod(fd, 0o600)
        with open(fd, "wb") as f:
            f.write(cached_path.read_bytes())
        return temp_path
    except OSError:  # pragma: no cover
        os.close(fd)
        temp_path.unlink(missing_ok=True)
        return None


def format_diff_summary(result: DataDiffResult) -> str:
    """Format a single diff result as human-readable summary."""
    lines = list[str]()

    # Header
    path = display.escape_control(result["path"])
    if result["reorder_only"]:
        lines.append(f"{path}: REORDER ONLY")
        lines.append("  Same content, different row order")
    else:
        lines.append(f"{path}:")

    # Row counts
    old_rows = result["old_rows"]
    new_rows = result["new_rows"]
    if old_rows is not None and new_rows is not None:
        diff = new_rows - old_rows
        diff_str = f"+{diff}" if diff > 0 else str(diff)
        lines.append(f"  Rows: {old_rows:,} -> {new_rows:,} ({diff_str})")
    elif old_rows is not None:
        lines.append(f"  Rows: {old_rows:,} (removed)")
    elif new_rows is not None and result["change_type"] == ChangeType.ADDED:
        lines.append(f"  Rows: {new_rows:,} (added)")
    elif new_rows is not None:
        lines.append(f"  Rows: unknown -> {new_rows:,}")
    else:
        lines.append("  Rows: unknown (removed)")

    # Column counts
    old_cols = result["old_cols"]
    new_cols = result["new_cols"]
    if old_cols is not None and new_cols is not None:
        added = len([c for c in new_cols if c not in old_cols])
        removed = len([c for c in old_cols if c not in new_cols])
        lines.append(
            f"  Columns: {len(old_cols)} -> {len(new_cols)} (+{added} added, -{removed} removed)"
        )

    # Schema changes
    if result["schema_changes"]:
        lines.append("  Schema changes:")
        for change in result["schema_changes"]:
            symbol = STATUS_SYMBOLS[change["change_type"]]
            column = display.escape_control(change["column"])
            old_dtype = display.escape_control(change["old_dtype"] or "")
            new_dtype = display.escape_control(change["new_dtype"] or "")
            if change["change_type"] == ChangeType.ADDED:
                lines.append(f"    {symbol} {column}: {new_dtype}")
            elif change["change_type"] == ChangeType.REMOVED:
                lines.append(f"    {symbol} {column}: {old_dtype}")
            else:
                lines.append(f"    {symbol} {column}: {old_dtype} -> {new_dtype}")

    # Row change summary
    if result["row_changes"]:
        added = sum(1 for r in result["row_changes"] if r["change_type"] == ChangeType.ADDED)
        removed = sum(1 for r in result["row_changes"] if r["change_type"] == ChangeType.REMOVED)
        modified = sum(1 for r in result["row_changes"] if r["change_type"] == ChangeType.MODIFIED)
        parts = list[str]()
        if added:
            parts.append(f"+{added} added")
        if removed:
            parts.append(f"-{removed} removed")
        if modified:
            parts.append(f"~{modified} modified")
        if result["truncated"]:
            parts.append("(truncated)")
        lines.append(f"  Row changes: {', '.join(parts)}")

    return "\n".join(lines)


def format_diff_table(
    diffs: list[DataDiffResult],
    output_format: OutputFormat | None,
) -> str:
    """Format diff results for display."""
    if output_format == OutputFormat.JSON:
        try:
            with gc_guard.pause_gc():
                return display.to_json(diffs, default=json_default, indent=2)
        except RecursionError:
            for diff in diffs:
                try:
                    with gc_guard.pause_gc():
                        display.to_json([diff], default=json_default, indent=2)
                except RecursionError:
                    raise DataError(
                        f"Data file {diff['path']} is nested too deep to format"
                    ) from None
            raise DataError("Data diff is nested too deep to format") from None

    if not diffs:
        return "No data file changes."

    # For plain/md output, show summaries
    outputs_list = list[str]()
    for diff in diffs:
        outputs_list.append(format_diff_summary(diff))

    return "\n\n".join(outputs_list)


def format_row_changes_table(
    row_changes: list[RowChange],
    columns: list[str],
    output_format: OutputFormat | None,
) -> str:
    """Format row changes as a table."""
    if output_format == OutputFormat.JSON:
        try:
            with gc_guard.pause_gc():
                return display.to_json(row_changes, default=json_default, indent=2)
        except RecursionError:
            raise DataError("Data diff rows are nested too deep to format") from None

    if not row_changes:
        return "No row changes."

    # Build table rows
    rows = list[list[str]]()
    try:
        with gc_guard.pause_gc():
            for change in row_changes:
                change_char = STATUS_SYMBOLS[change["change_type"]]
                row = [change_char, display.escape_control(str(change["key"]))]

                values = (
                    change["new_values"]
                    if change["change_type"] != ChangeType.REMOVED
                    else change["old_values"]
                )
                if values:
                    for col in columns:
                        val = values.get(col, "")
                        row.append(display.escape_control(str(val)) if val is not None else "")
                rows.append(row)
    except RecursionError:
        raise DataError("Data diff rows are nested too deep to format") from None

    headers = ["", "Key"] + [display.escape_control(col) for col in columns]
    tablefmt = "github" if output_format == "md" else "plain"
    return tabulate.tabulate(rows, headers=headers, tablefmt=tablefmt, disable_numparse=True)
