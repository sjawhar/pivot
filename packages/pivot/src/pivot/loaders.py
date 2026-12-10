from __future__ import annotations

import abc
import collections.abc as collections_abc
import dataclasses
import datetime
import importlib
import itertools
import json
import math
import operator
import os
import pathlib
import pickle
import shutil
import tempfile
import warnings
from typing import IO, TYPE_CHECKING, Any, ClassVar, Literal, cast, override

import yaml

from pivot import stage_io

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy
    import pandas
    from matplotlib.figure import Figure


class _ImportedAtFirstRead:
    """A module this module names as a global, imported at the first attribute read: that read
    imports it and binds the module itself in its place, so later reads cost nothing.

    Importing numpy starts one OpenBLAS thread per core, several CPU-seconds on a 288-core host,
    and every command imports this module, most of them never reading or writing a table. The
    loaders' own ``load``, ``save`` and ``empty`` keep naming ``pandas`` and ``numpy`` as
    globals: a stage's fingerprint hashes their source, so an import moved into them would rerun
    every stage that reads or writes YAML, CSV or a DataFrame.
    """

    def __init__(self, name: str) -> None:
        self._name: str = name

    def __getattr__(self, attribute: str) -> object:
        module = importlib.import_module(self._name)
        globals()[self._name] = module
        return getattr(module, attribute)


if not TYPE_CHECKING:
    numpy = _ImportedAtFirstRead("numpy")
    pandas = _ImportedAtFirstRead("pandas")

__all__ = [
    "CSV",
    "JSON",
    "JSONL",
    "YAML",
    "DataFrameJSONL",
    "Loader",
    "LossyOutputWarning",
    "MatplotlibFigure",
    "PathOnly",
    "Pickle",
    "Reader",
    "Text",
    "Writer",
    "format_extension",
]


class LossyOutputWarning(UserWarning):
    """An output was written in Pivot's old form because the exact form cannot hold it.

    The old form loses or garbles the value (unreadable YAML tags, epoch-millisecond
    timestamps, stringified cells). A later release will refuse these values.
    """


class _NotPlainDataError(TypeError):
    """A YAML output value that ``yaml.safe_load`` could not read back."""


_YAML_SCALAR_TYPES = (
    type(None),
    bool,
    int,
    float,
    str,
    bytes,
    datetime.date,
    datetime.datetime,
)


@dataclasses.dataclass(frozen=True)
class Reader[R](abc.ABC):
    """Read-only loader - can load data from a file.

    Use for dependencies where you only need to read, not write.
    Readers are immutable, picklable, and their code is fingerprinted.
    """

    imports_on_load: ClassVar[frozenset[str]] = frozenset()
    imports_on_save: ClassVar[frozenset[str]] = frozenset()

    @abc.abstractmethod
    def load(self, path: pathlib.Path) -> R:
        """Load data from file path."""
        ...


@dataclasses.dataclass(frozen=True)
class Writer[W](abc.ABC):
    """Write-only loader - can save data to a file.

    Use for outputs where you only need to write, not read.
    Writers are immutable, picklable, and their code is fingerprinted.
    """

    imports_on_load: ClassVar[frozenset[str]] = frozenset()
    imports_on_save: ClassVar[frozenset[str]] = frozenset()

    @abc.abstractmethod
    def save(self, data: W, path: pathlib.Path) -> None:
        """Save data to file path."""
        ...


@dataclasses.dataclass(frozen=True)
class Loader[W, R = W](Writer[W], Reader[R], abc.ABC):
    """Bidirectional loader - can both save and load data.

    W is the write type (what save() accepts).
    R is the read type (what load() returns).
    For symmetric loaders where W == R, use a single type parameter: Loader[T].

    Loaders are immutable, picklable, and their code is fingerprinted.
    Changes to loader implementation trigger stage re-runs.
    """

    def empty(self) -> R:
        """Return an empty instance of the loaded type.

        Used by an incremental output on its first run.
        Override in loaders that support an empty value (JSON, CSV, YAML).
        """
        raise NotImplementedError(
            f"{type(self).__name__} cannot provide an empty instance. "
            + "Use an incremental output loader with a known empty value (JSON, CSV, YAML)."
        )


@dataclasses.dataclass(frozen=True)
class CSV[T](Loader[T, T]):
    """CSV file loader using pandas.

    Generic type parameter indicates the DataFrame type for type checking.
    Always returns pandas.DataFrame at runtime.
    """

    imports_on_load: ClassVar[frozenset[str]] = frozenset({"pandas"})
    imports_on_save: ClassVar[frozenset[str]] = frozenset({"pandas"})

    index_col: int | str | list[int | str] | None = None
    sep: str = ","
    dtype: dict[str, str] | None = None

    @override
    def load(self, path: pathlib.Path) -> T:
        # pandas writes a zero-column frame as a bare line break, which read_csv rejects.
        if path.stat().st_size <= 2 and not path.read_bytes().strip():
            return self.empty()
        result = pandas.read_csv(  # pyright: ignore[reportUnknownMemberType] - pandas read_csv has complex overloads
            path,
            index_col=self.index_col,
            sep=self.sep,
            dtype=self.dtype,  # pyright: ignore[reportArgumentType] - dtype accepts more types at runtime
        )
        return result  # pyright: ignore[reportReturnType] - returns DataFrame, user specifies T for type checking

    @override
    def save(self, data: T, path: pathlib.Path) -> None:
        if not isinstance(data, pandas.DataFrame):
            raise TypeError(f"CSV loader expects DataFrame, got {type(data).__name__}")
        data.to_csv(path, index=self.index_col is not None)

    @override
    def empty(self) -> T:
        return pandas.DataFrame()  # pyright: ignore[reportReturnType] - returns DataFrame, user specifies T


@dataclasses.dataclass(frozen=True)
class JSON[T](Loader[T, T]):
    """JSON file loader.

    Generic type parameter indicates the expected type for type checking.

    Args:
        indent: JSON indentation (default 2, None for compact).
        empty_factory: Callable returning the first-run value for an incremental output.
            Defaults to dict. Use list for list types: JSON(empty_factory=list).
    """

    indent: int | None = 2
    empty_factory: Callable[[], T] = dict  # pyright: ignore[reportAssignmentType] - dict is default

    @override
    def load(self, path: pathlib.Path) -> T:
        with open(path) as f:
            return json.load(f)  # type: ignore[return-value] - json.load returns Any, user specifies T

    @override
    def save(self, data: T, path: pathlib.Path) -> None:
        with _create_output_file(path, "w") as f:
            json.dump(data, f, indent=self.indent)

    @override
    def empty(self) -> T:
        return self.empty_factory()


@dataclasses.dataclass(frozen=True)
class YAML[T](Loader[T, T]):
    """YAML file loader that writes values ``yaml.safe_load`` reads back.

    Numpy scalars and arrays are converted to equivalent Python values. Any other
    Python object (a DataFrame, a dataclass, a NumPy temporal or extended-precision
    value, a non-scalar key) is written as before, with Python-specific ``!!python/*``
    tags that no Pivot reader can load, and raises ``LossyOutputWarning``.

    Args:
        empty_factory: Callable returning the first-run value for an incremental output.
            Defaults to dict. Use list for list types: YAML(empty_factory=list).
    """

    imports_on_save: ClassVar[frozenset[str]] = frozenset({"pandas", "numpy"})

    empty_factory: Callable[[], T] = dict  # pyright: ignore[reportAssignmentType] - dict is default

    @override
    def load(self, path: pathlib.Path) -> T:
        with open(path) as f:
            return yaml.safe_load(f)  # type: ignore[return-value] - yaml returns Any, user specifies T

    @override
    def save(self, data: T, path: pathlib.Path) -> None:
        def plain(value: object, location: str) -> object:
            if value is pandas.NaT or value is pandas.NA:
                return None
            if isinstance(value, (numpy.datetime64, numpy.timedelta64)):
                raise _NotPlainDataError(
                    f"YAML output must contain plain data; got {type(value).__name__} at {location}. "
                    + "Convert NumPy temporal values explicitly."
                )
            if isinstance(value, numpy.ndarray):
                if value.dtype.kind in "mM":
                    raise _NotPlainDataError(
                        f"YAML output must contain plain data; got {value.dtype} array at {location}. "
                        + "Convert NumPy temporal values explicitly."
                    )
                return plain(value.tolist(), location)
            if isinstance(value, numpy.generic):
                unwrapped = value.item()
                if isinstance(unwrapped, numpy.generic):
                    raise _NotPlainDataError(
                        f"YAML output must contain plain data; got {type(value).__name__} at {location}. "
                        + "Convert extended-precision NumPy values explicitly."
                    )
                return plain(unwrapped, location)
            if type(value) in _YAML_SCALAR_TYPES:
                return value
            if isinstance(value, collections_abc.Mapping):
                mapping = cast("collections_abc.Mapping[object, object]", value)
                plain_mapping = dict[object, object]()
                for key, item in mapping.items():
                    plain_key = plain(key, f"{location} key")
                    if type(plain_key) not in _YAML_SCALAR_TYPES:
                        raise _NotPlainDataError(
                            f"YAML output must contain plain data; got {type(key).__name__} key "
                            + f"at {location}. Use str, int, float or bool keys."
                        )
                    plain_mapping[plain_key] = plain(item, f"{location}[{key!r}]")
                return plain_mapping
            if isinstance(value, (list, tuple)):
                items = cast("list[object] | tuple[object, ...]", value)
                return [plain(item, f"{location}[{index}]") for index, item in enumerate(items)]
            raise _NotPlainDataError(
                f"YAML output must contain plain data; got {type(value).__name__} at {location}. "
                + "Convert DataFrames with .to_dict() and dataclasses with dataclasses.asdict()."
            )

        try:
            content = yaml.safe_dump(plain(data, "root"), default_flow_style=False)
        except _NotPlainDataError as not_plain:
            try:
                content = yaml.dump(data, default_flow_style=False)
            except (TypeError, yaml.YAMLError) as e:
                raise TypeError(str(not_plain)) from e
            warnings.warn(
                f"{not_plain} It was written with Python-specific YAML tags; a later release "
                + "will refuse it.",
                LossyOutputWarning,
                stacklevel=2,
            )
        # The text is encoded, so writing it runs no code of the value's: the whole write is
        # pivot's own I/O.
        with stage_io.output_io(path):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)

    @override
    def empty(self) -> T:
        return self.empty_factory()


@dataclasses.dataclass(frozen=True)
class Text(Loader[str, str]):
    """Plain text file loader.

    Line endings round-trip exactly: neither load nor save translates ``\\r``,
    ``\\r\\n`` or ``\\n``. Saves atomically via temp file + rename to prevent corruption.
    """

    @override
    def load(self, path: pathlib.Path) -> str:
        with path.open(newline="") as f:
            return f.read()

    @override
    def save(self, data: str, path: pathlib.Path) -> None:
        if not isinstance(data, str):  # pyright: ignore[reportUnnecessaryIsInstance] - runtime validation for misuse
            raise TypeError(f"Text save expects str, got {type(data).__name__}")  # pyright: ignore[reportUnreachable]

        # The text is the value itself, so the whole write is pivot's own I/O.
        with stage_io.output_io(path):
            _write_text_atomically(path, [data], suffix=".txt.tmp", newline="")

    @override
    def empty(self) -> str:
        return ""


@dataclasses.dataclass(frozen=True)
class JSONL(Loader[list[dict[str, Any]], list[dict[str, Any]]]):
    """JSONL (JSON Lines) file loader - one JSON object per line.

    Saves atomically via temp file + rename. Reports line numbers on parse errors.
    """

    @override
    def load(self, path: pathlib.Path) -> list[dict[str, Any]]:
        results = list[dict[str, Any]]()
        with path.open() as f:
            for line_num, line in enumerate(f, 1):
                if line.strip():
                    try:
                        results.append(json.loads(line))
                    except json.JSONDecodeError as e:
                        raise ValueError(f"Invalid JSON at {path}:{line_num}: {e}") from e
        return results

    @override
    def save(self, data: list[dict[str, Any]], path: pathlib.Path) -> None:
        if not isinstance(data, list):  # pyright: ignore[reportUnnecessaryIsInstance] - runtime validation for misuse
            raise TypeError(f"JSONL save expects list, got {type(data).__name__}")  # pyright: ignore[reportUnreachable]

        # `json.dumps` of each item runs the value's own code, so only creating the file and
        # putting it in place are pivot's own I/O.
        _write_text_atomically(
            path, (json.dumps(item) + "\n" for item in data), suffix=".jsonl.tmp"
        )

    @override
    def empty(self) -> list[dict[str, Any]]:
        return []


_DATAFRAME_METADATA_KEY = "__pivot_dataframe_metadata__"
_DATAFRAME_METADATA_VERSION = 1
_DATAFRAME_METADATA_FIELDS = frozenset({"version", "columns", "temporal_columns"})


def _json_default(value: object) -> object:
    """Convert the non-JSON scalars pandas hands back from object columns."""
    if value is pandas.NaT:
        return None
    if isinstance(value, numpy.ndarray):
        return value.tolist()
    if isinstance(value, numpy.generic):
        return value.item()
    if isinstance(value, (datetime.datetime, datetime.date)):
        return value.isoformat()
    if isinstance(value, datetime.timedelta):
        return pandas.Timedelta(value).isoformat()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _replace_nonfinite(value: object) -> object:
    """Map NaN/inf anywhere inside a nested value to None (JSON has no NaN)."""
    if isinstance(value, (numpy.ndarray, numpy.generic)):
        value = cast("object", value.tolist())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (list, tuple)):
        items = cast("list[object] | tuple[object, ...]", value)
        return [_replace_nonfinite(item) for item in items]
    if isinstance(value, dict):
        mapping = cast("dict[object, object]", value)
        return {key: _replace_nonfinite(item) for key, item in mapping.items()}
    return value


_OUT_OF_NANOSECOND_RANGE = "value outside the nanosecond range"


def _as_nanoseconds(series: pandas.Series[Any]) -> pandas.Series[Any]:
    """Convert a datetime or timedelta column to nanosecond resolution, or raise TypeError.

    A ``datetime64[us]`` 9999-12-31 overflows the nanosecond range; numpy's own cast
    wraps it silently to an unrelated date, so pandas' checked conversion is required.
    """
    try:
        return series.dt.as_unit("ns")
    except (pandas.errors.OutOfBoundsDatetime, pandas.errors.OutOfBoundsTimedelta) as e:
        raise TypeError(f"{_OUT_OF_NANOSECOND_RANGE}: {e}") from e


def _iso_datetime_texts(series: pandas.Series[Any], suffix: str = "") -> list[str]:
    """JSON texts for a naive datetime64 column: quoted ISO 8601 with nanoseconds, NaT as null.

    ISO texts contain only digits, "-", ":", "T", "." and the suffix, so they need no escaping.
    """
    values = series.to_numpy(dtype="datetime64[ns]")
    texts: list[str] = numpy.datetime_as_string(values, unit="ns").tolist()
    return ["null" if text == "NaT" else f'"{text}{suffix}"' for text in texts]


def _encode_jsonl_column(
    series: pandas.Series[Any], encoder: json.JSONEncoder
) -> tuple[list[str], str, dict[str, object] | None]:
    """Encode one column: its JSON value texts, the dtype as written, and temporal metadata."""
    dtype = series.dtype
    if pandas.api.types.is_float_dtype(dtype):
        if isinstance(dtype, numpy.dtype) and dtype.itemsize > numpy.dtype("float64").itemsize:
            raise TypeError(f"unsupported extended-precision floating dtype {dtype}")
        # repr() is the shortest text that parses back to the identical float;
        # pandas.to_json rounds to at most 15 significant digits.
        floats: list[float] = series.to_numpy(dtype="float64", na_value=math.nan).tolist()
        return [repr(v) if math.isfinite(v) else "null" for v in floats], str(dtype), None
    if isinstance(dtype, numpy.dtype) and dtype.kind in "iu":
        return series.astype(str).tolist(), str(dtype), None
    if isinstance(dtype, numpy.dtype) and dtype.kind == "b":
        return numpy.where(series.to_numpy(), "true", "false").tolist(), str(dtype), None
    if pandas.api.types.is_object_dtype(dtype) and pandas.api.types.infer_dtype(
        series, skipna=True
    ) in ("date", "datetime"):
        try:
            series = pandas.Series(pandas.to_datetime(series))
        except pandas.errors.OutOfBoundsDatetime as e:
            # A subclass of ValueError: catch it first so a 9999-12-31 names its real cause.
            raise TypeError(f"{_OUT_OF_NANOSECOND_RANGE}: {e}") from e
        except ValueError as e:
            # Mixed UTC offsets, or naive and aware values together, have no single dtype.
            raise TypeError(f"datetime values with no single timezone: {e}") from e
        dtype = series.dtype
    if isinstance(dtype, pandas.DatetimeTZDtype):
        # Values are ISO UTC text; metadata must rebuild the original zone semantics.
        series = _as_nanoseconds(series)
        timezone = str(dtype.tz)
        try:
            reconstructed_dtype = pandas.DatetimeTZDtype(tz=timezone)
        except (KeyError, TypeError, ValueError) as e:
            raise TypeError(f"cannot round-trip timezone {timezone!r}") from e
        if str(reconstructed_dtype.tz) != timezone:
            raise TypeError(f"cannot round-trip timezone {timezone!r}")
        for timestamp in series.dropna():
            original_offset = timestamp.utcoffset()
            reconstructed_offset = timestamp.tz_convert(reconstructed_dtype.tz).utcoffset()
            if original_offset != reconstructed_offset:
                raise TypeError(f"cannot round-trip timezone {timezone!r}")
        metadata: dict[str, object] = {"kind": "datetime", "timezone": timezone}
        return (
            _iso_datetime_texts(series.dt.tz_convert("UTC").dt.tz_localize(None), suffix="Z"),
            str(dtype),
            metadata,
        )
    if pandas.api.types.is_datetime64_dtype(dtype):
        return (
            _iso_datetime_texts(_as_nanoseconds(series)),
            str(dtype),
            {"kind": "datetime", "timezone": None},
        )
    if pandas.api.types.is_timedelta64_dtype(dtype):
        deltas = cast("list[pandas.Timedelta]", _as_nanoseconds(series).tolist())
        return (
            ["null" if delta is pandas.NaT else f'"{delta.isoformat()}"' for delta in deltas],
            str(dtype),
            {"kind": "timedelta"},
        )
    missing: list[bool] = series.isna().tolist()
    cells = [
        None if is_missing else cell
        for cell, is_missing in zip(cast("list[object]", series.tolist()), missing, strict=True)
    ]
    encoded = list[str]()
    for cell in cells:
        try:
            encoded.append(encoder.encode(cell))
        except ValueError:
            encoded.append(encoder.encode(_replace_nonfinite(cell)))
    return encoded, str(dtype), None


def _restore_temporal_jsonl_column(
    series: pandas.Series[Any], metadata: collections_abc.Mapping[str, object]
) -> pandas.Series[Any]:
    """Restore a writer-marked temporal column; never infer temporal dtypes from strings."""
    kind = metadata["kind"]
    if kind == "timedelta":
        return pandas.Series(pandas.to_timedelta(series))
    if kind != "datetime":
        raise ValueError(f"Unsupported DataFrameJSONL temporal metadata kind: {kind!r}")
    timezone = metadata["timezone"]
    if timezone is None:
        return pandas.Series(pandas.to_datetime(series, format="ISO8601"))
    if not isinstance(timezone, str):
        raise ValueError(f"Invalid DataFrameJSONL timezone metadata: {timezone!r}")
    parsed = pandas.to_datetime(series, format="ISO8601", utc=True)
    return pandas.Series(parsed.dt.tz_convert(timezone))


# Columns as (label, dtype) in order; a label is an int when its entry says "label": "int".
_JsonlHeader = tuple[list[tuple[str | int, str]], dict[str, collections_abc.Mapping[str, object]]]


def _parse_jsonl_header(record: object, path: pathlib.Path) -> _JsonlHeader | None:
    """Return the columns and temporal metadata of a header record, or None for a data row.

    Only a record with exactly the header's shape is the header: one key, the reserved
    name, holding exactly ``version``, ``columns`` and ``temporal_columns``. Any other
    first record, including a row of a column with the reserved name, is data.
    """
    if not isinstance(record, dict):
        return None
    outer = cast("dict[object, object]", record)
    if set(outer) != {_DATAFRAME_METADATA_KEY}:
        return None
    raw_metadata = outer[_DATAFRAME_METADATA_KEY]
    if not isinstance(raw_metadata, dict):
        return None
    metadata = cast("dict[object, object]", raw_metadata)
    if metadata.keys() != _DATAFRAME_METADATA_FIELDS:
        return None
    if metadata["version"] != _DATAFRAME_METADATA_VERSION:
        raise ValueError(f"Unsupported DataFrameJSONL metadata version at {path}")
    raw_columns = metadata["columns"]
    if not isinstance(raw_columns, list):
        raise ValueError(f"Invalid DataFrameJSONL column metadata at {path}")
    columns = list[tuple[str | int, str]]()
    for raw_column in cast("list[object]", raw_columns):
        column = cast("dict[object, object]", raw_column) if isinstance(raw_column, dict) else {}
        name = column.get("name")
        dtype = column.get("dtype")
        label_type = column.get("label", "str")
        if (
            not isinstance(name, str)
            or not isinstance(dtype, str)
            or label_type not in ("str", "int")
        ):
            raise ValueError(f"Invalid DataFrameJSONL column metadata at {path}")
        columns.append((int(name) if label_type == "int" else name, dtype))
    raw_temporal = metadata["temporal_columns"]
    if not isinstance(raw_temporal, dict):
        raise ValueError(f"Invalid DataFrameJSONL temporal metadata at {path}")
    temporal_columns = dict[str, collections_abc.Mapping[str, object]]()
    for name, column_metadata in cast("dict[object, object]", raw_temporal).items():
        if not isinstance(name, str) or not isinstance(column_metadata, dict):
            raise ValueError(f"Invalid DataFrameJSONL temporal column metadata at {path}")
        temporal_columns[name] = cast("collections_abc.Mapping[str, object]", column_metadata)
    return columns, temporal_columns


def _create_output_file(path: pathlib.Path, mode: str) -> IO[Any]:
    """Open ``path`` for a writer that encodes its value as it writes it.

    Creating the file is pivot's own I/O; what the caller writes into it is not, because that
    encoding runs the value's own code.
    """
    with stage_io.output_io(path):
        return open(path, mode)  # noqa: SIM115 - the caller closes it; only creating it is marked


def _write_text_atomically(
    path: pathlib.Path,
    chunks: collections_abc.Iterable[str],
    *,
    suffix: str,
    newline: str | None = None,
) -> None:
    """Write ``chunks`` to ``path`` through a temporary file beside it, then rename it into place.

    Creating the file and renaming it are pivot's own I/O. Writing ``chunks`` is pivot's own only
    when the caller already holds the text (it brackets this call with ``stage_io.output_io``);
    a caller that encodes as it writes leaves it unmarked, because that runs the value's code.
    """
    with stage_io.output_io(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_path_str = tempfile.mkstemp(dir=path.parent, suffix=suffix)
    try:
        with os.fdopen(fd, "w", newline=newline) as f:
            f.writelines(chunks)
        with stage_io.output_io(path):
            os.rename(tmp_path_str, path)
    except Exception:
        tmp_path = pathlib.Path(tmp_path_str)
        if tmp_path.exists():
            tmp_path.unlink()
        raise


_PICK_ANOTHER_FORMAT = (
    "or pick another format for this output, e.g. Annotated[pd.DataFrame, Pickle()]."
)


def _write_old_jsonl_format(
    data: pandas.DataFrame, path: pathlib.Path, message: str, error: Exception
) -> None:
    """Write the headerless pandas JSONL Pivot wrote before, with a warning.

    A value the old writer also refused is still refused.
    """
    try:
        content = data.to_json(lines=True, orient="records")
    except (TypeError, ValueError, OverflowError):
        raise TypeError(message) from error
    warnings.warn(
        f"{message} It was written in the old headerless format (dates as epoch "
        + "milliseconds, other cells as pandas renders them); a later release will refuse it.",
        LossyOutputWarning,
        stacklevel=3,
    )
    # pandas rendered the text already, so the whole write is pivot's own I/O.
    with stage_io.output_io(path):
        _write_text_atomically(path, [content], suffix=".jsonl.tmp")


@dataclasses.dataclass(frozen=True)
class DataFrameJSONL(Loader["pandas.DataFrame", "pandas.DataFrame"]):
    """JSONL (JSON Lines) file loader that returns a pandas DataFrame.

    One JSON object per row; the index is not written. The first line is a
    ``{"__pivot_dataframe_metadata__": ...}`` JSON object recording every column's
    name and dtype, in order, plus how temporal columns were written. A non-Pivot
    JSONL reader sees that explicit metadata record followed by normal row records;
    it can skip the first line to read the data rows unchanged. Only a first line
    with exactly the header's shape is read as the header, so a column may have any
    name, including ``__pivot_dataframe_metadata__``.

    A file without the header (written by another tool, or by Pivot before the
    header existed) loads exactly as ``pandas.read_json(path, lines=True,
    orient="records", convert_dates=False)`` reads it, pandas' float parser included,
    so external inputs give the same values they always did. The exactness below
    applies to files Pivot writes with the header.

    - a zero-row frame keeps its columns and dtypes; str and int column labels
      come back with their type.

    - floats: written as the shortest exact text, read back bit-identical
      (NaN and +/-inf are written as ``null`` and read back as NaN).
    - ``datetime.date``/``datetime`` objects and ``datetime64`` columns: written as
      ISO 8601 with nanoseconds and restored only when the metadata marks the
      column temporal. Original tz-aware dtype zones are retained.
    - ``timedelta64`` columns: written as ISO 8601 durations and restored from
      metadata, including all-null columns.
    - strings remain strings, including ISO-shaped strings.

    A frame the exact format cannot hold is written in the old headerless pandas
    format with a ``LossyOutputWarning`` naming the column or label: ``Decimal``,
    ``set``, ``bytes`` or other object cells, a timezone that cannot be rebuilt from
    its name, datetimes with mixed UTC offsets, a date outside the nanosecond range,
    a label that is neither str nor int, or an int and a str label with the same text.
    A frame that format also cannot hold raises ``TypeError``. Saves atomically via
    temp file + rename.
    """

    imports_on_load: ClassVar[frozenset[str]] = frozenset({"pandas"})
    imports_on_save: ClassVar[frozenset[str]] = frozenset({"pandas", "numpy"})

    @override
    def load(self, path: pathlib.Path, *, max_rows: int | None = None) -> pandas.DataFrame:
        """Load all rows, or at most ``max_rows`` data records after the metadata header."""
        with path.open() as f:
            first_line = f.readline()
        header: _JsonlHeader | None = None
        if first_line.strip():
            try:
                first_record = cast("object", json.loads(first_line))
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON at {path}:1: {e}") from e
            header = _parse_jsonl_header(first_record, path)
        if header is None:
            return pandas.read_json(
                path, lines=True, orient="records", convert_dates=False, nrows=max_rows
            )
        records = list[object]()
        with path.open() as f:
            next(f)
            for line_num, line in enumerate(f, 2):
                if not line.strip():
                    continue
                try:
                    records.append(cast("object", json.loads(line)))
                except json.JSONDecodeError as e:
                    raise ValueError(f"Invalid JSON at {path}:{line_num}: {e}") from e
                if max_rows is not None and len(records) >= max_rows:
                    break
        columns, temporal_columns = header
        labels = [label for label, _ in columns]
        if not records:
            # No row records carry the keys, so the header alone gives the schema.
            return pandas.DataFrame(
                {
                    label: pandas.Series([], dtype=pandas.api.types.pandas_dtype(dtype))
                    for label, dtype in columns
                }
            )
        frame = pandas.DataFrame(records)
        names = [str(label) for label in labels]
        if list(frame.columns) != names:
            raise ValueError(
                f"DataFrameJSONL rows at {path} have columns {list(frame.columns)}, "
                + f"but the metadata header declares {names}"
            )
        for name, metadata in temporal_columns.items():
            frame[name] = _restore_temporal_jsonl_column(frame[name], metadata)
        for name, (_, dtype) in zip(names, columns, strict=True):
            # An all-null float column has only nulls in its rows; restore its dtype.
            float_dtype = pandas.api.types.pandas_dtype(dtype)
            if pandas.api.types.is_float_dtype(float_dtype):
                frame[name] = frame[name].astype(float_dtype)
        frame.columns = pandas.Index(labels)
        return frame

    def row_count(self, path: pathlib.Path) -> int:
        """Count data records, skipping the metadata header on the first line."""
        count = 0
        with path.open() as f:
            for line_num, line in enumerate(f, 1):
                if not line.strip():
                    continue
                if line_num == 1:
                    try:
                        record = cast("object", json.loads(line))
                    except json.JSONDecodeError as e:
                        raise ValueError(f"Invalid JSON at {path}:{line_num}: {e}") from e
                    if _parse_jsonl_header(record, path) is not None:
                        continue
                count += 1
        return count

    @override
    def save(self, data: pandas.DataFrame, path: pathlib.Path) -> None:
        if not isinstance(data, pandas.DataFrame):  # pyright: ignore[reportUnnecessaryIsInstance] - runtime validation for misuse
            raise TypeError(f"DataFrameJSONL save expects DataFrame, got {type(data).__name__}")  # pyright: ignore[reportUnreachable]
        if not data.columns.is_unique:
            duplicated = sorted({str(c) for c in data.columns[data.columns.duplicated()]})
            raise ValueError(
                f"DataFrameJSONL requires unique column names, duplicated: {duplicated}"
            )

        encoder = json.JSONEncoder(allow_nan=False, separators=(",", ":"), default=_json_default)
        names = list[str]()
        column_schema = list[dict[str, str]]()
        # Stubs type labels as str; at runtime a label is any hashable. tolist() turns
        # numpy integer labels into Python ints.
        for label in cast("list[object]", data.columns.tolist()):
            if isinstance(label, int) and not isinstance(label, bool):
                names.append(str(label))
                column_schema.append({"name": names[-1], "label": "int"})
            elif isinstance(label, str):
                names.append(label)
                column_schema.append({"name": label})
            else:
                message = (
                    f"DataFrameJSONL cannot write column label {label!r} "
                    + f"({type(label).__name__}): labels must be str or int. Rename the "
                    + f"column, {_PICK_ANOTHER_FORMAT}"
                )
                _write_old_jsonl_format(data, path, message, TypeError(message))
                return
        if len(set(names)) != len(names):
            colliding = sorted({name for name in names if names.count(name) > 1})
            message = (
                f"DataFrameJSONL cannot write column labels {colliding}: an int and a str "
                + f"label share the same JSON key. Rename one, {_PICK_ANOTHER_FORMAT}"
            )
            _write_old_jsonl_format(data, path, message, TypeError(message))
            return

        keys = list[str]()
        columns = list[list[str]]()
        temporal_columns = dict[str, dict[str, object]]()
        for position, (string_name, schema) in enumerate(zip(names, column_schema, strict=True)):
            try:
                column, written_dtype, temporal_metadata = _encode_jsonl_column(
                    data.iloc[:, position], encoder
                )
            except TypeError as e:
                message = (
                    f"DataFrameJSONL cannot write column {string_name!r}: {e}. Convert it to "
                    + f"str/int/float/bool/list/dict values, {_PICK_ANOTHER_FORMAT}"
                )
                _write_old_jsonl_format(data, path, message, e)
                return
            columns.append(column)
            keys.append(encoder.encode(string_name) + ":")
            schema["dtype"] = written_dtype
            if temporal_metadata is not None:
                temporal_columns[string_name] = temporal_metadata

        metadata = {
            _DATAFRAME_METADATA_KEY: {
                "version": _DATAFRAME_METADATA_VERSION,
                "columns": column_schema,
                "temporal_columns": temporal_columns,
            }
        }
        rows = (
            "{" + ",".join(map(operator.add, keys, cells)) + "}\n"
            for cells in zip(*columns, strict=True)
        )
        # Every chunk is text this writer already encoded, so the whole write is pivot's own I/O.
        with stage_io.output_io(path):
            _write_text_atomically(
                path,
                itertools.chain([encoder.encode(metadata) + "\n"], rows),
                suffix=".jsonl.tmp",
            )

    @override
    def empty(self) -> pandas.DataFrame:
        return pandas.DataFrame()


@dataclasses.dataclass(frozen=True)
class Pickle[T](Loader[T, T]):
    """Pickle file loader for arbitrary Python objects.

    Warning:
        Pickle executes code during deserialization. Treat every Pickle artifact
        from a cache or remote as trusted code: anyone who can write that
        storage can execute code on a machine that loads it.
    """

    protocol: int = pickle.HIGHEST_PROTOCOL

    @override
    def load(self, path: pathlib.Path) -> T:
        warnings.warn(
            "Loading a Pickle artifact can execute arbitrary code. Treat any cache or remote that supplied it as trusted code.",
            RuntimeWarning,
            stacklevel=2,
        )
        with open(path, "rb") as f:
            return pickle.load(f)  # type: ignore[return-value] - pickle returns Any, user specifies T

    @override
    def save(self, data: T, path: pathlib.Path) -> None:
        # Pickling runs the value's own `__reduce__` and `__getstate__` as it writes, so only
        # creating the file is pivot's own I/O.
        with _create_output_file(path, "wb") as f:
            pickle.dump(data, f, protocol=self.protocol)


@dataclasses.dataclass(frozen=True)
class PathOnly(Loader[pathlib.Path, pathlib.Path]):
    """Loader that hands paths to the stage instead of loading content.

    On load, returns the artifact's path; it may be a file or a directory.
    On save, takes ownership of the file or directory the stage returned by
    moving it to the output path pivot chose. The stage writes its result
    anywhere outside the project (e.g. under ``tempfile.mkdtemp()``) and
    returns that path; it must not reuse the path afterwards.
    """

    @override
    def load(self, path: pathlib.Path) -> pathlib.Path:
        return path

    @override
    def save(self, data: pathlib.Path, path: pathlib.Path) -> None:
        if not data.exists():
            raise FileNotFoundError(f"Stage returned path {data}, which does not exist")
        if data.resolve() == path.resolve():
            return
        if path.exists() or path.is_symlink():
            raise FileExistsError(
                f"Cannot move returned path {data} to {path}: the output path already exists"
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(data, path)


@dataclasses.dataclass(frozen=True)
class MatplotlibFigure(Writer["Figure"]):
    """Save matplotlib figures as images. Write-only.

    Figures are closed after saving to prevent memory leaks.
    Format is inferred from path extension (.png, .pdf, .svg).

    This is a Writer (not Loader) because images cannot be loaded back as Figures.
    To read images, use a separate Reader like PathOnly() and load manually.
    """

    imports_on_save: ClassVar[frozenset[str]] = frozenset({"matplotlib.pyplot"})

    dpi: int = 150
    bbox_inches: Literal["tight"] | None = "tight"
    transparent: bool = False

    def __post_init__(self) -> None:
        if not (1 <= self.dpi <= 2400):
            raise ValueError(f"dpi must be between 1 and 2400, got {self.dpi}")

    @override
    def save(self, data: Figure, path: pathlib.Path) -> None:
        import matplotlib.pyplot as plt

        try:
            data.savefig(  # pyright: ignore[reportUnknownMemberType] - stubs incomplete
                path,
                dpi=self.dpi,
                bbox_inches=self.bbox_inches,
                transparent=self.transparent,
            )
        finally:
            plt.close(data)


def format_extension(fmt: object) -> str:
    """Map loader type to file extension.

    Args:
        fmt: A loader instance (CSV, JSON, YAML, etc.)

    Returns:
        File extension without the dot (e.g., "csv", "json", "pkl")
    """
    match fmt:
        case DataFrameJSONL():
            return "jsonl"
        case CSV():
            return "csv"
        case YAML():
            return "yaml"
        case JSON():
            return "json"
        case Text():
            return "txt"
        case Pickle():
            return "pkl"
        case MatplotlibFigure():
            return "png"
        case _:
            return "dat"
