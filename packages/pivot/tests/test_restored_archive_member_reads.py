"""zipimport's member reader and program code that reads an archive itself, beside the run's
zipimport: a child serves zipimport's own member reader from the archive the run's writes
restore, and code of the program's on the data path reads the archive as the disk stood before
those writes, its table and bytes alike (the accepted file-read case)."""

import functools
import importlib.machinery
import importlib.util
import inspect
import io
import operator
import pathlib
import pkgutil
import sys
import threading
import types
import warnings
import zipimport
from typing import TYPE_CHECKING, Any, cast

import pytest
import xxhash

from pivot import path_walk, restored_archive, restored_load, restored_records, view_finder
from tests import test_restored_archive_replacements as replacement_rows

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

_OWN_MEMBER_READ = cast("Callable[[str, object], bytes]", vars(zipimport)["_get_data"])
_OWN_READ_DIRECTORY = cast("Callable[[str], object]", vars(zipimport)["_read_directory"])
_OWN_INIT = cast("Callable[[object, str], None]", vars(zipimport.zipimporter)["__init__"])
_OWN_GET_FILES = cast("Callable[[object], object]", vars(zipimport.zipimporter)["_get_files"])
_OWN_GET_FILENAME = cast(
    "Callable[[object, str], str]", vars(zipimport.zipimporter)["get_filename"]
)
_OWN_RESOURCE_READER = cast(
    "Callable[[object, str], object]", vars(zipimport.zipimporter)["get_resource_reader"]
)


def _helper_stored_member(archive: str, entry: Any) -> bytes:
    """The stored member the table entry `entry` names, read from the file `archive` itself at
    the offset and size that entry gives."""
    with open(archive, "rb") as opened:
        opened.seek(entry[4] + 26)
        names = int.from_bytes(opened.read(2), "little") + int.from_bytes(opened.read(2), "little")
        opened.seek(entry[4] + 30 + names)
        return opened.read(entry[2])


def _helper_get_data_opening_the_file(loader: Any, pathname: str) -> bytes:
    """A program's own `zipimporter.get_data`, which opens the archive's file itself and reads
    the stored member its loader's table (`_get_files`) holds for `pathname`."""
    archive = cast("str", loader.archive)
    return _helper_stored_member(archive, loader._get_files()[pathname.removeprefix(archive + "/")])


def _helper_module_code_opening_the_file(importer: Any, fullname: str) -> object:
    """A program's own `zipimport._get_module_code`, which opens the archive's file itself and
    compiles the stored `__init__.py` of the package `fullname` its loader's table holds."""
    relpath = f"{fullname}/__init__.py"
    path = f"{importer.archive}/{relpath}"
    source = _helper_stored_member(cast("str", importer.archive), importer._get_files()[relpath])
    return compile(source, path, "exec"), True, path


def _helper_filename_handing_on(importer: object, fullname: str) -> str:
    """A program's own `zipimporter.get_filename`, which hands each lookup to zipimport's."""
    return _OWN_GET_FILENAME(importer, fullname)


def _helper_defined_in_zipimport(source: str, name: str) -> object:
    """`name` as `source`, run with zipimport's namespace as its globals, defines it."""
    defined = dict[str, object]()
    exec(compile(source, "<the program's>", "exec"), zipimport.__dict__, defined)
    return defined[name]


# A member reader of the program's that reads a stored member with zipimport's `_io` and
# `_unpack_uint16`, run with zipimport's namespace as its globals
_MEMBER_READ_SOURCE = """\
def _get_data(archive, toc_entry):
    offset, size = toc_entry[4], toc_entry[2]
    with _io.open_code(archive) as opened:
        opened.seek(offset)
        header = opened.read(30)
        names = _unpack_uint16(header[26:28]) + _unpack_uint16(header[28:30])
        opened.seek(offset + 30 + names)
        return opened.read(size)
"""

# zipimport's own member reader made again by the program over zipimport's namespace from its
# code, and a reader of the program's run there: each reads that namespace, as zipimport's own
# does, but neither is zipimport's own
_CLONED_MEMBER_READ = types.FunctionType(
    cast("types.FunctionType", _OWN_MEMBER_READ).__code__, zipimport.__dict__
)
_EXECUTED_MEMBER_READ = _helper_defined_in_zipimport(_MEMBER_READ_SOURCE, "_get_data")


def _helper_member_read_handing_on(archive: str, toc_entry: object) -> bytes:
    """A program's own `zipimport._get_data`, which hands each member read to zipimport's."""
    return _OWN_MEMBER_READ(archive, toc_entry)


def _helper_directory_read_handing_on(archive: str) -> object:
    """A program's own `zipimport._read_directory`, which hands each read to zipimport's."""
    return _OWN_READ_DIRECTORY(archive)


def _helper_init_handing_on(importer: object, path: str) -> None:
    """A program's own `zipimporter.__init__`, which hands each finder to zipimport's."""
    _OWN_INIT(importer, path)


def _helper_files_handing_on(importer: object) -> object:
    """A program's own `zipimporter._get_files`, which hands each table to zipimport's."""
    return _OWN_GET_FILES(importer)


def _helper_resource_reader_handing_on(importer: object, fullname: str) -> object:
    """A program's own `zipimporter.get_resource_reader`, which hands each reader to
    zipimport's."""
    return _OWN_RESOURCE_READER(importer, fullname)


class _HandingIo:
    """A program's own `zipimport._io`, which hands each open to the `io` module."""

    def open_code(self, path: str) -> object:
        return io.open_code(path)


def _helper_records_overlay(records: dict[str, str]) -> restored_load.Overlay:
    """A child's overlay over the run's earlier writes `records`."""
    return restored_load.Overlay(
        restored_records.RecordsBackend(records, path_walk, None), path_walk, restored_archive
    )


def _helper_member_answer(read: "Callable[[], bytes]") -> object:
    """What `read` of an archive's member gives: its bytes, or its error's type and errno."""
    try:
        return read()
    except OSError as error:
        return type(error).__name__, error.errno


def _helper_loader_entry(data: bytes, archive: str, member: str) -> object:
    """The entry for `member` in the file table of a prediction's loader of the archive at
    `archive` the run's writes restore holding `data` (`restored_archive.Loader`)."""
    read = restored_archive.reads_of(data)
    members = restored_archive.table(read, len(data))
    assert members is not None
    loader = restored_archive.Loader(read, len(data), members, archive, "", restored=None)
    return cast("dict[str, object]", operator.methodcaller("_get_files")(loader))[member]


@pytest.mark.parametrize("left", ["restored", "removed", "a-directory", "as-it-stands"])
def test_zipimports_member_reader_reads_an_archive_as_the_runs_writes_leave_it(
    tmp_path: pathlib.Path, left: str
) -> None:
    """While a child's overlay is installed, zipimport's own member reader (`zipimport._get_data`),
    called by the program's code with lib.zip's path and an entry of its loader's file table,
    gives what the run's call gives once the run's writes leave lib.zip `left`: the member of
    the archive a restore leaves, the open's error where the writes remove it or leave a
    directory, and the disk's bytes where they leave it as it stands."""
    stale = replacement_rows._helper_stored({"m.txt": b"stale"})
    fresh = replacement_rows._helper_stored({"m.txt": b"fresh"})
    held = tmp_path / "held.zip"
    held.write_bytes(fresh)
    read_directory = cast("Callable[[str], dict[str, object]]", vars(zipimport)["_read_directory"])
    toc_entry = read_directory(str(held))["m.txt"]
    before, ran = tmp_path / "before", tmp_path / "ran"
    for root in (before, ran):
        root.mkdir()
        (root / "lib.zip").write_bytes(stale)
    key = xxhash.xxh64(fresh).hexdigest()
    records = {
        "restored": restored_records.record(
            0o100444, restored_records.file_payload(key, str(held))
        ),
        "removed": restored_records.record(0),
        "a-directory": restored_records.record(0o040755),
    }
    if left == "restored":
        (ran / "lib.zip").write_bytes(fresh)
    elif left == "removed":
        (ran / "lib.zip").unlink()
    elif left == "a-directory":
        (ran / "lib.zip").unlink()
        (ran / "lib.zip").mkdir()
    archive = str(before / "lib.zip")
    entry = (
        _helper_loader_entry(fresh, archive, "m.txt")
        if left in records
        else read_directory(archive)["m.txt"]
    )
    overlay = _helper_records_overlay({archive: records[left]} if left in records else {})

    overlay.install(importlib.machinery.PathFinder)
    try:
        served = cast("Callable[[str, object], bytes]", vars(zipimport)["_get_data"])
        predicted = _helper_member_answer(lambda: served(archive, entry))
    finally:
        overlay.close()

    run = _helper_member_answer(lambda: _OWN_MEMBER_READ(str(ran / "lib.zip"), toc_entry))
    assert predicted == run
    assert (run == b"stale") == (left == "as-it-stands")


def test_a_member_entry_a_programs_own_reader_read_off_the_disk_is_read_from_the_disk(
    tmp_path: pathlib.Path,
) -> None:
    """The program's own reader of an archive's directory (`zipimport._read_directory` replaced)
    reads lib.zip's table off the disk as it stands before the run, which an earlier stage's
    restore changes. zipimport's own member reader, called with an entry of that table while a
    child's overlay is installed, reads the member from the disk with it, as that reader reads
    it: the bytes standing before the run, not the restored ones (the accepted file-read
    case)."""
    fresh = replacement_rows._helper_stored({"m.txt": b"fresh"})
    held = tmp_path / "held.zip"
    held.write_bytes(fresh)
    archive = tmp_path / "lib.zip"
    archive.write_bytes(replacement_rows._helper_stored({"m.txt": b"stale"}))
    table = cast("dict[str, object]", _helper_directory_read_handing_on(str(archive)))
    record = restored_records.record(
        0o100444, restored_records.file_payload(xxhash.xxh64(fresh).hexdigest(), str(held))
    )
    overlay = _helper_records_overlay({str(archive): record})

    overlay.install(importlib.machinery.PathFinder)
    try:
        served = cast("Callable[[str, object], bytes]", vars(zipimport)["_get_data"])
        predicted = served(str(archive), table["m.txt"])
    finally:
        overlay.close()

    assert predicted == b"stale"


def test_a_childs_overlay_sets_zipimports_member_reader_back_as_it_closes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A child's overlay replaces zipimport's own member reader while it is installed and sets
    it back as it closes; a program's replacement of that reader made meanwhile stays."""
    # Undone last, so zipimport's own reader stands after the test, whatever the overlay leaves.
    monkeypatch.setattr(zipimport, "_get_data", _OWN_MEMBER_READ)
    overlay = _helper_records_overlay({})

    overlay.install(importlib.machinery.PathFinder)
    try:
        served = vars(zipimport)["_get_data"]
    finally:
        overlay.close()
    after = vars(zipimport)["_get_data"]
    overlay.install(importlib.machinery.PathFinder)
    try:
        monkeypatch.setattr(zipimport, "_get_data", _helper_member_read_handing_on)
    finally:
        overlay.close()

    assert served is not _OWN_MEMBER_READ
    assert after is _OWN_MEMBER_READ
    assert vars(zipimport)["_get_data"] is _helper_member_read_handing_on


def test_a_childs_served_member_reader_is_a_function_named_as_zipimports_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The member reader a child's overlay puts in zipimport's place is a function with the name,
    qualified name, module and docstring of zipimport's own, so code that inspects
    `zipimport._get_data` sees what it sees in a worker."""
    monkeypatch.setattr(zipimport, "_get_data", _OWN_MEMBER_READ)
    overlay = _helper_records_overlay({})

    overlay.install(importlib.machinery.PathFinder)
    try:
        served = vars(zipimport)["_get_data"]
    finally:
        overlay.close()

    shown = ("__name__", "__qualname__", "__module__", "__doc__")
    assert inspect.isfunction(served)
    assert [getattr(served, name, None) for name in shown] == [
        getattr(_OWN_MEMBER_READ, name) for name in shown
    ]


def test_the_served_member_reader_reads_a_relative_archive_against_each_reads_directory(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """zipimport's member reader in a child, called with the relative path lib.zip and an entry
    of a prediction's loader's table, reads, as zipimport's open of that path does, the lib.zip
    of the working directory of each read: in `restored`, the one an earlier stage's restore
    leaves; in `other`, after a change of directory, the one standing there."""
    fresh = replacement_rows._helper_stored({"m.txt": b"fresh"})
    held = tmp_path / "held.zip"
    held.write_bytes(fresh)
    restored, other = tmp_path / "restored", tmp_path / "other"
    restored.mkdir()
    other.mkdir()
    (other / "lib.zip").write_bytes(replacement_rows._helper_stored({"m.txt": b"other"}))
    record = restored_records.record(
        0o100444, restored_records.file_payload(xxhash.xxh64(fresh).hexdigest(), str(held))
    )
    entry = _helper_loader_entry(fresh, "lib.zip", "m.txt")
    monkeypatch.setattr(zipimport, "_get_data", _OWN_MEMBER_READ)
    overlay = _helper_records_overlay({str(restored / "lib.zip"): record})
    read = dict[str, bytes]()

    overlay.install(importlib.machinery.PathFinder)
    try:
        served = cast("Callable[[str, object], bytes]", vars(zipimport)["_get_data"])
        for directory in (restored, other):
            monkeypatch.chdir(directory)
            read[directory.name] = served("lib.zip", entry)
    finally:
        overlay.close()

    assert read == {"restored": b"fresh", "other": b"other"}


# Each way code of the program's on the data path reads an archive, handing each read on to
# zipimport's own or reading the file itself, by the zipimport name the program sets (a name of
# zipimport or `zipimporter.<method>`, the reader's name up to any `-`) and its value
_READERS = {
    "_get_data": _helper_member_read_handing_on,
    "_get_data-made-from-its-code": _CLONED_MEMBER_READ,
    "_get_data-run-in-its-namespace": _EXECUTED_MEMBER_READ,
    "_get_module_code-opening-the-file": _helper_module_code_opening_the_file,
    "_io": _HandingIo(),
    "_read_directory": _helper_directory_read_handing_on,
    "zipimporter.__init__": _helper_init_handing_on,
    "zipimporter._get_files": _helper_files_handing_on,
    "zipimporter.get_data-opening-the-file": _helper_get_data_opening_the_file,
    "zipimporter.get_filename": _helper_filename_handing_on,
    "zipimporter.get_resource_reader": _helper_resource_reader_handing_on,
}

# What stood before an earlier stage's restore: lib.zip with the member it restores holding the
# same bytes, shorter bytes, or no such member, or no lib.zip
_STOOD = ("same-bytes", "changed-bytes", "member-added", "no-archive")


def _helper_stood(
    members: dict[str, bytes], member: str, shorter: bytes, stood: str
) -> dict[str, bytes] | None:
    """The members of lib.zip as `stood` (`_STOOD`) gives them before a restore leaves
    `members`: `member` holding the same bytes, `shorter` ones or none, each other member as it
    is and where it is; None where no lib.zip stood."""
    if stood == "no-archive":
        return None
    held = dict(members)
    if stood == "changed-bytes":
        held[member] = shorter
    elif stood == "member-added":
        del held[member]
    return held


# A module the import system finds in no archive that stands
_NOT_FOUND = ("ModuleNotFoundError", "No module named 'rr_one'")


def _helper_assert_pre_run(
    answers: dict[str, tuple[object, list[str]]], stood: str, absent: object
) -> None:
    """Assert that the prediction's answer (`restored`) is a start's before the run (`before`,
    else `absent` where nothing stood), which is the run's (`ran`) only where the restore leaves
    the bytes that stood (`stood`, `_STOOD`)."""
    before = answers.get("before", (absent, []))
    assert answers["restored"] == before
    assert (before == answers["ran"]) == (stood == "same-bytes")


@pytest.mark.parametrize("stood", _STOOD)
@pytest.mark.parametrize("reader", sorted(_READERS))
@pytest.mark.parametrize("process", sorted(replacement_rows._PROCESSES))
def test_code_the_program_put_on_the_data_path_reads_a_restored_archive_as_a_start_before_the_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, process: str, reader: str, stood: str
) -> None:
    """`rr_one` reads its data.txt through its loader's `get_data` and its resource reader, with
    code of the program's on the data path (`reader`) that hands each read on to zipimport's
    own or reads the archive's file itself: the accepted file-read case. An earlier stage's
    restore leaves lib.zip with a data.txt, stored before the package's code, where one with
    shorter bytes stood, so each member lies elsewhere in it, or none, or no lib.zip. A
    prediction, in a child or in Pivot's own process (`process`), gives with no note what a start
    before the run gives, its table and bytes alike, never one side's table with the other side's
    bytes and never an error zipimport does not raise: where no lib.zip stood, no module. Where
    the restore leaves the bytes that stood, the run's answer."""
    replacement_rows._helper_replace(monkeypatch, reader.partition("-")[0], _READERS[reader])
    standing = _helper_stood(replacement_rows._RESTORED, "rr_one/data.txt", b"stale", stood)

    answers = replacement_rows._helper_pre_run_answers(
        tmp_path,
        monkeypatch,
        replacement_rows._RESTORED,
        standing,
        "rr_one",
        ("DATA", "RESOURCE"),
        predicted=replacement_rows._PROCESSES[process],
    )

    _helper_assert_pre_run(answers, stood, _NOT_FOUND)


def _helper_swapped_get_data(archive: str) -> types.CodeType:
    """Code for `zipimporter.get_data` that reads sig.txt from the archive at `archive`, with that
    archive's own table, whatever path it is asked for."""
    source = (
        "def get_data(self, pathname):\n"
        f"    return _get_data({archive!r}, _read_directory({archive!r})['sig.txt'])\n"
    )
    made = compile(source, "<the program's>", "exec").co_consts
    return next(code for code in made if isinstance(code, types.CodeType))


@pytest.mark.parametrize("process", sorted(replacement_rows._PROCESSES))
def test_a_loader_method_whose_code_the_program_swapped_reads_another_archive_from_the_disk(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, process: str
) -> None:
    """The program swapped the code of zipimport's own `zipimporter.get_data`, in place, for code
    that reads sig.txt from sig.zip, an archive the run's writes leave alone on the disk: the
    function is still zipimport's own, so Pivot sees no replacement. `rr_one`, from lib.zip as an
    earlier stage's restore leaves it, reads its data.txt through that `get_data`. A prediction,
    in a child or in Pivot's own process (`process`), reads sig.zip from the disk with its own
    table, as the run does."""
    sig = tmp_path / "sig.zip"
    sig.write_bytes(
        replacement_rows._helper_stored({"pad.txt": b"stored first", "sig.txt": b"sig"})
    )
    swapped = _helper_swapped_get_data(str(sig))
    monkeypatch.setattr(vars(zipimport.zipimporter)["get_data"], "__code__", swapped)

    answers = replacement_rows._helper_pre_run_answers(
        tmp_path,
        monkeypatch,
        replacement_rows._RESTORED,
        None,
        "rr_one",
        ("DATA",),
        predicted=replacement_rows._PROCESSES[process],
    )

    assert answers["restored"] == answers["ran"] == ((b"sig",), [])


# A module of the program's, outside the archive, that replaces zipimport's member reader with
# one of its own that opens the archive's file and reads a stored member at the offset and size
# its table entry gives, then imports `rr_one`
_FILE_READER_SETTER = b"""\
import zipimport


def _read(archive, toc_entry):
    offset, size = toc_entry[4], toc_entry[2]
    with open(archive, "rb") as opened:
        opened.seek(offset + 26)
        names = int.from_bytes(opened.read(2), "little") + int.from_bytes(opened.read(2), "little")
        opened.seek(offset + 30 + names)
        return opened.read(size)


zipimport._get_data = _read
import rr_one

DATA = rr_one.DATA
"""

# A module of the program's, outside the archive, that replaces zipimport's member reader with
# one handing each read on to the reader zipimport held as the module ran, then imports `rr_one`
_HANDING_ON_SETTER = b"""\
import zipimport

held = zipimport._get_data
zipimport._get_data = lambda archive, toc_entry: held(archive, toc_entry)
import rr_one

DATA = rr_one.DATA
"""


@pytest.mark.parametrize("stood", _STOOD)
@pytest.mark.parametrize(
    "setter",
    [
        pytest.param(_FILE_READER_SETTER, id="opening-the-file"),
        pytest.param(_HANDING_ON_SETTER, id="handing-on-to-the-reader-it-held"),
    ],
)
def test_a_member_reader_a_program_sets_while_a_prediction_runs_reads_as_a_start_before_the_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, setter: bytes, stood: str
) -> None:
    """`rr_setter`, a module of the program's beside lib.zip, replaces zipimport's member reader,
    in a prediction once its overlay is installed, with one of its own (the accepted file-read
    case): one that opens the archive's file itself, or one that hands each read on to the
    reader zipimport held then, in a prediction the reader the overlay serves. It then imports
    `rr_one` from lib.zip, which an earlier stage's restore leaves with a longer data.txt,
    stored first, than the one that stood, or one where none stood, or where no lib.zip stood. A
    prediction gives, with no note, what a start before the run gives, its table and bytes
    alike, never one side's table with the other side's bytes: where no lib.zip stood, no
    module. Where the restore leaves the bytes that stood, the run's answer."""
    answers = replacement_rows._helper_pre_run_answers(
        tmp_path,
        monkeypatch,
        replacement_rows._RESTORED,
        _helper_stood(replacement_rows._RESTORED, "rr_one/data.txt", b"stale", stood),
        "rr_setter",
        ("DATA",),
        outside={"rr_setter.py": setter},
        reset=lambda: monkeypatch.setattr(zipimport, "_get_data", _OWN_MEMBER_READ),
    )

    _helper_assert_pre_run(answers, stood, _NOT_FOUND)


# A module of the program's, beside lib.zip, that holds zipimport's member reader as it is imported
_HOLDER = b"import zipimport\n\nREAD = zipimport._get_data\n"

# A package that reads its data.txt with the reader `rr_holder` holds and its loader's table entry
_HELD_READER_INIT = b"""\
import rr_holder

ENTRY = __loader__._get_files()["rr_one/data.txt"]
DATA = rr_holder.READ(__loader__.archive, ENTRY)
"""


@pytest.mark.parametrize("stood", _STOOD)
def test_zipimports_member_reader_held_as_a_prediction_runs_reads_as_its_process_serves_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, stood: str
) -> None:
    """`rr_one`, from lib.zip as an earlier stage's restore leaves it, reads its data.txt with
    zipimport's member reader as `rr_holder`, a module of the program's, held it once the
    prediction ran, and its loader's table entry. In a child, whose overlay serves that reader,
    it reads the bytes the restore leaves: the run's answer whatever stood. In Pivot's own
    process, which serves none, zipimport's own reader reads the disk as it stood before the run:
    the stale bytes; where the member did not stand, the `KeyError` a start before the run meets
    as it looks the member up; and where no lib.zip stood, the error zipimport's own read meets
    opening it."""
    restored = {"rr_one/data.txt": b"fresh, and longer", "rr_one/__init__.py": _HELD_READER_INIT}
    standing = _helper_stood(restored, "rr_one/data.txt", b"stale", stood)
    found = dict[str, dict[str, tuple[object, list[str]]]]()
    for process, predicted in replacement_rows._PROCESSES.items():
        (tmp_path / process).mkdir()
        found[process] = replacement_rows._helper_pre_run_answers(
            tmp_path / process,
            monkeypatch,
            restored,
            standing,
            "rr_one",
            ("DATA",),
            predicted=predicted,
            outside={"rr_holder.py": _HOLDER},
        )

    assert found["child"]["restored"] == found["child"]["ran"]
    unopened = ("FileNotFoundError", "[Errno 2] No such file or directory: '<root>/lib.zip'")
    _helper_assert_pre_run(found["pivots-own-process"], stood, unopened)


# A package that replaces zipimport's `_io` with one handing each open to the `io` module, then
# loads another module of its archive through its loader's deprecated `load_module`, with that
# call's warning silenced
_LATE_IO_INIT = b"""\
import io
import warnings
import zipimport


class _Io:
    @staticmethod
    def open_code(path):
        return io.open_code(path)


zipimport._io = _Io()
with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    LOADED = __spec__.loader.load_module("rr_late_loaded").VALUE
"""

# A package that replaces zipimport's member reader with one handing each read on to the reader
# zipimport held then, then reads its data.txt, stored before its code, as text through its
# resource reader
_LATE_READER_INIT = b"""\
import importlib.resources
import zipimport

held = zipimport._get_data
zipimport._get_data = lambda archive, toc_entry: held(archive, toc_entry)
TEXT = importlib.resources.files(__name__).joinpath("data.txt").read_text()
"""

# Each package of `rr_late` that replaces a reader as it runs: its members as the restore leaves
# them, the member that restore changes and that member's shorter bytes before it, the values
# read, and the module zipimport then finds in no archive where no lib.zip stood
_LATE = {
    "io-then-load-module": (
        {
            "rr_late_loaded.py": b"VALUE = 'fresh, and longer'\n",
            "rr_late/__init__.py": _LATE_IO_INIT,
        },
        "rr_late_loaded.py",
        b"VALUE = 'stale'\n",
        ("LOADED",),
        "rr_late_loaded",
    ),
    "member-reader-then-resource-text": (
        {"rr_late/data.txt": b"fresh, and longer", "rr_late/__init__.py": _LATE_READER_INIT},
        "rr_late/data.txt",
        b"stale",
        ("TEXT",),
        "rr_late",
    ),
}


@pytest.mark.parametrize("stood", _STOOD)
@pytest.mark.parametrize("late", sorted(_LATE))
def test_a_reader_a_package_replaces_as_it_runs_reads_a_restored_archive_as_a_start_before(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, late: str, stood: str
) -> None:
    """`rr_late`'s package code, loaded from an archive an earlier stage's restore leaves,
    replaces one of zipimport's readers, then reads another member stored before it (`late`): it
    replaces `_io`, then loads `rr_late_loaded` through its loader's `load_module`, which
    zipimport's own code reads through that `_io`; or it replaces zipimport's member reader with
    one handing each read on to the reader zipimport held then, in a prediction the one the
    overlay serves, then reads data.txt as text through its resource reader. The restore leaves
    a longer member than the one that stood, or one where none stood, or where no lib.zip stood.
    A prediction, with no note, reads it as a start before the run does, its table and bytes
    alike: where no lib.zip stood, zipimport finds no such module in the archive the package was
    read from. Where the restore leaves the bytes that stood, the run's answer."""
    members, member, shorter, reads, missing = _LATE[late]
    held_io = vars(zipimport)["_io"]

    def reset() -> None:
        monkeypatch.setattr(zipimport, "_io", held_io)
        monkeypatch.setattr(zipimport, "_get_data", _OWN_MEMBER_READ)

    answers = replacement_rows._helper_pre_run_answers(
        tmp_path,
        monkeypatch,
        members,
        _helper_stood(members, member, shorter, stood),
        "rr_late",
        reads,
        reset=reset,
    )

    _helper_assert_pre_run(answers, stood, ("ZipImportError", f"can't find module {missing!r}"))


# `rr_held` as an earlier stage's restore leaves it, with a data.txt longer than the one that
# stood, a module its loader loads and a module that did not stand
_HELD_MEMBERS = {
    "rr_held/data.txt": b"fresh, and longer",
    "rr_held/__init__.py": b"",
    "rr_held_child.py": b"VALUE = 'the archive'\n",
    "rr_held_added.py": b"",
}

# lib.zip as it stood before that restore
_HELD_STANDING = {
    "rr_held/data.txt": b"stale",
    "rr_held/__init__.py": b"",
    "rr_held_child.py": b"VALUE = 'the archive'\n",
}

# other.zip as it stands beside lib.zip: its data.txt lies elsewhere than lib.zip's, and it holds
# a member lib.zip lacks and none of lib.zip's modules
_OTHER = {
    "pad.txt": b"stored first",
    "rr_held/__init__.py": b"",
    "rr_held/data.txt": b"other, longer",
    "rr_held/other.txt": b"only in other.zip",
}

# other.zip as an earlier stage's restore leaves it, each member longer than the one that stood
_OTHER_RESTORED = {
    "pad.txt": b"stored first, and padded",
    "rr_held/__init__.py": b"",
    "rr_held/data.txt": b"other restored, longer",
    "rr_held/other.txt": b"only in the restored other.zip",
}


def _helper_record(root: pathlib.Path, members: dict[str, bytes]) -> str:
    """The record of a restore that leaves an archive holding `members`, its object kept in
    `root`."""
    data = replacement_rows._helper_stored(members)
    held = root / "objects" / xxhash.xxh64(data).hexdigest()
    held.parent.mkdir(exist_ok=True)
    held.write_bytes(data)
    return restored_records.record(0o100444, restored_records.file_payload(held.name, str(held)))


def _helper_held_loader_answer(
    root: pathlib.Path,
    form: str,
    monkeypatch: pytest.MonkeyPatch,
    program: "Callable[[Any, pytest.MonkeyPatch], object]",
    *,
    other: dict[str, bytes] | None = None,
) -> object:
    """What `program` gives with the loader that the lookup of `rr_held` in `root`/lib.zip makes
    before the program changes anything. In a prediction (`form` `child`, whose overlay serves
    zipimport's readers, or `pivots-own-process`, which serves none), that loader is a
    `restored_archive.Loader` of the restored `_HELD_MEMBERS`, over lib.zip holding
    `_HELD_STANDING` on the disk. In the run (`ran`) and a start before it (`before`), it is
    zipimport's own loader of lib.zip holding the restored or standing members. other.zip stands
    beside lib.zip holding `_OTHER`, or, where the run's writes restore it holding `other`, holds
    those in the run and in a prediction's restore. An error the program raises is the answer,
    with `<root>` for `root`."""
    root.mkdir()
    predicted = form in ("child", "pivots-own-process")
    archive, beside = root / "lib.zip", root / "other.zip"
    archive.write_bytes(
        replacement_rows._helper_stored(_HELD_MEMBERS if form == "ran" else _HELD_STANDING)
    )
    beside.write_bytes(
        replacement_rows._helper_stored(other if form == "ran" and other is not None else _OTHER)
    )
    overlay = None
    if predicted:
        records = {str(archive): _helper_record(root, _HELD_MEMBERS)}
        if other is not None:
            records[str(beside)] = _helper_record(root, other)
        overlay = restored_load.Overlay(
            restored_records.RecordsBackend(records, path_walk),
            path_walk,
            restored_archive,
            importer=view_finder._held_finder if form == "pivots-own-process" else None,
        )
    try:
        if form == "child":
            assert overlay is not None
            overlay.install(importlib.machinery.PathFinder)
        try:
            found = (
                overlay.path_spec("rr_held", [str(archive)])
                if overlay is not None
                else zipimport.zipimporter(str(archive)).find_spec("rr_held")
            )
            assert found is not None and found.loader is not None
            loader = found.loader
            assert isinstance(
                loader, restored_archive.Loader if predicted else zipimport.zipimporter
            )
            with monkeypatch.context() as program_patch:
                answer = program(loader, program_patch)
        finally:
            if overlay is not None:
                overlay.close()
    except Exception as error:  # noqa: BLE001 - the program's error is compared with the run
        answer = type(error).__name__, str(error)
    finally:
        for key in [key for key in sys.modules if key.startswith("rr_")]:
            del sys.modules[key]
    return replacement_rows._helper_rooted(answer, root)


def _helper_replaced_member_read(
    loader: Any, patch: pytest.MonkeyPatch, *, reader: object
) -> bytes:
    """A program's replacement of zipimport's member reader with `reader`, made after the
    lookup, then a read of data.txt through the held loader."""
    patch.setattr(zipimport, "_get_data", reader)
    return loader.get_data(f"{loader.archive}/rr_held/data.txt")


@pytest.mark.parametrize(
    "reader",
    [
        pytest.param(_CLONED_MEMBER_READ, id="made-from-zipimports-code"),
        pytest.param(_EXECUTED_MEMBER_READ, id="run-in-zipimports-namespace"),
    ],
)
@pytest.mark.parametrize("process", sorted(replacement_rows._PROCESSES))
def test_a_member_reader_replaced_after_lookup_reads_a_held_loader_as_before_the_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, process: str, reader: object
) -> None:
    """A prediction's loader of lib.zip, held from its lookup before the program replaced
    zipimport's member reader with one made from zipimport's code or run in its namespace (code
    on the data path), reads data.txt, which the restore leaves longer than the one that stood.
    In a child and in Pivot's own process, it reads what a start before the run reads, the
    disk's table and bytes alike (the accepted file-read case), never one side's table with the
    other side's bytes."""
    answers = {
        form: _helper_held_loader_answer(
            tmp_path / form,
            form,
            monkeypatch,
            functools.partial(_helper_replaced_member_read, reader=reader),
        )
        for form in (process, "ran", "before")
    }

    assert answers[process] == answers["before"] == b"stale"
    assert answers["ran"] == b"fresh, and longer"


def _helper_replaced_table_read(loader: Any, patch: pytest.MonkeyPatch) -> bytes:
    """A program's replacement of `zipimporter._get_files`, made after the lookup, that hands
    each table on to zipimport's, then a read of data.txt through the held loader. It also sets
    zipimport's own member reader in place, so a child's held namespace reads disk-table entries
    through the same reader as Pivot's own process."""
    patch.setattr(zipimport, "_get_data", _OWN_MEMBER_READ)
    patch.setattr(zipimport.zipimporter, "_get_files", _helper_files_handing_on)
    return loader.get_data(f"{loader.archive}/rr_held/data.txt")


@pytest.mark.parametrize("process", sorted(replacement_rows._PROCESSES))
def test_a_table_reader_replaced_after_lookup_reads_a_held_loader_as_before_the_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, process: str
) -> None:
    """A prediction's loader held from its lookup, after the program replaced
    `zipimporter._get_files` with one handing each table on to zipimport's, reads data.txt. In a
    child and in Pivot's own process, it reads what a start before the run reads, the disk's
    table and bytes alike, never the restored bytes at the disk table's offsets."""
    answers = {
        form: _helper_held_loader_answer(
            tmp_path / form, form, monkeypatch, _helper_replaced_table_read
        )
        for form in (process, "ran", "before")
    }

    assert answers[process] == answers["before"] == b"stale"
    assert answers["ran"] == b"fresh, and longer"


def _helper_replaced_load(loader: Any, patch: pytest.MonkeyPatch) -> object:
    """A program's replacement of `load_module`, made after the lookup, that makes each module
    itself, then the loader of `rr_held_child` the held loader's load gives."""
    patch.setattr(
        zipimport.zipimporter, "load_module", replacement_rows._helper_load_making_its_own_module
    )
    return loader.load_module("rr_held_child").__loader__


def _helper_programs_lookup(importer: object, fullname: str) -> object:
    """A program's own `zipimport._get_module_code`, which gives code of its own."""
    del importer, fullname
    return compile("VALUE = 'the program'\n", "<program>", "exec"), False, "<program>"


def _helper_replaced_lookup(loader: Any, patch: pytest.MonkeyPatch) -> object:
    """A program's replacement of zipimport's module lookup, made after the lookup, then the
    value and loader of `rr_held_child` the held loader's deprecated load gives."""
    patch.setattr(zipimport, "_get_module_code", _helper_programs_lookup)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        loaded = loader.load_module("rr_held_child")
    return (
        loaded.VALUE,
        loaded.__loader__ is loader,
        isinstance(loaded.__loader__, zipimport.zipimporter),
    )


def _helper_replaced_no_code(loader: Any, patch: pytest.MonkeyPatch) -> None:
    """A program's replacement of zipimport's module lookup, made after the lookup, that gives
    no code, then an `exec_module` of `rr_held_child` on the held loader."""
    patch.setattr(zipimport, "_get_module_code", replacement_rows._helper_lookup_without_code)
    found = importlib.machinery.ModuleSpec("rr_held_child", loader)
    loader.exec_module(importlib.util.module_from_spec(found))


@pytest.mark.parametrize(
    ("program", "expected"),
    [
        pytest.param(_helper_replaced_load, "the program's", id="load-module"),
        pytest.param(_helper_replaced_lookup, ("the program", True, True), id="module-lookup"),
        pytest.param(
            _helper_replaced_no_code,
            ("ImportError", "cannot load module 'rr_held_child' when get_code() returns None"),
            id="no-code",
        ),
    ],
)
@pytest.mark.parametrize("process", sorted(replacement_rows._PROCESSES))
def test_a_load_replaced_after_lookup_uses_the_programs_code_on_the_held_loader(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    process: str,
    program: "Callable[[Any, pytest.MonkeyPatch], object]",
    expected: object,
) -> None:
    """A prediction's loader held from its lookup, after the program replaced zipimport's
    `load_module` or its module lookup (`_get_module_code`), loads `rr_held_child`. In a child and
    in Pivot's own process, the program's code runs as in the run: its own module, its own code
    with the held loader as `__loader__`, or no code, which `exec_module` refuses as Python's
    zipimporter does."""
    predicted = _helper_held_loader_answer(tmp_path / process, process, monkeypatch, program)
    ran = _helper_held_loader_answer(tmp_path / "ran", "ran", monkeypatch, program)

    assert predicted == ran == expected


def _helper_rebound_read(
    loader: Any, patch: pytest.MonkeyPatch, *, read_first: bool, member: str
) -> object:
    """A program that reads data.txt through the held loader where `read_first`, rebinds the
    loader's `archive` to other.zip beside lib.zip, then reads `member` of it through the
    loader: its bytes, or its error's type and errno."""
    del patch
    if read_first:
        loader.get_data(f"{loader.archive}/rr_held/data.txt")
    loader.archive = str(pathlib.Path(loader.archive).with_name("other.zip"))
    return _helper_member_answer(lambda: loader.get_data(f"{loader.archive}/{member}"))


def _helper_rebound_resource(loader: Any, patch: pytest.MonkeyPatch) -> bytes:
    """A program that rebinds the held loader's `archive` to other.zip beside lib.zip, then
    reads data.txt through the loader's resource reader."""
    del patch
    loader.archive = str(pathlib.Path(loader.archive).with_name("other.zip"))
    return loader.get_resource_reader("rr_held").files().joinpath("data.txt").read_bytes()


# Each rebinding of a held loader's archive: the program, what other.zip holds once the run's
# writes restore it (None where they leave it as it stands), and the run's answer
_REBINDS = {
    "after-a-read": (
        functools.partial(_helper_rebound_read, read_first=True, member="rr_held/data.txt"),
        None,
        b"other, longer",
    ),
    "before-any-read": (
        functools.partial(_helper_rebound_read, read_first=False, member="rr_held/data.txt"),
        None,
        b"other, longer",
    ),
    "to-a-member-only-other-holds": (
        functools.partial(_helper_rebound_read, read_first=True, member="rr_held/other.txt"),
        None,
        b"only in other.zip",
    ),
    "to-a-member-only-lib-holds": (
        functools.partial(_helper_rebound_read, read_first=True, member="rr_held_child.py"),
        None,
        ("OSError", 0),
    ),
    "then-a-resource-read": (_helper_rebound_resource, None, b"other, longer"),
    "to-a-restored-other": (
        functools.partial(_helper_rebound_read, read_first=True, member="rr_held/data.txt"),
        _OTHER_RESTORED,
        b"other restored, longer",
    ),
    "to-a-restored-other-then-a-resource-read": (
        _helper_rebound_resource,
        _OTHER_RESTORED,
        b"other restored, longer",
    ),
    "to-a-restored-other-before-a-read": (
        functools.partial(_helper_rebound_read, read_first=False, member="rr_held/data.txt"),
        _OTHER_RESTORED,
        b"other restored, longer",
    ),
}


@pytest.mark.parametrize("process", sorted(replacement_rows._PROCESSES))
@pytest.mark.parametrize("rebind", list(_REBINDS))
def test_a_loader_held_from_lookup_reads_the_archive_the_program_rebinds_it_to_as_the_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, process: str, rebind: str
) -> None:
    """A prediction's loader held from its lookup, whose `archive` the program rebinds to
    other.zip after or before its first read (`rebind`), reads other.zip's member with
    other.zip's own table, as the run's zipimporter does: a member only other.zip holds gives its
    bytes, one only lib.zip holds the `OSError` of a member the table lacks, and the resource
    reader reads other.zip. Where the run's writes restore other.zip too, it reads the bytes and
    table they leave there, in a child and in Pivot's own process."""
    program, other, expected = _REBINDS[rebind]
    predicted = _helper_held_loader_answer(
        tmp_path / process, process, monkeypatch, program, other=other
    )
    ran = _helper_held_loader_answer(tmp_path / "ran", "ran", monkeypatch, program, other=other)

    assert predicted == ran == expected


def _helper_respelled(loader: Any, patch: pytest.MonkeyPatch, *, read_first: bool) -> object:
    """A program that optionally reads data.txt, then rebinds the archive to another spelling
    of that same path and reads data.txt."""
    del patch
    if read_first:
        loader.get_data(f"{loader.archive}/rr_held/data.txt")
    parent = pathlib.Path(loader.archive).parent
    loader.archive = f"{parent}/./lib.zip"
    return _helper_data(loader)


@pytest.mark.parametrize("process", sorted(replacement_rows._PROCESSES))
@pytest.mark.parametrize("read_first", [False, True], ids=["before-a-read", "after-a-read"])
def test_a_held_loader_follows_another_spelling_of_its_restored_archive(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    process: str,
    read_first: bool,
) -> None:
    program = functools.partial(_helper_respelled, read_first=read_first)
    predicted = _helper_held_loader_answer(tmp_path / process, process, monkeypatch, program)
    ran = _helper_held_loader_answer(tmp_path / "ran", "ran", monkeypatch, program)

    assert predicted == ran == b"fresh, and longer"


def _helper_spec_without_reading(importer: object, fullname: str, target: object = None) -> object:
    """A program's finder which hands its loader out without asking it for a filename or code."""
    del target
    return importlib.machinery.ModuleSpec(fullname, cast("Any", importer), is_package=True)


@pytest.mark.parametrize("process", sorted(replacement_rows._PROCESSES))
def test_rebinding_a_loader_before_zipimport_first_reads_it_uses_the_new_archive(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, process: str
) -> None:
    """The program's finder gives its loader without reading through it. The program rebinds
    that loader to other.zip before its first read, so no filename lookup has made the
    namespace either: the prediction reads other.zip as the run does, not the restored lib.zip
    bytes under other.zip's name."""
    monkeypatch.setattr(zipimport.zipimporter, "find_spec", _helper_spec_without_reading)
    program = functools.partial(_helper_rebound_read, read_first=False, member="rr_held/data.txt")
    predicted = _helper_held_loader_answer(tmp_path / process, process, monkeypatch, program)
    ran = _helper_held_loader_answer(tmp_path / "ran", "ran", monkeypatch, program)

    assert predicted == ran == b"other, longer"


def _helper_other_read_at_the_entry(loader: Any, patch: pytest.MonkeyPatch) -> object:
    """A program that calls zipimport's member reader with other.zip's path and the held
    loader's entry of data.txt: what it reads, or its error's type and errno."""
    del patch
    other = str(pathlib.Path(loader.archive).with_name("other.zip"))
    entry = loader._get_files()["rr_held/data.txt"]
    read = cast("Callable[[str, object], bytes]", vars(zipimport)["_get_data"])
    return _helper_member_answer(lambda: read(other, entry))


@pytest.mark.parametrize("process", sorted(replacement_rows._PROCESSES))
def test_zipimports_member_reader_reads_another_archive_at_the_offsets_of_the_entry_it_is_given(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, process: str
) -> None:
    """The program calls zipimport's member reader with other.zip's path and an entry of the
    held loader's file table of lib.zip. In a child, whose reader is served, and in Pivot's own
    process, it reads other.zip at that entry's offsets, as the run's reader does, not at
    other.zip's own entry of the member."""
    predicted = _helper_held_loader_answer(
        tmp_path / process, process, monkeypatch, _helper_other_read_at_the_entry
    )
    ran = _helper_held_loader_answer(
        tmp_path / "ran", "ran", monkeypatch, _helper_other_read_at_the_entry
    )

    assert predicted == ran
    assert isinstance(ran, bytes) and ran.startswith(b"stored first")


def _helper_code_swapped_after_a_read(loader: Any, patch: pytest.MonkeyPatch) -> bytes:
    """A program that reads data.txt through the held loader, swaps the code of zipimport's own
    `zipimporter.get_data` in place for code that reads sig.txt from sig.zip beside lib.zip, and
    reads through the loader again."""
    loader.get_data(f"{loader.archive}/rr_held/data.txt")
    sig = pathlib.Path(loader.archive).with_name("sig.zip")
    sig.write_bytes(
        replacement_rows._helper_stored({"pad.txt": b"stored first", "sig.txt": b"sig"})
    )
    swapped = _helper_swapped_get_data(str(sig))
    patch.setattr(vars(zipimport.zipimporter)["get_data"], "__code__", swapped)
    return loader.get_data(f"{loader.archive}/rr_held/data.txt")


@pytest.mark.parametrize("process", sorted(replacement_rows._PROCESSES))
def test_a_held_loader_runs_the_code_the_program_swaps_in_after_its_first_read(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, process: str
) -> None:
    """A prediction's loader held from its lookup reads data.txt, then the program swaps the code
    of zipimport's own `zipimporter.get_data` in place for code that reads sig.txt from sig.zip,
    and reads again. In a child and in Pivot's own process, the second read runs the swapped
    code, as the run's does, not the code the loader's first read ran."""
    predicted = _helper_held_loader_answer(
        tmp_path / process, process, monkeypatch, _helper_code_swapped_after_a_read
    )
    ran = _helper_held_loader_answer(
        tmp_path / "ran", "ran", monkeypatch, _helper_code_swapped_after_a_read
    )

    assert predicted == ran == b"sig"


def _helper_directory_cache() -> "dict[str, dict[str, tuple[object, ...]]]":
    """zipimport's directory cache, by archive path."""
    return cast("dict[str, dict[str, tuple[object, ...]]]", vars(zipimport)["_zip_directory_cache"])


def _helper_data(loader: Any) -> object:
    """data.txt as the held loader reads it: its bytes, or its error's type and errno."""
    return _helper_member_answer(lambda: loader.get_data(f"{loader.archive}/rr_held/data.txt"))


def _helper_listed(loader: Any) -> list[str]:
    """The modules `pkgutil` lists through the held loader, which reads zipimport's cache."""
    listed = cast(
        "Callable[[object], Iterable[tuple[str, bool]]]", vars(pkgutil)["iter_importer_modules"]
    )
    return sorted(name for name, _ in listed(loader))


def _helper_entry_shortened(loader: Any, patch: pytest.MonkeyPatch) -> object:
    """A program that shortens the cached entry of data.txt to 5 bytes, then reads it."""
    del patch
    table = _helper_directory_cache()[loader.archive]
    entry = table["rr_held/data.txt"]
    table["rr_held/data.txt"] = (*entry[:2], 5, 5, *entry[4:])
    return _helper_data(loader)


def _helper_table_copied(loader: Any, patch: pytest.MonkeyPatch) -> object:
    """A program that caches other.zip's directory for lib.zip, then reads data.txt."""
    del patch
    other = str(pathlib.Path(loader.archive).with_name("other.zip"))
    read_directory = cast("Callable[[str], dict[str, tuple[object, ...]]]", _OWN_READ_DIRECTORY)
    _helper_directory_cache()[loader.archive] = dict(read_directory(other))
    return _helper_data(loader)


def _helper_table_invented(loader: Any, patch: pytest.MonkeyPatch) -> object:
    """A program that caches a directory of its own making for lib.zip, its data.txt entry the
    first 40 bytes of the file, then reads data.txt."""
    del patch
    path = f"{loader.archive}/rr_held/data.txt"
    _helper_directory_cache()[loader.archive] = {"rr_held/data.txt": (path, 0, 40, 40, 0, 0, 0, 0)}
    return _helper_data(loader)


def _helper_table_read_again(loader: Any, patch: pytest.MonkeyPatch) -> list[str]:
    """A program that caches lib.zip's directory as zipimport's directory reader reads it, then
    lists its modules."""
    del patch
    read_directory = cast(
        "Callable[[str], dict[str, tuple[object, ...]]]", vars(zipimport)["_read_directory"]
    )
    _helper_directory_cache()[loader.archive] = read_directory(loader.archive)
    return _helper_listed(loader)


def _helper_table_listed(loader: Any, patch: pytest.MonkeyPatch) -> list[str]:
    """A program that lists lib.zip's modules."""
    del patch
    return _helper_listed(loader)


def _helper_table_invalidated(loader: Any, patch: pytest.MonkeyPatch) -> list[str]:
    """A program that invalidates the held loader's caches, then lists lib.zip's modules."""
    del patch
    loader.invalidate_caches()
    return _helper_listed(loader)


def _helper_cache_cleared(loader: Any, patch: pytest.MonkeyPatch) -> object:
    """A program that clears zipimport's directory cache, then reads data.txt."""
    del patch
    _helper_directory_cache().clear()
    return _helper_data(loader)


def _helper_table_deleted(loader: Any, patch: pytest.MonkeyPatch) -> object:
    """A program that deletes lib.zip's cached directory, then reads data.txt."""
    del patch
    del _helper_directory_cache()[loader.archive]
    return _helper_data(loader)


@pytest.mark.parametrize(
    "program",
    [
        pytest.param(_helper_entry_shortened, id="entry-shortened"),
        pytest.param(_helper_table_copied, id="another-archives-directory"),
        pytest.param(_helper_table_invented, id="directory-of-its-own"),
        pytest.param(_helper_table_read_again, id="directory-read-again"),
        pytest.param(_helper_table_listed, id="directory-listed"),
        pytest.param(_helper_table_invalidated, id="loader-invalidated"),
        pytest.param(_helper_cache_cleared, id="cache-cleared"),
        pytest.param(_helper_table_deleted, id="directory-deleted"),
    ],
)
def test_a_programs_edit_of_zipimports_directory_cache_is_followed_in_a_child(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    program: "Callable[[Any, pytest.MonkeyPatch], object]",
) -> None:
    """zipimport's loader reads the directory zipimport's cache holds for its archive. A program
    holding a prediction's loader of lib.zip in a child changes that cache (`program`): it
    shortens an entry, puts another archive's directory or one of its own making there, reads the
    directory again, invalidates the loader, clears the cache or deletes the entry, then reads
    data.txt or lists the archive's modules through the loader. The child's cache holds the
    directory of the bytes the restore leaves, as the run's holds it, so each read gives the
    run's answer."""
    monkeypatch.setattr(
        zipimport, "_zip_directory_cache", dict(vars(zipimport)["_zip_directory_cache"])
    )
    predicted = _helper_held_loader_answer(tmp_path / "child", "child", monkeypatch, program)
    ran = _helper_held_loader_answer(tmp_path / "ran", "ran", monkeypatch, program)

    assert predicted == ran


def _helper_cache_editing_spec(
    importer: Any,
    fullname: str,
    target: object = None,
    *,
    edit: str,
    listed: list[list[str]],
) -> object:
    """A program's replacement of zipimport's `find_spec` that makes the edit `edit` of the
    directory zipimport's cache holds for the archive, or lists the archive's modules through
    `pkgutil` into `listed`, then asks zipimport's own `find_spec`."""
    cache = _helper_directory_cache()
    files = cache[importer.archive]
    if edit == "delete-member":
        files.pop("rr_lookup.py", None)
    elif edit == "shorten-member":
        entry = files["rr_lookup.py"]
        files["rr_lookup.py"] = (*entry[:2], 8, 8, *entry[4:])
    elif edit == "delete-directory":
        del cache[importer.archive]
    elif edit == "nested" and fullname == "rr_lookup":
        files.pop("rr_lookup.py", None)
        importer.find_spec("rr_extra")
    elif edit == "pkgutil":
        listed.append(sorted(item.name for item in pkgutil.iter_modules([importer.archive])))
    elif edit == "raises":
        cache.clear()
        raise RuntimeError("the program refuses the lookup")
    return replacement_rows._OWN_FIND_SPEC(importer, fullname, target)


# lib.zip as an earlier stage's restore leaves it, a longer padding member before its module and
# a module of its own added, and lib.zip as it stood before that restore.
_LOOKUP_FRESH = {
    "pad.txt": b"longer, restored padding",
    "rr_lookup.py": b"VALUE = 'restored'\n",
    "rr_extra.py": b"",
}
_LOOKUP_STANDING = {"pad.txt": b"pad", "rr_lookup.py": b"VALUE = 'stale'\n"}


def _helper_parent_overlay(root: pathlib.Path, archive: pathlib.Path) -> restored_load.Overlay:
    """A parent's overlay, with no hooks installed, over a restore that leaves `archive` holding
    `_LOOKUP_FRESH`, its object kept in `root`."""
    return restored_load.Overlay(
        restored_records.RecordsBackend(
            {str(archive): _helper_record(root, _LOOKUP_FRESH)}, path_walk
        ),
        path_walk,
        restored_archive,
        importer=view_finder._held_finder,
    )


def _helper_lookup_cache_answer(
    root: pathlib.Path,
    form: str,
    monkeypatch: pytest.MonkeyPatch,
    edit: str,
) -> tuple[object, bool]:
    """What zipimport's finder of `root`/lib.zip answers for `rr_lookup` while its `find_spec`
    makes the edit `edit` (`_helper_cache_editing_spec`), in the run (`form` "ran", the restored
    archive on the disk) or in a parent's prediction (the archive as it stood on the disk, its
    restored bytes in the overlay's records); and whether zipimport's cache, its entry for the
    archive, `pkgutil.get_importer` and `sys.path_importer_cache` are as they were after it,
    the archive's own loader still loading the code that stood."""
    root.mkdir()
    archive = root / "lib.zip"
    archive.write_bytes(
        replacement_rows._helper_stored(_LOOKUP_FRESH if form == "ran" else _LOOKUP_STANDING)
    )
    native = zipimport.zipimporter(str(archive))
    cache = _helper_directory_cache()
    original = cache[str(archive)]
    original_items = dict(original)
    old_importer = pkgutil.get_importer
    listed = list[list[str]]()
    overlay = _helper_parent_overlay(root, archive)
    with monkeypatch.context() as patch:
        patch.setattr(
            zipimport.zipimporter,
            "find_spec",
            functools.partialmethod(_helper_cache_editing_spec, edit=edit, listed=listed),
        )
        try:
            found = (
                native.find_spec("rr_lookup")
                if form == "ran"
                else overlay.path_spec("rr_lookup", [str(archive)])
            )
            answer: object = (None if found is None else found.origin, listed)
        except Exception as error:  # noqa: BLE001 - the lookup error is compared with the run
            answer = (type(error).__name__, str(error)), listed
    unchanged = (
        _helper_directory_cache() is cache
        and cache.get(str(archive)) is original
        and original == original_items
        and pkgutil.get_importer is old_importer
        and str(archive) not in sys.path_importer_cache
    )
    if form != "ran":
        code = native.get_code("rr_lookup")
        assert code is not None and "stale" in code.co_consts
    return replacement_rows._helper_rooted(answer, root), unchanged


@pytest.mark.parametrize(
    "edit",
    [
        "unchanged",
        "delete-member",
        "shorten-member",
        "delete-directory",
        "nested",
        "raises",
        "pkgutil",
    ],
)
def test_a_parent_lookup_follows_a_finders_cache_edit_only_inside_the_prediction(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, edit: str
) -> None:
    """A parent's lookup through lib.zip, whose restore adds `rr_extra` and lengthens the other
    members, while the program's `find_spec` edits zipimport's cache for it, asks again inside
    the edit, raises, or lists the archive through `pkgutil`, answers as the run does; zipimport's
    cache, `pkgutil` and `sys.path_importer_cache` are left as they were, so the archive's loader
    still reads what stood."""
    monkeypatch.setattr(zipimport, "_zip_directory_cache", dict(_helper_directory_cache()))
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    predicted, kept = _helper_lookup_cache_answer(tmp_path / "parent", "parent", monkeypatch, edit)
    ran, _ = _helper_lookup_cache_answer(tmp_path / "ran", "ran", monkeypatch, edit)

    assert predicted == ran
    assert kept


class _ListedFinder:
    """A third-party importer whose listing is its own, not the archive's."""

    def find_spec(
        self, fullname: str, target: object = None
    ) -> importlib.machinery.ModuleSpec | None:
        del fullname, target
        return None

    def iter_modules(self, prefix: str = "") -> list[tuple[str, bool]]:
        return [(prefix + "third_party", False)]


@pytest.mark.parametrize("held", ["miss", "none", "zipimporter", "third-party"])
def test_pkgutil_lists_a_restored_archive_through_the_childs_effective_importer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, held: str
) -> None:
    """In a child whose overlay is installed, `pkgutil.iter_modules` of lib.zip, which the run's
    writes restore where no archive stood (`held` "miss" or "none" in `sys.path_importer_cache`)
    or over an older one zipimport's finder holds, lists the restored archive's modules, as the
    run's new worker does; a third-party importer held for the entry is asked as it is; and
    `pkgutil.get_importer` is put back as the overlay closes."""
    archive = tmp_path / "lib.zip"
    fresh = {"rr/__init__.py": b"", "rr_added.py": b"", "rr_child.py": b""}
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    monkeypatch.setattr(zipimport, "_zip_directory_cache", dict(_helper_directory_cache()))
    if held == "none":
        sys.path_importer_cache[str(archive)] = None
    elif held == "zipimporter":
        archive.write_bytes(replacement_rows._helper_stored({"rr_old.py": b""}))
        sys.path_importer_cache[str(archive)] = zipimport.zipimporter(str(archive))
    elif held == "third-party":
        sys.path_importer_cache[str(archive)] = _ListedFinder()
    overlay = _helper_records_overlay({str(archive): _helper_record(tmp_path, fresh)})
    before_get_importer = pkgutil.get_importer
    overlay.install(importlib.machinery.PathFinder)
    try:
        predicted = sorted(item.name for item in pkgutil.iter_modules([str(archive)]))
    finally:
        overlay.close()
    assert pkgutil.get_importer is before_get_importer
    if held == "third-party":
        assert predicted == ["third_party"]
    else:
        sys.path_importer_cache.pop(str(archive), None)
        _helper_directory_cache().pop(str(archive), None)
        archive.write_bytes(replacement_rows._helper_stored(fresh))
        ran = sorted(item.name for item in pkgutil.iter_modules([str(archive)]))
        assert predicted == ran == ["rr", "rr_added", "rr_child"]


def _helper_holding_spec(
    importer: Any,
    fullname: str,
    target: object = None,
    *,
    held: "dict[str, tuple[threading.Event, threading.Event]]",
    listed: dict[str, list[str]],
) -> object:
    """A program's replacement of zipimport's `find_spec` that, asked of the finder of an archive
    `held` names, sets that archive's first event and waits for its second, then lists the
    archive's modules through `pkgutil` into `listed` and asks zipimport's own `find_spec`."""
    events = held.get(importer.archive)
    if events is not None:
        inside, leave = events
        inside.set()
        assert leave.wait(10), "the other thread never reached its step"
        listed[importer.archive] = sorted(
            item.name for item in pkgutil.iter_modules([importer.archive])
        )
    return replacement_rows._OWN_FIND_SPEC(importer, fullname, target)


def _helper_ordinary_answer(archive: str) -> object:
    """What this thread's ordinary reads of `archive` give, outside any prediction: the strings
    of `rr_lookup`'s code through a new zipimporter of it, the class of the importer `pkgutil`
    gives for it and the modules `pkgutil` lists there, or the error any of them raises."""
    try:
        code = zipimport.zipimporter(archive).get_code("rr_lookup")
        importer = type(pkgutil.get_importer(archive)).__name__
        listed = sorted(item.name for item in pkgutil.iter_modules([archive]))
    except Exception as error:  # noqa: BLE001 - the error is compared with the one outside
        return type(error).__name__, str(error)
    return [value for value in code.co_consts if isinstance(value, str)], importer, listed


def test_another_threads_reads_during_a_parent_lookup_see_zipimport_and_pkgutil_as_they_stand(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """While a parent's lookup through lib.zip, which an earlier stage's restore lengthens, is
    held inside the program's `find_spec`, another thread of Pivot's process imports from lib.zip
    and asks `pkgutil` for its importer and modules: it reads the archive as it stands on the
    disk, as it does with no lookup running. The lookup's own thread then lists the restored
    modules through `pkgutil` and finds the restored module."""
    monkeypatch.setattr(zipimport, "_zip_directory_cache", dict(_helper_directory_cache()))
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    archive = tmp_path / "lib.zip"
    archive.write_bytes(replacement_rows._helper_stored(_LOOKUP_STANDING))
    overlay = _helper_parent_overlay(tmp_path, archive)
    cache = _helper_directory_cache()
    held = {name: vars(pkgutil)[name] for name in ("get_importer", "extend_path")}
    outside = _helper_ordinary_answer(str(archive))
    inside, leave = threading.Event(), threading.Event()
    during = list[object]()
    listed = dict[str, list[str]]()

    def other() -> None:
        try:
            if inside.wait(10):
                during.append(_helper_ordinary_answer(str(archive)))
        finally:
            leave.set()

    monkeypatch.setattr(
        zipimport.zipimporter,
        "find_spec",
        functools.partialmethod(
            _helper_holding_spec, held={str(archive): (inside, leave)}, listed=listed
        ),
    )
    thread = threading.Thread(target=other, daemon=True)
    thread.start()
    found = overlay.path_spec("rr_lookup", [str(archive)])
    thread.join(10)

    assert outside == (["stale"], "zipimporter", ["rr_lookup"])
    assert during == [outside]
    assert listed == {str(archive): ["rr_extra", "rr_lookup"]}
    assert found is not None
    assert found.origin == str(archive / "rr_lookup.py")
    assert _helper_directory_cache() is cache
    assert {name: vars(pkgutil)[name] for name in held} == held


def test_parent_lookups_overlapping_on_two_threads_leave_zipimport_and_pkgutil_as_they_were(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two parent lookups run on two threads of Pivot's process, each through its own lib.zip an
    earlier stage's restore lengthens, or, for the second, puts where none stood: the second starts
    while the first is held inside the program's `find_spec`, and ends after the first. Each lists
    its restored modules through `pkgutil` and finds its restored module, the second after the
    first ended, and zipimport's cache, its entries and `pkgutil` are left as they were."""
    monkeypatch.setattr(zipimport, "_zip_directory_cache", dict(_helper_directory_cache()))
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    cache = _helper_directory_cache()
    kept = dict(cache)
    held = {name: vars(pkgutil)[name] for name in ("get_importer", "extend_path")}
    lookups = dict[str, tuple[restored_load.Overlay, str]]()
    for side in ("first", "second"):
        root = tmp_path / side
        root.mkdir()
        archive = root / "lib.zip"
        if side == "first":
            archive.write_bytes(replacement_rows._helper_stored(_LOOKUP_STANDING))
        lookups[side] = (_helper_parent_overlay(root, archive), str(archive))
    listed = dict[str, list[str]]()
    first_inside, second_inside, first_ended = (threading.Event() for _ in range(3))
    monkeypatch.setattr(
        zipimport.zipimporter,
        "find_spec",
        functools.partialmethod(
            _helper_holding_spec,
            held={
                lookups["first"][1]: (first_inside, second_inside),
                lookups["second"][1]: (second_inside, first_ended),
            },
            listed=listed,
        ),
    )
    found = dict[str, object]()

    def lookup(side: str) -> None:
        overlay, archive = lookups[side]
        try:
            spec = overlay.path_spec("rr_lookup", [archive])
            found[side] = None if spec is None else spec.origin
        except Exception as error:  # noqa: BLE001 - the error is compared with the origin
            found[side] = type(error).__name__, str(error)

    def second() -> None:
        if first_inside.wait(10):
            lookup("second")

    thread = threading.Thread(target=second, daemon=True)
    thread.start()
    try:
        lookup("first")
    finally:
        first_ended.set()
    thread.join(10)

    assert found == {side: archive + "/rr_lookup.py" for side, (_, archive) in lookups.items()}
    assert listed == {archive: ["rr_extra", "rr_lookup"] for _, archive in lookups.values()}
    assert _helper_directory_cache() is cache
    assert cache == kept
    assert {name: vars(pkgutil)[name] for name in held} == held
