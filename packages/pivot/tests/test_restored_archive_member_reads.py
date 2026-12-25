"""zipimport's member reader and program code that reads an archive itself, beside the run's
zipimport: a child serves zipimport's own member reader from the archive the run's writes
restore, and code of the program's on the data path reads the archive as the disk stood before
those writes, its table and bytes alike (the accepted file-read case)."""

import contextlib
import functools
import importlib
import importlib.machinery
import importlib.util
import inspect
import io
import operator
import pathlib
import pkgutil
import shutil
import sys
import threading
import types
import warnings
import zipimport
from typing import TYPE_CHECKING, Any, cast, override

import pytest
import xxhash

from pivot import (
    archive_scope,
    path_walk,
    restored_archive,
    restored_load,
    restored_records,
    view_finder,
)
from pivot.storage import cache as storage_cache
from pivot.storage import lock, workspace
from tests import test_restored_archive_replacements as replacement_rows
from tests import test_restored_load as restored_rows

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator
    from typing import Literal

    from _typeshed import TraceFunction

    # A rebinding of a held loader's archive (`_REBINDS`)
    type Rebind = tuple[
        Callable[[Any, pytest.MonkeyPatch], object],
        dict[str, bytes] | Literal["removed"] | None,
        object,
    ]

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
_BOOTSTRAP = sys.modules["_frozen_importlib"]
# The import system's own `spec_from_loader`, which zipimport's `find_spec` hands its finder
_OWN_SPEC_FROM_LOADER = cast("Callable[..., object]", vars(_BOOTSTRAP)["spec_from_loader"])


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


def test_a_childs_overlay_sets_zipimports_readers_back_so_a_later_lookup_reads_the_disk(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A child's overlay over a restore of lib.zip replaces zipimport's own member reader and
    directory reader while it is installed and sets both back as it closes. A later lookup of
    lib.zip in the same process then reads the archive the disk holds, into a directory of
    zipimport's own reader's making."""
    archive = tmp_path / "lib.zip"
    archive.write_bytes(replacement_rows._helper_stored({"m.txt": b"stale"}))
    overlay = _helper_records_overlay({str(archive): _helper_record(tmp_path, {"m.txt": b"fresh"})})

    overlay.install(importlib.machinery.PathFinder)
    try:
        served = (vars(zipimport)["_get_data"], vars(zipimport)["_read_directory"])
    finally:
        overlay.close()
    after = (vars(zipimport)["_get_data"], vars(zipimport)["_read_directory"])
    read = zipimport.zipimporter(str(archive)).get_data("m.txt")

    assert served[0] is not _OWN_MEMBER_READ and served[1] is not _OWN_READ_DIRECTORY
    assert after == (_OWN_MEMBER_READ, _OWN_READ_DIRECTORY)
    assert (type(_helper_directory_cache()[str(archive)]), read) == (dict, b"stale")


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
    return restored_rows._helper_file(root / "objects", replacement_rows._helper_stored(members))


def _helper_held_loader_answer(
    root: pathlib.Path,
    form: str,
    monkeypatch: pytest.MonkeyPatch,
    program: "Callable[[Any, pytest.MonkeyPatch], object]",
    *,
    other: "dict[str, bytes] | Literal['removed'] | None" = None,
    importer: bool = False,
    held: bool = False,
) -> object:
    """What `program` gives with the loader that the lookup of `rr_held` in `root`/lib.zip makes
    before the program changes anything, or, where `importer`, the importer `pkgutil` gives for
    lib.zip, which in a prediction only a child's overlay answers. Where `held`, startup holds
    for lib.zip a finder of the program's own subclass of zipimport's (`_HeldFinder`), which no
    path hook makes, and the lookup asks it. In a prediction (`form` `child`, whose overlay
    serves zipimport's readers, or `pivots-own-process`, which serves none), that loader is a
    `restored_archive.Loader` of the restored `_HELD_MEMBERS`, over lib.zip holding
    `_HELD_STANDING` on the disk. In the run (`ran`) and a start before it (`before`), it is
    zipimport's own loader of lib.zip holding the restored or standing members. other.zip stands
    beside lib.zip holding `_OTHER`; where the run's writes restore it holding `other`, it holds
    those in the run and in a prediction's restore, and where they remove it (`removed`), it
    stands in a prediction alone. An error the program raises is the answer, with `<root>` for
    `root`."""
    root.mkdir()
    predicted = form in ("child", "pivots-own-process")
    archive, beside = root / "lib.zip", root / "other.zip"
    archive.write_bytes(
        replacement_rows._helper_stored(_HELD_MEMBERS if form == "ran" else _HELD_STANDING)
    )
    if form != "ran" or other != "removed":
        beside.write_bytes(
            replacement_rows._helper_stored(
                other if form == "ran" and isinstance(other, dict) else _OTHER
            )
        )
    overlay = None
    if predicted:
        records = {str(archive): _helper_record(root, _HELD_MEMBERS)}
        if other == "removed":
            records[str(beside)] = restored_records.record(0)
        elif other is not None:
            records[str(beside)] = _helper_record(root, other)
        overlay = restored_load.Overlay(
            restored_records.RecordsBackend(records, path_walk),
            path_walk,
            restored_archive,
            importer=view_finder._held_finder if form == "pivots-own-process" else None,
            lookups=archive_scope if form == "pivots-own-process" else None,
        )
    if held:
        monkeypatch.setitem(sys.path_importer_cache, str(archive), _HeldFinder(str(archive)))
    try:
        if form == "child":
            assert overlay is not None
            overlay.install(importlib.machinery.PathFinder)
        try:
            if importer:
                loader = pkgutil.get_importer(str(archive))
            else:
                if overlay is not None:
                    found = overlay.path_spec("rr_held", [str(archive)])
                elif held:
                    found = cast("Any", sys.path_importer_cache[str(archive)]).find_spec("rr_held")
                else:
                    found = zipimport.zipimporter(str(archive)).find_spec("rr_held")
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


class _HeldFinder(zipimport.zipimporter):
    """A program's own subclass of zipimport's finder, which no path hook makes."""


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
# writes restore it (None where they leave it as it stands, "removed" where they remove it), and
# the run's answer
_REBINDS: "dict[str, Rebind]" = {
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
    "to-a-removed-other": (
        functools.partial(_helper_rebound_read, read_first=True, member="rr_held/data.txt"),
        "removed",
        ("OSError", 0),
    ),
    "to-a-removed-other-then-a-resource-read": (
        _helper_rebound_resource,
        "removed",
        ("ZipImportError", "can't find module 'rr_held'"),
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
    table they leave there, and where they remove it, finds nothing there, as zipimport finds
    nothing at a path it cannot open, in a child and in Pivot's own process."""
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


@pytest.mark.parametrize(
    ("other", "expected"),
    [
        pytest.param(None, b"other, longer", id="other-as-it-stands"),
        pytest.param(_OTHER_RESTORED, b"other restored, longer", id="other-restored"),
    ],
)
@pytest.mark.parametrize("process", sorted(replacement_rows._PROCESSES))
def test_rebinding_a_loader_before_zipimport_first_reads_it_uses_the_new_archive(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    process: str,
    other: dict[str, bytes] | None,
    expected: bytes,
) -> None:
    """The program's finder gives its loader without reading through it. The program rebinds
    that loader to other.zip before its first read, so no filename lookup has made the
    namespace either: the prediction reads other.zip as the run does, the archive standing there
    or, where the run's writes restore it too, the bytes they leave there, not the restored
    lib.zip bytes under other.zip's name."""
    monkeypatch.setattr(zipimport.zipimporter, "find_spec", _helper_spec_without_reading)
    program = functools.partial(_helper_rebound_read, read_first=False, member="rr_held/data.txt")
    predicted = _helper_held_loader_answer(
        tmp_path / process, process, monkeypatch, program, other=other
    )
    ran = _helper_held_loader_answer(tmp_path / "ran", "ran", monkeypatch, program, other=other)

    assert predicted == ran == expected


@pytest.mark.parametrize(
    "rebind", ["to-a-restored-other", "to-a-restored-other-then-a-resource-read"]
)
@pytest.mark.parametrize("process", sorted(replacement_rows._PROCESSES))
def test_a_loader_a_held_finder_no_hook_makes_gives_reads_the_restored_archive_it_is_rebound_to(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, process: str, rebind: str
) -> None:
    """Startup holds for lib.zip a finder of the program's own subclass of zipimport's, which no
    path hook makes, so the lookup asks it. The program rebinds the loader it gives to other.zip,
    which the run's writes restore too, and reads data.txt, through `get_data` or its resource
    reader: the bytes the writes leave in other.zip, in a child and in Pivot's own process, as
    the run's held finder reads them."""
    program, other, expected = _REBINDS[rebind]
    answers = {
        form: _helper_held_loader_answer(
            tmp_path / form, form, monkeypatch, program, other=other, held=True
        )
        for form in (process, "ran")
    }

    assert answers == {process: expected, "ran": expected}


def test_pkgutils_importer_in_a_child_reads_the_archive_the_program_rebinds_it_to_as_the_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In a child whose overlay is installed, the program takes `pkgutil`'s importer of lib.zip,
    which the run's writes restore, rebinds its `archive` to other.zip, which they restore too,
    and reads data.txt through its resource reader: the bytes the writes leave in other.zip, as
    the run's zipimporter reads them."""
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    answers = {
        form: _helper_held_loader_answer(
            tmp_path / form,
            form,
            monkeypatch,
            _helper_rebound_resource,
            other=_OTHER_RESTORED,
            importer=True,
        )
        for form in ("child", "ran")
    }

    assert answers == {"child": b"other restored, longer", "ran": b"other restored, longer"}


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


def _helper_own_read_of_a_held_entry(
    loader: Any, patch: pytest.MonkeyPatch, *, dropped: bool
) -> object:
    """A program that takes the held loader's entry of data.txt, drops lib.zip's directory from
    zipimport's cache where `dropped`, then reads the member with zipimport's own member reader,
    which opens lib.zip's file itself: its bytes, or its error's type and errno."""
    del patch
    entry = loader._get_files()["rr_held/data.txt"]
    if dropped:
        _helper_directory_cache().pop(loader.archive, None)
    return _helper_member_answer(lambda: _OWN_MEMBER_READ(loader.archive, entry))


@pytest.mark.parametrize("dropped", [False, True], ids=["directory-cached", "directory-dropped"])
@pytest.mark.parametrize("process", sorted(replacement_rows._PROCESSES))
def test_zipimports_own_member_reader_reads_a_held_loaders_entry_as_the_disk_holds_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, process: str, dropped: bool
) -> None:
    """The program reads data.txt with zipimport's own member reader, which opens lib.zip's file
    itself, and the member's entry in the table of a prediction's loader held from its lookup,
    after it drops lib.zip's directory from zipimport's cache or not. In a child, whose cache
    holds the restored directory where it was not dropped, and in Pivot's own process, the read
    takes the disk's own entry of the member, as a start before the run reads it (the accepted
    file-read case), never the restored entry's offsets in the disk's bytes."""
    program = functools.partial(_helper_own_read_of_a_held_entry, dropped=dropped)
    answers = {
        form: _helper_held_loader_answer(tmp_path / form, form, monkeypatch, program)
        for form in (process, "ran", "before")
    }

    assert answers[process] == answers["before"] == b"stale"
    assert answers["ran"] == b"fresh, and longer"


def _helper_held_finder_answer(
    root: pathlib.Path, form: str, members: dict[str, bytes] | None, name: str
) -> object:
    """The origin of `name` as a lookup through the search path entry `root`/entry finds it,
    where Pivot's process holds, for that entry, zipimport's finder of `root`/lib.zip read while
    lib.zip held `_HELD_STANDING`, which no path hook makes for the entry, once the run's writes
    restore lib.zip holding `members` or remove it (None): in a parent's prediction (`form`
    `parent`) through the finders Pivot's process holds, and in the run (`ran`) through the held
    finder once the run drops its caches. None where it finds no module."""
    root.mkdir()
    archive, entry = root / "lib.zip", root / "entry"
    archive.write_bytes(replacement_rows._helper_stored(_HELD_STANDING))
    entry.mkdir()
    held = zipimport.zipimporter(str(archive))
    sys.path_importer_cache[str(entry)] = held
    if form == "ran":
        if members is None:
            archive.unlink()
        else:
            archive.write_bytes(replacement_rows._helper_stored(members))
        held.invalidate_caches()
        found = held.find_spec(name)
    else:
        record = restored_records.record(0) if members is None else _helper_record(root, members)
        overlay = restored_load.Overlay(
            restored_records.RecordsBackend({str(archive): record}, path_walk),
            path_walk,
            restored_archive,
            importer=view_finder._held_finder,
            lookups=archive_scope,
        )
        found = overlay.path_spec(name, [str(entry)])
    return None if found is None else replacement_rows._helper_rooted(found.origin, root)


@pytest.mark.parametrize(
    ("members", "name", "expected"),
    [
        pytest.param(
            _HELD_MEMBERS, "rr_held_added", "<root>/lib.zip/rr_held_added.py", id="restored"
        ),
        pytest.param(None, "rr_held_child", None, id="removed"),
    ],
)
def test_a_held_archive_finder_no_hook_makes_is_asked_of_the_archive_the_writes_leave(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    members: dict[str, bytes] | None,
    name: str,
    expected: object,
) -> None:
    """Pivot's process holds zipimport's finder of lib.zip, read as lib.zip stood before the run,
    for the search path entry `entry` beside it, and no path hook makes that finder for `entry`.
    An earlier stage's restore adds `rr_held_added` to lib.zip, or removes lib.zip. A parent's
    lookup through `entry` reads the archive the writes leave, not the directory the held finder
    read: it finds the added module in the restored archive, and no module, `rr_held_child`
    included, where no archive stands, as the run's held finder does once the run drops its
    caches."""
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    answers = {
        form: _helper_held_finder_answer(tmp_path / form, form, members, name)
        for form in ("parent", "ran")
    }

    assert answers == {"parent": expected, "ran": expected}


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


def _helper_member_named_get_data(archive: str) -> types.CodeType:
    """Code for `zipimporter.get_data` that reads the member its third parameter names, which the
    function's defaults give, from the archive at `archive`, with that archive's own table,
    whatever path it is asked for."""
    source = (
        "def get_data(self, pathname, member):\n"
        f"    return _get_data({archive!r}, _read_directory({archive!r})[member])\n"
    )
    made = compile(source, "<the program's>", "exec").co_consts
    return next(code for code in made if isinstance(code, types.CodeType))


def _helper_defaults_set_after_a_read(
    loader: Any, patch: pytest.MonkeyPatch
) -> tuple[bytes, bytes]:
    """A program that swaps the code of zipimport's own `zipimporter.get_data` in place for code
    that reads the member its defaults name from sig.zip beside lib.zip, with defaults naming
    sig.txt, reads data.txt through the held loader, then sets that function's defaults in place
    to name pad.txt and reads again."""
    sig = pathlib.Path(loader.archive).with_name("sig.zip")
    sig.write_bytes(
        replacement_rows._helper_stored({"pad.txt": b"stored first", "sig.txt": b"sig"})
    )
    own = vars(zipimport.zipimporter)["get_data"]
    patch.setattr(own, "__code__", _helper_member_named_get_data(str(sig)))
    patch.setattr(own, "__defaults__", ("sig.txt",))
    first = loader.get_data(f"{loader.archive}/rr_held/data.txt")
    patch.setattr(own, "__defaults__", ("pad.txt",))
    return first, loader.get_data(f"{loader.archive}/rr_held/data.txt")


@pytest.mark.parametrize("process", sorted(replacement_rows._PROCESSES))
def test_a_held_loader_runs_the_defaults_the_program_sets_after_its_first_read(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, process: str
) -> None:
    """A prediction's loader held from its lookup reads data.txt through zipimport's own
    `zipimporter.get_data`, whose code the program swapped in place for code that reads the
    member the function's defaults name from sig.zip; then the program sets those defaults in
    place to name another member, pad.txt, and reads again. In a child and in Pivot's own
    process, the second read takes the defaults the program set, as the run's does, not the
    ones the first read took."""
    predicted = _helper_held_loader_answer(
        tmp_path / process, process, monkeypatch, _helper_defaults_set_after_a_read
    )
    ran = _helper_held_loader_answer(
        tmp_path / "ran", "ran", monkeypatch, _helper_defaults_set_after_a_read
    )

    assert predicted == ran == (b"sig", b"stored first")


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


@contextlib.contextmanager
def _helper_io_handed_on() -> "Iterator[None]":
    """While the block runs, zipimport's `_io` is a program's own that hands each open on to
    Python's, which reads the disk; then it is zipimport's own again."""
    names: dict[str, Any] = zipimport.__dict__
    held = names["_io"]
    names["_io"] = types.SimpleNamespace(open_code=held.open_code)
    try:
        yield
    finally:
        names["_io"] = held


def _helper_table_read_again_through_its_io(loader: Any, patch: pytest.MonkeyPatch) -> object:
    """A program that, with an `_io` of its own in zipimport's place (`_helper_io_handed_on`),
    invalidates the held loader and has it read lib.zip's directory again, then puts zipimport's
    `_io` back and reads data.txt."""
    del patch
    with _helper_io_handed_on():
        loader.invalidate_caches()
        loader._get_files()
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
        pytest.param(
            _helper_table_read_again_through_its_io, id="directory-read-again-through-its-io"
        ),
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
    directory again, with zipimport's `_io` or one of its own that it then puts back, invalidates
    the loader, clears the cache or deletes the entry, then reads data.txt or lists the archive's
    modules through the loader. The child's cache holds the directory of the bytes the restore
    leaves, as the run's holds it, read from those bytes whatever `_io` stood as it was read, so
    each read gives the run's answer."""
    predicted = _helper_held_loader_answer(tmp_path / "child", "child", monkeypatch, program)
    ran = _helper_held_loader_answer(tmp_path / "ran", "ran", monkeypatch, program)

    assert predicted == ran


# `pkgutil`'s two names that a lookup's overlay answers in a child, as this process holds them
_PKGUTIL_NAMES = {name: vars(pkgutil)[name] for name in ("get_importer", "extend_path")}


def _helper_untouched_modules() -> bool:
    """Whether zipimport's module, its directory cache and `pkgutil`'s two names are of their own
    types and objects, as no lookup changes them in Pivot's process."""
    return (
        type(zipimport) is types.ModuleType
        and type(_helper_directory_cache()) is dict
        and {name: vars(pkgutil)[name] for name in _PKGUTIL_NAMES} == _PKGUTIL_NAMES
    )


def _helper_cache_editing_spec(
    importer: Any,
    fullname: str,
    target: object = None,
    *,
    edit: str,
    seen: list[object],
    during: list[bool],
) -> object:
    """A program's replacement of zipimport's `find_spec` that notes in `during` whether
    zipimport's module, its cache and `pkgutil` are as they stand outside a lookup, reads the
    directory zipimport's cache holds for the finder's archive into `seen`, then makes the edit
    `edit` of that cache, reads another archive through a finder of its own (`another-archive`),
    or lists the archive's modules through `pkgutil` into `seen`, then asks zipimport's own
    `find_spec`."""
    during.append(_helper_untouched_modules())
    cache = _helper_directory_cache()
    files = cache[importer.archive]
    seen.append(sorted(files))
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
    elif edit == "another-archive":
        zipimport.zipimporter(str(pathlib.Path(importer.archive).with_name("other.zip")))
    elif edit == "pkgutil":
        seen.append(sorted(item.name for item in pkgutil.iter_modules([importer.archive])))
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


def _helper_parent_overlay(
    root: pathlib.Path, archive: pathlib.Path, *others: pathlib.Path
) -> restored_load.Overlay:
    """A parent's overlay, with no hooks installed, over a restore that leaves `archive`, and
    each of `others`, holding `_LOOKUP_FRESH`, its object kept in `root`."""
    return restored_load.Overlay(
        restored_records.RecordsBackend(
            {str(path): _helper_record(root, _LOOKUP_FRESH) for path in (archive, *others)},
            path_walk,
        ),
        path_walk,
        restored_archive,
        importer=view_finder._held_finder,
        lookups=archive_scope,
    )


def _helper_outcome(read: "Callable[[], object]") -> object:
    """What `read` gives, or its error's type and message."""
    try:
        return read()
    except Exception as error:  # noqa: BLE001 - the error is the answer compared
        return type(error).__name__, str(error)


def _helper_kept_lookup(
    overlay: restored_load.Overlay, archive: pathlib.Path, name: str = "rr_lookup"
) -> object:
    """The origin of `name` as `overlay` looks it up in `archive`, as the parent's lookup runs
    it: removing, as it ends, each key added to zipimport's cache while it ran."""
    with view_finder._zip_directories_kept():
        found = overlay.path_spec(name, [str(archive)])
    return None if found is None else found.origin


def _helper_left_in_cache(archive: pathlib.Path, before: set[str]) -> tuple[bool, bool]:
    """Whether zipimport's directory cache, after a lookup, holds no key the lookup added beside
    the keys `before`, and no restored entry for `archive`: the entries it holds there, if any,
    are the disk's (the program may have dropped or changed some)."""
    cache = _helper_directory_cache()
    held = cache.get(str(archive)) or {}
    disk = cast("dict[str, tuple[object, ...]]", _OWN_READ_DIRECTORY(str(archive)))
    return set(cache) <= before, set(held) <= set(disk) and all(
        entry[4] == disk[name][4] for name, entry in held.items()
    )


def _helper_lookup_cache_answer(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, edit: str
) -> tuple[object, list[object], tuple[bool, ...]]:
    """A parent's lookup of `rr_lookup` in `root`/lib.zip, which stands on the disk as it stood
    before an earlier stage's restore, with its restored bytes in the overlay's records and its
    disk directory in zipimport's cache, while the program's `find_spec` reads and edits that
    cache (`_helper_cache_editing_spec`): the lookup's answer, what the program's own reads gave,
    and whether the lookup left no added key and no restored entry in zipimport's cache, kept
    the cache object, and kept zipimport's module and `pkgutil` as they stand, during and after
    it."""
    root.mkdir()
    archive = root / "lib.zip"
    archive.write_bytes(replacement_rows._helper_stored(_LOOKUP_STANDING))
    (root / "other.zip").write_bytes(replacement_rows._helper_stored(_LOOKUP_STANDING))
    zipimport.zipimporter(str(archive))
    cache = _helper_directory_cache()
    before = set(cache)
    seen = list[object]()
    during = list[bool]()
    overlay = _helper_parent_overlay(root, archive)
    with monkeypatch.context() as patch:
        patch.setattr(
            zipimport.zipimporter,
            "find_spec",
            functools.partialmethod(
                _helper_cache_editing_spec, edit=edit, seen=seen, during=during
            ),
        )
        answer = _helper_outcome(lambda: _helper_kept_lookup(overlay, archive))
    left = (
        *_helper_left_in_cache(archive, before),
        _helper_directory_cache() is cache,
        all(during),
        _helper_untouched_modules(),
    )
    return replacement_rows._helper_rooted(answer, root), seen, left


# The origin of `rr_lookup` in the restored lib.zip, and the members of lib.zip as it stood
_ORIGIN = "<root>/lib.zip/rr_lookup.py"
_STANDING_NAMES = sorted(_LOOKUP_STANDING)


@pytest.mark.parametrize(
    ("edit", "answer", "seen"),
    [
        pytest.param("unchanged", _ORIGIN, [_STANDING_NAMES], id="unchanged"),
        pytest.param("delete-member", _ORIGIN, [_STANDING_NAMES], id="delete-member"),
        pytest.param("shorten-member", _ORIGIN, [_STANDING_NAMES], id="shorten-member"),
        pytest.param("delete-directory", _ORIGIN, [_STANDING_NAMES], id="delete-directory"),
        pytest.param("nested", _ORIGIN, [_STANDING_NAMES, ["pad.txt"]], id="nested"),
        pytest.param("another-archive", _ORIGIN, [_STANDING_NAMES], id="another-archive"),
        pytest.param(
            "raises",
            ("RuntimeError", "the program refuses the lookup"),
            [_STANDING_NAMES],
            id="raises",
        ),
        pytest.param("pkgutil", _ORIGIN, [_STANDING_NAMES, ["rr_lookup"]], id="pkgutil"),
    ],
)
def test_a_parent_lookup_answers_from_its_own_table_while_the_program_edits_zipimports_cache(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, edit: str, answer: object, seen: object
) -> None:
    """A parent's lookup through lib.zip, whose restore adds `rr_extra` and lengthens the other
    members, while the program's `find_spec` reads zipimport's cache and edits it, reads another
    archive, asks again inside the edit, raises, or lists the archive through `pkgutil`: the
    lookup answers from its own table of the restored archive, as with no edit, and the program's
    own reads see Pivot's process as it stands, the disk's directory of lib.zip (the case of a
    finder that is not Python's own). The program's edits of Pivot's cache stay; the lookup
    leaves no key it added and no restored entry in that cache, and zipimport's module, its cache
    and `pkgutil` keep their objects throughout."""
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    predicted, program_read, left = _helper_lookup_cache_answer(
        tmp_path / "parent", monkeypatch, edit
    )

    assert predicted == answer
    assert program_read == seen
    assert left == (True, True, True, True, True)


class _ListedFinder:
    """A third-party importer whose listing is its own, not the archive's."""

    def find_spec(
        self, fullname: str, target: object = None
    ) -> importlib.machinery.ModuleSpec | None:
        del fullname, target
        return None

    def iter_modules(self, prefix: str = "") -> list[tuple[str, bool]]:
        return [(prefix + "third_party", False)]


@pytest.mark.parametrize("held", ["miss", "none", "zipimporter", "third-party", "directory"])
def test_pkgutil_lists_a_restored_archive_through_the_childs_effective_importer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, held: str
) -> None:
    """In a child whose overlay is installed, `pkgutil.iter_modules` of lib.zip, which the run's
    writes restore where no archive stood (`held` "miss" or "none" in `sys.path_importer_cache`),
    over an older one zipimport's finder holds, or over a directory whose filesystem finder the
    child holds, lists the restored archive's modules, as the run's new worker does, and once
    `pkgutil.get_importer` gave its importer, zipimport's directory cache holds the restored
    archive's table, as the run's zipimporter leaves it; a third-party importer held for the
    entry is asked as it is; a value held for the entry stays there, as `pkgutil` leaves it; and
    `pkgutil.get_importer` is put back as the overlay closes."""
    archive = tmp_path / "lib.zip"
    fresh = {"rr/__init__.py": b"", "rr_added.py": b"", "rr_child.py": b""}
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    if held == "none":
        sys.path_importer_cache[str(archive)] = None
    elif held == "zipimporter":
        archive.write_bytes(replacement_rows._helper_stored({"rr_old.py": b""}))
        sys.path_importer_cache[str(archive)] = zipimport.zipimporter(str(archive))
    elif held == "third-party":
        sys.path_importer_cache[str(archive)] = _ListedFinder()
    elif held == "directory":
        archive.mkdir()
        (archive / "rr_dir.py").write_bytes(b"")
        pkgutil.get_importer(str(archive))
    cached = sys.path_importer_cache.get(str(archive))
    overlay = _helper_records_overlay({str(archive): _helper_record(tmp_path, fresh)})
    before_get_importer = pkgutil.get_importer
    overlay.install(importlib.machinery.PathFinder)
    try:
        pkgutil.get_importer(str(archive))
        table = sorted(_helper_directory_cache().get(str(archive)) or ())
        predicted = _helper_outcome(
            lambda: sorted(item.name for item in pkgutil.iter_modules([str(archive)]))
        )
        kept = sys.path_importer_cache.get(str(archive))
    finally:
        overlay.close()
    assert pkgutil.get_importer is before_get_importer
    if held != "miss":
        assert kept is cached
    if held == "third-party":
        assert predicted == ["third_party"]
    else:
        sys.path_importer_cache.pop(str(archive), None)
        _helper_directory_cache().pop(str(archive), None)
        if held == "directory":
            shutil.rmtree(archive)
        archive.write_bytes(replacement_rows._helper_stored(fresh))
        pkgutil.get_importer(str(archive))
        ran_table = sorted(_helper_directory_cache().get(str(archive)) or ())
        ran = sorted(item.name for item in pkgutil.iter_modules([str(archive)]))
        assert (predicted, table) == (ran, ran_table)
        assert ran == ["rr", "rr_added", "rr_child"]


# Each read a program makes through a search path entry: an import's lookup (`PathFinder`), a
# lookup through a given path (`PathFinder.find_spec`, which a prediction answers with
# `Overlay.path_spec`), `pkgutil.get_importer` and `pkgutil.extend_path`
_ENTRY_READS = ("import", "path-spec", "get-importer", "extend-path")


def _helper_entry_read(
    read: str, entry: str, overlay: restored_load.Overlay | None, patch: pytest.MonkeyPatch
) -> object:
    """What the read `read` (`_ENTRY_READS`) through the search path entry `entry` gives: the
    origin of `vr_blocked`'s spec, the importer's class and path, or the path `extend_path`
    gives the package `vr_pk.vr_ns` of a package `vr_pk` whose path holds `entry` alone."""
    if read == "import" or (read == "path-spec" and overlay is None):
        found = importlib.machinery.PathFinder.find_spec("vr_blocked", [entry])
    elif read == "path-spec":
        assert overlay is not None
        found = overlay.path_spec("vr_blocked", [entry])
    elif read == "get-importer":
        importer: Any = pkgutil.get_importer(entry)
        return None if importer is None else (type(importer).__name__, importer.path)
    else:
        package = types.ModuleType("vr_pk")
        package.__path__ = [entry]
        patch.setitem(sys.modules, "vr_pk", package)
        return tuple(pkgutil.extend_path(["<given>"], "vr_pk.vr_ns"))
    return None if found is None else found.origin


# The members of the search path entry `lib` the rows below read
_ENTRY_MEMBERS = {"vr_blocked.py": b"VALUE = 'blocked'\n", "vr_ns/part.py": b""}
# What each read (`_ENTRY_READS`) through `lib` gives where it finds the entry
_ENTRY_FOUND = {
    "import": "<root>/lib/vr_blocked.py",
    "path-spec": "<root>/lib/vr_blocked.py",
    "get-importer": ("FileFinder", "<root>/lib"),
    "extend-path": ("<given>", "<root>/lib/vr_ns"),
}


def _helper_programs_none(entry: pathlib.Path) -> None:
    """The program caches `None` for the search path entry `entry`."""
    sys.path_importer_cache[str(entry)] = None


def _helper_lookups_none(entry: pathlib.Path) -> None:
    """The import system caches its finder of `entry`, `None` where no hook takes it, at a
    lookup of another module through it."""
    importlib.machinery.PathFinder.find_spec("vr_other", [str(entry)])


def _helper_programs_none_once_invalidated(entry: pathlib.Path) -> None:
    """The import system caches its finder of `entry` (`_helper_lookups_none`), the program
    drops the import system's caches (`importlib.invalidate_caches`), then caches `None` for
    `entry`."""
    _helper_lookups_none(entry)
    importlib.invalidate_caches()
    _helper_programs_none(entry)


@pytest.mark.parametrize("read", _ENTRY_READS)
@pytest.mark.parametrize(
    ("cache", "written", "found"),
    [
        pytest.param(
            _helper_programs_none, "standing", False, id="programs-none-standing-directory"
        ),
        pytest.param(
            _helper_programs_none, "made", False, id="programs-none-directory-the-writes-make"
        ),
        pytest.param(
            _helper_lookups_none, "made", True, id="lookups-none-directory-the-writes-make"
        ),
        pytest.param(
            _helper_programs_none_once_invalidated,
            "made",
            False,
            id="programs-none-once-invalidated-directory-the-writes-make",
        ),
    ],
)
def test_an_entry_whose_none_the_program_caches_gives_no_finder_in_a_child_as_in_the_run(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    read: str,
    cache: "Callable[[pathlib.Path], None]",
    written: str,
    found: bool,
) -> None:
    """In a child whose overlay is installed, the program caches `None` for the search path entry
    `lib`, a directory standing on the disk or one only the run's writes make, holding
    `vr_blocked.py` and the namespace portion `vr_ns`: an import's lookup, a lookup through that
    path, `pkgutil.get_importer` and `pkgutil.extend_path` skip the entry, as the run's
    `PathFinder` and `pkgutil` take that `None`, also where the child's own import system had
    cached a `None` there before the program dropped its caches (`importlib.invalidate_caches`).
    A `None` the child's own import system caches for a directory only the writes make, at a
    lookup of another module, is no finder of the program's: each read finds the entry as the
    run's does."""
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    answers = dict[str, object]()
    for form in ("child", "ran"):
        root = tmp_path / form
        entry = root / "lib"
        records = dict[str, str]()
        for name, data in _ENTRY_MEMBERS.items():
            if form == "ran" or written == "standing":
                (entry / name).parent.mkdir(parents=True, exist_ok=True)
                (entry / name).write_bytes(data)
            else:
                records[str(entry / name)] = restored_rows._helper_file(root / "objects", data)
        overlay = _helper_records_overlay(records) if form == "child" else None
        with (
            contextlib.nullcontext()
            if overlay is None
            else restored_rows._helper_installed(overlay)
        ):
            cache(entry)
            answer = _helper_entry_read(read, str(entry), overlay, monkeypatch)
        answers[form] = replacement_rows._helper_rooted(answer, root)

    skipped = ("<given>",) if read == "extend-path" else None
    answer = _ENTRY_FOUND[read] if found else skipped
    assert answers == {"child": answer, "ran": answer}


@pytest.mark.parametrize(
    ("read", "answer"),
    [
        pytest.param("import", None, id="import"),
        pytest.param("path-spec", None, id="path-spec"),
        pytest.param("get-importer", _ENTRY_FOUND["get-importer"], id="get-importer"),
        pytest.param("extend-path", _ENTRY_FOUND["extend-path"], id="extend-path"),
    ],
)
def test_a_none_the_program_caches_for_the_working_directory_blocks_the_empty_entry(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, read: str, answer: object
) -> None:
    """In a child whose overlay is installed, the working directory `lib` holds `vr_blocked.py`
    and the namespace portion `vr_ns`, and the program caches `None` for it. The search path
    entry `''`, which `PathFinder` keys by the working directory, gives no finder to an import's
    lookup or a lookup through that path, as in the run; `pkgutil`, which keys `''` as it is
    spelled, finds the entry, as the run's does."""
    started = dict(sys.path_importer_cache)
    answers = dict[str, object]()
    for form in ("child", "ran"):
        root = tmp_path / form
        entry = root / "lib"
        for name, data in _ENTRY_MEMBERS.items():
            (entry / name).parent.mkdir(parents=True, exist_ok=True)
            (entry / name).write_bytes(data)
        monkeypatch.setattr(sys, "path_importer_cache", dict(started))
        monkeypatch.chdir(entry)
        overlay = _helper_records_overlay({}) if form == "child" else None
        with (
            contextlib.nullcontext()
            if overlay is None
            else restored_rows._helper_installed(overlay)
        ):
            _helper_programs_none(pathlib.Path.cwd())
            found = _helper_entry_read(read, "", overlay, monkeypatch)
        answers[form] = replacement_rows._helper_rooted(found, root)

    assert answers == {"child": answer, "ran": answer}


def test_the_finder_pkgutil_gives_for_a_directory_the_writes_make_reads_the_disk_called_directly(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In a child whose overlay is installed, `lib`, a directory only the run's writes make, is
    on the search path. Program code asks the finder `pkgutil.get_importer` gives for `lib` for
    `vr_made` itself: that filesystem finder reads the disk as it stood before the run, where no
    `lib` stood, and finds nothing (the accepted file-read case). The import system's lookup of
    `vr_made`, through the overlay, finds the module the writes make."""
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    entry = tmp_path / "lib"
    made = restored_rows._helper_file(tmp_path / "objects", b"VALUE = 'made'\n")
    overlay = _helper_records_overlay({str(entry / "vr_made.py"): made})
    monkeypatch.setattr(sys, "path", [str(entry), *sys.path])
    with restored_rows._helper_installed(overlay):
        finder: Any = pkgutil.get_importer(str(entry))
        direct = finder.find_spec("vr_made")
        imported = importlib.machinery.PathFinder.find_spec("vr_made")

    assert {
        "direct": (type(finder).__name__, direct),
        "import": None if imported is None else imported.origin,
    } == {"direct": ("FileFinder", None), "import": str(entry / "vr_made.py")}


def _helper_holding_spec(
    importer: Any,
    fullname: str,
    target: object = None,
    *,
    held: "dict[str, tuple[threading.Event, threading.Event]]",
    listed: dict[str, list[str]],
    untouched: list[bool],
) -> object:
    """A program's replacement of zipimport's `find_spec` that, asked of the finder of an archive
    `held` names, sets that archive's first event and waits for its second, notes in `untouched`
    whether zipimport's module, its cache and `pkgutil` are as they stand outside a lookup, then
    lists the archive's modules through `pkgutil` into `listed` and asks zipimport's own
    `find_spec`."""
    events = held.get(importer.archive)
    if events is not None:
        inside, leave = events
        inside.set()
        assert leave.wait(10), "the other thread never reached its step"
        untouched.append(_helper_untouched_modules())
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
    disk, as it does with no lookup running, and sees zipimport's module, its cache and `pkgutil`
    as they stand. The program's own listing through `pkgutil` on the lookup's thread reads
    Pivot's process as it stands too, the disk's archive (the case of a finder that is not
    Python's own), and the lookup finds the restored module."""
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    archive = tmp_path / "lib.zip"
    archive.write_bytes(replacement_rows._helper_stored(_LOOKUP_STANDING))
    overlay = _helper_parent_overlay(tmp_path, archive)
    cache = _helper_directory_cache()
    outside = _helper_ordinary_answer(str(archive))
    before = set(cache)
    inside, leave = threading.Event(), threading.Event()
    during = list[object]()
    listed = dict[str, list[str]]()
    untouched = list[bool]()

    def other() -> None:
        try:
            if inside.wait(10):
                during.append((_helper_ordinary_answer(str(archive)), _helper_untouched_modules()))
        finally:
            leave.set()

    monkeypatch.setattr(
        zipimport.zipimporter,
        "find_spec",
        functools.partialmethod(
            _helper_holding_spec,
            held={str(archive): (inside, leave)},
            listed=listed,
            untouched=untouched,
        ),
    )
    thread = threading.Thread(target=other, daemon=True)
    thread.start()
    found = _helper_kept_lookup(overlay, archive)
    thread.join(10)

    assert outside == (["stale"], "zipimporter", ["rr_lookup"])
    assert during == [(outside, True)]
    assert (listed, untouched) == ({str(archive): ["rr_lookup"]}, [True])
    assert found == str(archive / "rr_lookup.py")
    assert _helper_directory_cache() is cache
    assert _helper_left_in_cache(archive, before) == (True, True)
    assert _helper_untouched_modules()


def test_parent_lookups_overlapping_on_two_threads_leave_zipimport_and_pkgutil_as_they_were(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two parent lookups run on two threads of Pivot's process, each through its own lib.zip an
    earlier stage's restore lengthens, or, for the second, puts where none stood: the second starts
    while the first is held inside the program's `find_spec`, and ends after the first. Each finds
    its restored module. The program's own listing through `pkgutil` in each reads Pivot's process
    as it stands (the case of a finder that is not Python's own): the first archive's modules as
    the disk holds it, and none where no archive stood. zipimport's module, its cache and
    `pkgutil` keep their objects while both lookups run, and its cache and entries are left as
    they were."""
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    cache = _helper_directory_cache()
    kept = dict(cache)
    lookups = dict[str, tuple[restored_load.Overlay, pathlib.Path]]()
    for side in ("first", "second"):
        root = tmp_path / side
        root.mkdir()
        archive = root / "lib.zip"
        if side == "first":
            archive.write_bytes(replacement_rows._helper_stored(_LOOKUP_STANDING))
        lookups[side] = (_helper_parent_overlay(root, archive), archive)
    listed = dict[str, list[str]]()
    untouched = list[bool]()
    first_inside, second_inside, first_ended = (threading.Event() for _ in range(3))
    monkeypatch.setattr(
        zipimport.zipimporter,
        "find_spec",
        functools.partialmethod(
            _helper_holding_spec,
            held={
                str(lookups["first"][1]): (first_inside, second_inside),
                str(lookups["second"][1]): (second_inside, first_ended),
            },
            listed=listed,
            untouched=untouched,
        ),
    )
    found = dict[str, object]()

    def lookup(side: str) -> None:
        found[side] = _helper_outcome(lambda: _helper_kept_lookup(*lookups[side]))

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

    assert found == {side: str(archive / "rr_lookup.py") for side, (_, archive) in lookups.items()}
    assert listed == {str(lookups["first"][1]): ["rr_lookup"], str(lookups["second"][1]): []}
    assert untouched == [True, True]
    assert _helper_directory_cache() is cache
    assert cache == kept
    assert _helper_untouched_modules()


# How program code is reached inside a parent's lookup through zipimport's finder: a replacement
# of `zipimporter.find_spec` that hands on to zipimport's own, or a replacement of the import
# system's `spec_from_loader`, which zipimport's `find_spec` hands its finder once it found a
# module
_REACHED = ("find-spec", "spec-from-loader")


def _helper_acting_spec(
    importer: Any, fullname: str, target: object = None, *, act: "Callable[[Any, str], None]"
) -> object:
    """A program's replacement of zipimport's `find_spec` that runs `act` on its finder, then
    asks zipimport's own `find_spec`."""
    act(importer, fullname)
    return replacement_rows._OWN_FIND_SPEC(importer, fullname, target)


def _helper_acting_spec_from_loader(
    name: str, loader: object, *, act: "Callable[[Any, str], None]", **keywords: Any
) -> object:
    """A program's replacement of the import system's `spec_from_loader`: the spec its own gives,
    then `act` run on a zipimport finder it is handed."""
    found = _OWN_SPEC_FROM_LOADER(name, loader, **keywords)
    if isinstance(loader, zipimport.zipimporter):
        act(loader, name)
    return found


@contextlib.contextmanager
def _helper_program_code(
    patch: pytest.MonkeyPatch, reached: str, act: "Callable[[Any, str], None]"
) -> "Iterator[None]":
    """While the block runs, `act(finder, fullname)` runs as program code inside each lookup
    through zipimport's finder, reached as `reached` (`_REACHED`) says."""
    with patch.context() as held:
        if reached == "spec-from-loader":
            held.setattr(
                _BOOTSTRAP,
                "spec_from_loader",
                functools.partial(_helper_acting_spec_from_loader, act=act),
            )
        else:
            held.setattr(
                zipimport.zipimporter,
                "find_spec",
                functools.partialmethod(_helper_acting_spec, act=act),
            )
        yield


def _helper_read_with_own_reader(loader: Any, read: list[object]) -> None:
    """Program code that reads pad.txt through the finder `loader`, into `read`, with a member
    reader of its own in zipimport's place, one that opens the archive's file at the offsets of
    the entry it is handed, then takes zipimport's back."""
    names: dict[str, Any] = zipimport.__dict__
    held = names["_get_data"]
    names["_get_data"] = _helper_stored_member
    try:
        read.append(_helper_outcome(lambda: loader.get_data(f"{loader.archive}/pad.txt")))
    finally:
        names["_get_data"] = held


def _helper_dropping_and_invalidating(loader: Any, read: list[object]) -> None:
    """Program code that drops `rr_lookup.py` from the table the finder `loader` reads and
    invalidates that finder."""
    del read
    loader._get_files().pop("rr_lookup.py", None)
    loader.invalidate_caches()


def _helper_invalidating_then_reading_own(loader: Any, read: list[object]) -> None:
    """Program code that invalidates the finder `loader`, then reads pad.txt through it with a
    member reader of its own (`_helper_read_with_own_reader`)."""
    loader.invalidate_caches()
    _helper_read_with_own_reader(loader, read)


def _helper_rebinding_then_reading_own(loader: Any, read: list[object]) -> None:
    """Program code that rebinds the finder `loader`'s `archive` to other.zip beside lib.zip,
    reads pad.txt through it with a member reader of its own (`_helper_read_with_own_reader`)
    and binds it back."""
    archive = loader.archive
    loader.archive = str(pathlib.Path(archive).with_name("other.zip"))
    try:
        _helper_read_with_own_reader(loader, read)
    finally:
        loader.archive = archive


def _helper_rereading_with_own_io(loader: Any, read: list[object]) -> None:
    """Program code that, with an `_io` of its own in zipimport's place (`_helper_io_handed_on`),
    invalidates the finder `loader` and has it read its table again, then puts zipimport's `_io`
    back and reads pad.txt through the finder."""
    with _helper_io_handed_on():
        loader.invalidate_caches()
        loader._get_files()
    read.append(_helper_outcome(lambda: loader.get_data(f"{loader.archive}/pad.txt")))


def _helper_rebinding_the_cache(loader: Any, read: list[object]) -> None:
    """Program code that rebinds zipimport's directory cache to an empty one."""
    del loader, read
    zipimport.__dict__["_zip_directory_cache"] = {}


def _helper_shortening_pad(loader: Any, read: list[object]) -> None:
    """Program code that shortens pad.txt's entry in the table the finder `loader` reads, in
    place, to 3 bytes, then reads pad.txt through the finder."""
    files = loader._get_files()
    entry = files["pad.txt"]
    files["pad.txt"] = (*entry[:2], 3, 3, *entry[4:])
    read.append(_helper_outcome(lambda: loader.get_data(f"{loader.archive}/pad.txt")))


def _helper_reading_an_untouched_archive(loader: Any, read: list[object]) -> None:
    """Program code that rebinds the finder `loader`'s `archive` to sig.zip beside lib.zip,
    which the run's writes leave untouched, reads pad.txt through it and binds it back."""
    archive = loader.archive
    loader.archive = str(pathlib.Path(archive).with_name("sig.zip"))
    try:
        read.append(_helper_outcome(lambda: loader.get_data(f"{loader.archive}/pad.txt")))
    finally:
        loader.archive = archive


def _helper_loader_edit(
    loader: Any,
    fullname: str,
    *,
    edit: "Callable[[Any, list[object]], None]",
    during: list[bool],
    read: list[object],
) -> None:
    """Program code that notes in `during` whether zipimport's module, its cache and `pkgutil`
    are as they stand outside a lookup and, run on lib.zip's finder `loader` for `rr_lookup`,
    makes the change `edit`, which notes each of its reads in `read`."""
    during.append(_helper_untouched_modules())
    if fullname == "rr_lookup":
        edit(loader, read)


def _helper_loader_edit_answer(
    root: pathlib.Path,
    form: str,
    monkeypatch: pytest.MonkeyPatch,
    edit: "Callable[[Any, list[object]], None]",
    reached: str,
) -> tuple[object, list[object], object]:
    """What zipimport's finder of `root`/lib.zip answers for `rr_lookup` while program code
    reached as `reached` says (`_helper_program_code`) makes the change `edit`
    (`_helper_loader_edit`), in the run (`form` "ran", the restored lib.zip and other.zip on the
    disk) or in a parent's prediction (both archives as they stood on the disk, lib.zip's
    directory in zipimport's cache), with sig.zip, which the run's writes leave untouched, beside
    them; what the program's own reads gave; and what the prediction leaves behind (None in the
    run): whether zipimport's cache holds no key the lookup added and no restored entry, whether
    zipimport's module, its cache and `pkgutil` kept their objects during and after the lookup,
    the strings of the code the archive's own loader loads from the archive as it stood, and
    pad.txt as the prediction's loader reads it outside any lookup."""
    root.mkdir()
    archive = root / "lib.zip"
    other = root / "other.zip"
    for path in (archive, other):
        path.write_bytes(
            replacement_rows._helper_stored(_LOOKUP_FRESH if form == "ran" else _LOOKUP_STANDING)
        )
    (root / "sig.zip").write_bytes(replacement_rows._helper_stored({"pad.txt": b"sig pad"}))
    native = zipimport.zipimporter(str(archive))
    before = set(_helper_directory_cache())
    during = list[bool]()
    read = list[object]()
    act = functools.partial(_helper_loader_edit, edit=edit, during=during, read=read)
    found: Any = None
    with _helper_program_code(monkeypatch, reached, act):
        overlay = _helper_parent_overlay(root, archive, other)
        try:
            with view_finder._zip_directories_kept():
                found = (
                    native.find_spec("rr_lookup")
                    if form == "ran"
                    else overlay.path_spec("rr_lookup", [str(archive)])
                )
            answer = None if found is None else found.origin
        except Exception as error:  # noqa: BLE001 - the lookup error is compared with the run
            answer = type(error).__name__, str(error)
    if form == "ran":
        return replacement_rows._helper_rooted(answer, root), read, None
    left = (
        *_helper_left_in_cache(archive, before),
        all(during) and _helper_untouched_modules(),
        _helper_outcome(
            lambda: [
                value for value in native.get_code("rr_lookup").co_consts if isinstance(value, str)
            ]
        ),
        _helper_outcome(lambda: found.loader.get_data(f"{archive}/pad.txt")),
    )
    return (
        replacement_rows._helper_rooted(answer, root),
        read,
        replacement_rows._helper_rooted(left, root),
    )


@pytest.mark.parametrize("reached", _REACHED)
@pytest.mark.parametrize(
    ("edit", "read", "ran_read"),
    [
        pytest.param(_helper_dropping_and_invalidating, [], [], id="invalidate"),
        pytest.param(
            _helper_read_with_own_reader,
            [_LOOKUP_STANDING["pad.txt"]],
            [_LOOKUP_FRESH["pad.txt"]],
            id="reader-put-back",
        ),
        pytest.param(
            _helper_invalidating_then_reading_own,
            [_LOOKUP_STANDING["pad.txt"]],
            [_LOOKUP_FRESH["pad.txt"]],
            id="invalidate-then-own-reader",
        ),
        pytest.param(
            _helper_rebinding_then_reading_own,
            [_LOOKUP_STANDING["pad.txt"]],
            [_LOOKUP_FRESH["pad.txt"]],
            id="rebind-then-own-reader",
        ),
        pytest.param(
            _helper_rereading_with_own_io,
            [_LOOKUP_FRESH["pad.txt"]],
            [_LOOKUP_FRESH["pad.txt"]],
            id="io-put-back-around-a-reread",
        ),
        pytest.param(_helper_rebinding_the_cache, [], [], id="rebind"),
        pytest.param(
            _helper_shortening_pad,
            [_LOOKUP_FRESH["pad.txt"][:3]],
            [_LOOKUP_FRESH["pad.txt"][:3]],
            id="pad-shortened",
        ),
        pytest.param(
            _helper_reading_an_untouched_archive,
            [b"sig pad"],
            [b"sig pad"],
            id="rebind-to-an-untouched-archive",
        ),
    ],
)
def test_a_parent_lookup_answers_as_the_run_whatever_the_program_does_through_the_finder(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    edit: "Callable[[Any, list[object]], None]",
    read: list[bytes],
    ran_read: list[bytes],
    reached: str,
) -> None:
    """A parent's lookup through lib.zip, whose restore adds `rr_extra` and lengthens the other
    members, as another restore lengthens other.zip's, while program code drops a member through
    the finder it is handed and invalidates that finder, reads through it with a member reader
    of its own that it then takes back (as it is, once it invalidated the finder, or with the
    finder rebound to other.zip), has the finder read its table again with an `_io` of its own
    that it then takes back, rebinds zipimport's directory cache, shortens an entry of the
    finder's table in place and reads that member through the finder, or rebinds the finder to
    sig.zip, which the run's writes leave untouched, and reads through it, answers as the run
    does: the finder Pivot hands the program reads and edits the lookup's own table, as the run's
    reads the cache its zipimport reads, whether that code replaced zipimport's `find_spec` or
    the import system's `spec_from_loader`. The program's own member reader reads the disk's
    pad.txt with the disk's table, as a start before the run reads it (the accepted file-read
    case), where the run's reads the restored pad.txt, never the restored table's offsets in the
    disk's bytes, also where zipimport's code reads the table again, of lib.zip or of the archive
    the finder is rebound to. Every other read gives the run's: a table read again while the
    program's `_io` stood is of the restored bytes once zipimport's `_io` is back, an entry the
    program put in the lookup's table reads the restored bytes it names, and the finder rebound
    to sig.zip reads sig.zip on the disk. Afterwards zipimport's cache holds no key the lookup
    added and no restored entry, zipimport's module and `pkgutil` kept their objects, the
    archive's own loader still loads the code that stood, and the prediction's loader still reads
    the restored archive."""
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    predicted, program_read, left = _helper_loader_edit_answer(
        tmp_path / "parent", "parent", monkeypatch, edit, reached
    )
    ran, ran_program_read, _ = _helper_loader_edit_answer(
        tmp_path / "ran", "ran", monkeypatch, edit, reached
    )

    assert predicted == ran
    assert (program_read, ran_program_read) == (read, ran_read)
    assert left == (True, True, True, ["stale"], _LOOKUP_FRESH["pad.txt"])


def _helper_overlapping_spec(
    importer: Any,
    fullname: str,
    target: object = None,
    *,
    events: "tuple[threading.Event, threading.Event, threading.Event]",
) -> object:
    """A program's replacement of zipimport's `find_spec` for `rr_lookup` in two lookups that
    overlap on the threads `first` and `second`: on `first`, once the lookup on `second` runs, it
    drops `rr_lookup.py` from the table its finder reads and asks zipimport's own `find_spec`,
    then lets `second` ask zipimport's own and gives its answer only once `second` has one, so
    both answers are given while both lookups run."""
    second_inside, first_answered, second_answered = events
    where = threading.current_thread().name
    if fullname == "rr_lookup" and where == "first":
        assert second_inside.wait(10), "the second lookup never reached the program's finder"
        try:
            importer._get_files().pop("rr_lookup.py", None)
            answer = replacement_rows._OWN_FIND_SPEC(importer, fullname, target)
        finally:
            first_answered.set()
        assert second_answered.wait(10), "the second lookup never answered"
        return answer
    if fullname == "rr_lookup" and where == "second":
        second_inside.set()
        assert first_answered.wait(10), "the first lookup never answered"
        try:
            return replacement_rows._OWN_FIND_SPEC(importer, fullname, target)
        finally:
            second_answered.set()
    return replacement_rows._OWN_FIND_SPEC(importer, fullname, target)


def _helper_untouched_overlay(root: pathlib.Path, archive: pathlib.Path) -> restored_load.Overlay:
    """A parent's overlay, with no hooks installed, over writes that leave `archive` as it stands,
    its directory in no cache of zipimport's yet."""
    del archive
    return restored_load.Overlay(
        restored_records.RecordsBackend({}, path_walk),
        path_walk,
        restored_archive,
        importer=view_finder._held_finder,
        lookups=archive_scope,
    )


def _helper_cached_untouched_overlay(
    root: pathlib.Path, archive: pathlib.Path
) -> restored_load.Overlay:
    """`_helper_untouched_overlay`, where an import of the program's in Pivot's process already
    read `archive`'s directory into zipimport's cache."""
    zipimport.zipimporter(str(archive))
    return _helper_untouched_overlay(root, archive)


# Each parent overlay of lib.zip (`root`, `archive`): over a restore of it, and over writes that
# leave it as it stands, its directory in zipimport's cache or not
_PARENT_OVERLAYS = (
    pytest.param(_helper_parent_overlay, id="restored"),
    pytest.param(_helper_untouched_overlay, id="untouched"),
    pytest.param(_helper_cached_untouched_overlay, id="untouched-cached"),
)


@pytest.mark.parametrize("overlay_of", _PARENT_OVERLAYS)
def test_two_threads_parent_lookups_that_overlap_each_read_their_own_table(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    overlay_of: "Callable[[pathlib.Path, pathlib.Path], restored_load.Overlay]",
) -> None:
    """Two parent lookups through lib.zip run at once on two threads with one overlay, so one
    view of the run's writes: two stages' predictions, whether those writes restore lib.zip or
    leave it as it stands, its directory read into zipimport's cache in Pivot's process already
    or not. Once the second lookup runs, the program's `find_spec` on the first thread drops
    `rr_lookup.py` from the table its finder reads and asks again: the first lookup finds
    nothing, as the first stage's run, which dropped it, and the second, asked after that drop
    while the first lookup still runs, finds the module, as the second stage's run, which never
    dropped it."""
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    archive = tmp_path / "lib.zip"
    archive.write_bytes(replacement_rows._helper_stored(_LOOKUP_STANDING))
    overlay = overlay_of(tmp_path, archive)
    events = (threading.Event(), threading.Event(), threading.Event())
    monkeypatch.setattr(
        zipimport.zipimporter,
        "find_spec",
        functools.partialmethod(_helper_overlapping_spec, events=events),
    )
    found = dict[str, object]()
    threads = [
        threading.Thread(
            target=_helper_looking_up,
            args=(found, where, overlay, archive, "rr_lookup", ()),
            name=where,
            daemon=True,
        )
        for where in ("first", "second")
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)

    assert found == {"first": None, "second": str(archive / "rr_lookup.py")}


def _helper_dropping(loader: Any, fullname: str, *, stages: list[str]) -> None:
    """Program code that, in the first stage's lookup (`stages` holds one entry), drops
    `rr_lookup.py` from the table lib.zip's finder `loader` reads."""
    del fullname
    if stages == ["first"]:
        loader._get_files().pop("rr_lookup.py", None)


def _helper_rebinding(loader: Any, fullname: str, *, stages: list[str]) -> None:
    """Program code that, in the first stage's lookup (`stages` holds one entry), rebinds the
    `prefix` of lib.zip's finder `loader` to a directory the archive lacks, then its `archive`
    to a path where no archive stands, and leaves both."""
    del fullname
    if stages == ["first"]:
        loader.prefix = "elsewhere/"
        loader.archive = loader.archive + ".gone"


def _helper_view_stores(root: pathlib.Path, archive: pathlib.Path) -> lock.ForeseenStores:
    """A prediction's view of a restore that leaves `archive` holding `_LOOKUP_FRESH`, its
    object kept in `<root>/cache`."""
    data = replacement_rows._helper_stored(_LOOKUP_FRESH)
    key = restored_rows._helper_object(root / "cache", data)
    view = workspace.Foreseen.empty()
    view.restore(archive, restored_rows._helper_restored_link(root, key, len(data)))
    return lock.ForeseenStores(storage_cache.Published(root / "cache"), view)


def _helper_view_overlay(root: pathlib.Path, archive: pathlib.Path) -> restored_load.Overlay:
    """The parent's overlay through its view (`view_finder.overlay`) of `_helper_view_stores`."""
    return view_finder.overlay(_helper_view_stores(root, archive))


def _helper_no_fact(op: str, path: str, answer: object) -> None:
    """An observer of a lookup's facts that keeps none."""
    del op, path, answer


def _helper_observed_view_overlay(
    root: pathlib.Path, archive: pathlib.Path
) -> restored_load.Overlay:
    """`_helper_view_overlay` with an observer of each fact its lookups read, as a stage
    fingerprint's lookups are made (`view_finder._LookupFacts`)."""
    return view_finder.overlay(_helper_view_stores(root, archive), _helper_no_fact)


@pytest.mark.parametrize(
    "overlay_of",
    [
        pytest.param(_helper_parent_overlay, id="records"),
        pytest.param(_helper_view_overlay, id="view"),
        pytest.param(_helper_observed_view_overlay, id="observed-view"),
        pytest.param(_helper_untouched_overlay, id="untouched"),
        pytest.param(_helper_cached_untouched_overlay, id="untouched-cached"),
    ],
)
@pytest.mark.parametrize(
    ("reached", "first"),
    [
        pytest.param("find-spec", None, id="find-spec"),
        pytest.param("spec-from-loader", _ORIGIN, id="spec-from-loader"),
    ],
)
@pytest.mark.parametrize(
    "program",
    [
        pytest.param(_helper_dropping, id="drops-a-member"),
        pytest.param(_helper_rebinding, id="rebinds-prefix-then-archive"),
    ],
)
def test_a_programs_edit_during_one_stages_parent_lookup_is_not_seen_by_the_next_stages(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    reached: str,
    first: object,
    overlay_of: "Callable[[pathlib.Path, pathlib.Path], restored_load.Overlay]",
    program: "Callable[..., None]",
) -> None:
    """Two stages are predicted one after the other through one parent overlay, built over
    records of the run's writes or as the parent's view makes it (`view_finder.overlay`), with
    or without an observer of the lookup's facts, or over writes that leave lib.zip as it stands,
    its directory read into zipimport's cache in Pivot's process already or not, so one view of
    those writes. During the first stage's lookup through lib.zip, program code drops
    `rr_lookup.py` from the table its finder reads, or rebinds that finder's `prefix` and then
    its `archive` and leaves them: a replacement of zipimport's `find_spec` makes the change
    before zipimport's own looks the module up, so that lookup finds nothing, as its run does; a
    replacement of the import system's `spec_from_loader` makes it once zipimport found the
    module. The second stage's lookup, whose run never made that change, finds the module, as a
    fresh overlay does."""
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    archive = tmp_path / "lib.zip"
    archive.write_bytes(replacement_rows._helper_stored(_LOOKUP_STANDING))
    stages = list[str]()
    answers = list[object]()
    with _helper_program_code(monkeypatch, reached, functools.partial(program, stages=stages)):
        overlay = overlay_of(tmp_path, archive)
        for stage in ("first", "second"):
            stages.append(stage)
            found = _helper_outcome(lambda: _helper_kept_lookup(overlay, archive))
            answers.append(replacement_rows._helper_rooted(found, tmp_path))

    assert answers == [first, _ORIGIN]


# lib.zip in the rows below: `_LOOKUP_STANDING` and a module beside `rr_lookup` that program code
# edits
_WITH_EXTRA = {**_LOOKUP_STANDING, "rr_extra.py": b"EXTRA = 1\n"}
# Python's `ModuleSpec.__init__`, which zipimport's `find_spec` reaches through `spec_from_loader`
# with its finder as the spec's loader
_OWN_SPEC_INIT = cast("Callable[..., None]", vars(importlib.machinery.ModuleSpec)["__init__"])
# The `os` module through which the import system's bootstrap, and so zipimport, stats a path
_BOOTSTRAP_OS = vars(sys.modules["_frozen_importlib_external"])["_os"]


def _helper_looking_up(
    found: dict[str, object],
    where: str,
    overlay: restored_load.Overlay,
    archive: pathlib.Path,
    name: str,
    ended: "tuple[threading.Event, ...]",
) -> None:
    """Note in `found[where]` the origin of `name` as `overlay` looks it up in `archive`
    (`_helper_kept_lookup`), or the lookup's error, then set each event of `ended`."""
    try:
        found[where] = _helper_outcome(
            functools.partial(_helper_kept_lookup, overlay, archive, name)
        )
    finally:
        for event in ended:
            event.set()


def _helper_handing_init(
    spec: object,
    name: str,
    loader: object,
    *args: object,
    act: "Callable[[Any], None]",
    **keywords: object,
) -> None:
    """A program's `ModuleSpec.__init__`: Python's, then `act` on the table of a zipimport finder
    it is handed as the spec's loader."""
    _OWN_SPEC_INIT(spec, name, loader, *args, **keywords)
    if isinstance(loader, zipimport.zipimporter):
        act(cast("Any", loader)._get_files())


def _helper_handing_hook(entry: str, *, archive: str, act: "Callable[[Any], None]") -> object:
    """A program's path hook ahead of zipimport's: `act` on the directory zipimport's cache in
    Pivot's process holds for `archive`, where the entry asked is `archive` and the cache holds
    one, then a refusal of the entry."""
    held = cast("dict[str, object]", vars(zipimport)["_zip_directory_cache"]).get(archive)
    if entry == archive and held is not None:
        act(held)
    raise ImportError(entry)


def _helper_handing_through_spec_init(
    patch: pytest.MonkeyPatch, archive: pathlib.Path, act: "Callable[[Any], None]"
) -> None:
    """Program code calls `act` on the table of the finder a replaced `ModuleSpec.__init__` is
    handed in a lookup through `archive`."""
    del archive
    patch.setattr(
        importlib.machinery.ModuleSpec,
        "__init__",
        functools.partialmethod(_helper_handing_init, act=act),
    )


def _helper_handing_through_a_path_hook(
    patch: pytest.MonkeyPatch, archive: pathlib.Path, act: "Callable[[Any], None]"
) -> None:
    """Program code calls `act` on the directory zipimport's cache in Pivot's process holds for
    `archive`, from a path hook of its own ahead of zipimport's, the case of a finder that is
    not Python's own."""
    hook = functools.partial(_helper_handing_hook, archive=str(archive), act=act)
    patch.setattr(sys, "path_hooks", [hook, *sys.path_hooks])


# Where program code is handed lib.zip's directory inside a parent's lookup through it
_CARRIERS = (
    pytest.param(_helper_handing_through_spec_init, id="module-spec-init"),
    pytest.param(_helper_handing_through_a_path_hook, id="path-hook"),
)


def _helper_pausing_stat(
    path: object,
    *args: object,
    held: "Callable[..., object]",
    archive: str,
    events: "tuple[threading.Event, threading.Event]",
    **keywords: object,
) -> object:
    """A program's `os.stat` as the import system's bootstrap calls it: where zipimport's own
    finder, on the thread `second`, stats `archive`, it says the lookup got there and waits for
    the program's edit on the other thread, as a thread switch there would."""
    reached, edited = events
    if (
        threading.current_thread().name == "second"
        and path == archive
        and sys._getframe(2).f_globals is zipimport.__dict__
    ):
        reached.set()
        assert edited.wait(10), "the program's edit on the first thread never came"
    return held(path, *args, **keywords)


def _helper_dropping_on_first(
    directory: Any, *, events: "tuple[threading.Event, threading.Event, threading.Event]"
) -> None:
    """Program code that, on the thread `first`, once the lookup on `second` reached zipimport's
    own finder or ended (`reached`), drops `rr_extra.py` from `directory`, says so (`edited`),
    and returns only once that lookup answered (`answered`)."""
    reached, edited, answered = events
    if threading.current_thread().name != "first":
        return
    assert reached.wait(10), "the second lookup never reached zipimport's finder or ended"
    directory.pop("rr_extra.py", None)
    edited.set()
    assert answered.wait(10), "the second lookup never answered"


@pytest.mark.parametrize("carrier", _CARRIERS)
def test_a_programs_edit_on_another_thread_never_hides_a_module_from_a_parents_lookup(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    carrier: "Callable[[pytest.MonkeyPatch, pathlib.Path, Callable[[Any], None]], None]",
) -> None:
    """lib.zip, which the run's writes leave untouched and whose directory an import of the
    program's in Pivot's process already read into zipimport's cache, holds `rr_lookup` and
    `rr_extra`. Two parent lookups through it run at once on two threads with one overlay. Inside
    the first one's lookup of `rr_lookup`, program code drops `rr_extra.py` from lib.zip's
    directory where it is handed one: through the finder a replaced `ModuleSpec.__init__` is
    handed, or in zipimport's cache from a program path hook ahead of zipimport's. It does so
    only once the second one's lookup of `rr_extra` has reached zipimport's own finder, where a
    program's `os.stat` holds it as a thread switch would, or has ended. The second lookup finds
    `rr_extra`, as a new worker does."""
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    archive = tmp_path / "lib.zip"
    archive.write_bytes(replacement_rows._helper_stored(_WITH_EXTRA))
    overlay = _helper_cached_untouched_overlay(tmp_path, archive)
    reached, edited, answered = threading.Event(), threading.Event(), threading.Event()
    monkeypatch.setattr(
        _BOOTSTRAP_OS,
        "stat",
        functools.partial(
            _helper_pausing_stat,
            held=_BOOTSTRAP_OS.stat,
            archive=str(archive),
            events=(reached, edited),
        ),
    )
    carrier(
        monkeypatch,
        archive,
        functools.partial(_helper_dropping_on_first, events=(reached, edited, answered)),
    )
    found = dict[str, object]()
    threads = [
        threading.Thread(
            target=_helper_looking_up,
            args=(found, where, overlay, archive, name, (reached, answered)),
            name=where,
            daemon=True,
        )
        for where, name in (("first", "rr_lookup"), ("second", "rr_extra"))
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)

    assert found == {"first": str(archive / "rr_lookup.py"), "second": str(archive / "rr_extra.py")}


def _helper_rewriting_path(directory: Any, *, stages: list[str]) -> None:
    """Program code that, in the first stage's lookup (`stages` holds one entry), rewrites the
    path of `rr_extra.py`'s entry in `directory`, which zipimport gives as the module's origin."""
    if stages == ["first"]:
        entry = directory["rr_extra.py"]
        directory["rr_extra.py"] = ("/elsewhere/rr_extra.py", *entry[1:])


@pytest.mark.parametrize("carrier", _CARRIERS)
def test_a_path_one_stages_program_rewrites_in_an_archives_directory_is_no_later_origin(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    carrier: "Callable[[pytest.MonkeyPatch, pathlib.Path, Callable[[Any], None]], None]",
) -> None:
    """lib.zip, which the run's writes leave untouched and whose directory an import of the
    program's in Pivot's process already read into zipimport's cache, holds `rr_lookup` and
    `rr_extra`. Two stages are predicted one after the other through one parent overlay. During
    the first stage's lookup of `rr_lookup`, program code rewrites the path of `rr_extra.py`'s
    entry in lib.zip's directory where it is handed one: through the finder a replaced
    `ModuleSpec.__init__` is handed, or in zipimport's cache from a program path hook ahead of
    zipimport's. The second stage's lookup of `rr_extra` gives the origin a new worker gives, in
    lib.zip, not the rewritten path."""
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    archive = tmp_path / "lib.zip"
    archive.write_bytes(replacement_rows._helper_stored(_WITH_EXTRA))
    overlay = _helper_cached_untouched_overlay(tmp_path, archive)
    stages = list[str]()
    answers = list[object]()
    carrier(monkeypatch, archive, functools.partial(_helper_rewriting_path, stages=stages))
    for stage, name in (("first", "rr_lookup"), ("second", "rr_extra")):
        stages.append(stage)
        answers.append(
            _helper_outcome(functools.partial(_helper_kept_lookup, overlay, archive, name))
        )

    assert answers == [str(archive / "rr_lookup.py"), str(archive / "rr_extra.py")]


def _helper_keeping_init(
    spec: object,
    name: str,
    loader: object,
    *args: object,
    kept: list[Any],
    pending: "list[Callable[[], None]]",
    **keywords: object,
) -> None:
    """A program's `ModuleSpec.__init__`: Python's, then it keeps the zipimport finder it is
    first handed for `rr_lookup` (`kept`), and makes each change `pending` holds, once, as it
    makes a spec of `rr_plain`."""
    _OWN_SPEC_INIT(spec, name, loader, *args, **keywords)
    if name == "rr_lookup" and isinstance(loader, zipimport.zipimporter) and not kept:
        kept.append(loader)
    if name == "rr_plain":
        while pending:
            pending.pop()()


def _helper_dropping_through(kept: list[Any]) -> None:
    """Program code that drops `rr_extra.py` from the table of the finder it kept."""
    kept[0]._get_files().pop("rr_extra.py", None)


def _helper_editing_after_the_lookup(
    overlay: restored_load.Overlay,
    root: pathlib.Path,
    kept: list[Any],
    pending: "list[Callable[[], None]]",
) -> None:
    """The program drops `rr_extra.py` through the finder it kept, on its own thread, outside any
    lookup."""
    del overlay, root, pending
    _helper_dropping_through(kept)


def _helper_editing_in_a_directory_lookup(
    overlay: restored_load.Overlay,
    root: pathlib.Path,
    kept: list[Any],
    pending: "list[Callable[[], None]]",
) -> None:
    """The program drops `rr_extra.py` through the finder it kept, inside a later parent lookup
    of `rr_plain` through the plain directory `<root>/plain`, in which no archive's lookup
    runs."""
    pending.append(functools.partial(_helper_dropping_through, kept))
    with view_finder._zip_directories_kept():
        overlay.path_spec("rr_plain", [str(root / "plain")])


def _helper_untouched_view_overlay(
    root: pathlib.Path, archive: pathlib.Path
) -> restored_load.Overlay:
    """The parent's overlay through a prediction's view (`view_finder.overlay`) of writes that
    leave `archive` as it stands."""
    del archive
    return view_finder.overlay(
        lock.ForeseenStores(storage_cache.Published(root / "cache"), workspace.Foreseen.empty())
    )


@pytest.fixture(scope="module")
def new_worker_extra(tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    """The origin a new worker's import system gives `rr_extra` through `<directory>/lib.zip`,
    relative to that directory, where lib.zip holds `_WITH_EXTRA`, as it stands ("untouched"),
    and `_LOOKUP_FRESH`, as the restore leaves it ("restored"): one interpreter for each."""
    found = dict[str, object]()
    for writes, members in (("untouched", _WITH_EXTRA), ("restored", _LOOKUP_FRESH)):
        directory = tmp_path_factory.mktemp(writes)
        archive = directory / "lib.zip"
        archive.write_bytes(replacement_rows._helper_stored(members))
        answer = restored_rows._helper_new_worker_answers(archive, ("rr_extra",))["rr_extra"]
        origin = cast("list[object]", answer)[0] if isinstance(answer, list) else answer
        found[writes] = _helper_relative(origin, directory)
    return found


def _helper_relative(origin: object, root: pathlib.Path) -> object:
    """`origin` relative to `root`, or what a lookup gave where it is no path."""
    return str(pathlib.Path(origin).relative_to(root)) if isinstance(origin, str) else origin


@pytest.mark.parametrize(
    ("overlay_of", "writes"),
    [
        pytest.param(_helper_parent_overlay, "restored", id="restored-records"),
        pytest.param(_helper_view_overlay, "restored", id="restored-view"),
        pytest.param(_helper_untouched_overlay, "untouched", id="untouched-records"),
        pytest.param(_helper_untouched_view_overlay, "untouched", id="untouched-view"),
    ],
)
@pytest.mark.parametrize(
    "edit",
    [
        pytest.param(_helper_editing_after_the_lookup, id="after-the-lookup"),
        pytest.param(_helper_editing_in_a_directory_lookup, id="in-a-directory-lookup"),
    ],
)
def test_a_finder_the_program_keeps_from_one_stages_lookup_edits_no_later_stages_table(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    overlay_of: "Callable[[pathlib.Path, pathlib.Path], restored_load.Overlay]",
    writes: str,
    edit: "Callable[[restored_load.Overlay, pathlib.Path, list[Any], list[Callable[[], None]]], None]",
    new_worker_extra: dict[str, object],
) -> None:
    """lib.zip, which the run's writes restore or leave as it stands, holds `rr_lookup` and
    `rr_extra`. Two stages are predicted one after the other through one parent overlay, over
    records of those writes or through a prediction's view. In the first stage's lookup of
    `rr_lookup`, a replaced `ModuleSpec.__init__` keeps the finder it is handed; the program
    later drops `rr_extra.py` through that finder outside any lookup of lib.zip: on its own
    thread once the lookup ended, or inside a later parent lookup through a plain directory.
    The second stage's lookup of `rr_extra`, whose run never dropped it, gives the origin a new
    worker's import system gives for it through lib.zip as the run's writes leave it
    (`new_worker_extra`): outside a lookup the kept finder reads a table of its own, which no
    later lookup copies."""
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    archive = tmp_path / "lib.zip"
    archive.write_bytes(replacement_rows._helper_stored(_WITH_EXTRA))
    (tmp_path / "plain").mkdir()
    (tmp_path / "plain" / "rr_plain.py").write_text("X = 1\n")
    overlay = overlay_of(tmp_path, archive)
    kept = list[Any]()
    pending = list["Callable[[], None]"]()
    monkeypatch.setattr(
        importlib.machinery.ModuleSpec,
        "__init__",
        functools.partialmethod(_helper_keeping_init, kept=kept, pending=pending),
    )

    first = _helper_kept_lookup(overlay, archive)
    edit(overlay, tmp_path, kept, pending)
    second = _helper_kept_lookup(overlay, archive, "rr_extra")

    assert (first, [type(finder) for finder in kept], pending) == (
        str(archive / "rr_lookup.py"),
        [restored_archive.Loader],
        [],
    )
    assert _helper_relative(second, tmp_path) == new_worker_extra[writes]


def _helper_entry_reading_init(
    spec: object,
    name: str,
    loader: object,
    *args: object,
    entries: list[Any],
    reads: list[object],
    **keywords: object,
) -> None:
    """A program's `ModuleSpec.__init__`: Python's, then, handed a zipimport finder for
    `rr_lookup`, it keeps the entry of pad.txt that finder's `_get_files()` gives (`entries`) and
    reads pad.txt with zipimport's own member reader and that entry (`reads`)."""
    _OWN_SPEC_INIT(spec, name, loader, *args, **keywords)
    if name == "rr_lookup" and isinstance(loader, zipimport.zipimporter):
        finder = cast("Any", loader)
        entry = finder._get_files()["pad.txt"]
        entries.append(entry)
        reads.append(_helper_outcome(lambda: _OWN_MEMBER_READ(finder.archive, entry)))


def _helper_setting(entry: Any, name: str) -> None:
    """A program's set of the attribute `name` of a zipimport directory entry, to the member name
    of lib.zip's other module."""
    setattr(entry, name, "rr_lookup.py")


def _helper_deleting(entry: Any, name: str) -> None:
    """A program's deletion of the attribute `name` of a zipimport directory entry."""
    delattr(entry, name)


def _helper_edit_outcome(edit: "Callable[[Any], None]", entry: object) -> object:
    """None where `edit` of `entry` passes, else its error's type and message, with an
    `AttributeError`'s attribute name and whether it names `entry` itself as its object."""
    try:
        edit(entry)
    except AttributeError as error:
        return type(error).__name__, str(error), error.name, error.obj is entry
    except Exception as error:  # noqa: BLE001 - a wrong error is compared with the run's
        return type(error).__name__, str(error)
    return None


@pytest.mark.parametrize(
    "edit",
    [
        pytest.param(functools.partial(change, name=name), id=f"{verb}-{name}")
        for change, verb in ((_helper_setting, "set"), (_helper_deleting, "delete"))
        for name in ("archive", "member")
    ],
)
@pytest.mark.parametrize(
    "overlay_of",
    [
        pytest.param(_helper_parent_overlay, id="restored-records"),
        pytest.param(_helper_view_overlay, id="restored-view"),
        pytest.param(_helper_untouched_overlay, id="untouched-records"),
        pytest.param(_helper_untouched_view_overlay, id="untouched-view"),
    ],
)
def test_an_entry_one_stages_finder_gives_refuses_the_programs_edit_as_the_runs_does(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    overlay_of: "Callable[[pathlib.Path, pathlib.Path], restored_load.Overlay]",
    edit: "Callable[[Any], None]",
) -> None:
    """lib.zip, which the run's writes restore or leave as it stands, is looked up in two stages
    one after the other through one parent overlay, over records of those writes or through a
    prediction's view. In each lookup, a replaced `ModuleSpec.__init__` takes pad.txt's entry
    from the finder it is handed and reads pad.txt with zipimport's own member reader and that
    entry: the disk's pad.txt, as a start before the run reads it (the accepted file-read case).
    Between the stages the program sets or deletes the `archive` or the `member` of the entry it
    took in the first; that raises what the same edit of the run's entry, a plain tuple of
    zipimport's own directory reader, raises, the entry itself named as the error's object, so the
    second stage's read gives the first one's, never the restored table's offsets in the disk's
    bytes or the disk's rr_lookup.py."""
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    archive = tmp_path / "lib.zip"
    archive.write_bytes(replacement_rows._helper_stored(_LOOKUP_STANDING))
    overlay = overlay_of(tmp_path, archive)
    entries = list[Any]()
    reads = list[object]()
    monkeypatch.setattr(
        importlib.machinery.ModuleSpec,
        "__init__",
        functools.partialmethod(_helper_entry_reading_init, entries=entries, reads=reads),
    )

    _helper_kept_lookup(overlay, archive)
    edited = _helper_edit_outcome(edit, entries[0])
    _helper_kept_lookup(overlay, archive)
    ran_entry = cast("dict[str, object]", _OWN_READ_DIRECTORY(str(archive)))["pad.txt"]
    ran = _helper_edit_outcome(edit, ran_entry)

    assert (edited, reads) == (ran, [_LOOKUP_STANDING["pad.txt"], _LOOKUP_STANDING["pad.txt"]])


def _helper_placing_spec(
    importer: Any,
    fullname: str,
    target: object = None,
    *,
    holder: types.ModuleType,
    name: str,
    placed: object,
) -> object:
    """A program's replacement of zipimport's `find_spec` that puts `placed` in place of
    `holder`'s `name`, then asks zipimport's own `find_spec`."""
    setattr(holder, name, placed)
    return replacement_rows._OWN_FIND_SPEC(importer, fullname, target)


def _helper_programs_importer(path_item: object) -> None:
    """A program's own `pkgutil.get_importer`, which gives no importer."""
    del path_item


def _helper_programs_extend_path(path: object, name: str) -> object:
    """A program's own `pkgutil.extend_path`, which extends no path."""
    del name
    return path


@pytest.mark.parametrize(
    ("holder", "name", "placed"),
    [
        pytest.param(
            zipimport, "_zip_directory_cache", dict[str, object](), id="zipimports-directory-cache"
        ),
        pytest.param(pkgutil, "get_importer", _helper_programs_importer, id="pkgutils-importer"),
        pytest.param(
            pkgutil, "extend_path", _helper_programs_extend_path, id="pkgutils-path-extension"
        ),
    ],
)
def test_what_the_program_puts_in_place_during_a_parent_lookup_stands_after_it(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    holder: types.ModuleType,
    name: str,
    placed: object,
) -> None:
    """A parent's lookup through lib.zip, whose restore adds `rr_extra` and lengthens the other
    members, runs the program's `find_spec`, which puts an object of its own in place of
    zipimport's directory cache, `pkgutil.get_importer` or `pkgutil.extend_path`. The lookup finds
    the restored module, and once it ends the program's object stands, as it does once the run's
    lookup ends: beyond removing each key it added to zipimport's cache, the lookup undoes
    nothing the program's code did inside it (the case of a finder that is not Python's own)."""
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    # Set to what stands, so the test's end puts that back whatever the program put there.
    monkeypatch.setattr(holder, name, vars(holder)[name])
    archive = tmp_path / "lib.zip"
    archive.write_bytes(replacement_rows._helper_stored(_LOOKUP_STANDING))
    overlay = _helper_parent_overlay(tmp_path, archive)
    monkeypatch.setattr(
        zipimport.zipimporter,
        "find_spec",
        functools.partialmethod(_helper_placing_spec, holder=holder, name=name, placed=placed),
    )

    found = _helper_kept_lookup(overlay, archive)

    assert found == str(archive / "rr_lookup.py")
    assert vars(holder)[name] is placed


def _helper_held_spec(
    importer: Any,
    fullname: str,
    target: object = None,
    *,
    events: "tuple[threading.Event, threading.Event]",
) -> object:
    """A program's replacement of zipimport's `find_spec` that sets the first of `events`, waits
    for the second, then asks zipimport's own `find_spec`."""
    inside, leave = events
    inside.set()
    assert leave.wait(10), "the other thread never read zipimport"
    return replacement_rows._OWN_FIND_SPEC(importer, fullname, target)


def test_another_thread_reads_zipimports_cache_as_it_stands_while_a_parent_lookup_runs_program_code(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """While a parent's lookup through lib.zip is held inside the program's `find_spec`, another
    thread of Pivot's process reads zipimport's directory cache: the same dict that stood before
    the lookup."""
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    archive = tmp_path / "lib.zip"
    archive.write_bytes(replacement_rows._helper_stored(_LOOKUP_STANDING))
    overlay = _helper_parent_overlay(tmp_path, archive)
    cache = _helper_directory_cache()
    inside, leave = threading.Event(), threading.Event()
    seen = list[tuple[bool, bool]]()

    def other() -> None:
        try:
            if inside.wait(10):
                held = _helper_directory_cache()
                seen.append((held is cache, type(held) is dict))
        finally:
            leave.set()

    monkeypatch.setattr(
        zipimport.zipimporter,
        "find_spec",
        functools.partialmethod(_helper_held_spec, events=(inside, leave)),
    )
    thread = threading.Thread(target=other, daemon=True)
    thread.start()
    found = overlay.path_spec("rr_lookup", [str(archive)])
    thread.join(10)

    assert seen == [(True, True)]
    assert found is not None
    assert found.origin == str(archive / "rr_lookup.py")


class _HoldingBackend(restored_records.RecordsBackend):
    """A child's records backend whose archive reads, once the archive's directory was read, hold
    at the first member read: they set `inside` and wait for `leave`."""

    def __init__(
        self, records: dict[str, str], inside: threading.Event, leave: threading.Event
    ) -> None:
        super().__init__(records, path_walk)
        self._inside: threading.Event = inside
        self._leave: threading.Event = leave

    @override
    def archive(
        self,
        path: str,
        table: "Callable[[restored_archive.Read, int], restored_archive.Members | None]",
    ) -> "tuple[object, restored_archive.Read, int, Callable[[], restored_archive.Members | None]]":
        answer, read, size, directory = super().archive(path, table)
        armed = list[bool]()

        def held_directory() -> "restored_archive.Members | None":
            members = directory()
            armed.append(True)
            return members

        def held_read(offset: int, size: int) -> bytes:
            if armed and not self._inside.is_set():
                self._inside.set()
                assert self._leave.wait(10), "the other thread never read zipimport"
            return read(offset, size)

        return answer, held_read, size, held_directory


def test_a_parent_lookup_that_runs_no_program_code_changes_nothing_another_thread_sees(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """While a parent's lookup through lib.zip, in which no code of the program's runs, is held at
    its first read of the restored archive's members, another thread of Pivot's process sees
    zipimport's directory cache, zipimport's module and `pkgutil` exactly as they stood."""
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    archive = tmp_path / "lib.zip"
    archive.write_bytes(replacement_rows._helper_stored(_LOOKUP_STANDING))
    inside, leave = threading.Event(), threading.Event()
    overlay = restored_load.Overlay(
        _HoldingBackend({str(archive): _helper_record(tmp_path, _LOOKUP_FRESH)}, inside, leave),
        path_walk,
        restored_archive,
        importer=view_finder._held_finder,
        lookups=archive_scope,
    )
    cache = _helper_directory_cache()
    seen = list[tuple[bool, bool]]()

    def other() -> None:
        try:
            if inside.wait(10):
                seen.append((_helper_directory_cache() is cache, _helper_untouched_modules()))
        finally:
            leave.set()

    thread = threading.Thread(target=other, daemon=True)
    thread.start()
    found = overlay.path_spec("rr_lookup", [str(archive)])
    thread.join(10)

    assert seen == [(True, True)]
    assert found is not None
    assert found.origin == str(archive / "rr_lookup.py")


def test_pkgutil_caches_the_importer_it_gives_for_an_archive_the_run_creates_as_the_run_does(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In a child whose overlay is installed, `pkgutil.get_importer` of lib.zip, which the run's
    writes restore where no archive stood and which `sys.path_importer_cache` holds nothing for,
    leaves there a zipimport finder of the archive, as the run's does."""
    archive = tmp_path / "lib.zip"
    fresh = {"rr/__init__.py": b"", "rr_added.py": b""}
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    overlay = _helper_records_overlay({str(archive): _helper_record(tmp_path, fresh)})
    overlay.install(importlib.machinery.PathFinder)
    try:
        pkgutil.get_importer(str(archive))
    finally:
        overlay.close()
    predicted = sys.path_importer_cache.pop(str(archive), None)
    _helper_directory_cache().pop(str(archive), None)
    archive.write_bytes(replacement_rows._helper_stored(fresh))
    pkgutil.get_importer(str(archive))
    ran = sys.path_importer_cache.get(str(archive))

    assert isinstance(ran, zipimport.zipimporter)
    assert isinstance(predicted, zipimport.zipimporter), "the run caches its archive's finder"


def _helper_first_fact(
    facts: dict[tuple[str, str], object], op: str, path: str, answer: object
) -> None:
    """Keep the first answer a lookup records for the fact `op` of `path` in `facts`."""
    facts.setdefault((op, path), answer)


def test_pkgutils_importer_of_an_untouched_archive_is_noted_and_its_bytes_recorded(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In a child whose overlay is installed, `pkgutil.get_importer` of lib.zip, which the run's
    writes leave as it stands and for which zipimport's own finder is held, gives that finder as
    it is, and the lookup notes that it gives a finder as it is and records the answer of the
    archive's bytes, as a lookup through that entry does."""
    archive = tmp_path / "lib.zip"
    archive.write_bytes(replacement_rows._helper_stored({"rr_kept.py": b""}))
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    native = zipimport.zipimporter(str(archive))
    sys.path_importer_cache[str(archive)] = native
    asked = list[tuple[str, object]]()
    facts = dict[tuple[str, str], object]()
    overlay = restored_load.Overlay(
        restored_records.RecordsBackend({}, path_walk),
        path_walk,
        restored_archive,
        observe=functools.partial(_helper_first_fact, facts),
        asked=lambda consult, held, _name, _search: asked.append((consult, held)),
    )
    overlay.install(importlib.machinery.PathFinder)
    try:
        importer = pkgutil.get_importer(str(archive))
    finally:
        overlay.close()

    assert importer is native
    assert ("zipimporter", native) in asked
    assert ("bytes", str(archive)) in facts


# The modules whose code a parent's archive lookup runs before the program's own code
_LOOKUP_MODULES = frozenset(
    {"pivot.restored_archive", "pivot.restored_load", "pivot.archive_scope"}
)


def _helper_marking_spec(
    importer: Any, fullname: str, target: object = None, *, reached: list[bool]
) -> object:
    """A program's replacement of zipimport's `find_spec` that marks that it runs, then asks
    zipimport's own `find_spec`."""
    reached.append(True)
    return replacement_rows._OWN_FIND_SPEC(importer, fullname, target)


def _helper_interrupting(after: int, reached: list[bool]) -> "TraceFunction":
    """A trace function that raises `KeyboardInterrupt`, as a Ctrl-C does, at the line event after
    `after` others, counted in the code of `_LOOKUP_MODULES` until the program's code runs
    (`reached`)."""
    seen = [0]

    def local(frame: types.FrameType, event: str, _arg: object) -> "TraceFunction":
        if event == "line" and not reached:
            seen[0] += 1
            if seen[0] == after + 1:
                raise KeyboardInterrupt
        return local

    def tracer(frame: types.FrameType, _event: str, _arg: object) -> "TraceFunction | None":
        return local if frame.f_globals.get("__name__") in _LOOKUP_MODULES else None

    return tracer


def test_an_interrupt_anywhere_before_a_parent_lookup_runs_program_code_leaves_nothing_installed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A parent's lookup through lib.zip runs the program's `find_spec`. A Ctrl-C landing at any
    line of Pivot's lookup before that leaves zipimport's directory cache, zipimport's module,
    `pkgutil` and the import system's loading function as they stood, and no lookup running on
    the thread."""
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    archive = tmp_path / "lib.zip"
    archive.write_bytes(replacement_rows._helper_stored(_LOOKUP_STANDING))
    reached = list[bool]()
    monkeypatch.setattr(
        zipimport.zipimporter,
        "find_spec",
        functools.partialmethod(_helper_marking_spec, reached=reached),
    )
    cache = _helper_directory_cache()
    loading = vars(_BOOTSTRAP)["_find_and_load_unlocked"]
    left = list[tuple[int, tuple[bool, ...]]]()
    after = 0
    while True:
        reached.clear()
        overlay = _helper_parent_overlay(tmp_path, archive)
        previous = sys.gettrace()
        sys.settrace(_helper_interrupting(after, reached))
        try:
            overlay.path_spec("rr_lookup", [str(archive)])
            interrupted = False
        except KeyboardInterrupt:
            interrupted = True
        finally:
            sys.settrace(previous)
        state = (
            _helper_directory_cache() is cache,
            _helper_untouched_modules(),
            vars(_BOOTSTRAP)["_find_and_load_unlocked"] is loading,
            getattr(restored_archive.LOOKUP, "cache", None) is None,
        )
        if not all(state):
            left.append((after, state))
        if not interrupted:
            break
        after += 1

    assert after > 0
    assert left == []


def test_a_scope_an_interrupt_leaves_on_the_thread_gives_way_to_the_next_parent_lookup(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Ctrl-C landing in a parent lookup's `finally`, before the lookup ends, leaves its
    directory cache on the thread, here holding a table of lib.zip that lacks `rr_lookup.py`.
    The next parent lookup through lib.zip on that thread reads and fills a cache of its own:
    it finds the restored module, the cache left behind holds what it held, and once the lookup
    ends no lookup runs on the thread."""
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    archive = tmp_path / "lib.zip"
    archive.write_bytes(replacement_rows._helper_stored(_LOOKUP_STANDING))
    overlay = _helper_parent_overlay(tmp_path, archive)
    archive_scope.enter()
    left: dict[str, object] = restored_archive.LOOKUP.cache
    table = dict[str, object]()
    left[str(archive)] = table

    found = _helper_kept_lookup(overlay, archive)

    assert found == str(archive / "rr_lookup.py")
    assert list(left) == [str(archive)] and left[str(archive)] is table, (
        "the next lookup read and filled the cache left behind"
    )
    assert getattr(restored_archive.LOOKUP, "cache", None) is None
