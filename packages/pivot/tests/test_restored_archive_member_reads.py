"""zipimport's member reader and program code that reads an archive itself, beside the run's
zipimport: a child serves zipimport's own member reader from the archive the run's writes
restore, and code of the program's on the data path reads the archive as the disk stood before
those writes, its table and bytes alike (the accepted file-read case)."""

import importlib.machinery
import importlib.util
import inspect
import io
import operator
import pathlib
import sys
import types
import zipimport
from typing import TYPE_CHECKING, Any, cast

import pytest
import xxhash

from pivot import path_walk, restored_archive, restored_load, restored_records, view_finder
from tests import test_restored_archive_replacements as replacement_rows

if TYPE_CHECKING:
    from collections.abc import Callable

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
    loader = restored_archive.Loader(read, len(data), members, archive, "")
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


# A package that reads its data.txt, stored before its code, through its loader's `get_data` and
# through its resource reader
_READ_TWICE_INIT = b"""\
import importlib.resources

DATA = __loader__.get_data(__file__.rpartition("/")[0] + "/data.txt")
RESOURCE = importlib.resources.files(__name__).joinpath("data.txt").read_bytes()
"""

# `rr_one` as an earlier stage's restore leaves it, with a data.txt longer than one that stood
_RESTORED = {"rr_one/data.txt": b"fresh, and longer", "rr_one/__init__.py": _READ_TWICE_INIT}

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


def _helper_child_answer(
    root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    members: dict[str, bytes],
    name: str,
    reads: tuple[str, ...],
    *,
    standing: dict[str, bytes] | None,
    outside: dict[str, bytes] | None,
) -> tuple[object, list[str]]:
    """`name` imported while a child's overlay is installed, as `_helper_answer` gives a
    prediction's import."""
    return replacement_rows._helper_answer(
        root, "restored", monkeypatch, members, name, reads, standing=standing, outside=outside
    )


def _helper_own_process_answer(
    root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    members: dict[str, bytes],
    name: str,
    reads: tuple[str, ...],
    *,
    standing: dict[str, bytes] | None,
    outside: dict[str, bytes] | None,
) -> tuple[object, list[str]]:
    """`name` looked up in Pivot's own process as the parent's lookup asks for it, then run
    there, with no overlay installed: an overlay over the run's earlier writes, which restore
    `root`/lib.zip holding `members`, asked for `name` in lib.zip with the finders this process
    holds (`view_finder`), where lib.zip holding `standing` stands on the disk, or none, with the
    files `outside` beside it on the search path after it. As `_helper_answer` gives an answer:
    an error the lookup or the module raises is the answer, a lookup that finds nothing the
    import system's error."""
    root.mkdir()
    archive = root / "lib.zip"
    if standing is not None:
        archive.write_bytes(replacement_rows._helper_stored(standing))
    for file, body in (outside or {}).items():
        (root / file).write_bytes(body)
    if outside:
        monkeypatch.syspath_prepend(str(root))
    data = replacement_rows._helper_stored(members)
    held = root / "objects" / xxhash.xxh64(data).hexdigest()
    held.parent.mkdir()
    held.write_bytes(data)
    record = restored_records.record(0o100444, restored_records.file_payload(held.name, str(held)))
    overlay = restored_load.Overlay(
        restored_records.RecordsBackend({str(archive): record}, path_walk),
        path_walk,
        restored_archive,
        importer=view_finder._held_finder,
    )
    try:
        found = overlay.path_spec(name, [str(archive)])
        if found is None or found.loader is None:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        module = importlib.util.module_from_spec(found)
        sys.modules[name] = module
        found.loader.exec_module(module)
        answer: object = tuple(vars(module)[key] for key in reads)
    except Exception as error:  # noqa: BLE001 - the error is the answer compared
        answer = (type(error).__name__, str(error))
    finally:
        for key in [key for key in sys.modules if key.startswith("rr_")]:
            del sys.modules[key]
    return replacement_rows._helper_rooted(answer, root), []


# Where a prediction runs: in a child, whose overlay serves zipimport's member reader, or in
# Pivot's own process, which serves none
_PROCESSES = {"child": _helper_child_answer, "pivots-own-process": _helper_own_process_answer}


def _helper_pre_run_answers(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    members: dict[str, bytes],
    standing: dict[str, bytes] | None,
    name: str,
    reads: tuple[str, ...],
    *,
    predicted: "Callable[..., tuple[object, list[str]]]" = _helper_child_answer,
    outside: dict[str, bytes] | None = None,
    reset: "Callable[[], None]" = lambda: None,
) -> dict[str, tuple[object, list[str]]]:
    """`name` imported from lib.zip, with the files `outside` beside it: by a prediction from the
    archive the run's writes restore holding `members`, over lib.zip holding `standing` where it
    stood, as `predicted` gives it (`restored`); by the run (`ran`); and by a start before the
    run where anything stood (`before`). `reset` runs before each import."""
    reset()
    answers = {
        "restored": predicted(
            tmp_path / "restored",
            monkeypatch,
            members,
            name,
            reads,
            standing=standing,
            outside=outside,
        )
    }
    for form, held in (("ran", members), ("before", standing)):
        if held is not None:
            reset()
            answers[form] = replacement_rows._helper_answer(
                tmp_path / form, "disk", monkeypatch, held, name, reads, outside=outside
            )
    return answers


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
@pytest.mark.parametrize("process", sorted(_PROCESSES))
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
    standing = _helper_stood(_RESTORED, "rr_one/data.txt", b"stale", stood)

    answers = _helper_pre_run_answers(
        tmp_path,
        monkeypatch,
        _RESTORED,
        standing,
        "rr_one",
        ("DATA", "RESOURCE"),
        predicted=_PROCESSES[process],
    )

    _helper_assert_pre_run(answers, stood, _NOT_FOUND)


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
    answers = _helper_pre_run_answers(
        tmp_path,
        monkeypatch,
        _RESTORED,
        _helper_stood(_RESTORED, "rr_one/data.txt", b"stale", stood),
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
    process, which serves none, zipimport's own reader reads the disk as it stood before the run,
    with zipimport's own errors: the stale bytes, no member where none stood, and where no
    lib.zip stood the error of opening it."""
    restored = {"rr_one/data.txt": b"fresh, and longer", "rr_one/__init__.py": _HELD_READER_INIT}
    standing = _helper_stood(restored, "rr_one/data.txt", b"stale", stood)
    found = dict[str, dict[str, tuple[object, list[str]]]]()
    for process, predicted in _PROCESSES.items():
        (tmp_path / process).mkdir()
        found[process] = _helper_pre_run_answers(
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

    answers = _helper_pre_run_answers(
        tmp_path,
        monkeypatch,
        members,
        _helper_stood(members, member, shorter, stood),
        "rr_late",
        reads,
        reset=reset,
    )

    _helper_assert_pre_run(answers, stood, ("ZipImportError", f"can't find module {missing!r}"))
