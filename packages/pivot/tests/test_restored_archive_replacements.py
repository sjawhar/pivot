"""A program's replacement of zipimport's functions or of its loader's methods, run beside the
run's zipimport: each import from an archive the run's writes restore gives, in a prediction, the
run's answer, except that a program's own reader of the archive reads it as the disk stands
before those writes (the accepted file-read case)."""

import importlib.machinery
import importlib.util
import inspect
import io
import operator
import pathlib
import sys
import types
import zipfile
import zipimport
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import pytest
import xxhash

from pivot import path_walk, restored_archive, restored_load, restored_records
from tests import test_restored_archive as archive_rows

if TYPE_CHECKING:
    from collections.abc import Callable

_OWN_LOAD_MODULE = cast("Callable[[object, str], Any]", vars(zipimport.zipimporter)["load_module"])
_OWN_GET_DATA = cast("Callable[[object, str], bytes]", vars(zipimport.zipimporter)["get_data"])
_OWN_MEMBER_READ = cast("Callable[[str, object], bytes]", vars(zipimport)["_get_data"])
_OWN_READ_DIRECTORY = cast("Callable[[str], object]", vars(zipimport)["_read_directory"])
_OWN_INIT = cast("Callable[[object, str], None]", vars(zipimport.zipimporter)["__init__"])
_OWN_GET_FILES = cast("Callable[[object], object]", vars(zipimport.zipimporter)["_get_files"])
_OWN_RESOURCE_READER = cast(
    "Callable[[object, str], object]", vars(zipimport.zipimporter)["get_resource_reader"]
)
_OWN_MODULE_CODE = cast("Callable[[object, str], Any]", vars(zipimport)["_get_module_code"])
_OWN_MODULE_PATH = cast("Callable[[object, str], str]", vars(zipimport)["_get_module_path"])
_OWN_SEARCH_ORDER = cast("tuple[object, ...]", vars(zipimport)["_zip_searchorder"])

# A package that loads another module of its archive through its loader's deprecated
# `load_module`, with that call's warning silenced.
_SHAPED_INIT = b"""\
import warnings

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    LOADED = __spec__.loader.load_module("rr_shape_loaded").VALUE
"""
_SHAPE = {"rr_shape/__init__.py": _SHAPED_INIT, "rr_shape_loaded.py": b"VALUE = 'loaded'\n"}

# The same, naming the loader of the module that load gives
_LOADER_INIT = b"""\
import warnings

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    LOADER = repr(__spec__.loader.load_module("rr_made_loaded").__loader__)
"""

# A module held as source and as bytecode checked against that source, and another module
_JUDGED = {
    "rr_judged.py": archive_rows._SOURCE,
    "rr_judged.pyc": archive_rows._helper_pyc(archive_rows._BYTECODE_SOURCE),
    "rr_other.py": b"VALUE = 'other'\n",
}

# A package that reads its resource data.txt through its loader's `get_data`
_DATA = {
    "rr_data/__init__.py": b"DATA = __loader__.get_data(__file__.rpartition('/')[0] + '/data.txt')\n",
    "rr_data/data.txt": b"stored",
}

# A package that reads its resource data.txt through zipimport's own member reader, as its loader's
# file table holds it
_READING = {
    "rr_reading/__init__.py": (
        b"import zipimport\n"
        b"ENTRY = __loader__._get_files()['rr_reading/data.txt']\n"
        b"DATA = zipimport._get_data(__loader__.archive, ENTRY)\n"
    ),
    "rr_reading/data.txt": b"stored",
}

# A package whose code, held apart from the archive, loads a module also held apart through its
# loader's deprecated `load_module`; that module reads the package's resource data.txt through
# `pkgutil` and tests its loader for zipimport's.
_APART_INIT = b"""\
import warnings

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    LOADED = __spec__.loader.load_module("rr_apart_loaded")
IS_ZIP = LOADED.IS_ZIP
DATA = LOADED.DATA
"""
_APART_LOADED = b"""\
import pkgutil
import zipimport

IS_ZIP = isinstance(__loader__, zipimport.zipimporter)
DATA = pkgutil.get_data("rr_apart", "data.txt")
"""
_APART = {"rr_apart/__init__.py": b"", "rr_apart/data.txt": b"stored", "rr_apart_loaded.py": b""}
_HELD_APART = {
    "rr_apart": ("rr_apart/__init__.py", True, _APART_INIT),
    "rr_apart_loaded": ("rr_apart_loaded.py", False, _APART_LOADED),
}


def _helper_load_asking_for_files(importer: object, fullname: str) -> object:
    """A program's own `zipimporter.load_module`, which looks the module up in a table other than
    `_get_files` and refuses the load where its loader keeps none."""
    try:
        operator.attrgetter("_files")(importer)
    except AttributeError:
        raise zipimport.ZipImportError(f"no table for {fullname!r}", name=fullname) from None
    raise AssertionError("zipimport's loaders keep no '_files'")


def _helper_load_refused_without_the_table(importer: object, fullname: str) -> object:
    """A program's own `zipimporter.load_module`, which refuses every load without looking the
    module up in its loader's file table."""
    del importer
    raise zipimport.ZipImportError(f"no {fullname!r} here", name=fullname)


def _helper_load_handing_on(importer: object, fullname: str) -> object:
    """A program's own `zipimporter.load_module`, which hands each load to zipimport's."""
    return _OWN_LOAD_MODULE(importer, fullname)


def _helper_load_making_its_own_module(importer: object, fullname: str) -> object:
    """A program's own `zipimporter.load_module`, which makes the module itself, its loader one
    of its own naming."""
    del importer
    module = types.ModuleType(fullname)
    vars(module)["__loader__"] = "the program's"
    sys.modules[fullname] = module
    return module


def _helper_lookup_handing_on(importer: object, fullname: str) -> object:
    """A program's own `zipimport._get_module_code`, which hands each lookup to zipimport's."""
    return _OWN_MODULE_CODE(importer, fullname)


def _helper_lookup_finding_shape_loaded_elsewhere(importer: object, fullname: str) -> object:
    """A program's own `zipimport._get_module_code`, which finds `rr_shape_loaded`'s code outside
    the archive and hands each other lookup to zipimport's."""
    if fullname != "rr_shape_loaded":
        return _OWN_MODULE_CODE(importer, fullname)
    return compile("VALUE = 'elsewhere'\n", "<elsewhere>", "exec"), False, "<elsewhere>"


def _helper_lookup_finding_broken_elsewhere(importer: object, fullname: str) -> object:
    """A program's own `zipimport._get_module_code`, which finds `rr_broken`'s code outside the
    archive and hands each other lookup to zipimport's."""
    if fullname != "rr_broken":
        return _OWN_MODULE_CODE(importer, fullname)
    return compile("VALUE = 'elsewhere'\n", "<elsewhere>", "exec"), False, "<elsewhere>"


def _helper_lookup_held_apart(importer: Any, fullname: str) -> object:
    """A program's own `zipimport._get_module_code`, which compiles each module from code held
    apart from the archive (`_HELD_APART`), naming its file under the archive."""
    relpath, package, source = _HELD_APART[fullname]
    path = f"{importer.archive}/{relpath}"
    return compile(source, path, "exec"), package, path


def _helper_module_code_falling_back(importer: object, fullname: str) -> object:
    """A program's own `zipimport._get_module_code`, which hands each lookup to zipimport's and
    gives code of its own where zipimport's finds nothing."""
    try:
        return _OWN_MODULE_CODE(importer, fullname)
    except zipimport.ZipImportError:
        return compile("VALUE = 'fallback'\n", "<fallback>", "exec"), False, "<fallback>"


def _helper_lookup_renaming(importer: object, fullname: str) -> object:
    """A program's own `zipimport._get_module_code`, which renames the file zipimport's finds."""
    code, package, path = _OWN_MODULE_CODE(importer, fullname)
    return code, package, f"{path}-renamed"


def _helper_lookup_refusing(importer: object, fullname: str) -> object:
    """A program's own `zipimport._get_module_code`, which refuses what zipimport's finds."""
    _OWN_MODULE_CODE(importer, fullname)
    raise zipimport.ZipImportError(f"refused {fullname!r}", name=fullname)


def _helper_lookup_dropping_the_code(importer: object, fullname: str) -> object:
    """A program's own `zipimport._get_module_code`, which gives no code for what zipimport's
    finds."""
    _code, package, path = _OWN_MODULE_CODE(importer, fullname)
    return None, package, path


def _helper_lookup_without_code(importer: object, fullname: str) -> object:
    """A program's own `zipimport._get_module_code`, which gives no code for any module."""
    del importer, fullname
    return None, False, "<no code>"


def _helper_lookup_indexing_the_table(importer: Any, fullname: str) -> object:
    """A program's own `zipimport._get_module_code`, which compiles a module's source from the
    entry its loader's file table holds for it."""
    entry = importer._get_files()[importer.prefix + fullname.rpartition(".")[2] + ".py"]
    return compile(importer.get_data(entry[0]), entry[0], "exec"), False, entry[0]


def _helper_module_path_handing_on(importer: object, fullname: str) -> str:
    """A program's own `zipimport._get_module_path`, which hands each path to zipimport's."""
    return _OWN_MODULE_PATH(importer, fullname)


def _helper_module_path_to_another_member(importer: Any, fullname: str) -> str:
    """A program's own `zipimport._get_module_path`, which looks every module up at `rr_other`."""
    del fullname
    return cast("str", importer.prefix) + "rr_other"


def _helper_module_path_asking_for_files(importer: object, fullname: str) -> str:
    """A program's own `zipimport._get_module_path`, which asks its loader for a table other than
    `_get_files` for `rr_shape_loaded`, refusing it where the loader keeps none, and hands each
    other path to zipimport's."""
    if fullname != "rr_shape_loaded":
        return _OWN_MODULE_PATH(importer, fullname)
    try:
        operator.attrgetter("_files")(importer)
    except AttributeError:
        raise zipimport.ZipImportError(f"no table for {fullname!r}", name=fullname) from None
    raise AssertionError("zipimport's loaders keep no '_files'")


def _helper_module_info_finding_nothing(importer: object, fullname: str) -> None:
    """A program's own `zipimport._get_module_info`, which finds no module."""
    del importer, fullname


def _helper_get_data_of_its_own(loader: object, pathname: str) -> bytes:
    """A program's own `zipimporter.get_data`, which gives the same bytes for every path."""
    del loader, pathname
    return b"replaced"


def _helper_get_data_handing_on(loader: object, pathname: str) -> bytes:
    """A program's own `zipimporter.get_data`, which hands each read to zipimport's."""
    return _OWN_GET_DATA(loader, pathname)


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


class _Case(NamedTuple):
    """An import of `name` from an archive holding `members`, with zipimport's `target` (a name
    of zipimport, or `zipimporter.<method>`) set to `replacement`; the module's values `reads`
    give its answer, and `ran` the run's."""

    members: dict[str, bytes]
    name: str
    reads: tuple[str, ...]
    ran: tuple[object, ...]
    target: str | None = None
    replacement: object = None


_NO_CODE = ("ImportError", "cannot load module 'rr_judged' when get_code() returns None")

_CASES = {
    "load-module-as-zipimport-has-it": _Case(_SHAPE, "rr_shape", ("LOADED",), ("loaded",)),
    "load-module-asking-for-another-table": _Case(
        _SHAPE,
        "rr_shape",
        ("LOADED",),
        ("ZipImportError", "no table for 'rr_shape_loaded'"),
        "zipimporter.load_module",
        _helper_load_asking_for_files,
    ),
    "load-module-refusing-without-the-table": _Case(
        _SHAPE,
        "rr_shape",
        ("LOADED",),
        ("ZipImportError", "no 'rr_shape_loaded' here"),
        "zipimporter.load_module",
        _helper_load_refused_without_the_table,
    ),
    "load-module-handing-on": _Case(
        _SHAPE,
        "rr_shape",
        ("LOADED",),
        ("loaded",),
        "zipimporter.load_module",
        _helper_load_handing_on,
    ),
    "load-module-making-its-own-module": _Case(
        {"rr_made/__init__.py": _LOADER_INIT, "rr_made_loaded.py": b"VALUE = 'loaded'\n"},
        "rr_made",
        ("LOADER",),
        ('"the program\'s"',),
        "zipimporter.load_module",
        _helper_load_making_its_own_module,
    ),
    "lookup-handing-on-under-load-module": _Case(
        _SHAPE,
        "rr_shape",
        ("LOADED",),
        ("loaded",),
        "_get_module_code",
        _helper_lookup_handing_on,
    ),
    "lookup-finding-code-elsewhere-under-load-module": _Case(
        _SHAPE,
        "rr_shape",
        ("LOADED",),
        ("elsewhere",),
        "_get_module_code",
        _helper_lookup_finding_shape_loaded_elsewhere,
    ),
    "load-module-of-code-held-apart-reading-its-package-data": _Case(
        _APART,
        "rr_apart",
        ("IS_ZIP", "DATA"),
        (True, b"stored"),
        "_get_module_code",
        _helper_lookup_held_apart,
    ),
    "search-order-putting-source-first": _Case(
        _JUDGED, "rr_judged", ("VALUE",), ("source",), "_zip_searchorder", _OWN_SEARCH_ORDER[::-1]
    ),
    "zipimports-own-search-order": _Case(
        _JUDGED, "rr_judged", ("VALUE",), ("bytecode",), "_zip_searchorder", _OWN_SEARCH_ORDER
    ),
    "module-the-archive-lacks-under-a-replaced-search-order": _Case(
        _JUDGED,
        "rr_absent",
        ("VALUE",),
        ("ModuleNotFoundError", "No module named 'rr_absent'"),
        "_zip_searchorder",
        _OWN_SEARCH_ORDER[::-1],
    ),
    "module-path-naming-another-member": _Case(
        _JUDGED,
        "rr_judged",
        ("VALUE",),
        ("other",),
        "_get_module_path",
        _helper_module_path_to_another_member,
    ),
    "module-path-handing-on": _Case(
        _JUDGED,
        "rr_judged",
        ("VALUE",),
        ("bytecode",),
        "_get_module_path",
        _helper_module_path_handing_on,
    ),
    "zipimports-own-module-path": _Case(
        _JUDGED, "rr_judged", ("VALUE",), ("bytecode",), "_get_module_path", _OWN_MODULE_PATH
    ),
    "module-info-finding-nothing": _Case(
        _JUDGED,
        "rr_judged",
        ("VALUE",),
        ("ModuleNotFoundError", "No module named 'rr_judged'"),
        "_get_module_info",
        _helper_module_info_finding_nothing,
    ),
    "lookup-renaming-what-it-finds": _Case(
        _JUDGED,
        "rr_judged",
        ("VALUE", "__file__"),
        ("bytecode", "<root>/lib.zip/rr_judged.pyc-renamed"),
        "_get_module_code",
        _helper_lookup_renaming,
    ),
    "lookup-refusing-what-it-finds": _Case(
        _JUDGED,
        "rr_judged",
        ("VALUE",),
        ("ZipImportError", "refused 'rr_judged'"),
        "_get_module_code",
        _helper_lookup_refusing,
    ),
    "lookup-dropping-the-code-it-finds": _Case(
        _JUDGED,
        "rr_judged",
        ("VALUE",),
        _NO_CODE,
        "_get_module_code",
        _helper_lookup_dropping_the_code,
    ),
    "lookup-giving-no-code": _Case(
        _JUDGED, "rr_judged", ("VALUE",), _NO_CODE, "_get_module_code", _helper_lookup_without_code
    ),
    "lookup-indexing-its-file-table": _Case(
        _JUDGED,
        "rr_judged",
        ("VALUE",),
        ("source",),
        "_get_module_code",
        _helper_lookup_indexing_the_table,
    ),
    "lookup-finding-code-elsewhere-for-a-member-that-does-not-compile": _Case(
        {"rr_broken.py": b"VALUE = (\n"},
        "rr_broken",
        ("VALUE",),
        ("elsewhere",),
        "_get_module_code",
        _helper_lookup_finding_broken_elsewhere,
    ),
    "get-data-of-the-programs-own": _Case(
        _DATA,
        "rr_data",
        ("DATA",),
        (b"replaced",),
        "zipimporter.get_data",
        _helper_get_data_of_its_own,
    ),
    "zipimports-own-get-data": _Case(
        _DATA, "rr_data", ("DATA",), (b"stored",), "zipimporter.get_data", _OWN_GET_DATA
    ),
    "get-data-handing-on": _Case(
        _DATA,
        "rr_data",
        ("DATA",),
        (b"stored",),
        "zipimporter.get_data",
        _helper_get_data_handing_on,
    ),
    "package-reading-a-member-through-zipimports-reader": _Case(
        _READING, "rr_reading", ("DATA",), (b"stored",)
    ),
    "load-module-of-a-module-path-asking-for-another-table": _Case(
        _SHAPE,
        "rr_shape",
        ("LOADED",),
        ("ZipImportError", "no table for 'rr_shape_loaded'"),
        "_get_module_path",
        _helper_module_path_asking_for_files,
    ),
}


def _helper_replace(monkeypatch: pytest.MonkeyPatch, target: str, replacement: object) -> None:
    """Set zipimport's `target`, a name of zipimport or `zipimporter.<method>`, to
    `replacement` until the test ends."""
    owner, _, name = target.rpartition(".")
    monkeypatch.setattr(zipimport.zipimporter if owner else zipimport, name, replacement)


def _helper_rooted(value: object, root: pathlib.Path) -> object:
    """`value`, with `root` written `<root>` in each string it holds."""
    if isinstance(value, str):
        return value.replace(str(root), "<root>")
    if isinstance(value, tuple):
        return tuple(_helper_rooted(item, root) for item in cast("tuple[object, ...]", value))
    return value


def _helper_answer(
    root: pathlib.Path,
    form: str,
    monkeypatch: pytest.MonkeyPatch,
    members: dict[str, bytes],
    name: str,
    reads: tuple[str, ...],
    *,
    standing: dict[str, bytes] | None = None,
    outside: dict[str, bytes] | None = None,
) -> tuple[object, list[str]]:
    """`name` imported from `root`/lib.zip holding `members`, as the run imports it from the
    disk (`disk`) or as a prediction does through the archive the run's writes restore
    (`restored`), over lib.zip holding `standing` where it stands on the disk before the run,
    with the files `outside` beside lib.zip in `root`, on the search path after it: the
    module's values `reads` names, or else the error its import raises (its type and message),
    with `<root>` for `root`, and the notes the prediction makes."""
    root.mkdir()
    data = _helper_stored(members)
    if form == "restored" and standing is not None:
        (root / "lib.zip").write_bytes(_helper_stored(standing))
    for file, body in (outside or {}).items():
        (root / file).write_bytes(body)
    if outside:
        monkeypatch.syspath_prepend(str(root))
    notes = list[str]()
    try:
        module = archive_rows._helper_import(root, data, name, form, monkeypatch, notes.append)
        answer: object = tuple(vars(module)[key] for key in reads)
    except Exception as error:  # noqa: BLE001 - the error is the answer compared
        answer = (type(error).__name__, str(error))
    finally:
        for key in [key for key in sys.modules if key.startswith("rr_")]:
            del sys.modules[key]
    return _helper_rooted(answer, root), notes


def _helper_stored(members: dict[str, bytes]) -> bytes:
    """An archive holding `members`, each stored."""
    return archive_rows._helper_archive(
        {member: (body, zipfile.ZIP_STORED) for member, body in members.items()}
    )


def _helper_answers(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    members: dict[str, bytes],
    name: str,
    reads: tuple[str, ...],
) -> dict[str, tuple[object, list[str]]]:
    """`_helper_answer` of the prediction (`restored`) and of the run (`disk`)."""
    return {
        form: _helper_answer(tmp_path / form, form, monkeypatch, members, name, reads)
        for form in ("restored", "disk")
    }


@pytest.mark.parametrize("case", [pytest.param(case, id=name) for name, case in _CASES.items()])
def test_a_programs_replacement_of_zipimport_gives_the_runs_answer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, case: _Case
) -> None:
    """Each case's import from an archive gives a prediction from the archive the run's writes
    restore the answer the run's import from the disk gives, the program's replacement run where
    the run's zipimport calls it and given what zipimport's own loader of the archive gives:
    its file table, its members' bytes, its module paths and search order, its member reader
    included wherever the program's code calls it."""
    if case.target is not None:
        _helper_replace(monkeypatch, case.target, case.replacement)

    found = _helper_answers(tmp_path, monkeypatch, case.members, case.name, case.reads)

    assert found == {"restored": (case.ran, []), "disk": (case.ran, [])}


class _AskedLookup:
    """A program's own `zipimport._get_module_code`, which records each module name it is asked
    for and hands the lookup to `lookup`."""

    def __init__(self, lookup: "Callable[[object, str], object]") -> None:
        self.lookup: Callable[[object, str], object] = lookup
        self.asked: list[str] = []

    def __call__(self, importer: object, fullname: str) -> object:
        self.asked.append(fullname)
        return self.lookup(importer, fullname)


@pytest.mark.parametrize(
    ("lookup", "ran"),
    [
        pytest.param(_helper_lookup_handing_on, "loaded", id="handing-each-lookup-on"),
        pytest.param(
            _helper_lookup_finding_shape_loaded_elsewhere,
            "elsewhere",
            id="finding-the-code-elsewhere",
        ),
        pytest.param(_helper_module_code_falling_back, "loaded", id="falling-back-on-its-own-code"),
    ],
)
def test_a_programs_module_lookup_runs_as_often_as_in_the_run(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    lookup: "Callable[[object, str], object]",
    ran: str,
) -> None:
    """The program replaced zipimport's module lookup (`zipimport._get_module_code`) with
    `lookup`, which the run's zipimport calls as it finds `rr_shape_loaded` in lib.zip and as it
    loads it. A prediction's import of the archive the run's writes restore calls it as often,
    and gives the run's answer `ran`."""
    asked = dict[str, list[str]]()
    found = dict[str, tuple[object, list[str]]]()
    for form in ("restored", "disk"):
        counted = _AskedLookup(lookup)
        monkeypatch.setattr(zipimport, "_get_module_code", counted)
        found[form] = _helper_answer(
            tmp_path / form,
            form,
            monkeypatch,
            {"rr_shape_loaded.py": b"VALUE = 'loaded'\n"},
            "rr_shape_loaded",
            ("VALUE",),
        )
        asked[form] = counted.asked

    assert asked == {"restored": ["rr_shape_loaded"] * 2, "disk": ["rr_shape_loaded"] * 2}
    assert found["restored"] == found["disk"] == ((ran,), [])


# A package that puts source before bytecode in zipimport's search order, then loads another
# module of its archive through its loader's deprecated `load_module`, with that call's warning
# silenced.
_REORDERING_INIT = b"""\
import warnings
import zipimport

zipimport._zip_searchorder = zipimport._zip_searchorder[::-1]
with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    LOADED = __spec__.loader.load_module("rr_reordered").VALUE
"""

# The same, emptying the search order, so the load ends without looking the module up
_EMPTYING_INIT = _REORDERING_INIT.replace(b"zipimport._zip_searchorder[::-1]", b"()")


@pytest.mark.parametrize(
    ("init", "ran"),
    [
        pytest.param(_REORDERING_INIT, ("source",), id="putting-source-first"),
        pytest.param(
            _EMPTYING_INIT,
            ("ZipImportError", "can't find module 'rr_reordered'"),
            id="ending-without-looking",
        ),
    ],
)
def test_a_search_order_a_package_changes_before_a_load_module_is_read_as_the_run_reads_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, init: bytes, ran: tuple[object, ...]
) -> None:
    """`rr_reorder`'s package code changes zipimport's search order (`init`), then loads
    `rr_reordered`, held as source and as bytecode checked against that source, through its
    loader's deprecated `load_module`. A prediction's load from the archive the run's writes
    restore gives the run's answer `ran`: its source where the order puts source first, and
    zipimport's refusal where the emptied order looks nothing up."""
    members = {
        "rr_reorder/__init__.py": init,
        "rr_reordered.py": archive_rows._SOURCE,
        "rr_reordered.pyc": archive_rows._helper_pyc(archive_rows._BYTECODE_SOURCE),
    }
    found = dict[str, tuple[object, list[str]]]()
    for form in ("restored", "disk"):
        monkeypatch.setattr(zipimport, "_zip_searchorder", _OWN_SEARCH_ORDER)
        found[form] = _helper_answer(
            tmp_path / form, form, monkeypatch, members, "rr_reorder", ("LOADED",)
        )

    assert found == {"restored": (ran, []), "disk": (ran, [])}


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
    stale = _helper_stored({"m.txt": b"stale"})
    fresh = _helper_stored({"m.txt": b"fresh"})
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
    fresh = _helper_stored({"m.txt": b"fresh"})
    held = tmp_path / "held.zip"
    held.write_bytes(fresh)
    archive = tmp_path / "lib.zip"
    archive.write_bytes(_helper_stored({"m.txt": b"stale"}))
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
    fresh = _helper_stored({"m.txt": b"fresh"})
    held = tmp_path / "held.zip"
    held.write_bytes(fresh)
    restored, other = tmp_path / "restored", tmp_path / "other"
    restored.mkdir()
    other.mkdir()
    (other / "lib.zip").write_bytes(_helper_stored({"m.txt": b"other"}))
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


# A package that loads two modules through the deprecated `load_module` of two loaders of one
# archive, its own and that of the search path entry for the archive's sub directory, under a
# filter that shows a warning once for each place it is issued from, counting the warnings shown
_WARNING_TWICE_INIT = b"""\
import importlib
import warnings

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("default")
    __spec__.loader.load_module("rr_warn_top")
    importlib.import_module("rr_warn_sub").__loader__.load_module("rr_warn_sub_loaded")
SHOWN = len(caught)
"""


def test_zipimports_warnings_are_shown_once_for_both_loaders_of_an_archive_as_in_the_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`rr_warn`'s code loads a module through each of two loaders of lib.zip, which an earlier
    stage's restore leaves: zipimport's `load_module` warns from one place in its code, so a
    filter that shows a warning once for each place shows it once in the run, where zipimport's
    module holds the record of the warnings shown, and once in a prediction too."""
    members = {
        "rr_warn/__init__.py": _WARNING_TWICE_INIT,
        "rr_warn_top.py": b"",
        "sub/rr_warn_sub.py": b"",
        "sub/rr_warn_sub_loaded.py": b"",
    }
    found = dict[str, tuple[object, list[str]]]()
    for form in ("restored", "disk"):
        monkeypatch.setitem(vars(zipimport), "__warningregistry__", {})
        monkeypatch.syspath_prepend(str(tmp_path / form / "lib.zip" / "sub"))
        found[form] = _helper_answer(
            tmp_path / form, form, monkeypatch, members, "rr_warn", ("SHOWN",)
        )

    assert found == {"restored": ((1,), []), "disk": ((1,), [])}


# A package that reads its resource data.txt through its loader's `get_data` and through its
# resource reader
_READ_TWICE_INIT = b"""\
import importlib.resources

DATA = __loader__.get_data(__file__.rpartition("/")[0] + "/data.txt")
RESOURCE = importlib.resources.files(__name__).joinpath("data.txt").read_bytes()
"""

# Each of zipimport's readers of an archive, the program's replacement of it handing each read
# to zipimport's own, and which of `rr_twice`'s two reads of data.txt, through its loader's
# `get_data` and through its resource reader, that replacement makes on the disk
_READERS = {
    "_get_data": (_helper_member_read_handing_on, (True, False)),
    "_io": (_HandingIo(), (True, True)),
    "_read_directory": (_helper_directory_read_handing_on, (True, True)),
    "zipimporter.__init__": (_helper_init_handing_on, (True, True)),
    "zipimporter._get_files": (_helper_files_handing_on, (True, False)),
    "zipimporter.get_resource_reader": (_helper_resource_reader_handing_on, (False, True)),
}


@pytest.mark.parametrize(
    "standing", [b"fresh, and longer", b"stale"], ids=["same-bytes", "changed-bytes"]
)
@pytest.mark.parametrize("reader", sorted(_READERS))
def test_a_programs_own_reader_of_zipimport_reads_a_restored_archive_as_the_disk_stands(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, reader: str, standing: bytes
) -> None:
    """The program replaced one of zipimport's readers of an archive (`reader`) with one handing
    each read to zipimport's own, so its code reads the archive from the disk itself: the
    accepted file-read case. `rr_twice` reads its data.txt, stored before the package code,
    through its loader's `get_data` and through its resource reader. An earlier stage's restore
    leaves lib.zip holding a longer data.txt than the `standing` one that stood, so each member
    lies elsewhere in it: the run reads the restored one twice. A prediction, with no note,
    gives each read that replacement makes from the disk as it stands before the run, with the
    disk's own table, and every other read the run's: where the restore leaves the bytes that
    stood, the run's answer."""
    replacement, on_the_disk = _READERS[reader]
    _helper_replace(monkeypatch, reader, replacement)

    found = {
        form: _helper_answer(
            tmp_path / form,
            form,
            monkeypatch,
            {"rr_twice/data.txt": b"fresh, and longer", "rr_twice/__init__.py": _READ_TWICE_INIT},
            "rr_twice",
            ("DATA", "RESOURCE"),
            standing={"rr_twice/data.txt": standing, "rr_twice/__init__.py": _READ_TWICE_INIT},
        )
        for form in ("restored", "disk")
    }

    predicted = tuple(standing if disk else b"fresh, and longer" for disk in on_the_disk)
    ran = (b"fresh, and longer", b"fresh, and longer")
    assert found == {"restored": (predicted, []), "disk": (ran, [])}


# A package that reads its data.txt, stored before its code, through its loader's `get_data`
_READING_INIT = b'DATA = __loader__.get_data(__file__.rpartition("/")[0] + "/data.txt")\n'

# The same, through zipimport's own member reader as a module of the program held it before a
# prediction's overlay was installed
_HELD_READ_INIT = b"""\
import pivot_test_held_reader as held

ENTRY = __loader__._get_files()["rr_one/data.txt"]
DATA = held.READ(__loader__.archive, ENTRY)
"""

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


# Each way a program's code reads an archive from the disk itself: the program's replacement of
# one of zipimport's readers, handing each read to zipimport's own, or zipimport's own member
# reader as the program held it before a prediction's overlay was installed; and what a
# prediction gives where no archive stood before the run
_DISK_READERS = {
    "_get_data": (_helper_member_read_handing_on, _READING_INIT, _NOT_FOUND),
    "_io": (_HandingIo(), _READING_INIT, _NOT_FOUND),
    "_read_directory": (_helper_directory_read_handing_on, _READING_INIT, _NOT_FOUND),
    "zipimporter.__init__": (_helper_init_handing_on, _READING_INIT, _NOT_FOUND),
    "zipimporter._get_files": (_helper_files_handing_on, _READING_INIT, _NOT_FOUND),
    "held-reader": (None, _HELD_READ_INIT, ("KeyError", "'rr_one/data.txt'")),
}


def _helper_disk_reader(monkeypatch: pytest.MonkeyPatch, reader: str) -> bytes:
    """Set `reader` of `_DISK_READERS` in place until the test ends; the code of `rr_one`."""
    replacement, init, _no_archive = _DISK_READERS[reader]
    if replacement is None:
        monkeypatch.setitem(
            sys.modules, "pivot_test_held_reader", types.SimpleNamespace(READ=_OWN_MEMBER_READ)
        )
    else:
        _helper_replace(monkeypatch, reader, replacement)
    return init


@pytest.mark.parametrize("stood", _STOOD)
@pytest.mark.parametrize("reader", sorted(_DISK_READERS))
def test_a_program_reading_a_restored_archive_itself_reads_it_as_a_start_before_the_run_does(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, reader: str, stood: str
) -> None:
    """`rr_one` reads its data.txt through code of the program's that reads the archive from the
    disk itself (`reader`): the accepted file-read case. An earlier stage's restore leaves
    lib.zip with a data.txt, stored before the package's code, where one with shorter bytes
    stood, so each member lies elsewhere in it, or none, or no lib.zip. A prediction from the
    archive the run's writes restore gives, with no note, what an import from what stood before
    the run gives, its table and bytes alike: where no lib.zip stood, no module, except that
    zipimport's own reader held from before reads the package's code from the restored bytes
    and the program's read then meets no member. Where the restore leaves the bytes that stood,
    the run's answer."""
    init = _helper_disk_reader(monkeypatch, reader)
    restored = {"rr_one/data.txt": b"fresh, and longer", "rr_one/__init__.py": init}
    standing = _helper_stood(restored, "rr_one/data.txt", b"stale", stood)

    found = _helper_answer(
        tmp_path / "restored",
        "restored",
        monkeypatch,
        restored,
        "rr_one",
        ("DATA",),
        standing=standing,
    )
    ran = _helper_answer(tmp_path / "ran", "disk", monkeypatch, restored, "rr_one", ("DATA",))
    before = (
        (_DISK_READERS[reader][2], [])
        if standing is None
        else _helper_answer(tmp_path / "before", "disk", monkeypatch, standing, "rr_one", ("DATA",))
    )

    assert found == before
    assert (before == ran) == (stood == "same-bytes")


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
    restored = {"rr_one/data.txt": b"fresh, and longer", "rr_one/__init__.py": _READING_INIT}
    standing = _helper_stood(restored, "rr_one/data.txt", b"stale", stood)
    outside = {"rr_setter.py": setter}
    answers = dict[str, tuple[object, list[str]]]()
    for form, members, given in (
        ("restored", restored, standing),
        ("ran", restored, None),
        ("before", standing, None),
    ):
        if members is None:
            continue
        monkeypatch.setattr(zipimport, "_get_data", _OWN_MEMBER_READ)
        answers[form] = _helper_answer(
            tmp_path / form,
            "restored" if form == "restored" else "disk",
            monkeypatch,
            members,
            "rr_setter",
            ("DATA",),
            standing=given,
            outside=outside,
        )

    before = answers.get("before", (_NOT_FOUND, []))
    assert answers["restored"] == before
    assert (before == answers["ran"]) == (stood == "same-bytes")


def _helper_own_process_answer(
    root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    members: dict[str, bytes],
    standing: dict[str, bytes] | None,
    name: str,
    reads: tuple[str, ...],
) -> tuple[object, list[str]]:
    """`name` looked up and run in Pivot's own process, with no overlay installed, by a
    prediction's loader of `root`/lib.zip that the run's writes restore holding `members`
    (`restored_archive.spec`), where lib.zip holding `standing` stands on the disk, or none: as
    `_helper_answer` gives it, a lookup that finds no module as the import system's error."""
    root.mkdir()
    archive = root / "lib.zip"
    if standing is not None:
        archive.write_bytes(_helper_stored(standing))
    found = restored_archive.spec(_helper_stored(members), str(archive), "", name)
    if found is None or found.loader is None:
        return ("ModuleNotFoundError", f"No module named {name!r}"), []
    module = importlib.util.module_from_spec(found)
    monkeypatch.setitem(sys.modules, name, module)
    try:
        found.loader.exec_module(module)
        answer: object = tuple(vars(module)[key] for key in reads)
    except Exception as error:  # noqa: BLE001 - the error is the answer compared
        answer = (type(error).__name__, str(error))
    return _helper_rooted(answer, root), []


@pytest.mark.parametrize("stood", _STOOD)
@pytest.mark.parametrize("reader", ["_get_data", "zipimporter._get_files"])
def test_a_program_reading_a_restored_archive_itself_in_pivots_own_process_reads_it_as_it_stands(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, reader: str, stood: str
) -> None:
    """In Pivot's own process, where no overlay serves zipimport's member reader, a prediction's
    loader of an archive the run's writes restore (`restored_archive.spec`) runs `rr_one`, whose
    data.txt is read by the program's own member reader with that loader's table
    (`_get_data`), or by zipimport's own reader with the program's own table
    (`zipimporter._get_files`), each reading the archive from the disk. It gives, with no note,
    what an import from what stood before the run gives, never one side's table with the other
    side's bytes: where no lib.zip stood, no module. Where the restore leaves the bytes that
    stood, the run's answer."""
    init = _helper_disk_reader(monkeypatch, reader)
    restored = {"rr_one/data.txt": b"fresh, and longer", "rr_one/__init__.py": init}
    standing = _helper_stood(restored, "rr_one/data.txt", b"stale", stood)

    found = _helper_own_process_answer(
        tmp_path / "restored", monkeypatch, restored, standing, "rr_one", ("DATA",)
    )
    ran = _helper_answer(tmp_path / "ran", "disk", monkeypatch, restored, "rr_one", ("DATA",))
    before = (
        (_NOT_FOUND, [])
        if standing is None
        else _helper_answer(tmp_path / "before", "disk", monkeypatch, standing, "rr_one", ("DATA",))
    )

    assert found == before
    assert (before == ran) == (stood == "same-bytes")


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


@pytest.mark.parametrize("stood", _STOOD)
def test_a_programs_own_io_set_during_an_import_reads_a_restored_archive_as_the_disk_stands(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, stood: str
) -> None:
    """`rr_late`'s package code, loaded from an archive an earlier stage's restore leaves, replaces
    zipimport's `_io`, then loads `rr_late_loaded`, stored before it, through its loader's
    `load_module`, which zipimport's own code reads through that `_io`: the program's own
    reader, which reads the archive from the disk itself. The restore leaves a longer
    `rr_late_loaded` than the one that stood, or one where none stood, or where no lib.zip
    stood. A prediction, with no note, loads it as an import from what stood before the run
    does, its table and bytes alike: where no lib.zip stood, zipimport finds no such module in
    the archive the package was read from. Where the restore leaves the bytes that stood, the
    run's answer."""
    held_io = vars(zipimport)["_io"]
    restored = {
        "rr_late_loaded.py": b"VALUE = 'fresh, and longer'\n",
        "rr_late/__init__.py": _LATE_IO_INIT,
    }
    standing = _helper_stood(restored, "rr_late_loaded.py", b"VALUE = 'stale'\n", stood)
    answers = dict[str, tuple[object, list[str]]]()
    for form, members, given in (
        ("restored", restored, standing),
        ("ran", restored, None),
        ("before", standing, None),
    ):
        if members is None:
            continue
        monkeypatch.setattr(zipimport, "_io", held_io)
        answers[form] = _helper_answer(
            tmp_path / form,
            "restored" if form == "restored" else "disk",
            monkeypatch,
            members,
            "rr_late",
            ("LOADED",),
            standing=given,
        )

    absent = ("ZipImportError", "can't find module 'rr_late_loaded'")
    before = answers.get("before", (absent, []))
    assert answers["restored"] == before
    assert (before == answers["ran"]) == (stood == "same-bytes")
