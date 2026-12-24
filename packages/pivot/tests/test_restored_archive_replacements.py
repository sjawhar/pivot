"""A program's replacement of zipimport's functions or of its loader's methods, run beside the
run's zipimport: each import from an archive the run's writes restore gives, in a prediction, the
run's answer where the replacement is off the data path, and where it is on it, the answer of a
start before those writes (the accepted file-read case)."""

import functools
import importlib.machinery
import importlib.util
import inspect
import operator
import pathlib
import sys
import types
import zipfile
import zipimport
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import pytest

from pivot import (
    archive_scope,
    path_walk,
    restored_archive,
    restored_load,
    restored_records,
    view_finder,
)
from tests import test_restored_archive as archive_rows
from tests import test_restored_load as restored_rows

if TYPE_CHECKING:
    from collections.abc import Callable

_OWN_LOAD_MODULE = cast("Callable[[object, str], Any]", vars(zipimport.zipimporter)["load_module"])
_OWN_GET_DATA = cast("Callable[[object, str], bytes]", vars(zipimport.zipimporter)["get_data"])
_OWN_MODULE_CODE = cast("Callable[[object, str], Any]", vars(zipimport)["_get_module_code"])
_OWN_MODULE_PATH = cast("Callable[[object, str], str]", vars(zipimport)["_get_module_path"])
_OWN_SEARCH_ORDER = cast("tuple[object, ...]", vars(zipimport)["_zip_searchorder"])
_OWN_UNPACK_UINT32 = cast("Callable[[bytes], int]", vars(zipimport)["_unpack_uint32"])
_OWN_COMPILE_SOURCE = cast("Callable[[str, bytes], object]", vars(zipimport)["_compile_source"])
_OWN_UNPACK_UINT64 = cast("Callable[[bytes], int]", vars(zipimport)["_unpack_uint64"])
_OWN_DECOMPRESS_FUNC = cast("Callable[[], object]", vars(zipimport)["_get_decompress_func"])
_OWN_NORMALIZE_LINE_ENDINGS = cast(
    "Callable[[bytes], bytes]", vars(zipimport)["_normalize_line_endings"]
)
_OWN_MTIME_AND_SIZE = cast(
    "Callable[[object, str], tuple[int, int]]", vars(zipimport)["_get_mtime_and_size_of_source"]
)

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


_OWN_FIND_SPEC = cast("Callable[..., Any]", vars(zipimport.zipimporter)["find_spec"])


def _helper_find_spec_handing_on(importer: object, fullname: str, target: object = None) -> object:
    """A program's own `zipimporter.find_spec`, which hands each lookup to zipimport's."""
    return _OWN_FIND_SPEC(importer, fullname, target)


def _helper_invalidate_caches_of_its_own(importer: object) -> None:
    """A program's own `zipimporter.invalidate_caches`, which drops nothing."""
    del importer


def _helper_init_refusing(importer: object, path: str) -> None:
    """A program's own `zipimporter.__init__`, which refuses every archive."""
    del importer
    raise zipimport.ZipImportError("refused by the program", path=path)


_OWN_UNPACK_UINT16 = cast("Callable[[bytes], int]", vars(zipimport)["_unpack_uint16"])


def _helper_unpack_handing_on(data: bytes) -> int:
    """A program's own `zipimport._unpack_uint16`, which hands each number read of the table
    and the member headers to zipimport's."""
    return _OWN_UNPACK_UINT16(data)


# A package that drops the import system's caches before it imports a module of its own
_INVALIDATING = {
    "rr_inval/__init__.py": (
        b"import importlib\n\nimportlib.invalidate_caches()\nfrom rr_inval import sub\n\n"
        b"VALUE = sub.VALUE\n"
    ),
    "rr_inval/sub.py": b"VALUE = 'loaded'\n",
}


class _Case(NamedTuple):
    """An import of `name` from an archive holding `members`, with zipimport's `target` (a name
    of zipimport, or `zipimporter.<method>`) set to `replacement`; the module's values `reads`
    give its answer, and `ran` the run's. Where `on_the_disk`, that replacement is zipimport code
    on the data path, so a prediction reads the archive as the disk stood before the run."""

    members: dict[str, bytes]
    name: str
    reads: tuple[str, ...]
    ran: tuple[object, ...]
    target: str | None = None
    replacement: object = None
    on_the_disk: bool = False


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
        on_the_disk=True,
    ),
    "load-module-refusing-without-the-table": _Case(
        _SHAPE,
        "rr_shape",
        ("LOADED",),
        ("ZipImportError", "no 'rr_shape_loaded' here"),
        "zipimporter.load_module",
        _helper_load_refused_without_the_table,
        on_the_disk=True,
    ),
    "load-module-handing-on": _Case(
        _SHAPE,
        "rr_shape",
        ("LOADED",),
        ("loaded",),
        "zipimporter.load_module",
        _helper_load_handing_on,
        on_the_disk=True,
    ),
    "load-module-making-its-own-module": _Case(
        {"rr_made/__init__.py": _LOADER_INIT, "rr_made_loaded.py": b"VALUE = 'loaded'\n"},
        "rr_made",
        ("LOADER",),
        ('"the program\'s"',),
        "zipimporter.load_module",
        _helper_load_making_its_own_module,
        on_the_disk=True,
    ),
    "lookup-handing-on-under-load-module": _Case(
        _SHAPE,
        "rr_shape",
        ("LOADED",),
        ("loaded",),
        "_get_module_code",
        _helper_lookup_handing_on,
        on_the_disk=True,
    ),
    "lookup-finding-code-elsewhere-under-load-module": _Case(
        _SHAPE,
        "rr_shape",
        ("LOADED",),
        ("elsewhere",),
        "_get_module_code",
        _helper_lookup_finding_shape_loaded_elsewhere,
        on_the_disk=True,
    ),
    "load-module-of-code-held-apart-reading-its-package-data": _Case(
        _APART,
        "rr_apart",
        ("IS_ZIP", "DATA"),
        (True, b"stored"),
        "_get_module_code",
        _helper_lookup_held_apart,
        on_the_disk=True,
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
        on_the_disk=True,
    ),
    "lookup-refusing-what-it-finds": _Case(
        _JUDGED,
        "rr_judged",
        ("VALUE",),
        ("ZipImportError", "refused 'rr_judged'"),
        "_get_module_code",
        _helper_lookup_refusing,
        on_the_disk=True,
    ),
    "lookup-dropping-the-code-it-finds": _Case(
        _JUDGED,
        "rr_judged",
        ("VALUE",),
        _NO_CODE,
        "_get_module_code",
        _helper_lookup_dropping_the_code,
        on_the_disk=True,
    ),
    "lookup-giving-no-code": _Case(
        _JUDGED,
        "rr_judged",
        ("VALUE",),
        _NO_CODE,
        "_get_module_code",
        _helper_lookup_without_code,
        on_the_disk=True,
    ),
    "lookup-indexing-its-file-table": _Case(
        _JUDGED,
        "rr_judged",
        ("VALUE",),
        ("source",),
        "_get_module_code",
        _helper_lookup_indexing_the_table,
        on_the_disk=True,
    ),
    "lookup-finding-code-elsewhere-for-a-member-that-does-not-compile": _Case(
        {"rr_broken.py": b"VALUE = (\n"},
        "rr_broken",
        ("VALUE",),
        ("elsewhere",),
        "_get_module_code",
        _helper_lookup_finding_broken_elsewhere,
        on_the_disk=True,
    ),
    "get-data-of-the-programs-own": _Case(
        _DATA,
        "rr_data",
        ("DATA",),
        (b"replaced",),
        "zipimporter.get_data",
        _helper_get_data_of_its_own,
        on_the_disk=True,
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
        on_the_disk=True,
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
    "find-spec-handing-on": _Case(
        _SHAPE,
        "rr_shape",
        ("LOADED",),
        ("loaded",),
        "zipimporter.find_spec",
        _helper_find_spec_handing_on,
    ),
    "invalidate-caches-of-the-programs-own": _Case(
        _INVALIDATING,
        "rr_inval",
        ("VALUE",),
        ("loaded",),
        "zipimporter.invalidate_caches",
        _helper_invalidate_caches_of_its_own,
    ),
    "number-reader-handing-on": _Case(
        {"rr_unpack.py": b"VALUE = 'loaded'\n"},
        "rr_unpack",
        ("VALUE",),
        ("loaded",),
        "_unpack_uint16",
        _helper_unpack_handing_on,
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
    root.mkdir(exist_ok=True)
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
def test_a_replacement_off_the_data_path_gives_the_runs_answer_and_one_on_it_a_pre_run_one(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, case: _Case
) -> None:
    """Each case's import from an archive gives a prediction from the archive the run's writes
    restore the run's answer where the program replaced no zipimport code on the data path, the
    replacement run where the run's zipimport calls it and given what zipimport's own loader of
    the archive gives: its file table, its members' bytes, its module paths and search order.
    Where it replaced code on the data path (`on_the_disk`), handing on to zipimport's own or
    not, the prediction reads the archive as the disk stood before the run, where none stood:
    no module."""
    if case.target is not None:
        _helper_replace(monkeypatch, case.target, case.replacement)

    found = _helper_answers(tmp_path, monkeypatch, case.members, case.name, case.reads)

    before = (("ModuleNotFoundError", f"No module named {case.name!r}"), [])
    assert found == {
        "restored": before if case.on_the_disk else (case.ran, []),
        "disk": (case.ran, []),
    }


def test_a_path_hook_refusing_every_archive_makes_no_finder_in_a_prediction(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The program replaced `zipimporter.__init__`, which zipimport's path hook calls as it makes
    a finder, with one that refuses every archive: code on the data path. lib.zip stood before
    the run with the bytes the run's writes restore. The run's path hook makes no finder of it,
    so no module is found; a prediction calls the path hook as it is, and finds none either."""
    members = {"rr_refused.py": b"VALUE = 'loaded'\n"}
    _helper_replace(monkeypatch, "zipimporter.__init__", _helper_init_refusing)

    found = {
        form: _helper_answer(
            tmp_path / form,
            form,
            monkeypatch,
            members,
            "rr_refused",
            ("VALUE",),
            standing=members if form == "restored" else None,
        )
        for form in ("restored", "disk")
    }

    refused = (("ModuleNotFoundError", "No module named 'rr_refused'"), [])
    assert found == {"restored": refused, "disk": refused}


def test_a_finder_held_from_before_a_path_hook_refusing_every_archive_finds_in_a_prediction(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """lib.zip's finder, made by zipimport's path hook before the program replaced
    `zipimporter.__init__` with one that refuses every archive, is held for its search path
    entry. lib.zip stood before the run with the bytes the run's writes restore. The run asks
    that finder, which finds the module; a prediction asks it as it is, and finds the module
    too, where a finder made again would be refused."""
    members = {"rr_held_finder.py": b"VALUE = 'loaded'\n"}
    found = dict[str, tuple[object, list[str]]]()
    for form in ("restored", "disk"):
        root = tmp_path / form
        root.mkdir()
        archive = root / "lib.zip"
        archive.write_bytes(_helper_stored(members))
        with monkeypatch.context() as patched:
            patched.setitem(
                sys.path_importer_cache, str(archive), zipimport.zipimporter(str(archive))
            )
            _helper_replace(patched, "zipimporter.__init__", _helper_init_refusing)
            found[form] = _helper_answer(
                root,
                form,
                patched,
                members,
                "rr_held_finder",
                ("VALUE",),
                standing=members if form == "restored" else None,
            )

    assert found == {"restored": (("loaded",), []), "disk": (("loaded",), [])}


class _AskedLookup:
    """A program's own `zipimport._get_module_code`, which records each module name it is asked
    for and hands the lookup to `lookup`."""

    def __init__(self, lookup: "Callable[[object, str], object]") -> None:
        self.lookup: Callable[[object, str], object] = lookup
        self.asked: list[str] = []

    def __call__(self, importer: object, fullname: str) -> object:
        self.asked.append(fullname)
        return self.lookup(importer, fullname)


# A module held only as bytecode zipimport's own lookup refuses, its magic number unknown
_REFUSED_BYTECODE = {"rr_shape_loaded.pyc": bytes(16)}
_LOADED_SOURCE = {"rr_shape_loaded.py": b"VALUE = 'loaded'\n"}


@pytest.mark.parametrize(
    ("lookup", "members", "ran"),
    [
        pytest.param(
            _helper_lookup_handing_on, _LOADED_SOURCE, "loaded", id="handing-each-lookup-on"
        ),
        pytest.param(
            _helper_lookup_finding_shape_loaded_elsewhere,
            _LOADED_SOURCE,
            "elsewhere",
            id="finding-the-code-elsewhere",
        ),
        pytest.param(
            _helper_module_code_falling_back,
            _REFUSED_BYTECODE,
            "fallback",
            id="falling-back-on-its-own-code",
        ),
    ],
)
def test_a_programs_module_lookup_runs_as_often_as_in_the_run(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    lookup: "Callable[[object, str], object]",
    members: dict[str, bytes],
    ran: str,
) -> None:
    """The program replaced zipimport's module lookup (`zipimport._get_module_code`), code on the
    data path, with `lookup`, which the run's zipimport calls as it finds `rr_shape_loaded` in
    lib.zip and as it loads it: one falls back on code of its own where zipimport's own lookup
    refuses the module's bytecode. A prediction's import of the archive the run's writes
    restore, which stood before the run with the same bytes, reads it as the disk stood, calls
    `lookup` as often, and gives the run's answer `ran`."""
    asked = dict[str, list[str]]()
    found = dict[str, tuple[object, list[str]]]()
    for form in ("restored", "disk"):
        counted = _AskedLookup(lookup)
        monkeypatch.setattr(zipimport, "_get_module_code", counted)
        found[form] = _helper_answer(
            tmp_path / form,
            form,
            monkeypatch,
            members,
            "rr_shape_loaded",
            ("VALUE",),
            standing=members if form == "restored" else None,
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

# The same with its own loader alone, replacing zipimport's record of the warnings shown with a
# new one between the two loads
_REGISTRY_REPLACED_INIT = b"""\
import warnings
import zipimport

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("default")
    __spec__.loader.load_module("rr_warn_top")
    zipimport.__warningregistry__ = {}
    __spec__.loader.load_module("rr_warn_other")
SHOWN = len(caught)
"""

# The same through two loaders, each loading a module that warns from the frame that imports it
# (`stacklevel=2`), counting those warnings alone
_DEEP_WARNING_INIT = b"""\
import importlib
import warnings

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("default")
    __spec__.loader.load_module("rr_warn_deep")
    importlib.import_module("rr_warn_sub").__loader__.load_module("rr_warn_sub_deep")
SHOWN = len([warning for warning in caught if str(warning.message) == "deep"])
"""

# The same through two loaders, where the package first replaced zipimport's `_warnings` with one
# that hands each warning on to `warnings.warn`, issued from its own caller's frame
_WARNINGS_REPLACED_INIT = b"""\
import importlib
import types
import warnings
import zipimport


def _warn(message, category=None):
    warnings.warn(message, category, stacklevel=2)


zipimport._warnings = types.SimpleNamespace(warn=_warn)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("default")
    __spec__.loader.load_module("rr_warn_top")
    importlib.import_module("rr_warn_sub").__loader__.load_module("rr_warn_sub_loaded")
SHOWN = len(caught)
"""

# A module that warns from the frame that imports it
_DEEP = b"import warnings\n\nwarnings.warn('deep', stacklevel=2)\n"


@pytest.mark.parametrize(
    ("init", "shown"),
    [
        pytest.param(_WARNING_TWICE_INIT, 1, id="through-two-loaders"),
        pytest.param(_REGISTRY_REPLACED_INIT, 2, id="with-the-registry-replaced-between"),
        pytest.param(_DEEP_WARNING_INIT, 1, id="from-two-loaded-modules-at-stacklevel-2"),
        pytest.param(_WARNINGS_REPLACED_INIT, 1, id="with-zipimports-warnings-replaced"),
    ],
)
def test_zipimports_warnings_are_shown_as_often_as_in_the_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, init: bytes, shown: int
) -> None:
    """`rr_warn`'s code loads two modules of lib.zip, which an earlier stage's restore leaves,
    through zipimport's `load_module`, which warns from one place in its code, under a filter
    that shows a warning once for each place: zipimport's module holds the record of the
    warnings shown, as it holds it as each warning is issued. Through two loaders the run shows
    the warning once, and so where the package replaced zipimport's `_warnings` with its own; where
    the package gives zipimport a new record between the loads, twice; and a warning two loaded
    modules issue from the frame of `load_module` that runs them, once. A prediction shows each
    as often."""
    members = {
        "rr_warn/__init__.py": init,
        "rr_warn_top.py": b"",
        "rr_warn_other.py": b"",
        "rr_warn_deep.py": _DEEP,
        "sub/rr_warn_sub.py": b"",
        "sub/rr_warn_sub_loaded.py": b"",
        "sub/rr_warn_sub_deep.py": _DEEP,
    }
    found = dict[str, tuple[object, list[str]]]()
    monkeypatch.setattr(zipimport, "_warnings", vars(zipimport)["_warnings"])
    for form in ("restored", "disk"):
        monkeypatch.setitem(vars(zipimport), "__warningregistry__", {})
        monkeypatch.syspath_prepend(str(tmp_path / form / "lib.zip" / "sub"))
        found[form] = _helper_answer(
            tmp_path / form, form, monkeypatch, members, "rr_warn", ("SHOWN",)
        )

    assert found == {"restored": ((shown,), []), "disk": ((shown,), [])}


def test_a_prediction_in_pivots_own_process_gives_zipimport_no_record_where_nothing_warns(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In Pivot's own process, a prediction's loader of an archive the run's writes restore
    (`restored_archive.spec`) looks a module up and runs it, and nothing warns: zipimport gains
    no record of the warnings shown, as in the run, where zipimport makes one as it first
    warns."""
    monkeypatch.delitem(vars(zipimport), "__warningregistry__", raising=False)
    data = _helper_stored({"rr_quiet.py": b"VALUE = 'quiet'\n"})

    found = restored_archive.spec(data, str(tmp_path / "lib.zip"), "", "rr_quiet")
    assert found is not None
    assert found.loader is not None
    module = importlib.util.module_from_spec(found)
    found.loader.exec_module(module)

    assert vars(module)["VALUE"] == "quiet"
    assert "__warningregistry__" not in vars(zipimport)


# A package that reads its data.txt, stored before its code, through its loader's `get_data` and
# through its resource reader
_READ_TWICE_INIT = b"""\
import importlib.resources

DATA = __loader__.get_data(__file__.rpartition("/")[0] + "/data.txt")
RESOURCE = importlib.resources.files(__name__).joinpath("data.txt").read_bytes()
"""

# `rr_one` as an earlier stage's restore leaves it, with a data.txt longer than one that stood
_RESTORED = {"rr_one/data.txt": b"fresh, and longer", "rr_one/__init__.py": _READ_TWICE_INIT}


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
    return _helper_answer(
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
        archive.write_bytes(_helper_stored(standing))
    for file, body in (outside or {}).items():
        (root / file).write_bytes(body)
    if outside:
        monkeypatch.syspath_prepend(str(root))
    record = restored_rows._helper_file(root / "objects", _helper_stored(members))
    overlay = restored_load.Overlay(
        restored_records.RecordsBackend({str(archive): record}, path_walk),
        path_walk,
        restored_archive,
        importer=view_finder._held_finder,
        lookups=archive_scope.LOOKUPS,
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
    return _helper_rooted(answer, root), []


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
            answers[form] = _helper_answer(
                tmp_path / form, "disk", monkeypatch, held, name, reads, outside=outside
            )
    return answers


def _helper_uint32_handing_on(data: bytes) -> int:
    """A program's own `zipimport._unpack_uint32`, which hands each number it decodes on to
    zipimport's."""
    return _OWN_UNPACK_UINT32(data)


def _helper_compile_source_handing_on(pathname: str, source: bytes) -> object:
    """A program's own `zipimport._compile_source`, which hands each member's source on to
    zipimport's."""
    return _OWN_COMPILE_SOURCE(pathname, source)


def _helper_uint64_handing_on(data: bytes) -> int:
    """A program's own `zipimport._unpack_uint64`, which hands each number it decodes on to
    zipimport's."""
    return _OWN_UNPACK_UINT64(data)


def _helper_decompress_func_handing_on() -> object:
    """A program's own `zipimport._get_decompress_func`, which hands back zipimport's
    decompressor."""
    return _OWN_DECOMPRESS_FUNC()


def _helper_line_endings_handing_on(source: bytes) -> bytes:
    """A program's own `zipimport._normalize_line_endings`, which hands each member's source on
    to zipimport's."""
    return _OWN_NORMALIZE_LINE_ENDINGS(source)


def _helper_mtime_and_size_handing_on(importer: object, path: str) -> tuple[int, int]:
    """A program's own `zipimport._get_mtime_and_size_of_source`, which hands each source
    member's time and size on to zipimport's, read through the loader's table."""
    return _OWN_MTIME_AND_SIZE(importer, path)


# zipimport code off the data path that decodes what it is handed, or reads only through the
# loader's table, by name, and the program's replacement of it
_DECODERS = {
    "_compile_source": _helper_compile_source_handing_on,
    "_get_decompress_func": _helper_decompress_func_handing_on,
    "_get_mtime_and_size_of_source": _helper_mtime_and_size_handing_on,
    "_normalize_line_endings": _helper_line_endings_handing_on,
    "_unpack_uint32": _helper_uint32_handing_on,
    "_unpack_uint64": _helper_uint64_handing_on,
}


@pytest.mark.parametrize("decoder", sorted(_DECODERS))
@pytest.mark.parametrize("process", sorted(_PROCESSES))
def test_a_decoder_the_program_replaced_off_the_data_path_reads_a_restored_archive_as_the_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, process: str, decoder: str
) -> None:
    """The program replaced zipimport code that only decodes what it is handed (`decoder`): a
    table's numbers, the decompressor a compressed member is read with, or a member's source and
    its line endings as it is compiled; or that reads a source member's time and size through the
    loader's table. zipimport's own code for it opens no file, and its replacement hands Pivot no
    table and no bytes, so it is off the data path.
    `rr_one` reads its data.txt through its loader's `get_data` and its resource reader, from
    lib.zip as an earlier stage's restore leaves it with a longer data.txt, stored before the
    package's code, than the one that stood. A prediction, in a child or in Pivot's own process
    (`process`), gives the run's answer, the restored archive's table and bytes, not what stood."""
    _helper_replace(monkeypatch, decoder, _DECODERS[decoder])

    answers = _helper_pre_run_answers(
        tmp_path,
        monkeypatch,
        _RESTORED,
        {**_RESTORED, "rr_one/data.txt": b"stale"},
        "rr_one",
        ("DATA", "RESOURCE"),
        predicted=_PROCESSES[process],
    )

    assert answers["restored"] == answers["ran"]
    assert answers["before"] != answers["ran"]


def _helper_refusing_zipimports_load_module(held: "Callable[..., None]") -> "Callable[..., None]":
    """A program's own `_warnings.warn`, which raises on the warning zipimport's `load_module`
    issues and hands every other warning on to `held`, Python's own."""

    def warn(
        message: object, category: object = None, stacklevel: int = 1, source: object = None
    ) -> None:
        if str(message).startswith("zipimport.zipimporter.load_module()"):
            raise RuntimeError("the program refuses load_module")
        held(message, category, stacklevel + 1, source)

    return warn


@pytest.mark.parametrize("process", sorted(_PROCESSES))
def test_a_warn_hook_the_program_set_runs_in_a_predictions_load_module_as_in_the_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, process: str
) -> None:
    """The program replaced `_warnings.warn` with a hook that raises on the warning zipimport's
    `load_module` issues. `rr_shape`, from lib.zip as an earlier stage's restore leaves it, loads
    another module of its archive through its loader's `load_module`: in the run the hook raises
    and the import fails. A prediction, in a child or in Pivot's own process (`process`), runs
    the hook where zipimport's code calls `_warnings.warn`, and its import fails alike."""
    warnings_module = sys.modules["_warnings"]
    hook = _helper_refusing_zipimports_load_module(warnings_module.warn)
    monkeypatch.setattr(warnings_module, "warn", hook)

    answers = _helper_pre_run_answers(
        tmp_path,
        monkeypatch,
        _SHAPE,
        None,
        "rr_shape",
        ("LOADED",),
        predicted=_PROCESSES[process],
    )

    refused = (("RuntimeError", "the program refuses load_module"), [])
    assert answers["restored"] == answers["ran"] == refused


def _helper_two_argument_hook(
    callers: list[tuple[str, object]],
) -> "Callable[[object, object], None]":
    """A program's own `_warnings.warn`, which takes only the message and category zipimport's
    `load_module` passes it and records the name and module of the frame that calls it."""

    def warn(message: object, category: object) -> None:
        del message, category
        frame = inspect.currentframe()
        caller = None if frame is None else frame.f_back
        assert caller is not None
        callers.append((caller.f_code.co_name, caller.f_globals.get("__name__")))

    return warn


def _helper_taking[T](held: list[T], taken: list[list[T]]) -> "Callable[[], None]":
    """A reset that takes what `held` holds into `taken`, then empties it."""

    def take() -> None:
        taken.append(list(held))
        held.clear()

    return take


@pytest.mark.parametrize("process", sorted(_PROCESSES))
def test_a_warn_hook_taking_zipimports_two_arguments_runs_as_in_the_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, process: str
) -> None:
    """The program replaced `_warnings.warn` with a hook that takes only the message and the
    category zipimport's `load_module` passes it. `rr_shape`, from lib.zip as an earlier stage's
    restore leaves it, loads another module of its archive through its loader's `load_module`:
    the run calls the hook from `load_module`'s frame and loads the module. A prediction, in a
    child or in Pivot's own process (`process`), calls it alike, from a frame of zipimport's
    `load_module`, and loads the module."""
    callers = list[tuple[str, object]]()
    taken = list[list[tuple[str, object]]]()
    monkeypatch.setattr(sys.modules["_warnings"], "warn", _helper_two_argument_hook(callers))

    answers = _helper_pre_run_answers(
        tmp_path,
        monkeypatch,
        _SHAPE,
        None,
        "rr_shape",
        ("LOADED",),
        predicted=_PROCESSES[process],
        reset=_helper_taking(callers, taken),
    )

    assert answers["restored"] == answers["ran"] == (("loaded",), [])
    assert taken[1] == callers == [("load_module", "zipimport")]


def _helper_refusing_archive_open(
    own: "Callable[[str], object]", calls: list[str]
) -> "Callable[[str], object]":
    """A program's `_io.open_code` hook which records each open of lib.zip and refuses every
    one after the first, its directory read, handing any other file on."""

    def open_code(path: str) -> object:
        if path.endswith("/lib.zip"):
            calls.append(path)
            if len(calls) > 1:
                raise RuntimeError("the program refuses lib.zip")
        return own(path)

    return open_code


@pytest.mark.parametrize("process", sorted(_PROCESSES))
def test_a_programs_open_code_hook_refuses_a_restored_archive_as_in_the_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, process: str
) -> None:
    """A program replaces the C `_io` module's `open_code`, not zipimport's `_io` module, with a
    hook that lets lib.zip's directory be read and refuses every later open of it, the reads of
    its members. In a child and in Pivot's own process, the prediction calls the hook as the run
    does, so its import is refused as the run's is, not read from the restored bytes."""
    calls = list[str]()
    taken = list[list[str]]()
    io_module = sys.modules["_io"]
    monkeypatch.setattr(
        io_module, "open_code", _helper_refusing_archive_open(io_module.open_code, calls)
    )

    answers = _helper_pre_run_answers(
        tmp_path,
        monkeypatch,
        {"rr_open.py": b"VALUE = 'restored'\n"},
        {"rr_open.py": b"VALUE = 'stood'\n"},
        "rr_open",
        ("VALUE",),
        predicted=_PROCESSES[process],
        reset=_helper_taking(calls, taken),
    )

    refused = (("RuntimeError", "the program refuses lib.zip"), [])
    assert answers["restored"] == answers["ran"] == answers["before"] == refused
    assert [len(called) for called in taken[1:]] + [len(calls)] == [2, 2, 2]


# lib.zip as an earlier stage's restore leaves it, a longer padding member before its module, and
# lib.zip as it stood before that restore
_PUT_BACK_FRESH = {"pad.txt": b"longer, restored padding", "rr_lookup.py": b"VALUE = 'restored'\n"}
_PUT_BACK_STANDING = {"pad.txt": b"pad", "rr_lookup.py": b"VALUE = 'stale'\n"}


def _helper_reading_through(
    held: "Callable[[str, object], bytes]", archive: str, entry: object
) -> bytes:
    """A program's own member reader for zipimport, which hands each read to `held`."""
    return held(archive, entry)


def _helper_put_back_answers(root: pathlib.Path, form: str) -> tuple[object, ...]:
    """What a zipimport finder of `root`/lib.zip reads in the run (`form` "ran", the restored
    archive on the disk) or while a child's overlay is installed (the archive as it stood on the
    disk, the restore in the overlay's records): pad.txt, then pad.txt again once the program put a
    member reader of its own, which hands each read to the one it replaced, in zipimport's place,
    then pad.txt and the strings of `rr_lookup`'s code once the program put the replaced reader
    back. Each answer is the bytes or code read, or the error's type and message."""
    root.mkdir()
    archive = root / "lib.zip"
    archive.write_bytes(_helper_stored(_PUT_BACK_FRESH if form == "ran" else _PUT_BACK_STANDING))
    overlay = (
        None
        if form == "ran"
        else restored_load.Overlay(
            restored_records.RecordsBackend(
                {
                    str(archive): restored_rows._helper_file(
                        root / "objects", _helper_stored(_PUT_BACK_FRESH)
                    )
                },
                path_walk,
            ),
            path_walk,
            restored_archive,
        )
    )
    names: dict[str, Any] = zipimport.__dict__
    answers = list[object]()
    if overlay is not None:
        overlay.install(importlib.machinery.PathFinder)
    try:
        native = zipimport.zipimporter(str(archive))
        pad = f"{archive}/pad.txt"
        answers.append(_helper_answer_of(lambda: native.get_data(pad)))
        held = names["_get_data"]
        names["_get_data"] = functools.partial(_helper_reading_through, held)
        try:
            answers.append(_helper_answer_of(lambda: native.get_data(pad)))
        finally:
            names["_get_data"] = held
        answers.append(_helper_answer_of(lambda: native.get_data(pad)))
        answers.append(
            _helper_answer_of(
                lambda: [
                    value
                    for value in native.get_code("rr_lookup").co_consts
                    if isinstance(value, str)
                ]
            )
        )
    finally:
        if overlay is not None:
            overlay.close()
    return tuple(answers)


def _helper_answer_of(read: "Callable[[], object]") -> object:
    """What `read` gives, or its error's type and message."""
    try:
        return read()
    except Exception as error:  # noqa: BLE001 - the error is the answer compared with the run
        return type(error).__name__, str(error)


def test_a_member_reader_the_program_puts_back_reads_a_restored_archive_as_the_run_in_a_child(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In a child, a zipimport finder of lib.zip, which an earlier stage's restore lengthens, reads
    pad.txt as the run does. While the program's own member reader stands in zipimport's place, it
    reads pad.txt as the disk stood before the run (the accepted file-read case). Once the program
    puts zipimport's reader back, it reads pad.txt and `rr_lookup`'s code as the run does again,
    never the disk's table with the restored bytes."""
    monkeypatch.setattr(
        zipimport, "_zip_directory_cache", dict(vars(zipimport)["_zip_directory_cache"])
    )
    predicted = _helper_put_back_answers(tmp_path / "child", "child")
    ran = _helper_put_back_answers(tmp_path / "ran", "ran")

    assert predicted[1] == _PUT_BACK_STANDING["pad.txt"]
    assert predicted[:1] + predicted[2:] == ran[:1] + ran[2:]
