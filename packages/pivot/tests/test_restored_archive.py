import builtins
import importlib
import importlib.machinery
import importlib.resources
import importlib.util
import io
import marshal
import operator
import os
import pathlib
import sys
import time
import types
import warnings
import zipfile
import zipimport
import zlib
from typing import TYPE_CHECKING, cast

import pytest
import xxhash

from pivot import (
    fingerprint,
    path_walk,
    restored_archive,
    restored_load,
    restored_records,
    view_finder,
)
from tests import test_restored_load as restored_rows

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from pytest_mock import MockerFixture

_TIME = (2020, 1, 2, 3, 4, 6)
_MTIME = int(time.mktime((*_TIME, -1, -1, -1)))
_SOURCE = b"VALUE = 'source'\n"
_BYTECODE_SOURCE = b"VALUE = 'bytecode'\n"


def _helper_archive(members: dict[str, tuple[bytes, int]]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, (data, compression) in members.items():
            archive.writestr(zipfile.ZipInfo(name, _TIME), data, compress_type=compression)
    return buffer.getvalue()


def _helper_pyc(source: bytes, *, mtime: int = _MTIME, hashed: bool = False) -> bytes:
    if hashed:
        header = (0b11).to_bytes(4, "little") + importlib.util.source_hash(source)
    else:
        header = bytes(4) + mtime.to_bytes(4, "little") + len(_SOURCE).to_bytes(4, "little")
    return importlib.util.MAGIC_NUMBER + header + marshal.dumps(compile(source, "<pyc>", "exec"))


def _helper_bad_crc(data: bytes) -> bytes:
    patched = bytearray(data)
    crc = (zlib.crc32(_SOURCE) ^ 0xFFFFFFFF).to_bytes(4, "little")
    local = patched.index(b"PK\x03\x04")
    central = patched.index(b"PK\x01\x02")
    patched[local + 14 : local + 18] = crc
    patched[central + 16 : central + 20] = crc
    return bytes(patched)


def _helper_import(
    root: pathlib.Path,
    data: bytes,
    name: str,
    form: str,
    monkeypatch: pytest.MonkeyPatch,
    noted: "Callable[[str], None] | None" = None,
    *,
    entry: str | None = None,
) -> types.ModuleType:
    """`name` imported from `root`/lib.zip holding `data` through the search path entry `entry`
    (the archive's path by default): as the run imports it (`disk`), else through a prediction's
    overlay, from the bytes a restore of the run's writes leaves (`restored`) or from the disk."""
    archive = root / "lib.zip"
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    monkeypatch.syspath_prepend(str(archive) if entry is None else entry)
    top = name.partition(".")[0]
    for key in tuple(sys.modules):
        if key == top or key.startswith(top + "."):
            monkeypatch.delitem(sys.modules, key)
    overlay: restored_load.Overlay | None = None
    records = dict[str, str]()
    if form == "restored":
        digest = xxhash.xxh64(data).hexdigest()
        held = root / "objects" / digest
        held.parent.mkdir(parents=True, exist_ok=True)
        held.write_bytes(data)
        payload = restored_records.file_payload(digest, str(held))
        records[str(archive)] = restored_records.record(0o100444, payload)
    else:
        archive.write_bytes(data)
    if form != "disk":
        overlay = restored_load.Overlay(
            restored_records.RecordsBackend(records, path_walk),
            path_walk,
            restored_archive,
            noted=noted,
        )
    try:
        if overlay is not None:
            overlay.install(importlib.machinery.PathFinder)
        module = importlib.import_module(name)
    finally:
        if overlay is not None:
            overlay.close()
    return module


@pytest.mark.parametrize("form", ["disk", "restored"])
@pytest.mark.parametrize(
    ("data", "name", "value", "member"),
    [
        pytest.param(
            _helper_archive({"ra_stored.py": (_SOURCE, zipfile.ZIP_STORED)}),
            "ra_stored",
            "source",
            "ra_stored.py",
            id="stored-source",
        ),
        pytest.param(
            _helper_archive({"ra_deflated.py": (_SOURCE, zipfile.ZIP_DEFLATED)}),
            "ra_deflated",
            "source",
            "ra_deflated.py",
            id="deflated-source",
        ),
        pytest.param(
            _helper_bad_crc(_helper_archive({"ra_crc.py": (_SOURCE, zipfile.ZIP_STORED)})),
            "ra_crc",
            "source",
            "ra_crc.py",
            id="wrong-crc-stored-source",
        ),
        pytest.param(
            _helper_archive({"ra_pyc.pyc": (_helper_pyc(_BYTECODE_SOURCE), zipfile.ZIP_DEFLATED)}),
            "ra_pyc",
            "bytecode",
            "ra_pyc.pyc",
            id="sourceless-bytecode",
        ),
        pytest.param(
            _helper_archive(
                {
                    "ra_first.py": (_SOURCE, zipfile.ZIP_STORED),
                    "ra_first.pyc": (_helper_pyc(_BYTECODE_SOURCE), zipfile.ZIP_STORED),
                }
            ),
            "ra_first",
            "bytecode",
            "ra_first.pyc",
            id="timestamp-bytecode-before-source",
        ),
        pytest.param(
            _helper_archive(
                {
                    "ra_stale.py": (_SOURCE, zipfile.ZIP_STORED),
                    "ra_stale.pyc": (
                        _helper_pyc(_BYTECODE_SOURCE, mtime=_MTIME - 60),
                        zipfile.ZIP_STORED,
                    ),
                }
            ),
            "ra_stale",
            "source",
            "ra_stale.py",
            id="stale-bytecode-falls-back",
        ),
        pytest.param(
            _helper_archive(
                {
                    "ra_hash.py": (_SOURCE, zipfile.ZIP_STORED),
                    "ra_hash.pyc": (_helper_pyc(_BYTECODE_SOURCE, hashed=True), zipfile.ZIP_STORED),
                }
            ),
            "ra_hash",
            "source",
            "ra_hash.py",
            id="checked-hash-falls-back",
        ),
    ],
)
def test_an_import_executes_the_member_zipimport_selects(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    data: bytes,
    name: str,
    value: str,
    member: str,
    form: str,
) -> None:
    module = _helper_import(tmp_path, data, name, form, monkeypatch)

    assert value == module.VALUE
    assert module.__file__ == str(tmp_path / "lib.zip" / member)
    assert module.__spec__ is not None and module.__spec__.origin == module.__file__
    assert (tmp_path / "lib.zip").exists() is (form == "disk")


@pytest.mark.parametrize("form", ["disk", "restored"])
@pytest.mark.parametrize("package", [True, False], ids=["regular-package", "namespace-package"])
def test_an_import_searches_package_children_under_the_view_archive(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, form: str, package: bool
) -> None:
    members = {"ra_pkg/child.py": (b"VALUE = 'child'\n", zipfile.ZIP_DEFLATED)}
    members.update(
        {"ra_pkg/__init__.py": (b"from . import child\nVALUE = child.VALUE\n", zipfile.ZIP_STORED)}
        if package
        else {"ra_pkg/": (b"", zipfile.ZIP_STORED)}
    )
    module = _helper_import(tmp_path, _helper_archive(members), "ra_pkg.child", form, monkeypatch)

    assert module.VALUE == "child"
    assert module.__file__ == str(tmp_path / "lib.zip" / "ra_pkg" / "child.py")
    assert (tmp_path / "lib.zip").exists() is (form == "disk")


@pytest.mark.parametrize("form", ["disk", "restored"])
@pytest.mark.parametrize(
    ("data", "error"),
    [
        pytest.param(
            _helper_archive({"ra_bad.py": (_SOURCE, zipfile.ZIP_BZIP2)}), zlib.error, id="bzip2"
        ),
        pytest.param(
            _helper_archive({"ra_bad.py": (_SOURCE, zipfile.ZIP_LZMA)}), zlib.error, id="lzma"
        ),
        pytest.param(
            _helper_archive({"ra_bad.py": (b"def (\n", zipfile.ZIP_STORED)}),
            SyntaxError,
            id="invalid-source",
        ),
        pytest.param(
            _helper_archive({"ra_bad.pyc": (importlib.util.MAGIC_NUMBER, zipfile.ZIP_STORED)}),
            EOFError,
            id="short-bytecode-header",
        ),
        pytest.param(
            _helper_archive({"ra_bad.pyc": (b"wrong magic", zipfile.ZIP_STORED)}),
            zipimport.ZipImportError,
            id="no-code-member-taken",
        ),
    ],
)
def test_an_invalid_archive_member_fails_the_import_as_zipimport_does(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    form: str,
    data: bytes,
    error: type[Exception],
) -> None:
    with pytest.raises(error):
        _helper_import(tmp_path, data, "ra_bad", form, monkeypatch)

    assert "ra_bad" not in sys.modules
    assert (tmp_path / "lib.zip").exists() is (form == "disk")


# A package that finds its templates as `jinja2.PackageLoader` does: only a zipimporter's package
# lists them in the loader's file table and reads them through its `get_data`.
_TEMPLATES_INIT = b"""\
import os
import zipimport

loader = __spec__.loader
if not isinstance(loader, zipimport.zipimporter):
    raise ValueError("no templates directory for " + __name__)
root = os.path.join(__spec__.submodule_search_locations[0], "templates")
prefix = root[len(loader.archive) :].lstrip(os.sep) + os.sep
NAMES = sorted(name for name in loader._get_files() if name.startswith(prefix))
PAGE = loader.get_data(os.path.join(root, "page.txt"))
"""


@pytest.mark.parametrize("form", ["disk", "untouched", "restored"])
def test_a_package_reading_templates_through_its_zipimporter_reads_the_archive_it_loads_from(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, form: str
) -> None:
    """`ra_tpl`'s import finds its loader a zipimporter, lists its templates in the loader's file
    table and reads one through `get_data`: from the archive on disk where the run reads it
    (`disk`) or the overlay leaves it untouched, and from the bytes the run's writes restore
    where the disk does not hold it yet (`restored`)."""
    data = _helper_archive(
        {
            "ra_tpl/__init__.py": (_TEMPLATES_INIT, zipfile.ZIP_STORED),
            "ra_tpl/templates/page.txt": (b"held\n", zipfile.ZIP_DEFLATED),
        }
    )

    module = _helper_import(tmp_path, data, "ra_tpl", form, monkeypatch)

    assert module.NAMES == ["ra_tpl/templates/page.txt"]
    assert module.PAGE == b"held\n"
    assert (tmp_path / "lib.zip").exists() is (form != "restored")


# A package that asks its own loader for other modules of its archive, as code holding a
# zipimporter can: one module's spec (`find_spec`) and the module made from it, and another
# loaded through the deprecated `load_module`.
_SIBLINGS_INIT = b"""\
import importlib.util
import warnings

loader = __spec__.loader
found = loader.find_spec("ra_sib_found")
SAME = found.loader is loader
found_origin = found.origin
sibling = importlib.util.module_from_spec(found)
found.loader.exec_module(sibling)
FOUND = sibling.VALUE
with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    loaded = loader.load_module("ra_sib_loaded")
loaded_from = (loaded.VALUE, loaded.__file__, loaded.__loader__ is loader)
"""


@pytest.mark.parametrize("form", ["disk", "untouched", "restored"])
def test_a_packages_loader_finds_and_loads_the_other_modules_of_the_archive_it_loads_from(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, form: str
) -> None:
    """`ra_sib`'s loader, asked for a spec of another module of its archive, gives one with
    itself as the loader, whose module runs; and it loads a third module through `load_module`:
    each from the archive on disk where the run reads it, and from the bytes the run's writes
    restore where the disk does not hold it yet."""
    data = _helper_archive(
        {
            "ra_sib/__init__.py": (_SIBLINGS_INIT, zipfile.ZIP_STORED),
            "ra_sib_found.py": (b"VALUE = 'found'\n", zipfile.ZIP_DEFLATED),
            "ra_sib_loaded.py": (b"VALUE = 'loaded'\n", zipfile.ZIP_STORED),
        }
    )
    archive = tmp_path / "lib.zip"
    monkeypatch.delitem(sys.modules, "ra_sib_loaded", raising=False)
    try:
        module = _helper_import(tmp_path, data, "ra_sib", form, monkeypatch)
    finally:
        sys.modules.pop("ra_sib_loaded", None)

    assert module.SAME is True
    assert module.found_origin == str(archive / "ra_sib_found.py")
    assert module.FOUND == "found"
    assert module.loaded_from == ("loaded", str(archive / "ra_sib_loaded.py"), True)


# A package that loads another module of its archive through its loader's deprecated
# `load_module`.
_WARNED_INIT = b'LOADED = __spec__.loader.load_module("ra_warn_loaded").VALUE\n'


@pytest.mark.parametrize("form", ["disk", "restored"])
def test_load_modules_warning_meets_a_filter_on_zipimport_in_the_run_and_a_prediction(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, form: str
) -> None:
    """`ra_warn`'s import calls its loader's `load_module`, whose deprecation warning a filter
    on module `zipimport` makes an error. zipimport's own loader, which the run uses where the
    disk holds the archive, raises it (`disk`), and so does a prediction's loader of the bytes the
    run's writes restore (`restored`): its warning is zipimport's own, given at zipimport's own
    place."""
    data = _helper_archive(
        {
            "ra_warn/__init__.py": (_WARNED_INIT, zipfile.ZIP_STORED),
            "ra_warn_loaded.py": (b"VALUE = 'loaded'\n", zipfile.ZIP_STORED),
        }
    )
    own = cast("types.FunctionType", vars(zipimport.zipimporter)["load_module"]).__code__
    monkeypatch.delitem(sys.modules, "ra_warn_loaded", raising=False)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            module = _helper_import(tmp_path, data, "ra_warn", form, monkeypatch)
        sys.modules.pop("ra_warn_loaded", None)
        with warnings.catch_warnings():
            warnings.filterwarnings("error", category=DeprecationWarning, module="zipimport")
            with pytest.raises(DeprecationWarning, match=r"load_module\(\) is deprecated"):
                _helper_import(tmp_path, data, "ra_warn", form, monkeypatch)
    finally:
        sys.modules.pop("ra_warn_loaded", None)

    assert module.LOADED == "loaded"
    (warned,) = [entry for entry in caught if entry.category is DeprecationWarning]
    assert warned.filename == own.co_filename
    assert warned.lineno in {line for _start, _end, line in own.co_lines()}


# A package that loads another module of its archive through its loader's deprecated
# `load_module`, with that call's warning silenced.
_SHAPED_INIT = b"""\
import warnings

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    LOADED = __spec__.loader.load_module("ra_shape_loaded").VALUE
"""


def _helper_load_asking_for_files(importer: object, fullname: str) -> object:
    """A program's own `zipimporter.load_module`, which asks its loader for a table other than
    `_get_files`."""
    return operator.attrgetter("_files")(importer)[fullname]


def _helper_load_refused_without_the_table(importer: object, fullname: str) -> object:
    """A program's own `zipimporter.load_module`, which refuses every load without looking the
    module up in its loader's file table."""
    del importer
    raise zipimport.ZipImportError(f"no {fullname!r} here", name=fullname)


_OWN_LOAD_MODULE = cast(
    "Callable[[object, str], object]", vars(zipimport.zipimporter)["load_module"]
)
_OWN_MODULE_CODE = cast("Callable[[object, str], object]", vars(zipimport)["_get_module_code"])


def _helper_kept_load_module(importer: object, fullname: str) -> object:
    """A program's own `zipimporter.load_module`, which hands each load to zipimport's."""
    return _OWN_LOAD_MODULE(importer, fullname)


def _helper_kept_module_code(importer: object, fullname: str) -> object:
    """A program's own `zipimport._get_module_code`, which hands each lookup to zipimport's."""
    return _OWN_MODULE_CODE(importer, fullname)


def _helper_module_code_found_elsewhere(importer: object, fullname: str) -> object:
    """A program's own `zipimport._get_module_code`, which finds `ra_shape_loaded`'s code outside
    the archive and hands each other lookup to zipimport's."""
    if fullname != "ra_shape_loaded":
        return _OWN_MODULE_CODE(importer, fullname)
    return compile("VALUE = 'elsewhere'\n", "<elsewhere>", "exec"), False, "<elsewhere>"


# Each zipimport a load meets: the attribute of zipimport or its loader replaced, by what, and
# the forms whose answer it compares. A load the prediction cannot model is compared in the
# prediction alone, which refuses it through a note (`_SHAPE_NOTES`).
_LOADS = [
    (None, None, ("disk", "restored"), "zipimport-as-it-stands"),
    (
        "zipimporter.load_module",
        _helper_load_asking_for_files,
        ("restored",),
        "asks-for-another-table",
    ),
    (
        "zipimporter.load_module",
        _helper_load_refused_without_the_table,
        ("restored",),
        "refuses-without-the-table",
    ),
    (
        "zipimporter.load_module",
        _helper_kept_load_module,
        ("disk", "restored"),
        "a-programs-load-module",
    ),
    ("_get_module_code", _helper_kept_module_code, ("disk", "restored"), "a-programs-lookup"),
    (
        "_get_module_code",
        _helper_module_code_found_elsewhere,
        ("disk", "restored"),
        "a-programs-lookup-finding-code-elsewhere",
    ),
]

# The reason a prediction notes for each load it cannot model, by the replacement that makes it
_SHAPE_NOTES: dict[object, str] = {
    _helper_load_asking_for_files: "asks its loader for '_files'",
    _helper_load_refused_without_the_table: "ends without looking the module up in its table",
}


@pytest.mark.parametrize(
    ("target", "replacement", "form"),
    [
        pytest.param(target, replacement, form, id=f"{name}-{form}")
        for target, replacement, forms, name in _LOADS
        for form in forms
    ],
)
def test_load_module_loads_as_the_runs_zipimport_does_or_is_refused_through_a_note(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    target: str | None,
    replacement: object,
    form: str,
) -> None:
    """`ra_shape`'s import loads `ra_shape_loaded` through its loader's deprecated `load_module`:
    zipimport's own loader of the archive on the disk, as the run imports it (`disk`), or the
    loader of the archive the run's writes restore (`restored`), which has zipimport's
    `load_module` and module lookup, a program's replacement of either included, run on an
    archive with no member. With zipimport as it stands, or a replacement that hands the load or
    the lookup to zipimport's, the module loads from the archive's bytes, and with a lookup that
    finds the code elsewhere it loads that code, in the prediction as in the run. Where the load
    asks the loader for something else, or ends without the loader's file table, the prediction
    notes the load unmodelled, naming the module and why, and refuses it before any code of it
    runs."""
    data = _helper_archive(
        {
            "ra_shape/__init__.py": (_SHAPED_INIT, zipfile.ZIP_STORED),
            "ra_shape_loaded.py": (b"VALUE = 'loaded'\n", zipfile.ZIP_STORED),
        }
    )
    if target == "zipimporter.load_module":
        monkeypatch.setattr(zipimport.zipimporter, "load_module", replacement)
    elif target is not None:
        monkeypatch.setattr(zipimport, target, replacement)
    notes = list[str]()
    monkeypatch.delitem(sys.modules, "ra_shape_loaded", raising=False)
    try:
        try:
            outcome = _helper_import(tmp_path, data, "ra_shape", form, monkeypatch, notes.append)
            answer = cast("str", vars(outcome)["LOADED"])
        except zipimport.ZipImportError:
            answer = "refused"
        loaded = "ra_shape_loaded" in sys.modules
    finally:
        sys.modules.pop("ra_shape_loaded", None)

    if replacement not in _SHAPE_NOTES:
        found = "elsewhere" if replacement is _helper_module_code_found_elsewhere else "loaded"
        assert (answer, loaded, notes) == (found, True, [])
        return
    (note,) = notes
    assert (answer, loaded) == ("refused", False)
    assert note.startswith("module 'ra_shape_loaded' loads through zipimport"), note
    assert _SHAPE_NOTES[replacement] in note, note


def _helper_module_code_falling_back(importer: object, fullname: str) -> object:
    """A program's own `zipimport._get_module_code`, which hands each lookup to zipimport's and
    gives code of its own where zipimport's finds nothing."""
    try:
        return _OWN_MODULE_CODE(importer, fullname)
    except zipimport.ZipImportError:
        return compile("VALUE = 'fallback'\n", "<fallback>", "exec"), False, "<fallback>"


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
    "lookup",
    [
        pytest.param(_helper_kept_module_code, id="handing-each-lookup-to-zipimports"),
        pytest.param(_helper_module_code_found_elsewhere, id="finding-the-code-elsewhere"),
        pytest.param(_helper_module_code_falling_back, id="falling-back-on-its-own-code"),
    ],
)
def test_a_programs_module_lookup_runs_for_each_import_as_in_the_run_or_is_refused_through_a_note(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    lookup: "Callable[[object, str], object]",
) -> None:
    """The program replaced zipimport's module lookup (`zipimport._get_module_code`) with
    `lookup`, which the run's zipimport calls as it finds `ra_shape_loaded` in lib.zip and as it
    loads it. A prediction's import of the archive the run's writes restore calls it as often, on
    an archive with no member: where `lookup` hands each lookup to zipimport's, the module loads
    from the archive's bytes, and where it finds the code elsewhere, the module runs that code,
    its file named as `lookup` names it, as in the run. Where `lookup` gives code of its own once
    zipimport's finds nothing in that archive, where the run's archive holds the module, the
    prediction notes the import unmodelled, naming the module and why, and refuses it."""
    data = _helper_archive({"ra_shape_loaded.py": (b"VALUE = 'loaded'\n", zipfile.ZIP_STORED)})
    answers = dict[str, tuple[object, ...]]()
    notes = dict[str, list[str]]()
    for form in ("restored", "disk"):
        root = tmp_path / form
        root.mkdir()
        asked = _AskedLookup(lookup)
        monkeypatch.setattr(zipimport, "_get_module_code", asked)
        noted = notes[form] = list[str]()
        try:
            module = _helper_import(root, data, "ra_shape_loaded", form, monkeypatch, noted.append)
            found = (vars(module)["VALUE"], str(module.__file__).removeprefix(f"{root}/"))
        except zipimport.ZipImportError:
            found = ("refused", None)
        finally:
            sys.modules.pop("ra_shape_loaded", None)
        answers[form] = (*found, asked.asked)

    ran = answers["disk"]
    assert notes["disk"] == []
    if lookup is not _helper_module_code_falling_back:
        assert (answers["restored"], notes["restored"]) == (ran, [])
        return
    assert ran == ("loaded", "lib.zip/ra_shape_loaded.py", ["ra_shape_loaded"] * 2)
    assert answers["restored"] == ("refused", None, ran[2])
    assert notes["restored"]
    for note in notes["restored"]:
        assert note.startswith("module 'ra_shape_loaded' is looked up through zipimport"), note
        assert "gives code without finding it in its loader's file table" in note, note


def _helper_path_to_another_member(importer: object, fullname: str) -> object:
    """A program's own `zipimport._get_module_path`, which looks every module up at `ra_other`."""
    del fullname
    return cast("str", operator.attrgetter("prefix")(importer)) + "ra_other"


_OWN_SEARCH_ORDER = cast("tuple[object, ...]", vars(zipimport)["_zip_searchorder"])
_OWN_MODULE_PATH = cast("Callable[[object, str], object]", vars(zipimport)["_get_module_path"])


@pytest.mark.parametrize(
    ("target", "replacement", "ran"),
    [
        pytest.param(
            "_zip_searchorder",
            _OWN_SEARCH_ORDER[::-1],
            "source",
            id="search-order-putting-source-first",
        ),
        pytest.param(
            "_get_module_path",
            _helper_path_to_another_member,
            "other",
            id="module-path-naming-another-member",
        ),
        pytest.param("_zip_searchorder", _OWN_SEARCH_ORDER, None, id="zipimports-own-search-order"),
        pytest.param("_get_module_path", _OWN_MODULE_PATH, None, id="zipimports-own-module-path"),
    ],
)
def test_a_zipimport_name_a_program_replaced_is_refused_through_a_note_where_the_run_differs(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    target: str,
    replacement: object,
    ran: str | None,
) -> None:
    """lib.zip holds `ra_judged` as source and as bytecode checked against that source, and
    another module `ra_other`. The program set zipimport's `target`, which its lookup and load
    read, to `replacement`. The run's import of `ra_judged` runs its bytecode with zipimport's
    own value, its source where the search order puts source first, and `ra_other`'s code where
    the module path names that member. A prediction's import of the archive the run's writes
    restore gives the run's answer where the value is zipimport's own; where the program
    replaced it, the prediction notes the import unmodelled, naming the module and the replaced
    name, and refuses it."""
    data = _helper_archive(
        {
            "ra_judged.py": (_SOURCE, zipfile.ZIP_STORED),
            "ra_judged.pyc": (_helper_pyc(_BYTECODE_SOURCE), zipfile.ZIP_STORED),
            "ra_other.py": (b"VALUE = 'other'\n", zipfile.ZIP_STORED),
        }
    )
    monkeypatch.setattr(zipimport, target, replacement)
    answers = dict[str, str]()
    notes = dict[str, list[str]]()
    for form in ("restored", "disk"):
        root = tmp_path / form
        root.mkdir()
        noted = notes[form] = list[str]()
        try:
            module = _helper_import(root, data, "ra_judged", form, monkeypatch, noted.append)
            answers[form] = cast("str", vars(module)["VALUE"])
        except zipimport.ZipImportError:
            answers[form] = "refused"
        finally:
            sys.modules.pop("ra_judged", None)

    assert notes["disk"] == []
    if ran is None:
        assert (answers, notes["restored"]) == ({"restored": "bytecode", "disk": "bytecode"}, [])
        return
    assert answers == {"restored": "refused", "disk": ran}
    assert notes["restored"]
    for note in notes["restored"]:
        assert note.startswith("module 'ra_judged' is looked up and loaded through zipimport"), note
        assert f"has its {target!r} replaced by the program" in note, note


# A package that puts source before bytecode in zipimport's search order, then loads another
# module of its archive through its loader's deprecated `load_module`, with that call's warning
# silenced.
_REORDERING_INIT = b"""\
import warnings
import zipimport

zipimport._zip_searchorder = zipimport._zip_searchorder[::-1]
with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    LOADED = __spec__.loader.load_module("ra_reordered").VALUE
"""


def test_a_zipimport_name_replaced_before_a_load_module_is_refused_through_a_note_as_the_run_differs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`ra_reorder`'s package code puts source before bytecode in zipimport's search order, then
    loads `ra_reordered`, held as source and as bytecode checked against that source, through its
    loader's deprecated `load_module`. The run loads its source; a prediction's load from the
    archive the run's writes restore notes the load unmodelled, naming the module and the
    replaced search order, and refuses it."""
    data = _helper_archive(
        {
            "ra_reorder/__init__.py": (_REORDERING_INIT, zipfile.ZIP_STORED),
            "ra_reordered.py": (_SOURCE, zipfile.ZIP_STORED),
            "ra_reordered.pyc": (_helper_pyc(_BYTECODE_SOURCE), zipfile.ZIP_STORED),
        }
    )
    answers = dict[str, str]()
    notes = dict[str, list[str]]()
    for form in ("restored", "disk"):
        monkeypatch.setattr(zipimport, "_zip_searchorder", _OWN_SEARCH_ORDER)
        root = tmp_path / form
        root.mkdir()
        noted = notes[form] = list[str]()
        try:
            module = _helper_import(root, data, "ra_reorder", form, monkeypatch, noted.append)
            answers[form] = cast("str", vars(module)["LOADED"])
        except zipimport.ZipImportError:
            answers[form] = "refused"
        finally:
            sys.modules.pop("ra_reorder", None)
            sys.modules.pop("ra_reordered", None)

    assert (answers, notes["disk"]) == ({"restored": "refused", "disk": "source"}, [])
    (note,) = notes["restored"]
    assert note.startswith("module 'ra_reordered' is looked up and loaded through zipimport"), note
    assert "has its '_zip_searchorder' replaced by the program" in note, note


def _helper_replaced_get_data(loader: object, pathname: str) -> bytes:
    """A program's own `zipimporter.get_data`, which gives the same bytes for every path."""
    del loader, pathname
    return b"replaced"


# A package that reads its resource data.txt through its loader's `get_data`
_DATA_INIT = b"DATA = __loader__.get_data(__file__.rpartition('/')[0] + '/data.txt')\n"
_OWN_GET_DATA = cast("Callable[[object, str], bytes]", vars(zipimport.zipimporter)["get_data"])


@pytest.mark.parametrize(
    ("replacement", "ran"),
    [
        pytest.param(_helper_replaced_get_data, b"replaced", id="get-data-of-the-programs-own"),
        pytest.param(_OWN_GET_DATA, None, id="zipimports-own-get-data"),
    ],
)
def test_a_zipimporter_method_a_program_replaced_is_refused_through_a_note_where_the_run_differs(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    replacement: "Callable[[object, str], bytes]",
    ran: bytes | None,
) -> None:
    """The package `ra_data` reads its resource data.txt, which holds `stored`, through its
    loader's `get_data`, a method of zipimport's loader (`zipimporter`) the program set to
    `replacement`. The run's import reads what the replacement gives where the program replaced
    the method, and data.txt with zipimport's own. A prediction's import of the archive the run's
    writes restore gives the run's answer where the method is zipimport's own; where the program
    replaced it, the prediction notes the import unmodelled, naming the module and the replaced
    method, and refuses it."""
    data = _helper_archive(
        {
            "ra_data/__init__.py": (_DATA_INIT, zipfile.ZIP_STORED),
            "ra_data/data.txt": (b"stored", zipfile.ZIP_STORED),
        }
    )
    monkeypatch.setattr(zipimport.zipimporter, "get_data", replacement)
    answers = dict[str, object]()
    notes = dict[str, list[str]]()
    for form in ("restored", "disk"):
        root = tmp_path / form
        root.mkdir()
        noted = notes[form] = list[str]()
        try:
            module = _helper_import(root, data, "ra_data", form, monkeypatch, noted.append)
            answers[form] = vars(module)["DATA"]
        except zipimport.ZipImportError:
            answers[form] = "refused"
        finally:
            sys.modules.pop("ra_data", None)

    assert notes["disk"] == []
    if ran is None:
        assert (answers, notes["restored"]) == ({"restored": b"stored", "disk": b"stored"}, [])
        return
    assert answers == {"restored": "refused", "disk": ran}
    assert notes["restored"]
    for note in notes["restored"]:
        assert note.startswith("module 'ra_data' is looked up and loaded through zipimport"), note
        assert "has its 'zipimporter.get_data' replaced by the program" in note, note


def _helper_resource_archive(value: str, inside: str) -> bytes:
    """An archive holding, below `inside`, the package `ra_relp`, whose `VALUE` is `value`, and
    its resource data.txt, which holds `value`."""
    package = f"{inside}/ra_relp" if inside else "ra_relp"
    return _helper_archive(
        {
            f"{package}/__init__.py": (f"VALUE = {value!r}\n".encode(), zipfile.ZIP_STORED),
            f"{package}/data.txt": (value.encode(), zipfile.ZIP_STORED),
        }
    )


@pytest.mark.parametrize("inside", ["", "sub"])
def test_a_relative_search_entry_names_and_reads_the_archive_as_the_runs_import_does(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, inside: str
) -> None:
    """The search path entry lib.zip, or lib.zip/sub, is relative to the working directory, where
    lib.zip holds the package `ra_relp` and its resource data.txt, and a stage restores lib.zip
    with other bytes. The run's import of `ra_relp`, working in that directory as its worker
    does, names the module's file and its loader's archive and prefix relative, as zipimport's
    path hook takes them from the entry; its loader's `get_data` of data.txt beside that file and
    its resource reader read data.txt as restored. So does a prediction's import there, through
    its overlay, from the bytes the restore leaves, not from the archive that stands before the
    run."""
    data = _helper_resource_archive("after", inside)
    entry = f"lib.zip/{inside}" if inside else "lib.zip"
    held = cast("dict[str, object]", vars(zipimport)["_zip_directory_cache"])
    named = dict[str, tuple[object, ...]]()
    for form in ("restored", "disk"):
        root = tmp_path / form
        root.mkdir()
        if form == "restored":
            (root / "lib.zip").write_bytes(_helper_resource_archive("before", inside))
        monkeypatch.chdir(root)
        # zipimport keys its directories by the path as spelled, so the relative lib.zip of one
        # working directory would be read again from another's
        monkeypatch.setattr(zipimport, "_zip_directory_cache", dict(held))
        monkeypatch.setattr(
            sys,
            "path_importer_cache",
            {key: finder for key, finder in sys.path_importer_cache.items() if key != entry},
        )
        try:
            module = _helper_import(root, data, "ra_relp", form, monkeypatch, entry=entry)
            loader = cast("zipimport.zipimporter", module.__loader__)
            beside = os.path.join(os.path.dirname(str(module.__file__)), "data.txt")
            resource = importlib.resources.files(module).joinpath("data.txt").read_bytes()
            named[form] = (
                vars(module)["VALUE"],
                module.__file__,
                loader.archive,
                loader.prefix,
                loader.get_data(beside),
                resource,
            )
        finally:
            sys.modules.pop("ra_relp", None)

    assert named["disk"] == (
        "after",
        f"{entry}/ra_relp/__init__.py",
        "lib.zip",
        f"{inside}/" if inside else "",
        b"after",
        b"after",
    )
    assert named["restored"] == named["disk"]


# A package that loads a module a program seeded in sys.modules through its loader's deprecated
# `load_module`, with that call's warning silenced.
_SEEDED_INIT = b"""\
import warnings

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    LOADED = __spec__.loader.load_module("ra_seeded_loaded").VALUE
"""


def _helper_refused_attribute(name: str) -> object:
    raise LookupError(f"seeded {name}")


@pytest.mark.parametrize("form", ["disk", "restored"])
def test_load_module_asks_a_seeded_module_for_its_builtins_as_zipimport_does(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, form: str
) -> None:
    """`ra_seed`'s import loads `ra_seeded_loaded` through its loader's deprecated `load_module`,
    where the program seeded `sys.modules` with a module of that name whose `__getattr__` raises.
    zipimport's own loader, which the run uses where the disk holds the archive, asks that module
    whether it holds `__builtins__` (`hasattr`), so its `__getattr__` runs and the load raises,
    and so does a prediction's loader of the bytes the run's writes restore."""
    data = _helper_archive(
        {
            "ra_seed/__init__.py": (_SEEDED_INIT, zipfile.ZIP_STORED),
            "ra_seeded_loaded.py": (b"VALUE = 'loaded'\n", zipfile.ZIP_STORED),
        }
    )
    seeded = types.ModuleType("ra_seeded_loaded")
    vars(seeded)["__getattr__"] = _helper_refused_attribute
    monkeypatch.setitem(sys.modules, "ra_seeded_loaded", seeded)

    with pytest.raises(LookupError, match="seeded __builtins__"):
        _helper_import(tmp_path, data, "ra_seed", form, monkeypatch)
    assert "ra_seeded_loaded" not in sys.modules


@pytest.mark.skipif(os.geteuid() == 0, reason="root searches a directory whatever its mode")
@pytest.mark.parametrize("records", ["run", "prediction"])
def test_a_held_archive_finder_whose_archive_cannot_be_reached_finds_nothing_as_it_does(
    tmp_path: pathlib.Path, records: str
) -> None:
    """Startup holds zipimport's finder of locked/lib.zip for the search path entry `entry`, a
    directory holding another `ra_held.py`, and no path hook makes that finder for `entry`;
    locked cannot be searched. The held finder, its directory of the archive dropped, finds
    nothing, and so does the lookup through the entry's finder with no records, as the run's
    child makes it, and with a prediction's record of a removal elsewhere. Each fact that
    lookup records gives, asked again, the answer it recorded (`Overlay.fact`)."""
    root = tmp_path.resolve()
    locked = root / "locked"
    locked.mkdir()
    archive = locked / "lib.zip"
    archive.write_bytes(_helper_archive({"ra_held.py": (b"VALUE = 'held'\n", zipfile.ZIP_STORED)}))
    entry = root / "entry"
    entry.mkdir()
    (entry / "ra_held.py").write_text("VALUE = 'entry'\n")
    held = zipimport.zipimporter(str(archive))
    locked.chmod(0)
    written = {} if records == "run" else {str(root / "gone"): restored_records.record(0)}
    facts = restored_rows._Facts()
    overlay = restored_load.Overlay(
        restored_records.RecordsBackend(written, path_walk),
        path_walk,
        restored_archive,
        observe=facts,
    )

    found = overlay.entry_spec(str(entry), "ra_held", held)
    held.invalidate_caches()

    assert (found, held.find_spec("ra_held")) == (None, None)
    assert facts
    assert {key: overlay.fact(*key) for key in facts} == facts


@pytest.mark.parametrize("through", ["child", "parent"])
@pytest.mark.parametrize("inside", ["", "sub"])
@pytest.mark.parametrize("write", ["same-bytes", "changed-bytes", "removed", "directory"])
def test_each_fact_a_held_archive_finders_lookup_records_answers_again_as_recorded(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, through: str, inside: str, write: str
) -> None:
    """Startup holds zipimport's finder of lib.zip, or of its directory sub, for the search path
    entry `entry`, and no path hook makes that finder for `entry`. Once a stage restores lib.zip,
    removes it or makes it a directory, the run's lookup of `vr_held`, through the parent's view
    or a child's records, records the facts it reads (as in
    `test_restored_load.test_a_held_archive_finder_no_hook_makes_reads_the_archive_the_writes_leave`),
    and each, asked again (`view_finder.lookup_fact`, `Overlay.fact`), gives the answer it
    recorded."""
    root = tmp_path.resolve()
    archive = root / "lib.zip"
    archive.write_bytes(restored_rows._helper_held_module_archive("before"))
    entry = root / "entry"
    entry.mkdir()
    (entry / "vr_held.py").write_text("VALUE = 'entry'\n")
    started = dict(sys.path_importer_cache)
    started[str(entry)] = zipimport.zipimporter(str(archive / inside))
    _, run_write = restored_rows._helper_archive_writes(root, write)
    run_write()
    monkeypatch.setattr(sys, "path_importer_cache", started)
    importlib.invalidate_caches()
    facts = restored_rows._Facts()
    if through == "parent":
        reads = view_finder.overlay(None, facts)
    else:
        reads = restored_rows._helper_overlay({}, facts)

    restored_rows._helper_path_answer(reads, str(entry))

    assert facts
    asked = {
        (op, key): view_finder.lookup_fact(op, key, None)
        if op in fingerprint._LOOKUP_FACTS
        else reads.fact(op, key)
        for op, key in facts
    }
    assert asked == facts


@pytest.mark.parametrize("form", ["disk", "restored"])
def test_invalidating_a_restored_archives_loader_leaves_zipimports_directories_as_they_are(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, form: str
) -> None:
    """`ra_inv`'s import invalidates its loader's caches. zipimport's own loader drops the
    process-wide directory it read of the archive's path, read again from that file (`disk`).
    The bytes a restore leaves are what the run's disk holds there, so a restored archive's
    loader leaves that directory as it stands, here one of other bytes (`restored`)."""
    data = _helper_archive(
        {"ra_inv/__init__.py": (b"__spec__.loader.invalidate_caches()\n", zipfile.ZIP_STORED)}
    )
    monkeypatch.setattr(
        zipimport, "_zip_directory_cache", dict(vars(zipimport)["_zip_directory_cache"])
    )
    directories = cast("dict[str, object]", vars(zipimport)["_zip_directory_cache"])
    stale = dict[str, object]()
    if form == "restored":
        directories[str(tmp_path / "lib.zip")] = stale

    _helper_import(tmp_path, data, "ra_inv", form, monkeypatch)

    assert directories.get(str(tmp_path / "lib.zip")) is (None if form == "disk" else stale)


def test_source_inspection_uses_zipimports_sibling_source_when_bytecode_runs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = b"import inspect\ndef value():\n    return 'source'\n"
    executed = (
        b"import inspect\ndef value():\n    return 'bytecode'\nSOURCE = inspect.getsource(value)\n"
    )
    header = bytes(4) + _MTIME.to_bytes(4, "little") + len(source).to_bytes(4, "little")
    code = compile(executed, str(tmp_path / "lib.zip" / "ra_inspect.py"), "exec")
    data = _helper_archive(
        {
            "ra_inspect.py": (source, zipfile.ZIP_DEFLATED),
            "ra_inspect.pyc": (
                importlib.util.MAGIC_NUMBER + header + marshal.dumps(code),
                zipfile.ZIP_STORED,
            ),
        }
    )
    disk = tmp_path / "oracle.zip"
    disk.write_bytes(data)
    oracle = zipimport.zipimporter(str(disk))
    try:
        expected = oracle.get_source("ra_inspect")
        expected_filename = oracle.get_filename("ra_inspect")
    finally:
        oracle.invalidate_caches()
    module = _helper_import(tmp_path, data, "ra_inspect", "restored", monkeypatch)

    assert expected == source.decode()
    assert expected_filename == str(disk / "ra_inspect.pyc")
    assert module.SOURCE == "def value():\n    return 'source'\n"
    assert module.value() == "bytecode"
    assert not (tmp_path / "lib.zip").exists()


def test_get_code_and_execution_keep_the_selected_bytecode_but_source_matches_zipimport(
    tmp_path: pathlib.Path,
) -> None:
    data = _helper_archive(
        {
            "ra_selected.py": (_SOURCE, zipfile.ZIP_STORED),
            "ra_selected.pyc": (_helper_pyc(_BYTECODE_SOURCE), zipfile.ZIP_STORED),
        }
    )
    disk = tmp_path / "oracle.zip"
    disk.write_bytes(data)
    oracle = zipimport.zipimporter(str(disk))
    try:
        expected_source = oracle.get_source("ra_selected")
        expected_code = oracle.get_code("ra_selected")
    finally:
        oracle.invalidate_caches()
    found = restored_archive.spec(data, str(tmp_path / "lib.zip"), "", "ra_selected")
    assert found is not None and isinstance(found.loader, restored_archive.Loader)

    code = found.loader.get_code("ra_selected")
    module = importlib.util.module_from_spec(found)
    found.loader.exec_module(module)

    assert module.VALUE == "bytecode"
    assert code is found.loader.get_code("ra_selected")
    assert found.loader.get_source("ra_selected") == expected_source == _SOURCE.decode()
    assert expected_code is not None and code.co_code == expected_code.co_code
    assert not (tmp_path / "lib.zip").exists()
    with pytest.raises(zipimport.ZipImportError, match="can't find module 'other_name'"):
        found.loader.get_code("other_name")


def _helper_bootstrap_import(
    name: str,
    globals: "Mapping[str, object] | None" = None,
    locals: "Mapping[str, object] | None" = None,
    fromlist: tuple[str, ...] = (),
    level: int = 0,
) -> types.ModuleType:
    assert name == "sys", f"archive bootstrap imported {name}"
    return sys


def test_loading_the_child_helper_imports_only_sys() -> None:
    assert restored_archive.__file__ is not None
    source = pathlib.Path(restored_archive.__file__).read_bytes()
    namespace = {
        "__name__": "restored_archive_child",
        "__builtins__": {
            **vars(builtins),
            "__import__": _helper_bootstrap_import,
        },
    }
    before = set(sys.modules)

    exec(compile(source, restored_archive.__file__, "exec"), namespace)

    assert set(sys.modules) == before
    assert callable(namespace["spec"])


@pytest.mark.parametrize(
    ("members", "expected_added", "value"),
    [
        pytest.param(
            {"ra_imports.py": (_SOURCE, zipfile.ZIP_STORED)},
            set[str](),
            "source",
            id="stored-source",
        ),
        pytest.param(
            {"ra_imports.py": (_SOURCE, zipfile.ZIP_DEFLATED)},
            {"zlib"},
            "source",
            id="deflated-source",
        ),
        pytest.param(
            {
                "ra_imports.py": (_SOURCE, zipfile.ZIP_STORED),
                "ra_imports.pyc": (_helper_pyc(_BYTECODE_SOURCE), zipfile.ZIP_STORED),
            },
            set[str](),
            "bytecode",
            id="timestamp-bytecode",
        ),
        pytest.param(
            {
                "ra_imports.py": (_SOURCE, zipfile.ZIP_STORED),
                "ra_imports.pyc": (_helper_pyc(_SOURCE, hashed=True), zipfile.ZIP_STORED),
            },
            set[str](),
            "source",
            id="checked-hash-bytecode",
        ),
    ],
)
def test_archive_lookup_adds_only_the_modules_zipimport_adds(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    members: dict[str, tuple[bytes, int]],
    expected_added: set[str],
    value: str,
) -> None:
    data = _helper_archive(members)
    disk = tmp_path / "oracle.zip"
    disk.write_bytes(data)
    finder = zipimport.zipimporter(str(disk))
    # These modules are shadowable on a child's path; cached imports must not hide a difference.
    with monkeypatch.context() as oracle_state:
        oracle_state.delitem(sys.modules, "zlib", raising=False)
        oracle_state.delitem(sys.modules, "struct", raising=False)
        oracle_state.delitem(sys.modules, "_struct", raising=False)
        oracle_state.delitem(sys.modules, "encodings.cp437", raising=False)
        before = set(sys.modules)
        expected = finder.get_code("ra_imports")
        oracle_added = set(sys.modules) - before
    finder.invalidate_caches()
    with monkeypatch.context() as memory_state:
        memory_state.delitem(sys.modules, "zlib", raising=False)
        memory_state.delitem(sys.modules, "struct", raising=False)
        memory_state.delitem(sys.modules, "_struct", raising=False)
        memory_state.delitem(sys.modules, "encodings.cp437", raising=False)
        before = set(sys.modules)
        found = restored_archive.spec(data, str(tmp_path / "lib.zip"), "", "ra_imports")
        memory_added = set(sys.modules) - before
        assert found is not None and isinstance(found.loader, restored_archive.Loader)
        code = found.loader.get_code("ra_imports")
    assert oracle_added == memory_added == expected_added
    assert expected is not None and expected.co_code == code.co_code
    namespace = dict[str, object]()
    exec(code, namespace)
    assert namespace["VALUE"] == value


@pytest.mark.parametrize("compression", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
@pytest.mark.parametrize("prefix", [b"", b"executable-prefix\n"])
@pytest.mark.parametrize("inside", ["", "sub"], ids=["archive-root", "archive-subdirectory"])
def test_an_archives_table_and_member_reads_are_zipimports(
    tmp_path: pathlib.Path, compression: int, prefix: bytes, inside: str
) -> None:
    member_prefix = inside + "/" if inside else ""
    data = prefix + _helper_archive(
        {
            member_prefix + "observed.py": (_SOURCE, compression),
            member_prefix + "empty/": (b"", zipfile.ZIP_STORED),
        }
    )
    archive = tmp_path / "observed.zip"
    archive.write_bytes(data)
    native = zipimport.zipimporter(str(archive / inside))
    files = cast("dict[str, tuple[object, ...]]", vars(type(native))["_get_files"](native))
    members = restored_archive.table(restored_archive.reads_of(data), len(data))
    found = restored_archive.spec(data, str(archive), inside, "observed")

    assert members is not None
    assert {name: tuple(member.values()) for name, member in members.items()} == {
        name: entry[1:] for name, entry in files.items()
    }
    assert found is not None and isinstance(found.loader, restored_archive.Loader)
    assert isinstance(found.loader, zipimport.zipimporter)
    assert (found.loader.archive, found.loader.prefix) == (native.archive, native.prefix)
    assert vars(type(found.loader))["_get_files"](found.loader) == files
    for name in files:
        assert found.loader.get_data(f"{archive}/{name}") == native.get_data(name)


def test_a_loaders_resource_readers_read_the_archive_it_parsed_once(
    mocker: "MockerFixture",
) -> None:
    """Each resource reader a loader gives reads the archive's directory the loader parsed the
    first time, not again for each reader."""
    data = _helper_archive(
        {
            "ra_res/__init__.py": (b"", zipfile.ZIP_STORED),
            "ra_res/data.txt": (b"held\n", zipfile.ZIP_STORED),
        }
    )
    found = restored_archive.spec(data, "/vr/lib.zip", "", "ra_res")
    assert found is not None and isinstance(found.loader, restored_archive.Loader)
    loader = found.loader
    parsed = mocker.spy(zipfile.ZipFile, "__init__")

    texts = [
        loader.get_resource_reader("ra_res").files().joinpath("data.txt").read_bytes()
        for _ in range(2)
    ]

    assert texts == [b"held\n", b"held\n"]
    assert parsed.call_count == 1


def test_a_childs_lookup_in_an_untouched_archive_reads_no_directory_of_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """A child imports `ra_whole.one` from `lib.zip`, which the run's writes leave untouched,
    through zipimport's own finder and loader, which read the archive's directory themselves:
    the child records the answer of the archive's bytes, read once, and reads no directory."""
    data = _helper_archive(
        {
            "ra_whole/__init__.py": (b"", zipfile.ZIP_STORED),
            "ra_whole/one.py": (b"VALUE = 'one'\n", zipfile.ZIP_STORED),
        }
    )
    archive = tmp_path / "lib.zip"
    archive.write_bytes(data)
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    monkeypatch.syspath_prepend(str(archive))
    for name in ("ra_whole", "ra_whole.one"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    tables = mocker.spy(restored_archive, "table")
    reads = mocker.spy(restored_records.RecordsBackend, "read_bytes")
    facts = dict[tuple[str, str], object]()

    def observe(op: str, key: str, answer: object) -> None:
        facts.setdefault((op, key), answer)

    overlay = restored_load.Overlay(
        restored_records.RecordsBackend({}, path_walk), path_walk, restored_archive, observe=observe
    )
    overlay.install(importlib.machinery.PathFinder)
    try:
        module = importlib.import_module("ra_whole.one")
    finally:
        overlay.close()
        for name in ("ra_whole.one", "ra_whole"):
            sys.modules.pop(name, None)

    assert module.VALUE == "one"
    assert module.__spec__ is not None and type(module.__spec__.loader) is zipimport.zipimporter
    assert facts[("bytes", str(archive))] == data
    assert [call.args[1] for call in reads.call_args_list] == [str(archive)]
    assert tables.call_count == 0


def test_a_held_lookup_then_a_hooked_one_read_an_untouched_archive_once(
    tmp_path: pathlib.Path, mocker: "MockerFixture"
) -> None:
    """One lookup of a child asks zipimport's own finder held for `lib.zip`, which the run's
    writes leave untouched; a later one, with no finder held, makes the finder a worker's path
    hooks make, which reads the archive's directory. The archive is read once, its directory
    once, and the later lookup finds the module."""
    data = _helper_archive({"ra_twice.py": (b"VALUE = 1\n", zipfile.ZIP_STORED)})
    archive = tmp_path / "lib.zip"
    archive.write_bytes(data)
    tables = mocker.spy(restored_archive, "table")
    reads = mocker.spy(restored_records.RecordsBackend, "read_bytes")
    overlay = restored_load.Overlay(
        restored_records.RecordsBackend({}, path_walk),
        path_walk,
        restored_archive,
        observe=lambda _op, _key, _answer: None,
    )

    held = overlay.entry_spec(str(archive), "ra_twice", zipimport.zipimporter(str(archive)))
    hooked = overlay.entry_spec(str(archive), "ra_twice", None)

    assert held is not None and hooked is not None
    assert hooked.origin == str(archive / "ra_twice.py")
    assert [call.args[1] for call in reads.call_args_list] == [str(archive)]
    assert tables.call_count == 1
