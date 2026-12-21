import builtins
import importlib
import importlib.machinery
import importlib.util
import io
import marshal
import pathlib
import sys
import time
import types
import zipfile
import zipimport
import zlib
from typing import TYPE_CHECKING, cast

import pytest
import xxhash

from pivot import path_walk, restored_archive, restored_load, restored_records

if TYPE_CHECKING:
    from collections.abc import Mapping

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
) -> types.ModuleType:
    archive = root / "lib.zip"
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    monkeypatch.syspath_prepend(str(archive))
    top = name.partition(".")[0]
    for key in tuple(sys.modules):
        if key == top or key.startswith(top + "."):
            monkeypatch.delitem(sys.modules, key)
    overlay: restored_load.Overlay | None = None
    if form == "disk":
        archive.write_bytes(data)
    else:
        digest = xxhash.xxh64(data).hexdigest()
        held = root / "objects" / digest
        held.parent.mkdir(parents=True, exist_ok=True)
        held.write_bytes(data)
        payload = restored_records.file_payload(digest, str(held))
        overlay = restored_load.Overlay(
            restored_records.RecordsBackend(
                {str(archive): restored_records.record(0o100444, payload)}, path_walk
            ),
            path_walk,
            restored_archive,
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
    with pytest.raises(ImportError, match="cannot handle other_name"):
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
    members = restored_archive.table(data)
    found = restored_archive.spec(data, str(archive), inside, "observed")

    assert members is not None
    assert {name: tuple(member.values()) for name, member in members.items()} == {
        name: entry[1:] for name, entry in files.items()
    }
    assert found is not None and isinstance(found.loader, restored_archive.Loader)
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
