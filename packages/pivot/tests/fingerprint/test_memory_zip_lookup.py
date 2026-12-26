import importlib.machinery
import importlib.util
import io
import marshal
import pathlib
import time
import zipfile
import zipimport
import zlib

import pytest

from pivot import restored_archive

# The time of each member of an archive below, and that of its source as a bytecode header holds it
_TIME = (2020, 1, 2, 3, 4, 6)
_MTIME = int(time.mktime((*_TIME, -1, -1, -1)))
_SOURCE = b"VALUE = 1\n"
_LOCAL = b"PK\x03\x04"
_CENTRAL = b"PK\x01\x02"
_END = b"PK\x05\x06"
_WRONG_CRC = (zlib.crc32(_SOURCE) ^ 0xFFFFFFFF).to_bytes(4, "little")


def _helper_archive(members: dict[str, tuple[bytes, int]]) -> bytes:
    """A zip archive zipfile writes, holding each member `name: (data, compression method)`, each
    stamped `_TIME`; its bytes."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, (data, compression) in members.items():
            archive.writestr(zipfile.ZipInfo(name, _TIME), data, compress_type=compression)
    return buffer.getvalue()


def _helper_patched(data: bytes, *patches: tuple[bytes, int, bytes]) -> bytes:
    """`data` with each patch `(signature, offset, value)` applied: `value` written `offset` bytes
    after the first `signature` in it."""
    patched = bytearray(data)
    for signature, offset, value in patches:
        at = patched.index(signature) + offset
        patched[at : at + len(value)] = value
    return bytes(patched)


def _helper_pyc(source: bytes, *, hashed: bool = False) -> bytes:
    """The bytecode of `source`, as `py_compile` writes it: a timestamp header naming `_TIME` and
    the source's size, or, `hashed`, a hash-based one whose source is checked."""
    if hashed:
        header = (0b11).to_bytes(4, "little") + importlib.util.source_hash(source)
    else:
        header = (
            (0).to_bytes(4, "little")
            + _MTIME.to_bytes(4, "little")
            + len(source).to_bytes(4, "little")
        )
    code = marshal.dumps(compile(source, "<archive>", "exec"))
    return importlib.util.MAGIC_NUMBER + header + code


# A stored member whose local and central CRC agree with each other, not with its contents
_STORED_WRONG_CRC = _helper_patched(
    _helper_archive({"zl_r.py": (_SOURCE, zipfile.ZIP_STORED)}),
    (_LOCAL, 14, _WRONG_CRC),
    (_CENTRAL, 16, _WRONG_CRC),
)


def _helper_found(
    spec: importlib.machinery.ModuleSpec | None, archive: pathlib.Path
) -> tuple[object, ...]:
    """What a lookup that answers `spec` shows, each location named under `archive` alike."""
    if spec is None:
        return ("none",)
    locations = spec.submodule_search_locations
    return (
        "found",
        None if spec.origin is None else spec.origin.replace(str(archive), "<archive>"),
        spec.loader is None,
        spec.has_location,
        None
        if locations is None
        else [location.replace(str(archive), "<archive>") for location in locations],
    )


def _helper_raised(error: Exception, archive: pathlib.Path) -> tuple[object, ...]:
    """What a lookup that raises `error` shows, its message naming `archive` alike."""
    return ("raised", type(error).__name__, str(error).replace(str(archive), "<archive>"))


def _helper_zipimport_answer(archive: pathlib.Path, name: str) -> tuple[object, ...]:
    """What CPython's zipimport answers for module `name` in the archive file `archive`, as the
    path hook of a run that has it on `sys.path` asks it: no finder, so nothing found, where
    zipimport takes the file for no archive; else its finder's spec, or what either raises. The
    zipimport cache entry the finder makes is dropped."""
    try:
        finder = zipimport.zipimporter(str(archive))
    except zipimport.ZipImportError:
        return ("none",)
    except Exception as error:  # noqa: BLE001 - the error is the answer compared
        return _helper_raised(error, archive)
    try:
        return _helper_found(finder.find_spec(name), archive)
    except Exception as error:  # noqa: BLE001 - the error is the answer compared
        return _helper_raised(error, archive)
    finally:
        finder.invalidate_caches()


def _helper_memory_answer(root: pathlib.Path, data: bytes, name: str) -> tuple[object, ...]:
    """The shared parent/child archive lookup over the bytes a download supplies."""
    entry = root / "search" / "lib.zip"
    try:
        spec = restored_archive.spec(data, str(entry), "", name)
    except Exception as error:  # noqa: BLE001 - the error is the answer compared
        return _helper_raised(error, entry)
    return _helper_found(spec, entry)


@pytest.mark.parametrize(
    ("data", "name", "zipimport_gives"),
    [
        pytest.param(
            _helper_archive({"zl_s.py": (_SOURCE, zipfile.ZIP_STORED)}),
            "zl_s",
            ("found", "<archive>/zl_s.py"),
            id="stored-source",
        ),
        pytest.param(
            _helper_archive({"zl_d.py": (_SOURCE, zipfile.ZIP_DEFLATED)}),
            "zl_d",
            ("found", "<archive>/zl_d.py"),
            id="deflated-source",
        ),
        pytest.param(
            _helper_archive({"zl_p/__init__.py": (_SOURCE, zipfile.ZIP_DEFLATED)}),
            "zl_p",
            ("found", "<archive>/zl_p/__init__.py"),
            id="deflated-package",
        ),
        pytest.param(
            _helper_archive(
                {
                    "zl_c.py": (_SOURCE, zipfile.ZIP_DEFLATED),
                    "zl_c.pyc": (_helper_pyc(_SOURCE), zipfile.ZIP_DEFLATED),
                }
            ),
            "zl_c",
            ("found", "<archive>/zl_c.pyc"),
            id="deflated-bytecode-of-its-source",
        ),
        pytest.param(
            b"#!/usr/bin/env python3\n"
            + _helper_archive({"zl_x.py": (_SOURCE, zipfile.ZIP_DEFLATED)}),
            "zl_x",
            ("found", "<archive>/zl_x.py"),
            id="bytes-before-the-archive",
        ),
        pytest.param(
            _STORED_WRONG_CRC,
            "zl_r",
            ("found", "<archive>/zl_r.py"),
            id="stored-source-with-a-wrong-crc",
        ),
        pytest.param(
            _helper_patched(
                _helper_archive({"zl_q.py": (_SOURCE, zipfile.ZIP_DEFLATED)}),
                (_LOCAL, 14, _WRONG_CRC),
                (_CENTRAL, 16, _WRONG_CRC),
            ),
            "zl_q",
            ("found", "<archive>/zl_q.py"),
            id="deflated-source-with-a-wrong-crc",
        ),
        pytest.param(
            _helper_archive({"zl_b.py": (_SOURCE, zipfile.ZIP_BZIP2)}),
            "zl_b",
            ("raised", "error"),
            id="bzip2-source",
        ),
        pytest.param(
            _helper_archive({"zl_z.py": (_SOURCE, zipfile.ZIP_LZMA)}),
            "zl_z",
            ("raised", "error"),
            id="lzma-source",
        ),
        pytest.param(
            _helper_archive(
                {
                    "zl_bc.py": (_SOURCE, zipfile.ZIP_STORED),
                    "zl_bc.pyc": (_helper_pyc(_SOURCE), zipfile.ZIP_BZIP2),
                }
            ),
            "zl_bc",
            ("raised", "error"),
            id="bzip2-bytecode-before-its-source",
        ),
        pytest.param(
            _helper_archive(
                {
                    "zl_h.py": (_SOURCE, zipfile.ZIP_BZIP2),
                    "zl_h.pyc": (_helper_pyc(_SOURCE, hashed=True), zipfile.ZIP_STORED),
                }
            ),
            "zl_h",
            ("raised", "error"),
            id="checked-hash-bytecode-of-a-bzip2-source",
        ),
        pytest.param(
            _helper_patched(
                _helper_archive({"zl_l.py": (_SOURCE, zipfile.ZIP_STORED)}),
                (_CENTRAL, 20, (1 << 20).to_bytes(4, "little")),
            ),
            "zl_l",
            ("raised", "OSError"),
            id="member-data-cut-short",
        ),
        pytest.param(
            _helper_patched(
                _helper_archive({"zl_n.py": (_SOURCE, zipfile.ZIP_STORED)}), (_LOCAL, 3, b"\x00")
            ),
            "zl_n",
            ("found", "<unknown>"),
            id="no-local-header-at-the-member",
        ),
        pytest.param(
            _helper_archive(
                {"zl_e.pyc": (importlib.util.MAGIC_NUMBER + bytes(4), zipfile.ZIP_STORED)}
            ),
            "zl_e",
            ("raised", "EOFError"),
            id="bytecode-header-cut-short",
        ),
        pytest.param(
            _helper_archive(
                {
                    "zl_t.pyc": (
                        importlib.util.MAGIC_NUMBER + bytes(12) + marshal.dumps(1),
                        zipfile.ZIP_STORED,
                    )
                }
            ),
            "zl_t",
            ("raised", "TypeError"),
            id="bytecode-of-no-code-object",
        ),
        pytest.param(
            _helper_archive({"zl_y.py": (b"def (\n", zipfile.ZIP_DEFLATED)}),
            "zl_y",
            ("raised", "SyntaxError"),
            id="source-that-does-not-compile",
        ),
        pytest.param(
            _helper_patched(
                _helper_archive({"zl_m.py": (_SOURCE, zipfile.ZIP_STORED)}),
                (_END, 8, (2).to_bytes(2, "little")),
            ),
            "zl_m",
            ("none",),
            id="directory-counts-another-number-of-entries",
        ),
        pytest.param(
            _helper_patched(
                _helper_archive({"zl_\u00e9.py": (_SOURCE, zipfile.ZIP_STORED)}),
                (_CENTRAL, 46 + 3, b"\xff"),
            ),
            "zl_u",
            ("raised", "UnicodeDecodeError"),
            id="member-name-marked-utf-8-that-is-not",
        ),
    ],
)
def test_a_downloaded_archive_is_looked_up_in_memory_as_zipimport_reads_its_bytes(
    tmp_path: pathlib.Path, data: bytes, name: str, zipimport_gives: tuple[object, ...]
) -> None:
    """A zip archive on the search path that a restore of the run's leaves, whose object only a
    download of the run publishes, is looked up in memory from the downloaded bytes, and answers
    as CPython's zipimport answers for those bytes written to a file, as the run's import reads
    them once the download ran: the module, its file and its search locations, or the error.
    zipimport checks no CRC, inflates a member of any compression method as deflate, gives a
    module whose member has no local header no file, and takes an archive whose end record counts
    other entries than its directory holds for no archive. No cache object or other file is
    written."""
    root = tmp_path.resolve()
    disk = root / "disk" / "lib.zip"
    disk.parent.mkdir()
    disk.write_bytes(data)
    expected = _helper_zipimport_answer(disk, name)

    found = _helper_memory_answer(root, data, name)

    assert expected[: len(zipimport_gives)] == zipimport_gives, expected
    assert found == expected
    assert sorted(root.rglob("*")) == [disk.parent, disk]


def test_the_stored_member_with_a_wrong_crc_is_one_zipfile_refuses() -> None:
    """The member of `_STORED_WRONG_CRC`, which zipimport reads, is one `zipfile` refuses to read,
    so the row that reads that archive is one where the two readers differ."""
    with (
        zipfile.ZipFile(io.BytesIO(_STORED_WRONG_CRC)) as archive,
        pytest.raises(zipfile.BadZipFile, match="Bad CRC-32"),
    ):
        archive.read("zl_r.py")
