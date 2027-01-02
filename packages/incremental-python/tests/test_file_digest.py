"""`file_digest` reads a file as the engine does, and a read that fails raises what Python's own read raises.

The error has the system's number and text and the path, and Python's class of that number, so a caller says
`Is a directory: <path>` as it says it of its own reads. The text of Rust's error alone (`Is a directory (os error 21)`)
has no number and no path.
"""

from __future__ import annotations

import errno
import importlib.util
import os
import pathlib
from typing import Any

import pytest


@pytest.fixture(scope="module")
def module() -> Any:
    path = os.environ["INCREMENTAL_PYTHON_LIB"]
    spec = importlib.util.spec_from_file_location("incremental_python", path)
    assert spec is not None and spec.loader is not None
    found = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(found)
    return found


def test_a_file_that_is_there_gives_a_digest(module: Any, tmp_path: pathlib.Path) -> None:
    """The control: the same call on a file that can be read gives its digest, and no error."""
    path = tmp_path / "a.lock"
    path.write_bytes(b"outs: []\n")
    found = module.file_digest(str(path))
    assert isinstance(found, str) and found
    assert found == module.file_digest(str(path))
    other = tmp_path / "b.lock"
    other.write_bytes(b"outs: [x]\n")
    assert module.file_digest(str(other)) != found


@pytest.mark.parametrize("unwritten", [False, True])
def test_a_directory_raises_what_python_raises(module: Any, tmp_path: pathlib.Path, unwritten: bool) -> None:
    path = tmp_path / "build.lock"
    path.mkdir()
    with pytest.raises(OSError) as raised:
        module.file_digest(str(path), unwritten=unwritten)
    with pytest.raises(OSError) as own:
        path.read_bytes()
    assert type(raised.value) is type(own.value) is IsADirectoryError
    assert raised.value.errno == own.value.errno == errno.EISDIR
    assert raised.value.strerror == own.value.strerror == os.strerror(errno.EISDIR)
    assert os.fspath(raised.value.filename) == os.fspath(own.value.filename) == str(path)
    assert "os error" not in str(raised.value)


def test_a_missing_file_raises_what_python_raises(module: Any, tmp_path: pathlib.Path) -> None:
    path = tmp_path / "gone.lock"
    with pytest.raises(FileNotFoundError) as raised:
        module.file_digest(str(path))
    assert raised.value.errno == errno.ENOENT
    assert raised.value.strerror == os.strerror(errno.ENOENT)
    assert os.fspath(raised.value.filename) == str(path)


def test_a_file_no_one_may_read_raises_what_python_raises(module: Any, tmp_path: pathlib.Path) -> None:
    path = tmp_path / "shut.lock"
    path.write_bytes(b"outs: []\n")
    path.chmod(0)
    try:
        try:
            path.read_bytes()
        except PermissionError as own:
            expected: OSError | None = own
        else:
            expected = None  # root reads it all the same
        if expected is None:
            assert module.file_digest(str(path)) is not None
            return
        with pytest.raises(PermissionError) as raised:
            module.file_digest(str(path))
        assert raised.value.errno == expected.errno
        assert raised.value.strerror == expected.strerror
        assert os.fspath(raised.value.filename) == str(path)
    finally:
        path.chmod(0o644)
