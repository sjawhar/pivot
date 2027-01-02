"""The module and the package `incremental_watch` say the same revision when they are of one build.

The module carries the revision that `build.rs` took of the package beside the crate; the package works its own out of
its files (`incremental_watch/_revision.py`). A host compares the two and starts nothing where they differ.
"""

from __future__ import annotations

import importlib.util
import os
import pathlib
import shutil
from typing import Any

import pytest

import incremental_watch

CRATE = pathlib.Path(__file__).parent.parent
PACKAGE = CRATE / "incremental_watch"


@pytest.fixture(scope="module")
def module() -> Any:
    path = os.environ["INCREMENTAL_PYTHON_LIB"]
    spec = importlib.util.spec_from_file_location("incremental_python", path)
    assert spec is not None and spec.loader is not None
    found = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(found)
    return found


def test_the_module_was_built_with_this_package(module: Any) -> None:
    said = module.revision()
    assert said["watch"] == incremental_watch.revision()
    assert len(said["watch"]) == 64
    # The commit is what the build said (`INCREMENTAL_COMMIT`), and an empty text where none did.
    # `tests/conftest.py` takes that variable out of this process, so only its shape is asked.
    assert said["commit"] == "" or len(said["commit"]) == 40
    assert all(one in "0123456789abcdef" for one in said["commit"])


def test_one_changed_byte_is_another_revision(tmp_path: pathlib.Path) -> None:
    """The control of the test above: the rule tells the package from one that is a byte away."""
    copy = tmp_path / "incremental_watch"
    shutil.copytree(PACKAGE, copy, ignore=shutil.ignore_patterns("__pycache__"))
    same = incremental_watch._revision.of_the_package(copy)
    assert same == incremental_watch.revision()
    (copy / "_texts.py").write_bytes((copy / "_texts.py").read_bytes() + b"\n")
    assert incremental_watch._revision.of_the_package(copy) != same


def test_a_compiled_file_beside_the_sources_is_no_revision(tmp_path: pathlib.Path) -> None:
    """A run of the tests writes `__pycache__` beside the sources, and that is of no build."""
    copy = tmp_path / "incremental_watch"
    shutil.copytree(PACKAGE, copy, ignore=shutil.ignore_patterns("__pycache__"))
    same = incremental_watch._revision.of_the_package(copy)
    (copy / "__pycache__").mkdir()
    (copy / "__pycache__" / "_texts.cpython-313.pyc").write_bytes(b"\x00compiled")
    (copy / "_texts.pyc").write_bytes(b"\x00compiled")
    assert incremental_watch._revision.of_the_package(copy) == same
