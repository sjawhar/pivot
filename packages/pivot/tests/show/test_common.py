from __future__ import annotations

import sys
from typing import TYPE_CHECKING

import yaml

from pivot import yaml_config
from pivot.show import common
from tests import deep_input_support, recursion_gc_cases, recursion_gc_support

if TYPE_CHECKING:
    import pathlib

    import pytest


# The commit HEAD names, as a read at HEAD gives it with the contents.
_HEAD_COMMIT = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"


def _helper_block_yaml(depth: int) -> bytes:
    return ("".join("  " * i + "x:\n" for i in range(depth)) + "  " * depth + "1\n").encode()


def test_parse_lock_contents_deep_yaml_under_safeloader_warns_and_returns_none(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(yaml_config, "Loader", yaml.SafeLoader)
    path = tmp_path / "deep.lock"
    content = _helper_block_yaml(550)
    path.write_bytes(content)
    result = common._parse_lock_contents(
        ["p/s"], {".pivot/stages/p/s.lock": path.read_bytes()}, ".pivot/stages", _HEAD_COMMIT
    )
    assert result == {"p/s": None}
    assert caplog.messages == [
        "Failed to parse lock file .pivot/stages/p/s.lock at HEAD: YAML is nested too deep"
    ]
    deep_input_support.assert_no_generic_report(caplog.text)
    assert path.read_bytes() == content


def test_parse_lock_contents_keeps_stack_safe_yaml(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(yaml_config, "Loader", yaml.SafeLoader)
    depth = (sys.getrecursionlimit() - recursion_gc_support._helper_stack_depth() - 40) // 2
    content = recursion_gc_cases._helper_storage_lock_yaml(depth).encode()
    result = common._parse_lock_contents(
        ["p/s"], {".pivot/stages/p/s.lock": content}, ".pivot/stages", _HEAD_COMMIT
    )
    located = result["p/s"]
    assert located is not None, f"Depth {depth} lock must parse"
    assert located.stages_rel == ".pivot/stages"
    params = recursion_gc_cases._helper_storage_lock_params(depth)
    assert located.committed.data["params"] == params
