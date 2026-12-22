"""A user module whose file changed less than 2 s before the process started. Pivot cannot tell
that change from one made while it runs, so it cannot trust the module's code, and the reason it
gives names that cause, not a change after the start."""

from __future__ import annotations

import logging
import sys
from typing import TYPE_CHECKING

from tests import helpers

from pivot import fingerprint, loaded_source

if TYPE_CHECKING:
    import pathlib
    import types

    import pytest

_SETTLING = "its file changed less than 2 s before this process started"


def _helper_saved_before_start(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> types.ModuleType:
    """A module imported with no recorder from a file written 1 s before this process started,
    as a file saved just before a run is."""
    path = tmp_path / "saved.py"
    path.write_text('def value():\n    return "v1"\n')
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    module = helpers.import_before_recorder(path, monkeypatch)
    written = max(path.stat().st_ctime_ns, path.lstat().st_ctime_ns)
    monkeypatch.setattr(loaded_source, "_process_start_ns", lambda: written + 1_000_000_000)
    return module


def test_an_unseen_module_saved_just_before_the_start_names_that_cause(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _helper_saved_before_start(tmp_path, monkeypatch)

    loaded_source.record_unseen_modules()

    reason = loaded_source._record_fields(loaded_source.digests()[module.__name__])[2]
    assert _SETTLING in reason, reason
    assert "after this process started" not in reason, reason


def test_a_stage_from_a_module_saved_just_before_the_start_warns_with_that_cause(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The module is fingerprinted in this process with no record of it, as a stage that a test
    or a script imports is; the warning of the stage's check names why its code is not trusted."""
    module = _helper_saved_before_start(tmp_path, monkeypatch)
    name = module.__name__

    manifest = fingerprint.get_stage_fingerprint(module.value)
    with caplog.at_level(logging.WARNING, logger="pivot.loaded_source"):
        checked = loaded_source.check_stage(manifest, (), set(), "", None)

    assert f"unreadable-source:{name}" in manifest, manifest
    assert checked == ([], [name])
    (warning,) = [r.getMessage() for r in caplog.records if r.name == "pivot.loaded_source"]
    assert f"Pivot cannot trust the code of user module '{name}'" in warning
    assert _SETTLING in warning, warning
