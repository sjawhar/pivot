"""A user module whose file's change time is less than 2 s before the process started. Pivot
cannot tell that change from one made while it runs, so it cannot trust the module's code, and
the reason it gives names that cause: for a module imported with no recorder, and for a test
module pytest imported, which the test suite's conftest declares (``declare_rewritten_source``).
A file written with no wait before the start has a change time at or after the start Pivot reads,
which can be one clock tick early, and so does a file saved just before the start once the wall
clock has stepped back, which moves that start earlier by the step: its reason says it changed
just before the start or while the process runs, with the fix of running again."""

from __future__ import annotations

import logging
import sys
from typing import TYPE_CHECKING

import pytest
from tests import conftest, helpers

from pivot import fingerprint, loaded_source

if TYPE_CHECKING:
    import pathlib
    import types
    from collections.abc import Generator

pytestmark = pytest.mark.usefixtures("isolated_record")

_SETTLING = "its file's change time is less than 2 s before this process started"
_AT_START = "its file changed just before this process started or while it runs"
_RUN_AGAIN = "run again once the file has stayed unchanged for 2 s"
_ELSEWHERE = "Fix: import it from the pipeline"


def _helper_value() -> str:
    return "v1"


def _helper_saved_before_start(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, before_ns: int
) -> types.ModuleType:
    """A module imported with no recorder from a file written `before_ns` before the start this
    process reads, as a file saved just before a run is; a negative `before_ns` puts the write
    after that start: by less than a clock tick, as a write with no wait before the process
    started can be, or by more, as an edit while the process runs is."""
    path = tmp_path / "saved.py"
    path.write_text('def value():\n    return "v1"\n')
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    module = helpers.import_before_recorder(path, monkeypatch)
    written = max(path.stat().st_ctime_ns, path.lstat().st_ctime_ns)
    started = written + before_ns
    monkeypatch.setattr(
        loaded_source, "_process_start_ns", lambda: loaded_source._Start(started, started)
    )
    return module


_BEFORE = pytest.mark.parametrize(
    "before_ns", [300_000_000, 1_000_000_000], ids=["0.3-s-before", "1-s-before"]
)


@pytest.fixture
def saved_test_module(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Generator[types.ModuleType]:
    """This test module, which pytest imported, declared by the conftest as if its file had been
    saved 1 s before this process started. The conftest's answer for the file is computed again
    under that start, and once more after the test under the real one."""
    module = sys.modules[__name__]
    saved = max(request.path.stat().st_ctime_ns, request.path.lstat().st_ctime_ns)
    started = saved + 1_000_000_000
    monkeypatch.setattr(
        loaded_source, "_process_start_ns", lambda: loaded_source._Start(started, started)
    )
    conftest._assertion_source.cache_clear()
    try:
        conftest.declare_rewritten_source(module, request.config)
        yield module
    finally:
        conftest._assertion_source.cache_clear()


@_BEFORE
def test_an_unseen_module_saved_just_before_the_start_names_that_cause(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, before_ns: int
) -> None:
    module = _helper_saved_before_start(tmp_path, monkeypatch, before_ns)

    loaded_source.record_unseen_modules()

    reason = loaded_source._record_fields(loaded_source.digests()[module.__name__])[2]
    assert _SETTLING in reason, reason
    assert "after this process started" not in reason, reason
    assert _ELSEWHERE not in reason, reason


@_BEFORE
def test_a_stage_from_a_module_saved_just_before_the_start_warns_with_that_cause(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    before_ns: int,
) -> None:
    """The module is fingerprinted in this process with no record of it, as a stage that a test
    or a script imports is; the warning of the stage's check names why its code is not trusted,
    with the fix of running again, not of importing the module from elsewhere."""
    module = _helper_saved_before_start(tmp_path, monkeypatch, before_ns)
    name = module.__name__

    manifest = fingerprint.get_stage_fingerprint(module.value)
    with caplog.at_level(logging.WARNING, logger="pivot.loaded_source"):
        checked = loaded_source.check_stage(manifest, (), set(), "", None)

    assert f"unreadable-source:{name}" in manifest, manifest
    assert checked == ([], [name])
    (warning,) = [r.getMessage() for r in caplog.records if r.name == "pivot.loaded_source"]
    assert f"Pivot cannot trust the code of user module '{name}'" in warning
    assert _SETTLING in warning, warning
    assert _ELSEWHERE not in warning, warning


def _helper_reason_and_warning(
    module: types.ModuleType, caplog: pytest.LogCaptureFixture
) -> tuple[str, str]:
    """The reason in `module`'s record once the modules no recorder saw are recorded, and the
    warning of the check of a stage from `module`, which that record refuses."""
    name = module.__name__
    loaded_source.record_unseen_modules()
    reason = loaded_source._record_fields(loaded_source.digests()[name])[2]
    manifest = fingerprint.get_stage_fingerprint(module.value)
    with caplog.at_level(logging.WARNING, logger="pivot.loaded_source"):
        checked = loaded_source.check_stage(manifest, (), set(), "", None)
    assert checked == ([], [name])
    (warning,) = [r.getMessage() for r in caplog.records if r.name == "pivot.loaded_source"]
    return reason, warning


def test_a_module_written_with_no_wait_before_the_start_is_said_to_change_at_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The file is written with no wait before the process starts, so its change time can fall
    after the start this process reads, which can be up to a clock tick early: half a tick after
    it here. Its record and the warning of a stage that uses it say the file changed just before
    the start or while the process runs, which pivot cannot tell apart, with the fix of running
    again, not of importing the module from elsewhere."""
    module = _helper_saved_before_start(tmp_path, monkeypatch, -loaded_source._START_TICK_NS // 2)

    for text in _helper_reason_and_warning(module, caplog):
        assert _AT_START in text, text
        assert _RUN_AGAIN in text, text
        assert _ELSEWHERE not in text, text


@pytest.mark.skipif(
    sys.platform != "linux",
    reason="Pivot measures a step of the wall clock against the boot clock, which only Linux has",
)
def test_a_module_saved_just_before_the_start_is_said_to_change_at_it_after_the_clock_steps_back(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The file is saved 0.1 s before the start as the wall clock read it when Pivot was
    imported. The wall clock has stepped back since, which moves the earliest start Pivot reads
    before the save. Its record and the warning of a stage that uses it still say the file
    changed just before the start or while the process runs, with the fix of running again, not
    that it changed after the start, with the fix of importing it from elsewhere."""
    path = tmp_path / "saved.py"
    path.write_text('def value():\n    return "v1"\n')
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    module = helpers.import_before_recorder(path, monkeypatch)
    saved = max(path.stat().st_ctime_ns, path.lstat().st_ctime_ns)
    started = loaded_source._process_start_ns()
    assert started is not None
    # At import the wall clock read the start as 0.1 s after the save; it reads less now.
    monkeypatch.setattr(
        loaded_source,
        "_WALL_AT_BOOT_ON_IMPORT_NS",
        loaded_source._WALL_AT_BOOT_ON_IMPORT_NS + saved + 100_000_000 - started.latest,
    )

    for text in _helper_reason_and_warning(module, caplog):
        assert _AT_START in text, text
        assert _RUN_AGAIN in text, text
        assert _ELSEWHERE not in text, text


def test_a_module_changed_well_after_the_start_is_said_to_change_after_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The file is written 1 s after the start this process reads, as a notebook imports its
    helper, edits it, then runs Pivot: the warning of a stage that uses it says the file changed
    after this process started, with the fix of importing it from the pipeline or a stage."""
    module = _helper_saved_before_start(tmp_path, monkeypatch, -1_000_000_000)
    name = module.__name__

    manifest = fingerprint.get_stage_fingerprint(module.value)
    with caplog.at_level(logging.WARNING, logger="pivot.loaded_source"):
        checked = loaded_source.check_stage(manifest, (), set(), "", None)

    assert checked == ([], [name])
    (warning,) = [r.getMessage() for r in caplog.records if r.name == "pivot.loaded_source"]
    assert "because its file changed after this process started. " + _ELSEWHERE in warning
    assert _AT_START not in warning, warning


def test_a_stage_from_a_test_module_saved_just_before_the_start_warns_with_that_cause(
    saved_test_module: types.ModuleType, caplog: pytest.LogCaptureFixture
) -> None:
    """A developer saves a test and runs it at once: the check of a stage the test module defines
    warns that the module's code is not trusted, and names the recent change as the cause."""
    name = saved_test_module.__name__

    manifest = fingerprint.get_stage_fingerprint(_helper_value)
    with caplog.at_level(logging.WARNING, logger="pivot.loaded_source"):
        checked = loaded_source.check_stage(manifest, (), set(), "", None)

    assert f"unreadable-source:{name}" in manifest, manifest
    assert checked == ([], [name])
    (warning,) = [r.getMessage() for r in caplog.records if r.name == "pivot.loaded_source"]
    assert f"Pivot cannot trust the code of user module '{name}'" in warning
    assert _SETTLING in warning, warning


def test_a_test_modules_refusal_outlives_the_end_of_an_import_session(
    saved_test_module: types.ModuleType, caplog: pytest.LogCaptureFixture
) -> None:
    """The end of an import session (`prune`) keeps the record of the test module's refused
    file, which nothing records again in that test: a later check of a stage it defines still
    names the recent change, not the loader pytest imported it with."""
    name = saved_test_module.__name__

    loaded_source.prune()
    manifest = fingerprint.get_stage_fingerprint(_helper_value)
    with caplog.at_level(logging.WARNING, logger="pivot.loaded_source"):
        checked = loaded_source.check_stage(manifest, (), set(), "", None)

    assert checked == ([], [name])
    (warning,) = [r.getMessage() for r in caplog.records if r.name == "pivot.loaded_source"]
    assert _SETTLING in warning, warning
    assert "AssertionRewritingHook" not in warning, warning


def test_a_worker_is_sent_the_cause_for_a_test_module_saved_just_before_the_start(
    saved_test_module: types.ModuleType,
) -> None:
    """The records a stage carries to its worker (``stage_records``), from which the worker warns,
    name the recent change as why the test module's code is not trusted."""
    name = saved_test_module.__name__

    with fingerprint.source_evidence(merge=False) as evidence:
        manifest = fingerprint.get_stage_fingerprint(_helper_value)
    _token, records = loaded_source.stage_records(manifest, evidence.records)

    assert records is not None
    _path, digest, reason = loaded_source._record_fields(records[name])
    assert (digest, _SETTLING in reason) == ("", True), reason
