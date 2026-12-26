from __future__ import annotations

import os
import sys
from typing import TYPE_CHECKING

import pytest

from pivot.executor import tracked_restore
from pivot.storage import run_writes, track
from tests import helpers

if TYPE_CHECKING:
    import pathlib

    import click.testing


class _RefusingFinder:
    """A meta path finder whose cache drop raises ``error``, as a third-party finder's can."""

    _error: type[Exception]

    def __init__(self, error: type[Exception]) -> None:
        self._error = error

    def find_spec(self, *_args: object) -> None:
        return None

    def invalidate_caches(self) -> None:
        raise self._error("finder refused invalidation")


def _helper_missing_tracked_file(
    runner: click.testing.CliRunner, root: pathlib.Path
) -> tuple[pathlib.Path, track.PvtData]:
    """A tracked file ``cached.csv`` in ``root``, cached and then removed, with its record."""
    data_path = root / "cached.csv"
    data_path.write_text("cached data")
    helpers.track_then_remove(runner, root, data_path.name)
    record = track.read_pvt_file(track.get_pvt_path(data_path))
    assert record is not None
    return data_path, record


def test_a_failed_tracked_restore_keeps_its_own_error_where_its_note_is_refused(
    set_project_root: pathlib.Path,
    runner: click.testing.CliRunner,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing tracked file's restore fails where a regular file stands in place of its restore
    lock's directory, and an import finder refuses the cache drop of the note after it: the
    restore's own error is raised, and the note still starts a new generation of the run's
    writes."""
    root = set_project_root
    monkeypatch.chdir(root)
    data_path, record = _helper_missing_tracked_file(runner, root)
    state_dir = root / ".pivot"
    (state_dir / "locks").write_text("not a directory")
    before = run_writes.disk_writes()

    with monkeypatch.context() as patched:
        patched.setattr(sys, "meta_path", [*sys.meta_path, _RefusingFinder(RuntimeError)])
        with pytest.raises(FileExistsError) as raised:
            tracked_restore.restore_tracked(
                data_path,
                record,
                state_dir / "cache" / "files",
                root,
                state_dir,
                [],
                tolerate_missing=False,
            )

    assert raised.value.filename == str(state_dir / "locks")
    assert run_writes.disk_writes() == before + 1
    assert not os.path.lexists(data_path)


def test_a_failed_leave_out_tracked_restore_keeps_its_failed_outcome_where_its_note_is_refused(
    set_project_root: pathlib.Path,
    runner: click.testing.CliRunner,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The restore above in leave-out mode: it ends ``FAILED`` with its one warning, which names
    the restore lock's directory, not with the finder's error, and the note still starts a new
    generation of the run's writes."""
    root = set_project_root
    monkeypatch.chdir(root)
    data_path, record = _helper_missing_tracked_file(runner, root)
    state_dir = root / ".pivot"
    (state_dir / "locks").write_text("not a directory")
    before = run_writes.disk_writes()

    with monkeypatch.context() as patched, helpers.caught_warnings(caplog) as warnings:
        patched.setattr(sys, "meta_path", [*sys.meta_path, _RefusingFinder(RuntimeError)])
        outcome = tracked_restore.restore_tracked(
            data_path,
            record,
            state_dir / "cache" / "files",
            root,
            state_dir,
            [],
            tolerate_missing=True,
        )

    assert outcome is tracked_restore.Outcome.FAILED
    assert len(warnings) == 1, warnings
    assert str(state_dir / "locks") in warnings[0], warnings
    assert run_writes.disk_writes() == before + 1
    assert not os.path.lexists(data_path)


def test_a_completed_leave_out_tracked_restore_raises_its_notes_os_error(
    set_project_root: pathlib.Path,
    runner: click.testing.CliRunner,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A missing tracked file is restored in leave-out mode, and an import finder refuses the
    note's cache drop with an ``OSError``: the note's error is raised, as after any completed
    write, and is not taken for a failed restore."""
    root = set_project_root
    monkeypatch.chdir(root)
    data_path, record = _helper_missing_tracked_file(runner, root)
    state_dir = root / ".pivot"

    with (
        monkeypatch.context() as patched,
        helpers.caught_warnings(caplog) as warnings,
        pytest.raises(OSError, match="finder refused invalidation"),
    ):
        patched.setattr(sys, "meta_path", [*sys.meta_path, _RefusingFinder(OSError)])
        tracked_restore.restore_tracked(
            data_path,
            record,
            state_dir / "cache" / "files",
            root,
            state_dir,
            [],
            tolerate_missing=True,
        )

    assert warnings == []
    assert data_path.read_text() == "cached data"
