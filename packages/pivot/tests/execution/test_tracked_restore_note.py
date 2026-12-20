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
    """A meta path finder whose cache drop raises, as a third-party finder's can."""

    def find_spec(self, *_args: object) -> None:
        return None

    def invalidate_caches(self) -> None:
        raise RuntimeError("finder refused invalidation")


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
    data_path = root / "cached.csv"
    data_path.write_text("cached data")
    helpers.track_then_remove(runner, root, data_path.name)
    record = track.read_pvt_file(track.get_pvt_path(data_path))
    assert record is not None
    state_dir = root / ".pivot"
    (state_dir / "locks").write_text("not a directory")
    before = run_writes.disk_writes()

    with monkeypatch.context() as patched:
        patched.setattr(sys, "meta_path", [*sys.meta_path, _RefusingFinder()])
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
