from __future__ import annotations

import json
import os
import shutil
import stat
import sys
import types
from typing import TYPE_CHECKING, Any

import lmdb
import pytest

from pivot import cli, config, discovery, exceptions, executor, fingerprint, registry, status
from pivot.cli import helpers as cli_helpers
from pivot.engine import graph as engine_graph
from pivot.engine import start
from pivot.executor import core as executor_core
from pivot.remote import config as remote_config
from pivot.remote import sync as transfer
from pivot.storage import cache, listing, lock, track, workspace
from pivot.storage import state as state_mod
from pivot.types import (
    OnError,
    Recovery,
    TrackedFileInfo,
    TrackedFileStatus,
)
from tests import conftest, helpers

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable

    import click.testing
    from pytest_mock import MockerFixture

    from pivot.registry import PipelineLike as Pipeline
    from pivot.types import PipelineStatusInfo, StageExplanation

# =============================================================================
# Note: Tests use set_project_root fixture from conftest.py which patches
# project._project_root_cache using patch.object for safety (fails if attr
# doesn't exist, unlike string-based patches that silently create new attrs).
# =============================================================================


def _helper_stage_a(input_file: str) -> str:
    _ = input_file
    return "output a"


def _helper_stage_b(a_file: str) -> str:
    _ = a_file
    return "output b"


def _helper_register_two_stages() -> None:
    stage_a = helpers.register_test_stage(
        _helper_stage_a, name="stage_a", deps={"input_file": "input.txt"}
    )
    helpers.register_test_stage(_helper_stage_b, name="stage_b", deps={"a_file": stage_a})


def _helper_write_tracked_directory(project_root: pathlib.Path, name: str) -> None:
    """Record a directory as `pivot track` does: its `.pvt` holds the directory's record, and
    the `.pvt.listing` beside it holds the directory's members."""
    hashed = cache.hash_directory(project_root / name, view=workspace.DISK, published=None)
    record = hashed["record"]
    pvt_path = project_root / f"{name}.pvt"
    listing.write(listing.tracked_listing_path(pvt_path), hashed["data"])
    track.write_pvt_file(
        pvt_path,
        track.PvtData(path=name, hash=record["hash"], size=record["size"], nfiles=record["nfiles"]),
    )


def _helper_explanations(
    pipeline: Pipeline, targets: list[str] | None = None
) -> list[StageExplanation]:
    """Each stage's explanation as ``pivot status --explain`` gives it, for ``targets`` (None for
    every stage)."""
    _, walked = status.walk_decisions(
        pipeline, targets, targets, None, single_stage=False, force=False
    )
    return status.explanations_shown(pipeline, walked, targets, None)


def _helper_status(
    pipeline: Pipeline, targets: list[str] | None = None
) -> list[PipelineStatusInfo]:
    """Each stage's status row as ``pivot status`` gives it, for ``targets`` (None for every
    stage)."""
    _, walked = status.walk_decisions(
        pipeline, targets, targets, None, single_stage=False, force=False
    )
    return status.explanations_to_status(status.explanations_shown(pipeline, walked, targets, None))


# =============================================================================
# Pipeline Status Tests
# =============================================================================


def test_pipeline_status_all_cached(
    set_project_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    test_pipeline: Pipeline,
) -> None:
    """All stages should show cached after successful run."""
    (set_project_root / ".git").mkdir(exist_ok=True)
    (set_project_root / "input.txt").write_text("data")

    helpers.register_test_stage(_helper_stage_a, name="stage_a", deps={"input_file": "input.txt"})

    monkeypatch.chdir(set_project_root)
    executor.run(pipeline=test_pipeline)
    results = _helper_status(test_pipeline)

    assert len(results) == 1
    assert results[0]["name"] == "test/stage_a"
    assert results[0]["status"] == "cached"
    assert results[0]["reason"] == "unchanged"


def test_pipeline_status_some_stale(
    set_project_root: pathlib.Path, test_pipeline: Pipeline
) -> None:
    """Stages with changed code should show stale."""
    (set_project_root / ".git").mkdir(exist_ok=True)
    (set_project_root / "input.txt").write_text("data")

    helpers.register_test_stage(_helper_stage_a, name="stage_a", deps={"input_file": "input.txt"})

    results = _helper_status(test_pipeline)

    assert len(results) == 1
    assert results[0]["name"] == "test/stage_a"
    assert results[0]["status"] == "stale"
    assert results[0]["reason"] == "No previous run"


def test_pipeline_status_upstream_stale(
    set_project_root: pathlib.Path, test_pipeline: Pipeline
) -> None:
    """Stage should be marked stale if upstream is stale."""
    (set_project_root / ".git").mkdir(exist_ok=True)
    (set_project_root / "input.txt").write_text("data")

    _helper_register_two_stages()

    results = _helper_status(test_pipeline)

    assert len(results) == 2

    stage_a = next(s for s in results if s["name"] == "test/stage_a")
    stage_b = next(s for s in results if s["name"] == "test/stage_b")

    assert stage_a["status"] == "stale"
    assert stage_a["reason"] == "No previous run"

    assert stage_b["status"] == "stale"
    assert "test/stage_a" in stage_b["upstream_stale"]


def test_status_carries_each_stages_recovery_and_marks_one_stale_only_for_its_upstream(
    mock_discovery: Pipeline,
) -> None:
    """A lost producer output keeps its recovery; its waiting consumer can recover upstream."""
    root = mock_discovery.root
    (root / "input.txt").write_text("data")
    made = helpers.register_test_stage(
        _helper_stage_a, name="make", deps={"input_file": "input.txt"}
    )
    helpers.register_test_stage(_helper_stage_b, name="use", deps={"a_file": made})
    helpers.register_test_stage(_helper_stage_a, name="alone", deps={"input_file": "input.txt"})
    executor.run(pipeline=mock_discovery)
    stage_lock = lock.StageLock("test/make", lock.get_stages_dir(root / ".pivot"))
    locked = stage_lock.read(foresee=None)
    assert locked is not None
    helpers.get_output_path("make").unlink()
    for record in locked["output_hashes"].values():
        cache.get_cache_path(config.get_cache_dir() / "files", record["hash"]).unlink()

    enriched = _helper_explanations(mock_discovery)
    rows = _helper_status(mock_discovery)
    expected = {"test/make": Recovery.PULL_OUTPUTS, "test/use": Recovery.UPSTREAM}
    for entries in (
        {e["stage_name"]: e["recovery"] for e in enriched if "recovery" in e},
        {row["name"]: row["recovery"] for row in rows if "recovery" in row},
    ):
        assert entries == expected


def test_a_stage_downstream_of_one_that_must_run_has_no_recovery(
    mock_discovery: Pipeline,
) -> None:
    """A changed producer makes each direct consumer wait without its own recovery."""
    root = mock_discovery.root
    (root / "input.txt").write_text("data")
    made = helpers.register_test_stage(
        _helper_stage_a, name="run", deps={"input_file": "input.txt"}
    )
    helpers.register_test_stage(_helper_stage_b, name="fetch", deps={"a_file": made})
    helpers.register_test_stage(_helper_stage_b, name="below", deps={"a_file": made})
    executor.run(pipeline=mock_discovery)
    stage_lock = lock.StageLock("test/fetch", lock.get_stages_dir(root / ".pivot"))
    locked = stage_lock.read(foresee=None)
    assert locked is not None
    locked["reads"] = ["0123456789abcdef"]
    stage_lock.write(locked)
    (root / "input.txt").write_text("changed")

    enriched = _helper_explanations(mock_discovery)
    assert {e["stage_name"]: e["upstream_stale"] for e in enriched} == {
        "test/run": [],
        "test/fetch": ["test/run"],
        "test/below": ["test/run"],
    }
    assert [e["stage_name"] for e in enriched if "recovery" in e] == []


def test_pipeline_status_specific_stages(
    set_project_root: pathlib.Path, test_pipeline: Pipeline
) -> None:
    """Should only return status for specified stages."""
    (set_project_root / ".git").mkdir(exist_ok=True)
    (set_project_root / "input.txt").write_text("data")

    _helper_register_two_stages()

    results = _helper_status(test_pipeline, ["test/stage_a"])

    assert len(results) == 1
    assert results[0]["name"] == "test/stage_a"


def _helper_register_two_readers(project_root: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """Register stage_a, which reads input.txt, and stage_b, which reads other.txt, two files
    written in ``project_root``; their paths."""
    input_file, other_file = project_root / "input.txt", project_root / "other.txt"
    input_file.write_text("data")
    other_file.write_text("other data")
    helpers.register_test_stage(_helper_stage_a, name="stage_a", deps={"input_file": "input.txt"})
    helpers.register_test_stage(_helper_stage_b, name="stage_b", deps={"a_file": "other.txt"})
    return input_file, other_file


def _helper_make_state_dbs(*state_dirs: pathlib.Path) -> None:
    """Give each of ``state_dirs`` a state database: status saves what its decisions read only
    into one that exists."""
    for state_dir in state_dirs:
        with state_mod.StateDB(state_dir):
            pass


def _helper_saved_hash(state_dir: pathlib.Path, path: pathlib.Path) -> str | None:
    """The hash ``state_dir``'s state database holds for ``path`` as it is on disk, or None."""
    with state_mod.open_readonly(state_dir, create=False) as state_db:
        assert state_db is not None, f"{state_dir} holds no state database"
        return state_db.get(path, path.stat())


def test_pipeline_status_uses_per_stage_state_dir(
    set_project_root: pathlib.Path,
    test_pipeline: Pipeline,
    mocker: MockerFixture,
) -> None:
    """A stage's decision reads the file hashes of the stage's own state_dir, not the global
    one: once a status saved the hash of stage_a's input in stage_a's state_dir, the next status
    reads the input no more."""
    (set_project_root / ".git").mkdir(exist_ok=True)
    input_file = set_project_root / "input.txt"
    input_file.write_text("data")
    helpers.register_test_stage(_helper_stage_a, name="stage_a", deps={"input_file": "input.txt"})
    all_stages = test_pipeline.snapshot()
    custom_state_dir = set_project_root / "custom" / ".pivot"
    all_stages["test/stage_a"]["state_dir"] = custom_state_dir
    _helper_make_state_dbs(config.get_state_dir(), custom_state_dir)

    _helper_status(test_pipeline)
    assert _helper_saved_hash(custom_state_dir, input_file) == cache.hash_file(input_file)[0]
    write_back = mocker.spy(state_mod, "save_file_hashes")
    _helper_status(test_pipeline)

    assert [(call.args[0], list(call.args[1])) for call in write_back.call_args_list] == [
        (custom_state_dir, [])
    ], "the second status read stage_a's input again"


def test_pipeline_status_saves_each_stages_reads_in_its_own_state_dir(
    set_project_root: pathlib.Path,
    test_pipeline: Pipeline,
    mocker: MockerFixture,
) -> None:
    """Status saves the hash of each file a stage's decision read in that stage's own state
    directory, with one write per state directory, which creates no database."""
    (set_project_root / ".git").mkdir(exist_ok=True)
    input_file, other_file = _helper_register_two_readers(set_project_root)
    all_stages = test_pipeline.snapshot()
    custom_state_dir = set_project_root / "custom" / ".pivot"
    all_stages["test/stage_b"]["state_dir"] = custom_state_dir
    stage_a_dir = registry.get_stage_state_dir(all_stages["test/stage_a"], config.get_state_dir())
    assert stage_a_dir != custom_state_dir
    _helper_make_state_dbs(stage_a_dir, custom_state_dir)
    write_back = mocker.spy(state_mod, "save_file_hashes")

    _helper_status(test_pipeline)

    assert {
        directory: (
            _helper_saved_hash(directory, input_file),
            _helper_saved_hash(directory, other_file),
        )
        for directory in (stage_a_dir, custom_state_dir)
    } == {
        stage_a_dir: (cache.hash_file(input_file)[0], None),
        custom_state_dir: (None, cache.hash_file(other_file)[0]),
    }
    assert sorted(call.args[0] for call in write_back.call_args_list) == sorted(
        [stage_a_dir, custom_state_dir]
    )
    assert {call.kwargs["create"] for call in write_back.call_args_list} == {False}


def test_pipeline_status_saves_stages_sharing_a_state_dir_in_one_write(
    set_project_root: pathlib.Path,
    test_pipeline: Pipeline,
    mocker: MockerFixture,
) -> None:
    """Stages whose decisions read one state directory share its write-back: a status takes
    each directory's write lock once, not once per stage."""
    (set_project_root / ".git").mkdir(exist_ok=True)
    input_file, other_file = _helper_register_two_readers(set_project_root)
    all_stages = test_pipeline.snapshot()
    state_dir = registry.get_stage_state_dir(all_stages["test/stage_a"], config.get_state_dir())
    assert registry.get_stage_state_dir(all_stages["test/stage_b"], config.get_state_dir()) == (
        state_dir
    )
    _helper_make_state_dbs(state_dir)
    write_back = mocker.spy(state_mod, "save_file_hashes")

    _helper_status(test_pipeline)

    write_back.assert_called_once()
    assert write_back.call_args.args[0] == state_dir
    assert write_back.call_args.kwargs["create"] is False
    assert sorted(entry[0] for entry in write_back.call_args.args[1]) == sorted(
        [str(input_file), str(other_file)]
    )
    assert (
        _helper_saved_hash(state_dir, input_file),
        _helper_saved_hash(state_dir, other_file),
    ) == (
        cache.hash_file(input_file)[0],
        cache.hash_file(other_file)[0],
    )


# =============================================================================
# Tracked Files Status Tests
# =============================================================================


def test_tracked_files_clean(set_project_root: pathlib.Path) -> None:
    """Tracked file should show clean when unchanged."""
    (set_project_root / ".git").mkdir(exist_ok=True)

    data_file = set_project_root / "data.txt"
    data_file.write_text("content")
    file_hash, _ = cache.hash_file(data_file)

    pvt_data = track.PvtData(path="data.txt", hash=file_hash, size=7)
    track.write_pvt_file(set_project_root / "data.txt.pvt", pvt_data)

    results = status.get_tracked_files_status(set_project_root, view=workspace.DISK, published=None)

    assert len(results) == 1
    assert results[0]["path"] == "data.txt"
    assert results[0]["status"] == "clean"


def test_tracked_files_status_creates_its_resolved_state_database(
    set_project_root: pathlib.Path,
) -> None:
    """Status's tracked-file cache may create the configured database after it reads a file."""
    (set_project_root / ".git").mkdir(exist_ok=True)
    data_file = set_project_root / "data.txt"
    data_file.write_text("content")
    track.write_pvt_file(
        set_project_root / "data.txt.pvt",
        track.PvtData(path="data.txt", hash=cache.hash_file(data_file)[0], size=7),
    )
    state_dir = config.locate_state_dir()
    assert not (state_dir / "state.lmdb").exists()

    _ = status.get_tracked_files_status(set_project_root, view=workspace.DISK, published=None)

    assert (state_dir / "state.lmdb").is_dir()


def test_tracked_files_status_saves_the_hashes_it_read(
    set_project_root: pathlib.Path, mocker: MockerFixture
) -> None:
    """The tracked-files check saves the hash of each file it read, a tracked directory's
    files included, so the next check reads none of them."""
    (set_project_root / ".git").mkdir(exist_ok=True)
    data_file = set_project_root / "data.txt"
    data_file.write_text("content")
    track.write_pvt_file(
        set_project_root / "data.txt.pvt",
        track.PvtData(path="data.txt", hash=cache.hash_file(data_file)[0], size=7),
    )
    data_dir = set_project_root / "data"
    data_dir.mkdir()
    (data_dir / "a.txt").write_text("a")
    (data_dir / "b.txt").write_text("b")
    _helper_write_tracked_directory(set_project_root, "data")

    first = status.get_tracked_files_status(set_project_root, view=workspace.DISK, published=None)
    reads = mocker.spy(cache, "_hash_contents")
    second = status.get_tracked_files_status(set_project_root, view=workspace.DISK, published=None)

    assert [entry["status"] for entry in first] == ["clean", "clean"]
    assert second == first
    assert reads.call_count == 0, "Every file the first check read was saved"


def test_tracked_files_status_fails_on_a_damaged_state_database(
    set_project_root: pathlib.Path,
) -> None:
    """Status reports a damaged state database (here its first 8 KiB zeroed) instead of reading
    past it, as it always has; the read-only comparison helper belongs only to `pivot diff` and
    `pivot plots diff`.
    """
    (set_project_root / ".git").mkdir(exist_ok=True)
    data_file = set_project_root / "data.txt"
    data_file.write_text("content")
    track.write_pvt_file(
        set_project_root / "data.txt.pvt",
        track.PvtData(path="data.txt", hash=cache.hash_file(data_file)[0], size=7),
    )
    state_dir = config.get_state_dir()
    with state_mod.StateDB(state_dir):
        pass
    with (state_dir / "state.lmdb" / "data.mdb").open("r+b") as f:
        f.write(b"\0" * 8192)

    with pytest.raises(lmdb.Error):
        status.get_tracked_files_status(set_project_root, view=workspace.DISK, published=None)


def test_tracked_files_modified(set_project_root: pathlib.Path) -> None:
    """Tracked file should show modified when changed."""
    (set_project_root / ".git").mkdir(exist_ok=True)

    data_file = set_project_root / "data.txt"
    data_file.write_text("original")
    old_hash, _ = cache.hash_file(data_file)

    pvt_data = track.PvtData(path="data.txt", hash=old_hash, size=8)
    track.write_pvt_file(set_project_root / "data.txt.pvt", pvt_data)

    data_file.write_text("modified content")

    results = status.get_tracked_files_status(set_project_root, view=workspace.DISK, published=None)

    assert len(results) == 1
    assert results[0]["path"] == "data.txt"
    assert results[0]["status"] == "modified"


@pytest.mark.parametrize(
    ("tracked_mode", "changed_mode"),
    [
        pytest.param(0o644, 0o755, id="made-executable"),
        pytest.param(0o755, 0o644, id="made-non-executable"),
    ],
)
def test_tracked_files_modified_by_mode_alone(
    mock_discovery: Pipeline,
    runner: click.testing.CliRunner,
    tracked_mode: int,
    changed_mode: int,
) -> None:
    """A tracked file with the bytes `pivot track` recorded but another owner execute bit reads
    modified, as a content change does."""
    data_file = mock_discovery.root / "data.txt"
    data_file.write_text("content")
    data_file.chmod(tracked_mode)
    tracking = runner.invoke(cli.cli, ["track", "data.txt"])
    assert tracking.exit_code == 0, tracking.output
    data_file.chmod(changed_mode)

    results = status.get_tracked_files_status(
        mock_discovery.root, view=workspace.DISK, published=None
    )

    assert results == [TrackedFileInfo(path="data.txt", status=TrackedFileStatus.MODIFIED, size=7)]


def test_tracked_files_missing(set_project_root: pathlib.Path) -> None:
    """Tracked file should show missing when deleted."""
    (set_project_root / ".git").mkdir(exist_ok=True)

    pvt_data = track.PvtData(path="data.txt", hash="abc123", size=100)
    track.write_pvt_file(set_project_root / "data.txt.pvt", pvt_data)

    results = status.get_tracked_files_status(set_project_root, view=workspace.DISK, published=None)

    assert len(results) == 1
    assert results[0]["path"] == "data.txt"
    assert results[0]["status"] == "missing"


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a file whatever its mode")
@pytest.mark.parametrize(
    ("tracked", "unreadable", "other"),
    [
        pytest.param("data.txt", "data.txt", "data", id="file"),
        pytest.param("data", "data/a.txt", "data.txt", id="directory_member"),
    ],
)
def test_tracked_files_status_lists_an_unreadable_path_and_refuses_it_only_when_asked(
    set_project_root: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
    tracked: str,
    unreadable: str,
    other: str,
) -> None:
    """A tracked path that is present but that this user cannot read, changed since it was
    tracked so that no saved hash serves it: the tracked section of `pivot status` lists it
    unreadable and warns naming the path the read failed on, and goes on with the next one;
    `pivot status --tracked-only` (``refuse_unreadable``) refuses with the read's own error."""
    (set_project_root / ".git").mkdir(exist_ok=True)
    (set_project_root / "data").mkdir()
    (set_project_root / "data" / "a.txt").write_text("a")
    (set_project_root / "data.txt").write_text("content")
    _helper_write_tracked_directory(set_project_root, "data")
    track.write_pvt_file(
        set_project_root / "data.txt.pvt",
        track.PvtData(
            path="data.txt", hash=cache.hash_file(set_project_root / "data.txt")[0], size=7
        ),
    )
    target = set_project_root / unreadable
    target.write_text("changed")
    target.chmod(0)

    with caplog.at_level("WARNING"):
        results = status.get_tracked_files_status(
            set_project_root, view=workspace.DISK, published=None
        )
    with pytest.raises(PermissionError):
        status.get_tracked_files_status(
            set_project_root, refuse_unreadable=True, view=workspace.DISK, published=None
        )

    assert {entry["path"]: entry["status"] for entry in results} == {
        tracked: TrackedFileStatus.UNREADABLE,
        other: TrackedFileStatus.CLEAN,
    }
    warnings = [record.getMessage() for record in caplog.records if record.levelname == "WARNING"]
    assert [message for message in warnings if str(target) in message] != [], warnings


def test_tracked_files_empty(set_project_root: pathlib.Path) -> None:
    """Should return empty list when no tracked files."""
    (set_project_root / ".git").mkdir(exist_ok=True)

    results = status.get_tracked_files_status(set_project_root, view=workspace.DISK, published=None)

    assert results == []


def test_tracked_directory_clean(set_project_root: pathlib.Path) -> None:
    """Tracked directory should show clean when unchanged."""
    (set_project_root / ".git").mkdir(exist_ok=True)

    data_dir = set_project_root / "data"
    data_dir.mkdir()
    (data_dir / "file1.txt").write_text("content1")
    (data_dir / "file2.txt").write_text("content2")

    _helper_write_tracked_directory(set_project_root, "data")

    results = status.get_tracked_files_status(set_project_root, view=workspace.DISK, published=None)

    assert len(results) == 1, "The .pvt.listing beside data.pvt is not a tracked file"
    assert results[0]["path"] == "data"
    assert results[0]["status"] == "clean"
    assert results[0]["size"] == 16, "Size is the two 8-byte files' total, from the .pvt"


def test_tracked_directory_modified(set_project_root: pathlib.Path) -> None:
    """Tracked directory should show modified when contents change."""
    (set_project_root / ".git").mkdir(exist_ok=True)

    data_dir = set_project_root / "data"
    data_dir.mkdir()
    (data_dir / "file1.txt").write_text("content1")

    _helper_write_tracked_directory(set_project_root, "data")

    (data_dir / "file1.txt").write_text("modified content")

    results = status.get_tracked_files_status(set_project_root, view=workspace.DISK, published=None)

    assert len(results) == 1
    assert results[0]["path"] == "data"
    assert results[0]["status"] == "modified"


def test_tracked_files_progress_callback(set_project_root: pathlib.Path) -> None:
    """Progress callback should be called with (completed, total) for each file."""
    (set_project_root / ".git").mkdir(exist_ok=True)

    # Create two tracked files
    file1 = set_project_root / "file1.txt"
    file1.write_text("content1")
    hash1, _ = cache.hash_file(file1)
    pvt1 = track.PvtData(path="file1.txt", hash=hash1, size=8)
    track.write_pvt_file(set_project_root / "file1.txt.pvt", pvt1)

    file2 = set_project_root / "file2.txt"
    file2.write_text("content2")
    hash2, _ = cache.hash_file(file2)
    pvt2 = track.PvtData(path="file2.txt", hash=hash2, size=8)
    track.write_pvt_file(set_project_root / "file2.txt.pvt", pvt2)

    progress_calls = list[tuple[int, int]]()

    def on_progress(completed: int, total: int) -> None:
        progress_calls.append((completed, total))

    results = status.get_tracked_files_status(
        set_project_root, on_progress, view=workspace.DISK, published=None
    )

    assert len(results) == 2
    assert progress_calls == [(1, 2), (2, 2)]


# =============================================================================
# Remote Status Tests
# =============================================================================


def test_remote_status_no_remotes_configured(tmp_path: pathlib.Path, mocker: MockerFixture) -> None:
    """Should raise RemoteNotConfiguredError when no remotes exist."""
    mocker.patch.object(remote_config, "list_remotes", return_value={})
    pull_count = mocker.Mock(return_value=0)

    with pytest.raises(exceptions.RemoteNotConfiguredError):
        status.get_remote_status(None, tmp_path, pull_count)
    pull_count.assert_not_called()


@pytest.mark.parametrize(
    ("cached", "on_remote", "push_count"),
    [
        pytest.param(
            ["1111111111111111", "2222222222222222"],
            {"2222222222222222", "3333333333333333", "4444444444444444"},
            1,
            id="shared",
        ),
        pytest.param(
            [],
            {"2222222222222222", "3333333333333333", "4444444444444444"},
            0,
            id="fresh-clone",
        ),
    ],
)
def test_remote_status_counts_what_push_and_pull_would_transfer(
    set_project_root: pathlib.Path,
    mocker: MockerFixture,
    cached: list[str],
    on_remote: set[str],
    push_count: int,
) -> None:
    """push_count is the cached objects the remote lacks; pull_count is what ``pull_count``
    counts on the remote opened, by its resolved name (an untargeted pull's objects)."""
    cache_dir = set_project_root / ".pivot" / "cache"
    for hash_ in cached:
        path = cache.get_cache_path(cache_dir / "files", hash_)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(hash_)
    remote = mocker.MagicMock()
    remote.url = "s3://bucket/prefix"
    remote.list_hashes = mocker.AsyncMock(return_value=on_remote)
    mocker.patch.object(remote_config, "list_remotes", return_value={"origin": remote.url})
    mocker.patch.object(transfer, "create_remote_from_name", return_value=(remote, "origin"))
    mocker.patch.object(remote_config, "get_remote_url", return_value=remote.url)
    pull_count = mocker.Mock(return_value=2)

    result = status.get_remote_status(None, cache_dir, pull_count)

    assert result["name"] == "origin"
    assert result["url"] == "s3://bucket/prefix"
    assert (result["push_count"], result["pull_count"]) == (push_count, 2)
    pull_count.assert_called_once_with(remote, "origin", on_remote - set(cached))


# =============================================================================
# Suggestions Tests
# =============================================================================


def test_suggestions_stale_stages() -> None:
    """Should suggest repro (runs the whole DAG without arguments) when stages are stale."""
    suggestions = status.get_suggestions(
        stale_count=3, modified_count=0, push_count=0, pull_count=0
    )

    assert len(suggestions) == 1
    assert "pivot repro" in suggestions[0]
    assert "3 stale stages" in suggestions[0]


def test_suggestions_single_stale_stage() -> None:
    """Should use singular 'stage' for count of 1."""
    suggestions = status.get_suggestions(
        stale_count=1, modified_count=0, push_count=0, pull_count=0
    )

    assert "1 stale stage" in suggestions[0]


def test_suggestions_modified_files() -> None:
    """Should suggest track when files are modified."""
    suggestions = status.get_suggestions(
        stale_count=0, modified_count=2, push_count=0, pull_count=0
    )

    assert len(suggestions) == 1
    assert "pivot track" in suggestions[0]
    assert "2 modified files" in suggestions[0]


def test_suggestions_push_files() -> None:
    """Should suggest push when files need uploading."""
    suggestions = status.get_suggestions(
        stale_count=0, modified_count=0, push_count=5, pull_count=0
    )

    assert len(suggestions) == 1
    assert "pivot push" in suggestions[0]
    assert "5 files" in suggestions[0]


def test_suggestions_pull_files() -> None:
    """Should suggest pull when files need downloading."""
    suggestions = status.get_suggestions(
        stale_count=0, modified_count=0, push_count=0, pull_count=3
    )

    assert len(suggestions) == 1
    assert "pivot pull" in suggestions[0]
    assert "3 files" in suggestions[0]


def test_suggestions_missing_outputs_with_remote_suggests_pull_first() -> None:
    """Outputs missing from the cache in a clone with a remote: pull before re-running."""
    suggestions = status.get_suggestions(
        stale_count=2,
        modified_count=0,
        push_count=0,
        pull_count=0,
        missing_outputs_count=2,
        remote_configured=True,
    )

    assert suggestions[0] == "Run `pivot pull` to restore outputs of 2 stages from the remote"
    assert "pivot repro" in suggestions[1]


def test_suggestions_missing_outputs_without_remote_omits_pull() -> None:
    """Without a remote there is nothing to pull from; only repro applies."""
    suggestions = status.get_suggestions(
        stale_count=2,
        modified_count=0,
        push_count=0,
        pull_count=0,
        missing_outputs_count=2,
        remote_configured=False,
    )

    assert len(suggestions) == 1
    assert "pivot repro" in suggestions[0]


@pytest.mark.parametrize(
    ("count", "expected"),
    [
        (1, "Run `pivot pull` to fetch the objects 1 stage read by hash from the remote"),
        (3, "Run `pivot pull` to fetch the objects 3 stages read by hash from the remote"),
    ],
)
def test_suggestions_missing_read_objects_with_remote_suggests_pull_first(
    count: int, expected: str
) -> None:
    """Objects stages read by hash are missing from the cache, and the remote may hold them:
    pull fetches them, so it comes before re-running the stages."""
    suggestions = status.get_suggestions(
        stale_count=count,
        modified_count=0,
        push_count=0,
        pull_count=0,
        missing_reads_count=count,
        remote_configured=True,
    )

    assert suggestions[0] == expected
    assert "pivot repro" in suggestions[1]


def test_suggestions_missing_read_objects_without_remote_omits_pull() -> None:
    suggestions = status.get_suggestions(
        stale_count=1,
        modified_count=0,
        push_count=0,
        pull_count=0,
        missing_reads_count=1,
        remote_configured=False,
    )

    assert len(suggestions) == 1
    assert "pivot repro" in suggestions[0]


def test_suggestions_multiple() -> None:
    """Should generate multiple suggestions when needed."""
    suggestions = status.get_suggestions(
        stale_count=2, modified_count=1, push_count=3, pull_count=1
    )

    assert len(suggestions) == 4


def test_suggestions_none_needed() -> None:
    """Should return empty list when nothing needs action."""
    suggestions = status.get_suggestions(
        stale_count=0, modified_count=0, push_count=0, pull_count=0
    )

    assert suggestions == []


@pytest.mark.parametrize(
    ("count", "expected"),
    [
        pytest.param(1, "Run `pivot repro` to remove 1 orphaned instance of mapped stages", id="1"),
        pytest.param(
            2, "Run `pivot repro` to remove 2 orphaned instances of mapped stages", id="2"
        ),
    ],
)
def test_suggestions_orphaned_instances_suggest_repro(count: int, expected: str) -> None:
    """An instance of a mapped stage whose key left its producer's listing: a run removes it."""
    suggestions = status.get_suggestions(
        stale_count=0, modified_count=0, push_count=0, pull_count=0, orphaned_instances=count
    )

    assert suggestions == [expected]


def _helper_read(path: str) -> str:
    return path


def _helper_read_pair(first: str, second: str) -> str:
    return first + second


def _helper_entries(root: pathlib.Path) -> dict[str, str]:
    """Each entry of the workspace at project root ``root`` (``.git`` and ``.pivot``, git's and
    pivot's own state, left out), by its path relative to ``root``, with its type and
    permissions (``stat.filemode``), symlinks not followed."""
    return {
        str(path.relative_to(root)): stat.filemode(path.lstat().st_mode)
        for path in root.rglob("*")
        if path.relative_to(root).parts[0] not in (".git", ".pivot")
    }


def _helper_decisions(
    pipeline: Pipeline, restorable: workspace.Effects | None = None
) -> dict[str, tuple[str | None, str | None]]:
    """Each stage's outcome and run key, explained with the tracked restores of ``restorable``
    applied first (``status.walk_run_cache``)."""
    all_stages = pipeline.snapshot()
    stage_dag = engine_graph.get_stage_dag(engine_graph.build_graph(all_stages))
    walked = status.walk_run_cache(
        engine_graph.get_execution_order(stage_dag, None),
        all_stages,
        pipeline,
        None,
        stage_dag=stage_dag,
        force=False,
        known=None,
        restorable=restorable,
    )
    explanations = list(walked.explanations.values())
    return {
        explanation["stage_name"]: (explanation.get("outcome"), explanation.get("run_key"))
        for explanation in explanations
    }


def test_dry_run_keep_going_explains_each_read_of_a_restorable_path_as_after_the_restore(
    mock_discovery: Pipeline, runner: click.testing.CliRunner
) -> None:
    """A prediction with --checkout-missing restores nothing: it leaves each entry of the
    workspace as it was, each restorable path still missing, where the run's restore brings
    each back. It decides each stage as the run decides it after that restore, for each way a
    stage reads a restorable path: dir reads an existing directory that holds the restorable
    file dir/f.txt, link a symlink to that directory, outer a directory that holds the
    restorable directory outer/inner, raw the directory that holds them all (and the symlinks
    link and alias, which its hash leaves out), and pair dir besides the subdirectory sub of the
    restorable directory images. file, images, sub and png read a restorable path or a member
    of its listing, alias reaches the restorable file inputs/x.txt through a symlink, and input
    reads the directory input, which holds none: path parts decide, so inputs/x.txt is not
    inside input, though its path starts with input's. The dependency check counts each read
    present. No stage has run, so each would run, with the run key its dependency hashes give:
    the key the prediction gives is the key after the restore, and it changes with the restore
    for each stage but input."""
    raw = mock_discovery.root / "data" / "raw"
    (raw / "dir").mkdir(parents=True)
    (raw / "dir" / "present.txt").write_text("present")
    (raw / "dir" / "f.txt").write_text("f")
    (raw / "images" / "sub").mkdir(parents=True)
    (raw / "images" / "a.png").write_text("a")
    (raw / "images" / "sub" / "b.png").write_text("b")
    (raw / "inputs").mkdir()
    (raw / "inputs" / "x.txt").write_text("x")
    (raw / "input").mkdir()
    (raw / "outer" / "inner" / "deep").mkdir(parents=True)
    (raw / "outer" / "present.txt").write_text("present")
    (raw / "outer" / "inner" / "deep" / "c.txt").write_text("c")
    for name in ("dir/f.txt", "images", "inputs/x.txt", "outer/inner"):
        tracking = runner.invoke(cli.cli, ["track", f"data/raw/{name}"])
        assert tracking.exit_code == 0, tracking.output
    (raw / "dir" / "f.txt").unlink()
    (raw / "inputs" / "x.txt").unlink()
    shutil.rmtree(raw / "images")
    shutil.rmtree(raw / "outer" / "inner")
    (raw / "link").symlink_to("dir")
    (raw / "alias").symlink_to("inputs")
    found = executor_core.verify_tracked_files(
        mock_discovery.root,
        writes=False,
        checkout_missing=True,
        tolerate_missing=True,
        outputs={},
        links_refused=helpers.links_refused(mock_discovery.root),
        published=cache.Published(config.locate_cache_dir() / "files"),
        view=workspace.DISK,
    )
    assert found.missing.paths == []
    assert list(found.restorable) == [
        str(raw / "dir" / "f.txt"),
        str(raw / "images"),
        str(raw / "inputs" / "x.txt"),
        str(raw / "outer" / "inner"),
    ]
    for name, path in {
        "dir": "dir",
        "link": "link",
        "outer": "outer",
        "raw": "",
        "sub": "images/sub",
        "alias": "alias/x.txt",
        "file": "dir/f.txt",
        "images": "images",
        "png": "images/sub/b.png",
        "input": "input",
    }.items():
        helpers.register_test_stage(
            _helper_read, name=name, deps={"path": f"data/raw/{path}".rstrip("/")}
        )
    helpers.register_test_stage(
        _helper_read_pair,
        name="pair",
        deps={"first": "data/raw/dir", "second": "data/raw/images/sub"},
    )
    restored_view = workspace.Foreseen.empty()
    restored_view.apply(found.effects)
    runnable = engine_graph.get_runnable_stages(
        mock_discovery.snapshot(),
        status._make_workspace_store(mock_discovery),
        view=restored_view,
        all_pipelines=True,
        on_error=OnError.KEEP_GOING,
        missing_tracked=found.missing.paths,
    )
    assert runnable.errors == []
    on_disk = _helper_decisions(mock_discovery)
    before = _helper_entries(mock_discovery.root)

    predicted = _helper_decisions(mock_discovery, found.effects)

    assert _helper_entries(mock_discovery.root) == before
    assert [path for path in found.restorable if os.path.lexists(path)] == []
    executor_core.verify_tracked_files(
        mock_discovery.root,
        writes=True,
        checkout_missing=True,
        links_refused=helpers.links_refused(mock_discovery.root),
        published=cache.Published(config.locate_cache_dir() / "files"),
        view=workspace.DISK,
    )
    assert [path for path in found.restorable if not os.path.lexists(path)] == []
    restored = _helper_decisions(mock_discovery)
    assert predicted == restored
    assert {outcome for outcome, _ in restored.values()} == {"run"}
    assert {name for name, decided in restored.items() if decided != on_disk[name]} == {
        f"test/{name}"
        for name in (
            "dir",
            "link",
            "outer",
            "raw",
            "sub",
            "alias",
            "file",
            "images",
            "png",
            "pair",
        )
    }


def test_walk_plan_takes_no_default_for_whether_it_saves_file_hashes(
    set_project_root: pathlib.Path, test_pipeline: Pipeline
) -> None:
    """A walk's caller names whether it saves the file hashes it reads, so no prediction of a
    run saves them by leaving it out: a call that names neither is refused."""
    (set_project_root / ".git").mkdir(exist_ok=True)
    plan = start.decision_plan(test_pipeline, None, single_stage=False, force=False)

    with pytest.raises(TypeError, match="writes"):
        status.walk_plan(test_pipeline, plan, None, force=False)  # pyright: ignore[reportCallIssue] - the missing keyword is what is refused


# =============================================================================
# A stage whose step fails
# =============================================================================


def _helper_document(runner: click.testing.CliRunner, *argv: str) -> dict[str, Any]:
    result = runner.invoke(cli.cli, list(argv))
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


# ``helpers.MAKE_USE_PIPELINE`` with p/alone beside it, over an input of its own
_MAKE_USE_ALONE_PIPELINE = """\
from pivot import Pipeline, stage


@stage
def make(text: str) -> str:
    return text.upper()


@stage
def use(made: str) -> str:
    return made + "!"


@stage
def alone(text: str) -> str:
    return text


with Pipeline("p") as pipeline:
    use(make(pipeline.input("in.txt")))
    alone(pipeline.input("alone.txt"))
"""


def _helper_alone_cannot_run(runner: click.testing.CliRunner, root: pathlib.Path) -> None:
    """Add p/alone to ``helpers.edited_producer``'s project, committed over the output its run
    writes, then take its input away: it is decided ``cannot_run`` (a missing dependency), and
    no step of it fails."""
    (root / "pipeline.py").write_text(_MAKE_USE_ALONE_PIPELINE)
    for relative in ("data/raw/alone.txt", "data/p/alone.txt"):
        (root / relative).write_text("alone")
    committed = runner.invoke(cli.cli, ["commit", "p/alone"])
    assert committed.exit_code == 0, committed.output
    (root / "data" / "raw" / "alone.txt").unlink()


@pytest.mark.parametrize("fault", helpers.RESTORE_FAULTS)
def test_every_status_view_counts_a_stage_whose_restore_fails_where_a_cannot_run_stage_counts(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    fault: Callable[[pathlib.Path, pytest.MonkeyPatch], str],
) -> None:
    """p/alone is decided ``cannot_run``; p/make is decided ``restore`` and its restore fails, so
    the run fails it. In each view of `pivot status` (text, JSON, `--explain` text and JSON)
    p/make takes the status value p/alone takes and lands in p/alone's summary bucket (stale,
    among those that will run, and in the suggestions' count), while its own line keeps its
    outcome, run key and the error as its reason. p/use, which waits on p/make, is stale too."""
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        helpers.edited_producer(runner, root)
        _helper_alone_cannot_run(runner, root)
        named = fault(root, monkeypatch)
        shown = _helper_document(runner, "status", "--stages-only", "--json")
        explained = _helper_document(runner, "status", "--stages-only", "--explain", "--json")
        text = runner.invoke(cli.cli, ["status", "--stages-only"])
        explained_text = runner.invoke(cli.cli, ["status", "--stages-only", "--explain"])

    for rows in (shown["stages"], explained["stages"]):
        by_name = {row["name"]: row for row in rows}
        assert by_name["p/alone"]["outcome"] == "cannot_run", by_name
        assert by_name["p/make"]["outcome"] == "restore", by_name
        assert isinstance(by_name["p/make"]["run_key"], str), by_name
        assert named in by_name["p/make"]["reason"], by_name
        assert by_name["p/make"]["status"] == by_name["p/alone"]["status"] == "stale", by_name
        assert (by_name["p/use"]["status"], by_name["p/use"]["outcome"]) == ("stale", "waits")
    assert explained["suggestions"] == shown["suggestions"], (explained, shown)
    assert text.exit_code == 0, text.output
    section = helpers.pipeline_section(text.stdout)
    assert section.counts == {"stages": 3, "cached": 0, "stale": 3}, text.stdout
    assert section.stages["p/make"].icon == section.stages["p/alone"].icon, text.stdout
    assert named in section.stages["p/make"].reason, text.stdout
    assert explained_text.exit_code == 0, explained_text.output
    assert helpers.explain_summary(explained_text.stderr) == {"will run": 3, "unchanged": 0}, (
        explained_text.stderr
    )
    blocks = helpers.explained_stages(explained_text.stderr)
    assert (blocks["p/make"]["Status"], blocks["p/alone"]["Status"]) == ("RESTORE", "WILL FAIL")
    assert named in blocks["p/make"]["Reason"], explained_text.stderr


def _helper_failed_lock(root: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Put a directory where p/make's lock is, so its step fails reading it, before its
    decision. The path that error names."""
    del monkeypatch
    lock_path = lock.StageLock("p/make", lock.get_stages_dir(root / ".pivot")).path
    lock_path.unlink()
    lock_path.mkdir()
    return str(lock_path)


@pytest.mark.parametrize(
    "fail",
    [
        pytest.param(
            helpers.unreadable_object,
            id="after-its-decision",
            marks=pytest.mark.skipif(os.geteuid() == 0, reason="root reads a mode-0 object"),
        ),
        pytest.param(_helper_failed_lock, id="before-its-decision"),
    ],
)
def test_a_consumer_of_a_failed_producer_names_no_change_of_the_input_it_waits_for(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    fail: Callable[[pathlib.Path, pytest.MonkeyPatch], str],
) -> None:
    """p/make's step fails, after its decision (its restore) or before it (its lock read), so
    p/use waits on p/make and takes nothing of p/make's output, which is on disk: that input has
    no hash until p/make is current, so p/use's explanation names no change of it, where it named
    it removed, and ``waits_on`` names p/make."""
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        helpers.edited_producer(runner, root)
        named = fail(root, monkeypatch)
        explained = _helper_document(runner, "status", "--explain", "--json")["stages"]

    rows = {row["name"]: row for row in explained}
    assert named in rows["p/make"]["reason"], rows
    used = rows["p/use"]
    assert (used["outcome"], used["upstream_stale"]) == ("waits", ["p/make"]), used
    assert used["dep_changes"] == [], used


def test_status_of_a_target_names_a_failed_step_once(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """`pivot status p/use` walks the run of the target, from which its rows and its orphan and
    lock-file reports all come. p/make's lock is a directory, so its step fails, and the warning
    that names that lock appears once."""
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        helpers.edited_producer(runner, root)
        lock_path = lock.StageLock("p/make", lock.get_stages_dir(root / ".pivot")).path
        lock_path.unlink()
        lock_path.mkdir()

        result = runner.invoke(cli.cli, ["status", "--json", "p/use"])

    assert result.exit_code == 0, result.output
    rows = {row["name"]: row for row in json.loads(result.stdout)["stages"]}
    assert (rows["p/make"]["outcome"], rows["p/use"]["outcome"]) == ("cannot_run", "waits")
    assert str(lock_path) in rows["p/make"]["reason"], rows
    assert len([line for line in result.stderr.splitlines() if str(lock_path) in line]) == 1, (
        result.stderr
    )


# p/produce, the producer of the mapped stage p/mapped, reads globals(), which its fingerprint
# refuses
_BROKEN_PRODUCER_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def produce() -> Annotated[dict[str, str], directory]:
    return {f"part{len(globals())}.txt": "part"}


@stage
def mapped(part: str) -> str:
    return part.upper()


with Pipeline("p") as pipeline:
    mapped(pipeline.map(produce()))
"""


def test_expand_current_refuses_over_an_unfingerprintable_producer_with_its_steps_error(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, mocker: MockerFixture
) -> None:
    """p/produce cannot be fingerprinted, so its step in the walk of the producers fails, and the
    expansion refuses p/mapped with that step's error, which the walk keeps: p/produce is
    fingerprinted once, in its step."""
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        (root / "pipeline.py").write_text(_BROKEN_PRODUCER_PIPELINE)
        pipeline = discovery.discover_pipeline(root)
        assert pipeline is not None, "the project defines a pipeline"
        fingerprinted = mocker.spy(registry.StageRegistry, "ensure_fingerprint")

        result, walked = status.expand_current(pipeline)

    attempts = [call for call in fingerprinted.call_args_list if call.args[1] == "p/produce"]
    assert len(attempts) == 1, fingerprinted.call_args_list
    reason = walked.explanations["p/produce"]["reason"]
    assert "globals()" in reason, reason
    assert result["refused"] == {"p/mapped"}
    assert result["not_expanded"] == {"p/mapped": reason}


# p/plan, whose parameter params.yaml sets, writes the directory p/cut is mapped over
_PARAMS_PRODUCER_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, StageParams, directory, stage


class PlanParams(StageParams):
    n: int = 1


@stage
def plan(params: PlanParams) -> Annotated[dict[str, str], directory]:
    return {f"k{params.n}.txt": "k"}


@stage
def cut(part: str) -> str:
    return part.upper()


with Pipeline("p") as pipeline:
    cut(pipeline.map(plan(params=PlanParams())))
"""


def _helper_params_gone(root: pathlib.Path) -> None:
    """params.yaml, which is tracked, missing: the checkout's restore brings it back."""
    (root / "params.yaml").unlink()


def _helper_params_kept(root: pathlib.Path) -> None:
    """params.yaml on disk as it was committed."""
    del root


@pytest.mark.parametrize(
    "arrange",
    [
        pytest.param(_helper_params_gone, id="params-yaml-the-checkout-restores"),
        pytest.param(_helper_params_kept, id="params-yaml-on-disk-control"),
    ],
)
def test_expand_current_reads_params_yaml_as_the_checkouts_restores_leave_it(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    arrange: Callable[[pathlib.Path], None],
) -> None:
    """p/plan was committed with n 2 from params.yaml, which is tracked. Where params.yaml is
    missing, the checkout's restore of the tracked files brings it back before any stage reads
    it (``restorable``), so the expansion decides p/plan with n 2, as on disk in the control:
    p/plan is current and p/cut expands over k2. Read as the disk holds it before the restore,
    params.yaml would be absent, n 1, and p/plan stale."""
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        (root / "pipeline.py").write_text(_PARAMS_PRODUCER_PIPELINE)
        (root / "params.yaml").write_text("p/plan:\n  n: 2\n")
        (root / "data" / "p" / "plan").mkdir(parents=True)
        (root / "data" / "p" / "plan" / "k2.txt").write_text("k")
        (root / "data" / "p" / "cut@k2.txt").write_text("K")
        done = [runner.invoke(cli.cli, args) for args in (["commit"], ["track", "params.yaml"])]
        assert [result.exit_code for result in done] == [0, 0], [r.output for r in done]
        arrange(root)
        pipeline = discovery.discover_pipeline(root)
        assert pipeline is not None, "the project defines a pipeline"
        restorable = cli_helpers.restorable_tracked_files(
            config.locate_cache_dir() / "files",
            track.discover_pvt_files(root, view=workspace.DISK, published=None),
            checkout_modes=config.get_checkout_mode_order(),
            view=workspace.DISK,
        )

        result, _ = status.expand_current(pipeline, restorable=restorable, writes=False)

    assert result["expanded"] == {"p/cut": ["p/cut@k2"]}, result


_SHARED_BODY_IMPORT = """\
from pivot import Pipeline, stage


@stage
def a() -> str:
    import vr_missing_status_library

    return str(vr_missing_status_library.VALUE)


@stage
def b() -> str:
    import vr_missing_status_library

    return str(vr_missing_status_library.VALUE)


with Pipeline("p") as pipeline:
    a()
    b()
"""


@pytest.mark.parametrize("dry_run", [False, True], ids=["status", "dry-run"])
def test_a_plan_walk_shares_its_disk_module_lookups_across_stages(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture, dry_run: bool
) -> None:
    """Both stages read one missing library name and one unloaded project's source digest.
    Each disk read is shared, not asked again after every stage's separate attempt."""
    pipeline = helpers.discover_project(tmp_path, monkeypatch, {}, _SHARED_BODY_IMPORT)
    source = tmp_path / "project" / "vr_status_source.py"
    source.write_text("VALUE = 1\n")
    module = types.ModuleType("vr_status_source")
    module.__file__ = str(source)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    answered = mocker.spy(fingerprint, "_answer")
    if dry_run:
        plan = start.plan(
            pipeline,
            None,
            single_stage=False,
            force=False,
            on_error=OnError.FAIL,
            all_pipelines=False,
            allow_uncached_incremental=False,
            checkout_missing=False,
            resource_capacity={},
            cpu_capacity=1,
            cache_dir=config.locate_cache_dir(),
            writes=False,
        )
        walked = status.walk_plan(pipeline, plan, None, force=False, writes=False)
    else:
        _, walked = status.walk_decisions(
            pipeline, None, None, None, single_stage=False, force=False
        )
    assert set(walked.explanations) == {"p/a", "p/b"}
    reads = {
        read: sum(
            call.args[0] == read and lock.view_of(call.args[1]) is workspace.DISK
            for call in answered.call_args_list
        )
        for read in (("user", "vr_missing_status_library"), ("digest", str(source)))
    }
    assert reads == {("user", "vr_missing_status_library"): 1, ("digest", str(source)): 1}
