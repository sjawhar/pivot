"""Orphaned lock detection scans the state directories the engine writes locks and listings to."""

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING, Annotated

from pivot import compose, config, status
from pivot.storage import cache, disk, lock, workspace
from pivot.types import ArtifactIdentity, LockData
from tests import helpers

if TYPE_CHECKING:
    import pathlib

    import pytest

    from pivot.registry import PipelineLike as Pipeline
    from pivot.storage.listing import HashedDirectory


def _helper_train() -> str:
    return "trained"


def _helper_images(corpus: str) -> Annotated[dict[str, str], compose.directory]:
    return {"part.csv": corpus}


def _hashed_tree(root: pathlib.Path) -> HashedDirectory:
    """A real one-file directory, hashed as a stage hashes a directory output or input."""
    root.mkdir(parents=True)
    (root / "part.csv").write_text("a,b\n")
    return cache.hash_directory(root, view=disk.DISK, published=None)


def _write_lock(
    state_dir: pathlib.Path,
    stage_name: str,
    hashed: HashedDirectory,
    *,
    output_keys: tuple[str | None, ...] = (),
    inputs: dict[str, str] | None = None,
) -> None:
    """Write a stage's lock, and the listing of each directory output and input it records,
    with the writer a run uses: an output of each of ``output_keys``, an input of each name of
    ``inputs`` at its path there."""
    record = hashed["record"]
    lock.StageLock(stage_name, lock.get_stages_dir(state_dir)).write(
        LockData(
            code_manifest={},
            params={},
            dep_hashes={ArtifactIdentity(name, None): record for name in inputs or {}},
            output_hashes={ArtifactIdentity(stage_name, key): record for key in output_keys},
        ),
        hashed_dirs={record["hash"]: hashed},
        input_paths={ArtifactIdentity(name, None): path for name, path in (inputs or {}).items()},
    )


def _helper_register(
    pipeline: Pipeline, name: str, state_dir: pathlib.Path, *, directory: bool = False
) -> str:
    """Register stage ``name`` in ``pipeline`` with its locks in ``state_dir``: one that writes
    a file, or, with ``directory``, one that reads the input `corpus` and writes a directory.
    Returns its registered name."""
    if directory:
        helpers.register_test_stage(
            _helper_images, name=name, deps={"corpus": "corpus"}, pipeline=pipeline
        )
    else:
        helpers.register_test_stage(_helper_train, name=name, pipeline=pipeline)
    registered = f"{pipeline.name}/{name}"
    pipeline.get_stage(registered)["state_dir"] = state_dir
    return registered


def test_find_orphaned_lock_files_scans_each_stage_state_dir(
    set_project_root: pathlib.Path,
    test_pipeline: Pipeline,
) -> None:
    """Each stage's state dir is scanned; a registered output's or input's listing is kept."""
    hashed = _hashed_tree(set_project_root / "tree")
    main_state_dir = set_project_root / ".pivot"
    sub_state_dir = set_project_root / "sub" / ".pivot"
    main = _helper_register(test_pipeline, "main_train", main_state_dir)
    sub = _helper_register(test_pipeline, "sub_train", sub_state_dir, directory=True)
    _write_lock(main_state_dir, main, hashed)
    _write_lock(sub_state_dir, sub, hashed, output_keys=(None,), inputs={"corpus": "corpus"})
    _write_lock(
        sub_state_dir,
        "sub/renamed_away",
        hashed,
        output_keys=("images",),
        inputs={"old_corpus": "data/raw/old_corpus"},
    )

    assert status.find_orphaned_lock_files(test_pipeline, None) == [
        "=inputs/data%2Fraw%2Fold_corpus.listing",
        "sub/renamed_away",
        "sub/renamed_away=images.listing",
    ]


def test_find_orphaned_lock_files_includes_default_dir_with_only_custom_stages(
    set_project_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    test_pipeline: Pipeline,
) -> None:
    """A custom stage dir does not suppress cleanup of stale locks and listings in the default."""
    hashed = _hashed_tree(set_project_root / "tree")
    default_state_dir = set_project_root / ".pivot"
    custom_state_dir = set_project_root / "custom" / ".pivot"
    monkeypatch.setattr(config, "locate_state_dir", lambda: default_state_dir)
    custom = _helper_register(test_pipeline, "custom_train", custom_state_dir, directory=True)
    _write_lock(custom_state_dir, custom, hashed, output_keys=(None,))
    _write_lock(default_state_dir, "deleted/train", hashed, output_keys=("images",))

    assert status.find_orphaned_lock_files(test_pipeline, None) == [
        "deleted/train",
        "deleted/train=images.listing",
    ]


def test_find_orphaned_lock_files_detects_a_stage_moved_to_another_state_dir(
    set_project_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    test_pipeline: Pipeline,
) -> None:
    """A stage lock left in its former state directory no longer represents its registered stage."""
    hashed = _hashed_tree(set_project_root / "tree")
    default_state_dir = set_project_root / ".pivot"
    custom_state_dir = set_project_root / "custom" / ".pivot"
    monkeypatch.setattr(config, "locate_state_dir", lambda: default_state_dir)
    train = _helper_register(test_pipeline, "train", custom_state_dir, directory=True)
    _write_lock(custom_state_dir, train, hashed, output_keys=(None,))
    _write_lock(default_state_dir, train, hashed, output_keys=(None,))

    assert status.find_orphaned_lock_files(test_pipeline, None) == [
        "test/train",
        "test/train=.listing",
    ]


def test_find_orphaned_lock_files_scans_default_dir_without_stages(
    set_project_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    test_pipeline: Pipeline,
) -> None:
    """Deleting every stage does not hide stale locks and listings in the default directory."""
    hashed = _hashed_tree(set_project_root / "tree")
    default_state_dir = set_project_root / ".pivot"
    monkeypatch.setattr(config, "locate_state_dir", lambda: default_state_dir)
    _write_lock(
        default_state_dir,
        "deleted/train",
        hashed,
        output_keys=("images",),
        inputs={"corpus": "data/raw/corpus"},
    )

    assert status.find_orphaned_lock_files(test_pipeline, None) == [
        "=inputs/data%2Fraw%2Fcorpus.listing",
        "deleted/train",
        "deleted/train=images.listing",
    ]


def _helper_reported(pipeline: Pipeline, view: workspace.Foreseen) -> list[str]:
    """The lock files ``pivot status`` reports for a project with no stage, read through
    ``view``, a walk's that decided no stage."""
    return status.find_orphaned_lock_files(
        pipeline, status.no_walk()._replace(stores=lock.ForeseenStores(cache.Published(None), view))
    )


def test_find_orphaned_lock_files_reads_a_lock_link_into_a_removed_output_as_absent(
    set_project_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    test_pipeline: Pipeline,
) -> None:
    """``.pivot/stages/old.lock`` is a symlink to ``../../data/S@a/old.lock``, and no stage is
    named ``old``. ``data/S@a`` is the output of an old instance, which the run removes first:
    the link then dangles, and the run's report names no ``old``. ``pivot status`` reads the
    report through the view of that removal and names none either."""
    default_state_dir = set_project_root / ".pivot"
    monkeypatch.setattr(config, "locate_state_dir", lambda: default_state_dir)
    removed = set_project_root / "data" / "S@a"
    removed.mkdir(parents=True)
    (removed / "old.lock").write_text("")
    stages_dir = lock.get_stages_dir(default_state_dir)
    stages_dir.mkdir(parents=True)
    (stages_dir / "old.lock").symlink_to("../../data/S@a/old.lock")
    view = workspace.Foreseen.empty()
    view.remove([removed])

    before = _helper_reported(test_pipeline, workspace.Foreseen.empty())
    foreseen = _helper_reported(test_pipeline, view)
    shutil.rmtree(removed)
    after = _helper_reported(test_pipeline, workspace.Foreseen.empty())

    assert before == ["old"]
    assert foreseen == after == []
