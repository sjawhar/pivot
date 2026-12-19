"""Shared project builds publish only complete projects."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from tests import helpers

if TYPE_CHECKING:
    import pathlib


def test_a_failed_shared_build_leaves_the_next_builder_an_empty_directory(
    tmp_path: pathlib.Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    projects = helpers.SharedProjects(tmp_path_factory, f"shared-{tmp_path.name}")
    failure = RuntimeError("build failed")

    def failing(root: pathlib.Path) -> None:
        partial = root / "partial"
        partial.mkdir()
        (partial / "value").write_text("unfinished")
        partial.chmod(0o500)
        raise failure

    def succeeding(root: pathlib.Path) -> None:
        assert list(root.iterdir()) == []
        (root / "value").write_text("complete")

    with pytest.raises(RuntimeError) as raised:
        projects.copy("project", failing, tmp_path / "first")
    assert raised.value is failure

    projects.copy("project", succeeding, tmp_path / "second")

    assert [entry.name for entry in (tmp_path / "second").iterdir()] == ["value"]
    assert (tmp_path / "second" / "value").read_text() == "complete"


def test_a_failed_isolated_build_discards_its_project_and_home(
    tmp_path: pathlib.Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    projects = helpers.SharedProjects(tmp_path_factory, f"shared-{tmp_path.name}")
    root = tmp_path / "project"
    root.mkdir()
    for name in (".pivot", ".git"):
        (root / name).mkdir()
    failure = RuntimeError("isolated build failed")

    def failing(built: pathlib.Path, home: pathlib.Path) -> None:
        (built / "partial").write_text("unfinished")
        (home / "partial").write_text("unfinished home")
        raise failure

    def succeeding(built: pathlib.Path, home: pathlib.Path) -> None:
        assert sorted(entry.name for entry in built.iterdir()) == [".git", ".pivot"]
        assert list(home.iterdir()) == []
        (built / "value").write_text("complete")

    with pytest.raises(RuntimeError) as raised:
        projects.isolated_project("project", failing, root)
    assert raised.value is failure
    for name in (".pivot", ".git"):
        (root / name).mkdir()

    projects.isolated_project("project", succeeding, root)

    assert sorted(entry.name for entry in root.iterdir()) == [".git", ".pivot", "value"]
    assert (root / "value").read_text() == "complete"
