"""A cache directory that also holds the user's own files keeps them visible to git.

Pivot writes the cache's `*` ignore file only into a cache directory it creates, never into one
that exists, whatever the names in it: a directory of the user's called `files`, the name of
Pivot's object store, is the user's all the same. A writer that finds such a cache without the
file warns once instead.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import pytest

from tests import helpers

if TYPE_CHECKING:
    import pathlib

_PIPELINE = """\
from pivot import Pipeline, stage


@stage
def process(value: str) -> str:
    return value.upper()


with Pipeline("test") as pipeline:
    process(pipeline.input("input.txt", t=str))
"""


def _helper_project(tmp_path: pathlib.Path, users_dir: str) -> tuple[pathlib.Path, pathlib.Path]:
    """A git project whose cache is `shared/`, with one file of the user's under
    `shared/<users_dir>/`, and nothing run yet: its root and its home."""
    root, home = helpers.git_project(tmp_path)
    (root / ".pivot" / "config.yaml").write_text("cache:\n  dir: shared\n")
    (root / "pipeline.py").write_text(_PIPELINE)
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "input.txt").write_text("input\n")
    users = root / "shared" / users_dir
    users.mkdir(parents=True)
    (users / "user.csv").write_text("a,b\n1,2\n")
    listed = helpers.run_cli(
        root, home, "git", "status", "--porcelain", "--untracked-files=all", "--", "shared"
    )
    assert listed.stdout.splitlines() == [f"?? shared/{users_dir}/user.csv"], listed.stdout
    return root, home


@pytest.mark.parametrize(
    "users_dir",
    [
        pytest.param("raw", id="a-name-pivot-never-makes-in-a-cache"),
        pytest.param("files", id="the-name-pivots-object-store-has"),
    ],
)
def test_repro_keeps_the_users_files_in_the_cache_directory_visible_to_git(
    tmp_path: pathlib.Path, users_dir: str
) -> None:
    root, home = _helper_project(tmp_path, users_dir)

    result = helpers.run_pivot(root, home, "repro")

    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    listed = helpers.run_cli(
        root,
        home,
        "git",
        "status",
        "--porcelain",
        "--untracked-files=all",
        "--",
        f"shared/{users_dir}/user.csv",
    )
    assert listed.stdout.splitlines() == [f"?? shared/{users_dir}/user.csv"], (
        f"pivot hid the user's file: {(root / 'shared' / '.gitignore').read_bytes()!r}"
        if os.path.lexists(root / "shared" / ".gitignore")
        else listed.stdout
    )
    assert not os.path.lexists(root / "shared" / ".gitignore")
    warnings = [line for line in output.splitlines() if "shared" in line and ".gitignore" in line]
    assert len(warnings) == 1, output
