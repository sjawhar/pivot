"""`pivot` on a machine for which the engine has no library that hears C code and programs, as a Mac or
Linux on arm64: the engine decides what runs. On Linux what Python itself opens is heard all the same,
and on a Mac nobody watches what a stage uses undeclared.

The job `pivot on macOS` runs this file on such a machine. Elsewhere the library is taken away."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

import pytest

from pivot import undeclared
from tests.cli import test_undeclared as watched

if TYPE_CHECKING:
    import pathlib

_PIPELINE = """
from pivot import StageParams


class Level(StageParams):
    level: int = 1


@stage
def one(a: str, params: Level) -> str:
    return a + str(params.level) + open("table.txt").read()


with Pipeline("p") as pipeline:
    one(pipeline.input("a.txt"), params=Level())
"""


@pytest.fixture
def project(tmp_path: pathlib.Path) -> watched._Project:
    """A project whose setting is on and whose stage also reads a file that it does not declare."""
    made = watched._Project(tmp_path / "project", tmp_path / "home", {"PYTHONHASHSEED": None})
    (made.root / ".git").mkdir(parents=True)
    patch = made.home / "patch"
    patch.mkdir(parents=True)
    if sys.platform == "linux":
        (patch / "sitecustomize.py").write_text(
            "import incremental_python\nincremental_python.watch_library = lambda: None\n"
        )
    made.env["PYTHONPATH"] = str(patch)
    made.pivot("init")
    made.pivot("config", "set", "core.watch_undeclared", "true")
    made.write("data/raw/a.txt", "1")
    made.write("table.txt", "1")
    made.write_pipeline(_PIPELINE)
    return made


def test_stage_runs_for_each_change_it_declares_and_is_kept_else(project: watched._Project) -> None:
    done = project.pivot("repro")
    assert "core.watch_undeclared" not in done.stdout + done.stderr, "the user can change nothing"
    assert project.repro() == {}

    project.write("data/raw/a.txt", "2")
    assert set(project.repro()) == {"one"}
    project.write(
        "pipeline.py", watched._IMPORTS + _PIPELINE.replace("level: int = 1", "level: int = 2")
    )
    assert set(project.repro()) == {"one"}
    code = _PIPELINE.replace("level: int = 1", "level: int = 2").replace(
        "return a", 'return "" + a'
    )
    project.write_pipeline(code)
    assert set(project.repro()) == {"one"}
    assert project.repro() == {}


@pytest.mark.skipif(sys.platform != "linux", reason="nobody watches there")
def test_what_python_opens_is_heard_on_linux(project: watched._Project) -> None:
    project.repro()
    project.write("table.txt", "2")
    assert set(project.repro()) == {"one"}
    assert project.repro() == {}


@pytest.mark.skipif(sys.platform == "linux", reason="what Python opens is heard there")
def test_status_says_that_nobody_watched(project: watched._Project) -> None:
    project.repro()
    project.write("table.txt", "2")
    assert project.repro() == {}, "nobody heard that the stage reads it"

    shown = project.status()["one"]
    why = list(undeclared.NO_RECORD.unknown)
    assert (shown["status"], shown["unknown"]) == ("cached", why)
    shown = project.pivot("status", "--explain")
    assert why[0] in shown.stdout + shown.stderr


def test_commit_takes_a_result_by_the_same_comparison(project: watched._Project) -> None:
    project.repro()
    project.write("data/raw/a.txt", "2")
    assert project.status()["one"]["outcome"] == "run"
    project.pivot("commit", "p/one")
    assert project.repro() == {}
