"""An edit while `pivot repro` runs, with ``core.watch_undeclared`` off and on.

Each edit comes after Pivot has read the file and before the stage that uses it starts, or, for an
input of the stage, after the stage's last read of it and before the stage ends. The next `pivot
repro` runs the stage, whose result holds the new value, and the one after it keeps that result.
The test and the stages wait for each other by files."""

from __future__ import annotations

import json
import subprocess
import time
from typing import TYPE_CHECKING, NamedTuple

import pytest
import yaml

from tests import helpers
from tests.cli import test_undeclared as watched

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Mapping

# ``waits`` holds the run until the edit is made; ``use`` starts after it.
_BEFORE_USE = """
import pathlib
import time

import helper
from pivot import Pipeline, StageParams, stage

_SIGNALS = {signals!r}


@stage
def waits() -> dict:
    pathlib.Path(_SIGNALS, "started").touch()
    while not pathlib.Path(_SIGNALS, "edited").exists():
        time.sleep(0.01)
    return {{"made": 1}}


class UseParams(StageParams):
    level: int = 1


@stage
def use(made: dict, params: UseParams) -> dict:
    return {{"code": "old", "params": params.level, "helper": helper.LEVEL}}


with Pipeline("p") as pipeline:
    use(waits(), params=UseParams(level=1))
"""

# Pivot reads the input, then ``use`` runs and holds the run until the edit is made.
_AFTER_READ = """
import pathlib
import time

from pivot import Pipeline, stage

_SIGNALS = {signals!r}


@stage
def use(a: str) -> dict:
    pathlib.Path(_SIGNALS, "started").touch()
    while not pathlib.Path(_SIGNALS, "edited").exists():
        time.sleep(0.01)
    return {{"a": a}}


with Pipeline("p") as pipeline:
    use(pipeline.input("a.txt"))
"""

_OLD = {"code": "old", "params": 1, "helper": 1}


class _Case(NamedTuple):
    pipeline: str
    files: dict[str, str]
    """What the project holds before the first run, beside ``pipeline.py``."""
    edited: str
    """The file that the edit writes, from the project's root."""
    text: str
    """What the edit writes there; ``{signals}`` is filled in as in ``pipeline``."""
    old: Mapping[str, object]
    new: Mapping[str, object]


_CASES = [
    pytest.param(
        _Case(
            _BEFORE_USE,
            {"helper.py": "LEVEL = 1\n", "params.yaml": "p/use:\n  level: 1\n"},
            "pipeline.py",
            _BEFORE_USE.replace('"code": "old"', '"code": "new"'),
            _OLD,
            {**_OLD, "code": "new"},
        ),
        id="the-stages-code",
    ),
    pytest.param(
        _Case(
            _BEFORE_USE,
            {"helper.py": "LEVEL = 1\n"},
            "pipeline.py",
            _BEFORE_USE.replace("UseParams(level=1)", "UseParams(level=2)"),
            _OLD,
            {**_OLD, "params": 2},
        ),
        id="a-parameters-value-in-the-pipeline",
    ),
    pytest.param(
        _Case(
            _BEFORE_USE,
            {"helper.py": "LEVEL = 1\n", "params.yaml": "p/use:\n  level: 1\n"},
            "params.yaml",
            "p/use:\n  level: 2\n",
            _OLD,
            {**_OLD, "params": 2},
        ),
        id="params-yaml-changed",
    ),
    pytest.param(
        _Case(
            _BEFORE_USE,
            {"helper.py": "LEVEL = 1\n"},
            "params.yaml",
            "p/use:\n  level: 2\n",
            _OLD,
            {**_OLD, "params": 2},
        ),
        id="params-yaml-new",
    ),
    pytest.param(
        _Case(
            _BEFORE_USE,
            {"helper.py": "LEVEL = 1\n", "params.yaml": "p/use:\n  level: 1\n"},
            "helper.py",
            "LEVEL = 2\n",
            _OLD,
            {**_OLD, "helper": 2},
        ),
        id="a-module-that-the-pipeline-imports",
    ),
    pytest.param(
        _Case(_AFTER_READ, {"data/raw/a.txt": "1"}, "data/raw/a.txt", "2", {"a": "1"}, {"a": "2"}),
        id="an-input-after-the-stages-last-read",
    ),
]


@pytest.fixture(params=[False, True], ids=["setting-off", "setting-on"])
def project(request: pytest.FixtureRequest, tmp_path: pathlib.Path) -> watched._Project:
    made = watched._Project(tmp_path / "project", tmp_path / "home", {"PYTHONHASHSEED": None})
    made.home.mkdir()
    (made.root / ".git").mkdir(parents=True)
    (tmp_path / "signals").mkdir()
    made.pivot("init")
    made.pivot("config", "set", "core.watch_undeclared", str(request.param).lower())
    return made


def _helper_result(project: watched._Project) -> object:
    return yaml.safe_load((project.root / "data" / "p" / "use.yaml").read_text())


def _helper_ran(output: str) -> set[str]:
    """The stages a ``repro --jsonl`` ran, by name."""
    events = [json.loads(line) for line in output.splitlines() if line.startswith("{")]
    return {
        event["stage"].removeprefix("p/")
        for event in events
        if event["type"] == "stage_complete" and event["outcome"] == "run"
    }


def _helper_repro_with_an_edit(project: watched._Project, edited: str, text: str) -> set[str]:
    """Run `pivot repro`; once a stage says it started, write ``text`` to ``edited`` and let the
    stage go on. The stages the run ran."""
    signals = project.root.parent / "signals"
    with subprocess.Popen(
        [helpers.PIVOT, "repro", "--jsonl"],
        cwd=project.root,
        env=helpers.cli_env(project.home, **project.env),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    ) as run:
        try:
            until = time.monotonic() + 300
            while not (signals / "started").exists():
                assert run.poll() is None, run.communicate()[0]
                assert time.monotonic() < until, "no stage started"
                time.sleep(0.01)
            project.write(edited, text)
            (signals / "edited").touch()
            said = run.communicate(timeout=300)[0]
        finally:
            run.kill()
    assert run.returncode == 0, said
    return _helper_ran(said)


@pytest.mark.parametrize("case", _CASES)
def test_the_next_run_runs_the_stage_with_the_edit_and_the_one_after_keeps_it(
    project: watched._Project, case: _Case
) -> None:
    signals = str(project.root.parent / "signals")
    for name, text in {"pipeline.py": case.pipeline, **case.files}.items():
        project.write(name, text.format(signals=signals))

    edit = case.text.format(signals=signals)
    assert "use" in _helper_repro_with_an_edit(project, case.edited, edit)
    assert _helper_result(project) == case.old, "the run that was going kept what it read"

    assert "use" in project.repro(), "the edit runs the stage"
    assert _helper_result(project) == case.new

    assert project.repro() == {}
    assert _helper_result(project) == case.new
