"""``excused`` in the settings, by the commands: a change of what one line excuses starts no stage
under ``core.watch_undeclared``, and each of them names that line and its reason."""

from __future__ import annotations

import json
import pathlib
import tempfile
from typing import TYPE_CHECKING, Any

import pytest

from tests.cli import test_undeclared as watched

if TYPE_CHECKING:
    from collections.abc import Generator

_WHY = "only names the build"
_SAID = "excused in the settings"
_USES_BOTH = """
@stage
def one(a: str) -> str:
    return a + os.environ.get("BUILD_ID", "") + open("table.yaml").read()


@stage
def two(a: str) -> str:
    return a + os.environ.get("BUILD_ID", "")


with Pipeline("p") as pipeline:
    one(pipeline.input("a.txt"))
    two(pipeline.input("a.txt"))
"""


@pytest.fixture
def project(tmp_path: pathlib.Path) -> watched._Project:
    # What lies on Python's path counts as installed, and the suite puts ``outside``'s folder there
    env: dict[str, str | None] = {"PYTHONHASHSEED": None, "PYTHONPATH": None}
    made = watched._Project(tmp_path / "project", tmp_path / "home", env)
    made.home.mkdir()
    (made.root / ".git").mkdir(parents=True)
    made.pivot("init")
    made.pivot("config", "set", "core.watch_undeclared", "true")
    made.pivot("config", "set", "core.max_workers", "1")
    made.write("data/raw/a.txt", "1")
    return made


@pytest.fixture
def outside() -> Generator[pathlib.Path]:
    """A file outside the project. Not in pytest's own folder, which lies where each name is taken
    for another one in each session."""
    with tempfile.TemporaryDirectory(
        prefix=".outside-", dir=pathlib.Path(__file__).parent
    ) as folder:
        file = pathlib.Path(folder) / "level.conf"
        file.write_text("1")
        yield file


def _helper_said(project: watched._Project, *args: str) -> str:
    done = project.pivot(*args, exit_code=None)
    return done.stdout + done.stderr


def _helper_texts(project: watched._Project) -> dict[str, str]:
    """What each command prints for people of the stages it keeps or runs, without running one."""
    commands = {
        "status": ("status", "--stages-only"),
        "explain": ("status", "--stages-only", "--explain"),
        "dry run": ("repro", "--dry-run"),
        "explained run": ("repro", "--explain"),
        "verify": ("verify",),
    }
    return {name: _helper_said(project, *args) for name, args in commands.items()}


def _helper_rows(project: watched._Project) -> dict[str, dict[str, Any]]:
    """The same commands' JSON of the stage ``p/one``."""
    status, explained, dry, verify = (
        json.loads(project.pivot(*args, exit_code=None).stdout)["stages"]
        for args in (
            ("status", "--stages-only", "--json"),
            ("status", "--stages-only", "--explain", "--json"),
            ("repro", "--dry-run", "--json"),
            ("verify", "--json"),
        )
    )
    rows = {"status": status, "explain": explained, "verify": verify}
    found = {name: {row["name"]: row for row in of}["p/one"] for name, of in rows.items()}
    return {**found, "dry run": dry["p/one"]}


def _helper_completed(project: watched._Project) -> dict[str, dict[str, Any]]:
    """The event of each stage of a run."""
    done = project.pivot("repro", "--jsonl")
    events = [json.loads(line) for line in done.stdout.splitlines() if line.startswith("{")]
    return {event["stage"]: event for event in events if event["type"] == "stage_complete"}


@pytest.mark.parametrize("kind", ["variable", "file"])
def test_excused_change_starts_no_stage_and_every_command_names_the_reason(
    project: watched._Project, outside: pathlib.Path, kind: str
) -> None:
    used = {"variable": 'os.environ["BUILD_ID"]', "file": f'open("{outside}").read()'}[kind]
    name = {"variable": "BUILD_ID", "file": str(outside)}[kind]
    line = f"{name} changed; excused in the settings: {_WHY}"
    project.env["BUILD_ID"] = "1"
    project.write_pipeline(watched._ONE_STAGE.format(used=used))
    assert project.repro() == {"one": "No previous run"}
    project.pivot("config", "set", f"excused.{name}", _WHY)
    same = _helper_texts(project)
    assert {command for command, text in same.items() if _SAID in text} == set()
    assert {name for name, row in _helper_rows(project).items() if "excused" in row} == set()

    project.env["BUILD_ID"] = "2"
    outside.write_text("2")
    texts = _helper_texts(project)
    texts["run"] = _helper_said(project, "repro")
    assert {command: text.count(f"  {line}\n") for command, text in texts.items()} == dict.fromkeys(
        texts, 1
    )
    rows = _helper_rows(project)
    rows["run"] = _helper_completed(project)["p/one"]
    assert {command: row["excused"] for command, row in rows.items()} == dict.fromkeys(rows, [line])
    told = [(rows[one]["outcome"], rows[one]["reason"]) for one in ("status", "dry run", "run")]
    assert told == [("skip", "unchanged")] * 3
    assert (rows["status"]["status"], rows["verify"]["status"]) == ("cached", "passed")
    project.pivot("verify")

    # Without the line, the result is compared with what the run that made it had
    project.pivot("config", "unset", f"excused.{name}")
    shown = f"the environment variable {name}" if kind == "variable" else name
    assert project.repro() == {"one": watched._reason(shown)}


def test_change_of_something_else_runs_the_stage_and_the_excuse_is_still_named(
    project: watched._Project,
) -> None:
    line = f"BUILD_ID changed; excused in the settings: {_WHY}"
    project.write("table.yaml", "1")
    project.write_pipeline(_USES_BOTH)
    project.pivot("config", "set", "excused.BUILD_ID", _WHY)
    assert list(project.repro()) == ["one", "two"]

    project.env["BUILD_ID"] = "2"
    project.write("table.yaml", "2")
    texts = _helper_texts(project)
    assert {name: text.count(line) for name, text in texts.items()} == {
        "status": 1,
        "explain": 2,
        "dry run": 1,
        "explained run": 2,
        "verify": 1,
    }
    assert f"  {line} (2 stages)\n" in texts["status"]
    rows = _helper_rows(project)
    assert {row["reason"] for row in rows.values()} == {watched._reason("table.yaml")}
    assert rows["verify"]["status"] == "failed"
    rows |= {f"run of {stage}": row for stage, row in _helper_completed(project).items()}
    assert {name: row["excused"] for name, row in rows.items()} == dict.fromkeys(rows, [line])
    assert (rows["run of p/one"]["outcome"], rows["run of p/two"]["outcome"]) == ("run", "skip")
    assert rows["run of p/one"]["reason"] == watched._reason("table.yaml")

    # The stage that ran had the variable as it is now. The other one's result did not.
    assert "excused" not in _helper_completed(project)["p/one"]
    project.pivot("config", "unset", "excused.BUILD_ID")
    assert project.repro() == {"two": watched._reason("the environment variable BUILD_ID")}


def test_excuse_of_what_only_an_import_used_takes_the_doubt_away_and_leaves_it_named(
    project: watched._Project,
) -> None:
    project.write("seeds.py", watched._SEEDS)
    project.write("needs_seeds.py", "import seeds\n\n\ndef label() -> str:\n    return 'x'\n")
    project.write_pipeline(watched._SEED_AT_IMPORT.format(module="needs_seeds"))
    both = {"names_it", "draws"}
    assert project.repro().keys() == both
    assert {name for name, one in project.status().items() if "uncounted" in one} == both
    project.env["SEED"] = "4"
    assert {name for name, one in project.status().items() if "unknown" in one} == both

    project.pivot("config", "set", "excused.SEED", _WHY)
    shown = project.status()
    assert shown.keys() == both
    for one in shown.values():
        assert one["excused"] == [f"SEED changed; excused in the settings: {_WHY}"]
        assert one["reason"] == "unchanged"
        assert one.keys() & {"unknown", "uncounted"} == {"uncounted"}
    del project.env["SEED"]
    for one in project.status().values():
        assert one.keys() & {"excused", "unknown", "uncounted"} == {"uncounted"}


def test_excuse_says_nothing_with_the_setting_off(project: watched._Project) -> None:
    project.write_pipeline(watched._ONE_STAGE.format(used='os.environ.get("BUILD_ID", "")'))
    project.pivot("config", "set", "excused.BUILD_ID", _WHY)
    project.repro()
    project.pivot("config", "set", "core.watch_undeclared", "false")

    project.env["BUILD_ID"] = "2"
    texts = _helper_texts(project)
    texts["run"] = _helper_said(project, "repro")
    assert {command for command, text in texts.items() if _SAID in text} == set()


@pytest.mark.parametrize(
    ("line", "told"),
    [
        pytest.param("BUILD_ID:", "the reason is missing: ", id="no-reason"),
        pytest.param('BUILD_ID: ""', "the reason is missing: ", id="an-empty-reason"),
        pytest.param("{root}/table.yaml: why", ".pivotignore", id="a-file-of-the-project"),
    ],
)
def test_wrong_excuse_stops_every_command_that_reads_the_settings(
    project: watched._Project, line: str, told: str
) -> None:
    line = line.format(root=project.root.resolve())
    name = line.partition(": ")[0].removesuffix(":")
    project.write_pipeline(watched._ONE_STAGE.format(used='""'))
    with (project.root / ".pivot" / "config.yaml").open("a") as file:
        file.write(f"excused:\n  {line}\n")
    for command in ("status", "repro", "verify"):
        done = project.pivot(command, exit_code=1)
        assert f"Invalid config excused.{name} in " in done.stderr
        assert told in done.stderr
