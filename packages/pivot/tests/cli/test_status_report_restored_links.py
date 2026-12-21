"""`pivot status`'s orphan rows and lock-file report against what `pivot repro` leaves, where the
run's restore of a stage's directory output makes a user's link from the stages directory into
that output resolve, and where the run refuses before any stage, so it restores nothing."""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import tempfile
from typing import TYPE_CHECKING

import pytest

from pivot import cli
from pivot.storage import lock
from pivot.types import ArtifactIdentity, FileHash, LockData
from tests import helpers
from tests.cli import map_removal_project
from tests.cli import test_status_lock_report_targets as lock_report_targets

if TYPE_CHECKING:
    from collections.abc import Callable

    import click.testing

# p/a writes the directory data/p/a; p/plan reads it and writes a directory that lists y alone,
# over which p/t is mapped
_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, loaders, stage


@stage
def a(text: str) -> Annotated[dict[str, str], directory]:
    return {"text.txt": text}


@stage
def plan(
    held: dict[str, str],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {"y.yaml": {"value": len(held)}}


@stage
def t(entry: dict[str, int]) -> dict[str, int]:
    return entry


with Pipeline("p") as pipeline:
    t(pipeline.map(plan(a(pipeline.input("text.txt", t=str)))))
"""

# ``_PIPELINE`` with p/b, which reads data/raw/absent.txt, which no file is: the run refuses before
# any stage
_REFUSING = _PIPELINE.replace(
    "\n\nwith Pipeline",
    "\n\n@stage\ndef b(absent: str) -> str:\n    return absent\n\n\nwith Pipeline",
).replace(
    "    t(pipeline.map(",
    '    b(pipeline.input("absent.txt", t=str))\n    t(pipeline.map(',
)


def _helper_project(
    runner: click.testing.CliRunner, root: pathlib.Path, member: str, data: bytes
) -> None:
    """``_PIPELINE`` with p/a, p/plan and p/t committed (`pivot commit`, which runs nothing), p/a's
    output holding ``member`` with ``data`` beside what p/a writes (``_helper_member``), and
    p/plan's listing y alone."""
    (root / "pipeline.py").write_text(_PIPELINE)
    raw = root / "data" / "raw" / "text.txt"
    raw.parent.mkdir(parents=True)
    raw.write_text("t\n")
    output = root / "data" / "p" / "a"
    output.mkdir(parents=True)
    (output / "text.txt").write_text("t\n")
    (output / member).write_bytes(data)
    plan = root / "data" / "p" / "plan"
    plan.mkdir()
    (plan / "y.yaml").write_text("value: 2\n")
    (root / "data" / "p" / "t@y.yaml").write_text("value: 2\n")
    committed = [runner.invoke(cli.cli, ["commit", target]) for target in ("p/a", "p/plan", "p/t")]
    assert [result.exit_code for result in committed] == [0] * 3, [r.output for r in committed]


def _helper_member(root: pathlib.Path, member: str) -> pathlib.Path:
    """The path of ``member`` in p/a's output (``_helper_project``)."""
    return root / "data" / "p" / "a" / member


@pytest.fixture(scope="module")
def projects(tmp_path_factory: pytest.TempPathFactory) -> helpers.SharedProjects:
    return helpers.SharedProjects(tmp_path_factory, "status-report-restored-links-projects")


def _helper_linked(entry: pathlib.Path, member: pathlib.Path) -> None:
    """``entry``, a user's symlink to ``member``, which the run's restore of p/a writes."""
    entry.parent.mkdir(parents=True, exist_ok=True)
    entry.symlink_to(os.path.relpath(member, entry.parent))


def _helper_own(entry: pathlib.Path, member: pathlib.Path) -> None:
    """``entry``, a copy of ``member`` of its own."""
    entry.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(member, entry)


_PLACES = pytest.mark.parametrize(
    "place",
    [
        pytest.param(_helper_linked, id="link-into-the-restored-output"),
        pytest.param(_helper_own, id="file-of-its-own-control"),
    ],
)


def _helper_lock_lines(result: click.testing.Result) -> list[str]:
    """The lock-file report of `pivot status --json`'s ``result``."""
    return [line for line in json.loads(result.stdout).get("suggestions", []) if "lock" in line]


def _helper_old_lock_project(runner: click.testing.CliRunner, root: pathlib.Path) -> None:
    """``_helper_project`` with p/a's output holding old.lock, a file of no stage."""
    _helper_project(runner, root, "old.lock", b"lock\n")


def _helper_instance_lock_project(runner: click.testing.CliRunner, root: pathlib.Path) -> None:
    """``_helper_project`` with p/a's output holding t@z.lock, a lock of p/t@z
    (``_helper_instance_lock``)."""
    with tempfile.TemporaryDirectory() as scratch:
        data = _helper_instance_lock(pathlib.Path(scratch))
    _helper_project(runner, root, "t@z.lock", data)


@_PLACES
@pytest.mark.parametrize(
    ("pipeline", "refused"),
    [
        pytest.param(_PIPELINE, False, id="the-run-restores"),
        pytest.param(_REFUSING, True, id="the-run-refuses-before-any-stage"),
    ],
)
def test_status_counts_a_lock_file_as_the_run_leaves_it(  # noqa: PLR0913 - the case beside the fixtures
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    projects: helpers.SharedProjects,
    place: Callable[[pathlib.Path, pathlib.Path], None],
    pipeline: str,
    refused: bool,
) -> None:
    """.pivot/stages/old.lock is a user's symlink to data/p/a/old.lock (a file of its own in the
    control), no stage is named old, and p/a's output is missing and cached, its tree holding
    old.lock. Where the run restores p/a's output, the link resolves and the run leaves old's
    lock; where it refuses before any stage (p/b reads a file that is missing), it restores
    nothing and the link dangles. `pivot status` counts old's lock exactly where the run leaves
    it."""
    with lock_report_targets._helper_copied(
        runner, tmp_path, projects, _helper_old_lock_project.__name__, _helper_old_lock_project
    ) as root:
        member = _helper_member(root, "old.lock")
        entry = lock.get_stages_dir(root / ".pivot") / "old.lock"
        place(entry, member)
        (root / "pipeline.py").write_text(pipeline)
        shutil.rmtree(member.parent)
        shown = runner.invoke(cli.cli, ["status", "--json"])
        ran = runner.invoke(cli.cli, ["repro"])
        restored = member.parent.is_dir()
        left = entry.is_file()

    assert shown.exit_code == 0, shown.output
    assert (ran.exit_code != 0, restored) == (refused, not refused), ran.output
    assert _helper_lock_lines(shown) == (
        [map_removal_project.removed_stage_report(1)] if left else []
    ), left


def _helper_instance_lock(scratch: pathlib.Path) -> bytes:
    """The bytes of a lock of p/t@z, an instance of p/t, whose output data/p/t@z.yaml is absent."""
    identity = ArtifactIdentity("p/t@z", None)
    stage_lock = lock.StageLock("p/t@z", scratch)
    stage_lock.write(
        LockData(
            code_manifest={},
            params={},
            dep_hashes={},
            output_hashes={identity: FileHash(hash="0123456789abcdef", isexec=False)},
            output_paths={identity: "data/p/t@z.yaml"},
            instance_of="p/t",
        )
    )
    return stage_lock.path.read_bytes()


@_PLACES
def test_status_names_an_orphan_a_restore_of_the_run_makes_its_scan_find(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    projects: helpers.SharedProjects,
    place: Callable[[pathlib.Path, pathlib.Path], None],
) -> None:
    """.pivot/stages/p/t@z.lock is a user's symlink to data/p/a/t@z.lock (a file of its own in
    the control), a lock of p/t@z, an instance of p/t whose key z p/plan's listing no longer
    holds; p/a's output is missing and cached, its tree holding that lock. The run restores p/a's
    output, so the link resolves, then expands p/t over y, finds p/t@z and removes it. `pivot
    status` names p/t@z orphaned, as the run's removal names it."""
    with lock_report_targets._helper_copied(
        runner,
        tmp_path,
        projects,
        _helper_instance_lock_project.__name__,
        _helper_instance_lock_project,
    ) as root:
        member = _helper_member(root, "t@z.lock")
        entry = lock.get_stages_dir(root / ".pivot") / "p" / "t@z.lock"
        place(entry, member)
        shutil.rmtree(member.parent)
        shown = runner.invoke(cli.cli, ["status", "--json"])
        ran = runner.invoke(cli.cli, ["repro"])
        removed = not os.path.lexists(entry)

    assert shown.exit_code == 0, shown.output
    assert ran.exit_code == 0, ran.output
    assert removed, "the run's expansion of p/t removes p/t@z"
    rows = json.loads(shown.stdout)["stages"]
    assert [row["name"] for row in rows if row["status"] == "orphaned"] == ["p/t@z"], rows
