"""A dependency's resolved form, by which a prediction finds it in a restored tracked path, a
tracked path's ``.pvt`` or a path a waiting mapped stage's instances hold, is its resolution as
the run's earlier writes leave the workspace (``path_forms.forms`` through the walk's view), not
the disk's before them: a symlink the run's start removes leads it nowhere, as it leads the run's
read nowhere. Each test pins one place a prediction takes that form, against the run it predicts.
"""

from __future__ import annotations

import json
import os
import shutil
from typing import TYPE_CHECKING, Any

import pytest

from tests import helpers
from tests.cli import test_removal_read_view as removal_view
from tests.cli import test_skip_decision_agreement as agreement

if TYPE_CHECKING:
    import pathlib
    import subprocess

# q/T no longer mapped (a plot); q/read reads data/q/T@x/x.txt, inside the output of q/T@x
_READS_IN_THE_INSTANCE = (
    removal_view._HEADER
    + "@stage\n"
    + f"def T(entries: dict[str, int]) -> {removal_view._PLOT}:\n"
    + '    return {"t": len(entries)}\n\n\n'
    + "@stage\n"
    + "def read(seen: pathlib.Path) -> str:\n"
    + "    return seen.read_text()\n\n\n"
    + 'with Pipeline("q") as pipeline:\n'
    + '    T(pipeline.input("plan.yaml", t=dict[str, int]))\n'
    + '    read(pipeline.input("seen", path="data/q/T@x/x.txt", t=pathlib.Path))\n'
)

# W, mapped in a pipeline named q/T@x over that pipeline's own plan: the instance of key k writes
# data/q/T@x/W@k.yaml, inside the output of q/T@x
_W = (
    "@stage\n"
    + "def W(entry: dict[str, int]) -> dict[str, int]:\n"
    + '    return {"w": entry["value"]}\n\n\n'
)
_INNER = (
    'with Pipeline("q/T@x") as inner:\n'
    + '    W(inner.map(plan(inner.input("inner.yaml", t=dict[str, int]))))\n\n'
)
# q/T mapped over q/plan's files, and q/T@x/W
_Q_MAPS_T_AND_W = (
    removal_view._HEADER
    + "@stage\n"
    + f"def T(entry: dict[str, int]) -> {removal_view._TEXT_TREE}:\n"
    + '    return {"own.txt": "own\\n"}\n\n\n'
    + _W
    + _INNER
    + 'with Pipeline("q") as pipeline:\n'
    + '    T(pipeline.map(plan(pipeline.input("plan.yaml", t=dict[str, int]))))\n\n'
    + "pipeline.include(inner)\n"
)
# q/T no longer mapped (a plot), q/T@x/W, and q/look, mapped over q/plan's files, reading
# T/W@k.yaml
_Q_LOOKS = (
    removal_view._HEADER
    + "@stage\n"
    + f"def T(entries: dict[str, int]) -> {removal_view._PLOT}:\n"
    + '    return {"t": len(entries)}\n\n\n'
    + _W
    + "@stage\n"
    + "def look(entry: dict[str, int], seen: pathlib.Path) -> dict[str, int]:\n"
    + '    return {"value": entry["value"], "seen": len(seen.read_text())}\n\n\n'
    + _INNER
    + 'with Pipeline("q") as pipeline:\n'
    + '    raw = pipeline.input("plan.yaml", t=dict[str, int])\n'
    + "    T(raw)\n"
    + '    look(pipeline.map(plan(raw)), pipeline.input("seen", path="T/W@k.yaml", '
    + "t=pathlib.Path))\n\n"
    + "pipeline.include(inner)\n"
)


_CHECKOUT_MISSING = ("--keep-going", "--checkout-missing")


@pytest.fixture(scope="module")
def projects(tmp_path_factory: pytest.TempPathFactory) -> helpers.SharedProjects:
    return helpers.SharedProjects(tmp_path_factory, removal_view._PROJECTS)


def _instance_linked_to(root: pathlib.Path, target: str) -> pathlib.Path:
    """q/T@x's output data/q/T@x, a directory, replaced by a symlink to ``target`` (relative to
    the project root)."""
    instance = root / "data" / "q" / "T@x"
    shutil.rmtree(instance)
    instance.symlink_to(os.path.relpath(root / target, instance.parent))
    return instance


def _rows(proc: subprocess.CompletedProcess[str]) -> dict[str, dict[str, Any]]:
    """Each stage's row of a dry run's JSON document, which must exit 0."""
    helpers.ok(proc)
    return json.loads(proc.stdout)["stages"]


def _seen(rows: dict[str, dict[str, Any]]) -> dict[str, agreement.Seen]:
    return {name: agreement._seen(row) for name, row in rows.items()}


def _copy(root: pathlib.Path, directory: pathlib.Path) -> pathlib.Path:
    """A copy at ``directory`` of the project at ``root``, symlinks as symlinks; its root."""
    copied = directory / "project"
    shutil.copytree(root, copied, symlinks=True, copy_function=agreement._copy_file)
    return copied


def test_a_link_the_start_removes_leads_no_dependency_into_a_restored_tracked_directory(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects
) -> None:
    """q/T was mapped over key x, and q/T@x wrote the directory data/q/T@x; q/T is now plain.
    trk/ is a tracked directory holding x.txt, missing now, and data/q/T@x is a symlink to it.
    q/read reads data/q/T@x/x.txt, and its lock records it holding trk's x.txt. With
    --checkout-missing the run's start restores trk, then removes q/T@x, the symlink, so
    data/q/T@x/x.txt is missing and q/read cannot run. Each prediction of that run, and of its
    leave-out run, takes the dependency's resolved form through the removal, both where it asks
    whether the restore brings the dependency back and where it looks the missing dependency up
    among the restored tracked paths: it lies in none, so it is missing, as in the run, and
    trk's x.txt, whose hash matches the lock, does not stand in for it."""
    root = removal_view._project(projects, tmp_path, removal_view._Q_MAPPED, {"x": 1})
    (root / "trk").mkdir()
    (root / "trk" / "x.txt").write_text("a\n")
    helpers.ok(agreement._cli(root, "track", "trk"))
    _instance_linked_to(root, "trk")
    (root / "pipeline.py").write_text(_READS_IN_THE_INSTANCE)
    agreement._seed(root, "q/read")
    shutil.rmtree(root / "trk")
    leave_out_root = _copy(root, tmp_path / "leave-out")

    dry_run = _rows(agreement._cli(root, "repro", *_CHECKOUT_MISSING, "--dry-run", "--json"))
    explain = agreement._cli(root, "repro", *_CHECKOUT_MISSING, "--explain")
    helpers.ok(explain)
    leave_out = _rows(
        agreement._cli(root, "repro", "--all", *_CHECKOUT_MISSING, "--dry-run", "--json")
    )
    ran = agreement._run(root, extra=_CHECKOUT_MISSING)
    leave_out_ran = agreement._run(leave_out_root, extra=("--all", *_CHECKOUT_MISSING))

    assert isinstance(ran, agreement._Ran) and isinstance(leave_out_ran, agreement._Ran)
    read = removal_view._completed(ran, "q/read")
    assert (read["outcome"], read["run_key"]) == ("cannot_run", None), read
    assert {
        "dry_run": _seen(dry_run),
        "explain": agreement._text_rows(explain.stderr),
        "leave_out": _seen(leave_out),
    } == {"dry_run": dict(ran), "explain": dict(ran), "leave_out": dict(leave_out_ran)}
    assert {
        "dry_run": dry_run["q/read"]["reason"],
        "leave_out": leave_out["q/read"]["reason"],
        "leave_out_run": removal_view._completed(leave_out_ran, "q/read")["reason"],
    } == dict.fromkeys(("dry_run", "leave_out", "leave_out_run"), read["reason"])
    assert removal_view._removed(ran) == ["q/T@x"]
    assert (root / "trk" / "x.txt").read_text() == "a\n"
    assert not os.path.lexists(root / "data" / "q" / "T@x")


def test_a_link_the_start_removes_leaves_no_stage_waiting_on_a_mapped_stage_beyond_it(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects
) -> None:
    """q/T was mapped over key x, and q/T@x wrote the directory data/q/T@x; q/T is now plain.
    q/T@x/W is mapped over its pipeline's plan, which held key k and now holds j, so q/T@x/W@k
    wrote data/q/T@x/W@k.yaml and q/T@x/W waits on that plan. data/q/T@x is now a symlink to T/,
    which holds W@k.yaml, and q/look@x reads T/W@k.yaml under a matching lock. The run's start
    removes q/T@x, so W's expansion can remove nothing at T/W@k.yaml, and q/look@x skips. Every
    prediction holds q/T@x/W@k's path by its resolution through that removal, which reaches no
    path q/look@x reads, so none leaves q/look@x waiting on W."""
    root = removal_view._project(projects, tmp_path, removal_view._Q_MAPPED, {"x": 1})
    removal_view._plan(root, {"k": 1}, "inner.yaml")
    (root / "pipeline.py").write_text(_Q_MAPS_T_AND_W)
    agreement._seed(root, "q/T@x/W")
    (root / "T").mkdir()
    (root / "data" / "q" / "T@x" / "W@k.yaml").rename(root / "T" / "W@k.yaml")
    _instance_linked_to(root, "T")
    (root / "pipeline.py").write_text(_Q_LOOKS)
    agreement._seed(root, "q/look")
    removal_view._plan(root, {"j": 1}, "inner.yaml")

    predicted, ran = removal_view._predicted_and_ran(root)

    assert ran["q/look@x"].outcome == "skip", ran
    assert {surface: rows["q/look@x"] for surface, rows in predicted.items()} == dict.fromkeys(
        predicted, ran["q/look@x"]
    )
    agreement.assert_agree(predicted, ran)
    assert removal_view._removed(ran) == ["q/T@x", "q/T@x/W@k"]
    assert (root / "T" / "W@k.yaml").is_file()
