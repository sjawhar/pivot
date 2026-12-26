"""Each prediction decides the stages after an orphan's removal on the workspace the removal
leaves, as the run does.

The fixed cases of ``test_a_stage_after_an_expansion_reads_the_workspace_its_removal_left``
(``_FIXED``) run in the normal test job: each path p/look reads and each place it takes in the
order. Each test runs in the normal test job on a part of the surfaces of
``agreement._prediction`` (``_PARTS``): between them the parts hold every surface.
``PIVOT_DIFFERENTIAL_SEEDS=N`` runs, beside the fixed cases, cases 0 to N-1 of the full grid
(``_FULL``: each case of that test, then each other test, each on every surface), and
``PIVOT_DIFFERENTIAL_SEEDS=A:B`` cases A to B-1. A value that is neither fails the run. Every
module a test file imports reads the one variable, so each module takes the part of the range
inside its own grid, and only the coverage test of the module being run fails on a range that is
empty or reaches past its grid.
"""

from __future__ import annotations

import json
import os
import shutil
from typing import TYPE_CHECKING, Any, NamedTuple

import pytest
import yaml

from pivot.storage import cache
from tests import helpers
from tests.cli import map_removal_project
from tests.cli import test_skip_decision_agreement as agreement

if TYPE_CHECKING:
    import pathlib

# A stage that fails leaves the others to be decided: under fail-fast the run may stop before it
# reaches them, while every prediction decides them
_KEEP_GOING = ("--keep-going",)

# p/cut and p/pack are mapped over p/plan's files: p/cut writes a plot, under plots/p, where no
# other stage writes, and p/pack a directory. p/look, mapped over the same files, is added to
# the pipeline once they ran (``_dropped``), reading a path beside its key's file, after them or
# before them: either way the run expands every mapped stage, its removal included, before any
# instance settles.
_MAPPED = """\
import pathlib
from typing import Annotated

from pivot import Pipeline, directory, loaders, plot, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def cut(
    entry: dict[str, int],
) -> Annotated[dict[str, int], plot, loaders.YAML[dict[str, int]]()]:
    return {"cut": entry["value"] * 2}


@stage
def pack(
    entry: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {"entry.yaml": entry}


@stage
def look(entry: dict[str, int], seen: pathlib.Path) -> dict[str, int]:
    return {"value": entry["value"], "seen": int(seen.exists())}


with Pipeline("p") as pipeline:
    planned = plan(pipeline.input("plan.yaml", t=dict[str, int]))
    cut(pipeline.map(planned))
    pack(pipeline.map(planned))
"""

_CUT = "    cut(pipeline.map(planned))\n"

_LOOKS = ("p/look@a", "p/look@b")


def _write_plan(root: pathlib.Path, entries: dict[str, int]) -> None:
    raw = root / "data" / "raw" / "plan.yaml"
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text(yaml.safe_dump(entries))


def _dropped_before_look(tmp_path: pathlib.Path) -> None:
    root, _ = helpers.git_project(tmp_path)
    (root / "pipeline.py").write_text(_MAPPED)
    _write_plan(root, {"a": 1, "b": 2, "x": 3})
    agreement._seed(root)
    _write_plan(root, {"a": 1, "b": 2})
    agreement._seed(root, "p/plan")


@pytest.fixture(scope="module")
def projects(tmp_path_factory: pytest.TempPathFactory) -> helpers.SharedProjects:
    return helpers.SharedProjects(tmp_path_factory, "orphan-removal-projects")


def _dropped(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path, reader: str, *, first: bool = False
) -> pathlib.Path:
    """``_MAPPED`` run over keys a, b and x, then key x dropped by a run of p/plan alone, which
    expands nothing, so p/cut@x and p/pack@x keep their outputs (built once a session and copied
    into ``tmp_path``); then p/look added, reading ``reader`` beside its key's file, registered
    after p/cut and p/pack, or before them where ``first``. The next run expands p/cut and p/pack
    over a and b, removing p/cut@x and p/pack@x, and p/look, in their registered order, then
    settles their instances."""
    root, _ = projects.git_project("dropped", _dropped_before_look, tmp_path)
    look = f"    look(pipeline.map(planned), {reader})\n"
    (root / "pipeline.py").write_text(
        _MAPPED.replace(_CUT, look + _CUT) if first else _MAPPED + look
    )
    return root


# What p/look reads beside its key's file: the directory holding p/cut@x's plot, or that plot
_HOLDING_DIRECTORY = 'pipeline.input("charts", path="plots/p", t=pathlib.Path)'
_THE_PLOT = 'pipeline.input("gone", path="plots/p/cut@x.yaml", t=pathlib.Path)'

_CASES = [
    pytest.param(_HOLDING_DIRECTORY, False, "run", id="a-directory-holding-the-orphans-output"),
    pytest.param(_THE_PLOT, False, "cannot_run", id="the-orphans-output"),
    pytest.param(
        _THE_PLOT, True, "cannot_run", id="the-orphans-output-read-by-a-stage-the-run-expands-first"
    ),
]
"""Each case of ``test_a_stage_after_an_expansion_reads_the_workspace_its_removal_left``: what
p/look reads, whether it is registered before p/cut and p/pack, and its instances' outcome."""

_FIXED = frozenset(
    {
        "a-directory-holding-the-orphans-output",
        "the-orphans-output-read-by-a-stage-the-run-expands-first",
    }
)

_EXPANSION_TEST = "test_a_stage_after_an_expansion_reads_the_workspace_its_removal_left"

# The surfaces each test, or fixed case, reads in the normal test job, by its node name
_PARTS: dict[str, tuple[str, ...]] = {
    f"{_EXPANSION_TEST}[a-directory-holding-the-orphans-output]": ("rpc", "leave_out"),
    f"{_EXPANSION_TEST}[the-orphans-output-read-by-a-stage-the-run-expands-first]": (
        "status_explain",
    ),
    "test_a_removal_the_ownership_check_refuses_leaves_every_file_for_the_stages_after_it": (
        "api",
        "explain_text",
    ),
    "test_a_stage_reads_the_workspace_the_removal_of_an_old_instance_left": ("dry_run",),
    "test_a_write_bit_a_removal_sets_lets_a_later_restore_into_that_directory_through": (
        "dry_run",
    ),
    "test_a_removal_that_fails_partway_deletes_the_same_outputs_under_any_hash_seed": ("status",),
    "test_a_write_bit_a_failed_restore_sets_lets_a_later_stage_restore_in_a_full_run": (
        "status",
        "dry_run",
        "dry_run_text",
    ),
    "test_a_run_of_a_failed_restores_stage_alone_leaves_the_stages_after_it": ("status",),
}

_FULL = [
    *(f"{_EXPANSION_TEST}[{case.id}]" for case in _CASES),
    *(case for case in _PARTS if not case.startswith(f"{_EXPANSION_TEST}[")),
]
"""Each case of ``test_a_stage_after_an_expansion_reads_the_workspace_its_removal_left``, then
each other test, by its node name, each on every surface."""

# The cases of the range PIVOT_DIFFERENTIAL_SEEDS names, which read every surface
_SEEDED = helpers.seeded_cases(_FULL, [])


def _surfaces(request: pytest.FixtureRequest) -> tuple[str, ...]:
    """The surfaces the test of ``request`` reads: every one where the range
    ``PIVOT_DIFFERENTIAL_SEEDS`` names takes its case, else its part (``_PARTS``)."""
    case = request.node.name
    return agreement._SURFACES if case in _SEEDED else _PARTS[case]


@pytest.mark.parametrize(
    ("reader", "first", "outcome"),
    [case for case in _CASES if case.id in _FIXED or f"{_EXPANSION_TEST}[{case.id}]" in _SEEDED],
)
def test_a_stage_after_an_expansion_reads_the_workspace_its_removal_left(
    tmp_path: pathlib.Path,
    projects: helpers.SharedProjects,
    request: pytest.FixtureRequest,
    reader: str,
    first: bool,
    outcome: str,
) -> None:
    """The run removes p/cut@x's plot when it expands p/cut, before p/look's instances settle,
    also where p/look is registered first and expands first: each of them hashes plots/p
    without that file, or finds the file it reads missing. Each prediction the test reads
    decides them so, with the run's outcome, run key and stages waited on."""
    root = _dropped(projects, tmp_path, reader, first=first)

    predicted = agreement._prediction(root, extra=_KEEP_GOING, surfaces=_surfaces(request))
    ran = agreement._run(root, extra=_KEEP_GOING)

    agreement.assert_agree(predicted, ran)
    assert {name: ran[name].outcome for name in _LOOKS} == dict.fromkeys(_LOOKS, outcome)
    assert not (root / "plots" / "p" / "cut@x.yaml").exists()


def test_orphan_removal_fixed_cases_cover_every_read_path_and_place_in_the_order() -> None:
    """The fixed cases are cases of the test's grid and hold between them each path p/look
    reads and each place it takes in the order that the grid holds. Each part (``_PARTS``) is a
    part of the surfaces and names a test of this module, or a fixed case; between them the
    parts hold every surface, and a part that holds the `--dry-run` text holds
    `status --json` and `--dry-run --json`, which it reads; the test that reads the orphans
    status and the dry run name reads both. A set ``PIVOT_DIFFERENTIAL_SEEDS`` names cases of
    the full grid."""
    fixed = [case for case in _CASES if case.id in _FIXED]
    outside = helpers.seeded_range_outside(_FULL)
    every = set(agreement._SURFACES)

    assert {case.id for case in fixed} == _FIXED
    assert {case.values[0] for case in fixed} == {case.values[0] for case in _CASES}
    assert {case.values[1] for case in fixed} == {case.values[1] for case in _CASES}
    assert set(_PARTS) == {f"{_EXPANSION_TEST}[{case.id}]" for case in fixed} | (
        set(_FULL) - {f"{_EXPANSION_TEST}[{case.id}]" for case in _CASES}
    )
    for case, part in _PARTS.items():
        assert part and set(part) <= every, case
        assert case.startswith("test_") and case.partition("[")[0] in globals(), case
        assert "dry_run_text" not in part or {"status", "dry_run"} <= set(part), case
    assert {surface for part in _PARTS.values() for surface in part} == every
    reads_orphans = test_a_write_bit_a_failed_restore_sets_lets_a_later_stage_restore_in_a_full_run
    assert {"status", "dry_run"} <= set(_PARTS[reads_orphans.__name__])
    assert outside is None, outside


def test_a_removal_the_ownership_check_refuses_leaves_every_file_for_the_stages_after_it(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects, request: pytest.FixtureRequest
) -> None:
    """A file tracked inside p/pack@x's output is the user's: the run keeps p/pack@x whole, and
    p/look's instances read its file. Each prediction the test reads decides them on that file,
    as the run does."""
    root = _dropped(
        projects,
        tmp_path,
        'pipeline.input("kept", path="data/p/pack@x/entry.yaml", t=pathlib.Path)',
    )
    notes = root / "data" / "p" / "pack@x" / "notes.txt"
    notes.write_text("mine\n")
    helpers.ok(agreement._cli(root, "track", "data/p/pack@x/notes.txt"))

    predicted = agreement._prediction(root, extra=_KEEP_GOING, surfaces=_surfaces(request))
    ran = agreement._run(root, extra=_KEEP_GOING)

    agreement.assert_agree(predicted, ran)
    assert {name: ran[name].outcome for name in _LOOKS} == dict.fromkeys(_LOOKS, "run")
    assert (root / "data" / "p" / "pack@x" / "entry.yaml").is_file()
    assert notes.read_text() == "mine\n"


# p/count is mapped over p/plan's files; ``_UNMAPPED`` registers it again under the same name,
# reading the whole directory, with p/look reading what p/count@a wrote
_COUNTED = """\
import pathlib
from typing import Annotated

from pivot import Pipeline, directory, loaders, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def count(entry: dict[str, int]) -> dict[str, int]:
    return {"count": 1}


@stage
def look(seen: pathlib.Path) -> dict[str, int]:
    return {"seen": int(seen.exists())}


with Pipeline("p") as pipeline:
    planned = plan(pipeline.input("plan.yaml", t=dict[str, int]))
    count(pipeline.map(planned))
"""

_UNMAPPED = _COUNTED.replace(
    'def count(entry: dict[str, int]) -> dict[str, int]:\n    return {"count": 1}',
    "def count(files: dict[str, dict[str, int]]) -> dict[str, int]:\n"
    + '    return {"count": len(files)}',
).replace(
    "    count(pipeline.map(planned))\n",
    "    count(planned)\n"
    + '    look(pipeline.input("gone", path="data/p/count@a.yaml", t=pathlib.Path))\n',
)


def test_a_stage_reads_the_workspace_the_removal_of_an_old_instance_left(
    tmp_path: pathlib.Path, request: pytest.FixtureRequest
) -> None:
    """p/count is no longer mapped: the run removes the instances it keeps from when it was,
    before any stage, so p/look finds the file it reads missing. Each prediction the test reads
    decides p/look so, with the run's outcome, run key and stages waited on."""
    root, _ = helpers.git_project(tmp_path)
    (root / "pipeline.py").write_text(_COUNTED)
    _write_plan(root, {"a": 1, "b": 2})
    agreement._seed(root)
    (root / "pipeline.py").write_text(_UNMAPPED)
    assert (root / "data" / "p" / "count@a.yaml").is_file()

    predicted = agreement._prediction(root, extra=_KEEP_GOING, surfaces=_surfaces(request))
    ran = agreement._run(root, extra=_KEEP_GOING)

    agreement.assert_agree(predicted, ran)
    assert ran["p/look"].outcome == "cannot_run"
    assert not (root / "data" / "p" / "count@a.yaml").exists()


# ``_MAPPED`` with p/trace mapped over p/cut's instances, each reading its p/cut instance's plot
_TRACED = _MAPPED.replace(
    "\n\nwith Pipeline",
    '\n\n@stage\ndef trace(cut: dict[str, int]) -> dict[str, int]:\n    return {"traced": cut["cut"]}'
    + "\n\n\nwith Pipeline",
).replace("    cut(pipeline.map(planned))\n", "    trace(cut(pipeline.map(planned)))\n")


def test_a_write_bit_a_removal_sets_lets_a_later_restore_into_that_directory_through(
    tmp_path: pathlib.Path, request: pytest.FixtureRequest
) -> None:
    """plots/p is this user's, with its owner write bit clear, and p/cut@a's plot is missing
    under its matching lock. The run's removal of p/cut@x's plot there first sets that bit, so
    p/cut@a's restore after it succeeds and p/trace@a, which reads it, settles. Each prediction
    the test reads foresees that bit, with the run's outcome, run key and stages waited on."""
    root, _ = helpers.git_project(tmp_path)
    (root / "pipeline.py").write_text(_TRACED)
    _write_plan(root, {"a": 1, "b": 2, "x": 3})
    agreement._seed(root)
    _write_plan(root, {"a": 1, "b": 2})
    agreement._seed(root, "p/plan")
    plots = root / "plots" / "p"
    (plots / "cut@a.yaml").unlink()
    plots.chmod(0o555)

    predicted = agreement._prediction(root, extra=_KEEP_GOING, surfaces=_surfaces(request))
    ran = agreement._run(root, extra=_KEEP_GOING)

    agreement.assert_agree(predicted, ran)
    assert (ran["p/cut@a"].outcome, ran["p/trace@a"].outcome) == ("restore", "skip")
    assert (plots / "cut@a.yaml").is_file()
    assert not (plots / "cut@x.yaml").exists()


# p/score is mapped over p/plan's files and writes two outputs, a table under data/p and a metric
# under metrics/p. p/look, mapped over the same files and added once they ran
# (``_LOOK_AT_THE_TABLE``), reads p/score@x's table: the run expands both mapped stages, its
# removal included, before any instance settles.
_SCORED = """\
import pathlib
from typing import Annotated, TypedDict

from pivot import Pipeline, directory, loaders, metric, stage


class Scored(TypedDict):
    table: Annotated[dict[str, int], loaders.YAML[dict[str, int]]()]
    score: Annotated[dict[str, int], metric]


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def score(entry: dict[str, int]) -> Scored:
    return Scored(table={"value": entry["value"]}, score={"score": entry["value"]})


@stage
def look(entry: dict[str, int], seen: pathlib.Path) -> dict[str, int]:
    return {"value": entry["value"], "seen": int(seen.exists())}


with Pipeline("p") as pipeline:
    planned = plan(pipeline.input("plan.yaml", t=dict[str, int]))
    score(pipeline.map(planned))
"""

_LOOK_AT_THE_TABLE = (
    "    look(pipeline.map(planned), "
    + 'pipeline.input("seen", path="data/p/score@x/table.yaml", t=pathlib.Path))\n'
)


def _block_restore_lock(root: pathlib.Path, path: pathlib.Path) -> None:
    """A directory where the restore lock of ``path`` belongs, so a removal of ``path``, which
    takes that lock first, fails there."""
    token = cache._restore_target_token(path)
    blocked = root / ".pivot" / "locks" / f".pivot_restore_lock_{token}"
    blocked.unlink(missing_ok=True)
    blocked.mkdir(parents=True, exist_ok=True)


def test_a_removal_that_fails_partway_deletes_the_same_outputs_under_any_hash_seed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    """p/score@x's key left the plan, and a directory stands where the restore lock of its
    metric belongs: its table's removal succeeds and its metric's fails. The run removes an
    orphan's outputs in the order of their paths, whatever its string hashing, so the table goes,
    the run keeps p/score@x with its metric, and p/look's instances find the table they read
    missing. Each prediction the test reads, made under another hash seed than the run's,
    decides them so, with the run's outcome, run key and stages waited on."""
    root, _ = helpers.git_project(tmp_path)
    (root / "pipeline.py").write_text(_SCORED)
    _write_plan(root, {"a": 1, "b": 2, "x": 3})
    agreement._seed(root)
    _write_plan(root, {"a": 1, "b": 2})
    agreement._seed(root, "p/plan")
    (root / "pipeline.py").write_text(_SCORED + _LOOK_AT_THE_TABLE)
    table = root / "data" / "p" / "score@x" / "table.yaml"
    (metric,) = (root / "metrics" / "p" / "score@x").iterdir()
    assert table.is_file()
    _block_restore_lock(root, metric)

    # The hash seeds under which p/score@x's two outputs fall in opposite orders in a set
    monkeypatch.setenv("PYTHONHASHSEED", "1")
    predicted = agreement._prediction(root, extra=_KEEP_GOING, surfaces=_surfaces(request))
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    ran = agreement._run(root, extra=_KEEP_GOING)

    agreement.assert_agree(predicted, ran)
    assert {name: ran[name].outcome for name in _LOOKS} == dict.fromkeys(_LOOKS, "cannot_run")
    assert not table.exists()
    assert metric.is_file()


# p/k writes two files in data/p/k; p/k/s, of the included pipeline p/k, writes a directory there
# too, and p/k/m is mapped over that directory. p/k comes first in the order.
_KEPT_AND_TREE = """\
from typing import Annotated, TypedDict

from pivot import Pipeline, directory, stage


class Kept(TypedDict):
    k1: str
    k2: str


@stage
def k(text: str) -> Kept:
    return Kept(k1=text, k2=text + "!")


@stage
def s(keys: str) -> Annotated[dict[str, str], directory]:
    return {f"{key}.txt": key for key in keys.split()}


@stage
def m(entry: str) -> str:
    return entry + "!"


with Pipeline("p/k") as inner:
    m(inner.map(s(inner.input("keys.txt", t=str))))

with Pipeline("p") as pipeline:
    k(pipeline.input("text.txt", t=str))

pipeline.include(inner)
"""


def _failed_restore_project(tmp_path: pathlib.Path) -> None:
    """The cached outputs of p/k and its included pipeline, with x left over from an older
    listing and the first restore poised to make their directory writable before it fails."""
    root, _ = helpers.git_project(tmp_path)
    helpers.ok(agreement._cli(root, "config", "set", "core.max_workers", "1"))
    (root / "pipeline.py").write_text(_KEPT_AND_TREE)
    raw = root / "data" / "raw"
    raw.mkdir(parents=True)
    (raw / "text.txt").write_text("hello")
    (raw / "keys.txt").write_text("a b x")
    agreement._seed(root)
    (raw / "keys.txt").write_text("a b")
    agreement._seed(root, "p/k/s")
    folder = root / "data" / "p" / "k"
    (folder / "k1.txt").unlink()
    (folder / "k1.txt").write_text("edited")
    (folder / "k2.txt").unlink()


class _FailedRestoreWalk(NamedTuple):
    """A walk of ``_failed_restore_project`` after p/k's restore failed: the run, its
    predictions, `status --json`, the orphans it names, and the files of p/k/m@x and of p/k/s
    beside their locks before the walk."""

    root: pathlib.Path
    predicted: agreement._Predicted
    ran: dict[str, agreement.Seen]
    status: dict[str, Any]
    orphans: list[str]
    kept: list[str]
    producer: dict[str, bytes]


def _producer_files(root: pathlib.Path) -> dict[str, bytes]:
    """The bytes of each file of p/k/s beside its lock."""
    return {
        name: (root / ".pivot" / "stages" / name).read_bytes()
        for name in map_removal_project.instance_files(root, "p/k/s")
    }


def _failed_restore_walk(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    projects: helpers.SharedProjects,
    targets: tuple[str, ...],
) -> _FailedRestoreWalk:
    """Predict and run ``targets`` once p/k's restore of k2.txt fails and p/k/s's output is gone
    from p/k's read-only directory. In every walk the predictions agree with the run, and p/k is
    restored with k1.txt and without k2.txt."""
    root, _ = projects.git_project("failed-restore-write-bit", _failed_restore_project, tmp_path)
    folder = root / "data" / "p" / "k"
    _block_restore_lock(root, folder / "k2.txt")
    shutil.rmtree(folder / "s")
    folder.chmod(0o555)

    kept = map_removal_project.instance_files(root, "p/k/m@x")
    producer = _producer_files(root)
    predicted = agreement._prediction(
        root, targets=targets, extra=_KEEP_GOING, surfaces=_surfaces(request)
    )
    ran = agreement._run(root, targets=targets, extra=_KEEP_GOING)

    agreement.assert_agree(predicted, ran)
    assert isinstance(predicted, agreement._Predicted)
    assert ran["p/k"].outcome == "restore"
    assert (folder / "k1.txt").read_text() == "hello"
    assert not (folder / "k2.txt").exists()
    status = json.loads(predicted.commands["status"].stdout)
    orphans = [row["name"] for row in status["stages"] if row["status"] == "orphaned"]
    return _FailedRestoreWalk(root, predicted, ran, status, orphans, kept, producer)


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes into any directory")
def test_a_write_bit_a_failed_restore_sets_lets_a_later_stage_restore_in_a_full_run(
    tmp_path: pathlib.Path, request: pytest.FixtureRequest, projects: helpers.SharedProjects
) -> None:
    """The full run restores p/k/s after p/k makes their directory writable, then removes
    p/k/m@x, and each prediction says so."""
    walk = _failed_restore_walk(tmp_path, request, projects, ())

    assert walk.ran["p/k/s"].outcome == "restore"
    assert (walk.root / "data" / "p" / "k" / "s" / "a.txt").is_file()
    assert map_removal_project.instance_files(walk.root, "p/k/m@x") == []
    assert walk.orphans == ["p/k/m@x"], walk.status
    dry_run = json.loads(walk.predicted.commands["dry_run"].stdout)
    assert list(dry_run["would_remove"]) == ["p/k/m@x"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes into any directory")
def test_a_run_of_a_failed_restores_stage_alone_leaves_the_stages_after_it(
    tmp_path: pathlib.Path, request: pytest.FixtureRequest, projects: helpers.SharedProjects
) -> None:
    """Targeting p/k reaches neither p/k/s nor p/k/m@x: p/k/s's output stays gone, its lock and
    listing and p/k/m@x's files stay as they were, and status names no orphan, only the files of
    a removed stage."""
    walk = _failed_restore_walk(tmp_path, request, projects, ("p/k",))

    assert not (walk.root / "data" / "p" / "k" / "s").exists()
    assert [name for name in walk.ran if "/k/" in name] == [], walk.ran
    assert walk.orphans == [], walk.status
    assert [line for line in walk.status.get("suggestions", []) if "lock" in line] == [
        map_removal_project.removed_stage_report(len(walk.kept))
    ], walk.status
    assert map_removal_project.instance_files(walk.root, "p/k/m@x") == walk.kept != []
    assert _producer_files(walk.root) == walk.producer, (
        "the run of p/k leaves p/k/s's lock and listing as they were"
    )
