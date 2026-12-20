"""Each prediction reads what the run's start leaves before it reads it: a stale restore
temporary the start clears, a tracked path it restores, an old instance it removes.

The normal test job runs each test case on a part of the predictions of ``_SURFACES``, each with
the run it predicts (``_PARTS``): between them the parts hold every prediction, a regression
row holds every prediction its defect showed on, and each part the runs its test's own
assertions read. ``PIVOT_DIFFERENTIAL_SEEDS=N`` runs cases 0 to N-1 of the full grid (``_FULL``,
each case on every prediction), and ``PIVOT_DIFFERENTIAL_SEEDS=A:B`` cases A to B-1; a range that
is empty or reaches past the grid fails ``test_restored_start_parts_cover_every_prediction``.
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import time
from typing import TYPE_CHECKING, Any, NamedTuple

import anyio
import pytest
import yaml

from pivot import types
from pivot.storage import cache, listing, track
from tests import helpers
from tests.cli import keep_going_agreement
from tests.cli import test_checkout_missing_predictions as checkout
from tests.cli import test_skip_decision_agreement as agreement
from tests.storage import test_cache_tree_links as tree_links

if TYPE_CHECKING:
    from collections.abc import Collection

_CODE = """\
import pathlib

from pivot import Pipeline, StageParams, stage


class Params(StageParams):
    k: int = 1
    lr: float = 0.1


@stage
def d(params: Params) -> str:
    return f"k={params.k} lr={params.lr}\\n"


@stage
def r(seen: pathlib.Path) -> dict[str, int]:
    return {"files": len(list(seen.iterdir()))}


@stage
def o(raw: str) -> str:
    return raw.lower()


with Pipeline("w") as pipeline:
    d(params=Params())
    r(pipeline.input("dirin", path="data/d", t=pathlib.Path))
    o(pipeline.input("seed.txt"))
"""

_LISTING_CODE = """\
import pathlib
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def s(src: pathlib.Path) -> Annotated[dict[str, str], directory]:
    return {"x.pvt": "row member\\n", "n.txt": f"{len(list(src.iterdir()))}\\n"}


@stage
def r(seen: pathlib.Path) -> dict[str, int]:
    return {"files": len(list(seen.iterdir()))}


with Pipeline("w") as pipeline:
    s(pipeline.input("src", path="data/src", t=pathlib.Path))
    r(pipeline.input("dd", path="dd", t=pathlib.Path))
"""

_MAPPED_HEAD = """\
import pathlib
from typing import Annotated

from pivot import Pipeline, directory, loaders, plot, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def d(seen: pathlib.Path) -> dict[str, int]:
    return {"files": len(list(seen.iterdir()))}


"""
_MAPPED_CODE = (
    _MAPPED_HEAD
    + """\
@stage
def T(entry: dict[str, int]) -> Annotated[dict[str, str], directory]:
    return {"ignore.txt": "*.tmp\\n"}


with Pipeline("q") as pipeline:
    T(pipeline.map(plan(pipeline.input("plan.yaml", t=dict[str, int]))))
"""
)
_PLAIN_CODE = (
    _MAPPED_HEAD
    + """\
@stage
def T(entries: dict[str, int]) -> Annotated[dict[str, int], plot, loaders.YAML[dict[str, int]]()]:
    return {"t": len(entries)}


with Pipeline("q") as pipeline:
    T(pipeline.input("plan.yaml", t=dict[str, int]))
    d(pipeline.input("dirin", path="data/d", t=pathlib.Path))
"""
)

_WARNING_CODE = """\
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def tree() -> Annotated[dict[str, str], directory]:
    return {"meta.pvt": "value: 1\\n"}


with Pipeline("p") as pipeline:
    tree()
"""

_INCREMENTAL_CODE = """\
from typing import Annotated

from pivot import Pipeline, incremental, loaders, stage


@stage
def keep(previous: object) -> Annotated[object, incremental, loaders.CSV()]:
    return previous


with Pipeline("incremental") as pipeline:
    keep(pipeline.previous())
"""

_INCREMENTAL_PLAN_HEAD = """\
from typing import Annotated

from pivot import Pipeline, directory, incremental, stage


@stage
def plan() -> Annotated[dict[str, str], directory]:
    return {"a.txt": "a"}


"""
_INCREMENTAL_PLAN_CODE = _INCREMENTAL_PLAN_HEAD + 'with Pipeline("p") as pipeline:\n    plan()\n'
_INCREMENTAL_MAPPED_CODE = (
    _INCREMENTAL_PLAN_HEAD
    + """\
@stage
def cut(entry: str, previous: str) -> Annotated[str, incremental]:
    return previous + entry


with Pipeline("p") as pipeline:
    cut(pipeline.map(plan()), pipeline.previous())
"""
)

_TEMP = ".pivot_restore_x.dir"
_CHECKOUT = ("--checkout-missing",)
type _Decisions = dict[str, tuple[str, str | None, str]]


class _Run(NamedTuple):
    root: pathlib.Path
    proc: subprocess.CompletedProcess[str]


class _Measured(NamedTuple):
    root: pathlib.Path
    predictions: list[tuple[str, checkout._Surface, subprocess.CompletedProcess[str]]]
    runs: dict[tuple[str, ...], _Run]


# Each prediction a test compares with the run it predicts, by name
_SURFACES = {
    "dry_run": checkout._Surface(("repro", "--dry-run", "--json"), ("repro", "--jsonl")),
    "explain": checkout._Surface(("repro", "--explain"), ("repro", "--jsonl"), True),
    "dry_run_keep_going": checkout._Surface(
        ("repro", "--keep-going", "--dry-run", "--json"), ("repro", "--keep-going", "--jsonl")
    ),
    "explain_keep_going": checkout._Surface(
        ("repro", "--keep-going", "--explain"), ("repro", "--keep-going", "--jsonl"), True
    ),
    "leave_out": checkout._Surface(
        ("repro", "--all", "--keep-going", "--dry-run", "--json"),
        ("repro", "--all", "--keep-going", "--jsonl"),
    ),
    "leave_out_explain": checkout._Surface(
        ("repro", "--all", "--keep-going", "--explain"),
        ("repro", "--all", "--keep-going", "--jsonl"),
        True,
    ),
}

_MAPPED_REFUSAL = (
    "test_mapped_incremental_output_check_sees_a_tracked_output_restored_before_it[restored]"
)
_OLD_INSTANCE = "test_ignore_patterns_are_read_after_an_old_instance_is_removed"
_TOLERANCE = "test_leave_out_missing_output_tolerance_sees_stale_restore_cleanup"
_INLINE = "test_restore_plan_uses_inline_listings_retained_by_tracked_discovery"

# The predictions each test case compares in the normal test job, by the case's node name
_PARTS: dict[str, tuple[str, ...]] = {
    "test_params_are_read_after_stale_restore_cleanup[stale-link]": ("dry_run",),
    "test_params_are_read_after_stale_restore_cleanup[kept-link]": ("explain_keep_going",),
    "test_ignore_patterns_are_read_after_stale_restore_cleanup[stale-link]": ("leave_out_explain",),
    "test_ignore_patterns_are_read_after_stale_restore_cleanup[kept-link]": ("explain",),
    f"{_TOLERANCE}[stale-link]": ("leave_out", "dry_run_keep_going"),
    f"{_TOLERANCE}[kept-link]": ("leave_out_explain",),
    f"{_INLINE}[inline-listing]": ("dry_run_keep_going",),
    f"{_INLINE}[committed-listing]": ("explain",),
    f"{_INLINE}[no-listing]": ("leave_out", "dry_run"),
    "test_tracked_params_are_read_after_their_restore[restored]": ("leave_out",),
    "test_tracked_params_are_read_after_their_restore[present]": ("dry_run",),
    f"{_OLD_INSTANCE}[removed-instance-link]": ("dry_run",),
    f"{_OLD_INSTANCE}[kept-link]": ("explain",),
    "test_tracked_ignore_patterns_are_read_after_their_restore[restored]": ("explain_keep_going",),
    "test_tracked_ignore_patterns_are_read_after_their_restore[present]": ("leave_out_explain",),
    "test_saved_input_warning_sees_a_member_made_readable_by_the_tracked_restore": (
        "dry_run_keep_going",
    ),
    "test_incremental_output_check_sees_a_tracked_output_restored_before_it[restored]": (
        "leave_out",
    ),
    "test_incremental_output_check_sees_a_tracked_output_restored_before_it[present]": ("explain",),
    # A regression row: every prediction its defect showed on
    _MAPPED_REFUSAL: tuple(_SURFACES),
    "test_mapped_incremental_output_check_sees_a_tracked_output_restored_before_it[present]": (
        "dry_run",
    ),
}

# The full grid: each test case, on every prediction
_FULL = list(_PARTS)

# The cases of the range PIVOT_DIFFERENTIAL_SEEDS names, which compare every prediction
_SEEDED = helpers.seeded_cases(_FULL, [])


@pytest.fixture(scope="module")
def projects(tmp_path_factory: pytest.TempPathFactory) -> helpers.SharedProjects:
    return helpers.SharedProjects(tmp_path_factory, "restored-start-projects")


def _helper_write(root: pathlib.Path, path: str, text: str) -> pathlib.Path:
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text)
    return target


def _helper_commit(root: pathlib.Path, home: pathlib.Path) -> None:
    for args in (("add", "-A"), ("commit", "-qm", "project")):
        helpers.ok(helpers.run_cli(root, home, "git", *args))


def _helper_track(root: pathlib.Path, home: pathlib.Path, *paths: str) -> None:
    helpers.ok(helpers.run_pivot(root, home, "track", *paths))
    _helper_commit(root, home)


def _helper_reads_seed(base: pathlib.Path) -> None:
    root, home = helpers.git_project(base)
    _helper_write(root, "pipeline.py", _CODE)
    _helper_write(root, ".pivotignore", "*.tmp\n")
    _helper_write(root, "data/raw/seed.txt", "seed\n")
    _helper_write(root, "data/d/a.txt", "a\n")
    _helper_write(root, "data/d/b.tmp", "b tmp\n")
    _helper_write(root, "trk/in.csv", "a,b\n1,2\n")
    _helper_write(root, "trk/other.txt", "other\n")
    _helper_write(root, "m/o", "m o\n")
    _helper_track(root, home, "trk", "m")
    helpers.ok(helpers.run_pivot(root, home, "repro"))
    document = yaml.safe_load((root / ".pivot/stages/w/d.lock").read_text())
    assert document["params"] == {"k": 1, "lr": 0.1}
    document = yaml.safe_load((root / ".pivot/stages/w/r.lock").read_text())
    assert document["records"]["deps"][0]["nfiles"] == 1


def _helper_listing_seed(base: pathlib.Path) -> None:
    root, home = helpers.git_project(base)
    _helper_write(root, "pipeline.py", _LISTING_CODE)
    for directory in ("data/src", "dd"):
        _helper_write(root, f"{directory}/a.txt", "a\n")
        _helper_write(root, f"{directory}/b.txt", "b\n")
    _helper_track(root, home, "dd")
    helpers.ok(helpers.run_pivot(root, home, "repro"))


def _helper_orphan_seed(base: pathlib.Path) -> None:
    root, home = helpers.git_project(base)
    _helper_write(root, "pipeline.py", _MAPPED_CODE)
    _helper_write(root, "data/raw/plan.yaml", "x: 1\n")
    _helper_write(root, "data/d/a.txt", "a\n")
    _helper_write(root, "data/d/b.tmp", "b tmp\n")
    helpers.ok(helpers.run_pivot(root, home, "repro"))
    ignore = root / ".pivotignore"
    ignore.unlink()
    ignore.symlink_to("data/q/T@x/ignore.txt")
    (root / "pipeline.py").write_text(_PLAIN_CODE)
    helpers.ok(helpers.run_pivot(root, home, "repro", "q/d"))
    assert (root / "data/q/T@x/ignore.txt").read_text() == "*.tmp\n"
    document = yaml.safe_load((root / ".pivot/stages/q/d.lock").read_text())
    assert document["records"]["deps"][0]["nfiles"] == 1


def _helper_warning_seed(base: pathlib.Path) -> None:
    root, home = helpers.git_project(base)
    _helper_write(root, "pipeline.py", _WARNING_CODE)
    target = _helper_write(root, "saved.txt", "value: 1\n")
    _helper_track(root, home, "saved.txt")
    helpers.ok(helpers.run_pivot(root, home, "repro", "--no-commit"))
    member = root / "data/p/tree/meta.pvt"
    assert member.read_text() == target.read_text()
    member.unlink()
    member.symlink_to("../../../saved.txt")
    target.unlink()


def _helper_incremental_seed(base: pathlib.Path) -> None:
    root, home = helpers.git_project(base)
    output = _helper_write(root, "data/incremental/keep.csv", "a,b\n1,2\n")
    _helper_track(root, home, "data/incremental/keep.csv")
    _helper_write(root, "pipeline.py", _INCREMENTAL_CODE)
    output.unlink()


def _helper_incremental_mapped_seed(base: pathlib.Path) -> None:
    """p/plan current, and p/cut@a's output tracked before p/cut is declared, so p/cut@a has no
    lock to prove the file its own."""
    root, home = helpers.git_project(base)
    _helper_write(root, "pipeline.py", _INCREMENTAL_PLAN_CODE)
    helpers.ok(helpers.run_pivot(root, home, "repro"))
    output = _helper_write(root, "data/p/cut@a.txt", "kept\n")
    _helper_track(root, home, "data/p/cut@a.txt")
    _helper_write(root, "pipeline.py", _INCREMENTAL_MAPPED_CODE)
    _helper_commit(root, home)
    output.unlink()


def _helper_stale(root: pathlib.Path) -> pathlib.Path:
    temp = root / _TEMP
    temp.mkdir()
    shutil.rmtree(root / "trk")
    return temp


def _helper_age(temp: pathlib.Path) -> None:
    old = time.time() - 7200
    os.utime(temp, (old, old))
    assert time.time() - temp.stat().st_mtime > 3600


def _helper_link(root: pathlib.Path, path: str, destination: str, text: str) -> None:
    _helper_write(root, f"{_TEMP}/{destination}", text)
    _helper_write(root, f"keep/{destination}", text)
    target = root / path
    target.unlink(missing_ok=True)


def _surfaces(request: pytest.FixtureRequest) -> tuple[str, ...]:
    """The predictions the test case of ``request`` compares: every one where the range
    ``PIVOT_DIFFERENTIAL_SEEDS`` names takes its case, else its part (``_PARTS``)."""
    case = request.node.name
    return tuple(_SURFACES) if case in _SEEDED else _PARTS[case]


def _helper_measure(
    root: pathlib.Path, home: pathlib.Path, flags: tuple[str, ...], chosen: Collection[str]
) -> _Measured:
    """Each prediction of ``chosen`` (``_SURFACES``) made in ``root``, which it leaves as it
    was, workspace and cache, and each run they predict, each in its own copy of ``root`` made
    before any of them; all with ``flags``."""
    surfaces = {name: _SURFACES[name] for name in chosen}
    copies = dict[tuple[str, ...], pathlib.Path]()
    for surface in surfaces.values():
        if surface.run not in copies:
            copied = root.parent / f"run-{len(copies)}"
            helpers.copy_tree(root, copied)
            copies[surface.run] = copied
    entries = checkout._entries(root)
    cache_root = root / ".pivot/cache"
    cached = tree_links._helper_cache_entries(cache_root)
    predictions = list[tuple[str, checkout._Surface, subprocess.CompletedProcess[str]]]()
    for name, surface in surfaces.items():
        predicted = helpers.run_pivot(
            root, home, *surface.prediction, *flags, extra_env={"PYTHONDONTWRITEBYTECODE": "1"}
        )
        assert checkout._entries(root) == entries, name
        assert tree_links._helper_cache_entries(cache_root) == cached, name
        predictions.append((name, surface, predicted))
    runs = {
        args: _Run(copied, helpers.run_pivot(copied, home, *args, *flags))
        for args, copied in copies.items()
    }
    return _Measured(root, predictions, runs)


def _helper_reasons(
    surface: checkout._Surface, predicted: subprocess.CompletedProcess[str]
) -> dict[str, str]:
    """Each stage's reason, as a prediction that exited 0 gives it."""
    if surface.text:
        return {
            stage: row["Reason"]
            for stage, row in helpers.explained_stages(predicted.stderr).items()
        }
    return {stage: row["reason"] for stage, row in json.loads(predicted.stdout)["stages"].items()}


def _helper_agree(measured: _Measured) -> None:
    for name, surface, predicted in measured.predictions:
        root, ran = measured.runs[surface.run]
        checkout._assert_agree(name, predicted, surface, ran, (measured.root, root))
        if predicted.returncode != 0:
            continue
        reasons = _helper_reasons(surface, predicted)
        completed = helpers.completed_stages(ran.stdout)
        assert {
            stage: reasons[stage].splitlines()[0]
            for stage, event in completed.items()
            if event["outcome"] not in ("restore", "run_cache")
        } == {
            stage: str(event["reason"]).splitlines()[0]
            for stage, event in completed.items()
            if event["outcome"] not in ("restore", "run_cache")
        }, name


def _helper_agree_refused(measured: _Measured, template: str) -> None:
    """Each prediction exits 0, as the run fails only ``template``, a mapped stage whose
    expansion it refuses after its start, and gives each stage the run's outcome and run key,
    ``template`` the first line of the run's reason, and the run's `Skipping:` lines."""
    for name, surface, predicted in measured.predictions:
        root, ran = measured.runs[surface.run]
        roots = (measured.root, root)
        shown = (
            f"{name}\n{predicted.stdout}{predicted.stderr}\n--- the run\n{ran.stdout}{ran.stderr}"
        )
        assert predicted.returncode == 0, shown
        decided = agreement._Ran(ran, (template,))
        assert checkout._decisions(surface, predicted) == {
            stage: (seen.outcome, seen.run_key) for stage, seen in decided.items()
        }, shown
        reason = str(helpers.completed_stages(ran.stdout)[template]["reason"])
        assert (
            _helper_reasons(surface, predicted)[template].splitlines()[0] == reason.splitlines()[0]
        ), shown
        skipping = [
            keep_going_agreement._normal("\n".join(helpers.skipping_lines(proc.stderr)), roots)
            for proc in (predicted, ran)
        ]
        assert skipping[0] == skipping[1], shown


def _helper_outcome(ran: _Run, stage: str, outcome: str) -> None:
    helpers.ok(ran.proc)
    completed = helpers.completed_stages(ran.proc.stdout)
    assert completed[stage]["outcome"] == outcome, ran.proc.stdout + ran.proc.stderr
    key = completed[stage]["run_key"]
    assert isinstance(key, str) and len(key) == 64, completed[stage]


def _helper_stale_after(ran: _Run) -> None:
    assert (ran.root / "trk/in.csv").read_text() == "a,b\n1,2\n"
    assert (ran.root / "trk/other.txt").read_text() == "other\n"
    assert not os.path.lexists(ran.root / _TEMP)


@pytest.mark.parametrize(
    ("target", "outcome", "contents", "exists"),
    [
        pytest.param(f"{_TEMP}/params.yaml", "skip", "k=1 lr=0.1\n", False, id="stale-link"),
        pytest.param("keep/params.yaml", "run", "k=2 lr=0.1\n", True, id="kept-link"),
    ],
)
def test_params_are_read_after_stale_restore_cleanup(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    projects: helpers.SharedProjects,
    target: str,
    outcome: str,
    contents: str,
    exists: bool,
) -> None:
    root, home = projects.git_project("reads", _helper_reads_seed, tmp_path / "subject")
    temp = _helper_stale(root)
    _helper_link(root, "params.yaml", "params.yaml", "w/d:\n  k: 2\n")
    (root / "params.yaml").symlink_to(target)
    _helper_age(temp)

    measured = _helper_measure(root, home, _CHECKOUT, _surfaces(request))

    for ran in measured.runs.values():
        _helper_stale_after(ran)
        _helper_outcome(ran, "w/d", outcome)
        assert (ran.root / "data/w/d.txt").read_text() == contents
        assert (ran.root / "params.yaml").readlink().as_posix() == target
        assert (ran.root / "params.yaml").exists() is exists
    _helper_agree(measured)


@pytest.mark.parametrize(
    ("target", "outcome", "exists"),
    [
        pytest.param(f"{_TEMP}/ignore", "run", False, id="stale-link"),
        pytest.param("keep/ignore", "skip", True, id="kept-link"),
    ],
)
def test_ignore_patterns_are_read_after_stale_restore_cleanup(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    projects: helpers.SharedProjects,
    target: str,
    outcome: str,
    exists: bool,
) -> None:
    root, home = projects.git_project("reads", _helper_reads_seed, tmp_path / "subject")
    temp = _helper_stale(root)
    _helper_link(root, ".pivotignore", "ignore", "*.tmp\n")
    (root / ".pivotignore").symlink_to(target)
    _helper_age(temp)

    measured = _helper_measure(root, home, _CHECKOUT, _surfaces(request))

    for ran in measured.runs.values():
        _helper_stale_after(ran)
        _helper_outcome(ran, "w/r", outcome)
        assert yaml.safe_load((ran.root / "data/w/r.yaml").read_text()) == {"files": 2}
        assert (ran.root / ".pivotignore").readlink().as_posix() == target
        assert (ran.root / ".pivotignore").exists() is exists
    _helper_agree(measured)


@pytest.mark.parametrize(
    ("target", "leave_refuses"),
    [
        pytest.param(f"../../{_TEMP}/o", False, id="stale-link"),
        pytest.param("../../keep/o", True, id="kept-link"),
    ],
)
def test_leave_out_missing_output_tolerance_sees_stale_restore_cleanup(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    projects: helpers.SharedProjects,
    target: str,
    leave_refuses: bool,
) -> None:
    root, home = projects.git_project("reads", _helper_reads_seed, tmp_path / "subject")
    temp = _helper_stale(root)
    for directory in (temp, root / "keep"):
        directory.mkdir(exist_ok=True)
        (directory / "o").symlink_to("../m/o")
    out = root / "data/w/o.txt"
    out.unlink()
    out.symlink_to(target)
    members = listing.decode((root / "m.pvt.listing").read_bytes())
    for member in members["files"]:
        cache.get_cache_path(root / ".pivot/cache/files", member["hash"]).unlink()
    shutil.rmtree(root / "m")
    _helper_age(temp)

    measured = _helper_measure(root, home, _CHECKOUT, _surfaces(request))

    for args, ran in measured.runs.items():
        _helper_stale_after(ran)
        assert not os.path.lexists(ran.root / "m")
        refuses = "--all" not in args or leave_refuses
        completed = helpers.completed_stages(ran.proc.stdout)
        assert (ran.proc.returncode, bool(completed)) == ((1, False) if refuses else (0, True))
        if refuses:
            assert [
                line.strip().partition(": ")[0]
                for line in ran.proc.stderr.splitlines()
                if line.lstrip().startswith("- ")
            ] == [f"- {ran.root / 'm'}"], ran.proc.stderr
        else:
            _helper_outcome(ran, "w/o", "restore")
            assert (ran.root / "data/w/o.txt").read_text() == "seed\n"
            assert {stage: event["outcome"] for stage, event in completed.items()} == {
                "w/d": "skip",
                "w/r": "skip",
                "w/o": "restore",
            }
    _helper_agree(measured)


def _helper_older_lock(root: pathlib.Path) -> None:
    stages = root / ".pivot/stages"
    path = stages / "w/s.lock"
    data: dict[str, Any] = yaml.safe_load(path.read_text())
    data.update(data.pop("records"))
    data["schema_version"] = 2
    for group in ("deps", "outs"):
        for entry in data[group]:
            if "listing" not in entry:
                continue
            listed = cache.get_cache_path(root / ".pivot/cache/files", entry["listing"])
            members = listing.decode(listed.read_bytes())
            for key in ("listing", "nfiles", "size"):
                del entry[key]
            entry["hash"] = "0123456789abcdef"
            entry["manifest"] = [dict(member) for member in members["files"]]
            entry["empty_dirs"] = members["empty_dirs"]
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    listing.output_listing_path(stages, types.ArtifactIdentity("w/s", None)).unlink()


@pytest.mark.parametrize(
    ("older", "keep_listing", "restores"),
    [
        pytest.param(True, False, True, id="inline-listing"),
        pytest.param(True, True, True, id="committed-listing"),
        pytest.param(False, False, False, id="no-listing"),
    ],
)
def test_restore_plan_uses_inline_listings_retained_by_tracked_discovery(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    projects: helpers.SharedProjects,
    older: bool,
    keep_listing: bool,
    restores: bool,
) -> None:
    root, home = projects.git_project("listing", _helper_listing_seed, tmp_path / "subject")
    record = track.read_pvt_file(root / "dd.pvt")
    assert record is not None
    listed = (root / "dd.pvt.listing").read_bytes()
    assert listing.digest(listed) == record["hash"]
    assert (root / "data/w/s/x.pvt").read_text() == "row member\n"
    if older:
        _helper_older_lock(root)
    if not keep_listing:
        (root / "dd.pvt.listing").unlink()
    cache.get_cache_path(root / ".pivot/cache/files", record["hash"]).unlink(missing_ok=True)
    shutil.rmtree(root / "dd")

    measured = _helper_measure(root, home, _CHECKOUT, _surfaces(request))

    assert not cache.get_cache_path(root / ".pivot/cache/files", record["hash"]).exists()
    for args, ran in measured.runs.items():
        assert (ran.root / "dd").exists() is restores
        if restores:
            assert {p.name: p.read_text() for p in (ran.root / "dd").iterdir()} == {
                "a.txt": "a\n",
                "b.txt": "b\n",
            }
            _helper_outcome(ran, "w/r", "skip")
        elif "--all" in args:
            assert ran.proc.returncode == 0, ran.proc.stdout + ran.proc.stderr
            assert "w/r" not in helpers.completed_stages(ran.proc.stdout)
            assert len(helpers.skipping_lines(ran.proc.stderr)) == 1
        else:
            assert (ran.proc.returncode, helpers.completed_stages(ran.proc.stdout)) == (1, {})
        if older:
            assert (
                cache.get_cache_path(ran.root / ".pivot/cache/files", record["hash"]).read_bytes()
                == listed
            )
    _helper_agree(measured)


@pytest.mark.parametrize(
    "missing", [pytest.param(True, id="restored"), pytest.param(False, id="present")]
)
def test_tracked_params_are_read_after_their_restore(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    projects: helpers.SharedProjects,
    missing: bool,
) -> None:
    root, home = projects.git_project("reads", _helper_reads_seed, tmp_path / "subject")
    text = "w/d:\n  lr: 0.5\n"
    params = _helper_write(root, "params.yaml", text)
    _helper_track(root, home, "params.yaml")
    if missing:
        params.unlink()

    measured = _helper_measure(root, home, _CHECKOUT, _surfaces(request))

    for ran in measured.runs.values():
        _helper_outcome(ran, "w/d", "run")
        assert (ran.root / "params.yaml").read_text() == text
        assert (ran.root / "data/w/d.txt").read_text() == "k=1 lr=0.5\n"
    _helper_agree(measured)


def _helper_queries(root: pathlib.Path, home: pathlib.Path) -> dict[str, _Decisions]:
    found = dict[str, _Decisions]()
    for name, flags in (("status", ()), ("status_explain", ("--explain",))):
        proc = helpers.run_pivot(root, home, "status", "--json", *flags)
        helpers.ok(proc)
        found[name] = {
            row["name"]: (row["outcome"], row["run_key"], row["reason"].splitlines()[0])
            for row in json.loads(proc.stdout)["stages"]
            if row["status"] != "orphaned"
        }
    rows = agreement._api_rows(root)
    found["api"] = {
        row["stage"]: (row["outcome"], row["run_key"], row["reason"].splitlines()[0])
        for row in rows
    }
    with agreement._loaded(root) as pipeline:
        rpc = anyio.run(agreement._rpc_rows, pipeline, list(found["api"]))
    found["rpc"] = {
        name: (row["outcome"], row["run_key"], row["reason"].splitlines()[0])
        for name, row in rpc.items()
    }
    return found


@pytest.mark.parametrize(
    ("target", "outcome", "exists"),
    [
        pytest.param("data/q/T@x/ignore.txt", "run", False, id="removed-instance-link"),
        pytest.param("keep/ignore", "skip", True, id="kept-link"),
    ],
)
def test_ignore_patterns_are_read_after_an_old_instance_is_removed(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    projects: helpers.SharedProjects,
    target: str,
    outcome: str,
    exists: bool,
) -> None:
    root, home = projects.git_project("orphan", _helper_orphan_seed, tmp_path / "subject")
    _helper_write(root, "keep/ignore", "*.tmp\n")
    ignore = root / ".pivotignore"
    ignore.unlink()
    ignore.symlink_to(target)
    before = checkout._entries(root)
    cached = tree_links._helper_cache_entries(root / ".pivot/cache")

    queries = _helper_queries(root, home)
    assert checkout._entries(root) == before
    assert tree_links._helper_cache_entries(root / ".pivot/cache") == cached
    measured = _helper_measure(root, home, (), _surfaces(request))

    for ran in measured.runs.values():
        _helper_outcome(ran, "q/d", outcome)
        assert not os.path.lexists(ran.root / "data/q/T@x")
        assert (ran.root / ".pivotignore").readlink().as_posix() == target
        assert (ran.root / ".pivotignore").exists() is exists
        assert yaml.safe_load((ran.root / "data/q/d.yaml").read_text()) == {"files": 2}
    ran = measured.runs[("repro", "--jsonl")]
    decisions = {
        name: (event["outcome"], event["run_key"], str(event["reason"]).splitlines()[0])
        for name, event in helpers.completed_stages(ran.proc.stdout).items()
    }
    for name, rows in queries.items():
        assert rows == decisions, name
    _helper_agree(measured)


@pytest.mark.parametrize(
    "missing", [pytest.param(True, id="restored"), pytest.param(False, id="present")]
)
def test_tracked_ignore_patterns_are_read_after_their_restore(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    projects: helpers.SharedProjects,
    missing: bool,
) -> None:
    root, home = projects.git_project("reads", _helper_reads_seed, tmp_path / "subject")
    _helper_track(root, home, ".pivotignore")
    if missing:
        (root / ".pivotignore").unlink()

    measured = _helper_measure(root, home, _CHECKOUT, _surfaces(request))

    for ran in measured.runs.values():
        _helper_outcome(ran, "w/r", "skip")
        assert (ran.root / ".pivotignore").read_text() == "*.tmp\n"
        assert yaml.safe_load((ran.root / "data/w/r.yaml").read_text()) == {"files": 2}
    _helper_agree(measured)


def test_saved_input_warning_sees_a_member_made_readable_by_the_tracked_restore(
    tmp_path: pathlib.Path, request: pytest.FixtureRequest, projects: helpers.SharedProjects
) -> None:
    root, home = projects.git_project("warning", _helper_warning_seed, tmp_path / "subject")
    member = root / "data/p/tree/meta.pvt"
    assert member.is_symlink() and not member.exists()

    measured = _helper_measure(root, home, _CHECKOUT, _surfaces(request))

    for ran in measured.runs.values():
        helpers.ok(ran.proc)
        assert (ran.root / "saved.txt").read_text() == "value: 1\n"
        assert (ran.root / "data/p/tree/meta.pvt").read_text() == "value: 1\n"
    for name, surface, predicted in measured.predictions:
        ran = measured.runs[surface.run]
        warnings = [
            [line for line in proc.stderr.splitlines() if line.startswith("Warning: sidecar ")]
            for proc in (predicted, ran.proc)
        ]
        assert warnings == [[], []], (name, predicted.stderr, ran.proc.stderr)
    _helper_agree(measured)


@pytest.mark.parametrize(
    "missing", [pytest.param(True, id="restored"), pytest.param(False, id="present")]
)
def test_incremental_output_check_sees_a_tracked_output_restored_before_it(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    projects: helpers.SharedProjects,
    missing: bool,
) -> None:
    root, home = projects.git_project("incremental", _helper_incremental_seed, tmp_path / "subject")
    output = root / "data/incremental/keep.csv"
    record = track.read_pvt_file(track.get_pvt_path(output))
    assert record is not None
    assert cache.get_cache_path(root / ".pivot/cache/files", record["hash"]).is_file()
    if not missing:
        output.write_text("a,b\n1,2\n")
    assert output.exists() is not missing
    assert not (root / ".pivot/stages/incremental/keep.lock").exists()

    measured = _helper_measure(root, home, _CHECKOUT, _surfaces(request))

    refused = (
        "Error: The following incremental output files exist but are not in cache:\n"
        + "  - incremental/keep: <root>/data/incremental/keep.csv\n\n"
        + "Running the pipeline will DELETE these files and they cannot be restored.\n"
        + "To proceed anyway, use --allow-uncached-incremental or back up these files first."
    )
    for ran in measured.runs.values():
        assert (ran.proc.returncode, helpers.completed_stages(ran.proc.stdout)) == (1, {})
        assert keep_going_agreement._error(ran.proc.stderr, (ran.root,)) == refused
        assert (ran.root / "data/incremental/keep.csv").read_text() == "a,b\n1,2\n"
        assert not (ran.root / ".pivot/stages/incremental/keep.lock").exists()
    _helper_agree(measured)


@pytest.mark.parametrize(
    "missing", [pytest.param(True, id="restored"), pytest.param(False, id="present")]
)
def test_mapped_incremental_output_check_sees_a_tracked_output_restored_before_it(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    projects: helpers.SharedProjects,
    missing: bool,
) -> None:
    """The start restores p/cut@a's tracked output before p/cut expands, so the run refuses
    p/cut there, adding no instance, as where the file stood."""
    root, home = projects.git_project(
        "incremental-mapped", _helper_incremental_mapped_seed, tmp_path / "subject"
    )
    output = root / "data/p/cut@a.txt"
    record = track.read_pvt_file(track.get_pvt_path(output))
    assert record is not None
    assert cache.get_cache_path(root / ".pivot/cache/files", record["hash"]).is_file()
    if not missing:
        output.write_text("kept\n")
    assert output.exists() is not missing
    assert (root / ".pivot/stages/p/plan.lock").is_file()
    assert not (root / ".pivot/stages/p/cut@a.lock").exists()

    measured = _helper_measure(root, home, _CHECKOUT, _surfaces(request))

    refused = (
        "cannot expand over the files of 'p/plan': "
        + "The following incremental output files exist but are not in cache:\n"
        + "  - p/cut@a: <root>/data/p/cut@a.txt\n\n"
        + "Running the pipeline will DELETE these files and they cannot be restored.\n"
        + "To proceed anyway, use --allow-uncached-incremental or back up these files first."
    )
    for ran in measured.runs.values():
        assert ran.proc.returncode == 1, ran.proc.stdout + ran.proc.stderr
        decided = agreement._Ran(ran.proc, ("p/cut",))
        assert decided == {
            "p/plan": agreement.Seen("skip", decided["p/plan"].run_key, []),
            "p/cut": agreement.Seen("cannot_run", None, []),
        }, ran.proc.stdout
        reason = str(helpers.completed_stages(ran.proc.stdout)["p/cut"]["reason"])
        assert keep_going_agreement._normal(reason, (ran.root,)) == refused
        assert (ran.root / "data/p/cut@a.txt").read_text() == "kept\n"
        assert not (ran.root / ".pivot/stages/p/cut@a.lock").exists()
    _helper_agree_refused(measured, "p/cut")


def test_restored_start_parts_cover_every_prediction() -> None:
    """Each part (``_PARTS``) is a part of ``_SURFACES`` and names a test of this module; between
    them the parts hold every prediction; the mapped stage's refused expansion, a regression
    row, holds every prediction; each case of the old-instance test holds the run `pivot repro`,
    whose decisions it holds its queries to, and the leave-out tolerance's restoring case and
    the case with no listing each hold a run in leave-out mode and one outside it. A set
    ``PIVOT_DIFFERENTIAL_SEEDS`` names cases of the full grid."""
    outside = helpers.seeded_range_outside(_FULL)
    plain = {name for name, surface in _SURFACES.items() if surface.run == ("repro", "--jsonl")}
    leave_out = {name for name, surface in _SURFACES.items() if "--all" in surface.run}

    for case, part in _PARTS.items():
        assert part and set(part) <= set(_SURFACES), case
        assert case.startswith("test_") and case.partition("[")[0] in globals(), case
    assert {surface for part in _PARTS.values() for surface in part} == set(_SURFACES)
    assert _PARTS[_MAPPED_REFUSAL] == tuple(_SURFACES)
    for case in (f"{_OLD_INSTANCE}[removed-instance-link]", f"{_OLD_INSTANCE}[kept-link]"):
        assert set(_PARTS[case]) & plain, case
    for case in (f"{_TOLERANCE}[stale-link]", f"{_INLINE}[no-listing]"):
        assert set(_PARTS[case]) & leave_out and set(_PARTS[case]) - leave_out, case
    assert outside is None, outside
