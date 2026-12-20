"""Each prediction of a run with `--checkout-missing` finds a restore temporary as that run's
restore leaves it: one the restore clears first (a killed restore's staging entry or temporary
of the restored path itself, a temporary over an hour old beside it) is gone, one it keeps (a
young temporary, one a failed restore never reaches) stands, and a user file stands whatever
the restore does. A stage that reads a path through a symlink to the temporary, or whose
output is one, is decided, or refused before any stage, as the run decides or refuses it
(``test_checkout_missing_predictions._assert_agree``). Each test name holds
``checkout_missing``.

Each test makes both runs, whose results it reads, and compares one prediction with its run in
the normal test job (``_PARTS``); between them the tests compare each prediction.
``PIVOT_DIFFERENTIAL_SEEDS=N`` compares every prediction in cases 0 to N-1 of the full grid
(``_FULL``), and ``=A:B`` in cases A to B-1; a range that is empty or reaches past the grid fails
``test_checkout_missing_leftover_parts_cover_every_prediction``.
"""

from __future__ import annotations

import functools
import hashlib
import os
import shutil
import time
from typing import TYPE_CHECKING, NamedTuple

import pytest

from pivot.storage import cache, track
from tests import helpers
from tests.cli import keep_going_agreement
from tests.cli import test_checkout_missing_predictions as checkout

if TYPE_CHECKING:
    import pathlib
    import subprocess
    from collections.abc import Callable


@pytest.fixture(scope="module")
def projects(tmp_path_factory: pytest.TempPathFactory) -> helpers.SharedProjects:
    return helpers.SharedProjects(tmp_path_factory, "checkout-missing-leftovers")


def _input_read_through_via(root: pathlib.Path, home: pathlib.Path) -> None:
    """data/raw/input.txt tracked and missing, its object in the cache; test/read read
    data/raw/via.txt."""
    tracked = checkout._write(root, "data/raw/input.txt", "a")
    checkout._track(root, home, "data/raw/input.txt")
    checkout._write(root, "data/raw/via.txt", "partial")
    checkout._seed(root, home)
    tracked.unlink()


def _staging_entry_beside_input(root: pathlib.Path) -> pathlib.Path:
    """The staging entry a killed restore of data/raw/input.txt left beside it, and
    data/raw/via.txt made a symlink to it; the entry, whose name holds a token of the project's
    path (``cache.restore_staging_path``), so each copy of the project makes its own."""
    leftover = cache.restore_staging_path(root / "data/raw/input.txt")
    leftover.write_text("partial")
    via = root / "data/raw/via.txt"
    via.unlink()
    via.symlink_to(leftover.name)
    return leftover


def _staging_entry_beside_unreadable_input(root: pathlib.Path) -> pathlib.Path:
    """``_staging_entry_beside_input``, with input.txt's cache object one this user cannot read,
    which a copy opens."""
    record = track.read_pvt_file(track.get_pvt_path(root / "data/raw/input.txt"))
    assert record is not None
    cache.get_cache_path(root / ".pivot" / "cache" / "files", record["hash"]).chmod(0)
    return _staging_entry_beside_input(root)


def _directory_read_through_in(root: pathlib.Path, home: pathlib.Path) -> None:
    """trk/ tracked and missing, its objects in the cache; test/read read data/in.txt."""
    checkout._write(root, "trk/a.txt", "a")
    checkout._track(root, home, "trk")
    checkout._write(root, "data/in.txt", "partial")
    checkout._seed(root, home)
    shutil.rmtree(root / "trk")


def _young_temporary_in_the_root(root: pathlib.Path) -> pathlib.Path:
    """A restore temporary .pivot_restore_x.dir/ in the project root, holding in.txt, made just
    now, so no restore clears it: a directory restore there clears only one over an hour old
    (``cache._stale_restore_temps``); and data/in.txt made a symlink to its in.txt."""
    leftover = root / ".pivot_restore_x.dir"
    checkout._write(root, ".pivot_restore_x.dir/in.txt", "partial")
    read = root / "data/in.txt"
    read.unlink()
    read.symlink_to("../.pivot_restore_x.dir/in.txt")
    return leftover


def _stale_temporary_in_the_root(root: pathlib.Path) -> pathlib.Path:
    """``_young_temporary_in_the_root``'s temporary and symlink, the temporary's mtime two hours
    old, so a directory restore there clears it as stale (``cache._cleanup_stale_restore_temps``)."""
    leftover = _young_temporary_in_the_root(root)
    old = time.time() - 2 * 60 * 60
    os.utime(leftover, (old, old))
    return leftover


def _orphan_of_the_directory_restore(root: pathlib.Path) -> pathlib.Path:
    """A temporary a killed restore of trk/ left beside it, holding a.txt, named by that
    restore's token of the project's path (``cache.restore_staging_path``'s name, ``.d1`` in
    place of ``.file``), so each copy of the project makes its own; and data/in.txt made a
    symlink to its a.txt. Only trk's own restore clears it, young as it is
    (``cache._cleanup_fresh_restore_orphans``)."""
    leftover = cache.restore_staging_path(root / "trk").with_suffix(".d1")
    checkout._write(root, f"{leftover.name}/a.txt", "partial")
    read = root / "data/in.txt"
    read.unlink()
    read.symlink_to(f"../{leftover.name}/a.txt")
    return leftover


# ``checkout._CODE`` with test/grow, an incremental stage whose output is data/test/grow.txt
_GROW_CODE = checkout._CODE.replace(
    "from pivot.compose import Pipeline, stage\n",
    "from typing import Annotated\n\nfrom pivot.compose import Pipeline, incremental, stage\n",
).replace(
    "with Pipeline(",
    "@stage\ndef grow(raw: str, previous: str) -> Annotated[str, incremental]:\n"
    + "    return previous + raw\n\n\nwith Pipeline(",
)


def _directory_beside_a_grow_that_never_ran(root: pathlib.Path, home: pathlib.Path) -> None:
    """trk/ tracked and missing, its objects in the cache; test/keep ran, test/grow never did."""
    checkout._write(root, "trk/a.txt", "a")
    checkout._track(root, home, "trk")
    checkout._write(root, "data/raw/grow.txt", "g")
    helpers.ok(helpers.run_pivot(root, home, "repro", "test/keep"))
    shutil.rmtree(root / "trk")


def _stale_temporary_holding_the_output(root: pathlib.Path) -> pathlib.Path:
    """``_stale_temporary_in_the_root``'s temporary, holding grow.txt, and test/grow's output
    data/test/grow.txt a symlink to it."""
    leftover = root / ".pivot_restore_x.dir"
    checkout._write(root, ".pivot_restore_x.dir/grow.txt", "grown")
    old = time.time() - 2 * 60 * 60
    os.utime(leftover, (old, old))
    output = root / "data/test/grow.txt"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.symlink_to("../../.pivot_restore_x.dir/grow.txt")
    return leftover


def _user_file_held_as_the_output(root: pathlib.Path) -> pathlib.Path:
    """The user's file keep/grow.txt, which no restore clears, and test/grow's output
    data/test/grow.txt a symlink to it; the user's file."""
    held = checkout._write(root, "keep/grow.txt", "grown")
    output = root / "data/test/grow.txt"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.symlink_to("../../keep/grow.txt")
    return held


class _Leftover(NamedTuple):
    """A project whose stage of interest reads, or writes its output, through a symlink to a
    restore temporary that a run's --checkout-missing restore may clear first, or to a user
    file."""

    call: str
    """The stage of interest's call in ``code``'s pipeline."""
    build: Callable[[pathlib.Path, pathlib.Path], None]
    """Its first run, then its changes."""
    leave: Callable[[pathlib.Path], pathlib.Path]
    """The temporary (or the user file), made in each copy of the project, and the symlink to
    it; the temporary."""
    config: str | None = None
    """The project's configuration, where given."""
    code: str = checkout._CODE
    """The pipeline the call joins."""


class _LeftoverCase(NamedTuple):
    """Each run of ``_through_the_leftover``, by its arguments, with the project it ran in, and
    the temporary of each project: the predicting one's, the restoring run's, the leave-out
    run's."""

    ran: dict[tuple[str, ...], tuple[pathlib.Path, subprocess.CompletedProcess[str]]]
    leftovers: list[pathlib.Path]


_PREDICTIONS = ("dry_run", "explain", "leave_out_dry_run", "leave_out_explain")
"""The predictions of a run with --checkout-missing each test can compare, by their names in
``checkout._surfaces``: those of the restoring run and of the leave-out run."""

# The prediction each test compares in the normal test job, by its name
_PARTS: dict[str, tuple[str, ...]] = {
    "test_checkout_missing_predictions_find_missing_a_dependency_through_a_leftover_cleared_first": (
        "dry_run",
    ),
    "test_checkout_missing_predictions_find_missing_a_dependency_through_a_stale_temporary": (
        "leave_out_explain",
    ),
    "test_checkout_missing_predictions_find_missing_a_dependency_through_a_directory_restores_orphan": (
        "explain",
    ),
    "test_checkout_missing_predictions_read_a_dependency_through_a_young_temporary_kept": (
        "leave_out_dry_run",
    ),
    "test_checkout_missing_predictions_check_no_incremental_output_through_a_stale_temporary": (
        "dry_run",
    ),
    "test_checkout_missing_predictions_refuse_an_uncached_incremental_output_held_as_a_user_file": (
        "explain",
    ),
    "test_checkout_missing_predictions_keep_the_leftover_of_a_restore_that_fails": (
        "leave_out_dry_run",
    ),
}

# The full grid: each test, on every prediction
_FULL = list(_PARTS)

# The tests of the range PIVOT_DIFFERENTIAL_SEEDS names, which compare every prediction
_SEEDED = helpers.seeded_cases(_FULL, [])


def _surfaces(request: pytest.FixtureRequest) -> tuple[str, ...]:
    """The predictions the test of ``request`` compares: every one where the range
    ``PIVOT_DIFFERENTIAL_SEEDS`` names takes it, else its part (``_PARTS``)."""
    case = request.node.name
    return _PREDICTIONS if case in _SEEDED else _PARTS[case]


def _built(leftover: _Leftover, directory: pathlib.Path) -> None:
    """The project ``leftover`` builds, before its temporary, laid out in ``directory`` as
    ``helpers.git_project`` lays it out."""
    root, home = helpers.git_project(directory)
    if leftover.config is not None:
        (root / ".pivot" / "config.yaml").write_text(leftover.config)
    (root / "pipeline.py").write_text(f"{leftover.code}    {leftover.call}\n")
    leftover.build(root, home)


def _through_the_leftover(
    projects: helpers.SharedProjects,
    tmp_path: pathlib.Path,
    leftover: _Leftover,
    request: pytest.FixtureRequest,
) -> _LeftoverCase:
    """The project ``leftover`` makes, its build made once a session (``_built``). The
    restoring run and the leave-out run, each on a copy of its own, and each prediction with
    --checkout-missing the test of ``request`` compares (``_surfaces``), which agrees with the
    run it predicts (``checkout._assert_agree``)."""
    key = (leftover.call, leftover.build.__name__, leftover.config, leftover.code)
    root, home = projects.git_project(
        f"leftover-{hashlib.sha256(repr(key).encode()).hexdigest()[:16]}",
        functools.partial(_built, leftover),
        tmp_path / "predicting",
    )
    every = checkout._surfaces("test/read")
    surfaces = {name: every[name] for name in _surfaces(request)}
    copies: dict[tuple[str, ...], tuple[pathlib.Path, pathlib.Path]] = {
        run: checkout._project(root.parent, tmp_path / f"run-{index}")
        for index, run in enumerate((checkout._RESTORING_RUN, checkout._LEAVE_OUT_RUN))
    }
    leftovers = [leftover.leave(made) for made in (root, *(copy for copy, _ in copies.values()))]

    predicted = {
        name: helpers.run_pivot(root, home, *surface.prediction, "--checkout-missing")
        for name, surface in surfaces.items()
    }
    ran = {
        run: (run_root, helpers.run_pivot(run_root, run_home, *run, "--checkout-missing"))
        for run, (run_root, run_home) in copies.items()
    }

    for name, surface in surfaces.items():
        run_root, run = ran[surface.run]
        checkout._assert_agree(name, predicted[name], surface, run, (root, run_root))
    return _LeftoverCase(ran, leftovers)


_READ_VIA = 'read(pipeline.input("via.txt", t=str))'
_READ_IN = 'read(pipeline.input("in.txt", path="data/in.txt", t=str))'
_GROW = 'grow(raw=pipeline.input("grow.txt"), previous=pipeline.previous())'


def _outcomes(run: subprocess.CompletedProcess[str]) -> dict[str, object]:
    return {
        stage: event["outcome"] for stage, event in helpers.completed_stages(run.stdout).items()
    }


def test_checkout_missing_predictions_find_missing_a_dependency_through_a_leftover_cleared_first(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects, request: pytest.FixtureRequest
) -> None:
    """data/raw/input.txt is tracked and missing, and a killed restore of it left its staging
    entry beside it, which test/read reads through the symlink data/raw/via.txt. With
    --checkout-missing the run's start clears the entry before it restores input.txt, so the
    check of the missing inputs after the restore finds via.txt missing: the run refuses before
    any stage, and the leave-out run leaves test/read out. Each prediction makes that check on
    the workspace as the restore leaves it, writing nothing."""
    case = _through_the_leftover(
        projects,
        tmp_path,
        _Leftover(_READ_VIA, _input_read_through_via, _staging_entry_beside_input),
        request,
    )

    restoring_root, restoring = case.ran[checkout._RESTORING_RUN]
    leave_out_root, leave_out = case.ran[checkout._LEAVE_OUT_RUN]
    assert restoring.returncode == 1, restoring.stdout
    assert keep_going_agreement._error(restoring.stderr, (restoring_root,)) == (
        "Error: Stage 'test/read' depends on input 'via.txt' (path data/raw/via.txt), which does "
        + "not exist\n\nTip: Ensure the file exists or is produced by another stage"
    ), restoring.stderr
    assert sorted(helpers.completed_stages(leave_out.stdout)) == ["test/keep"]
    assert [os.path.lexists(leftover) for leftover in case.leftovers] == [True, False, False]
    assert (restoring_root / "data/raw/input.txt").read_text() == "a"
    assert (leave_out_root / "data/raw/input.txt").read_text() == "a"


def test_checkout_missing_predictions_find_missing_a_dependency_through_a_stale_temporary(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects, request: pytest.FixtureRequest
) -> None:
    """trk/ is tracked and missing, and a restore temporary .pivot_restore_x.dir/ more than an
    hour old stands in the project root; test/read reads data/in.txt, a symlink to
    ../.pivot_restore_x.dir/in.txt. With --checkout-missing the run's restore of trk clears the
    stale temporary beside it, so the check of the missing inputs after the restore finds
    data/in.txt missing: the run refuses before any stage, and the leave-out run leaves
    test/read out. Each prediction makes that check on the workspace as the restore leaves it,
    writing nothing."""
    case = _through_the_leftover(
        projects,
        tmp_path,
        _Leftover(_READ_IN, _directory_read_through_in, _stale_temporary_in_the_root),
        request,
    )

    restoring_root, restoring = case.ran[checkout._RESTORING_RUN]
    leave_out_root, leave_out = case.ran[checkout._LEAVE_OUT_RUN]
    assert (restoring.returncode, helpers.completed_stages(restoring.stdout)) == (1, {})
    assert sorted(helpers.completed_stages(leave_out.stdout)) == ["test/keep"]
    assert [os.path.lexists(leftover) for leftover in case.leftovers] == [True, False, False]
    assert (restoring_root / "trk/a.txt").read_text() == "a"
    assert (leave_out_root / "trk/a.txt").read_text() == "a"


def test_checkout_missing_predictions_find_missing_a_dependency_through_a_directory_restores_orphan(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects, request: pytest.FixtureRequest
) -> None:
    """trk/ is tracked and missing, and a killed restore of trk left a temporary beside it, named
    by that restore's token and made just now (``_orphan_of_the_directory_restore``); test/read
    reads data/in.txt, a symlink into it. With --checkout-missing the run's restore of trk
    clears its own temporaries under its lock before it restores, though no stale sweep would
    take this one, so the check of the missing inputs after the restore finds data/in.txt
    missing: the run refuses before any stage, and the leave-out run leaves test/read out. Each
    prediction makes that check on the workspace as the restore leaves it, writing nothing."""
    case = _through_the_leftover(
        projects,
        tmp_path,
        _Leftover(_READ_IN, _directory_read_through_in, _orphan_of_the_directory_restore),
        request,
    )

    restoring_root, restoring = case.ran[checkout._RESTORING_RUN]
    leave_out_root, leave_out = case.ran[checkout._LEAVE_OUT_RUN]
    assert restoring.returncode == 1, restoring.stdout
    assert keep_going_agreement._error(restoring.stderr, (restoring_root,)) == (
        "Error: Stage 'test/read' depends on input 'in.txt' (path data/in.txt), which does "
        + "not exist\n\nTip: Ensure the file exists or is produced by another stage"
    ), restoring.stderr
    assert sorted(helpers.completed_stages(leave_out.stdout)) == ["test/keep"]
    assert [os.path.lexists(leftover) for leftover in case.leftovers] == [True, False, False]
    assert (restoring_root / "trk/a.txt").read_text() == "a"
    assert (leave_out_root / "trk/a.txt").read_text() == "a"


def test_checkout_missing_predictions_read_a_dependency_through_a_young_temporary_kept(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects, request: pytest.FixtureRequest
) -> None:
    """``test_..._through_a_stale_temporary``'s project, with the temporary .pivot_restore_x.dir/
    made just now: the run's restore of trk clears no temporary under an hour old, so test/read
    reads data/in.txt through it, unchanged, and skips, in the run and in the leave-out run.
    Each prediction keeps the temporary as the run keeps it and skips test/read too."""
    case = _through_the_leftover(
        projects,
        tmp_path,
        _Leftover(_READ_IN, _directory_read_through_in, _young_temporary_in_the_root),
        request,
    )

    restoring_root, restoring = case.ran[checkout._RESTORING_RUN]
    leave_out_root, leave_out = case.ran[checkout._LEAVE_OUT_RUN]
    assert [_outcomes(restoring), _outcomes(leave_out)] == [
        {"test/keep": "skip", "test/read": "skip"}
    ] * 2, restoring.stdout + leave_out.stdout
    assert [os.path.lexists(leftover) for leftover in case.leftovers] == [True, True, True]
    assert [(root / "data/in.txt").read_text() for root in (restoring_root, leave_out_root)] == [
        "partial"
    ] * 2
    assert (restoring_root / "trk/a.txt").read_text() == "a"
    assert (leave_out_root / "trk/a.txt").read_text() == "a"


def test_checkout_missing_predictions_check_no_incremental_output_through_a_stale_temporary(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects, request: pytest.FixtureRequest
) -> None:
    """trk/ is tracked and missing, and the stale temporary .pivot_restore_x.dir/ stands in the
    project root (``_stale_temporary_in_the_root``); the incremental test/grow, which never ran,
    has its output data/test/grow.txt a symlink into it. With --checkout-missing the run's
    restore of trk clears the temporary, so its check of the incremental outputs before any
    stage (start step 9) finds no output there and test/grow runs. Each prediction makes that
    check through the start's one foresight, which holds the restore's removals, and runs it
    too, instead of refusing an output the cache lacks."""
    case = _through_the_leftover(
        projects,
        tmp_path,
        _Leftover(
            _GROW,
            _directory_beside_a_grow_that_never_ran,
            _stale_temporary_holding_the_output,
            code=_GROW_CODE,
        ),
        request,
    )

    restoring_root, restoring = case.ran[checkout._RESTORING_RUN]
    _, leave_out = case.ran[checkout._LEAVE_OUT_RUN]
    outcomes = [_outcomes(run) for run in (restoring, leave_out)]
    assert outcomes == [{"test/keep": "skip", "test/grow": "run"}] * 2, restoring.stdout
    assert [os.path.lexists(leftover) for leftover in case.leftovers] == [True, False, False]
    assert (restoring_root / "trk/a.txt").read_text() == "a"


def test_checkout_missing_predictions_refuse_an_uncached_incremental_output_held_as_a_user_file(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects, request: pytest.FixtureRequest
) -> None:
    """``test_..._check_no_incremental_output_through_a_stale_temporary``'s project, with
    test/grow's output data/test/grow.txt a symlink to the user's keep/grow.txt, which no
    restore clears: the run's check of the incremental outputs before any stage (start step 9)
    finds that output, which the cache lacks, after the restore of trk, and the run and the
    leave-out run refuse before any stage. Each prediction refuses with the same error."""
    case = _through_the_leftover(
        projects,
        tmp_path,
        _Leftover(
            _GROW,
            _directory_beside_a_grow_that_never_ran,
            _user_file_held_as_the_output,
            code=_GROW_CODE,
        ),
        request,
    )

    refused = (
        "Error: The following incremental output files exist but are not in cache:\n"
        + "  - test/grow: <root>/data/test/grow.txt\n\n"
        + "Running the pipeline will DELETE these files and they cannot be restored.\n"
        + "To proceed anyway, use --allow-uncached-incremental or back up these files first."
    )
    assert {
        run: (proc.returncode, _outcomes(proc), keep_going_agreement._error(proc.stderr, (root,)))
        for run, (root, proc) in case.ran.items()
    } == dict.fromkeys(case.ran, (1, dict[str, object](), refused))
    assert [os.path.lexists(leftover) for leftover in case.leftovers] == [True, True, True]
    assert [(root / "trk/a.txt").read_text() for root, _ in case.ran.values()] == ["a"] * 2


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a mode-000 object")
def test_checkout_missing_predictions_keep_the_leftover_of_a_restore_that_fails(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects, request: pytest.FixtureRequest
) -> None:
    """The staging entry's project (``_input_read_through_via``, ``_staging_entry_beside_input``)
    with copy the only checkout mode and input.txt's cache object one this user cannot read. The
    plan's restore of input.txt would clear the staging entry, then fail to read the object: the
    restoring run refuses before it restores anything, and the leave-out run restores only the
    paths the plan brings back, so it never clears the entry and test/read reads via.txt through
    it, unchanged. Each prediction keeps the entry as the run keeps it."""
    case = _through_the_leftover(
        projects,
        tmp_path,
        _Leftover(
            _READ_VIA,
            _input_read_through_via,
            _staging_entry_beside_unreadable_input,
            "cache:\n  checkout_mode: [copy]\n",
        ),
        request,
    )

    restoring_root, restoring = case.ran[checkout._RESTORING_RUN]
    leave_out_root, leave_out = case.ran[checkout._LEAVE_OUT_RUN]
    assert (restoring.returncode, helpers.completed_stages(restoring.stdout)) == (1, {})
    assert _outcomes(leave_out) == {"test/keep": "skip", "test/read": "skip"}, (
        leave_out.stdout + leave_out.stderr
    )
    assert [os.path.lexists(leftover) for leftover in case.leftovers] == [True, True, True]
    assert not os.path.lexists(restoring_root / "data/raw/input.txt")
    assert not os.path.lexists(leave_out_root / "data/raw/input.txt")


def test_checkout_missing_leftover_parts_cover_every_prediction() -> None:
    """Each other test of this module has a part (``_PARTS``), and each part is a part of the
    predictions (``_PREDICTIONS``), never empty; between them the parts hold every prediction.
    A set ``PIVOT_DIFFERENTIAL_SEEDS`` names cases of the full grid."""
    outside = helpers.seeded_range_outside(_FULL)
    tests = {
        name for name, value in globals().items() if name.startswith("test_") and callable(value)
    }

    assert set(_PARTS) == tests - {
        test_checkout_missing_leftover_parts_cover_every_prediction.__name__
    }
    for case, part in _PARTS.items():
        assert part and set(part) <= set(_PREDICTIONS), case
    assert {surface for part in _PARTS.values() for surface in part} == set(_PREDICTIONS)
    assert outside is None, outside
