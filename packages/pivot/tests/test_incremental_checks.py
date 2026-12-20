"""A run's refusals agree with ``skip.decide`` and with every prediction of the run.

``incremental_checks.incremental_refusal`` refuses a run before any stage starts, and a mapped
stage when it expands (``expansion.plan_instances``): an incremental output on disk that no lock
records, unless ``--allow-uncached-incremental``, and a lock an older pivot rewrote with this
pivot's restart proofs beside it, unless ``--force``. ``skip.decide`` gives the second
``cannot_run``, from the same rule (``skip.restart_refusal``). Each prediction of the run
(``repro --dry-run``, ``repro --explain``, ``run --dry-run``, ``run --explain`` and the
leave-out dry run) refuses exactly when its run does, with the same words, and shows each mapped
stage the run fails when it expands, for any refusal, with the run's reason; so do ``pivot
status`` and ``stage_decisions``, which take no refusal of the run's start but each of a mapped
stage's expansion. ``pivot commit``, which runs no stage, takes none of the expansion's checks of
an instance's outputs.

The normal test job runs each test that holds predictions to their runs on a part of its
surfaces (``_PARTS``), beside `stage_decisions`, which each reads, and each run its part
predicts: between them the parts hold every prediction and `pivot status`, and those of
``test_each_prediction_refuses_a_missing_tracked_file_exactly_when_its_run_does`` each of its
predictions. ``PIVOT_DIFFERENTIAL_SEEDS=N`` runs cases 0 to N-1 of the full grid (``_FULL``, each
case on every surface of its test), and ``PIVOT_DIFFERENTIAL_SEEDS=A:B`` cases A to B-1; a range
that is empty or reaches past the grid fails
``test_incremental_checks_parts_cover_every_prediction``.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import pathlib
import re
import shutil
from typing import TYPE_CHECKING, Any

import pytest
import yaml

from conftest import isolated_pivot_dir
from pivot import api, cli, discovery, exceptions, incremental_checks
from pivot.executor import core as executor_core
from pivot.storage import lock
from tests import helpers
from tests.cli import keep_going_agreement
from tests.cli import test_skip_decision_agreement as agreement

if TYPE_CHECKING:
    import subprocess
    from collections.abc import Callable, Collection

    import click.testing
    import pytest_mock

_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, incremental, stage


@stage
def grow(raw: str, previous: str) -> Annotated[str, incremental]:
    return previous + raw


@stage
def copy(raw: str) -> str:
    return raw


with Pipeline("p") as pipeline:
    grow(pipeline.input("in.txt"), pipeline.previous())
    copy(pipeline.input("in.txt"))
"""
"""`p/grow` keeps an incremental output and `p/copy` keeps none."""

_MAPPED_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, incremental, stage


@stage
def plan() -> Annotated[dict[str, str], directory]:
    return {"a.txt": "a", "b.txt": "b"}


@stage
def cut(entry: str, previous: str) -> Annotated[str, incremental]:
    return previous + entry


with Pipeline("p") as pipeline:
    cut(pipeline.map(plan()), pipeline.previous())
"""
"""`p/cut` is mapped over `p/plan`'s files, and each instance keeps an incremental output."""

_FLAGS = {"uncached": "--allow-uncached-incremental", "restart-proof": "--force"}
"""The flag that lets a run past each refusal."""

_REPRO_PREDICTIONS = {
    "repro dry run": ("repro", "--dry-run", "--json"),
    "repro dry run text": ("repro", "--dry-run"),
    "repro explain": ("repro", "--explain"),
    "leave-out dry run": ("repro", "--all", "--keep-going", "--dry-run", "--json"),
}
_JSON_PREDICTIONS = ("repro dry run", "leave-out dry run", "run dry run")
_OWN_RUN = {
    "repro dry run": "repro",
    "repro dry run text": "repro",
    "repro explain": "repro",
    "leave-out dry run": "leave-out run",
    "run dry run": "run",
    "run explain": "run",
}
"""The run each prediction predicts."""

_PREDICTIONS = (*_REPRO_PREDICTIONS, "run dry run", "run explain")
"""Each prediction of a run, by name: of `pivot repro`, its leave-out run and `pivot run`."""

_STATUSES = ("status", "status explain")
"""`pivot status --json` and `pivot status --explain --json`, by name."""

# The surfaces each test reads in the normal test job, by the test's node name: of
# ``_PREDICTIONS`` and ``_STATUSES``, or for the missing tracked file, of ``_MISSING_PREDICTIONS``
_PARTS: dict[str, tuple[str, ...]] = {
    "test_each_prediction_refuses_before_any_stage_exactly_when_its_run_does[uncached]": (
        "repro dry run",
    ),
    "test_each_prediction_refuses_before_any_stage_exactly_when_its_run_does[restart-proof]": (
        "repro explain",
    ),
    "test_each_prediction_shows_a_mapped_stage_refused_exactly_when_its_run_refuses_it"
    + "[uncached]": ("repro dry run text",),
    "test_each_prediction_shows_a_mapped_stage_refused_exactly_when_its_run_refuses_it"
    + "[restart-proof]": ("status", "repro explain"),
    "test_each_prediction_refuses_a_missing_tracked_file_exactly_when_its_run_does[output]": (
        "repro --dry-run --json",
        "repro p/grow --explain",
        "run p/grow --dry-run --json",
        "repro --all --keep-going --dry-run --json",
    ),
    "test_each_prediction_refuses_a_missing_tracked_file_exactly_when_its_run_does[unread]": (
        "repro --explain",
        "repro p/grow --dry-run --json",
        "run p/grow --explain",
    ),
    "test_each_prediction_shows_a_mapped_stage_the_run_fails_for_any_refusal"
    + "[_without_plan_listing]": ("leave-out dry run",),
    "test_each_prediction_shows_a_mapped_stage_the_run_fails_for_any_refusal"
    + "[_with_one_key_twice]": ("status", "repro dry run text"),
    "test_each_prediction_refuses_a_request_over_its_capacity_exactly_when_its_run_does": (
        "status explain",
        "repro dry run text",
    ),
    "test_each_prediction_refuses_a_request_over_its_capacity_before_reading_params_yaml": (
        "run dry run",
    ),
    "test_a_mapped_stage_value_its_class_rejects_is_each_instances_decision[current-instance]": (
        "repro explain",
    ),
    "test_a_mapped_stage_value_its_class_rejects_is_each_instances_decision[current-template]": (
        "repro dry run",
    ),
    "test_a_mapped_stage_value_its_class_rejects_is_each_instances_decision"
    + "[not-current-instance]": ("status", "repro dry run text"),
    "test_a_mapped_stage_value_its_class_rejects_is_each_instances_decision"
    + "[not-current-template]": ("leave-out dry run",),
    "test_a_structural_error_on_an_instance_key_still_refuses_every_surface": ("repro dry run",),
    "test_a_run_of_one_stage_and_its_predictions_refuse_another_stages_missing_input": (
        "run explain",
        "repro dry run",
    ),
}

# The full grid: each test that holds predictions to their runs, on every surface of its own
_FULL = list(_PARTS)

# The cases of the range PIVOT_DIFFERENTIAL_SEEDS names, which read every surface of their test
_SEEDED = helpers.seeded_cases(_FULL, [])


def _surfaces(request: pytest.FixtureRequest, every: tuple[str, ...]) -> tuple[str, ...]:
    """The surfaces of ``every`` the test of ``request`` reads: each one where the range
    ``PIVOT_DIFFERENTIAL_SEEDS`` names takes its case, else its part (``_PARTS``)."""
    case = request.node.name
    return every if case in _SEEDED else _PARTS[case]


def _taken[V](named: dict[str, V], names: Collection[str]) -> dict[str, V]:
    """The entries of ``named`` whose names ``names`` holds."""
    return {name: value for name, value in named.items() if name in names}


def _runs_of(predictions: Collection[str]) -> set[str]:
    """`pivot repro`, the run each test holds its refusal to, and the run each of
    ``predictions`` predicts (``_OWN_RUN``)."""
    return {"repro", *(_OWN_RUN[name] for name in predictions)}


def _as_an_older_pivot_wrote_it(lock_path: pathlib.Path) -> None:
    """Rewrite a lock as an older pivot writes it: its records at the top level, schema 2."""
    document = yaml.safe_load(lock_path.read_text())
    document.update(document.pop("records", {}))
    document["schema_version"] = 2
    lock_path.write_text(yaml.safe_dump(document, sort_keys=False))


def _ran_once(
    tmp_path: pathlib.Path, *, moved: bool, code: str
) -> tuple[pathlib.Path, pathlib.Path]:
    root, home = helpers.git_project(tmp_path)
    (root / "pipeline.py").write_text(code)
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "in.txt").write_text("a")
    helpers.ok(helpers.run_pivot(root, home, "repro"))
    if moved:
        helpers.ok(helpers.run_pivot(root, home, "config", "set", "core.state_dir", ".state"))
    return root, home


@pytest.fixture(scope="module")
def projects(tmp_path_factory: pytest.TempPathFactory) -> helpers.SharedProjects:
    return helpers.SharedProjects(tmp_path_factory, "incremental-checks-projects")


def _project(
    projects: helpers.SharedProjects,
    tmp_path: pathlib.Path,
    *,
    moved: bool = False,
    code: str = _PIPELINE,
) -> tuple[pathlib.Path, pathlib.Path]:
    """`code` run once under `.pivot`, which writes each incremental stage's restart proof
    beside its lock; with `moved`, `core.state_dir` then names `.state`, so the stages' current
    locks are those `.pivot` keeps, the project's other state directory. Built once a session
    and copied into `tmp_path`."""
    key = hashlib.sha256(code.encode()).hexdigest()[:16] + ("-moved" if moved else "")
    return projects.git_project(key, functools.partial(_ran_once, moved=moved, code=code), tmp_path)


def _guarded(root: pathlib.Path, stage: str, guard: str) -> None:
    """Make the run refuse `stage`, an incremental stage that ran: with `uncached`, its lock
    and restart proof are gone, so its output is on disk and no lock records it; with
    `restart-proof`, an older pivot rewrote its lock, and this pivot's restart proof stands."""
    lock_path = root / ".pivot" / "stages" / f"{stage}.lock"
    if guard == "uncached":
        lock_path.unlink()
        lock.restart_proof_path(root / ".pivot" / "stages", stage).unlink()
    else:
        _as_an_older_pivot_wrote_it(lock_path)


def _refusals(root: pathlib.Path, *, force: bool) -> tuple[dict[str, str], dict[str, str]]:
    """Each stage `skip.decide` refuses (through `api.stage_decisions`) and each the up-front
    refusal refuses, with the reason each gives."""
    with api.project_scope(root):
        pipeline = discovery.discover_pipeline(project_root=root)
        assert pipeline is not None
        decided = {
            row["stage"]: row["reason"].removeprefix("Refused: ")
            for row in api.stage_decisions(pipeline, force=force)
            if row["outcome"] == "cannot_run" and row["reason"].startswith("Refused: ")
        }
        stages = {name: pipeline.get_stage(name) for name in ("p/grow", "p/copy")}
        refusal = incremental_checks.incremental_refusal(
            list(stages),
            stages,
            allow_uncached_incremental=True,
            force=force,
            foresee=None,
        )
    refused = dict[str, str]()
    if refusal is not None:
        for line in str(refusal).splitlines():
            if line.startswith("  - "):
                stage, _, reason = line.removeprefix("  - ").partition(": ")
                refused[stage] = reason
    return decided, refused


@pytest.mark.parametrize(
    ("stage", "proof", "force", "moved", "lock_kept", "refused"),
    [
        pytest.param("p/grow", True, False, False, True, True, id="proof-primary"),
        pytest.param("p/grow", True, False, True, True, True, id="proof-other-state-dir"),
        pytest.param("p/grow", True, True, False, True, False, id="proof-forced-primary"),
        pytest.param("p/grow", True, True, True, True, False, id="proof-forced-other-state-dir"),
        pytest.param("p/grow", False, False, False, True, False, id="no-proof"),
        pytest.param("p/grow", False, True, True, True, False, id="no-proof-forced-moved"),
        pytest.param("p/grow", False, False, False, False, False, id="absent-lock"),
        pytest.param("p/grow", False, True, False, False, False, id="absent-lock-forced"),
        pytest.param("p/copy", True, False, False, True, False, id="no-incremental-output"),
        pytest.param("p/copy", True, True, True, True, False, id="no-incremental-output-forced"),
    ],
)
def test_the_up_front_refusal_and_decide_refuse_the_same_stages_with_one_reason(
    tmp_path: pathlib.Path,
    projects: helpers.SharedProjects,
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
    proof: bool,
    force: bool,
    moved: bool,
    lock_kept: bool,
    refused: bool,
) -> None:
    """One row of the rule's table per case: an older pivot rewrote `stage`'s current lock (in
    `.pivot`, the primary state directory or, after the move, the other one); a restart proof
    stands beside it or not; the lock is kept or removed; the stage keeps an incremental output
    (`p/grow`) or none (`p/copy`, whose proof is a stray file); and the run is forced or not.
    `skip.decide` and the up-front refusal refuse exactly the stages the rule refuses, each with
    the one reason that names the lock and the proof beside it."""
    root, _ = _project(projects, tmp_path, moved=moved)
    stages_dir = root / ".pivot" / "stages"
    lock_path = stages_dir / f"{stage}.lock"
    proof_path = lock.restart_proof_path(stages_dir, stage)
    _as_an_older_pivot_wrote_it(lock_path)
    if proof:
        proof_path.parent.mkdir(parents=True, exist_ok=True)
        proof_path.touch()
    else:
        proof_path.unlink(missing_ok=True)
    if not lock_kept:
        lock_path.unlink()
    monkeypatch.chdir(root)

    decided, refused_up_front = _refusals(root, force=force)

    shown = pathlib.Path(".pivot", "stages")
    expected = (
        {
            stage: lock.restarted_reason(
                lock.StageLock(stage, shown), [lock.restart_proof_path(shown, stage)]
            )
        }
        if refused
        else {}
    )
    assert {"decide": decided, "up front": refused_up_front} == {
        "decide": expected,
        "up front": expected,
    }


def _ran(
    root: pathlib.Path, home: pathlib.Path, scratch: pathlib.Path, *args: str
) -> subprocess.CompletedProcess[str]:
    """The run of `args` on a copy of the project at `scratch`, so each run starts from the same
    project as every prediction; its output names the project's paths, as a run of the project
    itself would."""
    shutil.copytree(root, scratch, symlinks=True)
    proc = helpers.run_pivot(scratch, home, *args)
    proc.stdout = proc.stdout.replace(str(scratch), str(root))
    proc.stderr = proc.stderr.replace(str(scratch), str(root))
    return proc


def _decided(
    root: pathlib.Path, home: pathlib.Path, stage: str, *, status: bool
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """`stage`'s row of `api.stage_decisions`, made from the project root as each command is,
    and with ``status``, each row of `pivot status --json`, by stage, which names that outcome
    too (none without)."""
    shown = dict[str, dict[str, Any]]()
    if status:
        proc = helpers.run_pivot(root, home, "status", "--json")
        helpers.ok(proc)
        shown = {row["name"]: row for row in json.loads(proc.stdout)["stages"]}
    with contextlib.chdir(root), api.project_scope(root):
        pipeline = discovery.discover_pipeline(project_root=root)
        assert pipeline is not None
        decided = {row["stage"]: row for row in api.stage_decisions(pipeline)}
    assert not status or shown[stage].get("outcome") == decided[stage]["outcome"], (
        shown,
        decided,
    )
    return dict(decided[stage]), shown


def _listed(proc: subprocess.CompletedProcess[str]) -> list[str]:
    """The lines of the refusal that name a stage: `- <stage>: <file or reason>`."""
    return [
        line.strip()
        for line in (proc.stdout + proc.stderr).splitlines()
        if line.strip().startswith("- p/")
    ]


def _completed(proc: subprocess.CompletedProcess[str]) -> dict[str, dict[str, Any]]:
    return {
        event["stage"]: event
        for event in helpers.jsonl_events(proc.stdout)
        if event["type"] == "stage_complete"
    }


def _started(proc: subprocess.CompletedProcess[str]) -> list[str]:
    return [
        event["stage"]
        for event in helpers.jsonl_events(proc.stdout)
        if event["type"] == "stage_start"
    ]


@pytest.mark.parametrize("guard", ["uncached", "restart-proof"])
def test_each_prediction_refuses_before_any_stage_exactly_when_its_run_does(
    tmp_path: pathlib.Path,
    projects: helpers.SharedProjects,
    request: pytest.FixtureRequest,
    guard: str,
) -> None:
    """`p/grow` is guarded (`_guarded`). Without the guard's flag, `pivot repro` and `pivot run`
    refuse before any stage starts, and so does each prediction of them the test reads, naming
    the same stage and file or reason and the flag, while `pivot status` and `stage_decisions`
    give `decide`'s outcome. With the flag, each of those predictions shows `p/grow` would run,
    and each run runs it."""
    root, home = _project(projects, tmp_path)
    _guarded(root, "p/grow", guard)
    flag = _FLAGS[guard]
    surfaces = _surfaces(request, (*_PREDICTIONS, "status"))
    predictions = _taken(
        {
            **_REPRO_PREDICTIONS,
            "run dry run": ("run", "p/grow", "--dry-run", "--json"),
            "run explain": ("run", "p/grow", "--explain"),
        },
        surfaces,
    )
    runs = _taken(
        {"repro": ("repro", "--json"), "run": ("run", "p/grow", "--json")}, _runs_of(predictions)
    )

    decided, _ = _decided(root, home, "p/grow", status="status" in surfaces)
    refused = {name: helpers.run_pivot(root, home, *args) for name, args in predictions.items()}
    refused |= {
        name: _ran(root, home, tmp_path / f"refused-{index}", *args)
        for index, (name, args) in enumerate(runs.items())
    }
    allowed = {
        name: helpers.run_pivot(root, home, *args, flag) for name, args in predictions.items()
    }
    allowed |= {
        name: _ran(root, home, tmp_path / f"allowed-{index}", *args, flag)
        for index, (name, args) in enumerate(runs.items())
    }

    assert decided["outcome"] == ("run" if guard == "uncached" else "cannot_run")
    listed = _listed(refused["repro"])
    assert listed and all(line.startswith("- p/grow: ") for line in listed), listed
    assert {name: _listed(proc) for name, proc in refused.items()} == dict.fromkeys(refused, listed)
    for name, proc in refused.items():
        output = proc.stdout + proc.stderr
        assert proc.returncode == 1, (name, output)
        assert flag in output, (name, output)
        assert "would run" not in output and "would skip" not in output, (name, output)
        if name in runs:
            assert _started(proc) == [], (name, output)
    for name, proc in allowed.items():
        output = proc.stdout + proc.stderr
        assert proc.returncode == 0, (name, output)
        if name in runs:
            assert _completed(proc)["p/grow"]["outcome"] == "run", (name, output)
        elif name in _JSON_PREDICTIONS:
            assert json.loads(proc.stdout)["stages"]["p/grow"]["outcome"] == "run", (name, output)


@pytest.mark.parametrize("guard", ["uncached", "restart-proof"])
def test_each_prediction_shows_a_mapped_stage_refused_exactly_when_its_run_refuses_it(
    tmp_path: pathlib.Path,
    projects: helpers.SharedProjects,
    request: pytest.FixtureRequest,
    guard: str,
) -> None:
    """`p/plan` is current and `p/cut@a` is guarded (`_guarded`). Without the guard's flag,
    `pivot repro` fails `p/cut` when it expands, with a reason that names `p/cut@a` and its file
    or, for a restart proof, the reason `decide` gives it, and starts none of its instances.
    Each prediction the test reads shows `p/cut` failing with that reason and shows no instance,
    and so do `pivot status`, where it reads it, and `stage_decisions`: the expansion's checks
    are a step of the mapped stage, not of the run's start. With the flag, the run runs
    `p/cut@a`, and each of those predictions shows that: `p/cut@a` would run, or, under
    `--force`, which runs `p/plan` again first, `p/cut` waits for it."""
    root, home = _project(projects, tmp_path, code=_MAPPED_PIPELINE)
    _guarded(root, "p/cut@a", guard)
    flag = _FLAGS[guard]
    surfaces = _surfaces(request, (*_REPRO_PREDICTIONS, "status"))
    predictions = _taken(_REPRO_PREDICTIONS, surfaces)

    decided, shown = _decided(root, home, "p/cut", status="status" in surfaces)
    refused = {name: helpers.run_pivot(root, home, *args) for name, args in predictions.items()}
    ran = _ran(root, home, tmp_path / "refused", "repro", "--json")
    allowed = {
        name: helpers.run_pivot(root, home, *args, flag) for name, args in predictions.items()
    }
    ran_allowed = _ran(root, home, tmp_path / "allowed", "repro", "--json", flag)

    assert ran.returncode == 1, ran.stdout + ran.stderr
    reason = _completed(ran)["p/cut"]["reason"]
    assert reason.startswith("cannot expand over the files of 'p/plan': "), reason
    assert "p/cut@a: " in reason and flag in reason, reason
    assert (decided["outcome"], decided["reason"], decided["run_key"], decided["waits_on"]) == (
        "cannot_run",
        reason,
        None,
        [],
    ), decided
    if "status" in surfaces:
        assert [name for name in shown if name.startswith("p/cut@")] == [], shown
        assert shown["p/cut"] == {
            "name": "p/cut",
            "status": "not_expanded",
            "reason": reason,
            "upstream_stale": [],
            "outcome": "cannot_run",
            "run_key": None,
        }, shown
    assert [stage for stage in _started(ran) if stage.startswith("p/cut")] == []
    for name, proc in refused.items():
        output = proc.stdout + proc.stderr
        helpers.ok(proc)
        if name in _JSON_PREDICTIONS:
            stages = json.loads(proc.stdout)["stages"]
            assert [stage for stage in stages if stage.startswith("p/cut@")] == [], (name, output)
            assert stages["p/cut"] == helpers.refused_row(reason), (name, output)
        else:
            shown = [line.strip() for line in proc.stdout.splitlines()]
            assert not any(line.startswith(("p/cut@", "Stage: p/cut@")) for line in shown), (
                name,
                output,
            )
            assert reason.splitlines()[0] in output, (name, output)
            assert ("would fail" if name == "repro dry run text" else "WILL FAIL") in output, (
                name,
                output,
            )
    assert _completed(ran_allowed)["p/cut@a"]["outcome"] == "run"
    shown_allowed = {"p/cut@a": "run"} if guard == "uncached" else {"p/cut": "waits"}
    for name, proc in allowed.items():
        helpers.ok(proc)
        if name in _JSON_PREDICTIONS:
            stages = json.loads(proc.stdout)["stages"]
            assert {
                stage: stages[stage].get("outcome") for stage in shown_allowed if stage in stages
            } == shown_allowed, (name, proc.stdout)


def _named(proc: subprocess.CompletedProcess[str], name: str) -> list[str]:
    """The lines of ``proc``'s stderr that name ``name``."""
    return [line.strip() for line in proc.stderr.splitlines() if name in line]


# The predictions of each run a missing tracked file refuses or not, by their arguments
_MISSING_PREDICTIONS = (
    "repro --dry-run --json",
    "repro --explain",
    "repro p/grow --dry-run --json",
    "repro p/grow --explain",
    "run p/grow --dry-run --json",
    "run p/grow --explain",
    "repro --all --keep-going --dry-run --json",
)


@pytest.mark.parametrize("missing", ["output", "unread"])
def test_each_prediction_refuses_a_missing_tracked_file_exactly_when_its_run_does(
    tmp_path: pathlib.Path,
    projects: helpers.SharedProjects,
    request: pytest.FixtureRequest,
    missing: str,
) -> None:
    """A tracked file is missing: in `output`, at `p/copy`'s output path, which every run refuses
    before any stage (a run given targets, or in leave-out mode, as it holds a loaded stage's
    output; any other run as it is missing); in `unread`, beside every stage, which only a run
    with no target outside leave-out mode refuses. Each prediction the test reads of each run
    (of ``_MISSING_PREDICTIONS``) refuses exactly when its run does, with the lines that name the
    file, and with `--allow-missing`, which only a prediction takes, refuses nothing."""
    root, home = _project(projects, tmp_path)
    if missing == "output":
        path = root / "data" / "p" / "copy.txt"
        path.unlink()
    else:
        path = root / "data" / "raw" / "extra.txt"
    helpers.track_without_data(path)
    every_run_refuses = missing == "output"
    groups = [
        ([("repro", "--dry-run", "--json"), ("repro", "--explain")], ("repro", "--json"), True),
        (
            [("repro", "p/grow", "--dry-run", "--json"), ("repro", "p/grow", "--explain")],
            ("repro", "p/grow", "--json"),
            every_run_refuses,
        ),
        (
            [("run", "p/grow", "--dry-run", "--json"), ("run", "p/grow", "--explain")],
            ("run", "p/grow", "--json"),
            every_run_refuses,
        ),
        (
            [("repro", "--all", "--keep-going", "--dry-run", "--json")],
            ("repro", "--all", "--keep-going", "--json"),
            every_run_refuses,
        ),
    ]
    named = [" ".join(args) for predictions, _, _ in groups for args in predictions]
    assert named == list(_MISSING_PREDICTIONS), named
    surfaces = _surfaces(request, _MISSING_PREDICTIONS)

    for index, (predictions, run, refuses) in enumerate(groups):
        ran = _ran(root, home, tmp_path / f"run-{index}", *run)
        assert ran.returncode == (1 if refuses else 0), (run, ran.stdout + ran.stderr)
        assert bool(_named(ran, path.name)) is refuses, (run, ran.stderr)
        if refuses:
            assert _started(ran) == [], (run, ran.stdout)
        for args in [args for args in predictions if " ".join(args) in surfaces]:
            predicted = helpers.run_pivot(root, home, *args)
            assert predicted.returncode == ran.returncode, (args, predicted.stderr)
            assert _named(predicted, path.name) == _named(ran, path.name), (args, predicted.stderr)
    allowed = helpers.run_pivot(root, home, "repro", "--dry-run", "--json", "--allow-missing")
    helpers.ok(allowed)


_MAPPED_PLAIN_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def plan() -> Annotated[dict[str, str], directory]:
    return {"a.txt": "a", "b.txt": "b"}


@stage
def cut(entry: str) -> str:
    return entry


with Pipeline("p") as pipeline:
    cut(pipeline.map(plan()))
"""


def _without_plan_listing(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> tuple[pathlib.Path, pathlib.Path]:
    """`_MAPPED_PLAIN_PIPELINE` run once, then `p/plan`'s committed listing and the cache's copy
    of it removed; its files and their cache objects stay."""
    root, home = _project(projects, tmp_path, code=_MAPPED_PLAIN_PIPELINE)
    committed = root / ".pivot" / "stages" / "p" / "plan=.listing"
    listing_bytes = committed.read_bytes()
    committed.unlink()
    cached = [
        entry
        for entry in (root / ".pivot" / "cache" / "files").rglob("*")
        if entry.is_file() and entry.read_bytes() == listing_bytes
    ]
    assert cached, "the cache holds the listing"
    for entry in cached:
        entry.chmod(0o644)
        entry.unlink()
    return root, home


def _one_key_twice(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    root, home = helpers.git_project(tmp_path)
    (root / "pipeline.py").write_text(
        _MAPPED_PLAIN_PIPELINE.replace('"b.txt": "b"', '"a.csv": "b"')
    )
    first = helpers.run_pivot(root, home, "repro")
    assert first.returncode == 1, first.stdout + first.stderr
    return root, home


def _with_one_key_twice(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> tuple[pathlib.Path, pathlib.Path]:
    """`_MAPPED_PLAIN_PIPELINE` whose `p/plan` writes `a.txt` and `a.csv`, two files of one key,
    run once: `p/plan` ran and is current, and the run failed `p/cut`."""
    return projects.git_project("one-key-twice", _one_key_twice, tmp_path)


@pytest.mark.parametrize("project", [_without_plan_listing, _with_one_key_twice])
def test_each_prediction_shows_a_mapped_stage_the_run_fails_for_any_refusal(
    tmp_path: pathlib.Path,
    projects: helpers.SharedProjects,
    request: pytest.FixtureRequest,
    project: Callable[[helpers.SharedProjects, pathlib.Path], tuple[pathlib.Path, pathlib.Path]],
) -> None:
    """`p/plan` is current, and the run fails `p/cut` when it expands, for a refusal no
    incremental output gives: its listing is gone from the workspace and the cache, or two of
    its files have one key. Each prediction the test reads shows `p/cut` as one the run fails,
    with the run's reason and no instance, and `stage_decisions`, and `pivot status` where the
    test reads it, name it `cannot_run`."""
    root, home = project(projects, tmp_path)
    surfaces = _surfaces(request, (*_REPRO_PREDICTIONS, "status"))

    predicted = {
        name: helpers.run_pivot(root, home, *args)
        for name, args in _taken(_REPRO_PREDICTIONS, surfaces).items()
    }
    decided, _ = _decided(root, home, "p/cut", status="status" in surfaces)
    ran = _ran(root, home, tmp_path / "run", "repro", "--json")

    assert ran.returncode == 1, ran.stdout + ran.stderr
    reason = _completed(ran)["p/cut"]["reason"]
    assert [stage for stage in _started(ran) if stage.startswith("p/cut")] == []
    assert (decided["outcome"], decided["reason"]) == ("cannot_run", reason), decided
    for name, proc in predicted.items():
        output = proc.stdout + proc.stderr
        helpers.ok(proc)
        if name in _JSON_PREDICTIONS:
            stages = json.loads(proc.stdout)["stages"]
            assert [stage for stage in stages if stage.startswith("p/cut@")] == [], (name, output)
            assert stages["p/cut"] == helpers.refused_row(reason), (name, output)
        else:
            assert reason.splitlines()[0] in output, (name, output)
            assert ("would fail" if name == "repro dry run text" else "WILL FAIL") in output, (
                name,
                output,
            )


def _committed_plan(runner: click.testing.CliRunner, root: pathlib.Path, code: str) -> None:
    """`code`, a pipeline whose `p/plan` writes the files a.txt and b.txt, with `p/plan`
    committed over them (`pivot commit`, which runs nothing)."""
    (root / "pipeline.py").write_text(code)
    listed = root / "data" / "p" / "plan"
    listed.mkdir(parents=True)
    for key in ("a", "b"):
        (listed / f"{key}.txt").write_text(key)
    committed = runner.invoke(cli.cli, ["commit", "p/plan"])
    assert committed.exit_code == 0, committed.output


def _stage_completed(stdout: str) -> dict[str, dict[str, Any]]:
    """The `stage_complete` event of each stage a `--json` run's ``stdout`` names, by stage."""
    return {
        event["stage"]: event
        for event in helpers.jsonl_events(stdout)
        if event["type"] == "stage_complete"
    }


def test_status_and_stage_decisions_fail_a_mapped_stage_over_a_missing_tracked_file_as_its_run(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """`p/plan` is current, and `data/p/cut@a.txt`, the output of `p/cut@a`, is a tracked file
    that is missing. `pivot repro p/cut`, a run given a target, keeps going with it at its
    start, as no loaded stage writes or reads it, then fails `p/cut` when it expands, as its
    instance would write over it. `pivot status p/cut` and `stage_decisions` of `p/cut`, whose
    plans find the missing file as that run's start does, name `p/cut` `cannot_run` with the
    run's reason, list no instance, and refuse nothing."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        _committed_plan(runner, root, _MAPPED_PLAIN_PIPELINE)
        helpers.track_without_data(root / "data" / "p" / "cut@a.txt")
        pipeline = discovery.discover_pipeline(project_root=root)
        assert pipeline is not None, "the project defines a pipeline"

        decided = {row["stage"]: row for row in api.stage_decisions(pipeline, ["p/cut"])}
        shown = runner.invoke(cli.cli, ["status", "p/cut", "--json"])
        ran = runner.invoke(cli.cli, ["repro", "p/cut", "--json"])

    assert ran.exit_code == 1, ran.output
    completed = _stage_completed(ran.stdout)
    failed = completed["p/cut"]
    reason = failed["reason"]
    assert (failed["status"], "outcome" in failed) == ("failed", False), failed
    assert reason.startswith("cannot expand over the files of 'p/plan': "), reason
    assert [stage for stage in completed if stage.startswith("p/cut@")] == [], completed
    assert list(decided) == ["p/plan", "p/cut"], decided
    cut = decided["p/cut"]
    assert (cut["outcome"], cut["reason"], cut["run_key"], cut["waits_on"]) == (
        "cannot_run",
        reason,
        None,
        [],
    ), cut
    assert shown.exit_code == 0, shown.output
    rows = {row["name"]: row for row in json.loads(shown.stdout)["stages"]}
    assert list(rows) == ["p/plan", "p/cut"], rows
    assert (rows["p/cut"]["status"], rows["p/cut"]["outcome"], rows["p/cut"]["reason"]) == (
        "not_expanded",
        "cannot_run",
        reason,
    ), rows


@pytest.mark.parametrize(
    ("code", "target", "passes"),
    [
        pytest.param(_PIPELINE, "p/copy", 0, id="no-mapped-stage"),
        pytest.param(_MAPPED_PLAIN_PIPELINE, "p/cut", 1, id="mapped-stage"),
    ],
)
def test_a_targeted_decision_makes_the_tracked_files_pass_only_for_a_mapped_stage(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: pytest_mock.MockerFixture,
    code: str,
    target: str,
    passes: int,
) -> None:
    """A tracked file is missing. `stage_decisions` of `target` predicts a run given a target,
    which keeps going with a missing tracked file: it makes the pass that finds the missing
    tracked files (`executor.core.verify_tracked_files`) only where the pipeline has a mapped
    stage, whose expansion fails on an instance output over one. With none, the pass would hash
    every tracked file of the project and change no decision."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        (root / "pipeline.py").write_text(code)
        (root / "data" / "raw").mkdir(parents=True)
        (root / "data" / "raw" / "in.txt").write_text("a")
        helpers.track_without_data(root / "data" / "raw" / "extra.txt")
        pipeline = discovery.discover_pipeline(project_root=root)
        assert pipeline is not None, "the project defines a pipeline"
        spied = mocker.spy(executor_core, "verify_tracked_files")

        api.stage_decisions(pipeline, [target])

    assert spied.call_count == passes


def _outcomes(root: pathlib.Path) -> dict[str, str]:
    """The outcome `api.stage_decisions` gives each stage of the project at `root`."""
    pipeline = discovery.discover_pipeline(project_root=root)
    assert pipeline is not None, "the project defines a pipeline"
    return {row["stage"]: row["outcome"] for row in api.stage_decisions(pipeline)}


def test_commit_records_the_instances_a_no_commit_run_wrote_whatever_their_outputs_hold(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """`pivot repro --no-commit` runs `p/plan` and both instances of `p/cut`, whose incremental
    outputs no lock records, which fails `p/cut` when a run without
    `--allow-uncached-incremental` expands it. `pivot commit`, which runs no stage and so
    deletes no output, takes none of the run's checks of an instance's outputs: it commits
    `p/plan`, then both instances, exits 0, and each stage then skips."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        (root / "pipeline.py").write_text(_MAPPED_PIPELINE)
        pending = runner.invoke(cli.cli, ["repro", "--no-commit"])
        assert pending.exit_code == 0, pending.output

        committed = runner.invoke(cli.cli, ["commit"])
        outcomes = _outcomes(root)

    assert (committed.exit_code, committed.stdout) == (
        0,
        "Committed 3 stage(s):\n  p/plan\n  p/cut@a\n  p/cut@b\n",
    ), committed.output
    assert outcomes == {"p/plan": "skip", "p/cut@a": "skip", "p/cut@b": "skip"}, outcomes


def _mapped_ran(root: pathlib.Path, home: pathlib.Path) -> None:
    """`_MAPPED_PIPELINE` at `root`, run once by the installed `pivot` with `home`."""
    (root / "pipeline.py").write_text(_MAPPED_PIPELINE)
    helpers.ok(helpers.run_pivot(root, home, "repro"))


def test_named_commit_of_an_instance_an_older_pivot_restarted_commits_it(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, projects: helpers.SharedProjects
) -> None:
    """`_MAPPED_PIPELINE` ran, then an older pivot rewrote `p/cut@a`'s lock with this pivot's
    restart proof beside it, which fails `p/cut` when a run without `--force` expands it, as
    `stage_decisions` shows. `pivot commit p/cut@a` names the instance, so it records the output
    on disk as a named commit of a plain stage does: it commits `p/cut@a` alone, exits 0, and
    writes a lock of this pivot's, so `p/cut` expands again and each instance skips."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        projects.isolated_project("mapped-ran", _mapped_ran, root)
        _guarded(root, "p/cut@a", "restart-proof")
        before = _outcomes(root)

        committed = runner.invoke(cli.cli, ["commit", "p/cut@a"])
        written = lock.StageLock("p/cut@a", root / ".pivot" / "stages").read(foresee=None)
        after = _outcomes(root)

    assert before == {"p/plan": "skip", "p/cut": "cannot_run"}, before
    assert (committed.exit_code, committed.stdout) == (0, "Committed 1 stage(s):\n  p/cut@a\n"), (
        committed.output
    )
    assert written is not None, "the commit wrote p/cut@a's lock"
    assert "older_format" not in written, written
    assert after == {"p/plan": "skip", "p/cut@a": "skip", "p/cut@b": "skip"}, after


def test_bare_commit_commits_the_stale_instances_beside_one_an_older_pivot_restarted(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, projects: helpers.SharedProjects
) -> None:
    """`_MAPPED_PIPELINE` ran, then an older pivot rewrote `p/cut@a`'s lock with this pivot's
    restart proof beside it, and `p/cut@b`'s lock and restart proof went, leaving its output on
    disk with no lock: each fails `p/cut` when a run expands it. A bare `pivot commit` expands
    `p/cut` without those checks, then commits each stale instance its decision does not refuse:
    it commits `p/cut@b`, fails `p/cut@a` alone, with the reason its decision refuses it with,
    exits 1, and leaves `p/cut@a`'s lock as the older pivot wrote it, so `p/cut` stays refused."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        projects.isolated_project("mapped-ran", _mapped_ran, root)
        _guarded(root, "p/cut@a", "restart-proof")
        _guarded(root, "p/cut@b", "uncached")
        stages = root / ".pivot" / "stages"
        restarted = (stages / "p" / "cut@a.lock").read_bytes()
        shown = pathlib.Path(".pivot", "stages")
        reason = lock.restarted_reason(
            lock.StageLock("p/cut@a", shown), [lock.restart_proof_path(shown, "p/cut@a")]
        )

        committed = runner.invoke(cli.cli, ["commit"])
        kept = (stages / "p" / "cut@a.lock").read_bytes()
        written = lock.StageLock("p/cut@b", stages).read(foresee=None)
        after = _outcomes(root)

    assert (committed.exit_code, committed.stdout) == (
        1,
        "Committed 1 stage(s):\n  p/cut@b\nFailed 1 stage(s):\n  p/cut@a\n",
    ), committed.output
    refusals = re.findall(r"Stage '([^']+)': (.*?) — skipping", " ".join(committed.output.split()))
    assert refusals == [("p/cut@a", f"Refused: {reason}")], committed.output
    assert kept == restarted
    assert written is not None, "the commit wrote p/cut@b's lock"
    assert "older_format" not in written, written
    assert after == {"p/plan": "skip", "p/cut": "cannot_run"}, after


def test_named_commit_of_a_mapped_stage_commits_each_instance_over_no_missing_tracked_file(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """`p/plan` is committed, `data/p/cut@b.txt` is on disk, and `data/p/cut@a.txt`, the
    output of `p/cut@a`, is a tracked file that is missing, which fails `p/cut` when a run given
    a target expands it, as its instance would write over it. `pivot commit p/cut` runs no stage,
    so it writes over no tracked file: it expands `p/cut`, commits `p/cut@b`, fails `p/cut@a`,
    whose output is missing, exits 1, and leaves the `.pvt` as it was."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        _committed_plan(runner, root, _MAPPED_PLAIN_PIPELINE)
        pvt = helpers.track_without_data(root / "data" / "p" / "cut@a.txt")
        tracked = pvt.read_bytes()
        (root / "data" / "p" / "cut@b.txt").write_text("b")

        committed = runner.invoke(cli.cli, ["commit", "p/cut"])
        locks = sorted(path.name for path in (root / ".pivot" / "stages" / "p").glob("cut@*"))
        kept = pvt.read_bytes()

    assert (committed.exit_code, committed.stdout) == (
        1,
        "Committed 1 stage(s):\n  p/cut@b\nFailed 1 stage(s):\n  p/cut@a\n",
    ), committed.output
    assert locks == ["cut@b.lock"], locks
    assert kept == tracked


_MAPPED_TREES = """\
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def plan() -> Annotated[dict[str, str], directory]:
    return {"a.txt": "a", "b.txt": "b"}


@stage
def tree(entry: str) -> Annotated[dict[str, str], directory]:
    return {"x.txt": entry}


with Pipeline("p") as pipeline:
    tree(pipeline.map(plan()))
"""
"""`p/tree` is mapped over `p/plan`'s files, and each instance writes a directory."""

_UNMAPPED_TREES = """\
from typing import Annotated

from pivot import Pipeline, directory, incremental, stage


@stage
def plan() -> Annotated[dict[str, str], directory]:
    return {"a.txt": "a", "b.txt": "b"}


@stage
def tree(files: dict[str, str]) -> str:
    return str(len(files))


@stage
def cut(entry: str, previous: str) -> Annotated[str, incremental]:
    return previous + entry


with Pipeline("p") as pipeline:
    planned = plan()
    tree(planned)
    cut(pipeline.map(planned), pipeline.previous())
"""
"""`_MAPPED_TREES` with `p/tree` registered again under the same name with no map, and `p/cut`
mapped over `p/plan`'s files, each instance keeping an incremental output."""


def test_an_incremental_output_the_start_removes_first_fails_no_mapped_stage(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """`p/tree` was mapped over `p/plan`'s files and is not now, so the run removes its old
    instance `p/tree@a`, the directory `data/p/tree@a` with it, before any stage.
    `data/p/cut@a.txt`, the incremental output of `p/cut@a`, is the user's link into that
    directory, which no lock records. When `p/cut` expands the link dangles, so the run finds
    no incremental output it would lose and runs `p/cut@a`. The dry run, `pivot status` and
    `stage_decisions` read that output as the walk's view holds it, the start's removal made,
    and decide `p/cut@a` as the run does."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        _committed_plan(runner, root, _MAPPED_TREES)
        for key in ("a", "b"):
            output = root / "data" / "p" / f"tree@{key}"
            output.mkdir()
            (output / "x.txt").write_text(key)
        committed = runner.invoke(cli.cli, ["commit", "p/tree"])
        assert committed.exit_code == 0, committed.output
        (root / "pipeline.py").write_text(_UNMAPPED_TREES)
        link = root / "data" / "p" / "cut@a.txt"
        link.symlink_to(pathlib.Path("tree@a", "x.txt"))
        pipeline = discovery.discover_pipeline(project_root=root)
        assert pipeline is not None, "the project defines a pipeline"

        dry = runner.invoke(cli.cli, ["repro", "--dry-run", "--json"])
        shown = runner.invoke(cli.cli, ["status", "--json"])
        decided = {row["stage"]: row for row in api.stage_decisions(pipeline)}
        ran = runner.invoke(cli.cli, ["repro", "--json"])
        removed = not (root / "data" / "p" / "tree@a").exists()

    event = _stage_completed(ran.stdout)["p/cut@a"]
    expected = ("run", event["run_key"])
    assert (event["outcome"], event["run_key"]) == expected, event
    assert removed, "the run removed p/tree@a"
    assert dry.exit_code == 0, dry.output
    planned = json.loads(dry.stdout)["stages"]
    assert (planned["p/cut@a"]["outcome"], planned["p/cut@a"]["run_key"]) == expected, planned
    assert shown.exit_code == 0, shown.output
    rows = {row["name"]: row for row in json.loads(shown.stdout)["stages"]}
    assert (rows["p/cut@a"]["outcome"], rows["p/cut@a"]["run_key"]) == expected, rows
    assert (decided["p/cut@a"]["outcome"], decided["p/cut@a"]["run_key"]) == expected, decided


_GPU_PIPELINE = _PIPELINE.replace("@stage\ndef copy", '@stage(resources={"gpu": 2})\ndef copy')
"""`_PIPELINE` whose `p/copy` requests two units of `gpu`, a resource of capacity 1 unless set."""


def test_each_prediction_refuses_a_request_over_its_capacity_exactly_when_its_run_does(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects, request: pytest.FixtureRequest
) -> None:
    """`p/copy` requests 2 units of `gpu`, whose capacity is 1. `pivot repro`, the leave-out run
    and `pivot run p/copy` refuse before any stage starts with an error naming the stage and the
    resource, and each prediction the test reads of each refuses with its run's error. `pivot
    status`, where the test reads it, and `stage_decisions`, which take none of a run's refusals
    before any stage, name `p/copy`'s outcome: the one the run gives it with `--resources gpu=2`,
    which `repro` and `run` take, and with which none of those predictions refuses."""
    root, home = _project(projects, tmp_path)
    (root / "pipeline.py").write_text(_GPU_PIPELINE)
    surfaces = _surfaces(request, (*_PREDICTIONS, *_STATUSES))
    predictions = _taken(
        {
            **_REPRO_PREDICTIONS,
            "run dry run": ("run", "p/copy", "--dry-run", "--json"),
            "run explain": ("run", "p/copy", "--explain"),
        },
        surfaces,
    )
    runs = {
        "repro": ("repro", "--json"),
        "leave-out run": ("repro", "--all", "--keep-going", "--json"),
        "run": ("run", "p/copy", "--json"),
    }
    statuses = _taken(
        {"status": ("status", "--json"), "status explain": ("status", "--explain", "--json")},
        surfaces,
    )

    refused = {name: helpers.run_pivot(root, home, *args) for name, args in predictions.items()}
    refused |= {
        name: _ran(root, home, tmp_path / f"refused-{index}", *args)
        for index, (name, args) in enumerate(runs.items())
    }
    shown = {name: helpers.run_pivot(root, home, *args) for name, args in statuses.items()}
    with contextlib.chdir(root), api.project_scope(root):
        pipeline = discovery.discover_pipeline(project_root=root)
        assert pipeline is not None
        decided = {row["stage"]: row["outcome"] for row in api.stage_decisions(pipeline)}
    allowed = {
        name: helpers.run_pivot(root, home, *args, "--resources", "gpu=2")
        for name, args in predictions.items()
    }
    allowed |= {
        name: _ran(root, home, tmp_path / f"allowed-{index}", *args, "--resources", "gpu=2")
        for index, (name, args) in enumerate(_taken(runs, _runs_of(predictions)).items())
    }

    errors = {name: keep_going_agreement._error(proc.stderr, ()) for name, proc in refused.items()}
    for name, proc in refused.items():
        output = proc.stdout + proc.stderr
        assert proc.returncode == 1, (name, output)
        assert "would run" not in output and "would skip" not in output, (name, output)
        if name in runs:
            assert _started(proc) == [], (name, output)
            assert "'p/copy'" in errors[name] and "'gpu'" in errors[name], (name, output)
        else:
            assert errors[name] == errors[_OWN_RUN[name]], (name, output)
    ran = _completed(allowed["repro"])["p/copy"]["outcome"]
    if "run" in allowed:
        assert _completed(allowed["run"])["p/copy"]["outcome"] == ran
    assert decided["p/copy"] == ran, decided
    for name, proc in shown.items():
        assert proc.returncode == 0, (name, proc.stdout + proc.stderr)
        rows = {row["name"]: row.get("outcome") for row in json.loads(proc.stdout)["stages"]}
        assert rows["p/copy"] == ran, (name, rows)
    for name, proc in allowed.items():
        output = proc.stdout + proc.stderr
        assert proc.returncode == 0, (name, output)
        if name in _JSON_PREDICTIONS:
            assert json.loads(proc.stdout)["stages"]["p/copy"]["outcome"] == ran, (name, output)


def test_each_prediction_refuses_a_request_over_its_capacity_before_reading_params_yaml(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects, request: pytest.FixtureRequest
) -> None:
    """`p/plan`, whose files `p/cut` is mapped over, requests 2 units of `gpu`, whose capacity
    is 1, and params.yaml names no stage of the pipeline. Each run refuses the request before
    it loads params.yaml, naming the stage and the resource, and starts no stage; each
    prediction the test reads refuses with the error of the run it predicts, though deciding
    whether `p/plan` is current to expand `p/cut` reads params.yaml."""
    root, home = _project(projects, tmp_path, code=_MAPPED_PLAIN_PIPELINE)
    (root / "pipeline.py").write_text(
        _MAPPED_PLAIN_PIPELINE.replace("@stage\ndef plan", '@stage(resources={"gpu": 2})\ndef plan')
    )
    (root / "params.yaml").write_text("p/nosuchstage:\n  suffix: x\n")
    predictions = _taken(
        {
            **_REPRO_PREDICTIONS,
            "run dry run": ("run", "p/plan", "--dry-run", "--json"),
            "run explain": ("run", "p/plan", "--explain"),
        },
        _surfaces(request, _PREDICTIONS),
    )
    runs = {
        "repro": ("repro", "--json"),
        "leave-out run": ("repro", "--all", "--keep-going", "--json"),
        "run": ("run", "p/plan", "--json"),
    }

    refused = {name: helpers.run_pivot(root, home, *args) for name, args in predictions.items()}
    refused |= {
        name: _ran(root, home, tmp_path / f"run-{index}", *args)
        for index, (name, args) in enumerate(runs.items())
    }

    errors = {name: keep_going_agreement._error(proc.stderr, ()) for name, proc in refused.items()}
    for name, proc in refused.items():
        output = proc.stdout + proc.stderr
        assert proc.returncode == 1, (name, output)
        if name in runs:
            assert _started(proc) == [], (name, output)
            assert "'p/plan'" in errors[name] and "'gpu'" in errors[name], (name, output)
        else:
            assert errors[name] == errors[_OWN_RUN[name]], (name, output)


_MAPPED_PARAMS_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, StageParams, directory, stage


class CutParams(StageParams):
    suffix: str = ""


@stage
def plan(raw: str) -> Annotated[dict[str, str], directory]:
    return {"a.txt": raw, "b.txt": raw}


@stage
def cut(entry: str, params: CutParams) -> str:
    return entry + params.suffix


with Pipeline("p") as pipeline:
    cut(pipeline.map(plan(pipeline.input("in.txt"))), params=CutParams())
"""
"""`p/cut` is mapped over `p/plan`'s files, which read `in.txt`; its params class takes a str."""


def _decisions(
    root: pathlib.Path, home: pathlib.Path, *, status: bool
) -> dict[str, tuple[Any, ...]]:
    """Each row of `api.stage_decisions` as (outcome, run key, waits_on), and with ``status``,
    the outcome `pivot status --json` names for the same stage, asserted equal."""
    shown = dict[str, Any]()
    if status:
        proc = helpers.run_pivot(root, home, "status", "--json")
        helpers.ok(proc)
        shown = {row["name"]: row.get("outcome") for row in json.loads(proc.stdout)["stages"]}
    with contextlib.chdir(root), api.project_scope(root):
        pipeline = discovery.discover_pipeline(project_root=root)
        assert pipeline is not None
        rows = api.stage_decisions(pipeline)
    decided = {row["stage"]: (row["outcome"], row["run_key"], row["waits_on"]) for row in rows}
    assert not status or {name: shown[name] for name in decided} == {
        name: outcome for name, (outcome, _, _) in decided.items()
    }, (shown, decided)
    reasons = {row["stage"]: row["reason"] for row in rows}
    for name, (outcome, _, _) in decided.items():
        if outcome == "cannot_run":
            assert reasons[name].startswith("Invalid params.yaml:"), reasons[name]
    return decided


def _decided_once_run(
    root: pathlib.Path,
    home: pathlib.Path,
    scratch: pathlib.Path,
    producers: list[str],
    *,
    status: bool,
) -> dict[str, tuple[Any, ...]]:
    """`_decisions` of a copy of the project at `root`, made at `scratch`, once `pivot repro` of
    `producers` has run there."""
    shutil.copytree(root, scratch, symlinks=True)
    helpers.ok(helpers.run_pivot(scratch, home, "repro", *producers))
    return _decisions(scratch, home, status=status)


@pytest.mark.parametrize("key", ["p/cut@a", "p/cut"], ids=["instance", "template"])
@pytest.mark.parametrize("producer", ["current", "not-current"])
def test_a_mapped_stage_value_its_class_rejects_is_each_instances_decision(
    tmp_path: pathlib.Path,
    projects: helpers.SharedProjects,
    request: pytest.FixtureRequest,
    key: str,
    producer: str,
) -> None:
    """params.yaml gives `key` (one instance, or the mapped stage, whose base key each instance
    reads) a value the params class rejects. No surface refuses the pipeline: with `p/plan`
    current, each prediction the test reads and the run name each instance that reads the value
    `cannot_run` with no run key, and the other `skip`; with `p/plan` not current, each of those
    predictions gives `p/cut` `waits`, naming `p/plan` in its reason, and lists no instance, and
    the run (`--keep-going`) runs `p/plan`, then decides each instance as `stage_decisions`
    does once `p/plan` has run. `pivot status`, where the test reads it, names each outcome
    `stage_decisions` names."""
    root, home = _project(projects, tmp_path, code=_MAPPED_PARAMS_PIPELINE)
    (root / "params.yaml").write_text(f"{key}:\n  suffix: {{}}\n")
    if producer == "not-current":
        (root / "data" / "raw" / "in.txt").write_text("b")
    refused = {"p/cut@a"} if key == "p/cut@a" else {"p/cut@a", "p/cut@b"}
    surfaces = _surfaces(request, (*_REPRO_PREDICTIONS, "status"))
    status = "status" in surfaces

    decided = _decisions(root, home, status=status)
    predicted = {
        name: helpers.run_pivot(root, home, *args)
        for name, args in _taken(_REPRO_PREDICTIONS, surfaces).items()
    }
    # A fail-fast run cancels an instance it has not yet decided once another fails
    ran = _ran(root, home, tmp_path / "run", "repro", "--keep-going", "--json")

    if producer == "current":
        expected = {
            name: ("cannot_run", None, []) if name in refused else ("skip",)
            for name in ("p/cut@a", "p/cut@b")
        }
        assert decided["p/plan"][0] == "skip"
    else:
        expected = {"p/cut": ("waits", None, ["p/plan"])}
        assert decided["p/plan"][0] == "run"
    assert {
        name: seen if seen[0] != "skip" else seen[:1]
        for name, seen in decided.items()
        if name.startswith("p/cut")
    } == expected
    for name, proc in predicted.items():
        output = proc.stdout + proc.stderr
        helpers.ok(proc)
        if name in _JSON_PREDICTIONS:
            rows = {
                stage: row
                for stage, row in json.loads(proc.stdout)["stages"].items()
                if stage.startswith("p/cut")
            }
            assert {
                stage: (row["outcome"], row["run_key"], agreement._waits(row["reason"]))
                for stage, row in rows.items()
            } == {stage: decided[stage] for stage in decided if stage.startswith("p/cut")}, (
                name,
                output,
            )
            # `waits_on` is optional on a dry run's row (docs/cli/index.md): a row that carries
            # it names what stage_decisions names, as its reason does
            assert {stage: row["waits_on"] for stage, row in rows.items() if "waits_on" in row} == {
                stage: decided[stage][2] for stage, row in rows.items() if "waits_on" in row
            }, (
                name,
                output,
            )
        elif producer == "current":
            assert "Invalid params.yaml:" in output, (name, output)
    assert ran.returncode == 1, ran.stdout + ran.stderr
    completed = {
        stage: (event["outcome"], event["run_key"]) for stage, event in _completed(ran).items()
    }
    assert {stage: completed[stage] for stage in refused} == dict.fromkeys(
        refused, ("cannot_run", None)
    )
    settled = {stage: seen[:2] for stage, seen in decided.items() if seen[0] != "waits"}
    assert {stage: completed[stage] for stage in settled} == settled
    waiting = {stage: seen[2] for stage, seen in decided.items() if seen[0] == "waits"}
    for index, (stage, producers) in enumerate(waiting.items()):
        after = _decided_once_run(
            root, home, tmp_path / f"producers-ran-{index}", producers, status=status
        )
        instances = {name: seen[:2] for name, seen in after.items() if name.startswith(f"{stage}@")}
        assert instances, after
        assert {
            name: seen for name, seen in completed.items() if name.startswith(f"{stage}@")
        } == instances, (completed, after)


def test_a_structural_error_on_an_instance_key_still_refuses_every_surface(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects, request: pytest.FixtureRequest
) -> None:
    """params.yaml gives one instance key a field its params class does not have: the run and
    the leave-out run refuse the whole pipeline with an error naming the key and the field, and
    start no stage; each prediction the test reads refuses it with the error of the run it
    predicts, and `pivot status`, where it reads it, and `stage_decisions` with the run's."""
    root, home = _project(projects, tmp_path, code=_MAPPED_PARAMS_PIPELINE)
    (root / "params.yaml").write_text("p/cut@a:\n  sufix: x\n")
    runs = {
        "repro": ("repro", "--json"),
        "leave-out run": ("repro", "--all", "--keep-going", "--json"),
    }
    own_run = {**_OWN_RUN, "status": "repro"}
    surfaces = _surfaces(request, (*_REPRO_PREDICTIONS, "status"))
    predictions = _taken({**_REPRO_PREDICTIONS, "status": ("status", "--json")}, surfaces)

    commands = {
        **{name: helpers.run_pivot(root, home, *args) for name, args in predictions.items()},
        **{
            name: _ran(root, home, tmp_path / f"run-{index}", *args)
            for index, (name, args) in enumerate(runs.items())
        },
    }
    with contextlib.chdir(root), api.project_scope(root):
        pipeline = discovery.discover_pipeline(project_root=root)
        assert pipeline is not None
        with pytest.raises(exceptions.PipelineConfigError) as decided:
            api.stage_decisions(pipeline)

    errors = {name: keep_going_agreement._error(proc.stderr, ()) for name, proc in commands.items()}
    for name, proc in commands.items():
        output = proc.stdout + proc.stderr
        assert proc.returncode == 1, (name, output)
        if name in runs:
            assert _started(proc) == [], (name, output)
            assert "'p/cut@a'" in errors[name] and "'sufix'" in errors[name], (name, output)
        else:
            assert errors[name] == errors[own_run[name]], (name, output)
    assert " ".join(str(decided.value).split()) in " ".join(errors["repro"].split()), (
        str(decided.value),
        errors["repro"],
    )


_TWO_INPUTS_PIPELINE = """\
from pivot import Pipeline, stage


@stage
def produce(raw: str) -> str:
    return raw


@stage
def readin(raw: str) -> str:
    return raw


with Pipeline("c") as pipeline:
    produce(pipeline.input("in.txt"))
    readin(pipeline.input("other.txt"))
"""
"""Two stages, each over an input of its own."""


def _missing_lines(proc: subprocess.CompletedProcess[str]) -> list[str]:
    """The lines of ``proc``'s output that name a missing input."""
    return [
        line.strip()
        for line in (proc.stdout + proc.stderr).splitlines()
        if "depends on input" in line
    ]


def test_a_run_of_one_stage_and_its_predictions_refuse_another_stages_missing_input(
    tmp_path: pathlib.Path, request: pytest.FixtureRequest
) -> None:
    """`c/readin`'s input is gone. A run of `c/produce` alone checks every stage's inputs and
    refuses before any stage starts, naming `c/readin`'s input, and so does each prediction of
    that run the test reads; `stage_decisions` still decides each stage alone: `c/produce`
    `skip`, and `c/readin` `cannot_run` with no run key."""
    root, home = helpers.git_project(tmp_path)
    (root / "pipeline.py").write_text(_TWO_INPUTS_PIPELINE)
    raw = root / "data" / "raw"
    raw.mkdir(parents=True)
    (raw / "in.txt").write_text("a")
    (raw / "other.txt").write_text("b")
    helpers.ok(helpers.run_pivot(root, home, "repro"))
    (raw / "other.txt").unlink()
    predictions = _taken(
        {
            "run dry run": ("run", "c/produce", "--dry-run", "--json"),
            "run explain": ("run", "c/produce", "--explain"),
            "repro dry run": ("repro", "c/produce", "--dry-run", "--json"),
            "repro explain": ("repro", "c/produce", "--explain"),
        },
        _surfaces(request, ("run dry run", "run explain", "repro dry run", "repro explain")),
    )
    runs = {"run": ("run", "c/produce", "--json"), "repro": ("repro", "c/produce", "--json")}

    refused = {name: helpers.run_pivot(root, home, *args) for name, args in predictions.items()}
    refused |= {
        name: _ran(root, home, tmp_path / f"run-{index}", *args)
        for index, (name, args) in enumerate(runs.items())
    }
    with contextlib.chdir(root), api.project_scope(root):
        pipeline = discovery.discover_pipeline(project_root=root)
        assert pipeline is not None
        alone = api.stage_decisions(pipeline, ["c/produce"], single_stage=True)
        every = api.stage_decisions(pipeline)

    named = _missing_lines(refused["run"])
    assert len(named) == 1 and "'c/readin'" in named[0], named
    for name, proc in refused.items():
        output = proc.stdout + proc.stderr
        assert proc.returncode == 1, (name, output)
        assert _missing_lines(proc) == named, (name, output)
        assert "would run" not in output and "would skip" not in output, (name, output)
        if name in runs:
            assert _started(proc) == [], (name, output)
    assert [(row["stage"], row["outcome"]) for row in alone] == [("c/produce", "skip")]
    assert {row["stage"]: (row["outcome"], row["run_key"] is None) for row in every} == {
        "c/produce": ("skip", False),
        "c/readin": ("cannot_run", True),
    }


def test_incremental_checks_parts_cover_every_prediction() -> None:
    """Each part (``_PARTS``) names a test of this module and is a part of the surfaces of that
    test; between them the parts of the tests of the missing tracked file hold each of its
    predictions (``_MISSING_PREDICTIONS``), and those of the other tests each prediction of a run
    (``_PREDICTIONS``) and each of `pivot status` (``_STATUSES``). A set
    ``PIVOT_DIFFERENTIAL_SEEDS`` names cases of the full grid."""
    missing = test_each_prediction_refuses_a_missing_tracked_file_exactly_when_its_run_does
    held = {"missing": set[str](), "other": set[str]()}
    outside = helpers.seeded_range_outside(_FULL)

    for case, part in _PARTS.items():
        test = case.partition("[")[0]
        kind = "missing" if test == missing.__name__ else "other"
        every = _MISSING_PREDICTIONS if kind == "missing" else (*_PREDICTIONS, *_STATUSES)
        assert test.startswith("test_") and test in globals(), case
        assert part and set(part) <= set(every), case
        held[kind] |= set(part)
    assert held == {"missing": set(_MISSING_PREDICTIONS), "other": {*_PREDICTIONS, *_STATUSES}}
    assert outside is None, outside
