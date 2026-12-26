"""Each prediction decides a stage from what the run's restores and removals before it leave:
a code file an upstream restore writes, a tracked file the start restores into an old instance it
then removes, a tracked directory a code file names, a listing the old-instance scan stores.

The normal test job runs each test case on a part of the predictions of its runs (``_PARTS``,
each as ``family:kind``), each with the run it predicts: between them the parts hold every kind
of prediction of every family, and a regression row's part holds the prediction its defect was
first seen on (``_FIRST_SEEN``).
``PIVOT_DIFFERENTIAL_SEEDS=N`` runs cases 0 to N-1 of the full grid (``_FULL``, each case on every
prediction of its runs), and ``PIVOT_DIFFERENTIAL_SEEDS=A:B`` cases A to B-1; a range that is
empty or reaches past the grid fails ``test_restored_code_decision_parts_cover_every_prediction``.
"""

from __future__ import annotations

import functools
import json
import re
import shutil
import signal
import subprocess
import time
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import anyio
import pytest
import xxhash

from pivot import unix_socket
from pivot.storage import cache, lock
from tests import helpers
from tests.cli import map_removal_project
from tests.cli import test_checkout_missing_predictions as checkout
from tests.cli import test_foreseen_cache_stores as foreseen
from tests.cli import test_removal_read_view as removal
from tests.cli import test_shared_run_cache as shared
from tests.cli import test_skip_decision_agreement as agreement

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable, Collection, Mapping


_UPSTREAM = "data/p/u.txt"
_CONSUMER = "p/n"
_RESTORED = "seed\nu\n"
_EDITED = "edited by hand\n"
_INSTANCE = "data/demo/n/sub@x"
_INSIDE = f"{_INSTANCE}/meta.txt"
_OUTSIDE = "data/keep/meta.txt"
# Its path sorts before the instance's meta.txt, so the start restores it first
_SURVIVOR = "data/a/meta.txt"
_META_HASH = xxhash.xxh64(b"m\n").hexdigest()

_HEADER = """\
from pivot import Pipeline, no_fingerprint, stage


@stage
def u(raw: str) -> str:
    return raw + 'u\\n'


"""
_CONSUMER_CODE = """\
@stage
@no_fingerprint(code_deps=[DECLARED])
def n(raw: str) -> str:
    return raw.upper()


with Pipeline("p") as pipeline:
    n(u(pipeline.input("seed.txt")))
"""
_INPUT_READER = """\
@stage
def r(seen: pathlib.Path) -> dict[str, int]:
    return {"size": len(seen.read_bytes())}
"""
_CODE_READER = """\
@stage
@no_fingerprint(code_deps=[DECLARED])
def c(raw: str) -> str:
    return raw.upper()
"""


class _Prediction(NamedTuple):
    decisions: dict[str, agreement.Seen]
    reasons: dict[str, str]
    stderr: str
    removed: list[str] | None = None


class _Consumer(NamedTuple):
    stage: str
    declared: str
    definition: str
    call: str
    tracked: bool
    outcome: str
    reason: str | None


_REMOVED_INPUT = _Consumer(
    "demo/r",
    _INSIDE,
    _INPUT_READER,
    'r(pipeline.input("meta", path=DECLARED, t=pathlib.Path))',
    True,
    "cannot_run",
    "Missing deps: meta",
)
_REMOVED_CODE = _Consumer(
    "demo/c",
    _INSIDE,
    _CODE_READER,
    'c(pipeline.input("seed.txt"))',
    True,
    "cannot_run",
    f"Stage 'demo/c': fingerprinting failed: code file not found: {_INSIDE}",
)
_OUTSIDE_INPUT = _REMOVED_INPUT._replace(declared=_OUTSIDE, outcome="skip", reason=None)
_OUTSIDE_CODE = _REMOVED_CODE._replace(declared=_OUTSIDE, outcome="skip", reason=None)
_PLAIN_CODE = _OUTSIDE_CODE._replace(tracked=False)
_SURVIVING_INPUT = _REMOVED_INPUT._replace(declared=_SURVIVOR, outcome="skip", reason=None)

# The predictions of a run: its dry run and `--explain`; of `pivot repro` alone, also
# `stage_decisions`, the RPC's explain and `pivot status` with and without `--explain`
_COMMAND_KINDS = ("dry_run", "explain")
_ORDINARY_KINDS = (*_COMMAND_KINDS, "api", "rpc", "status", "status_explain")

# The runs the tests predict, by family
_ORDINARY_COMMANDS = {
    "repro": ("repro",),
    "keep_going": ("repro", "--keep-going"),
    "leave_out": ("repro", "--all", "--keep-going"),
}
_CHECKOUT_COMMANDS = {
    "repro": ("repro", "--checkout-missing"),
    "keep_going": ("repro", "--keep-going", "--checkout-missing"),
    "leave_out": ("repro", "--all", "--keep-going", "--checkout-missing"),
}


def _with_single(stage: str) -> dict[str, tuple[str, ...]]:
    """``_CHECKOUT_COMMANDS``, and `pivot run` of ``stage`` alone."""
    return {**_CHECKOUT_COMMANDS, "single": ("run", stage, "--checkout-missing")}


@pytest.fixture(scope="module")
def projects(tmp_path_factory: pytest.TempPathFactory) -> helpers.SharedProjects:
    return helpers.SharedProjects(tmp_path_factory, "restored-code-decision-projects")


def _helper_upstream_seed(declared: str, directory: pathlib.Path) -> None:
    root, _ = helpers.git_project(directory)
    raw = root / "data" / "raw"
    raw.mkdir(parents=True)
    (raw / "seed.txt").write_text("seed\n")
    (raw / "helper.txt").write_text("user helper\n")
    pipeline = root / "pipeline.py"
    pipeline.write_text(
        _HEADER + 'with Pipeline("p") as pipeline:\n    u(pipeline.input("seed.txt"))\n'
    )
    agreement._seed(root)
    pipeline.write_text(_HEADER + _CONSUMER_CODE.replace("DECLARED", repr(declared)))
    agreement._seed(root)
    assert shared._lock_data(root, _CONSUMER)["code_manifest"][f"file:{declared}"] == (
        xxhash.xxh64((root / declared).read_bytes()).hexdigest()
    )


def _helper_upstream_project(
    projects: helpers.SharedProjects, directory: pathlib.Path, declared: str
) -> pathlib.Path:
    root, _ = projects.git_project(
        f"upstream-{'own' if declared == _UPSTREAM else 'outside'}",
        functools.partial(_helper_upstream_seed, declared),
        directory,
    )
    assert (root / _UPSTREAM).read_text() == _RESTORED
    return root


def _helper_copy(root: pathlib.Path, directory: pathlib.Path) -> pathlib.Path:
    helpers.copy_tree(root.parent, directory)
    return directory / "project"


def _helper_text_reasons(stderr: str) -> dict[str, str]:
    reasons = dict[str, str]()
    for block in re.split(r"(?:^|\n)Stage: ", stderr)[1:]:
        name, _, body = block.partition("\n")
        reason = re.search(r"^  Reason: (.+)$", body, re.MULTILINE)
        if reason is not None:
            reasons[name] = reason[1]
    return reasons


def _helper_command_predictions(
    root: pathlib.Path, command: tuple[str, ...], kinds: Collection[str] = _COMMAND_KINDS
) -> dict[str, _Prediction]:
    """The dry run and `--explain` of the run ``command``, those of them ``kinds`` names."""
    assert set(kinds) <= set(_COMMAND_KINDS), kinds
    predictions = dict[str, _Prediction]()
    if "dry_run" in kinds:
        dry = agreement._cli(root, *command, "--dry-run", "--json")
        helpers.ok(dry)
        document = json.loads(dry.stdout)
        rows = document["stages"]
        predictions["dry_run"] = _Prediction(
            {name: agreement._seen(row) for name, row in rows.items()},
            {name: row["reason"].split("\n", 1)[0] for name, row in rows.items()},
            dry.stderr,
            sorted(document["would_remove"] if "would_remove" in document else []),
        )
    if "explain" in kinds:
        explain = agreement._cli(root, *command, "--explain")
        helpers.ok(explain)
        predictions["explain"] = _Prediction(
            agreement._text_rows(explain.stderr),
            _helper_text_reasons(explain.stderr),
            explain.stderr,
        )
    return predictions


def _helper_ordinary_predictions(
    root: pathlib.Path, kinds: Collection[str] = _ORDINARY_KINDS
) -> dict[str, _Prediction]:
    """Each prediction of `pivot repro` that ``kinds`` names: its dry run and `--explain`,
    `stage_decisions`, the RPC's explain, and `pivot status` with and without `--explain`."""
    predictions = _helper_command_predictions(
        root, ("repro",), [kind for kind in kinds if kind in _COMMAND_KINDS]
    )
    if {"api", "rpc"} & set(kinds):
        api_rows = agreement._api_rows(root)
        found = {"api": {row["stage"]: row for row in api_rows}}
        if "rpc" in kinds:
            with agreement._loaded(root) as pipeline:
                found["rpc"] = anyio.run(
                    agreement._rpc_rows, pipeline, [row["stage"] for row in api_rows]
                )
        for name, rows in found.items():
            if name in kinds:
                predictions[name] = _Prediction(
                    {stage: agreement._seen(row, row["waits_on"]) for stage, row in rows.items()},
                    {stage: row["reason"].split("\n", 1)[0] for stage, row in rows.items()},
                    "",
                )
    for name, options in (("status", ()), ("status_explain", ("--explain",))):
        if name not in kinds:
            continue
        proc = agreement._cli(root, "status", *options, "--json")
        helpers.ok(proc)
        # An orphaned instance carries no decision, as in ``agreement._text_rows``
        rows = [row for row in json.loads(proc.stdout)["stages"] if row["status"] != "orphaned"]
        predictions[name] = _Prediction(
            {row["name"]: agreement._seen(row, row["upstream_stale"]) for row in rows},
            {row["name"]: row["reason"].split("\n", 1)[0] for row in rows},
            proc.stderr,
        )
    return predictions


class _Family(NamedTuple):
    """A run, in its own project, with the predictions of it a case compares."""

    root: pathlib.Path
    predictions: dict[str, _Prediction]
    ran: agreement._Ran


def _every(commands: Mapping[str, tuple[str, ...]]) -> tuple[str, ...]:
    """Each prediction of each run of ``commands``, as ``family:kind``: `pivot repro` alone has
    every kind of ``_ORDINARY_KINDS``, any other run its dry run and `--explain`."""
    return tuple(
        f"{family}:{kind}"
        for family, command in commands.items()
        for kind in (_ORDINARY_KINDS if command == ("repro",) else _COMMAND_KINDS)
    )


def _helper_families(
    root: pathlib.Path,
    tmp_path: pathlib.Path,
    commands: Mapping[str, tuple[str, ...]],
    chosen: Collection[str],
    *,
    predicted: Callable[[pathlib.Path], None] | None = None,
) -> dict[str, _Family]:
    """Each run of ``commands`` (by family) that ``chosen`` (``family:kind``) names predictions
    of, with those predictions: the first in ``root``, each other in a copy of it made before
    any prediction or run. ``predicted`` checks each family's project once the predictions are
    made, before any run."""
    kinds = dict[str, list[str]]()
    for name in chosen:
        family, _, kind = name.partition(":")
        kinds.setdefault(family, []).append(kind)
    taken = [family for family in commands if family in kinds]
    roots = {
        family: root if index == 0 else _helper_copy(root, tmp_path / family)
        for index, family in enumerate(taken)
    }
    found = {
        family: _helper_ordinary_predictions(roots[family], kinds[family])
        if commands[family] == ("repro",)
        else _helper_command_predictions(roots[family], commands[family], kinds[family])
        for family in taken
    }
    for family in taken:
        if predicted is not None:
            predicted(roots[family])
    return {
        family: _Family(roots[family], found[family], _helper_run(roots[family], commands[family]))
        for family in taken
    }


def _helper_run(root: pathlib.Path, command: tuple[str, ...]) -> agreement._Ran:
    proc = agreement._cli(root, *command, "--json")
    events = helpers.jsonl_events(proc.stdout)
    # Fail-fast cancels an unvisited stage without making a skip decision for it.
    decided_events = [
        event
        for event in events
        if event["type"] != "stage_complete" or event["status"] != "cancelled"
    ]
    ran = agreement._Ran(
        subprocess.CompletedProcess(
            proc.args, proc.returncode, "\n".join(map(json.dumps, decided_events)), proc.stderr
        )
    )
    ran.events = events
    return ran


def _helper_assert_predictions(predictions: dict[str, _Prediction], ran: agreement._Ran) -> None:
    completed = {event["stage"]: event for event in ran.events if event["type"] == "stage_complete"}
    cancelled = {name for name, event in completed.items() if event["status"] == "cancelled"}
    for surface, prediction in predictions.items():
        assert set(prediction.decisions) == set(ran) | cancelled, (surface, prediction, ran.events)
        assert {name: prediction.decisions[name] for name in ran} == dict(ran), (
            surface,
            prediction,
            ran.events,
        )
        for name, seen in ran.items():
            if seen.outcome == "cannot_run":
                assert prediction.reasons[name] == completed[name]["reason"].split("\n", 1)[0], (
                    surface,
                    prediction,
                    completed[name],
                )
        assert helpers.skipping_lines(prediction.stderr) == helpers.skipping_lines(ran.stderr), (
            surface
        )
        if prediction.removed is not None:
            assert prediction.removed == removal._removed(ran), surface


_CODE_FILE = "test_predictions_use_the_code_file_an_upstream_restore_writes"
_REMOVAL = "test_predictions_apply_instance_removal_after_tracked_file_restore"
_TWIN = "test_predictions_keep_a_linked_restore_whose_twin_the_instance_removal_drops"
_DIRECTORY = "test_a_directory_code_dependency_keeps_its_kind_error_after_restore"
_OLD_INSTANCE = "test_predictions_read_the_listing_the_old_instance_scan_stores"

# The removal test's rows whose consumer the instance removal leaves unable to run: their parts
# hold a run that removes the instance, as `pivot run` of the consumer alone does not
_REMOVED_ROWS = (f"{_REMOVAL}[removed-input]", f"{_REMOVAL}[removed-code-file]")

# The predictions each test case compares in the normal test job (``family:kind``), by the
# case's node name
_PARTS: dict[str, tuple[str, ...]] = {
    f"{_CODE_FILE}[deleted-output]": ("repro:dry_run", "repro:status"),
    f"{_CODE_FILE}[edited-output]": ("keep_going:explain",),
    f"{_CODE_FILE}[local-row]": ("repro:rpc", "repro:status_explain"),
    f"{_CODE_FILE}[outside-code-file]": ("repro:explain", "repro:api"),
    f"{_REMOVAL}[removed-code-file]": ("keep_going:dry_run",),
    f"{_REMOVAL}[outside-tracked-input]": ("leave_out:explain",),
    f"{_REMOVAL}[outside-tracked-code-file]": ("repro:dry_run",),
    f"{_REMOVAL}[outside-plain-code-file]": ("single:explain",),
    f"{_TWIN}[survivor-alone-control]": ("keep_going:explain",),
    f"{_DIRECTORY}[restored-directory]": ("leave_out:dry_run",),
    f"{_DIRECTORY}[present-directory]": ("single:dry_run",),
    f"{_OLD_INSTANCE}[current-instance-lock-control]": ("repro:status",),
    # Regression rows: each part holds the prediction its defect was first seen on
    f"{_TWIN}[tracked-twin]": ("repro:dry_run",),
    f"{_DIRECTORY}[restored-linked-tree]": ("repro:dry_run",),
    f"{_OLD_INSTANCE}[older-instance-lock]": ("repro:dry_run",),
    f"{_REMOVAL}[removed-input]": ("leave_out:dry_run",),
}

# The prediction each regression row's defect was first seen on: the dry run of `pivot repro`,
# the first prediction the row compares, and for the removal's, a run that removes the instance
_FIRST_SEEN = {
    f"{_TWIN}[tracked-twin]": "repro:dry_run",
    f"{_DIRECTORY}[restored-linked-tree]": "repro:dry_run",
    f"{_OLD_INSTANCE}[older-instance-lock]": "repro:dry_run",
    f"{_REMOVAL}[removed-input]": "leave_out:dry_run",
}

# The full grid: each test case, on every prediction of its runs
_FULL = list(_PARTS)

# The cases of the range PIVOT_DIFFERENTIAL_SEEDS names, which compare every prediction
_SEEDED = helpers.seeded_cases(_FULL, [])


def _surfaces(request: pytest.FixtureRequest, every: Collection[str]) -> tuple[str, ...]:
    """The predictions the test case of ``request``, whose runs have the predictions ``every``,
    compares: every one where the range ``PIVOT_DIFFERENTIAL_SEEDS`` names takes its case, else
    its part (``_PARTS``)."""
    case = request.node.name
    return tuple(every) if case in _SEEDED else _PARTS[case]


@pytest.mark.parametrize(
    ("change", "drop_lock", "declared", "upstream_outcome"),
    [
        pytest.param("delete", False, _UPSTREAM, "restore", id="deleted-output"),
        pytest.param("edit", False, _UPSTREAM, "restore", id="edited-output"),
        pytest.param("edit", True, _UPSTREAM, "run_cache", id="local-row"),
        pytest.param("edit", False, "data/raw/helper.txt", "restore", id="outside-code-file"),
    ],
)
def test_predictions_use_the_code_file_an_upstream_restore_writes(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    projects: helpers.SharedProjects,
    change: str,
    drop_lock: bool,
    declared: str,
    upstream_outcome: str,
) -> None:
    root = _helper_upstream_project(projects, tmp_path / "plain", declared)
    committed = shared._lock_data(root, _CONSUMER)["code_manifest"]
    output = root / _UPSTREAM
    output.unlink()
    if change == "edit":
        output.write_text(_EDITED)
    if drop_lock:
        (root / ".pivot" / "stages" / "p" / "u.lock").unlink()
    chosen = _surfaces(request, _every(_ORDINARY_COMMANDS))

    families = _helper_families(root, tmp_path, _ORDINARY_COMMANDS, chosen)

    for copied, predictions, ran in families.values():
        assert ran["p/u"].outcome == upstream_outcome, ran
        assert ran[_CONSUMER] == agreement.Seen("skip", ran[_CONSUMER].run_key, []), ran
        assert ran[_CONSUMER].run_key is not None
        assert (copied / _UPSTREAM).read_text() == _RESTORED
        assert shared._lock_data(copied, _CONSUMER)["code_manifest"] == committed
        _helper_assert_predictions(predictions, ran)


def _helper_removal_seed(directory: pathlib.Path) -> None:
    root, home = helpers.git_project(directory)
    raw = root / "data" / "raw"
    raw.mkdir(parents=True)
    (raw / "plan.yaml").write_text("x: 1\n")
    (raw / "seed.txt").write_text("seed\n")
    (root / "pipeline.py").write_text(checkout._SUB_MAPPED_CODE)
    agreement._seed(root)
    helpers.ok(agreement._cli(root, "repro", "--no-commit", "--force", "demo/n/sub@x"))
    (root / ".pivot" / "stages" / "demo" / "n" / "sub@x.lock").unlink()
    map_removal_project.move_state_dir(root, home)
    shutil.rmtree(root / "data" / "demo" / "n" / "plan")
    (root / "data" / "demo" / "n" / "notes.txt").write_text("notes")
    (root / "pipeline.py").write_text(checkout._SUB_PLAIN_CODE)
    instance = root / _INSTANCE
    aside = directory / "aside"
    instance.rename(aside)
    agreement._seed(root, "demo/listed")
    aside.rename(instance)


def _helper_removed_project(
    projects: helpers.SharedProjects, directory: pathlib.Path, consumer: _Consumer
) -> pathlib.Path:
    root, _ = projects.git_project("removed-instance", _helper_removal_seed, directory)
    if consumer.declared != _INSIDE:
        path = root / consumer.declared
        path.parent.mkdir(parents=True)
        path.write_text("m\n")
        if consumer.tracked:
            path.with_name("meta.txt.pvt").write_text(checkout._META_PVT)
    code = checkout._SUB_PLAIN_CODE.replace(
        "from pivot import Pipeline, loaders, plot, stage",
        "from pivot import Pipeline, loaders, no_fingerprint, plot, stage",
    )
    code = code.replace(
        'with Pipeline("demo/n") as inner:',
        consumer.definition.replace("DECLARED", repr(consumer.declared))
        + '\n\nwith Pipeline("demo/n") as inner:',
    )
    marker = '    listed(pipeline.input("n", path="data/demo/n", t=pathlib.Path))\n'
    code = code.replace(
        marker, marker + "    " + consumer.call.replace("DECLARED", repr(consumer.declared)) + "\n"
    )
    (root / "pipeline.py").write_text(code)
    agreement._seed(root, consumer.stage)
    locked = lock.StageLock(consumer.stage, root / ".state" / "stages").read(foresee=None)
    assert locked is not None
    if consumer.stage == "demo/c":
        assert locked["code_manifest"][f"file:{consumer.declared}"] == _META_HASH
    else:
        assert [record["hash"] for record in locked["dep_hashes"].values()] == [_META_HASH]
    (root / _INSIDE).unlink()
    if consumer.declared != _INSIDE and consumer.tracked:
        (root / consumer.declared).unlink()
    assert (root / _INSTANCE / "meta.txt.pvt").read_text() == checkout._META_PVT
    assert not (root / _INSIDE).exists()
    assert cache.get_cache_path(root / ".pivot" / "cache" / "files", _META_HASH).is_file()
    assert not (root / ".pivot" / "stages" / "demo" / "n" / "sub@x.lock").exists()
    return root


def _helper_removed(consumer: _Consumer, copied: pathlib.Path, ran: agreement._Ran) -> None:
    """A run of the whole pipeline: it restores each missing tracked file, removes the old
    instance, and decides ``consumer`` after both."""
    assert ran[consumer.stage].outcome == consumer.outcome, ran.events
    assert ran.returncode == (1 if consumer.outcome == "cannot_run" else 0), ran.stderr
    assert removal._removed(ran) == ["demo/n/sub@x"], ran.events
    assert not (copied / _INSTANCE).exists()
    assert [
        line.removeprefix("Restored tracked file: ")
        for line in ran.stderr.splitlines()
        if line.startswith("Restored tracked file: ")
    ] == [
        str(copied / path)
        for path in sorted(
            [_INSIDE, _OUTSIDE] if consumer.declared == _OUTSIDE and consumer.tracked else [_INSIDE]
        )
    ], ran.stderr
    if consumer.reason is not None:
        assert removal._completed(ran, consumer.stage)["reason"] == consumer.reason
    if consumer.declared == _OUTSIDE:
        assert (copied / _OUTSIDE).read_text() == "m\n"


def _helper_kept(consumer: _Consumer, copied: pathlib.Path, ran: agreement._Ran) -> None:
    """A run of ``consumer`` alone: it removes no instance, so the instance's restored meta.txt
    stands and ``consumer`` skips."""
    assert ran.returncode == 0, ran.stderr
    assert ran[consumer.stage].outcome == "skip", ran.events
    assert removal._removed(ran) == []
    assert (copied / _INSIDE).read_text() == "m\n"


@pytest.mark.parametrize(
    "consumer",
    [
        pytest.param(_REMOVED_INPUT, id="removed-input"),
        pytest.param(_REMOVED_CODE, id="removed-code-file"),
        pytest.param(_OUTSIDE_INPUT, id="outside-tracked-input"),
        pytest.param(_OUTSIDE_CODE, id="outside-tracked-code-file"),
        pytest.param(_PLAIN_CODE, id="outside-plain-code-file"),
    ],
)
def test_predictions_apply_instance_removal_after_tracked_file_restore(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    projects: helpers.SharedProjects,
    consumer: _Consumer,
) -> None:
    root = _helper_removed_project(projects, tmp_path / "plain", consumer)
    commands = _with_single(consumer.stage)
    checks = {**dict.fromkeys(_CHECKOUT_COMMANDS, _helper_removed), "single": _helper_kept}

    families = _helper_families(root, tmp_path, commands, _surfaces(request, _every(commands)))

    for family, (copied, predictions, ran) in families.items():
        checks[family](consumer, copied, ran)
        _helper_assert_predictions(predictions, ran)


def _helper_keep_twin(root: pathlib.Path) -> None:
    """Leave the instance's meta.txt tracked and missing."""


def _helper_untrack_twin(root: pathlib.Path) -> None:
    """Put the instance's meta.txt back, untracked, so no restore of it shares the survivor's
    object."""
    (root / _INSIDE).write_text("m\n")
    (root / _INSTANCE / "meta.txt.pvt").unlink()


@pytest.mark.parametrize(
    ("change", "restored"),
    [
        pytest.param(_helper_keep_twin, [_SURVIVOR, _INSIDE], id="tracked-twin"),
        pytest.param(_helper_untrack_twin, [_SURVIVOR], id="survivor-alone-control"),
    ],
)
def test_predictions_keep_a_linked_restore_whose_twin_the_instance_removal_drops(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    projects: helpers.SharedProjects,
    change: Callable[[pathlib.Path], None],
    restored: list[str],
) -> None:
    """With SYMLINK the one checkout mode, the start restores data/a/meta.txt, then the old
    instance's identical meta.txt, as links to one object, and removes the instance with its
    link: data/a/meta.txt stays, so demo/r, which reads it, skips, as where it alone is
    tracked."""
    root = _helper_removed_project(projects, tmp_path / "plain", _SURVIVING_INPUT)
    agreement._configure(root, {"cache.checkout_mode": ["symlink"]})
    change(root)
    chosen = _surfaces(request, _every(_CHECKOUT_COMMANDS))

    families = _helper_families(root, tmp_path, _CHECKOUT_COMMANDS, chosen)

    for copied, predictions, ran in families.values():
        assert ran.returncode == 0, ran.stderr
        assert ran["demo/r"].outcome == "skip", ran.events
        assert removal._completed(ran, "demo/r")["reason"] == "unchanged", ran.events
        assert removal._removed(ran) == ["demo/n/sub@x"], ran.events
        assert not (copied / _INSTANCE).exists()
        assert [
            line.removeprefix("Restored tracked file: ")
            for line in ran.stderr.splitlines()
            if line.startswith("Restored tracked file: ")
        ] == [str(copied / path) for path in restored], ran.stderr
        survivor = copied / _SURVIVOR
        assert (survivor.is_symlink(), survivor.read_text()) == (True, "m\n")
        _helper_assert_predictions(predictions, ran)
        assert {surface: found.reasons["demo/r"] for surface, found in predictions.items()} == (
            dict.fromkeys(predictions, "unchanged")
        )


def _helper_remove_tree(root: pathlib.Path) -> None:
    shutil.rmtree(root / "trk")


def _helper_link_tree(root: pathlib.Path) -> None:
    """Remove trk, with SYMLINK first among the checkout modes and its whole tree in the cache
    (``helpers.cache_whole_tree``), so its restore links trk to that tree."""
    agreement._configure(root, {"cache.checkout_mode": ["symlink", "hardlink", "copy"]})
    helpers.cache_whole_tree(root, root / "trk")
    shutil.rmtree(root / "trk")


def _helper_keep_tree(root: pathlib.Path) -> None:
    """Leave trk in place."""


_TRACKED_MEMBERS = {"a.txt": "one\n", "b.txt": "two\n"}
_DIRECTORY_CODE = """\
from pivot import Pipeline, no_fingerprint, stage


@stage
@no_fingerprint(code_deps=['trk'])
def c(raw: str) -> str:
    return raw.upper()


with Pipeline("p") as pipeline:
    c(pipeline.input("seed.txt"))
"""


def _helper_tracked_directory_seed(directory: pathlib.Path) -> None:
    """trk, a tracked directory, tracked while no stage was declared, then p/c, which declares
    trk as its code file."""
    root, home = helpers.git_project(directory)
    (root / "pipeline.py").write_text('from pivot import Pipeline\npipeline = Pipeline("p")\n')
    tracked = root / "trk"
    tracked.mkdir()
    for name, text in _TRACKED_MEMBERS.items():
        (tracked / name).write_text(text)
    helpers.ok(helpers.run_pivot(root, home, "track", "trk"))
    raw = root / "data" / "raw"
    raw.mkdir(parents=True)
    (raw / "seed.txt").write_text("seed\n")
    (root / "pipeline.py").write_text(_DIRECTORY_CODE)


@pytest.mark.parametrize(
    ("change", "linked"),
    [
        pytest.param(_helper_remove_tree, False, id="restored-directory"),
        pytest.param(_helper_link_tree, True, id="restored-linked-tree"),
        pytest.param(_helper_keep_tree, False, id="present-directory"),
    ],
)
def test_a_directory_code_dependency_keeps_its_kind_error_after_restore(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    projects: helpers.SharedProjects,
    change: Callable[[pathlib.Path], None],
    linked: bool,
) -> None:
    """trk, a tracked directory, is p/c's code file: hashing it fails as a directory, at the
    place the run's read lands, which for a restored whole-tree link is the tree it links to."""
    root, _ = projects.git_project(
        "tracked-directory", _helper_tracked_directory_seed, tmp_path / "plain"
    )
    change(root)
    commands = _with_single("p/c")

    families = _helper_families(root, tmp_path, commands, _surfaces(request, _every(commands)))

    for copied, predictions, ran in families.values():
        assert ran.returncode == 1, ran.stderr
        assert ran["p/c"] == agreement.Seen("cannot_run", None, []), ran.events
        trk = copied / "trk"
        assert {path.name: path.read_text() for path in trk.iterdir()} == _TRACKED_MEMBERS
        assert (trk.is_symlink(), trk.resolve().is_relative_to(copied / ".pivot" / "cache")) == (
            linked,
            linked,
        )
        assert removal._completed(ran, "p/c")["reason"] == (
            f"Stage 'p/c': fingerprinting failed: [Errno 21] Is a directory: '{trk.resolve()}'"
        )
        _helper_assert_predictions(predictions, ran)


_OLD_INSTANCE_HEAD = """\
from typing import Annotated

from pivot import Pipeline, directory, loaders, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def a() -> Annotated[dict[str, str], directory]:
    return {"leaf.txt": "shared\\n"}


@stage
def m(entry: dict[str, int]) -> Annotated[dict[str, str], directory]:
    return {"leaf.txt": "shared\\n"}


with Pipeline("o") as pipeline:
    a()
"""
_OLD_INSTANCE_MAPPED = (
    _OLD_INSTANCE_HEAD
    + '    m(pipeline.map(plan(pipeline.input("plan.yaml", t=dict[str, int]))))\n'
)
_OLD_INSTANCE_PLAIN = _OLD_INSTANCE_HEAD + '    m(pipeline.input("plan.yaml", t=dict[str, int]))\n'


def _helper_old_instance_seed(directory: pathlib.Path) -> None:
    """o/a and o/m@x each wrote a directory output with one listing; then o/m is no longer
    mapped, so o/m@x is an instance the run removes before any stage."""
    root, _ = helpers.git_project(directory)
    raw = root / "data" / "raw"
    raw.mkdir(parents=True)
    (raw / "plan.yaml").write_text("x: 1\n")
    (root / "pipeline.py").write_text(_OLD_INSTANCE_MAPPED)
    agreement._seed(root)
    (root / "pipeline.py").write_text(_OLD_INSTANCE_PLAIN)


def _helper_keep_lock(root: pathlib.Path) -> None:
    """Leave o/m@x's lock as this pivot wrote it."""


def _helper_absent(relpath: pathlib.Path, root: pathlib.Path) -> None:
    assert not (root / relpath).exists(), f"a prediction wrote {relpath}"


@pytest.mark.parametrize(
    ("rewrite", "outcome"),
    [
        pytest.param(
            functools.partial(foreseen._helper_rewrite_older_lock, stage_name="o/m@x"),
            "restore",
            id="older-instance-lock",
        ),
        pytest.param(_helper_keep_lock, "run", id="current-instance-lock-control"),
    ],
)
def test_predictions_read_the_listing_the_old_instance_scan_stores(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    projects: helpers.SharedProjects,
    rewrite: Callable[[pathlib.Path], object],
    outcome: str,
) -> None:
    """o/m@x, an old instance of o/m, keeps a lock an older pivot wrote, which holds inline the
    listing o/a's output shares, and that listing is nowhere else: the run's start reads that
    lock as it finds the old instances, which stores the listing, so o/a's missing output
    restores. With a lock of this pivot, which holds no listing inline, o/a runs. Each
    prediction agrees."""
    root, _ = projects.git_project("old-instance", _helper_old_instance_seed, tmp_path / "plain")
    stages = root / ".pivot" / "stages"
    entry = foreseen._helper_dir_output_entry(stages, "o/a")
    files = root / ".pivot" / "cache" / "files"
    listed = cache.get_cache_path(files, entry["listing"]).relative_to(root)
    assert foreseen._helper_dir_output_entry(stages, "o/m@x")["listing"] == entry["listing"]
    rewrite(root)
    foreseen._helper_output_listing_path(stages, "o/a", entry).unlink()
    foreseen._helper_remove_path(root / ".pivot" / "state.lmdb")
    (root / listed).unlink()
    foreseen._helper_remove_path(root / entry["path"])
    chosen = _surfaces(request, _every(_ORDINARY_COMMANDS))

    families = _helper_families(
        root,
        tmp_path,
        _ORDINARY_COMMANDS,
        chosen,
        predicted=functools.partial(_helper_absent, listed),
    )

    for copied, predictions, ran in families.values():
        assert ran.returncode == 0, ran.stderr
        assert ran["o/a"].outcome == outcome, ran.events
        assert removal._removed(ran) == ["o/m@x"], ran.events
        assert (copied / entry["path"] / "leaf.txt").read_text() == "shared\n"
        assert not (copied / "data" / "o" / "m@x").exists()
        _helper_assert_predictions(predictions, ran)


async def _helper_rpc(
    path: pathlib.Path, method: str, params: Mapping[str, object]
) -> dict[str, Any]:
    request = {"jsonrpc": "2.0", "method": method, "params": params, "id": 1}
    with anyio.fail_after(10):
        async with await unix_socket.connect_unix(path) as stream:
            await stream.send(json.dumps(request).encode() + b"\n")
            chunks = bytearray()
            while not chunks.endswith(b"\n"):
                chunks.extend(await stream.receive(65536))
    return json.loads(chunks)


def _helper_startup_events(
    path: pathlib.Path, process: subprocess.Popen[bytes], logs: tuple[pathlib.Path, pathlib.Path]
) -> list[dict[str, Any]]:
    deadline = time.monotonic() + 60
    events = list[dict[str, Any]]()
    version = 0
    active = False
    while time.monotonic() < deadline:
        assert process.poll() is None, [log.read_text() for log in logs]
        try:
            response = anyio.run(_helper_rpc, path, "events_since", {"version": version})
        except (FileNotFoundError, ConnectionRefusedError):
            time.sleep(0.05)
            continue
        assert "result" in response, response
        result = response["result"]
        version = result["version"]
        for wrapped in result["events"]:
            event = wrapped["event"]
            events.append(event)
            if event["type"] == "engine_state_changed":
                if event["state"] == "active":
                    active = True
                elif event["state"] == "idle" and active:
                    return events
        time.sleep(0.05)
    raise AssertionError([log.read_text() for log in logs])


def test_watch_startup_uses_restored_code_bytes_and_keeps_their_lock_digest(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects
) -> None:
    root = _helper_upstream_project(projects, tmp_path / "session", _UPSTREAM)
    manifest = shared._lock_data(root, _CONSUMER)["code_manifest"]
    assert manifest[f"file:{_UPSTREAM}"] == xxhash.xxh64(_RESTORED.encode()).hexdigest()
    output = root / _UPSTREAM
    output.unlink()
    output.write_text(_EDITED)
    one_shot = _helper_copy(root, tmp_path / "one-shot")
    reference = agreement._run(one_shot)
    assert reference[_CONSUMER].outcome == "skip"
    logs = (tmp_path / "serve.stdout", tmp_path / "serve.stderr")
    with logs[0].open("wb") as stdout, logs[1].open("wb") as stderr:
        process = subprocess.Popen(
            [helpers.PIVOT, "repro", "--watch", "--serve"],
            cwd=root,
            env=helpers.cli_env(root.parent / "home"),
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=stderr,
        )
        try:
            events = _helper_startup_events(root / ".pivot" / "agent.sock", process, logs)
            explained = anyio.run(
                _helper_rpc, root / ".pivot" / "agent.sock", "explain", {"stage": _CONSUMER}
            )
            assert process.poll() is None
        finally:
            process.send_signal(signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
    completed = {event["stage"]: event for event in events if event["type"] == "stage_completed"}
    assert completed["p/u"]["outcome"] == "restore", events
    assert (root / _UPSTREAM).read_text() == _RESTORED
    assert shared._lock_data(root, _CONSUMER)["code_manifest"] == manifest
    assert {stage: agreement._seen(event, []) for stage, event in completed.items()} == dict(
        reference
    ), events
    assert completed[_CONSUMER]["status"] == "cached", completed
    after = agreement._run(root)
    assert after[_CONSUMER].outcome == "skip", after
    assert "result" in explained, explained
    row = cast("dict[str, Any]", explained["result"])
    assert agreement._seen(row, row["waits_on"]) == after[_CONSUMER], row
    assert shared._lock_data(root, _CONSUMER)["code_manifest"][f"file:{_UPSTREAM}"] == (
        xxhash.xxh64((root / _UPSTREAM).read_bytes()).hexdigest()
    )


def test_restored_code_decision_parts_cover_every_prediction() -> None:
    """Each part (``_PARTS``) names a test of this module and is a part of the predictions of
    that test's runs; between them the parts hold every prediction of every family; each
    regression row's part holds the prediction its defect was first seen on (``_FIRST_SEEN``),
    and each row of ``_REMOVED_ROWS`` a run that removes the instance. A set
    ``PIVOT_DIFFERENTIAL_SEEDS`` names cases of the full grid."""
    outside = helpers.seeded_range_outside(_FULL)
    runs = {
        _CODE_FILE: _every(_ORDINARY_COMMANDS),
        _REMOVAL: _every(_with_single("demo/r")),
        _TWIN: _every(_CHECKOUT_COMMANDS),
        _DIRECTORY: _every(_with_single("p/c")),
        _OLD_INSTANCE: _every(_ORDINARY_COMMANDS),
    }

    for case, part in _PARTS.items():
        test = case.partition("[")[0]
        assert test in globals(), case
        assert part and set(part) <= set(runs[test]), case
    assert {surface for part in _PARTS.values() for surface in part} == {
        surface for every in runs.values() for surface in every
    }
    for case, surface in _FIRST_SEEN.items():
        assert surface in _PARTS[case], case
    for case in _REMOVED_ROWS:
        assert {surface.partition(":")[0] for surface in _PARTS[case]} & set(_CHECKOUT_COMMANDS), (
            case
        )
    assert outside is None, outside
