"""A lock Pivot cannot read fails that stage alone, in the run and on every surface.

Each test runs a pipeline once with the installed ``pivot``, then takes one lock from it: a
directory in its place, the file at mode 0o000, or a symbolic link to itself, which even a stat
of the lock cannot follow. Where the run first reads that lock differs:
the stage's own decision (a mapped stage's producer), the run start's check of an incremental
stage's outputs, the expansion's check of an instance's, or the run start's search for the
``*.pvt`` files in a stage's directory output. Wherever it is, the run fails that stage with the
read's error, which names the lock, blocks the stages below it, and skips every other stage as
before. A listing the expansion cannot look up fails the mapped stage over it in the same way.
Each prediction of that run (``pivot status``, ``pivot.api.stage_decisions``, ``repro --dry-run``
and ``--explain``, each also with ``--allow-missing``, ``run --dry-run`` and ``--explain`` of the
stage, and the leave-out dry run against its own run) names each stage's outcome and run key as
the run gives them, and a stage the run blocks as waiting.

The runs keep going after a failure (``--keep-going``), so their results do not depend on timing:
under fail-fast, a stage that fails can stop a stage settling beside it.

The fixed cases (``_FIXED``) run in the normal test job: each place the run first reads, each
fault on a lock, and the commands that act on the files beside one fault. Each fixed case of the
run and its predictions reads a part of the predictions (``_PARTS``), and between them they read
each one. ``PIVOT_DIFFERENTIAL_SEEDS=N`` runs, beside the fixed cases, cases 0 to N-1 of the full
grid (``_FULL``), each on every prediction, and ``PIVOT_DIFFERENTIAL_SEEDS=A:B`` cases A to B-1;
a range that is empty or reaches past the grid fails the run, in its coverage test
(``test_unreadable_lock_fixed_cases_cover_every_place_fault_and_surface``).
"""

from __future__ import annotations

import builtins
import errno
import functools
import json
import os
import re
import shutil
import traceback
from typing import TYPE_CHECKING, Any, NamedTuple, override

import pytest
import yaml

from pivot import api, cli, discovery, project
from pivot.storage import cache, lock
from tests import helpers
from tests.cli import map_removal_project
from tests.cli import test_shared_run_cache as shared

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable

    from click.testing import CliRunner
    from pytest_mock import MockerFixture

_CHAIN_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, incremental, stage


@stage
def first(raw: str) -> str:
    return raw.upper()


@stage
def grow(first: str, previous: str) -> Annotated[str, incremental]:
    return previous + first


@stage
def last(grow: str) -> str:
    return grow + "!"


with Pipeline("test") as pipeline:
    last(grow=grow(first=first(raw=pipeline.input("input.txt")), previous=pipeline.previous()))
"""

# p/cut is mapped over p/plan's directory and keeps an incremental output; p/side stands alone
_MAPPED_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, incremental, stage


@stage
def plan() -> Annotated[dict[str, str], directory]:
    return {"a.txt": "a", "b.txt": "b"}


@stage
def cut(entry: str, previous: str) -> Annotated[str, incremental]:
    return previous + entry


@stage
def side() -> str:
    return "side"


with Pipeline("p") as pipeline:
    cut(pipeline.map(plan()), pipeline.previous())
    side()
"""

# m/tree's directory output holds its own `fake.pvt`, which parses as a sidecar of `gone.txt`,
# a file no one wrote: taken for a tracked file, it is a missing one
_MEMBER_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def tree() -> Annotated[dict[str, str], directory]:
    return {"value.txt": "1", "fake.pvt": "path: gone.txt\\nhash: abcdef0000000001\\nsize: 1\\n"}


@stage
def side() -> str:
    return "side"


with Pipeline("m") as pipeline:
    tree()
    side()
"""

_ROOT_READS_ANY_FILE = pytest.mark.skipif(os.geteuid() == 0, reason="root reads a mode-0 entry")


class Seen(NamedTuple):
    outcome: str
    run_key: str | None


def _lock_path(stage: str, root: pathlib.Path) -> pathlib.Path:
    return lock.StageLock(stage, root / ".pivot" / "stages").path


def _lock_of(stage: str) -> Callable[[pathlib.Path], pathlib.Path]:
    return functools.partial(_lock_path, stage)


def _listing_prefix(root: pathlib.Path) -> pathlib.Path:
    """The cache directory that holds the object of the listing p/plan's lock records."""
    record = yaml.safe_load(_lock_path("p/plan", root).read_text())["records"]["outs"][0]["listing"]
    held = cache.get_cache_path(root / ".pivot" / "cache" / "files", record)
    objects = [entry.name for entry in held.parent.iterdir() if not entry.name.startswith(".")]
    assert objects == [held.name], "no other object shares the directory of p/plan's listing"
    return held.parent


def _as_directory(path: pathlib.Path) -> None:
    path.unlink()
    path.mkdir()


def _mode_zero(path: pathlib.Path) -> None:
    path.chmod(0)


def _symlink_loop(path: pathlib.Path) -> None:
    path.unlink()
    path.symlink_to(path.name)


class _Case(NamedTuple):
    pipeline: str
    files: dict[str, str]
    stage: str
    """The stage the run fails: the one whose lock, or the mapped stage whose listing, it cannot
    read."""
    unreadable: Callable[[pathlib.Path], pathlib.Path]
    """What the fault takes, by project root: that stage's lock, or that listing's directory."""
    outcomes: dict[str, str]
    """Each stage's outcome in the run, a stage the run blocks as waiting."""
    alone: tuple[str, ...]
    """The stage of each ``pivot run`` prediction: none for a mapped stage or an instance, which
    that command refuses whatever their state."""
    mapped: tuple[str, ...] = ()


_INCREMENTAL = _Case(
    _CHAIN_PIPELINE,
    {"data/raw/input.txt": "x\n"},
    "test/grow",
    _lock_of("test/grow"),
    {"test/first": "skip", "test/grow": "cannot_run", "test/last": "waits"},
    ("test/grow",),
)
_INSTANCE = _Case(
    _MAPPED_PIPELINE,
    {},
    "p/cut@a",
    _lock_of("p/cut@a"),
    {"p/plan": "skip", "p/cut@a": "cannot_run", "p/cut@b": "skip", "p/side": "skip"},
    (),
    ("p/cut@a",),
)
_PRODUCER = _Case(
    _MAPPED_PIPELINE,
    {},
    "p/plan",
    _lock_of("p/plan"),
    {"p/plan": "cannot_run", "p/cut": "waits", "p/side": "skip"},
    ("p/plan",),
)
_LISTING = _Case(
    _MAPPED_PIPELINE,
    {},
    "p/cut",
    _listing_prefix,
    {"p/plan": "skip", "p/cut": "cannot_run", "p/side": "skip"},
    (),
    ("p/cut",),
)
_MEMBER = _Case(
    _MEMBER_PIPELINE,
    {},
    "m/tree",
    _lock_of("m/tree"),
    {"m/tree": "cannot_run", "m/side": "skip"},
    ("m/tree",),
)

_SITES = {
    "incremental": _INCREMENTAL,
    "instance": _INSTANCE,
    "producer": _PRODUCER,
    "listing": _LISTING,
    "member": _MEMBER,
}
"""Each place the run first reads what a fault takes, by name: a stage's lock, or the listing of
``_LISTING``."""

_FAULTS: dict[str, Callable[[pathlib.Path], None]] = {
    "directory": _as_directory,
    "mode-zero": _mode_zero,
    "symlink-loop": _symlink_loop,
}

_FAULT_MARKS = {"mode-zero": (_ROOT_READS_ANY_FILE,)}

_ERRORS = {"directory": errno.EISDIR, "mode-zero": errno.EACCES}
"""The error each fault makes the commands that act on the files name."""


class _GridCase(NamedTuple):
    """A case of the full grid: the test that runs it (``stage``, the run and its predictions, or
    ``commands``, the commands that act on the files), the place its fault takes (a key of
    ``_SITES``) and the fault (a key of ``_FAULTS``)."""

    test: str
    site: str
    fault: str

    @override
    def __str__(self) -> str:
        return f"{self.test}:{self.site}-{self.fault}"


_FULL = [
    _GridCase("stage", "incremental", "directory"),
    _GridCase("stage", "incremental", "mode-zero"),
    _GridCase("stage", "incremental", "symlink-loop"),
    _GridCase("stage", "instance", "directory"),
    _GridCase("stage", "instance", "mode-zero"),
    _GridCase("stage", "producer", "directory"),
    _GridCase("stage", "producer", "mode-zero"),
    _GridCase("stage", "producer", "symlink-loop"),
    _GridCase("stage", "listing", "mode-zero"),
    _GridCase("stage", "member", "directory"),
    _GridCase("stage", "member", "mode-zero"),
    _GridCase("commands", "member", "directory"),
    _GridCase("commands", "member", "mode-zero"),
]

_FIXED = [
    _GridCase("stage", "incremental", "symlink-loop"),
    _GridCase("stage", "instance", "directory"),
    _GridCase("stage", "producer", "mode-zero"),
    _GridCase("stage", "listing", "mode-zero"),
    _GridCase("stage", "member", "directory"),
    _GridCase("commands", "member", "directory"),
]

_SURFACES = (
    "stage_decisions",
    "status --json",
    "--dry-run --json",
    "--dry-run --json --allow-missing",
    "--explain",
    "--explain --allow-missing",
    "leave-out --dry-run --json",
    "pivot run",
)
"""Each prediction of the run, by name: ``pivot.api.stage_decisions``, `pivot status --json`,
`pivot repro --keep-going` with `--dry-run --json` and with `--explain`, each also with
`--allow-missing`, the leave-out dry run against its own run, and `pivot run`: `--dry-run --json`
and `--explain` of the stage the run fails (``_Case.alone``), or the refusal of each mapped stage
or instance in each mode, whatever its state (``_Case.mapped``)."""

_PARTS: dict[_GridCase, tuple[str, ...]] = {
    _GridCase("stage", "incremental", "symlink-loop"): (
        "stage_decisions",
        "--dry-run --json --allow-missing",
        "pivot run",
    ),
    _GridCase("stage", "instance", "directory"): (
        "status --json",
        "--explain",
        "leave-out --dry-run --json",
    ),
    _GridCase("stage", "producer", "mode-zero"): ("pivot run",),
    _GridCase("stage", "listing", "mode-zero"): ("stage_decisions",),
    _GridCase("stage", "member", "directory"): ("--dry-run --json", "--explain --allow-missing"),
}
"""The predictions each fixed case of the run and its predictions reads in the normal test job.
Root reads any file, so it skips the mode-zero cases: the others read every prediction between
them."""

_SEEDED = helpers.seeded_cases(_FULL, [])
"""The cases of the range ``PIVOT_DIFFERENTIAL_SEEDS`` names, which read every prediction."""


def _selected(test: str) -> list[_GridCase]:
    return [case for case in helpers.seeded_cases(_FULL, _FIXED) if case.test == test]


def _covered(cases: list[_GridCase]) -> set[str]:
    """What ``cases`` hold between them: each place each test's fault takes, and each fault on a
    lock and on the listing."""
    return {
        *(f"{case.test} takes {case.site}" for case in cases),
        *(
            f"{case.fault} on the {'listing' if case.site == 'listing' else 'lock'}"
            for case in cases
        ),
    }


def _seeded(tmp_path: pathlib.Path, case: _Case) -> tuple[pathlib.Path, pathlib.Path]:
    """A git project holding ``case``'s pipeline and files, after one `pivot repro`."""
    root, home = helpers.git_project(tmp_path)
    (root / "pipeline.py").write_text(case.pipeline)
    for relative, text in case.files.items():
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text(text)
    helpers.ok(helpers.run_pivot(root, home, "repro"))
    return root, home


def _completed(stdout: str) -> dict[str, dict[str, Any]]:
    """The `stage_complete` event of each stage a `--jsonl` run reports, by stage."""
    return {
        event["stage"]: event
        for event in helpers.jsonl_events(stdout)
        if event["type"] == "stage_complete"
    }


def _ran(stdout: str) -> dict[str, Seen]:
    """Each stage a `--jsonl` run completed, as a prediction names it: a stage the run blocks,
    which it never decides, as waiting, and a mapped stage it fails before any decision (whose
    event carries no outcome) as ``cannot_run``."""
    return {
        stage: Seen("waits", None)
        if event["status"] == "blocked"
        else Seen(
            event["outcome"] if "outcome" in event else "cannot_run",
            event["run_key"] if "run_key" in event else None,
        )
        for stage, event in _completed(stdout).items()
    }


def _decided(root: pathlib.Path) -> list[dict[str, Any]]:
    """`pivot.api.stage_decisions` of the pipeline at ``root``, loaded as a command loads it."""
    with pytest.MonkeyPatch.context() as patch, api.project_scope(root):
        patch.chdir(root)
        patch.syspath_prepend(str(root))
        try:
            pipeline = discovery.discover_pipeline(project_root=root)
            assert pipeline is not None, "the project defines a pipeline"
            return [dict(row) for row in api.stage_decisions(pipeline)]
        except OSError as error:
            raise AssertionError(f"stage_decisions refused the whole pipeline: {error}") from error


def _document(root: pathlib.Path, home: pathlib.Path, *args: str) -> dict[str, Any]:
    proc = helpers.run_pivot(root, home, *args)
    helpers.ok(proc)
    return json.loads(proc.stdout)


def _mapped_refusal(root: pathlib.Path, home: pathlib.Path, target: str, *mode: str) -> str:
    proc = helpers.run_pivot(root, home, "run", target, *mode)
    assert (proc.returncode, proc.stdout) == (1, ""), proc.stdout + proc.stderr
    _, separator, reason = proc.stderr.partition("Error: ")
    assert separator and "Run `pivot repro " in reason, proc.stderr
    return reason


def _explained(
    root: pathlib.Path, home: pathlib.Path, *args: str, unreadable: str
) -> dict[str, Seen]:
    """Each stage an `--explain` prediction shows, by the status and run key it prints."""
    proc = helpers.run_pivot(root, home, *args, "--explain")
    helpers.ok(proc)
    assert unreadable in proc.stderr, proc.stderr
    rows = dict[str, Seen]()
    for block in re.split(r"(?:^|\n)Stage: ", proc.stderr)[1:]:
        name, _, body = block.partition("\n")
        status = re.search(r"^  Status: (.+)$", body, re.MULTILINE)
        assert status is not None, block
        key = re.search(r"^  Run key: ([0-9a-f]{64})$", body, re.MULTILINE)
        rows[name] = Seen(helpers.EXPLAINED_OUTCOMES[status[1]], key[1] if key else None)
    return rows


def _rows(document: dict[str, Any]) -> dict[str, Seen]:
    """Each stage of a `--dry-run --json` document."""
    return {name: Seen(row["outcome"], row["run_key"]) for name, row in document["stages"].items()}


@pytest.mark.parametrize(
    ("case", "fault", "surfaces"),
    [
        pytest.param(
            _SITES[case.site],
            _FAULTS[case.fault],
            _SURFACES if case in _SEEDED else _PARTS[case],
            id=f"{case.site}-{case.fault}",
            marks=_FAULT_MARKS.get(case.fault, ()),
        )
        for case in _selected("stage")
    ],
)
def test_a_lock_the_run_cannot_read_fails_that_stage_alone_on_every_surface(
    tmp_path: pathlib.Path,
    case: _Case,
    fault: Callable[[pathlib.Path], None],
    surfaces: tuple[str, ...],
) -> None:
    """The run fails ``case``'s stage alone, with a reason that names what the fault takes, and
    gives each other stage its outcome. Each prediction of ``surfaces`` (``_SURFACES``) names each
    stage's outcome and run key as the run gives them, and that stage's reason names what the
    fault takes. The stage's outputs stay as they were."""
    root, home = _seeded(tmp_path, case)
    runs = "pivot run" in surfaces
    refused_before = {
        (target, mode): _mapped_refusal(root, home, target, *mode)
        for target in (case.mapped if runs else ())
        for mode in ((), ("--dry-run",), ("--explain",))
    }
    before = {path: path.read_bytes() for path in (root / "data").rglob("*") if path.is_file()}
    leave_out = "leave-out --dry-run --json" in surfaces
    copy = tmp_path / "copy"
    if leave_out:
        shutil.copytree(root, copy, symlinks=True)
    unreadable = str(case.unreadable(root))
    fault(case.unreadable(root))
    if leave_out:
        fault(case.unreadable(copy))
    for (target, mode), reason in refused_before.items():
        assert _mapped_refusal(root, home, target, *mode) == reason

    shown = dict[str, dict[str, Seen]]()
    reasons = dict[str, list[str]]()
    if "stage_decisions" in surfaces:
        decided = _decided(root)
        shown["stage_decisions"] = {
            row["stage"]: Seen(row["outcome"], row["run_key"]) for row in decided
        }
        reasons["stage_decisions"] = [
            row["reason"] for row in decided if row["stage"] == case.stage
        ]
    if "status --json" in surfaces:
        rows = [
            row
            for row in _document(root, home, "status", "--json")["stages"]
            if row["status"] != "orphaned"
        ]
        shown["status --json"] = {row["name"]: Seen(row["outcome"], row["run_key"]) for row in rows}
        reasons["status --json"] = [row["reason"] for row in rows if row["name"] == case.stage]
    for surface, args in (
        ("--dry-run --json", ("repro", "--keep-going")),
        ("--dry-run --json --allow-missing", ("repro", "--keep-going", "--allow-missing")),
        ("leave-out --dry-run --json", ("repro", "--all", "--keep-going")),
    ):
        if surface in surfaces:
            document = _document(root, home, *args, "--dry-run", "--json")
            shown[surface] = _rows(document)
            reasons[surface] = [document["stages"][case.stage]["reason"]]
    for surface, args in (("--explain", ()), ("--explain --allow-missing", ("--allow-missing",))):
        if surface in surfaces:
            shown[surface] = _explained(
                root, home, "repro", "--keep-going", *args, unreadable=unreadable
            )
    alone = dict[str, tuple[Seen, Seen]]()
    for stage in case.alone if runs else ():
        document = _document(root, home, "run", stage, "--dry-run", "--json")
        assert unreadable in document["stages"][stage]["reason"], document
        alone[stage] = (
            _rows(document)[stage],
            _explained(root, home, "run", stage, unreadable=unreadable)[stage],
        )
    ran = helpers.run_pivot(root, home, "repro", "--keep-going", "--jsonl")
    leave_out_ran = (
        helpers.run_pivot(copy, home, "repro", "--all", "--keep-going", "--jsonl")
        if leave_out
        else None
    )

    completed = _completed(ran.stdout)
    assert ran.returncode == 1, ran.stdout + ran.stderr
    assert [name for name, event in completed.items() if event["status"] == "failed"] == [
        case.stage
    ], completed
    failed = completed[case.stage]
    assert _ran(ran.stdout)[case.stage] == Seen("cannot_run", None), failed
    assert unreadable in failed["reason"], failed
    outcomes = _ran(ran.stdout)
    assert {name: seen.outcome for name, seen in outcomes.items()} == case.outcomes, completed
    for surface, rows in shown.items():
        assert rows == outcomes, surface
    if leave_out_ran is not None:
        assert leave_out_ran.returncode == 1, leave_out_ran.stdout + leave_out_ran.stderr
        assert _ran(leave_out_ran.stdout) == outcomes
    for stage, predicted in alone.items():
        assert predicted == (outcomes[stage], outcomes[stage]), stage
    for surface, found in reasons.items():
        assert len(found) == 1 and unreadable in found[0], (surface, found)
    assert {path: path.read_bytes() for path in before} == before, "refused outputs stay intact"


@pytest.mark.parametrize(
    ("fault", "error"),
    [
        pytest.param(
            _FAULTS[case.fault],
            _ERRORS[case.fault],
            id=case.fault,
            marks=_FAULT_MARKS.get(case.fault, ()),
        )
        for case in _selected("commands")
    ],
)
def test_commands_that_act_on_the_files_keep_their_result_beside_a_member_of_an_unreadable_lock(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    fault: Callable[[pathlib.Path], None],
    error: int,
) -> None:
    """`checkout`, `verify`, `pull` and `track` cannot tell m/tree's `fake.pvt` from a user's
    tracked file without m/tree's lock: each refuses, naming that lock. `push`, which reads no
    stage's members, pushes as it does with the lock intact."""
    root, home = _seeded(tmp_path, _MEMBER)
    remote = shared._remote_for(request, "s3")
    helpers.ok(helpers.run_pivot(root, home, "config", "set", "remotes.origin", remote.url))
    helpers.ok(helpers.run_pivot(root, home, "config", "set", "default_remote", "origin"))
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "new.txt").write_text("new\n")
    unreadable = _MEMBER.unreadable(root)
    fault(unreadable)

    refused = [
        helpers.run_pivot(root, home, *command, extra_env=remote.env)
        for command in (("checkout",), ("verify",), ("pull",), ("track", "data/raw/new.txt"))
    ]
    pushed = helpers.run_pivot(root, home, "push", extra_env=remote.env)

    for proc in refused:
        out = proc.stdout + proc.stderr
        assert proc.returncode != 0, out
        assert f"{os.strerror(error)}: {unreadable}" in out, out
    assert not (root / "data" / "raw" / "new.txt.pvt").exists(), "track tracked nothing"
    assert pushed.returncode == 0, pushed.stdout + pushed.stderr
    assert "Pushed to 'origin': 4 transferred, 0 skipped, 0 failed" in pushed.stdout, pushed.stdout


def _refuse_removal_recheck(
    real_open: Callable[..., Any],
    producer_lock: pathlib.Path,
    refused: list[str],
    file: object,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Open ``file`` as ``real_open`` does, but raise EACCES for ``producer_lock`` while
    ``_remove_orphans`` is on the stack. Patched in as both ``builtins.open`` and ``io.open``: a
    read of the lock by ``open`` meets the first, and one by ``pathlib.Path.read_bytes`` the
    second, which a patch of ``builtins.open`` does not reach."""
    if (
        isinstance(file, (str, os.PathLike))
        and str(file) == str(producer_lock)
        and any(frame.name == "_remove_orphans" for frame in traceback.extract_stack())
    ):
        refused.append(str(file))
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(file))
    return real_open(file, *args, **kwargs)


def test_an_unreadable_producer_lock_at_the_removal_recheck_keeps_its_orphans_and_runs_its_instances(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
    runner: CliRunner,
) -> None:
    """The producer settled and its template expanded before the removal recheck reads its lock.
    That read decides only removal: an error there keeps the orphan with a warning, not a failed
    template or a stopped run."""
    root, home = map_removal_project.dropped_by_the_producer_alone(tmp_path)
    producer_lock = _lock_path("p/plan", root)
    refused = list[str]()
    fault = functools.partial(_refuse_removal_recheck, builtins.open, producer_lock, refused)
    monkeypatch.chdir(root)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.setattr(project, "_project_root_cache", root)
    mocker.patch("builtins.open", autospec=True, side_effect=fault)
    mocker.patch("io.open", autospec=True, side_effect=fault)

    result = runner.invoke(cli.cli, ["repro", "--keep-going", "--jsonl"])

    assert result.exit_code == 0, result.output
    assert refused and set(refused) == {str(producer_lock)}, "the removal recheck read failed"
    assert "Cannot remove the instances of 'p/cut' whose key left the plan:" in result.stderr
    assert f"{os.strerror(errno.EACCES)}: {producer_lock}" in result.stderr
    assert map_removal_project.instance_files(root, "p/cut@b"), "the unread recheck removed nothing"
    completed = _completed(result.stdout)
    assert "p/cut" not in completed, "the expanded template did not fail"
    assert {stage: event["status"] for stage, event in completed.items()} == dict.fromkeys(
        ("p/plan", *map_removal_project.KEPT), "cached"
    )


def test_unreadable_lock_fixed_cases_cover_every_place_fault_and_surface() -> None:
    """The fixed cases are cases of the full grid and hold between them, for a user who is not
    root, each place each test's fault takes and each fault on a lock and on the listing that the
    full grid holds (``_covered``). Each fixed case of the run and its predictions reads a part
    of the predictions (``_PARTS``), and those root runs too read every prediction between them.
    A set ``PIVOT_DIFFERENTIAL_SEEDS`` names cases of the full grid, at least one."""
    outside = helpers.seeded_range_outside(_FULL)

    assert [str(case) for case in _FIXED if case not in _FULL] == []
    assert sorted(_covered(_FULL) - _covered(_FIXED)) == []
    assert sorted(map(str, _PARTS)) == sorted(str(case) for case in _FIXED if case.test == "stage")
    for case, part in _PARTS.items():
        assert part and set(part) <= set(_SURFACES), case
    as_root = [part for case, part in _PARTS.items() if case.fault not in _FAULT_MARKS]
    assert {surface for part in as_root for surface in part} == set(_SURFACES)
    assert outside is None, outside
