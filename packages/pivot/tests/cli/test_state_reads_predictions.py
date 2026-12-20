"""Each command that predicts the run, beside the run, where the state database cannot take the
writes the run makes: its filesystem refuses ``flock()``, which every write takes first
(``state.database_refusal``), or an instance's output lies on the way to the project's other
state database, whose record the instance's removal clears there (``ownership._metadata_controls``).

The normal test job reads each case on a part of the predictions of its test (``_PARTS``);
between them the parts read each prediction. ``PIVOT_DIFFERENTIAL_SEEDS=N`` reads every
prediction of its test in cases 0 to N-1 of the full grid (``_FULL``), and ``=A:B`` in cases A to
B-1; a range that is empty or reaches past the grid fails
``test_state_reads_parts_cover_every_prediction``.
"""

from __future__ import annotations

import errno
import fcntl
import functools
import json
import os
import pathlib
from typing import TYPE_CHECKING

import pytest

from pivot import cli, config, exceptions
from pivot import state_dir as state_dir_mod
from pivot.cli import helpers as cli_helpers
from pivot.engine import start
from pivot.storage import artifact_lock, ownership, workspace
from pivot.types import OnError
from tests import conftest, helpers
from tests.cli import map_removal_project
from tests.cli import test_skip_decision_agreement as agreement

if TYPE_CHECKING:
    from collections.abc import Callable

    import click.testing

_CHAIN = """\
from __future__ import annotations

from pivot.compose import Pipeline, stage


@stage
def first(text: str) -> str:
    return text.upper()


@stage
def second(text: str) -> str:
    return text + "!"


with Pipeline("test") as pipeline:
    second(first(pipeline.input("input.txt")))
"""

_STAGES = ("test/first", "test/second")

# Each command that takes the run's refusals at its start: the runs, their predictions and commit
_REFUSING: dict[str, tuple[str, ...]] = {
    "repro": ("repro", "--json"),
    "run": ("run", *_STAGES, "--json"),
    "leave_out_run": ("repro", "--all", "--keep-going", "--json"),
    "explain": ("repro", "--explain"),
    "dry_run": ("repro", "--dry-run", "--json"),
    "dry_run_text": ("repro", "--dry-run"),
    "leave_out": ("repro", "--all", "--keep-going", "--dry-run", "--json"),
    "run_dry_run": ("run", *_STAGES, "--dry-run", "--json"),
    "run_explain": ("run", *_STAGES, "--explain"),
    "commit": ("commit",),
}

# The predictions among them, which the refusal test reads by its part (``_PARTS``)
_REFUSING_PREDICTIONS = (
    "explain",
    "dry_run",
    "dry_run_text",
    "leave_out",
    "run_dry_run",
    "run_explain",
)

# The commands that serve a database the run refuses to write, as a read-only replica's reader
_SERVING: dict[str, tuple[str, ...]] = {
    "status": ("status",),
    "status_explain": ("status", "--explain"),
    "verify": ("verify",),
}

# The predictions the orphan test reads beside its run, by surface
_ORPHAN_PREDICTIONS: dict[str, tuple[str, ...]] = {
    "status": ("status", "--json"),
    "dry_run": ("repro", "--dry-run", "--json"),
}

# The predictions each test can read, by test: the refusal test, those of ``_REFUSING`` and
# `pivot status --json` (``status``), beside ``stage_decisions``, which it alone reads and reads
# always; the orphan test, those of ``_ORPHAN_PREDICTIONS``
_EVERY: dict[str, tuple[str, ...]] = {
    "test_the_run_and_each_plan_prediction_refuse_where_the_state_database_refuses_flock": (
        *_REFUSING_PREDICTIONS,
        "status",
    ),
    "test_an_orphan_output_on_the_way_to_the_other_state_database_is_kept_by_each_command": tuple(
        _ORPHAN_PREDICTIONS
    ),
}

# The part each case of those tests reads in the normal test job, by its node name
_PARTS: dict[str, tuple[str, ...]] = {
    "test_the_run_and_each_plan_prediction_refuse_where_the_state_database_refuses_flock": (
        "explain",
        "dry_run_text",
        "leave_out",
        "run_dry_run",
        "run_explain",
    ),
    "test_an_orphan_output_on_the_way_to_the_other_state_database_is_kept_by_each_command"
    + "[database-inside-the-output]": ("dry_run",),
    "test_an_orphan_output_on_the_way_to_the_other_state_database_is_kept_by_each_command"
    + "[database-through-the-outputs-link]": ("status",),
}

# The full grid: each of those cases, reading every prediction of its test
_FULL = list(_PARTS)

# The cases of the range PIVOT_DIFFERENTIAL_SEEDS names, which read every prediction of their test
_SEEDED = helpers.seeded_cases(_FULL, [])


def _surfaces(request: pytest.FixtureRequest) -> tuple[str, ...]:
    """The predictions the case of ``request`` reads: every one its test can read (``_EVERY``)
    where the range ``PIVOT_DIFFERENTIAL_SEEDS`` names takes it, else its part (``_PARTS``)."""
    case = request.node.name
    return _EVERY[case.partition("[")[0]] if case in _SEEDED else _PARTS[case]


def _helper_refusing_in(
    directory: pathlib.Path, real: Callable[[int, int], None], fd: int, operation: int
) -> None:
    """``fcntl.flock`` where only the filesystem of ``directory`` refuses it (ENOSYS, as Lustre
    mounted without `flock`): a lock on a file ``directory`` holds is refused, any other taken."""
    held = os.fstat(fd)
    if held.st_dev == os.stat(directory).st_dev and held.st_ino in {
        entry.inode() for entry in os.scandir(directory)
    }:
        raise OSError(errno.ENOSYS, os.strerror(errno.ENOSYS))
    real(fd, operation)


def _helper_errors(result: click.testing.Result) -> list[str]:
    return [line for line in result.stderr.splitlines() if line.startswith("Error: ")]


def _helper_started(result: click.testing.Result) -> list[str]:
    """Each stage a streamed run started."""
    return [
        line
        for line in result.stdout.splitlines()
        if line.startswith("{") and '"type": "stage_start"' in line
    ]


def _helper_lock_files(root: pathlib.Path) -> dict[str, bytes]:
    stages = root / ".pivot" / "stages"
    return {str(path.relative_to(stages)): path.read_bytes() for path in stages.rglob("*.lock")}


def test_the_run_and_each_plan_prediction_refuse_where_the_state_database_refuses_flock(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    """The state database's filesystem alone refuses ``flock()``, which each write to the
    database takes first, and test/first's input changed. The run refuses at its start, before
    any stage, in one line naming the database's write lock; each command that predicts the run
    or runs it (its dry runs and ``--explain``), and commit, which records no stage, refuse with
    that line. The commands that serve (`pivot status`, its `--explain`, `pivot verify`) refuse
    nothing, and `pivot status --json` and `stage_decisions` name each stage's outcome alike, as
    for a database this user cannot write. Of the predictions, the case reads those of its part
    (``_PARTS``)."""
    surfaces = _surfaces(request)
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        (root / "data" / "raw").mkdir(parents=True)
        (root / "data" / "raw" / "input.txt").write_text("one\n")
        (root / "pipeline.py").write_text(_CHAIN)
        seeded = runner.invoke(cli.cli, ["repro"])
        assert seeded.exit_code == 0, seeded.output
        (root / "data" / "raw" / "input.txt").write_text("two\n")
        locks = _helper_lock_files(root)
        database = (root / ".pivot" / "state.lmdb").resolve()
        monkeypatch.setattr(
            fcntl, "flock", functools.partial(_helper_refusing_in, database, fcntl.flock)
        )

        refused = {
            surface: runner.invoke(cli.cli, list(args))
            for surface, args in _REFUSING.items()
            if surface in surfaces or surface not in _REFUSING_PREDICTIONS
        }
        served = {surface: runner.invoke(cli.cli, list(args)) for surface, args in _SERVING.items()}
        status = runner.invoke(cli.cli, ["status", "--json"]) if "status" in surfaces else None
        decided = {row["stage"]: row["outcome"] for row in agreement._api_rows(root)}
        after = _helper_lock_files(root)

    error = f"Error: {os.strerror(errno.ENOSYS)}: {database / 'pivot-write.lock'}"
    assert {
        surface: (result.exit_code, _helper_errors(result), _helper_started(result))
        for surface, result in refused.items()
    } == dict.fromkeys(refused, (1, [error], list[str]())), {
        surface: result.output for surface, result in refused.items()
    }
    assert {surface: error in _helper_errors(result) for surface, result in served.items()} == (
        dict.fromkeys(_SERVING, False)
    ), {surface: result.output for surface, result in served.items()}
    assert decided["test/first"] == "run", decided
    if status is not None:
        assert (status.exit_code, _helper_errors(status)) == (0, []), status.output
        shown = {row["name"]: row["outcome"] for row in json.loads(status.stdout)["stages"]}
        assert shown == decided, (shown, decided)
    assert after == locks, "a command recorded a stage the run refuses"


def _helper_removal_warnings(stderr: str) -> list[str]:
    """Each warning of a removal that keeps its instance, as ``stderr`` gives it: the line that
    names the instance, with each line after it that goes on with it (an indented line, and the
    remedy of a refusal of a control path)."""
    warnings = list[str]()
    for line in stderr.splitlines():
        if line.startswith("Cannot remove "):
            warnings.append(line)
        elif warnings and (line.startswith("  ") or line.startswith("Choose a data path")):
            warnings[-1] += "\n" + line
    return warnings


def _helper_database_inside(root: pathlib.Path, output: pathlib.Path) -> tuple[str, pathlib.Path]:
    """`.pivot/state.lmdb` becomes a link to its database moved into the output directory: the
    output holds where the control path resolves. The refusal's line, and where the output's
    files are."""
    database = root / ".pivot" / "state.lmdb"
    database.rename(output / "db")
    database.symlink_to(output / "db")
    return "'data/p/pack@b' overlaps control path '.pivot/state.lmdb'", output


def _helper_database_through_link(
    root: pathlib.Path, output: pathlib.Path
) -> tuple[str, pathlib.Path]:
    """The output directory moves to `realt/` behind the link `data/p/pack@b -> ../../realt`, the
    database to `realt/state.lmdb`, and `.pivot/state.lmdb` becomes a link through the output's
    link to it: the output is a link on the control path's way. The refusal's line, and where the
    output's files are."""
    real = root / "realt"
    output.rename(real)
    output.symlink_to("../../realt")
    database = root / ".pivot" / "state.lmdb"
    database.rename(real / "state.lmdb")
    database.symlink_to("../data/p/pack@b/state.lmdb")
    return "'data/p/pack@b' overlaps the way to control path '.pivot/state.lmdb'", real


# How `.pivot/state.lmdb` comes to resolve through p/pack@b's output
_FORMS = [
    pytest.param(_helper_database_inside, id="database-inside-the-output"),
    pytest.param(_helper_database_through_link, id="database-through-the-outputs-link"),
]


@pytest.mark.parametrize("form", _FORMS)
def test_an_orphan_output_on_the_way_to_the_other_state_database_is_kept_by_each_command(
    tmp_path: pathlib.Path,
    form: Callable[[pathlib.Path, pathlib.Path], tuple[str, pathlib.Path]],
    request: pytest.FixtureRequest,
) -> None:
    """A `--no-commit` run over keys a and b left its records in `.pivot`'s database; then
    `core.state_dir` named `.state`, so `.pivot` is the project's other state directory, and a
    run of p/plan alone over key a, which expands nothing, made p/plan current without b. Then
    `.pivot/state.lmdb` resolves through p/pack@b's output (``form``). The run's removal of
    p/pack@b would delete that output, and with it the way to the database where it clears
    p/pack@b's record next. That output lies on the way to a control path of the other state
    directory: the run refuses to remove it, keeping p/pack@b, its output and the database, with
    one warning, and each of `pivot status --json` and `pivot repro --dry-run --json` that the
    case reads (``_PARTS``) gives that warning alike, the dry run removing the same instances."""
    surfaces = _surfaces(request)
    root, home = map_removal_project.project(tmp_path, no_commit=True, plan={"a": 1, "b": 2})
    (root / ".pivot" / "config.yaml").write_text("core:\n  state_dir: .state\n")
    map_removal_project.write_plan(root, {"a": 1})
    _ = map_removal_project.ok(helpers.run_pivot(root, home, "repro", "p/plan"))
    output = root / "data" / "p" / "pack@b"
    refused, files_at = form(root, output)
    before = map_removal_project.files_under(files_at)
    kept = {name: before[name] for name in ("cut.yaml", "doubled.yaml")}
    database = (root / ".pivot" / "state.lmdb").resolve()

    commands = {
        surface: helpers.run_pivot(root, home, *args)
        for surface, args in _ORPHAN_PREDICTIONS.items()
        if surface in surfaces
    }
    commands["run"] = helpers.run_pivot(root, home, "repro", "--json")

    shown = {
        surface: (proc.returncode, _helper_removal_warnings(proc.stderr))
        for surface, proc in commands.items()
    }
    warning = (
        "Cannot remove 'p/pack@b', whose key left the plan: Refusing to restore Git or Pivot "
        + f"control paths, even with --force:\n  - {refused}\n"
        + "Choose a data path outside metadata; correct its .pvt sidecar or stage output "
        + "declaration."
    )
    assert shown == dict.fromkeys(commands, (0, [warning])), {
        surface: proc.stdout + proc.stderr for surface, proc in commands.items()
    }
    if "dry_run" in commands:
        assert json.loads(commands["dry_run"].stdout)["would_remove"] == {
            "p/cut@b": "its key left the listing of 'p/plan'"
        }, commands["dry_run"].stdout
    files = map_removal_project.files_under(files_at)
    assert {name: files.get(name) for name in kept} == kept, sorted(files)
    assert ((root / ".pivot" / "state.lmdb").resolve(), (database / "data.mdb").is_file()) == (
        database,
        True,
    )


def test_state_reads_parts_cover_every_prediction() -> None:
    """Each case of the tests that compare predictions with their run has a part (``_PARTS``) of
    the predictions its test can read (``_EVERY``), never empty, and no part names another case;
    between them the parts read each prediction. A range ``PIVOT_DIFFERENTIAL_SEEDS`` names is
    one of the full grid (``_FULL``)."""
    refusal_test = (
        test_the_run_and_each_plan_prediction_refuse_where_the_state_database_refuses_flock
    ).__name__
    orphan_test = (
        test_an_orphan_output_on_the_way_to_the_other_state_database_is_kept_by_each_command
    ).__name__
    cases = {refusal_test, *(f"{orphan_test}[{param.id}]" for param in _FORMS)}
    outside = helpers.seeded_range_outside(_FULL)

    assert set(_EVERY) == {refusal_test, orphan_test}
    assert set(_PARTS) == cases
    for case, part in _PARTS.items():
        assert part and set(part) <= set(_EVERY[case.partition("[")[0]]), case
    assert {surface for part in _PARTS.values() for surface in part} == {
        surface for every in _EVERY.values() for surface in every
    }
    assert outside is None, outside


def test_the_controls_follow_a_move_of_the_other_state_directory_in_one_process(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`other/state.lmdb` links into `data/out`. The project first has no other readable state
    directory, then `other` becomes it, as a config change moves it (``core.state_dir`` or its
    fallback) in a process that stays up (a watch session): the replacement of `data/out` passes
    first, then is refused, naming the control path as declared, not where it resolves."""
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        (root / "data" / "out" / "db").mkdir(parents=True)
        (root / "other").mkdir()
        (root / "other" / "state.lmdb").symlink_to(root / "data" / "out" / "db")
        replaced = [ownership.stage_output(ownership.normalized(root / "data" / "out"), "p/s@a")]
        found = list[str | None]()
        for readable in ([root / ".pivot"], [root / ".pivot", root / "other"]):
            monkeypatch.setattr(
                state_dir_mod, "readable_state_dirs", functools.partial(_helper_dirs, readable)
            )
            refusal = ownership.control_path_refusal(root, replaced, workspace.DISK)
            found.append(None if refusal is None else exceptions.describe_error(refusal))

    assert found == [
        None,
        "Refusing to restore Git or Pivot control paths, even with --force:\n"
        + "  - 'data/out' overlaps control path 'other/state.lmdb'\n"
        + "Choose a data path outside metadata; correct its .pvt sidecar or stage output "
        + "declaration.",
    ]


def _helper_dirs(readable: list[pathlib.Path], _state_dir: pathlib.Path) -> list[pathlib.Path]:
    """``state_dir.readable_state_dirs``, answering ``readable`` as a config would."""
    return readable


def _helper_counted(
    real: Callable[[pathlib.Path, state_dir_mod.View], OSError | None],
    probes: list[pathlib.Path],
    path: pathlib.Path,
    view: state_dir_mod.View,
) -> OSError | None:
    """``artifact_lock.flock_refused``, keeping each probe of a state database's write lock."""
    if path.name == "pivot-write.lock":
        probes.append(path)
    return real(path, view)


def test_each_start_probes_the_write_lock_once_for_its_open(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A watch or serve session's start, a run's and a prediction's each open the state database
    once (``state.open_state_database``), after one check of it (``state.database_refusal``): one
    probe of the write lock's ``flock()`` each, where the session's start refuses the database
    with its own error before the open."""
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        (root / "data" / "raw").mkdir(parents=True)
        (root / "data" / "raw" / "input.txt").write_text("one\n")
        (root / "pipeline.py").write_text(_CHAIN)
        probes = list[pathlib.Path]()
        monkeypatch.setattr(
            artifact_lock,
            "flock_refused",
            functools.partial(_helper_counted, artifact_lock.flock_refused, probes),
        )
        counted = dict[str, int]()
        with agreement._loaded(root) as pipeline:
            for name, watching in (("session", True), ("run", False)):
                probes.clear()
                _ = start.plan(
                    pipeline,
                    None,
                    single_stage=False,
                    force=False,
                    on_error=OnError.FAIL,
                    all_pipelines=False,
                    allow_uncached_incremental=False,
                    checkout_missing=False,
                    resource_capacity={},
                    cpu_capacity=1,
                    cache_dir=config.locate_cache_dir(),
                    writes=True,
                    watching=watching,
                )
                counted[name] = len(probes)
            probes.clear()
            _ = cli_helpers.predicted_start(
                None,
                single_stage=False,
                force=False,
                on_error=OnError.FAIL,
                all_pipelines=False,
                allow_uncached_incremental=False,
                checkout_missing=False,
                resource_capacity={},
                watching=False,
                pipeline=pipeline,
            )
            counted["prediction"] = len(probes)

    assert counted == {"session": 1, "run": 1, "prediction": 1}
