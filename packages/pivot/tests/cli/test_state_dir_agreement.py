"""Each command that runs the pipeline, or predicts or decides its run, answers as the run does
where its state directory goes (``state_dir.start_refusal``): it uses the directory
``core.state_dir`` names, falls back to ``.pivot`` where ``pivot repro`` falls back, and refuses
with ``pivot repro``'s one error line where the run refuses before any stage.

Each case is one state of ``core.state_dir``, measured by ``pivot repro`` on the same project.
The surfaces held to it: ``pivot run``, the leave-out run, ``pivot status`` (text and JSON),
each ``--dry-run`` and ``--explain`` of ``repro`` and ``run``, the leave-out dry run,
``pivot commit``, ``pivot verify``, ``pivot.api.stage_decisions`` and the RPC ``explain``.

Two tests run a covering set of their cases in the normal test job: the database that this user
cannot write, each of its forms with a part of the surfaces (``_DATABASE_FULL``), and the mapped
stage, each state on a fresh or a seeded project (``_MAPPED_FULL``). The tests of the states the
run refuses and of the states it uses run each case on a part of their surfaces (``_PARTS``),
which hold between them each surface of those tests. ``PIVOT_DIFFERENTIAL_SEEDS=N`` runs, beside
the fixed cases, cases 0 to N-1 of the full grid (``_FULL``: both tests' grids in turn, then each
parted case on every surface), and ``PIVOT_DIFFERENTIAL_SEEDS=A:B`` cases A to B-1. A value that
is neither fails the run. Every module a test file imports reads the one variable, so each
module takes the part of the range inside its own grid, and only the coverage test of the module
being run fails on a range that is empty or reaches past its grid.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shlex
import shutil
import subprocess
from typing import TYPE_CHECKING, Any, cast

import anyio
import pytest

from pivot import config, exceptions
from pivot.cli import helpers as cli_helpers
from pivot.engine import agent_rpc, engine, sources, start
from pivot.types import OnError
from tests import helpers
from tests.cli import test_skip_decision_agreement as agreement

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable

    from _pytest.mark import ParameterSet

    from pivot import api

_STAGES = ["test/a", "test/b", "test/c"]

# Each command, beside the run it is held to (`pivot repro --json`), that runs the pipeline or
# predicts or decides its run
_COMMANDS: dict[str, tuple[str, ...]] = {
    "run": ("run", *_STAGES, "--json"),
    "leave_out_run": ("repro", "--all", "--keep-going", "--json"),
    "status": ("status",),
    "status_json": ("status", "--json"),
    "explain": ("repro", "--explain"),
    "dry_run": ("repro", "--dry-run", "--json"),
    "dry_run_text": ("repro", "--dry-run"),
    "leave_out": ("repro", "--all", "--keep-going", "--dry-run", "--json"),
    "run_dry_run": ("run", *_STAGES, "--dry-run", "--json"),
    "run_explain": ("run", *_STAGES, "--explain"),
    "commit": ("commit",),
    "verify": ("verify",),
}

# The commands that take the run's start refusal at its state database, which this user cannot
# write: the runs, their predictions and commit (status, verify and stage_decisions read it)
_REFUSING_AT_THE_DATABASE = tuple(
    surface for surface in _COMMANDS if surface not in ("status", "status_json", "verify")
)

_AS_ROOT = pytest.mark.skipif(os.geteuid() == 0, reason="root ignores permission bits")


@pytest.fixture(scope="module")
def seeds(tmp_path_factory: pytest.TempPathFactory) -> agreement._Seeds:
    return agreement._Seeds(helpers.shared_directory(tmp_path_factory, "skip-decision-seeds"))


def _config(root: pathlib.Path, text: str) -> None:
    (root / ".pivot" / "config.yaml").write_text(text)


def _nul_byte(root: pathlib.Path) -> None:
    _config(root, 'core:\n  state_dir: "st\\0ate"\n')


def _dangling_link(root: pathlib.Path) -> None:
    """A link to a path under a regular file, which no directory can take."""
    (root / "afile").write_text("a regular file\n")
    (root / "link").symlink_to(root / "afile" / "state")
    _config(root, "core:\n  state_dir: link\n")


def _file_in_place(root: pathlib.Path) -> None:
    (root / "afile").write_text("a regular file\n")
    _config(root, "core:\n  state_dir: afile\n")


def _cannot_be_created(root: pathlib.Path) -> None:
    (root / "ro").mkdir()
    (root / "ro").chmod(0o555)
    _config(root, "core:\n  state_dir: ro/state\n")


def _without_lock_directory(root: pathlib.Path) -> None:
    """A configured directory a run filled, then left with only its database and made unwritable:
    no lock directory 0.5.2 opened, so the record keeps the path, where the run's database opens."""
    _config(root, "core:\n  state_dir: s1\n")
    agreement._seed(root)
    for name in ("stages", "cache", "locks"):
        shutil.rmtree(root / "s1" / name, ignore_errors=True)
    (root / "s1").chmod(0o555)


def _empty_value(root: pathlib.Path) -> None:
    _config(root, "core:\n  state_dir: ''\n")


def _without_database(root: pathlib.Path) -> None:
    """`.pivot` holds no state database, and none can be made there: it cannot be written."""
    shutil.rmtree(root / ".pivot" / "state.lmdb", ignore_errors=True)
    (root / ".pivot").chmod(0o555)


def _unreadable_config(root: pathlib.Path) -> None:
    _config(root, "core:\n  state_dir: s1\n")
    (root / ".pivot" / "config.yaml").chmod(0)


def _unwritable_data_file(root: pathlib.Path) -> None:
    """`.pivot` holds the state database a run filled, but this user cannot write its data file."""
    (root / ".pivot" / "state.lmdb" / "data.mdb").chmod(0o444)


def _unwritable_lock_file(root: pathlib.Path) -> None:
    """`.pivot` holds the state database a run filled, but this user cannot write its lock file."""
    (root / ".pivot" / "state.lmdb" / "lock.mdb").chmod(0o444)


def _lock_file_absent_in_unwritable_directory(root: pathlib.Path) -> None:
    """`.pivot` holds the state database a run filled with no lock file beside it, in a
    directory this user cannot write, where an open to write would make that file."""
    lmdb_dir = root / ".pivot" / "state.lmdb"
    (lmdb_dir / "lock.mdb").unlink()
    lmdb_dir.chmod(0o555)


def _errors(proc: subprocess.CompletedProcess[str]) -> list[str]:
    return [line for line in proc.stderr.splitlines() if line.startswith("Error: ")]


def _started(proc: subprocess.CompletedProcess[str]) -> list[str]:
    """Each stage a streamed run started."""
    return [
        line
        for line in proc.stdout.splitlines()
        if line.startswith("{") and '"type": "stage_start"' in line
    ]


def _refused_by_the_run(root: pathlib.Path) -> subprocess.CompletedProcess[str]:
    """`pivot repro`, which refuses before any stage in one error line."""
    ran = agreement._cli(root, "repro", "--json")
    assert ran.returncode == 1, ran.stdout + ran.stderr
    assert _started(ran) == [], ran.stdout
    assert len(_errors(ran)) == 1, ran.stderr
    return ran


async def _one_shot_explained(
    pipeline: api.PipelineLike, after_run: Callable[[], object]
) -> dict[str, dict[str, Any]]:
    """The RPC `explain` of each stage of ``_STAGES`` by a one-shot engine across every pipeline
    that keeps going, once it took its run, as `pivot repro --all --keep-going --tui` serves
    the RPC; ``after_run`` is called between the run and the queries."""
    async with engine.Engine(
        pipeline=pipeline, all_pipelines=True, on_error=OnError.KEEP_GOING
    ) as eng:
        eng.add_source(
            sources.OneShotSource(
                stages=None, force=False, reason="test", on_error=OnError.KEEP_GOING
            )
        )
        await eng.run(exit_on_completion=True)
        after_run()
        handler = agent_rpc.AgentRpcHandler(engine=eng)
        return {
            name: cast(
                "dict[str, Any]",
                cast("object", await handler.handle_query("explain", {"stage": name})),
            )
            for name in _STAGES
        }


def _assert_each_command_refuses(
    root: pathlib.Path, error: str, surfaces: tuple[str, ...]
) -> list[subprocess.CompletedProcess[str]]:
    """Each command of ``surfaces`` (of ``_COMMANDS``) exits 1 with ``error`` as its one error
    line and starts no stage, and commit records none; each command's output."""
    locks = agreement._lock_files(root)
    shown = list[subprocess.CompletedProcess[str]]()
    for surface in surfaces:
        proc = agreement._cli(root, *_COMMANDS[surface])
        assert (proc.returncode, _errors(proc), _started(proc)) == (1, [error], []), (
            surface,
            proc.stdout + proc.stderr,
        )
        shown.append(proc)
    assert agreement._lock_files(root) == locks, "commit recorded a stage the run refuses"
    return shown


_DATABASE_FORMS = (
    ("data-file", _unwritable_data_file, "data.mdb"),
    ("lock-file", _unwritable_lock_file, "lock.mdb"),
    ("lock-file-absent", _lock_file_absent_in_unwritable_directory, ""),
)
"""Each form of a state database this user cannot write: its setup, and the file the run's error
names in it."""

_DATABASE_PARTS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "runs": (("run", "leave_out_run", "commit"), ("status",)),
    "repro-predictions": (("explain", "dry_run", "dry_run_text"), ("status", "--explain")),
    "run-and-leave-out-predictions": (("run_dry_run", "run_explain", "leave_out"), ("verify",)),
}
"""The surfaces in three parts, each part some commands of ``_REFUSING_AT_THE_DATABASE`` and one
command that serves."""

_DATABASE_FULL = [
    pytest.param(state, file_name, part, id=f"{form}-{part}", marks=_AS_ROOT)
    for form, state, file_name in _DATABASE_FORMS
    for part in _DATABASE_PARTS
]
"""Each form with each part of the surfaces."""

_DATABASE_FIXED = frozenset(
    {
        "data-file-runs",
        "lock-file-repro-predictions",
        "lock-file-absent-run-and-leave-out-predictions",
    }
)

_MAPPED_STATES = (
    ("nul-byte", _nul_byte, ()),
    ("dangling-link", _dangling_link, ()),
    ("file-in-place", _file_in_place, ()),
    ("cannot-be-created", _cannot_be_created, (_AS_ROOT,)),
    ("unreadable-config", _unreadable_config, (_AS_ROOT,)),
)

_MAPPED_FULL = [
    pytest.param(state, seeded, id=f"{name}-{project}", marks=marks)
    for name, state, marks in _MAPPED_STATES
    for project, seeded in (("fresh", False), ("seeded", True))
]
"""Each state on a project never run and on one a run filled."""

_MAPPED_FIXED = frozenset(
    {
        "nul-byte-fresh",
        "dangling-link-seeded",
        "file-in-place-fresh",
        "cannot-be-created-seeded",
        "unreadable-config-fresh",
    }
)

_REFUSES = "test_each_surface_refuses_with_the_run_s_line_where_the_run_refuses"
_USES = "test_each_surface_uses_the_directory_the_run_uses"

# The surfaces each case reads in the normal test job, by its node name: of ``_COMMANDS`` for
# the cases where the run refuses, and for those where it starts, of ``_USED``
_PARTS: dict[str, tuple[str, ...]] = {
    f"{_REFUSES}[nul-byte]": ("run", "status", "commit"),
    f"{_REFUSES}[dangling-link]": ("leave_out_run", "explain"),
    f"{_REFUSES}[file-in-place]": ("status_json", "dry_run", "verify"),
    f"{_REFUSES}[cannot-be-created]": ("dry_run_text", "leave_out"),
    "test_each_surface_fails_with_the_run_s_line_where_the_config_cannot_be_read": (
        "run_dry_run",
        "run_explain",
    ),
    f"{_USES}[empty-value]": (
        "run:api",
        "run:explain_text",
        "run:dry_run",
        "run:dry_run_text",
        "status",
        "verify",
    ),
    f"{_USES}[without-lock-directory]": (
        *(f"repro:{surface}" for surface in agreement._SURFACES),
        "commit",
    ),
}

# Each surface of the cases where the run starts: each surface of ``agreement._prediction`` in
# `repro` mode and those of `run` mode, which reads no RPC, by mode, then `pivot status`, `pivot
# verify` and `pivot commit`
_USED = (
    *(f"repro:{surface}" for surface in agreement._SURFACES),
    "run:api",
    "run:explain_text",
    "run:dry_run",
    "run:dry_run_text",
    "status",
    "verify",
    "commit",
)

_FULL: list[ParameterSet | str] = [*_DATABASE_FULL, *_MAPPED_FULL, *_PARTS]

# The parted cases of the range PIVOT_DIFFERENTIAL_SEEDS names, which read every surface
_SEEDED = helpers.seeded_cases(_FULL, [])


def _surfaces(request: pytest.FixtureRequest, every: tuple[str, ...]) -> tuple[str, ...]:
    """The surfaces of ``every`` the parted case of ``request`` reads: each one where the range
    ``PIVOT_DIFFERENTIAL_SEEDS`` names takes it, else its part (``_PARTS``)."""
    case = request.node.name
    return every if case in _SEEDED else _PARTS[case]


def _cases(grid: list[ParameterSet], fixed: frozenset[str]) -> list[ParameterSet]:
    """The cases of ``grid``, one test's part of the full grid ``_FULL``, that
    ``helpers.seeded_cases`` takes: those whose ids ``fixed`` names, or those among the cases of
    the full grid in the range ``PIVOT_DIFFERENTIAL_SEEDS`` names."""
    fixed_cases: list[ParameterSet | str] = [c for c in grid if c.id in fixed]
    taken = {id(case) for case in helpers.seeded_cases(_FULL, fixed_cases)}
    return [case for case in grid if id(case) in taken]


@pytest.mark.parametrize(
    "state",
    [
        pytest.param(_nul_byte, id="nul-byte"),
        pytest.param(_dangling_link, id="dangling-link"),
        pytest.param(_file_in_place, id="file-in-place"),
        pytest.param(_cannot_be_created, id="cannot-be-created", marks=_AS_ROOT),
    ],
)
def test_each_surface_refuses_with_the_run_s_line_where_the_run_refuses(
    tmp_path: pathlib.Path,
    seeds: agreement._Seeds,
    request: pytest.FixtureRequest,
    state: Callable[[pathlib.Path], None],
) -> None:
    """The run refuses before any stage, naming `core.state_dir` and why, in one line and with
    no warning that `.pivot` is used: each command the test reads refuses in just that way,
    `stage_decisions` and the RPC name every stage cannot_run with it and no run key, and commit
    records no stage, though test/a's params changed."""
    root, _ = seeds.copy(tmp_path, "chain")
    agreement._params(root, {"test/a": {"value": "b"}})
    state(root)

    ran = _refused_by_the_run(root)

    (error,) = _errors(ran)
    assert error.startswith("Error: core.state_dir "), error
    refusing = _assert_each_command_refuses(root, error, _surfaces(request, tuple(_COMMANDS)))
    for proc in [ran, *refusing]:
        assert "Pivot uses the default .pivot." not in proc.stderr, proc.args
    refused = ("cannot_run", None, list[str](), error.removeprefix("Error: "))
    rows = agreement._api_rows(root)
    assert [row["stage"] for row in rows] == _STAGES, rows
    assert [(row["outcome"], row["run_key"], row["waits_on"], row["reason"]) for row in rows] == [
        refused
    ] * len(_STAGES), rows
    with agreement._loaded(root) as pipeline:
        rpc = anyio.run(agreement._rpc_rows, pipeline, _STAGES)
    assert {
        name: (row["outcome"], row["run_key"], row["waits_on"], row["reason"])
        for name, row in rpc.items()
    } == dict.fromkeys(_STAGES, refused), rpc


@pytest.mark.parametrize(("state", "file_name", "part"), _cases(_DATABASE_FULL, _DATABASE_FIXED))
def test_the_run_refuses_and_status_serves_where_this_user_cannot_write_the_database(
    tmp_path: pathlib.Path,
    seeds: agreement._Seeds,
    state: Callable[[pathlib.Path], None],
    file_name: str,
    part: str,
) -> None:
    """The state database is there, but this user cannot write one of its files, as in a
    read-only replica. The run refuses at its start in one line naming that file, though
    test/a's params changed, and so does each command of ``part`` (``_DATABASE_PARTS``) that
    predicts the run or runs it, and commit, which records no stage. The command of ``part``
    that serves (`pivot status`, its `--explain` or `pivot verify`) refuses nothing, and `pivot
    status --json`, `stage_decisions` and the RPC read the database, refuse nothing, and name
    each stage's outcome alike."""
    refusing, serving = _DATABASE_PARTS[part]
    root, _ = seeds.copy(tmp_path, "chain")
    agreement._params(root, {"test/a": {"value": "b"}})
    state(root)

    (error,) = _errors(_refused_by_the_run(root))

    assert error == (
        "Error: this user cannot open the state database to write: "
        + str(root / ".pivot" / "state.lmdb" / file_name)
    ), error
    locks = agreement._lock_files(root)
    for surface in refusing:
        proc = agreement._cli(root, *_COMMANDS[surface])
        assert (proc.returncode, _errors(proc), _started(proc)) == (1, [error], []), (
            surface,
            proc.stdout + proc.stderr,
        )
    assert agreement._lock_files(root) == locks, "a command recorded a stage the run refuses"
    served = agreement._cli(root, *serving)
    assert error not in _errors(served), (serving, served.stderr)
    status = agreement._cli(root, "status", "--json")
    assert (status.returncode, _errors(status)) == (0, []), status.stderr
    shown = {row["name"]: row["outcome"] for row in json.loads(status.stdout)["stages"]}
    decided = {row["stage"]: row["outcome"] for row in agreement._api_rows(root)}
    with agreement._loaded(root) as pipeline:
        rpc = anyio.run(agreement._rpc_rows, pipeline, _STAGES)
    assert decided["test/a"] == "run", decided
    assert shown == decided == {name: row["outcome"] for name, row in rpc.items()}, rpc


@pytest.mark.parametrize(("state", "seeded"), _cases(_MAPPED_FULL, _MAPPED_FIXED))
def test_a_mapped_stage_is_cannot_run_with_the_run_s_line_where_the_run_refuses(
    tmp_path: pathlib.Path,
    seeds: agreement._Seeds,
    state: Callable[[pathlib.Path], None],
    seeded: bool,
) -> None:
    """The run refuses before any stage, a mapped stage it never reaches included: as for every
    other stage, `stage_decisions` and the RPC name the mapped stage cannot_run with the run's
    line, no run key and nothing it waits on, on a project never run and on one a run filled."""
    root = seeds.copy(tmp_path, "mapped")[0] if seeded else agreement._project(tmp_path, "mapped")
    state(root)

    (error,) = _errors(_refused_by_the_run(root))

    refused = ("cannot_run", None, list[str](), error.removeprefix("Error: "))
    rows = agreement._api_rows(root)
    assert "test/read" in [row["stage"] for row in rows], rows
    assert {
        row["stage"]: (row["outcome"], row["run_key"], row["waits_on"], row["reason"])
        for row in rows
    } == dict.fromkeys([row["stage"] for row in rows], refused), rows
    with agreement._loaded(root) as pipeline:
        rpc = anyio.run(agreement._rpc_rows, pipeline, ["test/plan", "test/read"])
    read = rpc["test/read"]
    assert (read["outcome"], read["run_key"], read["waits_on"], read["reason"]) == refused, rpc


def test_state_dir_fixed_cases_cover_every_form_state_surface_and_project() -> None:
    """The fixed cases are cases of the full grid. Between them, the database tests hold each
    form and each part of the surfaces, whose parts hold every command that takes the run's
    refusal at the database; the mapped-stage tests hold each state, and a project never run and
    one a run filled. The parts (``_PARTS``) name cases of this module: those of the states the
    run refuses hold between them every command of ``_COMMANDS``, and those of the states it
    starts in every surface of ``_USED``, a `--dry-run` text in `repro` mode with the two
    surfaces it reads. A set ``PIVOT_DIFFERENTIAL_SEEDS`` names cases of the full grid."""
    database = [case for case in _DATABASE_FULL if case.id in _DATABASE_FIXED]
    mapped = [case for case in _MAPPED_FULL if case.id in _MAPPED_FIXED]
    outside = helpers.seeded_range_outside(_FULL)
    used = {case: part for case, part in _PARTS.items() if case.startswith(f"{_USES}[")}
    refusing = {case: part for case, part in _PARTS.items() if case not in used}

    assert {case.id for case in database} == _DATABASE_FIXED
    assert {case.id for case in mapped} == _MAPPED_FIXED
    assert {case.values[0] for case in database} == {case.values[0] for case in _DATABASE_FULL}
    assert {case.values[2] for case in database} == set(_DATABASE_PARTS)
    assert sorted(
        surface for refusing, _ in _DATABASE_PARTS.values() for surface in refusing
    ) == sorted(_REFUSING_AT_THE_DATABASE)
    assert {case.values[0] for case in mapped} == {case.values[0] for case in _MAPPED_FULL}
    assert {case.values[1] for case in mapped} == {case.values[1] for case in _MAPPED_FULL}
    for case, part in _PARTS.items():
        assert part and set(part) <= set(_USED if case in used else _COMMANDS), case
        assert case.startswith("test_") and case.partition("[")[0] in globals(), case
        assert "repro:dry_run_text" not in part or {"repro:status", "repro:dry_run"} <= set(part)
    assert {surface for part in refusing.values() for surface in part} == set(_COMMANDS)
    assert {surface for part in used.values() for surface in part} == set(_USED)
    assert outside is None, outside


@pytest.mark.parametrize(
    ("state", "cause"),
    [
        pytest.param(_file_in_place, exceptions.StateDirTargetError, id="file-in-place"),
        pytest.param(_without_database, PermissionError, id="without-database", marks=_AS_ROOT),
        pytest.param(
            _unwritable_data_file, PermissionError, id="unwritable-database", marks=_AS_ROOT
        ),
    ],
)
def test_a_watch_session_waits_for_an_edit_where_the_run_refuses(
    tmp_path: pathlib.Path,
    seeds: agreement._Seeds,
    state: Callable[[pathlib.Path], None],
    cause: type[Exception],
) -> None:
    """A watch or serve session's start meets the run's refusal as the invalid pipeline it
    answers by waiting for an edit (``start.StartInvalid``), with the run's words, and the
    prediction of that session's first run (``repro --watch --dry-run`` and ``--explain``,
    ``cli.helpers.predicted_start``) refuses with the run's error, a ``PivotError`` or an
    ``OSError``."""
    root, _ = seeds.copy(tmp_path, "chain")
    state(root)
    (error,) = _errors(_refused_by_the_run(root))

    with agreement._loaded(root) as pipeline:
        with pytest.raises(start.StartInvalid) as invalid:
            start.plan(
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
                watching=True,
            )
        with pytest.raises(cause) as predicted:
            cli_helpers.predicted_start(
                None,
                single_stage=False,
                force=False,
                on_error=OnError.FAIL,
                all_pipelines=False,
                allow_uncached_incremental=False,
                checkout_missing=False,
                resource_capacity={},
                watching=True,
                pipeline=pipeline,
            )

    assert f"Error: {invalid.value.message}" == error
    assert isinstance(invalid.value.__cause__, cause)
    assert invalid.value.dep_errors is None
    assert f"Error: {exceptions.describe_error(predicted.value)}" == error


def test_a_library_load_warns_with_the_run_s_refusal(
    tmp_path: pathlib.Path, seeds: agreement._Seeds, caplog: pytest.LogCaptureFixture
) -> None:
    """A program that loads the pipeline where `pivot repro` refuses is told once, at the load,
    the line the run refuses with, and not that `.pivot` is used."""
    root, _ = seeds.copy(tmp_path, "chain")
    _file_in_place(root)
    (error,) = _errors(_refused_by_the_run(root))
    caplog.set_level(logging.WARNING)

    with agreement._loaded(root):
        pass

    told = [message for message in caplog.messages if "core.state_dir" in message]
    assert told == [error.removeprefix("Error: ")], caplog.messages


# The modes of the cases where the run starts: the targets and the `run` mode of each
_MODES: dict[str, tuple[tuple[str, ...], bool]] = {
    "repro": ((), False),
    "run": (tuple(_STAGES), True),
}


def _by_mode(surfaces: tuple[str, ...]) -> dict[str, list[str]]:
    """The surfaces of ``agreement._prediction`` in ``surfaces`` (of ``_USED``), by each mode of
    ``_MODES`` that holds one."""
    taken = {
        mode: [
            surface.removeprefix(f"{mode}:")
            for surface in surfaces
            if surface.startswith(f"{mode}:")
        ]
        for mode in _MODES
    }
    return {mode: part for mode, part in taken.items() if part}


def _assert_each_command_serves(root: pathlib.Path, commands: list[str]) -> None:
    """Each command of ``commands`` (`pivot status`, `pivot verify`, `pivot commit`) exits 0,
    commit with nothing to commit and every lock as it was."""
    locks = agreement._lock_files(root)
    for command in commands:
        proc = agreement._cli(root, command)
        helpers.ok(proc)
        assert command != "commit" or "Nothing to commit" in proc.stdout, proc.stdout
    assert agreement._lock_files(root) == locks


@pytest.mark.parametrize(
    "state",
    [
        pytest.param(_empty_value, id="empty-value"),
        pytest.param(_without_lock_directory, id="without-lock-directory", marks=_AS_ROOT),
    ],
)
def test_each_surface_uses_the_directory_the_run_uses(
    tmp_path: pathlib.Path,
    seeds: agreement._Seeds,
    request: pytest.FixtureRequest,
    state: Callable[[pathlib.Path], None],
) -> None:
    """The run starts, reading the locks the seed wrote in `.pivot`, and skips every stage:
    each prediction the test reads names what that run does, in `repro` or `run` mode, and of
    the commands it reads, status shows it, verify passes and commit has nothing to commit."""
    root, _ = seeds.copy(tmp_path, "chain")
    state(root)
    surfaces = _surfaces(request, _USED)

    for mode, part in _by_mode(surfaces).items():
        targets, run_mode = _MODES[mode]
        predicted = agreement._prediction(root, targets=targets, run_mode=run_mode, surfaces=part)
        ran = agreement._run(root, targets=targets, run_mode=run_mode)
        agreement.assert_agree(predicted, ran)
        assert {seen.outcome for seen in ran.values()} == {"skip"}, ran
    _assert_each_command_serves(root, [surface for surface in surfaces if ":" not in surface])


@_AS_ROOT
def test_each_surface_fails_with_the_run_s_line_where_the_config_cannot_be_read(
    tmp_path: pathlib.Path, seeds: agreement._Seeds, request: pytest.FixtureRequest
) -> None:
    """`.pivot/config.yaml` cannot be read: the run fails before any stage in one error line,
    each command the test reads fails with that line, and `stage_decisions` names every stage
    cannot_run with it and no run key; so does the RPC `explain` of a one-shot run across every
    pipeline that keeps going, asked once that run took the config and the config was then made
    unreadable."""
    root, _ = seeds.copy(tmp_path, "chain")
    _unreadable_config(root)

    (error,) = _errors(_refused_by_the_run(root))

    _assert_each_command_refuses(root, error, _surfaces(request, tuple(_COMMANDS)))
    refused = ("cannot_run", None, list[str](), error.removeprefix("Error: "))
    try:
        rows = agreement._api_rows(root)
    except exceptions.PivotError as raised:
        pytest.fail(f"stage_decisions raised where the run refuses each stage: {raised}")
    assert [row["stage"] for row in rows] == _STAGES, rows
    assert [(row["outcome"], row["run_key"], row["waits_on"], row["reason"]) for row in rows] == [
        refused
    ] * len(_STAGES), rows
    config_file = root / ".pivot" / "config.yaml"
    config_file.chmod(0o644)
    with agreement._loaded(root) as pipeline:
        rpc = anyio.run(_one_shot_explained, pipeline, lambda: config_file.chmod(0))
    assert {
        name: (row["outcome"], row["run_key"], row["waits_on"], row["reason"])
        for name, row in rpc.items()
    } == dict.fromkeys(_STAGES, refused), rpc


def _older_locks_notice(stderr: str, root: pathlib.Path) -> list[str]:
    """Each line of ``stderr`` naming locks in `.pivot` the configured directory lacks, with
    ``root`` read as ``<root>``."""
    return [
        line.replace(os.path.realpath(root), "<root>").replace(str(root), "<root>")
        for line in stderr.splitlines()
        if "holds stage locks or cache objects of this project" in line
    ]


def test_status_names_the_older_locks_as_the_run_names_them(
    tmp_path: pathlib.Path, seeds: agreement._Seeds
) -> None:
    """`core.state_dir` names `s1`, which no run has made, and the seed's locks are in `.pivot`.
    The run makes `s1` before a stage reads a lock, then names those locks and the `mv` that
    moves them; status names them in the same words, and the `mv` it prints works."""
    root, _ = seeds.copy(tmp_path, "chain")
    _config(root, "core:\n  state_dir: s1\n")
    copied = tmp_path / "copy" / "project"
    shutil.copytree(root, copied, symlinks=True)

    shown = agreement._cli(root, "status")
    ran = agreement._cli(copied, "repro")

    helpers.ok(shown)
    helpers.ok(ran)
    notice = _older_locks_notice(shown.stderr, root)
    assert notice == _older_locks_notice(ran.stderr, copied), (shown.stderr, ran.stderr)
    (move,) = re.findall(r"move the locks with `([^`]+)`", "\n".join(notice))
    moved = subprocess.run(
        shlex.split(move.replace("<root>", os.path.realpath(root))),
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert moved.returncode == 0, moved.stderr
    assert (root / "s1" / "stages" / "test").is_dir()
