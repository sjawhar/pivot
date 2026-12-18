"""Each command that runs the pipeline, or predicts or decides its run, answers as the run does
where its state directory goes (``state_dir.start_refusal``): it uses the directory
``core.state_dir`` names, falls back to ``.pivot`` where ``pivot repro`` falls back, and refuses
with ``pivot repro``'s one error line where the run refuses before any stage.

Each case is one state of ``core.state_dir``, measured by ``pivot repro`` on the same project.
Every surface is held to it: ``pivot run``, the leave-out run, ``pivot status`` (text and JSON),
each ``--dry-run`` and ``--explain`` of ``repro`` and ``run``, the leave-out dry run,
``pivot commit``, ``pivot verify``, ``pivot.api.stage_decisions`` and the RPC ``explain``.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shlex
import shutil
import subprocess
from typing import TYPE_CHECKING

import anyio
import pytest

from pivot import config, exceptions
from pivot.cli import helpers as cli_helpers
from pivot.engine import start
from pivot.types import OnError
from tests import helpers
from tests.cli import test_skip_decision_agreement as agreement

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable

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
    return agreement._Seeds(tmp_path_factory.mktemp("seeds"))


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


def _assert_each_command_refuses(
    root: pathlib.Path, error: str
) -> list[subprocess.CompletedProcess[str]]:
    """Each command of ``_COMMANDS`` exits 1 with ``error`` as its one error line and starts no
    stage, and commit records none; each command's output."""
    locks = agreement._lock_files(root)
    shown = list[subprocess.CompletedProcess[str]]()
    for surface, args in _COMMANDS.items():
        proc = agreement._cli(root, *args)
        assert (proc.returncode, _errors(proc), _started(proc)) == (1, [error], []), (
            surface,
            proc.stdout + proc.stderr,
        )
        shown.append(proc)
    assert agreement._lock_files(root) == locks, "commit recorded a stage the run refuses"
    return shown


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
    tmp_path: pathlib.Path, seeds: agreement._Seeds, state: Callable[[pathlib.Path], None]
) -> None:
    """The run refuses before any stage, naming `core.state_dir` and why, in one line and with
    no warning that `.pivot` is used: every command refuses in just that way, `stage_decisions`
    and the RPC name every stage cannot_run with it and no run key, and commit records no stage,
    though test/a's params changed."""
    root, _ = seeds.copy(tmp_path, "chain")
    agreement._params(root, {"test/a": {"value": "b"}})
    state(root)

    ran = _refused_by_the_run(root)

    (error,) = _errors(ran)
    assert error.startswith("Error: core.state_dir "), error
    for proc in [ran, *_assert_each_command_refuses(root, error)]:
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


@pytest.mark.parametrize(
    ("state", "file_name"),
    [
        pytest.param(_unwritable_data_file, "data.mdb", id="data-file", marks=_AS_ROOT),
        pytest.param(_unwritable_lock_file, "lock.mdb", id="lock-file", marks=_AS_ROOT),
        pytest.param(
            _lock_file_absent_in_unwritable_directory, "", id="lock-file-absent", marks=_AS_ROOT
        ),
    ],
)
def test_the_run_refuses_and_status_serves_where_this_user_cannot_write_the_database(
    tmp_path: pathlib.Path,
    seeds: agreement._Seeds,
    state: Callable[[pathlib.Path], None],
    file_name: str,
) -> None:
    """The state database is there, but this user cannot write one of its files, as in a
    read-only replica. The run refuses at its start in one line naming that file, though
    test/a's params changed, and so does each prediction of it and commit, which records no
    stage. `pivot status` (text, JSON and `--explain`), `pivot verify`, `stage_decisions` and
    the RPC read the database, refuse nothing, and name each stage's outcome alike."""
    root, _ = seeds.copy(tmp_path, "chain")
    agreement._params(root, {"test/a": {"value": "b"}})
    state(root)

    (error,) = _errors(_refused_by_the_run(root))

    assert error == (
        "Error: this user cannot open the state database to write: "
        + str(root / ".pivot" / "state.lmdb" / file_name)
    ), error
    locks = agreement._lock_files(root)
    for surface in _REFUSING_AT_THE_DATABASE:
        proc = agreement._cli(root, *_COMMANDS[surface])
        assert (proc.returncode, _errors(proc), _started(proc)) == (1, [error], []), (
            surface,
            proc.stdout + proc.stderr,
        )
    assert agreement._lock_files(root) == locks, "commit recorded a stage the run refuses"
    for args in (("status",), ("status", "--explain"), ("verify",)):
        proc = agreement._cli(root, *args)
        assert error not in _errors(proc), (args, proc.stderr)
    status = agreement._cli(root, "status", "--json")
    assert (status.returncode, _errors(status)) == (0, []), status.stderr
    shown = {row["name"]: row["outcome"] for row in json.loads(status.stdout)["stages"]}
    decided = {row["stage"]: row["outcome"] for row in agreement._api_rows(root)}
    with agreement._loaded(root) as pipeline:
        rpc = anyio.run(agreement._rpc_rows, pipeline, _STAGES)
    assert decided["test/a"] == "run", decided
    assert shown == decided == {name: row["outcome"] for name, row in rpc.items()}, rpc


@pytest.mark.parametrize(
    "seeded", [pytest.param(False, id="fresh"), pytest.param(True, id="seeded")]
)
@pytest.mark.parametrize(
    "state",
    [
        pytest.param(_nul_byte, id="nul-byte"),
        pytest.param(_dangling_link, id="dangling-link"),
        pytest.param(_file_in_place, id="file-in-place"),
        pytest.param(_cannot_be_created, id="cannot-be-created", marks=_AS_ROOT),
        pytest.param(_unreadable_config, id="unreadable-config", marks=_AS_ROOT),
    ],
)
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


@pytest.mark.parametrize(
    "state",
    [
        pytest.param(_empty_value, id="empty-value"),
        pytest.param(_without_lock_directory, id="without-lock-directory", marks=_AS_ROOT),
    ],
)
def test_each_surface_uses_the_directory_the_run_uses(
    tmp_path: pathlib.Path, seeds: agreement._Seeds, state: Callable[[pathlib.Path], None]
) -> None:
    """The run starts, reading the locks the seed wrote in `.pivot`, and skips every stage:
    every prediction names what that run does, in `repro` and `run` modes, status shows it,
    verify passes and commit has nothing to commit."""
    root, _ = seeds.copy(tmp_path, "chain")
    state(root)

    for targets, run_mode in (((), False), (_STAGES, True)):
        predicted = agreement._prediction(root, targets=targets, run_mode=run_mode)
        ran = agreement._run(root, targets=targets, run_mode=run_mode)
        agreement.assert_agree(predicted, ran)
        assert {seen.outcome for seen in ran.values()} == {"skip"}, ran
    helpers.ok(agreement._cli(root, "status"))
    helpers.ok(agreement._cli(root, "verify"))
    locks = agreement._lock_files(root)
    committed = agreement._cli(root, "commit")
    helpers.ok(committed)
    assert "Nothing to commit" in committed.stdout, committed.stdout
    assert agreement._lock_files(root) == locks


@_AS_ROOT
def test_each_surface_fails_with_the_run_s_line_where_the_config_cannot_be_read(
    tmp_path: pathlib.Path, seeds: agreement._Seeds
) -> None:
    """`.pivot/config.yaml` cannot be read: the run fails before any stage in one error line,
    every command fails with that line, and `stage_decisions` names every stage cannot_run with
    it and no run key."""
    root, _ = seeds.copy(tmp_path, "chain")
    _unreadable_config(root)

    (error,) = _errors(_refused_by_the_run(root))

    _assert_each_command_refuses(root, error)
    refused = ("cannot_run", None, list[str](), error.removeprefix("Error: "))
    try:
        rows = agreement._api_rows(root)
    except exceptions.PivotError as raised:
        pytest.fail(f"stage_decisions raised where the run refuses each stage: {raised}")
    assert [row["stage"] for row in rows] == _STAGES, rows
    assert [(row["outcome"], row["run_key"], row["waits_on"], row["reason"]) for row in rows] == [
        refused
    ] * len(_STAGES), rows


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
