"""What pivot v0.11.3 wrote, read at the head. Its locks and listing read as v0.11.3 read them,
but for the executable bit its file entry does not record, which reads as ``isexec: None``:
`pivot status` calls fmt/plan, whose lock records only a directory, cached, and fmt/count, whose
lock records a file, stale, with the reason that names a lock written before Pivot recorded
executable bits. Its local run-cache rows restore nothing: the head's run key holds a marker
that v0.11.3's lacks.

The fixture ``tests/fixtures/v0_11_3_project`` is what v0.11.3 (commit fdafb05c) wrote for a
two-stage project: stage fmt/plan writes the directory data/fmt/plan, so its listing is committed
beside its lock, and stage fmt/count reads it and writes the file data/fmt/count.txt. It was
made with this tree's own ``pivot`` at fdafb05c (``git diff --stat fdafb05c --
packages/pivot/src`` printed nothing), in a ``mktemp -d`` directory ``$S`` under
``$TMPDIR``, with ``P`` and ``PY`` this checkout's ``.venv/bin/pivot`` and ``.venv/bin/python``
and ``F`` the fixture directory. First ``$S/project/pipeline.py`` was written with the bytes of
``$F/pipeline.py``; then::

    mkdir "$S/home" && cd "$S/project" && git init -q && git config user.email t@example.com \\
      && git config user.name t && HOME="$S/home" "$P" init \\
      && printf '/data/\\n__pycache__/\\n' > .gitignore && HOME="$S/home" "$P" repro --jsonl
    mkdir -p "$F/stages" "$F/cache/files/4a" "$F/cache/files/60" "$F/cache/files/af" \\
      "$F/cache/files/fb" && cp pipeline.py "$F/pipeline.py" \\
      && cp -r .pivot/stages/fmt "$F/stages/fmt" \\
      && for o in 4a/42136d787f2300 60/21b5621680598b af/c37974405adf22 fb/bde8981eccc855; do
           cp ".pivot/cache/files/$o" "$F/cache/files/$o"; done && chmod -R u+w "$F"
    "$PY" -c "
    import json, pathlib
    from pivot.storage import state
    with state.StateDB(pathlib.Path('.pivot'), readonly=True) as db:
        rows = {key: body.decode() for key, body in db.list_run_cache_rows()}
    pathlib.Path('$F/run_cache_rows.json').write_text(json.dumps(rows, indent=2, sort_keys=True) + '\\n')
    "

The run printed ``"status": "ran"`` for both stages. ``run_cache_rows.json`` holds each local
run-cache row as v0.11.3 filed it in its StateDB: its key (``<stage>:<16-hex input hash>``, under
LMDB's ``runcache:`` prefix) and its bytes. The four cache objects are the ones those rows and
locks name. ``pipeline.py`` is the project's own file, byte for byte; its stages raise when
``FIXTURE_STAGES_MUST_NOT_RUN`` is set, whose value no fingerprint holds.

The last two tests are the inventory of Table H (R4: "Without the option or the config key, each
command behaves as it does on main without this change"). One classes every command `pivot`
has, by its path, as taking ``--remote-run-cache`` or as never touching a run-cache row; the
other runs each form of a command of the first class without the option in a project whose
remote holds a valid row at each stage's key, and finds the same outcome as with no row there.
They run in this process (``CliRunner``) on the chain project of ``test_shared_run_cache``, whose
one remote is a fresh bucket on the in-process moto server (``moto_services``). This module
imports no module that v0.11.3 lacks: there it collects, and a test fails on the option or on a
name its setup needs (``run_history.stage_run_key``, ``keys.run_cache_key``).
"""

from __future__ import annotations

import contextlib
import json
import pathlib
import re
import shutil
from typing import TYPE_CHECKING, NamedTuple
from unittest import mock

import click
import click.testing
import pytest
import yaml

from pivot import cli, run_history, types
from pivot.cli import _run_common
from pivot.remote import keys, storage
from pivot.storage import listing, lock, state, workspace
from tests import buckets, conftest, helpers
from tests.cli import test_shared_run_cache as shared

if TYPE_CHECKING:
    from collections.abc import Iterator


_FIXTURE = pathlib.Path(__file__).parent.parent / "fixtures" / "v0_11_3_project"
_PLAN = types.ArtifactIdentity("fmt/plan", None)
_COUNT = types.ArtifactIdentity("fmt/count", None)
_PLAN_RECORD = types.DirHash(hash="4a42136d787f2300", nfiles=2, size=4)

# Each fixture lock as the head reads it (`lock.StageLock(<stage>, <fixture>/stages).read()`):
# what v0.11.3 read, printed with pprint at fdafb05c (the command is
# test_a_v0_11_3_lock_reads_the_same's), with `isexec: None` in fmt/count's file output, whose
# entry records no executable bit.
_V0_11_3_LOCKS: dict[str, types.LockData] = {
    "fmt/plan": types.LockData(
        code_manifest={
            "out:fmt/plan:loader:pivot.loaders.Text:empty": "f346543fc28fb29c",
            "out:fmt/plan:loader:pivot.loaders.Text:load": "69b78870ffe7932d",
            "out:fmt/plan:loader:pivot.loaders.Text:save": "952962a56fe6457b",
            "out:fmt/plan:tag": "directory",
            "self:plan": "90eccea7d9b4d550",
        },
        params={},
        dep_hashes={},
        output_hashes={_PLAN: _PLAN_RECORD},
        output_paths={_PLAN: "data/fmt/plan"},
    ),
    "fmt/count": types.LockData(
        code_manifest={
            "dep:plan:loader:pivot.loaders.Text:empty": "f346543fc28fb29c",
            "dep:plan:loader:pivot.loaders.Text:load": "69b78870ffe7932d",
            "dep:plan:loader:pivot.loaders.Text:save": "952962a56fe6457b",
            "out:fmt/count:loader:pivot.loaders.Text:empty": "f346543fc28fb29c",
            "out:fmt/count:loader:pivot.loaders.Text:load": "69b78870ffe7932d",
            "out:fmt/count:loader:pivot.loaders.Text:save": "952962a56fe6457b",
            "out:fmt/count:tag": "data",
            "self:count": "dd73b0985ee49559",
            "wire:plan": "fmt/plan",
        },
        params={},
        dep_hashes={_PLAN: _PLAN_RECORD},
        output_hashes={_COUNT: types.FileHash(hash="6021b5621680598b", isexec=None)},
        output_paths={_COUNT: "data/fmt/count.txt"},
    ),
}

# fmt/plan's committed listing (stages/fmt/plan=.listing) as v0.11.3 reads it
_V0_11_3_PLAN_LISTING = listing.DirListing(
    files=[
        types.DirManifestEntry(relpath="a.txt", hash="fbbde8981eccc855", size=2, isexec=False),
        types.DirManifestEntry(relpath="b.txt", hash="afc37974405adf22", size=2, isexec=False),
    ],
    empty_dirs=[],
)

# The workspace v0.11.3's run left: each output file and its bytes
_V0_11_3_OUTPUTS = {
    "data/fmt/plan/a.txt": b"a\n",
    "data/fmt/plan/b.txt": b"b\n",
    "data/fmt/count.txt": b"2",
}


def _helper_v0_11_3_project(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """The fixture's project rebuilt at the head, as it was made: a git repository that `pivot
    init` set up, the fixture's pipeline.py, a .gitignore written here (the fixture holds none)
    and the fixture's cache objects in the project's cache. No lock, no StateDB row, no output.
    Returns the root and the home its commands run with (``helpers.run_pivot``)."""
    root, home = helpers.git_project(tmp_path)
    shutil.copyfile(_FIXTURE / "pipeline.py", root / "pipeline.py")
    (root / ".gitignore").write_text("/data/\n__pycache__/\n")
    shutil.copytree(_FIXTURE / "cache" / "files", root / ".pivot" / "cache" / "files")
    return root, home


def _helper_outputs(root: pathlib.Path) -> dict[str, bytes]:
    """Each output file in the workspace and its bytes."""
    return {name: (root / name).read_bytes() for name in _V0_11_3_OUTPUTS if (root / name).exists()}


def test_a_v0_11_3_lock_reads_the_same(tmp_path: pathlib.Path) -> None:
    """The locks and the listing v0.11.3 committed read at the head as at v0.11.3, but for
    fmt/count's file output, which reads with ``isexec: None`` (v0.11.3 records no executable
    bit). `pivot checkout` restores v0.11.3's outputs, and `pivot status` then calls fmt/plan,
    whose lock records only a directory, cached, and fmt/count stale, with the reason that names
    a lock written before Pivot recorded executable bits, each with the run key of the `pivot
    repro` after it.

    The expected LockData and listing were printed at fdafb05c with::

        uv run python -c "
        import pathlib, pprint
        from pivot.storage import listing, lock
        from pivot import types
        stages = pathlib.Path('packages/pivot/tests/fixtures/v0_11_3_project/stages')
        for name in ('fmt/plan', 'fmt/count'):
            data = lock.StageLock(name, stages).read()
            pprint.pprint(data, width=100)
        sl = lock.StageLock('fmt/plan', stages)
        data = sl.read()
        ident = types.ArtifactIdentity('fmt/plan', None)
        print(sl.output_listing_path(ident))
        pprint.pprint(listing.read(sl.output_listing_path(ident), data['output_hashes'][ident], None), width=100)
        "

    and the fixture was made as the module docstring says; fmt/count's ``isexec: None`` is the
    head's reading of an entry with no bit. The expected status rows are what ``pivot status
    --json`` printed in the fixture's project right after its run at fdafb05c, but for
    fmt/count's.
    """
    root, home = _helper_v0_11_3_project(tmp_path)
    stages_dir = lock.get_stages_dir(root / ".pivot")
    shutil.copytree(_FIXTURE / "stages" / "fmt", stages_dir / "fmt")

    read = {name: lock.StageLock(name, stages_dir).read(foresee=None) for name in _V0_11_3_LOCKS}
    plan_lock = lock.StageLock("fmt/plan", stages_dir)
    members = listing.read(
        plan_lock.output_listing_path(_PLAN),
        _PLAN_RECORD,
        None,
        view=workspace.DISK,
        published=None,
    )

    assert read == _V0_11_3_LOCKS
    assert members == _V0_11_3_PLAN_LISTING

    helpers.ok(helpers.run_pivot(root, home, "checkout"))
    status = helpers.run_pivot(root, home, "status", "--json")
    outputs = _helper_outputs(root)
    ran = helpers.run_pivot(root, home, "repro", "--jsonl")
    helpers.ok(ran)
    run_keys = helpers.run_keys(ran.stdout)

    assert outputs == _V0_11_3_OUTPUTS
    assert status.returncode == 0, status.stdout + status.stderr
    assert json.loads(status.stdout)["stages"] == [
        {
            "name": "fmt/plan",
            "status": "cached",
            "reason": "unchanged",
            "upstream_stale": [],
            "outcome": "skip",
            "run_key": run_keys["fmt/plan"],
        },
        {
            "name": "fmt/count",
            "status": "stale",
            "reason": "Lock written before Pivot recorded executable bits",
            "upstream_stale": [],
            "outcome": "run",
            "run_key": run_keys["fmt/count"],
        },
    ]


def test_a_v0_11_3_run_cache_row_never_restores(tmp_path: pathlib.Path) -> None:
    """Each local run-cache row v0.11.3 filed, filed in a fresh StateDB under the key v0.11.3
    used, through the writer pivot uses (``StateDB.apply_deferred_writes``), restores nothing at
    the head: the head's run key holds a marker that v0.11.3's lacks, so `pivot repro` finds no
    row at either stage's key and runs both stages, which have no lock (``No previous run``)
    and write v0.11.3's outputs.

    The fixture was made as the module docstring says; ``run_cache_rows.json`` holds the rows.
    """
    root, home = _helper_v0_11_3_project(tmp_path)
    rows: dict[str, str] = json.loads((_FIXTURE / "run_cache_rows.json").read_text())

    with state.StateDB(root / ".pivot") as state_db:
        for key, body in rows.items():
            stage_name, input_hash = key.rsplit(":", 1)
            state_db.apply_deferred_writes(
                stage_name,
                types.DeferredWrites(
                    run_cache_input_hash=input_hash,
                    run_cache_entry=run_history.deserialize_run_cache_entry(body.encode()),
                ),
            )
        filed = {key: body.decode() for key, body in state_db.list_run_cache_rows()}

    assert filed == rows, "the writer files v0.11.3's bytes under v0.11.3's key"
    assert not list(lock.get_stages_dir(root / ".pivot").rglob("*.lock"))

    proc = helpers.run_pivot(root, home, "repro", "--jsonl")

    assert proc.returncode == 0, proc.stdout + proc.stderr
    completed = helpers.completed_stages(proc.stdout)
    assert {stage: (event["status"], event["reason"]) for stage, event in completed.items()} == {
        "fmt/plan": ("ran", "No previous run"),
        "fmt/count": ("ran", "No previous run"),
    }
    assert _helper_outputs(root) == _V0_11_3_OUTPUTS


# =============================================================================
# Table H: every command classed, and each command form without the option
# =============================================================================

# The commands that take --remote-run-cache (Table H's first list)
_TAKE_THE_OPTION = ("repro", "status", "push", "pull")
# Every other command and subcommand (Table H's second list), each by its path as
# ``cli.get_command`` returns it: none reads or writes a remote run-cache row
_NEVER_TOUCH_A_ROW = (
    "init",
    "run",
    "dag",
    "list",
    "import",
    "track",
    "verify",
    "checkout",
    "metrics",
    "metrics diff",
    "metrics show",
    "plots",
    "plots diff",
    "plots show",
    "params",
    "params diff",
    "params show",
    "remote",
    "remote list",
    "fetch",
    "diff",
    "get",
    "completion",
    "config",
    "config get",
    "config list",
    "config set",
    "config unset",
    "history",
    "show",
    "commit",
    "check-ignore",
    "doctor",
    "gc",
    "forget-cache",
    "fingerprint",
    "fingerprint reset",
    "update",
)
# The backend's calls on a run-cache row
_ROW_CALLS = (
    "get_run_cache_entry",
    "get_run_cache_body",
    "put_run_cache_entry",
    "replace_run_cache_entry",
)
# Each form of a command of the first list, without the option: the commands that run before it
# in its clone, and its own arguments. A push runs where the project ran, so it has each stage's
# objects and local row to send; every other form runs in a clone that holds the project alone,
# where the option would read the remote's rows. Table H's `pivot repro --watch` is left out:
# `pivot repro` refuses both options with --watch, --serve and --tui and keeps both
# config keys off there (the last two tests of test_remote_run_cache_options), and that form
# starts a session that only a stop ends.
_OPTION_OFF_FORMS = [
    pytest.param((), ("repro",), id="repro"),
    pytest.param((), ("repro", "--dry-run"), id="repro --dry-run"),
    pytest.param((), ("repro", "--dry-run", "--json"), id="repro --dry-run --json"),
    pytest.param((), ("repro", "--explain"), id="repro --explain"),
    pytest.param(
        (),
        ("repro", "--all", "--keep-going", "--dry-run"),
        id="repro --all --keep-going --dry-run",
    ),
    pytest.param((), ("status",), id="status"),
    pytest.param((), ("status", "--json"), id="status --json"),
    pytest.param((), ("status", "--explain"), id="status --explain"),
    pytest.param((), ("status", "--explain", "--json"), id="status --explain --json"),
    pytest.param((), ("status", "-r"), id="status -r"),
    pytest.param((("repro",),), ("push",), id="push"),
    pytest.param((("repro",),), ("push", "--dry-run"), id="push --dry-run"),
    pytest.param((), ("pull",), id="pull"),
    pytest.param((), ("pull", "--dry-run"), id="pull --dry-run"),
]
# A duration as a command prints it (``done 1.6s``, ``[3.22s total]``)
_DURATION = re.compile(r"\b\d+(?:\.\d+)?s\b")


def _command_paths(
    group: click.Group, ctx: click.Context, prefix: str = ""
) -> dict[str, click.Command]:
    """Every command under ``group`` by its path (``remote list``), as ``list_commands`` names
    it and ``get_command`` returns it, recursing into each group (``PivotGroup`` loads its
    commands lazily, so ``cli.cli.commands`` is empty)."""
    found = dict[str, click.Command]()
    for name in group.list_commands(ctx):
        command = group.get_command(ctx, name)
        path = f"{prefix} {name}".lstrip()
        assert command is not None, f"{path} is listed, but get_command returns nothing"
        found[path] = command
        if isinstance(command, click.Group):
            found.update(
                _command_paths(command, click.Context(command, parent=ctx, info_name=name), path)
            )
    return found


def _takes_the_option(command: click.Command) -> bool:
    return any("--remote-run-cache" in param.opts for param in command.params)


def test_every_command_is_classed_for_the_remote_run_cache() -> None:
    """Table H: every command and subcommand `pivot` has is in one of Table H's two lists, by
    its path, and each list names only commands it has. Each command of the first list takes
    ``--remote-run-cache`` (no command does at v0.11.3), and no command of the second does.

    `pivot repro` refuses the option with --watch, --serve and --tui
    (``test_remote_run_cache_options.test_repro_refuses_remote_options_in_watch_serve_and_tui``).
    """
    commands = _command_paths(cli.cli, click.Context(cli.cli, info_name="pivot"))
    classed = {*_TAKE_THE_OPTION, *_NEVER_TOUCH_A_ROW}

    assert sorted(set(commands) - classed) == [], "commands in neither list"
    assert sorted(classed - set(commands)) == [], "listed commands pivot does not have"
    assert {path: _takes_the_option(command) for path, command in commands.items()} == {
        **dict.fromkeys(_NEVER_TOUCH_A_ROW, False),
        **dict.fromkeys(_TAKE_THE_OPTION, True),
    }


@pytest.fixture
def bucket(
    moto_services: dict[str, str], monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> buckets.S3Bucket:
    """A fresh bucket on the in-process moto server (``buckets.reached_s3_bucket``), as the
    remote ``s3://<bucket>/cache``. HOME is a directory of the test's own, so no user config
    turns ``remote.run_cache`` on."""
    made = buckets.reached_s3_bucket(moto_services["s3"], monkeypatch)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    return made


def _ok(result: click.testing.Result) -> click.testing.Result:
    assert result.exit_code == 0, result.output
    return result


@contextlib.contextmanager
def _clone(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, bucket: buckets.S3Bucket
) -> Iterator[pathlib.Path]:
    """A clone of the chain project at a path of its own, the working directory while it is
    open: its pipeline.py, its input in.txt holding ``hello``, and its one remote, ``origin``,
    ``bucket``; no lock, cache or state. Every clone of a test logs its stage runs to one file
    (``tmp_path/stage-runs.log``), so all have the same run keys."""
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        (root / "pipeline.py").write_text(shared._pipeline(tmp_path / "stage-runs.log"))
        (root / "data" / "raw").mkdir(parents=True)
        (root / "data" / "raw" / "in.txt").write_text("hello\n")
        (root / ".pivot" / "config.yaml").write_text(
            yaml.safe_dump({"remotes": {"origin": bucket.remote.url}})
        )
        yield root


def _place_rows(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, bucket: buckets.S3Bucket
) -> dict[str, bytes]:
    """A valid row at each stage's current key: clone A runs the chain and sends its objects
    (`pivot push`), then each stage's local row is put on the remote at the stage's 64-hex run
    key, the bytes a push sends. Returns each row's object key and bytes."""
    placed = dict[str, bytes]()
    with _clone(runner, tmp_path, bucket) as root:
        ran = _ok(runner.invoke(cli.cli, ["repro", "--jsonl"]))
        _ok(runner.invoke(cli.cli, ["push"]))
        with state.StateDB(root / ".pivot", readonly=True) as db:
            local = dict(db.list_run_cache_rows())
        run_keys = helpers.run_keys(ran.stdout)
        for stage in shared._CHAIN:
            run_key = run_keys[stage]
            placed[keys.run_cache_key(shared._PREFIX, stage, run_key)] = local[
                f"{stage}:{run_key[:16]}"
            ]
    for name, body in placed.items():
        bucket.client.put_object(Bucket=bucket.name, Key=name, Body=body)
    return placed


def _normalized(text: str, root: pathlib.Path) -> str:
    """``text`` with the clone's path and each duration replaced: what one command prints
    differently in two clones."""
    return _DURATION.sub("<duration>", text.replace(str(root), "<clone>"))


def _project_files(root: pathlib.Path) -> dict[str, bytes]:
    """The clone's files and their bytes, by path: each outside ``.pivot`` (``__pycache__``
    and coverage's data files aside), each lock and listing (``.pivot/stages``) and each cache
    object (``.pivot/cache/files``). The rest of ``.pivot`` names this clone, its processes and
    its times (the cache's ids and locks, the StateDB's pages), which differ in any two clones;
    so do coverage's data files (``.coverage*``), which a run under ``--cov`` writes into the
    project from each pivot process."""
    held = dict[str, bytes]()
    for path in sorted(root.rglob("*")):
        parts = path.relative_to(root).parts
        if not path.is_file() or "__pycache__" in parts or path.name == ".pivot_cache.lock":
            continue
        if path.name == ".coverage" or path.name.startswith(".coverage."):
            continue
        if parts[0] == ".pivot" and parts[1] != "stages" and parts[1:3] != ("cache", "files"):
            continue
        held[path.relative_to(root).as_posix()] = path.read_bytes()
    return held


def _local_rows(root: pathlib.Path) -> dict[str, dict[str, object]]:
    """Each local run-cache row of the clone by its key (``<stage>:<16-hex key>``), without its
    run id, which each run makes its own; none when the clone has no StateDB."""
    if not (root / ".pivot" / "state.lmdb").exists():
        return {}
    with state.StateDB(root / ".pivot", readonly=True) as db:
        stored = db.list_run_cache_rows()
    rows = dict[str, dict[str, object]]()
    for name, body in stored:
        row: dict[str, object] = json.loads(body)
        del row["run_id"]
        rows[name] = row
    return rows


class _Outcome(NamedTuple):
    """What a command did in a clone."""

    exit_code: int
    stdout: str  # ``_normalized``
    stderr: str  # ``_normalized``
    ran: list[str]  # each stage function that ran in the clone, in order
    files: dict[str, bytes]  # ``_project_files`` after it
    local_rows: dict[str, dict[str, object]]  # ``_local_rows`` after it
    remote: dict[str, bytes]  # every object on the remote after it, by its key


def _run_form(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: buckets.S3Bucket,
    before: tuple[tuple[str, ...], ...],
    argv: tuple[str, ...],
) -> _Outcome:
    """In a fresh clone, run each command of ``before`` (each must exit 0), then ``argv``."""
    log = tmp_path / "stage-runs.log"
    logged = len(shared._ran(log))
    with _clone(runner, tmp_path, bucket) as root:
        for earlier in before:
            _ok(runner.invoke(cli.cli, list(earlier)))
        result = runner.invoke(cli.cli, list(argv))
        files = _project_files(root)
        local_rows = _local_rows(root)
    remote = {name: shared._bucket_read(bucket, name) for name in shared._bucket_keys(bucket, "")}
    return _Outcome(
        result.exit_code,
        _normalized(result.stdout, root),
        _normalized(result.stderr, root),
        shared._ran(log)[logged:],
        files,
        local_rows,
        remote,
    )


@pytest.mark.parametrize(("before", "argv"), _OPTION_OFF_FORMS)
def test_without_the_option_no_command_touches_a_remote_row(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: buckets.S3Bucket,
    before: tuple[tuple[str, ...], ...],
    argv: tuple[str, ...],
) -> None:
    """Table H: the remote holds a valid row at each stage's current key (with the option,
    `pivot status --remote-run-cache` takes each). Each form of a command that takes the option,
    run without it (``remote.run_cache`` unset) in a fresh clone, with the backend's row calls
    (``S3Remote.get_run_cache_entry``, ``get_run_cache_body``, ``put_run_cache_entry``,
    ``replace_run_cache_entry``) patched to raise, exits 0 and ends as the same form ends in a
    fresh clone once the rows are gone: the same exit code and output, the same stage runs,
    files and local rows, and the remote the same but for the rows, which stay as placed. No row
    call was made. The JSONL schema version stays 4, its value on main (``cli/_run_common.py``).

    The patch reaches this process alone; a worker that read a row would restore its stage
    instead of running it, which the stage runs and the output would show."""
    placed = _place_rows(runner, tmp_path, bucket)
    with _clone(runner, tmp_path, bucket):
        walked = _ok(runner.invoke(cli.cli, ["status", "--json", "--remote-run-cache"]))
    assert json.loads(walked.stdout)["stages"] == [
        {
            "name": stage,
            "status": "cached",
            "reason": "remote run cache",
            "upstream_stale": [],
            "outcome": "run_cache",
            "run_key": next(
                name.rsplit("/", 1)[-1].removesuffix(".json")
                for name in placed
                if f"/ac/{stage}/" in name
            ),
            "source": "remote",
        }
        for stage in shared._CHAIN
    ], "each row placed is valid at its stage's current key"

    with contextlib.ExitStack() as patches:
        raising = [
            patches.enter_context(
                mock.patch.object(
                    storage.S3Remote, name, side_effect=AssertionError(f"{name} was called")
                )
            )
            for name in _ROW_CALLS
        ]
        with_rows = _run_form(runner, tmp_path, bucket, before, argv)
    for name in placed:
        bucket.client.delete_object(Bucket=bucket.name, Key=name)
    without_rows = _run_form(runner, tmp_path, bucket, before, argv)

    assert [patched.call_args_list for patched in raising] == [[] for _ in _ROW_CALLS]
    assert with_rows.exit_code == 0, with_rows.stdout + with_rows.stderr
    assert with_rows._replace(remote={}) == without_rows._replace(remote={})
    assert with_rows.remote == {**without_rows.remote, **placed}
    assert _run_common.JSONL_SCHEMA_VERSION == 4
