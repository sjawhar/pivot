from __future__ import annotations

import contextlib
import dataclasses
import errno
import functools
import json
import os
import re
import signal
import stat
import subprocess
from typing import TYPE_CHECKING, cast

import anyio
import anyio.to_thread
import pytest

from pivot import types
from tests import helpers
from tests.integration import serve_test_support
from tests.integration import test_rpc_runs_and_reloads as rpc_tests

if TYPE_CHECKING:
    import pathlib
    from collections.abc import AsyncIterator, Awaitable, Callable

# Each test runs `pivot repro --watch --serve`, which starts a server and worker processes: CI
# only.

_TIMEOUT = rpc_tests._RUN_TIMEOUT

# How long the session must stay up after the edit a refusal answers, in seconds
_ALIVE_S = 5

# The error of a refused read is the read's own words: matched whole, or by its start where the
# rest is the YAML parser's or the model's
_WHOLE = ""
_STARTS = ".+"

_NOT_ROOT = pytest.mark.skipif(os.geteuid() == 0, reason="root reads and writes mode-0 paths")


# p/first, p/second and p/after run one after another on data/raw/input.txt. The stage named
# HOLD_STAGE writes REACHED and waits while the file HOLD exists. The project module reload_gate
# waits while IMPORT_HOLD exists when it is imported, in the reload's import and in a worker.
_SOURCE = """\
import pathlib
import time

import reload_gate

from pivot import Pipeline, stage

HOLD = {hold!r}
REACHED = {reached!r}
HOLD_STAGE = {hold_stage!r}


def wait_for_test(name: str) -> None:
    if name != HOLD_STAGE or not pathlib.Path(HOLD).exists():
        return
    pathlib.Path(REACHED).write_text(name)
    deadline = time.monotonic() + 60
    while pathlib.Path(HOLD).exists():
        if time.monotonic() > deadline:
            raise RuntimeError("the stage hold was never released")
        time.sleep(0.01)


@stage
def first(text: str) -> str:
    wait_for_test("first")
    return {version!r} + text


@stage
def second(text: str) -> str:
    wait_for_test("second")
    return text + "-second"


@stage
def after(text: str) -> str:
    return text + "-after"


with Pipeline("p") as pipeline:
    after(second(first(pipeline.input("input.txt"))))
"""


_GATE = """\
import pathlib
import time

HOLD = pathlib.Path({hold!r})
if HOLD.exists():
    pathlib.Path({reached!r}).write_text("import")
    deadline = time.monotonic() + 60
    while HOLD.exists():
        if time.monotonic() > deadline:
            raise RuntimeError("the import hold was never released")
        time.sleep(0.01)
"""


# Loaded through PYTHONPATH by the `pivot` process alone (it takes the variable out of the
# environment its workers inherit): appends each event the file watcher sent the engine, after
# the send, to the file the variable names. The events still come from the real watcher.
_DELIVERY_HOOK = """\
import json
import os

_delivered = os.environ.pop("PIVOT_TEST_DELIVERED", None)
if _delivered is not None:
    from pivot.engine import sources as _sources

    _original_run = _sources.FilesystemSource.run

    class _ObservedSend:
        def __init__(self, inner):
            self._inner = inner

        async def send(self, event):
            await self._inner.send(event)
            with open(_delivered, "a") as output:
                output.write(json.dumps(event) + "\\n")

    async def _observed_run(self, send):
        return await _original_run(self, _ObservedSend(send))

    _sources.FilesystemSource.run = _observed_run
"""


# How the refusal of `core.max_workers: not-a-number` in the project config starts, with
# ``{file}`` for the config's path
_MAX_WORKERS_REFUSED = "Invalid config core.max_workers in {file}: "


@dataclasses.dataclass
class _Session:
    """A running `pivot repro --watch --serve` of the project at ``root``, and a client of it."""

    root: pathlib.Path
    scratch: pathlib.Path
    home: pathlib.Path
    proc: subprocess.Popen[bytes]
    stderr: pathlib.Path
    delivered: pathlib.Path
    client: serve_test_support.Connection
    events: rpc_tests._Events

    @property
    def config(self) -> pathlib.Path:
        return self.root / ".pivot" / "config.yaml"

    @property
    def global_config(self) -> pathlib.Path:
        return self.home / ".config" / "pivot" / "config.yaml"

    def source(self, version: str, hold_stage: str = "first") -> str:
        return _helper_source(self.scratch, version, hold_stage)

    async def wait(self, predicate: Callable[[], bool]) -> None:
        with anyio.fail_after(_TIMEOUT):
            while not predicate():
                assert self.proc.poll() is None, self.stderr.read_text()
                await anyio.sleep(0.02)

    def deliveries(self) -> list[list[str]]:
        """The paths of each event the watcher sent the engine so far."""
        if not self.delivered.exists():
            return []
        return [
            cast("list[str]", json.loads(line)["paths"])
            for line in self.delivered.read_text().splitlines()
        ]

    async def watching(self) -> None:
        """Wait until the watcher reports a change, so it reports the next edit too."""
        probe = self.root / "watch-ready.txt"
        start = len(self.deliveries())
        with anyio.fail_after(_TIMEOUT):
            while not any(str(probe) in paths for paths in self.deliveries()[start:]):
                assert self.proc.poll() is None, self.stderr.read_text()
                helpers.publish_file(probe, str(start), staging=self.scratch)
                await anyio.sleep(0.1)

    async def publish(self, path: pathlib.Path, content: bytes, mode: int = 0o644) -> None:
        """Replace ``path`` with ``content`` and ``mode`` in one rename once the watcher runs,
        and wait until the watcher reported it."""
        await self.watching()
        start = len(self.deliveries())
        staged = self.scratch / f"{path.name}.next"
        staged.write_bytes(content)
        staged.chmod(mode)
        os.replace(staged, path)
        await self.wait(lambda: any(str(path) in paths for paths in self.deliveries()[start:]))

    async def rejected(self, expected: str, rest: str, start: int) -> int:
        """The index of the reload event at or after ``start`` whose error is the read's words:
        ``expected`` then ``rest``. No stage starts after it, ``status`` answers, stderr holds
        ``Pipeline invalid``, and the session is up ``_ALIVE_S`` after it."""
        index = await self.events.wait_for(
            lambda event: event["type"] == "pipeline_reloaded"
            and event["run_id"] == ""
            and event["error"] is not None,
            start=start,
        )
        error = cast("str", self.events.events[index]["error"])
        assert re.fullmatch(re.escape(expected) + rest, error, re.DOTALL), error
        await anyio.sleep(_ALIVE_S)
        assert self.proc.poll() is None, self.stderr.read_text()
        assert await rpc_tests._helper_status(self.client) == serve_test_support.IDLE_STATUS
        await self.events.poll()
        assert rpc_tests._helper_started(self.events.events[index + 1 :]) == [], (
            f"a stage started after the rejected reload: {self.events.events[index + 1 :]}"
        )
        assert "Pipeline invalid" in self.stderr.read_text(), self.stderr.read_text()
        return index


def _helper_source(scratch: pathlib.Path, version: str, hold_stage: str) -> str:
    return _SOURCE.format(
        hold=str(scratch / "stage.hold"),
        reached=str(scratch / "stage.reached"),
        hold_stage=hold_stage,
        version=version,
    )


@contextlib.asynccontextmanager
async def _helper_session(
    tmp_path: pathlib.Path,
    *,
    state: str = ".pivot",
    hold_stage: str = "first",
    cache_dir: pathlib.Path | None = None,
) -> AsyncIterator[_Session]:
    """`pivot repro --watch --serve` of a project with one worker, its state in ``state``, the
    stage hold on ``hold_stage`` and ``PIVOT_CACHE_DIR`` set to ``cache_dir`` when given, once
    its startup run has ended and its watcher runs. It stops on SIGINT when the block ends."""
    scratch = tmp_path.resolve()
    root = scratch / "project"
    home = scratch / "home"
    (root / ".pivot").mkdir(parents=True)
    (root / ".git").mkdir()
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "input.txt").write_text("input")
    (root / "occupied").write_text("not a directory")
    (root / ".pivot" / "config.yaml").write_text(
        f"core:\n  max_workers: 1\n  state_dir: {state}\nwatch:\n  debounce: 50\n"
    )
    (root / "pipeline.py").write_text(_helper_source(scratch, "v1-", hold_stage))
    (root / "reload_gate.py").write_text(
        _GATE.format(hold=str(scratch / "import.hold"), reached=str(scratch / "import.reached"))
    )
    hook = scratch / "hook"
    hook.mkdir()
    (hook / "sitecustomize.py").write_text(_DELIVERY_HOOK)
    delivered = scratch / "delivered.jsonl"
    stderr = scratch / "stderr.log"
    extra = {"PYTHONPATH": str(hook), "PIVOT_TEST_DELIVERED": str(delivered)}
    if cache_dir is not None:
        extra["PIVOT_CACHE_DIR"] = str(cache_dir)
    with (scratch / "stdout.log").open("wb") as stdout, stderr.open("wb") as errors:
        proc = subprocess.Popen(
            [helpers.PIVOT, "repro", "--watch", "--serve"],
            cwd=root,
            env=helpers.cli_env(home, **extra),
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=errors,
        )
    socket = root / state / "agent.sock"
    try:
        with anyio.fail_after(_TIMEOUT):
            while not socket.exists():
                assert proc.poll() is None, stderr.read_text()
                await anyio.sleep(0.02)
            # The path can exist after bind() but before listen().
            await helpers.wait_for_socket(socket, timeout=_TIMEOUT)
        async with (
            await serve_test_support.Connection.open(socket) as client,
            await serve_test_support.Connection.open(socket) as poller,
        ):
            events = rpc_tests._Events(poller)
            await events.wait_for(rpc_tests._helper_is("engine_state_changed", state="idle"))
            session = _Session(root, scratch, home, proc, stderr, delivered, client, events)
            await session.watching()
            yield session
    finally:
        (scratch / "stage.hold").unlink(missing_ok=True)
        (scratch / "import.hold").unlink(missing_ok=True)
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            try:
                await anyio.to_thread.run_sync(functools.partial(proc.wait, timeout=20))
            except subprocess.TimeoutExpired:
                proc.kill()
                await anyio.to_thread.run_sync(proc.wait)


# =============================================================================
# A refused config rejects the reload, and the session keeps its last good config
# =============================================================================


async def _helper_publish_project(content: bytes, mode: int, session: _Session) -> None:
    await session.publish(session.config, content, mode)


async def _helper_publish_global_then_edit(content: bytes, session: _Session) -> None:
    """A refused global file (outside the watched project), then an edit of pipeline.py."""
    session.global_config.parent.mkdir(parents=True)
    session.global_config.write_bytes(content)
    await session.publish(session.root / "pipeline.py", session.source("edited-").encode())


async def _helper_publish_beside_legacy_state(content: bytes, session: _Session) -> None:
    """A config whose ``core.state_dir`` names ``legacy``: a 0.5.2 run's writable database and
    locks in a directory this process cannot write."""
    legacy = session.root / "legacy"
    (legacy / "state.lmdb").mkdir(parents=True)
    (legacy / "locks").mkdir()
    legacy.chmod(0o555)
    await session.publish(session.config, content)


def _helper_project_candidate(
    content: bytes, mode: int = 0o644
) -> Callable[[_Session], Awaitable[None]]:
    return functools.partial(_helper_publish_project, content, mode)


async def _helper_refused(
    publish: Callable[[_Session], Awaitable[None]], expected: str, rest: str, session: _Session
) -> None:
    """The candidate ``publish`` makes rejects the reload with the read's words: ``expected``
    (with ``{root}``, ``{file}`` and ``{global_file}``), then ``rest``."""
    await session.events.poll()
    start = len(session.events.events)
    await publish(session)
    await session.rejected(
        expected.format(root=session.root, file=session.config, global_file=session.global_config),
        rest,
        start,
    )


async def _helper_refused_then_good(session: _Session) -> None:
    """After a refused file, a good one reloads with no error, and the run after it takes the
    new config: its state directory ``accepted``."""
    await session.events.poll()
    start = len(session.events.events)
    await session.publish(session.config, b"core:\n  max_workers: not-a-number\n")
    refused = await session.rejected(
        _MAX_WORKERS_REFUSED.format(file=session.config), _STARTS, start
    )
    await session.publish(session.config, b"core:\n  max_workers: 1\n  state_dir: accepted\n")
    accepted = await session.events.wait_for(
        rpc_tests._helper_is("pipeline_reloaded", run_id="", error=None), start=refused + 1
    )
    await session.events.wait_for_run(start=accepted)

    assert session.proc.poll() is None, session.stderr.read_text()
    assert (session.root / "accepted").is_dir(), "the run did not take the new config"


async def _helper_falls_back(
    publish: Callable[[_Session], Awaitable[None]], warning: str, session: _Session
) -> None:
    """The candidate ``publish`` makes keeps the state in .pivot: its reload has no error, the
    one ``warning`` (with ``{root}`` and ``{file}``) is logged once, and the re-run of a later
    edit writes its locks in .pivot."""
    lock = session.root / ".pivot" / "stages" / "p" / "first.lock"
    locked = lock.read_text()
    await session.events.poll()
    start = len(session.events.events)
    await publish(session)
    accepted = await session.events.wait_for(
        rpc_tests._helper_is("pipeline_reloaded", run_id="", error=None), start=start
    )
    await session.events.wait_for_run(start=accepted)
    await session.publish(session.root / "pipeline.py", session.source("again-").encode())
    again = await session.events.wait_for(
        rpc_tests._helper_is("pipeline_reloaded", run_id="", error=None), start=accepted + 1
    )
    await session.events.wait_for_run(start=again)
    expected = warning.format(root=session.root, file=session.config)

    assert session.proc.poll() is None, session.stderr.read_text()
    assert session.stderr.read_text().count(expected) == 1, session.stderr.read_text()
    assert lock.read_text() != locked, "the re-run kept its state elsewhere than .pivot"


_CONFIG_CASES = [
    pytest.param(
        functools.partial(
            _helper_refused, _helper_project_candidate(b"\xff"), "{file} is not valid UTF-8", _WHOLE
        ),
        id="not-utf8",
    ),
    pytest.param(
        functools.partial(
            _helper_refused,
            _helper_project_candidate(b"core: [\n"),
            "Invalid YAML in {file}: ",
            _STARTS,
        ),
        id="bad-yaml",
    ),
    pytest.param(
        functools.partial(
            _helper_refused,
            _helper_project_candidate(b"core:\n  max_workers: not-a-number\n"),
            _MAX_WORKERS_REFUSED,
            _STARTS,
        ),
        id="max-workers",
    ),
    pytest.param(
        functools.partial(
            _helper_refused,
            _helper_project_candidate(b"- core\n"),
            "Invalid config in {file}: its top level is not a mapping",
            _WHOLE,
        ),
        id="top-level-list",
    ),
    pytest.param(
        functools.partial(
            _helper_refused,
            _helper_project_candidate(b"core: {}\n", 0),
            "Permission denied reading {file}",
            _WHOLE,
        ),
        marks=_NOT_ROOT,
        id="unreadable",
    ),
    pytest.param(
        functools.partial(
            _helper_refused,
            _helper_project_candidate(b"core:\n  state_dir: 5\n"),
            "Invalid config core.state_dir in {file}: ",
            _STARTS,
        ),
        id="state-dir-int",
    ),
    pytest.param(
        functools.partial(
            _helper_refused,
            _helper_project_candidate(b"core:\n  state_dir: occupied\n"),
            "core.state_dir must be a directory: {root}/occupied (core.state_dir in {file})",
            _WHOLE,
        ),
        id="state-dir-file",
    ),
    pytest.param(
        functools.partial(
            _helper_refused,
            _helper_project_candidate(b'core:\n  state_dir: "bad\\0path"\n'),
            "core.state_dir holds a NUL byte, which no path can: '{root}/bad\\x00path' "
            + "(core.state_dir in {file})",
            _WHOLE,
        ),
        id="state-dir-nul",
    ),
    pytest.param(
        functools.partial(
            _helper_falls_back,
            functools.partial(
                _helper_publish_beside_legacy_state,
                b"core:\n  max_workers: 1\n  state_dir: legacy\n",
            ),
            "core.state_dir is not a writable, searchable directory: {root}/legacy "
            + "(core.state_dir in {file}). The state directory cannot be used; "
            + "Pivot uses the default .pivot.",
        ),
        marks=_NOT_ROOT,
        id="fallback-052",
    ),
    pytest.param(
        functools.partial(
            _helper_refused,
            functools.partial(_helper_publish_global_then_edit, b"core: [\n"),
            "Invalid YAML in {global_file}: ",
            _STARTS,
        ),
        id="global-file",
    ),
    pytest.param(_helper_refused_then_good, id="good-after-refused"),
    pytest.param(
        functools.partial(
            _helper_falls_back,
            _helper_project_candidate(b"core:\n  max_workers: 1\n  state_dir: ''\n"),
            "core.state_dir in {file} must be a path. The state directory is unknown; "
            + "Pivot uses the default .pivot.",
        ),
        id="state-dir-empty",
    ),
]


@pytest.mark.anyio
@pytest.mark.parametrize("case", _CONFIG_CASES)
async def test_a_refused_config_rejects_the_reload_and_the_server_keeps_answering(
    tmp_path: pathlib.Path, case: Callable[[_Session], Awaitable[None]]
) -> None:
    """A config file the read refuses, project or global, rejects the reload with the read's
    words naming the file: no stage starts, ``status`` answers, and the session stays up; a
    good file after it reloads and runs with the new config. A config whose state directory
    falls back to .pivot (a 0.5.2 directory, or an empty value) reloads and warns once."""
    async with _helper_session(tmp_path) as session:
        await case(session)


def _helper_project_config_directory_target(session: _Session) -> pathlib.Path:
    return session.config


def _helper_global_config_directory_target(session: _Session) -> pathlib.Path:
    session.global_config.parent.mkdir(parents=True)
    session.global_config.write_text("core:\n  max_workers: 1\n")
    return session.global_config


@pytest.mark.anyio
@_NOT_ROOT
@pytest.mark.parametrize(
    "prepare",
    [
        pytest.param(
            _helper_project_config_directory_target,
            id="project-dir-unsearchable",
        ),
        pytest.param(
            _helper_global_config_directory_target,
            id="global-dir-unsearchable",
        ),
    ],
)
async def test_unsearchable_config_directory_rejects_reload_and_recovers(
    tmp_path: pathlib.Path, prepare: Callable[[_Session], pathlib.Path]
) -> None:
    """An unsearchable config directory refuses reloads until its permissions are restored."""
    async with _helper_session(tmp_path, state="state") as session:
        lock = session.root / "state" / "stages" / "p" / "first.lock"
        locked_before = lock.read_text()
        target = prepare(session)
        parent = target.parent
        orig_mode = stat.S_IMODE(parent.stat().st_mode)
        try:
            parent.chmod(0)
            await session.events.poll()
            start = len(session.events.events)
            await session.publish(session.root / "pipeline.py", session.source("v1-").encode())
            expected = f"Permission denied reading {target}"
            refused = await session.rejected(expected, _WHOLE, start)
            run_reply = await rpc_tests._helper_call(session.client, "run", {"return_run_id": True})

            assert run_reply == {
                "jsonrpc": "2.0",
                "error": {
                    "code": -32003,
                    "message": f"Pipeline invalid - waiting for fix: {expected}",
                },
                "id": "run",
            }, run_reply

            explain_reply = await rpc_tests._helper_call(
                session.client, "explain", {"stage": "p/first"}
            )

            assert "error" not in explain_reply, explain_reply
            result = cast("dict[str, object]", explain_reply["result"])
            assert (result["stage_name"], result["will_run"]) == ("p/first", False), result
            assert "Pivot uses the default .pivot." not in session.stderr.read_text()
            assert lock.read_text() == locked_before
        finally:
            parent.chmod(orig_mode)

        await session.publish(session.root / "pipeline.py", session.source("recovered-").encode())
        accepted = await session.events.wait_for(
            rpc_tests._helper_is("pipeline_reloaded", run_id="", error=None), start=refused + 1
        )
        await session.events.wait_for_run(start=accepted)

        assert session.proc.poll() is None, session.stderr.read_text()
        assert lock.read_text() != locked_before


@pytest.mark.anyio
@pytest.mark.parametrize(
    "prepare",
    [
        pytest.param(_helper_project_config_directory_target, id="project-symlink-loop"),
        pytest.param(_helper_global_config_directory_target, id="global-symlink-loop"),
    ],
)
async def test_symlink_loop_config_rejects_reload_and_recovers(
    tmp_path: pathlib.Path, prepare: Callable[[_Session], pathlib.Path]
) -> None:
    """A real config symlink loop rejects reloads without losing the last good state or cache."""
    async with _helper_session(tmp_path, state="state") as session:
        lock = session.root / "state" / "stages" / "p" / "first.lock"
        locked_before = lock.read_text()
        cache = session.root / "state" / "cache" / "files"
        cached_before = {
            path.relative_to(cache): path.read_bytes()
            for path in cache.rglob("*")
            if path.is_file()
        }
        assert cached_before, "the startup run wrote no cache objects"
        target = prepare(session)
        await session.watching()
        await session.events.poll()
        start = len(session.events.events)
        staged = session.scratch / "config.loop"
        staged.symlink_to(target.name)
        os.replace(staged, target)
        helpers.publish_file(
            session.root / "pipeline.py", session.source("v1-"), staging=session.scratch
        )
        refused = await session.events.wait_for(
            rpc_tests._helper_is("pipeline_reloaded", run_id=""), start=start
        )
        error = session.events.events[refused]["error"]
        expected = f"Error reading {target}: "

        assert isinstance(error, str), session.events.events[refused]
        assert re.fullmatch(re.escape(expected) + _STARTS, error, re.DOTALL), error

        await session.rejected(expected, _STARTS, start)
        run_reply = await rpc_tests._helper_call(session.client, "run", {"return_run_id": True})

        assert run_reply == {
            "jsonrpc": "2.0",
            "error": {"code": -32003, "message": f"Pipeline invalid - waiting for fix: {error}"},
            "id": "run",
        }, run_reply

        explain_reply = await rpc_tests._helper_call(
            session.client, "explain", {"stage": "p/first"}
        )

        assert "error" not in explain_reply, explain_reply
        result = cast("dict[str, object]", explain_reply["result"])
        assert (result["stage_name"], result["will_run"]) == ("p/first", False), result
        assert rpc_tests._helper_started(session.events.events[start:]) == []
        assert lock.read_text() == locked_before
        assert {
            path.relative_to(cache): path.read_bytes()
            for path in cache.rglob("*")
            if path.is_file()
        } == cached_before
        assert not (session.root / ".pivot" / "cache").exists()
        assert not (session.root / ".pivot" / "stages").exists()
        assert "Pivot uses the default .pivot." not in session.stderr.read_text()

        await session.watching()
        await session.events.poll()
        recovery_start = len(session.events.events)
        delivery_start = len(session.deliveries())
        helpers.publish_file(
            target,
            "core:\n  max_workers: 1\n  state_dir: state\nwatch:\n  debounce: 50\n",
            staging=session.scratch,
        )
        pipeline = session.root / "pipeline.py"
        helpers.publish_file(pipeline, session.source("recovered-"), staging=session.scratch)
        await session.wait(
            lambda: any(str(pipeline) in paths for paths in session.deliveries()[delivery_start:])
        )
        accepted = await session.events.wait_for(
            lambda event: event["type"] == "pipeline_reloaded"
            and event["run_id"] == ""
            and event["error"] is None
            and "p/first" in cast("list[str]", event["stages_modified"]),
            start=recovery_start,
        )
        active, ended = await session.events.wait_for_run(start=accepted)

        assert rpc_tests._helper_started(session.events.events[active : ended + 1]) == [
            "p/first",
            "p/second",
            "p/after",
        ]
        assert session.proc.poll() is None, session.stderr.read_text()
        assert await rpc_tests._helper_status(session.client) == serve_test_support.IDLE_STATUS
        assert lock.read_text() != locked_before
        assert cache.is_dir()
        assert not (session.root / ".pivot" / "cache").exists()
        assert not (session.root / ".pivot" / "stages").exists()


# =============================================================================
# A config refused during a run, or after the reload's check
# =============================================================================


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("hold_stage", "started", "status", "reason_names_the_refusal"),
    [
        pytest.param("first", ["p/first"], types.StageStatus.FAILED, True, id="fresh-worker"),
        pytest.param(
            "second",
            ["p/first", "p/second", "p/after"],
            types.StageStatus.RAN,
            False,
            id="warm-worker",
        ),
    ],
)
async def test_a_config_refused_during_a_run_fails_only_a_fresh_read(
    tmp_path: pathlib.Path,
    hold_stage: str,
    started: list[str],
    status: types.StageStatus,
    reason_names_the_refusal: bool,
) -> None:
    """The reload of an edit replaces the one worker. Its re-run holds ``hold_stage`` while the
    config is refused. A worker that reads the config for the first time at that stage's output
    fails it with the refusal (and fail-fast starts no other stage); a worker that read it for
    an earlier stage completes it. The reload of the config edit, deferred to the run's end, is
    then rejected, and the session stays up."""
    async with _helper_session(tmp_path, hold_stage=hold_stage) as session:
        await session.events.poll()
        start = len(session.events.events)
        hold = session.scratch / "stage.hold"
        hold.touch()
        try:
            await session.publish(
                session.root / "pipeline.py", session.source("v2-", hold_stage).encode()
            )
            await session.wait((session.scratch / "stage.reached").exists)
            await session.publish(session.config, b"core:\n  max_workers: not-a-number\n")
            await session.wait(lambda: "deferring reload" in session.stderr.read_text())
        finally:
            hold.unlink(missing_ok=True)
        completed = await session.events.wait_for(
            rpc_tests._helper_is("stage_completed", stage=f"p/{hold_stage}"), start=start
        )
        refusal = _MAX_WORKERS_REFUSED.format(file=session.config)
        outcome = session.events.events[completed]
        rejected = await session.rejected(refusal, _STARTS, completed + 1)

    assert outcome["status"] == status, outcome
    assert rpc_tests._helper_started(session.events.events[start:rejected]) == started
    assert (refusal in cast("str", outcome["reason"])) is reason_names_the_refusal, outcome


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("state", "candidate", "expected", "started", "errors"),
    [
        pytest.param(
            ".pivot",
            b"core: [\n",
            "Invalid YAML in {file}: ",
            ["p/first", "p/second", "p/after"],
            [],
            id="bad-yaml-pivot",
        ),
        pytest.param(
            "state",
            b"core: [\n",
            "Invalid YAML in {file}: ",
            [],
            [
                "Pipeline 'p' was loaded when the project at {root} kept its state in "
                + "{root}/state, and its core.state_dir now names {root}/.pivot: its runs would "
                + "record their stages where no `pivot gc` reads them. Save .pivot/config.yaml "
                + "or pipeline.py to reload the pipeline, or start the session again"
            ],
            id="bad-yaml-state",
        ),
        pytest.param(
            "state",
            b"core:\n  state_dir: state\n  max_workers: not-a-number\n",
            _MAX_WORKERS_REFUSED,
            ["p/first", "p/second", "p/after"],
            [],
            id="max-workers-state",
        ),
    ],
)
async def test_a_config_refused_after_the_reload_check(
    tmp_path: pathlib.Path,
    state: str,
    candidate: bytes,
    expected: str,
    started: list[str],
    errors: list[str],
) -> None:
    """A reload passes the config check, then waits in its import while the config is refused.
    Its re-run runs with the config it checked, unless the state directory the run reads from
    the file no longer is the one the pipeline loaded with: then the run reports that and runs
    no stage. The reload of the config edit, deferred to that run's end, is rejected. The
    session's cache is ``PIVOT_CACHE_DIR``, so no worker reads the refused file."""
    async with _helper_session(
        tmp_path, state=state, cache_dir=tmp_path.resolve() / "cache"
    ) as session:
        await session.events.poll()
        start = len(session.events.events)
        import_hold = session.scratch / "import.hold"
        import_hold.touch()
        try:
            await session.publish(session.root / "pipeline.py", session.source("v2-").encode())
            await session.wait((session.scratch / "import.reached").exists)
            await session.publish(session.config, candidate)
        finally:
            import_hold.unlink(missing_ok=True)
        accepted = await session.events.wait_for(
            rpc_tests._helper_is("pipeline_reloaded", run_id="", error=None), start=start
        )
        active, _ = await session.events.wait_for_run(start=accepted)
        run_id = session.events.events[active]["run_id"]
        # A deferred reload reports its refusal before the idle event that ends this run.
        rejected = await session.rejected(expected.format(file=session.config), _STARTS, active + 1)

    run_events = [
        event for event in session.events.events[active:rejected] if event["run_id"] == run_id
    ]
    assert rpc_tests._helper_started(run_events) == started, run_events
    assert [event["error"] for event in run_events if event["type"] == "pipeline_reloaded"] == [
        error.format(root=session.root) for error in errors
    ], run_events


# =============================================================================
# While the config is refused
# =============================================================================


@pytest.mark.anyio
async def test_a_change_while_the_config_is_refused_runs_nothing(tmp_path: pathlib.Path) -> None:
    """While the config is refused, a data edit starts no stage and ``run`` gets -32003 with
    the pipeline error; the session stays up."""
    async with _helper_session(tmp_path) as session:
        await session.events.poll()
        start = len(session.events.events)
        await session.publish(session.config, b"core:\n  max_workers: not-a-number\n")
        rejected = await session.rejected(
            _MAX_WORKERS_REFUSED.format(file=session.config), _STARTS, start
        )
        error = session.events.events[rejected]["error"]
        await session.publish(session.root / "data" / "raw" / "input.txt", b"changed")
        reply = await rpc_tests._helper_call(session.client, "run", {"return_run_id": True})
        await anyio.sleep(_ALIVE_S)
        await session.events.poll()

        assert reply == {
            "jsonrpc": "2.0",
            "error": {"code": -32003, "message": f"Pipeline invalid - waiting for fix: {error}"},
            "id": "run",
        }, reply
        assert rpc_tests._helper_started(session.events.events[rejected + 1 :]) == []
        assert session.proc.poll() is None, session.stderr.read_text()
        assert await rpc_tests._helper_status(session.client) == serve_test_support.IDLE_STATUS


@pytest.mark.anyio
async def test_a_query_answers_from_the_last_good_config_while_the_config_is_refused(
    tmp_path: pathlib.Path,
) -> None:
    """While the config is refused, ``explain`` answers from the last good config, not with
    -32603: p/first, which the startup run left current, would not run."""
    async with _helper_session(tmp_path) as session:
        await session.events.poll()
        start = len(session.events.events)
        await session.publish(session.config, b"core:\n  max_workers: not-a-number\n")
        await session.rejected(_MAX_WORKERS_REFUSED.format(file=session.config), _STARTS, start)
        reply = await rpc_tests._helper_call(session.client, "explain", {"stage": "p/first"})

    assert "error" not in reply, reply
    result = cast("dict[str, object]", reply["result"])
    assert (result["stage_name"], result["will_run"]) == ("p/first", False), result


@pytest.mark.anyio
async def test_watch_ctrl_c_exits_while_a_config_read_hangs(tmp_path: pathlib.Path) -> None:
    """The config file becomes a FIFO whose writer sends nothing, so the reload's config read
    waits for good. ``status`` still answers, ``run`` gets -32004, and SIGINT ends the session
    with status 0 within 20 seconds."""
    writer: int | None = None
    async with _helper_session(tmp_path) as session:
        await session.watching()
        start = len(session.deliveries())
        fifo = session.scratch / "config.fifo"
        os.mkfifo(fifo)
        os.replace(fifo, session.config)
        try:
            await session.wait(
                lambda: any(str(session.config) in paths for paths in session.deliveries()[start:])
            )
            with anyio.fail_after(_TIMEOUT):
                while writer is None:
                    try:
                        writer = os.open(session.config, os.O_WRONLY | os.O_NONBLOCK)
                    except OSError as e:
                        # ENXIO: no reader has the FIFO open yet
                        assert e.errno == errno.ENXIO, e
                        assert session.proc.poll() is None, session.stderr.read_text()
                        await anyio.sleep(0.02)
            status = await rpc_tests._helper_status(session.client)
            refused = await rpc_tests._helper_call(session.client, "run", {})
            session.proc.send_signal(signal.SIGINT)
            exited = await anyio.to_thread.run_sync(
                functools.partial(session.proc.wait, timeout=20)
            )
        finally:
            if writer is not None:
                os.close(writer)

    assert status == serve_test_support.IDLE_STATUS, status
    assert cast("dict[str, object]", refused["error"])["code"] == -32004, refused
    assert exited == 0, session.stderr.read_text()
