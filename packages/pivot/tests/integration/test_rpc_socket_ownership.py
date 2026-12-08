from __future__ import annotations

import asyncio
import contextlib
import errno
import functools
import json
import os
import pathlib
import shutil
import signal
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import TYPE_CHECKING, cast

import anyio
import anyio.lowlevel
import pytest

import pivot_tui.run
from pivot import cli, compose, exceptions, project, unix_socket
from pivot.engine import agent_rpc, engine
from pivot.engine import types as engine_types
from pivot_tui.testing import socket_waits
from tests import helpers
from tests.conftest import send_rpc
from tests.integration import serve_test_support

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator
    from unittest import mock

    import click.testing
    from anyio.streams.memory import MemoryObjectSendStream
    from pytest_mock import MockerFixture


def _helper_listening_refusal(shown: str) -> str:
    """Why a new server does not start while a server answers on the socket that ``shown``
    names."""
    return f"A server already listens on {shown}. Stop it, or remove {shown} if no server runs."


@contextlib.contextmanager
def _helper_listener(socket_path: pathlib.Path, backlog: int = 1) -> Iterator[socket.socket]:
    """A socket that listens at ``socket_path`` and accepts nothing. A connect finishes in its
    backlog, so to a client it is a server that answers."""
    with socket.socket(socket.AF_UNIX) as listener:
        # Bound by its name from its directory: an address holds at most 108 bytes
        with contextlib.chdir(socket_path.parent):
            listener.bind(socket_path.name)
        listener.listen(backlog)
        yield listener


async def _helper_run_until_refused(
    source: agent_rpc.AgentRpcSource,
    send: MemoryObjectSendStream[engine_types.InputEvent],
    refusals: list[exceptions.PivotError],
) -> None:
    try:
        await source.run(send)
    except exceptions.PivotError as refusal:
        refusals.append(refusal)


async def _helper_refusal(socket_path: pathlib.Path) -> str:
    """Start a new server at ``socket_path`` and return why it refuses to start. Fails the test
    when the server starts instead, listening at the path."""
    send, engine_queue = anyio.create_memory_object_stream[engine_types.InputEvent](1)
    ready = threading.Event()
    source = agent_rpc.AgentRpcSource(socket_path=socket_path, ready=ready)
    refusals = list[exceptions.PivotError]()
    failures = list[str]()
    watchdog = asyncio.get_running_loop().call_later(8, _helper_rescue_startup, source, failures)
    try:
        async with send, engine_queue, anyio.create_task_group() as tg:
            tg.start_soon(_helper_run_until_refused, source, send, refusals)
            with anyio.fail_after(serve_test_support.TIMEOUT):
                while not refusals and not ready.is_set():
                    await anyio.sleep(0.01)
            tg.cancel_scope.cancel()
    finally:
        watchdog.cancel()
    assert not failures, failures
    assert not ready.is_set(), f"the new server took {socket_path} and listens on it"
    return str(refusals[0])


def _helper_record_connect_writer(
    original: Callable[..., None],
    waits: socket_waits.SocketWaits,
    fd: int | socket.socket,
    callback: Callable[..., object],
    *args: object,
) -> None:
    # anyio's startup connect registers Future.set_result outside its raw socket mixin.
    future = getattr(callback, "__self__", None)
    if isinstance(future, asyncio.Future):
        waits.record_wait(cast("asyncio.Future[object]", future), fd, "connect")
    original(fd, callback, *args)


@contextlib.contextmanager
def _helper_record_startup_waits(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[socket_waits.SocketWaits]:
    loop = asyncio.get_running_loop()
    with monkeypatch.context() as patch, socket_waits.record_socket_waits() as waits:
        patch.setattr(
            loop,
            "add_writer",
            functools.partial(_helper_record_connect_writer, loop.add_writer, waits),
        )
        yield waits


def _helper_stop_on_connect(
    raw: socket.socket,
    address: str,
    *,
    original: Callable[[socket.socket, str], None],
    scope: anyio.CancelScope,
    attempts: list[socket.socket],
) -> None:
    attempts.append(raw)
    scope.cancel()
    original(raw, address)


async def _helper_legacy_startup(
    socket_path: pathlib.Path, _send: MemoryObjectSendStream[engine_types.InputEvent]
) -> None:
    # Fault injection: put the removed pending-connect path back before startup's end task.
    async with await unix_socket.connect_unix(socket_path):
        pytest.fail("the planted connect unexpectedly passed the full backlog")


def _helper_rescue_startup(
    source: agent_rpc.AgentRpcSource,
    failures: list[str],
    listener: socket.socket | None = None,
) -> None:
    failures.append("the watchdog had to make startup's owned sockets ready")
    source._wake.set()
    for conn in source._open:
        unix_socket.end_waits(conn)
    if listener is not None:
        listener.setblocking(False)
        with contextlib.suppress(BlockingIOError):
            queued, _ = listener.accept()
            with queued:
                queued.shutdown(socket.SHUT_RDWR)


async def _helper_stop_during_startup(
    socket_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    startup: Callable[
        [pathlib.Path, MemoryObjectSendStream[engine_types.InputEvent]], Awaitable[None]
    ]
    | None = None,
) -> socket_waits.SocketWaits:
    with anyio.fail_after(10):
        ready = threading.Event()
        source = agent_rpc.AgentRpcSource(socket_path=socket_path, ready=ready)
        send, receive = anyio.create_memory_object_stream[engine_types.InputEvent](1)
        refusals = list[exceptions.PivotError]()
        attempts = list[socket.socket]()
        failures = list[str]()
        loop = asyncio.get_running_loop()
        with (
            _helper_listener(socket_path, backlog=0) as listener,
            socket.socket(socket.AF_UNIX) as filler,
        ):
            with contextlib.chdir(socket_path.parent):
                filler.connect(socket_path.name)
            inode = socket_path.lstat().st_ino
            watchdog = loop.call_later(8, _helper_rescue_startup, source, failures, listener)
            try:
                async with send, receive:
                    with (
                        monkeypatch.context() as patch,
                        _helper_record_startup_waits(monkeypatch) as waits,
                    ):
                        if startup is not None:
                            patch.setattr(source, "run", functools.partial(startup, socket_path))
                        with anyio.CancelScope() as scope:
                            patch.setattr(
                                socket.socket,
                                "connect",
                                functools.partialmethod(
                                    _helper_stop_on_connect,
                                    original=socket.socket.connect,
                                    scope=scope,
                                    attempts=attempts,
                                ),
                            )
                            await _helper_run_until_refused(source, send, refusals)
                        await anyio.lowlevel.checkpoint()
                        await anyio.lowlevel.checkpoint()
            finally:
                for probe in attempts:
                    probe.close()
                watchdog.cancel()
            assert socket_path.lstat().st_ino == inode, "startup replaced the occupied socket"
        assert len(attempts) == 1, "the stop must be requested by the actual ownership connect"
        if startup is None:
            assert [str(refusal) for refusal in refusals] == [
                _helper_listening_refusal(str(socket_path.relative_to(project.get_project_root())))
            ], "the stopped probe must still refuse the occupied path"
        assert not ready.is_set(), "a source stopped during its ownership probe published readiness"
        assert not failures, failures
        return waits


@pytest.mark.anyio
async def test_server_binds_where_no_file_stands(set_project_root: pathlib.Path) -> None:
    """Nothing at the socket path: the new server binds there and answers."""
    socket_path = set_project_root / serve_test_support.SOCKET
    helpers.occupy(socket_path, "nothing")

    async with (
        serve_test_support.serving(socket_path),
        await serve_test_support.Connection.open(socket_path) as connection,
    ):
        replies = await connection.replies_before_probe()
        mode = socket_path.lstat().st_mode

    assert replies == [], f"the new server answered the probe with {replies} first"
    assert stat.S_ISSOCK(mode), "the new server bound no socket at the path"


@pytest.mark.anyio
async def test_server_replaces_a_stale_socket_file(set_project_root: pathlib.Path) -> None:
    """A socket file on which nothing listens: the new server removes it, binds its own socket
    and answers. Nothing listens on the stale file, so a connection the probe answers reached
    the new socket (a new socket can take the stale one's inode number, so the test does not
    compare them)."""
    socket_path = set_project_root / serve_test_support.SOCKET
    helpers.occupy(socket_path, "socket")

    async with (
        serve_test_support.serving(socket_path),
        await serve_test_support.Connection.open(socket_path) as connection,
    ):
        replies = await connection.replies_before_probe()

    assert replies == [], f"the new server answered the probe with {replies} first"


@pytest.mark.skipif(os.geteuid() == 0, reason="root passes the socket's access check")
@pytest.mark.anyio
async def test_socket_that_refuses_access_stops_the_new_server(
    set_project_root: pathlib.Path,
) -> None:
    """A socket that refuses the connect for lack of access (mode 000) may belong to a server:
    the new server refuses to start, names the path and the error, and leaves the socket."""
    socket_path = set_project_root / serve_test_support.SOCKET

    with _helper_listener(socket_path):
        socket_path.chmod(0)
        inode = socket_path.lstat().st_ino
        message = await _helper_refusal(socket_path)
        kept = socket_path.lstat().st_ino

    assert ".pivot/agent.sock" in message, f"the refusal does not name the path: {message}"
    assert os.strerror(errno.EACCES) in message, f"the refusal does not name the error: {message}"
    assert kept == inode, "the new server replaced the socket it could not reach"


@pytest.mark.parametrize(
    "directory",
    [
        pytest.param(".pivot", id="project-path"),
        pytest.param("/".join(["nested-directory"] * 8), id="long-path"),
    ],
)
@pytest.mark.anyio
async def test_full_backlog_stops_the_new_server_without_a_socket_wait(
    set_project_root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, directory: str
) -> None:
    """A full listener is refused without a pending connect, and keeps its socket."""
    socket_path = set_project_root / directory / "agent.sock"
    socket_path.parent.mkdir(parents=True, exist_ok=True)

    with (
        anyio.fail_after(10),
        _helper_record_startup_waits(monkeypatch) as waits,
        _helper_listener(socket_path, backlog=0),
        socket.socket(socket.AF_UNIX) as filler,
    ):
        with contextlib.chdir(socket_path.parent):
            filler.connect(socket_path.name)  # the one connection a backlog of 0 holds
            with socket.socket(socket.AF_UNIX) as probe:
                probe.setblocking(False)
                with pytest.raises(BlockingIOError) as blocked:
                    probe.connect(socket_path.name)
                assert blocked.value.errno == errno.EAGAIN, (
                    "a full UNIX backlog must refuse a nonblocking connect with EAGAIN"
                )
        inode = socket_path.lstat().st_ino
        message = await _helper_refusal(socket_path)
        kept = socket_path.lstat().st_ino

    waits.assert_clean()
    assert message == _helper_listening_refusal(str(socket_path.relative_to(set_project_root)))
    assert kept == inode, "the new server replaced the socket of the listener"


@pytest.mark.anyio
async def test_stop_during_startup_cancels_no_connect_wait(
    set_project_root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    waits = await _helper_stop_during_startup(
        set_project_root / serve_test_support.SOCKET, monkeypatch
    )

    waits.assert_clean()


@pytest.mark.anyio
async def test_startup_detector_finds_a_planted_pending_connect(
    set_project_root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    waits = await _helper_stop_during_startup(
        set_project_root / serve_test_support.SOCKET, monkeypatch, _helper_legacy_startup
    )

    assert len(waits.cancelled_waits) == 1, "the planted pending connect escaped the detector"
    assert waits.cancelled_waits[0]["op"] == "connect", "the control must cancel the connect"
    # The planted cancellation can meet readiness and report one InvalidStateError.
    reports = waits.reports
    assert not reports or (
        len(reports) == 1 and isinstance(reports[0]["exception"], asyncio.InvalidStateError)
    ), reports
    with pytest.raises(AssertionError, match="cancelled socket waits:"):
        waits.assert_clean()


@pytest.mark.anyio
async def test_read_only_file_at_the_socket_path_is_replaced(
    set_project_root: pathlib.Path,
) -> None:
    """A read-only regular file refuses the connect for lack of access, yet is no socket: the
    new server removes it, binds and answers."""
    socket_path = set_project_root / serve_test_support.SOCKET
    helpers.occupy(socket_path, "regular_file")
    socket_path.chmod(0o400)

    async with (
        serve_test_support.serving(socket_path),
        await serve_test_support.Connection.open(socket_path) as connection,
    ):
        replies = await connection.replies_before_probe()
        mode = socket_path.lstat().st_mode

    assert replies == [], f"the new server answered the probe with {replies} first"
    assert stat.S_ISSOCK(mode), "the new server bound no socket at the path"


@pytest.mark.anyio
async def test_fifo_at_the_socket_path_is_replaced(set_project_root: pathlib.Path) -> None:
    """A FIFO at the socket path is no socket: the new server removes it, binds and answers."""
    socket_path = set_project_root / serve_test_support.SOCKET
    helpers.occupy(socket_path, "fifo")

    async with (
        serve_test_support.serving(socket_path),
        await serve_test_support.Connection.open(socket_path) as connection,
    ):
        replies = await connection.replies_before_probe()
        mode = socket_path.lstat().st_mode

    assert replies == [], f"the new server answered the probe with {replies} first"
    assert stat.S_ISSOCK(mode), "the new server bound no socket at the path"


@pytest.mark.anyio
async def test_dangling_link_at_the_socket_path_is_replaced(
    set_project_root: pathlib.Path,
) -> None:
    """A symbolic link to nothing at the socket path: the new server removes the link, binds at
    the path and answers, and creates nothing where the link led."""
    socket_path = set_project_root / serve_test_support.SOCKET
    helpers.occupy(socket_path, "dangling_symlink")

    async with (
        serve_test_support.serving(socket_path),
        await serve_test_support.Connection.open(socket_path) as connection,
    ):
        replies = await connection.replies_before_probe()
        mode = socket_path.lstat().st_mode

    assert replies == [], f"the new server answered the probe with {replies} first"
    assert stat.S_ISSOCK(mode), "the new server bound no socket at the path"
    assert not os.path.lexists(socket_path.parent / "nowhere"), (
        "the new server bound where the link led"
    )


@pytest.mark.anyio
async def test_directory_at_the_socket_path_stops_the_new_server(
    set_project_root: pathlib.Path,
) -> None:
    """A directory at the socket path: the new server refuses to start, says that a directory
    stands at the path, and leaves the directory."""
    socket_path = set_project_root / serve_test_support.SOCKET
    helpers.occupy(socket_path, "directory")

    message = await _helper_refusal(socket_path)

    assert ".pivot/agent.sock" in message, f"the refusal does not name the path: {message}"
    assert "directory" in message.lower(), f"the refusal does not name a directory: {message}"
    assert socket_path.is_dir(), "the new server removed the directory"


@pytest.mark.skipif(os.geteuid() == 0, reason="root removes a file from a read-only directory")
@pytest.mark.anyio
async def test_socket_path_that_cannot_be_removed_stops_the_new_server(
    set_project_root: pathlib.Path,
) -> None:
    """A stale socket in a directory the new server may not write: its removal fails, so the
    new server refuses to start and names the path and the error."""
    socket_path = set_project_root / serve_test_support.SOCKET
    helpers.occupy(socket_path, "socket")
    socket_path.parent.chmod(0o500)

    message = await _helper_refusal(socket_path)

    assert ".pivot/agent.sock" in message, f"the refusal does not name the path: {message}"
    assert os.strerror(errno.EACCES) in message, f"the refusal does not name the error: {message}"
    assert stat.S_ISSOCK(socket_path.lstat().st_mode), "the stale socket is gone"


@pytest.mark.anyio
async def test_other_connect_errors_stop_the_new_server(set_project_root: pathlib.Path) -> None:
    """A connect that fails for another reason, here a file where the socket's directory should
    be (``NotADirectoryError``): the new server refuses to start and names the error."""
    state_dir = set_project_root / "state"
    state_dir.write_text("a file, not a directory")
    socket_path = state_dir / "agent.sock"

    message = await _helper_refusal(socket_path)

    assert "state/agent.sock" in message, f"the refusal does not name the path: {message}"
    assert os.strerror(errno.ENOTDIR) in message, f"the refusal does not name the error: {message}"


@pytest.mark.anyio
async def test_refusal_names_an_outside_state_dir_by_its_absolute_path(
    tmp_path: pathlib.Path, mocker: MockerFixture
) -> None:
    """A socket outside the project (a state directory set elsewhere) is named by its absolute
    path when a server answers on it."""
    project_root = tmp_path / "project"
    (project_root / ".pivot").mkdir(parents=True)
    (project_root / ".git").mkdir()
    mocker.patch.object(project, "_project_root_cache", project_root)
    socket_path = tmp_path / "state" / "agent.sock"
    socket_path.parent.mkdir()

    with _helper_listener(socket_path):
        message = await _helper_refusal(socket_path)

    assert message == _helper_listening_refusal(str(socket_path))


# A pipeline whose one stage adds a line to the file LOG each time it runs
_RECORDING_PIPELINE = """\
import pathlib

from pivot.compose import Pipeline, stage


pipeline = Pipeline("test", root=pathlib.Path(__file__).parent)


@stage
def record() -> None:
    with pathlib.Path({log!r}).open("a") as log:
        log.write("ran\\n")


with pipeline:
    record()
"""


# Runs `pivot repro --watch --serve` in the project argv[1], as the console script does. When the
# command builds its engine, after its own check of the socket path, a listener takes the path.
# The worker processes import this file as `__mp_main__` (multiprocessing's spawn), so only the
# main process runs the command.
_LATE_LISTENER = """\
import os
import socket
import sys

from pivot import cli
from pivot.engine import engine

_listeners = list[socket.socket]()
_build = engine.Engine.__init__


def _build_after_a_listener_takes_the_path(self, *args, **kwargs):
    if not _listeners:
        listener = socket.socket(socket.AF_UNIX)
        listener.bind(os.path.join(".pivot", "agent.sock"))
        listener.listen()
        _listeners.append(listener)
    _build(self, *args, **kwargs)


if __name__ == "__main__":
    engine.Engine.__init__ = _build_after_a_listener_takes_the_path
    os.chdir(sys.argv[1])
    sys.argv = ["pivot", "repro", "--watch", "--serve"]
    cli._console_main()
"""


@contextlib.contextmanager
def _helper_process(
    cwd: pathlib.Path, logs: pathlib.Path, *argv: str
) -> Iterator[subprocess.Popen[bytes]]:
    """Run ``argv`` in ``cwd`` with its own home and cache, in the environment of an installed
    command (``helpers.cli_env``), and its stderr in ``logs/stderr``. A process still running
    when the block ends gets SIGTERM, then SIGKILL if it does not exit."""
    logs.mkdir()
    home = logs / "home"
    home.mkdir()
    # A short private TMPDIR for each server, as the serve tests of test_serve_cli.py give theirs
    private_tmp = pathlib.Path(tempfile.mkdtemp(prefix="t", dir="/tmp"))
    env = helpers.cli_env(home, TMPDIR=str(private_tmp), PIVOT_CACHE_DIR=str(logs / "cache"))
    try:
        with (logs / "stderr").open("wb") as stderr:
            proc = subprocess.Popen(
                list(argv), cwd=cwd, env=env, stdout=subprocess.DEVNULL, stderr=stderr
            )
        try:
            yield proc
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=10)
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    finally:
        shutil.rmtree(private_tmp)


def _helper_wait_answering(proc: subprocess.Popen[bytes]) -> None:
    """Wait until the server ``proc`` answers ``status`` on ``serve_test_support.SOCKET``."""
    deadline = time.monotonic() + 30
    while proc.poll() is None and time.monotonic() < deadline:
        if serve_test_support.serve_state(serve_test_support.SOCKET) is not None:
            return
        time.sleep(0.1)
    pytest.fail(
        f"pivot did not answer status on {serve_test_support.SOCKET} (exit code {proc.poll()})"
    )


def _helper_exit_code(proc: subprocess.Popen[bytes]) -> int | None:
    """``proc``'s exit code, or None when it still runs after 30 s."""
    try:
        return proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        return None


def _helper_read_line(client: socket.socket) -> dict[str, object]:
    """The next line ``client`` receives, parsed."""
    received = b""
    while not received.endswith(b"\n"):
        chunk = client.recv(4096)
        assert chunk, f"the server closed the connection after {received!r}"
        received += chunk
    return cast("dict[str, object]", json.loads(received))


def _helper_peer_pid(socket_path: pathlib.Path) -> int:
    """The process that listens on ``socket_path``, as a new connection's peer."""
    with socket.socket(socket.AF_UNIX) as client:
        client.connect(str(socket_path))
        credentials = client.getsockopt(
            socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")
        )
    pid, _uid, _gid = struct.unpack("3i", credentials)
    return pid


# CI: starts a pivot server and stops it with SIGTERM
def test_server_stop_closes_each_connection(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A server that stops (SIGTERM) closes each connection, an idle one and one that has asked,
    removes its socket, and exits 0."""
    project_root = tmp_path / "project"
    serve_test_support.create_noop_project(project_root)
    monkeypatch.chdir(project_root)

    with (
        _helper_process(
            project_root, tmp_path / "serve", helpers.PIVOT, "repro", "--watch", "--serve"
        ) as server,
        socket.socket(socket.AF_UNIX) as idle,
        socket.socket(socket.AF_UNIX) as asked,
    ):
        _helper_wait_answering(server)
        idle.settimeout(serve_test_support.TIMEOUT)
        asked.settimeout(serve_test_support.TIMEOUT)
        # The server accepts connections in order: once it answers the later one, it holds both
        idle.connect(str(serve_test_support.SOCKET))
        asked.connect(str(serve_test_support.SOCKET))
        asked.sendall(json.dumps(serve_test_support.PROBE).encode() + b"\n")
        probe_reply = _helper_read_line(asked)
        server.send_signal(signal.SIGTERM)
        exit_code = server.wait(timeout=15)
        idle_rest = idle.recv(4096)
        asked_rest = asked.recv(4096)

    assert probe_reply["id"] == "probe", f"the server did not answer: {probe_reply}"
    assert exit_code == 0, f"the stopped server exited {exit_code}"
    assert idle_rest == b"", f"the idle connection got {idle_rest!r}, not its end"
    assert asked_rest == b"", f"the connection that asked got {asked_rest!r}, not its end"
    assert not os.path.lexists(serve_test_support.SOCKET), (
        "the stopped server left its socket behind"
    )


# CI: starts two pivot servers and stops them with SIGTERM
def test_second_server_exits_1_before_any_worker_naming_the_socket(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """While a server answers on the project's socket, a second ``pivot repro --watch --serve``
    exits 1 and names the socket path, before it runs any stage: even with ``--force`` its stage
    runs no second time."""
    project_root = tmp_path / "project"
    (project_root / ".pivot").mkdir(parents=True)
    (project_root / ".git").mkdir()
    runs = tmp_path / "runs.log"
    (project_root / "pipeline.py").write_text(_RECORDING_PIPELINE.format(log=str(runs)))
    monkeypatch.chdir(project_root)
    serve = (helpers.PIVOT, "repro", "--watch", "--serve")

    with _helper_process(project_root, tmp_path / "first", *serve) as first:
        _helper_wait_answering(first)
        deadline = time.monotonic() + 30
        while not (runs.exists() and runs.read_text()) and time.monotonic() < deadline:
            time.sleep(0.1)
        runs_before = runs.read_text()
        with _helper_process(project_root, tmp_path / "second", *serve, "--force") as second:
            exit_code = _helper_exit_code(second)
        runs_after = runs.read_text()
    stderr = (tmp_path / "second" / "stderr").read_text(errors="replace")

    assert runs_before == "ran\n", "the first server's startup run did not run its stage once"
    assert exit_code == 1, (
        f"the second server did not exit 1 (exit code {exit_code}; None: it still serves)\n{stderr}"
    )
    assert _helper_listening_refusal(".pivot/agent.sock") in stderr, stderr
    assert runs_after == "ran\n", "the second server ran the stage, so it started a worker"


# CI: starts two pivot servers and stops them with SIGTERM
def test_first_server_keeps_its_socket_when_a_second_one_refuses(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After a second server refuses, the first keeps its socket file, its connected client goes
    on, and a new client reaches the first server."""
    project_root = tmp_path / "project"
    serve_test_support.create_noop_project(project_root)
    monkeypatch.chdir(project_root)
    serve = (helpers.PIVOT, "repro", "--watch", "--serve")
    status = {"jsonrpc": "2.0", "method": "status", "id": 2}

    with (
        _helper_process(project_root, tmp_path / "first", *serve) as first,
        socket.socket(socket.AF_UNIX) as kept,
    ):
        _helper_wait_answering(first)
        inode = serve_test_support.SOCKET.lstat().st_ino
        kept.settimeout(serve_test_support.TIMEOUT)
        kept.connect(str(serve_test_support.SOCKET))
        with _helper_process(project_root, tmp_path / "second", *serve) as second:
            exit_code = _helper_exit_code(second)
        kept.sendall(json.dumps(status).encode() + b"\n")
        kept_reply = _helper_read_line(kept)
        inode_after = serve_test_support.SOCKET.lstat().st_ino
        peer = _helper_peer_pid(serve_test_support.SOCKET)
        first_exit_code = first.poll()
    stderr = (tmp_path / "second" / "stderr").read_text(errors="replace")

    assert exit_code == 1, f"the second server did not exit 1 (exit code {exit_code})\n{stderr}"
    assert inode_after == inode, "the first server's socket file was replaced"
    assert sorted(kept_reply) == ["id", "jsonrpc", "result"], kept_reply
    assert kept_reply["id"] == 2, f"the first server's client got {kept_reply}"
    assert peer == first.pid, f"a new client reached process {peer}, not the first server"
    assert first_exit_code is None, f"the first server exited {first_exit_code}"


# CI: starts two pivot servers and stops them with SIGTERM
@pytest.mark.parametrize(
    ("project_name", "exceeds_address_limit"),
    [
        pytest.param("project", False, id="short-path"),
        pytest.param("deep-project-" * 10, True, id="long-path"),
    ],
)
def test_second_server_refuses_on_a_long_socket_path(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    project_name: str,
    exceeds_address_limit: bool,
) -> None:
    """A socket path longer than a socket address holds (108 bytes) is checked as a short one
    is: a second server refuses, the first keeps answering, and the first removes its socket
    when it stops."""
    project_root = tmp_path / project_name
    serve_test_support.create_noop_project(project_root)
    socket_path = project_root / serve_test_support.SOCKET
    assert (len(os.fsencode(socket_path)) > 108) == exceeds_address_limit, socket_path
    monkeypatch.chdir(project_root)
    serve = (helpers.PIVOT, "repro", "--watch", "--serve")

    with _helper_process(project_root, tmp_path / "first", *serve) as first:
        _helper_wait_answering(first)
        inode = serve_test_support.SOCKET.lstat().st_ino
        with _helper_process(project_root, tmp_path / "second", *serve) as second:
            exit_code = _helper_exit_code(second)
        status_after = send_rpc(serve_test_support.SOCKET, "status")
        inode_after = serve_test_support.SOCKET.lstat().st_ino
        first.send_signal(signal.SIGTERM)
        first_exit_code = first.wait(timeout=15)
    stderr = (tmp_path / "second" / "stderr").read_text(errors="replace")

    assert exit_code == 1, f"the second server did not exit 1 (exit code {exit_code})\n{stderr}"
    assert _helper_listening_refusal(".pivot/agent.sock") in stderr, stderr
    assert inode_after == inode, "the first server's socket file was replaced"
    assert sorted(status_after) == ["id", "jsonrpc", "result"], status_after
    assert first_exit_code == 0, f"the first server exited {first_exit_code}"
    assert not os.path.lexists(socket_path), "the first server left its socket as it stopped"


# CI: starts a pivot server
def test_late_socket_refusal_exits_1_naming_the_socket(tmp_path: pathlib.Path) -> None:
    """A listener that takes the socket path after the command checked it, before the server
    binds: the server's own check refuses, and the command exits 1 naming the socket path."""
    project_root = tmp_path / "project"
    serve_test_support.create_noop_project(project_root)
    launcher = tmp_path / "late_listener.py"
    launcher.write_text(_LATE_LISTENER)

    with _helper_process(
        project_root, tmp_path / "serve", sys.executable, str(launcher), str(project_root)
    ) as server:
        exit_code = _helper_exit_code(server)
    stderr = (tmp_path / "serve" / "stderr").read_text(errors="replace")

    assert exit_code == 1, (
        f"the server did not exit 1 (exit code {exit_code}; None: it still serves)\n{stderr}"
    )
    assert _helper_listening_refusal(".pivot/agent.sock") in stderr, stderr


@compose.stage
def _helper_stage() -> str:
    return "served"


def _helper_forbid_engine_and_tui(mocker: MockerFixture) -> tuple[mock.MagicMock, mock.MagicMock]:
    """Make building an engine, and starting the TUI, fail the command. Returns both mocks, whose
    calls show whether the command got that far."""
    built = mocker.patch.object(
        engine, "Engine", autospec=True, side_effect=AssertionError("the command built the engine")
    )
    started = mocker.patch.object(
        pivot_tui.run.PivotApp,
        "run",
        autospec=True,
        side_effect=AssertionError("the command started the TUI"),
    )
    return built, started


# CI: runs pivot commands in this process; one that goes on starts the TUI and its processes
@pytest.mark.parametrize(
    "args",
    [
        pytest.param(["repro", "--tui"], id="repro-tui"),
        pytest.param(["run", "--tui", "test/_helper_stage"], id="run-tui"),
        pytest.param(["repro", "--watch", "--tui"], id="repro-watch-tui"),
    ],
)
def test_tui_command_refuses_while_a_server_answers(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
    mocker: MockerFixture,
    args: list[str],
) -> None:
    """``--tui`` serves the socket too: while a server answers on it, the command exits 1 naming
    the socket path, before it builds the engine or starts the TUI."""
    with mock_discovery:
        _helper_stage()
    engine_built, tui_started = _helper_forbid_engine_and_tui(mocker)

    with _helper_listener(mock_discovery.root / serve_test_support.SOCKET):
        inode = (mock_discovery.root / serve_test_support.SOCKET).lstat().st_ino
        result = runner.invoke(cli.cli, args)
        inode_after = (mock_discovery.root / serve_test_support.SOCKET).lstat().st_ino

    assert result.exit_code == 1, result.output
    assert _helper_listening_refusal(".pivot/agent.sock") in result.output, result.output
    assert engine_built.call_count == 0, "the command built the engine before it checked"
    assert tui_started.call_count == 0, "the command started the TUI before it checked"
    assert inode_after == inode, "the command replaced the listener's socket"


# CI: runs pivot commands in this process; one that goes on starts the TUI and its processes
@pytest.mark.parametrize(
    "args",
    [
        # cli/repro.py, _run_serve_mode
        pytest.param(["repro", "--watch", "--serve"], id="repro-watch-serve"),
        # cli/repro.py, _run_watch_mode with the TUI, with and without --serve
        pytest.param(["repro", "--watch", "--tui"], id="repro-watch-tui"),
        pytest.param(["repro", "--watch", "--serve", "--tui"], id="repro-watch-serve-tui"),
        # cli/repro.py, _run_oneshot_mode with the TUI
        pytest.param(["repro", "--tui"], id="repro-tui"),
        # cli/run.py, _run_with_tui
        pytest.param(["run", "--tui", "test/_helper_stage"], id="run-tui"),
    ],
)
def test_every_socket_serving_command_claims_the_socket_before_the_engine(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
    mocker: MockerFixture,
    args: list[str],
) -> None:
    """Each command that builds an ``AgentRpcSource`` checks the socket path before it builds
    the engine: while a server answers there, it exits 1 naming the path and starts no worker."""
    with mock_discovery:
        _helper_stage()
    engine_built, _tui_started = _helper_forbid_engine_and_tui(mocker)

    with _helper_listener(mock_discovery.root / serve_test_support.SOCKET):
        result = runner.invoke(cli.cli, args)

    assert result.exit_code == 1, result.output
    assert _helper_listening_refusal(".pivot/agent.sock") in result.output, result.output
    assert engine_built.call_count == 0, "the command built the engine before it checked"
