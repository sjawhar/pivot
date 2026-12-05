"""The JSON-RPC server as its clients see it: when it closes a connection, how it answers a
malformed request, and when a new server may take the socket path.

Most tests run an ``AgentRpcSource`` on the test's own event loop and reach it through a real Unix
socket. These start no process and send no signal, so they run anywhere, a sandbox that forbids
process signals included:

- connections: test_client_that_closes_with_a_reply_unread_logs_no_error,
  test_closed_client_frees_its_connection, test_half_line_completed_later_gets_its_reply,
  test_half_line_then_end_of_file_ends_the_connection, test_line_just_under_1_mib_is_one_request,
  test_line_of_exactly_1_mib_is_refused;
- malformed requests: test_unparseable_line_gets_parse_error_with_null_id,
  test_non_object_request_gets_invalid_request_with_null_id,
  test_invalid_request_object_gets_invalid_request_with_null_id,
  test_notification_with_bad_params_gets_no_reply,
  test_request_with_null_id_gets_a_reply_with_null_id, test_blank_line_gets_no_reply,
  test_every_method_answers_a_null_id_and_stays_silent_for_a_notification;
- the socket path: test_server_binds_where_no_file_stands,
  test_server_replaces_a_stale_socket_file, test_socket_that_refuses_access_stops_the_new_server,
  test_socket_that_does_not_accept_in_time_stops_the_new_server,
  test_read_only_file_at_the_socket_path_is_replaced, test_fifo_at_the_socket_path_is_replaced,
  test_dangling_link_at_the_socket_path_is_replaced,
  test_directory_at_the_socket_path_stops_the_new_server,
  test_socket_path_that_cannot_be_removed_stops_the_new_server,
  test_other_connect_errors_stop_the_new_server,
  test_refusal_names_an_outside_state_dir_by_its_absolute_path.

Each other test has a ``# CI:`` comment above it. It starts processes and stops them with
signals, or runs commands that can start them, so it runs on CI.

The connection tests find the socket that the server accepted a connection on in
``/proc/self/fd``, so they run on Linux, as CI does.
"""

from __future__ import annotations

import contextlib
import dataclasses
import errno
import json
import logging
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
from typing import TYPE_CHECKING, NamedTuple, cast

import anyio
import anyio.abc
import anyio.streams.buffered
import anyio.to_thread
import pytest

import pivot_tui.run
from pivot import cli, compose, exceptions, project, unix_socket
from pivot.engine import agent_rpc, engine, sources
from pivot.engine import types as engine_types
from pivot.executor import commit
from tests import helpers
from tests.conftest import send_rpc
from tests.integration import serve_test_support

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterator
    from unittest import mock

    import click.testing
    from anyio.streams.memory import MemoryObjectReceiveStream, MemoryObjectSendStream
    from pytest_mock import MockerFixture

_PIVOT_BIN = str(pathlib.Path(sys.executable).parent / "pivot")

# The longest one step of a test waits for the server, in seconds
_TIMEOUT = 10

# Room for the requests a server sends its engine; no engine reads them unless a test does
_ENGINE_QUEUE = 64

# The server reads a request line of at most this many bytes, its newline included
_ONE_MIB = 1_048_576

# The socket path relative to the project root, where each test of a `pivot` process works
_SOCKET = pathlib.Path(".pivot", "agent.sock")

# A request that each server answers with an error, whatever its engine's state
_PROBE: dict[str, object] = {"jsonrpc": "2.0", "method": "no_such_method", "id": "probe"}

_PARSE_ERROR: dict[str, object] = {
    "jsonrpc": "2.0",
    "error": {"code": -32700, "message": "Parse error"},
    "id": None,
}
_INVALID_REQUEST: dict[str, object] = {
    "jsonrpc": "2.0",
    "error": {"code": -32600, "message": "Invalid Request"},
    "id": None,
}
_TOO_LARGE: dict[str, object] = {
    "jsonrpc": "2.0",
    "error": {"code": -32600, "message": "Request too large"},
    "id": None,
}

_PIPELINE_ERROR = "Stage 'test/broken': captures non-scalar variable 'X'"


def _helper_listening_refusal(shown: str) -> str:
    """Why a new server does not start while a server answers on the socket that ``shown``
    names."""
    return f"A server already listens on {shown}. Stop it, or remove {shown} if no server runs."


# =============================================================================
# An in-process server and its clients
# =============================================================================


@dataclasses.dataclass(frozen=True)
class _Connection:
    """A client connection to the server under test, read one line at a time.

    ``async with await _Connection.open(path) as connection`` closes it when the block ends.
    """

    stream: anyio.abc.SocketStream
    reader: anyio.streams.buffered.BufferedByteReceiveStream

    @classmethod
    async def open(cls, socket_path: pathlib.Path) -> _Connection:
        stream = await unix_socket.connect_unix(socket_path)
        return cls(stream, anyio.streams.buffered.BufferedByteReceiveStream(stream))

    async def __aenter__(self) -> _Connection:
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        await self.stream.aclose()

    @property
    def raw_socket(self) -> socket.socket:
        return self.stream.extra(anyio.abc.SocketAttribute.raw_socket)

    @property
    def socket_name(self) -> str:
        """This end's name in ``/proc/self/fd``."""
        return _helper_socket_name(self.raw_socket.fileno())

    async def send(self, message: object) -> None:
        """Send ``message`` as one JSON line."""
        await self.stream.send(json.dumps(message).encode() + b"\n")

    async def send_bytes(self, data: bytes) -> None:
        await self.stream.send(data)

    async def reply(self) -> dict[str, object]:
        """The server's next line, parsed."""
        with anyio.move_on_after(_TIMEOUT):
            line = await self.reader.receive_until(b"\n", _ONE_MIB)
            return cast("dict[str, object]", json.loads(line))
        raise AssertionError(f"the server sent no line within {_TIMEOUT} s")

    async def replies_before_probe(self) -> list[dict[str, object]]:
        """Each reply that comes before the server's reply to a probe request sent now.

        The server answers the lines of one connection one at a time, in order, so these are
        its replies to the lines sent before the probe: an empty list when it answered none.
        """
        await self.send(_PROBE)
        replies = list[dict[str, object]]()
        while (reply := await self.reply()).get("id") != _PROBE["id"]:
            replies.append(reply)
        return replies

    async def read_to_close(self) -> bytes:
        """Every byte the server sends from now until it closes the connection."""
        received = bytearray()
        with anyio.move_on_after(_TIMEOUT):
            while True:
                try:
                    received += await self.reader.receive()
                except (anyio.EndOfStream, anyio.BrokenResourceError):
                    # A server that closes with bytes of this client unread resets the connection:
                    # the client reads the reset after the last byte the server sent.
                    return bytes(received)
        raise AssertionError(
            f"the server kept the connection open {_TIMEOUT} s after sending {bytes(received)!r}"
        )


@contextlib.asynccontextmanager
async def _helper_serving(
    socket_path: pathlib.Path, handler: agent_rpc.AgentRpcHandler | None = None
) -> AsyncIterator[MemoryObjectReceiveStream[engine_types.InputEvent]]:
    """Serve an ``AgentRpcSource`` at ``socket_path`` on this event loop while the block runs.

    Yields the stream of what the server sends its engine, which nothing reads unless the test
    does. When the block ends, the server stops as a server stops: its task is cancelled.
    """
    send, engine_queue = anyio.create_memory_object_stream[engine_types.InputEvent](_ENGINE_QUEUE)
    ready = threading.Event()
    source = agent_rpc.AgentRpcSource(socket_path=socket_path, handler=handler, ready=ready)
    async with send, engine_queue, anyio.create_task_group() as tg:
        tg.start_soon(source.run, send)
        with anyio.fail_after(_TIMEOUT):
            while not ready.is_set():
                await anyio.sleep(0.01)
        yield engine_queue
        tg.cancel_scope.cancel()


def _helper_received(
    engine_queue: MemoryObjectReceiveStream[engine_types.InputEvent],
) -> list[str]:
    """The type of each request the server has sent its engine so far, oldest first."""
    received = list[str]()
    with contextlib.suppress(anyio.WouldBlock):
        while True:
            received.append(engine_queue.receive_nowait()["type"])
    return received


@contextlib.asynccontextmanager
async def _helper_engine(root: pathlib.Path) -> AsyncIterator[engine.Engine]:
    """An engine of the empty pipeline at ``root``. No test runs its loop, so no engine reads what
    a server sends it."""
    async with engine.Engine(pipeline=compose.Pipeline("test", root=root)) as eng:
        yield eng


def _helper_socket_name(fd: int) -> str:
    """The ``socket:[<inode>]`` name of this process's descriptor ``fd``."""
    return os.readlink(f"/proc/self/fd/{fd}")


def _helper_open_sockets() -> set[str]:
    """The name of each socket this process holds open."""
    names = set[str]()
    for fd in os.listdir("/proc/self/fd"):
        try:
            name = os.readlink(f"/proc/self/fd/{fd}")
        except FileNotFoundError:
            continue  # the descriptor that listed the directory, closed since
        if name.startswith("socket:"):
            names.add(name)
    return names


async def _helper_accepted_socket(before: set[str], *clients: str) -> str:
    """The socket this process opened since it held the sockets ``before``, other than the
    ``clients`` it opened itself: the socket the server accepted one new connection on."""
    with anyio.fail_after(_TIMEOUT):
        while not (opened := _helper_open_sockets() - before - set(clients)):
            await anyio.sleep(0.01)
    assert len(opened) == 1, f"the server opened {sorted(opened)} for one connection"
    return opened.pop()


async def _helper_closes(name: str) -> bool:
    """Whether this process closes its socket ``name`` within the timeout."""
    with anyio.move_on_after(_TIMEOUT):
        while name in _helper_open_sockets():
            await anyio.sleep(0.01)
        return True
    return False


def _helper_logged_errors(caplog: pytest.LogCaptureFixture) -> list[str]:
    """Each error the server logged, with the exception it logged."""
    return [
        f"{record.getMessage()}: {record.exc_info[1]!r}" if record.exc_info else record.getMessage()
        for record in caplog.records
        if record.name == agent_rpc.__name__ and record.levelno >= logging.ERROR
    ]


def _helper_cancel_line(pad: str, request_id: int) -> bytes:
    """A ``cancel`` request line, without its newline, padded with a parameter the server
    ignores."""
    message = {"jsonrpc": "2.0", "method": "cancel", "params": {"pad": pad}, "id": request_id}
    return json.dumps(message, separators=(",", ":")).encode()


def _helper_cancel_line_of(size: int, request_id: int) -> bytes:
    """A ``cancel`` request line of exactly ``size`` bytes, without its newline."""
    unpadded = len(_helper_cancel_line("", request_id))
    line = _helper_cancel_line("x" * (size - unpadded), request_id)
    assert len(line) == size, f"the request line has {len(line)} bytes, not {size}"
    return line


# =============================================================================
# When the server closes a connection
# =============================================================================


@pytest.mark.anyio
async def test_client_that_closes_with_a_reply_unread_logs_no_error(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A client that closes its socket before it reads its reply leaves the server a reset
    (``ECONNRESET``) on its next receive, not an end of file. The server ends that connection as
    a disconnect: it frees the connection, logs no error, and goes on serving the others."""
    socket_path = tmp_path / "agent.sock"
    caplog.set_level(logging.ERROR, logger=agent_rpc.__name__)

    async with _helper_serving(socket_path), await _Connection.open(socket_path) as other:
        assert await other.replies_before_probe() == [], "the other client got no answer"
        before = _helper_open_sockets()
        async with await _Connection.open(socket_path) as leaving:
            accepted = await _helper_accepted_socket(before, leaving.socket_name)
            await leaving.send(_PROBE)
            with anyio.fail_after(_TIMEOUT):
                await anyio.wait_readable(leaving.raw_socket)  # the reply arrived, unread
        closed = await _helper_closes(accepted)
        other_replies = await other.replies_before_probe()

    assert closed, "the server kept the connection of a client that closed with a reply unread"
    assert _helper_logged_errors(caplog) == [], (
        "the server logged an error for a client that closed with a reply unread"
    )
    assert other_replies == [], "the other client got no answer after the first one closed"


# A client that connects to the socket at argv[1], reads its reply whole, then waits to be killed
_CLIENT_THAT_WAITS = """\
import os
import socket
import sys
import time

directory, name = os.path.split(sys.argv[1])
os.chdir(directory)
with socket.socket(socket.AF_UNIX) as client:
    client.connect(name)
    client.sendall(b'{"jsonrpc": "2.0", "method": "no_such_method", "id": 1}\\n')
    reply = b""
    while not reply.endswith(b"\\n"):
        reply += client.recv(4096)
    print("connected", flush=True)
    time.sleep(600)
"""


# CI: starts a client process and kills it
@pytest.mark.anyio
async def test_dead_client_frees_its_connection(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A client that dies leaves the kernel to close its socket. The server reads end of file,
    frees that connection, logs no error, and goes on serving the others."""
    socket_path = tmp_path / "agent.sock"
    caplog.set_level(logging.ERROR, logger=agent_rpc.__name__)

    async with _helper_serving(socket_path), await _Connection.open(socket_path) as other:
        assert await other.replies_before_probe() == [], "the other client got no answer"
        before = _helper_open_sockets()
        client = subprocess.Popen(
            [sys.executable, "-c", _CLIENT_THAT_WAITS, str(socket_path)],
            stdout=subprocess.PIPE,
            text=True,
        )
        try:
            assert client.stdout is not None
            said = await anyio.to_thread.run_sync(client.stdout.readline)
            accepted = await _helper_accepted_socket(before)
        finally:
            client.kill()
            await anyio.to_thread.run_sync(client.wait)
        closed = await _helper_closes(accepted)
        other_replies = await other.replies_before_probe()

    assert said == "connected\n", f"the client process did not connect: {said!r}"
    assert closed, "the server kept the connection of a client that died"
    assert _helper_logged_errors(caplog) == [], "the server logged an error for a client that died"
    assert other_replies == [], "the other client got no answer after the first one died"


@pytest.mark.anyio
async def test_closed_client_frees_its_connection(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A client that reads its reply and closes its end: the server reads end of file, frees
    that connection, logs no error, and goes on serving the others."""
    socket_path = tmp_path / "agent.sock"
    caplog.set_level(logging.ERROR, logger=agent_rpc.__name__)

    async with _helper_serving(socket_path), await _Connection.open(socket_path) as other:
        assert await other.replies_before_probe() == [], "the other client got no answer"
        before = _helper_open_sockets()
        async with await _Connection.open(socket_path) as leaving:
            accepted = await _helper_accepted_socket(before, leaving.socket_name)
            assert await leaving.replies_before_probe() == [], "the closing client got no answer"
        closed = await _helper_closes(accepted)
        other_replies = await other.replies_before_probe()

    assert closed, "the server kept the connection of a client that closed its end"
    assert _helper_logged_errors(caplog) == [], (
        "the server logged an error for a client that closed its end"
    )
    assert other_replies == [], "the other client got no answer after the first one closed"


@pytest.mark.anyio
async def test_half_line_completed_later_gets_its_reply(tmp_path: pathlib.Path) -> None:
    """Half a request line, then silence: the server keeps the connection and answers nothing
    until a later newline completes the request, which then gets its reply."""
    socket_path = tmp_path / "agent.sock"
    line = json.dumps({"jsonrpc": "2.0", "method": "cancel", "id": 5}).encode()

    async with (
        _helper_serving(socket_path) as engine_queue,
        await _Connection.open(socket_path) as connection,
    ):
        await connection.send_bytes(line[: len(line) // 2])
        await anyio.sleep(0.5)  # the server reads the half line alone, then the client is silent
        await connection.send_bytes(line[len(line) // 2 :] + b"\n")
        reply = await connection.reply()
        later_replies = await connection.replies_before_probe()
        requests = _helper_received(engine_queue)

    assert reply == {"jsonrpc": "2.0", "result": "accepted", "id": 5}, (
        "the completed line did not get its reply first"
    )
    assert later_replies == [], "the connection did not stay open after the completed line"
    assert requests == ["cancel_requested"], f"the engine got {requests}"


@pytest.mark.anyio
async def test_half_line_then_end_of_file_ends_the_connection(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Half a request line, then the client's end of file: the server drops the half line and
    ends the connection with no reply."""
    socket_path = tmp_path / "agent.sock"
    line = json.dumps({"jsonrpc": "2.0", "method": "cancel", "id": 5}).encode()
    caplog.set_level(logging.ERROR, logger=agent_rpc.__name__)

    async with (
        _helper_serving(socket_path) as engine_queue,
        await _Connection.open(socket_path) as connection,
    ):
        await connection.send_bytes(line[: len(line) // 2])
        await anyio.sleep(0.5)  # the server reads the half line alone
        await connection.stream.send_eof()
        received = await connection.read_to_close()
        requests = _helper_received(engine_queue)

    assert received == b"", f"the server answered a half line: {received!r}"
    assert _helper_logged_errors(caplog) == [], "the server logged an error for a half line"
    assert requests == [], f"the half line reached the engine as {requests}"


@pytest.mark.anyio
async def test_line_just_under_1_mib_is_one_request(tmp_path: pathlib.Path) -> None:
    """A request line of 1 MiB less one byte, then its newline, fills the server's limit
    exactly: the server reads it as one request and keeps the connection."""
    socket_path = tmp_path / "agent.sock"
    line = _helper_cancel_line_of(_ONE_MIB - 1, request_id=7)

    async with (
        _helper_serving(socket_path) as engine_queue,
        await _Connection.open(socket_path) as connection,
    ):
        await connection.send_bytes(line + b"\n")
        reply = await connection.reply()
        later_replies = await connection.replies_before_probe()
        requests = _helper_received(engine_queue)

    assert reply == {"jsonrpc": "2.0", "result": "accepted", "id": 7}, (
        "the line of 1 MiB less one byte did not get its reply"
    )
    assert later_replies == [], "the connection did not stay open after the line"
    assert requests == ["cancel_requested"], f"the engine got {requests}"


@pytest.mark.anyio
async def test_line_of_exactly_1_mib_is_refused(tmp_path: pathlib.Path) -> None:
    """A request line of exactly 1 MiB, then its newline: the server's limit holds no newline,
    so it refuses the request as too large, with ``"id": null``, and closes the connection."""
    socket_path = tmp_path / "agent.sock"
    line = _helper_cancel_line_of(_ONE_MIB, request_id=7)

    async with (
        _helper_serving(socket_path) as engine_queue,
        await _Connection.open(socket_path) as connection,
    ):
        # The server stops reading at its limit and closes: the newline can meet a closed socket
        with contextlib.suppress(anyio.BrokenResourceError):
            await connection.send_bytes(line + b"\n")
        received = await connection.read_to_close()
        requests = _helper_received(engine_queue)

    assert [json.loads(reply) for reply in received.splitlines()] == [_TOO_LARGE], (
        f"the server did not refuse the line of 1 MiB and close: {received[:200]!r}"
    )
    assert requests == [], f"the refused line reached the engine as {requests}"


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
            project_root, tmp_path / "serve", _PIVOT_BIN, "repro", "--watch", "--serve"
        ) as server,
        socket.socket(socket.AF_UNIX) as idle,
        socket.socket(socket.AF_UNIX) as asked,
    ):
        _helper_wait_answering(server)
        idle.settimeout(_TIMEOUT)
        asked.settimeout(_TIMEOUT)
        # The server accepts connections in order: once it answers the later one, it holds both
        idle.connect(str(_SOCKET))
        asked.connect(str(_SOCKET))
        asked.sendall(json.dumps(_PROBE).encode() + b"\n")
        probe_reply = _helper_read_line(asked)
        server.send_signal(signal.SIGTERM)
        exit_code = server.wait(timeout=15)
        idle_rest = idle.recv(4096)
        asked_rest = asked.recv(4096)

    assert probe_reply["id"] == "probe", f"the server did not answer: {probe_reply}"
    assert exit_code == 0, f"the stopped server exited {exit_code}"
    assert idle_rest == b"", f"the idle connection got {idle_rest!r}, not its end"
    assert asked_rest == b"", f"the connection that asked got {asked_rest!r}, not its end"
    assert not os.path.lexists(_SOCKET), "the stopped server left its socket behind"


# CI: starts no process; it runs with the other tests of a stopping server
@pytest.mark.anyio
async def test_server_stop_closes_a_connection_that_waits_on_a_run(
    set_project_root: pathlib.Path,
) -> None:
    """A ``run`` with ``return_run_id: true`` waits for the engine to name its run. When the
    server stops before the engine answers, the connection closes with no reply."""
    socket_path = set_project_root / "agent.sock"

    async with _helper_engine(set_project_root) as eng:
        handler = agent_rpc.AgentRpcHandler(engine=eng)
        async with _helper_serving(socket_path, handler) as engine_queue:
            waiting = await _Connection.open(socket_path)
            await waiting.send(
                {"jsonrpc": "2.0", "method": "run", "params": {"return_run_id": True}, "id": 1}
            )
            with anyio.fail_after(_TIMEOUT):
                request = await engine_queue.receive()
        async with waiting:
            received = await waiting.read_to_close()

    assert request["type"] == "run_requested"
    assert received == b"", f"the server replied before the engine answered: {received!r}"


# =============================================================================
# Replies to malformed requests
# =============================================================================


@pytest.mark.anyio
@pytest.mark.parametrize(
    "line",
    [
        pytest.param(b"{not json", id="not-json"),
        pytest.param(b'{"jsonrpc": "2.0", "method": "cancel", "id": 1}\xff', id="not-utf-8"),
    ],
)
async def test_unparseable_line_gets_parse_error_with_null_id(
    tmp_path: pathlib.Path, line: bytes
) -> None:
    """A line that is not JSON, or not UTF-8, gets -32700 with ``"id": null``."""
    socket_path = tmp_path / "agent.sock"

    async with _helper_serving(socket_path), await _Connection.open(socket_path) as connection:
        await connection.send_bytes(line + b"\n")
        replies = await connection.replies_before_probe()

    assert replies == [_PARSE_ERROR], f"the line {line!r} did not get one parse error"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "line",
    [
        pytest.param(b"[]", id="empty-array"),
        pytest.param(b"[1, 2]", id="array"),
        pytest.param(b"1", id="number"),
        pytest.param(b'"s"', id="string"),
        pytest.param(b"true", id="true"),
        pytest.param(b"null", id="null"),
    ],
)
async def test_non_object_request_gets_invalid_request_with_null_id(
    tmp_path: pathlib.Path, line: bytes
) -> None:
    """A JSON value that is not an object, a batch among them, gets one -32600 reply with
    ``"id": null``."""
    socket_path = tmp_path / "agent.sock"

    async with _helper_serving(socket_path), await _Connection.open(socket_path) as connection:
        await connection.send_bytes(line + b"\n")
        replies = await connection.replies_before_probe()

    assert replies == [_INVALID_REQUEST], f"{line!r} did not get one -32600 reply"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "request_object",
    [
        pytest.param({"jsonrpc": "2.0"}, id="no-method"),
        pytest.param({"jsonrpc": "2.0", "id": 1}, id="no-method-with-id"),
        pytest.param({"jsonrpc": "1.0", "method": "cancel"}, id="jsonrpc-1.0"),
        pytest.param({"jsonrpc": "1.0", "method": "cancel", "id": 1}, id="jsonrpc-1.0-with-id"),
        pytest.param({"method": "cancel"}, id="no-jsonrpc"),
        pytest.param({"method": "cancel", "id": 1}, id="no-jsonrpc-with-id"),
        pytest.param({"jsonrpc": "2.0", "method": "cancel", "params": "x"}, id="string-params"),
        pytest.param(
            {"jsonrpc": "2.0", "method": "cancel", "params": "x", "id": 1},
            id="string-params-with-id",
        ),
        pytest.param({"jsonrpc": "2.0", "method": "cancel", "params": ["x"]}, id="array-params"),
        pytest.param(
            {"jsonrpc": "2.0", "method": "cancel", "params": ["x"], "id": 1},
            id="array-params-with-id",
        ),
        pytest.param({"jsonrpc": "2.0", "method": "cancel", "id": {}}, id="object-id"),
        pytest.param({"jsonrpc": "2.0", "method": "cancel", "id": True}, id="true-id"),
        pytest.param({"jsonrpc": "2.0", "method": "cancel", "id": 1.5}, id="fractional-id"),
    ],
)
async def test_invalid_request_object_gets_invalid_request_with_null_id(
    tmp_path: pathlib.Path, request_object: dict[str, object]
) -> None:
    """An object that is not a valid Request gets -32600 with ``"id": null``, also when it holds
    an ``id``, and nothing reaches the engine."""
    socket_path = tmp_path / "agent.sock"

    async with (
        _helper_serving(socket_path) as engine_queue,
        await _Connection.open(socket_path) as connection,
    ):
        await connection.send(request_object)
        replies = await connection.replies_before_probe()
        requests = _helper_received(engine_queue)

    assert replies == [_INVALID_REQUEST], f"{request_object} did not get one -32600 reply"
    assert requests == [], f"{request_object} reached the engine as {requests}"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "notification",
    [
        pytest.param(
            {"jsonrpc": "2.0", "method": "run", "params": {"force": "yes"}}, id="run-bad-force"
        ),
        pytest.param(
            {"jsonrpc": "2.0", "method": "set_on_error", "params": {"mode": "sometimes"}},
            id="set-on-error-bad-mode",
        ),
        pytest.param({"jsonrpc": "2.0", "method": "no_such_method"}, id="unknown-method"),
    ],
)
async def test_notification_with_bad_params_gets_no_reply(
    tmp_path: pathlib.Path, notification: dict[str, object]
) -> None:
    """A valid notification (no ``id`` member) with bad params or an unknown method gets no
    reply."""
    socket_path = tmp_path / "agent.sock"

    async with _helper_serving(socket_path), await _Connection.open(socket_path) as connection:
        await connection.send(notification)
        replies = await connection.replies_before_probe()

    assert replies == [], f"the notification {notification} got a reply"


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("method", "expected"),
    [
        pytest.param(
            "cancel", {"jsonrpc": "2.0", "result": "accepted", "id": None}, id="result-reply"
        ),
        pytest.param(
            "no_such_method",
            {
                "jsonrpc": "2.0",
                "error": {"code": -32601, "message": "Method not found"},
                "id": None,
            },
            id="error-reply",
        ),
    ],
)
async def test_request_with_null_id_gets_a_reply_with_null_id(
    tmp_path: pathlib.Path, method: str, expected: dict[str, object]
) -> None:
    """A request whose ``id`` member is ``null`` is no notification: its reply, a result or an
    error, carries ``"id": null``."""
    socket_path = tmp_path / "agent.sock"

    async with _helper_serving(socket_path), await _Connection.open(socket_path) as connection:
        await connection.send({"jsonrpc": "2.0", "method": method, "id": None})
        replies = await connection.replies_before_probe()

    assert replies == [expected], f"the {method} request with a null id got {replies}"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "line",
    [
        pytest.param(b"", id="empty"),
        pytest.param(b"   ", id="spaces"),
        pytest.param(b"\t \t", id="tabs"),
    ],
)
async def test_blank_line_gets_no_reply(tmp_path: pathlib.Path, line: bytes) -> None:
    """A blank line is no request: the server answers nothing and keeps the connection."""
    socket_path = tmp_path / "agent.sock"

    async with _helper_serving(socket_path), await _Connection.open(socket_path) as connection:
        await connection.send_bytes(line + b"\n")
        replies = await connection.replies_before_probe()

    assert replies == [], f"the blank line {line!r} got a reply"


def _helper_idle(eng: engine.Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    """Leave the engine idle, with a valid pipeline."""


def _helper_starting(eng: engine.Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the engine a watched one that has not taken its startup snapshot."""
    eng.add_source(sources.FilesystemSource(watch_paths=[pathlib.Path()]))


def _helper_reloading(eng: engine.Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the engine reload edited pipeline code."""
    monkeypatch.setattr(eng, "_reload_done", anyio.Event())


def _helper_pipeline_invalid(eng: engine.Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the engine's pipeline invalid."""
    monkeypatch.setattr(eng, "_pipeline_error", _PIPELINE_ERROR)


class _MethodCase(NamedTuple):
    """A request of ``method`` with ``params`` to an engine that ``engine_state`` sets up, and
    the outcome of its reply: ``("result", <result>)`` or ``("error", <code>)``."""

    method: str
    params: dict[str, object]
    engine_state: Callable[[engine.Engine, pytest.MonkeyPatch], None]
    outcome: tuple[str, object]


def _helper_outcome(reply: dict[str, object]) -> tuple[object, tuple[str, object]]:
    """A reply's ``id`` and its outcome, as ``_MethodCase.outcome`` gives it."""
    if "error" in reply:
        error = cast("dict[str, object]", reply["error"])
        return reply["id"], ("error", error["code"])
    return reply["id"], ("result", reply["result"])


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("id_member", "reply_ids"),
    [
        pytest.param({}, [], id="notification"),
        pytest.param({"id": None}, [None], id="null-id"),
        pytest.param({"id": 7}, [7], id="integer-id"),
    ],
)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(_MethodCase("run", {}, _helper_idle, ("result", "accepted")), id="run"),
        pytest.param(_MethodCase("cancel", {}, _helper_idle, ("result", "accepted")), id="cancel"),
        pytest.param(
            _MethodCase("set_on_error", {"mode": "keep_going"}, _helper_idle, ("result", True)),
            id="set_on_error",
        ),
        pytest.param(
            _MethodCase("commit", {}, _helper_idle, ("result", {"committed": [], "failed": []})),
            id="commit",
        ),
        pytest.param(
            _MethodCase(
                "events_since",
                {"version": 0},
                _helper_idle,
                ("result", {"version": 0, "events": []}),
            ),
            id="events_since",
        ),
        pytest.param(
            _MethodCase(
                "status",
                {},
                _helper_idle,
                ("result", {"state": "idle", "running": [], "pending": []}),
            ),
            id="status",
        ),
        pytest.param(
            _MethodCase("stages", {}, _helper_idle, ("result", {"stages": [], "templates": {}})),
            id="stages",
        ),
        pytest.param(
            _MethodCase("explain", {"stage": "test/missing"}, _helper_idle, ("error", -32602)),
            id="explain",
        ),
        pytest.param(
            _MethodCase("stage_info", {"stage": "test/missing"}, _helper_idle, ("error", -32602)),
            id="stage_info",
        ),
        pytest.param(
            _MethodCase("diff_output", {"path": "data.csv"}, _helper_idle, ("error", -32602)),
            id="diff_output",
        ),
        pytest.param(
            _MethodCase("no_such_method", {}, _helper_idle, ("error", -32601)),
            id="unknown-method",
        ),
        pytest.param(
            _MethodCase("run", {}, _helper_starting, ("error", -32004)), id="run-while-starting"
        ),
        pytest.param(
            _MethodCase("commit", {}, _helper_starting, ("error", -32004)),
            id="commit-while-starting",
        ),
        pytest.param(
            _MethodCase("run", {}, _helper_reloading, ("error", -32004)), id="run-while-reloading"
        ),
        pytest.param(
            _MethodCase("run", {}, _helper_pipeline_invalid, ("error", -32003)),
            id="run-on-an-invalid-pipeline",
        ),
        pytest.param(
            _MethodCase("run", {"stages": ["test/missing"]}, _helper_idle, ("error", -32001)),
            id="run-of-an-unknown-stage",
        ),
        pytest.param(
            _MethodCase("run", {"force": "yes"}, _helper_idle, ("error", -32602)),
            id="run-with-bad-params",
        ),
    ],
)
async def test_every_method_answers_a_null_id_and_stays_silent_for_a_notification(
    set_project_root: pathlib.Path,
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
    case: _MethodCase,
    id_member: dict[str, object],
    reply_ids: list[object],
) -> None:
    """Each method, and each refusal before a method runs, answers a request with ``"id":
    null`` with ``"id": null`` and an integer ``id`` with that ``id``, and answers a
    notification (no ``id`` member) with nothing."""
    # A real commit writes the project's locks and cache; the reply's id is what this test reads
    mocker.patch.object(
        commit, "commit_stages", autospec=True, return_value=(list[str](), list[str]())
    )
    socket_path = set_project_root / "agent.sock"

    async with _helper_engine(set_project_root) as eng:
        case.engine_state(eng, monkeypatch)
        handler = agent_rpc.AgentRpcHandler(engine=eng, event_buffer=agent_rpc.EventBuffer())
        async with (
            _helper_serving(socket_path, handler),
            await _Connection.open(socket_path) as connection,
        ):
            await connection.send(
                {"jsonrpc": "2.0", "method": case.method, "params": case.params, **id_member}
            )
            replies = await connection.replies_before_probe()

    assert [_helper_outcome(reply) for reply in replies] == [
        (reply_id, case.outcome) for reply_id in reply_ids
    ], f"{case.method} with {id_member or 'no id member'} got {replies}"


# =============================================================================
# A new server and what stands at the socket path
# =============================================================================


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
    async with send, engine_queue, anyio.create_task_group() as tg:
        tg.start_soon(_helper_run_until_refused, source, send, refusals)
        with anyio.fail_after(_TIMEOUT):
            while not refusals and not ready.is_set():
                await anyio.sleep(0.01)
        tg.cancel_scope.cancel()
    assert not ready.is_set(), f"the new server took {socket_path} and listens on it"
    return str(refusals[0])


@pytest.mark.anyio
async def test_server_binds_where_no_file_stands(set_project_root: pathlib.Path) -> None:
    """Nothing at the socket path: the new server binds there and answers."""
    socket_path = set_project_root / _SOCKET
    helpers.occupy(socket_path, "nothing")

    async with _helper_serving(socket_path), await _Connection.open(socket_path) as connection:
        replies = await connection.replies_before_probe()
        mode = socket_path.lstat().st_mode

    assert replies == [], f"the new server answered the probe with {replies} first"
    assert stat.S_ISSOCK(mode), "the new server bound no socket at the path"


@pytest.mark.anyio
async def test_server_replaces_a_stale_socket_file(set_project_root: pathlib.Path) -> None:
    """A socket file on which nothing listens: the new server removes it, binds its own socket
    and answers."""
    socket_path = set_project_root / _SOCKET
    helpers.occupy(socket_path, "socket")
    stale = socket_path.lstat().st_ino

    async with _helper_serving(socket_path), await _Connection.open(socket_path) as connection:
        replies = await connection.replies_before_probe()
        bound = socket_path.lstat()

    assert replies == [], f"the new server answered the probe with {replies} first"
    assert stat.S_ISSOCK(bound.st_mode), "the new server bound no socket at the path"
    assert bound.st_ino != stale, "the new server answered on the stale socket file"


@pytest.mark.skipif(os.geteuid() == 0, reason="root passes the socket's access check")
@pytest.mark.anyio
async def test_socket_that_refuses_access_stops_the_new_server(
    set_project_root: pathlib.Path,
) -> None:
    """A socket that refuses the connect for lack of access (mode 000) may belong to a server:
    the new server refuses to start, names the path and the error, and leaves the socket."""
    socket_path = set_project_root / _SOCKET

    with _helper_listener(socket_path):
        socket_path.chmod(0)
        inode = socket_path.lstat().st_ino
        message = await _helper_refusal(socket_path)
        kept = socket_path.lstat().st_ino

    assert ".pivot/agent.sock" in message, f"the refusal does not name the path: {message}"
    assert os.strerror(errno.EACCES) in message, f"the refusal does not name the error: {message}"
    assert kept == inode, "the new server replaced the socket it could not reach"


@pytest.mark.anyio
async def test_socket_that_does_not_accept_in_time_stops_the_new_server(
    set_project_root: pathlib.Path,
) -> None:
    """A listener whose backlog is full keeps a connect waiting. The new server waits 1 s, takes
    the listener for a server that answers, refuses to start, and leaves its socket."""
    socket_path = set_project_root / _SOCKET

    with _helper_listener(socket_path, backlog=0), socket.socket(socket.AF_UNIX) as filler:
        with contextlib.chdir(socket_path.parent):
            filler.connect(socket_path.name)  # the one connection a backlog of 0 holds
        inode = socket_path.lstat().st_ino
        started = anyio.current_time()
        message = await _helper_refusal(socket_path)
        waited = anyio.current_time() - started
        kept = socket_path.lstat().st_ino

    assert message == _helper_listening_refusal(".pivot/agent.sock")
    assert waited >= 1.0, f"the new server refused after {waited:.2f} s, before its connect's 1 s"
    assert kept == inode, "the new server replaced the socket of the listener"


@pytest.mark.anyio
async def test_read_only_file_at_the_socket_path_is_replaced(
    set_project_root: pathlib.Path,
) -> None:
    """A read-only regular file refuses the connect for lack of access, yet is no socket: the
    new server removes it, binds and answers."""
    socket_path = set_project_root / _SOCKET
    helpers.occupy(socket_path, "regular_file")
    socket_path.chmod(0o400)

    async with _helper_serving(socket_path), await _Connection.open(socket_path) as connection:
        replies = await connection.replies_before_probe()
        mode = socket_path.lstat().st_mode

    assert replies == [], f"the new server answered the probe with {replies} first"
    assert stat.S_ISSOCK(mode), "the new server bound no socket at the path"


@pytest.mark.anyio
async def test_fifo_at_the_socket_path_is_replaced(set_project_root: pathlib.Path) -> None:
    """A FIFO at the socket path is no socket: the new server removes it, binds and answers."""
    socket_path = set_project_root / _SOCKET
    helpers.occupy(socket_path, "fifo")

    async with _helper_serving(socket_path), await _Connection.open(socket_path) as connection:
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
    socket_path = set_project_root / _SOCKET
    helpers.occupy(socket_path, "dangling_symlink")

    async with _helper_serving(socket_path), await _Connection.open(socket_path) as connection:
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
    socket_path = set_project_root / _SOCKET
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
    socket_path = set_project_root / _SOCKET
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


engine.Engine.__init__ = _build_after_a_listener_takes_the_path
os.chdir(sys.argv[1])
sys.argv = ["pivot", "repro", "--watch", "--serve"]
cli._console_main()
"""


@contextlib.contextmanager
def _helper_process(
    cwd: pathlib.Path, logs: pathlib.Path, *argv: str
) -> Iterator[subprocess.Popen[bytes]]:
    """Run ``argv`` in ``cwd`` with its own cache and its stderr in ``logs/stderr``. A process
    still running when the block ends gets SIGTERM, then SIGKILL if it does not exit."""
    logs.mkdir()
    # A short private TMPDIR for each server, as the serve tests of test_serve_cli.py give theirs
    private_tmp = pathlib.Path(tempfile.mkdtemp(prefix="t", dir="/tmp"))
    env = {**os.environ, "TMPDIR": str(private_tmp), "PIVOT_CACHE_DIR": str(logs / "cache")}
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
    """Wait until the server ``proc`` answers ``status`` on ``_SOCKET``."""
    deadline = time.monotonic() + 30
    while proc.poll() is None and time.monotonic() < deadline:
        with contextlib.suppress(ConnectionRefusedError, FileNotFoundError):
            if "result" in send_rpc(_SOCKET, "status"):
                return
        time.sleep(0.1)
    pytest.fail(f"pivot did not answer status on {_SOCKET} (exit code {proc.poll()})")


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
    serve = (_PIVOT_BIN, "repro", "--watch", "--serve")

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
    serve = (_PIVOT_BIN, "repro", "--watch", "--serve")
    status = {"jsonrpc": "2.0", "method": "status", "id": 2}

    with (
        _helper_process(project_root, tmp_path / "first", *serve) as first,
        socket.socket(socket.AF_UNIX) as kept,
    ):
        _helper_wait_answering(first)
        inode = _SOCKET.lstat().st_ino
        kept.settimeout(_TIMEOUT)
        kept.connect(str(_SOCKET))
        with _helper_process(project_root, tmp_path / "second", *serve) as second:
            exit_code = _helper_exit_code(second)
        kept.sendall(json.dumps(status).encode() + b"\n")
        kept_reply = _helper_read_line(kept)
        inode_after = _SOCKET.lstat().st_ino
        peer = _helper_peer_pid(_SOCKET)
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
    socket_path = project_root / _SOCKET
    assert (len(os.fsencode(socket_path)) > 108) == exceeds_address_limit, socket_path
    monkeypatch.chdir(project_root)
    serve = (_PIVOT_BIN, "repro", "--watch", "--serve")

    with _helper_process(project_root, tmp_path / "first", *serve) as first:
        _helper_wait_answering(first)
        inode = _SOCKET.lstat().st_ino
        with _helper_process(project_root, tmp_path / "second", *serve) as second:
            exit_code = _helper_exit_code(second)
        status_after = send_rpc(_SOCKET, "status")
        inode_after = _SOCKET.lstat().st_ino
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

    with _helper_listener(mock_discovery.root / _SOCKET):
        inode = (mock_discovery.root / _SOCKET).lstat().st_ino
        result = runner.invoke(cli.cli, args)
        inode_after = (mock_discovery.root / _SOCKET).lstat().st_ino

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

    with _helper_listener(mock_discovery.root / _SOCKET):
        result = runner.invoke(cli.cli, args)

    assert result.exit_code == 1, result.output
    assert _helper_listening_refusal(".pivot/agent.sock") in result.output, result.output
    assert engine_built.call_count == 0, "the command built the engine before it checked"
