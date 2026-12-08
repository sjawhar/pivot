from __future__ import annotations

import contextlib
import errno
import json
import logging
import os
import pathlib
import subprocess
import sys
from typing import TYPE_CHECKING, NamedTuple, cast, override

import anyio.abc
import anyio.to_thread
import pytest

from pivot.engine import agent_rpc, sources
from pivot.executor import commit
from tests.integration import serve_test_support

if TYPE_CHECKING:
    import socket
    from collections.abc import Callable, Collection

    from pytest_mock import MockerFixture

    from pivot.engine import engine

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


# Connection-cleanup tests find the server's accepted socket in Linux /proc/self/fd.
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
    with anyio.fail_after(serve_test_support.TIMEOUT):
        while not (opened := _helper_open_sockets() - before - set(clients)):
            await anyio.sleep(0.01)
    assert len(opened) == 1, f"the server opened {sorted(opened)} for one connection"
    return opened.pop()


async def _helper_closes(name: str) -> bool:
    """Whether this process closes its socket ``name`` within the timeout."""
    with anyio.move_on_after(serve_test_support.TIMEOUT):
        while name in _helper_open_sockets():
            await anyio.sleep(0.01)
        return True
    return False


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

    async with (
        serve_test_support.serving(socket_path),
        await serve_test_support.Connection.open(socket_path) as other,
    ):
        assert await other.replies_before_probe() == [], "the other client got no answer"
        before = _helper_open_sockets()
        async with await serve_test_support.Connection.open(socket_path) as leaving:
            accepted = await _helper_accepted_socket(before, leaving.socket_name)
            await leaving.send(serve_test_support.PROBE)
            with anyio.fail_after(serve_test_support.TIMEOUT):
                await anyio.wait_readable(leaving.raw_socket)  # the reply arrived, unread
        closed = await _helper_closes(accepted)
        other_replies = await other.replies_before_probe()

    assert closed, "the server kept the connection of a client that closed with a reply unread"
    assert serve_test_support.logged_errors(caplog) == [], (
        "the server logged an error for a client that closed with a reply unread"
    )
    assert other_replies == [], "the other client got no answer after the first one closed"


# A client that connects to the socket at argv[1], reads its reply whole, then waits to be killed;
# it exits with an error when the reply does not come within 10 s or the server closes first
_CLIENT_THAT_WAITS = """\
import os
import socket
import sys
import time

directory, name = os.path.split(sys.argv[1])
os.chdir(directory)
with socket.socket(socket.AF_UNIX) as client:
    client.settimeout(10)
    client.connect(name)
    client.sendall(b'{"jsonrpc": "2.0", "method": "no_such_method", "id": 1}\\n')
    reply = b""
    while not reply.endswith(b"\\n"):
        chunk = client.recv(4096)
        if not chunk:
            sys.exit("the server closed the connection before its reply")
        reply += chunk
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

    async with (
        serve_test_support.serving(socket_path),
        await serve_test_support.Connection.open(socket_path) as other,
    ):
        assert await other.replies_before_probe() == [], "the other client got no answer"
        before = _helper_open_sockets()
        client = subprocess.Popen(
            [sys.executable, "-c", _CLIENT_THAT_WAITS, str(socket_path)],
            stdout=subprocess.PIPE,
            text=True,
        )
        try:
            assert client.stdout is not None
            with anyio.fail_after(serve_test_support.TIMEOUT):
                said = await anyio.to_thread.run_sync(
                    client.stdout.readline, abandon_on_cancel=True
                )
            accepted = await _helper_accepted_socket(before)
        finally:
            client.kill()
            await anyio.to_thread.run_sync(client.wait)
        closed = await _helper_closes(accepted)
        other_replies = await other.replies_before_probe()

    assert said == "connected\n", f"the client process did not connect: {said!r}"
    assert closed, "the server kept the connection of a client that died"
    assert serve_test_support.logged_errors(caplog) == [], (
        "the server logged an error for a client that died"
    )
    assert other_replies == [], "the other client got no answer after the first one died"


@pytest.mark.anyio
async def test_closed_client_frees_its_connection(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A client that reads its reply and closes its end: the server reads end of file, frees
    that connection, logs no error, and goes on serving the others."""
    socket_path = tmp_path / "agent.sock"
    caplog.set_level(logging.ERROR, logger=agent_rpc.__name__)

    async with (
        serve_test_support.serving(socket_path),
        await serve_test_support.Connection.open(socket_path) as other,
    ):
        assert await other.replies_before_probe() == [], "the other client got no answer"
        before = _helper_open_sockets()
        async with await serve_test_support.Connection.open(socket_path) as leaving:
            accepted = await _helper_accepted_socket(before, leaving.socket_name)
            assert await leaving.replies_before_probe() == [], "the closing client got no answer"
        closed = await _helper_closes(accepted)
        other_replies = await other.replies_before_probe()

    assert closed, "the server kept the connection of a client that closed its end"
    assert serve_test_support.logged_errors(caplog) == [], (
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
        serve_test_support.serving(socket_path) as engine_queue,
        await serve_test_support.Connection.open(socket_path) as connection,
    ):
        await connection.send_bytes(line[: len(line) // 2])
        await anyio.sleep(0.5)  # the server reads the half line alone, then the client is silent
        await connection.send_bytes(line[len(line) // 2 :] + b"\n")
        reply = await connection.reply()
        later_replies = await connection.replies_before_probe()
        requests = serve_test_support.received_requests(engine_queue)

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
        serve_test_support.serving(socket_path) as engine_queue,
        await serve_test_support.Connection.open(socket_path) as connection,
    ):
        await connection.send_bytes(line[: len(line) // 2])
        await anyio.sleep(0.5)  # the server reads the half line alone
        await connection.stream.send_eof()
        received = await connection.read_to_close()
        requests = serve_test_support.received_requests(engine_queue)

    assert received == b"", f"the server answered a half line: {received!r}"
    assert serve_test_support.logged_errors(caplog) == [], (
        "the server logged an error for a half line"
    )
    assert requests == [], f"the half line reached the engine as {requests}"


@pytest.mark.anyio
async def test_line_just_under_1_mib_is_one_request(tmp_path: pathlib.Path) -> None:
    """A request line of 1 MiB less one byte, then its newline, fills the server's limit
    exactly: the server reads it as one request and keeps the connection."""
    socket_path = tmp_path / "agent.sock"
    line = _helper_cancel_line_of(serve_test_support.ONE_MIB - 1, request_id=7)

    async with (
        serve_test_support.serving(socket_path) as engine_queue,
        await serve_test_support.Connection.open(socket_path) as connection,
    ):
        await connection.send_bytes(line + b"\n")
        reply = await connection.reply()
        later_replies = await connection.replies_before_probe()
        requests = serve_test_support.received_requests(engine_queue)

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
    line = _helper_cancel_line_of(serve_test_support.ONE_MIB, request_id=7)

    async with (
        serve_test_support.serving(socket_path) as engine_queue,
        await serve_test_support.Connection.open(socket_path) as connection,
    ):
        # The server stops reading at its limit and closes: the newline can meet a closed socket
        with contextlib.suppress(anyio.BrokenResourceError):
            await connection.send_bytes(line + b"\n")
        received = await connection.read_to_close()
        requests = serve_test_support.received_requests(engine_queue)

    assert [json.loads(reply) for reply in received.splitlines()] == [_TOO_LARGE], (
        f"the server did not refuse the line of 1 MiB and close: {received[:200]!r}"
    )
    assert requests == [], f"the refused line reached the engine as {requests}"


# How long a client stays silent before it sends its first request, in seconds
_SILENCE_S = 6


@pytest.mark.anyio
async def test_silent_connection_stays_open(tmp_path: pathlib.Path) -> None:
    """A client that connects and sends nothing for 6 s keeps its connection, as no deadline
    applies to it: a ``cancel`` it sends then gets its reply, and reaches the engine. A check
    of the installed command outside this suite keeps a connection silent past 300 s."""
    socket_path = tmp_path / "agent.sock"

    async with (
        serve_test_support.serving(socket_path) as engine_queue,
        await serve_test_support.Connection.open(socket_path) as connection,
    ):
        await anyio.sleep(_SILENCE_S)
        await connection.send({"jsonrpc": "2.0", "method": "cancel", "id": 6})
        reply = await connection.reply()
        requests = serve_test_support.received_requests(engine_queue)

    assert reply == {"jsonrpc": "2.0", "result": "accepted", "id": 6}, (
        f"the client silent for {_SILENCE_S} s got {reply}"
    )
    assert requests == ["cancel_requested"], f"the engine got {requests}"


class _ListenerOutOfDescriptors(anyio.abc.SocketListener):
    """The server's listener, whose ``accept`` fails as an ``accept`` does when the process has
    no file descriptor left (EMFILE) at each turn ``failing`` names (0: the first ``accept``);
    each other ``accept`` is the listener's own. A failed ``accept`` raises what anyio's listener
    raises for that ``OSError``: an ``anyio.BrokenResourceError`` caused by it (anyio 4.12.1,
    ``anyio/_backends/_asyncio.py`` lines 1578-1582, and ``anyio/_backends/_trio.py`` lines
    377-378, which ``UNIXSocketListener.accept`` reaches at line 509). ``failures`` holds each
    of those ``OSError`` values."""

    failures: list[OSError]
    _failing: frozenset[int]
    _turns: int
    _listener: anyio.abc.SocketListener

    def __init__(self, listener: anyio.abc.SocketListener, failing: Collection[int]) -> None:
        self._listener = listener
        self._failing = frozenset(failing)
        self._turns = 0
        self.failures = list[OSError]()

    @property
    @override
    def _raw_socket(self) -> socket.socket:
        return self._listener.extra(anyio.abc.SocketAttribute.raw_socket)

    @override
    async def accept(self) -> anyio.abc.SocketStream:
        turn = self._turns
        self._turns += 1
        if turn in self._failing:
            failure = OSError(errno.EMFILE, os.strerror(errno.EMFILE))
            self.failures.append(failure)
            raise anyio.BrokenResourceError from failure
        return await self._listener.accept()

    @override
    async def aclose(self) -> None:
        await self._listener.aclose()


def _helper_listening_out_of_descriptors(
    monkeypatch: pytest.MonkeyPatch, failing: Collection[int]
) -> list[_ListenerOutOfDescriptors]:
    """Make each server from now on listen through a ``_ListenerOutOfDescriptors`` that fails
    the turns ``failing`` names. Returns the list of those listeners, which each server that
    starts adds its own to."""
    listen = agent_rpc.AgentRpcSource._listen
    listeners = list[_ListenerOutOfDescriptors]()

    async def _listen_out_of_descriptors(
        source: agent_rpc.AgentRpcSource,
    ) -> anyio.abc.SocketListener:
        listener = _ListenerOutOfDescriptors(await listen(source), failing)
        listeners.append(listener)
        return listener

    monkeypatch.setattr(agent_rpc.AgentRpcSource, "_listen", _listen_out_of_descriptors)
    return listeners


def _helper_accept_records(caplog: pytest.LogCaptureFixture) -> list[tuple[int, str]]:
    """The level and the message of each record the server logged of a failed ``accept``."""
    return [
        (record.levelno, record.getMessage())
        for record in caplog.records
        if record.name == agent_rpc.__name__
        and record.getMessage().startswith("Could not accept an agent connection")
    ]


@pytest.mark.anyio
async def test_accept_error_does_not_stop_the_server(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """An ``accept`` that fails with EMFILE, as when the process has no file descriptor left,
    does not stop the server: it logs a warning that names the ``OSError``, accepts again, and a
    client that connects gets its reply. The real listener raises the ``OSError`` as an
    ``anyio.BrokenResourceError`` caused by it. No limit of the process changes: a stand-in
    listener fails its first ``accept``."""
    socket_path = tmp_path / "agent.sock"
    caplog.set_level(logging.WARNING, logger=agent_rpc.__name__)
    listeners = _helper_listening_out_of_descriptors(monkeypatch, {0})

    async with (
        serve_test_support.serving(socket_path) as engine_queue,
        await serve_test_support.Connection.open(socket_path) as connection,
    ):
        await connection.send({"jsonrpc": "2.0", "method": "cancel", "id": 8})
        reply = await connection.reply()
        requests = serve_test_support.received_requests(engine_queue)

    failures = [listener.failures for listener in listeners]
    assert [len(failed) for failed in failures] == [1], f"the accepts failed with {failures}"
    assert [
        record.getMessage()
        for record in caplog.records
        if record.name == agent_rpc.__name__ and record.levelno >= logging.WARNING
    ] == [f"Could not accept an agent connection: {failures[0][0]}"], caplog.text
    assert reply == {"jsonrpc": "2.0", "result": "accepted", "id": 8}, (
        f"the client got {reply} after a failed accept"
    )
    assert requests == ["cancel_requested"], f"the engine got {requests}"


@pytest.mark.anyio
async def test_accept_failures_log_one_warning_until_an_accept_succeeds(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Two ``accept`` calls fail with EMFILE, then one succeeds, then one fails again: the
    first failure after a start or a success logs a warning, and each failure after it only a
    debug line, so a lack of file descriptors does not log a line for each try. Each line names
    the ``OSError``, which the listener raises as an ``anyio.BrokenResourceError`` caused by it."""
    socket_path = tmp_path / "agent.sock"
    caplog.set_level(logging.DEBUG, logger=agent_rpc.__name__)
    listeners = _helper_listening_out_of_descriptors(monkeypatch, {0, 1, 3})

    async with (
        serve_test_support.serving(socket_path),
        await serve_test_support.Connection.open(socket_path) as connection,
    ):
        replies = await connection.replies_before_probe()
        # The server attempts an accept only for a queued connection, so the second client
        # drives the next accept failure.
        async with await serve_test_support.Connection.open(socket_path) as second:
            second_replies = await second.replies_before_probe()
        records = _helper_accept_records(caplog)

    assert replies == [], f"the client got {replies} before its probe's reply"
    assert second_replies == [], f"the second client got {second_replies} before its probe's reply"
    message = f"Could not accept an agent connection: {listeners[0].failures[0]}"
    assert records == [
        (logging.WARNING, message),
        (logging.DEBUG, message),
        (logging.WARNING, message),
    ], f"the server logged {records}"


class _HandlerWhoseStatusFails(agent_rpc.AgentRpcHandler):
    """A handler whose ``status`` query raises a ``RuntimeError``, as a fault of the server would;
    every other query is the handler's own."""

    @override
    async def handle_query(
        self, method: str, params: dict[str, object] | None = None
    ) -> agent_rpc.QueryResult:
        if method == "status":
            raise RuntimeError("status failed")
        return await super().handle_query(method, params)


def _helper_internal_error(request_id: object) -> dict[str, object]:
    """The reply to a request whose handling raised an error the server has no answer for."""
    return {
        "jsonrpc": "2.0",
        "error": {"code": -32603, "message": "Internal error"},
        "id": request_id,
    }


@pytest.mark.anyio
async def test_internal_error_gets_a_reply_and_keeps_the_connection(
    set_project_root: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A request whose handling raises an error the server has no answer for (here a query that
    raises ``RuntimeError``) gets -32603 "Internal error" with its id, an integer or null, and
    the server logs the error; a notification of it gets no reply. The connection stays open: a
    later request on it gets its reply, and no error of a closed connection is logged."""
    socket_path = set_project_root / "agent.sock"
    caplog.set_level(logging.ERROR, logger=agent_rpc.__name__)

    async with serve_test_support.empty_engine(set_project_root) as eng:
        handler = _HandlerWhoseStatusFails(engine=eng)
        async with (
            serve_test_support.serving(socket_path, handler),
            await serve_test_support.Connection.open(socket_path) as connection,
        ):
            for id_member in ({"id": 7}, {"id": None}, {}):
                await connection.send({"jsonrpc": "2.0", "method": "status", **id_member})
            await connection.send({"jsonrpc": "2.0", "method": "stages", "id": 8})
            replies = await connection.replies_before_probe()

    assert replies == [
        _helper_internal_error(7),
        _helper_internal_error(None),
        {"jsonrpc": "2.0", "result": {"stages": [], "templates": {}}, "id": 8},
    ], f"the requests on one connection got {replies}"
    assert (
        serve_test_support.logged_errors(caplog)
        == ["Internal error answering 'status': RuntimeError('status failed')"] * 3
    ), f"the server logged {serve_test_support.logged_errors(caplog)}"


@pytest.mark.anyio
async def test_server_stop_closes_a_connection_that_waits_on_a_run(
    set_project_root: pathlib.Path,
) -> None:
    """A ``run`` with ``return_run_id: true`` waits for the engine to name its run. When the
    server stops before the engine answers, the connection closes with no reply."""
    socket_path = set_project_root / "agent.sock"

    async with serve_test_support.empty_engine(set_project_root) as eng:
        handler = agent_rpc.AgentRpcHandler(engine=eng)
        async with serve_test_support.serving(socket_path, handler) as engine_queue:
            waiting = await serve_test_support.Connection.open(socket_path)
            await waiting.send(
                {"jsonrpc": "2.0", "method": "run", "params": {"return_run_id": True}, "id": 1}
            )
            with anyio.fail_after(serve_test_support.TIMEOUT):
                request = await engine_queue.receive()
            # A round trip on another connection gives the server time to answer the run, as a
            # server that does not wait for the engine does at once
            async with await serve_test_support.Connection.open(socket_path) as other:
                assert await other.replies_before_probe() == []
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

    async with (
        serve_test_support.serving(socket_path),
        await serve_test_support.Connection.open(socket_path) as connection,
    ):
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

    async with (
        serve_test_support.serving(socket_path),
        await serve_test_support.Connection.open(socket_path) as connection,
    ):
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
        serve_test_support.serving(socket_path) as engine_queue,
        await serve_test_support.Connection.open(socket_path) as connection,
    ):
        await connection.send(request_object)
        replies = await connection.replies_before_probe()
        requests = serve_test_support.received_requests(engine_queue)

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

    async with (
        serve_test_support.serving(socket_path),
        await serve_test_support.Connection.open(socket_path) as connection,
    ):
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

    async with (
        serve_test_support.serving(socket_path),
        await serve_test_support.Connection.open(socket_path) as connection,
    ):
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

    async with (
        serve_test_support.serving(socket_path),
        await serve_test_support.Connection.open(socket_path) as connection,
    ):
        await connection.send_bytes(line + b"\n")
        replies = await connection.replies_before_probe()

    assert replies == [], f"the blank line {line!r} got a reply"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "line",
    [
        pytest.param(b"[" * 100_000 + b"]" * 100_000, id="nested-too-deep"),
        pytest.param(b"[" * 10_000, id="unclosed-nested-too-deep"),
        pytest.param(b"1" * 5_000, id="number-of-5000-digits"),
        pytest.param(
            b'{"jsonrpc": "2.0", "method": "cancel", "id": ' + b"1" * 5_000 + b"}",
            id="id-of-5000-digits",
        ),
    ],
)
async def test_line_json_cannot_read_gets_parse_error_and_keeps_the_connection(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture, line: bytes
) -> None:
    """A line that Python's JSON reader cannot read (nesting deeper than its recursion limit,
    closed or not, an integer of more than 4,300 digits, as the whole line or as the ``id``) gets
    -32700 with ``"id": null``, as a line that is not JSON does. The connection stays open: a
    valid request sent after it gets its reply, and no error is logged."""
    socket_path = tmp_path / "agent.sock"
    caplog.set_level(logging.ERROR, logger=agent_rpc.__name__)

    async with (
        serve_test_support.serving(socket_path) as engine_queue,
        await serve_test_support.Connection.open(socket_path) as connection,
    ):
        await connection.send_bytes(line + b"\n")
        await connection.send({"jsonrpc": "2.0", "method": "cancel", "id": 9})
        replies = await connection.replies_before_probe()
        requests = serve_test_support.received_requests(engine_queue)

    assert replies == [_PARSE_ERROR, {"jsonrpc": "2.0", "result": "accepted", "id": 9}], (
        f"the line and the request after it got {replies}"
    )
    assert requests == ["cancel_requested"], f"the engine got {requests}"
    assert serve_test_support.logged_errors(caplog) == [], (
        f"the server logged {serve_test_support.logged_errors(caplog)}"
    )


@pytest.mark.anyio
@pytest.mark.parametrize("constant", [b"NaN", b"Infinity", b"-Infinity"])
@pytest.mark.parametrize(
    "template",
    [
        pytest.param(b"%s", id="whole-line"),
        pytest.param(
            b'{"jsonrpc": "2.0", "method": "cancel", "params": {"x": %s}, "id": 3}',
            id="param-of-a-request",
        ),
        pytest.param(
            b'{"jsonrpc": "2.0", "method": "cancel", "params": {"x": [%s]}, "id": 3}',
            id="list-item-of-a-request",
        ),
        pytest.param(
            b'{"jsonrpc": "2.0", "method": "cancel", "params": {"x": %s}}',
            id="param-of-a-notification",
        ),
    ],
)
async def test_non_finite_number_is_not_json_and_gets_parse_error(
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
    constant: bytes,
    template: bytes,
) -> None:
    """``NaN``, ``Infinity`` and ``-Infinity`` are no JSON (RFC 8259, section 6), though
    Python's JSON reader takes them by default. A line that holds one, as the whole line or
    inside a request or a notification, is no JSON text: it gets -32700 with ``"id": null``, and
    nothing of it reaches the engine. The connection stays open: a valid request sent after it
    gets its reply, and no error is logged."""
    socket_path = tmp_path / "agent.sock"
    caplog.set_level(logging.ERROR, logger=agent_rpc.__name__)
    line = template.replace(b"%s", constant)

    async with (
        serve_test_support.serving(socket_path) as engine_queue,
        await serve_test_support.Connection.open(socket_path) as connection,
    ):
        await connection.send_bytes(line + b"\n")
        await connection.send({"jsonrpc": "2.0", "method": "cancel", "id": 9})
        replies = await connection.replies_before_probe()
        requests = serve_test_support.received_requests(engine_queue)

    assert replies == [_PARSE_ERROR, {"jsonrpc": "2.0", "result": "accepted", "id": 9}], (
        f"the line {line!r} and the request after it got {replies}"
    )
    assert requests == ["cancel_requested"], (
        f"the line {line!r} reached the engine: the engine got {requests}"
    )
    assert serve_test_support.logged_errors(caplog) == [], (
        f"the server logged {serve_test_support.logged_errors(caplog)}"
    )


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
    monkeypatch.setattr(eng, "_pipeline_error", serve_test_support.PIPELINE_ERROR)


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
                ("result", serve_test_support.IDLE_STATUS),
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

    async with serve_test_support.empty_engine(set_project_root) as eng:
        case.engine_state(eng, monkeypatch)
        handler = agent_rpc.AgentRpcHandler(engine=eng, event_buffer=agent_rpc.EventBuffer())
        async with (
            serve_test_support.serving(socket_path, handler),
            await serve_test_support.Connection.open(socket_path) as connection,
        ):
            await connection.send(
                {"jsonrpc": "2.0", "method": case.method, "params": case.params, **id_member}
            )
            replies = await connection.replies_before_probe()

    assert [_helper_outcome(reply) for reply in replies] == [
        (reply_id, case.outcome) for reply_id in reply_ids
    ], f"{case.method} with {id_member or 'no id member'} got {replies}"
