"""The JSON-RPC server as its clients see it: when it closes a connection, how it answers a
malformed request, when a new server may take the socket path, what ``status`` lists, what
``run`` replies, what a client sees after a failed reload, and which runs ``set_on_error``
reaches.

Most tests run an ``AgentRpcSource`` on the test's own event loop and reach it through a real Unix
socket; others drive the engine's restart queue as its input loop does, with runs that only
record that they started. These start no process and send no signal, so they run anywhere, a
sandbox that forbids process signals included:

- connections: test_client_that_closes_with_a_reply_unread_logs_no_error,
  test_closed_client_frees_its_connection, test_half_line_completed_later_gets_its_reply,
  test_half_line_then_end_of_file_ends_the_connection, test_line_just_under_1_mib_is_one_request,
  test_line_of_exactly_1_mib_is_refused, test_silent_connection_stays_open,
  test_accept_error_does_not_stop_the_server,
  test_accept_failures_log_one_warning_until_an_accept_succeeds,
  test_internal_error_gets_a_reply_and_keeps_the_connection,
  test_server_stop_closes_a_connection_that_waits_on_a_run;
- malformed requests: test_unparseable_line_gets_parse_error_with_null_id,
  test_non_object_request_gets_invalid_request_with_null_id,
  test_invalid_request_object_gets_invalid_request_with_null_id,
  test_notification_with_bad_params_gets_no_reply,
  test_request_with_null_id_gets_a_reply_with_null_id, test_blank_line_gets_no_reply,
  test_line_json_cannot_read_gets_parse_error_and_keeps_the_connection,
  test_non_finite_number_is_not_json_and_gets_parse_error,
  test_every_method_answers_a_null_id_and_stays_silent_for_a_notification;
- the socket path: test_server_binds_where_no_file_stands,
  test_server_replaces_a_stale_socket_file, test_socket_that_refuses_access_stops_the_new_server,
  test_socket_that_does_not_accept_in_time_stops_the_new_server,
  test_read_only_file_at_the_socket_path_is_replaced, test_fifo_at_the_socket_path_is_replaced,
  test_dangling_link_at_the_socket_path_is_replaced,
  test_directory_at_the_socket_path_stops_the_new_server,
  test_socket_path_that_cannot_be_removed_stops_the_new_server,
  test_other_connect_errors_stop_the_new_server,
  test_refusal_names_an_outside_state_dir_by_its_absolute_path;
- the reply of ``run``: test_run_without_return_run_id_replies_accepted,
  test_run_with_return_run_id_false_replies_accepted,
  test_run_with_a_non_boolean_return_run_id_is_refused,
  test_run_notification_with_return_run_id_gets_no_reply_and_does_not_wait,
  test_request_after_a_waiting_run_on_one_connection_gets_its_reply_after_it,
  test_run_the_engine_refuses_returns_the_pipeline_error,
  test_run_drops_the_stages_a_reload_removed_while_it_waited_for_the_engine;
- the restart queue: test_run_while_a_replay_waits_returns_its_id,
  test_cancel_after_a_queued_restart_still_runs_the_restart_under_its_id,
  test_two_runs_queued_during_one_run_share_one_id, test_every_run_request_path_answers_once,
  test_every_run_request_path_without_a_reply_stream_starts_the_same_runs,
  test_only_a_request_with_a_reply_gets_an_id_in_the_queue,
  test_cancelled_run_with_other_options_replays_under_an_id_made_before_the_restart,
  test_cancelled_run_made_after_a_waiting_named_id_replays_after_it,
  test_runs_start_in_the_order_of_their_ids_across_two_cancels,
  test_emptied_request_ends_after_the_run_in_progress,
  test_cancelled_run_replays_at_its_end_when_a_reload_empties_its_restart,
  test_explicit_cancel_drops_the_cancelled_run_when_a_reload_empties_its_restart,
  test_run_that_starts_as_a_run_ends_carries_the_id_its_reply_named,
  test_run_that_starts_as_a_run_ends_after_a_reload_that_starts_no_run_carries_its_id,
  test_cancelled_run_merged_with_a_queued_request_drops_the_stages_a_reload_removed,
  test_queued_empty_stage_list_stays_every_stage_when_a_request_joins_it;
- ``set_on_error`` and the requests that wait: test_set_on_error_reaches_a_queued_restart,
  test_set_on_error_reaches_a_held_request, test_set_on_error_merges_no_two_waiting_requests,
  test_set_on_error_during_a_run_reaches_its_restart,
  test_set_on_error_reaches_a_run_request_still_in_the_input_stream.

Each other test has a ``# CI:`` comment above it. It starts processes and stops them with
signals, or runs commands that can start them, or runs stages in worker processes, so it runs
on CI.

The connection tests find the socket that the server accepted a connection on in
``/proc/self/fd``, so they run on Linux, as CI does.
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime
import errno
import functools
import itertools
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
from typing import TYPE_CHECKING, NamedTuple, cast, override

import anyio
import anyio.abc
import anyio.streams.buffered
import anyio.to_thread
import pytest
import watchfiles

import pivot_tui.run
from pivot import (
    cli,
    compose,
    config,
    discovery,
    exceptions,
    project,
    run_history,
    types,
    unix_socket,
)
from pivot.cli import repro
from pivot.engine import agent_rpc, engine, sources
from pivot.engine import types as engine_types
from pivot.executor import commit
from pivot.storage import artifact_lock, state
from tests import helpers
from tests.conftest import send_rpc
from tests.integration import serve_test_support

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Collection, Iterator, Mapping
    from unittest import mock

    import click.testing
    from anyio.streams.memory import MemoryObjectReceiveStream, MemoryObjectSendStream
    from pytest_mock import MockerFixture

    from pivot.registry import PipelineLike, RegistryStageInfo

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

# What `status` answers while no run runs
_IDLE_STATUS: dict[str, object] = {"state": "idle", "running": [], "pending": []}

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
            with anyio.fail_after(_TIMEOUT):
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


# How long a client stays silent before it sends its first request, in seconds
_SILENCE_S = 6


@pytest.mark.anyio
async def test_silent_connection_stays_open(tmp_path: pathlib.Path) -> None:
    """A client that connects and sends nothing for 6 s keeps its connection, as no deadline
    applies to it: a ``cancel`` it sends then gets its reply, and reaches the engine. A check
    of the installed command outside this suite keeps a connection silent past 300 s."""
    socket_path = tmp_path / "agent.sock"

    async with (
        _helper_serving(socket_path) as engine_queue,
        await _Connection.open(socket_path) as connection,
    ):
        await anyio.sleep(_SILENCE_S)
        await connection.send({"jsonrpc": "2.0", "method": "cancel", "id": 6})
        reply = await connection.reply()
        requests = _helper_received(engine_queue)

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
        _helper_serving(socket_path) as engine_queue,
        await _Connection.open(socket_path) as connection,
    ):
        await connection.send({"jsonrpc": "2.0", "method": "cancel", "id": 8})
        reply = await connection.reply()
        requests = _helper_received(engine_queue)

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

    async with _helper_serving(socket_path), await _Connection.open(socket_path) as connection:
        replies = await connection.replies_before_probe()
        # The accept after the one that took this connection fails too
        with anyio.fail_after(_TIMEOUT):
            while sum(len(listener.failures) for listener in listeners) < 3:
                await anyio.sleep(0.01)
        records = _helper_accept_records(caplog)

    assert replies == [], f"the client got {replies} before its probe's reply"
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

    async with _helper_engine(set_project_root) as eng:
        handler = _HandlerWhoseStatusFails(engine=eng)
        async with (
            _helper_serving(socket_path, handler),
            await _Connection.open(socket_path) as connection,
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
        _helper_logged_errors(caplog)
        == ["Internal error answering 'status': RuntimeError('status failed')"] * 3
    ), f"the server logged {_helper_logged_errors(caplog)}"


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
            # A round trip on another connection gives the server time to answer the run, as a
            # server that does not wait for the engine does at once
            async with await _Connection.open(socket_path) as other:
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
        _helper_serving(socket_path) as engine_queue,
        await _Connection.open(socket_path) as connection,
    ):
        await connection.send_bytes(line + b"\n")
        await connection.send({"jsonrpc": "2.0", "method": "cancel", "id": 9})
        replies = await connection.replies_before_probe()
        requests = _helper_received(engine_queue)

    assert replies == [_PARSE_ERROR, {"jsonrpc": "2.0", "result": "accepted", "id": 9}], (
        f"the line and the request after it got {replies}"
    )
    assert requests == ["cancel_requested"], f"the engine got {requests}"
    assert _helper_logged_errors(caplog) == [], f"the server logged {_helper_logged_errors(caplog)}"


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
        _helper_serving(socket_path) as engine_queue,
        await _Connection.open(socket_path) as connection,
    ):
        await connection.send_bytes(line + b"\n")
        await connection.send({"jsonrpc": "2.0", "method": "cancel", "id": 9})
        replies = await connection.replies_before_probe()
        requests = _helper_received(engine_queue)

    assert replies == [_PARSE_ERROR, {"jsonrpc": "2.0", "result": "accepted", "id": 9}], (
        f"the line {line!r} and the request after it got {replies}"
    )
    assert requests == ["cancel_requested"], (
        f"the line {line!r} reached the engine: the engine got {requests}"
    )
    assert _helper_logged_errors(caplog) == [], f"the server logged {_helper_logged_errors(caplog)}"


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
                ("result", _IDLE_STATUS),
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
    and answers. Nothing listens on the stale file, so a connection the probe answers reached
    the new socket (a new socket can take the stale one's inode number, so the test does not
    compare them)."""
    socket_path = set_project_root / _SOCKET
    helpers.occupy(socket_path, "socket")

    async with _helper_serving(socket_path), await _Connection.open(socket_path) as connection:
        replies = await connection.replies_before_probe()

    assert replies == [], f"the new server answered the probe with {replies} first"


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
    """Wait until the server ``proc`` answers ``status`` on ``_SOCKET``."""
    deadline = time.monotonic() + 30
    while proc.poll() is None and time.monotonic() < deadline:
        if serve_test_support.serve_state(_SOCKET) is not None:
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
    serve = (helpers.PIVOT, "repro", "--watch", "--serve")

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


# =============================================================================
# What `run` replies
# =============================================================================

_ACCEPTED_RUN: dict[str, object] = {"jsonrpc": "2.0", "result": "accepted", "id": 1}


async def _helper_run_reply(
    root: pathlib.Path, params: dict[str, object]
) -> tuple[list[dict[str, object]], list[str]]:
    """Send ``run`` with ``params`` and ``id`` 1 to a server whose engine never reads what it
    is sent. Returns the server's replies to it and the type of each request the engine got."""
    socket_path = root / "agent.sock"
    async with _helper_engine(root) as eng:
        handler = agent_rpc.AgentRpcHandler(engine=eng)
        async with (
            _helper_serving(socket_path, handler) as engine_queue,
            await _Connection.open(socket_path) as connection,
        ):
            await connection.send({"jsonrpc": "2.0", "method": "run", "params": params, "id": 1})
            replies = await connection.replies_before_probe()
            requests = _helper_received(engine_queue)
    return replies, requests


@pytest.mark.anyio
async def test_run_without_return_run_id_replies_accepted(set_project_root: pathlib.Path) -> None:
    """A ``run`` without ``return_run_id`` gets ``"accepted"`` before the engine reads it: this
    engine never does, and the reply still comes."""
    replies, requests = await _helper_run_reply(set_project_root, {})

    assert replies == [_ACCEPTED_RUN], f"the run got {replies}"
    assert requests == ["run_requested"], f"the engine got {requests}"


@pytest.mark.anyio
async def test_run_with_return_run_id_false_replies_accepted(
    set_project_root: pathlib.Path,
) -> None:
    """``return_run_id: false`` is the default: the reply is ``"accepted"``, sent before the
    engine reads the request."""
    replies, requests = await _helper_run_reply(set_project_root, {"return_run_id": False})

    assert replies == [_ACCEPTED_RUN], f"the run got {replies}"
    assert requests == ["run_requested"], f"the engine got {requests}"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "value",
    [
        pytest.param("yes", id="string"),
        pytest.param(1, id="integer"),
        pytest.param(None, id="null"),
    ],
)
async def test_run_with_a_non_boolean_return_run_id_is_refused(
    set_project_root: pathlib.Path, value: object
) -> None:
    """A ``return_run_id`` that is not a boolean gets -32602, and nothing reaches the engine."""
    replies, requests = await _helper_run_reply(set_project_root, {"return_run_id": value})

    assert replies == [
        {
            "jsonrpc": "2.0",
            "error": {
                "code": -32602,
                "message": "Invalid params: return_run_id must be boolean",
            },
            "id": 1,
        }
    ], f"return_run_id {value!r} got {replies}"
    assert requests == [], f"the refused run reached the engine as {requests}"


@pytest.mark.anyio
async def test_run_notification_with_return_run_id_gets_no_reply_and_does_not_wait(
    set_project_root: pathlib.Path,
) -> None:
    """A ``run`` notification (no ``id`` member) with ``return_run_id: true`` has no one to name
    a run to: it gets no reply, it reaches the engine as any ``run`` does, and the server does
    not wait for the engine, which here never reads it, before it answers the next request."""
    socket_path = set_project_root / "agent.sock"

    async with _helper_engine(set_project_root) as eng:
        handler = agent_rpc.AgentRpcHandler(engine=eng)
        async with (
            _helper_serving(socket_path, handler) as engine_queue,
            await _Connection.open(socket_path) as connection,
        ):
            await connection.send(
                {"jsonrpc": "2.0", "method": "run", "params": {"return_run_id": True}}
            )
            replies = await connection.replies_before_probe()
            requests = _helper_received(engine_queue)

    assert replies == [], f"the notification got {replies}"
    assert requests == ["run_requested"], f"the engine got {requests}"


def _helper_unread(connection: _Connection) -> bytes:
    """What the server has sent on ``connection`` that the client has not read, read without
    waiting."""
    try:
        waiting = connection.raw_socket.recv(_ONE_MIB, socket.MSG_PEEK | socket.MSG_DONTWAIT)
    except BlockingIOError:
        waiting = b""
    return bytes(connection.reader.buffer) + waiting


@pytest.mark.anyio
async def test_request_after_a_waiting_run_on_one_connection_gets_its_reply_after_it(
    set_project_root: pathlib.Path,
) -> None:
    """The server reads one line of a connection at a time: a ``status`` sent after a ``run``
    that waits for the engine to name its run gets no reply until the ``run`` has its own."""
    socket_path = set_project_root / "agent.sock"
    run_id = run_history.generate_run_id()
    run = {"jsonrpc": "2.0", "method": "run", "params": {"return_run_id": True}, "id": 1}
    status = {"jsonrpc": "2.0", "method": "status", "id": 2}

    async with _helper_engine(set_project_root) as eng:
        handler = agent_rpc.AgentRpcHandler(engine=eng)
        async with (
            _helper_serving(socket_path, handler) as engine_queue,
            await _Connection.open(socket_path) as connection,
        ):
            await connection.send_bytes(
                json.dumps(run).encode() + b"\n" + json.dumps(status).encode() + b"\n"
            )
            with anyio.fail_after(_TIMEOUT):
                request = await engine_queue.receive()
            await anyio.wait_all_tasks_blocked()
            unread = _helper_unread(connection)
            assert unread == b"", f"the server answered while the run waited: {unread!r}"
            assert request["type"] == "run_requested", f"the engine got {request}"
            answers = request["reply"]
            assert answers is not None, "the server sent the run with no stream to answer on"
            await answers.send({"run_id": run_id, "error": None, "removed_stages": None})
            first = await connection.reply()
            second = await connection.reply()

    assert first == {"jsonrpc": "2.0", "result": {"run_id": run_id}, "id": 1}, first
    assert second == {
        "jsonrpc": "2.0",
        "result": _IDLE_STATUS,
        "id": 2,
    }, second


@pytest.mark.anyio
async def test_run_the_engine_refuses_returns_the_pipeline_error(
    set_project_root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pipeline becomes invalid after the server checked a ``run`` with ``return_run_id:
    true`` and before the engine reads it: the engine refuses it, and the reply is -32003 with
    the pipeline error, as the server's own check would have answered."""
    socket_path = set_project_root / "agent.sock"

    async with _helper_engine(set_project_root) as eng:
        handler = agent_rpc.AgentRpcHandler(engine=eng)
        async with (
            _helper_serving(socket_path, handler) as engine_queue,
            await _Connection.open(socket_path) as connection,
        ):
            await connection.send(
                {"jsonrpc": "2.0", "method": "run", "params": {"return_run_id": True}, "id": 1}
            )
            with anyio.fail_after(_TIMEOUT):
                request = await engine_queue.receive()
            # As a rejected reload leaves the engine, between the server's check and the engine
            monkeypatch.setattr(eng, "_pipeline_error", _PIPELINE_ERROR)
            assert request["type"] == "run_requested", f"the engine got {request}"
            await eng._handle_run_requested(request)
            reply = await connection.reply()
            state_after = eng.state

    assert reply == {
        "jsonrpc": "2.0",
        "error": {
            "code": -32003,
            "message": f"Pipeline invalid - waiting for fix: {_PIPELINE_ERROR}",
        },
        "id": 1,
    }, f"the refused run got {reply}"
    assert state_after == engine_types.EngineState.IDLE, "the engine started the refused run"


# =============================================================================
# The restart queue: which run a request's id names
# =============================================================================

# The stages of the engine whose restart queue a test drives
_QUEUE_STAGES = ("p/a", "p/b", "p/c", "p/d", "p/gone")

# The input a run stopped on, in the tests of a request a missing input holds
_MISSING_INPUT = pathlib.Path("/project/data/raw/missing.txt")


@dataclasses.dataclass(frozen=True)
class _StartedRun:
    """A run the engine started: the id its events carry, its stages and its error mode."""

    run_id: str | None
    stages: object
    on_error: object


class _StagesOnly:
    """A stand-in for the loaded pipeline that holds ``stages`` and no mapped stage: what the
    restart queue reads to drop the stages a reload removed, and what the server reads to check
    a ``run``'s stages. Like an engine with no pipeline, it resolved no state directory."""

    stages: list[str]
    resolved_state_dirs: None = None

    def __init__(self, stages: list[str]) -> None:
        self.stages = stages

    def list_stages(self) -> list[str]:
        return list(self.stages)

    def list_templates(self) -> list[str]:
        return list[str]()


@dataclasses.dataclass
class _QueueEngine:
    """An engine whose runs only record that they started, driven as its input loop drives it,
    with no worker. The first run stays in progress until the test sets ``release``, as a run
    whose stage still runs does, and so does each later run that ``holds`` names by its index in
    ``runs``, until the test sets its event; every other run ends at once. A run of a stage the
    stand-in pipeline lacks raises ``StageNotFoundError`` before it starts, as the engine's own
    run does (``Engine._orchestrate_execution``), and the error ends the engine."""

    eng: engine.Engine
    pipeline: _StagesOnly
    release: anyio.Event
    runs: list[_StartedRun] = dataclasses.field(default_factory=list[_StartedRun])
    holds: dict[int, anyio.Event] = dataclasses.field(default_factory=dict[int, anyio.Event])

    def loaded_pipeline(self) -> _StagesOnly:
        return self.pipeline

    async def orchestrate(self, **options: object) -> dict[str, object]:
        stages = cast("list[str] | None", options["stages"])
        unknown = [stage for stage in stages or [] if stage not in self.pipeline.stages]
        if unknown:
            raise exceptions.StageNotFoundError(unknown, available_stages=self.pipeline.stages)
        index = len(self.runs)
        self.runs.append(_StartedRun(self.eng._current_run_id, stages, options["on_error"]))
        hold = self.release if index == 0 else self.holds.get(index)
        if hold is not None:
            with anyio.fail_after(_TIMEOUT):
                await hold.wait()
        return {}


@contextlib.asynccontextmanager
async def _helper_queue_engine(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[_QueueEngine]:
    """A ``_QueueEngine`` of the stages ``_QUEUE_STAGES``, with the session's default options
    (error mode ``fail``). The block ends once every run it started has ended."""
    async with engine.Engine() as eng:
        queue = _QueueEngine(eng, _StagesOnly(list(_QUEUE_STAGES)), anyio.Event())
        monkeypatch.setattr(eng, "_orchestrate_execution", queue.orchestrate)
        monkeypatch.setattr(eng, "_require_pipeline", queue.loaded_pipeline)
        async with anyio.create_task_group() as tg:
            monkeypatch.setattr(eng, "_run_task_group", tg)
            yield queue


def _helper_rpc_request(
    eng: engine.Engine,
    stages: list[str],
    answers: MemoryObjectSendStream[engine_types.RunReply] | None,
) -> engine_types.RunRequested:
    """A ``run`` of ``stages`` with the session's options, as the server sends it to ``eng``:
    with the stream on which the engine names the run when the client asked for its id."""
    request = eng.session_request(stages, force=False, reason="agent")
    request["reply"] = answers
    return request


def _helper_waiting(eng: engine.Engine, stages: list[str]) -> engine_types.RunRequested:
    """A request of ``stages`` that waits to replay under an id its reply already named, as the
    engine holds it: with the session's error mode, which it took when the engine took it."""
    request = eng.session_request(stages, force=False, reason="agent")
    request["on_error"] = eng._session_on_error
    request["run_id"] = run_history.generate_run_id()
    return request


def _helper_reply_stream() -> tuple[
    MemoryObjectSendStream[engine_types.RunReply], MemoryObjectReceiveStream[engine_types.RunReply]
]:
    """A stream on which the engine answers a ``run``, with room for more than one answer."""
    return anyio.create_memory_object_stream["engine_types.RunReply"](8)


def _helper_answers(
    answers: MemoryObjectReceiveStream[engine_types.RunReply],
) -> list[engine_types.RunReply]:
    """Each answer the engine has sent on ``answers`` so far, oldest first."""
    received: list[engine_types.RunReply] = []
    with contextlib.suppress(anyio.WouldBlock, anyio.EndOfStream):
        while True:
            received.append(answers.receive_nowait())
    return received


def _helper_named_id(answers: MemoryObjectReceiveStream[engine_types.RunReply]) -> str:
    """The run id the engine named on ``answers``: it must have answered once, with an id."""
    received = _helper_answers(answers)
    assert [answer["error"] for answer in received] == [None], (
        f"the engine answered {received}, not once with a run id"
    )
    run_id = received[0]["run_id"]
    assert run_id, f"the engine answered {received}, not once with a run id"
    return run_id


@pytest.mark.anyio
async def test_run_while_a_replay_waits_returns_its_id(monkeypatch: pytest.MonkeyPatch) -> None:
    """An idle engine with a request waiting to replay under P (after a cancel or a deferred
    reload): a ``run`` that asks for its id gets P, and one run under P runs both requests."""
    send, answers = _helper_reply_stream()
    async with send, answers:
        async with _helper_queue_engine(monkeypatch) as queue:
            waiting = _helper_waiting(queue.eng, ["p/a"])
            monkeypatch.setattr(queue.eng, "_restart_pending", [engine._WaitingRequest(waiting)])
            queue.release.set()
            await queue.eng._handle_run_requested(_helper_rpc_request(queue.eng, ["p/b"], send))
        received = _helper_answers(answers)

    assert received == [{"run_id": waiting["run_id"], "error": None, "removed_stages": None}], (
        f"the engine answered {received}, not with the waiting request's id"
    )
    assert queue.runs == [_StartedRun(waiting["run_id"], ["p/a", "p/b"], types.OnError.FAIL)]


@pytest.mark.anyio
async def test_cancel_after_a_queued_restart_still_runs_the_restart_under_its_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit ``cancel`` after a restart was queued under N stops the running run and
    keeps its own stages from replaying; the restart still runs, under N."""
    send, answers = _helper_reply_stream()
    async with send, answers:
        async with _helper_queue_engine(monkeypatch) as queue:
            eng = queue.eng
            await eng._handle_run_requested(_helper_rpc_request(eng, ["p/a"], None))
            await anyio.wait_all_tasks_blocked()
            await eng._handle_run_requested(_helper_rpc_request(eng, ["p/b"], send))
            await eng._handle_input_event(engine_types.CancelRequested(type="cancel_requested"))
            queue.release.set()
        restart_id = _helper_named_id(answers)

    assert [run.stages for run in queue.runs] == [["p/a"], ["p/b"]], (
        "the cancelled run's own stages replayed after an explicit cancel"
    )
    assert queue.runs[1].run_id == restart_id, "the restart ran under another id than its reply's"


@pytest.mark.anyio
async def test_two_runs_queued_during_one_run_share_one_id(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two ``run`` requests made during one run, each asking for its id, join one restart: both
    replies name its id N, and one run under N runs both, with the cancelled run's stages."""
    first_send, first_answers = _helper_reply_stream()
    second_send, second_answers = _helper_reply_stream()
    async with first_send, first_answers, second_send, second_answers:
        async with _helper_queue_engine(monkeypatch) as queue:
            eng = queue.eng
            await eng._handle_run_requested(_helper_rpc_request(eng, ["p/a"], None))
            await anyio.wait_all_tasks_blocked()
            await eng._handle_run_requested(_helper_rpc_request(eng, ["p/b"], first_send))
            await eng._handle_run_requested(_helper_rpc_request(eng, ["p/c"], second_send))
            queue.release.set()
        first_id = _helper_named_id(first_answers)
        second_id = _helper_named_id(second_answers)

    assert second_id == first_id, "the two requests of one restart were named two runs"
    assert [run.stages for run in queue.runs] == [["p/a"], ["p/a", "p/b", "p/c"]]
    assert queue.runs[1].run_id == first_id, "the restart ran under another id than its replies'"


class _PathCase(NamedTuple):
    """A path out of ``Engine._handle_run_requested``: ``drive`` takes the engine there with a
    ``run`` of ``p/b``. Then ``runs`` holds the stages of each run that started, and ``answer``
    the one answer the request's reply stream gets: ``("run", <index of the run it names>)``,
    ``("error", <the pipeline error>)`` or ``("removed", <the stages a reload removed>)``."""

    drive: Callable[[_QueueEngine, engine_types.RunRequested, pytest.MonkeyPatch], Awaitable[None]]
    runs: list[list[str]]
    answer: tuple[str, object]


async def _helper_path_start(
    queue: _QueueEngine, request: engine_types.RunRequested, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An idle engine starts the request's run."""
    queue.release.set()
    await queue.eng._handle_run_requested(request)


async def _helper_path_queue_while_running(
    queue: _QueueEngine, request: engine_types.RunRequested, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The request cancels the run in progress and waits to replay after it."""
    await queue.eng._handle_run_requested(_helper_rpc_request(queue.eng, ["p/a"], None))
    await anyio.wait_all_tasks_blocked()
    await queue.eng._handle_run_requested(request)
    queue.release.set()


async def _helper_path_queue_while_cancelling(
    queue: _QueueEngine, request: engine_types.RunRequested, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An earlier request cancelled the run, which still stops: the request joins the queue."""
    await queue.eng._handle_run_requested(_helper_rpc_request(queue.eng, ["p/a"], None))
    await anyio.wait_all_tasks_blocked()
    await queue.eng._handle_run_requested(_helper_rpc_request(queue.eng, ["p/c"], None))
    await queue.eng._handle_run_requested(request)
    queue.release.set()


async def _helper_path_merge_into_a_waiting_request(
    queue: _QueueEngine, request: engine_types.RunRequested, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An idle engine with a request waiting to replay under its id: the request merges into
    it."""
    waiting = engine._WaitingRequest(_helper_waiting(queue.eng, ["p/c"]))
    monkeypatch.setattr(queue.eng, "_restart_pending", [waiting])
    queue.release.set()
    await queue.eng._handle_run_requested(request)


async def _helper_path_pipeline_invalid(
    queue: _QueueEngine, request: engine_types.RunRequested, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pipeline is invalid: the engine refuses the request."""
    monkeypatch.setattr(queue.eng, "_pipeline_error", _PIPELINE_ERROR)
    await queue.eng._handle_run_requested(request)


async def _helper_path_missing_input_recovery(
    queue: _QueueEngine, request: engine_types.RunRequested, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing input holds a request; the request comes as the recovery once it arrives."""
    held = _helper_rpc_request(queue.eng, ["p/c"], None)
    monkeypatch.setattr(
        queue.eng,
        "_missing_dependency_run",
        engine._MissingDependencyRun(
            request=held,
            input_paths=frozenset({_MISSING_INPUT}),
            resolved_input_paths=frozenset({_MISSING_INPUT}),
        ),
    )
    monkeypatch.setattr(queue.eng, "_pipeline_error", _PIPELINE_ERROR)
    queue.release.set()
    await queue.eng._handle_run_requested(request, recover_missing=True)


async def _helper_path_reload_emptied(
    queue: _QueueEngine, request: engine_types.RunRequested, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A request waits under its id for a stage a reload removed since: the request's run
    start drops it."""
    waiting = engine._WaitingRequest(_helper_waiting(queue.eng, ["p/gone"]))
    monkeypatch.setattr(queue.eng, "_restart_pending", [waiting])
    queue.pipeline.stages.remove("p/gone")
    queue.release.set()
    await queue.eng._handle_run_requested(request)


def _helper_watched(eng: engine.Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the engine a watched one, the only kind that reloads, whose startup snapshot has
    ended."""
    eng.add_source(sources.FilesystemSource(watch_paths=[pathlib.Path()]))
    snapshot_taken = anyio.Event()
    snapshot_taken.set()
    monkeypatch.setattr(eng, "_startup_fingerprinted", snapshot_taken)


async def _helper_path_stages_removed(
    queue: _QueueEngine, request: engine_types.RunRequested, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reload removed the request's stage after the server checked it, before the watched
    engine takes the request: the engine starts no run for it."""
    _helper_watched(queue.eng, monkeypatch)
    queue.pipeline.stages.remove("p/b")
    await queue.eng._handle_run_requested(request)


def _helper_answer_outcome(
    answer: engine_types.RunReply, runs: list[_StartedRun]
) -> tuple[str, object]:
    """``answer`` as ``_PathCase.answer`` gives it; a run id that names no started run gives
    ``("run", None)``."""
    if answer["removed_stages"] is not None:
        return "removed", answer["removed_stages"]
    if answer["error"] is not None:
        return "error", answer["error"]
    run_ids = [run.run_id for run in runs]
    return "run", run_ids.index(answer["run_id"]) if answer["run_id"] in run_ids else None


# Each path out of `Engine._handle_run_requested`, which a request of `p/b` takes
_PATH_CASES = [
    pytest.param(_PathCase(_helper_path_start, [["p/b"]], ("run", 0)), id="start"),
    pytest.param(
        _PathCase(_helper_path_queue_while_running, [["p/a"], ["p/a", "p/b"]], ("run", 1)),
        id="queue-while-running",
    ),
    pytest.param(
        _PathCase(
            _helper_path_queue_while_cancelling, [["p/a"], ["p/a", "p/c", "p/b"]], ("run", 1)
        ),
        id="queue-while-cancelling",
    ),
    pytest.param(
        _PathCase(_helper_path_merge_into_a_waiting_request, [["p/c", "p/b"]], ("run", 0)),
        id="merge-into-a-waiting-request",
    ),
    pytest.param(
        _PathCase(_helper_path_pipeline_invalid, [], ("error", _PIPELINE_ERROR)),
        id="pipeline-invalid",
    ),
    pytest.param(
        _PathCase(_helper_path_missing_input_recovery, [["p/c", "p/b"]], ("run", 0)),
        id="missing-input-recovery",
    ),
    pytest.param(
        _PathCase(_helper_path_reload_emptied, [["p/b"]], ("run", 0)),
        id="request-a-reload-emptied",
    ),
    pytest.param(
        _PathCase(_helper_path_stages_removed, [], ("removed", ["p/b"])),
        id="stages-a-reload-removed",
    ),
]


@pytest.mark.anyio
@pytest.mark.parametrize("case", _PATH_CASES)
async def test_every_run_request_path_answers_once(
    monkeypatch: pytest.MonkeyPatch, case: _PathCase
) -> None:
    """Each path out of ``Engine._handle_run_requested`` answers a request's reply stream
    exactly once, with the id of the run that runs it or with the refusal."""
    send, answers = _helper_reply_stream()
    async with send, answers:
        async with _helper_queue_engine(monkeypatch) as queue:
            await case.drive(queue, _helper_rpc_request(queue.eng, ["p/b"], send), monkeypatch)
        received = _helper_answers(answers)

    assert [run.stages for run in queue.runs] == case.runs, f"the runs were {queue.runs}"
    assert [_helper_answer_outcome(answer, queue.runs) for answer in received] == [case.answer], (
        f"the reply stream got {received} for runs {queue.runs}"
    )


@pytest.mark.anyio
@pytest.mark.parametrize("case", _PATH_CASES)
async def test_every_run_request_path_without_a_reply_stream_starts_the_same_runs(
    monkeypatch: pytest.MonkeyPatch, case: _PathCase
) -> None:
    """A request with no reply stream (from the CLI, a watched change, a reload) takes each
    path out of ``Engine._handle_run_requested`` to the runs a request with one starts."""
    async with _helper_queue_engine(monkeypatch) as queue:
        await case.drive(queue, _helper_rpc_request(queue.eng, ["p/b"], None), monkeypatch)

    assert [run.stages for run in queue.runs] == case.runs, f"the runs were {queue.runs}"


@pytest.mark.anyio
async def test_only_a_request_with_a_reply_gets_an_id_in_the_queue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A watched change and a library request wait in the queue with no id; a ``run`` that asks
    for its id gets one there, and the watched change it merges with runs under it. The
    library request gets its id when its run starts."""
    send, answers = _helper_reply_stream()
    async with send, answers:
        async with _helper_queue_engine(monkeypatch) as queue:
            eng = queue.eng
            await eng._handle_run_requested(_helper_rpc_request(eng, ["p/a"], None))
            await anyio.wait_all_tasks_blocked()
            await eng._handle_run_requested(
                eng.session_request(["p/b"], force=False, reason="watch:affected")
            )
            after_watch = [waiting.request for waiting in eng._restart_pending]
            library = eng.session_request(["p/c"], force=False, reason="library")
            library["no_commit"] = True
            await eng._handle_run_requested(library)
            after_library = [waiting.request for waiting in eng._restart_pending]
            await eng._handle_run_requested(_helper_rpc_request(eng, ["p/d"], send))
            after_reply = [waiting.request for waiting in eng._restart_pending]
            queue.release.set()
        named = _helper_named_id(answers)

    assert [request["run_id"] for request in after_watch] == [None], after_watch
    assert [request["run_id"] for request in after_library] == [None, None], after_library
    assert [request["run_id"] for request in after_reply] == [named, None], after_reply
    assert [run.stages for run in queue.runs] == [["p/a"], ["p/a", "p/b", "p/d"], ["p/c"]]
    assert queue.runs[1].run_id == named, "the merged restart ran under another id than named"
    assert queue.runs[2].run_id not in (None, named, queue.runs[0].run_id), (
        f"the library request ran under {queue.runs[2].run_id}, not an id of its own"
    )


def _helper_increasing_run_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make each run id the engine makes from now on (``run_history.generate_run_id``) carry a
    time one second after the last one's, whatever the clock says: the ids sort, by their time
    (``run_history.run_id_time``) and whole, in the order the engine made them."""
    made = itertools.count()
    first = datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC)

    def _generate_run_id() -> str:
        number = next(made)
        return f"{first + datetime.timedelta(seconds=number):%Y%m%d_%H%M%S}_{number:08x}"

    monkeypatch.setattr(run_history, "generate_run_id", _generate_run_id)


@pytest.mark.anyio
async def test_cancelled_run_with_other_options_replays_under_an_id_made_before_the_restart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A restart named N cancels a one-shot run made with ``--checkout-missing``: the cancelled
    run's request replays alone, first, under an id made when the restart cancelled it, never
    the cancelled run's own and before N; then N runs. Each id the engine makes carries a later
    second than the one before, so the replay's id carries an earlier time than N only when it
    was made first."""
    _helper_increasing_run_ids(monkeypatch)
    send, answers = _helper_reply_stream()
    async with send, answers:
        async with _helper_queue_engine(monkeypatch) as queue:
            eng = queue.eng
            one_shot = eng.session_request(["p/a"], force=False, reason="cli")
            one_shot["checkout_missing"] = True
            await eng._handle_run_requested(one_shot)
            await anyio.wait_all_tasks_blocked()
            await eng._handle_run_requested(_helper_rpc_request(eng, ["p/b"], send))
            queue.release.set()
        restart_id = _helper_named_id(answers)

    assert [run.stages for run in queue.runs] == [["p/a"], ["p/a"], ["p/b"]], queue.runs
    cancelled, replay, restart = queue.runs
    assert restart.run_id == restart_id, "the restart ran under another id than its reply's"
    assert replay.run_id not in (None, cancelled.run_id, restart_id), (
        f"the replay ran under {replay.run_id}: cancelled {cancelled.run_id}, restart {restart_id}"
    )
    replay_time = run_history.run_id_time(replay.run_id or "")
    restart_time = run_history.run_id_time(restart_id)
    assert replay_time is not None and restart_time is not None, (replay.run_id, restart_id)
    assert replay_time < restart_time, (
        f"the replay's id {replay.run_id} was made after the restart's {restart_id}"
    )


async def _helper_replay_running(
    queue: _QueueEngine, send: MemoryObjectSendStream[engine_types.RunReply]
) -> anyio.Event:
    """A one-shot run A of ``p/a`` made with ``--checkout-missing`` runs; a restart Q of ``p/b``,
    whose client waits for its id on ``send``, cancels it. A ends, and the replay of A's
    request, R1, starts and stays running while Q waits. Returns the event that ends R1."""
    eng = queue.eng
    replay_release = anyio.Event()
    queue.holds[1] = replay_release
    one_shot = eng.session_request(["p/a"], force=False, reason="cli")
    one_shot["checkout_missing"] = True
    await eng._handle_run_requested(one_shot)
    await anyio.wait_all_tasks_blocked()
    await eng._handle_run_requested(_helper_rpc_request(eng, ["p/b"], send))
    queue.release.set()
    await anyio.wait_all_tasks_blocked()
    assert len(queue.runs) == 2, f"the replay had not started: {queue.runs}"
    return replay_release


def _helper_assert_runs_in_id_order(queue: _QueueEngine) -> None:
    """The runs started in the order of their ids, each under an id of its own."""
    run_ids = [run.run_id or "" for run in queue.runs]
    assert run_ids == sorted(set(run_ids)), f"the runs started out of their ids' order: {run_ids}"


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("reason", "checkout_missing", "runs"),
    [
        pytest.param(
            "watch:affected",
            False,
            [["p/a"], ["p/a"], ["p/b", "p/c"], ["p/a"]],
            id="alone",
        ),
        pytest.param(
            "library",
            True,
            [["p/a"], ["p/a"], ["p/b"], ["p/a", "p/c"]],
            id="merged",
        ),
    ],
)
async def test_cancelled_run_made_after_a_waiting_named_id_replays_after_it(
    monkeypatch: pytest.MonkeyPatch, reason: str, checkout_missing: bool, runs: list[list[str]]
) -> None:
    """A restart named Q cancels a one-shot run made with ``--checkout-missing``, whose request
    replays first, as R1, while Q waits. A request of ``p/c`` then cancels R1: R1's request
    waits again, under an id C2 made then, after Q. A watched change, whose options differ from
    R1's, joins Q, and R1's request replays alone (``alone``); a library request with R1's
    options cannot join Q and merges with R1's request under C2 (``merged``). Either way C2
    runs after Q: the runs start in the order of their ids. Each id the engine makes carries a
    later second than the one before."""
    _helper_increasing_run_ids(monkeypatch)
    send, answers = _helper_reply_stream()
    async with send, answers:
        async with _helper_queue_engine(monkeypatch) as queue:
            eng = queue.eng
            replay_release = await _helper_replay_running(queue, send)
            request = eng.session_request(["p/c"], force=False, reason=reason)
            request["checkout_missing"] = checkout_missing
            await eng._handle_run_requested(request)
            replay_release.set()
        restart_id = _helper_named_id(answers)

    assert [run.stages for run in queue.runs] == runs, (
        f"the cancelled replay did not wait for the restart named before it: {queue.runs}"
    )
    assert queue.runs[2].run_id == restart_id, "the restart ran under another id than its reply's"
    _helper_assert_runs_in_id_order(queue)


@pytest.mark.anyio
async def test_runs_start_in_the_order_of_their_ids_across_two_cancels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A one-shot run A made with ``--checkout-missing`` runs under #0. A restart Q1 that asks
    for its id cancels it: A's request waits under C1 = #1, Q1 under #2. A ends, and C1 replays
    as R1. A watched change W cancels R1: R1's request waits under C2 = #3, and W joins Q1. R1
    ends: C2 waits after Q1, which runs with W under #2. A watched change V cancels that run:
    its request waits under C3 = #4, and V, whose options differ from C2's, waits alone. That
    run ends: C3 joins V and waits after C2, whose id is earlier. Each id the engine makes
    carries a later second than the one before, and the runs start in the order of their
    ids."""
    _helper_increasing_run_ids(monkeypatch)
    send, answers = _helper_reply_stream()
    async with send, answers:
        async with _helper_queue_engine(monkeypatch) as queue:
            eng = queue.eng
            restart_release = anyio.Event()
            queue.holds[2] = restart_release
            replay_release = await _helper_replay_running(queue, send)
            await eng._handle_run_requested(
                eng.session_request(["p/c"], force=False, reason="watch:affected")
            )
            replay_release.set()
            # R1 ends, and Q1 with W starts and stays running
            await anyio.wait_all_tasks_blocked()
            restart_started = len(queue.runs)
            await eng._handle_run_requested(
                eng.session_request(["p/d"], force=False, reason="watch:affected")
            )
            restart_release.set()
        restart_id = _helper_named_id(answers)

    assert restart_started == 3, f"the runs were {queue.runs}"
    assert [run.stages for run in queue.runs] == [
        ["p/a"],
        ["p/a"],
        ["p/b", "p/c"],
        ["p/a"],
        ["p/b", "p/c", "p/d"],
    ], f"a cancelled run's request did not wait for the earlier id before it: {queue.runs}"
    assert queue.runs[2].run_id == restart_id, "the restart ran under another id than its reply's"
    _helper_assert_runs_in_id_order(queue)


def _helper_emitted(eng: engine.Engine) -> list[tuple[object, object, object]]:
    """The type, the state (None for an event of no state) and the run id of each event ``eng``
    has emitted that no one has read, oldest first."""
    output = eng._output_recv
    assert output is not None, "the engine has no output stream"
    emitted = list[tuple[object, object, object]]()
    with contextlib.suppress(anyio.WouldBlock):
        while True:
            event: dict[str, object] = dict(output.receive_nowait())
            emitted.append((event["type"], event.get("state"), event["run_id"]))
    return emitted


@pytest.mark.anyio
async def test_emptied_request_ends_after_the_run_in_progress(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run A is in progress, as one is that started while a deferred reload imported the
    edited code, when the reload drops a request that waits under B, a named id, because it
    removed every stage of it. B's end, ``active`` then ``idle`` with B's id, comes right after
    A's own ``idle``, with no event between B's two: a client that waits on A sees A's end, and
    one that waits on B sees B's."""
    async with _helper_queue_engine(monkeypatch) as queue:
        eng = queue.eng
        await eng._handle_run_requested(_helper_rpc_request(eng, ["p/a"], None))
        await anyio.wait_all_tasks_blocked()
        emptied = _helper_waiting(eng, ["p/gone"])
        monkeypatch.setattr(eng, "_restart_pending", [engine._WaitingRequest(emptied)])
        queue.pipeline.stages.remove("p/gone")
        # The drop the reload makes once its import ends (`Engine._reload_and_rerun`)
        await eng._drop_removed_stages_from_queue()
        queue.release.set()
        await anyio.wait_all_tasks_blocked()
        emitted = _helper_emitted(eng)

    run_a, run_b = queue.runs[0].run_id, emptied["run_id"]
    assert emitted == [
        ("engine_state_changed", engine_types.EngineState.ACTIVE, run_a),
        ("engine_state_changed", engine_types.EngineState.IDLE, run_a),
        ("engine_state_changed", engine_types.EngineState.ACTIVE, run_b),
        ("engine_state_changed", engine_types.EngineState.IDLE, run_b),
    ], f"A is {run_a}, B is {run_b}; the engine emitted {emitted}"


async def _helper_restart_emptied_by_a_reload(queue: _QueueEngine) -> None:
    """Run R of ``p/a`` and ``p/gone`` is in progress, as one is that started while a deferred
    reload imported the edited code. A restart S of ``p/gone`` cancels R, so R's request waits
    apart to replay. Then the reload, once its import ends, removes ``p/gone``: that empties S,
    and the reload starts no re-run (``Engine._drop_removed_stages_from_queue``). R still runs,
    and nothing waits in the queue."""
    eng = queue.eng
    await eng._handle_run_requested(_helper_rpc_request(eng, ["p/a", "p/gone"], None))
    await anyio.wait_all_tasks_blocked()
    await eng._handle_run_requested(_helper_rpc_request(eng, ["p/gone"], None))
    queue.pipeline.stages.remove("p/gone")
    # The drop the reload makes once its import ends (`Engine._reload_and_rerun`)
    await eng._drop_removed_stages_from_queue()


@pytest.mark.anyio
async def test_cancelled_run_replays_at_its_end_when_a_reload_empties_its_restart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R's request waits apart to replay after a restart S cancelled R, and a reload removed
    every stage of S, so nothing waits in the queue when R ends. R's request still replays at
    R's end, with no further input: its stage that the pipeline still has runs at once under a
    new id, whose ``active`` ends R."""
    async with _helper_queue_engine(monkeypatch) as queue:
        await _helper_restart_emptied_by_a_reload(queue)
        queue.release.set()
        await anyio.wait_all_tasks_blocked()
        emitted = _helper_emitted(queue.eng)

    assert [run.stages for run in queue.runs] == [["p/a", "p/gone"], ["p/a"]], (
        f"R's request did not replay at R's end: the runs were {queue.runs}"
    )
    run_r, replay = (run.run_id for run in queue.runs)
    assert replay not in (run_r, None), f"R ran under {run_r}, its replay under {replay}"
    assert emitted == [
        ("engine_state_changed", engine_types.EngineState.ACTIVE, run_r),
        ("engine_state_changed", engine_types.EngineState.ACTIVE, replay),
        ("engine_state_changed", engine_types.EngineState.IDLE, replay),
    ], f"R is {run_r}, its replay {replay}; the engine emitted {emitted}"


@pytest.mark.anyio
async def test_explicit_cancel_drops_the_cancelled_run_when_a_reload_empties_its_restart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same queue as in the test above, then an explicit ``cancel``: it drops R's request,
    so nothing replays at R's end, and R's ``idle``, with R's id, ends R."""
    async with _helper_queue_engine(monkeypatch) as queue:
        await _helper_restart_emptied_by_a_reload(queue)
        await queue.eng._handle_input_event(engine_types.CancelRequested(type="cancel_requested"))
        queue.release.set()
        await anyio.wait_all_tasks_blocked()
        emitted = _helper_emitted(queue.eng)

    assert [run.stages for run in queue.runs] == [["p/a", "p/gone"]], (
        f"R's own stages replayed after an explicit cancel: the runs were {queue.runs}"
    )
    run_r = queue.runs[0].run_id
    assert emitted == [
        ("engine_state_changed", engine_types.EngineState.ACTIVE, run_r),
        ("engine_state_changed", engine_types.EngineState.IDLE, run_r),
    ], f"R is {run_r}; the engine emitted {emitted}"


class _RemovedCase(NamedTuple):
    """A ``run`` of ``stages``, with ``return_run_id``, of which a reload removes ``removed``
    while it waits in the engine's input stream: ``runs`` holds the stages of each run that
    starts, and ``reply`` the run's reply as ``_helper_run_reply_outcome`` gives it."""

    stages: list[str]
    removed: list[str]
    return_run_id: bool
    runs: list[list[str]]
    reply: tuple[str, object]


def _helper_run_reply_outcome(
    reply: dict[str, object], runs: list[_StartedRun]
) -> tuple[str, object]:
    """A ``run`` reply as ``_RemovedCase.reply`` gives it: ``("accepted", None)``, ``("run",
    <index of the run it names>)`` or ``("error", <its error>)``; a run id that names no started
    run gives ``("run", None)``."""
    if "error" in reply:
        return "error", reply["error"]
    if reply["result"] == "accepted":
        return "accepted", None
    run_id = _helper_named_run(reply)
    run_ids = [run.run_id for run in runs]
    return "run", run_ids.index(run_id) if run_id in run_ids else None


_REMOVED_CASES = [
    pytest.param(
        _RemovedCase(["p/a", "p/gone"], ["p/gone"], False, [["p/a"]], ("accepted", None)),
        id="some-left",
    ),
    pytest.param(
        _RemovedCase(["p/a", "p/gone"], ["p/gone"], True, [["p/a"]], ("run", 0)),
        id="some-left-with-return-run-id",
    ),
    pytest.param(
        _RemovedCase(["p/d", "p/gone"], ["p/d", "p/gone"], False, [], ("accepted", None)),
        id="none-left",
    ),
    pytest.param(
        _RemovedCase(
            ["p/d", "p/gone"],
            ["p/d", "p/gone"],
            True,
            [],
            ("error", {"code": -32001, "message": "Unknown stages: p/d, p/gone"}),
        ),
        id="none-left-with-return-run-id",
    ),
    # An empty list names every stage, as no list does: no reload can leave it with none
    pytest.param(
        _RemovedCase([], ["p/gone"], True, [[]], ("run", 0)),
        id="empty-list-with-return-run-id",
    ),
]


@pytest.mark.anyio
@pytest.mark.parametrize("case", _REMOVED_CASES)
async def test_run_drops_the_stages_a_reload_removed_while_it_waited_for_the_engine(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, case: _RemovedCase
) -> None:
    """A ``run`` passes the server's stage check; then a reload removes some or all of its
    stages while the request waits in the watched engine's input stream. The engine takes the
    request without those stages: it runs the stages left, or, with none left, it starts no run
    and a client that waits for an id gets -32001 naming the stages. The connection then
    answers its next request. The reload is a change of the stand-in pipeline, as in the other
    tests of the restart queue: the test drives the engine's input loop itself, so the engine
    takes the request after the reload for certain, which a served engine's own loop does not
    let a test arrange."""
    socket_path = tmp_path / "agent.sock"
    async with _helper_queue_engine(monkeypatch) as queue:
        eng = queue.eng
        _helper_watched(eng, monkeypatch)
        # The server checks a run's stages against the engine's loaded pipeline
        monkeypatch.setattr(eng, "_pipeline", queue.pipeline)
        queue.release.set()
        async with (
            _helper_serving(socket_path, agent_rpc.AgentRpcHandler(engine=eng)) as engine_queue,
            await _Connection.open(socket_path) as connection,
        ):
            params = {"stages": case.stages, "return_run_id": case.return_run_id}
            await connection.send({"jsonrpc": "2.0", "method": "run", "params": params, "id": 1})
            with anyio.fail_after(_TIMEOUT):
                request = await engine_queue.receive()
            for stage in case.removed:
                queue.pipeline.stages.remove(stage)
            # The drop the reload makes once its import ends (`Engine._reload_and_rerun`)
            await eng._drop_removed_stages_from_queue()
            await eng._handle_input_event(request)
            reply = await connection.reply()
            later = await connection.replies_before_probe()

    assert [run.stages for run in queue.runs] == case.runs, f"the runs were {queue.runs}"
    assert _helper_run_reply_outcome(reply, queue.runs) == case.reply, f"the run got {reply}"
    assert later == [], f"the connection answered other lines before its next request: {later}"


@pytest.mark.anyio
async def test_cancelled_run_merged_with_a_queued_request_drops_the_stages_a_reload_removed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run R of ``p/a`` is in progress; a restart Q of ``p/b`` and ``p/gone`` cancels it, so R's
    request waits apart to replay. Then ``p/gone`` leaves the pipeline while Q still names it in
    the queue: the test removes it from the stand-in pipeline and leaves the queue as it is, and
    the engine, which has no file watcher, takes each request as it comes. At R's end R's
    request merges with Q (``Engine._queue_cancelled_request``), and the merged run runs ``p/a``
    and ``p/b``: without ``p/gone``, whose ``StageNotFoundError`` would end the engine."""
    async with _helper_queue_engine(monkeypatch) as queue:
        eng = queue.eng
        await eng._handle_run_requested(_helper_rpc_request(eng, ["p/a"], None))
        await anyio.wait_all_tasks_blocked()
        await eng._handle_run_requested(_helper_rpc_request(eng, ["p/b", "p/gone"], None))
        queue.pipeline.stages.remove("p/gone")
        queue.release.set()

    assert [run.stages for run in queue.runs] == [["p/a"], ["p/a", "p/b"]], (
        f"the merged replay kept a stage the pipeline lacks: the runs were {queue.runs}"
    )


@pytest.mark.anyio
async def test_queued_empty_stage_list_stays_every_stage_when_a_request_joins_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run R of ``p/a`` is in progress; a restart Q with ``stages`` ``[]``, which names every
    stage as no list does, cancels it, and a later request of ``p/b`` joins Q in the queue. The
    merge keeps every stage (``Engine._merge_run_requests``), and so does R's request merged into
    it at R's end: the replay runs every stage, not ``p/a`` and ``p/b`` alone."""
    async with _helper_queue_engine(monkeypatch) as queue:
        eng = queue.eng
        await eng._handle_run_requested(_helper_rpc_request(eng, ["p/a"], None))
        await anyio.wait_all_tasks_blocked()
        await eng._handle_run_requested(_helper_rpc_request(eng, [], None))
        await eng._handle_run_requested(_helper_rpc_request(eng, ["p/b"], None))
        queue.release.set()

    assert [run.stages for run in queue.runs] == [["p/a"], None], (
        f"the replay of a request for every stage ran fewer: the runs were {queue.runs}"
    )


async def _helper_run_that_starts_a_stage(
    queue: _QueueEngine, **options: object
) -> dict[str, object]:
    """A run of ``queue`` (``_QueueEngine.orchestrate``) that, once it may end, reports that its
    first stage started, as a run whose stage ran does."""
    result = await queue.orchestrate(**options)
    stage = cast("list[str]", options["stages"])[0]
    await queue.eng.emit(
        engine_types.StageStarted(type="stage_started", stage=stage, index=1, total=1)
    )
    return result


def _helper_hold_the_idle_send(
    eng: engine.Engine, monkeypatch: pytest.MonkeyPatch
) -> tuple[anyio.Event, anyio.Event]:
    """Hold the first send of an ``idle`` event, which ends a run (``Engine._emit_idle``), until
    the test sets the second event; the first is set when the send is reached."""
    reached, release = anyio.Event(), anyio.Event()
    send_stamped = eng._send_stamped

    async def held(event: engine_types.OutputEvent, run_id: str) -> None:
        if (
            not reached.is_set()
            and event["type"] == "engine_state_changed"
            and event["state"] == engine_types.EngineState.IDLE
        ):
            reached.set()
            await release.wait()
        await send_stamped(event, run_id)

    monkeypatch.setattr(eng, "_send_stamped", held)
    return reached, release


class _HeldCondition(anyio.Condition):
    """An idle condition (``Engine._idle_condition``) whose first entry waits until the test
    sets ``entry_released``; ``entry_reached`` is set when a task first enters it."""

    entry_reached: anyio.Event
    entry_released: anyio.Event

    def __init__(self, entry_reached: anyio.Event, entry_released: anyio.Event) -> None:
        super().__init__()
        self.entry_reached = entry_reached
        self.entry_released = entry_released

    @override
    async def __aenter__(self) -> None:
        self.entry_reached.set()
        await self.entry_released.wait()
        await super().__aenter__()


def _helper_hold_the_idle_condition(
    eng: engine.Engine, monkeypatch: pytest.MonkeyPatch
) -> tuple[anyio.Event, anyio.Event]:
    """Hold the first entry into the condition a run's end notifies (``Engine._idle_condition``)
    until the test sets the second event; the first is set when the entry is reached."""
    reached, release = anyio.Event(), anyio.Event()
    monkeypatch.setattr(eng, "_idle_condition", _HeldCondition(reached, release))
    return reached, release


class _ReloadThatStartsNoRun:
    """A stand-in for ``Engine._handle_code_or_config_changed``: a valid reload that starts no
    re-run (as when the edit leaves none of the session's targets). It records the paths of
    each reload in ``paths``."""

    paths: list[list[str]]

    def __init__(self) -> None:
        self.paths = list[list[str]]()

    async def __call__(self, event: engine_types.CodeOrConfigChanged) -> None:
        self.paths.append(event["paths"])


class _RunEnd(NamedTuple):
    """What the engine showed when a ``run`` C reached it while run A ended: A's id, the id C's
    reply named, the id of each run in the order the runs started, each event the engine
    emitted (``_helper_emitted``), and the paths of each reload that A's end made."""

    run_a: str | None
    run_c: str
    started: list[str | None]
    emitted: list[tuple[object, object, object]]
    reloads: list[list[str]]


async def _helper_run_ends_as_a_run_starts(
    monkeypatch: pytest.MonkeyPatch,
    hold: Callable[[engine.Engine, pytest.MonkeyPatch], tuple[anyio.Event, anyio.Event]],
    reload_pending: set[str] | None,
) -> _RunEnd:
    """Run A of ``p/a`` ends with ``reload_pending`` deferred to its end (None: no reload),
    which A's end replays through ``_ReloadThatStartsNoRun``. While ``hold`` holds A's end, a
    ``run`` C of ``p/b`` that asks for its id reaches the engine, as the input loop takes it.
    Each run reports that its stage started (``_helper_run_that_starts_a_stage``). Returns what
    the engine showed once C has ended."""
    reloads = _ReloadThatStartsNoRun()
    send, answers = _helper_reply_stream()
    async with send, answers:
        async with _helper_queue_engine(monkeypatch) as queue:
            eng = queue.eng
            monkeypatch.setattr(
                eng,
                "_orchestrate_execution",
                functools.partial(_helper_run_that_starts_a_stage, queue),
            )
            monkeypatch.setattr(eng, "_handle_code_or_config_changed", reloads)
            queue.holds[1] = anyio.Event()
            reached, release = hold(eng, monkeypatch)
            await eng._handle_run_requested(_helper_rpc_request(eng, ["p/a"], None))
            await anyio.wait_all_tasks_blocked()
            monkeypatch.setattr(eng, "_reload_pending", reload_pending)
            queue.release.set()
            with anyio.fail_after(_TIMEOUT):
                await reached.wait()
            # C reaches the engine while A's end is held, as the input loop takes it
            async with anyio.create_task_group() as tg:
                tg.start_soon(eng._handle_run_requested, _helper_rpc_request(eng, ["p/b"], send))
                await anyio.wait_all_tasks_blocked()
                release.set()
            await anyio.wait_all_tasks_blocked()
            queue.holds[1].set()
            await anyio.wait_all_tasks_blocked()
            emitted = _helper_emitted(eng)
        run_c = _helper_named_id(answers)
    return _RunEnd(
        run_a=queue.runs[0].run_id,
        run_c=run_c,
        started=[run.run_id for run in queue.runs],
        emitted=emitted,
        reloads=reloads.paths,
    )


# Where the end of run A waits while a ``run`` C reaches the engine
_RUN_END_HOLDS = [
    pytest.param(_helper_hold_the_idle_send, id="idle-send"),
    pytest.param(_helper_hold_the_idle_condition, id="idle-condition"),
]


@pytest.mark.anyio
@pytest.mark.parametrize("hold", _RUN_END_HOLDS)
async def test_run_that_starts_as_a_run_ends_carries_the_id_its_reply_named(
    monkeypatch: pytest.MonkeyPatch,
    hold: Callable[[engine.Engine, pytest.MonkeyPatch], tuple[anyio.Event, anyio.Event]],
) -> None:
    """A ``run`` C that asks for its id reaches the engine while run A ends: while A's ``idle``
    is sent, or while A's end waits to notify the tasks that wait for the engine to be idle.
    A's ``idle`` comes before C's ``active``, with A's id. C runs under the id its reply named,
    which its run-history record takes (``Engine._orchestrate_execution``), and its stage event
    and its ``idle`` carry that id, with no ``engine_state_changed`` event between C's
    ``active`` and its ``idle``."""
    end = await _helper_run_ends_as_a_run_starts(monkeypatch, hold, None)

    assert end.reloads == [], f"A's end reloaded {end.reloads} with no reload deferred to it"
    assert end.emitted == [
        ("engine_state_changed", engine_types.EngineState.ACTIVE, end.run_a),
        ("stage_started", None, end.run_a),
        ("engine_state_changed", engine_types.EngineState.IDLE, end.run_a),
        ("engine_state_changed", engine_types.EngineState.ACTIVE, end.run_c),
        ("stage_started", None, end.run_c),
        ("engine_state_changed", engine_types.EngineState.IDLE, end.run_c),
    ], f"A is {end.run_a}, C's reply named {end.run_c}; the engine emitted {end.emitted}"
    assert end.started == [end.run_a, end.run_c], (
        f"C's reply named {end.run_c}, but the runs started under {end.started}"
    )


@pytest.mark.anyio
@pytest.mark.parametrize("hold", _RUN_END_HOLDS)
async def test_run_that_starts_as_a_run_ends_after_a_reload_that_starts_no_run_carries_its_id(
    monkeypatch: pytest.MonkeyPatch,
    hold: Callable[[engine.Engine, pytest.MonkeyPatch], tuple[anyio.Event, anyio.Event]],
) -> None:
    """As in the test above, but a reload of pipeline.py was deferred to A's end, and A's end
    replays it first: a valid reload that starts no re-run (as when the edit leaves none of the
    session's targets). A's ``idle``, which comes after a replay, carries no id, and it still
    comes before C's ``active``; C runs under the id its reply named, and its stage event and
    its ``idle`` carry that id."""
    end = await _helper_run_ends_as_a_run_starts(monkeypatch, hold, {"pipeline.py"})

    assert end.reloads == [["pipeline.py"]], f"A's end reloaded {end.reloads}"
    assert end.emitted == [
        ("engine_state_changed", engine_types.EngineState.ACTIVE, end.run_a),
        ("stage_started", None, end.run_a),
        ("engine_state_changed", engine_types.EngineState.IDLE, ""),
        ("engine_state_changed", engine_types.EngineState.ACTIVE, end.run_c),
        ("stage_started", None, end.run_c),
        ("engine_state_changed", engine_types.EngineState.IDLE, end.run_c),
    ], f"A is {end.run_a}, C's reply named {end.run_c}; the engine emitted {end.emitted}"
    assert end.started == [end.run_a, end.run_c], (
        f"C's reply named {end.run_c}, but the runs started under {end.started}"
    )


# =============================================================================
# `set_on_error` and the requests that wait
# =============================================================================


async def _helper_set_on_error(eng: engine.Engine, mode: types.OnError) -> None:
    """Send ``set_on_error`` with ``mode`` to a server of ``eng``, as the TUI does; the server
    must accept it."""
    source = agent_rpc.AgentRpcSource(
        socket_path=pathlib.Path("unused.sock"), handler=agent_rpc.AgentRpcHandler(engine=eng)
    )
    send, receive = anyio.create_memory_object_stream[engine_types.InputEvent](1)
    async with send, receive:
        reply = await source._handle_request(
            {"jsonrpc": "2.0", "method": "set_on_error", "params": {"mode": mode.value}, "id": 1},
            send,
        )
    assert reply == {"jsonrpc": "2.0", "result": True, "id": 1}, f"set_on_error got {reply}"


@pytest.mark.anyio
async def test_set_on_error_reaches_a_queued_restart(monkeypatch: pytest.MonkeyPatch) -> None:
    """``set_on_error`` with ``keep_going`` while a restart is queued under Q: the restart runs
    with ``keep_going``, under Q."""
    send, answers = _helper_reply_stream()
    async with send, answers:
        async with _helper_queue_engine(monkeypatch) as queue:
            eng = queue.eng
            await eng._handle_run_requested(_helper_rpc_request(eng, ["p/a"], None))
            await anyio.wait_all_tasks_blocked()
            await eng._handle_run_requested(_helper_rpc_request(eng, ["p/b"], send))
            # An explicit cancel keeps the cancelled run's request out: the restart replays alone
            await eng._handle_input_event(engine_types.CancelRequested(type="cancel_requested"))
            await _helper_set_on_error(eng, types.OnError.KEEP_GOING)
            queue.release.set()
        received = _helper_answers(answers)

    assert [(run.stages, run.on_error) for run in queue.runs] == [
        (["p/a"], types.OnError.FAIL),
        (["p/b"], types.OnError.KEEP_GOING),
    ], f"the queued restart did not take the new mode: {queue.runs}"
    assert received == [{"run_id": queue.runs[1].run_id, "error": None, "removed_stages": None}], (
        f"the restart ran under another id than its reply's: {received}"
    )


async def _helper_held_by_a_cancel(queue: _QueueEngine, monkeypatch: pytest.MonkeyPatch) -> None:
    """A ``--no-commit`` request cancels the running run, whose request waits apart to replay
    first, alone, as their options differ; ``set_on_error`` comes while it waits."""
    eng = queue.eng
    await eng._handle_run_requested(_helper_rpc_request(eng, ["p/a"], None))
    await anyio.wait_all_tasks_blocked()
    other_options = eng.session_request(["p/b"], force=False, reason="library")
    other_options["no_commit"] = True
    await eng._handle_run_requested(other_options)
    await _helper_set_on_error(eng, types.OnError.KEEP_GOING)
    queue.release.set()


async def _helper_held_by_a_missing_input(
    queue: _QueueEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run stopped on a missing input holds its request; ``set_on_error`` comes while it
    waits, then the input arrives and the engine runs the request it holds."""
    eng = queue.eng
    monkeypatch.setattr(
        eng,
        "_missing_dependency_run",
        engine._MissingDependencyRun(
            request=_helper_rpc_request(eng, ["p/a"], None),
            input_paths=frozenset({_MISSING_INPUT}),
            resolved_input_paths=frozenset({_MISSING_INPUT}),
        ),
    )
    monkeypatch.setattr(eng, "_pipeline_error", _PIPELINE_ERROR)
    await _helper_set_on_error(eng, types.OnError.KEEP_GOING)
    queue.release.set()
    held = eng._missing_dependency_run
    assert held is not None, "set_on_error dropped the request the missing input holds"
    await eng._handle_run_requested(held.request, recover_missing=True)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("hold", "runs"),
    [
        pytest.param(
            _helper_held_by_a_cancel,
            [
                (["p/a"], types.OnError.FAIL),
                (["p/a"], types.OnError.KEEP_GOING),
                (["p/b"], types.OnError.KEEP_GOING),
            ],
            id="replay",
        ),
        pytest.param(
            _helper_held_by_a_missing_input,
            [(["p/a"], types.OnError.KEEP_GOING)],
            id="missing-input",
        ),
    ],
)
async def test_set_on_error_reaches_a_held_request(
    monkeypatch: pytest.MonkeyPatch,
    hold: Callable[[_QueueEngine, pytest.MonkeyPatch], Awaitable[None]],
    runs: list[tuple[list[str], types.OnError]],
) -> None:
    """``set_on_error`` with ``keep_going`` while a cancel or a missing input holds a request
    back: the request runs with ``keep_going`` when it starts."""
    async with _helper_queue_engine(monkeypatch) as queue:
        await hold(queue, monkeypatch)

    assert [(run.stages, run.on_error) for run in queue.runs] == runs, (
        f"the held request did not take the new mode: {queue.runs}"
    )


@pytest.mark.anyio
async def test_set_on_error_merges_no_two_waiting_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two requests wait under Q1 (mode ``fail``) and Q2 (mode ``keep_going``); ``set_on_error``
    with ``keep_going`` gives both its mode, and they stay two runs under Q1 and Q2 although
    their options are now equal. A request made later joins the first, Q1."""
    first_send, first_answers = _helper_reply_stream()
    second_send, second_answers = _helper_reply_stream()
    third_send, third_answers = _helper_reply_stream()
    async with first_send, first_answers, second_send, second_answers, third_send, third_answers:
        async with _helper_queue_engine(monkeypatch) as queue:
            eng = queue.eng
            await eng._handle_run_requested(_helper_rpc_request(eng, ["p/a"], None))
            await anyio.wait_all_tasks_blocked()
            await eng._handle_run_requested(_helper_rpc_request(eng, ["p/b"], first_send))
            keep_going = _helper_rpc_request(eng, ["p/c"], second_send)
            keep_going["on_error"] = types.OnError.KEEP_GOING
            await eng._handle_run_requested(keep_going)
            # An explicit cancel keeps the cancelled run's request out of both replays
            await eng._handle_input_event(engine_types.CancelRequested(type="cancel_requested"))
            await _helper_set_on_error(eng, types.OnError.KEEP_GOING)
            await eng._handle_run_requested(_helper_rpc_request(eng, ["p/d"], third_send))
            queue.release.set()
        received = [
            _helper_answers(answers) for answers in (first_answers, second_answers, third_answers)
        ]

    assert [(run.stages, run.on_error) for run in queue.runs] == [
        (["p/a"], types.OnError.FAIL),
        (["p/b", "p/d"], types.OnError.KEEP_GOING),
        (["p/c"], types.OnError.KEEP_GOING),
    ], f"the waiting requests merged or kept their modes: {queue.runs}"
    first, second = (run.run_id for run in queue.runs[1:])
    assert received == [
        [{"run_id": first, "error": None, "removed_stages": None}],
        [{"run_id": second, "error": None, "removed_stages": None}],
        [{"run_id": first, "error": None, "removed_stages": None}],
    ], f"the replies named {received}; the runs were {queue.runs}"
    assert first != second, "the two waiting requests ran under one id"


@pytest.mark.anyio
async def test_set_on_error_during_a_run_reaches_its_restart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``set_on_error`` with ``keep_going`` during a run, then a restart cancels that run: the
    run kept ``fail``; one run under the restart's id, with ``keep_going``, runs its stages and
    the cancelled run's."""
    send, answers = _helper_reply_stream()
    async with send, answers:
        async with _helper_queue_engine(monkeypatch) as queue:
            eng = queue.eng
            await eng._handle_run_requested(_helper_rpc_request(eng, ["p/a"], None))
            await anyio.wait_all_tasks_blocked()
            await _helper_set_on_error(eng, types.OnError.KEEP_GOING)
            await eng._handle_run_requested(_helper_rpc_request(eng, ["p/b"], send))
            queue.release.set()
        received = _helper_answers(answers)

    assert [(run.stages, run.on_error) for run in queue.runs] == [
        (["p/a"], types.OnError.FAIL),
        (["p/a", "p/b"], types.OnError.KEEP_GOING),
    ], f"the restart did not take the new mode, or the running run changed: {queue.runs}"
    assert received == [{"run_id": queue.runs[1].run_id, "error": None, "removed_stages": None}], (
        f"the restart ran under another id than its reply's: {received}"
    )


@pytest.mark.anyio
async def test_set_on_error_reaches_a_run_request_still_in_the_input_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An RPC ``run`` sent into the engine's input stream before a ``set_on_error`` with
    ``keep_going`` is accepted, and taken by the engine after that reply, runs with
    ``keep_going``. A one-shot run's request (``OneShotSource``), made with its own mode
    ``fail`` and taken after the same reply, keeps ``fail``."""
    async with _helper_queue_engine(monkeypatch) as queue:
        eng = queue.eng
        source = agent_rpc.AgentRpcSource(
            socket_path=pathlib.Path("unused.sock"), handler=agent_rpc.AgentRpcHandler(engine=eng)
        )
        send, input_stream = anyio.create_memory_object_stream[engine_types.InputEvent](
            _ENGINE_QUEUE
        )
        async with send, input_stream:
            reply = await source._handle_request({"jsonrpc": "2.0", "method": "run", "id": 1}, send)
            one_shot = sources.OneShotSource(
                stages=["p/b"], force=False, reason="cli", on_error=types.OnError.FAIL
            )
            await one_shot.run(send)
            await _helper_set_on_error(eng, types.OnError.KEEP_GOING)
            queue.release.set()
            # The engine takes each request after the reply, as its input loop does; each run
            # ends before it takes the next
            for _ in range(2):
                await eng._handle_input_event(input_stream.receive_nowait())
                await anyio.wait_all_tasks_blocked()

    assert reply == {"jsonrpc": "2.0", "result": "accepted", "id": 1}, f"run got {reply}"
    assert [(run.stages, run.on_error) for run in queue.runs] == [
        (None, types.OnError.KEEP_GOING),
        (["p/b"], types.OnError.FAIL),
    ], f"the requests in the input stream ran with {queue.runs}"


# =============================================================================
# A served engine that runs its stages in workers
# =============================================================================

# The longest a test waits for a served engine to reach an event, in seconds: a run starts
# worker processes
_RUN_TIMEOUT = 60

# demo/slow and demo/twin wait while the file HOLD exists; demo/after reads demo/slow's output
_HELD_SOURCE = """\
import os
import time

from pivot.compose import Pipeline, stage

HOLD = {hold!r}


@stage
def slow() -> str:
    while os.path.exists(HOLD):
        time.sleep(0.05)
    return "slow"


@stage
def after(text: str) -> str:
    return text + "-after"


@stage
def twin() -> str:
    while os.path.exists(HOLD):
        time.sleep(0.05)
    return "twin"


@stage
def other() -> str:
    return "other"


with Pipeline("demo") as pipeline:
    after(slow())
    twin()
{other_call}"""

_OTHER_CALL = "    other()\n"


def _helper_held_source(hold: pathlib.Path, *, other_call: str = _OTHER_CALL) -> str:
    """``_HELD_SOURCE`` for the file ``hold``; an empty ``other_call`` leaves demo/other out."""
    return _HELD_SOURCE.format(hold=str(hold), other_call=other_call)


# A run of every stage after its inputs change (held.txt, redone.txt, stopped.txt) ends each
# stage its own way: demo/held waits while the file HOLD exists, demo/kept is cached, demo/redone
# runs, demo/broken fails, demo/after_broken is blocked, and demo/stopped can be cancelled
_COMPLETIONS_SOURCE = """\
import os
import time

from pivot.compose import Pipeline, stage

HOLD = {hold!r}


@stage
def held(text: str) -> str:
    while os.path.exists(HOLD):
        time.sleep(0.05)
    return text


@stage
def kept() -> str:
    return "kept"


@stage
def redone(text: str) -> str:
    return text


@stage
def broken() -> str:
    raise RuntimeError("broken on purpose")


@stage
def after_broken(text: str) -> str:
    return text


@stage
def stopped(text: str) -> str:
    return text


with Pipeline("demo") as pipeline:
    held(pipeline.input("held.txt"))
    kept()
    redone(pipeline.input("redone.txt"))
    after_broken(broken())
    stopped(pipeline.input("stopped.txt"))
"""

_COMPLETIONS_INPUTS = {
    "data/raw/held.txt": "1",
    "data/raw/redone.txt": "1",
    "data/raw/stopped.txt": "1",
}

# demo/cut is mapped over demo/plan's files a.txt and b.txt (instances demo/cut@a, demo/cut@b);
# demo/plan waits while HOLD_PLAN exists, each instance while HOLD_CUT exists
_MAPPED_SOURCE = """\
import os
import time
from typing import Annotated

from pivot.compose import Pipeline, directory, stage

HOLD_PLAN = {hold_plan!r}
HOLD_CUT = {hold_cut!r}


@stage
def plan() -> Annotated[dict[str, str], directory]:
    while os.path.exists(HOLD_PLAN):
        time.sleep(0.05)
    return {{"a.txt": "a", "b.txt": "b"}}


@stage
def cut(entry: str) -> str:
    while os.path.exists(HOLD_CUT):
        time.sleep(0.05)
    return entry


with Pipeline("demo") as pipeline:
    cut(pipeline.map(plan()))
"""

_INSTANCES = ("demo/cut@a", "demo/cut@b")


def _helper_project(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    source: str,
    files: Mapping[str, str] | None = None,
) -> PipelineLike:
    """A project at ``tmp_path/project``, resolved as the paths in its pipeline's messages are,
    with ``source`` as its ``pipeline.py`` and ``files`` (each path relative to its root, with
    its text); it is the project root and the working directory. Returns its pipeline."""
    pipeline = helpers.discover_project(tmp_path.resolve(), monkeypatch, files or {}, source)
    monkeypatch.chdir(project.get_project_root())
    return pipeline


@dataclasses.dataclass(frozen=True)
class _Served:
    """An engine served on the project's socket as ``pivot repro --watch --serve`` serves its
    own: its stages run in workers, and its events reach ``events_since`` through an
    ``EventBuffer``. Its session's error mode is ``fail``."""

    eng: engine.Engine
    socket_path: pathlib.Path


@contextlib.asynccontextmanager
async def _helper_served(
    pipeline: PipelineLike,
    *,
    watch: bool = False,
    all_pipelines: bool = False,
    max_workers: int = 2,
) -> AsyncIterator[_Served]:
    """Run an engine of ``pipeline`` with its server at ``.pivot/agent.sock`` while the block
    runs. With ``watch`` it also watches the project, as a watch session does, and the block
    starts once its startup snapshot is taken. No run starts until a client asks for one."""
    root = project.get_project_root()
    socket_path = root / _SOCKET
    buffer = agent_rpc.EventBuffer()
    ready = threading.Event()
    async with engine.Engine(
        pipeline=pipeline, all_pipelines=all_pipelines, max_workers=max_workers
    ) as eng:
        eng.add_sink(buffer)
        eng.add_source(
            agent_rpc.AgentRpcSource(
                socket_path=socket_path,
                handler=agent_rpc.AgentRpcHandler(engine=eng, event_buffer=buffer),
                ready=ready,
            )
        )
        if watch:
            eng.add_source(sources.FilesystemSource(watch_paths=[root], debounce_ms=50))
        async with anyio.create_task_group() as tg:
            tg.start_soon(functools.partial(eng.run, exit_on_completion=False))
            with anyio.fail_after(_RUN_TIMEOUT):
                while not ready.is_set():
                    await anyio.sleep(0.01)
                await eng.wait_for_fingerprints()
            await anyio.wait_all_tasks_blocked()
            yield _Served(eng, socket_path)
            tg.cancel_scope.cancel()


@contextlib.contextmanager
def _helper_holding(hold: pathlib.Path) -> Iterator[None]:
    """Keep each stage that waits on the file ``hold`` waiting while the block runs."""
    hold.touch()
    try:
        yield
    finally:
        hold.unlink(missing_ok=True)


class _Events:
    """The engine's events as a client polls them with ``events_since`` on a connection of its
    own, oldest first, each as it crossed the wire."""

    _connection: _Connection
    _version: int
    events: list[dict[str, object]]

    def __init__(self, connection: _Connection) -> None:
        self._connection = connection
        self._version = 0
        self.events = list[dict[str, object]]()

    async def poll(self) -> None:
        """Read the events after the last one read."""
        await self._connection.send(
            {
                "jsonrpc": "2.0",
                "method": "events_since",
                "params": {"version": self._version},
                "id": "events",
            }
        )
        reply = await self._connection.reply()
        result = cast("dict[str, list[dict[str, object]]]", reply["result"])
        for versioned in result["events"]:
            self.events.append(cast("dict[str, object]", versioned["event"]))
            self._version = cast("int", versioned["version"])

    async def wait_for(
        self, predicate: Callable[[dict[str, object]], bool], *, start: int = 0
    ) -> int:
        """The index of the first event at or after ``start`` that matches ``predicate``,
        polling until one arrives."""
        with anyio.fail_after(_RUN_TIMEOUT):
            while True:
                for index in range(start, len(self.events)):
                    if predicate(self.events[index]):
                        return index
                await anyio.sleep(0.05)
                await self.poll()

    async def wait_for_run(self, *, start: int = 0) -> tuple[int, int]:
        """The indexes of the next ``active`` event at or after ``start`` and of the state
        change that ends that run, once it has ended."""
        active = await self.wait_for(
            _helper_is("engine_state_changed", state="active"), start=start
        )
        end = await self.wait_for(_helper_is("engine_state_changed"), start=active + 1)
        return active, end


def _helper_is(event_type: str, **fields: object) -> Callable[[dict[str, object]], bool]:
    """Whether a polled event is of ``event_type`` and holds each of ``fields``."""

    def _matches(event: dict[str, object]) -> bool:
        return event["type"] == event_type and all(
            event.get(name) == value for name, value in fields.items()
        )

    return _matches


def _helper_starts_one_of(*stages: str) -> Callable[[dict[str, object]], bool]:
    """Whether a polled event starts one of ``stages``."""

    def _matches(event: dict[str, object]) -> bool:
        return event["type"] == "stage_started" and event["stage"] in stages

    return _matches


def _helper_starts_a_run_but(run_id: str) -> Callable[[dict[str, object]], bool]:
    """Whether a polled event starts a run other than ``run_id``."""

    def _matches(event: dict[str, object]) -> bool:
        return (
            event["type"] == "engine_state_changed"
            and event["state"] == "active"
            and event["run_id"] != run_id
        )

    return _matches


def _helper_run_events(events: list[dict[str, object]], run_id: str) -> list[dict[str, object]]:
    """Run ``run_id``'s events: its ``active`` event, the events after it, and the first state
    change after it, which ends the run."""
    starts = [
        index
        for index, event in enumerate(events)
        if event["type"] == "engine_state_changed"
        and event["state"] == "active"
        and event["run_id"] == run_id
    ]
    assert len(starts) == 1, f"run {run_id} started {len(starts)} times"
    ends = [
        index
        for index in range(starts[0] + 1, len(events))
        if events[index]["type"] == "engine_state_changed"
    ]
    assert ends, f"run {run_id} has not ended"
    return events[starts[0] : ends[0] + 1]


def _helper_completions(events: list[dict[str, object]]) -> dict[object, object]:
    """Each stage that ``events`` complete, with its status."""
    return {
        event["stage"]: event["status"] for event in events if event["type"] == "stage_completed"
    }


def _helper_started(events: list[dict[str, object]]) -> list[object]:
    """Each stage that ``events`` start, in order."""
    return [event["stage"] for event in events if event["type"] == "stage_started"]


def _helper_state_changes(events: list[dict[str, object]], run_id: str) -> list[object]:
    """The state of each state change among ``events`` that carries ``run_id``."""
    return [
        event["state"]
        for event in events
        if event["type"] == "engine_state_changed" and event["run_id"] == run_id
    ]


async def _helper_call(
    connection: _Connection, method: str, params: dict[str, object]
) -> dict[str, object]:
    """Send ``method`` with ``params`` on ``connection`` and return the server's reply."""
    await connection.send({"jsonrpc": "2.0", "method": method, "params": params, "id": method})
    return await connection.reply()


async def _helper_status(connection: _Connection) -> object:
    """The result of ``status`` on ``connection``."""
    return (await _helper_call(connection, "status", {}))["result"]


def _helper_named_run(reply: dict[str, object]) -> str:
    """The run id that a ``run`` reply names: its result must be ``{"run_id": <id>}``."""
    result = reply.get("result")
    assert isinstance(result, dict), f"the run reply named no run id: {reply}"
    named = cast("dict[str, object]", result)
    run_id = named.get("run_id")
    assert sorted(named) == ["run_id"] and isinstance(run_id, str) and run_id, (
        f"the run reply named no run id: {reply}"
    )
    return run_id


async def _helper_after_the_second_of(run_id: str) -> None:
    """Wait until a run id made now carries a later time than ``run_id``: run ids sort by that
    time (``run_history.run_id_time``), to the second."""
    made = run_history.run_id_time(run_id)
    with anyio.fail_after(_TIMEOUT):
        while run_history.run_id_time(run_history.generate_run_id()) == made:
            await anyio.sleep(0.05)


async def _helper_wait_deferred(caplog: pytest.LogCaptureFixture) -> None:
    """Wait until the engine defers a reload to the end of its run."""
    with anyio.fail_after(_RUN_TIMEOUT):
        while "deferring reload" not in caplog.text:
            await anyio.sleep(0.05)


def _helper_stage_lock(pipeline: PipelineLike, stage: str) -> list[artifact_lock.LockRequest]:
    """The lock that ``stage`` takes to write its outputs."""
    return artifact_lock.expand_lock_requests(
        {}, pipeline.get_stage(stage)["outs"], project.get_project_root()
    )


def _helper_lock_service() -> artifact_lock.LocalFlockLockService:
    """The artifact locks of the project's state directory, which its stages take."""
    return artifact_lock.LocalFlockLockService(config.get_state_dir() / "locks")


# =============================================================================
# What `status` lists
# =============================================================================


# CI: the served engine runs stages in worker processes
@pytest.mark.anyio
async def test_status_lists_are_empty_without_a_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Before the first run and between two runs, ``status`` lists no stage."""
    pipeline = _helper_project(tmp_path, monkeypatch, _helper_held_source(tmp_path / "hold"))

    async with (
        _helper_served(pipeline) as served,
        await _Connection.open(served.socket_path) as client,
        await _Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        before = await _helper_status(client)
        await _helper_call(client, "run", {"stages": ["demo/after"]})
        await events.wait_for_run()
        between = await _helper_status(client)

    assert before == _IDLE_STATUS, f"status before the first run: {before}"
    assert between == _IDLE_STATUS, f"status between runs: {between}"


# CI: the served engine runs stages in worker processes
@pytest.mark.anyio
async def test_status_is_empty_before_the_schedule_of_a_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run that has started but has not built its schedule lists no stage, not even one that
    an earlier run left unfinished: demo/after_broken stays blocked in the scheduler after the
    run in which demo/broken failed."""
    pipeline = _helper_project(
        tmp_path,
        monkeypatch,
        _COMPLETIONS_SOURCE.format(hold=str(tmp_path / "hold")),
        _COMPLETIONS_INPUTS,
    )

    async with (
        _helper_served(pipeline) as served,
        await _Connection.open(served.socket_path) as client,
        await _Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        await _helper_call(client, "run", {"stages": ["demo/after_broken"]})
        earlier_start, earlier_end = await events.wait_for_run()
        # A run start waits for each reader of the registry, before it builds its schedule
        async with served.eng.reading_registry():
            await _helper_call(client, "run", {"stages": ["demo/kept"]})
            await events.wait_for(
                _helper_is("engine_state_changed", state="active"), start=earlier_end + 1
            )
            unscheduled = await _helper_status(client)
        await events.wait_for_run(start=earlier_end + 1)

    assert _helper_completions(events.events[earlier_start : earlier_end + 1]) == {
        "demo/broken": types.StageStatus.FAILED,
        "demo/after_broken": types.StageStatus.BLOCKED,
    }
    assert unscheduled == {"state": "active", "running": [], "pending": []}, (
        f"status before the run's schedule: {unscheduled}"
    )


# CI: the served engine runs stages in worker processes
@pytest.mark.anyio
async def test_status_names_running_and_pending_stages(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """While demo/slow runs, demo/after, which reads its output, waits: ``status`` lists the
    first as running and the second as pending."""
    hold = tmp_path / "hold"
    pipeline = _helper_project(tmp_path, monkeypatch, _helper_held_source(hold))

    async with (
        _helper_served(pipeline) as served,
        await _Connection.open(served.socket_path) as client,
        await _Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        with _helper_holding(hold):
            await _helper_call(client, "run", {"stages": ["demo/after"]})
            await events.wait_for(_helper_is("stage_started", stage="demo/slow"))
            during = await _helper_status(client)
        await events.wait_for_run()

    assert during == {"state": "active", "running": ["demo/slow"], "pending": ["demo/after"]}, (
        f"status while demo/slow runs: {during}"
    )


# CI: the served engine runs stages in worker processes
@pytest.mark.anyio
async def test_status_lists_a_ready_stage_as_pending(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With one worker, of two stages that depend on nothing, one runs and the other is ready
    and waits for the worker: ``status`` lists it as pending."""
    hold = tmp_path / "hold"
    pipeline = _helper_project(tmp_path, monkeypatch, _helper_held_source(hold))

    async with (
        _helper_served(pipeline, max_workers=1) as served,
        await _Connection.open(served.socket_path) as client,
        await _Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        with _helper_holding(hold):
            await _helper_call(client, "run", {"stages": ["demo/slow", "demo/twin"]})
            started = await events.wait_for(_helper_starts_one_of("demo/slow", "demo/twin"))
            during = await _helper_status(client)
        await events.wait_for_run()

    running = events.events[started]["stage"]
    ready = [stage for stage in ("demo/slow", "demo/twin") if stage != running]
    assert during == {"state": "active", "running": [running], "pending": ready}, (
        f"status while {running} has the one worker: {during}"
    )


# CI: the served engine runs stages in worker processes
@pytest.mark.anyio
async def test_status_lists_a_stage_waiting_on_a_lock_as_running(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The test holds the lock on demo/slow's output: the run's check of demo/slow waits on it,
    and ``status`` lists demo/slow as running and demo/after as pending."""
    pipeline = _helper_project(tmp_path, monkeypatch, _helper_held_source(tmp_path / "hold"))

    async with (
        _helper_served(pipeline) as served,
        await _Connection.open(served.socket_path) as client,
        await _Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        await _helper_call(client, "run", {"stages": ["demo/after"]})
        _, first_end = await events.wait_for_run()
        with _helper_lock_service().acquire_many(_helper_stage_lock(pipeline, "demo/slow")):
            await _helper_call(client, "run", {"stages": ["demo/after"]})
            await events.wait_for(
                _helper_is(
                    "stage_state_changed",
                    stage="demo/slow",
                    state=engine_types.StageExecutionState.WAITING_ON_LOCK,
                ),
                start=first_end + 1,
            )
            waiting = await _helper_status(client)
        await events.wait_for_run(start=first_end + 1)

    assert waiting == {"state": "active", "running": ["demo/slow"], "pending": ["demo/after"]}, (
        f"status while demo/slow waits on its lock: {waiting}"
    )


# CI: the served engine runs stages in worker processes
@pytest.mark.anyio
async def test_status_leaves_out_each_completed_stage(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """While demo/held runs, every other stage of the run has completed: demo/kept cached,
    demo/redone ran, demo/broken failed, demo/after_broken blocked, and demo/stopped cancelled.
    ``status`` lists none of them.

    demo/stopped is cancelled while its check waits on the lock the test holds on its output:
    the cancel comes first, so once the lock is free the run starts it no more.
    """
    hold = tmp_path / "hold"
    pipeline = _helper_project(
        tmp_path, monkeypatch, _COMPLETIONS_SOURCE.format(hold=str(hold)), _COMPLETIONS_INPUTS
    )
    root = project.get_project_root()
    completed = ("demo/kept", "demo/redone", "demo/broken", "demo/after_broken", "demo/stopped")

    async with (
        _helper_served(pipeline, max_workers=4) as served,
        await _Connection.open(served.socket_path) as client,
        await _Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        await _helper_call(
            client,
            "run",
            {"stages": ["demo/held", "demo/kept", "demo/redone", "demo/stopped"]},
        )
        _, first_end = await events.wait_for_run()
        for name in _COMPLETIONS_INPUTS:
            (root / name).write_text("2")
        with _helper_holding(hold):
            with _helper_lock_service().acquire_many(_helper_stage_lock(pipeline, "demo/stopped")):
                await _helper_call(client, "run", {"stages": None})
                await events.wait_for(
                    _helper_is(
                        "stage_state_changed",
                        stage="demo/stopped",
                        state=engine_types.StageExecutionState.WAITING_ON_LOCK,
                    ),
                    start=first_end + 1,
                )
                await _helper_call(client, "cancel", {})
                await anyio.wait_all_tasks_blocked()
            for stage in completed:
                await events.wait_for(
                    _helper_is("stage_completed", stage=stage), start=first_end + 1
                )
            during = await _helper_status(client)
        second_start, second_end = await events.wait_for_run(start=first_end + 1)

    assert _helper_completions(events.events[second_start : second_end + 1]) == {
        "demo/held": types.StageStatus.RAN,
        "demo/kept": types.StageStatus.CACHED,
        "demo/redone": types.StageStatus.RAN,
        "demo/broken": types.StageStatus.FAILED,
        "demo/after_broken": types.StageStatus.BLOCKED,
        "demo/stopped": types.StageStatus.CANCELLED,
    }
    assert during == {"state": "active", "running": ["demo/held"], "pending": []}, (
        f"status while only demo/held is unfinished: {during}"
    )


# CI: the served engine runs stages in worker processes
@pytest.mark.anyio
async def test_status_lists_instances_and_no_template(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The template demo/cut is in neither list, before or after it expands; each instance it
    adds is listed by its state: with one worker, one runs and the other is pending."""
    hold_plan = tmp_path / "hold_plan"
    hold_cut = tmp_path / "hold_cut"
    pipeline = _helper_project(
        tmp_path,
        monkeypatch,
        _MAPPED_SOURCE.format(hold_plan=str(hold_plan), hold_cut=str(hold_cut)),
    )

    async with (
        _helper_served(pipeline, max_workers=1) as served,
        await _Connection.open(served.socket_path) as client,
        await _Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        with _helper_holding(hold_cut):
            with _helper_holding(hold_plan):
                await _helper_call(client, "run", {"stages": None})
                await events.wait_for(_helper_is("stage_started", stage="demo/plan"))
                producing = await _helper_status(client)
            started = await events.wait_for(_helper_starts_one_of(*_INSTANCES))
            expanded = await _helper_status(client)
        await events.wait_for_run()

    running = events.events[started]["stage"]
    ready = [instance for instance in _INSTANCES if instance != running]
    assert producing == {"state": "active", "running": ["demo/plan"], "pending": []}, (
        f"status before the template expands: {producing}"
    )
    assert expanded == {"state": "active", "running": [running], "pending": ready}, (
        f"status after the template expanded: {expanded}"
    )


# CI: the served engine runs stages in worker processes
@pytest.mark.anyio
async def test_status_during_a_cancel_lists_running_until_they_end(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After a ``cancel``, demo/slow still runs and demo/after, which the cancel keeps from
    starting, is still pending until the engine marks it cancelled at the run's end."""
    hold = tmp_path / "hold"
    pipeline = _helper_project(tmp_path, monkeypatch, _helper_held_source(hold))

    async with (
        _helper_served(pipeline) as served,
        await _Connection.open(served.socket_path) as client,
        await _Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        with _helper_holding(hold):
            await _helper_call(client, "run", {"stages": ["demo/after"]})
            await events.wait_for(_helper_is("stage_started", stage="demo/slow"))
            await _helper_call(client, "cancel", {})
            await anyio.wait_all_tasks_blocked()
            cancelling = await _helper_status(client)
        start, end = await events.wait_for_run()
        ended = await _helper_status(client)

    assert _helper_completions(events.events[start : end + 1]) == {
        "demo/slow": types.StageStatus.RAN,
        "demo/after": types.StageStatus.CANCELLED,
    }
    assert cancelling == {"state": "active", "running": ["demo/slow"], "pending": ["demo/after"]}, (
        f"status while the cancelled run stops: {cancelling}"
    )
    assert ended == _IDLE_STATUS, f"status after the cancelled run ended: {ended}"


# CI: the served engine runs stages in worker processes
@pytest.mark.anyio
async def test_status_keeps_its_three_keys(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Idle or during a run, the ``status`` result holds exactly ``state``, ``running`` and
    ``pending``."""
    hold = tmp_path / "hold"
    pipeline = _helper_project(tmp_path, monkeypatch, _helper_held_source(hold))

    async with (
        _helper_served(pipeline) as served,
        await _Connection.open(served.socket_path) as client,
        await _Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        idle = await _helper_status(client)
        with _helper_holding(hold):
            await _helper_call(client, "run", {"stages": ["demo/after"]})
            await events.wait_for(_helper_is("stage_started", stage="demo/slow"))
            during = await _helper_status(client)
        await events.wait_for_run()

    for result in (idle, during):
        assert isinstance(result, dict), f"status gave {result}"
        assert sorted(cast("dict[str, object]", result)) == ["pending", "running", "state"], result


# =============================================================================
# What `run` replies, through a served engine
# =============================================================================


# CI: the served engine runs stages in worker processes
@pytest.mark.anyio
async def test_run_returns_the_id_of_the_run_it_starts(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``run`` with ``return_run_id: true`` on an idle engine names the run it starts, and every
    event of that run carries that id."""
    pipeline = _helper_project(tmp_path, monkeypatch, _helper_held_source(tmp_path / "hold"))

    async with (
        _helper_served(pipeline) as served,
        await _Connection.open(served.socket_path) as client,
        await _Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        reply = await _helper_call(client, "run", {"stages": ["demo/after"], "return_run_id": True})
        run_id = _helper_named_run(reply)
        await events.wait_for_run()

    run_events = _helper_run_events(events.events, run_id)
    assert {event["run_id"] for event in run_events} == {run_id}, run_events
    assert _helper_completions(run_events) == {
        "demo/slow": types.StageStatus.RAN,
        "demo/after": types.StageStatus.RAN,
    }


# CI: the served engine runs stages in worker processes
@pytest.mark.anyio
async def test_run_during_a_run_returns_the_restart_id(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``run`` with ``return_run_id: true`` during a run cancels it and names a new id N for the
    restart it queues; the restart runs under N with the cancelled run's stages. The run's
    manifest under N holds the time the restart started, and run history lists N before the
    cancelled run."""
    hold = tmp_path / "hold"
    pipeline = _helper_project(tmp_path, monkeypatch, _helper_held_source(hold))

    async with (
        _helper_served(pipeline) as served,
        await _Connection.open(served.socket_path) as client,
        await _Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        with _helper_holding(hold):
            await _helper_call(client, "run", {"stages": ["demo/slow"]})
            started = await events.wait_for(_helper_is("stage_started", stage="demo/slow"))
            cancelled_id = cast("str", events.events[started]["run_id"])
            await _helper_after_the_second_of(cancelled_id)
            reply = await _helper_call(
                client, "run", {"stages": ["demo/after"], "return_run_id": True}
            )
        restart_id = _helper_named_run(reply)
        restart_start = await events.wait_for(
            _helper_is("engine_state_changed", state="active", run_id=restart_id)
        )
        await events.wait_for(_helper_is("engine_state_changed"), start=restart_start + 1)

    with state.StateDB(config.get_state_dir()) as state_db:
        listed = [run["run_id"] for run in state_db.list_runs()]
        restart_manifest = state_db.read_run(restart_id)
        cancelled_manifest = state_db.read_run(cancelled_id)
    assert _helper_completions(_helper_run_events(events.events, cancelled_id)) == {
        "demo/slow": types.StageStatus.RAN
    }
    assert _helper_completions(_helper_run_events(events.events, restart_id)) == {
        "demo/slow": types.StageStatus.CACHED,
        "demo/after": types.StageStatus.RAN,
    }
    assert listed == [restart_id, cancelled_id], f"run history lists {listed}"
    assert restart_manifest is not None, f"no run manifest under {restart_id}"
    assert cancelled_manifest is not None, f"no run manifest under {cancelled_id}"
    assert datetime.datetime.fromisoformat(
        restart_manifest["started_at"]
    ) >= datetime.datetime.fromisoformat(cancelled_manifest["ended_at"]), (
        "the restart's manifest holds a start before the cancelled run ended: "
        + f"{restart_manifest['started_at']} < {cancelled_manifest['ended_at']}"
    )


# CI: the served engine runs stages in worker processes
@pytest.mark.anyio
async def test_run_joining_a_queued_restart_returns_its_id(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ``run`` with ``return_run_id: true`` while a restart with the session's options waits
    under Q gets Q, and one run under Q runs both requests."""
    hold = tmp_path / "hold"
    pipeline = _helper_project(tmp_path, monkeypatch, _helper_held_source(hold))

    async with (
        _helper_served(pipeline) as served,
        await _Connection.open(served.socket_path) as client,
        await _Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        with _helper_holding(hold):
            await _helper_call(client, "run", {"stages": ["demo/slow"]})
            await events.wait_for(_helper_is("stage_started", stage="demo/slow"))
            queued = await _helper_call(
                client, "run", {"stages": ["demo/after"], "return_run_id": True}
            )
            joining = await _helper_call(
                client, "run", {"stages": ["demo/other"], "return_run_id": True}
            )
        queued_id = _helper_named_run(queued)
        queued_start = await events.wait_for(
            _helper_is("engine_state_changed", state="active", run_id=queued_id)
        )
        await events.wait_for(_helper_is("engine_state_changed"), start=queued_start + 1)

    assert _helper_named_run(joining) == queued_id, "the joining request was named another run"
    assert _helper_completions(_helper_run_events(events.events, queued_id)) == {
        "demo/slow": types.StageStatus.CACHED,
        "demo/after": types.StageStatus.RAN,
        "demo/other": types.StageStatus.RAN,
    }


# CI: the served engine runs stages in worker processes
@pytest.mark.anyio
async def test_run_whose_client_left_still_starts(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A client sends ``run`` with ``return_run_id: true`` and closes its end at once: the run
    still starts and runs, the server logs no error, and it goes on serving other clients."""
    pipeline = _helper_project(tmp_path, monkeypatch, _helper_held_source(tmp_path / "hold"))
    caplog.set_level(logging.ERROR, logger=agent_rpc.__name__)

    async with (
        _helper_served(pipeline) as served,
        await _Connection.open(served.socket_path) as client,
        await _Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        async with await _Connection.open(served.socket_path) as leaving:
            await leaving.send(
                {
                    "jsonrpc": "2.0",
                    "method": "run",
                    "params": {"stages": ["demo/other"], "return_run_id": True},
                    "id": 1,
                }
            )
        start, end = await events.wait_for_run()
        after = await _helper_status(client)

    assert _helper_completions(events.events[start : end + 1]) == {
        "demo/other": types.StageStatus.RAN
    }
    assert after == _IDLE_STATUS, f"another client got {after}"
    assert _helper_logged_errors(caplog) == [], "the server logged an error for the client"


# CI: the served engine runs stages in worker processes
@pytest.mark.anyio
async def test_replay_of_a_cancelled_run_never_takes_its_id(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ``run`` during a run cancels it; the replay that runs the cancelled run's stages with
    the new request's runs under another id than the cancelled run's."""
    hold = tmp_path / "hold"
    pipeline = _helper_project(tmp_path, monkeypatch, _helper_held_source(hold))

    async with (
        _helper_served(pipeline) as served,
        await _Connection.open(served.socket_path) as client,
        await _Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        with _helper_holding(hold):
            await _helper_call(client, "run", {"stages": ["demo/slow"]})
            started = await events.wait_for(_helper_is("stage_started", stage="demo/slow"))
            cancelled_id = cast("str", events.events[started]["run_id"])
            await _helper_call(client, "run", {"stages": ["demo/after"]})
        replay_start = await events.wait_for(_helper_starts_a_run_but(cancelled_id))
        replay_id = cast("str", events.events[replay_start]["run_id"])
        await events.wait_for(_helper_is("engine_state_changed"), start=replay_start + 1)

    assert replay_id not in (cancelled_id, ""), f"the replay ran under {replay_id!r}"
    assert _helper_completions(_helper_run_events(events.events, replay_id)) == {
        "demo/slow": types.StageStatus.CACHED,
        "demo/after": types.StageStatus.RAN,
    }


# CI: a watch engine runs stages in worker processes
@pytest.mark.anyio
async def test_queued_request_whose_stages_a_reload_removes_is_dropped(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A ``run`` of demo/other waits to replay; an edit that removes demo/other reloads once the
    running run ends, and the engine drops the request: demo/other never starts."""
    hold = tmp_path / "hold"
    pipeline = _helper_project(tmp_path, monkeypatch, _helper_held_source(hold))
    caplog.set_level(logging.INFO, logger=engine.__name__)

    async with (
        _helper_served(pipeline, watch=True) as served,
        await _Connection.open(served.socket_path) as client,
        await _Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        with _helper_holding(hold):
            await _helper_call(client, "run", {"stages": ["demo/slow"]})
            started = await events.wait_for(_helper_is("stage_started", stage="demo/slow"))
            await _helper_call(client, "run", {"stages": ["demo/other"]})
            (project.get_project_root() / "pipeline.py").write_text(
                _helper_held_source(hold, other_call="")
            )
            await _helper_wait_deferred(caplog)
        reload = await events.wait_for(_helper_is("pipeline_reloaded", error=None), start=started)
        rerun_start, rerun_end = await events.wait_for_run(start=reload)

    assert events.events[reload]["stages_removed"] == ["demo/other"], events.events[reload]
    assert "demo/other" not in _helper_started(events.events[started:]), (
        "the request of the removed stage ran"
    )
    assert _helper_completions(events.events[rerun_start : rerun_end + 1]) == {
        "demo/slow": types.StageStatus.CACHED,
        "demo/after": types.StageStatus.RAN,
        "demo/twin": types.StageStatus.RAN,
    }


# CI: a watch engine runs stages in worker processes
@pytest.mark.anyio
async def test_reload_that_empties_a_queued_request_ends_its_id(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A ``run`` of demo/other with ``return_run_id: true`` waits under Q; a reload removes
    demo/other. The engine ends Q as a run of no stage: ``active`` then ``idle``, both under Q,
    with no event between them, so a client that waits on Q sees its end."""
    hold = tmp_path / "hold"
    pipeline = _helper_project(tmp_path, monkeypatch, _helper_held_source(hold))
    caplog.set_level(logging.INFO, logger=engine.__name__)

    async with (
        _helper_served(pipeline, watch=True) as served,
        await _Connection.open(served.socket_path) as client,
        await _Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        with _helper_holding(hold):
            await _helper_call(client, "run", {"stages": ["demo/slow"]})
            started = await events.wait_for(_helper_is("stage_started", stage="demo/slow"))
            reply = await _helper_call(
                client, "run", {"stages": ["demo/other"], "return_run_id": True}
            )
            queued_id = _helper_named_run(reply)
            (project.get_project_root() / "pipeline.py").write_text(
                _helper_held_source(hold, other_call="")
            )
            await _helper_wait_deferred(caplog)
        await events.wait_for(
            _helper_is("engine_state_changed", state="idle", run_id=queued_id), start=started
        )
        reload = await events.wait_for(_helper_is("pipeline_reloaded", error=None), start=started)
        rerun = await events.wait_for(_helper_starts_a_run_but(queued_id), start=reload)
        await events.wait_for(_helper_is("engine_state_changed"), start=rerun + 1)

    assert _helper_state_changes(events.events, queued_id) == ["active", "idle"], (
        f"the emptied request's id changed state as {_helper_state_changes(events.events, queued_id)}"
    )
    assert [event["type"] for event in _helper_run_events(events.events, queued_id)] == [
        "engine_state_changed",
        "engine_state_changed",
    ], "the emptied request's run is not one of no event"
    assert [event for event in events.events if event["run_id"] == queued_id] == (
        _helper_run_events(events.events, queued_id)
    ), "an event outside the emptied request's two state changes carries its id"


# CI: a watch engine runs stages in worker processes
@pytest.mark.anyio
async def test_reload_that_empties_the_restart_replays_the_cancelled_run_under_its_own_id(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A restart named N cancels a run; a reload deferred to that run's end removes every stage
    of N. N ends as a run of no stage, and the cancelled run's stages replay with the reload's
    re-run under the id the engine made for them when the restart cancelled their run: neither
    the cancelled run's id nor N, and no later than N."""
    hold = tmp_path / "hold"
    pipeline = _helper_project(tmp_path, monkeypatch, _helper_held_source(hold))
    caplog.set_level(logging.INFO, logger=engine.__name__)

    async with (
        _helper_served(pipeline, watch=True) as served,
        await _Connection.open(served.socket_path) as client,
        await _Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        with _helper_holding(hold):
            await _helper_call(client, "run", {"stages": ["demo/slow"]})
            started = await events.wait_for(_helper_is("stage_started", stage="demo/slow"))
            cancelled_id = cast("str", events.events[started]["run_id"])
            reply = await _helper_call(
                client, "run", {"stages": ["demo/other"], "return_run_id": True}
            )
            restart_id = _helper_named_run(reply)
            (project.get_project_root() / "pipeline.py").write_text(
                _helper_held_source(hold, other_call="")
            )
            await _helper_wait_deferred(caplog)
            # A run id made from here on carries a later time than N
            await _helper_after_the_second_of(restart_id)
        reload = await events.wait_for(_helper_is("pipeline_reloaded", error=None), start=started)
        replay_start = await events.wait_for(_helper_starts_a_run_but(restart_id), start=reload)
        replay_id = cast("str", events.events[replay_start]["run_id"])
        await events.wait_for(_helper_is("engine_state_changed"), start=replay_start + 1)
        await events.wait_for(
            _helper_is("engine_state_changed", state="idle", run_id=restart_id), start=started
        )

    assert _helper_state_changes(events.events, restart_id) == ["active", "idle"], (
        f"the emptied restart changed state as {_helper_state_changes(events.events, restart_id)}"
    )
    assert replay_id not in (cancelled_id, restart_id, ""), f"the replay ran under {replay_id!r}"
    replay_time = run_history.run_id_time(replay_id)
    restart_time = run_history.run_id_time(restart_id)
    assert replay_time is not None and restart_time is not None, (replay_id, restart_id)
    assert replay_time <= restart_time, (
        f"the replay's id {replay_id} was made after the restart's {restart_id}"
    )
    assert _helper_completions(_helper_run_events(events.events, replay_id)) == {
        "demo/slow": types.StageStatus.CACHED,
        "demo/after": types.StageStatus.RAN,
        "demo/twin": types.StageStatus.RAN,
    }


# CI: the served engine runs stages in worker processes
@pytest.mark.anyio
async def test_run_start_that_drops_an_emptied_queued_request_ends_its_id(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A request waits to replay under S naming demo/gone, a stage the loaded pipeline no longer
    has (the test puts it in the queue). A ``run`` with the same options takes it when its run
    starts, drops it, and ends S as a run of no stage; the ``run`` runs under its own id."""
    pipeline = _helper_project(tmp_path, monkeypatch, _helper_held_source(tmp_path / "hold"))

    async with (
        _helper_served(pipeline) as served,
        await _Connection.open(served.socket_path) as client,
        await _Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        stale = _helper_waiting(served.eng, ["demo/gone"])
        stale_id = stale["run_id"]
        assert stale_id is not None, "the waiting request carries no id"
        monkeypatch.setattr(served.eng, "_restart_pending", [engine._WaitingRequest(stale)])
        reply = await _helper_call(client, "run", {"stages": ["demo/other"], "return_run_id": True})
        run_id = _helper_named_run(reply)
        run_start = await events.wait_for(
            _helper_is("engine_state_changed", state="active", run_id=run_id)
        )
        await events.wait_for(_helper_is("engine_state_changed"), start=run_start + 1)

    assert _helper_state_changes(events.events, stale_id) == ["active", "idle"], (
        f"the dropped request's id changed state as {_helper_state_changes(events.events, stale_id)}"
    )
    assert [event for event in events.events if event["run_id"] == stale_id] == (
        _helper_run_events(events.events, stale_id)
    ), "an event outside the dropped request's two state changes carries its id"
    assert run_id != stale_id, "the run took the dropped request's id"
    assert _helper_completions(_helper_run_events(events.events, run_id)) == {
        "demo/other": types.StageStatus.RAN
    }


# =============================================================================
# What a client sees after a failed reload
# =============================================================================

_SYNTAX_ERROR_SOURCE = "def broken(:\n"


def _helper_syntax_error(pipeline_py: pathlib.Path) -> str:
    """The error of a reload of ``_SYNTAX_ERROR_SOURCE`` at ``pipeline_py``."""
    return f"Failed to load {pipeline_py}: invalid syntax (pipeline.py, line 1)"


# CI: a watch engine runs stages in worker processes
@pytest.mark.anyio
async def test_failed_reload_event_ends_the_wait(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An edit that puts a syntax error in pipeline.py while the engine is idle: the events
    hold one ``pipeline_reloaded`` whose ``error`` names pipeline.py and the syntax error, with
    no run id, and no run starts after it."""
    pipeline = _helper_project(tmp_path, monkeypatch, _helper_held_source(tmp_path / "hold"))
    pipeline_py = project.get_project_root() / "pipeline.py"

    async with (
        _helper_served(pipeline, watch=True) as served,
        await _Connection.open(served.socket_path) as client,
        await _Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        await events.poll()
        edited = len(events.events)
        pipeline_py.write_text(_SYNTAX_ERROR_SOURCE)
        failed = await events.wait_for(_helper_is("pipeline_reloaded"), start=edited)
        await anyio.wait_all_tasks_blocked()
        await events.poll()
        after = await _helper_status(client)

    assert events.events[failed]["error"] == _helper_syntax_error(pipeline_py), events.events[
        failed
    ]
    assert events.events[failed]["run_id"] == "", events.events[failed]
    assert [
        event for event in events.events[failed:] if event["type"] == "engine_state_changed"
    ] == [], "the engine changed state after the failed reload"
    assert after == _IDLE_STATUS, f"status after the failed reload: {after}"


# CI: a watch engine runs stages in worker processes
@pytest.mark.anyio
async def test_failed_reload_after_a_run_ends_the_wait(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The same edit during a run: the reload waits for the run to end; then come
    ``pipeline_reloaded`` with the error and ``engine_state_changed`` with state ``idle``, and
    no run starts."""
    hold = tmp_path / "hold"
    pipeline = _helper_project(tmp_path, monkeypatch, _helper_held_source(hold))
    pipeline_py = project.get_project_root() / "pipeline.py"
    caplog.set_level(logging.INFO, logger=engine.__name__)

    async with (
        _helper_served(pipeline, watch=True) as served,
        await _Connection.open(served.socket_path) as client,
        await _Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        with _helper_holding(hold):
            await _helper_call(client, "run", {"stages": ["demo/slow"]})
            started = await events.wait_for(_helper_is("stage_started", stage="demo/slow"))
            pipeline_py.write_text(_SYNTAX_ERROR_SOURCE)
            await _helper_wait_deferred(caplog)
        failed = await events.wait_for(_helper_is("pipeline_reloaded"), start=started)
        await events.wait_for(_helper_is("engine_state_changed"), start=failed)
        await anyio.wait_all_tasks_blocked()
        await events.poll()

    changes = [
        (event["type"], event.get("state"), event.get("error"))
        for event in events.events[started:]
        if event["type"] in ("pipeline_reloaded", "engine_state_changed")
    ]
    assert changes[:2] == [
        ("pipeline_reloaded", None, _helper_syntax_error(pipeline_py)),
        ("engine_state_changed", "idle", None),
    ], f"after the run: {changes}"
    assert ("engine_state_changed", "active", None) not in changes, (
        f"a run started after the failed reload: {changes}"
    )


# CI: a watch engine runs stages in worker processes
@pytest.mark.anyio
async def test_fix_after_a_failed_reload_runs_under_the_queued_id(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A ``run`` with ``return_run_id: true`` queued under Q, then a failed reload: Q waits.
    The edit that fixes the error reloads, and the re-run runs under Q, since it merges the
    request that waits under Q."""
    hold = tmp_path / "hold"
    pipeline = _helper_project(tmp_path, monkeypatch, _helper_held_source(hold))
    pipeline_py = project.get_project_root() / "pipeline.py"
    caplog.set_level(logging.INFO, logger=engine.__name__)

    async with (
        _helper_served(pipeline, watch=True) as served,
        await _Connection.open(served.socket_path) as client,
        await _Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        with _helper_holding(hold):
            await _helper_call(client, "run", {"stages": ["demo/slow"]})
            started = await events.wait_for(_helper_is("stage_started", stage="demo/slow"))
            queued_id = _helper_named_run(
                await _helper_call(client, "run", {"stages": ["demo/after"], "return_run_id": True})
            )
            pipeline_py.write_text(_SYNTAX_ERROR_SOURCE)
            await _helper_wait_deferred(caplog)
        failed = await events.wait_for(_helper_is("pipeline_reloaded"), start=started)
        await events.wait_for(_helper_is("engine_state_changed", state="idle"), start=failed)
        pipeline_py.write_text(_helper_held_source(hold))
        fixed = await events.wait_for(_helper_is("pipeline_reloaded", error=None), start=failed + 1)
        fixed_start, fixed_end = await events.wait_for_run(start=fixed)

    assert events.events[failed]["error"] == _helper_syntax_error(pipeline_py), events.events[
        failed
    ]
    assert events.events[fixed_start]["run_id"] == queued_id, (
        f"the run after the fix ran under {events.events[fixed_start]['run_id']}, not {queued_id}"
    )
    assert _helper_completions(events.events[fixed_start : fixed_end + 1]) == {
        "demo/slow": types.StageStatus.CACHED,
        "demo/after": types.StageStatus.RAN,
        "demo/twin": types.StageStatus.RAN,
        "demo/other": types.StageStatus.RAN,
    }


# CI: a watch engine runs stages in worker processes
@pytest.mark.anyio
async def test_request_queued_before_a_failed_reload_replays_after_the_fix(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A forced ``run`` of demo/after queued before a failed reload: nothing runs while the
    pipeline is invalid, and the request replays with the re-run after the fix."""
    hold = tmp_path / "hold"
    pipeline = _helper_project(tmp_path, monkeypatch, _helper_held_source(hold))
    pipeline_py = project.get_project_root() / "pipeline.py"
    caplog.set_level(logging.INFO, logger=engine.__name__)

    async with (
        _helper_served(pipeline, watch=True) as served,
        await _Connection.open(served.socket_path) as client,
        await _Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        with _helper_holding(hold):
            await _helper_call(client, "run", {"stages": ["demo/slow"]})
            started = await events.wait_for(_helper_is("stage_started", stage="demo/slow"))
            await _helper_call(client, "run", {"stages": ["demo/after"], "force": True})
            pipeline_py.write_text(_SYNTAX_ERROR_SOURCE)
            await _helper_wait_deferred(caplog)
        failed = await events.wait_for(_helper_is("pipeline_reloaded"), start=started)
        await events.wait_for(_helper_is("engine_state_changed", state="idle"), start=failed)
        pipeline_py.write_text(_helper_held_source(hold))
        fixed = await events.wait_for(_helper_is("pipeline_reloaded", error=None), start=failed + 1)
        fixed_start, fixed_end = await events.wait_for_run(start=fixed)

    assert events.events[failed]["error"] == _helper_syntax_error(pipeline_py), events.events[
        failed
    ]
    assert _helper_started(events.events[failed:fixed]) == [], "a stage ran before the fix"
    assert _helper_completions(events.events[fixed_start : fixed_end + 1]) == {
        "demo/slow": types.StageStatus.RAN,
        "demo/after": types.StageStatus.RAN,
        "demo/twin": types.StageStatus.RAN,
        "demo/other": types.StageStatus.RAN,
    }


# =============================================================================
# `set_on_error` over the socket
# =============================================================================

# demo/failing fails, once the file HOLD_FAILING is gone; demo/slow waits while the file HOLD
# exists; demo/downstream reads demo/slow's output, so it runs after a failure only in
# keep-going mode; it appends the suffix the template is given to that output
_KEEP_GOING_SOURCE = """\
import os
import time

from pivot.compose import Pipeline, stage

HOLD = {hold!r}
HOLD_FAILING = {hold_failing!r}


@stage
def failing(text: str) -> str:
    while os.path.exists(HOLD_FAILING):
        time.sleep(0.05)
    raise RuntimeError("failing on purpose")


@stage
def slow(text: str) -> str:
    while os.path.exists(HOLD):
        time.sleep(0.05)
    return text


@stage
def downstream(text: str) -> str:
    return text + {downstream_suffix!r}


@stage
def needs(text: str) -> str:
    return text


with Pipeline("demo") as pipeline:
    raw = pipeline.input("data.txt")
    failing(raw)
    downstream(slow(raw))
{needs_call}"""

# demo/needs reads data/raw/missing.txt, which no test writes before it says so
_NEEDS_CALL = '    needs(pipeline.input("missing.txt"))\n'

_KEEP_GOING_INPUTS = {"data/raw/data.txt": "1"}

_KEEP_GOING_REPLY: dict[str, object] = {"jsonrpc": "2.0", "result": True, "id": "set_on_error"}


def _helper_keep_going_source(
    tmp_path: pathlib.Path, *, needs_call: str = "", downstream_suffix: str = "-downstream"
) -> str:
    """``_KEEP_GOING_SOURCE`` for the files ``tmp_path/hold`` and ``tmp_path/hold_failing``. A
    ``downstream_suffix`` other than the default is an edit that changes what demo/downstream
    returns: a reload of it finds demo/downstream modified and no stage added or removed."""
    return _KEEP_GOING_SOURCE.format(
        hold=str(tmp_path / "hold"),
        hold_failing=str(tmp_path / "hold_failing"),
        needs_call=needs_call,
        downstream_suffix=downstream_suffix,
    )


# CI: a watch engine runs stages in worker processes
@pytest.mark.anyio
async def test_set_on_error_reaches_the_next_watch_rerun(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``set_on_error`` with ``keep_going``, then a watch rerun in which demo/failing fails:
    demo/downstream, which does not depend on it, still runs."""
    pipeline = _helper_project(
        tmp_path, monkeypatch, _helper_keep_going_source(tmp_path), _KEEP_GOING_INPUTS
    )
    root = project.get_project_root()

    async with (
        _helper_served(pipeline, watch=True) as served,
        await _Connection.open(served.socket_path) as client,
        await _Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        accepted = await _helper_call(client, "set_on_error", {"mode": "keep_going"})
        await events.poll()
        edited = len(events.events)
        with _helper_holding(tmp_path / "hold"):
            (root / "data" / "raw" / "data.txt").write_text("2")
            await events.wait_for(_helper_is("stage_completed", stage="demo/failing"), start=edited)
        rerun_start, rerun_end = await events.wait_for_run(start=edited)

    assert accepted == _KEEP_GOING_REPLY, f"set_on_error got {accepted}"
    assert _helper_completions(events.events[rerun_start : rerun_end + 1]) == {
        "demo/failing": types.StageStatus.FAILED,
        "demo/slow": types.StageStatus.RAN,
        "demo/downstream": types.StageStatus.RAN,
    }


@contextlib.asynccontextmanager
async def _helper_watch_session(pipeline: PipelineLike) -> AsyncIterator[_Served]:
    """Run a watch session of ``pipeline`` with its server at ``.pivot/agent.sock`` while the
    block runs, its file watcher and its startup run configured as ``pivot repro --watch
    --serve`` configures them (``repro._configure_watch_sources``): the startup run, of every
    stage, starts after the startup snapshot. The block starts once the server listens, which
    can be before the snapshot ends."""
    root = project.get_project_root()
    socket_path = root / _SOCKET
    buffer = agent_rpc.EventBuffer()
    ready = threading.Event()
    async with engine.Engine(pipeline=pipeline, max_workers=2) as eng:
        eng.add_sink(buffer)
        eng.add_source(
            agent_rpc.AgentRpcSource(
                socket_path=socket_path,
                handler=agent_rpc.AgentRpcHandler(engine=eng, event_buffer=buffer),
                ready=ready,
            )
        )
        repro._configure_watch_sources(eng, [root], 50, force=False, stages=None)
        async with anyio.create_task_group() as tg:
            tg.start_soon(functools.partial(eng.run, exit_on_completion=False))
            with anyio.fail_after(_RUN_TIMEOUT):
                while not ready.is_set():
                    await anyio.sleep(0.01)
            yield _Served(eng, socket_path)
            tg.cancel_scope.cancel()


# CI: a watch engine runs stages in worker processes
@pytest.mark.anyio
async def test_set_on_error_during_the_startup_snapshot_reaches_the_startup_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``set_on_error`` with ``keep_going`` while a watch session takes its startup snapshot,
    which the test holds: the startup run, which starts after the snapshot, takes
    ``keep_going``, so demo/downstream, which does not depend on demo/failing, still runs when
    demo/failing fails."""
    pipeline = _helper_project(
        tmp_path, monkeypatch, _helper_keep_going_source(tmp_path), _KEEP_GOING_INPUTS
    )
    snapshot_release = anyio.Event()
    take_snapshot = engine.Engine._fingerprint_watched_stages

    async def _held_snapshot(eng: engine.Engine) -> None:
        await snapshot_release.wait()
        await take_snapshot(eng)

    monkeypatch.setattr(engine.Engine, "_fingerprint_watched_stages", _held_snapshot)

    async with (
        _helper_watch_session(pipeline) as served,
        await _Connection.open(served.socket_path) as client,
        await _Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        with _helper_holding(tmp_path / "hold"):
            accepted = await _helper_call(client, "set_on_error", {"mode": "keep_going"})
            starting = served.eng.is_starting
            snapshot_release.set()
            await events.wait_for(_helper_is("stage_completed", stage="demo/failing"))
        start, end = await events.wait_for_run()

    assert accepted == _KEEP_GOING_REPLY, f"set_on_error got {accepted}"
    assert starting, "the startup snapshot had ended before set_on_error was answered"
    assert _helper_completions(events.events[start : end + 1]) == {
        "demo/failing": types.StageStatus.FAILED,
        "demo/slow": types.StageStatus.RAN,
        "demo/downstream": types.StageStatus.RAN,
    }, "the startup run did not take the mode set during the startup snapshot"


# CI: a watch engine runs stages in worker processes
@pytest.mark.anyio
async def test_set_on_error_leaves_the_running_run_alone(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``set_on_error`` with ``keep_going`` during a run of mode ``fail``: that run keeps
    ``fail``, so demo/downstream is blocked when demo/failing fails; the next run, a watch
    rerun, takes ``keep_going`` and runs it."""
    pipeline = _helper_project(
        tmp_path, monkeypatch, _helper_keep_going_source(tmp_path), _KEEP_GOING_INPUTS
    )
    root = project.get_project_root()

    async with (
        _helper_served(pipeline, watch=True) as served,
        await _Connection.open(served.socket_path) as client,
        await _Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        with _helper_holding(tmp_path / "hold"):
            with _helper_holding(tmp_path / "hold_failing"):
                await _helper_call(client, "run", {"stages": None})
                await events.wait_for(_helper_is("stage_started", stage="demo/failing"))
                await events.wait_for(_helper_is("stage_started", stage="demo/slow"))
                accepted = await _helper_call(client, "set_on_error", {"mode": "keep_going"})
            await events.wait_for(_helper_is("stage_completed", stage="demo/failing"))
        first_start, first_end = await events.wait_for_run()
        # demo/slow waits until demo/failing has failed, as in the first run
        with _helper_holding(tmp_path / "hold"):
            (root / "data" / "raw" / "data.txt").write_text("2")
            await events.wait_for(
                _helper_is("stage_completed", stage="demo/failing"), start=first_end + 1
            )
        rerun_start, rerun_end = await events.wait_for_run(start=first_end + 1)

    assert accepted == _KEEP_GOING_REPLY, f"set_on_error got {accepted}"
    assert _helper_completions(events.events[first_start : first_end + 1]) == {
        "demo/failing": types.StageStatus.FAILED,
        "demo/slow": types.StageStatus.RAN,
        "demo/downstream": types.StageStatus.BLOCKED,
    }, "the run in progress did not keep its mode"
    assert _helper_completions(events.events[rerun_start : rerun_end + 1]) == {
        "demo/failing": types.StageStatus.FAILED,
        "demo/slow": types.StageStatus.RAN,
        "demo/downstream": types.StageStatus.RAN,
    }, "the next run did not take the new mode"


# CI: a watch engine runs stages in worker processes
@pytest.mark.anyio
async def test_set_on_error_during_a_run_reaches_the_request_a_missing_input_holds(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``set_on_error`` with ``keep_going`` during a run that then stops on the missing input
    data/raw/missing.txt: when the input arrives, the request the stop held runs with
    ``keep_going``."""
    pipeline = _helper_project(
        tmp_path,
        monkeypatch,
        _helper_keep_going_source(tmp_path, needs_call=_NEEDS_CALL),
        _KEEP_GOING_INPUTS,
    )
    root = project.get_project_root()

    async with (
        _helper_served(pipeline, watch=True) as served,
        await _Connection.open(served.socket_path) as client,
        await _Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        # The run waits for each reader of the registry before it checks its inputs
        async with served.eng.reading_registry():
            await _helper_call(client, "run", {"stages": None})
            await events.wait_for(_helper_is("engine_state_changed", state="active"))
            accepted = await _helper_call(client, "set_on_error", {"mode": "keep_going"})
        stopped_start, stopped_end = await events.wait_for_run()
        with _helper_holding(tmp_path / "hold"):
            (root / "data" / "raw" / "missing.txt").write_text("m")
            recovered = await events.wait_for(
                _helper_is("engine_state_changed", state="active"), start=stopped_end + 1
            )
            await events.wait_for(
                _helper_is("stage_completed", stage="demo/failing"), start=recovered
            )
        recovered_start, recovered_end = await events.wait_for_run(start=stopped_end + 1)

    assert accepted == _KEEP_GOING_REPLY, f"set_on_error got {accepted}"
    assert _helper_completions(events.events[stopped_start : stopped_end + 1]) == {}, (
        "the run ran a stage although an input was missing"
    )
    assert _helper_completions(events.events[recovered_start : recovered_end + 1]) == {
        "demo/failing": types.StageStatus.FAILED,
        "demo/slow": types.StageStatus.RAN,
        "demo/downstream": types.StageStatus.RAN,
        "demo/needs": types.StageStatus.RAN,
    }, "the held request did not take the new mode"


# demo/needs reads data/raw/missing.txt, which never exists; demo/healthy returns VERSION
_SKIP_SOURCE = """\
from pivot.compose import Pipeline, stage


@stage
def healthy() -> str:
    return {version!r}


@stage
def needs(text: str) -> str:
    return text


with Pipeline("demo") as pipeline:
    healthy()
    needs(pipeline.input("missing.txt"))
"""


def _helper_ends_the_skip(event: dict[str, object]) -> bool:
    """Whether a polled event is demo/healthy's completion, or the pipeline found invalid."""
    return (event["type"] == "stage_completed" and event["stage"] == "demo/healthy") or (
        event["type"] == "pipeline_reloaded" and event["error"] is not None
    )


# CI: a watch engine runs stages in worker processes
@pytest.mark.anyio
async def test_set_on_error_changes_the_reload_skip_of_missing_dependencies(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A watch session across all pipelines started in mode ``fail``; ``set_on_error`` with
    ``keep_going``; then an edit of pipeline.py. The reload's re-run leaves out demo/needs,
    whose input is missing, and runs demo/healthy, as keep-going across all pipelines does."""
    _helper_project(tmp_path, monkeypatch, _SKIP_SOURCE.format(version="v1"))
    root = project.get_project_root()
    pipeline = discovery.discover_pipeline(root, all_pipelines=True)
    assert pipeline is not None, "pipeline.py should define a pipeline"

    async with (
        _helper_served(pipeline, watch=True, all_pipelines=True) as served,
        await _Connection.open(served.socket_path) as client,
        await _Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        accepted = await _helper_call(client, "set_on_error", {"mode": "keep_going"})
        await events.poll()
        edited = len(events.events)
        (root / "pipeline.py").write_text(_SKIP_SOURCE.format(version="v2"))
        reload = await events.wait_for(_helper_is("pipeline_reloaded", error=None), start=edited)
        outcome = await events.wait_for(_helper_ends_the_skip, start=reload + 1)
        await events.wait_for(_helper_is("engine_state_changed", state="idle"), start=outcome)

    assert accepted == _KEEP_GOING_REPLY, f"set_on_error got {accepted}"
    assert (events.events[outcome]["type"], events.events[outcome].get("status")) == (
        "stage_completed",
        types.StageStatus.RAN,
    ), f"the reload's re-run ended as {events.events[outcome]}"
    assert "demo/needs" not in _helper_started(events.events[reload:]), (
        f"the reload's re-run started demo/needs, whose input is missing: {events.events[reload:]}"
    )


# CI: the served engine runs stages in worker processes
@pytest.mark.anyio
async def test_cancel_over_the_socket_starts_no_new_stage(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After ``cancel`` over the socket, the run starts no new stage: demo/slow, already
    running, ends, and demo/after, which waited for it, is cancelled."""
    hold = tmp_path / "hold"
    pipeline = _helper_project(tmp_path, monkeypatch, _helper_held_source(hold))

    async with (
        _helper_served(pipeline) as served,
        await _Connection.open(served.socket_path) as client,
        await _Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        with _helper_holding(hold):
            await _helper_call(client, "run", {"stages": ["demo/after"]})
            await events.wait_for(_helper_is("stage_started", stage="demo/slow"))
            cancelled = await _helper_call(client, "cancel", {})
            await anyio.wait_all_tasks_blocked()
        start, end = await events.wait_for_run()

    assert cancelled == {"jsonrpc": "2.0", "result": "accepted", "id": "cancel"}, cancelled
    assert _helper_started(events.events[start : end + 1]) == ["demo/slow"], (
        "the cancelled run started a stage after the cancel"
    )
    assert _helper_completions(events.events[start : end + 1]) == {
        "demo/slow": types.StageStatus.RAN,
        "demo/after": types.StageStatus.CANCELLED,
    }


# =============================================================================
# Which `pipeline_reloaded` event gives the result of an edit's reload
# =============================================================================

# The error of a run that stops because data/raw/missing.txt, which demo/needs reads, is missing
_MISSING_INPUT_ERROR = (
    "Stage 'demo/needs' depends on input 'missing.txt' (path data/raw/missing.txt), "
    + "which does not exist"
)

# What a `run` sent while the engine reloads edited code gets
_RELOADING_REPLY: dict[str, object] = {
    "jsonrpc": "2.0",
    "error": {
        "code": -32004,
        "message": "Engine is reloading: fingerprinting edited stages; try again when it is ready",
    },
    "id": "run",
}


def _helper_reload_changes(events: list[dict[str, object]]) -> list[tuple[object, ...]]:
    """The type, the state, the run id and the error of each ``pipeline_reloaded`` and
    ``engine_state_changed`` event among ``events``, in order."""
    return [
        (event["type"], event.get("state"), event["run_id"], event.get("error"))
        for event in events
        if event["type"] in ("pipeline_reloaded", "engine_state_changed")
    ]


def _helper_reload_diff(event: dict[str, object]) -> tuple[object, object, object]:
    """The stages that a ``pipeline_reloaded`` event names as added, removed and modified."""
    return (event["stages_added"], event["stages_removed"], event["stages_modified"])


def _helper_hold_the_reload_import(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[anyio.Event, anyio.Event]:
    """Hold the first reload of edited code before it imports the code
    (``Engine._reload_registry``) until the test sets the second event; the first is set when
    the reload gets there. The engine is reloading meanwhile (``Engine.is_reloading``)."""
    reached, release = anyio.Event(), anyio.Event()
    reload_registry = engine.Engine._reload_registry

    async def _held(eng: engine.Engine) -> dict[str, RegistryStageInfo] | str:
        if not reached.is_set():
            reached.set()
            await release.wait()
        return await reload_registry(eng)

    monkeypatch.setattr(engine.Engine, "_reload_registry", _held)
    return reached, release


def _helper_hold_the_reload_after_its_import(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[anyio.Event, anyio.Event]:
    """Hold the first reload of edited code once it has imported the code
    (``Engine._reload_registry``), before it sends its ``pipeline_reloaded``, until the test sets
    the second event; the first is set when the reload gets there."""
    reached, release = anyio.Event(), anyio.Event()
    reload_registry = engine.Engine._reload_registry

    async def _held(eng: engine.Engine) -> dict[str, RegistryStageInfo] | str:
        result = await reload_registry(eng)
        if not reached.is_set():
            reached.set()
            await release.wait()
        return result

    monkeypatch.setattr(engine.Engine, "_reload_registry", _held)
    return reached, release


# CI: a watch engine runs stages in worker processes
@pytest.mark.anyio
async def test_reload_event_of_an_edit_while_idle_has_an_empty_run_id(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An edit of pipeline.py while no run is in progress: the first ``pipeline_reloaded`` after
    it has an empty run id and gives the reload's result (demo/downstream modified). The re-run
    that the reload starts stops on the missing input of demo/needs and sends a
    ``pipeline_reloaded`` of its own, with the re-run's id."""
    pipeline = _helper_project(
        tmp_path,
        monkeypatch,
        _helper_keep_going_source(tmp_path, needs_call=_NEEDS_CALL),
        _KEEP_GOING_INPUTS,
    )
    pipeline_py = project.get_project_root() / "pipeline.py"

    async with (
        _helper_served(pipeline, watch=True) as served,
        await _Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        await events.poll()
        edited = len(events.events)
        pipeline_py.write_text(
            _helper_keep_going_source(tmp_path, needs_call=_NEEDS_CALL, downstream_suffix="-edited")
        )
        reload = await events.wait_for(_helper_is("pipeline_reloaded"), start=edited)
        rerun_start, rerun_end = await events.wait_for_run(start=reload)

    rerun = events.events[rerun_start]["run_id"]
    changes = _helper_reload_changes(events.events[edited : rerun_end + 1])
    assert changes == [
        ("pipeline_reloaded", None, "", None),
        ("engine_state_changed", "active", rerun, None),
        ("pipeline_reloaded", None, rerun, _MISSING_INPUT_ERROR),
        ("engine_state_changed", "idle", rerun, None),
    ], f"after the edit: {changes}"
    assert _helper_reload_diff(events.events[reload]) == ([], [], ["demo/downstream"]), (
        f"the first pipeline_reloaded after the edit is not the reload's: {events.events[reload]}"
    )


# CI: a watch engine runs stages in worker processes
@pytest.mark.anyio
async def test_reload_event_of_an_edit_during_a_run_has_an_empty_run_id_after_the_runs_own(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """An edit of pipeline.py while run R is in progress: the reload waits for R's end. R then
    stops on the missing input of demo/needs and sends a ``pipeline_reloaded`` of its own, with
    R's id. The reload's ``pipeline_reloaded``, the first after the edit with an empty run id,
    comes next and gives the reload's result (demo/downstream modified). The re-run that the
    reload starts sends a ``pipeline_reloaded`` of its own, with the re-run's id."""
    pipeline = _helper_project(
        tmp_path,
        monkeypatch,
        _helper_keep_going_source(tmp_path, needs_call=_NEEDS_CALL),
        _KEEP_GOING_INPUTS,
    )
    pipeline_py = project.get_project_root() / "pipeline.py"
    caplog.set_level(logging.INFO, logger=engine.__name__)

    async with (
        _helper_served(pipeline, watch=True) as served,
        await _Connection.open(served.socket_path) as client,
        await _Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        # The run waits for each reader of the registry before it checks its inputs
        async with served.eng.reading_registry():
            await _helper_call(client, "run", {"stages": None})
            run_start = await events.wait_for(_helper_is("engine_state_changed", state="active"))
            pipeline_py.write_text(
                _helper_keep_going_source(
                    tmp_path, needs_call=_NEEDS_CALL, downstream_suffix="-edited"
                )
            )
            await _helper_wait_deferred(caplog)
        reload = await events.wait_for(_helper_is("pipeline_reloaded", run_id=""), start=run_start)
        rerun_start, rerun_end = await events.wait_for_run(start=reload)

    run_r = events.events[run_start]["run_id"]
    rerun = events.events[rerun_start]["run_id"]
    changes = _helper_reload_changes(events.events[run_start : rerun_end + 1])
    assert changes == [
        ("engine_state_changed", "active", run_r, None),
        ("pipeline_reloaded", None, run_r, _MISSING_INPUT_ERROR),
        ("pipeline_reloaded", None, "", None),
        ("engine_state_changed", "active", rerun, None),
        ("pipeline_reloaded", None, rerun, _MISSING_INPUT_ERROR),
        ("engine_state_changed", "idle", rerun, None),
    ], f"from R's start: {changes}"
    assert _helper_reload_diff(events.events[reload]) == ([], [], ["demo/downstream"]), (
        f"the first pipeline_reloaded with an empty run id is not the reload's: "
        f"{events.events[reload]}"
    )


# CI: a watch engine runs stages in worker processes
@pytest.mark.anyio
async def test_reload_event_carries_the_id_of_a_run_that_starts_during_its_import(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Run R of demo/slow ends with a reload deferred to its end, of an edit that removes
    demo/other; the test holds the reload before it imports the edited code. A ``run`` sent
    now gets -32004, but the engine takes run C of demo/twin, which the server passed to it
    before the reload began (the test puts C in the engine's input stream), and starts it.
    While C is in progress, the reload's ``pipeline_reloaded`` carries C's id, as C's own
    events do, and no ``pipeline_reloaded`` with an empty run id comes: its run id does not
    tell a client that the event is the reload's. The test holds C before its stages until the
    reload has started its re-run, which restarts the workers and cancels C."""
    hold = tmp_path / "hold"
    pipeline = _helper_project(tmp_path, monkeypatch, _helper_held_source(hold))
    pipeline_py = project.get_project_root() / "pipeline.py"
    caplog.set_level(logging.INFO, logger=engine.__name__)
    import_reached, import_release = _helper_hold_the_reload_import(monkeypatch)

    async with (
        _helper_served(pipeline, watch=True) as served,
        await _Connection.open(served.socket_path) as client,
        await _Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        input_send = served.eng._input_send
        assert input_send is not None, "the engine has no input stream"
        with _helper_holding(hold):
            await _helper_call(client, "run", {"stages": ["demo/slow"]})
            started = await events.wait_for(_helper_is("stage_started", stage="demo/slow"))
            pipeline_py.write_text(_helper_held_source(hold, other_call=""))
            await _helper_wait_deferred(caplog)
        with anyio.fail_after(_RUN_TIMEOUT):
            await import_reached.wait()
        refused = await _helper_call(client, "run", {"stages": ["demo/twin"]})
        # C waits for each reader of the registry once it has started, before its stages
        async with served.eng.reading_registry():
            await input_send.send(
                served.eng.session_request(["demo/twin"], force=False, reason="agent")
            )
            run_start = await events.wait_for(
                _helper_is("engine_state_changed", state="active"), start=started
            )
            import_release.set()
            reload = await events.wait_for(_helper_is("pipeline_reloaded"), start=started)
            with anyio.fail_after(_RUN_TIMEOUT):
                await served.eng.wait_for_fingerprints()
        replay_start, replay_end = await events.wait_for_run(start=reload)

    run_c = events.events[run_start]["run_id"]
    replay = events.events[replay_start]["run_id"]
    assert refused == _RELOADING_REPLY, f"a run sent during the reload got {refused}"
    changes = _helper_reload_changes(events.events[started : replay_end + 1])
    assert changes == [
        ("engine_state_changed", "active", run_c, None),
        ("pipeline_reloaded", None, run_c, None),
        ("engine_state_changed", "active", replay, None),
        ("engine_state_changed", "idle", replay, None),
    ], f"after R's stage started: {changes}"
    assert replay not in (run_c, ""), f"C ran under {run_c}, the replay after it under {replay}"
    assert events.events[reload]["stages_removed"] == ["demo/other"], (
        f"the pipeline_reloaded with C's id is not the reload's: {events.events[reload]}"
    )


# CI: a watch engine runs stages in worker processes
@pytest.mark.anyio
async def test_first_reload_event_after_an_edit_during_a_reload_can_be_the_earlier_reloads(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An edit E1 of pipeline.py removes demo/other. Once E1's reload has imported the edited
    code, and before it sends its ``pipeline_reloaded`` (the test holds it there), an edit E2
    brings demo/other back. The first ``pipeline_reloaded`` after E2, with an empty run id, is
    E1's result, which misses E2."""
    hold = tmp_path / "hold"
    pipeline = _helper_project(tmp_path, monkeypatch, _helper_held_source(hold))
    pipeline_py = project.get_project_root() / "pipeline.py"
    import_reached, import_release = _helper_hold_the_reload_after_its_import(monkeypatch)

    async with (
        _helper_served(pipeline, watch=True) as served,
        await _Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        pipeline_py.write_text(_helper_held_source(hold, other_call=""))
        with anyio.fail_after(_RUN_TIMEOUT):
            await import_reached.wait()
        await events.poll()
        second_edit = len(events.events)
        pipeline_py.write_text(_helper_held_source(hold))
        import_release.set()
        first = await events.wait_for(_helper_is("pipeline_reloaded"), start=second_edit)
        await events.wait_for_run(start=first)

    first_reload = events.events[first]
    assert (first_reload["run_id"], first_reload["error"]) == ("", None), first_reload
    assert _helper_reload_diff(first_reload) == ([], ["demo/other"], []), (
        f"the first pipeline_reloaded after E2 is not E1's result: {first_reload}"
    )


# A params.yaml key that names no stage of `_KEEP_GOING_SOURCE`'s pipeline: the startup snapshot
# finds the pipeline invalid, and so does each reload until the key goes
_BAD_PARAMS = "demo/zzz:\n  x: 1\n"

_BAD_PARAMS_ERROR = (
    "params.yaml key 'demo/zzz' names no stage in pipeline 'demo'; "
    + "run 'pivot list' to see its stages"
)

# What a `run` sent while a watched engine takes its startup snapshot gets
_STARTING_REPLY: dict[str, object] = {
    "jsonrpc": "2.0",
    "error": {
        "code": -32004,
        "message": "Engine is starting: fingerprinting stages; try again when it is ready",
    },
    "id": "run",
}

# How long a test waits for a reload that must not come, in seconds: forty times the file
# watcher's debounce of 50 ms
_NO_RELOAD_S = 2


# CI: a watch engine, which runs stages in worker processes once its pipeline is valid
@pytest.mark.anyio
async def test_edit_during_the_startup_snapshot_gets_no_reload_and_the_snapshots_event_follows_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An edit of pipeline.py while a watch session takes its startup snapshot, which the test
    holds and which finds params.yaml bad: ``run`` gets -32004 then. The file watcher starts
    after the snapshot and reports only later changes, so the edit gets no reload. The first
    ``pipeline_reloaded`` the client sees after the edit is the snapshot's, with an empty run id
    and the snapshot's error, and no other comes within ``_NO_RELOAD_S``. An edit made once the
    snapshot's event has arrived gets its reload."""
    pipeline = _helper_project(
        tmp_path,
        monkeypatch,
        _helper_keep_going_source(tmp_path),
        {**_KEEP_GOING_INPUTS, "params.yaml": _BAD_PARAMS},
    )
    pipeline_py = project.get_project_root() / "pipeline.py"
    snapshot_release = anyio.Event()
    take_snapshot = engine.Engine._fingerprint_watched_stages

    async def _held_snapshot(eng: engine.Engine) -> None:
        await snapshot_release.wait()
        await take_snapshot(eng)

    monkeypatch.setattr(engine.Engine, "_fingerprint_watched_stages", _held_snapshot)

    async with (
        _helper_watch_session(pipeline) as served,
        await _Connection.open(served.socket_path) as client,
        await _Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        refused = await _helper_call(client, "run", {})
        pipeline_py.write_text(_helper_keep_going_source(tmp_path, downstream_suffix="-edited"))
        snapshot_release.set()
        await events.wait_for(_helper_is("pipeline_reloaded"))
        await anyio.sleep(_NO_RELOAD_S)
        await events.poll()
        quiet = len(events.events)
        pipeline_py.write_text(_helper_keep_going_source(tmp_path, downstream_suffix="-again"))
        later = await events.wait_for(_helper_is("pipeline_reloaded"), start=quiet)

    assert refused == _STARTING_REPLY, f"a run sent during the startup snapshot got {refused}"
    changes = _helper_reload_changes(events.events[:quiet])
    assert changes == [("pipeline_reloaded", None, "", _BAD_PARAMS_ERROR)], (
        f"until {_NO_RELOAD_S} s after the snapshot's event: {changes}"
    )
    assert _helper_reload_changes(events.events[later : later + 1]) == [
        ("pipeline_reloaded", None, "", _BAD_PARAMS_ERROR)
    ], f"the edit made after the snapshot's event got {events.events[later]}"


def _helper_hold_the_watcher_restart(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[anyio.Event, anyio.Event]:
    """Hold the next file watch that starts (``watchfiles.awatch``) before it watches, until the
    test sets the second event; the first is set when that start gets there. The watch that runs
    now keeps running. ``FilesystemSource.run`` starts the next watch once a reload has set its
    watch paths (``FilesystemSource.set_watch_paths``), which stops the watch that runs."""
    reached, release = anyio.Event(), anyio.Event()
    awatch = watchfiles.awatch

    async def _held(
        *paths: pathlib.Path, debounce: int, stop_event: anyio.Event
    ) -> AsyncIterator[set[tuple[watchfiles.Change, str]]]:
        if not reached.is_set():
            reached.set()
            await release.wait()
        async with contextlib.aclosing(
            awatch(*paths, debounce=debounce, stop_event=stop_event)
        ) as watch:
            async for changes in watch:
                yield changes

    monkeypatch.setattr(watchfiles, "awatch", _held)
    return reached, release


# CI: a watch engine runs stages in worker processes
@pytest.mark.anyio
async def test_edit_after_a_reload_event_and_before_the_watcher_restarts_gets_no_reload(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An edit E1 of pipeline.py removes demo/other. Its reload sends its ``pipeline_reloaded``,
    then restarts the file watcher: it stops the old watch, and the test holds the new one
    before it starts. Once the client has E1's event and E1's re-run has ended, an edit E2
    brings demo/other back while no watch runs. So E2 gets no reload: once the test lets the
    new watch start, no ``pipeline_reloaded`` and no run come within ``_NO_RELOAD_S``. The same
    edit made again, E3, gets its reload, which finds demo/other added: the engine never loaded
    E2."""
    hold = tmp_path / "hold"
    pipeline = _helper_project(tmp_path, monkeypatch, _helper_held_source(hold))
    pipeline_py = project.get_project_root() / "pipeline.py"

    async with (
        _helper_served(pipeline, watch=True) as served,
        await _Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        restart_reached, restart_release = _helper_hold_the_watcher_restart(monkeypatch)
        await events.poll()
        first_edit = len(events.events)
        pipeline_py.write_text(_helper_held_source(hold, other_call=""))
        reload = await events.wait_for(_helper_is("pipeline_reloaded", run_id=""), start=first_edit)
        await events.wait_for_run(start=reload)
        with anyio.fail_after(_RUN_TIMEOUT):
            await restart_reached.wait()
        await events.poll()
        second_edit = len(events.events)
        pipeline_py.write_text(_helper_held_source(hold))
        restart_release.set()
        await anyio.sleep(_NO_RELOAD_S)
        await events.poll()
        quiet = len(events.events)
        pipeline_py.write_text(_helper_held_source(hold))
        again = await events.wait_for(_helper_is("pipeline_reloaded", run_id=""), start=quiet)
        await events.wait_for_run(start=again)

    first_reload = events.events[reload]
    assert (first_reload["error"], _helper_reload_diff(first_reload)) == (
        None,
        ([], ["demo/other"], []),
    ), f"the first pipeline_reloaded after E1 is not E1's result: {first_reload}"
    changes = _helper_reload_changes(events.events[second_edit:quiet])
    assert changes == [], f"until {_NO_RELOAD_S} s after the new watch could start: {changes}"
    again_reload = events.events[again]
    assert (again_reload["error"], _helper_reload_diff(again_reload)) == (
        None,
        (["demo/other"], [], []),
    ), f"the edit made again once the new watch could start got {again_reload}"
