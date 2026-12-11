"""Shared setup and observations for serve integration tests."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import logging
import os
import pathlib
import threading
import typing
from typing import TYPE_CHECKING, cast

import anyio
import anyio.abc
import anyio.streams.buffered

from pivot import compose, run_history, unix_socket
from pivot.engine import agent_rpc, engine
from pivot.engine import types as engine_types
from tests.conftest import send_rpc

if TYPE_CHECKING:
    import socket
    from collections.abc import AsyncIterator

    import pytest
    from anyio.streams.memory import MemoryObjectReceiveStream

_NOOP_PIPELINE = """\
import pathlib

from pivot.compose import Pipeline, stage


pipeline = Pipeline("test", root=pathlib.Path(__file__).parent)


@stage
def noop() -> None:
    pass


with pipeline:
    noop()
"""


def create_project(project: pathlib.Path, pipeline: str) -> None:
    """Create a project whose ``pipeline.py`` holds the source ``pipeline``."""
    (project / ".pivot").mkdir(parents=True)
    (project / ".git").mkdir()
    (project / "pipeline.py").write_text(pipeline)


def create_noop_project(project: pathlib.Path) -> None:
    """Create a project with a pipeline containing one no-op stage."""
    create_project(project, _NOOP_PIPELINE)


def process_signal_disposition(pid: int, signum: int) -> str:
    """Return whether the kernel reports ``signum`` ignored, caught, or at its default."""
    masks = {
        key: int(value, 16)
        for key, _, value in (
            line.partition(":")
            for line in pathlib.Path(f"/proc/{pid}/status").read_text().splitlines()
        )
        if key in ("SigIgn", "SigCgt")
    }
    bit = 1 << (signum - 1)
    return "ignored" if masks["SigIgn"] & bit else "caught" if masks["SigCgt"] & bit else "default"


def serve_state(socket_path: pathlib.Path) -> str | None:
    """The serve session's engine state over RPC, or None while its socket is not answering."""
    try:
        response = send_rpc(socket_path, "status")
    except (ConnectionRefusedError, FileNotFoundError):
        return None
    result = response.get("result")
    return typing.cast("dict[str, str]", result)["state"] if isinstance(result, dict) else None


# The longest one step of a test waits for the server, in seconds
TIMEOUT = 10


# Room for the requests a server sends its engine; no engine reads them unless a test does
ENGINE_QUEUE = 64


# The server reads a request line of at most this many bytes, its newline included
ONE_MIB = 1_048_576


# The socket path relative to the project root, where each test of a `pivot` process works
SOCKET = pathlib.Path(".pivot", "agent.sock")


# A request that each server answers with an error, whatever its engine's state
PROBE: dict[str, object] = {"jsonrpc": "2.0", "method": "no_such_method", "id": "probe"}


# What `status` answers while no run runs
IDLE_STATUS: dict[str, object] = {"state": "idle", "running": [], "pending": []}


PIPELINE_ERROR = "Stage 'test/broken': captures non-scalar variable 'X'"


@dataclasses.dataclass(frozen=True)
class Connection:
    """A client connection to the server under test, read one line at a time.

    ``async with await Connection.open(path) as connection`` closes it when the block ends.
    """

    stream: anyio.abc.SocketStream
    reader: anyio.streams.buffered.BufferedByteReceiveStream

    @classmethod
    async def open(cls, socket_path: pathlib.Path) -> Connection:
        stream = await unix_socket.connect_unix(socket_path)
        return cls(stream, anyio.streams.buffered.BufferedByteReceiveStream(stream))

    async def __aenter__(self) -> Connection:
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        await self.stream.aclose()

    @property
    def raw_socket(self) -> socket.socket:
        return self.stream.extra(anyio.abc.SocketAttribute.raw_socket)

    @property
    def socket_name(self) -> str:
        """This end's name in ``/proc/self/fd`` (Linux)."""
        return os.readlink(f"/proc/self/fd/{self.raw_socket.fileno()}")

    async def send(self, message: object) -> None:
        """Send ``message`` as one JSON line."""
        await self.stream.send(json.dumps(message).encode() + b"\n")

    async def send_bytes(self, data: bytes) -> None:
        await self.stream.send(data)

    async def reply(self) -> dict[str, object]:
        """The server's next line, parsed."""
        with anyio.move_on_after(TIMEOUT):
            line = await self.reader.receive_until(b"\n", ONE_MIB)
            return cast("dict[str, object]", json.loads(line))
        raise AssertionError(f"the server sent no line within {TIMEOUT} s")

    async def replies_before_probe(self) -> list[dict[str, object]]:
        """Each reply that comes before the server's reply to a probe request sent now.

        The server answers the lines of one connection one at a time, in order, so these are
        its replies to the lines sent before the probe: an empty list when it answered none.
        """
        await self.send(PROBE)
        replies = list[dict[str, object]]()
        while (reply := await self.reply()).get("id") != PROBE["id"]:
            replies.append(reply)
        return replies

    async def read_to_close(self) -> bytes:
        """Every byte the server sends from now until it closes the connection."""
        received = bytearray()
        with anyio.move_on_after(TIMEOUT):
            while True:
                try:
                    received += await self.reader.receive()
                except (anyio.EndOfStream, anyio.BrokenResourceError):
                    # A server that closes with bytes of this client unread resets the connection:
                    # the client reads the reset after the last byte the server sent.
                    return bytes(received)
        raise AssertionError(
            f"the server kept the connection open {TIMEOUT} s after sending {bytes(received)!r}"
        )


@contextlib.asynccontextmanager
async def serving(
    socket_path: pathlib.Path,
    handler: agent_rpc.AgentRpcHandler | None = None,
    claim: agent_rpc.SocketClaim | None = None,
) -> AsyncIterator[MemoryObjectReceiveStream[engine_types.InputEvent]]:
    """Serve an ``AgentRpcSource`` at ``socket_path`` on this event loop while the block runs,
    handed ``claim`` (without one, it claims the path itself).

    Yields the stream of what the server sends its engine, which nothing reads unless the test
    does. When the block ends, the server stops as a server stops: its task is cancelled.
    """
    send, engine_queue = anyio.create_memory_object_stream[engine_types.InputEvent](ENGINE_QUEUE)
    ready = threading.Event()
    source = agent_rpc.AgentRpcSource(
        socket_path=socket_path, handler=handler, ready=ready, claim=claim
    )
    async with send, engine_queue, anyio.create_task_group() as tg:
        tg.start_soon(source.run, send)
        with anyio.fail_after(TIMEOUT):
            while not ready.is_set():
                await anyio.sleep(0.01)
        yield engine_queue
        tg.cancel_scope.cancel()


def received_requests(
    engine_queue: MemoryObjectReceiveStream[engine_types.InputEvent],
) -> list[str]:
    """The type of each request the server has sent its engine so far, oldest first."""
    received = list[str]()
    with contextlib.suppress(anyio.WouldBlock):
        while True:
            received.append(engine_queue.receive_nowait()["type"])
    return received


@contextlib.asynccontextmanager
async def empty_engine(root: pathlib.Path) -> AsyncIterator[engine.Engine]:
    """An engine of the empty pipeline at ``root``. No test runs its loop, so no engine reads what
    a server sends it."""
    async with engine.Engine(pipeline=compose.Pipeline("test", root=root)) as eng:
        yield eng


def logged_errors(caplog: pytest.LogCaptureFixture) -> list[str]:
    """Each error the server logged, with the exception it logged."""
    return [
        f"{record.getMessage()}: {record.exc_info[1]!r}" if record.exc_info else record.getMessage()
        for record in caplog.records
        if record.name == agent_rpc.__name__ and record.levelno >= logging.ERROR
    ]


def waiting_request(eng: engine.Engine, stages: list[str]) -> engine._WaitingRequest:
    """A request of ``stages`` that waits to replay under an id its reply already named, as the
    engine holds it: with the session's error mode, which it took when the engine took it."""
    request = eng.session_request(stages, force=False, reason="agent")
    request["on_error"] = eng._session_on_error
    request["run_id"] = run_history.generate_run_id()
    return engine._WaitingRequest(request)


def named_run(reply: dict[str, object]) -> str:
    """The run id that a ``run`` reply names: its result must be ``{"run_id": <id>}``."""
    result = reply.get("result")
    assert isinstance(result, dict), f"the run reply named no run id: {reply}"
    named = cast("dict[str, object]", result)
    run_id = named.get("run_id")
    assert sorted(named) == ["run_id"] and isinstance(run_id, str) and run_id, (
        f"the run reply named no run id: {reply}"
    )
    return run_id
