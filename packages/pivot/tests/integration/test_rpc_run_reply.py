from __future__ import annotations

import json
import socket
from typing import TYPE_CHECKING

import anyio
import pytest

from pivot import run_history
from pivot.engine import agent_rpc
from pivot.engine import types as engine_types
from tests.integration import serve_test_support

if TYPE_CHECKING:
    import pathlib

_ACCEPTED_RUN: dict[str, object] = {"jsonrpc": "2.0", "result": "accepted", "id": 1}


async def _helper_run_reply(
    root: pathlib.Path, params: dict[str, object]
) -> tuple[list[dict[str, object]], list[str]]:
    """Send ``run`` with ``params`` and ``id`` 1 to a server whose engine never reads what it
    is sent. Returns the server's replies to it and the type of each request the engine got."""
    socket_path = root / "agent.sock"
    async with serve_test_support.empty_engine(root) as eng:
        handler = agent_rpc.AgentRpcHandler(engine=eng)
        async with (
            serve_test_support.serving(socket_path, handler) as engine_queue,
            await serve_test_support.Connection.open(socket_path) as connection,
        ):
            await connection.send({"jsonrpc": "2.0", "method": "run", "params": params, "id": 1})
            replies = await connection.replies_before_probe()
            requests = serve_test_support.received_requests(engine_queue)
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

    async with serve_test_support.empty_engine(set_project_root) as eng:
        handler = agent_rpc.AgentRpcHandler(engine=eng)
        async with (
            serve_test_support.serving(socket_path, handler) as engine_queue,
            await serve_test_support.Connection.open(socket_path) as connection,
        ):
            await connection.send(
                {"jsonrpc": "2.0", "method": "run", "params": {"return_run_id": True}}
            )
            replies = await connection.replies_before_probe()
            requests = serve_test_support.received_requests(engine_queue)

    assert replies == [], f"the notification got {replies}"
    assert requests == ["run_requested"], f"the engine got {requests}"


def _helper_unread(connection: serve_test_support.Connection) -> bytes:
    """What the server has sent on ``connection`` that the client has not read, read without
    waiting."""
    try:
        waiting = connection.raw_socket.recv(
            serve_test_support.ONE_MIB, socket.MSG_PEEK | socket.MSG_DONTWAIT
        )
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

    async with serve_test_support.empty_engine(set_project_root) as eng:
        handler = agent_rpc.AgentRpcHandler(engine=eng)
        async with (
            serve_test_support.serving(socket_path, handler) as engine_queue,
            await serve_test_support.Connection.open(socket_path) as connection,
        ):
            await connection.send_bytes(
                json.dumps(run).encode() + b"\n" + json.dumps(status).encode() + b"\n"
            )
            with anyio.fail_after(serve_test_support.TIMEOUT):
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
        "result": serve_test_support.IDLE_STATUS,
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

    async with serve_test_support.empty_engine(set_project_root) as eng:
        handler = agent_rpc.AgentRpcHandler(engine=eng)
        async with (
            serve_test_support.serving(socket_path, handler) as engine_queue,
            await serve_test_support.Connection.open(socket_path) as connection,
        ):
            await connection.send(
                {"jsonrpc": "2.0", "method": "run", "params": {"return_run_id": True}, "id": 1}
            )
            with anyio.fail_after(serve_test_support.TIMEOUT):
                request = await engine_queue.receive()
            # As a rejected reload leaves the engine, between the server's check and the engine
            monkeypatch.setattr(eng, "_pipeline_error", serve_test_support.PIPELINE_ERROR)
            assert request["type"] == "run_requested", f"the engine got {request}"
            await eng._handle_run_requested(request)
            reply = await connection.reply()
            state_after = eng.state

    assert reply == {
        "jsonrpc": "2.0",
        "error": {
            "code": -32003,
            "message": f"Pipeline invalid - waiting for fix: {serve_test_support.PIPELINE_ERROR}",
        },
        "id": 1,
    }, f"the refused run got {reply}"
    assert state_after == engine_types.EngineState.IDLE, "the engine started the refused run"
