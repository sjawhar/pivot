from __future__ import annotations

import asyncio
import contextlib
import errno
import os
import pathlib
import resource
import socket
import subprocess
import sys
import threading
import time
from typing import TYPE_CHECKING

import anyio
import pytest

from pivot import unix_socket
from pivot.engine import agent_rpc, types
from pivot_tui.testing import fake_server, socket_waits

if TYPE_CHECKING:
    from collections.abc import Iterator

    from anyio.streams.memory import MemoryObjectSendStream


@contextlib.contextmanager
def _helper_descriptor_pressure() -> Iterator[None]:
    # Called only by the dedicated child below, never by pytest's process.
    original = resource.getrlimit(resource.RLIMIT_NOFILE)
    highest = max(int(path.name) for path in pathlib.Path("/dev/fd").iterdir())
    fillers = list[int]()
    try:
        soft = highest + 16
        if original[0] != resource.RLIM_INFINITY:
            soft = min(original[0], soft)
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, original[1]))
        for _ in range(256):
            try:
                fillers.append(os.open(os.devnull, os.O_RDONLY))
            except OSError as error:
                assert error.errno == errno.EMFILE, "pressure failed for another reason"
                break
        else:
            raise AssertionError("256 owned fillers did not exhaust the lowered limit")
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, original)
        for descriptor in fillers:
            os.close(descriptor)


async def _helper_eof(raw: socket.socket) -> None:
    while True:
        try:
            chunk = raw.recv(65536)
        except BlockingIOError:
            await anyio.sleep(0.001)
            continue
        assert not chunk, "a queued client received a reply"
        return


def _helper_capacity() -> None:
    # Fillers are still held: cleanup itself must return descriptor capacity.
    descriptor = os.open(os.devnull, os.O_RDONLY)
    os.close(descriptor)


async def _helper_source(
    source: agent_rpc.AgentRpcSource,
    send: MemoryObjectSendStream[types.InputEvent],
    ended: anyio.Event,
) -> None:
    try:
        await source.run(send)
    finally:
        ended.set()


def _helper_rescue(
    source: agent_rpc.AgentRpcSource,
    server: fake_server.FakeRpcServer,
    clients: list[socket.socket],
    failures: list[str],
) -> None:
    failures.append("the independent watchdog rescued a shielded socket wait")
    for conn in tuple(source._open) + tuple(server._connections):
        unix_socket.end_waits(conn)
    source._wake.set()
    if server._wake is not None:
        server._wake.set()
    for client in clients:
        with contextlib.suppress(OSError):
            client.shutdown(socket.SHUT_RDWR)


async def _helper_child(kind: str, with_request: bool, root: pathlib.Path) -> None:
    clients = list[socket.socket]()
    path = root / "pressure.sock"
    ready = threading.Event()
    source = agent_rpc.AgentRpcSource(socket_path=path, ready=ready)
    ended = anyio.Event()
    server = fake_server.FakeRpcServer()
    failures = list[str]()
    watchdog = asyncio.get_running_loop().call_later(
        8, _helper_rescue, source, server, clients, failures
    )
    send, receive = anyio.create_memory_object_stream[types.InputEvent]()
    try:
        with anyio.fail_after(10), socket_waits.record_socket_waits() as waits:
            async with send, receive:
                async with anyio.create_task_group() as group:
                    if kind == "agent":
                        group.start_soon(_helper_source, source, send, ended)
                        while not ready.is_set():
                            await anyio.sleep(0.001)
                    else:
                        await server.start(path)
                    await anyio.wait_all_tasks_blocked()
                    try:
                        for _ in range(3):
                            client = socket.socket(socket.AF_UNIX)
                            clients.append(client)
                            client.setblocking(False)
                            with unix_socket._address(path) as address:
                                client.connect(address)
                            if with_request:
                                client.sendall(b'{"jsonrpc":"2.0","method":"status","id":1}\n')
                        with _helper_descriptor_pressure():
                            with pytest.raises(OSError) as raised:
                                os.open(os.devnull, os.O_RDONLY)
                            assert raised.value.errno == errno.EMFILE, "the child is not exhausted"
                            started = time.monotonic()
                            if kind == "agent":
                                group.cancel_scope.cancel()
                                with anyio.CancelScope(shield=True):
                                    await ended.wait()
                                    for client in clients:
                                        await _helper_eof(client)
                            else:
                                await server.stop()
                                for client in clients:
                                    await _helper_eof(client)
                            assert time.monotonic() - started < 2, "pressure delayed cleanup"
                            _helper_capacity()
                        assert not path.exists(), "stop left its listener published"
                    finally:
                        for client in clients:
                            client.close()
                        await server.stop()
        waits.assert_clean()
        assert not failures, failures
    finally:
        watchdog.cancel()


# CI: only this child changes RLIMIT_NOFILE. Never run this file in the issue pod.
@pytest.mark.skipif(
    not os.environ.get("CI"), reason="real descriptor exhaustion runs in a CI child"
)
@pytest.mark.parametrize(
    "kind", [pytest.param("agent", id="agent"), pytest.param("fake", id="fake")]
)
@pytest.mark.parametrize(
    "with_request", [pytest.param(False, id="silent"), pytest.param(True, id="with_a_request")]
)
def test_queued_clients_read_eof_under_descriptor_pressure_in_a_child(
    tmp_path: pathlib.Path, kind: str, with_request: bool
) -> None:
    result = subprocess.run(
        [sys.executable, __file__, kind, str(int(with_request)), str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=25,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__":
    asyncio.run(_helper_child(sys.argv[1], bool(int(sys.argv[2])), pathlib.Path(sys.argv[3])))
