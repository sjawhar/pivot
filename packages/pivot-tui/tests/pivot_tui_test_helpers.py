"""Test helpers for TUI tests."""

# pyright: reportMissingImports=false

from __future__ import annotations

import asyncio
import collections
import contextlib
import dataclasses
import stat
import time
from typing import TYPE_CHECKING, Literal, cast, final

import anyio
import anyio.abc

import pivot_tui.client
from pivot.types import StageExplanation, StageStatus, TuiMessageType, TuiStatusMessage
from pivot_tui import run as run_tui
from pivot_tui import unix_socket
from pivot_tui.screens import confirm_dialog

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable, Iterator

    from textual.pilot import Pilot

    from pivot_tui.testing import FakeRpcServer


async def wait_for_socket(socket_path: pathlib.Path, timeout: float = 5.0) -> None:
    """Wait for Unix socket to be created and connectable.

    Args:
        socket_path: Path to the Unix socket file.
        timeout: Maximum time to wait in seconds.

    Raises:
        TimeoutError: If socket is not created within timeout.
    """
    deadline = anyio.current_time() + timeout
    while anyio.current_time() < deadline:
        if socket_path.exists():
            try:
                mode = socket_path.stat().st_mode
                if stat.S_ISSOCK(mode):
                    connection = await anyio.connect_unix(str(socket_path))
                    await connection.aclose()
                    return
            except (OSError, anyio.BrokenResourceError, anyio.ClosedResourceError):
                pass
        await anyio.sleep(0.05)
    msg = f"Socket {socket_path} not created and connectable within {timeout}s"
    raise TimeoutError(msg)


@dataclasses.dataclass(frozen=True)
class Call:
    """One call the app made on its client: the method and its arguments by name."""

    method: str
    params: dict[str, object]


@dataclasses.dataclass(frozen=True)
class Reply:
    """The call returns ``value``."""

    value: object


@dataclasses.dataclass(frozen=True)
class Raise:
    """The call raises ``error``."""

    error: Exception


@dataclasses.dataclass(frozen=True)
class Hold:
    """The call waits until the test sets ``release``, then ends as ``then`` says."""

    release: anyio.Event
    then: Reply | Raise


type Outcome = Reply | Raise | Hold


@final
class RecordingClient:
    """A client that follows ``PivotClient``.

    Each call is appended to ``calls`` when it starts, then ends with the next outcome that
    ``script`` queued for its method. A call with no outcome queued gets the reply of an engine
    that accepts it and has nothing to report.
    """

    def __init__(self) -> None:
        self.calls = list[Call]()
        self._outcomes = collections.defaultdict[str, collections.deque[Outcome]](collections.deque)

    def script(self, method: str, *outcomes: Outcome) -> None:
        """Queue the outcomes of the next calls of ``method``, in call order."""
        self._outcomes[method].extend(outcomes)

    async def _answer[T](self, method: str, params: dict[str, object], default: T) -> T:
        self.calls.append(Call(method, params))
        queued = self._outcomes[method]
        outcome = queued.popleft() if queued else Reply(default)
        if isinstance(outcome, Hold):
            await outcome.release.wait()
            outcome = outcome.then
        if isinstance(outcome, Raise):
            raise outcome.error
        return cast("T", outcome.value)

    async def connect(self, socket_path: pathlib.Path) -> None:
        await self._answer("connect", {"socket_path": socket_path}, None)

    async def disconnect(self) -> None:
        await self._answer("disconnect", {}, None)

    def end_calls(self) -> None:
        self.calls.append(Call("end_calls", {}))

    async def run(self, stages: list[str] | None = None, *, force: bool = False) -> bool:
        return await self._answer("run", {"stages": stages, "force": force}, True)

    async def cancel(self) -> bool:
        return await self._answer("cancel", {}, True)

    async def commit(self) -> pivot_tui.client.CommitResult:
        nothing = pivot_tui.client.CommitResult(committed=list[str](), failed=list[str]())
        return await self._answer("commit", {}, nothing)

    async def status(self) -> pivot_tui.client.EngineStatus:
        idle = pivot_tui.client.EngineStatus(state="idle", running=list[str](), pending=list[str]())
        return await self._answer("status", {}, idle)

    async def stages(self) -> pivot_tui.client.StagesResult:
        no_templates = pivot_tui.client.StagesResult(
            stages=list[str](), templates=dict[str, list[str]]()
        )
        return await self._answer("stages", {}, no_templates)

    async def stage_info(self, stage: str) -> pivot_tui.client.StageInfoResult:
        info = pivot_tui.client.StageInfoResult(name=stage, deps=[], outs=[])
        return await self._answer("stage_info", {"stage": stage}, info)

    async def explain(self, stage: str) -> StageExplanation:
        up_to_date = StageExplanation(
            stage_name=stage,
            will_run=False,
            is_forced=False,
            reason="",
            code_changes=[],
            param_changes=[],
            dep_changes=[],
            upstream_stale=list[str](),
        )
        return await self._answer("explain", {"stage": stage}, up_to_date)

    async def events_since(self, version: int) -> pivot_tui.client.EventBatch:
        no_events = pivot_tui.client.EventBatch(version=version, events=[])
        return await self._answer("events_since", {"version": version}, no_events)

    async def set_on_error(self, mode: Literal["fail", "keep_going"]) -> bool:
        return await self._answer("set_on_error", {"mode": mode}, True)

    async def diff_output(
        self,
        path: str,
        old_hash: str | None,
        new_hash: str | None,
        *,
        max_rows: int = 50,
    ) -> dict[str, object]:
        params: dict[str, object] = {
            "path": path,
            "old_hash": old_hash,
            "new_hash": new_hash,
            "max_rows": max_rows,
        }
        return await self._answer("diff_output", params, dict[str, object]())


def _helper_rescue(
    server: FakeRpcServer,
    clients: list[pivot_tui.client.PivotClient],
    failures: list[str],
) -> None:
    failures.append("watchdog made the test's sockets ready after 8 s")
    for conn in tuple(server._connections):
        unix_socket.end_waits(conn)
    for client in clients:
        conn = getattr(client, "_conn", None)
        if isinstance(conn, anyio.abc.SocketStream):
            unix_socket.end_waits(conn)
    if server._wake is not None:
        server._wake.set()


@contextlib.contextmanager
def socket_watchdog(
    server: FakeRpcServer, clients: list[pivot_tui.client.PivotClient] | None = None
) -> Iterator[None]:
    """Rescue shielded socket waits outside their cancel scopes, then fail the test."""
    failures = list[str]()
    handle = asyncio.get_running_loop().call_later(
        8, _helper_rescue, server, clients if clients is not None else [], failures
    )
    try:
        yield
    finally:
        handle.cancel()
        assert not failures, failures


def status_update(
    stage: str, status: StageStatus, *, index: int = 1, total: int = 1
) -> run_tui.TuiUpdate:
    """Build the status message shared by the app's real-RPC and action tests."""
    return run_tui.TuiUpdate(
        TuiStatusMessage(
            type=TuiMessageType.STATUS,
            stage=stage,
            index=index,
            total=total,
            status=status,
            reason="",
            elapsed=None,
            run_id="run-1",
        )
    )


def prompting(app: run_tui.PivotApp) -> bool:
    return isinstance(app.screen, confirm_dialog.ConfirmKillWorkersScreen)


async def wait_until(pilot: Pilot[None], done: Callable[[], bool], what: str) -> None:
    deadline = time.monotonic() + 10
    while not done():
        assert time.monotonic() < deadline, f"Timed out after 10 s waiting for {what}"
        await pilot.pause(0.05)
