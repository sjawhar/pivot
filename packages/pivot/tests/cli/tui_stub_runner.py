"""Run the `pivot` command line with a stub app in place of ``pivot_tui.run.PivotApp``, so a test
can drive `pivot run --tui` and `pivot repro --tui` in a subprocess, with real workers, and read
the command's exit status, its output and what the stand-in TUI saw.

Usage: <venv>/bin/python tui_stub_runner.py <config.json> <pivot arguments...>

The test writes the config with ``write_config``: a ``Stub`` (what the stub app does), the
directory of the project's markers, and the path of the report. The runner then calls
``pivot.cli.main()`` with the pivot arguments, as an application that embeds pivot's command
line does, and exits as that call exits.

When its ``run()`` is called the stub app:

1. waits until the marker ``Stub.wait_for`` exists, when one is named; when the engine thread
   posts ``TuiShutdown`` first, it raises ``RuntimeError`` naming the engine's error;
2. sends ``Stub.request`` over a real ``RpcPivotClient`` connected to the command's socket, as
   the TUI's client is: ``cancel``, or ``cancel`` on a connection it has closed first, which
   fails, so no cancel reaches the engine; with ``none`` it sends nothing and connects no
   client, so a run that ends at once cannot race its connection;
3. writes ``Stub.release`` into the marker ``RELEASE``, when given, which lets the project's
   stage end with that outcome;
4. waits until the engine thread posts ``TuiShutdown``, when ``Stub.wait_for_shutdown``;
5. sets ``exit_message``, ``quit_requested`` and ``return_code`` as the stub says, writes the
   report (``Report``), and returns, or raises ``Stub.raises``.

With ``Stub.hold_poller``, the first update the event poller posts holds the poller's thread
until the marker ``POLLER_RELEASE`` exists (it writes ``POLLER_HELD`` when it starts to hold),
and ``run()`` returns only once the hold has started. With ``Stub.engine_error``, the engine
raises a ``PivotError`` with that message each time it leaves its ``async with`` block, after
it has stopped its workers.

Pivot's workers start by spawning, which imports this script again as ``__mp_main__`` in each
worker: only ``main()``, under the ``__main__`` guard, acts.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import json
import os
import pathlib
import sys
import threading
import time
import typing
from typing import Literal, TypedDict
from unittest import mock

import anyio

import pivot_tui.rpc_client_impl
import pivot_tui.run
from pivot import cli, exceptions
from pivot.engine import engine

Request = Literal["cancel", "cancel-on-a-closed-connection", "none"]
Raised = Literal["KeyboardInterrupt", "RuntimeError"]

# The marker whose text lets the project's gated stage end with that outcome
RELEASE = "release"
# Written when the stub starts to hold the event poller's thread
POLLER_HELD = "poller.held"
# The marker that ends the hold of the event poller's thread
POLLER_RELEASE = "poller.release"

# Bounds each wait of the stub; a wait that reaches it raises TimeoutError
_WAIT_S = 120.0
_POLL_S = 0.05


@dataclasses.dataclass(frozen=True, kw_only=True)
class Stub:
    """What the stub app does; each field's step is in the module docstring."""

    wait_for: str | None = None
    request: Request = "none"
    release: str | None = None
    wait_for_shutdown: bool = False
    exit_message: str | None = None
    quit_requested: bool = False
    return_code: int = 0
    raises: Raised | None = None
    raise_message: str = ""
    hold_poller: bool = False
    engine_error: str | None = None

    def __post_init__(self) -> None:
        if self.request not in typing.get_args(Request):
            raise ValueError(f"No such request: {self.request!r}")
        if self.raises is not None and self.raises not in typing.get_args(Raised):
            raise ValueError(f"No such exception for the stub to raise: {self.raises!r}")


class RequestOutcome(TypedDict):
    """How the stub's request ended: ``accepted`` (the reply was ``"accepted"``), ``refused``
    (another reply) or ``failed`` (the call raised), and the reply or the error."""

    outcome: Literal["accepted", "refused", "failed"]
    detail: str


class Report(TypedDict):
    """What the stub app saw, written just before its ``run()`` returns or raises."""

    positional: int  # the number of positional arguments the command built the app with
    keywords: list[str]  # the names of the keyword arguments it built the app with
    request: RequestOutcome | None  # None when the stub sent no request
    shutdown_error: str | None  # the error of the TuiShutdown the stub waited for
    stdout_offset: int  # the size of the command's stdout and stderr when run() ended
    stderr_offset: int


def write_config(
    path: pathlib.Path, stub: Stub, *, markers: pathlib.Path, report: pathlib.Path
) -> None:
    """Write the runner's config for ``stub`` to ``path``."""
    path.write_text(
        json.dumps(
            {"markers": str(markers), "report": str(report), "stub": dataclasses.asdict(stub)}
        )
    )


def read_report(path: pathlib.Path) -> Report:
    """The report the stub app wrote at ``path``."""
    return typing.cast("Report", json.loads(path.read_text()))


def release(markers: pathlib.Path, outcome: str) -> None:
    """Let the gated stage end with ``outcome``: write the marker ``RELEASE`` whole, at once."""
    _write_whole(markers / RELEASE, outcome)


def release_poller(markers: pathlib.Path) -> None:
    """End the stub's hold of the event poller's thread."""
    _write_whole(markers / POLLER_RELEASE, "")


def _write_whole(path: pathlib.Path, text: str) -> None:
    staged = path.with_name(f"{path.name}.partial")
    staged.write_text(text)
    staged.replace(path)


def _wait_for(path: pathlib.Path) -> None:
    deadline = time.monotonic() + _WAIT_S
    while not path.exists():
        if time.monotonic() > deadline:
            raise TimeoutError(f"{path} did not appear within {_WAIT_S:g} s")
        time.sleep(_POLL_S)


class _StubApp:
    """Stands for ``pivot_tui.run.PivotApp`` in run and watch mode, as the module docstring
    says. It shows nothing and reads no terminal."""

    exit_message: str | None
    quit_requested: bool
    return_code: int | None
    _stub: Stub
    _markers: pathlib.Path
    _report: pathlib.Path
    _positional: int
    _keywords: list[str]
    _socket_path: pathlib.Path
    _shutdown: threading.Event
    _shutdown_error: str | None
    _poller_held: bool

    def __init__(
        self,
        stub: Stub,
        markers: pathlib.Path,
        report: pathlib.Path,
        *args: object,
        **options: object,
    ) -> None:
        self.exit_message = None
        self.quit_requested = False
        self.return_code = None
        self._stub = stub
        self._markers = markers
        self._report = report
        self._positional = len(args)
        self._keywords = sorted(options)
        socket_path = options.get("socket_path")
        if not isinstance(socket_path, pathlib.Path):
            raise TypeError(f"the command gave the TUI no socket path: {socket_path!r}")
        self._socket_path = socket_path
        self._shutdown = threading.Event()
        self._shutdown_error = None
        self._poller_held = False

    def post_message(self, message: object) -> bool:
        if isinstance(message, pivot_tui.run.TuiShutdown):
            self._shutdown_error = message.error
            self._shutdown.set()
        elif self._stub.hold_poller and not self._poller_held:
            # Only the event poller's thread posts updates
            self._poller_held = True
            (self._markers / POLLER_HELD).write_text("")
            _wait_for(self._markers / POLLER_RELEASE)
        return True

    def set_event_poller(self, poller: object) -> None:
        return None

    def run(self) -> None:
        stub = self._stub
        if stub.wait_for is not None:
            self._wait_for_marker(stub.wait_for)
        request = None if stub.request == "none" else anyio.run(self._send)
        if stub.release is not None:
            release(self._markers, stub.release)
        shutdown_error = None
        if stub.wait_for_shutdown:
            if not self._shutdown.wait(_WAIT_S):
                raise TimeoutError(f"the engine thread posted no TuiShutdown within {_WAIT_S:g} s")
            shutdown_error = self._shutdown_error
        if stub.hold_poller:
            _wait_for(self._markers / POLLER_HELD)
        self.exit_message = stub.exit_message
        self.quit_requested = stub.quit_requested
        self.return_code = stub.return_code
        sys.stdout.flush()
        sys.stderr.flush()
        report = Report(
            positional=self._positional,
            keywords=self._keywords,
            request=request,
            shutdown_error=shutdown_error,
            # The command's stdout and stderr, as the test opened them
            stdout_offset=os.fstat(1).st_size,
            stderr_offset=os.fstat(2).st_size,
        )
        _write_whole(self._report, json.dumps(report))
        if stub.raises == "KeyboardInterrupt":
            raise KeyboardInterrupt
        if stub.raises == "RuntimeError":
            raise RuntimeError(stub.raise_message)

    def _wait_for_marker(self, name: str) -> None:
        """Wait until the marker ``name`` exists; raise once the engine has ended without it."""
        path = self._markers / name
        deadline = time.monotonic() + _WAIT_S
        while not path.exists():
            if self._shutdown.is_set():
                raise RuntimeError(
                    f"the engine ended before {name} appeared, with error {self._shutdown_error}"
                )
            if time.monotonic() > deadline:
                raise TimeoutError(f"{path} did not appear within {_WAIT_S:g} s")
            time.sleep(_POLL_S)

    async def _send(self) -> RequestOutcome:
        client = pivot_tui.rpc_client_impl.RpcPivotClient()
        await client.connect(self._socket_path)
        try:
            if self._stub.request == "cancel-on-a-closed-connection":
                await client.disconnect()
            try:
                accepted = await client.cancel()
            except Exception as error:  # noqa: BLE001 - the report names whatever the call raised
                return RequestOutcome(outcome="failed", detail=f"{type(error).__name__}: {error}")
        finally:
            await client.disconnect()
        return RequestOutcome(outcome="accepted" if accepted else "refused", detail=str(accepted))


def _engine_failing_on_exit(message: str) -> contextlib.AbstractContextManager[object]:
    """Make each engine raise ``PivotError(message)`` once its ``async with`` block has run its
    own exit, which stops its workers."""
    leave = engine.Engine.__aexit__

    async def leave_then_fail(self: engine.Engine, *exc: object) -> None:
        await leave(self, *exc)
        raise exceptions.PivotError(message)

    return mock.patch.object(engine.Engine, "__aexit__", leave_then_fail)


def _read_config(path: pathlib.Path) -> tuple[Stub, pathlib.Path, pathlib.Path]:
    loaded: object = json.loads(path.read_text())
    if not isinstance(loaded, dict):
        raise ValueError(f"{path} holds no runner config: {loaded!r}")
    config = typing.cast("dict[str, typing.Any]", loaded)
    if set(config) != {"markers", "report", "stub"}:
        raise ValueError(f"{path} holds no runner config: {config!r}")
    # An unknown field is a TypeError, and a value no field takes a ValueError
    return Stub(**config["stub"]), pathlib.Path(config["markers"]), pathlib.Path(config["report"])


def main() -> None:
    config_path, *pivot_args = sys.argv[1:]
    stub, markers, report = _read_config(pathlib.Path(config_path))
    sys.argv = ["pivot", *pivot_args]
    with contextlib.ExitStack() as patches:
        patches.enter_context(
            mock.patch.object(
                pivot_tui.run, "PivotApp", functools.partial(_StubApp, stub, markers, report)
            )
        )
        if stub.engine_error is not None:
            patches.enter_context(_engine_failing_on_exit(stub.engine_error))
        cli.main()


if __name__ == "__main__":
    main()
