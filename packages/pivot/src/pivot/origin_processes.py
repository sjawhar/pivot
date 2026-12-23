"""The processes the interpreter that confirms where a worker imports a module
(`import_origin.report_worker_origins`) imports each package apart in: a forked copy of it or a
new interpreter, each in a process group of its own, waited for until its deadline, with its
asks for an object's bytes passed on to Pivot (`restored_records.Relay`).

A leaf: it imports nothing from pivot and only modules a loky worker has loaded before its
`sys.path` is set, so `loaded_source` can load it by its file in that interpreter, as it loads
`import_origin`, without changing what that interpreter's startup left.
"""

from __future__ import annotations

import ast
import contextlib
import os
import select
import signal
import sys
import time
from typing import TYPE_CHECKING, NamedTuple, NoReturn, cast

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import FrameType
    from typing import Any

    from pivot import import_origin, restored_records

    type _Handler = Callable[[int, FrameType | None], Any] | int | signal.Handlers | None

# The most a read of a pipe takes at once: what a pipe holds by default.
_CHUNK = 65536
# How often a package's import process is checked for its end where its report pipe stays open
# (a process that import forked holds it).
_EXIT_POLL_S = 0.05


class Deadline(NamedTuple):
    """When a package's import is ended (`time.monotonic`), and the time that leaves it."""

    until: float
    allowed: float


def threads() -> int | None:
    """The threads this process runs, as the kernel lists them, as CPython's own warning on a
    fork counts them; None where it lists none this process can read."""
    try:
        return len(os.listdir("/proc/self/task"))
    except OSError:
        return None


def readable_by(until: float) -> Callable[[int], bool]:
    """A wait for a descriptor to be readable until `until` (`time.monotonic`), which says
    whether it is: this interpreter's own asks for an object's bytes wait for Pivot's answer no
    later than its report is due (`restored_records.RecordsBackend.bound_asks`)."""

    def readable(fd: int) -> bool:
        poller = select.poll()
        poller.register(fd, select.POLLIN)
        return bool(poller.poll(max(0.0, until - time.monotonic()) * 1000))

    return readable


def forked[**P](
    deadline: Deadline,
    backend: restored_records.RecordsBackend,
    relay: restored_records.Relay | None,
    work: Callable[P, str],
    *args: P.args,
    **kwargs: P.kwargs,
) -> tuple[import_origin.Report | None, str]:
    """The report whose text `work(*args, **kwargs)` gives in a forked copy of this process, in
    its own process group, so nothing it imports or changes reaches this one (`_awaited`); it
    asks for an object's bytes through `relay` where that is not None, on pipes of its own. None,
    with why, where the copy could not start or gave no report by `deadline` (`_Awaited`). The
    copy ends with `os._exit`: neither this process's exit handlers nor the frames of its caller
    run there, and a thread its work left ends with it. Called in this process's main thread
    (`_InterruptHeld`) while no other runs."""
    _flush()
    with contextlib.ExitStack() as held:
        try:
            pipes = None if relay is None else held.enter_context(_AskPipes(backend, relay))
            fds = held.enter_context(_Open())
            [(read, write)] = fds.pipes(1)
            with _InterruptHeld() as interrupt:
                pid = os.fork()
                if pid == 0:
                    _copy(interrupt, read, write, pipes, lambda: work(*args, **kwargs))
                # Also made in the copy; made here too, so the group stands before it is killed.
                with contextlib.suppress(OSError):
                    os.setpgid(pid, pid)
                group = held.enter_context(_Group(pid))
        except OSError as exc:
            return None, f"Pivot could not fork this interpreter ({type(exc).__name__}: {exc})"
        fds.close(write)
        awaited = _awaited(pid, read, deadline, fds, pipes=pipes)
    return awaited.report(group.status, "forked copy")


def _copy(
    interrupt: _InterruptHeld,
    read: int,
    write: int,
    pipes: _AskPipes | None,
    work: Callable[[], str],
) -> NoReturn:
    """In a forked copy: write the report `work` gives to the pipe `write`, then end."""
    code = 1
    try:
        interrupt.restore()
        os.setpgid(0, 0)
        os.close(read)
        if pipes is not None:
            pipes.in_copy()
        with os.fdopen(write, "w", encoding="utf-8") as given:
            given.write(work())
        code = 0
    except BaseException as error:  # noqa: BLE001 - the copy ends here whatever ended its work
        sys.excepthook(type(error), error, error.__traceback__)
    finally:
        try:
            _flush()
        finally:
            os._exit(code)


def spawned(
    deadline: Deadline,
    backend: restored_records.RecordsBackend,
    relay: restored_records.Relay | None,
    report_fd: int,
    environ: dict[str, str],
    given: Callable[[tuple[int, int] | None], bytes],
) -> tuple[import_origin.Report | None, str]:
    """The report a new interpreter writes, started as this one was (`sys.orig_argv`) in the
    environment `environ` and in its own process group, its descriptor `report_fd` a pipe of
    this one, its standard output discarded and its errors written where this one's go
    (`_awaited`). On its standard input it is given what `given` gives for the descriptors it
    asks for an object's bytes on through `relay` (None where that is None). None, with why,
    where it could not start or gave no report by `deadline` (`_Awaited`). Called in this
    process's main thread (`_InterruptHeld`)."""
    command = [*sys.orig_argv[: len(sys.orig_argv) - len(sys.argv) + 1], *sys.argv[1:]]
    with contextlib.ExitStack() as held:
        try:
            pipes = None if relay is None else held.enter_context(_AskPipes(backend, relay))
            fds = held.enter_context(_Open())
            (reports, report), (inputs, writes) = fds.pipes(2)
            ask = None if pipes is None else pipes.child
            for fd in ask or ():
                os.set_inheritable(fd, True)
            with _InterruptHeld():
                pid = os.posix_spawn(
                    sys.executable,
                    command,
                    environ,
                    file_actions=[
                        (os.POSIX_SPAWN_DUP2, inputs, 0),
                        (os.POSIX_SPAWN_OPEN, 1, os.devnull, os.O_WRONLY, 0),
                        (os.POSIX_SPAWN_DUP2, report, report_fd),
                    ],
                    setpgroup=0,
                )
                group = held.enter_context(_Group(pid))
        except (OSError, ValueError) as exc:
            return None, f"Pivot could not start a new interpreter ({type(exc).__name__}: {exc})"
        fds.close(inputs)
        fds.close(report)
        awaited = _awaited(pid, reports, deadline, fds, (writes, given(ask)), pipes)
    return awaited.report(group.status, "new interpreter")


def _pipes(count: int) -> list[tuple[int, int]]:
    """`count` new pipes, each a read end and a write end; none left open where one fails."""
    made = list[tuple[int, int]]()
    try:
        for _ in range(count):
            made.append(os.pipe())
    except BaseException:
        for pair in made:
            os.close(pair[0])
            os.close(pair[1])
        raise
    return made


class _Open:
    """The descriptors made for one process, owned by a block: each closed once, as its use
    ends (`close`), else as the block ends."""

    def __init__(self) -> None:
        self._fds: list[int] = []

    def __enter__(self) -> _Open:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close_all()

    def pipes(self, count: int) -> list[tuple[int, int]]:
        made = _pipes(count)
        self._fds.extend(fd for pair in made for fd in pair)
        return made

    def close(self, fd: int) -> None:
        self._fds.remove(fd)
        os.close(fd)

    def close_all(self) -> None:
        for fd in list(self._fds):
            self.close(fd)


def _write_some(fd: int, data: bytearray) -> bool:
    """Write to the non-blocking pipe `fd` what it takes of `data`, which drops it; False, with
    the rest of `data` dropped, where the pipe's reader is gone: the process ended, or stopped
    reading, and what it reported tells."""
    try:
        del data[: os.write(fd, data)]
    except BlockingIOError:
        pass
    except BrokenPipeError:
        data.clear()
        return False
    return True


class _AskPipes:
    """The pipes a process this interpreter starts asks it for an object's bytes on, owned by a
    block: each ask is passed on to Pivot through `relay` (`restored_records.Relay`), and each
    answer written to the process as the relay reads it, while the process waits (`_awaited`);
    once the block ends, the process is given no more answers."""

    def __init__(
        self, backend: restored_records.RecordsBackend, relay: restored_records.Relay
    ) -> None:
        self.backend: restored_records.RecordsBackend = backend
        self.relay: restored_records.Relay = relay
        self._fds: _Open = _Open()
        (asks, asks_child), (answers_child, answers) = self._fds.pipes(2)
        self._asks: int = asks
        self._answers: int = answers
        self.child: tuple[int, int] = (asks_child, answers_child)
        self._poller: select.poll = select.poll()
        self._lines: bytearray = bytearray()
        # The process's answers, as the relay reads them, still to write to it.
        self._into: bytearray = bytearray()
        self._reading: bool = False
        self._writing: bool = False

    def __enter__(self) -> _AskPipes:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.relay.leave(self._into)
        self._fds.close_all()

    def in_copy(self) -> None:
        """In a forked copy: ask through the copy's ends from now on."""
        os.close(self._asks)
        os.close(self._answers)
        self.backend.ask_through(self.child)

    def started(self, poller: select.poll) -> None:
        """Once the process started: its ends closed here, and the asks it makes polled by
        `poller`."""
        for fd in self.child:
            self._fds.close(fd)
        os.set_blocking(self._answers, False)
        self._poller = poller
        poller.register(self._asks, select.POLLIN)

    def step(self) -> None:
        """Before each poll: the relay's pipe polled while an answer is read, and the process's
        answers pipe while bytes wait for it."""
        if self.relay.busy != self._reading:
            self._reading = self.relay.busy
            self._watch(self.relay.answers, select.POLLIN, watched=self._reading)
        if bool(self._into) != self._writing:
            self._writing = bool(self._into)
            self._watch(self._answers, select.POLLOUT, watched=self._writing)

    def take(self, fd: int) -> None:
        """Handle `fd`, which poll found ready, where it is one of these pipes."""
        if fd == self._asks:
            chunk = os.read(fd, _CHUNK)
            if not chunk:
                self._poller.unregister(fd)
            self._lines += chunk
            while (end := self._lines.find(b"\n")) >= 0:
                self.relay.ask(bytes(self._lines[:end]), self._into)
                del self._lines[: end + 1]
        elif fd == self.relay.answers:
            self.relay.read()
        elif fd == self._answers and not _write_some(fd, self._into):
            self.relay.leave(self._into)

    def _watch(self, fd: int, event: int, *, watched: bool) -> None:
        if watched:
            self._poller.register(fd, event)
        else:
            self._poller.unregister(fd)


class _InterruptHeld:
    """An interrupt (`SIGINT`) held back while the block runs, then raised as it came: Python
    raises a signal's exception between any two bytecodes, so one that comes as a call that
    starts a process returns would leave that process before its pid is bound and owned
    (`_Group`). Entered in this process's main thread, which alone may set a signal's handler."""

    def __init__(self) -> None:
        self._came: bool = False
        self._held: _Handler = None

    def __enter__(self) -> _InterruptHeld:
        self._held = signal.signal(signal.SIGINT, self._hold)
        return self

    def __exit__(self, *_exc: object) -> None:
        self.restore()
        if self._came:
            signal.raise_signal(signal.SIGINT)

    def restore(self) -> None:
        """Take an interrupt as before the block, in a forked copy too; where the handler before
        it was not set from Python (`signal.signal` gave None), none can be set back."""
        if self._held is not None:
            signal.signal(signal.SIGINT, self._held)

    def _hold(self, _signum: int, _frame: object) -> None:
        self._came = True


class _Group:
    """The process group the process `pid` this interpreter started leads, owned by a block:
    once the block ends, the group is killed, so no process its import started in that group
    outlives the wait for its report (one it put in a session or group of its own does), and the
    process is waited for (`status`). The start functions enter it as the process starts, its
    group made, with interrupts held back until then (`_InterruptHeld`), so whatever ends the
    block, an interrupt included, the group is killed."""

    def __init__(self, pid: int) -> None:
        self.pid: int = pid
        self.status: int = 0

    def __enter__(self) -> _Group:
        return self

    def __exit__(self, *_exc: object) -> None:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(self.pid, signal.SIGKILL)
        self.status = os.waitpid(self.pid, 0)[1]


def _flush() -> None:
    """Write out the buffers of this process's standard streams, so a fork copies none; a stream
    that cannot be flushed (one startup code closed) is left as it is."""
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(Exception):
            stream.flush()


class _Awaited(NamedTuple):
    """What the wait for a process's report took (`_awaited`): the text the process wrote,
    whether the process ended, and the time its import was left (`Deadline`)."""

    text: bytes
    ended: bool
    allowed: float

    def report(self, status: int, kind: str) -> tuple[import_origin.Report | None, str]:
        """The `repr` of a report's dict read; None, with why, where no whole report came.
        `status` is the process's wait status, `kind` names it."""
        try:
            answer: object = ast.literal_eval(self.text.decode())
        except (ValueError, SyntaxError, UnicodeDecodeError, MemoryError, RecursionError):
            answer = None
        if isinstance(answer, dict):
            # What a process of this interpreter's own wrote (`import_origin._Facts.report`).
            return cast("import_origin.Report", cast("object", answer)), ""
        if not self.ended:
            return None, f"Pivot ended this package's import, unfinished after {self.allowed:.1f} s"
        code = os.waitstatus_to_exitcode(status)
        ending = f"exit {code}" if code >= 0 else f"signal {-code}"
        return None, f"the {kind} that imported this package ended with no report ({ending})"


def _awaited(
    pid: int,
    report: int,
    deadline: Deadline,
    fds: _Open,
    given: tuple[int, bytes] | None = None,
    pipes: _AskPipes | None = None,
) -> _Awaited:
    """What the process `pid` writes to the pipe `report`, given the bytes of `given` on its
    pipe as it reads them, which is closed (`fds`) once they are written, and its asks for an
    object's bytes answered through `pipes`: whole once the pipe ends or the process ended (a
    process it forked can hold the pipe open), else what came by `deadline`. Pivot's answers are
    read as they come, so no answer holds the wait past it; one still coming when it ends is
    ended (`restored_records.Relay.leave`), and the rest of it is read and dropped while a later
    package's process waits, or, after the last package, by Pivot once this interpreter ended
    (`object_answers.asked`)."""
    chunks = list[bytes]()
    left = bytearray()
    ended = False
    poller = select.poll()
    poller.register(report, select.POLLIN)
    if given is not None:
        left += given[1]
        os.set_blocking(given[0], False)
        poller.register(given[0], select.POLLOUT)
    if pipes is not None:
        pipes.started(poller)
    while not ended and (wait := deadline.until - time.monotonic()) > 0:
        if pipes is not None:
            pipes.step()
        for fd, _event in poller.poll(min(wait, _EXIT_POLL_S) * 1000):
            if fd == report:
                chunk = os.read(report, _CHUNK)
                chunks.append(chunk)
                ended = not chunk
            elif given is not None and fd == given[0]:
                _write_some(fd, left)
                if not left:
                    poller.unregister(fd)
                    fds.close(fd)
                    given = None
            elif pipes is not None:
                pipes.take(fd)
        if not ended and os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT):
            ended = True
            chunks.extend(_drained(report))
    return _Awaited(b"".join(chunks), ended, deadline.allowed)


def _drained(fd: int) -> list[bytes]:
    """What the pipe `fd` holds now, read without waiting for more."""
    os.set_blocking(fd, False)
    chunks = list[bytes]()
    with contextlib.suppress(BlockingIOError):
        while chunk := os.read(fd, _CHUNK):
            chunks.append(chunk)
    return chunks
