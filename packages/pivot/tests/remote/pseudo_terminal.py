"""The process's terminal in a test: a pseudo-terminal pair that each open of `/dev/tty` reaches
(`Terminal`, fixture `terminal`), with a user at its other side, held for one row
(`for_a_row`), or no terminal at all (`without_terminal`), and a bound on each wait for a prompt's
answer (`answers_bounded`). Echo is read from the terminal itself, never from the program that
prompts.

The tests in `tests/remote/` get the fixture from that directory's `conftest.py`, where every
row has no terminal but the one it makes; a module elsewhere names it at module level:
`terminal = pseudo_terminal.terminal`.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import errno
import io
import math
import os
import select
import signal
import sys
import termios
import threading
import time
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

# How long a wait for what shows on the terminal gets by default, far past the tenth of a
# second each takes
BOUND_S = 5.0
# How long a row may read at the terminal of the fixture before each read still there gets the
# end of input, far past the seconds any row takes
ROW_BOUND_S = 30.0
# How long a row lets a thread wait for an answer (`answers_bounded`), past every wait of the
# user at the terminal
ANSWER_BOUND_S = 2 * BOUND_S
# How many reads at once the end of input ends (`Terminal.end_input`), past the most any row has
_READS_ENDED = 4


def answers_bounded(monkeypatch: pytest.MonkeyPatch) -> float:
    """Bound each wait for a future's result that names no timeout, a request's wait for the
    answer of its prompt among them (`prompts.Asker.ask`), to `ANSWER_BOUND_S`, and return when
    the bound starts: a row whose route leaves an answer unsettled fails within seconds, its
    wait ended with `TimeoutError`, instead of waiting for that answer for ever and keeping the
    process from exiting."""
    result = concurrent.futures.Future.result

    def bounded(self: concurrent.futures.Future[object], timeout: float | None = None) -> object:
        return result(self, ANSWER_BOUND_S if timeout is None else timeout)

    monkeypatch.setattr(concurrent.futures.Future, "result", bounded)
    return time.monotonic()


class Terminal:
    """A pseudo-terminal pair (`os.openpty`) that stands for the process's terminal: `tty` is the
    side a program opens as `/dev/tty` (`at_dev_tty`, each open recorded in `opened_on` by the
    thread that made it), `user` the side a user reads what shows (`until`, `taken`, `screen`)
    and types at (`type`, `user_at`). A user who presses Ctrl-C sends SIGINT to the thread that
    made the terminal, the main thread where a fixture makes it, as the terminal's SIGINT reaches
    a process whose main thread waits."""

    def __init__(self) -> None:
        user, tty = os.openpty()
        self.user: int = user
        self.tty: int = tty
        self.screen: bytes = b""
        self.opened_on: list[str] = []
        self._at_ctrl_c: list[str] = []
        self._main: int = threading.get_ident()
        self._users: list[threading.Thread] = []
        self._closing: threading.Event = threading.Event()

    def at_dev_tty(self, opened: Callable[..., int]) -> Callable[..., int]:
        """`os.open`, `opened`, but for `/dev/tty`, which opens this terminal's side by its path,
        as a real open does: each open has a description of its own, so one reader's blocking
        mode is not another's."""

        def at_the_terminal(
            path: str | bytes | os.PathLike[str], flags: int, *args: Any, **kwargs: Any
        ) -> int:
            if path == "/dev/tty":
                self.opened_on.append(threading.current_thread().name)
                return opened(os.ttyname(self.tty), flags, *args, **kwargs)
            return opened(path, flags, *args, **kwargs)

        return at_the_terminal

    def echo(self) -> str:
        """`"echo on"` where the terminal echoes what is typed at it now, else `"echo off"`."""
        return "echo on" if termios.tcgetattr(self.tty)[3] & termios.ECHO else "echo off"

    def until(self, shown: bytes, within: float = BOUND_S, after: int = 0) -> bool:
        """Whether the terminal shows `shown` within `within` seconds, past the first `after`
        bytes of all it showed (`screen`); `False` once the terminal closes."""
        deadline = time.monotonic() + within
        while shown not in self.screen[after:]:
            if self._closing.is_set() or time.monotonic() >= deadline:
                return False
            ready, _, _ = select.select([self.user], [], [], 0.05)
            if ready:
                self.screen += os.read(self.user, 1024)
        return True

    def taken(self, shown: bytes) -> bytes:
        """All the terminal showed once it shows `shown` (or `BOUND_S` passed), then a screen
        cleared for what shows next."""
        self.until(shown)
        screen, self.screen = self.screen, b""
        return screen

    def type(self, typed: bytes) -> None:
        os.write(self.user, typed)

    def user_at(self, prompt: str, presses: int) -> None:
        """A user at the terminal, on a thread of their own, from once `prompt` shows there.
        With no `presses` they type a code at once. Else they press Ctrl-C `presses` times,
        0.3 s apart, each while the prompt still reads (echo off); then they wait up to 3 s for
        echo to come back, and type a code where it has not, so a row that fails does not hang
        (`at_ctrl_c`). Called before the prompt shows, it first waits (up to 10 s) for the user
        before them to be done: a prompt that followed at once would turn echo off again before
        that user saw it come back, and a code meant for one prompt must never end another that
        still reads."""
        if self._users:
            self._users[-1].join(10)
        user = threading.Thread(
            target=self._answer, args=(prompt, presses, len(self.screen)), daemon=True
        )
        self._users.append(user)
        user.start()

    def at_ctrl_c(self) -> list[str]:
        """Once each user is done (each gets 5 s): the echo at each Ctrl-C they pressed, then
        the echo within 3 s of the last."""
        for user in self._users:
            user.join(5)
        return self._at_ctrl_c

    def _answer(self, prompt: str, presses: int, after: int) -> None:
        if not self.until(prompt.encode(), within=math.inf, after=after):
            return
        for press in range(presses):
            self._at_ctrl_c.append(self.echo())
            if self._at_ctrl_c[-1] == "echo on":
                return
            signal.pthread_kill(self._main, signal.SIGINT)
            if press < presses - 1:
                time.sleep(0.3)
        if presses:
            deadline = time.monotonic() + 3
            while self.echo() == "echo off" and time.monotonic() < deadline:
                time.sleep(0.02)
            self._at_ctrl_c.append(self.echo())
            if self._at_ctrl_c[-1] == "echo on":
                return
        if not self._closing.is_set():
            os.write(self.user, b"123456\n")

    def end_input(self) -> None:
        """End each read still waiting at the terminal, which holds its echo off, with the end of
        input (Ctrl-D), as a hangup of the pair would on Linux, though not on gVisor, where a read
        of the closed pair waits for ever: a read nothing answers, `getpass`'s on the daemon
        thread of the loop of S3 requests included, ends rather than hanging every later
        request. On gVisor a Ctrl-D ends a read only once what the terminal showed was read
        (`screen`), and only before another Ctrl-D comes, so each waits up to 1 s for echo."""
        with contextlib.suppress(OSError):
            for _ in range(_READS_ENDED):
                if self.echo() == "echo on":
                    return
                while select.select([self.user], [], [], 0)[0]:
                    self.screen += os.read(self.user, 1024)
                os.write(self.user, b"\x04")
                ended = time.monotonic() + 1
                while self.echo() == "echo off" and time.monotonic() < ended:
                    time.sleep(0.02)

    def close(self) -> None:
        """Stop each user waiting for a prompt, end each read still waiting (`end_input`), and
        close the pair."""
        self._closing.set()
        for user in self._users:
            user.join(5)
        self.end_input()
        os.close(self.user)
        os.close(self.tty)


@contextlib.contextmanager
def for_a_row(made: Terminal) -> Iterator[Terminal]:
    """`made` for one row, closed as the row ends (`Terminal.close`): a read still waiting there
    past `ROW_BOUND_S` gets the end of input (`Terminal.end_input`), so a prompt that nothing
    answers fails the row with that cause rather than hanging it."""
    bound = threading.Timer(ROW_BOUND_S, made.end_input)
    bound.daemon = True
    bound.start()
    try:
        yield made
    finally:
        bound.cancel()
        bound.join()
        made.close()


@contextlib.contextmanager
def as_dev_tty(monkeypatch: pytest.MonkeyPatch) -> Iterator[Terminal]:
    """A `Terminal` that is this process's `/dev/tty` for one row (`for_a_row`)."""
    made = Terminal()
    monkeypatch.setattr(os, "open", made.at_dev_tty(os.open))
    with for_a_row(made):
        yield made


@pytest.fixture
def terminal(monkeypatch: pytest.MonkeyPatch) -> Iterator[Terminal]:
    """A `Terminal` that is this process's `/dev/tty` for the test (`as_dev_tty`)."""
    with as_dev_tty(monkeypatch) as made:
        yield made


def without_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    """No controlling terminal (`/dev/tty` cannot be opened) and stdin at the end of its input,
    with no descriptor, so `getpass` falls back to stdin and reads no code."""
    opened = os.open

    def without_tty(
        path: str | bytes | os.PathLike[str], flags: int, *args: Any, **kwargs: Any
    ) -> int:
        if path == "/dev/tty":
            raise OSError(errno.ENXIO, "No controlling terminal")
        return opened(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", without_tty)
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
