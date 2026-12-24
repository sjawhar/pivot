"""A run's settle prompts (`prompts.on_the_main_loop`): each MFA code a settle thread asks for is
read at the terminal off the run's loop, which goes on meanwhile, one prompt at a time in the
order asked, with the bytes `getpass` shows there; the end of input fails the answer as `getpass`
does; one Ctrl-C at the main thread ends the prompt with echo restored, stops the run and reaches
the program's own handler, and no later prompt of the run shows; with no terminal, `getpass`'s
own fallback reads the code, its warning lines as they are. A pseudo-terminal stands for
`/dev/tty` (`_Terminal`)."""

from __future__ import annotations

import asyncio
import errno
import getpass
import io
import os
import select
import signal
import sys
import termios
import threading
import time
from typing import TYPE_CHECKING, Any

import pytest

from pivot.remote import prompts

if TYPE_CHECKING:
    import types
    from collections.abc import Callable, Iterator

# The prompt botocore gives for an MFA device, and a second one for another device
_PROMPT = "Enter MFA code for arn:aws:iam::123456789012:mfa/pivot: "
_OTHER_PROMPT = "Enter MFA code for arn:aws:iam::123456789012:mfa/other: "

# How long a row waits for what it expects, far past the tenth of a second each takes
_BOUND_S = 5.0


class _Terminal:
    """A pseudo-terminal pair (`os.openpty`) that stands for the process's terminal: each open
    of `/dev/tty` gets a descriptor of its own of the terminal side (`at_dev_tty`), and a user
    at the other side reads what shows there (`until`, `screen`) and types (`type`). Its echo is
    read from the terminal itself (`echo`), never from the program that prompts."""

    def __init__(self) -> None:
        user, tty = os.openpty()
        self.user: int = user
        self.tty: int = tty
        self.screen: bytes = b""

    def at_dev_tty(self, opened: Callable[..., int]) -> Callable[..., int]:
        """`os.open`, `opened`, but for `/dev/tty`, which opens this terminal."""

        def at_the_terminal(
            path: str | bytes | os.PathLike[str], flags: int, *args: Any, **kwargs: Any
        ) -> int:
            if path == "/dev/tty":
                return os.dup(self.tty)
            return opened(path, flags, *args, **kwargs)

        return at_the_terminal

    def echo(self) -> str:
        """`"echo on"` where the terminal echoes what is typed at it now, else `"echo off"`."""
        return "echo on" if termios.tcgetattr(self.tty)[3] & termios.ECHO else "echo off"

    def until(self, shown: bytes, within: float = _BOUND_S) -> bool:
        """Whether the terminal shows `shown` within `within` seconds, of all it showed
        (`screen`)."""
        deadline = time.monotonic() + within
        while shown not in self.screen:
            left = deadline - time.monotonic()
            if left <= 0:
                return False
            ready, _, _ = select.select([self.user], [], [], left)
            if ready:
                self.screen += os.read(self.user, 1024)
        return True

    def taken(self, shown: bytes) -> bytes:
        """All the terminal showed once it shows `shown` (or `_BOUND_S` passed), then a screen
        cleared for what shows next."""
        self.until(shown)
        screen, self.screen = self.screen, b""
        return screen

    def type(self, typed: bytes) -> None:
        os.write(self.user, typed)

    def close(self) -> None:
        os.close(self.user)
        os.close(self.tty)


@pytest.fixture
def terminal(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Terminal]:
    """A `_Terminal` that is this process's `/dev/tty`."""
    made = _Terminal()
    monkeypatch.setattr(os, "open", made.at_dev_tty(os.open))
    try:
        yield made
    finally:
        made.close()


def _helper_user(terminal: _Terminal, shown: bytes, act: Callable[[], object]) -> threading.Thread:
    """A user at `terminal`, on a thread of their own, started: once `shown` shows there, `act`.
    Where it never shows, they act at `_BOUND_S`, so a row that fails does not hang."""

    def at_the_terminal() -> None:
        terminal.until(shown)
        act()

    user = threading.Thread(target=at_the_terminal, daemon=True)
    user.start()
    return user


async def _helper_ask(
    stop: threading.Event, prompt: str, after: threading.Event | None = None
) -> str | EOFError:
    """What a settle thread of a run on this loop gets for `prompt`, asked inside
    `prompts.on_the_main_loop(stop)` as a remote's asker asks it (`prompts.Asker`), once `after`
    is set where given: the code typed, or the error that ended the prompt."""

    def settle() -> str | EOFError:
        if after is not None:
            after.wait(_BOUND_S)
        show = prompts.where_shown()
        assert show is not None, "a settle thread of a run on the main loop has no prompt route"
        asker = prompts.Asker(show)
        try:
            return asker.ask(prompt)
        except EOFError as error:
            return error
        finally:
            asker.end()

    with prompts.on_the_main_loop(stop):
        return await asyncio.to_thread(settle)


def _helper_answers(outcomes: list[str | EOFError]) -> list[str]:
    """Each outcome of `_helper_ask`: the code, or the error's type."""
    return [outcome if isinstance(outcome, str) else type(outcome).__name__ for outcome in outcomes]


def test_a_code_typed_at_a_settle_prompt_is_its_answer_shown_as_getpass_shows_it(
    terminal: _Terminal,
) -> None:
    """A code typed at a settle's prompt is its answer, and the terminal echoes again after
    it. What shows on the terminal is what `getpass` shows there for the same prompt and code:
    the prompt, then the end of the line once the code is typed."""
    prompt = _PROMPT.encode()
    user = _helper_user(terminal, prompt, lambda: terminal.type(b"123456\n"))
    by_getpass = getpass.getpass(_PROMPT)
    user.join(_BOUND_S)
    getpass_screen = terminal.taken(prompt + b"\r\n")
    user = _helper_user(terminal, prompt, lambda: terminal.type(b"123456\n"))
    answer = asyncio.run(_helper_ask(threading.Event(), _PROMPT))
    user.join(_BOUND_S)

    assert (by_getpass, answer, terminal.echo()) == ("123456", "123456", "echo on")
    assert terminal.taken(prompt + b"\r\n") == getpass_screen == prompt + b"\r\n"


def test_the_end_of_input_at_a_settle_prompt_fails_its_answer_as_getpass_does(
    terminal: _Terminal,
) -> None:
    """The end of input (Ctrl-D) at a settle's prompt fails its answer with `getpass`'s own
    `EOFError`, not as a stop, and the terminal echoes again after it; the terminal shows the
    prompt alone, as `getpass` leaves it at the end of input."""
    prompt = _PROMPT.encode()
    user = _helper_user(terminal, prompt, lambda: terminal.type(b"\x04"))
    with pytest.raises(EOFError) as by_getpass:
        getpass.getpass(_PROMPT)
    user.join(_BOUND_S)
    getpass_screen = terminal.taken(prompt)
    user = _helper_user(terminal, prompt, lambda: terminal.type(b"\x04"))
    answer = asyncio.run(_helper_ask(threading.Event(), _PROMPT))
    user.join(_BOUND_S)

    assert (by_getpass.type, type(answer), terminal.echo()) == (EOFError, EOFError, "echo on")
    assert terminal.taken(prompt) == getpass_screen == prompt


def test_a_settle_prompt_reads_while_the_runs_loop_goes_on(terminal: _Terminal) -> None:
    """While a settle's prompt reads, the run's loop goes on running its tasks: the user types
    the code only once a task of the loop ran after the prompt showed, within `_BOUND_S`."""
    shown, ticked = threading.Event(), threading.Event()
    went_on = list[bool]()

    def answers() -> None:
        shown.set()
        went_on.append(ticked.wait(_BOUND_S))
        terminal.type(b"123456\n")

    user = _helper_user(terminal, _PROMPT.encode(), answers)

    async def run() -> str | EOFError:
        async def goes_on() -> None:
            while not shown.is_set():
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.01)
            ticked.set()

        going = asyncio.create_task(goes_on())
        try:
            return await _helper_ask(threading.Event(), _PROMPT)
        finally:
            going.cancel()

    answer = asyncio.run(run())
    user.join(_BOUND_S)

    assert went_on == [True], "the run's loop ran no task while the settle's prompt read"
    assert answer == "123456"


def test_two_settle_prompts_show_one_at_a_time_in_the_order_asked(terminal: _Terminal) -> None:
    """Two settles of a run ask at once, the second while the first's prompt reads: the second
    prompt shows only once the first's code was typed, and each code answers its own prompt."""
    first, second = _PROMPT.encode(), _OTHER_PROMPT.encode()
    first_shown = threading.Event()
    seen_early = list[bool]()

    def answers() -> None:
        first_shown.set()
        seen_early.append(terminal.until(second, within=0.5))
        terminal.type(b"111111\n")
        terminal.until(second)
        terminal.type(b"222222\n")

    user = _helper_user(terminal, first, answers)

    async def run() -> list[str | EOFError]:
        stop = threading.Event()
        return list(
            await asyncio.gather(
                _helper_ask(stop, _PROMPT), _helper_ask(stop, _OTHER_PROMPT, first_shown)
            )
        )

    answers_given = asyncio.run(run())
    user.join(2 * _BOUND_S)

    assert seen_early == [False], "the second prompt showed while the first one read"
    assert _helper_answers(answers_given) == ["111111", "222222"]
    assert terminal.taken(second + b"\r\n") == first + b"\r\n" + second + b"\r\n"


def test_a_ctrl_c_at_a_settle_prompt_restores_echo_stops_the_run_and_shows_no_later_prompt(
    terminal: _Terminal,
) -> None:
    """One Ctrl-C at the main thread while a settle's prompt reads, a second settle's prompt
    asked behind it: within `_BOUND_S` the prompt ends with the terminal echoing again, the
    run's stop is set, the program's own SIGINT handler takes the Ctrl-C once, as at no prompt,
    and is the handler again after the run. Both answers fail as stopped, and the second prompt
    never shows."""
    main = threading.get_ident()
    first_shown = threading.Event()
    taken = list[int]()
    at_ctrl_c = list[str]()
    took = list[float]()

    def program(signum: int, _frame: types.FrameType | None) -> None:
        taken.append(signum)

    def presses_ctrl_c() -> None:
        first_shown.set()
        time.sleep(0.3)
        at_ctrl_c.append(terminal.echo())
        pressed = time.monotonic()
        signal.pthread_kill(main, signal.SIGINT)
        while terminal.echo() == "echo off" and time.monotonic() - pressed < _BOUND_S:
            time.sleep(0.01)
        took.append(time.monotonic() - pressed)

    user = _helper_user(terminal, _PROMPT.encode(), presses_ctrl_c)
    stop = threading.Event()

    async def run() -> list[str | EOFError]:
        return list(
            await asyncio.gather(
                _helper_ask(stop, _PROMPT), _helper_ask(stop, _OTHER_PROMPT, first_shown)
            )
        )

    before = signal.signal(signal.SIGINT, program)
    try:
        answers = asyncio.run(run())
        after = signal.getsignal(signal.SIGINT)
    finally:
        signal.signal(signal.SIGINT, before)
    user.join(2 * _BOUND_S)

    assert at_ctrl_c == ["echo off"], "the prompt did not read with echo off at the Ctrl-C"
    assert took and took[0] < _BOUND_S, "the terminal did not echo again after the Ctrl-C"
    assert (terminal.echo(), stop.is_set(), taken, after) == (
        "echo on",
        True,
        [signal.SIGINT],
        program,
    )
    assert [type(answer) for answer in answers] == [prompts.StoppedError, prompts.StoppedError]
    assert terminal.taken(_OTHER_PROMPT.encode()) == _PROMPT.encode(), (
        "a prompt showed after the Ctrl-C that stopped the run"
    )


class _DeadlockedError(Exception):
    """The bound a SIGALRM puts on a wait of the main thread ran out."""


def _helper_deadlocked(_signum: int, _frame: types.FrameType | None) -> None:
    raise _DeadlockedError


def test_a_ctrl_c_while_the_main_thread_holds_the_runs_stop_lock_still_ends_the_prompt(
    terminal: _Terminal,
) -> None:
    """One Ctrl-C lands on the main thread while it holds the lock of the run's stop, as it does
    inside `stop.set()` or `stop.wait()` (a run sets its stop as it ends, on its loop). The
    SIGINT handler takes no lock there: it returns before a SIGALRM `_BOUND_S` later would end
    its wait, and the program's own handler takes the Ctrl-C once. Once the main thread lets
    the lock go, the prompt ends within `_BOUND_S` with the terminal echoing again, the run's
    stop set and the answer failed as stopped."""
    shown = threading.Event()
    user = _helper_user(terminal, _PROMPT.encode(), shown.set)
    stop = threading.Event()
    taken, landed, took = list[int](), list[str](), list[float]()

    def program(signum: int, _frame: types.FrameType | None) -> None:
        taken.append(signum)

    async def run() -> str | EOFError:
        asking = asyncio.create_task(_helper_ask(stop, _PROMPT))
        while not shown.is_set():
            await asyncio.sleep(0.01)
        alarm = signal.signal(signal.SIGALRM, _helper_deadlocked)
        signal.setitimer(signal.ITIMER_REAL, _BOUND_S)
        try:
            # The condition, over a plain lock, that `Event.set` and `Event.wait` take
            with vars(stop)["_cond"]:
                signal.raise_signal(signal.SIGINT)
            landed.append("handler returned")
        except _DeadlockedError:
            landed.append("handler waited for the lock until the bound")
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, alarm)
        pressed = time.monotonic()
        while terminal.echo() == "echo off" and time.monotonic() - pressed < _BOUND_S:
            await asyncio.sleep(0.01)
        took.append(time.monotonic() - pressed)
        if terminal.echo() == "echo off":
            terminal.type(b"123456\n")
        return await asking

    before = signal.signal(signal.SIGINT, program)
    try:
        answer = asyncio.run(run())
    finally:
        signal.signal(signal.SIGINT, before)
    user.join(_BOUND_S)

    assert landed == ["handler returned"], "the SIGINT handler took the lock the main thread held"
    assert took and took[0] < _BOUND_S, "the prompt went on reading after the Ctrl-C"
    assert (type(answer), stop.is_set(), taken, terminal.echo()) == (
        prompts.StoppedError,
        True,
        [signal.SIGINT],
        "echo on",
    )


def _helper_without_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    """No controlling terminal (`/dev/tty` cannot be opened) and stdin at the end of its input,
    so `getpass` falls back to stdin and reads no code."""
    opened = os.open

    def without_tty(
        path: str | bytes | os.PathLike[str], flags: int, *args: Any, **kwargs: Any
    ) -> int:
        if path == "/dev/tty":
            raise OSError(errno.ENXIO, "No controlling terminal")
        return opened(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", without_tty)
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))


def test_a_settle_prompt_with_no_terminal_reads_through_getpass_with_its_warning_lines(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """With no terminal and stdin at the end of its input, a settle's prompt is `getpass`'s own
    fallback: its warning that it cannot control echo, from where `getpass` warns, its line
    that the input may be echoed and the prompt on stderr, and its `EOFError` as the answer's
    failure, each as `getpass` gives them called here."""
    _helper_without_terminal(monkeypatch)
    with pytest.warns(getpass.GetPassWarning) as getpass_warned, pytest.raises(EOFError):
        getpass.getpass(_PROMPT)
    getpass_err = capsys.readouterr().err
    with pytest.warns(getpass.GetPassWarning) as settle_warned:
        answer = asyncio.run(_helper_ask(threading.Event(), _PROMPT))
    settle_err = capsys.readouterr().err

    assert type(answer) is EOFError
    assert settle_err == getpass_err == f"Warning: Password input may be echoed.\n{_PROMPT}"
    assert [(str(w.message), w.filename, w.lineno) for w in settle_warned] == [
        (str(w.message), w.filename, w.lineno) for w in getpass_warned
    ]
