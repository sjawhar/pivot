"""A run's settle prompts (`prompts.on_the_main_loop`): each code a settle thread asks for is read
at the terminal off the run's loop, which goes on meanwhile, one prompt at a time in the order
asked, with the bytes `getpass` shows there, at any descriptor number; the end of input fails the
answer as `getpass` does; one Ctrl-C at the main thread ends the prompt with echo restored, stops
the run and reaches the program's own handler, and no later prompt of the run shows; with no
`/dev/tty` the terminal on stdin is read as `getpass` reads it, whether or not it opens by its
name, and whether `poll` shows its input or cannot wait on it (`_PollOfNoTerminal`, as on
macOS): the end of input fails the answer as `getpass` does, a Ctrl-C or a stop ends the read
with echo restored, a line is edited as Linux's canonical read edits it, and stdin's description
stays blocking; with no terminal at all `getpass`'s own fallback reads the code, its warning
lines as they are; a descriptor the read cannot make, or a pipe of Ctrl-Cs the loop cannot
watch, fails its answer at once. An interrupt as `prompt_for` turns its answer running fails
that answer, and one that lands as `prompt_for` fails it leaves it to the end of the wait that
showed it (`run_while_waiting`), which fails it. Every wait for an answer is bounded
(`answers_bounded`). A pseudo-terminal stands for `/dev/tty` (`pseudo_terminal.Terminal`,
fixture `terminal`)."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import errno
import fcntl
import functools
import getpass
import locale
import os
import resource
import select
import signal
import stat
import sys
import termios
import threading
import time
from typing import TYPE_CHECKING, Any, override

import pytest

from pivot import reads
from pivot.remote import prompts, s3_loop, terminal
from tests.remote import pseudo_terminal

if TYPE_CHECKING:
    import types
    from collections.abc import Callable, Iterator

# The prompt botocore gives for an MFA device, and a second one for another device
_PROMPT = "Enter MFA code for arn:aws:iam::123456789012:mfa/pivot: "
_OTHER_PROMPT = "Enter MFA code for arn:aws:iam::123456789012:mfa/other: "

_BOUND_S = pseudo_terminal.BOUND_S


@pytest.fixture(autouse=True)
def answers_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each wait for an answer in this file, a settle thread's wait in `prompts.Asker.ask` among
    them, ends with `TimeoutError` past `pseudo_terminal.ANSWER_BOUND_S`
    (`pseudo_terminal.answers_bounded`)."""
    pseudo_terminal.answers_bounded(monkeypatch)


def _helper_user(
    terminal: pseudo_terminal.Terminal, shown: bytes, act: Callable[[], object]
) -> threading.Thread:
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
) -> str | EOFError | TimeoutError:
    """What a settle thread of a run on this loop gets for `prompt`, asked inside
    `prompts.on_the_main_loop(stop)` as a remote's asker asks it (`prompts.Asker`), once `after`
    is set where given: the code typed, the error that ended the prompt, or `TimeoutError` where
    no answer came within `pseudo_terminal.ANSWER_BOUND_S` (`answers_bounded`)."""

    def settle() -> str | EOFError | TimeoutError:
        if after is not None:
            after.wait(_BOUND_S)
        show = prompts.where_shown()
        assert show is not None, "a settle thread of a run on the main loop has no prompt route"
        asker = prompts.Asker(show)
        try:
            return asker.ask(prompt)
        except (EOFError, TimeoutError) as error:
            return error
        finally:
            asker.end()

    with prompts.on_the_main_loop(stop):
        return await asyncio.to_thread(settle)


def _helper_answers(outcomes: list[str | EOFError | TimeoutError]) -> list[str]:
    """Each outcome of `_helper_ask`: the code, or the error's type."""
    return [outcome if isinstance(outcome, str) else type(outcome).__name__ for outcome in outcomes]


def test_a_code_typed_at_a_settle_prompt_is_its_answer_shown_as_getpass_shows_it(
    terminal: pseudo_terminal.Terminal,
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
    terminal: pseudo_terminal.Terminal,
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


def _helper_output_held(terminal: pseudo_terminal.Terminal) -> None:
    """`terminal`'s output queue full, as where its user reads none of what it shows: its side
    the program writes takes no more until the user reads."""
    filler = os.open(os.ttyname(terminal.tty), os.O_WRONLY | os.O_NOCTTY | os.O_NONBLOCK)
    try:
        with contextlib.suppress(BlockingIOError):
            while True:
                os.write(filler, b"." * 1024)
    finally:
        os.close(filler)


def _helper_reads_late(terminal: pseudo_terminal.Terminal, prompt: bytes) -> None:
    """A user at `terminal` who reads what it shows only once a read there turned echo off (or
    `_BOUND_S` passed) and a wait of the reader passed (`_PAST_A_WAIT_S`), then types a code once
    `prompt` shows."""
    reading = time.monotonic() + _BOUND_S
    while terminal.echo() == "echo on" and time.monotonic() < reading:
        time.sleep(0.01)
    time.sleep(_PAST_A_WAIT_S)
    if terminal.until(prompt):
        terminal.type(b"123456\n")


def test_a_settle_prompt_at_a_terminal_that_takes_no_output_yet_shows_and_reads_the_code(
    terminal: pseudo_terminal.Terminal,
) -> None:
    """The terminal takes no output as a settle's prompt shows, its queue full while its user
    reads none of it (`_helper_output_held`), as after Ctrl-S: the prompt waits for the user,
    who reads what the terminal holds only once the reader turned echo off and a wait of it
    passed, then shows, and the code typed after it is the answer, echo on after, as `getpass`
    waits there. An error that ended the prompt is the answer compared."""
    prompt = _PROMPT.encode()
    _helper_output_held(terminal)
    user = threading.Thread(target=_helper_reads_late, args=(terminal, prompt), daemon=True)
    user.start()
    try:
        answer: object = asyncio.run(_helper_ask(threading.Event(), _PROMPT))
    except Exception as error:  # noqa: BLE001 - the error is the answer compared
        answer = type(error).__name__
    user.join(2 * _BOUND_S)

    assert (answer, terminal.echo()) == ("123456", "echo on"), (
        "a prompt at a terminal that took no output yet did not wait for it"
    )
    assert terminal.taken(prompt + b"\r\n").endswith(prompt + b"\r\n")


def _helper_holds_output_after_the_prompt(
    terminal: pseudo_terminal.Terminal, prompt: bytes
) -> None:
    """A user at `terminal` who, once `prompt` shows, lets its output queue fill
    (`_helper_output_held`), types a code, and reads what the terminal holds only once the
    reader turned echo back on (or `_BOUND_S` passed), its read done and the end of the prompt's
    line to write, until that end of line shows."""
    if not terminal.until(prompt):
        return
    shown = len(terminal.screen)
    _helper_output_held(terminal)
    terminal.type(b"123456\n")
    reading = time.monotonic() + _BOUND_S
    while terminal.echo() == "echo off" and time.monotonic() < reading:
        time.sleep(0.01)
    terminal.until(b"\r\n", after=shown)


def test_a_settle_prompt_at_a_terminal_that_takes_no_output_after_the_prompt_reads_the_code(
    terminal: pseudo_terminal.Terminal,
) -> None:
    """The terminal takes no output once a settle's prompt showed, its queue full while its user
    reads none of it (`_helper_holds_output_after_the_prompt`), as after Ctrl-S: the end of the
    prompt's line waits for the user, who reads what the terminal holds only once the code was read
    and echo is on again, and the code is the answer, echo on after, as `getpass` waits there. An
    error that ended the prompt is the answer compared."""
    prompt = _PROMPT.encode()
    user = threading.Thread(
        target=_helper_holds_output_after_the_prompt, args=(terminal, prompt), daemon=True
    )
    user.start()
    try:
        answer: object = asyncio.run(_helper_ask(threading.Event(), _PROMPT))
    except Exception as error:  # noqa: BLE001 - the error is the answer compared
        answer = type(error).__name__
    user.join(2 * _BOUND_S)

    assert (answer, terminal.echo()) == ("123456", "echo on"), (
        "the end of a prompt's line at a terminal that took no output did not wait for it"
    )


def test_a_settle_prompt_reads_while_the_runs_loop_goes_on(
    terminal: pseudo_terminal.Terminal,
) -> None:
    """While a settle's prompt reads, the run's loop goes on running its tasks: the user types
    the code only once a task of the loop ran after the prompt showed, within `_BOUND_S`."""
    shown, ticked = threading.Event(), threading.Event()
    went_on = list[bool]()

    def answers() -> None:
        shown.set()
        went_on.append(ticked.wait(_BOUND_S))
        terminal.type(b"123456\n")

    user = _helper_user(terminal, _PROMPT.encode(), answers)

    async def run() -> str | EOFError | TimeoutError:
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


def test_two_settle_prompts_show_one_at_a_time_in_the_order_asked(
    terminal: pseudo_terminal.Terminal,
) -> None:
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

    async def run() -> list[str | EOFError | TimeoutError]:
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
    terminal: pseudo_terminal.Terminal,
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

    async def run() -> list[str | EOFError | TimeoutError]:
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


class _SlowStop(threading.Event):
    """A run's stop whose setting takes 0.2 s, so what follows a set and what comes before it
    are told apart by a thread that looks in between."""

    @override
    def set(self) -> None:
        time.sleep(0.2)
        super().set()


def test_a_ctrl_c_at_a_settle_prompt_sets_the_runs_stop_before_its_answer_fails(
    terminal: pseudo_terminal.Terminal,
) -> None:
    """One Ctrl-C at the main thread while a settle's prompt reads, with a run's stop that takes
    time to set: the request that waits for the answer finds the stop set once the answer fails,
    as a row read must find it to report no miss (`run_cache.fetch_row`)."""
    main = threading.get_ident()
    user = _helper_user(
        terminal, _PROMPT.encode(), lambda: signal.pthread_kill(main, signal.SIGINT)
    )
    stop = _SlowStop()
    at_failure, taken = list[tuple[str, bool]](), list[int]()

    def program(signum: int, _frame: types.FrameType | None) -> None:
        taken.append(signum)

    def settle() -> None:
        show = prompts.where_shown()
        assert show is not None, "a settle thread of a run on the main loop has no prompt route"
        asker = prompts.Asker(show)
        try:
            asker.ask(_PROMPT)
        except (EOFError, TimeoutError) as error:
            at_failure.append((type(error).__name__, stop.is_set()))
        finally:
            asker.end()

    async def run() -> None:
        with prompts.on_the_main_loop(stop):
            await asyncio.to_thread(settle)

    before = signal.signal(signal.SIGINT, program)
    try:
        asyncio.run(run())
    finally:
        signal.signal(signal.SIGINT, before)
    user.join(_BOUND_S)

    assert (at_failure, taken) == ([("StoppedError", True)], [signal.SIGINT]), (
        "the answer failed before the run's stop was set"
    )


class _DeadlockedError(Exception):
    """The bound a SIGALRM puts on a wait of the main thread ran out."""


def _helper_deadlocked(_signum: int, _frame: types.FrameType | None) -> None:
    raise _DeadlockedError


def test_a_ctrl_c_while_the_main_thread_holds_the_runs_stop_lock_still_ends_the_prompt(
    terminal: pseudo_terminal.Terminal,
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

    async def run() -> str | EOFError | TimeoutError:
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


def test_a_settle_prompt_with_no_terminal_reads_through_getpass_with_its_warning_lines(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """With no terminal and stdin at the end of its input, a settle's prompt is `getpass`'s own
    fallback: its warning that it cannot control echo, from where `getpass` warns, its line
    that the input may be echoed and the prompt on stderr, and its `EOFError` as the answer's
    failure, each as `getpass` gives them called here."""
    pseudo_terminal.without_terminal(monkeypatch)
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


# The lowest descriptor `select.select` cannot wait on
_SELECT_LIMIT = 1024


def _helper_high(fd: int) -> int:
    """`fd` moved to a descriptor numbered `_SELECT_LIMIT` or above."""
    high = fcntl.fcntl(fd, fcntl.F_DUPFD, _SELECT_LIMIT)
    os.close(fd)
    return high


@pytest.fixture
def high_descriptors(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Each descriptor opened, piped or duplicated from now on numbered `_SELECT_LIMIT` or above,
    as in a process that holds every descriptor below it, under a soft limit of open descriptors
    raised to reach them and restored after."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    reach = 2 * _SELECT_LIMIT
    if soft != resource.RLIM_INFINITY and soft < reach:
        raised = reach if hard == resource.RLIM_INFINITY else min(reach, hard)
        resource.setrlimit(resource.RLIMIT_NOFILE, (raised, hard))
    opened, piped, duplicated = os.open, os.pipe, os.dup

    def high_open(
        path: str | bytes | os.PathLike[str], flags: int, *args: Any, **kwargs: Any
    ) -> int:
        return _helper_high(opened(path, flags, *args, **kwargs))

    def high_pipe() -> tuple[int, int]:
        read, write = piped()
        return _helper_high(read), _helper_high(write)

    def high_dup(fd: int) -> int:
        return _helper_high(duplicated(fd))

    monkeypatch.setattr(os, "open", high_open)
    monkeypatch.setattr(os, "pipe", high_pipe)
    monkeypatch.setattr(os, "dup", high_dup)
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


@pytest.mark.usefixtures("high_descriptors")
def test_a_settle_prompt_reads_its_code_at_descriptors_past_select_reach_as_getpass_does(
    terminal: pseudo_terminal.Terminal,
) -> None:
    """Every descriptor the reader of a settle's prompt waits on, the terminal's and its pipes',
    is numbered `_SELECT_LIMIT` or above (`high_descriptors`): a code typed is its answer, echo
    on after, as `getpass` reads it at a terminal descriptor of the same reach. The reader's
    error, where it cannot wait on such a descriptor, is the answer compared."""
    prompt = _PROMPT.encode()
    user = _helper_user(terminal, prompt, lambda: terminal.type(b"123456\n"))
    by_getpass = getpass.getpass(_PROMPT)
    user.join(_BOUND_S)
    terminal.taken(prompt + b"\r\n")
    user = _helper_user(terminal, prompt, lambda: terminal.type(b"123456\n"))
    try:
        answer: object = asyncio.run(_helper_ask(threading.Event(), _PROMPT))
    except Exception as error:  # noqa: BLE001 - the error is the answer compared
        answer = type(error).__name__, str(error)
    user.join(_BOUND_S)

    assert (by_getpass, answer, terminal.echo()) == ("123456", "123456", "echo on")


def _helper_open_descriptors() -> set[str]:
    """The descriptors this process holds open."""
    return set(os.listdir("/dev/fd"))


def test_a_runs_settles_that_ask_no_prompt_open_no_descriptor_for_prompts() -> None:
    """A run's settles under `prompts.on_the_main_loop` that ask no code, as in every run whose
    remote asks none, open no descriptor for prompts."""

    async def run() -> set[str]:
        before = _helper_open_descriptors()
        with prompts.on_the_main_loop(threading.Event()):
            return _helper_open_descriptors() - before

    assert asyncio.run(run()) == set()


@pytest.mark.parametrize(
    ("owner", "made_with", "on_the_main_thread", "refusal"),
    [
        pytest.param(os, "pipe", False, errno.EMFILE, id="reader-wake-pipe"),
        pytest.param(os, "pipe", True, errno.EMFILE, id="ctrl-c-pipe"),
        pytest.param(
            asyncio.SelectorEventLoop, "add_reader", True, errno.ENOSPC, id="ctrl-c-watch"
        ),
        pytest.param(os, "dup", True, errno.EMFILE, id="ctrl-c-pipe-dup"),
    ],
)
def test_a_settle_prompt_whose_descriptor_cannot_be_made_fails_its_answer_at_once(
    monkeypatch: pytest.MonkeyPatch,
    owner: object,
    made_with: str,
    on_the_main_thread: bool,
    refusal: int,
) -> None:
    """A descriptor the route of a settle's prompt makes for its read cannot be made, as at the
    process's limit (EMFILE from `os.pipe` on the reader's thread, for its wake, or on the
    loop's, for the pipe of Ctrl-Cs, or from `os.dup` on the loop's), or the loop cannot watch
    the pipe of Ctrl-Cs (ENOSPC from `add_reader`, as at epoll's limit of watches): the
    request's wait for the code ends within `_BOUND_S` with that error, not once a stop gives it
    up, the run's stop stays clear, and no descriptor is left open."""
    pseudo_terminal.without_terminal(monkeypatch)
    made = getattr(owner, made_with)

    def at_the_limit(*args: object) -> object:
        if (threading.current_thread() is threading.main_thread()) == on_the_main_thread:
            raise OSError(refusal, os.strerror(refusal))
        return made(*args)

    monkeypatch.setattr(owner, made_with, at_the_limit)
    stop = threading.Event()
    took, outcomes = list[float](), list[object]()

    async def run() -> None:
        with prompts.on_the_main_loop(stop):
            show = prompts.where_shown()
            assert show is not None, "a run's loop on the main thread has no prompt route"
            asker = prompts.Asker(show)
            asking = asyncio.ensure_future(asyncio.to_thread(asker.ask, _PROMPT))
            started = time.monotonic()
            await asyncio.wait({asking}, timeout=_BOUND_S)
            took.append(time.monotonic() - started)
            # As a stop gives the request up, so a row that fails does not hang
            asker.end()
            try:
                outcomes.append(await asking)
            except Exception as error:
                outcomes.append(error)

    before = _helper_open_descriptors()
    asyncio.run(run())
    left = _helper_open_descriptors() - before

    assert took and took[0] < _BOUND_S, "the request waited for the code until a stop gave it up"
    assert [(type(outcome), getattr(outcome, "errno", None)) for outcome in outcomes] == [
        (OSError, refusal)
    ]
    assert (stop.is_set(), left) == (False, set()), (
        "a descriptor of the prompt's read was left open"
    )


class _InterruptedAsItRuns(concurrent.futures.Future[str]):
    """An answer that an interrupt lands on as it turns running, as a signal raises between two
    lines."""

    @override
    def set_running_or_notify_cancel(self) -> bool:
        super().set_running_or_notify_cancel()
        raise KeyboardInterrupt


def test_an_interrupt_as_a_prompts_answer_turns_running_fails_that_answer_as_stopped() -> None:
    """An interrupt lands as `prompts.prompt_for` turns its answer running, before any prompt
    shows, on a loop a program runs itself, which nothing cancels: the interrupt goes on there,
    and the answer fails as stopped, so the request that waits for it ends rather than waiting
    for a code that no prompt asks."""
    answer = _InterruptedAsItRuns()

    with pytest.raises(KeyboardInterrupt):
        prompts.prompt_for(answer, _PROMPT)

    assert answer.done(), "the answer was left running with no prompt to settle it"
    assert type(answer.exception(timeout=0)) is prompts.StoppedError


class _InterruptedAsItFails(concurrent.futures.Future[str]):
    """An answer that a second interrupt lands on as the first one's failure starts to set it, as
    a signal raises between two lines; set by whatever sets it after."""

    def __init__(self) -> None:
        super().__init__()
        self._landed: bool = False

    @override
    def set_exception(self, exception: BaseException | None) -> None:
        if not self._landed:
            self._landed = True
            raise KeyboardInterrupt
        super().set_exception(exception)


def test_an_interrupt_as_a_prompts_failure_sets_its_answer_leaves_no_request_waiting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A thread waits for work it handed to a thread of its own (`prompts.run_while_waiting`) and
    shows the prompt of the work's request: a Ctrl-C ends that prompt, and a second lands as
    `prompts.prompt_for` fails the answer, which it leaves running. The wait's end fails the
    answer as stopped, so the request ends within `_BOUND_S` rather than waiting for a code that
    no prompt asks, and the interrupt goes on."""

    def interrupted(_prompt: str) -> str:
        raise KeyboardInterrupt

    monkeypatch.setattr(getpass, "getpass", interrupted)
    outcomes = list[str]()

    def work() -> None:
        show = prompts.where_shown()
        assert show is not None, "work a waiting thread runs has no prompt route"
        answer = _InterruptedAsItFails()
        show(answer, _PROMPT)
        try:
            answer.result(timeout=_BOUND_S)
        except Exception as error:
            outcomes.append(type(error).__name__)

    with pytest.raises(KeyboardInterrupt):
        prompts.run_while_waiting(work)

    assert outcomes == ["StoppedError"], "the request waited for a code after the wait ended"


def _helper_opens_by_name(_monkeypatch: pytest.MonkeyPatch, _name: str) -> None:
    """Stdin's terminal opens by its name `_name`."""


def _helper_has_no_name(monkeypatch: pytest.MonkeyPatch, _name: str) -> None:
    """No name is found for stdin's terminal (`os.ttyname` fails), as where its `/dev/pts` is
    another mount's."""

    def unnamed(_fd: int) -> str:
        raise OSError(errno.ENODEV, os.strerror(errno.ENODEV))

    monkeypatch.setattr(os, "ttyname", unnamed)


def _helper_open_refused(refusal: int) -> Callable[[pytest.MonkeyPatch, str], None]:
    """The open of stdin's terminal by its name failing with `refusal`."""

    def refused(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
        opened = os.open

        def at_its_name(
            path: str | bytes | os.PathLike[str], flags: int, *args: Any, **kwargs: Any
        ) -> int:
            if path == name:
                raise OSError(refusal, os.strerror(refusal))
            return opened(path, flags, *args, **kwargs)

        monkeypatch.setattr(os, "open", at_its_name)

    return refused


def _helper_prompt_readers(before: set[threading.Thread]) -> list[str]:
    """The name of each thread alive that reads a settle's prompt, not among `before`."""
    return [
        thread.name
        for thread in threading.enumerate()
        if thread.name == "pivot-credential-prompt" and thread not in before
    ]


# `select.poll` as the standard library has it, before any row replaces it
_POLL = select.poll


class _PollOfNoTerminal:
    """`select.poll` as macOS has it, which cannot wait on a terminal: while a terminal's
    descriptor is registered, each wait answers at once, with `POLLNVAL` for it."""

    def __init__(self) -> None:
        self._polled: select.poll = _POLL()
        self._terminals: set[int] = set()

    def register(self, fd: int, eventmask: int = select.POLLIN) -> None:
        if os.isatty(fd):
            self._terminals.add(fd)
        else:
            self._polled.register(fd, eventmask)

    def unregister(self, fd: int) -> None:
        if fd in self._terminals:
            self._terminals.remove(fd)
        else:
            self._polled.unregister(fd)

    def poll(self, timeout: float | None = None) -> list[tuple[int, int]]:
        waits = 0 if self._terminals else timeout
        return [*self._polled.poll(waits), *((fd, select.POLLNVAL) for fd in self._terminals)]


# The `poll` a prompt's reader waits with: the kernel's, which on gVisor never shows the end of
# input on a canonical line, and one that cannot wait on a terminal, as on macOS
_POLLS = [
    pytest.param(select.poll, id="poll-of-the-kernel"),
    pytest.param(_PollOfNoTerminal, id="poll-of-no-terminal"),
]


@contextlib.contextmanager
def _helper_on_stdin(monkeypatch: pytest.MonkeyPatch) -> Iterator[pseudo_terminal.Terminal]:
    """A pseudo-terminal that is stdin, a duplicate of its side's descriptor that shares that
    side's description, where no `/dev/tty` opens (`pseudo_terminal.without_terminal`), as under
    `setsid`, for one row (`pseudo_terminal.for_a_row`): a read still waiting there past
    `pseudo_terminal.ROW_BOUND_S`, and each at the row's end, gets the end of input."""
    made = pseudo_terminal.Terminal()
    pseudo_terminal.without_terminal(monkeypatch)
    with open(os.dup(made.tty), encoding="utf-8") as stdin, pseudo_terminal.for_a_row(made):
        monkeypatch.setattr(sys, "stdin", stdin)
        yield made


@pytest.fixture
def terminal_on_stdin(monkeypatch: pytest.MonkeyPatch) -> Iterator[pseudo_terminal.Terminal]:
    """A pseudo-terminal that is stdin for the test (`_helper_on_stdin`)."""
    with _helper_on_stdin(monkeypatch) as made:
        yield made


# How long a user waits after a prompt turned echo off before pressing keys: long enough that a
# prompt that ended at once has turned echo back on
_STILL_READING_S = 0.05

# Longer than the reader's first wait (`terminal._READ_RETRY_MS`), so what happens after it finds
# the reader past a wait that ended with nothing to read
_PAST_A_WAIT_S = terminal._READ_RETRY_MS / 1000 + 0.05


def _helper_once_it_reads(
    terminal: pseudo_terminal.Terminal, act: Callable[[], object], blocking: list[bool]
) -> threading.Thread:
    """A user at `terminal`, on a thread of their own, started: once a read there holds its echo
    off (or `_BOUND_S` passed, so a row that fails does not hang), they note in `blocking` whether
    the terminal's side's description is blocking, then `act`."""

    def at_the_terminal() -> None:
        reading = time.monotonic() + _BOUND_S
        while terminal.echo() == "echo on" and time.monotonic() < reading:
            time.sleep(0.01)
        blocking.append(os.get_blocking(terminal.tty))
        act()

    user = threading.Thread(target=at_the_terminal, daemon=True)
    user.start()
    return user


# Whether stdin's terminal opens by its name, or stdin's own descriptor is read
_NAMED = [
    pytest.param(_helper_opens_by_name, id="opens-by-name"),
    pytest.param(_helper_has_no_name, id="no-name-found"),
    pytest.param(_helper_open_refused(errno.EACCES), id="open-refused"),
    pytest.param(_helper_open_refused(errno.EMFILE), id="no-descriptor-left"),
]


@pytest.mark.parametrize("poll", _POLLS)
@pytest.mark.parametrize("named", _NAMED)
def test_a_settle_prompt_at_a_terminal_on_stdin_alone_reads_as_getpass_and_a_stop_ends_it(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    terminal_on_stdin: pseudo_terminal.Terminal,
    named: Callable[[pytest.MonkeyPatch, str], None],
    poll: Callable[[], object],
) -> None:
    """No `/dev/tty` opens, but stdin is a terminal, as under `setsid`, which opens by its name,
    or does not (no name is found for it, the open is refused, no descriptor is left), where it
    is read on stdin's own descriptor, whether `poll` shows its input or cannot wait on it: a
    code typed at a settle's prompt there is its answer, with the prompt and its end of line on
    stderr, as `getpass` reads it at stdin; and where the request is given up while a second
    prompt reads, past the reader's first wait (`_PAST_A_WAIT_S`), as a stop of the run gives it
    up, that prompt's read ends within `_BOUND_S`, the terminal echoing again and its reader's
    thread done, its answer failed as stopped.
    Stdin's description stays blocking while each prompt reads and after, and the terminal's
    attributes after are those before."""
    made = terminal_on_stdin
    named(monkeypatch, os.ttyname(made.tty))
    monkeypatch.setattr(select, "poll", poll)
    took, reading_on, blocking = list[float](), list[list[str]](), list[bool]()

    async def given_up() -> str | EOFError | TimeoutError:
        before = set(threading.enumerate())
        with prompts.on_the_main_loop(threading.Event()):
            show = prompts.where_shown()
            assert show is not None, "a run's loop on the main thread has no prompt route"
            asker = prompts.Asker(show)
            asking = asyncio.ensure_future(asyncio.to_thread(asker.ask, _PROMPT))
            reading = time.monotonic() + _BOUND_S
            while made.echo() == "echo on" and time.monotonic() < reading:
                await asyncio.sleep(0.01)
            await asyncio.sleep(_PAST_A_WAIT_S)
            blocking.append(os.get_blocking(made.tty))
            asker.end()
            ended = time.monotonic()
            while made.echo() == "echo off" and time.monotonic() - ended < _BOUND_S:
                await asyncio.sleep(0.01)
            took.append(time.monotonic() - ended)
            ended = time.monotonic()
            while _helper_prompt_readers(before) and time.monotonic() - ended < _BOUND_S:
                await asyncio.sleep(0.01)
            reading_on.append(_helper_prompt_readers(before))
            if made.echo() == "echo off":
                made.type(b"\n")
            try:
                return await asking
            except (EOFError, TimeoutError) as error:
                return error

    user = _helper_once_it_reads(made, lambda: made.type(b"123456\n"), list[bool]())
    by_getpass = getpass.getpass(_PROMPT)
    user.join(_BOUND_S)
    getpass_err = capsys.readouterr().err
    attributes = termios.tcgetattr(made.tty)
    user = _helper_once_it_reads(made, lambda: made.type(b"123456\n"), blocking)
    answer = asyncio.run(_helper_ask(threading.Event(), _PROMPT))
    user.join(_BOUND_S)
    settle_err = capsys.readouterr().err
    stopped = asyncio.run(given_up())

    assert (by_getpass, answer) == ("123456", "123456")
    assert settle_err == getpass_err == f"{_PROMPT}\n"
    assert took and took[0] < _BOUND_S, "the prompt read on with echo off after its stop"
    assert reading_on == [[]], "the prompt's reader still read after its stop"
    assert (type(stopped), made.echo()) == (prompts.StoppedError, "echo on")
    assert (blocking, os.get_blocking(made.tty)) == ([True, True], True), (
        "a prompt made stdin's description non-blocking"
    )
    assert termios.tcgetattr(made.tty) == attributes, "a prompt left the terminal's mode changed"


@pytest.mark.parametrize("poll", _POLLS)
def test_the_end_of_input_at_a_settle_prompt_on_stdin_alone_fails_its_answer_as_getpass_does(
    monkeypatch: pytest.MonkeyPatch,
    terminal_on_stdin: pseudo_terminal.Terminal,
    poll: Callable[[], object],
) -> None:
    """No `/dev/tty` opens and no name is found for stdin's terminal, so a settle's prompt reads
    stdin's own descriptor, whether `poll` shows its input or cannot wait on it: the end of
    input (Ctrl-D) there fails the answer with `getpass`'s own `EOFError`, as `getpass` reading
    stdin fails, and the terminal echoes again after it. Stdin's description stays blocking
    while the prompt reads and after, and the terminal's attributes after are those before."""
    made = terminal_on_stdin
    _helper_has_no_name(monkeypatch, os.ttyname(made.tty))
    monkeypatch.setattr(select, "poll", poll)
    blocking = list[bool]()
    user = _helper_once_it_reads(made, lambda: made.type(b"\x04"), list[bool]())
    with pytest.raises(EOFError) as by_getpass:
        getpass.getpass(_PROMPT)
    user.join(_BOUND_S)
    attributes = termios.tcgetattr(made.tty)
    user = _helper_once_it_reads(made, lambda: made.type(b"\x04"), blocking)
    answer = asyncio.run(_helper_ask(threading.Event(), _PROMPT))
    user.join(_BOUND_S)

    assert (by_getpass.type, type(answer), made.echo()) == (EOFError, EOFError, "echo on")
    assert (blocking, os.get_blocking(made.tty)) == ([True], True), (
        "the prompt made stdin's description non-blocking"
    )
    assert termios.tcgetattr(made.tty) == attributes, "the prompt left the terminal's mode changed"


@pytest.mark.parametrize("poll", _POLLS)
def test_a_ctrl_c_at_a_settle_prompt_on_stdin_alone_restores_echo_and_stops_the_run(
    monkeypatch: pytest.MonkeyPatch,
    terminal_on_stdin: pseudo_terminal.Terminal,
    poll: Callable[[], object],
) -> None:
    """No `/dev/tty` opens and no name is found for stdin's terminal, so a settle's prompt reads
    stdin's own descriptor, whether `poll` shows its input or cannot wait on it: one Ctrl-C at
    the main thread while it reads ends it within `_BOUND_S` with the terminal echoing again,
    the run's stop set, the program's own SIGINT handler taking the Ctrl-C once and the answer
    failed as stopped. Stdin's description stays blocking while the prompt reads and after, and
    the terminal's attributes after are those before."""
    made = terminal_on_stdin
    _helper_has_no_name(monkeypatch, os.ttyname(made.tty))
    monkeypatch.setattr(select, "poll", poll)
    main = threading.get_ident()
    taken, blocking, took = list[int](), list[bool](), list[float]()

    def program(signum: int, _frame: types.FrameType | None) -> None:
        taken.append(signum)

    def presses_ctrl_c() -> None:
        pressed = time.monotonic()
        signal.pthread_kill(main, signal.SIGINT)
        while made.echo() == "echo off" and time.monotonic() - pressed < _BOUND_S:
            time.sleep(0.01)
        took.append(time.monotonic() - pressed)

    attributes = termios.tcgetattr(made.tty)
    stop = threading.Event()
    before = signal.signal(signal.SIGINT, program)
    try:
        user = _helper_once_it_reads(made, presses_ctrl_c, blocking)
        answer = asyncio.run(_helper_ask(stop, _PROMPT))
        user.join(2 * _BOUND_S)
    finally:
        signal.signal(signal.SIGINT, before)

    assert took and took[0] < _BOUND_S, "the terminal did not echo again after the Ctrl-C"
    assert (type(answer), stop.is_set(), taken, made.echo()) == (
        prompts.StoppedError,
        True,
        [signal.SIGINT],
        "echo on",
    )
    assert (blocking, os.get_blocking(made.tty)) == ([True], True), (
        "the prompt made stdin's description non-blocking"
    )
    assert termios.tcgetattr(made.tty) == attributes, "the prompt left the terminal's mode changed"


def _helper_as_found(_attributes: list[Any]) -> None:
    """The terminal's attributes as `os.openpty` gives them: `IUTF8` off, `IEXTEN` on, `VEOL` and
    `VEOL2` disabled."""


def _helper_line_ended_by(index: int, attributes: list[Any]) -> None:
    """The terminal's attributes with the special character `index` (`VEOL`, `VEOL2`) set to
    ^X."""
    attributes[6][index] = b"\x18"


def _helper_utf8(attributes: list[Any]) -> None:
    """The terminal's attributes with `IUTF8` on, as a terminal whose user types UTF-8 has
    them."""
    attributes[0] |= termios.IUTF8


def _helper_no_extensions(attributes: list[Any]) -> None:
    """The terminal's attributes with `IEXTEN` off."""
    attributes[3] &= ~termios.IEXTEN


@pytest.mark.parametrize(
    ("attributes", "typed", "code"),
    [
        pytest.param(_helper_as_found, b"12\x7f3456\n", "13456", id="erase"),
        pytest.param(_helper_as_found, b"99\x15123456\n", "123456", id="kill"),
        pytest.param(_helper_as_found, b"123 999\x17456\n", "123 456", id="word-erase"),
        pytest.param(_helper_as_found, b"12 \xb2\x173\n", "3", id="word-erase-past-ascii"),
        pytest.param(_helper_as_found, b"123\x16\x7f\n", "123\x7f", id="literal-next"),
        pytest.param(_helper_as_found, b"123\x04456\n", "123456", id="end-of-input-on-text"),
        pytest.param(_helper_as_found, b"123\x04\x04", "123", id="end-of-input-after-text"),
        pytest.param(
            _helper_as_found, b"123\x04\x7f456\n", "123456", id="erase-after-text-handed-on"
        ),
        pytest.param(_helper_as_found, b"123456\r", "123456", id="carriage-return"),
        pytest.param(
            functools.partial(_helper_line_ended_by, termios.VEOL),
            b"12\x18\x7f3\n",
            "12\x183",
            id="end-of-line",
        ),
        pytest.param(
            functools.partial(_helper_line_ended_by, termios.VEOL2),
            b"12\x18\x7f3\n",
            "12\x183",
            id="second-end-of-line",
        ),
        pytest.param(_helper_utf8, b"12\xc3\xa9\x7f3\n", "123", id="erase-utf8"),
        pytest.param(_helper_no_extensions, b"12\x17\x163\n", "12\x17\x163", id="no-extensions"),
        pytest.param(_helper_as_found, b"12\x00\x7f3\n", "123", id="nul-with-end-of-line-unset"),
    ],
)
def test_a_line_edited_at_a_settle_prompt_on_stdin_alone_is_the_line_a_canonical_read_gives(
    monkeypatch: pytest.MonkeyPatch,
    terminal_on_stdin: pseudo_terminal.Terminal,
    attributes: Callable[[list[Any]], None],
    typed: bytes,
    code: str,
) -> None:
    """No `/dev/tty` opens and no name is found for stdin's terminal, so a settle's prompt reads
    stdin's own descriptor, whose line its reader edits: the code is the line `getpass` gets
    from Linux's line discipline for the same keys and the terminal's attributes set before the
    prompt (`attributes`). Erase takes a byte, and with `IUTF8` a whole UTF-8 character; kill
    takes the line; word erase takes a word, whose letters past ASCII are Latin-1's from 0xC0
    only; the key after a literal next is text, as is a NUL where `VEOL` is unset; the end of
    input hands text on, and ends the input on an empty line; Enter, `VEOL` and `VEOL2` end a
    line; with `IEXTEN` off, word erase and literal next are text; and no edit reaches into text
    handed on. An error that ended the read is the answer compared."""
    made = terminal_on_stdin
    _helper_has_no_name(monkeypatch, os.ttyname(made.tty))
    changed = termios.tcgetattr(made.tty)
    attributes(changed)
    termios.tcsetattr(made.tty, termios.TCSANOW, changed)
    user = _helper_once_it_reads(made, lambda: made.type(typed), list[bool]())
    try:
        answer: object = asyncio.run(_helper_ask(threading.Event(), _PROMPT))
    except Exception as error:  # noqa: BLE001 - the error is the answer compared
        answer = type(error).__name__
    user.join(_BOUND_S)

    assert (answer, made.echo()) == (code, "echo on")


async def _helper_asked(prompt: str) -> str:
    """The code for `prompt`, asked on the loop of S3 requests as botocore asks it there
    (`s3_loop._prompted`)."""
    return s3_loop._prompted(prompt)


def _helper_predicted(prompt: str) -> str | EOFError | TimeoutError:
    """What a prediction's request gets for `prompt`, read with `reads.run_async` on this thread,
    where no loop runs, as `pivot status` and the dry run read a remote's row: its code asked on
    the loop of S3 requests (`_helper_asked`), the prompt shown on this thread. The code typed,
    the `EOFError` that ended the prompt, or `TimeoutError` where no answer came within
    `pseudo_terminal.ANSWER_BOUND_S`: a SIGALRM then ends this thread's wait, which nothing else
    wakes, so a prompt that reads on fails the row rather than hanging it."""
    alarm = signal.signal(signal.SIGALRM, _helper_deadlocked)
    signal.setitimer(signal.ITIMER_REAL, pseudo_terminal.ANSWER_BOUND_S)
    try:
        return reads.run_async(
            functools.partial(s3_loop.run_on_s3_loop, functools.partial(_helper_asked, prompt))
        )
    except (EOFError, TimeoutError) as error:
        return error
    except _DeadlockedError:
        return TimeoutError()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, alarm)


@pytest.mark.parametrize("poll", _POLLS)
@pytest.mark.parametrize("named", _NAMED)
@pytest.mark.parametrize(
    ("typed", "outcome", "shown"),
    [
        pytest.param(b"123456\n", "123456", f"{_PROMPT}\n", id="code"),
        pytest.param(b"\x04", EOFError, _PROMPT, id="end-of-input"),
    ],
)
def test_a_predictions_prompt_on_a_non_blocking_stdin_alone_gives_the_runs_answer(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    terminal_on_stdin: pseudo_terminal.Terminal,
    named: Callable[[pytest.MonkeyPatch, str], None],
    poll: Callable[[], object],
    typed: bytes,
    outcome: str | type[EOFError],
    shown: str,
) -> None:
    """No `/dev/tty` opens, but stdin is a terminal, which opens by its name or does not, and
    another program left stdin's description non-blocking, where `getpass` reading stdin ends with
    `EOFError` before any key: a prediction's prompt (`_helper_predicted`) and a run's settle prompt
    get the same answer for the same keys, a code typed or a lone Ctrl-D, each still reading, with
    echo off, when the user pressed them, each showing the same on stderr (the prompt, and its end
    of line once a code was read), and the terminal echoing again after each. Stdin's description
    stays non-blocking while each prompt reads and after, and the terminal's attributes after are
    those before."""
    made = terminal_on_stdin
    named(monkeypatch, os.ttyname(made.tty))
    monkeypatch.setattr(select, "poll", poll)
    os.set_blocking(made.tty, False)
    attributes = termios.tcgetattr(made.tty)
    blocking, reading, on_stderr = list[bool](), list[bool](), list[str]()

    def presses() -> None:
        time.sleep(_STILL_READING_S)
        reading.append(made.echo() == "echo off")
        made.type(typed)

    answers = list[object]()
    for ask in (
        lambda: _helper_predicted(_PROMPT),
        lambda: asyncio.run(_helper_ask(threading.Event(), _PROMPT)),
    ):
        user = _helper_once_it_reads(made, presses, blocking)
        answer = ask()
        # The user has pressed, so no key of theirs reaches the next prompt, and none a prompt
        # left unread does either
        user.join(2 * _BOUND_S)
        termios.tcflush(made.tty, termios.TCIFLUSH)
        answers.append(answer if isinstance(answer, str) else type(answer))
        on_stderr.append(capsys.readouterr().err)

    assert (answers, reading) == ([outcome, outcome], [True, True]), (
        "a prompt ended before the user's keys, or the two prompts answered apart"
    )
    assert on_stderr == [shown, shown]
    assert (made.echo(), blocking, os.get_blocking(made.tty)) == ("echo on", [False, False], False)
    assert termios.tcgetattr(made.tty) == attributes, "a prompt left the terminal's mode changed"


def _helper_descriptors_on(terminal: pseudo_terminal.Terminal) -> set[int]:
    """The descriptors this process holds open on `terminal`'s side the program reads."""
    side = os.fstat(terminal.tty).st_rdev
    held = set[int]()
    for name in os.listdir("/dev/fd"):
        try:
            found = os.fstat(int(name))
        except OSError:
            continue
        if stat.S_ISCHR(found.st_mode) and found.st_rdev == side:
            held.add(int(name))
    return held


def _helper_pipe_at_the_limit() -> tuple[int, int]:
    """`os.pipe` at the process's limit of descriptors."""
    raise OSError(errno.EMFILE, os.strerror(errno.EMFILE))


@pytest.mark.parametrize("named", _NAMED)
def test_a_predictions_prompt_that_cannot_make_its_wake_fails_and_leaves_no_descriptor_open(
    monkeypatch: pytest.MonkeyPatch,
    terminal_on_stdin: pseudo_terminal.Terminal,
    named: Callable[[pytest.MonkeyPatch, str], None],
) -> None:
    """No `/dev/tty` opens, but stdin is a terminal, which opens by its name or does not: where
    the pipe a prediction's prompt reads with cannot be made, as at the process's limit (EMFILE
    from `os.pipe`), the prediction's request fails with that error, and no descriptor on the
    terminal is left open."""
    made = terminal_on_stdin
    named(monkeypatch, os.ttyname(made.tty))
    before = _helper_descriptors_on(made)
    monkeypatch.setattr(os, "pipe", _helper_pipe_at_the_limit)
    try:
        outcome: object = _helper_predicted(_PROMPT)
    except OSError as error:
        outcome = error
    left = _helper_descriptors_on(made) - before

    assert ((type(outcome), getattr(outcome, "errno", None)), left) == (
        (OSError, errno.EMFILE),
        set(),
    ), "a prediction's prompt left a descriptor on the terminal open"


def _helper_types_a_code(terminal: pseudo_terminal.Terminal) -> None:
    """The user at `terminal` types a code."""
    terminal.type(b"123456\n")


def _helper_ends_the_input(terminal: pseudo_terminal.Terminal) -> None:
    """The user at `terminal` presses Ctrl-D on an empty line."""
    terminal.type(b"\x04")


def _helper_presses_ctrl_c(_terminal: pseudo_terminal.Terminal) -> None:
    """The user presses Ctrl-C, which reaches the main thread as a SIGINT."""
    main = threading.main_thread().ident
    assert main is not None, "the main thread has no identifier"
    signal.pthread_kill(main, signal.SIGINT)


def _helper_program(_signum: int, _frame: types.FrameType | None) -> None:
    """A program's own SIGINT handler, which takes a Ctrl-C as at no prompt."""


@pytest.mark.parametrize(
    ("ending", "outcome"),
    [
        pytest.param(_helper_types_a_code, "123456", id="code"),
        pytest.param(_helper_ends_the_input, "EOFError", id="end-of-input"),
        pytest.param(_helper_presses_ctrl_c, "StoppedError", id="ctrl-c"),
    ],
)
@pytest.mark.parametrize(
    "route",
    [
        pytest.param(pseudo_terminal.as_dev_tty, id="dev-tty"),
        pytest.param(_helper_on_stdin, id="stdin-opened-by-name"),
    ],
)
def test_a_settle_prompts_reader_closes_the_descriptor_it_opened_however_the_read_ends(
    monkeypatch: pytest.MonkeyPatch,
    route: Callable[
        [pytest.MonkeyPatch], contextlib.AbstractContextManager[pseudo_terminal.Terminal]
    ],
    ending: Callable[[pseudo_terminal.Terminal], None],
    outcome: str,
) -> None:
    """A settle's prompt read at `/dev/tty`, or at stdin's terminal opened by its name, each a
    descriptor of its own that the reader opens: once a code typed, the end of input or a Ctrl-C
    at the main thread ends the read, its answer as each gives it, no descriptor on the terminal
    is left open and the terminal echoes again."""
    with route(monkeypatch) as made:
        before = _helper_descriptors_on(made)
        handler = signal.signal(signal.SIGINT, _helper_program)
        try:
            user = _helper_once_it_reads(made, functools.partial(ending, made), list[bool]())
            answer = asyncio.run(_helper_ask(threading.Event(), _PROMPT))
            user.join(_BOUND_S)
        finally:
            signal.signal(signal.SIGINT, handler)
        left = _helper_descriptors_on(made) - before
        echo = made.echo()

    assert (answer if isinstance(answer, str) else type(answer).__name__, echo, left) == (
        outcome,
        "echo on",
        set(),
    ), "the prompt's reader left a descriptor on the terminal open"


def _helper_interrupted_lookup(_do_setlocale: bool = True) -> str:
    """`locale.getpreferredencoding`, ended by an interrupt, as a SIGINT that lands as the call
    returns raises there."""
    raise KeyboardInterrupt


class _HelperSuppressInterrupted:
    """`contextlib.suppress`, whose block, where it ends with no error, ends with an interrupt
    instead, as a SIGINT that lands as `__exit__` runs, a call of Python's, raises there."""

    def __init__(self, *kinds: type[BaseException]) -> None:
        self._kinds: tuple[type[BaseException], ...] = kinds

    def __enter__(self) -> None:
        return None

    def __exit__(
        self, kind: type[BaseException] | None, _error: object, _traceback: object
    ) -> bool:
        if kind is None:
            raise KeyboardInterrupt
        return issubclass(kind, self._kinds)


@pytest.mark.parametrize(
    ("owner", "name", "interrupted"),
    [
        pytest.param(contextlib, "suppress", _HelperSuppressInterrupted, id="as-its-open-ends"),
        pytest.param(
            locale, "getpreferredencoding", _helper_interrupted_lookup, id="once-it-is-open"
        ),
    ],
)
def test_an_interrupt_as_the_reader_opens_dev_tty_leaves_no_descriptor_open(
    monkeypatch: pytest.MonkeyPatch, owner: object, name: str, interrupted: object
) -> None:
    """`/dev/tty` opens (`pseudo_terminal.as_dev_tty`): an interrupt that lands as the reader of a
    prompt there opens it, as the block that suppresses a refused open ends
    (`_HelperSuppressInterrupted`), or once it is open, as the encoding the prompt is shown in is
    looked up (`_helper_interrupted_lookup`), raises out of the read (`terminal.read_code`), and
    no descriptor on the terminal is left open."""
    with pseudo_terminal.as_dev_tty(monkeypatch) as made:
        before = _helper_descriptors_on(made)
        wake = terminal.Wake()
        try:
            with monkeypatch.context() as interrupting:
                interrupting.setattr(owner, name, interrupted)
                with pytest.raises(KeyboardInterrupt):
                    terminal.read_code(_PROMPT, wake.fd, wake.fd)
        finally:
            wake.close()
        left = _helper_descriptors_on(made) - before

    assert left == set(), "an interrupt left the descriptor the reader opened on the terminal open"


# `termios.tcsetattr` as the standard library has it, before any row replaces it
_TCSETATTR = termios.tcsetattr


def _helper_interrupted_as_set(fd: int, when: int, changed: list[Any]) -> None:
    """`termios.tcsetattr`, and then an interrupt where it turned echo off, as a signal that lands
    as the call returns."""
    _TCSETATTR(fd, when, changed)
    if not changed[3] & termios.ECHO:
        raise KeyboardInterrupt


@pytest.mark.parametrize("named", _NAMED)
def test_an_interrupt_as_a_prompt_sets_its_attributes_leaves_the_terminal_as_it_was(
    monkeypatch: pytest.MonkeyPatch,
    terminal_on_stdin: pseudo_terminal.Terminal,
    named: Callable[[pytest.MonkeyPatch, str], None],
) -> None:
    """No `/dev/tty` opens, but stdin is a terminal, which opens by its name or does not: an
    interrupt that lands as the reader of a prompt there has set the terminal's attributes, echo
    off, before it reads (`terminal.read_code_at_stdin`), raises out of the read with the
    terminal's attributes as they were, echo on, as `getpass` leaves them."""
    made = terminal_on_stdin
    named(monkeypatch, os.ttyname(made.tty))
    attributes = termios.tcgetattr(made.tty)
    monkeypatch.setattr(termios, "tcsetattr", _helper_interrupted_as_set)
    with pytest.raises(KeyboardInterrupt):
        terminal.read_code_at_stdin(_PROMPT)

    assert (made.echo(), termios.tcgetattr(made.tty)) == ("echo on", attributes), (
        "the interrupt left the terminal in the reader's mode"
    )


def _helper_getpass_giving_a_code(asked: list[str], prompt: str) -> str:
    """A stand-in for `getpass.getpass`, `asked` bound: it notes each prompt it is asked in
    `asked` and gives the code `123456`."""
    asked.append(prompt)
    return "123456"


def _helper_refused_echo_off(calls: list[bool], fd: int, when: int, changed: list[Any]) -> None:
    """`termios.tcsetattr`, `calls` bound, refusing with `termios.error` to turn echo off; each
    call notes in `calls` whether it asked for echo on."""
    calls.append(bool(changed[3] & termios.ECHO))
    if not changed[3] & termios.ECHO:
        raise termios.error(errno.EIO, os.strerror(errno.EIO))
    _TCSETATTR(fd, when, changed)


def _helper_refused_every_set(calls: list[bool], _fd: int, _when: int, changed: list[Any]) -> None:
    """`termios.tcsetattr`, `calls` bound, refusing with `termios.error` every change of the
    terminal's attributes, as a terminal whose attributes cannot be set at all; each call notes
    in `calls` whether it asked for echo on."""
    calls.append(bool(changed[3] & termios.ECHO))
    raise termios.error(errno.EIO, os.strerror(errno.EIO))


@pytest.mark.parametrize(
    "refused",
    [
        pytest.param(_helper_refused_echo_off, id="echo-off-refused"),
        pytest.param(_helper_refused_every_set, id="every-set-refused"),
    ],
)
@pytest.mark.parametrize("named", _NAMED)
def test_a_prompt_whose_reader_cannot_set_stdins_terminal_falls_back_to_getpass_as_a_runs_does(
    monkeypatch: pytest.MonkeyPatch,
    terminal_on_stdin: pseudo_terminal.Terminal,
    named: Callable[[pytest.MonkeyPatch, str], None],
    refused: Callable[[list[bool], int, int, list[Any]], None],
) -> None:
    """No `/dev/tty` opens, but stdin is a terminal, which opens by its name or does not, whose
    attributes the reader of a prompt cannot set (`termios.error` as it turns echo off, alone or
    with every other change): a prediction's prompt (`_helper_predicted`) falls back to
    `getpass`, here a stand-in that gives a code, as a run's settle prompt does, each answered
    with the stand-in's code; each prompt's reader asked once, to turn echo off, and put back
    nothing, as it changed nothing, so the terminal echoes as before. An error that ended a
    prompt is the answer compared."""
    made = terminal_on_stdin
    named(monkeypatch, os.ttyname(made.tty))
    asked, answers, calls = list[str](), list[object](), list[bool]()
    monkeypatch.setattr(termios, "tcsetattr", functools.partial(refused, calls))
    monkeypatch.setattr(getpass, "getpass", functools.partial(_helper_getpass_giving_a_code, asked))
    for ask in (
        lambda: _helper_predicted(_PROMPT),
        lambda: asyncio.run(_helper_ask(threading.Event(), _PROMPT)),
    ):
        try:
            answers.append(ask())
        except Exception as error:  # noqa: BLE001 - the error is the answer compared
            answers.append(type(error).__name__)

    assert (answers, asked) == (["123456", "123456"], [_PROMPT, _PROMPT]), (
        "a prompt whose reader could not set the terminal did not fall back to getpass"
    )
    assert (calls, made.echo()) == ([False, False], "echo on"), (
        "a prompt's reader put back attributes it did not change"
    )


def _helper_waiting_input(terminal: pseudo_terminal.Terminal) -> bytes:
    """The line typed at `terminal` that no read took, as it shows within a second."""
    if not select.select([terminal.tty], [], [], 1)[0]:
        return b""
    return os.read(terminal.tty, 1024)


def test_a_predictions_prompt_where_dev_tty_opens_leaves_the_read_to_getpass(
    monkeypatch: pytest.MonkeyPatch, terminal: pseudo_terminal.Terminal
) -> None:
    """`/dev/tty` opens (fixture `terminal`), and stdin is a terminal of its own: a prediction's
    prompt (`_helper_predicted`) leaves the read to `getpass`, which reads at `/dev/tty` there,
    here a stand-in that gives a code: the stand-in is asked and its code is the answer, stdin's
    terminal is not read, a line typed there still waiting and its attributes as they were, and
    the `/dev/tty` opened to tell is closed again."""
    on_stdin, asked = pseudo_terminal.Terminal(), list[str]()
    monkeypatch.setattr(getpass, "getpass", functools.partial(_helper_getpass_giving_a_code, asked))
    with (
        open(os.dup(on_stdin.tty), encoding="utf-8") as stdin,
        pseudo_terminal.for_a_row(on_stdin),
    ):
        monkeypatch.setattr(sys, "stdin", stdin)
        attributes = termios.tcgetattr(on_stdin.tty)
        before = _helper_descriptors_on(terminal)
        on_stdin.type(b"999999\n")
        answer = _helper_predicted(_PROMPT)
        waiting = _helper_waiting_input(on_stdin)
        after = termios.tcgetattr(on_stdin.tty)
        left = _helper_descriptors_on(terminal) - before

    assert (answer, asked, waiting) == ("123456", [_PROMPT], b"999999\n"), (
        "a prediction's prompt read stdin's terminal where /dev/tty opens"
    )
    assert after == attributes, "a prediction's prompt changed stdin's terminal"
    assert left == set(), "a prediction's prompt left the /dev/tty it opened to tell open"


@pytest.mark.parametrize("named", _NAMED)
def test_a_ctrl_c_at_a_predictions_prompt_on_stdin_alone_ends_it_as_at_getpass(
    monkeypatch: pytest.MonkeyPatch,
    terminal_on_stdin: pseudo_terminal.Terminal,
    named: Callable[[pytest.MonkeyPatch, str], None],
) -> None:
    """No `/dev/tty` opens, but stdin is a terminal, which opens by its name or does not: one
    Ctrl-C at the main thread, under Python's own SIGINT handler, while a prediction's prompt
    reads there ends it as it ended `getpass`'s read there: `KeyboardInterrupt` out of the wait,
    the request's answer failed as stopped, the terminal echoing again with its attributes and
    stdin's blocking mode as they were."""
    made = terminal_on_stdin
    named(monkeypatch, os.ttyname(made.tty))
    main = threading.get_ident()
    attributes = termios.tcgetattr(made.tty)
    outcomes, blocking = list[str](), list[bool]()

    def work() -> None:
        show = prompts.where_shown()
        assert show is not None, "work a waiting thread handed on has no prompt route"
        asker = prompts.Asker(show)
        try:
            asker.ask(_PROMPT)
        except EOFError as error:
            outcomes.append(type(error).__name__)
        finally:
            asker.end()

    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        user = _helper_once_it_reads(
            made, lambda: signal.pthread_kill(main, signal.SIGINT), blocking
        )
        with pytest.raises(KeyboardInterrupt):
            prompts.run_while_waiting(work)
        user.join(_BOUND_S)
    finally:
        signal.signal(signal.SIGINT, before)

    assert (outcomes, made.echo(), blocking, os.get_blocking(made.tty)) == (
        ["StoppedError"],
        "echo on",
        [True],
        True,
    )
    assert termios.tcgetattr(made.tty) == attributes, "the prompt left the terminal's mode changed"
