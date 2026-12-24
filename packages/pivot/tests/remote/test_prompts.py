"""A run's settle prompts (`prompts.on_the_main_loop`): each code a settle thread asks for is read
at the terminal off the run's loop, which goes on meanwhile, one prompt at a time in the order
asked, with the bytes `getpass` shows there, at any descriptor number; the end of input fails the
answer as `getpass` does; one Ctrl-C at the main thread ends the prompt with echo restored, stops
the run and reaches the program's own handler, and no later prompt of the run shows; with no
`/dev/tty` the terminal on stdin is read as `getpass` reads it, whether or not it opens by its
name, and a stop ends that read with echo restored; with no terminal at all `getpass`'s own
fallback reads the code, its warning lines as they are; a descriptor the read cannot make, or a
pipe of Ctrl-Cs the loop cannot watch, fails its answer at once. An interrupt as `prompt_for`
turns its answer running fails that answer, and one that lands as `prompt_for` fails it leaves
it to the end of the wait that showed it (`run_while_waiting`), which fails it. Every wait for an
answer is bounded (`answers_bounded`). A pseudo-terminal stands for `/dev/tty`
(`pseudo_terminal.Terminal`, fixture `terminal`)."""

from __future__ import annotations

import asyncio
import concurrent.futures
import errno
import fcntl
import getpass
import os
import resource
import signal
import sys
import threading
import time
from typing import TYPE_CHECKING, Any, override

import pytest

from pivot.remote import prompts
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


@pytest.mark.parametrize(
    "named",
    [
        pytest.param(_helper_opens_by_name, id="opens-by-name"),
        pytest.param(_helper_has_no_name, id="no-name-found"),
        pytest.param(_helper_open_refused(errno.EACCES), id="open-refused"),
        pytest.param(_helper_open_refused(errno.EMFILE), id="no-descriptor-left"),
    ],
)
def test_a_settle_prompt_at_a_terminal_on_stdin_alone_reads_as_getpass_and_a_stop_ends_it(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    named: Callable[[pytest.MonkeyPatch, str], None],
) -> None:
    """No `/dev/tty` opens, but stdin is a terminal, as under `setsid`, which opens by its name,
    or does not (no name is found for it, the open is refused, no descriptor is left), where it
    is read on stdin's own descriptor: a code typed at a settle's prompt there is its answer,
    with the prompt and its end of line on stderr, as `getpass` reads it at stdin; and where the
    request is given up while a second prompt reads, as a stop of the run gives it up, that
    prompt's read ends within `_BOUND_S`, the terminal echoing again and its reader's thread
    done, its answer failed as stopped."""
    made = pseudo_terminal.Terminal()
    pseudo_terminal.without_terminal(monkeypatch)
    named(monkeypatch, os.ttyname(made.tty))
    stdin = open(os.dup(made.tty), encoding="utf-8")  # noqa: SIM115 - closed at the row's end
    monkeypatch.setattr(sys, "stdin", stdin)
    took, reading_on = list[float](), list[list[str]]()

    def types_once_it_reads(typed: bytes) -> threading.Thread:
        def user() -> None:
            reading = time.monotonic() + _BOUND_S
            while made.echo() == "echo on" and time.monotonic() < reading:
                time.sleep(0.01)
            made.type(typed)

        typing = threading.Thread(target=user, daemon=True)
        typing.start()
        return typing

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

    try:
        user = types_once_it_reads(b"123456\n")
        by_getpass = getpass.getpass(_PROMPT)
        user.join(_BOUND_S)
        getpass_err = capsys.readouterr().err
        user = types_once_it_reads(b"123456\n")
        answer = asyncio.run(_helper_ask(threading.Event(), _PROMPT))
        user.join(_BOUND_S)
        settle_err = capsys.readouterr().err
        stopped = asyncio.run(given_up())
        echo = made.echo()
    finally:
        stdin.close()
        made.close()

    assert (by_getpass, answer) == ("123456", "123456")
    assert settle_err == getpass_err == f"{_PROMPT}\n"
    assert took and took[0] < _BOUND_S, "the prompt read on with echo off after its stop"
    assert reading_on == [[]], "the prompt's reader still read after its stop"
    assert (type(stopped), echo) == (prompts.StoppedError, "echo on")
