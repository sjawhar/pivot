"""Where the credential prompts of remote requests show, for any backend: on a thread that takes
Ctrl-C where one waits for the request, or on one that Ctrl-C at the main thread ends, never on a
thread that runs requests for the whole process, which no Ctrl-C reaches and whose prompt would be
left reading with echo off as the process ends.

A request's asker (`Asker`) shows its prompt on the thread of the loop that asked for the request,
unless the context names another (`where_shown`): the thread that waits for work it handed to a
thread of its own (`run_while_waiting`), or, for a run's settles on the main thread's loop, a
thread of its own for each prompt, so that loop goes on while the prompt reads
(`on_the_main_loop`). The thread that runs the request waits for the code. Each answer is a future
that the prompt, the end of what waits for it or an interrupt settles, each on a thread of its
own; the first settle stands, so a code typed into a prompt whose request was given up goes
nowhere.

Ctrl-C reaches only the main thread. There `getpass`, or Pivot's own reader where `getpass` would
read stdin's terminal (`prompt_for`), restores the terminal's echo as the interrupt ends the
prompt. Under `asyncio.run` the first Ctrl-C only cancels the main task while the read goes on, and
the second ends the prompt; under a handler that raises at once, such as a worker's, the first ends
it. A run's settle prompt is read by Pivot's own reader (`terminal.read_code`), which waits on
wakes and looks at the terminal after each wait, whichever terminal it reads and whatever that
terminal's `poll` shows, so the first Ctrl-C ends it with echo restored and stops the run, and no
later prompt of that run shows; `_Terminal._interrupted` says how. A prompt on any other thread
gets no Ctrl-C: echo comes back once the user presses Enter where the process waits for that
thread, and stays off where the process ends at a prompt on a daemon thread."""

from __future__ import annotations

import asyncio
import collections
import concurrent.futures
import contextlib
import contextvars
import dataclasses
import getpass
import os
import queue
import signal
import threading
from typing import TYPE_CHECKING

from pivot.remote import terminal

if TYPE_CHECKING:
    import types
    from collections.abc import Callable, Iterator

_NO_CODE = "the credential prompt ended with no answer"
_GIVEN_UP = "the request that a credential prompt asks for was given up"

# How long the end of a run's last settle waits for the reader of a prompt it gave up to turn
# the terminal's echo back on: past it, the terminal itself holds the reader (its output stopped)
_ECHO_BACK_S = 5.0


class NotShownError(EOFError):
    """A prompt that never showed: the thread that was to show it takes prompts no more, as its
    loop ended."""


class StoppedError(EOFError):
    """A prompt an interrupt ended, or one whose request its asker, the thread that waited for it
    or the stop of its run gave up: the request fails as its program stops it, not for its
    credentials."""


type Show = Callable[[concurrent.futures.Future[str], str], object]
"""Shows the prompt for an answer where it is read (`prompt_for`, `_Terminal`), from any thread;
`RuntimeError` where what shows it takes prompts no more, `StoppedError` where what it shows them
for stopped."""

_shown_by: contextvars.ContextVar[Show | None] = contextvars.ContextVar(
    "pivot_prompts_shown_by", default=None
)


def where_shown() -> Show | None:
    """Where the prompts of requests made in this context show, where not on the thread of the
    loop that asked for them."""
    return _shown_by.get()


def _settled(answer: concurrent.futures.Future[str], outcome: str | BaseException) -> None:
    """Give `answer` the code or the error `outcome`, unless it was settled first."""
    with contextlib.suppress(concurrent.futures.InvalidStateError):
        if isinstance(outcome, BaseException):
            answer.set_exception(outcome)
        else:
            answer.set_result(outcome)


def _given_up(answer: concurrent.futures.Future[str]) -> None:
    """Give `answer` up: cancelled where no prompt took it yet, else failed as stopped unless its
    prompt settled it first."""
    if not answer.cancel():
        _settled(answer, StoppedError(_NO_CODE))


class _Answers:
    """The answers asked through one end, which that end gives up together (`end`): an asker's
    (`Asker`) or a waiting thread's (`_Waiter`)."""

    def __init__(self) -> None:
        self._lock: threading.Lock = threading.Lock()
        self._held: list[concurrent.futures.Future[str]] = []
        self._ended: bool = False

    def hold(self, answer: concurrent.futures.Future[str]) -> None:
        """Hold `answer` until the end; `StoppedError` once the end came."""
        with self._lock:
            if self._ended:
                raise StoppedError(_GIVEN_UP)
            self._held.append(answer)

    def end(self) -> None:
        """Wait for no answer held: each is given up (`_given_up`), its code dropped where its
        prompt still shows."""
        with self._lock:
            self._ended = True
            held = list(self._held)
        for answer in held:
            _given_up(answer)


class Asker:
    """The asker of a request another thread runs: it asks the code the request's credentials
    need (`ask`) on the thread `show` names, and the thread that runs the request waits for it.
    Its end (`end`) waits for no code more, once the request ended or the asker gave it up,
    while a prompt may still show on another thread. A program whose showing thread blocks on a
    second request while the first one's prompt waits to run on that thread hangs both: no Pivot
    caller blocks a loop's thread on a request while that loop has one of its own outstanding."""

    def __init__(self, show: Show) -> None:
        self._show: Show = show
        self._answers: _Answers = _Answers()

    def ask(self, prompt: str) -> str:
        """The code `prompt` asks for, shown where `show` shows it (`prompt_for`), on the thread
        that runs the request; `NotShownError` where that thread takes prompts no more,
        `StoppedError` where the request was given up or what shows its prompt stopped first."""
        answer = concurrent.futures.Future[str]()
        self._answers.hold(answer)
        try:
            self._show(answer, prompt)
        except RuntimeError as error:
            raise NotShownError("the thread that shows the prompt takes it no more") from error
        try:
            return answer.result()
        except concurrent.futures.CancelledError as error:
            raise StoppedError(_GIVEN_UP) from error

    def end(self, _outcome: object = None) -> None:
        """Wait for no code more (`_Answers.end`)."""
        self._answers.end()


def _at_stdin(prompt: str) -> str | None:
    """The code for `prompt` read where `getpass` would read stdin's terminal as a run's prompt
    reads it there (`terminal.read_code_at_stdin`), so a prediction and a run read the same code
    for the same input: `getpass` reads stdin's own description, which another program may have
    left non-blocking, where a run reads the terminal by its name or reads that description in
    non-canonical mode. None where `getpass` reads, as it does where the reader cannot set the
    terminal's attributes, as a run's prompt then falls back to it."""
    try:
        return terminal.read_code_at_stdin(prompt)
    except terminal.NoTerminalError:
        return None


def prompt_for(answer: concurrent.futures.Future[str], prompt: str) -> None:
    """On the thread that shows the prompt: give `answer` the code `getpass` reads for `prompt`
    (`_at_stdin` where it would read stdin's terminal); where the prompt fails, fail `answer`
    with why; where an interrupt ends the prompt, or lands as `answer` turns running or as the
    prompt returns before its code reached `answer`, fail `answer` as stopped and let the
    interrupt go on there, so the request goes on though nothing ends its asking. What settled
    `answer` first, its request given up while the prompt read included, stands."""
    try:
        if not answer.set_running_or_notify_cancel():
            return
        try:
            code = _at_stdin(prompt)
            if code is None:
                code = getpass.getpass(prompt)
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as error:  # noqa: BLE001 - only interrupts escape the callback
            _settled(answer, error)
            return
        _settled(answer, code)
    except BaseException:
        _settled(answer, StoppedError(_NO_CODE))
        raise


@dataclasses.dataclass(frozen=True, eq=False)
class _Asked:
    """A settle's prompt asked through its run's terminal (`_Terminal`): its answer, its text, its
    run's stop, and whether its reader no longer holds the terminal's echo off (`released`)."""

    answer: concurrent.futures.Future[str]
    prompt: str
    stop: threading.Event
    released: threading.Event = dataclasses.field(default_factory=threading.Event)


class _Terminal:
    """The settle prompts of the runs on the main thread's loop `loop`: each read on a thread of
    its own (`_read`), so the loop goes on while it reads, one at a time in the order asked, and
    none once its run stopped. While one reads, the main thread's SIGINT handler is this
    terminal's (`_interrupted`), through which a Ctrl-C there ends the prompt and stops its run.
    Its state is the main thread's: a reader hands the end of its read to the loop."""

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop: asyncio.AbstractEventLoop = loop
        # The `on_the_main_loop` blocks open on the loop
        self._blocks: int = 0
        self._waiting: collections.deque[_Asked] = collections.deque()
        self._reading: _Asked | None = None
        self._program: Callable[[int, types.FrameType | None], object] | None = None
        # One bound method, so that the handler standing can be told for this terminal's
        self._handler: Callable[[int, types.FrameType | None], None] = self._interrupted
        # The ends of the pipe of Ctrl-Cs from the first prompt read until the blocks end, -1
        # while closed
        self._ctrl_c_read: int = -1
        self._ctrl_c_write: int = -1

    def open_block(self) -> None:
        """On the loop, as an `on_the_main_loop` block opens."""
        self._blocks += 1

    def close_block(self) -> None:
        """On the loop, as an `on_the_main_loop` block ends: after the last, a Ctrl-C still in
        the pipe stops its run (`_interrupt_landed`), each prompt still held is given up, the
        program's SIGINT handler stands again, the reader of the prompt that read turned echo
        back on, within `_ECHO_BACK_S`, before the run goes on (the process may end next, and a
        daemon thread stopped mid-read leaves echo off), and the pipe closes."""
        self._blocks -= 1
        if self._blocks:
            return
        if self._ctrl_c_read >= 0:
            self._interrupt_landed()
        for asked in self._waiting:
            _given_up(asked.answer)
        self._waiting.clear()
        self._give_back_the_interrupt()
        reading = self._reading
        if reading is not None:
            _given_up(reading.answer)
            reading.released.wait(_ECHO_BACK_S)
        read, write = self._ctrl_c_read, self._ctrl_c_write
        if read < 0:
            return
        # Closed only once the handler can no longer write to it
        self._ctrl_c_read = self._ctrl_c_write = -1
        self.loop.remove_reader(read)
        os.close(write)
        os.close(read)

    def ask(self, asked: _Asked) -> None:
        """On the loop: read `asked`'s prompt once those asked before it ended, unless its run
        stopped first, which gives its answer up."""
        if asked.stop.is_set():
            _given_up(asked.answer)
            return
        self._waiting.append(asked)
        if self._reading is None:
            self._next()

    def _next(self) -> None:
        """On the loop: read the first prompt waiting whose run goes on and whose answer is still
        wanted, its reader waiting on a descriptor of its own of the pipe of Ctrl-Cs, opened at
        the first prompt read. A descriptor or a thread that cannot be made fails the answer at
        once with why, so its request waits for no stop. With none to read, the program's SIGINT
        handler stands again."""
        while self._waiting:
            asked = self._waiting.popleft()
            if asked.stop.is_set():
                _given_up(asked.answer)
                continue
            if not asked.answer.set_running_or_notify_cancel():
                continue
            interrupts = -1
            try:
                if self._ctrl_c_read < 0:
                    self._open_the_pipe()
                interrupts = os.dup(self._ctrl_c_read)
                self._take_the_interrupt()
                # A daemon, so that the process's end waits for no `getpass` reading with no
                # terminal
                threading.Thread(
                    target=self._read,
                    args=(asked, interrupts),
                    name="pivot-credential-prompt",
                    daemon=True,
                ).start()
            except (OSError, RuntimeError) as error:
                if interrupts >= 0:
                    os.close(interrupts)
                _settled(asked.answer, error)
                continue
            self._reading = asked
            return
        self._give_back_the_interrupt()

    def _open_the_pipe(self) -> None:
        """On the loop: the pipe of Ctrl-Cs, both ends non-blocking, the loop watching it
        (`_interrupt_landed`); none left open where that cannot be done."""
        read, write = os.pipe()
        try:
            os.set_blocking(read, False)
            os.set_blocking(write, False)
            self.loop.add_reader(read, self._interrupt_landed)
        except BaseException:
            os.close(read)
            os.close(write)
            raise
        self._ctrl_c_read, self._ctrl_c_write = read, write

    def _read(self, asked: _Asked, interrupts: int) -> None:
        """On the reader's own thread: give `asked`'s answer the code typed for its prompt
        (`terminal.read_code`, which the answer's settle elsewhere ends), or the error that ended
        the read, its wake made in the same `try`; then close `interrupts` and the wake and hand
        the read's end to the loop. A Ctrl-C this reader takes from `interrupts` stops the run:
        its stop is set before its answer fails, so a row read that failure ends sees the stop
        (`run_cache.fetch_row`), and the loop gives up the prompts of the run asked behind it as
        the read's end reaches it (`_next`). With no terminal (`terminal.NoTerminalError`),
        `getpass` reads the code at stdin, its echo left as it was, and nothing wakes it: a stop
        gives the answer up without it (a Ctrl-C through the loop, `_interrupt_landed`, any
        other stop through the request's end or `close_block`), and it ends at the end of its
        input or of the process."""
        wake: terminal.Wake | None = None
        try:
            wake = terminal.Wake()
            asked.answer.add_done_callback(wake.set)
            if not asked.answer.done():
                try:
                    code = terminal.read_code(asked.prompt, wake.fd, interrupts)
                except terminal.NoTerminalError:
                    asked.released.set()
                    code = getpass.getpass(asked.prompt)
                _settled(asked.answer, code)
        except terminal.CtrlCError:
            asked.stop.set()
            _settled(asked.answer, StoppedError(_NO_CODE))
        except BaseException as error:  # noqa: BLE001 - the answer takes what ended its read
            _settled(asked.answer, error)
        finally:
            asked.released.set()
            if wake is not None:
                wake.close()
            os.close(interrupts)
            with contextlib.suppress(RuntimeError):
                self.loop.call_soon_threadsafe(self._read_ended, asked)

    def _read_ended(self, asked: _Asked) -> None:
        """On the loop: the reader of `asked` ended, so the next prompt reads."""
        if self._reading is asked:
            self._reading = None
            self._next()

    def _take_the_interrupt(self) -> None:
        """On the main thread: this terminal's SIGINT handler stands for the program's, unless it
        already does or the program does not handle SIGINT in Python, which is left so."""
        program = signal.getsignal(signal.SIGINT)
        if program is not self._handler and callable(program):
            self._program = program
            signal.signal(signal.SIGINT, self._handler)

    def _give_back_the_interrupt(self) -> None:
        """On the main thread: the program's SIGINT handler stands again, where this terminal's
        still does; one set since stays."""
        if self._program is not None and signal.getsignal(signal.SIGINT) is self._handler:
            signal.signal(signal.SIGINT, self._program)

    def _interrupted(self, signum: int, frame: types.FrameType | None) -> None:
        """The main thread's SIGINT handler while a prompt reads. It runs wherever that thread
        was, holding whatever lock it held, the lock of the run's stop among them, so it takes
        none: the program's handler stands again, a byte to the pipe of Ctrl-Cs wakes the
        reader of the prompt (`_read`) and the loop (`_interrupt_landed`), and the program's
        handler takes the Ctrl-C as at no prompt (asyncio's runner cancels its main task).
        Whichever of the reader and the loop takes the byte first sets the run's stop before the
        prompt's answer fails, so a row read that failure ends sees the stop, and no later
        prompt of the run shows; the prompt ends with echo restored (`terminal.read_code`)."""
        self._give_back_the_interrupt()
        write = self._ctrl_c_write
        if write >= 0:
            with contextlib.suppress(OSError):
                os.write(write, b"\0")
        if self._program is not None:
            self._program(signum, frame)

    def _interrupt_landed(self) -> None:
        """On the loop, where it takes a Ctrl-C's byte from the pipe before a reader does: the
        run of the prompt that reads stops, its stop set before its answer fails, so a row read
        that failure ends sees the stop (`run_cache.fetch_row`), and each prompt of that run is
        given up, the one that reads ending with echo restored (`terminal.read_code`)."""
        if not terminal.drained(self._ctrl_c_read):
            return
        reading = self._reading
        if reading is None:
            return
        reading.stop.set()
        for asked in (reading, *self._waiting):
            if asked.stop.is_set():
                _given_up(asked.answer)


# The terminal of the main thread's loop that last read a settle's prompt
_terminal: _Terminal | None = None


@contextlib.contextmanager
def on_the_main_loop(stop: threading.Event) -> Iterator[None]:
    """In this block, on the main thread's running loop: the prompts of requests made in its
    context, from threads it hands work to included, show for the run whose stop is `stop`
    through that loop's terminal (`_Terminal`), each read on a thread of its own while the loop
    goes on, one at a time in the order asked. The first Ctrl-C at one ends it and sets `stop`
    before the prompt's answer fails, and once `stop` is set no prompt shows, so one Ctrl-C ends
    the prompts of every settle of the run. Off the main thread it changes nothing."""
    global _terminal
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    loop = asyncio.get_running_loop()
    if _terminal is None or _terminal.loop is not loop:
        _terminal = _Terminal(loop)
    on_the_loop = _terminal

    def show(answer: concurrent.futures.Future[str], prompt: str) -> None:
        if stop.is_set():
            raise StoppedError("the run stopped before its credential prompt showed")
        loop.call_soon_threadsafe(on_the_loop.ask, _Asked(answer, prompt, stop))

    on_the_loop.open_block()
    token = _shown_by.set(show)
    try:
        yield
    finally:
        _shown_by.reset(token)
        on_the_loop.close_block()


class _Waiter:
    """A thread that waits for work it handed to a thread of its own (`run_while_waiting`): the
    prompts of that work's requests show on it while it waits (`wait`), under its own handling of
    Ctrl-C, as they would had the work run there."""

    def __init__(self) -> None:
        self._asked: queue.SimpleQueue[tuple[concurrent.futures.Future[str], str] | None] = (
            queue.SimpleQueue()
        )
        self._answers: _Answers = _Answers()

    def _show(self, answer: concurrent.futures.Future[str], prompt: str) -> None:
        self._answers.hold(answer)
        self._asked.put((answer, prompt))

    def run[T](self, work: Callable[[], T]) -> T:
        token = _shown_by.set(self._show)
        try:
            return work()
        finally:
            _shown_by.reset(token)

    def wait[T](self, done: concurrent.futures.Future[T]) -> T:
        done.add_done_callback(lambda _done: self._asked.put(None))
        while (asked := self._asked.get()) is not None:
            prompt_for(*asked)
        return done.result()

    def end(self) -> None:
        self._answers.end()


def run_while_waiting[T](work: Callable[[], T]) -> T:
    """What `work` gives, run on a thread of its own while this thread waits for it and shows the
    prompts of its requests meanwhile (`_Waiter`). Once the wait ends, however it ends, this
    thread shows no more of them: each one asked is given up, so the work's requests wait for
    none this thread no longer reads, and the work is then waited for to its end."""
    waiter = _Waiter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        try:
            return waiter.wait(pool.submit(waiter.run, work))
        finally:
            waiter.end()
