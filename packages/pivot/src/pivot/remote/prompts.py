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

Ctrl-C reaches only the main thread. There `getpass` restores the terminal's echo as the interrupt
ends the prompt. Under `asyncio.run` the first Ctrl-C only cancels the main task while
`getpass`'s read goes on, and the second ends the prompt; under a handler that raises at once,
such as a worker's, the first ends it. A run's settle prompt is read by Pivot's own reader
(`_typed`), which waits on the terminal and on wakes. The first Ctrl-C at the main thread only
writes one: its handler takes no lock, as the main thread may hold any. The reader, or the loop
where no reader waits on the terminal, then stops the run, its stop set before the answer
fails, and ends the prompt with echo restored; no later prompt of that run shows. A prompt on
any other thread gets no Ctrl-C: echo comes back once the user presses Enter where the process
waits for that thread, and stays off where the process ends at a prompt on a daemon thread."""

from __future__ import annotations

import asyncio
import codecs
import collections
import concurrent.futures
import contextlib
import contextvars
import dataclasses
import getpass
import io
import locale
import os
import queue
import select
import signal
import termios
import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import types
    from collections.abc import Callable, Iterator

_NO_CODE = "the MFA prompt ended with no code"
_GIVEN_UP = "the request that needs an MFA code was given up"

# The flags `getpass` turns the terminal's echo off and back on with
_ECHO_FLAGS: int = termios.TCSAFLUSH | getattr(termios, "TCSASOFT", 0)

# How long the end of a run's last settle waits for the reader of a prompt it gave up to turn
# the terminal's echo back on: past it, the terminal itself holds the reader (its output stopped)
_ECHO_BACK_S = 5.0

# How often the reader also tries a read that does not wait: some terminals (gVisor's) never show
# the end of input (Ctrl-D) as ready to read, which a read still returns
_READ_RETRY_S = 0.2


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


def prompt_for(answer: concurrent.futures.Future[str], prompt: str) -> None:
    """On the thread that shows the prompt: give `answer` the code `getpass` reads for `prompt`;
    where the prompt fails, fail `answer` with why; where an interrupt ends the prompt, or lands
    as it returns before its code reached `answer`, fail `answer` as stopped and let the interrupt
    go on there, so the request goes on though nothing ends its asking. What settled `answer`
    first, its request given up while the prompt read included, stands."""
    if not answer.set_running_or_notify_cancel():
        return
    try:
        try:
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


class _NoTerminalError(Exception):
    """No terminal whose echo Pivot's reader can turn off: `/dev/tty` does not open, or its
    attributes cannot be read or set."""


class _InterruptError(Exception):
    """A Ctrl-C at the main thread woke the reader of a run's prompt (`_Terminal._interrupted`)."""


class _Wake:
    """A pipe whose read end (`fd`) a prompt's reader waits on beside the terminal: readable once
    `set`, from any thread, until the reader closes it."""

    def __init__(self) -> None:
        read, write = os.pipe()
        self.fd: int = read
        self._write: int = write
        self._lock: threading.Lock = threading.Lock()

    def set(self, _answer: object = None) -> None:
        with self._lock:
            if self._write >= 0:
                os.close(self._write)
                self._write = -1

    def close(self) -> None:
        self.set()
        os.close(self.fd)


def _drained(fd: int) -> bool:
    """Whether `fd`, the non-blocking read end of a pipe, held a byte; it holds none after."""
    drained = False
    with contextlib.suppress(BlockingIOError):
        while os.read(fd, 64):
            drained = True
    return drained


def _written(fd: int, data: bytes) -> None:
    """Write all of `data` to `fd`."""
    while data:
        data = data[os.write(fd, data) :]


def _line(tty: int, woken: int, interrupts: int, encoding: str) -> str:
    """The line typed at `tty`, as `getpass` reads it through a text file there: its end of line
    dropped, a last line that the end of input ends kept, `EOFError` at the end of input before
    any text; whatever was typed, `StoppedError` once `woken` is readable and `_InterruptError`
    once this reader takes a Ctrl-C's byte from `interrupts`."""
    decoder = io.IncrementalNewlineDecoder(codecs.getincrementaldecoder(encoding)(), translate=True)
    text = ""
    os.set_blocking(tty, False)
    try:
        while True:
            ready, _, _ = select.select([tty, woken, interrupts], [], [], _READ_RETRY_S)
            if woken in ready:
                raise StoppedError(_NO_CODE)
            if interrupts in ready and _drained(interrupts):
                raise _InterruptError
            try:
                read = os.read(tty, 1024)
            except BlockingIOError:
                continue
            text += decoder.decode(read, final=not read)
            line, end, _ = text.partition("\n")
            if end:
                return line
            if not read:
                if not text:
                    raise EOFError
                return text
    finally:
        os.set_blocking(tty, True)


def _typed(prompt: str, woken: int, interrupts: int) -> str:
    """The code typed at the terminal for `prompt`, read as `getpass` reads it there and with the
    bytes it shows: echo off with the flags `getpass` gives, the prompt, the line read
    (`_line`, which `woken` and `interrupts` end), echo back on however the read ends, and the
    end of the line once a code was read. `_NoTerminalError` where there is no terminal to read
    it from so."""
    try:
        tty = os.open("/dev/tty", os.O_RDWR | os.O_NOCTTY)
    except OSError as error:
        raise _NoTerminalError from error
    try:
        try:
            echoed = termios.tcgetattr(tty)
            quiet = echoed[:]
            quiet[3] &= ~termios.ECHO
            termios.tcsetattr(tty, _ECHO_FLAGS, quiet)
        except termios.error as error:
            raise _NoTerminalError from error
        try:
            encoding = locale.getpreferredencoding(False)
            _written(tty, prompt.encode(encoding, "replace"))
            code = _line(tty, woken, interrupts, encoding)
        finally:
            termios.tcsetattr(tty, _ECHO_FLAGS, echoed)
        _written(tty, b"\n")
        return code
    finally:
        os.close(tty)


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
    terminal's (`_interrupted`), which only writes a byte to a pipe: the reader, or the loop
    where it takes the byte first (`_interrupt_landed`), then stops the run. Its state is the
    main thread's: a reader hands the end of its read to the loop."""

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop: asyncio.AbstractEventLoop = loop
        # The `on_the_main_loop` blocks open on the loop
        self._blocks: int = 0
        self._waiting: collections.deque[_Asked] = collections.deque()
        self._reading: _Asked | None = None
        self._program: Callable[[int, types.FrameType | None], object] | None = None
        # One bound method, so that the handler standing can be told for this terminal's
        self._handler: Callable[[int, types.FrameType | None], None] = self._interrupted
        # The ends of the pipe of Ctrl-Cs while blocks are open (`open_block`), -1 while closed
        self._ctrl_c_read: int = -1
        self._ctrl_c_write: int = -1

    def open_block(self) -> None:
        """On the loop, as an `on_the_main_loop` block opens: at the first, the pipe of Ctrl-Cs
        opens, both ends non-blocking, and the loop watches it (`_interrupt_landed`)."""
        self._blocks += 1
        if self._blocks > 1:
            return
        read, write = os.pipe()
        os.set_blocking(read, False)
        os.set_blocking(write, False)
        self._ctrl_c_read, self._ctrl_c_write = read, write
        self.loop.add_reader(read, self._interrupt_landed)

    def close_block(self) -> None:
        """On the loop, as an `on_the_main_loop` block ends: after the last, a Ctrl-C still in
        the pipe stops its run (`_interrupt_landed`), each prompt still held is given up, the
        program's SIGINT handler stands again, the reader of the prompt that read turned echo
        back on, within `_ECHO_BACK_S`, before the run goes on (the process may end next, and a
        daemon thread stopped mid-read leaves echo off), and the pipe closes."""
        self._blocks -= 1
        if self._blocks:
            return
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
        wanted, its reader waiting on a descriptor of its own of the pipe of Ctrl-Cs; with none,
        the program's SIGINT handler stands again."""
        while self._waiting:
            asked = self._waiting.popleft()
            if asked.stop.is_set():
                _given_up(asked.answer)
                continue
            if not asked.answer.set_running_or_notify_cancel():
                continue
            self._take_the_interrupt()
            interrupts = os.dup(self._ctrl_c_read)
            # A daemon, so that the process's end waits for no `getpass` reading with no terminal
            reader = threading.Thread(
                target=self._read, args=(asked, interrupts), name="pivot-mfa-prompt", daemon=True
            )
            self._reading = asked
            try:
                reader.start()
            except RuntimeError as error:
                self._reading = None
                os.close(interrupts)
                _settled(asked.answer, error)
                continue
            return
        self._give_back_the_interrupt()

    def _read(self, asked: _Asked, interrupts: int) -> None:
        """On the reader's own thread: give `asked`'s answer the code typed for its prompt
        (`_typed`, which the answer's settle elsewhere ends), or the error that ended the read,
        then close `interrupts` and hand the read's end to the loop. A Ctrl-C this reader takes
        from `interrupts` stops the run: its stop is set before its answer fails, so a row read
        that failure ends sees the stop (`run_cache.fetch_row`), and the loop gives up the
        prompts of the run asked behind it as the read's end reaches it (`_next`). With no
        terminal, `getpass` reads the code, and nothing wakes it: a stop gives the answer up
        without it (`_interrupt_landed`), and it ends at the end of its input or of the
        process."""
        wake = _Wake()
        asked.answer.add_done_callback(wake.set)
        try:
            if not asked.answer.done():
                try:
                    code = _typed(asked.prompt, wake.fd, interrupts)
                except _NoTerminalError:
                    asked.released.set()
                    code = getpass.getpass(asked.prompt)
                _settled(asked.answer, code)
        except _InterruptError:
            asked.stop.set()
            _settled(asked.answer, StoppedError(_NO_CODE))
        except BaseException as error:  # noqa: BLE001 - the answer takes what ended its read
            _settled(asked.answer, error)
        finally:
            asked.released.set()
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
        reader of the prompt (`_read`) or the loop (`_interrupt_landed`), whichever takes it
        first, to stop the run, and the program's handler takes the Ctrl-C as at no prompt
        (asyncio's runner cancels its main task)."""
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
        given up, the one that reads ending with echo restored (`_typed`)."""
        if not _drained(self._ctrl_c_read):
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
    terminal = _terminal

    def show(answer: concurrent.futures.Future[str], prompt: str) -> None:
        if stop.is_set():
            raise StoppedError("the run stopped before its MFA prompt showed")
        loop.call_soon_threadsafe(terminal.ask, _Asked(answer, prompt, stop))

    terminal.open_block()
    token = _shown_by.set(show)
    try:
        yield
    finally:
        _shown_by.reset(token)
        terminal.close_block()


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
