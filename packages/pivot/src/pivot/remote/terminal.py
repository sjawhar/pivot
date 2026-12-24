"""A credential code read at the process's terminal as `getpass` reads it there, with the bytes it
shows, but ended at once by a wake (`read_code`): the reader of a run's credential prompts
(`prompts.on_the_main_loop`), which a Ctrl-C at the main thread or the answer's settle elsewhere
ends with echo restored. It knows nothing of remotes."""

from __future__ import annotations

import codecs
import contextlib
import io
import locale
import os
import select
import sys
import termios
import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

# The flags `getpass` turns the terminal's echo off and back on with
_ECHO_FLAGS: int = termios.TCSAFLUSH | getattr(termios, "TCSASOFT", 0)

# How often the reader also tries a read that does not wait: some terminals never show the end of
# input (Ctrl-D) as ready to read, which a read still returns (gVisor's), and macOS's `poll`
# cannot wait on a terminal at all
_READ_RETRY_MS = 200


class NoTerminalError(Exception):
    """No terminal whose echo the reader can turn off: no `/dev/tty` opens and stdin is no
    terminal, or the terminal's attributes cannot be read or set."""


class WokenError(Exception):
    """The reader's wake became readable: what it reads for was settled elsewhere."""


class CtrlCError(Exception):
    """The reader took a Ctrl-C's byte from its pipe of Ctrl-Cs."""


class Wake:
    """A pipe whose read end (`fd`) the reader waits on beside the terminal: readable once `set`,
    from any thread, until the reader closes it."""

    def __init__(self) -> None:
        read, write = os.pipe()
        self.fd: int = read
        self._write: int = write
        self._lock: threading.Lock = threading.Lock()

    def set(self, _settled: object = None) -> None:
        with self._lock:
            if self._write >= 0:
                os.close(self._write)
                self._write = -1

    def close(self) -> None:
        self.set()
        os.close(self.fd)


def drained(fd: int) -> bool:
    """Whether `fd`, the non-blocking read end of a pipe, held a byte; it holds none after."""
    took = False
    with contextlib.suppress(BlockingIOError):
        while os.read(fd, 64):
            took = True
    return took


def _written(fd: int, data: bytes) -> None:
    """Write all of `data` to `fd`."""
    while data:
        data = data[os.write(fd, data) :]


def _line(tty: int, woken: int, interrupts: int, encoding: str, own: bool) -> str:
    """The line typed at `tty`, as `getpass` reads it through a text file there: its end of line
    dropped, a last line that the end of input ends kept, `EOFError` at the end of input before
    any text; whatever was typed, `WokenError` once `woken` is readable and `CtrlCError` once
    this reader takes a Ctrl-C's byte from `interrupts`. `poll` waits on any descriptor, where
    `select` refuses one numbered 1024 or above. A descriptor `own` to the reader (with a
    description of its own) is made non-blocking and read after each wait, at the latest each
    `_READ_RETRY_MS`. Stdin's own descriptor, whose description stdout and stderr may share,
    keeps its blocking mode, as a non-blocking stdout fails a write the terminal is slow to
    take: it is read only once `poll` shows it readable or cannot wait on it, where the read
    then waits for a line, as `getpass`'s does."""
    decoder = io.IncrementalNewlineDecoder(codecs.getincrementaldecoder(encoding)(), translate=True)
    text = ""
    waiting = select.poll()
    for fd in (tty, woken, interrupts):
        waiting.register(fd, select.POLLIN)
    if own:
        os.set_blocking(tty, False)
    try:
        while True:
            ready = dict(waiting.poll(_READ_RETRY_MS))
            if woken in ready:
                raise WokenError
            if interrupts in ready:
                if drained(interrupts):
                    raise CtrlCError
                # The loop took the byte first, and so settles what this reads for, or the
                # pipe closed: no Ctrl-C comes from it again
                waiting.unregister(interrupts)
            shown = ready.get(tty, 0)
            if not own and not shown:
                continue
            if own and shown & select.POLLNVAL:
                waiting.unregister(tty)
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
        if own:
            os.set_blocking(tty, True)


def _opened() -> tuple[int, Callable[[str], None], bool]:
    """The terminal `getpass` reads at, how to show text as `getpass` shows it there, and whether
    its descriptor has a description of its own: `/dev/tty`, opened anew and written to directly;
    else the terminal on stdin, with text on stderr, opened anew by its name, or stdin's own
    descriptor, which `getpass` reads there, where it does not open so (no name is found for it,
    the open is refused, no descriptor is left). `NoTerminalError` where no `/dev/tty` opens and
    stdin is no terminal."""
    try:
        tty = os.open("/dev/tty", os.O_RDWR | os.O_NOCTTY)
    except OSError:
        pass
    else:
        encoding = locale.getpreferredencoding(False)
        return tty, lambda text: _written(tty, text.encode(encoding, "replace")), True
    try:
        stdin = sys.stdin.fileno()
    except (AttributeError, ValueError, OSError) as error:
        raise NoTerminalError from error
    if not os.isatty(stdin):
        raise NoTerminalError

    def on_stderr(text: str) -> None:
        sys.stderr.write(text)
        sys.stderr.flush()

    try:
        return os.open(os.ttyname(stdin), os.O_RDWR | os.O_NOCTTY), on_stderr, True
    except OSError:
        return stdin, on_stderr, False


def read_code(prompt: str, woken: int, interrupts: int) -> str:
    """The code typed at the terminal for `prompt` (`_opened`), read as `getpass` reads it there
    and with the bytes it shows: echo off with the flags `getpass` gives, the prompt, the line
    read (`_line`, which `woken` and `interrupts` end), echo back on however the read ends, and
    the end of the line once a code was read. `NoTerminalError` where there is no terminal to
    read it from so."""
    tty, show, own = _opened()
    try:
        try:
            echoed = termios.tcgetattr(tty)
            quiet = echoed[:]
            quiet[3] &= ~termios.ECHO
            termios.tcsetattr(tty, _ECHO_FLAGS, quiet)
        except termios.error as error:
            raise NoTerminalError from error
        try:
            show(prompt)
            code = _line(tty, woken, interrupts, locale.getpreferredencoding(False), own)
        finally:
            termios.tcsetattr(tty, _ECHO_FLAGS, echoed)
        show("\n")
        return code
    finally:
        if own:
            os.close(tty)
