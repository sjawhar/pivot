"""A credential code read at the process's terminal as `getpass` reads it there, with the bytes it
shows, but ended at once by a wake (`read_code`), whichever terminal it reads and whatever that
terminal's `poll` shows: the reader of a run's credential prompts (`prompts.on_the_main_loop`),
which a Ctrl-C at the main thread or the answer's settle elsewhere ends with echo restored, and of
every other prompt where `getpass` would read stdin's terminal (`read_code_at_stdin`). It knows
nothing of remotes."""

from __future__ import annotations

import codecs
import contextlib
import fcntl
import functools
import io
import locale
import os
import select
import struct
import sys
import termios
import threading
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

# The flags `getpass` turns the terminal's echo off and back on with
_ECHO_FLAGS: int = termios.TCSAFLUSH | getattr(termios, "TCSASOFT", 0)

# The longest the reader waits before it looks at the terminal again, whatever `poll` showed:
# gVisor's terminal never shows the end of input (Ctrl-D) on a canonical line as ready to read,
# though a read returns it, and macOS's `poll` cannot wait on a terminal at all
_READ_RETRY_MS = 200

type _Opened = tuple[int, Callable[[str], None], bool]
"""A terminal's descriptor, how to show text as `getpass` shows it there, and whether the
descriptor has a description of its own."""

type _Read = Callable[[int, int], list[bytes]]
"""What the terminal at a descriptor gives after a wait that showed `poll`'s events for it: the
bytes of each canonical read it holds, `b""` at the end of input, none where it holds no read."""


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


def _held(fd: int) -> int:
    """How many bytes the terminal at `fd` holds for a read (`FIONREAD`)."""
    (held,) = struct.unpack("i", fcntl.ioctl(fd, termios.FIONREAD, struct.pack("i", 0)))
    return held


class _Editing:
    """A canonical read's line editing, done by a reader that reads the terminal in non-canonical
    mode, from the terminal's attributes in canonical mode (`attributes`, as `termios.tcgetattr`
    gives them) and the value that disables a special character (`disabled`, `_POSIX_VDISABLE`),
    which then is no key, as Linux's line discipline edits a canonical read. Erase takes one
    character (with `IUTF8`, a UTF-8 lead byte and its continuation bytes), word erase a word,
    kill the line; the key after a literal next is text; `VEOL` and `VEOL2` end a line as `\\n`
    does; word erase, literal next and `VEOL2` are keys only with `IEXTEN`; none reaches into text
    a read already returned. Keys of no canonical read's editing are text: macOS's status (`^T`)
    and reprint (`^R`) among them. Two differences stay, as the line discipline takes these keys
    before the reader sees them: a literal next before a signal or flow-control key (`^C`, `^\\`,
    `^Z`, `^S`, `^Q`) does not make it text, and applies to the key after it instead; and word
    erase is Linux's, where macOS's erases a word that blanks delimit."""

    def __init__(self, attributes: list[Any], disabled: int) -> None:
        extended = bool(attributes[3] & termios.IEXTEN)
        self._erase: int | None = _key(attributes, termios.VERASE, disabled)
        self._word_erase: int | None = _key(attributes, termios.VWERASE, disabled, extended)
        self._kill: int | None = _key(attributes, termios.VKILL, disabled)
        self._literal_next: int | None = _key(attributes, termios.VLNEXT, disabled, extended)
        self._eof: int | None = _key(attributes, termios.VEOF, disabled)
        self._ends: frozenset[int] = frozenset(
            end
            for end in (
                ord("\n"),
                _key(attributes, termios.VEOL, disabled),
                _key(attributes, termios.VEOL2, disabled, extended),
            )
            if end is not None
        )
        self._utf8: bool = bool(attributes[0] & getattr(termios, "IUTF8", 0))
        self._line: bytearray = bytearray()
        self._literal: bool = False

    def read(self, tty: int, shown: int) -> list[bytes]:
        """What stdin's own descriptor `tty`, its terminal non-canonical (`_read_at`), gives after a
        wait that showed `poll`'s events `shown` for it, edited (`reads`): read once the terminal
        holds input (`FIONREAD`), as gVisor ignores `VMIN` and `VTIME` and a read there waits for
        a byte, or once `poll` shows it hung up, which ends the input."""
        if shown & select.POLLHUP:
            typed = os.read(tty, 1024)
            return self.reads(typed) if typed else [b""]
        if _held(tty):
            return self.reads(os.read(tty, 1024))
        return []

    def reads(self, typed: bytes) -> list[bytes]:
        """What each canonical read that the bytes `typed` end would return: a line with its end
        (`\\n`, `VEOL`, `VEOL2`), the text that the end of input (`VEOF`) hands on, or `b""` for
        the end of input on an empty line."""
        ended = list[bytes]()
        for typed_key in typed:
            if self._literal:
                self._literal = False
                self._line.append(typed_key)
            elif typed_key == self._erase:
                self._erased(word=False)
            elif typed_key == self._word_erase:
                self._erased(word=True)
            elif typed_key == self._kill:
                self._line.clear()
            elif typed_key == self._literal_next:
                self._literal = True
            elif typed_key == self._eof:
                ended.append(bytes(self._line))
                self._line.clear()
            elif typed_key in self._ends:
                self._line.append(typed_key)
                ended.append(bytes(self._line))
                self._line.clear()
            else:
                self._line.append(typed_key)
        return ended

    def _erased(self, word: bool) -> None:
        """The line without its last character, or with `word` without its last run of letters,
        digits and `_` and what follows that run; a continuation byte with no lead byte before
        it is left, as Linux leaves it."""
        seen = False
        while self._line:
            start = len(self._line) - 1
            while self._utf8 and start > 0 and self._line[start] & 0xC0 == 0x80:
                start -= 1
            last = self._line[start]
            if self._utf8 and last & 0xC0 == 0x80:
                return
            if word:
                # Linux's letters and digits past ASCII are Latin-1's from 0xC0, not 0x80-0xBF
                if (last < 0x80 or last >= 0xC0) and chr(last).isalnum() or last == ord("_"):
                    seen = True
                elif seen:
                    return
            del self._line[start:]
            if not word:
                return


def _key(attributes: list[Any], index: int, disabled: int, on: bool = True) -> int | None:
    """The special character `index` of the terminal's attributes `attributes`, None where it is
    disabled (`disabled`) or not `on`."""
    typed: int = attributes[6][index][0]
    return typed if on and typed != disabled else None


def _read_canonical(tty: int, _shown: int) -> list[bytes]:
    """What a terminal descriptor with a description of its own, which reads in canonical mode,
    gives after a wait: a read made non-blocking for itself alone, which leaves no other's mode
    changed, so the prompt and its end of line are written blocking and wait, as `getpass`'s do,
    for a terminal that takes no output for a while (after Ctrl-S, or with its queue full). A
    hangup ends the input where the terminal shows it, which gVisor's never does."""
    os.set_blocking(tty, False)
    try:
        return [os.read(tty, 1024)]
    except BlockingIOError:
        return []
    finally:
        os.set_blocking(tty, True)


def _line(tty: int, woken: int, interrupts: int, encoding: str, read: _Read) -> str:
    """The line typed at `tty`, as `getpass` reads it through a text file there: its end of line
    dropped, a last line that the end of input ends kept, `EOFError` at the end of input before
    any text; whatever was typed, `WokenError` once `woken` is readable and `CtrlCError` once
    this reader takes a Ctrl-C's byte from `interrupts`. `poll` waits on any descriptor, where
    `select` refuses one numbered 1024 or above, but it may not show the terminal's input
    (`_READ_RETRY_MS`), so after each wait the reader takes what the terminal gives (`read`)."""
    decoder = io.IncrementalNewlineDecoder(codecs.getincrementaldecoder(encoding)(), translate=True)
    text = ""
    waiting = select.poll()
    for fd in (tty, woken, interrupts):
        waiting.register(fd, select.POLLIN)
    while True:
        ready = dict(waiting.poll(_READ_RETRY_MS))
        if woken in ready:
            raise WokenError
        if interrupts in ready:
            if drained(interrupts):
                raise CtrlCError
            # The loop took the byte first, and so settles what this reads for, or the pipe
            # closed: no Ctrl-C comes from it again
            waiting.unregister(interrupts)
        shown = ready.get(tty, 0)
        if shown & select.POLLNVAL:
            waiting.unregister(tty)
        for chunk in read(tty, shown):
            text += decoder.decode(chunk, final=not chunk)
            line, end, _ = text.partition("\n")
            if end:
                return line
            if not chunk:
                if not text:
                    raise EOFError
                return text


def _on_stderr(text: str) -> None:
    """`text` shown on stderr, as `getpass` shows it where it reads stdin's terminal."""
    sys.stderr.write(text)
    sys.stderr.flush()


def _on_terminal(tty: int, encoding: str, text: str) -> None:
    """`text` shown at the terminal `tty` in `encoding`, as `getpass` shows it at `/dev/tty`."""
    _written(tty, text.encode(encoding, "replace"))


@contextlib.contextmanager
def _open(path: str | None) -> Iterator[int | None]:
    """The terminal at `path` opened anew for reading and writing, as `getpass` opens `/dev/tty`,
    or None where there is no `path` or it does not open; closed as the block ends, however it
    ends, but for an interrupt that lands as the open itself returns, before its descriptor is
    held, which this code cannot close."""
    tty = None
    try:
        if path is not None:
            with contextlib.suppress(OSError):
                tty = os.open(path, os.O_RDWR | os.O_NOCTTY)
        yield tty
    finally:
        if tty is not None:
            os.close(tty)


@contextlib.contextmanager
def _opened() -> Iterator[_Opened]:
    """The terminal `getpass` reads at: `/dev/tty`, opened anew (`_open`) and written to directly;
    else the terminal on stdin (`_at_stdin`). `NoTerminalError` where no `/dev/tty` opens and
    stdin is no terminal."""
    with _open("/dev/tty") as tty:
        if tty is None:
            with _at_stdin() as at_stdin:
                yield at_stdin
        else:
            encoding = locale.getpreferredencoding(False)
            yield tty, functools.partial(_on_terminal, tty, encoding), True


@contextlib.contextmanager
def _at_stdin() -> Iterator[_Opened]:
    """The terminal on stdin, with text on stderr, opened anew by its name (`_open`), or stdin's
    own descriptor, which `getpass` reads there, where it does not open so (no name is found for
    it, the open is refused, no descriptor is left). `NoTerminalError` where stdin is no
    terminal."""
    try:
        stdin = sys.stdin.fileno()
    except (AttributeError, ValueError, OSError) as error:
        raise NoTerminalError from error
    if not os.isatty(stdin):
        raise NoTerminalError
    try:
        opened = _open(os.ttyname(stdin))
    except OSError:
        opened = _open(None)
    with opened as named:
        yield (stdin, _on_stderr, False) if named is None else (named, _on_stderr, True)


def read_code(prompt: str, woken: int, interrupts: int) -> str:
    """The code typed at the terminal for `prompt` (`_opened`), read as `getpass` reads it there
    and with the bytes it shows (`_read_at`), which `woken` and `interrupts` end.
    `NoTerminalError` where there is no terminal to read it from so."""
    with _opened() as (tty, show, own):
        return _read_at(tty, show, own, prompt, woken, interrupts)


def read_code_at_stdin(prompt: str) -> str | None:
    """The code typed for `prompt` where `getpass` reads stdin's terminal (no `/dev/tty` opens and
    stdin is a terminal), read at the terminal and as a run's prompt reads it there (`read_code`),
    so a prompt that `getpass` would show reads the code a run's prompt reads: one typed on a
    description another program left non-blocking included, where `getpass` reading stdin ends
    with `EOFError` before any code, and that description's mode is left as it was. Nothing wakes
    it, as nothing wakes `getpass`: it ends at the end of its line or of its input, or where an
    interrupt raises out of its wait, the terminal's attributes back however it ends. None where
    `getpass` reads, and so reads elsewhere: through its fallback where stdin is no terminal,
    which opens nothing, at `/dev/tty`, which is opened to tell and closed again for `getpass` to
    open, or where the terminal's attributes cannot be read or set, as a run's prompt then falls
    back to `getpass` too."""
    try:
        if not os.isatty(sys.stdin.fileno()):
            return None
    except (AttributeError, ValueError, OSError):
        return None
    with _open("/dev/tty") as dev_tty:
        if dev_tty is not None:
            return None
    # Never readable while it reads: it serves as both the wake and the pipe of Ctrl-Cs
    never = Wake()
    try:
        with _at_stdin() as (tty, show, own):
            return _read_at(tty, show, own, prompt, never.fd, never.fd)
    except NoTerminalError:
        return None
    finally:
        never.close()


def _read_at(
    tty: int, show: Callable[[str], None], own: bool, prompt: str, woken: int, interrupts: int
) -> str:
    """`prompt` read at `tty` as `getpass` reads it there: echo off with the flags `getpass`
    gives, set, as `getpass` sets it, inside the block whose end puts the terminal's attributes
    back as they were, so an interrupt that lands as they are set leaves none changed; the prompt,
    the line read (`_line`, which `woken` and `interrupts` end), and the end of the line once a
    code was read. A descriptor with a description of its own (`own`) is read in canonical mode
    (`_read_canonical`). Stdin's own descriptor, whose description stdout and stderr may share,
    keeps its blocking mode, as a non-blocking stdout fails a write the terminal is slow to take:
    its terminal is made non-canonical, where the end of input is a byte held like any other and
    the reader edits the line (`_Editing.read`). A hangup is not seen there where `poll` cannot
    wait on the terminal (macOS) or never shows it (gVisor): the read then waits for its wake,
    which a run's stop sets, or for an interrupt that reaches the process, which a key typed at
    the terminal does not send where that terminal is not the process's controlling terminal, as
    on this route it mostly is not: a ^C typed there gives it neither a SIGINT nor a byte, and a
    hangup no SIGHUP. `NoTerminalError` where the terminal's attributes cannot be read or set,
    which leaves them as they were."""
    try:
        echoed = termios.tcgetattr(tty)
    except termios.error as error:
        raise NoTerminalError from error
    # A list of special characters of its own, so `echoed` keeps the terminal's
    quiet = [*echoed[:6], echoed[6][:]]
    quiet[3] &= ~termios.ECHO
    read: _Read
    if own:
        read = _read_canonical
    else:
        disabled = os.fpathconf(tty, "PC_VDISABLE")
        read = _Editing(echoed, disabled).read
        # VMIN and VTIME are set whatever a program left in them, so a read returns with what
        # the terminal holds. macOS's line discipline takes a literal next even in non-canonical
        # mode, which would hide it from the reader's editing
        quiet[3] &= ~termios.ICANON
        quiet[6][termios.VMIN] = 0
        quiet[6][termios.VTIME] = 0
        quiet[6][termios.VLNEXT] = disabled
    changed = True
    try:
        try:
            termios.tcsetattr(tty, _ECHO_FLAGS, quiet)
        except termios.error as error:
            changed = False
            raise NoTerminalError from error
        show(prompt)
        code = _line(tty, woken, interrupts, locale.getpreferredencoding(False), read)
    finally:
        if changed:
            termios.tcsetattr(tty, _ECHO_FLAGS, echoed)
    show("\n")
    return code
