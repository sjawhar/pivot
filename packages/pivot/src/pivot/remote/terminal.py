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

type _Step = Callable[[int], list[bytes]]
"""What a terminal gives after a wait that showed `poll`'s events for it: the bytes of each
canonical read it holds, `b""` at the end of input, none where it holds no read."""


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
    and reprint (`^R`) among them. Linux's NUL that ends a line where `VEOL` is 0 is no end here, a
    disabled character being no key. Two differences stay, as the line discipline takes these keys
    before the reader sees them: a literal next before a signal or flow-control key (`^C`, `^\\`,
    `^Z`, `^S`, `^Q`) does not make it text, and applies to the key after it instead; and word
    erase is Linux's, where macOS's erases a word that blanks delimit."""

    def __init__(self, attributes: list[Any], disabled: int) -> None:
        extended = bool(attributes[3] & termios.IEXTEN)

        def key(index: int, on: bool = True) -> int | None:
            typed: int = attributes[6][index][0]
            return typed if on and typed != disabled else None

        self._erase: int | None = key(termios.VERASE)
        self._word_erase: int | None = key(termios.VWERASE, extended)
        self._kill: int | None = key(termios.VKILL)
        self._literal_next: int | None = key(termios.VLNEXT, extended)
        self._eof: int | None = key(termios.VEOF)
        self._ends: frozenset[int] = frozenset(
            end
            for end in (ord("\n"), key(termios.VEOL), key(termios.VEOL2, extended))
            if end is not None
        )
        self._utf8: bool = bool(attributes[0] & getattr(termios, "IUTF8", 0))
        self._line: bytearray = bytearray()
        self._literal: bool = False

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


def _canonical(tty: int) -> _Step:
    """The step of a terminal descriptor with a description of its own, which reads in canonical
    mode: the descriptor made non-blocking, which leaves no other's mode changed and needs no
    restoring, as the read's end closes it, and read after each wait. A hangup ends the input
    where the terminal shows it, which gVisor's never does."""
    os.set_blocking(tty, False)

    def read(_shown: int) -> list[bytes]:
        try:
            return [os.read(tty, 1024)]
        except BlockingIOError:
            return []

    return read


def _non_canonical(tty: int, echoed: list[Any], quiet: list[Any]) -> _Step:
    """The step of stdin's own descriptor, whose description stdout and stderr may share, so it
    keeps its blocking mode, as a non-blocking stdout fails a write the terminal is slow to take:
    `quiet`, the attributes the read sets, made non-canonical, where the end of input is a byte
    held like any other and the reader edits the line (`_Editing`, from the attributes `echoed`).
    It reads once the terminal holds input (`FIONREAD`), as gVisor ignores `VMIN` and `VTIME` and
    a read there waits for a byte, or once `poll` shows it hung up, which ends the input. A hangup
    is not seen where `poll` cannot wait on the terminal (macOS) or never shows it (gVisor): the
    read then waits for its wake, which a run's stop sets, or a Ctrl-C, as a process on this
    route, which mostly has no controlling terminal, gets no SIGHUP from it."""
    disabled = os.fpathconf(tty, "PC_VDISABLE")
    editing = _Editing(echoed, disabled)
    # VMIN and VTIME are set whatever a program left in them, so a read returns with what the
    # terminal holds. macOS's line discipline takes a literal next even in non-canonical mode,
    # which would hide it from the reader's editing
    quiet[3] &= ~termios.ICANON
    quiet[6][termios.VMIN] = 0
    quiet[6][termios.VTIME] = 0
    quiet[6][termios.VLNEXT] = disabled

    def read(shown: int) -> list[bytes]:
        if shown & select.POLLHUP:
            typed = os.read(tty, 1024)
            return editing.reads(typed) if typed else [b""]
        if _held(tty):
            return editing.reads(os.read(tty, 1024))
        return []

    return read


def _line(tty: int, woken: int, interrupts: int, encoding: str, step: _Step) -> str:
    """The line typed at `tty`, as `getpass` reads it through a text file there: its end of line
    dropped, a last line that the end of input ends kept, `EOFError` at the end of input before
    any text; whatever was typed, `WokenError` once `woken` is readable and `CtrlCError` once
    this reader takes a Ctrl-C's byte from `interrupts`. `poll` waits on any descriptor, where
    `select` refuses one numbered 1024 or above, but it may not show the terminal's input
    (`_READ_RETRY_MS`), so after each wait the reader takes what the terminal gives (`step`)."""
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
        for read in step(shown):
            text += decoder.decode(read, final=not read)
            line, end, _ = text.partition("\n")
            if end:
                return line
            if not read:
                if not text:
                    raise EOFError
                return text


@contextlib.contextmanager
def _opened() -> Iterator[_Opened]:
    """The terminal `getpass` reads at, closed as the block ends where it was opened anew:
    `/dev/tty`, written to directly; else the terminal on stdin (`_at_stdin`). `NoTerminalError`
    where no `/dev/tty` opens and stdin is no terminal."""
    try:
        tty = os.open("/dev/tty", os.O_RDWR | os.O_NOCTTY)
    except OSError:
        tty = None
    if tty is None:
        with _at_stdin() as at_stdin:
            yield at_stdin
        return
    encoding = locale.getpreferredencoding(False)
    try:
        yield tty, lambda text: _written(tty, text.encode(encoding, "replace")), True
    finally:
        os.close(tty)


@contextlib.contextmanager
def _at_stdin() -> Iterator[_Opened]:
    """The terminal on stdin, with text on stderr, opened anew by its name and closed as the block
    ends, or stdin's own descriptor, which `getpass` reads there, where it does not open so (no
    name is found for it, the open is refused, no descriptor is left). `NoTerminalError` where
    stdin is no terminal."""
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
        named = os.open(os.ttyname(stdin), os.O_RDWR | os.O_NOCTTY)
    except OSError:
        named = None
    if named is None:
        yield stdin, on_stderr, False
        return
    try:
        yield named, on_stderr, True
    finally:
        os.close(named)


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
    try:
        os.close(os.open("/dev/tty", os.O_RDWR | os.O_NOCTTY))
    except OSError:
        pass
    else:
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
    """`prompt` read at `tty` as `getpass` reads it there, `own` where its descriptor has a
    description of its own (`_canonical`, else `_non_canonical`): echo off with the flags
    `getpass` gives, set, as `getpass` sets it, inside the block whose end puts the terminal's
    attributes back as they were, so an interrupt that lands as they are set leaves none changed;
    the prompt, the line read (`_line`, which `woken` and `interrupts` end), and the end of the
    line once a code was read. `NoTerminalError` where the terminal's attributes cannot be read or
    set, which leaves them as they were."""
    try:
        echoed = termios.tcgetattr(tty)
    except termios.error as error:
        raise NoTerminalError from error
    # A list of special characters of its own, so `echoed` keeps the terminal's
    quiet = [*echoed[:6], echoed[6][:]]
    quiet[3] &= ~termios.ECHO
    step = _canonical(tty) if own else _non_canonical(tty, echoed, quiet)
    changed = True
    try:
        try:
            termios.tcsetattr(tty, _ECHO_FLAGS, quiet)
        except termios.error as error:
            changed = False
            raise NoTerminalError from error
        show(prompt)
        code = _line(tty, woken, interrupts, locale.getpreferredencoding(False), step)
    finally:
        if changed:
            termios.tcsetattr(tty, _ECHO_FLAGS, echoed)
    show("\n")
    return code
