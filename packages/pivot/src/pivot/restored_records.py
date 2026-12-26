import errno
import sys

# A child interpreter loads this module from its file before it imports filesystem modules, so it
# imports only the built-in `errno` and the already-held `sys`; importing typing would change
# what the child measures. Read as a static condition by the type checkers.
TYPE_CHECKING = False
if TYPE_CHECKING:
    import importlib.machinery
    import types
    from _thread import LockType, RLock
    from collections.abc import Callable, Iterator, Mapping

    from pivot import restored_archive, restored_load

_os = sys.modules["_frozen_importlib_external"]._os
_imp = sys.modules["_imp"]
# Every interpreter holds `_thread` from its start: the import system's bootstrap loads it.
_thread = sys.modules["_thread"]
_FILE = "f"
_EXTENSION = "e"
_DIGEST = "h"
_PAYLOADS = (_FILE, _EXTENSION, _DIGEST)
# The most a read of a pipe takes at once: what a pipe holds by default.
_CHUNK = 65536
# An object's xxhash64 digest in hex (`storage.cache.XXHASH64_HEX_LENGTH`), which this module
# cannot import: the whole of an ask a child makes, so a longer line is no ask.
_DIGEST_LENGTH = 16
# The line a child writes to stop waiting for the answer to its last ask (`serve`): no digest, so
# it is answered as failed in turn.
_CANCEL = b"-\n"
# The names of the parts of the ask field (`_ask_field`): the pairs of descriptors of a child's
# own asks and of those of the processes it starts, which it relays, and the time the answers to
# its own asks are due by.
_OWN = "own"
_RELAYED = "relayed"
_DUE = "due"
# What the parent writes on a child's asks to end its serve (`serve`) once the child ended: a
# newline that ends an ask the child left unfinished, then the empty line the serve ends at.
END = b"\n\n"
# How the line starts that names a child's own read that got no answer from its parent, with the
# file's path next: the field `slow_read` of its report (`RecordsBackend.failed_read`), and a line
# on its standard error for a child that ends with no report. The parent then takes no answer of
# that child (`view_finder.named_failure`), whatever its code did with the failed read.
UNANSWERED_READ = "Pivot's answer for the restored file "
# That line where the answer came past the ask's bound (`RecordsBackend.bound_asks`).
SLOW_READ = UNANSWERED_READ + "{} did not reach the interpreter in time"


def record(mode: int, payload: str = "", link: str = "", alias: bool = False) -> str:
    """The record of the entry the run's earlier writes leave at a path: its mode (0 for one they
    remove, below which only the paths with records of their own stand), for a file its payload,
    for a symlink its target, and whether it is a projection of a symlink's target in the cache,
    which the disk's own entry there replaces."""
    return f"m{mode:x}:{int(alias)}:{link.encode('utf-8', 'surrogateescape').hex()}:{payload}"


def file_payload(digest: str, location: str) -> str:
    """The payload of a restored file of object `digest`, whose bytes are read when an import
    reads them, from the cache's file of that object at `location`."""
    return f"{_FILE}{digest}:{location}"


def extension_payload(digest: str, copy: str) -> str:
    """The payload of a restored extension module of object `digest`, which a child creates from
    its private copy at `copy`; the parent makes the copy and removes it once the child ended."""
    return f"{_EXTENSION}{digest}:{copy}"


def digest_payload(digest: str) -> str:
    """The payload of a restored file of object `digest` that the cache lacks now: its bytes,
    which a download of the run publishes or a lock read stores, a child asks the parent for
    where a read of it needs them (`serve`), and fails to read where the parent has none."""
    return f"{_DIGEST}{digest}:"


def confirmation_key(value: str) -> str:
    """`record`'s `value` as a kept confirmation is keyed by it: a file's payload by its kind and
    its object's digest, which fixes the bytes a child reads, without where it reads them (the
    cache's file, or a private copy made for each check); every other field kept."""
    fields = value.split(":", 4)
    return ":".join(fields[:4]) if len(fields) == 5 else value


def fields(
    records: "Mapping[str, str]",
    ask: "tuple[int, int] | None",
    relayed: "tuple[int, int] | None" = None,
) -> list[str]:
    """The stdin section of `records`, by path: their count, then each path and its record, in
    sorted path order; then the ask field (`_ask_field`): the descriptors a child asks the parent
    for an object's bytes on and reads its answer from (`serve`), and those it passes on the asks
    of the processes it starts on (`RecordsBackend.relay`), each pair named, either left out
    where None."""
    section = [str(len(records))]
    for path in sorted(records):
        section.extend((path, records[path]))
    section.append(_ask_field(ask, relayed))
    return section


def asking(section: list[str], ask: "tuple[int, int] | None", due: float) -> list[str]:
    """The section `fields` gives, with `ask` as the descriptors to ask the parent for an
    object's bytes on (none where None), their answers due by `due` (`time.monotonic`,
    `RecordsBackend.bound_asks`), and none to relay asks on: its last field."""
    return [*section[:-1], _ask_field(ask, None, due)]


def _ask_field(
    ask: "tuple[int, int] | None", relayed: "tuple[int, int] | None", due: float | None = None
) -> str:
    pairs = ((_OWN, ask), (_RELAYED, relayed))
    parts = [f"{name}={pair[0]},{pair[1]}" for name, pair in pairs if pair is not None]
    if due is not None:
        parts.append(f"{_DUE}={due!r}")
    return ";".join(parts)


def _ask_parts(field: str) -> "tuple[dict[str, tuple[int, int]], float | None]":
    """The pairs of descriptors of the ask field `field` (`_ask_field`), by name, and the time
    the answers to the child's own asks are due by, None where it gives none."""
    pairs = dict[str, tuple[int, int]]()
    due = None
    for named in field.split(";") if field else ():
        name, _, value = named.partition("=")
        if name == _DUE:
            due = float(value)
        else:
            asks, answers = value.split(",")
            pairs[name] = (int(asks), int(answers))
    return pairs, due


def serve(asked: int, answer: int, bytes_of: "Callable[[str, Give], None]") -> None:
    """Answer each line a child writes on the descriptor `asked` on `answer`, one answer each, in
    their order (`_size_line`): an ask for the bytes of an object its records name by digest
    alone (`RecordsBackend.read_bytes`) with the bytes `bytes_of` gives that object, which it
    hands the `Give` it is given at once or once a read of its own ends; any other line, one
    that is no text included, as failed. A line that comes while the answer to the one before it
    is still to come ends that ask: it is answered as failed at once, its read going on apart. So
    a child stops waiting for an answer by writing another line (`_CANCEL`), and no ask waits for
    the read of an earlier one. Serve until the parent's end line (`END`) or the end of either
    pipe; then close both, so an ask still waiting fails."""
    asks = _Reader(asked)
    answers = _Answers(answer)
    try:
        while not answers.closed:
            try:
                line = asks.line(limit=_DIGEST_LENGTH)
            except ValueError:
                answers.next()(None)
                continue
            if not line:
                break
            bytes_of(line.decode(errors="replace"), answers.next())
    except OSError:
        # The asks cannot be read: no later one can be answered.
        return
    finally:
        answers.close()
        _os.close(asked)


class _Answers:
    """The answers `serve` writes on the descriptor `fd`, one for each line read, in their order,
    each written whole under one lock by the thread that has it; none once the pipe failed or
    `serve` ended."""

    def __init__(self, fd: int) -> None:
        self._fd: int = fd
        self._lock: LockType = _thread.allocate_lock()
        # The ask whose answer is still to be written, None where none is.
        self._due: Give | None = None
        self.closed: bool = False

    def next(self) -> "Give":
        """What gives the answer to the line just read; the answer to the one before it, where it
        is still to come, is written now, as failed."""
        give = Give(self)
        with self._lock:
            if self._due is not None:
                self._write(None)
            self._due = give
        return give

    def given(self, give: "Give", data: bytes | None) -> None:
        with self._lock:
            if self._due is give:
                self._due = None
                self._write(data)

    def due(self, give: "Give") -> bool:
        return self._due is give and not self.closed

    def _write(self, data: bytes | None) -> None:
        if self.closed:
            return
        try:
            _write(self._fd, _size_line(None) if data is None else _size_line(len(data)) + data)
        except OSError:
            # The child ended while it was answered.
            self.closed = True

    def close(self) -> None:
        with self._lock:
            self.closed = True
            _os.close(self._fd)


class Give:
    """What gives the answer to one ask `serve` read: called with the object's bytes, or None
    where none are, it writes them while the ask is still `due`, else nothing."""

    def __init__(self, answers: _Answers) -> None:
        self._answers: _Answers = answers

    def __call__(self, data: bytes | None) -> None:
        self._answers.given(self, data)

    @property
    def due(self) -> bool:
        """Whether the answer is still to be written: no later line ended the ask, and the serve
        goes on."""
        return self._answers.due(self)


def _write(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        view = view[_os.write(fd, view) :]


class _PastBoundError(TimeoutError):
    """An own ask's answer still to come at the ask's bound (`RecordsBackend.bound_asks`), apart
    from a `TimeoutError` the program's own code raises."""


def _unanswered(path: str, error: BaseException) -> str:
    """The line naming the read of the file at `path` that `error` left with no answer from the
    parent (`UNANSWERED_READ`): past its bound, or by what the error is (a program's signal
    handler's exception, a pipe that ends mid-answer), its type with its message on the same
    line, the type alone where it has none or its `__str__` raises, whatever it raises."""
    if isinstance(error, _PastBoundError):
        return SLOW_READ.format(path)
    try:
        message = " ".join(str(error).splitlines())
    except BaseException:  # noqa: BLE001 - program code, whose error would hide the read
        message = ""
    what = f"{type(error).__name__}: {message}" if message else type(error).__name__
    return f"{UNANSWERED_READ}{path} did not reach the interpreter ({what})"


def _say_apart(line: str) -> None:
    """Write `line` on standard error, on a line of its own whatever the program wrote there
    before, a path's undecodable bytes as they were and any other lone surrogate (an error's
    message may hold one) as its escape, both in one line too; a write the program's handling of
    its standard error refuses is left out, and changes nothing of the error the caller raises."""
    text = f"\n{line}\n"
    try:
        data = text.encode("utf-8", "surrogateescape")
    except UnicodeEncodeError:
        data = b"".join(
            char.encode(
                "utf-8",
                "surrogateescape" if "\udc80" <= char <= "\udcff" else "backslashreplace",
            )
            for char in text
        )
    try:  # noqa: SIM105 - this module imports no contextlib, as a child loads it before startup
        _write(2, data)
    except OSError:
        pass


def _size_line(size: int | None) -> bytes:
    """The line an answer of `serve` starts with: the count of its bytes, which follow it, or
    `-` where it gives none."""
    return b"-\n" if size is None else b"%d\n" % size


def _size_of(line: bytes | None) -> int | None:
    """The count of bytes an answer's first line (`_size_line`) gives, without its newline; None
    where it gives none, or where the answer ended before its line did."""
    return int(line) if line is not None and line.isdigit() else None


class _Reader:
    """The reads of the read end `fd` of a pipe, a line or a count of bytes at a time, each read
    taking what the pipe holds, what it took past that kept for the next. Where `ready` is set,
    each read waits only as long as it does: it waits for `fd` to be readable, and a read it
    finds still unready fails with `_PastBoundError`."""

    def __init__(self, fd: int) -> None:
        self.fd: int = fd
        self.ready: Callable[[int], bool] | None = None
        self._held: bytearray = bytearray()

    def _read(self, size: int) -> bytes:
        if self.ready is not None and not self.ready(self.fd):
            raise _PastBoundError(errno.ETIMEDOUT, "the parent's answer did not come in time")
        return _os.read(self.fd, size)

    def line(self, *, limit: int | None = None) -> bytes | None:
        """The next line, without its newline; None where the pipe ends first. Discard an
        overlong line as it arrives, then raise `ValueError` once its newline arrives."""
        start = 0
        overlong = False
        while True:
            stop = self._held.find(b"\n", start)
            if stop >= 0:
                if overlong or (limit is not None and stop > limit):
                    del self._held[: stop + 1]
                    raise ValueError("the ask line is too long")
                line = bytes(self._held[:stop])
                del self._held[: stop + 1]
                return line
            if limit is not None and len(self._held) > limit:
                self._held.clear()
                overlong = True
            start = len(self._held)
            chunk = self._read(_CHUNK)
            if not chunk:
                return None
            self._held += chunk

    def exactly(self, size: int) -> bytes:
        """The next `size` bytes; an `OSError` where the pipe ends first."""
        while len(self._held) < size:
            chunk = self._read(size - len(self._held))
            if not chunk:
                raise OSError(errno.EIO, "the parent's answer ended early")
            self._held += chunk
        data = bytes(self._held[:size])
        del self._held[:size]
        return data


def _readable_by(due: float) -> "tuple[Callable[[int], bool], Callable[[], float]]":
    """A wait for a descriptor to be readable until `due` (`time.monotonic`), which says whether
    it is (`_Reader.ready`), and the time left until then, none once it passed."""
    select = _apart("select")
    clock = _apart("time")

    def left() -> float:
        return max(0.0, due - clock.monotonic())

    def readable(fd: int) -> bool:
        poller = select.poll()
        poller.register(fd, select.POLLIN)
        return bool(poller.poll(left() * 1000))

    return readable, left


def _apart(name: str) -> "types.ModuleType":
    """The built-in or extension module `name`, made apart from `sys.modules`, so that the
    imports a probe child measures do not find it held."""
    if name in sys.builtin_module_names:
        module = _imp.create_builtin(sys.modules["_frozen_importlib"].ModuleSpec(name, None))
        _imp.exec_builtin(module)
        return module
    external = sys.modules["_frozen_importlib_external"]
    loaders = (external.ExtensionFileLoader, external.EXTENSION_SUFFIXES)
    for entry in sys.path:
        spec = external.FileFinder(entry, loaders).find_spec(name)
        if spec is not None:
            module = _imp.create_dynamic(spec)
            _imp.exec_dynamic(module)
            return module
    raise ImportError(name)


class _OwnAsks:
    """The own asks of a child that are out, by the lock each holds from before it waits for the
    pipes' lock until it let that lock go and kept what left its read with no answer (`out`,
    `RecordsBackend._asked`), and each read so left, with the exception that left it, in the
    order kept (`cut`). On CPython 3.13, which Pivot requires, taking the lock and keeping a read
    are each one step that runs no Python code, with no point before it where a program's signal
    handler runs, so a handler that raises anywhere in an ask leaves no ask out once it left, and
    no read it cut short unkept."""

    def __init__(self) -> None:
        self.out: dict[LockType, str] = {}
        self.cut: list[tuple[str, BaseException]] = []
        # The time left until the answers are due (`RecordsBackend.bound_asks`), None where they
        # are not bounded.
        self.left: Callable[[], float] | None = None

    def ended(self) -> str | None:
        """The line naming the first read kept (`_unanswered`), None where none is; where the
        asks are bounded, once each ask out now left, or its answer was due: where one is still
        out then and none is kept, the line naming that read as past its bound. That ask keeps
        its read, and names it on standard error, itself once it fails."""
        late = None
        left = self.left
        if left is not None:
            for held, path in self.out.copy().items():
                if not held.acquire(True, left()):
                    late = SLOW_READ.format(path)
                    break
                held.release()
        return _unanswered(*self.cut[0]) if self.cut else late


class _ParentPipes:
    """The pipes a child asks its parent for an object's bytes on for itself (`serve`,
    `RecordsBackend._asked`): the write end of the asks, the reads of the answers, the lock an
    ask holds from its write to the end of its answer, and the asks out (`_OwnAsks`). The lock is
    reentrant only so that an ask can tell its own thread holds it (`held_here`): no ask takes it
    twice."""

    def __init__(self, asks: int, answers: int) -> None:
        self.asks: int = asks
        self.answers: _Reader = _Reader(answers)
        lock = _thread.RLock()
        self.lock: RLock = lock
        # Whether the calling thread holds `lock`: `RLock._is_owned`, private and left out of
        # typeshed, which CPython's own `threading.Condition` calls on every RLock; Pivot
        # pins CPython below 3.14, where it stands.
        self.held_here: Callable[[], bool] = lock._is_owned
        self.out: _OwnAsks = _OwnAsks()
        # An ask that left before its answer was read whole (an exception raised out of a read:
        # one past its bound, or a program's signal handler's) leaves the rest of that answer
        # where a later ask would take it as its own, so no later ask is made.
        self._cut: bool = False

    def bound(self, ready: "Callable[[int], bool]", left: "Callable[[], float]") -> None:
        """Wait for each answer while `ready` does (`_Reader.ready`), and for the asks out for
        the time `left` gives (`_OwnAsks.ended`): until the answers are due (`_readable_by`)."""
        self.answers.ready = ready
        self.out.left = left

    def answer(self, digest: str) -> bytes | None:
        """The parent's answer to an ask for the bytes of object `digest`, None where it gives
        none, or without asking where an earlier ask was cut short. Called holding `lock`."""
        if self._cut:
            return None
        self._cut = True
        _write(self.asks, (digest + "\n").encode())
        size = _size_of(self.answers.line())
        data = None if size is None else self.answers.exactly(size)
        self._cut = False
        return data


class Relay:
    """The asks for an object's bytes that the processes a child starts make of it
    (`RecordsBackend.ask_through`), passed on to the child's parent on pipes of their own,
    `asks` and `answers`, one at a time, and answered as `serve` answers them, without waiting
    for an answer: each is read whole as the parent's pipe `answers` gives it (`read`, while
    `busy`), and passed on to the process that asked while that process takes it. An answer
    whose asker left is ended (`leave`) and dropped, so the pipes stay in step whatever becomes
    of that process. The child's own asks go on other pipes, and Pivot writes each answer apart
    (`object_answers.ObjectBytes`), so neither waits for the other's answer."""

    def __init__(self, asks: int, answers: int) -> None:
        self.answers: int = answers
        self._asks: int = asks
        self._waiting: list[tuple[bytes, bytearray]] = []
        # How many answers are still to be read whole; the first goes to `_into` (None:
        # nowhere), the rest are those of the lines that ended its asker's wait.
        self._frames: int = 0
        self._into: bytearray | None = None
        # The size line of the answer being read so far, and the count of its bytes still to come
        # (None until its size line is whole).
        self._line: bytearray = bytearray()
        self._left: int | None = None
        self._ended: bool = False

    @property
    def busy(self) -> bool:
        """Whether an answer is still to be read."""
        return self._frames > 0

    def ask(self, line: bytes, into: bytearray) -> None:
        """Pass on `line`, an ask, once the asks before it are answered (`pass_on`); its answer,
        as `serve` writes it, goes to `into` as it is read."""
        self._waiting.append((line, into))
        self.pass_on()

    def pass_on(self) -> None:
        """Pass on the first ask waiting, where no answer is being read; fail each one waiting
        once the pipes ended."""
        while self._waiting and not self._frames:
            line, into = self._waiting.pop(0)
            if self._ended:
                into += _size_line(None)
                continue
            try:
                _write(self._asks, line + b"\n")
            except OSError:
                self._ended = True
                into += _size_line(None)
            else:
                self._frames, self._into = 1, into

    def leave(self, into: bytearray) -> None:
        """Give `into` nothing more: an ask whose answer goes there and that is not passed on yet
        is dropped; one passed on is ended, so the parent answers it at once, and its answer, and
        that of the line that ended it, are read and dropped."""
        self._waiting = [(line, held) for line, held in self._waiting if held is not into]
        if self._into is not into:
            return
        self._into = None
        try:
            _write(self._asks, _CANCEL)
        except OSError:
            # The parent's serve ended: its answers' end ends the read.
            return
        self._frames += 1

    def read(self) -> None:
        """Take what the parent's pipe holds of the answers being read, once poll finds the pipe
        readable. Where it ended, an answer whose size line had not come, and each ask after it,
        fails; one cut short leaves the process that asked waiting for the rest."""
        chunk = _os.read(self.answers, _CHUNK)
        if not chunk:
            if self._left is None:
                self._give(_size_line(None))
            self._ended = True
            self._free()
        while chunk and self._frames:
            if self._left is None:
                stop = chunk.find(b"\n")
                if stop < 0:
                    self._line += chunk
                    return
                size = _size_of(bytes(self._line + chunk[:stop]))
                chunk = chunk[stop + 1 :]
                self._line.clear()
                self._give(_size_line(size))
                if size is None:
                    self._done()
                    continue
                self._left = size
            taken, chunk = chunk[: self._left], chunk[self._left :]
            self._give(taken)
            self._left -= len(taken)
            if not self._left:
                self._done()

    def _give(self, data: bytes) -> None:
        if self._into is not None:
            self._into += data

    def _done(self) -> None:
        if self._frames > 1:
            self._frames -= 1
            self._into, self._left = None, None
        else:
            self._free()

    def _free(self) -> None:
        """No answer more to read: each ask waiting passed on where it can be."""
        self._frames, self._into, self._left = 0, None, None
        self._line.clear()
        self.pass_on()


def _parse(value: str, walk: "restored_load.Walk") -> "tuple[int, str, str, bool]":
    """The mode, payload, symlink target and projection mark of `record`'s `value`."""
    if not value.startswith("m"):
        raise ValueError("not an entry record: " + value[:40])
    mode_text, alias, link, payload = value[1:].split(":", 3)
    mode = int(mode_text, 16)
    if mode & walk.S_IFMT == walk.S_IFREG and payload[:1] not in _PAYLOADS:
        raise ValueError("a file's record holds no payload: " + value[:40])
    return mode, payload, bytes.fromhex(link).decode("utf-8", "surrogateescape"), alias == "1"


def _payload_fields(payload: str) -> "tuple[str, str]":
    """The object digest a file's payload names (`file_payload`, `extension_payload`,
    `digest_payload`), and the path it holds: the cache's file or the private copy, empty for a
    digest alone."""
    digest, _colon, held = payload[1:].partition(":")
    return digest, held


class RecordsBackend:
    """A child's records of the entries the run's earlier writes leave, over the disk, with no
    cached path resolutions: `restored_load.Backend` in a child. `walk` is the realpath walk's
    module (`path_walk`); `ask` the descriptors the child asks the parent for an object's bytes
    on and reads its answer from (`serve`), None where it has none; `relayed` those it passes on
    the asks of the processes it starts on (`relay`), None where it relays none."""

    def __init__(
        self,
        records: "Mapping[str, str]",
        walk: "restored_load.Walk",
        ask: "tuple[int, int] | None" = None,
        relayed: "tuple[int, int] | None" = None,
    ) -> None:
        self.walk: restored_load.Walk = walk
        self._parent: _ParentPipes | None = None if ask is None else _ParentPipes(*ask)
        self._relayed: tuple[int, int] | None = relayed
        # The wait for an answer and the time left until the answers are due (`bound_asks`),
        # None where they are not bounded.
        self._bound: tuple[Callable[[int], bool], Callable[[], float]] | None = None
        self._pid: int = _os.getpid()
        self.records: dict[str, tuple[int, str, str, bool]] = {
            path: _parse(value, walk) for path, value in records.items()
        }
        self.below: set[str] = set()
        for path, (mode, _payload, _link, _alias) in self.records.items():
            if not mode:
                continue
            while path != "/":
                path = walk.parent(path)
                self.below.add(path)

    @classmethod
    def read(cls, section: "Iterator[str]", walk: "restored_load.Walk") -> "RecordsBackend":
        """The records, by path, and the descriptors of the section of `fields` that `section`
        yields next, each of its fields consumed; its own asks bounded where the section gives
        the time their answers are due (`asking`)."""
        records = {next(section): next(section) for _ in range(int(next(section)))}
        pairs, due = _ask_parts(next(section))
        backend = cls(records, walk, pairs.get(_OWN), pairs.get(_RELAYED))
        if due is not None:
            backend.bound_asks(due)
        return backend

    def __bool__(self) -> bool:
        return bool(self.records)

    def _projection(self, path: str) -> "tuple[int, str, str] | None":
        walk = self.walk
        at = path
        while at not in self.records and at != "/":
            at = walk.parent(at)
        found = self.records.get(at)
        if found is not None:
            mode, payload, link, alias = found
            if alias:
                try:
                    _os.lstat(path)
                except (FileNotFoundError, NotADirectoryError):
                    pass
                except OSError:
                    return None
                else:
                    return None
            if at == path:
                if not mode and path in self.below:
                    return walk.S_IFDIR | 0o755, "", ""
                return mode, payload, link
            return (walk.S_IFDIR | 0o755, "", "") if path in self.below else (0, "", "")
        if path in self.below:
            # A restore makes the directories on its way where the disk's lookup meets nothing,
            # an error included, as the parent's view reads them (`os.path.lexists`).
            try:
                _os.lstat(path)
            except OSError:
                return walk.S_IFDIR | 0o755, "", ""
        return None

    def _payload(self, path: str) -> str | None:
        """The payload of the file the records leave at `path`; None for any other entry, and
        for a path they leave to the disk."""
        projected = self._projection(path)
        if projected is None or projected[0] & self.walk.S_IFMT != self.walk.S_IFREG:
            return None
        return projected[1]

    def entry(self, path: str) -> "tuple[int | None, bool, bool]":
        projected = self._projection(path)
        if projected is not None:
            return projected[0] or None, not projected[0], True
        try:
            return _os.lstat(path).st_mode, False, False
        except FileNotFoundError:
            return None, False, False

    def flags(self, path: str) -> int:
        """The flags (`st_flags`, macOS and BSD) of the entry at `path`: where the records decide
        it, those of the cache's object a file's payload names (`file_payload`), which a copy
        restore copies and a hard link shares, else none, as on an entry the run makes new (a
        symlink, a directory, an object a download publishes); the disk's where they leave it
        to the disk."""
        projected = self._projection(path)
        if projected is None:
            return _os.lstat(path).st_flags
        mode, payload, _link = projected
        # An extension module's payload names its private copy, not its object, so it gets
        # none: only `site` asks flags, of a `.pth` file, which is never an extension module.
        if mode & self.walk.S_IFMT != self.walk.S_IFREG or not payload.startswith(_FILE):
            return 0
        return _os.lstat(_payload_fields(payload)[1]).st_flags

    def link(self, path: str) -> str:
        projected = self._projection(path)
        if projected is not None and projected[0] & self.walk.S_IFMT == self.walk.S_IFLNK:
            return projected[2]
        return _os.readlink(path)

    def searchable(self, path: str) -> "tuple[bool, bool]":
        projected = self._projection(path)
        if projected is not None:
            return bool(projected[0] & 0o100), True
        return _os.access(path, 1, effective_ids=True), False

    def listdir(self, path: str) -> list[str]:
        projected = self._projection(path)
        if projected is not None:
            if projected[0] & self.walk.S_IFMT != self.walk.S_IFDIR:
                raise NotADirectoryError(errno.ENOTDIR, "Not a directory", path)
            names: list[str] = []
        else:
            names = _os.listdir(path)
        prefix = path.rstrip("/") + "/"
        for key, (mode, _payload, _link, _alias) in self.records.items():
            if not key.startswith(prefix):
                continue
            name = key[len(prefix) :].split("/", 1)[0]
            if mode and name not in names:
                names.append(name)
            elif not mode and key == prefix + name and name in names:
                names.remove(name)
        return names

    def digest(self, path: str) -> str | None:
        payload = self._payload(path)
        return None if payload is None else _payload_fields(payload)[0]

    def read_bytes(self, path: str) -> bytes:
        projected = self._projection(path)
        if projected is None:
            with open(path, "rb") as opened:
                return opened.read()
        mode, payload, _link = projected
        if mode & self.walk.S_IFMT == self.walk.S_IFDIR:
            raise IsADirectoryError(errno.EISDIR, "Is a directory", path)
        kind, (digest, held) = payload[:1], _payload_fields(payload)
        if kind in (_FILE, _EXTENSION):
            with open(held, "rb") as opened:
                return opened.read()
        return self._asked(digest, path)

    def archive(
        self,
        path: str,
        table: "Callable[[restored_archive.Read, int], restored_archive.Members | None]",
    ) -> "tuple[object, restored_archive.Read, int, Callable[[], restored_archive.Members | None]]":
        """The archive at `path` read whole (`read_bytes`): its bytes, the answer of its bytes
        fact, are the ones its reads take, and `table` reads its directory from them once it is
        first asked."""
        data = self.read_bytes(path)

        def read(offset: int, size: int) -> bytes:
            return data[offset : offset + size]

        parsed: list[restored_archive.Members | None] = []

        def directory() -> "restored_archive.Members | None":
            if not parsed:
                parsed.append(table(read, len(data)))
            return parsed[0]

        return data, read, len(data), directory

    def bound_asks(self, due: float) -> None:
        """Wait for the parent's answers to this child's own asks no later than `due`
        (`time.monotonic`), the time its report is due (`import_origin.report_due`), on the pipes
        it asks on now and on any it asks on later (`ask_through`). An answer that does not come
        by then fails its ask, and every later one (`_ParentPipes.answer`), so no read Pivot is
        slow to give holds this child past that time, and the report names it (`failed_read`)."""
        self._bound = _readable_by(due)
        if self._parent is not None:
            self._parent.bound(*self._bound)

    def failed_read(self) -> str | None:
        """What this child's report names (`UNANSWERED_READ`): the first of its own reads that got
        no answer from the parent, past the ask's bound, or by an exception raised out of the ask
        (a program's signal handler's, while the ask waits for the pipes or for its answer, or
        a pipe that ends mid-answer), which it may have computed its answer without. Where its
        asks are bounded, every own ask still out, on any thread, is waited for first, no later
        than the time their answers are due, and one still out then is named as an answer that
        did not come in time (`_OwnAsks.ended`), so a thread the end of the program would not
        wait for leaves no report that lacks its read. None where no read failed so, or in a
        process this child forked that asks nothing of its own."""
        parent = self._parent
        if parent is None or _os.getpid() != self._pid:
            return None
        return parent.out.ended()

    def relay(self) -> "Relay | None":
        """The relay of the asks of the processes this child starts to its parent (`Relay`), on
        the pipes the parent gave for them, apart from this child's own asks, so neither waits for
        the other's answer; None where it gave none. A process this child starts asks only through
        the relay, so it is given none of the parent's pipes."""
        if self._relayed is None:
            return None
        for fd in self._pipes():
            _os.set_inheritable(fd, False)
        return Relay(*self._relayed)

    def ask_through(self, ask: "tuple[int, int]") -> None:
        """Ask on the descriptors `ask` from now on, those of the process that started this one,
        which passes each ask on (`Relay`), the answers due as before (`bound_asks`); close the
        ones this child asked and relayed on before. This process is a fork of the one that held
        them, whose lock of them it may hold as held."""
        for fd in self._pipes():
            _os.close(fd)
        self._parent = _ParentPipes(*ask)
        if self._bound is not None:
            self._parent.bound(*self._bound)
        self._relayed = None
        self._pid = _os.getpid()

    def _pipes(self) -> "tuple[int, ...]":
        """The descriptors of the pipes this child asks the parent on, for itself and for the
        processes it starts."""
        own = () if self._parent is None else (self._parent.asks, self._parent.answers.fd)
        return (*own, *(self._relayed or ()))

    def _asked(self, digest: str, path: str) -> bytes:
        """The bytes of object `digest`, of the restored file at `path`, the parent answers this
        child's ask with (`serve`). Where it gives none (it has no bytes of the object, its answer
        ends early or past its bound, or it is gone), or there is no parent to ask, the read
        fails; so it does in a process this child forked, whose ask and the child's would share
        the pipes, so that either could take the other's answer, and after an ask of this child's
        that left before its answer was read whole (`_ParentPipes.answer`); and it fails at once
        where this thread's own ask holds the pipes (a program's signal handler, or a finalizer,
        reading inside that ask), which goes on only once this read ended. An ask that an
        exception leaves with no answer keeps its path and that exception (`_OwnAsks.cut`) first,
        while it still counts as out, so the report names it whatever the exception's `__str__`
        does; the first one kept is named on standard error too, once the ask let the pipes go,
        for a child that ends with no report."""
        failed = OSError(errno.EIO, "Pivot could not read the restored file", path)
        parent = self._parent
        if parent is None or _os.getpid() != self._pid:
            raise failed
        asks = parent.out
        held: LockType = _thread.allocate_lock()
        kept = None
        try:
            with held:
                try:
                    asks.out[held] = path
                    if parent.held_here():
                        raise OSError(errno.EDEADLK, "this thread's own ask holds the pipes")
                    with parent.lock:
                        data = parent.answer(digest)
                except BaseException as error:
                    kept = (path, error)
                    asks.cut.append(kept)
                    raise
                finally:
                    _ = asks.out.pop(held, None)
        except OSError as error:
            raise failed from error
        finally:
            if kept is not None and asks.cut[0] is kept:
                _say_apart(_unanswered(*kept))
        if data is None:
            raise failed
        return data

    def extension(self, path: str) -> str | None:
        payload = self._payload(path)
        if payload is None or not payload.startswith(_EXTENSION):
            return None
        return _payload_fields(payload)[1]

    def path_stats(self, path: str) -> dict[str, float]:
        """`SourceFileLoader.path_stats` of a file the records leave to the disk, which the disk
        answers; a file they decide has no stats to give a cached bytecode file."""
        if self._projection(path) is not None:
            raise OSError(errno.ESTALE, "the run's writes change this file: no bytecode", path)
        status = _os.stat(path)
        return {"mtime": status.st_mtime, "size": status.st_size}

    def create_dynamic(self, spec: "importlib.machinery.ModuleSpec") -> "types.ModuleType":
        """The extension module `spec` names, created from the file at its origin: one the
        records leave to the disk, or the private copy of the object they name there
        (`extension`)."""
        return _imp.create_dynamic(spec)
