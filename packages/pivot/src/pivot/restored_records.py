import errno
import sys

# A child interpreter loads this module from its file before it imports filesystem modules, so it
# imports only the built-in `errno` and the already-held `sys`; importing typing would change
# what the child measures. Read as a static condition by the type checkers.
TYPE_CHECKING = False
if TYPE_CHECKING:
    import importlib.machinery
    import types
    from _thread import LockType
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


def fields(records: "Mapping[str, str]", ask: "tuple[int, int] | None") -> list[str]:
    """The stdin section of `records`, by path: their count, then each path and its record, in
    sorted path order; then the descriptors a child asks the parent for an object's bytes on and
    reads its answer from (`serve`), empty where it has none."""
    section = [str(len(records))]
    for path in sorted(records):
        section.extend((path, records[path]))
    section.append(_ask_field(ask))
    return section


def asking(section: list[str], ask: "tuple[int, int] | None") -> list[str]:
    """The section `fields` gives, with `ask` as the descriptors to ask the parent for an
    object's bytes on (none where None): its last field."""
    return [*section[:-1], _ask_field(ask)]


def _ask_field(ask: "tuple[int, int] | None") -> str:
    return "" if ask is None else f"{ask[0]},{ask[1]}"


def serve(
    asked: int, answer: int, bytes_of: "Callable[[str, Callable[[bytes | None], None]], None]"
) -> None:
    """Answer each line a child writes on the descriptor `asked` on `answer`, one answer each, in
    their order (`_size_line`): an ask for the bytes of an object its records name by digest
    alone (`RecordsBackend.read_bytes`) with the bytes `bytes_of` gives that object, which it
    hands the callable it is given at once or once a read of its own ends; any other line, one
    that is no text included, as failed. A line that comes while the answer to the one before it
    is still to come ends that ask: it is answered as failed at once, its read going on apart. So
    a child stops waiting for an answer by writing another line (`_CANCEL`), and no ask waits for
    the read of an earlier one. Serve until the parent's end line (`end`) or the end of either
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
        self._due: object | None = None
        self.closed: bool = False

    def next(self) -> "Callable[[bytes | None], None]":
        """What gives the answer to the line just read; the answer to the one before it, where it
        is still to come, is written now, as failed."""
        ask = object()
        with self._lock:
            if self._due is not None:
                self._write(None)
            self._due = ask

        def give(data: bytes | None) -> None:
            with self._lock:
                if self._due is ask:
                    self._due = None
                    self._write(data)

        return give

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


def end(asked: int, answer: int) -> None:
    """End the serve (`serve`) of a child that ended, from the parent's own ends of its pipes:
    `asked`, the write end of the asks, and `answer`, the read end of the answers. A process the
    child started and left running can hold a copy of the child's ends, so the asks never end by
    themselves. The end line follows a newline that ends an ask the child left unfinished, and
    each answer is read off `answer` and dropped, so no write of one waits on a full pipe, until
    the serve closes its end."""
    # A child loads this module, which imports only `errno` and `sys`: no contextlib.
    try:  # noqa: SIM105
        _write(asked, b"\n\n")
    except OSError:
        # The serve already ended, its end closed.
        pass
    while _os.read(answer, _CHUNK):
        pass


def _write(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        view = view[_os.write(fd, view) :]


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
    taking what the pipe holds, what it took past that kept for the next."""

    def __init__(self, fd: int) -> None:
        self.fd: int = fd
        self._held: bytearray = bytearray()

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
            chunk = _os.read(self.fd, _CHUNK)
            if not chunk:
                return None
            self._held += chunk

    def exactly(self, size: int) -> bytes:
        """The next `size` bytes; an `OSError` where the pipe ends first."""
        while len(self._held) < size:
            chunk = _os.read(self.fd, size - len(self._held))
            if not chunk:
                raise OSError(errno.EIO, "the parent's answer ended early")
            self._held += chunk
        data = bytes(self._held[:size])
        del self._held[:size]
        return data


class _ParentPipes:
    """The pipes a child asks its parent for an object's bytes on (`serve`): the write end of the
    asks, the reads of the answers, the lock an ask holds from its write to the end of its answer
    (the child's own, `RecordsBackend._asked`, and the relay's of its processes' asks, `Relay`),
    and whether they ended for good: once the rest of an answer can no longer be read in step,
    no ask reads them again (`Relay.abandon`)."""

    def __init__(self, asks: int, answers: int) -> None:
        self.asks: int = asks
        self.answers: _Reader = _Reader(answers)
        self.lock: LockType = _thread.allocate_lock()
        self.ended: bool = False


class Relay:
    """The asks for an object's bytes that the processes a child starts make of it
    (`RecordsBackend.ask_through`), passed on to the child's parent through `parent` one at a
    time and answered as `serve` answers them, without waiting for an answer: each is read whole
    as the parent's pipe `answers` gives it (`read`, while `busy`), and passed on to the process
    that asked while that process takes it. An answer whose asker left is ended (`leave`) and
    dropped, so the parent's pipes stay in step whatever becomes of that process. An ask is
    passed on only while the child's own asks leave the pipes free: the relay holds their lock
    from an ask's write to the end of the last answer it reads."""

    def __init__(self, parent: _ParentPipes) -> None:
        self.answers: int = parent.answers.fd
        self._parent: _ParentPipes = parent
        self._waiting: list[tuple[bytes, bytearray]] = []
        # How many answers are still to be read whole; the first goes to `_into` (None:
        # nowhere), the rest are those of the lines that ended its asker's wait.
        self._frames: int = 0
        self._into: bytearray | None = None
        # The size line of the answer being read so far, and the count of its bytes still to come
        # (None until its size line is whole).
        self._line: bytearray = bytearray()
        self._left: int | None = None

    @property
    def busy(self) -> bool:
        """Whether an answer is still to be read, so the relay holds the pipes' lock."""
        return self._frames > 0

    def ask(self, line: bytes, into: bytearray) -> None:
        """Pass on `line`, an ask, once the asks before it are answered (`pass_on`); its answer,
        as `serve` writes it, goes to `into` as it is read."""
        self._waiting.append((line, into))
        self.pass_on()

    def pass_on(self) -> None:
        """Pass on the first ask waiting, where no answer is being read and the child's own asks
        leave the pipes free (else call again later); fail each one waiting once the pipe ended."""
        while self._waiting and not self._frames:
            if self._parent.ended:
                self._waiting.pop(0)[1].extend(_size_line(None))
                continue
            if not self._parent.lock.acquire(False):
                return
            line, into = self._waiting.pop(0)
            try:
                _write(self._parent.asks, line + b"\n")
            except OSError:
                self._parent.ended = True
                self._parent.lock.release()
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
            _write(self._parent.asks, _CANCEL)
        except OSError:
            # The parent's serve ended: its answers' end ends the read.
            return
        self._frames += 1

    def read(self) -> None:
        """Take what the parent's pipe holds of the answers being read, once poll finds the pipe
        readable: this end is the child's too, whose own reads of it wait, so it stays blocking."""
        chunk = _os.read(self.answers, _CHUNK)
        if not chunk:
            if self._left is None:
                self._give(_size_line(None))
            self.abandon()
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

    def abandon(self) -> None:
        """Read no more of the parent's answers: the pipes end for good, so each ask, the child's
        own included, fails without reading the rest of an answer still to come as its own; an
        answer cut short leaves the process that asked waiting for the rest."""
        self._parent.ended = True
        self._free()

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
        """No answer more to read: the pipes' lock, held while one was to come, freed, and each
        ask waiting passed on where it can be."""
        held = self._frames > 0
        self._frames, self._into, self._left = 0, None, None
        self._line.clear()
        if held:
            self._parent.lock.release()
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


class RecordsBackend:
    """A child's records of the entries the run's earlier writes leave, over the disk, with no
    cached path resolutions: `restored_load.Backend` in a child. `walk` is the realpath walk's
    module (`path_walk`); `ask` the descriptors the child asks the parent for an object's bytes
    on and reads its answer from (`serve`), None where it has none."""

    def __init__(
        self,
        records: "Mapping[str, str]",
        walk: "restored_load.Walk",
        ask: "tuple[int, int] | None" = None,
    ) -> None:
        self.walk: restored_load.Walk = walk
        self._parent: _ParentPipes | None = None if ask is None else _ParentPipes(*ask)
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
        yields next, each of its fields consumed."""
        records = {next(section): next(section) for _ in range(int(next(section)))}
        ask = next(section)
        if not ask:
            return cls(records, walk)
        asked, answer = ask.split(",")
        return cls(records, walk, (int(asked), int(answer)))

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
        return None if payload is None else payload[1:].partition(":")[0]

    def read_bytes(self, path: str) -> bytes:
        projected = self._projection(path)
        if projected is None:
            with open(path, "rb") as opened:
                return opened.read()
        mode, payload, _link = projected
        if mode & self.walk.S_IFMT == self.walk.S_IFDIR:
            raise IsADirectoryError(errno.EISDIR, "Is a directory", path)
        kind, (digest, _colon, held) = payload[:1], payload[1:].partition(":")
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

    def relay(self) -> "Relay | None":
        """The relay of the asks of the processes this child starts to its parent (`Relay`);
        None where it has no parent to ask (`serve`). The relay and this child's own asks share
        the parent's pipes and their lock. A process this child starts asks only through the
        relay, so it is not given the parent's pipes."""
        parent = self._parent
        if parent is None:
            return None
        _os.set_inheritable(parent.asks, False)
        _os.set_inheritable(parent.answers.fd, False)
        return Relay(parent)

    def ask_through(self, ask: "tuple[int, int]") -> None:
        """Ask on the descriptors `ask` from now on, those of the process that started this one,
        which passes each ask on (`Relay`); close the ones this child asked on before. This
        process is a fork of the one that held them, whose lock of them it may hold as held."""
        if self._parent is not None:
            _os.close(self._parent.asks)
            _os.close(self._parent.answers.fd)
        self._parent = _ParentPipes(*ask)
        self._pid = _os.getpid()

    def _asked(self, digest: str, path: str) -> bytes:
        """The bytes of object `digest`, of the restored file at `path`, the parent answers this
        child's ask with (`serve`). Where it gives none (it has no bytes of the object, its answer
        ends early, or it is gone), there is no parent to ask, or its pipes ended for good, the
        read fails; so it does in a process this child forked, whose ask and the child's would
        share the pipes, so that either could take the other's answer."""
        failed = OSError(errno.EIO, "Pivot could not read the restored file", path)
        parent = self._parent
        if parent is None or _os.getpid() != self._pid:
            raise failed
        with parent.lock:
            if not parent.ended:
                try:
                    _write(parent.asks, (digest + "\n").encode())
                    size = _size_of(parent.answers.line())
                    if size is not None:
                        return parent.answers.exactly(size)
                except OSError as error:
                    raise failed from error
        raise failed

    def extension(self, path: str) -> str | None:
        payload = self._payload(path)
        if payload is None or not payload.startswith(_EXTENSION):
            return None
        return payload[1:].partition(":")[2]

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
