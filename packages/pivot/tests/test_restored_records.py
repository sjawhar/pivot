"""A child Pivot starts reads the run's earlier writes through its records (`restored_records`):
the pipes it asks the parent for an object's bytes on (`serve`, through
`object_answers.asked`), the reads of either end (`_Reader`), the relay of the asks of the
processes the child starts (`Relay`), and the bytecode a file it reads may have cached beside it,
which the parent's lookup and the child's import take only for a file no write changes, and which
the run's restore of that file removes, as its prediction foresees."""

import contextlib
import dis
import errno
import importlib
import importlib.machinery
import importlib.util
import marshal
import os
import pathlib
import select
import signal
import struct
import subprocess
import sys
import threading
import time
import tracemalloc
import types
from typing import TYPE_CHECKING, NamedTuple, NoReturn, override

import pytest
import xxhash

from pivot import (
    config,
    loaded_source,
    object_answers,
    path_walk,
    restored_archive,
    restored_load,
    restored_records,
    view_finder,
)
from pivot import types as pivot_types
from pivot.storage import cache, lock, removal, restore_record, workspace

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from _typeshed import TraceFunction


def _helper_objects(
    root: pathlib.Path,
    objects: dict[str, bytes],
    before: "Callable[[str], object]" = lambda _key: None,
) -> object_answers.ObjectBytes:
    """The bytes of each object of `objects`, by key, which only a download of the run publishes
    into the cache under `root`, each read once `before` returns for its key."""

    def read_object(key: str) -> bytes | None:
        before(key)
        return objects.get(key)

    published = cache.Published(root / "cache", read_object=read_object)
    published.add_row(list(objects), {})
    return object_answers.ObjectBytes(published, frozenset(objects))


def _helper_placed(root: pathlib.Path, key: str) -> tuple[pathlib.Path, dict[str, str]]:
    """A restored file of object `key` that only a download publishes, and a child's records of
    it."""
    placed = root / "proj" / "own.py"
    return placed, {
        str(placed): restored_records.record(0o100444, restored_records.digest_payload(key))
    }


def test_an_ask_that_is_no_text_is_answered_as_failed_and_the_next_ask_served(
    tmp_path: pathlib.Path,
) -> None:
    """A child's end of the ask pipe carries a line that is no UTF-8 text (a process the child
    left wrote it): it names no object, so it is answered as failed, and the child's next ask gets
    its object's bytes."""
    data = b"VALUE = 1\n"
    key = xxhash.xxh64(data).hexdigest()
    placed = tmp_path / "proj" / "gen_mod.py"
    records = {str(placed): restored_records.record(0o100444, restored_records.digest_payload(key))}

    with object_answers.asked(_helper_objects(tmp_path, {key: data})) as ask:
        assert ask is not None
        os.write(ask[0], b"\xff\xfe\n")
        answer = os.read(ask[1], 2)
        read = restored_records.RecordsBackend(records, path_walk, ask).read_bytes(str(placed))

    assert answer == b"-\n"
    assert read == data


def test_an_ask_line_of_32_mib_is_held_in_part_answered_as_failed_and_the_next_ask_served(
    tmp_path: pathlib.Path,
) -> None:
    """A process the child left writes 32 MiB on the child's end of the ask pipe before its
    newline: the serve, which holds no more of a line than an ask can need, holds none of those
    megabytes at once, answers the line as failed, and the child's next ask gets its object's
    bytes."""
    data = b"VALUE = 1\n"
    key = xxhash.xxh64(data).hexdigest()
    placed = tmp_path / "proj" / "gen_mod.py"
    records = {str(placed): restored_records.record(0o100444, restored_records.digest_payload(key))}
    chunk = memoryview(b"x" * 65536)

    tracemalloc.start()
    try:
        with object_answers.asked(_helper_objects(tmp_path, {key: data})) as ask:
            assert ask is not None
            for _ in range(512):
                written = 0
                while written < len(chunk):
                    written += os.write(ask[0], chunk[written:])
            os.write(ask[0], b"\n")
            answer = os.read(ask[1], 2)
            read = restored_records.RecordsBackend(records, path_walk, ask).read_bytes(str(placed))
        _size, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert answer == b"-\n"
    assert read == data
    assert peak < 4 * 2**20, peak


def test_a_reader_keeps_a_buffered_answer_after_its_pipe_has_no_more_data() -> None:
    """The pipe holds a size line, its bytes, and another answer. Once the size line is read,
    close the descriptor: the bytes and second line remain available from that buffered read."""
    held, written = os.pipe()
    os.write(written, b"10\n0123456789-\n")
    os.close(written)
    reader = restored_records._Reader(held)
    try:
        size = reader.line()
    finally:
        os.close(held)

    assert (size, reader.exactly(10), reader.line()) == (b"10", b"0123456789", b"-")


def test_a_reader_whose_pipe_ends_mid_answer_fails() -> None:
    """The parent's end closes after 3 of the 10 bytes its answer names: the read fails as a read
    of a file that cannot be read does, and a line cut short is no line."""
    held, written = os.pipe()
    try:
        os.write(written, b"10\nabc")
        os.close(written)
        reader = restored_records._Reader(held)
        size = reader.line()
        with pytest.raises(OSError, match="ended early"):
            reader.exactly(10)
    finally:
        os.close(held)
    cut, cut_written = os.pipe()
    try:
        os.write(cut_written, b"abc")
        os.close(cut_written)
        line = restored_records._Reader(cut).line()
    finally:
        os.close(cut)

    assert size == b"10"
    assert line is None


def _helper_answered(relay: restored_records.Relay) -> None:
    """Read the parent's answers through `relay` as a wait for a process the child started does
    (`origin_processes._awaited`), until it reads none, for at most 10 s."""
    poller = select.poll()
    poller.register(relay.answers, select.POLLIN)
    ends = time.monotonic() + 10
    while relay.busy and time.monotonic() < ends:
        if poller.poll(100):
            relay.read()


def _helper_framed(data: bytes) -> bytes:
    return b"%d\n" % len(data) + data


def _helper_relay(relayed: tuple[int, int] | None) -> restored_records.Relay:
    """The relay of a child given `relayed`, the pipes Pivot gives for the asks it relays, as the
    child makes it."""
    assert relayed is not None
    relay = restored_records.RecordsBackend({}, path_walk, None, relayed).relay()
    assert relay is not None
    return relay


def test_a_relayed_answer_whose_asker_left_is_read_whole_and_the_next_ask_gets_its_own(
    tmp_path: pathlib.Path,
) -> None:
    """A process asks through the relay for an object of 300 KiB, more than one read of a pipe
    takes, and is gone after the first read of its answer: the rest of that answer, and the
    answer to the line that ended its ask, are read and dropped, so the next ask gets its own
    object's bytes."""
    large = bytes(range(256)) * 1200
    small = b"VALUE = 1\n"
    large_key, small_key = (xxhash.xxh64(data).hexdigest() for data in (large, small))
    objects = _helper_objects(tmp_path, {large_key: large, small_key: small})
    left, later = bytearray(), bytearray()

    with object_answers.asked(objects) as ask:
        relay = _helper_relay(ask)
        relay.ask(large_key.encode(), left)
        select.select([relay.answers], [], [], 10)
        relay.read()
        relay.leave(left)
        relay.ask(small_key.encode(), later)
        _helper_answered(relay)

    assert later == _helper_framed(small)
    assert 0 < len(left) < len(large)
    assert _helper_framed(large).startswith(left)


def test_a_relayed_ask_whose_asker_left_holds_up_no_ask_for_another_object(
    tmp_path: pathlib.Path,
) -> None:
    """A process asks through the relay for an object whose read does not end while the test
    runs, and is gone before its answer comes; the next process asks for another object: it gets
    that object's bytes at once, the parent reading each object apart and answering the ended
    ask as failed."""
    slow, quick = b"VALUE = 'slow'\n", b"VALUE = 'quick'\n"
    slow_key, quick_key = (xxhash.xxh64(data).hexdigest() for data in (slow, quick))
    released = threading.Event()

    def read_object(key: str) -> bytes:
        if key == slow_key:
            released.wait(30)
        return {slow_key: slow, quick_key: quick}[key]

    published = cache.Published(tmp_path / "cache", read_object=read_object)
    published.add_row([slow_key, quick_key], {})
    left, later = bytearray(), bytearray()

    with object_answers.asked(
        object_answers.ObjectBytes(published, frozenset({slow_key, quick_key}))
    ) as ask:
        try:
            relay = _helper_relay(ask)
            relay.ask(slow_key.encode(), left)
            relay.leave(left)
            started = time.monotonic()
            relay.ask(quick_key.encode(), later)
            _helper_answered(relay)
            elapsed = time.monotonic() - started
        finally:
            released.set()

    assert later == _helper_framed(quick)
    assert left == b""
    assert elapsed < 5, elapsed


# The objects of a relayed ask and of a child's own ask, each restored file's bytes.
_RELAYED = b"VALUE = 'relayed'\n"
_OWN = b"VALUE = 'own'\n"
_RELAYED_KEY, _OWN_KEY = (xxhash.xxh64(data).hexdigest() for data in (_RELAYED, _OWN))


def _helper_relaying(
    records: dict[str, str], ask: tuple[int, int] | None, relayed: tuple[int, int] | None
) -> tuple[restored_records.RecordsBackend, restored_records.Relay]:
    """A child's backend that asks on `ask` and relays on `relayed`, and its relay."""
    assert ask is not None
    backend = restored_records.RecordsBackend(records, path_walk, ask, relayed)
    relay = backend.relay()
    assert relay is not None
    return backend, relay


def _helper_asking(
    backend: restored_records.RecordsBackend,
    path: pathlib.Path,
    answered: threading.Event | None = None,
) -> tuple[threading.Thread, list[bytes | OSError]]:
    """A daemon thread, not started, that reads `path` through `backend` as a thread of the
    child does, and what it read: the bytes, or the read's `OSError`; `answered` is set once it
    has either."""
    got = list[bytes | OSError]()

    def asks() -> None:
        try:
            got.append(backend.read_bytes(str(path)))
        except OSError as error:
            got.append(error)
        if answered is not None:
            answered.set()

    return threading.Thread(target=asks, daemon=True), got


@pytest.mark.parametrize(
    "written", [False, True], ids=["answer-still-being-read", "answer-written-unread"]
)
def test_a_relayed_answer_still_to_come_holds_up_none_of_the_childs_own_asks(
    tmp_path: pathlib.Path, written: bool
) -> None:
    """The relay's ask is out, the parent still reading its object or having written its answer
    unread, when a thread of the child asks for another object itself: the child's own ask goes
    on pipes of its own (`RecordsBackend.relay`), so it gets its own object's bytes within 5 s,
    reading none of the relayed answer as its own, and the relayed answer then comes to the
    relay whole."""
    placed, records = _helper_placed(tmp_path, _OWN_KEY)
    released = threading.Event()
    if written:
        released.set()
    objects = _helper_objects(
        tmp_path,
        {_RELAYED_KEY: _RELAYED, _OWN_KEY: _OWN},
        lambda key: key == _RELAYED_KEY and released.wait(30),
    )
    into = bytearray()

    with object_answers.asked(objects) as ask, object_answers.asked(objects) as relayed:
        backend, relay = _helper_relaying(records, ask, relayed)
        thread, got = _helper_asking(backend, placed)
        try:
            relay.ask(_RELAYED_KEY.encode(), into)
            if written:
                assert select.select([relay.answers], [], [], 10)[0]
            thread.start()
            thread.join(5)
            answered = list(got)
        finally:
            released.set()
        _helper_answered(relay)
        thread.join(10)

    assert answered == [_OWN], "the child's own ask waited for the relayed answer"
    assert bytes(into) == _helper_framed(_RELAYED)


@pytest.mark.parametrize(
    "size", [0, 10, 300 * 1024], ids=["empty", "within-one-read", "over-many-reads"]
)
def test_a_relayed_answer_is_given_whole_as_the_parent_frames_it(
    tmp_path: pathlib.Path, size: int
) -> None:
    """The relay gives the process that asked the parent's answer as `serve` frames it, an empty
    object's included, and reads no more once it is whole."""
    data = bytes(range(256)) * (size // 256) + b"x" * (size % 256)
    key = xxhash.xxh64(data).hexdigest()
    into = bytearray()

    with object_answers.asked(_helper_objects(tmp_path, {key: data})) as ask:
        relay = _helper_relay(ask)
        relay.ask(key.encode(), into)
        _helper_answered(relay)
        busy = relay.busy

    assert (busy, into) == (False, _helper_framed(data))


def test_a_childs_own_ask_is_answered_while_a_relayed_ask_is_out(
    tmp_path: pathlib.Path,
) -> None:
    """The relay a child makes (`RecordsBackend.relay`) has passed on a process's ask for
    `_RELAYED`, whose read does not end until the child's own thread has its answer for `_OWN`
    (it gives up after 5 s, and says so): the thread's ask, on the child's own pipes, needs no
    relayed answer, so it is answered first, and the relayed answer then comes whole."""
    placed, records = _helper_placed(tmp_path, _OWN_KEY)
    own_answered = threading.Event()
    relayed_waited = list[bool]()

    def before(key: str) -> None:
        if key == _RELAYED_KEY:
            relayed_waited.append(own_answered.wait(5))

    objects = _helper_objects(tmp_path, {_RELAYED_KEY: _RELAYED, _OWN_KEY: _OWN}, before)
    into = bytearray()

    with object_answers.asked(objects) as ask, object_answers.asked(objects) as relaying:
        backend, relay = _helper_relaying(records, ask, relaying)
        relay.ask(_RELAYED_KEY.encode(), into)
        thread, got = _helper_asking(backend, placed, own_answered)
        thread.start()
        _helper_answered(relay)
        thread.join(10)

    assert relayed_waited == [True], "the relayed read ended before the own ask was answered"
    assert (bytes(into), got) == (_helper_framed(_RELAYED), [_OWN])


def test_the_relay_passes_on_an_ask_while_the_childs_own_ask_is_out(
    tmp_path: pathlib.Path,
) -> None:
    """A thread of the child asks for `_OWN`, whose read waits until the test lets it end: the
    relay the child makes (`RecordsBackend.relay`) passes a process's ask on at once, on pipes of
    its own, and its answer is read whole while the child's own ask still waits for its own."""
    placed, records = _helper_placed(tmp_path, _OWN_KEY)
    own_asked, released = threading.Event(), threading.Event()

    def before(key: str) -> None:
        if key == _OWN_KEY:
            own_asked.set()
            released.wait(10)

    objects = _helper_objects(tmp_path, {_RELAYED_KEY: _RELAYED, _OWN_KEY: _OWN}, before)
    into = bytearray()

    with object_answers.asked(objects) as ask, object_answers.asked(objects) as relaying:
        backend, relay = _helper_relaying(records, ask, relaying)
        thread, got = _helper_asking(backend, placed)
        thread.start()
        try:
            assert own_asked.wait(10)
            relay.ask(_RELAYED_KEY.encode(), into)
            passed = relay.busy
            _helper_answered(relay)
            answered = (bytes(into), list(got))
        finally:
            released.set()
        thread.join(10)

    assert passed, "the relay passed on no ask while the child's own ask was out"
    assert answered == (_helper_framed(_RELAYED), []), "the relayed answer waited for the own one"
    assert got == [_OWN]


def test_a_relaying_child_gives_no_process_it_starts_the_parents_pipes(
    tmp_path: pathlib.Path,
) -> None:
    """The parent hands the child its pipes, for its own asks and for those it relays, as
    inheritable descriptors: once the child relays the asks of the processes it starts, a
    process it starts no longer inherits any of them."""
    pipes = [os.pipe() for _ in range(4)]
    own, relaying = (pipes[0][1], pipes[1][0]), (pipes[2][1], pipes[3][0])
    try:
        for fd in (*own, *relaying):
            os.set_inheritable(fd, True)
        backend = restored_records.RecordsBackend({}, path_walk, own, relaying)
        backend.relay()
        inherited = [os.get_inheritable(fd) for fd in (*own, *relaying)]
    finally:
        for pair in pipes:
            os.close(pair[0])
            os.close(pair[1])

    assert inherited == [False, False, False, False]


def test_a_process_the_child_forked_asks_the_parent_for_nothing(tmp_path: pathlib.Path) -> None:
    """A process the child forks without exec holds the child's pipes: its read of a restored
    file fails without an ask, so it cannot take an answer meant for the child."""
    key = xxhash.xxh64(b"VALUE = 1\n").hexdigest()
    placed = tmp_path / "proj" / "gen_mod.py"
    records = {str(placed): restored_records.record(0o100444, restored_records.digest_payload(key))}
    (asks_read, asks_write), (answers_read, answers_write) = os.pipe(), os.pipe()
    backend = restored_records.RecordsBackend(records, path_walk, (asks_write, answers_read))
    pid = os.fork()
    if pid == 0:
        code = 2
        try:
            os.close(answers_write)
            backend.read_bytes(str(placed))
        except OSError as error:
            code = 0 if error.errno == errno.EIO else 3
        finally:
            os._exit(code)
    for fd in (asks_write, answers_read, answers_write):
        os.close(fd)
    status = os.waitpid(pid, 0)[1]
    with os.fdopen(asks_read, "rb") as asked:
        written = asked.read()

    assert os.waitstatus_to_exitcode(status) == 0
    assert written == b""


class _AlarmError(Exception):
    """What a program's signal handler raises."""


class _UnsayableError(Exception):
    """A program's exception whose text its own code fails to give: its `__str__` raises
    `failure`."""

    def __init__(self, failure: type[BaseException]) -> None:
        super().__init__()
        self.failure: type[BaseException] = failure

    @override
    def __str__(self) -> str:
        raise self.failure("the program's __str__ fails")


@contextlib.contextmanager
def _helper_alarm(after: float, raised: BaseException | None = None) -> "Iterator[None]":
    """A program's `SIGALRM` handler, raising `raised` (`_AlarmError` where None) `after` seconds
    on."""

    def alarm(_signum: int, _frame: object) -> NoReturn:
        raise _AlarmError if raised is None else raised

    held = signal.signal(signal.SIGALRM, alarm)
    try:
        signal.setitimer(signal.ITIMER_REAL, after)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, held)


# The bytes of two restored files a child asks the parent for.
_FIRST, _SECOND = b"VALUE = 'first'\n", b"VALUE = 'second'\n"
_FIRST_KEY, _SECOND_KEY = (xxhash.xxh64(data).hexdigest() for data in (_FIRST, _SECOND))


def _helper_two_records(root: pathlib.Path) -> tuple[list[str], dict[str, str]]:
    """The paths of two restored files under `root`, of `_FIRST` and `_SECOND`, which only a
    download publishes, and a child's records of them."""
    paths = [str(root / "first.py"), str(root / "second.py")]
    return paths, {
        path: restored_records.record(0o100444, restored_records.digest_payload(key))
        for path, key in zip(paths, (_FIRST_KEY, _SECOND_KEY), strict=True)
    }


class _TwoFiles(NamedTuple):
    """A child's backend asking for the restored files `paths` (`_helper_two_records`) on pipes
    the test answers: the read end of its asks and the write end of its answers; and the child's
    own write end of its asks."""

    backend: restored_records.RecordsBackend
    paths: list[str]
    asks: int
    answers: int
    child_asks: int


@contextlib.contextmanager
def _helper_two_files(root: pathlib.Path) -> "Iterator[_TwoFiles]":
    paths, records = _helper_two_records(root)
    (asks_read, asks_write), (answers_read, answers_write) = os.pipe(), os.pipe()
    backend = restored_records.RecordsBackend(records, path_walk, (asks_write, answers_read))
    try:
        yield _TwoFiles(backend, paths, asks_read, answers_write, asks_write)
    finally:
        for fd in (asks_read, asks_write, answers_read, answers_write):
            with contextlib.suppress(OSError):
                os.close(fd)


def _helper_asked(asks: int) -> bytes:
    """What the child has written on its asks so far."""
    os.set_blocking(asks, False)
    try:
        return os.read(asks, 4096)
    except BlockingIOError:
        return b""


def _helper_unanswered(path: str, what: str) -> str:
    return f"Pivot's answer for the restored file {path} did not reach the interpreter ({what})"


@pytest.mark.parametrize(
    ("cut", "what"),
    [
        pytest.param(
            "signal-before-its-size-line", "_AlarmError", id="signal-before-its-size-line"
        ),
        pytest.param("signal-mid-answer", "_AlarmError", id="signal-mid-answer"),
        pytest.param(
            "answers-end-mid-answer",
            f"OSError: [Errno {errno.EIO}] the parent's answer ended early",
            id="answers-end-mid-answer",
        ),
    ],
)
def test_an_own_ask_cut_off_leaves_no_answer_to_a_later_ask_and_is_named_by_what_cut_it(
    tmp_path: pathlib.Path, capfd: pytest.CaptureFixture[str], cut: str, what: str
) -> None:
    """A program's `SIGALRM` handler raises out of the read of the child's own answer, before
    its size line or partway through its bytes, or the parent's end of the answers closes
    partway through them: the rest of that answer, still to come, would be the next ask's
    answer, so the child's later asks fail without asking, as a read of a file that cannot be
    read does. The child names the read cut short by what cut it, once, in its report and on a
    line of its own on standard error, since the code it ran may answer without that file."""
    with _helper_two_files(tmp_path) as two:
        framed = _helper_framed(_FIRST)
        given = 0 if cut == "signal-before-its-size-line" else len(framed) - 4
        os.write(two.answers, framed[:given])
        if cut == "answers-end-mid-answer":
            os.close(two.answers)
            with pytest.raises(OSError, match="could not read"):
                two.backend.read_bytes(two.paths[0])
        else:
            with _helper_alarm(0.2), pytest.raises(_AlarmError):
                two.backend.read_bytes(two.paths[0])
            os.write(two.answers, framed[given:] + _helper_framed(_SECOND))
        with pytest.raises(OSError, match="could not read"):
            two.backend.read_bytes(two.paths[1])
        written = _helper_asked(two.asks)
        named = two.backend.failed_read()

    expected = _helper_unanswered(two.paths[0], what)
    assert written == _FIRST_KEY.encode() + b"\n"
    assert (named, capfd.readouterr().err) == (expected, f"\n{expected}\n")


@pytest.mark.parametrize("again", [False, True], ids=["cut-once", "cut-again-after-it"])
def test_an_own_ask_a_programs_signal_cuts_off_while_it_waits_for_the_pipes_is_named(
    tmp_path: pathlib.Path, capfd: pytest.CaptureFixture[str], again: bool
) -> None:
    """Another thread's own ask holds the pipes, its answer still to come, when a program's
    `SIGALRM` handler raises out of the main thread's ask, which waits for them: that read got no
    answer either, so the child names it, once, in its report and on standard error; the other
    ask then gets its own answer. Where the handler then cuts off a second ask waiting so, by
    another exception, the first read cut stays the one the child names, in its report and on
    the one line on standard error."""
    with _helper_two_files(tmp_path) as two:
        other, got = _helper_asking(two.backend, pathlib.Path(two.paths[0]))
        other.start()
        holding = os.read(two.asks, 4096)
        with _helper_alarm(0.2), pytest.raises(_AlarmError):
            two.backend.read_bytes(two.paths[1])
        if again:
            with _helper_alarm(0.2, _AlarmError("a second cut")), pytest.raises(_AlarmError):
                two.backend.read_bytes(two.paths[1])
        os.write(two.answers, _helper_framed(_FIRST))
        other.join(5)
        named = two.backend.failed_read()

    expected = _helper_unanswered(two.paths[1], "_AlarmError")
    assert (holding, got) == (_FIRST_KEY.encode() + b"\n", [_FIRST])
    assert (named, capfd.readouterr().err) == (expected, f"\n{expected}\n")


def _helper_ended(call: "Callable[[], object]") -> tuple[str, object]:
    """How `call` ended: what it returned, or the type of whatever it raised, `SystemExit`
    included."""
    try:
        return "returned", call()
    except BaseException as error:  # noqa: BLE001 - what the call raises is the answer compared
        return "raised", type(error)


@pytest.mark.parametrize(
    ("raised", "what"),
    [
        pytest.param(
            _AlarmError("a message\non two lines"),
            "_AlarmError: a message on two lines",
            id="a-message-on-two-lines",
        ),
        pytest.param(
            _UnsayableError(RuntimeError),
            "_UnsayableError",
            id="a-message-its-own-code-fails-to-give",
        ),
        pytest.param(
            _UnsayableError(SystemExit),
            "_UnsayableError",
            id="a-message-its-own-code-exits-instead-of-giving",
        ),
    ],
)
def test_an_own_ask_cut_off_is_named_on_one_line_whatever_the_error_that_cut_it_says(
    tmp_path: pathlib.Path, capfd: pytest.CaptureFixture[str], raised: BaseException, what: str
) -> None:
    """A program's `SIGALRM` handler raises out of the child's own ask an exception whose
    message holds a line break, or whose `__str__` raises, an `Exception` or not (`SystemExit`):
    the program gets its own exception, and the child names the read by its path and the
    exception's type, with the message on one line where it gives one, alike in its report and on
    standard error, where the parent's reading of a child that gave no report finds the whole
    line (`view_finder.named_failure`). What the read and the naming each raise is compared, so
    an error the naming raises in place of the program's fails the assertion."""
    with _helper_two_files(tmp_path) as two:
        with _helper_alarm(0.2, raised):
            got = _helper_ended(lambda: two.backend.read_bytes(two.paths[0]))
        named = _helper_ended(two.backend.failed_read)

    expected = _helper_unanswered(two.paths[0], what)
    stderr = capfd.readouterr().err.encode()
    assert (got, named, view_finder.named_failure(None, stderr)) == (
        ("raised", type(raised)),
        ("returned", expected),
        expected,
    )


def test_an_own_ask_cut_off_by_an_error_whose_message_holds_a_lone_surrogate_is_named(
    tmp_path: pathlib.Path, capfd: pytest.CaptureFixture[str]
) -> None:
    """A program's `SIGALRM` handler raises out of the child's own ask an exception whose message
    holds a lone surrogate, which UTF-8 cannot carry: the program gets its own exception, and
    the child names the read, in its report as the message reads and on standard error with the
    surrogate written as its escape. How the read and the naming each end is compared, so an
    error the naming raises fails the assertion."""
    with _helper_two_files(tmp_path) as two:
        with _helper_alarm(0.2, _AlarmError("lone \ud800 surrogate")):
            got = _helper_ended(lambda: two.backend.read_bytes(two.paths[0]))
        named = _helper_ended(two.backend.failed_read)

    expected = _helper_unanswered(two.paths[0], "_AlarmError: lone \ud800 surrogate")
    escaped = expected.replace("\ud800", "\\ud800")
    assert (got, named, capfd.readouterr().err) == (
        ("raised", _AlarmError),
        ("returned", expected),
        f"\n{escaped}\n",
    )


def test_an_own_ask_cut_off_at_an_undecodable_path_by_a_lone_surrogate_writes_each_as_itself(
    tmp_path: pathlib.Path, capfdbinary: pytest.CaptureFixture[bytes]
) -> None:
    """The restored file's path holds a byte UTF-8 cannot decode, and the exception a program's
    `SIGALRM` handler raises out of the child's own ask holds a lone surrogate: standard error
    shows the path's byte as it is and the surrogate as its escape, in one line."""
    root = tmp_path / os.fsdecode(b"undecodable-\xff")
    root.mkdir()
    with _helper_two_files(root) as two:
        with _helper_alarm(0.2, _AlarmError("lone \ud800 surrogate")):
            got = _helper_ended(lambda: two.backend.read_bytes(two.paths[0]))
        named = _helper_ended(two.backend.failed_read)

    line = _helper_unanswered(two.paths[0], "_AlarmError: lone \ud800 surrogate")
    written = line.replace("\ud800", "\\ud800").encode("utf-8", "surrogateescape")
    assert (got, named, capfdbinary.readouterr().err) == (
        ("raised", _AlarmError),
        ("returned", line),
        b"\n" + written + b"\n",
    )


def test_a_programs_own_timeout_error_cutting_off_an_own_ask_names_it_and_no_slow_answer(
    tmp_path: pathlib.Path, capfd: pytest.CaptureFixture[str]
) -> None:
    """The child's own asks are due 5 s on when a program's `SIGALRM` handler raises its own
    `TimeoutError` out of an ask waiting for its answer, long before then: the read fails, and the
    child names it by that error's type and message, in its report and on standard error, not as
    an answer that did not come in time, which would blame Pivot's answer for being slow."""
    with _helper_two_files(tmp_path) as two:
        two.backend.bound_asks(time.monotonic() + 5)
        raised = TimeoutError("the program's deadline passed")
        with _helper_alarm(0.2, raised), pytest.raises(OSError):
            two.backend.read_bytes(two.paths[0])
        named = two.backend.failed_read()

    expected = _helper_unanswered(two.paths[0], "TimeoutError: the program's deadline passed")
    assert (named, capfd.readouterr().err) == (expected, f"\n{expected}\n")


def test_a_signal_handlers_read_inside_the_main_threads_own_ask_fails_at_once_and_is_named(
    tmp_path: pathlib.Path, capfd: pytest.CaptureFixture[str]
) -> None:
    """The main thread's own ask for `first.py` holds the pipes, its answer still to come, when a
    program's `SIGALRM` handler reads `second.py`. That read cannot wait for the pipes, which the
    ask the handler interrupted holds until the handler returns: it fails at once, and the child
    names it, in its report and on standard error; the interrupted ask then gets its own answer.
    The timer fires again 1 s on, so a read that waits for the pipes instead ends there, raising
    out of that wait."""
    reading = list[bool]()
    nested = list[tuple[type[BaseException], float]]()
    with _helper_two_files(tmp_path) as two:

        def alarm(_signum: int, _frame: object) -> None:
            if reading:
                raise _AlarmError
            reading.append(True)
            started = time.monotonic()
            try:
                two.backend.read_bytes(two.paths[1])
            except (OSError, _AlarmError) as error:
                nested.append((type(error), time.monotonic() - started))
            signal.setitimer(signal.ITIMER_REAL, 0)

        held = signal.signal(signal.SIGALRM, alarm)
        answering = threading.Timer(0.5, os.write, (two.answers, _helper_framed(_FIRST)))
        answering.start()
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.2, 1)
            got = two.backend.read_bytes(two.paths[0])
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, held)
            answering.join(5)
        named = two.backend.failed_read()

    expected = _helper_unanswered(
        two.paths[1], f"OSError: [Errno {errno.EDEADLK}] this thread's own ask holds the pipes"
    )
    assert [kind for kind, _took in nested] == [OSError]
    assert nested[0][1] < 0.2, nested
    assert (got, named, capfd.readouterr().err) == (_FIRST, expected, f"\n{expected}\n")


@pytest.mark.parametrize("after", [True, False], ids=["a-cut-after-it", "no-cut-after-it"])
def test_a_forked_copy_asking_on_pipes_of_its_own_names_only_a_cut_on_those(
    tmp_path: pathlib.Path, after: bool
) -> None:
    """A program's `SIGALRM` handler cuts off the child's own ask for `first.py`; then the child
    asks on new pipes from now on, as a forked copy does once the process that forked it hands
    it a relay's (`ask_through`, `origin_processes._AskPipes.in_copy`). The read the copy's
    report names is its own: its cut ask for `second.py` on the new pipes, or none, never the
    cut that came before the handoff, which the process that forked it names."""
    with _helper_two_files(tmp_path) as two:
        with _helper_alarm(0.2), pytest.raises(_AlarmError):
            two.backend.read_bytes(two.paths[0])
        (asks_read, asks_write), (answers_read, answers_write) = os.pipe(), os.pipe()
        try:
            two.backend.ask_through((asks_write, answers_read))
            if after:
                with _helper_alarm(0.2), pytest.raises(_AlarmError):
                    two.backend.read_bytes(two.paths[1])
            named = two.backend.failed_read()
        finally:
            for fd in (asks_read, asks_write, answers_read, answers_write):
                os.close(fd)

    assert named == (_helper_unanswered(two.paths[1], "_AlarmError") if after else None)


def test_a_forked_copy_asking_on_pipes_of_its_own_bounds_its_asks_and_waits_for_them_as_before(
    tmp_path: pathlib.Path,
) -> None:
    """The child's own asks are bounded 1 s on; then it asks on new pipes, as a forked copy does
    once the process that forked it hands it a relay's (`ask_through`), and a thread's ask there
    still waits for its answer when the copy's report is asked for: the copy waits for that ask
    no later than the bound, and names its read, as the child would have."""
    with _helper_two_files(tmp_path) as two:
        started = time.monotonic()
        two.backend.bound_asks(started + 1)
        (asks_read, asks_write), (answers_read, answers_write) = os.pipe(), os.pipe()
        try:
            two.backend.ask_through((asks_write, answers_read))
            asking, got = _helper_asking(two.backend, pathlib.Path(two.paths[1]))
            asking.start()
            asked = os.read(asks_read, 4096)
            named = two.backend.failed_read()
            waited = time.monotonic() - started
            asking.join(5)
        finally:
            for fd in (asks_read, asks_write, answers_read, answers_write):
                os.close(fd)

    assert asked == _SECOND_KEY.encode() + b"\n"
    assert named == restored_records.SLOW_READ.format(two.paths[1])
    assert [type(error) for error in got] == [OSError]
    assert 0.9 < waited < 3, waited


def test_a_child_given_its_asks_due_time_in_its_ask_field_waits_for_an_answer_no_later(
    tmp_path: pathlib.Path,
) -> None:
    """A new interpreter a child starts reads in its ask field (`asking`) the descriptors it asks
    the child on and the time their answers are due, the child's own report's: a thread's ask
    whose answer does not come by then fails, and the report names that read."""
    paths, records = _helper_two_records(tmp_path)
    (asks_read, asks_write), (answers_read, answers_write) = os.pipe(), os.pipe()
    try:
        section = restored_records.asking(
            restored_records.fields(records, None),
            (asks_write, answers_read),
            time.monotonic() + 0.5,
        )
        backend = restored_records.RecordsBackend.read(iter(section), path_walk)
        asking, got = _helper_asking(backend, pathlib.Path(paths[0]))
        asking.start()
        asking.join(3)
        by_the_bound = list(got)
        named = backend.failed_read()
    finally:
        for fd in (asks_read, asks_write, answers_read, answers_write):
            os.close(fd)

    assert [type(error) for error in by_the_bound] == [OSError]
    assert named == restored_records.SLOW_READ.format(paths[0])


def test_a_report_waits_for_each_own_ask_still_out_on_any_thread(tmp_path: pathlib.Path) -> None:
    """The child's own asks are bounded 1.5 s on. A thread's own ask holds the pipes, its answer
    still to come, while another thread's waits for them, when the report is asked for; the
    first ask's answer comes 0.2 s later, and the report waits for the second, whose answer does
    not come by the bound, and names that read, not leaving it out."""
    with _helper_two_files(tmp_path) as two:
        started = time.monotonic()
        two.backend.bound_asks(started + 1.5)
        holding, held = _helper_asking(two.backend, pathlib.Path(two.paths[0]))
        holding.start()
        asked = os.read(two.asks, 4096)
        queued, got = _helper_asking(two.backend, pathlib.Path(two.paths[1]))
        queued.start()
        queued.join(0.2)
        answering = threading.Timer(0.2, os.write, (two.answers, _helper_framed(_FIRST)))
        answering.start()
        named = two.backend.failed_read()
        waited = time.monotonic() - started
        for thread in (answering, holding, queued):
            thread.join(5)

    assert (asked, held) == (_FIRST_KEY.encode() + b"\n", [_FIRST])
    assert named == restored_records.SLOW_READ.format(two.paths[1])
    assert [type(error) for error in got] == [OSError]
    assert 1.4 < waited < 3.5, waited


def _helper_fill(fd: int) -> None:
    """Fill the pipe whose write end is `fd`, so a write there waits until it is read."""
    os.set_blocking(fd, False)
    try:
        for size in (65536, 1):
            with contextlib.suppress(BlockingIOError):
                while True:
                    os.write(fd, b"x" * size)
    finally:
        os.set_blocking(fd, True)


def _helper_drain(fd: int) -> None:
    """Read what the pipe whose read end is `fd` holds, without waiting for more."""
    os.set_blocking(fd, False)
    with contextlib.suppress(BlockingIOError):
        while os.read(fd, 65536):
            pass


def _helper_report(
    backend: restored_records.RecordsBackend, started: float, within: float
) -> list[tuple[str | None, float]]:
    """What the report names (`failed_read`), asked for on a thread of its own, with the time it
    came, from `started`; none where it did not come within `within` seconds."""
    reported = list[tuple[str | None, float]]()

    def report() -> None:
        reported.append((backend.failed_read(), time.monotonic() - started))

    reporting = threading.Thread(target=report, daemon=True)
    reporting.start()
    reporting.join(within)
    return list(reported)


def test_a_report_comes_by_its_bound_while_an_own_ask_still_waits_past_it(
    tmp_path: pathlib.Path,
) -> None:
    """The child's own asks are bounded 0.5 s on, and its parent reads none of its asks, so a
    thread's ask still waits to write its line past that time: the report comes by the bound,
    without waiting for that ask to end, and names its read as one whose answer did not come in
    time."""
    with _helper_two_files(tmp_path) as two:
        _helper_fill(two.child_asks)
        started = time.monotonic()
        two.backend.bound_asks(started + 0.5)
        asking, got = _helper_asking(two.backend, pathlib.Path(two.paths[0]))
        asking.start()
        asking.join(0.2)
        reported = _helper_report(two.backend, started, 3)
        _helper_drain(two.asks)
        asking.join(5)

    assert [named for named, _came in reported] == [restored_records.SLOW_READ.format(two.paths[0])]
    assert reported[0][1] < 1.5, reported
    assert [type(error) for error in got] == [OSError]


_CALLS = frozenset(dis.opmap[name] for name in ("CALL", "CALL_KW", "CALL_FUNCTION_EX"))


class _HandlerPoints:
    """A program's signal handler that raises `_AlarmError` once, at the `at`-th point, counted
    from 1, of the code of `restored_records` where CPython 3.13 runs a pending signal's handler
    on the thread this traces (`trace`): a function's start, the return of a call that ran no
    Python code, and a loop's jump back. `met` counts the points it met."""

    def __init__(self, at: int) -> None:
        self.at: int = at
        self.met: int = 0
        # Each frame whose last instruction was a call, until that call starts Python code.
        self._calling: set[types.FrameType] = set()

    def trace(self, frame: types.FrameType, event: str, _arg: object) -> "TraceFunction | None":
        if self.met >= self.at:
            return None
        if event == "call":
            if frame.f_back is not None:
                self._calling.discard(frame.f_back)
            if frame.f_code.co_filename != restored_records.__file__:
                return None
            frame.f_trace = self.trace
            frame.f_trace_opcodes = True
            self._point()
        elif event == "opcode":
            if frame in self._calling:
                self._calling.discard(frame)
                self._point()
            opcode = frame.f_code.co_code[frame.f_lasti]
            if opcode == dis.opmap["JUMP_BACKWARD"]:
                self._point()
            elif opcode in _CALLS:
                self._calling.add(frame)
        elif event == "exception":
            self._calling.discard(frame)
        return self.trace

    def _point(self) -> None:
        self.met += 1
        if self.met == self.at:
            raise _AlarmError


def test_a_programs_signal_handler_raising_at_any_point_of_an_own_ask_leaves_the_report_whole(
    tmp_path: pathlib.Path, capfd: pytest.CaptureFixture[str]
) -> None:
    """A program's `SIGALRM` handler raises out of the child's own ask, its answer and the next
    one written already, at one point where a pending signal's handler runs, each such point in
    turn, the child's asks bounded 5 s on. After each, the report comes at once, and where a
    later ask fails, as it does once an ask was cut short, the report names a read: no point of
    an ask leaves it counted out once it left, or the read it cut unnamed. No other thread runs
    the module's code meanwhile, which would turn the trace of that code off."""
    wrong = list[tuple[int, list[tuple[str | None, float]], bytes | OSError]]()
    cuts = 0
    at = 0
    while True:
        at += 1
        with _helper_two_files(tmp_path) as two:
            os.write(two.answers, _helper_framed(_FIRST) + _helper_framed(_SECOND))
            two.backend.bound_asks(time.monotonic() + 5)
            points = _HandlerPoints(at)
            previous = sys.gettrace()
            sys.settrace(points.trace)
            try:
                two.backend.read_bytes(two.paths[0])
            except (_AlarmError, OSError):
                pass
            finally:
                sys.settrace(previous)
            if points.met < at:
                break
            try:
                later: bytes | OSError = two.backend.read_bytes(two.paths[1])
            except OSError as error:
                later = error
            reported = _helper_report(two.backend, time.monotonic(), 2)
        cuts += isinstance(later, OSError)
        if not reported or (isinstance(later, OSError) and reported[0][0] is None):
            wrong.append((at, reported, later))
    capfd.readouterr()

    assert cuts > 0, at
    assert wrong == []


class _LineStops:
    """A thread's stop at the `at`-th line, counted from 1, of the code of `restored_records` it
    runs once an exception was raised in that code (`trace`), until the test sets `go`. `stopped`
    is set there, or once the thread's read ended where it met fewer lines; `met` counts the lines
    it met."""

    def __init__(self, at: int) -> None:
        self.at: int = at
        self.met: int = 0
        self.stopped: threading.Event = threading.Event()
        self.go: threading.Event = threading.Event()
        self._raised: bool = False

    def trace(self, frame: types.FrameType, event: str, _arg: object) -> "TraceFunction | None":
        if event == "call":
            return self.trace if frame.f_code.co_filename == restored_records.__file__ else None
        if event == "exception":
            self._raised = True
        elif event == "line" and self._raised:
            self.met += 1
            if self.met == self.at:
                self.stopped.set()
                self.go.wait(5)
        return self.trace

    def read(self, backend: restored_records.RecordsBackend, path: str) -> None:
        """Read `path` through `backend` on this thread, traced; the read fails once its ask was
        cut, as the test makes it."""
        previous = sys.gettrace()
        sys.settrace(self.trace)
        try:
            backend.read_bytes(path)
        except OSError:
            pass
        finally:
            sys.settrace(previous)
            self.stopped.set()


def test_a_report_asked_for_at_any_line_after_an_own_ask_was_cut_names_its_read(
    tmp_path: pathlib.Path,
) -> None:
    """The child's own asks are due already, so a thread's ask for `first.py` is cut short at its
    bound once it waits for its answer, and the report waits for no ask out. That thread stops at
    one line of the module's code it runs after the cut, each such line in turn, while the report
    is asked for on another thread: every time, it names that read. At no point has the ask
    stopped counting as out before its read is kept, which would let a report that waits for the
    asks out end without it."""
    wrong = list[tuple[int, str | None]]()
    at = 0
    while True:
        at += 1
        with _helper_two_files(tmp_path) as two:
            two.backend.bound_asks(time.monotonic())
            stops = _LineStops(at)
            asking = threading.Thread(
                target=stops.read, args=(two.backend, two.paths[0]), daemon=True
            )
            asking.start()
            assert stops.stopped.wait(5), at
            ended = stops.met < at
            reported = None if ended else two.backend.failed_read()
            stops.go.set()
            asking.join(5)
        if ended:
            break
        if reported != restored_records.SLOW_READ.format(two.paths[0]):
            wrong.append((at, reported))

    assert at > 1, "the ask met no line after its cut"
    assert wrong == []


@contextlib.contextmanager
def _helper_full_stderr() -> "Iterator[Callable[[], None]]":
    """Standard error a pipe whose buffer is full, which nothing reads; the call given reads what
    it holds."""
    read, write = os.pipe()
    os.set_blocking(write, False)
    with contextlib.suppress(BlockingIOError):
        while True:
            os.write(write, b"x" * 65536)
    os.set_blocking(write, True)
    saved = os.dup(2)
    os.dup2(write, 2)
    os.close(write)

    def drain() -> None:
        os.set_blocking(read, False)
        with contextlib.suppress(BlockingIOError):
            while os.read(read, 65536):
                pass

    try:
        yield drain
    finally:
        os.dup2(saved, 2)
        os.close(saved)
        os.close(read)


@pytest.mark.parametrize(
    ("ends", "due", "within"),
    [
        pytest.param(False, 0.5, 5, id="past-its-bound"),
        pytest.param(True, 3, 2, id="its-answer-ending-before-its-bound"),
    ],
)
def test_a_report_waits_for_no_line_on_a_standard_error_nothing_reads(
    tmp_path: pathlib.Path, ends: bool, due: float, within: float
) -> None:
    """Standard error is a full pipe nothing reads, so the child's line naming a read that got
    no answer blocks: the read's ask fails at its bound, `due` seconds on, or its answer ends
    partway well before then. The report, asked for while that ask is out, names the read once
    the ask ended, within `within` seconds, waiting neither for the line nor for the bound."""
    reported = list[str | None]()
    with _helper_two_files(tmp_path) as two, _helper_full_stderr() as drain:
        two.backend.bound_asks(time.monotonic() + due)
        asking, _got = _helper_asking(two.backend, pathlib.Path(two.paths[0]))
        asking.start()
        os.read(two.asks, 4096)
        if ends:
            os.write(two.answers, _helper_framed(_FIRST)[:-4])
            os.close(two.answers)
        reporting = threading.Thread(
            target=lambda: reported.append(two.backend.failed_read()), daemon=True
        )
        reporting.start()
        reporting.join(within)
        before_the_line = list(reported)
        drain()
        asking.join(5)
        reporting.join(5)

    expected = (
        _helper_unanswered(
            two.paths[0], f"OSError: [Errno {errno.EIO}] the parent's answer ended early"
        )
        if ends
        else restored_records.SLOW_READ.format(two.paths[0])
    )
    assert before_the_line == [expected]


@contextlib.contextmanager
def _helper_closed_stderr() -> "Iterator[None]":
    saved = os.dup(2)
    os.close(2)
    try:
        yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)


def test_an_own_ask_past_its_bound_where_standard_error_is_closed_fails_as_its_read_does(
    tmp_path: pathlib.Path,
) -> None:
    """The program closed standard error, so the line naming the read refuses to be written:
    the read still fails with its own error, and the report still names it."""
    with _helper_two_files(tmp_path) as two:
        two.backend.bound_asks(time.monotonic())
        with _helper_closed_stderr(), pytest.raises(OSError) as raised:
            two.backend.read_bytes(two.paths[0])
        named = two.backend.failed_read()

    assert (raised.value.errno, raised.value.filename) == (errno.EIO, two.paths[0])
    assert named == restored_records.SLOW_READ.format(two.paths[0])


def test_the_line_naming_a_read_with_no_answer_stands_apart_from_a_partial_line(
    tmp_path: pathlib.Path, capfd: pytest.CaptureFixture[str]
) -> None:
    """The program left a line on standard error unfinished: the child's line naming its read
    past the bound still starts a line, so the parent's reading of a child that gave no report
    finds it (`view_finder.named_failure`)."""
    with _helper_two_files(tmp_path) as two:
        two.backend.bound_asks(time.monotonic())
        os.write(2, b"a line the program did not end")
        with pytest.raises(OSError, match="could not read"):
            two.backend.read_bytes(two.paths[0])

    stderr = capfd.readouterr().err.encode()
    assert view_finder.named_failure(None, stderr) == restored_records.SLOW_READ.format(
        two.paths[0]
    )


@pytest.mark.parametrize(
    "ending",
    ["answers-end-before-a-size-line", "answers-end-mid-answer", "asks-refused"],
)
def test_a_relay_whose_parents_pipes_end_fails_each_ask_waiting(ending: str) -> None:
    """The parent's end of the relay's pipes ends, the answers' before an answer's size line came
    or partway through its bytes, or the asks' before an ask is written: the ask out gets what
    came of its answer (a line cut short is no line, and fails), and each ask after it fails at
    once, as does every later ask, with nothing more read."""
    (asks_read, asks_write), (answers_read, answers_write) = os.pipe(), os.pipe()
    relay = restored_records.Relay(asks_write, answers_read)
    first, later, last = bytearray(), bytearray(), bytearray()
    try:
        if ending == "asks-refused":
            os.close(asks_read)
        relay.ask(b"0" * 16, first)
        relay.ask(b"1" * 16, later)
        if ending == "answers-end-mid-answer":
            os.write(answers_write, b"10\nabc")
        os.close(answers_write)
        _helper_answered(relay)
        relay.ask(b"2" * 16, last)
        busy = relay.busy
    finally:
        os.close(asks_write)
        os.close(answers_read)
        if ending != "asks-refused":
            os.close(asks_read)

    cut = b"10\nabc" if ending == "answers-end-mid-answer" else b"-\n"
    assert (bytes(first), bytes(later), bytes(last), busy) == (cut, b"-\n", b"-\n", False)


@pytest.mark.parametrize(
    ("ask", "relayed"),
    [(None, None), ((3, 4), None), ((3, 4), (5, 6))],
    ids=["no-ask", "own-asks", "own-and-relayed-asks"],
)
def test_the_ask_field_gives_a_child_each_pair_of_descriptors_by_its_name(
    ask: tuple[int, int] | None, relayed: tuple[int, int] | None
) -> None:
    """A child reads the descriptors of its own asks and of those it relays from the field
    `fields` writes, each pair by its name, either one left out where it has none."""
    backend = restored_records.RecordsBackend.read(
        iter(restored_records.fields({}, ask, relayed)), path_walk
    )

    assert (backend._parent is not None, backend._pipes()) == (
        ask is not None,
        (*(ask or ()), *(relayed or ())),
    )


def test_an_own_ask_whose_answer_does_not_come_by_its_bound_fails_then_and_the_next_at_once(
    tmp_path: pathlib.Path, capfd: pytest.CaptureFixture[str]
) -> None:
    """A child whose report is due in 1 s bounds its own asks by that time (`bound_asks`): its
    ask for an object whose read does not end while the test runs fails once that time passed,
    and its next ask fails at once. The first is named, once, in the child's report and on a line
    of its own on standard error, for the parent to take no answer of the child; the report,
    asked for while that ask is still out, waits for it, no later than its bound."""
    placed, records = _helper_placed(tmp_path, _OWN_KEY)
    released, out = threading.Event(), threading.Event()

    def read_never(_key: str) -> None:
        out.set()
        released.wait(30)

    objects = _helper_objects(tmp_path, {_OWN_KEY: _OWN}, read_never)
    ended = list[tuple[float, bytes | OSError]]()

    def asks(backend: restored_records.RecordsBackend) -> None:
        for _ in range(2):
            try:
                got: bytes | OSError = backend.read_bytes(str(placed))
            except OSError as error:
                got = error
            ended.append((time.monotonic(), got))

    with object_answers.asked(objects) as ask:
        backend = restored_records.RecordsBackend(records, path_walk, ask)
        thread = threading.Thread(target=asks, args=(backend,), daemon=True)
        started = time.monotonic()
        backend.bound_asks(started + 1)
        try:
            thread.start()
            assert out.wait(5), "the ask never reached Pivot"
            reported = backend.failed_read()
            waited = time.monotonic() - started
            thread.join(5)
            answered = list(ended)
        finally:
            released.set()
        thread.join(10)

    assert [type(got) for _at, got in answered] == [OSError, OSError]
    first, second = (at - started for at, _got in answered)
    assert 0.9 < first < 3, first
    assert second - first < 0.5, second - first
    named = restored_records.SLOW_READ.format(placed)
    assert (reported, capfd.readouterr().err) == (named, f"\n{named}\n")
    assert 0.9 < waited < 3, waited


# Three sources of one size: the disk's before the run, the restore's, and the one the cached
# bytecode is compiled from, so a module loaded from that bytecode says so.
_OLD = b"VALUE = 'old'\n"
_NEW = b"VALUE = 'new'\n"
_CACHED = b"VALUE = 'pyc'\n"
_RESTORED = pivot_types.FileHash(hash=xxhash.xxh64(_NEW).hexdigest(), isexec=False)


class _Stale(NamedTuple):
    """`vr_pyc.py` on the search path `search`, beside bytecode its header says is current."""

    search: pathlib.Path
    source: pathlib.Path
    cached: pathlib.Path
    stores: lock.ForeseenStores


def _helper_stale(root: pathlib.Path, restored: bool) -> _Stale:
    """`search/vr_pyc.py` holding `_OLD`, and `__pycache__`'s bytecode of it compiled from
    `_CACHED` with the disk source's mtime and size in its header, so an import that checks those
    two alone takes it; the cache under `root` holds `_NEW`, of the same size, as an object at
    that same mtime (`_RESTORED`). With `restored`, the view's copy checkout of the run's earlier
    writes replaces the source with that object: the worst case, where the header names the
    restored file as it stands."""
    search = root / "search"
    search.mkdir()
    source = search / "vr_pyc.py"
    source.write_bytes(_OLD)
    mtime = int(source.stat().st_mtime)
    os.utime(source, (mtime, mtime))
    cached = pathlib.Path(importlib.util.cache_from_source(str(source)))
    cached.parent.mkdir()
    code = marshal.dumps(compile(_CACHED, str(source), "exec"))
    cached.write_bytes(
        importlib.util.MAGIC_NUMBER + struct.pack("<III", 0, mtime, len(_OLD)) + code
    )
    target = cache.get_cache_path(root / "cache", _RESTORED["hash"])
    target.parent.mkdir(parents=True)
    target.write_bytes(_NEW)
    os.utime(target, (mtime, mtime))
    view = workspace.Foreseen.empty()
    if restored:
        view.restore(
            source,
            restore_record.Restored(
                _RESTORED,
                None,
                size=len(_NEW),
                checkouts={
                    "": restore_record.Checkout(config.CheckoutMode.COPY, target, mtime=mtime)
                },
            ),
        )
    return _Stale(
        search, source, cached, lock.ForeseenStores(cache.Published(root / "cache"), view)
    )


@pytest.fixture
def importing(monkeypatch: pytest.MonkeyPatch) -> None:
    """This process's import system as it stood before the test once it ends, writing no
    bytecode, which would replace the bytecode a row lays out."""
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    monkeypatch.delitem(sys.modules, "vr_pyc", raising=False)


@pytest.mark.usefixtures("importing")
@pytest.mark.parametrize(
    ("restored", "read"),
    [
        pytest.param(True, xxhash.xxh64(_NEW).hexdigest(), id="restored-at-the-bytecodes-mtime"),
        pytest.param(False, None, id="no-write-control"),
    ],
)
def test_a_parent_lookup_locates_a_restored_source_beside_stale_bytecode_as_that_source(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, restored: bool, read: str | None
) -> None:
    """A prediction's lookup of `vr_pyc`, whose source the run's earlier writes replace at the
    mtime and size the cached bytecode's header names, or which no write changes: it places the
    module at its source, loaded by a source loader that would check the bytecode it names, and
    reads nothing of that bytecode; the source's bytes it reads are the restored object's, where a
    restore writes the source, and none of the disk's."""
    stale = _helper_stale(tmp_path.resolve(), restored)
    monkeypatch.syspath_prepend(str(stale.search))
    facts = list[tuple[str, str, object]]()

    found = loaded_source.find_worker_spec(
        "vr_pyc", stale.stores, observe=lambda op, path, answer: facts.append((op, path, answer))
    )
    spec = view_finder.find_spec("vr_pyc", [str(stale.search)], stale.stores)

    assert found == loaded_source.WorkerSpec(("file", str(stale.source)), str(stale.source))
    assert spec is not None and type(spec.loader) is importlib.machinery.SourceFileLoader
    assert spec.cached == str(stale.cached)
    assert [path for _op, path, _answer in facts if str(stale.cached.parent) in path] == []
    assert [answer for op, path, answer in facts if (op, path) == ("bytes", str(stale.source))] == (
        [] if read is None else [read]
    )


@pytest.mark.usefixtures("importing")
@pytest.mark.parametrize(
    ("restored", "value"),
    [
        pytest.param(True, "new", id="restored-at-the-bytecodes-mtime"),
        pytest.param(False, "pyc", id="no-write-control"),
    ],
)
def test_a_child_imports_a_restored_source_beside_stale_bytecode_from_that_source(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, restored: bool, value: str
) -> None:
    """A confirming child imports `vr_pyc` through its records of the run's earlier writes, as it
    imports a package above a module it confirms. Where a restore replaces the source at the
    mtime and size the cached bytecode's header names, the child compiles the restored source
    (`VALUE` 'new'), as the run's worker must import it; where no write changes the source, it
    loads that bytecode (`VALUE` 'pyc', compiled from other source than the disk's)."""
    stale = _helper_stale(tmp_path.resolve(), restored)
    monkeypatch.syspath_prepend(str(stale.search))

    with contextlib.ExitStack() as scratch:
        changes = view_finder.overlay_records(stale.stores, scratch)
        overlay = restored_load.Overlay(
            restored_records.RecordsBackend(changes.records, path_walk),
            path_walk,
            restored_archive,
        )
        overlay.install(importlib.machinery.PathFinder)
        try:
            module = importlib.import_module("vr_pyc")
        finally:
            overlay.close()
            sys.modules.pop("vr_pyc", None)

    assert (module.VALUE, module.__file__) == (value, str(stale.source))


@pytest.mark.parametrize(
    ("mode", "value"),
    [
        pytest.param(config.CheckoutMode.COPY, "new", id="copy-restore"),
        pytest.param(config.CheckoutMode.HARDLINK, "new", id="hardlink-restore"),
        pytest.param(config.CheckoutMode.SYMLINK, "new", id="symlink-restore"),
        pytest.param(None, "pyc", id="no-write-control"),
    ],
)
def test_a_worker_imports_a_source_the_run_restores_beside_stale_bytecode_from_that_source(
    tmp_path: pathlib.Path, mode: config.CheckoutMode | None, value: str
) -> None:
    """The run's restore (`cache.restore_from_cache`) replaces `vr_pyc.py` with an object whose
    mtime and size are those the cached bytecode's header names, as each checkout mode leaves
    the object's mtime on the restored file; then a new interpreter imports `vr_pyc` with the
    source's directory first on its `sys.path`, as the run's worker does. It must run the
    restored source (`VALUE` 'new'), as the prediction's lookup and its confirming child take it;
    with no restore, it loads that bytecode (`VALUE` 'pyc')."""
    root = tmp_path.resolve()
    stale = _helper_stale(root, restored=False)
    (header_mtime,) = struct.unpack("<I", stale.cached.read_bytes()[8:12])
    if mode is not None:
        assert cache.restore_from_cache(stale.source, _RESTORED, root / "cache", checkout_mode=mode)
        assert (stale.source.read_bytes(), int(stale.source.stat().st_mtime)) == (
            _NEW,
            header_mtime,
        )

    worker = subprocess.run(
        [sys.executable, "-E", "-c", "import vr_pyc; print(vr_pyc.VALUE)"],
        cwd=stale.search,
        capture_output=True,
        text=True,
        check=True,
    )

    assert worker.stdout == f"{value}\n"


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads and writes a directory whatever its mode")
@pytest.mark.parametrize(
    "mode", [config.CheckoutMode.COPY, config.CheckoutMode.HARDLINK, config.CheckoutMode.SYMLINK]
)
def test_a_restore_beside_bytecode_it_cannot_remove_is_refused_alike_in_the_run_and_a_prediction(
    tmp_path: pathlib.Path, mode: config.CheckoutMode
) -> None:
    """The stale bytecode of `vr_pyc.py` lies in a `__pycache__` this user cannot search, so the
    run's restore of the source cannot remove it: the restore writes the source, then fails on
    the bytecode with `EACCES`, naming it; a prediction of that restore (`cache.restore_problem`)
    gives the same error, and its view then reads the source the restore wrote."""
    root = tmp_path.resolve()
    stale = _helper_stale(root, restored=False)
    stale.cached.parent.chmod(0)
    view = stale.stores.view

    foreseen = cache.restore_problem(
        stale.source,
        _RESTORED,
        root / "cache",
        cache.ForeseenRestores({}, view, root / ".pivot"),
        published=stale.stores.published,
        checkout_modes=[mode],
    )
    predicted = workspace.read_bytes(view, stale.source, stale.stores.published)
    with pytest.raises(OSError) as raised:
        cache.restore_from_cache(stale.source, _RESTORED, root / "cache", checkout_mode=mode)

    assert isinstance(foreseen, PermissionError)
    assert type(raised.value) is PermissionError
    assert (foreseen.errno, foreseen.filename) == (errno.EACCES, str(stale.cached))
    assert (raised.value.errno, raised.value.filename) == (errno.EACCES, str(stale.cached))
    assert predicted == stale.source.read_bytes() == _NEW


def _helper_object(root: pathlib.Path) -> None:
    """The cache under `root` holding `_NEW` as the object `_RESTORED` names."""
    target = cache.get_cache_path(root / "cache", _RESTORED["hash"])
    target.parent.mkdir(parents=True)
    target.write_bytes(_NEW)


def _helper_foresee(
    root: pathlib.Path,
    source: pathlib.Path,
    view: workspace.Foreseen,
    mode: config.CheckoutMode,
) -> object:
    """A prediction's `cache.restore_problem` of `_RESTORED` at `source`, recorded in `view`."""
    return cache.restore_problem(
        source,
        _RESTORED,
        root / "cache",
        cache.ForeseenRestores({}, view, root / ".pivot"),
        published=cache.Published(root / "cache"),
        checkout_modes=[mode],
    )


@pytest.mark.parametrize(
    "length", [236, 240, 252], ids=["opt2-name-fits", "opt2-name-too-long", "every-name-too-long"]
)
def test_a_long_module_source_restores_beside_bytecode_in_the_run_and_a_prediction(
    tmp_path: pathlib.Path, length: int
) -> None:
    """A module source whose name is `length` bytes, restored beside an existing `__pycache__`.
    From 237 bytes its `.opt-1` and `.opt-2` bytecode names pass NAME_MAX, and from 243 every
    bytecode name does, so the kernel refuses their lookup (`ENAMETOOLONG`): no import can load
    bytecode there, so the restore and its prediction pass over those names and write the source."""
    root = tmp_path.resolve()
    search = root / "search"
    (search / "__pycache__").mkdir(parents=True)
    source = search / ("m" * (length - 3) + ".py")
    _helper_object(root)

    foreseen = _helper_foresee(root, source, workspace.Foreseen.empty(), config.CheckoutMode.COPY)
    try:
        ran: object = cache.restore_from_cache(
            source, _RESTORED, root / "cache", checkout_mode=config.CheckoutMode.COPY
        )
    except OSError as error:
        ran = error

    assert isinstance(foreseen, restore_record.Restored), foreseen
    assert (ran, source.read_bytes()) == (True, _NEW)


def test_a_restore_keeps_a_directory_standing_at_its_bytecode_path_in_the_run_and_a_prediction(
    tmp_path: pathlib.Path,
) -> None:
    """A directory holding `kept.txt` stands where an import caches `vr_dir.py`'s bytecode. It
    is no bytecode an import loads, so the restore of the source leaves it and what it holds, and
    so does a prediction of that restore."""
    root = tmp_path.resolve()
    search = root / "search"
    search.mkdir()
    source = search / "vr_dir.py"
    cached = pathlib.Path(importlib.util.cache_from_source(str(source)))
    cached.mkdir(parents=True)
    (cached / "kept.txt").write_text("kept")
    _helper_object(root)
    view = workspace.Foreseen.empty()

    foreseen = _helper_foresee(root, source, view, config.CheckoutMode.COPY)
    predicted = view.lexists(cached / "kept.txt")
    ran = cache.restore_from_cache(
        source, _RESTORED, root / "cache", checkout_mode=config.CheckoutMode.COPY
    )

    left = {kept.name: kept.read_text() for kept in cached.iterdir()} if cached.is_dir() else None

    assert isinstance(foreseen, restore_record.Restored), foreseen
    assert (ran, predicted, left) == (True, True, {"kept.txt": "kept"})


@pytest.mark.parametrize(
    "mode", [config.CheckoutMode.COPY, config.CheckoutMode.HARDLINK, config.CheckoutMode.SYMLINK]
)
def test_a_prediction_reads_the_bytecode_a_restore_removes_as_the_run_leaves_it(
    tmp_path: pathlib.Path, mode: config.CheckoutMode
) -> None:
    """The restore of `vr_pyc.py` removes its bytecode at each optimization level and leaves the
    bytecode of `vr_other.py` beside it. A prediction of that restore leaves its view reading
    each of them as the run leaves it."""
    root = tmp_path.resolve()
    stale = _helper_stale(root, restored=False)
    compiled = [
        pathlib.Path(importlib.util.cache_from_source(str(stale.source), optimization=level))
        for level in ("", 1, 2)
    ]
    for path in compiled[1:]:
        path.write_bytes(stale.cached.read_bytes())
    other = pathlib.Path(importlib.util.cache_from_source(str(stale.search / "vr_other.py")))
    other.write_bytes(b"other")
    view = stale.stores.view

    foreseen = cache.restore_problem(
        stale.source,
        _RESTORED,
        root / "cache",
        cache.ForeseenRestores({}, view, root / ".pivot"),
        published=stale.stores.published,
        checkout_modes=[mode],
    )
    predicted = [view.lexists(path) for path in (*compiled, other)]
    assert cache.restore_from_cache(stale.source, _RESTORED, root / "cache", checkout_mode=mode)

    assert isinstance(foreseen, restore_record.Restored), foreseen
    assert predicted == [os.path.lexists(path) for path in (*compiled, other)]
    assert predicted == [False, False, False, True]


@pytest.mark.parametrize("mode", [config.CheckoutMode.COPY, config.CheckoutMode.SYMLINK])
def test_a_directory_restore_removes_its_members_bytecode_under_a_bytecode_prefix(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mode: config.CheckoutMode
) -> None:
    """With a bytecode prefix (`sys.pycache_prefix`), an import caches the bytecode of the
    directory output's member `pkg/mod.py` outside the directory, where the directory's restore
    would leave it. The restore removes it at each optimization level and leaves the bytecode of
    `pkg/gone.py`, which the listing does not hold; a prediction of that restore leaves its view
    reading each as the run leaves it."""
    root = tmp_path.resolve()
    monkeypatch.setattr(sys, "pycache_prefix", str(root / "prefix"))
    out = root / "out"
    (out / "pkg").mkdir(parents=True)
    (out / "pkg" / "mod.py").write_bytes(_NEW)
    files = root / "cache" / "files"
    stored = cache.save_to_cache(out, files, checkout_mode=config.CheckoutMode.COPY)
    assert "nfiles" in stored
    members = cache.cached_listing(files, stored, published=None)
    assert members is not None
    removal.clear_path(out)
    compiled = [
        pathlib.Path(
            importlib.util.cache_from_source(str(out / "pkg" / "mod.py"), optimization=level)
        )
        for level in ("", 1, 2)
    ]
    gone = pathlib.Path(importlib.util.cache_from_source(str(out / "pkg" / "gone.py")))
    for path in (*compiled, gone):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"stale")
    view = workspace.Foreseen.empty()

    foreseen = cache.restore_problem(
        out,
        stored,
        files,
        cache.ForeseenRestores({}, view, root / ".pivot"),
        published=cache.Published(files),
        members=members,
        checkout_modes=[mode],
    )
    predicted = [view.lexists(path) for path in (*compiled, gone)]
    assert cache.restore_from_cache(out, stored, files, checkout_mode=mode)

    assert isinstance(foreseen, restore_record.Restored), foreseen
    assert predicted == [os.path.lexists(path) for path in (*compiled, gone)]
    assert predicted == [False, False, False, True]
