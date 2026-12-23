"""A child Pivot starts reads the run's earlier writes through its records (`restored_records`):
the pipes it asks the parent for an object's bytes on (`serve`, through `view_finder.asked`), the
reads of either end (`_Reader`), the relay of the asks of the processes the child starts
(`Relay`), and the bytecode a file it reads may have cached beside it, which the parent's lookup
and the child's import take only for a file no write changes, and which the run's restore of
that file removes, as its prediction foresees."""

import _thread
import contextlib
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
from typing import TYPE_CHECKING, NamedTuple, NoReturn

import pytest
import xxhash

from pivot import (
    config,
    loaded_source,
    origin_processes,
    path_walk,
    restored_archive,
    restored_load,
    restored_records,
    view_finder,
)
from pivot import types as pivot_types
from pivot.storage import cache, lock, removal, restore_record, workspace

if TYPE_CHECKING:
    from collections.abc import Callable


def _helper_objects(
    root: pathlib.Path,
    objects: dict[str, bytes],
    before: "Callable[[str], object]" = lambda _key: None,
) -> view_finder.ObjectBytes:
    """The bytes of each object of `objects`, by key, which only a download of the run publishes
    into the cache under `root`, each read once `before` returns for its key."""

    def read_object(key: str) -> bytes | None:
        before(key)
        return objects.get(key)

    published = cache.Published(root / "cache", read_object=read_object)
    published.add_row(list(objects), {})
    return view_finder.ObjectBytes(published, frozenset(objects))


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

    with view_finder.asked(_helper_objects(tmp_path, {key: data})) as ask:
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
        with view_finder.asked(_helper_objects(tmp_path, {key: data})) as ask:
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

    with view_finder.asked(objects) as ask:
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

    with view_finder.asked(
        view_finder.ObjectBytes(published, frozenset({slow_key, quick_key}))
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
    got = list[bytes | OSError]()

    def asks(backend: restored_records.RecordsBackend) -> None:
        try:
            got.append(backend.read_bytes(str(placed)))
        except OSError as error:
            got.append(error)

    with view_finder.asked(objects) as ask, view_finder.asked(objects) as relayed:
        backend, relay = _helper_relaying(records, ask, relayed)
        thread = threading.Thread(target=asks, args=(backend,), daemon=True)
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


def _helper_answer(reader: restored_records._Reader) -> bytes | None:
    """The next answer the parent wrote, as `serve` frames it; None where its pipe ended."""
    line = reader.line()
    if line is None:
        return None
    size = restored_records._size_of(line)
    return b"-\n" if size is None else b"%d\n" % size + reader.exactly(size)


def test_an_ask_whose_read_cannot_start_is_answered_as_failed_and_the_serve_goes_on(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The system refuses the thread of the parent's read of the object a child asks for, once:
    that ask is answered as failed, and the child's next ask for the object is read and
    answered."""
    data = b"VALUE = 1\n"
    key = xxhash.xxh64(data).hexdigest()
    start = threading.Thread.start
    refused = list[str]()

    def refusing(thread: threading.Thread) -> None:
        if thread.name == "pivot-object-read" and not refused:
            refused.append(thread.name)
            raise RuntimeError("can't start new thread")
        start(thread)

    monkeypatch.setattr(threading.Thread, "start", refusing)

    with view_finder.asked(_helper_objects(tmp_path, {key: data})) as ask:
        assert ask is not None
        reader = restored_records._Reader(ask[1])
        os.write(ask[0], key.encode() + b"\n")
        first = _helper_answer(reader)
        os.write(ask[0], key.encode() + b"\n")
        second = _helper_answer(reader)

    assert (refused, first, second) == (["pivot-object-read"], b"-\n", _helper_framed(data))


def test_asks_again_for_an_object_while_it_is_read_keep_one_waiting(
    tmp_path: pathlib.Path,
) -> None:
    """A child asks 50 times for an object whose read does not end while the test runs, each ask
    ending the one before, then for an object no record names: each ended ask is answered as
    failed, and only the ask still due waited for the read, not one for each ask."""
    data = b"VALUE = 1\n"
    key = xxhash.xxh64(data).hexdigest()
    released = threading.Event()

    def read_object(_key: str) -> bytes:
        released.wait(30)
        return data

    published = cache.Published(tmp_path / "cache", read_object=read_object)
    published.add_row([key], {})
    objects = view_finder.ObjectBytes(published, frozenset({key}))

    with view_finder.asked(objects) as ask:
        try:
            assert ask is not None
            reader = restored_records._Reader(ask[1])
            os.write(ask[0], (key + "\n").encode() * 50)
            ended = [_helper_answer(reader) for _ in range(49)]
            waiting = len(objects._waiting[key])
            os.write(ask[0], b"0" * 16 + b"\n")
            ended += [_helper_answer(reader) for _ in range(2)]
        finally:
            released.set()

    assert ended == [b"-\n"] * 51
    assert waiting == 1, waiting


@pytest.mark.parametrize("refused", [False, True], ids=["threads-start", "no-thread-starts"])
def test_the_parents_end_of_a_serve_waits_for_no_write_of_that_serve(
    monkeypatch: pytest.MonkeyPatch, refused: bool
) -> None:
    """The serve writes an answer of 300 KiB, more than a pipe holds, to a child that reads none
    of it, and a process the child left fills the pipe of the asks: the parent's end of the serve
    (`view_finder._end_serve`) reads the answers off while it writes its end line, so the serve
    ends and so does the end, where either write waiting for the other would leave both waiting;
    and so it does where the system starts no thread more."""
    large = bytes(range(256)) * 1200
    key = xxhash.xxh64(large).hexdigest()
    asked_read, asked_write = os.pipe()
    answer_read, answer_write = os.pipe()
    failed = list[BaseException]()

    def given_now(digest: str, give: restored_records.Give) -> None:
        give(large if digest == key else None)

    def end() -> None:
        try:
            view_finder._end_serve(asked_write, answer_read)
        except BaseException as error:  # noqa: BLE001 - the row compares what ended the end
            failed.append(error)

    def refuse(*_args: object) -> NoReturn:
        raise RuntimeError("can't start new thread")

    serving = threading.Thread(
        target=restored_records.serve, args=(asked_read, answer_write, given_now), daemon=True
    )
    ending = threading.Thread(target=end, daemon=True)
    try:
        serving.start()
        os.write(asked_write, key.encode() + b"\n")
        assert select.select([answer_read], [], [], 10)[0]
        os.set_blocking(asked_write, False)
        with contextlib.suppress(BlockingIOError):
            while True:
                os.write(asked_write, b"x\n" * 4096)
        os.set_blocking(asked_write, True)
        if refused:
            monkeypatch.setattr(_thread, "start_new_thread", refuse)
        ending.start()
        ending.join(10)
        ended = not ending.is_alive()
    finally:
        monkeypatch.undo()
        if ending.is_alive():
            while os.read(answer_read, 65536):
                pass
        ending.join(10)
        serving.join(10)
        os.close(asked_write)
        os.close(answer_read)

    assert (ended, failed, serving.is_alive()) == (True, [], False)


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

    with view_finder.asked(_helper_objects(tmp_path, {key: data})) as ask:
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
    got = list[bytes | OSError]()

    def asks(backend: restored_records.RecordsBackend) -> None:
        try:
            got.append(backend.read_bytes(str(placed)))
        except OSError as error:
            got.append(error)
        own_answered.set()

    with view_finder.asked(objects) as ask, view_finder.asked(objects) as relaying:
        backend, relay = _helper_relaying(records, ask, relaying)
        relay.ask(_RELAYED_KEY.encode(), into)
        thread = threading.Thread(target=asks, args=(backend,), daemon=True)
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
    got = list[bytes]()

    with view_finder.asked(objects) as ask, view_finder.asked(objects) as relaying:
        backend, relay = _helper_relaying(records, ask, relaying)
        thread = threading.Thread(
            target=lambda: got.append(backend.read_bytes(str(placed))), daemon=True
        )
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


@pytest.mark.parametrize("refused", [False, True], ids=["answers-start", "relayed-answer-refused"])
def test_an_own_ask_is_answered_while_nothing_reads_a_relayed_answer_of_that_object(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, refused: bool
) -> None:
    """The relay a child makes has passed on a process's ask for an object of 300 KiB, more than
    a pipe holds, and reads no answer for a while, as after its last package; the child's own
    thread asks for the same object while it is read. Each answer is written apart, so the own
    ask gets the object's bytes while the relayed answer waits for its reader; where the system
    refuses the relayed answer's thread, that ask is answered as failed, and the own ask still
    gets its bytes."""
    large = bytes(range(256)) * 1200
    key = xxhash.xxh64(large).hexdigest()
    placed, records = _helper_placed(tmp_path, key)
    reading, released = threading.Event(), threading.Event()

    def before(_key: str) -> None:
        reading.set()
        released.wait(30)

    objects = _helper_objects(tmp_path, {key: large}, before)
    start = threading.Thread.start
    refusals = list[str]()

    def refusing(thread: threading.Thread) -> None:
        if refused and thread.name == "pivot-object-answer" and not refusals:
            refusals.append(thread.name)
            raise RuntimeError("can't start new thread")
        start(thread)

    monkeypatch.setattr(threading.Thread, "start", refusing)
    into = bytearray()
    got = list[bytes | OSError]()

    def asks(backend: restored_records.RecordsBackend) -> None:
        try:
            got.append(backend.read_bytes(str(placed)))
        except OSError as error:
            got.append(error)

    with view_finder.asked(objects) as ask, view_finder.asked(objects) as relaying:
        backend, relay = _helper_relaying(records, ask, relaying)
        thread = threading.Thread(target=asks, args=(backend,), daemon=True)
        try:
            relay.ask(key.encode(), into)
            assert reading.wait(10)
            thread.start()
            waits = time.monotonic() + 10
            while len(objects._waiting.get(key, ())) < 2 and time.monotonic() < waits:
                time.sleep(0.01)
            released.set()
            thread.join(5)
            answered = list(got)
        finally:
            released.set()
        _helper_answered(relay)
        thread.join(10)

    assert answered == [large]
    assert bytes(into) == (b"-\n" if refused else _helper_framed(large))
    assert refusals == (["pivot-object-answer"] if refused else [])


class _AlarmError(Exception):
    """What a program's signal handler raises."""


@pytest.mark.parametrize("cut", ["before-its-size-line", "mid-answer"])
def test_an_own_ask_a_programs_signal_cuts_off_leaves_no_answer_to_a_later_ask(
    tmp_path: pathlib.Path, cut: str
) -> None:
    """A program's `SIGALRM` handler raises out of the read of the child's own answer, before
    its size line or partway through its bytes: the rest of that answer, still to come, would be
    the next ask's answer, so the child's later asks fail without asking, as a read of a file
    that cannot be read does."""
    first, second = b"VALUE = 'first'\n", b"VALUE = 'second'\n"
    first_key, second_key = (xxhash.xxh64(data).hexdigest() for data in (first, second))
    paths = [str(tmp_path / "first.py"), str(tmp_path / "second.py")]
    records = {
        path: restored_records.record(0o100444, restored_records.digest_payload(key))
        for path, key in zip(paths, (first_key, second_key), strict=True)
    }
    (asks_read, asks_write), (answers_read, answers_write) = os.pipe(), os.pipe()
    backend = restored_records.RecordsBackend(records, path_walk, (asks_write, answers_read))
    framed = _helper_framed(first)
    given = 0 if cut == "before-its-size-line" else len(framed) - 4
    os.write(answers_write, framed[:given])

    def alarm(_signum: int, _frame: object) -> NoReturn:
        raise _AlarmError

    held = signal.signal(signal.SIGALRM, alarm)
    try:
        signal.setitimer(signal.ITIMER_REAL, 0.2)
        with pytest.raises(_AlarmError):
            backend.read_bytes(paths[0])
        os.write(answers_write, framed[given:] + _helper_framed(second))
        with pytest.raises(OSError, match="could not read"):
            backend.read_bytes(paths[1])
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, held)
        for fd in (asks_write, answers_read, answers_write):
            os.close(fd)
    with os.fdopen(asks_read, "rb") as asked:
        written = asked.read()

    assert written == first_key.encode() + b"\n"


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
    tmp_path: pathlib.Path,
) -> None:
    """A child whose report is due in 1 s bounds its own asks by that time (`bound_asks`,
    `origin_processes.readable_by`): its ask for an object whose read does not end while the test
    runs fails once that time passed, and its next ask fails at once."""
    placed, records = _helper_placed(tmp_path, _OWN_KEY)
    released = threading.Event()
    objects = _helper_objects(tmp_path, {_OWN_KEY: _OWN}, lambda _key: released.wait(30))
    ended = list[tuple[float, bytes | OSError]]()

    def asks(backend: restored_records.RecordsBackend) -> None:
        for _ in range(2):
            try:
                got: bytes | OSError = backend.read_bytes(str(placed))
            except OSError as error:
                got = error
            ended.append((time.monotonic(), got))

    with view_finder.asked(objects) as ask:
        backend = restored_records.RecordsBackend(records, path_walk, ask)
        thread = threading.Thread(target=asks, args=(backend,), daemon=True)
        started = time.monotonic()
        backend.bound_asks(origin_processes.readable_by(started + 1))
        try:
            thread.start()
            thread.join(5)
            answered = list(ended)
        finally:
            released.set()
        thread.join(10)

    assert [type(got) for _at, got in answered] == [OSError, OSError]
    first, second = (at - started for at, _got in answered)
    assert 0.9 < first < 3, first
    assert second - first < 0.5, second - first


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
    ran = cache.restore_from_cache(
        source, _RESTORED, root / "cache", checkout_mode=config.CheckoutMode.COPY
    )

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

    assert isinstance(foreseen, restore_record.Restored), foreseen
    assert (ran, predicted, (cached / "kept.txt").read_text()) == (True, True, "kept")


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
