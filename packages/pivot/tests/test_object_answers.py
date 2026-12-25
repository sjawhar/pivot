"""Pivot's answers to a child's asks for the bytes of an object its records name by digest alone
(`object_answers`): each object read once on a thread of its own (`ObjectBytes`), a read that
raises or warns, each answer written apart, and the block that serves the child (`asked`) and
its end once the child ended (`_end_serve`)."""

import _thread
import contextlib
import logging
import os
import pathlib
import select
import threading
from typing import NoReturn, cast, override

import pytest
import xxhash

from pivot import library_logs, object_answers, path_walk, read_warnings, restored_records
from pivot.storage import cache
from tests import test_restored_records as records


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

    with object_answers.asked(records._helper_objects(tmp_path, {key: data})) as ask:
        assert ask is not None
        reader = restored_records._Reader(ask[1])
        os.write(ask[0], key.encode() + b"\n")
        first = _helper_answer(reader)
        os.write(ask[0], key.encode() + b"\n")
        second = _helper_answer(reader)

    assert (refused, first, second) == (
        ["pivot-object-read"],
        b"-\n",
        records._helper_framed(data),
    )


def test_a_read_that_cannot_start_is_logged_while_other_asks_are_answered(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The system refuses the thread of an object's read: its warning is logged with no ask
    held up, so an ask for another object made while it is logged is answered then."""
    data = b"VALUE = 1\n"
    key = xxhash.xxh64(data).hexdigest()
    objects = records._helper_objects(tmp_path, {key: data})
    start = threading.Thread.start

    def refusing(thread: threading.Thread) -> None:
        if thread.name == "pivot-object-read":
            raise RuntimeError("can't start new thread")
        start(thread)

    other = list[bytes | None]()
    answered_then = list[bool]()

    class Asking(logging.Handler):
        @override
        def emit(self, record: logging.LogRecord) -> None:
            del record
            asking = threading.Thread(
                target=objects.bytes_of,
                args=("f" * 16, cast("restored_records.Give", other.append)),
                daemon=True,
            )
            start(asking)
            asking.join(1)
            answered_then.append(not asking.is_alive())

    monkeypatch.setattr(threading.Thread, "start", refusing)
    handler = Asking()
    object_answers.logger.addHandler(handler)
    given = list[bytes | None]()
    try:
        objects.bytes_of(key, cast("restored_records.Give", given.append))
    finally:
        object_answers.logger.removeHandler(handler)

    assert answered_then == [True], "the other ask waited for the warning"
    assert (given, other) == ([None], [None])


def test_asks_again_for_an_object_while_it_is_read_keep_one_waiting(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A child asks 50 times for an object whose read does not end while the test runs, each ask
    ending the one before, then for an object no record names: each ended ask is answered as
    failed, and once the read ends, only the ask still due when the last ask came is given its
    bytes (on a thread of its own), not one for each ask."""
    data = b"VALUE = 1\n"
    key = xxhash.xxh64(data).hexdigest()
    released = threading.Event()
    start = threading.Thread.start
    started = list[threading.Thread]()

    def counted(thread: threading.Thread) -> None:
        started.append(thread)
        start(thread)

    def read_object(_key: str) -> bytes:
        released.wait(30)
        return data

    published = cache.Published(tmp_path / "cache", read_object=read_object)
    published.add_row([key], {})
    objects = object_answers.ObjectBytes(published, frozenset({key}))
    monkeypatch.setattr(threading.Thread, "start", counted)

    with object_answers.asked(objects) as ask:
        try:
            assert ask is not None
            reader = restored_records._Reader(ask[1])
            os.write(ask[0], (key + "\n").encode() * 50)
            ended = [_helper_answer(reader) for _ in range(49)]
            os.write(ask[0], b"0" * 16 + b"\n")
            ended += [_helper_answer(reader) for _ in range(2)]
        finally:
            released.set()
    for thread in started:
        thread.join(10)
    given = [thread.name for thread in started if thread.name == "pivot-object-answer"]

    assert ended == [b"-\n"] * 51
    assert given == ["pivot-object-answer"], len(given)


@pytest.mark.parametrize("refused", [False, True], ids=["threads-start", "no-thread-starts"])
def test_the_parents_end_of_a_serve_waits_for_no_write_of_that_serve(
    monkeypatch: pytest.MonkeyPatch, refused: bool
) -> None:
    """The serve writes an answer of 300 KiB, more than a pipe holds, to a child that reads none
    of it, and a process the child left fills the pipe of the asks: the parent's end of the serve
    (`object_answers._end_serve`) reads the answers off while it writes its end line, so the serve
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
            object_answers._end_serve(asked_write, answer_read)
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


def test_the_end_of_a_serve_waits_for_no_room_a_left_process_took_after_poll_found_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A process the child left fills the pipe of the asks between poll finding room for the end
    line and its write (here: poll answers that a full pipe has room). The end writes nothing
    then and polls again; once the serve (here a stand-in, which ends its answers at the end line)
    reads the asks off, the end writes its line, the serve reads it, and both end. A write that
    waits would wait for room that no reader of the asks makes, and an end that gave up its line
    after that refused write, or failed on it, would leave the serve waiting for it."""
    asked_read, asked_write = os.pipe()
    answer_read, answer_write = os.pipe()
    os.set_blocking(asked_write, False)
    with contextlib.suppress(BlockingIOError):
        while True:
            os.write(asked_write, b"x\n" * 4096)
    os.set_blocking(asked_write, True)
    poll = select.poll
    lied, polled_again, got_end = threading.Event(), threading.Event(), threading.Event()

    class RoomOnTheAsks:
        def __init__(self) -> None:
            self._polled: select.poll = poll()
            self._writes: bool = False

        def register(self, fd: int, events: int) -> None:
            self._writes = self._writes or fd == asked_write
            self._polled.register(fd, events)

        def unregister(self, fd: int) -> None:
            self._writes = self._writes and fd != asked_write
            self._polled.unregister(fd)

        def poll(self, _timeout: float | None = None) -> list[tuple[int, int]]:
            if lied.is_set():
                polled_again.set()
            ready = self._polled.poll(50)
            if self._writes and all(fd != asked_write for fd, _event in ready):
                ready.append((asked_write, select.POLLOUT))
                lied.set()
            return ready

    def serve() -> None:
        polled_again.wait(10)
        asks = b""
        while not asks.endswith(restored_records.END):
            asks += os.read(asked_read, 65536)
        got_end.set()
        os.close(answer_write)

    monkeypatch.setattr(select, "poll", RoomOnTheAsks)
    serving = threading.Thread(target=serve, daemon=True)
    ending = threading.Thread(
        target=object_answers._end_serve, args=(asked_write, answer_read), daemon=True
    )
    try:
        serving.start()
        ending.start()
        ending.join(5)
        ended = not ending.is_alive()
        delivered = got_end.is_set()
    finally:
        monkeypatch.undo()
        if not got_end.is_set():
            polled_again.set()
            os.set_blocking(asked_write, True)
            os.write(asked_write, restored_records.END)
        serving.join(10)
        ending.join(10)
        for fd in (asked_read, asked_write, answer_read):
            os.close(fd)

    assert (ended, delivered) == (True, True), "the end waited for room, or its line never came"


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
    placed, held = records._helper_placed(tmp_path, key)
    reading, released = threading.Event(), threading.Event()

    def before(_key: str) -> None:
        reading.set()
        released.wait(30)

    objects = records._helper_objects(tmp_path, {key: large}, before)
    start = threading.Thread.start
    refusals = list[str]()

    def refusing(thread: threading.Thread) -> None:
        if refused and thread.name == "pivot-object-answer" and not refusals:
            refusals.append(thread.name)
            raise RuntimeError("can't start new thread")
        start(thread)

    asked_for = threading.Semaphore(0)
    bytes_of = objects.bytes_of

    def spied(digest: str, give: restored_records.Give) -> None:
        bytes_of(digest, give)
        asked_for.release()

    monkeypatch.setattr(objects, "bytes_of", spied)
    monkeypatch.setattr(threading.Thread, "start", refusing)
    into = bytearray()

    with object_answers.asked(objects) as ask, object_answers.asked(objects) as relaying:
        backend, relay = records._helper_relaying(held, ask, relaying)
        thread, got = records._helper_asking(backend, placed)
        try:
            relay.ask(key.encode(), into)
            assert reading.wait(10)
            assert asked_for.acquire(timeout=10)
            thread.start()
            assert asked_for.acquire(timeout=10)
            released.set()
            thread.join(5)
            answered = list(got)
        finally:
            released.set()
        records._helper_answered(relay)
        thread.join(10)

    assert answered == [large]
    assert bytes(into) == (b"-\n" if refused else records._helper_framed(large))
    assert refusals == (["pivot-object-answer"] if refused else [])


_DATA = b"VALUE = 1\n"
_KEY = xxhash.xxh64(_DATA).hexdigest()


def _helper_child(
    root: pathlib.Path, keys: list[str], ask: tuple[int, int] | None
) -> restored_records.RecordsBackend:
    """A child's records of `proj/<key>.bin` for each of `keys`, a file of that object named by
    its digest alone, asking this process for its bytes on `ask`."""
    entries = {
        str(root / "proj" / f"{key}.bin"): restored_records.record(
            0o100444, restored_records.digest_payload(key)
        )
        for key in keys
    }
    return restored_records.RecordsBackend(entries, path_walk, ask)


def _helper_failing_reads(
    objects: dict[str, bytes], error: type[Exception]
) -> "cache.ObjectReader":
    def read(key: str) -> bytes | None:
        if key not in objects:
            raise error(f"no reader for {key}")
        return objects[key]

    return read


@pytest.mark.parametrize("error", [ValueError, OSError], ids=["value-error", "os-error"])
def test_an_ask_whose_read_raises_is_answered_as_failed_and_the_next_ask_served(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture, error: type[Exception]
) -> None:
    """A child asks for the bytes of two objects only a download of the run publishes. The
    remote read of the first raises. Pivot logs the error, under its module's logger, so a level
    or handler set for `pivot.object_answers` applies to it, and answers that ask as failed, then
    serves the second ask."""
    root = tmp_path.resolve()
    broken, kept = "0123456789abcdef", xxhash.xxh64(b"kept\n").hexdigest()
    published = cache.Published(
        root / "cache", read_object=_helper_failing_reads({kept: b"kept\n"}, error)
    )
    published.add_row([broken, kept], {})

    with object_answers.asked(
        object_answers.ObjectBytes(published, frozenset({broken, kept}))
    ) as ask:
        child = _helper_child(root, [broken, kept], ask)
        with pytest.raises(OSError, match="could not read"):
            child.read_bytes(str(root / "proj" / f"{broken}.bin"))
        read = child.read_bytes(str(root / "proj" / f"{kept}.bin"))

    assert read == b"kept\n"
    logged = [r for r in caplog.records if f"no reader for {broken}" in r.getMessage()]
    assert [record.name for record in logged] == [object_answers.__name__]


def _helper_library_then_failed_reads(key: str) -> bytes | None:
    logging.getLogger("botocore.credentials").warning("Found credentials for %s", key)
    raise ValueError(f"no reader for {key}")


@pytest.mark.usefixtures("reads_closed")
def test_a_failed_reads_warning_shows_where_a_run_keeps_its_libraries_records_for_the_stage(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A child asks for the bytes of an object whose remote read logs a library's record, then
    raises, inside a block that keeps the records of the libraries Pivot calls for the stage's
    output (`library_logs.kept_for_stage`, as a run's read of its remote's rows does). Through a
    handler that filters as the CLI's stderr handler does (`library_logs.shown`), the library's
    record does not show, and Pivot's warning about that read, its own record, shows."""
    root = tmp_path.resolve()
    broken = "0123456789abcdef"
    published = cache.Published(root / "cache", read_object=_helper_library_then_failed_reads)
    published.add_row([broken], {})
    caplog.handler.addFilter(library_logs.shown)

    with library_logs.kept_for_stage():
        objects = object_answers.ObjectBytes(published, frozenset({broken}))
        with (
            object_answers.asked(objects) as ask,
            pytest.raises(OSError, match="could not read"),
        ):
            _helper_child(root, [broken], ask).read_bytes(str(root / "proj" / f"{broken}.bin"))

    assert "Found credentials" not in caplog.text
    assert f"no reader for {broken}" in caplog.text


_HELD_LOGGER = read_warnings.holdable_logger("tests.test_object_answers.remote")


def _helper_warned_reads(key: str) -> bytes | None:
    _HELD_LOGGER.warning("Could not read object %s from the remote", key)
    return None


@pytest.mark.parametrize(
    ("held", "warned"),
    [
        pytest.param(True, False, id="a-context-that-holds-warnings-back"),
        pytest.param(False, True, id="a-context-that-shows-them"),
    ],
)
def test_a_childs_ask_warns_in_the_context_that_made_the_child(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture, held: bool, warned: bool
) -> None:
    """A child asks for the bytes of an object whose remote read fails and warns. Made where the
    command holds back the warnings of a stage it does not show (`pivot status` of a target, RPC
    `explain`), the ask's read warns nothing, as the same read in that context does; made where
    warnings show, it warns."""
    root = tmp_path.resolve()
    published = cache.Published(root / "cache", read_object=_helper_warned_reads)
    published.add_row([_KEY], {})
    caplog.set_level(logging.WARNING, logger=_HELD_LOGGER.name)

    with read_warnings.held_back_in_context() if held else contextlib.nullcontext():
        objects = object_answers.ObjectBytes(published, frozenset({_KEY}))
        with (
            object_answers.asked(objects) as ask,
            pytest.raises(OSError, match="could not read"),
        ):
            _helper_child(root, [_KEY], ask).read_bytes(str(root / "proj" / f"{_KEY}.bin"))

    assert (f"Could not read object {_KEY}" in caplog.text) is warned


def test_a_copy_of_a_childs_ask_end_left_open_does_not_hold_the_block(
    tmp_path: pathlib.Path,
) -> None:
    """A process a child's import started and left running holds a copy of the child's end of
    the pipe it asks on, which nothing closes until that process exits. The child asks once and
    ends; the block ends then, its serve with it, without waiting for the copy to close."""
    root = tmp_path.resolve()
    objects = records._helper_objects(root, {_KEY: _DATA})
    copies = list[int]()
    reads = list[bytes]()
    ended = threading.Event()

    def child_ends() -> None:
        with object_answers.asked(objects) as ask:
            assert ask is not None
            copies.append(os.dup(ask[0]))
            reads.append(
                _helper_child(root, [_KEY], ask).read_bytes(str(root / "proj" / f"{_KEY}.bin"))
            )
        ended.set()

    block = threading.Thread(target=child_ends, daemon=True)
    block.start()
    try:
        assert ended.wait(5), "the block waited for the copy of the child's end to close"
    finally:
        for fd in copies:
            os.close(fd)
        block.join(5)

    assert reads == [_DATA]


def test_a_block_whose_end_of_the_serve_is_interrupted_still_closes_its_ends_and_the_serve(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ctrl-C reaches the block while it ends the serve (`object_answers._end_serve`): the block
    still closes its own ends of the pipes, so the serve, whose asks then end, ends and closes
    its ends too, and the interrupt goes on."""
    root = tmp_path.resolve()
    objects = records._helper_objects(root, {_KEY: _DATA})
    running = set(threading.enumerate())
    held = list[int]()

    def interrupted(asked: int, answer: int) -> None:
        del asked, answer
        raise KeyboardInterrupt

    monkeypatch.setattr(object_answers, "_end_serve", interrupted)
    with pytest.raises(KeyboardInterrupt), object_answers.asked(objects) as ask:
        assert ask is not None
        held.extend(ask)
    serves = [thread for thread in threading.enumerate() if thread not in running]
    for thread in serves:
        thread.join(5)

    assert [thread.name for thread in serves if thread.is_alive()] == []
    for fd in held:
        with pytest.raises(OSError, match="Bad file descriptor"):
            os.fstat(fd)
