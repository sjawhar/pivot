"""Pivot's answers to a child's asks for the bytes of an object its records name by digest alone
(`object_answers`): each object read once on a thread of its own (`ObjectBytes`), each answer
written apart, and the parent's end of the serve once the child ended (`_end_serve`)."""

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

from pivot import object_answers, restored_records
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
    objects = object_answers.ObjectBytes(published, frozenset({key}))

    with object_answers.asked(objects) as ask:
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
    line and its write (here: poll answers that a full pipe has room): the end writes nothing
    then and polls again, so it ends once the serve closes the answers, where a write that waits
    would wait for room that no reader of the asks makes."""
    asked_read, asked_write = os.pipe()
    answer_read, answer_write = os.pipe()
    os.set_blocking(asked_write, False)
    with contextlib.suppress(BlockingIOError):
        while True:
            os.write(asked_write, b"x\n" * 4096)
    os.set_blocking(asked_write, True)
    poll = select.poll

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
            ready = self._polled.poll(50)
            if self._writes and all(fd != asked_write for fd, _event in ready):
                ready.append((asked_write, select.POLLOUT))
            return ready

    monkeypatch.setattr(select, "poll", RoomOnTheAsks)
    ending = threading.Thread(
        target=object_answers._end_serve, args=(asked_write, answer_read), daemon=True
    )
    try:
        ending.start()
        threading.Timer(0.5, os.close, (answer_write,)).start()
        ending.join(5)
        ended = not ending.is_alive()
    finally:
        monkeypatch.undo()
        if ending.is_alive():
            os.read(asked_read, 65536)
        ending.join(10)
        for fd in (asked_read, asked_write, answer_read):
            os.close(fd)

    assert ended, "the end waited for room in the pipe of the asks"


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
