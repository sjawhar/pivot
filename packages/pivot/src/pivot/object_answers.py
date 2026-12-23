"""Pivot's answers to a child's asks for the bytes of an object its records name by digest alone
(`restored_records.digest_payload`): the pipes the child asks on, the serve that answers them
(`restored_records.serve`), its end once the child ended, and the reads of those objects, each
once, on threads of their own (`ObjectBytes`)."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import logging
import os
import select
import threading
from typing import TYPE_CHECKING

from pivot import restored_records

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pivot.storage import cache

logger = logging.getLogger(__name__)

# The most of a child's answers `_end_serve` drops at once: what a pipe holds by default.
_ANSWER_CHUNK = 65536


class ObjectBytes:
    """The bytes of each object a child's records name by digest alone
    (`restored_records.digest_payload`): those a download of the run publishes, or a lock read
    stores, which the cache lacks now (`cache.Published.file_bytes`), each read once, when a
    child first asks for them (`asked`), on a daemon thread of its own, so a slow read holds up no
    ask for another object. Each answer its read gives is written on a thread of its own, so an
    asker that stops reading its answers (a relay after its last package) holds up no other
    asker's. Nothing waits for a read whose asker is gone: it runs on, and where it finds the
    remote unreachable, the command's later reads skip the remote from whatever time it ends
    (`status._read_failed`)."""

    def __init__(self, published: cache.Published, digests: frozenset[str]) -> None:
        self._published: cache.Published = published
        self._digests: frozenset[str] = digests
        self._read: dict[str, bytes | None] = {}
        # What each read still running gives its bytes to.
        self._waiting: dict[str, list[restored_records.Give]] = {}
        self._lock: threading.Lock = threading.Lock()

    def bytes_of(self, digest: str, give: restored_records.Give) -> None:
        """Give `give` the bytes of object `digest`, one the records name; None for any other,
        and where none gives them: at once where they were read, else once their read ends. A
        raised read, and one whose thread cannot start, is logged and given as None; the child's
        later asks are answered, and an ask again of an object whose read could not start reads
        it then."""
        refused = None
        with self._lock:
            if digest in self._digests and digest not in self._read:
                refused = self._wait(digest, give)
                if refused is None:
                    return
            data = self._read.get(digest)
        if refused is not None:
            logger.warning(
                "Pivot could not start the read of object %s, which an interpreter it started "
                + "asked for: %s",
                digest,
                refused,
            )
        give(data)

    def _wait(self, digest: str, give: restored_records.Give) -> RuntimeError | None:
        """Have `give` wait for the read of `digest`, which starts now where none runs; why not,
        where its thread cannot start. Only the gives still due wait: each serve has one ask due
        at a time (`restored_records.serve`), so an object's asks again while it is read keep one
        each. Called holding the lock."""
        waiting = self._waiting.get(digest)
        if waiting is not None:
            waiting[:] = [held for held in waiting if held.due]
            waiting.append(give)
            return None
        try:
            # In a copy of this context, so a remote read's warning is held back where the
            # serve's context holds back a stage's warnings (`asked`).
            threading.Thread(
                target=contextvars.copy_context().run,
                args=(self._read_apart, digest),
                name="pivot-object-read",
                daemon=True,
            ).start()
        except RuntimeError as error:
            return error
        self._waiting[digest] = [give]
        return None

    def _read_apart(self, digest: str) -> None:
        """Read `digest`, then give its bytes to each ask that waits for them, each on a thread of
        its own (`_given_apart`); an asker whose thread cannot start is answered as failed here,
        once every other's thread started."""
        data = self._read_once(digest)
        with self._lock:
            self._read[digest] = data
            waiting = self._waiting.pop(digest)
        unstarted = [give for give in waiting if not self._given_apart(digest, give, data)]
        for give in unstarted:
            give(None)

    def _given_apart(self, digest: str, give: restored_records.Give, data: bytes | None) -> bool:
        """Give `give` `data` on a thread of its own, so the write of no other answer waits for
        it; False, logged, where that thread cannot start."""
        try:
            threading.Thread(
                target=give, args=(data,), name="pivot-object-answer", daemon=True
            ).start()
        except RuntimeError as error:
            logger.warning(
                "Pivot could not start the answer of object %s to an interpreter it started: %s",
                digest,
                error,
            )
            return False
        return True

    def _read_once(self, digest: str) -> bytes | None:
        try:
            return object_bytes(self._published, digest)
        except asyncio.CancelledError:
            # The process ends, which cancels its S3 requests.
            return None
        except Exception as error:  # noqa: BLE001 - the thread that reads an object a child asked for goes on
            logger.warning(
                "Pivot could not read object %s, which an interpreter it started asked for: %s",
                digest,
                error,
            )
            return None


def object_bytes(published: cache.Published, digest: str) -> bytes | None:
    """The bytes of object `digest` once the run's downloads ran; None where the object is
    missing. Other read errors propagate so `ObjectBytes` can name them."""
    try:
        return published.file_bytes(digest)
    except FileNotFoundError:
        return None


@contextlib.contextmanager
def asked(objects: ObjectBytes | None) -> Iterator[tuple[int, int] | None]:
    """The descriptors one child asks this process for the bytes of an object on and reads the
    answer from, which a thread of this process gives (`restored_records.serve`) until the block
    ends; None for records that name no object by digest alone. Pass both to the child, and leave
    this block once it ended: the block ends the serve (`_end_serve`), which a process the child
    left running with copies of its ends would otherwise keep waiting. Where the pipes or the
    serve's thread cannot be made, an `OSError`, none of them left open."""
    if objects is None:
        yield None
        return
    made = list[int]()
    try:
        made.extend(os.pipe())
        made.extend(os.pipe())
        asked_read, asked_write, answer_read, answer_write = made
        # In a copy of this context, so a remote read's warning is held back where this context
        # holds back a stage's warnings (`read_warnings.held_back_in_context`).
        server = threading.Thread(
            target=contextvars.copy_context().run,
            args=(restored_records.serve, asked_read, answer_write, objects.bytes_of),
            name="pivot-object-bytes",
            daemon=True,
        )
        try:
            server.start()
        except RuntimeError as error:
            raise OSError(
                f"Pivot could not start the answers to a child's asks: {error}"
            ) from error
    except BaseException:
        for fd in made:
            os.close(fd)
        raise
    try:
        yield asked_write, answer_read
    finally:
        try:
            _end_serve(asked_write, answer_read)
        finally:
            try:
                os.close(asked_write)
            finally:
                os.close(answer_read)
        server.join()


def _end_serve(asked_write: int, answer_read: int) -> None:
    """End the serve (`restored_records.serve`) of a child that ended, from this process's ends
    of its pipes: `asked_write`, the write end of the asks, and `answer_read`, the read end of the
    answers. A process the child started and left running can hold a copy of the child's ends,
    so the asks never end by themselves. The end line (`restored_records.END`) is written once
    poll finds room for it, while each answer is read off and dropped until the serve closes its
    end: the serve can wait to write an answer, so the end line may not wait for it. The write
    never waits, its descriptor made non-blocking: a process the child left that fills the pipe
    between poll and the write leaves it to the next poll. The copies that process holds share
    that mode, so its own asks fail at once where the pipe is full, as they would once the serve
    ended. The line is shorter than `PIPE_BUF`, so a write takes it whole or not at all."""
    os.set_blocking(asked_write, False)
    poller = select.poll()
    poller.register(answer_read, select.POLLIN)
    poller.register(asked_write, select.POLLOUT)
    while True:
        for fd, _event in poller.poll():
            if fd == asked_write:
                try:
                    os.write(asked_write, restored_records.END)
                except BlockingIOError:
                    continue
                except BrokenPipeError:
                    # A serve that already ended closed its end.
                    pass
                poller.unregister(asked_write)
            elif not os.read(answer_read, _ANSWER_CHUNK):
                return
