"""Content-addressed object layout and integrity checks shared by every remote backend.

A cache object with hash ``abcdef1234567890`` lives at ``<prefix>files/ab/cdef1234567890`` on
every remote, and every backend verifies downloaded bytes with the same streaming digest before
they reach the cache. A run-cache row lives at ``<prefix>ac/<stage name>/<run key>.json``, outside
``files/``, holds at most ``MAX_ROW_BYTES``, and every backend reads its bytes through
``read_row_body``. Changing the hash algorithm or the key layout changes this module only.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import contextvars
import functools
import io
import os
import queue
import re
import tempfile
import threading
from typing import TYPE_CHECKING, NamedTuple, Protocol

import xxhash

from pivot import config, exceptions
from pivot.storage import cache, lock, written_since

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator
    from pathlib import Path

_HEX_PATTERN = re.compile(r"[a-f0-9]{16}")
_RUN_KEY_PATTERN = re.compile(r"[a-f0-9]{64}")

# The most bytes a run-cache row may hold (``exceptions.RemoteRowTooLargeError``): a backend
# refuses a larger row before it reads a byte of it when the remote reports a length over this,
# and otherwise as soon as one byte past it has come (``read_row_body``). A row names a stage's
# outputs and reads, so a larger object at a row's key is no row this pivot wrote.
MAX_ROW_BYTES = 16 * 1024 * 1024


class UploadSource(NamedTuple):
    """An upload's source open for reading from its start (``open_upload``)."""

    body: io.BufferedIOBase
    size: int
    described: str
    """How an error names what was sent: the local file, or the bytes sent from memory."""


@contextlib.contextmanager
def open_upload(source: Path | bytes) -> Iterator[UploadSource]:
    """``source``, a local file or bytes held in memory, open for reading from its start through
    one interface, so every backend sends both the same way."""
    if isinstance(source, bytes):
        yield UploadSource(io.BytesIO(source), len(source), "the bytes sent")
        return
    with source.open("rb") as body:
        yield UploadSource(body, os.fstat(body.fileno()).st_size, "the local file")


def transfer_name(hash_: str, local: Path | bytes) -> str:
    """A transfer's name in its progress: its local file's name, or ``hash_`` for bytes sent from
    memory."""
    return hash_ if isinstance(local, bytes) else local.name


def validate_hash(cache_hash: str) -> None:
    """Validate hash is exactly 16 lowercase hex characters (xxhash64 format)."""
    if not _HEX_PATTERN.fullmatch(cache_hash):
        raise exceptions.RemoteError(
            f"Invalid cache hash '{cache_hash}': expected 16 lowercase hex characters"
        )


def hash_to_key(prefix: str, hash_: str) -> str:
    """Convert cache hash to remote object key (files/XX/YYYYYYYY...)."""
    return f"{prefix}files/{hash_[:2]}/{hash_[2:]}"


def key_to_hash(prefix: str, key: str) -> str | None:
    """Extract valid hash from remote object key, or None if not a valid cache file key.

    Returns None if the key doesn't match the expected structure or if the
    reconstructed hash isn't a valid 16-char lowercase hex string.
    """
    expected_prefix = f"{prefix}files/"
    if not key.startswith(expected_prefix):
        return None
    parts = key[len(expected_prefix) :].split("/")
    if len(parts) != 2 or not parts[0] or not parts[1]:
        return None
    hash_ = parts[0] + parts[1]
    if not _HEX_PATTERN.fullmatch(hash_):
        return None
    return hash_


def validate_run_key(run_key: str) -> None:
    """Refuse ``run_key`` with ValueError unless it is 64 lowercase hex characters, the whole
    SHA-256 a run key is (``run_history.stage_run_key``)."""
    if not _RUN_KEY_PATTERN.fullmatch(run_key):
        raise ValueError(f"Invalid run key {run_key!r}: expected 64 lowercase hex characters")


def run_cache_key(prefix: str, stage_name: str, run_key: str) -> str:
    """The remote object key of ``stage_name``'s run-cache row for ``run_key``.

    A row lives at ``<prefix>ac/<stage name>/<run key>.json``. A stage name holds only the
    characters a lock file's name may (``lock.stage_name_error``), and the run key is fixed-width
    hex, so the key needs no escaping. Raises ValueError, before any request, for a stage name no
    lock file could have or a run key ``validate_run_key`` refuses.
    """
    reason = lock.stage_name_error(stage_name)
    if reason is not None:
        raise ValueError(f"Invalid stage name {stage_name!r}: {reason}")
    validate_run_key(run_key)
    return f"{prefix}ac/{stage_name}/{run_key}.json"


def row_too_large(location: str, size: int) -> exceptions.RemoteRowTooLargeError:
    """The refusal of the row at ``location`` (its URL) that holds ``size`` bytes, more than
    ``MAX_ROW_BYTES``."""
    return exceptions.RemoteRowTooLargeError(
        f"{location} holds {size} bytes, more than the {MAX_ROW_BYTES} bytes a run-cache row may "
        + "hold"
    )


class RowVersion(NamedTuple):
    """A run-cache row's bytes as a backend read them, with the version they were read at.

    The version is never newer than the bytes, so a replace at it never overwrites a row the
    read did not see.
    """

    body: bytes
    version: str  # S3: the ETag as S3 returns it; GCS: str(generation)


async def _write_all_async(fd: int, data: bytes) -> None:
    """Write all bytes to fd off the loop, handling partial writes; a cancel waits for the write
    under way (``to_its_end``), so the caller's ``finally`` closes no descriptor a write still
    uses, whose number a later open could take."""
    written = 0
    while written < len(data):
        n = await to_its_end(functools.partial(os.write, fd, data[written:]))
        if n == 0:
            raise OSError("os.write returned 0")
        written += n


async def stream_to_fd(read_chunk: Callable[[], Awaitable[bytes]], fd: int) -> str:
    """Write every chunk ``read_chunk`` returns to fd until it returns b"".

    Returns the xxh64 integrity digest of everything written.
    """
    hasher = xxhash.xxh64()
    while chunk := await read_chunk():
        hasher.update(chunk)
        await _write_all_async(fd, chunk)
    return hasher.hexdigest()


class Reading[T](Protocol):
    """What a read into memory (``RemoteStorage.read_batch``) makes of one object's bytes, given
    to it chunk by chunk as they come: it holds what it needs of them, and no more."""

    def start(self) -> None:
        """A read of the object starts, or starts again from its first byte: forget every chunk
        given before."""
        ...

    def received(self, chunk: bytes) -> None:
        """The object's next chunk; raise to end the read as the object's failure."""
        ...

    def result(self) -> T:
        """What the object's bytes give, once all of them came and they hash to its key."""
        ...


class BytesReading:
    """The read into memory (``Reading``) of one object's whole bytes, as the run's download of
    it keeps them; ``result`` hands them over and holds them no more."""

    def __init__(self) -> None:
        self._data: bytearray = bytearray()

    def start(self) -> None:
        self._data = bytearray()

    def received(self, chunk: bytes) -> None:
        self._data += chunk

    def result(self) -> bytes:
        data = bytes(self._data)
        self._data = bytearray()
        return data


async def stream_to_reading[T](
    read_chunk: Callable[[], Awaitable[bytes]], reading: Reading[T]
) -> str:
    """Give ``reading`` every chunk ``read_chunk`` returns until it returns b"", from its start
    (``Reading.start``); return the xxh64 integrity digest of them."""
    hasher = xxhash.xxh64()
    reading.start()
    while chunk := await read_chunk():
        hasher.update(chunk)
        reading.received(chunk)
    return hasher.hexdigest()


async def read_row_body(
    read: Callable[[int], Awaitable[bytes]], location: str, *, chunk_size: int, timeout: float
) -> bytes:
    """The bytes of the row at ``location`` that ``read(n)`` returns, at most ``n`` at a time,
    until it returns b"": each read waits at most ``timeout`` (``asyncio.wait_for``, whose bare
    ``TimeoutError`` each backend reports), and a row over ``MAX_ROW_BYTES`` is refused
    (``row_too_large``) once one byte past it has come."""
    chunks = list[bytes]()
    received = 0
    # Asking no more than one byte past the limit holds at most that byte more than a row may
    # hold: each backend's read is aiohttp's StreamReader.read(n), which returns at most n bytes
    # (aiobotocore's StreamingBody.read and gcloud-aio's StreamResponse.read, printed with
    # inspect.getsource)
    while chunk := await asyncio.wait_for(
        read(min(chunk_size, MAX_ROW_BYTES + 1 - received)), timeout=timeout
    ):
        received += len(chunk)
        if received > MAX_ROW_BYTES:
            raise row_too_large(location, received)
        chunks.append(chunk)
    return b"".join(chunks)


def check_digest(expected_hash: str, actual_hash: str, location: str) -> None:
    """Raise RemoteError if the downloaded object at ``location`` is not ``expected_hash``.

    The digest detects accidental corruption during storage or transfer. It does not
    authenticate remote content.
    """
    if actual_hash != expected_hash:
        raise exceptions.RemoteError(
            f"Hash mismatch: expected {expected_hash}, got {actual_hash} for {location}. "
            + f"Delete {location} from the remote, then run `pivot push` on a machine whose "
            + "cache has a good copy."
        )


class _Steps:
    """A daemon thread that runs blocking calls one after another, in the order given, each in
    the context that gave it, until it is ended. A call given after the end runs at once on a
    daemon thread of its own, alongside any calls still queued before the end (``run``)."""

    def __init__(self) -> None:
        self._calls: queue.SimpleQueue[Callable[[], None] | None] = queue.SimpleQueue()
        self._lock: threading.Lock = threading.Lock()
        self._ended: bool = False
        threading.Thread(target=self._serve, name="pivot-blocking-io", daemon=True).start()

    def _serve(self) -> None:
        while (call := self._calls.get()) is not None:
            call()

    def run[T](self, call: Callable[[], T]) -> concurrent.futures.Future[T]:
        """What ``call`` returns or raises, once the thread ran it after the calls given before;
        once the thread was ended, which runs no call given after, on a daemon thread of its
        own, as a task made in a transfer that outlives it can still give one."""
        done = concurrent.futures.Future[T]()
        context = contextvars.copy_context()

        def ran() -> None:
            try:
                done.set_result(context.run(call))
            except BaseException as error:  # noqa: BLE001 - the awaiting task gets it
                done.set_exception(error)

        with self._lock:
            if not self._ended:
                self._calls.put(ran)
                return done
        threading.Thread(target=ran, name="pivot-blocking-io", daemon=True).start()
        return done

    def end(self) -> None:
        """End the thread once it ran the calls given before."""
        with self._lock:
            self._ended = True
            self._calls.put(None)


_transfer: contextvars.ContextVar[_Steps | None] = contextvars.ContextVar(
    "pivot_transfer_steps", default=None
)


@contextlib.contextmanager
def transfer_thread() -> Iterator[None]:
    """Run each blocking step awaited in this block (``to_its_end``) on one daemon thread,
    started here, so a transfer starts one thread however many reads or writes it makes, and the
    cleanup of a transfer that failed needs no thread the system could refuse, whose error would
    take the place of the transfer's own. ``RuntimeError`` where the thread cannot start."""
    steps = _Steps()
    token = _transfer.set(steps)
    try:
        yield
    finally:
        _transfer.reset(token)
        steps.end()


async def to_its_end[T](call: Callable[[], T]) -> T:
    """What ``call`` returns, run on the daemon thread of the transfer under way
    (``transfer_thread``), else on one of its own, so a blocking call holds up no other task of
    the loop, nor waits behind other calls (as on the loop's shared pool of fixed size), and
    awaited to its end even where the awaiting task is cancelled meanwhile, whose cancellation
    then goes on: a thread the task stopped waiting for would go on holding what ``call`` takes
    (a lock, a staged file) past the task's end. The end of the process waits for no such
    thread, as it waits for the loop of S3 requests only up to its close limit (``s3_loop``): a
    call still blocked then ends with the process, as a killed one does."""
    steps = _transfer.get()
    if steps is None:
        steps = _Steps()
        done = steps.run(call)
        steps.end()
    else:
        done = steps.run(call)
    running = asyncio.wrap_future(done)
    cancelled: asyncio.CancelledError | None = None
    while not running.done():
        try:
            await asyncio.wait([running])
        except asyncio.CancelledError as error:
            cancelled = error
    if cancelled is not None:
        if not running.cancelled():
            _ = running.exception()
        raise cancelled
    return running.result()


def _staged(stack: contextlib.ExitStack, local_path: Path, *, overwrite: bool) -> Path:
    """The empty temporary file ``atomic_download`` writes the object into, removed as ``stack``
    closes; for a cache object, staged under its prefix's lock (``cache.staged_cache_file``)."""
    if not overwrite:
        return stack.enter_context(cache.staged_cache_file(local_path))
    config.make_dirs(local_path.parent)
    # A directory another process removed after this run made it is made again
    fd, name = config.again_in_made_dir(
        local_path.parent,
        functools.partial(tempfile.mkstemp, dir=local_path.parent, prefix=".pivot_download_"),
    )
    os.close(fd)
    tmp_path = local_path.with_name(os.path.basename(name))
    stack.callback(tmp_path.unlink, missing_ok=True)
    return tmp_path


def _placed(tmp_path: Path, local_path: Path, *, overwrite: bool, readonly: bool) -> None:
    """The verified download at ``tmp_path`` placed at ``local_path``."""
    if readonly:
        os.chmod(tmp_path, 0o444)
    if overwrite:
        os.replace(tmp_path, local_path)
    else:
        written_since.sign(tmp_path)
        _ = cache.publish_cache_object(tmp_path, local_path)


async def atomic_download(
    local_path: Path,
    download_verified: Callable[[Path], Awaitable[None]],
    *,
    overwrite: bool,
    readonly: bool,
) -> None:
    """Place a verified download at ``local_path`` atomically.

    ``download_verified`` writes the object into the existing temporary file it is given and
    raises unless the bytes match their expected hash; only then does the file reach
    ``local_path``, so a failed or corrupt download leaves nothing behind. The staging, a wait
    for the cache prefix's lock included, each write of ``download_verified``
    (``stream_to_fd``), the placing and the cleanup run on one daemon thread the download starts
    (``transfer_thread``), so a download waiting for that lock holds up no other request of the
    loop, a cancelled download ends only once its staged file and lock are let go, and the
    cleanup of a failed one starts no thread whose refusal would hide why it failed. At the end
    of the process nothing waits for them: a cache object's staged file left then is swept as a
    killed download's is (``cache.staged_cache_file``), but the ``.pivot_download_*`` file
    staged beside any other ``local_path`` stays, as nothing sweeps that directory.

    Args:
        overwrite: Replace an existing file at local_path. When False, local_path is a cache
            object: an existing one is kept (another process may be hardlinking it), and the
            download is staged so a killed one is swept (``cache.staged_cache_file``).
        readonly: If True, set file permissions to 0o444 (for cache files).
    """
    with transfer_thread():
        stack = contextlib.ExitStack()
        try:
            tmp_path = await to_its_end(
                functools.partial(_staged, stack, local_path, overwrite=overwrite)
            )
            await download_verified(tmp_path)
            await to_its_end(
                functools.partial(
                    _placed, tmp_path, local_path, overwrite=overwrite, readonly=readonly
                )
            )
        finally:
            await to_its_end(stack.close)
