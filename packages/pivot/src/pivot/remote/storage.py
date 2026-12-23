from __future__ import annotations

import asyncio
import atexit
import concurrent.futures
import contextlib
import contextvars
import functools
import getpass
import logging
import os
import threading
from typing import TYPE_CHECKING, Literal, TypedDict, cast

from pivot import config, exceptions
from pivot.remote import batch, keys
from pivot.remote import config as remote_config

if TYPE_CHECKING:
    from collections.abc import (
        AsyncGenerator,
        AsyncIterator,
        Awaitable,
        Callable,
        Coroutine,
        Mapping,
        Sequence,
    )
    from pathlib import Path
    from types import CoroutineType
    from typing import Any

    import aioboto3
    import aiohttp
    from aiobotocore.config import AioConfig
    from aiobotocore.session import AioSession
    from botocore.exceptions import BotoCoreError, ClientError
    from types_aiobotocore_s3 import S3Client
    from types_aiobotocore_s3.type_defs import (
        GetObjectOutputTypeDef,
        HeadObjectOutputTypeDef,
        ObjectTypeDef,
    )

    from pivot.types import TransferResult

logger = logging.getLogger(__name__)

# Constants for S3 operations
STREAM_CHUNK_SIZE = 8 * 1024 * 1024  # 8MB chunks for streaming
STREAM_READ_TIMEOUT = 60  # Seconds to wait for each chunk read
# How long the end of the process waits for its S3 requests to stop (`_S3Loop.close`).
_S3_LOOP_CLOSE_S = 2.0
# The most cache hashes a listing gives the loop that awaits it at once (`S3Remote.iter_hashes`).
_HASHES_AT_ONCE = 1000


class _S3Loop:
    """The event loop, on a daemon thread of its own, that every S3 request of this process runs
    on (`_run_on_s3_loop`), each call a task of its own, whichever thread or loop asks for it: a
    remote's one session resolves its credentials there, once for all its calls (its clients are
    opened under a lock, `S3Remote._client`), where a session for each asking thread would resolve
    them again (an STS call, a `credential_process` run or an MFA prompt each), and the lock
    refreshable credentials take stays on this one loop, while a slow request holds up no other.
    Once it ended, as the process ends, it takes no request."""

    def __init__(self) -> None:
        self.pid: int = os.getpid()
        self.loop: asyncio.AbstractEventLoop = asyncio.new_event_loop()
        self._lock: threading.Lock = threading.Lock()
        self._ended: bool = False
        self._thread: threading.Thread = threading.Thread(
            target=self._serve, name="pivot-s3", daemon=True
        )
        try:
            self._thread.start()
        except BaseException:
            self.loop.close()
            raise

    def run[T](self, work: Coroutine[object, object, T]) -> _Request[T]:
        """`work`, run as a task on the loop; a `RemoteError`, with `work` closed, once it
        ended."""
        with self._lock:
            if self._ended:
                work.close()
                raise exceptions.RemoteError("Pivot's S3 requests have ended: the process ends")
            return _Request(self.loop, work)

    def _serve(self) -> None:
        """Run the loop until it is stopped (`close`); then, on this same thread, cancel each
        request still running, close its asynchronous generators and close it: a request that
        held the loop past the wait of `close` is cancelled once it lets go, and no task is left
        pending in a loop that ended."""
        self.loop.run_forever()
        running = asyncio.all_tasks(self.loop)
        for task in running:
            task.cancel()
        if running:
            self.loop.run_until_complete(asyncio.gather(*running, return_exceptions=True))
        self.loop.run_until_complete(self.loop.shutdown_asyncgens())
        self.loop.close()

    def close(self) -> None:
        """Take no request more, and stop the loop, whose thread cancels each request still
        running and closes the loop (`_serve`), waiting for that at most `_S3_LOOP_CLOSE_S`: a
        request that holds the loop, which no cancel reaches, holds up no end of the process."""
        if self.pid != os.getpid():
            return
        with self._lock:
            if self._ended:
                return
            self._ended = True
        self.loop.call_soon_threadsafe(self.loop.stop)
        self._thread.join(_S3_LOOP_CLOSE_S)


class _Request[T]:
    """An S3 request's task on the loop of S3 requests (`_S3Loop.run`), asked for from another
    thread: its outcome, set once the task ended, and its cancel, after which that outcome still
    comes only once the task ended, so the caller can wait for what the request does as it is
    cancelled (`_run_on_s3_loop`)."""

    def __init__(self, loop: asyncio.AbstractEventLoop, work: Coroutine[object, object, T]) -> None:
        self.outcome: concurrent.futures.Future[T] = concurrent.futures.Future()
        self._loop: asyncio.AbstractEventLoop = loop
        self._task: asyncio.Task[T] | None = None
        loop.call_soon_threadsafe(self._start, work)

    def _start(self, work: Coroutine[object, object, T]) -> None:
        self._task = self._loop.create_task(work)
        self._task.add_done_callback(self._ended)

    def _ended(self, task: asyncio.Task[T]) -> None:
        if task.cancelled():
            self.outcome.cancel()
        elif (error := task.exception()) is not None:
            self.outcome.set_exception(error)
        else:
            self.outcome.set_result(task.result())

    def cancel(self) -> None:
        """Cancel the task, from any thread; a loop that already closed cancelled it as it
        ended (`_S3Loop._serve`)."""
        with contextlib.suppress(RuntimeError):
            self._loop.call_soon_threadsafe(self._cancel)

    def _cancel(self) -> None:
        if self._task is not None:
            self._task.cancel()


_s3_loop: _S3Loop | None = None
_s3_loop_lock = threading.Lock()


def _s3_loop_here() -> _S3Loop:
    """This process's loop of S3 requests (`_S3Loop`), made at its first request, and stopped as
    the process ends; a `RemoteError` where its thread cannot start, as a remote that cannot be
    reached is one, and a later request tries again."""
    global _s3_loop
    with _s3_loop_lock:
        if _s3_loop is None:
            try:
                _s3_loop = _S3Loop()
            except RuntimeError as error:
                raise exceptions.RemoteError(
                    f"Pivot could not start the thread of its S3 requests: {error}"
                ) from error
            atexit.register(_s3_loop.close)
        return _s3_loop


def _forget_s3_loop() -> None:
    """In a forked child: no loop of S3 requests yet, as the thread that ran the parent's is not
    in the fork, and its lock free, whichever thread of the parent held it."""
    global _s3_loop, _s3_loop_lock
    _s3_loop = None
    _s3_loop_lock = threading.Lock()


os.register_at_fork(after_in_child=_forget_s3_loop)


class _Asking:
    """The loop that asked for an S3 request the loop of S3 requests runs, which asks the MFA
    code the request's credentials need on its own thread (`_prompted`): an interrupt there ends
    the prompt as `getpass` ends it, with the terminal's echo restored, where a prompt on the
    daemon thread of the loop of S3 requests would be left reading with echo off as the process
    ends. The loop of S3 requests waits for the code; once the asking loop gave the request up,
    no code is waited for."""

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop: asyncio.AbstractEventLoop = loop
        self._lock: threading.Lock = threading.Lock()
        self._answers: list[concurrent.futures.Future[str]] = []
        self._ended: bool = False

    def ask(self, prompt: str) -> str:
        """The code `prompt` asks for, asked on the asking loop's thread (`_prompt_for`)."""
        answer = concurrent.futures.Future[str]()
        with self._lock:
            if self._ended:
                raise EOFError("the S3 request that needs an MFA code was given up")
            self._answers.append(answer)
        try:
            self.loop.call_soon_threadsafe(_prompt_for, answer, prompt)
        except RuntimeError as error:
            raise EOFError("the loop that asked for the S3 request has ended") from error
        return answer.result()

    def end(self, _request: object) -> None:
        """The asking loop has the request's outcome, or gave it up: no code is waited for."""
        with self._lock:
            self._ended = True
            answers = list(self._answers)
        for answer in answers:
            answer.cancel()


_asking: contextvars.ContextVar[_Asking | None] = contextvars.ContextVar(
    "pivot_s3_asking", default=None
)


def _prompt_for(answer: concurrent.futures.Future[str], prompt: str) -> None:
    """On the asking loop's thread: give `answer` the code `getpass` reads for `prompt`; where
    the prompt ends with none (an interrupt), fail `answer` and let the interrupt go on there."""
    if answer.done():
        return
    try:
        code = getpass.getpass(prompt)
    except BaseException:
        with contextlib.suppress(concurrent.futures.InvalidStateError):
            answer.set_exception(EOFError("the MFA prompt ended with no code"))
        raise
    with contextlib.suppress(concurrent.futures.InvalidStateError):
        answer.set_result(code)


def _prompted(prompt: str) -> str:
    """The MFA code an assume-role profile's credentials need, botocore's prompter for each
    remote's session (`_asked_on_the_asking_thread`): asked on the thread of the loop that asked
    for the S3 request (`_Asking`), here where none did."""
    asking = _asking.get()
    return getpass.getpass(prompt) if asking is None else asking.ask(prompt)


def _asked_on_the_asking_thread(session: AioSession) -> None:
    """Have `session` ask the MFA code of an assume-role profile through `_prompted`. botocore
    takes a prompter only as it makes the provider, which aiobotocore makes with none, so the
    provider's own is replaced before the session first resolves credentials."""
    resolver = session.get_component("credential_provider")
    assume_role = resolver.get_provider("assume-role")
    assume_role._prompter = _prompted


async def _run_on_s3_loop[T](make: Callable[[], Coroutine[object, object, T]]) -> T:
    """What the coroutine `make` makes gives, made only once this process's loop of S3 requests
    stands (`_s3_loop_here`) and run on it, whichever loop awaits it, which asks any MFA code the
    request needs (`_Asking`); a `RemoteError` where the loop of S3 requests cannot start or
    ended. A caller cancelled while it waits cancels the request, and its cancellation goes on
    only once the request ended: a download's staged file is removed, and no progress callback
    or result of the request comes, after it."""
    s3_loop = _s3_loop_here()
    caller = asyncio.get_running_loop()
    if caller is s3_loop.loop:
        return await make()
    asking = _Asking(caller)
    token = _asking.set(asking)
    try:
        request = s3_loop.run(make())
    finally:
        _asking.reset(token)
    request.outcome.add_done_callback(asking.end)
    outcome = asyncio.wrap_future(request.outcome)
    try:
        return await asyncio.shield(outcome)
    except asyncio.CancelledError:
        asking.end(None)
        request.cancel()
        while not outcome.done():
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.wait([outcome])
        raise


def _s3_client_method[**P, T](
    method: Callable[P, Coroutine[object, object, T]],
) -> Callable[P, CoroutineType[Any, Any, T]]:
    """`method`, an `S3Remote` call that opens a client, run on the loop of S3 requests
    (`_run_on_s3_loop`), the one loop where a client opens (`S3Remote._client`)."""

    @functools.wraps(method)
    async def on_loop(*args: P.args, **kwargs: P.kwargs) -> T:
        return await _run_on_s3_loop(lambda: method(*args, **kwargs))

    return on_loop


async def _taken[T](items: AsyncIterator[T], count: int) -> list[T]:
    """The next `count` items of `items`, fewer where it ends first."""
    taken = list[T]()
    async for item in items:
        taken.append(item)
        if len(taken) >= count:
            break
    return taken


class _MultipartPart(TypedDict):
    """Part info for S3 multipart upload."""

    PartNumber: int
    ETag: str


def _get_s3_config() -> AioConfig:
    """S3 client config with the current project's retries and connect timeout, read anew for
    each client: one process can read several projects (``pivot.api``) or reload its config."""
    from aiobotocore.config import AioConfig

    return AioConfig(
        retries={"max_attempts": config.get_remote_retries()},
        connect_timeout=config.get_remote_connect_timeout(),
        read_timeout=STREAM_READ_TIMEOUT,
    )


def _error_code(e: ClientError) -> str | None:
    """The error code of S3's answer (``NoSuchKey``, ``PreconditionFailed``, ...)."""
    return e.response.get("Error", {}).get("Code")


def _http_status(e: ClientError) -> int | None:
    """The HTTP status of S3's answer."""
    return e.response.get("ResponseMetadata", {}).get("HTTPStatusCode")


def _is_not_found_error(e: ClientError) -> bool:
    """Check if botocore ClientError is a 404 Not Found."""
    return _error_code(e) == "404"


_AUTH_ERROR_CODES = frozenset(
    {
        "ExpiredTokenException",
        "ExpiredToken",
        "InvalidIdentityToken",
        "InvalidGrantException",
        "UnrecognizedClientException",
        "InvalidClientTokenId",
        "SignatureDoesNotMatch",
    }
)

_AUTH_ERROR_MESSAGE = (
    "AWS credentials are expired or invalid. "
    "Run 'aws sso login' to refresh your credentials, or check your AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY."
)


def _is_auth_error(e: ClientError) -> bool:
    """Check if botocore ClientError is an authentication error."""
    return _error_code(e) in _AUTH_ERROR_CODES


# The storage classes whose objects S3 serves no GET of until a restore of the object completes;
# Glacier Instant Retrieval (GLACIER_IR) serves its objects at once, as STANDARD does
_ARCHIVE_CLASSES = frozenset({"GLACIER", "DEEP_ARCHIVE"})
# Intelligent-Tiering, whose objects in its opt-in archive tiers (a HEAD's ArchiveStatus) S3 serves
# no GET of until a restore completes; in its other tiers, at once. A listing names the class but
# not the tier
_TIERED_CLASS = "INTELLIGENT_TIERING"
_ARCHIVE_TIERS = frozenset({"ARCHIVE_ACCESS", "DEEP_ARCHIVE_ACCESS"})
# The classes of the objects a listing cannot answer for: only a HEAD gives their tier and
# restore state
_HEADED_CLASSES = _ARCHIVE_CLASSES | {_TIERED_CLASS}


def _served(storage_class: str | None, archive_status: str | None, restored: bool) -> batch.Held:
    """Whether S3 serves a GET of an object it holds in ``storage_class`` (None: STANDARD, which S3
    leaves out) and, in Intelligent-Tiering, in the tier ``archive_status`` names (None: one read
    at once), ``restored`` where a restore of it completed: True, else why not."""
    if restored:
        return True
    if storage_class in _ARCHIVE_CLASSES:
        return batch.Unreadable(f"archived in {storage_class} with no completed restore")
    if storage_class == _TIERED_CLASS and archive_status in _ARCHIVE_TIERS:
        return batch.Unreadable(
            f"archived in the {archive_status} tier of {storage_class} with no completed restore"
        )
    return True


# The error codes of a conditional row write whose condition failed: a create finds a row there
# (412); a replace finds the row rewritten (412) or deleted (404) since the version it names.
_CREATE_REFUSALS = frozenset({"PreconditionFailed"})
_REPLACE_REFUSALS = frozenset({"PreconditionFailed", "NoSuchKey"})
# S3's 409 to two conditional writes of one key at once; botocore does not retry it
_CONDITIONAL_CONFLICT = "ConditionalRequestConflict"


def _unreachable(
    why: str, action: Literal["read", "write"], location: str
) -> exceptions.RemoteUnreachableError:
    """The error of a run-cache row request to ``action`` ``location`` that S3 cannot be reached
    for, worded by ``why``; on a read, a run reads no more rows from the remote."""
    return exceptions.RemoteUnreachableError(
        f"Cannot reach S3 to {action} {location}: {why}. Check network connectivity."
    )


def _row_error(
    e: BotoCoreError | ClientError, action: Literal["read", "write"], location: str
) -> exceptions.RemoteConnectionError:
    """An actionable error for a run-cache row request to ``action`` ``location``.

    ``RemoteUnreachableError`` when no connection could be made after ``remote.retries`` retries
    (botocore's ``ConnectionError``: DNS, refused, connect timeout, proxy, TLS, a reset before
    S3's answer began); the credentials message for missing or rejected credentials;
    ``RemoteAccessDeniedError`` with the location and the fix for a refusal (403); any other
    failure with S3's answer. Among those, none a ``ConnectionError``: a connection S3 closed
    with no answer (``ConnectionClosedError``), one that broke under the body
    (``ResponseStreamingError``), and a write that timed out (``ReadTimeoutError``: S3 may have
    stored it).
    """
    from botocore import exceptions as botocore_exc

    if isinstance(e, botocore_exc.ConnectionError):
        return _unreachable(str(e), action, location)
    if isinstance(e, botocore_exc.NoCredentialsError):
        return exceptions.RemoteConnectionError(_AUTH_ERROR_MESSAGE)
    if isinstance(e, botocore_exc.ClientError):
        if _is_auth_error(e):
            return exceptions.RemoteConnectionError(_AUTH_ERROR_MESSAGE)
        if _http_status(e) == 403:
            return exceptions.RemoteAccessDeniedError(
                f"Access denied to {action} {location}. Check AWS credentials."
            )
    return exceptions.RemoteConnectionError(f"S3 {action} error for {location}: {e}")


def _lookup_error(e: BotoCoreError | ClientError, error: str) -> exceptions.RemoteConnectionError:
    """The error of a request that asks S3 about its cache objects (a HEAD, a listing page) and
    raised ``e``: ``RemoteUnreachableError`` where it ends in botocore's ``ConnectionError`` after
    ``remote.retries`` retries, as ``_get_object``'s does, so a caller that asks S3 no more after
    one such failure stops whichever request met it; the credentials message for missing or
    rejected credentials; ``S3 <error>: <cause>`` for every other failure, botocore's own (a read
    that timed out, a connection S3 closed with no answer) included."""
    from botocore import exceptions as botocore_exc

    if isinstance(e, botocore_exc.ConnectionError):
        return exceptions.RemoteUnreachableError(f"Cannot reach S3: {e}")
    if isinstance(e, botocore_exc.NoCredentialsError) or (
        isinstance(e, botocore_exc.ClientError) and _is_auth_error(e)
    ):
        return exceptions.RemoteConnectionError(_AUTH_ERROR_MESSAGE)
    return exceptions.RemoteConnectionError(f"S3 {error}: {e}")


def _row_stream_error(
    e: aiohttp.ClientError | OSError | TimeoutError, location: str
) -> exceptions.RemoteConnectionError:
    """The error of a run-cache row read whose failure botocore does not wrap: an aiohttp error
    of the body stream (a payload that broke off), an OS error or a timeout.
    ``RemoteUnreachableError`` for a body read that waited past ``STREAM_READ_TIMEOUT`` (the
    per-chunk ``wait_for``'s bare ``TimeoutError``); this read's error otherwise."""
    # aiobotocore raises a body read's aiohttp ClientConnectionError as ResponseStreamingError
    # and its timeout as AioReadTimeoutError, so neither comes here (the source of aiobotocore
    # 2.25.1's StreamingBody.read, printed with inspect.getsource)
    if isinstance(e, TimeoutError):
        return _unreachable(f"S3 sent no bytes of it for {STREAM_READ_TIMEOUT} s", "read", location)
    return exceptions.RemoteConnectionError(f"S3 read error for {location}: {e}")


async def _stream_download_to_fd(
    response: GetObjectOutputTypeDef,
    fd: int,
) -> str:
    """Stream S3 response body to fd and return its xxh64 integrity digest."""
    stream = response["Body"]
    try:
        return await keys.stream_to_fd(
            lambda: asyncio.wait_for(stream.read(STREAM_CHUNK_SIZE), timeout=STREAM_READ_TIMEOUT),
            fd,
        )
    finally:
        with contextlib.suppress(Exception):
            stream.close()  # pyright: ignore[reportUnknownMemberType]


async def _stream_download_to_reading[T](
    response: GetObjectOutputTypeDef, reading: keys.Reading[T]
) -> str:
    """Give ``reading`` an S3 response body (``keys.stream_to_reading``); return its xxh64
    integrity digest."""
    stream = response["Body"]
    try:
        return await keys.stream_to_reading(
            lambda: asyncio.wait_for(stream.read(STREAM_CHUNK_SIZE), timeout=STREAM_READ_TIMEOUT),
            reading,
        )
    finally:
        with contextlib.suppress(Exception):
            stream.close()  # pyright: ignore[reportUnknownMemberType]


async def _get_object(s3: S3Client, bucket: str, key: str) -> GetObjectOutputTypeDef:
    """S3's answer to a get of the cache object bucket/key, its body unread.

    A request that ends in botocore's ``ConnectionError`` after ``remote.retries`` retries (DNS
    failure, refused, connect timeout, a proxy or TLS failure, or a connection reset, which
    aiobotocore reports the same way) raises ``RemoteUnreachableError``: the remote, not this
    object, is unusable. Any other failure is this object's error.
    """
    from botocore import exceptions as botocore_exc

    try:
        return await s3.get_object(Bucket=bucket, Key=key)
    except botocore_exc.ConnectionError as exc:
        raise exceptions.RemoteUnreachableError(f"Failed to download from S3: {exc}") from exc
    except Exception as exc:
        error_str = str(exc)
        if "NoSuchKey" in error_str or "404" in error_str:
            raise exceptions.RemoteError(f"Remote cache file not found: {bucket}/{key}") from exc
        if "AccessDenied" in error_str or "403" in error_str:
            raise exceptions.RemoteError(
                f"Access denied to {bucket}/{key}. Check AWS credentials."
            ) from exc
        raise exceptions.RemoteError(f"Failed to download from S3: {exc}") from exc


async def _download_verified(
    s3: S3Client, bucket: str, key: str, dest: Path, expected_hash: str
) -> None:
    """Stream bucket/key (``_get_object``) into the existing file ``dest`` and check its xxh64
    digest."""
    response = await _get_object(s3, bucket, key)
    fd = os.open(dest, os.O_WRONLY | os.O_TRUNC)
    try:
        actual_hash = await _stream_download_to_fd(response, fd)
    finally:
        with contextlib.suppress(OSError):
            os.close(fd)
    keys.check_digest(expected_hash, actual_hash, f"{bucket}/{key}")


async def _read_verified[T](
    s3: S3Client, bucket: str, key: str, expected_hash: str, reading: keys.Reading[T]
) -> T:
    """What ``reading`` makes of the bytes of bucket/key (``_get_object``), given to it as they
    come, once their xxh64 digest is ``expected_hash``; failures as ``_download_verified``'s."""
    response = await _get_object(s3, bucket, key)
    actual_hash = await _stream_download_to_reading(response, reading)
    keys.check_digest(expected_hash, actual_hash, f"{bucket}/{key}")
    return reading.result()


async def _stream_upload(
    s3: S3Client,
    bucket: str,
    key: str,
    source: Path | bytes,
) -> None:
    """Upload a local file, or bytes held in memory, to S3: one ``put_object`` up to
    ``STREAM_CHUNK_SIZE``, a multipart upload above it, so a large file is never read whole.
    Each read of the file runs on a thread of its own (``keys.to_its_end``), so a slow disk
    holds up no other request on the loop of S3 requests, and a cancel waits for the read under
    way before the file is closed."""
    with keys.open_upload(source) as opened:
        if opened.size <= STREAM_CHUNK_SIZE:
            body = await keys.to_its_end(opened.body.read)
            await s3.put_object(Bucket=bucket, Key=key, Body=body)
            return

        # For large files, use multipart upload
        mpu = await s3.create_multipart_upload(Bucket=bucket, Key=key)
        upload_id: str = mpu["UploadId"]
        parts = list[_MultipartPart]()

        try:
            part_number = 0
            while chunk := await keys.to_its_end(
                functools.partial(opened.body.read, STREAM_CHUNK_SIZE)
            ):
                part_number += 1
                part_response = await s3.upload_part(
                    Bucket=bucket,
                    Key=key,
                    UploadId=upload_id,
                    PartNumber=part_number,
                    Body=chunk,
                )
                parts.append(_MultipartPart(PartNumber=part_number, ETag=part_response["ETag"]))

            await s3.complete_multipart_upload(
                Bucket=bucket,
                Key=key,
                UploadId=upload_id,
                MultipartUpload={"Parts": parts},  # pyright: ignore[reportArgumentType] - _MultipartPart is compatible with CompletedPartTypeDef
            )
        except Exception:
            try:
                await s3.abort_multipart_upload(Bucket=bucket, Key=key, UploadId=upload_id)
            except Exception as abort_error:
                reason = exceptions.describe_error(abort_error)
                logger.warning(f"Failed to abort multipart upload {upload_id}: {reason}")
            raise


class S3Remote:
    """Async S3 remote storage backend.

    One aioboto3 session, reused across all methods, each of which runs on the process's loop of
    S3 requests (``_S3Loop``), whichever thread or loop calls it: refreshable credentials hold an
    ``asyncio.Lock`` that only the event loop which took it can wait on. Each method creates its
    own S3 client via ``async with self._client()``, with a fresh connection pool; clients are
    opened one at a time, so the first, which resolves the session's credentials and loads the
    service's description, ends before a later one, which reuses both: the remote resolves its
    credentials once in a process for every call, concurrent first calls and the object reads
    Pivot asks for on several threads at once (``object_answers.ObjectBytes``) included. Batch
    methods share a single client across concurrent tasks.
    """

    _bucket: str
    _prefix: str
    _session: aioboto3.Session
    _opening: tuple[asyncio.AbstractEventLoop, asyncio.Lock] | None

    def __init__(self, url: str) -> None:
        """Initialize S3 remote from s3://bucket/prefix URL."""
        try:
            import aioboto3
        except ModuleNotFoundError:
            raise exceptions.RemoteError(
                "aioboto3 is required for S3 remote storage. Install with: pip install pivot[s3]"
            ) from None

        scheme, bucket, prefix = remote_config.validate_remote_url(url)
        if scheme is not remote_config.RemoteScheme.S3:
            raise exceptions.InvalidRemoteURLError(
                f"Not an S3 URL: {url}. Expected format: s3://bucket/prefix"
            )
        self._bucket = bucket
        self._opening = None
        self._prefix = prefix.rstrip("/") + "/" if prefix else ""
        try:
            import aiobotocore.session

            botocore_session = aiobotocore.session.get_session()
            # Reads the AWS profile, so AWS_PROFILE naming a missing profile fails here
            _asked_on_the_asking_thread(botocore_session)
            self._session = aioboto3.Session(botocore_session=botocore_session)
        except Exception as e:  # no session means no S3 access at all
            raise exceptions.RemoteConnectionError(
                f"Cannot set up S3 access for {self.url}: {e}"
            ) from e

    @property
    def bucket(self) -> str:
        return self._bucket

    @property
    def prefix(self) -> str:
        return self._prefix

    @property
    def url(self) -> str:
        """Normalized S3 URL for identity comparison."""
        if self._prefix:
            return f"s3://{self._bucket}/{self._prefix.rstrip('/')}"
        return f"s3://{self._bucket}"

    @contextlib.asynccontextmanager
    async def _client(self) -> AsyncIterator[S3Client]:
        """An S3 client from the instance's session, for one method call, opened only on the loop
        of S3 requests (a method that opens one is an ``_s3_client_method``; anywhere else this
        raises ``RuntimeError``) and under the instance's lock there: aiobotocore keeps the
        credentials a session resolves only once their resolution returned, so clients opened at
        once would each resolve them (a ``credential_process`` run or an MFA prompt each).

        A client that cannot start (an invalid AWS_ENDPOINT_URL, for example) raises
        ``RemoteConnectionError``, as the GCS backend does, so a caller that reports each file's
        result keeps reporting them.
        """
        loop = asyncio.get_running_loop()
        if _s3_loop is None or loop is not _s3_loop.loop:
            raise RuntimeError(
                "An S3 client opened off the loop of S3 requests (_s3_client_method)"
            )
        # A forked child's loop is another, where the parent's lock may be held by a task the
        # child lacks
        if self._opening is None or self._opening[0] is not loop:
            self._opening = (loop, asyncio.Lock())
        client_config = _get_s3_config()
        async with contextlib.AsyncExitStack() as stack:
            try:
                async with self._opening[1]:
                    s3 = await stack.enter_async_context(
                        self._session.client("s3", config=client_config)
                    )
            except Exception as e:  # no client means no S3 access at all
                raise exceptions.RemoteConnectionError(
                    f"Cannot set up S3 access for {self.url}: {e}"
                ) from e
            yield s3

    async def _head(self, s3: S3Client, hash_: str, error: str) -> HeadObjectOutputTypeDef | None:
        """S3's answer to a HEAD of the cache object ``hash_``, None when S3 has no such object;
        any other failure raises ``_lookup_error``'s error, that object's alone but where no
        connection could be made."""
        from botocore import exceptions as botocore_exc

        try:
            return await s3.head_object(
                Bucket=self._bucket,
                Key=keys.hash_to_key(self._prefix, hash_),
            )
        except botocore_exc.ClientError as e:
            if _is_not_found_error(e):
                return None
            raise _lookup_error(e, error) from e
        except botocore_exc.BotoCoreError as e:
            raise _lookup_error(e, error) from e

    async def _head_exists(self, s3: S3Client, hash_: str, error: str) -> bool:
        """HEAD the cache object ``hash_`` (``_head``, failing as it fails)."""
        return await self._head(s3, hash_, error) is not None

    async def _head_readable(self, s3: S3Client, hash_: str) -> batch.Held:
        """Whether S3 holds the cache object ``hash_`` and serves a GET of it (``_served``), from
        one HEAD (``_head``, failing as ``bulk_exists``'s HEAD fails): its ``StorageClass``, its
        ``ArchiveStatus`` (an Intelligent-Tiering object's archive tier), and its ``Restore``
        header, which says ``ongoing-request="false"`` once a restore completed."""
        head = await self._head(s3, hash_, f"HEAD error for {hash_}")
        if head is None:
            return False
        # The stubs call these required; S3 leaves out a STANDARD object's class, the tier of an
        # object outside an archive tier, and the header of an object no restore was asked for
        storage_class = cast("str | None", head.get("StorageClass"))
        archive_status = cast("str | None", head.get("ArchiveStatus"))
        restore = cast("str | None", head.get("Restore"))
        restored = restore is not None and 'ongoing-request="false"' in restore
        return _served(storage_class, archive_status, restored)

    async def _head_size(self, s3: S3Client, hash_: str) -> int | None:
        """The size of the cache object ``hash_`` from a HEAD (``_head``, failing as it fails),
        None when S3 has no such object."""
        head = await self._head(s3, hash_, f"HEAD error for {hash_}")
        return None if head is None else head["ContentLength"]

    async def _objects(
        self, s3: S3Client, key_prefix: str, error: str
    ) -> AsyncGenerator[ObjectTypeDef]:
        """Every object under ``key_prefix`` as S3's listing describes it; a failed page request
        raises ``_lookup_error``'s error, as a HEAD does (``_head``), so a caller that asks S3 no
        more once no connection could be made stops whichever strategy asked."""
        from botocore import exceptions as botocore_exc

        try:
            paginator = s3.get_paginator("list_objects_v2")
            async for page in paginator.paginate(Bucket=self._bucket, Prefix=key_prefix):
                for obj in page.get("Contents", []):
                    yield obj
        except (botocore_exc.ClientError, botocore_exc.BotoCoreError) as e:
            raise _lookup_error(e, error) from e

    async def _list_names(self, s3: S3Client, key_prefix: str, error: str) -> AsyncGenerator[str]:
        """Every key under ``key_prefix`` (``_objects``, failing as it fails)."""
        objects = self._objects(s3, key_prefix, error)
        async with contextlib.aclosing(objects):
            async for obj in objects:
                key = obj.get("Key")
                if key is not None:
                    yield key

    async def _list_readable(
        self, s3: S3Client, key_prefix: str
    ) -> AsyncGenerator[tuple[str, batch.Held | None]]:
        """Every key under ``key_prefix``, from the listing (``_objects``, failing as
        ``bulk_exists``'s listing fails), with True for an object S3 serves a GET of whatever its
        tier and restore state, and None for one whose class only a HEAD can answer for
        (``_HEADED_CLASSES``), which ``batch.bulk_readable`` asks of ``_head_readable``."""
        objects = self._objects(s3, key_prefix, "LIST error")
        async with contextlib.aclosing(objects):
            async for obj in objects:
                key = obj.get("Key")
                if key is not None:
                    yield key, None if obj.get("StorageClass") in _HEADED_CLASSES else True

    @_s3_client_method
    async def exists(self, cache_hash: str) -> bool:
        """Check if hash exists on remote via HEAD request."""
        keys.validate_hash(cache_hash)
        async with self._client() as s3:
            return await self._head_exists(s3, cache_hash, "error")

    @_s3_client_method
    async def bulk_exists(
        self, hashes: list[str], concurrency: int = batch.DEFAULT_CONCURRENCY
    ) -> dict[str, bool]:
        """Check which hashes exist on remote.

        Small batches send parallel HEAD requests; large ones LIST by 2-char prefix, one
        request per 1000 keys (``batch.bulk_exists``).
        """
        return await batch.bulk_exists(
            hashes,
            concurrency,
            open_client=self._client,
            exists_one=lambda s3, h: self._head_exists(s3, h, f"HEAD error for {h}"),
            list_names=lambda s3, key_prefix: self._list_names(s3, key_prefix, "LIST error"),
            prefix=self._prefix,
            label="S3",
            metric="storage.bulk_exists",
        )

    @_s3_client_method
    async def bulk_readable(
        self, hashes: list[str], concurrency: int = batch.DEFAULT_CONCURRENCY
    ) -> dict[str, batch.Held]:
        """``bulk_exists``'s check, with each object S3 serves no GET of now named
        ``batch.Unreadable`` (``_served``): small batches read each HEAD's storage class, archive
        tier and restore state (``_head_readable``); large ones list by 2-char prefix as
        ``bulk_exists`` does, and HEAD each object asked for whose listed class only a HEAD can
        answer for (``_list_readable``), so a bucket holding none sends no request more."""
        return await batch.bulk_readable(
            hashes,
            concurrency,
            open_client=self._client,
            readable_one=self._head_readable,
            list_readable=self._list_readable,
            prefix=self._prefix,
            label="S3",
            metric="storage.bulk_readable",
        )

    @_s3_client_method
    async def object_sizes(
        self, hashes: list[str], concurrency: int = batch.DEFAULT_CONCURRENCY
    ) -> tuple[list[TransferResult], dict[str, int | None]]:
        """The size of each cache object of ``hashes``, from one HEAD each: each HEAD's result, a
        failed one as a failed download's, and each size by hash, None for an object S3 lacks
        (``batch.object_sizes``)."""
        return await batch.object_sizes(
            hashes,
            concurrency,
            open_client=self._client,
            size_one=self._head_size,
            metric="storage.object_sizes",
        )

    async def iter_hashes(self) -> AsyncIterator[str]:
        """Iterate over all cache hashes on remote (memory-efficient streaming): the listing runs
        on the loop of S3 requests, which gives the hashes to the loop that iterates
        `_HASHES_AT_ONCE` at a time."""
        hashes = self._listed_hashes()
        try:
            while taken := await _run_on_s3_loop(lambda: _taken(hashes, _HASHES_AT_ONCE)):
                for hash_ in taken:
                    yield hash_
        finally:
            await _run_on_s3_loop(hashes.aclose)

    async def _listed_hashes(self) -> AsyncGenerator[str]:
        async with self._client() as s3:
            names = self._list_names(s3, f"{self._prefix}files/", "error")
            async for hash_ in batch.cache_hashes(names, self._prefix):
                yield hash_

    @_s3_client_method
    async def list_hashes(self) -> set[str]:
        """List all cache hashes on remote (collects into memory)."""
        return await batch.collect_hashes(self.iter_hashes(), "storage.list_hashes")

    @_s3_client_method
    async def upload_file(self, local_path: Path, cache_hash: str) -> None:
        """Upload a single file to remote with streaming for large files."""
        from botocore import exceptions as botocore_exc

        keys.validate_hash(cache_hash)
        try:
            async with self._client() as s3:
                await _stream_upload(
                    s3, self._bucket, keys.hash_to_key(self._prefix, cache_hash), local_path
                )
        except botocore_exc.ClientError as e:
            if _is_auth_error(e):
                raise exceptions.RemoteConnectionError(_AUTH_ERROR_MESSAGE) from e
            raise exceptions.RemoteConnectionError(f"S3 upload error: {e}") from e
        except botocore_exc.NoCredentialsError as e:
            raise exceptions.RemoteConnectionError(_AUTH_ERROR_MESSAGE) from e

    @_s3_client_method
    async def download_file(
        self, cache_hash: str, local_path: Path, *, readonly: bool = False
    ) -> None:
        """Download a single file from remote (atomic write via temp file, streamed)."""
        from botocore import exceptions as botocore_exc

        keys.validate_hash(cache_hash)
        key = keys.hash_to_key(self._prefix, cache_hash)
        try:
            async with self._client() as s3:
                await keys.atomic_download(
                    local_path,
                    lambda dest: _download_verified(s3, self._bucket, key, dest, cache_hash),
                    overwrite=True,
                    readonly=readonly,
                )
        except botocore_exc.ClientError as e:
            if _is_auth_error(e):
                raise exceptions.RemoteConnectionError(_AUTH_ERROR_MESSAGE) from e
            raise exceptions.RemoteConnectionError(f"S3 download error: {e}") from e
        except botocore_exc.NoCredentialsError as e:
            raise exceptions.RemoteConnectionError(_AUTH_ERROR_MESSAGE) from e

    async def _upload_one(self, s3: S3Client, hash_: str, source: Path | bytes) -> None:
        await _stream_upload(s3, self._bucket, keys.hash_to_key(self._prefix, hash_), source)

    @_s3_client_method
    async def upload_batch(
        self,
        items: Sequence[tuple[Path | bytes, str]],
        concurrency: int = batch.DEFAULT_CONCURRENCY,
        callback: Callable[[int, int, str], None] | None = None,
    ) -> list[TransferResult]:
        """Upload many objects in parallel, each from a local file or its bytes held in memory
        (``_stream_upload``)."""
        return await batch.transfer_batch(
            [(h, source) for source, h in items],
            concurrency,
            callback,
            open_client=self._client,
            transfer_one=self._upload_one,
            metric="storage.upload_batch",
        )

    @_s3_client_method
    async def download_batch(
        self,
        items: list[tuple[str, Path]],
        concurrency: int = batch.DEFAULT_CONCURRENCY,
        callback: Callable[[int, int, str], None] | None = None,
        *,
        readonly: bool = False,
    ) -> list[TransferResult]:
        """Download multiple cache entries in parallel with atomic writes and streaming.

        A destination that already exists is kept, never replaced: destinations are
        content-addressed cache entries that other processes may be hardlinking.

        Args:
            readonly: If True, set file permissions to 0o444 (for cache files).
        """

        async def download_one(s3: S3Client, hash_: str, local_path: Path) -> None:
            key = keys.hash_to_key(self._prefix, hash_)
            await keys.atomic_download(
                local_path,
                lambda dest: _download_verified(s3, self._bucket, key, dest, hash_),
                overwrite=False,
                readonly=readonly,
            )

        return await batch.transfer_batch(
            items,
            concurrency,
            callback,
            open_client=self._client,
            transfer_one=download_one,
            metric="storage.download_batch",
        )

    @_s3_client_method
    async def read_batch[T](
        self, readings: Mapping[str, keys.Reading[T]], concurrency: int = batch.DEFAULT_CONCURRENCY
    ) -> tuple[list[TransferResult], dict[str, T]]:
        """Give each cache object of ``readings`` to its reading as its bytes come, in parallel,
        each checked against its hash before its reading's result is taken; a failed read is
        reported in its result (``batch.read_batch``). A request that fails before any read, one
        with no loop of S3 requests to run on (``_run_on_s3_loop``) included, raises its
        ``RemoteError``."""
        return await batch.read_batch(
            readings,
            concurrency,
            open_client=self._client,
            read_one=lambda s3, hash_, reading: _read_verified(
                s3, self._bucket, keys.hash_to_key(self._prefix, hash_), hash_, reading
            ),
            metric="storage.read_batch",
        )

    async def _write_row(
        self, key: str, put: Callable[[S3Client], Awaitable[object]], refusals: frozenset[str]
    ) -> bool:
        """Send ``put``, one conditional ``put_object`` of the row at ``key``: True when S3
        stored it, False when S3 answers with an error code in ``refusals``.

        A 409 ``ConditionalRequestConflict`` is sent again, up to ``remote.retries`` times; the
        retries spent, it fails as any other failure does (``_row_error``).
        """
        from botocore import exceptions as botocore_exc

        retries = config.get_remote_retries()
        try:
            async with self._client() as s3:
                attempt = 0
                while True:
                    try:
                        await put(s3)
                        return True
                    except botocore_exc.ClientError as e:
                        code = _error_code(e)
                        if code in refusals:
                            return False
                        if code != _CONDITIONAL_CONFLICT or attempt >= retries:
                            raise
                    attempt += 1
                    logger.debug("Retrying S3 conditional write of %s (attempt %d)", key, attempt)
        except (botocore_exc.BotoCoreError, botocore_exc.ClientError) as e:
            raise _row_error(e, "write", f"s3://{self._bucket}/{key}") from e

    @_s3_client_method
    async def put_run_cache_entry(self, stage_name: str, run_key: str, body: bytes) -> bool:
        """Create the row with ``body`` in one ``put_object`` with ``If-None-Match: *``: True
        when created, False on 412 ``PreconditionFailed`` (a row is already there)."""
        key = keys.run_cache_key(self._prefix, stage_name, run_key)
        return await self._write_row(
            key,
            lambda s3: s3.put_object(Bucket=self._bucket, Key=key, Body=body, IfNoneMatch="*"),
            _CREATE_REFUSALS,
        )

    @_s3_client_method
    async def get_run_cache_entry(self, stage_name: str, run_key: str) -> keys.RowVersion | None:
        """The row's bytes and the ETag S3 returned with them, from one ``get_object``; None on
        404 (no row). A row whose ``ContentLength`` is over ``keys.MAX_ROW_BYTES`` is refused
        (``keys.row_too_large``) before its body is read; an answer that names no length (an
        S3-compatible store sending it chunked) is read up to one byte past that size, and
        refused when that byte comes, by the bytes that came. A read S3 did not answer within
        ``STREAM_READ_TIMEOUT`` (botocore's ``ReadTimeoutError``, which is no
        ``ConnectionError``: a get botocore sent ``remote.retries`` times more, or a body that
        stalled, which nothing sends again) raises ``RemoteUnreachableError``, so a run reads no
        more rows from a remote that hangs. Any other failure raises ``_row_error``'s error; one
        of the body stream that botocore does not wrap (aiohttp's, an OS error, a timeout)
        raises ``_row_stream_error``'s."""
        import aiohttp
        from botocore import exceptions as botocore_exc

        key = keys.run_cache_key(self._prefix, stage_name, run_key)
        location = f"s3://{self._bucket}/{key}"
        try:
            async with self._client() as s3:
                response = await s3.get_object(Bucket=self._bucket, Key=key)
                stream = response["Body"]
                try:
                    # The stubs call it required; a store sending the row chunked names none
                    size = cast("int | None", response.get("ContentLength"))
                    if size is not None and size > keys.MAX_ROW_BYTES:
                        raise keys.row_too_large(location, size)
                    body = await keys.read_row_body(
                        stream.read,
                        location,
                        chunk_size=STREAM_CHUNK_SIZE,
                        timeout=STREAM_READ_TIMEOUT,
                    )
                finally:
                    with contextlib.suppress(Exception):
                        stream.close()  # pyright: ignore[reportUnknownMemberType]
        except botocore_exc.ClientError as e:
            if _http_status(e) == 404:
                return None
            raise _row_error(e, "read", location) from e
        except botocore_exc.ReadTimeoutError as e:
            # A hung S3 ends the get in this class, a stalled body in aiobotocore's subclass of it
            raise _unreachable(str(e), "read", location) from e
        except botocore_exc.BotoCoreError as e:
            raise _row_error(e, "read", location) from e
        except (aiohttp.ClientError, OSError, TimeoutError) as e:
            raise _row_stream_error(e, location) from e
        return keys.RowVersion(body, response["ETag"])

    async def get_run_cache_body(self, stage_name: str, run_key: str) -> bytes | None:
        """The row's bytes, from the same one ``get_object`` (``get_run_cache_entry``): S3
        returns the ETag with the bytes, so a read without the version costs no request less."""
        row = await self.get_run_cache_entry(stage_name, run_key)
        return None if row is None else row.body

    @_s3_client_method
    async def replace_run_cache_entry(
        self, stage_name: str, run_key: str, body: bytes, version: str
    ) -> bool:
        """Replace the row with ``body`` in one ``put_object`` with ``If-Match: <version>``, the
        ETag a get read: True when replaced, False on 412 ``PreconditionFailed`` (the row was
        rewritten since) or 404 ``NoSuchKey`` (it was deleted since; nothing is created)."""
        key = keys.run_cache_key(self._prefix, stage_name, run_key)
        return await self._write_row(
            key,
            lambda s3: s3.put_object(Bucket=self._bucket, Key=key, Body=body, IfMatch=version),
            _REPLACE_REFUSALS,
        )
