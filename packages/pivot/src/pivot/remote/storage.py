from __future__ import annotations

import asyncio
import contextlib
import contextvars
import functools
import logging
import os
import sys
from typing import TYPE_CHECKING, Literal, TypedDict, cast

from pivot import config, exceptions
from pivot.remote import batch, keys, s3_loop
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
# The most cache hashes a listing gives the loop that awaits it at once (`S3Remote.iter_hashes`).
_HASHES_AT_ONCE = 1000


def _s3_client_method[**P, T](
    method: Callable[P, Coroutine[object, object, T]],
) -> Callable[P, CoroutineType[Any, Any, T]]:
    """`method`, an `S3Remote` call that opens a client, run on the loop of S3 requests
    (`s3_loop.run_on_s3_loop`), the one loop where a client opens (`S3Remote._client`)."""

    @functools.wraps(method)
    async def on_loop(*args: P.args, **kwargs: P.kwargs) -> T:
        return await s3_loop.run_on_s3_loop(lambda: method(*args, **kwargs))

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


def _no_access(url: str, error: Exception) -> str:
    """The text of the ``RemoteConnectionError`` that no S3 access to ``url`` is, ``error`` its
    cause: that error's own text, else its type, as for ``getpass``'s bare ``EOFError`` at the
    end of its input."""
    return f"Cannot set up S3 access for {url}: {str(error) or type(error).__name__}"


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
    The reads of the file run on one daemon thread the upload starts (``keys.transfer_thread``),
    so a slow disk holds up no other request on the loop of S3 requests, and a cancel waits for
    the read under way before the file is closed."""
    with keys.open_upload(source) as opened, keys.transfer_thread():
        if opened.size <= STREAM_CHUNK_SIZE:
            body = await keys.to_its_end(opened.body.read)
            await s3.put_object(Bucket=bucket, Key=key, Body=body)
            return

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


# The block of ``S3Remote.one_client`` that this is in: the remote and its client
_block: contextvars.ContextVar[tuple[object, batch.OneClient[S3Client]] | None] = (
    contextvars.ContextVar("pivot_s3_block", default=None)
)


class S3Remote:
    """Async S3 remote storage backend.

    Each remote reuses an aiobotocore session wrapped in ``aioboto3.Session``. Its MFA prompt
    shows where Pivot shows a request's credential prompts (``s3_loop.prompt_through_pivot``):
    on the thread that waits for the request, or on the run's prompt thread, which a Ctrl-C at
    the main thread ends. A prompt that leaves the session without credentials (it never showed
    or gave no code, or STS refused its code, or the request was cancelled before STS answered)
    replaces the session for later clients, so a later request prompts again
    (``_renew_session``).

    Methods run on the process's S3 loop, whichever thread calls them: refreshable credentials
    contain locks tied to that loop. Each method opens a client with its own connection pool.
    Serial client opens resolve credentials once per session, including concurrent first calls
    and object reads from several threads (``object_answers.ObjectBytes``). Batch methods share
    one client across their concurrent tasks, and so do all methods inside ``one_client``.
    """

    _bucket: str
    _prefix: str
    _session: aioboto3.Session
    _botocore_session: AioSession
    _asks_mfa: bool

    def __init__(self, url: str) -> None:
        """Initialize S3 remote from s3://bucket/prefix URL."""
        try:
            import aioboto3
        except ModuleNotFoundError:
            raise exceptions.RemoteError(
                "aioboto3 is required for S3 remote storage. Install with: pip install pivot[s3]"
            ) from None
        del aioboto3

        scheme, bucket, prefix = remote_config.validate_remote_url(url)
        if scheme is not remote_config.RemoteScheme.S3:
            raise exceptions.InvalidRemoteURLError(
                f"Not an S3 URL: {url}. Expected format: s3://bucket/prefix"
            )
        self._bucket = bucket
        self._prefix = prefix.rstrip("/") + "/" if prefix else ""
        try:
            self._session, self._botocore_session, self._asks_mfa = self._new_session()
        except Exception as e:  # no session means no S3 access at all
            raise exceptions.RemoteConnectionError(_no_access(self.url, e)) from e

    def _new_session(self) -> tuple[aioboto3.Session, AioSession, bool]:
        """A session of this remote's profile, which opens its clients, the aiobotocore session
        it wraps, which resolves its credentials, and whether that profile asks an MFA code
        (``s3_loop.asks_mfa``); it reads the AWS profile, so AWS_PROFILE naming a missing
        profile fails here. Its credential providers are built as its first client opens
        (``_client``)."""
        import aioboto3
        import aiobotocore.session

        botocore_session = aiobotocore.session.get_session()
        asks_mfa = s3_loop.asks_mfa(botocore_session)
        return aioboto3.Session(botocore_session=botocore_session), botocore_session, asks_mfa

    def _renew_session(self) -> None:
        """Open later clients on a new session, which resolves the credentials anew: botocore
        allows one MFA prompt for each resolution, which a prompt that left the session without
        credentials used up."""
        self._session, self._botocore_session, self._asks_mfa = self._new_session()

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
    async def one_client(self) -> AsyncIterator[None]:
        """One client, closed on the loop of S3 requests that it opened on."""
        shared = batch.OneClient(self._new_client)
        token = _block.set((self, shared))
        try:
            yield
        finally:
            _block.reset(token)
            # The loop ended with the process: the block's own error or stop goes on
            with contextlib.suppress(exceptions.RemoteError):
                await s3_loop.run_on_s3_loop(shared.close)

    @contextlib.asynccontextmanager
    async def _client(self) -> AsyncIterator[S3Client]:
        """The client of one method call: the block's inside ``one_client``, else a new one."""
        block = _block.get()
        if block is not None and block[0] is self:
            yield await block[1].get()
            return
        async with self._new_client() as s3:
            yield s3

    @contextlib.asynccontextmanager
    async def _new_client(self) -> AsyncIterator[S3Client]:
        """An S3 client from the instance's session, opened only on the loop of S3 requests (a
        method that opens one is an ``_s3_client_method``; anywhere else this raises
        ``RuntimeError``), one at a time under the instance's opening lock
        (``s3_loop.client_lock``). There the session's credential providers take Pivot's MFA
        prompter before the client opens (``s3_loop.prompt_through_pivot``). Where the profile
        asks an MFA code, its initial deferred credentials resolve under that lock once the
        client opened, before it signs a request (``_resolve_first_credentials``), so the
        libraries log the client's endpoint before the prompt, as a first request does: a failed
        first attempt spends the session's one prompt, so the session is renewed before a queued
        opener can bind to it. Credentials already obtained keep their normal refresh at signing,
        and any other profile's credentials resolve as the client opens. Serial opens also
        prevent repeated ``credential_process`` runs and botocore's ``InfiniteLoopConfigError``
        while concurrent resolutions visit the same source profiles.

        A client that cannot start (an invalid AWS_ENDPOINT_URL, for example) raises
        ``RemoteConnectionError``, as the GCS backend does, so a caller that reports each file's
        result keeps reporting them.
        """
        opening = s3_loop.client_lock(self)
        client_config = _get_s3_config()
        async with contextlib.AsyncExitStack() as stack:
            try:
                async with opening:
                    session, botocore_session = self._session, self._botocore_session
                    asks_mfa = self._asks_mfa
                    s3_loop.prompt_through_pivot(botocore_session, asks_mfa)
                    s3 = await stack.enter_async_context(session.client("s3", config=client_config))
                    if asks_mfa:
                        await self._resolve_first_credentials(botocore_session)
            except Exception as e:  # no client means no S3 access at all
                raise exceptions.RemoteConnectionError(_no_access(self.url, e)) from e
            yield s3

    async def _resolve_first_credentials(self, botocore_session: AioSession) -> None:
        """Resolve the initial deferred credentials of ``botocore_session``, whose profile asks
        an MFA code, before a client of it signs a request. A failed attempt spends the session's
        one prompt, so the session is renewed for later clients and the attempt's error raised."""
        from aiobotocore import credentials as aio_credentials

        credentials = await botocore_session.get_credentials()
        # A negative refresh window selects only credentials never obtained, not successful ones
        # approaching expiry, whose refresh stays at signing.
        if not (
            isinstance(credentials, aio_credentials.AioDeferredRefreshableCredentials)
            and credentials.refresh_needed(-sys.maxsize)
        ):
            return
        try:
            await credentials.get_frozen_credentials()
        except BaseException as failed:
            try:
                self._renew_session()
            except Exception:
                # The request ends for its own resolution, a cancellation included
                raise failed  # noqa: B904 - the renewal's error is context
            raise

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
            while taken := await s3_loop.run_on_s3_loop(lambda: _taken(hashes, _HASHES_AT_ONCE)):
                for hash_ in taken:
                    yield hash_
        finally:
            await s3_loop.run_on_s3_loop(hashes.aclose)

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
        with no loop of S3 requests to run on (``s3_loop.run_on_s3_loop``) included, raises its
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
