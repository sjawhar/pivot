"""Google Cloud Storage remote backend (gs://bucket/prefix), on gcloud-aio-storage.

Credentials are Application Default Credentials (``GOOGLE_APPLICATION_CREDENTIALS``, then
``gcloud auth application-default login``, then the GCE metadata server). ``STORAGE_EMULATOR_HOST``
points the backend at an emulator such as fake-gcs-server, which needs no credentials.

No error this module raises or logs contains an HTTP client exception's str or repr, nor chains
one as its cause: aiohttp's repr carries the request headers, including the bearer token. Errors
report the HTTP status and Google's own error message instead (``_describe``).
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import contextvars
import functools
import hashlib
import json
import logging
import os
import random
import re
from typing import TYPE_CHECKING, cast

import aiohttp

from pivot import config, exceptions
from pivot.remote import batch, keys
from pivot.remote import config as remote_config

if TYPE_CHECKING:
    from collections.abc import (
        AsyncGenerator,
        AsyncIterator,
        Awaitable,
        Callable,
        Mapping,
        Sequence,
    )
    from io import BufferedIOBase
    from pathlib import Path

    from gcloud.aio.storage import Storage, StreamResponse

    from pivot.types import TransferResult

logger = logging.getLogger(__name__)

STREAM_CHUNK_SIZE = 8 * 1024 * 1024  # Read size for downloads
STREAM_READ_TIMEOUT = 60  # Seconds to wait for each read from the network
LIST_PAGE_SIZE = 1000  # Objects per listing page (the GCS maximum)

# Statuses that may succeed on retry: request timeout, rate limit, and server-side failures
_RETRYABLE_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
_RETRY_BASE_DELAY = 0.5
_RETRY_MAX_DELAY = 20.0

_OCTET_STREAM = "application/octet-stream"
_JSON = "application/json"
# A generation as Cloud Storage reports one: a positive integer, in decimal
_GENERATION = re.compile(r"[1-9][0-9]*")

_AUTH_ERROR_MESSAGE = (
    "Google Cloud credentials are missing, expired, or invalid. Run "
    "'gcloud auth application-default login' to refresh Application Default Credentials, "
    "or set GOOGLE_APPLICATION_CREDENTIALS to a service account key file."
)


class _UploadNotStoredError(Exception):
    """The server's reply to an upload does not show the whole object stored. Retryable."""


def _google_message(exc: aiohttp.ClientResponseError) -> str:
    """Google's own error message from a gcloud-aio error ("<reason>: <JSON body>")."""
    _, _, body = exc.message.partition(": ")
    try:
        parsed = json.loads(body)
        message = parsed["error"]["message"]
    except (ValueError, KeyError, TypeError):
        return exc.message
    return str(message)


def _describe(exc: BaseException) -> str:
    """What failed, for a message: never an HTTP client exception's str or repr."""
    if isinstance(exc, aiohttp.ClientResponseError):
        return f"HTTP {exc.status}: {_google_message(exc)}"
    if isinstance(exc, aiohttp.ClientConnectorError):
        return f"{type(exc).__name__} connecting to {exc.host}:{exc.port}"
    if isinstance(exc, (aiohttp.ClientError, TimeoutError)):
        return type(exc).__name__
    return f"{type(exc).__name__}: {exc}"


def _cannot_connect(exc: BaseException) -> bool:
    """Whether ``exc`` means no connection to the server could be made: a DNS failure, refused,
    no route, a proxy or TLS failure (``ClientConnectorError``), or a connect timeout. No request
    reached the server, so every request to it fails the same way."""
    return isinstance(exc, (aiohttp.ClientConnectorError, aiohttp.ConnectionTimeoutError))


def _unreachable(
    exc: BaseException, action: str, location: str
) -> exceptions.RemoteUnreachableError:
    """The error of a GCS request to ``action`` (read/list/write) ``location`` that no connection
    could serve, worded by ``exc``: every request to the server would fail the same way."""
    return exceptions.RemoteUnreachableError(
        f"Cannot reach Google Cloud Storage to {action} {location}: {_describe(exc)}. "
        + "Check network connectivity."
    )


def _remote_error(
    exc: aiohttp.ClientError | TimeoutError | OSError | ValueError, action: str, location: str
) -> exceptions.RemoteConnectionError:
    """An actionable error for a failed GCS request to ``action`` (read/list/write) ``location``.

    ``RemoteUnreachableError`` when no connection could be made (``_cannot_connect``);
    ``RemoteAccessDeniedError`` for a refusal (403), naming the permission Google names; any
    other failure, an HTTP status, a connection or a reply that broke off, or one the client
    library cannot parse included, is this request's error.
    Raise it ``from None``, so a traceback does not print the client exception either.
    """
    if isinstance(exc, aiohttp.ClientResponseError):
        if exc.status == 401:
            return exceptions.RemoteConnectionError(_AUTH_ERROR_MESSAGE)
        if exc.status == 403:
            return exceptions.RemoteAccessDeniedError(
                f"Permission denied to {action} {location}: {_google_message(exc)}"
            )
        return exceptions.RemoteConnectionError(
            f"GCS {action} error for {location}: {_describe(exc)}"
        )
    if _cannot_connect(exc):
        return _unreachable(exc, action, location)
    return exceptions.RemoteConnectionError(f"GCS {action} error for {location}: {_describe(exc)}")


def _emulated() -> bool:
    """Whether gcloud-aio-storage talks to an emulator (STORAGE_EMULATOR_HOST), not GCS."""
    from gcloud.aio.storage import storage as gcloud_storage_impl

    is_dev, _ = gcloud_storage_impl.init_api_root(None)
    return is_dev


def _md5_base64(body: BufferedIOBase) -> str:
    """The MD5 of ``body``, open at its start, as Cloud Storage reports it in ``md5Hash``
    (base64 of the digest)."""
    digest = hashlib.file_digest(body, lambda: hashlib.md5(usedforsecurity=False)).digest()
    return base64.b64encode(digest).decode()


def _md5_base64_of(body: bytes) -> str:
    """``body``'s MD5 as Cloud Storage reports it in ``md5Hash`` (base64 of the digest)."""
    return base64.b64encode(hashlib.md5(body, usedforsecurity=False).digest()).decode()


def _not_stored(stored: object, key: str, size: int, md5: str, sent: str) -> str | None:
    """Why the object resource an upload of ``sent`` returned is not ``size`` bytes with ``md5``
    at ``key``."""
    if not isinstance(stored, dict):
        return "the server returned no object"
    resource = cast("dict[str, object]", stored)
    if resource.get("name") != key:
        return f"the server stored {resource.get('name')!r}"
    if str(resource.get("size")) != str(size):
        return f"the server stored {resource.get('size')} of {size} bytes"
    if resource.get("md5Hash") != md5:
        return f"the stored object's MD5 does not match {sent}"
    return None


async def _stream_download_to_fd(stream: StreamResponse, fd: int) -> str:
    """Stream a GCS download to fd and return its xxh64 integrity digest."""
    return await keys.stream_to_fd(
        lambda: asyncio.wait_for(stream.read(STREAM_CHUNK_SIZE), timeout=STREAM_READ_TIMEOUT),
        fd,
    )


async def _stream_download_to_reading[T](stream: StreamResponse, reading: keys.Reading[T]) -> str:
    """Give ``reading`` a GCS download (``keys.stream_to_reading``); return its xxh64 integrity
    digest."""
    return await keys.stream_to_reading(
        lambda: asyncio.wait_for(stream.read(STREAM_CHUNK_SIZE), timeout=STREAM_READ_TIMEOUT),
        reading,
    )


class _Counted:
    """A reading (``keys.Reading``) that counts an object's bytes, holding none of them."""

    def __init__(self) -> None:
        self.size: int = 0

    def start(self) -> None:
        self.size = 0

    def received(self, chunk: bytes) -> None:
        self.size += len(chunk)

    def result(self) -> int:
        return self.size


# The block of ``GCSRemote.one_client`` that this is in: the remote and its client
_block: contextvars.ContextVar[tuple[object, batch.OneClient[Storage]] | None] = (
    contextvars.ContextVar("pivot_gcs_block", default=None)
)


class GCSRemote:
    """Async Google Cloud Storage remote backend.

    Each method opens one aiohttp session, shared by every request it makes (a batch's
    concurrent transfers included), and closes it when done. Credentials are fetched once per
    session, before the first request, so a missing login fails before any transfer starts, with
    one message saying how to log in.
    """

    _bucket: str
    _prefix: str
    _retries: int
    _timeout: aiohttp.ClientTimeout

    def __init__(self, url: str) -> None:
        """Initialize GCS remote from gs://bucket/prefix URL."""
        try:
            import gcloud.aio.storage  # noqa: F401  # pyright: ignore[reportUnusedImport] - availability check
        except ModuleNotFoundError:
            raise exceptions.RemoteError(
                "gcloud-aio-storage is required for GCS remote storage. "
                + "Install with: pip install pivot[gcs]"
            ) from None

        scheme, bucket, prefix = remote_config.validate_remote_url(url)
        if scheme is not remote_config.RemoteScheme.GS:
            raise exceptions.InvalidRemoteURLError(
                f"Not a GCS URL: {url}. Expected format: gs://bucket/prefix"
            )
        self._bucket = bucket
        self._prefix = prefix.rstrip("/") + "/" if prefix else ""
        self._retries = config.get_remote_retries()
        # No whole-request deadline: a large object takes as long as it takes, while a stalled
        # connection or read still fails. Passed to every storage request pivot makes; only the
        # token request keeps gcloud-aio's own fixed 10s total, which its API cannot change.
        self._timeout = aiohttp.ClientTimeout(
            total=None,
            sock_connect=config.get_remote_connect_timeout(),
            sock_read=STREAM_READ_TIMEOUT,
        )

    @property
    def bucket(self) -> str:
        return self._bucket

    @property
    def prefix(self) -> str:
        return self._prefix

    @property
    def url(self) -> str:
        """Normalized GCS URL for identity comparison."""
        if self._prefix:
            return f"gs://{self._bucket}/{self._prefix.rstrip('/')}"
        return f"gs://{self._bucket}"

    def _location(self, key: str) -> str:
        return f"gs://{self._bucket}/{key}"

    @contextlib.asynccontextmanager
    async def one_client(self) -> AsyncIterator[None]:
        """One client, and so one token request."""
        shared = batch.OneClient(self._new_client)
        token = _block.set((self, shared))
        try:
            yield
        finally:
            _block.reset(token)
            await shared.close()

    @contextlib.asynccontextmanager
    async def _client(self) -> AsyncIterator[Storage]:
        """The client of one method call: the block's inside ``one_client``, else a new one."""
        block = _block.get()
        if block is not None and block[0] is self:
            yield await block[1].get()
            return
        async with self._new_client() as client:
            yield client

    @contextlib.asynccontextmanager
    async def _new_client(self) -> AsyncIterator[Storage]:
        """A gcloud-aio-storage client on one aiohttp session, with credentials in hand.

        A token request that cannot connect or times out (gcloud-aio-auth tries it 5 times)
        raises ``RemoteUnreachableError``: with credentials in hand, Google cannot be reached.
        Without a credentials file gcloud-aio asks the GCE metadata server instead, whose name
        does not resolve off GCE, so there the same failure means missing credentials.
        """
        from gcloud.aio import storage as gcloud_storage
        from gcloud.aio.auth import token as gcloud_token

        async with aiohttp.ClientSession(timeout=self._timeout) as session:
            client: Storage | None = None
            try:
                # Reads GOOGLE_APPLICATION_CREDENTIALS, so a missing or bad key file fails here
                client = gcloud_storage.Storage(session=session)
                # Refresh the token in the request that needs it, never in gcloud-aio's
                # background task: nothing awaits that task, so asyncio would log a failed
                # refresh's exception, whose repr carries the bearer token. At or above
                # force_refresh_after (0.95), the background refresh is unreachable.
                client.token.background_refresh_after = 1.0
                if not _emulated():
                    await client.token.get()
            except Exception as e:  # any failure here leaves no usable credentials
                if (
                    client is not None
                    and client.token.token_type is not gcloud_token.Type.GCE_METADATA
                    and (_cannot_connect(e) or isinstance(e, TimeoutError))
                ):
                    raise exceptions.RemoteUnreachableError(
                        f"Cannot reach Google to get a Cloud Storage token: {_describe(e)}. "
                        + "Check network connectivity."
                    ) from None
                raise exceptions.RemoteConnectionError(
                    f"{_AUTH_ERROR_MESSAGE} Getting a token failed: {_describe(e)}"
                ) from None
            yield client

    async def _with_retries[T](self, request: Callable[[], Awaitable[T]]) -> T:
        """Run ``request``, retrying transient failures up to ``remote.retries`` times: a
        retryable status, a connection or reply that failed or broke off, a timeout."""
        attempt = 0
        while True:
            try:
                return await request()
            except aiohttp.ClientResponseError as e:
                if e.status not in _RETRYABLE_STATUSES or attempt >= self._retries:
                    raise
            except (
                aiohttp.ClientConnectionError,
                aiohttp.ClientPayloadError,
                TimeoutError,
                _UploadNotStoredError,
            ):
                if attempt >= self._retries:
                    raise
            delay = random.uniform(0, min(_RETRY_MAX_DELAY, _RETRY_BASE_DELAY * 2**attempt))
            attempt += 1
            logger.debug("Retrying GCS request (attempt %d) in %.2fs", attempt + 1, delay)
            await asyncio.sleep(delay)

    async def _metadata(self, client: Storage, key: str) -> object | None:
        """The metadata of the object at ``key``, as any JSON, None on a 404; a failed request
        raises ``_remote_error``'s error."""
        try:
            # The parsed answer can be any JSON, whatever the client library's type says
            return cast(
                "object",
                await self._with_retries(
                    lambda: client.download_metadata(
                        self._bucket,
                        key,
                        timeout=self._timeout,  # pyright: ignore[reportArgumentType] - gcloud-aio passes an aiohttp.ClientTimeout through
                    )
                ),
            )
        except aiohttp.ClientResponseError as e:
            if e.status == 404:
                return None
            raise _remote_error(e, "read", self._location(key)) from None
        except (aiohttp.ClientError, TimeoutError) as e:
            raise _remote_error(e, "read", self._location(key)) from None

    async def _exists(self, client: Storage, hash_: str) -> bool:
        return await self._metadata(client, keys.hash_to_key(self._prefix, hash_)) is not None

    async def _size(self, client: Storage, hash_: str) -> int | None:
        """The size a download of the cache object ``hash_`` gives, from its metadata
        (``_metadata``), None on a 404. A download of an object stored with a
        ``contentEncoding`` is decoded (Cloud Storage's decompressive transcoding, or the client's
        own decoding of what it is sent), and no metadata names the decoded size: such an object
        is sized by a download counted as it comes (``_decoded_size``). Metadata that names no
        size raises ``RemoteConnectionError``."""
        key = keys.hash_to_key(self._prefix, hash_)
        metadata = await self._metadata(client, key)
        if metadata is None:
            return None
        location = self._location(key)
        if not isinstance(metadata, dict):
            raise exceptions.RemoteConnectionError(
                f"GCS read error for {location}: its metadata is not an object resource"
            )
        resource = cast("dict[str, object]", metadata)
        if resource.get("contentEncoding") not in (None, "", "identity"):
            return await self._decoded_size(client, key)
        size = str(resource.get("size"))
        if not size.isdigit():
            raise exceptions.RemoteConnectionError(
                f"GCS read error for {location}: its metadata holds no size"
            )
        return int(size)

    async def _decoded_size(self, client: Storage, key: str) -> int:
        """The bytes a download of the object at ``key`` gives, counted as they come and none
        held (``_Counted``), the request as ``_read_verified`` sends it; its request and body
        one attempt, and failures, as ``_read_verified``'s."""
        counted = _Counted()

        async def attempt() -> int:
            stream = await client.download_stream(
                self._bucket,
                key,
                timeout=self._timeout,  # pyright: ignore[reportArgumentType] - gcloud-aio passes an aiohttp.ClientTimeout through
            )
            async with stream:
                await _stream_download_to_reading(stream, counted)
            return counted.result()

        return await self._read_object(key, attempt)

    async def _iter_keys(self, client: Storage, prefix: str) -> AsyncGenerator[str]:
        """Every object name under ``prefix``, one listing page at a time."""
        params = {
            "prefix": prefix,
            "maxResults": str(LIST_PAGE_SIZE),
            "fields": "items(name),nextPageToken",
        }
        while True:
            try:
                page = await self._with_retries(
                    lambda: client.list_objects(
                        self._bucket,
                        params=dict(params),
                        timeout=self._timeout,  # pyright: ignore[reportArgumentType] - gcloud-aio passes an aiohttp.ClientTimeout through
                    )
                )
            except (aiohttp.ClientError, TimeoutError) as e:
                raise _remote_error(e, "list", self._location(prefix)) from None
            for item in page.get("items", []):
                yield str(item["name"])
            token = page.get("nextPageToken")
            if not token:
                return
            params["pageToken"] = str(token)

    async def _upload_checked(
        self, send: Callable[[], Awaitable[object]], key: str, size: int, md5: str, sent: str
    ) -> None:
        """Run ``send``, one simple upload of ``sent`` (``size`` bytes, ``md5``) to ``key``,
        through ``_with_retries``. An attempt counts only when the object resource it returns
        is that object (``_not_stored``); any other reply is retried as a new upload, then
        raises ``_UploadNotStoredError``."""

        async def attempt() -> None:
            problem = _not_stored(await send(), key, size, md5, sent)
            if problem is not None:
                raise _UploadNotStoredError(problem)

        await self._with_retries(attempt)

    async def _upload(self, client: Storage, hash_: str, source: Path | bytes) -> None:
        """Upload one object, a local file or its bytes held in memory, in one simple upload
        (``uploadType=media``), at any size.

        The upload sends a file streamed from disk, or the bytes, in a single POST carrying
        ``self._timeout``. A transient failure is retried by ``_with_retries`` as a new upload
        from byte 0, a file opened again; a 4xx other than 408 and 429 fails at once.
        gcloud-aio's resumable upload is never used: with every failure restarting from byte 0
        it resumes nothing, and its own retry resends the body on the same session, which Cloud
        Storage refuses with a 400.

        The upload counts only when the object the server returns has this key, the source's
        size and its MD5; any other reply is retried as a new upload, then fails. gcloud-aio
        returns the JSON of any reply below 400, so a reply without the stored object (an empty
        body, a short object) would otherwise count as uploaded.
        """
        key = keys.hash_to_key(self._prefix, hash_)
        with keys.open_upload(source) as opened:
            size, sent = opened.size, opened.described
            md5 = await keys.to_its_end(functools.partial(_md5_base64, opened.body))

        async def send() -> object:
            with keys.open_upload(source) as opened:
                return await client.upload(
                    self._bucket,
                    key,
                    opened.body,
                    content_type=_OCTET_STREAM,
                    force_resumable_upload=False,
                    timeout=self._timeout,  # pyright: ignore[reportArgumentType] - gcloud-aio passes an aiohttp.ClientTimeout through
                )

        try:
            await self._upload_checked(send, key, size, md5, sent)
        except _UploadNotStoredError as e:
            raise exceptions.RemoteConnectionError(
                f"Upload to {self._location(key)} did not complete: {e}"
            ) from None
        except (aiohttp.ClientError, TimeoutError) as e:
            raise _remote_error(e, "write", self._location(key)) from None

    async def _read_object[T](self, key: str, attempt: Callable[[], Awaitable[T]]) -> T:
        """What ``attempt``, one request for the cache object ``key`` and its body, returns, retried
        as ``_with_retries`` retries it: a 404 raises ``RemoteError`` naming the object as not
        found, any other failure ``_remote_error``'s error."""
        try:
            return await self._with_retries(attempt)
        except aiohttp.ClientResponseError as e:
            if e.status == 404:
                raise exceptions.RemoteError(
                    f"Remote cache file not found: {self._location(key)}"
                ) from None
            raise _remote_error(e, "read", self._location(key)) from None
        except (aiohttp.ClientError, TimeoutError) as e:
            raise _remote_error(e, "read", self._location(key)) from None

    async def _download_verified(
        self, client: Storage, key: str, dest: Path, expected_hash: str
    ) -> None:
        """Stream ``key`` into the existing file ``dest`` and check its xxh64 digest.

        The request and its body are one attempt (``_read_object``), so a body that breaks off or
        stalls is retried like a failed request, rewriting ``dest`` from its start.
        """

        async def attempt() -> str:
            stream = await client.download_stream(
                self._bucket,
                key,
                timeout=self._timeout,  # pyright: ignore[reportArgumentType] - gcloud-aio passes an aiohttp.ClientTimeout through
            )
            async with stream:
                fd = os.open(dest, os.O_WRONLY | os.O_TRUNC)
                try:
                    return await _stream_download_to_fd(stream, fd)
                finally:
                    with contextlib.suppress(OSError):
                        os.close(fd)

        actual_hash = await self._read_object(key, attempt)
        keys.check_digest(expected_hash, actual_hash, self._location(key))

    async def _read_verified[T](self, client: Storage, hash_: str, reading: keys.Reading[T]) -> T:
        """What ``reading`` makes of the bytes of the cache object ``hash_``, given to it as they
        come, once their xxh64 digest is ``hash_``; its request and body one attempt, which
        starts the reading again, and failures, as ``_download_verified``'s."""
        key = keys.hash_to_key(self._prefix, hash_)

        async def attempt() -> str:
            stream = await client.download_stream(
                self._bucket,
                key,
                timeout=self._timeout,  # pyright: ignore[reportArgumentType] - gcloud-aio passes an aiohttp.ClientTimeout through
            )
            async with stream:
                return await _stream_download_to_reading(stream, reading)

        actual_hash = await self._read_object(key, attempt)
        keys.check_digest(hash_, actual_hash, self._location(key))
        return reading.result()

    async def exists(self, cache_hash: str) -> bool:
        """Check if hash exists on remote via an object metadata request."""
        keys.validate_hash(cache_hash)
        async with self._client() as client:
            return await self._exists(client, cache_hash)

    async def bulk_exists(
        self, hashes: list[str], concurrency: int = batch.DEFAULT_CONCURRENCY
    ) -> dict[str, bool]:
        """Check which hashes exist on remote.

        Small batches ask for each object's metadata in parallel; large ones list by 2-char
        prefix, one request per 1000 objects (``batch.bulk_exists``).
        """
        return await batch.bulk_exists(
            hashes,
            concurrency,
            open_client=self._client,
            exists_one=self._exists,
            list_names=self._iter_keys,
            prefix=self._prefix,
            label="GCS",
            metric="gcs.bulk_exists",
        )

    async def bulk_readable(
        self, hashes: list[str], concurrency: int = batch.DEFAULT_CONCURRENCY
    ) -> dict[str, batch.Held]:
        """``bulk_exists``'s answer: Cloud Storage serves a download of an object in every storage
        class, its archive classes too, so each object the bucket holds is readable."""
        return dict[str, batch.Held](await self.bulk_exists(hashes, concurrency))

    async def iter_hashes(self) -> AsyncIterator[str]:
        """Iterate over all cache hashes on remote (memory-efficient streaming)."""
        async with self._client() as client:
            names = self._iter_keys(client, f"{self._prefix}files/")
            async for hash_ in batch.cache_hashes(names, self._prefix):
                yield hash_

    async def list_hashes(self) -> set[str]:
        """List all cache hashes on remote (collects into memory)."""
        return await batch.collect_hashes(self.iter_hashes(), "gcs.list_hashes")

    async def upload_file(self, local_path: Path, cache_hash: str) -> None:
        """Upload a single file to remote, streamed from disk."""
        keys.validate_hash(cache_hash)
        async with self._client() as client:
            await self._upload(client, cache_hash, local_path)

    async def download_file(
        self, cache_hash: str, local_path: Path, *, readonly: bool = False
    ) -> None:
        """Download a single file from remote (atomic write via temp file, streamed)."""
        keys.validate_hash(cache_hash)
        key = keys.hash_to_key(self._prefix, cache_hash)
        async with self._client() as client:
            await keys.atomic_download(
                local_path,
                lambda dest: self._download_verified(client, key, dest, cache_hash),
                overwrite=True,
                readonly=readonly,
            )

    async def upload_batch(
        self,
        items: Sequence[tuple[Path | bytes, str]],
        concurrency: int = batch.DEFAULT_CONCURRENCY,
        callback: Callable[[int, int, str], None] | None = None,
    ) -> list[TransferResult]:
        """Upload many objects in parallel, each from a local file or its bytes held in memory
        (``_upload``); a failed object is reported, never raised.

        Missing or unusable credentials are the exception: they raise one RemoteConnectionError
        before any transfer starts, rather than a failed result per file.
        """
        return await batch.transfer_batch(
            [(h, source) for source, h in items],
            concurrency,
            callback,
            open_client=self._client,
            transfer_one=self._upload,
            metric="gcs.upload_batch",
        )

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
        content-addressed cache entries that other processes may be hardlinking. A failed
        download is reported in its result, never raised, except that missing or unusable
        credentials raise one RemoteConnectionError before any transfer starts.

        Args:
            readonly: If True, set file permissions to 0o444 (for cache files).
        """

        async def download_one(client: Storage, hash_: str, local_path: Path) -> None:
            key = keys.hash_to_key(self._prefix, hash_)
            await keys.atomic_download(
                local_path,
                lambda dest: self._download_verified(client, key, dest, hash_),
                overwrite=False,
                readonly=readonly,
            )

        return await batch.transfer_batch(
            items,
            concurrency,
            callback,
            open_client=self._client,
            transfer_one=download_one,
            metric="gcs.download_batch",
        )

    async def read_batch[T](
        self, readings: Mapping[str, keys.Reading[T]], concurrency: int = batch.DEFAULT_CONCURRENCY
    ) -> tuple[list[TransferResult], dict[str, T]]:
        """Give each cache object of ``readings`` to its reading as its bytes come, in parallel,
        each checked against its hash before its reading's result is taken. A failed read is
        reported in its result, never raised, except that missing or unusable credentials raise
        one RemoteConnectionError before any read starts."""
        return await batch.read_batch(
            readings,
            concurrency,
            open_client=self._client,
            read_one=self._read_verified,
            metric="gcs.read_batch",
        )

    async def object_sizes(
        self, hashes: list[str], concurrency: int = batch.DEFAULT_CONCURRENCY
    ) -> tuple[list[TransferResult], dict[str, int | None]]:
        """The size a download of each cache object of ``hashes`` gives, from one metadata request
        each, and for one stored encoded a download counted as it comes (``_size``): each
        request's result, a failed one as a failed download's, and each size by hash, None for an
        object the bucket lacks (``batch.object_sizes``)."""
        return await batch.object_sizes(
            hashes,
            concurrency,
            open_client=self._client,
            size_one=self._size,
            metric="gcs.object_sizes",
        )

    async def _write_row(self, stage_name: str, run_key: str, body: bytes, generation: str) -> bool:
        """Write the row with ``body`` in one simple upload on the condition
        ``ifGenerationMatch=<generation>`` (``0``: no object is there): True when stored, False
        on 412 (the condition failed).

        ``_with_retries`` sends a transient failure again with the same condition and does not
        retry a 412, so a retried write whose first attempt was stored finds its own row and
        returns False. The write counts only when the object resource returned is this row
        (``_upload_checked``).
        """
        key = keys.run_cache_key(self._prefix, stage_name, run_key)
        location = self._location(key)
        md5 = _md5_base64_of(body)
        async with self._client() as client:
            try:
                await self._upload_checked(
                    lambda: client.upload(
                        self._bucket,
                        key,
                        body,
                        content_type=_JSON,
                        parameters={"ifGenerationMatch": generation},
                        force_resumable_upload=False,
                        timeout=self._timeout,  # pyright: ignore[reportArgumentType] - gcloud-aio passes an aiohttp.ClientTimeout through
                    ),
                    key,
                    len(body),
                    md5,
                    "the row sent",
                )
            except _UploadNotStoredError as e:
                raise exceptions.RemoteConnectionError(
                    f"Write of the run-cache row {location} did not complete: {e} "
                    + f"(the row sent: {len(body)} bytes, MD5 {md5})"
                ) from None
            except aiohttp.ClientResponseError as e:
                if e.status == 412:
                    return False
                raise _remote_error(e, "write", location) from None
            except (aiohttp.ClientError, TimeoutError) as e:
                raise _remote_error(e, "write", location) from None
        return True

    async def put_run_cache_entry(self, stage_name: str, run_key: str, body: bytes) -> bool:
        """Create the row with ``body`` only where no object is (``ifGenerationMatch=0``): True
        when created, False on 412 (a row is already there)."""
        return await self._write_row(stage_name, run_key, body, "0")

    async def _row_body(self, client: Storage, key: str, location: str) -> bytes:
        """The bytes of the row at ``key`` (``location``, its URL), from one media download, the
        request and its body one attempt of ``_with_retries``. A row whose answer names a
        ``Content-Length`` over ``keys.MAX_ROW_BYTES`` is refused (``keys.row_too_large``)
        before its bytes are read; one that sends more than that without naming its length (an
        object Cloud Storage decompresses as it sends it) is refused once more than that has come,
        by the bytes that came. Any other failure is the client library's error, for the caller to
        report (``_read_row``)."""

        async def attempt() -> bytes:
            stream = await client.download_stream(
                self._bucket,
                key,
                timeout=self._timeout,  # pyright: ignore[reportArgumentType] - gcloud-aio passes an aiohttp.ClientTimeout through
            )
            async with stream:
                if stream.content_length > keys.MAX_ROW_BYTES:
                    raise keys.row_too_large(location, stream.content_length)
                return await keys.read_row_body(
                    stream.read,
                    location,
                    chunk_size=STREAM_CHUNK_SIZE,
                    timeout=STREAM_READ_TIMEOUT,
                )

        return await self._with_retries(attempt)

    async def _read_row[T](
        self, stage_name: str, run_key: str, read: Callable[[Storage, str, str], Awaitable[T]]
    ) -> T | None:
        """What ``read`` returns for the row of ``stage_name`` at ``run_key``, given a client, the
        row's key and its URL; None on 404 (no row). Any other failure of the read is
        ``_remote_error``'s, an answer the client library cannot parse (``ValueError``) among
        them, except two that are ``RemoteUnreachableError`` here, as on S3, so the run reads no
        more rows from the remote: a connection an OS error broke before the answer began
        (aiohttp's ``ClientOSError`` for a reset, which is no ``ConnectionError``, and an OS
        ``ConnectionError``, aiohttp's ``ClientConnectionResetError`` for a connection that
        closed while the request was written among them), and a read the server did not answer
        within ``STREAM_READ_TIMEOUT`` once ``_with_retries`` gave up (``TimeoutError``,
        aiohttp's ``ServerTimeoutError`` and ``SocketTimeoutError`` among them). A row read
        whose connection the server closed with no answer (``ServerDisconnectedError``), or
        whose body broke off (``ClientPayloadError``), is ``_remote_error``'s. A download that
        fails in either of the two ways fails only its own object (``_remote_error``)."""
        key = keys.run_cache_key(self._prefix, stage_name, run_key)
        location = self._location(key)
        async with self._client() as client:
            try:
                return await read(client, key, location)
            except aiohttp.ClientResponseError as e:
                if e.status == 404:
                    return None
                raise _remote_error(e, "read", location) from None
            except (aiohttp.ClientError, TimeoutError, OSError, ValueError) as e:
                # aiohttp raises a peer's reset as ClientOSError, no ConnectionError, and a hung
                # server's read as SocketTimeoutError, or the chunk wait_for's bare TimeoutError
                if isinstance(e, (aiohttp.ClientOSError, ConnectionError, TimeoutError)):
                    raise _unreachable(e, "read", location) from None
                raise _remote_error(e, "read", location) from None

    async def get_run_cache_entry(self, stage_name: str, run_key: str) -> keys.RowVersion | None:
        """The row's bytes with the generation they were read at; None on 404 (no row).

        The generation is read first (``download_metadata``), then the bytes (``_row_body``): a
        row rewritten between the two reads pairs the newer bytes with the older generation, so
        a replace at it answers 412 and keeps the newer row. Read the other way round, older
        bytes could pair with a newer generation, and a replace at it would overwrite a row
        this read never saw. A row whose metadata reports a ``size`` over
        ``keys.MAX_ROW_BYTES`` is refused (``keys.row_too_large``) and its bytes are not
        read. Any failure raises as ``_read_row`` says.
        """

        async def read(client: Storage, key: str, location: str) -> keys.RowVersion:
            # The parsed answer can be any JSON, whatever the client library's type says
            metadata = cast(
                "object",
                await self._with_retries(
                    lambda: client.download_metadata(
                        self._bucket,
                        key,
                        timeout=self._timeout,  # pyright: ignore[reportArgumentType] - gcloud-aio passes an aiohttp.ClientTimeout through
                    )
                ),
            )
            if not isinstance(metadata, dict):
                raise exceptions.RemoteConnectionError(
                    f"GCS read error for {location}: its metadata is not an object resource"
                )
            resource = cast("dict[str, object]", metadata)
            size = str(resource.get("size"))
            if size.isdigit() and int(size) > keys.MAX_ROW_BYTES:
                raise keys.row_too_large(location, int(size))
            body = await self._row_body(client, key, location)
            generation = str(resource.get("generation"))
            if not _GENERATION.fullmatch(generation):
                raise exceptions.RemoteConnectionError(
                    f"GCS read error for {location}: its metadata holds no generation"
                )
            return keys.RowVersion(body, generation)

        return await self._read_row(stage_name, run_key, read)

    async def get_run_cache_body(self, stage_name: str, run_key: str) -> bytes | None:
        """The row's bytes alone, from one media download (``_row_body``) and no metadata
        request; None on 404 (no row). A row over ``keys.MAX_ROW_BYTES`` is refused, and any
        failure raised, as ``get_run_cache_entry`` does."""
        return await self._read_row(stage_name, run_key, self._row_body)

    async def replace_run_cache_entry(
        self, stage_name: str, run_key: str, body: bytes, version: str
    ) -> bool:
        """Replace the row with ``body`` only while its generation is ``version``
        (``ifGenerationMatch``): True when replaced, False on 412 (the row was rewritten or
        deleted since; nothing is created)."""
        return await self._write_row(stage_name, run_key, body, version)
