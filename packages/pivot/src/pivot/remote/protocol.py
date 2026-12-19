"""The interface every remote cache backend implements, and the factory that picks one."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from pivot.remote import config as remote_config
from pivot.remote import storage

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Mapping, Sequence
    from pathlib import Path

    from pivot import exceptions
    from pivot.remote import batch, keys
    from pivot.types import TransferResult


class RemoteStorage(Protocol):
    """Content-addressed cache storage behind an s3:// or gs:// URL."""

    @property
    def url(self) -> str:
        """Normalized URL for identity comparison."""
        ...

    async def exists(self, cache_hash: str) -> bool: ...

    async def bulk_exists(self, hashes: list[str], concurrency: int = ...) -> dict[str, bool]:
        """Whether the remote holds each cache object of ``hashes``, ``concurrency`` requests at
        once: one it holds counts whether or not a download can read it now, so a push sends it
        no more. A failed request raises ``RemoteError``."""
        ...

    async def bulk_readable(
        self, hashes: list[str], concurrency: int = ...
    ) -> dict[str, batch.Held]:
        """``bulk_exists``'s check, failing as it fails, where each answer also says whether a
        download can read the object now: True for one the remote holds and serves, False for one
        it lacks, and ``batch.Unreadable``, with why, for one it holds and serves no download of
        now. On S3 that is an object archived in GLACIER or DEEP_ARCHIVE with no completed restore,
        which costs one HEAD more where a large batch is listed; every other S3 object, and every
        Cloud Storage object in any storage class, is readable from ``bulk_exists``'s requests."""
        ...

    def iter_hashes(self) -> AsyncIterator[str]: ...

    async def list_hashes(self) -> set[str]: ...

    async def upload_file(self, local_path: Path, cache_hash: str) -> None: ...

    async def download_file(
        self, cache_hash: str, local_path: Path, *, readonly: bool = False
    ) -> None: ...

    async def upload_batch(
        self,
        items: Sequence[tuple[Path | bytes, str]],
        concurrency: int = ...,
        callback: Callable[[int, int, str], None] | None = None,
    ) -> list[TransferResult]:
        """Upload each object of ``items`` from its source, a local file or its bytes held in
        memory, ``concurrency`` at once: every upload's result, a failed one reported in it."""
        ...

    async def download_batch(
        self,
        items: list[tuple[str, Path]],
        concurrency: int = ...,
        callback: Callable[[int, int, str], None] | None = None,
        *,
        readonly: bool = False,
    ) -> list[TransferResult]: ...

    async def read_batch[T](
        self, readings: Mapping[str, keys.Reading[T]], concurrency: int = ...
    ) -> tuple[list[TransferResult], dict[str, T]]:
        """Give each cache object of ``readings`` to its reading as its bytes come
        (``keys.Reading``), ``concurrency`` at once, writing nothing to disk; once an object's
        bytes have all come and hash to its key, take its reading's result. Returns every read's
        result, a failed one as ``download_batch`` reports it, and each result taken, by hash."""
        ...

    async def object_sizes(
        self, hashes: list[str], concurrency: int = ...
    ) -> dict[str, int | exceptions.RemoteError | None]:
        """The size in bytes a download of each cache object of ``hashes`` gives, None for one
        the remote lacks, or the ``RemoteError`` of its own request (``RemoteUnreachableError``
        where no connection to the remote could be made), ``concurrency`` requests at once,
        holding no object's bytes. Each object's answer is its own: one that fails leaves the
        others' sizes. A failure met before any object is asked (no client can be opened)
        raises its ``RemoteError``."""
        ...

    async def put_run_cache_entry(self, stage_name: str, run_key: str, body: bytes) -> bool:
        """Create ``stage_name``'s row for ``run_key`` (``keys.run_cache_key``) holding ``body``,
        only where no row is: True when created, False when a row is already there."""
        ...

    async def get_run_cache_entry(self, stage_name: str, run_key: str) -> keys.RowVersion | None:
        """The row's bytes with the version they were read at, or None when there is no row. A
        row whose reported length is over ``keys.MAX_ROW_BYTES`` raises ``keys.row_too_large``'s
        error with its bytes unread; otherwise, ``keys.read_row_body`` refuses the row if it
        reads one byte past the cap. Any other read failure raises the backend's ``RemoteError``.
        """
        ...

    async def get_run_cache_body(self, stage_name: str, run_key: str) -> bytes | None:
        """The row's bytes alone, or None when there is no row: a read that writes nothing back
        needs no version, so it takes the fewest requests the backend allows. A row over
        ``keys.MAX_ROW_BYTES`` and any failure raise as ``get_run_cache_entry``'s do."""
        ...

    async def replace_run_cache_entry(
        self, stage_name: str, run_key: str, body: bytes, version: str
    ) -> bool:
        """Replace the row with ``body`` only while it is at ``version`` (a ``keys.RowVersion``'s):
        True when replaced, False when the row was rewritten or deleted since. Never creates."""
        ...


def open_remote(url: str) -> RemoteStorage:
    """Open the remote backend for ``url``'s scheme (s3:// or gs://)."""
    scheme, _, _ = remote_config.validate_remote_url(url)
    match scheme:
        case remote_config.RemoteScheme.S3:
            return storage.S3Remote(url)
        case remote_config.RemoteScheme.GS:
            # Imported here so importing this module loads neither the GCS backend nor aiohttp
            from pivot.remote import gcs

            return gcs.GCSRemote(url)
