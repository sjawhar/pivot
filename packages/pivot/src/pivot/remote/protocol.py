"""The interface every remote cache backend implements, and the factory that picks one."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Protocol

from pivot import exceptions
from pivot.remote import config as remote_config

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable
    from pathlib import Path

    from pivot.types import TransferResult


# The most bytes a run-cache row may hold. A backend refuses a larger row by the size the remote
# reports, before it reads the bytes (``exceptions.RemoteRowTooLargeError``): a row names a
# stage's outputs and reads, so a larger object at a row's key is no row this pivot wrote.
MAX_ROW_BYTES = 16 * 1024 * 1024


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


class RemoteStorage(Protocol):
    """Content-addressed cache storage behind an s3:// or gs:// URL."""

    @property
    def url(self) -> str:
        """Normalized URL for identity comparison."""
        ...

    async def exists(self, cache_hash: str) -> bool: ...

    async def bulk_exists(self, hashes: list[str], concurrency: int = ...) -> dict[str, bool]: ...

    def iter_hashes(self) -> AsyncIterator[str]: ...

    async def list_hashes(self) -> set[str]: ...

    async def upload_file(self, local_path: Path, cache_hash: str) -> None: ...

    async def download_file(
        self, cache_hash: str, local_path: Path, *, readonly: bool = False
    ) -> None: ...

    async def upload_batch(
        self,
        items: list[tuple[Path, str]],
        concurrency: int = ...,
        callback: Callable[[int, int, str], None] | None = None,
    ) -> list[TransferResult]: ...

    async def download_batch(
        self,
        items: list[tuple[str, Path]],
        concurrency: int = ...,
        callback: Callable[[int, int, str], None] | None = None,
        *,
        readonly: bool = False,
    ) -> list[TransferResult]: ...

    async def put_run_cache_entry(self, stage_name: str, run_key: str, body: bytes) -> bool:
        """Create ``stage_name``'s row for ``run_key`` (``keys.run_cache_key``) holding ``body``,
        only where no row is: True when created, False when a row is already there."""
        ...

    async def get_run_cache_entry(self, stage_name: str, run_key: str) -> RowVersion | None:
        """The row's bytes with the version they were read at, or None when there is no row. A
        row over ``MAX_ROW_BYTES`` raises ``row_too_large``'s error, its bytes unread; any other
        failure of the read, whatever raised it, the backend's ``RemoteError``."""
        ...

    async def get_run_cache_body(self, stage_name: str, run_key: str) -> bytes | None:
        """The row's bytes alone, or None when there is no row: a read that writes nothing back
        needs no version, so it takes the fewest requests the backend allows. A row over
        ``MAX_ROW_BYTES`` and any failure raise as ``get_run_cache_entry``'s do."""
        ...

    async def replace_run_cache_entry(
        self, stage_name: str, run_key: str, body: bytes, version: str
    ) -> bool:
        """Replace the row with ``body`` only while it is at ``version`` (a ``RowVersion``'s):
        True when replaced, False when the row was rewritten or deleted since. Never creates."""
        ...


def open_remote(url: str) -> RemoteStorage:
    """Open the remote backend for ``url``'s scheme (s3:// or gs://)."""
    scheme, _, _ = remote_config.validate_remote_url(url)
    match scheme:
        case remote_config.RemoteScheme.S3:
            # Imported here: each backend imports this module (RowVersion)
            from pivot.remote import storage

            return storage.S3Remote(url)
        case remote_config.RemoteScheme.GS:
            # Imported here so importing this module loads neither the GCS backend nor aiohttp
            from pivot.remote import gcs

            return gcs.GCSRemote(url)
