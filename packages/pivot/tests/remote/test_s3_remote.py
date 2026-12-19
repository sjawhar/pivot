from __future__ import annotations

import asyncio
import errno
import functools
import os
import pathlib
import tempfile
from typing import TYPE_CHECKING, Any

import pytest
import xxhash
from botocore import exceptions as botocore_exc

from pivot import exceptions
from pivot.remote import batch, keys
from pivot.remote import storage as remote_mod
from pivot.storage import cache

if TYPE_CHECKING:
    import types
    from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping, Sequence

    from pytest_mock import MockerFixture
    from types_aiobotocore_s3 import S3Client
    from types_aiobotocore_s3.literals import StorageClassType


def _helper_patch_s3_client(
    mocker: MockerFixture,
    s3_remote: remote_mod.S3Remote,
    client: Any,
) -> None:
    mock_client_cm = mocker.AsyncMock()
    mock_client_cm.__aenter__.return_value = client
    mocker.patch.object(s3_remote._session, "client", return_value=mock_client_cm)


def _helper_hash(content: bytes) -> str:
    """Content-addressed key for content, as pivot's cache computes it."""
    return xxhash.xxh64(content).hexdigest()


class _Whole:
    """A reading (``keys.Reading``) that holds an object's whole bytes."""

    def __init__(self) -> None:
        self.data: bytearray = bytearray()

    def start(self) -> None:
        self.data = bytearray()

    def received(self, chunk: bytes) -> None:
        self.data += chunk

    def result(self) -> bytes:
        return bytes(self.data)


# -----------------------------------------------------------------------------
# S3Remote Initialization Tests
# -----------------------------------------------------------------------------


def test_s3_remote_init_basic() -> None:
    """S3Remote parses bucket and prefix from URL."""
    r = remote_mod.S3Remote("s3://my-bucket/my-prefix")
    assert r.bucket == "my-bucket"
    assert r.prefix == "my-prefix/"


def test_s3_remote_init_no_prefix() -> None:
    """S3Remote handles URL without prefix."""
    r = remote_mod.S3Remote("s3://my-bucket")
    assert r.bucket == "my-bucket"
    assert r.prefix == ""


def test_s3_remote_init_nested_prefix() -> None:
    """S3Remote handles nested prefix path."""
    r = remote_mod.S3Remote("s3://bucket/path/to/cache")
    assert r.bucket == "bucket"
    assert r.prefix == "path/to/cache/"


def test_s3_remote_init_invalid_url() -> None:
    """S3Remote raises on invalid URL."""
    with pytest.raises(exceptions.InvalidRemoteURLError):
        remote_mod.S3Remote("not-an-s3-url")


def test_s3_remote_init_rejects_gs_url() -> None:
    """S3Remote refuses a gs:// URL rather than treating its bucket as an S3 bucket."""
    with pytest.raises(exceptions.InvalidRemoteURLError, match="s3://bucket/prefix"):
        remote_mod.S3Remote("gs://bucket/prefix")


@pytest.mark.parametrize(
    "input_url,expected_url",
    [
        pytest.param("s3://bucket/prefix", "s3://bucket/prefix", id="basic_prefix"),
        pytest.param("s3://bucket", "s3://bucket", id="no_prefix"),
        pytest.param("s3://bucket/path/to/cache", "s3://bucket/path/to/cache", id="nested_prefix"),
        pytest.param("s3://bucket/prefix/", "s3://bucket/prefix", id="trailing_slash_stripped"),
    ],
)
def test_s3_remote_url_normalization(input_url: str, expected_url: str) -> None:
    """S3Remote.url property normalizes URLs consistently."""
    r = remote_mod.S3Remote(input_url)
    assert r.url == expected_url, f"URL normalization failed for {input_url}"


def test_is_not_found_error_true() -> None:
    """_is_not_found_error returns True for 404."""
    error = botocore_exc.ClientError(
        {"Error": {"Code": "404", "Message": "Not Found"}}, "HeadObject"
    )
    assert remote_mod._is_not_found_error(error) is True


def test_is_not_found_error_false() -> None:
    """_is_not_found_error returns False for non-404."""
    error_403 = botocore_exc.ClientError(
        {"Error": {"Code": "403", "Message": "Forbidden"}}, "HeadObject"
    )
    assert remote_mod._is_not_found_error(error_403) is False

    error_empty = botocore_exc.ClientError({}, "HeadObject")
    assert remote_mod._is_not_found_error(error_empty) is False


# -----------------------------------------------------------------------------
# Async Method Tests (Moto)
# -----------------------------------------------------------------------------


async def test_exists_true(s3_remote: remote_mod.S3Remote, aioboto3_s3_client: S3Client) -> None:
    """exists returns True when object exists."""
    cache_hash = "abcdef1234567890"
    await aioboto3_s3_client.put_object(
        Bucket=s3_remote.bucket,
        Key=keys.hash_to_key(s3_remote.prefix, cache_hash),
        Body=b"test",
    )

    result = await s3_remote.exists(cache_hash)

    assert result is True


async def test_exists_false_404(s3_remote: remote_mod.S3Remote) -> None:
    """exists returns False on 404 error."""
    result = await s3_remote.exists("abcdef1234567890")

    assert result is False


async def test_exists_raises_on_other_error(
    s3_remote: remote_mod.S3Remote, mocker: MockerFixture
) -> None:
    """exists raises RemoteConnectionError on non-404 errors."""
    mock_client = mocker.AsyncMock()
    error = botocore_exc.ClientError(
        {"Error": {"Code": "403", "Message": "Forbidden"}}, "HeadObject"
    )
    mock_client.head_object = mocker.AsyncMock(side_effect=error)
    _helper_patch_s3_client(mocker, s3_remote, mock_client)

    with pytest.raises(exceptions.RemoteConnectionError, match="S3 error"):
        await s3_remote.exists("abcdef1234567890")


async def test_s3_exists_auth_error_expired_token(
    s3_remote: remote_mod.S3Remote, mocker: MockerFixture
) -> None:
    """exists raises RemoteConnectionError with friendly message for expired token."""
    mock_client = mocker.AsyncMock()
    error = botocore_exc.ClientError(
        {"Error": {"Code": "ExpiredTokenException", "Message": "Token expired"}},
        "HeadObject",
    )
    mock_client.head_object = mocker.AsyncMock(side_effect=error)
    _helper_patch_s3_client(mocker, s3_remote, mock_client)

    with pytest.raises(
        exceptions.RemoteConnectionError,
        match="aws sso login",
    ):
        await s3_remote.exists("abcdef1234567890")


async def test_s3_exists_auth_error_no_credentials(
    s3_remote: remote_mod.S3Remote, mocker: MockerFixture
) -> None:
    """exists raises RemoteConnectionError with friendly message for missing credentials."""
    mock_client = mocker.AsyncMock()
    error = botocore_exc.NoCredentialsError()
    mock_client.head_object = mocker.AsyncMock(side_effect=error)
    _helper_patch_s3_client(mocker, s3_remote, mock_client)

    with pytest.raises(
        exceptions.RemoteConnectionError,
        match="AWS credentials",
    ):
        await s3_remote.exists("abcdef1234567890")


async def test_s3_exists_non_auth_error_still_generic(
    s3_remote: remote_mod.S3Remote, mocker: MockerFixture
) -> None:
    """exists raises RemoteConnectionError with generic message for non-auth errors."""
    mock_client = mocker.AsyncMock()
    error = botocore_exc.ClientError(
        {"Error": {"Code": "InternalError", "Message": "Internal server error"}},
        "HeadObject",
    )
    mock_client.head_object = mocker.AsyncMock(side_effect=error)
    _helper_patch_s3_client(mocker, s3_remote, mock_client)

    with pytest.raises(
        exceptions.RemoteConnectionError,
        match="S3 error",
    ):
        await s3_remote.exists("abcdef1234567890")


async def test_s3_iter_hashes_auth_error(
    s3_remote: remote_mod.S3Remote, mocker: MockerFixture
) -> None:
    """iter_hashes raises RemoteConnectionError with friendly message for auth errors."""
    mock_client = mocker.AsyncMock()
    error = botocore_exc.ClientError(
        {"Error": {"Code": "ExpiredTokenException", "Message": "Token expired"}},
        "ListObjectsV2",
    )

    class _FailingAsyncIterator:
        def __aiter__(self) -> _FailingAsyncIterator:
            return self

        async def __anext__(self) -> Any:  # noqa: ANN401
            raise error

    mock_paginator = mocker.MagicMock()
    mock_paginator.paginate = mocker.MagicMock(return_value=_FailingAsyncIterator())
    mock_client.get_paginator = mocker.Mock(return_value=mock_paginator)
    _helper_patch_s3_client(mocker, s3_remote, mock_client)

    with pytest.raises(
        exceptions.RemoteConnectionError,
        match="aws sso login",
    ):
        async for _ in s3_remote.iter_hashes():
            pass


async def test_s3_upload_file_auth_error(
    s3_remote: remote_mod.S3Remote,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
) -> None:
    """upload_file raises RemoteConnectionError with friendly message for auth errors."""
    mock_client = mocker.AsyncMock()
    error = botocore_exc.ClientError(
        {"Error": {"Code": "ExpiredTokenException", "Message": "Token expired"}},
        "PutObject",
    )
    mock_client.put_object = mocker.AsyncMock(side_effect=error)
    _helper_patch_s3_client(mocker, s3_remote, mock_client)

    test_file = tmp_path / "test.txt"
    test_file.write_bytes(b"test content")

    with pytest.raises(
        exceptions.RemoteConnectionError,
        match="aws sso login",
    ):
        await s3_remote.upload_file(test_file, "abc123def4567890")


async def test_s3_download_file_auth_error(
    s3_remote: remote_mod.S3Remote,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
) -> None:
    """download_file raises RemoteError when auth fails during S3 get_object.

    Note: _download_verified catches the ClientError and wraps it as RemoteError
    before download_file's auth-specific handler can run.
    """
    mock_client = mocker.AsyncMock()
    error = botocore_exc.ClientError(
        {"Error": {"Code": "ExpiredTokenException", "Message": "Token expired"}},
        "GetObject",
    )
    mock_client.get_object = mocker.AsyncMock(side_effect=error)
    _helper_patch_s3_client(mocker, s3_remote, mock_client)

    local_path = tmp_path / "downloaded.txt"

    with pytest.raises(
        exceptions.RemoteError,
        match="Failed to download from S3",
    ):
        await s3_remote.download_file("abc123def4567890", local_path)


@pytest.mark.parametrize(
    ("cache_hash", "error"),
    [
        pytest.param(
            "abc123def4567890",
            botocore_exc.EndpointConnectionError(endpoint_url="http://127.0.0.1:9/b/files/ab"),
            id="refused",
        ),
        pytest.param(
            "abc123def4567890",
            botocore_exc.ConnectTimeoutError(endpoint_url="http://10.255.255.1:9/b/files/ab"),
            id="connect-timeout",
        ),
        pytest.param(
            "4040404040404040",
            botocore_exc.EndpointConnectionError(
                endpoint_url="http://127.0.0.1:9/b/files/40/40404040404040"
            ),
            id="refused-for-a-key-holding-404",
        ),
    ],
)
async def test_s3_download_that_cannot_connect_is_unreachable(
    s3_remote: remote_mod.S3Remote,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    cache_hash: str,
    error: Exception,
) -> None:
    """A download that cannot connect to S3 raises RemoteUnreachableError, so a caller knows the
    remote, not one object, is unusable; a key whose text holds 404 is not "not found"."""
    mock_client = mocker.AsyncMock()
    mock_client.get_object = mocker.AsyncMock(side_effect=error)
    _helper_patch_s3_client(mocker, s3_remote, mock_client)

    with pytest.raises(exceptions.RemoteUnreachableError, match="Failed to download from S3"):
        await s3_remote.download_file(cache_hash, tmp_path / "downloaded.txt")


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(
            botocore_exc.ReadTimeoutError(endpoint_url="http://127.0.0.1:9/b/files/ab"),
            id="read-timeout",
        ),
        pytest.param(
            botocore_exc.ConnectionClosedError(endpoint_url="http://127.0.0.1:9/b/files/ab"),
            id="closed-before-the-reply",
        ),
        pytest.param(
            botocore_exc.ClientError(
                {"Error": {"Code": "403", "Message": "Forbidden"}}, "GetObject"
            ),
            id="403",
        ),
    ],
)
async def test_s3_download_the_remote_answered_is_not_unreachable(
    s3_remote: remote_mod.S3Remote, tmp_path: pathlib.Path, mocker: MockerFixture, error: Exception
) -> None:
    """A download that reached S3 and failed is that object's error, not RemoteUnreachableError,
    so get keeps using the remote for its other targets."""
    mock_client = mocker.AsyncMock()
    mock_client.get_object = mocker.AsyncMock(side_effect=error)
    _helper_patch_s3_client(mocker, s3_remote, mock_client)

    with pytest.raises(exceptions.RemoteError) as exc_info:
        await s3_remote.download_file("abc123def4567890", tmp_path / "downloaded.txt")

    assert not isinstance(exc_info.value, exceptions.RemoteUnreachableError)


async def test_upload_file(
    s3_remote: remote_mod.S3Remote,
    tmp_path: pathlib.Path,
    aioboto3_s3_client: S3Client,
) -> None:
    """upload_file puts object to S3."""
    cache_hash = "abc123def4567890"
    test_file = tmp_path / "test.txt"
    test_file.write_bytes(b"test content")

    await s3_remote.upload_file(test_file, cache_hash)

    response = await aioboto3_s3_client.get_object(
        Bucket=s3_remote.bucket,
        Key=keys.hash_to_key(s3_remote.prefix, cache_hash),
    )
    content = await response["Body"].read()

    assert content == b"test content"


async def test_download_file(
    s3_remote: remote_mod.S3Remote,
    tmp_path: pathlib.Path,
    aioboto3_s3_client: S3Client,
) -> None:
    """download_file gets object from S3."""
    cache_hash = _helper_hash(b"downloaded content")
    await aioboto3_s3_client.put_object(
        Bucket=s3_remote.bucket,
        Key=keys.hash_to_key(s3_remote.prefix, cache_hash),
        Body=b"downloaded content",
    )

    dest_file = tmp_path / "dest.txt"

    await s3_remote.download_file(cache_hash, dest_file)

    assert dest_file.read_bytes() == b"downloaded content"


async def test_download_file_streaming_body_api_regression(
    s3_remote: remote_mod.S3Remote,
    tmp_path: pathlib.Path,
    aioboto3_s3_client: S3Client,
) -> None:
    """Regression test: StreamingBody.read() works without async-with."""
    cache_hash = _helper_hash(b"test content for regression")
    await aioboto3_s3_client.put_object(
        Bucket=s3_remote.bucket,
        Key=keys.hash_to_key(s3_remote.prefix, cache_hash),
        Body=b"test content for regression",
    )

    file_path = tmp_path / "downloaded.txt"

    await s3_remote.download_file(cache_hash, file_path)

    assert file_path.read_bytes() == b"test content for regression"


async def test_download_file_readonly(
    s3_remote: remote_mod.S3Remote,
    tmp_path: pathlib.Path,
    aioboto3_s3_client: S3Client,
) -> None:
    """download_file with readonly=True sets 0o444 permissions (for cache files)."""
    cache_hash = _helper_hash(b"cached content")
    await aioboto3_s3_client.put_object(
        Bucket=s3_remote.bucket,
        Key=keys.hash_to_key(s3_remote.prefix, cache_hash),
        Body=b"cached content",
    )

    dest_file = tmp_path / "cached.txt"

    await s3_remote.download_file(cache_hash, dest_file, readonly=True)

    assert dest_file.read_bytes() == b"cached content"
    # Verify read-only permissions (0o444)
    mode = dest_file.stat().st_mode & 0o777
    assert mode == 0o444, f"Expected 0o444, got {oct(mode)}"


async def test_bulk_exists(s3_remote: remote_mod.S3Remote, aioboto3_s3_client: S3Client) -> None:
    """bulk_exists checks multiple hashes in parallel."""
    hashes = ["a1b2c3d4e5f6789a", "b2c3d4e5f6789ab1", "c3d4e5f6789ab1c2"]
    existing = {hashes[0], hashes[2]}

    for cache_hash in existing:
        await aioboto3_s3_client.put_object(
            Bucket=s3_remote.bucket,
            Key=keys.hash_to_key(s3_remote.prefix, cache_hash),
            Body=b"content",
        )

    result = await s3_remote.bulk_exists(hashes)

    assert result[hashes[0]] is True
    assert result[hashes[1]] is False
    assert result[hashes[2]] is True


async def test_bulk_exists_raises_on_non_404_error(
    s3_remote: remote_mod.S3Remote, mocker: MockerFixture
) -> None:
    """bulk_exists raises RemoteConnectionError on non-404 errors."""
    mock_client = mocker.AsyncMock()
    error = botocore_exc.ClientError(
        {"Error": {"Code": "403", "Message": "Forbidden"}}, "HeadObject"
    )
    mock_client.head_object = mocker.AsyncMock(side_effect=error)
    _helper_patch_s3_client(mocker, s3_remote, mock_client)

    with pytest.raises(exceptions.RemoteConnectionError, match="bulk_exists failed"):
        await s3_remote.bulk_exists(["a1b2c3d4e5f6789a", "b2c3d4e5f6789ab1", "c3d4e5f6789ab1c2"])


async def test_bulk_exists_uses_list_for_large_batches(
    s3_remote: remote_mod.S3Remote,
    aioboto3_s3_client: S3Client,
) -> None:
    """bulk_exists returns expected results for large batches (>= 50 hashes)."""
    hashes = [f"a{i:015x}" for i in range(60)]
    existing_hashes = set(hashes[::2])

    for cache_hash in existing_hashes:
        await aioboto3_s3_client.put_object(
            Bucket=s3_remote.bucket,
            Key=keys.hash_to_key(s3_remote.prefix, cache_hash),
            Body=b"content",
        )

    result = await s3_remote.bulk_exists(hashes)

    for cache_hash in existing_hashes:
        assert result[cache_hash] is True, f"Hash {cache_hash} should exist"
    for cache_hash in set(hashes) - existing_hashes:
        assert result[cache_hash] is False, f"Hash {cache_hash} should not exist"


# -----------------------------------------------------------------------------
# bulk_readable: whether S3 serves a GET of each object it holds
# -----------------------------------------------------------------------------

# An archived object's restore state, as S3's HEAD gives it (its Restore header)
_RESTORING_HEADER = 'ongoing-request="true"'
_RESTORED_HEADER = 'ongoing-request="false", expiry-date="Fri, 21 Dec 2029 00:00:00 GMT"'


async def _helper_listing(
    contents: Sequence[Mapping[str, object]], **request: object
) -> AsyncGenerator[dict[str, object]]:
    """S3's listing (``list_objects_v2``'s pages) of ``contents``, in one page, whatever the
    request asks."""
    del request
    yield {"Contents": contents}


@pytest.mark.parametrize(
    ("head", "expected", "heads"),
    [
        pytest.param({}, True, 0, id="standard"),
        pytest.param(
            {"StorageClass": "GLACIER"},
            batch.Unreadable("archived in GLACIER with no completed restore"),
            1,
            id="glacier",
        ),
        pytest.param(
            {"StorageClass": "DEEP_ARCHIVE"},
            batch.Unreadable("archived in DEEP_ARCHIVE with no completed restore"),
            1,
            id="deep-archive",
        ),
        pytest.param(
            {"StorageClass": "GLACIER", "Restore": _RESTORING_HEADER},
            batch.Unreadable("archived in GLACIER with no completed restore"),
            1,
            id="glacier-restoring",
        ),
        pytest.param(
            {"StorageClass": "GLACIER", "Restore": _RESTORED_HEADER}, True, 1, id="glacier-restored"
        ),
        pytest.param(
            {"StorageClass": "DEEP_ARCHIVE", "Restore": _RESTORING_HEADER},
            batch.Unreadable("archived in DEEP_ARCHIVE with no completed restore"),
            1,
            id="deep-archive-restoring",
        ),
        pytest.param(
            {"StorageClass": "DEEP_ARCHIVE", "Restore": _RESTORED_HEADER},
            True,
            1,
            id="deep-archive-restored",
        ),
        pytest.param({"StorageClass": "GLACIER_IR"}, True, 0, id="glacier-instant-retrieval"),
        pytest.param(
            {"StorageClass": "INTELLIGENT_TIERING"}, True, 1, id="intelligent-tiering-access"
        ),
        pytest.param(
            {"StorageClass": "INTELLIGENT_TIERING", "Restore": _RESTORED_HEADER},
            True,
            1,
            id="intelligent-tiering-access-restored",
        ),
        pytest.param(
            {"StorageClass": "INTELLIGENT_TIERING", "ArchiveStatus": "ARCHIVE_ACCESS"},
            batch.Unreadable(
                "archived in the ARCHIVE_ACCESS tier of INTELLIGENT_TIERING with no completed "
                + "restore"
            ),
            1,
            id="intelligent-tiering-archive-access",
        ),
        pytest.param(
            {
                "StorageClass": "INTELLIGENT_TIERING",
                "ArchiveStatus": "ARCHIVE_ACCESS",
                "Restore": _RESTORING_HEADER,
            },
            batch.Unreadable(
                "archived in the ARCHIVE_ACCESS tier of INTELLIGENT_TIERING with no completed "
                + "restore"
            ),
            1,
            id="intelligent-tiering-archive-access-restoring",
        ),
        pytest.param(
            {
                "StorageClass": "INTELLIGENT_TIERING",
                "ArchiveStatus": "ARCHIVE_ACCESS",
                "Restore": _RESTORED_HEADER,
            },
            True,
            1,
            id="intelligent-tiering-archive-access-restored",
        ),
        pytest.param(
            {"StorageClass": "INTELLIGENT_TIERING", "ArchiveStatus": "DEEP_ARCHIVE_ACCESS"},
            batch.Unreadable(
                "archived in the DEEP_ARCHIVE_ACCESS tier of INTELLIGENT_TIERING with no "
                + "completed restore"
            ),
            1,
            id="intelligent-tiering-deep-archive-access",
        ),
        pytest.param(
            {
                "StorageClass": "INTELLIGENT_TIERING",
                "ArchiveStatus": "DEEP_ARCHIVE_ACCESS",
                "Restore": _RESTORING_HEADER,
            },
            batch.Unreadable(
                "archived in the DEEP_ARCHIVE_ACCESS tier of INTELLIGENT_TIERING with no "
                + "completed restore"
            ),
            1,
            id="intelligent-tiering-deep-archive-access-restoring",
        ),
        pytest.param(
            {
                "StorageClass": "INTELLIGENT_TIERING",
                "ArchiveStatus": "DEEP_ARCHIVE_ACCESS",
                "Restore": _RESTORED_HEADER,
            },
            True,
            1,
            id="intelligent-tiering-deep-archive-access-restored",
        ),
    ],
)
async def test_bulk_readable_by_head_and_by_listing_says_whether_a_get_serves_an_object(
    mocker: MockerFixture, head: dict[str, str], expected: batch.Held, heads: int
) -> None:
    """S3 serves no GET of an object archived in GLACIER or DEEP_ARCHIVE, or in an archive tier of
    INTELLIGENT_TIERING (ARCHIVE_ACCESS, DEEP_ARCHIVE_ACCESS), until a restore of it completes,
    and serves one of a STANDARD or GLACIER_IR object, or of an INTELLIGENT_TIERING object in
    another tier, at once. ``bulk_readable`` says so of one object from its HEAD (its
    ``StorageClass``, left out for STANDARD, its ``ArchiveStatus`` and its ``Restore`` header),
    and of the same object among a batch it lists, where the listing shows each object's class
    and an object asked for whose class only a HEAD can answer for (GLACIER, DEEP_ARCHIVE,
    INTELLIGENT_TIERING, whose tier no listing shows) gets the same HEAD: the same answer by
    either path, from ``bulk_exists``'s listing request and that one HEAD more. ``bulk_exists``
    says S3 holds it whatever its class, by either path, with no HEAD from its listing."""
    r = remote_mod.S3Remote("s3://bucket/prefix")
    hashes = [f"a{i:015x}" for i in range(batch.BULK_EXISTS_LIST_THRESHOLD)]
    listed_class = head.get("StorageClass", "STANDARD")
    client = mocker.AsyncMock()
    client.head_object = mocker.AsyncMock(return_value={"ContentLength": 7, **head})
    paginator = mocker.MagicMock()
    paginator.paginate = mocker.MagicMock(
        side_effect=functools.partial(
            _helper_listing,
            [{"Key": keys.hash_to_key(r.prefix, hashes[0]), "StorageClass": listed_class}]
            + [
                {"Key": keys.hash_to_key(r.prefix, h), "StorageClass": "STANDARD"}
                for h in hashes[1:]
            ],
        )
    )
    client.get_paginator = mocker.Mock(return_value=paginator)
    _helper_patch_s3_client(mocker, r, client)

    by_head = await r.bulk_readable(hashes[:1])
    by_listing = await r.bulk_readable(hashes)
    held_by_head = await r.bulk_exists(hashes[:1])
    held_by_listing = await r.bulk_exists(hashes)

    assert by_head == {hashes[0]: expected}
    assert by_listing == {**dict.fromkeys(hashes, True), hashes[0]: expected}
    assert held_by_head == {hashes[0]: True}
    assert held_by_listing == dict.fromkeys(hashes, True)
    head_keys = [call.kwargs["Key"] for call in client.head_object.await_args_list]
    assert head_keys == [keys.hash_to_key(r.prefix, hashes[0])] * (2 + heads)
    assert (
        paginator.paginate.call_args_list
        == [mocker.call(Bucket="bucket", Prefix="prefix/files/a0/")] * 2
    )


async def test_bulk_readable_by_listing_heads_no_object_outside_an_archive_class_or_not_asked_for(
    mocker: MockerFixture,
) -> None:
    """A listing whose objects asked for are all outside an archive class and Intelligent-Tiering
    (STANDARD, or no class named) answers each from the listing alone, as does one whose GLACIER
    and INTELLIGENT_TIERING objects are not asked for: ``bulk_readable`` sends ``bulk_exists``'s
    listing request and no HEAD."""
    r = remote_mod.S3Remote("s3://bucket/prefix")
    hashes = [f"a{i:015x}" for i in range(batch.BULK_EXISTS_LIST_THRESHOLD)]
    held = hashes[::2]
    contents = [
        {"Key": keys.hash_to_key(r.prefix, "a0ffffffffffffff"), "StorageClass": "GLACIER"},
        {
            "Key": keys.hash_to_key(r.prefix, "a0fffffffffffffe"),
            "StorageClass": "INTELLIGENT_TIERING",
        },
        {"Key": keys.hash_to_key(r.prefix, held[0])},
        *({"Key": keys.hash_to_key(r.prefix, h), "StorageClass": "STANDARD"} for h in held[1:]),
    ]
    client = mocker.AsyncMock()
    client.head_object = mocker.AsyncMock(
        return_value={"ContentLength": 7, "StorageClass": "GLACIER"}
    )
    paginator = mocker.MagicMock()
    paginator.paginate = mocker.MagicMock(side_effect=functools.partial(_helper_listing, contents))
    client.get_paginator = mocker.Mock(return_value=paginator)
    _helper_patch_s3_client(mocker, r, client)

    readable = await r.bulk_readable(hashes)
    exists = await r.bulk_exists(hashes)

    assert readable == exists == {h: h in held for h in hashes}
    client.head_object.assert_not_awaited()
    assert (
        paginator.paginate.call_args_list
        == [mocker.call(Bucket="bucket", Prefix="prefix/files/a0/")] * 2
    )


async def _helper_restore(client: S3Client, bucket: str, key: str) -> None:
    """Ask S3 to restore the archived object at ``key`` for a day; moto completes the restore at
    once."""
    await client.restore_object(Bucket=bucket, Key=key, RestoreRequest={"Days": 1})


async def _helper_no_restore(client: S3Client, bucket: str, key: str) -> None:
    """Ask S3 to restore nothing."""
    del client, bucket, key


@pytest.mark.parametrize(
    ("storage_class", "arrange", "served"),
    [
        pytest.param("STANDARD", _helper_no_restore, True, id="standard"),
        pytest.param("GLACIER", _helper_no_restore, False, id="glacier"),
        pytest.param("DEEP_ARCHIVE", _helper_no_restore, False, id="deep-archive"),
        pytest.param("GLACIER", _helper_restore, True, id="glacier-restored"),
        pytest.param("DEEP_ARCHIVE", _helper_restore, True, id="deep-archive-restored"),
        pytest.param("GLACIER_IR", _helper_no_restore, True, id="glacier-instant-retrieval"),
        pytest.param("INTELLIGENT_TIERING", _helper_no_restore, True, id="intelligent-tiering"),
    ],
)
async def test_bulk_readable_by_head_and_by_listing_agrees_with_whether_moto_serves_a_get(
    s3_remote: remote_mod.S3Remote,
    aioboto3_s3_client: S3Client,
    storage_class: StorageClassType,
    arrange: Callable[[S3Client, str, str], Awaitable[None]],
    served: bool,
) -> None:
    """moto refuses a GET of an object archived in GLACIER or DEEP_ARCHIVE until a restore of it
    completes (403 ``InvalidObjectState``), as S3 does, and serves an INTELLIGENT_TIERING object
    (moto has no archive tier). ``bulk_readable``'s answer from the object's HEAD, and from a
    listing of a batch that asks for it with 49 objects S3 lacks, is True exactly where a GET of
    it (``read_batch``) brings its bytes, and ``bulk_exists`` says S3 holds it either way."""
    content = b"archived bytes"
    cache_hash = _helper_hash(content)
    key = keys.hash_to_key(s3_remote.prefix, cache_hash)
    await aioboto3_s3_client.put_object(
        Bucket=s3_remote.bucket, Key=key, Body=content, StorageClass=storage_class
    )
    await arrange(aioboto3_s3_client, s3_remote.bucket, key)
    lacked = [f"{cache_hash[:2]}{i:014x}" for i in range(batch.BULK_EXISTS_LIST_THRESHOLD - 1)]

    by_head = await s3_remote.bulk_readable([cache_hash])
    by_listing = await s3_remote.bulk_readable([cache_hash, *lacked])
    results, read = await s3_remote.read_batch({cache_hash: _Whole()})
    held = await s3_remote.bulk_exists([cache_hash])

    assert (by_head[cache_hash] is True, by_listing[cache_hash] is True, cache_hash in read) == (
        served,
        served,
        served,
    ), (by_head, results)
    assert by_listing == {**dict.fromkeys(lacked, False), cache_hash: by_head[cache_hash]}
    assert held == {cache_hash: True}


async def test_list_hashes(s3_remote: remote_mod.S3Remote, aioboto3_s3_client: S3Client) -> None:
    """list_hashes returns all cache hashes from S3."""
    hashes = {"abc123def4567890", "def456abc1234567", "123456789abcdef0"}
    for cache_hash in hashes:
        await aioboto3_s3_client.put_object(
            Bucket=s3_remote.bucket,
            Key=keys.hash_to_key(s3_remote.prefix, cache_hash),
            Body=b"content",
        )

    result = await s3_remote.list_hashes()

    assert result == hashes


async def test_iter_hashes(s3_remote: remote_mod.S3Remote, aioboto3_s3_client: S3Client) -> None:
    """iter_hashes yields hashes without collecting into memory."""
    expected = {"abc123def4567890", "def456abc1234567"}

    for cache_hash in expected:
        await aioboto3_s3_client.put_object(
            Bucket=s3_remote.bucket,
            Key=keys.hash_to_key(s3_remote.prefix, cache_hash),
            Body=b"content",
        )

    hashes = [h async for h in s3_remote.iter_hashes()]

    assert set(hashes) == expected


async def test_iter_hashes_skips_invalid_keys(
    s3_remote: remote_mod.S3Remote, mocker: MockerFixture
) -> None:
    """iter_hashes skips keys that don't produce valid 16-char lowercase hex hashes."""

    class _PageIterator:
        _pages: list[dict[str, object]]
        _idx: int

        def __init__(self, pages: list[dict[str, object]]) -> None:
            self._pages = pages
            self._idx = 0

        def __aiter__(self) -> _PageIterator:
            return self

        async def __anext__(self) -> dict[str, object]:
            if self._idx >= len(self._pages):
                raise StopAsyncIteration
            page = self._pages[self._idx]
            self._idx += 1
            return page

    keys = [
        f"{s3_remote.prefix}files/ab/cdef1234567890",  # Valid: 16 lowercase hex
        f"{s3_remote.prefix}files/AB/CDEF1234567890",  # Invalid: uppercase
        f"{s3_remote.prefix}files/ab/c",  # Invalid: too short
        f"{s3_remote.prefix}files/ab/cdef12345678901234",  # Invalid: too long
        f"{s3_remote.prefix}files/stages/my_stage.lock",  # Invalid: not a cache file
    ]

    pages: list[dict[str, object]] = [{"Contents": [{"Key": key} for key in keys]}]

    mock_paginator = mocker.MagicMock()
    mock_paginator.paginate = mocker.MagicMock(return_value=_PageIterator(pages))

    mock_client = mocker.AsyncMock()
    mock_client.get_paginator = mocker.Mock(return_value=mock_paginator)
    _helper_patch_s3_client(mocker, s3_remote, mock_client)

    hashes = [h async for h in s3_remote.iter_hashes()]

    assert hashes == ["abcdef1234567890"]


async def test_upload_batch(
    s3_remote: remote_mod.S3Remote,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
) -> None:
    """upload_batch uploads multiple files in parallel."""
    files = list[tuple[pathlib.Path, str]]()
    contents: dict[str, bytes] = {}
    for i in range(3):
        cache_hash = f"a{i}b2c3d4e5f6789a"
        f = tmp_path / f"file{i}.txt"
        data = f"content {i}".encode()
        f.write_bytes(data)
        files.append((f, cache_hash))
        contents[cache_hash] = data

    mock_client = mocker.AsyncMock()
    mock_client.put_object = mocker.AsyncMock(return_value={})
    _helper_patch_s3_client(mocker, s3_remote, mock_client)

    results = await s3_remote.upload_batch(files, concurrency=1)

    assert len(results) == 3
    assert all(r["success"] for r in results)

    assert mock_client.put_object.call_count == 3
    called_keys = {call.kwargs["Key"] for call in mock_client.put_object.call_args_list}
    called_buckets = {call.kwargs["Bucket"] for call in mock_client.put_object.call_args_list}
    called_bodies = {call.kwargs["Body"] for call in mock_client.put_object.call_args_list}

    expected_keys = {keys.hash_to_key(s3_remote.prefix, cache_hash) for cache_hash in contents}

    assert called_buckets == {s3_remote.bucket}
    assert called_keys == expected_keys
    assert called_bodies == set(contents.values())


async def test_upload_batch_with_callback(
    s3_remote: remote_mod.S3Remote, tmp_path: pathlib.Path, mocker: MockerFixture
) -> None:
    """upload_batch calls callback for each completed upload."""
    files = list[tuple[pathlib.Path, str]]()
    for i in range(3):
        f = tmp_path / f"file{i}.txt"
        f.write_text(f"content {i}")
        files.append((f, f"a{i}b2c3d4e5f6789a"))

    callback_values = list[int]()

    def callback(completed: int, total: int, filename: str) -> None:
        callback_values.append(completed)

    mock_client = mocker.AsyncMock()
    mock_client.put_object = mocker.AsyncMock(return_value={})
    _helper_patch_s3_client(mocker, s3_remote, mock_client)

    await s3_remote.upload_batch(files, concurrency=1, callback=callback)

    assert len(callback_values) == 3
    assert set(callback_values) == {1, 2, 3}


async def test_upload_batch_empty() -> None:
    """upload_batch with empty list returns empty results."""
    r = remote_mod.S3Remote("s3://bucket/prefix")
    results = await r.upload_batch([])

    assert results == []


async def test_download_batch(
    s3_remote: remote_mod.S3Remote,
    tmp_path: pathlib.Path,
    aioboto3_s3_client: S3Client,
) -> None:
    """download_batch downloads multiple files in parallel."""
    items = [(_helper_hash(f"content {i}".encode()), tmp_path / f"dest{i}.txt") for i in range(3)]

    for i, (cache_hash, _) in enumerate(items):
        await aioboto3_s3_client.put_object(
            Bucket=s3_remote.bucket,
            Key=keys.hash_to_key(s3_remote.prefix, cache_hash),
            Body=f"content {i}".encode(),
        )

    results = await s3_remote.download_batch(items, concurrency=10)

    assert len(results) == 3
    assert all(r["success"] for r in results)
    for i, (_, path) in enumerate(items):
        assert path.exists()
        assert path.read_bytes() == f"content {i}".encode()


async def test_download_batch_empty() -> None:
    """download_batch with empty list returns empty results."""
    r = remote_mod.S3Remote("s3://bucket/prefix")
    results = await r.download_batch([])

    assert results == []


async def test_read_batch_reads_into_memory_and_fails_as_download_batch(
    s3_remote: remote_mod.S3Remote,
    tmp_path: pathlib.Path,
    aioboto3_s3_client: S3Client,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """read_batch gives each object's bytes to its reading in memory, checked against its hash,
    where no temporary directory can be made (``tempfile``'s directory is a file): a corrupt or
    missing object fails with the result download_batch gives it, and the others still arrive."""
    good, corrupt, missing = _helper_hash(b"good"), _helper_hash(b"expected"), "0123456789abcdef"
    for cache_hash, body in ((good, b"good"), (corrupt, b"corrupt")):
        await aioboto3_s3_client.put_object(
            Bucket=s3_remote.bucket, Key=keys.hash_to_key(s3_remote.prefix, cache_hash), Body=body
        )
    hashes = [good, corrupt, missing]
    downloaded = await s3_remote.download_batch(
        [(h, cache.get_cache_path(tmp_path / "files", h)) for h in hashes], readonly=True
    )
    not_a_directory = tmp_path / "unusable-tmpdir"
    not_a_directory.write_text("")
    monkeypatch.setattr(tempfile, "tempdir", str(not_a_directory))

    results, read = await s3_remote.read_batch({h: _Whole() for h in hashes}, concurrency=2)

    assert results == downloaded
    assert [result["success"] for result in results] == [True, False, False]
    assert read == {good: b"good"}


async def test_read_batch_and_object_sizes_of_no_objects_send_nothing() -> None:
    """read_batch and object_sizes of no hashes return nothing without opening a client."""
    r = remote_mod.S3Remote("s3://bucket/prefix")

    assert await r.read_batch({}) == ([], {})
    assert await r.object_sizes([]) == ([], {})


async def test_object_sizes_names_each_size_and_none_for_an_object_s3_lacks(
    s3_remote: remote_mod.S3Remote, aioboto3_s3_client: S3Client
) -> None:
    """object_sizes gives each object's size from its HEAD, and None for one S3 lacks."""
    present, missing = _helper_hash(b"twelve bytes"), "0123456789abcdef"
    await aioboto3_s3_client.put_object(
        Bucket=s3_remote.bucket,
        Key=keys.hash_to_key(s3_remote.prefix, present),
        Body=b"twelve bytes",
    )

    assert await s3_remote.object_sizes([present, missing]) == (
        [{"hash": present, "success": True}, {"hash": missing, "success": True}],
        {present: 12, missing: None},
    )


async def test_object_sizes_that_cannot_connect_is_unreachable(
    s3_remote: remote_mod.S3Remote, mocker: MockerFixture
) -> None:
    """A size read that cannot connect to S3 gives the object a failed result that says no
    connection could be made, as a failed download's does, so a caller knows the remote, not one
    object, is unusable."""
    mock_client = mocker.AsyncMock()
    mock_client.head_object = mocker.AsyncMock(
        side_effect=botocore_exc.EndpointConnectionError(endpoint_url="http://127.0.0.1:9/b/files")
    )
    _helper_patch_s3_client(mocker, s3_remote, mock_client)

    results, sizes = await s3_remote.object_sizes(["abc123def4567890"])

    (result,) = results
    assert (result["hash"], result["success"], "connection_failed" in result, sizes) == (
        "abc123def4567890",
        False,
        True,
        {},
    ), result
    assert "error" in result, result
    assert "Cannot reach S3" in result["error"], result


async def _helper_exists(remote: remote_mod.S3Remote, hashes: list[str]) -> object:
    """``exists`` of the first of ``hashes``."""
    return await remote.exists(hashes[0])


async def _helper_bulk_exists(remote: remote_mod.S3Remote, hashes: list[str]) -> object:
    return await remote.bulk_exists(hashes)


async def _helper_bulk_readable(remote: remote_mod.S3Remote, hashes: list[str]) -> object:
    return await remote.bulk_readable(hashes)


@pytest.mark.parametrize(
    ("ask", "asked", "message"),
    [
        pytest.param(_helper_exists, 1, "Cannot reach S3: {cause}", id="exists"),
        pytest.param(
            _helper_bulk_exists,
            1,
            "S3 bulk_exists failed: Cannot reach S3: {cause}",
            id="bulk-exists-by-head",
        ),
        pytest.param(
            _helper_bulk_readable,
            1,
            "S3 bulk_exists failed: Cannot reach S3: {cause}",
            id="bulk-readable-by-head",
        ),
        pytest.param(
            _helper_bulk_readable,
            batch.BULK_EXISTS_LIST_THRESHOLD,
            "S3 bulk_exists failed: Cannot reach S3: {cause}",
            id="bulk-readable-by-listing",
        ),
    ],
)
async def test_every_head_that_cannot_connect_is_unreachable(
    mocker: MockerFixture,
    ask: Callable[[remote_mod.S3Remote, list[str]], Awaitable[object]],
    asked: int,
    message: str,
) -> None:
    """Every HEAD that cannot connect to S3 raises RemoteUnreachableError, as a size read's
    result and a download say no connection could be made: ``exists``'s, ``bulk_exists``' HEAD
    of an object it asks for, and ``bulk_readable``'s, of an object it asks for and of a listed
    one whose tier no listing shows (Intelligent-Tiering), a HEAD only a prediction sends. So a
    caller that stops asking a remote no connection can be made to stops at a HEAD too."""
    r = remote_mod.S3Remote("s3://bucket/prefix")
    hashes = [f"a{i:015x}" for i in range(asked)]
    error = botocore_exc.EndpointConnectionError(endpoint_url="http://127.0.0.1:9/b/files")
    client = mocker.AsyncMock()
    client.head_object = mocker.AsyncMock(side_effect=error)
    paginator = mocker.MagicMock()
    paginator.paginate = mocker.MagicMock(
        side_effect=functools.partial(
            _helper_listing,
            [{"Key": keys.hash_to_key(r.prefix, hashes[0]), "StorageClass": "INTELLIGENT_TIERING"}]
            + [
                {"Key": keys.hash_to_key(r.prefix, h), "StorageClass": "STANDARD"}
                for h in hashes[1:]
            ],
        )
    )
    client.get_paginator = mocker.Mock(return_value=paginator)
    _helper_patch_s3_client(mocker, r, client)

    with pytest.raises(exceptions.RemoteUnreachableError) as raised:
        await ask(r, hashes)

    assert str(raised.value) == message.format(cause=error)
    head_keys = [call.kwargs["Key"] for call in client.head_object.await_args_list]
    assert head_keys == [keys.hash_to_key(r.prefix, hashes[0])]


async def test_a_listed_heads_read_timeout_is_that_objects_alone(mocker: MockerFixture) -> None:
    """``bulk_readable`` by listing HEADs the one listed object whose tier no listing shows; S3
    times out reading that HEAD's answer, a botocore failure that is no failure to connect. That
    object alone cannot be read now, with the failure as why, and every other listed object
    stays readable: the remote is not taken as unreachable, and the batch does not fail."""
    r = remote_mod.S3Remote("s3://bucket/prefix")
    hashes = [f"a{i:015x}" for i in range(batch.BULK_EXISTS_LIST_THRESHOLD)]
    error = botocore_exc.ReadTimeoutError(endpoint_url="http://127.0.0.1:9/b/files")
    client = mocker.AsyncMock()
    client.head_object = mocker.AsyncMock(side_effect=error)
    paginator = mocker.MagicMock()
    paginator.paginate = mocker.MagicMock(
        side_effect=functools.partial(
            _helper_listing,
            [{"Key": keys.hash_to_key(r.prefix, hashes[0]), "StorageClass": "INTELLIGENT_TIERING"}]
            + [
                {"Key": keys.hash_to_key(r.prefix, h), "StorageClass": "STANDARD"}
                for h in hashes[1:]
            ],
        )
    )
    client.get_paginator = mocker.Mock(return_value=paginator)
    _helper_patch_s3_client(mocker, r, client)

    held = await r.bulk_readable(hashes)

    assert held[hashes[0]] == batch.Unreadable(f"S3 HEAD error for {hashes[0]}: {error}")
    assert {h: held[h] for h in hashes[1:]} == dict.fromkeys(hashes[1:], True)


class _FailingListing:
    """S3's listing (``list_objects_v2``'s pages) whose page request raises ``error``."""

    def __init__(self, error: Exception) -> None:
        self._error: Exception = error

    def __aiter__(self) -> _FailingListing:
        return self

    async def __anext__(self) -> dict[str, object]:
        raise self._error


async def _helper_list_hashes(remote: remote_mod.S3Remote, hashes: list[str]) -> object:
    """Every cache hash ``remote`` lists (``list_hashes``), whatever ``hashes`` holds."""
    del hashes
    return await remote.list_hashes()


def _helper_remote_listing_failing(
    mocker: MockerFixture, error: Exception
) -> tuple[remote_mod.S3Remote, Any]:
    """An S3 remote whose every listing request raises ``error``, and its client."""
    r = remote_mod.S3Remote("s3://bucket/prefix")
    client = mocker.AsyncMock()
    paginator = mocker.MagicMock()
    paginator.paginate = mocker.MagicMock(return_value=_FailingListing(error))
    client.get_paginator = mocker.Mock(return_value=paginator)
    _helper_patch_s3_client(mocker, r, client)
    return r, client


@pytest.mark.parametrize(
    ("ask", "message"),
    [
        pytest.param(
            _helper_bulk_exists,
            "S3 bulk_exists LIST failed: Cannot reach S3: {cause}",
            id="bulk-exists-by-listing",
        ),
        pytest.param(
            _helper_bulk_readable,
            "S3 bulk_exists LIST failed: Cannot reach S3: {cause}",
            id="bulk-readable-by-listing",
        ),
        pytest.param(_helper_list_hashes, "Cannot reach S3: {cause}", id="list-hashes"),
    ],
)
async def test_a_listing_that_cannot_connect_is_unreachable(
    mocker: MockerFixture,
    ask: Callable[[remote_mod.S3Remote, list[str]], Awaitable[object]],
    message: str,
) -> None:
    """A listing that cannot connect to S3 raises RemoteUnreachableError, as a HEAD that cannot
    does: ``bulk_exists``' and ``bulk_readable``'s, which list a batch of
    ``BULK_EXISTS_LIST_THRESHOLD`` objects where they HEAD each of a smaller one, and
    ``list_hashes``'. So the run and every prediction take the remote as unreachable whichever
    strategy asked, and no HEAD follows."""
    error = botocore_exc.EndpointConnectionError(endpoint_url="http://127.0.0.1:9/b/files")
    r, client = _helper_remote_listing_failing(mocker, error)

    with pytest.raises(exceptions.RemoteUnreachableError) as raised:
        await ask(r, [f"a{i:015x}" for i in range(batch.BULK_EXISTS_LIST_THRESHOLD)])

    assert str(raised.value) == message.format(cause=error)
    assert client.head_object.await_args_list == []


@pytest.mark.parametrize(
    ("ask", "message"),
    [
        pytest.param(
            _helper_bulk_exists,
            "S3 bulk_exists LIST failed: S3 LIST error: {cause}",
            id="bulk-exists-by-listing",
        ),
        pytest.param(
            _helper_bulk_readable,
            "S3 bulk_exists LIST failed: S3 LIST error: {cause}",
            id="bulk-readable-by-listing",
        ),
        pytest.param(_helper_list_hashes, "S3 error: {cause}", id="list-hashes"),
    ],
)
async def test_a_listings_read_timeout_is_that_requests_error(
    mocker: MockerFixture,
    ask: Callable[[remote_mod.S3Remote, list[str]], Awaitable[object]],
    message: str,
) -> None:
    """S3 times out reading a listing's answer, a botocore failure that is no failure to
    connect: the listing raises that request's error, worded as a HEAD's, and the remote is not
    taken as unreachable."""
    error = botocore_exc.ReadTimeoutError(endpoint_url="http://127.0.0.1:9/b/files")
    r, _ = _helper_remote_listing_failing(mocker, error)

    with pytest.raises(exceptions.RemoteConnectionError) as raised:
        await ask(r, [f"a{i:015x}" for i in range(batch.BULK_EXISTS_LIST_THRESHOLD)])

    assert (type(raised.value), str(raised.value)) == (
        exceptions.RemoteConnectionError,
        message.format(cause=error),
    )


async def _helper_head_refusing(refused: str, **request: str) -> dict[str, int]:
    """S3's answer to a HEAD (``head_object``) of a twelve-byte object: a refusal (403) for the
    key ``refused``."""
    if request["Key"] == refused:
        raise botocore_exc.ClientError(
            {"Error": {"Code": "403", "Message": "Forbidden"}}, "HeadObject"
        )
    return {"ContentLength": 12}


async def test_object_sizes_gives_a_refused_objects_failed_result_beside_the_others_size(
    mocker: MockerFixture,
) -> None:
    """S3 refuses one object's HEAD (403) and answers the other's in the same batch: object_sizes
    gives the answered object its size, and the refused one a failed result, as a failed
    download's, which names it and finds no unreachable remote."""
    r = remote_mod.S3Remote("s3://bucket/prefix")
    refused, answered = "0123456789abcdef", _helper_hash(b"twelve bytes")
    client = mocker.AsyncMock()
    client.head_object = mocker.AsyncMock(
        side_effect=functools.partial(_helper_head_refusing, keys.hash_to_key(r.prefix, refused))
    )
    _helper_patch_s3_client(mocker, r, client)

    results, sizes = await r.object_sizes([refused, answered], concurrency=1)

    failed, succeeded = results
    assert sizes == {answered: 12}
    assert succeeded == {"hash": answered, "success": True}
    assert (failed["hash"], failed["success"], "connection_failed" in failed) == (
        refused,
        False,
        False,
    ), failed
    assert "error" in failed, failed
    assert f"S3 HEAD error for {refused}" in failed["error"], failed


# -----------------------------------------------------------------------------
# Multipart Upload Tests (Large Files)
# -----------------------------------------------------------------------------


async def test_upload_file_large_uses_multipart(
    s3_remote: remote_mod.S3Remote,
    tmp_path: pathlib.Path,
    aioboto3_s3_client: S3Client,
) -> None:
    """upload_file uses multipart upload for large files."""
    # moto enforces S3's real 5 MiB minimum multipart part size, so we cannot
    # monkeypatch STREAM_CHUNK_SIZE to a small value — the payload must exceed
    # the real STREAM_CHUNK_SIZE to trigger the multipart code path.
    test_file = tmp_path / "large_file.bin"
    large_payload = b"x" * (remote_mod.STREAM_CHUNK_SIZE + 1)
    test_file.write_bytes(large_payload)

    cache_hash = "abc123def4567890"

    await s3_remote.upload_file(test_file, cache_hash)

    response = await aioboto3_s3_client.get_object(
        Bucket=s3_remote.bucket,
        Key=keys.hash_to_key(s3_remote.prefix, cache_hash),
    )
    assert await response["Body"].read() == large_payload


async def test_upload_file_small_uses_put_object(
    s3_remote: remote_mod.S3Remote,
    tmp_path: pathlib.Path,
    aioboto3_s3_client: S3Client,
) -> None:
    """upload_file uses simple put_object for small files."""
    test_file = tmp_path / "small_file.txt"
    test_file.write_text("small content")
    cache_hash = "abc123def4567890"

    await s3_remote.upload_file(test_file, cache_hash)

    response = await aioboto3_s3_client.get_object(
        Bucket=s3_remote.bucket,
        Key=keys.hash_to_key(s3_remote.prefix, cache_hash),
    )
    assert await response["Body"].read() == b"small content"


@pytest.mark.parametrize(
    "size",
    [
        pytest.param(13, id="put-object"),
        pytest.param(remote_mod.STREAM_CHUNK_SIZE + 1, id="multipart"),
    ],
)
async def test_upload_batch_sends_bytes_held_in_memory(
    s3_remote: remote_mod.S3Remote, aioboto3_s3_client: S3Client, size: int
) -> None:
    """An object ``upload_batch`` is given as its bytes, not a file's path, goes up from memory,
    as a file of that size does: one ``put_object`` up to ``STREAM_CHUNK_SIZE``, a multipart
    upload above it. The bucket then holds exactly those bytes at the object's key."""
    payload = os.urandom(size)
    cache_hash = "abc123def4567890"

    results = await s3_remote.upload_batch([(payload, cache_hash)])

    response = await aioboto3_s3_client.get_object(
        Bucket=s3_remote.bucket,
        Key=keys.hash_to_key(s3_remote.prefix, cache_hash),
    )
    assert results == [{"hash": cache_hash, "success": True}]
    assert await response["Body"].read() == payload


async def test_upload_file_multipart_aborts_on_error(
    s3_remote: remote_mod.S3Remote, tmp_path: pathlib.Path, mocker: MockerFixture
) -> None:
    """upload_file aborts multipart upload on error."""
    # Monkeypatch chunk size to 100 bytes to avoid writing large files
    mocker.patch.object(remote_mod, "STREAM_CHUNK_SIZE", 100)

    mock_client = mocker.AsyncMock()
    mock_client.create_multipart_upload = mocker.AsyncMock(
        return_value={"UploadId": "test-upload-id"}
    )
    mock_client.upload_part = mocker.AsyncMock(side_effect=Exception("Upload failed"))
    mock_client.abort_multipart_upload = mocker.AsyncMock()
    _helper_patch_s3_client(mocker, s3_remote, mock_client)

    test_file = tmp_path / "large_file.bin"
    test_file.write_bytes(b"x" * 150)  # Above 100 byte threshold

    with pytest.raises(Exception, match="Upload failed"):
        await s3_remote.upload_file(test_file, "abc123def4567890")

    mock_client.abort_multipart_upload.assert_called_once()


async def test_upload_file_warns_in_words_when_the_abort_fails(
    s3_remote: remote_mod.S3Remote,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A multipart abort that fails on a dropped connection warns with the OS's message, not
    Python's `[Errno 104] ...`; the upload's own error still raises."""
    mocker.patch.object(remote_mod, "STREAM_CHUNK_SIZE", 100)
    mock_client = mocker.AsyncMock()
    mock_client.create_multipart_upload = mocker.AsyncMock(
        return_value={"UploadId": "test-upload-id"}
    )
    mock_client.upload_part = mocker.AsyncMock(side_effect=Exception("Upload failed"))
    mock_client.abort_multipart_upload = mocker.AsyncMock(
        side_effect=ConnectionResetError(errno.ECONNRESET, os.strerror(errno.ECONNRESET))
    )
    _helper_patch_s3_client(mocker, s3_remote, mock_client)
    test_file = tmp_path / "large_file.bin"
    test_file.write_bytes(b"x" * 150)

    with pytest.raises(Exception, match="Upload failed"):
        await s3_remote.upload_file(test_file, "abc123def4567890")

    assert [r.getMessage() for r in caplog.records if r.name == "pivot.remote.storage"] == [
        f"Failed to abort multipart upload test-upload-id: {os.strerror(errno.ECONNRESET)}"
    ]


# -----------------------------------------------------------------------------
# Atomic Download Tests
# -----------------------------------------------------------------------------


async def test_download_file_cleans_up_on_error(
    s3_remote: remote_mod.S3Remote, tmp_path: pathlib.Path
) -> None:
    """download_file cleans up temp file on error.

    Note: _download_verified catches the S3 NoSuchKey error and wraps it as
    RemoteError before download_file's handler can run.
    """
    dest_file = tmp_path / "dest.txt"

    with pytest.raises(exceptions.RemoteError, match="Remote cache file not found"):
        await s3_remote.download_file("abc123def4567890", dest_file)

    # Verify no temp files left behind
    temp_files = [f for f in os.listdir(tmp_path) if f.startswith(".pivot_download_")]
    assert len(temp_files) == 0, f"Temp files not cleaned up: {temp_files}"


async def test_download_file_mid_stream_error(
    s3_remote: remote_mod.S3Remote,
    tmp_path: pathlib.Path,
    aioboto3_s3_client: S3Client,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """download_file cleans up when stream.read() raises mid-transfer."""
    cache_hash = "abc123def4567890"
    await aioboto3_s3_client.put_object(
        Bucket=s3_remote.bucket,
        Key=keys.hash_to_key(s3_remote.prefix, cache_hash),
        Body=b"x" * 1024,
    )

    call_count = 0
    real_stream_download = remote_mod._stream_download_to_fd

    async def _inject_read_failure(response: Any, fd: int) -> None:
        """Wrap stream.read to fail on second call, then delegate to real impl."""
        nonlocal call_count
        body = response["Body"]
        original_read = body.read

        async def _failing_read(amt: int) -> bytes:
            nonlocal call_count
            call_count += 1
            if call_count > 1:
                raise ConnectionError("network interrupted")
            return await original_read(amt)

        body.read = _failing_read
        await real_stream_download(response, fd)

    monkeypatch.setattr(remote_mod, "_stream_download_to_fd", _inject_read_failure)

    dest_file = tmp_path / "dest.txt"
    with pytest.raises(ConnectionError, match="network interrupted"):
        await s3_remote.download_file(cache_hash, dest_file)

    temp_files = [f for f in os.listdir(tmp_path) if f.startswith(".pivot_download_")]
    assert len(temp_files) == 0, f"Temp files not cleaned up: {temp_files}"
    assert not dest_file.exists(), "Dest file should not exist after mid-stream error"


async def test_download_file_stream_read_timeout(
    s3_remote: remote_mod.S3Remote,
    tmp_path: pathlib.Path,
    aioboto3_s3_client: S3Client,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """download_file cleans up when stream.read() times out."""
    cache_hash = "abc123def4567890"
    await aioboto3_s3_client.put_object(
        Bucket=s3_remote.bucket,
        Key=keys.hash_to_key(s3_remote.prefix, cache_hash),
        Body=b"x" * 1024,
    )

    # Use a short timeout so the test doesn't wait 60s
    monkeypatch.setattr(remote_mod, "STREAM_READ_TIMEOUT", 0.1)

    real_stream_download = remote_mod._stream_download_to_fd
    hang_event = asyncio.Event()

    async def _inject_hanging_read(response: Any, fd: int) -> None:
        body = response["Body"]
        original_read = body.read
        call_count = 0

        async def _hanging_read(amt: int) -> bytes:
            nonlocal call_count
            call_count += 1
            if call_count > 1:
                await hang_event.wait()  # Hangs forever (until timeout)
            return await original_read(amt)

        body.read = _hanging_read
        await real_stream_download(response, fd)

    monkeypatch.setattr(remote_mod, "_stream_download_to_fd", _inject_hanging_read)

    dest_file = tmp_path / "dest.txt"
    with pytest.raises(asyncio.TimeoutError):
        await s3_remote.download_file(cache_hash, dest_file)

    temp_files = [f for f in os.listdir(tmp_path) if f.startswith(".pivot_download_")]
    assert len(temp_files) == 0, f"Temp files not cleaned up: {temp_files}"
    assert not dest_file.exists(), "Dest file should not exist after timeout"


async def test_download_batch_with_callback(
    s3_remote: remote_mod.S3Remote,
    tmp_path: pathlib.Path,
    aioboto3_s3_client: S3Client,
) -> None:
    """download_batch calls callback for each completed download."""
    items = [(_helper_hash(f"content {i}".encode()), tmp_path / f"dest{i}.txt") for i in range(3)]

    for i, (cache_hash, _) in enumerate(items):
        await aioboto3_s3_client.put_object(
            Bucket=s3_remote.bucket,
            Key=keys.hash_to_key(s3_remote.prefix, cache_hash),
            Body=f"content {i}".encode(),
        )

    callback_values = list[int]()

    def callback(completed: int, total: int, filename: str) -> None:
        callback_values.append(completed)

    await s3_remote.download_batch(items, concurrency=10, callback=callback)

    assert len(callback_values) == 3
    assert set(callback_values) == {1, 2, 3}


async def test_download_file_default_permissions(
    s3_remote: remote_mod.S3Remote,
    tmp_path: pathlib.Path,
    aioboto3_s3_client: S3Client,
) -> None:
    """download_file without readonly flag creates file with default permissions."""
    cache_hash = _helper_hash(b"writable content")
    await aioboto3_s3_client.put_object(
        Bucket=s3_remote.bucket,
        Key=keys.hash_to_key(s3_remote.prefix, cache_hash),
        Body=b"writable content",
    )

    dest_file = tmp_path / "writable.txt"

    await s3_remote.download_file(cache_hash, dest_file, readonly=False)

    assert dest_file.read_bytes() == b"writable content"
    # Verify file is writable (not 0o444)
    mode = dest_file.stat().st_mode & 0o777
    assert mode != 0o444, f"Expected writable permissions, got {oct(mode)}"
    # Default umask typically results in 0o644 or similar
    assert mode & 0o200, f"Expected owner write permission, got {oct(mode)}"


async def test_download_batch_readonly(
    s3_remote: remote_mod.S3Remote,
    tmp_path: pathlib.Path,
    aioboto3_s3_client: S3Client,
) -> None:
    """download_batch with readonly=True sets 0o444 permissions on all files."""
    items = [(_helper_hash(f"content {i}".encode()), tmp_path / f"cached{i}.txt") for i in range(3)]

    for i, (cache_hash, _) in enumerate(items):
        await aioboto3_s3_client.put_object(
            Bucket=s3_remote.bucket,
            Key=keys.hash_to_key(s3_remote.prefix, cache_hash),
            Body=f"content {i}".encode(),
        )

    results = await s3_remote.download_batch(items, concurrency=10, readonly=True)

    assert len(results) == 3
    assert all(r["success"] for r in results)

    # Verify all files have read-only permissions
    for _, path in items:
        assert path.exists()
        mode = path.stat().st_mode & 0o777
        assert mode == 0o444, f"Expected 0o444 for {path}, got {oct(mode)}"


async def test_download_batch_keeps_existing_destination(
    s3_remote: remote_mod.S3Remote,
    tmp_path: pathlib.Path,
    aioboto3_s3_client: S3Client,
) -> None:
    """download_batch never replaces a destination that already exists.

    Destinations are content-addressed cache entries. Replacing one while another process
    hardlinks it from the cache makes that link fail with ENOENT (#461).
    """
    content = b"content"
    cache_hash = _helper_hash(content)
    await aioboto3_s3_client.put_object(
        Bucket=s3_remote.bucket,
        Key=keys.hash_to_key(s3_remote.prefix, cache_hash),
        Body=content,
    )
    dest = tmp_path / "entry"
    dest.write_bytes(content)
    inode = dest.stat().st_ino

    results = await s3_remote.download_batch([(cache_hash, dest)], readonly=True)

    assert [r["success"] for r in results] == [True]
    assert dest.stat().st_ino == inode, "the existing cache entry must not be replaced"
    left = [p.name for p in tmp_path.iterdir() if p.name != cache._PREFIX_LOCK]
    assert left == ["entry"], "no download temp file left"


@pytest.mark.parametrize("link_errno", [errno.EPERM, errno.ENOTSUP])
@pytest.mark.parametrize("exists", [False, True])
async def test_download_batch_without_hard_links(
    s3_remote: remote_mod.S3Remote,
    tmp_path: pathlib.Path,
    aioboto3_s3_client: S3Client,
    monkeypatch: pytest.MonkeyPatch,
    link_errno: int,
    exists: bool,
) -> None:
    """On a filesystem that refuses link() (vfat, many SMB and FUSE mounts), download still
    promotes the verified file, and still keeps an existing entry."""
    content = b"content"
    cache_hash = _helper_hash(content)
    await aioboto3_s3_client.put_object(
        Bucket=s3_remote.bucket,
        Key=keys.hash_to_key(s3_remote.prefix, cache_hash),
        Body=content,
    )
    dest = tmp_path / "entry"
    inode = None
    if exists:
        dest.write_bytes(content)
        inode = dest.stat().st_ino

    def _refuse_link(src: object, dst: object) -> None:
        raise OSError(link_errno, os.strerror(link_errno))

    monkeypatch.setattr(os, "link", _refuse_link)

    results = await s3_remote.download_batch([(cache_hash, dest)], readonly=True)

    assert [r["success"] for r in results] == [True], results
    assert dest.read_bytes() == content
    if inode is not None:
        assert dest.stat().st_ino == inode, "the existing cache entry must not be replaced"
    left = [p.name for p in tmp_path.iterdir() if p.name != cache._PREFIX_LOCK]
    assert left == ["entry"], "no download temp file left"


# -----------------------------------------------------------------------------
# Metrics / Finally Tests
# -----------------------------------------------------------------------------


async def test_bulk_exists_calls_metrics_end_on_error(
    s3_remote: remote_mod.S3Remote, mocker: MockerFixture
) -> None:
    """bulk_exists calls metrics.end even when an error occurs."""
    from pivot import metrics

    error = botocore_exc.ClientError(
        {"Error": {"Code": "403", "Message": "Forbidden"}}, "HeadObject"
    )
    mock_client = mocker.AsyncMock()
    mock_client.head_object = mocker.AsyncMock(side_effect=error)
    _helper_patch_s3_client(mocker, s3_remote, mock_client)

    spy_end = mocker.spy(metrics, "end")

    with pytest.raises(exceptions.RemoteConnectionError):
        await s3_remote.bulk_exists(["a1b2c3d4e5f6789a"])

    spy_end.assert_any_call("storage.bulk_exists", mocker.ANY)


async def test_upload_batch_calls_metrics_end_on_error(
    s3_remote: remote_mod.S3Remote, tmp_path: pathlib.Path, mocker: MockerFixture
) -> None:
    """upload_batch calls metrics.end even when uploads fail."""
    from pivot import metrics

    mock_client = mocker.AsyncMock()
    mock_client.put_object = mocker.AsyncMock(side_effect=Exception("upload boom"))
    _helper_patch_s3_client(mocker, s3_remote, mock_client)

    spy_end = mocker.spy(metrics, "end")

    f = tmp_path / "file.txt"
    f.write_text("content")

    # upload_batch catches per-item errors, so it completes without raising
    await s3_remote.upload_batch([(f, "a1b2c3d4e5f6789a")])

    spy_end.assert_any_call("storage.upload_batch", mocker.ANY)


async def test_download_batch_calls_metrics_end_on_error(
    s3_remote: remote_mod.S3Remote, tmp_path: pathlib.Path, mocker: MockerFixture
) -> None:
    """download_batch calls metrics.end even when downloads fail."""
    from pivot import metrics

    mock_client = mocker.AsyncMock()
    mock_client.get_object = mocker.AsyncMock(side_effect=Exception("download boom"))
    _helper_patch_s3_client(mocker, s3_remote, mock_client)

    spy_end = mocker.spy(metrics, "end")

    await s3_remote.download_batch([("a1b2c3d4e5f6789a", tmp_path / "dest.txt")])

    spy_end.assert_any_call("storage.download_batch", mocker.ANY)


# -----------------------------------------------------------------------------
# Session Reuse Tests
# -----------------------------------------------------------------------------


async def test_s3_remote_reuses_session_across_methods(
    tmp_path: pathlib.Path, mocker: MockerFixture
) -> None:
    """S3Remote reuses the same aioboto3 session across multiple method calls."""
    mock_session_class = mocker.patch("aioboto3.Session", autospec=True)
    mock_session = mocker.MagicMock()
    mock_session_class.return_value = mock_session

    mock_client = mocker.AsyncMock()
    mock_client.head_object = mocker.AsyncMock(return_value={})
    mock_client.put_object = mocker.AsyncMock()
    mock_client_cm = mocker.AsyncMock()
    mock_client_cm.__aenter__.return_value = mock_client
    mock_session.client.return_value = mock_client_cm

    r = remote_mod.S3Remote("s3://bucket/prefix")
    await r.exists("abc123def4567890")

    test_file = tmp_path / "test.txt"
    test_file.write_text("content")
    await r.upload_file(test_file, "abc123def4567890")

    # Session created once in __init__; both methods share it via self._session.client()
    assert mock_session_class.call_count == 1


# -----------------------------------------------------------------------------
# Init Error Tests
# -----------------------------------------------------------------------------


def test_s3_remote_init_raises_on_missing_aioboto3(mocker: MockerFixture) -> None:
    """S3Remote raises RemoteError when aioboto3 is not installed."""
    import builtins

    original_import = builtins.__import__

    def mock_import(name: str, *args: Any, **kwargs: Any) -> types.ModuleType:  # noqa: ANN401 - wraps builtins.__import__ which requires Any for forwarded args
        if name == "aioboto3":
            raise ModuleNotFoundError("No module named 'aioboto3'")
        return original_import(name, *args, **kwargs)

    mocker.patch("builtins.__import__", side_effect=mock_import)

    with pytest.raises(exceptions.RemoteError, match="pip install pivot\\[s3\\]"):
        remote_mod.S3Remote("s3://bucket/prefix")
