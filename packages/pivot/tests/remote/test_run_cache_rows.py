"""Each backend's run-cache row calls: ``put_run_cache_entry`` (create-only),
``get_run_cache_entry`` (the bytes with the version they were read at), ``get_run_cache_body``
(the bytes alone) and ``replace_run_cache_entry`` (a replace only at that version).

Rows E1-E5, E8, E11-E13 and E16 of Table E in BET-1792's plan run on S3 (moto) and on GCS
(fake-gcs-server, which needs Docker: skipped without it, run in CI). B9's backend half runs on
fake-gcs-server alone: moto checks ``If-None-Match`` before it stores, outside any lock, so two
concurrent creates can both succeed there. B11, an S3 answer that names no length, and an S3 row
read or write that times out, run on a mocked S3 client, as ``test_s3_remote.py`` mocks S3's
errors.

A row lives at ``<prefix>ac/<stage name>/<64-hex run key>.json`` and holds the bytes of the local
row (``run_history.serialize_to_bytes``). Each test reads what the backend stored with the
backend's own client, never through the call under test.
"""

from __future__ import annotations

import asyncio
import re
import traceback
from typing import TYPE_CHECKING, NamedTuple

import aiohttp
import pytest
import xxhash
from botocore import exceptions as botocore_exc
from gcloud.aio import storage as gcloud_storage

from pivot import config, exceptions, run_history
from pivot.remote import gcs, protocol, storage, sync
from pivot.storage import state
from tests.remote import test_gcs_remote, test_gcs_stub, test_s3_remote

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Awaitable, Callable

    from pytest_mock import MockerFixture
    from types_aiobotocore_s3 import S3Client

_RUN_KEY = "0123456789abcdef" * 4  # 64 lower-case hex characters
_STAGE = "train"


class _Backend(NamedTuple):
    """A remote under test, and the backend's own client calls to see what it stores."""

    name: str
    remote: storage.S3Remote | gcs.GCSRemote
    read: Callable[[str], Awaitable[bytes | None]]  # an object's bytes, or None when absent
    version: Callable[[str], Awaitable[str]]  # S3's ETag as S3 returns it; GCS's generation
    delete: Callable[[str], Awaitable[None]]
    names: Callable[[str], Awaitable[list[str]]]  # every object name under a prefix, sorted


def _s3_backend(remote: storage.S3Remote, client: S3Client) -> _Backend:
    async def read(key: str) -> bytes | None:
        try:
            response = await client.get_object(Bucket=remote.bucket, Key=key)
        except botocore_exc.ClientError as e:
            if e.response.get("Error", {}).get("Code") == "NoSuchKey":
                return None
            raise
        return await response["Body"].read()

    async def version(key: str) -> str:
        return (await client.head_object(Bucket=remote.bucket, Key=key))["ETag"]

    async def delete(key: str) -> None:
        await client.delete_object(Bucket=remote.bucket, Key=key)

    async def names(prefix: str) -> list[str]:
        response = await client.list_objects_v2(Bucket=remote.bucket, Prefix=prefix)
        return sorted(item["Key"] for item in response.get("Contents", []) if "Key" in item)

    return _Backend("s3", remote, read, version, delete, names)


def _gcs_backend(remote: gcs.GCSRemote, client: gcloud_storage.Storage) -> _Backend:
    async def read(key: str) -> bytes | None:
        try:
            return await client.download(remote.bucket, key)
        except aiohttp.ClientResponseError as e:
            if e.status == 404:
                return None
            raise

    async def version(key: str) -> str:
        return str((await client.download_metadata(remote.bucket, key))["generation"])

    async def delete(key: str) -> None:
        await client.delete(remote.bucket, key)

    async def names(prefix: str) -> list[str]:
        listing = await client.list_objects(remote.bucket, params={"prefix": prefix})
        return sorted(str(item["name"]) for item in listing.get("items", []))

    return _Backend("gcs", remote, read, version, delete, names)


@pytest.fixture(params=["s3", "gcs"])
def backend(request: pytest.FixtureRequest) -> _Backend:
    """S3 on moto, or GCS on fake-gcs-server (skipped without Docker), under ``test-prefix/``."""
    if request.param == "s3":
        return _s3_backend(
            request.getfixturevalue("s3_remote"), request.getfixturevalue("aioboto3_s3_client")
        )
    return _gcs_backend(
        request.getfixturevalue("gcs_remote"), request.getfixturevalue("gcs_client")
    )


def _key(backend: _Backend, stage_name: str = _STAGE, run_key: str = _RUN_KEY) -> str:
    return f"{backend.remote.prefix}ac/{stage_name}/{run_key}.json"


def _row(run_id: str) -> bytes:
    """A row's bytes as pivot files them locally and sends them."""
    return run_history.serialize_to_bytes(
        run_history.RunCacheEntry(
            run_id=run_id,
            output_hashes=[run_history.OutputHashEntry(path=_STAGE, hash="fedcba9876543210")],
        )
    )


# -----------------------------------------------------------------------------
# Create, read, replace
# -----------------------------------------------------------------------------


async def test_a_row_put_creates_and_a_get_reads_it(backend: _Backend) -> None:
    """E1: a put where no row is creates it and returns True; a get returns its bytes with the
    version the backend gives them (S3: the ETag as S3 returns it; GCS: the generation), and a
    read of the bytes alone returns the same bytes."""
    body = _row("first")

    created = await backend.remote.put_run_cache_entry(_STAGE, _RUN_KEY, body)
    row = await backend.remote.get_run_cache_entry(_STAGE, _RUN_KEY)
    alone = await backend.remote.get_run_cache_body(_STAGE, _RUN_KEY)

    assert created is True
    assert await backend.read(_key(backend)) == body
    assert row == protocol.RowVersion(body, await backend.version(_key(backend)))
    assert alone == body


async def test_a_second_row_put_keeps_the_first(backend: _Backend) -> None:
    """E2: a put where a row already is returns False and leaves the first row's bytes."""
    first, second = _row("first"), _row("second")

    created = await backend.remote.put_run_cache_entry(_STAGE, _RUN_KEY, first)
    again = await backend.remote.put_run_cache_entry(_STAGE, _RUN_KEY, second)

    assert (created, again) == (True, False)
    assert await backend.read(_key(backend)) == first


async def test_a_get_of_no_row_is_none(backend: _Backend) -> None:
    """E3: a get, or a read of the bytes alone, where no row is returns None."""
    assert await backend.remote.get_run_cache_entry(_STAGE, _RUN_KEY) is None
    assert await backend.remote.get_run_cache_body(_STAGE, _RUN_KEY) is None


async def test_a_replace_at_the_read_version_writes(backend: _Backend) -> None:
    """E11: a replace at the version a get read writes the new bytes and returns True; the next
    get reads them with a new version."""
    first, second = _row("first"), _row("second")
    await backend.remote.put_run_cache_entry(_STAGE, _RUN_KEY, first)
    read = await backend.remote.get_run_cache_entry(_STAGE, _RUN_KEY)
    assert read is not None

    replaced = await backend.remote.replace_run_cache_entry(_STAGE, _RUN_KEY, second, read.version)
    after = await backend.remote.get_run_cache_entry(_STAGE, _RUN_KEY)

    assert replaced is True
    assert await backend.read(_key(backend)) == second
    assert after == protocol.RowVersion(second, await backend.version(_key(backend)))
    assert after is not None
    assert after.version != read.version


async def test_a_replace_at_a_stale_version_writes_nothing(backend: _Backend) -> None:
    """E12: one pusher reads the row; another replaces it after that read; the first pusher's
    replace at the version it read returns False and leaves the other's bytes."""
    first, theirs, ours = _row("first"), _row("theirs"), _row("ours")
    await backend.remote.put_run_cache_entry(_STAGE, _RUN_KEY, first)
    read = await backend.remote.get_run_cache_entry(_STAGE, _RUN_KEY)
    assert read is not None
    rewritten = await backend.remote.replace_run_cache_entry(_STAGE, _RUN_KEY, theirs, read.version)

    replaced = await backend.remote.replace_run_cache_entry(_STAGE, _RUN_KEY, ours, read.version)

    assert (rewritten, replaced) == (True, False)
    assert await backend.read(_key(backend)) == theirs


async def test_a_replace_of_a_deleted_row_creates_nothing(backend: _Backend) -> None:
    """E13: a replace at the version read, of a row deleted since (S3 answers 404 NoSuchKey,
    GCS 412), returns False and creates nothing."""
    await backend.remote.put_run_cache_entry(_STAGE, _RUN_KEY, _row("first"))
    read = await backend.remote.get_run_cache_entry(_STAGE, _RUN_KEY)
    assert read is not None
    await backend.delete(_key(backend))

    replaced = await backend.remote.replace_run_cache_entry(
        _STAGE, _RUN_KEY, _row("second"), read.version
    )

    assert replaced is False
    assert await backend.read(_key(backend)) is None


async def test_a_row_of_a_stage_named_with_slash_and_at_round_trips(backend: _Backend) -> None:
    """E16: a stage named ``p/a@x@y`` keeps its row at ``ac/p/a@x@y/<run key>.json``, the
    object name unescaped (gcloud-aio-storage quotes it in its URLs); create, get and replace
    all reach that one object."""
    stage = "p/a@x@y"
    key = f"{backend.remote.prefix}ac/p/a@x@y/{_RUN_KEY}.json"
    first, second = _row("first"), _row("second")

    created = await backend.remote.put_run_cache_entry(stage, _RUN_KEY, first)
    read = await backend.remote.get_run_cache_entry(stage, _RUN_KEY)
    first_version = await backend.version(key)
    assert read is not None
    replaced = await backend.remote.replace_run_cache_entry(stage, _RUN_KEY, second, read.version)
    after = await backend.remote.get_run_cache_entry(stage, _RUN_KEY)

    assert (created, replaced) == (True, True)
    assert read == protocol.RowVersion(first, first_version)
    assert after == protocol.RowVersion(second, await backend.version(key))
    assert await backend.names(f"{backend.remote.prefix}ac/") == [key]
    assert await backend.read(key) == second


# -----------------------------------------------------------------------------
# A row is never a cache object
# -----------------------------------------------------------------------------


async def test_rows_are_never_counted_as_cache_objects(
    backend: _Backend, set_project_root: pathlib.Path
) -> None:
    """E8: with one cache object and rows on the remote, among them rows of stages named
    ``files`` and ``p/files``, ``iter_hashes``, ``list_hashes``, ``bulk_exists`` (by HEAD and
    by listing) and a pull with no target see the one object and no row. The pull fetches only
    what the project references that the remote lists, so the project tracks the object and a
    hash of the rows' key form (their run key's first 16 characters): only the object comes."""
    root = set_project_root
    content = b"one cache object"
    object_hash = xxhash.xxh64(content).hexdigest()
    local = root / "object"
    local.write_bytes(content)
    await backend.remote.upload_file(local, object_hash)
    for stage in (_STAGE, "files", "p/files"):
        assert await backend.remote.put_run_cache_entry(stage, _RUN_KEY, _row(stage)) is True
    probes = [object_hash, _RUN_KEY[:16], *(f"{i:016x}" for i in range(60))]
    for name, content_hash in (("object", object_hash), ("row-key", _RUN_KEY[:16])):
        (root / f"{name}.pvt").write_text(f"path: {name}\nhash: '{content_hash}'\nsize: 16\n")
    state_dir = root / ".pivot"
    cache_dir = root / "cache"
    (cache_dir / "files").mkdir(parents=True)

    listed = [hash_ async for hash_ in backend.remote.iter_hashes()]
    by_head = await backend.remote.bulk_exists(probes[:2])
    by_listing = await backend.remote.bulk_exists(probes)
    with state.StateDB(state_dir) as state_db:
        pulled = await sync._pull_async(cache_dir, state_dir, backend.remote, state_db, "origin")

    assert listed == [object_hash]
    assert await backend.remote.list_hashes() == {object_hash}
    assert by_head == {object_hash: True, _RUN_KEY[:16]: False}
    assert by_listing == {probe: probe == object_hash for probe in probes}
    assert pulled == {"transferred": 1, "skipped": 0, "failed": 0, "errors": []}
    assert sync.get_local_cache_hashes(cache_dir) == {object_hash}


# -----------------------------------------------------------------------------
# Refused and unreachable
# -----------------------------------------------------------------------------


def _s3_error(code: str, status: int, operation: str) -> botocore_exc.ClientError:
    """The error botocore raises for S3's answer ``status`` with the error ``code``."""
    return botocore_exc.ClientError(
        {
            "Error": {"Code": code, "Message": code},
            "ResponseMetadata": {
                "RequestId": "request",
                "HostId": "host",
                "HTTPStatusCode": status,
                "HTTPHeaders": {},
                "RetryAttempts": 0,
            },
        },
        operation,
    )


_GCS_CREATE_DENIED = (
    "u@x.dev does not have storage.objects.create access to the Google Cloud Storage object. "
    + "Permission 'storage.objects.create' denied on resource (or it may not exist)."
)
_GCS_GET_DENIED = (
    "u@x.dev does not have storage.objects.get access to the Google Cloud Storage object. "
    + "Permission 'storage.objects.get' denied on resource (or it may not exist)."
)


def _helper_s3_client_failing(
    mocker: MockerFixture, remote: storage.S3Remote, put: Exception, read: Exception
) -> None:
    """Give ``remote`` an S3 client whose writes raise ``put`` and whose reads raise ``read``."""
    client = mocker.AsyncMock()
    client.put_object = mocker.AsyncMock(side_effect=put)
    client.get_object = mocker.AsyncMock(side_effect=read)
    client.head_object = mocker.AsyncMock(side_effect=read)
    test_s3_remote._helper_patch_s3_client(mocker, remote, client)


def _helper_texts(exc: BaseException) -> list[str]:
    """What a user can see of ``exc``: its text, its repr and its whole traceback."""
    return [str(exc), repr(exc), "".join(traceback.format_exception(exc))]


async def test_a_refused_row_call_names_the_permission(
    backend: _Backend, mocker: MockerFixture
) -> None:
    """E4: a 403 on a put, a get or a read of the bytes alone raises a ``RemoteError`` that is not
    ``RemoteUnreachableError`` (the remote answered), naming the action (``write``, ``read``), the
    row's location and the fix (S3: check the AWS credentials, as a refused download says; GCS:
    the permission Google names), and carrying no HTTP client exception, whose repr holds the
    request headers."""
    key = _key(backend)
    if backend.name == "s3":
        assert isinstance(backend.remote, storage.S3Remote)
        put_403 = _s3_error("AccessDenied", 403, "PutObject")
        get_403 = _s3_error("AccessDenied", 403, "GetObject")
        _helper_s3_client_failing(mocker, backend.remote, put_403, get_403)
        fixes = {"write": "Check AWS credentials", "read": "Check AWS credentials"}
    else:
        create_403 = test_gcs_remote._response_error(403, _GCS_CREATE_DENIED)
        get_403 = test_gcs_remote._response_error(403, _GCS_GET_DENIED)
        mocker.patch.object(
            gcloud_storage.Storage, "upload", new=mocker.AsyncMock(side_effect=create_403)
        )
        for read_call in ("download_metadata", "download", "download_stream"):
            mocker.patch.object(
                gcloud_storage.Storage, read_call, new=mocker.AsyncMock(side_effect=get_403)
            )
        fixes = {
            "write": "Permission 'storage.objects.create' denied",
            "read": "Permission 'storage.objects.get' denied",
        }

    with pytest.raises(exceptions.RemoteError) as put_refused:
        await backend.remote.put_run_cache_entry(_STAGE, _RUN_KEY, _row("first"))
    with pytest.raises(exceptions.RemoteError) as get_refused:
        await backend.remote.get_run_cache_entry(_STAGE, _RUN_KEY)
    with pytest.raises(exceptions.RemoteError) as body_refused:
        await backend.remote.get_run_cache_body(_STAGE, _RUN_KEY)

    for action, refused in (
        ("write", put_refused.value),
        ("read", get_refused.value),
        ("read", body_refused.value),
    ):
        message = str(refused)
        assert not isinstance(refused, exceptions.RemoteUnreachableError), message
        assert re.search(rf"\b{action}\b", message), message
        assert f"{backend.remote.bucket}/{key}" in message
        assert fixes[action] in message
        shown = test_gcs_stub._shown(refused)
        assert [e for e in shown if isinstance(e, aiohttp.ClientError)] == []
        assert [t for t in _helper_texts(refused) if "RequestInfo" in t] == []


async def test_an_unreachable_row_call_raises_unreachable(
    backend: _Backend, mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """E5: a put, a get, a read of the bytes alone and a replace that can make no connection,
    after ``remote.retries`` retries, raise ``RemoteUnreachableError``, so a run stops asking that
    remote."""
    remote: storage.S3Remote | gcs.GCSRemote
    if backend.name == "s3":
        assert isinstance(backend.remote, storage.S3Remote)
        remote = backend.remote
        refused = botocore_exc.EndpointConnectionError(endpoint_url="http://127.0.0.1:9/b/ac/x")
        _helper_s3_client_failing(mocker, remote, refused, refused)
    else:
        monkeypatch.setenv("STORAGE_EMULATOR_HOST", test_gcs_stub._refused_url())
        monkeypatch.setattr(gcs, "_RETRY_BASE_DELAY", 0)
        mocker.patch.object(config, "get_remote_retries", return_value=1)
        remote = gcs.GCSRemote(backend.remote.url)

    with pytest.raises(exceptions.RemoteUnreachableError):
        await remote.put_run_cache_entry(_STAGE, _RUN_KEY, _row("first"))
    with pytest.raises(exceptions.RemoteUnreachableError):
        await remote.get_run_cache_entry(_STAGE, _RUN_KEY)
    with pytest.raises(exceptions.RemoteUnreachableError):
        await remote.get_run_cache_body(_STAGE, _RUN_KEY)
    with pytest.raises(exceptions.RemoteUnreachableError):
        await remote.replace_run_cache_entry(_STAGE, _RUN_KEY, _row("second"), "1")


# The answer botocore gives up on, and its text: a get it sent remote.retries times more, or a
# body read aiobotocore timed out (``AioReadTimeoutError``, a ``ReadTimeoutError`` too)
_TIMED_OUT_URL = "http://127.0.0.1:9/bucket/prefix/ac/x"
_TIMED_OUT = f'Read timeout on endpoint URL: "{_TIMED_OUT_URL}"'


class _StalledBody:
    """The body of an S3 answer whose bytes never come, after its headers did: each read raises
    ``timeout`` when given, else waits until it is cancelled."""

    _timeout: Exception | None

    def __init__(self, timeout: Exception | None = None) -> None:
        self._timeout = timeout

    async def read(self, amt: int) -> bytes:
        if self._timeout is not None:
            raise self._timeout
        await asyncio.Event().wait()
        return b""

    def close(self) -> None:
        pass


async def _get_times_out(**kwargs: object) -> dict[str, object]:
    raise botocore_exc.ReadTimeoutError(endpoint_url=_TIMED_OUT_URL)


async def _body_waits(**kwargs: object) -> dict[str, object]:
    return {"Body": _StalledBody(), "ContentLength": 64, "ETag": '"e"'}


async def _body_read_times_out(**kwargs: object) -> dict[str, object]:
    timeout = botocore_exc.ReadTimeoutError(endpoint_url=_TIMED_OUT_URL)
    return {"Body": _StalledBody(timeout), "ContentLength": 64, "ETag": '"e"'}


@pytest.mark.parametrize(
    ("get_object", "cause"),
    [
        pytest.param(_get_times_out, _TIMED_OUT, id="get"),
        pytest.param(_body_waits, "S3 sent no bytes of it for 0.1 s", id="body-wait"),
        pytest.param(_body_read_times_out, _TIMED_OUT, id="body-read"),
    ],
)
async def test_an_s3_row_read_that_times_out_is_unreachable_and_a_write_is_not(
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
    get_object: Callable[..., Awaitable[dict[str, object]]],
    cause: str,
) -> None:
    """S3 takes the connection and does not answer within ``STREAM_READ_TIMEOUT`` (0.1 s here):
    the get itself, once botocore's ``remote.retries`` retries are spent, or the body after the
    headers (the per-chunk ``asyncio.wait_for``, or aiobotocore's own read timeout, whichever
    ends first). A row read, the bytes alone or with their ETag, raises
    ``RemoteUnreachableError`` naming the row and the wait, as a refused connection does (E5), so
    a run reads no more rows from a remote that hangs (design item 7). A row write whose answer
    times out stays the write's error: S3 may have stored it, and the push fails either way."""
    monkeypatch.setattr(storage, "STREAM_READ_TIMEOUT", 0.1)
    client = mocker.AsyncMock()
    client.get_object = get_object
    client.put_object = mocker.AsyncMock(
        side_effect=botocore_exc.ReadTimeoutError(endpoint_url=_TIMED_OUT_URL)
    )
    remote = storage.S3Remote("s3://bucket/prefix")
    test_s3_remote._helper_patch_s3_client(mocker, remote, client)

    with pytest.raises(exceptions.RemoteError) as body_read:
        await remote.get_run_cache_body(_STAGE, _RUN_KEY)
    with pytest.raises(exceptions.RemoteError) as versioned_read:
        await remote.get_run_cache_entry(_STAGE, _RUN_KEY)
    with pytest.raises(exceptions.RemoteError) as write:
        await remote.put_run_cache_entry(_STAGE, _RUN_KEY, _row("first"))

    location = f"s3://bucket/prefix/ac/{_STAGE}/{_RUN_KEY}.json"
    for read in (body_read.value, versioned_read.value):
        assert type(read) is exceptions.RemoteUnreachableError
        assert str(read) == (
            f"Cannot reach S3 to read {location}: {cause}. Check network connectivity."
        )
    assert type(write.value) is exceptions.RemoteConnectionError
    assert str(write.value) == f"S3 write error for {location}: {_TIMED_OUT}"


# -----------------------------------------------------------------------------
# Concurrent writers (Table B: B9's backend half, B11)
# -----------------------------------------------------------------------------


async def test_two_pushes_of_one_key_at_once_keep_one_row(
    gcs_remote: gcs.GCSRemote, gcs_client: gcloud_storage.Storage
) -> None:
    """B9, backend half, on fake-gcs-server alone (its memory backend checks the precondition
    under its lock): two clones create the same key at once; exactly one create succeeds, the
    other returns False, and the remote holds the winner's bytes. Twenty keys, so a race that
    lets both creates through has twenty chances to show."""
    other_clone = gcs.GCSRemote(gcs_remote.url)

    for attempt in range(20):
        run_key = f"{attempt:064x}"
        ours, theirs = _row(f"ours-{attempt}"), _row(f"theirs-{attempt}")

        created = await asyncio.gather(
            gcs_remote.put_run_cache_entry(_STAGE, run_key, ours),
            other_clone.put_run_cache_entry(_STAGE, run_key, theirs),
        )

        assert sorted(created) == [False, True]
        winner = ours if created[0] else theirs
        key = f"{gcs_remote.prefix}ac/{_STAGE}/{run_key}.json"
        assert await gcs_client.download(gcs_remote.bucket, key) == winner


def _helper_s3_writes(
    mocker: MockerFixture, answers: list[object]
) -> tuple[storage.S3Remote, list[dict[str, object]]]:
    """An S3 remote at s3://bucket/prefix whose client answers each ``put_object`` with the next
    of ``answers`` (an exception is raised), and the parts of each ``put_object`` call that make
    it a conditional write of one row, appended as the calls come."""
    remote = storage.S3Remote("s3://bucket/prefix")
    sent = list[dict[str, object]]()
    replies = iter(answers)

    async def put_object(**kwargs: object) -> object:
        sent.append(
            {
                name: kwargs[name]
                for name in ("Bucket", "Key", "Body", "IfNoneMatch", "IfMatch")
                if name in kwargs
            }
        )
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

    client = mocker.AsyncMock()
    client.put_object = put_object
    test_s3_remote._helper_patch_s3_client(mocker, remote, client)
    return remote, sent


async def test_an_s3_conditional_conflict_is_retried(mocker: MockerFixture) -> None:
    """B11: S3 answers 409 ``ConditionalRequestConflict`` to a conditional write that races
    another. With ``remote.retries`` 1 the same conditional write is sent once more: a create
    then succeeds (True) or finds the other's row (412, False); a replace finds the version
    gone (412, False); a second conflict, the retries spent, is a ``RemoteError`` of a remote
    that answered, not ``RemoteUnreachableError``."""
    mocker.patch.object(config, "get_remote_retries", return_value=1)
    key = f"prefix/ac/{_STAGE}/{_RUN_KEY}.json"
    body = _row("first")
    conflict = _s3_error("ConditionalRequestConflict", 409, "PutObject")
    precondition_failed = _s3_error("PreconditionFailed", 412, "PutObject")
    stored = {"ETag": '"0123456789abcdef0123456789abcdef"'}
    create = {"Bucket": "bucket", "Key": key, "Body": body, "IfNoneMatch": "*"}
    replace = {"Bucket": "bucket", "Key": key, "Body": body, "IfMatch": '"v1"'}

    remote, created_sent = _helper_s3_writes(mocker, [conflict, stored])
    created = await remote.put_run_cache_entry(_STAGE, _RUN_KEY, body)
    remote, found_sent = _helper_s3_writes(mocker, [conflict, precondition_failed])
    found = await remote.put_run_cache_entry(_STAGE, _RUN_KEY, body)
    remote, replace_sent = _helper_s3_writes(mocker, [conflict, precondition_failed])
    replaced = await remote.replace_run_cache_entry(_STAGE, _RUN_KEY, body, '"v1"')
    remote, spent_sent = _helper_s3_writes(mocker, [conflict, conflict])
    with pytest.raises(exceptions.RemoteError) as spent:
        await remote.put_run_cache_entry(_STAGE, _RUN_KEY, body)

    assert (created, found, replaced) == (True, False, False)
    assert not isinstance(spent.value, exceptions.RemoteUnreachableError), str(spent.value)
    assert [created_sent, found_sent, replace_sent, spent_sent] == [
        [create, create],
        [create, create],
        [replace, replace],
        [create, create],
    ]


# -----------------------------------------------------------------------------
# A row over the size a row may hold, from an answer that names no length
# -----------------------------------------------------------------------------

# The most bytes one read of an answer's body returns, as a network read returns fewer than asked
_CHUNK = 1024 * 1024


class _UnsizedBody:
    """The body of an S3 answer that names no length, as an S3-compatible store sending it
    chunked answers: each ``read(amt)`` returns at most ``amt`` bytes, and at most ``_CHUNK``."""

    _data: bytes
    sent: int  # the bytes read so far

    def __init__(self, data: bytes) -> None:
        self._data = data
        self.sent = 0

    async def read(self, amt: int) -> bytes:
        chunk = self._data[self.sent : self.sent + min(amt, _CHUNK)]
        self.sent += len(chunk)
        return chunk

    def close(self) -> None:
        pass


async def test_an_s3_row_answer_that_names_no_length_is_refused_past_the_size_limit(
    mocker: MockerFixture,
) -> None:
    """C7 on S3, for an answer with no ``ContentLength`` (an S3-compatible store sending the row
    chunked): a row of exactly the size a row may hold (``protocol.MAX_ROW_BYTES``) reads whole,
    with its ETag; a larger one is refused once one byte past that size has come, naming the row
    and the bytes that came, and no more of it is read."""
    limit = protocol.MAX_ROW_BYTES
    etag = '"0123456789abcdef0123456789abcdef"'
    fits = _UnsizedBody(b" " * limit)
    too_large = _UnsizedBody(b" " * (limit + 3 * _CHUNK))
    answers = iter([fits, too_large])

    async def get_object(**kwargs: object) -> dict[str, object]:
        return {"Body": next(answers), "ETag": etag}

    client = mocker.AsyncMock()
    client.get_object = get_object
    remote = storage.S3Remote("s3://bucket/prefix")
    test_s3_remote._helper_patch_s3_client(mocker, remote, client)

    row = await remote.get_run_cache_entry(_STAGE, _RUN_KEY)
    with pytest.raises(exceptions.RemoteError) as refused:
        await remote.get_run_cache_body(_STAGE, _RUN_KEY)

    assert row == protocol.RowVersion(b" " * limit, etag)
    assert type(refused.value) is exceptions.RemoteRowTooLargeError
    assert str(refused.value) == (
        f"s3://bucket/prefix/ac/{_STAGE}/{_RUN_KEY}.json holds {limit + 1} bytes, more than the "
        + f"{limit} bytes a run-cache row may hold"
    )
    assert too_large.sent == limit + 1
