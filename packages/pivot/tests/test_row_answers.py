"""``status.RowAnswers``, the remote's answers to the requests the row reads of one command send:
an identical request gets the answer the remote gave it, and any other is asked of the remote,
as the run asks it, until a read of the command finds the remote unreachable."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import pytest
from aiobotocore import client as aiobotocore_client

from pivot import exceptions, status
from pivot.remote import batch, keys, run_cache, storage
from pivot.types import TransferResult
from tests import buckets
from tests.remote import test_run_cache_rows as rows

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from pytest_mock import MockerFixture

# Objects A and B; A and 49 more are enough that a check of them lists the remote
_A = "a" * 16
_B = "b" * 16
_MANY = [_A, *(f"c{index:015x}" for index in range(batch.BULK_EXISTS_LIST_THRESHOLD - 1))]
_PREFIX = "cache/"
_REF = run_cache.RemoteRef("origin", "s3://bucket/cache")
_FAILED = exceptions.RemoteConnectionError("S3 bulk_exists failed: the batch failed")


@pytest.fixture
def bucket(moto_services: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> buckets.S3Bucket:
    """A fresh bucket on the in-process moto server, as the remote ``s3://<bucket>/cache``."""
    return buckets.reached_s3_bucket(moto_services["s3"], monkeypatch)


def _helper_reads(mocker: MockerFixture, remote: object) -> status.RemoteReads:
    """A command's reads of ``_REF``, whose backend is ``remote``, before any read."""
    mocker.patch("pivot.remote.protocol.open_remote", return_value=remote)
    return status.RemoteReads.of(_REF, 1)


async def _helper_answered(
    reads: status.RemoteReads, question: str, hashes: list[str]
) -> dict[str, batch.Held] | type[exceptions.RemoteError]:
    """The answer to ``question`` (``bulk_exists`` or ``bulk_readable``) about ``hashes``, asked
    through the command's record of the remote's answers, or the type of the error it raised."""
    asked: Callable[[list[str]], Awaitable[dict[str, batch.Held]]] = getattr(
        reads.answers, question
    )
    try:
        return await asked(hashes)
    except exceptions.RemoteError as error:
        return type(error)


def _helper_answer(hashes: list[str], concurrency: int) -> dict[str, batch.Held]:
    """A backend's check of ``hashes`` that answers each held."""
    del concurrency
    return dict.fromkeys(hashes, True)


@pytest.mark.parametrize("question", ["bulk_exists", "bulk_readable"])
async def test_a_failed_check_fails_its_own_request_alone(
    mocker: MockerFixture, question: str
) -> None:
    """The remote fails a check of A and B whole (one of its HEADs failed). The same request, in
    any order, raises that error again and asks nothing; a check of B alone is asked of the
    remote, which holds B."""
    remote = mocker.Mock(spec=storage.S3Remote)
    check = mocker.AsyncMock(side_effect=[_FAILED, {_B: True}])
    setattr(remote, question, check)
    reads = _helper_reads(mocker, remote)

    answered = [
        await _helper_answered(reads, question, hashes) for hashes in ([_A, _B], [_B], [_B, _A])
    ]

    assert answered == [
        exceptions.RemoteConnectionError,
        {_B: True},
        exceptions.RemoteConnectionError,
    ]
    assert [call.args[0] for call in check.await_args_list] == [[_A, _B], [_B]]


async def test_a_listing_read_that_fails_before_any_read_fails_its_own_request_alone(
    mocker: MockerFixture,
) -> None:
    """A read of listings A and B fails before any listing came. The same request raises that
    error again and reads nothing; a read of A alone is sent to the remote, which gives A's
    bytes."""
    remote = mocker.Mock(spec=storage.S3Remote)
    remote.read_batch = mocker.AsyncMock(
        side_effect=[_FAILED, ([TransferResult(hash=_A, success=True)], {_A: b"listed"})]
    )
    reads = _helper_reads(mocker, remote)

    with pytest.raises(exceptions.RemoteConnectionError) as first:
        await reads.answers.read_batch({_A: keys.BytesReading(), _B: keys.BytesReading()})
    alone = await reads.answers.read_batch({_A: keys.BytesReading()})
    with pytest.raises(exceptions.RemoteConnectionError) as again:
        await reads.answers.read_batch({_B: keys.BytesReading(), _A: keys.BytesReading()})

    assert (first.value, alone, again.value) == (
        _FAILED,
        ([TransferResult(hash=_A, success=True)], {_A: b"listed"}),
        _FAILED,
    )
    assert [sorted(call.args[0]) for call in remote.read_batch.await_args_list] == [
        [_A, _B],
        [_A],
    ]


async def _helper_refuse_head_of(
    real: Callable[..., Awaitable[object]],
    key: str,
    client: object,
    operation: str,
    params: dict[str, object],
) -> object:
    """An S3 API call (``AioBaseClient._make_api_call``, ``real``) that refuses a HEAD of the
    object at ``key`` (403); every other call goes to the remote."""
    if operation == "HeadObject" and params.get("Key") == key:
        raise rows._s3_error("AccessDenied", 403, operation)
    return await real(client, operation, params)


@pytest.mark.parametrize("question", ["bulk_exists", "bulk_readable"])
@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        pytest.param(
            _MANY,
            [_A, _B],
            [dict.fromkeys(_MANY, True), exceptions.RemoteConnectionError],
            id="listed-then-headed",
        ),
        pytest.param(
            [_A, _B],
            _MANY,
            [exceptions.RemoteConnectionError, dict.fromkeys(_MANY, True)],
            id="headed-then-listed",
        ),
    ],
)
async def test_each_request_is_answered_by_the_strategy_its_size_picks(  # noqa: PLR0913 - the strategies beside the fixtures
    mocker: MockerFixture,
    bucket: buckets.S3Bucket,
    question: str,
    first: list[str],
    second: list[str],
    expected: list[dict[str, batch.Held] | type[exceptions.RemoteError]],
) -> None:
    """S3 holds A, B and the objects beside A and refuses a HEAD of A (403). A check of the 50
    lists the remote and finds A held; a check of A and B, below the threshold, HEADs each, so it
    fails whole. Whichever comes first, the other is asked of the remote and answered by its own
    strategy, as the run's check of it is: neither takes A's answer from the other."""
    for content_hash in (*_MANY, _B):
        bucket.client.put_object(
            Bucket=bucket.name, Key=keys.hash_to_key(_PREFIX, content_hash), Body=b"held"
        )
    real = vars(aiobotocore_client.AioBaseClient)["_make_api_call"]
    mocker.patch.object(
        aiobotocore_client.AioBaseClient,
        "_make_api_call",
        autospec=True,
        side_effect=functools.partial(_helper_refuse_head_of, real, keys.hash_to_key(_PREFIX, _A)),
    )
    reads = status.RemoteReads.of(run_cache.RemoteRef("origin", bucket.remote.url), 4)

    answered = [await _helper_answered(reads, question, hashes) for hashes in (first, second)]

    assert answered == expected


async def test_once_the_remote_is_unreachable_only_a_request_sent_before_is_answered(
    mocker: MockerFixture,
) -> None:
    """A check of A was answered; then a read of the command found the remote unreachable. The
    same check is answered as before, and a check of B and a read of listing L raise
    ``RemoteUnreachableError`` with nothing sent, as the run sends that remote nothing more."""
    remote = mocker.Mock(spec=storage.S3Remote)
    remote.bulk_exists = mocker.AsyncMock(side_effect=_helper_answer)
    remote.read_batch = mocker.AsyncMock(return_value=([], {}))
    reads = _helper_reads(mocker, remote)

    before = await reads.answers.bulk_exists([_A])
    reads.unreachable.set()
    after = await reads.answers.bulk_exists([_A])
    with pytest.raises(exceptions.RemoteUnreachableError):
        await reads.answers.bulk_exists([_B])
    with pytest.raises(exceptions.RemoteUnreachableError):
        await reads.answers.read_batch({"d" * 16: keys.BytesReading()})

    assert (before, after) == ({_A: True}, {_A: True})
    remote.bulk_exists.assert_awaited_once()
    remote.read_batch.assert_not_awaited()
