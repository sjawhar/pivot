from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import pathlib
from typing import TYPE_CHECKING, TypedDict, cast

import pytest
from aiohttp import web

from pivot import exceptions
from pivot.remote import keys, storage

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Iterator

_CAPTURED = pathlib.Path(__file__).parent / "fixtures" / "s3"
_BUCKET = "pivot-test-bucket"
_RUN_KEY = "0" * 64
_BODY = b'{"output_hashes":[],"run_id":"x"}'
_OTHER = b'{"output_hashes":[],"run_id":"y"}'
_ETAG = '"f4b224ff0f57db3910f053f0d61cca19"'
_ANSWERS = (
    "create-1",
    "create-2",
    "get-missing",
    "get",
    "replace-1",
    "replace-2",
    "replace-deleted",
    "get-denied",
)


class _Answer(TypedDict):
    body: str
    headers: dict[str, str]
    status: int


class _S3:
    """A local HTTP endpoint replaying captured S3 answers, with real requests recorded."""

    answers: Iterator[str]
    sent: list[tuple[str, str, str | None, str | None, bytes]]
    connections: set[asyncio.Transport]

    def __init__(self) -> None:
        self.connections = set[asyncio.Transport]()
        self.answers = iter(_ANSWERS)
        self.sent = list[tuple[str, str, str | None, str | None, bytes]]()

    async def replay(self, request: web.Request) -> web.Response:
        assert request.transport is not None
        self.connections.add(request.transport)
        self.sent.append(
            (
                request.method,
                request.path,
                request.headers.get("If-None-Match"),
                request.headers.get("If-Match"),
                await request.read(),
            )
        )
        answer = next(self.answers)
        captured = cast("_Answer", json.loads((_CAPTURED / f"{answer}.json").read_text()))
        # aiohttp frames the body; preserve S3's payload and other headers, including its ETag.
        headers = {
            name: value
            for name, value in captured["headers"].items()
            if name not in {"connection", "content-length", "transfer-encoding"}
        }
        return web.Response(
            body=captured["body"].encode(),
            status=int((_CAPTURED / f"{answer}.status").read_text()),
            headers=headers,
        )


@pytest.fixture
async def s3(monkeypatch: pytest.MonkeyPatch) -> AsyncGenerator[_S3]:
    stub = _S3()
    app = web.Application()
    app.router.add_route("*", "/{path:.*}", stub.replay)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        host, port = runner.addresses[0][:2]
        monkeypatch.setenv("AWS_ENDPOINT_URL", f"http://{host}:{port}")
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "x")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "x")
        monkeypatch.setenv("AWS_DEFAULT_REGION", "us-west-2")
        yield stub
    finally:
        await runner.cleanup()


async def test_s3_row_calls_read_the_real_answers(s3: _S3) -> None:
    """S3's captured conditional writes, missing/present reads and policy denial keep their meaning."""
    remote = storage.S3Remote(f"s3://{_BUCKET}/fixture")

    created = await remote.put_run_cache_entry("p/stage", _RUN_KEY, _BODY)
    again = await remote.put_run_cache_entry("p/stage", _RUN_KEY, _OTHER)
    missing = await remote.get_run_cache_entry("p/stage", "f" * 64)
    row = await remote.get_run_cache_entry("p/stage", _RUN_KEY)
    assert row is not None
    assert row == keys.RowVersion(_BODY, _ETAG), "keep S3's quoted ETag with the bytes it versions"
    replaced = await remote.replace_run_cache_entry("p/stage", _RUN_KEY, _OTHER, row.version)
    stale = await remote.replace_run_cache_entry("p/stage", _RUN_KEY, _BODY, row.version)
    deleted = await remote.replace_run_cache_entry("p/stage", _RUN_KEY, _BODY, row.version)
    denied = storage.S3Remote(f"s3://{_BUCKET}/denied")
    with pytest.raises(exceptions.RemoteAccessDeniedError) as refusal:
        await denied.get_run_cache_entry("p/stage", "1" * 64)

    assert (created, again, missing) == (True, False, None)
    assert (replaced, stale, deleted) == (True, False, False)
    assert not isinstance(refusal.value, exceptions.RemoteUnreachableError)
    assert f"s3://{_BUCKET}/denied/ac/p/stage/{'1' * 64}.json" in str(refusal.value)
    path = f"/{_BUCKET}/fixture/ac/p/stage/{_RUN_KEY}.json"
    assert s3.sent == [
        ("PUT", path, "*", None, _BODY),
        ("PUT", path, "*", None, _OTHER),
        ("GET", f"/{_BUCKET}/fixture/ac/p/stage/{'f' * 64}.json", None, None, b""),
        ("GET", path, None, None, b""),
        ("PUT", path, None, _ETAG, _OTHER),
        ("PUT", path, None, _ETAG, _BODY),
        ("PUT", path, None, _ETAG, _BODY),
        ("GET", f"/{_BUCKET}/denied/ac/p/stage/{'1' * 64}.json", None, None, b""),
    ]


async def _helper_read_three(remote: storage.S3Remote) -> list[keys.RowVersion | None]:
    return [await remote.get_run_cache_entry("p/stage", digit * 64) for digit in "123"]


@pytest.mark.parametrize("shared", [True, False])
async def test_requests_of_one_block_share_a_client(s3: _S3, shared: bool) -> None:
    """Each client has connections of its own, so the server counts the clients."""
    s3.answers = itertools.repeat("get-missing")
    remote = storage.S3Remote(f"s3://{_BUCKET}/fixture")

    async with remote.one_client() if shared else contextlib.nullcontext():
        assert await _helper_read_three(remote) == [None, None, None]
        assert len(s3.connections) == (1 if shared else 3)

    await remote.get_run_cache_entry("p/stage", "4" * 64)
    assert len(s3.connections) == (2 if shared else 4), "the block's client ended with it"


async def test_request_of_another_task_keeps_its_own_client(s3: _S3) -> None:
    """The block's client closes with the block, whatever a task made before it still does."""
    s3.answers = itertools.repeat("get-missing")
    remote = storage.S3Remote(f"s3://{_BUCKET}/fixture")
    opened = asyncio.Event()

    async def read_once_opened() -> None:
        await opened.wait()
        await remote.get_run_cache_entry("p/stage", _RUN_KEY)

    other = asyncio.create_task(read_once_opened())
    async with remote.one_client(), asyncio.TaskGroup() as inside:
        inside.create_task(_helper_read_three(remote)).add_done_callback(lambda _: opened.set())
        await other
    assert len(s3.connections) == 2


async def test_cancelled_block_closes_its_client(s3: _S3, monkeypatch: pytest.MonkeyPatch) -> None:
    s3.answers = itertools.repeat("get-missing")
    remote = storage.S3Remote(f"s3://{_BUCKET}/fixture")
    asked = asyncio.Event()
    new_client = storage.S3Remote._new_client
    closed = list[object]()

    @contextlib.asynccontextmanager
    async def recorded(self: storage.S3Remote) -> AsyncGenerator[object]:
        async with new_client(self) as client:
            yield client
            closed.append(client)  # not where it is only forgotten

    monkeypatch.setattr(storage.S3Remote, "_new_client", recorded)

    async def read_then_wait() -> None:
        async with remote.one_client():
            await _helper_read_three(remote)
            asked.set()
            await asyncio.Event().wait()

    reading = asyncio.create_task(read_then_wait())
    await asked.wait()
    assert closed == []
    reading.cancel()
    with pytest.raises(asyncio.CancelledError):
        await reading
    assert len(closed) == 1


async def test_client_that_cannot_open_fails_each_request_of_its_block(
    s3: _S3, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A block opens its client with its first request, so the caller can report each request's
    failure; once the client can open, the next request succeeds."""
    s3.answers = itertools.repeat("get-missing")
    remote = storage.S3Remote(f"s3://{_BUCKET}/fixture")

    async with remote.one_client():
        with monkeypatch.context() as broken:
            broken.setenv("AWS_ENDPOINT_URL", "no url")
            for _ in range(2):
                with pytest.raises(exceptions.RemoteConnectionError):
                    await remote.get_run_cache_entry("p/stage", _RUN_KEY)
        assert await remote.get_run_cache_entry("p/stage", _RUN_KEY) is None
