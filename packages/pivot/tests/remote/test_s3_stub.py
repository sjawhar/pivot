from __future__ import annotations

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

    def __init__(self) -> None:
        self.answers = iter(_ANSWERS)
        self.sent = list[tuple[str, str, str | None, str | None, bytes]]()

    async def replay(self, request: web.Request) -> web.Response:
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
