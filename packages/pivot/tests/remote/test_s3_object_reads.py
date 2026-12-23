"""Pivot's reads of objects from an S3 remote that it asks for on several threads at once, as
`view_finder.ObjectBytes` asks for the objects a child's records name by digest alone: each runs
on the process's one loop of object reads (`storage._ObjectReads`)."""

from __future__ import annotations

import asyncio
import contextlib
import datetime
import sys
import threading
import time
from typing import TYPE_CHECKING

import aiobotocore.credentials
import aiobotocore.session
import pytest

from pivot import reads
from pivot.remote import keys, storage

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable, Mapping

    from types_aiobotocore_s3 import S3Client


def _helper_s3(
    moto_services: Mapping[str, str],
    monkeypatch: pytest.MonkeyPatch,
    credentials: Callable[[], object] | None = None,
) -> storage.S3Remote:
    """An S3 remote on moto; where `credentials` is given, each session resolves its credentials
    once, as `credentials` makes them."""
    monkeypatch.setenv("AWS_ENDPOINT_URL", moto_services["s3"])
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    if credentials is not None:
        made = dict[aiobotocore.session.AioSession, object]()

        async def get_credentials(session: aiobotocore.session.AioSession) -> object:
            if session not in made:
                made[session] = credentials()
            return made[session]

        monkeypatch.setattr(aiobotocore.session.AioSession, "get_credentials", get_credentials)
    return storage.S3Remote("s3://vr-relay-bucket/prefix")


def _helper_read(remote: storage.S3Remote, digest: str) -> tuple[list[object], dict[str, bytes]]:
    """Pivot's read of object `digest` from `remote` on this thread, as `status._object_bytes`
    makes it for `view_finder.ObjectBytes`."""
    results, read = reads.run_async(
        lambda: remote.read_batch({digest: keys.BytesReading()}, concurrency=1)
    )
    return list[object](results), read


def _helper_readers(
    remote: storage.S3Remote, digests: list[str]
) -> tuple[list[threading.Thread], dict[str, tuple[list[object], dict[str, bytes]]]]:
    """A daemon thread that reads each of `digests` from `remote` (`_helper_read`), not started;
    what each read gives, by digest, as it ends."""
    ended = dict[str, tuple[list[object], dict[str, bytes]]]()

    def read(digest: str) -> None:
        ended[digest] = _helper_read(remote, digest)

    return [threading.Thread(target=read, args=(digest,), daemon=True) for digest in digests], ended


def test_two_remote_reads_that_meet_a_refresh_of_credentials_at_once_both_end(
    moto_services: Mapping[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pivot reads two objects from an S3 remote at once, each asked on a thread of its own, as
    `view_finder.ObjectBytes` reads them, with credentials that must be refreshed before a
    request is signed. The refresh ends only once both reads came to sign their request (or
    after 10 s), so both meet it at once: both reads end, with no wait on a lock another event
    loop holds."""
    now = datetime.datetime.now(datetime.UTC)
    signing = set[str]()
    both = threading.Event()
    read_verified = storage._read_verified

    async def verified(
        s3: S3Client, bucket: str, key: str, digest: str, reading: keys.Reading[bytes]
    ) -> bytes:
        signing.add(digest)
        if len(signing) == 2:
            both.set()
        return await read_verified(s3, bucket, key, digest, reading)

    async def refreshed() -> dict[str, str]:
        await asyncio.to_thread(both.wait, 10)
        expiry = datetime.datetime.now(datetime.UTC) + datetime.timedelta(hours=1)
        return {
            "access_key": "a",
            "secret_key": "b",
            "token": "c",
            "expiry_time": expiry.isoformat(),
        }

    def expired() -> object:
        return aiobotocore.credentials.AioRefreshableCredentials.create_from_metadata(
            {
                "access_key": "a",
                "secret_key": "b",
                "token": "c",
                "expiry_time": (now - datetime.timedelta(minutes=1)).isoformat(),
            },
            refreshed,
            "stand-in",
        )

    remote = _helper_s3(moto_services, monkeypatch, expired)
    monkeypatch.setattr(storage, "_read_verified", verified)
    readers, ended = _helper_readers(remote, ["0" * 16, "1" * 16])
    for reader in readers:
        reader.start()
    for reader in readers:
        reader.join(15)

    assert [reader.is_alive() for reader in readers] == [False, False]
    assert both.is_set()
    assert {digest: (len(results), read) for digest, (results, read) in ended.items()} == {
        "0" * 16: (1, {}),
        "1" * 16: (1, {}),
    }


# A `credential_process` that counts its runs in the file it is given, then gives credentials.
_COUNTED_CREDENTIALS = """\
import json
import sys

with open(sys.argv[1], "a") as counted:
    counted.write("run\\n")
print(json.dumps({"Version": 1, "AccessKeyId": "a", "SecretAccessKey": "b"}))
"""


def test_object_reads_on_many_threads_run_the_profiles_credential_process_once(
    tmp_path: pathlib.Path, moto_services: Mapping[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The AWS profile gives its credentials through a `credential_process` that counts its runs
    (each run as dear as an assume-role call or an MFA prompt). Pivot reads 4 objects from an S3
    remote one after another, each asked on a thread of its own, as `view_finder.ObjectBytes`
    reads them: the process runs once, for all 4 reads, not once for each thread."""
    script, runs = tmp_path / "credentials.py", tmp_path / "runs"
    script.write_text(_COUNTED_CREDENTIALS)
    profiles, shared = tmp_path / "config", tmp_path / "credentials"
    profiles.write_text(
        f"[profile pivot-reads]\ncredential_process = {sys.executable} {script} {runs}\n"
    )
    shared.write_text("")
    monkeypatch.setenv("AWS_CONFIG_FILE", str(profiles))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(shared))
    monkeypatch.setenv("AWS_PROFILE", "pivot-reads")
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    remote = _helper_s3(moto_services, monkeypatch)
    readers, ended = _helper_readers(remote, [str(n) * 16 for n in range(4)])
    for reader in readers:
        reader.start()
        reader.join(15)

    assert len(ended) == 4
    assert runs.read_text().splitlines() == ["run"]


def test_a_slow_remote_read_holds_up_no_read_of_another_object(
    moto_services: Mapping[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pivot reads two objects from an S3 remote at once, each asked on a thread of its own: the
    read of one does not end while the test runs, and the other's read ends at once."""
    remote = _helper_s3(
        moto_services, monkeypatch, lambda: aiobotocore.credentials.AioCredentials("a", "b")
    )
    slow, quick = "0" * 16, "1" * 16
    released = threading.Event()

    async def read_verified(
        _s3: object, _bucket: str, _key: str, digest: str, _reading: object
    ) -> bytes:
        while digest == slow and not released.is_set():
            await asyncio.sleep(0.05)
        return digest.encode()

    monkeypatch.setattr(storage, "_read_verified", read_verified)
    readers, ended = _helper_readers(remote, [slow, quick])
    try:
        for reader in readers:
            reader.start()
        readers[1].join(5)
        quick_alone = dict(ended)
    finally:
        released.set()
    readers[0].join(10)

    assert {digest: read for digest, (_results, read) in quick_alone.items()} == {
        quick: {quick: quick.encode()}
    }
    assert {digest: read for digest, (_results, read) in ended.items()} == {
        slow: {slow: slow.encode()},
        quick: {quick: quick.encode()},
    }


@pytest.mark.parametrize("blocks", [False, True], ids=["awaits", "blocks-its-loop"])
def test_the_end_of_the_process_waits_for_no_stuck_object_read(blocks: bool) -> None:
    """A loop of object reads (`storage._ObjectReads`) runs a read that never ends: one that
    awaits, which its cancel ends, or one that blocks the loop for 5 s, which no cancel reaches.
    Its close, as the process ends, returns within 3 s either way."""
    stuck = asyncio.Event()

    async def read_forever() -> None:
        if blocks:
            time.sleep(5)
        await stuck.wait()

    object_reads = storage._ObjectReads()
    reading = object_reads.run(read_forever())
    started = time.monotonic()
    object_reads.close()
    elapsed = time.monotonic() - started
    with contextlib.suppress(BaseException):
        reading.result(10)

    assert elapsed < 3, elapsed
    assert reading.cancelled() or blocks
