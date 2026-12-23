"""Pivot's S3 requests, each run on the process's one loop of them (`storage._S3Loop`) whichever
thread or loop asks: the reads of objects it asks for on several threads at once, as
`object_answers.ObjectBytes` asks for the objects a child's records name by digest alone, and
every other call of a command, so each remote's one session resolves its credentials once."""

from __future__ import annotations

import asyncio
import contextlib
import datetime
import functools
import os
import signal
import sys
import threading
import time
from typing import TYPE_CHECKING, cast

import aiobotocore.credentials
import aiobotocore.session
import pytest

from pivot import exceptions, reads
from pivot.remote import keys, storage

if TYPE_CHECKING:
    import pathlib
    from collections.abc import AsyncGenerator, Callable, Coroutine, Mapping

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
    makes it for `object_answers.ObjectBytes`."""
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


@pytest.mark.parametrize("calls", ["two-object-reads", "a-size-read-and-a-row-read"])
def test_two_s3_calls_from_two_loops_that_meet_a_refresh_of_credentials_both_end(
    moto_services: Mapping[str, str], monkeypatch: pytest.MonkeyPatch, calls: str
) -> None:
    """Two callers, each on a thread and event loop of its own (`asyncio.run`), make one request
    each of one S3 remote at once (two object reads, as `object_answers.ObjectBytes` makes them,
    or a size read and a row read, as a prediction's walk makes them), with credentials that must
    be refreshed before a request is signed. The refresh ends only once both requests came to be
    signed (or after 10 s), so both meet it at once: both end, with no wait on a lock another
    event loop holds, and the remote resolves its credentials once."""
    now = datetime.datetime.now(datetime.UTC)
    resolved = list[object]()
    signing = list[None]()
    counting = threading.Lock()
    both = threading.Event()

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
        credentials = aiobotocore.credentials.AioRefreshableCredentials.create_from_metadata(
            {
                "access_key": "a",
                "secret_key": "b",
                "token": "c",
                "expiry_time": (now - datetime.timedelta(minutes=1)).isoformat(),
            },
            refreshed,
            "stand-in",
        )
        frozen = credentials.get_frozen_credentials

        async def signed() -> object:
            with counting:
                signing.append(None)
                if len(signing) >= 2:
                    both.set()
            return await frozen()

        setattr(credentials, "get_frozen_credentials", signed)  # noqa: B010
        resolved.append(credentials)
        return credentials

    remote = _helper_s3(moto_services, monkeypatch, expired)
    ended = list[str]()

    def caller(
        name: str, call: Callable[[], Coroutine[object, object, object]]
    ) -> threading.Thread:
        def run() -> None:
            reads.run_async(lambda: _helper_calls(call))
            ended.append(name)

        return threading.Thread(target=run, daemon=True)

    if calls == "two-object-reads":
        callers = [
            caller("0", lambda: remote.read_batch({"0" * 16: keys.BytesReading()})),
            caller("1", lambda: remote.read_batch({"1" * 16: keys.BytesReading()})),
        ]
    else:
        callers = [
            caller("0", lambda: remote.object_sizes(["0" * 16])),
            caller("1", lambda: remote.get_run_cache_entry(_STAGE, _RUN_KEY)),
        ]
    for thread in callers:
        thread.start()
    for thread in callers:
        thread.join(15)

    assert [thread.is_alive() for thread in callers] == [False, False], (
        "a call waited on a lock another event loop holds"
    )
    assert (sorted(ended), both.is_set(), len(resolved)) == (["0", "1"], True, 1)


# A `credential_process` that counts its runs in the file it is given, then gives credentials.
_COUNTED_CREDENTIALS = """\
import json
import sys

with open(sys.argv[1], "a") as counted:
    counted.write("run\\n")
print(json.dumps({"Version": 1, "AccessKeyId": "a", "SecretAccessKey": "b"}))
"""


def _helper_counted_profile(root: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """An AWS profile whose credentials come from a `credential_process` that counts its runs:
    the file each run writes a line to."""
    script, runs = root / "credentials.py", root / "runs"
    script.write_text(_COUNTED_CREDENTIALS)
    profiles, shared = root / "config", root / "credentials"
    profiles.write_text(
        f"[profile pivot-reads]\ncredential_process = {sys.executable} {script} {runs}\n"
    )
    shared.write_text("")
    monkeypatch.setenv("AWS_CONFIG_FILE", str(profiles))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(shared))
    monkeypatch.setenv("AWS_PROFILE", "pivot-reads")
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    return runs


_STAGE, _RUN_KEY = "train", "0" * 64


async def _helper_calls(*calls: Callable[[], Coroutine[object, object, object]]) -> None:
    """Await each of `calls` in turn, each one's `RemoteError` (the bucket stands nowhere)
    dropped: what is counted is the credentials each resolves."""
    for call in calls:
        with contextlib.suppress(exceptions.RemoteError):
            await call()


def _helper_object_reads(remote: storage.S3Remote, count: int) -> None:
    """Read `count` objects from `remote` one after another, each asked on a thread of its own,
    as `object_answers.ObjectBytes` reads them, each ending within 15 s."""
    readers, _ended = _helper_readers(remote, [str(n) * 16 for n in range(count)])
    for reader in readers:
        reader.start()
        reader.join(15)
    assert [reader.is_alive() for reader in readers] == [False] * count


def _helper_row_read_then_object_reads(remote: storage.S3Remote) -> None:
    """A row read on this thread, as a prediction reads a stage's row, then two object reads
    (`_helper_object_reads`)."""
    asyncio.run(_helper_calls(lambda: remote.get_run_cache_entry(_STAGE, _RUN_KEY)))
    _helper_object_reads(remote, 2)


def _helper_notebook(remote: storage.S3Remote) -> None:
    """Under a running event loop on this thread, as in a notebook: three row reads and three
    size reads, each its own `reads.run_async`, which runs it on a thread of its own, then two
    object reads."""

    async def notebook() -> None:
        for _ in range(3):
            reads.run_async(
                lambda: _helper_calls(lambda: remote.get_run_cache_entry(_STAGE, _RUN_KEY))
            )
            reads.run_async(lambda: _helper_calls(lambda: remote.object_sizes(["0" * 16])))
        _helper_object_reads(remote, 2)

    asyncio.run(notebook())


def _helper_forked(remote: storage.S3Remote) -> None:
    """A row read and two object reads in a child this process forks once its loop of S3
    requests runs: the child, which has no thread of that loop, makes a loop of its own. The
    child ends with status 0 once its calls ended, 1 where one failed, and by `SIGALRM` after
    60 s."""
    storage._s3_loop_here()
    pid = os.fork()
    if pid == 0:
        code = 1
        try:
            signal.alarm(60)
            _helper_row_read_then_object_reads(remote)
            code = 0
        finally:
            os._exit(code)
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0


def _helper_push_repairing_a_row(remote: storage.S3Remote) -> None:
    """The S3 calls of `pivot push` repairing a row (`run_cache.push_row`): the row read, the
    objects asked for, the row's listings read into memory, and the row replaced."""
    asyncio.run(
        _helper_calls(
            lambda: remote.get_run_cache_entry(_STAGE, _RUN_KEY),
            lambda: remote.bulk_exists(["0" * 16, "1" * 16]),
            lambda: remote.read_batch({"2" * 16: keys.BytesReading()}),
            lambda: remote.replace_run_cache_entry(_STAGE, _RUN_KEY, b"{}", '"0"'),
        )
    )


def _helper_dry_run_listing(remote: storage.S3Remote) -> None:
    """The S3 calls of `pivot fetch --dry-run` or `pull --dry-run` reading a listing: the objects
    asked for, the remote's listing, and the listing read into memory
    (`sync.read_remote_listings`)."""
    asyncio.run(
        _helper_calls(
            lambda: remote.bulk_readable(["0" * 16, "1" * 16]),
            remote.list_hashes,
            lambda: remote.read_batch({"2" * 16: keys.BytesReading()}),
        )
    )


@pytest.mark.parametrize(
    "command",
    [
        functools.partial(_helper_object_reads, count=4),
        _helper_row_read_then_object_reads,
        _helper_notebook,
        _helper_push_repairing_a_row,
        _helper_dry_run_listing,
        _helper_forked,
    ],
    ids=[
        "object-reads-on-many-threads",
        "a-row-read-then-object-reads",
        "under-a-running-loop",
        "push-repairing-a-row",
        "dry-run-reading-a-listing",
        "in-a-forked-child",
    ],
)
def test_a_commands_s3_calls_run_the_profiles_credential_process_once(
    tmp_path: pathlib.Path,
    moto_services: Mapping[str, str],
    monkeypatch: pytest.MonkeyPatch,
    command: Callable[[storage.S3Remote], object],
) -> None:
    """The AWS profile gives its credentials through a `credential_process` that counts its runs
    (each run as dear as an assume-role call or an MFA prompt). Whatever thread or loop a
    command's S3 calls come from (object reads each asked on a thread of its own, a row read on
    the main thread before them, three row reads and three size reads under a running loop, the
    calls of a push that repairs a row or a dry run that reads a listing, or a child forked
    after the loop started), the process runs once for all of them."""
    runs = _helper_counted_profile(tmp_path, monkeypatch)
    command(_helper_s3(moto_services, monkeypatch))

    assert runs.read_text().splitlines() == ["run"]


@pytest.mark.parametrize("slow_kind", ["read", "download"])
def test_a_slow_s3_request_holds_up_no_read_of_another_object(
    tmp_path: pathlib.Path,
    moto_services: Mapping[str, str],
    monkeypatch: pytest.MonkeyPatch,
    slow_kind: str,
) -> None:
    """Pivot makes two S3 requests at once, each asked on a thread of its own and both run on
    the one loop of S3 requests: a read, or a download as a pull makes (`download_batch`), that
    does not end while the test runs, and the read of another object, which ends at once."""
    remote = _helper_s3(
        moto_services, monkeypatch, lambda: aiobotocore.credentials.AioCredentials("a", "b")
    )
    slow, quick = "0" * 16, "1" * 16
    slow_started, released = threading.Event(), threading.Event()

    async def held() -> None:
        slow_started.set()
        while not released.is_set():
            await asyncio.sleep(0.05)

    async def read_verified(
        _s3: object, _bucket: str, _key: str, digest: str, _reading: object
    ) -> bytes:
        if digest == slow:
            await held()
        return digest.encode()

    async def download_verified(
        _s3: object, _bucket: str, _key: str, _dest: object, _expected: str
    ) -> None:
        await held()

    monkeypatch.setattr(storage, "_read_verified", read_verified)
    monkeypatch.setattr(storage, "_download_verified", download_verified)

    def slow_request() -> None:
        if slow_kind == "read":
            _helper_read(remote, slow)
        else:
            reads.run_async(lambda: remote.download_batch([(slow, tmp_path / "slow")]))

    slow_thread = threading.Thread(target=slow_request, daemon=True)
    readers, ended = _helper_readers(remote, [quick])
    try:
        slow_thread.start()
        assert slow_started.wait(10)
        readers[0].start()
        readers[0].join(5)
        quick_alone = dict(ended)
    finally:
        released.set()
    slow_thread.join(10)

    assert {digest: read for digest, (_results, read) in quick_alone.items()} == {
        quick: {quick: quick.encode()}
    }
    assert not slow_thread.is_alive()


@pytest.mark.parametrize("blocks", [False, True], ids=["awaits", "blocks-its-loop"])
def test_the_end_of_the_process_waits_for_no_stuck_s3_request(blocks: bool) -> None:
    """A loop of S3 requests (`storage._S3Loop`) runs a request that never ends: one that awaits,
    which its cancel ends, or one that blocks the loop for 4 s, which no cancel reaches. Its
    close, as the process ends, returns within 3 s either way: the first request cancelled, the
    second still running."""
    stuck = asyncio.Event()
    running = threading.Event()

    async def read_forever() -> None:
        running.set()
        if blocks:
            time.sleep(4)
        await stuck.wait()

    s3_loop = storage._S3Loop()
    reading = s3_loop.run(read_forever())
    assert running.wait(5)
    started = time.monotonic()
    s3_loop.close()
    elapsed = time.monotonic() - started
    left = (reading.cancelled(), reading.done())

    assert elapsed < 3, elapsed
    assert left == ((False, False) if blocks else (True, True))


async def test_a_listing_longer_than_one_hand_over_gives_every_hash_in_its_order(
    s3_remote: storage.S3Remote,
    aioboto3_s3_client: S3Client,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`iter_hashes` lists on the loop of S3 requests and hands the loop that iterates it the
    hashes 2 at a time: a listing of 5 gives all 5, in its order, and a consumer that takes one
    and closes the iteration gets that one, the listing closed with it."""
    monkeypatch.setattr(storage, "_HASHES_AT_ONCE", 2)
    expected = [f"{n:x}" * 16 for n in range(5)]
    for cache_hash in expected:
        await aioboto3_s3_client.put_object(
            Bucket=s3_remote.bucket,
            Key=keys.hash_to_key(s3_remote.prefix, cache_hash),
            Body=b"content",
        )

    listed = [cache_hash async for cache_hash in s3_remote.iter_hashes()]
    iterated = cast("AsyncGenerator[str]", s3_remote.iter_hashes())
    async with contextlib.aclosing(iterated) as hashes:
        first = await anext(hashes)

    assert listed == expected
    assert first == expected[0]


@pytest.mark.parametrize("ending", ["thread-refused", "after-the-process-ended"])
def test_an_s3_request_with_no_loop_to_run_on_is_a_remote_error_and_leaves_no_descriptor_open(
    moto_services: Mapping[str, str], monkeypatch: pytest.MonkeyPatch, ending: str
) -> None:
    """The system refuses the thread of the process's loop of S3 requests, or that loop ended as
    the process ends: an object read fails with a `RemoteError`, as a remote that cannot be
    reached does, which its callers handle (`status._object_bytes`, `run_cache`), and no
    descriptor of a loop that could not start stays open."""
    remote = _helper_s3(
        moto_services, monkeypatch, lambda: aiobotocore.credentials.AioCredentials("a", "b")
    )
    ended = None
    if ending == "after-the-process-ended":
        ended = storage._S3Loop()
        ended.close()
    monkeypatch.setattr(storage, "_s3_loop", ended)
    opened = sorted(os.listdir("/proc/self/fd"))

    def refusing(_thread: threading.Thread) -> None:
        raise RuntimeError("can't start new thread")

    if ending == "thread-refused":
        monkeypatch.setattr(threading.Thread, "start", refusing)
    with pytest.raises(exceptions.RemoteError) as failed:
        asyncio.run(remote.read_batch({"0" * 16: keys.BytesReading()}))

    assert sorted(os.listdir("/proc/self/fd")) == opened
    assert storage._s3_loop is ended
    assert "S3 requests" in str(failed.value)
