"""Pivot's S3 requests, each run on the process's one loop of them (`s3_loop`) whichever thread
or loop asks: the reads of objects it asks for on several threads at once, as
`object_answers.ObjectBytes` asks for the objects a child's records name by digest alone, and
every other call of a command, so each remote's one session resolves its credentials once;
a remote row read whose MFA code cannot be read, on every surface that reads one; what a run's
settle read of its remote, and a `pivot repro` that restores a stage from it, print on stderr;
and one Ctrl-C at the MFA prompt of a `pivot repro` whose two settles each read a row."""

from __future__ import annotations

import asyncio
import contextlib
import datetime
import errno
import fcntl
import functools
import getpass
import inspect
import io
import json
import logging
import os
import pathlib
import signal
import subprocess
import sys
import threading
from typing import TYPE_CHECKING, Any, cast, override

import aiobotocore.credentials
import aiobotocore.session
import pytest
import yaml

from pivot import api, cli, discovery, exceptions, reads, skip
from pivot.executor import settle
from pivot.remote import keys, run_cache, storage
from pivot.storage import cache
from tests import buckets, conftest, helpers

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable, Coroutine, Iterator, Mapping

    import click.testing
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


def _helper_profile(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, profiles: str, profile: str
) -> None:
    """The AWS config file `profiles`, `profile` the profile in use, with no shared credentials
    file and no keys in the environment."""
    config, shared = root / "config", root / "credentials"
    config.write_text(profiles)
    shared.write_text("")
    monkeypatch.setenv("AWS_CONFIG_FILE", str(config))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(shared))
    monkeypatch.setenv("AWS_PROFILE", profile)
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        monkeypatch.delenv(name, raising=False)


def _helper_counted_profile(root: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """An AWS profile whose credentials come from a `credential_process` that counts its runs:
    the file each run writes a line to."""
    script, runs = root / "credentials.py", root / "runs"
    script.write_text(_COUNTED_CREDENTIALS)
    _helper_profile(
        root,
        monkeypatch,
        f"[profile pivot-reads]\ncredential_process = {sys.executable} {script} {runs}\n",
        "pivot-reads",
    )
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
    """A row read in this process, then a row read and two object reads in a child it forks once
    that read ended: the child, which has no thread of the loop of S3 requests, makes a loop of
    its own, where the remote's session has the credentials this process resolved. The child
    ends with status 0 once its calls ended, 1 where one failed, and by `SIGALRM` after 60 s."""
    asyncio.run(_helper_calls(lambda: remote.get_run_cache_entry(_STAGE, _RUN_KEY)))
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
    calls of a push that repairs a row or a dry run that reads a listing, or a row read in this
    process and then calls in a child it forked), the process runs once for all of them."""
    runs = _helper_counted_profile(tmp_path, monkeypatch)
    command(_helper_s3(moto_services, monkeypatch))

    assert runs.read_text().splitlines() == ["run"]


def _helper_prefix_held(prefix: pathlib.Path) -> tuple[int, pathlib.Path]:
    """A descriptor of the lock a staging in the cache prefix directory `prefix` takes
    (`cache.staged_cache_file`), the one file a staging leaves there, taken exclusively, as
    another process sweeping that directory holds it (closing it lets the lock go); and that
    file."""
    with cache.staged_cache_file(prefix / ("0" * 14)):
        pass
    (lock,) = prefix.iterdir()
    fd = os.open(lock, os.O_RDWR)
    fcntl.flock(fd, fcntl.LOCK_EX)
    return fd, lock


def _helper_shared_lock_flagged(
    monkeypatch: pytest.MonkeyPatch,
    asking: threading.Event,
    granted: threading.Event | None = None,
) -> None:
    """Set `asking` as this process asks for a shared lock (`fcntl.flock`), as a download's
    staging does on its cache prefix (`cache.staged_cache_file`), and `granted` once it has it."""
    flock = fcntl.flock

    def flagged(fd: int, operation: int) -> None:
        if operation == fcntl.LOCK_SH:
            asking.set()
        flock(fd, operation)
        if operation == fcntl.LOCK_SH and granted is not None:
            granted.set()

    monkeypatch.setattr(fcntl, "flock", flagged)


@pytest.mark.parametrize(
    "waiting",
    [
        "a-read-for-its-object",
        "a-download-for-its-object",
        "a-download-for-its-cache-prefix-lock",
        "an-upload-for-its-file",
    ],
)
def test_a_request_waiting_for_its_bytes_holds_up_no_read_of_another_object(
    tmp_path: pathlib.Path,
    moto_services: Mapping[str, str],
    monkeypatch: pytest.MonkeyPatch,
    waiting: str,
) -> None:
    """Pivot makes two S3 requests at once, each asked on a thread of its own and both run on
    the one loop of S3 requests: one that waits while the test runs, and the read of another
    object, which ends at once. The first is a read, or a download as a pull makes
    (`download_batch`), whose object does not come from S3; a download that waits for the lock
    of its cache prefix, which another process (here this test) holds as it sweeps it; or an
    upload (`upload_file`) whose read of its local file does not end."""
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

    class HeldFile(io.BytesIO):
        @override
        def read(self, size: int | None = -1, /) -> bytes:
            slow_started.set()
            released.wait(10)
            return super().read(size)

    @contextlib.contextmanager
    def held_upload(_source: object) -> Iterator[keys.UploadSource]:
        yield keys.UploadSource(HeldFile(b"VALUE"), 5, "the local file")

    monkeypatch.setattr(storage, "_read_verified", read_verified)
    monkeypatch.setattr(storage, "_download_verified", download_verified)
    monkeypatch.setattr(keys, "open_upload", held_upload)
    prefix_lock = None
    if waiting == "a-download-for-its-cache-prefix-lock":
        prefix_lock = _helper_prefix_held(tmp_path)
        _helper_shared_lock_flagged(monkeypatch, slow_started)

    def slow_request() -> None:
        if waiting == "a-read-for-its-object":
            _helper_read(remote, slow)
        elif waiting == "an-upload-for-its-file":
            reads.run_async(
                lambda: _helper_calls(lambda: remote.upload_file(tmp_path / "slow", slow))
            )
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
        if prefix_lock is not None:
            os.close(prefix_lock[0])
    slow_thread.join(10)

    assert {digest: read for digest, (_results, read) in quick_alone.items()} == {
        quick: {quick: quick.encode()}
    }
    assert not slow_thread.is_alive()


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


# An assume-role profile that asks an MFA code, over the profile `pivot-source`.
_MFA_ROLE = """\
[profile pivot-mfa]
role_arn = arn:aws:iam::123456789012:role/pivot
source_profile = pivot-source
mfa_serial = arn:aws:iam::123456789012:mfa/pivot
"""
# `_MFA_ROLE` with its source profile's keys in the config.
_MFA_PROFILES = (
    "[profile pivot-source]\naws_access_key_id = a\naws_secret_access_key = b\n" + _MFA_ROLE
)


@pytest.mark.parametrize("profile", ["credential-process", "mfa-over-a-credential-process"])
def test_concurrent_first_calls_of_one_remote_resolve_its_credentials_once(
    tmp_path: pathlib.Path,
    moto_services: Mapping[str, str],
    monkeypatch: pytest.MonkeyPatch,
    profile: str,
) -> None:
    """Four callers, each on a thread and event loop of its own, make the first calls of one S3
    remote at once, as a push's concurrent tasks make them. The profile's credentials come from
    a `credential_process` that counts its runs, or from an assume-role profile that asks an MFA
    code (`getpass.getpass`, here a stand-in) over a source profile whose keys come from that
    process, where clients opened at once would fail with botocore's `InfiniteLoopConfigError`.
    Each call opens its client, and its session resolves its credentials once for all four (one
    run, and one prompt), though aiobotocore keeps them only once a resolution returned. Each
    caller gets 15 s."""
    if profile == "credential-process":
        runs = _helper_counted_profile(tmp_path, monkeypatch)
    else:
        script, runs = tmp_path / "credentials.py", tmp_path / "runs"
        script.write_text(_COUNTED_CREDENTIALS)
        _helper_profile(
            tmp_path,
            monkeypatch,
            f"[profile pivot-source]\ncredential_process = {sys.executable} {script} {runs}\n"
            + _MFA_ROLE,
            "pivot-mfa",
        )
    prompts = list[str]()

    def prompter(prompt: str) -> str:
        prompts.append(prompt)
        return "123456"

    monkeypatch.setattr(getpass, "getpass", prompter)
    remote = _helper_s3(moto_services, monkeypatch)
    together = threading.Barrier(4)

    def calls() -> None:
        together.wait(10)
        try:
            asyncio.run(remote.object_sizes(["0" * 16]))
        except exceptions.RemoteError as error:
            failed.append(str(error))

    failed = list[str]()
    callers = [threading.Thread(target=calls, daemon=True) for _ in range(4)]
    for thread in callers:
        thread.start()
    for thread in callers:
        thread.join(15)
    resolved = (len(runs.read_text().splitlines()), len(prompts))

    assert ([thread.is_alive() for thread in callers], failed) == ([False] * 4, [])
    assert resolved == (1, 0 if profile == "credential-process" else 1)


def test_a_cancelled_download_ends_before_its_callers_cancellation_goes_on(
    tmp_path: pathlib.Path, moto_services: Mapping[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pull's download (`download_batch`) waits for an object that does not come, and its
    caller is cancelled, as Ctrl-C cancels a command's tasks. Cancelled on the loop of S3
    requests, the download takes 0.5 s to end (here a stand-in that waits), then its staged file
    is removed: the caller's cancellation goes on only once the download ended, so nothing it
    does comes after the caller's cleanup."""
    remote = _helper_s3(
        moto_services, monkeypatch, lambda: aiobotocore.credentials.AioCredentials("a", "b")
    )
    staged = list[pathlib.Path]()
    waiting, ended = threading.Event(), threading.Event()

    async def download_verified(
        _s3: object, _bucket: str, _key: str, dest: pathlib.Path, _expected: str
    ) -> None:
        staged.append(dest)
        waiting.set()
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0.5)
            ended.set()

    monkeypatch.setattr(storage, "_download_verified", download_verified)
    digest = "0" * 16

    async def cancelled() -> tuple[bool, bool]:
        download = asyncio.create_task(
            remote.download_batch([(digest, tmp_path / "cache" / digest[:2] / digest[2:])])
        )
        assert await asyncio.to_thread(waiting.wait, 10)
        download.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await download
        return ended.is_set(), staged[0].exists()

    assert asyncio.run(cancelled()) == (True, False)


def test_a_download_cancelled_while_it_waits_for_its_cache_prefix_lock_leaves_nothing_behind(
    tmp_path: pathlib.Path, moto_services: Mapping[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pull's download (`download_batch`) waits for the lock of its cache prefix, which another
    process (here this test) holds as it sweeps it, and its caller is cancelled. Its staging,
    on a thread of its own, goes on until the lock is let go 0.5 s later: the cancelled download
    ends only once it let its staging go, so neither a staged file nor a hold of the lock is
    left behind it."""
    remote = _helper_s3(
        moto_services, monkeypatch, lambda: aiobotocore.credentials.AioCredentials("a", "b")
    )
    held, lock = _helper_prefix_held(tmp_path)
    asking, granted = threading.Event(), threading.Event()
    _helper_shared_lock_flagged(monkeypatch, asking, granted)
    letting_go = threading.Timer(0.5, os.close, (held,))

    async def cancelled() -> None:
        download = asyncio.create_task(remote.download_batch([("0" * 16, tmp_path / "object")]))
        assert await asyncio.to_thread(asking.wait, 10)
        download.cancel()
        letting_go.start()
        with contextlib.suppress(asyncio.CancelledError):
            await download

    asyncio.run(cancelled())
    letting_go.join(5)
    assert granted.wait(5)
    probe = os.open(lock, os.O_RDWR)
    try:
        fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
        still_held = False
    except BlockingIOError:
        still_held = True
    finally:
        os.close(probe)
    left = sorted(set(os.listdir(tmp_path)) - {lock.name})

    assert (still_held, left) == (False, [])


def test_a_download_cancelled_mid_write_finishes_its_write_before_its_file_is_closed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A download (`storage._download_verified`) writes a chunk of its object to its file, which
    takes it slowly (here a FIFO whose reader starts reading 0.5 s later), and its task is
    cancelled meanwhile. The write runs on a thread of its own; the download's cancellation goes
    on only once that write ended, so the descriptor its `finally` closes is one no write still
    uses, whose number a later open could take, and that file get the write."""
    fifo = tmp_path / "object"
    os.mkfifo(fifo)
    reader = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
    chunk = b"x" * (4 * 65536)
    events = list[str]()
    writing = threading.Event()
    write, close = os.write, os.close

    def to_the_object(fd: int) -> bool:
        try:
            return os.readlink(f"/proc/self/fd/{fd}") == str(fifo)
        except OSError:
            return False

    def writes(fd: int, data: bytes) -> int:
        if not to_the_object(fd):
            return write(fd, data)
        writing.set()
        try:
            return write(fd, data)
        finally:
            events.append("written")

    def closes(fd: int) -> None:
        if to_the_object(fd):
            events.append("closed")
        close(fd)

    class Body:
        def __init__(self) -> None:
            self._chunks: list[bytes] = [chunk]

        async def read(self, _size: int) -> bytes:
            return self._chunks.pop() if self._chunks else b""

        def close(self) -> None:
            pass

    async def get_object(_s3: object, _bucket: str, _key: str) -> object:
        return {"Body": Body()}

    def drain() -> None:
        os.set_blocking(reader, True)
        while os.read(reader, 65536):
            pass

    monkeypatch.setattr(storage, "_get_object", get_object)
    monkeypatch.setattr(os, "write", writes)
    monkeypatch.setattr(os, "close", closes)

    async def cancelled() -> None:
        download = asyncio.create_task(
            storage._download_verified(cast("S3Client", object()), "bucket", "key", fifo, "0" * 16)
        )
        assert await asyncio.to_thread(writing.wait, 10)
        download.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await download
        events.append("cancelled")

    draining = threading.Timer(0.5, drain)
    draining.start()
    try:
        asyncio.run(cancelled())
    finally:
        draining.join(10)
        close(reader)

    assert events == ["written", "closed", "cancelled"]


def test_a_listings_consumer_cancelled_during_a_hand_over_ends_cancelled_with_the_listing_closed(
    moto_services: Mapping[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A consumer of `iter_hashes` is cancelled while the loop of S3 requests gathers the next
    hashes for it, from a listing (a stand-in) that gave one and gives no more. The listing,
    cancelled there, takes 0.2 s to close (as a client's close does): the consumer ends cancelled
    once it closed, not with an error of a listing closed while it still runs."""
    listing, closed = threading.Event(), threading.Event()

    async def listed(_remote: storage.S3Remote) -> AsyncGenerator[str]:
        try:
            yield "0" * 16
            listing.set()
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0.2)
            closed.set()

    monkeypatch.setattr(storage.S3Remote, "_listed_hashes", listed)
    remote = _helper_s3(moto_services, monkeypatch)

    async def consume() -> None:
        async for _ in remote.iter_hashes():
            pass

    async def cancelled() -> asyncio.Task[None]:
        consumer = asyncio.create_task(consume())
        assert await asyncio.to_thread(listing.wait, 10)
        consumer.cancel()
        await asyncio.wait([consumer])
        return consumer

    consumer = asyncio.run(cancelled())

    assert (consumer.cancelled(), closed.is_set()) == (True, True)


_CLIENT_CALLS: dict[str, Callable[[pathlib.Path], tuple[object, ...]]] = {
    "exists": lambda _root: ("0" * 16,),
    "bulk_exists": lambda _root: (["0" * 16],),
    "bulk_readable": lambda _root: (["0" * 16],),
    "object_sizes": lambda _root: (["0" * 16],),
    "upload_file": lambda root: (root / "source", "0" * 16),
    "download_file": lambda root: ("0" * 16, root / "downloaded"),
    "upload_batch": lambda _root: ([(b"VALUE", "0" * 16)],),
    "download_batch": lambda root: ([("0" * 16, root / "batch")],),
    "read_batch": lambda _root: ({"0" * 16: keys.BytesReading()},),
    "put_run_cache_entry": lambda _root: (_STAGE, _RUN_KEY, b"{}"),
    "get_run_cache_entry": lambda _root: (_STAGE, _RUN_KEY),
    "replace_run_cache_entry": lambda _root: (_STAGE, _RUN_KEY, b"{}", '"0"'),
}


@pytest.mark.parametrize("name", list(_CLIENT_CALLS))
def test_an_s3_method_opens_its_client_only_on_the_loop_of_s3_requests(
    tmp_path: pathlib.Path,
    moto_services: Mapping[str, str],
    monkeypatch: pytest.MonkeyPatch,
    name: str,
) -> None:
    """An `S3Remote` method that opens a client is an `_s3_client_method`, as a client opens
    only on the loop of S3 requests (`S3Remote._client`): the method without its decorator,
    awaited on its caller's own loop, raises `RuntimeError`, so one that lacks the decorator
    fails every row that calls it; with it, the same call runs."""
    remote = _helper_s3(
        moto_services, monkeypatch, lambda: aiobotocore.credentials.AioCredentials("a", "b")
    )
    method = cast(
        "Callable[..., Coroutine[object, object, object]]", getattr(storage.S3Remote, name)
    )
    (tmp_path / "source").write_bytes(b"VALUE")
    arguments = _CLIENT_CALLS[name](tmp_path)

    with pytest.raises(RuntimeError, match="off the loop of S3 requests"):
        asyncio.run(inspect.unwrap(method)(remote, *arguments))
    asyncio.run(_helper_calls(lambda: method(remote, *arguments)))


_ONE_STAGE = """\
from pivot import Pipeline, stage


@stage
def first(text: str) -> str:
    return text.upper()


with Pipeline("p") as pipeline:
    first(pipeline.input("in.txt", t=str))
"""


type _Decided = tuple[object, object, list[str]]
"""p/first's outcome and reason on a surface, and each line it gives naming a remote row's miss."""


def _helper_missed(lines: list[str]) -> list[str]:
    """Each of `lines` that names a remote row's miss."""
    return [line for line in lines if "remote run cache miss" in line]


def _helper_status(
    runner: click.testing.CliRunner, _root: pathlib.Path, _caplog: pytest.LogCaptureFixture
) -> _Decided:
    """`pivot status --remote-run-cache --json`, its miss lines on its stderr."""
    result = runner.invoke(cli.cli, ["status", "--remote-run-cache", "--json"])
    assert result.exit_code == 0, result.output
    rows = json.loads(result.stdout)["stages"]
    (row,) = [row for row in rows if row["name"] == "p/first"]
    return row["outcome"], row["reason"], _helper_missed(result.stderr.splitlines())


def _helper_dry_run(
    runner: click.testing.CliRunner, _root: pathlib.Path, _caplog: pytest.LogCaptureFixture
) -> _Decided:
    """`pivot repro --dry-run --remote-run-cache --json`, its miss lines on its stderr."""
    result = runner.invoke(cli.cli, ["repro", "--dry-run", "--remote-run-cache", "--json"])
    assert result.exit_code == 0, result.output
    row = json.loads(result.stdout)["stages"]["p/first"]
    return row["outcome"], row["reason"], _helper_missed(result.stderr.splitlines())


def _helper_stage_decisions(
    _runner: click.testing.CliRunner, root: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> _Decided:
    """`pivot.api.stage_decisions(remote_run_cache=True)`, its miss lines logged."""
    pipeline = discovery.discover_pipeline(root)
    assert pipeline is not None
    rows = api.stage_decisions(pipeline, remote_run_cache=True)
    (row,) = [row for row in rows if row["stage"] == "p/first"]
    logged = [record.getMessage() for record in caplog.records]
    return row["outcome"], row["reason"], _helper_missed(logged)


def _helper_repro(
    runner: click.testing.CliRunner, _root: pathlib.Path, _caplog: pytest.LogCaptureFixture
) -> _Decided:
    """`pivot repro --remote-run-cache --json`, which exits 0 once the stage ran, in a worker
    process, its miss lines on its stderr."""
    result = runner.invoke(cli.cli, ["repro", "--remote-run-cache", "--json"])
    assert result.exit_code == 0, result.output
    event = helpers.completed_stages(result.stdout)["p/first"]
    return event["outcome"], event["reason"], _helper_missed(result.stderr.splitlines())


@pytest.mark.filterwarnings("ignore::getpass.GetPassWarning")
@pytest.mark.parametrize(
    "decided",
    [
        pytest.param(_helper_status, id="status"),
        pytest.param(_helper_dry_run, id="dry-run"),
        pytest.param(_helper_stage_decisions, id="stage-decisions"),
        pytest.param(_helper_repro, id="repro"),
    ],
)
def test_an_mfa_code_unreadable_at_the_end_of_input_is_a_row_miss_that_names_its_cause(
    tmp_path: pathlib.Path,
    moto_services: Mapping[str, str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    runner: click.testing.CliRunner,
    decided: Callable[[click.testing.CliRunner, pathlib.Path, pytest.LogCaptureFixture], _Decided],
) -> None:
    """A remote row read whose profile asks an MFA code that `getpass` cannot read (no
    terminal, stdin at the end of its input) fails as a read of the remote row: the stage is a
    miss that runs, not a failed stage, in `pivot status`, the dry run, `stage_decisions` and
    `pivot repro`, which exits 0 with the stage run. The reason, and the one line each gives
    the miss, name the cause, `getpass`'s `EOFError`, whose own text is empty."""
    (tmp_path / "aws").mkdir()
    _helper_profile(tmp_path / "aws", monkeypatch, _MFA_PROFILES, "pivot-mfa")
    remote = _helper_s3(moto_services, monkeypatch)
    _helper_without_terminal(monkeypatch)
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _helper_one_stage_project(root, remote.url)
        outcome, reason, missed = decided(runner, root, caplog)
    cause = f"Cannot set up S3 access for {remote.url}: EOFError"

    assert (outcome, reason) == ("run", f"No previous run; remote run cache: {cause}")
    assert [line.endswith(f": {cause}. The stage runs.") for line in missed] == [True], missed


def _helper_without_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    """No controlling terminal (`/dev/tty` cannot be opened) and stdin at the end of its input,
    so `getpass` reads no code."""
    opened = os.open

    def without_tty(
        path: str | bytes | os.PathLike[str], flags: int, *args: Any, **kwargs: Any
    ) -> int:
        if path == "/dev/tty":
            raise OSError(errno.ENXIO, "No controlling terminal")
        return opened(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", without_tty)
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))


# The prompt botocore gives for the MFA device of `_MFA_ROLE`
_MFA_PROMPT = "Enter MFA code for arn:aws:iam::123456789012:mfa/pivot: "


@pytest.mark.filterwarnings("ignore::getpass.GetPassWarning")
@pytest.mark.parametrize("arguments", [["--json"], []], ids=["json", "human"])
def test_a_repro_whose_mfa_code_is_unreadable_prints_only_its_miss_line_after_the_prompt(
    tmp_path: pathlib.Path,
    moto_services: Mapping[str, str],
    monkeypatch: pytest.MonkeyPatch,
    runner: click.testing.CliRunner,
    arguments: list[str],
) -> None:
    """`pivot repro --remote-run-cache`, in its JSON and its human form, reads its stage's row
    through a profile whose MFA code `getpass` cannot read (no terminal, stdin at the end of its
    input). After the prompt its stderr holds the one line that names the miss, and in the
    human form the run's summary: no record of a library, at any level, the warning aiobotocore
    logs for the failed refresh among them, as a stage's worker process sends none to stderr."""
    (tmp_path / "aws").mkdir()
    _helper_profile(tmp_path / "aws", monkeypatch, _MFA_PROFILES, "pivot-mfa")
    remote = _helper_s3(moto_services, monkeypatch)
    _helper_without_terminal(monkeypatch)
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _helper_one_stage_project(root, remote.url)
        result = runner.invoke(cli.cli, ["repro", "--remote-run-cache", *arguments])
    _, prompt, after = result.stderr.partition(_MFA_PROMPT)
    shown = [line for line in after.splitlines() if line]
    cause = f"Cannot set up S3 access for {remote.url}: EOFError"

    assert (result.exit_code, prompt) == (0, _MFA_PROMPT), result.output
    assert [line.endswith(f": {cause}. The stage runs.") for line in shown[:1]] == [True], shown
    assert [
        line.startswith("Summary: 1 ran, 0 cached, 0 blocked, 0 failed") for line in shown[1:]
    ] == ([] if arguments else [True]), shown


@pytest.mark.filterwarnings("ignore::getpass.GetPassWarning")
@pytest.mark.parametrize("command", [["status"], ["repro", "--dry-run"]], ids=["status", "dry-run"])
def test_a_prediction_whose_mfa_code_is_unreadable_logs_its_failed_refresh_as_it_happened(
    tmp_path: pathlib.Path,
    moto_services: Mapping[str, str],
    monkeypatch: pytest.MonkeyPatch,
    runner: click.testing.CliRunner,
    command: list[str],
) -> None:
    """`pivot status` and the dry run read the stage's row in their own process, so the warning
    aiobotocore logs for a refresh whose MFA code `getpass` cannot read shows on stderr with its
    traceback: the errors that left no code, and none of the check `reads.run_async` makes for a
    running event loop, which the read's errors do not come from."""
    (tmp_path / "aws").mkdir()
    _helper_profile(tmp_path / "aws", monkeypatch, _MFA_PROFILES, "pivot-mfa")
    remote = _helper_s3(moto_services, monkeypatch)
    _helper_without_terminal(monkeypatch)
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _helper_one_stage_project(root, remote.url)
        result = runner.invoke(cli.cli, [*command, "--remote-run-cache", "--json"])

    assert result.exit_code == 0, result.output
    assert "Refreshing temporary credentials failed" in result.stderr, result.stderr
    assert "no running event loop" not in result.stderr, result.stderr


def _helper_one_stage_project(root: pathlib.Path, url: str) -> None:
    """A project at `root` whose one stage, p/first, reads `in.txt`, with one remote at `url`."""
    (root / "pipeline.py").write_text(_ONE_STAGE)
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "in.txt").write_text("hello\n")
    (root / ".pivot" / "config.yaml").write_text(yaml.safe_dump({"remotes": {"origin": url}}))


def _helper_settle_read(
    url: str, root: pathlib.Path, _runner: click.testing.CliRunner, verbose: bool
) -> None:
    """A run's settle reads p/first's row on the remote at `url` in Pivot's own process
    (`settle._RemoteRows`), under the stderr handler a command sets up (`cli._setup_logging`)."""
    stage = skip.DecisionStage(
        name="p/first",
        fingerprint={},
        params_instance=None,
        overrides=None,
        deps={},
        outs=[],
        incremental=False,
        unsafe_fingerprint=False,
        instance_of=None,
    )
    logger = logging.getLogger()
    level = logger.level
    try:
        cli._setup_logging(verbose=verbose, quiet=False)
        rows = settle._RemoteRows(
            run_cache.RemoteRef("origin", url), threading.Event(), root / "objects", None
        )
        found, _ = rows.row(stage, "0" * 64)
    finally:
        logger.setLevel(level)
    assert isinstance(found, run_cache.RowMiss), found
    assert found.kind == "no_row", found


def _helper_status_read(
    url: str, root: pathlib.Path, runner: click.testing.CliRunner, verbose: bool
) -> None:
    """`pivot status --remote-run-cache` reads p/first's row on the remote at `url`, in a
    project under `root`."""
    with conftest.isolated_pivot_dir(runner, root) as project:
        _helper_one_stage_project(project, url)
        arguments = ["--verbose"] if verbose else []
        result = runner.invoke(cli.cli, [*arguments, "status", "--remote-run-cache", "--json"])
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize(
    ("read", "profile", "verbose", "libraries_shown"),
    [
        pytest.param(_helper_settle_read, "pivot-mfa", False, False, id="settle-mfa"),
        pytest.param(_helper_settle_read, "pivot-mfa", True, False, id="settle-mfa-verbose"),
        pytest.param(_helper_settle_read, "pivot-source", False, False, id="settle-keys"),
        pytest.param(_helper_settle_read, "pivot-source", True, False, id="settle-keys-verbose"),
        pytest.param(_helper_status_read, "pivot-source", False, True, id="status-keys"),
    ],
)
def test_a_runs_settle_read_of_its_remote_shows_no_library_line(
    tmp_path: pathlib.Path,
    moto_services: Mapping[str, str],
    monkeypatch: pytest.MonkeyPatch,
    runner: click.testing.CliRunner,
    read: Callable[[str, pathlib.Path, click.testing.CliRunner, bool], None],
    profile: str,
    verbose: bool,
    libraries_shown: bool,
) -> None:
    """A run's settle reads its stage's row on the remote in Pivot's own process, its MFA
    prompt answered or its profile's keys in the config: no record of a library, at any level,
    reaches the stderr handler a command sets up, at the default level or with `--verbose`, as
    a stage's worker process sends none to stderr. Pivot's own records still reach it.
    `pivot status --remote-run-cache`, whose read is no run's, still shows the libraries'
    lines, a WARNING and those below it."""
    (tmp_path / "aws").mkdir()
    _helper_profile(tmp_path / "aws", monkeypatch, _MFA_PROFILES, profile)
    url = _helper_s3(moto_services, monkeypatch).url
    shown = list[tuple[str, int, str]]()

    def answered(_prompt: str) -> str:
        return "123456"

    def recorded(_handler: logging.Handler, record: logging.LogRecord) -> None:
        shown.append((record.name, record.levelno, record.getMessage()))

    monkeypatch.setattr(getpass, "getpass", answered)
    resolve = aiobotocore.session.AioSession.get_credentials

    async def logging_as_it_resolves(session: aiobotocore.session.AioSession) -> object:
        logging.getLogger("botocore.pivot_row").warning("a library's warning")
        logging.getLogger("pivot.pivot_row").warning("Pivot's own line")
        return await resolve(session)

    monkeypatch.setattr(cli._StderrHandler, "emit", recorded)
    monkeypatch.setattr(aiobotocore.session.AioSession, "get_credentials", logging_as_it_resolves)
    monkeypatch.setattr(logging.getLogger(), "handlers", [])

    read(url, tmp_path, runner, verbose)
    libraries = [entry for entry in shown if entry[0].partition(".")[0] != "pivot"]
    warned = ("botocore.pivot_row", logging.WARNING, "a library's warning") in libraries

    assert ("pivot.pivot_row", logging.WARNING, "Pivot's own line") in shown, shown
    assert (warned, any(level < logging.WARNING for _, level, _ in libraries)) == (
        libraries_shown,
        libraries_shown,
    ), libraries
    assert libraries_shown or not libraries, libraries


# The packages Pivot's S3 requests log through
_S3_LIBRARIES = frozenset(
    {"aioboto3", "aiobotocore", "aiohttp", "boto3", "botocore", "s3transfer", "urllib3"}
)


def _helper_written(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, int, str]]:
    """Each record the stderr handler a command sets up (`cli._setup_logging`) writes from now
    on, by logger, level and message; each is still written to stderr."""
    written = list[tuple[str, int, str]]()

    def recorded(handler: cli._StderrHandler, record: logging.LogRecord) -> None:
        written.append((record.name, record.levelno, record.getMessage()))
        logging.StreamHandler.emit(handler, record)

    monkeypatch.setattr(cli._StderrHandler, "emit", recorded)
    return written


def _helper_libraries(written: list[tuple[str, int, str]]) -> set[tuple[str, int, str]]:
    """The records of a library, a logger outside `pivot`, among `written`, which it empties."""
    libraries = {entry for entry in written if entry[0].partition(".")[0] != "pivot"}
    written.clear()
    return libraries


@pytest.mark.parametrize("options", [[], ["--verbose"]], ids=["default", "verbose"])
def test_a_repro_that_restores_its_stage_from_the_remote_run_cache_prints_pivots_lines_only(
    tmp_path: pathlib.Path,
    moto_services: Mapping[str, str],
    monkeypatch: pytest.MonkeyPatch,
    runner: click.testing.CliRunner,
    options: list[str],
) -> None:
    """`pivot repro --remote-run-cache`, at the default level and with `--verbose`, in a clone
    whose one stage restores only from the row another clone pushed, with plain keys in the
    environment and no MFA profile: the stage is restored from the remote row, and its stderr
    holds no library line that the same command prints where it reads no row (run again once
    the stage is restored): none at the default level, and with `--verbose` only those of
    opening the remote, which `main` prints too. So the read adds Pivot's own lines only, as on
    `main`, whose run read the row in a worker process. `pivot status --remote-run-cache` with
    the same options, in a third clone, reads the row in its own process as on `main`, so the
    INFO lines of the libraries that read it still show on its stderr."""
    bucket = buckets.reached_s3_bucket(moto_services["s3"], monkeypatch)
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _helper_one_stage_project(root, bucket.remote.url)
        for command in (["repro"], ["push", "--remote-run-cache"]):
            pushed = runner.invoke(cli.cli, command)
            assert pushed.exit_code == 0, pushed.output
    written = _helper_written(monkeypatch)
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _helper_one_stage_project(root, bucket.remote.url)
        restored = runner.invoke(cli.cli, [*options, "repro", "--remote-run-cache", "--json"])
        restoring = _helper_libraries(written)
        again = runner.invoke(cli.cli, [*options, "repro", "--remote-run-cache", "--json"])
        reading_none = _helper_libraries(written)
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _helper_one_stage_project(root, bucket.remote.url)
        status = runner.invoke(cli.cli, [*options, "status", "--remote-run-cache", "--json"])
    shown = {
        message
        for name, level, message in _helper_libraries(written)
        if name.partition(".")[0] in _S3_LIBRARIES and level == logging.INFO
    }

    assert [run.exit_code for run in (restored, again, status)] == [0, 0, 0], (
        restored.output + again.output + status.output
    )
    events = [helpers.completed_stages(run.stdout)["p/first"] for run in (restored, again)]
    assert [event["outcome"] for event in events] == ["run_cache", "skip"], events
    assert events[0]["reason"] == "remote run cache", events
    assert sorted(restoring - reading_none) == [], restored.stderr
    assert [line for line in restored.stderr.splitlines() if line in shown] == [], restored.stderr
    assert "Found credentials in environment variables." in shown, status.stderr
    assert [message for message in shown if message not in status.stderr] == [], status.stderr


_TWO_STAGES = """\
from pivot import Pipeline, stage


@stage
def first(text: str) -> str:
    return text.upper()


@stage
def second(text: str) -> str:
    return text.lower()


with Pipeline("p") as pipeline:
    text = pipeline.input("in.txt", t=str)
    first(text)
    second(text)
"""


def _helper_two_stage_project(root: pathlib.Path, url: str) -> None:
    """A project at `root` whose two stages, p/first and p/second, each read `in.txt` alone,
    with one remote at `url` and two workers, so a run settles both stages at once."""
    (root / "pipeline.py").write_text(_TWO_STAGES)
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "in.txt").write_text("hello\n")
    (root / ".pivot" / "config.yaml").write_text(
        yaml.safe_dump({"remotes": {"origin": url}, "core": {"max_workers": 2}})
    )


# The program a `pivot repro` subprocess runs: Pivot's CLI, in a session with no terminal, so a
# run's prompt reads through `getpass`, which here writes each prompt to stderr, as `getpass` does
# with no terminal, and adds the name of the thread that reads it to the file `asked`. The user
# presses no key, so each prompt reads on, and presses Ctrl-C once, 2 s into the first prompt, as
# a SIGINT to the process: by then the run's other settle has started its own row read.
_INTERRUPTED_PROMPT = """\
import getpass
import os
import signal
import sys
import threading
import time

from pivot import cli

shown = []


def interrupted(prompt="Password: ", stream=None):
    shown.append(threading.current_thread().name)
    with open({asked!r}, "a") as asked:
        asked.write(shown[-1] + "\\n")
    sys.stderr.write(prompt)
    sys.stderr.flush()
    if len(shown) == 1:
        time.sleep(2)
        os.kill(os.getpid(), signal.SIGINT)
    while True:
        time.sleep(60)


getpass.getpass = interrupted
cli._console_main()
"""
# The seconds `pivot repro` has, from its start, to end after the Ctrl-C at its prompt
_BOUND = 60


def _helper_interrupted_repro(
    root: pathlib.Path, scratch: pathlib.Path, arguments: list[str]
) -> tuple[int | None, list[str], str, str]:
    """`pivot repro --remote-run-cache` with `arguments` in `root`, in a session of its own, its
    `getpass` that of `_INTERRUPTED_PROMPT`, with the AWS profile `pivot-mfa`: its exit code,
    `None` where it still ran `_BOUND` seconds after it started and was killed with its process
    group; the thread each prompt showed on, in order; and its stdout and stderr."""
    asked, out, err = scratch / "asked", scratch / "repro.out", scratch / "repro.err"
    program = _INTERRUPTED_PROMPT.format(asked=str(asked))
    home = scratch / "home"
    home.mkdir()
    with out.open("wb") as stdout, err.open("wb") as stderr:
        proc = subprocess.Popen(
            [sys.executable, "-P", "-c", program, "repro", "--remote-run-cache", *arguments],
            cwd=root,
            env=helpers.cli_env(home, AWS_PROFILE="pivot-mfa"),
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
        )
    try:
        ended = proc.wait(timeout=_BOUND)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        ended = None
    shown = asked.read_text().splitlines() if asked.exists() else []
    return ended, shown, out.read_text(errors="replace"), err.read_text(errors="replace")


@pytest.mark.parametrize(
    ("arguments", "cancelled"),
    [pytest.param(["--json"], [], id="json"), pytest.param([], ["Cancelled."], id="human")],
)
def test_one_ctrl_c_at_a_runs_mfa_prompt_ends_both_its_settles_with_no_other_prompt(
    tmp_path: pathlib.Path,
    moto_services: Mapping[str, str],
    monkeypatch: pytest.MonkeyPatch,
    runner: click.testing.CliRunner,
    arguments: list[str],
    cancelled: list[str],
) -> None:
    """`pivot repro --remote-run-cache`, run as the CLI in a process and session of its own, in
    a project whose two independent stages each restore only from the row another clone pushed,
    through a profile that assumes its role with an MFA code: the run settles both stages at
    once, and each settle's row read opens its own session, which asks its own code. The first
    prompt reads on the run's prompt thread, and one Ctrl-C, which reaches the main thread, ends
    the run within the bound with no other prompt shown: exit 0, `Cancelled.` in the human form,
    no stage run, and after the prompt no traceback and no line that says a stage runs."""
    bucket = buckets.reached_s3_bucket(moto_services["s3"], monkeypatch)
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _helper_two_stage_project(root, bucket.remote.url)
        for command in (["repro"], ["push", "--remote-run-cache"]):
            pushed = runner.invoke(cli.cli, command)
            assert pushed.exit_code == 0, pushed.output
    rows = bucket.client.list_objects_v2(Bucket=bucket.name, Prefix="cache/ac/p/")
    assert len(rows["Contents"]) == 2, rows
    (tmp_path / "aws").mkdir()
    _helper_profile(tmp_path / "aws", monkeypatch, _MFA_PROFILES, "pivot-mfa")
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _helper_two_stage_project(root, bucket.remote.url)
        ended, shown, stdout, stderr = _helper_interrupted_repro(root, tmp_path, arguments)
        outputs = [str(path.relative_to(root)) for path in (root / "data" / "p").rglob("*")]
    events = [json.loads(line) for line in stdout.splitlines() if line.startswith("{")]
    ran = [event["stage"] for event in events if event.get("status") == "ran"]
    _, prompt, after = stderr.partition(_MFA_PROMPT)
    claims = [line for line in after.splitlines() if "Traceback" in line or "runs." in line]

    assert ended is not None, (
        f"`pivot repro` still ran {_BOUND} s after it started and was killed; its prompts "
        + f"showed on {shown}:\n{stderr}"
    )
    assert (ended, shown, prompt) == (0, ["pivot-mfa-prompt"], _MFA_PROMPT), stderr
    assert claims == [], stderr
    assert [line for line in stdout.splitlines() if line == "Cancelled."] == cancelled, stdout
    assert (ran, outputs) == ([], []), stdout
