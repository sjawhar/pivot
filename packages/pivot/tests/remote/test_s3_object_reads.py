"""Pivot's S3 requests, each run on the process's one loop of them (`s3_loop`) whichever thread
or loop asks: the reads of objects it asks for on several threads at once, as
`object_answers.ObjectBytes` asks for the objects a child's records name by digest alone, and
every other call of a command, so each remote's one session resolves its credentials once. The
remote, profiles and project the other files of `tests/remote/` share are made here."""

from __future__ import annotations

import asyncio
import contextlib
import datetime
import fcntl
import functools
import gc
import getpass
import inspect
import io
import logging
import os
import pathlib
import signal
import sys
import threading
from typing import TYPE_CHECKING, cast, override

import aiobotocore.credentials
import aiobotocore.session
import pytest
import yaml

from pivot import exceptions, reads
from pivot.remote import keys, run_cache, s3_loop, storage
from pivot.storage import cache

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable, Coroutine, Iterator, Mapping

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


@pytest.mark.parametrize("profile", ["pivot-mfa", "pivot-source"], ids=["mfa-role", "keys"])
def test_a_session_asks_its_profiles_mfa_code_through_pivots_prompter(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, profile: str
) -> None:
    """A remote's botocore session takes Pivot's MFA prompter in its assume-role provider as
    its client opens (`s3_loop.prompt_through_pivot`), whether or not its profile asks a code
    (`s3_loop.asks_mfa`): a code is asked where Pivot shows a request's prompts, never by
    botocore's own `getpass` on the loop of S3 requests, which no Ctrl-C reaches."""
    _helper_profile(tmp_path, monkeypatch, _MFA_PROFILES, profile)
    session = aiobotocore.session.get_session()
    asks = s3_loop.asks_mfa(session)

    s3_loop.prompt_through_pivot(session, asks)

    provider = session.get_component("credential_provider").get_provider("assume-role")
    assert (asks, vars(provider)["_prompter"]) == (profile == "pivot-mfa", s3_loop._prompted)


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


def test_a_listing_whose_loop_of_s3_requests_ends_under_it_fails_with_a_remote_error(
    moto_services: Mapping[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """`list_hashes` runs on the loop of S3 requests, from a listing (a stand-in) that gave one
    hash and gives no more, when that loop ends (the process ends): the loop cancels the
    listing, which closes there, and the caller, which was not cancelled, fails with the
    `RemoteError` of S3 requests that ended, as a request asked for once they ended does, not
    with a `CancelledError` that would read as its own cancellation."""
    listing, closed = threading.Event(), threading.Event()

    async def listed(_remote: storage.S3Remote) -> AsyncGenerator[str]:
        try:
            yield "0" * 16
            listing.set()
            await asyncio.Event().wait()
        finally:
            closed.set()

    monkeypatch.setattr(storage.S3Remote, "_listed_hashes", listed)
    remote = _helper_s3(moto_services, monkeypatch)
    requests = s3_loop._S3Loop()
    monkeypatch.setattr(s3_loop, "_s3_loop", requests)
    ending = threading.Thread(target=lambda: listing.wait(10) and requests.close(), daemon=True)
    failed = list[BaseException]()

    ending.start()
    try:
        asyncio.run(remote.list_hashes())
    except BaseException as error:  # noqa: BLE001 - the row asserts which error it is
        failed.append(error)
    finally:
        ending.join(10)

    assert [(type(error).__name__, str(error)) for error in failed] == [
        ("RemoteError", "Pivot's S3 requests have ended: the process ends")
    ]
    assert closed.is_set()


def test_a_stopped_row_reads_work_that_fails_as_it_is_cancelled_leaves_no_error_unretrieved(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A run's row read stopped while its work runs (`run_cache._until_stopped`): the work,
    cancelled, ends with an error of its own (a cleanup that fails as it is cancelled). The
    read ends `RunStopped`, having taken that error, so once the work's task is collected
    asyncio logs no "Task exception was never retrieved"."""
    stop = threading.Event()

    async def work() -> None:
        stop.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            raise OSError("the cleanup failed") from None

    caplog.set_level(logging.ERROR, logger="asyncio")
    stopped = list[str]()
    try:
        asyncio.run(run_cache._until_stopped(work(), stop))
    except exceptions.RunStopped as error:
        stopped.append(str(error))
    gc.collect()

    assert stopped == ["stopped while reading a run-cache row from the remote"]
    assert [record.getMessage() for record in caplog.records if record.name == "asyncio"] == []


def test_a_request_whose_loop_of_s3_requests_cannot_start_fails_with_a_remote_error(
    moto_services: Mapping[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The system refuses the thread of the process's loop of S3 requests as the first request
    asks for that loop (`s3_loop._s3_loop_here`): the request fails with a `RemoteError` that
    names the refusal, as a remote that cannot be reached does, not with the thread's own
    `RuntimeError`."""
    remote = _helper_s3(
        moto_services, monkeypatch, lambda: aiobotocore.credentials.AioCredentials("a", "b")
    )
    monkeypatch.setattr(s3_loop, "_s3_loop", None)
    started = threading.Thread.start

    def refused(thread: threading.Thread) -> None:
        if thread.name == "pivot-s3":
            raise RuntimeError("can't start new thread")
        started(thread)

    monkeypatch.setattr(threading.Thread, "start", refused)
    failed = list[tuple[str, str]]()
    try:
        asyncio.run(remote.exists("0" * 16))
    except Exception as error:  # noqa: BLE001 - the row asserts which error it is
        failed.append((type(error).__name__, str(error)))

    assert failed == [
        (
            "RemoteError",
            "Pivot could not start the thread of its S3 requests: can't start new thread",
        )
    ]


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
    awaited on its caller's own loop, raises `RuntimeError`; with it, the same call opens its
    client on the thread of that loop alone (`pivot-s3`) and raises nothing else."""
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
    opened_on, raised = list[str](), list[str]()
    client = storage.S3Remote._client

    def recorded(self: storage.S3Remote) -> contextlib.AbstractAsyncContextManager[object]:
        opened_on.append(threading.current_thread().name)
        return client(self)

    monkeypatch.setattr(storage.S3Remote, "_client", recorded)
    try:
        asyncio.run(_helper_calls(lambda: method(remote, *arguments)))
    except Exception as error:  # noqa: BLE001 - the row asserts that none is raised
        raised.append(f"{type(error).__name__}: {error}")

    assert (sorted(set(opened_on)), raised) == (["pivot-s3"], []), opened_on


_ONE_STAGE = """\
from pivot import Pipeline, stage


@stage
def first(text: str) -> str:
    return text.upper()


with Pipeline("p") as pipeline:
    first(pipeline.input("in.txt", t=str))
"""


def _helper_one_stage_project(root: pathlib.Path, url: str) -> None:
    """A project at `root` whose one stage, p/first, reads `in.txt`, with one remote at `url`."""
    (root / "pipeline.py").write_text(_ONE_STAGE)
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "in.txt").write_text("hello\n")
    (root / ".pivot" / "config.yaml").write_text(yaml.safe_dump({"remotes": {"origin": url}}))


# The prompt botocore gives for the MFA device of `_MFA_ROLE`
_MFA_PROMPT = "Enter MFA code for arn:aws:iam::123456789012:mfa/pivot: "
