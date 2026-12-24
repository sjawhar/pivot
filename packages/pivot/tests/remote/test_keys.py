from __future__ import annotations

import asyncio
import contextlib
import contextvars
import errno
import os
import threading
import time
from typing import TYPE_CHECKING, cast

import pytest
import xxhash
from gcloud.aio import storage as gcloud_storage

from pivot import exceptions
from pivot.remote import gcs, keys, storage
from pivot.storage import cache, lock
from tests.remote import test_gcs_stub, test_s3_remote

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Awaitable, Callable

    from pytest_mock import MockerFixture
    from types_aiobotocore_s3 import S3Client

# -----------------------------------------------------------------------------
# Hash to Key Conversion Tests
# -----------------------------------------------------------------------------


def test_hash_to_key_with_prefix() -> None:
    """Hash converts to key with prefix."""
    key = keys.hash_to_key("cache/", "abcdef1234567890")
    assert key == "cache/files/ab/cdef1234567890"


def test_hash_to_key_no_prefix() -> None:
    """Hash converts to key without prefix."""
    key = keys.hash_to_key("", "abcdef1234567890")
    assert key == "files/ab/cdef1234567890"


def test_key_to_hash_with_prefix() -> None:
    """Key converts back to hash."""
    hash_ = keys.key_to_hash("cache/", "cache/files/ab/cdef1234567890")
    assert hash_ == "abcdef1234567890"


def test_key_to_hash_no_prefix() -> None:
    """Key without prefix converts to hash."""
    hash_ = keys.key_to_hash("", "files/ab/cdef1234567890")
    assert hash_ == "abcdef1234567890"


def test_key_to_hash_wrong_prefix() -> None:
    """Key with wrong prefix returns None."""
    hash_ = keys.key_to_hash("cache/", "other/files/ab/cdef1234567890")
    assert hash_ is None


def test_key_to_hash_not_cache_file() -> None:
    """Non-cache key returns None."""
    hash_ = keys.key_to_hash("cache/", "cache/stages/my_stage.lock")
    assert hash_ is None


def test_key_to_hash_malformed() -> None:
    """Malformed key returns None."""
    hash_ = keys.key_to_hash("", "files/abcdef1234567890")  # Missing split
    assert hash_ is None


def test_key_to_hash_empty_parts() -> None:
    """Key with empty parts returns None."""
    assert keys.key_to_hash("", "files//abcdef") is None
    assert keys.key_to_hash("", "files/ab/") is None


def test_key_to_hash_rejects_invalid_hex() -> None:
    """Key producing non-hex or wrong-length hash returns None."""
    assert keys.key_to_hash("", "files/AB/CDEF1234567890") is None  # Uppercase
    assert keys.key_to_hash("", "files/ab/c") is None  # Too short
    assert keys.key_to_hash("", "files/ab/cdef12345678901234") is None  # Too long


def test_validate_hash_short_raises() -> None:
    """Hash with wrong length raises RemoteError."""
    with pytest.raises(exceptions.RemoteError, match="16 lowercase hex"):
        keys.validate_hash("")
    with pytest.raises(exceptions.RemoteError, match="16 lowercase hex"):
        keys.validate_hash("ab")
    with pytest.raises(exceptions.RemoteError, match="16 lowercase hex"):
        keys.validate_hash("abc")  # Was valid before, now too short
    with pytest.raises(exceptions.RemoteError, match="16 lowercase hex"):
        keys.validate_hash("abcdef123456789")  # 15 chars


def test_validate_hash_non_hex_raises() -> None:
    """Non-lowercase-hex hash raises RemoteError."""
    with pytest.raises(exceptions.RemoteError, match="16 lowercase hex"):
        keys.validate_hash("ghijklmnopqrstuv")  # Non-hex chars
    with pytest.raises(exceptions.RemoteError, match="16 lowercase hex"):
        keys.validate_hash("ABCDEF1234567890")  # Uppercase
    with pytest.raises(exceptions.RemoteError, match="16 lowercase hex"):
        keys.validate_hash("abc/def123456789")  # Path separator


def test_validate_hash_valid() -> None:
    """Valid 16-char lowercase hex hash passes validation."""
    keys.validate_hash("abcdef1234567890")
    keys.validate_hash("0123456789abcdef")
    keys.validate_hash("0000000000000000")
    keys.validate_hash("ffffffffffffffff")


def test_validate_hash_refuses_a_hash_with_a_final_newline() -> None:
    """A valid hash with a newline after it is not 16 lowercase hex characters."""
    with pytest.raises(exceptions.RemoteError) as raised:
        keys.validate_hash("0123456789abcdef\n")
    assert str(raised.value) == (
        "Invalid cache hash '0123456789abcdef\n': expected 16 lowercase hex characters"
    )


def test_key_to_hash_refuses_a_key_with_a_final_newline() -> None:
    """A cache object's key with a newline after it is not a cache object's key."""
    assert keys.key_to_hash("p/", "p/files/01/23456789abcdef") == "0123456789abcdef"
    assert keys.key_to_hash("p/", "p/files/01/23456789abcdef\n") is None


# -----------------------------------------------------------------------------
# Run-cache row keys: <prefix>ac/<stage name>/<64-hex run key>.json
# -----------------------------------------------------------------------------

_RUN_KEY = "0123456789abcdef" * 4  # 64 lower-case hex characters


@pytest.mark.parametrize(
    ("run_key", "accepted"),
    [
        pytest.param("", False, id="empty"),
        pytest.param("g" * 64, False, id="non-hex"),
        pytest.param("0" * 63 + "\n", False, id="trailing-newline"),
        pytest.param(_RUN_KEY[:63], False, id="63"),
        pytest.param(_RUN_KEY, True, id="64"),
        pytest.param(_RUN_KEY + "0", False, id="65"),
        pytest.param(_RUN_KEY.upper(), False, id="upper"),
    ],
)
async def test_run_cache_key_accepts_only_64_lower_hex(
    run_key: str, accepted: bool, mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only full-width lower-case hex keys reach a backend's row requests."""
    if accepted:
        assert keys.run_cache_key("cache/", "train", run_key) == f"cache/ac/train/{run_key}.json"
        return
    with pytest.raises(ValueError):
        keys.run_cache_key("cache/", "train", run_key)

    await _refuse_row_calls("train", run_key, mocker, monkeypatch)


async def _refuse_row_calls(
    stage_name: str, run_key: str, mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both backends refuse every row operation before sending an invalid name or key."""
    s3_remote = storage.S3Remote("s3://bucket/cache")
    s3_client = mocker.AsyncMock()
    test_s3_remote._helper_patch_s3_client(mocker, s3_remote, s3_client)
    monkeypatch.setenv("STORAGE_EMULATOR_HOST", test_gcs_stub._refused_url())
    gcs_requests = [
        mocker.patch.object(gcloud_storage.Storage, name, new=mocker.AsyncMock())
        for name in ("upload", "download", "download_metadata", "download_stream")
    ]
    gcs_remote = gcs.GCSRemote("gs://bucket/cache")

    for remote in (s3_remote, gcs_remote):
        with pytest.raises(ValueError):
            await remote.put_run_cache_entry(stage_name, run_key, b"{}")
        with pytest.raises(ValueError):
            await remote.get_run_cache_entry(stage_name, run_key)
        with pytest.raises(ValueError):
            await remote.get_run_cache_body(stage_name, run_key)
        with pytest.raises(ValueError):
            await remote.replace_run_cache_entry(stage_name, run_key, b"{}", "1")

    assert s3_client.mock_calls == []
    assert [request.await_count for request in gcs_requests] == [0, 0, 0, 0]


@pytest.mark.parametrize(
    ("stage_name", "expected"),
    [
        pytest.param("", None, id="empty"),
        pytest.param(".", None, id="dot"),
        pytest.param("..", None, id="dotdot"),
        pytest.param("/a", None, id="absolute"),
        pytest.param("a/", None, id="trailing-slash"),
        pytest.param("a//b", None, id="empty-segment"),
        pytest.param("a/./b", None, id="dot-segment"),
        pytest.param("a/../b", None, id="parent-segment"),
        pytest.param("a b", None, id="space"),
        pytest.param("a\\b", None, id="backslash"),
        pytest.param("s" * 199, f"cache/ac/{'s' * 199}/{_RUN_KEY}.json", id="199"),
        pytest.param("s" * 200, f"cache/ac/{'s' * 200}/{_RUN_KEY}.json", id="200"),
        pytest.param("s" * 201, None, id="201"),
        pytest.param("a/b@c", f"cache/ac/a/b@c/{_RUN_KEY}.json", id="slash-and-at"),
    ],
)
async def test_run_cache_key_layout(
    stage_name: str,
    expected: str | None,
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A row lives at ``<prefix>ac/<stage name>/<run key>.json``. The stage name is checked by
    the rule that names lock files (``lock.stage_name_error``): up to ``_MAX_STAGE_NAME_LEN``
    (200) characters, and ``/`` and ``@`` kept as they are, so the path needs no escaping.
    Invalid names are refused by every row operation before any request."""
    assert lock._MAX_STAGE_NAME_LEN == 200

    if expected is None:
        with pytest.raises(ValueError):
            keys.run_cache_key("cache/", stage_name, _RUN_KEY)
        await _refuse_row_calls(stage_name, _RUN_KEY, mocker, monkeypatch)
    else:
        assert keys.run_cache_key("cache/", stage_name, _RUN_KEY) == expected


# -----------------------------------------------------------------------------
# Run-cache row bodies: read at most one byte past MAX_ROW_BYTES (every backend's row read)
# -----------------------------------------------------------------------------


def _row_reader(body: bytes, asks: list[tuple[int, int]]) -> Callable[[int], Awaitable[bytes]]:
    """A ``read(n)`` that serves ``body`` at most ``n`` bytes at a time, recording in ``asks``
    the bytes it had served and the ``n`` asked, for each read."""
    served = 0

    async def read(n: int) -> bytes:
        nonlocal served
        asks.append((served, n))
        chunk = body[served : served + n]
        served += len(chunk)
        return chunk

    return read


async def _never_answers(_n: int) -> bytes:
    """A ``read(n)`` that never returns, as a stalled body's does."""
    await asyncio.Event().wait()
    return b""


async def test_read_row_body_reads_at_most_one_byte_past_the_size_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bodies below and at the limit read whole; an excess byte is refused without overreading.

    A read that never returns raises the bare TimeoutError each backend reports.
    """
    limit = 10
    monkeypatch.setattr(keys, "MAX_ROW_BYTES", limit)
    location = "s3://bucket/ac/train/run.json"
    below_asks = list[tuple[int, int]]()
    fits_asks = list[tuple[int, int]]()
    over_asks = list[tuple[int, int]]()

    below = await keys.read_row_body(
        _row_reader(b" " * (limit - 1), below_asks), location, chunk_size=4, timeout=5
    )
    fits = await keys.read_row_body(
        _row_reader(b" " * limit, fits_asks), location, chunk_size=4, timeout=5
    )
    with pytest.raises(exceptions.RemoteError) as refused:
        await keys.read_row_body(
            _row_reader(b" " * (limit + 1), over_asks), location, chunk_size=4, timeout=5
        )
    started = time.monotonic()
    with pytest.raises(TimeoutError) as stalled:
        # The outer wait ends the test should the helper's own timeout never fire
        await asyncio.wait_for(
            keys.read_row_body(_never_answers, location, chunk_size=4, timeout=0.05), timeout=5
        )
    waited = time.monotonic() - started

    assert below == b" " * (limit - 1)
    assert fits == b" " * limit
    assert type(refused.value) is exceptions.RemoteRowTooLargeError
    assert str(refused.value) == (
        f"{location} holds {limit + 1} bytes, more than the {limit} bytes a run-cache row may hold"
    )
    for received, asked in [*below_asks, *fits_asks, *over_asks]:
        assert 0 < asked <= limit + 1 - received, (received, asked)
    assert type(stalled.value) is TimeoutError
    assert waited < 1, waited


# -----------------------------------------------------------------------------
# Streaming Integrity Digest Tests
# -----------------------------------------------------------------------------


async def test_stream_to_fd_writes_every_chunk_and_returns_its_digest(
    tmp_path: pathlib.Path,
) -> None:
    """stream_to_fd writes chunks until an empty one and returns the xxh64 of all of them."""
    chunks = [b"first ", b"second ", b"third", b""]

    async def read_chunk() -> bytes:
        return chunks.pop(0)

    dest = tmp_path / "dest"
    dest.touch()
    fd = os.open(dest, os.O_WRONLY)
    try:
        digest = await keys.stream_to_fd(read_chunk, fd)
    finally:
        os.close(fd)

    assert dest.read_bytes() == b"first second third"
    assert digest == xxhash.xxh64(b"first second third").hexdigest()


def test_check_digest_accepts_match() -> None:
    """check_digest returns when the digest is the expected hash."""
    keys.check_digest("abcdef1234567890", "abcdef1234567890", "bucket/files/ab/cdef1234567890")


def test_check_digest_mismatch_names_location_and_recovery() -> None:
    """check_digest raises the hash-mismatch error naming the object and how to repair it: delete
    it from the remote, then push from a cache with a good copy, whatever the index records."""
    with pytest.raises(exceptions.RemoteError) as exc_info:
        keys.check_digest("abcdef1234567890", "0000000000000000", "gs://b/files/ab/cdef1234567890")

    assert str(exc_info.value) == (
        "Hash mismatch: expected abcdef1234567890, got 0000000000000000 for "
        + "gs://b/files/ab/cdef1234567890. Delete gs://b/files/ab/cdef1234567890 from the remote, "
        + "then run `pivot push` on a machine whose cache has a good copy."
    )


# -----------------------------------------------------------------------------
# Atomic Download Tests (every backend's download_file and download_batch)
# -----------------------------------------------------------------------------


def _writer(content: bytes):  # noqa: ANN202 - a download_verified stand-in
    async def download_verified(dest: pathlib.Path) -> None:
        dest.write_bytes(content)

    return download_verified


async def _failing(dest: pathlib.Path) -> None:
    dest.write_bytes(b"partial")
    raise exceptions.RemoteError("Hash mismatch: expected …")


@pytest.mark.parametrize("overwrite", [True, False], ids=["download_file", "download_batch"])
async def test_atomic_download_readonly_sets_0o444(tmp_path: pathlib.Path, overwrite: bool) -> None:
    dest = tmp_path / "dest"

    await keys.atomic_download(dest, _writer(b"content"), overwrite=overwrite, readonly=True)

    assert dest.read_bytes() == b"content"
    assert dest.stat().st_mode & 0o777 == 0o444


async def test_atomic_download_default_permissions_are_writable(tmp_path: pathlib.Path) -> None:
    dest = tmp_path / "dest"

    await keys.atomic_download(dest, _writer(b"content"), overwrite=True, readonly=False)

    assert dest.stat().st_mode & 0o200, oct(dest.stat().st_mode)


@pytest.mark.parametrize("overwrite", [True, False], ids=["download_file", "download_batch"])
async def test_atomic_download_failure_leaves_nothing(
    tmp_path: pathlib.Path, overwrite: bool
) -> None:
    dest = tmp_path / "dest"

    with pytest.raises(exceptions.RemoteError, match="Hash mismatch"):
        await keys.atomic_download(dest, _failing, overwrite=overwrite, readonly=True)

    assert [p.name for p in tmp_path.iterdir() if p.name != cache._PREFIX_LOCK] == []


async def test_atomic_download_overwrite_replaces_an_existing_file(tmp_path: pathlib.Path) -> None:
    dest = tmp_path / "dest"
    dest.write_bytes(b"old")

    await keys.atomic_download(dest, _writer(b"new"), overwrite=True, readonly=False)

    assert dest.read_bytes() == b"new"
    assert os.listdir(tmp_path) == ["dest"]


async def test_atomic_download_keeps_an_existing_cache_entry(tmp_path: pathlib.Path) -> None:
    """A cache entry another process may be hardlinking is never replaced (#461)."""
    dest = tmp_path / "entry"
    dest.write_bytes(b"content")
    inode = dest.stat().st_ino

    await keys.atomic_download(dest, _writer(b"content"), overwrite=False, readonly=True)

    assert dest.stat().st_ino == inode, "the existing cache entry must not be replaced"
    assert [p.name for p in tmp_path.iterdir() if p.name != cache._PREFIX_LOCK] == ["entry"]


@pytest.mark.parametrize("link_errno", [errno.EPERM, errno.ENOTSUP])
@pytest.mark.parametrize("exists", [False, True])
async def test_atomic_download_without_hard_links(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, link_errno: int, exists: bool
) -> None:
    """On a filesystem that refuses link() (vfat, many SMB and FUSE mounts), the verified file is
    still promoted, and an existing entry is still kept."""
    dest = tmp_path / "entry"
    inode = None
    if exists:
        dest.write_bytes(b"content")
        inode = dest.stat().st_ino

    def _refuse_link(src: object, dst: object) -> None:
        raise OSError(link_errno, os.strerror(link_errno))

    monkeypatch.setattr(os, "link", _refuse_link)

    await keys.atomic_download(dest, _writer(b"content"), overwrite=False, readonly=True)

    assert dest.read_bytes() == b"content"
    if inode is not None:
        assert dest.stat().st_ino == inode, "the existing cache entry must not be replaced"
    assert [p.name for p in tmp_path.iterdir() if p.name != cache._PREFIX_LOCK] == ["entry"]


_SET_BY_THE_TASK: contextvars.ContextVar[str] = contextvars.ContextVar(
    "pivot_test_set_by_the_task", default="unset"
)


@pytest.mark.parametrize("in_transfer", [False, True], ids=["own-thread", "transfer-thread"])
async def test_a_blocking_step_sees_the_context_of_the_task_that_awaits_it(
    in_transfer: bool,
) -> None:
    """A blocking step (`keys.to_its_end`) runs on another thread with the `ContextVar` values
    of the task that awaits it, on a thread of its own or on a transfer's one thread
    (`keys.transfer_thread`), there each step with the values set before it was asked, not
    those of the thread's start."""
    scope = keys.transfer_thread() if in_transfer else contextlib.nullcontext()
    seen = list[str]()
    with scope:
        for value in ("first step", "second step"):
            token = _SET_BY_THE_TASK.set(value)
            try:
                seen.append(await keys.to_its_end(_SET_BY_THE_TASK.get))
            finally:
                _SET_BY_THE_TASK.reset(token)

    assert seen == ["first step", "second step"]


def test_a_blocking_step_given_after_its_transfer_ended_still_runs() -> None:
    """A task made in a transfer (`keys.transfer_thread`) that outlives it gives a blocking step
    (`keys.to_its_end`) once the transfer's thread was ended: the step runs, on a thread of its
    own, and its awaiter gets what it returns within 10 s."""
    ran = list[str]()

    async def late_step() -> str:
        return await keys.to_its_end(lambda: "ran")

    async def outlives_its_transfer() -> None:
        with keys.transfer_thread():
            context = contextvars.copy_context()
        ran.append(await asyncio.create_task(late_step(), context=context))

    stepping = threading.Thread(target=lambda: asyncio.run(outlives_its_transfer()), daemon=True)
    stepping.start()
    stepping.join(10)

    assert ran == ["ran"], "a step given after its transfer ended never ran"


def _helper_started(monkeypatch: pytest.MonkeyPatch) -> list[threading.Thread]:
    """Each thread this process starts from here on, in order."""
    started = list[threading.Thread]()
    start = threading.Thread.start

    def counted(thread: threading.Thread) -> None:
        started.append(thread)
        start(thread)

    monkeypatch.setattr(threading.Thread, "start", counted)
    return started


def _helper_chunks(*chunks: bytes) -> Callable[[], Awaitable[bytes]]:
    """A reader of a download's body that gives `chunks` in turn, then b""."""
    left = [*chunks, b""]

    async def read_chunk() -> bytes:
        return left.pop(0)

    return read_chunk


@pytest.mark.parametrize("overwrite", [True, False], ids=["download_file", "download_batch"])
async def test_a_downloads_blocking_steps_run_on_one_daemon_thread(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, overwrite: bool
) -> None:
    """A download's staging, each write of its body (`stream_to_fd`), its placing and its cleanup
    run on one thread it starts, not on the loop's thread, and a daemon thread, which the end of
    the process does not wait for, as it waits for the loop of S3 requests only up to its close
    limit; the end of the process joins each thread of the loop's shared pool
    (`concurrent.futures.thread`), however long its step blocks."""
    dest = tmp_path / "dest"
    started = _helper_started(monkeypatch)

    async def download_verified(staged: pathlib.Path) -> None:
        fd = os.open(staged, os.O_WRONLY)
        try:
            await keys.stream_to_fd(_helper_chunks(b"first ", b"second ", b"third"), fd)
        finally:
            os.close(fd)

    await keys.atomic_download(dest, download_verified, overwrite=overwrite, readonly=False)

    assert dest.read_bytes() == b"first second third"
    assert [(thread is threading.current_thread(), thread.daemon) for thread in started] == [
        (False, True)
    ]


@pytest.mark.parametrize("overwrite", [True, False], ids=["download_file", "download_batch"])
async def test_a_failed_download_whose_cleanup_could_start_no_thread_fails_with_its_own_error(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, overwrite: bool
) -> None:
    """The system refuses every thread once a download's bytes fail their check: its cleanup
    runs on the thread the download started first, so the download fails with the hash mismatch,
    not the refused thread, and leaves nothing behind."""
    dest = tmp_path / "dest"
    start = threading.Thread.start
    refusing = threading.Event()

    def refused(thread: threading.Thread) -> None:
        if refusing.is_set():
            raise RuntimeError("can't start new thread")
        start(thread)

    monkeypatch.setattr(threading.Thread, "start", refused)

    async def mismatched(staged: pathlib.Path) -> None:
        staged.write_bytes(b"partial")
        refusing.set()
        raise exceptions.RemoteError("Hash mismatch: expected …")

    with pytest.raises(exceptions.RemoteError, match="Hash mismatch"):
        await keys.atomic_download(dest, mismatched, overwrite=overwrite, readonly=True)

    assert [p.name for p in tmp_path.iterdir() if p.name != cache._PREFIX_LOCK] == []


async def test_an_s3_uploads_reads_run_on_one_daemon_thread(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A multipart upload's reads of its file, here three parts of at most 4 bytes, run on one
    daemon thread the upload starts."""
    source = tmp_path / "source"
    source.write_bytes(b"0123456789")
    sent = list[bytes]()

    class Parts:
        async def create_multipart_upload(self, **_arguments: object) -> dict[str, str]:
            return {"UploadId": "upload"}

        async def upload_part(
            self,
            *,
            Body: bytes,  # noqa: N803 - S3's argument name
            **_arguments: object,
        ) -> dict[str, str]:
            sent.append(Body)
            return {"ETag": str(len(sent))}

        async def complete_multipart_upload(self, **_arguments: object) -> None:
            pass

    monkeypatch.setattr(storage, "STREAM_CHUNK_SIZE", 4)
    started = _helper_started(monkeypatch)

    await storage._stream_upload(cast("S3Client", cast("object", Parts())), "bucket", "key", source)

    assert sent == [b"0123", b"4567", b"89"]
    assert [thread.daemon for thread in started] == [True]


async def test_stream_to_fd_keeps_every_byte_when_the_file_takes_only_part_of_each_write(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A download's digest is of the bytes it received, so the file must keep every one of them
    where each write takes fewer than it was given."""
    payload = bytes(range(256))
    dest = tmp_path / "dest"
    dest.touch()
    write = os.write
    accepted = list[int]()

    def short_write(fd: int, data: bytes) -> int:
        count = write(fd, data[:3])
        accepted.append(count)
        return count

    monkeypatch.setattr(os, "write", short_write)
    fd = os.open(dest, os.O_WRONLY)
    try:
        digest = await keys.stream_to_fd(_helper_chunks(payload), fd)
    finally:
        os.close(fd)

    assert dest.read_bytes() == payload
    assert digest == xxhash.xxh64(payload).hexdigest()
    assert accepted[:1] == [3]
