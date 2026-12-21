# pyright: reportMissingImports=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownParameterType=false, reportAny=false, reportExplicitAny=false, reportUnusedCallResult=false
from __future__ import annotations

import enum
import errno
import fcntl
import functools
import hashlib
import importlib
import os
import pathlib
import stat
import threading
import time
from typing import TYPE_CHECKING, Any, Protocol, cast

import pytest

from pivot import config, exceptions, loaders, types
from pivot.storage import restore_record, workspace
from tests import helpers

if TYPE_CHECKING:
    from collections.abc import Callable


class _LockMode(enum.IntEnum):
    READ = 0
    WRITE = 1


class _ArtifactLockModule(Protocol):
    LockMode: type[_LockMode]

    def _lock_key(self, ref: types.ArtifactRef) -> str: ...

    def expand_lock_requests(
        self,
        deps: dict[str, types.ArtifactRef],
        outs: list[types.ArtifactRef],
        project_root: pathlib.Path,
        *,
        outs_mode: _LockMode = ...,
    ) -> list[dict[str, object]]: ...


artifact_lock = cast(
    "_ArtifactLockModule",
    cast("object", importlib.import_module("pivot.storage.artifact_lock")),
)


def _helper_lock_map(requests: list[dict[str, object]]) -> dict[str, object]:
    return {cast("str", request["key"]): request["mode"] for request in requests}


def test_expand_lock_requests_empty() -> None:
    project_root = pathlib.Path("/project")

    result = artifact_lock.expand_lock_requests({}, [], project_root)

    assert result == list[dict[str, object]]()


def test_expand_lock_requests_dep_read_identity_key() -> None:
    project_root = pathlib.Path("/project")
    dep_ref = types.ArtifactRef(
        identity=types.ArtifactIdentity("source_stage", "input"),
        format=loaders.JSON(),
        python_type=dict,
        tag=types.ArtifactTag.DATA,
    )

    result = artifact_lock.expand_lock_requests({"dep": dep_ref}, [], project_root)

    lock_map = _helper_lock_map(result)
    assert lock_map["source_stage:input"] is artifact_lock.LockMode.READ


def test_expand_lock_requests_out_write_identity_key() -> None:
    project_root = pathlib.Path("/project")
    out_ref = types.ArtifactRef(
        identity=types.ArtifactIdentity("train", "metrics"),
        format=loaders.JSON(),
        python_type=dict,
        tag=types.ArtifactTag.METRIC,
    )

    result = artifact_lock.expand_lock_requests({}, [out_ref], project_root)

    lock_map = _helper_lock_map(result)
    assert lock_map["train:metrics"] is artifact_lock.LockMode.WRITE


def test_write_dominates_read() -> None:
    project_root = pathlib.Path("/project")
    ref = types.ArtifactRef(
        identity=types.ArtifactIdentity("stage", "output"),
        format=loaders.JSON(),
        python_type=dict,
        tag=types.ArtifactTag.DATA,
    )

    result = artifact_lock.expand_lock_requests({"output": ref}, [ref], project_root)

    lock_map = _helper_lock_map(result)
    assert lock_map["stage:output"] is artifact_lock.LockMode.WRITE


def test_read_outs_mode_reads_outputs_and_deps() -> None:
    """A check that only reads outputs (the coordinator's skip check) asks READ on them too,
    so it shares them with every run reading them as deps."""
    project_root = pathlib.Path("/project")
    dep = types.ArtifactRef(
        identity=types.ArtifactIdentity("upstream", "output"),
        format=loaders.JSON(),
        python_type=dict,
        tag=types.ArtifactTag.DATA,
    )
    out = types.ArtifactRef(
        identity=types.ArtifactIdentity("stage", "output"),
        format=loaders.JSON(),
        python_type=dict,
        tag=types.ArtifactTag.DATA,
    )

    result = artifact_lock.expand_lock_requests(
        {"dep": dep}, [out], project_root, outs_mode=artifact_lock.LockMode.READ
    )

    assert _helper_lock_map(result) == {
        "upstream:output": artifact_lock.LockMode.READ,
        "stage:output": artifact_lock.LockMode.READ,
    }


def test_deterministic_sort() -> None:
    project_root = pathlib.Path("/project")
    dep_a = types.ArtifactRef(
        identity=types.ArtifactIdentity("a", "a"),
        format=loaders.JSON(),
        python_type=dict,
        tag=types.ArtifactTag.DATA,
    )
    dep_b = types.ArtifactRef(
        identity=types.ArtifactIdentity("b", "b"),
        format=loaders.JSON(),
        python_type=dict,
        tag=types.ArtifactTag.DATA,
    )

    result = artifact_lock.expand_lock_requests({"b": dep_b, "a": dep_a}, [], project_root)

    keys = [request["key"] for request in result]
    assert keys == ["a:a", "b:b"]


def test_lock_key_none_matches_identity_key() -> None:
    """Verify _lock_key matches identity_key for both None and non-None keys."""
    _lock_key = artifact_lock._lock_key

    identity_none = types.ArtifactIdentity("stage", None)
    ref_none = types.ArtifactRef(
        identity=identity_none,
        format=loaders.JSON(),
        python_type=dict,
        tag=types.ArtifactTag.DATA,
    )
    lock_key_none = _lock_key(ref_none)
    identity_key_none = types.identity_key(identity_none)

    assert lock_key_none == identity_key_none, (
        f"Lock key mismatch for None: {lock_key_none!r} != {identity_key_none!r}"
    )
    assert "None" not in lock_key_none, (
        f"Lock key should not contain 'None' string: {lock_key_none!r}"
    )

    identity_key = types.ArtifactIdentity("stage", "output")
    ref_key = types.ArtifactRef(
        identity=identity_key,
        format=loaders.JSON(),
        python_type=dict,
        tag=types.ArtifactTag.DATA,
    )
    lock_key_key = _lock_key(ref_key)
    identity_key_key = types.identity_key(identity_key)

    assert lock_key_key == identity_key_key, (
        f"Lock key mismatch for non-None: {lock_key_key!r} != {identity_key_key!r}"
    )


# ---------------------------------------------------------------------------
# Flock-based LocalFlockLockService tests
# ---------------------------------------------------------------------------


_flock_mod: Any = importlib.import_module("pivot.storage.artifact_lock")
_FlockLockMode: type[_LockMode] = _flock_mod.LockMode
_FlockLockService: Any = _flock_mod.LocalFlockLockService
_FlockLockHandle: Any = _flock_mod.LockHandle


def _helper_make_request(key: str, mode: _LockMode) -> dict[str, object]:
    return {"key": key, "mode": mode}


def test_flock_single_acquire_release(tmp_path: pathlib.Path) -> None:
    svc = _FlockLockService(tmp_path / "locks")
    requests = [_helper_make_request("data/input.csv", _FlockLockMode.READ)]

    handle = svc.acquire_many(requests)
    assert isinstance(handle, _FlockLockHandle)
    handle.release()


def test_flock_exclusive_serialize(tmp_path: pathlib.Path) -> None:
    svc = _FlockLockService(tmp_path / "locks")
    key = "shared/resource"
    order = list[str]()
    barrier = threading.Barrier(2, timeout=5)

    def _worker(name: str) -> None:
        barrier.wait()
        with svc.acquire_many([_helper_make_request(key, _FlockLockMode.WRITE)]):
            order.append(f"{name}_start")
            time.sleep(0.1)
            order.append(f"{name}_end")

    t1 = threading.Thread(target=_worker, args=("a",))
    t2 = threading.Thread(target=_worker, args=("b",))
    t1.start()
    t2.start()
    t1.join(timeout=10)
    t2.join(timeout=10)

    assert len(order) == 4, f"Expected 4 events, got {order}"
    assert order[0].endswith("_start")
    assert order[1].endswith("_end")
    first = order[0].split("_")[0]
    second = order[2].split("_")[0]
    assert first != second, "Both threads must have different names"
    assert order[2].endswith("_start")
    assert order[3].endswith("_end")


def test_flock_shared_concurrent(tmp_path: pathlib.Path) -> None:
    svc = _FlockLockService(tmp_path / "locks")
    key = "shared/data"
    held = list[bool]()
    barrier = threading.Barrier(2, timeout=5)

    def _reader() -> None:
        with svc.acquire_many([_helper_make_request(key, _FlockLockMode.READ)]):
            barrier.wait()
            held.append(True)

    t1 = threading.Thread(target=_reader)
    t2 = threading.Thread(target=_reader)
    t1.start()
    t2.start()
    t1.join(timeout=5)
    t2.join(timeout=5)

    assert len(held) == 2, "Both shared readers should hold locks concurrently"


def test_flock_write_blocks_shared(tmp_path: pathlib.Path) -> None:
    svc = _FlockLockService(tmp_path / "locks")
    key = "exclusive/resource"
    writer_entered = threading.Event()
    reader_acquired = threading.Event()

    def _writer() -> None:
        with svc.acquire_many([_helper_make_request(key, _FlockLockMode.WRITE)]):
            writer_entered.set()
            time.sleep(0.4)

    def _reader() -> None:
        writer_entered.wait(timeout=5)
        time.sleep(0.05)
        with svc.acquire_many([_helper_make_request(key, _FlockLockMode.READ)]):
            reader_acquired.set()

    tw = threading.Thread(target=_writer)
    tr = threading.Thread(target=_reader)
    tw.start()
    tr.start()
    tw.join(timeout=10)
    tr.join(timeout=10)

    assert reader_acquired.is_set(), "Reader should eventually acquire after writer releases"


def test_flock_lock_files_created(tmp_path: pathlib.Path) -> None:
    lock_dir = tmp_path / "locks"
    svc = _FlockLockService(lock_dir)
    requests = [
        _helper_make_request("alpha", _FlockLockMode.READ),
        _helper_make_request("beta", _FlockLockMode.WRITE),
    ]

    with svc.acquire_many(requests):
        lock_files = list(lock_dir.iterdir())
        assert len(lock_files) == 2, f"Expected 2 lock files, got {lock_files}"


def test_flock_status_callback_invoked(tmp_path: pathlib.Path) -> None:
    svc = _FlockLockService(tmp_path / "locks")
    key = "contended/resource"
    callback_calls = list[tuple[str, object, float]]()
    writer_holding = threading.Event()
    callback_fired = threading.Event()

    def _on_status(k: str, mode: object, elapsed: float) -> None:
        callback_calls.append((k, mode, elapsed))
        callback_fired.set()

    def _holder() -> None:
        with svc.acquire_many([_helper_make_request(key, _FlockLockMode.WRITE)]):
            writer_holding.set()
            callback_fired.wait(timeout=5)
            time.sleep(0.1)

    holder = threading.Thread(target=_holder)
    holder.start()
    writer_holding.wait(timeout=5)

    with svc.acquire_many([_helper_make_request(key, _FlockLockMode.WRITE)], on_status=_on_status):
        pass

    holder.join(timeout=10)

    assert len(callback_calls) >= 1, "Callback should fire at least once during contention"
    assert callback_calls[0][0] == key
    assert callback_calls[0][1] is _FlockLockMode.WRITE
    assert callback_calls[0][2] >= 0.0


def _helper_free_at_once(lock_dir: pathlib.Path, key: str) -> bool:
    """Whether WRITE on ``key`` can be taken without waiting, on the lock file the service uses
    for it: nothing holds a lock on it."""
    fd = os.open(lock_dir / hashlib.sha256(key.encode()).hexdigest(), os.O_CREAT | os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    finally:
        os.close(fd)
    return True


def test_flock_wait_ends_when_its_stop_flag_is_set(tmp_path: pathlib.Path) -> None:
    """A wait for a lock another holder keeps ends once its stop flag is set, long before the
    holder lets go: the waiter raises ``RunStopped`` and gives back the lock it took first."""
    lock_dir = tmp_path / "locks"
    holder = _FlockLockService(lock_dir).acquire_many(
        [_helper_make_request("held", _FlockLockMode.WRITE)]
    )
    stop = threading.Event()
    waiting = threading.Event()
    raised = list[BaseException]()

    def _on_status(_key: str, _mode: object, _elapsed: float) -> None:
        waiting.set()

    def _waiter() -> None:
        try:
            _FlockLockService(lock_dir).acquire_many(
                [
                    _helper_make_request("first", _FlockLockMode.WRITE),
                    _helper_make_request("held", _FlockLockMode.READ),
                ],
                on_status=_on_status,
                stop=stop,
            )
        except BaseException as exc:  # noqa: BLE001 - the test reads what the wait raised
            raised.append(exc)

    thread = threading.Thread(target=_waiter, daemon=True)
    try:
        thread.start()
        assert waiting.wait(timeout=10), "the waiter never waited for the held lock"
        assert not _helper_free_at_once(lock_dir, "first"), "the waiter took first before held"
        stop.set()
        thread.join(timeout=5)
        ended = not thread.is_alive()
        first_free = _helper_free_at_once(lock_dir, "first")
    finally:
        holder.release()
    thread.join(timeout=10)

    assert ended, "the wait went on after its stop flag was set"
    assert [type(exc) for exc in raised] == [exceptions.RunStopped], raised
    assert first_free, "the stopped waiter kept the lock it took first"


def test_flock_stop_flag_takes_a_free_lock(tmp_path: pathlib.Path) -> None:
    """A stop flag ends only a wait: a lock that is free is taken while it is set."""
    stop = threading.Event()
    stop.set()
    with _FlockLockService(tmp_path / "locks").acquire_many(
        [_helper_make_request("free", _FlockLockMode.WRITE)], stop=stop
    ):
        assert not _helper_free_at_once(tmp_path / "locks", "free")


def test_flock_meets_the_check_its_predictions_make_before_any_lock(tmp_path: pathlib.Path) -> None:
    """The run's acquisition raises the error its predictions foresee (``acquire_problem``)
    before it waits for any lock: with the first key's lock held and the second key's lock file
    a directory, it raises that check's error at once, where taking the locks in turn would wait
    for the first key's (and here, with its stop flag set, end in ``RunStopped``)."""
    lock_dir = tmp_path / "locks"
    holder = _FlockLockService(lock_dir).acquire_many(
        [_helper_make_request("first", _FlockLockMode.WRITE)]
    )
    (lock_dir / hashlib.sha256(b"second").hexdigest()).mkdir()
    requests = [
        _helper_make_request("first", _FlockLockMode.WRITE),
        _helper_make_request("second", _FlockLockMode.WRITE),
    ]
    stop = threading.Event()
    stop.set()
    waited = list[str]()

    def _on_status(key: str, _mode: object, _elapsed: float) -> None:
        waited.append(key)

    raised: BaseException | None = None
    try:
        _FlockLockService(lock_dir).acquire_many(requests, on_status=_on_status, stop=stop)
    except BaseException as exc:  # noqa: BLE001 - the test reads what the acquisition raised
        raised = exc
    finally:
        holder.release()
    predicted = _flock_mod.acquire_problem(lock_dir, requests, workspace.DISK)

    assert isinstance(predicted, IsADirectoryError), predicted
    assert (type(raised), str(raised)) == (type(predicted), str(predicted)), raised
    assert waited == [], "the run waited for a lock before the check its predictions make"


@pytest.mark.skipif(os.geteuid() == 0, reason="root creates directories whatever the mode")
def test_flock_names_a_lock_directory_it_cannot_make_as_its_predictions_do(
    tmp_path: pathlib.Path,
) -> None:
    """The lock directory and its parent are missing below a directory this user cannot write in:
    the make fails at that parent, and the run's acquisition raises the error its predictions
    foresee (``acquire_problem``), which names the lock directory, not the parent."""
    locked = tmp_path / "locked"
    locked.mkdir()
    lock_dir = locked / "state" / "locks"
    requests = [_helper_make_request("first", _FlockLockMode.WRITE)]
    locked.chmod(0o555)
    try:
        with pytest.raises(OSError) as raised:
            _FlockLockService(lock_dir).acquire_many(requests)
        predicted = _flock_mod.acquire_problem(lock_dir, requests, workspace.DISK)
    finally:
        locked.chmod(0o755)

    assert isinstance(predicted, PermissionError), predicted
    assert (type(raised.value), str(raised.value)) == (type(predicted), str(predicted)), raised
    assert raised.value.filename == str(lock_dir), raised


def _helper_refusing(number: int, _fd: int, _operation: int) -> None:
    """``fcntl.flock`` on a filesystem that refuses it with ``number`` (ENOSYS: Lustre without
    `flock`; ENOLCK: NFS with no lock manager), for the run's locks and the probe alike."""
    raise OSError(number, os.strerror(number))


def _helper_recorded_flock(
    real: Any, calls: list[tuple[int, int]], fd: int, operation: int
) -> None:
    """``fcntl.flock``, noting the inode of what each call locks and its operation."""
    calls.append((os.fstat(fd).st_ino, operation))
    real(fd, operation)


def _helper_entries(root: pathlib.Path) -> dict[str, tuple[int, int, int, int, bytes | None]]:
    """Each entry under ``root``, ``root`` included, by its path: its mode, inode, modification and
    change times, and a regular file's bytes."""
    return {
        str(path.relative_to(root)): (
            info.st_mode,
            info.st_ino,
            info.st_mtime_ns,
            info.st_ctime_ns,
            path.read_bytes() if stat.S_ISREG(info.st_mode) else None,
        )
        for path in [root, *root.rglob("*")]
        for info in [path.lstat()]
    }


def _helper_said(error: OSError | None) -> tuple[str, int | None, str] | None:
    """What ``error`` says: its class, its number and its text; None for none."""
    return None if error is None else (type(error).__name__, error.errno, str(error))


def _helper_the_lock_file(lock_dir: pathlib.Path) -> pathlib.Path:
    """Key "first"'s lock file stands in ``lock_dir``, beside another key's: the one the probe
    locks."""
    lock_dir.mkdir(parents=True)
    (lock_dir / hashlib.sha256(b"other").hexdigest()).touch()
    lock_file = lock_dir / hashlib.sha256(b"first").hexdigest()
    lock_file.touch()
    return lock_file


def _helper_another_lock_file(lock_dir: pathlib.Path) -> pathlib.Path:
    """No lock file of key "first" stands in ``lock_dir``; another key's does, beside a directory
    and a symlink to a file elsewhere: the other key's is the one the probe locks."""
    lock_dir.mkdir(parents=True)
    (lock_dir / "directory").mkdir()
    elsewhere = lock_dir.parent / "elsewhere"
    elsewhere.touch()
    (lock_dir / "link").symlink_to(elsewhere)
    other = lock_dir / hashlib.sha256(b"other").hexdigest()
    other.touch()
    return other


def _helper_a_file_above(lock_dir: pathlib.Path) -> pathlib.Path:
    """``lock_dir`` is missing; the state directory above it holds a directory and a file: the
    file is the one the probe locks."""
    lock_dir.parent.mkdir(parents=True)
    (lock_dir.parent / "stages").mkdir()
    config_file = lock_dir.parent / "config.yaml"
    config_file.write_text("core: {}\n")
    return config_file


def _helper_the_directory_above(lock_dir: pathlib.Path) -> pathlib.Path:
    """``lock_dir`` is missing, and the state directory above it holds no file: that directory is
    the one the probe locks."""
    lock_dir.parent.mkdir(parents=True)
    (lock_dir.parent / "stages").mkdir()
    return lock_dir.parent


@pytest.mark.parametrize(
    "layout",
    [
        pytest.param(_helper_the_lock_file, id="the-lock-file"),
        pytest.param(_helper_another_lock_file, id="another-lock-file-of-its-directory"),
        pytest.param(_helper_a_file_above, id="a-file-above-its-missing-directory"),
    ],
)
def test_flock_refused_tries_a_shared_lock_on_a_standing_file_and_writes_nothing(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    layout: Callable[[pathlib.Path], pathlib.Path],
) -> None:
    """The probe of key "first"'s lock file (``flock_refused``) tries a shared lock without
    waiting, and lets it go at once, on a file that stands: the lock file, else a regular file of
    its directory, else of the nearest directory above it that stands. On a filesystem that
    takes locks it finds no refusal, and it writes and makes nothing: every entry keeps its mode,
    inode, times and bytes, and the missing lock directory stays missing."""
    lock_dir = tmp_path / "state" / "locks"
    probed = layout(lock_dir)
    before = _helper_entries(tmp_path)
    calls = list[tuple[int, int]]()
    monkeypatch.setattr(
        fcntl, "flock", functools.partial(_helper_recorded_flock, fcntl.flock, calls)
    )

    refused = _flock_mod.flock_refused(_flock_mod.lock_path(lock_dir, "first"), workspace.DISK)

    monkeypatch.undo()
    inode = probed.stat().st_ino
    assert refused is None, refused
    assert calls == [(inode, fcntl.LOCK_SH | fcntl.LOCK_NB), (inode, fcntl.LOCK_UN)]
    assert _helper_entries(tmp_path) == before, "the probe wrote or made an entry"


def test_a_flock_probe_with_no_regular_file_observes_no_refusal_and_creates_nothing(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only directories stand on the destination filesystem. A directory's flock can be local
    while file locks fail, so the probe takes no lock and observes no refusal; it creates no
    file to find out what the run's create and flock will meet."""
    lock_dir = tmp_path / "state" / "locks"
    _helper_the_directory_above(lock_dir)
    before = _helper_entries(tmp_path)
    calls = list[tuple[int, int]]()
    monkeypatch.setattr(
        fcntl, "flock", functools.partial(_helper_recorded_flock, fcntl.flock, calls)
    )

    refused = _flock_mod.flock_refused(_flock_mod.lock_path(lock_dir, "first"), workspace.DISK)

    assert refused is None
    assert calls == []
    assert _helper_entries(tmp_path) == before


@pytest.mark.parametrize("effect", ["removed", "restored"])
def test_a_flock_probe_never_opens_a_fallback_file_the_view_replaces(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, effect: str
) -> None:
    """The only regular file beside a missing lock is removed or restored earlier in the walk.
    Its old inode's refusal says nothing about the destination, so the probe never locks it."""
    stale = tmp_path / "old"
    stale.write_text("old bytes")
    view = workspace.Foreseen.empty()
    if effect == "removed":
        view.remove([stale])
    else:
        view.restore(
            stale, restore_record.Restored(types.FileHash(hash="0" * 16, isexec=False), None)
        )
    calls = list[tuple[int, int]]()
    monkeypatch.setattr(
        fcntl, "flock", functools.partial(_helper_recorded_flock, fcntl.flock, calls)
    )

    refused = _flock_mod.flock_refused(tmp_path / "missing.lock", view)

    assert refused is None
    assert calls == []
    assert stale.read_text() == "old bytes"


@pytest.mark.parametrize(
    ("effect", "flocked"), [("removed", False), ("restored", False), ("untouched", True)]
)
def test_an_exclusive_probe_opens_only_a_file_the_view_leaves_to_the_disk(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, effect: str, flocked: bool
) -> None:
    """A regular file stands at ``path`` on the disk. Where the run's writes before the probe
    remove it or restore another entry there, the inode the run's open would reach is not this
    one, so the exclusive probe (``exclusive_refused``) locks nothing and observes no refusal;
    where they leave it untouched, it tries the run's exclusive lock on it."""
    path = tmp_path / "lock"
    path.write_text("")
    view = workspace.Foreseen.empty()
    if effect == "removed":
        view.remove([path])
    elif effect == "restored":
        view.restore(
            path, restore_record.Restored(types.FileHash(hash="0" * 16, isexec=False), None)
        )
    calls = list[tuple[int, int]]()
    monkeypatch.setattr(
        fcntl, "flock", functools.partial(_helper_recorded_flock, fcntl.flock, calls)
    )

    refused = _flock_mod.exclusive_refused(path, view)

    assert (refused, bool(calls)) == (None, flocked)


@pytest.mark.parametrize(
    ("number", "refused"),
    [
        pytest.param(errno.ENOLCK, errno.ENOLCK, id="ENOLCK"),
        pytest.param(errno.ENOSYS, errno.ENOSYS, id="ENOSYS"),
        pytest.param(errno.EOPNOTSUPP, errno.EOPNOTSUPP, id="EOPNOTSUPP"),
        pytest.param(errno.EIO, None, id="EIO"),
    ],
)
def test_flock_refused_names_only_a_refusal_of_flock(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, number: int, refused: int | None
) -> None:
    """The probe's shared lock meets ``number``: a filesystem's refusal of ``flock()``
    (``NO_FLOCK_ERRNO``) is the error it gives; any other failure (EIO) tells nothing of a
    refusal, so it gives none."""
    lock_file = _helper_the_lock_file(tmp_path / "locks")
    monkeypatch.setattr(fcntl, "flock", functools.partial(_helper_refusing, number))

    assert _helper_errno(_flock_mod.flock_refused(lock_file, workspace.DISK)) == refused


def test_flock_refused_finds_none_where_another_holder_keeps_the_lock(
    tmp_path: pathlib.Path,
) -> None:
    """Another holder keeps WRITE on key "first" (an exclusive ``flock()``), so the probe's shared
    lock is not free (EWOULDBLOCK): that tells the filesystem takes locks, so the probe finds no
    refusal, and the holder keeps its lock."""
    lock_dir = tmp_path / "locks"
    with _FlockLockService(lock_dir).acquire_many(
        [_helper_make_request("first", _FlockLockMode.WRITE)]
    ):
        refused = _flock_mod.flock_refused(_flock_mod.lock_path(lock_dir, "first"), workspace.DISK)
        held = not _helper_free_at_once(lock_dir, "first")

    assert (refused, held) == (None, True)


@pytest.mark.parametrize(
    "number",
    [
        pytest.param(errno.ENOLCK, id="ENOLCK"),
        pytest.param(errno.ENOSYS, id="ENOSYS"),
        pytest.param(errno.EOPNOTSUPP, id="EOPNOTSUPP"),
    ],
)
@pytest.mark.parametrize(
    "layout",
    [
        pytest.param(_helper_the_lock_file, id="the-lock-file-stands"),
        pytest.param(_helper_another_lock_file, id="another-lock-file-stands"),
        pytest.param(_helper_a_file_above, id="no-lock-directory"),
    ],
)
def test_flock_refusal_is_foreseen_as_the_run_meets_it(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    number: int,
    layout: Callable[[pathlib.Path], pathlib.Path],
) -> None:
    """The lock directory's filesystem refuses ``flock()`` with ``number``: the run's acquisition
    makes the lock directory and opens every lock file, then fails at its first lock with that
    refusal. The check its predictions make (``acquire_problem``), which takes no lock, reads the
    same refusal (``flock_refused``) on the first key's lock file or, where it is missing, on a
    file of its filesystem, and gives the same error."""
    lock_dir = tmp_path / "state" / "locks"
    layout(lock_dir)
    requests = [
        _helper_make_request("first", _FlockLockMode.WRITE),
        _helper_make_request("second", _FlockLockMode.READ),
    ]
    monkeypatch.setattr(fcntl, "flock", functools.partial(_helper_refusing, number))

    predicted = _flock_mod.acquire_problem(lock_dir, requests, workspace.DISK)
    with pytest.raises(OSError) as raised:
        _FlockLockService(lock_dir).acquire_many(requests)

    assert [_helper_said(predicted), _helper_said(raised.value)] == [
        ("OSError", number, f"[Errno {number}] {os.strerror(number)}")
    ] * 2


def _helper_refusing_in(directory: pathlib.Path, real: Any, fd: int, operation: int) -> None:
    """``fcntl.flock`` where only ``directory``'s filesystem refuses it (ENOSYS): a lock on a file
    ``directory`` holds is refused, any other is taken."""
    if os.fstat(fd).st_ino in {entry.inode() for entry in os.scandir(directory)}:
        raise OSError(errno.ENOSYS, os.strerror(errno.ENOSYS))
    real(fd, operation)


def test_flock_refusal_is_foreseen_where_a_lock_link_to_nothing_lands(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Key "first"'s lock file is a symlink to ``elsewhere/w.lock``, which does not exist, beside
    another key's lock file, and only ``elsewhere``'s filesystem refuses ``flock()``. The run's
    acquisition makes the lock file at the link's target and fails at its lock with that refusal.
    The check its predictions make resolves the link through the view (``View.resolve``) and
    probes the filesystem where that open lands, not the lock directory's, so it gives the same
    error, making nothing."""
    lock_dir = tmp_path / "state" / "locks"
    lock_dir.mkdir(parents=True)
    (lock_dir / hashlib.sha256(b"other").hexdigest()).touch()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "x").touch()
    (lock_dir / hashlib.sha256(b"first").hexdigest()).symlink_to(elsewhere / "w.lock")
    requests = [_helper_make_request("first", _FlockLockMode.WRITE)]
    monkeypatch.setattr(
        fcntl, "flock", functools.partial(_helper_refusing_in, elsewhere, fcntl.flock)
    )

    predicted = _flock_mod.acquire_problem(lock_dir, requests, workspace.DISK)
    made_by_the_prediction = (elsewhere / "w.lock").exists()
    with pytest.raises(OSError) as raised:
        _FlockLockService(lock_dir).acquire_many(requests)

    refusal = ("OSError", errno.ENOSYS, f"[Errno {errno.ENOSYS}] {os.strerror(errno.ENOSYS)}")
    assert [_helper_said(predicted), _helper_said(raised.value)] == [refusal] * 2
    assert (made_by_the_prediction, (elsewhere / "w.lock").is_file()) == (False, True)


def _helper_refusing_files(
    refused: dict[int, int], real: Callable[[int, int], None], fd: int, operation: int
) -> None:
    """``flock`` with the error in ``refused`` for each file's inode; other files take locks."""
    number = refused.get(os.fstat(fd).st_ino)
    if operation != fcntl.LOCK_UN and number is not None:
        raise OSError(number, os.strerror(number))
    real(fd, operation)


def _helper_removed_link_checkout(
    cached: pathlib.Path, checkout: pathlib.Path, view: workspace.Foreseen
) -> None:
    """The checkout is a symlink to its cache object, which the run removes."""
    checkout.symlink_to(cached)
    view.remove([checkout])


def _helper_hard_link_checkout_restored_as_a_copy(
    cached: pathlib.Path, checkout: pathlib.Path, view: workspace.Foreseen
) -> None:
    """The checkout is a hard link of its cache object, and the run restores a copy of its own in
    its place."""
    os.link(cached, checkout)
    view.restore(
        checkout,
        restore_record.Restored(
            types.FileHash(hash="0" * 16, isexec=False),
            None,
            checkouts={"": restore_record.Checkout(config.CheckoutMode.COPY, cached)},
        ),
    )


def _helper_run_removes(checkout: pathlib.Path) -> None:
    checkout.unlink()


def _helper_run_copies(checkout: pathlib.Path) -> None:
    checkout.unlink()
    checkout.write_text("cached")


@pytest.mark.parametrize(
    ("replaced", "run_writes"),
    [
        pytest.param(_helper_removed_link_checkout, _helper_run_removes, id="removed-link"),
        pytest.param(
            _helper_hard_link_checkout_restored_as_a_copy,
            _helper_run_copies,
            id="hard-link-restored-as-a-copy",
        ),
    ],
)
def test_a_lock_into_a_checkout_the_run_replaces_probes_the_filesystem_the_run_opens_it_on(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    replaced: Callable[[pathlib.Path, pathlib.Path, workspace.Foreseen], None],
    run_writes: Callable[[pathlib.Path], None],
) -> None:
    """A lock links to a checkout the run replaces before taking the lock: it removes a symlink
    to the cache object, or restores a copy in place of a hard link of it. The cache refuses
    flock, but the project takes it: the lock's open reaches a file in the project (made again
    at the link's target, or the restored copy), not the checkout's old cache object. The
    prediction resolves the lock through the view (``View.resolve``), opens no entry there the
    run replaces (``View.standing``), and probes a file of that directory."""
    project = tmp_path / "project"
    project.mkdir()
    representative = project / "config"
    representative.write_text("local")
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    cached = cache_dir / "object"
    cached.write_text("cached")
    checkout = project / "output"
    view = workspace.Foreseen.empty()
    replaced(cached, checkout, view)
    lock_dir = project / "locks"
    lock_dir.mkdir()
    _flock_mod.lock_path(lock_dir, "first").symlink_to(checkout)
    calls = list[tuple[int, int]]()
    monkeypatch.setattr(
        fcntl,
        "flock",
        functools.partial(
            _helper_recorded_flock,
            functools.partial(
                _helper_refusing_files, {cached.stat().st_ino: errno.ENOLCK}, fcntl.flock
            ),
            calls,
        ),
    )
    requests = [_helper_make_request("first", _FlockLockMode.WRITE)]

    predicted = _flock_mod.acquire_problem(lock_dir, requests, view)
    assert calls == [
        (representative.stat().st_ino, fcntl.LOCK_SH | fcntl.LOCK_NB),
        (representative.stat().st_ino, fcntl.LOCK_UN),
    ]
    run_writes(checkout)
    with _FlockLockService(lock_dir).acquire_many(requests):
        pass

    assert predicted is None
    assert checkout.is_file() and not checkout.is_symlink()
    assert cached.read_text() == "cached"


def _helper_refusing_outside(
    directory: pathlib.Path, real: Callable[[int, int], None], fd: int, operation: int
) -> None:
    """``fcntl.flock`` where only ``directory``'s filesystem takes locks: a lock on a file
    ``directory`` holds is taken, any other is refused (ENOSYS)."""
    if os.fstat(fd).st_ino not in {entry.inode() for entry in os.scandir(directory)}:
        raise OSError(errno.ENOSYS, os.strerror(errno.ENOSYS))
    real(fd, operation)


def test_flock_refusal_is_foreseen_where_the_run_makes_a_removed_lock_directory_again(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The lock directory is a symlink to ``elsewhere``, whose filesystem takes locks, which holds
    another key's lock file; the run removes the link first, and only the state directory's
    filesystem refuses ``flock()``. The run makes the lock directory again in the state
    directory and fails at its lock with that refusal. The check its predictions make passes
    over the removed directory, whose listing still stands on the disk (``View.standing``), and
    probes a file of the state directory, so it gives the same error."""
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    (state_dir / "config.yaml").write_text("core: {}\n")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / hashlib.sha256(b"other").hexdigest()).touch()
    lock_dir = state_dir / "locks"
    lock_dir.symlink_to(elsewhere)
    view = workspace.Foreseen.empty()
    view.remove([lock_dir])
    requests = [_helper_make_request("first", _FlockLockMode.WRITE)]
    monkeypatch.setattr(
        fcntl, "flock", functools.partial(_helper_refusing_outside, elsewhere, fcntl.flock)
    )

    predicted = _flock_mod.acquire_problem(lock_dir, requests, view)
    lock_dir.unlink()
    with pytest.raises(OSError) as raised:
        _FlockLockService(lock_dir).acquire_many(requests)

    refusal = ("OSError", errno.ENOSYS, f"[Errno {errno.ENOSYS}] {os.strerror(errno.ENOSYS)}")
    assert [_helper_said(predicted), _helper_said(raised.value)] == [refusal] * 2


@pytest.mark.parametrize(
    "refusals",
    [
        pytest.param({"second": errno.ENOLCK}, id="second-refused"),
        pytest.param({"first": errno.ENOSYS}, id="first-refused-control"),
        pytest.param({"first": errno.ENOSYS, "second": errno.ENOLCK}, id="first-of-two-refusals"),
    ],
)
def test_each_artifact_locks_refusal_is_foreseen_in_the_runs_key_order(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    refusals: dict[str, int],
) -> None:
    """Only some lock files' filesystems refuse ``flock``: the run and its prediction meet the
    first refusal in key order, even when it is not the first key's lock. A repeated key is taken
    once, at the strongest requested mode, and the request's input order does not change it."""
    lock_dir = tmp_path / "locks"
    lock_dir.mkdir()
    requests = [
        _helper_make_request("second", _FlockLockMode.READ),
        _helper_make_request("first", _FlockLockMode.READ),
        _helper_make_request("second", _FlockLockMode.WRITE),
    ]
    for key in ("first", "second"):
        _flock_mod.lock_path(lock_dir, key).touch()
    refused = {
        _flock_mod.lock_path(lock_dir, key).stat().st_ino: number
        for key, number in refusals.items()
    }
    monkeypatch.setattr(
        fcntl, "flock", functools.partial(_helper_refusing_files, refused, fcntl.flock)
    )

    predicted = _flock_mod.acquire_problem(lock_dir, requests, workspace.DISK)
    with pytest.raises(OSError) as raised:
        _FlockLockService(lock_dir).acquire_many(requests)

    number = refusals[min(refusals)]
    refusal = ("OSError", number, f"[Errno {number}] {os.strerror(number)}")
    assert [_helper_said(predicted), _helper_said(raised.value)] == [refusal, refusal]


def _helper_open_interrupted_at_second(
    real: Any,
    lock_dir: pathlib.Path,
    opened: list[int],
    path: os.PathLike[str] | str,
    flags: int,
    mode: int = 0o777,
) -> int:
    """``os.open``, which raises ``KeyboardInterrupt`` at the second lock file opened in
    ``lock_dir``, as a Ctrl-C between two opens; ``opened`` gets each descriptor it gave out."""
    if pathlib.Path(path).parent != lock_dir:
        return real(path, flags, mode)
    if opened:
        raise KeyboardInterrupt
    fd = real(path, flags, mode)
    opened.append(fd)
    return fd


def _helper_close_if_open_on(fd: int, path: pathlib.Path) -> bool:
    """Whether ``fd`` is still open on ``path``'s file, closing it if so."""
    try:
        held = os.fstat(fd)
    except OSError:
        return False
    if not os.path.samestat(held, os.stat(path)):
        return False
    os.close(fd)
    return True


def test_flock_closes_its_lock_files_when_interrupted_between_opens(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An interrupt at the second lock file's open, which is no ``OSError``, leaves the first lock
    file's descriptor closed."""
    lock_dir = tmp_path / "locks"
    opened = list[int]()
    monkeypatch.setattr(
        os, "open", functools.partial(_helper_open_interrupted_at_second, os.open, lock_dir, opened)
    )
    with pytest.raises(KeyboardInterrupt):
        _FlockLockService(lock_dir).acquire_many(
            [
                _helper_make_request("first", _FlockLockMode.WRITE),
                _helper_make_request("second", _FlockLockMode.WRITE),
            ]
        )
    monkeypatch.undo()

    assert len(opened) == 1, opened
    first = lock_dir / hashlib.sha256(b"first").hexdigest()
    assert not _helper_close_if_open_on(opened[0], first), "the first lock file stayed open"


def _helper_statvfs_refusing(
    real: Any, refused: str, path: os.PathLike[str] | str
) -> os.statvfs_result:
    """``os.statvfs``, which raises ``ENOSYS`` for ``refused``, as a filesystem without statfs."""
    if os.fspath(path) == refused:
        raise OSError(errno.ENOSYS, os.strerror(errno.ENOSYS), os.fspath(path))
    return real(path)


def test_flock_takes_a_lock_whose_filesystem_gives_no_statfs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The lock file's filesystem gives no statfs (``os.statvfs`` raises ``ENOSYS`` for it), so no
    read tells a read-only mount there: the check its predictions make (``acquire_problem``)
    finds nothing, and the run's acquisition takes the lock, as its open does."""
    lock_dir = tmp_path / "locks"
    lock_dir.mkdir()
    lock_file = lock_dir / hashlib.sha256(b"first").hexdigest()
    lock_file.touch()
    requests = [_helper_make_request("first", _FlockLockMode.WRITE)]
    monkeypatch.setattr(
        os, "statvfs", functools.partial(_helper_statvfs_refusing, os.statvfs, str(lock_file))
    )

    try:
        predicted = _flock_mod.acquire_problem(lock_dir, requests, workspace.DISK)
    except OSError as raised:
        predicted = raised
    assert predicted is None, f"the prediction refused: {predicted}"
    with _FlockLockService(lock_dir).acquire_many(requests):
        assert not _helper_free_at_once(lock_dir, "first"), "the run took no lock"


def _helper_lexists_after_mkdir(
    real: Any, made: pathlib.Path, path: os.PathLike[str] | str
) -> bool:
    """``os.path.lexists``, which first makes ``made`` when asked about it, as another settle of
    the same run makes the lock directory between the check's two reads."""
    if os.fspath(path) == os.fspath(made):
        made.mkdir(exist_ok=True)
    return real(path)


def test_flock_takes_its_locks_when_another_settle_makes_their_directory_meanwhile(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The lock directory appears between the check's read that finds no directory and its read
    of what stands there: the check finds nothing and the run takes the lock, as concurrent
    settles of one run do."""
    lock_dir = tmp_path / "locks"
    requests = [_helper_make_request("first", _FlockLockMode.WRITE)]
    monkeypatch.setattr(
        os.path,
        "lexists",
        functools.partial(_helper_lexists_after_mkdir, os.path.lexists, lock_dir),
    )

    assert _flock_mod.acquire_problem(lock_dir, requests, workspace.DISK) is None
    with _FlockLockService(lock_dir).acquire_many(requests):
        assert not _helper_free_at_once(lock_dir, "first"), "the run took no lock"


def test_flock_opens_a_fifo_at_a_lock_name_on_a_read_only_mount_as_its_predictions_foresee(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A FIFO stands at the lock file's name on a filesystem mounted read-only. The kernel refuses
    a write open on a read-only mount only for a regular file, a directory or a link, so the run's
    open of the FIFO to read and write passes and the run takes the lock; the check its
    predictions make (``acquire_problem``) foresees no error. This process cannot mount: the mount
    is read-only as ``os.statvfs`` reports it (``helpers.mount_read_only``), and the run's open
    meets the real filesystem under it."""
    lock_dir = tmp_path / "locks"
    lock_dir.mkdir()
    os.mkfifo(lock_dir / hashlib.sha256(b"first").hexdigest())
    requests = [_helper_make_request("first", _FlockLockMode.WRITE)]
    helpers.mount_read_only(monkeypatch, lock_dir)

    predicted = _flock_mod.acquire_problem(lock_dir, requests, workspace.DISK)

    assert predicted is None, f"the prediction refused: {predicted}"
    with _FlockLockService(lock_dir).acquire_many(requests):
        assert not _helper_free_at_once(lock_dir, "first"), "the run took no lock"


def _helper_opened(path: pathlib.Path) -> int | None:
    """The error number the run's open of the lock file ``path`` meets (``O_CREAT | O_RDWR``, mode
    0o644, as ``LocalFlockLockService.acquire_many`` opens it), or None where it opens."""
    try:
        fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)
    except OSError as error:
        return error.errno
    os.close(fd)
    return None


def _helper_errno(problem: OSError | None) -> int | None:
    return None if problem is None else problem.errno


def test_flock_foresees_a_lock_link_through_a_link_its_run_removes_first(
    tmp_path: pathlib.Path,
) -> None:
    """T@y's lock file in ``state/locks`` links to ``../../data/S@a/w.lock``, and ``data/S@a`` is
    a symlink to a writable directory that holds no ``w.lock``, which the run removes before it
    takes the lock (an old instance's output). The run's open then finds nothing (``ENOENT``),
    and so does the check its prediction makes (``acquire_problem``) through the view of that
    removal, in which the link dangles."""
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "data").mkdir()
    removed = tmp_path / "data" / "S@a"
    removed.symlink_to(real)
    lock_dir = tmp_path / "state" / "locks"
    lock_dir.mkdir(parents=True)
    link = _flock_mod.lock_path(lock_dir, "data/T@y")
    link.symlink_to("../../data/S@a/w.lock")
    view = workspace.Foreseen.empty()
    view.remove([removed])

    predicted = _flock_mod.acquire_problem(
        lock_dir, [_helper_make_request("data/T@y", _FlockLockMode.WRITE)], view
    )
    removed.unlink()
    opened = _helper_opened(link)

    assert (_helper_errno(predicted), opened) == (errno.ENOENT, errno.ENOENT)
    assert predicted is not None
    assert predicted.filename == str(link)


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        pytest.param("{name}/", errno.EISDIR, id="itself-as-a-directory"),
        pytest.param("x.lock/", errno.EISDIR, id="missing-as-a-directory"),
        pytest.param("../f/", errno.EISDIR, id="file-as-a-directory"),
        pytest.param("nothere/../w.lock", errno.ENOENT, id="dotdot-past-a-missing-name"),
        pytest.param("../f/../w.lock", errno.ENOTDIR, id="dotdot-past-a-file"),
        pytest.param("d/../w.lock", None, id="dotdot-past-a-directory"),
        pytest.param("../real/x.lock", None, id="missing-in-a-directory"),
    ],
)
def test_flock_foresees_the_open_of_a_lock_link_written_by_name(
    tmp_path: pathlib.Path, body: str, expected: int | None
) -> None:
    """A lock file that is a symlink whose body names its target by name alone: a trailing
    slash, which makes the open refuse to create a file (``EISDIR``) whatever stands there, or a
    ``..`` past a component that is missing or no directory, which the kernel's walk refuses
    where ``os.path.realpath`` goes on. The check the run's predictions make (``open_problem``)
    meets the error the run's open meets, or none where the open makes the file."""
    (tmp_path / "f").write_text("")
    (tmp_path / "real").mkdir()
    lock_dir = tmp_path / "locks"
    (lock_dir / "d").mkdir(parents=True)
    link = _flock_mod.lock_path(lock_dir, "first")
    link.symlink_to(body.format(name=link.name))

    predicted = _flock_mod.open_problem(link, workspace.DISK)
    opened = _helper_opened(link)

    assert (_helper_errno(predicted), opened) == (expected, expected)


def test_flock_crash_recovery_fd_close(tmp_path: pathlib.Path) -> None:
    svc = _FlockLockService(tmp_path / "locks")
    key = "crash/test"

    handle = svc.acquire_many([_helper_make_request(key, _FlockLockMode.WRITE)])
    fd, _key = handle._fds[0]
    os.close(fd)

    with svc.acquire_many([_helper_make_request(key, _FlockLockMode.WRITE)]):
        pass
