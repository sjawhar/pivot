"""The fingerprint caches are saved best-effort, so a read command never waits a pivot write's
30 s for another process's state-database write lock."""

from __future__ import annotations

import fcntl
import logging
import multiprocessing
import os
import pathlib
import signal
import sys
import threading
import time
import typing
from typing import IO, TYPE_CHECKING, Any
from unittest import mock

import pytest
from tests import helpers

from pivot import discovery, exceptions, fingerprint, project
from pivot.storage import state

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from types import TracebackType
_AST_ENTRY: fingerprint.AstHashEntry = ("stage.py", "0" * 16, "my_stage", "3.13", 1, "a" * 16)
_AST_ENTRY_V2: fingerprint.AstHashEntry = ("stage.py", "0" * 16, "my_stage", "3.13", 1, "b" * 16)
_AST_ENTRY_OTHER: fingerprint.AstHashEntry = ("other.py", "1" * 16, "other", "3.13", 1, "c" * 16)
_MANIFEST_KEY = b"sm:my_stage\x00mod\x00my_stage\x00" + b"0" * 16 + b"\x003.13\x001"
_MANIFEST_ENTRY = (_MANIFEST_KEY, b'{"m": {"self:my_stage": "v1"}, "s": {"stage.py": "0"}}')
_MANIFEST_ENTRY_V2 = (_MANIFEST_KEY, b'{"m": {"self:my_stage": "v2"}, "s": {"stage.py": "0"}}')
_MANIFEST_ENTRY_OTHER = (
    b"sm:other_stage\x00mod\x00other\x00" + b"1" * 16 + b"\x003.13\x001",
    b'{"m": {}, "s": {}}',
)


@pytest.fixture
def state_dir(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[pathlib.Path]:
    """A state directory with an empty database, which the flushes write to, and no pending
    write left behind for another test."""
    path = tmp_path / ".pivot"
    with state.StateDB(path):
        pass
    monkeypatch.setattr(
        fingerprint, "_pending_ast_writes", dict[pathlib.Path, list[fingerprint.AstHashEntry]]()
    )
    monkeypatch.setattr(
        fingerprint, "_pending_manifest_writes", dict[pathlib.Path, list[tuple[bytes, bytes]]]()
    )
    yield path


def _queue_ast(path: pathlib.Path) -> None:
    fingerprint._pending_ast_writes.setdefault(path, []).append(_AST_ENTRY)


def _queue_manifest(path: pathlib.Path) -> None:
    fingerprint._pending_manifest_writes.setdefault(path, []).append(_MANIFEST_ENTRY)


def _helper_keys(path: pathlib.Path, prefix: bytes) -> list[bytes]:
    with state.StateDB(path, readonly=True) as state_db:
        return [key for key, _ in state_db.iter_prefix(prefix)]


@pytest.mark.parametrize(
    ("flush", "queue", "prefix", "message"),
    [
        pytest.param(
            fingerprint.flush_ast_hash_cache,
            _queue_ast,
            b"fp:",
            "Not saving 1 AST hashes",
            id="ast-hashes",
        ),
        pytest.param(
            fingerprint.flush_manifest_cache,
            _queue_manifest,
            b"sm:",
            "Not saving 1 manifest entries",
            id="manifests",
        ),
    ],
)
def test_a_flush_gives_up_after_2_s_of_a_held_write_lock_and_retries_later(
    state_dir: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
    flush: Callable[[], None],
    queue: Callable[[pathlib.Path], None],
    prefix: bytes,
    message: str,
) -> None:
    """While another process holds the write lock, a fingerprint flush gives up after 2 s, well
    inside a pivot write's own 30 s, writes nothing and says so in a debug log. The entries stay
    pending, so the next flush saves them once the lock is free."""
    queue(state_dir)
    ctx = multiprocessing.get_context("spawn")
    held, release = ctx.Event(), ctx.Event()
    holder = ctx.Process(target=helpers.hold_write_lock, args=(str(state_dir), held, release))
    holder.start()
    try:
        assert held.wait(30), "The holder took the write lock"
        started = time.monotonic()
        with caplog.at_level(logging.DEBUG, logger="pivot.storage.state"):
            flush()
        budget = time.monotonic() - started
    finally:
        release.set()
        holder.join(30)

    assert 2.0 <= budget < 3.0
    assert message in caplog.text
    assert _helper_keys(state_dir, prefix) == [], "A locked database is left as it was"

    flush()
    assert _helper_keys(state_dir, prefix) != [], "With the lock free, the flush saves"


@pytest.mark.parametrize(
    ("flush", "queue", "prefix"),
    [
        pytest.param(
            fingerprint.flush_ast_hash_cache,
            _queue_ast,
            b"fp:",
            id="ast-hashes",
        ),
        pytest.param(
            fingerprint.flush_manifest_cache,
            _queue_manifest,
            b"sm:",
            id="manifests",
        ),
    ],
)
def test_a_flush_with_a_free_lock_saves_its_entries_and_leaves_none_pending(
    state_dir: pathlib.Path,
    flush: Callable[[], None],
    queue: Callable[[pathlib.Path], None],
    prefix: bytes,
) -> None:
    """The ordinary path is unchanged: the entries are written and nothing stays pending."""
    queue(state_dir)

    flush()

    assert _helper_keys(state_dir, prefix) != []
    assert fingerprint._pending_ast_writes == {}
    assert fingerprint._pending_manifest_writes == {}


def _read_ast_value(path: pathlib.Path) -> str | None:
    with state.StateDB(path, readonly=True) as state_db:
        return state_db.get_ast_hash("stage.py", "0" * 16, "my_stage", "3.13", 1)


def _read_manifest_value(path: pathlib.Path) -> bytes | None:
    with state.StateDB(path, readonly=True) as state_db:
        return state_db.get_raw(_MANIFEST_KEY)


def _read_other_ast_value(path: pathlib.Path) -> str | None:
    with state.StateDB(path, readonly=True) as state_db:
        return state_db.get_ast_hash("other.py", "1" * 16, "other", "3.13", 1)


def _read_other_manifest_value(path: pathlib.Path) -> bytes | None:
    with state.StateDB(path, readonly=True) as state_db:
        return state_db.get_raw(_MANIFEST_ENTRY_OTHER[0])


def _queue_ast_row(path: pathlib.Path, row: fingerprint.AstHashEntry) -> None:
    with fingerprint._pending_writes_lock:
        fingerprint._pending_ast_writes.setdefault(path, list[fingerprint.AstHashEntry]()).append(
            row
        )


def _queue_manifest_row(path: pathlib.Path, row: tuple[bytes, bytes]) -> None:
    with fingerprint._pending_writes_lock:
        fingerprint._pending_manifest_writes.setdefault(path, list[tuple[bytes, bytes]]()).append(
            row
        )


@typing.final
class _PostCommitFile:
    """Delegates every file operation and pauses on context exit after commit and unlock."""

    def __init__(
        self,
        inner: IO[Any],
        entered: threading.Event,
        release: threading.Event,
    ) -> None:
        self._inner = inner
        self._entered = entered
        self._release = release

    def __enter__(self) -> IO[Any]:
        return self._inner.__enter__()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> bool | None:
        result = self._inner.__exit__(exc_type, exc_val, exc_tb)
        self._entered.set()
        assert self._release.wait(10), "post-commit release did not arrive"
        return result

    def __getattr__(self, name: str) -> object:
        return getattr(self._inner, name)


@typing.final
class _LockOpenGate:
    def __init__(
        self,
        target: pathlib.Path,
        real_open: Callable[..., IO[Any]],
        *,
        target_thread_ident: list[int],
        entered: threading.Event,
        release: threading.Event,
        pause_after_commit: bool,
    ) -> None:
        self._target = target
        self._real_open = real_open
        self._target_thread_ident = target_thread_ident
        self._entered = entered
        self._release = release
        self._pause_after_commit = pause_after_commit
        self._triggered = False
        self._lock = threading.Lock()

    def open(
        self,
        path: pathlib.Path,
        mode: str = "r",
        buffering: int = -1,
        encoding: str | None = None,
        errors: str | None = None,
        newline: str | None = None,
    ) -> IO[Any]:
        selected = False
        if (
            path == self._target
            and mode == "a+b"
            and self._target_thread_ident
            and threading.get_ident() == self._target_thread_ident[0]
        ):
            with self._lock:
                if not self._triggered:
                    self._triggered = True
                    selected = True
        if selected and not self._pause_after_commit:
            self._entered.set()
            assert self._release.wait(10), "pre-open release did not arrive"
        handle = self._real_open(path, mode, buffering, encoding, errors, newline)
        if selected and self._pause_after_commit:
            return typing.cast(
                "IO[Any]",
                typing.cast("object", _PostCommitFile(handle, self._entered, self._release)),
            )
        return handle


def _run_flush_recording_thread(
    flush: Callable[[], None],
    thread_ident: list[int],
    errors: list[BaseException],
) -> None:
    thread_ident.append(threading.get_ident())
    try:
        flush()
    except BaseException as exc:
        errors.append(exc)


def _hold_parent_lock_for_fork(locked: threading.Event, release: threading.Event) -> None:
    with fingerprint._pending_writes_lock:
        locked.set()
        release.wait(30)


def _yield_entries[T](entries: list[T], started: list[bool]) -> Iterator[T]:
    started.append(True)
    yield from entries


@pytest.mark.parametrize(
    ("kind", "row", "read_value", "prefix"),
    [
        pytest.param("ast", _AST_ENTRY, _read_ast_value, b"fp:", id="ast-hashes"),
        pytest.param("manifest", _MANIFEST_ENTRY, _read_manifest_value, b"sm:", id="manifests"),
    ],
)
def test_bulk_cache_writes_accept_lazy_iterables(
    state_dir: pathlib.Path,
    kind: str,
    row: Any,
    read_value: Callable[[pathlib.Path], object],
    prefix: bytes,
) -> None:
    """Bulk writes consume lazy rows inside the transaction and skip empty sized inputs."""
    lock_path = state_dir / "state.lmdb" / "pivot-write.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    holder = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with state.StateDB(state_dir, write_timeout=0.0) as state_db:
            if kind == "ast":
                state_db.save_ast_hash_many([])
            else:
                state_db.put_raw_many([])
            started = list[bool]()
            with pytest.raises(exceptions.PivotDBWriteTimeoutError):
                if kind == "ast":
                    state_db.save_ast_hash_many(_yield_entries([row], started))
                else:
                    state_db.put_raw_many(_yield_entries([row], started))
            assert started == [], "lazy iterable was consumed before writer exclusion"
    finally:
        fcntl.flock(holder, fcntl.LOCK_UN)
        os.close(holder)

    with state.StateDB(state_dir) as state_db:
        empty_started = list[bool]()
        if kind == "ast":
            state_db.save_ast_hash_many(_yield_entries([], empty_started))
        else:
            state_db.put_raw_many(_yield_entries([], empty_started))
        assert empty_started == [True]
        assert _helper_keys(state_dir, prefix) == []

        write_started = list[bool]()
        if kind == "ast":
            state_db.save_ast_hash_many(_yield_entries([row], write_started))
        else:
            state_db.put_raw_many(_yield_entries([row], write_started))
        assert write_started == [True]

    assert read_value(state_dir) is not None


@pytest.mark.parametrize(
    (
        "flush",
        "queue_row",
        "row_v1",
        "row_v2",
        "row_other",
        "read_main",
        "read_other",
        "expected_v1",
        "expected_v2",
        "pending_attr",
    ),
    [
        pytest.param(
            fingerprint.flush_ast_hash_cache,
            _queue_ast_row,
            _AST_ENTRY,
            _AST_ENTRY_V2,
            _AST_ENTRY_OTHER,
            _read_ast_value,
            _read_other_ast_value,
            _AST_ENTRY[-1],
            _AST_ENTRY_V2[-1],
            "_pending_ast_writes",
            id="ast-hashes",
        ),
        pytest.param(
            fingerprint.flush_manifest_cache,
            _queue_manifest_row,
            _MANIFEST_ENTRY,
            _MANIFEST_ENTRY_V2,
            _MANIFEST_ENTRY_OTHER,
            _read_manifest_value,
            _read_other_manifest_value,
            _MANIFEST_ENTRY[1],
            _MANIFEST_ENTRY_V2[1],
            "_pending_manifest_writes",
            id="manifests",
        ),
    ],
)
def test_a_flush_acknowledges_only_its_saved_rows(
    state_dir: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    flush: Callable[[], None],
    queue_row: Callable[[pathlib.Path, Any], None],
    row_v1: Any,
    row_v2: Any,
    row_other: Any,
    read_main: Callable[[pathlib.Path], object],
    read_other: Callable[[pathlib.Path], object],
    expected_v1: object,
    expected_v2: object,
    pending_attr: str,
) -> None:
    """Acknowledgment removes only saved rows and never resurrects cleared queues."""
    queue_row(state_dir, row_v1)
    lock_path = state_dir / "state.lmdb" / "pivot-write.lock"
    entered, release = threading.Event(), threading.Event()
    thread_ident = list[int]()
    errors = list[BaseException]()
    gate = _LockOpenGate(
        lock_path,
        pathlib.Path.open,
        target_thread_ident=thread_ident,
        entered=entered,
        release=release,
        pause_after_commit=True,
    )
    with monkeypatch.context() as patched:
        patched.setattr(
            pathlib.Path,
            "open",
            mock.create_autospec(pathlib.Path.open, side_effect=gate.open),
        )
        worker = threading.Thread(
            target=_run_flush_recording_thread,
            args=(flush, thread_ident, errors),
        )
        worker.start()
        try:
            assert entered.wait(10), "flusher did not commit before post-commit pause"
            assert read_main(state_dir) == expected_v1
            queue_row(state_dir, row_v2)
            queue_row(state_dir, row_other)
            release.set()
        finally:
            release.set()
            worker.join(10)
    assert not worker.is_alive()
    assert errors == []
    pending = getattr(fingerprint, pending_attr)
    assert pending == {state_dir: [row_v2, row_other]}

    flush()
    assert read_main(state_dir) == expected_v2
    assert read_other(state_dir) is not None
    assert pending == {}

    # A late acknowledgment after terminal clear or invalidation must not recreate the queue.
    queue_row(state_dir, row_v1)
    entered_clear, release_clear = threading.Event(), threading.Event()
    clear_ident = list[int]()
    clear_errors = list[BaseException]()
    clear_gate = _LockOpenGate(
        lock_path,
        pathlib.Path.open,
        target_thread_ident=clear_ident,
        entered=entered_clear,
        release=release_clear,
        pause_after_commit=True,
    )
    with monkeypatch.context() as patched:
        patched.setattr(
            pathlib.Path,
            "open",
            mock.create_autospec(pathlib.Path.open, side_effect=clear_gate.open),
        )
        worker_clear = threading.Thread(
            target=_run_flush_recording_thread,
            args=(flush, clear_ident, clear_errors),
        )
        worker_clear.start()
        try:
            assert entered_clear.wait(10), "second flusher did not commit before post-commit pause"
            flush()
            fingerprint.flush_and_close()
            release_clear.set()
        finally:
            release_clear.set()
            worker_clear.join(10)
    assert not worker_clear.is_alive()
    assert clear_errors == []
    assert pending == {}

    if pending_attr == "_pending_manifest_writes":
        monkeypatch.setattr(project, "_project_root_cache", state_dir.parent)
        monkeypatch.setattr(fingerprint, "_producing_state_dir", lambda: state_dir)
        queue_row(state_dir, row_v1)
        entered_inv, release_inv = threading.Event(), threading.Event()
        inv_ident = list[int]()
        inv_errors = list[BaseException]()
        inv_gate = _LockOpenGate(
            lock_path,
            pathlib.Path.open,
            target_thread_ident=inv_ident,
            entered=entered_inv,
            release=release_inv,
            pause_after_commit=True,
        )
        with monkeypatch.context() as patched:
            patched.setattr(
                pathlib.Path,
                "open",
                mock.create_autospec(pathlib.Path.open, side_effect=inv_gate.open),
            )
            worker_inv = threading.Thread(
                target=_run_flush_recording_thread,
                args=(flush, inv_ident, inv_errors),
            )
            worker_inv.start()
            try:
                assert entered_inv.wait(10), "manifest flusher did not commit before invalidation"
                fingerprint.invalidate_manifests_for_paths(["stage.py"])
                release_inv.set()
            finally:
                release_inv.set()
                worker_inv.join(10)
        assert not worker_inv.is_alive()
        assert inv_errors == []
        assert pending == {}
        assert read_main(state_dir) is None


@pytest.mark.parametrize(
    "kind", [pytest.param("ast", id="ast-hashes"), pytest.param("manifest", id="manifests")]
)
def test_a_late_flusher_cannot_overwrite_an_acknowledged_replacement(
    state_dir: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
) -> None:
    """A late flusher cannot replay an older snapshot over a replacement commit."""
    lock_path = state_dir / "state.lmdb" / "pivot-write.lock"
    entered, release = threading.Event(), threading.Event()
    thread_ident = list[int]()
    errors = list[BaseException]()
    gate = _LockOpenGate(
        lock_path,
        pathlib.Path.open,
        target_thread_ident=thread_ident,
        entered=entered,
        release=release,
        pause_after_commit=False,
    )

    if kind == "ast":
        _queue_ast_row(state_dir, _AST_ENTRY)
        with monkeypatch.context() as patched:
            patched.setattr(
                pathlib.Path,
                "open",
                mock.create_autospec(pathlib.Path.open, side_effect=gate.open),
            )
            delayed = threading.Thread(
                target=_run_flush_recording_thread,
                args=(fingerprint.flush_ast_hash_cache, thread_ident, errors),
            )
            delayed.start()
            try:
                assert entered.wait(10), "delayed AST flusher did not reach pivot-write.lock open"
                _queue_ast_row(state_dir, _AST_ENTRY_V2)
                fingerprint.flush_ast_hash_cache()
                assert _read_ast_value(state_dir) == _AST_ENTRY_V2[-1]
                assert fingerprint._pending_ast_writes == {}
                release.set()
            finally:
                release.set()
                delayed.join(10)
        assert not delayed.is_alive()
        assert errors == []
        assert _read_ast_value(state_dir) == _AST_ENTRY_V2[-1]
        assert fingerprint._pending_ast_writes == {}
        return

    project_root = state_dir.parent
    (project_root / ".git").mkdir(exist_ok=True)
    (project_root / "late_flush_cfg.py").write_text("VALUE = 'v1'\n")
    (project_root / "pipeline.py").write_text(
        """\
import late_flush_cfg
from pivot import Pipeline, stage


@stage
def run() -> str:
    return late_flush_cfg.VALUE


with Pipeline("s") as pipeline:
    run()
"""
    )
    monkeypatch.setattr(project, "_project_root_cache", project_root)
    monkeypatch.setattr(fingerprint, "_producing_state_dir", lambda: state_dir)
    monkeypatch.setattr(fingerprint, "_state_db", None)
    monkeypatch.setattr(fingerprint, "_state_db_init_attempted", False)
    monkeypatch.setattr(fingerprint, "_state_db_dir", None)
    pipeline = discovery.discover_pipeline(project_root)
    assert pipeline is not None
    stage_fn = pipeline.get_stage("s/run")["func"]
    cfg_mod = sys.modules["late_flush_cfg"]
    try:
        manifest_v1 = fingerprint.get_stage_fingerprint_cached("s/run", stage_fn)
        assert manifest_v1["const:late_flush_cfg.VALUE"] == "'v1'"
        manifest_key = fingerprint._make_manifest_cache_key("s/run", stage_fn)
        with monkeypatch.context() as patched:
            patched.setattr(
                pathlib.Path,
                "open",
                mock.create_autospec(pathlib.Path.open, side_effect=gate.open),
            )
            delayed = threading.Thread(
                target=_run_flush_recording_thread,
                args=(fingerprint.flush_manifest_cache, thread_ident, errors),
            )
            delayed.start()
            try:
                assert entered.wait(10), (
                    "delayed manifest flusher did not reach pivot-write.lock open"
                )
                monkeypatch.setattr(cfg_mod, "VALUE", "v2")
                manifest_v2 = fingerprint.get_stage_fingerprint_cached("s/run", stage_fn)
                assert manifest_v2["const:late_flush_cfg.VALUE"] == "'v2'"
                fingerprint.flush_manifest_cache()
                with state.StateDB(state_dir, readonly=True) as state_db:
                    raw_v2 = state_db.get_raw(manifest_key)
                assert raw_v2 is not None
                assert fingerprint._pending_manifest_writes == {}
                release.set()
            finally:
                release.set()
                delayed.join(10)
        assert not delayed.is_alive()
        assert errors == []
        with state.StateDB(state_dir, readonly=True) as state_db:
            assert state_db.get_raw(manifest_key) == raw_v2
        assert fingerprint._try_manifest_cache_hit("s/run", stage_fn) == manifest_v2
        assert fingerprint._pending_manifest_writes == {}
    finally:
        fingerprint._close_state_db()


def test_a_late_ack_preserves_a_new_equal_row_after_a_different_commit(
    state_dir: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A late v1 acknowledgment keeps a fresh equal row admitted after v2 committed."""
    project_root = state_dir.parent
    (project_root / ".git").mkdir(exist_ok=True)
    (project_root / "aba_cfg.py").write_text("VALUE = 'v1'\n")
    (project_root / "pipeline.py").write_text(
        """\
import aba_cfg
from pivot import Pipeline, stage


@stage
def run() -> str:
    return aba_cfg.VALUE


with Pipeline("s") as pipeline:
    run()
"""
    )
    monkeypatch.setattr(project, "_project_root_cache", project_root)
    monkeypatch.setattr(fingerprint, "_producing_state_dir", lambda: state_dir)
    monkeypatch.setattr(fingerprint, "_state_db", None)
    monkeypatch.setattr(fingerprint, "_state_db_init_attempted", False)
    monkeypatch.setattr(fingerprint, "_state_db_dir", None)
    pipeline = discovery.discover_pipeline(project_root)
    assert pipeline is not None
    stage_fn = pipeline.get_stage("s/run")["func"]
    cfg_mod = sys.modules["aba_cfg"]
    lock_path = state_dir / "state.lmdb" / "pivot-write.lock"
    entered, release = threading.Event(), threading.Event()
    thread_ident = list[int]()
    errors = list[BaseException]()
    gate = _LockOpenGate(
        lock_path,
        pathlib.Path.open,
        target_thread_ident=thread_ident,
        entered=entered,
        release=release,
        pause_after_commit=True,
    )
    try:
        manifest_v1 = fingerprint.get_stage_fingerprint_cached("s/run", stage_fn)
        assert manifest_v1["const:aba_cfg.VALUE"] == "'v1'"
        manifest_key = fingerprint._make_manifest_cache_key("s/run", stage_fn)
        first_row = fingerprint._pending_manifest_writes[state_dir][-1]
        with monkeypatch.context() as patched:
            patched.setattr(
                pathlib.Path,
                "open",
                mock.create_autospec(pathlib.Path.open, side_effect=gate.open),
            )
            late = threading.Thread(
                target=_run_flush_recording_thread,
                args=(fingerprint.flush_manifest_cache, thread_ident, errors),
            )
            late.start()
            try:
                assert entered.wait(10), "v1 flusher did not commit before post-commit pause"
                monkeypatch.setattr(cfg_mod, "VALUE", "v2")
                manifest_v2 = fingerprint.get_stage_fingerprint_cached("s/run", stage_fn)
                assert manifest_v2["const:aba_cfg.VALUE"] == "'v2'"
                fingerprint.flush_manifest_cache()
                assert fingerprint._try_manifest_cache_hit("s/run", stage_fn) == manifest_v2
                assert fingerprint._pending_manifest_writes == {}

                monkeypatch.setattr(cfg_mod, "VALUE", "v1")
                manifest_v1_again = fingerprint.get_stage_fingerprint_cached("s/run", stage_fn)
                assert manifest_v1_again == manifest_v1
                second_row = fingerprint._pending_manifest_writes[state_dir][-1]
                assert second_row == first_row, "ABA premise requires byte-equal replacement row"
                release.set()
            finally:
                release.set()
                late.join(10)
        assert not late.is_alive()
        assert errors == []

        fingerprint.flush_manifest_cache()
        with state.StateDB(state_dir, readonly=True) as state_db:
            assert state_db.get_raw(manifest_key) == first_row[1]
        assert fingerprint._try_manifest_cache_hit("s/run", stage_fn) == manifest_v1
        assert fingerprint._pending_manifest_writes == {}
    finally:
        fingerprint._close_state_db()


# Run externally: a real fork may inherit a lock owned by another parent thread.
def test_a_fork_child_can_flush_after_the_parent_metadata_lock_was_held(
    state_dir: pathlib.Path,
) -> None:
    """A forked child replaces the inherited pending-writes lock and flushes without hanging."""
    _queue_ast_row(state_dir, _AST_ENTRY)
    _queue_manifest_row(state_dir, _MANIFEST_ENTRY)
    locked, release = threading.Event(), threading.Event()
    holder = threading.Thread(target=_hold_parent_lock_for_fork, args=(locked, release))
    holder.start()
    pid = -1
    try:
        assert locked.wait(10), "parent holder did not acquire pending-writes lock"
        pid = os.fork()
        if pid == 0:
            try:
                fingerprint.flush_ast_hash_cache()
                fingerprint.flush_manifest_cache()
                ok = (
                    fingerprint._pending_ast_writes == {}
                    and fingerprint._pending_manifest_writes == {}
                    and _read_ast_value(state_dir) == _AST_ENTRY[-1]
                    and _read_manifest_value(state_dir) == _MANIFEST_ENTRY[1]
                )
                os._exit(0 if ok else 2)
            except BaseException:
                os._exit(3)
    finally:
        release.set()
        holder.join(10)

    assert not holder.is_alive()
    assert pid > 0
    deadline = time.monotonic() + 15.0
    status = None
    while time.monotonic() < deadline:
        waited, raw = os.waitpid(pid, os.WNOHANG)
        if waited == pid:
            status = raw
            break
        time.sleep(0.02)
    if status is None:
        os.kill(pid, signal.SIGKILL)
        os.waitpid(pid, 0)
        pytest.fail("fork child hung on inherited pending-writes lock")
    assert os.waitstatus_to_exitcode(status) == 0
    assert _read_ast_value(state_dir) == _AST_ENTRY[-1]
    assert _read_manifest_value(state_dir) == _MANIFEST_ENTRY[1]


_LOOKUP_PIPELINE = """\
from pivot import Pipeline, stage


@stage
def run() -> str:
    return "value"


with Pipeline("s") as pipeline:
    run()
"""


def test_a_lookup_where_no_database_is_makes_none_and_a_later_one_reads_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stage's manifest is looked up while its state directory holds no database, as a
    prediction looks it up before any run: the lookup misses and makes neither the directory
    nor a database. Once a run's start has made the database and the miss's entry is flushed
    into it, the next lookup in the same process reads it there."""
    project_root = tmp_path / "project"
    (project_root / ".pivot").mkdir(parents=True)
    (project_root / ".git").mkdir()
    (project_root / "pipeline.py").write_text(_LOOKUP_PIPELINE)
    state_dir = tmp_path / "state"
    monkeypatch.setattr(project, "_project_root_cache", project_root)
    monkeypatch.setattr(fingerprint, "_producing_state_dir", lambda: state_dir)
    monkeypatch.setattr(fingerprint, "_state_db", None)
    monkeypatch.setattr(fingerprint, "_state_db_init_attempted", False)
    monkeypatch.setattr(fingerprint, "_state_db_dir", None)
    monkeypatch.setattr(
        fingerprint, "_pending_manifest_writes", dict[pathlib.Path, list[tuple[bytes, bytes]]]()
    )
    pipeline = discovery.discover_pipeline(project_root)
    assert pipeline is not None
    stage_fn = pipeline.get_stage("s/run")["func"]
    try:
        manifest = fingerprint.get_stage_fingerprint_cached("s/run", stage_fn)
        missed = fingerprint._try_manifest_cache_hit("s/run", stage_fn)
        made_before_the_run = state_dir.exists()
        with state.StateDB(state_dir):
            pass
        fingerprint.flush_manifest_cache()
        found = fingerprint._try_manifest_cache_hit("s/run", stage_fn)
    finally:
        fingerprint._close_state_db()

    assert (missed, made_before_the_run) == (None, False), "a lookup made the state directory"
    assert found == manifest, "the lookup after the database was made did not read it"
