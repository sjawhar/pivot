"""The pool's stamps of the user code its workers imported: what marks the workers stale before a
run, and what no file error may do while a stage completes or a run starts."""

from __future__ import annotations

import errno
import functools
import os
import zipfile
from typing import TYPE_CHECKING, Any

import anyio
import pytest

from pivot.engine import worker_pool
from pivot.engine.worker_pool import WorkerPool
from pivot.executor import core as executor_core
from pivot.executor import worker

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable

    import pytest_mock


class _HelperExecutor:
    """An executor that runs no worker: its shutdown is noted in `log`."""

    def __init__(self, log: list[str]) -> None:
        self._log: list[str] = log

    def shutdown(self, wait: bool = True, kill_workers: bool = False) -> None:
        self._log.append("shutdown")


class _HelperManager:
    """An output-queue manager that starts no process."""

    def Queue(self, maxsize: int = 0) -> object:  # noqa: N802 - SyncManager's method name
        return object()

    def shutdown(self) -> None:
        pass


class _HelperExecutors:
    """Stand-ins for loky's executors and for the workers a restart warms. `log` notes, in order,
    each executor made, each shut down and each warming of workers; `on_next_new`, where set,
    runs once, as the next executor is made."""

    def __init__(self) -> None:
        self.log: list[str] = []
        self.on_next_new: Callable[[], object] | None = None

    def new(self, max_workers: int, *, idle_timeout_s: float | None = None) -> _HelperExecutor:
        hook, self.on_next_new = self.on_next_new, None
        if hook is not None:
            hook()
        self.log.append("new executor")
        return _HelperExecutor(self.log)

    def restart_workers(
        self, max_workers: int, *, warm_workers: int = 1, idle_timeout_s: float | None
    ) -> None:
        self.log.append("restart workers")


@pytest.fixture
def executors(
    monkeypatch: pytest.MonkeyPatch, mocker: pytest_mock.MockerFixture
) -> _HelperExecutors:
    """Run start and restart without child processes: import admission, executor factories,
    worker warming and output-queue management are stand-ins; `is_executor_usable` always
    returns True, and `worker.user_code_files` reports no coordinator imports."""
    made = _HelperExecutors()
    monkeypatch.setattr(
        worker_pool,
        "refuse_hidden_dependencies",
        mocker.create_autospec(worker_pool.refuse_hidden_dependencies, return_value=None),
    )
    monkeypatch.setattr(
        executor_core,
        "create_executor",
        mocker.create_autospec(executor_core.create_executor, side_effect=made.new),
    )
    monkeypatch.setattr(
        executor_core,
        "create_fresh_executor",
        mocker.create_autospec(executor_core.create_fresh_executor, side_effect=made.new),
    )
    monkeypatch.setattr(
        executor_core,
        "restart_workers",
        mocker.create_autospec(executor_core.restart_workers, side_effect=made.restart_workers),
    )
    monkeypatch.setattr(
        executor_core,
        "is_executor_usable",
        mocker.create_autospec(executor_core.is_executor_usable, return_value=True),
    )
    monkeypatch.setattr(
        executor_core,
        "create_manager",
        mocker.create_autospec(executor_core.create_manager, side_effect=_HelperManager),
    )
    monkeypatch.setattr(
        worker, "user_code_files", mocker.create_autospec(worker.user_code_files, return_value=[])
    )
    return made


def _helper_run(pool: WorkerPool) -> None:
    """Start a run on `pool` and end it, as the engine does around each run."""
    anyio.run(functools.partial(pool.start, max_workers=1, loader_modules=()))
    pool.end_run()


def _helper_no_descriptors(error: int, *_args: object, **_kwargs: object) -> os.stat_result:
    """A stat that finds no file descriptor free: `error` is `EMFILE` for the process's limit,
    `ENFILE` for the system's."""
    raise OSError(error, os.strerror(error))


@pytest.mark.parametrize(
    "error", [pytest.param(errno.EMFILE, id="EMFILE"), pytest.param(errno.ENFILE, id="ENFILE")]
)
@pytest.mark.parametrize("stamp", [worker_pool._file_stamp, worker_pool._stamped_file])
def test_running_out_of_descriptors_is_no_unreadable_user_code_file(
    monkeypatch: pytest.MonkeyPatch, stamp: Callable[[str], object], error: int
) -> None:
    """Running out of descriptors, in the process or in the system, as a user-code file is
    stamped, or mapped to the file stamped for it, propagates rather than reading as an
    unreadable (changed) file."""
    monkeypatch.setattr(os, "stat", functools.partial(_helper_no_descriptors, error))
    with pytest.raises(OSError) as raised:
        stamp(__file__)

    assert raised.value.errno == error, "the stat's own error did not propagate"


def _helper_archive_member(tmp_path: pathlib.Path) -> tuple[pathlib.Path, str]:
    """`lib.zip` under `tmp_path`, holding `mod.py` and `other.py`, and the file of `mod.py` as
    zipimport reports it, `<archive>/<member>`, which no stat reaches."""
    archive = tmp_path / "lib.zip"
    with zipfile.ZipFile(archive, "w") as written:
        written.writestr("mod.py", "VALUE = 1\n")
        written.writestr("other.py", "VALUE = 2\n")
    return archive, str(archive / "mod.py")


def _helper_stat_failing(
    archive: str,
    stat: Callable[..., os.stat_result],
    path: str | os.PathLike[str],
    *args: Any,
    **kwargs: Any,
) -> os.stat_result:
    """`stat` of `path`, but for `archive`, whose stat fails as a removed file's does: the archive
    gone between the stat of a member's path and the stat of the archive."""
    if os.fspath(path) == archive:
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), archive)
    return stat(path, *args, **kwargs)


def _helper_ended(call: Callable[[], object]) -> object:
    """What `call` returned, or the type of the `OSError` it raised."""
    try:
        return call()
    except OSError as error:
        return type(error).__name__


def test_an_archive_whose_stat_fails_after_its_members_as_a_start_maps_it_replaces_the_workers(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, executors: _HelperExecutors
) -> None:
    """A worker reports a module zipimport loaded from `lib.zip`, and as the next start maps what
    the workers imported, the archive's stat fails as a removed file's does, just after the
    stat of the member's file: the start raises nothing, and as no stamp from before the workers
    imported the module covers it, it replaces them."""
    archive, member = _helper_archive_member(tmp_path)
    pool = WorkerPool()
    _helper_run(pool)
    pool.record_user_code_files([member])
    monkeypatch.setattr(os, "stat", functools.partial(_helper_stat_failing, str(archive), os.stat))
    started = _helper_ended(functools.partial(_helper_run, pool))

    assert (started, executors.log) == (None, ["new executor", "shutdown", "new executor"])


def test_recording_a_workers_user_code_files_reads_no_file(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, executors: _HelperExecutors
) -> None:
    """The engine records a stage's reported user-code files before it completes the stage, so
    the record reads no file: running out of descriptors as it would stat the module's file, or
    its archive, raises nothing there, and the next run's start replaces the workers."""
    _, member = _helper_archive_member(tmp_path)
    pool = WorkerPool()
    _helper_run(pool)
    with monkeypatch.context() as patched:
        patched.setattr(os, "stat", functools.partial(_helper_no_descriptors, errno.EMFILE))
        recorded = _helper_ended(functools.partial(pool.record_user_code_files, [member, __file__]))
    _helper_run(pool)

    assert (recorded, executors.log) == (None, ["new executor", "shutdown", "new executor"])


def test_a_newly_reported_module_of_an_archive_already_stamped_leaves_the_workers_current(
    tmp_path: pathlib.Path, executors: _HelperExecutors
) -> None:
    """A worker reports a second module of an archive whose stamp was taken before it imported
    it: the stamp covers it, so the next start keeps the workers, and the start after the
    archive changes replaces them."""
    archive, member = _helper_archive_member(tmp_path)
    pool = WorkerPool()
    pool.record_user_code_files([member])
    _helper_run(pool)
    pool.record_user_code_files([str(archive / "other.py")])
    _helper_run(pool)
    kept = executors.log.copy()
    archive.write_bytes(archive.read_bytes() + b"\0")
    _helper_run(pool)

    assert (kept, executors.log) == (
        ["new executor"],
        ["new executor", "shutdown", "new executor"],
    )


def test_an_archive_gone_as_the_pool_starts_marks_the_workers_stale_once_it_is_back(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, executors: _HelperExecutors
) -> None:
    """The pool's start stamps a module this process imported from `lib.zip` while the archive's
    stat fails just after the member's: the start raises nothing, so no stage fails, and once the
    archive's stat succeeds again the module maps to the archive, which no stamp covers, so the
    next start replaces the workers."""
    archive, member = _helper_archive_member(tmp_path)
    monkeypatch.setattr(worker, "user_code_files", lambda: [member])
    pool = WorkerPool()
    with monkeypatch.context() as patched:
        patched.setattr(os, "stat", functools.partial(_helper_stat_failing, str(archive), os.stat))
        started = _helper_ended(functools.partial(_helper_run, pool))
    _helper_run(pool)

    assert (started, executors.log) == (None, ["new executor", "shutdown", "new executor"])


def _helper_no_directory(
    stats: list[str],
    stat: Callable[..., os.stat_result],
    path: str | os.PathLike[str],
    *args: Any,
    **kwargs: Any,
) -> os.stat_result:
    """Record `path` in `stats` and find no directory there, until the ninth path, which `stat`
    stats, so a walk that goes on past the root ends."""
    stats.append(os.fspath(path))
    if len(stats) > 8:
        return stat(path, *args, **kwargs)
    raise NotADirectoryError(errno.ENOTDIR, os.strerror(errno.ENOTDIR), os.fspath(path))


def test_a_path_whose_every_ancestor_is_no_directory_stands_for_itself(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Where no ancestor of a user-code file up to the root is reached, the file stands for
    itself rather than the walk going on past the root."""
    stats = list[str]()
    monkeypatch.setattr(os, "stat", functools.partial(_helper_no_directory, stats, os.stat))

    assert (worker_pool._stamped_file("/a/b/c.py"), stats) == (
        "/a/b/c.py",
        ["/a/b/c.py", "/a/b", "/a", "/"],
    )


def test_an_archive_written_back_after_the_starts_mapping_and_gone_again_marks_the_workers_stale(
    tmp_path: pathlib.Path, executors: _HelperExecutors
) -> None:
    """A start maps a module a worker reported from `lib.zip` while the archive is absent, so the
    module stands for itself; the archive is written back as the start makes its fresh workers,
    before it stamps what they may import, and is gone again by the next start. The fresh
    workers may hold the written-back archive's code, so the next start replaces them."""
    archive, member = _helper_archive_member(tmp_path)
    data = archive.read_bytes()
    archive.unlink()
    pool = WorkerPool()
    pool.record_user_code_files([member])
    executors.on_next_new = functools.partial(archive.write_bytes, data)
    _helper_run(pool)
    archive.unlink()
    _helper_run(pool)

    assert executors.log == ["new executor", "shutdown", "new executor"]


def _helper_mapping(
    mapped: list[str], log: list[str], stamped_file: Callable[[str], str], path: str
) -> str:
    """`stamped_file(path)`, noting `path` in `mapped` and the mapping in `log`."""
    mapped.append(path)
    log.append("map")
    return stamped_file(path)


def _helper_step(mapped: list[str], log: list[str]) -> tuple[list[str], list[str]]:
    """The paths mapped, sorted, and what `log` noted, since the last step; both are cleared."""
    step = (sorted(mapped), log.copy())
    mapped.clear()
    log.clear()
    return step


def test_each_start_maps_each_reported_file_once_for_its_stale_check_and_its_stamps(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, executors: _HelperExecutors
) -> None:
    """A start maps each reported user-code file to the file stamped for it once, before it
    decides whether to keep the workers, so the stale check and the stamps of fresh workers use
    one mapping, whether the start makes the first workers, keeps them or replaces them; a
    restart maps each file once to stamp its fresh workers."""
    archive, member = _helper_archive_member(tmp_path)
    plain = tmp_path / "plain.py"
    plain.write_text("X = 1\n")
    reported = sorted([member, str(archive / "other.py"), str(plain)])
    mapped = list[str]()
    monkeypatch.setattr(
        worker_pool,
        "_stamped_file",
        functools.partial(_helper_mapping, mapped, executors.log, worker_pool._stamped_file),
    )
    pool = WorkerPool()
    pool.record_user_code_files(reported)
    _helper_run(pool)
    first = _helper_step(mapped, executors.log)
    _helper_run(pool)
    kept = _helper_step(mapped, executors.log)
    plain.write_text("X = 2\n")
    _helper_run(pool)
    replaced = _helper_step(mapped, executors.log)
    pool.restart(max_workers=1, loader_modules=())
    restarted, _ = _helper_step(mapped, executors.log)

    maps = ["map"] * len(reported)
    assert (first, kept, replaced) == (
        (reported, [*maps, "new executor"]),
        (reported, maps),
        (reported, [*maps, "shutdown", "new executor"]),
    )
    assert restarted == reported
