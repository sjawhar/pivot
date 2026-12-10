from __future__ import annotations

import concurrent.futures
import functools
import os
import pathlib
import sys
import time
from typing import TYPE_CHECKING

import anyio
import pytest

from pivot.engine import worker_pool
from pivot.executor import core as executor_core
from pivot.executor import worker
from tests.integration import worker_capacity_probe

if TYPE_CHECKING:
    from collections.abc import Callable


# FileLatch actions can hold a worker for a full guard while the coordinator advances phases.
_MAINTENANCE_IDLE_TIMEOUT_S = 4 * worker_capacity_probe.GUARD_S


def _helper_held_job(entered: str, release: str, value: int) -> tuple[int, int]:
    worker_capacity_probe.write_marker(pathlib.Path(entered), str(os.getpid()))
    worker_capacity_probe.wait_path(release)
    return os.getpid(), value


def keepalive_ping(entered: str, release: str, value: int) -> tuple[int, int]:
    """Ordinary work with ``core.keepalive_ping``'s name, but not its identity."""
    return _helper_held_job(entered, release, value)


def _helper_observe_pool(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    extra, worker_log = worker_capacity_probe.logging_vars(tmp_path)
    for key, value in extra.items():
        monkeypatch.setenv(key, value)
    worker_capacity_probe.record_detail("process_start", argv=sys.orig_argv)
    return worker_log


def _helper_pending_ping(
    pool: worker_pool.WorkerPool, ping: concurrent.futures.Future[None]
) -> bool:
    assert pool._executor is not None
    return any(
        item.future is ping for item in worker._snapshot(pool._executor._pending_work_items.values)
    )


def _helper_start_held_source(
    pool: worker_pool.WorkerPool,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> concurrent.futures.Future[tuple[int, int]]:
    anyio.run(
        functools.partial(
            pool.start,
            max_workers=4,
            loader_modules=(),
            idle_timeout_s=_MAINTENANCE_IDLE_TIMEOUT_S,
        )
    )
    assert pool._manager is not None and pool._executor is not None
    # The real action runs in the SyncManager server, leaving the intrinsic ping untouched.
    monkeypatch.setattr(
        pool._manager,
        "Barrier",
        functools.partial(
            pool._manager.Barrier,
            action=worker_capacity_probe.FileLatch(
                str(tmp_path / "ping.entered"), str(tmp_path / "ping.release")
            ),
        ),
    )
    source = pool.submit(
        _helper_held_job,
        str(tmp_path / "source.entered"),
        str(tmp_path / "source.release"),
        -1,
        prestart_target=2,
    )
    worker_capacity_probe.wait_path(tmp_path / "source.entered")
    initial = set(pool._executor._processes)
    worker_capacity_probe.wait_for_worker_starts(
        tmp_path / "workers.log.trace", initial, os.getpid()
    )
    assert len(initial) == 2, f"source prestart must launch two real workers: {initial}"
    return source


def _helper_release_source(
    source: concurrent.futures.Future[tuple[int, int]], tmp_path: pathlib.Path
) -> None:
    (tmp_path / "source.release").touch()
    assert source.result(timeout=120) == (int((tmp_path / "source.entered").read_text()), -1)


def _helper_queue_ping(pool: worker_pool.WorkerPool) -> concurrent.futures.Future[None]:
    pool.keep_consumers_warm("source", 1)
    # Exercise the real deadline service without waiting half the test-only idle timeout.
    _deadline, worker_count = pool._keepalives["source"]
    pool._keepalives["source"] = (time.monotonic(), worker_count)
    pool.run_due_keepalives()
    pings = pool._pings["source"]
    assert len(pings) == 1
    return pings[0]


def _helper_ping_outcome(ping: concurrent.futures.Future[None]) -> str:
    if ping.cancelled():
        return "cancelled"
    assert ping.result(timeout=120) is None
    return "finished"


def _helper_prepare_no_maintenance(
    pool: worker_pool.WorkerPool, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> list[concurrent.futures.Future[None]]:
    source = _helper_start_held_source(pool, tmp_path, monkeypatch)
    _helper_release_source(source, tmp_path)
    assert not pool._pings
    return list[concurrent.futures.Future[None]]()


def _helper_prepare_released_running(
    pool: worker_pool.WorkerPool, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> list[concurrent.futures.Future[None]]:
    source = _helper_start_held_source(pool, tmp_path, monkeypatch)
    ping = _helper_queue_ping(pool)
    worker_capacity_probe.wait_path(tmp_path / "ping.entered")
    _helper_release_source(source, tmp_path)
    pool.release_consumers("source")
    assert ping.running() and not ping.cancelled()
    return [ping]


def _helper_prepare_queued_ping(
    pool: worker_pool.WorkerPool, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> concurrent.futures.Future[None]:
    source = _helper_start_held_source(pool, tmp_path, monkeypatch)
    # A real Future callback holds loky's manager before it can dispatch the ping.
    source.add_done_callback(
        worker_capacity_probe.FileLatch(
            str(tmp_path / "callback.entered"), str(tmp_path / "callback.release")
        )
    )
    _helper_release_source(source, tmp_path)
    worker_capacity_probe.wait_path(tmp_path / "callback.entered")
    return _helper_queue_ping(pool)


def _helper_prepare_released_cancelled(
    pool: worker_pool.WorkerPool, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> list[concurrent.futures.Future[None]]:
    ping = _helper_prepare_queued_ping(pool, tmp_path, monkeypatch)
    pool.release_consumers("source")
    assert ping.cancelled(), "the held manager must leave the ping cancellable"
    return [ping]


def _helper_prepare_released_removed(
    pool: worker_pool.WorkerPool, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> list[concurrent.futures.Future[None]]:
    source = _helper_start_held_source(pool, tmp_path, monkeypatch)
    ping = _helper_queue_ping(pool)
    worker_capacity_probe.wait_path(tmp_path / "ping.entered")
    _helper_release_source(source, tmp_path)
    (tmp_path / "ping.release").touch()
    assert ping.result(timeout=120) is None
    worker_capacity_probe.wait_until(
        lambda: not _helper_pending_ping(pool, ping),
        "completed ping was not retired by loky",
    )
    pool.release_consumers("source")
    return [ping]


def _helper_prepare_bulk_stop_running(
    pool: worker_pool.WorkerPool, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> list[concurrent.futures.Future[None]]:
    source = _helper_start_held_source(pool, tmp_path, monkeypatch)
    ping = _helper_queue_ping(pool)
    worker_capacity_probe.wait_path(tmp_path / "ping.entered")
    _helper_release_source(source, tmp_path)
    pool._stop_keepalives()
    assert ping.running()
    return [ping]


def _helper_prepare_bulk_stop_cancelled(
    pool: worker_pool.WorkerPool, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> list[concurrent.futures.Future[None]]:
    ping = _helper_prepare_queued_ping(pool, tmp_path, monkeypatch)
    assert not ping.running() and not ping.done(), "the held manager must leave the ping queued"
    pool._stop_keepalives()
    assert ping.cancelled(), "bulk stop must cancel the queued ping"
    return [ping]


def _helper_prepare_next_run_running(
    pool: worker_pool.WorkerPool, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> list[concurrent.futures.Future[None]]:
    source = _helper_start_held_source(pool, tmp_path, monkeypatch)
    assert pool._executor is not None
    executor = pool._executor
    initial = set(executor._processes)
    ping = _helper_queue_ping(pool)
    worker_capacity_probe.wait_path(tmp_path / "ping.entered")
    _helper_release_source(source, tmp_path)
    pool.end_run()
    anyio.run(
        functools.partial(
            pool.start,
            max_workers=4,
            loader_modules=(),
            idle_timeout_s=_MAINTENANCE_IDLE_TIMEOUT_S,
        )
    )
    assert pool._executor is executor, "a healthy next run must retain its executor"
    assert set(executor._processes) == initial, "next run must retain healthy workers"
    assert ping.running()
    return [ping]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads the /proc process table")
@pytest.mark.parametrize(
    (
        "state",
        "prepare",
        "first_job",
        "demand",
        "before_second",
        "simultaneous",
        "expected_workers",
        "pending_at_submission",
        "expected_ping_outcomes",
    ),
    [
        pytest.param(
            "no-maintenance",
            _helper_prepare_no_maintenance,
            _helper_held_job,
            3,
            "job0.entered",
            3,
            3,
            False,
            (),
            id="no-maintenance",
        ),
        pytest.param(
            "released-running",
            _helper_prepare_released_running,
            _helper_held_job,
            2,
            "job0.entered",
            1,
            2,
            True,
            ("finished",),
            id="released-running",
        ),
        pytest.param(
            "released-cancelled",
            _helper_prepare_released_cancelled,
            _helper_held_job,
            2,
            "callback.entered",
            2,
            2,
            True,
            ("cancelled",),
            id="released-cancelled",
        ),
        pytest.param(
            "released-removed",
            _helper_prepare_released_removed,
            _helper_held_job,
            3,
            "job0.entered",
            3,
            3,
            False,
            ("finished",),
            id="released-removed",
        ),
        pytest.param(
            "bulk-stop-running",
            _helper_prepare_bulk_stop_running,
            _helper_held_job,
            2,
            "job0.entered",
            1,
            2,
            True,
            ("finished",),
            id="bulk-stop-running",
        ),
        pytest.param(
            "bulk-stop-cancelled",
            _helper_prepare_bulk_stop_cancelled,
            _helper_held_job,
            2,
            "callback.entered",
            2,
            2,
            True,
            ("cancelled",),
            id="bulk-stop-cancelled",
        ),
        pytest.param(
            "next-run-running",
            _helper_prepare_next_run_running,
            _helper_held_job,
            2,
            "job0.entered",
            1,
            2,
            True,
            ("finished",),
            id="next-run-running",
        ),
        pytest.param(
            "ordinary-same-name",
            _helper_prepare_no_maintenance,
            keepalive_ping,
            3,
            "job0.entered",
            3,
            3,
            False,
            (),
            id="ordinary-same-name",
        ),
    ],
)
def test_maintenance_records_do_not_grow_stage_workers(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    state: str,
    prepare: Callable[
        [worker_pool.WorkerPool, pathlib.Path, pytest.MonkeyPatch],
        list[concurrent.futures.Future[None]],
    ],
    first_job: Callable[[str, str, int], tuple[int, int]],
    demand: int,
    before_second: str,
    simultaneous: int,
    expected_workers: int,
    pending_at_submission: bool,
    expected_ping_outcomes: tuple[str, ...],
) -> None:
    executor_core._cleanup_worker_pool()
    worker_log = _helper_observe_pool(tmp_path, monkeypatch)
    pool = worker_pool.WorkerPool()
    try:
        pings = prepare(pool, tmp_path, monkeypatch)
        assert pool._executor is not None
        pending_ping = [_helper_pending_ping(pool, ping) for ping in pings]
        assert pending_ping == [pending_at_submission] * len(pings), (
            f"{state}: unexpected prepared maintenance records: {pending_ping}"
        )
        worker_capacity_probe.record_detail(
            "maintenance_window",
            state=state,
            initial_workers=sorted(pool._executor._processes),
            pending_ping=pending_ping,
            cancelled=[ping.cancelled() for ping in pings],
        )
        futures = [
            pool.submit(
                first_job, str(tmp_path / "job0.entered"), str(tmp_path / "jobs.release"), 0
            )
        ]
        worker_capacity_probe.wait_path(tmp_path / before_second)
        futures.extend(
            pool.submit(
                _helper_held_job,
                str(tmp_path / f"job{index}.entered"),
                str(tmp_path / "jobs.release"),
                index,
            )
            for index in range(1, demand)
        )
        spawned = set(pool._executor._processes)
        worker_capacity_probe.wait_for_worker_starts(
            tmp_path / "workers.log.trace", spawned, os.getpid()
        )
        pending_ping = [_helper_pending_ping(pool, ping) for ping in pings]
        assert pending_ping == [pending_at_submission] * len(pings), (
            f"{state}: maintenance retirement changed before the ordinary submission: {pending_ping}"
        )
        worker_capacity_probe.record_detail(
            "ordinary_submission",
            state=state,
            workers=sorted(spawned),
            pending_ping=pending_ping,
        )
        assert len(spawned) == expected_workers, (
            f"{state}: expected {expected_workers} real workers, observed {len(spawned)}: "
            f"{sorted(spawned)}"
        )
        (tmp_path / "callback.release").touch()
        for index in range(simultaneous):
            worker_capacity_probe.wait_path(tmp_path / f"job{index}.entered")
        held = {
            int((tmp_path / f"job{index}.entered").read_text()) for index in range(simultaneous)
        }
        assert len(held) == simultaneous, f"ordinary jobs did not hold distinct workers: {held}"
        for pid in spawned:
            worker_capacity_probe.live_identity(pid, os.getpid())
        (tmp_path / "ping.release").touch()
        (tmp_path / "jobs.release").touch()
        results = [future.result(timeout=120) for future in futures]
        assert [value for _pid, value in results] == list(range(demand))
        assert {pid for pid, _value in results} <= spawned
        assert tuple(_helper_ping_outcome(ping) for ping in pings) == expected_ping_outcomes
        assert worker_capacity_probe.started_workers(worker_log) == expected_workers
        assert (
            len(worker_capacity_probe.direct_workers(tmp_path / "workers.log.trace", os.getpid()))
            == expected_workers
        )
        pool.end_run()
    finally:
        for name in ("source.release", "ping.release", "callback.release", "jobs.release"):
            (tmp_path / name).touch()
        pool.shutdown()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads the /proc process table")
@pytest.mark.parametrize(
    "demand",
    [pytest.param(2, id="C-1"), pytest.param(3, id="C"), pytest.param(4, id="C+1")],
)
@pytest.mark.parametrize(
    ("prestart", "expected_floor"),
    [
        pytest.param({}, 0, id="absent"),
        pytest.param({"prestart_target": 3}, 3, id="C"),
        pytest.param({"prestart_target": 4}, 3, id="C+1"),
    ],
)
def test_stage_demand_and_prestarts_keep_the_worker_ceiling(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    demand: int,
    prestart: dict[str, int],
    expected_floor: int,
) -> None:
    executor_core._cleanup_worker_pool()
    worker_log = _helper_observe_pool(tmp_path, monkeypatch)
    pool = worker_pool.WorkerPool()
    try:
        anyio.run(functools.partial(pool.start, max_workers=3, loader_modules=()))
        futures = [
            pool.submit(
                _helper_held_job,
                str(tmp_path / f"job{index}.entered"),
                str(tmp_path / "release"),
                index,
                **prestart,
            )
            for index in range(demand)
        ]
        assert pool._executor is not None
        spawned = set(pool._executor._processes)
        worker_capacity_probe.wait_for_worker_starts(
            tmp_path / "workers.log.trace", spawned, os.getpid()
        )
        for index in range(min(demand, 3)):
            worker_capacity_probe.wait_path(tmp_path / f"job{index}.entered")
        held = {
            int((tmp_path / f"job{index}.entered").read_text()) for index in range(min(demand, 3))
        }
        assert len(held) == min(demand, 3), f"ordinary demand did not run together: {held}"
        expected = min(3, max(demand, expected_floor))
        assert len(spawned) == expected, f"expected {expected} workers, spawned {spawned}"
        assert worker_capacity_probe.started_workers(worker_log) == expected
        for pid in spawned:
            worker_capacity_probe.live_identity(pid, os.getpid())
        (tmp_path / "release").touch()
        results = [future.result(timeout=120) for future in futures]
        assert [value for _pid, value in results] == list(range(demand))
        assert {pid for pid, _value in results} <= spawned
        pool.end_run()
    finally:
        (tmp_path / "release").touch()
        pool.shutdown()
