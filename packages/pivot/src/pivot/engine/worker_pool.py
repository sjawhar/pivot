from __future__ import annotations

import contextlib
import errno
import functools
import logging
import os
import pathlib
import signal
import threading
import time
import typing
from dataclasses import dataclass, field

import anyio.to_thread
import xxhash

from pivot import discovery, loaded_source
from pivot.executor import admission, worker
from pivot.executor import core as executor_core

_T = typing.TypeVar("_T")

_logger = logging.getLogger(__name__)

# How long hard_cancel waits for a SIGKILLed worker to be reaped; it never blocks pivot's exit.
_KILLED_WORKER_JOIN_S = 5.0

_FileStamp = tuple[int, int, int, int, int] | typing.Literal["under a file"]


def _file_stamp(path: str) -> _FileStamp | None:
    """Return the stat signature and content digest of a user-code file, "under a file" where a
    file stands in its path, or None if it is unreadable.

    The digest catches an edit that leaves every timestamp unchanged: a filesystem with coarse
    timestamps, or one whose server clock lags, can stamp an edit with the time it already had.
    A path no stat reaches because a file stands where a directory of it would (a module of an
    archive no earlier stat reached) stamps as "under a file", not as unreadable, so the workers
    are found stale once that file is gone. Running out of file descriptors is not an unreadable
    file, so it propagates.
    """
    try:
        stat = os.stat(path)
        digest = xxhash.xxh64_intdigest(pathlib.Path(path).read_bytes())
    except NotADirectoryError:
        return "under a file"
    except OSError as e:
        if e.errno in (errno.EMFILE, errno.ENFILE):
            raise
        return None
    return stat.st_mtime_ns, stat.st_size, stat.st_ino, stat.st_ctime_ns, digest


def _stamped_file(path: str) -> str:
    """The file whose stamp stands for user-code file `path`: `path` itself, or, for a module
    zipimport loaded, which reports `<archive>/<member>` as its file where no stat reaches, its
    archive, the first ancestor a stat reaches, so an edit of the archive replaces the workers that
    imported from it and each archive is stamped once however many modules came from it. A path
    no stat reaches for another cause, an archive removed since its member's stat included, stands
    for itself. Running out of file descriptors propagates."""
    reached = path
    while True:
        try:
            os.stat(reached)
        except NotADirectoryError:
            parent = os.path.dirname(reached)
            if parent == reached:
                return path
            reached = parent
        except OSError as e:
            if e.errno in (errno.EMFILE, errno.ENFILE):
                raise
            return path
        else:
            return reached


if typing.TYPE_CHECKING:
    import concurrent.futures
    import multiprocessing as mp
    from collections.abc import Collection
    from multiprocessing.managers import SyncManager

    import loky

    from pivot.storage.lock import ForeseenStores
    from pivot.types import OutputMessage


def refuse_hidden_dependencies(
    loader_modules: Collection[str], foresee: ForeseenStores | None
) -> None:
    """Refuse to start workers that would import a project file in place of a module it hides
    (``admission.refuse_hidden_dependencies``): the check a pool makes before it starts
    workers (``WorkerPool.start``, ``WorkerPool.restart``), on the disk, and each prediction of
    a run that would start them, through ``foresee``, its view of the run's writes before its
    pool starts and its model of the cache. The check measures the children in the environment
    they start in (``view_finder.worker_environment``) and leaves this process's own as it is."""
    admission.refuse_hidden_dependencies(
        discovery.import_session_root(), loader_modules, executor_core.POOL_CHILDREN, foresee
    )


@dataclass(slots=True)
class WorkerPool:
    """Manage engine-lifetime workers and per-run communication with them.

    Workers are reused only while every user-code file they may have imported keeps the stat
    signature and content digest Pivot recorded before they imported it. Stamps are compared
    only with stamps, never with a clock, so a file timestamp that lags the coordinator's clock
    or does not move at all cannot hide an edit.
    """

    _executor: loky.ProcessPoolExecutor | None = None
    _manager: SyncManager | None = None
    _output_queue: mp.Queue[OutputMessage] | None = None
    _shutdown_event: threading.Event | None = None
    _accepting: bool = True
    _in_run: bool = False
    _max_workers: int = 0
    _idle_timeout_s: float | None = None
    # Parent -> (next ping deadline, consumer workers to keep warm). The Engine loop services
    # the deadlines, so a parent costs no thread.
    _keepalives: dict[str, tuple[float, int]] = field(default_factory=dict)
    # Ping futures are grouped by parent so completion and shutdown cancel queued pings.
    _pings: dict[str, list[concurrent.futures.Future[None]]] = field(default_factory=dict)
    # Each user-code file a worker or this process reported
    _reported_files: set[str] = field(default_factory=set)
    # The stamp of each file stamped for a reported one, taken as workers last started, or as a
    # start that kept them first found that file
    _user_code_files: dict[str, _FileStamp | None] = field(default_factory=dict)
    _code_changed: bool = False
    # `loaded_source.token()` when this pool's workers were started: they hold those digests.
    _sources_token: str | None = None

    async def start(
        self,
        *,
        max_workers: int,
        loader_modules: Collection[str],
        idle_timeout_s: float | None = None,
    ) -> None:
        """Start a run without shrinking workers warmed by earlier runs.

        The check of what the workers import (``refuse_hidden_dependencies``), which can wait for
        probe interpreters, runs on a worker thread, so the caller's event loop goes on. The
        executor is acquired after it on the caller's thread: loky 3.7 keeps one per thread.
        Then the run's output-queue manager spawns on a worker thread, so the caller's other
        stages go on settling; a stop that lands meanwhile waits for that spawn.
        """
        if self._in_run:
            return
        await anyio.to_thread.run_sync(
            functools.partial(refuse_hidden_dependencies, loader_modules, foresee=None)
        )
        self._max_workers = max(self._max_workers, max_workers)
        stamped_files = self._stamped_files()
        executor = self._executor
        fresh_workers = True
        if executor is None:
            executor = executor_core.create_executor(
                self._max_workers, idle_timeout_s=idle_timeout_s
            )
        elif (
            self._idle_timeout_s != idle_timeout_s
            or self._has_stale_user_code(stamped_files)
            or self._sources_token != loaded_source.token()
            or not executor_core.is_executor_usable(executor, self._max_workers)
        ):
            executor = self._replace_executor(idle_timeout_s)
        else:
            fresh_workers = False
        # An argument change can make loky replace a live reusable executor during first use.
        # Recheck every acquisition so this pool never keeps its narrowed call queue.
        if not executor_core.is_executor_usable(executor, self._max_workers):
            executor = self._replace_executor(idle_timeout_s)
        if fresh_workers:
            self._restamp_user_code_files(stamped_files)
        self._stamp_coordinator_user_code()
        self._executor = executor
        self._sources_token = loaded_source.token()
        self._idle_timeout_s = idle_timeout_s
        self._output_queue = typing.cast(
            "mp.Queue[OutputMessage]", await anyio.to_thread.run_sync(self._new_output_queue)
        )
        self._shutdown_event = threading.Event()
        self._accepting = True
        self._in_run = True

    def restart(self, *, max_workers: int, loader_modules: Collection[str]) -> None:
        """Replace every worker before a reload starts its next run.

        ``max_workers`` is the reloaded run's width; that many fresh workers start together.
        If starting them fails, the pool holds no executor and the next ``start()`` creates
        one, as on first use. It checks what the workers import first, as ``start()`` does
        (``refuse_hidden_dependencies``).
        """
        refuse_hidden_dependencies(loader_modules, foresee=None)
        self._max_workers = max(self._max_workers, max_workers)
        self._executor = self._replace_executor(self._idle_timeout_s, warm_workers=max_workers)
        self._sources_token = loaded_source.token()
        self._restamp_user_code_files(self._stamped_files())

    def _replace_executor(
        self, idle_timeout_s: float | None, *, warm_workers: int = 0
    ) -> loky.ProcessPoolExecutor:
        """Stop this pool's workers, then return a fresh executor.

        The pool stops the executor it holds rather than asking loky for "the" reusable
        executor: loky 3.7 keeps one per thread, and a watch reload restarts from an anyio
        worker thread, so the executor this pool holds need not be the one loky finds on the
        calling thread. The pool forgets the old executor as soon as it is shut down, so a
        failure starting the fresh workers never leaves it holding one that rejects work.

        A reload warms ``warm_workers`` workers, all started together, before its next run. A
        replacement that ``start()`` makes belongs to that run's critical path, so it warms
        none and lets its submitted stages start every worker they need in parallel.
        """
        if self._executor is not None:
            executor = self._executor
            self._executor = None
            executor.shutdown(wait=True, kill_workers=True)
        if warm_workers:
            executor_core.restart_workers(
                self._max_workers, warm_workers=warm_workers, idle_timeout_s=idle_timeout_s
            )
            return executor_core.create_executor(self._max_workers, idle_timeout_s=idle_timeout_s)
        return executor_core.create_fresh_executor(self._max_workers, idle_timeout_s=idle_timeout_s)

    def _new_output_queue(self) -> object:
        """Return a fresh queue from the engine-lifetime manager, replacing it if unreachable."""
        if self._manager is not None:
            try:
                return self._manager.Queue()
            except (OSError, EOFError) as e:
                _logger.warning(
                    "Output-queue manager unreachable between runs (%r); starting a new one", e
                )
                self._manager.shutdown()
                self._manager = None
        self._manager = executor_core.create_manager()
        return self._manager.Queue()

    @property
    def in_run(self) -> bool:
        """Whether this pool has a queue and accepts dispatches for the current run."""
        return self._in_run

    def record_user_code_files(self, paths: list[str]) -> None:
        """Record the user-code files a worker reports having imported.

        It reads no file, as the engine records a stage's report before it completes the stage:
        each run's start maps every reported file to the one stamped for it. A file mapped to one
        Pivot had not stamped before the worker imported it may have changed in between, so it
        marks the workers stale, and the next run replaces them after stamping it. Files already
        stamped are compared when the next run starts.
        """
        self._reported_files.update(paths)

    def mark_workers_unverified(self) -> None:
        """Replace the workers before the next run: a task ended without reporting its imports."""
        self._code_changed = True

    def _has_stale_user_code(self, stamped_files: set[str]) -> bool:
        """Whether the workers may hold code other than the user code on the disk: a worker
        reported a file with no stamp from before it imported it, a task reported none, or a
        stamped file changed. `stamped_files` is this start's `_stamped_files()`."""
        return (
            self._code_changed
            or not stamped_files <= self._user_code_files.keys()
            or any(_file_stamp(path) != stamp for path, stamp in self._user_code_files.items())
        )

    def _stamped_files(self) -> set[str]:
        """The file stamped for each reported user-code file, mapped again at each run's start, so
        a module whose archive no stat reached once maps to that archive once a stat does."""
        return {_stamped_file(path) for path in self._reported_files}

    def _restamp_user_code_files(self, stamped_files: set[str]) -> None:
        """Stamp every known user-code file, `stamped_files` as `_stamped_files()` gives them,
        before fresh workers can import it."""
        self._user_code_files = {path: _file_stamp(path) for path in stamped_files}
        self._code_changed = False

    def _stamp_coordinator_user_code(self) -> None:
        """Stamp the user code this process imported, before this run's workers can import it."""
        for path in worker.user_code_files():
            if path not in self._reported_files:
                self._reported_files.add(path)
                stamped = _stamped_file(path)
                if stamped not in self._user_code_files:
                    self._user_code_files[stamped] = _file_stamp(stamped)

    def output_queue(self) -> mp.Queue[OutputMessage]:
        """Return the worker output queue."""
        if self._output_queue is None:
            raise RuntimeError("WorkerPool not started")
        return self._output_queue

    def shutdown_event(self) -> threading.Event:
        """Return the shutdown event used by the drain thread."""
        if self._shutdown_event is None:
            raise RuntimeError("WorkerPool not started")
        return self._shutdown_event

    def submit(
        self,
        fn: typing.Callable[..., _T],
        /,
        *args: object,
        prestart_target: int = 0,
        **kwargs: object,
    ) -> concurrent.futures.Future[_T]:
        """Submit work to the underlying executor."""
        if not self._accepting:
            raise RuntimeError("WorkerPool is not accepting new submissions")
        if self._executor is None:
            raise RuntimeError("WorkerPool not started")
        return executor_core.submit(
            self._executor,
            self._max_workers,
            fn,
            *args,
            prestart_target=prestart_target,
            **kwargs,
        )

    def keep_consumers_warm(self, parent: str, worker_count: int) -> None:
        """Keep ``parent``'s pre-started consumer workers from idling out while it runs.

        ``run_due_keepalives`` pings up to ``worker_count`` idle workers every half idle timeout
        until ``release_consumers(parent)`` or the end of the run.
        """
        if worker_count <= 0 or self._idle_timeout_s is None:
            return
        if parent in self._keepalives:
            raise RuntimeError(f"workers already kept warm for {parent!r}")
        self._keepalives[parent] = (time.monotonic() + self._idle_timeout_s / 2, worker_count)

    def run_due_keepalives(self) -> None:
        """Ping pre-started idle workers whose parent has crossed the half-timeout deadline."""
        if not self._keepalives:
            return
        if self._executor is None or self._manager is None or self._idle_timeout_s is None:
            return
        now = time.monotonic()
        for parent, (deadline, worker_count) in list(self._keepalives.items()):
            if deadline > now:
                continue
            pings = min(worker_count, executor_core.idle_worker_count(self._executor))
            if pings > 0:
                barrier = self._manager.Barrier(pings)
                self._pings.setdefault(parent, []).extend(
                    executor_core.submit_to_live_workers(
                        self._executor, executor_core.keepalive_ping, barrier
                    )
                    for _ in range(pings)
                )
            self._keepalives[parent] = (now + self._idle_timeout_s / 2, worker_count)
        self._prune_pings()

    def release_consumers(self, parent: str) -> None:
        """Stop pinging a resolved parent's consumers and cancel queued ping work."""
        self._keepalives.pop(parent, None)
        for ping in self._pings.pop(parent, []):
            _ = ping.cancel()

    def _prune_pings(self) -> None:
        for parent, pings in list(self._pings.items()):
            active = [ping for ping in pings if not ping.done()]
            if active:
                self._pings[parent] = active
            else:
                del self._pings[parent]

    def _stop_keepalives(self) -> None:
        self._keepalives.clear()
        for pings in self._pings.values():
            for ping in pings:
                _ = ping.cancel()
        self._pings.clear()

    def stop_accepting(self) -> None:
        """Stop accepting new submissions without shutting down workers."""
        self._accepting = False

    def end_run(self) -> None:
        """Release this run's queue and flag while keeping workers warm for the next run."""
        self._accepting = False
        self._stop_keepalives()
        self._output_queue = None
        self._shutdown_event = None
        self._in_run = False

    def shutdown(self) -> None:
        """Shut down workers and the manager when the owning Engine exits."""
        self._accepting = False
        self._in_run = False
        self._stop_keepalives()
        if self._executor is not None:
            executor_core.shutdown_executor(self._executor, kill_workers=False)
            self._executor = None
        if self._manager is not None:
            self._manager.shutdown()
            self._manager = None
        self._output_queue = None
        self._shutdown_event = None

    def hard_cancel(self) -> None:
        """Stop workers mid-stage and signal the drain thread to stop.

        Each worker's main thread, where its stage runs, is sent SIGTERM (``worker.terminate``),
        which unwinds its running stage (``worker.unwind_when_stopped``) so the stage's cleanup
        runs, and the worker is given ``worker.TERMINATION_GRACE_S`` to exit; a worker still
        alive then is killed with its descendants.

        The workers are first taken out of loky's executor. Its manager thread takes a worker
        that exits without being asked to for a broken pool and SIGKILLs every worker the
        executor still lists, so the first worker to exit would cut the others' cleanup off.
        Before its grace expires, a worker whose coordinator still lives waits for permission
        to exit (``worker.permit_exit``), so a group SIGTERM cannot end its cleanup early merely
        because an idle sibling received the signal first.

        The stop then waits, at most 5 s in all, for loky's manager thread and the call queue's
        feeder thread (``executor_core.shutdown_executor``), so the call queue's semaphores are
        released here and not on a daemon thread that pivot's exit can stop.
        """
        self._accepting = False
        self._in_run = False
        self._stop_keepalives()
        try:
            if self._executor is not None:
                executor = self._executor
                self._executor = None
                try:
                    self._stop_workers(executor)
                finally:
                    # Only shutdown wakes loky's manager thread once its workers are gone.
                    executor_core.shutdown_executor(executor, kill_workers=True)
        finally:
            if self._manager is not None:
                self._manager.shutdown()
                self._manager = None
            if self._shutdown_event is not None:
                self._shutdown_event.set()
            self._output_queue = None
            self._shutdown_event = None

    @staticmethod
    def _stop_workers(executor: loky.ProcessPoolExecutor) -> None:
        """Take ``executor``'s workers out of it, let each exit (``worker.permit_exit``) and send
        it SIGTERM (``worker.terminate``), and SIGKILL with its descendants any worker still
        alive after ``worker.TERMINATION_GRACE_S``.

        A send that fails is logged and the pass goes on, so one worker can never cost the
        others their signal, or the grace, the join and the SIGKILL that bound every stop."""
        # loky exposes no public list of its worker processes: read its private ``_processes``
        # under ``_processes_management_lock``. A watch reload may have replaced this executor
        # already, which leaves it no lock and no workers.
        with executor._processes_management_lock or contextlib.nullcontext():
            processes = list(executor._processes.values())
            executor._processes.clear()
        for process in processes:
            if process.pid is not None:
                try:
                    # The worker may exit on its own only now that the executor no longer lists
                    # it; the SIGTERM also ends a worker that took a group SIGTERM and waits.
                    worker.permit_exit(process)
                    worker.terminate(process.pid)
                except ProcessLookupError:
                    pass
                except OSError:
                    _logger.exception("Could not send SIGTERM to worker %s", process.pid)
        deadline = time.monotonic() + worker.TERMINATION_GRACE_S
        for process in processes:
            process.join(max(0.0, deadline - time.monotonic()))
        for process in processes:
            if process.pid is not None and process.exitcode is None:
                worker.kill_descendants(process.pid)
                # loky's process object has no kill(); signal the pid directly.
                with contextlib.suppress(ProcessLookupError):
                    os.kill(process.pid, signal.SIGKILL)
                process.join(_KILLED_WORKER_JOIN_S)
