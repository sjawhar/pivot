"""Scratch collector of a one-off pivot coordinator attribution diagnostic; never product source.

A ``.pth`` line in a measured venv imports this module at interpreter start. It does nothing
unless ``DIAG6_OUT`` names a directory, ``DIAG6_LEVEL`` is ``coarse`` or ``fine``, and the process
is the ``pivot`` console script itself (``sys.orig_argv[1]`` ends in ``/pivot``): worker
processes and unmeasured commands import it and stay untouched.

When active it installs a meta-path hook that, as each target module finishes loading, replaces
named functions with wrappers (``TARGETS``; ``fine`` adds the per-call targets). Every wrapped
call becomes one record:

- a synchronous call: its thread CPU (``time.thread_time_ns``) inclusive, and exclusive of the
  wrapped calls nested in it on the same thread, and its wall time;
- a coroutine: the thread CPU of each synchronous step (each ``send``/``throw`` into it), summed,
  exclusive of wrapped calls nested inside those steps, the wall time of those steps (their wall
  minus their CPU is time off the CPU inside a step: the GIL, a blocking call), its number of
  steps and its elapsed time; the CPU the event loop spends on other tasks between its steps is
  not its work;
- a thread hop (``anyio.to_thread.run_sync``): the callable's thread CPU on the worker thread,
  labelled with the phase and stage of the call that asked for the hop.

Each record carries its call id, the id of the wrapped call on the thread's stack when it began
(direct nesting) and of the wrapped call whose context it inherited (``contextvars``: a task
spawned or a hop asked for inside it), the thread, the stage, the phase, a label read from the
arguments before the call, an outcome read from the call, its status and begin and end sequence
numbers. A call still open at the dump, a generator included, is listed in ``open_calls``. The
collector's bookkeeping CPU between its clock reads is kept per thread in ``self_ns`` and excluded
from every record and from the caller's exclusive CPU. What it spends outside those reads (the
wrapper's own call, coroutine and generator construction, the last ``charge``) lands in the
caller; ``diag6_validate.py`` measures that residual per wrapped call.

The thread ledger holds each thread's total CPU: at its end for a thread that ends
(``threading.Thread._bootstrap_inner``), and from its CPU clock (``pthread_getcpuclockid``) for
a thread alive at a snapshot. A snapshot reads a thread's clock only for the main thread or a
thread started through the patched ``_bootstrap_inner``, whose exit waits on the same lock;
any other thread's clock is unreadable. Snapshots, with the collector's own CPU so far per
thread, are taken at the start and the end of each engine run (``Engine._orchestrate_execution``)
and at exit. At exit (the first atexit handler registered, so the last to run) it writes
``<DIAG6_OUT>/<pid>.json``.

``install(force=True)`` and ``dump(path)`` are also used by the validation script.
"""

from __future__ import annotations

import os
import sys

_OUT = os.environ.get("DIAG6_OUT")
_LEVEL = os.environ.get("DIAG6_LEVEL")


def _is_pivot_cli() -> bool:
    argv = getattr(sys, "orig_argv", [])
    return len(argv) > 1 and os.path.basename(argv[1]) == "pivot"


# (module, qualified name, kind, phase, level). kind: "sync", "async", "gen" or "hop".
# phase None inherits the phase of the enclosing context.
TARGETS: tuple[tuple[str, str, str, str | None, str], ...] = (
    # The run window and the main loop
    ("pivot.engine.engine", "Engine._orchestrate_execution", "async", "run", "coarse"),
    ("pivot.engine.engine", "Engine._wait_for_progress", "async", "wait", "coarse"),
    ("pivot.engine.engine", "Engine._collect", "async", "collect", "coarse"),
    ("pivot.engine.engine", "Engine._drain_output_queue", "async", "drain", "coarse"),
    # Readiness scanning
    ("pivot.engine.engine", "Engine._start_ready_stages", "async", "scan", "coarse"),
    ("pivot.engine.engine", "Engine._start_ready_pass", "async", "scan", "coarse"),
    ("pivot.engine.engine", "Engine._can_start_stage", "sync", "scan", "fine"),
    ("pivot.engine.engine", "Engine._stage_names_as_added", "gen", "scan", "fine"),
    # Preparation
    ("pivot.executor.core", "prepare_worker_info", "sync", "prep", "coarse"),
    ("pivot.executor.core", "add_sent_submodules", "sync", "prep", "coarse"),
    ("pivot.registry", "StageRegistry.ensure_fingerprint", "sync", None, "fine"),
    ("pivot.fingerprint", "until_current", "sync", None, "fine"),
    ("pivot.loaded_source", "stage_records", "sync", None, "fine"),
    ("pivot.state_dir", "make_state_dir", "sync", None, "fine"),
    # Deciding: the head's settle
    ("pivot.engine.engine", "Engine._settle_and_dispatch", "async", "settle-task", "coarse"),
    ("pivot.executor.settle", "settle_stage", "sync", "decide", "coarse"),
    ("pivot.executor.settle", "_Settle._locked", "sync", None, "coarse"),
    ("pivot.executor.settle", "_Settle._decide", "sync", None, "coarse"),
    ("pivot.executor.settle", "_Settle._apply", "sync", None, "coarse"),
    ("pivot.storage.state", "save_file_hashes", "sync", None, "coarse"),
    ("pivot.skip", "decide", "sync", None, "fine"),
    # Deciding: the base's coordinator skip check and its thread hops
    ("pivot.engine.engine", "Engine._try_skip_in_coordinator", "async", "decide", "coarse"),
    ("pivot.executor.worker", "can_skip_via_generation", "sync", None, "fine"),
    ("pivot.executor.worker", "hash_dependencies", "sync", None, "fine"),
    ("pivot.skip", "check_stage", "sync", None, "fine"),
    # The role of a file hash: the head's dependency observation (its outputs go through
    # restore_outputs_to_hashes, as the base's do; the base's dependencies through hash_dependencies)
    ("pivot.explain", "WorkspaceObserver.dependency_hashes", "sync", None, "fine"),
    # Shared by both deciders
    ("pivot.storage.artifact_lock", "LocalFlockLockService.acquire_many", "sync", None, "coarse"),
    ("pivot.storage.lock", "StageLock.read", "sync", None, "fine"),
    ("pivot.executor.worker", "restore_outputs_to_hashes", "sync", None, "fine"),
    ("pivot.executor.worker", "record_membership", "sync", None, "fine"),
    ("pivot.storage.cache", "hash_file", "sync", None, "fine"),
    ("pivot.storage.cache", "_hash_contents", "sync", None, "fine"),
    ("anyio.to_thread", "run_sync", "hop", None, "coarse"),
    # Results, state transitions and events
    ("pivot.engine.engine", "Engine._set_stage_state", "async", "state", "coarse"),
    ("pivot.engine.engine", "Engine._complete_stage", "async", "complete", "coarse"),
    ("pivot.engine.engine", "Engine._record_cached_stage", "async", "complete", "coarse"),
    ("pivot.engine.engine", "Engine._emit_terminal_stage", "async", "complete", "coarse"),
    ("pivot.engine.engine", "Engine.emit", "async", "emit", "coarse"),
    # Running a stage
    ("pivot.engine.engine", "Engine._dispatch", "async", "dispatch", "coarse"),
    ("pivot.engine.engine", "Engine._ensure_worker_pool", "async", "pool-start", "coarse"),
    ("pivot.engine.engine", "Engine._compute_explanation", "async", "explain", "coarse"),
    ("pivot.engine.worker_pool", "WorkerPool.submit", "sync", "submit", "coarse"),
)
TARGET_MODULES = frozenset(module for module, *_ in TARGETS)

_state: dict[str, object] = {}


def _stage_of(qualname: str, args: tuple[object, ...], kwargs: dict[str, object]) -> str | None:
    """The stage a call is about, read from its arguments; None when it names none."""
    try:
        if qualname in (
            "Engine._can_start_stage",
            "Engine._settle_and_dispatch",
            "Engine._try_skip_in_coordinator",
            "Engine._set_stage_state",
            "Engine._complete_stage",
            "Engine._record_cached_stage",
            "Engine._emit_terminal_stage",
            "Engine._dispatch",
            "Engine._compute_explanation",
            "StageRegistry.ensure_fingerprint",
        ):
            return str(args[1]) if len(args) > 1 else None
        if qualname in ("prepare_worker_info", "add_sent_submodules"):
            info = args[0] if qualname == "prepare_worker_info" else args[1]
            return str(info["name"])  # pyright: ignore[reportIndexIssue]
        if qualname in ("settle_stage", "can_skip_via_generation"):
            return str(args[0]) if args else str(kwargs.get("stage_name"))
        if qualname in ("_Settle._locked", "_Settle._decide", "_Settle._apply"):
            return str(args[0].stage.name)  # pyright: ignore[reportAttributeAccessIssue]
        if qualname == "decide":
            return str(args[0].name)  # pyright: ignore[reportAttributeAccessIssue]
        if qualname == "StageLock.read":
            return str(args[0].stage_name)  # pyright: ignore[reportAttributeAccessIssue]
        if qualname == "WorkerPool.submit":
            return str(args[2]) if len(args) > 2 else None
        if qualname == "Engine.emit":
            event = args[1]
            return str(event.get("stage")) if "stage" in event else None  # pyright: ignore
    except Exception:  # noqa: BLE001
        return "<unreadable>"
    return None


def _capacity(engine: object) -> int:
    """The worker places a pass may still fill: the worker count less running and settling."""
    settling = getattr(engine, "_settling", ())
    return engine._effective_max_workers - len(engine._futures) - len(settling)  # pyright: ignore


def _label_of(qualname: str, args: tuple[object, ...], kwargs: dict[str, object]) -> str | None:
    """A label read from the arguments and the engine's state before the call runs."""
    try:
        if qualname == "Engine._start_ready_stages":
            engine = args[0]
            if engine._scheduler.stop_starting_new:  # pyright: ignore[reportAttributeAccessIssue]
                return "stopped"
            start_lock = getattr(engine, "_start_lock", None)
            if start_lock is not None and start_lock.locked():
                return "reentry"
            return "full" if _capacity(engine) <= 0 else "open"
        if qualname == "Engine._start_ready_pass":
            return "full" if _capacity(args[0]) <= 0 else "open"
        if qualname == "_Settle._locked":
            mode = args[1] if len(args) > 1 else kwargs.get("outs_mode")
            return f"lock-{getattr(mode, 'name', mode)}"
        if qualname == "_Settle._decide":
            return "decide-WRITE" if kwargs.get("read_remote") else "decide-READ"
        if qualname == "LocalFlockLockService.acquire_many":
            requests = args[1] if len(args) > 1 else kwargs.get("requests")
            modes = {getattr(request["mode"], "name", "?") for request in requests}  # pyright: ignore
            return "acquire-WRITE" if "WRITE" in modes else "acquire-READ"
        if qualname == "Engine.emit":
            return f"emit:{args[1].get('type')}"  # pyright: ignore[reportAttributeAccessIssue]
    except Exception:  # noqa: BLE001
        return "<unreadable>"
    return None


def _outcome_of(qualname: str, result: object, args: tuple[object, ...]) -> object:
    """What a call returned or chose, as a JSON value; None when nothing is read."""
    try:
        if qualname in ("Engine._can_start_stage", "Engine._try_skip_in_coordinator"):
            return bool(result)
        if qualname == "can_skip_via_generation":
            return bool(result)
        if qualname == "Engine._start_ready_pass":
            return int(result)  # pyright: ignore[reportArgumentType]
        if qualname == "Engine._set_stage_state":
            return str(getattr(args[2], "name", args[2]))
        if qualname == "prepare_worker_info":
            return "carry" if "loaded_sources" in result else "no-carry"  # pyright: ignore
        if qualname == "stage_records":
            return "carry" if result[1] is not None else "no-carry"  # pyright: ignore
        if qualname == "settle_stage":
            return f"{result.decision.outcome}:{'held' if result.held is not None else 'free'}"  # pyright: ignore
        if qualname == "_Settle._decide":
            return str(result.decision.outcome)  # pyright: ignore[reportAttributeAccessIssue]
        if qualname == "decide":
            return str(result.outcome)  # pyright: ignore[reportAttributeAccessIssue]
        if qualname == "check_stage":
            return "changed" if result["changed"] else "unchanged"  # pyright: ignore
        if qualname == "_Settle._apply":
            return None if result is None else str(result["status"])  # pyright: ignore
        if qualname == "Engine._record_cached_stage":
            return str(args[2])
        if qualname == "Engine._emit_terminal_stage":
            return str(getattr(args[2], "value", args[2]))
        if qualname == "StageLock.read":
            return "absent" if result is None else "read"
    except Exception:  # noqa: BLE001
        return "<unreadable>"
    return None


def install(*, force: bool = False) -> None:
    """Start the collector in this process (``force`` skips the activation test)."""
    import atexit
    import contextvars
    import functools
    import importlib.abc
    import itertools
    import resource
    import threading
    import time

    if _state:
        return
    level = _LEVEL or "fine"
    thread_ns = time.thread_time_ns
    perf_ns = time.perf_counter_ns
    seq = itertools.count()
    tls = threading.local()
    clock_lifetime = threading.RLock()
    ctx: contextvars.ContextVar[tuple[str | None, str | None, int | None]] = (
        contextvars.ContextVar("diag6_ctx", default=(None, None, None))
    )
    records: list[tuple[object, ...]] = []
    self_ns: dict[int, int] = {}
    open_calls: dict[int, tuple[str, int]] = {}
    exited: list[dict[str, object]] = []
    snapshots: list[dict[str, object]] = []
    future_done: list[dict[str, object]] = []
    installed: list[str] = []
    patch_errors: list[str] = []
    usage = resource.getrusage(resource.RUSAGE_SELF)
    _state.update(
        level=level,
        records=records,
        self_ns=self_ns,
        open_calls=open_calls,
        exited=exited,
        snapshots=snapshots,
        future_done=future_done,
        installed=installed,
        patch_errors=patch_errors,
        hook_perf_ns=perf_ns(),
        hook_wall_ns=time.time_ns(),
        hook_main_cpu_ns=thread_ns(),
        hook_process_cpu_s=usage.ru_utime + usage.ru_stime,
    )

    def stack() -> list[list[int]]:
        frames = getattr(tls, "stack", None)
        if frames is None:
            frames = tls.stack = []
        return frames

    def charge(tid: int, ns: int, frames: list[list[int]]) -> None:
        """Book ``ns`` of collector CPU to its thread, and keep it out of the caller's own CPU."""
        self_ns[tid] = self_ns.get(tid, 0) + ns
        if frames:
            frames[-1][1] += ns

    def future_done_at(call_id: int, stage: str | None, future: object) -> None:
        """A submitted stage's future completed: when, on which thread, and how it ended."""
        future_done.append(
            {
                "submit_id": call_id,
                "stage": stage,
                "perf_ns": perf_ns(),
                "tid": threading.get_ident(),
                "seq": next(seq),
                "cancelled": future.cancelled(),  # pyright: ignore[reportAttributeAccessIssue]
            }
        )

    # A frame is [call id, CPU ns of the wrapped calls and collector work nested in it]
    def record_sync(fn, qualname, phase, kind):  # noqa: ANN001, ANN202
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
            c_enter = thread_ns()
            tid = threading.get_ident()
            frames = stack()
            parent = frames[-1][0] if frames else None
            ctx_phase, ctx_stage, ctx_parent = ctx.get()
            stage = _stage_of(qualname, args, kwargs) or ctx_stage
            label = _label_of(qualname, args, kwargs)
            eff_phase = phase or ctx_phase
            call_id = next(seq)
            open_calls[call_id] = (qualname, tid)
            token = ctx.set((eff_phase, stage, call_id))
            frame = [call_id, 0]
            frames.append(frame)
            w0 = perf_ns()
            c0 = thread_ns()
            status = "ok"
            result = None
            try:
                result = fn(*args, **kwargs)
                return result
            except BaseException as exc:
                status = type(exc).__name__
                raise
            finally:
                c1 = thread_ns()
                w1 = perf_ns()
                end = next(seq)
                frames.pop()
                outcome = _outcome_of(qualname, result, args) if status == "ok" else None
                ctx.reset(token)
                incl = c1 - c0
                records.append(
                    (call_id, end, kind, qualname, eff_phase, label, stage, tid, parent,
                     ctx_parent, incl, incl - frame[1], w1 - w0, w1 - w0, w0, 1, outcome, status)
                )
                if qualname == "WorkerPool.submit" and status == "ok":
                    result.add_done_callback(  # pyright: ignore[reportOptionalMemberAccess]
                        functools.partial(future_done_at, call_id, stage)
                    )
                del open_calls[call_id]
                if frames:
                    frames[-1][1] += incl
                c_exit = thread_ns()
                # The caller's frame also excludes this call's own CPU. What runs after c_exit
                # (this charge) is the residual the leak controls measure.
                charge(tid, (c0 - c_enter) + (c_exit - c1), frames)

        return wrapper

    class _Steps:
        """Drives one coroutine, timing each synchronous step of it on its thread."""

        __slots__ = ("coro", "qualname", "phase", "args", "kwargs")

        def __init__(self, coro, qualname, phase, args, kwargs):  # noqa: ANN001
            self.coro = coro
            self.qualname = qualname
            self.phase = phase
            self.args = args
            self.kwargs = kwargs

        def __await__(self):  # noqa: ANN204
            c_pro = thread_ns()
            qualname = self.qualname
            args = self.args
            ctx_phase, ctx_stage, ctx_parent = ctx.get()
            stage = _stage_of(qualname, args, self.kwargs) or ctx_stage
            label = _label_of(qualname, args, self.kwargs)
            eff_phase = self.phase or ctx_phase
            call_id = next(seq)
            tid0 = threading.get_ident()
            open_calls[call_id] = (qualname, tid0)
            frames0 = stack()
            first_parent = frames0[-1][0] if frames0 else None
            frame = [call_id, 0]
            cpu = 0
            step_wall = 0
            steps = 0
            w_first = perf_ns()
            send_value = None
            pending: BaseException | None = None
            status = "ok"
            result = None
            charge(tid0, thread_ns() - c_pro, frames0)
            try:
                while True:
                    c_enter = thread_ns()
                    tid = threading.get_ident()
                    frames = stack()
                    frames.append(frame)
                    token = ctx.set((eff_phase, stage, call_id))
                    w0 = perf_ns()
                    c0 = thread_ns()
                    try:
                        if pending is not None:
                            exc, pending = pending, None
                            yielded = self.coro.throw(exc)
                        else:
                            yielded = self.coro.send(send_value)
                    except StopIteration as stop:
                        result = stop.value
                        return result
                    except BaseException as exc:
                        status = type(exc).__name__
                        raise
                    finally:
                        c1 = thread_ns()
                        w1 = perf_ns()
                        steps += 1
                        cpu += c1 - c0
                        step_wall += w1 - w0
                        ctx.reset(token)
                        frames.pop()
                        if frames:
                            frames[-1][1] += c1 - c0
                        c_exit = thread_ns()
                        charge(tid, (c0 - c_enter) + (c_exit - c1), frames)
                    try:
                        send_value = yield yielded
                    except GeneratorExit:
                        self.coro.close()
                        status = "GeneratorExit"
                        raise
                    except BaseException as exc:  # noqa: BLE001
                        pending = exc
                        send_value = None
            finally:
                c_epi = thread_ns()
                w_end = perf_ns()
                end = next(seq)
                outcome = _outcome_of(qualname, result, args) if status == "ok" else None
                records.append(
                    (call_id, end, "async", qualname, eff_phase, label, stage, tid0, first_parent,
                     ctx_parent, cpu, cpu - frame[1], w_end - w_first, step_wall, w_first, steps,
                     outcome, status)
                )
                open_calls.pop(call_id, None)
                charge(threading.get_ident(), thread_ns() - c_epi, stack())

    def snapshot(at: str) -> None:
        c0 = thread_ns()
        # The registry survives Thread._delete: deregistration and publishing an exit cannot put
        # a thread in neither population, and an OS thread cannot end while this lock is held.
        with clock_lifetime:
            threads = [
                {
                    "name": info["name"],
                    "ident": info["ident"],
                    "native_id": info["native_id"],
                    "cpu_ns": clock_of(info["ident"]),
                }
                for info in live_threads.values()
            ]
            threads.append(
                {
                    "name": main_thread.name,
                    "ident": main_thread.ident,
                    "native_id": main_thread.native_id,
                    "cpu_ns": clock_of(main_thread.ident),
                }
            )
            known = {info["ident"] for info in threads}
            threads.extend(
                {
                    "name": thread.name,
                    "ident": thread.ident,
                    "native_id": thread.native_id,
                    "cpu_ns": None,
                }
                for thread in threading.enumerate()
                if thread.ident not in known
            )
            usage = resource.getrusage(resource.RUSAGE_SELF)
            snapshots.append(
                {
                    "at": at,
                    "perf_ns": perf_ns(),
                    "seq": next(seq),
                    "process_cpu_s": usage.ru_utime + usage.ru_stime,
                    "threads": threads,
                    "exited": list(exited),
                    "self_ns": {str(tid): ns for tid, ns in dict(self_ns).items()},
                }
            )
        charge(threading.get_ident(), thread_ns() - c0, stack())

    def record_async(fn, qualname, phase):  # noqa: ANN001, ANN202
        @functools.wraps(fn)
        async def wrapper(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
            if qualname == "Engine._orchestrate_execution":
                snapshot("run-start")
                try:
                    return await _Steps(fn(*args, **kwargs), qualname, phase, args, kwargs)
                finally:
                    snapshot("run-end")
            return await _Steps(fn(*args, **kwargs), qualname, phase, args, kwargs)

        return wrapper

    def record_gen(fn, qualname, phase):  # noqa: ANN001, ANN202
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
            c_pro = thread_ns()
            yields = 0
            call_id = next(seq)
            tid = threading.get_ident()
            open_calls[call_id] = (qualname, tid)
            frames = stack()
            parent = frames[-1][0] if frames else None
            _, _, ctx_parent = ctx.get()
            w0 = perf_ns()
            status = "ok"
            charge(tid, thread_ns() - c_pro, frames)
            try:
                for item in fn(*args, **kwargs):
                    yields += 1
                    yield item
            except BaseException as exc:
                status = type(exc).__name__
                raise
            finally:
                c_epi = thread_ns()
                records.append(
                    (call_id, next(seq), "gen", qualname, phase, None, None, tid, parent,
                     ctx_parent, 0, 0, perf_ns() - w0, 0, w0, yields, yields, status)
                )
                open_calls.pop(call_id, None)
                charge(threading.get_ident(), thread_ns() - c_epi, stack())

        return wrapper

    def record_hop(fn):  # noqa: ANN001, ANN202
        _state["original_run_sync"] = fn
        @functools.wraps(fn)
        async def run_sync(func, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
            c_pro = thread_ns()
            ctx_phase, ctx_stage, ctx_parent = ctx.get()
            target = func.func if isinstance(func, functools.partial) else func
            hop_name = getattr(target, "__qualname__", repr(target))

            def hopped(*inner_args):  # noqa: ANN002, ANN202
                c_enter = thread_ns()
                tid = threading.get_ident()
                frames = stack()
                call_id = next(seq)
                open_calls[call_id] = ("run_sync", tid)
                token = ctx.set((ctx_phase, ctx_stage, call_id))
                frame = [call_id, 0]
                frames.append(frame)
                w0 = perf_ns()
                c0 = thread_ns()
                status = "ok"
                try:
                    return func(*inner_args)
                except BaseException as exc:
                    status = type(exc).__name__
                    raise
                finally:
                    c1 = thread_ns()
                    w1 = perf_ns()
                    frames.pop()
                    ctx.reset(token)
                    records.append(
                        (call_id, next(seq), "hop", "run_sync", ctx_phase, hop_name, ctx_stage,
                         tid, frames[-1][0] if frames else None, ctx_parent, c1 - c0,
                         c1 - c0 - frame[1], w1 - w0, w1 - w0, w0, 1, None, status)
                    )
                    del open_calls[call_id]
                    if frames:
                        frames[-1][1] += c1 - c0
                    charge(tid, (c0 - c_enter) + (thread_ns() - c1), frames)

            charge(threading.get_ident(), thread_ns() - c_pro, stack())
            return await fn(hopped, *args, **kwargs)

        return run_sync

    live_threads: dict[int, dict[str, object]] = {}
    main_thread = threading.main_thread()

    def clock_of(ident: int | None) -> int | None:
        try:
            if ident == threading.get_ident():
                return thread_ns()
            return time.clock_gettime_ns(time.pthread_getcpuclockid(ident))  # pyright: ignore
        except Exception:  # noqa: BLE001
            return None

    def thread_cpu(thread: threading.Thread) -> int | None:
        with clock_lifetime:
            if thread is threading.current_thread() or thread is main_thread:
                return clock_of(thread.ident)
            info = live_threads.get(id(thread))
            return None if info is None else clock_of(info["ident"])  # pyright: ignore

    _state["snapshot"] = snapshot
    _state["clock_lifetime"] = clock_lifetime
    _state["live_threads"] = live_threads

    original_bootstrap = threading.Thread._bootstrap_inner  # pyright: ignore[reportAttributeAccessIssue]

    def bootstrap_inner(self):  # noqa: ANN001, ANN202
        info = {
            "name": self.name,
            "ident": threading.get_ident(),
            "native_id": threading.get_native_id(),
        }
        with clock_lifetime:
            live_threads[id(self)] = info
        try:
            original_bootstrap(self)
        finally:
            with clock_lifetime:
                exited.append({**info, "cpu_ns": thread_ns(), "perf_ns": perf_ns()})
                del live_threads[id(self)]

    threading.Thread._bootstrap_inner = bootstrap_inner  # pyright: ignore[reportAttributeAccessIssue]

    def patch(module_name: str, module: object) -> None:
        for target_module, qualname, kind, phase, target_level in TARGETS:
            if target_module != module_name:
                continue
            if target_level == "fine" and level != "fine":
                continue
            owner_name, _, attr = qualname.rpartition(".")
            try:
                owner = getattr(module, owner_name) if owner_name else module
                original = owner.__dict__[attr] if owner_name else getattr(module, attr)
                if kind == "sync":
                    wrapped = record_sync(original, qualname, phase, "sync")
                elif kind == "async":
                    wrapped = record_async(original, qualname, phase)
                elif kind == "gen":
                    wrapped = record_gen(original, qualname, phase)
                else:
                    wrapped = record_hop(original)
                setattr(owner, attr, wrapped)
                installed.append(f"{module_name}:{qualname}")
            except Exception as exc:  # noqa: BLE001
                patch_errors.append(f"{module_name}:{qualname}: {type(exc).__name__}: {exc}")

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):  # noqa: ANN001, ANN202
            if name not in TARGET_MODULES:
                return None
            for finder in sys.meta_path:
                if finder is self or not hasattr(finder, "find_spec"):
                    continue
                spec = finder.find_spec(name, path, target)
                if spec is not None:
                    break
            else:
                return None
            loader = spec.loader
            original_exec = loader.exec_module  # pyright: ignore[reportOptionalMemberAccess]

            def exec_module(module):  # noqa: ANN001, ANN202
                original_exec(module)
                patch(name, module)

            loader.exec_module = exec_module  # pyright: ignore[reportOptionalMemberAccess]
            return spec

    _state.update(
        record_sync=record_sync,
        record_async=record_async,
        record_gen=record_gen,
        record_hop=record_hop,
        thread_cpu=thread_cpu,
        tls=tls,
    )

    for name in TARGET_MODULES:
        if name in sys.modules:
            patch(name, sys.modules[name])
    sys.meta_path.insert(0, _Finder())
    if not force:
        atexit.register(_dump_at_exit)


_FIELDS = (
    "id", "end", "kind", "fn", "phase", "label", "stage", "tid", "parent", "ctx_parent",
    "cpu_incl_ns", "cpu_excl_ns", "wall_ns", "step_wall_ns", "t0_ns", "steps", "outcome", "status",
)


def dump(path: str) -> None:
    """Write everything collected so far to ``path`` as one JSON document."""
    import json
    import resource
    import threading
    import time

    snapshot = _state["snapshot"]
    snapshot("exit")  # pyright: ignore[reportCallIssue]
    self_usage = resource.getrusage(resource.RUSAGE_SELF)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    document = {
        "pid": os.getpid(),
        "argv": list(getattr(sys, "orig_argv", [])),
        "level": _state["level"],
        "variant": os.environ.get("DIAG6_VARIANT"),
        "tag": os.environ.get("DIAG6_TAG"),
        "python": sys.version,
        "hook_perf_ns": _state["hook_perf_ns"],
        "hook_wall_ns": _state["hook_wall_ns"],
        "hook_main_cpu_ns": _state["hook_main_cpu_ns"],
        "hook_process_cpu_s": _state["hook_process_cpu_s"],
        "exit_perf_ns": time.perf_counter_ns(),
        "rusage_self": {"utime": self_usage.ru_utime, "stime": self_usage.ru_stime},
        "rusage_children": {"utime": children.ru_utime, "stime": children.ru_stime},
        "installed": _state["installed"],
        "patch_errors": _state["patch_errors"],
        "self_ns": {str(tid): ns for tid, ns in dict(_state["self_ns"]).items()},  # pyright: ignore
        "open_calls": [
            [call_id, qualname, tid]
            for call_id, (qualname, tid) in dict(_state["open_calls"]).items()  # pyright: ignore
        ],
        "threads_at_exit": [
            {"name": thread.name, "ident": thread.ident, "native_id": thread.native_id}
            for thread in threading.enumerate()
        ],
        "snapshots": _state["snapshots"],
        "future_done": list(_state["future_done"]),  # pyright: ignore[reportArgumentType]
        "fields": _FIELDS,
        "records": list(_state["records"]),  # pyright: ignore[reportArgumentType]
    }
    with open(path, "w") as handle:
        json.dump(document, handle, default=str)


def _dump_at_exit() -> None:
    dump(os.path.join(_OUT or ".", f"{os.getpid()}.json"))


if _OUT and _LEVEL in ("coarse", "fine") and _is_pivot_cli():
    install()
