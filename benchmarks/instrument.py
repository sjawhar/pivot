"""Run the pivot CLI with timers around the coordinator's waits; write one JSON per command.

Usage: python instrument.py <pivot args>. PIVOT_DIAG_OUT names the directory the JSON goes to.
Every patch is applied only where the target exists, so one file serves older and newer builds.
"""

import atexit
import collections
import functools
import json
import os
import pathlib
import resource
import sys
import threading
import time

_lock = threading.Lock()
_stats: dict[str, list[float]] = collections.defaultdict(lambda: [0, 0.0, 0.0])
_called: dict[str, float] = {}
_held_since = threading.local()
_t0 = time.perf_counter()
_marks: dict[str, float] = {}
_events: dict[str, list[tuple[str, float]]] = collections.defaultdict(list)
_cpu_marks: dict[str, float] = {}
# Each child process the command starts: pid -> [kind, label, start_s, cpu_s]
_children: dict[int, list] = {}
_poller: threading.Thread | None = None
_CLK = os.sysconf("SC_CLK_TCK")


def _mark(name: str) -> None:
    _marks[name] = time.perf_counter() - _t0
    _cpu_marks[name] = time.process_time()


def _read_cpu(pid: int) -> float | None:
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            data = f.read()
    except OSError:
        return None
    fields = data[data.rindex(b")") + 2 :].split()
    return (int(fields[11]) + int(fields[12])) / _CLK


def _poll_once() -> None:
    for pid, entry in list(_children.items()):
        cpu = _read_cpu(pid)
        if cpu is not None and cpu != entry[3]:
            entry[3] = cpu
            entry[4].append((round(time.perf_counter() - _t0, 4), cpu))


def _poll_forever() -> None:
    while True:
        _poll_once()
        time.sleep(0.02)


def _track(pid: int | None, kind: str, label: str) -> None:
    global _poller
    if pid is None:
        return
    with _lock:
        _children[pid] = [kind, label[:200], time.perf_counter() - _t0, 0.0, []]
        if _poller is None:
            _poller = threading.Thread(target=_poll_forever, name="diag poller", daemon=True)
            _poller.start()


def _patch_spawns() -> None:
    import multiprocessing.process as mpp
    import subprocess

    original_start = mpp.BaseProcess.start

    def start(self):
        original_start(self)
        _track(self.pid, type(self).__name__, str(getattr(self, "name", "")))

    mpp.BaseProcess.start = start
    original_init = subprocess.Popen.__init__

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        command = args[0] if args else kwargs.get("args")
        _track(getattr(self, "pid", None), "subprocess", str(command))

    subprocess.Popen.__init__ = init


def _event(stage: str, kind: str) -> None:
    with _lock:
        _events[stage].append((kind, time.perf_counter() - _t0))


def _stage_events(kind: str, fn):
    @functools.wraps(fn)
    async def wrapper(self, stage_name, *args, **kwargs):
        _event(stage_name, kind)
        return await fn(self, stage_name, *args, **kwargs)

    return wrapper

_cur = threading.local()


def _staged(kind: str, fn):
    """Record ``kind_b`` and ``kind_e`` on the stage the calling thread settles, else on _main."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        stage = getattr(_cur, "stage", None) or "_main"
        _event(stage, kind + "_b")
        try:
            return fn(*args, **kwargs)
        finally:
            _event(stage, kind + "_e")

    return wrapper


def _staged_async(kind: str, fn):
    @functools.wraps(fn)
    async def wrapper(*args, **kwargs):
        _event("_main", kind + "_b")
        try:
            return await fn(*args, **kwargs)
        finally:
            _event("_main", kind + "_e")

    return wrapper


def _add(kind: str, seconds: float) -> None:
    with _lock:
        entry = _stats[kind]
        entry[0] += 1
        entry[1] += seconds
        entry[2] = max(entry[2], seconds)


def _timed(kind: str, fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            _add(kind, time.perf_counter() - start)

    return wrapper


class _TimedLock:
    """Stands for ``Engine.fingerprinting``: each acquire call and each hold is timed."""

    def __init__(self) -> None:
        self._lock = threading.Lock()

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        stage = getattr(_cur, "stage", None) or "_main"
        _event(stage, "fplock_acq_b")
        start = time.perf_counter()
        taken = self._lock.acquire(blocking, timeout)
        now = time.perf_counter()
        _event(stage, "fplock_acq_e")
        _add("fp_lock_acquire_call", now - start)
        if not taken:
            _add("fp_lock_acquire_timed_out", now - start)
        else:
            _held_since.value = now
        return taken

    def release(self) -> None:
        held = time.perf_counter() - getattr(_held_since, "value", time.perf_counter())
        self._lock.release()
        _event(getattr(_cur, "stage", None) or "_main", "fplock_rel")
        _add("fp_lock_hold", held)

    def locked(self) -> bool:
        return self._lock.locked()

    def __enter__(self) -> bool:
        return self.acquire()

    def __exit__(self, *exc: object) -> None:
        self.release()


def _patch() -> None:
    import importlib

    from pivot.engine import engine
    from pivot.storage import artifact_lock, naming

    try:
        settle = importlib.import_module("pivot.executor.settle")
    except ImportError:
        settle = None

    original_init = engine.Engine.__init__

    @functools.wraps(original_init)
    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        if hasattr(self, "_fingerprinting"):
            self._fingerprinting = _TimedLock()

    engine.Engine.__init__ = init

    original_settle_and_dispatch = getattr(engine.Engine, "_settle_and_dispatch", None)

    @functools.wraps(original_settle_and_dispatch)
    async def settle_and_dispatch(self, stage_name, *args, **kwargs):
        _called[stage_name] = time.perf_counter()
        _event(stage_name, "sd_begin")
        start = time.perf_counter()
        try:
            return await original_settle_and_dispatch(self, stage_name, *args, **kwargs)
        finally:
            _event(stage_name, "sd_end")
            _add("settle_and_dispatch_total", time.perf_counter() - start)

    if original_settle_and_dispatch is not None:
        engine.Engine._settle_and_dispatch = settle_and_dispatch

    if settle is None:
        settle = engine
    original_settle_stage = getattr(settle, "settle_stage", None)

    @functools.wraps(original_settle_stage)
    def settle_stage(stage_name, *args, **kwargs):
        called = _called.get(stage_name)
        if called is not None:
            _add("settle_queue_to_thread", time.perf_counter() - called)
        start = time.perf_counter()
        start_cpu = time.thread_time()
        _event(stage_name, "settle_begin")
        _cur.stage = stage_name
        try:
            return original_settle_stage(stage_name, *args, **kwargs)
        finally:
            _cur.stage = None
            _event(stage_name, "settle_end")
            _add("settle_stage", time.perf_counter() - start)
            _add("settle_cpu", time.thread_time() - start_cpu)

    if original_settle_stage is not None:
        settle.settle_stage = settle_stage

    for name, kind in (("_dispatch", "dispatch"), ("_complete_stage", "complete")):
        if hasattr(engine.Engine, name):
            setattr(engine.Engine, name, _stage_events(kind, getattr(engine.Engine, name)))
    for name in ("_orchestrate_execution", "run"):
        original = getattr(engine.Engine, name)

        def bracket(original=original, name=name):
            @functools.wraps(original)
            async def wrapper(self, *args, **kwargs):
                _mark(f"{name}_begin")
                try:
                    return await original(self, *args, **kwargs)
                finally:
                    _mark(f"{name}_end")

            return wrapper

        setattr(engine.Engine, name, bracket())
    from pivot import discovery

    original_discover = discovery.discover_pipeline

    @functools.wraps(original_discover)
    def discover(*args, **kwargs):
        try:
            return original_discover(*args, **kwargs)
        finally:
            _mark("discovered")

    discovery.discover_pipeline = discover
    if hasattr(engine.Engine, "_wait_for_futures_snapshot"):
        engine.Engine._wait_for_futures_snapshot = _timed(
            "progress_wait", engine.Engine._wait_for_futures_snapshot
        )
    for name, kind in (
        ("_start_ready_pass", "start_ready_pass"),
        ("_ensure_worker_pool", None),
    ):
        if kind and hasattr(engine.Engine, name):
            setattr(engine.Engine, name, _timed(kind, getattr(engine.Engine, name)))
    if hasattr(naming, "_take_shared"):
        naming._take_shared = _timed("naming_take_shared", naming._take_shared)
    if hasattr(naming, "naming_unit"):
        pass
    service = getattr(artifact_lock, "LocalFlockLockService", None)
    if service is not None:
        service.acquire_many = _timed("artifact_acquire_many", service.acquire_many)
        if hasattr(service, "_acquire_one"):
            service._acquire_one = _timed("artifact_acquire_one", service._acquire_one)
    if hasattr(artifact_lock, "acquire_problem"):
        artifact_lock.acquire_problem = _timed("artifact_acquire_problem", artifact_lock.acquire_problem)
    try:
        from pivot import decision_inputs
    except ImportError:
        decision_inputs = None
    if decision_inputs is not None and hasattr(decision_inputs, "prepare"):
        decision_inputs.prepare = _timed("decision_inputs_prepare", decision_inputs.prepare)
    try:
        from pivot.engine import start
    except ImportError:
        start = None
    if start is not None and hasattr(start, "plan"):
        original_plan = start.plan

        @functools.wraps(original_plan)
        def plan(*args, **kwargs):
            _mark("plan_begin")
            try:
                return original_plan(*args, **kwargs)
            finally:
                _mark("plan_end")

        start.plan = _timed("start_plan", plan)
    from pivot import compose

    compose.Pipeline.ensure_fingerprint = _timed(
        "ensure_fingerprint", compose.Pipeline.ensure_fingerprint
    )
    if start is not None and hasattr(start, "fingerprint_errors"):
        start.fingerprint_errors = _timed("start_fingerprint_errors", start.fingerprint_errors)
    try:
        worker_pool = importlib.import_module("pivot.engine.worker_pool")
    except ImportError:
        worker_pool = None
    if worker_pool is not None and hasattr(worker_pool, "WorkerPool"):
        original_start = worker_pool.WorkerPool.start

        @functools.wraps(original_start)
        async def pool_start(self, *args, **kwargs):
            begin = time.perf_counter()
            _mark("pool_begin")
            _add("pool_start_since_command", begin - _t0)
            try:
                return await original_start(self, *args, **kwargs)
            finally:
                _mark("pool_end")
                _add("pool_start", time.perf_counter() - begin)

        worker_pool.WorkerPool.start = pool_start
    from pivot import skip

    if hasattr(skip, "decide"):
        skip.decide = _timed("skip_decide", skip.decide)
    try:
        admission = importlib.import_module("pivot.executor.admission")
    except ImportError:
        admission = None
    if admission is not None and hasattr(admission, "refuse_hidden_dependencies"):
        original_refuse = admission.refuse_hidden_dependencies

        @functools.wraps(original_refuse)
        def refuse(*args, **kwargs):
            start_cpu = time.thread_time()
            try:
                return original_refuse(*args, **kwargs)
            finally:
                _add("hidden_deps_thread_cpu", time.thread_time() - start_cpu)

        admission.refuse_hidden_dependencies = _timed("hidden_deps", refuse)
    _patch_pieces(engine, artifact_lock, worker_pool)


def _patch_pieces(engine, artifact_lock, worker_pool) -> None:
    """Per-call begin and end events for the pieces of the edited stage's path."""
    import importlib

    from pivot import compose, discovery, skip
    from pivot.executor import core as executor_core

    def wrap(owner, name, kind):
        fn = getattr(owner, name, None)
        if fn is not None:
            setattr(owner, name, _staged(kind, fn))

    wrap(discovery, "discover_pipeline", "discover")
    try:
        state_dir = importlib.import_module("pivot.state_dir")
        wrap(state_dir, "start_refusal", "state_dir_check")
    except ImportError:
        pass
    wrap(compose.Pipeline, "ensure_fingerprint", "fingerprint")
    try:
        decision_inputs = importlib.import_module("pivot.decision_inputs")
    except ImportError:
        decision_inputs = None
    if decision_inputs is not None:
        wrap(decision_inputs, "prepare", "prepare")
        step = getattr(decision_inputs, "Step", None)
        if step is not None:
            for name, kind in (
                ("read_lock", "read_lock"),
                ("_foresee_locks", "foresee_locks"),
                ("_foresee_apply", "foresee_apply"),
                ("decide", "step_decide"),
                ("make_state_dir", "make_state_dir"),
            ):
                wrap(step, name, kind)
    wrap(artifact_lock, "acquire_problem", "acquire_problem")
    service = getattr(artifact_lock, "LocalFlockLockService", None)
    if service is not None:
        wrap(service, "acquire_many", "acquire_many")
    wrap(skip, "decide", "skip_decide")
    wrap(executor_core, "prepare_worker_info", "worker_info")
    wrap(executor_core, "create_executor", "create_executor")
    try:
        admission = importlib.import_module("pivot.executor.admission")
        wrap(admission, "refuse_hidden_dependencies", "hidden_deps")
    except ImportError:
        pass
    wrap(executor_core, "_ensure_deterministic_environment", "deterministic_env")
    if worker_pool is not None and hasattr(worker_pool, "WorkerPool"):
        for name, kind in (
            ("_replace_executor", "replace_executor"),
            ("_restamp_user_code_files", "restamp"),
            ("_stamp_coordinator_user_code", "stamp_coordinator"),
            ("_new_output_queue", "output_queue"),
            ("submit", "submit"),
        ):
            wrap(worker_pool.WorkerPool, name, kind)
    ensure = getattr(engine.Engine, "_ensure_worker_pool", None)
    if ensure is not None:
        engine.Engine._ensure_worker_pool = _staged_async("ensure_pool", ensure)
    try:
        start = importlib.import_module("pivot.engine.start")
    except ImportError:
        start = None
    steps = getattr(start, "STEPS", None)
    if steps is not None:
        start.STEPS = tuple(_staged(f"step:{fn.__name__}", fn) for fn in steps)


def _dump() -> None:
    out = os.environ.get("PIVOT_DIAG_OUT")
    if not out:
        return
    _poll_once()
    usage = resource.getrusage(resource.RUSAGE_SELF)
    children_usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    record = {
        "argv": sys.argv[1:],
        "cwd": os.getcwd(),
        "wall_s": time.perf_counter() - _t0,
        "self_cpu_s": usage.ru_utime + usage.ru_stime,
        "reaped_children_cpu_s": children_usage.ru_utime + children_usage.ru_stime,
        "exit_process_time": time.process_time(),
        "stats": {kind: {"count": v[0], "total_s": v[1], "max_s": v[2]} for kind, v in _stats.items()},
        "marks": _marks,
        "cpu_marks": _cpu_marks,
        "children": [
            {"pid": pid, "kind": e[0], "label": e[1], "start_s": e[2], "cpu_s": e[3], "samples": e[4]}
            for pid, e in _children.items()
        ],
        "events": _events,
    }
    directory = pathlib.Path(out)
    directory.mkdir(parents=True, exist_ok=True)
    name = f"{time.time_ns()}-{os.getpid()}.json"
    (directory / name).write_text(json.dumps(record))


if __name__ == "__main__":
    sys.argv = ["pivot", *sys.argv[1:]]
    atexit.register(_dump)
    _patch_spawns()
    _patch()
    _mark("patched")
    from pivot import cli

    cli._console_main()
