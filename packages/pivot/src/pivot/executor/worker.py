"""Worker process execution for pipeline stages.

Functions that execute in separate processes via ProcessPoolExecutor.
Must be module-level and picklable.
"""

from __future__ import annotations

import _thread
import builtins
import codecs
import collections
import collections.abc as collections_abc
import concurrent.futures.process
import contextlib
import ctypes
import dataclasses
import dis
import errno
import functools
import importlib
import importlib._bootstrap as importlib_bootstrap
import importlib.util
import inspect
import logging
import multiprocessing
import multiprocessing.connection
import multiprocessing.managers
import multiprocessing.pool
import multiprocessing.reduction
import multiprocessing.util
import os
import pathlib
import queue
import random
import shutil
import signal
import stat
import sys
import threading
import traceback
import types as _stdlib_types
import warnings
from typing import (
    IO,
    TYPE_CHECKING,
    Any,
    Literal,
    NamedTuple,
    NoReturn,
    NotRequired,
    Protocol,
    TypedDict,
    cast,
    overload,
    override,
    runtime_checkable,
)

import loky.backend.process
import loky.process_executor
import psutil
import pydantic

from pivot import (
    config,
    exceptions,
    fingerprint,
    loaded_source,
    loaders,
    metrics,
    parameters,
    project,
    reads,
    run_history,
    skip,
    stage_def,
    stage_io,
    types,
)
from pivot import state_dir as state_dir_mod
from pivot.remote import protocol, run_cache
from pivot.storage import artifact_lock, cache, listing, lock, naming, ownership, state
from pivot.storage import store as store_mod
from pivot.types import (
    DeferredWrites,
    FileHashEntry,
    HashInfo,
    LockData,
    LogMessage,
    NoCommitRun,
    OutputMessage,
    OutputMessageKind,
    RemoteUnreachable,
    StageResult,
    StageStatus,
    StateChange,
    is_dir_hash,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
    from multiprocessing import Queue
    from multiprocessing.process import BaseProcess
    from types import CodeType, FrameType, ModuleType, TracebackType


logger = logging.getLogger(__name__)


@dataclasses.dataclass(slots=True)
class _StageImports:
    """The user modules one stage call imported, under the covered thread rule.

    A covered thread is one inside a covered module's first import, or a thread a covered thread
    started during this stage (`_on_covered_thread`). What a covered thread imports belongs to
    the covered import, as a module-level import of it would have before the stage ran.
    """

    # The user modules the stage's manifest covers (`fingerprint.covered_user_modules`).
    covered: frozenset[str]
    # User modules the stage requested through `__import__` or `importlib.import_module` on a
    # thread that is not a covered thread, already resident or not. The same request on a covered
    # thread is not recorded, already resident or not, so a warm worker and a cold one agree.
    imported: set[str] = dataclasses.field(default_factory=set[str])
    # `sys.modules` keys added while the window below was open, however they were registered
    # (`exec_module`, `EntryPoint.load()`, `importlib.__import__`). The snapshot cannot tell
    # which thread registered a key, so this part of the rule is by time.
    added_in_window: set[str] = dataclasses.field(default_factory=set[str])
    # User source modules that became resident during the stage outside the window, by any
    # route: the `sys.modules` snapshot's count, set when the stage returns. A covered import
    # that requests such a module later does not remove it.
    new_outside_window: set[str] = dataclasses.field(default_factory=set[str])
    # The window is open while any thread is inside a covered module's first import or any
    # covered thread of this stage is running: `window_depth` counts those holds, and
    # `window_resident_before` holds the `sys.modules` keys at the moment it opened. Guarded by
    # `_stage_imports_lock`.
    window_depth: int = 0
    window_resident_before: frozenset[str] = frozenset()

    def uncovered(self) -> set[str]:
        """The user modules the stage imported that its manifest does not cover."""
        return (self.imported | self.new_outside_window) - self.covered


class _CoveredImportState(threading.local):
    """This thread's part in the covered thread rule: how deep it is inside a covered module's
    first import and for which stage, and the stage it is a covered thread of when a covered
    thread started it (`_run_as_covered_thread`)."""

    depth: int = 0
    importing_for: _StageImports | None = None
    covered_for: _StageImports | None = None
    # A Pivot-owned thread start is not user code and must not inherit the starting user's
    # coverage. `_start_pivot_thread` sets this only around its `thread.start()` call.
    starting_pivot_thread: bool = False


class _HookRecordingState(threading.local):
    """The queue of the import hooks' recording running on this thread (`_record_hooked_import`):
    the batches of module names this thread's hooked imports and reloads requested while it ran,
    in order, each with whether it is recorded for the running stage; None while no recording
    runs here.

    The recording can import, and not only the hooks' own machinery: Debian's CPython 3.13.5
    `pathlib` imports `ntpath` in every `PurePath.__init__`, and `fingerprint.is_user_code`
    builds paths and reads a module's `__name__`, which runs the body of a module that
    `importlib.util.LazyLoader` set up, with every import that body makes. Such an import goes
    through `_tracked_import` or `_tracked_import_module` as any other import does, under the
    covered thread rule (`_covered_import`); only its recording waits in the queue, for the
    recording that runs, so a recording never runs inside itself. Another thread's imports are
    recorded by that thread's hooks.
    """

    queued: collections.deque[tuple[list[str], bool]] | None = None


_stage_imports: _StageImports | None = None
_stage_imports_lock = threading.Lock()
_covered_import_state = _CoveredImportState()
_hook_recording_state = _HookRecordingState()
_original_import = builtins.__import__
_original_import_module = importlib.import_module
_original_reload = importlib.reload
_original_start_new_thread = _thread.start_new_thread
_original_start_joinable_thread = _thread.start_joinable_thread
_replaced_thread_starts: dict[tuple[ModuleType, str], object] = {}
_hooks_installed = False


def _on_covered_thread(tracked: _StageImports) -> bool:
    """Whether this thread is a covered thread of the stage `tracked` records: inside a covered
    module's first import for that stage, or a thread a covered thread started during it."""
    state = _covered_import_state
    return (state.depth > 0 and state.importing_for is tracked) or state.covered_for is tracked


def _open_window(tracked: _StageImports) -> None:
    """Hold the stage's window for unhooked registrations open (`_StageImports.window_depth`)."""
    with _stage_imports_lock:
        if tracked.window_depth == 0 and _stage_imports is tracked:
            tracked.window_resident_before = frozenset(sys.modules)
        tracked.window_depth += 1


def _close_window(tracked: _StageImports) -> None:
    """Release one hold on the window. When the last is released, every `sys.modules` key added
    while it was open is recorded (`_StageImports.added_in_window`)."""
    with _stage_imports_lock:
        tracked.window_depth -= 1
        if tracked.window_depth == 0:
            if _stage_imports is tracked:
                tracked.added_in_window.update(set(sys.modules) - tracked.window_resident_before)
            tracked.window_resident_before = frozenset()


def _package_chain(name: str) -> list[str]:
    """`name` and its packages: `a.b.c` gives `a`, `a.b`, `a.b.c`."""
    parts = name.split(".")
    return [".".join(parts[:index]) for index in range(1, len(parts) + 1)]


def _record_stage_import(names: Sequence[str]) -> None:
    """Record each of `names` that is resident user source for the running stage, whether or not
    it was resident before; a module made without a source file is ignored
    (`fingerprint.is_user_source_module`). Whether a hooked import is the stage's own, not one of
    a covered thread, is decided as it returns (`_record_hooked_import`)."""
    tracked = _stage_imports
    if tracked is None:
        return
    found = [name for name in names if fingerprint.is_user_source_module(sys.modules.get(name))]
    if not found:
        return
    with _stage_imports_lock:
        if _stage_imports is tracked:
            tracked.imported.update(found)


def _imports_only_covered(tracked: _StageImports, name: str, fromlist: Sequence[str]) -> bool:
    """Whether importing `name` (with `fromlist`, for a `from` import) first-imports at least
    one module, and every module it first-imports by name is one the stage's manifest covers.

    When `name` is resident, a `from` name its module does not hold yet is a submodule the
    import will load. When it is not, the `from` names cannot be told from attributes before the
    import runs; a submodule among them is recorded after the import (`_tracked_import`).
    """
    pending = [prefix for prefix in _package_chain(name) if prefix not in sys.modules]
    parent = sys.modules.get(name)
    if parent is not None:
        namespace: dict[str, object] = getattr(parent, "__dict__", {})
        pending.extend(
            f"{name}.{item}"
            for item in fromlist
            if f"{name}.{item}" not in sys.modules and item not in namespace
        )
    return bool(pending) and all(module in tracked.covered for module in pending)


@contextlib.contextmanager
def _covered_import(
    tracked: _StageImports, name: str | None, fromlist: Sequence[str]
) -> Generator[None]:
    """Make this thread a covered thread while it first-imports a covered module, and hold the
    stage's window for unhooked registrations open meanwhile (`_open_window`)."""
    state = _covered_import_state
    if state.depth == 0 and (name is None or not _imports_only_covered(tracked, name, fromlist)):
        yield
        return
    if state.depth == 0:
        state.importing_for = tracked
        _open_window(tracked)
    state.depth += 1
    try:
        yield
    finally:
        state.depth -= 1
        if state.depth == 0:
            state.importing_for = None
            _close_window(tracked)


def _run_as_covered_thread(tracked: _StageImports, function: Callable[[], object]) -> None:
    """Run a thread's body as a covered thread of the stage `tracked` records, then release the
    hold on that stage's window its start took."""
    _covered_import_state.covered_for = tracked
    try:
        function()
    finally:
        _covered_import_state.covered_for = None
        _close_window(tracked)


def _tracked_start_new_thread(
    function: Callable[..., object],
    args: tuple[Any, ...],
    kwargs: dict[str, Any] | None = None,
    /,
) -> int:
    """`_thread.start_new_thread` and its synonym `start_new`. A thread a covered thread of the
    running stage starts is a covered thread of that stage until its function returns, and holds
    the stage's window open until then."""
    call_kwargs = {} if kwargs is None else kwargs
    tracked = _stage_imports
    if (
        tracked is None
        or _covered_import_state.starting_pivot_thread
        or not callable(function)
        or not _on_covered_thread(tracked)
    ):
        return _original_start_new_thread(function, args, call_kwargs)

    def covered_function(*call_args: object, **named: object) -> None:
        _run_as_covered_thread(tracked, lambda: function(*call_args, **named))

    _open_window(tracked)
    try:
        return _original_start_new_thread(covered_function, args, call_kwargs)
    except BaseException:
        _close_window(tracked)
        raise


def _tracked_start_joinable_thread(
    function: Callable[[], object],
    handle: _thread._ThreadHandle | None = None,  # pyright: ignore[reportPrivateUsage] - `start_joinable_thread`'s own signature
    daemon: bool = True,
) -> _thread._ThreadHandle:  # pyright: ignore[reportPrivateUsage] - `start_joinable_thread`'s own signature
    """`_thread.start_joinable_thread`, under the rule `_tracked_start_new_thread` applies.

    `threading.Thread.start` starts every `threading.Thread` through it, so `threading.Timer`
    and `concurrent.futures.ThreadPoolExecutor` workers follow the rule too.
    """
    tracked = _stage_imports
    if (
        tracked is None
        or _covered_import_state.starting_pivot_thread
        or not callable(function)
        or not _on_covered_thread(tracked)
    ):
        return _original_start_joinable_thread(function, handle=handle, daemon=daemon)
    _open_window(tracked)
    try:
        return _original_start_joinable_thread(
            lambda: _run_as_covered_thread(tracked, function), handle=handle, daemon=daemon
        )
    except BaseException:
        _close_window(tracked)
        raise


# The thread starts each map to their replacement while hooks are installed: every `_thread`
# start function, plus `threading`'s `start_joinable_thread` binding that `Thread.start` calls.
_THREAD_START_HOOKS: dict[tuple[ModuleType, str], Callable[..., object]] = {
    (_thread, "start_new_thread"): _tracked_start_new_thread,
    (_thread, "start_new"): _tracked_start_new_thread,
    (_thread, "start_joinable_thread"): _tracked_start_joinable_thread,
    (threading, "_start_joinable_thread"): _tracked_start_joinable_thread,
}


def _import_package(globals: Mapping[str, object] | None) -> str | None:
    """The package CPython will use for a relative ``__import__``.

    CPython 3.13's ``importlib._bootstrap._calc___package__`` first reads ``__package__``, then
    ``__spec__.parent``, then falls back to ``__name__`` and ``__path__`` (CPython
    ``Lib/importlib/_bootstrap.py:1442-1459``). The hook must resolve the same module as the
    original import before it can record it.
    """
    if globals is None:
        return None
    calc_package = cast(
        "Callable[[Mapping[str, object]], str]",
        vars(importlib_bootstrap)["_calc___package__"],
    )
    return calc_package(globals)


def _record_hooked_import(names: list[str], *, for_stage: bool) -> None:
    """Record the modules `names` that a hooked import or reload requested: in the record of
    loaded source (`loaded_source.record_modules`), and, when `for_stage` and this thread is not a
    covered thread of the running stage as the import returns, for that stage
    (`_record_stage_import`).

    While a recording runs on this thread, the batch only joins its queue
    (`_HookRecordingState`). Otherwise this call records it, then each batch queued meanwhile,
    until none is left, and skips a batch it has already recorded, so it ends even where every
    recording imports the same module again (under Debian's `pathlib`, each path a recording
    builds imports `ntpath`).
    """
    tracked = _stage_imports
    batch = (names, for_stage and tracked is not None and not _on_covered_thread(tracked))
    state = _hook_recording_state
    if state.queued is not None:
        state.queued.append(batch)
        return
    queued = collections.deque([batch])
    recorded = set[tuple[tuple[str, ...], bool]]()
    try:
        # First inside the `try`: CPython runs a pending signal handler at the end of a call, and
        # the worker's SIGINT handler raises (`_interrupt_stage`). Set before a call outside the
        # `try`, the queue could stay set on this thread for the worker's life, and every later
        # hooked import would only join it.
        state.queued = queued
        while queued:
            batch_names, batch_for_stage = queued.popleft()
            key = (tuple(batch_names), batch_for_stage)
            if key in recorded:
                continue
            recorded.add(key)
            loaded_source.record_modules(batch_names)
            if batch_for_stage:
                _record_stage_import(batch_names)
    finally:
        state.queued = None


def _tracked_import(
    name: str,
    globals: Mapping[str, object] | None = None,  # noqa: A002 - CPython's `__import__` signature
    locals: Mapping[str, object] | None = None,  # noqa: A002 - CPython's `__import__` signature
    fromlist: Sequence[str] | None = (),
    level: int = 0,
) -> object:
    tracked = _stage_imports
    if tracked is None:
        result = _original_import(name, globals, locals, fromlist or (), level)
        if not level:
            # Unpickling a stage imports the modules it refers to before the stage starts. Record
            # each one the recorder saw compile; `record_unseen_modules` judges the rest.
            _record_hooked_import(_package_chain(name), for_stage=False)
        return result
    package = _import_package(globals) if level else None
    absolute: str | None = name
    if level:
        try:
            absolute = importlib.util.resolve_name(
                "." * level + name, package if isinstance(package, str) else None
            )
        except (ImportError, ValueError):
            absolute = None
    items = [item for item in fromlist or () if item != "*"]
    with _covered_import(tracked, absolute, items):
        result = _original_import(name, globals, locals, fromlist or (), level)
    if absolute is not None:
        names = _package_chain(absolute) + [f"{absolute}.{item}" for item in items]
        _record_hooked_import(names, for_stage=True)
    return result


def _tracked_import_module(name: str, package: str | None = None) -> object:
    tracked = _stage_imports
    if tracked is None:
        result = _original_import_module(name, package)
        if not name.startswith("."):
            _record_hooked_import(_package_chain(name), for_stage=False)
        return result
    try:
        absolute = importlib.util.resolve_name(name, package) if name.startswith(".") else name
    except (ImportError, ValueError):
        absolute = None
    with _covered_import(tracked, absolute, []):
        result = _original_import_module(name, package)
    if absolute is not None:
        _record_hooked_import(_package_chain(absolute), for_stage=True)
    return result


def _tracked_reload(module: ModuleType) -> ModuleType:
    """Reload `module`; the discovery recorder wraps the reload's loader and refreshes its record.
    While a stage runs, the reloaded module is recorded as a hooked import's modules are
    (`_record_hooked_import`)."""
    result = _original_reload(module)
    if _stage_imports is not None:
        _record_hooked_import([result.__name__], for_stage=True)
    return result


def install_import_hooks() -> None:
    """Route `builtins.__import__` and `importlib.import_module` through the stage-import check,
    and every thread start in `_THREAD_START_HOOKS` through the covered thread rule.
    The worker initializer (`executor.core._init_worker`) calls this; nothing else in Pivot's
    own process installs it. The hooks record nothing while no stage is running.
    """
    global _original_import, _original_import_module, _original_reload, _hooks_installed
    global _original_start_new_thread, _original_start_joinable_thread
    if _hooks_installed:
        return
    _original_import = builtins.__import__
    _original_import_module = importlib.import_module
    _original_reload = importlib.reload
    _original_start_new_thread = _thread.start_new_thread
    _original_start_joinable_thread = _thread.start_joinable_thread
    builtins.__import__ = _tracked_import
    importlib.import_module = _tracked_import_module
    importlib.reload = _tracked_reload
    for (module, name), hook in _THREAD_START_HOOKS.items():
        _replaced_thread_starts[module, name] = vars(module)[name]
        vars(module)[name] = hook
    _hooks_installed = True


def _uninstall_import_hooks() -> None:
    global _hooks_installed
    builtins.__import__ = _original_import
    importlib.import_module = _original_import_module
    importlib.reload = _original_reload
    for (module, name), original in _replaced_thread_starts.items():
        vars(module)[name] = original
    _replaced_thread_starts.clear()
    _hooks_installed = False


def _start_pivot_thread(thread: threading.Thread) -> None:
    """Start a thread Pivot owns without letting it inherit user-code coverage.

    A Pivot thread can start while a covered import is running (the pipe reader is the critical
    case). It remains outside the covered thread rule, so later user loads still count. All
    Pivot-owned starts in a worker route through this helper.
    """
    covered_state = _covered_import_state
    was_starting_pivot_thread = covered_state.starting_pivot_thread
    covered_state.starting_pivot_thread = True
    try:
        thread.start()
    finally:
        covered_state.starting_pivot_thread = was_starting_pivot_thread


@contextlib.contextmanager
def _track_stage_imports(covered: frozenset[str]) -> Generator[_StageImports]:
    """Record the user modules one stage call imports.

    A stage executed in a process without the worker initializer (`execute_stage` called
    directly) gets the hooks for this call only. When the stage returns, every user source module
    that became resident during it outside the window is recorded
    (`_StageImports.new_outside_window`). A covered thread still running then holds the window
    open, so the keys added since it opened count as added in it; that thread is not a covered
    thread of a later stage.
    """
    global _stage_imports
    installed_here = not _hooks_installed
    if installed_here:
        install_import_hooks()
    tracked = _StageImports(covered=covered)
    with _stage_imports_lock:
        assert _stage_imports is None, "Worker cannot execute two stages concurrently"
        resident_before = frozenset(sys.modules)
        _stage_imports = tracked
    try:
        yield tracked
    finally:
        with _stage_imports_lock:
            resident_after = set(sys.modules)
            if tracked.window_depth:
                tracked.added_in_window.update(resident_after - tracked.window_resident_before)
            tracked.window_resident_before = frozenset()
            _stage_imports = None
        tracked.new_outside_window.update(
            name
            for name in resident_after - resident_before - tracked.added_in_window
            if fingerprint.is_user_source_module(sys.modules.get(name))
        )
        if installed_here:
            _uninstall_import_hooks()


def _used_modules(
    stage_info: WorkerStageInfo, manifest: dict[str, str], project_root: pathlib.Path
) -> tuple[dict[str, str], set[str]]:
    if stage_info["no_fingerprint"]:
        files = set(stage_info["declared_code_files"])
        # The body contributes only file hashes; code and owner entries belong to loaders.
        # check_stage uses manifest_entries to parse their dependency/output prefixes.
        loaders = {
            key: value
            for key, value in manifest.items()
            if key.startswith(("dep:", "out:", "owner:"))
        }
        skip.mark_unreadable_source(loaders, loaded_source.modules_without_one_run(files))
        return loaders, loaded_source.modules_from_files(files)
    used = set[str]()
    stage_func = inspect.unwrap(stage_info["func"])
    stage_file = inspect.getsourcefile(stage_func)
    if (
        loaded_source.coordinator_record(stage_func.__module__) is not None
        or isinstance(stage_file, str)
        and pathlib.Path(stage_file).resolve().is_relative_to(project_root)
    ):
        used.add(stage_func.__module__)
    return manifest, used


def _untrusted_modules(
    stage_info: WorkerStageInfo,
    fingerprint_manifest: dict[str, str],
    output_keys: frozenset[str],
    stage_imports: _StageImports,
    project_root: pathlib.Path,
) -> tuple[list[str], list[str]]:
    """The user modules this stage used whose code it cannot vouch for: (edited, unreadable).

    What it used: the modules its manifest hashes (its output keys `output_keys` place its
    outputs' loader entries), the module that defines the stage, and the modules it imported
    while it ran. A `@no_fingerprint` stage's body uses only its declared files instead of
    its imports; its normal loader walks still contribute modules to this trust check.

    A worker first judges every user module it loaded that no recorder saw compile, as discovery
    does (`loaded_source.record_unseen_modules`): a module a stage's module loaded with a loader
    it called directly (`SourceFileLoader(...).load_module()`, `spec_from_loader`) holds the file
    as this worker read it, which may be after an edit the coordinator's record predates.
    """
    loaded_source.record_user_modules()
    if loaded_source.is_worker():
        loaded_source.record_unseen_modules()
    manifest, used = _used_modules(stage_info, fingerprint_manifest, project_root)
    if not stage_info["no_fingerprint"]:
        used.update(stage_imports.imported)
        used.update(stage_imports.new_outside_window)
        used.update(stage_imports.added_in_window)
    return loaded_source.check_stage(
        manifest,
        output_keys,
        used,
        stage_info["loaded_sources_token"],
        stage_info["loaded_sources"] if "loaded_sources" in stage_info else None,
    )


# How long a stopped worker's running stage may take to unwind before the worker exits.
TERMINATION_GRACE_S = 10.0

# How often a stopped worker that waits for Pivot to let it exit checks that Pivot still lives
# (``_exit_when_permitted``).
_EXIT_PERMIT_POLL_S = 1.0

# The signals that stop a worker (``_stop_worker``, ``_interrupt_stage``). Each worker starts with
# them blocked (``core._WorkerProcess``) and unblocks them once its handlers are installed
# (``unwind_when_stopped``), so a stop sent while it starts waits for those handlers.
STOP_SIGNALS = (signal.SIGTERM, signal.SIGINT)

# Reserve an unreserved slot (4, else 3) or the optimizer slot (5) at worker startup so debugger
# (0), coverage (1) and profiler (2) remain free for stage tooling.
_RECOVERY_TOOL_NAME = "pivot.worker_stop_recovery"
_RECOVERY_TOOL_IDS = (4, 3, 5)
_NOP_OPCODE = dis.opmap["NOP"]


class WorkerTerminated(KeyboardInterrupt):  # noqa: N818 - names the event, as KeyboardInterrupt does
    """Raised in a worker's running stage when its run is cancelled or its Pivot process dies.

    It is a KeyboardInterrupt, as Ctrl-C raises at a terminal: a stage's ``except Exception``
    does not stop it, and its ``except KeyboardInterrupt`` cleanup, ``finally`` blocks and
    context managers run. A stage that catches it and carries on has its result discarded.
    """


@runtime_checkable
class _ExitLock(Protocol):
    """The semaphore loky's executor gives each worker it starts, already acquired, as the
    process object's ``_worker_exit_lock``; the worker holds the same semaphore
    (``ProcessPoolExecutor._adjust_process_count`` in loky's ``process_executor.py``). loky
    releases it when accepting a clean worker exit (``process_result_item``) or shutting down the
    executor (``shutdown_workers``). Pivot releases it only after detaching the worker: an
    unannounced exit while loky still lists it would make loky SIGKILL the other workers and cut
    off their cleanup. In
    ``tests/integration/test_watch_stop_signals.py``,
    ``test_plain_watch_group_sigterm_preserves_running_stage_cleanup_with_an_idle_worker`` fails
    when a loky release breaks that."""

    def acquire(self, block: bool = True, timeout: float | None = None) -> bool: ...

    def release(self) -> None: ...


@dataclasses.dataclass(slots=True)
class _StopRecovery:
    """Own delivery tracking and its references independently of cancellation and worker exit."""

    interrupted: bool = False
    exception: WorkerTerminated | None = None
    raise_frame: FrameType | None = None
    previous_unraisablehook: Callable[[sys.UnraisableHookArgs], Any] | None = None
    reservation_attempted: bool = False
    tool_id: int | None = None
    mode: Literal["idle", "tracking", "continuation", "deferred"] = "idle"
    acknowledged: bool = False
    transaction: int = 0
    origin_stack: tuple[FrameType, ...] = ()
    origin_offsets: dict[FrameType, int] = dataclasses.field(default_factory=dict)
    unresumed_origin: set[FrameType] = dataclasses.field(default_factory=set)
    continuation_frames: tuple[FrameType, ...] = ()
    dispatch_frame: FrameType | None = None
    local_codes: set[CodeType] = dataclasses.field(default_factory=set)
    global_active: bool = False
    redelivery_event: threading.Event = dataclasses.field(default_factory=threading.Event)
    redelivery_thread_alive: bool = False

    def begin(
        self, exc: WorkerTerminated, raise_frame: FrameType, frames: tuple[FrameType, ...]
    ) -> None:
        self.interrupted = True
        self.origin_stack = frames
        self.origin_offsets = {entry: entry.f_lasti for entry in frames}
        self.unresumed_origin = set(frames)
        self.raise_frame = raise_frame
        self.acknowledged = False
        self.exception = exc

    def confirmed_discard(
        self, unraisable: sys.UnraisableHookArgs, caller: FrameType | None
    ) -> bool:
        exc = self.exception
        raise_frame = self.raise_frame
        if exc is None or raise_frame is None or unraisable.exc_value is not exc:
            return False
        if self.acknowledged or caller is None:
            return False
        if caller not in self.unresumed_origin:
            return False
        if caller.f_lasti != self.origin_offsets[caller]:
            return False
        if sys.exception() is exc:
            return False
        # A genuine discard ends before caller unwinds and keeps the original raise frame.
        # Replayed reports or a rewritten traceback must still reach the previous hook.
        saw_raise_frame = False
        tb: TracebackType | None = unraisable.exc_traceback
        while tb is not None:
            tb_frame = tb.tb_frame
            if tb_frame is caller:
                return False
            if tb_frame is raise_frame:
                saw_raise_frame = True
            tb = tb.tb_next
        return saw_raise_frame

    def _drop_references(self) -> None:
        self.exception = None
        self.raise_frame = None
        self.origin_stack = ()
        self.origin_offsets.clear()
        self.unresumed_origin.clear()
        self.continuation_frames = ()
        self.dispatch_frame = None

    def acknowledge(
        self,
        *,
        retired_codes: set[CodeType] | None = None,
        retained_frames: tuple[FrameType, ...] = (),
    ) -> None:
        self.acknowledged = True
        self.clear_events(extra_codes=retired_codes, retained_frames=retained_frames)
        self._drop_references()

    def reset(self) -> None:
        self.interrupted = False
        self.acknowledged = False
        self.clear_events()
        self._drop_references()

    def clear_events(
        self,
        *,
        extra_codes: set[CodeType] | None = None,
        retained_frames: tuple[FrameType, ...] = (),
    ) -> None:
        """Keep startup callbacks and the reserved ID while disarming this delivery."""
        self.transaction += 1
        codes = self.local_codes
        self.local_codes = set[_stdlib_types.CodeType]()
        had_global = self.global_active
        continuation_frames = self.continuation_frames
        self.global_active = False
        self.continuation_frames = ()
        self.mode = "idle"
        self.redelivery_event.clear()
        try:
            tool_id = self.tool_id
            if tool_id is not None:
                for code in codes:
                    with contextlib.suppress(Exception):
                        sys.monitoring.set_local_events(tool_id, code, 0)
                if had_global:
                    with contextlib.suppress(Exception):
                        sys.monitoring.set_events(tool_id, 0)
            restore_codes = codes if extra_codes is None else codes | extra_codes
            _restore_trace_opcodes(restore_codes, continuation_frames + retained_frames)
        finally:
            self.transaction -= 1

    def track_instruction(self, frame: FrameType) -> None:
        if self.transaction > 0 or self.mode != "tracking":
            return
        if frame not in self.unresumed_origin:
            return
        unwound: tuple[FrameType, ...] = ()
        for idx, entry in enumerate(self.origin_stack):
            if entry is frame:
                unwound = self.origin_stack[:idx]
                self.origin_stack = self.origin_stack[idx:]
                break
        retired_codes = set[_stdlib_types.CodeType]([frame.f_code])
        self.unresumed_origin.discard(frame)
        for entry in unwound:
            self.unresumed_origin.discard(entry)
            self.origin_offsets.pop(entry, None)
            retired_codes.add(entry.f_code)
        if not self.unresumed_origin:
            self.acknowledge(retired_codes=retired_codes, retained_frames=unwound)
            return
        tool_id = self.tool_id
        if tool_id is None:
            return
        cleared_codes = set[_stdlib_types.CodeType]()
        self.transaction += 1
        try:
            for retired_code in retired_codes:
                if any(entry.f_code is retired_code for entry in self.unresumed_origin):
                    continue
                keep_return = any(entry.f_code is retired_code for entry in self.origin_offsets)
                new_mask = sys.monitoring.events.PY_RETURN if keep_return else 0
                with contextlib.suppress(Exception):
                    sys.monitoring.set_local_events(tool_id, retired_code, new_mask)
                if not keep_return:
                    self.local_codes.discard(retired_code)
                cleared_codes.add(retired_code)
            _restore_trace_opcodes(cleared_codes, unwound)
        finally:
            self.transaction -= 1

    def arm_tracking(self, frames: tuple[FrameType, ...]) -> bool:
        tool_id = self.tool_id
        if tool_id is None or self.transaction > 0 or not frames:
            return False
        self.clear_events()
        self.transaction += 1
        try:
            self.mode = "tracking"
            mask = sys.monitoring.events.INSTRUCTION | sys.monitoring.events.PY_RETURN
            for code in {entry.f_code for entry in frames}:
                self.local_codes.add(code)
                sys.monitoring.set_local_events(tool_id, code, mask)
            return True
        except Exception:
            self.clear_events()
            return False
        finally:
            self.transaction -= 1

    def arm_deferred(self, frames: tuple[FrameType, ...]) -> bool:
        if not self.redelivery_thread_alive or not frames:
            return False
        self.continuation_frames = frames
        self.mode = "deferred"
        self.redelivery_event.set()
        return True

    def arm_continuation(self, frames: tuple[FrameType, ...]) -> bool:
        if self.continuation_frames and (
            self.mode == "continuation"
            or (self.mode == "deferred" and self.redelivery_thread_alive)
        ):
            return True
        if self.transaction > 0 or not frames:
            return False
        tool_id = self.tool_id
        if tool_id is None:
            return self.arm_deferred(frames)
        self.clear_events()
        self.transaction += 1
        try:
            self.continuation_frames = frames
            self.mode = "continuation"
            for code in {entry.f_code for entry in frames}:
                self.local_codes.add(code)
                sys.monitoring.set_local_events(tool_id, code, sys.monitoring.events.INSTRUCTION)
            # PY_UNWIND is a global event in CPython 3.13: set_local_events refuses it.
            self.global_active = True
            sys.monitoring.set_events(tool_id, sys.monitoring.events.PY_UNWIND)
            return True
        except Exception:
            self.clear_events()
            return self.arm_deferred(frames)
        finally:
            self.transaction -= 1

    def stop_redelivery(self) -> None:
        self.redelivery_thread_alive = False

    def abandon_deferred(self) -> None:
        """Clear deferred watchdog state from the watchdog thread without touching monitoring."""
        self.mode = "idle"
        self.interrupted = False
        self.acknowledged = False
        self.redelivery_event.clear()
        self._drop_references()

    @classmethod
    def mutation_codes(cls) -> tuple[CodeType, ...]:
        return (
            cls.begin.__code__,
            cls.arm_continuation.__code__,
            cls.arm_deferred.__code__,
            cls.arm_tracking.__code__,
            cls.clear_events.__code__,
            cls.acknowledge.__code__,
            cls.reset.__code__,
            cls._drop_references.__code__,
            cls.track_instruction.__code__,
            cls.stop_redelivery.__code__,
            cls.abandon_deferred.__code__,
        )


@dataclasses.dataclass(slots=True)
class _StopState:
    """Process-wide stop state of a worker, set by its signal handlers and its watchdog.

    Signals and the parent watchdog act on the whole process, so this state is too.
    """

    stage_running: bool = False
    # The running stage's run was cancelled: its result must not be committed.
    stop_requested: bool = False
    recovery: _StopRecovery = dataclasses.field(default_factory=_StopRecovery)
    # The worker exits once the running stage has unwound and it may exit (``_exit_permitted``),
    # after SIGTERM or parent death; it runs no stage meanwhile.
    exit_requested: bool = False
    exit_timer_started: bool = False
    lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)
    # Read once by ``unwind_when_stopped``: the Pivot process that started this worker, the
    # semaphore loky gave it (None in a process multiprocessing did not start), and whether it
    # inherited SIGTERM as ignored.
    parent_pid: int | None = None
    exit_lock: _ExitLock | None = None
    sigterm_ignored: bool = False


_stop = _StopState()

# tgkill's system call number for each process ABI, keyed by CPython's platform triplet
# (`sys.implementation._multiarch`; CPython's Misc/platform_triplet.c names them). Each number is
# the line of Linux v7.0 cited beside it, under https://github.com/torvalds/linux/blob/v7.0/.
_TGKILL_SYSCALLS = {
    f"{arch}-linux-{libc}": number
    for arch, libcs, number in (
        ("x86_64", ("gnu", "musl"), 234),  # arch/x86/entry/syscalls/syscall_64.tbl#L246
        ("i386", ("gnu", "musl"), 270),  # arch/x86/entry/syscalls/syscall_32.tbl#L285
        # scripts/syscall.tbl#L167 (arch/arm64/tools/syscall_64.tbl is a symbolic link to it)
        ("aarch64", ("gnu", "musl"), 131),
        # arch/arm/tools/syscall.tbl#L286 (EABI, the only ABI these triplets name)
        ("arm", ("gnueabihf", "gnueabi", "musleabihf", "musleabi"), 268),
        ("powerpc64le", ("gnu", "musl"), 250),  # arch/powerpc/kernel/syscalls/syscall.tbl#L328
        ("s390x", ("gnu", "musl"), 241),  # arch/s390/kernel/syscalls/syscall.tbl#L198
        # scripts/syscall.tbl#L167, the table riscv and loongarch use (scripts/Makefile.asm-headers#L20;
        # neither arch/riscv nor arch/loongarch kernel/Makefile.syscalls sets another)
        ("riscv64", ("gnu", "musl"), 131),
        ("loongarch64", ("gnu", "gnuf32", "gnusf", "musl", "muslf32", "muslsf"), 131),
    )
    for libc in libcs
}


@functools.cache
def _tgkill() -> Callable[[int, int, int], int] | None:
    """``tgkill(tgid, tid, sig)`` through the C library's ``syscall()``, which glibc and musl
    both export, with tgkill's number for this process's ABI. None where that number is not
    known (not Linux, or an ABI not in ``_TGKILL_SYSCALLS``), logged once: there a stopped
    worker gets ``os.kill``, Pivot's behaviour before tgkill, and the race ``terminate``
    describes remains."""
    abi: object = getattr(sys.implementation, "_multiarch", None)
    number = _TGKILL_SYSCALLS.get(abi) if isinstance(abi, str) else None
    if number is None:
        logger.debug(
            "No tgkill system call number for %s (machine %s): stopped workers get os.kill",
            abi,
            os.uname().machine,
        )
        return None
    syscall = ctypes.CDLL(None, use_errno=True).syscall
    syscall.restype = ctypes.c_long
    return lambda tgid, tid, sig: syscall(
        ctypes.c_long(number), ctypes.c_long(tgid), ctypes.c_long(tid), ctypes.c_long(sig)
    )


def _send_main_thread_signal(pid: int, signum: int) -> None:
    """Send ``signum`` to the main thread of worker ``pid`` via tgkill, else ``os.kill``."""
    tgkill = _tgkill()
    if tgkill is None:
        os.kill(pid, signum)
        return
    # A process's main thread has the process's id as its thread id. tgkill to a process whose
    # main thread has exited while others run reaches no thread; a loky worker never gets there,
    # because it leaves its main thread only through os._exit, which ends the whole process.
    if tgkill(pid, pid, signum) == 0:
        return
    error = ctypes.get_errno()
    if error == errno.ESRCH:
        raise ProcessLookupError(error, os.strerror(error))
    logger.warning(
        "tgkill could not send %s to worker %s (%s); sending it to the process",
        signal.Signals(signum).name,
        pid,
        os.strerror(error),
    )
    os.kill(pid, signum)


def terminate(pid: int) -> None:
    """Send worker ``pid`` SIGTERM (``_stop_worker``) at its main thread, where its stage runs.

    A signal sent to a process (``os.kill``) can reach any of its threads. Linux gives it to
    the main thread only while that thread is on a CPU or has no signal pending. Once Ctrl-C
    has woken the main thread and load keeps it waiting for a CPU, Linux gives SIGTERM to
    another thread, such as one of the OpenBLAS threads NumPy starts on import, and that thread
    takes the Ctrl-C too. CPython's handler there only marks the signals for the main thread,
    which finds no signal when it runs and goes back to sleep: the stage never stops, and Pivot
    kills the worker after ``TERMINATION_GRACE_S`` with the stage's cleanup not run. tgkill
    sends the signal to one thread, which alone can take it.

    Where ``_tgkill`` knows no system call number, ``os.kill`` sends it. On macOS that is
    enough: XNU gives a signal sent to a process to the first of its threads that does not block
    it ("We attempt to deliver a proc-wide signal to the first thread in the task",
    ``get_signalthread``, https://github.com/apple-oss-distributions/xnu/blob/f6217f891ac0bb64f3d375211650a4c1ff8ca1ea/bsd/kern/kern_sig.c#L1935-L1974),
    and adds each new thread at the end of that list (bsd/kern/kern_fork.c#L1368), so the main
    thread comes first. Read from the source, not run on macOS.

    A tgkill that fails for any reason but a process that is gone (ESRCH, raised as
    ProcessLookupError) falls back to ``os.kill``, with a warning naming the worker, so a stop
    is never left unsent.

    A stage that keeps SIGTERM blocked on the main thread holds this signal pending until
    ``WorkerPool`` SIGKILLs the worker after the grace; with ``os.kill`` another thread could
    take it and the worker exit sooner. Its cleanup runs either way, from Ctrl-C's SIGINT.
    """
    _send_main_thread_signal(pid, signal.SIGTERM)


def kill_descendants(pid: int) -> None:
    """SIGKILL every live descendant of process ``pid``. A process that detached from that
    tree (double-forked, or orphaned when its parent exited) is not one."""
    try:
        descendants = psutil.Process(pid).children(recursive=True)
    except psutil.Error:
        return
    for descendant in descendants:
        with contextlib.suppress(psutil.Error):
            descendant.kill()


def _exit_worker(code: int) -> NoReturn:
    """Exit this worker, first killing the processes still descended from it, which would
    otherwise be left to init (a stage's ``Popen`` with no cleanup, or one whose cleanup was
    cut off)."""
    kill_descendants(os.getpid())
    os._exit(code)


def _exit_after_grace() -> None:
    # Unconditional, whether Pivot has let the worker exit or not: it bounds every stop, also
    # one Pivot never follows with its own (a SIGTERM to the worker alone) or a stage blocked in
    # C. An attached worker's exit then breaks the pool, which the next run replaces.
    threading.Event().wait(TERMINATION_GRACE_S)
    _exit_worker(1)


def _exit_lock_of(process: object) -> _ExitLock:
    """The semaphore loky gave worker ``process`` (``_ExitLock``). Every supported loky gives
    each worker one; Pivot refuses any other layout rather than let a worker exit unasked."""
    lock: object = getattr(process, "_worker_exit_lock", None)
    if not isinstance(lock, _ExitLock):
        version = getattr(loky, "__version__", "unknown")
        raise RuntimeError(
            f"Unsupported loky {version}: its worker process has no _worker_exit_lock"
        )
    return lock


def permit_exit(process: BaseProcess) -> None:
    """Let worker ``process`` exit on its own, as loky does for a worker it has taken out of its
    table of workers: release its semaphore (``_ExitLock``), which its stop waits for
    (``_exit_permitted``). Call it only once the executor no longer lists the worker."""
    _exit_lock_of(process).release()


def _exit_permitted(*, keep: bool) -> bool:
    """Whether the executor has authorized this worker's exit by releasing its semaphore
    (``permit_exit`` for Pivot's stop), Pivot's process died, or this process holds no semaphore
    (``unwind_when_stopped``). An unannounced exit before authorization would make loky take
    the pool for broken and SIGKILL the other workers, cutting their cleanup off.

    With ``keep``, a True answer keeps the semaphore: pass it only right before exiting. Without
    it the check gives the semaphore back, so a later check answers the same."""
    lock = _stop.exit_lock
    if lock is None or os.getppid() != _stop.parent_pid:
        return True
    if not lock.acquire(block=False):
        return False
    if not keep:
        lock.release()
    return True


def _exit_when_permitted() -> NoReturn:
    """Exit this worker once it may (``_exit_permitted``). The grace timer that every stop
    starts (``_start_exit_timer``) still bounds the wait."""
    lock = _stop.exit_lock
    while lock is not None and os.getppid() == _stop.parent_pid:
        if lock.acquire(timeout=_EXIT_PERMIT_POLL_S):
            break
    _exit_worker(1)


def _start_exit_timer() -> None:
    """Exit this worker ``TERMINATION_GRACE_S`` from now, whatever its running stage does."""
    with _stop.lock:
        if _stop.exit_timer_started:
            return
        _stop.exit_timer_started = True
    _start_pivot_thread(
        threading.Thread(target=_exit_after_grace, daemon=True, name="pivot-stop-grace")
    )


def _reserve_recovery_tool() -> None:
    """Reserve one ``sys.monitoring`` tool ID and register persistent callbacks at startup with
    zero event masks armed while idle, so later ``register_callback`` audit hooks cannot block
    recovery."""
    if _stop.recovery.reservation_attempted:
        return
    _stop.recovery.reservation_attempted = True
    callbacks = (
        (sys.monitoring.events.INSTRUCTION, _on_recovery_instruction),
        (sys.monitoring.events.PY_RETURN, _on_track_return),
        (sys.monitoring.events.PY_UNWIND, _on_continuation_unwind),
    )
    for tool_id in _RECOVERY_TOOL_IDS:
        try:
            if sys.monitoring.get_tool(tool_id) is not None:
                continue
            sys.monitoring.use_tool_id(tool_id, _RECOVERY_TOOL_NAME)
        except Exception:
            continue
        registered_events = set[int]()
        try:
            for event, callback in callbacks:
                sys.monitoring.register_callback(tool_id, event, callback)
                registered_events.add(event)
        except Exception as error:
            for event, _ in callbacks:
                try:
                    sys.monitoring.register_callback(tool_id, event, None)
                except Exception:
                    continue
                registered_events.discard(event)
            if not registered_events:
                with contextlib.suppress(Exception):
                    sys.monitoring.free_tool_id(tool_id)
            logger.warning(
                "sys.monitoring callback recovery unavailable: registration refused at worker "
                + "startup (%s); using deferred watchdog redelivery",
                error,
            )
            return
        _stop.recovery.tool_id = tool_id
        return
    logger.warning(
        "sys.monitoring callback recovery unavailable: no tool ID in %s free; "
        + "using deferred watchdog redelivery",
        _RECOVERY_TOOL_IDS,
    )


def _bounded_stage_frames(frame: FrameType | None) -> tuple[FrameType, ...]:
    """Return frames from ``frame`` down to ``execute_stage``, or ``()`` if absent."""
    frames = list[_stdlib_types.FrameType]()
    while frame is not None:
        frames.append(frame)
        if frame.f_code is execute_stage.__code__:
            return tuple(frames)
        frame = frame.f_back
    return ()


def _restore_trace_opcodes(
    cleared_codes: set[CodeType], retained_frames: tuple[FrameType, ...] = ()
) -> None:
    """Restore tracing on cleared code without re-enabling another tool's DISABLE locations."""
    if not cleared_codes:
        return
    representatives = dict[_stdlib_types.CodeType, _stdlib_types.FrameType]()
    heads = list(retained_frames)
    heads.extend(_stop.recovery.origin_stack)
    with contextlib.suppress(Exception):
        heads.extend(sys._current_frames().values())  # pyright: ignore[reportPrivateUsage]
    for head in heads:
        frame: FrameType | None = head
        while frame is not None:
            code = frame.f_code
            if code in cleared_codes:
                previous = representatives.get(code)
                if previous is None or frame.f_trace_opcodes:
                    representatives[code] = frame
            frame = frame.f_back
    # Retained unwound frames repair future calls too. Prefer an opcode-traced frame so an
    # untraced frame sharing its code cannot disable another thread's active opcode events.
    for frame in representatives.values():
        opcodes = frame.f_trace_opcodes
        with contextlib.suppress(Exception):
            frame.f_trace_opcodes = not opcodes
            frame.f_trace_opcodes = opcodes


def _on_track_instruction(_code: CodeType, _offset: int, frame: FrameType) -> None:
    """Retire resumed and unwound origin frames and drop their local monitoring events."""
    _stop.recovery.track_instruction(frame)


def _on_track_return(_code: CodeType, _offset: int, _retval: object) -> None:
    """Acknowledge delivery when any interrupted frame returns normally."""
    recovery = _stop.recovery
    if recovery.transaction > 0 or recovery.mode != "tracking":
        return
    frame = sys._getframe(1)  # pyright: ignore[reportPrivateUsage] - inspect returning frame
    if frame in recovery.origin_offsets:
        recovery.acknowledge()


def _raise_stop(interrupted_frame: FrameType | None = None) -> NoReturn:
    """Record the interrupted stack, arm live delivery tracking, and raise ``WorkerTerminated``."""
    raise_frame = sys._getframe(0)  # pyright: ignore[reportPrivateUsage] - record raise origin
    frames = _bounded_stage_frames(interrupted_frame)
    exc = WorkerTerminated()
    _stop.recovery.begin(exc, raise_frame, frames)
    _stop.recovery.arm_tracking(frames)
    raise exc


def _fire_continuation(frame: FrameType) -> None:
    """Redeliver the stop once ``frame`` matches an armed continuation frame by identity."""
    recovery = _stop.recovery
    if recovery.transaction > 0 or recovery.mode != "continuation":
        return
    if not any(frame is entry for entry in recovery.continuation_frames):
        return
    recovery.reset()
    if not _stop.stage_running:
        return
    signum = signal.SIGTERM if _stop.exit_requested else signal.SIGINT
    recovery.dispatch_frame = frame
    try:
        _send_main_thread_signal(os.getpid(), signum)
    finally:
        recovery.dispatch_frame = None


def _on_continuation_instruction(code: CodeType, offset: int, frame: FrameType) -> None:
    """Redeliver when an armed ancestor runs its next non-NOP instruction."""
    recovery = _stop.recovery
    if recovery.transaction > 0 or recovery.mode != "continuation":
        return
    if not any(frame is entry for entry in recovery.continuation_frames):
        return
    # A native signal raises only where CPython checks pending signals, never at NOP; skipping NOP
    # keeps continuation raises at points a real Ctrl-C could reach and avoids compiler NOP gaps
    # outside nested try exception-table ranges.
    if offset < len(code.co_code) and code.co_code[offset] == _NOP_OPCODE:
        return
    _fire_continuation(frame)


def _on_recovery_instruction(code: CodeType, offset: int) -> None:
    """Persistent INSTRUCTION callback dispatching between delivery tracking and continuation."""
    recovery = _stop.recovery
    if recovery.transaction > 0:
        return
    frame = sys._getframe(1)  # pyright: ignore[reportPrivateUsage] - inspect monitored frame
    if recovery.mode == "tracking":
        _on_track_instruction(code, offset, frame)
    elif recovery.mode == "continuation":
        _on_continuation_instruction(code, offset, frame)


def _on_continuation_unwind(_code: CodeType, _offset: int, _exception: BaseException) -> None:
    """Redeliver when an armed ancestor unwinds before executing another instruction."""
    frame = sys._getframe(1)  # pyright: ignore[reportPrivateUsage] - inspect unwinding frame
    _fire_continuation(frame)


def _recover_discarded_stop(unraisable: sys.UnraisableHookArgs) -> None:
    """Confirm and recover an exact ``WorkerTerminated`` instance discarded at a C boundary."""
    frame = sys._getframe(0)  # pyright: ignore[reportPrivateUsage] - locate outermost hook frame
    outer = frame
    cursor = frame.f_back
    while cursor is not None:
        if cursor.f_code is _recover_discarded_stop.__code__:
            outer = cursor
        cursor = cursor.f_back
    caller = outer.f_back
    if (
        _stop.stage_running
        and threading.current_thread() is threading.main_thread()
        and _stop.recovery.confirmed_discard(unraisable, caller)
    ):
        if _stop.recovery.arm_continuation(_bounded_stage_frames(caller)):
            return
        _stop.recovery.reset()
    previous = _stop.recovery.previous_unraisablehook or sys.__unraisablehook__
    previous(unraisable)


def _shield_boundary(frame: FrameType | None) -> tuple[FrameType | None, bool]:
    """Return ``(outermost_hook_frame, in_monitoring_mutation)`` for the interrupted stack."""
    hook_frame: FrameType | None = None
    mutating = False
    mutation_codes = (
        *_StopRecovery.mutation_codes(),
        _fire_continuation.__code__,
        _on_continuation_instruction.__code__,
        _on_continuation_unwind.__code__,
        _on_recovery_instruction.__code__,
        _on_track_instruction.__code__,
        _on_track_return.__code__,
        _restore_trace_opcodes.__code__,
    )
    while frame is not None:
        code = frame.f_code
        if code is _recover_discarded_stop.__code__:
            hook_frame = frame
        if code in mutation_codes:
            mutating = True
        frame = frame.f_back
    return hook_frame, mutating


def _trace_callback_code(trace_fn: object) -> CodeType | None:
    while isinstance(trace_fn, functools.partial):
        trace_fn = trace_fn.func
    if trace_fn is None:
        return None
    trace_code = getattr(trace_fn, "__code__", None)
    if not isinstance(trace_code, _stdlib_types.CodeType):
        func = getattr(trace_fn, "__func__", None)
        trace_code = getattr(func, "__code__", None)
    if not isinstance(trace_code, _stdlib_types.CodeType) and callable(trace_fn):
        trace_code = getattr(trace_fn.__call__, "__code__", None)
    return trace_code if isinstance(trace_code, _stdlib_types.CodeType) else None


def _in_active_trace_callback(frame: FrameType | None) -> bool:
    """Recognize global and delegated local trace callbacks without changing their tracing."""
    trace_fn = sys.gettrace()
    if trace_fn is None:
        return False
    global_code = _trace_callback_code(trace_fn)
    while frame is not None:
        if global_code is not None and frame.f_code is global_code:
            return True
        traced_frame = frame.f_back
        if traced_frame is not None:
            local_code = _trace_callback_code(traced_frame.f_trace)
            if local_code is not None and frame.f_code is local_code:
                return True
        frame = traced_frame
    return False


def _request_stop(frame: FrameType | None) -> None:
    """Interrupt the running stage, deferring via ancestor continuation if inside recovery."""
    if not _stop.stage_running:
        return
    recovery = _stop.recovery
    if recovery.dispatch_frame is not None:
        # The continuation has completed teardown; its deliberate signal consumes the pending
        # delivery instead of being deferred again by the continuation's own stack frames.
        _raise_stop(recovery.dispatch_frame)
    hook_frame, mutating = _shield_boundary(frame)
    if hook_frame is not None or mutating or recovery.transaction > 0:
        if (
            not recovery.interrupted
            and hook_frame is not None
            and not mutating
            and recovery.transaction == 0
        ):
            recovery.arm_continuation(_bounded_stage_frames(hook_frame.f_back))
        return
    if recovery.mode == "deferred":
        # Raising inside a sys.settrace callback makes CPython clear sys.settrace; let the
        # callback return and take the watchdog's next signal outside it.
        if _in_active_trace_callback(frame):
            return
        recovery.reset()
        _raise_stop(frame)
    if recovery.interrupted:
        return
    _raise_stop(frame)


def _interrupt_stage(_signum: int, frame: FrameType | None) -> None:
    """SIGINT handler of a worker: Ctrl-C at a terminal, which reaches Pivot and its workers at
    once. Interrupt the running stage once, so its cleanup runs, and keep the worker up until
    Pivot stops it: loky takes a worker that exits on its own for a broken pool and SIGKILLs
    every other worker, cutting their cleanup off."""
    if not _stop.stage_running:
        return
    _stop.stop_requested = True
    _request_stop(frame)


def _stop_worker(_signum: int, frame: FrameType | None) -> None:
    """SIGTERM handler of a worker: interrupt the running stage once, exit once it has unwound
    and it may exit (``_exit_permitted``), and exit regardless after ``TERMINATION_GRACE_S``. An
    idle worker that may exit exits at once.

    A SIGTERM to Pivot's whole process group (systemd, GNU ``timeout``) reaches the worker while
    loky's executor still lists it, also one sent while the worker was still starting: the worker
    starts with SIGTERM blocked, and ``unwind_when_stopped`` unblocks it only once this handler is
    installed. The worker then waits to exit until Pivot takes it out and sends its own SIGTERM
    (``WorkerPool._stop_workers``), or dies, and runs no stage meanwhile (``execute_stage``). A
    worker that inherited SIGTERM as ignored, from a Pivot process that ignores it, ignores such a
    SIGTERM entirely, as ``unwind_when_stopped`` keeps an inherited ignored SIGINT ignored: that
    Pivot keeps running and needs its workers. Pivot's own stop and its death still stop the
    worker."""
    if _stop.sigterm_ignored and not _exit_permitted(keep=False):
        return
    _stop.stop_requested = True
    _stop.exit_requested = True
    _start_exit_timer()
    if not _stop.stage_running:
        if _exit_permitted(keep=True):
            _exit_worker(0)
        return
    _request_stop(frame)


def _raise_if_stopped() -> None:
    """Refuse to start, or to commit the result of, a stage whose run was cancelled: one that
    caught ``WorkerTerminated`` and carried on, or one a stopped worker took while it waits to
    exit (``_stop_worker``)."""
    if _stop.stop_requested:
        raise WorkerTerminated


def unwind_when_stopped(parent_pid: int) -> None:
    """Loky worker initializer: stop this worker when it is told to or its parent dies.

    SIGTERM (``WorkerPool.hard_cancel``, sent at the main thread by ``terminate``) or SIGINT
    (Ctrl-C at a terminal) raises ``WorkerTerminated`` in the running stage, so its cleanup runs
    (stopping the processes or containers it started); after SIGTERM the worker then exits, once
    Pivot has taken it out of loky's executor (``_stop_worker``). When the Pivot process that
    started the worker dies, as when it is SIGKILLed, a watchdog thread sends this worker's main
    thread SIGTERM (a signal to that thread interrupts a blocking call there) and exits the
    worker after ``TERMINATION_GRACE_S`` itself, in case the stage replaced the SIGTERM handler
    or is blocked where no signal reaches it. Every exit first kills the processes still
    descended from the worker.

    A SIGINT the worker inherited as ignored (pivot run as a background job of a
    non-interactive shell) stays ignored, as it does for pivot itself. A SIGTERM inherited as
    ignored (a launcher's ``trap '' TERM``, which pivot keeps) is ignored too until Pivot takes
    the worker out of loky's executor or dies, so a SIGTERM to the whole process group leaves
    watch working; Pivot's own stop still reaches the worker (``_stop_worker``).

    The worker starts with SIGTERM and SIGINT (``STOP_SIGNALS``) blocked (``core._WorkerProcess``),
    since loky lists it before this runs: a stop sent to the whole process group in between would
    kill it, and loky would take the pool for broken and SIGKILL every other worker it lists,
    cutting a running stage's cleanup off. Such a stop stays pending until this unblocks both
    signals, once their handlers are installed, and then reaches them as it would reach an idle
    worker. The watchdog thread starts before that and keeps both blocked, so a stop sent to the
    process reaches the main thread.
    """
    _stop.parent_pid = parent_pid
    # Read before ``_stop_worker`` replaces it: exec keeps an ignored signal ignored, so the
    # worker of a Pivot process that ignores SIGTERM starts with it ignored. Starting with it
    # blocked changes no disposition.
    _stop.sigterm_ignored = signal.getsignal(signal.SIGTERM) is signal.SIG_IGN
    # A process that multiprocessing did not start, which runs this initializer directly, is no
    # loky worker and holds no semaphore.
    if multiprocessing.parent_process() is not None:
        _stop.exit_lock = _exit_lock_of(multiprocessing.current_process())
    with contextlib.suppress(Exception):
        _tgkill()
    _reserve_recovery_tool()
    if sys.unraisablehook is not _recover_discarded_stop:
        _stop.recovery.previous_unraisablehook = sys.unraisablehook
        sys.unraisablehook = _recover_discarded_stop
    signal.signal(signal.SIGTERM, _stop_worker)
    if signal.getsignal(signal.SIGINT) is not signal.SIG_IGN:
        signal.signal(signal.SIGINT, _interrupt_stage)
    main_thread = threading.main_thread().ident
    assert main_thread is not None

    def _watch_parent() -> None:
        recovery = _stop.recovery
        pause = threading.Event()
        backoff = 0.001
        try:
            while os.getppid() == parent_pid:
                if _stop.stage_running and recovery.mode == "deferred":
                    # Deliver immediately on wake; if a shielded boundary is still on the stack,
                    # _request_stop defers harmlessly and the next retry lands once it returns.
                    signum = signal.SIGTERM if _stop.exit_requested else signal.SIGINT
                    delivered = False
                    with contextlib.suppress(Exception):
                        _send_main_thread_signal(os.getpid(), signum)
                        delivered = True
                    if not delivered:
                        with contextlib.suppress(Exception):
                            signal.pthread_kill(main_thread, signum)
                            delivered = True
                    if not delivered:
                        recovery.abandon_deferred()
                        continue
                    pause.wait(backoff)
                    backoff = min(backoff * 2, 0.02)
                    continue
                backoff = 0.001
                recovery.redelivery_event.clear()
                if _stop.stage_running and recovery.mode == "deferred":
                    continue
                recovery.redelivery_event.wait(1.0)
            _stop.exit_requested = True  # first: a stage starting now keeps stop_requested set
            _stop.stop_requested = True
            recovery.stop_redelivery()
            _start_exit_timer()
            signal.pthread_kill(main_thread, signal.SIGTERM)
        finally:
            recovery.stop_redelivery()

    _stop.recovery.redelivery_thread_alive = True
    try:
        _start_pivot_thread(
            threading.Thread(target=_watch_parent, daemon=True, name="pivot-parent-watch")
        )
    except Exception:
        _stop.recovery.stop_redelivery()
        raise
    # Only now, with both handlers installed and the watchdog started with both still blocked: a
    # stop sent while the worker started is delivered here, to those handlers.
    signal.pthread_sigmask(signal.SIG_UNBLOCK, STOP_SIGNALS)


class _QueueLoggingHandler(logging.Handler):
    """Logging handler that sends records to the output queue.

    Installed per-task in execute_stage() to capture log messages from worker processes.
    This ensures logging (e.g., stale lock warnings) appears in TUI Logs panel instead
    of corrupting the display by writing to inherited stderr.
    """

    _stage_name: str
    _queue: Queue[OutputMessage]

    def __init__(
        self, stage_name: str, output_queue: Queue[OutputMessage], level: int = logging.INFO
    ) -> None:
        super().__init__(level=level)
        self._stage_name = stage_name
        self._queue = output_queue
        self.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))

    @override
    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            with contextlib.suppress(queue.Full, ValueError, OSError):
                self._queue.put(
                    LogMessage(
                        kind=OutputMessageKind.LOG, stage=self._stage_name, line=msg, is_stderr=True
                    ),
                    block=False,
                )
        except Exception:
            pass  # Never raise from emit - could cause recursion

    @override
    def handleError(self, record: logging.LogRecord) -> None:
        pass  # Suppress default stderr writing to prevent TUI corruption


@contextlib.contextmanager
def _queue_logging(stage_name: str, output_queue: Queue[OutputMessage]) -> Generator[None]:
    """Context manager to capture logging to the output queue.

    Removes stream handlers that write to stdout/stderr (which would corrupt TUI)
    and installs a handler that sends log records to the output queue instead.
    Original handlers are restored on exit.

    Note: Handler manipulation is not fully atomic, but this is acceptable because:
    1. Worker processes are single-threaded for stage execution
    2. Individual addHandler/removeHandler calls are internally synchronized
    3. Worst case is a brief window where a log goes to the wrong handler
    """
    handler = _QueueLoggingHandler(stage_name, output_queue)
    root_logger = logging.getLogger()

    # Remove existing stderr/stdout handlers to prevent TUI corruption
    removed_handlers = list[logging.Handler]()
    for h in root_logger.handlers[:]:
        if isinstance(h, logging.StreamHandler):
            stream_handler = cast("logging.StreamHandler[Any]", h)
            if hasattr(stream_handler, "stream") and stream_handler.stream in (
                sys.stderr,
                sys.stdout,
            ):
                root_logger.removeHandler(stream_handler)
                removed_handlers.append(stream_handler)

    root_logger.addHandler(handler)
    try:
        yield
    finally:
        root_logger.removeHandler(handler)
        for h in removed_handlers:
            root_logger.addHandler(h)


class WorkerStageInfo(TypedDict):
    """Stage info subset passed to worker processes."""

    func: Callable[..., Any]
    fingerprint: dict[str, str]
    deps: dict[str, types.ArtifactRef]
    outs: list[types.ArtifactRef]
    store_spec: store_mod.StoreSpec
    signature: inspect.Signature | None
    params: stage_def.StageParams | None
    variant: str | None
    overrides: parameters.ParamsOverrides
    run_id: str
    force: bool
    no_commit: bool
    params_arg_name: str | None
    project_root: pathlib.Path
    state_dir: pathlib.Path
    state_dir_resolution: state_dir_mod.StateDirResolution
    collection_params: dict[str, str]
    incremental_inputs: dict[str, types.ArtifactIdentity]
    # The fingerprint downgraded a refusal to a warning: the run cache is neither read nor written.
    unsafe_fingerprint: bool
    # The stage is `@no_fingerprint`: its declared files are its code, so the imports its body
    # makes get no coverage check; the source-trust check still reads its declared files and its
    # loaders' code and `owner:` entries (`_used_modules`).
    no_fingerprint: bool
    # Original absolute spellings, preserving links and `..`; AST stages declare no code files.
    declared_code_files: tuple[str, ...]
    loaded_sources_token: str
    loaded_sources: NotRequired[dict[str, str]]
    # The submodules the stage reads through their packages (`RegistryStageInfo.read_submodules`)
    # that the coordinator holds bound on them, a package before its submodules
    # (`executor.core.prepare_worker_info`), set when there is one: the name of each that
    # cloudpickle pickles by reference, which the worker imports, and each it pickles by value whose
    # trial pickle with the coordinator's own pickler succeeds or raises its refusal of a value the
    # module holds (`core._pickles_alone`), the module itself, sent in the stage's pickle. The
    # worker binds them on their packages while the stage runs (`_sent_submodules_bound`). Why:
    # `docs/architecture/fingerprinting.md`, "Imports a Stage Makes While It Runs".
    sent_submodules: NotRequired[tuple[ModuleType | str, ...]]
    # The remote whose run-cache rows the run reads (`pivot repro --remote-run-cache`), or None:
    # with no lock that matches and no local row, the stage is restored from the remote's row
    # when the remote holds one (`_read_remote_row`).
    remote_run_cache: run_cache.RemoteRef | None
    # Shared only when the run reads this remote; already-dispatched stages check it too.
    remote_unreachable_event: NotRequired[threading.Event]
    # For an instance of a mapped stage, that stage's name (`RegistryStageInfo.instance_of`):
    # each lock and `--no-commit` record of the stage records it.
    instance_of: NotRequired[str]


@dataclasses.dataclass(slots=True)
class _RemoteRowRead:
    """What the read of a stage's remote run-cache row found, which the stage's result reports
    whatever the stage then does (``StageResult.remote_miss``, ``remote_unreachable``), and the
    objects a hit downloaded, which a restore from it records (``_fetched_writes``)."""

    miss: str | None = None  # the miss's line (``run_cache.describe_miss``); None for no row
    unreachable: bool = False
    fetched: list[str] = dataclasses.field(default_factory=list[str])


def _error_on_one_line(exc: BaseException) -> str:
    """The type and message of `exc` on one line: the last entry of its description (a
    `SyntaxError`'s follows the lines that place it), its notes left out and the non-empty lines
    of a message, each stripped, joined by spaces. It is described as
    `traceback.format_exception_only` describes an error, with no traceback, and with no source
    line looked up for an error it chains: a lookup can raise (`zipimporter` decodes a module's
    source as UTF-8 whatever its coding cookie says).

    Describing it runs the error's own code (a `__notes__` property, the `__dir__` it reads for a
    suggestion, a metaclass `__getattribute__` through which it reads the class's `__qualname__`),
    where CPython's description catches at most an `Exception`. Where describing it raises
    anything but `WorkerTerminated`, the text is the class's qualified name alone, without its
    module (`Outer.Error`, where the line would read `company.local.Outer.Error: boom`), read with
    `type.__getattribute__`, so no metaclass `__getattribute__` runs. A class body can store a
    `str` subclass as its `__qualname__`; the name is copied into a plain `str` with
    `str.__str__`, which runs none of that subclass's methods, so neither does the warning's `%s`
    that formats it. The result is always a plain `str`. `WorkerTerminated` is raised: an
    interrupt of the run stays one."""
    try:
        described = traceback.TracebackException(
            type(exc), exc, None, compact=True, lookup_lines=False
        )
        described.__notes__ = None
        entry = list(described.format_exception_only())[-1]
    except WorkerTerminated:
        raise
    except BaseException:
        return str.__str__(type.__getattribute__(type(exc), "__qualname__"))
    return " ".join(line.strip() for line in entry.splitlines() if line.strip())


@contextlib.contextmanager
def _sent_submodules_bound(submodules: Sequence[ModuleType | str]) -> Generator[None]:
    """Bind each of `submodules` (`WorkerStageInfo.sent_submodules`, a package before its
    submodules) on its package, as the import of a submodule binds it there, for everything of
    the stage: its parameter overrides, input loaders, the stage and its output writers. Code that
    cloudpickle sent by value runs none of its module's imports, and so finds through the package
    (`company.local.f()`, after `import company.local` in its module) only what is bound there, as
    a plain run of that code finds what its import bound.

    A module sent by name is imported here (`importlib.import_module`), which binds it on its
    package where it loads it; `sys.modules` holds what that import put there, as after any
    import. Where that import raises (any `Exception`, `SystemExit` or `KeyboardInterrupt`), one
    warning, logged into the stage's output (`_queue_logging`), names the module and the error on
    one line (`_error_on_one_line`), nothing is bound for it, and the stage runs: code that reads
    the module through its package fails there with `AttributeError`, as in Pivot 0.10.4, which
    binds nothing on the package; a run that does not read it runs. An interrupt of the run
    (`WorkerTerminated`), raised by the import or while the error is described, stays one. A
    module sent by value is bound as it came, with no import, and adds nothing to `sys.modules`.
    A module is bound only where this process holds its package (`sys.modules`) and the package
    holds no attribute of that name, read through `vars` so no `__getattr__` runs: a module an
    import in this process bound there (a helper the worker imports by name that runs
    `from company.local import Mode`) is the copy that code holds, and stays.

    On the way out, also when the stage fails or an interrupt leaves before the stage starts, each
    binding made here is removed where the package still holds that module, so no later stage of
    this worker finds it."""
    bound = list[tuple[_stdlib_types.ModuleType, str, _stdlib_types.ModuleType]]()
    try:
        for submodule in submodules:
            if isinstance(submodule, _stdlib_types.ModuleType):
                module = submodule
            else:
                try:
                    module = importlib.import_module(submodule)
                except WorkerTerminated:
                    raise
                except (Exception, SystemExit, KeyboardInterrupt) as exc:
                    logger.warning(
                        "Could not import module '%s', which the stage reads through its "
                        + "package: %s. The module is not bound on its package, so code that "
                        + "reads it through the package fails.",
                        submodule,
                        _error_on_one_line(exc),
                    )
                    continue
            package, _, attribute = module.__name__.rpartition(".")
            parent = sys.modules.get(package)
            if isinstance(parent, _stdlib_types.ModuleType) and attribute not in vars(parent):
                setattr(parent, attribute, module)
                bound.append((parent, attribute, module))
        yield
    finally:
        for parent, attribute, module in reversed(bound):
            if vars(parent).get(attribute) is module:
                delattr(parent, attribute)


def _make_result(
    status: Literal[StageStatus.RAN, StageStatus.CACHED, StageStatus.FAILED],
    reason: str,
    ring_buffer: _OutputRingBuffer,
    input_hash: str | None = None,
    file_hash_entries: list[FileHashEntry] | None = None,
) -> StageResult:
    """Build StageResult with collected metrics for cross-process transfer."""
    result = StageResult(
        status=status,
        reason=reason,
        input_hash=input_hash,
        output_lines=ring_buffer.snapshot(),
        metrics=metrics.get_entries(),
    )
    if file_hash_entries:
        result["deferred_writes"] = DeferredWrites(file_hash_entries=file_hash_entries)
    return result


def _execute_stage(
    stage_name: str,
    stage_info: WorkerStageInfo,
    cache_dir: pathlib.Path,
    output_queue: Queue[OutputMessage],
    remote_read: _RemoteRowRead,
) -> StageResult:
    """Worker function executed in separate process. Must be module-level for pickling.

    ``remote_read`` receives what the read of the stage's remote run-cache row found, for
    ``execute_stage`` to report.

    Flag interactions:
    - --force: Always run stage, even if skip detection says it's unchanged
    """
    # Clear metrics at start - each stage collects its own metrics
    metrics.clear()
    # ``cache_dir`` is the cache root the engine resolved from config (the directory holding
    # ``files/``), as spelled there: the naming lock lives in it, the same file `pivot gc`
    # locks. The store's object root is resolved, so a ``files`` symlink would move its parent.
    naming_root = cache_dir
    ring_buffer = _OutputRingBuffer()
    state_dir = stage_info["state_dir"]
    project_root = stage_info["project_root"]
    project_state_dir = state_dir_mod.locate_state_dir(project_root)
    store = store_mod.store_from_spec(stage_info["store_spec"])

    def register_before_restore() -> None:
        """Register the project in the cache the store restores from, before a skipped stage
        links that cache's objects outside a publishing unit. `execute_stage` is exported, so a
        caller without the engine's registration restores here; the store spec names the
        cache's object root as spelled in config (the store itself resolves it)."""
        naming.register_use(
            pathlib.Path(stage_info["store_spec"]["cache_dir"]).parent,
            project_root,
            project_state_dir,
        )

    # Set project root cache explicitly - workers in reusable pool may have
    # stale cache from previous execution in different project/test.
    project._project_root_cache = project_root  # pyright: ignore[reportPrivateUsage]

    # Ensure worker has correct cwd for this stage (workers in reusable pool
    # may have stale cwd from previous execution in different project).
    # _queue_logging captures log messages to the output queue (for TUI display), among them the
    # warning of a submodule sent by name whose import fails.
    # _sent_submodules_bound binds the submodules sent with the stage first, before the parameter
    # overrides, for everything of the stage, and removes the bindings on the way out. It imports
    # a submodule sent by name here, not as loky unpickles the call, where an import that raises
    # breaks the pool and fails every stage it runs.
    with (
        contextlib.chdir(project_root),
        _queue_logging(stage_name, output_queue),
        _sent_submodules_bound(stage_info.get("sent_submodules", ())),
    ):
        no_commit = stage_info["no_commit"]
        instance_of = stage_info["instance_of"] if "instance_of" in stage_info else None

        production_lock = lock.StageLock(stage_name, lock.get_stages_dir(stage_info["state_dir"]))
        current_fingerprint = _effective_source_fingerprint(stage_info, stage_info["fingerprint"])
        stage_outs = stage_info["outs"]

        params_instance = stage_info["params"]
        overrides = stage_info["overrides"]
        try:
            current_params = parameters.get_effective_params(params_instance, stage_name, overrides)
            if params_instance is not None:
                params_instance = parameters.apply_overrides(params_instance, stage_name, overrides)
        except pydantic.ValidationError as e:
            return _make_result(
                StageStatus.FAILED,
                f"Invalid params override in params.yaml: {e.error_count()} validation error(s)",
                ring_buffer,
            )

        # Acquire artifact locks (READ on deps, WRITE on outs)
        deps_info = stage_info["deps"]
        outs_info = stage_info["outs"]
        lock_requests = artifact_lock.expand_lock_requests(deps_info, outs_info, project_root)
        lock_service = artifact_lock.LocalFlockLockService(stage_info["state_dir"] / "locks")

        def _on_lock_status(_key: str, _mode: artifact_lock.LockMode, _elapsed: float) -> None:
            with contextlib.suppress(queue.Full):
                output_queue.put_nowait(
                    StateChange(
                        kind=OutputMessageKind.STATE, stage=stage_name, state="waiting_on_lock"
                    )
                )

        lock_handle = lock_service.acquire_many(lock_requests, on_status=_on_lock_status)

        input_hash: str | None = None
        try:
            with lock_handle:
                with contextlib.suppress(queue.Full):
                    output_queue.put_nowait(
                        StateChange(kind=OutputMessageKind.STATE, stage=stage_name, state="running")
                    )
                with stage_io.PIVOT_IO:
                    lock_data = production_lock.read(
                        cache_dir=store_cache_dir(store),
                        warn_old_format=False,
                        warn_newer_format=False,
                    )

                with _open_state_db(state_dir) as state_db:
                    # The *.pvt files the stage claims in its outputs: its lock's, and its
                    # nocommit: record's until a lock is written (a restore or a later run
                    # replaces them, as it does the lock's).
                    claims = stage_claims(
                        store,
                        stage_outs,
                        lock_data,
                        state_db.get_no_commit_record(stage_name),
                        project_root,
                        functools.partial(
                            ownership.record_members, project_root, state_dir, stage_name
                        ),
                        stage_lock=production_lock,
                    )
                    outputs_unusable: str | None = None
                    if lock_data is not None and not stage_info["force"]:
                        out_paths = [types.identity_key(out.identity) for out in stage_outs]
                        if can_skip_via_generation(
                            stage_name=stage_name,
                            fingerprint=current_fingerprint,
                            deps=stage_info["deps"],
                            outs_paths=out_paths,
                            current_params=current_params,
                            lock_data=lock_data,
                            state_db=state_db,
                            store=store,
                        ):
                            input_hash = run_history.stage_input_hash(
                                current_fingerprint,
                                current_params,
                                stage_info["deps"].values(),
                                lock_data["dep_hashes"],
                                stage_outs,
                            )
                            restored_entries = list[FileHashEntry]()
                            restoration = restore_outputs_to_hashes(
                                store,
                                stage_outs,
                                lock_data["output_hashes"],
                                state_db,
                                state_dir=project_state_dir,
                                listing_lock=None
                                if "older_format" in lock_data
                                else production_lock,
                                report_changes=True,
                                file_hash_entries=restored_entries,
                                claims=claims,
                                register=register_before_restore,
                            )
                            if restoration.available:
                                if not no_commit:
                                    record_membership(
                                        production_lock,
                                        lock_data,
                                        state_dir,
                                        instance_of,
                                        reader=state_db,
                                    )
                                return _make_result(
                                    StageStatus.CACHED,
                                    "unchanged (generation)",
                                    ring_buffer,
                                    input_hash=input_hash,
                                    file_hash_entries=restored_entries,
                                )
                            outputs_unusable = _outputs_unusable_reason(restoration)

                    hashed_dirs = dict[str, listing.HashedDirectory]()
                    dep_hashes, missing, unreadable, file_hash_entries = hash_dependencies(
                        stage_info["deps"], store, state_db, hashed_dirs=hashed_dirs
                    )

                    if missing:
                        return _make_result(
                            StageStatus.FAILED,
                            f"missing deps: {', '.join(missing)}",
                            ring_buffer,
                        )

                    if unreadable:
                        return _make_result(
                            StageStatus.FAILED,
                            f"unreadable deps: {', '.join(unreadable)}",
                            ring_buffer,
                        )

                    skip_reason, run_reason, input_hash = _check_skip_or_run(
                        stage_info,
                        lock_data,
                        current_fingerprint,
                        current_params,
                        dep_hashes,
                        unavailable_reads=None
                        if stage_info["force"]
                        else reads.lock_unavailable(lock_data, store_cache_dir(store)),
                    )

                    if outputs_unusable is not None and skip_reason is not None:
                        skip_reason = None
                        run_reason = outputs_unusable

                    # Override skip decision if force flag is set
                    if stage_info["force"] and skip_reason is not None:
                        skip_reason = None
                        run_reason = "forced"

                    if skip_reason is not None and lock_data is not None:
                        restored_entries = list[FileHashEntry]()
                        restoration = restore_outputs_to_hashes(
                            store,
                            stage_outs,
                            lock_data["output_hashes"],
                            state_db,
                            state_dir=project_state_dir,
                            listing_lock=None if "older_format" in lock_data else production_lock,
                            report_changes=True,
                            file_hash_entries=restored_entries,
                            claims=claims,
                            register=register_before_restore,
                        )
                        if restoration.available:
                            if not no_commit:
                                record_membership(
                                    production_lock,
                                    lock_data,
                                    state_dir,
                                    instance_of,
                                    reader=state_db,
                                )
                            # The dependencies read to decide, and the outputs read or restored
                            return _make_result(
                                StageStatus.CACHED,
                                skip_reason,
                                ring_buffer,
                                input_hash=input_hash,
                                file_hash_entries=file_hash_entries + restored_entries,
                            )
                        run_reason = _outputs_unusable_reason(restoration)

                    # The run-cache tier (`take_run_cache_row`, the walk's rule too): a local
                    # row, else the remote's, read before any naming unit (its objects are
                    # downloaded as a read by hash downloads them, holding no lock a collection
                    # waits on), then restored and committed inside one: the restore checks
                    # whether objects exist and creates workspace links, then the lock file names
                    # them (`commit_restore`, run inside the unit), and gc cannot delete while the
                    # unit is open. With no row to restore, nothing is named and no unit is taken;
                    # the engine registered the project before any stage ran
                    # (`Engine._orchestrate_execution`).
                    remote_ref = stage_info["remote_run_cache"]

                    def commit_restore(taken: RowRestore) -> StageResult:
                        """The result of a stage restored from a run-cache row, its lock written
                        and its deferred writes built (none committed under --no-commit)."""
                        reason = (
                            "unchanged (run cache)"
                            if taken.source == "local"
                            else "unchanged (remote run cache)"
                        )
                        fetched = _fetched_writes(remote_ref, remote_read.fetched)
                        if no_commit:
                            # Nothing is committed. The coordinator keeps the record of the
                            # outputs restored and the inputs that chose them, which `pivot
                            # commit` records while those inputs are current, and saves the
                            # file hashes of the dependencies read and the outputs restored.
                            writes = DeferredWrites(
                                file_hash_entries=file_hash_entries + taken.file_hash_entries,
                                no_commit_record=_no_commit_run(
                                    stage_outs,
                                    store,
                                    project_root,
                                    code_manifest=current_fingerprint,
                                    dep_hashes=dep_hashes,
                                    params=current_params,
                                    output_hashes=taken.output_hashes,
                                    read_hashes=taken.reads,
                                    instance_of=instance_of,
                                ),
                            )
                            if taken.source == "remote":
                                # The row read from the remote is a record the remote holds,
                                # not a result of this run: it is filed under --no-commit too
                                # (`engine._deferred_writes_to_apply`)
                                writes["run_cache_input_hash"] = input_hash
                                writes["run_cache_entry"] = taken.entry
                                writes.update(fetched)
                            return StageResult(
                                status=StageStatus.CACHED,
                                reason=reason,
                                input_hash=input_hash,
                                output_lines=ring_buffer.snapshot(),
                                metrics=metrics.get_entries(),
                                deferred_writes=writes,
                            )
                        _raise_if_stopped()
                        deferred = _commit_lock_and_build_deferred(
                            stage_info,
                            taken.lock_data,
                            input_hash,
                            taken.output_hashes,
                            production_lock,
                            state_db,
                            store=store,
                            hashed_dirs=hashed_dirs,
                            file_hash_entries=file_hash_entries + taken.file_hash_entries,
                            increment_outputs=taken.outputs_restored,
                            remote_row=run_history.is_remote_row(taken.entry),
                            recorded_by=listing.RUN_CACHE_ROW_RECORDS,
                        )
                        deferred.update(fetched)
                        return StageResult(
                            status=StageStatus.CACHED,
                            reason=reason,
                            input_hash=input_hash,
                            output_lines=ring_buffer.snapshot(),
                            metrics=metrics.get_entries(),
                            deferred_writes=deferred,
                            lock_written=True,
                        )

                    restored = take_run_cache_row(
                        RunCacheStage(
                            name=stage_name,
                            deps=stage_info["deps"],
                            outs=stage_outs,
                            incremental=bool(stage_info["incremental_inputs"]),
                            unsafe_fingerprint=stage_info["unsafe_fingerprint"],
                            force=stage_info["force"],
                            code_manifest=current_fingerprint,
                            params=current_params,
                            dep_hashes=dep_hashes,
                            lock_data=lock_data,
                            instance_of=instance_of,
                        ),
                        store,
                        state_db,
                        state_dir=project_state_dir,
                        project_root=project_root,
                        read_remote=None
                        if remote_ref is None
                        else functools.partial(
                            _read_remote_row,
                            stage_name,
                            remote_ref,
                            stage_outs,
                            remote_read,
                            output_queue,
                            stage_info["remote_unreachable_event"]
                            if "remote_unreachable_event" in stage_info
                            else None,
                        ),
                        restore=True,
                        unit=functools.partial(
                            naming.naming_unit,
                            naming_root,
                            project=(project_root, project_state_dir),
                        ),
                        commit=commit_restore,
                        claims=claims,
                    )
                    if restored is not None and not isinstance(restored, run_cache.RowMiss):
                        return restored

                output_keys = frozenset(types.identity_key(out.identity) for out in stage_outs)
                covered_modules = frozenset(
                    fingerprint.covered_user_modules(current_fingerprint, output_keys)
                )
                with (
                    _track_stage_imports(covered_modules) as stage_imports,
                    reads.recording(store_cache_dir(store)) as recorded,
                ):
                    written = _run_stage_function_with_store(
                        stage_info["func"],
                        stage_name,
                        output_queue,
                        ring_buffer,
                        params_instance,
                        stage_info["deps"],
                        stage_outs,
                        store,
                        stage_info["params_arg_name"],
                        stage_info["collection_params"],
                        stage_info["incremental_inputs"],
                        None if lock_data is None else lock_data["output_hashes"],
                        state_dir,
                        project_state_dir,
                        project_root,
                        claims,
                    )
                output_paths = written["paths"]
                read_hashes = recorded.hashes()
                fetched = recorded.fetched()
                # A @no_fingerprint stage declares its code as files (`code_deps`); that
                # declaration is its contract, so its body's imports get no coverage check.
                # `_untrusted_modules` below still checks its declared files' and loaders' source.
                uncovered = (
                    set[str]() if stage_info["no_fingerprint"] else stage_imports.uncovered()
                )
                lock_manifest = current_fingerprint
                # Under --no-commit no lock is written now: `pivot commit` writes this run's
                # manifest, marks included, when it records these same outputs.
                commit_note = (
                    " `pivot commit` keeps that when it records these outputs." if no_commit else ""
                )
                if uncovered:
                    modules = ", ".join(sorted(uncovered))
                    logger.warning(
                        "Stage '%s' imported user modules its fingerprint does not cover: %s. "
                        + "Its result will not be reused; the next run reruns it.%s Fix: import "
                        + "them statically and read them by name in the stage's own code "
                        + "(`import pkg.mod`, then `pkg.mod.NAME`, or pass `pkg.mod` itself), or "
                        + "move the values into StageParams.",
                        stage_name,
                        modules,
                        commit_note,
                    )
                    lock_manifest = {
                        **current_fingerprint,
                        f"{skip.UNCOVERED_IMPORT_KEY_PREFIX}{modules}": "",
                    }
                edited, unreadable = _untrusted_modules(
                    stage_info, current_fingerprint, output_keys, stage_imports, project_root
                )
                if edited:
                    edited_modules = ", ".join(edited)
                    logger.warning(
                        "Stage '%s' imported user modules that changed after pivot loaded them: "
                        + "%s. Its fingerprint records the code pivot loaded, so its result will "
                        + "not be reused; the next run reruns it.%s A watch or server session "
                        + "loads a changed module outside the project root when pivot starts "
                        + "again.",
                        stage_name,
                        edited_modules,
                        commit_note,
                    )
                    lock_manifest = dict(lock_manifest)
                    skip.mark_edited_source(lock_manifest, edited)
                if unreadable:
                    unreadable_modules = ", ".join(unreadable)
                    logger.warning(
                        "Stage '%s' uses user modules whose source pivot cannot read: %s. Pivot "
                        + "cannot tell which code ran, so its result is never reused; every run "
                        + "reruns it while pivot cannot read them.%s The first stage in each "
                        + "process that uses such a module logs why pivot cannot trust it, and "
                        + "what to do.",
                        stage_name,
                        unreadable_modules,
                        commit_note,
                    )
                    lock_manifest = dict(lock_manifest)
                    skip.mark_unreadable_source(lock_manifest, unreadable)
                output_hashes = dict[str, HashInfo]()
                if no_commit:
                    read = list[tuple[pathlib.Path, os.stat_result, str]]()
                    output_hashes = _hash_output_paths(
                        output_paths, cache_dir=store_cache_dir(store), pending=read
                    )
                    file_hash_entries.extend(cache.deferred_file_hash_entries(read))
                # Under --no-commit, write no lock, cache object, generation or run-cache
                # entry. Leave the record of what ran on which inputs, which `pivot commit` writes
                # if the outputs are still these and the inputs have not changed, and hand
                # file-hash cache entries to the coordinator for its best-effort save. The same
                # record already lists the `*.pvt` members this run wrote: each was recorded
                # before it was written, and the record stays until a lock is written.
                if no_commit:
                    no_commit_writes = DeferredWrites(
                        file_hash_entries=file_hash_entries,
                        no_commit_record=_no_commit_run(
                            stage_outs,
                            store,
                            project_root,
                            code_manifest=lock_manifest,
                            dep_hashes=dep_hashes,
                            params=current_params,
                            output_hashes=output_hashes,
                            read_hashes=read_hashes,
                            instance_of=instance_of,
                        ),
                    )
                    if fetched:
                        no_commit_writes["remote_hashes"] = fetched
                    return StageResult(
                        status=StageStatus.RAN,
                        reason=run_reason,
                        input_hash=input_hash,
                        output_lines=ring_buffer.snapshot(),
                        metrics=metrics.get_entries(),
                        deferred_writes=no_commit_writes,
                    )
                else:
                    # Hash and publish before the naming unit, so a large output's reading and
                    # copying holds no lock a waiting collection would turn into a stall for
                    # every other commit on the cache.
                    with stage_io.PIVOT_IO:
                        prepared = _prepare_outputs_with_store(
                            output_paths,
                            store,
                            project_state_dir,
                            hashed_dirs,
                            claims,
                            written["pvt_members"],
                        )
                    # A read by hash names nothing until the lock does, so a collection may have
                    # removed an object the stage read on a cache hit: fetch each such object
                    # again before the unit (no download inside one), and refuse inside it any
                    # that is still not in the cache.
                    unfetched = reads.fetch_missing(read_hashes, recorded)
                    fetched = recorded.fetched()
                    # Naming-lock unit (shared), the naming step only: re-check each object (one
                    # a collection removed since is published again), link the outputs, write the
                    # lock that names them. gc cannot delete while this unit is open.
                    with naming.naming_unit(naming_root, project=(project_root, project_state_dir)):
                        reads.require_cached(read_hashes, recorded.cache_dir, unfetched)
                        with stage_io.PIVOT_IO:
                            output_hashes = _commit_outputs_with_store(
                                output_paths,
                                store,
                                project_state_dir,
                                prepared,
                                claims,
                                written["pvt_members"],
                            )
                        for ref, path in output_paths.items():
                            output_hash = output_hashes[types.identity_key(ref.identity)]
                            file_hash_entries.extend(
                                cache.deferred_file_hash_entries(
                                    cache.known_file_hashes(
                                        path,
                                        output_hash,
                                        hashed_dirs[output_hash["hash"]]["listing"]
                                        if is_dir_hash(output_hash)
                                        else None,
                                    )
                                )
                            )

                        # Build lock data
                        new_lock_data = LockData(
                            code_manifest=lock_manifest,
                            params=current_params,
                            dep_hashes=_to_identity_hashes(dict(sorted(dep_hashes.items()))),
                            output_hashes=_to_identity_hashes(dict(sorted(output_hashes.items()))),
                            output_paths=lock_output_paths(stage_outs, store, project_root),
                        )
                        if read_hashes:
                            new_lock_data["reads"] = read_hashes
                        if instance_of is not None:
                            new_lock_data["instance_of"] = instance_of

                        # Single StateDB open for post-execution work. _open_state_db is the
                        # one-line unexpected-error boundary; keep it inside the naming unit.
                        with _open_state_db(state_dir) as state_db:
                            _raise_if_stopped()
                            deferred = _commit_lock_and_build_deferred(
                                stage_info,
                                new_lock_data,
                                input_hash,
                                output_hashes,
                                production_lock,
                                state_db,
                                store=store,
                                hashed_dirs=hashed_dirs,
                                reusable=not uncovered and not edited and not unreadable,
                                file_hash_entries=file_hash_entries,
                            )
                            if fetched:
                                deferred["remote_hashes"] = fetched
                            return StageResult(
                                status=StageStatus.RAN,
                                reason=run_reason,
                                input_hash=input_hash,
                                output_lines=ring_buffer.snapshot(),
                                metrics=metrics.get_entries(),
                                deferred_writes=deferred,
                                lock_written=True,
                            )
        except (
            exceptions.OutputMissingError,
            exceptions.CacheError,
            exceptions.CacheRestoreError,
            exceptions.CorruptListingError,
            exceptions.StageDefinitionError,
            exceptions.InvalidPathError,
            exceptions.OutputOwnershipError,
            exceptions.MemberRecordError,
        ) as exc:
            return _make_result(
                StageStatus.FAILED, exc.format_user_message(), ring_buffer, input_hash=input_hash
            )
        except SystemExit as e:
            return _make_result(
                StageStatus.FAILED,
                f"Stage called sys.exit({e.code})",
                ring_buffer,
                input_hash=input_hash,
            )
        except KeyboardInterrupt:
            return _make_result(
                StageStatus.FAILED,
                "KeyboardInterrupt",
                ring_buffer,
                input_hash=input_hash,
            )
        except Exception as exc:
            # The record keeps the traceback. The console prints one line only for a failure of
            # pivot's own I/O on state it owns (`stage_io`): its cache, its state database, the
            # stage's lock file, and preparing and creating the stage's output. Any other
            # failure, out of the stage function, a loader or writer, or anything unmarked,
            # prints its traceback as before; --verbose prints it in both cases.
            result = _make_result(
                StageStatus.FAILED,
                traceback.format_exc(),
                ring_buffer,
                input_hash=input_hash,
            )
            if stage_io.raised_by_pivot(exc):
                result["display_reason"] = exceptions.describe_error(exc)
            return result


def _open_state_db(state_dir: pathlib.Path) -> state.StateDB:
    """Open the stage's state database read-only; a failure to open it is pivot's own I/O."""
    with stage_io.PIVOT_IO:
        return state.StateDB(state_dir, readonly=True)


def user_code_files() -> list[str]:
    """Return source paths for user modules this process has loaded.

    A path that was deleted after import is still reported: the coordinator must restart
    instead of letting the worker keep executing the cached module.
    """
    files = set[str]()
    for module in tuple(sys.modules.values()):
        if not fingerprint.is_user_code(module):
            continue
        module_file = getattr(module, "__file__", None)
        if not isinstance(module_file, str):
            continue
        try:
            files.add(str(pathlib.Path(module_file).resolve(strict=False)))
        except OSError:
            files.add(str(pathlib.Path(module_file).absolute()))
    return sorted(files)


def _begin_stage() -> None:
    """Mark a stage running, clearing a Ctrl-C that interrupted the previous one. The running
    flag is set last, so a stop signal before it is handled as one to an idle worker."""
    _stop.recovery.reset()
    if not _stop.exit_requested:
        _stop.stop_requested = False
    _stop.stage_running = True


def execute_stage(
    stage_name: str,
    stage_info: WorkerStageInfo,
    cache_dir: pathlib.Path,
    output_queue: Queue[OutputMessage],
) -> StageResult:
    """Execute a stage and report every user-code module resident in this worker, and what the
    read of its remote run-cache row found: a miss other than no row (``remote_miss``), and a
    remote that could not be reached (``remote_unreachable``), whatever the stage then did. A
    worker stops new row reads in the run and reports the finding on ``output_queue`` as its
    read returns, before the stage runs (``_read_remote_row``). Reads already in flight still
    wait out their retries. The result repeats the report in case the queue message was lost.

    A stage interrupted by a stop signal (``unwind_when_stopped``) fails without committing
    anything. After SIGTERM or the death of its Pivot process, the worker exits once the stage
    has unwound instead of returning, waiting first, while loky's executor still lists it, until
    Pivot takes it out or dies (``_stop_worker``); a stage it takes meanwhile does not run. The
    engine runs it in a worker as a job of that worker (``core.execute_stage_as_job``).
    """
    invocation = state_dir_mod.begin_invocation(
        report=False,
        state_dirs={stage_info["project_root"]: stage_info["state_dir_resolution"]},
    )
    remote_read = _RemoteRowRead()
    try:
        _begin_stage()
        # A stopped worker that waits to exit runs no more stages.
        _raise_if_stopped()
        result = _execute_stage(stage_name, stage_info, cache_dir, output_queue, remote_read)
    except WorkerTerminated:
        # Raised outside the stage's own error handling, as while its logging is set up.
        result = StageResult(
            status=StageStatus.FAILED, reason="KeyboardInterrupt", input_hash=None, output_lines=[]
        )
    finally:
        _stop.stage_running = False
        _stop.recovery.reset()
        # Every way out of the stage drops its recorded failure, whose frames hold the stage's
        # locals and loaded inputs, so a warm worker does not keep them until its next stage.
        stage_io.clear()
        state_dir_mod.end_invocation(invocation)
    if _stop.exit_requested:
        _exit_when_permitted()
    if remote_read.miss is not None:
        result["remote_miss"] = remote_read.miss
    if remote_read.unreachable:
        result["remote_unreachable"] = True
    result["user_code_files"] = user_code_files()
    return result


def _to_identity_hashes(hashes: dict[str, HashInfo]) -> dict[types.ArtifactIdentity, HashInfo]:
    return {types.identity_from_key(key): info for key, info in hashes.items()}


class OutputRestoreResult(NamedTuple):
    """Whether output restoration succeeded and wrote workspace bytes.

    ``unavailable`` lists outputs that neither match their locked hash nor can be restored
    from the cache. ``empty_dirs_unrecorded`` lists outputs that hold every file their locked
    listing records plus empty directories it records none of (``unrecorded_empty_dirs_only``):
    restoring such an output would delete the directories, so the stage runs instead.
    ``to_restore`` lists outputs that differ from their locked hash and that the cache holds:
    a restore writes them from the cache, a check only names them, so a check whose result is
    available with nothing to restore writes nothing when restored. A check
    (``restore=False``) lists every such output; a restore stops at the first unusable one,
    since the stage must run anyway.
    """

    available: bool
    outputs_restored: bool
    unavailable: list[types.ArtifactRef]
    empty_dirs_unrecorded: list[types.ArtifactRef]
    to_restore: list[types.ArtifactRef]


def unrecorded_empty_dirs_only(expected: listing.DirListing, actual: listing.DirListing) -> bool:
    """Whether a directory output holding ``actual`` is ``expected``'s files plus empty
    directories, where ``expected`` records none.

    Pivot before 0.3.4 listed a directory's files alone, and a lock pivot 0.3.4 or later wrote
    for a directory with no empty directories looks the same; pivot reads such a lock as it is
    (``StageLock.read``), its listing recording no empty directories. Restoring an output to it
    deletes the empty directories on disk, and the stages that read the output then hash the
    stripped tree to the old value and stay cached, though a fresh build of a stage that makes
    the directories would hold them. Running the stage instead costs one run where the
    directories were only added by hand; that run rebuilds the output without them.
    """
    return (
        not expected["empty_dirs"]
        and bool(actual["empty_dirs"])
        and actual["files"] == expected["files"]
    )


def empty_dirs_unrecorded_reason(refs: list[types.ArtifactRef]) -> str:
    """Say why a stage whose lock is current must run: ``refs`` are its outputs whose lock does
    not record the empty directories they hold."""
    keys = ", ".join(types.identity_key(ref.identity) for ref in refs)
    return f"Output holds empty directories its lock does not record: {keys}"


def _outputs_unusable_reason(restoration: OutputRestoreResult) -> str:
    """The reason a stage whose lock is current runs because its outputs could not be used."""
    if restoration.empty_dirs_unrecorded:
        return empty_dirs_unrecorded_reason(restoration.empty_dirs_unrecorded)
    return "outputs missing from cache"


def stage_claims(
    store: store_mod.WorkspaceStore,
    outs: list[types.ArtifactRef],
    lock_data: LockData | None,
    no_commit_record: types.NoCommitRecord | None,
    project_root: pathlib.Path,
    recorder: ownership.MemberRecorder | None = None,
    *,
    stage_lock: lock.StageLock,
) -> ownership.StageClaims:
    """The stage's claims on the ``*.pvt`` files in its workspace outputs
    (``ownership.StageClaims``), from its lock (``stage_lock``, which read ``lock_data``; a
    directory's members from the listing committed beside it) and its ``nocommit:`` record."""
    locked = lock_data["output_hashes"] if lock_data is not None else {}
    paths = {out.identity: store.resolve_display_path(out) for out in outs}
    return ownership.stage_claims(
        project_root,
        {path: locked[identity] for identity, path in paths.items() if identity in locked},
        no_commit_record,
        cache_dir=store.cache_dir,
        recorder=recorder,
        listing_readers=ownership.lock_listing_readers(
            stage_lock, lock_data, paths, store.cache_dir
        ),
    )


@overload
def restore_outputs_to_hashes(
    store: store_mod.WorkspaceStore,
    outs: list[types.ArtifactRef],
    output_hashes: dict[types.ArtifactIdentity, HashInfo],
    state_db: state.StateDB | None,
    *,
    state_dir: pathlib.Path | None = None,
    listing_lock: lock.StageLock | None = None,
    restore: bool = True,
    report_changes: Literal[False] = False,
    file_hash_entries: list[FileHashEntry] | None = None,
    claims: ownership.StageClaims | None = None,
    register: Callable[[], None] | None = None,
    recorded_by: str = listing.LOCK_OR_PVT_RECORDS,
) -> bool: ...


@overload
def restore_outputs_to_hashes(
    store: store_mod.WorkspaceStore,
    outs: list[types.ArtifactRef],
    output_hashes: dict[types.ArtifactIdentity, HashInfo],
    state_db: state.StateDB | None,
    *,
    state_dir: pathlib.Path | None = None,
    listing_lock: lock.StageLock | None = None,
    restore: bool = True,
    report_changes: Literal[True],
    file_hash_entries: list[FileHashEntry] | None = None,
    claims: ownership.StageClaims | None = None,
    register: Callable[[], None] | None = None,
    recorded_by: str = listing.LOCK_OR_PVT_RECORDS,
) -> OutputRestoreResult: ...


def restore_outputs_to_hashes(
    store: store_mod.WorkspaceStore,
    outs: list[types.ArtifactRef],
    output_hashes: dict[types.ArtifactIdentity, HashInfo],
    state_db: state.StateDB | None,
    *,
    state_dir: pathlib.Path | None = None,
    listing_lock: lock.StageLock | None = None,
    restore: bool = True,
    report_changes: bool = False,
    file_hash_entries: list[FileHashEntry] | None = None,
    claims: ownership.StageClaims | None = None,
    register: Callable[[], None] | None = None,
    recorded_by: str = listing.LOCK_OR_PVT_RECORDS,
) -> bool | OutputRestoreResult:
    """Verify outputs match their recorded records and restore cacheable mismatches. A single
    file matches by its hash and its executable bit, so a file whose bit alone differs (a hand
    `chmod`) is restored with the recorded bit.

    ``listing_lock`` supplies a directory output's committed listing before the cache object,
    so an evicted listing object does not make a still-restorable output unavailable.
    ``file_hash_entries``, when given, receives a StateDB file-hash entry for every file the
    check had to read and every file restored from the cache, so the next check finds each
    without reading it. ``register``, when given, runs once before the first restore: a restore
    links cache objects into the workspace outside a publishing unit, so the project must be in
    the register of the cache it restores from first. A caller inside a naming unit passes none
    (that unit registered). ``claims`` (the stage's) decide which ``*.pvt`` files in an output
    are the stage's own, and record the ones a restore writes that the lock does not list
    (``store.WorkspaceStore.restore_from_cache``). With no ``listing_lock``, ``recorded_by``
    supplies the words for hash, count and size refusals: ``listing.RUN_CACHE_ROW_RECORDS``
    for a run-cache row's records, a lock's or a ``.pvt``'s words by default. Reads through
    ``listing_lock`` keep a lock's words.
    """
    unavailable = list[types.ArtifactRef]()
    empty_dirs_unrecorded = list[types.ArtifactRef]()
    to_restore = list[types.ArtifactRef]()
    outputs_restored = False
    for ref in outs:
        expected_hash = output_hashes.get(ref.identity)
        if expected_hash is not None:
            output_path = store.resolve_display_path(ref)
            read = list[tuple[pathlib.Path, os.stat_result, str]]()
            actual_hash: HashInfo | None
            actual_listing: listing.DirListing | None
            try:
                actual_hash, actual_listing = hash_output(
                    output_path,
                    state_db,
                    cache_dir=store.cache_dir,
                    pending=None if file_hash_entries is None else read,
                )
            except OSError:
                # An output the check cannot read differs from its lock. A symlink it cannot
                # classify raises UnreadableLinkError instead, so a caller refuses rather
                # than restoring over a link that may be a user's.
                actual_hash, actual_listing = None, None
            if file_hash_entries is not None:
                file_hash_entries.extend(cache.deferred_file_hash_entries(read))
            if actual_hash == expected_hash:
                continue
            members = None
            if is_dir_hash(expected_hash):
                try:
                    members = (
                        listing.read(
                            listing_lock.output_listing_path(ref.identity),
                            expected_hash,
                            store.cache_dir,
                        )
                        if listing_lock is not None
                        else store.cached_listing(expected_hash, recorded_by=recorded_by)
                    )
                except exceptions.ListingMissingError:
                    pass
                except exceptions.CorruptListingError as e:
                    # The output cannot be restored from this listing: the stage runs, which
                    # rewrites it.
                    logger.warning("%s", e.with_remedy())
            if (
                members is not None
                and actual_listing is not None
                and unrecorded_empty_dirs_only(members, actual_listing)
            ):
                empty_dirs_unrecorded.append(ref)
                if restore:
                    break
                continue
            if (members is not None or not is_dir_hash(expected_hash)) and (
                store.cache_contains(ref, expected_hash, members)
            ):
                to_restore.append(ref)
                if not restore:
                    continue
                restored = list[tuple[pathlib.Path, os.stat_result, str]]()
                if register is not None:
                    register()
                    register = None
                if store.restore_from_cache(
                    ref,
                    expected_hash,
                    state_dir=state_dir,
                    members=members,
                    recorded=restored,
                    claims=claims,
                ):
                    outputs_restored = True
                    if file_hash_entries is not None:
                        file_hash_entries.extend(cache.deferred_file_hash_entries(restored))
                    continue
        unavailable.append(ref)
        if restore:
            break
    available = not unavailable and not empty_dirs_unrecorded
    if report_changes:
        return OutputRestoreResult(
            available=available,
            outputs_restored=outputs_restored,
            unavailable=unavailable,
            empty_dirs_unrecorded=empty_dirs_unrecorded,
            to_restore=to_restore,
        )
    return available


def _effective_source_fingerprint(
    stage_info: WorkerStageInfo, manifest: dict[str, str]
) -> dict[str, str]:
    outputs = {types.identity_key(out.identity) for out in stage_info["outs"]}
    checked_manifest, used = _used_modules(stage_info, manifest, stage_info["project_root"])
    edited, unreadable = loaded_source.check_stage(
        checked_manifest,
        outputs,
        used,
        stage_info["loaded_sources_token"],
        stage_info["loaded_sources"] if "loaded_sources" in stage_info else None,
    )
    if not edited and not unreadable:
        return manifest
    effective = dict(manifest)
    if edited:
        skip.mark_edited_source(effective, edited)
    if unreadable:
        skip.mark_unreadable_source(effective, unreadable)
    return effective


def _check_skip_or_run(
    stage_info: WorkerStageInfo,
    lock_data: LockData | None,
    current_fingerprint: dict[str, str],
    current_params: dict[str, Any],
    dep_hashes: dict[str, HashInfo],
    *,
    unavailable_reads: types.UnavailableReads | None = None,
) -> tuple[str | None, str, str]:
    """Determine if stage can skip or must run: the skip reason (None: it runs), the run reason
    and the local run-cache key. Whether the run cache may restore the stage is
    ``take_run_cache_row``'s to decide. ``unavailable_reads`` is ``reads.lock_unavailable`` of
    ``lock_data``."""
    out_identities = [out.identity for out in stage_info["outs"]]
    dep_hashes_by_identity = _to_identity_hashes(dep_hashes)
    input_hash = run_history.stage_input_hash(
        current_fingerprint,
        current_params,
        stage_info["deps"].values(),
        dep_hashes_by_identity,
        stage_info["outs"],
    )
    decision = skip.check_stage(
        lock_data=lock_data,
        fingerprint=current_fingerprint,
        params=current_params,
        dep_hashes=dep_hashes_by_identity,
        out_paths=out_identities,
        unavailable_reads=unavailable_reads,
    )
    if decision["changed"]:
        return None, decision["reason"], input_hash
    return "unchanged", "", input_hash


def store_cache_dir(store: store_mod.WorkspaceStore) -> pathlib.Path | None:
    """The cache object root whose symlinks count as directory content for ``store``."""
    return store.cache_dir


def hash_output(
    path: pathlib.Path,
    state_db: state.StateDB | None = None,
    *,
    cache_dir: pathlib.Path | None = None,
    pending: list[tuple[pathlib.Path, os.stat_result, str]] | None = None,
) -> tuple[HashInfo, listing.DirListing | None]:
    """Compute output hash without saving to cache, with a directory's listing (None for a
    file).

    ``cache_dir`` is the cache object root whose symlinks count as directory content.
    ``pending`` receives the file-hash entry of each file read, as ``cache.hash_file`` says.
    """
    if path.is_dir():
        hashed = cache.hash_directory(path, state_db, cache_dir=cache_dir, pending=pending)
        return hashed["record"], hashed["listing"]
    return cache.hash_file_record(path, state_db, pending=pending), None


def lock_output_paths(
    outs: list[types.ArtifactRef],
    store: store_mod.WorkspaceStore,
    project_root: pathlib.Path,
) -> dict[types.ArtifactIdentity, str]:
    """Project-relative, POSIX output paths for a production workspace lock."""
    root = project_root.resolve()
    return {
        ref.identity: store.resolve_display_path(ref).relative_to(root).as_posix() for ref in outs
    }


def restored_lock_data(
    code_manifest: dict[str, str],
    params: dict[str, object],
    dep_hashes: dict[str, HashInfo],
    output_hashes: dict[str, HashInfo],
    reads: list[str],
    outs: list[types.ArtifactRef],
    store: store_mod.WorkspaceStore,
    project_root: pathlib.Path,
    *,
    instance_of: str | None,
) -> LockData:
    """The lock a restore from a run-cache row writes: the stage's current fingerprint
    (``code_manifest``) and ``params``, its dependencies' hashes and the row's output hashes,
    each sorted and keyed by identity, its outputs' paths (``lock_output_paths``), ``reads``,
    the objects the row's run read by hash, when it read any, and ``instance_of``, the mapped
    stage of an instance, when it is one."""
    lock_data = LockData(
        code_manifest=code_manifest,
        params=params,
        dep_hashes=_to_identity_hashes(dict(sorted(dep_hashes.items()))),
        output_hashes=_to_identity_hashes(dict(sorted(output_hashes.items()))),
        output_paths=lock_output_paths(outs, store, project_root),
    )
    if reads:
        lock_data["reads"] = reads
    if instance_of is not None:
        lock_data["instance_of"] = instance_of
    return lock_data


def record_membership(
    stage_lock: lock.StageLock,
    lock_data: LockData,
    state_dir: pathlib.Path,
    instance_of: str | None,
    *,
    reader: state.StateDB,
) -> None:
    """Record the membership the pipeline gives a stage now, as a committed run skips it on
    ``lock_data``, its lock as read under the artifact locks the skip holds: ``instance_of``, the
    mapped stage of an instance (``Pipeline.map``), or None for every other stage, such as a
    variant that skips on the lock an instance of its name left. Its lock
    (``lock.StageLock.record_instance_of``) and each of its `nocommit:` records in ``state_dir``
    and the project's other state directory (``state.record_instance_of``) get it where they
    record another; nothing else in either changes, and no generation or run-cache row is
    written. So a record an earlier run left agrees with the lock again, as the rule that every
    recorded membership must agree expects (``expansion.recorded_instance_of``).

    A stage whose name holds no ``@`` is neither an instance nor a stage of an instance's name,
    so no lock or record of it can hold the field: it is left alone, and a run of such stages
    reads nothing and opens no database for them.

    The coordinator's skip, in the thread call that decided it, and both skip tiers of
    ``execute_stage`` call it, under the artifact locks they decided under, and never for a
    run that commits nothing, a dry run or a command that only reads (``status``, ``verify``,
    ``--explain``)."""
    if "@" not in stage_lock.stage_name:
        return
    stage_lock.record_instance_of(lock_data, instance_of)
    state.record_instance_of(state_dir, stage_lock.stage_name, instance_of, reader=reader)


def _no_commit_run(
    stage_outs: list[types.ArtifactRef],
    store: store_mod.WorkspaceStore,
    project_root: pathlib.Path,
    *,
    code_manifest: dict[str, str],
    dep_hashes: Mapping[str, HashInfo],
    params: dict[str, Any],
    output_hashes: Mapping[str, HashInfo],
    read_hashes: list[str],
    instance_of: str | None,
) -> NoCommitRun:
    """The `nocommit:` record of a `--no-commit` run: the manifest its lock would have held, the
    inputs it read (``dep_hashes`` by identity key, and ``params``), the outputs it wrote or
    restored from the run cache (``output_hashes`` by identity key) with their paths, the
    executable bit of each single file of both (``dep_isexec``, ``output_isexec``), the objects
    it read by hash, and, for an instance, its mapped stage (``instance_of``)."""
    record = NoCommitRun(
        code_manifest=code_manifest,
        dep_hashes={key: hash_info["hash"] for key, hash_info in sorted(dep_hashes.items())},
        dep_isexec=_file_bits(dep_hashes),
        params=params,
        output_hashes={key: hash_info["hash"] for key, hash_info in sorted(output_hashes.items())},
        output_isexec=_file_bits(output_hashes),
        output_paths={
            types.identity_key(identity): path
            for identity, path in lock_output_paths(stage_outs, store, project_root).items()
        },
    )
    if read_hashes:
        record["reads"] = read_hashes
    if instance_of is not None:
        record["instance_of"] = instance_of
    return record


def _file_bits(hashes: Mapping[str, HashInfo]) -> dict[str, bool]:
    """The executable bit of each single file of ``hashes``, by its key; a directory, whose
    listing records its files' bits, and a file whose bit is unknown have none."""
    return {
        key: bit
        for key, hash_info in sorted(hashes.items())
        if (bit := types.recorded_bit(hash_info)) is not None
    }


def _set_deterministic_seeds() -> None:
    """Set random seeds for reproducible stage execution.

    Called before each stage to ensure determinism. Users can override
    by calling random.seed() or np.random.seed() in their stage code.
    """
    random.seed(0)
    try:
        import numpy as np

        np.random.seed(0)
    except ImportError:
        pass  # NumPy is optional; stdlib random is still seeded


def _execute_with_joblib_protection(func: Callable[..., Any], kwargs: dict[str, Any]) -> Any:
    """Run a stage with nested-parallelism defaults and install the loaded joblib queue hook.

    By default, configure joblib to use threading, which works well for GIL-releasing code
    (NumPy, pandas) and avoids resource_tracker race conditions.

    Users can override via PIVOT_NESTED_PARALLELISM=processes or by wrapping their Parallel calls
    in their own parallel_config() context. Bind an already-loaded joblib.pool.CustomizablePickler
    to the installed pool override so its queues also send project code by value.
    """
    try:
        from joblib import parallel_config
    except ImportError:
        parallel_config = None
    if parallel_config is None:
        # Called outside the except block so a stage error is not chained onto the ImportError.
        logger.debug("joblib not installed - nested parallelism protection disabled")
        return func(**kwargs)

    # core imports worker, so read its installed hook through ForkingPickler instead of importing
    # core here. An absent hook means initialization did not run, as in a direct in-process call.
    forking_override = getattr(multiprocessing.reduction.ForkingPickler, "reducer_override", None)
    joblib_pool = sys.modules.get("joblib.pool")
    if forking_override is not None and joblib_pool is not None:
        # Queues with reducers pickle with this pickler, not ForkingPickler, so it needs the hook.
        # Inspect the installed version and its per-send pickler construction with:
        # python -c 'import inspect, joblib, joblib.pool as p; print(joblib.__version__);
        # print(inspect.getsource(p.CustomizablePicklingQueue._make_methods))'
        joblib_pool.CustomizablePickler.reducer_override = forking_override

    # Environment variable allows users to opt into multiprocessing
    env_override = os.environ.get("PIVOT_NESTED_PARALLELISM")
    if env_override == "processes":
        # Disable memmapping to prevent resource_tracker race conditions.
        # This avoids KeyError tracebacks when Pivot's loky pool and joblib's
        # nested loky pool have concurrent cleanup.
        logger.debug("Nested parallelism: processes mode (memmapping disabled)")
        with parallel_config(backend="loky", max_nbytes=None):
            return func(**kwargs)

    # Default: threading backend (safe for NumPy/pandas workloads)
    logger.debug("Nested parallelism: threading mode")
    with parallel_config(backend="threading"):
        return func(**kwargs)


# How often a wait rechecks what can end it early: a terminated pool never finishes its pending
# results, and an owner can take over a child the child sweep waits on.
_POOL_POLL_S = 0.05
# How often the job-end wait rechecks a manager thread's wakeup pipe and an open pool's workers.
_SYNC_POLL_S = 0.005
# Each executor module whose records the job-end wait reads, with the attribute of its manager
# thread that holds the lock under which the executor starts a worker and adds it to `processes`.
_EXECUTOR_MODULES: tuple[tuple[ModuleType, str], ...] = (
    (concurrent.futures.process, "shutdown_lock"),
    (loky.process_executor, "processes_management_lock"),
)


def _wait_for_stage_pools() -> None:
    """Finish pool work and join unowned children before the job ends, leaving cached pools open.

    Called before output handling while the stage counts as running, so stop handlers interrupt
    the wait. Repeat after any work, since callbacks can create more. Only CPython and supported
    loky records are inspected; the child sweep leaves every LokyProcess alone, and of joblib's
    vendored loky reads only that class. The four limits are documented in
    docs/architecture/execution.md.
    """
    joined_pools = dict[int, Any]()
    swept_children: dict[int, BaseProcess] = {}
    while _finish_stage_pools(joined_pools, swept_children):
        pass


def _finish_stage_pools(
    joined_pools: dict[int, Any], swept_children: dict[int, BaseProcess]
) -> bool:
    """Run one pass and report whether work was awaited or live executors or counts changed."""
    before_executors = _executor_fingerprint()
    waited = False
    for module, _ in _EXECUTOR_MODULES:
        waited = _drain_executors(module) or waited
    waited = _drain_pools(_live_pools(), joined_pools) or waited
    waited = _sweep_children(swept_children) or waited
    return _executor_fingerprint() != before_executors or waited


def _snapshot[T](view: Callable[[], Iterable[T]]) -> tuple[T, ...]:
    """Copy a dictionary view, retrying if another thread changes its size during iteration."""
    while True:
        try:
            return tuple(view())
        except RuntimeError:
            continue


def _executor_fingerprint() -> dict[object, int]:
    """The submission count of each live executor, including ones created by done callbacks."""
    return {
        manager: _submitted(manager)
        for module, _ in _EXECUTOR_MODULES
        for manager in _snapshot(module._threads_wakeups.keys)
        if manager.is_alive()
    }


def _drain_executors(module: ModuleType) -> bool:
    """Join shutting-down managers without waiting on their futures; drain open executors.

    Open executors must stay open for later jobs. Never set _global_shutdown: later submit()
    calls would fail. A shutting-down manager handles cancellation itself. An open executor is
    drained once a sync with its manager thread (`_sync_manager_loop`) ends with no unfinished
    task and no task submitted since the sync began.
    """
    waited = False
    for manager, wakeup in _snapshot(module._threads_wakeups.items):
        synced_at: int | None = None
        while manager.is_alive():
            if manager.is_shutting_down():
                _wake(wakeup)
                manager.join()
                waited = True
                break
            # Read before the pending tasks, so that a task submitted after them changes it.
            submitted = _submitted(manager)
            pending = [
                item.future
                for item in _snapshot(manager.pending_work_items.values)
                if not item.future.done()
            ]
            if pending:
                waited = True
                # A callback of these futures can submit more work, or shut the executor down.
                _wait_until_done(pending)
            elif submitted != synced_at:
                # Tasks submitted since the last sync are done, and their callbacks may still run.
                _sync_manager_loop(manager, wakeup)
                synced_at = submitted
            else:
                break
    return waited


def _submitted(manager: Any) -> int:
    """How many tasks the manager thread's executor has taken (``_queue_count``), or -1 once the
    executor is collected and can take no more."""
    executor = manager.executor_reference()
    return -1 if executor is None else executor._queue_count


def _sync_manager_loop(manager: Any, wakeup: Any) -> None:
    """Return once an open executor's manager thread has come back to its wait for results.

    Both managers take a future out of ``pending_work_items`` and set its result before they run
    its done callbacks, so a stage can return while a callback, which may submit more work, still
    runs. Each manager clears its wakeup pipe each time its wait for a result or a wakeup ends,
    and it starts that wait only after the last result's callbacks and any worker replacement:
    a wakeup sent now stays unread until the manager comes back to that wait.
    """
    _wake(wakeup)
    pause = threading.Event()
    while manager.is_alive() and not manager.is_shutting_down() and _wakeup_pending(wakeup):
        pause.wait(_SYNC_POLL_S)


def _wake(wakeup: Any) -> None:
    """Wake a manager, taking loky's external shutdown lock when its record supplies one."""
    with contextlib.suppress(OSError, ValueError):
        if isinstance(wakeup, tuple):
            shutdown_lock, thread_wakeup = cast("tuple[Any, Any]", wakeup)
            with shutdown_lock:
                thread_wakeup.wakeup()
        else:
            wakeup.wakeup()


def _wakeup_pending(wakeup: Any) -> bool:
    """Whether a manager's wakeup pipe still holds a wakeup, read under the lock its closing
    takes: the wakeup's own in CPython, the executor's shutdown lock in loky."""
    lock, thread_wakeup = (
        cast("tuple[Any, Any]", wakeup) if isinstance(wakeup, tuple) else (wakeup._lock, wakeup)
    )
    with contextlib.suppress(OSError, ValueError), lock:
        return not thread_wakeup._closed and bool(thread_wakeup._reader.poll())
    return False


def _wait_until_done(futures: Sequence[Any]) -> None:
    """Wait through callbacks: futures.wait() can hang on a future left in CANCELLED."""
    count_down = _CountDown(len(futures))
    for future in futures:
        future.add_done_callback(count_down)
    count_down.finished.wait()


class _CountDown:
    """A done callback for ``count`` futures: ``finished`` is set once each has called it."""

    _left: int
    _lock: threading.Lock
    finished: threading.Event

    def __init__(self, count: int) -> None:
        self._left = count
        self._lock = threading.Lock()
        self.finished = threading.Event()

    def __call__(self, _future: object) -> None:
        with self._lock:
            self._left -= 1
            if self._left == 0:
                self.finished.set()


def _finalized_objects() -> list[tuple[Any, Any]]:
    """Pair live objects with their finalizers, without invoking any finalizer.

    Snapshot keys then look up each entry, as util._run_finalizers does: GC or other threads
    can remove entries meanwhile.
    """
    # Typeshed does not declare `_finalizer_registry`.
    registry = vars(multiprocessing.util)["_finalizer_registry"]
    found = list[tuple[Any, Any]]()
    for key in list(registry):
        finalizer = registry.get(key)
        weak = getattr(finalizer, "_weakref", None)
        referent = weak() if weak is not None else None
        if referent is not None:
            found.append((finalizer, referent))
    return found


def _is_pool_finalizer(finalizer: Any, pool_class: type) -> bool:
    """Recognize _terminate_pool bound to Pool or a subclass, including inherited methods."""
    callback = getattr(finalizer, "_callback", None)
    if not isinstance(callback, _stdlib_types.MethodType):
        return False
    owner = callback.__self__
    return (
        isinstance(owner, type)
        and issubclass(owner, pool_class)
        and getattr(owner, "_terminate_pool", None) == callback
    )


def _live_pools() -> list[Any]:
    """Find live Pools and subclasses by their finalizers, which must never be run."""
    return [
        pool
        for finalizer, pool in _finalized_objects()
        if _is_pool_finalizer(finalizer, multiprocessing.pool.Pool)
    ]


def _drain_pools(pools: Sequence[Any], joined_pools: dict[int, Any]) -> bool:
    """Drain open pools without closing them, and join closed pools once per job-end wait."""
    waited = False
    for pool in pools:
        if pool._state == multiprocessing.pool.RUN:
            waited = _finish_pool_tasks(pool) or waited
        if pool._state == multiprocessing.pool.CLOSE and id(pool) not in joined_pools:
            pool.join()
            # A closed pool keeps its finalizer registered even after join().
            joined_pools[id(pool)] = pool
            waited = True
    return waited


def _finish_pool_tasks(pool: Any) -> bool:
    """Drain unfinished cache entries while the pool and its result handler keep running."""
    waited = False
    while _pool_running(pool):
        entries: list[Any] = [
            entry
            for entry in _snapshot(pool._cache.values)
            if not (isinstance(entry, multiprocessing.pool.ApplyResult) and entry.ready())
        ]
        if not entries:
            break
        waited = True
        for entry in entries:
            _wait_for_pool_entry(pool, entry)
    return waited


def _pool_running(pool: Any) -> bool:
    """Whether ``pool`` is open and its result handler still delivers its results."""
    return pool._state == multiprocessing.pool.RUN and pool._result_handler.is_alive()


def _wait_for_pool_entry(pool: Any, entry: Any) -> None:
    """Wait for ApplyResult readiness or IMapIterator cache removal, rechecking pool state."""
    if isinstance(entry, multiprocessing.pool.ApplyResult):
        while not entry.ready() and _pool_running(pool):
            entry.wait(timeout=_POOL_POLL_S)
    elif isinstance(entry, multiprocessing.pool.IMapIterator):
        _wait_for_imap(pool, entry)
    else:
        threading.Event().wait(0.01)


def _wait_for_imap(pool: Any, imap: Any) -> None:
    """Wait until an imap's job leaves the pool's cache, which its last result does."""
    with imap._cond:
        while imap._job in pool._cache and _pool_running(pool):
            imap._cond.wait(timeout=_POOL_POLL_S)


def _owned_children() -> set[int]:
    """Collect child identities from live executor managers, open pools and live BaseManagers.

    Read an executor's workers under the lock it holds while it starts one and adds it to
    ``processes``, and an open pool's once its worker handler has added each worker it started,
    so a replacement started before the caller read ``active_children()`` is found here. A
    manager finalizer holds its server process as its first argument.
    """
    owned = set[int]()
    for module, lock_name in _EXECUTOR_MODULES:
        for manager in _snapshot(module._threads_wakeups.keys):
            if manager.is_alive():
                with getattr(manager, lock_name):
                    owned.update(id(child) for child in _snapshot(manager.processes.values))
    finalized = _finalized_objects()
    for finalizer, pool in finalized:
        if (
            _is_pool_finalizer(finalizer, multiprocessing.pool.Pool)
            and pool._state == multiprocessing.pool.RUN
        ):
            _wait_for_pool_workers(pool)
            owned.update(id(child) for child in tuple(pool._pool))
    for finalizer, manager in finalized:
        args = getattr(finalizer, "_args", ())
        if isinstance(manager, multiprocessing.managers.BaseManager) and args:
            owned.add(id(args[0]))
    return owned


def _wait_for_pool_workers(pool: Any) -> None:
    """Wait while an open pool's worker handler may hold a worker it started but has not yet
    added to ``_pool``: ``_repopulate_pool_static`` starts each replacement, then appends it."""
    pause = threading.Event()
    while (
        len(pool._pool) < pool._processes
        and _pool_running(pool)
        and pool._worker_handler.is_alive()
    ):
        pause.wait(_SYNC_POLL_S)


def _sweep_children(swept_children: dict[int, BaseProcess]) -> bool:
    """Terminate unowned daemon children, then join all unowned children, once per job-end wait.

    Read the children before their owners (``_owned_children``), so a worker that an executor
    or a pool starts in between is found owned. Skip each child swept before in this wait: a
    child another reaper collected stays in ``active_children()``. Skip every ``LokyProcess`` by
    class, loky's and, where it is already loaded, that of joblib's vendored copy: both copies
    register the ``loky`` start method, and joblib's workers carry the class of whichever
    registration stands. Read nothing else of that copy, and never import joblib.
    """
    joblib_process = getattr(
        sys.modules.get("joblib.externals.loky.backend.process"), "LokyProcess", None
    )
    loky_processes: tuple[type, ...] = (
        (loky.backend.process.LokyProcess, joblib_process)
        if isinstance(joblib_process, type)
        else (loky.backend.process.LokyProcess,)
    )
    candidates = [
        child
        for child in multiprocessing.active_children()
        if id(child) not in swept_children and not isinstance(child, loky_processes)
    ]
    if not candidates:
        return False
    owned = _owned_children()
    children = [child for child in candidates if id(child) not in owned]
    for child in children:
        if child.daemon:
            child.terminate()
    for child in children:
        if _join_unowned(child):
            swept_children[id(child)] = child
    return bool(children)


def _join_unowned(child: BaseProcess) -> bool:
    """Join ``child`` once it exits and report True, or report False once an owner holds it.

    Poll its exit code as well as its sentinel, so a grandchild keeping the sentinel pipe open
    does not hold the wait unless another reaper collected the child (or SIGCHLD was ignored).
    In that ECHILD case ``Popen.poll()`` returns None, so only the sentinel ends the wait, and
    a grandchild holding it open holds the wait.
    """
    while child.exitcode is None and not multiprocessing.connection.wait(
        [child.sentinel], timeout=_POOL_POLL_S
    ):
        if id(child) in _owned_children():
            return False
    if id(child) in _owned_children():
        return False
    child.join()
    return True


def _load_dep_from_path(ref: types.ArtifactRef, path: pathlib.Path) -> Any:
    """Load an artifact after the caller has resolved its workspace/cache path."""
    loader = cast("Any", ref.format)
    if ref.tag is types.ArtifactTag.DIRECTORY and ref.directory is None:
        values = dict[str, Any]()
        for file_path in sorted(p for p in path.rglob("*") if p.is_file()):
            rel_key = file_path.relative_to(path).as_posix()
            values[rel_key] = loader.load(file_path)
        return values
    return loader.load(path)


def _resolve_output_values(
    result: Any, outs: list[types.ArtifactRef], stage_name: str
) -> dict[types.ArtifactRef, Any]:
    if not outs:
        if result is not None:
            logger.warning(
                "Stage '%s' returned value but has no Out annotation - discarding", stage_name
            )
        return {}

    if result is None:
        raise RuntimeError(f"Stage '{stage_name}' has output annotations but returned None")

    if len(outs) == 1 and outs[0].identity.key is None:
        return {outs[0]: result}

    if not isinstance(result, collections_abc.Mapping):
        raise RuntimeError(
            f"Stage '{stage_name}' returned {type(result).__name__} but expected a mapping"
        )
    # Cast needed: isinstance narrows Any to Mapping[Unknown, Unknown]; output keys are strings
    result_map = cast("collections_abc.Mapping[str, Any]", result)

    value_map = dict[types.ArtifactRef, Any]()
    missing = list[str]()
    for out in outs:
        key = out.identity.key
        if key is None:
            raise RuntimeError(f"Stage '{stage_name}' has multiple outputs but missing output key")
        if key not in result_map:
            missing.append(key)
            continue
        value_map[out] = result_map[key]

    if missing:
        raise KeyError(
            f"Missing return output keys: {sorted(missing)}. Return value keys: {sorted(result_map.keys())}"
        )

    extra = set(result_map.keys()) - {
        out.identity.key for out in outs if out.identity.key is not None
    }
    if extra:
        logger.warning("Extra keys in return value not declared as outputs: %s", sorted(extra))

    return value_map


def _paths_overlap(first: pathlib.Path, second: pathlib.Path) -> bool:
    """Return whether either path contains the other."""
    return first.is_relative_to(second) or second.is_relative_to(first)


def _reject_path_inside_project(
    ref: types.ArtifactRef,
    value: object,
    project_root: pathlib.Path,
    dependency_paths: collections_abc.Collection[pathlib.Path] = (),
) -> None:
    """A PathOnly output is moved to the output path; never move a file pivot does not own."""
    if not isinstance(value, pathlib.Path):
        raise TypeError(
            f"Stage '{ref.identity.producer}' returned {type(value).__name__}; "
            + "a PathOnly output must return pathlib.Path"
        )
    source = value if value.is_absolute() else project_root / value
    lexical_root = project_root.absolute()
    lexical_source = source.absolute()
    resolved_root = project_root.resolve()
    resolved_source = source.resolve()
    if lexical_source.is_relative_to(lexical_root) or resolved_source.is_relative_to(resolved_root):
        raise exceptions.StageDefinitionError(
            f"Stage '{ref.identity.producer}' returned {value}, which is inside the project "
            + f"({project_root}). Pivot moves a returned path to the stage's output path, so it "
            + "must be a file or directory the stage created outside the project, e.g. under "
            + "tempfile.mkdtemp()."
        )
    for dependency_path in dependency_paths:
        lexical_dependency = dependency_path.absolute()
        resolved_dependency = dependency_path.resolve()
        if any(
            _paths_overlap(source_path, dependency_variant)
            for source_path in (lexical_source, resolved_source)
            for dependency_variant in (lexical_dependency, resolved_dependency)
        ):
            raise exceptions.StageDefinitionError(
                f"Stage '{ref.identity.producer}' returned {value}, which overlaps dependency "
                + f"{dependency_path}. Pivot cannot move a path the stage received as input."
            )


def _check_output_value(
    ref: types.ArtifactRef,
    value: Any,
    project_root: pathlib.Path,
    dependency_paths: collections_abc.Collection[pathlib.Path],
) -> Any:
    """Refuse an output value that cannot be written, before anything of the stage is written.

    Returns what ``_write_staged`` writes: the value, or for a directory output its
    checked ``(path inside the directory, value)`` pairs.
    """
    if ref.tag is types.ArtifactTag.DIRECTORY:
        label = "the return value" if ref.identity.key is None else f"output {ref.identity.key!r}"
        members = stage_def.directory_out_members(value, ref.identity.producer, label)
        if isinstance(ref.format, loaders.PathOnly):
            for _, item_value in members:
                _reject_path_inside_project(ref, item_value, project_root, dependency_paths)
        return members
    if isinstance(ref.format, loaders.PathOnly):
        _reject_path_inside_project(ref, value, project_root, dependency_paths)
    return value


class WrittenOutputs(TypedDict):
    """A stage's written outputs, and in each the ``*.pvt`` files it wrote, with their content."""

    paths: dict[types.ArtifactRef, pathlib.Path]
    pvt_members: dict[types.ArtifactRef, ownership.StageMembers]


def _output_entries(
    ref: types.ArtifactRef, value: Any, output_path: pathlib.Path
) -> list[tuple[pathlib.Path, Any]]:
    """Each path writing an output's checked value fills, with what it writes there: a directory
    output's keys, else the output path itself."""
    if ref.tag is types.ArtifactTag.DIRECTORY:
        return [
            (output_path / relpath, item_value)
            for relpath, item_value in cast("list[tuple[str, Any]]", value)
        ]
    return [(output_path, value)]


def _brought_pvt_files(
    ref: types.ArtifactRef, path: pathlib.Path, value: Any
) -> list[pathlib.Path]:
    """The ``*.pvt`` files writing ``value`` at ``path`` puts there: each one inside a directory
    a ``PathOnly`` value moves there, whatever that directory's own name, else ``path`` itself
    when it is a ``*.pvt`` name."""
    if (
        isinstance(ref.format, loaders.PathOnly)
        and isinstance(value, pathlib.Path)
        and not value.is_symlink()
        and value.is_dir()
    ):
        return [
            path / pathlib.Path(dirpath, name).relative_to(value)
            for dirpath, _dirnames, filenames in os.walk(value)
            for name in filenames
            if name.endswith(".pvt")
        ]
    return [path] if path.name.endswith(".pvt") else []


def _write_outputs_with_store(
    output_values: dict[types.ArtifactRef, Any],
    store: store_mod.WorkspaceStore,
    project_root: pathlib.Path,
    dependency_paths: collections_abc.Collection[pathlib.Path] = (),
    claims: ownership.StageClaims | None = None,
    state_dir: pathlib.Path | None = None,
) -> WrittenOutputs:
    """Write a stage's outputs so that a failure changes none of them.

    A refused value (a directory output's key, a PathOnly path inside the project) fails the
    stage before anything is written. Every output is then written beside its path and checked
    there (``_staging_path``, ``_write_staged``), and the ``*.pvt`` files they hold are recorded
    as the stage's (``_record_staged_members``). Only then does each staged output replace the
    previous one (``_place_output``), so a writer that raises or writes nothing leaves every
    output as the last run left it. ``claims`` (the stage's) decide which ``*.pvt`` files
    already in an output are the stage's, and record each one this run writes before it lands
    there. ``state_dir`` holds the restore locks under which each old output is removed.
    """
    checked = {
        ref: _check_output_value(ref, value, project_root, dependency_paths)
        for ref, value in output_values.items()
    }
    output_paths = dict[types.ArtifactRef, pathlib.Path]()
    # A `*.pvt` this run writes at a path is the stage's there if it does not parse as a
    # sidecar; any other is the stage's only if its lock or nocommit: record lists it
    returned = dict[types.ArtifactRef, ownership.StageMembers]()
    for ref, value in checked.items():
        output_paths[ref] = store.resolve_display_path(ref)
        output_path = ownership.normalized(output_paths[ref])
        brought = [
            pvt
            for path, item_value in _output_entries(ref, value, output_path)
            for pvt in _brought_pvt_files(ref, path, item_value)
        ]
        if brought:
            returned[ref] = {pvt: frozenset[str]() for pvt in brought}
    # Check all outputs first, so an ownership refusal changes none of the stage's previous
    # outputs (they are replaced one after another once all are staged) and staging creates no
    # directory on the way to an output that the check refuses. prepare_output checks the output
    # it clears, so one output whose directory exists needs no check here: staging adds only its
    # own entry beside it, removed again when prepare_output refuses.
    if len(checked) > 1 or any(not path.parent.is_dir() for path in output_paths.values()):
        store.refuse_output_replacements(checked, claims, returned)
    staged = dict[types.ArtifactRef, pathlib.Path]()
    paths = dict[types.ArtifactRef, pathlib.Path]()
    written = dict[types.ArtifactRef, ownership.StageMembers]()
    try:
        for ref, value in checked.items():
            staged[ref] = _staging_path(ref, output_paths[ref])
            _write_staged(ref, value, staged[ref], output_paths[ref])
        recorder = claims["recorder"] if claims is not None else None
        if recorder is not None:
            written = _record_staged_members(staged, returned, output_paths, recorder)
        for ref in checked:
            paths[ref] = _place_output(
                ref, staged[ref], store, claims, returned.get(ref), state_dir
            )
            del staged[ref]
    finally:
        # What a failed write staged goes: a path the stage returned back where the stage left
        # it, the rest removed. One Pivot cannot move back or remove is kept under a name no later
        # run reads as an output, and a warning names it; the stage fails with its own error
        for ref, staged_path in staged.items():
            try:
                _give_back_returned_paths(ref, checked[ref], staged_path)
                cache.remove_output(staged_path)
            except OSError as error:
                _keep_staged(ref, staged_path, output_paths[ref], error)
    return WrittenOutputs(paths=paths, pvt_members=written)


def _keep_staged(
    ref: types.ArtifactRef, staged_path: pathlib.Path, output_path: pathlib.Path, reason: OSError
) -> None:
    """Rename ``staged_path``, which a failed write could not give back or remove, beside
    ``output_path`` under ``cache.kept_path``, so it is not left under the staging name, which a
    later writer of the output steps around and an output reader may read by its extension. A
    warning names where it is now; it stays there until the user moves or deletes it. When the
    rename fails too (the kept name is longer than the filesystem allows, say), it stays under
    the staging name and the warning names both paths."""
    producer = ref.identity.producer
    kept = cache.kept_path(output_path)
    try:
        staged_path.rename(kept)
    except OSError as e:
        logger.warning(
            "Could not clean up %s, written for stage '%s' before it failed (%s), nor keep it "
            + "at %s: %s",
            staged_path,
            producer,
            reason,
            kept,
            e,
        )
        return
    # The reason's own path, when it has one, lies under the staging name, which is gone now
    logger.warning(
        "Could not clean up what stage '%s' wrote for %s before it failed (%s); it is at %s",
        producer,
        output_path,
        reason.strerror or reason,
        kept,
    )


def _give_back_returned_paths(
    ref: types.ArtifactRef, value: Any, staged_path: pathlib.Path
) -> None:
    """Move each path a ``PathOnly`` output's writer moved into ``staged_path`` back where the
    stage returned it from, so a failed write never deletes what the stage made.

    A move across filesystems copies and then deletes the source, which can stop part way (a
    directory the stage cannot remove, an interrupt). The source is then no copy of what the
    stage made, so raising keeps the whole one here, for the caller to name.
    """
    if not isinstance(ref.format, loaders.PathOnly):
        return
    for path, returned in _output_entries(ref, value, staged_path):
        if not (path.exists() or path.is_symlink()):
            continue
        if returned.exists() or returned.is_symlink():
            raise FileExistsError(
                errno.EEXIST, f"{returned}, where the stage made it, is still there"
            )
        shutil.move(path, returned)


def _staging_path(ref: types.ArtifactRef, output_path: pathlib.Path) -> pathlib.Path:
    """Where the stage's new value of ``ref`` is written before it replaces the output at
    ``output_path``.

    An unused name beside the output, never inside it: what a killed run leaves there is no file
    of the output, so it never blocks the next write or restore of it. The name ends with the
    output's own name, so a writer that takes the format from the extension (a matplotlib figure)
    writes that format there, and it is in the output's directory, on the output's filesystem,
    so the rename into place is atomic. A directory output's staging directory is created here,
    empty.
    """
    candidate = output_path.with_name(f".pivot-staged.{output_path.name}")
    count = 0
    while candidate.exists() or candidate.is_symlink():
        count += 1
        candidate = output_path.with_name(f".pivot-staged-{count}.{output_path.name}")
    with stage_io.PIVOT_IO:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if ref.tag is types.ArtifactTag.DIRECTORY:
            candidate.mkdir()
    return candidate


def _write_staged(
    ref: types.ArtifactRef, value: Any, staged_path: pathlib.Path, output_path: pathlib.Path
) -> None:
    """Write ``ref``'s checked value at ``staged_path`` with its writer, and fail, naming its
    place under ``output_path``, at the first path the writer created nothing at: the output, or
    a directory output's member."""
    writer = cast("loaders.Writer[Any]", ref.format)

    output_label = (
        f"its {type(writer).__name__} output"
        if ref.identity.key is None
        else f"output {ref.identity.key!r}"
    )

    def save_output(output_value: Any, destination: pathlib.Path) -> None:
        with (
            warnings.catch_warnings(record=True) as caught,
            stage_io.writing_output(destination),
        ):
            warnings.simplefilter("always", loaders.LossyOutputWarning)
            try:
                writer.save(output_value, destination)
            except TypeError as e:
                if isinstance(writer, loaders.YAML):
                    raise TypeError(
                        f"Stage '{ref.identity.producer}' cannot write {output_label}: {e}"
                    ) from e
                raise
        for caught_warning in caught:
            if issubclass(caught_warning.category, loaders.LossyOutputWarning):
                logger.warning(
                    "Stage '%s' wrote %s %s: %s",
                    ref.identity.producer,
                    output_label,
                    types.LOSSY_OUTPUT_PHRASE,
                    caught_warning.message,
                )
            else:
                warnings.warn_explicit(
                    caught_warning.message,
                    caught_warning.category,
                    caught_warning.filename,
                    caught_warning.lineno,
                    source=caught_warning.source,
                )

    # A directory output's staging directory was just created empty and no key lies inside
    # another key's path, so every directory on the way to a file is one created here, never a
    # returned path
    for path, item_value in _output_entries(ref, value, staged_path):
        path.parent.mkdir(parents=True, exist_ok=True)
        save_output(item_value, path)
        if not path.exists():
            missing = output_path / path.relative_to(staged_path)
            raise exceptions.OutputMissingError(f"Stage did not produce output: {missing}")


def _record_staged_members(
    staged: Mapping[types.ArtifactRef, pathlib.Path],
    returned: Mapping[types.ArtifactRef, ownership.StageMembers],
    output_paths: Mapping[types.ArtifactRef, pathlib.Path],
    recorder: ownership.MemberRecorder,
) -> dict[types.ArtifactRef, ownership.StageMembers]:
    """Record the ``*.pvt`` files the staged outputs bring (``returned``) as the stage's, with
    the content each staged copy holds, before any of them is at its path in an output; return
    them by output. A crash leaves at worst a record without a file in the output, and a staged
    copy beside it that no check of the output walks."""
    contents = dict[pathlib.Path, str]()
    written = dict[types.ArtifactRef, ownership.StageMembers]()
    for ref, members in returned.items():
        output_path = ownership.normalized(output_paths[ref])
        held = {
            pvt: cache.hash_file(source)[0]
            for pvt in members
            if (source := staged[ref] / pvt.relative_to(output_path)).is_file()
        }
        if held:
            contents.update(held)
            written[ref] = {pvt: frozenset([content]) for pvt, content in held.items()}
    if contents:
        recorder(contents)
    return written


def _place_output(
    ref: types.ArtifactRef,
    staged_path: pathlib.Path,
    store: store_mod.WorkspaceStore,
    claims: ownership.StageClaims | None,
    returned: ownership.StageMembers | None,
    state_dir: pathlib.Path | None,
) -> pathlib.Path:
    """Replace ``ref``'s previous output with the one staged at ``staged_path``; return the
    output's path."""
    with stage_io.PIVOT_IO:
        output_path = store.prepare_output(ref, claims, returned, state_dir=state_dir)
    store.refuse_output_replacement_at_write(ref, claims, returned)
    with stage_io.PIVOT_IO:
        staged_path.replace(output_path)
    return output_path


def _reconstruct_list_kwargs(
    kwargs: dict[str, Any],
    collection_params: dict[str, str],
) -> dict[str, Any]:
    lists = dict[str, list[tuple[int, Any]]]()
    result = dict[str, Any]()
    for name, value in kwargs.items():
        bracket = name.rfind("[")
        if bracket != -1 and name.endswith("]"):
            base_name = name[:bracket]
            index = int(name[bracket + 1 : -1])
            if base_name not in lists:
                lists[base_name] = list[tuple[int, Any]]()
            lists[base_name].append((index, value))
        else:
            result[name] = value
    for base_name, indexed in lists.items():
        indexed.sort(key=lambda x: x[0])
        values = [v for _, v in indexed]
        result[base_name] = tuple(values) if collection_params.get(base_name) == "tuple" else values
    for param_name, ctype in collection_params.items():
        if param_name not in result:
            result[param_name] = () if ctype == "tuple" else []
    return result


def _prepare_incremental_inputs(
    stage_name: str,
    outs: list[types.ArtifactRef],
    incremental_inputs: dict[str, types.ArtifactIdentity],
    prior_outputs: Mapping[types.ArtifactIdentity, HashInfo] | None,
    store: store_mod.WorkspaceStore,
    stage_state_dir: pathlib.Path,
    project_state_dir: pathlib.Path,
    claims: ownership.StageClaims | None = None,
) -> dict[str, Any]:
    """Restore previous incremental outputs and load them for the stage call.

    ``prior_outputs`` are the output hashes the stage's last run recorded, or None when it has
    none.
    """
    if not incremental_inputs:
        return {}

    outs_by_identity = {out.identity: out for out in outs}
    values = dict[str, Any]()
    for param_name, identity in incremental_inputs.items():
        ref = outs_by_identity[identity]
        loader = cast("loaders.Loader[Any, Any]", ref.format)
        if prior_outputs is None:
            values[param_name] = loader.empty()
            continue

        output_hash = prior_outputs.get(identity)
        stage_lock = lock.StageLock(stage_name, lock.get_stages_dir(stage_state_dir))
        if output_hash is None:
            raise exceptions.CacheRestoreError(
                f"Cache missing for incremental output '{types.identity_key(identity)}'. "
                + f"Run 'pivot pull' to restore it, or remove '{stage_lock.path}' and rerun "
                + "to reset this incremental output."
            )
        output_path = store.resolve_display_path(ref)
        # The restore checks the output, then replaces it with a copy (a directory renamed aside
        # and checked there, a file checked in place just before the rename): nothing goes first
        if not store.restore_from_cache(
            ref,
            output_hash,
            state_dir=project_state_dir,
            checkout_modes=[config.CheckoutMode.COPY],
            claims=claims,
        ):
            raise exceptions.CacheRestoreError(
                f"Cache missing for incremental output '{types.identity_key(identity)}'. "
                + f"Run 'pivot pull' to restore it, or remove '{stage_lock.path}' and rerun "
                + "to reset this incremental output."
            )
        values[param_name] = _load_dep_from_path(ref, output_path)
    return values


def _run_stage_function_with_store(
    func: Callable[..., Any],
    stage_name: str,
    output_queue: Queue[OutputMessage],
    ring_buffer: _OutputRingBuffer,
    params: stage_def.StageParams | None,
    deps: dict[str, types.ArtifactRef],
    outs: list[types.ArtifactRef],
    store: store_mod.WorkspaceStore,
    params_arg_name: str | None,
    collection_params: dict[str, str],
    incremental_inputs: dict[str, types.ArtifactIdentity],
    prior_outputs: Mapping[types.ArtifactIdentity, HashInfo] | None,
    state_dir: pathlib.Path,
    project_state_dir: pathlib.Path,
    project_root: pathlib.Path,
    claims: ownership.StageClaims | None = None,
) -> WrittenOutputs:
    with (
        _QueueWriter(stage_name, output_queue, is_stderr=False, ring_buffer=ring_buffer),
        _QueueWriter(stage_name, output_queue, is_stderr=True, ring_buffer=ring_buffer),
    ):
        kwargs = dict[str, Any]()

        if params is not None:
            if params_arg_name is None:
                raise RuntimeError(
                    f"Stage '{stage_name}' has params but params_arg_name is None - this indicates a bug in registration"
                )
            kwargs[params_arg_name] = params

        dependency_paths = list[pathlib.Path]()
        for name, ref in deps.items():
            dependency_path = store.checkout(ref)
            dependency_paths.append(dependency_path)
            kwargs[name] = _load_dep_from_path(ref, dependency_path)
        kwargs.update(
            _prepare_incremental_inputs(
                stage_name,
                outs,
                incremental_inputs,
                prior_outputs,
                store,
                state_dir,
                project_state_dir,
                claims,
            )
        )

        kwargs = _reconstruct_list_kwargs(kwargs, collection_params)

        _set_deterministic_seeds()

        try:
            result = _execute_with_joblib_protection(func, kwargs)
        finally:
            # A stage already stopped unwinds at once. Any other end waits for the stage's pools
            # while the stage still counts as running, so a stop interrupts the wait.
            if not _stop.stop_requested:
                _wait_for_stage_pools()
        _raise_if_stopped()

        output_values = _resolve_output_values(result, outs, stage_name)
        return _write_outputs_with_store(
            output_values, store, project_root, dependency_paths, claims, project_state_dir
        )


def _hash_output_paths(
    outputs_by_ref: dict[types.ArtifactRef, pathlib.Path],
    state_db: state.StateDB | None = None,
    *,
    cache_dir: pathlib.Path | None = None,
    pending: list[tuple[pathlib.Path, os.stat_result, str]] | None = None,
) -> dict[str, HashInfo]:
    output_hashes = dict[str, HashInfo]()
    for ref, path in outputs_by_ref.items():
        if not path.exists():
            raise exceptions.OutputMissingError(f"Stage did not produce output: {path}")
        if path.is_dir():
            output_hashes[types.identity_key(ref.identity)] = cache.hash_directory(
                path, state_db, cache_dir=cache_dir, warn_left_out_symlinks=True, pending=pending
            )["record"]
        else:
            output_hashes[types.identity_key(ref.identity)] = cache.hash_file_record(
                path, state_db, pending=pending
            )
    return output_hashes


def _prepare_outputs_with_store(
    outputs_by_ref: dict[types.ArtifactRef, pathlib.Path],
    store: store_mod.WorkspaceStore,
    project_state_dir: pathlib.Path,
    hashed_dirs: dict[str, listing.HashedDirectory],
    claims: ownership.StageClaims | None = None,
    written: dict[types.ArtifactRef, ownership.StageMembers] | None = None,
) -> dict[types.ArtifactRef, types.FileHash | listing.HashedDirectory]:
    """Hash and publish each output before the naming-lock unit, refusing first an output whose
    link would replace a user's ``*.pvt`` file.
    ``hashed_dirs`` receives each hashed directory output, by hash."""
    prepared = dict[types.ArtifactRef, types.FileHash | listing.HashedDirectory]()
    for ref, path in outputs_by_ref.items():
        if not path.exists():
            raise exceptions.OutputMissingError(f"Stage did not produce output: {path}")
        prepared[ref] = store.prepare_commit(
            ref,
            path,
            state_dir=project_state_dir,
            hashed_dirs=hashed_dirs,
            claims=claims,
            written=written.get(ref) if written is not None else None,
        )
    return prepared


def _commit_outputs_with_store(
    outputs_by_ref: dict[types.ArtifactRef, pathlib.Path],
    store: store_mod.WorkspaceStore,
    project_state_dir: pathlib.Path,
    prepared: dict[types.ArtifactRef, types.FileHash | listing.HashedDirectory],
    claims: ownership.StageClaims | None = None,
    written: dict[types.ArtifactRef, ownership.StageMembers] | None = None,
) -> dict[str, HashInfo]:
    """Inside the naming-lock unit: finish each prepared output."""
    output_hashes = dict[str, HashInfo]()
    for ref, path in outputs_by_ref.items():
        if not path.exists():
            raise exceptions.OutputMissingError(f"Stage did not produce output: {path}")
        output_hash = store.finish_commit(
            ref,
            path,
            prepared[ref],
            state_dir=project_state_dir,
            claims=claims,
            written=written.get(ref) if written is not None else None,
        )
        output_hashes[types.identity_key(ref.identity)] = output_hash
    return output_hashes


class _OutputRingBuffer:
    """Bounded ring buffer for captured output lines."""

    _lines: collections.deque[tuple[str, bool]]
    _dropped_count: int
    _lock: threading.Lock

    def __init__(self, max_lines: int = 1000) -> None:
        self._lines = collections.deque(maxlen=max_lines)
        self._dropped_count = 0
        self._lock = threading.Lock()

    def append(self, line: str, is_stderr: bool) -> None:
        with self._lock:
            if len(self._lines) == self._lines.maxlen:
                self._dropped_count += 1
            self._lines.append((line, is_stderr))

    def snapshot(self) -> list[tuple[str, bool]]:
        with self._lock:
            lines = list(self._lines)
            if self._dropped_count > 0:
                lines.insert(0, (f"[{self._dropped_count} earlier lines truncated]", False))
            return lines


class _QueueWriter:
    """Context manager for capturing stdout/stderr to a queue.

    Handles stream redirection, output capture, and automatic flushing.
    Implements minimal file-like interface needed by print() and common libraries.
    Thread-safe: multiple threads can write concurrently (needed when nested
    joblib uses threading backend).
    """

    _stage_name: str
    _queue: Queue[OutputMessage]
    _is_stderr: bool
    _ring_buffer: _OutputRingBuffer
    _buffer: str
    _redirect: contextlib.AbstractContextManager[object]
    _lock: threading.Lock
    _read_fd: int | None
    _write_fd: int | None
    _reader_thread: threading.Thread | None

    def __init__(
        self,
        stage_name: str,
        output_queue: Queue[OutputMessage],
        *,
        is_stderr: bool,
        ring_buffer: _OutputRingBuffer,
    ) -> None:
        self._stage_name = stage_name
        self._queue = output_queue
        self._is_stderr = is_stderr
        self._ring_buffer = ring_buffer
        self._buffer = ""
        self._lock = threading.Lock()
        self._read_fd = None
        self._write_fd = None
        self._reader_thread = None
        # Create redirect context manager (not yet entered)
        # _QueueWriter implements write/flush but not full IO[str] interface
        io_target = cast("IO[str]", cast("object", self))
        if is_stderr:
            self._redirect = contextlib.redirect_stderr(io_target)
        else:
            self._redirect = contextlib.redirect_stdout(io_target)

    def _pipe_reader(self) -> None:
        assert self._read_fd is not None  # Guaranteed by _ensure_pipe() before thread starts
        # One incremental decoder per pipe: a multi-byte character split across two reads
        # is held until its remaining bytes arrive instead of becoming U+FFFD.
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        try:
            while True:
                data = os.read(self._read_fd, 8192)
                if not data:
                    break
                self.write(decoder.decode(data))
        except OSError:
            pass
        # Flush a truncated trailing character so it is reported rather than dropped.
        self.write(decoder.decode(b"", final=True))

    def _ensure_pipe(self) -> None:
        if self._read_fd is not None:
            return
        self._read_fd, self._write_fd = os.pipe()
        self._reader_thread = threading.Thread(
            target=self._pipe_reader, daemon=True, name=f"pipe-reader-{self._stage_name}"
        )
        _start_pivot_thread(self._reader_thread)

    def __enter__(self) -> _QueueWriter:
        self._redirect.__enter__()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self._redirect.__exit__(exc_type, exc_val, exc_tb)
        if self._write_fd is not None:
            with contextlib.suppress(OSError):
                os.close(self._write_fd)
        if self._reader_thread is not None:
            self._reader_thread.join(timeout=5.0)
        if self._read_fd is not None:
            with contextlib.suppress(OSError):
                os.close(self._read_fd)
        self.flush()

    def _send_line(self, line: str) -> None:
        """Save line locally and send to queue for real-time display."""
        self._ring_buffer.append(line, self._is_stderr)
        # Queue failure only affects real-time display; output is already saved locally
        with contextlib.suppress(queue.Full, ValueError, OSError):
            self._queue.put(
                LogMessage(
                    kind=OutputMessageKind.LOG,
                    stage=self._stage_name,
                    line=line,
                    is_stderr=self._is_stderr,
                ),
                block=False,
            )

    def write(self, s: str) -> int:
        with self._lock:
            self._buffer += s
            while "\n" in self._buffer:
                line, self._buffer = self._buffer.split("\n", 1)
                if line:
                    self._send_line(line)
        return len(s)

    def flush(self) -> None:
        with self._lock:
            if self._buffer:
                self._send_line(self._buffer)
                self._buffer = ""

    def isatty(self) -> bool:
        return False

    def fileno(self) -> int:
        self._ensure_pipe()
        if self._write_fd is None:
            raise OSError("QueueWriter pipe not available")
        return self._write_fd


def hash_dependencies(
    deps: dict[str, types.ArtifactRef],
    store: store_mod.WorkspaceStore,
    state_db: state.StateDB | None = None,
    *,
    hashed_dirs: dict[str, listing.HashedDirectory] | None = None,
) -> tuple[dict[str, HashInfo], list[str], list[str], list[FileHashEntry]]:
    """Hash all dependencies and collect file-hash cache write-backs.

    Every dependency hash is ``store.hash_artifact``'s, so a directory input leaves out the
    files ``.pivotignore`` names wherever a stage's staleness is decided.

    A dependency that does not exist is missing. One that cannot be read is unreadable, named
    with why where that is known: a directory where a file is read (``key (a directory, not a
    file)``), a FIFO, a socket or a device, which is never opened, by the rule
    ``storage.regular_file.open_regular_file`` states (``exceptions.NotAFileError``: ``key (a
    FIFO, not a file)``), a symlink in a directory input that cannot be classified
    (``exceptions.UnreadableLinkError``), or any other ``OSError`` (a permission error: ``key``).

    With a read-only (or no) ``state_db``, the write-backs are the StateDB file-hash entries of
    every file read, a file of a directory dependency included, for the coordinator to save; a
    writable ``state_db`` saves them itself. ``hashed_dirs`` receives each directory
    dependency, by hash, so the lock writer has its listing.
    """
    _t = metrics.start()
    hashes = dict[str, HashInfo]()
    missing = list[str]()
    unreadable = list[str]()
    read = list[tuple[pathlib.Path, os.stat_result, str]]()
    pending = read if state_db is None or state_db.readonly else None
    for ref in deps.values():
        key = types.identity_key(ref.identity)
        try:
            hashes[key] = store.hash_artifact(
                ref, state_db, pending=pending, hashed_dirs=hashed_dirs
            )
        except FileNotFoundError:
            missing.append(key)
        except IsADirectoryError:
            # One file of a directory output names a directory the producer wrote there
            unreadable.append(f"{key} (a directory, not a file)")
        except exceptions.NotAFileError as exc:
            unreadable.append(f"{key} ({exc.kind}, not a file)")
        except exceptions.UnreadableLinkError as exc:
            unreadable.append(f"{key} ({exc})")
        except OSError:
            unreadable.append(key)
    metrics.end("worker.hash_dependencies", _t)
    return hashes, missing, unreadable, cache.deferred_file_hash_entries(read)


# -----------------------------------------------------------------------------
# Generation tracking for O(1) skip detection
# -----------------------------------------------------------------------------


def can_skip_via_generation(
    stage_name: str,
    fingerprint: dict[str, str],
    deps: dict[str, types.ArtifactRef],
    outs_paths: list[str],
    current_params: dict[str, Any],
    lock_data: LockData,
    state_db: state.StateDB,
    store: store_mod.WorkspaceStore,
) -> bool:
    """Check generation counters and cached dependency hashes without rehashing. A lock that
    records objects its run read by hash that are now unavailable (``reads.lock_unavailable``)
    is left to the lock comparison, which names them, as is a lock that records a single file
    with no executable bit (``skip.records_no_executable_bits``). Each file dependency's owner
    execute bit, from the stat this takes, must be the one the lock records."""
    if skip.rerun_mark_reason(fingerprint) is not None:
        return False
    if lock_data["code_manifest"] != fingerprint:
        return False
    if not skip.params_equal(lock_data["params"], current_params):
        return False

    normalized_outs = sorted(outs_paths)
    locked_out_paths = sorted(
        types.identity_key(identity) for identity in lock_data["output_hashes"]
    )
    if normalized_outs != locked_out_paths:
        return False
    if reads.lock_unavailable(lock_data, store_cache_dir(store)) is not None:
        return False
    if skip.records_no_executable_bits(lock_data):
        return False
    if not deps:
        return True

    recorded_gens = state_db.get_dep_generations(stage_name)
    if not recorded_gens:
        return False
    refs = list(deps.values())
    gen_keys = [_generation_key(ref) for ref in refs]
    current_gens = state_db.get_many_generations(gen_keys)
    stats = list[tuple[pathlib.Path, os.stat_result]]()
    for gen_key, ref in zip(gen_keys, refs, strict=True):
        expected_hash = lock_data["dep_hashes"].get(ref.identity)
        if expected_hash is None or "nfiles" in expected_hash:
            return False
        current_gen = current_gens.get(gen_key)
        if current_gen is None or current_gen != recorded_gens.get(gen_key):
            return False
        try:
            path = store.checkout(ref)
            file_stat = path.stat()
        except OSError:
            return False
        if bool(file_stat.st_mode & stat.S_IXUSR) != expected_hash["isexec"]:
            return False
        stats.append((path, file_stat))
    cached_hashes = state_db.get_many(stats)
    for (path, _), ref in zip(stats, refs, strict=True):
        if cached_hashes[path] != lock_data["dep_hashes"][ref.identity]["hash"]:
            return False
    return True


def _generation_key(ref: types.ArtifactRef) -> str:
    """The generation counter a dependency follows: its producer's output, for a directory file.

    A file of a directory output changes only when its directory's generation does; when the
    generation moved, the file's hash decides.
    """
    return types.identity_key(types.source_identity(ref))


def compute_dep_generation_map(
    deps: dict[str, types.ArtifactRef],
    state_db: state.StateDB,
) -> dict[str, int]:
    """Compute dependency identity -> generation map for recording."""
    gen_keys = [_generation_key(ref) for ref in deps.values()]
    current_gens = state_db.get_many_generations(gen_keys)

    gen_record = dict[str, int]()
    for gen_key in gen_keys:
        gen = current_gens.get(gen_key)
        if gen is not None:
            gen_record[gen_key] = gen
    return gen_record


def input_listing_paths(
    deps: dict[str, types.ArtifactRef],
    store: store_mod.WorkspaceStore,
    dep_hashes: Mapping[types.ArtifactIdentity, HashInfo],
) -> dict[types.ArtifactIdentity, str]:
    """Each pipeline input dependency's project-relative path, which names the listing file of
    one that is a directory. Empty when ``dep_hashes``, the lock's, records no directory: the
    lock writer reads a path only for a directory."""
    if not any(is_dir_hash(hash_info) for hash_info in dep_hashes.values()):
        return {}
    return {
        ref.identity: store.input_relpath(ref)
        for ref in deps.values()
        if ref.tag is types.ArtifactTag.INPUT
    }


def _commit_lock_and_build_deferred(
    stage_info: WorkerStageInfo,
    lock_data: LockData,
    input_hash: str,
    output_hashes: dict[str, HashInfo],
    production_lock: lock.StageLock,
    state_db: state.StateDB,
    *,
    store: store_mod.WorkspaceStore,
    hashed_dirs: Mapping[str, listing.HashedDirectory],
    reusable: bool = True,
    file_hash_entries: list[FileHashEntry] | None = None,
    increment_outputs: bool = True,
    remote_row: bool = False,
    recorded_by: str = listing.LOCK_OR_PVT_RECORDS,
) -> DeferredWrites:
    """Commit lock file and build deferred writes for StateDB.

    Only called in the commit (non --no-commit) path. Writes the production lock file with the
    listing of each directory it records (``hashed_dirs`` holds the ones this run hashed; the
    rest come from the cache) and returns DeferredWrites for the coordinator to apply.
    ``remote_row`` is as ``_build_deferred_writes`` takes it. ``recorded_by`` supplies the words
    for hash, count and size refusals of output listings (``lock.StageLock.write``):
    ``listing.RUN_CACHE_ROW_RECORDS`` when ``lock_data`` holds a run-cache row's records.
    """
    with stage_io.PIVOT_IO:
        production_lock.write(
            lock_data,
            hashed_dirs=hashed_dirs,
            input_paths=input_listing_paths(stage_info["deps"], store, lock_data["dep_hashes"]),
            cache_dir=store_cache_dir(store),
            outs=stage_info["outs"],
            recorded_by=recorded_by,
        )
    return _build_deferred_writes(
        stage_info,
        input_hash,
        output_hashes,
        state_db,
        reads=lock_data["reads"] if "reads" in lock_data else [],
        reusable=reusable,
        file_hash_entries=file_hash_entries,
        increment_outputs=increment_outputs,
        remote_row=remote_row,
    )


def _build_deferred_writes(
    stage_info: WorkerStageInfo,
    input_hash: str,
    output_hashes: dict[str, HashInfo],
    state_db: state.StateDB,
    *,
    reads: list[str],
    reusable: bool = True,
    file_hash_entries: list[FileHashEntry] | None = None,
    increment_outputs: bool = True,
    remote_row: bool = False,
) -> DeferredWrites:
    """Build deferred writes for coordinator to apply.

    A result that is not ``reusable`` (its run imported user modules its fingerprint does not
    cover, or modules changed after the coordinator loaded them) files no run-cache entry and
    deletes any entry at its input hash; its lock carries a key no fingerprint has and
    `skip.check_stage` never consults the run cache for it, so no tier skips it. A filed entry
    carries ``reads``, the objects the run read by hash, for the lock a restore from it writes.

    ``remote_row``: a run-cache restore restored the stage from a row filed as read from the
    remote (``run_history.is_remote_row``); the row filed from it keeps that mark
    (``run_history.as_remote_row``), so no prune of run history drops it. Any other entry is
    filed under this run's id.
    """
    # A lock written now supersedes the stage's whole nocommit: record: what a --no-commit run
    # left for `pivot commit`, and the `*.pvt` members it lists.
    result = DeferredWrites(clear_no_commit_record=True)

    if increment_outputs:
        result["increment_outputs"] = True

    # Dependency generations (read current values)
    gen_record = compute_dep_generation_map(stage_info["deps"], state_db)
    if gen_record:
        result["dep_generations"] = gen_record

    # Incremental outputs continue from the latest lock state and never use the run cache.
    # An unsafe fingerprint may match a run whose captured values differed; a non-reusable
    # result ran code its fingerprint does not describe. Never file either. A non-reusable run
    # also removes any entry an earlier run filed at its key, which the check never saw.
    if reusable and not stage_info["unsafe_fingerprint"]:
        outs = stage_info["outs"]
        cached_paths = (
            set[str]()
            if any(out.tag is types.ArtifactTag.INCREMENTAL for out in outs)
            else {
                types.identity_key(out.identity)
                for out in outs
                if out.tag is not types.ArtifactTag.METRIC
            }
        )
        output_entries = [
            run_history.output_hash_to_entry(path, oh)
            for path, oh in output_hashes.items()
            if path in cached_paths
        ]
        if output_entries:
            result["run_cache_input_hash"] = input_hash
            entry = run_history.RunCacheEntry(
                run_id=stage_info["run_id"], output_hashes=output_entries
            )
            result["run_cache_entry"] = run_history.as_remote_row(entry) if remote_row else entry
            if reads:
                result["run_cache_entry"]["reads"] = reads
    if not reusable:
        result["run_cache_delete_input_hashes"] = [input_hash]

    if file_hash_entries:
        result["file_hash_entries"] = file_hash_entries

    return result


# -----------------------------------------------------------------------------
# Run cache for skip detection (like DVC's run cache)
# -----------------------------------------------------------------------------


class RunCacheSkipResult(TypedDict):
    """Result from successful run cache skip."""

    output_hashes: dict[str, HashInfo]
    outputs_restored: bool
    file_hash_entries: list[FileHashEntry]
    reads: list[str]  # the objects the restored run read by hash, for the lock it writes


def _run_cache_row(
    state_db: state.StateDB | None,
    stage_name: str,
    input_hash: str,
) -> run_history.RunCacheEntry | None:
    """The run-cache row at ``input_hash`` that could restore this stage's outputs, or None (and
    None for no state database). Whether the stage may take a row at all,
    ``take_run_cache_row`` decides before it calls this.

    Read twice per lookup: before the naming unit (so a stage with no row, as in every stage of
    a cold run, takes no unit for it) and again inside it by ``take_run_cache_row`` (so a row a
    prune removed in between restores nothing).
    """
    if state_db is None:
        return None
    return state_db.lookup_run_cache(stage_name, input_hash)


def _row_output_hashes(
    entry: run_history.RunCacheEntry, stage_outs: list[types.ArtifactRef]
) -> dict[str, HashInfo] | None:
    """The hash of each output a run-cache row records, by output key, when it records exactly
    the stage's outputs (``stage_outs``); None otherwise, and for an output entry
    ``run_history.entry_to_output_hash`` does not read (an older pivot's directory that lists its
    files inline, which no pivot files at a key this one computes)."""
    output_hashes = dict[str, HashInfo]()
    for output in entry["output_hashes"]:
        output_hash = run_history.entry_to_output_hash(output)
        if output_hash is None:
            return None
        output_hashes[output["path"]] = output_hash
    expected_keys = {types.identity_key(ref.identity) for ref in stage_outs}
    if output_hashes.keys() != expected_keys:
        return None
    return output_hashes


def _try_skip_via_run_cache_with_store(
    entry: run_history.RunCacheEntry,
    stage_outs: list[types.ArtifactRef],
    store: store_mod.WorkspaceStore,
    state_db: state.StateDB | None,
    *,
    state_dir: pathlib.Path,
    claims: ownership.StageClaims | None = None,
    restore: bool = True,
) -> RunCacheSkipResult | None:
    """Restore all cached outputs from the run-cache row ``entry``: the local one
    (``_run_cache_row``) or one read from the remote (``_read_remote_row``). With ``restore``
    False, only check that every output can be restored, writing nothing to the workspace or
    cache (``restore_outputs_to_hashes``).

    No lock records the entry's outputs until one is written (never, under ``--no-commit``), so
    each restore records the ``*.pvt`` members it writes as the stage's (``claims``) first. An
    entry whose run read objects by hash that are now unavailable (``reads.unavailable``) is not
    used: the lock written from it would record objects the stage cannot read again.
    """
    entry_reads = entry["reads"] if "reads" in entry else []
    if entry_reads and reads.unavailable(entry_reads, store_cache_dir(store)) is not None:
        return None
    output_hashes = _row_output_hashes(entry, stage_outs)
    if output_hashes is None:
        return None
    restored_entries = list[FileHashEntry]()
    restoration = restore_outputs_to_hashes(
        store,
        stage_outs,
        _to_identity_hashes(output_hashes),
        state_db,
        state_dir=state_dir,
        restore=restore,
        report_changes=True,
        file_hash_entries=restored_entries,
        claims=claims,
        recorded_by=listing.RUN_CACHE_ROW_RECORDS,
    )
    if not restoration.available:
        return None
    return RunCacheSkipResult(
        output_hashes=output_hashes,
        outputs_restored=restoration.outputs_restored,
        file_hash_entries=restored_entries,
        reads=entry_reads,
    )


class RunCacheStage(NamedTuple):
    """A stage the run-cache tier decides (``take_run_cache_row``): how it is declared and run,
    its current inputs, and its lock."""

    name: str
    deps: dict[str, types.ArtifactRef]
    outs: list[types.ArtifactRef]
    incremental: bool  # it has an incremental output (``incremental_inputs``)
    unsafe_fingerprint: bool
    force: bool
    code_manifest: dict[str, str]  # its current fingerprint
    params: dict[str, Any]  # its current params
    dep_hashes: dict[str, HashInfo]  # each dependency's current hash, by key
    lock_data: LockData | None
    instance_of: str | None


class RowRestore(NamedTuple):
    """What a run-cache row restores a stage to (``take_run_cache_row``)."""

    source: types.RunCacheSource  # the local run cache's row, or the remote's
    entry: run_history.RunCacheEntry  # the row restored from, with the run id it is filed under
    output_hashes: dict[str, HashInfo]  # by output key
    reads: list[str]  # the objects the row's run read by hash
    lock_data: LockData  # the lock a restore writes (``restored_lock_data``)
    outputs_restored: bool  # whether the restore wrote workspace bytes
    file_hash_entries: list[FileHashEntry]  # of each file the restore read or wrote
    hit: run_cache.RowHit | None  # the remote's row as read, with its run key and objects; or None


def take_run_cache_row[T](  # noqa: PLR0913 - the stage, the stores, and how each side reads, restores and commits
    stage: RunCacheStage,
    store: store_mod.WorkspaceStore,
    state_db: state.StateDB | None,
    *,
    state_dir: pathlib.Path,
    project_root: pathlib.Path,
    read_remote: Callable[[str, pathlib.Path], run_cache.RowHit | run_cache.RowMiss | None] | None,
    restore: bool,
    unit: Callable[[], contextlib.AbstractContextManager[object]],
    commit: Callable[[RowRestore], T],
    claims: ownership.StageClaims | None = None,
) -> T | run_cache.RowMiss | None:
    """The run-cache decision for a stage no lock resolves: the one rule the worker's run-cache
    tier (``_execute_stage``) and the walk of `pivot status`, `--explain` and `--dry-run`
    (``status.walk_run_cache``) both follow.

    Whether it may take a row: not with ``force``, a metric output
    (``run_history.run_cache_restores``), an
    incremental output, an unsafe fingerprint, an untrusted current fingerprint or a lock with a
    rerun mark (``skip.rerun_mark_reason``). Which row: the local run cache's at the first 16
    characters of its run key (``_run_cache_row``, in ``state_db``, None for none); else, when no
    lock matches (``skip.check_stage``: a matching lock whose outputs merely cannot be restored
    reads no remote row), the remote's, read by ``read_remote`` at the 64-hex run key into the
    cache's object root, filed with the run id
    ``run_history.REMOTE_RUN_ID``. A missing callback or a callback that returns None takes no
    remote row. A local row is never passed over for the remote's. What it restores, inside
    ``unit`` (the worker's naming unit), where the local row is read again (a row a prune
    removed since restores nothing): the row's outputs and reads
    (``_try_skip_via_run_cache_with_store``, which with ``restore`` False only checks that the
    outputs can be restored, in ``state_dir``); for the remote's row with ``restore`` False,
    nothing is checked locally, since the read confirmed that the remote holds every object the
    row names; and the lock a restore writes (``restored_lock_data``). ``commit`` then runs on
    what the row restores, still inside ``unit``, so the unit lasts until the lock that names the
    restored objects is on disk (``storage/AGENTS.md``): the worker writes the lock and builds
    its deferred writes there; the walk takes what the row restores.

    Returns what ``commit`` returns; the remote's miss; or None when the stage takes no row.
    """
    cache_dir = store_cache_dir(store)
    lock_data = stage.lock_data
    if (
        stage.force
        or stage.incremental
        or stage.unsafe_fingerprint
        or not run_history.run_cache_restores(stage.outs)
        or skip.rerun_mark_reason(stage.code_manifest, current=True) is not None
        or (
            lock_data is not None and skip.rerun_mark_reason(lock_data["code_manifest"]) is not None
        )
    ):
        return None
    dep_hashes = _to_identity_hashes(stage.dep_hashes)
    run_key = run_history.stage_run_key(
        stage.code_manifest, stage.params, stage.deps.values(), dep_hashes, stage.outs
    )
    input_hash = run_history.local_run_cache_key(run_key)
    entry = _run_cache_row(state_db, stage.name, input_hash)
    source: types.RunCacheSource = "local"
    hit: run_cache.RowHit | None = None
    if entry is None:
        if read_remote is None or cache_dir is None:
            return None
        lock_matches = (
            lock_data is not None
            and not skip.check_stage(
                lock_data=lock_data,
                fingerprint=stage.code_manifest,
                params=stage.params,
                dep_hashes=dep_hashes,
                out_paths=[out.identity for out in stage.outs],
                unavailable_reads=reads.lock_unavailable(lock_data, cache_dir),
            )["changed"]
        )
        if lock_matches:
            return None
        read = read_remote(run_key, cache_dir)
        if read is None or isinstance(read, run_cache.RowMiss):
            return read
        hit = read
        entry = run_history.as_remote_row(hit.entry)
        source = "remote"
    with unit():
        if source == "local":
            entry = _run_cache_row(state_db, stage.name, input_hash)
            if entry is None:
                return None
        if source == "remote" and not restore:
            output_hashes = _row_output_hashes(entry, stage.outs)
            assert output_hashes is not None, "the remote read checked the row's outputs"
            skipped = RunCacheSkipResult(
                output_hashes=output_hashes,
                outputs_restored=False,
                file_hash_entries=[],
                reads=entry["reads"] if "reads" in entry else [],
            )
        else:
            restored = _try_skip_via_run_cache_with_store(
                entry,
                stage.outs,
                store,
                state_db,
                state_dir=state_dir,
                claims=claims,
                restore=restore,
            )
            if restored is None:
                return None
            skipped = restored
        return commit(
            RowRestore(
                source=source,
                entry=entry,
                output_hashes=skipped["output_hashes"],
                reads=skipped["reads"],
                lock_data=restored_lock_data(
                    stage.code_manifest,
                    stage.params,
                    stage.dep_hashes,
                    skipped["output_hashes"],
                    skipped["reads"],
                    stage.outs,
                    store,
                    project_root,
                    instance_of=stage.instance_of,
                ),
                outputs_restored=skipped["outputs_restored"],
                file_hash_entries=skipped["file_hash_entries"],
                hit=hit,
            )
        )


def _read_remote_row(
    stage_name: str,
    remote: run_cache.RemoteRef,
    stage_outs: list[types.ArtifactRef],
    found: _RemoteRowRead,
    output_queue: Queue[OutputMessage],
    unreachable_event: threading.Event | None,
    run_key: str,
    objects_root: pathlib.Path,
) -> run_cache.RowHit | run_cache.RowMiss | None:
    """The worker's read of the stage's row at ``run_key`` on ``remote``
    (``take_run_cache_row``'s ``read_remote``): ``run_cache.fetch_row``, which brings every
    object a row that can restore the stage names into the cache at ``objects_root``. ``found``
    records the objects downloaded for a hit; for a miss, the miss, unless the remote holds no
    row at the key, and whether the remote could not be reached.

    Once a row read finds the remote unreachable, set the shared flag before sending
    ``RemoteUnreachable`` on ``output_queue``. A worker that reads the set flag returns None
    without requesting the row or recording a miss. Reads that already passed the check may
    still send their first request and wait for retries. If the flag cannot be read, try the
    remote.

    Run outside any naming unit, as a read by hash downloads (``reads._fetch``).
    """
    if unreachable_event is not None:
        with contextlib.suppress(OSError, EOFError):
            if unreachable_event.is_set():
                return None
    storage = protocol.open_remote(remote.url)
    hit, fetched = reads.run_async(
        lambda: run_cache.fetch_row(storage, stage_name, run_key, stage_outs, objects_root)
    )
    if isinstance(hit, run_cache.RowHit):
        found.fetched = fetched
        return hit
    if hit.kind == "no_row":
        return hit
    found.unreachable = hit.kind == "unreachable"
    if found.unreachable and unreachable_event is not None:
        with contextlib.suppress(OSError, EOFError):
            unreachable_event.set()
    found.miss = run_cache.describe_miss(stage_name, remote, run_key, hit)
    if found.unreachable:
        with contextlib.suppress(OSError, EOFError, queue.Full):
            output_queue.put_nowait(
                RemoteUnreachable(kind=OutputMessageKind.REMOTE_UNREACHABLE, line=found.miss)
            )
    return hit


def _fetched_writes(remote: run_cache.RemoteRef | None, fetched: list[str]) -> DeferredWrites:
    """The remote index entries for the objects a restore from ``remote``'s row downloaded
    (``fetched``), for the coordinator to record as ``pivot pull`` does; none for no download."""
    if remote is None or not fetched:
        return DeferredWrites()
    return DeferredWrites(
        remote_hashes=[
            types.RemoteHashes(name=remote.name, url=remote.url, hashes=sorted(set(fetched)))
        ]
    )
