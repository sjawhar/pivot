"""The source each user module was compiled from, recorded when this process loaded it.

A stage's fingerprint must describe the code its worker runs. The worker receives a project
module's functions by value: the code this process compiled when discovery imported the module.
`inspect.getsource` reads a file's current lines through `linecache`, which re-reads a file whose
size or mtime changed, so a file edited after the import (by an upstream stage, or in an editor
during a run) would be hashed as edited while the worker runs the version that was loaded.
Fingerprinting therefore reads source and source digests from what this module recorded, and a
worker compares the modules a stage used against what the coordinator loaded (`check_stage`).

The contract is about the module, not the loader. `discovery._ProjectSourceLoader` records the
bytes it compiles; every other user-code module an import finds (an editable install's finder, a
zip on `sys.path`, `importlib.util.spec_from_file_location`, a sourceless `.pyc`) is recorded when
its loader executes it (`discovery._RecordingLoader`), and a module the recorder loaded without
recording it when it appears (`record_modules`, `record_user_modules`). The recorder trusts a
loader's source only where it can show that source runs: for CPython's `SourceFileLoader`, which
`_ProjectSourceLoader` replaces, and a zip archive's `.py` member, Pivot compiles and runs the
bytes it records itself, and a loader that ran Pivot's own inside it keeps the record Pivot's
loader made. Every other user module is recorded as unreadable, with a reason that
names its loader: Pivot cannot tell which code it holds, so a stage that uses it is never
trusted. A user module no recorder saw compile, because it was imported before the recorder was
installed (by `sitecustomize`, a `.pth` import line or the program that runs Pivot), by a loader
called directly (`SourceFileLoader(...).load_module()`) or by a loader with only `load_module`,
which the recorder does not wrap, is recorded from its file only where Pivot can show the file
holds the code it was compiled from, and as unreadable otherwise (`record_unseen_modules`, at the
end of discovery, when a worker starts and after each stage a worker runs).

Import machinery and `linecache` are process-global, so this record is too. A recorder owns the
record for its loaded module object: scanners cannot replace it, and `prune` keeps it while that
object stays loaded, even if its `__file__` changes. A new recorder execution replaces it.
Fallback records and their unseen marks are published together; `prune` drops them at the end
of an import session. An exact Pivot source loader's unexecuted module is left unclaimed until
its recorder runs. Complete immutable payloads are published through a forward link; source
operations take no lock. Code identities and class markers select their compilation's bytes.
A worker gets the coordinator's records once, when it starts (`digests_for_workers`,
`set_coordinator`). Each stage gets a coherent token and source projection (`stage_records`).
"""

from __future__ import annotations

import _imp
import ast
import contextlib
import contextvars
import dataclasses
import dis
import enum
import functools
import importlib.machinery
import importlib.util
import inspect
import io
import json
import linecache
import logging
import marshal
import multiprocessing.process
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import threading
import time
import tokenize
import types
import warnings
import weakref
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol, TypeGuard, cast

import cloudpickle
import immutables
import xxhash

# `fingerprint` imports this module; the cycle resolves through `sys.modules`. A local import
# would run inside the worker's import hook, which calls `record_modules`, and recurse.
from pivot import fingerprint, import_origin, skip

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Iterator, Mapping

logger = logging.getLogger(__name__)


class _RawDictGet(Protocol):
    def __call__(self, mapping: dict[str, Any], key: str, default: object = None, /) -> Any: ...


_DICT_GET = cast("_RawDictGet", dict.get)
_DICT_VALUES = cast("Callable[[Any], Iterable[object]]", dict.values)
_TUPLE_ITER = cast("Callable[[Any], Iterator[object]]", tuple.__iter__)


def _is_real_module(obj: object) -> TypeGuard[types.ModuleType]:
    """Exclude proxies, such as `_cffi_backend.Lib`, that fake a module's `__class__`."""
    return issubclass(type(obj), types.ModuleType)


class _Loaded(NamedTuple):
    """One user module's source when this process loaded it.

    `data` and `digest` are None for an unreadable module: Pivot cannot show which code it holds.
    `reason` says why Pivot cannot trust an unreadable module's code, and what to do.
    """

    filename: str  # the name the compiled code carries (`co_filename`, the module's `__file__`)
    path: str  # `filename` resolved
    module: str
    data: bytes | None
    digest: str | None
    reason: str | None = None


class WorkerSpec(NamedTuple):
    """What a worker would import for a module name, predicted in this process without importing
    it (`worker_spec`): where it comes from (`origin`, `import_origin.of_spec`, which resolves a
    file; None when nothing would find it, `("unknown", why)` when a finder raised), and the file
    as the import would locate it, not resolved (`file`, `import_origin.file_of_spec`; None when
    nothing would find the module, a finder raised, or it would come from no file)."""

    origin: import_origin.Origin | None
    file: str | None


class Identity:
    """An opaque process-local identity that survives registry copies."""

    def __copy__(self) -> Identity:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> Identity:
        return self


class _Owner(NamedTuple):
    identity: Identity
    executions: int = 0
    poisoned: bool = False
    failed: bool = False
    verified: bool = False
    unreadable: bool = False
    completed: int = 0
    files: frozenset[str] = frozenset()
    modules: frozenset[str] = frozenset()
    # Retirement reads one owner's liveness through its module, never a scan of every owner.
    module: weakref.ReferenceType[types.ModuleType] | None = None


type _Evidence = tuple[weakref.ReferenceType[types.CodeType] | weakref.ReferenceType[type], ...]


class _Run(NamedTuple):
    loaded: _Loaded
    owner: Identity
    codes: Mapping[int, weakref.ReferenceType[types.CodeType]]
    classes: Mapping[int, weakref.ReferenceType[type]]
    initial: bool = False
    namespace_id: int | None = None
    lines: frozenset[int] = frozenset()
    shared_lines: frozenset[int] = frozenset()
    # The weak references of `codes` and `classes`, which retirement reads one step at a time.
    refs: _Evidence = ()
    # The identity of the final code a prepared run records.
    root: int | None = None


# A run's owner, digest and initial proof: what identifies its declaration and its tombstone.
type _RunKey = tuple[Identity, str | None, bool]


@dataclasses.dataclass(frozen=True, slots=True, eq=False)
class _RunBucket:
    """One filename's runs by append serial, with point indexes for duplicates and tombstones."""

    runs: immutables.Map[int, _Run] = dataclasses.field(default_factory=immutables.Map[int, _Run])
    # (owner, root code identity) -> the serial of that owner's prepared run of the code.
    compiled: immutables.Map[tuple[Identity, int], int] = dataclasses.field(
        default_factory=immutables.Map[tuple[Identity, int], int]
    )
    # Each key a run or tombstone here has -> the serial of one of them.
    declared: immutables.Map[_RunKey, int] = dataclasses.field(
        default_factory=immutables.Map[_RunKey, int]
    )
    # Each tombstone's key -> its serial.
    tombstones: immutables.Map[_RunKey, int] = dataclasses.field(
        default_factory=immutables.Map[_RunKey, int]
    )

    def __iter__(self) -> Iterator[_Run]:
        return iter(self.runs.values())

    def __len__(self) -> int:
        return len(self.runs)


class _ClassMarker(NamedTuple):
    marker: int
    loaded: _Loaded
    owner: Identity
    original: int


class _Execution(NamedTuple):
    owner: Identity
    module_id: int
    module: weakref.ReferenceType[types.ModuleType]
    spec_id: int
    thread: int
    pid: int
    loader_id: int
    delegate_code: types.CodeType | None
    reserved: bool
    recorded: bool = False
    failed: bool = False
    compilation_claimed: bool = False


class _WitnessKind(enum.StrEnum):
    CODE = "code"
    MARKER = "marker"
    INITIAL_CLASS = "initial-class"
    SHARED_CLASS = "shared-class"
    STRUCTURAL = "structural"
    NON_CODE = "non-code"
    NO_FILE = "no-file"
    LIBRARY = "library"
    INVALID = "invalid"


class SourceWitness(NamedTuple):
    """Captured source and its runtime authority, without a module or a frame."""

    loaded: _Loaded
    owner: Identity | None
    initial: bool = False
    kind: _WitnessKind = _WitnessKind.CODE
    line: int | None = None


class _SourceRequest(NamedTuple):
    code: types.CodeType
    namespace: dict[str, Any] | None


class KnownPath(NamedTuple):
    path: str


class KnownAbsent(NamedTuple):
    pass


class UnknownOrigin(NamedTuple):
    pass


type OriginRead = KnownPath | KnownAbsent | UnknownOrigin


class SourceCheck(NamedTuple):
    """Weak runtime admission evidence; never owns a globals dictionary."""

    subject: weakref.ReferenceType[Any]
    code: weakref.ReferenceType[types.CodeType] | None
    namespace_id: int | None
    token: str


class SourceObservation(NamedTuple):
    witness: SourceWitness | None
    check: SourceCheck | None
    token: str


class CacheEntry[T](NamedTuple):
    revision: Identity
    code: weakref.ReferenceType[types.CodeType] | None
    admission: str | None
    value: T


def cache_entry[T](
    obj: object, value: T, admission: str | None = None, *, revision: Identity | None = None
) -> CacheEntry[T]:
    code = _python_code(obj)
    return CacheEntry(
        source_revision() if revision is None else revision,
        None if code is None else weakref.ref(code),
        admission,
        value,
    )


def entry_current(entry: CacheEntry[Any], obj: object, admission: str | None = None) -> bool:
    code = _python_code(obj)
    return (
        entry.revision is source_revision()
        and entry.admission == admission
        and (code is None if entry.code is None else entry.code() is code)
    )


def _empty_map() -> Mapping[Any, Any]:
    return types.MappingProxyType({})


type _PinEntry = tuple[int, None, list[str], str]
# A scheduled item: (bucket filename, run serial) for a run, (None, address) for a marker.
type _SlotKey = tuple[str | None, int]


class _Slot(NamedTuple):
    key: _SlotKey
    # Each of a run's `refs` before this position was dead when retirement read it.
    cursor: int = 0


@dataclasses.dataclass(frozen=True, slots=True)
class _Payload:
    by_file: immutables.Map[str, _Loaded] = dataclasses.field(
        default_factory=immutables.Map[str, _Loaded]
    )
    by_module: immutables.Map[str, _Loaded] = dataclasses.field(
        default_factory=immutables.Map[str, _Loaded]
    )
    objects: immutables.Map[str, types.ModuleType] = dataclasses.field(
        default_factory=immutables.Map[str, types.ModuleType]
    )
    owners: immutables.Map[int, _Owner] = dataclasses.field(
        default_factory=immutables.Map[int, _Owner]
    )
    owner_refs: immutables.Map[int, weakref.ReferenceType[types.ModuleType]] = dataclasses.field(
        default_factory=immutables.Map[int, weakref.ReferenceType[types.ModuleType]]
    )
    history: immutables.Map[Identity, _Owner] = dataclasses.field(
        default_factory=immutables.Map[Identity, _Owner]
    )
    claims: immutables.Map[str, Identity] = dataclasses.field(
        default_factory=immutables.Map[str, Identity]
    )
    repeated_files: immutables.Map[str, frozenset[str]] = dataclasses.field(
        default_factory=immutables.Map[str, frozenset[str]]
    )
    unseen: immutables.Map[str, None] = dataclasses.field(default_factory=immutables.Map[str, None])
    runs: immutables.Map[str, _RunBucket] = dataclasses.field(
        default_factory=immutables.Map[str, _RunBucket]
    )
    # A superset of the code identities `runs` holds; `prune` rebuilds it exactly.
    code_ids: immutables.Map[int, None] = dataclasses.field(
        default_factory=immutables.Map[int, None]
    )
    # Retired filenames remain module origins after their obsolete source bytes are reclaimed.
    origins: immutables.Map[str, None] = dataclasses.field(
        default_factory=immutables.Map[str, None]
    )
    markers: immutables.Map[int, _ClassMarker] = dataclasses.field(
        default_factory=immutables.Map[int, _ClassMarker]
    )
    # The addresses of the markers compiled from each captured filename and resolved path, so a
    # declared-file read probes only the markers of the files it selects.
    marker_files: immutables.Map[str, immutables.Map[int, None]] = dataclasses.field(
        default_factory=immutables.Map[str, immutables.Map[int, None]]
    )
    active: immutables.Map[Identity, _Execution] = dataclasses.field(
        default_factory=immutables.Map[Identity, _Execution]
    )
    # Each module object's active real invocations; a borrowed delegation adds none.
    active_modules: immutables.Map[int, int] = dataclasses.field(
        default_factory=immutables.Map[int, int]
    )
    pins: immutables.Map[str, _PinEntry] = dataclasses.field(
        default_factory=immutables.Map[str, _PinEntry]
    )
    # The retirement queue: its slots by position from `head` to `tail`, and each item's position.
    slots: immutables.Map[int, _Slot] = dataclasses.field(
        default_factory=immutables.Map[int, _Slot]
    )
    positions: immutables.Map[_SlotKey, int] = dataclasses.field(
        default_factory=immutables.Map[_SlotKey, int]
    )
    head: int = 0
    tail: int = 0
    # The items each owner's latest two claims added, newest first. They retire ahead of the
    # queue when that owner claims or finishes an execution again.
    recent: immutables.Map[Identity, tuple[tuple[_SlotKey, ...], ...]] = dataclasses.field(
        default_factory=immutables.Map[Identity, tuple[tuple[_SlotKey, ...], ...]]
    )
    # The serial the next recorded run takes.
    serial: int = 0
    coordinator: tuple[str, Mapping[str, str]] | None = None
    sent_token: str | None = None
    revision: Identity = dataclasses.field(default_factory=Identity)


@dataclasses.dataclass(slots=True, eq=False)
class _Publication:
    payload: _Payload
    following: dict[None, _Publication] = dataclasses.field(default_factory=dict)


_state = _Publication(_Payload())
_scopes: contextvars.ContextVar[tuple[Identity, ...]] = contextvars.ContextVar(
    "loaded_source_scopes", default=()
)


def _tail() -> _Publication:
    global _state
    while True:
        base = _state
        following = base.following.get(None)
        if following is None:
            return base
        _state = following


def _snapshot() -> _Payload:
    return _tail().payload


def _publish(base: _Publication, payload: _Payload) -> bool:
    candidate = _Publication(payload)
    return base.following.setdefault(None, candidate) is candidate


@dataclasses.dataclass(slots=True)
class _Update:
    state: _Payload
    candidate: _Payload | None = None
    # The filenames whose desired linecache pin the candidate changes.
    pins: list[str] = dataclasses.field(default_factory=list[str])


def _update() -> Iterator[_Update]:
    """Rebase preparation until publication wins, then reconcile the pins it changed."""
    while True:
        base = _tail()
        change = _Update(base.payload)
        yield change
        candidate = change.candidate
        if candidate is None:
            return
        if _publish(base, candidate):
            # Advance to the winner now, so the displaced payload's last references, such as a
            # replaced module object, go when this operation returns rather than at a later read.
            _tail()
            if change.pins:
                _reconcile_pins(base.payload.pins, change.pins)
            return


def source_revision() -> Identity:
    """The revision of source authority, excluding pin and transport bookkeeping."""
    return _snapshot().revision


def _mapping[K, V](value: dict[K, V]) -> Mapping[K, V]:
    return types.MappingProxyType(value)


def _authority(
    state: _Payload,
    roots: _EvidenceRoots | None = None,
    *,
    priority: tuple[tuple[_SlotKey, ...], ...] = (),
    extra: int = 0,
    **changes: Any,
) -> _Payload:
    """A new source-authority revision after its bounded share of retirement work: the items
    of `priority`, with `extra` steps beyond their fixed allowance, then the oldest slots."""
    candidate = dataclasses.replace(state, revision=Identity(), **changes)
    work = _evidence_roots(candidate) if roots is None else roots
    if priority:
        work.budget = _PRIORITY_STEPS + extra
        _retire_recent(work, candidate, priority)
    work.budget = _SERVICE_STEPS
    _retire_oldest(work, candidate)
    return _with_roots(candidate, work)


# The unreadable modules whose reason this process has logged (`check_stage`).
_warned = set[str]()
# What a worker imports for each module name, and the file as the import would locate it
# (`worker_spec`), by name, `sys.path` and the working directory (a relative entry names a
# directory under it); `prune` forgets them when the session ends.
_worker_specs = dict[tuple[str, tuple[object, ...], str], WorkerSpec]()
# What a new interpreter started as a worker starts reported for each module name (`_confirm`),
# by name, the worker's `sys.path` and the working directory; `prune` forgets them.
_confirmed = dict[tuple[str, tuple[str, ...], str], import_origin.Origin | None]()
# The `sys.path` and working directory for which this session already confirmed every suspected
# module the program held (`_held_suspects`); `prune` forgets them.
_confirmed_held = set[tuple[tuple[object, ...], str]]()
# The modules `sys.modules` held when the latest import session started, by name: the ones the
# program that runs Pivot loaded (`note_held_modules`). `prune` keeps them, so a pipeline
# fingerprinted after its session ended (a later discovery found nothing) still compares against
# what the program held; the next session's start replaces them. Replaced whole, never changed
# in place, so a fingerprint on another thread never reads it half made.
_held: Mapping[str, types.ModuleType] = {}
# Whether this process was forked without exec from one that imported this module: it holds
# modules its parent loaded before this process started (`_note_fork`).
_forked = False

# Manifest key kinds whose entry hashes code or a value of a user module. `ext:` records a
# function by name only (its body is not hashed), and `module:` only marks an import as covered.
_CODE_KINDS = frozenset(
    {"func", "class", "const", "default", "schema", "partial", "loader", "owner"}
)

# How long before the process start a file's change time must be for the file to count as
# unchanged since. A file system that keeps whole seconds (ext4 with 128-byte inodes) stamps a
# change up to 1 s before it happened, the kernel's coarse clock up to one tick before, and a
# forward step of the wall clock between an edit and the import of this module moves the start
# later by the step. The three share this one margin: 2 s covers a step of up to 2 s where the
# file system stamps exact times, and of about 1 s where it keeps whole seconds. A file system
# that keeps change times in 2-second steps (FAT, Linux's `vfat`) spends all of it: on a FAT32 loop
# mount every change time is an even second, so an edit reads up to just under 2 s early (1.7 s
# measured), and the margin covers no clock step there (a stated limit). Linux's FAT driver also
# sets an inode's change time to its modification time when it reads the inode from disk
# (`fs/fat/inode.c`, `fat_fill_inode`), so there a modification time put back puts the change
# time back once the inode is read again; only `_bytecode_reason` can then catch the edit (a
# stated limit). The cost: a module edited less than 2 s before a process started is unreadable
# in that process.
_CHANGE_TIME_SLACK_NS = 2_000_000_000

# On Linux, the wall clock less the boot clock when this module was imported: the wall-clock time
# of boot as the wall clock read then. `_process_start_ns` takes the smaller of it and the value
# now, so a forward step of the wall clock after the import cannot move the start later.
_WALL_AT_BOOT_ON_IMPORT_NS = (
    time.time_ns() - time.clock_gettime_ns(time.CLOCK_BOOTTIME) if sys.platform == "linux" else 0
)


_OVERLAP = "the same module object ran overlapping executions"
_UNKNOWN_SOURCE = "pivot did not record the bytes that compiled this code"
_FAILED_EXECUTION = "the module's loader execution failed"
# The C type of `functools.lru_cache` wrappers, read from an instance: it has no public name.
_LRU_CACHE_TYPE: type = type(functools.cache(len))


def _execution(state: _Payload, name: str) -> tuple[Identity, _Execution] | None:
    for handle in reversed(_scopes.get()):
        active = state.active.get(handle)
        if (
            active is not None
            and active.pid == os.getpid()
            and active.thread == threading.get_ident()
        ):
            resident = active.module()
            if resident is not None and vars(resident).get("__name__") == name:
                return handle, active
    return None


def _resident_owner(state: _Payload, module: types.ModuleType) -> _Owner | None:
    reference = state.owner_refs.get(id(module))
    return state.owners.get(id(module)) if reference is not None and reference() is module else None


def _owner_for(state: _Payload, module: types.ModuleType) -> _Owner:
    return _resident_owner(state, module) or _Owner(Identity())


def _record_reexecuted_files(state: _Payload, owner: _Owner) -> immutables.Map[str, frozenset[str]]:
    """Keep repeated-execution facts after the owner's source and runtime evidence retire."""
    facts = state.repeated_files
    if owner.executions <= 1 or not owner.modules:
        return facts
    for path in owner.files:
        names = facts.get(path)
        if names is None:
            facts = facts.set(path, owner.modules)
        elif not owner.modules.issubset(names):
            facts = facts.set(path, names | owner.modules)
    return facts


def _delegates(module: types.ModuleType, code: types.CodeType | None) -> bool:
    if code is None:
        return False
    found = False
    frame = inspect.currentframe()
    try:
        while frame is not None:
            if frame.f_globals is vars(module) and frame.f_code.co_name == "<module>":
                return False
            found |= frame.f_code is code
            frame = frame.f_back
        return found
    finally:
        del frame


@contextlib.contextmanager
def execution(
    module: types.ModuleType,
    loader: object,
    *,
    executor: bool,
    delegate_code: types.CodeType | None = None,
    delegation: Identity | None = None,
) -> Iterator[Identity]:
    """Reserve a loader invocation before source preparation can reenter it."""
    fresh = Identity()
    handle = fresh
    borrowed = False
    for change in _update():
        state = change.state
        parent_handle = delegation
        if parent_handle is None and _scopes.get():
            parent_handle = _scopes.get()[-1]
        parent = state.active.get(parent_handle) if parent_handle is not None else None
        borrowed = (
            parent is not None
            and parent.pid == os.getpid()
            and parent.thread == threading.get_ident()
            and parent.module_id == id(module)
            and parent.spec_id == id(vars(module).get("__spec__"))
            and parent.loader_id != id(loader)
            and not parent.reserved
            and (delegation is not None or _delegates(module, parent.delegate_code))
        )
        if borrowed:
            assert parent is not None and parent_handle is not None
            handle = parent_handle
            delegated = parent._replace(
                reserved=executor, loader_id=id(loader), delegate_code=delegate_code
            )
            candidate = _authority(state, active=state.active.set(handle, delegated))
        else:
            # A retry that no longer borrows records its own invocation, never its parent's.
            handle = fresh
            owner = _owner_for(state, module)
            running = state.active_modules.get(id(module), 0)
            # A run before Pivot saw this object counts once: a first run `_verified_source`
            # accepted, or one the namespace's `__builtins__` key shows. `exec` adds that key to
            # globals that lack it, and `module_from_spec` leaves it out: a probe through
            # SourceFileLoader and zipimporter measured it absent before the first run and present
            # after each (test_row23_file_hash_counts_an_unverified_run_before_the_first_recorder).
            namespace = fingerprint.module_namespace(module)
            initial_execution = int(
                owner.executions == 0 and (owner.verified or "__builtins__" in namespace)
            )
            reference = weakref.ref(module)
            owner = owner._replace(
                executions=owner.executions + 1 + initial_execution,
                completed=owner.completed + initial_execution,
                poisoned=owner.poisoned or running > 0,
                failed=False,
                unreadable=False,
                module=reference,
            )
            invocation = _Execution(
                owner.identity,
                id(module),
                reference,
                id(vars(module).get("__spec__")),
                threading.get_ident(),
                os.getpid(),
                id(loader),
                delegate_code,
                executor,
            )
            candidate = _authority(
                state,
                active=state.active.set(handle, invocation),
                active_modules=state.active_modules.set(id(module), running + 1),
                owners=state.owners.set(id(module), owner),
                owner_refs=state.owner_refs.set(id(module), reference),
                history=state.history.set(owner.identity, owner),
                repeated_files=_record_reexecuted_files(state, owner),
            )
        change.candidate = candidate
    context = _scopes.set((*_scopes.get(), handle))
    try:
        yield handle
    except BaseException:
        record_loaded_module(module, None, _FAILED_EXECUTION)
        _finish_execution(handle, failed=True, retire=not borrowed)
        raise
    else:
        _finish_execution(handle, failed=False, retire=not borrowed)
    finally:
        _scopes.reset(context)


def _finish_execution(handle: Identity, *, failed: bool, retire: bool) -> None:
    for change in _update():
        state = change.state
        current = state.active.get(handle)
        if current is None:
            return
        if not retire:
            change.candidate = _authority(
                state,
                active=state.active.set(handle, current._replace(failed=current.failed or failed)),
            )
            continue
        owner = state.history[current.owner]
        owner = owner._replace(completed=owner.completed + 1, failed=owner.failed or failed)
        owners = state.owners
        if (
            resident := owners.get(current.module_id)
        ) is not None and resident.identity is owner.identity:
            owners = owners.set(current.module_id, owner)
        running = state.active_modules.get(current.module_id, 0)
        active_modules = state.active_modules
        if running > 1:
            active_modules = active_modules.set(current.module_id, running - 1)
        elif running == 1:
            active_modules = active_modules.delete(current.module_id)
        change.candidate = _authority(
            state,
            priority=state.recent.get(current.owner, ()),
            active=state.active.delete(handle),
            active_modules=active_modules,
            owners=owners,
            history=state.history.set(current.owner, owner),
        )


class _MarkerConstant(NamedTuple):
    marker: int
    original: int


class PreparedCode(NamedTuple):
    code: types.CodeType
    loaded: _Loaded
    codes: Mapping[int, weakref.ReferenceType[types.CodeType]]
    markers: tuple[_MarkerConstant, ...]
    shared_lines: frozenset[int]


_compiler: contextvars.ContextVar[tuple[Identity, int] | None] = contextvars.ContextVar(
    "loaded_source_compiler", default=None
)


@contextlib.contextmanager
def compiler(handle: Identity, loader: object) -> Iterator[None]:
    """Give the reserved executor one compilation ticket on this thread."""
    token = _compiler.set((handle, id(loader)))
    try:
        yield
    finally:
        _compiler.reset(token)


def take_compile_ticket(loader: object) -> bool:
    ticket = _compiler.get()
    if ticket is None or ticket[1] != id(loader):
        return False
    for change in _update():
        state = change.state
        active = state.active.get(ticket[0])
        if (
            active is None
            or active.compilation_claimed
            or not active.reserved
            or active.pid != os.getpid()
            or active.thread != threading.get_ident()
        ):
            return False
        change.candidate = _authority(
            state, active=state.active.set(ticket[0], active._replace(compilation_claimed=True))
        )
    return True


def _fresh_int(value: int) -> int:
    # Marshal's signed long uses base-2**15 digits. Its decoder makes an exact fresh int,
    # bypassing CPython's small-int cache without changing the metadata's numerical value.
    digits = bytearray()
    remaining = value
    while remaining:
        digits.extend((remaining & 0x7FFF).to_bytes(2, "little"))
        remaining >>= 15
    return cast("int", marshal.loads(b"l" + (len(digits) // 2).to_bytes(4, "little") + digits))


def _mark_classes(
    code: types.CodeType, markers: list[_MarkerConstant], shared: set[int]
) -> types.CodeType:
    constants = list(code.co_consts)
    changed = False
    for index, value in enumerate(constants):
        if isinstance(value, types.CodeType):
            constants[index] = _mark_classes(value, markers, shared)
            changed |= constants[index] is not value
    if code.co_name == "<module>" or "__firstlineno__" not in code.co_names:
        return code.replace(co_consts=tuple(constants)) if changed else code
    instructions = tuple(dis.get_instructions(code))
    for index, instruction in enumerate(instructions):
        if instruction.opname != "STORE_NAME" or instruction.argval != "__firstlineno__":
            continue
        if index < 5:
            break
        metadata = instructions[index - 5 : index - 1]
        if (
            # Match CPython 3.13's class prologue; never tag a user metadata assignment.
            tuple(item.opname for item in metadata)
            != ("LOAD_NAME", "STORE_NAME", "LOAD_CONST", "STORE_NAME")
            or metadata[0].argval != "__name__"
            or metadata[1].argval != "__module__"
            or metadata[2].argval != code.co_qualname
            or metadata[3].argval != "__qualname__"
        ):
            break
        load = instructions[index - 1]
        if load.opname != "LOAD_CONST" or load.arg is None:
            break
        value = constants[load.arg]
        if type(value) is not int or value <= 0:
            break
        # A shared compiler slot is also a user scalar. Never replace its identity.
        uses = [
            item for item in instructions if item.opcode in dis.hasconst and item.arg == load.arg
        ]
        if len(uses) == 1:
            marker = _fresh_int(value)
            constants[load.arg] = marker
            markers.append(_MarkerConstant(marker, value))
            changed = True
        else:
            shared.add(value)
        break
    return code.replace(co_consts=tuple(constants)) if changed else code


def _code_refs(code: types.CodeType) -> Mapping[int, weakref.ReferenceType[types.CodeType]]:
    refs = dict[int, weakref.ReferenceType[types.CodeType]]()
    pending = [code]
    while pending:
        current = pending.pop()
        refs[id(current)] = weakref.ref(current)
        pending.extend(value for value in current.co_consts if isinstance(value, types.CodeType))
    return _mapping(refs)


def prepare_code(code: types.CodeType, filename: str, name: str, data: bytes) -> PreparedCode:
    """Prepare the final code tree once, outside publication and its retries."""
    markers = list[_MarkerConstant]()
    shared = set[int]()
    code = _mark_classes(code, markers, shared)
    return PreparedCode(
        code,
        _Loaded(filename, os.path.realpath(filename), name, data, _hash(data)),
        _code_refs(code),
        tuple(markers),
        frozenset(shared),
    )


def _note_fork() -> None:
    global _forked
    _forked = True
    current = threading.get_ident()
    for change in _update():
        state = change.state
        scopes = _scopes.get()
        continued = {
            handle: value._replace(pid=os.getpid())
            for handle, value in state.active.items()
            if value.thread == current and handle in scopes
        }
        running = dict[int, int]()
        for value in continued.values():
            running[value.module_id] = running.get(value.module_id, 0) + 1
        abandoned = {value.owner for value in state.active.values()} - {
            value.owner for value in continued.values()
        }
        history = state.history
        for identity in abandoned:
            history = history.set(identity, history[identity]._replace(poisoned=True))
        owners = immutables.Map[int, _Owner](
            {key: history.get(value.identity, value) for key, value in state.owners.items()}
        )
        modules = state.by_module
        for name, module in state.objects.items():
            owner = owners.get(id(module))
            if owner is not None and owner.identity in abandoned and name in modules:
                modules = modules.set(
                    name, modules[name]._replace(data=None, digest=None, reason=_OVERLAP)
                )
        aliases = immutables.Map[str, _Loaded](
            {key: modules.get(value.module, value) for key, value in state.by_file.items()}
        )
        pins = state.pins
        for key in state.pins:
            record = aliases.get(key)
            if record is None or record.digest is None:
                pins = pins.delete(key)
                change.pins.append(key)
        change.candidate = _authority(
            state,
            active=immutables.Map[Identity, _Execution](continued),
            active_modules=immutables.Map[int, int](running),
            history=history,
            owners=owners,
            by_module=modules,
            by_file=aliases,
            pins=pins,
        )


os.register_at_fork(after_in_child=_note_fork)


def record(
    filename: str,
    module: str,
    data: bytes,
    *,
    prepared: PreparedCode | None = None,
    recorder: bool = True,
) -> None:
    """Record this invocation's bytes and, when supplied, its final compiled code."""
    loaded = (
        prepared.loaded
        if prepared is not None
        else _Loaded(filename, os.path.realpath(filename), module, data, _hash(data))
    )
    active = _execution(_snapshot(), module)
    resident = active[1].module() if active is not None else sys.modules.get(module)
    _claim(
        loaded,
        resident if _is_real_module(resident) else None,
        kind=_ClaimKind.RECORDER if recorder else _ClaimKind.COMPILATION,
        prepared=prepared,
    )


def record_loaded_module(
    module: types.ModuleType,
    data: bytes | None,
    reason: str | None = None,
    *,
    prepared: PreparedCode | None = None,
) -> None:
    """Record this loader execution's bytes, or its reason for unreadable source.

    A source read afterward is not a snapshot: the file can already have changed. The discovery
    and worker import recorders call this wrapper around `loader.exec_module`.
    """
    if not fingerprint.is_user_code(module):
        return
    name = module.__name__
    filename = _module_file(module)
    if filename is None:
        return
    loaded = (
        prepared.loaded
        if prepared is not None
        else _Loaded(
            filename,
            os.path.realpath(filename),
            name,
            data,
            None if data is None else _hash(data),
            reason if data is None else None,
        )
    )
    _claim(loaded, module, kind=_ClaimKind.RECORDER, prepared=prepared)


# The reason `record_modules` gives a module the recorder loaded but has not recorded: one still
# executing, whose body imported a submodule. Its recorder records it when the execution ends.
_NO_SOURCE_RECORDED = "pivot's recorder loaded it but recorded no source for the code it ran"


class RecordMarker(NamedTuple):
    invocation: Identity | None
    claim: Identity | None


def record_marker(name: str) -> RecordMarker:
    """Capture this invocation's recorder boundary."""
    state = _snapshot()
    invocation = _execution(state, name)
    return RecordMarker(None if invocation is None else invocation[0], state.claims.get(name))


def recorded_since(name: str, marker: RecordMarker) -> bool:
    """Whether a non-provisional recorder published since the marker."""
    state = _snapshot()
    handle, previous = marker
    invocation = _execution(state, name)
    return (
        (
            handle is None
            or invocation is not None
            and invocation[0] is handle
            and invocation[1].recorded
        )
        and state.claims.get(name) is not previous
        and name in state.claims
        and name not in state.unseen
        and state.by_module[name].reason != _NO_SOURCE_RECORDED
    )


def record_modules(names: Iterable[str]) -> None:
    """Bring the record up to date with `sys.modules` for `names`. A module object that took the
    place of a recorded module from the same file (a module that puts a ModuleType subclass
    under its own name while it loads) keeps that record. A module loaded through the recorder
    that its recorder has not recorded yet, one still executing whose body imported a submodule,
    is unreadable (`_NO_SOURCE_RECORDED`) until the recorder records it as the execution ends.
    An exact Pivot source loader's unexecuted module is left unclaimed until its recorder runs.
    A module any other loader loaded is left to `record_unseen_modules`.
    """
    state = _snapshot()
    seen_objects = state.objects
    ignored = list[tuple[str, types.ModuleType]]()
    for name in names:
        module = sys.modules.get(name)
        if seen_objects.get(name) is module:
            continue
        if not _is_real_module(module) or not _needs_record(name, module, state):
            continue
        filename = _module_file(module) if fingerprint.is_user_code(module) else None
        if filename is None:
            ignored.append((name, module))
            continue
        path = os.path.realpath(filename)
        existing = state.by_module.get(name)
        if existing is not None and existing.path == path:
            _claim_object(name, module, transfer=existing)
            state = _snapshot()
            seen_objects = state.objects
            continue
        discovery = sys.modules.get("pivot.discovery")
        loader = getattr(fingerprint.module_namespace(module).get("__spec__"), "loader", None)
        if not _is_real_module(discovery) or (
            type(loader) is not fingerprint.module_namespace(discovery).get("_RecordingLoader")
        ):
            continue
        _claim(
            _Loaded(filename, path, name, None, None, _NO_SOURCE_RECORDED),
            module,
            kind=_ClaimKind.PROVISIONAL,
        )
        state = _snapshot()
        seen_objects = state.objects
    if ignored:
        _claim_ignored_objects(ignored)


def record_user_modules() -> None:
    """Record every loaded user-code module not recorded yet (`record_modules`)."""
    record_modules(list(sys.modules))


def record_unseen_modules() -> None:
    """Record every loaded user module that no recorder saw compile: one imported before Pivot
    installed its recorder, by `sitecustomize`, a `.pth` import line or the program that runs
    Pivot, or by a loader the recorder does not wrap (a loader called directly, as
    `SourceFileLoader(...).load_module()` or `spec_from_loader` with `exec_module`).

    Its record holds its file's bytes where they are shown to be the bytes it was compiled from
    (`_verified_source`). Otherwise it is unreadable, with the reason, so a stage that uses it is
    never reused, and `check_stage` logs the reason once per process. Discovery calls this once
    it has imported the project, and a worker when it starts and after each stage it runs
    (`worker._untrusted_modules`), so a worker judges every user module it loaded, whatever
    loaded it; `prune` forgets these records when the import session ends, so the next discovery
    judges the modules again.
    """
    state = _snapshot()
    seen_objects = state.objects
    ignored = list[tuple[str, types.ModuleType]]()
    started = _process_start_ns()
    for name in list(sys.modules):
        module = sys.modules.get(name)
        if seen_objects.get(name) is module:
            continue
        if not _is_real_module(module) or not _needs_record(name, module, state):
            continue
        filename = _module_file(module) if fingerprint.is_user_code(module) else None
        if filename is None:
            ignored.append((name, module))
            continue
        data, why = _verified_source(module, filename, started)
        _claim(
            _Loaded(
                filename,
                os.path.realpath(filename),
                name,
                data,
                None if data is None else _hash(data),
                None if why is None else _unseen_reason(why),
            ),
            module,
            kind=_ClaimKind.FALLBACK,
        )
        state = _snapshot()
        seen_objects = state.objects
    if ignored:
        _claim_ignored_objects(ignored)


def _unseen_reason(why: str) -> str:
    """Why Pivot cannot trust a module no recorder saw compile, for `why`, and what to do."""
    return (
        "pivot did not see it compile (it was imported before pivot installed its recorder, by "
        + "sitecustomize, a .pth file or the program that runs pivot, or by a loader the "
        + "recorder does not wrap), and cannot show that its file holds the code it runs, "
        + f"because {why}. Fix: import it from the pipeline or from a stage instead, with no "
        + "import hook that loads it with its own loader"
    )


def _class_lines(run: _Run, owner: _Owner) -> frozenset[int]:
    """The class lines this owner's execution history can still prove."""
    if run.initial:
        return run.lines if owner.executions == 0 else frozenset()
    return run.shared_lines if owner.executions == owner.completed == 1 else frozenset()


def prune() -> None:
    """Remove stale claims and dead evidence, rechecking ownership on every publication retry.
    The kept runs and markers get their indexes and retirement queue rebuilt in one candidate."""
    for change in _update():
        state = change.state
        stale = set[str]()
        for name, loaded in state.by_module.items():
            owner = state.objects.get(name)
            resident = sys.modules.get(name)
            filename = _module_file(resident) if _is_real_module(resident) else None
            if name in state.unseen or (
                resident is not owner
                if owner is not None
                else filename is None or os.path.realpath(filename) != loaded.path
            ):
                stale.add(name)
        modules = state.by_module.mutate()
        claims = state.claims.mutate()
        unseen = state.unseen.mutate()
        for name in stale:
            del modules[name]
            if name in state.claims:
                del claims[name]
            if name in state.unseen:
                del unseen[name]
        objects = {
            name: value
            for name, value in state.objects.items()
            if name not in stale and sys.modules.get(name) is value
        }
        aliases = {key: value for key, value in state.by_file.items() if value.module not in stale}
        pins = {key: value for key, value in state.pins.items() if key in aliases}
        change.pins.extend(key for key in state.pins if key not in pins)
        owner_refs = {key: ref for key, ref in state.owner_refs.items() if ref() is not None}
        owners = {key: value for key, value in state.owners.items() if key in owner_refs}
        resident_ids = {id(module) for module in sys.modules.copy().values()}
        resident_owners = {
            owner.identity: owner for key, owner in owners.items() if key in resident_ids
        }
        runs = dict[str, _RunBucket]()
        code_ids = immutables.Map[int, None]().mutate()
        for path, bucket in state.runs.items():
            retained = dict[int, _Run]()
            for serial, run in bucket.runs.items():
                codes = {key: ref for key, ref in run.codes.items() if ref() is not None}
                classes = {key: ref for key, ref in run.classes.items() if ref() is not None}
                owner = resident_owners.get(run.owner)
                if codes or classes or (owner is not None and _class_lines(run, owner)):
                    retained[serial] = run._replace(
                        codes=_mapping(codes),
                        classes=_mapping(classes),
                        refs=(*codes.values(), *classes.values()),
                    )
                    for code_id in codes:
                        code_ids[code_id] = None
            if retained:
                runs[path] = _indexed_bucket(retained)
        markers = {
            key: entry for key, entry in state.markers.items() if sys.getrefcount(entry.marker) > 2
        }
        used_owners = (
            {value.identity for value in owners.values()}
            | {run.owner for bucket in runs.values() for run in bucket}
            | {entry.owner for entry in markers.values()}
            | {active.owner for active in state.active.values()}
        )
        history = {key: value for key, value in state.history.items() if key in used_owners}
        work = _EvidenceRoots(
            immutables.Map[str, _RunBucket](runs),
            code_ids.finish(),
            immutables.Map[int, _ClassMarker](markers),
            immutables.Map[str, immutables.Map[int, None]](),
            immutables.Map[int, _Slot](),
            immutables.Map[_SlotKey, int](),
            0,
            0,
            state.serial,
        )
        for path, bucket in runs.items():
            for serial in bucket.runs:
                _enqueue(work, (path, serial))
        for address, entry in markers.items():
            _index_marker(work, address, entry.loaded)
            _enqueue(work, (None, address))
        change.candidate = _with_roots(
            dataclasses.replace(
                state,
                revision=Identity(),
                by_module=modules.finish(),
                objects=immutables.Map[str, types.ModuleType](objects),
                by_file=immutables.Map[str, _Loaded](aliases),
                pins=immutables.Map[str, _PinEntry](pins),
                owner_refs=immutables.Map[int, weakref.ReferenceType[types.ModuleType]](owner_refs),
                owners=immutables.Map[int, _Owner](owners),
                history=immutables.Map[Identity, _Owner](history),
                claims=claims.finish(),
                unseen=unseen.finish(),
                recent=immutables.Map[Identity, tuple[tuple[_SlotKey, ...], ...]](
                    {owner: groups for owner, groups in state.recent.items() if owner in history}
                ),
            ),
            work,
        )
    _worker_specs.clear()
    _confirmed.clear()
    _confirmed_held.clear()


def note_held_modules(modules: Iterable[tuple[str, object]]) -> None:
    """Keep the modules `sys.modules` holds as an import session starts (`check_worker_imports`)."""
    global _held
    _held = {name: module for name, module in modules if _is_real_module(module)}


def digest(file: str) -> str | None:
    """The xxhash64 digest of the content `file` had when this process loaded a module from it,
    or None if it recorded no source for it. `file` is a module's `__file__` or its resolved
    path."""
    loaded = _snapshot().by_file.get(file)
    return None if loaded is None else loaded.digest


def file_record(file: str) -> str | None:
    """The bulk digest, empty for unreadable source, or None when no record exists."""
    loaded = _snapshot().by_file.get(file)
    return None if loaded is None else loaded.digest or ""


def snapshot_files(module_names: Iterable[str]) -> frozenset[tuple[str, str]]:
    """Keep the trusted source identities of one pipeline's import session."""
    state = _snapshot()
    return frozenset(
        (record.filename, record.digest)
        for name in module_names
        if (record := state.by_module.get(name)) is not None and record.digest is not None
    )


def changed_files(snapshot: frozenset[tuple[str, str]]) -> list[str]:
    """Find files whose current fingerprint source differs from a loaded pipeline's."""
    changed = set[str]()
    for filename, original_digest in snapshot:
        current_digest = digest(filename)
        if current_digest is None:
            current_digest = digest(os.path.realpath(filename))
            if current_digest is None:
                try:
                    with open(filename, "rb") as source:
                        current_digest = _hash(source.read())
                except OSError:
                    pass
        if current_digest != original_digest:
            changed.add(filename)
    return sorted(changed)


def digests() -> dict[str, str]:
    """Serialize one complete bulk source payload."""
    return dict(_digests(_snapshot()))


def token() -> str:
    """The digest of one complete bulk source payload."""
    return _token_of(_digests(_snapshot()))


def digests_for_workers() -> dict[str, str]:
    """Return records and remember the token of those exact initializer arguments."""
    records = _digests(_snapshot())
    sent = _token_of(records)
    for change in _update():
        change.candidate = dataclasses.replace(change.state, sent_token=sent)
    return dict(records)


def _projected(state: _Payload, selection: Mapping[str, SourceWitness]) -> Mapping[str, str]:
    records = _digests(state)
    changed: dict[str, str] | None = None
    for name, witness in selection.items():
        text = _witness_text(state, witness)
        if records.get(name) != text:
            if changed is None:
                changed = dict(records)
            changed[name] = text
    return records if changed is None else changed


def stage_records(
    manifest: Mapping[str, str] | None = None,
    selection: Mapping[str, SourceWitness] | None = None,
) -> tuple[str, dict[str, str] | None]:
    """Return the token of exactly the projected records a stage carries."""
    state = _snapshot()
    records = _projected(state, {} if selection is None else selection)
    if manifest is not None and (unreadable := skip.unreadable_source_modules(manifest)):
        records = dict(records)
        for name in unreadable:
            text = records.get(name)
            if text is not None:
                path, digest, reason = _record_fields(text)
                if digest or not reason:
                    records[name] = _record_text(
                        _Loaded(path, path, name, None, None, _UNKNOWN_SOURCE)
                    )
            else:
                records[name] = _record_text(_Loaded("", "", name, None, None, _UNKNOWN_SOURCE))
    current = _token_of(records)
    return current, None if current == state.sent_token else dict(records)


def set_coordinator(coordinator_digests: Mapping[str, str] | None) -> None:
    """Replace a worker's immutable coordinator snapshot; None clears worker context."""
    records = None if coordinator_digests is None else dict(coordinator_digests)
    coordinator = None if records is None else (_token_of(records), _mapping(records))
    for change in _update():
        change.candidate = dataclasses.replace(change.state, coordinator=coordinator)


def is_worker() -> bool:
    """Whether this process holds a coordinator snapshot."""
    return _snapshot().coordinator is not None


def coordinator_record(module_name: str) -> str | None:
    """Return a module's record in the worker's starting snapshot."""
    coordinator = _snapshot().coordinator
    return None if coordinator is None else coordinator[1].get(module_name)


def getsource(obj: Callable[..., Any] | types.CodeType, *, follow_wrapped: bool = True) -> str:
    """Extract a block from captured source, preserving the selected function's globals."""
    target = source_target(obj, follow_wrapped=follow_wrapped)
    request = (
        _source_request(target, follow_wrapped=False) if _python_code(target) is not None else None
    )
    witness, admission = _source_witness(target, request=request)
    if witness is None:
        if admission is not None or (
            request is not None and _no_source_file(request, _snapshot(), None)
        ):
            raise OSError(_UNKNOWN_SOURCE)
        return inspect.getsource(target)
    if not _witness_valid(_snapshot(), witness) or witness.loaded.data is None:
        raise OSError(witness.loaded.reason or _UNKNOWN_SOURCE)
    lines = _decoded_source_lines(witness.loaded.data)
    if lines is None:
        raise OSError("could not decode recorded source")
    _pin(witness.loaded, lines)
    if _is_real_module(target):
        return "".join(lines)
    if isinstance(target, type):
        first = witness.line
        if not isinstance(first, int):
            raise OSError("could not find class definition")
        start = first - 1
    else:
        code = None if request is None else request.code
        if not isinstance(code, types.CodeType):
            raise TypeError("object has no Python code")
        start = code.co_firstlineno - 1
        if start < 0 or start >= len(lines):
            raise OSError("recorded source location is out of bounds")
        pattern = re.compile(r"^(\s*def\s)|(\s*async\s+def\s)|(.*(?<!\w)lambda(:|\s))|^(\s*@)")
        while start > 0 and not pattern.match(lines[start]):
            start -= 1
    if start < 0 or start >= len(lines):
        raise OSError("recorded source location is out of bounds")
    return "".join(inspect.getblock(list(lines[start:])))


def _declared_file_paths(state: _Payload, paths: set[str]) -> set[str]:
    """Select loaded spellings and their captured origins without reverse-expanding aliases."""
    selected = set[str]()
    for path in paths:
        absolute = str(pathlib.Path(path).absolute())
        selected.update((path, absolute))
        record = state.by_file.get(path) or state.by_file.get(absolute)
        if record is None:
            resolved = os.path.realpath(path)
            selected.add(resolved)
            record = state.by_file.get(resolved)
        if record is not None:
            selected.add(record.path)
    return selected


def modules_from_files(paths: set[str]) -> set[str]:
    """Return recorded module names selected directionally from declared file spellings."""
    state = _snapshot()
    file_paths = _declared_file_paths(state, paths)
    names = {state.by_file[path].module for path in file_paths if path in state.by_file}
    names.update(
        name
        for name, loaded in state.by_module.items()
        if loaded.path in file_paths or loaded.filename in file_paths
    )
    if state.coordinator is not None:
        names.update(
            name
            for name, text in state.coordinator[1].items()
            if _record_fields(text)[0] in file_paths
        )
    return names


def modules_without_one_run(paths: set[str]) -> set[str]:
    """Return declared-file refusals from current uncertainty and persistent repeat facts."""
    state = _snapshot()
    named = set[str]()
    file_paths = _declared_file_paths(state, paths)
    records = {
        state.by_file[path].module: state.by_file[path]
        for path in file_paths
        if path in state.by_file
    }
    records.update(
        (name, loaded)
        for name, loaded in state.by_module.items()
        if loaded.path in file_paths or loaded.filename in file_paths
    )
    runs_by_module = dict[str, set[Identity]]()
    # An old spelling keeps its fact even after prune and retargeting select a clean origin.
    for path in file_paths:
        named.update(state.repeated_files.get(path, ()))
        for run in state.runs.get(path, ()):
            runs_by_module.setdefault(run.loaded.module, set()).add(run.owner)
            owner = state.history.get(run.owner)
            if owner is None or not _ran_once(owner):
                named.add(run.loaded.module)
        for address in state.marker_files.get(path, ()):
            entry = state.markers.get(address)
            # Only a live holder of the exact integer shows a run; an orphan entry shows none.
            if entry is None or sys.getrefcount(entry.marker) <= 2:
                continue
            runs_by_module.setdefault(entry.loaded.module, set()).add(entry.owner)
            owner = state.history.get(entry.owner)
            if owner is None or not _ran_once(owner):
                named.add(entry.loaded.module)
    for obj_id, owner in state.owners.items():
        if (
            (ref := state.owner_refs.get(obj_id)) is not None
            and ref() is not None
            and (owner.files & file_paths)
            and not _ran_once(owner)
        ):
            named.update(owner.modules)
    for name, record in records.items():
        owners = list[_Owner]()
        module = state.objects.get(name)
        if module is not None and state.by_module.get(name) is record:
            resident = _resident_owner(state, module)
            if resident is not None:
                owners.append(resident)
        for identity in runs_by_module.get(name, ()):
            if (owner := state.history.get(identity)) is not None:
                owners.append(owner)
        if not owners or not all(_ran_once(owner) for owner in owners):
            named.add(name)
    return named


def _ran_once(owner: _Owner) -> bool:
    """Whether `owner` shows exactly one trusted run: one readable execution, or none since the
    first run whose bytes `_verified_source` accepted."""
    return (
        not owner.poisoned
        and not owner.failed
        and not owner.unreadable
        and (owner.executions == 1 or owner.executions == 0 and owner.verified)
    )


def check_stage(
    manifest: Mapping[str, str],
    outputs: Collection[str],
    imported: Iterable[str],
    coordinator_token: str,
    coordinator_digests: Mapping[str, str] | None,
) -> tuple[list[str], list[str]]:
    """The user modules one stage used that it cannot trust: (edited, unreadable).

    A stage used a module when its manifest hashes that module's code or values (a `func:`,
    `class:`, `const:`, `default:`, `schema:`, `partial:` or `loader:` entry, its loaders'
    included, which the stage's output keys `outputs` place; not an `ext:` by-name entry), or
    when it imported the module while it ran (`imported`). A module another stage on this worker
    used is not this stage's concern.

    Edited: this process holds a record for the module (path and content) that differs from
    the coordinator's, so the stage ran code its fingerprint does not describe. A different file
    for the same name (a new package shadowing a module) differs too. Unreadable: either side has
    no source it can trust for the module, so no one can tell which code ran; the reason is logged
    once per process.

    The coordinator's records are the ones the worker started with, or `coordinator_digests` when
    the stage carries them. When neither matches `coordinator_token`, nothing can be compared, so
    every used module this process recorded counts as edited. A process that never got the
    coordinator's records is the coordinator itself, which has no other process's record to
    compare against: only unreadable modules count there.
    """
    state = _snapshot()
    own_records = state.by_module
    coordinator = state.coordinator
    known = set(own_records)
    expected: Mapping[str, str] | None = coordinator_digests if coordinator is None else None
    records_stale = False
    if coordinator is not None:
        started_with, start_records = coordinator
        if coordinator_digests is not None:
            expected = dict(coordinator_digests)
        elif started_with == coordinator_token:
            expected = start_records
        else:
            expected = {}
            records_stale = True
    if expected is not None:
        known.update(expected)
    used = _manifest_modules(manifest, outputs, known)
    used.update(name for name in imported if name in known)
    native = skip.unreadable_source_modules(manifest)
    used.update(native)
    edited = list[str]()
    unreadable = list[str]()
    for name in sorted(used):
        own = own_records.get(name)
        # A failed import that importlib removed supplies no module for this stage to use.
        # Escaped partial code still fails through its own recorded source witness.
        if (
            own is not None
            and own.reason == _FAILED_EXECUTION
            and (name not in sys.modules or sys.modules.get(name) is not state.objects.get(name))
        ):
            own = None
        if name in native:
            unreadable.append(name)
            reason = own.reason if own is not None and own.digest is None else None
            if not reason and expected is not None and name in expected:
                reason = _record_fields(expected[name])[2]
            _warn_unreadable(name, reason or _UNKNOWN_SOURCE)
            continue
        if expected is None:
            if own is not None and own.digest is None:
                unreadable.append(name)
                _warn_unreadable(name, own.reason)
            continue
        wanted = expected.get(name)
        if coordinator is None:
            if wanted is not None and _record_is_unreadable(wanted):
                unreadable.append(name)
                _warn_unreadable(name, _record_fields(wanted)[2])
            continue
        # A direct executor can receive a preloaded test or library function without discovery
        # ever sending a module record to its workers. It has no coordinator snapshot to compare;
        # do not turn that legacy programmatic path into a permanent rerun. A normal discovery
        # records every user module, unreadable included, so `wanted` is present there.
        if wanted is None:
            if records_stale and own is not None:
                edited.append(name)
            continue
        if own is not None and own.digest is None:
            unreadable.append(name)
            _warn_unreadable(name, own.reason)
        elif _record_is_unreadable(wanted):
            unreadable.append(name)
            _warn_unreadable(name, _record_fields(wanted)[2])
        elif own is not None and _record_text(own) != wanted:
            edited.append(name)
    return edited, unreadable


def check_worker_imports(manifest: Mapping[str, str], outputs: Collection[str]) -> None:
    """Refuse the stage when a module its manifest names (`fingerprint.by_name_modules`, which the
    stage's output keys `outputs` place), which the program that runs Pivot held before the
    import session started, is not the module its worker would import (`fingerprint.refuse`:
    inside `fingerprint.stage_fingerprint_scope`, the refusal is reported with the stage's other
    refusals).

    A worker imports by name each module that discovery did not register by value, with the
    `sys.path` loky gives it (`worker_path`), where an import session puts the project root first.
    A program that runs Pivot in its own process (a notebook, a script, a test) may hold a module
    of that name loaded from another file, which `import` in `pipeline.py` returns from
    `sys.modules`: the stage would be fingerprinted from that module while its worker runs the
    other one. That is a soundness risk, so it is an error.

    The check is a cheap prediction (`worker_origin`), then, only for a module the prediction
    places elsewhere, a confirmation in a new interpreter started as a worker starts (`_confirm`),
    which sees what `site`, a `sitecustomize` or a `.pth` file imports at startup. It refuses only
    when that interpreter also places the module elsewhere. The first confirmation of a session
    (for one `sys.path` and working directory) also confirms every other held module the
    prediction places elsewhere (`_held_suspects`), so the stages of a session start one
    interpreter, not one each. A module nothing would find, or whose finder raised, is left
    alone: the worker's import fails loudly. A module the session imported itself resolved on the
    worker's `sys.path`; one replaced in `sys.modules` during the session is not the program's any
    more. The program's `__main__` is never compared: a worker gets its functions by value.
    """
    held_modules = _held
    by_value = cloudpickle.list_registry_pickle_by_value()
    suspects = dict[str, import_origin.Origin]()
    for name in sorted(fingerprint.by_name_modules(manifest, outputs)):
        if (held := _suspect_origin(name, held_modules, by_value)) is not None:
            suspects[name] = held
    if not suspects:
        return
    to_confirm = suspects
    session_key = (tuple(sys.path), os.getcwd())
    if session_key not in _confirmed_held:
        _confirmed_held.add(session_key)
        to_confirm = {**_held_suspects(held_modules, by_value), **suspects}
    confirmed, failure = _confirm(sorted(to_confirm))
    problems = list[str]()
    for name, held in suspects.items():
        if failure is None:
            worker = confirmed[name]
            if worker is None or worker[0] == "unknown" or worker == held:
                continue
        else:
            worker = worker_origin(name)
            assert worker is not None
        problems.append(
            f"module '{name}' is {import_origin.describe(held)} in this process, but a worker "
            + f"would import {import_origin.describe(worker)}"
        )
    if not problems:
        return
    checked = (
        "Pivot started an interpreter as it starts a worker to confirm this"
        if failure is None
        else f"Pivot could not start an interpreter to confirm this ({failure})"
    )
    fingerprint.refuse(
        "; ".join(problems)
        + f". The stage would run code its fingerprint does not describe ({checked}). Fix: "
        + "rename one of the two modules; or, when this program imported its own module of that "
        + "name before it ran Pivot, run Pivot in a new process (the `pivot` command)."
    )


def _suspect_origin(
    name: str, held_modules: Mapping[str, types.ModuleType], by_value: set[str]
) -> import_origin.Origin | None:
    """The origin of held module `name` when the prediction places the module a worker imports
    elsewhere; None when the module is not compared, or a worker would import the same one."""
    module = sys.modules.get(name)
    if (
        name == "__main__"
        or not _is_real_module(module)
        or held_modules.get(name) is not module
        or pickled_by_value(name, by_value)
    ):
        return None
    held = import_origin.of_module(module)
    return None if worker_origin(name) in (None, held) else held


def _held_suspects(
    held_modules: Mapping[str, types.ModuleType], by_value: set[str]
) -> dict[str, import_origin.Origin]:
    """Every held module the prediction places elsewhere (`_suspect_origin`), by name: what one
    confirmation checks for every stage of a session. A submodule of a top-level module the
    prediction places where it is resolves in the same directories, so only the submodules of a
    suspect top-level module, or of one the program does not hold, are predicted. This only
    prepares the confirmations the stages' own checks read, so a module whose origin cannot be
    read is left to them."""
    by_top = dict[str, list[str]]()
    for name in held_modules:
        by_top.setdefault(name.partition(".")[0], []).append(name)
    suspects = dict[str, import_origin.Origin]()
    for top, names in by_top.items():
        try:
            if top in held_modules and _suspect_origin(top, held_modules, by_value) is None:
                continue
            for name in names:
                if (held := _suspect_origin(name, held_modules, by_value)) is not None:
                    suspects[name] = held
        except Exception:  # noqa: BLE001 - a module's own attributes can raise; see above
            logger.debug("Cannot predict held module %s", top, exc_info=True)
    return suspects


def pickled_by_value(name: str, registry: set[str]) -> bool:
    """Whether cloudpickle sends module `name` by value: it or one of its packages is in
    `registry` (`cloudpickle.list_registry_pickle_by_value()`), as
    `cloudpickle.cloudpickle._is_registered_pickle_by_value` decides."""
    parts = name.split(".")
    return any(".".join(parts[:index]) in registry for index in range(1, len(parts) + 1))


def worker_path() -> list[str]:
    """The `sys.path` a new worker searches: this process's, `""` replaced by the directory this
    process started in (`loky.backend.spawn.get_preparation_data`), a relative entry joined to
    the working directory, which loky gives the worker (a `FileFinder` makes its entry absolute
    when it is created), and without the entries that are not `str`, which `PathFinder` skips."""
    # Typeshed does not declare `ORIGINAL_DIR`; loky reads the same attribute.
    start_dir = cast("str", vars(multiprocessing.process)["ORIGINAL_DIR"])
    cwd = os.getcwd()
    # Typed `list[str]`, but a program can put any object in `sys.path` (a `pathlib.Path`).
    entries = cast("Iterable[object]", sys.path)
    return [os.path.join(cwd, entry or start_dir) for entry in entries if isinstance(entry, str)]


def worker_origin(name: str) -> import_origin.Origin | None:
    """Where a worker would import module `name` from (`worker_spec`)."""
    return worker_spec(name).origin


def worker_spec(name: str) -> WorkerSpec:
    """What a worker would import for module `name` and from which file, predicted in this
    process without importing it (`import_origin.find_spec` on `worker_path()`), found once per
    name, `sys.path` and working directory. A worker started earlier from a warm pool keeps the
    `sys.path` and working directory it started with."""
    key = (name, tuple(sys.path), os.getcwd())
    if key in _worker_specs:
        return _worker_specs[key]
    found = WorkerSpec(None, None)
    try:
        spec = import_origin.find_spec(name, worker_path())
    except Exception as exc:  # noqa: BLE001 - a finder's error leaves the origin unknown
        found = WorkerSpec(("unknown", f"{type(exc).__name__}: {exc}"), None)
    else:
        if spec is not None:
            found = WorkerSpec(import_origin.of_spec(spec), import_origin.file_of_spec(spec))
    _worker_specs[key] = found
    return found


# A new interpreter started as a loky worker starts (`python -m loky.backend.popen_loky_posix`,
# with this process's environment and working directory): it imports what that module imports
# before `prepare()` gives it the worker's `sys.path`, then reports from `import_origin`, loaded
# by its file so that nothing of pivot's is imported. The report goes to the file descriptor in
# `sys.argv[2]`, since `site`, a `sitecustomize` or a `.pth` file may write to stdout.
_CONFIRM_PROGRAM = """\
import sys
import argparse, loky.backend.popen_loky_posix
import importlib.util
spec = importlib.util.spec_from_file_location("_pivot_import_origin", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.report_worker_origins(int(sys.argv[2]))
"""
_CONFIRM_TIMEOUT_S = 120


def _confirm(
    names: list[str],
) -> tuple[dict[str, import_origin.Origin | None], str | None]:
    """What an interpreter started as a worker starts reports for each of `names`
    (`import_origin.report_worker_origins`), and None; or no results and why it could not run."""
    path = worker_path()
    cwd = os.getcwd()
    results = dict[str, import_origin.Origin | None]()
    missing = list[str]()
    for name in names:
        key = (name, tuple(path), cwd)
        if key in _confirmed:
            results[name] = _confirmed[key]
        else:
            missing.append(name)
    if not missing:
        return results, None
    payload = "\0".join([str(len(missing)), *missing, *path])
    with tempfile.TemporaryFile() as report:
        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    _CONFIRM_PROGRAM,
                    import_origin.__file__,
                    str(report.fileno()),
                ],
                input=os.fsencode(payload),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                pass_fds=(report.fileno(),),
                timeout=_CONFIRM_TIMEOUT_S,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {}, f"{type(exc).__name__}: {exc}"
        if proc.returncode != 0:
            lines = proc.stderr.decode(errors="replace").strip().splitlines()
            return {}, f"exit {proc.returncode}: {lines[-1] if lines else 'no output'}"
        report.seek(0)
        text = report.read()
    try:
        reported = cast("dict[str, import_origin.Origin | None]", ast.literal_eval(text.decode()))
    except (ValueError, SyntaxError, UnicodeDecodeError) as exc:
        return {}, f"unreadable report: {exc}"
    for name in missing:
        results[name] = _confirmed[(name, tuple(path), cwd)] = reported.get(name)
    return results, None


def _warn_unreadable(name: str, reason: str | None) -> None:
    """Log, once per process, why Pivot cannot trust an unreadable module's code."""
    if not reason or name in _warned:
        return
    _warned.add(name)
    logger.warning(
        "Pivot cannot trust the code of user module '%s', so a stage that uses it is never "
        + "reused: %s.",
        name,
        reason,
    )


def _manifest_modules(
    manifest: Mapping[str, str], outputs: Collection[str], known: set[str]
) -> set[str]:
    """The names in `known` whose code or values a manifest entry of one of `_CODE_KINDS` hashes.
    Each entry is read as its walk keyed it (`fingerprint.manifest_entries`, which the stage's
    output keys `outputs` place), so no dependency, output, field or stage named like a kind is
    read as one."""
    used = set[str]()
    for entry in fingerprint.manifest_entries(manifest, outputs):
        kind, colon, rest = entry.partition(":")
        if not colon or kind not in _CODE_KINDS:
            continue
        if kind == "owner":
            try:
                pair: object = json.loads(rest)
            except (ValueError, TypeError):
                continue
            if not isinstance(pair, list):
                continue
            fields = cast("list[object]", pair)
            if len(fields) != 2:
                continue
            owner = fields[0]
            if type(owner) is not str:
                continue
            module_name = owner
        else:
            module_name = rest.partition(":")[0]
        dotted = module_name.split(".")
        for end in range(1, len(dotted) + 1):
            prefix = ".".join(dotted[:end])
            if prefix in known:
                used.add(prefix)
    return used


def _needs_record(name: str, module: types.ModuleType, state: _Payload) -> bool:
    if not _is_real_module(module) or state.objects.get(name) is module:
        return False
    discovery = sys.modules.get("pivot.discovery")
    namespace = fingerprint.module_namespace(module)
    loader = getattr(namespace.get("__spec__"), "loader", None)
    # _ProjectSourceLoader.get_code records compiled bytes before returning code for exec.
    # exec installs __builtins__ before the body runs (module_from_spec lacks it on Python
    # 3.13.5); see test_only_an_unexecuted_exact_pivot_source_loader_is_deferred.
    return not (
        _is_real_module(discovery)
        and type(loader) is fingerprint.module_namespace(discovery).get("_ProjectSourceLoader")
        and "__builtins__" not in namespace
    )


def _claim_ignored_objects(ignored: list[tuple[str, types.ModuleType]]) -> None:
    """Remember ignored residents without granting source authority or allocating owners."""
    for change in _update():
        state = change.state
        objects = state.objects
        replaced = dict[str, _Loaded]()
        for name, module in ignored:
            if sys.modules.get(name) is not module or objects.get(name) is module:
                continue
            if not _needs_record(name, module, state):
                continue
            if fingerprint.is_user_code(module) and _module_file(module) is not None:
                continue
            objects = objects.set(name, module)
            if (loaded := state.by_module.get(name)) is not None:
                replaced[name] = loaded
        if objects is state.objects:
            return
        if not replaced:
            change.candidate = dataclasses.replace(state, objects=objects)
            continue
        modules = state.by_module
        aliases = state.by_file
        pins = state.pins
        claims = state.claims
        unseen = state.unseen
        for name, loaded in replaced.items():
            modules = modules.delete(name)
            if name in claims:
                claims = claims.delete(name)
            if name in unseen:
                unseen = unseen.delete(name)
            for key in (loaded.filename, loaded.path):
                if aliases.get(key) is loaded:
                    aliases = aliases.delete(key)
                    if key in pins:
                        pins = pins.delete(key)
                        change.pins.append(key)
        change.candidate = _authority(
            state,
            objects=objects,
            by_module=modules,
            by_file=aliases,
            pins=pins,
            claims=claims,
            unseen=unseen,
        )


def _claim_object(name: str, module: types.ModuleType, *, transfer: _Loaded) -> None:
    for change in _update():
        state = change.state
        if sys.modules.get(name) is not module or state.objects.get(name) is module:
            return
        if state.by_module.get(name) is not transfer or not _needs_record(name, module, state):
            return
        filename = _module_file(module) if fingerprint.is_user_code(module) else None
        if filename is None or os.path.realpath(filename) != transfer.path:
            return
        owner = _owner_for(state, module)
        if owner.executions == 0:
            owner = owner._replace(executions=1)
        reference = weakref.ref(module)
        # A claim aliases a record only at its captured filename and resolved path.
        aliases = {
            key for key in (transfer.filename, transfer.path) if state.by_file.get(key) is transfer
        }
        owner = owner._replace(
            files=owner.files
            | {transfer.filename, str(pathlib.Path(transfer.filename).absolute()), transfer.path}
            | aliases,
            modules=owner.modules | {transfer.module},
            module=reference,
        )
        change.candidate = _authority(
            state,
            objects=state.objects.set(name, module),
            owners=state.owners.set(id(module), owner),
            owner_refs=state.owner_refs.set(id(module), reference),
            history=state.history.set(owner.identity, owner),
            repeated_files=_record_reexecuted_files(state, owner),
        )


def _declarations(
    module: types.ModuleType | None,
) -> tuple[
    Mapping[int, weakref.ReferenceType[types.CodeType]],
    Mapping[int, weakref.ReferenceType[type]],
]:
    codes = dict[int, weakref.ReferenceType[types.CodeType]]()
    classes = dict[int, weakref.ReferenceType[type]]()
    if module is None:
        return _mapping(codes), _mapping(classes)
    namespace = fingerprint.module_namespace(module)
    pending: list[object] = list(_DICT_VALUES(namespace))
    seen = set[int]()
    # Visit the complete finite graph: unrelated data must not hide later declarations.
    while pending:
        value = pending.pop()
        if fingerprint.is_source_free_scalar(value) or id(value) in seen:
            continue
        seen.add(id(value))
        if type(value) is types.FunctionType:
            if value.__globals__ is namespace:
                codes.update(_code_refs(value.__code__))
            # Library wraps-decorators keep the user's function in metadata or a closure.
            pending.append(_DICT_GET(vars(value), "__wrapped__"))
            for cell in value.__closure__ or ():
                with contextlib.suppress(ValueError):
                    pending.append(cell.cell_contents)
            if value.__defaults__ is not None:
                pending.extend(_TUPLE_ITER(value.__defaults__))
            if value.__kwdefaults__ is not None:
                pending.extend(_DICT_VALUES(value.__kwdefaults__))
        elif issubclass(type(value), (classmethod, staticmethod)):
            wrapper = classmethod if issubclass(type(value), classmethod) else staticmethod
            pending.append(wrapper.__dict__["__func__"].__get__(value))
        elif issubclass(type(value), property):
            pending.extend(
                property.__dict__[name].__get__(value) for name in ("fget", "fset", "fdel")
            )
        elif issubclass(type(value), type):
            own = fingerprint.class_namespace(cast("type", value))
            pending.append(own.get("__wrapped__"))
            if own.get("__module__") == _DICT_GET(namespace, "__name__"):
                if "__firstlineno__" in own:
                    classes[id(value)] = weakref.ref(cast("type", value))
                pending.extend(own.values())
        elif type(value) is types.CodeType:
            codes.update(_code_refs(value))
        elif type(value) is _LRU_CACHE_TYPE:
            pending.append(_DICT_GET(vars(value), "__wrapped__"))
        elif type(value) in (tuple, list, set, frozenset):
            pending.extend(
                item
                for item in cast("Iterable[object]", value)
                if not fingerprint.is_source_free_scalar(item)
            )
        elif type(value) is dict:
            mapping = cast("dict[object, object]", value)
            pending.extend(item for item in mapping if not fingerprint.is_source_free_scalar(item))
            pending.extend(
                item for item in mapping.values() if not fingerprint.is_source_free_scalar(item)
            )
        elif issubclass(type(value), functools.partial):
            pending.append(functools.partial.__dict__["func"].__get__(value))
            pending.extend(functools.partial.__dict__["args"].__get__(value))
            pending.extend(_DICT_VALUES(functools.partial.__dict__["keywords"].__get__(value)))
            pending.append(inspect.getattr_static(value, "__wrapped__", None))
        elif issubclass(type(value), functools.partialmethod):
            pending.append(inspect.getattr_static(value, "func"))
            args = inspect.getattr_static(value, "args")
            keywords = inspect.getattr_static(value, "keywords")
            if issubclass(type(args), tuple):
                pending.extend(_TUPLE_ITER(args))
            if issubclass(type(keywords), dict):
                pending.extend(_DICT_VALUES(keywords))
            pending.append(inspect.getattr_static(value, "__wrapped__", None))
        else:
            # A callable object can hide its only user function behind __wrapped__. Read raw
            # metadata so a property or __getattribute__ hook cannot run during this scan.
            pending.append(inspect.getattr_static(value, "__wrapped__", None))
    return _mapping(codes), _mapping(classes)


class _ClaimKind(enum.Enum):
    RECORDER = enum.auto()
    PROVISIONAL = enum.auto()
    FALLBACK = enum.auto()
    COMPILATION = enum.auto()
    VERIFICATION = enum.auto()


class _ClaimPolicy(NamedTuple):
    resident_only: bool = False
    verifies: bool = False
    writes_bulk: bool = False
    marks_unseen: bool = False
    claims: bool = False


_CLAIM_POLICIES = {
    _ClaimKind.RECORDER: _ClaimPolicy(writes_bulk=True, claims=True),
    _ClaimKind.PROVISIONAL: _ClaimPolicy(resident_only=True, writes_bulk=True),
    _ClaimKind.FALLBACK: _ClaimPolicy(
        resident_only=True, verifies=True, writes_bulk=True, marks_unseen=True
    ),
    _ClaimKind.COMPILATION: _ClaimPolicy(),
    _ClaimKind.VERIFICATION: _ClaimPolicy(verifies=True),
}


# Retirement steps each source-authority publication spends on the oldest scheduled items: one
# per slot it serves, empty or not, and one per dead weak reference it crosses.
_SERVICE_STEPS = 8
# Steps a claim or a finished execution first spends on its owner's latest runs and markers, so
# a module reloaded without prune releases what its new execution replaced.
_PRIORITY_STEPS = 16
# Further priority steps a claim earns for each weak reference and marker it records.
_EVIDENCE_STEPS = 4


@dataclasses.dataclass(slots=True)
class _EvidenceRoots:
    """The run, marker and retirement roots one attempt changes; never published itself."""

    runs: immutables.Map[str, _RunBucket]
    code_ids: immutables.Map[int, None]
    markers: immutables.Map[int, _ClassMarker]
    marker_files: immutables.Map[str, immutables.Map[int, None]]
    slots: immutables.Map[int, _Slot]
    positions: immutables.Map[_SlotKey, int]
    head: int
    tail: int
    serial: int
    budget: int = 0


def _evidence_roots(state: _Payload) -> _EvidenceRoots:
    return _EvidenceRoots(
        state.runs,
        state.code_ids,
        state.markers,
        state.marker_files,
        state.slots,
        state.positions,
        state.head,
        state.tail,
        state.serial,
    )


def _with_roots(state: _Payload, work: _EvidenceRoots) -> _Payload:
    return dataclasses.replace(
        state,
        runs=work.runs,
        code_ids=work.code_ids,
        markers=work.markers,
        marker_files=work.marker_files,
        slots=work.slots,
        positions=work.positions,
        head=work.head,
        tail=work.tail,
        serial=work.serial,
    )


def _enqueue(work: _EvidenceRoots, key: _SlotKey) -> None:
    if key not in work.positions:
        work.slots = work.slots.set(work.tail, _Slot(key))
        work.positions = work.positions.set(key, work.tail)
        work.tail += 1


def _retire_recent(
    work: _EvidenceRoots, state: _Payload, groups: tuple[tuple[_SlotKey, ...], ...]
) -> None:
    """Advance an owner's latest items where they wait in the queue, while budget remains."""
    for group in groups:
        for key in group:
            if work.budget <= 0:
                return
            position = work.positions.get(key)
            if position is None:
                continue
            slot = work.slots[position]
            kept = _retire_one(work, state, slot)
            if kept is None:
                work.slots = work.slots.delete(position)
                work.positions = work.positions.delete(key)
            elif kept is not slot:
                work.slots = work.slots.set(position, kept)


def _retire_oldest(work: _EvidenceRoots, state: _Payload) -> None:
    """Advance each slot from the head once while budget remains: a kept item moves to the
    tail, and an empty slot a retired priority item left costs a step."""
    end = work.tail
    while work.budget > 0 and work.head < end:
        position = work.head
        work.head += 1
        slot = work.slots.get(position)
        if slot is None:
            work.budget -= 1
            continue
        work.slots = work.slots.delete(position)
        kept = _retire_one(work, state, slot)
        if kept is None:
            work.positions = work.positions.delete(slot.key)
            continue
        work.slots = work.slots.set(work.tail, kept)
        work.positions = work.positions.set(kept.key, work.tail)
        work.tail += 1


def _retire_one(work: _EvidenceRoots, state: _Payload, slot: _Slot) -> _Slot | None:
    """Spend budget on one scheduled item: the slot that keeps it, or None once it is gone.

    A live marker or weak reference keeps its item. A run whose references all died becomes a
    byte-free tombstone unless its owner in `state` still needs its class lines.
    """
    work.budget -= 1
    file, item = slot.key
    if file is None:
        entry = work.markers.get(item)
        if entry is None:
            return None
        # The entry holds one reference and the call's argument another; any more is a holder.
        if sys.getrefcount(entry.marker) > 2:
            return slot
        work.markers = work.markers.delete(item)
        _unindex_marker(work, item, entry.loaded)
        return None
    bucket = work.runs.get(file)
    run = None if bucket is None else bucket.runs.get(item)
    if bucket is None or run is None or run.loaded.data is None:
        return None
    cursor = slot.cursor
    # A dead weak reference stays dead: a later step resumes at the first one still live.
    while cursor < len(run.refs) and run.refs[cursor]() is None and work.budget > 0:
        work.budget -= 1
        cursor += 1
    if cursor == len(run.refs) and not _keeps_bytes(state, run):
        work.runs = work.runs.set(file, _tombstoned(bucket, item, run))
        return None
    return slot if cursor == slot.cursor else slot._replace(cursor=cursor)


def _keeps_bytes(state: _Payload, run: _Run) -> bool:
    """Whether a run whose code and classes died still proves its live owner's class lines."""
    owner = state.history.get(run.owner)
    if owner is None or owner.module is None:
        return False
    proves = (
        owner.executions == 0 if run.initial else bool(run.shared_lines) and owner.executions == 1
    )
    module = owner.module() if proves else None
    resident = None if module is None else _resident_owner(state, module)
    return resident is not None and resident.identity is run.owner


def _tombstoned(bucket: _RunBucket, serial: int, run: _Run) -> _RunBucket:
    """`bucket` with `run` replaced by a byte-free tombstone, or dropped beside an equal one."""
    key = (run.owner, run.loaded.digest, run.initial)
    compiled = bucket.compiled
    if run.root is not None and compiled.get((run.owner, run.root)) == serial:
        compiled = compiled.delete((run.owner, run.root))
    equal = bucket.tombstones.get(key)
    if equal is not None:
        declared = bucket.declared
        if declared.get(key) == serial:
            declared = declared.set(key, equal)
        return dataclasses.replace(
            bucket, runs=bucket.runs.delete(serial), compiled=compiled, declared=declared
        )
    tombstone = run._replace(
        loaded=run.loaded._replace(data=None),
        codes=_empty_map(),
        classes=_empty_map(),
        lines=frozenset(),
        shared_lines=frozenset(),
        refs=(),
    )
    return dataclasses.replace(
        bucket,
        runs=bucket.runs.set(serial, tombstone),
        compiled=compiled,
        tombstones=bucket.tombstones.set(key, serial),
    )


def _index_marker(work: _EvidenceRoots, address: int, loaded: _Loaded) -> None:
    for name in dict.fromkeys((loaded.filename, loaded.path)):
        addresses = work.marker_files.get(name, immutables.Map[int, None]())
        work.marker_files = work.marker_files.set(name, addresses.set(address, None))


def _unindex_marker(work: _EvidenceRoots, address: int, loaded: _Loaded) -> None:
    for name in dict.fromkeys((loaded.filename, loaded.path)):
        addresses = work.marker_files.get(name)
        if addresses is None or address not in addresses:
            continue
        addresses = addresses.delete(address)
        work.marker_files = (
            work.marker_files.set(name, addresses) if addresses else work.marker_files.delete(name)
        )


def _indexed_bucket(runs: dict[int, _Run]) -> _RunBucket:
    """A bucket of the runs `prune` kept, its point indexes rebuilt from them."""
    compiled = dict[tuple[Identity, int], int]()
    declared = dict[_RunKey, int]()
    tombstones = dict[_RunKey, int]()
    for serial, run in runs.items():
        key = (run.owner, run.loaded.digest, run.initial)
        declared.setdefault(key, serial)
        if run.loaded.data is None:
            tombstones.setdefault(key, serial)
        elif run.root is not None and run.root in run.codes:
            compiled[run.owner, run.root] = serial
    return _RunBucket(
        immutables.Map[int, _Run](runs),
        immutables.Map[tuple[Identity, int], int](compiled),
        immutables.Map[_RunKey, int](declared),
        immutables.Map[_RunKey, int](tombstones),
    )


def _append_run(
    work: _EvidenceRoots, run: _Run, files: tuple[str, ...], code: types.CodeType | None
) -> tuple[_SlotKey, ...]:
    """Append `run` to each file's bucket that lacks it, and schedule its retirement there.

    A bucket holds a prepared run of `code` already when it holds the owner's run of that live
    final code, and a declaration run when it holds a run with the same owner, digest and
    initial proof.
    """
    code_ids = work.code_ids
    for code_id in run.codes:
        if code_id not in code_ids:
            code_ids = code_ids.set(code_id, None)
    work.code_ids = code_ids
    key = (run.owner, run.loaded.digest, run.initial)
    added = list[_SlotKey]()
    for file in files:
        bucket = work.runs.get(file)
        if bucket is None:
            bucket = _RunBucket()
        elif code is None:
            if key in bucket.declared:
                continue
        else:
            held = bucket.compiled.get((run.owner, id(code)))
            previous = None if held is None else bucket.runs.get(held)
            reference = None if previous is None else previous.codes.get(id(code))
            if reference is not None and reference() is code:
                continue
        compiled = bucket.compiled
        if code is not None:
            compiled = compiled.set((run.owner, id(code)), work.serial)
        declared = bucket.declared
        if key not in declared:
            declared = declared.set(key, work.serial)
        work.runs = work.runs.set(
            file,
            _RunBucket(bucket.runs.set(work.serial, run), compiled, declared, bucket.tombstones),
        )
        slot: _SlotKey = (file, work.serial)
        _enqueue(work, slot)
        added.append(slot)
    if added:
        work.serial += 1
    return tuple(added)


def _register_markers(
    work: _EvidenceRoots, prepared: PreparedCode, owner: Identity
) -> tuple[_SlotKey, ...]:
    """Record one shared entry per fresh class marker, indexed by the files it was compiled from,
    and schedule the retirement of each entry it adds."""
    added = list[_SlotKey]()
    for constant in prepared.markers:
        address = id(constant.marker)
        held = work.markers.get(address)
        # A second claim of the same compilation keeps its entry: a copy would hold the integer.
        if held is not None and held.loaded is prepared.loaded and held.owner is owner:
            continue
        if held is not None:
            _unindex_marker(work, address, held.loaded)
        work.markers = work.markers.set(
            address, _ClassMarker(constant.marker, prepared.loaded, owner, constant.original)
        )
        _index_marker(work, address, prepared.loaded)
        slot: _SlotKey = (None, address)
        _enqueue(work, slot)
        added.append(slot)
    return tuple(added)


def _claim(
    loaded: _Loaded,
    module: types.ModuleType | None,
    *,
    kind: _ClaimKind,
    prepared: PreparedCode | None = None,
) -> bool:
    """Prepare and publish a complete claim, rebasing after callbacks or another writer."""
    name = loaded.module
    policy = _CLAIM_POLICIES[kind]
    declarations = _declarations(module) if prepared is None and loaded.data is not None else None
    class_lines = frozenset[int]()
    if policy.verifies and loaded.data is not None:
        try:
            tree = ast.parse(loaded.data)
            class_lines = frozenset(
                min([node.lineno, *(item.lineno for item in node.decorator_list)])
                for node in ast.walk(tree)
                if isinstance(node, ast.ClassDef)
            )
        except (SyntaxError, ValueError, UnicodeDecodeError):
            pass
    claim = Identity()
    new_origins = {loaded.filename, loaded.path, os.path.abspath(loaded.filename)}
    recorded_files = {loaded.filename, str(pathlib.Path(loaded.filename).absolute()), loaded.path}
    run_files = tuple(dict.fromkeys((loaded.filename, loaded.path)))
    refs: _Evidence = ()
    marker_lines = frozenset[int]()
    if prepared is not None:
        refs = (*prepared.codes.values(),)
        marker_lines = frozenset(item.original for item in prepared.markers)
    elif declarations is not None:
        refs = (*declarations[0].values(), *declarations[1].values())
    # The retirement work a claim may add for its owner's earlier items grows with what it records.
    extra = _EVIDENCE_STEPS * (len(refs) + (0 if prepared is None else len(prepared.markers)))
    for change in _update():
        state = change.state
        resident = sys.modules.get(name)
        if policy.resident_only and (
            module is None or resident is not module or state.objects.get(name) is module
        ):
            return False
        if policy.resident_only and module is not None and not _needs_record(name, module, state):
            return False
        invocation = _execution(state, name)
        if invocation is not None and module is not None and invocation[1].module_id != id(module):
            invocation = None
        if invocation is not None:
            handle, active = invocation
            owner = state.history[active.owner]
            module = active.module()
        else:
            handle, active = None, None
            owner = _owner_for(state, module) if module is not None else _Owner(Identity())
        if kind is _ClaimKind.VERIFICATION and (
            module is None or resident is not module or owner.executions != 0 or owner.verified
        ):
            return False
        owner = owner._replace(
            files=owner.files | recorded_files,
            modules=owner.modules | {loaded.module},
        )
        if policy.verifies and loaded.data is not None:
            owner = owner._replace(verified=True)
        if policy.claims:
            owner = owner._replace(
                unreadable=loaded.data is None,
                failed=owner.failed if active is not None else False,
            )
        if loaded.reason == _FAILED_EXECUTION or active is not None and active.failed:
            owner = owner._replace(failed=True)
        verdict = loaded
        if owner.poisoned:
            verdict = loaded._replace(data=None, digest=None, reason=_OVERLAP)
        elif owner.failed:
            verdict = loaded._replace(data=None, digest=None, reason=_FAILED_EXECUTION)
        updates = dict[str, Any]()
        origins = state.origins
        for origin in new_origins:
            if origin not in origins:
                origins = origins.set(origin, None)
        if origins is not state.origins:
            updates["origins"] = origins
        if module is not None:
            if active is None and policy.claims:
                initial_execution = int(owner.verified and owner.executions == 0)
                owner = owner._replace(
                    executions=owner.executions + 1 + initial_execution,
                    completed=owner.completed + 1 + initial_execution,
                )
            reference = weakref.ref(module)
            owner = owner._replace(module=reference)
            updates["owners"] = state.owners.set(id(module), owner)
            updates["owner_refs"] = state.owner_refs.set(id(module), reference)
        updates["history"] = state.history.set(owner.identity, owner)
        updates["repeated_files"] = _record_reexecuted_files(state, owner)
        roots = _evidence_roots(state)
        added: tuple[_SlotKey, ...] = ()
        if prepared is not None:
            run = _Run(
                prepared.loaded,
                owner.identity,
                prepared.codes,
                _empty_map(),
                namespace_id=None if module is None else id(fingerprint.module_namespace(module)),
                lines=marker_lines,
                shared_lines=prepared.shared_lines,
                refs=refs,
                root=id(prepared.code),
            )
            added = _append_run(roots, run, run_files, prepared.code)
            added += _register_markers(roots, prepared, owner.identity)
        elif declarations is not None and owner.executions <= 1:
            run = _Run(
                loaded,
                owner.identity,
                *declarations,
                initial=policy.verifies,
                namespace_id=None if module is None else id(fingerprint.module_namespace(module)),
                lines=class_lines,
                refs=refs,
            )
            added = _append_run(roots, run, run_files, None)
        # Escaped code can outlive its module's name; never overwrite the replacement's claim.
        if policy.writes_bulk and (
            module is None or resident is module or not _is_real_module(resident)
        ):
            aliases = state.by_file
            pins = state.pins
            previous = state.by_module.get(name)
            if previous is not None:
                for key in (previous.filename, previous.path):
                    if aliases.get(key) is previous:
                        aliases = aliases.delete(key)
                        if key in pins:
                            pins = pins.delete(key)
                            change.pins.append(key)
            for key in (loaded.filename, loaded.path):
                aliases = aliases.set(key, verdict)
                if key in pins:
                    pins = pins.delete(key)
                    change.pins.append(key)
            objects = state.objects
            if module is not None and resident is module:
                objects = objects.set(name, module)
            elif name in objects:
                objects = objects.delete(name)
            unseen = state.unseen
            if policy.marks_unseen:
                if name not in unseen:
                    unseen = unseen.set(name, None)
            elif name in unseen:
                unseen = unseen.delete(name)
            updates.update(
                by_module=state.by_module.set(name, verdict),
                objects=objects,
                by_file=aliases,
                pins=pins,
                unseen=unseen,
            )
            if policy.claims:
                updates["claims"] = state.claims.set(name, claim)
        if active is not None and handle is not None and policy.claims:
            updates["active"] = state.active.set(
                handle,
                active._replace(
                    recorded=True, failed=active.failed or loaded.reason == _FAILED_EXECUTION
                ),
            )
        priority = state.recent.get(owner.identity, ())
        # Only an owner with a module object can claim or finish an execution again.
        if added and module is not None:
            updates["recent"] = state.recent.set(owner.identity, (added, *priority[:1]))
        change.candidate = _authority(state, roots, priority=priority, extra=extra, **updates)
    return True


_bulk_cache: tuple[Mapping[str, _Loaded], Mapping[str, str]] | None = None
_bulk_token_cache: tuple[Mapping[str, str], str] | None = None


def _digests(state: _Payload) -> Mapping[str, str]:
    global _bulk_cache
    cached = _bulk_cache
    if cached is not None and cached[0] is state.by_module:
        return cached[1]
    records = _mapping({name: _record_text(loaded) for name, loaded in state.by_module.items()})
    _bulk_cache = state.by_module, records
    return records


def _witness_valid(state: _Payload, witness: SourceWitness) -> bool:
    if witness.loaded.digest is None:
        return False
    if witness.owner is None:
        return True
    owner = state.history.get(witness.owner)
    return (
        owner is not None
        and not owner.poisoned
        and not owner.failed
        and not owner.unreadable
        and (not witness.initial or owner.executions == 0)
    )


def _unknown(filename: str, name: str) -> SourceWitness:
    return SourceWitness(
        _Loaded(filename, os.path.realpath(filename), name, None, None, _UNKNOWN_SOURCE), None
    )


def _accepted(
    state: _Payload,
    loaded: _Loaded,
    owner: Identity,
    *,
    initial: bool = False,
) -> SourceWitness:
    witness = SourceWitness(loaded, owner, initial)
    if _witness_valid(state, witness):
        return witness
    current = state.by_module.get(loaded.module)
    reason = current.reason if current is not None and current.digest is None else None
    return SourceWitness(
        loaded._replace(data=None, digest=None, reason=reason or _UNKNOWN_SOURCE), owner, initial
    )


def original_constant(value: object) -> object:
    """Remove source markers from the constant graph used by the existing code hash."""
    if type(value) is not int:
        return value
    entry = _snapshot().markers.get(id(value))
    return entry.original if entry is not None and entry.marker is value else value


def _unbound(subject: object) -> object:
    while type(subject) is types.MethodType:
        subject = cast("object", subject.__func__)
    return subject


def _python_code(obj: object) -> types.CodeType | None:
    obj = _unbound(obj)
    if type(obj) is types.CodeType:
        return obj
    if type(obj) is types.FunctionType:
        return obj.__code__
    return None


def source_target(subject: Any, *, follow_wrapped: bool = True) -> Any:
    """Select the callable or code object whose own source and globals govern admission."""
    subject = _unbound(subject)
    if follow_wrapped and type(subject) is not types.CodeType:
        subject = inspect.unwrap(subject)
    return _unbound(subject)


def _source_request(subject: object, *, follow_wrapped: bool) -> _SourceRequest:
    subject = source_target(subject, follow_wrapped=follow_wrapped)
    if type(subject) is types.FunctionType:
        return _SourceRequest(subject.__code__, subject.__globals__)
    if type(subject) is types.CodeType:
        return _SourceRequest(subject, None)
    raise TypeError("object has no Python code")


def _class_witness(cls: type, state: _Payload) -> SourceWitness | None:
    namespace = fingerprint.class_namespace(cls)
    if "__firstlineno__" not in namespace:
        return None
    marker = namespace["__firstlineno__"]
    entry = state.markers.get(id(marker))
    if type(marker) is int and entry is not None and entry.marker is marker:
        return _accepted(state, entry.loaded, entry.owner)._replace(
            kind=_WitnessKind.MARKER, line=entry.original
        )
    raw_name = namespace.get("__module__")
    module = sys.modules.get(raw_name) if type(raw_name) is str else None
    if type(marker) is int and _is_real_module(module):
        owner = _resident_owner(state, module)
        if owner is not None:
            candidates = {
                (run.owner, run.loaded.digest): run
                for group in state.runs.values()
                for run in group
                if run.owner is owner.identity and marker in _class_lines(run, owner)
            }
            if len(candidates) == 1:
                run = next(iter(candidates.values()))
                return _accepted(state, run.loaded, run.owner, initial=run.initial)._replace(
                    kind=_WitnessKind.INITIAL_CLASS if run.initial else _WitnessKind.SHARED_CLASS,
                    line=marker,
                )
    return None


def has_module_origin(filename: str) -> bool:
    """Whether a recorded or resident module names this locator, without authorizing its text."""
    return _has_module_origin(filename, _snapshot(), None)


def _has_module_origin(
    filename: str, state: _Payload, modules: Mapping[str, object] | None
) -> bool:
    abs_filename = os.path.abspath(filename)
    if filename in state.origins or abs_filename in state.origins:
        return True
    if modules is None:
        # Only an absent table reads the resident modules; an empty one names no module.
        modules = sys.modules.copy()
    filenames = (filename, abs_filename)
    module_type = types.ModuleType
    dict_get = _DICT_GET
    module_ns = cast("Callable[[object], dict[str, Any]]", fingerprint.module_namespace)
    obj_get = cast("Callable[[object, str], dict[str, Any]]", object.__getattribute__)
    for candidate in modules.values():
        candidate_type = type(candidate)
        if candidate_type is not module_type and not issubclass(candidate_type, module_type):
            continue
        namespace = module_ns(candidate)
        origin = dict_get(namespace, "__file__")
        if type(origin) is not str:
            spec = dict_get(namespace, "__spec__")
            if type(spec) is not importlib.machinery.ModuleSpec:
                continue
            origin = dict_get(obj_get(spec, "__dict__"), "origin")
            if type(origin) is not str:
                continue
        if origin in filenames:
            return True
        if (
            not origin.startswith("/")
            or "/./" in origin
            or "/../" in origin
            or origin.endswith(("/.", "/.."))
            or "//" in origin
            or (len(origin) > 1 and origin.endswith("/"))
        ) and os.path.abspath(origin) == abs_filename:
            return True
    return False


def _no_source_file(
    request: _SourceRequest,
    state: _Payload,
    modules: Mapping[str, object] | None,
    *,
    origin: OriginRead | None = None,
) -> bool:
    if request.namespace is None:
        return False
    if origin is None:
        origin = _origin_from_namespace(request.namespace)
    if isinstance(origin, UnknownOrigin):
        return False
    filename = request.code.co_filename
    try:
        os.stat(filename)
    except (FileNotFoundError, NotADirectoryError):
        pass
    except (OSError, ValueError):
        return False
    else:
        return False
    return not _has_module_origin(filename, state, modules)


def source_witness(obj: object, *, request: _SourceRequest | None = None) -> SourceWitness | None:
    """Select code identity and actual globals before considering a source locator."""
    return _source_witness(obj, request=request)[0]


def observe_source(obj: object) -> SourceObservation:
    """Read one source decision and its weak check without repeating source-free admission."""
    witness, admission = _source_witness(obj)
    check = source_check(obj, witness, admission=admission)
    token = (
        check.token
        if check is not None
        else (validation_token(obj, witness) if admission is None else admission)
    )
    return SourceObservation(witness, check, token)


def _source_witness(
    obj: object, *, request: _SourceRequest | None = None
) -> tuple[SourceWitness | None, str | None]:
    obj = _unbound(obj)
    if not issubclass(type(obj), (type, types.ModuleType)) and _python_code(obj) is None:
        seen = set[int]()
        while not issubclass(type(obj), (type, types.ModuleType)) and _python_code(obj) is None:
            if id(obj) in seen:
                return None, None
            seen.add(id(obj))
            obj = _unbound(inspect.getattr_static(obj, "__wrapped__", None))
            if obj is None:
                return None, None
    state = _snapshot()
    if issubclass(type(obj), type):
        return _class_source_witness(cast("type", obj), state), None
    if _is_real_module(obj):
        module_name = _DICT_GET(fingerprint.module_namespace(obj), "__name__")
        loaded = state.by_module.get(module_name) if type(module_name) is str else None
        return (None if loaded is None else SourceWitness(loaded, None)), None
    request = request if request is not None else _source_request(obj, follow_wrapped=False)
    filename = request.code.co_filename
    # `state.code_ids` is a superset of the code identities in `state.runs`: a miss matches no run.
    if id(request.code) in state.code_ids:
        path = filename if filename in state.runs else os.path.realpath(filename)
        # A bucket keeps no order: the lowest serial is the earliest run recorded with this code.
        earliest: tuple[int, _Run] | None = None
        if (bucket := state.runs.get(path)) is not None:
            for serial, run in bucket.runs.items():
                reference = run.codes.get(id(request.code))
                if (
                    reference is not None
                    and reference() is request.code
                    and (
                        request.namespace is None
                        or run.namespace_id is None
                        or run.namespace_id == id(request.namespace)
                    )
                    and (earliest is None or serial < earliest[0])
                ):
                    earliest = serial, run
        if earliest is not None:
            run = earliest[1]
            return _accepted(state, run.loaded, run.owner, initial=run.initial), None
    raw_name = None if request.namespace is None else _DICT_GET(request.namespace, "__name__")
    name = raw_name if type(raw_name) is str else "<unknown>"
    candidate = sys.modules.get(raw_name) if type(raw_name) is str else None
    modules: dict[str, object] | None = None
    if _is_real_module(candidate) and fingerprint.module_namespace(candidate) is request.namespace:
        module = candidate
    else:
        modules = cast("dict[str, object]", sys.modules.copy())
        module = next(
            (
                value
                for value in modules.values()
                if _is_real_module(value)
                and fingerprint.module_namespace(value) is request.namespace
            ),
            None,
        )
    if module is not None:
        if _library_code(module, name, request.code):
            return None, None
        source_file = _module_file(module)
        if (
            source_file is not None
            and (
                source_file == filename
                or os.path.realpath(source_file) == os.path.realpath(filename)
            )
            and _verify_initial_source(module, state)
        ):
            return _source_witness(obj, request=request)
        current = state.by_module.get(name)
        if current is not None and current.digest is None:
            return SourceWitness(current, None), None
    origin = None if request.namespace is None else _origin_from_namespace(request.namespace)
    if _no_source_file(request, state, modules, origin=origin):
        tag, value = _origin_token(origin)
        return None, f"N\x00{_WitnessKind.NO_FILE}\x00{tag}\x00{'' if value is None else value}"
    return _unknown(filename, name), None


def _class_source_witness(cls: type, state: _Payload) -> SourceWitness | None:
    namespace = fingerprint.class_namespace(cls)
    if "__firstlineno__" not in namespace:
        return None
    witness = _class_witness(cls, state)
    if witness is not None:
        return witness
    name = namespace.get("__module__")
    module = sys.modules.get(name) if type(name) is str else None
    # A real user marker wins over metadata copied or changed to name a library.
    if module is not None and (not _is_real_module(module) or not fingerprint.is_user_code(module)):
        return None
    if _is_real_module(module) and _verify_initial_source(module, state):
        witness = _class_witness(cls, _snapshot())
        if witness is not None:
            return witness
    fallback_name = name if type(name) is str else "<unknown>"
    filename = _module_file(module) if _is_real_module(module) else None
    return _unknown(filename or "", fallback_name)


def _library_code(module: types.ModuleType, name: str, code: types.CodeType) -> bool:
    if fingerprint.is_user_code(module):
        return False
    spec = _DICT_GET(fingerprint.module_namespace(module), "__spec__")
    if type(spec) is not importlib.machinery.ModuleSpec:
        return False
    metadata = cast("dict[str, object]", object.__getattribute__(spec, "__dict__"))
    loader = _DICT_GET(metadata, "loader")
    source_file = _module_file(module)
    return _DICT_GET(metadata, "name") == name and (
        type(loader) is importlib.machinery.SourceFileLoader
        and source_file is not None
        and _DICT_GET(metadata, "origin") == source_file
        and (
            code.co_filename == "<string>"
            or source_file == code.co_filename
            or os.path.realpath(source_file) == os.path.realpath(code.co_filename)
        )
        or (
            loader is importlib.machinery.BuiltinImporter
            or loader is importlib.machinery.FrozenImporter
        )
        and code.co_filename.startswith("<")
    )


def _verify_initial_source(module: types.ModuleType, state: _Payload) -> bool:
    owner = _resident_owner(state, module)
    source_file = _module_file(module)
    if owner is not None and (owner.executions != 0 or owner.verified) or not source_file:
        return False
    data, _why = _verified_source(module, source_file, _process_start_ns())
    if data is None:
        return False
    name = fingerprint.module_namespace(module)["__name__"]
    return _record_initial_source(
        module,
        source_file,
        data,
        kind=(
            _ClaimKind.FALLBACK
            if fingerprint.is_user_code(module) and state.objects.get(name) is not module
            else _ClaimKind.VERIFICATION
        ),
    )


def merge_witness(selection: dict[str, SourceWitness], witness: SourceWitness) -> None:
    """Preserve mixed-source conflicts instead of accepting the first source."""
    name = witness.loaded.module
    previous = selection.get(name)
    if previous is None:
        selection[name] = witness
    elif _record_text(previous.loaded) != _record_text(witness.loaded):
        selection[name] = _unknown(witness.loaded.filename, name)


def validation_token(obj: object, witness: SourceWitness | None) -> str:
    """Portable source-admission outcome, separate from the semantic code hash."""
    if witness is not None:
        location = (
            fingerprint.class_namespace(obj).get("__firstlineno__")
            if isinstance(obj, type)
            else None
        )
        line = location if type(location) in (str, int, type(None)) else _WitnessKind.INVALID
        text = _witness_text(_snapshot(), witness)
        line_token = "none" if line is None else f"{type(line).__name__}:{line}"
        return f"W\x00{witness.kind}\x00{len(text)}:{text}\x00{line_token}"
    if isinstance(obj, type):
        return _WitnessKind.STRUCTURAL
    if _python_code(obj) is None:
        return _WitnessKind.NON_CODE
    request = _source_request(obj, follow_wrapped=False)
    origin = None if request.namespace is None else _origin_from_namespace(request.namespace)
    kind = (
        _WitnessKind.NO_FILE
        if _no_source_file(request, _snapshot(), None, origin=origin)
        else _WitnessKind.LIBRARY
    )
    tag, value = _origin_token(origin)
    return f"N\x00{kind}\x00{tag}\x00{'' if value is None else value}"


def _origin_token(origin: OriginRead | None) -> tuple[str, str | None]:
    match origin:
        case KnownPath(path):
            return "path", path
        case KnownAbsent():
            return "absent", None
        case UnknownOrigin():
            return "unknown", None
        case None:
            return "none", None


def source_check(
    obj: object, witness: SourceWitness | None, *, admission: str | None = None
) -> SourceCheck | None:
    obj = _unbound(obj)
    if not isinstance(obj, type) and type(obj) not in (types.FunctionType, types.CodeType):
        return None
    if isinstance(obj, type) and "__firstlineno__" not in fingerprint.class_namespace(obj):
        return None
    code = _python_code(obj)
    return SourceCheck(
        weakref.ref(obj),
        None if code is None else weakref.ref(code),
        id(obj.__globals__) if type(obj) is types.FunctionType else None,
        validation_token(obj, witness) if admission is None else admission,
    )


def checks_current(checks: Mapping[int, SourceCheck]) -> bool:
    """Recheck live code, actual globals and raw metadata without keeping their owners alive."""
    for check in checks.values():
        obj = check.subject()
        if obj is None:
            return False
        code = _python_code(obj)
        if check.code is not None and (code is None or check.code() is not code):
            return False
        if check.namespace_id is not None and (
            type(obj) is not types.FunctionType or id(obj.__globals__) != check.namespace_id
        ):
            return False
        witness, admission = _source_witness(obj)
        if (validation_token(obj, witness) if admission is None else admission) != check.token:
            return False
    return True


def source_descriptions(selection: Mapping[str, SourceWitness]) -> dict[str, str]:
    """Serialize selection metadata without process-local identities."""
    state = _snapshot()
    return {name: _witness_text(state, witness) for name, witness in selection.items()}


def unreadable_modules(selection: Mapping[str, SourceWitness]) -> set[str]:
    """The selected modules whose current authority cannot certify their source."""
    state = _snapshot()
    return {name for name, witness in selection.items() if not _witness_valid(state, witness)}


def _witness_text(state: _Payload, witness: SourceWitness) -> str:
    loaded = witness.loaded
    if not _witness_valid(state, witness):
        current = state.by_module.get(loaded.module)
        reason = loaded.reason
        if reason in (None, _UNKNOWN_SOURCE) and current is not None and current.digest is None:
            reason = current.reason
        loaded = loaded._replace(data=None, digest=None, reason=reason or _UNKNOWN_SOURCE)
    return _record_text(loaded)


def _pin(loaded: _Loaded, lines: tuple[str, ...]) -> None:
    for change in _update():
        state = change.state
        if state.by_file.get(loaded.filename) is not loaded:
            return
        previous = state.pins.get(loaded.filename)
        if (
            previous is not None
            and len(previous[2]) == len(lines)
            and all(
                type(line) is str and line == expected
                for line, expected in zip(previous[2], lines, strict=False)
            )
            and len(previous[2]) == len(lines)
        ):
            if linecache.cache.get(loaded.filename) is not previous:
                _reconcile_pins(state.pins, (loaded.filename,))
            return
        entry = (len(loaded.data or b""), None, list(lines), loaded.filename)
        change.pins.append(loaded.filename)
        change.candidate = dataclasses.replace(state, pins=state.pins.set(loaded.filename, entry))


def _reconcile_pins(previous: immutables.Map[str, _PinEntry], filenames: Iterable[str]) -> None:
    """Give each of `filenames` its latest desired `linecache` pin, or remove the pin `previous`
    owned there, rechecking after each write: a finalizer it runs can publish another pin."""
    for filename in filenames:
        owned = previous.get(filename)
        while True:
            desired = _snapshot().pins.get(filename)
            if desired is not None:
                if linecache.cache.get(filename) is not desired:
                    linecache.cache[filename] = desired
                owned = desired
            elif owned is not None and linecache.cache.get(filename) is owned:
                del linecache.cache[filename]
            if _snapshot().pins.get(filename) is desired:
                break


def _hash(data: bytes) -> str:
    return xxhash.xxh64(data).hexdigest()


def _record_text(loaded: _Loaded) -> str:
    text = f"{loaded.path}\0{loaded.digest or ''}"
    return text if loaded.reason is None else f"{text}\0{loaded.reason}"


def _record_fields(text: str) -> tuple[str, str, str]:
    """A record's resolved path, digest (empty for an unreadable module) and reason (empty unless
    the module is unreadable and Pivot recorded why)."""
    path, _, rest = text.partition("\0")
    digest, _, reason = rest.partition("\0")
    return path, digest, reason


def _record_is_unreadable(text: str) -> bool:
    return not _record_fields(text)[1]


def _origin_from_namespace(namespace: dict[str, Any]) -> OriginRead:
    filename = _DICT_GET(namespace, "__file__")
    if type(filename) is str:
        return KnownPath(filename)
    spec = _DICT_GET(namespace, "__spec__")
    if spec is None:
        return KnownAbsent()
    if type(spec) is not importlib.machinery.ModuleSpec:
        return UnknownOrigin()
    origin = _DICT_GET(object.__getattribute__(spec, "__dict__"), "origin")
    if origin is None:
        return KnownAbsent()
    return KnownPath(origin) if type(origin) is str else UnknownOrigin()


def _module_origin(module: types.ModuleType) -> OriginRead:
    return _origin_from_namespace(fingerprint.module_namespace(module))


def _module_file(module: types.ModuleType) -> str | None:
    origin = _module_origin(module)
    return origin.path if isinstance(origin, KnownPath) else None


def _process_start_ns() -> int | None:
    """When this process started, in wall-clock nanoseconds, or None if the system does not say,
    or this process was forked from one that imported this module: its modules were loaded before
    it started.

    Linux gives the start in clock ticks since boot. Added to the wall-clock time of boot, the
    smaller of its value when this module was imported and now, it lands within one tick before
    the true start, unless the wall clock stepped forward between the start and the import of
    this module: then it is late by the step. psutil reads it elsewhere.
    """
    if _forked:
        return None
    if sys.platform != "linux":
        import psutil

        try:
            return int(psutil.Process().create_time() * 1_000_000_000)
        except psutil.Error:
            return None
    try:
        with open("/proc/self/stat") as stat:
            fields = stat.read().rpartition(")")[2].split()
        boot_ns = int(fields[19]) * 1_000_000_000 // os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError):
        return None
    wall_at_boot = time.time_ns() - time.clock_gettime_ns(time.CLOCK_BOOTTIME)
    return boot_ns + min(_WALL_AT_BOOT_ON_IMPORT_NS, wall_at_boot)


def _record_initial_source(
    module: types.ModuleType,
    filename: str,
    data: bytes,
    *,
    kind: _ClaimKind = _ClaimKind.VERIFICATION,
) -> bool:
    """Publish accepted initial bytes, never authorizing a later execution."""
    owner = _resident_owner(_snapshot(), module)
    if owner is not None and (owner.verified or owner.executions > 0):
        return False
    return _claim(
        _Loaded(
            filename,
            os.path.realpath(filename),
            fingerprint.module_namespace(module)["__name__"],
            data,
            _hash(data),
        ),
        module,
        kind=kind,
    )


def _verified_source(
    module: types.ModuleType, filename: str, started: int | None
) -> tuple[bytes | None, str | None]:
    """`filename`'s bytes if they are the bytes `module` was compiled from, else None and why
    Pivot cannot show that.

    No recorder saw the module compile, so its file is read now. Those bytes are its code when
    CPython's source file loader imported it (a plain `sys.path` import), the file's change time
    is at least `_CHANGE_TIME_SLACK_NS` older than this process's start, so every import in this
    process read these bytes, and the bytecode that loader may have run instead is the code of
    these bytes (`_bytecode_reason`). A forward step of the wall clock between an edit and the
    import of this module spends that margin, less what the file system's timestamp granularity
    already takes of it, and a larger step makes the edit look older than the start.
    """
    spec = vars(module).get("__spec__")
    loader = getattr(spec, "loader", None) or vars(module).get("__loader__")
    if type(loader) is not importlib.machinery.SourceFileLoader:
        name = f"{type(loader).__module__}.{type(loader).__qualname__}"
        return None, f"its loader, {name}, is not CPython's source file loader"
    return _verified_file(filename, started)


def _verified_file(
    filename: str, started: int | None, *, bytecode: bool = True
) -> tuple[bytes | None, str | None]:
    """`filename`'s bytes when unchanged since before this process started, else None and why.
    With `bytecode`, the CPython bytecode an import may have run instead must be their code."""
    if started is None:
        return None, "pivot cannot tell when this process loaded it"
    since = started - _CHANGE_TIME_SLACK_NS
    try:
        with open(filename, "rb") as file:
            data = file.read()
            source = os.fstat(file.fileno())
        link = os.lstat(filename)
    except OSError as error:
        return None, f"its file cannot be read ({error.strerror})"
    if max(source.st_ctime_ns, link.st_ctime_ns) >= since or len(data) != source.st_size:
        return None, "its file changed after this process started"
    if not bytecode:
        return data, None
    reason = _bytecode_reason(filename, data, source, since)
    return (data, None) if reason is None else (None, reason)


def _bytecode_reason(filename: str, data: bytes, source: os.stat_result, since: int) -> str | None:
    """Why the bytecode CPython's source file loader may have run for `filename` might not be the
    code of `data`, the file's bytes since before `since`; None when it is, or was not run.

    The loader runs the cached file when it accepts it for the source (`_bytecode_accepted`) and
    compiles the source otherwise. A cached file that has not changed since `since` is the one
    the import saw, so it must be rejected for this source or be the code of `data`. A cached
    file written since then replaced the one the import saw. CPython's import writes mtime-checked
    bytecode only after rejecting the file it found for the source, which this process saw too,
    so it then compiled the source as well; such a file must also be the code of `data`. Any other
    replacement could have followed an import that ran stale bytecode. With no cached file, and
    none removed from its directory since `since`, the import compiled the source.
    """
    try:
        cached = importlib.util.cache_from_source(filename)
    except NotImplementedError:  # this interpreter caches no bytecode
        return None
    try:
        with open(cached, "rb") as file:
            bytecode = file.read()
            changed = os.fstat(file.fileno()).st_ctime_ns >= since
    except FileNotFoundError:
        try:
            removed = os.stat(os.path.dirname(cached)).st_ctime_ns >= since
        except FileNotFoundError:
            return None
        except OSError as error:
            return f"its bytecode directory cannot be read ({error.strerror})"
        return "its bytecode directory changed after this process started" if removed else None
    except OSError as error:
        return f"its bytecode file cannot be read ({error.strerror})"
    accepted = _bytecode_accepted(bytecode, data, source)
    if not changed and not accepted:
        return None
    if accepted and (not changed or bytecode[4:8] == bytes(4)):
        # Compiling here must not repeat the module's SyntaxWarnings: its import showed them.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                compiled = compile(data, filename, "exec", dont_inherit=True)
                if marshal.loads(bytecode[16:]) == compiled:
                    return None
            except (EOFError, TypeError, ValueError, SyntaxError):
                pass
    if changed:
        return "its bytecode file changed after this process started"
    return "its cached bytecode is not the code of its file"


def _bytecode_accepted(bytecode: bytes, data: bytes, source: os.stat_result) -> bool:
    """Whether CPython's source file loader runs `bytecode` for a source file with this content
    and status rather than compiling it, as `SourceLoader.get_code` decides (PEP 552)."""
    if len(bytecode) < 16 or bytecode[:4] != importlib.util.MAGIC_NUMBER:
        return False
    flags = int.from_bytes(bytecode[4:8], "little")
    if flags == 0:
        return bytecode[8:16] == (int(source.st_mtime) & 0xFFFFFFFF).to_bytes(4, "little") + (
            source.st_size & 0xFFFFFFFF
        ).to_bytes(4, "little")
    if flags & ~0b11:
        return False
    if _imp.check_hash_based_pycs == "never" or (
        _imp.check_hash_based_pycs == "default" and not flags & 0b10
    ):
        return True
    return bytecode[8:16] == importlib.util.source_hash(data)


def _token_of(records: Mapping[str, str]) -> str:
    global _bulk_token_cache
    cached = _bulk_token_cache
    if cached is not None and cached[0] is records:
        return cached[1]
    token = _hash(json.dumps(sorted(records.items())).encode())
    bulk = _bulk_cache
    if bulk is not None and records is bulk[1]:
        _bulk_token_cache = records, token
    return token


@functools.lru_cache(maxsize=16)
def _decoded_source_lines(data: bytes) -> tuple[str, ...] | None:
    lines = _source_lines(data)
    return None if lines is None else tuple(lines)


def _source_lines(data: bytes) -> list[str] | None:
    """Split source as `linecache.updatecache` splits a file (`tokenize.open`, universal
    newlines, a final newline added), so the text `inspect` returns is the one it would read
    from a file with this content. None if the text cannot be decoded."""
    buffer = io.BytesIO(data)
    try:
        encoding, _ = tokenize.detect_encoding(buffer.readline)
        buffer.seek(0)
        lines = io.TextIOWrapper(buffer, encoding, line_buffering=True).readlines()
    except (SyntaxError, UnicodeDecodeError, LookupError):
        return None
    if not lines:
        return ["\n"]
    if not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    return lines
