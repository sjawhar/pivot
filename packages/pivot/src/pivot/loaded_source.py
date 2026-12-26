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

This module is the only owner of the current payload and its publication. `source_types` defines
the records it publishes, `source_compilation` prepares a compilation's final code and class
markers before they are recorded, `source_retirement` schedules and retires the runs and markers
in one attempt's roots, and `source_provenance` answers witness queries over one payload captured
here (`snapshot`).
"""

from __future__ import annotations

import _imp
import ast
import contextlib
import contextvars
import dataclasses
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
import sys
import threading
import time
import tokenize
import types
import warnings
import weakref
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol, cast

import cloudpickle
import immutables

# `fingerprint` imports this module; the cycle resolves through `sys.modules`. A local import
# would run inside the worker's import hook, which calls `record_modules`, and recurse.
from pivot import (
    depth_bound,
    fingerprint,
    gc_guard,
    import_origin,
    origin_processes,
    restored_load,
    restored_records,
    skip,
    source_compilation,
    source_provenance,
    source_retirement,
    source_types,
    view_finder,
)
from pivot.storage import run_writes

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Iterator, Mapping

    from pivot import state_dir as state_dir_mod
    from pivot.storage import lock


logger = logging.getLogger(__name__)


class _RawDictGet(Protocol):
    def __call__(self, mapping: dict[str, Any], key: str, default: object = None, /) -> Any: ...


_DICT_GET = cast("_RawDictGet", dict.get)
_DICT_VALUES = cast("Callable[[Any], Iterable[object]]", dict.values)
_DICT_ITEMS = cast("Callable[[Any], Iterable[tuple[object, object]]]", dict.items)
_TUPLE_ITER = cast("Callable[[Any], Iterator[object]]", tuple.__iter__)


class WorkerSpec(NamedTuple):
    """What a worker would import for a module name, predicted in this process without importing
    it (`worker_spec`): where it comes from (`origin`, `import_origin.of_spec`, which resolves a
    file; None when nothing would find it, `("unknown", why)` when a finder raised), and the file
    as the import would locate it, not resolved (`file`, `import_origin.file_of_spec`; None when
    nothing would find the module, a finder raised, or it would come from no file)."""

    origin: import_origin.Origin | None
    file: str | None


class KnownPath(NamedTuple):
    path: str


class KnownAbsent(NamedTuple):
    pass


class UnknownOrigin(NamedTuple):
    pass


type OriginRead = KnownPath | KnownAbsent | UnknownOrigin


class CacheEntry[T](NamedTuple):
    revision: source_types.Identity
    code: weakref.ReferenceType[types.CodeType] | None
    admission: str | None
    value: T


def cache_entry[T](
    obj: object,
    value: T,
    admission: str | None = None,
    *,
    revision: source_types.Identity | None = None,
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


@dataclasses.dataclass(slots=True, eq=False)
class _Publication:
    payload: source_types.Payload
    following: dict[None, _Publication] = dataclasses.field(default_factory=dict)


_state = _Publication(source_types.Payload())
_scopes: contextvars.ContextVar[tuple[source_types.Identity, ...]] = contextvars.ContextVar(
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


def snapshot() -> source_types.Payload:
    """The current payload, captured once for every read of one complete decision."""
    return _tail().payload


def _publish(base: _Publication, payload: source_types.Payload) -> bool:
    candidate = _Publication(payload)
    return base.following.setdefault(None, candidate) is candidate


@dataclasses.dataclass(slots=True)
class _Update:
    state: source_types.Payload
    candidate: source_types.Payload | None = None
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


def source_revision() -> source_types.Identity:
    """The revision of source authority, excluding pin and transport bookkeeping."""
    return snapshot().revision


def _mapping[K, V](value: dict[K, V]) -> Mapping[K, V]:
    return types.MappingProxyType(value)


def _authority(
    state: source_types.Payload,
    roots: source_retirement.EvidenceRoots | None = None,
    *,
    priority: tuple[tuple[source_types.SlotKey, ...], ...] = (),
    evidence_count: int = 0,
    history: immutables.Map[source_types.Identity, source_types.Owner] | None = None,
    owners: immutables.Map[int, source_types.Owner] | None = None,
    owner_refs: immutables.Map[int, weakref.ReferenceType[types.ModuleType]] | None = None,
    **changes: Any,
) -> source_types.Payload:
    """A new source-authority revision after its bounded share of retirement work, which
    `source_retirement.retire` sizes from `priority` and `evidence_count`, the weak references
    and markers a claim records.

    Retirement reads the owner records this revision publishes, so the payload is built once,
    after it, from those records, `changes` and the roots retirement left."""
    ownership = source_retirement.Ownership(
        state.history if history is None else history,
        state.owners if owners is None else owners,
        state.owner_refs if owner_refs is None else owner_refs,
    )
    work = source_retirement.evidence_roots(state) if roots is None else roots
    source_retirement.retire(work, ownership, priority, evidence_count)
    return source_retirement.with_roots(
        state,
        work,
        revision=source_types.Identity(),
        history=ownership.history,
        owners=ownership.owners,
        owner_refs=ownership.owner_refs,
        **changes,
    )


# The unreadable modules whose reason this process has logged (`check_stage`).
_warned = set[str]()


class _Confirmation(NamedTuple):
    """One confirmed origin, every filesystem observation made by its interpreter, and the
    generation of the run's writes it was made at (`run_writes.disk_writes`)."""

    origin: tuple[import_origin.Origin | None, bool]
    reads: tuple[tuple[str, str, object], ...]
    writes: int


# The worker path, changed entries and disk lookup choose a report; a changed file is keyed by
# its object's digest, not by where its interpreter reads the bytes (`restored_records
# .confirmation_key`). Its interpreter's observed reads must still answer as they did, and no
# write of the run may have come since, before that report can be reused (`_confirm`).
_confirmed = dict[
    tuple[
        str,
        tuple[str, ...],
        str,
        import_origin.Origin | None,
        tuple[tuple[str, str], ...],
    ],
    _Confirmation,
]()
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


@dataclasses.dataclass(slots=True)
class Confirmations:
    """Whether a worker-import check inside `confirmations` took a confirming interpreter's
    report (`_confirm`), kept or new."""

    reached: bool = False


_confirmations: contextvars.ContextVar[Confirmations | None] = contextvars.ContextVar(
    "loaded_source_confirmations", default=None
)


@contextlib.contextmanager
def confirmations() -> Iterator[Confirmations]:
    """Note whether a worker-import check inside the block took a confirming interpreter's
    report. That interpreter's own code can read any file, which nothing records, so a
    fingerprint whose check took one holds only at the generation of the run's writes read
    before it was computed (`registry.StageRegistry.ensure_fingerprint`)."""
    noted = Confirmations()
    token = _confirmations.set(noted)
    try:
        yield noted
    finally:
        _confirmations.reset(token)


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
# of boot as the wall clock read then, which gives the latest bound of the start
# (`_process_start_ns`); the smaller of it and the value now gives the earliest.
_WALL_AT_BOOT_ON_IMPORT_NS = (
    time.time_ns() - time.clock_gettime_ns(time.CLOCK_BOOTTIME) if sys.platform == "linux" else 0
)


_OVERLAP = "the same module object ran overlapping executions"
_FAILED_EXECUTION = "the module's loader execution failed"
# The C type of `functools.lru_cache` wrappers, read from an instance: it has no public name.
_LRU_CACHE_TYPE: type = type(functools.cache(len))
# The keys module creation sets in a namespace: `types.ModuleType(name)` sets `__name__`,
# `__doc__`, `__package__`, `__loader__` and `__spec__`, and `importlib.util.module_from_spec`
# adds `__file__`, `__cached__` and `__path__` (CPython 3.13's `_init_module_attrs`). Before a body
# runs, the import system and each of Pivot's loaders leave no other key
# (test_a_namespace_only_module_creation_filled_shows_no_earlier_run). Code that ran in the
# namespace, or wrote to the module, added any other key (`_shows_a_run`). A body can delete every
# key it added, so `execution` reads them only for an object one of Pivot's loaders created for
# the import it executes (`_created`).
_CREATION_KEYS = frozenset(
    {
        "__name__",
        "__doc__",
        "__package__",
        "__loader__",
        "__spec__",
        "__file__",
        "__cached__",
        "__path__",
    }
)

# The module objects Pivot's loaders created for an import (`note_created`), by `id`, until the
# first execution of each publishes its claim (`execution`). Every fresh import calls its loader's
# `create_module` before `exec_module`, and the note lasts from creation until that first
# execution, however long that is: the import system puts the object in `sys.modules` before
# `exec_module`, `importlib.util.LazyLoader` runs `exec_module` only at the first attribute
# access, and a caller that runs the body without Pivot's loader leaves the note in place until
# then. Code that runs in a noted object in that window and leaves no key in its namespace is not
# counted (`_shows_a_run`). `importlib.reload`, a direct `exec_module` of an existing object and
# an import by another loader before Pivot's recorder call no Pivot loader's `create_module`.
# Module code defeats this record only by calling Pivot's own `loaded_source.note_created` on
# purpose: a forged identity of the same kind as a class whose identity is forged, which Pivot
# does not defend against. An int key runs no code, a dead object drops out by itself, and each
# read compares the object with `is`, so a reused id cannot match.
_created = weakref.WeakValueDictionary[int, types.ModuleType]()


def note_created(module: types.ModuleType) -> None:
    """Note that one of Pivot's loaders created `module` for the import that executes it."""
    _created[id(module)] = module


def _created_for_import(module: types.ModuleType) -> bool:
    """Whether one of Pivot's loaders created this very object and no execution has claimed it."""
    return _created.get(id(module)) is module


def _execution(
    state: source_types.Payload, name: str
) -> tuple[source_types.Identity, source_types.Execution] | None:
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


def _owner_for(state: source_types.Payload, module: types.ModuleType) -> source_types.Owner:
    return source_provenance.resident_owner(state, module) or source_types.Owner(
        source_types.Identity()
    )


def _record_reexecuted_files(
    state: source_types.Payload, owner: source_types.Owner
) -> immutables.Map[str, frozenset[str]]:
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


def _shows_a_run(namespace: dict[str, Any]) -> bool:
    """Whether `namespace` holds a key module creation does not set (`_CREATION_KEYS`): `exec`
    adds `__builtins__`, a body adds the names it defines, so one that deletes `__builtins__`
    still shows its run, and only a write adds a key that is no exact string. `list` reads the
    keys once, in one C call that runs no code and neither hashes nor compares a key, so another
    thread cannot change the view the rule reads. The rule then looks up only exact strings, so
    no key's `__hash__` or `__eq__` runs."""
    return any(type(key) is not str or key not in _CREATION_KEYS for key in list(namespace))


@contextlib.contextmanager
def execution(
    module: types.ModuleType,
    loader: object,
    *,
    executor: bool,
    delegate_code: types.CodeType | None = None,
    delegation: source_types.Identity | None = None,
) -> Iterator[source_types.Identity]:
    """Reserve a loader invocation before source preparation can reenter it."""
    fresh = source_types.Identity()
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
            # accepted; for an object no Pivot loader created for this import, the run it may have
            # had, which its namespace need not show, since a body can delete every name it bound;
            # for an object one did create, code that wrote to its namespace before its body ran
            # (`_shows_a_run`).
            initial_execution = int(
                owner.executions == 0
                and (
                    owner.verified
                    or not _created_for_import(module)
                    or _shows_a_run(fingerprint.module_namespace(module))
                )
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
            invocation = source_types.Execution(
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
    if not borrowed:
        # The claim just published counts this execution, so no later one reads as fresh.
        _created.pop(id(module), None)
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


def _finish_execution(handle: source_types.Identity, *, failed: bool, retire: bool) -> None:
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


_compiler: contextvars.ContextVar[tuple[source_types.Identity, int] | None] = (
    contextvars.ContextVar("loaded_source_compiler", default=None)
)


@contextlib.contextmanager
def compiler(handle: source_types.Identity, loader: object) -> Iterator[None]:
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
        owners = immutables.Map[int, source_types.Owner](
            {key: history.get(value.identity, value) for key, value in state.owners.items()}
        )
        modules = state.by_module
        for name, module in state.objects.items():
            owner = owners.get(id(module))
            if owner is not None and owner.identity in abandoned and name in modules:
                modules = modules.set(
                    name, modules[name]._replace(data=None, digest=None, reason=_OVERLAP)
                )
        aliases = immutables.Map[str, source_types.Loaded](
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
            active=immutables.Map[source_types.Identity, source_types.Execution](continued),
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
    prepared: source_compilation.PreparedCode | None = None,
    recorder: bool = True,
) -> None:
    """Record this invocation's bytes and, when supplied, its final compiled code."""
    loaded = (
        prepared.loaded
        if prepared is not None
        else source_types.Loaded(
            filename,
            os.path.realpath(filename),
            module,
            data,
            source_compilation.digest_of(data),
        )
    )
    active = _execution(snapshot(), module)
    resident = active[1].module() if active is not None else sys.modules.get(module)
    _claim(
        loaded,
        resident if source_provenance.is_real_module(resident) else None,
        kind=_ClaimKind.RECORDER if recorder else _ClaimKind.COMPILATION,
        prepared=prepared,
    )


def record_loaded_module(
    module: types.ModuleType,
    data: bytes | None,
    reason: str | None = None,
    *,
    prepared: source_compilation.PreparedCode | None = None,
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
        else source_types.Loaded(
            filename,
            os.path.realpath(filename),
            name,
            data,
            None if data is None else source_compilation.digest_of(data),
            reason if data is None else None,
        )
    )
    _claim(loaded, module, kind=_ClaimKind.RECORDER, prepared=prepared)


# The reason `record_modules` gives a module the recorder loaded but has not recorded: one still
# executing, whose body imported a submodule. Its recorder records it when the execution ends.
_NO_SOURCE_RECORDED = "pivot's recorder loaded it but recorded no source for the code it ran"


class RecordMarker(NamedTuple):
    invocation: source_types.Identity | None
    claim: source_types.Identity | None


def record_marker(name: str) -> RecordMarker:
    """Capture this invocation's recorder boundary."""
    state = snapshot()
    invocation = _execution(state, name)
    return RecordMarker(None if invocation is None else invocation[0], state.claims.get(name))


def recorded_since(name: str, marker: RecordMarker) -> bool:
    """Whether a non-provisional recorder published since the marker."""
    state = snapshot()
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
    state = snapshot()
    seen_objects = state.objects
    ignored = list[tuple[str, types.ModuleType]]()
    for name in names:
        module = sys.modules.get(name)
        if seen_objects.get(name) is module:
            continue
        if not source_provenance.is_real_module(module) or not _needs_record(name, module, state):
            continue
        filename = _module_file(module) if fingerprint.is_user_code(module) else None
        if filename is None:
            ignored.append((name, module))
            continue
        path = os.path.realpath(filename)
        existing = state.by_module.get(name)
        if existing is not None and existing.path == path:
            _claim_object(name, module, transfer=existing)
            state = snapshot()
            seen_objects = state.objects
            continue
        discovery = sys.modules.get("pivot.discovery")
        loader = getattr(fingerprint.module_namespace(module).get("__spec__"), "loader", None)
        if not source_provenance.is_real_module(discovery) or (
            type(loader) is not fingerprint.module_namespace(discovery).get("_RecordingLoader")
        ):
            continue
        _claim(
            source_types.Loaded(filename, path, name, None, None, _NO_SOURCE_RECORDED),
            module,
            kind=_ClaimKind.PROVISIONAL,
        )
        state = snapshot()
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
    state = snapshot()
    seen_objects = state.objects
    ignored = list[tuple[str, types.ModuleType]]()
    started = _process_start_ns()
    for name in list(sys.modules):
        module = sys.modules.get(name)
        if seen_objects.get(name) is module:
            continue
        if not source_provenance.is_real_module(module) or not _needs_record(name, module, state):
            continue
        filename = _module_file(module) if fingerprint.is_user_code(module) else None
        if filename is None:
            ignored.append((name, module))
            continue
        data, code, why = _verified_source(module, filename, started)
        _claim(
            source_types.Loaded(
                filename,
                os.path.realpath(filename),
                name,
                data,
                None if data is None else source_compilation.digest_of(data),
                None if why is None else _unseen_reason(why),
            ),
            module,
            kind=_ClaimKind.FALLBACK,
            verified_code=code,
        )
        state = snapshot()
        seen_objects = state.objects
    if ignored:
        _claim_ignored_objects(ignored)


def _unseen_reason(why: str) -> str:
    """Why Pivot cannot trust a module no recorder saw compile, for `why`, and what to do."""
    cause = (
        "pivot did not see it compile (it was imported before pivot installed its recorder, by "
        + "sitecustomize, a .pth file or the program that runs pivot, or by a loader the "
        + "recorder does not wrap), and cannot show that its file holds the code it runs, "
        + f"because {why}"
    )
    if why in _RUN_AGAIN:
        # The recent edit is the cause, not where the module is imported: `why` says to run again.
        return cause
    return (
        cause
        + ". Fix: import it from the pipeline or from a stage instead, with no import hook that "
        + "loads it with its own loader"
    )


def prune() -> None:
    """Remove stale claims and dead evidence, rechecking ownership on every publication retry.
    The kept runs and markers get their indexes and retirement queue rebuilt in one candidate."""
    for change in _update():
        state = change.state
        stale = set[str]()
        for name, loaded in state.by_module.items():
            owner = state.objects.get(name)
            resident = sys.modules.get(name)
            filename = (
                _module_file(resident) if source_provenance.is_real_module(resident) else None
            )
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
        runs = dict[str, source_types.RunBucket]()
        code_ids = immutables.Map[int, None]().mutate()
        for path, bucket in state.runs.items():
            retained = dict[int, source_types.Run]()
            for serial, run in bucket.runs.items():
                codes = {key: ref for key, ref in run.codes.items() if ref() is not None}
                classes = {key: ref for key, ref in run.classes.items() if ref() is not None}
                owner = resident_owners.get(run.owner)
                if (
                    codes
                    or classes
                    or (owner is not None and source_provenance.class_lines(run, owner))
                ):
                    retained[serial] = run._replace(
                        codes=_mapping(codes),
                        classes=_mapping(classes),
                        refs=(*codes.values(), *classes.values()),
                    )
                    for code_id in codes:
                        code_ids[code_id] = None
            if retained:
                runs[path] = source_retirement.indexed_bucket(retained)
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
        work = source_retirement.rebuilt_roots(runs, code_ids.finish(), markers, state.serial)
        change.candidate = source_retirement.with_roots(
            dataclasses.replace(
                state,
                revision=source_types.Identity(),
                by_module=modules.finish(),
                objects=immutables.Map[str, types.ModuleType](objects),
                by_file=immutables.Map[str, source_types.Loaded](aliases),
                pins=immutables.Map[str, source_types.PinEntry](pins),
                owner_refs=immutables.Map[int, weakref.ReferenceType[types.ModuleType]](owner_refs),
                owners=immutables.Map[int, source_types.Owner](owners),
                history=immutables.Map[source_types.Identity, source_types.Owner](history),
                claims=claims.finish(),
                unseen=unseen.finish(),
                recent=immutables.Map[
                    source_types.Identity, tuple[tuple[source_types.SlotKey, ...], ...]
                ]({owner: groups for owner, groups in state.recent.items() if owner in history}),
            ),
            work,
        )
    _confirmed.clear()
    _confirmed_held.clear()


def note_held_modules(modules: Iterable[tuple[str, object]]) -> None:
    """Keep the modules `sys.modules` holds as an import session starts (`check_worker_imports`)."""
    global _held
    _held = {name: module for name, module in modules if source_provenance.is_real_module(module)}


def digest(file: str) -> str | None:
    """The xxhash64 digest of the content `file` had when this process loaded a module from it,
    or None if it recorded no source for it. `file` is a module's `__file__` or its resolved
    path."""
    loaded = snapshot().by_file.get(file)
    return None if loaded is None else loaded.digest


def file_record(file: str) -> str | None:
    """The bulk digest, empty for unreadable source, or None when no record exists."""
    loaded = snapshot().by_file.get(file)
    return None if loaded is None else loaded.digest or ""


def snapshot_files(module_names: Iterable[str]) -> frozenset[tuple[str, str]]:
    """Keep the trusted source identities of one pipeline's import session."""
    state = snapshot()
    return frozenset(
        (record.filename, record.digest)
        for name in module_names
        if (record := state.by_module.get(name)) is not None and record.digest is not None
    )


def user_sources() -> dict[str, tuple[str, str]]:
    """Each recorded user module's filename and digest of the bytes loaded for it."""
    return {
        name: (record.filename, record.digest)
        for name, record in snapshot().by_module.items()
        if record.digest is not None
    }


def _regular_file_bytes(filename: str, view: state_dir_mod.View) -> bytes:
    """The bytes of the regular file at ``filename`` as ``view`` reads the workspace, opened as
    ``View.open_regular`` opens one: never a FIFO, a socket or a device, whose read could wait
    without end.

    Raises:
        OSError: The file cannot be opened or read, or it is not a regular file.
    """
    with open(view.open_regular(filename), "rb") as source:
        return source.read()


def changed_on_disk(files: Iterable[tuple[str, str]], view: state_dir_mod.View) -> list[str]:
    """Compare every retained baseline with its file as ``view`` reads it, reading each distinct
    source file only once."""
    observed = dict[str, str | None]()
    changed = set[str]()
    for filename, baseline in files:
        if filename not in observed:
            try:
                observed[filename] = source_compilation.digest_of(
                    _regular_file_bytes(filename, view)
                )
            except OSError:
                observed[filename] = None
        if observed[filename] != baseline:
            changed.add(filename)
    return sorted(changed)


def changed_files(snapshot: frozenset[tuple[str, str]], view: state_dir_mod.View) -> list[str]:
    """Find files whose current fingerprint source differs from a loaded pipeline's, a file no
    record of this process holds read as ``view`` reads it."""
    changed = set[str]()
    for filename, original_digest in snapshot:
        current_digest = digest(filename)
        if current_digest is None:
            current_digest = digest(view.realpath(filename))
            if current_digest is None:
                with contextlib.suppress(OSError):
                    current_digest = source_compilation.digest_of(
                        _regular_file_bytes(filename, view)
                    )
        if current_digest != original_digest:
            changed.add(filename)
    return sorted(changed)


def digests() -> dict[str, str]:
    """Serialize one complete bulk source payload."""
    return dict(_digests(snapshot()))


def token() -> str:
    """The digest of one complete bulk source payload."""
    return _token_of(_digests(snapshot()))


def digests_for_workers() -> dict[str, str]:
    """Return records and remember the token of those exact initializer arguments."""
    records = _digests(snapshot())
    sent = _token_of(records)
    for change in _update():
        change.candidate = dataclasses.replace(change.state, sent_token=sent)
    return dict(records)


def _projected(
    state: source_types.Payload, selection: Mapping[str, source_provenance.SourceWitness]
) -> Mapping[str, str]:
    records = _digests(state)
    changed: dict[str, str] | None = None
    for name, witness in selection.items():
        text = source_provenance.witness_text(state, witness)
        if records.get(name) != text:
            if changed is None:
                changed = dict(records)
            changed[name] = text
    return records if changed is None else changed


def stage_records(
    manifest: Mapping[str, str] | None = None,
    selection: Mapping[str, source_provenance.SourceWitness] | None = None,
) -> tuple[str, dict[str, str] | None]:
    """Return the token of exactly the projected records a stage carries."""
    state = snapshot()
    records = _projected(state, {} if selection is None else selection)
    if manifest is not None and (unreadable := skip.unreadable_source_modules(manifest)):
        records = dict(records)
        for name in unreadable:
            text = records.get(name)
            if text is not None:
                path, digest, reason = _record_fields(text)
                if digest or not reason:
                    records[name] = source_provenance.record_text(
                        source_types.Loaded(
                            path, path, name, None, None, source_provenance.UNKNOWN_SOURCE
                        )
                    )
            else:
                records[name] = source_provenance.record_text(
                    source_types.Loaded("", "", name, None, None, source_provenance.UNKNOWN_SOURCE)
                )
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
    return snapshot().coordinator is not None


def coordinator_record(module_name: str) -> str | None:
    """Return a module's record in the worker's starting snapshot."""
    coordinator = snapshot().coordinator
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
            request is not None and _no_source_file(request, snapshot(), None)
        ):
            raise OSError(source_provenance.UNKNOWN_SOURCE)
        return inspect.getsource(target)
    if not source_provenance.witness_valid(snapshot(), witness) or witness.loaded.data is None:
        raise OSError(witness.loaded.reason or source_provenance.UNKNOWN_SOURCE)
    lines = _decoded_source_lines(witness.loaded.data)
    if lines is None:
        raise OSError("could not decode recorded source")
    _pin(witness.loaded, lines)
    if source_provenance.is_real_module(target):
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


def _declared_file_paths(
    state: source_types.Payload, paths: set[str], resolve: Callable[[str], str]
) -> set[str]:
    """Select loaded spellings and their captured origins without reverse-expanding aliases. A
    spelling no record names is taken at its resolution, as ``resolve`` gives it: where the
    caller reads the workspace (``os.path.realpath`` for the disk, a prediction's view for the
    disk as the run's earlier writes leave it)."""
    selected = set[str]()
    for path in paths:
        absolute = str(pathlib.Path(path).absolute())
        selected.update((path, absolute))
        record = state.by_file.get(path) or state.by_file.get(absolute)
        if record is None:
            resolved = resolve(path)
            selected.add(resolved)
            record = state.by_file.get(resolved)
        if record is not None:
            selected.add(record.path)
    return selected


def modules_from_files(paths: set[str], *, resolve: Callable[[str], str]) -> set[str]:
    """Return recorded module names selected directionally from declared file spellings, each
    resolved as ``resolve`` gives it (``_declared_file_paths``)."""
    state = snapshot()
    file_paths = _declared_file_paths(state, paths, resolve)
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


def modules_without_one_run(paths: set[str], *, resolve: Callable[[str], str]) -> set[str]:
    """Return declared-file refusals from current uncertainty and persistent repeat facts, each
    spelling resolved as ``resolve`` gives it (``_declared_file_paths``)."""
    state = snapshot()
    named = set[str]()
    file_paths = _declared_file_paths(state, paths, resolve)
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
    runs_by_module = dict[str, set[source_types.Identity]]()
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
        owners = list[source_types.Owner]()
        module = state.objects.get(name)
        if module is not None and state.by_module.get(name) is record:
            resident = source_provenance.resident_owner(state, module)
            if resident is not None:
                owners.append(resident)
        for identity in runs_by_module.get(name, ()):
            if (owner := state.history.get(identity)) is not None:
                owners.append(owner)
        if not owners or not all(_ran_once(owner) for owner in owners):
            named.add(name)
    return named


def _ran_once(owner: source_types.Owner) -> bool:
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
    state = snapshot()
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
    used = manifest_modules(manifest, outputs, known)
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
            if name not in _warned:
                _warn_unreadable(name, reason or _unrecorded_reason(name))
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
        elif own is not None and source_provenance.record_text(own) != wanted:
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
    which sees what `site`, a `sitecustomize`, a `usercustomize` or a `.pth` file imports at
    startup. It refuses only when that interpreter also places the module elsewhere, naming a
    module that interpreter's startup imports (`site.main()`) as such. The prediction searches a
    submodule in its package's spec's directories; that interpreter imports the package as a
    worker does, so an `__init__` that extends its `__path__` (`pkgutil.extend_path`) counts
    there. The first confirmation of a session (for one `sys.path` and working directory) also
    confirms every other held module the check's stores place elsewhere (`_held_suspects`), so a
    later check through the same changes takes its answers: a prediction starts an interpreter
    for that first check and for each later one whose suspects no kept confirmation answers (a
    check through other changes, or one of a module the first check's stores placed where it was
    held), and a run one for each check that follows a write of its own. A module nothing would
    find, or whose package's import or finder raised in that interpreter, is left alone: the
    worker's import fails loudly. A module whose confirmation ran a module through a loader whose
    reads Pivot cannot measure (`restored_load.Overlay.unmodelled`), or whose package's import
    there gave no answer (its process could not start, ended with no report, ran past its
    deadline, or had no time left to run), is placed by the prediction in this process, as where
    no interpreter confirms, in the run and in every prediction alike; so is every module where
    that interpreter gives no answer at all (`_confirm`'s failure), a platform limit it met or a
    read of a restored file it got no answer to among them (`view_finder.named_failure`). A
    module the session imported itself resolved on the worker's `sys.path`; one replaced in
    `sys.modules` during the session is not the program's any more. The program's `__main__` is
    never compared: a worker gets its functions by value.

    The prediction reads the stage's stores (`fingerprint.scope_foresee`). The confirming
    interpreter is given every change the run's earlier writes make, as they leave each path
    (`view_finder.overlay_records`, run by `restored_load`): it imports each package as a worker
    does after those writes, every file loader reading a file they change as they leave it, and
    `pkgutil.extend_path` reading the directories and `.pkg` files as they leave them. Any other
    file that code reads itself, outside the import system (an `__init__` that opens a data
    file), a prediction's interpreter reads as the disk stands before the run: an accepted
    exception (`docs/concepts/caching.md`, "The skip decision"). A confirmed executed-parent
    answer decides; when a loader note leaves it unmodelled, this process's spec-list lookup
    places the module instead. A worker's startup imports still win over every later path lookup.
    The filesystem facts the shared overlay consults during parent lookups and confirming imports
    are recorded as fingerprint evidence (`fingerprint.record_import_answer`) and kept with each
    confirmation, so a cached fingerprint is made again once a write changes a consulted entry
    or byte read, including the empty-overlay disk case. The files that interpreter's own code
    reads are not recorded, so neither a kept confirmation nor a cached fingerprint whose check
    took one (`confirmations`) is reused after a write of the run. A held namespace package
    whose portions those writes touch has the portions the run computes again after them
    (`view_finder.held_origin`).
    """
    held_modules = _held
    by_value = cloudpickle.list_registry_pickle_by_value()
    foresee = fingerprint.scope_foresee()
    suspects = dict[str, import_origin.Origin]()
    for name in sorted(fingerprint.by_name_modules(manifest, outputs)):
        held = _suspect_origin(
            name,
            held_modules,
            by_value,
            worker_origin,
            foresee,
            observe=fingerprint.record_import_answer,
        )
        if held is not None:
            suspects[name] = held
    if not suspects:
        return
    to_confirm = list(suspects)
    session_key = (tuple(sys.path), os.getcwd())
    if session_key not in _confirmed_held:
        _confirmed_held.add(session_key)
        to_confirm = sorted({*_held_suspects(held_modules, by_value, foresee), *to_confirm})
    with contextlib.ExitStack() as scratch:
        confirmed, failure = _confirm(
            to_confirm, view_finder.overlay_records(foresee, scratch), foresee
        )
    problems = list[str]()
    unmodelled = False
    started = False
    for name, held in suspects.items():
        unconfirmed: import_origin.Origin | None = None
        at_start = False
        if failure is not None:
            worker = worker_origin(name)
        else:
            worker, at_start = confirmed[name]
            if worker is not None and worker[0] in ("unmodelled", "unanswered"):
                unconfirmed, worker = worker, worker_origin(name)
            elif worker is not None and worker[0] == "unknown":
                continue
        if worker is None or worker == held:
            continue
        placed = (
            f"module '{name}' is {import_origin.describe(held)} in this process, but a worker's "
            + "interpreter imports it at startup (a `.pth` file, `sitecustomize` or "
            + f"`usercustomize`) from {import_origin.describe(worker)}, as the files stand once "
            + "the run's earlier writes ran; where an earlier stage's output changes which file "
            + "startup imports, the module a worker holds depends on when its process started"
            if at_start
            else f"module '{name}' is {import_origin.describe(held)} in this process, but a "
            + f"worker would import {import_origin.describe(worker)}"
        )
        problems.append(
            placed
            + ("" if unconfirmed is None else f" (Pivot could not confirm this: {unconfirmed[1]})")
        )
        unmodelled = unmodelled or (unconfirmed is not None and unconfirmed[0] == "unmodelled")
        started = started or at_start
    if not problems:
        return
    checked = (
        "Pivot started an interpreter as it starts a worker to confirm this"
        if failure is None
        else "Pivot got no answer from the interpreter it starts as it starts a worker to confirm "
        + f"this ({failure})"
    )
    loader_fix = (
        "load the module each note above names through one of Python's own file loaders, "
        + "instead of the loader named in that note, so Pivot can confirm the worker's import; or "
        if unmodelled
        else ""
    )
    startup_fix = (
        "keep the module that interpreter startup imports out of every stage's output, or stop "
        + "importing it at startup; or "
        if started
        else ""
    )
    fingerprint.refuse(
        "; ".join(problems)
        + f". The stage would run code its fingerprint does not describe ({checked}). Fix: "
        + loader_fix
        + startup_fix
        + "rename one of the two modules; or, when this program imported its own module of that "
        + "name before it ran Pivot, run Pivot in a new process (the `pivot` command)."
    )


def _suspect_origin(
    name: str,
    held_modules: Mapping[str, types.ModuleType],
    by_value: set[str],
    origin_of: Callable[[str], import_origin.Origin | None],
    foresee: lock.ForeseenStores | None,
    *,
    observe: Callable[[str, str, object], None] | None = None,
) -> import_origin.Origin | None:
    """The held module's origin through `foresee` (`view_finder.held_origin`), each filesystem
    fact its lookup reads given to `observe`, when `origin_of` places the module a worker imports
    elsewhere; None when the module is not compared, or a worker would import the same one."""
    module = sys.modules.get(name)
    if (
        name == "__main__"
        or not source_provenance.is_real_module(module)
        or held_modules.get(name) is not module
        or pickled_by_value(name, by_value)
    ):
        return None
    held = view_finder.held_origin(module, foresee, observe=observe)
    return None if origin_of(name) in (None, held) else held


def _held_suspects(
    held_modules: Mapping[str, types.ModuleType],
    by_value: set[str],
    foresee: lock.ForeseenStores | None,
) -> dict[str, import_origin.Origin]:
    """Every held module the check's stores `foresee` place elsewhere (`_suspect_origin`), by
    name: what one confirmation checks for every stage of a session. A submodule of a top-level
    module the prediction places where it is resolves in the same directories, so only the
    submodules of a suspect top-level module, or of one the program does not hold, are predicted.
    This only prepares the confirmations the stages' own checks read, each kept under the place
    the check's stores give the module (`_confirm`), so a module whose origin cannot be read is
    left to them; no answer rests on this scan, and it records no read."""
    origin_of = functools.partial(_found_origin, foresee)
    by_top = dict[str, list[str]]()
    for name in held_modules:
        by_top.setdefault(name.partition(".")[0], []).append(name)
    suspects = dict[str, import_origin.Origin]()
    for top, names in by_top.items():
        try:
            if (
                top in held_modules
                and _suspect_origin(top, held_modules, by_value, origin_of, foresee) is None
            ):
                continue
            for name in names:
                if (
                    held := _suspect_origin(name, held_modules, by_value, origin_of, foresee)
                ) is not None:
                    suspects[name] = held
        except Exception as error:  # noqa: BLE001 - a module's own attributes can raise; see above
            depth_bound.reached_if(error)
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
    process started in, and every other entry as it stands, a relative one too
    (`loky.backend.spawn.get_preparation_data`; the worker starts in this working directory),
    so a path hook keyed on an entry's exact text (setuptools' editable namespace finder's
    placeholder) takes it in the worker; without the entries that are not `str`, which
    `PathFinder` skips."""
    # Typed `list[str]`, but a program can put any object in `sys.path` (a `pathlib.Path`).
    return worker_path_of(cast("Iterable[object]", sys.path))


def worker_path_of(entries: Iterable[object]) -> list[str]:
    """`worker_path` of the `sys.path` entries `entries`, a copy the caller took once."""
    # Typeshed does not declare `ORIGINAL_DIR`; loky reads the same attribute.
    start_dir = cast("str", vars(multiprocessing.process)["ORIGINAL_DIR"])
    return [entry or start_dir for entry in entries if isinstance(entry, str)]


def worker_origin(name: str) -> import_origin.Origin | None:
    """Where a worker would import module `name` from (`worker_spec`)."""
    return worker_spec(name).origin


def worker_spec(name: str) -> WorkerSpec:
    """What a worker would import for module `name` and from which file, predicted in this
    process without importing it, where the stage being fingerprinted reads the workspace
    (`find_worker_spec` through `fingerprint.scope_view`), found once per fingerprint pass and
    recorded as a workspace read of the fingerprint (`fingerprint.located`)."""
    return fingerprint.located(("worker", name))


def _found_origin(foresee: lock.ForeseenStores | None, name: str) -> import_origin.Origin | None:
    """Where a worker would import module `name` from, read through `foresee`
    (`find_worker_spec`) and recorded as no read of a fingerprint."""
    return find_worker_spec(name, foresee).origin


def find_worker_spec(
    name: str,
    foresee: lock.ForeseenStores | None,
    *,
    observe: Callable[[str, str, object], None] | None = None,
) -> WorkerSpec:
    """What a worker would import for module `name` and from which file, predicted in this
    process without importing it (`import_origin.find_spec` on `worker_path()`), every finder
    reading through `foresee`, including restored archives and origin-path resolution through
    the shared overlay. Each package is searched in its spec's directories.

    `observe` is given each fact the lookup reads where it reads it: the worker path, each
    import fact of the overlay and each of this process's import system
    (`view_finder._LookupFacts`), and `sys.meta_path` and `sys.path_hooks` again as it ends; and
    `("unmodelled", ...)` where it asks or makes a finder, hook or loader as it is or meets an
    error, so its answer is the same wherever those facts answer as they did, unless it is
    unmodelled. The pool's `sys.path` at its spawn, `.pth` files and editable finders' modules
    are what a worker's own startup reads: this lookup reads none of them, so none is its fact."""
    path = worker_path()
    if observe is not None:
        observe("worker-path", "", tuple(path))
    try:
        spec = view_finder.find_spec(name, path, foresee, observe=observe)
    except Exception as exc:  # noqa: BLE001 - a finder's error leaves the origin unknown
        depth_bound.reached_if(exc)
        found = WorkerSpec(("unknown", f"{type(exc).__name__}: {exc}"), None)
        if observe is not None:
            observe("unmodelled", "error", True)
    else:
        if spec is None:
            found = WorkerSpec(None, None)
        else:
            resolver = view_finder.overlay(foresee, observe=observe)
            found = WorkerSpec(
                import_origin.of_spec(spec, realpath=resolver.realpath),
                import_origin.file_of_spec(spec),
            )
    if observe is not None:
        view_finder.observe_tables(observe)
    return found


# A new interpreter started as a loky worker starts (`python -m loky.backend.popen_loky_posix`,
# in a worker's environment, `view_finder.worker_environment`, and this process's working
# directory), but without site's startup (`-S`) or `PYTHONPATH`, which its report runs and puts
# back through the shared lookup (`import_origin.report_worker_origins`): it imports what that
# module imports before `prepare()` gives it the worker's `sys.path`, then reports from
# `import_origin`. The process supervision it imports each package apart with, the shared
# lookup, its record codec, path walk and archive reader are loaded by file before the report's
# startup snapshot, so none imports pivot. The report goes to its own file descriptor in
# `sys.argv[3]`, since startup code may write to stdout.
_CONFIRM_PROGRAM = (
    view_finder.RUN_FILE
    + """\
# Loaded first, by a read that imports nothing: it takes the program's own search path entry off
# the path while the program loads its other helpers, whose imports a file there (a restored
# `types.py`) would replace; site's startup puts it back (`restored_load.run_site`).
restored = run_file("_pivot_restored_load", sys.argv[4])
first = restored.start_path_off()
# Before the helpers' imports, as a normal start imports these before anything else: the modules
# whose code is startup's are those it leaves and those startup loads (`Overlay.run_startup`).
start_held = restored.start_imports()
import importlib.util

def loaded(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

processes = loaded("_pivot_origin_processes", sys.argv[1])
origins = loaded("_pivot_import_origin", sys.argv[2])
records = loaded("_pivot_restored_records", sys.argv[5])
walk = loaded("_pivot_path_walk", sys.argv[6])
archive = loaded("_pivot_restored_archive", sys.argv[7])
origins.report_worker_origins(
    int(sys.argv[3]),
    restored,
    records,
    walk,
    archive,
    processes,
    ("argparse", "loky.backend.popen_loky_posix"),
    first,
    start_held,
)
"""
)


def _confirm(
    names: list[str], changes: view_finder.OverlayRecords, foresee: lock.ForeseenStores | None
) -> tuple[dict[str, tuple[import_origin.Origin | None, bool]], str | None]:
    """Confirm `names` in a worker-started interpreter reading the run's earlier writes as
    `changes` gives them (those of `foresee`, the stores the check reads: a prediction's view, or
    None, the disk, for the run), through the shared overlay. A kept report is reusable only
    while the place this process finds each module through `foresee` is the same, and every
    entry and byte read that interpreter actually made still answers as it did, and only at the
    generation of the run's writes it was made at: a write can change a file the interpreter's
    own code read, which nothing records. A name whose package's import gave no report, or did
    not run, is not kept: no read vouches for its answer, so the next check asks again. A
    prediction makes no write; the changes its view gives the interpreter choose its report.
    Those answers also become fingerprint evidence, on a cache hit and miss alike, including when
    `changes` holds none. The enclosing `confirmations` notes the call."""
    if (noted := _confirmations.get()) is not None:
        noted.reached = True
    path = worker_path()
    cwd = os.getcwd()
    # Read before the interpreter starts: a write made while it runs ends the report's reuse.
    writes = run_writes.disk_writes()
    reports = dict[str, tuple[import_origin.Origin | None, bool]]()
    given = tuple(
        sorted(
            (path, restored_records.confirmation_key(value))
            for path, value in changes.records.items()
        )
    )
    keys = {
        name: (name, tuple(path), cwd, find_worker_spec(name, foresee).origin, given)
        for name in names
    }
    missing = list[str]()
    for name in names:
        cached = _confirmed.get(keys[name])
        if (
            cached is not None
            and cached.writes == writes
            and all(
                fingerprint.import_read(op, found) == answer for op, found, answer in cached.reads
            )
        ):
            reports[name] = cached.origin
        else:
            missing.append(name)
    if not missing:
        return reports, None
    # A limit the interpreter met is named whether or not it exited cleanly: its per-name
    # handler reports the import the limit failed as an unknown origin.
    environ = view_finder.worker_environment(os.environ)
    values, failure = view_finder.overlay_child(
        [
            sys.executable,
            "-S",
            "-c",
            _CONFIRM_PROGRAM,
            origin_processes.__file__,
            import_origin.__file__,
        ],
        changes,
        [
            str(len(missing)),
            *missing,
            *import_origin.deadline_fields(view_finder.CHILD_TIMEOUT_S),
            *import_origin.environment_fields(environ),
        ],
        path,
        env=environ,
        relays=True,
    )
    if values is None:
        return {}, failure
    try:
        reported = cast("dict[str, tuple[import_origin.Origin | None, bool]]", values["origins"])
        observed = cast("tuple[tuple[str, str, object], ...]", values["observed"])
        conflicts = cast("tuple[tuple[str, str], ...]", values["conflicts"])
    except KeyError as exc:
        return {}, f"unreadable report: {exc}"
    observed, changed = _disk_bytes(observed, foresee)
    conflicts = (*conflicts, *changed)
    for op, found, answer in observed:
        fingerprint.record_import_answer(op, found, answer)
    if conflicts:
        fingerprint.invalidate_import_reads(conflicts)
    reads = tuple(
        (op, found, fingerprint.import_answer(op, answer)) for op, found, answer in observed
    )
    for name in missing:
        origin = reported.get(name, (None, False))
        if not conflicts and not _unanswered(origin[0]):
            _confirmed[keys[name]] = _Confirmation(origin, reads, writes)
        reports[name] = origin
    return reports, None


def _unanswered(origin: import_origin.Origin | None) -> bool:
    """Whether `origin` is a confirmation's where its interpreter's import of the module's
    package gave no answer (`import_origin.report_worker_origins`): nothing it read vouches for
    it, so it is not kept, and this process's lookup places the module."""
    return origin is not None and origin[0] == "unanswered"


def _disk_bytes(
    observed: tuple[tuple[str, str, object], ...], foresee: lock.ForeseenStores | None
) -> tuple[tuple[tuple[str, str, object], ...], tuple[tuple[str, str], ...]]:
    """The confirming interpreter's facts `observed`, each read of the disk's bytes it reports by
    their hash (`restored_load.read_answer`) given the bytes this process reads there again
    through `foresee`, where they hash alike; and each read whose bytes differ now, or that the
    run's writes change (the view answers its restored object, not bytes), which those facts
    cannot vouch for."""
    reads = view_finder.overlay(foresee)
    answers = list[tuple[str, str, object]]()
    changed = list[tuple[str, str]]()
    for op, found, answer in observed:
        value: object = answer
        if (
            op == "bytes"
            and isinstance(answer, tuple)
            and cast("tuple[object, ...]", answer)[:1] == ("read",)
        ):
            value = reads.fact(op, found)
            if not isinstance(value, bytes) or restored_load.read_answer(value) != answer:
                changed.append((op, found))
                continue
        answers.append((op, found, value))
    return tuple(answers), tuple(changed)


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


def _unrecorded_reason(name: str) -> str:
    """Why Pivot cannot trust the code of module `name` when no record holds it: why its file
    cannot be shown to hold the code it runs (`_verified_source`), as for a module no recorder saw
    compile, else that nothing recorded it."""
    module = sys.modules.get(name)
    if not source_provenance.is_real_module(module):
        return source_provenance.UNKNOWN_SOURCE
    filename = _module_file(module)
    why = None if filename is None else _verified_source(module, filename, _process_start_ns())[2]
    return source_provenance.UNKNOWN_SOURCE if why is None else _unseen_reason(why)


def manifest_modules(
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


def _needs_record(name: str, module: types.ModuleType, state: source_types.Payload) -> bool:
    if not source_provenance.is_real_module(module) or state.objects.get(name) is module:
        return False
    discovery = sys.modules.get("pivot.discovery")
    namespace = fingerprint.module_namespace(module)
    loader = getattr(namespace.get("__spec__"), "loader", None)
    # _ProjectSourceLoader.get_code records compiled bytes before returning code for exec.
    # exec installs __builtins__ before the body runs (module_from_spec lacks it on Python
    # 3.13.5); see test_only_an_unexecuted_exact_pivot_source_loader_is_deferred.
    return not (
        source_provenance.is_real_module(discovery)
        and type(loader) is fingerprint.module_namespace(discovery).get("_ProjectSourceLoader")
        and "__builtins__" not in namespace
    )


def _claim_ignored_objects(ignored: list[tuple[str, types.ModuleType]]) -> None:
    """Remember ignored residents without granting source authority or allocating owners."""
    for change in _update():
        state = change.state
        objects = state.objects
        replaced = dict[str, source_types.Loaded]()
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


def _claim_object(name: str, module: types.ModuleType, *, transfer: source_types.Loaded) -> None:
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
        # Repeated-run refusals need the captured filename, its absolute spelling and resolved path.
        owner = owner._replace(
            files=owner.files
            | {transfer.filename, str(pathlib.Path(transfer.filename).absolute()), transfer.path},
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


# The code objects and classes one run records, each by identity.
type _CodesAndClasses = tuple[
    Mapping[int, weakref.ReferenceType[types.CodeType]],
    Mapping[int, weakref.ReferenceType[type]],
]


# Code objects by first line and qualified name (`_compiled_codes`).
type _CompiledCodes = Mapping[tuple[int, str], list[types.CodeType]]


def _compiled_codes(code: types.CodeType) -> _CompiledCodes:
    """`code` and every code object nested in its constants, by first line and qualified name."""
    table = dict[tuple[int, str], list[types.CodeType]]()
    for current in source_compilation.nested_codes(code):
        table.setdefault((current.co_firstlineno, current.co_qualname), []).append(current)
    return table


def _compiled_from(code: types.CodeType, compiled: _CompiledCodes | None) -> bool:
    """Whether a run records `code`: any code when the run verified no bytes (`compiled` is None),
    else only code equal to code those bytes compile to with the same first line and qualified
    name. CPython's code equality compares de-specialized bytecode, constants (nested code
    included), names and line table."""
    if compiled is None:
        return True
    candidates = compiled.get((code.co_firstlineno, code.co_qualname), ())
    return any(code == candidate for candidate in candidates)


# The parameters of each function definition in a run's verified bytes, by the first line CPython
# gives the function's code and its name (`_parsed_source`).
type _Definitions = Mapping[tuple[int, str], ast.arguments]

_NO_DEFINITIONS: _Definitions = types.MappingProxyType({})

# `warnings.catch_warnings` saves the process's warning filters and puts them back after: of two
# threads inside it at once, the one that ends last can put back filters that hold the other's
# ignore-all filter, which then loses a user thread's warnings.
_IGNORING_WARNINGS = threading.Lock()


@contextlib.contextmanager
def _syntax_warnings_ignored() -> Iterator[None]:
    """Warnings ignored in the block, which compiles or parses a module's bytes: it must not repeat
    the module's SyntaxWarnings, which its import showed. One thread at a time
    (`_IGNORING_WARNINGS`)."""
    with _IGNORING_WARNINGS, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


@functools.lru_cache(maxsize=16)
def _parsed_source(data: bytes) -> tuple[_Definitions, frozenset[int]]:
    """The parameters of each `def` in `data`, a run's bytes, by its code's first line
    (`_first_line`) and its name, and the first lines of its classes; neither when the bytes do
    not parse. Kept by the bytes: a module no recorder saw compile is claimed again, with the
    same bytes, at each discovery (`record_unseen_modules`)."""
    with _syntax_warnings_ignored():
        try:
            tree = ast.parse(data)
        except (SyntaxError, ValueError, UnicodeDecodeError):
            return _NO_DEFINITIONS, frozenset()
    table = dict[tuple[int, str], ast.arguments]()
    class_lines = set[int]()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            table[(_first_line(node), node.name)] = node.args
        elif isinstance(node, ast.ClassDef):
            class_lines.add(_first_line(node))
    return types.MappingProxyType(table), frozenset(class_lines)


def _first_line(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> int:
    """The first line CPython gives the code of `node`, a `def` or a class: its first decorator's
    line when it has decorators, else its own line."""
    return node.decorator_list[0].lineno if node.decorator_list else node.lineno


def _defaults_match(function: types.FunctionType, definitions: _Definitions) -> bool:
    """Whether `function`, whose code is code of a run's verified bytes, carries the defaults its
    `def` in those bytes gives (`definitions`). A `def` computes its defaults in the enclosing
    code, so equal code says nothing of them. So the same parameters must have defaults as in the
    `def`, and each default it writes as a literal must match that literal (`_default_matches`,
    by the rule in `_matches_literal`). That rule does not check the items of a list, a dict or a
    set: such a check would make a preloaded module's own memo or registry function unreadable,
    and a list, dict or set default of an unreadable function makes its stage fail. The
    fingerprint records a literal default whose live value differs
    (`fingerprint._process_default_values`), so such a default from other text, or one the module
    filled before Pivot recorded its file, still changes the manifest. The fingerprint reads a
    lambda's defaults, and a default written as any other expression, from the live function, so
    those pass. A function with no `def` in the bytes passes only with no defaults. Raw tuple and
    dict methods read the defaults, so no method of a subclass runs."""
    code = function.__code__
    if code.co_name == "<lambda>":
        return True
    defaults = function.__defaults__
    kwdefaults = function.__kwdefaults__
    positional = () if defaults is None else tuple(_TUPLE_ITER(defaults))
    keyword = dict[str, object]()
    if kwdefaults is not None:
        for name, value in _DICT_ITEMS(kwdefaults):
            if type(name) is not str:
                return False
            keyword[name] = value
    arguments = definitions.get((code.co_firstlineno, code.co_name))
    if arguments is None:
        return not positional and not keyword
    if len(positional) != len(arguments.defaults):
        return False
    expressions = {
        argument.arg: default
        for argument, default in zip(arguments.kwonlyargs, arguments.kw_defaults, strict=True)
        if default is not None
    }
    if keyword.keys() != expressions.keys():
        return False
    return all(map(_default_matches, positional, arguments.defaults)) and all(
        _default_matches(keyword[name], expression) for name, expression in expressions.items()
    )


def _default_matches(value: object, expression: ast.expr) -> bool:
    """Whether `value` may be the default a `def` writes as `expression`: any value when
    `ast.literal_eval` finds no literal in the expression, else only a value that matches that
    literal (`_matches_literal`). A literal this process lacks the memory or the stack to evaluate
    here is not trusted, since the fingerprint may still take it as a literal."""
    try:
        with gc_guard.pause_gc():
            literal = ast.literal_eval(expression)
    except (ValueError, TypeError, SyntaxError):
        return True
    except MemoryError:
        return False
    except RecursionError:
        depth_bound.reached()
        return False
    with gc_guard.pause_gc():
        return _matches_literal(value, literal)


def _matches_literal(value: object, literal: object) -> bool:
    """Whether `value` matches `literal`, a value `ast.literal_eval` gives: a list, a dict or a
    set by its exact type alone; a tuple by its exact type, its length and each item by this same
    rule; any other literal by value and exact type (`fingerprint.equals_literal`). Each type is
    compared with `is` before anything of `value` is read, and a tuple's items are read with the
    raw tuple method, so no code of a subclass runs. The recursion follows `literal`, whose depth
    its source bounds."""
    kind = type(literal)
    if kind is list or kind is dict or kind is set:
        return type(value) is kind
    if kind is tuple:
        items = cast("tuple[object, ...]", value)
        expected = cast("tuple[object, ...]", literal)
        return (
            type(value) is tuple
            and len(items) == len(expected)
            and all(map(_matches_literal, _TUPLE_ITER(items), expected))
        )
    return fingerprint.equals_literal(value, literal)


def _declarations(
    module: types.ModuleType | None,
    verified_code: types.CodeType | None,
    definitions: _Definitions,
) -> _CodesAndClasses:
    """The code objects and classes `module`'s namespace declares. With `verified_code`, the code
    the run's bytes compile to (None when the claim verifies none), a raw code object counts only
    when it is code of those bytes (`_compiled_from`), and a function of the namespace only when
    it is also given the defaults its `def` in those bytes gives (`_defaults_match`, over
    `definitions`, the bytes' `def`s, read only with `verified_code`): a function compiled from
    other text under the same file and first line, or with other defaults, is not."""
    codes = dict[int, weakref.ReferenceType[types.CodeType]]()
    classes = dict[int, weakref.ReferenceType[type]]()
    if module is None:
        return _mapping(codes), _mapping(classes)
    namespace = fingerprint.module_namespace(module)
    compiled = None if verified_code is None else _compiled_codes(verified_code)
    pending: list[object] = list(_DICT_VALUES(namespace))
    seen = set[int]()
    # Visit the complete finite graph: unrelated data must not hide later declarations.
    while pending:
        value = pending.pop()
        if fingerprint.is_source_free_scalar(value) or id(value) in seen:
            continue
        seen.add(id(value))
        if type(value) is types.FunctionType:
            if (
                value.__globals__ is namespace
                and _compiled_from(value.__code__, compiled)
                and (compiled is None or _defaults_match(value, definitions))
            ):
                codes.update(source_compilation.code_refs(value.__code__))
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
            if _compiled_from(value, compiled):
                codes.update(source_compilation.code_refs(value))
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


def _claim(
    loaded: source_types.Loaded,
    module: types.ModuleType | None,
    *,
    kind: _ClaimKind,
    prepared: source_compilation.PreparedCode | None = None,
    verified_code: types.CodeType | None = None,
) -> bool:
    """Prepare and publish a complete claim, rebasing after callbacks or another writer. A claim
    that verifies bytes gives `verified_code`, the code they compile to, which with the bytes'
    `def`s selects the namespace's functions its run records (`_declarations`)."""
    name = loaded.module
    policy = _CLAIM_POLICIES[kind]
    assert verified_code is not None or not policy.verifies or loaded.data is None
    # The class lines and the definitions whose defaults `_declarations` checks both come from the
    # bytes, parsed before the publication retries.
    definitions, parsed_lines = _NO_DEFINITIONS, frozenset[int]()
    if loaded.data is not None and (policy.verifies or verified_code is not None):
        definitions, parsed_lines = _parsed_source(loaded.data)
    declarations = (
        _declarations(module, verified_code, definitions)
        if prepared is None and loaded.data is not None
        else None
    )
    class_lines = parsed_lines if policy.verifies else frozenset[int]()
    claim = source_types.Identity()
    new_origins = {loaded.filename, loaded.path, os.path.abspath(loaded.filename)}
    recorded_files = {loaded.filename, str(pathlib.Path(loaded.filename).absolute()), loaded.path}
    run_files = tuple(dict.fromkeys((loaded.filename, loaded.path)))
    # One run records a prepared compilation's final code and class markers, or the declarations
    # of the module's namespace. It is built once the retry selects its owner.
    evidence: _CodesAndClasses | None = declarations
    run_loaded = loaded
    run_lines = class_lines
    shared_lines = frozenset[int]()
    initial = policy.verifies
    code: types.CodeType | None = None
    if prepared is not None:
        evidence = (prepared.codes, _mapping(dict[int, weakref.ReferenceType[type]]()))
        run_loaded = prepared.loaded
        run_lines = frozenset(item.original for item in prepared.markers)
        shared_lines = prepared.shared_lines
        initial = False
        code = prepared.code
    run_codes: Mapping[int, weakref.ReferenceType[types.CodeType]] = source_types.empty_map()
    run_classes: Mapping[int, weakref.ReferenceType[type]] = source_types.empty_map()
    if evidence is not None:
        run_codes, run_classes = evidence
    refs: source_types.Evidence = (*run_codes.values(), *run_classes.values())
    evidence_count = len(refs) + (0 if prepared is None else len(prepared.markers))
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
            owner = (
                _owner_for(state, module)
                if module is not None
                else source_types.Owner(source_types.Identity())
            )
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
        roots = source_retirement.evidence_roots(state)
        added: tuple[source_types.SlotKey, ...] = ()
        if evidence is not None and (prepared is not None or owner.executions <= 1):
            run = source_types.Run(
                run_loaded,
                owner.identity,
                run_codes,
                run_classes,
                initial=initial,
                namespace_id=None if module is None else id(fingerprint.module_namespace(module)),
                lines=run_lines,
                shared_lines=shared_lines,
                refs=refs,
                root=None if code is None else id(code),
            )
            added = source_retirement.append_run(roots, run, run_files, code)
            if prepared is not None:
                added += source_retirement.register_markers(roots, prepared, owner.identity)
        # Escaped code can outlive its module's name; never overwrite the replacement's claim.
        if policy.writes_bulk and (
            module is None or resident is module or not source_provenance.is_real_module(resident)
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
        change.candidate = _authority(
            state, roots, priority=priority, evidence_count=evidence_count, **updates
        )
    return True


_bulk_cache: tuple[Mapping[str, source_types.Loaded], Mapping[str, str]] | None = None
_bulk_token_cache: tuple[Mapping[str, str], str] | None = None


def _digests(state: source_types.Payload) -> Mapping[str, str]:
    global _bulk_cache
    cached = _bulk_cache
    if cached is not None and cached[0] is state.by_module:
        return cached[1]
    records = _mapping(
        {name: source_provenance.record_text(loaded) for name, loaded in state.by_module.items()}
    )
    _bulk_cache = state.by_module, records
    return records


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


def _source_request(subject: object, *, follow_wrapped: bool) -> source_provenance.SourceRequest:
    subject = source_target(subject, follow_wrapped=follow_wrapped)
    if type(subject) is types.FunctionType:
        return source_provenance.SourceRequest(subject.__code__, subject.__globals__)
    if type(subject) is types.CodeType:
        return source_provenance.SourceRequest(subject, None)
    raise TypeError("object has no Python code")


def has_module_origin(filename: str) -> bool:
    """Whether a recorded or resident module names this locator, without authorizing its text."""
    return _has_module_origin(filename, snapshot(), None)


def _has_module_origin(
    filename: str, state: source_types.Payload, modules: Mapping[str, object] | None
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
    request: source_provenance.SourceRequest,
    state: source_types.Payload,
    modules: Mapping[str, object] | None,
    *,
    origin: OriginRead | None = None,
) -> bool:
    """Whether `request`'s code has no file and no module: nothing stands at its file name where
    the stage reads the workspace (`fingerprint.located`, so a prediction reads a file the run's
    restore leaves, as the run does after it), and no recorded or resident module names it. The
    read comes first: inside a pass it is a memo hit, far cheaper than the search of every
    resident module `_has_module_origin` makes."""
    if request.namespace is None:
        return False
    if origin is None:
        origin = _origin_from_namespace(request.namespace)
    if isinstance(origin, UnknownOrigin):
        return False
    filename = request.code.co_filename
    if fingerprint.located(("stands", filename)):
        return False
    return not _has_module_origin(filename, state, modules)


def source_witness(
    obj: object, *, request: source_provenance.SourceRequest | None = None
) -> source_provenance.SourceWitness | None:
    """Select code identity and actual globals before considering a source locator."""
    return _source_witness(obj, request=request)[0]


def observe_source(obj: object) -> source_provenance.SourceObservation:
    """Read one source decision and its weak check without repeating source-free admission."""
    witness, admission = _source_witness(obj)
    check = source_check(obj, witness, admission=admission)
    token = (
        check.token
        if check is not None
        else (validation_token(obj, witness) if admission is None else admission)
    )
    return source_provenance.SourceObservation(witness, check, token)


def _source_witness(
    obj: object, *, request: source_provenance.SourceRequest | None = None
) -> tuple[source_provenance.SourceWitness | None, str | None]:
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
    state = snapshot()
    if issubclass(type(obj), type):
        return _class_source_witness(cast("type", obj), state), None
    if source_provenance.is_real_module(obj):
        module_name = _DICT_GET(fingerprint.module_namespace(obj), "__name__")
        loaded = state.by_module.get(module_name) if type(module_name) is str else None
        return (None if loaded is None else source_provenance.SourceWitness(loaded, None)), None
    request = request if request is not None else _source_request(obj, follow_wrapped=False)
    witness = source_provenance.code_witness(state, request)
    if witness is not None:
        return witness, None
    filename = request.code.co_filename
    raw_name = None if request.namespace is None else _DICT_GET(request.namespace, "__name__")
    name = raw_name if type(raw_name) is str else "<unknown>"
    candidate = sys.modules.get(raw_name) if type(raw_name) is str else None
    modules: dict[str, object] | None = None
    if (
        source_provenance.is_real_module(candidate)
        and fingerprint.module_namespace(candidate) is request.namespace
    ):
        module = candidate
    else:
        modules = cast("dict[str, object]", sys.modules.copy())
        module = next(
            (
                value
                for value in modules.values()
                if source_provenance.is_real_module(value)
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
            return source_provenance.SourceWitness(current, None), None
    origin = None if request.namespace is None else _origin_from_namespace(request.namespace)
    if _no_source_file(request, state, modules, origin=origin):
        tag, value = _origin_token(origin)
        no_file = source_provenance.WitnessKind.NO_FILE
        return None, f"N\x00{no_file}\x00{tag}\x00{'' if value is None else value}"
    return source_provenance.unknown(filename, name), None


def _class_source_witness(
    cls: type, state: source_types.Payload
) -> source_provenance.SourceWitness | None:
    namespace = fingerprint.class_namespace(cls)
    if "__firstlineno__" not in namespace:
        return None
    witness = source_provenance.class_witness(cls, state, sys.modules)
    if witness is not None:
        return witness
    name = namespace.get("__module__")
    module = sys.modules.get(name) if type(name) is str else None
    # A real user marker wins over metadata copied or changed to name a library.
    if module is not None and (
        not source_provenance.is_real_module(module) or not fingerprint.is_user_code(module)
    ):
        return None
    if source_provenance.is_real_module(module) and _verify_initial_source(module, state):
        witness = source_provenance.class_witness(cls, snapshot(), sys.modules)
        if witness is not None:
            return witness
    fallback_name = name if type(name) is str else "<unknown>"
    filename = _module_file(module) if source_provenance.is_real_module(module) else None
    return source_provenance.unknown(filename or "", fallback_name)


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


def _verify_initial_source(module: types.ModuleType, state: source_types.Payload) -> bool:
    owner = source_provenance.resident_owner(state, module)
    source_file = _module_file(module)
    if owner is not None and (owner.executions != 0 or owner.verified) or not source_file:
        return False
    data, code, _why = _verified_source(module, source_file, _process_start_ns())
    if data is None or code is None:
        return False
    name = fingerprint.module_namespace(module)["__name__"]
    return _record_initial_source(
        module,
        source_file,
        data,
        code,
        kind=(
            _ClaimKind.FALLBACK
            if fingerprint.is_user_code(module) and state.objects.get(name) is not module
            else _ClaimKind.VERIFICATION
        ),
    )


def validation_token(obj: object, witness: source_provenance.SourceWitness | None) -> str:
    """Portable source-admission outcome, separate from the semantic code hash."""
    if witness is not None:
        location = (
            fingerprint.class_namespace(obj).get("__firstlineno__")
            if isinstance(obj, type)
            else None
        )
        line = (
            location
            if type(location) in (str, int, type(None))
            else source_provenance.WitnessKind.INVALID
        )
        text = source_provenance.witness_text(snapshot(), witness)
        line_token = "none" if line is None else f"{type(line).__name__}:{line}"
        return f"W\x00{witness.kind}\x00{len(text)}:{text}\x00{line_token}"
    if isinstance(obj, type):
        return source_provenance.WitnessKind.STRUCTURAL
    if _python_code(obj) is None:
        return source_provenance.WitnessKind.NON_CODE
    request = _source_request(obj, follow_wrapped=False)
    origin = None if request.namespace is None else _origin_from_namespace(request.namespace)
    kind = (
        source_provenance.WitnessKind.NO_FILE
        if _no_source_file(request, snapshot(), None, origin=origin)
        else source_provenance.WitnessKind.LIBRARY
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
    obj: object, witness: source_provenance.SourceWitness | None, *, admission: str | None = None
) -> source_provenance.SourceCheck | None:
    obj = _unbound(obj)
    if not isinstance(obj, type) and type(obj) not in (types.FunctionType, types.CodeType):
        return None
    if isinstance(obj, type) and "__firstlineno__" not in fingerprint.class_namespace(obj):
        return None
    code = _python_code(obj)
    return source_provenance.SourceCheck(
        weakref.ref(obj),
        None if code is None else weakref.ref(code),
        id(obj.__globals__) if type(obj) is types.FunctionType else None,
        validation_token(obj, witness) if admission is None else admission,
    )


def checks_current(checks: Mapping[int, source_provenance.SourceCheck]) -> bool:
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


def _pin(loaded: source_types.Loaded, lines: tuple[str, ...]) -> None:
    for change in _update():
        state = change.state
        if state.by_file.get(loaded.filename) is not loaded:
            return
        previous = state.pins.get(loaded.filename)
        # The pinned list is the one `linecache` holds, so another thread can extend it while
        # `all` compares the common prefix: its length is read again after the comparison.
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


def _reconcile_pins(
    previous: immutables.Map[str, source_types.PinEntry], filenames: Iterable[str]
) -> None:
    """Give each of `filenames` its latest desired `linecache` pin, or remove the pin `previous`
    owned there, rechecking after each write: a finalizer it runs can publish another pin."""
    for filename in filenames:
        owned = previous.get(filename)
        while True:
            desired = snapshot().pins.get(filename)
            if desired is not None:
                if linecache.cache.get(filename) is not desired:
                    linecache.cache[filename] = desired
                owned = desired
            elif owned is not None and linecache.cache.get(filename) is owned:
                del linecache.cache[filename]
            if snapshot().pins.get(filename) is desired:
                break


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


class _Start(NamedTuple):
    """When this process started, in wall-clock nanoseconds (`_process_start_ns`), as two bounds,
    where the wall clock did not step before this module's import. An edit made before the true
    start reads before one clock tick (`_START_TICK_NS`) past `latest`, whatever the wall clock did
    since. One made at or after the true start reads at or after `earliest`, which takes off the
    wall clock's backward step since the import net of forward steps, as the clocks read when the
    start is asked: a backward step that a later forward step took back goes unseen, and an edit
    stamped between the two can read before `earliest`. The two bounds are one where the wall
    clock has not stepped back since the import, net of forward steps."""

    earliest: int
    latest: int


def _process_start_ns() -> _Start | None:
    """When this process started (`_Start`), or None if the system does not say, or this process
    was forked from one that imported this module: its modules were loaded before it started.

    Linux gives the start in clock ticks since boot, which lands within one tick before the true
    start once added to the wall-clock time of boot. That time as the wall clock read it at this
    module's import gives `latest`; the smaller of it and its value now gives `earliest`, so a
    forward step of the wall clock since the import cannot move the start later, and a change a
    backward step since stamps early still reads at or after the start, unless a later forward
    step took that step back: the value now holds the net step alone. Both are read from one
    reading of the clocks. A forward step between the start and the import makes both late by
    the step, and a backward step there both early by it: Pivot cannot measure either. psutil
    reads the start elsewhere, where Pivot measures no step.
    """
    if _forked:
        return None
    if sys.platform != "linux":
        import psutil

        try:
            started = int(psutil.Process().create_time() * 1_000_000_000)
        except psutil.Error:
            return None
        return _Start(started, started)
    try:
        with open("/proc/self/stat") as stat:
            fields = stat.read().rpartition(")")[2].split()
        boot_ns = int(fields[19]) * 1_000_000_000 // os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError):
        return None
    wall_at_boot = time.time_ns() - time.clock_gettime_ns(time.CLOCK_BOOTTIME)
    return _Start(
        boot_ns + min(_WALL_AT_BOOT_ON_IMPORT_NS, wall_at_boot),
        boot_ns + _WALL_AT_BOOT_ON_IMPORT_NS,
    )


def _record_initial_source(
    module: types.ModuleType,
    filename: str,
    data: bytes,
    code: types.CodeType,
    *,
    kind: _ClaimKind = _ClaimKind.VERIFICATION,
) -> bool:
    """Publish accepted initial bytes, never authorizing a later execution. `code` is the module
    code those bytes compile to: only the namespace's functions compiled from it gain their
    source (`_declarations`)."""
    owner = source_provenance.resident_owner(snapshot(), module)
    if owner is not None and (owner.verified or owner.executions > 0):
        return False
    return _claim(
        source_types.Loaded(
            filename,
            os.path.realpath(filename),
            fingerprint.module_namespace(module)["__name__"],
            data,
            source_compilation.digest_of(data),
        ),
        module,
        kind=kind,
        verified_code=code,
    )


def _verified_source(
    module: types.ModuleType, filename: str, started: _Start | None
) -> tuple[bytes | None, types.CodeType | None, str | None]:
    """`filename`'s bytes and the code they compile to if they are the bytes `module` was compiled
    from, else None, None and why Pivot cannot show that.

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
        return None, None, f"its loader, {name}, is not CPython's source file loader"
    return _verified_file(filename, started)


_DOES_NOT_COMPILE = "its file does not compile"
# A whole-second change time, or a forward step of the wall clock, can place an edit made after
# the start in this window, so the text says what the change time shows, not when the edit was.
_CHANGED_BEFORE_START = (
    f"its file's change time is less than {_CHANGE_TIME_SLACK_NS // 1_000_000_000} s before "
    + "this process started, too close to the start for pivot to tell whether the change came "
    + "before it or while it runs; run again once the file has stayed unchanged that long"
)
# How much earlier than the true start each bound of `_process_start_ns` can be where the wall
# clock did not step: one clock tick on Linux, which counts the start in ticks since boot;
# elsewhere psutil's microsecond.
_START_TICK_NS = 1_000_000_000 // os.sysconf("SC_CLK_TCK") if sys.platform == "linux" else 1_000
# A change time from the start's earliest bound to a tick past its latest is also that of an edit
# made just before the true start. A backward step of the wall clock between the start and this
# module's import Pivot cannot measure: after one, such an edit is said to come after the start.
_CHANGED_AT_START = (
    "its file changed just before this process started or while it runs, and pivot cannot tell "
    + "which; run again once the file has stayed unchanged for "
    + f"{_CHANGE_TIME_SLACK_NS // 1_000_000_000} s"
)
_CHANGED_AFTER_START = "its file changed after this process started"
_RUN_AGAIN = frozenset({_CHANGED_BEFORE_START, _CHANGED_AT_START})


def _verified_file(
    filename: str, started: _Start | None, *, bytecode: bool = True
) -> tuple[bytes | None, types.CodeType | None, str | None]:
    """`filename`'s bytes when unchanged since before this process started, else None, None and
    why. With `bytecode`, also the code they compile to (`_compiled_source`), which the CPython
    bytecode an import may have run instead must equal; without it, the code is None. The bytes
    compile at most once, and not at all when a bytecode check rejects them before it needs their
    code."""
    if started is None:
        return None, None, "pivot cannot tell when this process loaded it"
    since = started.earliest - _CHANGE_TIME_SLACK_NS
    try:
        with open(filename, "rb") as file:
            data = file.read()
            source = os.fstat(file.fileno())
        link = os.lstat(filename)
    except OSError as error:
        return None, None, f"its file cannot be read ({error.strerror})"
    changed = max(source.st_ctime_ns, link.st_ctime_ns)
    if changed >= started.latest + _START_TICK_NS or len(data) != source.st_size:
        return None, None, _CHANGED_AFTER_START
    if changed >= started.earliest:
        return None, None, _CHANGED_AT_START
    if changed >= since:
        return None, None, _CHANGED_BEFORE_START
    if not bytecode:
        return data, None, None
    compiled = functools.cache(functools.partial(_compiled_source, data, filename))
    reason = _bytecode_reason(filename, data, compiled, source, since)
    if reason is not None:
        return None, None, reason
    code = compiled()
    if code is None:
        return None, None, _DOES_NOT_COMPILE
    return data, code, None


def _compiled_source(data: bytes, filename: str) -> types.CodeType | None:
    """The code CPython's source file loader compiles `data` to for `filename`
    (`SourceLoader.source_to_code`), or None when it does not compile."""
    with _syntax_warnings_ignored():
        try:
            return compile(data, filename, "exec", dont_inherit=True)
        except (SyntaxError, ValueError):
            return None


def _bytecode_reason(
    filename: str,
    data: bytes,
    compiled: Callable[[], types.CodeType | None],
    source: os.stat_result,
    since: int,
) -> str | None:
    """Why the bytecode CPython's source file loader may have run for `filename` might not be the
    code of `data`, the file's bytes since before `since`; None when it is, or was not run.
    `compiled` gives that code, None when `data` does not compile; it is called only to compare
    the code with a cached file the loader accepts.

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
        return (
            "its bytecode directory changed less than "
            + f"{_CHANGE_TIME_SLACK_NS // 1_000_000_000} s before this process started, or since"
            if removed
            else None
        )
    except OSError as error:
        return f"its bytecode file cannot be read ({error.strerror})"
    accepted = _bytecode_accepted(bytecode, data, source)
    if not changed and not accepted:
        return None
    if accepted and (not changed or bytecode[4:8] == bytes(4)):
        code = compiled()
        if code is None:
            return _DOES_NOT_COMPILE
        try:
            if marshal.loads(bytecode[16:]) == code:
                return None
        except (EOFError, TypeError, ValueError):
            pass
    if changed:
        return (
            "its bytecode file changed less than "
            + f"{_CHANGE_TIME_SLACK_NS // 1_000_000_000} s before this process started, or since"
        )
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
    token = source_compilation.digest_of(json.dumps(sorted(records.items())).encode())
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
