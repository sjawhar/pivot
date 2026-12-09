"""The records of the source state `loaded_source` publishes, without the state itself.

Definitions only: a module's loaded source (`Loaded`), the identities and execution histories of
its module objects (`Identity`, `Owner`, `Execution`), the runs and class markers that select a
compilation's bytes (`Run`, `RunBucket`, `ClassMarker`), and the complete immutable payload that
holds them (`Payload`). `loaded_source` owns the current payload and its publication.
"""

from __future__ import annotations

import dataclasses
import types
import weakref
from typing import TYPE_CHECKING, Any, NamedTuple

import immutables

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping


class Loaded(NamedTuple):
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


class Identity:
    """An opaque process-local identity that survives registry copies."""

    def __copy__(self) -> Identity:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> Identity:
        return self


class Owner(NamedTuple):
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


type Evidence = tuple[weakref.ReferenceType[types.CodeType] | weakref.ReferenceType[type], ...]


class Run(NamedTuple):
    loaded: Loaded
    owner: Identity
    codes: Mapping[int, weakref.ReferenceType[types.CodeType]]
    classes: Mapping[int, weakref.ReferenceType[type]]
    initial: bool = False
    namespace_id: int | None = None
    lines: frozenset[int] = frozenset()
    shared_lines: frozenset[int] = frozenset()
    # The weak references of `codes` and `classes`, which retirement reads one step at a time.
    refs: Evidence = ()
    # The identity of the final code a prepared run records.
    root: int | None = None


def empty_map() -> Mapping[Any, Any]:
    """An empty read-only mapping: the `codes` or `classes` of a run that records none."""
    return types.MappingProxyType({})


# A run's owner, digest and initial proof: what identifies its declaration and its tombstone.
type RunKey = tuple[Identity, str | None, bool]


@dataclasses.dataclass(frozen=True, slots=True, eq=False)
class RunBucket:
    """One filename's runs by append serial, with point indexes for duplicates and tombstones."""

    runs: immutables.Map[int, Run] = dataclasses.field(default_factory=immutables.Map[int, Run])
    # (owner, root code identity) -> the serial of that owner's prepared run of the code.
    compiled: immutables.Map[tuple[Identity, int], int] = dataclasses.field(
        default_factory=immutables.Map[tuple[Identity, int], int]
    )
    # Each key a run or tombstone here has -> the serial of one of them.
    declared: immutables.Map[RunKey, int] = dataclasses.field(
        default_factory=immutables.Map[RunKey, int]
    )
    # Each tombstone's key -> its serial.
    tombstones: immutables.Map[RunKey, int] = dataclasses.field(
        default_factory=immutables.Map[RunKey, int]
    )

    def __iter__(self) -> Iterator[Run]:
        return iter(self.runs.values())

    def __len__(self) -> int:
        return len(self.runs)


class ClassMarker(NamedTuple):
    marker: int
    loaded: Loaded
    owner: Identity
    original: int


class Execution(NamedTuple):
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


type PinEntry = tuple[int, None, list[str], str]
# A scheduled item: (bucket filename, run serial) for a run, (None, address) for a marker.
type SlotKey = tuple[str | None, int]


class Slot(NamedTuple):
    key: SlotKey
    # Each of a run's `refs` before this position was dead when retirement read it.
    cursor: int = 0


@dataclasses.dataclass(frozen=True, slots=True)
class Payload:
    by_file: immutables.Map[str, Loaded] = dataclasses.field(
        default_factory=immutables.Map[str, Loaded]
    )
    by_module: immutables.Map[str, Loaded] = dataclasses.field(
        default_factory=immutables.Map[str, Loaded]
    )
    objects: immutables.Map[str, types.ModuleType] = dataclasses.field(
        default_factory=immutables.Map[str, types.ModuleType]
    )
    owners: immutables.Map[int, Owner] = dataclasses.field(
        default_factory=immutables.Map[int, Owner]
    )
    owner_refs: immutables.Map[int, weakref.ReferenceType[types.ModuleType]] = dataclasses.field(
        default_factory=immutables.Map[int, weakref.ReferenceType[types.ModuleType]]
    )
    history: immutables.Map[Identity, Owner] = dataclasses.field(
        default_factory=immutables.Map[Identity, Owner]
    )
    claims: immutables.Map[str, Identity] = dataclasses.field(
        default_factory=immutables.Map[str, Identity]
    )
    repeated_files: immutables.Map[str, frozenset[str]] = dataclasses.field(
        default_factory=immutables.Map[str, frozenset[str]]
    )
    unseen: immutables.Map[str, None] = dataclasses.field(default_factory=immutables.Map[str, None])
    runs: immutables.Map[str, RunBucket] = dataclasses.field(
        default_factory=immutables.Map[str, RunBucket]
    )
    # A superset of the code identities `runs` holds; `prune` rebuilds it exactly.
    code_ids: immutables.Map[int, None] = dataclasses.field(
        default_factory=immutables.Map[int, None]
    )
    # Retired filenames remain module origins after their obsolete source bytes are reclaimed.
    origins: immutables.Map[str, None] = dataclasses.field(
        default_factory=immutables.Map[str, None]
    )
    markers: immutables.Map[int, ClassMarker] = dataclasses.field(
        default_factory=immutables.Map[int, ClassMarker]
    )
    # The addresses of the markers compiled from each captured filename and resolved path, so a
    # declared-file read probes only the markers of the files it selects.
    marker_files: immutables.Map[str, immutables.Map[int, None]] = dataclasses.field(
        default_factory=immutables.Map[str, immutables.Map[int, None]]
    )
    active: immutables.Map[Identity, Execution] = dataclasses.field(
        default_factory=immutables.Map[Identity, Execution]
    )
    # Each module object's active real invocations; a borrowed delegation adds none.
    active_modules: immutables.Map[int, int] = dataclasses.field(
        default_factory=immutables.Map[int, int]
    )
    pins: immutables.Map[str, PinEntry] = dataclasses.field(
        default_factory=immutables.Map[str, PinEntry]
    )
    # The retirement queue: its slots by position from `head` to `tail`, and each item's position.
    slots: immutables.Map[int, Slot] = dataclasses.field(default_factory=immutables.Map[int, Slot])
    positions: immutables.Map[SlotKey, int] = dataclasses.field(
        default_factory=immutables.Map[SlotKey, int]
    )
    head: int = 0
    tail: int = 0
    # The items each owner's latest two claims added, newest first. They retire ahead of the
    # queue when that owner claims or finishes an execution again.
    recent: immutables.Map[Identity, tuple[tuple[SlotKey, ...], ...]] = dataclasses.field(
        default_factory=immutables.Map[Identity, tuple[tuple[SlotKey, ...], ...]]
    )
    # The serial the next recorded run takes.
    serial: int = 0
    coordinator: tuple[str, Mapping[str, str]] | None = None
    sent_token: str | None = None
    revision: Identity = dataclasses.field(default_factory=Identity)
