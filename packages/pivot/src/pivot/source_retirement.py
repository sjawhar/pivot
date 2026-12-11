"""Bounded retirement of one attempt's run, marker and slot roots: the runs and class markers a
claim records wait in a slot queue, and each source-authority revision spends a bounded number of
steps turning dead runs into byte-free tombstones and dropping dead markers.

`loaded_source` copies the roots out of the payload it captured (`evidence_roots`) and passes
them in, with the owner records the revision publishes (`Ownership`). Its `prune` selects the
live runs and markers, and the roots and queue are rebuilt from them here (`rebuilt_roots`).
Nothing here reads the current payload or publishes: `loaded_source` builds the revision from the
roots retirement left (`with_roots`) and publishes it.
"""

from __future__ import annotations

import dataclasses
import sys
from typing import TYPE_CHECKING, Any, NamedTuple

import immutables

from pivot import source_provenance, source_types

if TYPE_CHECKING:
    import types
    import weakref

    from pivot import source_compilation

# Retirement steps each source-authority publication spends on the oldest scheduled items: one
# per slot it serves, empty or not, and one per dead weak reference it crosses beyond the first
# a visit always crosses. One step serves one slot; a larger share only rotates live items to the
# tail while every module stays alive.
_SERVICE_STEPS = 1
# Steps a claim or a finished execution first spends on its owner's latest runs and markers.
# The newest group goes first, so many classes may defer a replaced generation's release until
# a later claim, ordinary retirement or prune.
_PRIORITY_STEPS = 16
# Further priority steps a claim earns for each weak reference and marker it records, so the
# retirement work it may do on its owner's earlier items grows with what it records.
_EVIDENCE_STEPS = 4


@dataclasses.dataclass(slots=True)
class EvidenceRoots:
    """The run, marker and retirement roots one attempt changes; never published itself."""

    runs: immutables.Map[str, source_types.RunBucket]
    code_ids: immutables.Map[int, None]
    markers: immutables.Map[int, source_types.ClassMarker]
    marker_files: immutables.Map[str, immutables.Map[int, None]]
    slots: immutables.Map[int, source_types.Slot]
    positions: immutables.Map[source_types.SlotKey, int]
    head: int
    tail: int
    serial: int
    budget: int = 0


def evidence_roots(state: source_types.Payload) -> EvidenceRoots:
    return EvidenceRoots(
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


class Ownership(NamedTuple):
    """The owner records a revision publishes, which its retirement reads before it is built."""

    history: immutables.Map[source_types.Identity, source_types.Owner]
    owners: immutables.Map[int, source_types.Owner]
    owner_refs: immutables.Map[int, weakref.ReferenceType[types.ModuleType]]


def with_roots(
    state: source_types.Payload, work: EvidenceRoots, **changes: Any
) -> source_types.Payload:
    """`state` with `changes` and the roots of `work`, in one copy."""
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
        **changes,
    )


def _enqueue(work: EvidenceRoots, key: source_types.SlotKey) -> None:
    if key not in work.positions:
        work.slots = work.slots.set(work.tail, source_types.Slot(key))
        work.positions = work.positions.set(key, work.tail)
        work.tail += 1


def retire(
    work: EvidenceRoots,
    ownership: Ownership,
    priority: tuple[tuple[source_types.SlotKey, ...], ...],
    evidence_count: int,
) -> None:
    """Spend one revision's share of retirement work: the items of `priority`, with more steps
    for each of the `evidence_count` weak references and markers its claim records, then the
    oldest slots."""
    if priority:
        work.budget = _PRIORITY_STEPS + _EVIDENCE_STEPS * evidence_count
        _retire_recent(work, ownership, priority)
    work.budget = _SERVICE_STEPS
    _retire_oldest(work, ownership)


def _retire_recent(
    work: EvidenceRoots,
    ownership: Ownership,
    groups: tuple[tuple[source_types.SlotKey, ...], ...],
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
            kept = _retire_one(work, ownership, slot)
            if kept is None:
                work.slots = work.slots.delete(position)
                work.positions = work.positions.delete(key)
            elif kept is not slot:
                work.slots = work.slots.set(position, kept)


def _retire_oldest(work: EvidenceRoots, ownership: Ownership) -> None:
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
        kept = _retire_one(work, ownership, slot)
        if kept is None:
            work.positions = work.positions.delete(slot.key)
            continue
        work.slots = work.slots.set(work.tail, kept)
        work.positions = work.positions.set(kept.key, work.tail)
        work.tail += 1


def _retire_one(
    work: EvidenceRoots, ownership: Ownership, slot: source_types.Slot
) -> source_types.Slot | None:
    """Spend budget on one scheduled item: the slot that keeps it, or None once it is gone.

    A live marker or weak reference keeps its item. A run whose references all died becomes a
    byte-free tombstone unless its owner in `ownership` still needs its class lines.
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
    # A dead weak reference stays dead: a later step resumes at the first one still live. Each
    # visit crosses at least one dead reference, so a visit made with the last step of a budget
    # still advances the run, and no rotation can starve it.
    while (
        cursor < len(run.refs)
        and run.refs[cursor]() is None
        and (work.budget > 0 or cursor == slot.cursor)
    ):
        work.budget -= 1
        cursor += 1
    if cursor == len(run.refs) and not _keeps_bytes(ownership, run):
        work.runs = work.runs.set(file, _tombstoned(bucket, item, run))
        return None
    return slot if cursor == slot.cursor else slot._replace(cursor=cursor)


def _keeps_bytes(ownership: Ownership, run: source_types.Run) -> bool:
    """Whether a run whose code and classes died still proves its live owner's class lines."""
    owner = ownership.history.get(run.owner)
    if owner is None or owner.module is None:
        return False
    proves = (
        owner.executions == 0 if run.initial else bool(run.shared_lines) and owner.executions == 1
    )
    module = owner.module() if proves else None
    resident = None if module is None else source_provenance.resident_owner(ownership, module)
    return resident is not None and resident.identity is run.owner


def _tombstoned(
    bucket: source_types.RunBucket, serial: int, run: source_types.Run
) -> source_types.RunBucket:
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
        codes=source_types.empty_map(),
        classes=source_types.empty_map(),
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


def _index_marker(work: EvidenceRoots, address: int, loaded: source_types.Loaded) -> None:
    for name in dict.fromkeys((loaded.filename, loaded.path)):
        addresses = work.marker_files.get(name, immutables.Map[int, None]())
        work.marker_files = work.marker_files.set(name, addresses.set(address, None))


def _unindex_marker(work: EvidenceRoots, address: int, loaded: source_types.Loaded) -> None:
    for name in dict.fromkeys((loaded.filename, loaded.path)):
        addresses = work.marker_files.get(name)
        if addresses is None or address not in addresses:
            continue
        addresses = addresses.delete(address)
        work.marker_files = (
            work.marker_files.set(name, addresses) if addresses else work.marker_files.delete(name)
        )


def indexed_bucket(runs: dict[int, source_types.Run]) -> source_types.RunBucket:
    """A bucket of the runs `prune` kept, its point indexes rebuilt from them."""
    compiled = dict[tuple[source_types.Identity, int], int]()
    declared = dict[source_types.RunKey, int]()
    tombstones = dict[source_types.RunKey, int]()
    for serial, run in runs.items():
        key = (run.owner, run.loaded.digest, run.initial)
        declared.setdefault(key, serial)
        if run.loaded.data is None:
            tombstones.setdefault(key, serial)
        elif run.root is not None and run.root in run.codes:
            compiled[run.owner, run.root] = serial
    return source_types.RunBucket(
        immutables.Map[int, source_types.Run](runs),
        immutables.Map[tuple[source_types.Identity, int], int](compiled),
        immutables.Map[source_types.RunKey, int](declared),
        immutables.Map[source_types.RunKey, int](tombstones),
    )


def rebuilt_roots(
    runs: dict[str, source_types.RunBucket],
    code_ids: immutables.Map[int, None],
    markers: dict[int, source_types.ClassMarker],
    serial: int,
) -> EvidenceRoots:
    """Roots of only the runs and markers `prune` kept, each scheduled in a new queue: every run
    in the order of `runs` and of its bucket, then every marker in the order of `markers`."""
    work = EvidenceRoots(
        immutables.Map[str, source_types.RunBucket](runs),
        code_ids,
        immutables.Map[int, source_types.ClassMarker](markers),
        immutables.Map[str, immutables.Map[int, None]](),
        immutables.Map[int, source_types.Slot](),
        immutables.Map[source_types.SlotKey, int](),
        0,
        0,
        serial,
    )
    for path, bucket in runs.items():
        for item in bucket.runs:
            _enqueue(work, (path, item))
    for address, entry in markers.items():
        _index_marker(work, address, entry.loaded)
        _enqueue(work, (None, address))
    return work


def append_run(
    work: EvidenceRoots,
    run: source_types.Run,
    files: tuple[str, ...],
    code: types.CodeType | None,
) -> tuple[source_types.SlotKey, ...]:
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
    added = list[source_types.SlotKey]()
    for file in files:
        bucket = work.runs.get(file)
        if bucket is None:
            bucket = source_types.RunBucket()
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
            source_types.RunBucket(
                bucket.runs.set(work.serial, run), compiled, declared, bucket.tombstones
            ),
        )
        slot: source_types.SlotKey = (file, work.serial)
        _enqueue(work, slot)
        added.append(slot)
    if added:
        work.serial += 1
    return tuple(added)


def register_markers(
    work: EvidenceRoots, prepared: source_compilation.PreparedCode, owner: source_types.Identity
) -> tuple[source_types.SlotKey, ...]:
    """Record one shared entry per fresh class marker, indexed by the files it was compiled from,
    and schedule the retirement of each entry it adds."""
    added = list[source_types.SlotKey]()
    for constant in prepared.markers:
        address = id(constant.marker)
        held = work.markers.get(address)
        # A second claim of the same compilation keeps its entry: a copy would hold the integer.
        if held is not None and held.loaded is prepared.loaded and held.owner is owner:
            continue
        if held is not None:
            _unindex_marker(work, address, held.loaded)
        work.markers = work.markers.set(
            address,
            source_types.ClassMarker(constant.marker, prepared.loaded, owner, constant.original),
        )
        _index_marker(work, address, prepared.loaded)
        slot: source_types.SlotKey = (None, address)
        _enqueue(work, slot)
        added.append(slot)
    return tuple(added)
