"""Pure queries over one captured source payload: which recorded run a function's code or a class
holds, and whether that run's source is still certified.

`loaded_source` captures the payload (`loaded_source.snapshot`) and passes it in, with the
resident-module mapping where a query reads one. A query never captures a newer payload and
never publishes: `loaded_source` verifies a module's initial source when a query finds no run,
and asks again against the payload that verification published.
"""

from __future__ import annotations

import enum
import os
import types
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol, TypeGuard, cast

from pivot import source_types

if TYPE_CHECKING:
    import weakref
    from collections.abc import Callable, Mapping

UNKNOWN_SOURCE = "pivot did not record the bytes that compiled this code"

# `type`'s own C descriptor for a class's namespace, read so no metaclass code runs.
_class_namespace = cast("Callable[[type], Mapping[str, Any]]", type.__dict__["__dict__"].__get__)


def is_real_module(obj: object) -> TypeGuard[types.ModuleType]:
    """Exclude proxies, such as `_cffi_backend.Lib`, that fake a module's `__class__`."""
    return issubclass(type(obj), types.ModuleType)


class WitnessKind(enum.StrEnum):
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

    loaded: source_types.Loaded
    owner: source_types.Identity | None
    initial: bool = False
    kind: WitnessKind = WitnessKind.CODE
    line: int | None = None


class SourceRequest(NamedTuple):
    code: types.CodeType
    namespace: dict[str, Any] | None


class ExactPositive(NamedTuple):
    """A code witness whose answer depends only on the authority at `revision` and the request's
    code and globals, so a later observation at that revision may reuse it. Only a prepared run
    (its final code recorded), not an initial one, found in the exact `co_filename` bucket (no
    `realpath` lookup, which reads the file system) and recorded with the request's own globals
    (not any globals) qualifies; every other witness is decided again each time."""

    revision: source_types.Identity
    witness: SourceWitness


class SourceCheck(NamedTuple):
    """Runtime admission evidence: weak references to the subject and its code, never its globals
    dictionary, and a strong reference to an exact positive's witness."""

    subject: weakref.ReferenceType[Any]
    code: weakref.ReferenceType[types.CodeType] | None
    namespace_id: int | None
    token: str
    exact: ExactPositive | None = None


class SourceObservation(NamedTuple):
    witness: SourceWitness | None
    check: SourceCheck | None
    token: str


def record_text(loaded: source_types.Loaded) -> str:
    text = f"{loaded.path}\0{loaded.digest or ''}"
    return text if loaded.reason is None else f"{text}\0{loaded.reason}"


class OwnerTables(Protocol):
    """The owner records of a payload, or of a revision being prepared before its payload."""

    @property
    def owners(self) -> Mapping[int, source_types.Owner]: ...

    @property
    def owner_refs(self) -> Mapping[int, weakref.ReferenceType[types.ModuleType]]: ...


def resident_owner(tables: OwnerTables, module: types.ModuleType) -> source_types.Owner | None:
    reference = tables.owner_refs.get(id(module))
    return (
        tables.owners.get(id(module)) if reference is not None and reference() is module else None
    )


def class_lines(run: source_types.Run, owner: source_types.Owner) -> frozenset[int]:
    """The class lines this owner's execution history can still prove."""
    if run.initial:
        return run.lines if owner.executions == 0 else frozenset()
    return run.shared_lines if owner.executions == owner.completed == 1 else frozenset()


def witness_valid(state: source_types.Payload, witness: SourceWitness) -> bool:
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


def unknown(filename: str, name: str) -> SourceWitness:
    return SourceWitness(
        source_types.Loaded(filename, os.path.realpath(filename), name, None, None, UNKNOWN_SOURCE),
        None,
    )


def _accepted(
    state: source_types.Payload,
    loaded: source_types.Loaded,
    owner: source_types.Identity,
    *,
    initial: bool = False,
) -> SourceWitness:
    witness = SourceWitness(loaded, owner, initial)
    if witness_valid(state, witness):
        return witness
    current = state.by_module.get(loaded.module)
    reason = current.reason if current is not None and current.digest is None else None
    return SourceWitness(
        loaded._replace(data=None, digest=None, reason=reason or UNKNOWN_SOURCE), owner, initial
    )


def code_witness(
    state: source_types.Payload, request: SourceRequest
) -> tuple[SourceWitness | None, ExactPositive | None]:
    """The earliest run that recorded the request's code object with its actual globals, or None
    when no run did, and the run's `ExactPositive` when it qualifies for reuse."""
    filename = request.code.co_filename
    # `state.code_ids` is a superset of the code identities in `state.runs`: a miss matches no run.
    if id(request.code) in state.code_ids:
        path = filename if filename in state.runs else os.path.realpath(filename)
        # A bucket keeps no order: the lowest serial is the earliest run recorded with this code.
        earliest: tuple[int, source_types.Run] | None = None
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
            witness = _accepted(state, run.loaded, run.owner, initial=run.initial)
            # `_accepted` removes the bytes of a witness that `state` does not certify.
            exact = (
                ExactPositive(state.revision, witness)
                if path == filename
                and run.root is not None
                and not run.initial
                and run.namespace_id is not None
                and request.namespace is not None
                and run.namespace_id == id(request.namespace)
                and witness.loaded.data is not None
                else None
            )
            return witness, exact
    return None, None


def class_witness(
    cls: type, state: source_types.Payload, modules: Mapping[str, object]
) -> SourceWitness | None:
    """The run a class's marker, or its resident module owner's class lines, select; `modules`
    is the resident-module mapping its `__module__` names a module in."""
    namespace = _class_namespace(cls)
    if "__firstlineno__" not in namespace:
        return None
    marker = namespace["__firstlineno__"]
    entry = state.markers.get(id(marker))
    if type(marker) is int and entry is not None and entry.marker is marker:
        return _accepted(state, entry.loaded, entry.owner)._replace(
            kind=WitnessKind.MARKER, line=entry.original
        )
    raw_name = namespace.get("__module__")
    module = modules.get(raw_name) if type(raw_name) is str else None
    if type(marker) is int and is_real_module(module):
        owner = resident_owner(state, module)
        if owner is not None:
            candidates = {
                (run.owner, run.loaded.digest): run
                for group in state.runs.values()
                for run in group
                if run.owner is owner.identity and marker in class_lines(run, owner)
            }
            if len(candidates) == 1:
                run = next(iter(candidates.values()))
                return _accepted(state, run.loaded, run.owner, initial=run.initial)._replace(
                    kind=WitnessKind.INITIAL_CLASS if run.initial else WitnessKind.SHARED_CLASS,
                    line=marker,
                )
    return None


def witness_text(state: source_types.Payload, witness: SourceWitness) -> str:
    loaded = witness.loaded
    if not witness_valid(state, witness):
        current = state.by_module.get(loaded.module)
        reason = loaded.reason
        if reason in (None, UNKNOWN_SOURCE) and current is not None and current.digest is None:
            reason = current.reason
        loaded = loaded._replace(data=None, digest=None, reason=reason or UNKNOWN_SOURCE)
    return record_text(loaded)


def source_descriptions(
    state: source_types.Payload, selection: Mapping[str, SourceWitness]
) -> dict[str, str]:
    """Serialize selection metadata without process-local identities."""
    return {name: witness_text(state, witness) for name, witness in selection.items()}


def unreadable_modules(
    state: source_types.Payload, selection: Mapping[str, SourceWitness]
) -> set[str]:
    """The selected modules whose authority in `state` cannot certify their source."""
    return {name for name, witness in selection.items() if not witness_valid(state, witness)}


def merge_witness(selection: dict[str, SourceWitness], witness: SourceWitness) -> None:
    """Preserve mixed-source conflicts instead of accepting the first source."""
    name = witness.loaded.module
    previous = selection.get(name)
    if previous is None:
        selection[name] = witness
    elif record_text(previous.loaded) != record_text(witness.loaded):
        selection[name] = unknown(witness.loaded.filename, name)


def original_constant(markers: Mapping[int, source_types.ClassMarker], value: object) -> object:
    """Remove source markers from the constant graph used by the existing code hash: `markers`
    is one captured marker root, passed through the whole code tree's recursion."""
    if type(value) is not int:
        return value
    entry = markers.get(id(value))
    return entry.original if entry is not None and entry.marker is value else value
