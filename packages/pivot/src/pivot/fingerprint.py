import ast
import atexit
import builtins
import collections
import contextlib
import contextvars
import dataclasses
import datetime
import decimal
import dis
import enum
import errno
import fractions
import functools
import gc
import importlib
import importlib.machinery
import importlib.metadata
import importlib.util
import inspect
import itertools
import json
import linecache
import locale
import logging
import marshal
import operator
import os
import pathlib
import re
import sys
import textwrap
import threading
import types
import typing
import uuid
import weakref
from collections.abc import (
    Callable,
    Collection,
    Generator,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from typing import TYPE_CHECKING, Any, Final, Protocol, Self, TypedDict, cast

import xxhash

from pivot import (
    ast_utils,
    depth_bound,
    display,
    exceptions,
    gc_guard,
    import_origin,
    installed_distribution_io,
    installed_distributions,
    loaded_source,
    loaders,
    metrics,
    skip,
    source_provenance,
    view_finder,
)
from pivot import state_dir as state_dir_mod
from pivot.config import io as config_io
from pivot.storage import lock, run_writes, workspace

if TYPE_CHECKING:
    import pydantic.json_schema

    from pivot import source_types
    from pivot.storage.state import StateDB

_logger = logging.getLogger(__name__)

_PYTHON_VERSION = f"{sys.version_info.major}.{sys.version_info.minor}"
# Bump when the hashing scheme changes. Version 3 strips absolute source paths from
# marshalled code objects. Version 4 qualifies manifest keys by definition module. Version 5
# invalidates manifests that might have been persisted after unsafe capture warnings. Version 6
# also invalidates entries written before discovery imported pipeline.py as a real module.
# Version 7 invalidates manifests whose source maps omitted imported project modules.
# Version 8 adds default argument values, which earlier manifests did not record.
# Version 9 keys manifests by the stage function's identity as well as the stage name.
# Version 10 drops a bare @stage decorator from code hashes, as the called form already was.
# Version 11 walks the function behind a functools.cache or lru_cache helper.
# Version 12 hashes set members and dict entries in sorted order, not hash-seed order.
# Version 13 hashes a function value by its name and code instead of its address-bearing repr.
# Version 14 walks user functions and classes bound in functools.partial arguments.
# Version 15 hashes an object with the default repr by its class and attributes, not its address.
# Version 16 invalidates manifests hashed before StageParams forbade extra fields, which adds
# additionalProperties: false to a params schema; no project source edit would invalidate them.
# Version 17 records the live values a walk read, which a cache hit reads again.
# Version 18 keys manifests by the function's full identity (closure values and defaults
# included) and keys closure values under the binding the closure was reached through.
# Version 19 records each library function or class a stage reads by name (`ext:` entries).
# Version 20 hashes a secret in a default, loader config or partial by its keyed digest.
# Version 21 hashes a dataclass instance field by field, not by its generated repr.
# Version 22 tracks class attributes a stage reads (`Config.SCALE`) and the schema of a
# pydantic class read as a global.
# Version 23 tracks only class attributes a user class body wrote, not library-defined ones.
# Version 24 records `module.NAME` reads with the keys a global gets (`const:`, `func:`,
# `ext:`), not `mod:`, and follows `settings.Config.SCALE` and `pkg.sub.helper`.
# Version 25 records call-site artifact wiring (parameter bindings, collection kind/order,
# and project-relative input paths) in the code manifest.
# Version 26 records tuples and frozensets of scalars and compiled regexes by value.
# Version 27 keys cached function hashes and manifest source files by each file's content, not
# its mtime, size and inode, which an edit can keep.
# Version 28 treats pivot's own packages as library code outside site-packages too, so a stage
# calling into pivot_tui installed editable from its checkout no longer walks its source, and
# decides a namespace package by the rule that decides a regular module (`is_library_path`).
# Version 29 decides a namespace package by its site-packages, dist-packages and pivot-package
# directories, not by the interpreter's prefix, so a manifest that left out the user's part of a
# namespace shared with a checkout under the prefix is not reused.
# Version 30 follows every callable user class member, dataclass defaults, and body imports of
# user modules discovery loaded, and records the user modules each manifest covers.
# Version 31 hashes a loaded module's functions from the source it was compiled from, under that
# source's digest. Earlier entries hashed the file as `inspect` re-read it, which an edit after the
# digest was taken could change.
# Version 32 records each module a worker imports by name (`byname:` entries) and, in a cached
# manifest, where each such module resolves (`o`), which a hit re-checks.
# Version 33 fingerprints a pivot loader that a partial's arguments or a dataclass field default
# holds as a top-level loader is fingerprinted (`_held_loader_entries`, `held:` entries), and
# hashes a class with no source by what defines it, not by its address (`_sourceless_class_hash`).
# Version 34 walks the class of each user class instance a partial's arguments, a loader's config,
# a dataclass field default or a StageParams default holds, as a stage that names the class gets.
# Version 35 records each value by its form over a closed type table (`_form`) and walks the code
# in it from one node table per stage (`_Walk`), keyed as a stage that names it is keyed: there
# are no `held:` entries, and a cache hit replays the reads of the code inside a value.
# Version 42 rechecks classes whose DynamicClassAttribute/enum.property members were omitted.
# Version 43 records a held classmethod's function and its original receiver class.
# Version 45 (version 44 was never released) records by name (`byname:` entries) the library
# module a stage reaches through a library base class, a class in a type hint or a class-body
# annotation, a library class, instance, enum member or exception inside a value, a library loader
# class, a library stage function, and a library callable whose `__module__` is not a string; not
# builtins, the standard library or pivot. It also takes a file linked into site-packages that no
# editable distribution's RECORD lists, as uv's symlink link mode links each file into its cache,
# and a link to such a file, as library code (`is_library_file`), where version 43 walked it as
# user code. And it walks a user submodule a stage reads through a library package
# (`company.local.f()`, where `company` is a namespace package shared with an installed library),
# which version 43 recorded by the package's name alone, records each submodule read so
# (`submodule:<name>` entries, which a lock leaves out), and records which submodules each such
# package holds (`us`), which a hit re-reads.
# Version 47 (version 46 was never released) validates the actual provenance of a stage's code,
# and a cached manifest records the stage's source projection (`p`) and source contributions
# (`w`), and one read of each walked function's defaults (`ds`: their names that are exact
# `str`s and the count of all of them, none included), which a hit lists again, so an entry
# written before a function gained or lost a default misses, also inside one
# `fingerprint_pass()`. The version keys each cached AST hash too, so each is computed once more.
# Version 48 leaves the empty `__annotations__` dict CPython writes on a class's first read of
# `cls.__annotations__`, and the `__slotnames__` list a copy or a pickle writes where it is the
# canonical list `copyreg._slotnames` computes, out of the class's identity and of the hash of a
# class with no source, so such a class's hash changes once.
# Version 49 takes as the globals of the code nested in a function only the names its instructions
# read as globals (`_collect_nested_code_globals`), not every name its `co_names` holds, so a cached
# manifest that recorded the same-named global of an attribute that code reads, or of a name it
# only assigns or deletes, misses once.
# Version 50 refuses a stage whose distinct objects under one key hold different values
# (`_project`), which a manifest cached before it replays with no refusal, so each stage is walked
# once more; and it keys each cached AST hash by its definition's first line beside its qualified
# name (`_ast_cache_name`), so a row keyed by the name alone, which two definitions of one name in
# one file share, is not read.
# Version 51 records in a manifest row the walk's lookups of whether a name locates a user module
# (`u`), which a hit asks again (`_user_reads_hold`), so every cached manifest misses once.
_CACHE_SCHEMA_VERSION = 51

_SCALAR_TYPES = (bool, int, float, str, bytes, type(None))
# The ids of those exact types: a memo compares a default of one by its value (`_expect_default`),
# as `equals_literal` runs no code of such a value; an instance of a subclass, by identity.
_EXACT_SCALAR_TYPE_IDS = frozenset(map(id, _SCALAR_TYPES))
# Source-witness leaves also include complex, Decimal and bytes, unlike JSON-form scalars.
_SOURCE_FREE_SCALAR_TYPE_IDS = frozenset(map(id, (*_SCALAR_TYPES, complex, decimal.Decimal)))

# Type alias for AST hash cache entry tuple.
# Format: (rel_path, source_digest, qualname, py_version, schema_version, hash_hex)
type AstHashEntry = tuple[str, str, str, str, int, str]


class _PydanticModelProtocol(Protocol):
    model_fields: Mapping[str, Any]

    @classmethod
    def model_json_schema(
        cls, *, schema_generator: "type[pydantic.json_schema.GenerateJsonSchema]"
    ) -> dict[str, Any]: ...


def _pivot_tui_dirs() -> tuple[pathlib.Path, ...]:
    """Resolve pivot_tui's directories from what the installed pivot-tui distribution records:
    the site directory it is installed in, which counts on its own only for a directory not named
    site-packages (``pip install --target``), and each directory a path line of its ``.pth`` file
    adds to ``sys.path`` (an editable install). Never from looking the name up on ``sys.path``,
    where a user's own module or package named ``pivot_tui`` may come first."""
    try:
        tui = importlib.metadata.distribution("pivot-tui")
    except importlib.metadata.PackageNotFoundError:
        return ()
    site_dir = pathlib.Path(str(tui.locate_file("")))
    roots = [site_dir]
    for file in tui.files or ():
        if file.suffix != ".pth":
            continue
        # Read as site.addpackage reads it: a file it cannot read adds no path, the text is UTF-8
        # (a byte order mark dropped) or else in the locale's encoding, and comment, blank and
        # import lines add no path.
        try:
            content = file.read_binary()
        except OSError:
            continue
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = content.decode(locale.getencoding())
        lines = (line.rstrip() for line in text.splitlines())
        roots.extend(
            site_dir / line
            for line in lines
            if line and not line.startswith(("#", "import ", "import\t"))
        )
    return tuple((root / "pivot_tui").resolve() for root in roots if (root / "pivot_tui").is_dir())


# Pivot's own packages: pivot's directory wherever it is installed, and pivot_tui's. An editable
# install, as pivot's workspace makes, puts them in a source checkout outside site-packages.
_PIVOT_PACKAGE_DIRS = (pathlib.Path(__file__).resolve().parent, *_pivot_tui_dirs())

# Cache for hash_function_ast results using weak references.
# This avoids repeated AST parsing for the same function during fingerprinting
# while ensuring stale entries are automatically cleaned up when functions are GC'd.
# Note: this cache, the caches below and the persistent-cache state after them have no lock.
# Stages are fingerprinted in the process that runs the pipeline, never in a worker (a worker is
# a process of its own, with its own memory). There a stage is fingerprinted on the thread that
# asks for it: `pivot status` and `pivot commit` on their main thread, a run's start on the
# engine's event loop (`engine.start.plan`), a run's settle on its settle thread
# (`stage_code.prepare`), the watched startup snapshot in anyio worker threads, a watch
# reload in a daemon thread. An engine that serves RPC (`pivot repro --tui`, `pivot repro --watch
# --serve`, `pivot run --tui`) also fingerprints for an `explain` request and for a `commit`
# request in worker threads, waiting only for the startup snapshot and a reload
# (`Engine.wait_for_fingerprints`). The settles, the startup snapshot and those requests, which
# share registry entries, take turns on the engine's lock (`Engine.fingerprinting`). A reload
# fingerprints the new pipeline's own entries without it, so a request that began before the
# reload can fingerprint on another thread meanwhile, and both use these caches at once.
# A prediction's hash never reaches the run; each disk entry keeps the reads that decided it.
_hash_function_ast_cache: "weakref.WeakKeyDictionary[Callable[..., Any], tuple[loaded_source.CacheEntry[str], dict[_Read, object]]]" = weakref.WeakKeyDictionary()

# Cache for getclosurevars results. This is expensive (~0.5ms per call) and the same
# function may be visited multiple times during recursive fingerprinting.
_getclosurevars_cache: "weakref.WeakKeyDictionary[Callable[..., Any], loaded_source.CacheEntry[inspect.ClosureVars]]" = weakref.WeakKeyDictionary()

# Cache for is_user_code results. Called 10K+ times for 125 stages, mostly for the same
# objects. Path resolution is expensive (~0.05ms per call). Kept and taken on the disk only,
# each verdict with the workspace reads that decided it (whether a code object's file stands),
# which a hit asks as the attempt asks them (`_cached_reads_hold`).
_is_user_code_cache: "weakref.WeakKeyDictionary[object, tuple[bool, dict[_Read, object]]]" = (
    weakref.WeakKeyDictionary()
)

# Cache for get_type_hints results. Called ~10x per stage during fingerprinting.
_get_type_hints_cache: weakref.WeakKeyDictionary[Callable[..., Any], dict[str, Any]] = (
    weakref.WeakKeyDictionary()
)


# Module-level state for persistent AST hash caching, in the process that fingerprints stages,
# with no lock (the comment on `_hash_function_ast_cache` says when two threads fingerprint at
# once). Workers (via ProcessPoolExecutor) have their own memory space and don't share this
# state - any pending writes in workers are lost, which is fine since workers use readonly
# StateDB and a stage's fingerprint is computed before its worker gets the stage
# (`executor.core.prepare_worker_info`).
_state_db: "StateDB | None" = None
_state_db_init_attempted: bool = False
# The state directory `_state_db` belongs to: the producing directory of its last lookup.
_state_db_dir: pathlib.Path | None = None

# Pending cache writes, each filed under the state directory of the run that produced it
# (`_producing_state_dir`). A flush writes every entry to the directory it is filed under and
# resolves none, because a flush runs where its producer no longer does: the end of a CLI
# invocation, a TUI quit during fingerprinting, process exit for a library caller. A
# `core.state_dir` edited in between never takes a previous run's entries.
_pending_ast_writes = dict[pathlib.Path, list[AstHashEntry]]()
# Manifest cache values: (key_bytes, value_bytes) tuples.
_pending_manifest_writes = dict[pathlib.Path, list[tuple[bytes, bytes]]]()
# Guards the pending queues. Flushers take it inside StateDB writer exclusion, so never hold it
# across StateDB or filesystem I/O.
_pending_writes_lock = threading.Lock()


def _reset_pending_writes_lock_after_fork() -> None:
    global _pending_writes_lock
    _pending_writes_lock = threading.Lock()


os.register_at_fork(after_in_child=_reset_pending_writes_lock_after_fork)


# Source files visited during a single stage's fingerprinting.
# Maps rel_path -> content digest (`_source_digest`). Set by _collecting_sources(). A context
# variable, so a fingerprint in one thread (the engine fingerprints in worker threads, each with
# a copy of the context) never sees, or leaves behind, another thread's map.
_active_source_map: contextvars.ContextVar[dict[str, str] | None] = contextvars.ContextVar(
    "_active_source_map", default=None
)

type CodeContributions = dict[str, dict[str | None, set[str]]]


def _merge_contributions(
    target: CodeContributions, source: CodeContributions, prefix: str = ""
) -> None:
    for key, owners in source.items():
        destination = target.setdefault(f"{prefix}{key}", {})
        for owner, hashes in owners.items():
            destination.setdefault(owner, set[str]()).update(hashes)


def _serialized_contributions(contributions: CodeContributions) -> list[list[Any]]:
    return [
        [key, owner, sorted(hashes)]
        for key, owners in sorted(contributions.items())
        for owner, hashes in sorted(owners.items(), key=lambda pair: json.dumps(pair[0]))
    ]


def _decoded_contributions(raw: object) -> CodeContributions | None:
    if not isinstance(raw, list):
        return None
    result = dict[str, dict[str | None, set[str]]]()
    for item in cast("list[object]", raw):
        if not isinstance(item, list):
            return None
        fields = cast("list[object]", item)
        if len(fields) != 3:
            return None
        key, owner, listed = fields
        if type(key) is not str or (owner is not None and type(owner) is not str):
            return None
        if not isinstance(listed, list):
            return None
        hashes = cast("list[object]", listed)
        if not hashes or any(type(value) is not str or not value for value in hashes):
            return None
        result.setdefault(key, {}).setdefault(owner, set[str]()).update(cast("list[str]", hashes))
    return result


def render_code_owners(
    manifest: dict[str, str], contributions: CodeContributions, outputs: Collection[str] = ()
) -> None:
    """Render flattened code contributions once, after all stage/loader composition."""
    for key, owners in contributions.items():
        distinct = set[str]().union(*owners.values())
        ordinary = _loader_entry(key, outputs) or key
        label = ordinary.partition(":")[2].partition(":")[0]
        for owner, hashes in owners.items():
            if len(distinct) == 1 and (owner is None or label.startswith(f"{owner}.")):
                continue
            owner_key = "owner:" + json.dumps([owner, key], separators=(",", ":"))
            manifest[owner_key] = (
                next(iter(hashes))
                if len(hashes) == 1
                else xxhash.xxh64(
                    json.dumps(sorted(hashes), separators=(",", ":")).encode()
                ).hexdigest()
            )


@dataclasses.dataclass(slots=True, frozen=True, eq=False)
class _ExpectedDefaults:
    """Defaults an attempt read from one function, checked by value or identity, and the names of
    all of them (`_defaults_hold`).

    The function is held weakly; `expected` maps each parameter to (comparison object, by identity).
    Exact builtin scalars compare by value. So does an independent source-literal snapshot, never
    the live container that can change in place. Every other default is the actual object the
    computation read, held strongly to prevent identity reuse after reassignment. It may be or
    contain code, which then stays alive while the memo retains it. `names` holds the name of each
    default the function had when the attempt listed them (`_expect_default_names`), empty for none,
    so a default added or removed is seen. Only that listing creates an entry
    (`_record_default_names`).
    """

    owner: weakref.ref[types.FunctionType]
    expected: dict[str, tuple[object, bool]]
    names: frozenset[str]

    def __deepcopy__(self, memo: dict[int, Any]) -> Self:
        # Copied registries call the same functions; their identity witnesses must keep the same
        # default objects, not deep-copy them.
        return self


# An import fact the shared overlay reads (`restored_load.Overlay.fact`): an entry's kind, a
# link's target, search permission, a directory's names, and a file's bytes, an archive's on a
# search path included.
type _ImportFact = typing.Literal["entry", "link", "search", "listing", "bytes"]
_IMPORT_FACTS = frozenset(typing.get_args(_ImportFact.__value__))
# A fact of this process's import system a module lookup reads (`view_finder._LookupFacts`,
# `loaded_source.find_worker_spec`): the worker's search path, the working directory, the finders
# of `sys.meta_path`, the path hooks, a search path entry's finder and a restore a prediction's
# view is asked for; and the mark of a lookup that asked or made a finder, hook or loader as it
# is, or met an error (`unmodelled`), which always answers True.
type _LookupFact = typing.Literal[
    "worker-path", "cwd", "meta-path", "path-hooks", "finder", "restored", "unmodelled"
]
_LOOKUP_FACTS = frozenset(typing.get_args(_LookupFact.__value__))
# A workspace read a fingerprint makes through its stage's stores (`located`): a path's
# resolution, a module lookup, a file's digest, whether a file or entry stands, or a fact a
# module lookup read.
type _Read = tuple[
    typing.Literal["path", "user", "worker", "digest", "file", "stands", "library-file"]
    | _ImportFact
    | _LookupFact,
    str,
]


@dataclasses.dataclass(slots=True, eq=False)
class SourceEvidence:
    """The source evidence of one attempt (`source_evidence`). The attempt fills its dicts in place
    and sets `invalid` once a stale child or a conflicting same-subject observation makes it
    unusable. It also keeps what a memo of its result needs of each default argument it read, of
    the names of each function's defaults it listed, and of each workspace read it made where
    the stage's fingerprint reads the workspace (`located`), all checked by `reusable`, which
    never makes the attempt itself unusable."""

    revision: "source_types.Identity"
    records: "dict[str, source_provenance.SourceWitness]"
    checks: "dict[int, source_provenance.SourceCheck]"
    contributions: CodeContributions
    files: dict[str, str | None]
    sources: dict[str, str]
    invalid: bool = False
    # By the id of the plain function that holds the defaults (`_expect_default`,
    # `_expect_default_names`).
    defaults: dict[int, _ExpectedDefaults] = dataclasses.field(
        default_factory=dict[int, _ExpectedDefaults]
    )
    # The attempt read a default that nothing a memo holds can witness: one under a name that is
    # not an exact `str`, of an owner that is not a plain function, that died or whose default
    # names it had not recorded (a refused listing records none), or as two values; or it listed a
    # function's defaults from a container that is not exact, or as two sets.
    unwitnessed_defaults: bool = False
    # Each workspace read the attempt made through its stage's view (`located`), by its kind and
    # argument, with the answer it got.
    located: dict[_Read, object] = dataclasses.field(default_factory=dict[_Read, object])
    # The workspace reads that got two answers within the attempt, which made it unusable.
    changed: set[_Read] = dataclasses.field(default_factory=set[_Read])
    # Where the first workspace read was made (`scope_foresee`); None means the disk. Set again at
    # the first read the attempt records (`_record_read_answers`).
    read_through: lock.ForeseenStores | None = dataclasses.field(kw_only=True)

    def current(self) -> bool:
        # Old subjects can stay alive after their module bindings change on reexecution.
        return (
            not self.invalid
            and loaded_source.source_revision() is self.revision
            and self._checks_current()
            and all(
                loaded_source.file_record(path) == digest for path, digest in self.files.items()
            )
            and loaded_source.source_revision() is self.revision
        )

    def _checks_current(self) -> bool:
        """`loaded_source.checks_current` of the attempt's checks, each workspace read a check
        makes again (whether a file stands at a code object's name) answered as the attempt
        read it: a check asks whether live code changed, and is often made outside the stage
        scope whose view the attempt read through (`registry.fingerprint_through`). Whether the
        workspace still answers so is `holds_through`'s question."""
        token = _pinned_reads.set(self.located)
        try:
            return loaded_source.checks_current(self.checks)
        finally:
            _pinned_reads.reset(token)

    def reusable(self) -> bool:
        """Whether a memo of the attempt's result may be returned again: each function whose
        defaults it listed still has defaults of exactly those names, each default it read still
        matches by value or identity (`_defaults_hold`), each workspace read it made gives its
        answer again on the disk (`holds_through`), and its source is `current`. `until_current`
        asks only `current`, so a default that cannot be witnessed prevents memo reuse, not the
        computation that read it from returning."""
        return (
            not self.unwitnessed_defaults
            and all(map(_defaults_hold, self.defaults.values()))
            and self.holds_through(None)
            and self.current()
        )

    def holds_through(self, foresee: lock.ForeseenStores | None) -> bool:
        """Whether the attempt's workspace reads still answer as they did through `foresee`.

        A pass reuses its own scope's answers (`_same_scope`).
        """
        if _pass_memo.get() is not None and _same_scope(foresee):
            return all(_pass_answer(read) == answer for read, answer in self.located.items())
        return located_hold(self.located, foresee)

    def stale_reads(self) -> set[_Read]:
        """The workspace reads of the attempt (`located`) that give another answer now, each made
        again where it was made (`read_through`) with no memo: what a write no run notes changed
        once the attempt read it."""
        return {
            read
            for read, answer in self.located.items()
            if _answer(read, self.read_through) != answer
        }

    def read_files(self) -> Iterator[tuple[str, str]]:
        """The filename and digest of each source file the attempt read: the bytes each code
        record it used was compiled from, and each file it hashed. A file it found missing or
        unreadable has no digest and is left out."""
        for witness in self.records.values():
            if witness.loaded.digest is not None:
                yield witness.loaded.filename, witness.loaded.digest
        for filename, digest in self.files.items():
            if digest:
                yield filename, digest


# The evidence of the innermost active attempt (`source_evidence`), None outside every attempt.
# `_active_source_map` stays separate: its node-local lifetime differs from the attempt's.
_active_evidence: contextvars.ContextVar[SourceEvidence | None] = contextvars.ContextVar(
    "fingerprint_active_evidence", default=None
)
_retrying: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "fingerprint_retrying", default=False
)
# What each attempt that raised inside `failed_attempt_reads` read (`SourceEvidence.read_files`),
# None outside it: a raising attempt merges nothing into the one that encloses it.
_failed_reads: contextvars.ContextVar[set[tuple[str, str]] | None] = contextvars.ContextVar(
    "fingerprint_failed_reads", default=None
)
# What each attempt that raised inside `failed_attempt_located` read through its stage's view
# (`SourceEvidence.located`), None outside it.
_failed_located: contextvars.ContextVar[dict[_Read, object] | None] = contextvars.ContextVar(
    "fingerprint_failed_located", default=None
)
# The answers an attempt's workspace reads got, which `located` gives while that attempt's
# checks are asked again (`SourceEvidence._checks_current`); None otherwise.
_pinned_reads: contextvars.ContextVar[Mapping[_Read, object] | None] = contextvars.ContextVar(
    "fingerprint_pinned_reads", default=None
)


class _Captured(dict[_Read, object]):
    """The workspace reads one computation made (`_located_captures`), each with the first answer
    it got, and whether one got a second answer (`conflicted`): no memo or cache keeps what such
    a computation made, as no attempt keeps it either (`_record_located`). Entered, it is the
    innermost of `_located_captures` until it is left."""

    __slots__: tuple[str, ...] = ("_token", "conflicted")

    def __init__(self) -> None:
        super().__init__()
        self.conflicted: bool = False
        self._token: contextvars.Token[tuple[_Captured, ...]] | None = None

    def __enter__(self) -> typing.Self:
        self._token = _located_captures.set((*_located_captures.get(), self))
        return self

    def __exit__(self, *_exc: object) -> None:
        assert self._token is not None
        _located_captures.reset(self._token)
        # A memo keeps this dict: its token would keep the outer computations' dicts too.
        self._token = None


# The workspace reads each memo entry being computed makes, innermost last, so an attempt that
# later takes the entry records them as its own (`_record_read_answers`). A computation whose
# value is kept with its reads enters a `_Captured` of its own for its duration, a memo's
# computation once it has read the generation of the run's writes (`_MemoEntry`).
_located_captures: contextvars.ContextVar[tuple[_Captured, ...]] = contextvars.ContextVar(
    "fingerprint_located_captures", default=()
)


def _invalidate_source_evidence(changed: set[_Read]) -> None:
    if (evidence := _active_evidence.get()) is not None:
        evidence.invalid = True
        evidence.changed |= changed


def _active_evidence_invalid() -> bool:
    """Whether the active attempt is invalid; False outside every attempt."""
    return (evidence := _active_evidence.get()) is not None and evidence.invalid


def _checks_match(
    first: "source_provenance.SourceCheck", second: "source_provenance.SourceCheck"
) -> bool:
    """Compare two source checks by subject and code identity without invoking user `__eq__`."""
    subject = first.subject()
    if subject is None or subject is not second.subject():
        return False
    if first.code is None and second.code is None:
        code_matches = True
    elif first.code is None or second.code is None:
        code_matches = False
    else:
        code = first.code()
        code_matches = code is not None and code is second.code()
    return (
        code_matches and first.namespace_id == second.namespace_id and first.token == second.token
    )


def _record_check(evidence: SourceEvidence, check: "source_provenance.SourceCheck") -> None:
    subject = check.subject()
    if subject is None:
        evidence.invalid = True
        return
    identity = id(subject)
    previous = evidence.checks.get(identity)
    if previous is None:
        evidence.checks[identity] = check
    elif not _checks_match(previous, check):
        evidence.invalid = True


def _record_file(evidence: SourceEvidence, path: str, digest: str | None) -> None:
    if path not in evidence.files:
        evidence.files[path] = digest
    elif evidence.files[path] != digest:
        evidence.invalid = True


def _record_located(evidence: SourceEvidence, reads: Mapping[_Read, object]) -> None:
    """Add each workspace read of `reads`, with its answer, to the attempt `evidence`
    (`SourceEvidence.located`); a read it holds with another answer invalidates the attempt."""
    located = evidence.located
    for read, answer in reads.items():
        if read not in located:
            located[read] = answer
        elif located[read] != answer:
            evidence.invalid = True
            evidence.changed.add(read)


def _record_read_answers(reads: Mapping[_Read, object]) -> None:
    """Record each workspace read of `reads` and its answer in the active attempt, with where the
    attempt reads the workspace (`SourceEvidence.read_through`), and in each memo entry being
    computed (`_located_captures`)."""
    if reads and (evidence := _active_evidence.get()) is not None:
        if not evidence.located:
            evidence.read_through = scope_foresee()
        _record_located(evidence, reads)
    for captured in _located_captures.get():
        for read, answer in reads.items():
            held = captured.setdefault(read, answer)
            if held is not answer and held != answer:
                captured.conflicted = True


def _expect_default(
    owner: object, parameter: str, expected: object, *, literal: bool = False
) -> None:
    """Record the default the attempt read, or its independent literal snapshot when equal.

    Exact builtin scalars and literal snapshots compare by value; every other default compares
    by identity. A parameter name must be an exact `str` before it is retained or used as a key.
    A subclass can run user code even when compared with an exact `str`.
    """
    evidence = _active_evidence.get()
    if evidence is None:
        return
    function = owner.__func__ if type(owner) is types.MethodType else owner
    if type(parameter) is not str or type(function) is not types.FunctionType:
        evidence.unwitnessed_defaults = True
        return
    identity = not literal and id(type(expected)) not in _EXACT_SCALAR_TYPE_IDS
    _record_default(evidence, function, parameter, expected, identity)


def _record_default(
    evidence: SourceEvidence,
    owner: types.FunctionType,
    parameter: str,
    expected: object,
    identity: bool,
) -> None:
    held = evidence.defaults.get(id(owner))
    if held is None or held.owner() is not owner:
        # Its default names were never recorded (only `_record_default_names` creates an entry,
        # and a refused listing records none), or the entry is a dead function's whose id was
        # reused within the attempt.
        evidence.unwitnessed_defaults = True
        return
    previous = held.expected.get(parameter)
    if previous is None:
        held.expected[parameter] = (expected, identity)
        return
    previous_expected, previous_identity = previous
    if previous_identity != identity or not (
        expected is previous_expected if identity else equals_literal(expected, previous_expected)
    ):
        # The attempt read one default as two values: no single expectation describes it.
        evidence.unwitnessed_defaults = True


def _expect_default_names(owner: object, defaults: list[tuple[str, Any]] | None) -> None:
    """Record the names of all the defaults of `owner`, which `_function_defaults` listed as
    `defaults`: the empty set for none, so a memo also sees a first default added
    (`_defaults_hold`). Where no memo can witness them, record that instead: they were not listed
    (None), `owner` is not a plain function or a method of one, or a defaults container or a name
    is not exact. Only exact `str` names are hashed or retained."""
    evidence = _active_evidence.get()
    if evidence is None:
        return
    function = owner.__func__ if type(owner) is types.MethodType else owner
    if (
        defaults is None
        or type(function) is not types.FunctionType
        or not _exact_defaults_containers(function)
        or any(type(name) is not str for name, _ in defaults)
    ):
        evidence.unwitnessed_defaults = True
        return
    _record_default_names(evidence, function, frozenset(name for name, _ in defaults))


def _record_default_names(
    evidence: SourceEvidence, owner: types.FunctionType, names: frozenset[str]
) -> None:
    key = id(owner)
    held = evidence.defaults.get(key)
    if held is None:
        evidence.defaults[key] = _ExpectedDefaults(weakref.ref(owner), {}, names)
        return
    if held.owner() is not owner:
        # A dead function's id was reused within the attempt.
        evidence.unwitnessed_defaults = True
        return
    if held.names != names:
        # The attempt listed one function's defaults as two sets: no single set describes them.
        evidence.unwitnessed_defaults = True


def _exact_defaults_containers(function: types.FunctionType) -> bool:
    """Whether `function`'s `__defaults__` and `__kwdefaults__` are each None or an exact `tuple`
    and `dict`, so listing its defaults (`_function_defaults`) runs no code of a subclass."""
    positional = function.__defaults__
    if positional is not None and type(positional) is not tuple:
        return False
    keyword = function.__kwdefaults__
    return keyword is None or type(keyword) is dict


def _defaults_hold(expectation: _ExpectedDefaults) -> bool:
    """Check one function's defaults without running code of their names, values or containers:
    it still has defaults of exactly the names the attempt listed, and each default the attempt
    read still matches.

    Index the actual defaults once for this lookup, not once per expected parameter. Only exact
    containers are enumerated, and only exact `str` names are hashed or compared.
    """
    owner = expectation.owner()
    if owner is None or not _exact_defaults_containers(owner):
        return False
    try:
        defaults = _function_defaults(owner)
    except ValueError:
        # A `__defaults__` longer than the positional parameters, which the listing cannot pair:
        # the walk that computes again refuses it as it would have.
        return False
    if any(type(parameter) is not str for parameter, _ in defaults):
        return False
    actual = dict(defaults)
    if actual.keys() != expectation.names:
        return False
    for parameter, (expected, identity) in expectation.expected.items():
        if parameter not in actual:
            return False
        value = actual[parameter]
        if not (value is expected if identity else equals_literal(value, expected)):
            return False
    return True


@contextlib.contextmanager
def source_evidence(*, merge: bool = True, prefix: str = "") -> Iterator[SourceEvidence]:
    evidence = SourceEvidence(
        loaded_source.source_revision(), {}, {}, {}, {}, {}, read_through=scope_foresee()
    )
    evidence_token = _active_evidence.set(evidence)
    sources_token = _active_source_map.set(
        None if _active_source_map.get() is None else evidence.sources
    )
    try:
        yield evidence
    except BaseException:
        if (failed := _failed_reads.get()) is not None:
            failed.update(evidence.read_files())
        if (failed_located := _failed_located.get()) is not None:
            failed_located.update(evidence.located)
        raise
    finally:
        _active_evidence.reset(evidence_token)
        _active_source_map.reset(sources_token)
    if not merge:
        return
    # The enclosing until_current checks revision, all merged checks, files and invalid before
    # returning or caching. Revision changes and merge conflicts invalidate its attempt now.
    if (
        not evidence.invalid
        and loaded_source.source_revision() is evidence.revision
        and (_active_evidence.get() is not None or evidence.current())
    ):
        _merge_evidence(evidence, prefix=prefix)
        return
    # A stale nested attempt still invalidates the enclosing retry owner's attempt.
    _invalidate_source_evidence(evidence.changed)


def _merge_evidence(evidence: SourceEvidence, *, prefix: str = "") -> None:
    if (outer := _active_evidence.get()) is not None:
        for witness in evidence.records.values():
            source_provenance.merge_witness(outer.records, witness)
        for check in evidence.checks.values():
            _record_check(outer, check)
        _merge_contributions(outer.contributions, evidence.contributions, prefix)
        for path, digest in evidence.files.items():
            _record_file(outer, path, digest)
        if not outer.located:
            outer.read_through = evidence.read_through
        _record_located(outer, evidence.located)
        outer.changed |= evidence.changed
        if evidence.unwitnessed_defaults:
            outer.unwitnessed_defaults = True
        for expectation in evidence.defaults.values():
            owner = expectation.owner()
            if owner is None:
                outer.unwitnessed_defaults = True
                continue
            _record_default_names(outer, owner, expectation.names)
            for parameter, (expected, identity) in expectation.expected.items():
                _record_default(outer, owner, parameter, expected, identity)
    if (sources := _active_source_map.get()) is not None:
        for path, digest in evidence.sources.items():
            _merge_source(sources, path, digest)


# How many attempts `until_current` makes before it gives up on reads that keep changing.
_ATTEMPTS = 8


def until_current[T](compute: Callable[[], T], *, prefix: str = "") -> tuple[T, SourceEvidence]:
    """`compute()` and its source evidence, computed again until an attempt is current: no read
    changed within it and its source stayed the same (`SourceEvidence.current`). After
    `_ATTEMPTS` attempts that each saw a change, it raises, naming each workspace read that got
    two answers: something keeps writing what the fingerprint reads, a write of the run's own
    being noted (`run_writes.disk_written`) so that one retry reads past it.

    Called with no `fingerprint_pass()` open, each attempt is a pass of its own, so it makes each
    workspace read once, and once that pass closes each read is made again with no memo
    (`SourceEvidence.stale_reads`): a write no run notes made during the attempt still fails it.
    Inside an open pass no pass is added and the reads are not made again: the attempt takes
    the pass's answers, as every other computation in that pass does."""
    # One retry owner prevents registry -> cached manifest -> walk from restarting each other.
    if _retrying.get():
        with source_evidence(prefix=prefix) as evidence:
            return compute(), evidence
    token = _retrying.set(True)
    own_pass = _pass_memo.get() is None
    try:
        changed = set[_Read]()
        for _attempt in range(_ATTEMPTS):
            with (
                source_evidence(merge=False) as evidence,
                fingerprint_pass() if own_pass else contextlib.nullcontext(),
            ):
                result = compute()
            stale = evidence.stale_reads() if own_pass else set[_Read]()
            if not stale and evidence.current():
                _merge_evidence(evidence, prefix=prefix)
                return result, evidence
            changed |= evidence.changed | stale
        read = ", ".join(f"{kind} {argument}" for kind, argument in sorted(changed))
        raise exceptions.PivotError(
            f"Pivot computed this fingerprint {_ATTEMPTS} times and what it read changed each "
            + f"time ({read or 'the source of the loaded modules'}). Something writes it while "
            + "Pivot reads it; run again once it stops."
        )
    finally:
        _retrying.reset(token)


@contextlib.contextmanager
def failed_attempt_reads() -> Iterator[set[tuple[str, str]]]:
    """The source files, as `SourceEvidence.read_files` gives them, that each attempt
    (`source_evidence`) that raised inside the block read, nested attempts included."""
    reads = set[tuple[str, str]]()
    token = _failed_reads.set(reads)
    try:
        yield reads
    finally:
        _failed_reads.reset(token)


@contextlib.contextmanager
def failed_attempt_located() -> Iterator[dict[_Read, object]]:
    """The workspace reads, with their answers (`SourceEvidence.located`), that each attempt
    (`source_evidence`) that raised inside the block made, nested attempts included: what a
    prediction asks of a fingerprint that failed on the disk (`located_hold`)."""
    reads = dict[_Read, object]()
    token = _failed_located.set(reads)
    try:
        yield reads
    finally:
        _failed_located.reset(token)


def source_file_record(path: str) -> str | None:
    """Read and retain the bulk file evidence used by a file-hash stage."""
    digest = loaded_source.file_record(path)
    if (evidence := _active_evidence.get()) is not None:
        _record_file(evidence, path, digest)
    return digest


def _merge_source(sources: dict[str, str], path: str, digest: str) -> None:
    previous = sources.get(path)
    sources[path] = digest if previous is None or previous == digest else ""


def _note_source(obj: object) -> "source_provenance.SourceObservation":
    observation = loaded_source.observe_source(obj)
    if (evidence := _active_evidence.get()) is not None:
        if observation.check is not None:
            _record_check(evidence, observation.check)
        if observation.witness is not None:
            source_provenance.merge_witness(evidence.records, observation.witness)
    return observation


def mark_source_trust(
    manifest: dict[str, str], selection: "Mapping[str, source_provenance.SourceWitness]"
) -> None:
    """Merge the current projected unreadability into a stage's native manifest."""
    skip.mark_unreadable_source(
        manifest, source_provenance.unreadable_modules(loaded_source.snapshot(), selection)
    )


# Stage name used for error reporting during fingerprinting.
_current_stage_name: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "_current_stage_name", default=None
)

# Unsafe capture errors collected while recursively walking one stage's dependencies.
_capture_errors: contextvars.ContextVar[list["_Refusal"] | None] = contextvars.ContextVar(
    "_capture_errors", default=None
)

# Unsafe captures are allowed only with an explicit warning and must never populate the
# persistent manifest cache.
_unsafe_capture_warning: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_unsafe_capture_warning", default=False
)

# The stage `stage_fingerprint_scope` is fingerprinting, told when a refusal is downgraded.
_stage_scope: contextvars.ContextVar["StageFingerprintScope | None"] = contextvars.ContextVar(
    "_stage_scope", default=None
)

# Steps from the node being expanded to the object its expansion is visiting (`_Walk`).
_walk_path: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar(
    "_walk_path", default=()
)

# The object whose value a write records when that is not the node being expanded: the class or
# the module a function reads an attribute of.
_value_holder: contextvars.ContextVar[Any] = contextvars.ContextVar("_value_holder", default=None)

# The module whose globals a function reads, while those reads are processed: the entries they
# write are built from its key, though the reading function holds their values.
_globals_module: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "_globals_module", default=None
)


class _NodeKind(enum.Enum):
    """What a node of a `_Walk` is, which decides the edges its expansion follows."""

    FUNCTION = "function"  # a user function, or a C-level wrapper of one
    CLASS = "class"  # a user class
    LOADER_CLASS = "loader-class"  # a pivot loader class: its `load`, `save` and `empty`
    LOADER = "loader"  # a loader a stage reads or writes through: a projection root

    # A member is its own only instance, so it hashes by identity, in C: `_Walk.node` looks one
    # up for every edge, and Enum's own `__hash__` is Python code.
    __hash__ = object.__hash__


@dataclasses.dataclass(frozen=True, slots=True)
class _Refusal:
    """A refusal a node's expansion made: the steps from the node to where it was made, its
    message, and whether unsafe fingerprinting turns it into a warning."""

    path: tuple[str, ...]
    message: str
    downgradable: bool


class _AbsenceKind(enum.Enum):
    """Why an object that holds an item writes no entry for it (`_write_absence`)."""

    LITERAL = "literal"  # a default equal to the literal its `def` writes, carried by the absence
    HANDLES = "handles"  # a default of artifact handles, whose paths the registry records
    LOGGER = "logger"  # a `logging.Logger`, of which no state is read
    CODE = "code"  # a user function or class, recorded under its own code key
    # a module: a library module, which a worker imports by the name the absence carries, or a
    # user module, which carries none
    MODULE = "module"
    EXTERNAL = "external"  # a library function or class, recorded under `ext:` by its name
    PARTIAL = "partial"  # a `functools.partial`, recorded under `partial:` by its arguments


@dataclasses.dataclass(frozen=True, slots=True, eq=False)
class _Absence:
    """An item an object holds with no entry written for it: compared under the entry's key as a
    written value is (`_same_observation`), and never part of a manifest."""

    kind: _AbsenceKind
    literal: object = None
    name: str | None = None


# What an object holds under a value entry's key: the text it writes, or an absence.
_Observation = str | _Absence


@typing.final
class _DeepInputRefusal(exceptions.StageDefinitionError):
    """A fingerprint walk exceeded Python's or pydantic's nesting limit.

    Propagates past per-pass memos and AST hash caches without storing partial results.
    Walk processors collect it as a non-downgradable refusal, and manifest-cache replay
    treats it as a cache miss.
    """


@dataclasses.dataclass(slots=True, eq=False)
class _Node:
    """One code object of a `_Walk` and what its own edges found. Paths are relative to the node:
    `reads` holds each read's path, the object it reads from and its step (its token is taken only
    when a projection records reads), `children` each edge to another node, `refusals` what its
    edges refused, `sources` the source files of the code its edges hashed, and `observations`
    each write of a value entry's key: the object that holds the value, the key the entry is built
    from (`_observe`), the path of the write and what the object holds there (`_write_value`,
    `_write_absence`)."""

    obj: Any  # held, so its id is not reused while the walk lives
    kind: _NodeKind
    key: str  # the reference its entries and its children's bindings are keyed by
    entries: dict[str, str] = dataclasses.field(default_factory=dict[str, str])
    reads: list[tuple[tuple[str, ...], Any, str]] = dataclasses.field(
        default_factory=list[tuple[tuple[str, ...], Any, str]]
    )
    children: list[tuple[tuple[str, ...], "_Node"]] = dataclasses.field(
        default_factory=list[tuple[tuple[str, ...], "_Node"]]
    )
    refusals: list[_Refusal] = dataclasses.field(default_factory=list[_Refusal])
    sources: dict[str, str] = dataclasses.field(default_factory=dict[str, str])
    contributions: CodeContributions = dataclasses.field(default_factory=dict)
    observations: dict[str, list[tuple[Any, str, tuple[str, ...], _Observation]]] = (
        dataclasses.field(
            default_factory=dict[str, list[tuple[Any, str, tuple[str, ...], _Observation]]]
        )
    )


@typing.final
class _Walk:
    """The code a stage reaches, as one node table: the walk's only memo and only cycle guard.

    `node` makes a node once per object and kind, before any of its edges runs, and puts it on the
    worklist; reaching it again adds an edge and nothing else. `run` expands each node once
    (`_expand`), from the worklist, so no node's walk recurses into another's and a cycle ends
    where it meets a node that exists. A node stores only what its own edges give, so nothing it
    stores depends on the order nodes were reached in; `_project` unions the nodes breadth-first
    from a root. A stage function's walk is its own (`_stage_manifest`), and the loaders of a stage
    share a second one (`_loaders_walk`), so code two of them reach is expanded once; a call outside
    a scope makes its own. A refusal stays in the node that made it, so nothing that outlives the
    walk keeps one.
    """

    __slots__ = ("nodes", "pending", "revision")

    def __init__(self) -> None:
        self.nodes = dict[tuple[int, _NodeKind], _Node]()
        self.pending = collections.deque[_Node]()
        self.revision = loaded_source.source_revision()

    def node(self, obj: Any, kind: _NodeKind, key: str) -> _Node:
        """The node of `obj` as `kind`, made with `key` and put on the worklist when it is new."""
        found = self.nodes.get((id(obj), kind))
        if found is None:
            found = _Node(obj, kind, key)
            self.nodes[(id(obj), kind)] = found
            self.pending.append(found)
        return found

    def run(self) -> None:
        """Expand every node on the worklist, and each node their edges make."""
        while self.pending:
            _expand(self.pending.popleft(), self)


# The walk the loaders of the stage `stage_fingerprint_scope` is fingerprinting share; None
# outside a scope. The stage function has a walk of its own (`_stage_manifest`): its manifest is
# cached and its loaders' are not, so a node both reach would take its key from whichever root
# reached it first, which differs between a cache hit and a cold walk.
_loaders_walk: contextvars.ContextVar[_Walk | None] = contextvars.ContextVar(
    "_loaders_walk", default=None
)

# The node being expanded and its walk (`_expand`); None outside an expansion.
_expanding: contextvars.ContextVar[tuple[_Node, _Walk] | None] = contextvars.ContextVar(
    "_expanding", default=None
)

# The ids of the classes whose identity is being computed (`_class_identity`), outermost first.
_identity_active: contextvars.ContextVar[tuple[int, ...]] = contextvars.ContextVar(
    "_identity_active", default=()
)


# Per-pass memo, keyed by kind and object id, for function identities (`function_identity`),
# type-hint classes (`_hint_parts`), user-class members (`_user_methods`), mark decisions
# (`_mark_decision`), class identities (`_class_identity`), the parts of classes with no source
# (`_sourceless_parts`), the library part of a loaded module (`_held_module`), and the parsed
# source of a function's code object, a wrapper's code or any other object (`_source_tree`),
# a function's definition (`_function_ast`) and its nested code's global reads
# (`_collect_nested_code_globals`), each in a kind of its own; by file name for source file
# digests (`_source_digest`); and by kind and argument for the workspace reads `located` keeps.
# Set only inside `fingerprint_pass()`; a reload, a mutated cell or an edit is seen by the next
# pass, and an entry made before a write of the run is taken only where each workspace read its
# computation made answers as it did (`_memo_hit`). A stage fingerprinted through a prediction's
# view has one of its own (`stage_fingerprint_scope`), so nothing read through that view reaches
# another computation.
_pass_memo: contextvars.ContextVar[dict[tuple[str, int | str], "_MemoEntry"] | None] = (
    contextvars.ContextVar("_pass_memo", default=None)
)


class _MemoEntry(typing.NamedTuple):
    """A value the pass memo keeps (`_memo_hit`): its owner, held so its id is not reused within
    the pass, the value, the workspace reads its computation made, which an attempt that takes
    the value records as its own, and the generation of the run's writes
    (`run_writes.disk_writes`) read before any of those reads: read after, it could stamp an
    answer read before a write with that write's generation, which `_memo_hit` then takes
    without asking again."""

    owner: object
    entry: Any
    reads: dict[_Read, object]
    written: int


@contextlib.contextmanager
def fingerprint_pass() -> Generator[None]:
    """Share function identities, type-hint classes, user-class members, mark decisions, class
    identities and source digests across one pass over many stages.

    A cache hit re-reads every recorded value, and stages of one pipeline read the same
    helpers, model classes and source files: inside the pass each is named or read once. The
    memo holds strong references, so an id is never reused within the pass, and it ends with
    the pass.
    """
    if _pass_memo.get() is not None:
        yield
        return
    token = _pass_memo.set({})
    try:
        yield
    finally:
        _pass_memo.reset(token)


def _memo_hit(
    memo: dict[tuple[str, int | str], _MemoEntry], key: tuple[str, int | str], cached: _MemoEntry
) -> _MemoEntry | None:
    """`cached`, the entry of the pass memo at `key`, where its workspace reads answer as they
    did: made at the generation of the run's writes standing now (`run_writes.disk_writes`), or
    each read asked again now where the stage reads the workspace (`located_hold`), the entry
    then kept as made at it. A run that wrote since an entry was made so reads that write, as
    each prediction reads it through its view, and an attempt never takes an entry's old answer
    beside a read that gives the new one, which would make it and each retry of it unusable
    (`until_current`). Its reads are recorded for the active attempt (`_record_read_answers`);
    None where they do not answer as they did. Each caller looks the entry up itself, so a miss
    costs no call."""
    if cached.reads:
        written = run_writes.disk_writes()
        if cached.written != written:
            if not located_hold(cached.reads, scope_foresee()):
                return None
            cached = memo[key] = _MemoEntry(cached.owner, cached.entry, cached.reads, written)
        _record_read_answers(cached.reads)
    return cached


def _memoized[T](
    kind: str, obj: object, compute: Callable[[], T], *, keep: Callable[[T], bool] | None = None
) -> T:
    """Return `compute()`, reusing the value for `obj` within one `fingerprint_pass()` while the
    workspace reads it made answer as they did (`_memo_hit`). A value `keep` rejects is not
    reused: a refusal that depends on the stack depth it was met at. The workspace reads the
    computation made are kept with the value and recorded again for each attempt that reuses it
    (`_record_read_answers`), so a memo of that attempt checks them too."""
    memo = _pass_memo.get()
    if memo is None:
        return compute()
    key = (kind, id(obj))
    if (
        (cached := memo.get(key)) is not None
        and loaded_source.entry_current(cached.entry, obj)
        and (cached := _memo_hit(memo, key, cached)) is not None
    ):
        return cast("T", cached.entry.value)
    revision = loaded_source.source_revision()
    written = run_writes.disk_writes()
    with _Captured() as reads:
        value = compute()
    if not reads.conflicted and (keep is None or keep(value)):
        entry = loaded_source.cache_entry(obj, value, revision=revision)
        memo[key] = _MemoEntry(obj, entry, reads, written)
    return value


class FunctionIdentity(TypedDict):
    """What makes two function objects the same function (`function_identity`)."""

    module: str
    qualname: str
    file: str | None
    code: str | None
    cells: list[tuple[str, Any]]
    defaults: list[tuple[str, Any]]


def _producing_state_dir() -> pathlib.Path | None:
    """The state directory a cache entry produced now belongs to, or None when it has none.

    The rule for every cache here: a pending entry belongs to the state directory of the call
    that produced it, and a flush writes it there and never resolves a directory again.

    Read where the entry is produced, never where it is written. A CLI invocation resolves its
    state directory once and every producer of that invocation, the engine thread of a TUI
    session included, reads that one. A library caller has no invocation, so each library entry
    point that produces entries holds a record of its own (``state_dir.entry_invocation``):
    an engine run, discovery, a pipeline's load, each ``Pipeline.ensure_fingerprint`` and each
    ``get_stage_fingerprint_cached`` call. A pipeline's fingerprints and runs start from the
    resolution it made when it loaded, an unusable value included, so a ``core.state_dir``
    edited afterwards, by a stage or by the caller, moves none of its entries, and the record
    answers every entry without reading the configuration. Only ``get_stage_fingerprint``
    called by hand, outside every entry point, reads and resolves the configuration again for
    each lookup: correct, and slow. An unreadable or unusable value (other than ``''``, which
    falls back to ``.pivot``) leaves the entry unfiled, and the caches are best effort, so it
    is dropped; for a path that cannot become a directory the entry goes where the record
    decided once (``state_dir.locate_state_dir``): ``.pivot``, or the path, whose flush fails
    and drops the entry while it still cannot be opened. Nothing is created here: the StateDB
    that reads or writes the entries creates the directory (``state_dir.make_state_dir``).
    """
    from pivot import project

    try:
        return state_dir_mod.locate_state_dir(project.get_project_root())
    except Exception as error:
        depth_bound.reached_if(error)
        # ConfigError (unusable value), ProjectNotInitializedError, UnicodeDecodeError, etc.
        return None


def _close_state_db() -> None:
    """Close the readonly StateDB; the next lookup opens it again."""
    global _state_db, _state_db_init_attempted, _state_db_dir
    if _state_db is not None:
        _state_db.close()
        _state_db = None
    _state_db_init_attempted = False
    _state_db_dir = None


def flush_and_close() -> None:
    """Write the pending cache entries, then close the readonly StateDB.

    The CLI calls this as each invocation ends, process exit calls it for a library caller,
    and either can run after the run that produced the entries. Each entry goes to the state
    directory it was filed under, so neither resolves one here. Entries that fail to write
    are dropped: the caches are best effort. The flush opens its own writable StateDB.
    """
    flush_ast_hash_cache()
    flush_manifest_cache()
    with _pending_writes_lock:
        _pending_ast_writes.clear()
        _pending_manifest_writes.clear()
    _close_state_db()


atexit.register(flush_and_close)


def _get_state_db() -> "StateDB | None":
    """Get the readonly StateDB of the state directory entries are produced for now.

    Lookups read the directory where a miss files its new entry (``_producing_state_dir``).
    When that directory changes, as for a pipeline loaded after an edit of ``core.state_dir``,
    the handle is closed and the new directory's opened, so no handle outlives the resolution
    it was opened for. One that fails to open is not tried again until the directory changes
    or the caches flush (graceful degradation). A directory with no database yet is a miss
    and is looked at again by the next lookup: opening a StateDB makes the directory and the
    database, a write a read-only command, such as a prediction of a run, must not make, and
    a run makes them at its start (``storage.state.open_state_database``).

    Not thread-safe: nothing guards this state, and two threads of one process can fingerprint at
    once (see the comment on `_hash_function_ast_cache`). Workers use separate memory spaces.
    """
    global _state_db, _state_db_init_attempted, _state_db_dir
    from pivot.storage import state

    state_dir = _producing_state_dir()
    if state_dir != _state_db_dir:
        _close_state_db()
        _state_db_dir = state_dir
    if _state_db is not None:
        return _state_db
    if _state_db_init_attempted or state_dir is None:
        return None  # Already tried and failed, or no directory to read
    if not state.has_database(state_dir):
        return None
    try:
        _state_db = state.StateDB(state_dir, readonly=True)
        return _state_db
    except Exception as error:
        # OSError (filesystem), lmdb.Error, etc. A recursion bound is not recorded as a failed
        # open: the attempt at a fixed depth opens the database again.
        depth_bound.reached_if(error)
        _state_db_init_attempted = True
        return None


def _make_manifest_cache_key(stage_name: str, func: Callable[..., Any]) -> bytes:
    """Build StateDB key for the manifest of `func` registered as `stage_name`.

    The key names the function by its identity (`function_identity`) as well as the stage,
    because two pipeline files can register the same stage name with different functions, and
    one factory can build stages that differ only in closure values. A cached manifest for one
    never answers for the other.
    """
    identity = function_identity(func)
    digest = xxhash.xxh64(identity_text(func, identity).encode()).hexdigest()
    names = f"{identity['module']}\x00{identity['qualname']}\x00{digest}"
    return f"sm:{stage_name}\x00{names}\x00{_PYTHON_VERSION}\x00{_CACHE_SCHEMA_VERSION}".encode()


def function_identity(func: Callable[..., Any]) -> FunctionIdentity:
    """Name one function for every check that asks whether two function objects are the same.

    Module, qualname, source file (relative to the project root) and code hash say where the
    function is defined and what it does. A function whose file lies outside the project root
    is named without it: that path differs between two copies of one project, and a stage's key
    must not. Closure cell values and default values say what it was built with: `make_stage(2)`
    and `make_stage(5)` share a definition and differ only in a cell. Values take their form
    (`_form`); an ArtifactHandle default is a wired input and is named only as one. Library code
    is named by module and qualname only.

    Used by the stage-manifest cache key, the form of a function value (loader config, partial
    arguments), and compose's check that one stage name is one stage. Within one
    `fingerprint_pass()` each function is named once. A cell or default too deep to write refuses
    the function by name (`identity_text`).
    """
    return _memoized(
        "identity", func, lambda: _FormBuilder(subject=_identity_subject(func)).identity(func)
    )


def identity_text(func: Callable[..., Any], part: object) -> str:
    """`part` of `func`'s identity (`function_identity`), the whole of it or the form of one closure
    cell or default, as sorted JSON text. A part too deep to write refuses `func` by name, as its
    form does (`_FormBuilder.text`)."""
    try:
        with gc_guard.pause_gc():
            return json.dumps(part, sort_keys=True)
    except RecursionError:
        depth_bound.reached()
        message = f"{_identity_subject(func)} is nested too deep to fingerprint"
        raise _DeepInputRefusal(message) from None


def _identity_subject(func: Callable[..., Any]) -> str:
    """The name of a value too deep to write in `func`'s identity (`function_identity`)."""
    return f"A closure cell or default of '{_get_qualname_for_cache(func)}'"


_EMPTY_CELL = object()


def _cell_value(cell: types.CellType) -> Any:
    """Return a closure cell's value, or `_EMPTY_CELL` for a name not yet bound."""
    try:
        return cell.cell_contents
    except ValueError:
        return _EMPTY_CELL


def _project_file(func: Callable[..., Any]) -> str | None:
    """Return the file defining `func`, relative to the project root when it is inside it."""
    code = getattr(func, "__code__", None)
    if not isinstance(code, types.CodeType):
        return None
    return _project_relative(code.co_filename)


def _project_relative(filename: str) -> str:
    """Return `filename` relative to the project root when it is inside it, else unchanged."""
    from pivot import project

    try:
        root: pathlib.Path | None = project.get_project_root()
    except exceptions.ProjectNotInitializedError:
        root = None
    return _portable_path(filename, root)


def relative_text(path: str, root: str) -> str | None:
    """`str(pathlib.Path(path).relative_to(root))`, computed on the texts alone, for ``path`` and
    ``root`` each the `str` of a `pathlib.Path`: ``path`` past ``root``, ``.`` where they are one
    path, None where ``root`` is neither ``path`` nor one of its parents (where `relative_to`
    raises `ValueError`). Such a text has no empty or ``.`` component and no trailing slash but
    its anchor's, so each parent is a prefix of it that ends at a separator."""
    if path == root:
        return "."
    if root == ".":
        return None if path.startswith("/") else path
    if root.endswith("/"):
        # An anchor alone ("/" or "//") is a parent of each path with that anchor, not the other.
        inside = path.startswith(root) and not path.startswith("/", len(root))
        return path[len(root) :] if inside else None
    return path[len(root) + 1 :] if path.startswith(root + "/") else None


def _portable_path(filename: str, root: pathlib.Path | None) -> str:
    """Return `filename` relative to `root` when, resolved where the stage reads the workspace
    (`_resolved_text`), it lies inside it, else unchanged."""
    resolved = located(("path", filename))
    if resolved is None or root is None:
        return filename
    relative = relative_text(resolved, str(root))
    return filename if relative is None else relative


def _resolved_text(filename: str, view: state_dir_mod.View) -> str | None:
    """`os.path.realpath` of `filename` where `view` reads the workspace (`View.realpath`): past
    each link the run's earlier writes remove, and into each one they restore; None where it
    cannot be resolved."""
    try:
        return view.realpath(filename)
    except OSError:
        return None


def _source_digest(file: str) -> str:
    """Digest of source file ``file``'s content, which the function-hash and manifest caches
    record for it.

    For a file this process loaded a module from, that is the content it was compiled from
    (``loaded_source``), which ``loaded_source.getsource`` also reads: a stage's worker runs that
    code, whatever the file holds now. Any other file is read now, where the stage reads the
    workspace (`_view_digest`).

    An edit can keep a file's mtime, size and inode (two writes inside one kernel timestamp
    tick, or a tool that restores the mtime), so the caches compare content. Within one
    `fingerprint_pass()` each file is read once, and again after a write of the run
    (`_memo_hit`). The read also drops the lines `linecache` holds for ``file``, which
    `inspect.getsource` checks only by that mtime and size, so a function hash computed from
    them is of the content it is cached under.

    Raises OSError when the file cannot be read.
    """
    if (loaded := loaded_source.digest(file)) is not None:
        return loaded
    found = located(("digest", file))
    if found is None:
        raise FileNotFoundError(errno.ENOENT, "source file cannot be read", file)
    return found


def _view_digest(file: str, foresee: lock.ForeseenStores | None) -> str | None:
    """The digest `_source_digest` takes of file `file`'s bytes where `foresee` reads the
    workspace: the record of the file a restore of the run's earlier writes leaves there (its
    hash is this digest of its bytes), else the file on the disk, unless those writes remove it;
    None where no file can be read there."""
    view = lock.view_of(foresee)
    if (restored := view.restored(file)) is not None:
        record = restored.file()
        return None if record is None else record["hash"]
    published = None if foresee is None else foresee.published
    try:
        digest = xxhash.xxh64(workspace.read_bytes(view, file, published)).hexdigest()
    except OSError:
        return None
    linecache.cache.pop(file, None)
    return digest


@typing.overload
def located(read: tuple[typing.Literal["path", "digest"], str]) -> str | None: ...
@typing.overload
def located(read: tuple[typing.Literal["user", "file", "stands", "library-file"], str]) -> bool: ...
@typing.overload
def located(read: tuple[typing.Literal["worker"], str]) -> "loaded_source.WorkerSpec": ...
@typing.overload
def located(read: tuple[_ImportFact | _LookupFact, str]) -> object: ...
def located(read: _Read) -> object:
    """The answer to the workspace read `read` where the stage being fingerprinted reads the
    workspace (`_answer` through `scope_view`), recorded with it (`_record_read_answers`), so a
    memo of the fingerprint asks it again (`located_hold`). Each is made once per
    `fingerprint_pass()`, and again after a write of the run (`_memo_hit`), in a memo a
    prediction's view has of its own (`stage_fingerprint_scope`). Its entry there holds the read
    and each fact its lookup read (`record_import_answer`), and is the record by which a module
    lookup's answer holds without the lookup (`_facts_hold`); one whose reads got two answers is
    kept by nothing. While an attempt's checks are asked again, a read it made gives the answer
    it got (`_pinned_reads`)."""
    pinned = _pinned_reads.get()
    if pinned is not None and read in pinned:
        return pinned[read]
    memo = _pass_memo.get()
    key = (f"located:{read[0]}", read[1])
    if (
        memo is not None
        and (cached := memo.get(key)) is not None
        and (cached := _memo_hit(memo, key, cached)) is not None
    ):
        return cached.entry
    written = run_writes.disk_writes()
    with _Captured() as reads:
        answer = _answer(read, scope_foresee(), observe=record_import_answer)
        _record_read_answers({read: answer})
    if memo is not None and not reads.conflicted:
        memo[key] = _MemoEntry(None, answer, reads, written)
    return answer


def _import_fact(op: str, path: str) -> _Read:
    """The fingerprint read of the fact `op` of `path` a module lookup reads: an import fact of
    the shared overlay, or a fact of this process's import system (`_LookupFact`)."""
    if op not in _IMPORT_FACTS and op not in _LOOKUP_FACTS:
        raise AssertionError(op)
    return cast("_Read", (op, path))


def import_answer(op: str, answer: object) -> object:
    """Keep a consulted import fact structurally, bytes read as their digest: the answer a
    restored file's bytes have (`restored_load.Overlay`), its object's digest."""
    if op == "bytes" and isinstance(answer, bytes):
        return xxhash.xxh64(answer).hexdigest()
    return answer


def record_import_answer(op: str, path: str, answer: object) -> None:
    """Record a module lookup's fact (`_import_fact`) with its actual answer, without reading
    the workspace again. Conflicting observations invalidate the attempt; these facts do not
    authorize loaded source."""
    read = _import_fact(op, path)
    found = import_answer(op, answer)
    _record_read_answers({read: found})


def import_read(op: str, path: str) -> object:
    """Replay one observed import operation through the stage's stores, recording its answer."""
    return located(_import_fact(op, path))


def invalidate_import_reads(observed: Iterable[tuple[str, str]]) -> None:
    """Reject an attempt whose import overlay observed conflicting answers for one operation."""
    _invalidate_source_evidence({_import_fact(op, path) for op, path in observed})


def _pass_answer(read: _Read) -> object:
    """`located(read)`, recorded in no attempt and no memo entry being computed: a re-check of
    reads another computation made (`SourceEvidence.holds_through`) is no read of this one."""
    evidence = _active_evidence.set(None)
    captures = _located_captures.set(())
    try:
        return located(read)
    finally:
        _located_captures.reset(captures)
        _active_evidence.reset(evidence)


def _answer(
    read: _Read,
    foresee: lock.ForeseenStores | None,
    *,
    observe: Callable[[str, str, object], None] | None = None,
) -> object:
    """The workspace read's answer through `foresee`. On the disk it is made now. Through a
    prediction's view it is made once while the view, the run's writes (`run_writes.disk_writes`)
    and the walk's cache model (`cache.Published.changes`) stay as they were
    (`workspace.Foreseen.answers`): a later read through the view takes it, and `observe` is given
    the import facts the read observed when it was made. A fact of this process's import system
    (`_LookupFact`) is made now. A module lookup (`user`, `worker`) is kept as the other reads
    are, though its answer rests on that system too, and a user module lookup's also on
    `sys.modules` and on the disk past its facts (`_is_library_spec`): a later read through the
    view takes it even where those changed meanwhile."""
    if foresee is None or read[0] in _LOOKUP_FACTS:
        return _ask(read, foresee, observe)
    kept = view_finder.kept_answers(foresee)
    held = cast("tuple[object, tuple[tuple[str, str, object], ...]] | None", kept.get(read))
    if held is not None:
        answer, observed = held
        if observe is not None:
            for op, path, found in observed:
                observe(op, path, found)
        return answer
    facts = list[tuple[str, str, object]]()

    def seen(op: str, path: str, found: object) -> None:
        facts.append((op, path, found))
        if observe is not None:
            observe(op, path, found)

    answer = _ask(read, foresee, seen)
    kept[read] = (answer, tuple(facts))
    return answer


def _ask(
    read: _Read,
    foresee: lock.ForeseenStores | None,
    observe: Callable[[str, str, object], None] | None,
) -> object:
    """The workspace read's answer through `foresee`, made now: an import fact asked again by
    the overlay step that records it (`restored_load.Overlay.fact`), a fact of this process's
    import system as the lookup reads it (`view_finder.lookup_fact`)."""
    kind, argument = read
    match kind:
        case "path":
            return _resolved_text(argument, lock.view_of(foresee))
        case "library-file":
            return _is_library_file(argument, foresee=foresee)
        case "user":
            return _is_user_module_name(argument, foresee=foresee, observe=observe)
        case "worker":
            return loaded_source.find_worker_spec(argument, foresee, observe=observe)
        case "digest":
            return _view_digest(argument, foresee)
        case "file":
            return state_dir_mod.is_file_lenient(lock.view_of(foresee), _path_of(argument))
        case "stands":
            return _stands(argument, lock.view_of(foresee))
        case "entry" | "link" | "search" | "listing" | "bytes":
            return import_answer(kind, view_finder.overlay(foresee).fact(kind, argument))
        case "worker-path":
            return tuple(loaded_source.worker_path())
        case "cwd" | "meta-path" | "path-hooks" | "finder" | "restored" | "unmodelled":
            return view_finder.lookup_fact(kind, argument, foresee)


@functools.lru_cache(maxsize=4096)
def _path_of(file: str) -> pathlib.Path:
    """`pathlib.Path(file)`, one object for each `file`: a path is immutable, and the one made
    first keeps the parts and the text it parsed, which each later read of `file` through a view
    (`_ask`: its `os.stat`, a prediction's walk) would otherwise parse again after every write of
    the run. It keeps no read's answer, only the path the read is made through."""
    return pathlib.Path(file)


def _stands(file: str, view: state_dir_mod.View) -> bool:
    """Whether `os.stat` of `file` finds an entry where `view` reads the workspace. An error other
    than a missing entry counts as one standing: it does not say that nothing is there."""
    try:
        view.stat(_path_of(file))
    except (FileNotFoundError, NotADirectoryError):
        return False
    except (OSError, ValueError):
        return True
    return True


def _same_scope(foresee: lock.ForeseenStores | None) -> bool:
    """Whether `foresee` reads the workspace as the active stage scope does, whose pass memo is
    the active one (`stage_fingerprint_scope`): it is the scope's, or a bundle made anew for the
    same view and cache model, which compare by identity."""
    scoped = scope_foresee()
    return foresee is scoped or (
        foresee is not None
        and scoped is not None
        and foresee.view is scoped.view
        and foresee.published is scoped.published
    )


def located_hold(reads: Mapping[_Read, object], foresee: lock.ForeseenStores | None) -> bool:
    """Whether each workspace read of `reads` (`SourceEvidence.located`) gives the answer it
    holds through `foresee`, each asked again now (`_answer`, which through a prediction's view
    takes again an answer the view keeps).

    A module lookup a worker would make (`("worker", name)`: `loaded_source.find_worker_spec`)
    is asked last, and holds without being asked again where the facts its lookup read all
    answered as they did among `reads` (`_facts_hold`): its answer rests on nothing else. A user
    module lookup (`("user", name)`) is never taken by its facts: whether a module it finds is a
    library's reads the disk past the facts its lookup records (`_is_library_spec`), and a
    loaded module is answered from `sys.modules` with no fact at all."""
    composites = list[tuple[_Read, object]]()
    for read, answer in reads.items():
        if read[0] == "worker":
            composites.append((read, answer))
        elif _answer(read, foresee) != answer:
            return False
    if not composites:
        return True
    memo = _pass_memo.get() if _same_scope(foresee) else None
    return all(
        _facts_hold(memo, read, answer, reads) or _answer(read, foresee) == answer
        for read, answer in composites
    )


def _facts_hold(
    memo: dict[tuple[str, int | str], _MemoEntry] | None,
    read: _Read,
    answer: object,
    reads: Mapping[_Read, object],
) -> bool:
    """Whether the composite read `read`, held with `answer` among `reads`, each other read of
    which answers as it did, gives `answer` again with no lookup: its entry of `memo`, the pass
    memo of the scope the read is asked in (`located`), holds `answer` and each fact the lookup
    that gave it read, none marks a lookup that asked something as it is (`unmodelled`), and
    each is in `reads` with the answer the lookup read."""
    if memo is None:
        return False
    held = memo.get((f"located:{read[0]}", read[1]))
    if held is None or held.entry != answer:
        return False
    for fact, found in held.reads.items():
        if fact[0] == "unmodelled":
            return False
        if fact != read and (fact not in reads or reads[fact] != found):
            return False
    return True


def _cached_reads_hold(reads: Mapping[_Read, object]) -> bool:
    """Whether each workspace read of `reads`, kept with a value a cache keeps on the disk, answers
    as it did, asked as the active attempt asks it (`located`: once per `fingerprint_pass()` and
    again after a write of the run), which records it. A write no run notes (a user's) then
    gives the cached value and the attempt's other reads one answer: a cache that answered from
    the generation alone would keep the old one beside a fresh read, and every retry of the
    attempt would see the change (`until_current`)."""
    return all(located(read) == answer for read, answer in reads.items())


def _get_func_source_info(
    func: Callable[..., Any], *, observation: "source_provenance.SourceObservation | None" = None
) -> tuple[str, str] | None:
    """Get (rel_path, content digest) for function source file.

    Returns None if source info unavailable (builtins, exec'd code, outside project).
    """
    try:
        witness = (_note_source(func) if observation is None else observation).witness
        if witness is not None:
            if witness.loaded.digest is None:
                return None
            file, digest = witness.loaded.path, witness.loaded.digest
        else:
            if _function_code(func) is not None:
                return None
            if _has_no_source(func):
                return None
            file = inspect.getsourcefile(func)
            if file is None:
                return None
            digest = _source_digest(file)
        from pivot import project

        resolved = located(("path", file))
        if resolved is None:
            return None
        rel_path = relative_text(resolved, str(project.get_project_root()))
        return None if rel_path is None else (rel_path, digest)
    except (TypeError, OSError, ValueError):
        # TypeError: builtins, exec'd
        # OSError: file unreadable
        # ValueError: a file name no path can hold, such as one with a NUL byte
        return None


@contextlib.contextmanager
def _collecting_sources() -> Generator[dict[str, str]]:
    """Scope a source map for the duration of a fingerprint walk.

    Saves and restores any previously active source map, so nested calls
    (if they ever occur) don't clobber the outer collector.
    """
    source_map = dict[str, str]()
    token = _active_source_map.set(source_map)
    try:
        yield source_map
    finally:
        _active_source_map.reset(token)


# Memo of the last sys.modules scan: (loaded modules, project root, project module files).
# Every read compares it against the current sys.modules values by identity, so it is never
# served stale. A set captured once per pass and passed explicitly would miss modules imported
# after capture (fingerprints are computed lazily from several entry points).
_project_modules_snapshot: (
    tuple[list[object], pathlib.Path, list[tuple[str, pathlib.Path]]] | None
) = None


def _project_module_files(project_root: pathlib.Path) -> list[tuple[str, pathlib.Path]]:
    """Return (relative path, path) for every loaded project module.

    Classifying the ~2,000 loaded modules is reused until a module is imported, removed or
    replaced, so a fingerprint pass scans sys.modules once rather than once per stage.
    """
    global _project_modules_snapshot
    loaded = list[object](sys.modules.values())
    snapshot = _project_modules_snapshot
    if (
        snapshot is not None
        and snapshot[1] == project_root
        and len(snapshot[0]) == len(loaded)
        and all(previous is current for previous, current in zip(snapshot[0], loaded, strict=True))
    ):
        return snapshot[2]
    files = list[tuple[str, pathlib.Path]]()
    for module in loaded:
        # Some libraries install non-module objects in sys.modules.
        if not isinstance(module, types.ModuleType):
            continue
        file = module.__dict__.get("__file__")
        if not isinstance(file, str) or not is_user_code(module):
            continue
        try:
            path = pathlib.Path(file).resolve()
            rel_path = str(path.relative_to(project_root))
        except (OSError, ValueError):
            continue
        files.append((rel_path, path))
    _project_modules_snapshot = (loaded, project_root, files)
    return files


def _record_project_modules(source_map: dict[str, str]) -> None:
    """Add the file of every loaded project module to a manifest's source map.

    A manifest records values bound in module namespaces, and import-time code in any project
    module can change them without touching the walked functions' files: `from settings import
    FACTOR`, a module rebinding an imported helper, or one module assigning another's
    attribute. A cached manifest is therefore valid only while none of those files changed.
    """
    from pivot import project

    for rel_path, path in _project_module_files(project.get_project_root()):
        # Import-time dependencies also validate the latest namespace-producing bytes. A
        # retained A witness and current B in one file must remain a conflict in the cache.
        try:
            _merge_source(source_map, rel_path, _source_digest(str(path)))
        except OSError:
            continue


def _try_manifest_cache_hit(stage_name: str, func: Callable[..., Any]) -> dict[str, str] | None:
    """Validate replay locally; a failed candidate cannot affect the uncached walk."""
    with source_evidence(merge=False) as evidence:
        result = _read_manifest_cache(stage_name, func)
    if result is None:
        return None
    # The enclosing retry owner validates merged checks and files before returning or caching.
    if _active_evidence.get() is not None:
        if evidence.invalid or loaded_source.source_revision() is not evidence.revision:
            return None
    elif not evidence.current():
        return None
    _merge_evidence(evidence)
    return result


def _read_manifest_cache(stage_name: str, func: Callable[..., Any]) -> dict[str, str] | None:
    """Try to load a cached manifest; returns None on miss.

    A hit needs every recorded source file unchanged, every live value the walk read to
    give the same token again (`_recorded_reads_hold`), every module the manifest names by
    name to resolve where it did (`_by_name_origins`), and every lookup the walk made of
    whether a name locates a user module to answer as it did (`_user_reads_hold`). Values
    computed at import from the environment or a data file change without touching any source
    file, a project file can take over a name a library held (vendoring `helpers.py` where
    `helpers` was installed) without changing any file the walk read, and a module a body
    import names can come to stand where the walk found none, which the walk then refuses.
    Each file is read, and each module found, where the stage reads the workspace
    (`scope_view`): a prediction's view finds the module a restore of the run's earlier writes
    leaves, as the run that made it finds it.
    """
    db = _get_state_db()
    _note_source(func)
    if db is None:
        return None

    try:
        key = _make_manifest_cache_key(stage_name, func)
    except _DeepInputRefusal:
        return None
    try:
        raw = db.get_raw(key)
    except Exception as error:
        depth_bound.reached_if(error)
        return None
    if raw is None:
        return None

    typed_data = _manifest_row(raw)
    if typed_data is None:
        return None
    manifest_raw: object = typed_data.get("m")
    sources_raw: object = typed_data.get("s")
    reads_raw: object = typed_data.get("r")
    origins_raw: object = typed_data.get("o")
    users_raw: object = typed_data.get("u")
    projection_raw: object = typed_data.get("p")
    contributions = _decoded_contributions(typed_data.get("w"))
    if (
        not isinstance(manifest_raw, dict)
        or not isinstance(sources_raw, dict)
        or not isinstance(reads_raw, list)
        or not isinstance(origins_raw, dict)
        or not isinstance(users_raw, list)
        or not isinstance(projection_raw, dict)
        or contributions is None
    ):
        return None

    # Narrow types after validation: manifest is {str: str}, sources is {str: digest}
    manifest = cast("dict[str, str]", manifest_raw)
    sources = cast("dict[str, object]", sources_raw)

    # If no source files were tracked, we have nothing to validate against.
    # This happens for stages with only builtins/exec'd code. Force recompute
    # rather than returning a stale manifest that can never be invalidated.
    if not sources:
        return None

    # Check every source file's content
    from pivot import project

    project_root = project.get_project_root()
    for rel_path, cached_digest in sources.items():
        if not isinstance(cached_digest, str) or not cached_digest:
            return None  # Corrupted cache entry
        # Guard against path traversal from corrupted/malicious cache entries
        if rel_path.startswith("/") or ".." in pathlib.Path(rel_path).parts:
            return None
        try:
            digest = _source_digest(str(project_root / rel_path))
        except OSError:
            return None  # File deleted or inaccessible
        if digest != cached_digest:
            return None  # File changed

    if not _recorded_reads_hold(func, cast("list[object]", reads_raw)):
        return None
    if _by_name_origins(manifest) != origins_raw:
        metrics.count("fingerprint.manifest_cache.origin_moved")
        return None
    if not _user_reads_hold(cast("list[object]", users_raw)):
        metrics.count("fingerprint.manifest_cache.user_moved")
        return None
    active = _active_evidence.get()
    if (
        active is None
        or source_provenance.source_descriptions(loaded_source.snapshot(), active.records)
        != projection_raw
    ):
        return None
    if any(witness.loaded.digest is None for witness in active.records.values()):
        return None
    assert contributions is not None
    _merge_contributions(active.contributions, contributions)
    return manifest


def _by_name_origins(manifest: Mapping[str, str]) -> dict[str, list[str] | None]:
    """Where a worker would import each module `manifest`, the walk's, names by name
    (`by_name_modules`; the walk records no loader's entries), predicted without importing it
    where the stage reads the workspace (`loaded_source.worker_origin`), in the JSON form a
    cached manifest records."""
    origins = dict[str, list[str] | None]()
    for name in sorted(by_name_modules(manifest, ())):
        origin = loaded_source.worker_origin(name)
        origins[name] = None if origin is None else list(origin)
    return origins


def _user_reads(located: Mapping[_Read, object]) -> list[list[object]]:
    """Each lookup of whether a name locates a user module (`_locates_user_module`) among the
    workspace reads `located` of a walk, as `[name, answer]`, in the JSON form a cached
    manifest records."""
    return sorted(
        [argument, answer] for (kind, argument), answer in located.items() if kind == "user"
    )


def _user_reads_hold(recorded: list[object]) -> bool:
    """Whether each user-module lookup a cached manifest records (`_user_reads`) answers as it
    did, asked again where the stage reads the workspace (`_locates_user_module`); False for
    an entry of another form."""
    for entry in recorded:
        if not isinstance(entry, list) or len(cast("list[object]", entry)) != 2:
            return False
        name, answer = cast("list[object]", entry)
        if type(name) is not str or type(answer) is not bool:
            return False
        if _locates_user_module(name) != answer:
            return False
    return True


class _ValueKind(enum.Enum):
    """How the walk treats a value read through a global, a cell, a default or `module.NAME`."""

    PARTIAL = "partial"
    REFUSED = "refused"
    CLASS_ABOVE_MARK = "class_above_mark"
    USER = "user"
    EXTERNAL = "external"
    MODULE = "module"
    LOGGER = "logger"
    SCALAR = "scalar"
    HOOKED = "hooked"  # a class whose metaclass answers attribute reads with user code


def _immutable_value_text(value: Any) -> str | None:
    """Return the manifest text for a safely trackable immutable value, if any.

    Scalars keep their existing repr. Exact tuples and frozensets are tracked only when every
    member is an exact scalar type, one level deep. Compiled regexes record their full pattern
    and flags because their repr truncates long patterns.
    """
    if isinstance(value, _SCALAR_TYPES):
        return repr(value)
    if type(value) in (tuple, frozenset) and all(
        type(item) in _SCALAR_TYPES for item in cast("tuple[Any, ...] | frozenset[Any]", value)
    ):
        return _form(value).text
    if isinstance(value, re.Pattern):
        return _form(value).text
    return None


def _value_kind(value: Any) -> _ValueKind:
    """Classify a value a walked function reads; the walk and a cache hit share this. Decided on
    the value's real type, so no `__class__` or `__getattribute__` of a user instance runs, and a
    class whose metaclass answers attribute reads with user code is HOOKED before anything of it
    is read (`_attribute_hook`).

    A value on a `__wrapped__` chain that holds a `@fingerprint_by_name` mark takes the mark
    decision (`_mark_decision`) first: a user class instance above the mark is
    CLASS_ABOVE_MARK, and an object the walk records by name is EXTERNAL, also when it is a
    marked instance of a class-based decorator.
    """
    mark = _mark_decision(value)
    if mark is _MarkDecision.REFUSED:
        return _ValueKind.CLASS_ABOVE_MARK
    value_type: type[Any] = type(value)  # pyright: ignore[reportUnknownVariableType] - any class
    if issubclass(value_type, type) and _attribute_hook(value) is not None:
        return _ValueKind.HOOKED
    # functools.partial and partialmethod fail is_user_code() (module is functools/stdlib).
    # `issubclass` with a class whose metaclass is `type` asks only the real MRO, in C.
    if issubclass(value_type, (functools.partial, functools.partialmethod)):
        return _ValueKind.PARTIAL
    if mark is _MarkDecision.BY_NAME and not _carries_instance(value):
        return _ValueKind.EXTERNAL
    if _is_user_class_instance(value) or _is_callable_instance(value) or _carries_instance(value):
        return _ValueKind.REFUSED
    if callable(value):
        return _ValueKind.USER if is_user_code(value) else _ValueKind.EXTERNAL
    if issubclass(value_type, types.ModuleType):
        return _ValueKind.MODULE
    if issubclass(value_type, logging.Logger):
        return _ValueKind.LOGGER
    if _immutable_value_text(value) is not None:
        return _ValueKind.SCALAR
    return _ValueKind.REFUSED


def _value_token(value: Any) -> str:
    """Summarise the walk's own entries for a read value; what it reads has its own steps.

    A user function or class is named by its identity, closure values and defaults included,
    so a binding that now holds another closure from the same factory reads as changed even
    where the walk did not descend into it again. A partial is named by its form (`_form`),
    which holds every value its arguments hold and names each class in them by its key.
    """
    kind = _value_kind(value)
    if kind is _ValueKind.PARTIAL:
        return f"partial:{xxhash.xxh64(_form(value).text.encode()).hexdigest()}"
    if kind is _ValueKind.USER:
        prefix = "class" if isinstance(value, type) else "function"
        identity = identity_text(value, function_identity(value))
        return f"{prefix}:{xxhash.xxh64(identity.encode()).hexdigest()}"
    if kind is _ValueKind.MODULE:
        return f"module:{value.__name__}"
    if kind is _ValueKind.SCALAR:
        return f"{type(value).__name__}:{_immutable_value_text(value)}"
    if kind is _ValueKind.EXTERNAL:
        return f"external:{_library_name(value)}"
    return kind.value


def _default_token(owner: Callable[..., Any], parameter: str, value: Any) -> str:
    """Like `_value_token`, for the default `value` of `owner`'s `parameter`, by the kind the walk
    gives it (`_classify_default`), which records what a memo checks the default against: a
    default the walk records by its form is named by that form, so a cache hit tells a literal
    default that changed from its unchanged literal and from its other changes."""
    kind, _, _ = _classify_default(
        owner, parameter, value, functools.partial(_default_expressions, owner), record=True
    )
    if kind is _DefaultKind.HANDLES:
        return "handles"
    if kind in (_DefaultKind.FORMED, _DefaultKind.CHANGED_LITERAL):
        return f"default:{xxhash.xxh64(_form(value).text.encode()).hexdigest()}"
    return _value_token(value)


def _default_names_token(owner: Any) -> str:
    """The token of a `ds` read: the sorted names of `owner`'s defaults that are exact `str`s and
    the count of all of them, so a default added or removed changes it also beside a name that is
    not (a `str` subclass `__kwdefaults__` holds as a key), which is never sorted or compared. The
    defaults are listed once, as the walk lists them (`_process_default_values`) and as the `d:`
    step reads them (`_read_step`), and recorded for a memo (`_expect_default_names`), which
    leaves a defaults container or a name that is not exact unwitnessed. The token is `unlisted`
    where they cannot be listed: `owner` is not a plain function or a method of one, or the
    listing raised one of `_READ_ERRORS`, which `_read_step` catches too."""
    function = owner.__func__ if type(owner) is types.MethodType else owner
    defaults: list[tuple[str, Any]] | None = None
    if type(function) is types.FunctionType:
        with contextlib.suppress(*_READ_ERRORS):
            defaults = _function_defaults(function)
    _expect_default_names(function, defaults)
    if defaults is None:
        return "unlisted"
    return json.dumps([sorted(name for name, _ in defaults if type(name) is str), len(defaults)])


def _is_formed_default(value: Any) -> bool:
    """Whether a default argument is recorded by its form (`_process_default_values`): a
    `StageParams` instance, or an instance of a user subclass of a scalar type (a `str` subclass,
    an IntEnum member). Decided on its real type's MRO, so no code of the value runs."""
    from pivot import stage_def

    value_type: type[Any] = type(value)  # pyright: ignore[reportUnknownVariableType] - any class
    if _on_mro(value_type, stage_def.StageParams):
        return True
    return (
        id(value_type) not in _SCALAR_TYPE_IDS
        and issubclass(value_type, _SCALAR_TYPES)
        and is_user_code(value_type)
    )


def _on_mro(cls: type[Any], base: type[Any]) -> bool:
    """Whether `base` is on `cls`'s real MRO (`_class_mro`), compared by identity: no
    `__subclasscheck__`, `__eq__` or `__hash__` of a metaclass runs."""
    return any(klass is base for klass in _class_mro(cls))


def _type_of(value: Any) -> type[Any]:
    """`type(value)`, typed: the real type, read in C, which no `__class__` a value defines
    changes."""
    return cast("type[Any]", type(value))


# A walk step names one move from an object to what it holds; `_read_step` follows each with the
# accessor the walk and `_form` used, so a cache hit reaches what the walk reached.
#
# Code edges: `g:NAME` a global (also recorded when absent), `c:NAME` a closure cell, `d:PARAM` a
# default, `a:ATTR` a module attribute, `sub:ATTR` a submodule read from a library package's
# namespace and `us` the names of the submodules a library package holds through which user code
# is reached (`_process_user_submodules`), `ca:ATTR` a class attribute (`Config.SCALE`, or `self.S`
# in a member), read from the class body that holds it (`_class_attribute`), `mc` a pydantic
# model's `model_config` a member reads, `n:NAME` and `np:DOTTED` names in a class statement's
# annotations, `m:NAME` a callable member of a user class's own namespace, `b:INDEX` a class's
# base, `ob:INDEX` a base its class statement names that `__bases__` does not hold
# (`_statement_bases`), `fd:NAME` a dataclass field default, `bi:MODULE` a loaded module a function
# body imports, `lc` the native settings of a C cache wrapper, `hc:INDEX` a class in type hints,
# `fc:INDEX` a class in a model's field annotations, `lm:NAME` a loader class's `load`, `save` or
# `empty`, `lr:REF` a member those reach, `cfg:NAME` a loader's config field, `sd:NAME` a model's
# field default, and `ns:NAME` an entry of the namespace of a class with no source. `hints`,
# `schema` and `ds`, a function's exact `str` default names and the count of all its defaults
# (`_default_names_token`), read the visited object itself.
#
# Value steps, from a value to an object inside it (`_form`): `pf`, `pa:INDEX` and `pk:KEY` a
# partial's parts, `i:INDEX` a list's, tuple's or deque's item, `s:RANK` a set's member by its
# rank among the sorted member forms (`_ranked`), `k:KEY` and `kk:KEY` a mapping's value and key by
# the key's form, `at:NAME` an instance attribute, `sl:LABEL` a slot (`_slot_values`), `bv` the
# built-in value of an instance of a subclass of a built-in type (`_builtin_value`), `cls` the
# class of an instance or a loader, `ea` an exception's arguments, `ec:NAME` a field of a
# built-in exception (`_exception_fields`), `ev` an Enum member's value, `mf` and `ms` a
# bound method's function and object, `cm` the function of a classmethod or staticmethod, `pg`,
# `ps` and `pd` a property's getter, setter and deleter, `cp` a cached property's function, `wr`
# the function a cache wrapper wraps, `df` a defaultdict's factory, `mp:INDEX` a ChainMap's map,
# `nf:INDEX` an item of an object array, `to` and `ta` a type alias's origin and arguments, and
# `px` the mapping a `MappingProxyType` shows.
_UNREAD = object()
# What reading a step raises where nothing is there (`_read_step`, `_default_names_token`).
_READ_ERRORS = (
    AttributeError,
    KeyError,
    IndexError,
    ValueError,
    TypeError,
    StopIteration,
    ImportError,
)


def _read_step(owner: Any, step: str) -> Any:
    """Return the value `step` reaches from `owner`, or `_UNREAD` when nothing is there."""
    kind, _, arg = step.partition(":")
    try:
        match kind:
            case "g":
                return _dict_get(owner.__globals__, arg, _UNREAD)
            case "c":
                return owner.__closure__[owner.__code__.co_freevars.index(arg)].cell_contents
            case "d":
                return dict(_function_defaults(owner))[arg]
            case "a" | "cfg":
                return getattr(owner, arg)
            case "sub":
                return _module_namespace(owner)[arg]
            case "us":
                return tuple(sorted(_submodules_to_user_code(owner)))
            case "ca":
                return _class_attribute(owner, arg)
            case "mc":
                return _class_attribute(owner, "model_config")
            case "n":
                return vars(sys.modules[owner.__module__])[arg]
            case "np":
                namespace = vars(sys.modules[owner.__module__])
                return _resolve_dotted_path(tuple(arg.split(".")), namespace)
            case "m":
                return dict(_user_methods(owner)).get(arg, _UNREAD)
            case "b":
                return _class_bases(owner)[int(arg)]
            case "ob":
                return _statement_bases(owner)[int(arg)]
            case "fd":
                return _dataclass_field_value(owner, arg)
            case "bi":
                module = _body_import_module(arg)
                return _UNREAD if module is None else module
            case "lc":
                attributes = _instance_dict(_type_of(owner), owner) or {}
                settings = _lru_cache_settings(attributes.get("cache_parameters"))
                return _UNREAD if settings is None else settings
            case "hc":
                return _complete_hint_parts(owner).classes[int(arg)]
            case "fc":
                return _complete_field_classes(owner)[int(arg)]
            case "lm":
                method = _user_defined_method(owner, arg)
                return _UNREAD if method is None else method
            case "lr":
                return dict(_reachable_loader_members(owner)).get(arg, _UNREAD)
            case "u":
                return unwrap(owner, stop=_stop_at_mark)
            case "cls":
                return cast("type[Any]", type(owner))
            case _:
                return _value_part(owner, kind, arg)
    except (*_READ_ERRORS, _DeepInputRefusal):
        return _UNREAD


def _value_part(owner: Any, kind: str, arg: str) -> Any:
    """What a value step (`_read_step`) reaches inside a value, read with the accessor `_form`
    reads it with."""
    match kind:
        case "pf":
            return owner.func
        case "pa":
            return owner.args[int(arg)]
        case "pk":
            return owner.keywords[arg]
        case "i":
            return owner[int(arg)]
        case "s":
            members = owner.items if type(owner) is _Contents else list(owner)
            order, ranks = _ranked([_form(member).text for member in members])
            rank = int(arg)
            return next(members[index] for index in order if ranks[index] == rank)
        case "k" | "kk":
            key, item = next(
                (key, item) for key, item in _mapping_items(owner) if _form(key).text == arg
            )
            return item if kind == "k" else key
        case "at":
            return cast("dict[str, Any]", _instance_dict(_type_of(owner), owner))[arg]
        case "sl":
            return dict(_slot_values(_type_of(owner), owner))[arg]
        case "bv":
            return _builtin_value(owner)
        case "ea":
            return _exception_args(owner)
        case "ec":
            return dict(_exception_fields(_type_of(owner), owner))[arg]
        case "ev":
            return cast("dict[str, Any]", _instance_dict(_type_of(owner), owner))["_value_"]
        case "mf" | "cm":
            return owner.__func__
        case "ms":
            return owner.__self__
        case "pg":
            return owner.fget
        case "ps":
            return owner.fset
        case "pd":
            return owner.fdel
        case "cp":
            return owner.func
        case "wr":
            return cast("dict[str, Any]", _instance_dict(_type_of(owner), owner))["__wrapped__"]
        case "df":
            return owner.default_factory
        case "mp":
            return owner.maps[int(arg)]
        case "nf":
            return owner.flat[int(arg)]
        case "to":
            return _GENERIC_ALIAS_ORIGIN(owner)
        case "ta":
            if _on_mro(_type_of(owner), types.GenericAlias):
                return _GENERIC_ALIAS_ARGS(owner)
            return _UNION_ARGS(owner)
        case "px":
            return _proxied_mapping(owner)
        case "ns":
            return _class_namespace(owner)[arg]
        case "sd":
            return owner.model_fields[arg].default
        case _:
            return _UNREAD


def _mapping_items(mapping: Any) -> Iterator[tuple[Any, Any]]:
    """The items of a mapping `_form` writes by its entries (a dict, a `Counter`, an
    `OrderedDict`, a `MappingProxyType` over a dict, the items of a dict subclass's built-in value:
    `_Contents`), read through the built-in types' own C methods, so no method of a dict subclass,
    of the mapping a proxy shows or of a key runs."""
    if type(mapping) is _Contents:
        return iter(mapping.items)
    if type(mapping) is types.MappingProxyType:
        return iter(_dict_items(_proxied_mapping(mapping)))
    return iter(_dict_items(mapping))


def _read_token(owner: Any, step: str) -> str:
    """Return the token for what `step` reads from `owner` now.

    Equal tokens mean the walk makes the same decision there and adds the same entries for
    the value itself. A value the walk records by its form is named by that form, which holds
    the key of each class in it, so a cache hit forms it again and walks no code in it.
    """
    if step == "source":
        return _note_source(owner).token
    if step == "hints":
        parts = _complete_hint_parts(owner)
        library = (f"byname:{name}" for name in parts.modules)
        return "|".join([*(_value_token(cls) for cls in parts.classes), *library])
    if step == "schema":
        if not hasattr(owner, "model_json_schema"):
            return "absent"
        field_classes = "|".join(_value_token(cls) for cls in _complete_field_classes(owner))
        return f"{_schema_hash(owner)}|{field_classes}"
    if step == "ds":
        return _default_names_token(owner)
    if step.startswith("fd:"):
        return _dataclass_field_token(owner, step.partition(":")[2])
    value = _read_step(owner, step)
    if value is _UNREAD:
        return "absent"
    if step in ("mc", "lc"):
        return f"config:{xxhash.xxh64(_form(value).text.encode()).hexdigest()}"
    if step == "wr" and _is_user_class_instance(value):
        return f"wrapped:{xxhash.xxh64(_form(value).text.encode()).hexdigest()}"
    if step.startswith("d:"):
        return _default_token(owner, step.partition(":")[2], value)
    if step.startswith("ca:") and _is_user_enum_member(value):
        return f"enum:{_enum_member_text(value)}"
    return _value_token(value)


def _record_read(owner: Any, step: str) -> None:
    """Record, in the node being expanded, that it reads `step` from `owner` at the current path;
    a projection that records reads takes its token (`_project`)."""
    expanding = _expanding.get()
    if expanding is not None:
        expanding[0].reads.append(((*_walk_path.get(), step), owner, step))


@contextlib.contextmanager
def _walking(*steps: str) -> Generator[None]:
    """Visit the value that `steps` reach from the object being visited."""
    token = _walk_path.set((*_walk_path.get(), *steps))
    try:
        yield
    finally:
        _walk_path.reset(token)


def _recorded_reads_hold(func: Callable[..., Any], reads: list[object]) -> bool:
    """Return whether every read recorded from `func` gives its recorded token again.

    A replay reads values and takes tokens only: it expands no node, so nothing it meets can
    record a refusal or an entry (`_record_refusal` outside an expansion would report one)."""
    assert _expanding.get() is None, "a cache hit is checked inside a node's expansion"
    owners: dict[tuple[str, ...], Any] = {(): func}
    for entry in reads:
        if not isinstance(entry, list) or len(cast("list[object]", entry)) != 2:
            return False
        path, token = cast("list[object]", entry)
        if not isinstance(path, list) or not path or not isinstance(token, str):
            return False
        steps = cast("list[object]", path)
        if not all(isinstance(step, str) for step in steps):
            return False
        names = cast("list[str]", steps)
        owner = _walk_to(tuple(names[:-1]), owners)
        if owner is _UNREAD:
            return False
        try:
            current = _read_token(owner, names[-1])
        except _DeepInputRefusal:
            return False
        if current != token:
            return False
    return True


def _walk_to(path: tuple[str, ...], owners: dict[tuple[str, ...], Any]) -> Any:
    """Follow `path` from the stage function, reusing the objects already reached (the empty path
    is the function), step by step, so a path of any length is followed."""
    reached = len(path)
    while path[:reached] not in owners:
        reached -= 1
    owner = owners[path[:reached]]
    for end in range(reached + 1, len(path) + 1):
        owner = owner if owner is _UNREAD else _read_step(owner, path[end - 1])
        owners[path[:end]] = owner
    return owner


def _pending_dir_counts[T](
    pending: dict[pathlib.Path, list[T]],
) -> list[tuple[pathlib.Path, int]]:
    with _pending_writes_lock:
        return [(state_dir, len(entries)) for state_dir, entries in pending.items() if entries]


def _iter_pending_for_write[T](
    pending: dict[pathlib.Path, list[T]],
    state_dir: pathlib.Path,
    written: list[T],
) -> Iterator[T]:
    # Runs inside StateDB._write_transaction so the snapshot orders with writer exclusion.
    with _pending_writes_lock:
        snapshot = list(pending[state_dir]) if state_dir in pending else list[T]()
    written.extend(snapshot)
    yield from snapshot


def _acknowledge_pending[T](
    pending: dict[pathlib.Path, list[T]],
    state_dir: pathlib.Path,
    written: list[T],
) -> None:
    if not written:
        return
    # Strong snapshot references distinguish old rows from fresh, byte-equal ABA admissions.
    counts = collections.Counter(id(entry) for entry in written)
    with _pending_writes_lock:
        if state_dir not in pending:
            return
        remaining = list[T]()
        for entry in pending[state_dir]:
            entry_id = id(entry)
            if counts[entry_id] > 0:
                counts[entry_id] -= 1
            else:
                remaining.append(entry)
        if remaining:
            pending[state_dir] = remaining
        else:
            pending.pop(state_dir, None)


def _save_ast_hash_snapshot(
    state_db: "StateDB",
    *,
    pending: dict[pathlib.Path, list[AstHashEntry]],
    state_dir: pathlib.Path,
    written: list[AstHashEntry],
) -> None:
    state_db.save_ast_hash_many(_iter_pending_for_write(pending, state_dir, written))


def _save_manifest_snapshot(
    state_db: "StateDB",
    *,
    pending: dict[pathlib.Path, list[tuple[bytes, bytes]]],
    state_dir: pathlib.Path,
    written: list[tuple[bytes, bytes]],
) -> None:
    state_db.put_raw_many(_iter_pending_for_write(pending, state_dir, written))


def flush_ast_hash_cache() -> None:
    """Write each pending AST hash to the state directory it is filed under, best-effort.

    Entries remain visible in ``_pending_ast_writes`` until a write transaction commits them,
    and the row snapshot is taken lazily inside ``StateDB._write_transaction`` after writer
    exclusion. A write that cannot happen at once (``state.save_best_effort``) leaves its
    entries pending under the same directory for a later flush.
    """
    pending = _pending_ast_writes
    targets = _pending_dir_counts(pending)
    if not targets:
        return

    for state_dir, count in targets:
        written = list[AstHashEntry]()
        saved = False
        try:
            from pivot.storage import state

            saved = state.save_best_effort(
                state_dir,
                functools.partial(
                    _save_ast_hash_snapshot,
                    pending=pending,
                    state_dir=state_dir,
                    written=written,
                ),
                what=f"{count} AST hashes",
            )
        except Exception:
            _logger.debug("Failed to flush AST hash cache (%d entries)", count, exc_info=True)
        if saved and written:
            _acknowledge_pending(pending, state_dir, written)
            metrics.count("fingerprint.ast_hash_cache.flush")


def flush_manifest_cache() -> None:
    """Write each pending manifest to the state directory it is filed under, best-effort.

    Entries stay visible until commit and are snapshotted lazily inside the write transaction,
    as ``flush_ast_hash_cache`` does.
    """
    pending = _pending_manifest_writes
    targets = _pending_dir_counts(pending)
    if not targets:
        return

    for state_dir, count in targets:
        written = list[tuple[bytes, bytes]]()
        saved = False
        try:
            from pivot.storage import state

            saved = state.save_best_effort(
                state_dir,
                functools.partial(
                    _save_manifest_snapshot,
                    pending=pending,
                    state_dir=state_dir,
                    written=written,
                ),
                what=f"{count} manifest entries",
            )
        except Exception:
            _logger.debug("Failed to flush manifest cache (%d entries)", count, exc_info=True)
        if saved and written:
            _acknowledge_pending(pending, state_dir, written)
            metrics.count("fingerprint.manifest_cache.flush")


def _normalize_changed_paths(
    paths: Sequence[str | os.PathLike[str] | pathlib.Path],
) -> set[str]:
    """Normalize changed paths to project-relative strings."""
    from pivot import project

    project_root = project.get_project_root()
    normalized = set[str]()
    for path in paths:
        candidate = pathlib.Path(path)
        if not candidate.is_absolute():
            candidate = project_root / candidate
        with contextlib.suppress(OSError):
            candidate = candidate.resolve()
        try:
            rel_path = candidate.relative_to(project_root)
        except ValueError:
            continue
        normalized.add(str(rel_path))
    return normalized


def _manifest_row(raw: bytes) -> dict[str, Any] | None:
    """Decode a stored manifest row; None when it is not a JSON object or is nested too deep."""
    try:
        with gc_guard.pause_gc():
            data: object = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    except RecursionError:
        depth_bound.reached()
        return None
    if not isinstance(data, dict):
        return None
    # Cast to dict[str, Any] after isinstance validation - json.loads returns dict[str, Any] for objects
    return cast("dict[str, Any]", data)


def _manifest_references_paths(raw: bytes, changed_paths: set[str]) -> bool:
    """Check if a cached manifest references any changed path."""
    typed_data = _manifest_row(raw)
    if typed_data is None:
        return False
    sources_raw: object = typed_data.get("s")
    if not isinstance(sources_raw, dict):
        return False
    sources = cast("dict[str, object]", sources_raw)
    return any(source_path in changed_paths for source_path in sources)


def invalidate_manifests_for_paths(
    paths: Sequence[str | os.PathLike[str] | pathlib.Path],
) -> None:
    """Invalidate cached manifests that reference changed source files.

    Stored manifests are scanned in the current producing state directory. Matching pending
    manifests are dropped wherever they are filed. Watch reloads retain completed candidates
    and rely on lookup validation instead of calling this selective invalidation API.
    """
    if not paths:
        return
    changed_paths = _normalize_changed_paths(paths)
    if not changed_paths:
        return

    state_dir = _producing_state_dir()
    if state_dir is None:
        return

    from pivot.storage import state

    keys_to_delete = set[bytes]()
    try:
        with state.StateDB(state_dir, readonly=True) as db:
            for key, raw in db.iter_prefix(b"sm:"):
                if _manifest_references_paths(raw, changed_paths):
                    keys_to_delete.add(key)
    except Exception:
        _logger.debug("Failed to scan manifest cache for invalidation", exc_info=True)

    with _pending_writes_lock:
        pending_items = [
            (pending_dir, list(pending))
            for pending_dir, pending in _pending_manifest_writes.items()
            if pending
        ]
    stale_by_dir = dict[pathlib.Path, set[bytes]]()
    for pending_dir, pending in pending_items:
        stale = {key for key, raw in pending if _manifest_references_paths(raw, changed_paths)}
        if not stale:
            continue
        stale_by_dir[pending_dir] = stale
        if pending_dir == state_dir:
            keys_to_delete.update(stale)
    if stale_by_dir:
        with _pending_writes_lock:
            for pending_dir, stale in stale_by_dir.items():
                if pending_dir not in _pending_manifest_writes:
                    continue
                remaining = [
                    row for row in _pending_manifest_writes[pending_dir] if row[0] not in stale
                ]
                if remaining:
                    _pending_manifest_writes[pending_dir] = remaining
                else:
                    _pending_manifest_writes.pop(pending_dir, None)

    if not keys_to_delete:
        return

    try:
        with state.StateDB(state_dir, readonly=False) as db:
            db.delete_raw_many(list(keys_to_delete))
    except Exception:
        _logger.debug(
            "Failed to invalidate manifest cache entries (%d)",
            len(keys_to_delete),
            exc_info=True,
        )


def get_stage_fingerprint(func: Callable[..., Any]) -> dict[str, str]:
    """Generate fingerprint manifest capturing all code dependencies.

    Returns dict with keys:
    - 'self:<name>': Function itself (hash)
    - 'func:<module>.<qualname>': Referenced helper functions (hash, transitive)
    - 'class:<module>.<qualname>': Referenced class definitions (hash, transitive)
    - 'const:<module>.<name>': Primitive constants, read as globals or as `module.NAME`
    - 'ext:<module>.<name>': Library functions and classes, named by definition

    The stage function's walk is a node table of its own (`_stage_manifest`; its loaders share
    another, `_loaders_walk`), and the manifest is the projection of `func`'s node (`_project`).
    """
    _t = metrics.start()
    try:
        with _collected_capture_errors():
            return _stage_manifest(func, recording=False)[0]
    finally:
        metrics.end("fingerprint.get_stage_fingerprint", _t)


def _stage_manifest(
    func: Callable[..., Any], *, recording: bool
) -> tuple[dict[str, str], list[tuple[tuple[str, ...], str]]]:
    """The manifest of stage function `func`: its `self:` hash and the projection of its node, in
    a walk of its own (`_loaders_walk` says why), and, for a stage function defined in a library
    module, that module by name (`_reached_library_module`); with `recording`, also the reads
    that projection takes."""
    # Public callers need the same identity sharing as an engine's surrounding pass. Otherwise
    # each ancestor's class key restarts its complete base walk, multiplying deep-MRO work.
    # Only the outermost retry owner marks: inside the registry, it marks the complete stage once.
    owner = not _retrying.get()
    with fingerprint_pass():
        (manifest, reads), evidence = until_current(
            functools.partial(_walk_stage_manifest, func, recording=recording)
        )
    if owner:
        mark_source_trust(manifest, evidence.records)
    return manifest, reads


def _walk_stage_manifest(
    func: Callable[..., Any], *, recording: bool
) -> tuple[dict[str, str], list[tuple[tuple[str, ...], str]]]:
    walk = _Walk()
    root = walk.node(func, _NodeKind.FUNCTION, _definition_ref(func))
    walk.run()
    manifest = dict[str, str]()
    try:
        manifest[f"self:{getattr(func, '__name__', '<lambda>')}"] = hash_function_ast(func)
    except _DeepInputRefusal as error:
        _report_refusal(str(error), downgradable=False)
    reads = _project(root, manifest, recording=recording)
    # A mark changes object policy, not the classification of the module that defines it.
    module = _get_module(func)
    if module is not None and not is_user_code(module):
        _mark_by_name(_reached_library_module(func), manifest)
    return manifest, reads


def _expand(node: _Node, walk: _Walk) -> None:
    """Run `node`'s own edges, once: their entries, reads, children and refusals go into the node
    (`_record_read`, `_add_child`, `_record_refusal`), with paths relative to it, and, while a
    source map is collected (`_collecting_sources`), the source files of the code they hash into
    its `sources`. Only a cacheable stage walk collects one, and it expands every node of its own
    walk inside that collection; a loader's walk is never cached, so it reads no source file."""
    outer_sources = _active_source_map.get()
    sources_token = _active_source_map.set(None if outer_sources is None else node.sources)
    expanding_token = _expanding.set((node, walk))
    path_token = _walk_path.set(())
    holder_token = _value_holder.set(None)
    globals_token = _globals_module.set(None)
    try:
        if node.kind is _NodeKind.FUNCTION or (
            node.kind is _NodeKind.CLASS and not _has_no_source(node.obj)
        ):
            _note_source(node.obj)
        match node.kind:
            case _NodeKind.FUNCTION:
                _expand_function(node.obj)
            case _NodeKind.CLASS:
                _expand_class(node.obj)
            case _NodeKind.LOADER_CLASS:
                _expand_loader_class(node.obj, node.key)
            case _NodeKind.LOADER:
                _expand_loader(node.obj, node.key)
    finally:
        _globals_module.reset(globals_token)
        _value_holder.reset(holder_token)
        _walk_path.reset(path_token)
        _expanding.reset(expanding_token)
        _active_source_map.reset(sources_token)


class _Held(typing.NamedTuple):
    """One object's write of a value entry, as the join meets it (`_project`): the object that
    holds the value, the path to the node that recorded the write, the write's steps in that node,
    what the object holds there, the key its producer built the entry from, and that node."""

    holder: Any
    path: tuple[str, ...]
    steps: tuple[str, ...]
    observation: _Observation
    key: str
    node: _Node


@typing.final
class _Reached:
    """The nodes a projection reached (`_project`), indexed the first time a shared-key refusal
    looks for their owners (`_shared_key_owners`): the class and function nodes of each key, the
    edges into each node, the functions reached as bound methods, each node's children by the
    leading steps of their edges, and the objects under each owner, each found once per
    projection."""

    def __init__(self, nodes: list[_Node]) -> None:
        self.nodes = nodes
        self.by_key = dict[str, list[_Node]]()
        self.into = dict[int, list[tuple[tuple[str, ...], _Node]]]()
        self.bound = set[int]()
        for node in nodes:
            if node.kind in (_NodeKind.CLASS, _NodeKind.FUNCTION):
                self.by_key.setdefault(node.key.partition("@")[0], []).append(node)
            if type(node.obj) is types.MethodType:
                self.bound.add(id(node.obj.__func__))
            for steps, child in node.children:
                self.into.setdefault(id(child), []).append((steps, node))
        self._under = dict[int, frozenset[int]]()
        self._extending = dict[int, dict[tuple[str, ...], list[_Node]]]()

    def objects_under(self, owner: _Node) -> frozenset[int]:
        """The objects of `owner`'s node and of each node under it: reached by an edge whose
        node's key extends its key, never through another node of its key, from a node under it
        or along a path through one, as `g:X/ca:OP` lies under the node `g:X` reaches."""
        found = self._under.get(id(owner))
        if found is not None:
            return found
        key = owner.key.partition("@")[0]
        peers = {id(peer) for peer in self.by_key.get(key, ()) if peer is not owner}
        inside = {id(owner): owner}
        pending = [owner]

        def admit(child: _Node) -> None:
            below = child.key.partition("@")[0]
            if id(child) in inside or id(child) in peers:
                return
            if below == key or below.startswith(f"{key}."):
                inside[id(child)] = child
                pending.append(child)

        while pending:
            node = pending.pop()
            for _, child in node.children:
                admit(child)
            for steps, parent in self.into.get(id(node), ()):
                for child in self._children_extending(parent).get(steps, ()):
                    admit(child)
        found = self._under[id(owner)] = frozenset(
            id(_holder_of(node.obj)) for node in inside.values()
        )
        return found

    def _children_extending(self, parent: _Node) -> dict[tuple[str, ...], list[_Node]]:
        """`parent`'s children by each leading part, shorter than the whole, of their edges'
        steps: the children an edge reaches along a path through the node another edge reaches."""
        found = self._extending.get(id(parent))
        if found is None:
            found = self._extending[id(parent)] = {}
            for steps, child in parent.children:
                for end in range(1, len(steps)):
                    found.setdefault(steps[:end], []).append(child)
        return found


def _project(
    root: _Node, manifest: dict[str, str], *, recording: bool = False
) -> list[tuple[tuple[str, ...], str]]:
    """Add to `manifest` the entries of every node `root` reaches, breadth-first, each node's
    edges taken in the order of their paths, and report each node's refusals with the path that
    first reaches it (`_with_reach`). Node keys name what each entry records, never where it is
    reached, so the union does not depend on the order. Where distinct objects that the nodes
    observe hold different values under one value entry's key, written in one node or in several,
    refuse the stage (`_shared_key_message`): the manifest keeps one of the values, so a change to
    another would leave the stage cached. With `recording`, return each node's reads under that
    first path, with the token each gives now (`_read_token`)."""
    reads = list[tuple[tuple[str, ...], str]]()
    queue = collections.deque([(root, tuple[str, ...]())])
    seen = {id(root)}
    reached = list[_Node]()
    observed = dict[str, dict[int, _Held]]()
    while queue:
        node, path = queue.popleft()
        reached.append(node)
        has_witness = node.kind is _NodeKind.FUNCTION or (
            node.kind is _NodeKind.CLASS and not _has_no_source(node.obj)
        )
        if has_witness:
            _note_source(node.obj)
        for key, value in node.entries.items():
            manifest.setdefault(key, value)
        for key, writes in node.observations.items():
            holders = observed.get(key)
            if holders is None:
                holders = observed[key] = {}
            for holder, built_from, steps, observation in writes:
                # Each record holds its holder, so its id stays its own while `observed` lives.
                if id(holder) not in holders:
                    holders[id(holder)] = _Held(holder, path, steps, observation, built_from, node)
        if (evidence := _active_evidence.get()) is not None:
            _merge_contributions(evidence.contributions, node.contributions)
        if (active_sources := _active_source_map.get()) is not None:
            for rel_path, digest in node.sources.items():
                _merge_source(active_sources, rel_path, digest)
        if recording:
            if has_witness:
                reads.append(((*path, "source"), _read_token(node.obj, "source")))
            for steps, owner, step in node.reads:
                try:
                    reads.append(((*path, *steps), _read_token(owner, step)))
                except _DeepInputRefusal as error:
                    # A value too deep to name refuses the stage, so these reads are never cached.
                    _report_refusal(str(error), downgradable=False, path=(*path, *steps))
        for refusal in node.refusals:
            _report_refusal(
                refusal.message,
                downgradable=refusal.downgradable,
                path=(*path, *refusal.path),
            )
        for steps, child in sorted(node.children, key=lambda edge: edge[0]):
            if id(child) not in seen:
                seen.add(id(child))
                queue.append((child, (*path, *steps)))
    index: _Reached | None = None
    for key, by_holder in observed.items():
        if len(by_holder) < 2:
            continue
        holders = list(by_holder.values())
        if not all(_same_observation(holders[0][3], other[3]) for other in holders[1:]):
            index = index or _Reached(reached)
            _report_refusal(_shared_key_message(key, holders, index), downgradable=True)
    return reads


# How a refusal's reach names each step (`_with_reach`), by the step's kind (`_read_step`).
_STEP_WORDS = {
    "g": "global '{}'",
    "c": "closure variable '{}'",
    "d": "the default of parameter '{}'",
    "a": "module attribute '{}'",
    "sub": "submodule '{}'",
    "ca": "class attribute '{}'",
    "n": "'{}' in its class statement",
    "np": "'{}' in its class statement",
    "m": "member '{}'",
    "b": "base {}",
    "ob": "base {} its class statement names",
    "fd": "the default of field '{}'",
    "bi": "module '{}' its body imports",
    "hc": "class {} of its type hints",
    "fc": "class {} of its field annotations",
    "lm": "its method '{}'",
    "lr": "member '{}'",
    "cls": "its class",
    "pf": "the partial's function",
    "pa": "argument {}",
    "pk": "keyword argument '{}'",
    "i": "item {}",
    "s": "set member {}",
    "k": "the value at key {}",
    "kk": "the key {}",
    "at": "attribute '{}'",
    "sl": "slot {}",
    "bv": "its built-in value",
    "ea": "its arguments",
    "ec": "its field '{}'",
    "mf": "the method's function",
    "ms": "the object the method is bound to",
    "cm": "its function",
    "pg": "the property's getter",
    "ps": "the property's setter",
    "pd": "the property's deleter",
    "cp": "its function",
    "wr": "the function it wraps",
    "ev": "its value",
    "df": "its default factory",
    "mp": "map {}",
    "nf": "item {}",
    "to": "its origin",
    "ta": "its arguments",
    "px": "the mapping it shows",
    "mc": "its model_config",
    "ns": "entry '{}' of its namespace",
    "sd": "the default of field '{}'",
    "cfg": "config field '{}'",
}


# How many ways a merged refusal lists (`_merged_refusals`); the rest are counted.
_REACHES_SHOWN = 3


def _with_reach(message: str, paths: list[tuple[str, ...]]) -> str:
    """Render a grouped refusal once, with its first distinct reach paths in first-seen order."""
    lines = list[str]()
    for path in paths:
        if not path:
            continue
        line = f"Reached through: {_reach_words(path)}."
        if line not in lines:
            lines.append(line)
    shown = lines[:_REACHES_SHOWN]
    if len(lines) > _REACHES_SHOWN:
        shown.append(f"Reached through {len(lines) - _REACHES_SHOWN} more paths too.")
    return display.rewrite_messages(_insert_reach, message, display.join("\n", shown))


def _insert_reach(message: str, reaches: str) -> str:
    head, newline, rest = message.partition("\n")
    return "\n".join([head, reaches] if reaches else [head]) + f"{newline}{rest}"


def _reach_words(path: tuple[str, ...]) -> str:
    """The steps of `path` in words (`_STEP_WORDS`), joined by arrows."""
    words = list[str]()
    for step in path:
        kind, _, arg = step.partition(":")
        phrase = _STEP_WORDS.get(kind, step)
        words.append(phrase.format(arg) if "{}" in phrase else phrase)
    return " -> ".join(words)


def _same_observation(first: _Observation, other: _Observation) -> bool:
    """Whether two objects hold the same under one value entry's key: equal written texts, or
    absences of one kind that carry the same name; an absence of a literal compares that
    literal as `equals_literal` does, so `{1, 9}` equals `{9, 1}` and `(1,)` does not equal
    `(True,)`."""
    if isinstance(first, str) or isinstance(other, str):
        return first == other
    if first.kind is not other.kind or first.name != other.name:
        return False
    return first.kind is not _AbsenceKind.LITERAL or equals_literal(first.literal, other.literal)


class _SharedKeyAdvice(enum.Enum):
    """The fix a shared-key refusal gives besides moving the value into the stage's StageParams,
    by what made its objects take one key (`_shared_key_message`), or why it gives only that one."""

    WRAPPER = "apply functools.wraps to the wrapper, so that it takes a key of its own"
    METHOD_WRAPPER = (
        "reach the wrapper through a module-level name instead of a method (it applies "
        + "functools.wraps already, which gives a wrapper reached through a method no key of its "
        + "own)"
    )
    RENAME = "rename the objects defined under one name, so that each has a name of its own"
    MODULE_NAME = "give each module a name of its own"
    OWN_DEFINITION = "give each object a definition of its own"
    CLASS_STATEMENT = "give each class a class statement under a name of its own"
    STAGE_PARAMS_ONLY = "Pivot cannot tell which of these objects to change"


def _shared_key_message(entry: str, holders: list[_Held], reached: _Reached) -> str:
    """The refusal of value entry `entry`, under which `holders` (distinct objects, each with what
    the join recorded of its write, `_Held`) hold different values: the key the writes are built
    from, or each one where they differ, each object's definition and reach, sorted by file and
    line, what owns them where that decides the fix, and the fix. It prints no value."""
    keys = sorted({held.key for held in holders})
    rows = sorted(
        (
            _definition_site(held.holder) or ("", 0),
            _reach_words((*held.path, *held.steps)),
            _definition_kind(held.holder),
            _definition_place(held.holder),
        )
        for held in holders
    )
    advice, note = _shared_key_fix(holders, keys, reached)
    lines = [
        display.compose(
            "- {place}: {what}, reached through {reach}",
            place=place,
            what=what,
            reach=reach or "the stage itself",
        )
        for _, reach, what, place in rows
    ]
    return display.compose(
        "{prefix}{count} objects {under} differ in entry '{entry}':\n"
        + "{objects}\n"
        + "Pivot records one value under a key, so a change to another object's value could "
        + "leave the stage cached with its old output.\n"
        + "{note}Fix: {advice}, {joiner} move the value into the stage's StageParams.\n"
        + "Making the values equal is no fix, by setting them or by binding one object to the "
        + "other: a lock or a run cache that an earlier Pivot wrote holds one object's value, "
        + "so an output made with the old values could come back.\n{suppression}",
        prefix=_stage_prefix(),
        count=len(holders),
        under=f"under the manifest key {_quoted(keys)}"
        if len(keys) == 1
        else f"with the manifest keys {_quoted(keys)}",
        entry=entry,
        objects=display.join("\n", lines),
        note=note,
        advice=advice.value,
        joiner="so" if advice is _SharedKeyAdvice.STAGE_PARAMS_ONLY else "or",
        suppression=_SUPPRESSION,
    )


def _quoted(keys: list[str]) -> str:
    quoted = [f"'{key}'" for key in keys]
    return quoted[0] if len(quoted) == 1 else f"{', '.join(quoted[:-1])} and {quoted[-1]}"


class _Party(typing.NamedTuple):
    """One object a shared-key refusal's fix is decided over (`_shared_key_fix`): an object the
    error lists or an owner of those objects, with its node, the key its writes are built from (an
    owner's own key) and what it holds in the entry."""

    obj: Any
    node: _Node
    key: str
    observation: _Observation


def _shared_key_fix(
    holders: list[_Held], keys: list[str], reached: _Reached
) -> tuple[_SharedKeyAdvice, str]:
    """The fix for `holders`, whose writes are built from `keys`, and the note that explains it
    (`_shared_key_message`)."""
    if all(key.startswith("module:") for key in keys):
        # A module holds one value of each global and attribute, so objects whose writes are all
        # built from module keys differ only where modules were loaded under one name.
        return _SharedKeyAdvice.MODULE_NAME, ""
    names = {key.partition(":")[2] for key in keys}
    # An entry's text is a name and an item, so names that differ nest and the shortest is the one
    # the others lie under: its own objects made them. One name's owners lie strictly above it.
    shared = min(sorted(names), key=len).split(".")
    owner_keys, owners = _shared_key_owners(
        shared if len(names) > 1 else shared[:-1], holders, reached
    )
    if owners:
        advice = _parties_advice(owners, reached.bound)
        if advice is _SharedKeyAdvice.STAGE_PARAMS_ONLY:
            return advice, ""
        return advice, display.compose(
            "They belong to {count} objects under the {noun} {key}, {where}.\n",
            count=len(owners),
            noun="key" if len(owner_keys) == 1 else "keys",
            key=_quoted(owner_keys),
            where=_owners_text([owner.obj for owner in owners], advice),
        )
    advice = _parties_advice(
        [_Party(held.holder, held.node, held.key, held.observation) for held in holders],
        reached.bound,
    )
    if advice is not _SharedKeyAdvice.OWN_DEFINITION:
        return advice, ""
    return advice, display.compose(
        "The {count} objects claim one definition, {place}.\n",
        count=len(holders),
        place=_definition_place(holders[0].holder),
    )


def _parties_advice(parties: list[_Party], bound: set[int]) -> _SharedKeyAdvice:
    """The fix for `parties`, by the first condition that holds: a wrapper's fix
    (`_wrapper_advice`, where `bound` holds the functions reached as bound methods); a class
    statement each, where all are classes with no class statement; a definition of its own, where
    all are of one kind at one source line; a rename, where two whose values differ are renamed
    apart (`_renamed_apart`). Where none holds, Pivot cannot tell which object to change. A fix
    that parts two of several objects leaves the others refused, and the error that follows gives
    their fix."""
    if advice := _wrapper_advice(parties, bound):
        return advice
    objects = [party.obj for party in parties]
    if all(isinstance(obj, type) and _has_no_source(obj) for obj in objects):
        return _SharedKeyAdvice.CLASS_STATEMENT
    sites = {_definition_site(obj) for obj in objects}
    if len(sites) == 1 and None not in sites and len({_object_kind(obj) for obj in objects}) == 1:
        return _SharedKeyAdvice.OWN_DEFINITION
    if any(
        _renamed_apart(first, other)
        for first, other in itertools.combinations(parties, 2)
        if not _same_observation(first.observation, other.observation)
    ):
        return _SharedKeyAdvice.RENAME
    return _SharedKeyAdvice.STAGE_PARAMS_ONLY


def _renamed_apart(first: _Party, other: _Party) -> bool:
    """Whether renaming one of `first` and `other` gives each a key of its own: their writes are
    built from different keys, which meet only in the entry's text, or they are definitions of one
    name at different places, each a source line or a class made without a class statement. A
    wrapper that wraps no function has a place Pivot cannot see, so it is parted by no rename."""
    if first.key != other.key:
        return True
    sites = [_definition_site(party.obj) for party in (first, other)]
    return sites[0] != sites[1] and all(
        site is not None or (isinstance(party.obj, type) and _has_no_source(party.obj))
        for site, party in zip(sites, (first, other), strict=True)
    )


def _node_key(node: _Node) -> str:
    """The manifest key of `node`'s code (`func:`, `class:`, `loader:`), with no hash of a class
    with no source."""
    prefix = {_NodeKind.FUNCTION: "func:", _NodeKind.CLASS: "class:"}.get(node.kind, "loader:")
    return prefix + node.key.partition("@")[0]


def _shared_key_owners(
    parts: list[str], holders: list[_Held], reached: _Reached
) -> tuple[list[str], list[_Party]]:
    """The keys and the distinct classes or functions of the outermost name that `parts` begins
    with, up to all of `parts`, under which two or more reached objects hold the objects of
    `holders` (`_shared_key_message`) and none holds two whose values differ: what made those
    values differ, so what decides the fix. Renaming one of two definitions parts the objects
    made under each, but not two that one definition made. Empty where no such name is shared."""
    for end in range(1, len(parts) + 1):
        holding = list[tuple[_Node, _Observation]]()
        parted = True
        for node in reached.by_key.get(".".join(parts[:end]), ()):
            under = reached.objects_under(node)
            held = [entry.observation for entry in holders if id(entry.holder) in under]
            if held:
                holding.append((node, held[0]))
                parted &= all(_same_observation(held[0], other) for other in held[1:])
        owners = dict[int, _Party]()
        for node, observation in holding:
            owner = _holder_of(node.obj)
            owners.setdefault(id(owner), _Party(owner, node, _node_key(node), observation))
        if parted and len(owners) > 1:
            return sorted({_node_key(node) for node, _ in holding}), list(owners.values())
    return [], []


def _object_kind(obj: Any) -> str:
    """Whether `obj` is a module, a class, a function (an `lru_cache` wrapper included) or an
    instance, the kinds whose definitions a refusal can compare."""
    if isinstance(obj, types.ModuleType):
        return "module"
    if isinstance(obj, type):
        return "class"
    if isinstance(obj, types.FunctionType) or type(obj) is _LRU_CACHE_TYPE:
        return "function"
    return "instance"


def _owners_text(owners: list[Any], advice: _SharedKeyAdvice) -> str:
    """Where `owners` are defined, for a refusal whose fix `advice` they decide."""
    if advice is _SharedKeyAdvice.CLASS_STATEMENT:
        return "which have no source line"
    if advice is _SharedKeyAdvice.OWN_DEFINITION:
        return f"which all claim one definition, {_definition_place(owners[0])}"
    sites = sorted({_definition_site(owner) or ("", 0): owner for owner in owners}.items())
    return f"defined at {', '.join(_definition_place(owner) for _, owner in sites)}"


def _wrapper_advice(parties: list[_Party], bound: set[int]) -> _SharedKeyAdvice | None:
    """The fix where a function of `parties`, whose writes are built from its own `func:` key,
    wraps another whose value differs, by the edges the walk recorded; the fix gives the wrapper a
    key of its own. A wrapper reached through a method (one of `bound`) keeps the key of the
    function it wraps whether or not it applies `functools.wraps`, also where it is reached
    another way too: where it applies it (its node a bound method with a `wr` edge to the other,
    itself or through an `lru_cache` wrapper), it is to be reached through a module-level name. A
    wrapper reached only otherwise and made without `functools.wraps` that holds the other
    (`_holds_another`) takes `functools.wraps`. None where no function wraps another."""
    wrappers = [
        (
            party,
            {
                id(other.obj)
                for other in parties
                if not _same_observation(party.observation, other.observation)
            },
        )
        for party in parties
        if isinstance(party.obj, types.FunctionType) and party.key.startswith("func:")
    ]
    if any(
        type(party.node.obj) is types.MethodType
        and any(
            inner == ("wr",) and _is_another(below, others) for inner, below in party.node.children
        )
        for party, others in wrappers
    ):
        return _SharedKeyAdvice.METHOD_WRAPPER
    if any(
        id(party.obj) not in bound and _holds_another(party.node, others)
        for party, others in wrappers
    ):
        return _SharedKeyAdvice.WRAPPER
    return None


def _is_another(node: _Node, others: set[int]) -> bool:
    """Whether `node`'s object, or the function it wraps where it is an `lru_cache` wrapper, is
    one of `others`."""
    targets = [node]
    if type(node.obj) is _LRU_CACHE_TYPE:
        targets += [below for inner, below in node.children if inner == ("wr",)]
    return any(id(_holder_of(target.obj)) in others for target in targets)


def _holds_another(node: _Node, others: set[int]) -> bool:
    """Whether `node` holds one of `others`: through the closure cells and defaults of `node` and
    of each node they reach, there as a partial's function or through an `lru_cache` wrapper. An
    object reached through a global is not held, and a module in a cell makes no node, so it is
    held by nothing."""
    seen = {id(node)}
    pending = [node]
    while pending:
        for steps, child in pending.pop().children:
            if not steps or not steps[0].startswith(("c:", "d:")) or id(child) in seen:
                continue
            if _is_another(child, others):
                return True
            seen.add(id(child))
            pending.append(child)
            if type(child.obj) is _LRU_CACHE_TYPE:
                pending.extend(below for inner, below in child.children if inner == ("wr",))
    return False


def _definition_site(obj: Any) -> tuple[str, int] | None:
    """Where `obj` is defined: its code's file, relative to the project root when inside it, and
    first line. A wrapper with no code of its own (an `lru_cache` wrapper) is defined where the
    function it wraps is, and has no such place once it wraps none; an instance is defined where
    its class is; a class with no class statement (`_has_no_source`) has no such place, so None; a
    module is defined by its file, from its first line, and one with no file has no such place."""
    if isinstance(obj, types.ModuleType):
        filename = getattr(obj, "__file__", None)
        return (_project_relative(filename), 1) if isinstance(filename, str) else None
    if type(obj) is _LRU_CACHE_TYPE:
        obj = getattr(obj, "__wrapped__", None)
        if obj is None:
            return None
    if isinstance(obj, types.FunctionType):
        code = obj.__code__
        return _project_relative(code.co_filename), code.co_firstlineno
    cls = obj if isinstance(obj, type) else type(obj)
    if _has_no_source(cls):
        return None
    name = _class_module(cls)
    module = sys.modules.get(name) if isinstance(name, str) else None
    filename = getattr(module, "__file__", None)
    line = _class_namespace(cls).get("__firstlineno__", 0)
    return _project_relative(filename if isinstance(filename, str) else "<unknown>"), line


def _definition_place(obj: Any) -> str:
    site = _definition_site(obj)
    return "no source line" if site is None else f"{site[0]}:{site[1]}"


def _definition_kind(obj: Any) -> str:
    """What `obj` is, for a refusal: a function or a class by module and qualified name (a class
    with no class statement says so), a module by its name, else an instance of its class."""
    if isinstance(obj, types.ModuleType):
        return f"module {obj.__name__}"
    if isinstance(obj, type):
        made = " made without a class statement" if _has_no_source(obj) else ""
        return f"class {_definition_ref(obj)}{made}"
    if isinstance(obj, types.FunctionType) or type(obj) is _LRU_CACHE_TYPE:
        return f"function {_definition_ref(obj)}"
    return f"{_definition_ref(type(obj))} instance"


def _merged_refusals(refusals: list[_Refusal]) -> list[str]:
    """Group unchanged refusal bodies and their structured paths before rendering any text."""
    reaches = dict[str, list[tuple[str, ...]]]()
    for refusal in refusals:
        paths = reaches.setdefault(refusal.message, [])
        if refusal.path not in paths:
            paths.append(refusal.path)
    return [_with_reach(message, paths) for message, paths in reaches.items()]


# What `_collected_capture_errors` joins a stage's refusals with, raised together: a blank line.
_REFUSAL_SEPARATOR: Final = "\n\n"


@contextlib.contextmanager
def _collected_capture_errors() -> Generator[None]:
    """Collect unsafe-capture errors and raise them together, unless a caller already does.

    Each projection reports the refusals of the nodes it reaches, so one variable read by a
    loader's `load()` and `save()`, or by one loader on two inputs, is reported several times,
    each with its reach; `_merged_refusals` names each refusal once, with its reaches.
    """
    if _capture_errors.get() is not None:
        yield
        return
    errors = list[_Refusal]()
    token = _capture_errors.set(errors)
    try:
        yield
    finally:
        _capture_errors.reset(token)
    if errors:
        raise exceptions.StageDefinitionError(
            display.join(_REFUSAL_SEPARATOR, _merged_refusals(errors))
        )


def without_stage_prefix(message: str, stage_name: str) -> str:
    """`message`, the error of a fingerprint of stage `stage_name`, for a caller that names the
    stage before it: each refusal in it (one, or several joined by `_REFUSAL_SEPARATOR`) that
    starts with the stage's name (`_prefix_of`) is given without that start, and all other text
    as it is."""
    return display.rewrite_messages(
        functools.partial(_remove_stage_prefix, prefix=_prefix_of(stage_name)), message
    )


def _remove_stage_prefix(message: str, *, prefix: str) -> str:
    return _REFUSAL_SEPARATOR.join(
        refusal.removeprefix(prefix) for refusal in message.split(_REFUSAL_SEPARATOR)
    )


def fingerprinting_failed(stage_name: str, error: Exception) -> exceptions.PivotError:
    """The error stage `stage_name`'s fingerprint fails with for `error`: it names the stage
    once, first, so a refusal that starts with the stage's name is given without it
    (`without_stage_prefix`)."""
    message = without_stage_prefix(display.text_of(error), stage_name)
    return exceptions.PivotError(
        display.compose(
            "Stage '{stage}': fingerprinting failed: {message}", stage=stage_name, message=message
        )
    )


def refuse(message: str) -> None:
    """Refuse the stage being fingerprinted: inside `stage_fingerprint_scope` the refusal is
    reported with the stage's other refusals when the scope ends, else it is raised now. Unsafe
    fingerprinting does not downgrade it (`loaded_source.check_worker_imports`)."""
    _record_refusal(message, downgradable=False)


def _record_refusal(message: str, *, downgradable: bool) -> None:
    """Refuse the stage with `message`. During a node's expansion the refusal is kept in that node,
    with the path to where it was made, and reported by each projection that reaches the node
    (`_project`): nothing that outlives the walk holds it. Elsewhere it is reported now
    (`_report_refusal`)."""
    expanding = _expanding.get()
    if expanding is None:
        _report_refusal(message, downgradable=downgradable)
        return
    expanding[0].refusals.append(_Refusal(_walk_path.get(), message, downgradable))


def _report_refusal(message: str, *, downgradable: bool, path: tuple[str, ...] = ()) -> None:
    """Collect the refusal and its absolute path, rendering only when it is reported."""
    if downgradable and _is_unsafe_fingerprinting_enabled():
        _unsafe_capture_warning.set(True)
        if (scope := _stage_scope.get()) is not None:
            scope["unsafe"] = True
        _logger.warning(_with_reach(message, [path]))
        return
    errors = _capture_errors.get()
    if errors is None:
        raise exceptions.StageDefinitionError(_with_reach(message, [path]))
    errors.append(_Refusal(path, message, downgradable))


class StageFingerprintScope(TypedDict):
    """What `stage_fingerprint_scope` learned about one stage's fingerprint."""

    unsafe: bool  # a refusal in it was downgraded to a warning by unsafe fingerprinting
    source_evidence: SourceEvidence
    foresee: lock.ForeseenStores | None


@contextlib.contextmanager
def stage_fingerprint_scope(
    stage_name: str,
    foresee: lock.ForeseenStores | None,
) -> Generator[StageFingerprintScope]:
    """Name the stage being fingerprinted, raise all of its unsafe-capture errors together, and
    report whether unsafe fingerprinting downgraded any of them to a warning (`unsafe`).

    Wraps a stage's manifest and its input and output loader fingerprints, so a refusal found
    in loader config is reported with the stage's own refusals. The loaders are walked in one
    node table (`_Walk`, `_loaders_walk`), so code two of them reach is walked once. Each
    workspace read inside goes through `foresee` (`located`): None means the run's disk.
    A prediction has a pass memo of its own, so none of its answers reach another stage or the
    run. Module lookups read downloaded archives from the same bundle's cache model.
    """
    scope = StageFingerprintScope(
        unsafe=False,
        source_evidence=SourceEvidence(
            loaded_source.source_revision(), {}, {}, {}, {}, {}, read_through=foresee
        ),
        foresee=foresee,
    )
    token = _current_stage_name.set(stage_name)
    scope_token = _stage_scope.set(scope)
    walk_token = _loaders_walk.set(_Walk())
    pass_token = None if foresee is None else _pass_memo.set({})
    try:
        with source_evidence() as evidence, _collected_capture_errors():
            scope["source_evidence"] = evidence
            yield scope
    finally:
        if pass_token is not None:
            _pass_memo.reset(pass_token)
        _loaders_walk.reset(walk_token)
        _stage_scope.reset(scope_token)
        _current_stage_name.reset(token)


def scope_view() -> state_dir_mod.View:
    """Where the stage being fingerprinted reads the workspace (`stage_fingerprint_scope`); the
    disk outside every scope."""
    return lock.view_of(scope_foresee())


def scope_foresee() -> lock.ForeseenStores | None:
    """The stage's prediction stores; None on the disk and outside every scope."""
    scope = _stage_scope.get()
    return None if scope is None else scope["foresee"]


def get_stage_fingerprint_cached(stage_name: str, func: Callable[..., Any]) -> dict[str, str]:
    """Compute a manifest and its source projection in one validated attempt."""
    owner = not _retrying.get()
    manifest, evidence = until_current(functools.partial(_cached_stage_manifest, stage_name, func))
    if owner:
        mark_source_trust(manifest, evidence.records)
    return manifest


def _cached_stage_manifest(stage_name: str, func: Callable[..., Any]) -> dict[str, str]:
    """Like get_stage_fingerprint, but with manifest-level caching.

    A hit skips the walk; `_try_manifest_cache_hit` says what it checks. On a miss the walk
    records every live value it reads, and the result is queued for `flush_and_close`, unless it
    read the workspace through a prediction's view (`scope_view`), which no other computation
    shares. The call holds one state-directory record (``state_dir.entry_invocation``), so one
    made by hand, outside every entry point, reads ``core.state_dir`` once, not at each cache
    lookup.
    """
    _t = metrics.start()
    revision = loaded_source.source_revision()
    with state_dir_mod.entry_invocation():
        # Try cache hit
        cached = _try_manifest_cache_hit(stage_name, func)
        if cached is not None:
            metrics.count("fingerprint.manifest_cache.hit")
            metrics.end("fingerprint.get_stage_fingerprint_cached", _t)
            return cached

        metrics.count("fingerprint.manifest_cache.miss")
        errors = _capture_errors.get()
        errors_before = len(errors) if errors is not None else 0
        unsafe_token = _unsafe_capture_warning.set(False)
        token = _current_stage_name.set(stage_name)
        try:
            # Compute with source tracking
            with _collecting_sources() as source_map, _collected_capture_errors():
                manifest, reads = _stage_manifest(func, recording=True)

            # Inside a stage_fingerprint_scope, refusals are raised later; never cache them.
            refused = errors is not None and len(errors) > errors_before
            state_dir = (
                None
                if _unsafe_capture_warning.get()
                or refused
                or _active_evidence_invalid()
                or scope_view() is not workspace.DISK
                else _producing_state_dir()
            )
            if state_dir is not None:
                _record_project_modules(source_map)
                key = _make_manifest_cache_key(stage_name, func)
                active = _active_evidence.get()
                value = json.dumps(
                    {
                        "m": manifest,
                        "s": source_map,
                        "r": [[list(path), read_token] for path, read_token in reads],
                        "o": _by_name_origins(manifest),
                        "u": _user_reads({} if active is None else active.located),
                        "p": source_provenance.source_descriptions(
                            loaded_source.snapshot(), {} if active is None else active.records
                        ),
                        "w": _serialized_contributions(
                            {} if active is None else active.contributions
                        ),
                    },
                    separators=(",", ":"),
                ).encode()
                if not _active_evidence_invalid() and loaded_source.source_revision() is revision:
                    with _pending_writes_lock:
                        _pending_manifest_writes.setdefault(
                            state_dir, list[tuple[bytes, bytes]]()
                        ).append((key, value))

            return manifest
        finally:
            _current_stage_name.reset(token)
            _unsafe_capture_warning.reset(unsafe_token)
            metrics.end("fingerprint.get_stage_fingerprint_cached", _t)


# The instructions that read a global by its name: `LOAD_GLOBAL` in a function, a lambda or a
# generator expression, `LOAD_NAME` in a class body, and `LOAD_FROM_DICT_OR_GLOBALS` in an
# annotation scope inside a class body (a `type` alias, a generic method's annotations).
_GLOBAL_READ_OPNAMES = frozenset(("LOAD_GLOBAL", "LOAD_NAME", "LOAD_FROM_DICT_OR_GLOBALS"))


def _collect_nested_code_globals(code: types.CodeType) -> frozenset[str]:
    """The names that the code nested in `code` reads as globals: in each code object that
    `code`'s constants hold (a nested function or class body, a lambda, a generator expression,
    an annotation scope), and in each one those hold, the names of its instructions that read a
    global by name (`_GLOBAL_READ_OPNAMES`), memoized per code object within `fingerprint_pass()`.

    A name `co_names` holds for any other instruction is no global read: an attribute (`split` in
    `w.split()` names no module-level `split`), a global the code only assigns or deletes, and a
    module it imports, which the walk tracks from the function's source (`_process_body_imports`).
    A class body's `LOAD_NAME` can name a variable of the class itself; the caller looks it up in
    the module's namespace all the same.

    List, dict and set comprehensions are inlined into the code that holds them (PEP 709), so
    they have no code object of their own: their reads are that code's.
    """
    return _memoized("nested-globals", code, lambda: _nested_code_global_reads(code))


def _nested_code_global_reads(code: types.CodeType) -> frozenset[str]:
    nested_globals = set[str]()
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            if const.co_names:
                nested_globals.update(
                    instruction.argval
                    for instruction in dis.get_instructions(const)
                    if instruction.opname in _GLOBAL_READ_OPNAMES
                )
            nested_globals.update(_collect_nested_code_globals(const))
    return frozenset(nested_globals)


def _nested_globals(
    code: types.CodeType, namespace: dict[str, Any], read: Collection[str]
) -> dict[str, Any]:
    """The globals the code nested in `code` reads (`_collect_nested_code_globals`), but the names
    `read`, which the caller took from `code`'s own: each in sorted order, with the value the
    namespace `namespace` holds under it, or `_UNREAD` when it holds none. What the walk
    (`_expand_function`) and the scan of a `@no_fingerprint` stage (`submodule_entries`) read
    beyond `code`'s own names."""
    return {
        name: _dict_get(namespace, name, _UNREAD)
        for name in sorted(_collect_nested_code_globals(code).difference(read))
    }


def _memoized_source[T](kind: str, func: Any, compute: Callable[[], T]) -> T:
    target = loaded_source.source_target(func, follow_wrapped=False)
    admission = _note_source(target).token
    if type(target) is not types.FunctionType:
        return _memoized(f"{kind}:object:{admission}", target, compute)
    # Retain the function as well as its code: namespace ids cannot be reused during this pass.
    kind = f"{kind}:function:{id(target.__globals__)}:{admission}"
    return _memoized(kind, target.__code__, lambda: (target, compute()))[1]


def _source_tree(func: Callable[..., Any]) -> ast.Module | None:
    """Parse `func`'s own source, without following a functools.wraps chain.

    None for a wrapper without code of its own (functools.cache): it has no source of its own.
    Within one `fingerprint_pass()` each source is parsed once and every stage that reaches it
    shares the tree. A function's or method's source is the lines its code object names
    (`co_filename`, `co_firstlineno`), so the closures one factory makes for each stage share one
    parse (`_function_code`); a wrapper's is its own code's; anything else, a class included, is
    parsed as itself. Each has a kind of its own, so no two of them share a tree. Callers only read
    it.
    """
    if hasattr(func, "__wrapped__"):
        code = getattr(func, "__code__", None)
        if not isinstance(code, types.CodeType):
            return None
        return _memoized_source(
            "source_tree:wrapper", func, lambda: _parse_source(func, follow_wrapped=False)
        )
    return _memoized_source("source_tree", func, lambda: _parse_source(func))


def _function_code(obj: object) -> types.CodeType | None:
    """The code object `inspect` reads the source of function or method `obj` from; None for
    anything else, a class that sets `__code__` or a callable instance included. The checks are by
    exact type (neither type can be subclassed), so no user `__class__` runs."""
    if type(obj) is types.MethodType:
        obj = obj.__func__
    return obj.__code__ if type(obj) is types.FunctionType else None


def _parse_source(
    target: Callable[..., Any] | types.CodeType, *, follow_wrapped: bool = True
) -> ast.Module | None:
    """The parse of `target`'s source; None when it has none or it does not parse. A source nested
    too deep to parse is refused by name (`_DeepInputRefusal`), which no memo keeps."""
    try:
        source = textwrap.dedent(loaded_source.getsource(target, follow_wrapped=follow_wrapped))
    except (OSError, TypeError):
        return None
    try:
        with gc_guard.pause_gc():
            return ast.parse(source)
    except SyntaxError:
        return None
    except RecursionError:
        depth_bound.reached()
        raise _DeepInputRefusal(_deep_source_message(target)) from None


def _deep_source_message(obj: Any) -> str:
    """The refusal of a function's, class's or code object's source too deep to fingerprint."""
    if isinstance(obj, type):
        name = _class_qualname(obj)
    elif isinstance(obj, types.CodeType):
        name = obj.co_qualname
    else:
        name = _get_qualname_for_cache(obj)
    return f"Source of '{name}' is nested too deep to fingerprint"


def _wrapped_source_tree(func: Callable[..., Any]) -> ast.Module | None:
    """Parse the source `inspect.getsource(func)` returns, stopped above a mark
    (`_source_object`): for a functools.wraps wrapper, the function at the end of its
    `__wrapped__` chain, or the user decorator above a marked function on that chain."""
    target = _source_object(func)
    if target is None:
        return None
    return _parse_source(target, follow_wrapped=False)


def _check_dynamic_name_access(
    func: Callable[..., Any], tree: ast.Module, *, dunder_import: bool = False
) -> None:
    """Refuse `getattr` with a computed name, `globals()`/`locals()`, and `x.import_module(...)`.

    With `dunder_import`, also refuse `__import__(...)` and `x.__import__(...)`. The
    `@fingerprint_by_name` decorator asks for this: the walk does not read a marked body, so
    the worker's stage-import check would count such an import of a user module on every run.
    Other dynamic imports are left to the worker's stage-import check, which makes a stage that
    loads uncovered user code at run time not reusable.
    """
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name):
            if node.func.id == "getattr" and len(node.args) >= 2:
                if not isinstance(node.args[1], ast.Constant):
                    message = (
                        f"'{getattr(func, '__qualname__', '?')}' uses getattr() "
                        + "with non-literal attribute. Use direct attribute access."
                    )
                    raise exceptions.StageDefinitionError(message)
            elif node.func.id in ("globals", "locals"):
                message = (
                    f"'{getattr(func, '__qualname__', '?')}' uses {node.func.id}() "
                    + "which bypasses fingerprint tracking."
                )
                raise exceptions.StageDefinitionError(message)
            dynamic = dunder_import and node.func.id == "__import__"
        elif isinstance(node.func, ast.Attribute):
            dynamic = node.func.attr == "import_module" or (
                dunder_import and node.func.attr == "__import__"
            )
        else:
            dynamic = False
        if dynamic:
            message = (
                f"'{getattr(func, '__qualname__', '?')}' uses dynamic imports. "
                + "Use static imports instead."
            )
            raise exceptions.StageDefinitionError(message)


def _current_node() -> _Node:
    """The node being expanded (`_expand`)."""
    return cast("tuple[_Node, _Walk]", _expanding.get())[0]


def _entries() -> dict[str, str]:
    """The entries of the node being expanded."""
    return _current_node().entries


def _write_value(key: str, text: str, *steps: str) -> None:
    """Write value entry `key` into the node being expanded, a second write of the key replacing
    the first, and observe it with the object that holds the value and the path of the write, the
    current path and `steps`, so that `_project` compares the values that distinct objects hold
    under one key, inside one node and across nodes."""
    node = _current_node()
    node.entries[key] = text
    _observe(node, key, text, steps)


def _write_absence(key: str, absence: _Absence, *steps: str) -> None:
    """Observe that the object being read holds the item of value entry `key` and writes nothing
    for it: `_project` compares the absence as it compares a value, and no manifest holds it."""
    _observe(_current_node(), key, absence, steps)


def _holder_of(obj: Any) -> Any:
    """The object that holds what `obj` writes: a bound method's defaults, cells and globals are
    its function's, so it is the function."""
    return obj.__func__ if type(obj) is types.MethodType else obj


def _observe(node: _Node, key: str, observation: _Observation, steps: tuple[str, ...]) -> None:
    holder = _value_holder.get()
    module = _globals_module.get()
    if isinstance(holder, types.ModuleType):
        built_from = f"module:{holder.__name__}"
    elif holder is not None:
        built_from = f"class:{_definition_ref(holder)}"
    elif module is not None:
        built_from = f"module:{module}"
    else:
        built_from = _node_key(node)
    path = _walk_path.get()
    record = (
        _holder_of(node.obj if holder is None else holder),
        built_from,
        (*path, *steps) if steps else path,
        observation,
    )
    writes = node.observations.get(key)
    if writes is None:
        node.observations[key] = [record]
    else:
        writes.append(record)


def _add_child(obj: Any, kind: _NodeKind, key: str) -> _Node:
    """The node of `obj` as `kind` (made with `key` when new), with an edge to it from the node
    being expanded at the current path."""
    node, walk = cast("tuple[_Node, _Walk]", _expanding.get())
    child = walk.node(obj, kind, key)
    node.children.append((_walk_path.get(), child))
    return child


def _add_callable(value: Any, binding_ref: str = "", *, in_value: bool = False) -> None:
    """Add an edge from the node being expanded to user function or class `value`, at the current
    path, with the expanding node's entry for it: `func:<key>` or `class:<key>`, its code hash, and
    the coverage of its module. A function is keyed by `_callable_ref` of the binding it is reached
    through (`binding_ref`), a class by `_class_key`; a node keeps the key it was made with. A
    class whose metaclass answers attribute reads with user code (`_attribute_hook`) is refused
    instead, before anything of it is read. Code too deep to key or hash is refused and still
    walked, with no entry, so the refusals of what it reaches show beside its own."""
    refusal: str | None = None
    if issubclass(type(value), type):
        if _attribute_hook(value) is not None:
            _record_refusal(_hooked_class_message(value), downgradable=True)
            return
        try:
            key = _class_key(value, in_value=in_value)
        except _DeepInputRefusal as error:
            refusal = str(error)
            key = f"{_definition_ref(value)}@{_TOO_DEEP}"
        prefix, kind = "class", _NodeKind.CLASS
        module_name = _class_module(value)
    else:
        prefix, kind = "func", _NodeKind.FUNCTION
        key = _callable_ref(value, binding_ref)
        module_name = getattr(value, "__module__", None)
    entries = _entries()
    if isinstance(module_name, str):
        _mark_module_covered(module_name, entries)
    digest = ""
    if refusal is None:
        try:
            digest = hash_function_ast(value)
        except _DeepInputRefusal as error:
            refusal = str(error)
    child = _add_child(value, kind, key)
    if refusal is not None:
        _record_refusal(refusal, downgradable=False)
        return
    entry = f"{prefix}:{child.key}"
    entries[entry] = digest
    _record_code_contribution(entry, value, digest)


def _record_code_contribution(key: str, obj: Any, digest: str) -> None:
    witness = _note_source(obj).witness
    owner = None if witness is None or witness.loaded.digest is None else witness.loaded.module
    _current_node().contributions.setdefault(key, {}).setdefault(owner, set[str]()).add(digest)


def _add_loader_class(loader_type: type, key: str) -> None:
    """Add an edge from the node being expanded to the node of pivot loader class `loader_type`
    (made with `key` when new), whose own entries are its `load`, `save` and `empty`
    (`_expand_loader_class`)."""
    _add_child(loader_type, _NodeKind.LOADER_CLASS, key)


def _check_dynamic_access(obj: Any, tree: ast.Module) -> None:
    """`_check_dynamic_name_access`, with its refusal kept with the stage's others."""
    try:
        _check_dynamic_name_access(obj, tree)
    except exceptions.StageDefinitionError as error:
        _record_refusal(display.text_of(error), downgradable=False)


def _closure_vars(func: Callable[..., Any]) -> inspect.ClosureVars:
    """Read a Python function's dependencies without dispatching to globals-dict overrides."""
    if type(func) is types.MethodType:
        func = cast("types.MethodType", func).__func__
    if type(func) is not types.FunctionType:
        raise TypeError("object is not a Python function")
    code = func.__code__
    nonlocals = {
        name: cell.cell_contents
        for name, cell in zip(code.co_freevars, func.__closure__ or (), strict=True)
    }
    namespace = func.__globals__
    builtin_namespace = _dict_get(namespace, "__builtins__", vars(builtins))
    if issubclass(type(builtin_namespace), types.ModuleType):
        builtin_namespace = _module_namespace(cast("types.ModuleType", builtin_namespace))
    elif type(builtin_namespace) is types.MappingProxyType:
        builtin_namespace = _proxied_mapping(builtin_namespace)
    if not issubclass(type(builtin_namespace), dict):
        builtin_namespace = {}
    globals_found = dict[str, Any]()
    builtins_found = dict[str, Any]()
    unbound = set[str]()
    names = set[str]()
    for instruction in dis.get_instructions(code):
        if instruction.opname == "LOAD_ATTR":
            unbound.add(instruction.argval)
        elif instruction.opname == "LOAD_GLOBAL":
            names.add(instruction.argval)
    for name in names:
        value = _dict_get(namespace, name, _UNREAD)
        if value is not _UNREAD:
            globals_found[name] = value
        elif (value := _dict_get(builtin_namespace, name, _UNREAD)) is not _UNREAD:
            builtins_found[name] = value
        else:
            unbound.add(name)
    return inspect.ClosureVars(nonlocals, globals_found, builtins_found, unbound)


def _expand_function(func: Callable[..., Any]) -> None:
    """Walk a function's globals, cells, defaults, hints and body imports.

    User wrappers also own their immediate targets and native settings. Library code keeps
    the main walk: no extra wrapper edges, and a C root walks its terminal Python body.
    """
    if _mark_decision(func) is _MarkDecision.BY_NAME:
        return
    user_code = is_user_code(func)
    tree: ast.Module | None = None
    if user_code:
        chain = wrapper_chain(func, stop=fingerprinted_by_name, follow_partials=True)
        next(chain)
        try:
            wrapped = next(chain, _UNREAD)
            for _ in chain:
                pass
        except _WrapperChainError as error:
            _record_refusal(display.text_of(error), downgradable=False)
            return
        if type(func) is _LRU_CACHE_TYPE:
            _record_read(func, "lc")
            settings = _read_step(func, "lc")
            binding = _current_node().key
            if settings is _UNREAD:
                _admit(_form(func, recording=True), binding, _bound_opaque_message(binding))
                return
            _write_value(
                f"default:{binding}.cache_parameters",
                xxhash.xxh64(_form(settings).text.encode()).hexdigest(),
            )
        if wrapped is not _UNREAD:
            _record_read(func, "wr")
            binding = f"{_current_node().key}.__wrapped__"
            stage_name = _current_stage_name.get() or "<unknown>"
            with _walking("wr"):
                if _is_user_class_instance(wrapped) and _mark_decision(wrapped) is None:
                    form = _form(wrapped, recording=True)
                    _write_value(f"default:{binding}", xxhash.xxh64(form.text.encode()).hexdigest())
                    _admit(form, binding, _bound_opaque_message(binding))
                else:
                    _process_captured_value(
                        "__wrapped__", binding, wrapped, func, stage_name, chain=None, default=True
                    )
        try:
            tree = _source_tree(func)
            check_tree = _wrapped_source_tree(func) if hasattr(func, "__wrapped__") else tree
        except _DeepInputRefusal as error:
            _record_refusal(str(error), downgradable=False)
            check_tree = None
        if check_tree is not None:
            _check_dynamic_access(func, check_tree)
    _t_closure = metrics.start()
    try:
        cached_closure = _getclosurevars_cache.get(func)
        if cached_closure is None or not loaded_source.entry_current(cached_closure, func):
            revision = loaded_source.source_revision()
            closure_vars = _closure_vars(func)
            _getclosurevars_cache[func] = loaded_source.cache_entry(
                func, closure_vars, revision=revision
            )
        else:
            closure_vars = cached_closure.value
    except (TypeError, AttributeError):
        metrics.end("fingerprint.getclosurevars", _t_closure)
        if not user_code:
            try:
                unwrapped = unwrap(func, stop=_stop_at_mark)
            except _WrapperChainError as error:
                _record_refusal(display.text_of(error), downgradable=False)
                return
            if unwrapped is not func and inspect.isfunction(unwrapped):
                _record_read(func, "u")
                if not fingerprinted_by_name(unwrapped):
                    with _walking("u"):
                        _add_child(unwrapped, _NodeKind.FUNCTION, _current_node().key)
        return
    metrics.end("fingerprint.getclosurevars", _t_closure)

    _process_closure_values(closure_vars.globals, func, prefix="g")
    _process_closure_values(closure_vars.nonlocals, func, prefix="c")
    # A builtin name is a global lookup that found nothing; a module may bind it at import.
    for name in closure_vars.builtins:
        if not name.startswith("__"):
            _record_read(func, f"g:{name}")

    # Discover globals referenced by nested functions/lambdas
    # (getclosurevars only sees the outer function's own bytecode)
    code_obj = getattr(func, "__code__", None)
    func_globals = getattr(func, "__globals__", None)
    if code_obj is not None and func_globals is not None:
        nested_globals_dict = dict[str, Any]()
        for name, value in _nested_globals(code_obj, func_globals, closure_vars.globals).items():
            if value is not _UNREAD:
                nested_globals_dict[name] = value
            elif not name.startswith("__"):
                _record_read(func, f"g:{name}")
        if nested_globals_dict:
            _process_closure_values(nested_globals_dict, func, prefix="g")

    _process_default_values(func)
    _process_type_hint_dependencies(func)
    if tree is not None:
        _process_body_imports(func, tree)


def _expand_class(cls: type) -> None:
    """The edges of a class node (`_Walk`): the names its statement's annotations use (`n:`,
    `np:`), each user class among its bases (`b:INDEX`) and among the bases its statement names
    that `__bases__` does not hold (`ob:INDEX`, a `TypedDict`'s), every callable member of its own
    namespace (`m:`), each class attribute a member reads through its receiver (`ca:`), its own
    dataclass field defaults (`fd:`), a pydantic model's schema and field defaults (`schema`,
    `fc:`, `sd:`), and for a class with no source the values its namespace holds (`ns:`). A
    library base, whose code is not walked, is read too, and its module recorded by name
    (`_reached_library_module`).

    Every class's bases are its edges, a class statement's or a `type()` class's alike, and its
    members are its own namespace's: a member it inherits is its base's, walked once under the
    base. So a stage that names a class and one that holds an instance of it walk it alike. A base
    is reached through `__bases__`, not by a name, so it is keyed as a class inside a value is
    (`_class_key`): two bases one factory made keep apart.
    """
    if is_user_code(cls):
        try:
            tree = _source_tree(cls)
        except _DeepInputRefusal as error:
            _record_refusal(str(error), downgradable=False)
        else:
            if tree is not None:
                _check_dynamic_access(cls, tree)
    _process_class_body_dependencies(cls)
    bases = _class_bases(cls)
    for index, base in enumerate(bases):
        if base is object:
            continue
        step = f"b:{index}"
        _record_read(cls, step)
        _class_edge(base, step, in_value=True)
    for index, base in enumerate(_statement_bases(cls)):
        if any(base is known for known in bases):
            continue
        step = f"ob:{index}"
        _record_read(cls, step)
        _class_edge(base, step, in_value=True)
    _process_user_methods(cls)
    _process_instance_class_attributes(cls)
    _process_dataclass_defaults(cls)
    if hasattr(cls, "model_fields"):
        _process_model_schema(cls)
    if _has_no_source(cls):
        _process_sourceless_namespace(cls)


def _statement_bases(cls: type) -> tuple[type, ...]:
    """The classes `cls`'s class statement names as its bases when `__bases__` holds others: a
    `TypedDict` or a `NamedTuple` keeps only `dict` or `tuple` there, and the bases it was written
    with in `__orig_bases__`. Read from its own namespace, so no code of its metaclass runs; a
    subscripted generic there is skipped, as its class is in `__bases__`."""
    written = _class_namespace(cls).get("__orig_bases__", ())
    if type(written) is not tuple:
        return ()
    return tuple(base for base in cast("tuple[Any, ...]", written) if issubclass(type(base), type))


def _class_edge(target: type, step: str, *, in_value: bool = False) -> None:
    """The edge `step` of the class node being expanded to class `target` (a base, or a class its
    statement's annotations name): a library class is not walked, and the library module whose
    code it runs is recorded by name (`_reached_library_module`); a user class is walked under
    `step` (`_add_callable`, keyed inside a value when `in_value`)."""
    if not is_user_code(target):
        _mark_by_name(_reached_library_module(target), _entries())
        return
    with _walking(step):
        _add_callable(target, in_value=in_value)


def _process_user_methods(cls: type) -> None:
    """Walk each callable member of user class `cls`'s own namespace as a stage helper
    (`_user_methods`), or refuse it as opaque state, keyed under the class's node."""
    class_ref = _current_node().key
    stage_name = _current_stage_name.get() or _class_qualname(cls)
    for label, member in _user_methods(cls):
        step = f"m:{label}"
        _record_read(cls, step)
        with _walking(step):
            binding_ref = f"{class_ref}.{label}"
            _process_captured_value(binding_ref, binding_ref, member, cls, stage_name, chain=None)


def _own_dataclass_fields(cls: type) -> tuple[Mapping[str, "dataclasses.Field[Any]"], list[str]]:
    """The dataclass fields `cls`'s own namespace declares, and their names in the order its
    annotations give; none for a class that declares no fields of its own (a base's fields are
    that base's, walked as the base: `_expand_class`)."""
    namespace = _class_namespace(cls)
    fields = namespace.get("__dataclass_fields__")
    if fields is None:
        return {}, []
    annotations = cast("Mapping[str, Any]", namespace.get("__annotations__", {}))
    return cast("Mapping[str, dataclasses.Field[Any]]", fields), list(annotations)


def _dataclass_field_value(cls: type, name: str) -> Any:
    """Return one dataclass field's default or factory, or `_UNREAD` when absent."""
    field = _own_dataclass_fields(cls)[0].get(name)
    if field is None:
        return _UNREAD
    if field.default is not dataclasses.MISSING:
        return field.default
    if field.default_factory is not dataclasses.MISSING:
        return field.default_factory
    return _UNREAD


def _dataclass_field_token(cls: type, name: str) -> str:
    """Return a stable token for a dataclass field's live default (its form) or factory."""
    field = _own_dataclass_fields(cls)[0].get(name)
    if field is None:
        return "absent"
    if field.default_factory is not dataclasses.MISSING:
        return _value_token(field.default_factory)
    if field.default is dataclasses.MISSING:
        return "absent"
    return f"field:{xxhash.xxh64(_form(field.default).text.encode()).hexdigest()}"


def _process_dataclass_defaults(cls: type) -> None:
    """Track each own dataclass field's class-level default (a `ClassVar`'s too) by its form
    (`_form`), and what it holds (`_admit`), or walk its default factory as a stage helper.

    The form holds no memory address and runs no code of the value: an `object()` sentinel is
    its type, a `__slots__` object its slots, a string, `bytes` or a path its content. A default
    the instance overrides is hashed too: a member may build an instance that takes it
    (`type(self)()`). A default holding a value whose state no form reads (a `random.Random`,
    whose state is in C) refuses the stage, naming the field."""
    fields, names = _own_dataclass_fields(cls)
    class_ref = _current_node().key
    stage_name = _current_stage_name.get() or _class_qualname(cls)
    for name in names:
        field = fields.get(name)
        if field is None:
            continue
        step = f"fd:{name}"
        _record_read(cls, step)
        binding_ref = f"{class_ref}.{name}"
        with _walking(step):
            if field.default is not dataclasses.MISSING:
                form = _form(field.default, recording=True)
                _write_value(f"default:{binding_ref}", xxhash.xxh64(form.text.encode()).hexdigest())
                message = _field_opaque_message(f"{_definition_ref(cls)}.{name}")
                _admit(form, binding_ref, message)
            elif field.default_factory is not dataclasses.MISSING:
                _process_captured_value(
                    binding_ref,
                    binding_ref,
                    field.default_factory,
                    cls,
                    stage_name,
                    chain=None,
                    default=True,
                )


def _class_member_parts(name: str, raw: Any) -> list[tuple[str, Any]]:
    """Return the concrete callable values one class-dict member can execute, decided on the
    member's real type, so no `__class__` it defines is read."""
    raw_type: type[Any] = type(raw)  # pyright: ignore[reportUnknownVariableType] - any class
    if raw_type is types.FunctionType:
        return [(name, raw)]
    if issubclass(raw_type, property) or raw_type is enum.property:
        return [(name, raw.fget), (f"{name}.fset", raw.fset), (f"{name}.fdel", raw.fdel)]
    if issubclass(raw_type, functools.cached_property):
        return [(name, cast("functools.cached_property[Any]", raw).func)]
    if issubclass(raw_type, (classmethod, staticmethod)):
        return [(name, raw.__func__)]
    if issubclass(raw_type, functools.partialmethod):
        return [
            (
                name,
                functools.partial(
                    cast("Callable[..., Any]", raw.func), *raw.args, **(raw.keywords or {})
                ),
            )
        ]
    if issubclass(raw_type, functools.singledispatchmethod):
        dispatcher = raw.dispatcher
        members = [(name, raw.func)]
        for registered_type, function in cast("Mapping[type, Any]", dispatcher.registry).items():
            if registered_type is object:
                continue
            label = f"{name}.register:{registered_type.__module__}.{registered_type.__qualname__}"
            members.append((label, function))
        return members
    return [(name, raw)]


def _is_user_source_file(filename: str) -> bool:
    """Whether a code object's filename names a source file that stands where the stage reads
    the workspace (`located`: through a prediction's view, a file a restore of the run's earlier
    writes leaves stands and one they remove does not) and is not library code
    (`is_library_file`). The read is recorded with the fingerprint, so a memo of it asks it
    again where the stage reads the workspace (`SourceEvidence.holds_through`). A library file
    is no user code whatever the read gives, so none is made for it; where its path cannot be
    resolved (`OSError`), the read comes first, so a file that does not stand answers False
    without raising."""
    try:
        library = is_library_file(filename)
    except OSError:
        return located(("file", filename)) and not is_library_file(filename)
    return not library and located(("file", filename))


def _function_module_from_globals(function: types.FunctionType) -> types.ModuleType | None:
    namespace = function.__globals__
    raw_name = _dict_get(namespace, "__name__")
    actual = sys.modules.get(raw_name) if type(raw_name) is str else None
    if (
        issubclass(type(actual), types.ModuleType)
        and _module_namespace(cast("types.ModuleType", actual)) is namespace
    ):
        return cast("types.ModuleType", actual)
    return next(
        (
            cast("types.ModuleType", candidate)
            for candidate in cast("dict[str, object]", sys.modules.copy()).values()
            if issubclass(type(candidate), types.ModuleType)
            and _module_namespace(cast("types.ModuleType", candidate)) is namespace
        ),
        None,
    )


def _written_in_user_source(function: types.FunctionType) -> bool:
    """Whether the function's own code should be treated as user source, not library or generated
    code."""
    filename = function.__code__.co_filename
    if _is_user_source_file(filename):
        return True
    if is_library_file(filename):
        # A borrowed library filename does not make user-module or detached globals library code.
        module = _function_module_from_globals(function)
        return module is None or is_user_code(module)
    witness = loaded_source.source_witness(function)
    # Recorded ZIP code has no filesystem file. Unknown code at a module origin must also be
    # walked so source admission can refuse it; that origin alone grants no source bytes.
    return witness is not None and (
        witness.loaded.digest is not None
        and not is_library_file(witness.loaded.filename)
        or loaded_source.has_module_origin(filename)
    )


def _user_member_value(value: Any) -> Any:
    """Return a class member that needs tracking, or `_UNREAD` when library machinery owns it.

    A member on a chain that holds a mark takes the mark decision (`_mark_decision`) before
    any unwrap. A member recorded by name, such as a marked `@contextmanager` or
    `@functools.cache` helper held as a class attribute, is returned, so its name is in the
    manifest. A member with a user class instance above the mark is returned too, so the walk
    refuses it rather than dropping it. Each unwrap below stops at a user decorator above a
    mark, or at the mark (`_stop_at_mark`), and a marked object it reaches is returned. A loop
    keeps the original member so its function node can refuse it by name.
    """
    if issubclass(type(value), types.DynamicClassAttribute):
        # This library descriptor holds executable code, not library-owned machinery.
        # Keep it so ordinary capture admission refuses it by its member name.
        return value
    decision = _mark_decision(value)
    if decision is _MarkDecision.BY_NAME or decision is _MarkDecision.REFUSED:
        return value
    if type(value) is types.MethodType and issubclass(type(value.__self__), type):
        function: Any = value.__func__
        while type(function) is types.MethodType and issubclass(type(function.__self__), type):
            function = function.__func__
        return value if _user_member_value(function) is not _UNREAD else _UNREAD
    if issubclass(type(value), functools.partial):
        return value
    if type(value) is types.FunctionType:
        if _written_in_user_source(value):
            return value
        try:
            unwrapped = unwrap(value, _stop_at_mark)
        except _WrapperChainError:
            return value  # Its function node owns the named refusal.
        if fingerprinted_by_name(unwrapped):
            return unwrapped
        if unwrapped is not value and inspect.isfunction(unwrapped):
            return value if _written_in_user_source(unwrapped) else _UNREAD
        return _UNREAD
    if issubclass(type(value), type):
        return value if is_user_code(value) else _UNREAD
    # A user class instance, decided on its real type, is kept when it is callable or a descriptor
    # (`__get__` on its class), and nothing of it is asked, so no `__getattr__` of it runs.
    if _is_user_class_instance(value):
        return value if callable(value) or _type_defines(_type_of(value), "__get__") else _UNREAD
    if _is_callable_instance(value) or _carries_instance(value):
        return value
    if callable(value):
        try:
            unwrapped = unwrap(value, _stop_at_mark)
        except _WrapperChainError:
            return value
        if fingerprinted_by_name(unwrapped):
            return unwrapped
        if unwrapped is not value and inspect.isfunction(unwrapped):
            return value if _written_in_user_source(unwrapped) else _UNREAD
    return _UNREAD


def _type_defines(cls: type[Any], name: str) -> bool:
    """Whether a class on `cls`'s real MRO holds `name` in its own namespace, as Python looks up a
    special method (`__get__`): read through `type`'s own descriptors, so nothing of an instance
    or of a metaclass runs."""
    return any(name in _class_namespace(klass) for klass in _class_mro(cls))


def _user_methods(cls: type) -> list[tuple[str, Any]]:
    """Trackable or refused callable members of user class `cls`'s own namespace, labelled for
    cache replay. A member `cls` inherits is its base's, walked under the base's node
    (`_expand_class`). The namespace is read through `type`'s own descriptor, so no code of the
    class's metaclass runs."""

    def collect() -> list[tuple[str, Any]]:
        found = list[tuple[str, Any]]()
        if not is_user_code(cls):
            return found
        # A snapshot, which `tuple` builds in C under the GIL: another thread (a pickle writes
        # `__slotnames__`) or a read the loop makes (`cls.__annotations__`) can add an entry
        # meanwhile.
        for name, raw in tuple(_class_namespace(cls).items()):
            for label, member in _class_member_parts(name, raw):
                if member is None:
                    continue
                value = _user_member_value(member)
                if value is not _UNREAD:
                    found.append((label, value))
        return found

    return _memoized("members", cls, collect)


class _BodyImport(typing.NamedTuple):
    """One name an import statement in a function body binds."""

    bound: str  # the name the statement binds in the body
    module: str  # the absolute name of the module the statement imports
    target: str  # the module `bound` names (`import`), or `module.attribute` (`from`)
    attribute: str | None  # the attribute of `module` a `from` import binds; None for `import`


def _body_imports(func: Callable[..., Any], tree: ast.Module) -> list[_BodyImport]:
    """Return imports in `func`'s own body, resolving relative names without executing them."""
    globals_dict = getattr(func, "__globals__", {})
    package = _dict_get(globals_dict, "__package__")
    found = list[_BodyImport]()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname is not None:
                    found.append(_BodyImport(alias.asname, alias.name, alias.name, None))
                else:
                    top = alias.name.partition(".")[0]
                    found.append(_BodyImport(top, alias.name, top, None))
        elif isinstance(node, ast.ImportFrom):
            try:
                module = importlib.util.resolve_name(
                    "." * node.level + (node.module or ""), package
                )
            except (ImportError, ValueError):
                continue
            for alias in node.names:
                bound = alias.asname or alias.name
                found.append(_BodyImport(bound, module, f"{module}.{alias.name}", alias.name))
    return found


def _body_import_module(name: str) -> types.ModuleType | None:
    """Return an already-loaded user module without executing an import."""
    module = sys.modules.get(name)
    return module if isinstance(module, types.ModuleType) and is_user_code(module) else None


def _module_spec_without_import(
    name: str,
    *,
    foresee: lock.ForeseenStores | None,
    observe: Callable[[str, str, object], None] | None = None,
) -> importlib.machinery.ModuleSpec | None:
    """Resolve `name` through finders without running package initializers, the filesystem
    finder reading through `foresee`, including its model of downloaded archives.

    A top-level name the filesystem finder does not locate is asked of every `sys.meta_path`
    finder (`view_finder.meta_path_spec`): an editable install's finder (setuptools' PEP 660)
    locates its package this way. `find_spec` runs no package initializer for a top-level name,
    but a finder may import modules of its own (setuptools' distutils shim imports
    `setuptools._distutils`). A finder that raises is treated as not finding the name, so the
    lookup never refuses a stage over an error in a finder.

    A loaded package is taken from `sys.modules`; through a prediction's view, a loaded
    namespace package (one whose search path is the import system's own, not a list) has the
    portions the run computes again after its writes (`view_finder.namespace_spec`).
    """
    path: Sequence[str] | None = None
    spec: importlib.machinery.ModuleSpec | None = None
    parts = name.split(".")
    for index in range(len(parts)):
        try:
            spec = _part_spec(".".join(parts[: index + 1]), path, foresee, observe=observe)
        except Exception as error:  # noqa: BLE001 - any finder error means "not found"
            depth_bound.reached_if(error)
            spec = None
        if spec is None:
            return None
        path = spec.submodule_search_locations
        if index + 1 < len(parts) and path is None:
            return None
    return spec


def _part_spec(
    name: str,
    path: Sequence[str] | None,
    foresee: lock.ForeseenStores | None,
    *,
    observe: Callable[[str, str, object], None] | None = None,
) -> importlib.machinery.ModuleSpec | None:
    """One step of `_module_spec_without_import`: the spec of `name`, a top-level name (no
    `path`) or a submodule searched in its package's directories `path`."""
    loaded = sys.modules.get(name)
    if not isinstance(loaded, types.ModuleType):
        spec = view_finder.path_spec(name, path, foresee, observe=observe)
        if spec is None and path is None:
            return view_finder.meta_path_spec(name, foresee, observe=observe)
        return spec
    spec = getattr(loaded, "__spec__", None)
    if not isinstance(spec, importlib.machinery.ModuleSpec):
        return None
    if foresee is None or not import_origin.recomputed(spec):
        return spec
    return view_finder.namespace_spec(name, path, foresee, observe=observe)


def _mark_module_covered(module_name: str, manifest: dict[str, str]) -> None:
    """Record that this manifest covers user module `module_name` and its user packages.

    The worker compares the user modules a stage imports with these entries.
    """
    parts = module_name.split(".")
    for index in range(1, len(parts) + 1):
        name = ".".join(parts[:index])
        module = sys.modules.get(name)
        if isinstance(module, types.ModuleType) and is_user_code(module):
            manifest.setdefault(f"module:{name}", "")


def _loader_entry(key: str, outputs: Collection[str]) -> str | None:
    """The key of a loader's own manifest (`get_loader_fingerprint`) that `key` holds in a stage
    manifest (`merge_loader_fingerprint`), or None: `dep:<dependency>:KEY`, a dependency named by
    its parameter (`name` or `name[i]`, no `:`), or `out:<output>:KEY`, `<output>` one of the
    stage's `outputs` (`types.identity_key`: its stage, or its stage and field, neither with a
    `:`). Those names end the prefix, not the key after it, so no parameter, field or stage named
    like a kind of entry (`module`, `byname`, `func`, ...) is read as one."""
    if key.startswith("dep:"):
        _dependency, colon, entry = key.removeprefix("dep:").partition(":")
        return entry if colon else None
    if not key.startswith("out:"):
        return None
    stage, colon, entry = key.removeprefix("out:").partition(":")
    if not colon:
        return None
    if stage in outputs:
        return entry
    field, colon, entry = entry.partition(":")
    return entry if colon and f"{stage}:{field}" in outputs else None


def manifest_entries(manifest: Mapping[str, str], outputs: Collection[str]) -> Iterator[str]:
    """Each entry of a stage manifest as the walk that made it keyed it: a stage's own key as it
    is, and a loader's without its `dep:`/`out:` prefix (`_loader_entry`, which the stage's
    output keys `outputs` place). An entry's kind is its first segment, so no dependency, output,
    field or stage name is read as a kind."""
    for key in manifest:
        entry = _loader_entry(key, outputs) if key.startswith(("dep:", "out:")) else key
        if entry is not None:
            yield entry


def covered_user_modules(manifest: Mapping[str, str], outputs: Collection[str]) -> set[str]:
    """Names of the user modules a stage manifest covers: its `module:NAME` entries, the stage's
    own and its loaders' (`manifest_entries`, which the stage's output keys `outputs` place)."""
    return {
        entry.removeprefix("module:")
        for entry in manifest_entries(manifest, outputs)
        if entry.startswith("module:")
    }


def read_submodules(manifest: Mapping[str, str]) -> tuple[str, ...]:
    """The names of the submodules a stage reads through the library packages that hold them
    (`company.local` in `company.local.f()`, `_process_user_submodules`), sorted, so a package
    comes before its submodules: its `submodule:<name>` keys (`_add_submodule_read`), the stage's
    own and its loaders', which join the stage's without a prefix (`merge_loader_fingerprint`).
    The coordinator sends each with the stage, by name where cloudpickle pickles it by reference
    and as the module where it pickles it by value and Pivot's own pickler pickles it alone or
    refuses a value it holds (`executor.core._pickles_alone`), for its worker to bind on the
    package (`executor.core.add_sent_submodules`).
    A lock does not record these keys (`as_locked`), so the registry keeps the names beside the
    stage's fingerprint (`registry.RegistryStageInfo`)."""
    return tuple(
        sorted(key.removeprefix("submodule:") for key in manifest if key.startswith("submodule:"))
    )


def _add_submodule_read(entries: dict[str, str], name: str) -> None:
    """Record in a walk's `entries` that the stage reads submodule `name` through the library
    package that holds it: the key `submodule:<name>`, with an empty value."""
    entries.setdefault(f"submodule:{name}", "")


def _mark_by_name(module_name: object, manifest: dict[str, str]) -> None:
    """Record that a stage's worker imports module `module_name` by name to run code the walk
    does not hash: a library module read as a global or imported in a function body, the module
    that defines a callable recorded by name (`ext:`), or a library module the stage reaches by a
    class, a hint, a loader, a value or its own function (`_reached_library_module`).
    `loaded_source.check_worker_imports` compares each with the module the worker would import,
    and the manifest cache re-checks where each resolves (`_try_manifest_cache_hit`). A lock does
    not record these entries (`as_locked`)."""
    if isinstance(module_name, str) and module_name:
        manifest.setdefault(f"byname:{module_name}", "")


def _reached_library_module(value: object) -> str | None:
    """The name of the library module whose code a stage reaches through `value`, for its
    `byname:` entry (`_mark_by_name`), at each place where a stage reaches library code that no
    other entry names: a library base class, a library class in a type hint or a class-body
    annotation, a library class, instance, enum member or exception inside a value, a library
    loader class, a stage function that is library code, and a library callable whose `__module__`
    is not a string. The module named is the one `value` declares (`_declared_module`). When that
    is not a string (a class body that sets `__module__` to None), it is the library module that
    binds `value` under its own name (`_library_module`); a value that no loaded library module
    binds so gives None, and records nothing. None also for builtins and every other
    standard-library module (its top-level name is in `sys.stdlib_module_names`), and for a loaded
    module whose file lies in one of pivot's own packages (`_PIVOT_PACKAGE_DIRS`): no installed
    distribution of the user's comes from either, and a stage's `int` hints and `StageParams` base
    add no entry. A module that is not loaded has no file to decide by, so its name is kept."""
    module_name = _declared_module(value)
    if not isinstance(module_name, str):
        exporter = _library_module(value)
        module_name = exporter.__name__ if exporter is not None else None
    if not isinstance(module_name, str) or not module_name:
        return None
    if module_name.partition(".")[0] in sys.stdlib_module_names:
        return None
    module = sys.modules.get(module_name)
    if not issubclass(type(module), types.ModuleType):
        return module_name
    # Read through the module's namespace, so no code of a module subclass runs.
    file = _module_namespace(cast("types.ModuleType", module)).get("__file__")
    if isinstance(file, str) and _in_pivot_packages(file):
        return None
    return module_name


def _library_callable_module(value: object, module_name: str | None) -> str | None:
    """The name of the module a worker imports to run library callable `value`: `module_name`,
    the `__module__` its caller read and took as a module's name, or, when it took none (None),
    the library module that `_reached_library_module` gives, the one that binds `value` under its
    own name (scipy.special's ufuncs name no `__module__`), or None. Each caller reads and checks
    `__module__` its own way: a reader decides what a `__getattr__` that raises does, and a check
    (`isinstance` or `type(...) is str`) what a `str` subclass does."""
    if module_name is not None:
        return module_name
    return _reached_library_module(value)


@functools.lru_cache(maxsize=4096)
def _in_pivot_packages(file: str) -> bool:
    """Whether a module's `file`, resolved, lies in one of pivot's own packages
    (`_PIVOT_PACKAGE_DIRS`): decided once per file name per process, since every stage with a
    pivot loader reaches that loader's module again, inside a `fingerprint_pass()` or not, and
    no write of the run's changes pivot's own packages."""
    return _under_pivot_package_dirs(pathlib.Path(file).resolve())


def _by_name_entry(key: str) -> str | None:
    """The module a `byname:` entry names. Only a key that starts with `byname:` is one: a
    loader's `byname:` entries join the stage's own without a prefix (`merge_loader_fingerprint`),
    and each other key starts with a fixed kind (`self:`, `dep:`, `out:`, `wire:`, ...), so no
    dependency, output, stage or module name spells one."""
    if key.startswith("byname:"):
        return key.removeprefix("byname:")
    return None


def _left_out_of_lock(key: str) -> bool:
    """Whether a lock leaves out the manifest entry `key` (`as_locked`): a `byname:` entry
    (`_by_name_entry`) or a `submodule:` entry (`read_submodules`), each only ever a top-level key,
    as a loader's join the stage's without a prefix (`merge_loader_fingerprint`)."""
    return _by_name_entry(key) is not None or key.startswith("submodule:")


def by_name_modules(manifest: Mapping[str, str], outputs: Collection[str]) -> set[str]:
    """Names of the modules a stage's worker imports by name, as far as its manifest says: the
    user modules it covers (`covered_user_modules`, which the stage's output keys `outputs` place)
    and the `byname:` entries, its loaders' included."""
    names = covered_user_modules(manifest, outputs)
    names.update(_by_name_names(manifest))
    return names


def _by_name_names(manifest: Mapping[str, str]) -> list[str]:
    """The module each `byname:` entry of `manifest` names (`_by_name_entry`), in manifest
    order."""
    return [name for key in manifest if (name := _by_name_entry(key)) is not None]


def add_distribution_keys(manifest: dict[str, str]) -> None:
    """Add to a stage's merged `manifest` the `dist:` keys of the distributions its `byname:`
    modules (the stage's and its loaders') come from, and of those they depend on
    (`installed_distributions.distribution_keys`), and report each refusal it finds with the
    stage's others, its message started with the stage's name (`_stage_prefix`), as the other
    downgradable refusals start theirs: unsafe fingerprinting downgrades it to a warning, which
    then names the stage it lets run.

    A module's origin is the module this process holds, which is the code the walk saw
    (`loaded_source.check_worker_imports` refuses a worker that would import another), else where
    a worker would import it from, predicted without importing it (`loaded_source.worker_spec`,
    which gives the origin and the file at once). Beside it go the places of the module's file
    (`_places` of the module's file as its import located it, else of the predicted spec's): the
    file Pivot judges it by (`judged_file`) and every later file of its chain of links. In a venv
    uv links into its cache the origin lies in the cache, and only those files name the site
    directories and the package's directory where the chain of links reaches a library path,
    where another distribution may put a file. No origin is found when the manifest has no
    `byname:` entry, or when no distribution on the worker's path can give a key or a refusal
    (`installed_distributions.needs_origins`).

    Only library code is given (`_library_part`): a module whose file is user code, which the
    walk hashes or the user names by name (`@pivot.fingerprint_by_name`), is left out, and a
    namespace package keeps only its directories that are library paths (`is_library_path`, the
    rule `is_library_file` gives the files in them), and is left out when none is. So no
    distribution's RECORD, nor its lack of one, decides a file or a directory of user code: a
    project's `@pivot.fingerprint_by_name` helper whose file is user code, and the project's part
    of a namespace package shared with a library (in the project root, a `src/` directory, a
    `PYTHONPATH` entry), give no key and no refusal, as in pivot 0.10.4, whatever metadata lies
    beside them; a namespace package's directory under the interpreter's prefix (a `--target`
    install, pip's checkout in `<venv>/src`) is keyed and refused as one in site-packages is."""
    names = _by_name_names(manifest)
    if not names:
        return
    path = loaded_source.worker_path()
    pivot_dirs = _pivot_dir_names()
    keyed_index_distributions = config_io.get_keyed_index_distributions()
    if not installed_distributions.needs_origins(
        path,
        pivot_dirs,
        foresee=scope_foresee(),
        keyed_index_distributions=keyed_index_distributions,
    ):
        return
    modules = dict[str, installed_distributions.ReachedModule]()
    for name in names:
        module = sys.modules.get(name)
        if isinstance(module, types.ModuleType):
            reached = _held_module(module)
        else:
            reached = _library_part(*loaded_source.worker_spec(name))
        if reached is not None:
            modules[name] = reached
    found = installed_distributions.distribution_keys(
        modules,
        path,
        pivot_dirs,
        foresee=scope_foresee(),
        keyed_index_distributions=keyed_index_distributions,
    )
    prefix = _stage_prefix()
    for message in found.refusals:
        _report_refusal(prefix + message, downgradable=True)
    manifest.update(found.keys)


def _held_module(module: types.ModuleType) -> installed_distributions.ReachedModule | None:
    """What `installed_distributions` takes of the library code of a module this process holds
    (`_library_part`), from its origin (`import_origin.of_module`) and its file as its import
    located it (`import_origin.file_of_module`), found once per module object within one
    `fingerprint_pass()`."""
    return _memoized(
        "reached-module",
        module,
        lambda: _library_part(
            import_origin.of_module(module), import_origin.file_of_module(module)
        ),
    )


def _library_part(
    origin: import_origin.Origin | None, file: str | None
) -> installed_distributions.ReachedModule | None:
    """What `installed_distributions` takes of the library code of a module a stage reaches by
    name, whose origin is `origin` and whose file, as its import located it or would locate it, is
    `file` (`reached_module_of`). None for a module whose file is user code (`is_library_file`):
    the walk hashes it, or the user names it by name, so no installed distribution's RECORD
    decides it. A namespace package keeps only its directories that are library paths
    (`is_library_path`, of each directory as `import_origin` resolves it: the rule
    `is_library_file` gives the files in it, so a directory under the interpreter's prefix outside
    site-packages, as a `--target` install that a `.pth` file puts on `sys.path`, is kept as the
    same install in site-packages is), and gives None when none is, so the project's part of a
    namespace package it shares with a library (in the project root, a `src/` directory, a
    `PYTHONPATH` entry) is neither owned nor walked. Every other origin (a library file,
    built-in, frozen, no file, unknown, None) is given whole."""
    match origin:
        case ("namespace", *directories):
            library = tuple(
                directory for directory in directories if is_library_path(pathlib.Path(directory))
            )
            return reached_module_of(("namespace", *library), file) if library else None
        case ("file", _) if file is not None and not is_library_file(file):
            return None
        case _:
            return reached_module_of(origin, file)


def reached_module_of(
    origin: import_origin.Origin | None, file: str | None
) -> installed_distributions.ReachedModule:
    """What `installed_distributions` takes of a module a stage reaches by name, whose origin is
    `origin` and whose file, as its import located it or would locate it, is `file`: that origin
    and the places of `file` (`_places`: the file Pivot judges it by, `judged_file`, then every
    later file of its chain of links), none when it has no file. So the keys and the refusals
    name the site directories and the package directory where the chain of links reaches a
    library path. For a file whose path with its directory resolved is a library path already
    (every file of a venv, copied or linked into uv's cache), the first place is
    the file with its directory resolved and its last name kept. The one builder of both a
    module this process holds and one a
    worker would import (`loaded_source.worker_spec`), through `_library_part`."""
    return installed_distributions.ReachedModule(origin, () if file is None else _places(file))


def as_locked(manifest: Mapping[str, str]) -> dict[str, str]:
    """`manifest` as a lock records it: without the `byname:` and `submodule:` entries
    (`_left_out_of_lock`), which the worker-import check, the manifest cache and the coordinator
    read. They add nothing a lock would compare: a `byname:` entry names a module whose code no
    entry hashes, and a `submodule:` entry a submodule whose code and coverage its `func:` and
    `module:` entries already record. So a lock written before they existed stays current and an
    upgrade reruns nothing for them. Every `dep:` and `out:` entry stays, a dependency or output
    named `byname` or `submodule` included."""
    return {key: value for key, value in manifest.items() if not _left_out_of_lock(key)}


def _is_library_spec(spec: importlib.machinery.ModuleSpec) -> bool:
    """Whether a top-level module's spec locates library code, or no file: its origin by
    `is_library_file`, and the directories of a namespace package by `is_library_path`, resolved,
    since uv's symlink link mode keeps a site directory's directories real and links only files."""
    if spec.has_location and spec.origin is not None:
        return is_library_file(spec.origin)
    locations = list(spec.submodule_search_locations or ())
    if not locations:
        return True
    return all(is_library_path(pathlib.Path(location).resolve()) for location in locations)


def _unloaded_body_import_error(
    func: Callable[..., Any], module_name: str
) -> exceptions.StageDefinitionError:
    qualname = getattr(func, "__qualname__", "?")
    return exceptions.StageDefinitionError(
        f"'{qualname}' imports user module '{module_name}' in its body, but pipeline discovery "
        + "did not load it, so Pivot cannot fingerprint it without running it. "
        + "Fix: import it at module level (or in pipeline.py) so discovery loads it, "
        + "or move the value into the stage's StageParams."
    )


def _is_user_module_name(
    name: str,
    *,
    foresee: lock.ForeseenStores | None,
    observe: Callable[[str, str, object], None] | None = None,
) -> bool:
    """Whether `name` locates a user module through `foresee`, without importing its packages."""
    spec = _module_spec_without_import(name, foresee=foresee, observe=observe)
    return spec is not None and not _is_library_spec(spec)


def _locates_user_module(name: str) -> bool:
    """`_is_user_module_name` where the stage being fingerprinted reads the workspace, recorded
    as a workspace read (`located`)."""
    return located(("user", name))


def _process_body_imports(func: Callable[..., Any], tree: ast.Module) -> None:
    """Walk body imports of user modules discovery loaded; refuse unloaded user modules.

    Pivot never imports a module to fingerprint it: importing a module discovery did not load
    can run any code, so reading its source cannot decide its fingerprint. The refusal is kept
    with the stage's others (`_record_refusal`), and unsafe fingerprinting does not lift it. An
    unloaded module is looked for where the stage reads the workspace (`_locates_user_module`):
    in a prediction, a module a restore of the run's earlier writes leaves is found, as the run
    finds it at the stage's turn.
    """
    imports = _body_imports(func, tree)
    if not imports:
        return
    stage_name = _current_stage_name.get() or getattr(func, "__name__", "<unknown>")
    owner = _current_node().key
    entries = _entries()
    for body_import in imports:
        module = _body_import_module(body_import.module)
        if module is None:
            if _locates_user_module(body_import.module):
                error = _unloaded_body_import_error(func, body_import.module)
                _record_refusal(display.text_of(error), downgradable=False)
                continue
            _mark_by_name(body_import.module, entries)
            continue
        _mark_module_covered(body_import.module, entries)
        imported = f"bi:{body_import.module}"
        _record_read(func, imported)
        attribute = body_import.attribute
        if attribute is not None and not _names_submodule(module, attribute):
            with _walking(imported):
                step = f"a:{attribute}"
                _record_read(module, step)
                holder_token = _value_holder.set(module)
                try:
                    with _walking(step):
                        binding_ref = f"{module.__name__}.{attribute}"
                        _process_captured_value(
                            body_import.bound,
                            binding_ref,
                            getattr(module, attribute),
                            func,
                            stage_name,
                            chain=body_import.bound,
                        )
                finally:
                    _value_holder.reset(holder_token)
            continue
        target = _body_import_module(body_import.target)
        if target is None:
            if _locates_user_module(body_import.target):
                error = _unloaded_body_import_error(func, body_import.target)
                _record_refusal(display.text_of(error), downgradable=False)
                continue
            _mark_by_name(body_import.target, entries)
            continue
        step = f"bi:{body_import.target}"
        if step != imported:
            _record_read(func, step)
        with _walking(step):
            _process_captured_value(
                body_import.bound,
                f"{owner}.{body_import.bound}",
                target,
                func,
                stage_name,
                chain=body_import.bound,
            )


def _names_submodule(module: types.ModuleType, attribute: str) -> bool:
    """Whether `from module import attribute` binds a submodule: `module` lacks the attribute,
    so the import loads `module.attribute`, or the attribute is that submodule."""
    value = vars(module).get(attribute, _UNREAD)
    return value is _UNREAD or _is_submodule(module.__name__, attribute, value)


def _is_submodule(package_name: object, attribute: str, value: object) -> bool:
    """Whether `value`, which the namespace of the package named `package_name` holds under
    `attribute`, is that package's submodule `<package_name>.<attribute>`: a module whose own
    namespace names it so, read through `ModuleType`'s descriptor (`_module_namespace`), so no
    code of a module subclass runs."""
    if type(package_name) is not str or not issubclass(type(value), types.ModuleType):
        return False
    name = _module_namespace(cast("types.ModuleType", value)).get("__name__")
    return type(name) is str and name == f"{package_name}.{attribute}"


def bound_submodule(package: types.ModuleType, attribute: str) -> types.ModuleType | None:
    """The submodule `<package>.<attribute>` bound on package `package` under `attribute`, as its
    import binds it, or None: a plain module (`types.ModuleType` itself, not a subclass such as
    six's lazy `six.moves`, whose attributes can run code when read) whose own namespace names it so
    (`_is_submodule`), and which `sys.modules` holds under that name, so one an import session
    removed since (`discovery`) is not. Read through `ModuleType`'s descriptor
    (`_module_namespace`), so no `__getattr__` of the package runs and nothing is imported. The
    walk follows such a submodule (`_submodules_to_user_code`), and the coordinator sends it with
    the stage where `executor.core._sent_submodules` decides to (`read_submodules`)."""
    namespace = _module_namespace(package)
    value = namespace.get(attribute)
    name = namespace.get("__name__")
    if type(value) is not types.ModuleType or not _is_submodule(name, attribute, value):
        return None
    return value if sys.modules.get(f"{name}.{attribute}") is value else None


def _process_class_body_dependencies(cls: type) -> None:
    """Add an edge to each user class a class statement's annotations name (`n:NAME`, or
    `np:DOTTED` for `pkg.Type`), read in the namespace of the class's module, and record by name
    the module of each library class they name (`_reached_library_module`). Its bases are its
    `b:` edges (`_expand_class`), the classes `__bases__` holds, not the names its statement
    wrote."""
    try:
        source = loaded_source.getsource(cls)
    except (OSError, TypeError):
        return
    try:
        with gc_guard.pause_gc():
            tree = ast.parse(textwrap.dedent(source))
    except SyntaxError:
        return
    except RecursionError:
        depth_bound.reached()
        _record_refusal(_deep_source_message(cls), downgradable=False)
        return
    class_def = next((node for node in tree.body if isinstance(node, ast.ClassDef)), None)
    if class_def is None:
        return

    module_name = _class_module(cls)
    module = sys.modules.get(module_name) if type(module_name) is str else None
    if not issubclass(type(module), types.ModuleType):
        return
    ns = _module_namespace(cast("types.ModuleType", module))

    names = set[str]()
    dotted_refs = list[tuple[str, ...]]()

    for stmt in class_def.body:
        if isinstance(stmt, ast.AnnAssign):
            _collect_annotation_names(stmt.annotation, names, dotted_refs)

    for name in sorted(names):
        _record_read(cls, f"n:{name}")
        if name not in ns:
            continue
        value = ns[name]
        if not issubclass(type(value), type):
            continue
        _class_edge(value, f"n:{name}")

    for parts in dotted_refs:
        step = f"np:{'.'.join(parts)}"
        _record_read(cls, step)
        resolved = _resolve_dotted_path(parts, ns)
        if not issubclass(type(resolved), type):
            continue
        _class_edge(resolved, step)


def _collect_annotation_names(
    annotation: ast.AST, names: set[str], dotted_refs: list[tuple[str, ...]]
) -> None:
    """Add the names and dotted references in `annotation`, in source order, on an explicit stack,
    so an annotation nested deeper than the recursion limit hides none of them."""
    stack = [annotation]
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Subscript):
            stack.extend((node.slice, node.value))
        elif isinstance(node, ast.BinOp):
            stack.extend((node.right, node.left))
        elif isinstance(node, ast.Tuple):
            stack.extend(reversed(node.elts))
        elif isinstance(node, ast.Attribute):
            parts = _collect_dotted_path(node)
            if len(parts) >= 2:
                dotted_refs.append(parts)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            # Handle dotted string annotations like "pkg.Type" by treating as dotted ref
            if "." in node.value:
                parts = tuple(node.value.split("."))
                if len(parts) >= 2:
                    dotted_refs.append(parts)
            else:
                names.add(node.value)


def _collect_dotted_path(node: ast.Attribute) -> tuple[str, ...]:
    parts = [node.attr]
    current = node.value
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if isinstance(current, ast.Name):
        parts.append(current.id)
        return tuple(reversed(parts))
    return ()


def _resolve_dotted_path(parts: tuple[str, ...], ns: dict[str, Any]) -> Any:
    if parts[0] not in ns:
        return None
    obj = ns[parts[0]]
    for part in parts[1:]:
        obj = getattr(obj, part, None)
        if obj is None:
            return None
    return obj


def _method_function(method: Callable[..., Any]) -> Callable[..., Any]:
    """Return the underlying function behind a bound method."""
    return cast("Callable[..., Any]", getattr(method, "__func__", method))


def get_loader_fingerprint(loader: loaders.Writer[Any] | loaders.Reader[Any]) -> dict[str, str]:
    """Fingerprint a loader with fresh source and contribution evidence on every attempt."""
    owner = not _retrying.get()
    manifest, evidence = until_current(functools.partial(_loader_manifest, loader))
    if owner:
        mark_source_trust(manifest, evidence.records)
    return manifest


def _loader_manifest(loader: loaders.Writer[Any] | loaders.Reader[Any]) -> dict[str, str]:
    """Generate fingerprint manifest for a loader instance.

    Handles Reader, Writer, and Loader (which inherits from both) instances.
    Only fingerprints methods that exist on the handler type:
    - Reader: 'loader:<module>.<qualname>:load' + empty() if overridden
    - Writer: 'loader:<module>.<qualname>:save'
    - Loader: All of the above
    - Always: 'loader:<module>.<qualname>:config' for dataclass field values

    A user loader class's `load`, `save` and `empty`, the user members of the class that their
    code reaches (`_reachable_loader_members`: a helper `load` calls as `self.decorate()`, a
    property it reads, transitively), and the code its config fields hold (a function, a class,
    the class of an instance, another pivot loader, at any depth of the field's form: `_form`),
    are walked like stage helpers, so the module values they read are tracked or refused. A
    member no such code reads is not walked. Methods inherited from `pivot.loaders` are
    framework code and are only hashed. A config field that holds a value whose state no form
    reads refuses the stage.

    The loader is the root of a projection (`_project`) of the walk the loaders of a stage share
    (`_loaders_walk`), or of a walk of its own outside a stage's scope. A loader its own walk
    reaches again (its config holds it) is a node that exists, and code two loaders of a stage
    reach is walked once.
    """
    walk = _loaders_walk.get()
    if walk is None or walk.revision is not loaded_source.source_revision():
        walk = _Walk()
        if _loaders_walk.get() is not None:
            _loaders_walk.set(walk)
    root = walk.node(loader, _NodeKind.LOADER, _definition_ref(type(cast("object", loader))))
    walk.run()
    manifest = dict[str, str]()
    if _capture_errors.get() is not None:  # a stage's scope collects its refusals already
        _project(root, manifest)
        return manifest
    with _collected_capture_errors():
        _project(root, manifest)
    return manifest


def _expand_loader(loader: Any, key: str) -> None:
    """The edges of a loader node (`_Walk`), a loader a stage reads or writes through: its class
    (`cls`, a loader-class node: `_expand_loader_class`), and each config field (`cfg:NAME`), a
    value recorded by its form in `loader:<key>:config` (the hash of `loader_config_text`), whose
    code is walked and whose unreadable state refuses the stage (`_admit`)."""
    if _attribute_hook(_type_of(loader)) is not None:
        _record_refusal(_hooked_class_message(_type_of(loader)), downgradable=True)
        return
    with _walking("cls"):
        _add_loader_class(_type_of(loader), key)
    texts = list[str]()
    for name, form in _loader_config_forms(loader, recording=True):
        texts.append(f"{name}={form.text}")
        if not form.reports:
            continue  # nothing to act on (`_admit`): a scalar field, as most loaders' are
        binding = f"{key}.{name}"
        with _walking(f"cfg:{name}"):
            _admit(form, binding, _bound_opaque_message(binding))
    if texts:
        _write_value(f"loader:{key}:config", xxhash.xxh64(",".join(texts).encode()).hexdigest())


def _expand_loader_class(loader_type: type[Any], key: str) -> None:
    """The edges of a loader-class node (`_Walk`): the walks of its user-defined `load`, `save`
    and `empty` (`lm:NAME`) and of the members they reach (`lr:REF`,
    `_reachable_loader_members`), and the hashes of its `load`, `save` and overridden `empty`
    (`loader:<key>:load`, `:save`, `:empty`). A member the class itself defines is keyed under
    the node's key. The module of each library class on its MRO, a library loader class's own
    included, is recorded by name (`_reached_library_module`): the code those classes' methods
    call is not walked."""
    stage_name = _current_stage_name.get() or _class_qualname(loader_type)
    own = f"{_definition_ref(loader_type)}."
    for method_name in _LOADER_METHODS:
        method = _user_defined_method(loader_type, method_name)
        if method is not None:
            step = f"lm:{method_name}"
            _record_read(loader_type, step)
            with _walking(step):
                _add_callable(method, f"{key}.{method_name}")
    try:
        members = _reachable_loader_members(loader_type)
    except _DeepInputRefusal as error:
        # A member too deep to parse hides what it reads, so every member is walked, as for a
        # `self` no static form names; the refusal is that member's own.
        _record_refusal(str(error), downgradable=False)
        members = _all_loader_members(
            loader_type, _dataclass_field_names(loader_type), dict[int, bool]()
        )
    for ref, member in members:
        step = f"lr:{ref}"
        binding = f"{key}.{ref.removeprefix(own)}" if ref.startswith(own) else ref
        _record_read(loader_type, step)
        with _walking(step):
            _process_captured_value(binding, binding, member, loader_type, stage_name, chain=None)

    entries = _entries()
    for klass in _class_mro(loader_type):
        # A class whose plain metadata (a `str` label naming a loaded plain module whose
        # `__file__` is a `str` or absent) already makes `_reached_library_module` drop its entry
        # (the standard library, pivot's own packages) gets no entry whatever classifying it
        # decides, so it is not classified. Any other class is classified first and its module
        # read again for the entry, since classifying a class may run code that changes it.
        name = _class_module(klass)
        module = sys.modules.get(name) if type(name) is str else None
        if (
            type(module) is types.ModuleType
            and type(_module_namespace(module).get("__file__")) in (str, type(None))
            and _reached_library_module(klass) is None
        ):
            continue
        if not is_user_code(klass):
            _mark_by_name(_reached_library_module(klass), entries)

    # Use each method definition rather than a temporary bound method so the
    # weak AST hash cache retains the entry across loader fingerprint calls.
    methods = cast("Any", loader_type)
    # Each hash is inline, not in a helper function: a frame between this function and
    # `hash_function_ast` would lower the deepest source the base accepts.
    if _on_mro(loader_type, loaders.Writer):
        try:
            entries[f"loader:{key}:save"] = hash_function_ast(_method_function(methods.save))
        except _DeepInputRefusal as error:
            with _walking("lm:save"):
                _record_refusal(str(error), downgradable=False)

    # Fingerprint load() if this is a Reader
    if _on_mro(loader_type, loaders.Reader):
        try:
            entries[f"loader:{key}:load"] = hash_function_ast(_method_function(methods.load))
        except _DeepInputRefusal as error:
            with _walking("lm:load"):
                _record_refusal(str(error), downgradable=False)

        # Only fingerprint empty() if it's overridden in a Loader subclass
        if _on_mro(loader_type, loaders.Loader):
            for cls in _class_mro(loader_type):
                if cls is loaders.Loader:
                    # Reached Loader base class without finding override
                    break
                if "empty" in _class_namespace(cls):
                    # Found override in a subclass
                    try:
                        entries[f"loader:{key}:empty"] = hash_function_ast(
                            _method_function(methods.empty)
                        )
                    except _DeepInputRefusal as error:
                        with _walking("lm:empty"):
                            _record_refusal(str(error), downgradable=False)
                    break
    for method_name in _LOADER_METHODS:
        entry = f"loader:{key}:{method_name}"
        if entry in entries:
            method = _method_function(getattr(methods, method_name))
            if is_user_code(method):
                _record_code_contribution(entry, method, entries[entry])


def _loader_config_forms(loader: Any, *, recording: bool = False) -> list[tuple[str, "_Form"]]:
    """Each dataclass field of `loader`, a loader's config, with the form of its value
    (`recording` for the loader's node, which acts on them); a value too deep to write is named by
    its field (`_FormBuilder.text`)."""
    loader_name = _class_qualname(_type_of(loader))
    return [
        (
            field.name,
            _form(
                getattr(loader, field.name),
                recording=recording,
                subject=f"Config field '{field.name}' of loader '{loader_name}'",
            ),
        )
        for field in dataclasses.fields(loader)
    ]


def merge_loader_fingerprint(
    manifest: dict[str, str], prefix: str, loader: loaders.Writer[Any] | loaders.Reader[Any]
) -> None:
    """Add `loader`'s manifest (`get_loader_fingerprint`) to a stage's `manifest`: each entry
    under `prefix` (`dep:<parameter>:`, `out:<output>:`), but the `byname:` and `submodule:`
    entries as they are (`_merge_prefixed`)."""
    owner = not _retrying.get()
    entries, evidence = until_current(functools.partial(_loader_manifest, loader), prefix=prefix)
    if owner:
        mark_source_trust(entries, evidence.records)
    _merge_prefixed(manifest, prefix, entries)


def _merge_prefixed(manifest: dict[str, str], prefix: str, entries: Mapping[str, str]) -> None:
    """Add a loader's manifest `entries` to `manifest`, each under `prefix`, but the `byname:` and
    `submodule:` entries as they are. Those name modules the loader's code makes a worker import or
    find bound on its package, not the dependency, output or holder, so such an entry is only ever
    a top-level key (`_left_out_of_lock`), which a lock leaves out, and a dependency or output
    named `byname` or `submodule` keeps every entry of its own."""
    for key, value in entries.items():
        if _left_out_of_lock(key) or key.startswith(skip.UNREADABLE_SOURCE_KEY_PREFIX):
            manifest.setdefault(key, value)
        else:
            manifest[f"{prefix}{key}"] = value


def _is_pivot_loader_class(cls: type[Any]) -> bool:
    """Whether `cls` is a pivot loader class (`loaders.Reader` or `loaders.Writer`), decided by
    identity along its real MRO (`_class_mro`), so no code of its metaclass runs."""
    return any(klass is loaders.Reader or klass is loaders.Writer for klass in _class_mro(cls))


def _wraps_user_function(member: Any) -> bool:
    """Whether `member`'s wrapper chain reaches a user function, or fails chain validation."""
    try:
        return any(
            type(function) is types.FunctionType and is_user_code(function)
            for function in wrapper_chain(member, stop=fingerprinted_by_name, follow_partials=True)
        )
    except _WrapperChainError:
        return True


def _is_user_class(cls: type[Any]) -> bool:
    """Whether the module label or actual source and methods establish user-class origin."""
    name = _class_module(cls)
    module = sys.modules.get(name) if type(name) is str and name != "builtins" else None
    if module is not None and is_user_code(module):
        return True
    witness = loaded_source.source_witness(cls)
    if witness is not None and witness.loaded.digest is not None:
        return not is_library_file(witness.loaded.filename)
    # Assigning __module__ removes __firstlineno__ in CPython. Its real functions retain their
    # own globals and provenance even after that assignment removes the class marker.
    for klass in _class_mro(cls):
        if klass is object:
            continue
        # A snapshot, as in `_user_methods`: another thread can add an entry meanwhile.
        for label, raw in tuple(_class_namespace(klass).items()):
            # `_class_member_parts` returns a member of an exact type in the table unchanged, and
            # none of the forms tested below takes it, so skipping it keeps every verdict.
            raw_type: type[Any] = type(raw)  # pyright: ignore[reportUnknownVariableType] - any class
            if id(raw_type) in _CODE_FREE_MEMBER_TYPE_IDS:
                continue
            if raw_type is types.FunctionType:
                if is_user_code(raw) or (hasattr(raw, "__wrapped__") and _wraps_user_function(raw)):
                    return True
                continue
            for _, member in _class_member_parts(label, raw):
                if type(member) is types.FunctionType:
                    # The wrapper follower's first test, made without its generators. A function
                    # that is not user code needs the follower only when it wraps another, read
                    # after that test as the follower reads it; the follower's own first test of
                    # it is then a hit of `is_user_code`'s cache.
                    if is_user_code(member):
                        return True
                    if not hasattr(member, "__wrapped__"):
                        continue
                elif type(member) not in (types.MethodType, _LRU_CACHE_TYPE) and (
                    not issubclass(type(member), functools.partial)
                ):
                    continue
                if _wraps_user_function(member):
                    return True
    return False


def loader_config_text(loader: loaders.Writer[Any] | loaders.Reader[Any]) -> str:
    """Return a loader's dataclass field values as `name=<form text>` (`_form`), comma-joined.

    This is the text hashed as `loader:<module>.<qualname>:config`. It does not depend on
    PYTHONHASHSEED or object identity: a function in a field is its definition and code hash,
    so a loader re-created by importing its pipeline file again gives the same text.
    """
    # Cast to Any for dataclass introspection - loader is a dataclass but generic params are unknown
    forms = _loader_config_forms(cast("Any", loader))
    return ",".join(f"{name}={form.text}" for name, form in forms)


def _user_defined_method(cls: type, name: str) -> Callable[..., Any] | None:
    """Return the function behind `cls`'s nearest `name` attribute when user code defines it,
    found along its real MRO (`_class_mro`, `_class_namespace`)."""
    for klass in _class_mro(cls):
        namespace = _class_namespace(klass)
        if name in namespace:
            member = namespace[name]
            function = getattr(member, "__func__", member)
            if inspect.isfunction(function) and is_user_code(function):
                return function
            return None
    return None


_LOADER_METHODS = ("load", "save", "empty")


def _reachable_loader_members(loader_type: type) -> list[tuple[str, Any]]:
    """The user members of a loader class that its user-defined `load`, `save` and `empty`
    reach, each with its manifest reference (`<module>.<defining class>.<label>`).

    Code reaches a member through the method's first parameter (`self`, or `cls`) in each
    static form (`_member_reads`): `self.<name>`, `getattr(self, "<name>")`,
    `type(self).<name>` and `self.__class__.<name>`, `super().<name>`, and the dunder methods a
    builtin call on `self` runs (`str(self)` runs `__str__`). The functions such names hold reach
    further: a helper method, a property's getter and setter, a static or class method, and
    the function a `functools.wraps` wrapper wraps. A name is looked up on the class's MRO as
    Python looks it up, from after the defining class for `super()`. A class constant read so
    (`self.SUFFIX`) is a value the walk records or refuses as it does a global. A dataclass
    field is config (`loader_config_text`), not a member; a name a library class answers is
    framework code. A member no reaching code reads is not walked, so an unused helper adds no
    entry and no refusal.

    When reaching code uses `self` in a way no static form names (`self` passed to another
    function, `vars(self)`, an operator, `type(self)(...)`), any member may run, so every user
    member of the class is walked (`_all_loader_members`).

    A `__wrapped__` chain that loops is refused by its function node before code expansion.
    """

    def collect() -> list[tuple[str, Any]]:
        mro = _class_mro(loader_type)
        fields = _dataclass_field_names(loader_type)
        user_classes = dict[int, bool]()
        found = list[tuple[str, Any]]()
        seen = set[tuple[int, str]]()
        work = list[tuple[Any, type, bool]]()  # a function, its class, whether it takes self
        for name in _LOADER_METHODS:
            resolved = _loader_member(mro, name, 0, fields, user_classes)
            if resolved is None:
                continue
            owner, raw = resolved
            seen.add((id(owner), name))
            function = getattr(raw, "__func__", raw)
            if inspect.isfunction(function):
                work.extend(_member_functions(function, owner, raw))
        while work:
            function, defined_in, takes_self = work.pop()
            tree = _source_tree(function)
            if tree is None:
                continue
            reads, dynamic = _member_reads(tree, takes_self)
            if dynamic:
                return _all_loader_members(loader_type, fields, user_classes)
            for via_super, name in reads:
                start = _mro_index(mro, defined_in) + 1 if via_super else 0
                resolved = _loader_member(mro, name, start, fields, user_classes)
                if resolved is None:
                    continue
                owner, raw = resolved
                if (id(owner), name) in seen:
                    continue
                seen.add((id(owner), name))
                owner_ref = _definition_ref(owner)
                for label, value in _member_values(name, raw):
                    found.append((f"{owner_ref}.{label}", value))
                    if inspect.isfunction(value):
                        work.extend(_member_functions(value, owner, raw))
        return found

    return _memoized("loader-members", loader_type, collect)


def _dataclass_field_names(cls: type) -> set[str]:
    """The names of a dataclass's fields; empty for any other class."""
    if not dataclasses.is_dataclass(cls):
        return set[str]()
    return {field.name for field in dataclasses.fields(cls)}


def _member_values(name: str, raw: Any) -> list[tuple[str, Any]]:
    """The values of one class-dict member the walk records: each callable part it can run
    that user code owns (`_class_member_parts`, `_user_member_value`), or the member itself
    when it is a plain value (a class constant), which the walk records or refuses as it does
    a global (`_process_captured_value`)."""
    values = list[tuple[str, Any]]()
    for label, member in _class_member_parts(name, raw):
        if member is None:
            continue
        value = _user_member_value(member)
        if value is not _UNREAD:
            values.append((label, value))
        elif not callable(member) and not _type_defines(_type_of(member), "__get__"):
            values.append((label, member))
    return values


def _member_functions(function: Any, owner: type, raw: Any) -> list[tuple[Any, type, bool]]:
    """The Python bodies a member's wrapper chain reaches, with their class and receiver mode.

    Follow native caches, partialmethod targets and Python wrappers up to a by-name mark.
    A wrapper that only forwards `*args` names no member and receives the instance unnamed,
    which `_member_reads` would read as a dynamic use, so its body is skipped here.
    """
    takes_self = not isinstance(raw, staticmethod)
    functions = list[tuple[Any, type, bool]]()
    try:
        for current in wrapper_chain(function, stop=fingerprinted_by_name, follow_partials=True):
            if not inspect.isfunction(current):
                if type(current) is _LRU_CACHE_TYPE or type(current) is functools.partial:
                    continue
                break
            if fingerprinted_by_name(current):
                break
            forwards = hasattr(current, "__wrapped__") and current.__code__.co_argcount == 0
            if not forwards and (current is function or _written_in_user_source(current)):
                functions.append((current, owner, takes_self))
    except _WrapperChainError:
        pass  # The member's function node owns the named refusal.
    return functions


def _mro_index(mro: tuple[type, ...], cls: type) -> int:
    """The position of `cls` on `mro`, found by identity: `tuple.index` would ask `==`, which a
    metaclass can define."""
    return next(index for index, klass in enumerate(mro) if klass is cls)


def _is_user_loader_class(klass: type, user_classes: dict[int, bool]) -> bool:
    key = id(klass)
    if key not in user_classes:
        user_classes[key] = is_user_code(klass)
    return user_classes[key]


def _all_loader_members(
    loader_type: type, fields: set[str], user_classes: dict[int, bool]
) -> list[tuple[str, Any]]:
    """Every user member of a loader class but `load`, `save` and `empty` (which the loader's
    walk hashes itself) and its dataclass fields: each callable part user code owns and each
    plain value (`_member_values`) that a user class on the MRO defines and no earlier class
    overrides, under its defining class. Dunder values (`__module__`, `__dataclass_fields__`)
    and the ABC machinery's cache (`_abc_impl`) are the class machinery's, not members;
    user-defined dunder methods are members."""
    found = list[tuple[str, Any]]()
    seen = set[str]()
    for klass in loader_type.__mro__:
        # A snapshot, as in `_user_methods`, so each name keeps the value read with it: another
        # thread can add or delete an entry meanwhile.
        members = [(name, raw) for name, raw in tuple(vars(klass).items()) if name not in seen]
        seen.update(name for name, _ in members)
        if not _is_user_loader_class(klass, user_classes):
            continue
        owner_ref = _definition_ref(klass)
        for name, raw in members:
            if name in _LOADER_METHODS or name in fields or name == "_abc_impl":
                continue
            for label, value in _member_values(name, raw):
                if name.startswith("__") and name.endswith("__") and not callable(value):
                    continue
                found.append((f"{owner_ref}.{label}", value))
    return found


def _loader_member(
    mro: tuple[type, ...],
    name: str,
    start: int,
    fields: set[str],
    user_classes: dict[int, bool],
) -> tuple[type, Any] | None:
    """The user class on `mro[start:]` that holds `name` and the raw member it holds, as an
    attribute lookup finds it; None for a dataclass field, an absent name, or a name a library
    class holds first."""
    if name in fields:
        return None
    for klass in mro[start:]:
        if name in vars(klass):
            return (
                (klass, vars(klass)[name]) if _is_user_loader_class(klass, user_classes) else None
            )
    return None


# The dunder methods a builtin call on an instance runs, by the builtin's name; a call of any
# other function on `self` is a dynamic use (`_member_reads`).
_BUILTIN_DUNDERS: dict[str, tuple[str, ...]] = {
    "str": ("__str__", "__repr__"),
    "repr": ("__repr__",),
    "ascii": ("__repr__",),
    "format": ("__format__", "__str__", "__repr__"),
    "print": ("__str__", "__repr__"),
    "len": ("__len__",),
    "bool": ("__bool__", "__len__"),
    "hash": ("__hash__",),
    "iter": ("__iter__", "__getitem__"),
    "next": ("__next__",),
    "reversed": ("__reversed__", "__len__", "__getitem__"),
    "int": ("__int__", "__index__", "__trunc__"),
    "float": ("__float__", "__index__"),
    "complex": ("__complex__", "__float__", "__index__"),
    "abs": ("__abs__",),
    "round": ("__round__",),
    "list": ("__iter__", "__getitem__", "__len__"),
    "tuple": ("__iter__", "__getitem__", "__len__"),
    "set": ("__iter__", "__getitem__"),
    "frozenset": ("__iter__", "__getitem__"),
    "sorted": ("__iter__", "__getitem__"),
    "enumerate": ("__iter__", "__getitem__"),
}
# Builtins that read no member of the instance they are given.
_MEMBERLESS_BUILTINS = frozenset(("isinstance", "issubclass", "id", "callable"))
# Builtins that read the attribute their second argument names, when it is a literal.
_NAMED_ATTRIBUTE_BUILTINS = frozenset(("getattr", "hasattr", "setattr", "delattr"))
# f-string conversions (`ast.FormattedValue.conversion`) and the builtin each one calls.
_FSTRING_CONVERSIONS = {-1: "format", ord("s"): "str", ord("r"): "repr", ord("a"): "ascii"}


def _member_reads(tree: ast.Module, takes_self: bool) -> tuple[list[tuple[bool, str]], bool]:
    """The class members a method's body reads through its first parameter (the receiver, when
    it takes one), as `(via_super, name)`, and whether it uses the receiver in a way no static
    form names (a dynamic use).

    Static forms: `self.name`; `getattr(self, "name")` (also `hasattr`, `setattr`, `delattr`);
    `type(self).name` and `self.__class__.name`; `super().name` and `super(C, self).name`
    (`via_super`); a builtin call on `self` (`str(self)`, an f-string `{self}`), which reads the
    dunders it runs (`_BUILTIN_DUNDERS`); and `isinstance(self, C)`, which reads none. Any other
    use of the receiver (passed to another function, `getattr` with a computed name, which the
    walk also refuses, `vars(self)`, an operator, `type(self)(...)`, a rebinding) is dynamic. A
    method that takes the instance with only `*args` receives it unnamed, which is dynamic too."""
    function = next(
        (node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))),
        None,
    )
    if function is None:
        return [], False
    parameters = [*function.args.posonlyargs, *function.args.args]
    if takes_self and not parameters and function.args.vararg is not None:
        return [], True
    receiver = parameters[0].arg if takes_self and parameters else None
    parents = {child: node for node in ast.walk(function) for child in ast.iter_child_nodes(node)}
    reads = list[tuple[bool, str]]()
    for node in ast.walk(function):
        if isinstance(node, ast.Attribute) and _is_bare_super_call(node.value):
            reads.append((True, node.attr))
            continue
        if not (isinstance(node, ast.Name) and node.id == receiver):
            continue
        if not isinstance(node.ctx, ast.Load):
            return reads, True
        found = _receiver_use(node, parents)
        if found is None:
            return reads, True
        reads.extend(found)
    return reads, False


def _is_bare_super_call(node: ast.AST) -> bool:
    """Whether `node` is `super()` with no arguments."""
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "super"
        and not node.args
    )


def _receiver_use(
    node: ast.Name, parents: Mapping[ast.AST, ast.AST]
) -> list[tuple[bool, str]] | None:
    """The members one load of the receiver reads, as `(via_super, name)`, or None for a
    dynamic use (`_member_reads`)."""
    parent = parents.get(node)
    if isinstance(parent, ast.Attribute) and parent.value is node:
        if parent.attr != "__class__":
            return [(False, parent.attr)]
        return _class_attribute_use(parent, parents)
    if isinstance(parent, ast.FormattedValue) and parent.value is node:
        builtin = _FSTRING_CONVERSIONS.get(parent.conversion, "format")
        return [(False, name) for name in _BUILTIN_DUNDERS[builtin]]
    if not (isinstance(parent, ast.Call) and isinstance(parent.func, ast.Name)):
        return None
    if node not in parent.args or parent.keywords:
        return None
    builtin = parent.func.id
    if builtin in _MEMBERLESS_BUILTINS:
        return []
    if builtin in _NAMED_ATTRIBUTE_BUILTINS and parent.args[0] is node:
        name = parent.args[1] if len(parent.args) > 1 else None
        if isinstance(name, ast.Constant) and isinstance(name.value, str):
            return [(False, name.value)]
        return None
    if builtin == "type" and len(parent.args) == 1:
        return _class_attribute_use(parent, parents)
    if builtin == "super" and len(parent.args) == 2 and parent.args[1] is node:
        holder = parents.get(parent)
        if isinstance(holder, ast.Attribute) and holder.value is parent:
            return [(True, holder.attr)]
        return None
    if builtin in _BUILTIN_DUNDERS and len(parent.args) == 1:
        return [(False, name) for name in _BUILTIN_DUNDERS[builtin]]
    return None


def _class_attribute_use(
    node: ast.AST, parents: Mapping[ast.AST, ast.AST]
) -> list[tuple[bool, str]] | None:
    """The member `type(self).<name>` or `self.__class__.<name>` reads, `node` being
    `type(self)` or `self.__class__`; None when the class is used otherwise (called, passed
    on), a dynamic use."""
    holder = parents.get(node)
    if isinstance(holder, ast.Attribute) and holder.value is node:
        return [(False, holder.attr)]
    return None


def _process_instance_class_attributes(cls: type) -> None:
    """Track each user class attribute a member of `cls`'s own namespace reads through its
    receiver (`ca:NAME`), as `_process_class_reads` tracks `Class.NAME`: a member's `self.NAME`,
    `cls.NAME`, `type(self).NAME`, `self.__class__.NAME` and their literal `getattr` forms
    (`_member_reads`). The class's abstract syntax tree alone cannot show the runtime value. A
    dataclass field read so is an instance's value, not the class's (`_process_dataclass_defaults`
    tracks its default). Each value is read from the class body that holds it
    (`_class_attribute`), so no descriptor's `__get__` and no metaclass code runs. A pydantic
    model's `model_config` is configuration its class body wrote: it is recorded by its form
    (`mc`), not refused as a dict."""
    stage_name = _current_stage_name.get() or _class_qualname(cls)
    class_ref = _current_node().key
    fields = _dataclass_field_names(cls)
    namespace = _class_namespace(cls)
    seen = set[str]()
    for label, member in _user_methods(cls):
        if type(member) is types.MethodType:
            if member.__self__ is not cls:
                continue
            function = member.__func__
        else:
            function = member
        # A member recorded by name is a boundary; wrappers above it keep their own reads.
        if _recorded_by_name(function):
            continue
        for body, _owner, takes_self in _member_functions(function, cls, namespace.get(label)):
            try:
                tree = _source_tree(body)
            except _DeepInputRefusal as error:
                _record_refusal(str(error), downgradable=False)
                continue
            if tree is None:
                continue
            reads, dynamic = _member_reads(tree, takes_self=takes_self)
            if dynamic:
                continue
            for _via_super, name in reads:
                if (
                    name in seen
                    or name.startswith("__")
                    or name in fields
                    or not _is_user_class_attribute(cls, name)
                ):
                    continue
                seen.add(name)
                binding_ref = f"{class_ref}.{name}"
                if name == "model_config" and _is_pydantic_model(cls):
                    _process_model_config(cls, binding_ref)
                    continue
                step = f"ca:{name}"
                value = _read_step(cls, step)
                if value is _UNREAD:
                    continue
                _record_read(cls, step)
                with _walking(step):
                    if _is_user_enum_member(value):
                        text = _enum_member_text(value, recording=True)
                        _write_value(f"const:{binding_ref}", text)
                    else:
                        _process_captured_value(
                            binding_ref, binding_ref, value, body, stage_name, chain=None
                        )


def _is_pydantic_model(cls: type[Any]) -> bool:
    """Whether pydantic's `BaseModel` is on `cls`'s real MRO; none is while pydantic is not
    imported."""
    pydantic_main = sys.modules.get("pydantic.main")
    model = getattr(pydantic_main, "BaseModel", None) if pydantic_main is not None else None
    return model is not None and _on_mro(cls, model)


def _process_model_config(cls: type[Any], binding_ref: str) -> None:
    """Record the `model_config` of pydantic model `cls`, which a member reads through its
    receiver, by its form (`default:<class>.model_config`, step `mc`): pydantic writes the
    class's whole configuration there, and the schema hash leaves parts of it out (`title`). The
    code it holds (an alias generator, a `json_schema_extra` function) is walked, and a value no
    form reads refuses the stage (`_admit`)."""
    value = _class_attribute(cls, "model_config")
    if value is _UNREAD:
        return
    _record_read(cls, "mc")
    with _walking("mc"):
        form = _form(value, recording=True)
        _write_value(f"default:{binding_ref}", xxhash.xxh64(form.text.encode()).hexdigest())
        _admit(form, binding_ref, _bound_opaque_message(binding_ref))


def _class_attribute(cls: type[Any], name: str) -> Any:
    """Class attribute `name` of `cls` as a class body wrote it: the entry of the nearest class on
    `cls`'s real MRO that holds it (`_class_namespace`), or `_UNREAD`. Neither a metaclass
    `__getattribute__` nor a descriptor's `__get__` runs; for what the walk tracks as a class
    attribute (`_is_user_class_attribute`) that is what `getattr(cls, name)` gives, but for a
    user descriptor, which stays itself: the walk refuses it as an instance."""
    for klass in _class_mro(cls):
        namespace = _class_namespace(klass)
        if name in namespace:
            return namespace[name]
    return _UNREAD


def _is_unsafe_fingerprinting_enabled() -> bool:
    if os.environ.get("PIVOT_UNSAFE_FINGERPRINTING") == "1":
        return True
    try:
        from pivot.config import io

        config = io.get_merged_config()
        return config.core.unsafe_fingerprinting
    except (ImportError, FileNotFoundError, AttributeError):
        # Config not available yet (early in pipeline lifecycle)
        return False
    except Exception as error:
        depth_bound.reached_if(error)
        _logger.debug("Failed to read unsafe_fingerprinting config", exc_info=True)
        return False


def _check_non_scalar_capture(
    var_name: str, value: Any, stage_name: str, *, parameter: str | None = None
) -> None:
    """Refuse a value no fingerprint records reliably, with the stage's other refusals
    (`_record_refusal`); unsafe fingerprinting makes it a warning. The projection that reports it
    says how the stage reaches the value (`_with_reach`)."""
    subject = f"captures non-scalar variable '{var_name}'"
    if parameter is not None:
        subject += f" as the default of parameter '{parameter}'"
    message = display.compose(
        "{prefix}{subject} (type: {kind}).\n"
        + "Pivot tracks module-level bool, int, float, str, bytes, and None values, tuples and "
        + "frozensets of them, and compiled regexes. Other values may change without a reliable "
        + "fingerprint, which can cause silent wrong outputs.\n"
        + "Fix: move this value into the stage's StageParams, or read it from a pipeline input.\n"
        + "{suppression}",
        prefix=_prefix_of(stage_name),
        subject=subject,
        kind=type(value).__name__,
        suppression=_SUPPRESSION,
    )
    _record_refusal(message, downgradable=True)


# The line every refusal unsafe fingerprinting downgrades ends with.
_SUPPRESSION = "To suppress: set core.unsafe_fingerprinting=true or PIVOT_UNSAFE_FINGERPRINTING=1"


def _stage_prefix() -> str:
    """`Stage '<name>': `, which starts the message of a refusal unsafe fingerprinting can
    downgrade, so the warning it becomes names the stage it lets run: the stage that
    `stage_fingerprint_scope` names (`_current_stage_name`), or `<unknown>` outside one."""
    return _prefix_of(_current_stage_name.get() or "<unknown>")


def _prefix_of(stage_name: str) -> str:
    """`Stage '<stage_name>': `, the start of a refusal of stage `stage_name` that names it."""
    return f"Stage '{stage_name}': "


def _field_opaque_message(binding: str) -> Callable[[tuple[str, ...], Any], str]:
    """The refusal of a value whose state no form reads (`_admit`) inside the class-level default
    of field `binding` (a dataclass field, a `ClassVar`, a pydantic model's field)."""

    def message(_path: tuple[str, ...], value: Any) -> str:
        return display.compose(
            "{prefix}the default of field '{binding}' keeps state pivot cannot "
            + "read (type: {kind}).\n"
            + "Pivot hashes a class-level default by its value, its attributes and its slots; "
            + "this one keeps its state elsewhere (in C), so a change to it would go unseen, which "
            + "can cause silent wrong outputs.\n"
            + "Fix: for a field, build the value with dataclasses.field(default_factory=...); for "
            + "a ClassVar, which takes no factory, create the value where a method uses it; or "
            + "move the value into the stage's StageParams.\n{suppression}",
            prefix=_stage_prefix(),
            binding=binding,
            kind=_definition_ref(type(value)),
            suppression=_SUPPRESSION,
        )

    return message


def _bound_opaque_message(binding: str) -> Callable[[tuple[str, ...], Any], str]:
    """The refusal of a value whose state no form reads (`_admit`) inside value `binding`: a
    partial's arguments, a loader's config field, a `StageParams` default."""

    def message(path: tuple[str, ...], value: Any) -> str:
        return display.compose(
            "{prefix}bound value '{binding}' keeps state Pivot cannot read (type: {kind}).\n"
            + "Pivot fingerprints a value through its attributes, its slots and the value types "
            + "it knows; this value keeps its state outside them (in C), so a change to it could "
            + "leave an old output cached.\n"
            + "Fix: move the value into the stage's StageParams or read it from a pipeline "
            + "input.\n{suppression}",
            prefix=_stage_prefix(),
            binding=_binding_text(binding, path),
            kind=_definition_ref(type(value)),
            suppression=_SUPPRESSION,
        )

    return message


def _sourceless_opaque_message(ref: str, name: str) -> Callable[[tuple[str, ...], Any], str]:
    """The refusal of a value whose state no form reads (`_admit`) in entry `name` of the
    namespace of class `ref`, which has no source of its own."""

    def message(_path: tuple[str, ...], value: Any) -> str:
        return display.compose(
            "{prefix}class '{ref}', which has no source of its own, holds a value "
            + "whose state pivot cannot read in '{name}' (type: {kind}).\n"
            + "Pivot hashes such a class by what defines it; this value keeps its state elsewhere "
            + "(in C), so a change to it would go unseen, which can cause silent wrong outputs.\n"
            + "Fix: define the class with a class statement and build the value with a "
            + "default_factory, or move the value into the stage's StageParams.\n{suppression}",
            prefix=_stage_prefix(),
            ref=ref,
            name=name,
            kind=_definition_ref(type(value)),
            suppression=_SUPPRESSION,
        )

    return message


def _attribute_or_none(value: Any, name: str) -> Any:
    """`getattr(value, name, None)`, where an error other than AttributeError from the lookup also
    means no attribute: Python calls an object's `__getattr__` only for a name its class and
    `__dict__` lack, and one that raises KeyError or RuntimeError for that name (a dict-backed
    config, an `AttrDict`, a lazy object) says the attribute is absent."""
    try:
        return getattr(value, name, None)
    except Exception as error:  # the error of the value's own `__getattr__` or property
        depth_bound.reached_if(error)
        return None


# `type`'s own descriptors for a class's MRO and namespace. Read through them, a class's real
# `tp_mro` and `tp_dict` are reached without asking its metaclass: no metaclass
# `__getattribute__`, `__mro__` property or `__dict__` property runs, and a walk over the MRO
# ends at its real length.
_class_mro = cast("Callable[[Any], tuple[type, ...]]", type.__dict__["__mro__"].__get__)
_class_namespace = cast("Callable[[type], Mapping[str, Any]]", type.__dict__["__dict__"].__get__)
class_namespace = _class_namespace
# `type`'s own descriptors for a class's `__module__`, `__qualname__`, `__name__` and
# `__bases__`, read so too.
_class_module = cast("Callable[[type], object]", type.__dict__["__module__"].__get__)
_class_qualname = cast("Callable[[type], str]", type.__dict__["__qualname__"].__get__)
_class_name = cast("Callable[[type], str]", type.__dict__["__name__"].__get__)
_class_bases = cast("Callable[[type], tuple[type, ...]]", type.__dict__["__bases__"].__get__)
# `BaseException`'s own descriptor for an exception's `args`, read so no override of it runs.
_exception_args = cast(
    "Callable[[BaseException], tuple[Any, ...]]", BaseException.__dict__["args"].__get__
)
# `type`'s own descriptors for the sizes `_read_layout` compares, read so too (`__dictoffset__` is
# `_class_dictoffset`, below).
_class_basicsize = cast("Callable[[type], int]", type.__dict__["__basicsize__"].__get__)
_class_weakrefoffset = cast("Callable[[type], int]", type.__dict__["__weakrefoffset__"].__get__)
# The size of a pointer: a tuple's item is one.
_POINTER_SIZE = tuple.__itemsize__
# The C descriptors a class keeps for its instances' `__dict__` (a class's getset, a module's
# member); reading the instance dict through one runs no code of the object or its class. An
# entry's type is compared with them by identity: `==` would ask a metaclass `__eq__`.
_GETSET_DESCRIPTOR = types.GetSetDescriptorType
_MEMBER_DESCRIPTOR = types.MemberDescriptorType
# `type`'s own C member for a class's instance-dict offset: 0 when its instances have no
# `__dict__` (a `__slots__` class without one, a namedtuple), -1 for a managed dict. Read
# through it, no metaclass code runs.
_class_dictoffset = cast("Callable[[Any], int]", type.__dict__["__dictoffset__"].__get__)


def _keeps_own_attribute(obj: Any, name: str) -> bool:
    """Whether `obj` keeps `name` of its own: in the namespace of a class on its real MRO (a
    slot, a property, a method, a class attribute), or in its instance `__dict__`, read through
    the C descriptor its class keeps for it (`_instance_dict`), or, when a class shadows that
    descriptor (a `__dict__` property), through `object.__getattribute__`, which no class on
    the MRO answers for `name` here and so reads only the instance dict, in C. Nothing of `obj`,
    its class or its metaclass runs, so an object whose `__getattr__` answers every name (a
    `MagicMock`, an attribute tree) does not read as keeping it; a key of the dict whose `__eq__`
    raises raises, as main's `hasattr` does."""
    cls: type[Any] = type(obj)  # pyright: ignore[reportUnknownVariableType] - any class
    if any(name in _class_namespace(klass) for klass in _class_mro(cls)):
        return True
    attributes = _instance_dict(cls, obj)
    if attributes is not None:
        return name in attributes
    if _class_dictoffset(cls) == 0:
        return False
    try:
        object.__getattribute__(obj, name)
    except AttributeError:
        return False
    return True


def _is_user_class_instance(value: Any) -> bool:
    """Return whether `value` is an instance of a user-defined class, decided on its real type,
    so no `__class__` it defines is read."""
    value_type: type[Any] = type(value)  # pyright: ignore[reportUnknownVariableType] - any class
    return not issubclass(value_type, type) and is_user_code(value_type)


def _is_callable_instance(value: Any) -> bool:
    """Return whether `value` is a callable object rather than a function or class.

    A non-user module's own public callable (`numpy.log` is a `ufunc` instance) is a library
    function, not module-level state, so it is not a callable instance here.
    """
    if (
        not callable(value)
        or issubclass(type(value), (functools.partial, type))
        or inspect.isroutine(value)
    ):
        return False
    return not _is_library_export(value)


def _is_library_export(value: Any) -> bool:
    """Return whether a non-user module binds `value` under its own `__name__`."""
    return _library_module(value) is not None


def _declared_module(value: Any) -> object:
    """The module `value` says defines it, its `__module__`: a class's read through `type`'s own
    descriptor (`_class_module`), so no code of its metaclass runs; another value's looked up
    (`_attribute_or_none`), None without one."""
    if issubclass(type(value), type):
        return _class_module(value)
    return _attribute_or_none(value, "__module__")


def _library_module(value: Any) -> types.ModuleType | None:
    """Return the non-user module that binds `value` under its own `__name__`, if any.

    The module `value` declares (`_declared_module`) is checked. An object without one
    (scipy.special's ufuncs, such as `expit`, or a class whose class body sets `__module__` to
    None) is looked up in every loaded module; `np.frompyfunc` products stay refused because no
    module binds their generated names. A class's `__name__` is read through `type`'s own
    descriptor (`_class_name`), so no code of its metaclass runs.
    """
    if issubclass(type(value), type):
        name = _class_name(value)
    else:
        name = _attribute_or_none(value, "__name__")
    if not isinstance(name, str):
        return None
    module_name = _declared_module(value)
    candidates: list[types.ModuleType | None]
    if isinstance(module_name, str):
        candidates = [sys.modules.get(module_name)]
    else:
        candidates = list(sys.modules.values())
    for module in candidates:
        if (
            isinstance(module, types.ModuleType)
            and module.__dict__.get(name) is value
            and not is_user_code(module)
        ):
            return module
    return None


def _library_name(value: Any) -> str:
    """Name a library callable by where it is defined: `<module>.<qualname>`.

    `np.mean` is `numpy.mean` and `from numpy import median` is `numpy.median`, so a binding
    that now holds another library function reads as changed. A method bound to a class or a
    scalar carries it in brackets (`builtins.str.join[',']`): the bound object is part of what
    the callable does. A marked class-based decorator without names of its own (one with
    `__slots__` that `functools.update_wrapper` did not make), or a library wrapper over one, is
    named by the helper at the end of its chain: the module-level function that
    `@fingerprint_by_name` checked.
    """
    bound = getattr(value, "__self__", None)
    named = getattr(value, "__qualname__", None) or getattr(value, "__name__", None)
    if not named and _recorded_by_name(value):
        return _library_name(unwrap(value))
    qualname = named or type(value).__qualname__
    module = getattr(value, "__module__", None)
    if not isinstance(module, str):
        owner_class = getattr(value, "__objclass__", None)
        if isinstance(bound, type):
            module = bound.__module__
        elif isinstance(owner_class, type):
            module = owner_class.__module__
        elif bound is not None and not isinstance(bound, types.ModuleType):
            module = type(bound).__module__
        else:
            exporter = _library_module(value)
            module = exporter.__name__ if exporter is not None else type(value).__module__
    name = f"{module}.{qualname}"
    if isinstance(bound, type):
        return f"{name}[{_definition_ref(bound)}]"
    if isinstance(bound, (bool, int, float, str, bytes)):
        return f"{name}[{bound!r}]"
    return name


def _carries_instance(value: Any) -> bool:
    """Return whether `value` is a method bound to an object whose state it may read.

    `Scaler(3).apply` and `np.random.default_rng(SEED).normal` carry an instance that no code
    hash records. A method bound to a module, a class, a scalar or a Logger does not, and
    neither does a library module's own export (`np.random.normal`, `random.random`), whose
    state belongs to the library.
    """
    bound = _attribute_or_none(value, "__self__")
    if bound is None or isinstance(
        bound, (types.ModuleType, type, bool, int, float, str, bytes, logging.Logger)
    ):
        return False
    return not _is_library_export(value)


def _process_closure_values(
    values: Mapping[str, Any], func: Callable[..., Any], *, prefix: str
) -> None:
    """Process the globals (`prefix` "g", dunders skipped) or closure cells ("c") `func` reads.

    A global is keyed by its module (`<module>.NAME`), whose key its entries are built from
    (`_globals_module`); a cell by the key of the node being expanded (`_current_node`), since two
    closures from one factory hold different values under one name. Names are walked in sorted
    order: getclosurevars collects globals in a set.
    """
    stage_name = _current_stage_name.get() or getattr(func, "__name__", "<unknown>")
    owner = _globals_name(func) if prefix == "g" else _current_node().key
    module_token = _globals_module.set(owner if prefix == "g" else None)
    try:
        for name in sorted(values):
            if prefix == "g" and name.startswith("__"):
                continue
            step = f"{prefix}:{name}"
            value = _read_step(func, step)
            _record_read(func, step)
            if value is _UNREAD:
                continue
            with _walking(step):
                _process_captured_value(
                    name, f"{owner}.{name}", value, func, stage_name, chain=name
                )
    finally:
        _globals_module.reset(module_token)


def _process_captured_value(
    name: str,
    binding_ref: str,
    value: Any,
    func: Callable[..., Any],
    stage_name: str,
    *,
    chain: str | None,
    parameter: str | None = None,
    default: bool = False,
) -> None:
    """Fingerprint one value `func` reads by a name, or refuse it as a non-scalar capture: the
    module-level rule (a global, a cell, a default, a module or class attribute, a class member).

    `chain` is the expression `func` reaches the value by (`Config`, `settings.Config`, a
    parameter name): the attributes read on a user class or user module, and the submodules read
    on a library package through which user code is reached (`_process_user_submodules`), are
    followed from it. None means the value is not reached by a name, and its attributes are not
    followed.
    `parameter` names the parameter when the value is a default argument.
    A value that records no entry under the binding's own key (a function, a class, a module, a
    library callable, a partial, a logger) records an absence there instead, so that `_project`
    compares it with what another object holds there: under `default:` for a default argument, or
    where `default` says the producer writes the binding's other values there, else under
    `const:`. A scalar is written under `const:` even where `default` is set, so it never meets
    an absence written under `default:`.
    """
    entries = _entries()
    prefix = "default" if default or parameter is not None else "const"
    match _value_kind(value):
        case _ValueKind.PARTIAL:
            _write_absence(f"{prefix}:{binding_ref}", _Absence(_AbsenceKind.PARTIAL))
            _process_partial_dependency(binding_ref, value)
        case _ValueKind.USER:
            if type(value) is types.MethodType:
                _record_read(value, "ms")
                with _walking("ms"):
                    _process_captured_value(
                        "__self__",
                        f"{binding_ref}.__self__",
                        value.__self__,
                        func,
                        stage_name,
                        chain=None,
                    )
            _add_callable(value, binding_ref)
            _write_absence(f"{prefix}:{binding_ref}", _Absence(_AbsenceKind.CODE))
            if isinstance(value, type) and chain is not None:
                _process_class_reads(chain, value, func, stage_name)
        case _ValueKind.MODULE:
            if not is_user_code(value):
                # Its code is library code, not hashed; a worker imports it by name.
                module_name = value.__name__
                carried = module_name if isinstance(module_name, str) else None
                _write_absence(
                    f"{prefix}:{binding_ref}", _Absence(_AbsenceKind.MODULE, name=carried)
                )
                _mark_by_name(module_name, entries)
                if chain is not None:
                    _process_user_submodules(chain, value, func, stage_name)
            else:
                _write_absence(f"{prefix}:{binding_ref}", _Absence(_AbsenceKind.MODULE))
                if chain is not None:
                    _process_module_dependency(chain, value, func)
        case _ValueKind.SCALAR:
            text = _immutable_value_text(value)
            assert text is not None
            _write_value(f"const:{binding_ref}", text)
        case _ValueKind.REFUSED:
            _check_non_scalar_capture(name, value, stage_name, parameter=parameter)
        case _ValueKind.CLASS_ABOVE_MARK:
            _refuse_class_above_mark(value)
        case _ValueKind.EXTERNAL:
            # A library function or class is named by where it is defined; its code is not
            # hashed, but rebinding the name to another one must change the manifest.
            _write_value(f"ext:{binding_ref}", _library_name(value))
            _write_absence(f"{prefix}:{binding_ref}", _Absence(_AbsenceKind.EXTERNAL))
            module_name = getattr(value, "__module__", None)
            accepted = module_name if isinstance(module_name, str) else None
            _mark_by_name(_library_callable_module(value, accepted), entries)
        case _ValueKind.LOGGER:
            _write_absence(f"{prefix}:{binding_ref}", _Absence(_AbsenceKind.LOGGER))
        case _ValueKind.HOOKED:
            _record_refusal(_hooked_class_message(value), downgradable=True)


def _attributes_read(func: Callable[..., Any], chain: str) -> list[str]:
    """Each attribute `func` reads directly on the value it reaches as `chain`, in source order.

    For `chain` "settings", `settings.AGG(...)` and `settings.Config.SCALE` give `AGG` and
    `Config`; what is read on `Config` is found from the chain "settings.Config". The source
    read uses each Python function's own code, not the metadata chain's terminal function.
    """
    target = (
        func
        if type(func) is types.FunctionType and hasattr(func, "__wrapped__")
        else (_source_object(func))
    )
    if target is None:
        return []
    try:
        with gc_guard.pause_gc():
            usage = ast_utils.extract_module_attr_usage(target, follow_wrapped=False)
    except RecursionError:
        depth_bound.reached()
        # The reads are unknown, so the stage is refused; the walk goes on to its other edges.
        _record_refusal(_deep_source_message(target), downgradable=False)
        return []
    prefix = f"{chain}."
    found = dict[str, None]()
    for owner, path in usage:
        expression = f"{owner}.{path}"
        if expression.startswith(prefix):
            found[expression.removeprefix(prefix).split(".", 1)[0]] = None
    return list(found)


def _process_class_reads(chain: str, cls: type, func: Callable[..., Any], stage_name: str) -> None:
    """Track each attribute `func` reads from user class `cls`, reached as `chain`.

    `chain` is `Config` for a global, `settings.Config` through a module, or a parameter name.
    The class AST hash does not see a class attribute computed at import, so each attribute
    `func` reads that the user wrote in a class body (`_is_user_class_attribute`) gets the rule
    a module-level value gets: a scalar is `const:<class>.<NAME>`, a non-scalar is refused, a
    function or class is walked. A member of a user Enum is recorded by name and value. A
    pydantic or StageParams class is covered by its schema hash, field defaults included, which
    its class node records (`_process_model_schema`). A cache hit re-reads each attribute
    (`ca:NAME`). Any other attribute is left to the class AST hash.
    """
    if hasattr(cls, "model_fields"):
        return
    class_ref = _definition_ref(cls)
    for attribute in _attributes_read(func, chain):
        if attribute.startswith("__") or not _is_user_class_attribute(cls, attribute):
            continue
        step = f"ca:{attribute}"
        _record_read(cls, step)
        value = _class_attribute(cls, attribute)
        if value is _UNREAD:
            continue
        holder_token = _value_holder.set(cls)
        try:
            with _walking(step):
                if _is_user_enum_member(value):
                    text = _enum_member_text(value, recording=True)
                    _write_value(f"const:{class_ref}.{attribute}", text)
                else:
                    _process_captured_value(
                        f"{class_ref}.{attribute}",
                        f"{class_ref}.{attribute}",
                        value,
                        func,
                        stage_name,
                        chain=None,
                    )
        finally:
            _value_holder.reset(holder_token)


def _is_user_class_attribute(cls: type, attribute: str) -> bool:
    """Whether `attribute` on `cls` is a value the user wrote in a class body.

    The defining class is the first on the MRO that holds the name in its own `__dict__`, and
    it must be user code: a dict that `BaseHTTPRequestHandler` or a sklearn base defines is
    not. Also left out: descriptors other than plain functions (property, classmethod,
    staticmethod, cached_property, a NamedTuple field), the `_sunder_` names the enum
    machinery puts on an Enum class (`_member_names_`, `_value2member_map_`), and the
    `_fields` and `_field_defaults` that NamedTuple and namedtuple put on a tuple subclass. The
    MRO and namespaces are read through `type`'s own descriptors, and a descriptor is told by its
    class (`_type_defines`), so nothing of the value runs.
    """
    owner = next((klass for klass in _class_mro(cls) if attribute in _class_namespace(klass)), None)
    if owner is None or not is_user_code(owner):
        return False
    raw = _class_namespace(owner)[attribute]
    raw_type: type[Any] = type(raw)  # pyright: ignore[reportUnknownVariableType] - any class
    if issubclass(raw_type, (classmethod, staticmethod)) or (
        _type_defines(raw_type, "__get__") and not callable(raw)
    ):
        return False
    sunder = len(attribute) > 2 and attribute[0] == attribute[-1] == "_"
    if _on_mro(owner, enum.Enum) and sunder and "__" not in (attribute[:2], attribute[-2:]):
        return False
    return not (_on_mro(owner, tuple) and attribute in ("_fields", "_field_defaults"))


def _is_user_enum_member(value: Any) -> bool:
    """Whether `value` is a member of an Enum defined in user code, decided on its real type."""
    value_type: type[Any] = type(value)  # pyright: ignore[reportUnknownVariableType] - any class
    return _on_mro(value_type, enum.Enum) and is_user_code(value_type)


def _enum_member_text(member: enum.Enum, *, recording: bool = False) -> str:
    """An Enum member as its class, name and value form: constants of the class body. A
    `recording` read, the stage walk's, refuses the stage for each source too deep to hash or part
    too deep to write in the value, where it is, and goes on; any other raises it."""
    form = _form(member.value, recording=recording)
    for path, kind, message in form.reports:
        if kind is _ReportKind.DEEP:
            with _walking(*path):
                _record_refusal(message, downgradable=False)
    return f"{type(member).__qualname__}.{member.name}={form.text}"


def _process_default_values(func: Callable[..., Any]) -> None:
    """Fingerprint default argument values, which no code hash records.

    A default is evaluated once, when its module loads, so `cols=COLUMNS` puts the name
    `COLUMNS` in the AST and never its value. A scalar, a user subclass of a scalar type
    included, is recorded by its repr; a StageParams instance by the hash of its form (`_form`):
    a stage's own params hash does not cover a StageParams default on a helper. The form of
    either, when it is a user class's instance (`_is_formed_default`), is then admitted
    (`_admit`): its class's code is walked and its unreadable state refuses the stage. An
    ArtifactHandle default, or a list or tuple of them, is skipped: the pipeline wires it as a
    real input, which is hashed as a dependency. A default the `def` writes as a literal, such as
    `keys=("a", "b")`, is skipped while its value equals that literal with the same types at
    every level (`equals_literal`): the function's AST hash records the literal. Once it no
    longer does (a `__defaults__` assigned after load, a list the function appends to), it is
    recorded by its immutable text, or else by the hash of its form, which is admitted as above,
    so a changed list, dict or set default reruns its stage instead of being refused as a
    non-scalar capture. Any other value is recorded by its immutable text, or else treated like a
    captured module value (`_process_captured_value`). `_classify_default` makes each decision,
    for a cache hit's token and `manifest_value` too, and, for the walk and a cache hit, records
    what a memo of the stage's fingerprint checks the default against (`_expect_default`).
    The names of all the defaults, none included, are recorded first (`_expect_default_names`,
    the `ds` read), so a memo and a cache hit also see a default added, a first one included,
    or removed.
    """
    defaults = _function_defaults(func)
    _expect_default_names(func, defaults)
    _record_read(func, "ds")
    if not defaults:
        return
    stage_name = _current_stage_name.get() or getattr(func, "__name__", "<unknown>")
    func_ref = _current_node().key
    expressions = functools.cache(functools.partial(_walk_default_expressions, func))
    for parameter, value in defaults:
        binding_ref = f"{func_ref}.{parameter}"
        step = f"d:{parameter}"
        _record_read(func, step)
        scalar = issubclass(type(value), _SCALAR_TYPES)
        if scalar:
            _write_value(f"default:{binding_ref}", repr(value), step)
        kind, expression, literal = _classify_default(
            func, parameter, value, expressions, record=True
        )
        if kind in (_DefaultKind.FORMED, _DefaultKind.CHANGED_LITERAL):
            with _walking(step):
                form = _form(value, recording=True)
                if not scalar:
                    _write_value(
                        f"default:{binding_ref}", xxhash.xxh64(form.text.encode()).hexdigest()
                    )
                _admit(form, binding_ref, _bound_opaque_message(binding_ref))
            continue
        if kind is _DefaultKind.LITERAL:
            _write_absence(f"default:{binding_ref}", _Absence(_AbsenceKind.LITERAL, literal), step)
            continue
        if kind is _DefaultKind.HANDLES:
            _write_absence(f"default:{binding_ref}", _Absence(_AbsenceKind.HANDLES), step)
            continue
        if kind is not _DefaultKind.OTHER:
            continue
        text = _immutable_value_text(value)
        if text is not None:
            _write_value(f"default:{binding_ref}", text, step)
            continue
        try:
            with gc_guard.pause_gc():
                source = ast.unparse(expression) if expression is not None else parameter
        except RecursionError:
            depth_bound.reached()
            # The expression is refused; the default's own object is still walked, named by its
            # parameter as a default with no expression is.
            _record_refusal(_deep_source_message(func), downgradable=False)
            source = parameter
        with _walking(step):
            _process_captured_value(
                source,
                binding_ref,
                value,
                func,
                stage_name,
                chain=parameter,
                parameter=parameter,
            )


class _DefaultKind(enum.Enum):
    """The kind of a default argument, which decides how the walk records it
    (`_process_default_values`)."""

    FORMED = "formed"
    SCALAR = "scalar"
    HANDLES = "handles"
    LITERAL = "literal"  # equal to the literal its `def` writes (`equals_literal`)
    CHANGED_LITERAL = "changed_literal"  # no longer equal to its literal, with no immutable text
    OTHER = "other"


def _classify_default(
    owner: Callable[..., Any],
    parameter: str,
    value: Any,
    expressions: Callable[[], Mapping[str, ast.expr]],
    *,
    record: bool,
) -> tuple[_DefaultKind, ast.expr | None, object]:
    """The kind of the default `value` of `owner`'s `parameter`. Every kind is decided here, by
    the table `_process_default_values` states, for the walk, a cache hit's token
    (`_default_token`) and `manifest_value` alike. Only with `record` does it record what a memo
    checks the default against (`_expect_default`): the literal's snapshot for a default equal
    to its literal, else the value. `expressions` gives the function's default expressions
    (`_default_expressions`); it is called only for a default that reaches the literal check.
    Also returns the default's expression (None where there is none or that check was not
    reached), which the walk unparses for an `OTHER` default it treats as a captured value, and
    what a memo checks the default against, the literal of a `LITERAL` default, which the walk
    compares in place of its value (`_write_absence`)."""
    from pivot import compose

    expression: ast.expr | None = None
    expected: object = value
    if _is_formed_default(value):
        kind = _DefaultKind.FORMED
    elif issubclass(type(value), _SCALAR_TYPES):
        kind = _DefaultKind.SCALAR
    elif _is_artifact_handles(value, compose.ArtifactHandle):
        kind = _DefaultKind.HANDLES
    else:
        expression = expressions().get(parameter)
        literal = _literal_value(expression)
        if literal is not _NOT_A_LITERAL and equals_literal(value, literal):
            kind, expected = _DefaultKind.LITERAL, literal
        elif literal is not _NOT_A_LITERAL and _immutable_value_text(value) is None:
            kind = _DefaultKind.CHANGED_LITERAL
        else:
            kind = _DefaultKind.OTHER
    if record:
        _expect_default(owner, parameter, expected, literal=kind is _DefaultKind.LITERAL)
    return kind, expression, expected


def _is_artifact_handles(value: object, handle_type: type) -> bool:
    """Return whether `value` is a handle, or a non-empty list or tuple of handles, decided on
    each object's real type, so no `__class__` a value defines is read."""
    if issubclass(type(value), handle_type):
        return True
    if issubclass(type(value), (list, tuple)):
        items = cast("list[object] | tuple[object, ...]", value)
        return bool(items) and all(issubclass(type(item), handle_type) for item in items)
    return False


def _function_defaults(func: Callable[..., Any]) -> list[tuple[str, Any]]:
    """Return (parameter, default value) for each parameter of `func` that has a default."""
    code = getattr(func, "__code__", None)
    if not isinstance(code, types.CodeType):
        return []
    positional: tuple[Any, ...] = getattr(func, "__defaults__", None) or ()
    keyword: dict[str, Any] = getattr(func, "__kwdefaults__", None) or {}
    names = code.co_varnames[: code.co_argcount]
    pairs = list(zip(names[len(names) - len(positional) :], positional, strict=True))
    pairs.extend(keyword.items())
    return pairs


_LOADER_METHOD_KEY = re.compile(r":loader:[^:]+:(?:load|save|empty)\Z")

_OBJECT_KEY_KINDS = frozenset({"func", "class", "schema", "ext", "const", "default"})

_WALK_ONLY_DEFAULTS = frozenset({"cache_parameters", "__wrapped__", "model_config"})


def manifest_value(key: str, obj: Any) -> str | None:
    """The value a stage's manifest records under `key` for `obj`, computed without a walk, the
    way the walk computes it: `pivot.api.manifest_value` says what `obj` is for each kind of key.
    None where the walk records no text for `obj`; LookupError for a `default:` key whose owner
    has no such default; ValueError for a key no single object gives."""
    kind, _, ref = key.partition(":")
    if kind in ("dep", "out") and _LOADER_METHOD_KEY.search(key):
        return hash_function_ast(_method_function(obj))
    if kind not in _OBJECT_KEY_KINDS:
        raise ValueError(f"{key!r}: no object gives the value of a {kind!r} key")
    if kind in ("func", "class"):
        # A property or a cached_property is recorded by the code of its getter
        # (`_process_user_methods`, `_class_member_parts`), not of the descriptor; a decorated
        # function by the code of the function it wraps, unless the key is the wrapper's own
        # (`<binding>.<wrapper>`, `_callable_ref`).
        member = _class_member_parts("", obj)[0][1]
        wrapper_key = ref.endswith(".<wrapper>")
        return hash_function_ast(member if wrapper_key else unwrap(member))
    if kind == "schema":
        return _schema_hash(obj)
    if kind == "ext":
        return _library_name(obj)
    if kind == "const":
        return _enum_member_text(obj) if _is_user_enum_member(obj) else _immutable_value_text(obj)
    name = ref.rpartition(".")[2]
    if isinstance(obj, type) and "__dataclass_fields__" in _class_namespace(obj):
        # `_process_dataclass_defaults`: each field the class itself declares, by the digest of
        # its default's form; a default factory is walked as code, and its key is not
        # `default:`. A field a base declares is that base's key, so this class records none.
        fields, own = _own_dataclass_fields(obj)
        field = fields.get(name)
        if field is None:
            raise LookupError(f"{_class_qualname(obj)} has no field {name!r}")
        if name not in own or field.default is dataclasses.MISSING:
            return None
        return xxhash.xxh64(_form(field.default).text.encode()).hexdigest()
    # As `_process_default_values` records it: a scalar by its repr, any other default by the kind
    # `_classify_default` decides. A decorated function's defaults are keyed under the function it
    # wraps, a wrapper's own under its `<binding>.<wrapper>` key.
    wrapper_key = ref.rpartition(".")[0].endswith(".<wrapper>")
    owner = obj if wrapper_key else unwrap(obj)
    defaults = dict(_function_defaults(owner))
    if name not in defaults:
        if name in _WALK_ONLY_DEFAULTS:
            raise ValueError(f"{key!r}: no object gives the value of a {name!r} default")
        raise LookupError(f"{getattr(obj, '__qualname__', obj)!r} has no default {name!r}")
    value = defaults[name]
    if issubclass(type(value), _SCALAR_TYPES):
        return repr(value)
    default_kind, _, _ = _classify_default(
        owner, name, value, functools.partial(_default_expressions, owner), record=False
    )
    if default_kind in (_DefaultKind.FORMED, _DefaultKind.CHANGED_LITERAL):
        return xxhash.xxh64(_form(value).text.encode()).hexdigest()
    if default_kind is not _DefaultKind.OTHER:
        return None
    return _immutable_value_text(value)


def _walk_default_expressions(func: Callable[..., Any]) -> dict[str, ast.expr]:
    """`_default_expressions` for the stage walk: a source too deep to parse refuses the stage, and
    each default is then checked by its value."""
    try:
        return _default_expressions(func)
    except _DeepInputRefusal as error:
        _record_refusal(str(error), downgradable=False)
        return {}


def _default_expressions(func: Callable[..., Any]) -> dict[str, ast.expr]:
    """Map each defaulted parameter to its default expression in the hashed source.

    Empty when the code hash does not come from this function's own source: there is no
    source, or `func` is a `functools.wraps` wrapper, whose hash is bytecode, which holds no
    defaults. Every default is then checked by value.
    """
    if hasattr(func, "__wrapped__"):
        return {}
    node = _function_ast(func)
    if node is None or node.name != getattr(func, "__name__", None):
        return {}
    args = node.args
    positional = [*args.posonlyargs, *args.args]
    defaulted = positional[len(positional) - len(args.defaults) :]
    expressions = {arg.arg: default for arg, default in zip(defaulted, args.defaults, strict=True)}
    for arg, default in zip(args.kwonlyargs, args.kw_defaults, strict=True):
        if default is not None:
            expressions[arg.arg] = default
    return expressions


def _function_ast(func: Callable[..., Any]) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    """The definition `ast_utils.get_function_ast` parses from `func`'s source; None when it has
    none. Within one `fingerprint_pass()` each is parsed once: a function's or method's by its code
    object (`_function_code`), so the closures one factory makes for each stage share it, and
    anything else as itself, in a kind of its own."""
    try:
        target = loaded_source.source_target(func) if _function_code(func) is not None else func
    except ValueError:
        return None
    return _memoized_source("function_ast", target, lambda: _parse_function(func))


def _parse_function(func: Callable[..., Any]) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    """`ast_utils.get_function_ast(func)`, or None when `func` has no source or it does not parse."""
    try:
        with gc_guard.pause_gc():
            return ast_utils.get_function_ast(func)
    except (ValueError, SyntaxError):
        return None
    except RecursionError:
        depth_bound.reached()
        raise _DeepInputRefusal(_deep_source_message(func)) from None


# What `_literal_value` gives when there is no expression or it is not a Python literal.
_NOT_A_LITERAL = object()


def _literal_value(expression: ast.expr | None) -> object:
    """The value of `expression` when it is a Python literal, which the AST records in full;
    `_NOT_A_LITERAL` when there is no expression, when it is not a literal, or when this process
    lacks the memory or the stack to evaluate it."""
    if expression is None:
        return _NOT_A_LITERAL
    try:
        with gc_guard.pause_gc():
            return ast.literal_eval(expression)
    except (ValueError, TypeError, SyntaxError, MemoryError):
        return _NOT_A_LITERAL
    except RecursionError:
        depth_bound.reached()
        return _NOT_A_LITERAL


# The exact types of a literal's scalars that `equals_literal` compares with `==`; a float or a
# complex compares by its repr instead, which tells `0.0` from `-0.0`.
_EQUAL_LITERAL_TYPE_IDS = frozenset(
    map(id, (int, bool, str, bytes, types.NoneType, types.EllipsisType))
)
_REPR_LITERAL_TYPE_IDS = frozenset(map(id, (float, complex)))


def equals_literal(value: object, literal: object) -> bool:
    """Whether `value` equals `literal`, a value `ast.literal_eval` gives, with the same exact type
    at every level: a tuple or a list item by item, a dict item by item in order, since a program
    can observe that order, a set by its size and then by matching its members with the literal's
    (`_equals_literal_set`), a float or a complex by its repr, and any other scalar with `==`.
    Each type is compared before anything of `value` is read, and only exact builtin types are
    read, so no `__eq__`, `__hash__` or `__repr__` of user code runs. Each container's size is
    compared before its items. The recursion follows `literal`: member-comparison work in
    Python is linear in its size without sets and at most quadratic with sets, independent
    of the replacement's width or depth. Native set and dict iteration separately scans
    their storage, which can exceed their member count after removals. Each set comparison
    scans its live table once to snapshot immediate member references before pairwise
    matching; dict keys and values are read in separate ordered passes."""
    kind = type(literal)
    if type(value) is not kind:
        return False
    if kind is tuple or kind is list:
        items = cast("Sequence[object]", value)
        expected = cast("Sequence[object]", literal)
        return len(items) == len(expected) and all(map(equals_literal, items, expected))
    if kind is dict:
        mapping = cast("dict[object, object]", value)
        expected_mapping = cast("dict[object, object]", literal)
        return (
            len(mapping) == len(expected_mapping)
            and all(map(equals_literal, mapping, expected_mapping))
            and all(map(equals_literal, mapping.values(), expected_mapping.values()))
        )
    if kind is set:
        return _equals_literal_set(cast("set[object]", value), cast("set[object]", literal))
    if id(kind) in _REPR_LITERAL_TYPE_IDS:
        return repr(value) == repr(literal)
    return id(kind) in _EQUAL_LITERAL_TYPE_IDS and value == literal


def _equals_literal_set(value: set[object], literal: set[object]) -> bool:
    """Compare set sizes and member coverage in both directions with `equals_literal`.

    Distinct NaNs with the same repr share a canonical key, so coverage must not require
    one-to-one matching. Each member comparison follows the literal member's shape.
    """
    if len(value) != len(literal):
        return False
    # Read once: each member of `literal` is matched against every member, and a set's table,
    # which iteration scans whole, can be far larger than its size after removals.
    members = tuple(value)
    try:
        with gc_guard.pause_gc():
            if not all(any(equals_literal(member, item) for member in members) for item in literal):
                return False
            return all(any(equals_literal(member, item) for item in literal) for member in members)
    except RecursionError:
        depth_bound.reached()
        return False


def _process_partial_dependency(binding_ref: str, partial_obj: Any) -> None:
    """Process a `functools.partial` read by a name: its arguments and keywords are value roots,
    recorded by their forms (`partial:<binding>.args`, `.kwargs`), whose code is walked and whose
    unreadable state refuses the stage (`_admit`); its function (`pf`) takes the rule a global
    takes (`_value_kind`), so a method bound to an instance (`partial(Scaler(3).apply)`,
    `partial(default_rng(SEED).normal)`) or a callable instance is refused like a bare one.
    """
    if _read_step(partial_obj, "wr") is not _UNREAD:
        _add_child(partial_obj, _NodeKind.FUNCTION, f"{binding_ref}.<wrapper>")
    args_form, kwargs_form = _partial_forms(partial_obj)
    _write_value(f"partial:{binding_ref}.args", xxhash.xxh64(args_form.text.encode()).hexdigest())
    _write_value(
        f"partial:{binding_ref}.kwargs", xxhash.xxh64(kwargs_form.text.encode()).hexdigest()
    )
    message = _bound_opaque_message(binding_ref)
    _admit(args_form, binding_ref, message)
    _admit(kwargs_form, binding_ref, message)

    underlying = partial_obj.func
    function_ref = f"{binding_ref}.func"
    _record_read(partial_obj, "pf")
    with _walking("pf"):
        stage_name = _current_stage_name.get() or "<unknown>"
        _process_captured_value(
            function_ref, function_ref, underlying, partial_obj, stage_name, chain=None
        )


def _resolve_annotations_individually(func: Callable[..., Any]) -> dict[str, Any]:
    raw = getattr(func, "__annotations__", None)
    if not raw:
        return {}

    globalns = getattr(func, "__globals__", {})
    resolved = dict[str, Any]()

    for name, annotation in raw.items():
        if isinstance(annotation, type):
            resolved[name] = annotation
        elif isinstance(annotation, str):
            try:
                with gc_guard.pause_gc():
                    result = eval(annotation, globalns)
            except Exception as error:
                depth_bound.reached_if(error)
                continue
            if isinstance(result, str):
                result = _dict_get(globalns, result, result)
            resolved[name] = result
        else:
            resolved[name] = annotation

    return resolved


def _resolved_type_hints(func: Callable[..., Any]) -> dict[str, Any]:
    """Return `func`'s type hints, resolved once per function per process."""
    _t = metrics.start()
    # Check cache first. TypeError raised for non-weakly-referenceable functions (builtins).
    try:
        hints = _get_type_hints_cache.get(func)
    except TypeError:
        hints = None  # Not in cache and can't be cached

    if hints is None:
        # The walk enters no marked function, so a mark on `func`'s chain is below it.
        marked = _mark_on_chain(func)
        if marked is not None and getattr(func, "__annotations__", None) is getattr(
            marked, "__annotations__", None
        ):
            # `functools.wraps` copied these annotations from the marked function below `func`:
            # they are that function's type hints, which the walk does not read.
            hints = dict[str, Any]()
        else:
            try:
                # Explicit globals keep typing from following wrapper metadata itself. A
                # looping chain falls back to individual annotations; the node refuses it.
                if marked is not None:
                    globalns = getattr(func, "__globals__", {})
                elif hasattr(func, "__wrapped__"):
                    globalns = getattr(unwrap(func), "__globals__", {})
                else:
                    globalns = None
                with gc_guard.pause_gc():
                    hints = typing.get_type_hints(func, globalns=globalns)
            except Exception as error:
                depth_bound.reached_if(error)
                hints = _resolve_annotations_individually(func)
        # Cache result if function is weakly referenceable
        with contextlib.suppress(TypeError):
            _get_type_hints_cache[func] = hints

    metrics.end("fingerprint.get_type_hints", _t)
    return hints


class _HintParts(typing.NamedTuple):
    """What a function's type hints name (`_hint_parts`)."""

    # Each user class in them, the origin of a generic (`MyContainer[int]`) included.
    classes: list[type]
    # The module of each library class in them that the walk records by name.
    modules: list[str]
    # Whether a hint is nested too deep to read whole: its classes and those of the other hints
    # are still here (`_type_parts`), and the stage is refused (`_process_type_hint_dependencies`).
    too_deep: bool = False


def _hint_parts(func: Callable[..., Any]) -> _HintParts:
    """The user classes in `func`'s type hints and the modules of the library classes in them that
    the walk records by name (`_collect_hint_classes`). A hint nested too deep to read whole marks
    the parts too deep, and its classes are read again from a stack (`_type_parts`), so it hides
    none of them. Within one `fingerprint_pass()` each function's hints are collected once, but
    for a list with a hint too deep, whose result depends on the stack (`_memoized`)."""

    def collect() -> _HintParts:
        parts = _HintParts(classes=[], modules=[])
        too_deep = False
        try:
            with gc_guard.pause_gc():
                for hint in _resolved_type_hints(func).values():
                    classes, modules = len(parts.classes), len(parts.modules)
                    try:
                        _collect_hint_classes(hint, parts)
                    except RecursionError:
                        depth_bound.reached()
                        too_deep = True
                        del parts.classes[classes:], parts.modules[modules:]
                        _collect_deep_hint_classes(hint, parts)
        except RecursionError:
            depth_bound.reached()
            raise _DeepInputRefusal(_deep_hint_message(func)) from None
        return parts._replace(too_deep=too_deep)

    return _memoized("hints", func, collect, keep=lambda parts: not parts.too_deep)


def _deep_hint_message(func: Callable[..., Any]) -> str:
    return f"Type hint on '{_get_qualname_for_cache(func)}' is nested too deep to fingerprint"


def _complete_hint_parts(func: Callable[..., Any]) -> _HintParts:
    """`_hint_parts` for a read that replays them (`_read_step`, `_read_token`): one with a hint
    nested too deep is refused, so no replay matches a partial list."""
    parts = _hint_parts(func)
    if parts.too_deep:
        raise _DeepInputRefusal(_deep_hint_message(func))
    return parts


def _collect_hint_classes(hint: Any, parts: _HintParts) -> None:
    """Add the user classes in one type hint to `parts.classes`, and the module of each library
    class in it to `parts.modules` unless the walk does not record it (`_reached_library_module`),
    recursing into generics. A class is decided on its real type first, so no metaclass attribute
    hook runs (`typing.get_origin` would read its `__class__`)."""
    if hint is type(None):
        return
    if issubclass(type(hint), type):
        _collect_hint_class(hint, parts)
        return
    origin = typing.get_origin(hint)
    if origin is not None:
        # A generic's origin is a class of the hint too (MyGeneric[int] -> MyGeneric)
        if issubclass(type(origin), type):
            _collect_hint_class(origin, parts)
        for arg in typing.get_args(hint):
            _collect_hint_classes(arg, parts)


def _collect_hint_class(cls: type[Any], parts: _HintParts) -> None:
    """Add class `cls` of a type hint to `parts.classes` when it is user code, else its module to
    `parts.modules` when the walk records it (`_collect_hint_classes`)."""
    if is_user_code(cls):
        parts.classes.append(cls)
    elif (name := _reached_library_module(cls)) is not None:
        parts.modules.append(name)


def _collect_deep_hint_classes(hint: Any, parts: _HintParts) -> None:
    """`_collect_hint_classes` for a hint nested too deep for it, read from a stack."""
    for part in _type_parts(hint):
        if part is type(None):
            continue
        if issubclass(type(part), type):
            _collect_hint_class(part, parts)
        elif issubclass(type(origin := typing.get_origin(part)), type):
            _collect_hint_class(origin, parts)


def _type_parts(hint: Any) -> Iterator[Any]:
    """Each class and generic in a type hint or field annotation, once (by identity, while `hint`
    holds them), in the order a recursive read first meets them, from an explicit stack: a hint
    nested deeper than the recursion limit is read whole, and one that reuses a part
    (`tuple[h, h]`, repeated) or holds itself is read in steps linear in its objects. A class is
    decided on its real type first (`_collect_hint_classes`)."""
    stack = [hint]
    seen = set[int]()
    while stack:
        part = stack.pop()
        if id(part) in seen:
            continue
        seen.add(id(part))
        yield part
        if not issubclass(type(part), type) and typing.get_origin(part) is not None:
            stack.extend(reversed(typing.get_args(part)))


def _process_type_hint_dependencies(func: Callable[..., Any]) -> None:
    """Add an edge to each user class in `func`'s type hints (`hc:INDEX`), and record by name the
    module of each library class in them (`_hint_parts`); a pydantic model's schema and field
    defaults are its class node's (`_process_model_schema`)."""
    try:
        parts = _hint_parts(func)
    except _DeepInputRefusal as error:
        _record_refusal(str(error), downgradable=False)
        return
    if parts.too_deep:
        _record_refusal(_deep_hint_message(func), downgradable=False)
    else:
        _record_read(func, "hints")
    for index, hint_class in enumerate(parts.classes):
        with _walking(f"hc:{index}"):
            _add_callable(hint_class)
    entries = _entries()
    for module_name in parts.modules:
        _mark_by_name(module_name, entries)


def _strip_schema_metadata(schema: dict[str, Any]) -> dict[str, Any]:
    """Strip title/description to avoid false invalidation from docstring changes."""
    stripped = {k: v for k, v in schema.items() if k not in ("title", "description")}
    defs_raw = stripped.get("$defs")
    if isinstance(defs_raw, dict):
        defs = cast("dict[str, Any]", defs_raw)
        cleaned_defs = dict[str, Any]()
        for name, definition in defs.items():
            if isinstance(definition, dict):
                cleaned_defs[name] = _strip_schema_metadata(cast("dict[str, Any]", definition))
            else:
                cleaned_defs[name] = definition
        stripped["$defs"] = cleaned_defs
    properties_raw = stripped.get("properties")
    if isinstance(properties_raw, dict):
        properties = cast("dict[str, Any]", properties_raw)
        cleaned_properties = dict[str, Any]()
        for name, prop in properties.items():
            if isinstance(prop, dict):
                cleaned_properties[name] = _strip_schema_metadata(cast("dict[str, Any]", prop))
            else:
                cleaned_properties[name] = prop
        stripped["properties"] = cleaned_properties
    for key in ("items", "anyOf", "allOf", "oneOf"):
        val = stripped.get(key)
        if isinstance(val, dict):
            stripped[key] = _strip_schema_metadata(cast("dict[str, Any]", val))
        elif isinstance(val, list):
            cleaned_items = list[Any]()
            items = cast("list[Any]", val)
            for item in items:
                if isinstance(item, dict):
                    cleaned_items.append(_strip_schema_metadata(cast("dict[str, Any]", item)))
                else:
                    cleaned_items.append(item)
            stripped[key] = cleaned_items
    return stripped


def _process_model_schema(model: type) -> None:
    """The edges of a pydantic model's class node for its schema (`_Walk`): its schema hash
    (`schema:<key>`, `_schema_parts`), each user class its field annotations name (`fc:INDEX`),
    and each field default, a value root (`sd:NAME`) whose code is walked and whose unreadable
    state refuses the stage (`_admit`). A cache hit reads the schema hash again, field defaults
    included (`schema`)."""
    key = _current_node().key
    field_classes, fields_too_deep = _model_field_classes(model)
    if fields_too_deep:
        _record_refusal(_deep_fields_message(model), downgradable=False)
    schema = _schema_parts(cast("type[_PydanticModelProtocol]", model))
    if schema.schema_too_deep:
        _record_refusal(_deep_schema_message(model), downgradable=False)
    for message in schema.refusals:
        _record_refusal(message, downgradable=False)
    if schema.hash is not None and not fields_too_deep:
        _record_read(model, "schema")
    for index, field_class in enumerate(field_classes):
        with _walking(f"fc:{index}"):
            _add_callable(field_class)
    if schema.hash is not None:
        _write_value(f"schema:{key}", schema.hash)
    for name, form in schema.defaults:
        binding = f"{key}.{name}"
        with _walking(f"sd:{name}"):
            _admit(form, binding, _field_opaque_message(f"{_definition_ref(model)}.{name}"))


def _schema_hash(model: type[_PydanticModelProtocol]) -> str:
    """Hash a pydantic model's JSON schema and field defaults (`_schema_parts`), for a read that
    replays it: a model with a refused part has no hash, so no replay matches it."""
    schema = _schema_parts(model)
    if schema.hash is None:
        too_deep = [_deep_schema_message(model)] if schema.schema_too_deep else []
        deep = (message for _, form in schema.defaults for message in _deep_refusals(form))
        raise _DeepInputRefusal([*too_deep, *schema.refusals, *deep][0])
    return schema.hash


def _deep_schema_message(model: type) -> str:
    return f"Schema of '{_class_qualname(model)}' is nested too deep to fingerprint"


class _SchemaParts(typing.NamedTuple):
    """A pydantic model's schema hash, None where a part is refused; the form of each field
    default (each a value root the class node acts on); the refusal of each default factory too
    deep to hash; and whether the schema itself is too deep."""

    hash: str | None
    defaults: list[tuple[str, "_Form"]]
    refusals: list[str]
    schema_too_deep: bool = False


def _schema_parts(model: type[_PydanticModelProtocol]) -> _SchemaParts:
    """The model's schema and live default forms, reused only within this fingerprint pass.

    Validators and default reports can retain model classes, so none outlives the pass. The next
    pass reads rebuilt models and changed defaults again, without a process-lifetime cache.
    """
    return _memoized(
        "schema-parts",
        model,
        lambda: _compute_schema_parts(model),
        keep=lambda parts: parts.hash is not None,
    )


def _compute_schema_parts(model: type[_PydanticModelProtocol]) -> _SchemaParts:
    """`_schema_parts`: a schema, default factory or default nested too deep refuses the stage,
    and the model's other defaults are still formed, so their refusals show beside it."""
    from pivot import parameters

    schema: dict[str, Any] | None = None
    try:
        with gc_guard.pause_gc():
            schema_raw = model.model_json_schema(schema_generator=parameters.SortedSetJsonSchema)
            schema = _strip_schema_metadata(schema_raw)
    except RecursionError:
        depth_bound.reached()
    except ValueError as error:
        if str(error) not in parameters.SERIALIZATION_DEPTH_ERRORS:
            raise
    refusals = list[str]()
    model_fields = cast("Mapping[str, Any]", getattr(model, "model_fields", {}))
    default_hashes = dict[str, str]()
    defaults = list[tuple[str, _Form]]()
    for field_name, field_info in model_fields.items():
        default = getattr(field_info, "default", None)
        default_factory = getattr(field_info, "default_factory", None)
        if type(default).__name__ == "PydanticUndefinedType":
            if default_factory is not None and callable(default_factory):
                try:
                    default_hashes[field_name] = hash_function_ast(default_factory)
                except _DeepInputRefusal as error:
                    refusals.append(str(error))
            continue
        form = _form(default, recording=True)
        defaults.append((field_name, form))
        default_hashes[field_name] = xxhash.xxh64(form.text.encode()).hexdigest()
    if schema is None or refusals or any(_deep_refusals(form) for _, form in defaults):
        return _SchemaParts(None, defaults, refusals, schema_too_deep=schema is None)
    payload = {"schema": schema, "defaults": default_hashes}
    try:
        with gc_guard.pause_gc():
            serialized = json.dumps(payload, sort_keys=True)
    except RecursionError:
        depth_bound.reached()
        return _SchemaParts(None, defaults, [], schema_too_deep=True)
    return _SchemaParts(xxhash.xxh64(serialized.encode()).hexdigest(), defaults, [])


def _deep_refusals(form: "_Form") -> list[str]:
    """The refusal of each source too deep to hash, and of a part too deep to write, in `form`
    (`_FormBuilder.too_deep`): a form with one holds a placeholder in its text, so no hash or
    replay token may be made of it."""
    return [obj for _, kind, obj in form.reports if kind is _ReportKind.DEEP]


def _model_field_classes(model: Any) -> tuple[list[type], bool]:
    """Each user class in a pydantic model's field annotations, in field order, and whether an
    annotation is nested too deep to read: its classes are then read from a stack
    (`_type_parts`), so it hides none of them, nor of the other annotations."""
    model_fields = cast("Mapping[str, Any]", getattr(model, "model_fields", {}))
    found = list[type]()
    too_deep = False
    with gc_guard.pause_gc():
        for field_info in model_fields.values():
            annotation = getattr(field_info, "annotation", None)
            if annotation is not None:
                try:
                    found.extend(_annotation_classes(annotation))
                except RecursionError:
                    depth_bound.reached()
                    too_deep = True
                    found.extend(
                        part
                        for part in _type_parts(annotation)
                        if issubclass(type(part), type) and is_user_code(part)
                    )
    return found, too_deep


def _deep_fields_message(model: Any) -> str:
    name = (
        _class_qualname(model)
        if isinstance(model, type)
        else getattr(model, "__qualname__", "<unknown>")
    )
    return f"Field annotations on '{name}' are nested too deep to fingerprint"


def _complete_field_classes(model: Any) -> list[type]:
    """`_model_field_classes` for a read that replays them (`_read_step`, `_read_token`): one with
    an annotation nested too deep is refused, so no replay matches a partial list."""
    found, too_deep = _model_field_classes(model)
    if too_deep:
        raise _DeepInputRefusal(_deep_fields_message(model))
    return found


def _annotation_classes(annotation: Any) -> list[type]:
    """Return the user classes in a field annotation, recursing into generic arguments; a class
    is decided on its real type first (`_collect_hint_classes`)."""
    if issubclass(type(annotation), type):
        return [cast("type[Any]", annotation)] if is_user_code(annotation) else []
    if typing.get_origin(annotation) is not None:
        return [cls for arg in typing.get_args(annotation) for cls in _annotation_classes(arg)]
    return []


# ---------------------------------------------------------------------------------------------
# Value forms (`_form`)
# ---------------------------------------------------------------------------------------------


class _ReportKind(enum.Enum):
    """What `_form` meets inside a value that the walk acts on (`_admit`)."""

    FUNCTION = "function"  # a user function: a function node
    CLASS = "class"  # a user class: a class node
    LOADER = "loader"  # the class of a pivot loader: a loader-class node
    MODULE = "module"  # a user module, by name: the manifest covers it
    EXTERNAL = "external"  # a library module, by name: a worker imports it by name
    OPAQUE = "opaque"  # a value whose state no row reads: the stage is refused
    MARK = "mark"  # a user class instance above a by-name mark: the stage is refused
    # A pivot loader whose class defines `__call__`: its loader-class node walks `load`, `save`
    # and `empty` only, so what a call runs would go unseen; the stage is refused, as main
    # refuses a callable instance
    CALLABLE = "callable"
    # A library instance whose class computes its attributes (`_forwards_attributes`): a celery or
    # lazy proxy, a mock; the stage is refused (`_proxy_message`)
    PROXY = "proxy"
    # A class whose metaclass answers attribute reads with user code (`_attribute_hook`), or an
    # instance of one: the stage is refused (`_hooked_class_message`)
    HOOKED = "hooked"
    # A function or class whose source is too deep to hash (`_DeepInputRefusal`), or a part too
    # deep to write as text (`_FormBuilder.text`), in a value a recording form builds: the stage is
    # refused with that message, and the value's other parts are still formed
    DEEP = "deep"


# One thing a form reports: the steps from the value to it (`_read_step`), its kind, and the
# object (for MODULE and EXTERNAL, the module's name).
type _Report = tuple[tuple[str, ...], _ReportKind, Any]


@dataclasses.dataclass(frozen=True, slots=True)
class _Form:
    """The form of a value (`_form`): its JSON text, and what the walk acts on inside it."""

    text: str
    reports: tuple[_Report, ...]


def _form(value: Any, *, recording: bool = False, subject: str = "A value") -> _Form:
    """The form of `value`: JSON text that depends only on its object graph, the same in any
    process, under any hash seed and in any visit order, recording or replaying, and what in it
    the walk acts on (`_admit`): the code it holds (functions, classes, loaders, modules) and the
    values whose state no row reads, each with the steps from `value` to it.

    One closed table of rows decides each object by its real type (`type(value)`, then its real
    MRO), never by `isinstance`, which reads a `__class__` a proxy defines. State is read through
    C descriptors: an instance's `__dict__` and slots, a built-in base type's value, an
    exception's `args` and fields. A function, class or module is a label (`["function",
    identity]`, `["class", key]`, `["module", name]`), not walked. An object of a type no row knows,
    or whose layout holds state no descriptor shows (`random.Random`, a lock, a numpy
    `Generator`), is `["opaque", <type>]` and reported; no `repr` is read but for the exact value
    types whose C repr writes all of their content. No code of a user class runs, and no text is
    rewritten. `_FormBuilder` says how cycles, sets and dicts are written, and how a value nested
    deeper than the recursion limit is formed. A `recording` form, one the stage walk acts on
    (`_admit`), reports a source too deep to hash, or a value too deep to write as text (named
    `subject`), and goes on; any other refuses it."""
    if id(_type_of(value)) in _SCALAR_TYPE_IDS:
        return _Form(json.dumps(value), ())  # the scalar row (`_FormBuilder.enter`), unbuilt
    builder = _FormBuilder(recording=recording, subject=subject)
    return builder.finish(builder.build(value))


def _partial_forms(partial_obj: Any) -> tuple[_Form, _Form]:
    """The forms of a partial's arguments and of its keywords, apart (the `partial:<ref>.args`
    and `.kwargs` entries), each reporting at its step from the partial (`pa:INDEX`, `pk:KEY`).
    Recording: the stage walk acts on both (`_admit`)."""
    args = _FormBuilder(recording=True)
    keywords = _FormBuilder(recording=True)
    return (
        args.finish(args.parts(args.argument_rows(partial_obj.args))),
        keywords.finish(keywords.parts(keywords.keyword_rows(partial_obj.keywords))),
    )


# The ids of the exact types whose instances are their own form (`None`, `bool`, `int`, `float`,
# `str`): a container whose items' types all have one of these ids is written as its items.
_SCALAR_TYPE_IDS = frozenset(map(id, (type(None), bool, int, float, str)))
# The ids of the exact builtin types whose class-dict members `_is_user_class` skips: the scalars
# and the other builtin values and C descriptors that `object`, `ABC` and `Generic` fill a class
# dict with. `_class_member_parts` returns such a member unchanged, and it is not a function,
# method, cache wrapper or partial, so the member loop finds no user code in it. Membership is by
# exact type identity (these types live as long as the interpreter, so an id stays theirs): a
# subclass, a Python-level class and an instance that reports another `__class__` are never
# skipped.
_CODE_FREE_MEMBER_TYPE_IDS = _SCALAR_TYPE_IDS | frozenset(
    map(
        id,
        (
            bytes,
            complex,
            list,
            tuple,
            dict,
            set,
            frozenset,
            types.GetSetDescriptorType,
            types.MemberDescriptorType,
            types.MethodDescriptorType,
            types.WrapperDescriptorType,
            types.ClassMethodDescriptorType,
            types.MethodWrapperType,
            types.BuiltinFunctionType,
        ),
    )
)
# The depth a cycle met nowhere points to (`_FormBuilder.low`).
_NO_CYCLE = sys.maxsize
# What a recording form writes for a function or class whose source is too deep to hash, or for
# a part too deep to write (`_FormBuilder.too_deep`), and the key of a node walked for code too
# deep to key (`_add_callable`): the stage is refused, so nothing holding it is kept.
_TOO_DEEP = "<too deep>"
# The step a set member or a dict key takes while its form is built: its step (`s:RANK`,
# `kk:TEXT`) depends on its form and on the others'.
_PENDING_STEP = "?"
# What the row of a value with parts yields for each part (`_FormBuilder.run`): the part's step
# and the part. The row is sent the part's form and returns the value's.
type _Request = tuple[str, Any]
type _Rows = Generator[_Request, Any, Any]
_GENERATOR = types.GeneratorType


@typing.final
class _Frame:
    """One value `_FormBuilder.run` is forming: its row, the value (held, so its id is not reused
    while the memo keeps its form) and its id (None for a row that forms no value of its own:
    `_FormBuilder.parts`), its depth on the path, the `low` of the value that holds it, and where
    its reports start."""

    __slots__ = ("depth", "key", "low", "mark", "row", "value")

    def __init__(
        self, row: "_Rows | None", value: Any, key: int | None, depth: int, low: int, mark: int
    ) -> None:
        self.row = row
        self.value = value
        self.key = key
        self.depth = depth
        self.low = low
        self.mark = mark


@typing.final
class _FormBuilder:
    """One `_form` call.

    `active` maps the id of each object on the path being formed to its depth: one met again is
    `["cycle", N]`, N steps up. `path` holds the steps from the value to the object being formed,
    and `reports` what the form reports, each at its path. While `quiet` is set, inside a
    function's identity (whose cells and defaults the function's own node walks: `_admit`),
    nothing is reported but a source too deep to hash or a part too deep to write. A `recording`
    builder reports either (`DEEP`) where it meets it, gives it a placeholder and goes on, so a
    deep function hides none of its siblings; any other builder raises it, so no placeholder
    reaches a text that is kept or compared. `memo` keeps, by id (the object held, so its id is
    not reused), the form of each subtree met whose cycles all point below its root, with its
    reports relative to it: no object in it then reaches its root, so none can be on the path
    where it is met again, and its text is the same wherever it is met. A subtree with a cycle to
    its root or above is formed again where it is met: an object in it may then be on the path,
    and a cycle there. `low` is the smallest depth a cycle met in the subtree being formed points
    to. `labels` and `layouts` keep each class's key and layout; `subject` names the value in the
    refusal of a part too deep to write, made once (`deep`).

    A value is formed on an explicit stack, not by recursion (`run`): the row of a value with
    parts is a generator that yields each part's step and the part (`_Request`) and is sent the
    part's form, so a value nested deeper than Python's recursion limit is formed as any other.
    Its text is written by `json.dumps`, which recurses: a form too deep for that refuses the
    value, named `subject`, as a source too deep to hash does (`text`).

    A set's members are written as their texts in sorted order, duplicates kept, each reporting
    under `s:<rank>` (`_ranked`); a dict's entries as `[key, value]` pairs sorted by their texts,
    a value reporting under `k:<key text>` and a key under `kk:<key text>`. Insertion order is
    not recorded for a dict (main's rule); `OrderedDict`, lists, tuples and deques keep their
    order.
    """

    __slots__ = (
        "active",
        "deep",
        "labels",
        "layouts",
        "low",
        "memo",
        "path",
        "quiet",
        "recording",
        "reports",
        "routes",
        "subject",
    )

    def __init__(self, *, recording: bool = False, subject: str = "A value") -> None:
        self.active = dict[int, int]()
        self.path = list[str]()
        self.reports = list[_Report]()
        self.quiet = 0
        self.recording = recording
        self.subject = subject
        self.deep = False
        self.low = _NO_CYCLE
        self.memo = dict[int, tuple[Any, Any, int, int, int]]()
        self.labels = dict[int, str]()
        self.layouts = dict[int, _Layout]()
        self.routes = dict[int, Callable[[_FormBuilder, Any, type[Any]], Any]]()

    def finish(self, built: Any) -> _Form:
        return _Form(self.text(built), tuple(self.reports))

    def text(self, form: Any) -> str:
        """The JSON text of `form`, the value's or a part's. A form nested too deep to write refuses
        the value: a recording builder reports it once, where it is first met, quiet or not, and
        writes a placeholder (`too_deep`); any other builder raises it."""
        if id(_type_of(form)) in _SCALAR_TYPE_IDS:
            return json.dumps(form)
        try:
            with gc_guard.pause_gc():
                return json.dumps(form)
        except RecursionError:
            depth_bound.reached()
        if not self.deep:
            self.deep = True
            self.too_deep(_DeepInputRefusal(f"{self.subject} is nested too deep to fingerprint"))
        return json.dumps(_TOO_DEEP)

    def texts(self, forms: list[Any]) -> list[str]:
        """`text` of each of `forms`, with one pause of garbage collection for all of them."""
        try:
            with gc_guard.pause_gc():
                return [json.dumps(form) for form in forms]
        except RecursionError:
            depth_bound.reached()
            return [self.text(form) for form in forms]

    def sort(self, entries: list[Any]) -> None:
        """Sort `entries` in place by their texts (`texts`), equal texts keeping their order."""
        keys = self.texts(entries)
        entries[:] = [entries[index] for index in sorted(range(len(entries)), key=keys.__getitem__)]

    def report(self, kind: _ReportKind, obj: Any, *steps: str) -> None:
        if not self.quiet:
            self.reports.append(((*self.path, *steps), kind, obj))

    def too_deep(self, error: _DeepInputRefusal) -> None:
        """Report `error`, a source too deep to hash or a part too deep to write, at the current
        path, quiet or not: a recording builder's placeholder always ends in a refusal. Raise it
        from any other."""
        if not self.recording:
            raise error
        self.reports.append(((*self.path,), _ReportKind.DEEP, str(error)))

    # -- the stack -------------------------------------------------------------------------------

    def build(self, value: Any) -> Any:
        """The form of `value`: `enter`, then `run` for a value whose row forms parts."""
        entered = self.enter(value)
        if type(entered) is _Frame:
            return self.run(entered)
        return entered

    def parts(self, row: _Rows) -> Any:
        """The form `row` returns, for a row that forms no value of its own (a partial's arguments
        or keywords, `_partial_forms`)."""
        return self.run(_Frame(row, None, None, 0, self.low, len(self.reports)))

    def run(self, frame: _Frame) -> Any:
        """Run `frame`'s row, and the row of each part it asks for, on one stack, until `frame`'s
        row returns its form: a part's step is on `path` while the part is formed."""
        stack = [frame]
        sent: Any = None
        while True:
            top = stack[-1]
            try:
                step, part = cast("_Rows", top.row).send(sent)
            except StopIteration as done:
                built = self.leave(top, done.value)
                stack.pop()
                if not stack:
                    return built
                self.path.pop()
                sent = built
                continue
            self.path.append(step)
            entered = self.enter(part)
            if type(entered) is _Frame:
                stack.append(entered)
                sent = None
            else:
                self.path.pop()
                sent = entered

    def enter(self, value: Any) -> Any:
        """`value`'s form when it takes no row that forms parts: a scalar, a cycle, a mark
        decision, a leaf row, a subtree met before, or a row that returns its form at once; else
        the `_Frame` of its row, with `value` on the path (`active`)."""
        value_type: type[Any] = type(value)  # pyright: ignore[reportUnknownVariableType] - any class
        if id(value_type) in _SCALAR_TYPE_IDS:
            return value
        key = id(value)
        depth = self.active.get(key)
        if depth is not None:
            self.low = min(self.low, depth)
            return ["cycle", len(self.active) - depth]
        # The mark decision answers a callable only (`_mark_decision`), so an exact container or
        # value is never asked.
        if _marks_made and callable(value) and (marked := self.marked(value)) is not None:
            return marked
        leaf = _LEAF_ROWS.get(id(value_type))
        if leaf is not None:
            return leaf(self, value)
        known = None if self.quiet else self.memo.get(key)
        if known is not None:
            _, built, start, end, base = known
            if end > start:
                prefix = tuple(self.path)
                self.reports.extend(
                    (prefix + path[base:], kind, obj) for path, kind, obj in self.reports[start:end]
                )
            return built
        depth = len(self.active)
        self.active[key] = depth
        frame = _Frame(None, value, key, depth, self.low, len(self.reports))
        self.low = _NO_CYCLE
        row = _ROWS.get(id(value_type))
        made = self.instance(value) if row is None else row(self, value)
        if type(made) is _GENERATOR:
            frame.row = made
            return frame
        return self.leave(frame, made)

    def leave(self, frame: _Frame, built: Any) -> Any:
        """Take `frame`'s value off the path, and keep its form (`memo`) when no cycle in it points
        to it or above."""
        if frame.key is None:
            return built
        del self.active[frame.key]
        low = self.low
        self.low = min(frame.low, low)
        if not self.quiet and low > frame.depth:
            # Its reports stay where they are, with where its own steps start in their paths: a
            # set's or dict's `settle` rewrites a step above it only.
            self.memo[frame.key] = (
                frame.value,
                built,
                frame.mark,
                len(self.reports),
                len(self.path),
            )
        return built

    def part_rows(self, head: list[Any], *parts: _Request) -> _Rows:
        """`head`, then the form of each of `parts`, in order."""
        built = list(head)
        for request in parts:
            built.append((yield request))
        return built

    # -- labels, marks and refusals --------------------------------------------------------------

    def marked(self, value: Any) -> Any:
        """The form the mark decision gives `value` (`_mark_decision`), or None without one."""
        decision = _mark_decision(value)
        if decision is _REFUSED:
            self.report(_ReportKind.MARK, value)
            return ["mark", _definition_ref(type(value))]
        if decision is _BY_NAME and not _carries_instance(value):
            return self.external(value)
        return None

    def external(self, value: Any) -> Any:
        """A library callable, by where it is defined (`_library_name`), its module reported
        (`callable_module`)."""
        self.callable_module(value)
        return ["external", _library_name(value)]

    def callable_module(self, value: Any) -> None:
        """Report the module of library callable `value`, for the worker imports it by name
        (`_library_callable_module`), unless its `__module__` is a string that names no loaded
        module."""
        declared = _attribute_or_none(value, "__module__")
        accepted = declared if type(declared) is str else None
        if accepted is not None and not isinstance(sys.modules.get(accepted), types.ModuleType):
            return
        if (module := _library_callable_module(value, accepted)) is not None:
            self.report(_ReportKind.EXTERNAL, module)

    def reached_module(self, value: Any, *steps: str) -> None:
        """Report, at `steps`, the library module whose code `value` runs, when the walk records
        it by name (`_reached_library_module`): a worker imports it by name."""
        if (name := _reached_library_module(value)) is not None:
            self.report(_ReportKind.EXTERNAL, name, *steps)

    def opaque(self, value: Any) -> Any:
        self.report(_ReportKind.OPAQUE, value)
        return ["opaque", _definition_ref(type(value))]

    def hooked(self, cls: type[Any]) -> Any:
        """A class whose metaclass answers attribute reads with user code (`_attribute_hook`):
        reported (`_ReportKind.HOOKED`) and named by its definition name, so none of it is read."""
        self.report(_ReportKind.HOOKED, cls)
        return ["hooked", _definition_ref(cls)]

    def label(self, cls: type[Any]) -> str:
        """`cls`'s key inside a value (`_class_key`), or a placeholder where hashing the class
        is too deep (`too_deep`)."""
        found = self.labels.get(id(cls))
        if found is None:
            try:
                found = _class_key(cls, in_value=True)
            except _DeepInputRefusal as error:
                self.too_deep(error)
                found = _TOO_DEEP
            self.labels[id(cls)] = found
        return found

    def layout(self, cls: type[Any]) -> "_Layout":
        found = self.layouts.get(id(cls))
        if found is None:
            found = self.layouts[id(cls)] = _layout(cls)
        return found

    # -- leaf rows: no state of their own to walk ------------------------------------------------

    def repr_row(self, value: Any) -> Any:
        """An exact library value type whose C repr writes all of its content (`bytes`, a
        `Decimal`, a path, a date, a `UUID`): main's `[type name, repr]`."""
        return [type(value).__name__, repr(value)]

    def zoned(self, value: Any) -> Any:
        """A datetime/time with a known complete library timezone repr; user tzinfo is opaque."""
        tzinfo = value.tzinfo
        zoneinfo = sys.modules.get("zoneinfo")
        dateutil_tz = sys.modules.get("dateutil.tz.tz")
        pytz_tz = sys.modules.get("pytz.tzinfo")
        pytz = sys.modules.get("pytz")
        if (
            tzinfo is None
            or type(tzinfo) is datetime.timezone
            or (zoneinfo is not None and type(tzinfo) is zoneinfo.ZoneInfo)
            or (
                dateutil_tz is not None
                and (type(tzinfo) is dateutil_tz.tzutc or type(tzinfo) is dateutil_tz.tzoffset)
            )
            or (pytz is not None and type(tzinfo) is getattr(pytz, "_FixedOffset", None))
            or (
                pytz_tz is not None
                and not is_user_code(type(tzinfo))
                and _on_mro(_type_of(tzinfo), pytz_tz.BaseTzInfo)
            )
        ):
            return self.repr_row(value)
        return self.opaque(value)

    def slice_row(self, value: slice) -> Any:
        parts = (value.start, value.stop, value.step)
        if _SCALAR_TYPE_IDS.issuperset(map(id, map(type, parts))):
            return self.repr_row(value)
        return self.opaque(value)

    def pattern(self, value: re.Pattern[Any]) -> Any:
        return ["re.Pattern", self.build(value.pattern), value.flags]

    def class_label(self, cls: type[Any]) -> Any:
        """A class: a user class by its key (`label`), reported for its class node, or, when its
        metaclass answers attribute reads with user code, `hooked`; a library class by
        `type.__repr__`, which runs no metaclass code (main's text), its module reported
        (`reached_module`)."""
        if is_user_code(cls):
            if _attribute_hook(cls) is not None:
                return self.hooked(cls)
            self.report(_ReportKind.CLASS, cls)
            return ["class", self.label(cls)]
        self.reached_module(cls)
        return [_class_name(type(cls)), type.__repr__(cls)]

    def module(self, module: Any) -> Any:
        """A module, by its name: a user module is reported for the manifest's coverage, a library
        one for the worker's import by name."""
        name = _module_namespace(module).get("__name__")
        if type(name) is str:
            kind = _ReportKind.MODULE if is_user_code(module) else _ReportKind.EXTERNAL
            self.report(kind, name)
        return ["module", name]

    def tuplegetter(self, value: Any) -> Any:
        """A namedtuple's field accessor, by its index and doc, its C `__reduce__` arguments."""
        index, doc = value.__reduce__()[1]
        return ["tuplegetter", index, self.build(doc)]

    def type_name(self, value: Any) -> Any:
        """A `TypeVar`, `ParamSpec`, `TypeVarTuple` or `type` statement alias, by its kind and its
        name, read through its type's own C member: a bound, a constraint or an alias's value is
        evaluated lazily, by code, and says nothing a stage runs."""
        value_type = _type_of(value)
        name = _class_namespace(value_type)["__name__"].__get__(value)
        return ["typevar", _class_name(value_type), name]

    def function(self, func: Any) -> Any:
        """A Python function: main's `["function", function_identity]`, reported for its function
        node (a user function) or its module (a library one, `callable_module`). One whose source
        is too deep to hash is reported as that (`too_deep`), and its node still walks what it
        reads."""
        try:
            identity: FunctionIdentity | str = self.identity(func)
        except _DeepInputRefusal as error:
            self.too_deep(error)
            identity = _TOO_DEEP
        if is_user_code(func):
            self.report(_ReportKind.FUNCTION, func)
        else:
            self.callable_module(func)
        return ["function", identity]

    def identity(self, func: Any) -> FunctionIdentity:
        """`function_identity(func)`, its values formed in this call (`binding`), so a cell that
        holds what holds `func` is a cycle. A function being named already is named without its
        code. Nothing in it is reported: the function's node walks its cells and defaults."""
        file = _project_file(func)
        if file is not None and file.startswith("/"):
            file = None
        identity = FunctionIdentity(
            module=getattr(func, "__module__", None) or "<unknown>",
            qualname=_get_qualname_for_cache(func),
            file=file,
            code=None,
            cells=[],
            defaults=[],
        )
        if not is_user_code(func):
            if _recorded_by_name(func):
                identity["file"] = None
            return identity
        key = id(func)
        if key in self.active:
            return identity
        self.active[key] = len(self.active)
        self.quiet += 1
        try:
            identity["code"] = hash_function_ast(func)
            code = getattr(func, "__code__", None)
            closure: tuple[types.CellType, ...] = getattr(func, "__closure__", None) or ()
            if isinstance(code, types.CodeType):
                identity["cells"] = [
                    (name, self.binding(_cell_value(cell)))
                    for name, cell in zip(code.co_freevars, closure, strict=True)
                ]
            identity["defaults"] = [
                (parameter, self.binding(value)) for parameter, value in _function_defaults(func)
            ]
        finally:
            self.quiet -= 1
            del self.active[key]
        return identity

    def binding(self, value: Any) -> Any:
        """The form of a closure cell or default value in a function identity."""
        from pivot import compose

        if value is _EMPTY_CELL:
            return ["empty"]
        if _is_artifact_handles(value, compose.ArtifactHandle):
            return ["handle"]
        return self.build(value)

    # -- composite rows: their state is formed, one step per part --------------------------------
    # A row returns the value's form when it forms no part, else the generator that forms them.

    def sequence(self, value: Any) -> Any:
        items = cast("list[Any] | tuple[Any, ...]", value)
        name = type(value).__name__
        if _SCALAR_TYPE_IDS.issuperset(map(id, map(type, items))):
            return [name, list(items)]
        return self.item_rows(name, items)

    def item_rows(self, name: str, items: Iterable[Any]) -> _Rows:
        """`[name, forms]`, each item formed at `i:INDEX`."""
        built = list[Any]()
        for index, item in enumerate(items):
            built.append((yield (f"i:{index}", item)))
        return [name, built]

    def unordered(self, value: Any) -> Any:
        """An exact set or frozenset (iterating it runs no code: its members are hashed already)."""
        return self.members(type(value).__name__, list(cast("set[Any] | frozenset[Any]", value)))

    def members(self, name: str, members: list[Any]) -> Any:
        """`[name, forms]` for a set's members, in sorted order (`member_rows`)."""
        if _SCALAR_TYPE_IDS.issuperset(map(id, map(type, members))):
            if len(members) > 1:
                members.sort(key=json.dumps)
            return [name, members]
        return self.member_rows(name, members)

    def member_rows(self, name: str, members: list[Any]) -> _Rows:
        """Each member's form, at `_PENDING_STEP` until all are formed, then sorted by text, its
        reports settled at `s:RANK` (`_ranked`)."""
        forms = list[Any]()
        spans = list[tuple[int, int]]()
        for member in members:
            start = len(self.reports)
            forms.append((yield (_PENDING_STEP, member)))
            spans.append((start, len(self.reports)))
        order, ranks = _ranked(self.texts(forms))
        for span, rank in zip(spans, ranks, strict=True):
            self.settle(span, f"s:{rank}")
        return [name, [forms[index] for index in order]]

    def settle(self, span: tuple[int, int], step: str) -> None:
        """Give the reports in `span` their step in place of `_PENDING_STEP`."""
        position = len(self.path)
        for index in range(*span):
            path, kind, obj = self.reports[index]
            self.reports[index] = ((*path[:position], step, *path[position + 1 :]), kind, obj)

    def mapped(self, tag: str, items: list[tuple[Any, Any]], *, ordered: bool) -> Any:
        """`[tag, entries]` for a mapping's `(key, value)` items, sorted by their texts unless the
        mapping keeps an order of its own (main's rule for a dict: its insertion order is not
        recorded); items with parts take `mapped_rows`."""
        if _SCALAR_TYPE_IDS.issuperset(
            map(id, map(type, (part for pair in items for part in pair)))
        ):
            entries = [[key, item] for key, item in items]
            if not ordered and len(entries) > 1:
                entries.sort(key=json.dumps)
            return [tag, entries]
        return self.mapped_rows(tag, items, ordered=ordered)

    def mapped_rows(self, tag: str, items: list[tuple[Any, Any]], *, ordered: bool) -> _Rows:
        """Each entry's `[key form, value form]`: its key's reports settled at `kk:<key text>`, its
        value formed at `k:<key text>`; sorted by their texts unless `ordered`."""
        entries = list[Any]()
        for key, item in items:
            start = len(self.reports)
            key_form = yield (_PENDING_STEP, key)
            # The key's own reports take its step; a key too deep to write is the mapping's.
            end = len(self.reports)
            key_text = self.text(key_form)
            self.settle((start, end), f"kk:{key_text}")
            entries.append([key_form, (yield (f"k:{key_text}", item))])
        if not ordered and len(entries) > 1:
            self.sort(entries)
        return [tag, entries]

    def mapping(self, value: Any) -> Any:
        """A dict or `Counter`: its entries in sorted order (main's rule)."""
        tag = "dict" if type(value) is dict else type(value).__name__
        return self.mapped(tag, list(_dict_items(value)), ordered=False)

    def ordered_mapping(self, value: Any) -> Any:
        """An `OrderedDict` in its logical order, unless reading it would run key code."""
        contents = _ordered_value(value)
        return self.opaque(value) if contents is _UNREAD else self.contents(contents)

    def mapping_proxy(self, value: Any) -> Any:
        """A `MappingProxyType`, by the mapping it shows (`_proxied_mapping`): a dict's entries,
        read through `dict`'s own method, or any other mapping formed by its state (`px`), so no
        method of that mapping runs."""
        shown = _proxied_mapping(value)
        if type(shown) is dict:
            if _scalar_mapping(shown):
                return self.repr_row(value)
            return self.mapped("mappingproxy", list(_dict_items(shown)), ordered=False)
        return self.part_rows(["mappingproxy"], ("px", shown))

    def contents(self, value: "_Contents") -> Any:
        """The members or entries of a subclass of a built-in hash container (`_Contents`), as the
        container writes them."""
        if value.tag == "set" or value.tag == "frozenset":
            return self.members(value.tag, list(value.items))
        return self.mapped(value.tag, value.items, ordered=value.tag == "OrderedDict")

    def default_mapping(self, value: Any) -> Any:
        return self.default_rows(value.default_factory, list(_dict_items(value)))

    def default_rows(self, factory: Any, items: list[tuple[Any, Any]]) -> _Rows:
        factory_form = yield ("df", factory)
        entries = self.mapped("defaultdict", items, ordered=False)
        if type(entries) is _GENERATOR:
            entries = yield from cast("_Rows", entries)
        return ["defaultdict", factory_form, entries[1]]

    def deque_row(self, value: Any) -> Any:
        items = list(value)
        if _SCALAR_TYPE_IDS.issuperset(map(id, map(type, items))):
            return self.repr_row(value)
        return self.deque_rows(value.maxlen, items)

    def deque_rows(self, maxlen: int | None, items: list[Any]) -> _Rows:
        _, built = yield from self.item_rows("deque", items)
        return ["deque", maxlen, built]

    def chain_map(self, value: Any) -> Any:
        maps = cast("list[Any]", value.maps)
        if type(maps) is list and all(_scalar_mapping(item) for item in maps):
            return self.repr_row(value)
        return self.part_rows(
            ["ChainMap"], *((f"mp:{index}", item) for index, item in enumerate(maps))
        )

    def namespace(self, value: Any) -> Any:
        attributes = _instance_dict(types.SimpleNamespace, value)
        if _scalar_mapping(attributes):
            return self.repr_row(value)
        return self.namespace_rows(value, _type_of(value))

    def namespace_rows(self, value: Any, value_type: type[Any]) -> _Rows:
        attributes = yield from self.attribute_rows(value, value_type)
        if attributes is None:
            return self.opaque(value)
        return ["namespace", attributes]

    def method(self, value: Any) -> Any:
        """A bound method: its function and the object it is bound to, each formed, so a method
        bound to an instance holds that instance's state. A library method bound to a class, a
        scalar, a module or a logger, or a library module's export, keeps main's
        `["external", name]`."""
        function = value.__func__
        if not is_user_code(function) and not _carries_instance(value):
            return self.external(value)
        return self.part_rows(["method"], ("mf", function), ("ms", value.__self__))

    def builtin(self, value: Any) -> Any:
        """A built-in function or method: by name (main's `["external", name]`), unless it is
        bound to an object whose state it may read, which is formed (`rng.random`: an opaque
        `random.Random`)."""
        if not _carries_instance(value):
            return self.external(value)
        return self.part_rows(["bmethod", value.__qualname__], ("ms", value.__self__))

    def partial(self, value: Any) -> Any:
        if _read_step(value, "wr") is not _UNREAD:
            self.report(_ReportKind.FUNCTION, value)
        return self.partial_rows(value.func, value.args, value.keywords)

    def partial_rows(self, func: Any, args: tuple[Any, ...], keywords: Mapping[str, Any]) -> _Rows:
        func_form = yield ("pf", func)
        args_form = yield from self.argument_rows(args)
        keywords_form = yield from self.keyword_rows(keywords)
        return ["partial", func_form, args_form, keywords_form]

    def argument_rows(self, args: tuple[Any, ...]) -> _Rows:
        if _SCALAR_TYPE_IDS.issuperset(map(id, map(type, args))):
            return ["tuple", list(args)]
        built = list[Any]()
        for index, item in enumerate(args):
            built.append((yield (f"pa:{index}", item)))
        return ["tuple", built]

    def keyword_rows(self, keywords: Mapping[str, Any]) -> _Rows:
        entries = list[Any]()
        for name, item in keywords.items():
            entries.append([name, (yield (f"pk:{name}", item))])
        if len(entries) > 1:
            self.sort(entries)
        return ["dict", entries]

    def method_wrapper(self, value: Any) -> Any:
        """A classmethod or staticmethod object: its function."""
        return self.part_rows([type(value).__name__], ("cm", value.__func__))

    def property_row(self, value: property) -> Any:
        return self.part_rows(
            ["property"], ("pg", value.fget), ("ps", value.fset), ("pd", value.fdel)
        )

    def cached_property_row(self, value: Any) -> Any:
        return self.part_rows(["cached_property"], ("cp", value.func))

    def cache_wrapper(self, value: Any) -> Any:
        """A user cache's identity and statically readable settings, or a library name, its module
        reported (`_library_callable_module`).

        Only the shared follower traverses user wrapper metadata. Replaced `cache_parameters`
        keeps unreadable settings in C and makes a user cache opaque.
        """
        if not is_user_code(value):
            declared = getattr(value, "__module__", None)
            accepted = declared if type(declared) is str else None
            if (module := _library_callable_module(value, accepted)) is not None:
                self.report(_ReportKind.EXTERNAL, module)
            return ["external", _library_name(value)]
        self.report(_ReportKind.FUNCTION, value)
        attributes = _instance_dict(_type_of(value), value) or {}
        settings = _lru_cache_settings(attributes.get("cache_parameters"))
        if settings is None:
            return self.opaque(value)
        return ["wrapped", "functools._lru_cache_wrapper", self.identity(value), settings]

    def type_alias(self, value: Any) -> Any:
        """A known exact stdlib alias (`list[int]`, `collections.abc.Callable[[int], str]`), by its
        native type, unpacked flag, origin (`to`) and arguments (`ta`), read through C members.
        User-defined subclasses do not take this row: native fields omit their Python state.
        A class in the expression is a label, as anywhere."""
        origin, args = _GENERIC_ALIAS_ORIGIN(value), _GENERIC_ALIAS_ARGS(value)
        if type(origin) is type and not is_user_code(origin) and _library_type_arguments(args):
            return self.repr_row(value)
        return self.part_rows(
            ["alias", _definition_ref(_type_of(value)), _GENERIC_ALIAS_UNPACKED(value)],
            ("to", origin),
            ("ta", args),
        )

    def union_alias(self, value: Any) -> Any:
        """A `types.UnionType` (`str | None`), by its arguments (`ta`), read through its own C
        member."""
        args = _UNION_ARGS(value)
        if _library_type_arguments(args):
            return self.repr_row(value)
        return self.part_rows(["union"], ("ta", args))

    def instance(self, value: Any) -> Any:
        """An object of a type with no exact row: the row its type's real MRO decides
        (`_instance_route`), decided once per type in this call."""
        value_type: type[Any] = type(value)  # pyright: ignore[reportUnknownVariableType] - any class
        route = self.routes.get(id(value_type))
        if route is None:
            route = self.routes[id(value_type)] = _instance_route(value_type)
        return route(self, value, value_type)

    def class_row(self, value: Any, _value_type: type[Any]) -> Any:
        return self.class_label(value)

    def hooked_instance(self, _value: Any, value_type: type[Any]) -> Any:
        """An instance of a class `hooked` names: its class's key would read the class."""
        return self.hooked(value_type)

    def secret(self, value: Any, _value_type: type[Any]) -> Any:
        from pivot import parameters

        return ["secret", parameters.secret_digest(value)]

    def numpy_row(self, value: Any, value_type: type[Any]) -> Any:
        return self.numpy(sys.modules["numpy"], value, value_type)

    def user_instance(self, value: Any, value_type: type[Any]) -> Any:
        return self.state("inst", value, value_type, user=True)

    def library_instance(self, value: Any, value_type: type[Any]) -> Any:
        """A library class's instance. A proxy, whose class computes its attributes
        (`_forwards_attributes`), is reported (`_ReportKind.PROXY`): what it forwards to is built
        by code no form reads. A library routine or a library module's own callable export (a
        ufunc such as `numpy.log`), bound to no object whose state it may read, is named as main
        names it (`_names_a_library_callable`). Any other one is formed by its state."""
        pandas = sys.modules.get("pandas")
        if pandas is not None:
            if value is pandas.NaT:
                return self.repr_row(value)
            if value_type is pandas.Timestamp:
                return self.zoned(value)
            if value_type is pandas.Timedelta:
                return self.repr_row(value)
        argparse = sys.modules.get("argparse")
        if (
            argparse is not None
            and value_type is argparse.Namespace
            and _scalar_mapping(_instance_dict(value_type, value))
        ):
            return self.repr_row(value)
        if value_type is getattr(typing, "_GenericAlias", None) or value_type is getattr(
            typing, "_UnionGenericAlias", None
        ):
            attributes = _instance_dict(value_type, value) or {}
            args = attributes.get("__args__")
            origin = attributes.get("__origin__")
            library_origin = origin is vars(typing)["Union"] or (
                type(origin) is type and not is_user_code(origin)
            )
            if (
                library_origin
                and type(args) is tuple
                and _library_type_arguments(cast("tuple[Any, ...]", args))
            ):
                return self.repr_row(value)
        fields = next(
            (
                namespace["_fields"]
                for klass in _class_mro(value_type)
                if "_fields" in (namespace := _class_namespace(klass))
            ),
            None,
        )
        if (
            _on_mro(value_type, tuple)
            and type(fields) is tuple
            and _class_namespace(value_type).get("__slots__") == ()
            and _instance_dict(value_type, value) is None
        ):
            return self.item_rows(_class_name(value_type), _tuple_iter(value))
        if _forwards_attributes(value_type):
            self.report(_ReportKind.PROXY, value)
            return ["proxy", _definition_ref(value_type)]
        if _names_a_library_callable(value, value_type):
            return self.external(value)
        return self.state("inst", value, value_type, user=False)

    def state(self, tag: str, value: Any, value_type: type[Any], *, user: bool) -> Any:
        """An instance by its state (`field_rows`): a user class by its key, reported for its class
        node at `cls`; a library class by its definition name, its module reported at `cls`
        (`reached_module`). Opaque when its layout holds state no descriptor shows (`_layout`)."""
        layout = self.layout(value_type)
        if not layout.readable:
            return self.opaque(value)
        return self.state_rows(tag, value, value_type, layout, user=user)

    def state_rows(
        self, tag: str, value: Any, value_type: type[Any], layout: "_Layout", *, user: bool
    ) -> _Rows:
        fields = yield from self.field_rows(value, value_type, layout)
        if fields is None:
            return self.opaque(value)
        if not user:
            self.reached_module(value_type, "cls")
            return [tag, _definition_ref(value_type), fields]
        self.report(_ReportKind.CLASS, value_type, "cls")
        return [tag, self.label(value_type), fields]

    def field_rows(self, value: Any, value_type: type[Any], layout: "_Layout") -> _Rows:
        """An instance's state: its `__dict__` (`d`, by attribute name), its slots (`s`, by
        `_slot_values` label) and the value of its built-in base type (`bv`), each read through C;
        None when its `__dict__` holds a name that is not a string."""
        state = dict[str, Any]()
        attributes = yield from self.attribute_rows(value, value_type)
        if attributes is None:
            return None
        if attributes:
            state["d"] = attributes
        slots = list[Any]()
        for label, item in _slot_values(value_type, value):
            slots.append([label, (yield (f"sl:{label}", item))])
        if slots:
            state["s"] = slots
        reader = _SOLID_READERS.get(id(layout.solid))
        if reader is not None:
            builtin = reader(value)
            if builtin is _UNREAD:
                return None
            state["bv"] = yield ("bv", builtin)
        return state

    def attribute_rows(self, value: Any, value_type: type[Any]) -> _Rows:
        """The `[name, form]` pairs of `value`'s instance `__dict__`, by name, or None when a name
        is not an exact string. The dict is read through `dict`'s own C methods (`_dict_items`),
        so no method of a dict subclass or of a key runs."""
        attributes = _instance_dict(value_type, value)
        items = list(_dict_items(attributes)) if attributes is not None else []
        if not all(type(name) is str for name, _ in items):
            return None
        items.sort(key=operator.itemgetter(0))
        if _SCALAR_TYPE_IDS.issuperset(map(id, map(type, (item for _, item in items)))):
            return [[name, item] for name, item in items]
        built = list[Any]()
        for name, item in items:
            built.append([name, (yield (f"at:{name}", item))])
        return built

    def loader(self, value: Any, value_type: type[Any]) -> Any:
        """A pivot loader: its class's key, reported for its loader-class node at `cls`, and its
        state, whose code its holder walks. A loader whose class defines `__call__` is reported
        as callable too (`_ReportKind.CALLABLE`)."""
        layout = self.layout(value_type)
        if not layout.readable:
            return self.opaque(value)
        return self.loader_rows(value, value_type, layout)

    def loader_rows(self, value: Any, value_type: type[Any], layout: "_Layout") -> _Rows:
        fields = yield from self.field_rows(value, value_type, layout)
        if fields is None:
            return self.opaque(value)
        self.report(_ReportKind.LOADER, value_type, "cls")
        if _user_defined_method(value_type, "__call__") is not None:
            self.report(_ReportKind.CALLABLE, value)
        return ["loader", self.label(value_type), fields]

    def exception(self, value: Any, value_type: type[Any]) -> Any:
        """An exception: its class, its `args`, the fields of the built-in exception classes on
        its MRO (`_exception_fields`: `OSError.filename`, `StopIteration.value`), its `__dict__`
        and its slots."""
        layout = self.layout(value_type)
        if not layout.readable:
            return self.opaque(value)
        return self.exception_rows(value, value_type, layout)

    def exception_rows(self, value: Any, value_type: type[Any], layout: "_Layout") -> _Rows:
        user = is_user_code(value_type)
        if user:
            self.report(_ReportKind.CLASS, value_type, "cls")
        else:
            self.reached_module(value_type, "cls")
        state = dict[str, Any]()
        state["args"] = yield ("ea", _exception_args(value))
        found = _exception_fields(value_type, value)
        if found:
            fields = list[Any]()
            for name, item in found:
                fields.append([name, (yield (f"ec:{name}", item))])
            state["c"] = fields
        own = yield from self.field_rows(value, value_type, layout)
        if own is None:
            return self.opaque(value)
        state.update(own)
        label = self.label(value_type) if user else _definition_ref(value_type)
        return ["exc", label, state]

    def enum_member(self, value: Any, value_type: type[Any]) -> Any:
        """An Enum member: its class (a user Enum's by its key, reported for its class node; a
        library Enum's by its definition name, its module reported: `reached_module`), its name and
        its value's form (`ev`). A value is not in a class statement's syntax tree (`PICK =
        settings.VALUE`), so it is formed."""
        attributes = _instance_dict(value_type, value) or {}
        name = attributes.get("_name_")
        if is_user_code(value_type):
            self.report(_ReportKind.CLASS, value_type, "cls")
            label = self.label(value_type)
        else:
            self.reached_module(value_type, "cls")
            label = _definition_ref(value_type)
        head = ["enum", label, name if type(name) is str else None]
        return self.part_rows(head, ("ev", attributes.get("_value_")))

    def logger(self, value: Any, value_type: type[Any]) -> Any:
        """A `logging.Logger`, by its name: configuration, not data (main's policy)."""
        attributes = _instance_dict(value_type, value) or {}
        return ["logger", attributes.get("name")]

    def module_subclass(self, value: Any, _value_type: type[Any]) -> Any:
        return self.module(value)

    def numpy(self, numpy: Any, value: Any, value_type: type[Any]) -> Any:
        """A numpy array, scalar or dtype by its data, read through numpy's own C descriptors and
        methods, so no `dtype` or `tobytes` a subclass defines runs; a user subclass of a numpy
        scalar adds its class's key, reported for its class node, its attributes and its slots.
        `_UNREAD` for any other object."""
        if _class_module(value_type) == "numpy" and (
            value_type is numpy.bool_ or _on_mro(value_type, numpy.integer)
        ):
            # Integral/bool reprs retain the complete type and value; no dtype bits are omitted.
            return self.repr_row(value)
        for klass in _class_mro(value_type):
            if klass is numpy.ndarray:
                if value_type is not numpy.ndarray:
                    return self.opaque(value)
                dtype = value.dtype
                if dtype.hasobject and dtype.fields is not None:
                    return self.opaque(value)
                if dtype.hasobject:
                    head = ["ndarray-obj", list(value.shape)]
                    items = ((f"nf:{index}", item) for index, item in enumerate(value.flat))
                    return self.object_array_rows(head, items)
                data = numpy.ascontiguousarray(value).tobytes()
                return ["ndarray", dtype.descr, list(value.shape), xxhash.xxh64(data).hexdigest()]
            if klass is numpy.generic:
                dtype = _class_namespace(numpy.generic)["dtype"].__get__(value)
                if dtype.hasobject:
                    return self.opaque(value)
                data = numpy.generic.tobytes(value).hex()
                if is_user_code(value_type):
                    return self.numpy_scalar_rows(value, value_type, dtype.descr, data)
                return ["np", dtype.descr, data]
            if klass is numpy.dtype:
                return ["np.dtype", value.descr]
        return _UNREAD

    def object_array_rows(self, head: list[Any], items: Iterator[_Request]) -> _Rows:
        built = list[Any]()
        for request in items:
            built.append((yield request))
        return [*head, built]

    def numpy_scalar_rows(self, value: Any, value_type: type[Any], descr: Any, data: str) -> _Rows:
        layout = self.layout(value_type)
        if layout.dict_descriptor is None and _class_dictoffset(value_type) != 0:
            return self.opaque(value)
        attributes = yield from self.attribute_rows(value, value_type)
        if attributes is None:
            return self.opaque(value)
        slots = list[Any]()
        for label, item in _slot_values(value_type, value):
            slots.append([label, (yield (f"sl:{label}", item))])
        self.report(_ReportKind.CLASS, value_type, "cls")
        return ["np", self.label(value_type), descr, data, attributes, slots]


def _proxied_mapping(proxy: Any) -> Any:
    """The mapping a `MappingProxyType` shows, its one referent (`gc.get_referents`, the proxy's C
    traversal), so no method of the proxy or of the mapping runs."""
    return gc.get_referents(proxy)[0]


@dataclasses.dataclass(frozen=True, slots=True, eq=False)
class _Contents:
    """The members (`set`, `frozenset`) or `(key, value)` items (`dict`, `OrderedDict`) of an
    instance of a subclass of a built-in hash container, read through the container's own C
    iterator (`_SOLID_READERS`) into a list: building a container of the base type again would
    hash and compare them, running a member's `__hash__` or `__eq__`. `_form` writes it as the
    container (`_FormBuilder.contents`), and a cache hit reaches inside it (`_value_part`)."""

    tag: str
    items: list[Any]


def _lru_cache_settings(function: Any) -> list[Any] | None:
    """The settings exposed by a stdlib `cache_parameters` closure, without calling it.

    Stacked native caches can expose a copied inner closure, not their own settings.
    Return None for an accessor not made by stdlib `lru_cache`.
    """
    if type(function) is not types.FunctionType:
        return None
    code = function.__code__
    if not any(code is known for known in _LRU_PARAMETERS_CODES):
        return None
    closure = function.__closure__ or ()
    cells = dict(zip(code.co_freevars, closure, strict=True))
    return [_cell_value(cells["maxsize"]), _cell_value(cells["typed"])]


_LRU_CACHE_TYPE: type[Any] = functools._lru_cache_wrapper  # pyright: ignore[reportPrivateUsage] - the C cache wrapper has no public type name

# The code of the `cache_parameters` functions `functools.lru_cache` gives a wrapper: one where it
# wraps a function at once (`lru_cache(f)`), one where its decorator does (`lru_cache()(f)`).
_LRU_PARAMETERS_CODES = tuple(
    cast("types.FunctionType", vars(wrapper)["cache_parameters"]).__code__
    for wrapper in (functools.lru_cache(len), functools.lru_cache()(len))
)
# `types.GenericAlias`'s and `types.UnionType`'s own C members, read so no attribute an alias
# forwards to its origin answers instead.
_GENERIC_ALIAS_ORIGIN = cast(
    "Callable[[Any], Any]", _class_namespace(types.GenericAlias)["__origin__"].__get__
)
_GENERIC_ALIAS_ARGS = cast(
    "Callable[[Any], tuple[Any, ...]]", _class_namespace(types.GenericAlias)["__args__"].__get__
)
_GENERIC_ALIAS_UNPACKED = cast(
    "Callable[[Any], bool]", _class_namespace(types.GenericAlias)["__unpacked__"].__get__
)
_UNION_ARGS = cast(
    "Callable[[Any], tuple[Any, ...]]",
    _class_namespace(cast("type", cast("object", types.UnionType)))["__args__"].__get__,
)
# CPython exposes this descriptor type directly: importing must not construct a probe class.
_TUPLEGETTER = cast("type[Any]", importlib.import_module("_collections")._tuplegetter)
_PURE_PATH_TYPES = (
    pathlib.PurePath,
    pathlib.PurePosixPath,
    pathlib.PureWindowsPath,
    pathlib.Path,
    pathlib.PosixPath,
    pathlib.WindowsPath,
)
# The rows `_FormBuilder.enter` takes by a value's exact type, by the type's id (a dict keyed by
# the type would hash it: a metaclass `__hash__`). Leaf rows hold no state of their own to walk.
_LEAF_ROWS: dict[int, Callable[[_FormBuilder, Any], Any]] = {
    **{
        id(value_type): _FormBuilder.repr_row
        for value_type in (
            bytes,
            bytearray,
            complex,
            range,
            decimal.Decimal,
            fractions.Fraction,
            uuid.UUID,
            datetime.date,
            datetime.timedelta,
            datetime.timezone,
            type(...),
            type(NotImplemented),
            *_PURE_PATH_TYPES,
        )
    },
    **{
        id(value_type): _FormBuilder.type_name
        for value_type in (
            typing.TypeVar,
            typing.ParamSpec,
            typing.TypeVarTuple,
            typing.TypeAliasType,
        )
    },
    id(datetime.datetime): _FormBuilder.zoned,
    id(datetime.time): _FormBuilder.zoned,
    id(slice): _FormBuilder.slice_row,
    id(re.Pattern): _FormBuilder.pattern,
    id(type): _FormBuilder.class_label,
    id(types.ModuleType): _FormBuilder.module,
    id(types.FunctionType): _FormBuilder.function,
    id(_TUPLEGETTER): _FormBuilder.tuplegetter,
}
_ROWS: dict[int, Callable[[_FormBuilder, Any], Any]] = {
    id(list): _FormBuilder.sequence,
    id(tuple): _FormBuilder.sequence,
    id(set): _FormBuilder.unordered,
    id(frozenset): _FormBuilder.unordered,
    id(dict): _FormBuilder.mapping,
    id(collections.Counter): _FormBuilder.mapping,
    id(types.MappingProxyType): _FormBuilder.mapping_proxy,
    id(collections.OrderedDict): _FormBuilder.ordered_mapping,
    id(collections.defaultdict): _FormBuilder.default_mapping,
    id(collections.deque): _FormBuilder.deque_row,
    id(collections.ChainMap): _FormBuilder.chain_map,
    id(types.SimpleNamespace): _FormBuilder.namespace,
    id(types.MethodType): _FormBuilder.method,
    id(types.BuiltinFunctionType): _FormBuilder.builtin,
    id(functools.partial): _FormBuilder.partial,
    id(functools.partialmethod): _FormBuilder.partial,
    id(classmethod): _FormBuilder.method_wrapper,
    id(staticmethod): _FormBuilder.method_wrapper,
    id(property): _FormBuilder.property_row,
    id(functools.cached_property): _FormBuilder.cached_property_row,
    id(_LRU_CACHE_TYPE): _FormBuilder.cache_wrapper,
    id(types.GenericAlias): _FormBuilder.type_alias,
    id(cast("type[Any]", type(Callable[..., object]))): _FormBuilder.type_alias,
    id(types.UnionType): _FormBuilder.union_alias,
    id(_Contents): _FormBuilder.contents,
}
# The rows `_FormBuilder.instance` takes by a class on a value's real MRO, by the class's id.
_MRO_ROWS: dict[int, Callable[[_FormBuilder, Any, type[Any]], Any]] = {
    id(BaseException): _FormBuilder.exception,
    id(enum.Enum): _FormBuilder.enum_member,
    id(logging.Logger): _FormBuilder.logger,
    id(types.ModuleType): _FormBuilder.module_subclass,
}


def _static_attribute(value: Any, value_type: type[Any], name: str) -> Any:
    """Attribute `name` of `value`, read without running code a Python class defines: its
    instance `__dict__` (`_instance_dict`), then the nearest entry on its type's real MRO when
    that entry is a plain value or a C getset or member descriptor. None otherwise."""
    attributes = _instance_dict(value_type, value)
    if attributes is not None and type(attributes) is dict and name in attributes:
        return attributes[name]
    for klass in _class_mro(value_type):
        namespace = _class_namespace(klass)
        if name in namespace:
            entry = namespace[name]
            if type(entry) is _GETSET_DESCRIPTOR or type(entry) is _MEMBER_DESCRIPTOR:
                try:
                    return entry.__get__(value, value_type)
                except AttributeError:
                    return None
            return entry if type(entry) is str else None
    return None


# The objects a library callable may be bound to without reading state no fingerprint records
# (`_carries_instance`).
_STATELESS_RECEIVERS = (types.ModuleType, type, bool, int, float, str, bytes, logging.Logger)


def _forwards_attributes(cls: type[Any]) -> bool:
    """Whether a class on `cls`'s real MRO, other than a built-in one, a `typing` one or pydantic's
    `BaseModel`, defines `__getattr__` or `__getattribute__`: its instances' attributes are
    computed by its code (a proxy forwards them to a target it builds when it is first used),
    read through `type`'s own descriptors. `BaseModel.__getattr__` answers from the private and
    extra fields the model's slots hold, which its form reads; a `typing` alias (`List[int]`,
    `Optional[str]`, `Literal["a"]`) forwards to its origin, and keeps its origin and arguments in
    its `__dict__`, which its form reads."""
    pydantic_main = sys.modules.get("pydantic.main")
    model = getattr(pydantic_main, "BaseModel", None) if pydantic_main is not None else None
    return any(
        klass is not model
        and _class_module(klass) not in ("builtins", "typing")
        and (
            "__getattr__" in _class_namespace(klass)
            or "__getattribute__" in _class_namespace(klass)
        )
        for klass in _class_mro(cls)
    )


def _attribute_hook(cls: type[Any]) -> type[Any] | None:
    """The user class on the real MRO of `cls`'s metaclass that defines `__getattribute__` or
    `__getattr__`, or None: with one, reading any attribute of `cls` (its source, its fields, its
    members) runs that code, so the walk refuses `cls` before it reads anything of it. Decided
    from `type`'s own descriptors, once per class per `fingerprint_pass()`."""
    meta: type[Any] = type(cls)
    if meta is type:
        return None
    return _memoized("attribute-hook", cls, lambda: _read_attribute_hook(meta))


def _read_attribute_hook(meta: type[Any]) -> type[Any] | None:
    for klass in _class_mro(meta):
        if klass is type or klass is object:
            return None
        namespace = _class_namespace(klass)
        hooks = "__getattribute__" in namespace or "__getattr__" in namespace
        if hooks and _is_user_class(klass):
            return klass
    return None


def _hooked_class_message(cls: type[Any]) -> str:
    """The refusal of class `cls`, whose metaclass answers attribute reads with user code
    (`_attribute_hook`)."""
    hook = _attribute_hook(cls)
    meta = _definition_ref(hook) if hook is not None else "?"
    return display.compose(
        "{prefix}class '{ref}' has the metaclass '{meta}', whose "
        + "`__getattribute__` or `__getattr__` is user code, so reading the class runs it.\n"
        + "Pivot reads a class through `type`'s own descriptors and runs none of its code; this "
        + "class answers attribute reads with code, so what it holds could change unseen, which "
        + "can cause silent wrong outputs.\n"
        + "Fix: remove `__getattribute__` and `__getattr__` from the metaclass, or move the "
        + "values the stage needs into its StageParams.\n{suppression}",
        prefix=_stage_prefix(),
        ref=_definition_ref(cls),
        meta=meta,
        suppression=_SUPPRESSION,
    )


def _proxy_message(binding: str, value: Any) -> str:
    """The refusal of library instance `value`, a proxy (`_forwards_attributes`), at `binding`."""
    return display.compose(
        "{prefix}value '{binding}' is a proxy (type: {kind}) whose class computes its attributes "
        + "(`__getattr__` or `__getattribute__`).\n"
        + "Pivot reads a value through its state and runs none of its code, so what the proxy "
        + "forwards to (a value built when it is first used, or read from a file) would go "
        + "unseen, which can cause silent wrong outputs.\n"
        + "Fix: read the value from a pipeline input, or move it into a StageParams field.\n"
        + "{suppression}",
        prefix=_stage_prefix(),
        binding=binding,
        kind=_definition_ref(type(value)),
        suppression=_SUPPRESSION,
    )


def _names_a_library_callable(value: Any, value_type: type[Any]) -> bool:
    """Main's `_is_library_callable(value) and not _carries_instance(value)` for an instance of
    a library class, its attributes read by `_static_attribute`, so an object that answers every
    name (a `MagicMock`) makes nothing new while it is asked: a routine (`inspect.isroutine`,
    decided on its type) or a library module's own export (`_is_static_library_export`), whose
    `__self__`, if any, holds no state the fingerprint misses."""
    if not callable(value):
        return False
    export = _is_static_library_export(value, value_type)
    if not export and not inspect.isroutine(value):
        return False
    bound = _static_attribute(value, value_type, "__self__")
    return export or bound is None or issubclass(type(bound), _STATELESS_RECEIVERS)


def _is_static_library_export(value: Any, value_type: type[Any]) -> bool:
    """Whether a library module binds `value` under its own `__name__` (`_library_module`), its
    name and module read by `_static_attribute`."""
    name = _static_attribute(value, value_type, "__name__")
    if type(name) is not str:
        return False
    module_name = _static_attribute(value, value_type, "__module__")
    candidates: list[object] = (
        [sys.modules.get(module_name)] if type(module_name) is str else list(sys.modules.values())
    )
    return any(
        issubclass(type(module), types.ModuleType)
        and _module_namespace(cast("types.ModuleType", module)).get(name) is value
        and not is_user_code(module)
        for module in candidates
    )


def _scalar_mapping(value: Any) -> bool:
    """An exact dict whose keys and values have complete, code-free scalar reprs."""
    return type(value) is dict and _SCALAR_TYPE_IDS.issuperset(
        map(id, map(type, (part for pair in _dict_items(value) for part in pair)))
    )


def _library_type_arguments(args: tuple[Any, ...]) -> bool:
    """Flat library-only type arguments whose complete repr carries no user code dependency."""
    return all(arg is Ellipsis or (type(arg) is type and not is_user_code(arg)) for arg in args)


def _instance_route(value_type: type[Any]) -> Callable[[_FormBuilder, Any, type[Any]], Any]:
    """The row `_FormBuilder.instance` takes for an object of `value_type`, which has no exact
    row, decided along its real MRO: a class, a pydantic secret, a pivot loader, the nearest
    `_MRO_ROWS` class, a numpy array, scalar or dtype, then a user or a library instance."""
    if issubclass(value_type, type):
        return _FormBuilder.class_row
    if _attribute_hook(value_type) is not None:
        return _FormBuilder.hooked_instance
    mro = _class_mro(value_type)
    if _is_secret_type(mro):
        return _FormBuilder.secret
    if _is_pivot_loader_class(value_type):
        return _FormBuilder.loader
    for klass in mro:
        row = _MRO_ROWS.get(id(klass))
        if row is not None:
            return row
    numpy = sys.modules.get("numpy")
    if numpy is not None:
        arrays = (numpy.ndarray, numpy.generic, numpy.dtype)
        if any(klass is array for klass in mro for array in arrays):
            return _FormBuilder.numpy_row
    if is_user_code(value_type):
        return _FormBuilder.user_instance
    return _FormBuilder.library_instance


def _is_secret_type(mro: tuple[type, ...]) -> bool:
    """Whether a real MRO holds a pydantic secret type (`SecretStr`, `SecretBytes`,
    `Secret[T]`), by identity; none can while pydantic is not imported."""
    if "pydantic" not in sys.modules:
        return False
    from pivot import parameters

    secrets = parameters._SECRET_TYPES  # pyright: ignore[reportPrivateUsage] - the secret types the lock file digests
    return any(klass is secret for klass in mro for secret in secrets)


def _ranked(texts: list[str]) -> tuple[list[int], list[int]]:
    """The indexes of `texts` in sorted order, and each text's rank: the position in that order
    of the first text equal to it, so equal texts share a rank and no rank follows the hash
    seed (a set's `s:RANK` step)."""
    order = sorted(range(len(texts)), key=texts.__getitem__)
    ranks = [0] * len(texts)
    rank = 0
    for position, index in enumerate(order):
        if position and texts[index] != texts[order[position - 1]]:
            rank = position
        ranks[index] = rank
    return order, ranks


@dataclasses.dataclass(frozen=True, slots=True)
class _Layout:
    """How `_form` reads an instance of one class (`_layout`): whether its layout holds only state
    its descriptors show (`readable`), its nearest built-in base type on its real MRO
    (`solid`; `object` when none), the member descriptors of the slots its classes above that
    declare, each with its label (`<mro index>:<qualname>.<slot>`), and the C descriptor of its
    instances' `__dict__` (None when they have none)."""

    readable: bool
    solid: type
    slots: tuple[tuple[str, Any], ...]
    dict_descriptor: Any


def _ordered_value(value: Any) -> Any:
    """List logical entries without running key code, or `_UNREAD` if that is not possible.

    Even CPython's native OrderedDict key iterator hashes keys. Inspect the backing dict first,
    whose item iterator does not hash, and allow only exact scalar keys with native hashes.
    """
    if any(id(_type_of(key)) not in _ORDERED_KEY_IDS for key, _ in _dict_items(value)):
        return _UNREAD
    return _Contents("OrderedDict", list(_native_ordered_items(value)))


_ORDERED_KEY_IDS = _SCALAR_TYPE_IDS | {id(bytes), id(complex)}


# How `_form` reads the value of an instance of a subclass of a built-in type (`bv`), as an exact
# object of that type, through the type's own C methods, so no method the subclass defines runs.
# A hash container's members are kept in a list (`_Contents`): building the container again would
# hash and compare them.
_SOLID_READERS: dict[int, Callable[[Any], Any]] = {
    id(int): int.__index__,
    id(float): float.__float__,
    id(complex): complex.__complex__,
    id(str): str.__str__,
    id(bytes): bytes.__bytes__,
    id(bytearray): lambda value: bytearray.__getitem__(value, slice(None)),
    id(tuple): lambda value: tuple(_tuple_iter(value)),
    id(list): lambda value: list(_list_iter(value)),
    id(dict): lambda value: _Contents("dict", list(_dict_items(value))),
    id(set): lambda value: _Contents("set", list(_set_iter(value))),
    id(frozenset): lambda value: _Contents("frozenset", list(_frozenset_iter(value))),
    id(collections.OrderedDict): _ordered_value,
    id(collections.deque): lambda value: collections.deque(
        _deque_iter(value), _DEQUE_MAXLEN(value)
    ),
    id(functools.partial): lambda value: functools.partial(
        _PARTIAL_FUNC(value), *_PARTIAL_ARGS(value), **_PARTIAL_KEYWORDS(value)
    ),
}
_DEQUE_MAXLEN = cast("Callable[[Any], int | None]", collections.deque.__dict__["maxlen"].__get__)
_PARTIAL_FUNC = cast("Callable[[Any], Any]", functools.partial.__dict__["func"].__get__)
_PARTIAL_ARGS = cast("Callable[[Any], tuple[Any, ...]]", functools.partial.__dict__["args"].__get__)
_PARTIAL_KEYWORDS = cast(
    "Callable[[Any], dict[str, Any]]", functools.partial.__dict__["keywords"].__get__
)


class _RawDictGet(Protocol):
    def __call__(self, mapping: dict[str, Any], key: str, default: object = None, /) -> Any: ...


_dict_get = cast("_RawDictGet", dict.get)
# The built-in types' own C methods `_SOLID_READERS` and `_mapping_items` read a value through,
# typed for any receiver: an override in a subclass does not run.
_tuple_iter = cast("Callable[[Any], Iterator[Any]]", tuple.__iter__)
_list_iter = cast("Callable[[Any], Iterator[Any]]", list.__iter__)
_set_iter = cast("Callable[[Any], Iterator[Any]]", set.__iter__)
_frozenset_iter = cast("Callable[[Any], Iterator[Any]]", frozenset.__iter__)
_deque_iter = cast("Callable[[Any], Iterator[Any]]", collections.deque.__iter__)
_dict_items = cast("Callable[[Any], Collection[tuple[Any, Any]]]", dict.items)
_native_ordered_items = cast(
    "Callable[[Any], Collection[tuple[Any, Any]]]", collections.OrderedDict.items
)


def _layout(cls: type[Any]) -> _Layout:
    """How `_form` reads an instance of `cls` (`_Layout`), from `type`'s own descriptors, once per
    class per `fingerprint_pass()`.

    The solid base is the first class on the real MRO with a reader (`_SOLID_READERS`), or any
    other built-in class but `object`. An instance shows all of its state when the solid base has
    a reader, is an exception (its fields are `_exception_fields`) or is `object`, and the
    instance's size is the solid base's, plus a pointer for each slot its classes above declare
    and for a `__dict__` or `__weakref__` pointer the solid base has none of (a managed dict adds
    none). A larger one keeps C state no descriptor shows: `random.Random`'s generator, a lock, a
    numpy `Generator`. The heap-type flag cannot decide it: `_random.Random`'s subclass is one."""
    return _memoized("layout", cls, lambda: _read_layout(cls))


def _read_layout(cls: type[Any]) -> _Layout:
    mro = _class_mro(cls)
    solid: type = object
    for klass in mro:
        if id(klass) in _SOLID_READERS or (
            klass is not object and _class_module(klass) == "builtins"
        ):
            solid = klass
            break
    slots = list[tuple[str, Any]]()
    for index, klass in enumerate(mro):
        if klass is solid:
            break
        # A snapshot, as in `_user_methods`: another thread can add an entry meanwhile.
        for name, raw in tuple(_class_namespace(klass).items()):
            if type(raw) is _MEMBER_DESCRIPTOR and name not in ("__dict__", "__weakref__"):
                slots.append((f"{index}:{_class_qualname(klass)}.{name}", raw))
    size = _class_basicsize(solid) + _POINTER_SIZE * len(slots)
    if _class_dictoffset(cls) > 0 and _class_dictoffset(solid) <= 0:
        size += _POINTER_SIZE
    if _class_weakrefoffset(cls) > 0 and _class_weakrefoffset(solid) <= 0:
        size += _POINTER_SIZE
    known = solid is object or id(solid) in _SOLID_READERS or _on_mro(solid, BaseException)
    descriptor = instance_descriptors(cls).dict_descriptor
    # An instance dict no C descriptor reads (that of a class that defines `__dict__` itself and
    # has no base whose instances have a `__dict__`, or of a class whose only base is
    # `asyncio.Future`) is state no form can show without running that class's code.
    shown = descriptor is not None or _class_dictoffset(cls) == 0
    return _Layout(
        known and shown and size == _class_basicsize(cls), solid, tuple(slots), descriptor
    )


class InstanceDescriptors(typing.NamedTuple):
    """The C descriptors that read an instance's state (`instance_descriptors`)."""

    dict_descriptor: types.GetSetDescriptorType | types.MemberDescriptorType | None
    slot_descriptors: tuple[types.MemberDescriptorType, ...]


def instance_descriptors(cls: type[Any]) -> InstanceDescriptors:
    """The C descriptors that read an instance of `cls` without running code of it or its
    classes: the `__dict__` getset or member descriptor kept by the first class on its real MRO
    whose namespace holds its own (a member for `types.SimpleNamespace`), which reads that
    `__dict__` also where a class before it shadows it with a `__dict__` property, or None where
    no class keeps one; and the member descriptor of each slot its classes declare. Each is taken
    only from the class it belongs to (`__objclass__`): one copied into another class's namespace
    raises `TypeError` for that class's instances. The MRO and the namespaces are read through
    `type`'s own descriptors (`_class_mro`, `_class_namespace`), so no metaclass code runs."""
    dict_descriptor: types.GetSetDescriptorType | types.MemberDescriptorType | None = None
    slot_descriptors = list[types.MemberDescriptorType]()
    for klass in _class_mro(cls):
        namespace = _class_namespace(klass)
        entry = namespace.get("__dict__")
        if (
            dict_descriptor is None
            and (type(entry) is _GETSET_DESCRIPTOR or type(entry) is _MEMBER_DESCRIPTOR)
            and entry.__objclass__ is klass
        ):
            dict_descriptor = entry
        if "__slots__" in namespace:
            # A snapshot, which `tuple` builds in C under the GIL: another thread can set an
            # attribute of the class meanwhile.
            slot_descriptors.extend(
                slot
                for slot in tuple(namespace.values())
                if type(slot) is _MEMBER_DESCRIPTOR and slot.__objclass__ is klass
            )
    return InstanceDescriptors(dict_descriptor, tuple(slot_descriptors))


def _instance_dict(cls: type[Any], value: Any) -> dict[str, Any] | None:
    """`value`'s instance `__dict__`, without the by-name mark, read through the `__dict__`
    descriptor `instance_descriptors` picks for `cls` (`_layout`), so no code of `cls` runs; None
    when it picks none or what it reads is not a dict. A dict whose keys are not all exact strings
    is returned as it is: rebuilding it would hash and compare its keys, user code, and a form
    takes such a dict as state it cannot read (`_FormBuilder.attribute_rows`)."""
    descriptor = _layout(cls).dict_descriptor
    if descriptor is None:
        return None
    found: object = descriptor.__get__(value, cls)
    if not issubclass(type(found), dict):
        return None
    own = cast("dict[str, Any]", found)
    items = list(_dict_items(own))
    if not all(type(key) is str for key, _ in items):
        return own
    return {key: item for key, item in items if key != _BY_NAME_MARK}


def _slot_values(cls: type[Any], value: Any) -> list[tuple[str, Any]]:
    """The values in the slots of `value`, an instance of `cls`, each with its label
    (`_Layout.slots`); an unset slot is left out. Each is read through its slot's own descriptor,
    so no code of `cls` runs."""
    found = list[tuple[str, Any]]()
    for label, descriptor in _layout(cls).slots:
        try:
            found.append((label, descriptor.__get__(value, cls)))
        except AttributeError:  # an unset slot
            continue
    return found


def _builtin_value(value: Any) -> Any:
    """The value of `value`'s built-in base type as an exact object of it (`_SOLID_READERS`), or
    `_UNREAD` when its type has none."""
    reader = _SOLID_READERS.get(id(_layout(_type_of(value)).solid))
    return _UNREAD if reader is None else reader(value)


def _exception_fields(cls: type[Any], value: BaseException) -> list[tuple[str, Any]]:
    """The fields of exception `value` that the built-in exception classes on its real MRO keep
    in C, outside `args` and `__dict__` (`OSError.errno`, `strerror`, `filename`, `filename2`,
    `StopIteration.value`, `SyntaxError` and `UnicodeError` fields), each read through its own
    member or getset descriptor, the nearest by name; one unset is left out. Where it was raised
    (its traceback, cause and context) is not its value."""
    found = list[tuple[str, Any]]()
    seen = set[str]()
    for klass in _class_mro(cls):
        if klass is object or _class_module(klass) != "builtins":
            continue
        # A snapshot, as in `_user_methods`: a read the loop makes can add an entry meanwhile.
        for name, raw in tuple(_class_namespace(klass).items()):
            if name in seen or name in _EXCEPTION_NONVALUE_ATTRIBUTES:
                continue
            if type(raw) is not _GETSET_DESCRIPTOR and type(raw) is not _MEMBER_DESCRIPTOR:
                continue
            seen.add(name)
            try:
                found.append((name, raw.__get__(value, cls)))
            except AttributeError:  # an unset field (`characters_written`)
                continue
    return found


# Exception attributes that describe where an exception was raised or duplicate state recorded
# elsewhere (`args`, `__dict__`), not its value (`_exception_fields`).
_EXCEPTION_NONVALUE_ATTRIBUTES = frozenset(
    (
        "args",
        "__dict__",
        "__traceback__",
        "__cause__",
        "__context__",
        "__suppress_context__",
        "__notes__",
    )
)


def _admit(form: _Form, binding: str, opaque: Callable[[tuple[str, ...], Any], str]) -> None:
    """Act on what `form` reports: the form of a value root (a value the node being expanded
    records by content, at the current path: a partial's arguments, a default, a field default, a
    loader's config field, an entry of a class with no source), named `binding`.

    Every object in a value root is accepted: a function gets an edge to its function node, keyed
    as a stage helper is (`_callable_ref` of its position in `binding`: `_binding_text`); a class,
    the class of an instance included, an edge to its class node, keyed as inside a value
    (`_class_key`); a pivot loader's class an edge to its loader-class node; a module is covered
    or imported by name. Those nodes then follow the module-level rule for what they read. A value
    whose state no form reads refuses the stage (`opaque` gives the message, downgradable); so
    does a callable pivot loader, as a non-scalar capture; and a user class instance above a
    by-name mark refuses it as main refused it. Each object is acted on once, at the first of its
    paths in sorted order, so many instances of one class add one edge, and the edges and
    messages follow no visit order."""
    first = dict[tuple[_ReportKind, object], _Report]()
    for report in form.reports:
        path, kind, obj = report
        key = (kind, obj if type(obj) is str else id(obj))
        found = first.get(key)
        if found is None or path < found[0]:
            first[key] = report
    for path, kind, obj in sorted(first.values(), key=lambda report: report[0]):
        with _walking(*path):
            match kind:
                case _ReportKind.FUNCTION:
                    binding_ref = _binding_text(binding, path)
                    stage_name = _current_stage_name.get() or "<unknown>"
                    _process_captured_value(
                        binding_ref, binding_ref, obj, obj, stage_name, chain=None
                    )
                case _ReportKind.CLASS:
                    _add_callable(obj, in_value=True)
                case _ReportKind.LOADER:
                    try:
                        key = _class_key(obj, in_value=True)
                    except _DeepInputRefusal:
                        # The form refused it (`DEEP`); its node is still walked, keyed apart.
                        key = f"{_definition_ref(obj)}@{_TOO_DEEP}"
                    _add_loader_class(obj, key)
                case _ReportKind.MODULE:
                    _mark_module_covered(obj, _entries())
                case _ReportKind.EXTERNAL:
                    _mark_by_name(obj, _entries())
                case _ReportKind.OPAQUE:
                    _record_refusal(opaque(path, obj), downgradable=True)
                case _ReportKind.MARK:
                    _record_refusal(_class_above_mark_message(obj), downgradable=False)
                case _ReportKind.CALLABLE:
                    stage_name = _current_stage_name.get() or "<unknown>"
                    _check_non_scalar_capture(_binding_text(binding, path), obj, stage_name)
                case _ReportKind.PROXY:
                    message = _proxy_message(_binding_text(binding, path), obj)
                    _record_refusal(message, downgradable=True)
                case _ReportKind.HOOKED:
                    _record_refusal(_hooked_class_message(obj), downgradable=True)
                case _ReportKind.DEEP:
                    _record_refusal(obj, downgradable=False)


def _binding_text(binding: str, path: tuple[str, ...]) -> str:
    """The name of the object `path` reaches inside value `binding`, as main named a value bound
    in a partial's arguments: `<binding>.args[0]`, `.kwargs[key]`, `[3]` an item, `{0}` a set
    member by rank, `["key"]` a dict value, `.func` a partial's function, `.NAME` an instance
    attribute, and `.<step>` any other step (`_read_step`)."""
    parts = [binding]
    for step in path:
        kind, _, arg = step.partition(":")
        match kind:
            case "pa":
                parts.append(f".args[{arg}]")
            case "pk":
                parts.append(f".kwargs[{arg}]")
            case "i" | "k":
                parts.append(f"[{arg}]")
            case "s":
                parts.append(f"{{{arg}}}")
            case "pf":
                parts.append(".func")
            case "at":
                parts.append(f".{arg}")
            case _:
                parts.append(f".{step}")
    return "".join(parts)


# `ModuleType`'s own C descriptor for a module's namespace, read so no module subclass's code runs.
_module_namespace = cast(
    "Callable[[types.ModuleType], dict[str, Any]]",
    _class_namespace(types.ModuleType)["__dict__"].__get__,
)
module_namespace = _module_namespace
# Namespace entries every class has whose text says nothing of what defines it; `_abc_impl` is
# the ABC machinery's cache of registered and checked subclasses.
_CLASS_NAMESPACE_NOISE = frozenset(("__dict__", "__weakref__", "__doc__", "_abc_impl"))


def _is_lazy_class_cache(cls: type[Any], name: str, value: object) -> bool:
    """Whether a namespace entry of `cls` is a cache CPython writes there on its own, which says
    nothing of what defines the class: the empty dict CPython 3.13 stores under `__annotations__`
    the first time `cls.__annotations__` is read on a class that has none, or the list of slot
    names `copyreg._slotnames` stores under `__slotnames__` the first time an instance is copied or
    pickled, where it equals the list `_canonical_slot_names` computes from the `__slots__` the
    class's MRO declares. A non-`str` name, a dict subclass, a non-empty dict and any other
    `__slotnames__` value stay entries: `copyreg._slotnames` returns a `__slotnames__` value
    without a check, so one set by hand changes which slots a copy or a pickle keeps. Only exact
    types are compared, so no `__eq__` of a subclass runs."""
    if type(name) is not str:
        return False
    if name == "__annotations__":
        return type(value) is dict and not value
    if name != "__slotnames__" or type(value) is not list:
        return False
    # A snapshot, so the items checked are the items compared.
    names = tuple(cast("list[object]", value))
    if any(type(item) is not str for item in names):
        return False
    canonical = _canonical_slot_names(cls)
    return canonical is not None and names == canonical


# The names whose entry in a metaclass changes what `copyreg._slotnames` reads of a class (its
# MRO, a namespace, a name, whether it has `__slots__`) or what its store `cls.__slotnames__ =
# names` keeps.
_SLOTNAMES_HOOKS = frozenset(
    (
        "__name__",
        "__mro__",
        "__dict__",
        "__slots__",
        "__slotnames__",
        "__getattribute__",
        "__getattr__",
        "__setattr__",
    )
)
# The exact types of a `__slots__` value whose iteration runs no user code; a `str` is one name.
_SLOTS_CONTAINERS = (tuple, list, set, frozenset, dict)


def _canonical_slot_names(cls: type[Any]) -> tuple[str, ...] | None:
    """The slot names `copyreg._slotnames` computes for `cls`: the names in the `__slots__` of each
    class on its MRO, in MRO order, without `__dict__` and `__weakref__`, a private name mangled
    with the declaring class's name stripped of leading underscores (unchanged where that leaves
    nothing); none where no class declares `__slots__`. The MRO, namespaces and names are read
    through `type`'s own descriptors, so no code of a class or a metaclass runs.

    None where copyreg could compute another list than these static reads give, as it reads
    through attribute lookups, keyed lookups and a store a class or a metaclass can answer: a
    metaclass of a class on the MRO (but `type` and `object`) holds a name of `_SLOTNAMES_HOOKS`; a
    class that declares `__slots__` has a name that is not an exact `str` (copyreg calls its
    `lstrip`); a `__slots__` is not an exact `str` or one of `_SLOTS_CONTAINERS` of exact `str`
    items; or a namespace read holds a key that is not an exact `str`, whose `__eq__` a keyed
    lookup would run. Each namespace is read from one snapshot and looked up by no key."""
    names = list[str]()
    for klass in _class_mro(cls):
        for meta in _class_mro(type(klass)):
            if meta is type or meta is object:
                continue
            entries = _exact_str_entries(meta)
            if entries is None or any(key in _SLOTNAMES_HOOKS for key, _ in entries):
                return None
        entries = _exact_str_entries(klass)
        if entries is None:
            return None
        declared = [slots for key, slots in entries if key == "__slots__"]
        if not declared:
            continue
        slots: object = declared[0]
        class_name = _class_name(klass)
        if type(class_name) is not str:
            return None
        if type(slots) is str:
            items: tuple[object, ...] = (slots,)
        elif any(type(slots) is container for container in _SLOTS_CONTAINERS):
            items = tuple(cast("Iterable[object]", slots))
        else:
            return None
        stripped = class_name.lstrip("_")
        for item in items:
            if type(item) is not str:
                return None
            if item in ("__dict__", "__weakref__"):
                continue
            if item.startswith("__") and not item.endswith("__") and stripped:
                names.append(f"_{stripped}{item}")
            else:
                names.append(item)
    return tuple(names)


def _exact_str_entries(klass: type[Any]) -> tuple[tuple[str, Any], ...] | None:
    """The entries of `klass`'s own namespace, from one snapshot, or None when a key is not an
    exact `str`."""
    entries = tuple(_class_namespace(klass).items())
    if any(type(key) is not str for key, _ in entries):
        return None
    return entries


def _class_key(cls: type[Any], *, in_value: bool = False) -> str:
    """The key a class node's entries take, and the label a form gives the class: its definition
    name (`_definition_ref`).

    Reached by a name (a global, a cell, a type hint, an annotation), a class keeps main's key:
    with no source of its own (`_has_no_source`) its hash too (`<name>@<hash>`), since one factory
    makes many classes under one name. Reached inside a value (`in_value`: an instance's class, a
    class in a container, a base), only a class with source that its module's name holds
    (`_resolves_by_name`) keeps its name; any other (a `<locals>` class, a `type()` or namedtuple
    class, a name rebound since) is `<name>@<identity8>`, the start of its identity
    (`_class_identity`), so two classes one factory made keep apart wherever a value holds them."""
    ref = _definition_ref(cls)
    no_source = _has_no_source(cls)
    if not in_value:
        return f"{ref}@{hash_function_ast(cls)}" if no_source else ref
    if not no_source and _resolves_by_name(cls):
        return ref
    return f"{ref}@{_class_identity(cls)[:8]}"


def _resolves_by_name(cls: type[Any]) -> bool:
    """Whether the module `cls` names as its own (`sys.modules`) holds `cls` at its qualified
    name, read through the module's and the classes' namespaces, so no code of either runs."""
    module_name = _class_module(cls)
    module = sys.modules.get(module_name) if type(module_name) is str else None
    if not issubclass(type(module), types.ModuleType):
        return False
    namespace: Mapping[str, Any] = _module_namespace(cast("types.ModuleType", module))
    found: Any = None
    for part in _class_qualname(cls).split("."):
        found = namespace.get(part)
        if found is None or not issubclass(type(found), type):
            return False
        namespace = _class_namespace(found)
    return found is cls


# Namespace entries a class's identity leaves out (`_class_identity`): the noise every class has,
# what the compiler writes for its statement, and the signature pydantic writes for a model.
_IDENTITY_NOISE = frozenset(
    (
        *_CLASS_NAMESPACE_NOISE,
        "__module__",
        "__qualname__",
        "__firstlineno__",
        "__static_attributes__",
        "__signature__",
    )
)


def _class_identity(cls: type[Any]) -> str:
    """What makes two class objects the same class, as a hex digest: its definition name, its
    code hash (`hash_function_ast`: its statement's AST, or for a class with no source what
    defines it), the keys of its bases, and the form of each entry of its own namespace (`_form`:
    a function by its identity, cells and defaults included; a value by its state; a value no row
    reads by its type), so it refuses only an entry too deep to write (`_class_entry_subject`).
    Two classes one factory made differ in it wherever what each was built with differs.

    A class whose identity is being computed (`_identity_active`), met again, is `^N`, N steps
    up, so classes that reach each other end. Within one `fingerprint_pass()` a class's identity
    is computed once at the top; one computed inside another's is kept (`free`) when no `^N` in
    it points to it or above, as its text is then the same wherever it is computed, so a chain of
    classes each holding the next costs one identity per class. Identities nest no deeper than
    `_IDENTITY_DEPTH` (`_identifying`), however long a chain of classes is."""
    active = _identity_active.get()
    key = id(cls)
    if not active:
        return _memoized(
            "class-identity", cls, lambda: _identifying(lambda: _computed_class_identity(cls))
        )
    scope = cast("_IdentityScope", _identity_scope.get())
    if key in active:
        index = active.index(key)
        scope.lows[-1] = min(scope.lows[-1], index)
        return f"^{len(active) - index}"
    known = scope.free.get(key)
    if known is None and (memo := _pass_memo.get()) is not None:
        free_key = ("free-class-identity", key)
        if (remembered := memo.get(free_key)) is not None and (
            remembered := _memo_hit(memo, free_key, remembered)
        ) is not None:
            return cast("str", remembered.entry)
    if known is not None:
        return known[1]
    contextual = scope.contextual.get((key, active))
    if contextual is not None:
        scope.lows[-1] = min(scope.lows[-1], contextual[2])
        return contextual[1]
    if len(active) - scope.base_depth >= _IDENTITY_DEPTH:
        raise _IdentityTooDeepError(cls)
    return _computed_class_identity(cls)


def _computed_class_identity(cls: type[Any]) -> str:
    active = _identity_active.get()
    depth = len(active)
    token = _enter_identity(cls)
    written = run_writes.disk_writes()
    with _Captured() as reads:
        try:
            namespace = _class_namespace(cls)
            pydantic = "__pydantic_fields__" in namespace
            bases = [
                _class_key(base, in_value=True) if is_user_code(base) else _definition_ref(base)
                for base in _class_bases(cls)
            ]
            # A snapshot, as in `_user_methods`, so each name keeps the value read with it: a
            # form below or another thread can add or delete an entry meanwhile.
            items = sorted(
                ((name, value) for name, value in tuple(namespace.items()) if type(name) is str),
                key=operator.itemgetter(0),
            )
            subject = _class_entry_subject(cls)
            entries = [
                [name, _form(value, subject=subject).text]
                for name, value in items
                if name not in _IDENTITY_NOISE
                and not _is_lazy_class_cache(cls, name, value)
                and not (
                    pydantic and name.startswith("__pydantic_") and name != "__pydantic_fields__"
                )
            ]
            parts = [_definition_ref(cls), hash_function_ast(cls), bases, entries]
        finally:
            low = _leave_identity(token)
    identity = xxhash.xxh64(json.dumps(parts).encode()).hexdigest()
    scope = cast("_IdentityScope", _identity_scope.get())
    scope.contextual[(id(cls), active)] = (cls, identity, low)
    if low > depth:
        scope.free[id(cls)] = (cls, identity)
        if (memo := _pass_memo.get()) is not None and not reads.conflicted:
            memo[("free-class-identity", id(cls))] = _MemoEntry(cls, identity, reads, written)
            memo.setdefault(
                ("class-identity", id(cls)),
                _MemoEntry(cls, loaded_source.cache_entry(cls, identity), reads, written),
            )
    return identity


# How many class identities may nest on the Python stack before the worklist computes a
# dependency first. Its logical ancestor path stays intact, including across a long cycle.
_IDENTITY_DEPTH = 24


class _IdentityTooDeepError(Exception):
    """`cls`'s identity is needed deeper than `_IDENTITY_DEPTH` and is not known yet: the
    outermost identity being computed (`_identifying`) computes it first, then starts again."""

    def __init__(self, cls: type[Any]) -> None:
        super().__init__()
        self.cls: type[Any] = cls
        self.active: tuple[int, ...] = _identity_active.get()


@dataclasses.dataclass(slots=True)
class _IdentityScope:
    """One identity computation's worklist facts: the lowest logical ancestor each active result
    refers to (`lows`), context-free identities (`free`), and results keyed by their full logical
    ancestor path (`contextual`). `base_depth` is the ancestor prefix suspended off the Python
    stack, so cyclic and acyclic dependencies share the same hard stack-depth bound."""

    lows: list[int] = dataclasses.field(default_factory=list[int])
    free: dict[int, tuple[type[Any], str]] = dataclasses.field(
        default_factory=dict[int, tuple[type[Any], str]]
    )
    contextual: dict[tuple[int, tuple[int, ...]], tuple[type[Any], str, int]] = dataclasses.field(
        default_factory=dict[tuple[int, tuple[int, ...]], tuple[type[Any], str, int]]
    )
    base_depth: int = 0


# The scope of the class identities being computed (`_identifying`); None outside one.
_identity_scope: contextvars.ContextVar[_IdentityScope | None] = contextvars.ContextVar(
    "_identity_scope", default=None
)


def _identifying(compute: Callable[[], str]) -> str:
    """Run `compute`, suspending deep identity dependencies on an explicit worklist.

    A suspended dependency keeps its logical ancestors: its cycle distances and lowest
    back-reference stay the same as in recursive evaluation. Retrying its caller then reuses
    the result only in that context, or everywhere when it is free. No cyclic dependency is
    exempted from the stack-depth bound.
    """
    scope = _IdentityScope()
    token = _identity_scope.set(scope)
    try:
        needed = list[_IdentityTooDeepError]()
        while True:
            try:
                if not needed:
                    scope.base_depth = 0
                    return compute()
                first = needed[-1]
                scope.base_depth = len(first.active)
                active_token = _identity_active.set(first.active)
                try:
                    _computed_class_identity(first.cls)
                finally:
                    _identity_active.reset(active_token)
                needed.pop()
            except _IdentityTooDeepError as too_deep:
                needed.append(too_deep)
    finally:
        _identity_scope.reset(token)


def _enter_identity(cls: type[Any]) -> contextvars.Token[tuple[int, ...]]:
    """Put `cls` on `_identity_active` while its identity or hash is computed."""
    cast("_IdentityScope", _identity_scope.get()).lows.append(_NO_CYCLE)
    return _identity_active.set((*_identity_active.get(), id(cls)))


def _leave_identity(token: contextvars.Token[tuple[int, ...]]) -> int:
    """Take the class `token` put on `_identity_active` off it, and return the smallest depth a
    `^N` inside its computation pointed to, which the computation around it also takes."""
    lows = cast("_IdentityScope", _identity_scope.get()).lows
    low = lows.pop()
    if lows:
        lows[-1] = min(lows[-1], low)
    _identity_active.reset(token)
    return low


def _process_module_dependency(
    chain: str, module: types.ModuleType, func: Callable[..., Any]
) -> None:
    """Fingerprint each attribute `func` reads on user module `module`, reached as `chain`.

    An attribute read as `settings.NAME` takes the path a global takes
    (`_process_captured_value`), with the binding `<module>.<NAME>`: a scalar is
    `const:settings.FACTOR`, a library function `ext:settings.AGG`, a partial or a logger gets
    the global rule, and a class or submodule has its own reads followed from the longer chain
    (`settings.Config.SCALE`). A cache hit re-reads each attribute (`a:NAME`). A library
    module's attributes are not read: they are library code, and `repr()` of objects like `np.c_`
    holds an address; the module is recorded by name (`_process_captured_value`), and only a
    submodule of it through which user code is reached is followed (`_process_user_submodules`).
    """
    _mark_module_covered(module.__name__, _entries())
    stage_name = _current_stage_name.get() or getattr(func, "__name__", "<unknown>")
    for attribute in _attributes_read(func, chain):
        step = f"a:{attribute}"
        _record_read(module, step)
        try:
            value = getattr(module, attribute)
        except AttributeError:
            continue
        binding_ref = f"{module.__name__}.{attribute}"
        holder_token = _value_holder.set(module)
        try:
            with _walking(step):
                _process_captured_value(
                    binding_ref,
                    binding_ref,
                    value,
                    func,
                    stage_name,
                    chain=f"{chain}.{attribute}",
                )
        finally:
            _value_holder.reset(holder_token)


def _process_user_submodules(
    chain: str, package: types.ModuleType, func: Callable[..., Any], stage_name: str
) -> None:
    """Walk each submodule `func` reads on library package `package`, reached as `chain`, through
    which user code is reached (`_user_submodules_read`), as the value of a global is walked
    (`_process_captured_value`), with the binding `<package>.<NAME>`, and record it, outside the
    lock (`_add_submodule_read`): a user module is walked as one read as a global is, and a
    library package on the way is recorded by name and followed in turn. The package's other
    attributes are library code and are not read. What this reaches and why:
    `docs/architecture/fingerprinting.md`, "Library modules" in What Gets Tracked. A cache hit
    re-reads which submodules the package holds (`us`), so one bound on it since (an `import
    company.other` added) is walked, and each submodule from the package's namespace (`sub:NAME`),
    so no `__getattr__` of the package runs."""
    _record_read(package, "us")
    entries = _entries()
    for attribute, submodule in _user_submodules_read(func, chain, package):
        step = f"sub:{attribute}"
        _record_read(package, step)
        binding_ref = f"{package.__name__}.{attribute}"
        _add_submodule_read(entries, binding_ref)
        holder_token = _value_holder.set(package)
        try:
            with _walking(step):
                _process_captured_value(
                    binding_ref,
                    binding_ref,
                    submodule,
                    func,
                    stage_name,
                    chain=f"{chain}.{attribute}",
                )
        finally:
            _value_holder.reset(holder_token)


def _user_submodules_read(
    func: Callable[..., Any], chain: str, package: types.ModuleType
) -> list[tuple[str, types.ModuleType]]:
    """Each submodule `func` reads on library package `package`, reached as `chain`, through which
    user code is reached (`_submodules_to_user_code`), with the attribute that holds it, in source
    order (`_attributes_read`): what the walk follows (`_process_user_submodules`) and the scan of
    a `@no_fingerprint` stage records (`submodule_entries`)."""
    submodules = _submodules_to_user_code(package)
    if not submodules:
        return []
    return [
        (attribute, submodules[attribute])
        for attribute in _attributes_read(func, chain)
        if attribute in submodules
    ]


def _submodules_to_user_code(package: types.ModuleType) -> dict[str, types.ModuleType]:
    """The submodules bound on library package `package` (`bound_submodule`) through which user
    code is reached, by the attribute that holds each: a user module loaded from a source file
    (`is_user_source_module`), or a package that holds such a submodule itself, a library's or the
    project's namespace package. A module with no file that holds none, as six's `six.moves`, is
    not one, though `is_user_code` takes a module with no file and no directory as code `exec`
    made. Read through the namespaces, so no `__getattr__` of a package runs and no import
    starts; a module with no `__path__` is no package and holds none. Found once per package
    within one `fingerprint_pass()`, so each library module a stage reads (`np`) is scanned
    once, and a function that reads one that holds none has no source read for it."""
    namespace = _module_namespace(package)
    if "__path__" not in namespace:
        return {}

    def find() -> dict[str, types.ModuleType]:
        found = dict[str, types.ModuleType]()
        for attribute in tuple(namespace):
            submodule = bound_submodule(package, attribute)
            if submodule is not None and (
                is_user_source_module(submodule) or _submodules_to_user_code(submodule)
            ):
                found[attribute] = submodule
        return found

    return _memoized("user-submodules", package, find)


def submodule_entries(func: Callable[..., Any]) -> dict[str, str]:
    """The `submodule:` entries of a `@no_fingerprint` stage's function `func`, which the walk does
    not read, found without walking or hashing any code: each submodule that `func`'s own code and
    its nested code (a lambda, a nested function) read through a library package a global or a
    closure cell of `func` holds, through which user code is reached, and each library package on
    the way, found as the walk finds them (`_user_submodules_read`, `_add_submodule_read`). `func`
    is read at the end of its `__wrapped__` chain (`unwrap`), the function whose file the stage's
    fingerprint hashes. Its globals are the names its own code holds that its module binds
    (`co_names`, which hold the attributes it reads too, through which `_attributes_read` finds no
    read) and those of its nested code (`_nested_globals`). Its cells are read as the walk reads
    them (`c:NAME`), so an empty one (a variable its factory binds on one branch only) is skipped,
    where `inspect.getclosurevars` raises. A helper `func` calls is not read: a submodule only a
    helper reads so does not reach the worker with the stage (a stated limit)."""
    target = unwrap(func)
    code = target.__code__
    namespace = cast("dict[str, Any]", target.__globals__)
    values = {
        name: value
        for name in code.co_names
        if (value := _dict_get(namespace, name, _UNREAD)) is not _UNREAD
    }
    for name, value in _nested_globals(code, namespace, values).items():
        if value is not _UNREAD:
            values[name] = value
    for name in code.co_freevars:
        value = _read_step(target, f"c:{name}")
        if value is not _UNREAD:
            values[name] = value
    entries = dict[str, str]()
    for name in sorted(values):
        value = values[name]
        if issubclass(type(value), types.ModuleType) and not is_user_code(value):
            _scan_user_submodules(name, value, target, entries)
    return entries


def is_source_free_scalar(value: object) -> bool:
    """Whether this exact scalar value and its raw attributes cannot carry user source."""
    return id(type(value)) in _SOURCE_FREE_SCALAR_TYPE_IDS


def _scan_user_submodules(
    chain: str, package: types.ModuleType, func: Callable[..., Any], entries: dict[str, str]
) -> None:
    """Record in `entries` each submodule `func` reads on library package `package`, reached as
    `chain`, through which user code is reached (`_user_submodules_read`, `_add_submodule_read`),
    and follow each library package among them in turn, as the walk follows them
    (`_process_user_submodules`), without walking any code."""
    for attribute, submodule in _user_submodules_read(func, chain, package):
        _add_submodule_read(entries, f"{package.__name__}.{attribute}")
        if not is_user_code(submodule):
            _scan_user_submodules(f"{chain}.{attribute}", submodule, func, entries)


def _ast_cache_name(func: Callable[..., Any]) -> str:
    """The name the persistent AST-hash cache keys `func` by beside its file and the file's
    digest: its qualified name (`_get_qualname_for_cache`) and its definition's first line, for a
    function and a class alike, so two definitions of one qualified name in one file keep their
    own hashes. Objects one definition makes share a hash, as their code is the same."""
    name = _get_qualname_for_cache(func)
    if isinstance(func, type):
        line = _class_namespace(func).get("__firstlineno__")
    else:
        code = getattr(func, "__code__", None)
        line = code.co_firstlineno if isinstance(code, types.CodeType) else None
    return name if line is None else f"{name}@{line}"


def _get_qualname_for_cache(func: Callable[..., Any]) -> str:
    """Get qualname, disambiguated for lambdas.

    Normal functions return their __qualname__ unchanged.
    Lambdas return qualname with line and column appended (e.g., "<lambda>:42:8")
    to avoid cache key collisions when multiple lambdas exist in the same file.
    """
    qualname = getattr(func, "__qualname__", None) or getattr(func, "__name__", "<unknown>")

    if "<lambda>" not in qualname:
        return qualname

    code = getattr(func, "__code__", None)
    if code is None:
        return qualname

    lineno = code.co_firstlineno
    col = 0
    if hasattr(code, "co_positions"):
        for _, _, c, _ in code.co_positions():
            # Skip col=0 which is the RESUME instruction, not the actual lambda
            if c is not None and c > 0:
                col = c
                break

    return f"{qualname}:{lineno}:{col}"


def _definition_ref(obj: Any) -> str:
    """Return an object's module-qualified definition name for a manifest key. A class's names
    are read through `type`'s own descriptors (`_class_module`, `_class_qualname`), so no
    metaclass `__getattribute__` runs."""
    if isinstance(obj, type):
        module = _class_module(obj)
        name = module if type(module) is str and module else "<unknown>"
        return f"{name}.{_class_qualname(obj)}"
    module = getattr(obj, "__module__", None) or "<unknown>"
    return f"{module}.{_get_qualname_for_cache(obj)}"


def _globals_name(func: Callable[..., Any]) -> str:
    """The name of the module whose globals `func` reads."""
    globals_dict = getattr(func, "__globals__", {})
    return _dict_get(globals_dict, "__name__") or getattr(func, "__module__", None) or "<unknown>"


def _callable_ref(func: Callable[..., Any], binding_ref: str) -> str:
    """Use callable's definition, or the binding path where one definition makes many.

    A functools.wraps wrapper gets a separate owner from the function it wraps: update_wrapper
    copies the wrapped function's module and qualname, so without the marker the child's hash
    overwrites the wrapper's bytecode hash in the manifest.
    """
    if inspect.isfunction(func) and hasattr(func, "__wrapped__"):
        return f"{binding_ref}.<wrapper>"
    qualname = getattr(func, "__qualname__", "") or ""
    if "<lambda>" in qualname:
        return binding_ref
    if "<locals>" in qualname and (
        getattr(func, "__closure__", None)
        or getattr(func, "__defaults__", None)
        or getattr(func, "__kwdefaults__", None)
    ):
        return binding_ref
    return _definition_ref(func)


def _should_skip_persistent_cache(func: Callable[..., Any]) -> bool:
    """Check if function should skip persistent cache.

    Skip for:
    - Closures: `<locals>` in qualname → qualname collision risk
    - Wrapped functions: has `__wrapped__` → source file mismatch risk
    - A class with no source of its own (`_has_no_source`): its hash reads values that may
      come from other files, and two such classes can share a module and a name
    """
    qualname = getattr(func, "__qualname__", "")
    if "<locals>" in qualname:
        return True
    if _has_no_source(func):
        return True
    return hasattr(func, "__wrapped__")


def _has_no_source(obj: Any) -> bool:
    """Whether `obj` is a class with no class statement of its own (`collections.namedtuple`,
    `dataclasses.make_dataclass`, a functional `enum.Enum`, `type(...)`,
    `pydantic.create_model`): the compiler sets `__firstlineno__` in a class statement's
    namespace (read through `type`'s own descriptor), and `inspect.getsource` finds a class by
    it."""
    return issubclass(type(obj), type) and "__firstlineno__" not in _class_namespace(obj)


def hash_function_ast(func: Callable[..., Any]) -> str:
    """Hash function AST (ignores whitespace, comments, docstrings).

    Uses persistent cache in StateDB when available, keyed by
    (file_path, source content digest, qualname and first line, py_version, schema_version)
    for automatic invalidation on file changes or Python upgrades.

    Python code shown to have no source file of its own (`exec`, `eval`) is hashed by its code
    object (`_hash_code_object`), the same in every session. When Pivot cannot certify the source
    of user code it reaches, the stage gets the native `unreadable-source:` mark
    (`mark_source_trust`) and reruns on every run. Only a non-class callable with neither
    readable source nor `__code__` falls back to `id(func)`, which differs between sessions.
    """
    observation: source_provenance.SourceObservation | None = None
    if (active_sources := _active_source_map.get()) is not None:
        observation = _note_source(func)
        info = _get_func_source_info(func, observation=observation)
        if info is not None:
            rel_path, digest = info
            _merge_source(active_sources, rel_path, digest)
    _t = metrics.start()
    try:
        # 0. The mark decision (`_mark_decision`): an object the walk records by name gets a
        # hash of that name, and its body is not read. A chain with a user class instance
        # above the mark is refused (a default factory, a loader method or a function identity
        # reaches the hash without the walk's value classification). While no mark exists
        # (`_marks_made`) the decision is None, so it is not asked.
        if _marks_made:
            decision = _mark_decision(func)
            if decision is _MarkDecision.REFUSED:
                _refuse_class_above_mark(func)
            if decision is _MarkDecision.BY_NAME or decision is _MarkDecision.REFUSED:
                return _by_name_hash(func)

        revision = loaded_source.source_revision()
        observation = _note_source(func) if observation is None else observation
        admission = observation.token
        check = observation.check

        # 1. Check in-memory WeakKeyDictionary cache first (fastest)
        # WeakKeyDictionary raises TypeError for non-weakly-referenceable functions (builtins).
        # A class whose metaclass defines `__hash__` or `__eq__` is not a key: the lookup would
        # run them. Nor is the hash of a class with no source computed inside a class identity
        # (`_identity_active`): it names a class being identified by its step up (`^N`), not by
        # its key, so it differs from the hash the class gets alone.
        if isinstance(func, type) and (
            not _hashes_by_identity(func) or (_identity_active.get() and _has_no_source(func))
        ):
            return _compute_function_hash(func)
        # Through a prediction's view a hash is computed and kept nowhere: neither cache below
        # may hold a value read through the view, which the run takes by function.
        if (scope := _stage_scope.get()) is not None and scope["foresee"] is not None:
            return _compute_function_hash(func)
        try:
            if (
                (cached := _hash_function_ast_cache.get(func)) is not None
                and loaded_source.entry_current(cached[0], func, admission)
                and (not cached[1] or _cached_reads_hold(cached[1]))
            ):
                metrics.count("fingerprint.hash_function_ast.memory_cache_hit")
                return cached[0].value
        except TypeError:
            # Not weakly referenceable (builtins), compute directly
            return _compute_function_hash(func)

        # 2. Check persistent cache if appropriate.
        source_info: tuple[str, str] | None = None
        qualname: str | None = None

        if not _should_skip_persistent_cache(func):
            source_info = _get_func_source_info(func, observation=observation)
            if source_info is not None:
                qualname = _ast_cache_name(func)
                db = _get_state_db()
                if db is not None:
                    rel_path, digest = source_info
                    try:
                        persistent_cached = db.get_ast_hash(
                            rel_path, digest, qualname, _PYTHON_VERSION, _CACHE_SCHEMA_VERSION
                        )
                        if persistent_cached is not None:
                            metrics.count("fingerprint.hash_function_ast.persistent_cache_hit")
                            _hash_function_ast_cache[func] = (
                                loaded_source.cache_entry(
                                    func, persistent_cached, admission, revision=revision
                                ),
                                {},
                            )
                            return persistent_cached
                    except Exception as error:
                        # LMDB errors shouldn't break fingerprinting
                        depth_bound.reached_if(error)

        # 3. Compute hash. It refuses only a source too deep for `ast.dump`
        # (`_DeepInputRefusal`), which escapes before either cache below stores anything; a class
        # with no source that holds a value no form reads is refused by its node's `ns:` edges
        # (`_process_sourceless_namespace`).
        with _Captured() as reads:
            result = _compute_function_hash(func)
        current = (
            not reads.conflicted
            and not _active_evidence_invalid()
            and loaded_source.source_revision() is revision
            and (check is None or loaded_source.checks_current({id(func): check}))
            and loaded_source.source_revision() is revision
        )

        if current:
            _hash_function_ast_cache[func] = (
                loaded_source.cache_entry(func, result, admission, revision=revision),
                reads,
            )

        # 5. Queue persistent write under this run's state directory (if source info
        # available and not skipping).
        if source_info is not None and qualname is not None and current:
            state_dir = _producing_state_dir()
            if state_dir is not None:
                rel_path, digest = source_info
                entry: AstHashEntry = (
                    rel_path,
                    digest,
                    qualname,
                    _PYTHON_VERSION,
                    _CACHE_SCHEMA_VERSION,
                    result,
                )
                with _pending_writes_lock:
                    _pending_ast_writes.setdefault(state_dir, list[AstHashEntry]()).append(entry)
                metrics.count("fingerprint.hash_function_ast.persistent_cache_miss")

        return result
    finally:
        metrics.end("fingerprint.hash_function_ast", _t)


_PORTABLE_CO_FILENAME = "<pivot>"


def _hash_code_object(code: types.CodeType) -> str:
    """Hash code while excluding absolute source paths."""
    markers = loaded_source.snapshot().markers
    return xxhash.xxh64(marshal.dumps(_replace_code_filenames(code, markers))).hexdigest()


def _replace_code_filenames(
    code: types.CodeType, markers: "Mapping[int, source_types.ClassMarker]"
) -> types.CodeType:
    """Replace the source filename in `code` and nested code constants, and each class marker
    constant with its original value, read from one captured marker root (`markers`)."""
    constants = tuple(
        _replace_code_filenames(value, markers)
        if isinstance(value, types.CodeType)
        else source_provenance.original_constant(markers, value)
        for value in code.co_consts
    )
    return code.replace(co_filename=_PORTABLE_CO_FILENAME, co_consts=constants)


def _resolve_static_callee(expr: ast.expr, globals_dict: dict[str, Any]) -> object | None:
    """Resolve a name or dotted attribute without executing user code."""
    if isinstance(expr, ast.Name):
        return _dict_get(globals_dict, expr.id)
    if not isinstance(expr, ast.Attribute):
        return None
    owner = _resolve_static_callee(expr.value, globals_dict)
    if not isinstance(owner, types.ModuleType):
        return None
    namespace = object.__getattribute__(owner, "__dict__")
    return _dict_get(namespace, expr.attr)


def _strip_stage_decorator(tree: ast.Module, globals_dict: dict[str, Any]) -> None:
    """Exclude Pivot's own stage decorator from a stage code hash.

    Drops each decorator on the stage's own FunctionDef that statically resolves to
    `pivot.compose.stage`: bare (`@stage`, `@compose.stage`) or called
    (`@stage(resources=...)`). Resources are scheduler admission, not stage code, so adding,
    removing or changing them keeps the hash. Other decorators stay hashed.
    """
    from pivot import compose

    outer = next(
        (node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))),
        None,
    )
    if outer is None:
        return
    outer.decorator_list = [
        decorator
        for decorator in outer.decorator_list
        if _resolve_static_callee(
            decorator.func if isinstance(decorator, ast.Call) else decorator, globals_dict
        )
        is not compose.stage
    ]


def _compute_function_hash(func: Callable[..., Any]) -> str:
    """Compute hash for a function (uncached implementation)."""
    _t = metrics.start()
    try:
        # Builtins (list, dict, set, etc.) have no source - use stable name-based hash.
        # This is deterministic across Python sessions unlike id(func).
        if isinstance(func, type) and func.__module__ == "builtins":
            return xxhash.xxh64(f"builtin:{func.__qualname__}".encode()).hexdigest()

        # For wrapped functions (via functools.wraps), inspect.getsource() follows
        # __wrapped__ and returns the ORIGINAL function's source, making decorator
        # logic invisible. Use bytecode to capture the actual wrapper.
        if hasattr(func, "__wrapped__") and hasattr(func, "__code__"):
            return _hash_code_object(func.__code__)  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType] - hasattr guards access

        # `inspect.getsource` follows `__wrapped__` with no stop, so the read takes the object
        # `_source_object` gives: the end of the chain, as on main, or the code of the user
        # decorator above a mark. Where the read would reach the mark, the hash is of the name.
        target = _source_object(func)
        if target is None:
            return _by_name_hash(func)
        _t_source = metrics.start()
        try:
            source = loaded_source.getsource(target, follow_wrapped=False)
        except (OSError, TypeError):
            metrics.end("fingerprint.inspect_getsource", _t_source)
            if isinstance(target, types.CodeType):
                return _hash_code_object(target)
            if hasattr(func, "__code__"):
                # Marshal captures constants as well as bytecode, so `x + 1` and `x + 999`
                # differ. Remove embedded source paths before hashing to keep it portable.
                return _hash_code_object(func.__code__)  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType] - hasattr guards access
            if isinstance(func, type):
                return _sourceless_class_hash(func)
            if is_user_code(func):
                message = (
                    "Cannot get source for '%s'. Using non-deterministic fallback — "
                    + "this stage will re-run every time. Use a named function defined "
                    + "in a source file for stable fingerprinting."
                )
                _logger.warning(message, getattr(func, "__qualname__", func))
            return xxhash.xxh64(str(id(func)).encode()).hexdigest()
        metrics.end("fingerprint.inspect_getsource", _t_source)

        step, _t_step = "fingerprint.ast_parse", metrics.start()
        dedented_source = textwrap.dedent(source)
        globals_dict = cast("dict[str, Any]", getattr(func, "__globals__", {}))
        try:
            with gc_guard.pause_gc():
                try:
                    tree = ast.parse(dedented_source)
                except SyntaxError:
                    metrics.end(step, _t_step)
                    # Fallback: hash dedented source (not raw source)
                    return xxhash.xxh64(dedented_source.encode()).hexdigest()
                metrics.end(step, _t_step)
                step, _t_step = "fingerprint.normalize_and_dump", metrics.start()
                _strip_stage_decorator(tree, globals_dict)
                tree = _normalize_ast(tree)
                ast_str = ast.dump(tree, annotate_fields=True, include_attributes=False)
        except RecursionError:
            metrics.end(step, _t_step)
            depth_bound.reached()
            raise _DeepInputRefusal(_deep_source_message(func)) from None
        metrics.end(step, _t_step)
        return xxhash.xxh64(ast_str.encode()).hexdigest()
    finally:
        metrics.end("fingerprint._compute_function_hash", _t)


# Namespace entries pydantic generates for a model from what `_pydantic_model_parts` records
# (its fields, config, validators, private attributes and class variables): the core schema,
# validator and serializer, whose reprs hold addresses and vary between processes, and the
# rest of its bookkeeping.
_PYDANTIC_GENERATED = frozenset(
    (
        "__abstractmethods__",
        "__annotations__",
        "__annotate__",
        "__class_vars__",
        "__private_attributes__",
        "__signature__",
        "model_config",
    )
)


def _sourceless_class_hash(cls: type) -> str:
    """The hash of a class with no source of its own (`collections.namedtuple`,
    `dataclasses.make_dataclass`, a functional `enum.Enum`, `type(...)`, `pydantic.create_model`):
    what defines it (`_sourceless_parts`). It is the same in every process, and it changes when
    what defines the class changes: its fields, its members, the code, cells and defaults of a
    function it holds, and the state of a value it holds, also one another module built.

    Nothing in the form is rewritten: a string keeps its content, a sentinel `object()` or a
    `__slots__` object is its state (`_form`). A value whose state no form reads is its type
    (`["opaque", <type>]`), so the hash does not refuse it: the class node's `ns:` edges refuse
    it, naming the class and the entry (`_process_sourceless_namespace`). An entry too deep to
    write refuses the hash and its `ns:` edge alike (`_sourceless_digest`). The class is computed
    with itself on `_identity_active`, so a value that names it (an Enum member) names it by its
    step up (`^N`) in any order the hashes are asked for."""
    if _identity_scope.get() is None:
        return _identifying(lambda: _sourceless_class_hash(cls))
    if id(cls) in _identity_active.get():
        return _sourceless_digest(cls, _sourceless_parts(cls))
    token = _enter_identity(cls)
    try:
        parts = _sourceless_parts(cls)
    finally:
        _leave_identity(token)
    return _sourceless_digest(cls, parts)


def _sourceless_digest(cls: type, parts: list[Any]) -> str:
    """The hash of `parts`, what defines `cls` (`_sourceless_parts`). Parts too deep to write
    refuse `cls` by name, as its forms do (`_FormBuilder.text`)."""
    try:
        with gc_guard.pause_gc():
            text = json.dumps(parts)
    except RecursionError:
        depth_bound.reached()
        message = f"{_class_entry_subject(cls)} is nested too deep to fingerprint"
        raise _DeepInputRefusal(message) from None
    return xxhash.xxh64(text.encode()).hexdigest()


def _class_entry_subject(cls: type) -> str:
    """The name of a value too deep to write in `cls`'s namespace (`_form`'s `subject`)."""
    return f"An entry of class '{_class_qualname(cls)}'"


def _sourceless_parts(cls: type) -> list[Any]:
    """What defines a class with no source: its module, name and bases, then, for a pydantic
    model, `_pydantic_model_parts`, and for any other class each entry of its own namespace
    (`_sourceless_form`). A form holds no memory address, and no text in it is rewritten."""
    builder = _FormBuilder(subject=_class_entry_subject(cls))
    builder.quiet += 1  # the hash is all this form is for: nothing in it is acted on
    parts: list[Any] = [
        "class",
        _class_module(cls),
        _class_qualname(cls),
        [_definition_ref(base) for base in _class_bases(cls)],
    ]
    namespace = _class_namespace(cls)
    if "__pydantic_fields__" in namespace and "__pydantic_decorators__" in namespace:
        parts.extend(_pydantic_model_parts(cls, builder))
    else:
        for name in sorted(namespace):
            value = namespace[name]
            if name not in _CLASS_NAMESPACE_NOISE and not _is_lazy_class_cache(cls, name, value):
                parts.append([name, _sourceless_form(value, builder)])
    return parts


def _process_sourceless_namespace(cls: type) -> None:
    """The edges of a class with no source for the values its namespace holds (`ns:NAME`), each a
    value root whose code is walked and whose unreadable state refuses the stage (`_admit`),
    naming the class and the entry. Its functions are its members (`_process_user_methods`) or
    code the class's hash records (`_sourceless_function_form`: what `namedtuple` and
    `make_dataclass` generate), and a pydantic model's generated entries are its schema's
    (`_process_model_schema`), so none of them is a value root. A cache hit reads the class's hash
    again where it reads the class."""
    key = _current_node().key
    namespace = _class_namespace(cls)
    pydantic = "__pydantic_fields__" in namespace
    for name in sorted(namespace):
        value = namespace[name]
        if (
            name in _IDENTITY_NOISE
            or _is_lazy_class_cache(cls, name, value)
            or (pydantic and (name in _PYDANTIC_GENERATED or name.startswith("__pydantic_")))
            or inspect.isfunction(value)
            or any(type(value) is wrapper for wrapper in _FUNCTION_WRAPPERS)
        ):
            continue
        with _walking(f"ns:{name}"):
            message = _sourceless_opaque_message(_definition_ref(cls), name)
            _admit(
                _form(value, recording=True, subject=_class_entry_subject(cls)),
                f"{key}.{name}",
                message,
            )


# The class members that hold a function for the class (`_class_member_parts`).
_FUNCTION_WRAPPERS = (staticmethod, classmethod, property, functools.cached_property)


def _pydantic_model_parts(cls: type, builder: _FormBuilder) -> list[Any]:
    """What defines a pydantic model with no source (`pydantic.create_model`), from what its
    author declared: each field's name and the public attributes of its `FieldInfo` (annotation,
    default, default factory, alias, constraints...), its config, the code and settings of each
    validator, serializer and computed field, its private attributes and class variables, and
    any other entry of its namespace. The core schema, validator and serializer pydantic builds
    from these are left out: their reprs hold addresses, and they differ between processes."""
    namespace = _class_namespace(cls)
    model = cast("Any", cls)
    fields = cast("dict[str, Any]", namespace["__pydantic_fields__"])
    field_forms = list[Any]()
    for name, info in fields.items():
        slot_names = cast("tuple[str, ...]", getattr(type(cast("object", info)), "__slots__", ()))
        slots = [slot for slot in slot_names if not slot.startswith("_")]
        field_forms.append(
            [name, [[slot, _sourceless_form(getattr(info, slot), builder)] for slot in slots]]
        )
    decorators = namespace["__pydantic_decorators__"]
    decorator_forms = list[Any]()
    decorator_names = set[str]()
    for group in dataclasses.fields(decorators):
        for name, decorator in cast("dict[str, Any]", getattr(decorators, group.name)).items():
            decorator_names.add(name)
            function = getattr(decorator.func, "__func__", decorator.func)
            decorator_forms.append(
                [
                    group.name,
                    name,
                    _sourceless_form(function, builder),
                    _decorator_info_form(decorator.info, builder),
                ]
            )
    private = cast("dict[str, Any]", namespace.get("__private_attributes__", {}))
    private_forms = [
        [
            name,
            _sourceless_form(attr.default, builder),
            _sourceless_form(attr.default_factory, builder),
        ]
        for name, attr in private.items()
    ]
    rest = [
        [name, _sourceless_form(value, builder)]
        for name in sorted(namespace)
        if name not in _CLASS_NAMESPACE_NOISE
        and name not in _PYDANTIC_GENERATED
        and not name.startswith("__pydantic_")
        and name not in decorator_names
        and name not in private
        and not _is_lazy_class_cache(cls, name, value := namespace[name])
    ]
    return [
        ["fields", field_forms],
        ["config", _sourceless_form(dict(model.model_config), builder)],
        ["decorators", decorator_forms],
        ["private", private_forms],
        ["class-vars", sorted(cast("set[str]", namespace.get("__class_vars__", set[str]())))],
        ["namespace", rest],
    ]


def _decorator_info_form(info: Any, builder: _FormBuilder) -> Any:
    """The settings of a pydantic validator, serializer or computed field (a dataclass such as
    `FieldValidatorDecoratorInfo`), field by field (`_sourceless_form`), so a property or
    function in it is recorded by its code."""
    if not dataclasses.is_dataclass(info) or isinstance(info, type):
        return _sourceless_form(info, builder)
    return [
        _definition_ref(type(cast("object", info))),
        [
            [field.name, _sourceless_form(getattr(info, field.name), builder)]
            for field in dataclasses.fields(info)
        ],
    ]


def _sourceless_form(value: Any, builder: _FormBuilder) -> Any:
    """A form of one namespace entry of a class with no source (`_sourceless_class_hash`): a
    function by its code (`_sourceless_function_form`), a class by its name, a dataclass's fields
    by their names, types and defaults, and any other value by its form in `builder`."""
    if isinstance(value, (staticmethod, classmethod)):
        wrapper = cast("staticmethod[..., Any] | classmethod[Any, ..., Any]", value)
        return [type(wrapper).__name__, _sourceless_form(cast("Any", wrapper).__func__, builder)]
    if isinstance(value, property):
        return ["property", *(_sourceless_form(part, builder) for part in (value.fget, value.fset))]
    if inspect.isfunction(value):
        return _sourceless_function_form(value, builder)
    if isinstance(value, type):
        return ["class", _definition_ref(value)]
    if isinstance(value, dataclasses.Field):
        field = cast("dataclasses.Field[Any]", value)
        return [
            "field",
            field.name,
            _sourceless_form(field.type, builder),
            _sourceless_form(field.default, builder),
            _sourceless_form(field.default_factory, builder),
        ]
    if value is dataclasses.MISSING:
        return ["missing"]
    if isinstance(value, dict) and any(
        isinstance(item, dataclasses.Field) for item in cast("dict[Any, Any]", value).values()
    ):
        mapping = cast("dict[str, Any]", value)
        return [
            "fields",
            [[name, _sourceless_form(item, builder)] for name, item in mapping.items()],
        ]
    return builder.build(value)


def _sourceless_function_form(function: types.FunctionType, builder: _FormBuilder) -> Any:
    """A function a class with no source holds: by its identity (code hash, cells and defaults)
    when its own code names user source, by its name when from a library file, and otherwise
    (code generated by `exec`, as `namedtuple` and `make_dataclass` make it) by its code object
    and defaults."""
    filename = function.__code__.co_filename
    if _written_in_user_source(function):
        return ["function", builder.identity(function)]
    if located(("file", filename)):
        return ["external", f"{function.__module__}.{function.__qualname__}"]
    return [
        "code",
        _code_form(function.__code__, builder),
        _sourceless_form(function.__defaults__, builder),
        _sourceless_form(function.__kwdefaults__, builder),
    ]


def _code_form(code: types.CodeType, builder: _FormBuilder) -> list[Any]:
    """The parts of a code object that decide what it does, without its file name or line
    numbers; constants by their form, so a frozenset constant is not in hash-seed order."""
    return [
        code.co_code.hex(),
        [
            _code_form(constant, builder)
            if isinstance(constant, types.CodeType)
            else builder.build(constant)
            for constant in code.co_consts
        ],
        list(code.co_names),
        list(code.co_varnames),
        list(code.co_freevars),
        [code.co_argcount, code.co_posonlyargcount, code.co_kwonlyargcount, code.co_flags],
    ]


def _normalize_ast(node: ast.AST) -> ast.AST:
    """Remove docstrings and normalize function names for stable hashing."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        node.name = "func"

    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and _has_docstring(
        node
    ):
        node.body = node.body[1:]
        # Ensure body is never empty after removing docstring
        if not node.body:
            node.body = [ast.Pass()]

    for child in ast.iter_child_nodes(node):
        _normalize_ast(child)

    return node


def _has_docstring(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> bool:
    """Check if node has a docstring as first statement."""
    return (
        bool(node.body)
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
        and isinstance(node.body[0].value.value, str)
    )


_BY_NAME_MARK = "__pivot_fingerprint_by_name__"
# The marked objects the mark cannot be stored on (see `mark_by_name`): a class-based decorator
# with `__slots__` and no `__dict__`, which may lack a `__weakref__` slot too, so no weak
# reference can hold it. The
# table is keyed by `id(obj)` because such a class may define `__eq__` without `__hash__`, which
# makes the object unusable as a key. The value is the object itself, a strong reference: the
# table keeps every marked object alive for the life of the process, so its address is never
# freed and no other object can get its id. `fingerprinted_by_name` also checks the stored value
# is `obj` itself, so a lookup by id alone never marks another object.
_marked_without_dict = dict[int, Any]()
# Whether `@pivot.fingerprint_by_name` has marked anything in this process. In a process that
# fingerprints, the decorator, run when discovery imports the pipeline's modules, is the only
# writer of a mark (`mark_by_name`), so until it runs no `__wrapped__` chain can hold one: every
# mark decision is None and the walk reads no chain. A project that marks nothing, the common
# one, pays one module-global read per classified value for the mark. Two states pivot never
# enters break that premise (an object unpickled by value with its `__dict__`, and
# `importlib.reload` of this module); in both the walk records the body: more, never less.
#
# `AGENTS.md` warns against module-level mutable state, and a flush of project-scoped state into
# the wrong project caused a real bug (#536). This flag is not that kind of state, so do not
# "fix" it into a `ContextVar` or a parameter: it records which objects the decorator marked in
# *this interpreter*, a property of the loaded code and never of a project, it is set once and
# never reset, it is never read as "which project am I in", and it gates only the probe's speed —
# the decision's result is the same whether it is True or False, because an unmarked value's
# chain holds no mark either way. Removing it puts a chain read and an MRO walk back on every
# classified value of every project, marked or not: the cost the benchmark gate caught.
_marks_made = False


def mark_by_name(obj: Any) -> None:
    """Mark `obj` itself for `@pivot.fingerprint_by_name` (see `fingerprinted_by_name`).

    The mark is written with `object.__setattr__`, the generic C store: no class `__setattr__`
    and no class-level `__dict__` property runs, and the mark lands in the real instance dict.
    An object with no instance dict (`__slots__` without `__dict__`), or whose type refuses the
    generic store, is held in `_marked_without_dict` instead.
    """
    global _marks_made
    _marks_made = True
    try:
        object.__setattr__(obj, _BY_NAME_MARK, obj)
    except (AttributeError, TypeError):
        _marked_without_dict[id(obj)] = obj


def fingerprinted_by_name(obj: Any) -> bool:
    """Whether `@pivot.fingerprint_by_name` marked `obj` itself.

    The fallback table is checked first by object identity, for a marked object whose type
    refused the generic store. Otherwise the mark is read with `object.__getattribute__`, the
    generic C lookup: no class `__getattr__`, no class-level `__dict__` property and no metaclass
    code runs. A class property with the mark's name can still run, so any error from that read
    means unmarked. `functools.update_wrapper` copies the instance dict into a wrapper, so the
    copy in a wrapper holds a different object and the wrapper is not marked.
    """
    if _marked_without_dict.get(id(obj)) is obj:
        return True
    try:
        mark = object.__getattribute__(obj, _BY_NAME_MARK)
    except Exception as error:
        depth_bound.reached_if(error)
        return False
    return mark is obj


class _WrapperChainError(ValueError):
    """A named, non-downgradable refusal from the shared wrapper follower."""


def wrapper_chain(
    obj: Any, stop: Callable[[Any], bool] | None = None, *, follow_partials: bool = False
) -> Iterator[Any]:
    """Yield a wrapper chain, refusing an identity loop or inspect.unwrap's depth limit.

    Attribute access preserves inspect.unwrap's slot/property behavior; classes and `stop`
    end the chain. Function admission also follows partial targets, since a metadata loop
    can pass through one. This is the only follower: value forms report wrapper nodes rather
    than recursively forming their metadata. The follower is pure, including its refusals.
    """
    memo = {id(obj): obj}
    limit = sys.getrecursionlimit()
    current = obj
    yield current
    while not isinstance(current, type):
        if hasattr(current, "__wrapped__"):
            if stop is not None and stop(current):
                return
            below = current.__wrapped__
        elif follow_partials and issubclass(_type_of(current), functools.partial):
            below = current.func
        else:
            return
        looped = id(below) in memo
        if looped or len(memo) >= limit:
            chain = list(memo.values())
            if looped:
                position = next(index for index, item in enumerate(chain) if item is below)
                chain = chain[position:]
            names = list[str]()
            for item in chain:
                if issubclass(_type_of(item), functools.partial):
                    attributes = _instance_dict(_type_of(item), item) or {}
                    label = attributes.get("__qualname__")
                    names.append(
                        f"functools.partial '{label}'"
                        if type(label) is str
                        else "functools.partial"
                    )
                elif isinstance(item, (types.FunctionType, _LRU_CACHE_TYPE)):
                    names.append(_definition_ref(item))
                else:
                    names.append(_definition_ref(_type_of(item)))
            problem = "loop" if looped else f"depth limit ({limit}) exceeded"
            remedy = "break the wrapper loop" if looped else "shorten the wrapper chain"
            raise _WrapperChainError(
                display.compose(
                    "__wrapped__ {problem} involving {names}.\n"
                    + "Fix: {remedy} or move this value into the stage's StageParams.",
                    problem=problem,
                    names=", ".join(dict.fromkeys(names)),
                    remedy=remedy,
                )
            )
        memo[id(below)] = below
        current = below
        yield current


def unwrap(obj: Any, stop: Callable[[Any], bool] | None = None) -> Any:
    """Return the end of `wrapper_chain`, propagating its named loop/depth refusal."""
    end = obj
    for current in wrapper_chain(obj, stop):
        end = current
    return end


def _mark_chain(obj: Any) -> Iterator[Any]:
    """`wrapper_chain(obj)` as the mark decision reads it, for a value main may not walk as code.

    `obj` is a wrapper only if it keeps a `__wrapped__` of its own (`_keeps_own_attribute`), so
    its `__getattr__` is not asked. Then the chain is read as `wrapper_chain` reads it, with the
    same reads, and a lookup that raises an exception other than AttributeError ends the chain.
    Main reads no `__wrapped__` of a value it does not unwrap, such as a callable user class
    instance, which it refuses as it is; so an object whose `__getattr__` answers every name, or
    raises KeyError for a missing one (a dict-backed config, an `AttrDict`), and a `__wrapped__`
    property that raises, give no chain, and the value is decided as main decides it. Where main
    does unwrap the value, `unwrap` reads the chain as `inspect.unwrap` does on main, errors
    included.
    """
    if not _keeps_own_attribute(obj, "__wrapped__"):
        yield obj
        return
    chain = wrapper_chain(obj)
    while True:
        try:
            current = next(chain)
        # StopIteration at the end, or the error of user code in a lookup
        except Exception as error:
            depth_bound.reached_if(error)
            return
        yield current


def _recorded_by_name(obj: Any) -> bool:
    """Whether the walk records `obj` by its module and qualified name for a mark.

    That is a marked object (a function, or an instance of a class-based decorator that
    `@fingerprint_by_name` marked), a method bound to one, and a library wrapper object without
    Python code of its own (functools.cache, lru_cache) whose `__wrapped__` chain reaches a
    marked object through such wrappers only. A Python function on the chain (a functools.wraps
    decorator) or an instance of a user class above the mark is user code: `_mark_decision`
    fingerprints the function by its own code and refuses the instance.
    """
    if not _marks_made:  # nothing in this process is marked (`_marks_made`)
        return False
    if fingerprinted_by_name(obj):
        return True
    if inspect.ismethod(obj):
        return _recorded_by_name(obj.__func__)
    if inspect.isfunction(obj) or isinstance(obj, (type, types.ModuleType)):
        return False
    if is_user_code(type(obj)):
        return False
    below = _mark_chain(obj)
    next(below)  # `obj` itself
    for current in below:
        if fingerprinted_by_name(current):
            return True
        if _is_user_class_instance(current):
            return False
        if inspect.isfunction(current) or isinstance(current, (type, types.ModuleType)):
            return False
    return False


class _MarkDecision(enum.Enum):
    """What the walk does with an object on a `__wrapped__` chain that holds a mark."""

    BY_NAME = "by_name"  # the marked object, or library wrappers over it: recorded by name
    OWN_CODE = "own_code"  # a user function above the mark: fingerprinted by its own code
    REFUSED = "refused"  # a user class instance above the mark: refused


# The decisions the canonical form compares once per value, read as globals.
_BY_NAME = _MarkDecision.BY_NAME
_REFUSED = _MarkDecision.REFUSED


def _mark_decision(obj: Any) -> _MarkDecision | None:
    """The one decision for an object whose `__wrapped__` chain holds a `@fingerprint_by_name`
    mark, or None when the chain holds no mark.

    Every path that reads a value (a global, closure cell, default, class member, module
    attribute, partial function or argument, loader field, default factory) asks it before it
    unwraps, so no path drops an object on such a chain without a decision. The decision and
    every unwrap read the chain through `wrapper_chain`, so they see the same objects of a chain
    whose objects keep their own `__wrapped__`. The decision reads it through `_mark_chain`, and
    only for a callable: main walks no other value as code, and reads no `__wrapped__` of a
    value it does not unwrap, so the decision does not ask the value's own `__getattr__`, and
    takes an error from a lookup as the end of the chain. Without a mark the answer is None and
    the walk is main's.

    Two short-circuits keep the decision off the hot path: without a mark in the process
    (`_marks_made`) it is None for every value, with no chain read; and within one
    `fingerprint_pass()` an object is decided once, so a value classified twice reads its chain
    once.
    """
    if not _marks_made or not callable(obj) or isinstance(obj, (type, types.ModuleType)):
        return None
    return _memoized("mark", obj, lambda: _chain_mark_decision(obj))


def _chain_mark_decision(obj: Any) -> _MarkDecision | None:
    """`_mark_decision` for a callable in a process that holds a mark: the chain reads."""
    target = obj.__func__ if inspect.ismethod(obj) else obj
    if _mark_on_chain(target) is None:
        return None
    if _recorded_by_name(obj):
        return _MarkDecision.BY_NAME
    if _class_above_mark(target) is not None:
        return _MarkDecision.REFUSED
    return _MarkDecision.OWN_CODE


def _class_above_mark(obj: Any) -> Any:
    """The first user class instance on `obj`'s `__wrapped__` chain (`_mark_chain`), `obj`
    included, that is above a marked object, or None."""
    found: Any = None
    for current in _mark_chain(obj):
        if fingerprinted_by_name(current):
            return found
        if found is None and _is_user_class_instance(current):
            found = current
    return None


def _refuse_class_above_mark(value: Any) -> None:
    """Refuse `value`, on whose chain a user class instance is above a mark, naming both
    (`_class_above_mark_message`), with the stage's other refusals (`_record_refusal`). Unsafe
    fingerprinting does not suppress this refusal: the fixes are local to the helper."""
    _record_refusal(_class_above_mark_message(value), downgradable=False)


def _class_above_mark_message(value: Any) -> str:
    """The refusal of `value`, on whose chain a user class instance is above a mark: the mark
    records only the object below the instance, and no fingerprint records a class instance's
    code and state, so an edit to the class would go unseen."""
    instance = _class_above_mark(value.__func__ if inspect.ismethod(value) else value)
    marked = _mark_on_chain(instance)  # below the instance: `_class_above_mark` stops at a mark
    decorator = _definition_ref(type(instance))
    helper = _library_name(marked) if marked is not None else _definition_ref(instance)
    stage = _current_stage_name.get()
    prefix = _prefix_of(stage) if stage else ""
    return display.compose(
        "{prefix}the class-based decorator '{decorator}' is above '{helper}', which is marked "
        + "@fingerprint_by_name.\n"
        + "The mark records '{helper}' by name only, and Pivot cannot fingerprint the code and "
        + "state of a class-based decorator, so an edit to '{decorator}' would leave the stage "
        + "cached with an old output.\n"
        + "Fix one of:\n"
        + "  - put @fingerprint_by_name above the class-based decorator, so Pivot records the "
        + "whole helper by name;\n"
        + "  - replace the class with a function decorator built with functools.wraps, which "
        + "Pivot fingerprints by its own code.",
        prefix=prefix,
        decorator=decorator,
        helper=helper,
    )


def _mark_on_chain(obj: Any) -> Any:
    """The first marked object on `obj`'s `__wrapped__` chain (`_mark_chain`), `obj` included,
    or None. Without a mark in the process (`_marks_made`) no chain holds one, and none is read.
    """
    if not _marks_made:
        return None
    return next((current for current in _mark_chain(obj) if fingerprinted_by_name(current)), None)


def _stop_at_mark(obj: Any) -> bool:
    """Where an unwrap that leads to code stops: a marked object, or user code above one.

    The mark covers only the marked object. The walk reads the own code of a user function
    above it, and `_mark_decision` refuses a user class instance above it, so no unwrap passes
    either. A library wrapper (a `contextlib.contextmanager` helper, `functools.cache`) is not a
    stop. Without a mark on the chain nothing stops, and the unwrap goes to the end, as on main.
    Each unwrap with this stop is `unwrap`, which reads the chain as `_mark_decision` does, and
    raises where a `__wrapped__` lookup raises, as `inspect.unwrap` does on main.
    """
    if _mark_on_chain(obj) is None:
        return False
    return (
        fingerprinted_by_name(obj)
        or (inspect.isfunction(obj) and _written_in_user_source(obj))
        or _is_user_class_instance(obj)
    )


def _source_object(func: Any) -> Any:
    """What a read of `func`'s source parses, or None where that read would reach a mark.

    `inspect.getsource` follows `__wrapped__` to the end of the chain with no stop. Without a
    mark on the chain this returns that end, so the read is the one main makes. With a mark,
    `_mark_decision` decides: an object recorded by name, or a chain with a user class instance
    above the mark (which the walk refuses), gives None. Otherwise the unwrap stops at
    `_stop_at_mark`: for a user function decorator above the mark this returns the decorator,
    whose own lines are read with `follow_wrapped=False`; for the mark itself it returns None.
    No source read reaches a marked body.
    Invalid chains have no source target; their function nodes own the named refusal.
    """
    decision = _mark_decision(func)
    if decision is _MarkDecision.BY_NAME or decision is _MarkDecision.REFUSED:
        return None
    try:
        target = unwrap(func, stop=_stop_at_mark)
    except _WrapperChainError:
        return None
    if fingerprinted_by_name(target):
        return None
    return target


def _by_name_hash(func: Any) -> str:
    """The code hash of a function the walk records by name: a hash of that name."""
    return xxhash.xxh64(f"by-name:{_library_name(func)}".encode()).hexdigest()


def is_user_code(obj: Any) -> bool:
    """Check if object is user code (not stdlib/site-packages/builtins, nor pivot's own
    packages: ``is_library_file`` for a module's file, and for a namespace package its
    directories' site-packages, dist-packages or pivot-package parts)."""
    _t = metrics.start()
    try:
        if obj is None:
            return False
        if issubclass(type(obj), type):
            # Decided from the module that defines the class (`_is_user_class`), read through
            # `type`'s own descriptor: the weak cache would hash the class and `__module__` would
            # be asked of its metaclass, either of which can run the metaclass's code.
            return not (_marks_made and fingerprinted_by_name(obj)) and _is_user_class(obj)

        # Through a prediction's view a verdict is made and kept nowhere (`_is_user_code_cache`).
        if (scope := _stage_scope.get()) is not None and scope["foresee"] is not None:
            return _is_user_code_impl(obj)

        # A TypeError (`obj` is not weakly referenceable) is passed over alone or as every
        # exception of a group, as `contextlib.suppress(TypeError)` passes over it, with no call
        # made on each lookup.
        try:
            if (cached := _is_user_code_cache.get(obj)) is not None and (
                not cached[1] or _cached_reads_hold(cached[1])
            ):
                return cached[0]
        except* TypeError:
            pass

        with _Captured() as reads:
            result = _is_user_code_impl(obj)

        if not reads.conflicted:
            try:  # noqa: SIM105 - as the lookup above, with no context manager's calls
                _is_user_code_cache[obj] = (result, reads)
            except* TypeError:
                pass

        return result
    finally:
        metrics.end("fingerprint.is_user_code", _t)


def is_user_source_module(module: object) -> bool:
    """Whether `module` is a module of user code loaded from a source file: a module whose own
    namespace, read through `ModuleType`'s descriptor, names its file (`__file__`), and which is
    user code (`is_user_code`). A module made without a file (CPython's `pyexpat.errors`, Cython's
    `_cython_3_3_0`) has no source to fingerprint: the worker's stage-import check ignores one
    (`worker._record_stage_import`), and the walk follows one bound on a library package only
    when it holds a submodule that has one (`_submodules_to_user_code`)."""
    return (
        issubclass(type(module), types.ModuleType)
        and isinstance(_module_namespace(cast("types.ModuleType", module)).get("__file__"), str)
        and is_user_code(module)
    )


def _hashes_by_identity(cls: type[Any]) -> bool:
    """Whether hashing class `cls` or comparing it for equality runs no Python code: its
    metaclass keeps `type`'s identity `__hash__` and `__eq__`, read along the metaclass's real
    MRO (`_class_mro`). Only such a class is a key of the weak AST hash cache
    (`hash_function_ast`)."""
    meta = type(cls)
    if meta is type:
        return True
    for klass in _class_mro(meta):
        namespace = _class_namespace(klass)
        if "__hash__" in namespace or "__eq__" in namespace:
            return klass is type or klass is object
    return True


def _is_user_code_impl(obj: Any) -> bool:
    """Internal implementation of is_user_code."""
    # A function the walk records by name (`_recorded_by_name`) is library code: the walk
    # records it by name and never descends into its body.
    if _recorded_by_name(obj):
        return False
    # A metadata label cannot hide a user source origin or the function's actual user globals.
    # Globals classify generated code conservatively but do not give it source of its own.
    if type(obj) is types.FunctionType:
        if _written_in_user_source(obj):
            return True
        actual = _function_module_from_globals(obj)
        if actual is not None and is_user_code(actual):
            return True

    module = _get_module(obj)
    if module is None:
        return False

    # Built-in modules (sys, builtins, _io, etc.) are not user code
    module_name = getattr(module, "__name__", "")
    if module_name in sys.builtin_module_names:
        return False

    # A namespace package (PEP 420) has a __path__ but no __file__. It is a library's when one of
    # its directories, resolved, lies in a site-packages directory
    # (`installed_distributions.in_site_packages`) or in one of pivot's own packages
    # (`_under_pivot_package_dirs`), as in pivot 0.10.4: a directory under the interpreter's prefix
    # alone, as pip's checkout of a `pip install -e git+...` package in `<venv>/src`, leaves a
    # namespace the user shares with it user code, which the walk walks. The `dist:` keys judge
    # each of its directories by `is_library_path` instead (`_library_part`), the rule
    # `is_library_file` gives the files in it, which adds the interpreter's prefix. A directory is
    # judged resolved, not by `is_library_file`'s rule for a linked file: uv's symlink link mode
    # links each installed file and keeps the directories real.
    if not hasattr(module, "__file__") or module.__file__ is None:
        if not hasattr(module, "__path__"):
            return True  # No __file__ and no __path__: user code (exec/notebook/interactive)
        resolved = (pathlib.Path(entry).resolve() for entry in module.__path__)
        return not any(
            installed_distributions.in_site_packages(path) or _under_pivot_package_dirs(path)
            for path in resolved
        )

    return not is_library_file(module.__file__)


def is_library_path(path: pathlib.Path) -> bool:
    """Whether resolved file or directory ``path`` belongs to a library, not to user code: it lies
    in a library location (``installed_distributions.in_library_location``: a site-packages or
    dist-packages directory, or under the interpreter's prefix, the stdlib or a virtualenv), or
    in one of pivot's own packages, which an editable install puts outside site-packages
    (``_under_pivot_package_dirs``)."""
    return installed_distributions.in_library_location(path) or _under_pivot_package_dirs(path)


def _under_pivot_package_dirs(resolved: pathlib.Path) -> bool:
    """Whether the resolved path ``resolved`` lies in one of pivot's own packages
    (``_PIVOT_PACKAGE_DIRS``)."""
    return any(resolved.is_relative_to(directory) for directory in _PIVOT_PACKAGE_DIRS)


def is_library_file(filename: str) -> bool:
    """Whether the file ``filename`` (a module's ``__file__``, a spec's origin, a code object's
    file) holds library code, not user code, decided in this order:

    1. Its resolved path is a library path (``is_library_path``): library code. A file of a
       copied venv is decided here.
    2. Else the file Pivot judges it by (``judged_file``: its path with its directory resolved
       and its last name kept, or the first file of its chain of symbolic links that is a
       library path) is a library path: library code, recorded by name, keyed and refused as the
       same file copied there would be, unless the RECORD of an editable distribution in that
       file's site directory lists it (``installed_distributions.listed_by_editable``, on the
       worker's ``sys.path``). Then the resolved path decides, as in pivot 0.10.4: user code.
    3. Else user code: the chain meets a file that is no library path and no link before one that
       is a library path, or reaches no library path within the links
       ``installed_distributions.link_chain`` follows.

    So a file that uv's ``UV_LINK_MODE=symlink`` links into its cache from a real directory of
    ``site-packages``, a library package linked into the project root, a ``sys.path`` entry that
    is a link to ``site-packages``, and a module file linked by hand into the project root to a
    file of ``site-packages`` are each judged in ``site-packages``, as where the files there are
    copies. A link there that no editable distribution's RECORD lists is library code, as a
    copied file there is: one that no RECORD lists, one of an editable install whose RECORD is
    lost or that Pivot cannot read, and one that only a distribution Pivot cannot classify, or
    one that is not editable, lists. flit's ``install --symlink`` links a checkout's module file
    into ``site-packages``, with a RECORD of an editable install that lists it: user code by
    rule 2, also through a project file linked to it; it links a package's directory too, whose
    files are judged in the checkout, where that directory resolves: user code by rule 3.

    A file whose classification reads nothing at or below the project root is decided once per
    process and recorded as no read, as no write of the run's lies there: a verdict kept on it
    (`_is_user_code_cache`) is taken again with no path built, also where building a path imports
    a module the worker's import hooks record. Any other file is read through the stage's stores,
    its classification recorded for fingerprint reuse (`located`)."""
    held = _outside_library_files.get((installed_distribution_io.project_root(), filename))
    if held is not None:
        return held
    foresee = scope_foresee()
    if _library_paths(filename, foresee=foresee)[2]:
        return _is_library_file(filename, foresee=foresee)
    return located(("library-file", filename))


# `is_library_file`'s answer for each absolute file name whose classification read nothing at or
# below the project root, by root: no view or run write changes it. A lock guards eviction.
_outside_library_files = dict[tuple[pathlib.Path | None, str], bool]()
_outside_library_files_lock = threading.Lock()


def _is_library_file(filename: str, *, foresee: lock.ForeseenStores | None) -> bool:
    """`is_library_file` of `filename` through `foresee`."""
    resolved, places, outside = _library_paths(filename, foresee=foresee)
    if is_library_path(pathlib.Path(resolved)):
        answer = True
    elif not is_library_path(pathlib.Path(places[0])):
        answer = False
    else:
        # The editable RECORDs that decide it lie in the site directory that holds `places[0]`:
        # outside the project wherever the resolution of `places[0]` read nothing there.
        answer = not installed_distributions.listed_by_editable(
            places[0], loaded_source.worker_path(), _pivot_dir_names(), foresee=foresee
        )
    if outside and os.path.isabs(filename):
        with _outside_library_files_lock:
            if len(_outside_library_files) >= 4096:
                _outside_library_files.pop(next(iter(_outside_library_files)))
            _outside_library_files[(installed_distribution_io.project_root(), filename)] = answer
    return answer


def judged_file(filename: str) -> str:
    """The file Pivot judges the file ``filename`` by (``is_library_file``): the first of its
    places (``_places``), which is the first file of its chain of symbolic links that is a
    library path, whatever the resolved path is, so a project file linked by hand to a file of
    ``site-packages`` is judged there both where that file is a copy and where it is a link into
    uv's cache. The file as the import found it (its directory resolved) when no file of the chain
    is a library path: the chain meets a file that is no library path and no link Pivot can read,
    or reaches no library path within the links ``installed_distributions.link_chain`` follows (a
    loop of links among them). For a file whose own path with its directory resolved is a library
    path already (every file of a venv, copied or linked into uv's cache), that is the file as
    the import found it."""
    return _places(filename)[0]


def _places(filename: str) -> tuple[str, ...]:
    """The places the file ``filename`` lies in, which ``reached_module_of`` gives
    ``installed_distributions`` (``ReachedModule.places``): the chain of symbolic links from the
    file as the import found it, its directory resolved, from its first file that is a library
    path (``judged_file``) to its
    end, every later file included, library path or not, so the check of a file that no RECORD
    lists sees the path entry of each of them: ``A/site-packages/m.py``, a link made by hand to
    ``B/site-packages/m.py`` or to ``P/libs/m.py`` (a ``--target`` directory), lies in both,
    whether that file is a copy or a link into uv's cache. The file as the import found it alone
    when no file of the chain is a library path."""
    return _library_paths(filename, foresee=scope_foresee())[1]


# The paths `_library_paths` found, and whether their resolution read nothing in the project:
# process-wide for such a file, else, on the disk, for the run's write generation it was read at.
# They are no record of reads: a hit's facts may be older than the attempt's own reads, so
# `is_library_file`'s answer alone is recorded (`located`). A lock guards eviction across threads.
_library_path_reads = dict[
    tuple[pathlib.Path | None, str, int | None], tuple[str, tuple[str, ...], bool]
]()
_library_path_reads_lock = threading.Lock()


def _library_paths(
    filename: str, *, foresee: lock.ForeseenStores | None
) -> tuple[str, tuple[str, ...], bool]:
    """The resolved path of `filename`, its places (`_places`), read through `foresee`, and
    whether that read nothing at or below the project root."""
    absolute = os.path.abspath(filename)
    root = installed_distribution_io.project_root()
    outside = (root, absolute, None)
    disk = None if foresee is not None else (root, absolute, run_writes.disk_writes())
    with _library_path_reads_lock:
        held = _library_path_reads.get(outside)
        if held is None and disk is not None:
            held = _library_path_reads.get(disk)
    if held is not None:
        return held
    kept = None if foresee is None else view_finder.kept_answers(foresee)
    if kept is not None and isinstance(paths := kept.get(("library paths", absolute)), tuple):
        return cast("tuple[str, tuple[str, ...], bool]", paths)
    read = list[str]()

    def seen(op: str, path: str, answer: object) -> None:
        del op, answer
        read.append(path)

    overlay = view_finder.overlay(foresee, seen)
    resolved = overlay.realpath(absolute)
    chain = [os.path.join(overlay.realpath(os.path.dirname(absolute)), os.path.basename(absolute))]
    while len(chain) <= installed_distribution_io.MAX_LINK_HOPS:
        target = overlay.fact("link", chain[-1])
        read.append(chain[-1])
        if not isinstance(target, str):
            break
        joined = os.path.join(os.path.dirname(chain[-1]), target)
        chain.append(
            os.path.join(overlay.realpath(os.path.dirname(joined)), os.path.basename(joined))
        )
    places = tuple(chain[:1])
    for index, hop in enumerate(chain):
        if is_library_path(pathlib.Path(hop)):
            places = tuple(chain[index:])
            break
    if root is None or not any(pathlib.Path(path).is_relative_to(root) for path in read):
        key, found = outside, (resolved, places, True)
    elif disk is not None:
        key, found = disk, (resolved, places, False)
    else:
        assert kept is not None, "a read in the project is read through a view or on the disk"
        found = kept[("library paths", absolute)] = (resolved, places, False)
        return found
    with _library_path_reads_lock:
        if len(_library_path_reads) >= 4096:
            _library_path_reads.pop(next(iter(_library_path_reads)))
        _library_path_reads[key] = found
    return found


def _pivot_dir_names() -> list[str]:
    """Pivot's own package directories (``_PIVOT_PACKAGE_DIRS``), as ``installed_distributions``
    takes them."""
    return [str(directory) for directory in _PIVOT_PACKAGE_DIRS]


def _get_module(obj: Any) -> types.ModuleType | None:
    """Get the real module for an object, handling both modules and module members."""
    if issubclass(type(obj), types.ModuleType):
        return obj

    if not hasattr(obj, "__module__"):
        return None

    module_name = obj.__module__
    if module_name == "builtins":
        return None

    module = sys.modules.get(module_name)
    return cast("types.ModuleType", module) if issubclass(type(module), types.ModuleType) else None
