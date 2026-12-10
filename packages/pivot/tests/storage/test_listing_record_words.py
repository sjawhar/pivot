"""What a listing check names as the record it checked a directory's listing against.

A refusal ends with who records the directory: ``its lock or .pvt records`` for a stage lock or a
``.pvt``, ``its run-cache row records`` for a run-cache row. The inventory test walks every place
in ``packages/pivot/src/pivot`` that hands a record to a listing check and holds each to the kind
of record the plan's "R4 inventory" says it holds; the other tests read a run-cache row's listing
as production reads it, forged, and check the words its refusal gives.
"""

from __future__ import annotations

import ast
import collections
import dataclasses
import enum
import operator
import pathlib
from typing import TYPE_CHECKING, Annotated, NamedTuple, cast

import xxhash
import yaml

from pivot import compose, config, executor, expansion, explain, loaders, status, types
from pivot.remote import sync
from pivot.storage import cache, listing

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

    import pytest

    from pivot.remote.protocol import RemoteStorage

# =============================================================================
# The inventory: every place that hands a record to a listing check
# =============================================================================

_SOURCE_ROOT = pathlib.Path(__file__).resolve().parents[2] / "src" / "pivot"

_LISTING_FUNCTIONS = (
    "read",
    "read_bytes",
    "read_found",
    "read_bytes_if_matching",
    "check",
    "check_hash",
    "parse",
    "_read_located",
    "_resolve",
    "_read_cached",
)

# Each function a record reaches a listing check through, by dotted path, with the name the
# table calls it by
_CALLEES = {
    **{f"pivot.storage.listing.{name}": f"listing.{name}" for name in _LISTING_FUNCTIONS},
    "pivot.storage.cache.cached_listing": "cache.cached_listing",
    "pivot.executor.worker.restore_outputs_to_hashes": "worker.restore_outputs_to_hashes",
    "pivot.executor.worker._commit_lock_and_build_deferred": (
        "worker._commit_lock_and_build_deferred"
    ),
    "pivot.explain._read_listing": "explain._read_listing",
    "pivot.remote.sync.read_remote_listings": "sync.read_remote_listings",
    "pivot.remote.sync._read_remote_listings_async": "sync._read_remote_listings_async",
    "pivot.storage.lock._hashed_directory": "lock._hashed_directory",
}
# The modules that define them, and the packages each is reached through
_MODULES = frozenset(path.rsplit(".", 1)[0] for path in _CALLEES)
_PACKAGES = frozenset(
    ".".join(module.split(".")[:end])
    for module in _MODULES
    for end in range(1, module.count(".") + 1)
)
_FUNCTION_NAMES = frozenset(path.rsplit(".", 1)[1] for path in _CALLEES)
# ``WorkspaceStore.cached_listing``, on whatever names the store
_STORE_METHOD = "cached_listing"
_STORE_CALLEE = ".cached_listing"
# The function whose lock write commits a restored row's records (``StageLock.write``): each
# ``.write`` in it is a reference
_LOCK_WRITER = ("executor/worker.py", "_commit_lock_and_build_deferred")
_LOCK_WRITE = "write"

_RECORDED_BY = "recorded_by"
_ROW_CONSTANT = "RUN_CACHE_ROW_RECORDS"
_ROW_WORDS = f"pivot.storage.listing.{_ROW_CONSTANT}"
_WORDS_CONSTANTS = frozenset(
    {
        _ROW_WORDS,
        "pivot.storage.listing.LOCK_OR_PVT_RECORDS",
        "pivot.storage.listing._LOCK_OR_PVT_RECORDS",
    }
)
# What looks a name up by its text: a reference this walk cannot see
_ATTR_BUILTINS = frozenset({"getattr", "hasattr", "setattr", "delattr"})
_IMPORT_BUILTIN = "__import__"
_IMPORT_PATHS = frozenset({"importlib.import_module", "importlib.__import__"})
_OPERATOR_PATHS = frozenset({"operator.attrgetter", "operator.methodcaller"})
_PARTIAL = "functools.partial"


class _Kind(enum.Enum):
    """What a site passes as ``recorded_by``, by the record it holds (plan, "R4 inventory")."""

    RUN_CACHE = "run-cache"
    FORWARDS = "forwards"
    FROM_DATA = "from-data"
    OWN_WORDS = "own-words"
    DEFAULT = "default"


_WANTED = {
    _Kind.RUN_CACHE: "recorded_by=listing.RUN_CACHE_ROW_RECORDS",
    _Kind.FORWARDS: "recorded_by=recorded_by, a parameter of its own",
    _Kind.FROM_DATA: "a recorded_by its data gives, neither words constant",
    _Kind.OWN_WORDS: "a recorded_by of its own, not RUN_CACHE_ROW_RECORDS",
    _Kind.DEFAULT: "no recorded_by",
}


class _Site(NamedTuple):
    """One reference, by where it is: the same in any version of the file that keeps it."""

    module: str
    """The file, under ``packages/pivot/src/pivot``."""
    function: str
    """The qualified name of the function it is in; ``<module>`` outside any."""
    callee: str
    order: int
    """1 for the function's first reference to ``callee`` in the file's order, 2 for the next."""


# The kinds by the words each site gives: a run-cache row's, its caller's, its data's, gc's own,
# and the default, a lock's or a .pvt's
_ROW = _Kind.RUN_CACHE
_FORWARDS = _Kind.FORWARDS
_FROM_DATA = _Kind.FROM_DATA
_OWN_WORDS = _Kind.OWN_WORDS
_LOCK = _Kind.DEFAULT

# The plan's "R4 inventory" (the design at its head, not the base code): each reference, the
# kind of record it holds and so what it passes as ``recorded_by``
_R4_INVENTORY: dict[_Site, _Kind] = {
    _Site("cli/checkout.py", "_get_stage_output_info", "listing.read", 1): _LOCK,
    # Each record's words, from expansion's ``MissingListing``
    _Site("cli/remote.py", "_read_listings", "sync.read_remote_listings", 1): _FROM_DATA,
    _Site("cli/verify.py", "_object_hashes", "listing.read", 1): _LOCK,
    _Site(
        "engine/engine.py",
        "Engine._try_skip_with_locks._check_or_restore_outputs",
        "worker.restore_outputs_to_hashes",
        1,
    ): _LOCK,
    _Site(
        "engine/engine.py",
        "Engine._try_skip_with_locks._check_or_restore_outputs",
        "worker.restore_outputs_to_hashes",
        2,
    ): _LOCK,
    _Site(
        "executor/worker.py", "_commit_lock_and_build_deferred", "production_lock.write", 1
    ): _FORWARDS,
    # The run's own commit: the outputs it hashed this run
    _Site("executor/worker.py", "_execute_stage", "worker._commit_lock_and_build_deferred", 1): (
        _LOCK
    ),
    _Site("executor/worker.py", "_execute_stage", "worker.restore_outputs_to_hashes", 1): _LOCK,
    _Site("executor/worker.py", "_execute_stage", "worker.restore_outputs_to_hashes", 2): _LOCK,
    # The commit of a restore from the run cache: the row's records
    _Site(
        "executor/worker.py",
        "_execute_stage.commit_restore",
        "worker._commit_lock_and_build_deferred",
        1,
    ): _ROW,
    # The restore of a run-cache row's outputs
    _Site(
        "executor/worker.py",
        "_try_skip_via_run_cache_with_store",
        "worker.restore_outputs_to_hashes",
        1,
    ): _ROW,
    _Site("executor/worker.py", "older_pivot_input_hash", "listing.read", 1): _LOCK,
    _Site("executor/worker.py", "restore_outputs_to_hashes", ".cached_listing", 1): _FORWARDS,
    _Site("executor/worker.py", "restore_outputs_to_hashes", "listing.read", 1): _LOCK,
    # A producer the run-cache walk resolved from a row
    _Site("expansion.py", "_source_keys", "listing.read", 1): _ROW,
    _Site("expansion.py", "read_keys", "listing.read", 1): _LOCK,
    _Site("explain.py", "_read_listing", "listing.read", 1): _FORWARDS,
    _Site("explain.py", "get_stage_explanation", "worker.restore_outputs_to_hashes", 1): _LOCK,
    # A row's words when the walk resolved the producer, a lock's otherwise
    _Site("explain.py", "listed_file_hashes", "explain._read_listing", 1): _FROM_DATA,
    _Site("import_artifact.py", "_read_remote_listing", "listing.check", 1): _LOCK,
    _Site("import_artifact.py", "_read_remote_listing", "listing.parse", 1): _LOCK,
    _Site("remote/blobs.py", "output_blobs.read_members", "listing.parse", 1): _LOCK,
    _Site("remote/blobs.py", "output_blobs.read_members", "listing.read", 1): _LOCK,
    _Site("remote/blobs.py", "output_blobs.read_members", "listing.read_bytes_if_matching", 1): (
        _LOCK
    ),
    # A run-cache row on the remote
    _Site("remote/run_cache.py", "_members", "listing.read", 1): _ROW,
    _Site("remote/sync.py", "_head_output_blobs.<lambda>", "listing.read", 1): _LOCK,
    _Site("remote/sync.py", "_listed_files", "listing.read", 1): _LOCK,
    _Site("remote/sync.py", "_pull_dry_run_async", "sync._read_remote_listings_async", 1): _LOCK,
    # Each record's words, looked up by its hash in the caller's mapping
    _Site("remote/sync.py", "_read_remote_listings_async", "listing.read", 1): _FROM_DATA,
    _Site("remote/sync.py", "read_remote_listings", "sync._read_remote_listings_async", 1): (
        _FORWARDS
    ),
    _Site("show/selection.py", "_head_listing", "listing.read_found", 1): _LOCK,
    _Site("storage/cache.py", "cached_listing", "listing.read", 1): _FORWARDS,
    _Site("storage/cache.py", "cached_listing", "listing.read", 2): _FORWARDS,
    _Site("storage/cache.py", "restore_from_cache", "cache.cached_listing", 1): _LOCK,
    _Site("storage/gc.py", "_Listings.members", "listing.check_hash", 1): _OWN_WORDS,
    _Site("storage/gc.py", "_Listings.members", "listing.parse", 1): _OWN_WORDS,
    _Site("storage/gc.py", "_Listings.members_by_key", "listing.check_hash", 1): _OWN_WORDS,
    _Site("storage/gc.py", "_pvt_keys", "listing.read", 1): _LOCK,
    _Site("storage/listing.py", "_read_cached", "listing.check", 1): _FORWARDS,
    _Site("storage/listing.py", "_read_located", "listing._resolve", 1): _FORWARDS,
    _Site("storage/listing.py", "_resolve", "listing._read_cached", 1): _FORWARDS,
    _Site("storage/listing.py", "_resolve", "listing._read_cached", 2): _FORWARDS,
    _Site("storage/listing.py", "_resolve", "listing.check", 1): _FORWARDS,
    _Site("storage/listing.py", "check", "listing.check_hash", 1): _FORWARDS,
    _Site("storage/listing.py", "read", "listing._read_located", 1): _FORWARDS,
    _Site("storage/listing.py", "read", "listing.parse", 1): _FORWARDS,
    _Site("storage/listing.py", "read_bytes", "listing._read_located", 1): _FORWARDS,
    _Site("storage/listing.py", "read_bytes_if_matching", "listing._resolve", 1): _FORWARDS,
    _Site("storage/listing.py", "read_found", "listing._resolve", 1): _FORWARDS,
    _Site("storage/listing.py", "read_found", "listing.parse", 1): _FORWARDS,
    _Site("storage/lock.py", "RecordedDirectory.read_listing", "listing.read", 1): _LOCK,
    # The output records of the lock it writes; then the dependency records, hashed this run
    _Site("storage/lock.py", "StageLock.write", "lock._hashed_directory", 1): _FORWARDS,
    _Site("storage/lock.py", "StageLock.write", "lock._hashed_directory", 2): _LOCK,
    _Site("storage/lock.py", "_hashed_directory", "listing.parse", 1): _FORWARDS,
    _Site("storage/lock.py", "_hashed_directory", "listing.parse", 2): _FORWARDS,
    _Site("storage/lock.py", "_hashed_directory", "listing.read_bytes", 1): _FORWARDS,
    _Site("storage/lock.py", "_hashed_directory", "listing.read_bytes_if_matching", 1): (_FORWARDS),
    _Site("storage/ownership.py", "_cached_listing", "cache.cached_listing", 1): _LOCK,
    _Site("storage/ownership.py", "lock_listing_readers", "listing.read", 1): _LOCK,
    _Site("storage/restore.py", "_listing_from_revision", "listing.read_found", 1): _LOCK,
    _Site("storage/restore.py", "restore_file", "cache.cached_listing", 1): _LOCK,
    _Site("storage/store.py", "WorkspaceStore.cache_contains", ".cached_listing", 1): _LOCK,
    _Site("storage/store.py", "WorkspaceStore.cached_listing", "cache.cached_listing", 1): (
        _FORWARDS
    ),
    _Site("storage/store.py", "WorkspaceStore.restore_from_cache", ".cached_listing", 1): _LOCK,
    _Site("storage/track.py", "tracked_members", "listing.read", 1): _LOCK,
}


class _ScopeKind(enum.Enum):
    MODULE = enum.auto()
    FUNCTION = enum.auto()
    CLASS = enum.auto()
    COMPREHENSION = enum.auto()


class _How(enum.Enum):
    """How a scope binds a name."""

    IMPORT = enum.auto()
    DEF = enum.auto()
    PARAMETER = enum.auto()
    OTHER = enum.auto()


class _Binding(NamedTuple):
    meaning: str | None
    """The dotted path the name stands for: an import's, or the module's own name for a
    definition or assignment at module level; None for a value local to a function or class."""
    how: _How


@dataclasses.dataclass(eq=False)
class _Scope:
    kind: _ScopeKind
    qualname: str
    parent: _Scope | None
    bindings: dict[str, set[_Binding]] = dataclasses.field(default_factory=dict)
    globals: set[str] = dataclasses.field(default_factory=set)
    nonlocals: set[str] = dataclasses.field(default_factory=set)


def _function_scope(scope: _Scope) -> _Scope:
    """The function, class or module scope ``scope`` is in, past any comprehension."""
    while scope.kind is _ScopeKind.COMPREHENSION:
        assert scope.parent is not None, "a comprehension is inside a module"
        scope = scope.parent
    return scope


def _module_scope(scope: _Scope) -> _Scope:
    while scope.parent is not None:
        scope = scope.parent
    return scope


class _Binder:
    """Records the scope each node of one module is evaluated in, and what each scope binds."""

    module: str
    rel: str
    package: str
    root: _Scope
    scope_of: dict[ast.AST, _Scope]
    refused: list[str]

    def __init__(self, module: str, rel: str) -> None:
        self.module = module
        self.rel = rel
        self.package = module if rel.endswith("__init__.py") else module.rsplit(".", 1)[0]
        self.root = _Scope(_ScopeKind.MODULE, "<module>", None)
        self.scope_of = dict[ast.AST, _Scope]()
        self.refused = list[str]()

    def bind(self, scope: _Scope, name: str, how: _How, imported: str | None = None) -> None:
        target = scope
        if name in scope.globals:
            target = _module_scope(scope)
        elif name in scope.nonlocals and scope.parent is not None:
            target = _function_scope(scope.parent)
        if how is _How.IMPORT:
            meaning = imported
        elif target.kind is _ScopeKind.MODULE:
            meaning = f"{self.module}.{name}"
        else:
            meaning = None
        target.bindings.setdefault(name, set[_Binding]()).add(_Binding(meaning, how))

    def child(self, scope: _Scope, kind: _ScopeKind, name: str) -> _Scope:
        if scope.kind is _ScopeKind.MODULE:
            qualname = name
        elif kind is _ScopeKind.COMPREHENSION:
            qualname = scope.qualname
        else:
            qualname = f"{scope.qualname}.{name}"
        return _Scope(kind, qualname, scope)

    def visit_all(self, nodes: Iterable[ast.AST | None], scope: _Scope) -> None:
        for node in nodes:
            if node is not None:
                self.visit(node, scope)

    def bind_parameters(self, arguments: ast.arguments, outer: _Scope, inner: _Scope) -> None:
        self.visit_all([*arguments.defaults, *arguments.kw_defaults], outer)
        every = [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs]
        every.extend(arg for arg in (arguments.vararg, arguments.kwarg) if arg is not None)
        for arg in every:
            self.visit_all([arg.annotation], outer)
            self.bind(inner, arg.arg, _How.PARAMETER)

    def visit(self, node: ast.AST, scope: _Scope) -> None:
        self.scope_of[node] = scope
        match node:
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                self.bind(scope, node.name, _How.DEF)
                self.visit_all([*node.decorator_list, *node.type_params, node.returns], scope)
                inner = self.child(scope, _ScopeKind.FUNCTION, node.name)
                self.bind_parameters(node.args, scope, inner)
                self.visit_all(node.body, inner)
                return
            case ast.Lambda():
                inner = self.child(scope, _ScopeKind.FUNCTION, "<lambda>")
                self.bind_parameters(node.args, scope, inner)
                self.visit(node.body, inner)
                return
            case ast.ClassDef():
                self.bind(scope, node.name, _How.DEF)
                self.visit_all(
                    [*node.decorator_list, *node.type_params, *node.bases, *node.keywords], scope
                )
                self.visit_all(node.body, self.child(scope, _ScopeKind.CLASS, node.name))
                return
            case ast.ListComp() | ast.SetComp() | ast.GeneratorExp() | ast.DictComp():
                first, *rest = node.generators
                self.visit(first.iter, scope)
                inner = self.child(scope, _ScopeKind.COMPREHENSION, "")
                self.visit(first.target, inner)
                self.visit_all(first.ifs, inner)
                for generator in rest:
                    self.visit_all([generator.target, generator.iter, *generator.ifs], inner)
                parts = [node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]
                self.visit_all(parts, inner)
                return
            case ast.NamedExpr(target=ast.Name() as target):
                self.scope_of[target] = scope
                self.bind(_function_scope(scope), target.id, _How.OTHER)
                self.visit(node.value, scope)
                return
            case ast.Import():
                for alias in node.names:
                    if alias.asname is not None:
                        self.bind(scope, alias.asname, _How.IMPORT, alias.name)
                    else:
                        top = alias.name.split(".")[0]
                        self.bind(scope, top, _How.IMPORT, top)
            case ast.ImportFrom():
                self.bind_from_import(node, scope)
            case ast.Global():
                scope.globals.update(node.names)
            case ast.Nonlocal():
                scope.nonlocals.update(node.names)
            case ast.Name(ctx=ast.Store() | ast.Del()):
                self.bind(scope, node.id, _How.OTHER)
            case ast.ExceptHandler(name=str() as name):
                self.bind(scope, name, _How.OTHER)
            case ast.MatchAs(name=str() as name) | ast.MatchStar(name=str() as name):
                self.bind(scope, name, _How.OTHER)
            case ast.MatchMapping(rest=str() as name):
                self.bind(scope, name, _How.OTHER)
            case _:
                pass
        self.visit_all(ast.iter_child_nodes(node), scope)

    def bind_from_import(self, node: ast.ImportFrom, scope: _Scope) -> None:
        base = node.module or ""
        if node.level:
            parts = self.package.split(".")
            base = ".".join([*parts[: len(parts) - node.level + 1], *filter(None, [node.module])])
        for alias in node.names:
            path = f"{base}.{alias.name}"
            if alias.name == "*" and base in _MODULES | _PACKAGES:
                self.refused.append(
                    f"{self.rel}:{node.lineno}: imports every name of {base}, so a reference to "
                    + "a listing function cannot be told from another name"
                )
            elif path in _CALLEES:
                self.refused.append(
                    f"{self.rel}:{node.lineno}: imports {_CALLEES[path]} by name "
                    + f"(from {base} import {alias.name}); import the module and call it there"
                )
            self.bind(scope, alias.asname or alias.name, _How.IMPORT, path)


def _bound_in(scope: _Scope, name: str) -> _Scope | None:
    """The scope whose binding of ``name`` a load in ``scope`` reads; None for a builtin."""
    current: _Scope | None = scope
    first = True
    while current is not None:
        if name in current.globals:
            current = _module_scope(current)
        # A class body's names are not seen from the functions and comprehensions inside it
        if (first or current.kind is not _ScopeKind.CLASS) and name in current.bindings:
            return current
        first = False
        current = current.parent
    return None


def _meanings(scope: _Scope, name: str) -> frozenset[str | None]:
    found = _bound_in(scope, name)
    if found is None:
        return frozenset()
    return frozenset(binding.meaning for binding in found.bindings[name])


def _paths(node: ast.expr, scope_of: Mapping[ast.AST, _Scope]) -> frozenset[str | None]:
    """The dotted paths a name or attribute chain stands for: one per meaning of its first name;
    empty when it starts at anything but a name, or at a builtin."""
    attrs = list[str]()
    while isinstance(node, ast.Attribute):
        attrs.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return frozenset()
    return frozenset(
        None if meaning is None else ".".join([meaning, *reversed(attrs)])
        for meaning in _meanings(scope_of[node], node.id)
    )


def _relevant(path: str | None) -> bool:
    return path is not None and (path in _CALLEES or path in _MODULES or path in _PACKAGES)


class _Found(NamedTuple):
    """A reference as the walk finds it, before its order among its function's is known."""

    module: str
    function: str
    callee: str
    line: int
    column: int
    kinds: frozenset[_Kind]
    passes: str


class _Reference(NamedTuple):
    site: _Site
    line: int
    kinds: frozenset[_Kind]
    """Each kind the call matches."""
    passes: str
    """What the call passes as ``recorded_by``, as the source spells it."""


def _names_row_words(node: ast.AST) -> bool:
    match node:
        case ast.Name(id=name) | ast.Attribute(attr=name):
            return name == _ROW_CONSTANT
        case ast.Constant(value=str() as text):
            return "run-cache row" in text
        case _:
            return False


def _forwards_own_parameter(value: ast.expr, scope_of: Mapping[ast.AST, _Scope]) -> bool:
    """Whether ``value`` is the enclosing function's own ``recorded_by`` parameter, which the
    function never rebinds."""
    if not isinstance(value, ast.Name) or value.id != _RECORDED_BY:
        return False
    scope = scope_of[value]
    owner = _bound_in(scope, _RECORDED_BY)
    if owner is None or owner is not _function_scope(scope):
        return False
    return owner.kind is _ScopeKind.FUNCTION and all(
        binding.how is _How.PARAMETER for binding in owner.bindings[_RECORDED_BY]
    )


def _kinds(
    call: ast.Call, scope_of: Mapping[ast.AST, _Scope]
) -> tuple[frozenset[_Kind], str] | None:
    """The kinds ``call`` matches and what it passes; None when a ``**`` argument may carry
    ``recorded_by``, which cannot be read."""
    if any(keyword.arg is None for keyword in call.keywords):
        return None
    values = [keyword.value for keyword in call.keywords if keyword.arg == _RECORDED_BY]
    if not values:
        return frozenset({_Kind.DEFAULT}), _WANTED[_Kind.DEFAULT]
    (value,) = values
    paths = _paths(value, scope_of)
    forwarded = _forwards_own_parameter(value, scope_of)
    kinds = set[_Kind]()
    if paths == frozenset({_ROW_WORDS}):
        kinds.add(_Kind.RUN_CACHE)
    if forwarded:
        kinds.add(_Kind.FORWARDS)
    if not (isinstance(value, ast.Constant) or paths & _WORDS_CONSTANTS or forwarded):
        kinds.add(_Kind.FROM_DATA)
    if not any(_names_row_words(node) for node in ast.walk(value)):
        kinds.add(_Kind.OWN_WORDS)
    return frozenset(kinds), f"recorded_by={ast.unparse(value)}"


def _dotted(rel: str) -> str:
    parts = ["pivot", *pathlib.PurePosixPath(rel).with_suffix("").parts]
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _callees(
    node: ast.Name | ast.Attribute,
    paths: frozenset[str | None],
    rel: str,
    function: str,
) -> set[str]:
    found = {_CALLEES[path] for path in paths if path is not None and path in _CALLEES}
    if isinstance(node, ast.Attribute):
        if node.attr == _STORE_METHOD and not found:
            found.add(_STORE_CALLEE)
        if (rel, function) == _LOCK_WRITER and node.attr == _LOCK_WRITE:
            found.add(f"{ast.unparse(node.value)}.{_LOCK_WRITE}")
    return found


def _looked_up_by_text(node: ast.AST, scope_of: Mapping[ast.AST, _Scope]) -> str | None:
    """Why ``node`` reaches a listing function, or its module, by the text of a name, which the
    walk cannot follow; None when it does not."""
    match node:
        case ast.Constant(value=str() as text) if text in _CALLEES:
            return f"names {text} as text"
        case ast.Call(func=func, args=args, keywords=keywords):
            func_paths = _paths(func, scope_of)
            builtin_name = func.id if isinstance(func, ast.Name) and not func_paths else None
            if builtin_name == _IMPORT_BUILTIN or func_paths & _IMPORT_PATHS:
                texts = {
                    arg.value
                    for arg in (*args, *(kw.value for kw in keywords))
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str)
                }
                looked_up = sorted(texts & _MODULES)
                if looked_up:
                    return f"looks up {', '.join(looked_up)} by text"
            elif builtin_name in _ATTR_BUILTINS:
                if (
                    len(args) >= 2
                    and isinstance(args[1], ast.Constant)
                    and isinstance(args[1].value, str)
                ):
                    attr = args[1].value
                    if attr == _STORE_METHOD:
                        return f"looks up {attr} by text"
                    target_modules = {
                        p
                        for p in _paths(args[0], scope_of)
                        if p is not None and p in _MODULES | _PACKAGES
                    }
                    if target_modules and (
                        attr in _FUNCTION_NAMES
                        or attr in _MODULES
                        or any(
                            f"{target}.{attr}" in _MODULES | _PACKAGES for target in target_modules
                        )
                    ):
                        return f"looks up {attr} by text"
            elif func_paths & _OPERATOR_PATHS:
                texts = {
                    arg.value
                    for arg in args
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str)
                }
                if _STORE_METHOD in texts:
                    return f"looks up {_STORE_METHOD} by text"
        case ast.Subscript(value=value, slice=ast.Constant(value=str() as text)) if (
            text in _MODULES and "sys.modules" in _paths(value, scope_of)
        ):
            return f"takes {text} from sys.modules"
        case _:
            pass
    return None


def _call_of(
    node: ast.expr, parent: ast.AST | None, scope_of: Mapping[ast.AST, _Scope]
) -> ast.Call | None:
    """The call that passes ``recorded_by`` to the function ``node`` names: the call of it, or
    the ``functools.partial`` it is the function of; None for any other use."""
    if not isinstance(parent, ast.Call):
        return None
    if parent.func is node:
        return parent
    if parent.args and parent.args[0] is node and _PARTIAL in _paths(parent.func, scope_of):
        return parent
    return None


def _module_references(path: pathlib.Path, rel: str) -> tuple[list[_Found], list[str]]:
    """Every reference to a function of ``_CALLEES``, a store's ``cached_listing`` and the lock
    write of ``_LOCK_WRITER`` in the module at ``path``, and each form it refuses."""
    tree = ast.parse(path.read_text(), filename=str(path))
    binder = _Binder(_dotted(rel), rel)
    binder.visit(tree, binder.root)
    scope_of = binder.scope_of
    refused = binder.refused
    for name, bindings in binder.root.bindings.items():
        if any(b.meaning in _CALLEES and b.how is _How.OTHER for b in bindings):
            refused.append(f"{rel}: binds {name}, a listing function, to another value")
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    found = list[_Found]()
    for node in ast.walk(tree):
        where = f"{rel}:{getattr(node, 'lineno', '?')}"
        by_text = _looked_up_by_text(node, scope_of)
        if by_text is not None:
            refused.append(f"{where}: {by_text}")
            continue
        if not isinstance(node, (ast.Name, ast.Attribute)):
            continue
        scope = scope_of.get(node)
        if scope is None:
            refused.append(f"{where}: {ast.unparse(node)} is in no scope the walk knows")
            continue
        function = _function_scope(scope).qualname
        paths = _paths(node, scope_of)
        if isinstance(node, ast.Name) and len(paths) > 1 and any(map(_relevant, paths)):
            meanings = ", ".join(sorted(map(str, paths)))
            refused.append(f"{where}: {node.id} names more than one thing here ({meanings})")
            continue
        callees = _callees(node, paths, rel, function)
        if not isinstance(node.ctx, ast.Load):
            if callees or any(map(_relevant, paths)):
                refused.append(f"{where}: assigns or deletes {ast.unparse(node)}")
            continue
        parent = parents.get(node)
        outermost = not (isinstance(parent, ast.Attribute) and parent.value is node)
        if outermost and any(path in _MODULES or path in _PACKAGES for path in paths):
            refused.append(f"{where}: uses the module {ast.unparse(node)} as a value")
            continue
        for callee in sorted(callees):
            call = _call_of(node, parent, scope_of)
            read = None if call is None else _kinds(call, scope_of)
            if call is None:
                refused.append(
                    f"{where}: {function} refers to {callee} other than by calling it or "
                    + f"passing it to {_PARTIAL}"
                )
            elif read is None:
                refused.append(f"{where}: {function} passes ** to {callee}")
            else:
                kinds, passes = read
                found.append(
                    _Found(rel, function, callee, node.lineno, node.col_offset, kinds, passes)
                )
    return found, refused


def _walk_references(root: pathlib.Path) -> tuple[list[_Reference], list[str]]:
    """Every reference under ``root``, each keyed by its ``_Site``, and each form refused."""
    found = list[_Found]()
    refused = list[str]()
    for path in sorted(root.rglob("*.py")):
        module_found, module_refused = _module_references(path, path.relative_to(root).as_posix())
        found.extend(module_found)
        refused.extend(module_refused)
    found.sort(key=operator.attrgetter("module", "function", "callee", "line", "column"))
    seen = collections.Counter[tuple[str, str, str]]()
    references = list[_Reference]()
    for one in found:
        key = (one.module, one.function, one.callee)
        seen[key] += 1
        references.append(_Reference(_Site(*key, seen[key]), one.line, one.kinds, one.passes))
    return references, refused


def test_every_listing_read_names_its_record_kind() -> None:
    """Each place that hands a record to a listing check passes the words of the record it holds:
    a run-cache row's (``listing.RUN_CACHE_ROW_RECORDS``) where the plan's "R4 inventory" says it
    holds a row, its caller's ``recorded_by`` where it forwards them, words its data carries
    where the record is chosen there, gc's own words in gc, and no ``recorded_by`` (a lock's or a
    ``.pvt``'s words) everywhere else. A reference the table does not list, a row of the table no
    reference has, and a form of reference the walk cannot read each fail, named."""
    references, refused = _walk_references(_SOURCE_ROOT)
    problems = list(refused)
    found = dict[_Site, _Reference]()
    for reference in references:
        found[reference.site] = reference
        site = reference.site
        where = f"{site.module}:{reference.line}: {site.function} -> {site.callee} #{site.order}"
        if site not in _R4_INVENTORY:
            problems.append(f"{where}: not in the R4 inventory ({reference.passes})")
            continue
        kind = _R4_INVENTORY[site]
        if kind not in reference.kinds:
            problems.append(
                f"{where}: the table says {kind.value} ({_WANTED[kind]}); "
                + f"the call passes {reference.passes}"
            )
    for site in sorted(_R4_INVENTORY.keys() - found.keys()):
        problems.append(
            f"{site.module}: {site.function} -> {site.callee} #{site.order}: a row of the R4 "
            + "inventory that names no reference"
        )

    assert problems == [], "\n".join(["", *problems])


# =============================================================================
# A run-cache row's listing, read as production reads it, forged in the cache
# =============================================================================

# Bytes no listing of the project hashes to
_FORGED = b"forged listing bytes\n"


def _stage_plan(
    plan: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], compose.directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in plan.items()}


def _stage_cut(entry: dict[str, int]) -> dict[str, int]:
    return {"cut": entry["value"]}


def _pipeline(root: pathlib.Path) -> compose.Pipeline:
    """p/_stage_plan writes a directory of one file per key; p/_stage_cut is mapped over it."""
    with compose.Pipeline("p", root=root) as pipeline:
        plan = compose.stage(_stage_plan)(pipeline.input("plan.yaml", t=dict[str, int]))
        compose.stage(_stage_cut)(pipeline.map(plan))
    return pipeline


def _helper_walked_from_cache(
    _directory: types.ArtifactIdentity, _directory_hash: str
) -> explain.WalkListing | None:
    """The run-cache walk resolved the producer from a row and read no listing of it, so a
    reader takes the cache's object, as a restore of the row reads it."""
    return explain.WalkListing(None)


class _Words(NamedTuple):
    """The reason each read of the forged listing gives."""

    walked: dict[types.ArtifactIdentity, str]
    """``listed_file_hashes`` of a producer the walk resolved from a row."""
    expanded: str
    """The refusal of the template mapped over that producer's directory."""
    lock_first: dict[types.ArtifactIdentity, str]
    """``listed_file_hashes`` of an older pivot's lock (its listing read with no committed
    file), first into a shared read cache."""
    walked_after_lock: dict[types.ArtifactIdentity, str]
    """Then the walked row's, into the same read cache."""


def test_a_walked_row_names_the_run_cache_row(
    set_project_root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A producer the run-cache walk resolved from a row reads its directory's listing from the
    cache (``WalkListing(None)``). With that object overwritten by bytes that hash to another
    value, the refusal names the run-cache row: in the reason ``listed_file_hashes`` gives each
    dependency on the directory's files, and in the template's refusal ``expand_current`` gives.
    A lock's read of the same hash with no committed file, an older pivot's lock, keeps the
    lock's words, and the walked row's read after it in a shared read cache still gives its
    own."""
    root = set_project_root
    monkeypatch.chdir(root)
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "plan.yaml").write_text(yaml.safe_dump({"a": 1, "b": 2}))
    executor.run(pipeline=_pipeline(root))
    pipeline = _pipeline(root)
    expanded, _ = status.expand_current(pipeline)
    instances = expanded["expanded"]["p/_stage_cut"]
    assert instances == ["p/_stage_cut@a", "p/_stage_cut@b"], expanded
    deps = [ref for name in instances for ref in pipeline.get_stage(name)["deps"].values()]
    producer = pipeline.get_stage("p/_stage_plan")
    default_state_dir = config.locate_state_dir()
    files_dir = config.locate_cache_dir() / "files"
    lock_data = expansion.stage_lock(producer, default_state_dir).read(cache_dir=files_dir)
    assert lock_data is not None
    record = expansion.recorded_directory(producer["outs"][0].identity, lock_data)
    assert record is not None
    cached = cache.resolve_cache_object_path(files_dir, record["hash"], notice=False)
    assert cached is not None
    cached.chmod(0o644)
    cached.write_bytes(_FORGED)
    outputs = explain.merged_output_hashes([lock_data])
    stages_dirs = {"p/_stage_plan": explain.stages_dir(producer, default_state_dir)}
    # What ``StageLock.read`` gives for a lock an older pivot wrote: its listing is the cache's
    older = lock_data.copy()
    older["older_format"] = True

    walked = dict[types.ArtifactIdentity, str]()
    explain.listed_file_hashes(
        outputs,
        {"p/_stage_plan": lock_data},
        deps,
        stages_dirs,
        files_dir,
        walked,
        resolved=_helper_walked_from_cache,
    )
    refusals = expansion.expand_current(
        pipeline,
        {"p/_stage_plan": lock_data},
        {},
        default_state_dir=default_state_dir,
        cache_dir=files_dir,
        resolved=_helper_walked_from_cache,
    )["not_expanded"]
    read: explain.ReadListings = {}
    lock_first = dict[types.ArtifactIdentity, str]()
    explain.listed_file_hashes(
        outputs, {"p/_stage_plan": older}, deps, stages_dirs, files_dir, lock_first, read=read
    )
    walked_after_lock = dict[types.ArtifactIdentity, str]()
    explain.listed_file_hashes(
        outputs,
        {"p/_stage_plan": older},
        deps,
        stages_dirs,
        files_dir,
        walked_after_lock,
        resolved=_helper_walked_from_cache,
        read=read,
    )

    refusal = (
        f"{cached}: its bytes hash to {xxhash.xxh64(_FORGED).hexdigest()}, "
        + f"not to the directory hash {record['hash']}"
    )
    files = [
        types.ArtifactIdentity("p/_stage_plan", "a.yaml"),
        types.ArtifactIdentity("p/_stage_plan", "b.yaml"),
    ]
    row = dict.fromkeys(files, f"{refusal} its run-cache row records")
    assert _Words(
        walked=walked,
        expanded=refusals["p/_stage_cut"],
        lock_first=lock_first,
        walked_after_lock=walked_after_lock,
    ) == _Words(
        walked=row,
        expanded=(
            f"cannot expand over the files of 'p/_stage_plan': {refusal} its run-cache row records"
        ),
        lock_first=dict.fromkeys(files, f"{refusal} its lock or .pvt records"),
        walked_after_lock=row,
    )


# =============================================================================
# A dry run's fetch of a listing a walked row records, forged on the remote
# =============================================================================


class _ForgingRemote:
    """A remote whose every object downloads as ``_FORGED``; keeps the path it wrote each to."""

    url: str = "s3://forging/cache"
    written: dict[str, pathlib.Path]

    def __init__(self) -> None:
        self.written = dict[str, pathlib.Path]()

    async def download_batch(
        self,
        items: list[tuple[str, pathlib.Path]],
        concurrency: int = 1,
        callback: Callable[[int, int, str], None] | None = None,
        *,
        readonly: bool = False,
    ) -> list[types.TransferResult]:
        results = list[types.TransferResult]()
        for cache_hash, local_path in items:
            local_path.parent.mkdir(parents=True, exist_ok=True)
            local_path.write_bytes(_FORGED)
            self.written[cache_hash] = local_path
            results.append(types.TransferResult(hash=cache_hash, success=True))
        return results


# The one file of each directory ``_record_of_one_file`` records: ``hello``, 5 bytes
_FILE_HASH = xxhash.xxh64(b"hello").hexdigest()


def _record_of_one_file(relpath: str) -> types.DirHash:
    """The record a lock or a row keeps of a directory holding the one file ``relpath``."""
    members = listing.DirListing(
        files=[types.DirManifestEntry(relpath=relpath, hash=_FILE_HASH, size=5, isexec=False)],
        empty_dirs=[],
    )
    return listing.record_of(members, listing.encode(members))


def _refusal(remote: _ForgingRemote, directory_hash: str, words: str) -> str:
    """The refusal of the forged object ``remote`` wrote for ``directory_hash``, ending with
    ``words``."""
    return (
        f"{remote.written[directory_hash]}: its bytes hash to "
        + f"{xxhash.xxh64(_FORGED).hexdigest()}, not to the directory hash {directory_hash} {words}"
    )


def test_a_fetched_listing_names_its_record() -> None:
    """A dry run reads a listing it lacks from the remote (``sync.read_remote_listings``). With
    each listing object forged there, the error for a hash the ``recorded_by`` mapping names as a
    run-cache row's names the row; a hash the mapping lacks, and every hash of a call with no
    mapping, names a lock's or a ``.pvt``'s."""
    row = _record_of_one_file("row.txt")
    lock = _record_of_one_file("lock.txt")
    records = {row["hash"]: row, lock["hash"]: lock}
    unmapped = _ForgingRemote()
    mapped = _ForgingRemote()

    unmapped_listings, unmapped_errors = sync.read_remote_listings(
        cast("RemoteStorage", cast("object", unmapped)), records, 1
    )

    assert (unmapped_listings, sorted(unmapped_errors)) == (
        {},
        sorted(
            [
                _refusal(unmapped, row["hash"], "its lock or .pvt records"),
                _refusal(unmapped, lock["hash"], "its lock or .pvt records"),
            ]
        ),
    )

    mapped_listings, mapped_errors = sync.read_remote_listings(
        cast("RemoteStorage", cast("object", mapped)),
        records,
        1,
        recorded_by={row["hash"]: listing.RUN_CACHE_ROW_RECORDS},
    )

    assert (mapped_listings, sorted(mapped_errors)) == (
        {},
        sorted(
            [
                _refusal(mapped, row["hash"], "its run-cache row records"),
                _refusal(mapped, lock["hash"], "its lock or .pvt records"),
            ]
        ),
    )
