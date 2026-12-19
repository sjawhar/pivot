"""The guard on the reads and writes that decide a stage: in each module whose workspace reads
decide a stage in a prediction (``MODULES``), every read of a path goes through the view
(``state_dir.View``: ``workspace.DISK`` in the run, the walk's ``workspace.Foreseen`` in a
prediction), or the function that makes it is on the outside list (``OUTSIDE``) with the one
reason (``REASONS``) that fits it; and every write is a foreseen write point, or the function
that makes it is on the outside list of writes (``WRITES_OUTSIDE``) with the one reason
(``WRITE_REASONS``) that fits it.

A read is a call of one of ``NAMES``, a method of a path, a directory entry or a module, or the
builtin ``open``: ``realpath``, ``resolve``, ``walk``, ``scandir``, ``stat``, ``lstat``,
``exists``, ``is_file``, ``is_dir``, ``lexists``, ``open``, ``readlink``, ``iterdir``, ``glob``,
``rglob``, ``listdir``, ``access``, ``isdir``, ``isfile``, ``islink``, ``is_symlink``,
``samefile`` and ``effective_access`` (``state_dir.effective_access``, the one access read). It
goes through the view when it is a call on a view (``view.lstat(path)``), or a call of a helper
that takes the view as its first argument (``state_dir.is_dir(view, path)``). An expression is a
view when it is:

- a name that the function around it, or a function around that one, binds to a view: a parameter
  or a variable annotated with a view type (``View``, ``Foreseen`` or ``Disk``, under any module
  prefix, also in a union with None), or a variable assigned a view (each branch of a conditional
  a view or None);
- an attribute, or a subscript by a string, whose name a module of ``MODULES`` declares as a view:
  a class field (a ``NamedTuple``, dataclass or ``TypedDict`` field) or a ``self`` attribute
  annotated with a view type, or a property whose return annotation is one
  (``cache.ForeseenRestores.workspace``, ``settle.Foresight.workspace``,
  ``ownership.ForcedRestore["view"]``);
- ``workspace.DISK``, the disk itself.

Each read and each write is keyed by its module and the qualified name of the function around it
(``StageLock._load``, ``outer.<locals>.inner``; ``<module>`` outside every function); a lambda or
a comprehension counts as the function it is in.

A write is a call that changes a path or takes a lock on one:

- a call of one of ``WRITE_NAMES``, on any receiver (``os.chmod``, ``path.unlink()``,
  ``fcntl.flock``); ``os.link``, ``os.remove``, ``os.replace``, ``os.truncate`` and a ``replace``
  with one argument (``Path.replace``); ``shutil.copy`` and ``shutil.move``;
- an ``open`` for writing: the builtin or ``io.open`` with a mode that holds ``w``, ``a``, ``x``
  or ``+``, a path's ``open`` with such a mode, or ``os.open`` with ``O_WRONLY``, ``O_RDWR``,
  ``O_CREAT``, ``O_TRUNC`` or ``O_APPEND``; a mode or flags not written out count as writing;
- a call of a write helper: a function of pivot whose own body makes a call of the first two
  kinds outside a foreseen write point (``cache.atomic_write_file``, ``removal.clear_path``),
  called by its module and name, by its name in its own module, or through ``self`` or ``cls``
  in its class, or a name its module binds to such a function.

A write through a file or a descriptor already open (``write``, ``os.fdopen``) is the open's. A
call on a view, or with a view as its first argument, is the view's (``view.remove(paths)``).

A write is a foreseen write point where it is in the run's branch of a write switch in its own
function. A write switch is an ``if``, or a conditional expression, that tests whether a
prediction's foresight or the run's writes is None: a parameter with no default, or an attribute
a module of ``MODULES`` declares, annotated ``Foreseen``, ``ForeseenRestores`` or
``ForeseenStores`` (a foresight) or ``RunWrites`` (the run's writes). Its run's branch is the one
taken where the foresight is None (``if foresee is None:``) or the run's writes are given
(``if self.run is not None:``), and, where the other branch ends in ``return`` or ``raise``, the
rest of the block after the ``if``.
A caller that gives a foresight foresees the writes and makes none (a prediction, or a plan made
before the run writes), and a prediction gives one; it gives no ``RunWrites``
(``settle.StepWrites``, ``orphans.RemovalWrites``, ``cache._ensure_tree_complete``).

``pr_body`` prints the module list and both outside lists as the pull request body gives them."""

from __future__ import annotations

import ast
import collections
import pathlib
from typing import TYPE_CHECKING, Literal, NamedTuple, cast

import pytest

import pivot

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping

_SOURCE = pathlib.Path(pivot.__file__).parent

MODULES = (
    "storage/stage_files.py",
    "storage/store.py",
    "explain.py",
    "storage/ownership.py",
    "orphans.py",
    "storage/cache.py",
    "storage/lock.py",
    "storage/artifact_lock.py",
    "storage/removal.py",
    "incremental_checks.py",
    "decision_inputs.py",
    "executor/settle.py",
    "expansion.py",
    "storage/restore.py",
    "executor/tracked_restore.py",
    "storage/listing.py",
)
"""Each module, by its path in the ``pivot`` package, whose workspace reads decide a stage in a
prediction."""

NAMES = frozenset(
    {
        "access",
        "effective_access",
        "exists",
        "glob",
        "is_dir",
        "is_file",
        "is_symlink",
        "isdir",
        "isfile",
        "islink",
        "iterdir",
        "lexists",
        "listdir",
        "lstat",
        "open",
        "readlink",
        "realpath",
        "resolve",
        "rglob",
        "samefile",
        "scandir",
        "stat",
        "walk",
    }
)
"""The name of each call that reads a path."""

_VIEW_TYPES = frozenset({"View", "Foreseen", "Disk"})

NOT_PREDICTED = (
    "No prediction makes these reads: only the run's own writes, and commands that decide no "
    + "stage, reach them."
)
CACHE_OBJECTS = (
    "It reads paths of objects inside the cache, whose presence once the run's downloads ran the "
    + "walk models on its own (``cache.Published``), never a workspace path."
)
CACHE_TREES = (
    "In a prediction it reads only inside the cache's directory of trees (a whole-directory "
    + "tree, which only a commit builds or repairs, the lock and marker beside it, and the "
    + "temporaries there), never a workspace path."
)
START = "It runs at the start, before any write of the run: a pipeline's load, the start's steps."
CONTROL_PATHS = (
    "It reads the project's control paths (its root, a state directory and its database, the "
    + "cache root and its register root) by where they resolve, which no write of the run "
    + "deletes or cuts off: each removal or replacement that overlaps them or where they "
    + "resolve, or that is or holds an entry on their way there (each directory and symlink "
    + "their resolution walks through on the disk), is refused "
    + "(``ownership.control_path_refusal``)."
)
PAST_VIEW = (
    "It reads only what a read through the view, in the function or in each caller, found "
    + "standing (``View.removed`` or ``View.stat`` before a read that follows a link, "
    + "``View.lexists`` or ``View.lstat`` before one of the entry itself), and it leaves out of "
    + "each listing it makes each entry the view removes (``View.skipped``), or reads each entry "
    + "through the view next: the view has no call for a listing, a link's own text or a file's "
    + "bytes."
)
RECORD_END = (
    "It runs at the record's end, once every stage is decided, for a notice that decides none."
)
FLOCK_SUPPORT = (
    "It reads only whether a filesystem refuses ``flock()``, on a file that stands there, which "
    + "it neither writes nor makes: a property of the filesystem that no write of the run "
    + "changes, never a workspace path's presence or bytes."
)

REASONS: tuple[str, ...] = (
    NOT_PREDICTED,
    CACHE_OBJECTS,
    CACHE_TREES,
    START,
    CONTROL_PATHS,
    PAST_VIEW,
    RECORD_END,
    FLOCK_SUPPORT,
)
"""Each reason a function may make reads outside the view for. A reason answers for the reads
a prediction makes in the function: those of a workspace path, or, where it reads none, the
paths it reads."""

OUTSIDE: dict[str, dict[str, str]] = {
    "storage/stage_files.py": {
        "hash_output": PAST_VIEW,
        "lock_output_paths": CONTROL_PATHS,
    },
    "storage/store.py": {
        "WorkspaceStore.__init__": CONTROL_PATHS,
        "WorkspaceStore.exists": START,
        "WorkspaceStore.hash_artifact": PAST_VIEW,
        "WorkspaceStore.prepare_commit": NOT_PREDICTED,
    },
    "storage/ownership.py": {
        "_current_hash": PAST_VIEW,
        "_find_in_tree": PAST_VIEW,
        "_find_sidecars": PAST_VIEW,
        "_members_on_disk": START,
        "_metadata_controls": CONTROL_PATHS,
        "_read_sidecar": PAST_VIEW,
        "_replaced_control_directory": START,
        "_same_location": NOT_PREDICTED,
        "control_path_refusal": START,
        "find_declared_overlap": NOT_PREDICTED,
    },
    "storage/cache.py": {
        "Published._download_publishes": CACHE_OBJECTS,
        "Published.holds": CACHE_OBJECTS,
        "_cache_object_isexec": NOT_PREDICTED,
        "_checkout_from_cache": NOT_PREDICTED,
        "_checkout_problem": CACHE_OBJECTS,
        "_checkout_with_fallback": NOT_PREDICTED,
        "_directory_restore_mismatch": NOT_PREDICTED,
        "_empty_dir_path": NOT_PREDICTED,
        "_fresh_restore_orphans": PAST_VIEW,
        "_fstat_staged": NOT_PREDICTED,
        "_get_symlink_cache_hash": NOT_PREDICTED,
        "_hardlink_problem": CACHE_OBJECTS,
        "_hash_contents": PAST_VIEW,
        "_is_cache_object_path": CACHE_OBJECTS,
        "_is_real_object_path": CACHE_OBJECTS,
        "_is_same_file": CACHE_OBJECTS,
        "_links_to_object": NOT_PREDICTED,
        "_listed_tree_path": CACHE_TREES,
        "_make_writable": NOT_PREDICTED,
        "_object_realpath": CACHE_OBJECTS,
        "_open_cache_lock": NOT_PREDICTED,
        "_opens_object": CACHE_OBJECTS,
        "_place_from_object": NOT_PREDICTED,
        "_publish_tree": NOT_PREDICTED,
        "_put_back_checked": NOT_PREDICTED,
        "_refuse_unstored_special_files": NOT_PREDICTED,
        "_remove_checked": NOT_PREDICTED,
        "_repair_tree_dir_files": NOT_PREDICTED,
        "_repair_tree_dir_isexec": NOT_PREDICTED,
        "_repair_tree_dir_layout": NOT_PREDICTED,
        "_resolve_link": PAST_VIEW,
        "_restore_directory_from_cache": NOT_PREDICTED,
        "_save_directory_to_cache": NOT_PREDICTED,
        "_scan_entries.<locals>._walk": CACHE_TREES,
        "_stale_restore_temps": PAST_VIEW,
        "_store_directory": NOT_PREDICTED,
        "_sweep_cache_temps": NOT_PREDICTED,
        "_sweep_lock_free": PAST_VIEW,
        "_sweep_writable": PAST_VIEW,
        "_tree_file_stats": CACHE_TREES,
        "_tree_matches": CACHE_TREES,
        "_tree_object_mode": NOT_PREDICTED,
        "allow_links_from": NOT_PREDICTED,
        "atomic_write_file": NOT_PREDICTED,
        "copy_to_cache": NOT_PREDICTED,
        "hash_directory": PAST_VIEW,
        "hash_file": PAST_VIEW,
        "is_artifact_member_content": PAST_VIEW,
        "known_file_hashes": NOT_PREDICTED,
        "link_refusal": CACHE_OBJECTS,
        "links_refused": CACHE_OBJECTS,
        "publish_cache_object": NOT_PREDICTED,
        "publish_hashed_output": NOT_PREDICTED,
        "resolve_cache_root": CONTROL_PATHS,
        "restore_lock": NOT_PREDICTED,
        "restore_missing_in_directory": NOT_PREDICTED,
        "restore_preflight_problem": CACHE_OBJECTS,
        "save_to_cache": NOT_PREDICTED,
        "unprotect": NOT_PREDICTED,
        "unregistered_roots": CONTROL_PATHS,
        "validate_restore_members": NOT_PREDICTED,
        "walk_artifact_members": PAST_VIEW,
    },
    "storage/lock.py": {
        "StageLock._load": PAST_VIEW,
        "_LockFile.committed": PAST_VIEW,
        "_current_held": CONTROL_PATHS,
        "_find_stale_locks": RECORD_END,
        "_held_database": CONTROL_PATHS,
        "_listed_file": PAST_VIEW,
        "_order_with": CONTROL_PATHS,
        "_ordering_databases": CONTROL_PATHS,
        "find_orphaned_locks": PAST_VIEW,
        "instance_files": PAST_VIEW,
        "stage_lock_files": PAST_VIEW,
        "stages_rel_path": NOT_PREDICTED,
    },
    "storage/artifact_lock.py": {
        "LocalFlockLockService.acquire_many": NOT_PREDICTED,
        "flock_refused": FLOCK_SUPPORT,
    },
    "storage/removal.py": {
        "_Removal.make_writable": PAST_VIEW,
        "_make_writable_and_retry": NOT_PREDICTED,
        "_retried_problem": PAST_VIEW,
        "_rmtree_problem": PAST_VIEW,
        "_unlink_problem": PAST_VIEW,
        "chmod_makes_writable": PAST_VIEW,
        "clear_path": NOT_PREDICTED,
        "is_real_dir": PAST_VIEW,
        "make_parent_writable": NOT_PREDICTED,
    },
    "storage/restore.py": {
        "_skipped": NOT_PREDICTED,
    },
    "storage/listing.py": {
        "_read_located": PAST_VIEW,
        "_unreadable_reason": PAST_VIEW,
    },
}
"""Each function, by module and qualified name, whose reads stay outside the view, with its
reason."""

WRITE_NAMES = frozenset(
    {
        "NamedTemporaryFile",
        "TemporaryDirectory",
        "TemporaryFile",
        "chmod",
        "chown",
        "copy2",
        "copyfile",
        "copymode",
        "copystat",
        "copytree",
        "fchmod",
        "fchown",
        "flock",
        "hardlink_to",
        "lchmod",
        "lchown",
        "lockf",
        "makedirs",
        "mkdir",
        "mkdtemp",
        "mkfifo",
        "mknod",
        "mkstemp",
        "removedirs",
        "rename",
        "renames",
        "rmdir",
        "rmtree",
        "symlink",
        "symlink_to",
        "touch",
        "unlink",
        "utime",
        "write_bytes",
        "write_text",
    }
)
"""The name of each call that writes a path or takes a lock on one, on any receiver."""

_OS_WRITES = frozenset({"link", "remove", "replace", "truncate"})
"""Names that write as functions of ``os``, where other receivers' (``list.remove``,
``str.replace``) do not; a ``replace`` with one argument is ``Path.replace``."""

_SHUTIL_WRITES = frozenset({"copy", "move"})

_OPEN_WRITE_FLAGS = frozenset({"O_APPEND", "O_CREAT", "O_RDWR", "O_TRUNC", "O_WRONLY"})

_FORESIGHT_TYPES = frozenset({"Foreseen", "ForeseenRestores", "ForeseenStores"})
"""The types of a foresight, which a caller that makes the writes gives as None."""

_RUN_TYPES = frozenset({"RunWrites"})
"""The type of the run's writes, which a prediction gives as None."""

RUN_ONLY = (
    "No prediction makes these writes: only the run's own writes, and commands that decide no "
    + "stage, reach them."
)
TURNED_OFF = (
    "A prediction calls it, but none of its writes runs there: each needs what only the run "
    + "gives (no foresight, ``repair=True``, a lock it took), which the function tests in "
    + "another form than a write switch, or passes on to the callee that tests it."
)
FLOCK_PROBE = (
    "It takes, itself or through ``artifact_lock.flock_refused``, a lock without waiting (the "
    + "shared probe, or the run's own exclusive try on a prefix lock that stands), on a file "
    + "that stands, and lets it go at once, only to read whether the run's lock would be refused "
    + "or found held: it changes no file and waits for no process, though a run's lock tried in "
    + "that instant finds it taken."
)

WRITE_REASONS: tuple[str, ...] = (RUN_ONLY, TURNED_OFF, FLOCK_PROBE)
"""Each reason a function may make writes outside a foreseen write point for."""

WRITES_OUTSIDE: dict[str, dict[str, str]] = {
    "storage/store.py": {
        "WorkspaceStore.prepare_output": RUN_ONLY,
    },
    "storage/cache.py": {
        "_checkout_from_cache": RUN_ONLY,
        "_checkout_with_fallback": RUN_ONLY,
        "_cleanup_fresh_restore_orphans": RUN_ONLY,
        "_cleanup_stale_restore_temps": RUN_ONLY,
        "_complete_tree": TURNED_OFF,
        "_copy_tree_member": RUN_ONLY,
        "_ensure_tree_complete": TURNED_OFF,
        "_make_writable": RUN_ONLY,
        "_mark_tree": RUN_ONLY,
        "_open_cache_lock": RUN_ONLY,
        "_place_from_object": RUN_ONLY,
        "_place_tree_member": RUN_ONLY,
        "_publish_tree": RUN_ONLY,
        "_put_back_checked": RUN_ONLY,
        "_remove_backup_left": RUN_ONLY,
        "_remove_checked": RUN_ONLY,
        "_rename_aside": RUN_ONLY,
        "_repair_tree_dir_files": RUN_ONLY,
        "_repair_tree_dir_isexec": RUN_ONLY,
        "_repair_tree_dir_layout": RUN_ONLY,
        "_replace_staged": RUN_ONLY,
        "_replace_tree_member": RUN_ONLY,
        "_restore_directory_from_cache": RUN_ONLY,
        "_restore_file_from_cache": RUN_ONLY,
        "_save_directory_to_cache": RUN_ONLY,
        "_stage_checkout": RUN_ONLY,
        "_staging_in": RUN_ONLY,
        "_staging_in_problem": FLOCK_PROBE,
        "_store_directory": RUN_ONLY,
        "_store_file": RUN_ONLY,
        "_swap_in": RUN_ONLY,
        "_sweep_cache_temps": RUN_ONLY,
        "_sweep_lock_free": FLOCK_PROBE,
        "_writable_directories": RUN_ONLY,
        "atomic_write_file": RUN_ONLY,
        "copy_to_cache": RUN_ONLY,
        "protect": RUN_ONLY,
        "publish_cache_object": RUN_ONLY,
        "publish_hashed_output": RUN_ONLY,
        "remove_output": RUN_ONLY,
        "remove_output_checked": RUN_ONLY,
        "restore_from_cache": RUN_ONLY,
        "restore_lock": RUN_ONLY,
        "restore_missing_in_directory": RUN_ONLY,
        "staged_cache_file": RUN_ONLY,
        "store_hashed_output": RUN_ONLY,
        "take_flock": RUN_ONLY,
        "unprotect": RUN_ONLY,
    },
    "storage/lock.py": {
        "StageLock.write": RUN_ONLY,
        "_write_restart_proof": RUN_ONLY,
        "_write_serialized": RUN_ONLY,
        "remove_stage_files": RUN_ONLY,
    },
    "storage/artifact_lock.py": {
        "LocalFlockLockService._lock_one": RUN_ONLY,
        "LocalFlockLockService.acquire_many": RUN_ONLY,
        "LockHandle.__exit__": TURNED_OFF,
        "LockHandle.release": TURNED_OFF,
        "acquire_problem": FLOCK_PROBE,
        "flock_refused": FLOCK_PROBE,
    },
    "storage/removal.py": {
        "_make_writable_and_retry": RUN_ONLY,
        "clear_path": RUN_ONLY,
        "make_parent_writable": RUN_ONLY,
        "unlink": RUN_ONLY,
    },
    "storage/restore.py": {
        "_replace_checked": RUN_ONLY,
        "_write_fallback_content": RUN_ONLY,
    },
    "storage/listing.py": {
        "store_object": RUN_ONLY,
        "write": RUN_ONLY,
    },
}
"""Each function, by module and qualified name, whose writes are not foreseen write points, with
its reason."""


class _Call(NamedTuple):
    """One read or write: its line, and the callee as written."""

    line: int
    call: str


class _Reads(NamedTuple):
    """One module's reads, by the qualified name of the function around each."""

    raw: dict[str, list[_Call]]
    """Each read not through the view."""
    viewed: dict[str, list[_Call]]
    """Each read through the view."""
    functions: dict[str, ast.FunctionDef | ast.AsyncFunctionDef]
    """Each function the module defines."""


class _Scope(NamedTuple):
    """Where a node of the scan is: the qualified name around it, whether that is a function's,
    and the names bound to a view there."""

    qualname: str
    in_function: bool
    views: frozenset[str]


class _Switch(NamedTuple):
    """A write switch: the ``if`` ``node`` at ``block[position]``, and whether the run takes its
    body (else its other branch)."""

    block: list[ast.stmt]
    position: int
    node: ast.If
    body_is_run: bool

    @property
    def run_branch(self) -> list[ast.stmt]:
        """The branch the run takes."""
        return self.node.body if self.body_is_run else self.node.orelse

    @property
    def other_branch(self) -> list[ast.stmt]:
        """The branch a caller that gives a foresight, or no ``RunWrites``, takes."""
        return self.node.orelse if self.body_is_run else self.node.body


class _Writes(NamedTuple):
    """One module's writes, by the qualified name of the function around each."""

    raw: dict[str, list[_Call]]
    """Each write that is not a foreseen write point."""
    foreseen: dict[str, list[_Call]]
    """Each write at a foreseen write point."""
    switches: dict[str, list[_Switch]]
    """Each write switch."""
    functions: dict[str, ast.FunctionDef | ast.AsyncFunctionDef]
    """Each function the module defines."""


class _WriteContext(NamedTuple):
    """What the writes of the module ``module`` are found by beside its source."""

    module: str
    imported: Mapping[str, str]
    """Each module of pivot it imports, by the name it binds the module to."""
    helpers: frozenset[tuple[str, str]]
    """Each write helper, by module and qualified name."""
    views: frozenset[str]
    """The attribute names declared as a view."""
    switches: Mapping[str, bool]
    """The attribute names declared as a write switch, each with whether the run gives it as None
    (a foresight) or not (the run's writes)."""


class _WriteScope(NamedTuple):
    """Where a node of the write scan is: the qualified name around it, whether that is a
    function's, the class whose methods ``self`` and ``cls`` reach, the names bound there to a
    view and to a write switch (as ``_WriteContext.switches`` gives them), and whether it is in
    the run's branch of a write switch."""

    qualname: str
    in_function: bool
    owner: str | None
    views: frozenset[str]
    switches: Mapping[str, bool]
    run: bool


def _helper_is_type(annotation: ast.expr | None, types: frozenset[str]) -> bool:
    """Whether ``annotation`` names one of ``types``, alone, in a union or as a string."""
    match annotation:
        case ast.Constant(value=str(text)):
            return _helper_is_type(ast.parse(text, mode="eval").body, types)
        case ast.BinOp(op=ast.BitOr(), left=left, right=right):
            return _helper_is_type(left, types) or _helper_is_type(right, types)
        case ast.Name(id=name) | ast.Attribute(attr=name):
            return name in types
        case _:
            return False


def _helper_is_view(node: ast.expr, names: frozenset[str], attributes: frozenset[str]) -> bool:
    """Whether ``node`` is a view, where ``names`` are the names bound to one and ``attributes``
    the attribute names declared as one."""
    match node:
        case ast.Name(id=name):
            return name in names
        case ast.Attribute(attr=attr):
            return attr in attributes
        case ast.Subscript(slice=ast.Constant(value=str(key))):
            return key in attributes
        case ast.IfExp(body=body, orelse=orelse):
            branches = [
                branch
                for branch in (body, orelse)
                if not (isinstance(branch, ast.Constant) and branch.value is None)
            ]
            return bool(branches) and all(
                _helper_is_view(branch, names, attributes) for branch in branches
            )
        case _:
            return False


def _helper_is_property(decorator: ast.expr) -> bool:
    """Whether ``decorator`` makes a property (``property``, ``functools.cached_property``)."""
    match decorator:
        case ast.Name(id=name) | ast.Attribute(attr=name):
            return name.endswith("property")
        case _:
            return False


def _helper_view_attributes(trees: Iterable[ast.Module]) -> frozenset[str]:
    """Each attribute name ``trees`` declare as a view, and ``DISK``."""
    return _helper_typed_attributes(trees, _VIEW_TYPES) | {"DISK"}


def _helper_typed_attributes(trees: Iterable[ast.Module], types: frozenset[str]) -> frozenset[str]:
    """Each attribute name ``trees`` declare as one of ``types``: a class field or a ``self``
    attribute annotated with one, or a property whose return annotation is one."""
    names = set[str]()
    for tree in trees:
        for node in ast.walk(tree):
            match node:
                case ast.ClassDef(body=body):
                    for statement in body:
                        match statement:
                            case ast.AnnAssign(target=ast.Name(id=name), annotation=annotation):
                                if _helper_is_type(annotation, types):
                                    names.add(name)
                            case ast.FunctionDef(name=name, returns=returns):
                                if _helper_is_type(returns, types) and any(
                                    _helper_is_property(decorator)
                                    for decorator in statement.decorator_list
                                ):
                                    names.add(name)
                            case _:
                                pass
                case ast.AnnAssign(
                    target=ast.Attribute(value=ast.Name(id="self"), attr=name),
                    annotation=annotation,
                ):
                    if _helper_is_type(annotation, types):
                        names.add(name)
                case _:
                    pass
    return frozenset(names)


def _helper_own_nodes(function: ast.FunctionDef | ast.AsyncFunctionDef) -> Iterator[ast.AST]:
    """Each node of ``function``'s body outside the functions, lambdas and classes in it."""
    stack = list[ast.AST](function.body)
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | ast.Lambda):
            stack.extend(ast.iter_child_nodes(node))


def _helper_parameters(function: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.arg]:
    """Each parameter of ``function``."""
    arguments = function.args
    return [
        *arguments.posonlyargs,
        *arguments.args,
        *arguments.kwonlyargs,
        *(argument for argument in (arguments.vararg, arguments.kwarg) if argument is not None),
    ]


def _helper_inner_qualname(qualname: str, in_function: bool, name: str) -> str:
    """The qualified name of ``name`` defined where the qualified name is ``qualname``, a
    function's where ``in_function``."""
    if not qualname:
        return name
    if in_function:
        return f"{qualname}.<locals>.{name}"
    return f"{qualname}.{name}"


def _helper_bound_views(
    function: ast.FunctionDef | ast.AsyncFunctionDef,
    outer: frozenset[str],
    attributes: frozenset[str],
) -> frozenset[str]:
    """The names bound to a view inside ``function``, around which ``outer`` are: its own, and
    those of ``outer`` it does not take as a parameter of another type."""
    names = {
        parameter.arg
        for parameter in _helper_parameters(function)
        if _helper_is_type(parameter.annotation, _VIEW_TYPES)
    }
    names.update(outer - {parameter.arg for parameter in _helper_parameters(function)})
    assignments = [
        node
        for node in _helper_own_nodes(function)
        if isinstance(node, ast.Assign | ast.AnnAssign | ast.NamedExpr)
    ]
    # A variable assigned another variable that holds a view is one too, in any order of lines
    while True:
        known = frozenset(names)
        for node in assignments:
            match node:
                case ast.AnnAssign(target=ast.Name(id=name), annotation=annotation):
                    if _helper_is_type(annotation, _VIEW_TYPES):
                        names.add(name)
                case ast.Assign(targets=targets, value=value):
                    if _helper_is_view(value, known, attributes):
                        names.update(
                            target.id for target in targets if isinstance(target, ast.Name)
                        )
                case ast.NamedExpr(target=ast.Name(id=name), value=value):
                    if _helper_is_view(value, known, attributes):
                        names.add(name)
                case _:
                    pass
        if len(names) == len(known):
            return known


def _helper_scan(node: ast.AST, scope: _Scope, attributes: frozenset[str], reads: _Reads) -> None:
    """Add to ``reads`` each read under ``node``, which is in ``scope``."""
    match node:
        case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
            for outer in _helper_evaluated_outside(node):
                _helper_scan(outer, scope, attributes, reads)
            qualname = _helper_inner_qualname(scope.qualname, scope.in_function, node.name)
            if isinstance(node, ast.ClassDef):
                inner = _Scope(qualname, False, scope.views)
            else:
                reads.functions[qualname] = node
                views = _helper_bound_views(node, scope.views, attributes)
                inner = _Scope(qualname, True, views)
            for statement in node.body:
                _helper_scan(statement, inner, attributes, reads)
            return
        case ast.Call(func=ast.Name(id=name) | ast.Attribute(attr=name) as func, args=args):
            if name in NAMES:
                through_view = (
                    isinstance(func, ast.Attribute)
                    and _helper_is_view(func.value, scope.views, attributes)
                ) or (bool(args) and _helper_is_view(args[0], scope.views, attributes))
                found = reads.viewed if through_view else reads.raw
                found.setdefault(scope.qualname or "<module>", []).append(
                    _Call(node.lineno, ast.unparse(func))
                )
        case _:
            pass
    for child in ast.iter_child_nodes(node):
        _helper_scan(child, scope, attributes, reads)


def _helper_evaluated_outside(
    node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
) -> list[ast.expr]:
    """The parts of a definition evaluated in the scope around it: its decorators, and a
    function's defaults or a class's bases and keywords."""
    if isinstance(node, ast.ClassDef):
        return [
            *node.decorator_list,
            *node.bases,
            *(keyword.value for keyword in node.keywords),
        ]
    return [
        *node.decorator_list,
        *node.args.defaults,
        *(default for default in node.args.kw_defaults if default is not None),
    ]


def _helper_parse(module: str) -> ast.Module:
    """``module``, by its path in the ``pivot`` package, parsed from pivot's source."""
    return ast.parse((_SOURCE / module).read_text(encoding="utf-8"), filename=module)


def _helper_trees() -> dict[str, ast.Module]:
    """Each module of ``MODULES``, parsed from pivot's source."""
    return {module: _helper_parse(module) for module in MODULES}


def _helper_module_reads(tree: ast.Module, attributes: frozenset[str]) -> _Reads:
    """The reads of the module ``tree``, where ``attributes`` are the attribute names declared
    as a view."""
    reads = _Reads(
        dict[str, list[_Call]](),
        dict[str, list[_Call]](),
        dict[str, ast.FunctionDef | ast.AsyncFunctionDef](),
    )
    _helper_scan(tree, _Scope("", False, frozenset()), attributes, reads)
    return reads


def _helper_reads(trees: Mapping[str, ast.Module]) -> dict[str, _Reads]:
    """Each module's reads, by module."""
    attributes = _helper_view_attributes(trees.values())
    return {module: _helper_module_reads(tree, attributes) for module, tree in trees.items()}


def _helper_module_path(parts: list[str]) -> str | None:
    """The path in the ``pivot`` package of the module ``pivot.<parts>``, where pivot's source
    has one."""
    for candidate in (
        pathlib.PurePosixPath(*parts[:-1], f"{parts[-1]}.py"),
        pathlib.PurePosixPath(*parts, "__init__.py"),
    ):
        if (_SOURCE / candidate).is_file():
            return candidate.as_posix()
    return None


def _helper_imported(tree: ast.Module) -> dict[str, str]:
    """Each module of pivot that ``tree`` imports at its top, by its path in the ``pivot``
    package, under the name the import binds it to."""
    imported = dict[str, str]()
    for statement in tree.body:
        match statement:
            case ast.ImportFrom(module=str(package), names=names, level=0):
                parts = package.split(".")
                for alias in names if parts[0] == "pivot" else []:
                    path = _helper_module_path([*parts[1:], alias.name])
                    if path is not None:
                        imported[alias.asname or alias.name] = path
            case ast.Import(names=names):
                for alias in names:
                    parts = alias.name.split(".")
                    if alias.asname is None or parts[0] != "pivot" or len(parts) == 1:
                        continue
                    path = _helper_module_path(parts[1:])
                    if path is not None:
                        imported[alias.asname] = path
            case _:
                pass
    return imported


def _helper_sources(trees: Mapping[str, ast.Module]) -> dict[str, ast.Module]:
    """``trees``, each module of ``MODULES``, and each module of pivot one of them imports, parsed
    from pivot's source: where the write helpers a module of ``MODULES`` calls are."""
    sources = dict(trees)
    for tree in trees.values():
        for module in _helper_imported(tree).values():
            if module not in sources:
                sources[module] = _helper_parse(module)
    return sources


def _helper_keyword(call: ast.Call, name: str) -> ast.expr | None:
    """The value ``call`` passes as the keyword argument ``name``, if any."""
    return next((keyword.value for keyword in call.keywords if keyword.arg == name), None)


def _helper_writes_path(call: ast.Call, name: str, receiver: ast.expr | None) -> bool:
    """Whether ``call``, of ``name`` on ``receiver`` (None for a plain name), writes a path or
    takes a lock on one by itself."""
    module = receiver.id if isinstance(receiver, ast.Name) else None
    if name in WRITE_NAMES:
        return True
    if name in _OS_WRITES:
        return module == "os" or (name == "replace" and len(call.args) == 1 and not call.keywords)
    if name in _SHUTIL_WRITES:
        return module == "shutil"
    if name != "open":
        return False
    if module == "os":
        flags = call.args[1] if len(call.args) > 1 else _helper_keyword(call, "flags")
        named = {
            node.id if isinstance(node, ast.Name) else node.attr
            for node in ([] if flags is None else ast.walk(flags))
            if isinstance(node, ast.Name | ast.Attribute)
        }
        return bool(named & _OPEN_WRITE_FLAGS) or not any(flag.startswith("O_") for flag in named)
    position = 1 if receiver is None or module == "io" else 0
    mode = call.args[position] if len(call.args) > position else _helper_keyword(call, "mode")
    match mode:
        case None:
            return False
        case ast.Constant(value=str(text)):
            return any(letter in text for letter in "wax+")
        case _:
            return True


def _helper_callee(
    receiver: ast.expr | None, name: str, scope: _WriteScope, context: _WriteContext
) -> tuple[str, str] | None:
    """The function of pivot, by module and qualified name, that a call of ``name`` on
    ``receiver`` (None for a plain name) calls, where the scan can tell: a function of this
    module by its name, a function of a module it imports by that module, or a method of the
    class around through ``self`` or ``cls``."""
    match receiver:
        case None:
            return (context.module, name)
        case ast.Name(id=alias) if alias in context.imported:
            return (context.imported[alias], name)
        case ast.Name(id="self" | "cls") if scope.owner is not None:
            return (context.module, f"{scope.owner}.{name}")
        case _:
            return None


def _helper_write(call: ast.Call, scope: _WriteScope, context: _WriteContext) -> str | None:
    """The callee of ``call`` as written, where ``call`` is a write, else None."""
    match call.func:
        case ast.Name(id=name):
            receiver = None
        case ast.Attribute(value=value, attr=name):
            receiver = value
        case _:
            return None
    if (receiver is not None and _helper_is_view(receiver, scope.views, context.views)) or (
        bool(call.args) and _helper_is_view(call.args[0], scope.views, context.views)
    ):
        return None
    if _helper_writes_path(call, name, receiver) or (
        _helper_callee(receiver, name, scope, context) in context.helpers
    ):
        return ast.unparse(call.func)
    return None


def _helper_run_branch(test: ast.expr, scope: _WriteScope, context: _WriteContext) -> bool | None:
    """Which branch of a test the run takes, where the test is a write switch: True for the body,
    False for the other; None where ``test`` is not one."""
    match test:
        case ast.Compare(
            left=ast.Name(id=key) | ast.Attribute(attr=key) as left,
            ops=[ast.Is() | ast.IsNot() as op],
            comparators=[ast.Constant(value=None)],
        ):
            known = scope.switches if isinstance(left, ast.Name) else context.switches
            if key in known:
                return known[key] == isinstance(op, ast.Is)
            return None
        case _:
            return None


def _helper_bound_switches(
    function: ast.FunctionDef | ast.AsyncFunctionDef, outer: Mapping[str, bool]
) -> dict[str, bool]:
    """The names bound to a write switch inside ``function``, around which ``outer`` are: each
    parameter with no default annotated with a foresight (True: the run gives it as None) or with
    the run's writes (False), and those of ``outer`` it does not take as a parameter. Every
    caller passes such a parameter itself; one with a default None, or a variable, is None also in
    a prediction that gives no foresight (``stage_files.restore_outputs_to_hashes`` under
    ``decision_inputs.Observer.outputs``)."""
    arguments = function.args
    positional = [*arguments.posonlyargs, *arguments.args]
    required = [
        *positional[: len(positional) - len(arguments.defaults)],
        *(
            parameter
            for parameter, default in zip(arguments.kwonlyargs, arguments.kw_defaults, strict=True)
            if default is None
        ),
    ]
    taken = {parameter.arg for parameter in _helper_parameters(function)}
    switches = {name: given for name, given in outer.items() if name not in taken}
    for parameter in required:
        if _helper_is_type(parameter.annotation, _FORESIGHT_TYPES):
            switches[parameter.arg] = True
        elif _helper_is_type(parameter.annotation, _RUN_TYPES):
            switches[parameter.arg] = False
    return switches


def _helper_scan_writes(
    node: ast.AST, scope: _WriteScope, context: _WriteContext, writes: _Writes
) -> None:
    """Add to ``writes`` each write under ``node``, which is in ``scope``."""
    match node:
        case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
            for outer in _helper_evaluated_outside(node):
                _helper_scan_writes(outer, scope, context, writes)
            qualname = _helper_inner_qualname(scope.qualname, scope.in_function, node.name)
            if isinstance(node, ast.ClassDef):
                inner = scope._replace(
                    qualname=qualname, in_function=False, owner=qualname, run=False
                )
            else:
                writes.functions[qualname] = node
                inner = scope._replace(
                    qualname=qualname,
                    in_function=True,
                    views=_helper_bound_views(node, scope.views, context.views),
                    switches=_helper_bound_switches(node, scope.switches),
                    run=False,
                )
            _helper_scan_block(node.body, inner, context, writes)
            return
        case ast.Call():
            call = _helper_write(node, scope, context)
            if call is not None:
                found = writes.foreseen if scope.run else writes.raw
                found.setdefault(scope.qualname or "<module>", []).append(_Call(node.lineno, call))
        case ast.IfExp(test=test, body=body, orelse=orelse):
            branch = _helper_run_branch(test, scope, context)
            _helper_scan_writes(test, scope, context, writes)
            _helper_scan_writes(
                body, scope._replace(run=scope.run or branch is True), context, writes
            )
            _helper_scan_writes(
                orelse, scope._replace(run=scope.run or branch is False), context, writes
            )
            return
        case _:
            pass
    for _, value in ast.iter_fields(node):
        if isinstance(value, list) and value and all(isinstance(item, ast.stmt) for item in value):
            _helper_scan_block(cast("list[ast.stmt]", value), scope, context, writes)
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, ast.AST):
                    _helper_scan_writes(item, scope, context, writes)
        elif isinstance(value, ast.AST):
            _helper_scan_writes(value, scope, context, writes)


def _helper_scan_block(
    block: list[ast.stmt], scope: _WriteScope, context: _WriteContext, writes: _Writes
) -> None:
    """Add to ``writes`` each write in the statements of ``block``, which is in ``scope``: after a
    write switch whose other branch than the run's ends in ``return`` or ``raise``, the rest of
    ``block`` is in the run's branch."""
    run = scope.run
    for index, statement in enumerate(block):
        here = scope._replace(run=run)
        if not isinstance(statement, ast.If):
            _helper_scan_writes(statement, here, context, writes)
            continue
        branch = _helper_run_branch(statement.test, here, context)
        _helper_scan_writes(statement.test, here, context, writes)
        _helper_scan_block(
            statement.body, here._replace(run=run or branch is True), context, writes
        )
        _helper_scan_block(
            statement.orelse, here._replace(run=run or branch is False), context, writes
        )
        if branch is None:
            continue
        switch = _Switch(block, index, statement, branch)
        writes.switches.setdefault(scope.qualname or "<module>", []).append(switch)
        if switch.other_branch and isinstance(switch.other_branch[-1], ast.Return | ast.Raise):
            run = True


def _helper_module_writes(context: _WriteContext, tree: ast.Module) -> _Writes:
    """The writes of ``tree``, the module of ``context``."""
    writes = _Writes(
        dict[str, list[_Call]](),
        dict[str, list[_Call]](),
        dict[str, list[_Switch]](),
        dict[str, ast.FunctionDef | ast.AsyncFunctionDef](),
    )
    scope = _WriteScope("", False, None, frozenset(), dict[str, bool](), False)
    _helper_scan_block(tree.body, scope, context, writes)
    return writes


def _helper_write_contexts(sources: Mapping[str, ast.Module]) -> dict[str, _WriteContext]:
    """What the writes of each module of ``MODULES`` are found by, where ``sources`` holds each of
    them and each module of pivot one imports: the write helpers are the functions of
    ``sources`` whose own body makes a write, with no helper counted, outside a foreseen write
    point, and each name a module binds to one at its top (``open_cache_lock = _open_cache_lock``).
    """
    guarded = [sources[module] for module in MODULES]
    views = _helper_view_attributes(guarded)
    switches = {
        **dict.fromkeys(_helper_typed_attributes(guarded, _RUN_TYPES), False),
        **dict.fromkeys(_helper_typed_attributes(guarded, _FORESIGHT_TYPES), True),
    }
    imported = {module: _helper_imported(tree) for module, tree in sources.items()}
    functions = frozenset(
        (module, function)
        for module, tree in sources.items()
        for function in _helper_module_writes(
            _WriteContext(module, imported[module], frozenset(), views, switches), tree
        ).raw
    )
    aliases = frozenset(
        (module, target.id)
        for module, tree in sources.items()
        for statement in tree.body
        if isinstance(statement, ast.Assign)
        and isinstance(statement.value, ast.Name)
        and (module, statement.value.id) in functions
        for target in statement.targets
        if isinstance(target, ast.Name)
    )
    return {
        module: _WriteContext(module, imported[module], functions | aliases, views, switches)
        for module in MODULES
    }


def _helper_unlisted(
    found: Mapping[str, _Reads | _Writes], outside: Mapping[str, Mapping[str, str]]
) -> dict[tuple[str, str], list[_Call]]:
    """Each function's calls the guard holds (reads outside the view, or writes that are not
    foreseen write points), by module and function, where ``outside`` does not name it."""
    return {
        (module, function): calls
        for module, calls_of in found.items()
        for function, calls in calls_of.raw.items()
        if function not in outside.get(module, {})
    }


_NO_READ = "no read outside the view"
_NO_WRITE = "no write outside a foreseen write point"


def _helper_stale(
    found: Mapping[str, _Reads | _Writes], outside: Mapping[str, Mapping[str, str]], none: str
) -> dict[tuple[str, str], str]:
    """What each entry of ``outside`` names that keeps it from fitting, by module and function:
    a module outside ``MODULES``, a function the module does not define, or ``none``, where it
    makes no call the guard holds."""
    stale = dict[tuple[str, str], str]()
    for module, entries in outside.items():
        for function in entries:
            if module not in found:
                stale[module, function] = "not a module of MODULES"
            elif function != "<module>" and function not in found[module].functions:
                stale[module, function] = "no such function"
            elif function not in found[module].raw:
                stale[module, function] = none
    return stale


def _helper_viewing_function(reads: Mapping[str, _Reads]) -> tuple[str, str]:
    """The first function, in the order of ``MODULES`` and then by name, that reads through the
    view, makes no read outside it and is not outside: a decide-path read the guard holds."""
    return next(
        (module, function)
        for module in MODULES
        for function in sorted(reads[module].viewed)
        if function not in reads[module].raw and function not in OUTSIDE.get(module, {})
    )


def _helper_deciding_function(
    reads: Mapping[str, _Reads],
    writes: Mapping[str, _Writes],
    contexts: Mapping[str, _WriteContext],
) -> tuple[str, str]:
    """The first function, in the order of ``MODULES`` and then by name, of a module that imports
    ``storage/cache.py`` as ``cache``, that reads through the view, makes no read outside it and
    no write, and is on neither outside list: a decide-path function the guard holds."""
    return next(
        (module, function)
        for module in MODULES
        if contexts[module].imported.get("cache") == "storage/cache.py"
        for function in sorted(reads[module].viewed)
        if function not in reads[module].raw
        and function not in OUTSIDE.get(module, {})
        and function not in writes[module].raw
        and function not in writes[module].foreseen
        and function not in WRITES_OUTSIDE.get(module, {})
    )


def _helper_switch(writes: Mapping[str, _Writes], *, returns: bool) -> tuple[str, str, int]:
    """The first write switch, in the order of ``MODULES`` and then by function, of a function not
    on ``WRITES_OUTSIDE``, whose other branch than the run's ends in ``return`` or ``raise`` where
    ``returns``: its module, its function, and its place among the function's switches."""
    return next(
        (module, function, index)
        for module in MODULES
        for function, switches in sorted(writes[module].switches.items())
        if function not in WRITES_OUTSIDE.get(module, {})
        for index, switch in enumerate(switches)
        if not returns
        or (switch.other_branch and isinstance(switch.other_branch[-1], ast.Return | ast.Raise))
    )


def _helper_with_switched_write(
    context: _WriteContext,
    function: str,
    index: int,
    where: Literal["run", "other", "after"],
    write: str,
) -> _Writes:
    """The writes of the module of ``context``, parsed from pivot's source, with ``write`` made
    first in the run's or the other branch of the ``index``-th write switch of ``function``, or
    right after it."""
    tree = _helper_parse(context.module)
    switch = _helper_module_writes(context, tree).switches[function][index]
    statement = ast.parse(write).body[0]
    match where:
        case "run":
            switch.run_branch.insert(0, statement)
        case "other":
            switch.other_branch.insert(0, statement)
        case "after":
            switch.block.insert(switch.position + 1, statement)
    return _helper_module_writes(context, tree)


def _helper_added(before: Iterable[_Call], after: Iterable[_Call]) -> list[str]:
    """The callees of ``after`` beyond those of ``before``."""
    added = collections.Counter(found.call for found in after) - collections.Counter(
        found.call for found in before
    )
    return sorted(added.elements())


def _helper_with_call(module: str, function: str, call: str) -> ast.Module:
    """``module``, parsed from pivot's source, with ``function`` making the call ``call`` first."""
    tree = _helper_parse(module)
    functions = _helper_module_reads(tree, frozenset()).functions
    functions[function].body.insert(0, ast.parse(call).body[0])
    return tree


def _helper_lines(found: Mapping[tuple[str, str], object]) -> str:
    """``found``, one ``module: function: value`` line each."""
    return "".join(
        f"\n  {module}: {function}: {value}" for (module, function), value in sorted(found.items())
    )


def _helper_by_reason(
    outside: Mapping[str, Mapping[str, str]], reasons: Iterable[str]
) -> list[str]:
    """One line for each of ``reasons``: the reason, then the functions ``outside`` gives it for,
    by module."""
    lines = list[str]()
    for reason in reasons:
        named = [
            f"`{module}`: "
            + ", ".join(
                f"`{function}`"
                for function, given in sorted(outside.get(module, {}).items())
                if given == reason
            )
            for module in MODULES
            if reason in outside.get(module, {}).values()
        ]
        lines.append(f"- {reason} " + "; ".join(named) + ".")
    return lines


def pr_body() -> str:
    """The module list and both outside lists, as the pull request body prints them: for each
    list, each reason, then the functions it holds, by module."""
    return "\n".join(
        [
            "The guard's modules (`tests/test_decide_path_reads.py`, `MODULES`): "
            + ", ".join(f"`{module}`" for module in MODULES)
            + ".",
            "",
            "Left outside the view, each function with its one reason (`OUTSIDE`):",
            *_helper_by_reason(OUTSIDE, REASONS),
            "",
            "Writes outside a foreseen write point (the branch of a test on a write switch that "
            + "the run alone takes: a foresight that is None, or `RunWrites` given), each "
            + "function with its one reason (`WRITES_OUTSIDE`):",
            *_helper_by_reason(WRITES_OUTSIDE, WRITE_REASONS),
        ]
    )


@pytest.fixture(scope="module")
def trees() -> dict[str, ast.Module]:
    return _helper_trees()


@pytest.fixture(scope="module")
def reads(trees: dict[str, ast.Module]) -> dict[str, _Reads]:
    return _helper_reads(trees)


@pytest.fixture(scope="module")
def sources(trees: dict[str, ast.Module]) -> dict[str, ast.Module]:
    return _helper_sources(trees)


@pytest.fixture(scope="module")
def write_contexts(sources: dict[str, ast.Module]) -> dict[str, _WriteContext]:
    return _helper_write_contexts(sources)


@pytest.fixture(scope="module")
def writes(
    sources: dict[str, ast.Module], write_contexts: dict[str, _WriteContext]
) -> dict[str, _Writes]:
    return {
        module: _helper_module_writes(write_contexts[module], sources[module]) for module in MODULES
    }


def test_decide_path_modules_are_pivot_sources() -> None:
    """``MODULES``, the module list the pull request body prints (``pr_body``), names each module
    once, each a source file of pivot; each entry of either outside list is in one of them, and
    gives one of its reasons (``REASONS``, ``WRITE_REASONS``), each of which some entry gives."""
    assert [module for module in MODULES if not (_SOURCE / module).is_file()] == [], (
        f"MODULES names a module pivot's source ({_SOURCE}) lacks"
    )
    assert len(set(MODULES)) == len(MODULES), f"MODULES names a module twice: {MODULES}"
    assert sorted(set(OUTSIDE) - set(MODULES)) == [], "OUTSIDE names a module outside MODULES"
    given = {reason for entries in OUTSIDE.values() for reason in entries.values()}
    assert sorted(given - set(REASONS)) == [], "an OUTSIDE entry gives a reason outside REASONS"
    assert sorted(set(REASONS) - given) == [], "a reason of REASONS that no OUTSIDE entry gives"
    assert sorted(set(WRITES_OUTSIDE) - set(MODULES)) == [], (
        "WRITES_OUTSIDE names a module outside MODULES"
    )
    written = {reason for entries in WRITES_OUTSIDE.values() for reason in entries.values()}
    assert sorted(written - set(WRITE_REASONS)) == [], (
        "a WRITES_OUTSIDE entry gives a reason outside WRITE_REASONS"
    )
    assert sorted(set(WRITE_REASONS) - written) == [], (
        "a reason of WRITE_REASONS that no WRITES_OUTSIDE entry gives"
    )


def test_every_read_outside_the_view_is_on_the_outside_list(reads: dict[str, _Reads]) -> None:
    """Each read, in a module of ``MODULES``, that is not through the view, by module and
    function, whose function ``OUTSIDE`` does not name: none."""
    unlisted = {
        key: ", ".join(f"line {found.line}: {found.call}" for found in calls)
        for key, calls in _helper_unlisted(reads, OUTSIDE).items()
    }

    assert unlisted == {}, (
        "read through the view (state_dir.View) in these functions, or put the function on "
        + f"OUTSIDE with the reason that fits it: {_helper_lines(unlisted)}"
    )


def test_every_outside_entry_still_reads_outside_the_view(reads: dict[str, _Reads]) -> None:
    """Each entry of ``OUTSIDE`` that names a function that does not exist, or that makes no read
    outside the view: none."""
    stale = _helper_stale(reads, OUTSIDE, _NO_READ)

    assert stale == {}, f"remove these entries from OUTSIDE: {_helper_lines(stale)}"


@pytest.mark.parametrize(
    ("read", "call"),
    [
        pytest.param("os.path.realpath(path)", "os.path.realpath", id="realpath"),
        pytest.param("path.resolve()", "path.resolve", id="resolve"),
        pytest.param("os.walk(path)", "os.walk", id="walk"),
        pytest.param("os.lstat(path)", "os.lstat", id="lstat"),
        pytest.param("open(path)", "open", id="open"),
    ],
)
def test_a_read_outside_the_view_added_to_a_decide_path_function_fails_the_guard(
    trees: dict[str, ast.Module], reads: dict[str, _Reads], read: str, call: str
) -> None:
    """A read outside the view added to a function that reads through the view and is not
    outside: the guard names that function, with that read alone."""
    module, function = _helper_viewing_function(reads)
    attributes = _helper_view_attributes(trees.values())
    changed = {
        **reads,
        module: _helper_module_reads(_helper_with_call(module, function, read), attributes),
    }

    before = _helper_unlisted(reads, OUTSIDE)
    after = _helper_unlisted(changed, OUTSIDE)

    added = {key: [found.call for found in after[key]] for key in after.keys() - before.keys()}
    assert added == {(module, function): [call]}, (
        f"a {call} added to {module}: {function} fails the guard there alone"
    )


def test_a_stale_outside_entry_fails_the_guard(reads: dict[str, _Reads]) -> None:
    """An outside entry for a function the module does not define, and one for a function that
    makes no read outside the view: the guard names both."""
    module, function = _helper_viewing_function(reads)
    outside = {listed: dict(entries) for listed, entries in OUTSIDE.items()}
    outside.setdefault(module, {})[function] = NOT_PREDICTED
    outside[module]["_no_such_function"] = NOT_PREDICTED

    before = _helper_stale(reads, OUTSIDE, _NO_READ)
    after = _helper_stale(reads, outside, _NO_READ)

    assert {key: after[key] for key in after.keys() - before.keys()} == {
        (module, function): _NO_READ,
        (module, "_no_such_function"): "no such function",
    }, "the guard names each outside entry that no longer fits"


def test_every_write_outside_a_foreseen_write_point_is_on_the_outside_list(
    writes: dict[str, _Writes],
) -> None:
    """Each write, in a module of ``MODULES``, that is not a foreseen write point, by module and
    function, whose function ``WRITES_OUTSIDE`` does not name: none."""
    unlisted = {
        key: ", ".join(f"line {found.line}: {found.call}" for found in calls)
        for key, calls in _helper_unlisted(writes, WRITES_OUTSIDE).items()
    }

    assert unlisted == {}, (
        "make these writes in the run's branch of a write switch (settle.StepWrites, "
        + "orphans.RemovalWrites, a foresight that is None), or put the function on "
        + f"WRITES_OUTSIDE with the reason that fits it: {_helper_lines(unlisted)}"
    )


def test_every_write_outside_entry_still_writes_outside_a_foreseen_write_point(
    writes: dict[str, _Writes],
) -> None:
    """Each entry of ``WRITES_OUTSIDE`` that names a function that does not exist, or that makes
    no write outside a foreseen write point: none."""
    stale = _helper_stale(writes, WRITES_OUTSIDE, _NO_WRITE)

    assert stale == {}, f"remove these entries from WRITES_OUTSIDE: {_helper_lines(stale)}"


@pytest.mark.parametrize(
    ("write", "call"),
    [
        pytest.param("os.chmod(path, 0o644)", "os.chmod", id="chmod"),
        pytest.param("os.unlink(path)", "os.unlink", id="unlink"),
        pytest.param("os.utime(path)", "os.utime", id="utime"),
        pytest.param("open(path, 'w')", "open", id="open-for-writing"),
        pytest.param(
            "cache.atomic_write_file(path, print)",
            "cache.atomic_write_file",
            id="atomic_write_file",
        ),
    ],
)
def test_a_write_added_to_a_decide_path_function_fails_the_guard(
    reads: dict[str, _Reads],
    writes: dict[str, _Writes],
    write_contexts: dict[str, _WriteContext],
    write: str,
    call: str,
) -> None:
    """A write added to a function that reads through the view, makes no write and is on neither
    outside list: the guard names that function, with that write alone."""
    module, function = _helper_deciding_function(reads, writes, write_contexts)
    changed = {
        **writes,
        module: _helper_module_writes(
            write_contexts[module], _helper_with_call(module, function, write)
        ),
    }

    before = _helper_unlisted(writes, WRITES_OUTSIDE)
    after = _helper_unlisted(changed, WRITES_OUTSIDE)

    added = {key: [found.call for found in after[key]] for key in after.keys() - before.keys()}
    assert added == {(module, function): [call]}, (
        f"a {call} added to {module}: {function} fails the guard there alone"
    )


@pytest.mark.parametrize(
    ("where", "returns", "expected"),
    [
        pytest.param("run", False, (list[str](), ["os.chmod"]), id="in-the-runs-branch"),
        pytest.param("other", False, (["os.chmod"], list[str]()), id="in-the-other-branch"),
        pytest.param(
            "after",
            True,
            (list[str](), ["os.chmod"]),
            id="after-a-switch-whose-other-branch-returns",
        ),
    ],
)
def test_a_write_is_a_foreseen_write_point_only_where_a_write_switch_gives_it_to_the_run(
    writes: dict[str, _Writes],
    write_contexts: dict[str, _WriteContext],
    where: Literal["run", "other", "after"],
    returns: bool,
    expected: tuple[list[str], list[str]],
) -> None:
    """A write added to a function in the run's branch of a write switch, or after a switch whose
    other branch ends in ``return`` or ``raise``, is a foreseen write point; one added to the
    other branch is not, and the guard names it."""
    module, function, index = _helper_switch(writes, returns=returns)
    changed = _helper_with_switched_write(
        write_contexts[module], function, index, where, "os.chmod(path, 0o644)"
    )

    before = writes[module]
    assert (
        _helper_added(before.raw.get(function, []), changed.raw.get(function, [])),
        _helper_added(before.foreseen.get(function, []), changed.foreseen.get(function, [])),
    ) == expected, (
        f"an os.chmod {where} the write switch of {module}: {function} is foreseen only where "
        + "the run alone reaches it"
    )


def test_a_stale_write_outside_entry_fails_the_guard(
    reads: dict[str, _Reads],
    writes: dict[str, _Writes],
    write_contexts: dict[str, _WriteContext],
) -> None:
    """A write outside entry for a function the module does not define, and one for a function
    that makes no write: the guard names both."""
    module, function = _helper_deciding_function(reads, writes, write_contexts)
    outside = {listed: dict(entries) for listed, entries in WRITES_OUTSIDE.items()}
    outside.setdefault(module, {})[function] = RUN_ONLY
    outside[module]["_no_such_function"] = RUN_ONLY

    before = _helper_stale(writes, WRITES_OUTSIDE, _NO_WRITE)
    after = _helper_stale(writes, outside, _NO_WRITE)

    assert {key: after[key] for key in after.keys() - before.keys()} == {
        (module, function): _NO_WRITE,
        (module, "_no_such_function"): "no such function",
    }, "the guard names each write outside entry that no longer fits"
