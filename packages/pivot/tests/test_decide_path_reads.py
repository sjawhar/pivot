"""The guard on the reads that decide a stage: in each module whose workspace reads decide a stage
in a prediction (``MODULES``), every read of a path goes through the view (``state_dir.View``:
``workspace.DISK`` in the run, the walk's ``workspace.Foreseen`` in a prediction), or the function
that makes it is on the outside list (``OUTSIDE``) with the one reason (``REASONS``) that fits it.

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

Each read is keyed by its module and the qualified name of the function around it
(``StageLock._load``, ``outer.<locals>.inner``; ``<module>`` outside every function); a lambda or
a comprehension counts as the function it is in. ``pr_body`` prints the module list and the
outside list as the pull request body gives them."""

from __future__ import annotations

import ast
import pathlib
from typing import TYPE_CHECKING, NamedTuple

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
    + "deletes: each removal refuses one that overlaps them or where they resolve "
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

REASONS: tuple[str, ...] = (
    NOT_PREDICTED,
    CACHE_OBJECTS,
    CACHE_TREES,
    START,
    CONTROL_PATHS,
    PAST_VIEW,
    RECORD_END,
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
        "_fstat_staged": CACHE_TREES,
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
        "_open_cache_lock": CACHE_TREES,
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
        "_sweep_cache_temps": CACHE_TREES,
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
    },
    "storage/removal.py": {
        "_Removal.make_writable": PAST_VIEW,
        "_make_writable_and_retry": NOT_PREDICTED,
        "_retried_problem": PAST_VIEW,
        "_rmtree_problem": PAST_VIEW,
        "_unlink_problem": PAST_VIEW,
        "chmod_makes_writable": PAST_VIEW,
        "clear_path": CACHE_TREES,
        "is_real_dir": PAST_VIEW,
        "make_parent_writable": CACHE_TREES,
    },
    "storage/restore.py": {
        "_skipped": NOT_PREDICTED,
    },
}
"""Each function, by module and qualified name, whose reads stay outside the view, with its
reason."""


class _Call(NamedTuple):
    """One read: its line, and the callee as written."""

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


def _helper_is_view_type(annotation: ast.expr | None) -> bool:
    """Whether ``annotation`` names a view type, alone, in a union or as a string."""
    match annotation:
        case ast.Constant(value=str(text)):
            return _helper_is_view_type(ast.parse(text, mode="eval").body)
        case ast.BinOp(op=ast.BitOr(), left=left, right=right):
            return _helper_is_view_type(left) or _helper_is_view_type(right)
        case ast.Name(id=name) | ast.Attribute(attr=name):
            return name in _VIEW_TYPES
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
    names = {"DISK"}
    for tree in trees:
        for node in ast.walk(tree):
            match node:
                case ast.ClassDef(body=body):
                    for statement in body:
                        match statement:
                            case ast.AnnAssign(target=ast.Name(id=name), annotation=annotation):
                                if _helper_is_view_type(annotation):
                                    names.add(name)
                            case ast.FunctionDef(name=name, returns=returns):
                                if _helper_is_view_type(returns) and any(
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
                    if _helper_is_view_type(annotation):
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


def _helper_bound_views(
    function: ast.FunctionDef | ast.AsyncFunctionDef,
    outer: frozenset[str],
    attributes: frozenset[str],
) -> frozenset[str]:
    """The names bound to a view inside ``function``, around which ``outer`` are: its own, and
    those of ``outer`` it does not take as a parameter of another type."""
    arguments = function.args
    parameters = [
        *arguments.posonlyargs,
        *arguments.args,
        *arguments.kwonlyargs,
        *(argument for argument in (arguments.vararg, arguments.kwarg) if argument is not None),
    ]
    names = {
        parameter.arg for parameter in parameters if _helper_is_view_type(parameter.annotation)
    }
    names.update(outer - {parameter.arg for parameter in parameters})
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
                    if _helper_is_view_type(annotation):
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
            if not scope.qualname:
                qualname = node.name
            elif scope.in_function:
                qualname = f"{scope.qualname}.<locals>.{node.name}"
            else:
                qualname = f"{scope.qualname}.{node.name}"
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


def _helper_trees() -> dict[str, ast.Module]:
    """Each module of ``MODULES``, parsed from pivot's source."""
    return {
        module: ast.parse((_SOURCE / module).read_text(encoding="utf-8"), filename=module)
        for module in MODULES
    }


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


def _helper_unlisted(
    reads: Mapping[str, _Reads], outside: Mapping[str, Mapping[str, str]]
) -> dict[tuple[str, str], list[_Call]]:
    """Each function's reads outside the view, by module and function, where ``outside`` does not
    name it."""
    return {
        (module, function): calls
        for module, found in reads.items()
        for function, calls in found.raw.items()
        if function not in outside.get(module, {})
    }


def _helper_stale(
    reads: Mapping[str, _Reads], outside: Mapping[str, Mapping[str, str]]
) -> dict[tuple[str, str], str]:
    """What each entry of ``outside`` names that keeps it from fitting, by module and function:
    a module outside ``MODULES``, a function the module does not define, or one that makes no
    read outside the view."""
    stale = dict[tuple[str, str], str]()
    for module, entries in outside.items():
        for function in entries:
            if module not in reads:
                stale[module, function] = "not a module of MODULES"
            elif function != "<module>" and function not in reads[module].functions:
                stale[module, function] = "no such function"
            elif function not in reads[module].raw:
                stale[module, function] = "no read outside the view"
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


def _helper_with_read(module: str, function: str, read: str) -> ast.Module:
    """``module``, parsed from pivot's source, with ``function`` making the read ``read`` first."""
    tree = ast.parse((_SOURCE / module).read_text(encoding="utf-8"), filename=module)
    functions = _helper_module_reads(tree, frozenset()).functions
    functions[function].body.insert(0, ast.parse(read).body[0])
    return tree


def _helper_lines(found: Mapping[tuple[str, str], object]) -> str:
    """``found``, one ``module: function: value`` line each."""
    return "".join(
        f"\n  {module}: {function}: {value}" for (module, function), value in sorted(found.items())
    )


def pr_body() -> str:
    """The module list and the outside list, as the pull request body prints them: each reason,
    then the functions it holds, by module."""
    lines = [
        "The guard's modules (`tests/test_decide_path_reads.py`, `MODULES`): "
        + ", ".join(f"`{module}`" for module in MODULES)
        + ".",
        "",
        "Left outside the view, each function with its one reason (`OUTSIDE`):",
    ]
    for reason in REASONS:
        named = [
            f"`{module}`: "
            + ", ".join(
                f"`{function}`"
                for function, given in sorted(OUTSIDE.get(module, {}).items())
                if given == reason
            )
            for module in MODULES
            if reason in OUTSIDE.get(module, {}).values()
        ]
        lines.append(f"- {reason} " + "; ".join(named) + ".")
    return "\n".join(lines)


@pytest.fixture(scope="module")
def trees() -> dict[str, ast.Module]:
    return _helper_trees()


@pytest.fixture(scope="module")
def reads(trees: dict[str, ast.Module]) -> dict[str, _Reads]:
    return _helper_reads(trees)


def test_decide_path_modules_are_pivot_sources() -> None:
    """``MODULES``, the module list the pull request body prints (``pr_body``), names each module
    once, each a source file of pivot; each outside entry is in one of them, and gives one of
    ``REASONS``, each of which some entry gives."""
    assert [module for module in MODULES if not (_SOURCE / module).is_file()] == [], (
        f"MODULES names a module pivot's source ({_SOURCE}) lacks"
    )
    assert len(set(MODULES)) == len(MODULES), f"MODULES names a module twice: {MODULES}"
    assert sorted(set(OUTSIDE) - set(MODULES)) == [], "OUTSIDE names a module outside MODULES"
    given = {reason for entries in OUTSIDE.values() for reason in entries.values()}
    assert sorted(given - set(REASONS)) == [], "an OUTSIDE entry gives a reason outside REASONS"
    assert sorted(set(REASONS) - given) == [], "a reason of REASONS that no OUTSIDE entry gives"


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
    stale = _helper_stale(reads, OUTSIDE)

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
        module: _helper_module_reads(_helper_with_read(module, function, read), attributes),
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

    before = _helper_stale(reads, OUTSIDE)
    after = _helper_stale(reads, outside)

    assert {key: after[key] for key in after.keys() - before.keys()} == {
        (module, function): "no read outside the view",
        (module, "_no_such_function"): "no such function",
    }, "the guard names each outside entry that no longer fits"
