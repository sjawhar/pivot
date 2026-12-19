"""The scan behind the decide-path guard (``tests/test_decide_path_reads.py``): each read and
each write a module of pivot makes, found in its source, by the function that makes it.

A read is a call of one of the guard's ``NAMES``, a method of a path, a directory entry or a
module, or the builtin ``open`` (``os.path.realpath(path)``, ``path.is_fifo()``, ``open(path)``), with
``forms``, ``forms_trie`` and ``resolved``, which take a path's resolved form
(``path_forms.forms``). A plain name that the function around it, or a function around that
one, takes as a parameter is the callable passed there, not a read (``resolved`` in
``expansion.source_keys``). ``group`` and ``owner``, which pathlib takes no positional argument
for, are no read where given one, or called on a regex match: a name annotated ``re.Match``, or
bound to a ``match``, ``fullmatch`` or ``search`` result, to the result of a function of pivot
that returns a match, or to the target of a loop over ``finditer`` (``remote/config.py``'s
``match.group(1)``). A read is also:

- each use of the disk where the disk is not the view, at its line, whatever takes it: ``DISK``,
  or a ``Disk()`` made, under any module prefix or imported alias (``d = workspace.DISK``,
  ``view=workspace.Disk()``, ``view if view is not None else workspace.DISK``, a parameter's
  default, which counts in the function that takes it);
- a call that gives None for a required foresight parameter (below) of the function it calls,
  which then takes the run's branch and reads the disk
  (``lock.StageLock(name, stages_dir).read(foresee=None)``);
- a call of a reader: the guard gives the readers (``ReadContext.readers``), so each new caller
  answers for the reader's reason.

A read goes through the view when it is a call on a view (``view.lstat(path)``), or a call that
gives the view as any argument (``state_dir.is_dir(view, path)``,
``listing.read_bytes(path, record, cache_dir, view=view)``), and gives no None for a required
foresight parameter. An expression is a view when it is:

- a name that the function around it, or a function around that one, binds to a view: a parameter
  or a variable annotated with a view type (``View``, ``Foreseen`` or ``Disk``, under any module
  prefix, also in a union with None), the first parameter of a method of a view type (``self``
  in ``workspace.Foreseen``), or a variable assigned a view (each branch of a conditional a view
  or None);
- an attribute, or a subscript by a string, whose name a guarded module declares as a view: a
  class field (a ``NamedTuple``, dataclass or ``TypedDict`` field) or a ``self`` attribute
  annotated with a view type, or a property whose return annotation is one
  (``cache.ForeseenRestores.workspace``, ``settle.Foresight.workspace``,
  ``ownership.ForcedRestore["view"]``);
- a ``Foreseen`` made in place (``workspace.Foreseen.empty()``, ``Foreseen.with_bits(bits)``):
  the view of a walk that removes nothing before the read;
- ``DISK``, or a ``Disk()`` made, only in the view's own module (``storage/workspace.py``).

A read in the run's branch of a write switch (below), or in a function no prediction calls
(``ReadContext.run_alone``), is the run's, which reads the disk itself: the scan holds none
there.

The read scan finds the function a call calls where it can tell: a function or a class of the
module by its name; a module of pivot, or a definition of one, imported at the module's top (an
``if TYPE_CHECKING:`` block included, for annotations) or in a function around the call, by
that import; a method of the class around through ``self`` or ``cls``; and a method of a class
through the class, or through an instance of it: one made in place
(``lock.StageLock(name, stages_dir).read``), one returned by a function whose annotation names
the class (``expansion.stage_lock(...).read``), or a name bound to one (a parameter or variable
annotated with the class, alone or in a union with None, or a variable assigned one made). A
call of a class calls its ``__init__``. The write scan follows less (``WRITE_SCAN``).

Each read and each write is keyed by its module and the qualified name of the function around it
(``StageLock._load``, ``outer.<locals>.inner``; ``<module>`` outside every function); a lambda or
a comprehension counts as the function it is in.

A write is a call that changes a path or takes a lock on one:

- a call of one of ``WRITE_NAMES``, on any receiver (``os.chmod``, ``path.unlink()``,
  ``fcntl.flock``); ``os.link``, ``os.remove``, ``os.replace``, ``os.truncate`` and a ``replace``
  with one argument (``Path.replace``); ``shutil.copy`` and ``shutil.move``;
- an ``open`` for writing: the builtin or ``io.open`` with a mode that holds ``w``, ``a``, ``x``
  or ``+``, a path's ``open`` with such a mode, or ``os.open`` with ``O_WRONLY``, ``O_RDWR``,
  ``O_CREAT``, ``O_TRUNC`` or ``O_APPEND``, where a name its module binds at its top stands for
  the flags it binds (``regular_file._READ_FLAGS``); a mode or flags not written out count as
  writing;
- a call of a write helper: a function of pivot whose body makes a call of any of these kinds
  outside a foreseen write point (``cache.atomic_write_file``, ``removal.clear_path``, and each
  function that calls one of them there), called as ``WRITE_SCAN`` says, or a name its module
  binds to such a function; so a write moved into a function of its own still counts where that
  function is called.

A write through a file or a descriptor already open (``write``, ``os.fdopen``) is the open's. A
call on a view, or with a view as its first argument, is the view's (``view.remove(paths)``).

A write is a foreseen write point where it is in the run's branch of a write switch in its own
function. A write switch is an ``if``, or a conditional expression, that tests whether a
prediction's foresight or the run's writes is None: a parameter with no default, or an attribute
a guarded module declares, annotated ``Foreseen``, ``ForeseenRestores`` or ``ForeseenStores`` (a
foresight) or ``RunWrites`` (the run's writes). Its run's branch is the one taken where the
foresight is None (``if foresee is None:``) or the run's writes are given
(``if self.run is not None:``), and, where the other branch ends in ``return`` or ``raise``, the
rest of the block after the ``if``. A caller that gives a foresight foresees the writes and makes
none (a prediction, or a plan made before the run writes), and a prediction gives one; it gives
no ``RunWrites`` (``settle.StepWrites``, ``orphans.RemovalWrites``,
``cache._ensure_tree_complete``)."""

from __future__ import annotations

import ast
import pathlib
from typing import TYPE_CHECKING, NamedTuple, cast

import pivot

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Iterator, Mapping

SOURCE = pathlib.Path(pivot.__file__).parent
"""Pivot's source, which each module is parsed from."""


VIEW_MODULE = "storage/workspace.py"
"""The view's own module, where ``DISK`` is the view in every function."""

_VIEW_TYPES = frozenset({"View", "Foreseen", "Disk"})

_OS_WRITES = frozenset({"link", "remove", "replace", "truncate"})
"""Names that write as functions of ``os``, where other receivers' (``list.remove``,
``str.replace``) do not; a ``replace`` with one argument is ``Path.replace``."""

_SHUTIL_WRITES = frozenset({"copy", "move"})

_OPEN_WRITE_FLAGS = frozenset({"O_APPEND", "O_CREAT", "O_RDWR", "O_TRUNC", "O_WRONLY"})

_FORESIGHT_TYPES = frozenset({"Foreseen", "ForeseenRestores", "ForeseenStores"})
"""The types of a foresight, which a caller that makes the writes gives as None."""

_RUN_TYPES = frozenset({"RunWrites"})
"""The type of the run's writes, which a prediction gives as None."""

WRITE_SCAN = (
    "The write scan finds a call of a write helper by the function's name in its own module, by "
    + "an imported module or name (imported at the module's top or in the function), and through "
    + "`self` or `cls` in its class; unlike the read scan, it follows no method called on another "
    + "instance or on a class, and no class's `__init__`."
)
"""What the write scan follows a call of a write helper through, as the pull request body says
it."""

_KEYWORD_ONLY_READS = frozenset({"group", "owner"})
"""The reads pathlib takes no positional argument for, whose names other types' methods share
(``re.Match.group``)."""

_MATCH_TYPES = frozenset({"Match"})

_MATCHING = frozenset({"match", "fullmatch", "search"})
"""The functions and methods of ``re`` that give a match."""

type Key = tuple[str, str]
"""A definition of pivot, by module and qualified name."""

type Definition = ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef


class Imports(NamedTuple):
    """What the imports of pivot in a scope bind."""

    modules: Mapping[str, str]
    """Each module, by its path in the ``pivot`` package, under the name the import binds it
    to."""
    names: Mapping[str, Key]
    """Each definition imported by its name (``from pivot.storage.lock import StageLock``), under
    the name the import binds it to."""

    def extended(self, other: Imports) -> Imports:
        """These imports, and ``other``'s over them."""
        return Imports({**self.modules, **other.modules}, {**self.names, **other.names})


class Call(NamedTuple):
    """One read or write: its line, the callee as written, for a call of a reader or a write
    helper that function by module and qualified name, and whether it reads the disk where the
    disk is not the view (``DISK`` used, or None given for a required foresight)."""

    line: int
    call: str
    helper: Key | None = None
    disk: bool = False


class Reads(NamedTuple):
    """One module's reads, by the qualified name of the function around each."""

    raw: dict[str, list[Call]]
    """Each read not through the view."""
    viewed: dict[str, list[Call]]
    """Each read through the view."""
    functions: dict[str, ast.FunctionDef | ast.AsyncFunctionDef]
    """Each function the module defines."""


class ReadContext(NamedTuple):
    """What the reads of the module ``module`` are found by beside its source."""

    module: str
    imports: Imports
    """What the module's imports at its top bind."""
    readers: frozenset[Key] | None
    """Each reader; None for the scan that finds them, where each call of a function the scan
    can tell is kept (``_scan``)."""
    views: frozenset[str]
    """The attribute names declared as a view."""
    disk: bool
    """Whether ``DISK`` is the view in every function: the view's own module."""
    run_alone: frozenset[str]
    """The functions, by qualified name, that no prediction calls, whose reads are the run's."""
    switches: Mapping[str, bool]
    """The attribute names declared as a write switch, as ``WriteContext.switches`` gives
    them."""
    definitions: Mapping[Key, Definition]
    """Each function, method and class of the modules scanned (``definitions``)."""
    names: frozenset[str]
    """The call names the guard counts as path reads."""
    factories: Mapping[Key, Key]
    """Each function whose return annotation names a class, with that class."""


class _Scope(NamedTuple):
    """Where a node of the scan is: the qualified name around it, whether that is a function's,
    the class whose methods ``self`` and ``cls`` reach, the names bound to a view there, the names
    a function around it takes as a parameter, the names bound there to a write switch (as
    ``_WriteScope.switches``), whether the run alone reads there (in the run's branch of a write
    switch, or in a function no prediction calls), what the imports there bind, the names bound
    there to an instance of a class, with the class, and the names bound there to a regex
    match."""

    qualname: str
    in_function: bool
    owner: str | None
    views: frozenset[str]
    parameters: frozenset[str]
    switches: Mapping[str, bool]
    run: bool
    imports: Imports
    instances: Mapping[str, Key]
    matches: frozenset[str]


class Switch(NamedTuple):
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


class Writes(NamedTuple):
    """One module's writes, by the qualified name of the function around each."""

    raw: dict[str, list[Call]]
    """Each write that is not a foreseen write point."""
    foreseen: dict[str, list[Call]]
    """Each write at a foreseen write point."""
    switches: dict[str, list[Switch]]
    """Each write switch."""
    functions: dict[str, ast.FunctionDef | ast.AsyncFunctionDef]
    """Each function the module defines."""


class WriteContext(NamedTuple):
    """What the writes of the module ``module`` are found by beside its source."""

    module: str
    imports: Imports
    """What the module's imports at its top bind."""
    helpers: frozenset[Key] | None
    """Each write helper; None for the scan that finds them, where each call of a function the
    scan can tell is kept (``_write``)."""
    views: frozenset[str]
    """The attribute names declared as a view."""
    switches: Mapping[str, bool]
    """The attribute names declared as a write switch, each with whether the run gives it as None
    (a foresight) or not (the run's writes)."""
    constants: Mapping[str, ast.expr]
    """Each name the module binds at its top, with the expression it binds (the flags of an
    ``os.open``)."""
    names: frozenset[str]
    """The call names the guard counts as writes on any receiver."""


class _WriteScope(NamedTuple):
    """Where a node of the write scan is: the qualified name around it, whether that is a
    function's, the class whose methods ``self`` and ``cls`` reach, the names bound there to a
    view and to a write switch (as ``WriteContext.switches`` gives them), whether it is in the
    run's branch of a write switch, and what the imports there bind."""

    qualname: str
    in_function: bool
    owner: str | None
    views: frozenset[str]
    switches: Mapping[str, bool]
    run: bool
    imports: Imports


class _Callee(NamedTuple):
    """The function a call calls, and whether the call binds its first parameter (a method
    through an instance or ``self``, a class method, or a class's ``__init__``)."""

    key: Key
    bound: bool


def _is_type(annotation: ast.expr | None, types: frozenset[str]) -> bool:
    """Whether ``annotation`` names one of ``types``, alone, in a union, as a string or with type
    arguments (``re.Match[str]``)."""
    match annotation:
        case ast.Constant(value=str(text)):
            return _is_type(ast.parse(text, mode="eval").body, types)
        case ast.BinOp(op=ast.BitOr(), left=left, right=right):
            return _is_type(left, types) or _is_type(right, types)
        case ast.Subscript(value=value):
            return _is_type(value, types)
        case ast.Name(id=name) | ast.Attribute(attr=name):
            return name in types
        case _:
            return False


def _is_disk(node: ast.AST, imports: Imports | None = None) -> bool:
    """Whether ``node`` is ``DISK`` or a ``Disk()`` made, by any module prefix or an imported
    alias."""
    match node:
        case ast.Name(id="DISK") | ast.Attribute(attr="DISK"):
            return True
        case ast.Call(func=ast.Name(id="Disk") | ast.Attribute(attr="Disk")):
            return True
        case ast.Name(id=name) if imports is not None:
            return imports.names.get(name) == (VIEW_MODULE, "DISK")
        case ast.Call(func=ast.Name(id=name)) if imports is not None:
            return imports.names.get(name) == (VIEW_MODULE, "Disk")
        case _:
            return False


def _is_none(node: ast.expr | None) -> bool:
    """Whether ``node`` is the constant None."""
    return isinstance(node, ast.Constant) and node.value is None


def _is_view(node: ast.expr, names: frozenset[str], attributes: frozenset[str], disk: bool) -> bool:
    """Whether ``node`` is a view, where ``names`` are the names bound to one, ``attributes`` the
    attribute names declared as one, and ``disk`` whether ``DISK`` is one there; a ``Foreseen``
    made there (``workspace.Foreseen.empty()``, ``Foreseen.with_bits(bits)``) is one."""
    if _is_disk(node):
        return disk
    match node:
        case ast.Name(id=name):
            return name in names
        case ast.Attribute(attr=attr):
            return attr in attributes
        case ast.Subscript(slice=ast.Constant(value=str(key))):
            return key in attributes
        case ast.Call(
            func=ast.Name(id="Foreseen")
            | ast.Attribute(attr="Foreseen")
            | ast.Attribute(value=ast.Name(id="Foreseen") | ast.Attribute(attr="Foreseen"))
        ):
            return True
        case ast.IfExp(body=body, orelse=orelse):
            branches = [branch for branch in (body, orelse) if not _is_none(branch)]
            return bool(branches) and all(
                _is_view(branch, names, attributes, disk) for branch in branches
            )
        case _:
            return False


def _decorator_name(decorator: ast.expr) -> str | None:
    """The name a decorator is called by (``property``, ``functools.cached_property``)."""
    match decorator:
        case ast.Name(id=name) | ast.Attribute(attr=name):
            return name
        case _:
            return None


def _typed_attributes(trees: Iterable[ast.Module], types: frozenset[str]) -> frozenset[str]:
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
                                if _is_type(annotation, types):
                                    names.add(name)
                            case ast.FunctionDef(name=name, returns=returns):
                                if _is_type(returns, types) and any(
                                    (_decorator_name(decorator) or "").endswith("property")
                                    for decorator in statement.decorator_list
                                ):
                                    names.add(name)
                            case _:
                                pass
                case ast.AnnAssign(
                    target=ast.Attribute(value=ast.Name(id="self"), attr=name),
                    annotation=annotation,
                ):
                    if _is_type(annotation, types):
                        names.add(name)
                case _:
                    pass
    return frozenset(names)


def _switch_attributes(guarded: Iterable[ast.Module]) -> dict[str, bool]:
    """Each attribute name ``guarded`` declares as a write switch, with whether the run gives it
    as None (a foresight) or not (the run's writes)."""
    trees = list(guarded)
    return {
        **dict.fromkeys(_typed_attributes(trees, _RUN_TYPES), False),
        **dict.fromkeys(_typed_attributes(trees, _FORESIGHT_TYPES), True),
    }


def _own_nodes(function: ast.FunctionDef | ast.AsyncFunctionDef) -> Iterator[ast.AST]:
    """Each node of ``function``'s body outside the functions, lambdas and classes in it."""
    stack = list[ast.AST](function.body)
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | ast.Lambda):
            stack.extend(ast.iter_child_nodes(node))


def _parameters(function: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.arg]:
    """Each parameter of ``function``."""
    arguments = function.args
    return [
        *arguments.posonlyargs,
        *arguments.args,
        *arguments.kwonlyargs,
        *(argument for argument in (arguments.vararg, arguments.kwarg) if argument is not None),
    ]


def _required(function: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.arg]:
    """Each parameter of ``function`` with no default, but its ``*`` and ``**`` ones."""
    arguments = function.args
    positional = [*arguments.posonlyargs, *arguments.args]
    return [
        *positional[: len(positional) - len(arguments.defaults)],
        *(
            parameter
            for parameter, default in zip(arguments.kwonlyargs, arguments.kw_defaults, strict=True)
            if default is None
        ),
    ]


def _inner_qualname(qualname: str, in_function: bool, name: str) -> str:
    """The qualified name of ``name`` defined where the qualified name is ``qualname``, a
    function's where ``in_function``."""
    if not qualname:
        return name
    if in_function:
        return f"{qualname}.<locals>.{name}"
    return f"{qualname}.{name}"


def _bound_views(
    function: ast.FunctionDef | ast.AsyncFunctionDef,
    outer: frozenset[str],
    attributes: frozenset[str],
    owner: str | None,
    disk: bool,
) -> frozenset[str]:
    """The names bound to a view inside ``function``, a method of the class ``owner`` where
    given, around which ``outer`` are: its own, the first parameter of a method of a view type
    (``self`` in ``Foreseen``), and those of ``outer`` it does not take as a parameter of another
    type; ``DISK`` is a view there where ``disk``."""
    parameters = _parameters(function)
    names = {
        parameter.arg for parameter in parameters if _is_type(parameter.annotation, _VIEW_TYPES)
    }
    positional = [*function.args.posonlyargs, *function.args.args]
    if owner is not None and owner.rpartition(".")[2] in _VIEW_TYPES and positional:
        names.add(positional[0].arg)
    names.update(outer - {parameter.arg for parameter in parameters})
    assignments = [
        node
        for node in _own_nodes(function)
        if isinstance(node, ast.Assign | ast.AnnAssign | ast.NamedExpr)
    ]
    while True:
        known = frozenset(names)
        for node in assignments:
            match node:
                case ast.AnnAssign(target=ast.Name(id=name), annotation=annotation):
                    if _is_type(annotation, _VIEW_TYPES):
                        names.add(name)
                case ast.Assign(targets=targets, value=value):
                    if _is_view(value, known, attributes, disk):
                        names.update(
                            target.id for target in targets if isinstance(target, ast.Name)
                        )
                case ast.NamedExpr(target=ast.Name(id=name), value=value):
                    if _is_view(value, known, attributes, disk):
                        names.add(name)
                case _:
                    pass
        if len(names) == len(known):
            return known


def _bound_switches(
    function: ast.FunctionDef | ast.AsyncFunctionDef, outer: Mapping[str, bool]
) -> dict[str, bool]:
    """The names bound to a write switch inside ``function``, around which ``outer`` are: each
    parameter with no default annotated with a foresight (True: the run gives it as None) or with
    the run's writes (False), and those of ``outer`` it does not take as a parameter. Every
    caller passes such a parameter itself; one with a default None, or a variable, is None also in
    a prediction that gives no foresight (``stage_files.restore_outputs_to_hashes`` under
    ``decision_inputs.Observer.outputs``)."""
    taken = {parameter.arg for parameter in _parameters(function)}
    switches = {name: given for name, given in outer.items() if name not in taken}
    for parameter in _required(function):
        if _is_type(parameter.annotation, _FORESIGHT_TYPES):
            switches[parameter.arg] = True
        elif _is_type(parameter.annotation, _RUN_TYPES):
            switches[parameter.arg] = False
    return switches


def _module_path(parts: list[str]) -> str | None:
    """The path in the ``pivot`` package of the module ``pivot.<parts>``, where pivot's source
    has one."""
    for candidate in (
        pathlib.PurePosixPath(*parts[:-1], f"{parts[-1]}.py"),
        pathlib.PurePosixPath(*parts, "__init__.py"),
    ):
        if (SOURCE / candidate).is_file():
            return candidate.as_posix()
    return None


def _statement_imports(statement: ast.stmt) -> Imports:
    """What ``statement`` binds, where it imports from pivot."""
    modules = dict[str, str]()
    names = dict[str, Key]()
    match statement:
        case ast.ImportFrom(module=str(package), names=aliases, level=0):
            parts = package.split(".")
            for alias in aliases if parts[0] == "pivot" else []:
                bound = alias.asname or alias.name
                path = _module_path([*parts[1:], alias.name])
                if path is not None:
                    modules[bound] = path
                elif (owner := _module_path(parts[1:])) is not None:
                    names[bound] = (owner, alias.name)
        case ast.Import(names=aliases):
            for alias in aliases:
                parts = alias.name.split(".")
                if parts[0] != "pivot" or len(parts) == 1:
                    continue
                path = _module_path(parts[1:])
                if path is not None:
                    modules[alias.asname or alias.name] = path
        case _:
            pass
    return Imports(modules, names)


def _merged(statements: Iterable[ast.AST]) -> Imports:
    """What the imports of pivot among ``statements`` bind."""
    found = Imports({}, {})
    for statement in statements:
        if isinstance(statement, ast.Import | ast.ImportFrom):
            found = found.extended(_statement_imports(statement))
    return found


def imported(tree: ast.Module) -> Imports:
    """What the imports of pivot at ``tree``'s top bind, those in its ``if`` blocks (``if
    TYPE_CHECKING:``) included."""
    statements = list[ast.stmt]()
    pending = list(tree.body)
    while pending:
        statement = pending.pop(0)
        if isinstance(statement, ast.If):
            pending[:0] = [*statement.body, *statement.orelse]
        else:
            statements.append(statement)
    return _merged(statements)


def _returned_views(
    function: ast.FunctionDef | ast.AsyncFunctionDef,
    module: str,
    imports: Imports,
    known: Mapping[Key, Definition],
) -> frozenset[str]:
    """Names assigned a call whose return annotation is a view, resolved in its defining module."""
    names = set[str]()
    for node in _own_nodes(function):
        match node:
            case ast.Assign(targets=[ast.Name(id=name)], value=ast.Call(func=func)):
                key = _named(func, module, imports)
                target = None if key is None else known.get(key)
                if isinstance(target, ast.FunctionDef | ast.AsyncFunctionDef) and _is_type(
                    target.returns, _VIEW_TYPES
                ):
                    names.add(name)
            case _:
                pass
    return frozenset(names)


def _own_imports(function: ast.FunctionDef | ast.AsyncFunctionDef) -> Imports:
    """What the imports of pivot in ``function``'s own body bind."""
    return _merged(_own_nodes(function))


def _named(node: ast.expr, module: str, imports: Imports) -> Key | None:
    """The definition of pivot that ``node`` names, where the scan can tell: a name of
    ``module`` or imported by its name, or a name of an imported module (``lock.StageLock``)."""
    match node:
        case ast.Name(id=name):
            return imports.names.get(name, (module, name))
        case ast.Attribute(value=receiver, attr=name):
            path = imports.modules.get(ast.unparse(receiver))
            return None if path is None else (path, name)
        case _:
            return None


def _class(
    node: ast.expr, module: str, imports: Imports, definitions: Mapping[Key, Definition]
) -> Key | None:
    """The class ``node`` names, where the scan can tell."""
    key = _named(node, module, imports)
    return key if key is not None and isinstance(definitions.get(key), ast.ClassDef) else None


def _annotated_class(
    annotation: ast.expr | None,
    module: str,
    imports: Imports,
    definitions: Mapping[Key, Definition],
) -> Key | None:
    """The class ``annotation`` names, alone, in a union with None or as a string."""
    match annotation:
        case None:
            return None
        case ast.Constant(value=str(text)):
            return _annotated_class(ast.parse(text, mode="eval").body, module, imports, definitions)
        case ast.BinOp(op=ast.BitOr(), left=left, right=right):
            if _is_none(right):
                return _annotated_class(left, module, imports, definitions)
            if _is_none(left):
                return _annotated_class(right, module, imports, definitions)
            return None
        case _:
            return _class(annotation, module, imports, definitions)


def factory_classes(
    sources: Mapping[str, ast.Module], known: Mapping[Key, Definition]
) -> dict[Key, Key]:
    """Each function of ``sources`` whose return annotation names a class, with that class,
    resolved in the function's own module."""
    imports = {module: imported(tree) for module, tree in sources.items()}
    found = dict[Key, Key]()
    for key, function in known.items():
        if not isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        held = _annotated_class(function.returns, key[0], imports[key[0]], known)
        if held is not None:
            found[key] = held
    return found


def _made_class(
    func: ast.expr,
    module: str,
    imports: Imports,
    known: Mapping[Key, Definition],
    factories: Mapping[Key, Key],
) -> Key | None:
    """The class made by calling ``func``: a constructor or a function whose return annotation
    names a class."""
    made = _class(func, module, imports, known)
    if made is not None:
        return made
    key = _named(func, module, imports)
    return None if key is None else factories.get(key)


def _bound_instances(  # noqa: PLR0913 - the function and its enclosing type context
    function: ast.FunctionDef | ast.AsyncFunctionDef,
    outer: Mapping[str, Key],
    module: str,
    imports: Imports,
    definitions: Mapping[Key, Definition],
    factories: Mapping[Key, Key],
) -> dict[str, Key]:
    """The names bound to an instance of a class inside ``function``, with the class, around which
    ``outer`` are: each parameter or variable annotated with a class, each variable assigned an
    instance made by a constructor or factory, and those of ``outer`` it does not take as a
    parameter."""
    parameters = _parameters(function)
    taken = {parameter.arg for parameter in parameters}
    names = {name: key for name, key in outer.items() if name not in taken}
    for parameter in parameters:
        key = _annotated_class(parameter.annotation, module, imports, definitions)
        if key is not None:
            names[parameter.arg] = key
    for node in _own_nodes(function):
        match node:
            case ast.AnnAssign(target=ast.Name(id=name), annotation=annotation):
                key = _annotated_class(annotation, module, imports, definitions)
            case (
                ast.Assign(targets=[ast.Name(id=name)], value=ast.Call(func=func))
                | ast.NamedExpr(target=ast.Name(id=name), value=ast.Call(func=func))
            ):
                key = _made_class(func, module, imports, definitions, factories)
            case _:
                continue
        if key is not None:
            names[name] = key
    return names


def _gives_match(
    call: ast.expr, module: str, imports: Imports, definitions: Mapping[Key, Definition]
) -> bool:
    """Whether ``call`` gives a regex match: a call of ``match``, ``fullmatch`` or ``search``, or
    of a function of pivot whose return annotation is ``re.Match``."""
    if not isinstance(call, ast.Call):
        return False
    if isinstance(call.func, ast.Attribute) and call.func.attr in _MATCHING:
        return True
    key = _named(call.func, module, imports)
    function = None if key is None else definitions.get(key)
    return isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef) and _is_type(
        function.returns, _MATCH_TYPES
    )


def _is_matches(call: ast.expr) -> bool:
    """Whether ``call`` gives regex matches to loop over (``pattern.finditer(text)``)."""
    return isinstance(call, ast.Call) and _decorator_name(call.func) == "finditer"


def _bound_matches(
    function: ast.FunctionDef | ast.AsyncFunctionDef,
    outer: frozenset[str],
    module: str,
    imports: Imports,
    definitions: Mapping[Key, Definition],
) -> frozenset[str]:
    """The names bound to a regex match inside ``function``, around which ``outer`` are: each
    parameter or variable annotated ``re.Match``, each variable assigned a match
    (``_gives_match``), each target of a loop over ``finditer`` (one of ``zip``'s included), and
    those of ``outer`` it does not take as a parameter."""
    parameters = _parameters(function)
    names = set(outer - {parameter.arg for parameter in parameters})
    names.update(
        parameter.arg for parameter in parameters if _is_type(parameter.annotation, _MATCH_TYPES)
    )
    for node in _own_nodes(function):
        match node:
            case ast.AnnAssign(target=ast.Name(id=name), annotation=annotation):
                if _is_type(annotation, _MATCH_TYPES):
                    names.add(name)
            case (
                ast.Assign(targets=[ast.Name(id=name)], value=value)
                | ast.NamedExpr(target=ast.Name(id=name), value=value)
            ):
                if _gives_match(value, module, imports, definitions):
                    names.add(name)
            case ast.For(target=ast.Name(id=name), iter=iterable):
                if _is_matches(iterable):
                    names.add(name)
            case ast.For(
                target=ast.Tuple(elts=targets), iter=ast.Call(func=ast.Name(id="zip"), args=zipped)
            ):
                names.update(
                    target.id
                    for target, iterable in zip(targets, zipped, strict=False)
                    if isinstance(target, ast.Name) and _is_matches(iterable)
                )
            case _:
                pass
    return frozenset(names)


def _is_match_method(name: str, call: ast.Call, scope: _Scope, context: ReadContext) -> bool:
    """Whether ``call``, of ``name``, one of the reads pathlib takes no positional argument for,
    is a regex match's method: it has a positional argument, or its receiver is a name bound to a
    match or a match made in place."""
    if name not in _KEYWORD_ONLY_READS:
        return False
    receiver = call.func.value if isinstance(call.func, ast.Attribute) else None
    return (
        bool(call.args)
        or (isinstance(receiver, ast.Name) and receiver.id in scope.matches)
        or (
            receiver is not None
            and _gives_match(receiver, context.module, scope.imports, context.definitions)
        )
    )


def _method(key: Key, definitions: Mapping[Key, Definition], *, instance: bool) -> _Callee:
    """The method ``key``, called through an instance where ``instance``, else through its
    class."""
    function = definitions.get(key)
    decorators = (
        {_decorator_name(decorator) for decorator in function.decorator_list}
        if isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef)
        else set[str | None]()
    )
    if "staticmethod" in decorators:
        return _Callee(key, False)
    return _Callee(key, instance or "classmethod" in decorators)


class _Typed(NamedTuple):
    """What the read scan follows a call through beyond a name and ``self``: the names bound to an
    instance of a class, with the class, and each definition of the modules scanned."""

    instances: Mapping[str, Key]
    definitions: Mapping[Key, Definition]
    factories: Mapping[Key, Key]


def _callee(
    receiver: ast.expr | None,
    name: str,
    owner: str | None,
    module: str,
    imports: Imports,
    typed: _Typed | None,
) -> _Callee | None:
    """The function of pivot that a call of ``name`` on ``receiver`` (None for a plain name) calls,
    in ``module`` and in a scope with ``imports`` and the class ``owner`` around, where the scan
    can tell (the module's docstring); through an instance or a class, and a class's
    ``__init__``, only with ``typed``."""
    definitions = dict[Key, Definition]() if typed is None else typed.definitions
    match receiver:
        case None:
            key = imports.names.get(name, (module, name))
        case ast.expr() if ast.unparse(receiver) in imports.modules:
            key = (imports.modules[ast.unparse(receiver)], name)
        case ast.Name(id="self" | "cls") if owner is not None:
            return _method((module, f"{owner}.{name}"), definitions, instance=True)
        case _ if typed is None:
            return None
        case ast.Name(id=bound) if bound in typed.instances:
            held, qualname = typed.instances[bound]
            return _method((held, f"{qualname}.{name}"), definitions, instance=True)
        case ast.Call(func=func):
            made = _made_class(func, module, imports, definitions, typed.factories)
            if made is None:
                return None
            return _method((made[0], f"{made[1]}.{name}"), definitions, instance=True)
        case _:
            held = _class(receiver, module, imports, definitions)
            if held is None:
                return None
            return _method((held[0], f"{held[1]}.{name}"), definitions, instance=False)
    if isinstance(definitions.get(key), ast.ClassDef):
        return _Callee((key[0], f"{key[1]}.__init__"), True)
    return _Callee(key, False)


def _gives_no_foresight(
    call: ast.Call, callee: _Callee, definitions: Mapping[Key, Definition]
) -> bool:
    """Whether ``call``, of ``callee``, gives None for a required foresight parameter of it."""
    function = definitions.get(callee.key)
    if not isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef):
        return False
    foresights = {
        parameter.arg
        for parameter in _required(function)
        if _is_type(parameter.annotation, _FORESIGHT_TYPES)
    }
    if not foresights:
        return False
    given = {keyword.arg: keyword.value for keyword in call.keywords if keyword.arg is not None}
    positional = [*function.args.posonlyargs, *function.args.args][1 if callee.bound else 0 :]
    for parameter, value in zip(positional, call.args, strict=False):
        if isinstance(value, ast.Starred):
            break
        given.setdefault(parameter.arg, value)
    return any(_is_none(given.get(name)) for name in foresights)


def _evaluated_outside(
    node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
) -> list[ast.expr]:
    """The parts of a definition evaluated in the scope around it: its decorators, and a class's
    bases and keywords."""
    if isinstance(node, ast.ClassDef):
        return [*node.decorator_list, *node.bases, *(keyword.value for keyword in node.keywords)]
    return list(node.decorator_list)


def _defaults(function: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.expr]:
    """The defaults of ``function``'s parameters."""
    return [
        *function.args.defaults,
        *(default for default in function.args.kw_defaults if default is not None),
    ]


def _scan(node: ast.AST, scope: _Scope, context: ReadContext, reads: Reads) -> None:
    """Add to ``reads`` each read under ``node``, which is in ``scope`` (the module's
    docstring)."""
    match node:
        case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
            for outer in _evaluated_outside(node):
                _scan(outer, scope, context, reads)
            qualname = _inner_qualname(scope.qualname, scope.in_function, node.name)
            if isinstance(node, ast.ClassDef):
                _scan_block(
                    node.body,
                    scope._replace(qualname=qualname, in_function=False, owner=qualname, run=False),
                    context,
                    reads,
                )
                return
            reads.functions[qualname] = node
            imports = scope.imports.extended(_own_imports(node))
            inner = scope._replace(
                qualname=qualname,
                in_function=True,
                views=_bound_views(
                    node,
                    scope.views
                    | _returned_views(node, context.module, imports, context.definitions),
                    context.views,
                    None if scope.in_function else scope.owner,
                    context.disk,
                ),
                parameters=scope.parameters | {parameter.arg for parameter in _parameters(node)},
                switches=_bound_switches(node, scope.switches),
                run=scope.run or qualname in context.run_alone,
                imports=imports,
                instances=_bound_instances(
                    node,
                    scope.instances,
                    context.module,
                    imports,
                    context.definitions,
                    context.factories,
                ),
                matches=_bound_matches(
                    node, scope.matches, context.module, imports, context.definitions
                ),
            )
            for default in _defaults(node):
                _scan(default, inner, context, reads)
            _scan_block(node.body, inner, context, reads)
            return
        case ast.expr() if not context.disk and _is_disk(node, scope.imports):
            if not scope.run:
                reads.raw.setdefault(scope.qualname or "<module>", []).append(
                    Call(node.lineno, ast.unparse(node), disk=True)
                )
            return
        case ast.Call(
            func=ast.Name(id=name) | ast.Attribute(attr=name) as func, args=args, keywords=keywords
        ):
            if scope.run:
                return
            receiver = func.value if isinstance(func, ast.Attribute) else None
            given = [
                *([] if receiver is None else [receiver]),
                *args,
                *(keyword.value for keyword in keywords),
            ]
            shadowed = receiver is None and name in scope.parameters
            callee = (
                None
                if shadowed
                else _callee(
                    receiver,
                    name,
                    scope.owner,
                    context.module,
                    scope.imports,
                    _Typed(scope.instances, context.definitions, context.factories),
                )
            )
            call: Call | None = None
            if callee is not None and _gives_no_foresight(node, callee, context.definitions):
                call = Call(node.lineno, ast.unparse(func), callee.key, disk=True)
            elif (
                name in context.names
                and not shadowed
                and not _is_match_method(name, node, scope, context)
            ):
                call = Call(node.lineno, ast.unparse(func))
            elif callee is not None and (context.readers is None or callee.key in context.readers):
                call = Call(node.lineno, ast.unparse(func), callee.key)
            if call is not None:
                through_view = not call.disk and any(
                    _is_view(value, scope.views, context.views, context.disk) for value in given
                )
                found = reads.viewed if through_view else reads.raw
                found.setdefault(scope.qualname or "<module>", []).append(call)
        case ast.IfExp(test=test, body=body, orelse=orelse):
            branch = _run_branch(test, scope.switches, context.switches)
            _scan(test, scope, context, reads)
            _scan(body, scope._replace(run=scope.run or branch is True), context, reads)
            _scan(orelse, scope._replace(run=scope.run or branch is False), context, reads)
            return
        case _:
            pass
    for _, value in ast.iter_fields(node):
        if isinstance(value, list) and value and all(isinstance(item, ast.stmt) for item in value):
            _scan_block(cast("list[ast.stmt]", value), scope, context, reads)
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, ast.AST):
                    _scan(item, scope, context, reads)
        elif isinstance(value, ast.AST):
            _scan(value, scope, context, reads)


def _scan_block(block: list[ast.stmt], scope: _Scope, context: ReadContext, reads: Reads) -> None:
    """Add to ``reads`` each read in the statements of ``block``, which is in ``scope``: the run's
    branch of a write switch, and the rest of the block after a switch whose other branch than the
    run's ends in ``return`` or ``raise``, are the run's alone (``_scan_writes_block`` for the
    writes)."""
    run = scope.run
    for statement in block:
        here = scope._replace(run=run)
        if not isinstance(statement, ast.If):
            _scan(statement, here, context, reads)
            continue
        branch = _run_branch(statement.test, here.switches, context.switches)
        _scan(statement.test, here, context, reads)
        _scan_block(statement.body, here._replace(run=run or branch is True), context, reads)
        _scan_block(statement.orelse, here._replace(run=run or branch is False), context, reads)
        other = statement.orelse if branch is True else statement.body
        if branch is not None and other and isinstance(other[-1], ast.Return | ast.Raise):
            run = True


def parse(module: str) -> ast.Module:
    """``module``, by its path in the ``pivot`` package, parsed from pivot's source."""
    return ast.parse((SOURCE / module).read_text(encoding="utf-8"), filename=module)


def definitions(sources: Mapping[str, ast.Module]) -> dict[Key, Definition]:
    """Each function, class and method at the top of a module of ``sources``, and each method of
    a class in a class, by module and qualified name."""
    found = dict[Key, Definition]()
    for module, tree in sources.items():
        pending = [("", statement) for statement in tree.body]
        while pending:
            prefix, node = pending.pop()
            if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                continue
            qualname = f"{prefix}{node.name}"
            found[module, qualname] = node
            if isinstance(node, ast.ClassDef):
                pending.extend((f"{qualname}.", statement) for statement in node.body)
    return found


def sources(trees: Mapping[str, ast.Module]) -> dict[str, ast.Module]:
    """``trees``, each a module by its path in the ``pivot`` package, and each module of pivot
    they import, at their top or in a function, directly or through one another, parsed from
    pivot's source: where the readers and write helpers they call are, and the functions those
    call."""
    found = dict(trees)
    pending = list(trees.values())
    while pending:
        tree = pending.pop()
        imports = imported(tree)
        modules = set(imports.modules.values()) | {owner for owner, _ in imports.names.values()}
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                inner = _own_imports(node)
                modules.update(inner.modules.values())
                modules.update(owner for owner, _ in inner.names.values())
        for module in sorted(modules - found.keys()):
            found[module] = parse(module)
            pending.append(found[module])
    return found


def module_reads(context: ReadContext, tree: ast.Module) -> Reads:
    """The reads of ``tree``, the module of ``context``."""
    reads = Reads(
        dict[str, list[Call]](),
        dict[str, list[Call]](),
        dict[str, ast.FunctionDef | ast.AsyncFunctionDef](),
    )
    scope = _Scope(
        "",
        False,
        None,
        frozenset(),
        frozenset(),
        dict[str, bool](),
        False,
        context.imports,
        dict[str, Key](),
        frozenset(),
    )
    _scan(tree, scope, context, reads)
    return reads


def _reaching(
    calls: Mapping[Key, list[Call]], aliases: Mapping[Key, Key], stops: frozenset[Key]
) -> frozenset[Key]:
    """Each function of ``calls``, but those of ``stops``, that makes a call it holds of no
    function or of the disk (a read or a write itself), or of a function this gives, and each
    name of ``aliases`` bound to one."""
    found = {
        key
        for key, made in calls.items()
        if key not in stops and any(call.helper is None or call.disk for call in made)
    }
    while True:
        known = frozenset(found)
        found.update(alias for alias, target in aliases.items() if target in known)
        found.update(
            key
            for key, made in calls.items()
            if key not in stops and any(call.helper in known for call in made)
        )
        if len(found) == len(known):
            return known


def constants(tree: ast.Module) -> dict[str, ast.expr]:
    """Each name ``tree`` binds at its top, with the expression it binds."""
    return {
        target.id: statement.value
        for statement in tree.body
        if isinstance(statement, ast.Assign)
        for target in statement.targets
        if isinstance(target, ast.Name)
    }


def _aliases(sources: Mapping[str, ast.Module]) -> dict[Key, Key]:
    """Each name a module of ``sources`` binds at its top to another name of it, with that name,
    each by module."""
    return {
        (module, name): (module, value.id)
        for module, tree in sources.items()
        for name, value in constants(tree).items()
        if isinstance(value, ast.Name)
    }


def readers(
    contexts: Mapping[str, ReadContext],
    sources: Mapping[str, ast.Module],
    listed: Collection[Key],
    guarded: Collection[str],
) -> frozenset[Key]:
    """The readers of ``sources``, each module scanned with its context of ``contexts``, which
    gives no readers: in a module of ``guarded``, each function of ``listed`` (one whose reason
    holds only where it is called); in any other module, each function that makes a read outside
    the view, a call of a reader that passes it no view included; and each name a module binds
    to one at its top."""
    calls = {
        (module, function): made
        for module, tree in sources.items()
        for function, made in module_reads(contexts[module], tree).raw.items()
    }
    stops = frozenset(key for key in calls if key[0] in guarded and key not in listed)
    return _reaching(calls, _aliases(sources), stops)


def read_contexts(
    sources: Mapping[str, ast.Module],
    guarded: Collection[str],
    listed: Collection[Key],
    run_alone: Mapping[str, frozenset[str]],
    names: frozenset[str],
) -> dict[str, ReadContext]:
    """What the reads of each module of ``guarded`` are found by, where ``sources`` holds each of
    them and each module of pivot they import, the readers are those ``listed`` gives
    (``readers``), and ``run_alone`` gives the functions of each module that no prediction
    calls."""
    trees = [sources[module] for module in guarded]
    views = _typed_attributes(trees, _VIEW_TYPES)
    switches = _switch_attributes(trees)
    known = definitions(sources)
    factories = factory_classes(sources, known)
    contexts = {
        module: ReadContext(
            module,
            imported(tree),
            None,
            views,
            module == VIEW_MODULE,
            run_alone.get(module, frozenset()),
            switches,
            known,
            names,
            factories,
        )
        for module, tree in sources.items()
    }
    found = readers(contexts, sources, listed, guarded)
    return {module: contexts[module]._replace(readers=found) for module in guarded}


def _keyword(call: ast.Call, name: str) -> ast.expr | None:
    """The value ``call`` passes as the keyword argument ``name``, if any."""
    return next((keyword.value for keyword in call.keywords if keyword.arg == name), None)


def _flag_names(flags: ast.expr | None, constants: Mapping[str, ast.expr]) -> set[str]:
    """Each name and attribute name in ``flags``, where a name its module binds at its top
    (``constants``) stands for the names of the expression it binds."""
    named = set[str]()
    pending = list[ast.expr]() if flags is None else [flags]
    expanded = set[str]()
    while pending:
        for node in ast.walk(pending.pop()):
            match node:
                case ast.Name(id=name) if name in constants:
                    if name not in expanded:
                        expanded.add(name)
                        pending.append(constants[name])
                case ast.Name(id=name) | ast.Attribute(attr=name):
                    named.add(name)
                case _:
                    pass
    return named


def _writes_path(
    call: ast.Call,
    name: str,
    receiver: ast.expr | None,
    constants: Mapping[str, ast.expr],
    names: frozenset[str],
) -> bool:
    """Whether ``call``, of ``name`` on ``receiver`` (None for a plain name), writes a path or
    takes a lock on one by itself, where ``constants`` are the names its module binds at its
    top."""
    module = receiver.id if isinstance(receiver, ast.Name) else None
    if name in names:
        return True
    if name in _OS_WRITES:
        return module == "os" or (name == "replace" and len(call.args) == 1 and not call.keywords)
    if name in _SHUTIL_WRITES:
        return module == "shutil"
    if name != "open":
        return False
    if module == "os":
        flags = call.args[1] if len(call.args) > 1 else _keyword(call, "flags")
        named = _flag_names(flags, constants)
        return bool(named & _OPEN_WRITE_FLAGS) or not any(flag.startswith("O_") for flag in named)
    position = 1 if receiver is None or module == "io" else 0
    mode = call.args[position] if len(call.args) > position else _keyword(call, "mode")
    match mode:
        case None:
            return False
        case ast.Constant(value=str(text)):
            return any(letter in text for letter in "wax+")
        case _:
            return True


def _write(call: ast.Call, scope: _WriteScope, context: WriteContext) -> Call | None:
    """``call``, where it is a write, else None; where ``context`` gives no write helpers, a call
    of each function the scan can tell (``_callee``) counts as one of a write helper."""
    match call.func:
        case ast.Name(id=name):
            receiver = None
        case ast.Attribute(value=value, attr=name):
            receiver = value
        case _:
            return None
    if (receiver is not None and _is_view(receiver, scope.views, context.views, True)) or (
        bool(call.args) and _is_view(call.args[0], scope.views, context.views, True)
    ):
        return None
    if _writes_path(call, name, receiver, context.constants, context.names):
        return Call(call.lineno, ast.unparse(call.func))
    callee = _callee(receiver, name, scope.owner, context.module, scope.imports, None)
    if callee is not None and (context.helpers is None or callee.key in context.helpers):
        return Call(call.lineno, ast.unparse(call.func), callee.key)
    return None


def _run_branch(
    test: ast.expr, names: Mapping[str, bool], attributes: Mapping[str, bool]
) -> bool | None:
    """Which branch of a test the run takes, where the test is a write switch (a name of
    ``names`` or an attribute of ``attributes``, each with whether the run gives it as None):
    True for the body, False for the other; None where ``test`` is not one."""
    match test:
        case ast.Compare(
            left=ast.Name(id=key) | ast.Attribute(attr=key) as left,
            ops=[ast.Is() | ast.IsNot() as op],
            comparators=[ast.Constant(value=None)],
        ):
            known = names if isinstance(left, ast.Name) else attributes
            if key in known:
                return known[key] == isinstance(op, ast.Is)
            return None
        case _:
            return None


def _scan_writes(node: ast.AST, scope: _WriteScope, context: WriteContext, writes: Writes) -> None:
    """Add to ``writes`` each write under ``node``, which is in ``scope``."""
    match node:
        case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
            for outer in [
                *_evaluated_outside(node),
                *([] if isinstance(node, ast.ClassDef) else _defaults(node)),
            ]:
                _scan_writes(outer, scope, context, writes)
            qualname = _inner_qualname(scope.qualname, scope.in_function, node.name)
            if isinstance(node, ast.ClassDef):
                inner = scope._replace(
                    qualname=qualname, in_function=False, owner=qualname, run=False
                )
            else:
                writes.functions[qualname] = node
                inner = scope._replace(
                    qualname=qualname,
                    in_function=True,
                    views=_bound_views(
                        node,
                        scope.views,
                        context.views,
                        None if scope.in_function else scope.owner,
                        True,
                    ),
                    switches=_bound_switches(node, scope.switches),
                    run=False,
                    imports=scope.imports.extended(_own_imports(node)),
                )
            _scan_writes_block(node.body, inner, context, writes)
            return
        case ast.Call():
            call = _write(node, scope, context)
            if call is not None:
                found = writes.foreseen if scope.run else writes.raw
                found.setdefault(scope.qualname or "<module>", []).append(call)
        case ast.IfExp(test=test, body=body, orelse=orelse):
            branch = _run_branch(test, scope.switches, context.switches)
            _scan_writes(test, scope, context, writes)
            _scan_writes(body, scope._replace(run=scope.run or branch is True), context, writes)
            _scan_writes(orelse, scope._replace(run=scope.run or branch is False), context, writes)
            return
        case _:
            pass
    for _, value in ast.iter_fields(node):
        if isinstance(value, list) and value and all(isinstance(item, ast.stmt) for item in value):
            _scan_writes_block(cast("list[ast.stmt]", value), scope, context, writes)
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, ast.AST):
                    _scan_writes(item, scope, context, writes)
        elif isinstance(value, ast.AST):
            _scan_writes(value, scope, context, writes)


def _scan_writes_block(
    block: list[ast.stmt], scope: _WriteScope, context: WriteContext, writes: Writes
) -> None:
    """Add to ``writes`` each write in the statements of ``block``, which is in ``scope``: after a
    write switch whose other branch than the run's ends in ``return`` or ``raise``, the rest of
    ``block`` is in the run's branch."""
    run = scope.run
    for index, statement in enumerate(block):
        here = scope._replace(run=run)
        if not isinstance(statement, ast.If):
            _scan_writes(statement, here, context, writes)
            continue
        branch = _run_branch(statement.test, here.switches, context.switches)
        _scan_writes(statement.test, here, context, writes)
        _scan_writes_block(
            statement.body, here._replace(run=run or branch is True), context, writes
        )
        _scan_writes_block(
            statement.orelse, here._replace(run=run or branch is False), context, writes
        )
        if branch is None:
            continue
        switch = Switch(block, index, statement, branch)
        writes.switches.setdefault(scope.qualname or "<module>", []).append(switch)
        if switch.other_branch and isinstance(switch.other_branch[-1], ast.Return | ast.Raise):
            run = True


def module_writes(context: WriteContext, tree: ast.Module) -> Writes:
    """The writes of ``tree``, the module of ``context``."""
    writes = Writes(
        dict[str, list[Call]](),
        dict[str, list[Call]](),
        dict[str, list[Switch]](),
        dict[str, ast.FunctionDef | ast.AsyncFunctionDef](),
    )
    scope = _WriteScope("", False, None, frozenset(), dict[str, bool](), False, context.imports)
    _scan_writes_block(tree.body, scope, context, writes)
    return writes


def write_helpers(
    contexts: Mapping[str, WriteContext], sources: Mapping[str, ast.Module]
) -> frozenset[Key]:
    """The write helpers of ``sources``, each module scanned with its context of ``contexts``,
    which gives no write helpers: each function whose body makes a write outside a foreseen
    write point, a call of a write helper included, and each name a module binds to one at its
    top (``open_cache_lock = _open_cache_lock``)."""
    calls = {
        (module, function): found
        for module, tree in sources.items()
        for function, found in module_writes(contexts[module], tree).raw.items()
    }
    return _reaching(calls, _aliases(sources), frozenset())


def write_contexts(
    sources: Mapping[str, ast.Module], guarded: Collection[str], names: frozenset[str]
) -> dict[str, WriteContext]:
    """What the writes of each module of ``guarded`` are found by, where ``sources`` holds each
    of them and each module of pivot they import, where the write helpers are
    (``write_helpers``)."""
    trees = [sources[module] for module in guarded]
    views = _typed_attributes(trees, _VIEW_TYPES)
    switches = _switch_attributes(trees)
    contexts = {
        module: WriteContext(module, imported(tree), None, views, switches, constants(tree), names)
        for module, tree in sources.items()
    }
    helpers = write_helpers(contexts, sources)
    return {module: contexts[module]._replace(helpers=helpers) for module in guarded}
