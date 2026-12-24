"""What the decide-path scans (``tests/decide_path_scan.py``) resolve a module's source by, and the
one walk both scans make of it.

The scans find the function a call calls where they can tell: a function or a class of the
module by its name; a module of pivot, or a definition of one, imported at the module's top (an
``if TYPE_CHECKING:`` block included, for annotations) or in a function around the call, by that
import; a method of the class around through ``self`` or ``cls``; and a method of a class
through the class, or through an instance of it: one made in place
(``lock.StageLock(name, stages_dir).read``), one returned by a function or a method whose
annotation names the class (``expansion.stage_lock(...).read``, ``self.resolution(path).path``),
or a name bound to one (a parameter or variable annotated with the class, alone or in a union
with None, a variable assigned one made or returned, a value taken from a mapping whose values a
class around it declares of the class: ``held = evidence.defaults.get(key)``, a loop over
``evidence.defaults.values()``, an element of a variable assigned a literal container or a
comprehension of instances of one class, or the target of a loop or a comprehension over one). A
call of a class calls its ``__init__``.

An expression is a view when it is:

- a name that the function around it, or a function around that one, binds to a view: a parameter
  or a variable annotated with a view type (``view_classes``: a protocol a read goes through,
  ``state_dir.View`` or the shared import overlay's backend ``restored_load.Backend``, or a class
  the guard names as implementing one (``VIEW_CLASSES``: ``workspace.Foreseen``, ``disk.Disk``,
  ``view_finder.ViewBackend``, ``restored_records.RecordsBackend``); under any
  module prefix, also in a union with None), the first parameter of a method of a view type
  (``self`` in ``workspace.Foreseen``, ``restored_records.RecordsBackend``), or a variable
  assigned a view (each branch of a conditional a view or None);
- a call of a function of pivot whose return annotation is a view (``fingerprint.scope_view()``,
  ``lock.view_of(foresee)``), or of a method of a view that returns one
  (``foreseen.workspace.trial()``);
- an attribute, or a subscript by a string, of a receiver whose class the scan can tell (``self``
  or ``cls``, a name bound to an instance, an instance made in place, or an attribute of one of
  these that its class declares with a class), where that class, or a base of it, declares the
  name as a view: a class field (a ``NamedTuple``, dataclass or ``TypedDict`` field), a ``self``
  attribute annotated with a view type or assigned a parameter annotated with one, or a property
  whose return annotation is one (``cache.ForeseenRestores.workspace``,
  ``settle.Foresight.workspace``, ``ownership.ForcedRestore["view"]``); the same name on a
  receiver of another class, or of no class the scan can tell, is no view;
- a ``Foreseen`` made in place (``workspace.Foreseen.empty()``, ``Foreseen.with_bits(bits)``):
  the view of a walk that removes nothing before the read (an empty one is also a read of the
  disk as it stands before the run where it is made, ``decide_path_scan``);
- ``DISK``, or a ``Disk()`` made, where the scan says the disk is the view.

Both scans walk a module the same way (``walk``): a class's body and each function's in a scope
of their own, a function's defaults in its scope, and each branch of a write switch (an ``if``,
or a conditional expression, that tests whether a foresight or the run's writes is None: a
parameter, or an attribute its receiver's class sets itself and never to None,
``switch_attributes``) with whether the run alone takes it; after a switch whose other branch
than the run's ends in ``return`` or ``raise``, the rest of the block is the run's alone."""

from __future__ import annotations

import ast
import collections
import functools
import pathlib
from typing import TYPE_CHECKING, NamedTuple, Protocol, cast

import pivot

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping, Sequence

SOURCE = pathlib.Path(pivot.__file__).parent
"""Pivot's source, which each module is parsed from."""

VIEW_PROTOCOLS: tuple[tuple[str, str], ...] = (
    ("state_dir.py", "View"),
    ("restored_load.py", "Backend"),
)
"""The protocols a read goes through, by module and name: the view (``state_dir.View``) and the
shared import overlay's backend (``restored_load.Backend``), which the overlay reads through. A
view type is one of them, or a class ``VIEW_CLASSES`` names (``view_classes``)."""

VIEW_CLASSES = frozenset(
    {
        ("restored_records.py", "RecordsBackend"),
        ("storage/disk.py", "Disk"),
        ("storage/workspace.py", "Foreseen"),
        ("view_finder.py", "ViewBackend"),
    }
)
"""The classes that implement a protocol of ``VIEW_PROTOCOLS``, by module and name: the run's
view (``disk.Disk``) and the prediction's (``workspace.Foreseen``) of ``state_dir.View``, and
the backends of ``restored_load.Backend`` over a prediction's view
(``view_finder.ViewBackend``) and over a child's records (``restored_records.RecordsBackend``).
Named, not derived, so that a class that comes to define every method of a protocol is no view
type, and no read through it passes; the guard holds this to ``implementing_classes``."""


VIEW_MODULES = frozenset({"storage/disk.py", "storage/workspace.py"})
"""The view's own modules, where ``DISK`` is the view in every function: the run's view's
(``disk.Disk``) and the prediction's (``workspace.Foreseen``). Named, not derived, so that a class
of another module that defines every method of the view's protocol does not exempt that module;
the guard holds this to ``view_modules`` of its modules."""


def view_modules(sources: Mapping[str, ast.Module]) -> frozenset[str]:
    """The modules among ``sources`` that define a class with every method the view's protocol
    (``state_dir.View``) declares: the view's own modules (``VIEW_MODULES``), where no other
    module defines such a class."""
    module, name = VIEW_PROTOCOLS[0]
    protocol = next(
        node
        for node in (sources.get(module) or parse(module)).body
        if isinstance(node, ast.ClassDef) and node.name == name
    )
    declared = _method_names(protocol)
    return frozenset(
        place
        for place, tree in sources.items()
        if any(
            isinstance(node, ast.ClassDef)
            and (place, node.name) not in VIEW_PROTOCOLS
            and declared <= _method_names(node)
            for node in tree.body
        )
    )


def _method_names(node: ast.ClassDef) -> frozenset[str]:
    """The names of the methods ``node`` defines in its body."""
    return frozenset(
        method.name
        for method in node.body
        if isinstance(method, ast.FunctionDef | ast.AsyncFunctionDef)
    )


FORESIGHT_TYPES = frozenset({"Foreseen", "ForeseenRestores", "ForeseenStores", "Foresight"})
"""The types of a foresight, which a caller that makes the writes gives as None: the walk's view,
its foreseen restores and stores, and what a prediction's steps and removals read beside the disk
(``settle.Foresight``)."""

CARRIER_TYPES = frozenset({"ForeseenStores", "Foresight"})
"""The foresights their holder reads the workspace through (``lock.view_of``,
``settle.StepWrites.view``, ``orphans.RemovalWrites.view``: its view, the disk where it is None),
which a read given one is given the view by."""


def downloads_types(settle: ast.Module | None = None) -> frozenset[str]:
    """The names of the types of what the run's downloads publish, read from the walk's state
    (``settle.Foresight`` in ``settle``, else ``executor/settle.py`` from pivot's source): each
    field's class that is no foresight (``FORESIGHT_TYPES``), ``cache.Published``."""
    tree = (
        ast.parse((SOURCE / "executor/settle.py").read_text(encoding="utf-8"))
        if settle is None
        else settle
    )
    record = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Foresight"
    )
    return frozenset(
        name
        for statement in record.body
        if isinstance(statement, ast.AnnAssign)
        and isinstance(statement.annotation, ast.Name | ast.Attribute)
        and (
            name := statement.annotation.id
            if isinstance(statement.annotation, ast.Name)
            else statement.annotation.attr
        )
        not in FORESIGHT_TYPES
    )


DOWNLOADS_TYPES = downloads_types()
"""The type of what the run's downloads publish (``cache.Published``), which a prediction's reads
of the cache are given beside a foresight: a None given for it, or one made anew, reads the cache
as it stands before the run. Read from the walk's state (``downloads_types``)."""

STATE_TYPES = FORESIGHT_TYPES | DOWNLOADS_TYPES
"""The types of a walk's state a prediction's reads are given: each foresight, and what the run's
downloads publish. None takes a default (``decide_path_scan.foresight_defaults``), so each
caller gives one, a None among them where it gives it."""

RUN_TYPES = frozenset({"RunWrites"})
"""The type of the run's writes, which a prediction gives as None and never makes."""

type Key = tuple[str, str]
"""A definition of pivot, by module and qualified name."""

type Definition = ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef

type Function = ast.FunctionDef | ast.AsyncFunctionDef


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
    helper that function by module and qualified name, whether it takes the run's side where a
    prediction foresees (a read of the disk where the disk is not the view: ``DISK`` used, or None
    given for a required foresight; a write that makes the run's writes, ``RunWrites(...)``), and,
    for a call, the call as written with its arguments, or, for a use of the disk, where it
    stands."""

    line: int
    call: str
    helper: Key | None = None
    disk: bool = False
    written: str | None = None

    @property
    def key(self) -> str:
        """What the guard's outside list keys this read by: the call as written with its
        arguments, a use of the disk with where it stands (``disk.DISK in
        listing.read(path, view=disk.DISK)``, ``view=disk.DISK``), or, for a reader
        named as a value or a default that names a read, the expression itself."""
        return self.call if self.written is None else self.written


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


class Classes(NamedTuple):
    """What the classes of the modules scanned declare."""

    fields: Mapping[Key, Mapping[str, Key]]
    """Each class's attributes declared with a class, with that class."""
    views: Mapping[Key, frozenset[str]]
    """Each class's attributes declared as a view."""
    carriers: Mapping[Key, frozenset[str]]
    """Each class's attributes declared with a foresight its holder reads the workspace through
    (``CARRIER_TYPES``) alone, never None (``status._Walk.foresight: settle.Foresight``)."""
    bases: Mapping[Key, tuple[Key, ...]]
    """Each class's bases the scan can tell."""
    values: Mapping[Key, Mapping[str, Key]]
    """Each class's attributes declared as a mapping whose values are of a class (``dict[int,
    _ExpectedDefaults]``), with that class."""
    view_classes: frozenset[Key]
    """Each view type of the modules scanned (``view_classes``)."""
    view_types: frozenset[str]
    """The names a view type is annotated by: those of ``view_classes`` and ``VIEW_PROTOCOLS``."""


class Resolution(NamedTuple):
    """What a scan of the module ``module`` resolves its names and types by."""

    module: str
    imports: Imports
    """What the module's imports at its top bind."""
    definitions: Mapping[Key, Definition]
    """Each function, method and class of the modules scanned (``definitions``)."""
    factories: Mapping[Key, Key]
    """Each function whose return annotation names a class, with that class."""
    classes: Classes
    switches: Mapping[Key, Mapping[str, bool]]
    """The attributes each class of a guarded module sets itself as a write switch
    (``switch_attributes``), by class, each with whether the run gives it as None (a foresight)
    or not (the run's writes)."""


class Scope(NamedTuple):
    """Where a node of a scan is: the qualified name around it, whether that is a function's, the
    class whose methods ``self`` and ``cls`` reach, the names bound there to a view and the
    parameters bound there to a write switch (``_bound_switches``), whether the run alone takes
    it (in the run's branch of a write switch, or, for the reads, in a function no prediction
    calls), what the imports there bind, the names bound there to an instance of a class, with
    the class; and, for the reads, the names a function or a lambda around it takes as a
    parameter, those bound to a regex match, those each binding of which can be None, those its
    module binds at its top to an expression that holds the disk, and the parameters that hold a
    foresight a read is given the view by (``CARRIER_TYPES``), but where their function binds
    them anew."""

    qualname: str
    in_function: bool
    owner: str | None
    views: frozenset[str]
    switches: Mapping[str, bool]
    run: bool
    imports: Imports
    instances: Mapping[str, Key]
    parameters: frozenset[str]
    matches: frozenset[str]
    nones: frozenset[str]
    disk_names: frozenset[str]
    carriers: frozenset[str]


def module_scope(imports: Imports) -> Scope:
    """The scope of a module's top, where ``imports`` bind."""
    return Scope(
        "",
        False,
        None,
        frozenset(),
        {},
        False,
        imports,
        {},
        frozenset(),
        frozenset(),
        frozenset(),
        frozenset(),
        frozenset(),
    )


class Callee(NamedTuple):
    """The function a call calls, and whether the call binds its first parameter (a method
    through an instance or ``self``, a class method, or a class's ``__init__``)."""

    key: Key
    bound: bool


class Visitor(Protocol):
    """What a scan does where ``walk`` takes it."""

    @property
    def resolution(self) -> Resolution:
        """What the scan resolves the module's names and types by."""
        ...

    def enter(self, function: Function, qualname: str, scope: Scope) -> Scope:
        """The scope of ``function``'s body, named ``qualname``, defined in ``scope``."""
        ...

    def enter_class(self, node: ast.ClassDef, scope: Scope) -> Scope:
        """The scope of the class ``node``'s body, from ``scope``, the one ``walk`` makes for it
        (the class's own qualified name, where ``self`` and ``cls`` reach its methods)."""
        ...

    def visit(self, node: ast.AST, scope: Scope) -> bool:
        """Note ``node``, in ``scope``; whether the walk leaves the nodes under it."""
        ...

    def switched(self, switch: Switch, scope: Scope) -> None:
        """Note ``switch``, a write switch in ``scope``."""
        ...


def is_type(annotation: ast.expr | None, types: frozenset[str]) -> bool:
    """Whether ``annotation`` names one of ``types``, alone, in a union, as a string or with type
    arguments (``re.Match[str]``)."""
    match annotation:
        case ast.Constant(value=str(text)):
            return is_type(ast.parse(text, mode="eval").body, types)
        case ast.BinOp(op=ast.BitOr(), left=left, right=right):
            return is_type(left, types) or is_type(right, types)
        case ast.Subscript(value=value):
            return is_type(value, types)
        case ast.Name(id=name) | ast.Attribute(attr=name):
            return name in types
        case _:
            return False


def _is_alone(annotation: ast.expr | None, types: frozenset[str]) -> bool:
    """Whether ``annotation`` names one of ``types`` in no union, so never None (``is_type``)."""
    match annotation:
        case ast.Constant(value=str(text)):
            return _is_alone(ast.parse(text, mode="eval").body, types)
        case ast.BinOp():
            return False
        case _:
            return is_type(annotation, types)


def is_disk(node: ast.AST, imports: Imports | None = None) -> bool:
    """Whether ``node`` is ``DISK`` or a ``Disk()`` made, by any module prefix or an imported
    alias."""
    match node:
        case ast.Name(id="DISK") | ast.Attribute(attr="DISK"):
            return True
        case ast.Call(func=ast.Name(id="Disk") | ast.Attribute(attr="Disk")):
            return True
        case ast.Name(id=name) if imports is not None:
            return imports.names.get(name, ("", ""))[1] == "DISK"
        case ast.Call(func=ast.Name(id=name)) if imports is not None:
            return imports.names.get(name, ("", ""))[1] == "Disk"
        case _:
            return False


def is_none(node: ast.expr | None) -> bool:
    """Whether ``node`` is the constant None."""
    return isinstance(node, ast.Constant) and node.value is None


def can_be_none(value: ast.expr | None, nones: frozenset[str]) -> bool:
    """Whether ``value`` can be None: the constant, a name of ``nones`` (each binding of which can
    be), a conditional either branch of which can be (``None if d else d``), an ``and`` any of
    whose values can be, or an ``or`` whose last value can be."""
    match value:
        case ast.IfExp(body=body, orelse=orelse):
            return can_be_none(body, nones) or can_be_none(orelse, nones)
        case ast.BoolOp(op=ast.And(), values=values):
            return any(can_be_none(part, nones) for part in values)
        case ast.BoolOp(op=ast.Or(), values=[*_, last]):
            return can_be_none(last, nones)
        case ast.Name(id=name):
            return name in nones
        case _:
            return is_none(value)


def decorator_name(decorator: ast.expr) -> str | None:
    """The name a decorator is called by (``property``, ``functools.cached_property``)."""
    match decorator:
        case ast.Name(id=name) | ast.Attribute(attr=name):
            return name
        case _:
            return None


def _is_property(function: Function) -> bool:
    """Whether ``function`` is a property (``property``, ``functools.cached_property``)."""
    return any(
        (decorator_name(decorator) or "").endswith("property")
        for decorator in function.decorator_list
    )


def _set_attributes(node: ast.ClassDef) -> Iterator[tuple[str, ast.expr | None]]:
    """Each attribute class ``node`` sets itself, with its annotation: a ``self`` attribute
    annotated in a method, and a property, with its return annotation."""
    for statement in node.body:
        if not isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        if _is_property(statement):
            yield statement.name, statement.returns
            continue
        positional = [*statement.args.posonlyargs, *statement.args.args]
        if not positional:
            continue
        for inner in own_nodes(statement):
            match inner:
                case ast.AnnAssign(
                    target=ast.Attribute(value=ast.Name(id=bound), attr=name),
                    annotation=annotation,
                ) if bound == positional[0].arg:
                    yield name, annotation
                case _:
                    pass


def _set_none(node: ast.ClassDef) -> frozenset[str]:
    """Each ``self`` attribute a method of class ``node`` sets to a value that can be None
    (``can_be_none``): ``self.foresee: ForeseenStores | None = None``, filled at a prediction's
    first need."""
    found = set[str]()
    for statement in node.body:
        if not isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        positional = [*statement.args.posonlyargs, *statement.args.args]
        if not positional:
            continue
        bound = positional[0].arg
        for inner in own_nodes(statement):
            match inner:
                case ast.Assign(targets=targets, value=value) if can_be_none(value, frozenset()):
                    found.update(
                        target.attr
                        for target in targets
                        if isinstance(target, ast.Attribute)
                        and isinstance(target.value, ast.Name)
                        and target.value.id == bound
                    )
                case ast.AnnAssign(
                    target=ast.Attribute(value=ast.Name(id=name), attr=attribute),
                    value=ast.expr() as value,
                ) if name == bound and can_be_none(value, frozenset()):
                    found.add(attribute)
                case _:
                    pass
    return frozenset(found)


def switch_attributes(guarded: Mapping[str, ast.Module]) -> dict[Key, dict[str, bool]]:
    """Each attribute a class of ``guarded`` sets itself (``_set_attributes``) annotated with a
    foresight (True: the run gives it as None) or the run's writes (False), by class: a write
    switch where its receiver is of that class or one derived from it. A field the class's body
    declares (a ``NamedTuple``'s, a dataclass's) is none: whoever makes the record fills it, a
    prediction among them (``status._WalkInputs.foresight``, which ``walk_run_cache`` gives as
    None), or the class fills it later (``_Planning.foresight``, at a prediction's first need);
    nor is an attribute a method of the class sets to None itself (``_set_none``), which it can
    fill at a prediction's first need too. A foresight attribute set from a parameter with a None
    default (``settle.StepWrites.foresight``) is one: each maker that leaves the parameter out
    answers for that None where it makes the holder (``decide_path_scan``'s ``foresight=None``)."""
    found = dict[Key, dict[str, bool]]()
    for key, node in definitions(guarded).items():
        if not isinstance(node, ast.ClassDef):
            continue
        lazy = _set_none(node)
        switches = dict[str, bool]()
        for name, annotation in _set_attributes(node):
            if name in lazy:
                continue
            if is_type(annotation, FORESIGHT_TYPES):
                switches[name] = True
            elif is_type(annotation, RUN_TYPES):
                switches[name] = False
        if switches:
            found[key] = switches
    return found


def own_nodes(function: Function) -> Iterator[ast.AST]:
    """Each node of ``function``'s body outside the bodies of the functions, lambdas and classes
    in it, each one's parts that run where it stands (``_parts_run_where_defined``: a decorator,
    a default, a class's base) included."""
    stack = list[ast.AST](function.body)
    while stack:
        node = stack.pop()
        yield node
        stack.extend(_parts_run_here(node))


def parameters(function: Function | ast.Lambda) -> list[ast.arg]:
    """Each parameter of ``function``, a function or a lambda."""
    arguments = function.args
    return [
        *arguments.posonlyargs,
        *arguments.args,
        *arguments.kwonlyargs,
        *(argument for argument in (arguments.vararg, arguments.kwarg) if argument is not None),
    ]


def required(function: Function) -> list[ast.arg]:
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


def _bound_switches(
    function: Function, outer: Mapping[str, bool], nodes: Sequence[ast.AST]
) -> dict[str, bool]:
    """The names bound to a write switch inside ``function``, whose own nodes are ``nodes``,
    around which ``outer`` are: each parameter with no default annotated with a walk's state
    (``STATE_TYPES``: a foresight, or what the run's downloads publish; True: the run gives it as
    None) or with the run's writes (False), and those of ``outer`` it does not take as a
    parameter, but none the function binds anew (``foresee = stores(file)``), whose None is no
    longer what a caller gave. Every caller passes such a parameter itself, a None counted where
    it is given; one with a default None, or a variable, is None also in a prediction that gives
    no foresight (``stage_files.restore_outputs_to_hashes`` under
    ``decision_inputs.Observer.outputs``)."""
    taken = {parameter.arg for parameter in parameters(function)}
    switches = {name: given for name, given in outer.items() if name not in taken}
    for parameter in required(function):
        if is_type(parameter.annotation, STATE_TYPES):
            switches[parameter.arg] = True
        elif is_type(parameter.annotation, RUN_TYPES):
            switches[parameter.arg] = False
    rebound = {
        node.id for node in nodes if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
    } | {
        node.name
        for node in nodes
        if isinstance(node, ast.MatchAs | ast.ExceptHandler) and node.name is not None
    }
    return {name: given for name, given in switches.items() if name not in rebound}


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


def own_imports(function: Function) -> Imports:
    """What the imports of pivot in ``function``'s own body bind."""
    return _merged(own_nodes(function))


def named(node: ast.expr, module: str, imports: Imports) -> Key | None:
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
    key = named(node, module, imports)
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
            if is_none(right):
                return _annotated_class(left, module, imports, definitions)
            if is_none(left):
                return _annotated_class(right, module, imports, definitions)
            return None
        case _:
            return _class(annotation, module, imports, definitions)


_MAPPINGS = frozenset({"dict", "Mapping", "MutableMapping"})


def _mapped_class(
    annotation: ast.expr | None,
    module: str,
    imports: Imports,
    definitions: Mapping[Key, Definition],
) -> Key | None:
    """The class of the values of the mapping ``annotation`` names (``dict[int, C]``,
    ``Mapping[str, C]``), alone, in a union with None or as a string."""
    match annotation:
        case ast.Constant(value=str(text)):
            return _mapped_class(ast.parse(text, mode="eval").body, module, imports, definitions)
        case ast.BinOp(op=ast.BitOr(), left=left, right=right):
            if is_none(right):
                return _mapped_class(left, module, imports, definitions)
            if is_none(left):
                return _mapped_class(right, module, imports, definitions)
            return None
        case ast.Subscript(value=held, slice=ast.Tuple(elts=[_, value])) if (
            decorator_name(held) in _MAPPINGS
        ):
            return _annotated_class(value, module, imports, definitions)
        case _:
            return None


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
    key = named(func, module, imports)
    return None if key is None else factories.get(key)


def _declarations(node: ast.ClassDef) -> Iterator[tuple[str, ast.expr | None, bool]]:
    """Each attribute ``node`` declares: its name, then its annotation (a class field's, a
    property's return annotation, a ``self`` attribute's in a method, or that of the parameter a
    method assigns it) with False, or the function a method calls to make it with True."""
    for statement in node.body:
        match statement:
            case ast.AnnAssign(target=ast.Name(id=name), annotation=annotation):
                yield name, annotation, False
            case ast.FunctionDef() | ast.AsyncFunctionDef() if _is_property(statement):
                yield statement.name, statement.returns, False
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                positional = [*statement.args.posonlyargs, *statement.args.args]
                if not positional:
                    continue
                receiver = positional[0].arg
                annotations = {
                    parameter.arg: parameter.annotation for parameter in parameters(statement)
                }
                for inner in own_nodes(statement):
                    match inner:
                        case ast.AnnAssign(
                            target=ast.Attribute(value=ast.Name(id=bound), attr=name),
                            annotation=annotation,
                        ) if bound == receiver:
                            yield name, annotation, False
                        case ast.Assign(
                            targets=[ast.Attribute(value=ast.Name(id=bound), attr=name)],
                            value=ast.Name(id=given),
                        ) if bound == receiver and given in annotations:
                            yield name, annotations[given], False
                        case ast.Assign(
                            targets=[ast.Attribute(value=ast.Name(id=bound), attr=name)],
                            value=ast.Call(func=func),
                        ) if bound == receiver:
                            yield name, func, True
                        case _:
                            pass
            case _:
                pass


@functools.cache
def _protocol_methods() -> tuple[frozenset[str], ...]:
    """The methods each protocol of ``VIEW_PROTOCOLS`` declares, read from pivot's source, where
    a protocol may be declared for the type checkers alone (``restored_load.Backend``)."""
    found = list[frozenset[str]]()
    for module, name in VIEW_PROTOCOLS:
        declared = next(
            node
            for node in ast.walk(parse(module))
            if isinstance(node, ast.ClassDef) and node.name == name
        )
        found.append(frozenset(_methods(declared)))
    return tuple(found)


def _methods(node: ast.ClassDef) -> Iterator[str]:
    """The name of each method class ``node`` defines in its body."""
    for statement in node.body:
        if isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef):
            yield statement.name


def implementing_classes(known: Mapping[Key, Definition]) -> frozenset[Key]:
    """Each class among ``known`` that defines each method a protocol of ``VIEW_PROTOCOLS``
    declares, but the protocols themselves: the classes ``VIEW_CLASSES`` names, where no other
    class defines them."""
    protocols = _protocol_methods()
    return frozenset(
        key
        for key, node in known.items()
        if isinstance(node, ast.ClassDef)
        and key not in VIEW_PROTOCOLS
        and any(declared <= frozenset(_methods(node)) for declared in protocols)
    )


def view_classes(known: Mapping[Key, Definition]) -> frozenset[Key]:
    """Each view type among the classes of ``known``: a protocol of ``VIEW_PROTOCOLS``, or a class
    ``VIEW_CLASSES`` names."""
    return frozenset(
        key
        for key, node in known.items()
        if isinstance(node, ast.ClassDef) and (key in VIEW_PROTOCOLS or key in VIEW_CLASSES)
    )


def classes(
    sources: Mapping[str, ast.Module],
    known: Mapping[Key, Definition],
    factories: Mapping[Key, Key],
) -> Classes:
    """What each class of ``sources`` declares (``Classes``): each attribute ``_declarations``
    gives, by what its annotation, or the function that makes it, names; and the view types
    among them (``view_classes``)."""
    imports = {module: imported(tree) for module, tree in sources.items()}
    view_keys = view_classes(known)
    view_types = frozenset(name for _, name in (*view_keys, *VIEW_PROTOCOLS))
    fields = dict[Key, dict[str, Key]]()
    views = dict[Key, frozenset[str]]()
    carriers = dict[Key, frozenset[str]]()
    bases = dict[Key, tuple[Key, ...]]()
    values = dict[Key, dict[str, Key]]()
    for key, node in known.items():
        if not isinstance(node, ast.ClassDef):
            continue
        module = key[0]
        own_fields = dict[str, Key]()
        own_views = set[str]()
        own_carriers = set[str]()
        own_values = dict[str, Key]()
        for name, given, made in _declarations(node):
            if given is None:
                continue
            if made:
                held = _made_class(given, module, imports[module], known, factories)
            elif is_type(given, view_types):
                own_views.add(name)
                continue
            else:
                if _is_alone(given, CARRIER_TYPES):
                    own_carriers.add(name)
                held = _annotated_class(given, module, imports[module], known)
                mapped = _mapped_class(given, module, imports[module], known)
                if mapped is not None:
                    own_values.setdefault(name, mapped)
            if held is not None:
                own_fields.setdefault(name, held)
        fields[key] = own_fields
        views[key] = frozenset(own_views)
        carriers[key] = frozenset(own_carriers)
        values[key] = own_values
        bases[key] = tuple(
            base
            for base in (_class(base, module, imports[module], known) for base in node.bases)
            if base is not None
        )
    return Classes(fields, views, carriers, bases, values, view_keys, view_types)


def _lineage(classes: Classes, key: Key) -> Iterator[Key]:
    """``key`` and each base of it the scan can tell, once each."""
    seen = set[Key]()
    pending = [key]
    while pending:
        current = pending.pop(0)
        if current in seen:
            continue
        seen.add(current)
        yield current
        pending.extend(classes.bases.get(current, ()))


def class_of(node: ast.expr, scope: Scope, resolution: Resolution) -> Key | None:
    """The class of the instance ``node`` is, where the scan can tell: ``self`` or ``cls`` in a
    method, a name bound to an instance, an instance made in place or returned by a function or a
    method whose annotation names the class, an attribute, or a subscript by a string, that the
    class of its receiver, or a base of it, declares with a class, or an element of a name bound
    to a literal container of instances of one class."""
    match node:
        case ast.Name(id="self" | "cls") if scope.owner is not None:
            return (resolution.module, scope.owner)
        case ast.Name(id=name):
            return scope.instances.get(name)
        case (
            ast.Attribute(value=value, attr=name)
            | ast.Subscript(value=value, slice=ast.Constant(value=str(name)))
        ):
            held = class_of(value, scope, resolution)
            if held is None:
                return None
            for current in _lineage(resolution.classes, held):
                found = resolution.classes.fields.get(current, {}).get(name)
                if found is not None:
                    return found
            return None
        case ast.Subscript(value=ast.Name(id=name)):
            return scope.instances.get(f"{name}[]")
        case ast.Call(func=func):
            return _made_class(
                func,
                resolution.module,
                scope.imports,
                resolution.definitions,
                resolution.factories,
            ) or _returned_class(func, scope, resolution)
        case _:
            return None


def holds_carrier(node: ast.expr, scope: Scope, resolution: Resolution) -> bool:
    """Whether ``node`` is an attribute of a receiver whose class the scan can tell, where that
    class, or a base of it, declares the name with a foresight its holder reads the workspace
    through alone, never None (``Classes.carriers``: ``self.foresight`` of ``status._Walk``)."""
    match node:
        case ast.Attribute(value=value, attr=name):
            held = class_of(value, scope, resolution)
            return held is not None and any(
                name in resolution.classes.carriers.get(current, frozenset())
                for current in _lineage(resolution.classes, held)
            )
        case _:
            return False


def is_view(node: ast.expr, scope: Scope, resolution: Resolution, *, disk: bool) -> bool:
    """Whether ``node`` is a view (the module's docstring) in ``scope``, where ``disk`` says
    whether ``DISK`` is one there."""
    if is_disk(node):
        return disk
    match node:
        case ast.Name(id=name):
            return name in scope.views
        case (
            ast.Attribute(value=value, attr=name)
            | ast.Subscript(value=value, slice=ast.Constant(value=str(name)))
        ):
            held = class_of(value, scope, resolution)
            return held is not None and any(
                name in resolution.classes.views.get(current, frozenset())
                for current in _lineage(resolution.classes, held)
            )
        case ast.Call(
            func=ast.Name(id="Foreseen")
            | ast.Attribute(attr="Foreseen")
            | ast.Attribute(value=ast.Name(id="Foreseen") | ast.Attribute(attr="Foreseen"))
        ):
            return True
        case ast.Call(func=func):
            if isinstance(func, ast.Attribute) and is_view(
                func.value, scope, resolution, disk=disk
            ):
                found = [
                    resolution.definitions.get((module, f"{owner}.{func.attr}"))
                    for module, owner in resolution.classes.view_classes
                ]
            else:
                key = named(func, resolution.module, scope.imports)
                found = [None if key is None else resolution.definitions.get(key)]
            return any(
                isinstance(target, ast.FunctionDef | ast.AsyncFunctionDef)
                and is_type(target.returns, resolution.classes.view_types)
                for target in found
            )
        case ast.IfExp(body=body, orelse=orelse):
            branches = [branch for branch in (body, orelse) if not is_none(branch)]
            return bool(branches) and all(
                is_view(branch, scope, resolution, disk=disk) for branch in branches
            )
        case _:
            return False


def _bound_views(
    function: Function,
    scope: Scope,
    resolution: Resolution,
    owner: str | None,
    disk: bool,
    nodes: Sequence[ast.AST],
) -> frozenset[str]:
    """The names bound to a view inside ``function``, in whose body ``scope`` holds the views
    around it, and a method of the class ``owner`` where given: its own, the first parameter of a
    method of a view type (``self`` in ``Foreseen``), and those around it it does not take as a
    parameter of another type; ``DISK`` is a view there where ``disk``."""
    view_types = resolution.classes.view_types
    taken = parameters(function)
    names = {parameter.arg for parameter in taken if is_type(parameter.annotation, view_types)}
    positional = [*function.args.posonlyargs, *function.args.args]
    if owner is not None and (resolution.module, owner) in resolution.classes.view_classes:
        names.update(parameter.arg for parameter in positional[:1])
    names.update(scope.views - {parameter.arg for parameter in taken})
    assignments = [
        node for node in nodes if isinstance(node, ast.Assign | ast.AnnAssign | ast.NamedExpr)
    ]
    while True:
        known = frozenset(names)
        here = scope._replace(views=known)
        for node in assignments:
            match node:
                case ast.AnnAssign(target=ast.Name(id=name), annotation=annotation):
                    if is_type(annotation, view_types):
                        names.add(name)
                case ast.Assign(targets=targets, value=value):
                    if is_view(value, here, resolution, disk=disk):
                        names.update(
                            target.id for target in targets if isinstance(target, ast.Name)
                        )
                case ast.NamedExpr(target=ast.Name(id=name), value=value):
                    if is_view(value, here, resolution, disk=disk):
                        names.add(name)
                case _:
                    pass
        if len(names) == len(known):
            return known


def _mapped_value(func: ast.expr, method: str, scope: Scope, resolution: Resolution) -> Key | None:
    """The class of a value ``func``, the method ``method`` of a mapping, gives, where the class
    of the mapping's receiver, or a base of it, declares the mapping with the class of its values
    (``evidence.defaults.get``, ``evidence.defaults.values``)."""
    match func:
        case ast.Attribute(value=ast.Attribute(value=value, attr=name), attr=called) if (
            called == method
        ):
            held = class_of(value, scope, resolution)
            if held is None:
                return None
            for current in _lineage(resolution.classes, held):
                found = resolution.classes.values.get(current, {}).get(name)
                if found is not None:
                    return found
            return None
        case _:
            return None


def _container_class(
    value: ast.expr, module: str, imports: Imports, resolution: Resolution
) -> Key | None:
    """The class of each instance a list, tuple, set or dict literal, or a comprehension, holds,
    where each is one made of that same class (``{0: lock.StageLock('s', d)}``,
    ``{n: lock.StageLock(n, d) for n in names}``)."""
    match value:
        case ast.List(elts=held) | ast.Tuple(elts=held) | ast.Set(elts=held):
            pass
        case ast.Dict(values=held):
            pass
        case (
            ast.ListComp(elt=item)
            | ast.SetComp(elt=item)
            | ast.GeneratorExp(elt=item)
            | ast.DictComp(value=item)
        ):
            held = [item]
        case _:
            return None
    made = {
        _made_class(item.func, module, imports, resolution.definitions, resolution.factories)
        if isinstance(item, ast.Call)
        else None
        for item in held
    }
    return next(iter(made)) if len(made) == 1 else None


def _element_class(iterable: ast.expr, scope: Scope, resolution: Resolution) -> Key | None:
    """The class of each element a loop over ``iterable`` takes, where the scan can tell: a value
    of a mapping whose values the class around it declares (``_mapped_value``), an element of a
    literal container or a comprehension of instances of one class (``_container_class``), or of
    a name bound to one."""
    match iterable:
        case ast.Name(id=name):
            return scope.instances.get(f"{name}[]")
        case ast.Call(func=func):
            return _mapped_value(func, "values", scope, resolution)
        case _:
            return _container_class(iterable, resolution.module, scope.imports, resolution)


def _entered_class(func: ast.expr, scope: Scope, resolution: Resolution) -> Key | None:
    """The class of the instance ``func`` makes, where its ``__enter__``, or a base's, gives that
    instance (annotated ``Self`` or the class): what a ``with`` of it binds."""
    made = _made_class(
        func, resolution.module, scope.imports, resolution.definitions, resolution.factories
    )
    if made is None:
        return None
    for current in _lineage(resolution.classes, made):
        entered = resolution.definitions.get((current[0], f"{current[1]}.__enter__"))
        if isinstance(entered, ast.FunctionDef | ast.AsyncFunctionDef):
            return made if is_type(entered.returns, frozenset({"Self", current[1]})) else None
    return None


_SEQUENCES = frozenset(
    {"list", "Sequence", "Iterable", "Iterator", "Collection", "set", "frozenset"}
)
"""The supported container annotations for a tuple's typed elements. Only these spellings are
interpreted by ``_tuple_parts``; other annotations retain unknown element types. The scan
does not import user annotation code to inspect whether it is iterable."""


def _tuple_parts(
    bound: str,
    annotation: ast.expr | None,
    module: str,
    imports: Imports,
    definitions: Mapping[Key, Definition],
) -> dict[str, Key]:
    """The class of each part of the tuples a container annotated ``annotation`` holds
    (``list[tuple[str, cache.Member]]``, made empty as ``list[tuple[str, Member]]()`` too), under
    ``bound`` and the part's place (``files[1]``), where the scan can tell it."""
    match annotation:
        case ast.Constant(value=str(text)):
            held = ast.parse(text, mode="eval").body
            return _tuple_parts(bound, held, module, imports, definitions)
        case ast.Subscript(
            value=container,
            slice=ast.Subscript(value=ast.Name(id="tuple"), slice=ast.Tuple(elts=parts)),
        ) if decorator_name(container) in _SEQUENCES:
            found = dict[str, Key]()
            for index, part in enumerate(parts):
                key = _annotated_class(part, module, imports, definitions)
                if key is not None:
                    found[f"{bound}[{index}]"] = key
            return found
        case _:
            return {}


def _bound_instances(
    function: Function, scope: Scope, resolution: Resolution, nodes: Sequence[ast.AST]
) -> dict[str, Key]:
    """The names bound to an instance of a class inside ``function``, defined in ``scope`` with
    its own imports: each parameter or variable annotated with a class; each variable assigned an
    instance made by a constructor or factory, returned by a method whose annotation names the
    class (``found = self.resolution(path)``), an attribute, a subscript or a name whose class
    the scan can tell (``held = self.store``, ``overlay = self``), or a value a mapping's ``get``
    gives; each name a ``with`` binds to an instance whose ``__enter__`` gives it (``with
    state.StateDB(...) as db``); for a variable assigned a literal list, tuple, set or dict, or a
    comprehension, of instances of one class, its elements (under the name and ``[]``, which
    ``class_of`` reads for a subscript of it), and for a parameter or a variable annotated with,
    or made as, a container of tuples, the class of each part (``_tuple_parts``); then each
    target of a loop or a comprehension over elements whose class the scan can tell
    (``_element_class``), each name of a tuple target over such a container of tuples by its
    part; and those around it it does not take as a parameter."""
    taken = parameters(function)
    given = {parameter.arg for parameter in taken}
    names = {
        name: key
        for name, key in scope.instances.items()
        if name not in given and name.partition("[")[0] not in given
    }
    module, imports, known = resolution.module, scope.imports, resolution.definitions
    for parameter in taken:
        key = _annotated_class(parameter.annotation, module, imports, known)
        if key is not None:
            names[parameter.arg] = key
    for node in nodes:
        match node:
            case ast.AnnAssign(target=ast.Name(id=name), annotation=annotation):
                key = _annotated_class(annotation, module, imports, known)
            case (
                ast.Assign(targets=[ast.Name(id=name)], value=ast.Call(func=func))
                | ast.NamedExpr(target=ast.Name(id=name), value=ast.Call(func=func))
            ):
                here = scope._replace(instances=names)
                key = (
                    _made_class(func, module, imports, known, resolution.factories)
                    or _mapped_value(func, "get", here, resolution)
                    or _returned_class(func, here, resolution)
                )
            case ast.Assign(
                targets=[ast.Name(id=name)],
                value=ast.Attribute() | ast.Subscript() | ast.Name() as value,
            ):
                key = class_of(value, scope._replace(instances=names), resolution)
            case ast.Assign(targets=[ast.Name(id=bound)], value=value):
                key = _container_class(value, module, imports, resolution)
                name = f"{bound}[]"
            case ast.With(items=items) | ast.AsyncWith(items=items):
                for item in items:
                    match item:
                        case ast.withitem(
                            context_expr=ast.Call(func=func), optional_vars=ast.Name(id=bound)
                        ):
                            entered = _entered_class(func, scope, resolution)
                            if entered is not None:
                                names[bound] = entered
                        case _:
                            pass
                continue
            case _:
                continue
        if key is not None:
            names[name] = key
    for parameter in taken:
        names.update(_tuple_parts(parameter.arg, parameter.annotation, module, imports, known))
    for node in nodes:
        match node:
            case (
                ast.AnnAssign(target=ast.Name(id=bound), annotation=held)
                | ast.Assign(
                    targets=[ast.Name(id=bound)],
                    value=ast.Call(func=ast.Subscript() as held, args=[], keywords=[]),
                )
            ):
                names.update(_tuple_parts(bound, held, module, imports, known))
            case _:
                pass
    for node in nodes:
        match node:
            case (
                ast.For(target=ast.Name(id=name), iter=iterable)
                | ast.AsyncFor(target=ast.Name(id=name), iter=iterable)
                | ast.comprehension(target=ast.Name(id=name), iter=iterable)
            ):
                key = _element_class(iterable, scope._replace(instances=names), resolution)
                if key is not None:
                    names[name] = key
            case (
                ast.For(target=ast.Tuple(elts=targets), iter=ast.Name(id=name))
                | ast.AsyncFor(target=ast.Tuple(elts=targets), iter=ast.Name(id=name))
                | ast.comprehension(target=ast.Tuple(elts=targets), iter=ast.Name(id=name))
            ):
                for index, target in enumerate(targets):
                    key = names.get(f"{name}[{index}]")
                    if isinstance(target, ast.Name) and key is not None:
                        names[target.id] = key
            case _:
                pass
    return names


def function_scope(
    function: Function,
    qualname: str,
    scope: Scope,
    resolution: Resolution,
    *,
    disk: bool,
    run: bool,
    nodes: Sequence[ast.AST],
) -> Scope:
    """The scope of ``function``'s body, named ``qualname``, defined in ``scope``: its imports,
    instances, write switches and views (``DISK`` one where ``disk``), with ``run`` whether the
    run alone takes it, where ``nodes`` are its own nodes (``own_nodes``)."""
    inner = scope._replace(
        qualname=qualname,
        in_function=True,
        switches=_bound_switches(function, scope.switches, nodes),
        run=run,
        imports=scope.imports.extended(_merged(nodes)),
    )
    inner = inner._replace(instances=_bound_instances(function, inner, resolution, nodes))
    owner = None if scope.in_function else scope.owner
    return inner._replace(views=_bound_views(function, inner, resolution, owner, disk, nodes))


def _method(key: Key, definitions: Mapping[Key, Definition], *, instance: bool) -> Callee:
    """The method ``key``, called through an instance where ``instance``, else through its
    class."""
    function = definitions.get(key)
    decorators = (
        {decorator_name(decorator) for decorator in function.decorator_list}
        if isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef)
        else set[str | None]()
    )
    if "staticmethod" in decorators:
        return Callee(key, False)
    return Callee(key, instance or "classmethod" in decorators)


def callee(
    receiver: ast.expr | None, name: str, scope: Scope, resolution: Resolution
) -> Callee | None:
    """The function of pivot that a call of ``name`` on ``receiver`` (None for a plain name)
    calls in ``scope``, where the scan can tell (the module's docstring)."""
    module, imports, definitions = resolution.module, scope.imports, resolution.definitions
    match receiver:
        case None:
            local = scope.qualname
            while local:
                key = (module, f"{local}.<locals>.{name}")
                if key in definitions:
                    return Callee(key, False)
                local = local.rpartition(".<locals>.")[0] if ".<locals>." in local else ""
            key = imports.names.get(name, (module, name))
        case ast.expr() if ast.unparse(receiver) in imports.modules:
            key = (imports.modules[ast.unparse(receiver)], name)
        case ast.Name(id="self" | "cls") if scope.owner is not None:
            return _method((module, f"{scope.owner}.{name}"), definitions, instance=True)
        case ast.Name(id=bound) if bound in scope.instances:
            held, qualname = scope.instances[bound]
            return _method((held, f"{qualname}.{name}"), definitions, instance=True)
        case ast.Call(func=func):
            made = _made_class(func, module, imports, definitions, resolution.factories)
            if made is None:
                return None
            return _method((made[0], f"{made[1]}.{name}"), definitions, instance=True)
        case _:
            held = _class(receiver, module, imports, definitions)
            if held is not None:
                return _method((held[0], f"{held[1]}.{name}"), definitions, instance=False)
            held = class_of(receiver, scope, resolution)
            if held is None:
                return None
            for current in _lineage(resolution.classes, held):
                if (current[0], f"{current[1]}.{name}") in definitions:
                    return _method((current[0], f"{current[1]}.{name}"), definitions, instance=True)
            return _method((held[0], f"{held[1]}.{name}"), definitions, instance=True)
    if isinstance(definitions.get(key), ast.ClassDef):
        return Callee((key[0], f"{key[1]}.__init__"), True)
    return Callee(key, False)


def _returned_class(func: ast.expr, scope: Scope, resolution: Resolution) -> Key | None:
    """The class a call of the method ``func`` returns, where the scan can tell the method
    (``callee``) and its return annotation names a class (``self.resolution(path)``)."""
    match func:
        case ast.Attribute(value=receiver, attr=name):
            found = callee(receiver, name, scope, resolution)
            return None if found is None else resolution.factories.get(found.key)
        case _:
            return None


def parse(module: str) -> ast.Module:
    """``module``, by its path in the ``pivot`` package, parsed from pivot's source."""
    return ast.parse((SOURCE / module).read_text(encoding="utf-8"), filename=module)


def definitions(sources: Mapping[str, ast.Module]) -> dict[Key, Definition]:
    """Each function, class and method of ``sources``, including nested functions, by module
    and qualified name."""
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
            else:
                pending.extend((f"{qualname}.<locals>.", statement) for statement in node.body)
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
                inner = own_imports(node)
                modules.update(inner.modules.values())
                modules.update(owner for owner, _ in inner.names.values())
        for module in sorted(modules - found.keys()):
            found[module] = parse(module)
            pending.append(found[module])
    return found


def resolutions(sources: Mapping[str, ast.Module], guarded: Iterable[str]) -> dict[str, Resolution]:
    """What each module of ``sources`` is resolved by, with the write switches the modules of
    ``guarded`` declare."""
    known = definitions(sources)
    factories = factory_classes(sources, known)
    found = classes(sources, known, factories)
    switches = switch_attributes({module: sources[module] for module in guarded})
    return {
        module: Resolution(module, imported(tree), known, factories, found, switches)
        for module, tree in sources.items()
    }


def constants(tree: ast.Module) -> dict[str, ast.expr]:
    """Each name ``tree`` binds at its top, with the expression it binds."""
    return {
        target.id: statement.value
        for statement in tree.body
        if isinstance(statement, ast.Assign)
        for target in statement.targets
        if isinstance(target, ast.Name)
    }


def top_nodes(statements: Iterable[ast.AST]) -> Iterator[ast.AST]:
    """Each node of ``statements``, a module's top, in source order, outside the bodies of the
    functions, lambdas and classes they define: a statement in any block there (an ``if``, a
    ``try``, a ``with``, a ``match`` or a loop) included, a ``:=`` in an expression (``(o :=
    os)``), and a definition's parts that run where it stands (``_parts_run_where_defined``: a
    decorator, a default, a class's base)."""
    pending = list[ast.AST](reversed(list(statements)))
    while pending:
        node = pending.pop()
        yield node
        pending.extend(reversed(_parts_run_here(node)))


def top_alias_values(tree: ast.Module) -> Iterator[tuple[str, ast.Name]]:
    """Each name ``tree`` binds at its top (``top_nodes``: in a block there too) by an assignment
    to another name, with that other name as written."""
    for node in top_nodes(tree.body):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Name):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    yield target.id, node.value


type Bound = dict[str, frozenset[str]]
"""Names, each with every value it may hold where a run of statements ends (``flow_bound``)."""


def flow_bound(
    block: Iterable[ast.stmt], state: Bound, bind: Binder, points: dict[int, Bound] | None = None
) -> Bound:
    """The bindings after ``block`` runs from ``state``, each name with every value it may hold
    as the block ends: ``bind`` gives the state after a statement that holds no block (an
    import, an assignment, a definition) or a ``:=``. A later binding of a name in the same run
    of statements replaces an earlier one; the branches of an ``if``, a ``try``, a ``match`` or a
    loop each add theirs (a name one branch binds to one value and the other to another may hold
    either), and so does each place a block can be left in its middle: a handler or a
    ``finally`` can start after any statement of the ``try``, the code after a ``with`` after
    any statement of its body (its manager may suppress an exception), and a loop's pass where
    any earlier pass, or a ``break`` out of it, left off. A ``:=`` binds where its part runs: a
    statement's own parts before its blocks, a ``case`` guard before its body and the cases
    after it, an ``except`` clause's type before its handler and the handlers after it, and a
    definition's parts that run where it stands (``_parts_run_where_defined``: decorators,
    defaults, a class's bases) before its name. A class's body is not taken: what it binds stays
    in the class. Each statement is walked once, and each loop around a binding takes it again
    for the loop's earlier passes, once and then once more each time a name it reads, by name or
    as text (``_inputs``), gains a value (``_Flow.passes``), so a chain of bindings in one loop
    costs a number of binder calls in proportion to its length, in whatever order it stands.
    ``points`` gets, by each statement's identity, the bindings a use in that statement's own
    parts may see: those it runs from, with what each ``:=`` in those parts binds (a
    ``match``'s guards, a definition's parts that run where it stands, and a ``try``'s
    ``except`` types, which run from every binding its body may hold where it is left), and for
    a ``while`` test what the loop's body binds too, since the test runs again after each
    pass."""
    return _Flow(bind, points).block(block, state)


class Binder(Protocol):
    """What gives the bindings (``Bound``) after a statement that holds no block, or a ``:=``:
    what it binds a name to rests on the bindings of no names but those the node holds, as a
    name or as text (``_inputs``), and a definition binds its name to no value of another."""

    def __call__(self, node: ast.AST, state: Bound, /) -> Bound:
        """The bindings after ``node`` runs from ``state``."""
        ...


def merged(*states: Mapping[str, frozenset[str]]) -> Bound:
    """Each name any of ``states`` binds, with every value one of them binds it to."""
    found = dict[str, frozenset[str]]()
    for state in states:
        for name, values in state.items():
            found[name] = found.get(name, frozenset()) | values
    return found


_BINDING_NODES = (
    ast.Import,
    ast.ImportFrom,
    ast.Assign,
    ast.AnnAssign,
    ast.NamedExpr,
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
)
"""The nodes a ``Binder`` gives bindings after: each other node binds no name it follows."""


class _Flow:
    """One run of ``flow_bound`` over a block."""

    bind: Binder
    points: dict[int, Bound] | None
    seen: list[list[Bound]]
    """For each block being taken whose every binding a caller needs (``within``), the bindings
    each statement of it may see so far."""

    def __init__(self, bind: Binder, points: dict[int, Bound] | None) -> None:
        self.bind = bind
        self.points = points
        self.seen = []

    def block(self, block: Iterable[ast.stmt], state: Bound) -> Bound:
        """The bindings after ``block`` runs from ``state``."""
        for statement in block:
            state = self.statement(statement, state)
        return state

    def within(self, block: Iterable[ast.stmt], state: Bound) -> tuple[Bound, Bound]:
        """The bindings after ``block`` runs from ``state``, and every binding the code may hold
        at any statement of it, in a block in it too, or at its end: where it may be left."""
        self.seen.append([])
        end = self.block(block, state)
        return end, merged(state, *self.seen.pop(), end)

    def note(self, statement: ast.stmt, state: Bound) -> None:
        """Note that a use in ``statement``'s own parts may see ``state``."""
        if self.points is not None:
            self.points[id(statement)] = state
        for held in self.seen:
            held.append(state)

    def passing(self, parts: Iterable[ast.AST], state: Bound) -> list[Bound]:
        """``state``, then the bindings after each ``:=`` in ``parts`` binds, in turn."""
        passed = [state]
        for part in parts:
            passed.extend(self.bind(walrus, passed[-1]) for walrus in _walruses(part))
        return passed

    def head(self, statement: ast.stmt, parts: Iterable[ast.AST], state: Bound) -> Bound:
        """The bindings after each ``:=`` in ``parts`` (``statement``'s own, run before any
        block of it) binds, from ``state``; ``statement`` is noted with each binding they pass
        through, so a use after a ``:=`` in the same statement sees what it binds."""
        passed = self.passing(parts, state)
        self.note(statement, merged(*passed))
        return passed[-1]

    def passes(self, parts: Iterable[ast.AST], state: Bound) -> Bound:
        """The bindings a pass of a loop may start from: ``state``, with each value a binding
        among ``parts`` (the loop's body and test, a block in them included) may give, since a
        pass starts where an earlier one left off. Each binding is taken once, then again each
        time a name it reads (``_inputs``) gains a value, until none gains one."""
        binders = [node for node in top_nodes(parts) if isinstance(node, _BINDING_NODES)]
        holders = dict[str, list[ast.AST]]()
        for node in binders:
            for name in _inputs(node):
                holders.setdefault(name, []).append(node)
        grown = dict(state)
        pending = collections.deque[ast.AST](binders)
        queued = {id(node) for node in binders}
        while pending:
            node = pending.popleft()
            queued.remove(id(node))
            gained = [
                (name, values)
                for name, values in self.bind(node, grown).items()
                if not values <= grown.get(name, frozenset())
            ]
            for name, values in gained:
                grown[name] = grown.get(name, frozenset()) | values
                for holder in holders.get(name, []):
                    if id(holder) not in queued:
                        queued.add(id(holder))
                        pending.append(holder)
        return grown

    def statement(self, statement: ast.stmt, state: Bound) -> Bound:
        """The bindings after ``statement`` runs from ``state``."""
        match statement:
            case ast.If(test=test, body=body, orelse=orelse):
                state = self.head(statement, [test], state)
                return merged(self.block(body, state), self.block(orelse, state))
            case (
                ast.For(iter=head, body=body, orelse=orelse)
                | ast.AsyncFor(iter=head, body=body, orelse=orelse)
            ):
                entry = self.passes(body, self.head(statement, [head], state))
                left = merged(entry, self.block(body, entry))
                return merged(left, self.block(orelse, left))
            case ast.While(test=test, body=body, orelse=orelse):
                entry = self.passes([test, *body], state)
                tested = self.head(statement, [test], entry)
                left = merged(entry, tested, self.block(body, tested))
                return merged(left, self.block(orelse, left))
            case (
                ast.Try(body=body, handlers=handlers, orelse=orelse, finalbody=final)
                | ast.TryStar(body=body, handlers=handlers, orelse=orelse, finalbody=final)
            ):
                tried, inside = self.within(body, state)
                passed, reached = [inside], inside
                handled = list[tuple[Bound, Bound]]()
                for handler in handlers:
                    typed = self.passing([] if handler.type is None else [handler.type], reached)
                    passed.extend(typed)
                    handled.append(self.within(handler.body, typed[-1]))
                    reached = merged(*typed)
                self.note(statement, merged(*passed))
                ended, otherwise = self.within(orelse, tried)
                normal = merged(ended, *(end for end, _ in handled))
                if not final:
                    return normal
                return self.block(
                    final, merged(normal, reached, otherwise, *(held for _, held in handled))
                )
            case ast.With(items=items, body=body) | ast.AsyncWith(items=items, body=body):
                state = self.head(statement, [item.context_expr for item in items], state)
                end, inside = self.within(body, state)
                return merged(end, inside)
            case ast.Match(subject=subject, cases=cases):
                passed = self.passing([subject], state)
                reached, ended = passed[-1], list[Bound]()
                for case in cases:
                    guarded = self.passing([] if case.guard is None else [case.guard], reached)
                    passed.extend(guarded)
                    ended.append(self.block(case.body, guarded[-1]))
                    reached = merged(*guarded)
                self.note(statement, merged(*passed))
                return merged(reached, *ended)
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
                state = self.head(statement, _parts_run_where_defined(statement), state)
                return self.bind(statement, state)
            case _:
                return self.bind(statement, self.head(statement, [statement], state))


def _walruses(node: ast.AST) -> Iterator[ast.NamedExpr]:
    """Each ``:=`` in ``node``, outside the body of a lambda in it, in source order."""
    pending: list[ast.AST] = [node]
    while pending:
        current = pending.pop()
        if isinstance(current, ast.NamedExpr):
            yield current
        pending.extend(reversed(_parts_run_here(current)))


def _inputs(node: ast.AST) -> frozenset[str]:
    """The names ``node``, a binding node (``_BINDING_NODES``), reads, and the texts it holds,
    which may name one (``m = globals()['o']``): what a ``Binder`` binds a name to after it
    rests on; none for a definition."""
    if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
        return frozenset()
    found = set[str]()
    for part in ast.walk(node):
        match part:
            case ast.Name(id=name, ctx=ast.Load()) | ast.Constant(value=str(name)):
                found.add(name)
            case _:
                pass
    return frozenset(found)


def rebound(
    state: Mapping[str, frozenset[str]], names: Iterable[str], values: frozenset[str]
) -> Bound:
    """``state`` with each of ``names`` bound to ``values``, or to nothing where they are none."""
    found = dict(state)
    for name in names:
        if values:
            found[name] = values
        else:
            _ = found.pop(name, None)
    return found


def _alias_binding(node: ast.AST, state: Bound) -> Bound:
    """The aliases (``aliases``) after ``node`` runs from ``state``: an assignment of a name
    binds each name it assigns to that name; any other binding of a name (another assignment, an
    import, a definition) leaves it none."""
    match node:
        case ast.Assign(targets=targets, value=value):
            return rebound(
                state,
                (target.id for target in targets if isinstance(target, ast.Name)),
                frozenset({value.id}) if isinstance(value, ast.Name) else frozenset(),
            )
        case (
            ast.AnnAssign(target=ast.Name(id=name), value=ast.expr())
            | ast.NamedExpr(target=ast.Name(id=name))
        ):
            return rebound(state, [name], frozenset())
        case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name) | ast.ClassDef(name=name):
            return rebound(state, [name], frozenset())
        case ast.Import(names=names) | ast.ImportFrom(names=names):
            return rebound(
                state,
                (alias.asname or alias.name.partition(".")[0] for alias in names),
                frozenset(),
            )
        case _:
            return state


def aliases(sources: Mapping[str, ast.Module]) -> dict[Key, frozenset[Key]]:
    """Each name a module of ``sources`` binds at its top to another name of it, with every name
    it may be bound to at any point of the module's top (``flow_bound``: ``remove = top`` in an
    ``if`` and ``remove = middle`` in its ``else`` give both, and so does ``remove = top`` before
    ``remove = None``), since a call through it, in a function or at the top, can come at any
    of them; each by module: the one rule each scan, the helpers of each and the openers of the
    write scan follow a module's aliases by."""
    found = dict[Key, frozenset[Key]]()
    for module, tree in sources.items():
        points = dict[int, Bound]()
        end = flow_bound(tree.body, {}, _alias_binding, points)
        for name, targets in merged(end, *points.values()).items():
            found[module, name] = frozenset((module, target) for target in targets)
    return found


def reaching(
    calls: Mapping[Key, list[Call]], bound: Mapping[Key, frozenset[Key]], stops: frozenset[Key]
) -> frozenset[Key]:
    """Each function of ``calls``, but those of ``stops``, that makes a call it holds of no
    function or of the disk (a read or a write itself), or of a function this gives, and each
    name of ``bound`` (``aliases``) that may be bound to one."""
    found = {
        key
        for key, made in calls.items()
        if key not in stops and any(call.helper is None or call.disk for call in made)
    }
    while True:
        known = frozenset(found)
        found.update(alias for alias, targets in bound.items() if targets & known)
        found.update(
            key
            for key, made in calls.items()
            if key not in stops and any(call.helper in known for call in made)
        )
        if len(found) == len(known):
            return known


def _attribute_switch(
    receiver: ast.expr, name: str, scope: Scope, resolution: Resolution
) -> bool | None:
    """Whether the run gives the attribute ``name`` of ``receiver`` as None, where the class of
    ``receiver``, or a base of it, sets it as a write switch (``Resolution.switches``); else
    None."""
    held = class_of(receiver, scope, resolution)
    if held is None:
        return None
    for current in _lineage(resolution.classes, held):
        found = resolution.switches.get(current, {}).get(name)
        if found is not None:
            return found
    return None


def run_branch(test: ast.expr, scope: Scope, resolution: Resolution) -> bool | None:
    """Which branch of a test the run takes, where the test is a write switch (a parameter of
    ``Scope.switches``, or an attribute its receiver's class sets as one, each with whether the
    run gives it as None): True for the body, False for the other; None where ``test`` is not
    one."""
    match test:
        case ast.Compare(
            left=ast.Name(id=name),
            ops=[ast.Is() | ast.IsNot() as op],
            comparators=[ast.Constant(value=None)],
        ):
            given = scope.switches.get(name)
        case ast.Compare(
            left=ast.Attribute(value=receiver, attr=name),
            ops=[ast.Is() | ast.IsNot() as op],
            comparators=[ast.Constant(value=None)],
        ):
            given = _attribute_switch(receiver, name, scope, resolution)
        case _:
            return None
    return None if given is None else given == isinstance(op, ast.Is)


def _evaluated_outside(node: Definition) -> list[ast.expr]:
    """The parts of a definition evaluated in the scope around it: its decorators, and a class's
    bases and keywords."""
    if isinstance(node, ast.ClassDef):
        return [*node.decorator_list, *node.bases, *(keyword.value for keyword in node.keywords)]
    return list(node.decorator_list)


def _parts_run_where_defined(node: Definition | ast.Lambda) -> list[ast.expr]:
    """The parts of a definition Python runs where it stands, not when it is called: a
    function's or a class's decorators, a class's bases and keywords (``_evaluated_outside``), a
    function's or a lambda's defaults, and a function's signature annotations
    (``signature_annotations``)."""
    match node:
        case ast.Lambda(args=arguments):
            return [
                *arguments.defaults,
                *(default for default in arguments.kw_defaults if default is not None),
            ]
        case ast.ClassDef():
            return _evaluated_outside(node)
        case _:
            return [*_evaluated_outside(node), *defaults(node), *signature_annotations(node)]


def _parts_run_here(node: ast.AST) -> Sequence[ast.AST]:
    """The nodes under ``node`` that run where it stands: of a definition, the parts
    ``_parts_run_where_defined`` gives, not its body; else each one."""
    if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | ast.Lambda):
        return _parts_run_where_defined(node)
    return list(ast.iter_child_nodes(node))


def defaults(function: Function) -> list[ast.expr]:
    """The defaults of ``function``'s parameters."""
    return [
        *function.args.defaults,
        *(default for default in function.args.kw_defaults if default is not None),
    ]


def signature_annotations(function: Function) -> list[ast.expr]:
    """The annotations of ``function``'s parameters and of its return, which Python evaluates as
    the ``def`` runs, or, under ``from __future__ import annotations``, whatever code reads its
    ``__annotations__`` does (``typing.get_type_hints``, pydantic)."""
    arguments = function.args
    return [
        annotation
        for parameter in (
            *arguments.posonlyargs,
            *arguments.args,
            *([] if arguments.vararg is None else [arguments.vararg]),
            *arguments.kwonlyargs,
            *([] if arguments.kwarg is None else [arguments.kwarg]),
        )
        if (annotation := parameter.annotation) is not None
    ] + ([] if function.returns is None else [function.returns])


def _lambda_scope(node: ast.Lambda, scope: Scope) -> Scope:
    """The scope of the body of the lambda ``node``, defined in ``scope``: each of its parameters
    is a parameter there, as a function's is, and holds nothing ``scope`` binds its name to (a
    view, a write switch, an instance, a regex match, a None, the disk, a foresight)."""
    taken = frozenset(parameter.arg for parameter in parameters(node))
    return scope._replace(
        views=scope.views - taken,
        switches={name: run for name, run in scope.switches.items() if name not in taken},
        instances={name: held for name, held in scope.instances.items() if name not in taken},
        parameters=scope.parameters | taken,
        matches=scope.matches - taken,
        nones=scope.nones - taken,
        disk_names=scope.disk_names - taken,
        carriers=scope.carriers - taken,
    )


def walk(node: ast.AST, scope: Scope, visitor: Visitor) -> None:
    """Take ``visitor`` through ``node``, which is in ``scope`` (the module's docstring): a
    definition's decorators, and a class's bases, in ``scope``; a class's body in a scope of its
    own, where ``self`` and ``cls`` reach its methods, as ``visitor`` gives it; a function's
    defaults, the annotations of its parameters and its return (``signature_annotations``) and
    its body in the scope ``visitor`` gives it; a lambda's defaults in ``scope`` and its body in
    ``scope`` with its parameters (``_lambda_scope``); an annotated assignment in a function's
    body without its annotation, which Python neither evaluates nor stores anywhere code could
    evaluate it later; and each branch of a conditional expression that is a write switch with
    whether the run alone takes it."""
    match node:
        case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
            for outer in _evaluated_outside(node):
                walk(outer, scope, visitor)
            qualname = _inner_qualname(scope.qualname, scope.in_function, node.name)
            if isinstance(node, ast.ClassDef):
                inner = scope._replace(
                    qualname=qualname, in_function=False, owner=qualname, run=False
                )
                walk_block(node.body, visitor.enter_class(node, inner), visitor)
                return
            inner = visitor.enter(node, qualname, scope)
            for default in (*defaults(node), *signature_annotations(node)):
                walk(default, inner, visitor)
            walk_block(node.body, inner, visitor)
            return
        case _ if visitor.visit(node, scope):
            return
        case ast.AnnAssign(target=target, value=value) if scope.in_function:
            walk(target, scope, visitor)
            if value is not None:
                walk(value, scope, visitor)
            return
        case ast.Lambda(body=body):
            for default in _parts_run_where_defined(node):
                walk(default, scope, visitor)
            walk(body, _lambda_scope(node, scope), visitor)
            return
        case ast.IfExp(test=test, body=body, orelse=orelse):
            branch = run_branch(test, scope, visitor.resolution)
            walk(test, scope, visitor)
            walk(body, scope._replace(run=scope.run or branch is True), visitor)
            walk(orelse, scope._replace(run=scope.run or branch is False), visitor)
            return
        case _:
            pass
    for _, value in ast.iter_fields(node):
        if isinstance(value, list) and value and all(isinstance(item, ast.stmt) for item in value):
            walk_block(cast("list[ast.stmt]", value), scope, visitor)
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, ast.AST):
                    walk(item, scope, visitor)
        elif isinstance(value, ast.AST):
            walk(value, scope, visitor)


def walk_block(block: list[ast.stmt], scope: Scope, visitor: Visitor) -> None:
    """Take ``visitor`` through the statements of ``block``, which is in ``scope``: the run's
    branch of each write switch is the run's alone, and so is the rest of the block after a
    switch whose other branch than the run's ends in ``return`` or ``raise``."""
    run = scope.run
    for index, statement in enumerate(block):
        here = scope._replace(run=run)
        if not isinstance(statement, ast.If):
            walk(statement, here, visitor)
            continue
        branch = run_branch(statement.test, here, visitor.resolution)
        walk(statement.test, here, visitor)
        walk_block(statement.body, here._replace(run=run or branch is True), visitor)
        walk_block(statement.orelse, here._replace(run=run or branch is False), visitor)
        if branch is None:
            continue
        switch = Switch(block, index, statement, branch)
        visitor.switched(switch, here)
        if switch.other_branch and isinstance(switch.other_branch[-1], ast.Return | ast.Raise):
            run = True
