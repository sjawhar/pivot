#!/usr/bin/env python3
"""List the places a repository's code uses Pivot's private names.

Code outside Pivot is to use ``pivot.api`` and the names ``pivot`` exports. This scan reads the
tracked Python files of a git repository, test files left out, and lists each use of anything
else:

- ``import``: a private name or module imported (``from pivot.registry import _compute_fingerprint``,
  ``import pivot.cli._run_common``, ``importlib.import_module("pivot._x")``);
- ``read``: a private name read from a pivot module or from an object read from one
  (``worker._run_cache_output_hash(...)``, a name a private import bound), or named by a string in
  a call that also passes the pivot object (``getattr(fingerprint, "_admit")``, or a helper's);
- ``assign``: any attribute of a pivot module or object assigned, deleted or ``setattr``, public
  or private (``cli.repro._run_pipeline = patched``, ``setattr(discovery, "discover_pipeline", f)``).

A private name starts with ``_`` and is not a dunder such as ``__version__``.

What the scan resolves, within one file:

- each ``import pivot…``, ``from pivot… import … [as …]`` and
  ``name = importlib.import_module("pivot…")``; each ``name = <a name so bound>`` alias; and each
  parameter or variable annotated with a pivot class (``task: ArtifactHandle``), which holds an
  instance of it. A name bound that way anywhere in the file is read as that everywhere in it,
  so a parameter that shares the name of a pivot import is read as the import;
- a string a name holds when a ``for`` loop over a tuple or list of literals binds it;
- a call of a function the file defines: a pivot object or string it passes is read as the
  parameter it binds, so a helper that patches the module it is given is listed at its own lines;
- a string literal of more than one line that parses as a Python program importing pivot (a
  program the file starts elsewhere, such as in a subprocess), with its indentation removed,
  scanned as code at the lines it spans. A program that does not parse as it stands is parsed
  again with each template placeholder (``@name@``, ``%(name)s``, ``${name}``, ``$name``, which
  the file fills in before it runs the program) read as a name of its own, ``PLACEHOLDER_1``,
  ``PLACEHOLDER_2`` and so on by first appearance. A docstring (the first statement of a
  module, class or function, as the AST marks it) is never read as a program. Any other string
  that still does not parse and has a line that imports pivot, at any indentation, cannot be
  read, and the scan says UNKNOWN; prose with an example of a pivot import, outside a
  docstring, reads so too.

What it does not follow: an attribute of a call's result (no types are inferred), a method of
an object passed a pivot module, ``mock.patch("pivot…")`` strings, ``sys.modules``, and
``__import__``. A NamedTuple's ``_asdict``, ``_replace``, ``_make``, ``_fields`` and
``_field_defaults`` are its public interface, not private names.

A test file is one under a ``tests`` or ``test`` directory, a ``test_*.py`` or ``*_test.py``, or a
``conftest.py``.

It prints two lists. The first holds the uses that watch the fingerprint walk: in a file that
assigns a private attribute of ``pivot.fingerprint`` (patches the walk to see what it records),
that file's uses of ``pivot.fingerprint``'s private names. Such a watcher goes once Pivot itself
enforces what it checks. The second list holds every other use.

Exit status: 0 when the second list is empty, 1 when it is not, 2 (UNKNOWN) when no file outside
tests imports pivot, the repository's files cannot be listed, or a file, or a string program
as above, cannot be read or parsed, since then the lists cannot be trusted.

## Usage

    python scripts/private_uses.py PATH/TO/REPOSITORY
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import dataclasses
import pathlib
import re
import subprocess
import sys
import textwrap
import warnings
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

_PACKAGE = "pivot"
_WALK_MODULE = "pivot.fingerprint"
_TEST_DIRECTORIES = frozenset({"tests", "test"})
# A template placeholder (`@ARGV@`, `%(argv)s`, `${argv}`, `$argv`), which a file fills in before
# it runs the program it holds; each distinct one is read as a name of its own.
_PLACEHOLDER = re.compile(r"@[A-Za-z_]\w*@|%\([A-Za-z_]\w*\)s|\$\{[A-Za-z_]\w*\}|\$[A-Za-z_]\w*")
_PLACEHOLDER_NAME = "PLACEHOLDER"
# A line that imports pivot, at any indentation (a lazy import in a block included).
_PIVOT_IMPORT = re.compile(rf"^[ \t]*(?:import|from)[ \t]+{_PACKAGE}\b", re.MULTILINE)
# What `ast.parse` raises for text it cannot read: a syntax error, a null byte, and a nesting
# deep enough to overflow its stack.
_PARSE_ERRORS = (SyntaxError, ValueError, RecursionError, MemoryError)
# A NamedTuple's public methods and fields, which start with `_` so as not to clash with fields.
_NAMED_TUPLE_API = frozenset({"_asdict", "_replace", "_make", "_fields", "_field_defaults"})

_Function = ast.FunctionDef | ast.AsyncFunctionDef


@dataclasses.dataclass(frozen=True, order=True)
class Use:
    path: str
    line: int
    kind: str
    name: str


@dataclasses.dataclass
class _Scope:
    """What a name holds: the dotted pivot names (``objects``) and the strings (``strings``)."""

    objects: dict[str, set[str]]
    strings: dict[str, set[str]]

    def overlaid(self, objects: dict[str, set[str]], strings: dict[str, set[str]]) -> _Scope:
        return _Scope({**self.objects, **objects}, {**self.strings, **strings})


def _private(part: str) -> bool:
    if part in _NAMED_TUPLE_API:
        return False
    return part.startswith("_") and not (part.startswith("__") and part.endswith("__"))


def _first_private(dotted: str) -> str | None:
    """``dotted`` up to and including its first private part; None when no part is private."""
    parts = dotted.split(".")
    for index, part in enumerate(parts):
        if _private(part):
            return ".".join(parts[: index + 1])
    return None


def _is_test(path: str) -> bool:
    parts = path.split("/")
    name = parts[-1]
    return (
        any(part in _TEST_DIRECTORIES for part in parts[:-1])
        or name.startswith("test_")
        or name.endswith("_test.py")
        or name == "conftest.py"
    )


def _in_package(module: str) -> bool:
    return module.split(".")[0] == _PACKAGE


def _imported_module(value: ast.expr) -> str | None:
    """The pivot module an ``importlib.import_module("pivot…")`` call names, else None."""
    if not isinstance(value, ast.Call) or not value.args:
        return None
    func = value.func
    called = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
    first = value.args[0]
    if called != "import_module" or not isinstance(first, ast.Constant):
        return None
    if isinstance(first.value, str) and _in_package(first.value):
        return first.value
    return None


def _file_scope(tree: ast.Module) -> _Scope:
    """The pivot names each import or annotation binds in the file, and the strings each literal
    loop binds."""
    objects = dict[str, set[str]]()
    strings = dict[str, set[str]]()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _in_package(alias.name):
                    bound, held = (
                        (alias.asname, alias.name) if alias.asname else (_PACKAGE, _PACKAGE)
                    )
                    objects.setdefault(bound, set()).add(held)
        elif isinstance(node, ast.ImportFrom):
            if node.level or not node.module or not _in_package(node.module):
                continue
            for alias in node.names:
                if alias.name != "*":
                    held = f"{node.module}.{alias.name}"
                    objects.setdefault(alias.asname or alias.name, set()).add(held)
        elif isinstance(node, ast.Assign) and (module := _imported_module(node.value)):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    objects.setdefault(target.id, set()).add(module)
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            for name, held in _loop_strings(node.target, node.iter):
                strings.setdefault(name, set()).add(held)
    imported = _Scope({name: set(held) for name, held in objects.items()}, {})
    for node in ast.walk(tree):
        if isinstance(node, ast.arg) and node.annotation is not None:
            name, held = node.arg, _annotated(node.annotation, imported)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            name, held = node.target.id, _annotated(node.annotation, imported)
        elif (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            # `fp = fingerprint`: the name holds what the imported name holds; the read of a
            # private name an alias would hold is listed at the assignment already
            name = node.targets[0].id
            held = {h for h in _objects(node.value, imported) if _first_private(h) is None}
        else:
            continue
        if held:
            objects.setdefault(name, set()).update(held)
    return _Scope(objects, strings)


def _annotated(annotation: ast.expr, scope: _Scope) -> set[str]:
    """The pivot classes an annotation names: a class, a string holding one, or a ``|`` union."""
    if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
        try:
            annotation = ast.parse(annotation.value, mode="eval").body
        except _PARSE_ERRORS:
            return set()
    if isinstance(annotation, ast.BinOp) and isinstance(annotation.op, ast.BitOr):
        return _annotated(annotation.left, scope) | _annotated(annotation.right, scope)
    return _objects(annotation, scope)


def _loop_strings(target: ast.expr, iterable: ast.expr) -> Iterator[tuple[str, str]]:
    """(name, string) for each string a loop over a literal tuple or list binds to a name."""
    if not isinstance(iterable, (ast.Tuple, ast.List)):
        return
    for item in iterable.elts:
        yield from _bound_strings(target, item)


def _bound_strings(target: ast.expr, value: ast.expr) -> Iterator[tuple[str, str]]:
    if isinstance(target, ast.Name):
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            yield target.id, value.value
    elif isinstance(target, ast.Tuple) and isinstance(value, (ast.Tuple, ast.List)):
        for part, held in zip(target.elts, value.elts, strict=False):
            yield from _bound_strings(part, held)


def _objects(node: ast.expr, scope: _Scope) -> set[str]:
    """The dotted pivot names an attribute chain on a name the scope holds reaches."""
    parts = list[str]()
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name) or node.id not in scope.objects:
        return set()
    return {".".join([held, *reversed(parts)]) for held in scope.objects[node.id]}


def _strings(node: ast.expr, scope: _Scope) -> set[str]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return {node.value}
    if isinstance(node, ast.Name):
        return scope.strings.get(node.id, set())
    return set()


def _call_uses(node: ast.Call, scope: _Scope) -> Iterator[tuple[str, str]]:
    """(kind, name) for a ``setattr``/``delattr`` on a pivot object, or for a call that passes a
    pivot object and a string naming a private attribute (``getattr``, ``hasattr``, a helper)."""
    func = node.func
    if isinstance(func, ast.Name) and func.id in ("setattr", "delattr") and node.args:
        attributes = _strings(node.args[1], scope) if len(node.args) > 1 else set[str]()
        for target in _objects(node.args[0], scope):
            for attribute in attributes or {"<dynamic>"}:
                yield "assign", f"{target}.{attribute}"
        return
    for index, arg in enumerate(node.args):
        for target in _objects(arg, scope):
            for other, named in enumerate(node.args):
                if other == index:
                    continue
                for attribute in _strings(named, scope):
                    if attribute.isidentifier() and _private(attribute):
                        yield "read", f"{target}.{attribute}"


def _node_uses(node: ast.AST, scope: _Scope) -> Iterator[tuple[str, str]]:
    """(kind, name) for each private use the node itself makes."""
    if isinstance(node, ast.Import):
        for alias in node.names:
            if _in_package(alias.name) and (name := _first_private(alias.name)):
                yield "import", name
    elif isinstance(node, ast.ImportFrom):
        if node.level or not node.module or not _in_package(node.module):
            return
        for alias in node.names:
            if name := _first_private(f"{node.module}.{alias.name}"):
                yield "import", name
    elif isinstance(node, ast.Attribute):
        for full in _objects(node, scope):
            if isinstance(node.ctx, (ast.Store, ast.Del)):
                yield "assign", full
            elif _private(node.attr) and _first_private(full.rsplit(".", 1)[0]) is None:
                yield "read", full
    elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
        for held in scope.objects.get(node.id, set()):
            if name := _first_private(held):
                yield "read", name
    elif isinstance(node, ast.Call):
        if (module := _imported_module(node)) and (name := _first_private(module)):
            yield "import", name
        yield from _call_uses(node, scope)


def _bindings(call: ast.Call, function: _Function, scope: _Scope) -> _Scope | None:
    """The scope of ``function``'s body as ``call`` enters it: each parameter holds what the
    argument it binds holds. None when no argument is a pivot object."""
    arguments = function.args
    positional = [a.arg for a in (*arguments.posonlyargs, *arguments.args)]
    named = {*positional, *(a.arg for a in arguments.kwonlyargs)}
    pairs = list(zip(positional, call.args, strict=False))
    pairs += [(k.arg, k.value) for k in call.keywords if k.arg in named]
    objects = {param: found for param, arg in pairs if (found := _objects(arg, scope))}
    if not objects:
        return None
    strings = {param: found for param, arg in pairs if (found := _strings(arg, scope))}
    return scope.overlaid(objects, strings)


def _with_placeholders_named(text: str) -> str:
    """``text`` with each distinct template placeholder (``_PLACEHOLDER``) replaced by a name of
    its own, ``PLACEHOLDER_1``, ``PLACEHOLDER_2`` and so on by first appearance, so two
    placeholders never read as one variable. A placeholder holds no newline, so no line moves."""
    found = dict.fromkeys(match.group(0) for match in _PLACEHOLDER.finditer(text))
    names = {held: f"{_PLACEHOLDER_NAME}_{index}" for index, held in enumerate(found, 1)}
    return _PLACEHOLDER.sub(lambda match: names[match.group(0)], text)


def _parse_program(text: str) -> ast.Module | Exception:
    """``text`` parsed as a program: as it stands, else with its template placeholders named
    (``_with_placeholders_named``); the error of the second parse when neither parses."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        with contextlib.suppress(*_PARSE_ERRORS):
            return ast.parse(text)
        try:
            return ast.parse(_with_placeholders_named(text))
        except _PARSE_ERRORS as error:
            return error


def _docstrings(tree: ast.Module) -> set[int]:
    """The ids of the string constants the AST marks as docstrings: the first statement of the
    module's, a class's or a function's body."""
    found = set[int]()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        first = node.body[0] if node.body else None
        if (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        ):
            found.add(id(first.value))
    return found


def _programs(tree: ast.Module) -> tuple[list[tuple[ast.Module, int]], list[str]]:
    """The file's program and each program a string literal of it holds, each with its line
    offset, and the line and reason of each string program this scan cannot read, whose uses
    would go unlisted. A string is read with its indentation removed (``textwrap.dedent``), as
    the file that runs it elsewhere writes it, and parsed by ``_parse_program``; a docstring is
    never read. One that does not parse is a program this scan cannot read when any of its
    lines imports pivot (``_PIVOT_IMPORT``)."""
    programs = [(tree, 0)]
    unparsed = list[str]()
    docstrings = _docstrings(tree)
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Constant) and isinstance(node.value, str)):
            continue
        if id(node) in docstrings or "\n" not in node.value or _PACKAGE not in node.value:
            continue
        text = textwrap.dedent(node.value)
        inner = _parse_program(text)
        if isinstance(inner, Exception):
            if _PIVOT_IMPORT.search(text):
                reason = f"{type(inner).__name__}: {inner}"
                unparsed.append(f"line {node.lineno}: a string that imports pivot: {reason}")
            continue
        if _imports_pivot(inner):
            held, held_unparsed = _programs(inner)
            programs += [(program, offset + node.lineno - 1) for program, offset in held]
            unparsed += held_unparsed
    return programs, unparsed


def _imports_pivot(tree: ast.Module) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(_in_package(a.name) for a in node.names):
            return True
        if isinstance(node, ast.ImportFrom) and not node.level and _in_package(node.module or ""):
            return True
        if isinstance(node, ast.Call) and _imported_module(node):
            return True
    return False


def scan_file(path: str, programs: list[tuple[ast.Module, int]]) -> list[Use]:
    """Every private use in the file at ``path``, whose programs (``_programs``) are
    ``programs``."""
    uses = set[Use]()
    for program, offset in programs:
        scope = _file_scope(program)
        functions = dict[str, list[_Function]]()
        for node in ast.walk(program):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                functions.setdefault(node.name, []).append(node)
        for node in ast.walk(program):
            for kind, name in _node_uses(node, scope):
                uses.add(Use(path, offset + getattr(node, "lineno", 0), kind, name))
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
                continue
            for function in functions.get(node.func.id, []):
                entered = _bindings(node, function, scope)
                if entered is None:
                    continue
                for inner in ast.walk(function):
                    for kind, name in _node_uses(inner, entered):
                        uses.add(Use(path, offset + getattr(inner, "lineno", 0), kind, name))
    return sorted(uses)


def _walk_private(name: str) -> bool:
    return name.startswith(f"{_WALK_MODULE}.") and _first_private(name) is not None


def split(uses: list[Use]) -> tuple[list[Use], list[Use]]:
    """(the uses that watch the fingerprint walk, every other use): see the module docstring."""
    watchers = {use.path for use in uses if use.kind == "assign" and _walk_private(use.name)}
    walk = [use for use in uses if use.path in watchers and _walk_private(use.name)]
    other = [use for use in uses if not (use.path in watchers and _walk_private(use.name))]
    return walk, other


def _tracked_python_files(root: pathlib.Path) -> list[str]:
    listed = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z", "--", "*.py"],
        capture_output=True,
        text=True,
        check=True,
    )
    return sorted(path for path in listed.stdout.split("\0") if path)


def _section(title: str, uses: list[Use]) -> str:
    files = len({use.path for use in uses})
    lines = [f"{title}: {len(uses)} in {files} file{'' if files == 1 else 's'}"]
    lines += [f"{use.path}:{use.line}  {use.kind}  {use.name}" for use in uses]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("repository", type=pathlib.Path, help="the git repository to scan")
    args = parser.parse_args(argv)
    root: pathlib.Path = args.repository

    try:
        paths = [path for path in _tracked_python_files(root) if not _is_test(path)]
    except (OSError, subprocess.CalledProcessError) as error:
        print(f"UNKNOWN: cannot list the tracked Python files of {root}: {error}")
        return 2
    unparsed = list[str]()
    importing = 0
    uses = list[Use]()
    for path in paths:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse((root / path).read_bytes(), filename=path)
        except (*_PARSE_ERRORS, OSError) as error:
            unparsed.append(f"{path}: {error}")
            continue
        programs, unparsed_strings = _programs(tree)
        unparsed += [f"{path}: {reason}" for reason in unparsed_strings]
        if any(_imports_pivot(program) for program, _ in programs):
            importing += 1
            uses += scan_file(path, programs)

    print(f"Scanned {len(paths)} tracked Python files outside tests; {importing} import pivot.")
    if unparsed:
        print("UNKNOWN: these files could not be read or parsed, so their uses were not read:")
        print("\n".join(unparsed))
        return 2
    if importing == 0:
        print(f"UNKNOWN: no tracked Python file outside tests under {root} imports pivot.")
        return 2
    walk, other = split(uses)
    print()
    print(_section("Uses that watch the fingerprint walk", walk))
    print()
    print(_section("Other private uses", other))
    return 1 if other else 0


if __name__ == "__main__":
    sys.exit(main())
