"""The stubs in ``typings/`` name only what ``packages/incremental-python`` gives.

The type check runs without that package installed, so it reads the stubs alone, and a function
that the package renames or drops would still type-check. Here each name of a stub is looked up in
the package's source: ``__all__`` of ``incremental_watch``, and the functions that ``src/lib.rs``
adds to the module."""

from __future__ import annotations

import ast
import pathlib
import re

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
_PACKAGE = _REPO_ROOT / "packages" / "incremental-python"


def _stub_names(name: str) -> set[str]:
    tree = ast.parse((_REPO_ROOT / "typings" / name / "__init__.pyi").read_text("utf-8"))
    return {
        node.name
        for node in tree.body
        if isinstance(node, ast.FunctionDef | ast.ClassDef) and not node.name.startswith("_")
    }


def test_the_stub_of_incremental_watch_names_only_what_the_package_exports() -> None:
    tree = ast.parse((_PACKAGE / "incremental_watch" / "__init__.py").read_text("utf-8"))
    (exported,) = [
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "__all__" for target in node.targets)
    ]
    stubbed = _stub_names("incremental_watch")

    assert stubbed, "the stub names nothing"
    assert stubbed <= set(exported), sorted(stubbed - set(exported))


def test_the_stub_of_incremental_python_names_only_what_the_module_adds() -> None:
    source = (_PACKAGE / "src" / "lib.rs").read_text("utf-8")
    added = {found[1] for found in re.finditer(r"wrap_pyfunction!\((?:\w+::)*(\w+),", source)}
    stubbed = _stub_names("incremental_python")

    assert added, "no function found in src/lib.rs"
    assert stubbed <= added, sorted(stubbed - added)
