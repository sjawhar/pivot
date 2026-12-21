from __future__ import annotations

import ast
import pathlib

from pivot import storage

# The storage package, whose modules the test reads
_STORAGE = pathlib.Path(storage.__file__).parent

# The modules outside storage that storage reads: those below it, which do not decide stages.
# The decision walk (``explain``, ``status``, ``decision_inputs``), the executor, the engine and
# the CLI import storage at run time, so storage importing one of them, even for a type under
# TYPE_CHECKING, ties storage to the layer above it.
_BELOW = frozenset(
    {
        "pivot.config",
        "pivot.config.io",
        "pivot.display",
        "pivot.exceptions",
        "pivot.fingerprint",
        "pivot.gc_guard",
        "pivot.git",
        "pivot.ignore",
        "pivot.inline_settle",
        "pivot.loaders",
        "pivot.metrics",
        "pivot.path_policy",
        "pivot.path_walk",
        "pivot.project",
        "pivot.read_warnings",
        "pivot.registry",
        "pivot.remote.protocol",
        "pivot.restored_load",
        "pivot.run_history",
        "pivot.state_dir",
        "pivot.types",
        "pivot.yaml_config",
    }
)


def _helper_imported(path: pathlib.Path) -> set[str]:
    """Each module of ``pivot`` the module at ``path`` imports, anywhere in it, a
    ``TYPE_CHECKING`` block included: ``from pivot import x`` imports ``pivot.x``, and
    ``from pivot.x import y`` imports ``pivot.x.y`` where that is a module, else ``pivot.x``; a
    relative import names its module from the package of ``path``."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    package = ["pivot", *path.parent.relative_to(_STORAGE.parent).parts]
    found = set[str]()
    for node in ast.walk(tree):
        match node:
            case ast.Import(names=names):
                found.update(alias.name for alias in names)
            case ast.ImportFrom(module=module, level=level, names=names):
                base = package[: len(package) - level + 1] if level else []
                parent = ".".join([*base, *([module] if module else [])])
                for alias in names:
                    named = f"{parent}.{alias.name}"
                    found.add(named if _is_module(named) else parent)
            case _:
                pass
    return {name for name in found if name == "pivot" or name.startswith("pivot.")}


def _is_module(name: str) -> bool:
    """Whether ``name`` names a module or package of pivot's source."""
    parts = name.split(".")
    if parts[0] != "pivot":
        return False
    source = _STORAGE.parent.joinpath(*parts[1:])
    return source.with_suffix(".py").is_file() or (source / "__init__.py").is_file()


def test_no_storage_module_imports_a_module_above_storage() -> None:
    """Each import, by a module of ``pivot.storage``, of a pivot module outside storage that is
    not below it (``_BELOW``), as ``file: module``: none."""
    paths = sorted(_STORAGE.rglob("*.py"))
    assert _STORAGE / "cache.py" in paths, f"no storage source under {_STORAGE}"

    above = [
        f"{path.relative_to(_STORAGE.parent)}: {module}"
        for path in paths
        for module in sorted(_helper_imported(path))
        if module != "pivot.storage"
        and not module.startswith("pivot.storage.")
        and module not in _BELOW
    ]

    assert above == [], (
        "storage reads only the modules below it; move what it needs from these into storage "
        + f"or below it: {above}"
    )
