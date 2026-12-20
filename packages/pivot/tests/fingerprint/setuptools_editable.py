"""setuptools' editable finder as setuptools generates it for an editable install
(`setuptools.command.editable_wheel._FINDER_TEMPLATE` of setuptools 80.9.0, copied verbatim as
`FINDER_TEMPLATE`), rendered with a table of top-level names and installed as the `.pth` line
setuptools writes installs it: in this process (`install`), or in a site directory that a
`sitecustomize` adds in every interpreter (`site_directory`). Beside it, the finder an editables
install (hatchling's) puts on `sys.meta_path`, `RedirectingFinder`, which maps a name to a file
and answers whether or not the file stands (`redirector_site_directory`)."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pathlib
    import types

    import pytest

FINDER_TEMPLATE = """\
from __future__ import annotations
import sys
from importlib.machinery import ModuleSpec, PathFinder
from importlib.machinery import all_suffixes as module_suffixes
from importlib.util import spec_from_file_location
from itertools import chain
from pathlib import Path

MAPPING: dict[str, str] = {mapping!r}
NAMESPACES: dict[str, list[str]] = {namespaces!r}
PATH_PLACEHOLDER = {name!r} + ".__path_hook__"


class _EditableFinder:  # MetaPathFinder
    @classmethod
    def find_spec(cls, fullname: str, path=None, target=None) -> ModuleSpec | None:  # type: ignore
        # Top-level packages and modules (we know these exist in the FS)
        if fullname in MAPPING:
            pkg_path = MAPPING[fullname]
            return cls._find_spec(fullname, Path(pkg_path))

        # Handle immediate children modules (required for namespaces to work)
        # To avoid problems with case sensitivity in the file system we delegate
        # to the importlib.machinery implementation.
        parent, _, child = fullname.rpartition(".")
        if parent and parent in MAPPING:
            return PathFinder.find_spec(fullname, path=[MAPPING[parent]])

        # Other levels of nesting should be handled automatically by importlib
        # using the parent path.
        return None

    @classmethod
    def _find_spec(cls, fullname: str, candidate_path: Path) -> ModuleSpec | None:
        init = candidate_path / "__init__.py"
        candidates = (candidate_path.with_suffix(x) for x in module_suffixes())
        for candidate in chain([init], candidates):
            if candidate.exists():
                return spec_from_file_location(fullname, candidate)
        return None


class _EditableNamespaceFinder:  # PathEntryFinder
    @classmethod
    def _path_hook(cls, path) -> type[_EditableNamespaceFinder]:
        if path == PATH_PLACEHOLDER:
            return cls
        raise ImportError

    @classmethod
    def _paths(cls, fullname: str) -> list[str]:
        paths = NAMESPACES[fullname]
        if not paths and fullname in MAPPING:
            paths = [MAPPING[fullname]]
        # Always add placeholder, for 2 reasons:
        # 1. __path__ cannot be empty for the spec to be considered namespace.
        # 2. In the case of nested namespaces, we need to force
        #    import machinery to query _EditableNamespaceFinder again.
        return [*paths, PATH_PLACEHOLDER]

    @classmethod
    def find_spec(cls, fullname: str, target=None) -> ModuleSpec | None:  # type: ignore
        if fullname in NAMESPACES:
            spec = ModuleSpec(fullname, None, is_package=True)
            spec.submodule_search_locations = cls._paths(fullname)
            return spec
        return None

    @classmethod
    def find_module(cls, _fullname) -> None:
        return None


def install():
    if not any(finder == _EditableFinder for finder in sys.meta_path):
        sys.meta_path.append(_EditableFinder)

    if not NAMESPACES:
        return

    if not any(hook == _EditableNamespaceFinder._path_hook for hook in sys.path_hooks):
        # PathEntryFinder is needed to create NamespaceSpec without private APIS
        sys.path_hooks.append(_EditableNamespaceFinder._path_hook)
    if PATH_PLACEHOLDER not in sys.path:
        sys.path.append(PATH_PLACEHOLDER)  # Used just to trigger the path hook
"""


def module_name(distribution: str) -> str:
    """The name of the finder module setuptools generates for `distribution`, version 0.1."""
    return f"__editable___{distribution}_0_1_finder"


def render(
    distribution: str,
    mapping: dict[str, str],
    namespaces: dict[str, list[str]] | None = None,
) -> str:
    """The finder module's text for `distribution`, mapping each top-level name to the path of
    its package or module without its suffix, and naming each namespace package `namespaces`
    holds with its paths (none by default)."""
    return FINDER_TEMPLATE.format(
        name=f"__editable__.{distribution}-0.1", mapping=mapping, namespaces=namespaces or {}
    )


def install(
    monkeypatch: pytest.MonkeyPatch,
    distribution: str,
    mapping: dict[str, str],
    namespaces: dict[str, list[str]] | None = None,
) -> types.ModuleType:
    """The finder module of `distribution`, loaded and installed in this process as its `.pth`
    line installs it, each import-system list it changes put back after the test."""
    name = module_name(distribution)
    module = importlib.util.module_from_spec(importlib.machinery.ModuleSpec(name, None))
    exec(compile(render(distribution, mapping, namespaces), name, "exec"), vars(module))
    monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    monkeypatch.setattr(sys, "path_hooks", list(sys.path_hooks))
    monkeypatch.setattr(sys, "path", list(sys.path))
    module.install()
    return module


def site_directory(
    directory: pathlib.Path,
    distribution: str,
    mapping: dict[str, str],
    namespaces: dict[str, list[str]] | None = None,
) -> str:
    """The text of a `sitecustomize` that adds `directory` as a site directory, into which this
    writes the finder module of `distribution` and the `.pth` file that installs it, as an
    editable install's build leaves them."""
    directory.mkdir(parents=True, exist_ok=True)
    name = module_name(distribution)
    (directory / f"{name}.py").write_text(render(distribution, mapping, namespaces))
    (directory / f"__editable__.{distribution}-0.1.pth").write_text(
        f"import {name}; {name}.install()\n"
    )
    return f"import site\nsite.addsitedir({str(directory)!r})\n"


# editables' `editables.redirector.RedirectingFinder` (editables 0.5), as the module an editables
# install generates loads it, with its map filled and installed.
REDIRECTOR_TEMPLATE = """\
import importlib.abc
import importlib.util
import sys


class RedirectingFinder(importlib.abc.MetaPathFinder):
    _redirections = {{}}

    @classmethod
    def map_module(cls, name, path):
        cls._redirections[name] = path

    @classmethod
    def find_spec(cls, fullname, path=None, target=None):
        if "." in fullname:
            return None
        if path is not None:
            return None
        try:
            redir = cls._redirections[fullname]
        except KeyError:
            return None
        return importlib.util.spec_from_file_location(fullname, redir)

    @classmethod
    def install(cls):
        for finder in sys.meta_path:
            if finder == cls:
                return
        sys.meta_path.append(cls)

    @classmethod
    def invalidate_caches(cls):
        pass


RedirectingFinder.install()
for _name, _path in {mapping!r}.items():
    RedirectingFinder.map_module(_name, _path)
"""


def redirector_site_directory(directory: pathlib.Path, mapping: dict[str, str]) -> str:
    """The text of a `sitecustomize` that adds `directory` as a site directory, into which this
    writes the module of an editables install that maps each name of `mapping` to its file and
    the `.pth` file that loads it."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "_editable_impl_gen.py").write_text(REDIRECTOR_TEMPLATE.format(mapping=mapping))
    (directory / "_editable_impl_gen.pth").write_text("import _editable_impl_gen\n")
    return f"import site\nsite.addsitedir({str(directory)!r})\n"
