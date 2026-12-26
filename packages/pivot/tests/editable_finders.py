"""Editable installs' import finders as the installed packages make them, for the tests that
install one.

- setuptools' editable finder: the module that the installed setuptools renders
  (`setuptools.command.editable_wheel`) for an editable install of a distribution at version 0.1,
  mapping each top-level name to the path of its package or module without its suffix, installed
  as the `.pth` line setuptools writes installs it.
- The ``editables`` package's `RedirectingFinder`, mapping each name to its file, installed by the
  bootstrap module that `editables.EditableProject` writes.

Each goes into this process (`install_setuptools`, `install_editables`), or into a site directory
that a ``sitecustomize`` adds in every interpreter started with it on ``PYTHONPATH``
(`setuptools_site`, `editables_site`). With ``under_cwd``, a site directory's table holds each path
relative to the working directory, and each interpreter makes it absolute under the directory it
starts in, so a copy of a project, whose commands start in the copy, finds the copy's files."""

from __future__ import annotations

import importlib
import importlib.machinery
import importlib.util
import sys
from typing import TYPE_CHECKING

import editables
from editables import redirector

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Mapping
    from types import ModuleType

    import pytest

# The version an editable install of each distribution here has, which names its finder's files
_VERSION = "0.1"

# Run after the site directory's `.pth` line installed setuptools' finder
_SETUPTOOLS_UNDER_CWD = """\
import os
import sys

_finder = sys.modules[{module!r}]
_finder.MAPPING = {{name: os.path.join(os.getcwd(), path) for name, path in _finder.MAPPING.items()}}
_finder.NAMESPACES = {{
    name: [os.path.join(os.getcwd(), path) for path in paths]
    for name, paths in _finder.NAMESPACES.items()
}}
"""

# Run after the site directory's `.pth` line imported editables' bootstrap module
_EDITABLES_UNDER_CWD = """\
import os

from editables import redirector

_redirections = redirector.RedirectingFinder._redirections
_redirections.update({name: os.path.join(os.getcwd(), path) for name, path in _redirections.items()})
"""


def _editable_wheel() -> ModuleType:
    """setuptools' `editable_wheel` command module, which writes an editable install's finder.
    Loaded by the tests that install that finder, not by each module that imports this one, and
    read by name: setuptools' type stubs leave out the private names read here."""
    return importlib.import_module("setuptools.command.editable_wheel")


def _setuptools_name(distribution: str) -> str:
    """The name setuptools gives the finder of an editable install of ``distribution``, from
    which it names the finder's module (`_TopLevelFinder.template_vars`)."""
    return f"__editable__.{distribution}-{_VERSION}.finder"


def setuptools_module(distribution: str) -> str:
    """The name of the finder module setuptools writes for an editable install of
    ``distribution``."""
    name: str = _editable_wheel()._normalization.safe_identifier(_setuptools_name(distribution))
    return name


def setuptools_text(
    distribution: str,
    mapping: Mapping[str, str],
    namespaces: Mapping[str, list[str]] | None = None,
) -> str:
    """The finder module the installed setuptools writes for an editable install of
    ``distribution``, mapping each top-level name of ``mapping`` to the path of its package or
    module without its suffix, and naming each namespace package of ``namespaces`` with its paths
    (none by default)."""
    text: str = _editable_wheel()._finder_template(
        _setuptools_name(distribution), dict(mapping), dict(namespaces or {})
    )
    return text


def install_setuptools(
    monkeypatch: pytest.MonkeyPatch,
    distribution: str,
    mapping: Mapping[str, str],
    namespaces: Mapping[str, list[str]] | None = None,
) -> ModuleType:
    """The finder module of ``distribution`` (`setuptools_text`), loaded and installed in this
    process as its `.pth` line installs it, each import-system list it changes put back after
    the test."""
    name = setuptools_module(distribution)
    module = importlib.util.module_from_spec(importlib.machinery.ModuleSpec(name, None))
    exec(compile(setuptools_text(distribution, mapping, namespaces), name, "exec"), vars(module))
    monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    monkeypatch.setattr(sys, "path_hooks", list(sys.path_hooks))
    monkeypatch.setattr(sys, "path", list(sys.path))
    module.install()
    return module


def _site(directory: pathlib.Path) -> str:
    """The text of a ``sitecustomize`` that adds ``directory`` as a site directory."""
    return f"import site\nsite.addsitedir({str(directory)!r})\n"


def setuptools_site(
    directory: pathlib.Path,
    distribution: str,
    mapping: Mapping[str, str],
    namespaces: Mapping[str, list[str]] | None = None,
    *,
    under_cwd: bool = False,
) -> str:
    """Write into ``directory`` the finder module of ``distribution`` (`setuptools_text`) and
    the `.pth` file that installs it, as an editable install's build leaves them, and return the
    text of a ``sitecustomize`` that adds ``directory`` as a site directory. With ``under_cwd``,
    each path of ``mapping`` and ``namespaces`` is relative to the working directory, which that
    ``sitecustomize`` makes absolute under the directory each interpreter starts in."""
    directory.mkdir(parents=True, exist_ok=True)
    module = setuptools_module(distribution)
    (directory / f"{module}.py").write_text(setuptools_text(distribution, mapping, namespaces))
    (directory / f"__editable__.{distribution}-{_VERSION}.pth").write_text(
        f"import {module}; {module}.install()\n"
    )
    return _site(directory) + (_SETUPTOOLS_UNDER_CWD.format(module=module) if under_cwd else "")


def _editables_project(project: str, mapping: Mapping[str, str]) -> editables.EditableProject:
    """``editables``' editable project ``project``, mapping each name of ``mapping`` to its file.
    The map is set without `EditableProject.map`, which requires each file to stand: a test maps
    a file that its run restores later."""
    made = editables.EditableProject(project, ".")
    made.redirections.update(mapping)
    return made


def install_editables(
    monkeypatch: pytest.MonkeyPatch, project: str, mapping: Mapping[str, str]
) -> None:
    """``editables``' `RedirectingFinder`, mapping each name of ``mapping`` to its file,
    installed in this process by the bootstrap module an editables install of ``project``
    writes; the finder's map and `sys.meta_path` put back after the test."""
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    monkeypatch.setattr(redirector.RedirectingFinder, "_redirections", {})
    made = _editables_project(project, mapping)
    exec(compile(made.bootstrap_file(), made.bootstrap_name, "exec"), {})


def editables_site(
    directory: pathlib.Path,
    project: str,
    mapping: Mapping[str, str],
    *,
    under_cwd: bool = False,
) -> str:
    """Write into ``directory`` the files an editables install of ``project`` puts in a site
    directory (`EditableProject.files`: its bootstrap module, mapping each name of ``mapping`` to
    its file, and the `.pth` file that imports it), and return the text of a ``sitecustomize``
    that adds ``directory`` as a site directory. With ``under_cwd``, each path of ``mapping`` is
    relative to the working directory, which that ``sitecustomize`` makes absolute under the
    directory each interpreter starts in."""
    directory.mkdir(parents=True, exist_ok=True)
    for name, content in _editables_project(project, mapping).files():
        (directory / name).write_text(content)
    return _site(directory) + (_EDITABLES_UNDER_CWD if under_cwd else "")
