"""Whose C code the process has. What this opens by itself, only the library hears."""

from __future__ import annotations

import sys
import types
from collections.abc import Callable, Mapping
from typing import Any

from incremental_watch._places import COMPILED, STANDARD_LIBRARY

# Without the code that a module can put there.
_names_in: Callable[[types.ModuleType], Mapping[str, Any]] = vars(types.ModuleType)[
    "__dict__"
].__get__
THE_C_LIBRARY = "the C library"
UNHEARD = "C code that was loaded can have read files, and nobody hears it: {}"
_looked_at: set[str] = set()
_owners: dict[str, None] = {}
_OPEN_FILES = {"_dbm", "_gdbm"}  # the only ones of Python's that open what a project names
# Python's own that open files, some of them by themselves, for `_ways`.
_OF_PYTHON = {
    **{"_ctypes": "ctypes", "_curses": "curses", "_sqlite3": "sqlite3", "_ssl": "ssl"},
    "readline": "readline",
}
_of_python: set[str] = set()


def package(name: str, file: object) -> str | None:
    """Whose this compiled module is, or None: it is Python's own, or a part of a package that is
    named for another one."""
    if name in _OPEN_FILES:
        return "dbm"
    if name.endswith("__mypyc") or not isinstance(file, str) or _is_of_python(file):
        return None
    return name.partition(".")[0]


def loaded(owner: str) -> None:
    """The process has C code of this package, or this shared library."""
    _owners[owner] = None


def _look() -> None:
    for name in sys.modules.keys() - _looked_at:
        if name in _OF_PYTHON:
            _of_python.add(_OF_PYTHON[name])
        _looked_at.add(name)
        module: Any = sys.modules.get(name)
        is_module = issubclass(type(module), types.ModuleType)  # and does not only say so
        file = _names_in(module).get("__file__") if is_module else None
        is_compiled = isinstance(file, str) and file.endswith(COMPILED)
        if (is_compiled or name in _OPEN_FILES) and (owner := package(name, file)):
            loaded(owner)


def owners() -> list[str]:
    """Whose C code the process has, with what of Python's own opens files."""
    _look()
    return ["c" if owner == THE_C_LIBRARY else owner for owner in (*_owners, *_of_python)]


def unheard() -> str | None:
    """The packages with C code, without Python's own, in words for the user."""
    _look()
    names = ", ".join(sorted(_owners))
    return UNHEARD.format(names) if names else None


def _is_of_python(file: str) -> bool:
    return file.startswith(STANDARD_LIBRARY) and "-packages/" not in file
