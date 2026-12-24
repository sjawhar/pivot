"""The parent's lookup of an archive the run's writes restore, on one thread
(`restored_load.Overlay._archive_spec`): a directory cache of its own, which zipimport's code over
Pivot's namespaces reads while the lookup runs (`restored_archive._cache`), so that the lookup
changes nothing another thread, or the program after it, sees in Pivot's process. Program code that
runs inside the lookup and reads or edits zipimport's directory cache, or asks `pkgutil`, acts on
that process as it stands (the case of a finder that is not Python's own). Only Pivot's own process
imports this module: a child's overlay serves zipimport's real cache
(`restored_archive.serve_data`)."""

import types
import zipimport
from typing import Any

from pivot import restored_archive

# zipimport's functions and its finder class's namespace as Pivot's process holds them when it
# imports this module, before any code of the program runs (`_program_runs`)
_FUNCTIONS = tuple(
    (name, value)
    for name, value in vars(zipimport).items()
    if isinstance(value, types.FunctionType)
)
_FINDER = dict(vars(zipimport.zipimporter))


def _program_runs() -> bool:
    """Whether code of the program can run inside a lookup: a zipimport function or a method of
    its finder is no longer zipimport's own. No other code of the program runs at a point of the
    lookup the run's lookup shares."""
    names = vars(zipimport)
    if any(names.get(name) is not value for name, value in _FUNCTIONS):
        return True
    finder = vars(zipimport.zipimporter)
    return len(finder) != len(_FINDER) or any(
        finder.get(name) is not value for name, value in _FINDER.items()
    )


class _Scope:
    """One thread's parent lookup (`restored_archive.Scope`)."""

    __slots__: "tuple[str, ...]" = ("cache", "program_runs")

    def __init__(self, program_runs: bool) -> None:
        self.cache: dict[str, Any] = {}
        self.program_runs: bool = program_runs


class _Lookups:
    """The parent's lookups (`restored_load.Lookups`), each on its own thread. A lookup started
    inside another on the same thread, by Pivot's own lookup code, shares the outer's scope."""

    def standing(self) -> object:
        """This thread's lookup, None where none runs on it."""
        return getattr(restored_archive.LOOKUP, "scope", None)

    def enter(self) -> None:
        """Start a lookup on this thread where none runs on it."""
        if self.standing() is None:
            restored_archive.LOOKUP.scope = _Scope(_program_runs())

    def leave(self, standing: object) -> None:
        """End this thread's lookup where `standing`, read before `enter`, is None. Asked of the
        state, not of what `enter` did, so it also undoes an `enter` an interrupt cut short."""
        if standing is None and self.standing() is not None:
            del restored_archive.LOOKUP.scope


LOOKUPS = _Lookups()
