"""The parent's lookup of an archive the run's writes restore, on one thread
(`restored_load.Overlay._archive_spec`): a directory cache of its own, which zipimport's code over
Pivot's namespaces reads while the lookup runs (`restored_archive._cache`), so that the lookup
changes nothing another thread, or the program after it, sees in Pivot's process. Program code that
runs inside the lookup and reads or edits zipimport's directory cache, or asks `pkgutil`, acts on
that process as it stands (the case of a finder that is not Python's own). Only Pivot's own process
imports this module, which an overlay takes as its `lookups` (`restored_load.Lookups`): a child's
overlay serves zipimport's real cache (`restored_archive.serve_data`)."""

from typing import Any

from pivot import restored_archive


class _Scope:
    """One thread's parent lookup (`restored_archive.Scope`)."""

    __slots__: "tuple[str, ...]" = ("cache",)

    def __init__(self) -> None:
        self.cache: dict[str, Any] = {}


def enter() -> None:
    """Start a lookup on this thread, with a directory cache of its own: a scope left standing
    where an interrupt cut its lookup's `leave` short gives way to it, so no lookup reads another's
    table."""
    restored_archive.LOOKUP.scope = _Scope()


def leave() -> None:
    """End this thread's lookup, where one stands."""
    if getattr(restored_archive.LOOKUP, "scope", None) is not None:
        del restored_archive.LOOKUP.scope
