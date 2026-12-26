"""The parent's lookup of an archive through Pivot's own loader (`restored_archive.Loader`), on one
thread (`restored_load.Overlay._archive_spec`): every archive the path hooks take, unless the
program replaced zipimport code on the data path, and one a held finder no path hook makes reads
once the run's writes change it. Each such lookup has a directory cache of its own
(`restored_archive.LOOKUP`), which zipimport's code over Pivot's namespaces reads while the lookup
runs (`restored_archive._cache`), holding a copy of the archive's table made for that lookup, which
zipimport's code over the finder the lookup hands the program reads there
(`restored_archive.spec_from_table`): nothing the program does through zipimport's methods of that
finder, or the entries they give, during the lookup or after it, reaches another lookup, on this
thread or another, an edit around an entry's refusal of sets and deletions excepted, an accepted
limit (`entry.__dict__[...]`, `vars(entry)[...]`, `object.__setattr__` or `object.__delattr__` on
the entry; `restored_archive._Entry`). Program code that runs inside the lookup and reads or edits
zipimport's directory cache itself, or asks `pkgutil`, acts on that process as it stands (the case
of a finder that is not Python's own). Only Pivot's own process imports this module, which an
overlay takes as its `lookups` (`restored_load.Lookups`): a child's overlay serves zipimport's real
cache (`restored_archive.serve_data`), which its lookups share as the run's imports do."""

from pivot import restored_archive


def enter() -> None:
    """Start a lookup on this thread, with a directory cache of its own: a cache left standing
    where an interrupt cut its lookup's `leave` short gives way to it, so no lookup reads another's
    table."""
    restored_archive.LOOKUP.cache = {}


def leave() -> None:
    """End this thread's lookup, where one stands."""
    if getattr(restored_archive.LOOKUP, "cache", None) is not None:
        del restored_archive.LOOKUP.cache
