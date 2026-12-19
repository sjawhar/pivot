"""The two forms of a path, and the stored paths a path is, lies inside or holds in them.

A path's forms are its absolute normalized path and its resolved path through a view
(``state_dir.View.resolve``: on the disk ``os.path.realpath``, which resolves a missing path's
existing ancestors; in a prediction, as realpath resolves it once the run's earlier writes are
made), so a path that reaches another through a symlink meets it in its resolved form, and one
whose symlink the run removes first does not. A ``pygtrie.Trie`` keyed by ``Path.parts`` decides
containment, never a string prefix: ``data-backup/x`` is not inside ``data``.

Two of its callers compose their own order of forms and questions from these primitives, and
say which: the missing tracked files a stage reads (``engine.graph.get_runnable_stages``,
``_tracked_file_errors``), and the stage outputs a missing tracked path overlaps
(``ownership.tracked_output_refusal``). The paths a ``--checkout-missing`` restore creates
(``engine.graph``'s ``_restore_creates``) take only the forms and the trie from here
(``forms``, ``forms_trie``) and ask their own question there: whether a path is or holds a
restored path, or lies inside one whose restore creates it. A prediction's hash of a directory
that holds a restored path (``explain.RestoredTracked``) keys each by its resolved directory
(``parts_trie``).
"""

from __future__ import annotations

import pathlib
from typing import TYPE_CHECKING

import pygtrie

if TYPE_CHECKING:
    from collections.abc import Iterable

    from pivot import state_dir


def forms(view: state_dir.View, path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """Absolute normalized ``path`` and its resolved form through ``view``
    (``View.resolve``), in that order."""
    return path, view.resolve(path)


def parts_trie[V](entries: Iterable[tuple[pathlib.Path, V]]) -> pygtrie.Trie[V]:
    """A trie of ``entries``, each path keyed by its ``Path.parts`` to its value; of entries
    with the same parts, the last one's value stays."""
    return pygtrie.Trie((path.parts, value) for path, value in entries)


def forms_trie(view: state_dir.View, paths: Iterable[str]) -> pygtrie.Trie[str]:
    """A trie of the absolute normalized ``paths``, each keyed by the parts of both its forms
    through ``view`` (``forms``) to the path itself; where a form of one path is a form of an
    earlier one, the later path stays."""
    return parts_trie((form, path) for path in paths for form in forms(view, pathlib.Path(path)))


def enclosing[V](trie: pygtrie.Trie[V], *paths: pathlib.Path) -> V | None:
    """The value of the outermost stored path of ``trie`` that is or holds a path of ``paths``:
    of ``paths``, in their order, the first that a stored path is or holds decides. None for
    none."""
    for path in paths:
        step = trie.shortest_prefix(path.parts)
        if step is not None and step.is_set:
            return trie[step.key]
    return None


def held[V: (str, pathlib.Path)](trie: pygtrie.Trie[V], *paths: pathlib.Path) -> list[V]:
    """For each path of ``paths`` that holds a stored path of ``trie``, the values of the stored
    paths it is or holds; each value once, sorted in its type's order: a ``str`` by character, a
    ``pathlib.Path`` by its parts (``a/x`` before ``a-1`` as paths, after it as strings)."""
    return sorted(
        {
            value
            for path in paths
            if trie.has_subtrie(path.parts)
            for value in trie.values(prefix=path.parts)
        }
    )


def overlapping[V: (str, pathlib.Path)](trie: pygtrie.Trie[V], *paths: pathlib.Path) -> V | None:
    """``enclosing`` of ``paths``, else the first value ``held`` gives for them, else None:
    "is or lies inside" is asked of every path of ``paths`` before "holds" is."""
    found = enclosing(trie, *paths)
    if found is not None:
        return found
    inside = held(trie, *paths)
    return inside[0] if inside else None
