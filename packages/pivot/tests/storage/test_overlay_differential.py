"""A seeded differential test of a prediction's model of the workspace against the disk the run's
writes leave.

Each case is a seed. It draws a scratch project (a user's directories, files, sidecars and
symlinks, among them links into the outputs and out of them, perhaps one directory or file with
a mode of its own, perhaps stale bytecode of a module a restore then writes beside it, and a
stages directory that is a link into an output), cache entries (files, and directories with and
without a whole-directory tree), and a sequence of steps: restores in each checkout mode and
order, a directory restored whole or member by member, and removals of files, directories and
links, below and above a restore. The prediction takes every step first,
as a walk does before the run writes anything: each restore through the checks a stage's restore
makes before its call (``cache.restore_preflight_problem``), then ``cache.restore_problem`` and
``workspace.Foreseen.restore``, each removal through ``cache.remove_output_problem`` and
``workspace.Foreseen.remove``. It then answers, for every path the sequence touched and each
directory above it: the view's reads (a link's text, ``View.readlink``; this user's access,
``View.access``; whether this user can write in a directory, ``View.writable``; a directory's
hash, ``cache.hash_directory``, as a stage's read of it hashes it), the removal model of a
removal there (``removal.clear_problem``), the ownership check of a replacement there
(``ownership.find_output_overlaps``), the lock listing of the stages directory
(``lock.stage_lock_files``, ``lock.instance_files``, ``lock.find_orphaned_locks``) and the reads of
the parent's and a child's import backends (``view_finder.ViewBackend``, and
``restored_records.RecordsBackend`` over ``view_finder.overlay_records``). The run then takes the
same steps on the disk (the same checks, then ``cache.restore_from_cache``;
``cache.remove_output_checked``), and the disk answers each read; a removal is made for real on
a copy of the project at the same path. Each answer of the prediction must equal the disk's. A
failing seed is shrunk by one pass over its steps, last first, dropping each step without which
its first mismatch stays.

``PIVOT_DIFFERENTIAL_SEEDS=N`` (or ``A:B``) runs seeds 0 to N-1 (A to B-1) of the full grid beside
the fixed seeds; a range that is empty or reaches past the grid fails
``test_overlay_differential_fixed_seeds_cover_every_step_kind``.
"""

from __future__ import annotations

import contextlib
import errno
import functools
import os
import pathlib
import random
import shutil
import stat
import sys
from typing import TYPE_CHECKING, Literal, NamedTuple, Protocol, cast

import pytest

from pivot import config, exceptions, path_walk, restored_records, types, view_finder
from pivot import state_dir as state_dir_mod
from pivot.storage import (
    cache,
    disk,
    listing,
    lock,
    ownership,
    regular_file,
    removal,
    restore_record,
    workspace,
)
from tests import helpers

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator


# =============================================================================
# Cases
# =============================================================================


_COPY = config.CheckoutMode.COPY
_HARDLINK = config.CheckoutMode.HARDLINK
_SYMLINK = config.CheckoutMode.SYMLINK

_MODES = (
    (_COPY,),
    (_HARDLINK,),
    (_SYMLINK,),
    (_HARDLINK, _SYMLINK, _COPY),
    (_SYMLINK, _HARDLINK, _COPY),
)
"""Each checkout order a restore takes: each mode alone, the default order, and symlink first."""

_TARGETS = ("w/a", "w/b", "w/a/b", "w/a/c", "w/b/c", "w/a/b/c")
"""The output paths a step names, relative to the project: few, so steps meet each other."""

_TOPS = ("w/a", "w/b")
"""The top output paths, where the user's project may hold a directory of its own."""

_DIRECTORIES = ("b", "c")
_LEAVES = ("x.py", "y.pvt", "b.pvt", "T@x.lock", "T@x=o.listing", "T@x.incremental", "f", "b", "c")
"""A cached directory's names: a module, sidecars (``b.pvt`` claims a directory ``b`` beside it),
an instance's lock, listing and restart proof, and names that are a file in one directory and a
directory in another."""

_STAGES = frozenset({"T", "b/T", "c/T"})
"""The mapped stages whose instances the lock listing looks for in the stages directory."""


class _Content(NamedTuple):
    """A cache entry: a file (one member at the empty relpath) or a directory."""

    files: tuple[tuple[str, bytes, bool], ...]
    """Each file by its relpath, with its bytes and executable bit."""
    empty_dirs: tuple[str, ...]
    tree: bool
    """Whether the cache holds the directory's whole-directory tree, which a symlink-first restore
    links whole."""

    @property
    def directory(self) -> bool:
        return self.files[0][0] != ""


class _Entry(NamedTuple):
    """An entry of the project before the run, a user's: a directory, a file or a symlink."""

    relpath: str
    kind: Literal["dir", "file", "link"]
    data: str = ""
    """A file's text or a symlink's target."""
    mode: int | None = None
    """The mode the user gave it, where not the one it is made with."""


class _Step(NamedTuple):
    kind: Literal["restore", "remove"]
    relpath: str
    content: int = -1
    """The restored cache entry, by its index; -1 for a removal."""
    modes: tuple[config.CheckoutMode, ...] = ()


class _Case(NamedTuple):
    seed: int
    layout: tuple[_Entry, ...]
    contents: tuple[_Content, ...]
    steps: tuple[_Step, ...]


def _below(path: str, above: str) -> bool:
    """Whether the relpath ``path`` lies strictly inside ``above``."""
    return path.startswith(f"{above}/")


def _conflicts(relpath: str, taken: Iterable[str]) -> bool:
    """Whether ``relpath`` is, or lies inside, or holds, a relpath of ``taken``."""
    return any(
        relpath == other or _below(relpath, other) or _below(other, relpath) for other in taken
    )


def _helper_content(rng: random.Random, seed: int, index: int) -> _Content:
    """A cache entry: a file, or a directory of two to five files and perhaps an empty one."""
    if rng.random() < 0.3:
        return _Content(((("", f"{seed}:{index}\n".encode(), rng.random() < 0.2)),), (), False)
    files = dict[str, tuple[bytes, bool]]()
    while len(files) < 2 or (len(files) < 5 and rng.random() < 0.6):
        depth = rng.randint(0, 2)
        parts = [rng.choice(_DIRECTORIES) for _ in range(depth)]
        relpath = "/".join([*parts, rng.choice(_LEAVES)])
        if not _conflicts(relpath, files):
            files[relpath] = (f"{seed}:{index}:{relpath}\n".encode(), rng.random() < 0.2)
    empty = rng.choice(("c", "b/c", "e", ""))
    empty_dirs = (empty,) if empty and not _conflicts(empty, files) else ()
    return _Content(
        tuple((relpath, data, isexec) for relpath, (data, isexec) in sorted(files.items())),
        empty_dirs,
        rng.random() < 0.5,
    )


def _helper_layout(rng: random.Random) -> tuple[_Entry, ...]:
    """The user's project before the run: ``ext``, data outside every output; at each top output
    path nothing, a stale directory (holding a sidecar or a link out to ``ext``), a link to
    ``ext`` or a file; perhaps a link from ``ext`` into an output; and the stages directory, a
    link into an output or a directory of its own."""
    entries = [
        _Entry("w", "dir"),
        _Entry(".pivot", "dir"),
        _Entry("ext", "dir"),
        _Entry("ext/b", "dir"),
        _Entry("ext/b/c", "file", "user"),
        _Entry("ext/x.py", "file", "user"),
        _Entry("ext/b.pvt", "file", "user sidecar"),
    ]
    for top in _TOPS:
        match rng.choice(("none", "dir", "link", "file")):
            case "dir":
                entries.extend(
                    (_Entry(top, "dir"), _Entry(f"{top}/b", "dir"), _Entry(f"{top}/b/c", "file"))
                )
                if rng.random() < 0.5:
                    entries.append(_Entry(f"{top}/y.pvt", "file", "user sidecar"))
                if rng.random() < 0.5:
                    entries.append(_Entry(f"{top}/c", "link", "../../ext"))
            case "link":
                entries.append(_Entry(top, "link", rng.choice(("../ext", "../ext/b"))))
            case "file":
                entries.append(_Entry(top, "file", "stale"))
            case _:
                pass
    if rng.random() < 0.5:
        entries.append(_Entry("ext/into", "link", "../w/a/b"))
    if rng.random() < 0.7:
        entries.append(_Entry(".pivot/stages", "link", f"../{rng.choice(_TARGETS)}"))
    else:
        entries.extend((_Entry(".pivot/stages", "dir"), _Entry(".pivot/stages/T@y.lock", "file")))
    return tuple(entries)


def _member_paths(content: _Content) -> list[str]:
    """Each file of a cached directory and each directory on the way to one, by its relpath."""
    found = dict[str, None]()
    for relpath, _data, _isexec in content.files:
        parts = relpath.split("/")
        found.update(("/".join(parts[:depth]), None) for depth in range(1, len(parts) + 1))
    found.update((relpath, None) for relpath in content.empty_dirs)
    return list(found)


def _helper_steps(
    rng: random.Random, contents: tuple[_Content, ...], layout: tuple[_Entry, ...]
) -> tuple[_Step, ...]:
    """Three to seven steps, aimed below and above the restores and removals before them."""
    restored = list[tuple[str, _Content]]()
    removed = list[str]()
    user = [entry.relpath for entry in layout if entry.relpath.startswith(("w/", "ext/"))]
    steps = list[_Step]()
    for _ in range(rng.randint(3, 7)):
        if not restored or rng.random() < 0.55:
            draw = rng.random()
            directories = [(path, c) for path, c in restored if c.directory]
            if directories and draw < 0.35:
                path, content = rng.choice(directories)
                target = f"{path}/{rng.choice(_member_paths(content))}"
            elif removed and draw < 0.55:
                target = f"{rng.choice(removed)}/{rng.choice(('b', 'x.py', 'y.pvt'))}"
            else:
                target = rng.choice(_TARGETS)
            index = rng.randrange(len(contents))
            steps.append(_Step("restore", target, index, rng.choice(_MODES)))
            restored.append((target, contents[index]))
            continue
        draw = rng.random()
        path, content = rng.choice(restored)
        if content.directory and draw < 0.5:
            target = f"{path}/{rng.choice(_member_paths(content))}"
        elif draw < 0.65:
            target = path.rpartition("/")[0]
        elif draw < 0.8:
            target = path
        else:
            target = rng.choice([*_TARGETS, *user])
        steps.append(_Step("remove", target))
        removed.append(target)
    return tuple(steps)


_USER_MODES = (("dir", 0o555), ("file", 0o444), ("file", 0o755))
"""The modes a user's entry may hold: a directory this user cannot write in, which a removal in
it makes writable first and a restore into it is refused by; a read-only file; an executable
one."""


def _helper_mode(rng: random.Random, layout: tuple[_Entry, ...]) -> tuple[_Entry, ...]:
    """``layout`` with, half the time, one of the user's directories or files in ``w`` or
    ``ext`` given a mode of ``_USER_MODES``."""
    if rng.random() < 0.5:
        return layout
    kind, mode = rng.choice(_USER_MODES)
    held = [
        index
        for index, entry in enumerate(layout)
        if entry.kind == kind and entry.relpath.startswith(("w/", "ext/"))
    ]
    if not held:
        return layout
    index = rng.choice(held)
    return (*layout[:index], layout[index]._replace(mode=mode), *layout[index + 1 :])


_BYTECODE = f"x.{sys.implementation.cache_tag}.pyc"
"""The name of the bytecode an import caches of the module ``x.py`` in ``__pycache__`` beside
it, unoptimized (``importlib.util.cache_from_source``)."""


def _helper_bytecode(
    rng: random.Random,
    layout: tuple[_Entry, ...],
    contents: tuple[_Content, ...],
    steps: tuple[_Step, ...],
) -> tuple[tuple[_Entry, ...], tuple[_Step, ...]]:
    """``layout`` and ``steps`` with, half the time, stale bytecode of ``x.py`` in one of the
    user's directories at a top output path, its ``__pycache__`` perhaps one this user cannot
    write in, and a last restore of a cached file as that directory's ``x.py``, which removes
    that bytecode."""
    tops = [entry.relpath for entry in layout if entry.kind == "dir" and entry.relpath in _TOPS]
    files = [index for index, content in enumerate(contents) if not content.directory]
    if rng.random() < 0.5 or not tops or not files:
        return layout, steps
    top = rng.choice(tops)
    cached = (
        _Entry(f"{top}/__pycache__", "dir", mode=rng.choice((None, 0o555))),
        _Entry(f"{top}/__pycache__/{_BYTECODE}", "file", "stale bytecode"),
    )
    restore = _Step("restore", f"{top}/x.py", rng.choice(files), rng.choice(_MODES))
    return (*layout, *cached), (*steps, restore)


def _helper_nested_writes(
    rng: random.Random,
    layout: tuple[_Entry, ...],
    contents: tuple[_Content, ...],
    steps: tuple[_Step, ...],
) -> tuple[tuple[_Entry, ...], tuple[_Content, ...], tuple[_Step, ...]]:
    """Draw both nested write orders under an independent directory, so later unrelated
    writes cannot erase the final hash's evidence of their order."""
    root = f"ordering{rng.randrange(3)}"
    parent, child = rng.sample(("a", "b", "c"), 2)
    directory = _Content(
        ((f"{child}/leaf", b"removed\n", False), ("kept", b"kept\n", False)), (), False
    )
    file = _Content((("", b"restored\n", False),), (), False)
    directory_index, file_index = len(contents), len(contents) + 1
    layout = (
        *layout,
        _Entry(root, "dir"),
        _Entry(f"{root}/gone", "dir"),
        _Entry(f"{root}/gone/old", "file", "old"),
    )
    steps = (
        *steps,
        _Step("restore", f"{root}/{parent}", directory_index, rng.choice(_MODES)),
        _Step("remove", f"{root}/{parent}/{child}"),
        _Step("remove", f"{root}/gone"),
        _Step("restore", f"{root}/gone/new", file_index, rng.choice(_MODES)),
    )
    return layout, (*contents, directory, file), steps


def _case(seed: int) -> _Case:
    """Draw a reproducible workspace, then modes, bytecode and independent nested write orders
    without changing the earlier random choices."""
    rng = random.Random(seed)
    contents = tuple(_helper_content(rng, seed, index) for index in range(rng.randint(2, 4)))
    layout = _helper_layout(rng)
    steps = _helper_steps(rng, contents, layout)
    layout = _helper_mode(rng, layout)
    layout, steps = _helper_bytecode(rng, layout, contents, steps)
    if seed % 3 == 1:
        layout, contents, steps = _helper_nested_writes(rng, layout, contents, steps)
    return _Case(seed, layout, contents, steps)


def _features(case: _Case) -> set[str]:
    """What the case's steps and layout exercise, for the coverage of the fixed seeds."""
    links = {entry.relpath: entry.data for entry in case.layout if entry.kind == "link"}
    found = set[str]()
    restored = list[str]()
    removed = list[str]()
    for step in case.steps:
        if step.kind == "restore":
            content = case.contents[step.content]
            found.add(f"order:{'+'.join(mode.value for mode in step.modes)}")
            if not content.directory:
                found.add("restore:file")
            elif content.tree and step.modes[0] is _SYMLINK:
                found.add("restore:directory-whole")
            else:
                found.add("restore:directory-member-wise")
            if step.relpath in links:
                found.add("restore:over-a-user-link")
            if any(_below(step.relpath, path) for path in removed):
                found.add("restore:below-a-removal")
            if any(_below(step.relpath, path) for path in restored):
                found.add("restore:below-a-restore")
            restored.append(step.relpath)
            continue
        if any(_below(step.relpath, path) for path in restored):
            found.add("removal:below-a-restore")
        if any(_below(path, step.relpath) for path in restored):
            found.add("removal:above-a-restore")
        if step.relpath in links:
            found.add("removal:a-user-link")
        removed.append(step.relpath)
    if "ext/into" in links:
        found.add("link:into-an-output")
    if any(relpath.count("/") > 1 and relpath.startswith("w/") for relpath in links):
        found.add("link:out-of-an-output")
    stages = links.get(".pivot/stages")
    if stages is not None and any(
        stages.removeprefix("../") == path or _below(stages.removeprefix("../"), path)
        for path in restored
    ):
        found.add("stages:inside-a-restore")
    found.update(f"mode:{entry.kind}" for entry in case.layout if entry.mode is not None)
    sources = {
        entry.relpath.replace(f"/__pycache__/{_BYTECODE}", "/x.py")
        for entry in case.layout
        if entry.relpath.endswith(f"/__pycache__/{_BYTECODE}")
    }
    if any(step.kind == "restore" and step.relpath in sources for step in case.steps):
        found.add("restore:beside-stale-bytecode")
    found.update(_write_orders(case.steps))
    return found


def _write_orders(steps: tuple[_Step, ...]) -> set[str]:
    """Each order of a write and a later one of the other kind inside its path, where no step
    between them writes at or above the outer path, which replaces the outer write, and no step
    after them writes at, above or below the inner path, so the hash of the outer one still
    shows both: a restore, then a removal below it; a removal, then a restore below it."""
    found = set[str]()
    for index, outer in enumerate(steps):
        later = steps[index + 1 :]
        for position, inner in enumerate(later):
            if inner.kind == outer.kind or not _below(inner.relpath, outer.relpath):
                continue
            if any(
                step.relpath == outer.relpath or _below(outer.relpath, step.relpath)
                for step in later[:position]
            ):
                continue
            if any(_conflicts(step.relpath, (inner.relpath,)) for step in later[position + 1 :]):
                continue
            found.add(
                "order:restore-then-remove-below"
                if outer.kind == "restore"
                else "order:remove-then-restore-below"
            )
    return found


_FEATURES = frozenset(
    {
        *(f"order:{'+'.join(mode.value for mode in modes)}" for modes in _MODES),
        "restore:file",
        "restore:directory-whole",
        "restore:directory-member-wise",
        "restore:over-a-user-link",
        "restore:below-a-removal",
        "restore:below-a-restore",
        "restore:beside-stale-bytecode",
        "order:restore-then-remove-below",
        "order:remove-then-restore-below",
        "removal:below-a-restore",
        "removal:above-a-restore",
        "removal:a-user-link",
        "link:into-an-output",
        "link:out-of-an-output",
        "stages:inside-a-restore",
        "mode:dir",
        "mode:file",
    }
)

_FULL = range(1_000_000)
"""Every seed: the full grid ``PIVOT_DIFFERENTIAL_SEEDS`` takes a range of."""

_FIXED = (1, 2, 3, 4, 5, 9, 11, 12, 18, 31, 34)
"""The seeds the normal test job runs, which between them exercise each of ``_FEATURES``."""


# =============================================================================
# The scratch project and cache
# =============================================================================


class _Scratch(NamedTuple):
    base: pathlib.Path
    """The real path holding the project and the cache, by which every answer names a path."""
    root: pathlib.Path
    state_dir: pathlib.Path
    cache_dir: pathlib.Path
    records: tuple[types.HashInfo, ...]
    members: tuple[listing.DirListing | None, ...]


def _helper_build(base: pathlib.Path, case: _Case) -> _Scratch:
    """The case's cache entries in a cache of their own, and its project as the user left it."""
    base.mkdir(parents=True)
    base = pathlib.Path(os.path.realpath(base))
    root = base / "proj"
    cache_dir = base / "cache" / "files"
    records = list[types.HashInfo]()
    members = list[listing.DirListing | None]()
    for index, content in enumerate(case.contents):
        source = base / "staging" / str(index)
        if content.directory:
            for relpath, data, isexec in content.files:
                written = source / relpath
                written.parent.mkdir(parents=True, exist_ok=True)
                written.write_bytes(data)
                written.chmod(0o755 if isexec else 0o644)
            for relpath in content.empty_dirs:
                (source / relpath).mkdir(parents=True)
        else:
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_bytes(content.files[0][1])
            source.chmod(0o755 if content.files[0][2] else 0o644)
        record = cache.save_to_cache(
            source, cache_dir, checkout_mode=_SYMLINK if content.tree else _COPY
        )
        records.append(record)
        members.append(
            cache.cached_listing(cache_dir, record, published=None) if "nfiles" in record else None
        )
        removal.clear_path(source)
    for entry in case.layout:
        path = root / entry.relpath
        match entry.kind:
            case "dir":
                path.mkdir(parents=True)
            case "file":
                path.write_text(entry.data)
            case "link":
                path.symlink_to(entry.data)
    for entry in case.layout:
        if entry.mode is not None:
            (root / entry.relpath).chmod(entry.mode)
    return _Scratch(base, root, root / ".pivot", cache_dir, tuple(records), tuple(members))


def _helper_checks_nothing(entry: pathlib.Path) -> None:
    """The swap check of a replacement that finds nothing of a user's: the ownership check is
    compared on its own (``ownership.find_output_overlaps``)."""
    del entry


def _touched(case: _Case, scratch: _Scratch) -> list[pathlib.Path]:
    """Every path the case touches and each directory above it up to the project: each step's
    path, each member a restore of a directory writes, the user's entries in the outputs, each
    user's symlink and the stages directory."""
    relpaths = {".pivot/stages": None}
    for entry in case.layout:
        if entry.relpath.startswith("w/") or entry.kind == "link":
            relpaths[entry.relpath] = None
    for step in case.steps:
        relpaths[step.relpath] = None
        if step.kind == "restore" and case.contents[step.content].directory:
            relpaths.update(
                (f"{step.relpath}/{member}", None)
                for member in _member_paths(case.contents[step.content])
            )
    for relpath in list(relpaths):
        parts = relpath.split("/")
        relpaths.update(("/".join(parts[:depth]), None) for depth in range(1, len(parts)))
    # The state directory holds the run's restore locks, which no prediction models
    relpaths.pop(".pivot", None)
    return [scratch.root / relpath for relpath in sorted(relpaths)]


def _shown(path: str | os.PathLike[str], base: pathlib.Path) -> str:
    """``path`` relative to the scratch base where it lies inside it, else as given (a relative
    symlink target)."""
    text = os.fspath(path)
    if not os.path.isabs(text):
        return text
    held = pathlib.Path(text)
    return held.relative_to(base).as_posix() if held.is_relative_to(base) else text


def _outcome(error: BaseException | None) -> tuple[str, int | None] | None:
    """What a step or a removal meets: nothing, or the error it raises (the run), or gives (its
    model)."""
    if error is None:
        return None
    return (type(error).__name__, error.errno if isinstance(error, OSError) else None)


def _raised(error: OSError) -> tuple[str, str, int | None]:
    """A model's answer where it raises the error it should give: no outcome of the run's."""
    return ("model raised", type(error).__name__, error.errno)


# =============================================================================
# Reads
# =============================================================================


_ENTRY_KINDS = frozenset({stat.S_IFDIR, stat.S_IFLNK, stat.S_IFREG})
_MISSING = ("missing",)
_ABSENT = ("no answer",)


def _failed(error: OSError) -> tuple[object, ...]:
    """An error's answer: an entry missing (``ENOENT``, or ``ENOTDIR`` on the way) is one."""
    if error.errno in (errno.ENOENT, errno.ENOTDIR):
        return _MISSING
    return ("error", error.errno)


def _entry(mode: int) -> tuple[int, int]:
    """A status's answer: its file type and its owner's bits, the only bits the run's checks
    read (``View.access``, ``View.writable``)."""
    return stat.S_IFMT(mode), stat.S_IMODE(mode) & stat.S_IRWXU


def _status(read: Callable[[pathlib.Path], os.stat_result], path: pathlib.Path) -> object:
    try:
        return _entry(read(path).st_mode)
    except OSError as error:
        return _failed(error)


def _names(read: Callable[[pathlib.Path], list[str]], path: pathlib.Path) -> object:
    try:
        return tuple(sorted(read(path)))
    except OSError as error:
        return _failed(error)


def _read(read: Callable[[pathlib.Path], object], path: pathlib.Path) -> object:
    try:
        return read(path)
    except OSError as error:
        return _failed(error)


class _Reads(Protocol):
    """One side's reads of the workspace: the prediction's view, or the disk."""

    def lexists(self, path: pathlib.Path) -> bool: ...
    def lstat(self, path: pathlib.Path) -> os.stat_result: ...
    def stat(self, path: pathlib.Path) -> os.stat_result: ...
    def readlink(self, path: pathlib.Path) -> str: ...
    def is_file(self, path: pathlib.Path) -> bool: ...
    def listdir(self, path: pathlib.Path) -> list[str]: ...
    def read_bytes(self, path: pathlib.Path) -> bytes: ...
    def resolve(self, path: pathlib.Path) -> pathlib.Path: ...
    def realpath(self, path: pathlib.Path) -> str: ...
    def access(self, path: pathlib.Path, mode: int) -> bool: ...
    def writable(self, path: pathlib.Path) -> bool: ...
    def hash(self, path: pathlib.Path) -> listing.HashedDirectory: ...


class _ViewReads:
    """The prediction's reads: through its view and its model of the cache."""

    def __init__(self, view: workspace.Foreseen, published: cache.Published) -> None:
        self.view: workspace.Foreseen = view
        self.published: cache.Published = published

    def lexists(self, path: pathlib.Path) -> bool:
        return self.view.lexists(path)

    def lstat(self, path: pathlib.Path) -> os.stat_result:
        return self.view.lstat(path)

    def stat(self, path: pathlib.Path) -> os.stat_result:
        return self.view.stat(path)

    def readlink(self, path: pathlib.Path) -> str:
        return self.view.readlink(path)

    def is_file(self, path: pathlib.Path) -> bool:
        return state_dir_mod.is_file_lenient(self.view, path)

    def listdir(self, path: pathlib.Path) -> list[str]:
        return self.view.listdir(path)

    def read_bytes(self, path: pathlib.Path) -> bytes:
        return workspace.read_bytes(self.view, path, self.published)

    def resolve(self, path: pathlib.Path) -> pathlib.Path:
        return self.view.resolve(path)

    def realpath(self, path: pathlib.Path) -> str:
        return self.view.realpath(os.fspath(path))

    def access(self, path: pathlib.Path, mode: int) -> bool:
        return self.view.access(path, mode)

    def writable(self, path: pathlib.Path) -> bool:
        return self.view.writable(path)

    def hash(self, path: pathlib.Path) -> listing.HashedDirectory:
        return cache.hash_directory(
            path, view=self.view, cache_dir=self.published.cache_dir, published=self.published
        )


class _DiskReads:
    """The disk's own reads, after the run's writes; a directory's hash as the run makes it."""

    def __init__(self, cache_dir: pathlib.Path) -> None:
        self.cache_dir: pathlib.Path = cache_dir

    def lexists(self, path: pathlib.Path) -> bool:
        return os.path.lexists(path)

    def lstat(self, path: pathlib.Path) -> os.stat_result:
        return os.lstat(path)

    def stat(self, path: pathlib.Path) -> os.stat_result:
        return os.stat(path)

    def readlink(self, path: pathlib.Path) -> str:
        return os.readlink(path)

    def is_file(self, path: pathlib.Path) -> bool:
        return os.path.isfile(path)

    def listdir(self, path: pathlib.Path) -> list[str]:
        return os.listdir(path)

    def read_bytes(self, path: pathlib.Path) -> bytes:
        return path.read_bytes()

    def resolve(self, path: pathlib.Path) -> pathlib.Path:
        return pathlib.Path(os.path.realpath(path))

    def realpath(self, path: pathlib.Path) -> str:
        return os.path.realpath(path)

    def access(self, path: pathlib.Path, mode: int) -> bool:
        return state_dir_mod.effective_access(path, mode)

    def writable(self, path: pathlib.Path) -> bool:
        return state_dir_mod.effective_access(path, os.W_OK | os.X_OK)

    def hash(self, path: pathlib.Path) -> listing.HashedDirectory:
        return cache.hash_directory(path, view=disk.DISK, cache_dir=self.cache_dir, published=None)


type _Answers = dict[tuple[str, str], object]


_LINK = (stat.S_IFLNK, stat.S_IRWXU)


def _where(
    read: Callable[[pathlib.Path], str | pathlib.Path], path: pathlib.Path, base: pathlib.Path
) -> object:
    """A path a read gives (a resolution, a symlink's target), as ``_shown`` names it."""
    found = _read(read, path)
    return _shown(found, base) if isinstance(found, (str, pathlib.Path)) else found


def _hashed(read: Callable[[pathlib.Path], listing.HashedDirectory], path: pathlib.Path) -> object:
    """A directory hash's answer: its hash, with each file and empty directory its listing
    holds, or the error it raises."""
    try:
        hashed = read(path)
    except OSError as error:
        return _failed(error)
    except exceptions.UnreadableLinkError:
        return ("unreadable link",)
    members = hashed["listing"]
    return (
        hashed["record"]["hash"],
        tuple(entry["relpath"] for entry in members["files"]),
        tuple(members["empty_dirs"]),
    )


def _helper_reads(reads: _Reads, paths: Iterable[pathlib.Path], base: pathlib.Path) -> _Answers:
    """Each read of each path: whether an entry stands, its status and its target's, its
    target as a symlink, whether it is a file, its names as a directory, a file's bytes, its
    resolution, this user's access to it, and, of a directory, whether this user can write in
    it and its hash."""
    found: _Answers = {}
    for path in paths:
        shown = _shown(path, base)
        found["lexists", shown] = _read(reads.lexists, path)
        status = _status(reads.lstat, path)
        found["lstat", shown] = status
        if status == _LINK:
            found["readlink", shown] = _where(reads.readlink, path, base)
        followed = _status(reads.stat, path)
        found["stat", shown] = followed
        found["is_file", shown] = _read(reads.is_file, path)
        found["listdir", shown] = _names(reads.listdir, path)
        if isinstance(followed, tuple) and followed[0] == stat.S_IFREG:
            found["bytes", shown] = _read(reads.read_bytes, path)
        found["resolve", shown] = _where(reads.resolve, path, base)
        found["realpath", shown] = _where(reads.realpath, path, base)
        found["access", shown] = tuple(
            reads.access(path, mode) for mode in (os.R_OK, os.W_OK, os.X_OK)
        )
        if isinstance(followed, tuple) and followed[0] == stat.S_IFDIR:
            found["writable", shown] = reads.writable(path)
            found["hash", shown] = _hashed(reads.hash, path)
    return found


class _Backend(Protocol):
    """An import lookup's backend (``restored_load.Backend``): the parent's, or a child's."""

    def entry(self, path: str) -> tuple[int | None, bool, bool]: ...
    def link(self, path: str) -> str: ...
    def searchable(self, path: str) -> tuple[bool, bool]: ...
    def listdir(self, path: str) -> list[str]: ...
    def read_bytes(self, path: str) -> bytes: ...


class _BackendReads:
    """A backend's reads of a path as an import lookup makes them (``restored_load.Overlay``):
    each component's entry and link, and a directory's names or a file's bytes only at the path
    the shared realpath walk reaches through them."""

    def __init__(self, backend: _Backend) -> None:
        self.backend: _Backend = backend

    def status(self, path: str) -> object:
        try:
            mode = self.backend.entry(path)[0]
        except OSError as error:
            return _failed(error)
        return _MISSING if mode is None else _entry(mode)

    def link(self, path: pathlib.Path) -> str:
        return self.backend.link(os.fspath(path))

    def resolution(self, path: pathlib.Path) -> path_walk.PathResolution:
        backend = self.backend
        return path_walk.resolve_path(
            os.fspath(path), True, backend.entry, backend.link, backend.searchable, None
        )

    def listdir(self, path: pathlib.Path) -> list[str]:
        return self.backend.listdir(os.fspath(path))

    def read_bytes(self, path: pathlib.Path) -> bytes:
        return self.backend.read_bytes(os.fspath(path))


def _unreached(resolution: path_walk.PathResolution) -> tuple[object, ...]:
    """The answer of a read past a lookup the walk does not finish: the error that stops it."""
    return _failed(OSError(resolution.looked or errno.ENOENT, ""))


def _helper_backend_reads(
    backend: _Backend, paths: Iterable[pathlib.Path], base: pathlib.Path
) -> _Answers:
    """The reads an import lookup makes of each path through ``backend``, each where the shared
    realpath walk reaches as the lookup asks it: the entry in its resolved directory and its
    target as a symlink; the status of what the whole path reaches, the names of a directory
    and the bytes of a file there."""
    reads = _BackendReads(backend)
    found: _Answers = {}
    for path in paths:
        shown = _shown(path, base)
        try:
            directory = reads.resolution(path.parent)
            resolution = reads.resolution(path)
        except OSError as error:
            for check in ("lstat", "resolve", "stat", "listdir"):
                found[check, shown] = _raised(error)
            continue
        if directory.reached:
            placed = os.path.join(directory.path, path.name)
            status = reads.status(placed)
            found["lstat", shown] = status
            if status == _LINK:
                found["readlink", shown] = _where(reads.link, pathlib.Path(placed), base)
        else:
            found["lstat", shown] = _unreached(directory)
        found["resolve", shown] = _shown(resolution.path, base)
        if not resolution.reached:
            found["stat", shown] = found["listdir", shown] = _unreached(resolution)
            continue
        reached = pathlib.Path(resolution.path)
        followed = reads.status(resolution.path)
        found["stat", shown] = followed
        kind = followed[0] if isinstance(followed, tuple) else None
        found["listdir", shown] = (
            _names(reads.listdir, reached) if kind == stat.S_IFDIR else _MISSING
        )
        if kind == stat.S_IFREG:
            found["bytes", shown] = _read(reads.read_bytes, reached)
    return found


def _overlaps(
    root: pathlib.Path,
    path: pathlib.Path,
    published: cache.Published,
    view: state_dir_mod.View,
    base: pathlib.Path,
) -> object:
    """What a replacement of ``path`` would remove of a user's, as reads through ``view`` find,
    or the error the check raises."""
    try:
        found = ownership.find_output_overlaps(
            root, [ownership.stage_output(path)], published=published, view=view
        )
    except OSError as error:
        return ("raises", type(error).__name__, error.errno)
    return tuple(
        sorted(
            ("unreadable", _shown(overlap["unreadable_dir"], base))
            if "unreadable_dir" in overlap
            else (
                "sidecar",
                _shown(overlap["pvt_path"], base),
                None if overlap["tracked_path"] is None else _shown(overlap["tracked_path"], base),
            )
            for overlap in found
        )
    )


def _lock_listing(
    stages_dir: pathlib.Path, view: state_dir_mod.View, base: pathlib.Path
) -> _Answers:
    """The stages directory's lock files, instances and orphaned files, listed through
    ``view``."""
    shown = _shown(stages_dir, base)
    lock_files = lock.stage_lock_files(stages_dir, view)
    instances = lock.instance_files([stages_dir], _STAGES, view)
    return {
        ("locks.lock_files", shown): tuple(
            sorted((name, _shown(path, base)) for name, path in lock_files.items())
        ),
        ("locks.instances", shown): tuple(
            sorted(
                (name, tuple(_shown(path, base) for path in paths))
                for name, paths in instances.items()
            )
        ),
        ("locks.orphaned", shown): tuple(lock.find_orphaned_locks(stages_dir, set[str](), view)),
    }


def _disk_entries(path: pathlib.Path) -> list[pathlib.Path]:
    """``path`` and every entry under it, a symlink not entered, as a removal deletes them."""
    try:
        mode = os.lstat(path).st_mode
    except OSError:
        return []
    found = [path]
    if stat.S_ISDIR(mode):
        for name in os.listdir(path):
            found.extend(_disk_entries(path / name))
    return found


def _removal_answer(
    problem: OSError | None, removed: Iterable[pathlib.Path], base: pathlib.Path
) -> object:
    return (_outcome(problem), tuple(sorted(_shown(path, base) for path in removed)))


@contextlib.contextmanager
def _project_copy(root: pathlib.Path) -> Iterator[None]:
    """The project replaced by a copy of itself at the same path for the block, so a removal
    made in it meets what it would meet in the project; the project put back after."""
    kept = root.with_name(f"{root.name}.kept")
    os.rename(root, kept)
    try:
        shutil.copytree(kept, root, symlinks=True)
        yield
    finally:
        removal.clear_path(root)
        os.rename(kept, root)


# =============================================================================
# The prediction and the run
# =============================================================================


def _reaches_cache(parent: pathlib.Path, scratch: _Scratch) -> bool:
    """Whether a step in ``parent``, as it resolves, writes in the cache: through a directory a
    restore linked as the cache's whole tree. No step of a run is drawn there."""
    return not parent.is_relative_to(scratch.root)


class _Prediction(NamedTuple):
    """A prediction's view and model of the cache once it took the case's steps, what it says
    of each step, and which steps it took: each one but where it would write in the cache."""

    view: workspace.Foreseen
    published: cache.Published
    steps: _Answers
    taken: list[bool]


def _helper_foresee(case: _Case, scratch: _Scratch) -> _Prediction:
    """The prediction of the case's steps, made before the run writes anything: of a restore,
    the checks a stage's restore makes before its call, then the call (both of
    ``store.WorkspaceStore.restore_problem``'s predictions)."""
    view = workspace.Foreseen.empty()
    foreseen = cache.ForeseenRestores({}, view, scratch.state_dir)
    published = cache.Published(scratch.cache_dir)
    found: _Answers = {}
    taken = list[bool]()
    for index, step in enumerate(case.steps):
        path = scratch.root / step.relpath
        taken.append(not _reaches_cache(view.resolve(path.parent), scratch))
        if not taken[-1]:
            continue
        key = ("step", f"{index} {step.kind} {step.relpath}")
        if step.kind == "restore":
            record = scratch.records[step.content]
            stale_cleanup = workspace.Effects.none()
            try:
                restored = cache.restore_preflight_problem(
                    path,
                    record,
                    scratch.cache_dir,
                    foreseen,
                    checkout_modes=list(step.modes),
                    stale_cleanup=stale_cleanup,
                )
                if restored is None:
                    restored = cache.restore_problem(
                        path,
                        record,
                        scratch.cache_dir,
                        foreseen,
                        published=published,
                        members=scratch.members[step.content],
                        checkout_modes=list(step.modes),
                        before_swap=_helper_checks_nothing,
                        stale_cleanup=stale_cleanup,
                    )
            except OSError as error:
                found[key] = _raised(error)
                continue
            if isinstance(restored, restore_record.Restored):
                view.restore(path, restored)
                found[key] = None
            else:
                found[key] = _outcome(restored)
            continue
        removed = list[pathlib.Path]()
        try:
            problem = cache.remove_output_problem(
                path, _helper_checks_nothing, foreseen, removed, state_dir=scratch.state_dir
            )
        except OSError as error:
            found[key] = _raised(error)
        else:
            found[key] = _outcome(problem)
        finally:
            view.remove(removed)
    return _Prediction(view, published, found, taken)


def _helper_run(case: _Case, scratch: _Scratch, taken: list[bool]) -> _Answers:
    """The run's writes of the steps the prediction took, and what it meets at each: a restore
    makes the checks a stage's restore makes on the disk before its call
    (``cache.restore_preflight_problem``), then the call (``cache.restore_from_cache``), with
    the swap check of the ownership check, which is compared on its own, finding nothing
    (``_helper_checks_nothing``)."""
    found: _Answers = {}
    for index, step in enumerate(case.steps):
        if not taken[index]:
            continue
        key = ("step", f"{index} {step.kind} {step.relpath}")
        path = scratch.root / step.relpath
        if _reaches_cache(pathlib.Path(os.path.realpath(path.parent)), scratch):
            found[key] = ("not made: it would write in the cache",)
            continue
        try:
            if step.kind == "restore":
                record = scratch.records[step.content]
                problem = cache.restore_preflight_problem(
                    path,
                    record,
                    scratch.cache_dir,
                    None,
                    checkout_modes=list(step.modes),
                )
                if problem is not None:
                    raise problem
                restored = cache.restore_from_cache(
                    path,
                    record,
                    scratch.cache_dir,
                    checkout_modes=list(step.modes),
                    state_dir=scratch.state_dir,
                    members=scratch.members[step.content],
                    before_swap=_helper_checks_nothing,
                )
                found[key] = None if restored else ("restored nothing",)
            else:
                cache.remove_output_checked(path, _helper_checks_nothing, scratch.state_dir)
                found[key] = None
        except (OSError, exceptions.CacheError) as error:
            found[key] = _outcome(error)
    return found


def _predicted_answers(
    prediction: _Prediction, paths: list[pathlib.Path], scratch: _Scratch
) -> _Answers:
    """The prediction's answer of each check of ``paths``: the view's reads, both import
    backends' reads, the removal model and the ownership check of each directory, and the lock
    listing."""
    view, published, base = prediction.view, prediction.published, scratch.base
    found: _Answers = {}
    stores = lock.ForeseenStores(published, view)
    with contextlib.ExitStack() as held:
        records = view_finder.overlay_records(stores, held).records
        for source, answers in (
            ("view", _helper_reads(_ViewReads(view, published), paths, base)),
            ("parent", _helper_backend_reads(view_finder.ViewBackend(stores), paths, base)),
            (
                "child",
                _helper_backend_reads(
                    restored_records.RecordsBackend(records, path_walk), paths, base
                ),
            ),
        ):
            found.update(
                ((f"{source}.{check}", shown), value) for (check, shown), value in answers.items()
            )
    for path in paths:
        shown = _shown(path, base)
        if not _is_directory(found["view.lstat", shown]):
            continue
        removed = list[pathlib.Path]()
        try:
            problem = removal.clear_problem(path, view.copy(), removed)
        except OSError as error:
            found["removal", shown] = (_raised(error), ())
        else:
            found["removal", shown] = _removal_answer(problem, removed, base)
        found["ownership", shown] = _overlaps(scratch.root, path, published, view, base)
    found.update(_lock_listing(scratch.state_dir / "stages", view, base))
    return found


def _is_directory(status: object) -> bool:
    """Whether a status answer (``_entry``) is a directory's: only a directory's removal and
    replacement walk what it holds, which the probes compare."""
    return isinstance(status, tuple) and status[0] == stat.S_IFDIR


def _disk_answers(paths: list[pathlib.Path], scratch: _Scratch) -> _Answers:
    """The disk's answer of each check of ``paths`` after the run's writes."""
    base = scratch.base
    on_disk = _helper_reads(_DiskReads(scratch.cache_dir), paths, base)
    found: _Answers = {}
    for source in ("view", "parent", "child"):
        found.update(
            ((f"{source}.{check}", shown), value) for (check, shown), value in on_disk.items()
        )
    published = cache.Published(scratch.cache_dir)
    found.update(_lock_listing(scratch.state_dir / "stages", disk.DISK, base))
    for path in paths:
        shown = _shown(path, base)
        if not _is_directory(on_disk["lstat", shown]):
            continue
        found["ownership", shown] = _overlaps(scratch.root, path, published, disk.DISK, base)
        found["removal", shown] = _removed(path, scratch)
    return found


def _removed(path: pathlib.Path, scratch: _Scratch) -> object:
    """What the run's removal of ``path`` (``removal.clear_path``) meets and deletes, made on a
    copy of the project; no answer where it would remove in the cache, which no run does."""
    if _reaches_cache(pathlib.Path(os.path.realpath(path.parent)), scratch):
        return _ABSENT
    with _project_copy(scratch.root):
        before = _disk_entries(path)
        try:
            removal.clear_path(path)
        except OSError as error:
            problem = error
        else:
            problem = None
        left = set(_disk_entries(path))
    return _removal_answer(problem, (entry for entry in before if entry not in left), scratch.base)


_ONLY_VIEW = frozenset({"lexists", "is_file", "realpath", "access", "writable", "hash"})
"""The reads only the view answers; each backend answers the rest of a path's reads."""

_PROBES = frozenset({"removal", "ownership"})
"""The checks of a directory, which each side makes where it reads one: a path one side reads
as no directory differs in its status already."""

_BACKEND_STATUS = frozenset({"lstat", "stat"})
"""A backend's status reads, which an import lookup makes only for an entry's file type
(``restored_load.Overlay``), its search permission being a read of its own: a directory's owner
write bit, which a removal's chmod sets (``removal.make_parent_writable``), is compared through
the view alone."""


def _without_write_bit(status: object) -> object:
    """A status answer (``_entry``) of a directory without its owner write bit."""
    match status:
        case (stat.S_IFDIR, int(bits)):
            return (stat.S_IFDIR, bits & ~stat.S_IWUSR)
        case _:
            return status


def _compared(predicted: _Answers, disk: _Answers) -> list[str]:
    """Each answer of the prediction that differs from the disk's, named by its check and path:
    for the parent's or a child's backend, only the reads it makes, a directory's status without
    the bit no import lookup reads (``_BACKEND_STATUS``); for a probe of a directory, only where
    both sides make it."""
    mismatches = list[str]()
    for check, shown in dict.fromkeys((*predicted, *disk)):
        source, _, read = check.partition(".")
        backend = source in ("parent", "child")
        if backend and read in _ONLY_VIEW:
            continue
        expected = disk.get((check, shown), _ABSENT)
        got = predicted.get((check, shown), _ABSENT)
        if check in _PROBES and _ABSENT in (expected, got):
            continue
        if backend and read in _BACKEND_STATUS:
            expected, got = _without_write_bit(expected), _without_write_bit(got)
        if got != expected:
            mismatches.append(f"{check} {shown}: predicted {got!r}, disk {expected!r}")
    return mismatches


class _Checks(NamedTuple):
    """What a test compares once the case's steps ran: the prediction's answers, then the
    disk's, of the paths the case touched."""

    predicted: Callable[[_Prediction, list[pathlib.Path], _Scratch], _Answers]
    disk: Callable[[list[pathlib.Path], _Scratch], _Answers]


_READS = _Checks(_predicted_answers, _disk_answers)


def _helper_mismatches(base: pathlib.Path, case: _Case, checks: _Checks) -> list[str]:
    """Each mismatch of the case's prediction against its run, in a scratch project at
    ``base``: what each step meets, and each answer of ``checks``."""
    scratch = _helper_build(base, case)
    prediction = _helper_foresee(case, scratch)
    paths = _touched(case, scratch)
    predicted = prediction.steps | checks.predicted(prediction, paths, scratch)
    ran = _helper_run(case, scratch, prediction.taken)
    return _compared(predicted, ran | checks.disk(paths, scratch))


def _named(mismatch: str) -> str:
    """A mismatch's check and path, a step's without its index, which a shorter case shifts."""
    head = mismatch.partition(":")[0].split(" ")
    return " ".join(head[:1] + head[2:] if head[0] == "step" else head)


def _helper_shrunk(
    tmp_path: pathlib.Path, case: _Case, checks: _Checks, mismatches: list[str]
) -> tuple[_Case, list[str]]:
    """The case with each step dropped, last first, that the first of ``mismatches`` (its check
    and path, ``_named``) still shows without, and the mismatches of what is left."""
    named = _named(mismatches[0])
    for index in reversed(range(len(case.steps))):
        trial = case._replace(steps=case.steps[:index] + case.steps[index + 1 :])
        found = _helper_mismatches(tmp_path / f"shrink-{index}", trial, checks)
        if any(_named(mismatch) == named for mismatch in found):
            case, mismatches = trial, found
    return case, mismatches


def _helper_differential(tmp_path: pathlib.Path, seed: int, checks: _Checks) -> None:
    """Fail with each mismatch of the case of ``seed``, and the case its shrink keeps
    (``_helper_shrunk``), with that case's own mismatches."""
    case = _case(seed)
    mismatches = _helper_mismatches(tmp_path / "case", case, checks)
    if mismatches:
        shrunk, kept = _helper_shrunk(tmp_path, case, checks, mismatches)
        pytest.fail(
            f"{len(mismatches)} answers differ from the disk:\n"
            + "\n".join(mismatches[:40])
            + f"\n\nshrunk, keeping the first:\n{_described(shrunk)}\n"
            + f"its {len(kept)} answers that differ:\n"
            + "\n".join(kept[:40])
            + f"\n\nwhole case:\n{_described(case)}"
        )


# =============================================================================
# The view's listings and its read-only check
# =============================================================================


def _helper_statvfs(
    mount: str,
    statvfs: Callable[[int | str | os.PathLike[str]], os.statvfs_result],
    path: int | str | os.PathLike[str],
) -> os.statvfs_result:
    """``os.statvfs`` where ``mount`` is a filesystem mounted read-only: what the call reaches
    there, each symlink followed, reads ``ST_RDONLY``."""
    found = statvfs(path)
    if isinstance(path, int):
        return found
    reached = os.path.realpath(path)
    if reached != mount and not reached.startswith(f"{mount}/"):
        return found
    return os.statvfs_result((*found[:8], found.f_flag | os.ST_RDONLY, found.f_namemax))


@contextlib.contextmanager
def _read_only_mount(monkeypatch: pytest.MonkeyPatch, scratch: _Scratch) -> Iterator[None]:
    """``ext``, the user's data outside the outputs, read as a filesystem mounted read-only in
    the block."""
    with monkeypatch.context() as patched:
        mount = os.fspath(scratch.root / "ext")
        patched.setattr(os, "statvfs", functools.partial(_helper_statvfs, mount, os.statvfs))
        yield


def _walked(view: state_dir_mod.View, directory: pathlib.Path) -> list[tuple[str, int]]:
    return list(view.walk(directory))


def _predicted_listings(
    monkeypatch: pytest.MonkeyPatch,
    prediction: _Prediction,
    paths: list[pathlib.Path],
    scratch: _Scratch,
) -> _Answers:
    """The view's listing of each path, its walk of what lies below and whether a write there
    lands on a filesystem mounted read-only."""
    view = prediction.view
    found: _Answers = {}
    with _read_only_mount(monkeypatch, scratch):
        for path in paths:
            shown = _shown(path, scratch.base)
            found["entries", shown] = _read(view.entries, path)
            found["walk", shown] = _read(functools.partial(_walked, view), path)
            found["read_only", shown] = _read(view.read_only, path)
    return found


def _disk_kind(entry: os.DirEntry[str]) -> int:
    """An entry's file type as ``lstat`` reads it; 0 for another type or one it cannot read."""
    try:
        kind = stat.S_IFMT(os.lstat(entry.path).st_mode)
    except OSError:
        return 0
    return kind if kind in _ENTRY_KINDS else 0


def _disk_listing(directory: pathlib.Path) -> list[tuple[str, int]]:
    """Each entry ``os.scandir`` lists, by name, with its type."""
    with os.scandir(directory) as listed:
        return sorted((entry.name, _disk_kind(entry)) for entry in listed)


def _disk_walked(directory: pathlib.Path, prefix: str, found: list[tuple[str, int]]) -> None:
    """Each entry under ``directory`` into ``found``: a directory's entries in their order, then
    each directory among them entered in that order; no symlink entered, no directory whose
    listing fails."""
    try:
        listed = _disk_listing(directory)
    except OSError:
        return
    found.extend((f"{prefix}{name}", kind) for name, kind in listed)
    for name, kind in listed:
        if kind == stat.S_IFDIR:
            _disk_walked(directory / name, f"{prefix}{name}/", found)


def _disk_walk(directory: pathlib.Path) -> list[tuple[str, int]]:
    found = list[tuple[str, int]]()
    _disk_walked(directory, "", found)
    return found


def _disk_read_only(path: pathlib.Path) -> bool:
    """Whether ``path``, or the nearest directory above it that stands, lies on a filesystem
    mounted read-only."""
    while True:
        try:
            return bool(os.statvfs(path).f_flag & os.ST_RDONLY)
        except FileNotFoundError:
            if path.parent == path:
                raise
            path = path.parent


def _disk_listings(
    monkeypatch: pytest.MonkeyPatch, paths: list[pathlib.Path], scratch: _Scratch
) -> _Answers:
    found: _Answers = {}
    with _read_only_mount(monkeypatch, scratch):
        for path in paths:
            shown = _shown(path, scratch.base)
            found["entries", shown] = _read(_disk_listing, path)
            found["walk", shown] = _disk_walk(path)
            found["read_only", shown] = _read(_disk_read_only, path)
    return found


def _described(case: _Case) -> str:
    lines = [f"seed {case.seed}", "layout:"]
    lines.extend(
        f"  {entry.relpath} ({entry.kind}{f' -> {entry.data}' if entry.kind == 'link' else ''}"
        + f"{'' if entry.mode is None else f', mode {entry.mode:o}'})"
        for entry in case.layout
    )
    lines.append("contents:")
    for index, content in enumerate(case.contents):
        files = ", ".join(
            f"{relpath or '<file>'}{'*' if isexec else ''}"
            for relpath, _data, isexec in content.files
        )
        empty = f" empty {list(content.empty_dirs)}" if content.empty_dirs else ""
        lines.append(f"  {index}: {files}{empty}{' (tree)' if content.tree else ''}")
    lines.append("steps:")
    lines.extend(
        f"  {index} restore {step.relpath} <- {step.content} "
        + f"[{'+'.join(mode.value for mode in step.modes)}]"
        if step.kind == "restore"
        else f"  {index} remove {step.relpath}"
        for index, step in enumerate(case.steps)
    )
    return "\n".join(lines)


# =============================================================================
# Tests
# =============================================================================


_SEEDS = [pytest.param(seed, id=f"seed-{seed}") for seed in helpers.seeded_cases(_FULL, _FIXED)]


@pytest.mark.parametrize("seed", _SEEDS)
def test_a_prediction_reads_removes_and_lists_the_workspace_as_the_run_leaves_it(
    tmp_path: pathlib.Path, seed: int
) -> None:
    """Every answer of a prediction after the case's restores and removals equals the disk's
    after the run made them: what each step meets, the view's reads (a directory's hash among
    them), the removal model, the ownership check, the lock listing and both import backends,
    for every path the case touched."""
    _helper_differential(tmp_path, seed, _READS)


@pytest.mark.parametrize("seed", _SEEDS)
def test_a_prediction_lists_walks_and_finds_read_only_mounts_as_the_run_leaves_them(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, seed: int
) -> None:
    """The view's listing (``View.entries``), its walk (``View.walk``) and its read-only check
    (``View.read_only``) of every path the case touched equal the disk's after the run's writes,
    with the user's data outside the outputs on a filesystem mounted read-only, which a link
    the run's restore replaces no longer reaches."""
    _helper_differential(
        tmp_path,
        seed,
        _Checks(
            functools.partial(_predicted_listings, monkeypatch),
            functools.partial(_disk_listings, monkeypatch),
        ),
    )


def test_overlay_differential_fixed_seeds_cover_every_step_kind() -> None:
    """The fixed seeds are seeds of the full grid and exercise, between them, each checkout
    order, each kind of restore, removals and restores below and above each other, a user's
    links into and out of the outputs, a stages directory inside a restore, a user's directory
    and file with a mode of its own, and a restore of a module beside its stale bytecode. A set
    ``PIVOT_DIFFERENTIAL_SEEDS`` names seeds of the full grid."""
    outside = helpers.seeded_range_outside(_FULL)
    assert outside is None, outside
    assert all(seed in _FULL for seed in _FIXED)
    covered = set[str]().union(*(_features(_case(seed)) for seed in _FIXED))
    assert covered >= _FEATURES, sorted(_FEATURES - covered)


_RESTORE_A = _Step("restore", "w/a", 0, (_COPY,))
_RESTORE_A_B = _Step("restore", "w/a/b", 0, (_COPY,))
_REMOVE_A = _Step("remove", "w/a")
_REMOVE_A_B = _Step("remove", "w/a/b")


@pytest.mark.parametrize(
    ("steps", "orders"),
    [
        pytest.param(
            (_RESTORE_A, _REMOVE_A_B), {"order:restore-then-remove-below"}, id="restore-then-remove"
        ),
        pytest.param(
            (_REMOVE_A, _RESTORE_A_B), {"order:remove-then-restore-below"}, id="remove-then-restore"
        ),
        pytest.param((_RESTORE_A, _REMOVE_A, _REMOVE_A_B), set[str](), id="a-removal-between"),
        pytest.param((_REMOVE_A, _RESTORE_A, _RESTORE_A_B), set[str](), id="a-restore-between"),
        pytest.param((_RESTORE_A, _REMOVE_A_B, _RESTORE_A_B), set[str](), id="a-restore-after"),
    ],
)
def test_an_order_is_tagged_only_where_the_outer_writes_hash_shows_both_writes(
    steps: tuple[_Step, ...], orders: set[str]
) -> None:
    """A restore of w/a then a removal of w/a/b, or a removal of w/a then a restore of w/a/b,
    tag their order. A write of w/a between them replaces the outer write, and a write of w/a/b
    after them the inner one, so neither tags it."""
    assert _write_orders(steps) == orders


_ERROR_KINDS = ("stat", "lstat", "scandir", "open", "entry-type")
_ERROR_FIXED = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)


def _error_case(seed: int) -> tuple[str, int, str, str]:
    """A failed call kind with a seeded errno, in the user's project the case of ``seed`` lays
    out (``_case``): the relpath of a directory of that layout, and of the entry whose read
    fails, one in that directory, or the directory itself for its listing. Consecutive seeds
    cover every kind."""
    rng = random.Random(seed)
    kind = _ERROR_KINDS[seed % len(_ERROR_KINDS)]
    number = rng.choice((errno.EACCES, errno.EIO))
    layout = _case(seed).layout
    directories = {"", *(entry.relpath for entry in layout if entry.kind == "dir")}
    held = [entry.relpath for entry in layout if entry.relpath.rpartition("/")[0] in directories]
    failing = rng.choice(held)
    directory = failing.rpartition("/")[0]
    return kind, number, directory, directory if kind == "scandir" else failing


def _error_answer(read: Callable[[], object]) -> object:
    try:
        return read()
    except OSError as error:
        return type(error).__name__, error.errno, error.filename


def _opened_bytes(open_file: Callable[[pathlib.Path], int], path: pathlib.Path) -> bytes:
    with open(open_file(path), "rb") as source:
        return source.read()


def _raw_members(directory: pathlib.Path) -> list[str]:
    """The entry classification the artifact walk used before reads went through a view."""
    found = list[str]()
    with os.scandir(directory) as entries:
        for entry in entries:
            if entry.is_symlink():
                continue
            if entry.is_file():
                found.append(entry.name)
            elif entry.is_dir():
                found.extend(
                    f"{entry.name}/{name}" for name in _raw_members(pathlib.Path(entry.path))
                )
    return sorted(found)


def _view_members(view: state_dir_mod.View, directory: pathlib.Path) -> list[str]:
    found = list[tuple[str, cache.Member]]()
    cache.walk_artifact_members(
        os.fspath(directory), "", None, found, [], [], view=view, published=None
    )
    return sorted(name for name, _ in found)


class _UntypedEntry:
    """A listing entry whose filesystem supplies no type, so a type read needs lstat."""

    def __init__(self, entry: os.DirEntry[str]) -> None:
        self.name: str = entry.name
        self.path: str = entry.path

    def is_symlink(self) -> bool:
        return stat.S_ISLNK(os.lstat(self.path).st_mode)

    def is_file(self, *, follow_symlinks: bool = True) -> bool:
        return stat.S_ISREG(os.stat(self.path, follow_symlinks=follow_symlinks).st_mode)

    def is_dir(self, *, follow_symlinks: bool = True) -> bool:
        return stat.S_ISDIR(os.stat(self.path, follow_symlinks=follow_symlinks).st_mode)


@pytest.mark.parametrize("seed", helpers.seeded_cases(_FULL, _ERROR_FIXED))
def test_views_keep_the_raw_reads_error_or_lenient_answer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, seed: int
) -> None:
    """In the user's project a case lays out, one entry fails stat, lstat, open or its type read
    in a listing, or one directory fails its listing. The disk's view, and a prediction's whose
    record holds a write in that directory, so that it reads the directory through its record,
    raise the raw read's class and errno, naming the path the raw read names; lenient type
    checks retain its False answer."""
    kind, number, listed, failing = _error_case(seed)
    scratch = _helper_build(tmp_path / "scratch", _case(seed))
    directory = scratch.root / listed
    target = scratch.root / failing
    foreseen = workspace.Foreseen.empty()
    foreseen.remove([directory / "absent-entry"])
    assert foreseen.within(directory) is foreseen
    real_stat, real_lstat, real_open, real_scandir = os.stat, os.lstat, os.open, os.scandir

    def failing_stat(
        path: int | str | os.PathLike[str],
        *,
        dir_fd: int | None = None,
        follow_symlinks: bool = True,
    ) -> os.stat_result:
        # Python 3.13's `Path.lstat` is `os.stat(..., follow_symlinks=False)`, not `os.lstat`.
        faulted = kind == "stat" or not follow_symlinks
        if faulted and not isinstance(path, int) and os.fspath(path) == os.fspath(target):
            raise OSError(number, os.strerror(number), os.fspath(path))
        return real_stat(path, dir_fd=dir_fd, follow_symlinks=follow_symlinks)

    def failing_lstat(path: str | os.PathLike[str], *, dir_fd: int | None = None) -> os.stat_result:
        if os.fspath(path) == os.fspath(target):
            raise OSError(number, os.strerror(number), os.fspath(path))
        return real_lstat(path, dir_fd=dir_fd)

    def failing_open(
        path: str | os.PathLike[str], flags: int, mode: int = 0o777, *, dir_fd: int | None = None
    ) -> int:
        if os.fspath(path) == os.fspath(target):
            raise OSError(number, os.strerror(number), os.fspath(path))
        return real_open(path, flags, mode, dir_fd=dir_fd)

    @contextlib.contextmanager
    def faulted_listing(path: int | str | os.PathLike[str]) -> Iterator[Iterator[os.DirEntry[str]]]:
        if kind == "scandir" and not isinstance(path, int) and os.fspath(path) == str(directory):
            raise OSError(number, os.strerror(number), os.fspath(path))
        with real_scandir(path) as entries:
            if kind == "entry-type":
                untyped = (cast("object", _UntypedEntry(entry)) for entry in entries)
                yield iter(cast("os.DirEntry[str]", entry) for entry in untyped)
            else:
                yield iter(entries)

    with monkeypatch.context() as faults:
        if kind in ("stat", "lstat"):
            faults.setattr(os, "stat", failing_stat)
        if kind in ("lstat", "entry-type"):
            faults.setattr(os, "lstat", failing_lstat)
        if kind == "open":
            faults.setattr(os, "open", failing_open)
        if kind in ("scandir", "entry-type"):
            faults.setattr(os, "scandir", faulted_listing)

        for view in (disk.DISK, foreseen):
            if kind == "stat":
                raw = _error_answer(lambda: target.stat())
                actual = _error_answer(lambda view=view: view.stat(target))
                assert state_dir_mod.is_file_lenient(view, target) == os.path.isfile(target)
                assert state_dir_mod.is_dir_lenient(view, target) == os.path.isdir(target)
                assert _error_answer(
                    lambda view=view: state_dir_mod.is_file_strict(view, target)
                ) == _error_answer(target.is_file)
                assert _error_answer(
                    lambda view=view: state_dir_mod.is_dir_strict(view, target)
                ) == _error_answer(target.is_dir)
            elif kind == "lstat":
                raw = _error_answer(lambda: target.lstat())
                actual = _error_answer(lambda view=view: view.lstat(target))
            elif kind == "open":
                raw = _error_answer(lambda: _opened_bytes(regular_file.open_regular_file, target))
                actual = _error_answer(lambda view=view: _opened_bytes(view.open_regular, target))
            else:
                raw = _error_answer(lambda: _raw_members(directory))
                actual = _error_answer(lambda view=view: _view_members(view, directory))
            assert raw == (type(OSError(number, "")).__name__, number, os.fspath(target)), (
                seed,
                kind,
                raw,
            )
            assert actual == raw, (seed, kind, failing, actual, raw)


def test_error_seeds_cover_each_failed_call_kind() -> None:
    assert {_error_case(seed)[0] for seed in _ERROR_FIXED} == set(_ERROR_KINDS)
