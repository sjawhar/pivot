from __future__ import annotations

import contextlib
import errno
import functools
import os
import pathlib
import stat
import threading
import time
from typing import TYPE_CHECKING, Any

import pytest

from pivot import config, loaders, path_walk, restored_records, state_dir, types, view_finder
from pivot.executor import core as executor_core
from pivot.executor import tracked_restore
from pivot.storage import (
    artifact_lock,
    cache,
    dir_entries,
    disk,
    listing,
    lock,
    ownership,
    regular_file,
    removal,
    resolution,
    restore_record,
    stage_files,
    track,
    workspace,
)
from pivot.storage import store as store_mod
from tests import helpers

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable


def _foreseen(*removed: pathlib.Path) -> workspace.Foreseen:
    """A prediction's view in which the run's writes before it removed ``removed``."""
    view = workspace.Foreseen.empty()
    view.remove(removed)
    return view


def _resolved(path: pathlib.Path) -> pathlib.Path:
    return pathlib.Path(os.path.realpath(path))


# =============================================================================
# A link whose resolution meets a removed entry
# =============================================================================


def _helper_link_into_the_tree(root: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """root/link names root/tree/target.txt; the run removes root/tree."""
    tree = root / "tree"
    tree.mkdir()
    (tree / "target.txt").write_text("target")
    link = root / "link"
    link.symlink_to("tree/target.txt")
    return link, tree


def _helper_chain_through_a_link_in_the_tree(
    root: pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path]:
    """root/link names root/tree/middle, a link naming root/kept.txt; the run removes root/tree.
    What the whole resolution reaches, root/kept.txt, stays."""
    (root / "kept.txt").write_text("kept")
    tree = root / "tree"
    tree.mkdir()
    (tree / "middle").symlink_to("../kept.txt")
    link = root / "link"
    link.symlink_to(tree / "middle")
    return link, tree


def _helper_chain_through_a_removed_link(root: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """root/link names root/middle, a link naming root/kept.txt; the run removes root/middle
    itself. What the whole resolution reaches, root/kept.txt, stays."""
    (root / "kept.txt").write_text("kept")
    middle = root / "middle"
    middle.symlink_to("kept.txt")
    link = root / "link"
    link.symlink_to("middle")
    return link, middle


@pytest.mark.parametrize(
    "layout",
    [
        pytest.param(_helper_link_into_the_tree, id="into-a-removed-tree"),
        pytest.param(_helper_chain_through_a_link_in_the_tree, id="through-a-link-in-it"),
        pytest.param(_helper_chain_through_a_removed_link, id="through-a-removed-link"),
    ],
)
def test_a_link_whose_resolution_meets_a_removed_entry_reads_as_the_run_leaves_it(
    tmp_path: pathlib.Path, layout: Callable[[pathlib.Path], tuple[pathlib.Path, pathlib.Path]]
) -> None:
    """A link stays where the run removes an entry its resolution passes: the entry it names, a
    directory on the way or a link on the way, also where the end of the resolution stays. The
    view reads the link as the disk has it once the run removed that entry: the link stands, and
    what it names is gone. The disk read before the removal reaches a file."""
    link, gone = layout(tmp_path)
    view = _foreseen(gone)

    reached = disk.DISK.stat(link)
    with pytest.raises(FileNotFoundError):
        view.stat(link)
    foreseen = (view.lexists(link), view.removed(link), view.access(link, os.R_OK))
    removal.clear_path(gone)

    assert stat.S_ISREG(reached.st_mode)
    assert foreseen == (True, True, False)
    assert (os.path.lexists(link), os.path.exists(link)) == (True, False)


def _reads(view: state_dir.View, entry: pathlib.Path) -> tuple[bool, bool, bool]:
    """Whether ``entry`` stands, can be read, and its directory written in, read through
    ``view``."""
    return (view.lexists(entry), view.access(entry, os.R_OK), view.writable(entry.parent))


def test_an_entry_inside_a_removed_directory_reads_as_absent(tmp_path: pathlib.Path) -> None:
    """Every read of an entry the run removes, with the directory holding it, answers as the
    disk once the run removed it, where the disk now answers that it is there."""
    tree = tmp_path / "tree"
    (tree / "sub").mkdir(parents=True)
    entry = tree / "sub" / "file.txt"
    entry.write_text("x")
    view = _foreseen(tree)

    before = _reads(disk.DISK, entry)
    foreseen = _reads(view, entry)
    with pytest.raises(FileNotFoundError):
        view.lstat(entry)
    removal.clear_path(tree)

    assert before == (True, True, True)
    assert foreseen == _reads(disk.DISK, entry) == (False, False, False)


@pytest.mark.parametrize(
    ("links", "removed", "read"),
    [
        pytest.param(
            [("dir/link", "../real"), ("alias", "dir")],
            "dir/link",
            "alias/link/x",
            id="a-link-below-an-alias",
        ),
        pytest.param([("l1", "real"), ("l2", "l1")], "l1", "l2/x", id="an-alias-of-the-link"),
    ],
)
def test_an_entry_below_an_alias_of_a_removed_link_reads_as_absent(
    tmp_path: pathlib.Path, links: list[tuple[str, str]], removed: str, read: str
) -> None:
    """root/real holds x, and the run removes a link naming root/real that ``read`` reaches
    through another link: root/dir/link, read as root/alias/link, where root/alias names
    root/dir; or root/l1, read as root/l2, which names it. The disk's own resolution of x's
    directory reaches root/real, where nothing is removed, but the kernel's resolution meets the
    removed link: once the run removed it, the disk holds no x there, and so does the view."""
    (tmp_path / "real").mkdir()
    (tmp_path / "real" / "x").write_text("x")
    for name, target in links:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).symlink_to(target)
    link = tmp_path / removed
    entry = tmp_path / read
    view = _foreseen(link)

    before = disk.DISK.lexists(entry)
    foreseen = view.lexists(entry)
    with pytest.raises(FileNotFoundError):
        view.lstat(entry)
    link.unlink()

    assert before is True
    assert (foreseen, os.path.lexists(entry)) == (False, False)


def _helper_alias_of_a_removed_link(root: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """root/alias names root/dir, and root/dir/link names root/real, which holds x and x.pvt, a
    sidecar Pivot cannot read; the run removes root/dir/link. root/alias/link/x, and the link."""
    (root / "real").mkdir()
    (root / "real" / "x").write_text("x")
    (root / "real" / "x.pvt").write_text("not a sidecar\n")
    (root / "dir").mkdir()
    link = root / "dir" / "link"
    link.symlink_to("../real")
    (root / "alias").symlink_to("dir")
    return root / "alias" / "link" / "x", link


def _met(problem: OSError | None) -> tuple[int | None, str] | None:
    """The number of ``problem`` and the path it names, None for none."""
    return None if problem is None else (problem.errno, os.fspath(problem.filename))


def _helper_made_dirs(root: pathlib.Path, entry: pathlib.Path, view: workspace.Foreseen) -> object:
    del root
    return _met(state_dir.made_dirs_problem(entry, view))


def _helper_staging(root: pathlib.Path, entry: pathlib.Path, view: workspace.Foreseen) -> object:
    del root
    return _met(cache.staging_problem(entry / "object", view))


def _helper_creation(root: pathlib.Path, entry: pathlib.Path, view: workspace.Foreseen) -> object:
    del root
    return state_dir.creation_errno(entry, view)


def _helper_overlaps(root: pathlib.Path, entry: pathlib.Path, view: workspace.Foreseen) -> object:
    overlaps = ownership.find_output_overlaps(
        root, [ownership.stage_output(entry)], published=cache.Published(root / "cache"), view=view
    )
    return [ownership.overlap_path(overlap) for overlap in overlaps]


def _helper_swap(root: pathlib.Path, entry: pathlib.Path, view: workspace.Foreseen) -> object:
    del root
    return _met(removal.swap_problem(entry, view))


@pytest.mark.parametrize(
    ("check", "passes"),
    [
        pytest.param(_helper_made_dirs, None, id="made-directories"),
        pytest.param(_helper_staging, None, id="staging-in-a-prefix-directory"),
        pytest.param(_helper_creation, None, id="an-entry-made-below"),
        pytest.param(_helper_overlaps, [], id="a-sidecar-blocking-a-replacement"),
        pytest.param(_helper_swap, None, id="a-swap-renaming-it-aside"),
    ],
)
def test_each_check_below_an_alias_of_a_removed_link_answers_as_the_disk_after_the_removal(
    tmp_path: pathlib.Path,
    check: Callable[[pathlib.Path, pathlib.Path, workspace.Foreseen], object],
    passes: object,
) -> None:
    """Once the run removed root/dir/link, root/alias/link/x and its sidecar are gone, and the
    nearest directory standing on the way is root/alias, which this user can write in: making
    root/alias/link/x as a directory, or a cache prefix there, making an entry below it, the
    sidecar check of replacing it and the swap check of renaming it aside each pass
    (``passes``). Read through the view before the removal, each answers so too, as the disk
    answers after it (a view that records nothing reads the disk)."""
    entry, link = _helper_alias_of_a_removed_link(tmp_path)
    view = _foreseen(link)

    foreseen = check(tmp_path, entry, view)
    link.unlink()
    after = check(tmp_path, entry, workspace.Foreseen.empty())

    assert foreseen == after == passes


# =============================================================================
# ``resolve`` and ``resolve_problem``
# =============================================================================


def _helper_lay_out(root: pathlib.Path, links: list[tuple[str, str]]) -> None:
    """root/real holds x, root/tree holds target.txt, root/dir is empty, root/kept.txt stands,
    root/loop1 and root/loop2 name each other, and each link of ``links`` names its body, in
    which ``{root}`` reads as root."""
    for directory in ("real", "tree", "dir"):
        (root / directory).mkdir()
    for name in ("real/x", "tree/target.txt", "kept.txt"):
        (root / name).write_text(name)
    (root / "loop1").symlink_to("loop2")
    (root / "loop2").symlink_to("loop1")
    for name, body in links:
        (root / name).symlink_to(body.format(root=root))


type _Resolved = tuple[pathlib.Path, tuple[int | None, str] | None]
"""Where a path resolves, and the number and path of the error an open making its entry meets."""


def _created(path: pathlib.Path) -> OSError | None:
    """The error the kernel's open of ``path`` that makes its entry where none stands
    (``O_CREAT``, as a lock file's open) meets, None where it opens."""
    try:
        os.close(os.open(path, os.O_CREAT | os.O_RDWR, 0o644))
    except OSError as error:
        return error
    return None


def _looked_up(path: pathlib.Path) -> int | None:
    """The number of the error the kernel's lookup of ``path`` (``os.stat``) meets, None for
    none."""
    try:
        os.stat(path)
    except OSError as error:
        return error.errno
    return None


def _through(view: state_dir.View, path: pathlib.Path) -> _Resolved:
    """Where ``path`` resolves through ``view``, and what an open making its entry meets."""
    return view.resolve(path), _met(view.resolve_problem(path))


def _kernel(path: pathlib.Path) -> _Resolved:
    """Where ``path`` resolves on the disk (``os.path.realpath``), and what the kernel's open
    making its entry meets (``_created``)."""
    return _resolved(path), _met(_created(path))


def _expected(root: pathlib.Path, path: pathlib.Path, resolves: str, made: int | None) -> _Resolved:
    """``path`` resolving to ``resolves`` below root, and an open making its entry meeting the
    error number ``made``."""
    return _resolved(root) / resolves, None if made is None else (made, os.fspath(path))


@pytest.mark.parametrize(
    ("links", "removed", "read", "before", "after"),
    [
        pytest.param(
            [("dir/link", "../real")],
            ["dir/link"],
            "dir/link/x",
            ("real/x", None),
            ("dir/link/x", errno.ENOENT),
            id="a-removed-link-on-the-way",
        ),
        pytest.param(
            [("link", "tree/target.txt")],
            ["tree"],
            "link",
            ("tree/target.txt", None),
            ("tree/target.txt", errno.ENOENT),
            id="a-target-in-a-removed-directory",
        ),
        pytest.param(
            [("tree/middle", "../kept.txt"), ("link", "tree/middle")],
            ["tree"],
            "link",
            ("kept.txt", None),
            ("tree/middle", errno.ENOENT),
            id="a-chain-through-a-link-in-a-removed-directory",
        ),
        pytest.param(
            [("dir/link", "../real"), ("alias", "dir")],
            ["dir/link"],
            "alias/link/x",
            ("real/x", None),
            ("dir/link/x", errno.ENOENT),
            id="below-an-alias-of-a-removed-link",
        ),
        pytest.param(
            [("l1", "real"), ("l2", "l1")],
            ["l1"],
            "l2/x",
            ("real/x", None),
            ("l1/x", errno.ENOENT),
            id="below-a-link-naming-a-removed-link",
        ),
        pytest.param(
            [("a", "b"), ("b", "c"), ("c", "kept.txt")],
            ["b"],
            "a",
            ("kept.txt", None),
            ("b", None),
            id="a-chain-whose-middle-link-is-removed",
        ),
        pytest.param(
            [("dir/link", "../real"), ("rel", "dir/link/x")],
            ["dir/link"],
            "rel",
            ("real/x", None),
            ("dir/link/x", errno.ENOENT),
            id="a-relative-body-through-a-removed-link",
        ),
        pytest.param(
            [("dir/link", "../real"), ("abs", "{root}/dir/link/x")],
            ["dir/link"],
            "abs",
            ("real/x", None),
            ("dir/link/x", errno.ENOENT),
            id="an-absolute-body-through-a-removed-link",
        ),
        pytest.param(
            [("dir/link", "../real")],
            ["dir/link"],
            "dir/link/../kept.txt",
            ("kept.txt", None),
            ("dir/kept.txt", errno.ENOENT),
            id="dot-dot-after-a-removed-link",
        ),
        pytest.param(
            [("dir/link", "../real"), ("up", "dir/link/../kept.txt")],
            ["dir/link"],
            "up",
            ("kept.txt", None),
            ("dir/kept.txt", errno.ENOENT),
            id="dot-dot-in-a-body-after-a-removed-link",
        ),
        pytest.param(
            [("link", "tree/../kept.txt")],
            ["tree"],
            "link",
            ("kept.txt", None),
            ("kept.txt", errno.ENOENT),
            id="dot-dot-past-a-removed-directory",
        ),
        pytest.param(
            [("link", "kept.txt/")],
            ["kept.txt"],
            "link",
            ("kept.txt", errno.EISDIR),
            ("kept.txt", errno.EISDIR),
            id="a-trailing-slash-on-a-removed-file",
        ),
        pytest.param(
            [],
            ["loop2"],
            "loop1",
            ("loop1", errno.ELOOP),
            ("loop2", None),
            id="a-loop-the-removal-breaks",
        ),
        pytest.param(
            [],
            ["kept.txt"],
            "loop1/x",
            ("loop1/x", errno.ELOOP),
            ("loop1/x", errno.ELOOP),
            id="a-loop-the-removal-leaves",
        ),
    ],
)
def test_a_path_resolves_through_the_view_as_on_the_disk_once_the_run_removed_entries(
    tmp_path: pathlib.Path,
    links: list[tuple[str, str]],
    removed: list[str],
    read: str,
    before: tuple[str, int | None],
    after: tuple[str, int | None],
) -> None:
    """The run removes ``removed``. Read through the view before the removal, ``read`` resolves
    as ``os.path.realpath`` resolves it on the disk after the removal, which goes on past each
    removed hop by name, and an open making its entry meets what the kernel's open meets there
    (``after``). The disk read before the removal gives ``before``."""
    _helper_lay_out(tmp_path, links)
    path = tmp_path / read
    gone = [tmp_path / name for name in removed]
    view = _foreseen(*gone)

    on_disk = _through(disk.DISK, path)
    foreseen = _through(view, path)
    for entry in gone:
        removal.clear_path(entry)

    assert on_disk == _expected(tmp_path, path, *before)
    assert foreseen == _kernel(path) == _expected(tmp_path, path, *after)


@pytest.mark.parametrize(
    ("body", "resolves", "looked_up", "made"),
    [
        pytest.param("w.lock/", "w.lock", errno.ENOENT, errno.EISDIR, id="slash-naming-nothing"),
        pytest.param(
            "kept.txt/", "kept.txt", errno.ENOTDIR, errno.EISDIR, id="slash-naming-a-file"
        ),
        pytest.param("dir/", "dir", None, errno.EISDIR, id="slash-naming-a-directory"),
        pytest.param("dir/..", ".", None, errno.EISDIR, id="dot-dot-last"),
        pytest.param(
            "nothere/../kept.txt", "kept.txt", errno.ENOENT, errno.ENOENT, id="dot-dot-past-nothing"
        ),
        pytest.param(
            "kept.txt/../w.lock", "w.lock", errno.ENOTDIR, errno.ENOTDIR, id="dot-dot-past-a-file"
        ),
        pytest.param("dir/../w.lock", "w.lock", errno.ENOENT, None, id="dot-dot-past-a-directory"),
        pytest.param(
            "nothere/w.lock", "nothere/w.lock", errno.ENOENT, errno.ENOENT, id="a-missing-directory"
        ),
        pytest.param("loop1/x", "loop1/x", errno.ELOOP, errno.ELOOP, id="a-loop"),
        pytest.param("real/x", "real/x", None, None, id="a-file"),
        pytest.param("{root}/tree/target.txt", "tree/target.txt", None, None, id="absolute"),
    ],
)
def test_with_nothing_recorded_a_link_resolves_as_realpath_and_the_kernels_open_answer(
    tmp_path: pathlib.Path, body: str, resolves: str, looked_up: int | None, made: int | None
) -> None:
    """root/link names ``body``, and nothing is recorded: the view resolves it as
    ``os.path.realpath`` does and as ``DISK`` does, which follows the body by name past a
    trailing slash and past ``x/..``, and its open making the entry meets what the kernel's
    meets. A lookup (``os.stat``, ``looked_up``) and that open (``made``) differ at a trailing
    slash, which the open refuses whatever stands there, so ``resolve_problem`` answers as the
    open does."""
    _helper_lay_out(tmp_path, [("link", body)])
    link = tmp_path / "link"
    view = workspace.Foreseen.empty()

    foreseen = _through(view, link)
    on_disk = _through(disk.DISK, link)
    looked = _looked_up(link)
    kernel = _kernel(link)

    assert looked == looked_up
    assert foreseen == on_disk == kernel == _expected(tmp_path, link, resolves, made)


@pytest.mark.parametrize(
    ("links", "read", "walked"),
    [
        pytest.param(
            [("dir/link", "../real"), ("alias", "dir")],
            "alias/link/x",
            ["alias", "dir", "dir/link", "real", "real/x"],
            id="below-an-alias-of-a-link",
        ),
        pytest.param(
            [("a", "b"), ("b", "c"), ("c", "kept.txt")],
            "a",
            ["a", "b", "c", "kept.txt"],
            id="a-chain-of-links",
        ),
        pytest.param(
            [("up", "tree/../kept.txt")],
            "up",
            ["up", "tree", "kept.txt"],
            id="a-directory-left-by-dot-dot",
        ),
        pytest.param([], "dir/nothere/x", ["dir"], id="past-a-missing-entry"),
        pytest.param([], "loop1", ["loop1", "loop2"], id="a-loop"),
    ],
)
def test_the_disks_resolution_walks_each_entry_on_the_way_once(
    tmp_path: pathlib.Path, links: list[tuple[str, str]], read: str, walked: list[str]
) -> None:
    """``resolution.resolution`` with ``walked`` gives each entry the disk's resolution of
    ``read`` finds standing, in the order the walk first meets it, each where it stands: each
    directory above root, root, then each directory and symlink below it, also a directory the
    walk leaves again by ``..``, and none past a missing entry."""
    root = _resolved(tmp_path)
    _helper_lay_out(root, links)
    above = [parent for parent in reversed(root.parents) if parent != parent.parent]
    met = list[pathlib.Path]()

    resolution.resolution(root / read, None, whole=True, walked=met)

    assert tuple(dict.fromkeys(met)) == (*above, root, *(root / name for name in walked))


_SKIP_AS_ROOT = pytest.mark.skipif(os.geteuid() == 0, reason="root searches any directory")


@pytest.mark.parametrize(
    ("mode", "body", "refused"),
    [
        pytest.param(0o755, "kept.txt/../tree/target.txt", errno.ENOTDIR, id="a-file-on-the-way"),
        pytest.param(
            0o600, "dir/../tree/target.txt", errno.EACCES, marks=_SKIP_AS_ROOT, id="unsearchable"
        ),
    ],
)
def test_a_lookup_the_disk_stops_before_a_removed_entry_meets_the_disks_error(
    tmp_path: pathlib.Path, mode: int, body: str, refused: int
) -> None:
    """root/link's body reaches root/tree/target.txt past an entry the kernel's lookup stops at:
    a file with ``..`` after it, or root/dir, which this user cannot search, before ``..``. The
    run removes root/tree. The view's lookup stops where the kernel's does, and gives the
    disk's error there, not the removed tree's absence, as the disk answers after the removal."""
    _helper_lay_out(tmp_path, [("link", body)])
    (tmp_path / "dir").chmod(mode)
    link = tmp_path / "link"
    view = _foreseen(tmp_path / "tree")

    with pytest.raises(OSError) as foreseen:
        view.stat(link)
    removal.clear_path(tmp_path / "tree")
    with pytest.raises(OSError) as after:
        os.stat(link)

    assert (foreseen.value.errno, view.removed(link)) == (after.value.errno, False)
    assert after.value.errno == refused


@pytest.mark.parametrize(
    ("stop", "mode", "refused"),
    [
        pytest.param("kept.txt", 0o755, errno.ENOTDIR, id="a-file-on-the-way"),
        pytest.param("loop1", 0o755, errno.ELOOP, id="a-loop-on-the-way"),
        pytest.param("dir", 0o600, errno.EACCES, marks=_SKIP_AS_ROOT, id="unsearchable"),
    ],
)
def test_an_entry_past_a_stop_of_its_directorys_lookup_meets_the_disks_error(
    tmp_path: pathlib.Path, stop: str, mode: int, refused: int
) -> None:
    """root/``stop``/../tree names root/tree past an entry the kernel's lookup of its directory
    stops at: a file or a loop with ``..`` after it, or root/dir, which this user cannot search,
    before ``..``. The run removes root/tree. The view's ``lstat`` of the entry stops where the
    kernel's does, and gives the disk's error there, not the removed tree's absence, as the disk
    answers after the removal."""
    _helper_lay_out(tmp_path, [])
    (tmp_path / "dir").chmod(mode)
    entry = tmp_path / stop / ".." / "tree"
    view = _foreseen(tmp_path / "tree")

    with pytest.raises(OSError) as foreseen:
        view.lstat(entry)
    removal.clear_path(tmp_path / "tree")
    with pytest.raises(OSError) as after:
        os.lstat(entry)

    assert (foreseen.value.errno, after.value.errno) == (refused, refused)


# =============================================================================
# A directory's hash through the view's writes inside it (``writes_inside``)
# =============================================================================


@pytest.mark.parametrize(
    ("files", "gone", "empty_dirs"),
    [
        pytest.param(["kept.txt", "sub/only.txt"], "sub/only.txt", ["sub"], id="in-it"),
        pytest.param(["only.txt"], "only.txt", [], id="the-hashed-directory"),
    ],
)
def test_a_directory_whose_only_member_is_removed_hashes_as_the_empty_directory_left(
    tmp_path: pathlib.Path, files: list[str], gone: str, empty_dirs: list[str]
) -> None:
    """The run removes the only member of a directory and leaves the directory, empty: the
    hash through the view, before the removal, is the hash of the disk after it, which lists
    that directory as empty; the whole disk's hash differs."""
    root = tmp_path / "out"
    for relpath in files:
        (root / relpath).parent.mkdir(parents=True, exist_ok=True)
        (root / relpath).write_text(relpath)
    view = _foreseen(root / gone)

    foreseen = cache.hash_directory(root, view=view, published=None)
    whole = cache.hash_directory(root, view=disk.DISK, published=None)
    (root / gone).unlink()
    left = cache.hash_directory(root, view=disk.DISK, published=None)

    assert foreseen == left
    assert left["listing"]["empty_dirs"] == empty_dirs
    assert whole["record"] != left["record"]


def _helper_tree_restored(source: pathlib.Path, files: dict[str, str]) -> restore_record.Restored:
    """The restore of a directory holding ``files``, recorded as hashing ``source`` lists it."""
    for relpath, text in files.items():
        (source / relpath).parent.mkdir(parents=True, exist_ok=True)
        (source / relpath).write_text(text)
    hashed = cache.hash_directory(source, view=disk.DISK, published=None)
    return restore_record.Restored(hashed["record"], hashed["listing"])


def _helper_file_restored(source: pathlib.Path, text: str) -> restore_record.Restored:
    """The restore of a file holding ``text``."""
    source.write_text(text)
    record = cache.hash_file_record(source, view=disk.DISK, published=None)
    return restore_record.Restored(record, None, size=len(text))


def _helper_member_removed_on_the_disk(
    root: pathlib.Path, view: workspace.Foreseen, sources: pathlib.Path
) -> None:
    """out holds a.txt and sub/b.txt on the disk; the run removes sub/b.txt."""
    del sources
    (root / "sub").mkdir(parents=True)
    (root / "a.txt").write_text("a")
    (root / "sub" / "b.txt").write_text("b")
    view.remove([root / "sub" / "b.txt"])


def _helper_member_removed_in_a_restore(
    root: pathlib.Path, view: workspace.Foreseen, sources: pathlib.Path
) -> None:
    """The run restores out, holding a.txt and sub/b.txt, then removes sub/b.txt."""
    view.restore(root, _helper_tree_restored(sources, {"a.txt": "a", "sub/b.txt": "b"}))
    view.remove([root / "sub" / "b.txt"])


def _helper_restored_member_removed(root: pathlib.Path) -> None:
    (root / "sub").mkdir(parents=True)
    (root / "a.txt").write_text("a")


def _helper_restored_again_below_a_removal(
    root: pathlib.Path, view: workspace.Foreseen, sources: pathlib.Path
) -> None:
    """The run restores out, removes out/sub, then restores the file out/sub/c.txt."""
    view.restore(root, _helper_tree_restored(sources, {"a.txt": "a", "sub/b.txt": "b"}))
    view.remove([root / "sub"])
    view.restore(root / "sub" / "c.txt", _helper_file_restored(sources.with_name("c"), "c"))


def _helper_disk_restored_again(root: pathlib.Path) -> None:
    (root / "sub").mkdir(parents=True)
    (root / "a.txt").write_text("a")
    (root / "sub" / "c.txt").write_text("c")


def _helper_restored_inside_a_restore(
    root: pathlib.Path, view: workspace.Foreseen, sources: pathlib.Path
) -> None:
    """The run restores out, then the file out/a.txt with other bytes."""
    view.restore(root, _helper_tree_restored(sources, {"a.txt": "a", "sub/b.txt": "b"}))
    view.restore(root / "a.txt", _helper_file_restored(sources.with_name("c"), "other"))


def _helper_disk_restored_inside(root: pathlib.Path) -> None:
    (root / "sub").mkdir(parents=True)
    (root / "a.txt").write_text("other")
    (root / "sub" / "b.txt").write_text("b")


def _helper_removed_below_a_restore_on_the_disk(
    root: pathlib.Path, view: workspace.Foreseen, sources: pathlib.Path
) -> None:
    """out holds z on the disk; the run restores out/q, holding T@x/f and keys/y, then removes
    out/q/T@x."""
    root.mkdir(parents=True)
    (root / "z").write_text("z")
    view.restore(root / "q", _helper_tree_restored(sources, {"T@x/f": "f", "keys/y": "y"}))
    view.remove([root / "q" / "T@x"])


def _helper_disk_removed_below_a_restore(root: pathlib.Path) -> None:
    (root / "q" / "keys").mkdir(parents=True)
    (root / "z").write_text("z")
    (root / "q" / "keys" / "y").write_text("y")


def _helper_removed_then_restored_on_the_disk(
    root: pathlib.Path, view: workspace.Foreseen, sources: pathlib.Path
) -> None:
    """out holds z and q/T@x/old on the disk; the run removes out/q/T@x, then restores out/q,
    holding T@x/f and keys/y."""
    (root / "q" / "T@x").mkdir(parents=True)
    (root / "z").write_text("z")
    (root / "q" / "T@x" / "old").write_text("old")
    view.remove([root / "q" / "T@x"])
    view.restore(root / "q", _helper_tree_restored(sources, {"T@x/f": "f", "keys/y": "y"}))


def _helper_disk_removed_then_restored(root: pathlib.Path) -> None:
    _helper_disk_removed_below_a_restore(root)
    (root / "q" / "T@x").mkdir()
    (root / "q" / "T@x" / "f").write_text("f")


def _helper_removed_below_a_restore_in_a_restore(
    root: pathlib.Path, view: workspace.Foreseen, sources: pathlib.Path
) -> None:
    """The run restores out, holding a.txt, then out/sub, holding p and q, then removes
    out/sub/p."""
    view.restore(root, _helper_tree_restored(sources, {"a.txt": "a"}))
    inner = _helper_tree_restored(sources.with_name("sub"), {"p": "p", "q": "q"})
    view.restore(root / "sub", inner)
    view.remove([root / "sub" / "p"])


def _helper_disk_removed_below_a_restore_in_a_restore(root: pathlib.Path) -> None:
    (root / "sub").mkdir(parents=True)
    (root / "a.txt").write_text("a")
    (root / "sub" / "q").write_text("q")


def _helper_removed_then_restored_in_a_restore(
    root: pathlib.Path, view: workspace.Foreseen, sources: pathlib.Path
) -> None:
    """The run restores out, holding a.txt and sub/p, removes out/sub/p, then restores out/sub,
    holding p and q."""
    view.restore(root, _helper_tree_restored(sources, {"a.txt": "a", "sub/p": "old"}))
    view.remove([root / "sub" / "p"])
    inner = _helper_tree_restored(sources.with_name("sub"), {"p": "p", "q": "q"})
    view.restore(root / "sub", inner)


def _helper_disk_removed_then_restored_in_a_restore(root: pathlib.Path) -> None:
    _helper_disk_removed_below_a_restore_in_a_restore(root)
    (root / "sub" / "p").write_text("p")


def _helper_hash_directly(root: pathlib.Path, view: state_dir.View) -> tuple[object, object]:
    """``cache.hash_directory`` of ``root`` given no member filter (a mapped stage's key read)."""
    hashed = cache.hash_directory(root, view=view, published=None)
    return hashed["record"], hashed["listing"]


def _helper_hash_as_an_input(root: pathlib.Path, view: state_dir.View) -> tuple[object, object]:
    """A decision's dependency hash of ``root``, the pipeline input out
    (``store.WorkspaceStore.hash_artifact``)."""
    ref = types.ArtifactRef(
        identity=types.ArtifactIdentity(producer="out", key=None),
        format=loaders.PathOnly(),
        python_type=pathlib.Path,
        tag=types.ArtifactTag.INPUT,
    )
    return store_mod.WorkspaceStore(root.parent, "p", {"out": "out"}).hash_artifact(
        ref, view=view, published=None
    ), None


@pytest.mark.parametrize(
    "hashed",
    [
        pytest.param(_helper_hash_directly, id="no-filter"),
        pytest.param(_helper_hash_as_an_input, id="dependency-hash"),
    ],
)
@pytest.mark.parametrize(
    ("record", "write"),
    [
        pytest.param(
            _helper_member_removed_on_the_disk,
            _helper_restored_member_removed,
            id="a-removal-on-the-disk",
        ),
        pytest.param(
            _helper_member_removed_in_a_restore,
            _helper_restored_member_removed,
            id="a-removal-in-a-restored-directory",
        ),
        pytest.param(
            _helper_restored_again_below_a_removal,
            _helper_disk_restored_again,
            id="a-restore-below-a-removal-in-a-restored-directory",
        ),
        pytest.param(
            _helper_restored_inside_a_restore,
            _helper_disk_restored_inside,
            id="a-restore-inside-a-restored-directory",
        ),
        pytest.param(
            _helper_removed_below_a_restore_on_the_disk,
            _helper_disk_removed_below_a_restore,
            id="a-removal-below-a-restore-in-a-directory-on-the-disk",
        ),
        pytest.param(
            _helper_removed_then_restored_on_the_disk,
            _helper_disk_removed_then_restored,
            id="a-restore-over-a-removal-in-a-directory-on-the-disk",
        ),
        pytest.param(
            _helper_removed_below_a_restore_in_a_restore,
            _helper_disk_removed_below_a_restore_in_a_restore,
            id="a-removal-below-a-restore-in-a-restored-directory",
        ),
        pytest.param(
            _helper_removed_then_restored_in_a_restore,
            _helper_disk_removed_then_restored_in_a_restore,
            id="a-restore-over-a-removal-in-a-restored-directory",
        ),
    ],
)
@pytest.mark.usefixtures("set_project_root")
def test_a_directory_hash_through_the_view_is_the_runs(
    tmp_path: pathlib.Path,
    record: Callable[[pathlib.Path, workspace.Foreseen, pathlib.Path], None],
    write: Callable[[pathlib.Path], None],
    hashed: Callable[[pathlib.Path, state_dir.View], tuple[object, object]],
) -> None:
    """The run's writes change what out holds: a removal of a member on the disk or in a
    directory a restore wrote, a restore below such a removal, a restore inside a restored
    directory, or a removal inside a restore in either, with the same writes in the other
    order as its control. A hash of out through the prediction's view, given no member filter
    (as a mapped stage's key read gives none) or as an output check makes it, is the hash of
    the disk once the run wrote: each write applies in the run's order, so a removal below a
    restore deletes what that restore wrote, and a restore below a removal writes again."""
    root = tmp_path / "out"
    view = workspace.Foreseen.empty()
    record(root, view, tmp_path / "source")

    foreseen = hashed(root, view)
    removal.clear_path(root)
    write(root)

    assert foreseen == hashed(root, disk.DISK)


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a mode-000 file")
def test_a_removed_directory_is_left_out_of_the_hash_whole_unread(tmp_path: pathlib.Path) -> None:
    """The run removes the directory gone, which holds a file this user cannot read: the hash
    through the view never enters gone, so it reads none of its members, and is the hash of the
    disk after the removal; the whole disk's hash fails on that file."""
    root = tmp_path / "out"
    gone = root / "gone"
    (gone / "deeper").mkdir(parents=True)
    (root / "kept.txt").write_text("kept")
    (gone / "seen.txt").write_text("seen")
    secret = gone / "deeper" / "secret.txt"
    secret.write_text("secret")
    secret.chmod(0)
    view = _foreseen(gone)

    foreseen = cache.hash_directory(root, view=view, published=None)
    with pytest.raises(PermissionError):
        cache.hash_directory(root, view=disk.DISK, published=None)
    removal.clear_path(gone)

    assert foreseen == cache.hash_directory(root, view=disk.DISK, published=None)
    assert [entry["relpath"] for entry in foreseen["listing"]["files"]] == ["kept.txt"]


# =============================================================================
# ``writable`` of a directory a write of the run made writable
# =============================================================================


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes in a directory whatever its mode")
def test_the_write_bit_one_unlink_sets_lets_the_next_unlink_in_that_directory_through(
    tmp_path: pathlib.Path,
) -> None:
    """Two files stand in a directory of this user's with its owner write bit clear. The run's
    unlink of the first sets that bit to unlink it (``removal.unlink``), so its unlink of the
    second passes at once: the foreseen removals read that bit through the view and foresee
    both, recording the bit and each entry deleted."""
    directory = tmp_path / "d"
    directory.mkdir()
    files = [directory / "a.txt", directory / "b.txt"]
    for path in files:
        path.write_text("x")
    directory.chmod(0o555)
    view = workspace.Foreseen.empty()
    removed = list[pathlib.Path]()

    foreseen = [removal.clear_problem(path, view, removed) for path in files]
    for path in files:
        removal.clear_path(path)

    assert foreseen == [None, None]
    assert removed == files
    assert view.bits() == {_resolved(directory)}
    assert (os.listdir(directory), directory.stat().st_mode & stat.S_IWUSR) == ([], stat.S_IWUSR)


def _helper_bit_recorded(directory: pathlib.Path) -> workspace.Foreseen:
    """A view in which the run's removal of ``directory/a.txt`` (``removal.clear_problem``)
    deletes it and sets the owner write bit of ``directory``, which the removal needs."""
    view = workspace.Foreseen.empty()
    removed = list[pathlib.Path]()
    assert removal.clear_problem(directory / "a.txt", view, removed) is None
    view.remove(removed)
    return view


def _helper_bit_alone(directory: pathlib.Path) -> workspace.Foreseen:
    """A view that records only the owner write bit of ``directory``, as a chmod of the run set
    it (``Foreseen.with_bits``), and no removal or restore."""
    return workspace.Foreseen.with_bits([_resolved(directory)])


def _helper_mode_reads(
    view: state_dir.View, paths: Iterable[pathlib.Path]
) -> list[tuple[int, int, bool]]:
    """Each path's permission bits as ``lstat`` and ``stat`` read them through ``view``, and
    whether this user may write in it."""
    return [
        (
            stat.S_IMODE(view.lstat(path).st_mode),
            stat.S_IMODE(view.stat(path).st_mode),
            view.access(path, os.W_OK),
        )
        for path in paths
    ]


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes in a directory whatever its mode")
@pytest.mark.parametrize(
    "record",
    [
        pytest.param(_helper_bit_recorded, id="with-the-removal"),
        pytest.param(_helper_bit_alone, id="the-bit-alone"),
    ],
)
def test_a_directory_whose_write_bit_the_run_sets_reads_with_that_bit(
    tmp_path: pathlib.Path, record: Callable[[pathlib.Path], workspace.Foreseen]
) -> None:
    """d (mode 0o555) holds a.txt, and link is a symlink to d. The run's removal of d/a.txt
    sets d's owner write bit (``removal.unlink``): through the view d reads with that bit, by
    its own path and through link, in its status and this user's access, as the disk does once
    the removal ran. The directory other (mode 0o555), which no write reaches, keeps its mode on
    both sides."""
    directory = tmp_path / "d"
    directory.mkdir()
    (directory / "a.txt").write_text("x")
    other = tmp_path / "other"
    other.mkdir()
    (tmp_path / "link").symlink_to("d")
    for path in (directory, other):
        path.chmod(0o555)
    paths = [directory, tmp_path / "link", other]
    view = record(directory)

    foreseen = _helper_mode_reads(view, paths)
    removal.clear_path(directory / "a.txt")

    assert (
        foreseen
        == _helper_mode_reads(disk.DISK, paths)
        == [(0o755, 0o755, True), (0o777, 0o755, True), (0o555, 0o555, False)]
    )


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes in a directory whatever its mode")
def test_an_entry_made_in_a_directory_a_chmod_made_writable_is_foreseen_made(
    tmp_path: pathlib.Path,
) -> None:
    """A chmod of the run set the owner write bit of a directory this user owns: an entry, and
    directories below it, made there after it are foreseen made through the view, where the
    disk read now refuses them, and are made once the bit is set."""
    directory = tmp_path / "d"
    directory.mkdir()
    directory.chmod(0o555)
    made = directory / "new" / "deeper"
    view = workspace.Foreseen.empty()
    view.keep_write_bit(directory)

    foreseen = (
        state_dir.creation_errno(directory, view),
        state_dir.made_dirs_problem(made, view),
    )
    on_disk = (
        state_dir.creation_errno(directory, disk.DISK),
        state_dir.made_dirs_problem(made, disk.DISK),
    )
    directory.chmod(0o755)
    made.mkdir(parents=True)

    assert foreseen == (None, None)
    assert on_disk[0] == errno.EACCES
    assert isinstance(on_disk[1], OSError) and on_disk[1].errno == errno.EACCES


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes in a directory whatever its mode")
def test_a_walk_below_a_directory_whose_write_bit_the_run_sets_reads_with_that_bit(
    tmp_path: pathlib.Path,
) -> None:
    """A chmod of the run set the owner write bit of top/d (mode 0o555), and the record holds no
    other write. The view a walk of top reads below it (``View.within``) reads d with that bit, in
    its status, this user's access and ``writable``, as the disk does once the chmod ran; below
    the directory other, which holds no such bit, the walk reads the disk itself."""
    top = tmp_path / "top"
    directory = top / "d"
    directory.mkdir(parents=True)
    other = tmp_path / "other"
    other.mkdir()
    directory.chmod(0o555)
    view = workspace.Foreseen.empty()
    view.keep_write_bit(directory)

    below = view.within(top)
    foreseen = _helper_mode_reads(below, [directory]), below.writable(directory)
    directory.chmod(0o755)

    assert foreseen == (_helper_mode_reads(disk.DISK, [directory]), True)
    assert view.within(other) is disk.DISK


# =============================================================================
# A strict type check raises what its ``stat`` meets, but "no such file"
# =============================================================================


def _helper_strict(
    check: Callable[[state_dir.View, pathlib.Path], bool],
    view: state_dir.View,
    path: pathlib.Path,
) -> bool | int | None:
    """``check`` of ``path`` through ``view``, or the errno it raises."""
    try:
        return check(view, path)
    except OSError as error:
        return error.errno


def _helper_open_answer(
    call: Callable[[], object],
) -> tuple[object, ...]:
    """The error ``call`` raises, by type, errno and name; else "read" with what it returns: of a
    status, its file type and, for a regular file, its size and owner execute bit, the fields a
    check reads that the run's writes decide; a descriptor's bytes for a descriptor (which is
    closed); any other answer as it is."""
    try:
        found = call()
    except OSError as error:
        return type(error), error.errno, error.filename
    if isinstance(found, os.stat_result):
        kind = stat.S_IFMT(found.st_mode)
        if kind != stat.S_IFREG:
            return "read", kind
        return "read", kind, found.st_size, bool(found.st_mode & stat.S_IXUSR)
    if isinstance(found, int) and not isinstance(found, bool):
        with open(found, "rb") as opened:
            return "read", opened.read()
    return "read", found


@pytest.mark.parametrize("spelled", [True, False], ids=["trailing-slash", "empty"])
@pytest.mark.parametrize("kind", ["disk", "untouched", "touched"])
def test_a_read_of_a_spelling_pathlib_would_change_meets_what_its_raw_open_meets(
    tmp_path: pathlib.Path, spelled: bool, kind: str
) -> None:
    """``pathlib.Path`` reads ``x.py/`` as ``x.py`` and ``""`` as ``.``, but the kernel refuses
    ``x.py/`` where x.py is no directory (ENOTDIR) and finds nothing at ``""`` (ENOENT). x.py is
    a file on the disk, or, for the touched view, a directory the run's restore replaces with a
    file. Each view's open and byte read of the spelling meet what the raw open meets once the
    run's writes ran, and no restored entry answers for the spelling, though one answers for
    x.py itself in the touched view."""
    path = tmp_path / "x.py"
    view: state_dir.View = disk.DISK
    if kind == "touched":
        path.mkdir()
        foreseen = workspace.Foreseen.empty()
        foreseen.restore(path, _helper_file_restored(tmp_path / "source.py", "x"))
        view = foreseen
    else:
        path.write_text("x")
        if kind == "untouched":
            foreseen = workspace.Foreseen.empty()
            foreseen.remove([tmp_path / "other"])
            view = foreseen
    text = f"{path}/" if spelled else ""

    opened = _helper_open_answer(lambda: view.open_regular(text))
    read = _helper_open_answer(lambda: workspace.read_bytes(view, text, None))
    stated = _helper_open_answer(lambda: view.stat(text))
    restored = (view.restored(text), view.restored(os.fspath(path)) is not None)
    if kind == "touched":
        removal.clear_path(path)
        path.write_text("x")
    ran = _helper_open_answer(lambda: os.open(text, os.O_RDONLY))
    ran_stat = _helper_open_answer(lambda: os.stat(text))

    assert ran != "read"
    assert ran_stat != "read"
    assert (opened, read, stated, restored) == (ran, ran, ran_stat, (None, kind == "touched"))


def test_a_trailing_slash_on_a_directory_a_restore_writes_stays_in_the_errors_name(
    tmp_path: pathlib.Path,
) -> None:
    """The run's restore replaces the file d with a directory. An open and a byte read of ``d/``
    meet d's ``EISDIR`` naming ``d/``, as the kernel's open spells it, through the view as on the
    disk once the restore ran."""
    path = tmp_path / "d"
    path.write_text("old")
    view = workspace.Foreseen.empty()
    view.restore(path, _DIRECTORY)
    text = f"{path}/"

    foreseen = (
        _helper_open_answer(lambda: view.open_regular(text)),
        _helper_open_answer(lambda: workspace.read_bytes(view, text, None)),
    )
    _helper_restore_on_disk(path, _DIRECTORY)

    assert (
        foreseen
        == (
            _helper_open_answer(lambda: regular_file.open_regular_file(text)),
            _helper_open_answer(lambda: workspace.read_bytes(disk.DISK, text, None)),
        )
        == ((IsADirectoryError, errno.EISDIR, text),) * 2
    )


def _helper_status_answer(
    call: Callable[[], os.stat_result],
) -> tuple[type[OSError], int | None, object] | int:
    """The error ``call`` raises, by type, errno and name, or the file type of the status it
    gives."""
    try:
        found = call()
    except OSError as error:
        return type(error), error.errno, error.filename
    return stat.S_IFMT(found.st_mode)


@pytest.mark.parametrize("spelling", ["link-to-a-directory", "file", "empty", "dot-part"])
@pytest.mark.parametrize("kind", ["disk", "untouched", "touched"])
def test_a_status_read_of_a_spelling_pathlib_would_change_meets_the_raw_reads(
    tmp_path: pathlib.Path, spelling: str, kind: str
) -> None:
    """``pathlib.Path`` drops the ``/`` of ``link/`` and ``f/``, reads ``""`` as ``.`` and
    ``real/./absent`` as ``real/absent``, but the kernel follows the symlink link to the
    directory it names for ``link/``, in ``lstat`` too, refuses ``f/`` where f is a file
    (ENOTDIR), finds nothing at ``""`` (ENOENT) and names ``real/./absent`` as spelled in its
    error. Each view's ``lstat``, ``stat`` and ``realpath`` of the spelling answer what the raw
    calls answer once the run's writes ran: on the disk, through a record that touches neither,
    and through one whose restores write the directory link names, in place of a file, and the
    file f, in place of a directory."""
    target = tmp_path / "real"
    link = tmp_path / "link"
    link.symlink_to("real")
    file = tmp_path / "f"
    view: state_dir.View = disk.DISK
    if kind == "touched":
        target.write_text("old")
        file.mkdir()
        foreseen = workspace.Foreseen.empty()
        foreseen.restore(target, _DIRECTORY)
        foreseen.restore(file, _helper_file_restored(tmp_path / "source", "x"))
        view = foreseen
    else:
        target.mkdir()
        file.write_text("x")
        if kind == "untouched":
            foreseen = workspace.Foreseen.empty()
            foreseen.remove([tmp_path / "other"])
            view = foreseen
    text = {
        "link-to-a-directory": f"{link}/",
        "file": f"{file}/",
        "empty": "",
        "dot-part": f"{target}/./absent",
    }[spelling]

    predicted = (
        _helper_status_answer(lambda: view.lstat(text)),
        _helper_status_answer(lambda: view.stat(text)),
        view.realpath(text),
    )
    if kind == "touched":
        _helper_restore_on_disk(target, _DIRECTORY)
        removal.clear_path(file)
        file.write_text("x")

    assert predicted == (
        _helper_status_answer(lambda: os.lstat(text)),
        _helper_status_answer(lambda: os.stat(text)),
        os.path.realpath(text),
    )


def _helper_kind_failing_for(name: str) -> Callable[[os.DirEntry[str]], int]:
    """``dir_entries.entry_kind_strict``, whose type read of the entry ``name`` fails with
    ``EIO``, naming the entry as the listing gives its path."""
    real = dir_entries.entry_kind_strict

    def kind(entry: os.DirEntry[str]) -> int:
        if entry.name == name:
            raise OSError(errno.EIO, os.strerror(errno.EIO), entry.path)
        return real(entry)

    return kind


def test_a_strict_listing_through_a_restored_directory_names_the_entry_as_spelled(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run restores the directory root/r, and a strict listing of ``root/r/..`` reads the
    type of each entry of root, where the read of x.txt fails. Through the view, which resolves
    ``root/r/..`` through that restore and lists root, the listing raises that read's error
    naming ``root/r/../x.txt``, as the run's listing of the path it was given names it."""
    root = tmp_path / "root"
    root.mkdir()
    (root / "x.txt").write_text("x")
    monkeypatch.setattr(dir_entries, "entry_kind_strict", _helper_kind_failing_for("x.txt"))
    view = workspace.Foreseen.empty()
    view.restore(root / "r", _DIRECTORY)
    listed = root / "r" / ".."

    predicted = _helper_open_answer(lambda: view.entries_strict(listed))
    _helper_restore_on_disk(root / "r", _DIRECTORY)

    assert (
        predicted
        == _helper_open_answer(lambda: disk.DISK.entries_strict(listed))
        == (OSError, errno.EIO, os.path.join(os.fspath(listed), "x.txt"))
    )


def _helper_entry_under_a_removed_directory(
    root: pathlib.Path, view: workspace.Foreseen, below: str
) -> tuple[pathlib.Path, Callable[[], None]]:
    """root/gone holds ``below``; the run removes gone. Returns root/gone/``below`` and the
    run's write."""
    (root / "gone" / below).parent.mkdir(parents=True, exist_ok=True)
    (root / "gone" / below).write_text("x")
    view.remove([root / "gone"])
    return root / "gone" / below, functools.partial(removal.clear_path, root / "gone")


def _helper_entry_under_a_restored_file(
    root: pathlib.Path, view: workspace.Foreseen, below: str
) -> tuple[pathlib.Path, Callable[[], None]]:
    """root/f is a directory holding ``below``; the run restores the file f in its place.
    Returns root/f/``below`` and the run's write."""
    (root / "f" / below).parent.mkdir(parents=True, exist_ok=True)
    (root / "f" / below).write_text("x")
    view.restore(root / "f", _helper_file_restored(root.parent / "source", "x"))

    def write() -> None:
        removal.clear_path(root / "f")
        (root / "f").write_text("x")

    return root / "f" / below, write


def _helper_entry_past_a_restored_directory(
    root: pathlib.Path, view: workspace.Foreseen, below: str
) -> tuple[pathlib.Path, Callable[[], None]]:
    """The run restores the directory root/r; root holds nothing at ``below``. Returns
    root/r/../``below`` and the run's write."""
    view.restore(root / "r", _DIRECTORY)
    return root / "r" / ".." / below, functools.partial(
        _helper_restore_on_disk, root / "r", _DIRECTORY
    )


@pytest.mark.parametrize("read", ["lstat", "readlink"])
@pytest.mark.parametrize("below", ["x", "y/x"], ids=["in-it", "two-below"])
@pytest.mark.parametrize(
    "layout",
    [
        pytest.param(_helper_entry_under_a_removed_directory, id="under-a-removed-directory"),
        pytest.param(_helper_entry_under_a_restored_file, id="under-a-restored-file"),
        pytest.param(_helper_entry_past_a_restored_directory, id="past-a-restored-directory"),
    ],
)
def test_an_entry_read_through_a_record_names_the_path_it_was_given(
    tmp_path: pathlib.Path,
    read: str,
    below: str,
    layout: Callable[
        [pathlib.Path, workspace.Foreseen, str], tuple[pathlib.Path, Callable[[], None]]
    ],
) -> None:
    """A path object whose directory the record resolves, to or below a removed directory or a
    file a restore writes, or past a directory a restore writes by ``..``: its ``lstat`` and
    ``readlink`` through the view fail as the run's do once the writes ran, naming the path as
    given, not a directory on its way or the entry its directory resolves to."""
    root = tmp_path / "root"
    root.mkdir()
    view = workspace.Foreseen.empty()
    path, write = layout(root, view, below)

    predicted = _helper_open_answer(lambda: getattr(view, read)(path))
    write()

    ran = _helper_open_answer(lambda: getattr(os, read)(path))
    assert isinstance(ran, tuple), ran
    assert ran[2] == os.fspath(path)
    assert predicted == ran


def _helper_dot_dot_after_a_restored_file(
    root: pathlib.Path, view: workspace.Foreseen, below: str
) -> tuple[pathlib.Path, Callable[[], None]]:
    """root/f is a directory; the run restores the file f in its place. Returns
    root/f/../``below`` and the run's write."""
    (root / "f").mkdir()
    view.restore(root / "f", _helper_file_restored(root.parent / "source", "x"))

    def write() -> None:
        removal.clear_path(root / "f")
        (root / "f").write_text("x")

    return root / "f" / ".." / below, write


def _helper_dot_dot_after_a_made_directory(
    root: pathlib.Path, view: workspace.Foreseen, below: str
) -> tuple[pathlib.Path, Callable[[], None]]:
    """The run restores the file root/m/``below``, which makes the directory m on its way.
    Returns root/m/.. and the run's write."""
    view.restore(root / "m" / below, _helper_file_restored(root.parent / "source", "x"))

    def write() -> None:
        (root / "m").mkdir()
        (root / "m" / below).write_text("x")

    return root / "m" / "..", write


def _helper_link_past_a_restored_directory(
    root: pathlib.Path, view: workspace.Foreseen, below: str
) -> tuple[pathlib.Path, Callable[[], None]]:
    """The run restores the directory root/r; root/``below`` is a symlink to nothing. Returns
    root/r/../``below`` and the run's write."""
    (root / below).symlink_to(root / "nowhere")
    return _helper_entry_past_a_restored_directory(root, view, below)


def _helper_device_past_a_restored_directory(
    root: pathlib.Path, view: workspace.Foreseen, below: str
) -> tuple[pathlib.Path, Callable[[], None]]:
    """The run restores the directory root/r; root/``below`` is a symlink to the device
    /dev/null. Returns root/r/../``below`` and the run's write."""
    (root / below).symlink_to("/dev/null")
    return _helper_entry_past_a_restored_directory(root, view, below)


def _helper_directory_restored_over(
    root: pathlib.Path, view: workspace.Foreseen, below: str
) -> tuple[pathlib.Path, Callable[[], None]]:
    """The run restores the directory root/r, holding the file x, in place of whatever stands
    there, a symlink replaced, its target untouched. Returns root/r/``below`` and the run's
    write."""
    source = root.parent / "source"
    restored = _helper_tree_restored(source, {"x": "x"})
    view.restore(
        root / "r",
        restored._replace(
            checkouts={"x": restore_record.Checkout(config.CheckoutMode.COPY, source / "x")}
        ),
    )

    def write() -> None:
        removal.clear_path(root / "r")
        (root / "r").mkdir()
        (root / "r" / "x").write_text("x")

    return root / "r" / below, write


def _helper_directory_over_a_link_loop(
    root: pathlib.Path, view: workspace.Foreseen, below: str
) -> tuple[pathlib.Path, Callable[[], None]]:
    """root/r is a symlink to itself (``_helper_directory_restored_over``)."""
    (root / "r").symlink_to("r")
    return _helper_directory_restored_over(root, view, below)


def _helper_directory_over_a_link_into_a_locked_directory(
    root: pathlib.Path, view: workspace.Foreseen, below: str
) -> tuple[pathlib.Path, Callable[[], None]]:
    """root/r is a symlink into root/locked, which this user cannot search
    (``_helper_directory_restored_over``)."""
    (root / "locked").mkdir(mode=0)
    (root / "r").symlink_to(root / "locked" / "d")
    return _helper_directory_restored_over(root, view, below)


def _helper_slashed_link_to_a_restored_file(
    root: pathlib.Path, view: workspace.Foreseen, below: str
) -> tuple[pathlib.Path, Callable[[], None]]:
    """root/``below`` is a symlink to ``raw/``, which does not stand; the run restores the file
    raw. Returns root/``below`` and the run's write."""
    (root / below).symlink_to("raw/")
    view.restore(root / "raw", _helper_file_restored(root.parent / "source", "x"))

    def write() -> None:
        (root / "raw").write_text("x")

    return root / below, write


def _helper_slashed_link_to_a_removed_directory(
    root: pathlib.Path, view: workspace.Foreseen, below: str
) -> tuple[pathlib.Path, Callable[[], None]]:
    """root/``below`` is a symlink to ``raw/``, a directory holding x; the run removes raw.
    Returns root/``below`` and the run's write."""
    (root / "raw").mkdir()
    (root / "raw" / "x").write_text("x")
    (root / below).symlink_to("raw/")
    view.remove([root / "raw"])
    return root / below, functools.partial(removal.clear_path, root / "raw")


def _helper_entry_below_a_slashed_link(
    root: pathlib.Path, view: workspace.Foreseen, below: str
) -> tuple[pathlib.Path, Callable[[], None]]:
    """root/data/``below``, through the symlink data to ``raw/``, where the run restores the file
    raw (``_helper_slashed_link_to_a_restored_file``)."""
    path, write = _helper_slashed_link_to_a_restored_file(root, view, "data")
    return path / below, write


def _helper_missing_past_a_file_in_a_restored_directory(
    root: pathlib.Path, view: workspace.Foreseen, below: str
) -> tuple[pathlib.Path, Callable[[], None]]:
    """The run restores the directory root/r, holding the file f. Returns root/r/f/../``below``
    and the run's write."""
    view.restore(root / "r", _helper_tree_restored(root.parent / "source", {"f": "x"}))

    def write() -> None:
        (root / "r").mkdir()
        (root / "r" / "f").write_text("x")

    return root / "r" / "f" / ".." / below, write


_READS: dict[str, Callable[[state_dir.View, Any], object]] = {
    "entries": lambda view, path: view.entries(path),
    "exists": state_dir.exists,
    "hash_file_record": lambda view, path: cache.hash_file_record(path, view=view, published=None),
    "is_file": state_dir.is_file_lenient,
    "lstat": lambda view, path: view.lstat(path),
    "open_regular": lambda view, path: view.open_regular(path),
    "read_bytes": lambda view, path: workspace.read_bytes(view, path, None),
    "read_only": lambda view, path: view.read_only(path),
    "readlink": lambda view, path: view.readlink(path),
    "stat": lambda view, path: view.stat(path),
}
"""Each read through a view; the run's own is the same read through the disk (``disk.DISK``),
the kernel's call, whose open of a file refuses a directory as ``open`` does."""

# A path object alone, as the protocol takes it
_PATH_ONLY_READS = frozenset(
    {"entries", "exists", "hash_file_record", "is_file", "read_only", "readlink"}
)


@pytest.mark.parametrize("read", sorted(_READS))
@pytest.mark.parametrize(
    ("layout", "below"),
    [
        pytest.param(_helper_entry_under_a_restored_file, "x", id="below-a-restored-file"),
        pytest.param(_helper_dot_dot_after_a_restored_file, "plain", id="dot-dot-after-a-file"),
        pytest.param(_helper_dot_dot_after_a_restored_file, "", id="dot-dot-after-a-file-itself"),
        pytest.param(_helper_entry_past_a_restored_directory, "missing", id="missing-past-a-dir"),
        pytest.param(
            _helper_entry_past_a_restored_directory, "missing/..", id="missing-dir-past-a-dir"
        ),
        pytest.param(_helper_entry_past_a_restored_directory, "plain", id="file-past-a-dir"),
        pytest.param(_helper_link_past_a_restored_directory, "dangling", id="link-past-a-dir"),
        pytest.param(_helper_device_past_a_restored_directory, "null", id="device-past-a-dir"),
        pytest.param(_helper_dot_dot_after_a_made_directory, "made", id="dot-dot-after-a-made-dir"),
        pytest.param(_helper_directory_over_a_link_loop, "x", id="below-a-dir-over-a-link-loop"),
        pytest.param(
            _helper_directory_over_a_link_into_a_locked_directory,
            "x",
            id="below-a-dir-over-a-link-into-a-locked-dir",
            marks=_SKIP_AS_ROOT,
        ),
        pytest.param(_helper_slashed_link_to_a_restored_file, "data", id="slashed-link-to-a-file"),
        pytest.param(
            _helper_slashed_link_to_a_removed_directory, "data", id="slashed-link-to-a-removed-dir"
        ),
        pytest.param(_helper_entry_below_a_slashed_link, "x", id="below-a-slashed-link"),
        pytest.param(
            _helper_missing_past_a_file_in_a_restored_directory,
            "missing",
            id="missing-past-a-file-in-a-dir",
        ),
    ],
)
def test_a_read_through_a_record_meets_what_the_runs_read_meets(
    tmp_path: pathlib.Path,
    read: str,
    layout: Callable[
        [pathlib.Path, workspace.Foreseen, str], tuple[pathlib.Path, Callable[[], None]]
    ],
    below: str,
) -> None:
    """root holds the file plain. Through a view whose record restores the file f, in place of
    a directory, the directory r, or a file in m, a directory it makes on its way, a read of f/x,
    f/.. or f/../plain meets the ``ENOTDIR`` of the kernel's lookup past the file f, and so does
    one of r/f/../missing where the restored r holds the file f; one of r/../missing or
    r/../missing/.. meets its ``ENOENT``, and one of r/../dangling, a symlink to nothing, the
    ``ENOENT`` of its target, each naming the path as given, whether a path object or its text;
    one of r/../plain reads plain, and one of r/../null the device /dev/null its link names; one
    of m/.. reaches root, a directory, which a listing lists, an open of a file refuses and no
    ``readlink`` reads as a symlink. Where r is restored in place of a symlink to itself or into
    a directory this user cannot search, one of r/x reads x. Through the link data, whose target
    text ``raw/`` ends in a slash, a read of data or data/x meets ``ENOTDIR`` where the run
    restores the file raw and ``ENOENT`` where it removes raw. Each answer, a status by its file
    type, size and execute bit, is the run's own read's once the writes ran."""
    root = tmp_path / "root"
    root.mkdir()
    (root / "plain").write_text("p")
    view = workspace.Foreseen.empty()
    path, write = layout(root, view, below)
    spellings = (path,) if read in _PATH_ONLY_READS else (path, os.fspath(path))

    predicted = [
        _helper_open_answer(lambda spelled=spelled: _READS[read](view, spelled))
        for spelled in spellings
    ]
    write()

    ran = _helper_open_answer(lambda: _READS[read](disk.DISK, path))
    assert predicted == [ran] * len(spellings)


@pytest.mark.parametrize("spelling", ["path", "text"])
def test_a_stat_through_a_record_the_disk_fails_names_the_path_it_was_given(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, spelling: str
) -> None:
    """The run restores the directory root/r, and the kernel's ``stat`` of root/plain fails
    (``EIO``). A ``stat`` of r/../plain through the view reads root/plain on the disk and meets
    that error, naming r/../plain as given, a path object as its text, as the run's ``stat``
    names it."""
    root = tmp_path / "root"
    root.mkdir()
    (root / "plain").write_text("p")
    view = workspace.Foreseen.empty()
    path, write = _helper_entry_past_a_restored_directory(root, view, "plain")
    failing = {os.fspath(root / "plain")}
    real_stat = os.stat

    def faulted(target: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        if isinstance(target, str | os.PathLike) and os.fspath(target) in failing:
            raise OSError(errno.EIO, os.strerror(errno.EIO), os.fspath(target))
        return real_stat(target, *args, **kwargs)

    monkeypatch.setattr(os, "stat", faulted)
    spelled = path if spelling == "path" else os.fspath(path)
    predicted = _helper_open_answer(lambda: view.stat(spelled))
    write()
    # The run's kernel resolves r/../plain to root/plain once r exists; this fault keys the text.
    failing.add(os.fspath(path))

    ran = _helper_open_answer(lambda: os.stat(path))
    assert predicted == ran == (OSError, errno.EIO, os.fspath(path))


@pytest.mark.parametrize("read", ["open_regular", "read_bytes"])
@pytest.mark.parametrize(
    "spelled",
    ["{root}//d/x", "{root}/./d/x", "./d/x"],
    ids=["doubled-slash", "dot-component", "leading-dot"],
)
@pytest.mark.parametrize("write", ["removed", "restored-a-file"])
def test_a_read_through_a_record_names_the_path_as_spelled_in_the_lookup_error_it_meets(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    read: str,
    spelled: str,
    write: str,
) -> None:
    """root/d is a directory holding x, and root is the working directory. Through a view whose
    record removes d, or restores a file at d, an open of d/x spelled with a doubled slash, a
    `.` component or a leading `./` meets the kernel's lookup error, ``ENOENT`` or ``ENOTDIR``,
    naming the path as spelled, which the run's own open of that text names once the writes
    ran."""
    root = tmp_path / "root"
    (root / "d").mkdir(parents=True)
    (root / "d" / "x").write_text("x")
    monkeypatch.chdir(root)
    text = spelled.format(root=root)
    view = workspace.Foreseen.empty()
    if write == "removed":
        view.remove([root / "d"])
    else:
        view.restore(root / "d", _helper_file_restored(tmp_path / "source", "x"))

    predicted = _helper_open_answer(lambda: _READS[read](view, text))
    removal.clear_path(root / "d")
    if write != "removed":
        (root / "d").write_text("x")
    ran = _helper_open_answer(lambda: _READS[read](disk.DISK, text))

    assert ran[2] == text
    assert predicted == ran


def _helper_fifo_answer(read: Callable[[], object], fifo: pathlib.Path) -> object:
    """``read``'s answer (``_helper_open_answer``) while a writer thread writes w to the FIFO
    ``fifo`` once a reader opens it, and closes it."""

    def write() -> None:
        with contextlib.suppress(OSError), open(fifo, "wb") as opened:
            opened.write(b"w")

    writer = threading.Thread(target=write, daemon=True)
    writer.start()
    try:
        return _helper_open_answer(read)
    finally:
        for _ in range(50):
            if not writer.is_alive():
                break
            # A writer's open waits for a reader; one that opens without waiting lets it go
            os.close(os.open(fifo, os.O_RDONLY | os.O_NONBLOCK))
            writer.join(0.1)


@pytest.mark.parametrize("where", ["run", "prediction"])
def test_a_byte_read_of_a_fifo_past_a_restored_directory_waits_for_its_writer_as_the_runs_does(
    tmp_path: pathlib.Path, where: str
) -> None:
    """root/fifo is a FIFO, and the run restores the directory root/r. A byte read of
    r/../fifo opens the FIFO, which waits for a writer, and reads what it writes: through the
    view, as on the disk once the restore ran."""
    root = tmp_path / "root"
    root.mkdir()
    os.mkfifo(root / "fifo")
    view = workspace.Foreseen.empty()
    path, write = _helper_entry_past_a_restored_directory(root, view, "fifo")
    reader: state_dir.View = view
    if where == "run":
        write()
        reader = disk.DISK

    answer = _helper_fifo_answer(lambda: workspace.read_bytes(reader, path, None), root / "fifo")
    assert answer == ("read", b"w")


@_SKIP_AS_ROOT
def test_a_status_of_a_relative_path_whose_working_directory_cannot_be_searched_fails_as_the_runs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run restores the file root/f, and the working directory root cannot be searched. A
    ``stat`` of the relative path f through the view, which takes the device of the nearest
    directory above f the disk can stat, finds none up to f's root, and fails with the error
    that ``stat`` meets there, naming f, as the run's ``stat`` of f fails, rather than climb for
    ever."""
    root = tmp_path / "root"
    root.mkdir()
    view = workspace.Foreseen.empty()
    view.restore(root / "f", _helper_file_restored(tmp_path / "source", "x"))
    (root / "f").write_text("x")
    calls = [0]
    real_stat = disk.Disk.stat

    def counted(self: disk.Disk, path: pathlib.Path) -> os.stat_result:
        calls[0] += 1
        if calls[0] > 100:
            raise RuntimeError("the device's directory is looked up for ever")
        return real_stat(self, path)

    monkeypatch.setattr(disk.Disk, "stat", counted)
    monkeypatch.chdir(root)
    root.chmod(0o600)

    predicted = _helper_open_answer(lambda: view.stat(pathlib.Path("f")))
    ran = _helper_open_answer(lambda: os.stat("f"))
    assert predicted == ran == (PermissionError, errno.EACCES, "f")


@pytest.mark.skipif(os.geteuid() == 0, reason="root searches a directory whatever its mode")
@pytest.mark.parametrize(
    ("strict", "plain", "kind", "other"),
    [
        pytest.param(
            state_dir.is_dir_strict, state_dir.is_dir_lenient, "d", "f.txt", id="directory"
        ),
        pytest.param(state_dir.is_file_strict, state_dir.is_file_lenient, "f.txt", "d", id="file"),
    ],
)
def test_a_strict_type_check_raises_what_its_stat_meets_but_no_such_file(
    tmp_path: pathlib.Path,
    strict: Callable[[state_dir.View, pathlib.Path], bool],
    plain: Callable[[state_dir.View, pathlib.Path], bool],
    kind: str,
    other: str,
) -> None:
    """top holds a directory d, a file f.txt, gone (a file the run removes) and locked, a
    directory this user cannot search that holds one of each. Through a prediction's view a
    strict check answers True for its own kind and False for the other kind, a missing path and
    gone; for its kind in locked it raises the ``EACCES`` of the lookup, which the plain check
    hides."""
    top = tmp_path / "top"
    locked = top / "locked"
    for directory in (top, locked):
        (directory / "d").mkdir(parents=True)
        (directory / "f.txt").write_text("x")
    (top / "gone").write_text("x")
    locked.chmod(0)
    view = workspace.Foreseen.empty()
    view.remove([top / "gone"])

    found = [
        _helper_strict(strict, view, top / name)
        for name in (kind, other, "missing", "gone", f"locked/{kind}")
    ]

    assert found == [True, False, False, False, errno.EACCES]
    assert plain(view, locked / kind) is False


# =============================================================================
# ``lexists`` and ``lstat`` of a removed entry
# =============================================================================


def _helper_unwritable_directory(gone: pathlib.Path) -> None:
    gone.mkdir()
    gone.chmod(0o555)


def _helper_file(gone: pathlib.Path) -> None:
    gone.write_text("the user's file\n")


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes in a directory whatever its mode")
@pytest.mark.parametrize(
    ("make", "made", "refused"),
    [
        pytest.param(
            _helper_unwritable_directory,
            "gone/new/deeper",
            errno.EACCES,
            id="below-an-unwritable-directory",
        ),
        pytest.param(_helper_file, "gone", errno.EEXIST, id="where-a-file-stands"),
        pytest.param(_helper_file, "gone/new", errno.ENOTDIR, id="below-a-file"),
    ],
)
def test_directories_made_where_a_removed_entry_stood_meet_the_directory_above_it(
    tmp_path: pathlib.Path, make: Callable[[pathlib.Path], None], made: str, refused: int
) -> None:
    """The run removes the entry gone, a directory this user cannot write in or a file, then
    makes the directory ``made`` and those above it: the view reads gone as absent, so the make
    meets only the writable directory above it, as the run's does once gone is removed; the disk
    read now refuses the make, at gone or below it."""
    gone = tmp_path / "gone"
    make(gone)
    view = _foreseen(gone)

    foreseen = state_dir.made_dirs_problem(tmp_path / made, view)
    on_disk = state_dir.made_dirs_problem(tmp_path / made, disk.DISK)
    removal.clear_path(gone)
    (tmp_path / made).mkdir(parents=True)

    assert foreseen is None
    assert isinstance(on_disk, OSError) and on_disk.errno == refused


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes in a directory whatever its mode")
def test_an_entry_made_below_a_removed_directory_meets_the_directory_above_it(
    tmp_path: pathlib.Path,
) -> None:
    """The run removes the directory gone, which this user cannot write in, then makes an entry
    in gone/new: the view reads gone as absent, so the entry meets the writable directory above
    it, as the run's make does once gone is removed; the disk read now refuses it at gone."""
    gone = tmp_path / "gone"
    _helper_unwritable_directory(gone)
    view = _foreseen(gone)

    foreseen = state_dir.creation_errno(gone / "new", view)
    on_disk = state_dir.creation_errno(gone / "new", disk.DISK)
    removal.clear_path(gone)
    (gone / "new").mkdir(parents=True)

    assert (foreseen, on_disk) == (None, errno.EACCES)


def test_a_clear_of_an_entry_the_run_removed_before_meets_nothing(tmp_path: pathlib.Path) -> None:
    """The run removes the directory gone, then clears an entry that stood in it, which finds
    nothing there and does nothing: the foreseen clear reads that entry as absent and foresees
    nothing, deleting nothing."""
    gone = tmp_path / "gone"
    gone.mkdir()
    entry = gone / "entry.txt"
    entry.write_text("x")
    view = _foreseen(gone)
    removed = list[pathlib.Path]()

    foreseen = removal.clear_problem(entry, view, removed)
    removal.clear_path(gone)
    removal.clear_path(entry)

    assert (foreseen, removed) == (None, [])
    assert not os.path.lexists(gone)


# =============================================================================
# A stage's share of the record
# =============================================================================


def test_nested_recordings_of_equal_effects_each_keep_their_own(tmp_path: pathlib.Path) -> None:
    """Two recordings nest, of effects that compare equal while the inner one runs: a removal
    inside the inner one joins both, one after it ends joins the outer one alone, and one after
    both end joins neither."""
    view = workspace.Foreseen.empty()
    outer = workspace.Effects.none()
    inner = workspace.Effects.none()
    first = tmp_path / "first"
    second = tmp_path / "second"

    with view.recording(outer):
        with view.recording(inner):
            view.remove([first])
        view.remove([second])
    view.remove([tmp_path / "third"])

    assert [
        [write.path for write in effects.writes if write.entry is None]
        for effects in (outer, inner)
    ] == [[first, second], [first]]


def test_a_removal_in_a_trial_joins_the_recordings_of_the_view_it_was_made_from(
    tmp_path: pathlib.Path,
) -> None:
    """A trial of a view records a removal in that view too, and in the recording open there
    when it removes, as the run keeps the removal whatever the write meets after; a write bit
    the trial sets joins neither, until the view adds the trial's bits."""
    view = workspace.Foreseen.empty()
    stage = workspace.Effects.none()
    gone = tmp_path / "gone"

    with view.recording(stage):
        trial = view.trial()
        trial.remove([gone])
        trial.add_bits([tmp_path])

    assert ([write.path for write in stage.writes if write.entry is None], stage.writable) == (
        [gone],
        set(),
    )
    assert (view.removed(gone), view.bits()) == (True, frozenset())


# =============================================================================
# The run's restores, beside its removals
# =============================================================================


_FILE = restore_record.Restored(types.FileHash(hash="0123456789abcdef", isexec=False), None)
_LISTING = listing.DirListing(
    files=[
        types.DirManifestEntry(relpath="sub/a.txt", hash="aaaaaaaaaaaaaaaa", size=1, isexec=True)
    ],
    empty_dirs=["empty"],
)
_DIRECTORY = restore_record.Restored(
    types.DirHash(hash="fedcba9876543210", size=1, nfiles=1), _LISTING
)


def test_a_restore_the_run_removes_after_reads_as_removed(tmp_path: pathlib.Path) -> None:
    """A removal after a restore deletes what the restore wrote: the path is removed and no
    restore answers for it, nor for a path inside a directory removed above it."""
    view = workspace.Foreseen.empty()
    restored = tmp_path / "data" / "u.txt"
    view.restore(restored, _FILE)
    view.restore(tmp_path / "kept" / "tree", _DIRECTORY)

    view.remove([restored, tmp_path / "kept"])

    assert view.restored(restored) is None
    assert view.restored(tmp_path / "kept" / "tree" / "sub" / "a.txt") is None
    assert (view.removed(restored), view.removed(tmp_path / "kept" / "tree")) == (True, True)


def test_a_removed_restore_reads_as_removed_while_another_restore_stays(
    tmp_path: pathlib.Path,
) -> None:
    """data/u.txt, restored into data, which its restore makes, then removed, reads as removed
    while a restore elsewhere stays recorded, as it does once none is left: the run's restore
    made data, and its removal of data/u.txt leaves data."""
    view = workspace.Foreseen.empty()
    restored = tmp_path / "data" / "u.txt"
    view.restore(restored, _FILE)
    view.restore(tmp_path / "other" / "v.txt", _FILE)

    view.remove([restored])

    assert (view.removed(restored), view.restored(restored)) == (True, None)


def test_a_restore_over_a_path_the_run_removed_before_reads_as_restored(
    tmp_path: pathlib.Path,
) -> None:
    """A restore after a removal writes the path again: the restore answers for it with its
    record, and the removal no longer does, at the path or below it."""
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "old.txt").write_text("old")
    view = _foreseen(tmp_path / "out")

    view.restore(tmp_path / "out", _DIRECTORY)

    assert view.restored(tmp_path / "out") == restore_record.RestoredAt(_DIRECTORY, "")
    assert view.restored(tmp_path / "out" / "sub" / "a.txt") == restore_record.RestoredAt(
        _DIRECTORY, "sub/a.txt"
    )
    assert view.removed(tmp_path / "out") is False
    assert view.lexists(tmp_path / "out" / "old.txt") is False
    assert (
        state_dir.is_dir_lenient(view, tmp_path / "out" / "sub"),
        state_dir.is_file_lenient(view, tmp_path / "out" / "sub" / "a.txt"),
        state_dir.is_dir_lenient(view, tmp_path / "out" / "empty"),
        state_dir.exists(view, tmp_path / "out" / "old.txt"),
    ) == (True, True, True, False)


def test_a_member_of_a_restored_directory_reads_from_its_listing(tmp_path: pathlib.Path) -> None:
    """Inside a restored directory a file reads as its listing's entry, and a path the listing
    does not hold as no file; a path beside the directory reads from the disk (None)."""
    view = workspace.Foreseen.empty()
    view.restore(tmp_path / "tree", _DIRECTORY)

    member = view.restored(tmp_path / "tree" / "sub" / "a.txt")
    directory = view.restored(tmp_path / "tree" / "sub")
    unlisted = view.restored(tmp_path / "tree" / "b.txt")

    assert member is not None and member.file() == types.FileHash(
        hash="aaaaaaaaaaaaaaaa", isexec=True
    )
    assert directory is not None and (directory.file(), directory.holds()) == (None, True)
    assert unlisted is not None and (unlisted.file(), unlisted.holds()) == (None, False)
    assert view.restored(tmp_path / "tree-b") is None


def test_a_restore_reads_through_a_link_on_the_way_and_a_removal_through_one_deletes_it(
    tmp_path: pathlib.Path,
) -> None:
    """A restore at ``real/u.txt`` answers a read of ``link/u.txt``, ``link`` naming ``real``;
    a removal of ``link/u.txt``, which deletes the entry ``real/u.txt``, deletes the restore."""
    (tmp_path / "real").mkdir()
    (tmp_path / "link").symlink_to("real")
    view = workspace.Foreseen.empty()
    view.restore(tmp_path / "real" / "u.txt", _FILE)

    assert view.restored(tmp_path / "link" / "u.txt") == restore_record.RestoredAt(_FILE, "")

    view.remove([tmp_path / "link" / "u.txt"])

    assert view.restored(tmp_path / "real" / "u.txt") is None


def test_a_trial_records_its_restores_in_the_view_and_the_stage_it_was_made_from(
    tmp_path: pathlib.Path,
) -> None:
    """A restore a trial records is the view's too, and joins the recording open there; a
    stage's recording, applied to a view of a later walk, leaves the same restores, a removal
    after a restore deleting it there too."""
    view = workspace.Foreseen.empty()
    stage = workspace.Effects.none()
    kept = tmp_path / "kept.txt"
    gone = tmp_path / "gone.txt"

    with view.recording(stage):
        trial = view.trial()
        trial.restore(kept, _FILE)
        trial.restore(gone, _FILE)
        trial.remove([gone])
    later = workspace.Foreseen.empty()
    later.apply(stage)

    assert [write.path for write in stage.writes if write.entry is None] == [gone]
    assert (view.restored(kept), view.restored(gone)) == (
        restore_record.RestoredAt(_FILE, ""),
        None,
    )
    assert (later.restored(kept), later.restored(gone)) == (
        restore_record.RestoredAt(_FILE, ""),
        None,
    )


def test_the_disk_answers_no_restore() -> None:
    """The run reads its own restores on the disk: its view records none."""
    assert disk.DISK.restored(pathlib.Path("/any/path")) is None


def test_a_restore_recreates_the_directories_above_its_path(tmp_path: pathlib.Path) -> None:
    view = _foreseen(tmp_path / "gone")
    target = tmp_path / "gone" / "sub" / "a.txt"

    view.restore(target, _FILE)

    assert (
        state_dir.is_dir_lenient(view, tmp_path / "gone"),
        state_dir.is_dir_lenient(view, target.parent),
        state_dir.is_file_lenient(view, target),
        state_dir.exists(view, target.parent / "absent.txt"),
    ) == (True, True, True, False)


def test_a_removed_link_cannot_reach_a_restore_through_its_old_target(
    tmp_path: pathlib.Path,
) -> None:
    (tmp_path / "real").mkdir()
    link = tmp_path / "link"
    link.symlink_to("real")
    view = workspace.Foreseen.empty()
    view.restore(tmp_path / "real" / "a.txt", _FILE)
    view.remove([link])

    assert view.restored(link / "a.txt") is None
    assert state_dir.exists(view, link / "a.txt") is False


def _helper_remove_inside(directory: pathlib.Path, view: workspace.Foreseen) -> None:
    view.remove([directory / "kept.txt"])


def _helper_restore_inside(directory: pathlib.Path, view: workspace.Foreseen) -> None:
    view.restore(directory / "new.txt", _FILE)


def _helper_restore_whole(directory: pathlib.Path, view: workspace.Foreseen) -> None:
    view.restore(directory, _DIRECTORY)


def _helper_restore_link_inside(directory: pathlib.Path, view: workspace.Foreseen) -> None:
    view.restore(
        directory / "link.txt",
        _FILE._replace(
            checkouts={
                "": restore_record.Checkout(config.CheckoutMode.SYMLINK, directory / "object")
            }
        ),
    )


@pytest.mark.parametrize(
    ("record", "listed"),
    [
        pytest.param(_helper_remove_inside, [], id="a-removal-inside"),
        pytest.param(
            _helper_restore_inside,
            [("kept.txt", stat.S_IFREG), ("new.txt", stat.S_IFREG)],
            id="a-restore-inside",
        ),
        pytest.param(
            _helper_restore_link_inside,
            [("kept.txt", stat.S_IFREG), ("link.txt", stat.S_IFLNK)],
            id="a-link-restored-inside",
        ),
        pytest.param(
            _helper_restore_whole,
            [("empty", stat.S_IFDIR), ("sub", stat.S_IFDIR)],
            id="a-restored-directory",
        ),
    ],
)
def test_a_listing_through_a_view_with_records_goes_through_its_records(
    tmp_path: pathlib.Path,
    record: Callable[[pathlib.Path, workspace.Foreseen], None],
    listed: list[tuple[str, int]],
) -> None:
    """A directory that holds ``kept.txt`` lists through a prediction's view as the run's writes
    leave it (``View.entries``), in sorted name order, each entry with its type as ``lstat`` reads
    it: without the entry a removal deletes, with the file a restore writes inside it (a symlink
    where it checks the file out as one), or as the members of a restore that writes the
    directory whole in place of the disk's. ``View.listdir`` gives the same names. The disk
    itself lists what stands there."""
    directory = tmp_path / "dir"
    directory.mkdir()
    (directory / "kept.txt").write_text("kept")
    view = workspace.Foreseen.empty()
    record(directory, view)

    assert (view.entries(directory), view.listdir(directory)) == (
        listed,
        [name for name, _ in listed],
    )
    assert [
        (name, stat.S_IFMT(view.lstat(directory / name).st_mode)) for name, _ in listed
    ] == listed
    assert disk.DISK.entries(directory) == [("kept.txt", stat.S_IFREG)]


def test_a_links_text_through_a_view_is_the_one_the_runs_writes_leave(
    tmp_path: pathlib.Path,
) -> None:
    """Each entry starts as a disk symlink. Through a prediction's view (``View.readlink``) a
    restore that checks a file out as a symlink names its own target, a restore of a plain file
    is no symlink, a removed entry is gone, and an entry the writes leave alone names the disk's
    target, as the run reads them once it wrote. The disk itself still names the old targets."""
    directory = tmp_path / "dir"
    directory.mkdir()
    for name in ("linked", "copied", "gone", "kept"):
        (directory / name).symlink_to(f"old-{name}")
    view = workspace.Foreseen.empty()
    target = directory / "object"
    view.restore(
        directory / "linked",
        _FILE._replace(
            checkouts={"": restore_record.Checkout(config.CheckoutMode.SYMLINK, target)}
        ),
    )
    view.restore(directory / "copied", _FILE)
    view.remove([directory / "gone"])

    def answer(path: pathlib.Path) -> str | int | None:
        try:
            return view.readlink(path)
        except OSError as error:
            return error.errno

    assert [answer(directory / name) for name in ("linked", "copied", "gone", "kept")] == [
        os.fspath(target),
        errno.EINVAL,
        errno.ENOENT,
        "old-kept",
    ]
    assert disk.DISK.readlink(directory / "linked") == "old-linked"


def _helper_link_text(view: state_dir.View, path: pathlib.Path) -> str | int | None:
    """``readlink`` of ``path`` through ``view``, or the errno it raises."""
    try:
        return view.readlink(path)
    except OSError as error:
        return error.errno


@pytest.mark.parametrize(
    "restored",
    [
        pytest.param(_FILE, id="a-file"),
        pytest.param(_DIRECTORY, id="a-whole-tree"),
    ],
)
def test_a_restored_links_text_through_a_users_link_to_its_directory_is_the_restores(
    tmp_path: pathlib.Path, restored: restore_record.Restored
) -> None:
    """The user's symlink w names the directory ext, which holds the user's files c and d. A
    restore of w/c that checks it out as a symlink to its cache object (a file's, or a
    directory's whole tree) writes that link in ext, in place of c: through the view, w/c and
    ext/c each name that object (``View.readlink``), and d, untouched, is no symlink, as the
    disk reads them once the restore ran."""
    ext = tmp_path / "ext"
    ext.mkdir()
    for name in ("c", "d"):
        (ext / name).write_text("user")
    (tmp_path / "w").symlink_to("ext")
    target = tmp_path / "cache" / "object"
    view = workspace.Foreseen.empty()
    view.restore(
        tmp_path / "w" / "c",
        restored._replace(
            checkouts={"": restore_record.Checkout(config.CheckoutMode.SYMLINK, target)}
        ),
    )
    paths = [tmp_path / "w" / "c", ext / "c", tmp_path / "w" / "d"]

    foreseen = [_helper_link_text(view, path) for path in paths]
    (ext / "c").unlink()
    (ext / "c").symlink_to(target)

    assert (
        foreseen
        == [_helper_link_text(disk.DISK, path) for path in paths]
        == [os.fspath(target), os.fspath(target), errno.EINVAL]
    )


@pytest.mark.skipif(os.geteuid() == 0, reason="root lists a directory whatever its mode")
def test_a_walk_through_the_view_meets_what_the_runs_writes_leave(tmp_path: pathlib.Path) -> None:
    """top holds a.txt, keep/b, gone/x, locked (which this user cannot list) and link, a symlink
    to a directory. The run removes top/gone and restores top/new, listing c/d.txt. A walk
    through the prediction's view (``View.walk``) gives each entry, by relpath and type, top
    down in sorted name order, entering no symlink, and hands the listing error of locked to
    ``on_error``, as the disk's walk once the run wrote does."""
    top = tmp_path / "top"
    (top / "keep").mkdir(parents=True)
    (top / "keep" / "b").write_text("b")
    (top / "gone").mkdir()
    (top / "gone" / "x").write_text("x")
    (top / "a.txt").write_text("a")
    (tmp_path / "elsewhere").mkdir()
    (top / "link").symlink_to("../elsewhere", target_is_directory=True)
    (top / "locked").mkdir(mode=0)
    restored = _helper_q_listing("c/d.txt")
    view = workspace.Foreseen.empty()
    view.remove([top / "gone"])
    view.restore(top / "new", restored)
    met = list[str]()
    foreseen = list(view.walk(top, lambda error: met.append(str(error.filename))))
    removal.clear_path(top / "gone")
    _helper_restore_on_disk(top / "new", restored)
    ran_met = list[str]()
    ran = list(disk.DISK.walk(top, lambda error: ran_met.append(str(error.filename))))

    assert (
        foreseen
        == ran
        == [
            ("a.txt", stat.S_IFREG),
            ("keep", stat.S_IFDIR),
            ("link", stat.S_IFLNK),
            ("locked", stat.S_IFDIR),
            ("new", stat.S_IFDIR),
            ("keep/b", stat.S_IFREG),
            ("new/c", stat.S_IFDIR),
            ("new/c/d.txt", stat.S_IFREG),
        ]
    )
    assert met == ran_met == [str(top / "locked")]


def test_the_disks_listing_is_one_scandir_of_the_directory_as_given(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The disk records no write, so its listing of a directory reached through a link is the
    kernel's own of the path as given: one ``os.scandir``, no entry's status read to resolve the
    path first."""
    (tmp_path / "real").mkdir()
    (tmp_path / "real" / "a.txt").write_text("a")
    (tmp_path / "link").symlink_to("real")
    directory = tmp_path / "link"
    looked = list[str]()
    scanned = list[str]()
    real_lstat, real_scandir = os.lstat, os.scandir

    def lstat(path: str | os.PathLike[str]) -> os.stat_result:
        looked.append(os.fspath(path))
        return real_lstat(path)

    def scandir(path: str | os.PathLike[str]) -> object:
        scanned.append(os.fspath(path))
        return real_scandir(path)

    monkeypatch.setattr(os, "lstat", lstat)
    monkeypatch.setattr(os, "scandir", scandir)

    names = disk.DISK.listdir(directory)

    assert (names, looked, scanned) == (["a.txt"], [], [str(directory)])


@pytest.mark.parametrize(
    "spelled",
    [
        pytest.param("link/", id="a-trailing-slash"),
        pytest.param("link//a.txt", id="a-doubled-slash"),
        pytest.param("./link/./a.txt", id="dot-parts"),
        pytest.param("link/../real", id="dot-dot-after-a-link"),
        pytest.param("dangling/x", id="a-dangling-link"),
        pytest.param("loop1/x", id="a-loop"),
        pytest.param("missing/../real", id="dot-dot-after-a-missing-entry"),
        pytest.param("", id="empty"),
    ],
)
def test_the_disks_resolution_of_a_spelled_path_is_that_of_a_path_object_made_of_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, spelled: str
) -> None:
    """``DISK.realpath`` of a spelled path, relative to the working directory, gives the text of
    ``DISK.resolve`` of the path object made of it, whose spelling drops empty and ``.`` parts:
    ``os.path.realpath`` passes over those parts itself."""
    (tmp_path / "real").mkdir()
    (tmp_path / "real" / "a.txt").write_text("a")
    (tmp_path / "link").symlink_to("real")
    (tmp_path / "dangling").symlink_to("nothere")
    (tmp_path / "loop1").symlink_to("loop2")
    (tmp_path / "loop2").symlink_to("loop1")
    monkeypatch.chdir(tmp_path)

    assert disk.DISK.realpath(spelled) == str(disk.DISK.resolve(pathlib.Path(spelled)))


def _helper_q_layout(root: pathlib.Path, linked: bool) -> pathlib.Path:
    """root/ext/T@x/f, a project file, and root/data/q: a user's symlink to ../ext
    (``linked``), else a directory holding a T@x/f of its own. Returns root/data/q."""
    (root / "ext" / "T@x").mkdir(parents=True)
    (root / "ext" / "T@x" / "f").write_text("ext")
    q = root / "data" / "q"
    if linked:
        q.parent.mkdir()
        q.symlink_to("../ext")
    else:
        (q / "T@x").mkdir(parents=True)
        (q / "T@x" / "f").write_text("q")
    return q


def _helper_q_listing(*relpaths: str) -> restore_record.Restored:
    """The restore of a directory listing the files ``relpaths``."""
    files = [
        types.DirManifestEntry(relpath=relpath, hash="aaaaaaaaaaaaaaaa", size=1, isexec=False)
        for relpath in relpaths
    ]
    return restore_record.Restored(
        types.DirHash(hash="0011223344556677", size=len(files), nfiles=len(files)),
        listing.DirListing(files=files, empty_dirs=[]),
    )


def _helper_restore_on_disk(path: pathlib.Path, entry: restore_record.Restored) -> None:
    """What the run's restore of the directory ``entry`` leaves at ``path``: whatever stood there
    replaced, a symlink by the directory, its target untouched."""
    removal.clear_path(path)
    assert entry.members is not None
    for member in entry.members["files"]:
        (path / member["relpath"]).parent.mkdir(parents=True, exist_ok=True)
        (path / member["relpath"]).write_text("restored")


def _helper_q_reads(view: state_dir.View, root: pathlib.Path) -> tuple[bool, ...]:
    """Whether ext/T@x/f, data/q/T@x/f and data/q/keys/y stand, read through ``view``."""
    return tuple(
        view.lexists(root / relpath) for relpath in ("ext/T@x/f", "data/q/T@x/f", "data/q/keys/y")
    )


@pytest.mark.parametrize("linked", [True, False], ids=["over-a-link", "directory-control"])
def test_a_removal_below_a_directory_restored_over_a_link_deletes_what_the_restore_wrote(
    tmp_path: pathlib.Path, linked: bool
) -> None:
    """data/q, a user's symlink to ../ext (a directory in the control), is restored as a
    directory holding T@x/f, then the run removes data/q/T@x: the restored T@x goes, and
    ext/T@x/f, which no path through data/q reaches any more, stands. The view keys the removal
    where its entry stands once the restore ran, as it resolves every read."""
    q = _helper_q_layout(tmp_path, linked)
    restored = _helper_q_listing("T@x/f", "keys/y")
    view = workspace.Foreseen.empty()
    view.restore(q, restored)
    view.remove([q / "T@x"])
    foreseen = _helper_q_reads(view, tmp_path)

    _helper_restore_on_disk(q, restored)
    removal.clear_path(q / "T@x")

    assert foreseen == _helper_q_reads(disk.DISK, tmp_path) == (True, False, True)


@pytest.mark.parametrize(
    ("linked", "expected"),
    [
        pytest.param(True, (False, False, True), id="through-a-link"),
        pytest.param(False, (True, False, True), id="directory-control"),
    ],
)
def test_a_restore_over_a_link_keeps_a_removal_made_through_that_link(
    tmp_path: pathlib.Path, linked: bool, expected: tuple[bool, ...]
) -> None:
    """The run removes data/q/T@x, then restores data/q as a directory holding keys/y. Through
    the user's link the removal deleted ext/T@x, which the restore, replacing the link and
    nothing it names, leaves deleted; in the control it deleted data/q's own T@x, and ext/T@x/f
    stands."""
    q = _helper_q_layout(tmp_path, linked)
    restored = _helper_q_listing("keys/y")
    view = workspace.Foreseen.empty()
    view.remove([q / "T@x"])
    view.restore(q, restored)
    foreseen = _helper_q_reads(view, tmp_path)

    removal.clear_path(q / "T@x")
    _helper_restore_on_disk(q, restored)

    assert foreseen == _helper_q_reads(disk.DISK, tmp_path) == expected


_D_LISTED = ("x/y.py", "z.py")


def _helper_record_d(view: workspace.Foreseen, d: pathlib.Path) -> None:
    """The run restores d as a directory listing x/y.py and z.py."""
    view.restore(d, _helper_q_listing(*_D_LISTED))


def _helper_record_d_less_x(view: workspace.Foreseen, d: pathlib.Path) -> None:
    """The run restores d, then removes d/x."""
    _helper_record_d(view, d)
    view.remove([d / "x"])


def _helper_record_d_less_x_with_y(view: workspace.Foreseen, d: pathlib.Path) -> None:
    """The run restores d, removes d/x, then restores d/x/y.py again."""
    _helper_record_d_less_x(view, d)
    view.restore(d / "x" / "y.py", _FILE)


def _helper_write_d(d: pathlib.Path) -> None:
    """What the run's restore of d leaves on the disk."""
    _helper_restore_on_disk(d, _helper_q_listing(*_D_LISTED))


def _helper_write_d_less_x(d: pathlib.Path) -> None:
    """What the run's restore of d, then its removal of d/x, leave on the disk."""
    _helper_write_d(d)
    removal.clear_path(d / "x")


def _helper_write_d_less_x_with_y(d: pathlib.Path) -> None:
    """What the run's restore of d, its removal of d/x and its restore of d/x/y.py leave."""
    _helper_write_d_less_x(d)
    (d / "x").mkdir()
    (d / "x" / "y.py").write_text("restored")


def _helper_names(
    listdir: Callable[[pathlib.Path], list[str]], directory: pathlib.Path
) -> list[str] | None:
    """The names ``listdir`` lists in ``directory``, sorted; None where it raises."""
    try:
        return sorted(listdir(directory))
    except OSError:
        return None


def _helper_d_reads(view: state_dir.View, d: pathlib.Path) -> tuple[object, ...]:
    """The listings of d and d/x, and whether d/x is a directory and d/x/y.py a file, read
    through ``view``."""
    return (
        _helper_names(view.listdir, d),
        _helper_names(view.listdir, d / "x"),
        state_dir.is_dir_lenient(view, d / "x"),
        state_dir.is_file_lenient(view, d / "x" / "y.py"),
    )


def _helper_child_listdir(
    backend: restored_records.RecordsBackend, directory: pathlib.Path
) -> list[str]:
    return backend.listdir(str(directory))


def _helper_d_child_reads(view: workspace.Foreseen, d: pathlib.Path) -> tuple[object, ...]:
    """``_helper_d_reads`` through the records a child of the prediction is given
    (``view_finder.overlay_records``), each entry's type as its lookup reads it."""
    foresee = lock.ForeseenStores(cache.Published(d.parent / "cache"), view)
    with contextlib.ExitStack() as scratch:
        records = view_finder.overlay_records(foresee, scratch).records
    backend = restored_records.RecordsBackend(records, path_walk)
    listdir = functools.partial(_helper_child_listdir, backend)
    return (
        _helper_names(listdir, d),
        _helper_names(listdir, d / "x"),
        stat.S_ISDIR(backend.entry(str(d / "x"))[0] or 0),
        stat.S_ISREG(backend.entry(str(d / "x" / "y.py"))[0] or 0),
    )


@pytest.mark.parametrize(
    ("record", "write", "reads"),
    [
        pytest.param(
            _helper_record_d,
            _helper_write_d,
            (["x", "z.py"], ["y.py"], True, True),
            id="restore-control",
        ),
        pytest.param(
            _helper_record_d_less_x,
            _helper_write_d_less_x,
            (["z.py"], None, False, False),
            id="a-removal-below-it",
        ),
        pytest.param(
            _helper_record_d_less_x_with_y,
            _helper_write_d_less_x_with_y,
            (["x", "z.py"], ["y.py"], True, True),
            id="restored-again-below-the-removal",
        ),
    ],
)
def test_a_restored_directory_reads_alike_in_the_view_the_child_and_the_run(
    tmp_path: pathlib.Path,
    record: Callable[[workspace.Foreseen, pathlib.Path], None],
    write: Callable[[pathlib.Path], None],
    reads: tuple[object, ...],
) -> None:
    """The run restores d as a directory listing x/y.py and z.py; then it may remove d/x, and
    then restore d/x/y.py again. The listings of d and d/x, and whether d/x is a directory and
    d/x/y.py a file, read through the prediction's view, through the records a child of it is
    given, and on the disk once the run wrote it, agree: the restore's listing less what a later
    removal deletes, with a directory a later restore below that removal makes again."""
    d = tmp_path / "d"
    view = workspace.Foreseen.empty()
    record(view, d)

    foreseen = _helper_d_reads(view, d)
    child = _helper_d_child_reads(view, d)
    write(d)
    ran = _helper_d_reads(disk.DISK, d)

    assert (foreseen, child, ran) == (reads, reads, reads)


def _helper_record_q_below_d(view: workspace.Foreseen, d: pathlib.Path) -> None:
    """The run restores d, listing x/y.py, then d/q/v.py, which makes d/q on its way."""
    view.restore(d, _helper_q_listing("x/y.py"))
    view.restore(d / "q" / "v.py", _FILE)


def _helper_write_q_below_d(d: pathlib.Path) -> None:
    _helper_restore_on_disk(d, _helper_q_listing("x/y.py"))
    (d / "q").mkdir()
    (d / "q" / "v.py").write_text("restored")


def _helper_record_q_then_its_file_removed(view: workspace.Foreseen, d: pathlib.Path) -> None:
    """The run restores d/q/v.py, which makes d/q on its way, then removes d/q/v.py."""
    view.restore(d / "q" / "v.py", _FILE)
    view.remove([d / "q" / "v.py"])


def _helper_write_q_then_its_file_removed(d: pathlib.Path) -> None:
    (d / "q").mkdir()


def _helper_record_q_again_then_its_file_removed(view: workspace.Foreseen, d: pathlib.Path) -> None:
    """The run removes d/q, restores d/q/v.py, which makes d/q again, then removes d/q/v.py."""
    view.remove([d / "q"])
    _helper_record_q_then_its_file_removed(view, d)


def _helper_write_q_again_then_its_file_removed(d: pathlib.Path) -> None:
    removal.clear_path(d / "q")
    (d / "q").mkdir()


def _helper_record_q_a_file(view: workspace.Foreseen, d: pathlib.Path) -> None:
    """The run restores the file d/q."""
    view.restore(d / "q", _FILE)


def _helper_write_q_a_file(d: pathlib.Path) -> None:
    removal.clear_path(d / "q")
    (d / "q").write_text("restored")


def _helper_record_v_restored(view: workspace.Foreseen, d: pathlib.Path) -> None:
    """The run restores d/q/v.py, which makes d/q on its way."""
    view.restore(d / "q" / "v.py", _FILE)


def _helper_write_v_restored(d: pathlib.Path) -> None:
    (d / "q").mkdir()
    (d / "q" / "v.py").write_text("restored")


def _helper_listed_or_refused(view: state_dir.View, directory: pathlib.Path) -> object:
    """The names ``view`` lists in ``directory``, sorted, or the class of the error it meets."""
    try:
        return sorted(view.listdir(directory))
    except OSError as error:
        return type(error).__name__


def _helper_d_alone(d: pathlib.Path) -> None:
    """d, an empty directory."""
    del d


def _helper_d_with_q(d: pathlib.Path) -> None:
    """d/q, a directory holding old, which the run removes."""
    (d / "q").mkdir()
    (d / "q" / "old").write_text("old")


@pytest.mark.parametrize(
    ("before", "record", "write", "read", "reads"),
    [
        pytest.param(
            _helper_d_alone,
            _helper_record_v_restored,
            _helper_write_v_restored,
            "q",
            (["v.py"], True),
            id="made-on-the-way-control",
        ),
        pytest.param(
            _helper_d_alone,
            _helper_record_q_below_d,
            _helper_write_q_below_d,
            "q",
            (["v.py"], True),
            id="made-below-a-listing-that-lacks-it",
        ),
        pytest.param(
            _helper_d_alone,
            _helper_record_q_then_its_file_removed,
            _helper_write_q_then_its_file_removed,
            "q",
            (list[str](), True),
            id="kept-once-the-restored-file-goes",
        ),
        pytest.param(
            _helper_d_with_q,
            _helper_record_q_again_then_its_file_removed,
            _helper_write_q_again_then_its_file_removed,
            "q",
            (list[str](), True),
            id="kept-below-a-removal-once-the-restored-file-goes",
        ),
        pytest.param(
            _helper_d_alone,
            _helper_record_q_a_file,
            _helper_write_q_a_file,
            "q/sub",
            ("NotADirectoryError", False),
            id="below-a-restored-file",
        ),
    ],
)
def test_a_directory_a_restore_makes_on_its_way_reads_as_the_run_leaves_it(  # noqa: PLR0913 - the layout, the writes and the read beside its outcome
    tmp_path: pathlib.Path,
    before: Callable[[pathlib.Path], None],
    record: Callable[[workspace.Foreseen, pathlib.Path], None],
    write: Callable[[pathlib.Path], None],
    read: str,
    reads: tuple[object, bool],
) -> None:
    """The run's restore of a path makes each missing directory on its way, d/q here: where the
    listing of a restore above lacks it, and where a removal deleted it before. A later removal
    of the restored file leaves d/q, empty. Where the restore writes the file d/q instead, a
    lookup of a path below it meets that file (``ENOTDIR``). The prediction's listing of the
    path read and whether it is a directory equal the disk's once the run wrote."""
    d = tmp_path / "d"
    d.mkdir()
    before(d)
    view = workspace.Foreseen.empty()
    record(view, d)

    foreseen = (_helper_listed_or_refused(view, d / read), state_dir.is_dir_lenient(view, d / read))
    write(d)
    ran = (
        _helper_listed_or_refused(disk.DISK, d / read),
        state_dir.is_dir_lenient(disk.DISK, d / read),
    )

    assert (foreseen, ran) == (reads, reads)


def test_a_linked_restored_directory_reads_as_a_symlink_to_a_directory(
    tmp_path: pathlib.Path,
) -> None:
    """A whole-tree symlink restore reads as a symlink on lstat and as the tree it names on stat,
    carries its link in its directory's writes (``writes_inside``), and stays isolated across
    Foreseen.copy, whose later removal of it is that copy's write alone."""
    linked = restore_record.Restored(
        _DIRECTORY.record,
        _DIRECTORY.members,
        checkouts={
            "": restore_record.Checkout(config.CheckoutMode.SYMLINK, tmp_path / "cache" / "tree")
        },
    )
    start = workspace.Foreseen.empty()
    tree = tmp_path / "data" / "tree"
    start.restore(tree, linked)
    walk = start.copy()
    walk.remove([tree])

    assert (
        state_dir.is_symlink(start, tree),
        state_dir.is_dir_lenient(start, tree),
        state_dir.is_file_lenient(start, tree / "sub" / "a.txt"),
        start.writes_inside(tmp_path / "data"),
    ) == (True, True, True, (("tree", linked),))
    assert (walk.restored(tree), walk.writes_inside(tmp_path / "data")) == (
        None,
        (("tree", None),),
    )


def _helper_w_removed(view: workspace.Foreseen, w: pathlib.Path) -> None:
    """The run removes data/w first."""
    view.remove([w])


def _helper_w_kept(view: workspace.Foreseen, w: pathlib.Path) -> None:
    """The run removes nothing first."""
    del view, w


@pytest.mark.parametrize(
    "first",
    [
        pytest.param(_helper_w_removed, id="below-a-removal"),
        pytest.param(_helper_w_kept, id="control"),
    ],
)
def test_a_member_through_a_whole_tree_link_stands_where_the_link_is_restored(
    tmp_path: pathlib.Path, first: Callable[[workspace.Foreseen, pathlib.Path], None]
) -> None:
    """data/w holds old; the run may remove data/w, then restores data/w/t as a link to the
    cache's whole tree, which holds sub/a.txt, making data/w again on its way. A member reached
    through the link stands, as the run's lookup through the link finds it, though a removal
    deleted data/w before by that name."""
    tree = tmp_path / "cache" / "tree"
    (tree / "sub").mkdir(parents=True)
    (tree / "sub" / "a.txt").write_text("a")
    w = tmp_path / "data" / "w"
    w.mkdir(parents=True)
    (w / "old").write_text("old")
    view = workspace.Foreseen.empty()
    first(view, w)
    view.restore(
        w / "t",
        restore_record.Restored(
            _DIRECTORY.record,
            _DIRECTORY.members,
            checkouts={"": restore_record.Checkout(config.CheckoutMode.SYMLINK, tree)},
        ),
    )
    member = w / "t" / "sub" / "a.txt"

    foreseen = (view.lexists(member), stat.S_IFMT(view.lstat(member).st_mode))
    (w / "t").symlink_to(tree, target_is_directory=True)

    assert foreseen == (os.path.lexists(member), stat.S_IFMT(os.lstat(member).st_mode))


def test_replaying_a_directory_restore_keeps_a_later_member_removal(
    tmp_path: pathlib.Path,
) -> None:
    view = workspace.Foreseen.empty()
    effects = workspace.Effects.none()
    tree = tmp_path / "tree"
    member = tree / "sub" / "a.txt"
    with view.recording(effects):
        view.restore(tree, _DIRECTORY)
        view.remove([member])
    replayed = workspace.Foreseen.empty()
    replayed.apply(effects)

    assert (view.restored(member), view.lexists(member)) == (None, False)
    assert (replayed.restored(member), replayed.lexists(member)) == (None, False)
    assert replayed.restored(tree) == restore_record.RestoredAt(_DIRECTORY, "")
    assert state_dir.is_dir_lenient(replayed, tree / "empty") is True


def _helper_check_planned_restore_order(
    views: list[workspace.Foreseen],
    path: pathlib.Path,
    data: track.PvtData,
    cache_root: pathlib.Path,
    checkout_modes: list[cache.CheckoutMode],
    *,
    foreseen: cache.ForeseenRestores,
    published: cache.Published,
    project_root: pathlib.Path,
    tolerate_failed: bool,
) -> tracked_restore.Check:
    del data, cache_root, checkout_modes, published, project_root, tolerate_failed
    views.append(foreseen.workspace)
    if path.name == "a":
        foreseen.workspace.restore(path, _DIRECTORY)
    else:
        foreseen.workspace.remove([path.parent / "a" / "sub" / "a.txt"])
        foreseen.workspace.restore(path, _FILE)
    return tracked_restore.Check(
        tracked_restore.Outcome.RESTORED, _DIRECTORY if path.name == "a" else _FILE
    )


@pytest.mark.usefixtures("set_project_root")
@pytest.mark.parametrize("later", ["b", "0"], ids=["later-removal", "earlier-removal-control"])
def test_successful_tracked_plans_keep_cross_path_write_order(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, later: str
) -> None:
    views = list[workspace.Foreseen]()
    monkeypatch.setattr(
        tracked_restore,
        "check_tracked",
        functools.partial(_helper_check_planned_restore_order, views),
    )
    paths = {
        str(tmp_path / "a"): track.PvtData(path="a", hash="fedcba9876543210", size=1, nfiles=1),
        str(tmp_path / later): track.PvtData(
            path=later, hash="0123456789abcdef", size=1, isexec=False
        ),
    }
    planned = executor_core._planned_restores(
        paths,
        list(paths),
        project_root=tmp_path,
        state_dir=tmp_path / ".pivot",
        tolerate_failed_restore=True,
        links_refused={},
        published=cache.Published(tmp_path / "cache"),
    )
    replayed = workspace.Foreseen.empty()
    replayed.apply(planned.effects)
    member = tmp_path / "a" / "sub" / "a.txt"

    assert list(planned.restorable) == sorted(paths)
    assert views[-1].lexists(member) is (later == "0")
    assert replayed.lexists(member) is (later == "0")
    assert replayed.restored(tmp_path / later) == restore_record.RestoredAt(_FILE, "")


@pytest.mark.parametrize("form", ["tree", "file", "filewise"])
def test_a_restored_symlink_resolves_like_the_checkout_it_foresees(
    tmp_path: pathlib.Path, form: str
) -> None:
    cache_dir = tmp_path / ".pivot" / "cache" / "files"
    source = tmp_path / "source"
    if form == "file":
        source.write_bytes(b"member\n")
    else:
        source.mkdir()
        (source / "member").write_bytes(b"member\n")
    record = cache.save_to_cache(
        source,
        cache_dir,
        checkout_mode=cache.CheckoutMode.SYMLINK if form == "tree" else cache.CheckoutMode.COPY,
    )
    members = (
        listing.read(None, record, cache_dir, view=disk.DISK, published=None)
        if types.is_dir_hash(record)
        else None
    )
    path = tmp_path / "data" / "restored"
    path.parent.mkdir()
    (path.parent / "beside").write_bytes(b"workspace\n")
    view = workspace.Foreseen.empty()
    predicted = tracked_restore.foresee_restore(
        path,
        record,
        members,
        cache_dir,
        [cache.CheckoutMode.SYMLINK],
        foreseen=cache.ForeseenRestores({}, view, tmp_path / ".pivot"),
        published=cache.Published(cache_dir),
        project_root=tmp_path,
    )
    assert isinstance(predicted, restore_record.Restored)
    link = path / "member" if form == "filewise" else path
    predicted_path = view.resolve(link)
    predicted_parent = view.resolve(path / ".." / "beside") if form == "tree" else None
    predicted_link = state_dir.is_symlink(view, link)

    assert (
        cache.restore_from_cache(
            path,
            record,
            cache_dir,
            members=members,
            checkout_modes=[cache.CheckoutMode.SYMLINK],
            state_dir=tmp_path / ".pivot",
        )
        is True
    )
    assert predicted_link is True
    assert predicted_path == link.resolve()
    if form == "tree":
        assert predicted_parent == (path / ".." / "beside").resolve()
        assert view.lexists(path / ".." / "beside") is False


def test_a_restored_child_gives_its_missing_parent_directory_content(
    tmp_path: pathlib.Path,
) -> None:
    parent = tmp_path / "missing"
    view = workspace.Foreseen.empty()
    view.restore(parent / "child", restore_record.Restored(_FILE.record, None, size=1))

    with pytest.raises(IsADirectoryError) as refused:
        cache.hash_file_record(parent, view=view, published=None)
    assert (refused.value.errno, refused.value.filename) == (errno.EISDIR, str(parent))
    hashed = cache.hash_directory(parent, view=view, published=None)
    assert hashed["listing"] == {
        "files": [{"relpath": "child", "hash": "0123456789abcdef", "size": 1, "isexec": False}],
        "empty_dirs": [],
    }
    assert stage_files.hash_output(
        parent, None, published=cache.Published(tmp_path / "cache"), view=view
    ) == (
        hashed["record"],
        hashed["listing"],
    )


def test_an_inline_listing_published_before_a_tracked_file_is_its_cache_object(
    tmp_path: pathlib.Path,
) -> None:
    cache_dir = tmp_path / ".pivot" / "cache" / "files"
    published = cache.Published(cache_dir)
    published.add_row([], {"ef46db3751d8e999": listing.DirListing(files=[], empty_dirs=[])})
    path = tmp_path / "restored"
    view = workspace.Foreseen.empty()

    predicted = tracked_restore.foresee_restore(
        path,
        types.FileHash(hash="ef46db3751d8e999", isexec=False),
        None,
        cache_dir,
        [cache.CheckoutMode.COPY],
        foreseen=cache.ForeseenRestores({}, view, tmp_path / ".pivot"),
        published=published,
        project_root=tmp_path,
    )

    assert isinstance(predicted, restore_record.Restored)
    assert published.file_bytes("ef46db3751d8e999") == b""
    assert cache.hash_file_record(path, view=view, published=published) == {
        "hash": "ef46db3751d8e999",
        "isexec": False,
    }


def test_a_replayed_restore_lands_where_it_landed_when_recorded(tmp_path: pathlib.Path) -> None:
    """A restore of link/x, link naming real, lands at real/x. Replayed once link names other,
    it still stands at real/x: the record keeps where each write landed at its turn, and a
    replay does not resolve its directory again."""
    (tmp_path / "real").mkdir()
    (tmp_path / "other").mkdir()
    link = tmp_path / "link"
    link.symlink_to("real")
    view = workspace.Foreseen.empty()
    stage = workspace.Effects.none()
    with view.recording(stage):
        view.restore(link / "x", _FILE)
    link.unlink()
    link.symlink_to("other")

    replayed = workspace.Foreseen.empty()
    replayed.apply(stage)

    assert (
        replayed.restored(tmp_path / "real" / "x"),
        replayed.restored(tmp_path / "other" / "x"),
    ) == (restore_record.RestoredAt(_FILE, ""), None)


def test_a_replay_into_a_fresh_view_reads_nothing_on_disk(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Replaying a removal and a restore under a link reads neither a path's real path nor an
    entry's status: each write lands where the record says."""
    (tmp_path / "real").mkdir()
    (tmp_path / "real" / "old").write_text("old")
    (tmp_path / "link").symlink_to("real")
    view = workspace.Foreseen.empty()
    stage = workspace.Effects.none()
    with view.recording(stage):
        view.remove([tmp_path / "link" / "old"])
        view.restore(tmp_path / "link" / "x", _FILE)
    reads = list[str]()
    real_lstat = os.lstat
    real_realpath = os.path.realpath

    def _counted_lstat(path: object, *args: object, **kwargs: object) -> os.stat_result:
        reads.append("lstat")
        return real_lstat(path, *args, **kwargs)  # pyright: ignore[reportArgumentType]

    def _counted_realpath(path: object, *args: object, **kwargs: object) -> str:
        reads.append("realpath")
        return real_realpath(path, *args, **kwargs)  # pyright: ignore[reportArgumentType, reportCallIssue]

    replayed = workspace.Foreseen.empty()
    with monkeypatch.context() as patched:
        patched.setattr(os, "lstat", _counted_lstat)
        patched.setattr(os.path, "realpath", _counted_realpath)
        replayed.apply(stage)

    assert reads == []
    assert replayed.restored(tmp_path / "real" / "x") == restore_record.RestoredAt(_FILE, "")
    assert replayed.removed(tmp_path / "real" / "old") is True


def _helper_outcome(read: Callable[[pathlib.Path], object], path: pathlib.Path) -> object:
    """What ``read`` of ``path`` gives: a stat's type, mode and inode, any other answer as it is,
    or the error's type, errno and filename."""
    try:
        found = read(path)
    except OSError as error:
        return (type(error), error.errno, str(error.filename))
    if isinstance(found, os.stat_result):
        return (found.st_mode, found.st_ino)
    return found


@pytest.mark.parametrize("name", ["stat", "lstat", "lexists"])
def test_a_read_the_record_is_not_involved_in_makes_the_runs_own_call(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """With a restore recorded elsewhere, a read of a path whose resolution meets nothing the
    record holds makes the call the run makes on that path, and gives its answer or its error:
    for a missing path and for a present one reached through a link. A read of the restored
    path takes the record's answer, with no such call on it."""
    (tmp_path / "real").mkdir()
    (tmp_path / "real" / "present.txt").write_text("present")
    (tmp_path / "link").symlink_to("real")
    missing = tmp_path / "absent" / "x"
    present = tmp_path / "link" / "present.txt"
    restored = tmp_path / "elsewhere" / "r.txt"
    view = workspace.Foreseen.empty()
    view.restore(restored, _FILE)
    expected = {
        path: _helper_outcome(getattr(disk.DISK, name), path) for path in (missing, present)
    }
    calls = list[tuple[str, str]]()
    originals = {"stat": os.stat, "lstat": os.lstat, "lexists": os.path.lexists}

    def _helper_counted(call: str) -> Callable[..., object]:
        def counted(path: object, *args: object, **kwargs: object) -> object:
            calls.append((call, str(path)))
            return originals[call](path, *args, **kwargs)  # pyright: ignore[reportArgumentType]

        return counted

    found = dict[pathlib.Path, object]()
    with monkeypatch.context() as patched:
        patched.setattr(os, "stat", _helper_counted("stat"))
        patched.setattr(os, "lstat", _helper_counted("lstat"))
        patched.setattr(os.path, "lexists", _helper_counted("lexists"))
        for path in (missing, present):
            found[path] = _helper_outcome(getattr(view, name), path)
        ran = list(calls)
        touched = getattr(view, name)(restored)

    assert found == expected
    assert [(name, str(missing)), (name, str(present))] == [
        call for call in ran if call[0] == name and call[1] in (str(missing), str(present))
    ]
    assert (name, str(restored)) not in calls
    if name == "lexists":
        assert touched is True
    else:
        assert isinstance(touched, os.stat_result) and stat.S_ISREG(touched.st_mode)


def test_two_links_to_one_object_keep_it_reachable_when_one_is_removed(
    tmp_path: pathlib.Path,
) -> None:
    """Two tracked files with the same bytes are restored as symlinks to one cache object, the
    survivor first; a later removal deletes the other with its directory. The survivor still
    reads as its restore writes it, through its own link to the object."""
    obj = tmp_path / "cache" / "ob"
    obj.parent.mkdir()
    obj.write_text("m\n")
    linked = restore_record.Restored(
        _FILE.record,
        None,
        size=2,
        checkouts={"": restore_record.Checkout(config.CheckoutMode.SYMLINK, obj)},
    )
    survivor = tmp_path / "data" / "aaa" / "meta.txt"
    instance = tmp_path / "data" / "demo" / "sub@x"
    view = workspace.Foreseen.empty()
    view.restore(survivor, linked)
    view.restore(instance / "meta.txt", linked)

    view.remove([instance])

    assert view.restored(survivor) == restore_record.RestoredAt(linked, "")
    assert view.restored(instance / "meta.txt") is None
    assert cache.hash_file_record(survivor, view=view, published=None) == {
        "hash": "0123456789abcdef",
        "isexec": False,
    }


@pytest.mark.skipif(os.geteuid() == 0, reason="root opens a read-only file for writing")
@pytest.mark.parametrize(
    "mode",
    [cache.CheckoutMode.COPY, cache.CheckoutMode.HARDLINK, cache.CheckoutMode.SYMLINK],
    ids=["copy", "hardlink", "symlink"],
)
def test_a_restored_file_reads_with_the_status_its_checkout_leaves(
    tmp_path: pathlib.Path, mode: cache.CheckoutMode
) -> None:
    """The tracked file data/owner, restored with ``mode``, reads before the restore writes it
    with the permission bits and modification time that checkout leaves: a copy its own write
    bit and the object's time, which the copy keeps; a hard link and a symlink the object's.
    A lock that links to it opens to read and write where the run's open of it does."""
    cache_dir = tmp_path / ".pivot" / "cache" / "files"
    source = tmp_path / "source.txt"
    source.write_text("owner\n")
    source.chmod(0o644)
    record = cache.save_to_cache(source, cache_dir, checkout_mode=cache.CheckoutMode.COPY)
    source.unlink()
    owner = tmp_path / "data" / "owner"
    owner.parent.mkdir()
    lock = tmp_path / ".pivot" / "locks" / "x.lock"
    lock.parent.mkdir(parents=True)
    lock.symlink_to(owner)
    view = workspace.Foreseen.empty()
    restored = tracked_restore.foresee_restore(
        owner,
        record,
        None,
        cache_dir,
        [mode],
        foreseen=cache.ForeseenRestores({}, view, tmp_path / ".pivot"),
        published=cache.Published(cache_dir),
        project_root=tmp_path,
    )
    assert isinstance(restored, restore_record.Restored), restored
    projected = view.stat(owner)
    predicted = artifact_lock.open_problem(lock, view)

    assert cache.restore_from_cache(owner, record, cache_dir, checkout_modes=[mode])
    real = os.stat(owner)
    try:
        os.close(os.open(lock, os.O_RDWR))
    except OSError as error:
        opened: int | None = error.errno
    else:
        opened = None

    assert (stat.S_IMODE(projected.st_mode), projected.st_mtime) == (
        stat.S_IMODE(real.st_mode),
        real.st_mtime,
    )
    assert (None if predicted is None else predicted.errno) == opened


@pytest.mark.parametrize(
    "mode",
    [cache.CheckoutMode.COPY, cache.CheckoutMode.HARDLINK, cache.CheckoutMode.SYMLINK],
    ids=["copy", "hardlink", "symlink"],
)
@pytest.mark.parametrize("form", ["file", "member"])
def test_a_restored_file_reads_with_the_size_its_checkout_leaves(
    tmp_path: pathlib.Path, mode: cache.CheckoutMode, form: str
) -> None:
    """A tracked file data/owner, or the member m.txt of a tracked directory data/owner,
    restored with ``mode``, reads before the restore writes it with the type and size that
    checkout leaves, followed and not: a file has its object's size; a symlink to the object
    has the length of the path it holds. Its times hold their nanoseconds too, as a disk read's
    do."""
    cache_dir = tmp_path / ".pivot" / "cache" / "files"
    source = tmp_path / "source"
    if form == "file":
        source.write_text("four")
    else:
        source.mkdir()
        (source / "m.txt").write_text("member\n")
    record = cache.save_to_cache(source, cache_dir, checkout_mode=cache.CheckoutMode.COPY)
    removal.clear_path(source)
    members = (
        listing.read(None, record, cache_dir, view=disk.DISK, published=None)
        if types.is_dir_hash(record)
        else None
    )
    path = tmp_path / "data" / "owner"
    path.parent.mkdir()
    read = path if form == "file" else path / "m.txt"
    view = workspace.Foreseen.empty()
    restored = tracked_restore.foresee_restore(
        path,
        record,
        members,
        cache_dir,
        [mode],
        foreseen=cache.ForeseenRestores({}, view, tmp_path / ".pivot"),
        published=cache.Published(cache_dir),
        project_root=tmp_path,
    )
    assert isinstance(restored, restore_record.Restored), restored
    statuses = (view.stat(read), view.lstat(read))
    predicted = [(stat.S_IFMT(s.st_mode), s.st_size) for s in statuses]
    assert all(abs(s.st_mtime_ns / 1e9 - s.st_mtime) < 1e-6 for s in statuses)

    assert cache.restore_from_cache(path, record, cache_dir, checkout_modes=[mode], members=members)
    real = [(stat.S_IFMT(s.st_mode), s.st_size) for s in (os.stat(read), os.lstat(read))]

    assert predicted == real


@pytest.mark.skipif(os.geteuid() == 0, reason="root searches a directory it lacks the bit of")
def test_a_search_refused_before_a_later_dot_dot_refuses_access_as_the_kernel_does(
    tmp_path: pathlib.Path,
) -> None:
    """A/P/../U/../x passes P, a directory a restore of the run makes, then U, which this user
    cannot search, before its last ``..``: the kernel refuses that ``..``, so neither a read of x
    nor a write in d through such a path is allowed, as the run's ``os.access`` finds once P
    is made. x read directly is allowed."""
    a = tmp_path / "A"
    (a / "U").mkdir(parents=True)
    (a / "d").mkdir()
    (a / "x").write_text("x\n")
    view = workspace.Foreseen.empty()
    view.restore(a / "P" / "f", _FILE)
    (a / "U").chmod(0o600)
    through = a / "P" / ".." / "U" / ".."

    assert (view.access(through / "x", os.R_OK), view.writable(through / "d")) == (False, False)
    assert view.access(a / "x", os.R_OK) is True
    (a / "P").mkdir()
    assert os.access(through / "x", os.R_OK) is False


def _helper_old_prefix(root: pathlib.Path) -> pathlib.Path:
    """A cache object path whose prefix lock records its last sweep two hours ago."""
    target = cache.get_cache_path(root / "cache", "ab0123456789abcd")
    target.parent.mkdir(parents=True)
    lock = target.parent / cache.PREFIX_LOCK
    lock.write_bytes(b"")
    old = time.time() - 2 * 3600
    os.utime(lock, (old, old))
    return target


def test_a_predicted_sweep_leaves_the_lock_fresh_as_the_runs_does(tmp_path: pathlib.Path) -> None:
    """The run's first staging in a prefix whose lock is two hours old sweeps it and sets the
    lock's time to now, so its second staging there does not sweep, and keeps the temporary a
    killed pivot left between them. The prediction of both stagings reads the lock as the first
    left it, its time in seconds and nanoseconds, and keeps that temporary too."""
    predicted = _helper_old_prefix(tmp_path / "predicted")
    view = workspace.Foreseen.empty()
    assert cache.staging_problem(predicted, view) is None
    left = predicted.parent / ".pivot_tmp_killed"
    left.write_bytes(b"half a download")
    assert cache.staging_problem(predicted, view) is None

    ran = _helper_old_prefix(tmp_path / "ran")
    with cache.staged_cache_file(ran):
        pass
    killed = ran.parent / ".pivot_tmp_killed"
    killed.write_bytes(b"half a download")
    with cache.staged_cache_file(ran):
        pass

    assert (view.removed(left), killed.exists()) == (False, True)
    lock = predicted.parent / cache.PREFIX_LOCK
    found = view.stat(lock)
    assert time.time() - found.st_mtime < 60
    assert abs(found.st_mtime_ns / 1e9 - found.st_mtime) < 1e-6


def _helper_written(path: pathlib.Path, content: bytes) -> types.DirManifestEntry:
    """Write ``content`` at ``path``, giving its listing entry, named by its file name."""
    path.write_bytes(content)
    record = cache.hash_file_record(path, view=disk.DISK, published=None)
    return types.DirManifestEntry(
        relpath=path.name, hash=record["hash"], size=len(content), isexec=False
    )


def _helper_unreadable_before(directory: pathlib.Path) -> None:
    """d/sub, a directory this user cannot read, beside d/keep.txt."""
    (directory / "sub").mkdir(parents=True)
    (directory / "sub" / "old.txt").write_text("old\n")
    (directory / "keep.txt").write_text("keep\n")
    (directory / "sub").chmod(0o000)


def _helper_unreadable_after(
    directory: pathlib.Path, tmp_path: pathlib.Path
) -> list[tuple[str, restore_record.Restored]]:
    """The restore of the directory d/sub, holding n.txt, over the unreadable one."""
    del tmp_path
    sub = directory / "sub"
    sub.chmod(0o700)
    removal.clear_path(sub)
    sub.mkdir()
    member = _helper_written(sub / "n.txt", b"n\n")
    members = listing.DirListing(files=[member], empty_dirs=[])
    record = types.DirHash(hash="fedcba9876543210", size=2, nfiles=1)
    return [("sub", restore_record.Restored(record, members))]


def _helper_empty_before(directory: pathlib.Path) -> None:
    """d/e, an empty directory, beside d/keep.txt."""
    (directory / "e").mkdir(parents=True)
    (directory / "keep.txt").write_text("keep\n")


def _helper_empty_after(
    directory: pathlib.Path, tmp_path: pathlib.Path
) -> list[tuple[str, restore_record.Restored]]:
    """The restore of the file d/e/f inside the empty directory."""
    del tmp_path
    member = _helper_written(directory / "e" / "f", b"f\n")
    record = types.FileHash(hash=member["hash"], isexec=False)
    return [("e/f", restore_record.Restored(record, None, size=member["size"]))]


def _helper_tree_before(directory: pathlib.Path) -> None:
    """d/a/b, a directory holding x.txt, the one entry of d/a."""
    (directory / "a" / "b").mkdir(parents=True)
    (directory / "a" / "b" / "x.txt").write_text("x\n")


def _helper_tree_after(
    directory: pathlib.Path, tmp_path: pathlib.Path
) -> list[tuple[str, restore_record.Restored]]:
    """The restore of d/a/b as a symlink to a whole tree, which a directory hash leaves out."""
    tree = tmp_path / "tree"
    tree.mkdir(exist_ok=True)
    member = _helper_written(tree / "x.txt", b"x\n")
    removal.clear_path(directory / "a" / "b")
    (directory / "a" / "b").symlink_to(tree, target_is_directory=True)
    members = listing.DirListing(files=[member], empty_dirs=[])
    record = types.DirHash(hash="fedcba9876543210", size=2, nfiles=1)
    restored = restore_record.Restored(
        record, members, checkouts={"": restore_record.Checkout(config.CheckoutMode.SYMLINK, tree)}
    )
    return [("a/b", restored)]


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a directory it lacks the read bit of")
@pytest.mark.parametrize(
    ("before", "after"),
    [
        pytest.param(_helper_unreadable_before, _helper_unreadable_after, id="unreadable-replaced"),
        pytest.param(_helper_empty_before, _helper_empty_after, id="into-an-empty-directory"),
        pytest.param(_helper_tree_before, _helper_tree_after, id="tree-link-empties-its-parent"),
    ],
)
def test_a_directory_hash_lists_the_restores_inside_it_as_the_run_finds_them(
    tmp_path: pathlib.Path,
    before: Callable[[pathlib.Path], None],
    after: Callable[[pathlib.Path, pathlib.Path], list[tuple[str, restore_record.Restored]]],
) -> None:
    """A directory d holds entries a restore of the run replaces or writes into. The run hashes d
    once its restores ran; the prediction hashes d before, reading none of what they replace,
    and gives the run's listing: no entry under a replaced one, which may be unreadable, no
    empty directory a restore writes into, and an empty directory whose one entry a restore
    makes a symlink to a whole tree."""
    ran = tmp_path / "ran" / "d"
    predicted = tmp_path / "predicted" / "d"
    before(ran)
    before(predicted)
    restores = after(ran, tmp_path)
    view = workspace.Foreseen.empty()
    for relpath, restored in restores:
        view.restore(predicted / relpath, restored)

    assert (
        cache.hash_directory(predicted, view=view, published=None)["listing"]
        == cache.hash_directory(ran, view=disk.DISK, published=None)["listing"]
    )


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes in a read-only directory")
def test_a_directory_linked_as_the_whole_tree_reads_with_the_trees_mode(
    tmp_path: pathlib.Path,
) -> None:
    """data/d is restored with SYMLINK as a link to the cache's whole tree, whose root the cache
    makes read-only (0o555). The lock .pivot/locks/x.lock links to data/d/x.lock, which the tree
    lacks. The run cannot make the lock in the tree. The prediction, made before data/d exists,
    reads the tree's mode and meets the same refusal."""
    cache_dir = tmp_path / ".pivot" / "cache" / "files"
    source = tmp_path / "source"
    source.mkdir()
    (source / "member.txt").write_text("member\n")
    record = cache.save_to_cache(source, cache_dir, checkout_mode=cache.CheckoutMode.SYMLINK)
    assert types.is_dir_hash(record)
    members = listing.read(None, record, cache_dir, view=disk.DISK, published=None)
    directory = tmp_path / "data" / "d"
    directory.parent.mkdir()
    lock = tmp_path / ".pivot" / "locks" / "x.lock"
    lock.parent.mkdir(parents=True)
    lock.symlink_to(directory / "x.lock")
    view = workspace.Foreseen.empty()
    restored = tracked_restore.foresee_restore(
        directory,
        record,
        members,
        cache_dir,
        [cache.CheckoutMode.SYMLINK],
        foreseen=cache.ForeseenRestores({}, view, tmp_path / ".pivot"),
        published=cache.Published(cache_dir),
        project_root=tmp_path,
    )
    assert isinstance(restored, restore_record.Restored), restored
    predicted_mode = stat.S_IMODE(view.stat(directory).st_mode)
    predicted = artifact_lock.open_problem(lock, view)

    assert cache.restore_from_cache(
        directory, record, cache_dir, members=members, checkout_modes=[cache.CheckoutMode.SYMLINK]
    )
    try:
        os.close(os.open(lock, os.O_CREAT | os.O_RDWR, 0o644))
    except OSError as error:
        opened: int | None = error.errno
    else:
        opened = None

    assert (predicted_mode, None if predicted is None else predicted.errno) == (
        stat.S_IMODE(os.stat(directory).st_mode),
        opened,
    )
    assert opened == errno.EACCES


def test_removing_one_of_two_restores_that_link_the_same_objects_takes_time_linear_in_them(
    tmp_path: pathlib.Path,
) -> None:
    """Two directories of 2,000 files, each restored file by file as symlinks to the same
    objects; a removal of the later one keeps each object keyed to the earlier one's link
    (``restore_record.Restores.forget``) in time linear in the links, well within a second."""
    cache_dir = tmp_path / ".pivot" / "cache" / "files"
    source = tmp_path / "source"
    source.mkdir()
    for index in range(2000):
        (source / f"f{index}.txt").write_text(f"{index}\n")
    record = cache.save_to_cache(source, cache_dir, checkout_mode=cache.CheckoutMode.COPY)
    assert types.is_dir_hash(record)
    members = listing.read(None, record, cache_dir, view=disk.DISK, published=None)
    (tmp_path / "data").mkdir()
    view = workspace.Foreseen.empty()
    for name in ("one", "two"):
        restored = tracked_restore.foresee_restore(
            tmp_path / "data" / name,
            record,
            members,
            cache_dir,
            [cache.CheckoutMode.SYMLINK],
            foreseen=cache.ForeseenRestores({}, view, tmp_path / ".pivot"),
            published=cache.Published(cache_dir),
            project_root=tmp_path,
        )
        assert isinstance(restored, restore_record.Restored), restored

    with helpers.collector_paused():
        start = time.perf_counter()
        view.remove([tmp_path / "data" / "two"])
        seconds = time.perf_counter() - start

    assert seconds < 1.0, f"the removal took {seconds:.2f} s"
    member = tmp_path / "data" / "one" / "f7.txt"
    assert cache.hash_file_record(member, view=view, published=None)["hash"] == next(
        entry["hash"] for entry in members["files"] if entry["relpath"] == "f7.txt"
    )
