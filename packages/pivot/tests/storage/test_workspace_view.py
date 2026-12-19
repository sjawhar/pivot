from __future__ import annotations

import errno
import os
import pathlib
import stat
from typing import TYPE_CHECKING

import pytest

from pivot import state_dir
from pivot.storage import cache, ownership, removal, workspace

if TYPE_CHECKING:
    from collections.abc import Callable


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

    reached = workspace.DISK.stat(link)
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

    before = _reads(workspace.DISK, entry)
    foreseen = _reads(view, entry)
    with pytest.raises(FileNotFoundError):
        view.lstat(entry)
    removal.clear_path(tree)

    assert before == (True, True, True)
    assert foreseen == _reads(workspace.DISK, entry) == (False, False, False)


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

    before = workspace.DISK.lexists(entry)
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

    on_disk = _through(workspace.DISK, path)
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
    on_disk = _through(workspace.DISK, link)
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
    """``workspace.walked_entries`` names each entry the disk's resolution of ``read`` finds
    standing, once, in the order the walk first meets it, each where it stands: each directory
    above root, root, then each directory and symlink below it, also a directory the walk leaves
    again by ``..``, and none past a missing entry."""
    root = _resolved(tmp_path)
    _helper_lay_out(root, links)
    above = [parent for parent in reversed(root.parents) if parent != parent.parent]

    entries = workspace.walked_entries(root / read)

    assert entries == (*above, root, *(root / name for name in walked))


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
# A directory's hash through ``skipped``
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
    hash through the view's ``skipped``, before the removal, is the hash of the disk after it,
    which lists that directory as empty; the whole disk's hash differs."""
    root = tmp_path / "out"
    for relpath in files:
        (root / relpath).parent.mkdir(parents=True, exist_ok=True)
        (root / relpath).write_text(relpath)
    view = _foreseen(root / gone)

    foreseen = cache.hash_directory(root, view=view, ignored=view.skipped(root))
    whole = cache.hash_directory(root, view=workspace.DISK, ignored=workspace.DISK.skipped(root))
    (root / gone).unlink()
    left = cache.hash_directory(root, view=workspace.DISK)

    assert foreseen == left
    assert left["listing"]["empty_dirs"] == empty_dirs
    assert whole["record"] != left["record"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a mode-000 file")
def test_a_removed_directory_is_left_out_of_the_hash_whole_unread(tmp_path: pathlib.Path) -> None:
    """The run removes the directory gone, which holds a file this user cannot read: the hash
    through the view's ``skipped`` never enters gone, so it reads none of its members, and is
    the hash of the disk after the removal; the whole disk's hash fails on that file."""
    root = tmp_path / "out"
    gone = root / "gone"
    (gone / "deeper").mkdir(parents=True)
    (root / "kept.txt").write_text("kept")
    (gone / "seen.txt").write_text("seen")
    secret = gone / "deeper" / "secret.txt"
    secret.write_text("secret")
    secret.chmod(0)
    view = _foreseen(gone)

    foreseen = cache.hash_directory(root, view=view, ignored=view.skipped(root))
    with pytest.raises(PermissionError):
        cache.hash_directory(root, view=workspace.DISK, ignored=workspace.DISK.skipped(root))
    removal.clear_path(gone)

    assert foreseen == cache.hash_directory(root, view=workspace.DISK)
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
        state_dir.creation_errno(directory, workspace.DISK),
        state_dir.made_dirs_problem(made, workspace.DISK),
    )
    directory.chmod(0o755)
    made.mkdir(parents=True)

    assert foreseen == (None, None)
    assert on_disk[0] == errno.EACCES
    assert isinstance(on_disk[1], OSError) and on_disk[1].errno == errno.EACCES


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
    on_disk = state_dir.made_dirs_problem(tmp_path / made, workspace.DISK)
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
    on_disk = state_dir.creation_errno(gone / "new", workspace.DISK)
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

    assert (outer.removed, inner.removed) == ({first, second}, {first})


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

    assert (stage.removed, stage.writable) == ({gone}, set())
    assert (view.removed(gone), view.bits()) == (True, frozenset())
