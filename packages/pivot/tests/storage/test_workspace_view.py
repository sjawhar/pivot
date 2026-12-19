from __future__ import annotations

import errno
import os
import pathlib
import stat
from typing import TYPE_CHECKING

import pytest

from pivot import state_dir
from pivot.storage import cache, removal, workspace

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

    foreseen = cache.hash_directory(root, ignored=view.skipped(root))
    whole = cache.hash_directory(root, ignored=workspace.DISK.skipped(root))
    (root / gone).unlink()
    left = cache.hash_directory(root)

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

    foreseen = cache.hash_directory(root, ignored=view.skipped(root))
    with pytest.raises(PermissionError):
        cache.hash_directory(root, ignored=workspace.DISK.skipped(root))
    removal.clear_path(gone)

    assert foreseen == cache.hash_directory(root)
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
