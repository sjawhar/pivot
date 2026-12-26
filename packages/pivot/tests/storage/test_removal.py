from __future__ import annotations

import errno
import functools
import importlib
import os
import pathlib
import stat
from typing import TYPE_CHECKING, Any

import pytest

from pivot import types
from pivot.storage import listing, lock, removal, restore_record, run_writes, workspace
from tests import helpers

if TYPE_CHECKING:
    from collections.abc import Callable

_ROOT_SEARCHES = pytest.mark.skipif(
    os.geteuid() == 0, reason="root searches a directory whatever its modes"
)


def _helper_tree(top: pathlib.Path) -> set[pathlib.Path]:
    """Each entry of the tree at ``top``, ``top`` included, as listings name them: a listing
    needs the read permission alone, which a directory left without its search bit keeps."""
    tree = set[pathlib.Path]()
    for root, dirs, files in os.walk(top):
        tree.add(pathlib.Path(root))
        tree.update(pathlib.Path(root, name) for name in [*dirs, *files])
    return tree


def _helper_cleared(top: pathlib.Path) -> OSError | None:
    """The error ``removal.clear_path(top)`` raises, or None where it removes the tree."""
    try:
        removal.clear_path(top)
    except OSError as error:
        return error
    return None


def _helper_said(error: OSError | None, top: pathlib.Path) -> tuple[str, int | None, str] | None:
    """What a removal's error says: its class, its number and the path it names, relative to
    ``top``; None for no error."""
    if error is None:
        return None
    return type(error).__name__, error.errno, os.path.relpath(error.filename, top)


@pytest.mark.parametrize(
    ("modes", "faked", "said", "left"),
    [
        pytest.param(
            {".": 0o744, "sub": 0o700},
            ".",
            None,
            [],
            id="search-of-the-directory-holding-a-walked-directory",
        ),
        pytest.param({".": 0o711, "sub": 0o700}, ".", None, [], id="read-before-the-open"),
        pytest.param(
            {".": 0o744, "sub": 0o600},
            ".",
            ("OSError", errno.ENOTEMPTY, "sub"),
            [".", "sub", "sub/left.txt"],
            id="handler-search-before-the-listing-retry",
            marks=_ROOT_SEARCHES,
        ),
        pytest.param(
            {".": 0o700, "sub": 0o600},
            "sub",
            ("OSError", errno.ENOTEMPTY, "sub"),
            [".", "sub", "sub/left.txt"],
            id="read-of-the-listing-retry",
            marks=_ROOT_SEARCHES,
        ),
    ],
)
def test_removal_reads_read_and_search_as_the_kernel_grants_them_not_the_mode_bits(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    modes: dict[str, int],
    faked: str,
    said: tuple[str, int, str] | None,
    left: list[str],
) -> None:
    """The tree ``top`` holds a file and ``sub``, which holds a file. The directory ``faked``
    grants this user a read or a search as ``os.access`` reads it (as an access control list
    entry would grant it), while its mode bits refuse it: they name another owner, and neither
    the group's bits nor the others' give it. That is the search of the directory holding a
    walked directory, the read of a directory before its open, the rmtree handler's search of the
    directory holding a directory whose listing it retries, or that retry's read. Where ``sub``
    lacks its search bit, its file cannot be unlinked, so the walk gives up on ``sub`` once its
    listing's retry passes, and its rmdir fails (ENOTEMPTY). The model (``removal.clear_problem``)
    names what ``removal.clear_path`` meets, the same error or none, and the same entries go.
    Without root no test makes another user own an entry, so only the owner the model reads is
    another user's; the removal under the real owner stays real."""
    top = tmp_path / "top"
    (top / "sub").mkdir(parents=True)
    (top / "left.txt").write_text("left")
    (top / "sub" / "left.txt").write_text("left")
    before = _helper_tree(top)
    for name, mode in modes.items():
        (top / name).chmod(mode)
    removed = list[pathlib.Path]()

    with monkeypatch.context() as other_owner:
        helpers.stat_names_another_owner(other_owner, top / faked)
        problem = removal.clear_problem(top, workspace.Foreseen.empty(), removed)
    met = _helper_cleared(top)

    assert _helper_said(problem, top) == _helper_said(met, top) == said
    assert str(problem) == str(met)
    after = _helper_tree(top)
    assert after == {top / name for name in left}
    assert set(removed) == before - after


def _helper_through_a_removed_link(root: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """stages/q is a symlink to ro, which the run removes: the entry it removes, and the file to
    unlink below it, stages/q/T@x.lock."""
    link = root / "stages" / "q"
    link.symlink_to("../ro", target_is_directory=True)
    return link, link / "T@x.lock"


def _helper_through_a_link_into_a_removed_directory(
    root: pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path]:
    """stages/q, a symlink that stands, names inst/locks, a symlink to ro inside the directory
    inst, which the run removes: the entry it removes, and the file to unlink below the link,
    stages/q/T@x.lock."""
    instance = root / "inst"
    instance.mkdir()
    (instance / "locks").symlink_to("../ro", target_is_directory=True)
    link = root / "stages" / "q"
    link.symlink_to("../inst/locks", target_is_directory=True)
    return instance, link / "T@x.lock"


@pytest.mark.parametrize(
    "way",
    [
        pytest.param(_helper_through_a_removed_link, id="through-a-removed-link"),
        pytest.param(_helper_through_a_link_into_a_removed_directory, id="through-a-link-into-it"),
    ],
)
def test_an_unlink_below_a_link_the_run_removes_meets_no_read_only_mount(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    way: Callable[[pathlib.Path], tuple[pathlib.Path, pathlib.Path]],
) -> None:
    """The file to unlink with no chmod (``lock.remove_stage_files``) resolves into ro, a
    filesystem mounted read-only (``helpers.mount_read_only``), through a link that an entry the
    run removes first takes away (``way``). Once that removal ran, the path dangles: the unlink
    finds nothing there and passes over it, writing nothing on ro. Through a view that records
    the removal, the check a prediction makes (``removal.plain_unlink_problem``) walks up past
    the dangling path to the writable directory holding the link and foresees no error, where
    the disk before the removal leads into ro."""
    (tmp_path / "ro").mkdir()
    (tmp_path / "ro" / "T@x.lock").write_text("lock\n")
    (tmp_path / "stages").mkdir()
    gone, path = way(tmp_path)
    helpers.mount_read_only(monkeypatch, tmp_path / "ro")
    view = workspace.Foreseen.empty()
    view.remove([gone])

    before = removal.plain_unlink_problem(path, workspace.Foreseen.empty())
    foreseen = removal.plain_unlink_problem(path, view)
    # Moved out of every path the unlink reads, as the removal deletes it
    gone.rename(tmp_path / "removed")
    lock.remove_stage_files([path])

    assert _helper_said(before, tmp_path) == ("OSError", errno.EROFS, "stages/q/T@x.lock")
    assert foreseen is None, foreseen
    assert (tmp_path / "ro" / "T@x.lock").read_text() == "lock\n"


# =============================================================================
# A removal's note of its writes
# =============================================================================


def _helper_refused_drop() -> None:
    """A finder's drop of its caches that raises (``importlib.invalidate_caches``)."""
    raise RuntimeError("a finder refuses to drop its caches")


def _helper_unreadable_tree(root: pathlib.Path) -> pathlib.Path:
    """root/top, holding sub, which this user can neither read nor search: rmtree fails at
    its open. Returns root/top."""
    top = root / "top"
    (top / "sub").mkdir(parents=True)
    (top / "sub").chmod(0)
    return top


def _helper_directory(root: pathlib.Path) -> pathlib.Path:
    """root/dir, a directory, whose unlink fails."""
    (root / "dir").mkdir()
    return root / "dir"


@_ROOT_SEARCHES
@pytest.mark.parametrize(
    ("layout", "remove", "raised"),
    [
        pytest.param(
            _helper_unreadable_tree, removal.clear_path, PermissionError, id="clear-path-rmtree"
        ),
        pytest.param(_helper_directory, removal.unlink, IsADirectoryError, id="unlink"),
    ],
)
def test_a_removal_that_fails_keeps_its_error_and_starts_a_write_generation(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    layout: Callable[[pathlib.Path], pathlib.Path],
    remove: Callable[[pathlib.Path], None],
    raised: type[OSError],
) -> None:
    """A removal that fails may have written before it, so it notes its writes whatever it
    raises (``run_writes.noting``): the run's next disk read is asked again. Where an import
    finder then refuses to drop its caches, the removal's own error is the one raised."""
    path = layout(tmp_path)
    monkeypatch.setattr(importlib, "invalidate_caches", _helper_refused_drop)
    before = run_writes.disk_writes()

    with pytest.raises(raised):
        remove(path)

    assert run_writes.disk_writes() == before + 1


# =============================================================================
# The removal model reads what the run's removal reads
# =============================================================================


def _helper_listed(*relpaths: str) -> restore_record.Restored:
    """The restore of a directory listing the files ``relpaths``."""
    files = [
        types.DirManifestEntry(relpath=relpath, hash="aaaaaaaaaaaaaaaa", size=1, isexec=False)
        for relpath in relpaths
    ]
    return restore_record.Restored(
        types.DirHash(hash="0011223344556677", size=len(files), nfiles=len(files)),
        listing.DirListing(files=files, empty_dirs=[]),
    )


_Q_FILES = ("T@x/f", "keys/y")


def _helper_restore_q(q: pathlib.Path) -> None:
    """What the run's restore of q leaves (``_Q_FILES``): q's listing alone."""
    removal.clear_path(q)
    for relpath in _Q_FILES:
        (q / relpath).parent.mkdir(parents=True, exist_ok=True)
        (q / relpath).write_text("restored")


def _helper_restore_q_less_f(q: pathlib.Path) -> None:
    """What the run's restore of q, then its removal of q/T@x/f, leave."""
    _helper_restore_q(q)
    (q / "T@x" / "f").unlink()


def _helper_stale_q(q: pathlib.Path) -> None:
    """q, a directory holding T@x/old and T@x/s/, which q's listing does not hold."""
    (q / "T@x" / "s").mkdir(parents=True)
    (q / "T@x" / "old").write_text("old")


def _helper_no_q(q: pathlib.Path) -> None:
    """Nothing at q."""
    del q


def _helper_record_restore(view: workspace.Foreseen, q: pathlib.Path) -> None:
    """The view records the run's restore of q."""
    view.restore(q, _helper_listed(*_Q_FILES))


def _helper_record_restore_less_f(view: workspace.Foreseen, q: pathlib.Path) -> None:
    """The view records the run's restore of q, then its removal of q/T@x/f."""
    _helper_record_restore(view, q)
    view.remove([q / "T@x" / "f"])


def _helper_record_nothing(view: workspace.Foreseen, q: pathlib.Path) -> None:
    """The view records nothing: q stands on the disk as its restore leaves it."""
    del view, q


@pytest.mark.parametrize(
    ("before", "record", "writes", "gone"),
    [
        pytest.param(
            _helper_stale_q,
            _helper_record_restore,
            _helper_restore_q,
            ["T@x/f", "T@x"],
            id="over-a-stale-directory",
        ),
        pytest.param(
            _helper_no_q,
            _helper_record_restore,
            _helper_restore_q,
            ["T@x/f", "T@x"],
            id="where-nothing-stood",
        ),
        pytest.param(
            _helper_restore_q,
            _helper_record_nothing,
            _helper_restore_q,
            ["T@x/f", "T@x"],
            id="on-the-disk-control",
        ),
        pytest.param(
            _helper_no_q,
            _helper_record_restore_less_f,
            _helper_restore_q_less_f,
            ["T@x"],
            id="a-member-removed-before",
        ),
        pytest.param(
            _helper_restore_q_less_f,
            _helper_record_nothing,
            _helper_restore_q_less_f,
            ["T@x"],
            id="a-member-removed-before-on-the-disk-control",
        ),
    ],
)
def test_a_removal_below_a_restored_directory_walks_what_the_restore_wrote(
    tmp_path: pathlib.Path,
    before: Callable[[pathlib.Path], None],
    record: Callable[[workspace.Foreseen, pathlib.Path], None],
    writes: Callable[[pathlib.Path], None],
    gone: list[str],
) -> None:
    """The run restores data/q (``writes``), then removes data/q/T@x: its rmtree walks the
    restored T@x, whatever stood at data/q before. The model (``removal.clear_problem``) reads
    the entry and lists the directories it walks through the view, the restored entries
    included, so it names the same outcome and the same entries gone; the stale entries, which
    the restore replaced, are never read. Where the run removed T@x/f between the restore and
    the rmtree, the listing of the restored T@x leaves f out, and only T@x goes. In each control
    the restored tree stands on the disk already."""
    q = tmp_path / "data" / "q"
    q.parent.mkdir()
    before(q)
    view = workspace.Foreseen.empty()
    record(view, q)
    removed = list[pathlib.Path]()

    problem = removal.clear_problem(q / "T@x", view, removed)
    writes(q)
    met = _helper_cleared(q / "T@x")

    assert (problem, met) == (None, None)
    assert removed == [q / relpath for relpath in gone]
    assert sorted(os.listdir(q)) == ["keys"]


@_ROOT_SEARCHES
@pytest.mark.parametrize(
    ("restored", "user", "mode", "said", "kept"),
    [
        pytest.param(
            "a_res",
            "z_user",
            0o600,
            ("OSError", errno.ENOTEMPTY, "z_user"),
            True,
            id="restored-name-sorts-first",
        ),
        pytest.param(
            "zz_res",
            "a_user",
            0o600,
            ("OSError", errno.ENOTEMPTY, "a_user"),
            False,
            id="restored-name-sorts-last",
        ),
        pytest.param("a_res", "z_user", 0o700, None, False, id="whole-removal-control"),
    ],
)
def test_a_partial_removal_walks_each_directory_in_sorted_name_order(  # noqa: PLR0913 - the layout beside its outcome
    tmp_path: pathlib.Path,
    restored: str,
    user: str,
    mode: int,
    said: tuple[str, int, str] | None,
    kept: bool,
) -> None:
    """data/T@x, an old instance's output, holds the file old and the directory ``user`` (this
    user's, holding a file); a restore of the run writes data/T@x/``restored``, holding f, then
    the run removes data/T@x. Where ``user`` lacks its search bit (0o600) its file cannot be
    unlinked and the removal fails there (ENOTEMPTY), which ends the walk. The walk lists each
    directory in sorted name order and walks the last directory it lists first, so whether a
    later read of ``restored``/f finds it turns on the names alone, not on the order the
    filesystem lists them in, which no read before the run sees: f stays where ``restored``
    sorts before ``user``, and goes where it sorts after. The model lists each directory in the
    same order, so it foresees the same error and the same f. In the control ``user`` is
    searchable, the removal passes and nothing stays."""
    top = tmp_path / "data" / "T@x"
    (top / user).mkdir(parents=True)
    (top / "old").write_text("old")
    (top / user / "f").write_text("the user's")
    (top / user).chmod(mode)
    view = workspace.Foreseen.empty()
    view.restore(top / restored, _helper_listed("f"))
    removed = list[pathlib.Path]()

    problem = removal.clear_problem(top, view, removed)
    view.remove(removed)
    (top / restored).mkdir()
    (top / restored / "f").write_text("restored")
    met = _helper_cleared(top)

    assert _helper_said(problem, top) == _helper_said(met, top) == said
    assert str(problem) == str(met)
    assert (view.lexists(top / restored / "f"), os.path.lexists(top / restored / "f")) == (
        kept,
        kept,
    )


def _helper_clear_path_problem(path: pathlib.Path, view: workspace.Foreseen) -> OSError | None:
    return removal.clear_problem(path, view)


def _helper_plain_unlink(path: pathlib.Path) -> None:
    path.unlink()


@_ROOT_SEARCHES
def test_a_removal_that_fails_deep_closes_every_directory_it_opened(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """top/a/b/c holds d, which this user cannot read, so the walk fails opening it with four
    directories open. Closing the first of them fails too: each is closed all the same, and the
    removal raises the walk's own ``EACCES``, naming d."""
    top = tmp_path / "top"
    locked = top / "a" / "b" / "c" / "d"
    locked.mkdir(parents=True)
    locked.chmod(0)
    real_open, real_close = os.open, os.close
    opened = list[int]()
    closed = list[int]()

    def recording_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        fd = real_open(path, flags, *args, **kwargs)
        if flags == os.O_RDONLY | os.O_NONBLOCK:
            opened.append(fd)
        return fd

    def failing_first_close(fd: int) -> None:
        real_close(fd)
        closed.append(fd)
        if len(closed) == 1:
            raise OSError(errno.EIO, os.strerror(errno.EIO))

    monkeypatch.setattr(os, "open", recording_open)
    monkeypatch.setattr(os, "close", failing_first_close)
    with pytest.raises(PermissionError) as raised:
        removal.clear_path(top)
    monkeypatch.undo()

    assert (raised.value.errno, raised.value.filename) == (errno.EACCES, os.fspath(locked))
    assert (len(opened), sorted(closed)) == (4, sorted(opened))


@_ROOT_SEARCHES
@pytest.mark.parametrize(
    ("foresee", "remove"),
    [
        pytest.param(_helper_clear_path_problem, removal.clear_path, id="clear-path"),
        pytest.param(removal.plain_unlink_problem, _helper_plain_unlink, id="plain-unlink"),
    ],
)
@pytest.mark.parametrize("mode", [0o600, 0o700], ids=["unsearchable", "searchable-control"])
def test_a_link_past_a_directory_this_user_cannot_search_is_unlinked_not_walked(
    tmp_path: pathlib.Path,
    foresee: Callable[[pathlib.Path, workspace.Foreseen], OSError | None],
    remove: Callable[[pathlib.Path], None],
    mode: int,
) -> None:
    """out/link, a symlink to locked/target.d, a directory inside locked, which this user
    cannot search (``unsearchable``) or can (the control). A removal reads the entry itself
    (``lstat``): a link is not a directory, so it unlinks the link, whatever its target, and
    so does an unlink with no chmod (``plain_unlink_problem``, an older tree marker's). The
    model names no error, and the run removes the link and leaves the target."""
    locked = tmp_path / "locked"
    (locked / "target.d").mkdir(parents=True)
    link = tmp_path / "out" / "link"
    link.parent.mkdir()
    link.symlink_to("../locked/target.d")
    locked.chmod(mode)

    problem = foresee(link, workspace.Foreseen.empty())
    remove(link)
    locked.chmod(0o700)

    assert problem is None
    assert (os.path.lexists(link), (locked / "target.d").is_dir()) == (False, True)


def _helper_erofs(
    real: Callable[..., Any], mount: str, path: Any, *args: Any, **kwargs: Any
) -> Any:
    """``real`` (``os.unlink``, ``os.rmdir`` or ``os.chmod``), refused with ``EROFS`` for each
    entry at or below ``mount`` and each call relative to a descriptor the walk of it holds, as
    a filesystem mounted read-only there refuses them."""
    held = os.path.realpath(path) if kwargs.get("dir_fd") is None else mount
    if held == mount or held.startswith(mount + os.sep):
        raise OSError(errno.EROFS, os.strerror(errno.EROFS), path)
    return real(path, *args, **kwargs)


def _helper_read_only_mount(monkeypatch: pytest.MonkeyPatch, mount: pathlib.Path) -> None:
    """Make ``mount`` behave as a filesystem mounted read-only there: ``os.statvfs`` reports
    ``ST_RDONLY`` (``helpers.mount_read_only``), and each unlink, rmdir and chmod at or below it
    fails with ``EROFS``."""
    helpers.mount_read_only(monkeypatch, mount)
    held = os.path.realpath(mount)
    for name in ("unlink", "rmdir", "chmod"):
        monkeypatch.setattr(os, name, functools.partial(_helper_erofs, getattr(os, name), held))


def _helper_writable_mount(monkeypatch: pytest.MonkeyPatch, mount: pathlib.Path) -> None:
    """Leave ``mount`` on the writable filesystem it is on."""
    del monkeypatch, mount


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes in a directory whatever its mode")
@pytest.mark.parametrize(
    ("mount", "said", "kept", "mode"),
    [
        pytest.param(
            _helper_read_only_mount,
            ("OSError", errno.EROFS, "d"),
            False,
            0o500,
            id="read-only-mount",
        ),
        pytest.param(_helper_writable_mount, None, True, None, id="writable-mount-control"),
    ],
)
def test_a_removal_on_a_read_only_mount_fails_at_the_directory_whose_chmod_fails(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mount: Callable[[pytest.MonkeyPatch, pathlib.Path], None],
    said: tuple[str, int, str] | None,
    kept: bool,
    mode: int | None,
) -> None:
    """top/d, this user's, with its write bit clear, holds a file and a directory. On a
    filesystem mounted read-only the file's unlink fails, then the rmtree handler's chmod of d
    fails (``EROFS``), and the handler raises the walk's error, which names d; no chmod sets a
    bit. The model reads the mount's read-only flag: no chmod of the handler holds there, so
    it keeps no write bit and names d too. On a writable mount (the control) the handler's
    chmod gives d its write bit, and the tree goes."""
    top = tmp_path / "top"
    (top / "d" / "e").mkdir(parents=True)
    (top / "d" / "f").write_text("f")
    (top / "d").chmod(0o500)
    view = workspace.Foreseen.empty()

    with monkeypatch.context() as mounted:
        mount(mounted, top)
        problem = removal.clear_problem(top, view)
        met = _helper_cleared(top)

    assert _helper_said(problem, top) == _helper_said(met, top) == said
    assert str(problem) == str(met)
    assert view.bit_kept(top / "d") is kept
    left = top / "d"
    assert (stat.S_IMODE(left.lstat().st_mode) if left.exists() else None) == mode


def _helper_q_linked_into_the_mount(root: pathlib.Path) -> pathlib.Path:
    """data/q, a user's symlink to ro/ext, which holds T@x/f. Returns root/data/q."""
    q = root / "data" / "q"
    q.parent.mkdir()
    q.symlink_to("../ro/ext", target_is_directory=True)
    return q


def _helper_q_beside_the_mount(root: pathlib.Path) -> pathlib.Path:
    """data/q, a directory holding a T@x/f of its own. Returns root/data/q."""
    q = root / "data" / "q"
    (q / "T@x").mkdir(parents=True)
    (q / "T@x" / "f").write_text("q")
    return q


@pytest.mark.parametrize(
    "layout",
    [
        pytest.param(_helper_q_linked_into_the_mount, id="over-a-link-into-the-mount"),
        pytest.param(_helper_q_beside_the_mount, id="directory-control"),
    ],
)
def test_a_removal_below_a_directory_restored_over_a_link_reads_the_mount_the_restore_leaves(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    layout: Callable[[pathlib.Path], pathlib.Path],
) -> None:
    """ro, which holds ext/T@x/f, is a filesystem mounted read-only (``helpers.mount_read_only``),
    and data/q is a user's symlink to ro/ext (``layout``; a directory of its own in the control).
    The run restores data/q as a directory holding T@x/f and keys/y, which replaces the link with
    a directory staged beside it, on data's writable filesystem, then removes data/q/T@x, which
    passes. The model reads the mount's read-only flag where the view resolves data/q/T@x once
    the restore ran, not where the link the restore replaced led, so it foresees no error either,
    and the same entries gone; ro is never written."""
    (tmp_path / "ro" / "ext" / "T@x").mkdir(parents=True)
    (tmp_path / "ro" / "ext" / "T@x" / "f").write_text("ext")
    q = layout(tmp_path)
    helpers.mount_read_only(monkeypatch, tmp_path / "ro")
    view = workspace.Foreseen.empty()
    _helper_record_restore(view, q)
    removed = list[pathlib.Path]()

    problem = removal.clear_problem(q / "T@x", view, removed)
    _helper_restore_q(q)
    met = _helper_cleared(q / "T@x")

    assert (problem, met) == (None, None)
    assert removed == [q / "T@x" / "f", q / "T@x"]
    assert (tmp_path / "ro" / "ext" / "T@x" / "f").read_text() == "ext"
