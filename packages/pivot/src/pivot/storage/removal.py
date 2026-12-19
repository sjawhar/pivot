"""The removal of what stands at a path, and the reads that foresee each refusal it meets.

A removal never chmods a file: it may be a hard link to a read-only cache object, which shares
its mode. It sets a directory's owner write bit where that is what refuses it. Its model
(``clear_problem``) reads each permission as the restore's own checks read it: whether this user
can write in and search a directory (``writable``), whether a chmod gives it the write bit
(``_chmod_sets_bit``, on the stat the chmod's maker reads), and whether a sticky directory lets it
remove an entry (``swap_problem``). A bit the run sets belongs to the directory, whatever path
reached it, and the model keeps it so (``keep_write_bit``).
"""

from __future__ import annotations

import dataclasses
import errno
import os
import pathlib
import shutil
import stat
from typing import TYPE_CHECKING, Literal

from pivot import state_dir as state_dir_mod

if TYPE_CHECKING:
    from collections.abc import Callable, Collection


def is_real_dir(path: pathlib.Path) -> bool:
    """Whether ``path`` is a directory, not a symlink to one."""
    return path.is_dir() and not path.is_symlink()


def writable(directory: pathlib.Path, made_writable: Collection[pathlib.Path]) -> bool:
    """Whether this user can write in and search ``directory``: write as ``os.access`` reads it,
    or where a chmod of the run set its owner write bit (``made_writable``, ``bit_kept``), and
    search as ``os.access`` reads it."""
    return (
        state_dir_mod.effective_access(directory, os.W_OK) or bit_kept(directory, made_writable)
    ) and state_dir_mod.effective_access(directory, os.X_OK)


def keep_write_bit(made_writable: set[pathlib.Path], directory: pathlib.Path) -> None:
    """Record in ``made_writable``, a prediction's ``cache.ForeseenRestores.writable``, that a
    chmod of the run set the owner write bit of ``directory``: under the name of the directory
    the chmod reached (``_reached``), so the bit holds for every path that reaches it."""
    made_writable.add(_reached(directory))


def bit_kept(directory: pathlib.Path, made_writable: Collection[pathlib.Path]) -> bool:
    """Whether a chmod of the run set the owner write bit of the directory ``directory`` reaches,
    through whatever path the chmod reached it (``keep_write_bit``): the one read of the record
    ``made_writable``, a prediction's ``cache.ForeseenRestores.writable``."""
    return bool(made_writable) and _reached(directory) in made_writable


def _reached(directory: pathlib.Path) -> pathlib.Path:
    """The directory ``os.access``, ``os.stat`` and ``os.chmod`` of ``directory`` reach, named by
    its path with every symlink resolved (``os.path.realpath``): the one name its write bit is
    kept under. A directory a bind mount shows at a second path keeps a second name."""
    return pathlib.Path(os.path.realpath(directory))


def _write_bit_set(
    directory: pathlib.Path, found: os.stat_result, made_writable: Collection[pathlib.Path]
) -> bool:
    """Whether the owner write bit of ``directory``, whose stat is ``found``, is set, a chmod of
    the run (``made_writable``, ``bit_kept``) included."""
    return bool(found.st_mode & stat.S_IWUSR) or bit_kept(directory, made_writable)


def _chmod_sets_bit(
    directory: pathlib.Path, found: os.stat_result, made_writable: Collection[pathlib.Path]
) -> bool:
    """Whether a chmod that sets the owner write bit of ``directory``, whose stat is ``found``,
    where that bit is clear gives the bit: it is clear, after the run's chmods
    (``made_writable``), and this user owns the directory, as only the owner may set it."""
    return not _write_bit_set(directory, found, made_writable) and found.st_uid == os.geteuid()


def chmod_makes_writable(directory: pathlib.Path, made_writable: Collection[pathlib.Path]) -> bool:
    """Whether a chmod that follows a symlink at ``directory`` and sets its owner write bit where
    that bit is clear (``make_parent_writable``, a file checkout's) gives the bit
    (``_chmod_sets_bit``, with ``os.stat``)."""
    return _chmod_sets_bit(directory, os.stat(directory), made_writable)


def swap_problem(path: pathlib.Path) -> OSError | None:
    """The error a rename or a removal of the entry at ``path`` meets in a sticky directory, as
    reads tell: the kernel lets only the entry's owner, the directory's owner or root rename or
    remove it (``EPERM``), named by ``path``. A restore's swap renames the entry aside
    (``cache._swap_in``, ``cache._rename_aside``); a removal unlinks it. None where nothing stands
    at ``path``."""
    try:
        entry = os.lstat(path)
    except FileNotFoundError:
        return None
    directory = os.stat(path.parent)
    if directory.st_mode & stat.S_ISVTX and os.geteuid() not in (
        0,
        directory.st_uid,
        entry.st_uid,
    ):
        return state_dir_mod.os_error(errno.EPERM, path)
    return None


def _make_writable_and_retry(func: Callable[[str], object], path: str, exc: BaseException) -> None:
    """onexc handler for rmtree: make parent directory writable before retrying.

    IMPORTANT: We only chmod directories, never files. Files may be hardlinks to
    the cache, and chmod would corrupt the cache's read-only permissions (hardlinks
    share the same inode, so chmod affects both the output file and cache file).

    To delete a file, you only need write permission on the parent directory.
    To delete a directory, you need write permission on the parent directory.
    """
    parent = os.path.dirname(path)
    if parent:
        try:
            parent_perm = os.lstat(parent).st_mode
            if not (parent_perm & stat.S_IWUSR):
                os.chmod(parent, parent_perm | stat.S_IWUSR)
        except OSError:
            pass  # Best effort - may not own parent

    # Never chmod files - they may be hardlinks to read-only cache
    try:
        st = os.lstat(path)
        if stat.S_ISDIR(st.st_mode) and not (st.st_mode & stat.S_IWUSR):
            os.chmod(path, st.st_mode | stat.S_IWUSR)
    except OSError as chmod_exc:
        if chmod_exc.errno not in (errno.ENOENT, errno.EPERM):
            raise exc from chmod_exc

    if func is os.open:
        # shutil.rmtree's fd walk hands os.open here when it cannot open a directory
        # (os.open(name, flags, dir_fd=...)); retrying it as func(path) omits the flags argument
        # and raises TypeError, so the real error is raised. A restore meets this removing what a
        # killed restore left where it holds a directory this user cannot read; a prediction
        # foresees it (``clear_problem``).
        raise exc
    func(path)


def clear_path(path: pathlib.Path) -> None:
    """Remove file, symlink, or directory at path if it exists.

    IMPORTANT: Never chmod files before deletion - they may be hardlinks to the
    cache, and chmod would corrupt the cache's read-only permissions.
    """
    if not path.exists() and not path.is_symlink():
        return
    if is_real_dir(path):
        shutil.rmtree(path, onexc=_make_writable_and_retry)
    else:
        unlink(path)


def unlink(path: pathlib.Path) -> None:
    """Unlink the file or symlink at ``path``, making a read-only parent writable first if that
    is what refuses it. Never chmod the file: it may be a hardlink to the read-only cache. A
    directory at ``path`` is never removed: unlink fails on it."""
    try:
        path.unlink()
    except PermissionError as perm_err:
        make_parent_writable(path, perm_err)
        path.unlink()


def make_parent_writable(path: pathlib.Path, error: PermissionError) -> None:
    """Make ``path``'s parent directory writable after ``error`` refused removing or renaming
    ``path``; raise ``error`` when the parent is gone or was writable already."""
    try:
        parent_mode = path.parent.stat().st_mode
    except FileNotFoundError:
        # Parent was deleted concurrently - re-raise original error
        raise error from None
    if parent_mode & stat.S_IWUSR:
        raise error
    os.chmod(path.parent, parent_mode | stat.S_IWUSR)


def clear_problem(
    path: pathlib.Path,
    made_writable: set[pathlib.Path],
    removed: list[pathlib.Path] | None = None,
) -> OSError | None:
    """The error ``clear_path(path)`` raises, as reads tell, or None where it removes what stands
    at ``path``, or nothing stands there: for a file or a symlink, ``unlink``'s
    (``_unlink_problem``); for a directory, ``shutil.rmtree``'s with ``_make_writable_and_retry``
    (``_rmtree_problem``). ``made_writable``, a prediction's ``cache.ForeseenRestores.writable``,
    gives the directories the run made writable before, and gains each the removal makes
    writable, at the point it does, since the run keeps that bit whatever the removal meets next.
    A filesystem mounted read-only refuses first, where the removal writes: for a symlink, the
    directory holding it (``state_dir.entry_on_read_only``). Each permission is read as the
    restore's own checks read it: the write and search of a directory with ``writable``, its read
    and search with ``os.access``, a chmod with ``_chmod_sets_bit`` on the stat its maker reads
    (``os.lstat`` for the rmtree handler, ``os.stat`` for ``make_parent_writable``) and a sticky
    directory with ``swap_problem``. What those cannot tell (a security module or a file attribute
    that refuses the removal itself, a mount point below ``path``) is the run's alone. ``removed``,
    where given, receives each entry the removal deletes before it fails, in the order it deletes
    them: each file at its unlink, each directory at its rmdir, ``path`` last where it all goes."""
    if not os.path.lexists(path):
        return None
    removal = _Removal(state_dir_mod.entry_on_read_only(path), made_writable, removed)
    if is_real_dir(path):
        return _rmtree_problem(path, removal)
    return _unlink_problem(path, removal)


def rename_problem(path: pathlib.Path, made_writable: set[pathlib.Path]) -> OSError | None:
    """The error a rename of the entry at ``path`` to another name in its directory meets, as
    reads tell, after ``make_parent_writable``'s retry (``cache._remove_checked``'s rename aside):
    the checks of the unlink's (``_unlink_problem``), since both write the directory holding the
    entry, with each chmod they foresee kept in ``made_writable``. What a rename alone meets (a
    mount point, a filesystem that cannot rename the entry) is the run's alone."""
    return _unlink_problem(
        path, _Removal(state_dir_mod.entry_on_read_only(path), made_writable, None)
    )


@dataclasses.dataclass(slots=True)
class _Removal:
    """What a foreseen removal (``clear_problem``) has changed so far, as the run's removal
    changes it before its next step."""

    read_only: bool
    """Whether the filesystem holding the removal is mounted read-only (``EROFS`` first)."""
    writable: set[pathlib.Path]
    """Each directory whose owner write bit a chmod of the run set, the removal's included, as
    ``keep_write_bit`` names it."""
    removed: list[pathlib.Path] | None
    """Where given, each entry the removal has deleted so far (``clear_problem``)."""
    left: dict[str, set[str]] = dataclasses.field(default_factory=dict[str, set[str]])
    """For each directory the removal listed, the entries still in it."""

    def make_writable(self, path: str) -> None:
        """Set the owner write bit of the directory ``path`` where ``_make_writable_and_retry``
        sets it (``_chmod_sets_bit``): the handler reads ``os.lstat``, so it never chmods a
        symlink, whose mode holds every bit, and its chmod that fails, of another user's
        directory, it passes over."""
        directory = pathlib.Path(path)
        if _chmod_sets_bit(directory, os.lstat(directory), self.writable):
            keep_write_bit(self.writable, directory)

    def gone(self, path: str | pathlib.Path) -> None:
        """Keep the entry ``path`` the removal deleted (``removed``)."""
        if self.removed is not None:
            self.removed.append(pathlib.Path(path))

    def drop(self, path: str) -> None:
        """Take the removed entry ``path`` out of the directory the removal listed it in."""
        held = self.left.get(os.path.dirname(path))
        if held is not None:
            held.discard(path)


def _removal_errno(path: str, removal: _Removal) -> int | None:
    """The error number the kernel's unlink or rmdir of the entry at ``path`` gives, as reads tell,
    in the kernel's order, or None: a filesystem mounted read-only (``EROFS``); a directory
    holding it that this user cannot write in and search (``EACCES``, ``writable``); in a sticky
    one, an entry neither this user nor the directory's owner owns (``EPERM``, ``swap_problem``)."""
    if removal.read_only:
        return errno.EROFS
    entry = pathlib.Path(path)
    if not writable(entry.parent, removal.writable):
        return errno.EACCES
    if swap_problem(entry) is not None:
        return errno.EPERM
    return None


def _rmdir_errno(path: str, removal: _Removal) -> int | None:
    """The error number the rmdir of the directory at ``path`` gives: ``_removal_errno``'s, else
    ``ENOTEMPTY`` while it holds an entry the removal has not removed."""
    number = _removal_errno(path, removal)
    if number is None and removal.left.get(path):
        return errno.ENOTEMPTY
    return number


def _unlink_problem(path: pathlib.Path, removal: _Removal) -> OSError | None:
    """The error ``unlink(path)`` raises, as reads tell, or None: the unlink's
    (``_removal_errno``); where that is a permission error, ``make_parent_writable`` raises it
    again where the directory's owner write bit is set, and its chmod of a directory this user
    does not own fails with ``EPERM``, named by the directory (``chmod_makes_writable``); then
    the unlink is tried again."""
    number = _removal_errno(os.fspath(path), removal)
    if number is None:
        removal.gone(path)
        return None
    if number not in (errno.EACCES, errno.EPERM):
        return state_dir_mod.os_error(number, path)
    directory = path.parent
    if _write_bit_set(directory, os.stat(directory), removal.writable):
        return state_dir_mod.os_error(number, path)
    if not chmod_makes_writable(directory, removal.writable):
        return state_dir_mod.os_error(errno.EPERM, directory)
    keep_write_bit(removal.writable, directory)
    number = _removal_errno(os.fspath(path), removal)
    if number is not None:
        return state_dir_mod.os_error(number, path)
    removal.gone(path)
    return None


def _rmtree_problem(top: pathlib.Path, removal: _Removal) -> OSError | None:
    """The error ``shutil.rmtree(top, onexc=_make_writable_and_retry)`` raises, as reads tell, or
    None: CPython 3.13's walk by file descriptors (``shutil._rmtree_safe_fd``, a private function
    this model follows step by step, which ``requires-python`` in pyproject.toml holds to 3.13),
    with what the handler's chmods change kept in ``removal``. Each directory is stat'd (below
    ``top``, which needs the search permission of the directory holding it) and opened (its read
    permission), then listed in ``os.scandir`` order: each file in it is unlinked and each
    directory in it pushed; once those are walked, last pushed first, it is removed. Where the
    handler raises, that error ends the walk. Where a file's unlink fails even after the
    handler's retry, the error goes to the handler again as the listing's, whose retry lists the
    directory and passes: the walk goes on without the rest of that directory, whose removal then
    fails (``ENOTEMPTY``). Each error names a path as the walk holds it: ``top`` as given, the
    others as strings."""
    stack: list[tuple[bool, str | pathlib.Path]] = [(False, top)]
    while stack:
        walked, path = stack.pop()
        name = os.fspath(path)
        if walked:
            number = _rmdir_errno(name, removal)
            if number is not None:
                problem = _retried_problem("rmdir", path, number, path, removal)
                if problem is not None:
                    return problem
            removal.drop(name)
            removal.gone(path)
            continue
        if path is not top and not state_dir_mod.effective_access(os.path.dirname(name), os.X_OK):
            # Its stat fails, and so does the handler's, which then raises that error
            return OSError(errno.EACCES, os.strerror(errno.EACCES), path)
        if not state_dir_mod.effective_access(name, os.R_OK):
            return _retried_problem("open", path, errno.EACCES, path, removal)
        stack.append((True, path))
        with os.scandir(name) as listed:
            entries = list(listed)
        removal.left[name] = {os.path.join(name, entry.name) for entry in entries}
        for entry in entries:
            child = os.path.join(name, entry.name)
            try:
                is_dir = entry.is_dir(follow_symlinks=False)
            except FileNotFoundError:
                continue
            except OSError:
                is_dir = False
            if is_dir:
                stack.append((False, child))
                continue
            number = _removal_errno(child, removal)
            failed = (
                None
                if number is None
                else _retried_problem("unlink", child, number, entry.name, removal)
            )
            if number is None or failed is None:
                removal.drop(child)
                removal.gone(child)
                continue
            again = failed.errno if failed.errno is not None else number
            problem = _retried_problem("scandir", path, again, path, removal)
            if problem is not None:
                return problem
            break
    return None


# The step of the fd walk whose error goes to ``_make_writable_and_retry``: the open of a
# directory, its listing, a file's unlink, or a directory's rmdir
type _Step = Literal["open", "scandir", "unlink", "rmdir"]


def _retried_problem(
    step: _Step,
    path: str | pathlib.Path,
    number: int,
    filename: str | pathlib.Path,
    removal: _Removal,
) -> OSError | None:
    """What ``_make_writable_and_retry`` raises, as reads tell, for the walk's error of error
    number ``number`` naming ``filename`` at ``step`` of ``path``, or None where its retry passes.
    It sets the owner write bit of the directory holding ``path``, then of ``path`` where that is
    a directory (``_Removal.make_writable``). It raises the error where it cannot stat ``path``
    (the directory holding it is not searchable) and for an open, which it never tries again;
    else it tries the step again, whose error names ``path`` as a string."""
    error = OSError(number, os.strerror(number), filename)
    name = os.fspath(path)
    parent = os.path.dirname(name)
    try:
        os.lstat(parent)
    except OSError:
        return error
    removal.make_writable(parent)
    if not state_dir_mod.effective_access(parent, os.X_OK):
        return error
    if stat.S_ISDIR(os.lstat(name).st_mode):
        removal.make_writable(name)
    match step:
        case "open":
            return error
        case "scandir":
            if state_dir_mod.effective_access(name, os.R_OK):
                return None
            return OSError(errno.EACCES, os.strerror(errno.EACCES), name)
        case "rmdir":
            number_again = _rmdir_errno(name, removal)
        case "unlink":
            number_again = _removal_errno(name, removal)
    return None if number_again is None else OSError(number_again, os.strerror(number_again), name)
