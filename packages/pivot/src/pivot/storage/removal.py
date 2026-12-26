"""The removal of what stands at a path, and the reads that foresee each refusal it meets.

A removal never chmods a file: it may be a hard link to a read-only cache object, which shares
its mode. It sets a directory's owner write bit where that is what refuses it. Its model
(``clear_problem``) reads the workspace through the view as the run's removal finds it once the
run's earlier writes ran: the entry it removes by ``View.lstat`` (a symlink is unlinked, never
followed); each directory's entries with their types (``View.entries``: a restore's entries
included, less each a later removal deleted, in the sorted name order the run's walk lists them
in, ``_rmtree``); whether this user can write in and search a directory
(``state_dir.View.writable``); whether a chmod gives it the write bit (``_chmod_sets_bit``, on the
stat the chmod's maker reads; never on a filesystem mounted read-only, ``View.read_only``, read
where the view resolves the path); and whether a sticky directory lets it remove an entry
(``swap_problem``). A bit the run sets belongs to the directory, whatever path reached it, and
the model keeps it so (``workspace.Foreseen.keep_write_bit``).
"""

from __future__ import annotations

import contextlib
import dataclasses
import errno
import os
import pathlib
import stat
from typing import TYPE_CHECKING, Literal

from pivot import state_dir as state_dir_mod
from pivot.storage import dir_entries, run_writes

if TYPE_CHECKING:
    from collections.abc import Callable

    from pivot.storage import workspace


def is_real_dir(path: pathlib.Path) -> bool:
    """Whether the entry at ``path`` is a directory, not a symlink to one, as ``os.lstat`` reads
    the entry itself: False where no file stands there (``state_dir.NO_FILE_ERRNO``), and any
    other error raised."""
    try:
        return stat.S_ISDIR(os.lstat(path).st_mode)
    except OSError as error:
        if error.errno not in state_dir_mod.NO_FILE_ERRNO:
            raise
        return False


def _write_bit_set(
    directory: pathlib.Path, found: os.stat_result, view: workspace.Foreseen
) -> bool:
    """Whether the owner write bit of ``directory``, whose stat is ``found``, is set, a chmod of
    the run (``view``, ``workspace.Foreseen.bit_kept``) included."""
    return bool(found.st_mode & stat.S_IWUSR) or view.bit_kept(directory)


def _chmod_sets_bit(
    directory: pathlib.Path, found: os.stat_result, view: workspace.Foreseen
) -> bool:
    """Whether a chmod that sets the owner write bit of ``directory``, whose stat is ``found``,
    where that bit is clear gives the bit: it is clear, after the run's chmods (``view``), and
    this user owns the directory, as only the owner may set it."""
    return not _write_bit_set(directory, found, view) and found.st_uid == os.geteuid()


def chmod_makes_writable(directory: pathlib.Path, view: workspace.Foreseen) -> bool:
    """Whether a chmod that follows a symlink at ``directory`` and sets its owner write bit where
    that bit is clear (``make_parent_writable``, a file checkout's) gives the bit
    (``_chmod_sets_bit``, with ``View.stat``)."""
    return _chmod_sets_bit(directory, view.stat(directory), view)


def swap_problem(path: pathlib.Path, view: state_dir_mod.View) -> OSError | None:
    """The error a rename or a removal of the entry at ``path`` meets in a sticky directory, as
    reads through ``view`` tell: the kernel lets only the entry's owner, the directory's owner or
    root rename or remove it (``EPERM``), named by ``path``. A restore's swap renames the entry
    aside (``cache._swap_in``, ``cache._rename_aside``); a removal unlinks it. None where nothing
    stands at ``path``, an entry an earlier write of the run deleted included."""
    try:
        entry = view.lstat(path)
    except FileNotFoundError:
        return None
    directory = view.stat(path.parent)
    if directory.st_mode & stat.S_ISVTX and os.geteuid() not in (
        0,
        directory.st_uid,
        entry.st_uid,
    ):
        return state_dir_mod.os_error(errno.EPERM, path)
    return None


def _make_writable_and_retry(
    func: Callable[[str], object], path: str | pathlib.Path, exc: BaseException
) -> None:
    """onexc handler for ``_rmtree``: make parent directory writable before retrying.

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
        # The walk hands os.open here when it cannot open a directory
        # (os.open(name, flags, dir_fd=...)); retrying it as func(path) omits the flags argument
        # and raises TypeError, so the real error is raised. A restore meets this removing what a
        # killed restore left where it holds a directory this user cannot read; a prediction
        # foresees it (``clear_problem``).
        raise exc
    func(os.fspath(path))


# A step of ``_rmtree``'s walk: the call to make (``os.lstat`` to walk a directory, ``os.close``
# or ``os.rmdir``), the descriptor of the directory holding the entry (None for the top), the
# entry's path as the walk names it in errors, and its name in that directory (None for the top)
type _Pending = tuple[Callable[..., object], int | None, str | pathlib.Path, str | None]


def _rmtree(top: pathlib.Path) -> None:
    """``shutil.rmtree(top, onexc=_make_writable_and_retry)`` as CPython 3.13 walks it by file
    descriptors (``shutil._rmtree_safe_fd``), but in three ways. Each directory is listed in
    sorted name order (``dir_entries.scandir_entries``), not in the filesystem's, so what a removal
    that fails partway has deleted (the walk takes the last directory it lists first) turns on
    names alone, which its model (``_rmtree_problem``) reads as the run does. Each descriptor
    still open once the walk fails is closed, the innermost first, whatever closing another
    meets, and the walk's own error propagates, where CPython hands a close error to the handler.
    No ``shutil.rmtree`` audit event is raised."""
    stack: list[_Pending] = [(os.lstat, None, top, None)]
    try:
        while stack:
            _rmtree_step(stack)
    except BaseException:
        for func, fd, _path, _name in reversed(stack):
            if func is os.close and fd is not None:
                # The walk's error is the removal's, which its model foresees; a close that
                # fails after it changes nothing on the disk
                with contextlib.suppress(OSError):
                    os.close(fd)
        raise


def _rmtree_step(stack: list[_Pending]) -> None:
    """The step of ``_rmtree`` on top of ``stack``, with each error handed to
    ``_make_writable_and_retry`` as ``shutil._rmtree_safe_fd`` hands it."""
    func, dirfd, path, name = stack.pop()
    entry = path if name is None else name
    try:
        if func is os.close:
            assert dirfd is not None, "a close step holds its descriptor"
            os.close(dirfd)
            return
        if func is os.rmdir:
            os.rmdir(entry, dir_fd=dirfd)
            return
        found = os.lstat(entry, dir_fd=dirfd)
        func = os.open
        topfd = os.open(entry, os.O_RDONLY | os.O_NONBLOCK, dir_fd=dirfd)
        func = os.path.islink
        try:
            if not os.path.samestat(found, os.fstat(topfd)):
                raise OSError("Cannot call rmtree on a symbolic link")
            stack.append((os.rmdir, dirfd, path, name))
        finally:
            stack.append((os.close, topfd, path, name))
        func = os.scandir
        for child, kind in dir_entries.scandir_entries(topfd):
            fullname = os.path.join(path, child)
            if kind == stat.S_IFDIR:
                stack.append((os.lstat, topfd, fullname, child))
                continue
            try:
                os.unlink(child, dir_fd=topfd)
            except FileNotFoundError:
                continue
            except OSError as error:
                _make_writable_and_retry(os.unlink, fullname, error)
    except FileNotFoundError as error:
        if name is None or func is os.close:
            error.filename = path
            _make_writable_and_retry(func, path, error)
    except OSError as error:
        error.filename = path
        _make_writable_and_retry(func, path, error)


def clear_path(path: pathlib.Path) -> None:
    """Remove the file, symlink or directory at ``path`` if one stands there, as ``os.lstat``
    reads the entry itself: a symlink is unlinked, whatever it names. The run's later lookups
    of modules and memo of disk reads then read the disk again, also after a removal that fails
    partway (``run_writes.noting``).

    IMPORTANT: Never chmod files before deletion - they may be hardlinks to the
    cache, and chmod would corrupt the cache's read-only permissions.
    """
    try:
        mode = os.lstat(path).st_mode
    except OSError as error:
        if error.errno in state_dir_mod.NO_FILE_ERRNO:
            return
        raise
    if not stat.S_ISDIR(mode):
        unlink(path)
        return
    with run_writes.noting([path]):
        _rmtree(path)


def unlink(path: pathlib.Path) -> None:
    """Unlink the file or symlink at ``path``, making a read-only parent writable first if that
    is what refuses it, then let the run's later lookups of modules and memo of disk reads read
    the disk again, also after an unlink that fails, whose chmod may have written
    (``run_writes.noting``). Never chmod the file: it may be a hardlink to the read-only cache.
    A directory at ``path`` is never removed: unlink fails on it."""
    with run_writes.noting([path]):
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
    view: workspace.Foreseen,
    removed: list[pathlib.Path] | None = None,
) -> OSError | None:
    """The error ``clear_path(path)`` raises, as reads through ``view``, a prediction's, tell, or
    None where it removes what stands at ``path``, or nothing stands there: the error of its
    ``lstat`` of the entry but "no such file"; for a file or a symlink, ``unlink``'s
    (``_unlink_problem``); for a directory, ``_rmtree``'s with ``_make_writable_and_retry``
    (``_rmtree_problem``). ``view`` gives the directories the run made writable before, and
    gains each the removal makes writable, at the point it does, since the run keeps that bit
    whatever the removal meets next. A filesystem mounted read-only refuses first, where the
    removal writes: for a symlink, the directory holding it (``state_dir.entry_on_read_only``,
    ``View.read_only``). Each permission is read as the restore's own checks read
    it: the write and search of a directory with ``View.writable``, its read and search with
    ``View.access``, a chmod with ``_chmod_sets_bit`` on the stat its maker reads through the
    view (``lstat`` for the rmtree handler, ``stat`` for ``make_parent_writable``) and a sticky
    directory with ``swap_problem``. What those cannot tell (a security module or a file
    attribute that refuses the removal itself, a mount point below ``path``) is the run's alone.
    ``removed``, where given, receives each entry the removal deletes before it fails, in the
    order it deletes them: each file at its unlink, each directory at its rmdir, ``path`` last
    where it all goes."""
    try:
        found = view.lstat(path)
    except OSError as error:
        return None if error.errno in state_dir_mod.NO_FILE_ERRNO else error
    if stat.S_ISDIR(found.st_mode):
        return _rmtree_problem(
            path, _Removal(state_dir_mod.entry_on_read_only(view, path), view, removed)
        )
    return unlink_problem(path, view, removed)


def unlink_problem(
    path: pathlib.Path, view: workspace.Foreseen, removed: list[pathlib.Path] | None = None
) -> OSError | None:
    """The error ``unlink(path)`` of the file or symlink at ``path`` raises, as reads through
    ``view`` tell, or None (``_unlink_problem``), with ``clear_problem``'s reads and its
    ``removed``."""
    return _unlink_problem(
        path, _Removal(state_dir_mod.entry_on_read_only(view, path), view, removed)
    )


def rename_problem(path: pathlib.Path, view: workspace.Foreseen) -> OSError | None:
    """The error a rename of the entry at ``path`` to another name in its directory meets, as
    reads tell, after ``make_parent_writable``'s retry (``cache._remove_checked``'s rename aside):
    the checks of the unlink's (``unlink_problem``), since both write the directory holding the
    entry, with each chmod they foresee kept in ``view``. What a rename alone meets (a mount
    point, a filesystem that cannot rename the entry) is the run's alone."""
    return unlink_problem(path, view)


def plain_unlink_problem(path: pathlib.Path, view: workspace.Foreseen) -> OSError | None:
    """The error ``path.unlink()`` of the entry at ``path`` meets, with no chmod
    (``lock.remove_stage_files``), as reads through ``view`` tell, or None: the kernel's
    (``_removal_errno``), a filesystem mounted read-only refusing also where nothing is there;
    nothing there, which that removal passes over; a directory there (``EISDIR``)."""
    read_only = state_dir_mod.entry_on_read_only(view, path)
    if not read_only and not view.lexists(path):
        return None
    number = _removal_errno(os.fspath(path), _Removal(read_only, view, None))
    if number is None and _is_directory(path, view):
        number = errno.EISDIR
    return None if number is None else state_dir_mod.os_error(number, path)


def _is_directory(path: pathlib.Path, view: workspace.Foreseen) -> bool:
    """Whether the entry at ``path`` is a directory, not a symlink to one, as ``View.lstat``
    reads the entry itself; False where its ``lstat`` fails."""
    try:
        return stat.S_ISDIR(view.lstat(path).st_mode)
    except OSError:
        return False


@dataclasses.dataclass(slots=True)
class _Removal:
    """What a foreseen removal (``clear_problem``) has changed so far, as the run's removal
    changes it before its next step."""

    read_only: bool
    """Whether the filesystem holding the removal is mounted read-only (``EROFS`` first)."""
    view: workspace.Foreseen
    """The workspace as the run's writes so far leave it: each directory whose owner write bit
    a chmod of the run set, the removal's included."""
    removed: list[pathlib.Path] | None
    """Where given, each entry the removal has deleted so far (``clear_problem``)."""
    left: dict[str, set[str]] = dataclasses.field(default_factory=dict[str, set[str]])
    """For each directory the removal listed, the entries still in it."""

    def make_writable(self, directory: pathlib.Path) -> None:
        """Set the owner write bit of ``directory`` where ``_make_writable_and_retry`` sets it
        (``_chmod_sets_bit``): the handler reads ``os.lstat``, so it never chmods a symlink,
        whose mode holds every bit, and its chmod that fails, of another user's directory or on
        a filesystem mounted read-only (``read_only``), it passes over."""
        if not self.read_only and _chmod_sets_bit(directory, self.view.lstat(directory), self.view):
            self.view.keep_write_bit(directory)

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
    holding it that this user cannot write in and search (``EACCES``, ``View.writable``); in a
    sticky one, an entry neither this user nor the directory's owner owns (``EPERM``,
    ``swap_problem``)."""
    if removal.read_only:
        return errno.EROFS
    entry = pathlib.Path(path)
    if not removal.view.writable(entry.parent):
        return errno.EACCES
    if swap_problem(entry, removal.view) is not None:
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
    if _write_bit_set(directory, removal.view.stat(directory), removal.view):
        return state_dir_mod.os_error(number, path)
    if not chmod_makes_writable(directory, removal.view):
        return state_dir_mod.os_error(errno.EPERM, directory)
    removal.view.keep_write_bit(directory)
    number = _removal_errno(os.fspath(path), removal)
    if number is not None:
        return state_dir_mod.os_error(number, path)
    removal.gone(path)
    return None


def _rmtree_problem(top: pathlib.Path, removal: _Removal) -> OSError | None:
    """The error ``_rmtree(top)`` raises, as reads tell, or None: its walk, which this model
    follows step by step, with what the handler's chmods change kept in ``removal``. Each
    directory is stat'd (below ``top``, which needs the search permission of the directory
    holding it) and opened (its read permission), then listed as the run lists it once its
    earlier writes ran (``View.entries`` through ``removal.view``: in sorted name order, each
    entry with its type, the listing a restore leaves less each entry a later removal deleted):
    each file and symlink in it is unlinked and each directory in it pushed; once those are
    walked, last pushed first, it is removed. Where the handler raises, that error ends the walk.
    Where a file's unlink fails even after the handler's retry, the error goes to the handler
    again as the listing's, whose retry lists the directory and passes: the walk goes on without
    the rest of that directory, whose removal then fails (``ENOTEMPTY``). Each error names a
    path as the walk holds it: ``top`` as given, the others as strings."""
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
        if path is not top and not removal.view.access(
            pathlib.Path(os.path.dirname(name)), os.X_OK
        ):
            # Its stat fails, and so does the handler's, which then raises that error
            return OSError(errno.EACCES, os.strerror(errno.EACCES), path)
        if not removal.view.access(pathlib.Path(name), os.R_OK):
            return _retried_problem("open", path, errno.EACCES, path, removal)
        stack.append((True, path))
        listed = removal.view.entries(pathlib.Path(name))
        removal.left[name] = {os.path.join(name, entry) for entry, _ in listed}
        for entry, kind in listed:
            child = os.path.join(name, entry)
            if kind == stat.S_IFDIR:
                stack.append((False, child))
                continue
            number = _removal_errno(child, removal)
            failed = (
                None
                if number is None
                else _retried_problem("unlink", child, number, entry, removal)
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
    a directory (``_Removal.make_writable``), each read through the view. It raises the error
    where it cannot stat ``path`` (the directory holding it is not searchable), where its chmod
    of ``path``, a directory whose write bit is clear, fails on a filesystem mounted read-only
    (``EROFS``), and for an open, which it never tries again; else it tries the step again,
    whose error names ``path`` as a string."""
    error = OSError(number, os.strerror(number), filename)
    name = os.fspath(path)
    parent = pathlib.Path(os.path.dirname(name))
    try:
        removal.view.lstat(parent)
    except OSError:
        return error
    removal.make_writable(parent)
    if not removal.view.access(parent, os.X_OK):
        return error
    entry = pathlib.Path(name)
    found = removal.view.lstat(entry)
    if stat.S_ISDIR(found.st_mode):
        if removal.read_only and not _write_bit_set(entry, found, removal.view):
            return error
        removal.make_writable(entry)
    match step:
        case "open":
            return error
        case "scandir":
            if removal.view.access(pathlib.Path(name), os.R_OK):
                return None
            return OSError(errno.EACCES, os.strerror(errno.EACCES), name)
        case "rmdir":
            number_again = _rmdir_errno(name, removal)
        case "unlink":
            number_again = _removal_errno(name, removal)
    return None if number_again is None else OSError(number_again, os.strerror(number_again), name)
