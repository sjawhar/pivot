"""Whole-directory cache trees under a symlink-first checkout: each member a hard link of its
cache object, or a private copy where no link may be made; the trees a commit publishes and
repairs, the modes of their directories, and the commands the docs give to delete a project that
holds one.

A commit here makes the two calls a stage commit makes (``storage/store.py:WorkspaceStore``):
``cache.publish_hashed_output`` before the naming unit, then ``cache.store_hashed_output`` inside
it with ``verify`` and a ``before_remove`` check, each given the resolved object root ``files/``.
"""

from __future__ import annotations

import errno
import functools
import os
import pathlib
import shutil
import stat
import subprocess
import time
from typing import TYPE_CHECKING, Any

import pytest

from pivot import exceptions, types
from pivot.executor import tracked_restore
from pivot.storage import cache, listing, regular_file, restore_record, workspace
from tests import helpers

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

_SYMLINK = [cache.CheckoutMode.SYMLINK]
_RUN = b"#!/bin/sh\necho run\n"
_DATA = b"data\n"
# What an edit outside Pivot leaves in the object of ``sub/f.txt`` (``_helper_change_object``)
_CHANGED = b"DATA\n"


def _helper_cache(root: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """The object root of the default cache of a project at ``root`` (``.pivot/cache/files``),
    resolved as ``WorkspaceStore`` passes it, and the project's state directory."""
    state_dir = root / ".pivot"
    return (state_dir / "cache" / "files").resolve(), state_dir


def _helper_output(root: pathlib.Path, name: str = "out") -> pathlib.Path:
    """A directory output ``root / name`` as a stage writes it: an executable ``run.sh`` and
    ``sub/f.txt``."""
    out = root / name
    (out / "sub").mkdir(parents=True)
    (out / "run.sh").write_bytes(_RUN)
    (out / "run.sh").chmod(0o755)
    (out / "sub" / "f.txt").write_bytes(_DATA)
    return out


def _helper_store_again_at_link(
    monkeypatch: pytest.MonkeyPatch, cache_object: pathlib.Path, source: pathlib.Path
) -> list[pathlib.Path]:
    """Wrap ``os.link`` so that its first call from the cache object at ``cache_object`` records
    the object and removes it, then makes the real call, which fails with ``FileNotFoundError``,
    then stores the object again from ``source`` with the executable bit it had, as a concurrent
    commit or pull of the same key does, and raises that error: the object stands again when
    the caller looks. Every other call is the real ``os.link``'s alone. Return the record."""
    real = os.link
    executable = bool(os.lstat(cache_object).st_mode & stat.S_IXUSR)
    removed = list[pathlib.Path]()

    def _remove_link_store(first: str | os.PathLike[str], *args: Any, **kwargs: Any) -> None:
        if removed or pathlib.Path(first) != cache_object:
            real(first, *args, **kwargs)
            return
        removed.append(cache_object)
        cache_object.unlink()
        try:
            real(first, *args, **kwargs)
        except FileNotFoundError:
            cache.copy_to_cache(source, cache_object, executable=executable)
            raise

    monkeypatch.setattr(os, "link", _remove_link_store)
    return removed


def _helper_store_pulled_run(scratch: pathlib.Path, cache_object: pathlib.Path) -> None:
    """Store ``run.sh``'s bytes at its object ``cache_object`` with mode 0o444, as ``pivot
    pull`` stores an object it downloads by its hash, using a file under ``scratch``."""
    pulled = scratch / "pulled"
    pulled.write_bytes(_RUN)
    cache.copy_to_cache(pulled, cache_object, executable=False)


def _helper_store(
    out: pathlib.Path,
    hashed: listing.HashedDirectory,
    cache_dir: pathlib.Path,
    state_dir: pathlib.Path,
    modes: list[cache.CheckoutMode] | None = _SYMLINK,
) -> list[pathlib.Path]:
    """``WorkspaceStore.finish_commit``'s store, with a ``before_remove`` that records each
    entry it is given to check; return those entries."""
    checked = list[pathlib.Path]()
    cache.store_hashed_output(
        out,
        hashed,
        cache_dir,
        modes,
        state_dir=state_dir,
        verify=True,
        before_remove=checked.append,
    )
    return checked


def _helper_commit(
    out: pathlib.Path,
    hashed: listing.HashedDirectory,
    cache_dir: pathlib.Path,
    state_dir: pathlib.Path,
    modes: list[cache.CheckoutMode] | None = _SYMLINK,
) -> list[pathlib.Path]:
    """Commit ``out``, whose hash is ``hashed``: publish, then ``_helper_store``."""
    cache.publish_hashed_output(out, hashed, cache_dir, modes, state_dir=state_dir)
    return _helper_store(out, hashed, cache_dir, state_dir, modes)


def _helper_store_objects(
    out: pathlib.Path,
    hashed: listing.HashedDirectory,
    cache_dir: pathlib.Path,
    state_dir: pathlib.Path,
) -> None:
    """Put ``out``'s objects and listing in the cache as a ``copy`` commit's publish does, with
    no tree, so a test reads each object before a symlink commit publishes the tree."""
    cache.publish_hashed_output(
        out, hashed, cache_dir, [cache.CheckoutMode.COPY], state_dir=state_dir
    )


def _helper_objects(
    cache_dir: pathlib.Path, hashed: listing.HashedDirectory
) -> dict[str, pathlib.Path]:
    """The cache object of each file ``hashed`` lists, by relpath, as a publish names it."""
    return {
        entry["relpath"]: cache.get_cache_path(cache_dir, entry["hash"])
        for entry in hashed["listing"]["files"]
    }


def _helper_state(path: pathlib.Path) -> tuple[int, bytes | None]:
    """The ``os.lstat`` mode of ``path``, its type included, and its bytes when it is a regular
    file."""
    mode = os.lstat(path).st_mode
    return mode, path.read_bytes() if stat.S_ISREG(mode) else None


def _helper_states(
    paths: Iterable[pathlib.Path],
) -> dict[pathlib.Path, tuple[int, bytes | None]]:
    """``_helper_state`` of each of ``paths``: for cache objects, what no tree publish and no
    tree repair may change."""
    return {path: _helper_state(path) for path in paths}


def _helper_written(out: pathlib.Path) -> dict[str, tuple[int, bytes | None]]:
    """``_helper_state`` of every entry under the directory ``out``, by relpath."""
    return {str(path.relative_to(out)): _helper_state(path) for path in out.rglob("*")}


def _helper_inode(path: pathlib.Path) -> tuple[int, int]:
    found = os.lstat(path)
    return found.st_dev, found.st_ino


def _helper_assert_copy(
    member: pathlib.Path, cache_object: pathlib.Path, *, executable: bool, content: bytes
) -> None:
    """``member`` is a private copy: a regular file with an inode of its own, not
    ``cache_object``'s, holding ``content``, with mode 0o555 or 0o444 by its listed bit."""
    found = os.lstat(member)
    assert stat.S_ISREG(found.st_mode), member
    assert (found.st_dev, found.st_ino) != _helper_inode(cache_object), (
        f"{member} is a link of {cache_object}"
    )
    assert stat.S_IMODE(found.st_mode) == (0o555 if executable else 0o444)
    assert member.read_bytes() == content


def _helper_temps(directory: pathlib.Path) -> list[str]:
    """The names of the ``.pivot_tmp_*`` entries in ``directory``. A directory that was never
    made holds none."""
    try:
        names = os.listdir(directory)
    except FileNotFoundError:
        return []
    return sorted(name for name in names if name.startswith(cache._CACHE_TEMP_PREFIX))


def _helper_tree_temps(tree: pathlib.Path) -> list[pathlib.Path]:
    """Every ``.pivot_tmp_*`` entry anywhere in ``tree``."""
    return sorted(tree.rglob(f"{cache._CACHE_TEMP_PREFIX}*"))


def _helper_remove_member(tree: pathlib.Path, relpath: str) -> None:
    member = tree / relpath
    with helpers.writable_directory(member.parent):
        member.unlink()


def _helper_change_object(cache_object: pathlib.Path) -> None:
    """Put ``_CHANGED`` in ``cache_object`` in place, as an edit outside Pivot through a
    ``hardlink`` checkout made writable does, and give the object its mode 0o444 back."""
    cache_object.chmod(0o644)
    cache_object.write_bytes(_CHANGED)
    cache_object.chmod(0o444)


def _helper_mkdir_mode(scratch: pathlib.Path) -> int:
    """The mode ``mkdir`` gives a new directory here (``0o777 & ~umask``), read from one made
    under ``scratch``."""
    probe = scratch / "mkdir-mode-probe"
    probe.mkdir()
    return stat.S_IMODE(os.lstat(probe).st_mode)


def _helper_mode(path: pathlib.Path) -> int:
    return stat.S_IMODE(os.lstat(path).st_mode)


# --- Placing one member -------------------------------------------------------------------


def test_row01_a_member_is_a_hard_link_of_its_object(tmp_path: pathlib.Path) -> None:
    """Symlink first, each object stored with its member's listed executable bit: each member
    of the tree is a hard link of its object, and each object keeps its mode and bytes."""
    cache_dir, state_dir = _helper_cache(tmp_path)
    out = _helper_output(tmp_path)
    hashed = cache.hash_directory(out, cache_dir=cache_dir, view=workspace.DISK, published=None)
    objects = _helper_objects(cache_dir, hashed)
    _helper_store_objects(out, hashed, cache_dir, state_dir)
    before = _helper_states(objects.values())

    _helper_commit(out, hashed, cache_dir, state_dir)

    tree = cache.tree_path(cache_dir, hashed["record"]["hash"])
    assert out.resolve() == tree.resolve()
    assert {relpath: _helper_inode(tree / relpath) for relpath in objects} == {
        relpath: _helper_inode(cache_object) for relpath, cache_object in objects.items()
    }
    assert _helper_states(objects.values()) == before


def test_row02_two_members_with_one_content_and_two_modes_are_a_link_and_a_copy(
    tmp_path: pathlib.Path,
) -> None:
    """Two members with the same bytes, one executable: their one object takes the bit of the
    first the listing names (``a.sh``). That member is a link of it, the other a private copy
    with mode 0o444, and the object keeps its mode."""
    cache_dir, state_dir = _helper_cache(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    (out / "a.sh").write_bytes(_RUN)
    (out / "a.sh").chmod(0o755)
    (out / "b.txt").write_bytes(_RUN)
    hashed = cache.hash_directory(out, cache_dir=cache_dir, view=workspace.DISK, published=None)
    objects = _helper_objects(cache_dir, hashed)
    assert objects["a.sh"] == objects["b.txt"]
    _helper_store_objects(out, hashed, cache_dir, state_dir)
    before = _helper_states(objects.values())
    assert _helper_mode(objects["a.sh"]) == 0o555, "the object takes a.sh's bit"

    _helper_commit(out, hashed, cache_dir, state_dir)

    tree = cache.tree_path(cache_dir, hashed["record"]["hash"])
    assert _helper_inode(tree / "a.sh") == _helper_inode(objects["a.sh"])
    _helper_assert_copy(tree / "b.txt", objects["b.txt"], executable=False, content=_RUN)
    assert _helper_states(objects.values()) == before


def test_row03_an_executable_member_of_a_0o444_object_is_a_0o555_copy(
    tmp_path: pathlib.Path,
) -> None:
    """An executable member whose object is stored 0o444, as an object ``pivot pull``
    downloads by its hash is: the member is a 0o555 private copy, and the object stays 0o444."""
    cache_dir, state_dir = _helper_cache(tmp_path)
    out = _helper_output(tmp_path)
    hashed = cache.hash_directory(out, cache_dir=cache_dir, view=workspace.DISK, published=None)
    objects = _helper_objects(cache_dir, hashed)
    _helper_store_pulled_run(tmp_path, objects["run.sh"])
    _helper_store_objects(out, hashed, cache_dir, state_dir)
    before = _helper_states(objects.values())
    assert _helper_mode(objects["run.sh"]) == 0o444

    _helper_commit(out, hashed, cache_dir, state_dir)

    tree = cache.tree_path(cache_dir, hashed["record"]["hash"])
    _helper_assert_copy(tree / "run.sh", objects["run.sh"], executable=True, content=_RUN)
    assert _helper_states(objects.values()) == before


def _helper_assert_a_refused_link_copies(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, link_errno: int
) -> None:
    """Commit an output with every link to ``sub/f.txt``'s object refused with ``link_errno``:
    the commit links the output to its tree, that member is a private copy, and each object
    keeps its mode and bytes."""
    cache_dir, state_dir = _helper_cache(tmp_path)
    out = _helper_output(tmp_path)
    hashed = cache.hash_directory(out, cache_dir=cache_dir, view=workspace.DISK, published=None)
    objects = _helper_objects(cache_dir, hashed)
    _helper_store_objects(out, hashed, cache_dir, state_dir)
    before = _helper_states(objects.values())
    helpers.refuse_links_to(monkeypatch, objects["sub/f.txt"], link_errno)

    _helper_commit(out, hashed, cache_dir, state_dir)

    tree = cache.tree_path(cache_dir, hashed["record"]["hash"])
    assert out.resolve() == tree.resolve()
    _helper_assert_copy(
        tree / "sub" / "f.txt", objects["sub/f.txt"], executable=False, content=_DATA
    )
    assert _helper_states(objects.values()) == before


def test_row04_a_link_refused_across_devices_makes_a_copy(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A link to one object refused with EXDEV makes that member a private copy, and the
    commit completes."""
    _helper_assert_a_refused_link_copies(tmp_path, monkeypatch, errno.EXDEV)


@pytest.mark.parametrize("link_errno", sorted(cache._NO_HARDLINK_ERRNO), ids=errno.errorcode.get)
def test_row05_a_link_the_filesystem_cannot_make_makes_a_copy(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, link_errno: int
) -> None:
    """A link to one object refused with each errno of a filesystem that makes no hard link
    there (``cache._NO_HARDLINK_ERRNO``) makes that member a private copy."""
    _helper_assert_a_refused_link_copies(tmp_path, monkeypatch, link_errno)


def test_row06_an_object_one_link_below_the_limit_is_linked(tmp_path: pathlib.Path) -> None:
    """An object with one link fewer than its filesystem allows (64,999 on ext4): its member
    is a link of it."""
    cache_dir, state_dir = _helper_cache(tmp_path)
    out = _helper_output(tmp_path)
    hashed = cache.hash_directory(out, cache_dir=cache_dir, view=workspace.DISK, published=None)
    objects = _helper_objects(cache_dir, hashed)
    _helper_store_objects(out, hashed, cache_dir, state_dir)
    links = tmp_path / "links"
    helpers.fill_hard_links(objects["sub/f.txt"], links)
    (links / "0").unlink()
    before = _helper_states(objects.values())

    _helper_commit(out, hashed, cache_dir, state_dir)

    tree = cache.tree_path(cache_dir, hashed["record"]["hash"])
    assert _helper_inode(tree / "sub" / "f.txt") == _helper_inode(objects["sub/f.txt"])
    assert _helper_states(objects.values()) == before


def test_row07_an_object_at_the_link_limit_is_copied(tmp_path: pathlib.Path) -> None:
    """An object with as many links as its filesystem allows (EMLINK): its member is a private
    copy."""
    cache_dir, state_dir = _helper_cache(tmp_path)
    out = _helper_output(tmp_path)
    hashed = cache.hash_directory(out, cache_dir=cache_dir, view=workspace.DISK, published=None)
    objects = _helper_objects(cache_dir, hashed)
    _helper_store_objects(out, hashed, cache_dir, state_dir)
    helpers.fill_hard_links(objects["sub/f.txt"], tmp_path / "links")
    before = _helper_states(objects.values())

    _helper_commit(out, hashed, cache_dir, state_dir)

    tree = cache.tree_path(cache_dir, hashed["record"]["hash"])
    _helper_assert_copy(
        tree / "sub" / "f.txt", objects["sub/f.txt"], executable=False, content=_DATA
    )
    assert _helper_states(objects.values()) == before


def test_row09_an_object_removed_before_its_link_is_copied_from_the_output(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An object removed between its lookup and its link (a collection), so the link fails
    with ENOENT: the member is a private copy of the output's file."""
    cache_dir, state_dir = _helper_cache(tmp_path)
    out = _helper_output(tmp_path)
    hashed = cache.hash_directory(out, cache_dir=cache_dir, view=workspace.DISK, published=None)
    objects = _helper_objects(cache_dir, hashed)
    _helper_store_objects(out, hashed, cache_dir, state_dir)
    before = _helper_states(objects.values())
    helpers.remove_before(monkeypatch, os, "link", objects["sub/f.txt"])

    _helper_commit(out, hashed, cache_dir, state_dir)

    tree = cache.tree_path(cache_dir, hashed["record"]["hash"])
    assert out.resolve() == tree.resolve()
    _helper_assert_copy(
        tree / "sub" / "f.txt", objects["sub/f.txt"], executable=False, content=_DATA
    )
    assert _helper_states(objects.values()) == before


def test_row09_an_object_removed_before_it_is_read_is_copied_from_the_output(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An object removed between its lookup and the read that checks its bytes (a collection),
    so the read raises ``FileNotFoundError``: the member is a private copy of the output's
    file, and the commit completes."""
    cache_dir, state_dir = _helper_cache(tmp_path)
    out = _helper_output(tmp_path)
    hashed = cache.hash_directory(out, cache_dir=cache_dir, view=workspace.DISK, published=None)
    objects = _helper_objects(cache_dir, hashed)
    _helper_store_objects(out, hashed, cache_dir, state_dir)
    removed = helpers.remove_before(monkeypatch, cache, "hash_file", objects["sub/f.txt"])

    _helper_commit(out, hashed, cache_dir, state_dir)

    tree = cache.tree_path(cache_dir, hashed["record"]["hash"])
    assert out.resolve() == tree.resolve()
    _helper_assert_copy(
        tree / "sub" / "f.txt", objects["sub/f.txt"], executable=False, content=_DATA
    )
    assert removed == [objects["sub/f.txt"]]


def test_row09_an_object_removed_before_it_is_copied_is_copied_from_the_output(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An executable member whose object is stored 0o444, as ``pivot pull`` stores it, so the
    member is copied from the object, and the object removed between its lstat and that copy (a
    collection), so the copy raises ``FileNotFoundError``: the member is a private copy of the
    output's file, and the commit completes."""
    cache_dir, state_dir = _helper_cache(tmp_path)
    out = _helper_output(tmp_path)
    hashed = cache.hash_directory(out, cache_dir=cache_dir, view=workspace.DISK, published=None)
    objects = _helper_objects(cache_dir, hashed)
    _helper_store_pulled_run(tmp_path, objects["run.sh"])
    _helper_store_objects(out, hashed, cache_dir, state_dir)
    assert _helper_mode(objects["run.sh"]) == 0o444
    removed = helpers.remove_before(
        monkeypatch, regular_file, "copy_regular_file", objects["run.sh"]
    )

    _helper_commit(out, hashed, cache_dir, state_dir)

    tree = cache.tree_path(cache_dir, hashed["record"]["hash"])
    assert out.resolve() == tree.resolve()
    _helper_assert_copy(tree / "run.sh", objects["run.sh"], executable=True, content=_RUN)
    assert removed == [objects["run.sh"]]


def test_row09_an_object_removed_at_its_link_and_stored_again_is_copied_from_the_output(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An object removed between its lookup and its link (a collection), so the link fails with
    ENOENT, and stored again with the same bytes and mode before the failure is judged (a
    concurrent commit or pull of the same key): the member is a private copy of the output's
    file, the commit completes, and the object stored again is left as it is."""
    cache_dir, state_dir = _helper_cache(tmp_path)
    out = _helper_output(tmp_path)
    hashed = cache.hash_directory(out, cache_dir=cache_dir, view=workspace.DISK, published=None)
    objects = _helper_objects(cache_dir, hashed)
    _helper_store_objects(out, hashed, cache_dir, state_dir)
    before = _helper_states(objects.values())
    removed = _helper_store_again_at_link(monkeypatch, objects["sub/f.txt"], out / "sub" / "f.txt")

    _helper_commit(out, hashed, cache_dir, state_dir)

    tree = cache.tree_path(cache_dir, hashed["record"]["hash"])
    assert out.resolve() == tree.resolve()
    _helper_assert_copy(
        tree / "sub" / "f.txt", objects["sub/f.txt"], executable=False, content=_DATA
    )
    assert removed == [objects["sub/f.txt"]]
    assert _helper_states(objects.values()) == before


@pytest.mark.parametrize("object_stands", [True, False], ids=["object", "no-object"])
def test_place_tree_member_raises_where_the_targets_directory_is_gone(
    tmp_path: pathlib.Path, object_stands: bool
) -> None:
    """``target``'s directory is missing (its tree's build removed under it), and the member's
    object is a 0o444 regular file holding its key's bytes, or is removed too:
    ``FileNotFoundError`` is raised, the link's own, naming the object and ``target``, where
    the object stands, and the copy's from the source, naming ``target``, where it does not;
    nothing is made or changed, ``target``'s directory included."""
    cache_dir, _ = _helper_cache(tmp_path)
    source = tmp_path / "f.txt"
    source.write_bytes(_DATA)
    cache_object = cache.get_cache_path(cache_dir, cache.hash_file(source)[0])
    cache.copy_to_cache(source, cache_object, executable=False)
    assert _helper_mode(cache_object) == 0o444
    if not object_stands:
        cache_object.unlink()
    target = tmp_path / "tree" / "sub" / "f.txt"
    before = _helper_states(tmp_path.rglob("*"))

    with pytest.raises(FileNotFoundError) as raised:
        cache._place_tree_member(target, cache_object, executable=False, source=source)

    named = (str(cache_object), str(target)) if object_stands else (str(target), None)
    assert (raised.value.filename, raised.value.filename2) == named
    assert _helper_states(tmp_path.rglob("*")) == before


@pytest.mark.parametrize(
    "link_errno",
    [errno.EACCES, errno.EIO, errno.ENOSPC, errno.EDQUOT, errno.EROFS],
    ids=errno.errorcode.get,
)
def test_row10_any_other_link_error_fails_the_commit_and_leaves_no_tree(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, link_errno: int
) -> None:
    """A link to one object refused with an errno that makes no copy: the error leaves the
    commit, no tree is published, no temporary entry is left beside its name, and the output
    stays as the stage wrote it."""
    cache_dir, state_dir = _helper_cache(tmp_path)
    out = _helper_output(tmp_path)
    hashed = cache.hash_directory(out, cache_dir=cache_dir, view=workspace.DISK, published=None)
    objects = _helper_objects(cache_dir, hashed)
    _helper_store_objects(out, hashed, cache_dir, state_dir)
    before = _helper_states(objects.values())
    written = _helper_written(out)
    helpers.refuse_links_to(monkeypatch, objects["sub/f.txt"], link_errno)

    with pytest.raises(OSError) as raised:
        _helper_commit(out, hashed, cache_dir, state_dir)

    assert raised.value.errno == link_errno
    tree = cache.tree_path(cache_dir, hashed["record"]["hash"])
    assert not os.path.lexists(tree)
    assert _helper_temps(tree.parent) == []
    assert not out.is_symlink()
    assert _helper_written(out) == written
    assert _helper_states(objects.values()) == before


def test_an_object_gone_between_a_repairs_check_and_its_link_fails_the_commit(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A commit's repair finds a missing member's object, which is then removed before its link
    (a collection), and the repair has no file to copy instead: ``FileNotFoundError`` leaves
    the commit, the tree stays unmarked, and no temporary entry is left in it."""
    cache_dir, state_dir = _helper_cache(tmp_path)
    first = _helper_output(tmp_path, "first")
    hashed = cache.hash_directory(first, cache_dir=cache_dir, view=workspace.DISK, published=None)
    _helper_commit(first, hashed, cache_dir, state_dir)
    tree = cache.tree_path(cache_dir, hashed["record"]["hash"])
    objects = _helper_objects(cache_dir, hashed)
    cache._tree_layout_marker(tree).unlink()
    _helper_remove_member(tree, "sub/f.txt")
    second = _helper_output(tmp_path, "second")
    second_hashed = cache.hash_directory(
        second, cache_dir=cache_dir, view=workspace.DISK, published=None
    )
    kept = [objects["run.sh"]]
    before = _helper_states(kept)
    helpers.remove_before(monkeypatch, os, "link", objects["sub/f.txt"])

    with pytest.raises(FileNotFoundError):
        _helper_commit(second, second_hashed, cache_dir, state_dir)

    assert not cache._tree_layout_marker(tree).exists()
    assert _helper_tree_temps(tree) == []
    assert _helper_states(kept) == before


def test_a_member_copy_that_fails_leaves_no_tree(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Once the walk has checked the output, its file ``sub/f.txt`` is replaced by a FIFO and
    the object the publish stored for it is removed, so the member must be copied from the
    output and the copy fails: ``exceptions.NotAFileError`` leaves the commit, no tree is
    published, and no temporary entry is left beside its name."""
    cache_dir, state_dir = _helper_cache(tmp_path)
    out = _helper_output(tmp_path)
    hashed = cache.hash_directory(out, cache_dir=cache_dir, view=workspace.DISK, published=None)
    objects = _helper_objects(cache_dir, hashed)
    member = out / "sub" / "f.txt"
    walk = cache._refuse_unstored_special_files

    def _walk_then_swap(path: pathlib.Path) -> None:
        walk(path)
        objects["sub/f.txt"].unlink()
        member.unlink()
        helpers.occupy(member, "fifo")

    monkeypatch.setattr(cache, "_refuse_unstored_special_files", _walk_then_swap)

    with pytest.raises(exceptions.NotAFileError) as raised:
        helpers.call_without_waiting(
            lambda: _helper_commit(out, hashed, cache_dir, state_dir),
            lambda: helpers.free_fifo(member),
            timeout=10,
        )

    assert str(raised.value) == f"Is a FIFO, not a regular file: {member}"
    tree = cache.tree_path(cache_dir, hashed["record"]["hash"])
    assert not os.path.lexists(tree)
    assert _helper_temps(tree.parent) == []


def test_place_tree_member_raises_an_object_stat_error_other_than_enoent(
    tmp_path: pathlib.Path,
) -> None:
    """The object's prefix is a regular file, so its ``os.lstat`` fails with ENOTDIR, not
    ENOENT: the error is raised, nothing is made at the target, and nothing is copied from the
    source in its place."""
    prefix = tmp_path / "files" / "ab"
    prefix.parent.mkdir()
    prefix.write_bytes(b"a regular file where a prefix directory belongs\n")
    source = tmp_path / "f.txt"
    source.write_bytes(_DATA)
    target = tmp_path / "tree" / "f.txt"
    target.parent.mkdir()
    before = _helper_state(prefix)

    with pytest.raises(NotADirectoryError):
        cache._place_tree_member(target, prefix / "cdef0123456789", executable=False, source=source)

    assert not os.path.lexists(target)
    assert _helper_state(prefix) == before


def test_an_object_that_is_a_fifo_fails_the_publish_and_names_it(
    tmp_path: pathlib.Path,
) -> None:
    """A FIFO at an object's path: ``exceptions.CacheError`` names the object and "a FIFO",
    the commit fails, no tree is published, and the FIFO stays."""
    cache_dir, state_dir = _helper_cache(tmp_path)
    out = _helper_output(tmp_path)
    hashed = cache.hash_directory(out, cache_dir=cache_dir, view=workspace.DISK, published=None)
    objects = _helper_objects(cache_dir, hashed)
    fifo = objects["sub/f.txt"]
    fifo.parent.mkdir(parents=True)
    helpers.occupy(fifo, "fifo")
    _helper_store_objects(out, hashed, cache_dir, state_dir)
    before = _helper_states(objects.values())

    with pytest.raises(exceptions.CacheError) as raised:
        helpers.call_without_waiting(
            lambda: _helper_commit(out, hashed, cache_dir, state_dir),
            lambda: helpers.free_fifo(fifo),
            timeout=10,
        )

    assert str(fifo) in str(raised.value)
    assert "a FIFO" in str(raised.value)
    assert not os.path.lexists(cache.tree_path(cache_dir, hashed["record"]["hash"]))
    assert _helper_states(objects.values()) == before, "the FIFO stays"


def test_an_object_that_is_a_symlink_fails_the_publish_and_links_nothing(
    tmp_path: pathlib.Path,
) -> None:
    """A symbolic link at an object's path, to a regular file outside the cache holding the
    member's bytes with its listed mode: ``exceptions.CacheError`` names the object and "a
    symbolic link", no tree is published, and the link's target gains no link and keeps its
    mode and bytes."""
    cache_dir, state_dir = _helper_cache(tmp_path)
    out = _helper_output(tmp_path)
    hashed = cache.hash_directory(out, cache_dir=cache_dir, view=workspace.DISK, published=None)
    objects = _helper_objects(cache_dir, hashed)
    outside = tmp_path / "outside.txt"
    outside.write_bytes(_DATA)
    outside.chmod(0o444)
    link = objects["sub/f.txt"]
    link.parent.mkdir(parents=True)
    link.symlink_to(outside)
    _helper_store_objects(out, hashed, cache_dir, state_dir)
    before = _helper_states([*objects.values(), outside])

    with pytest.raises(exceptions.CacheError) as raised:
        _helper_commit(out, hashed, cache_dir, state_dir)

    assert str(link) in str(raised.value)
    assert "a symbolic link" in str(raised.value)
    assert not os.path.lexists(cache.tree_path(cache_dir, hashed["record"]["hash"]))
    assert os.lstat(outside).st_nlink == 1
    assert os.readlink(link) == str(outside)
    assert _helper_states([*objects.values(), outside]) == before


def test_an_object_that_is_a_directory_fails_the_publish(tmp_path: pathlib.Path) -> None:
    """A directory at an object's path: ``exceptions.CacheError`` names the object and "a
    directory", and no tree is published."""
    cache_dir, state_dir = _helper_cache(tmp_path)
    out = _helper_output(tmp_path)
    hashed = cache.hash_directory(out, cache_dir=cache_dir, view=workspace.DISK, published=None)
    objects = _helper_objects(cache_dir, hashed)
    objects["sub/f.txt"].mkdir(parents=True)
    _helper_store_objects(out, hashed, cache_dir, state_dir)
    before = _helper_states(objects.values())

    with pytest.raises(exceptions.CacheError) as raised:
        _helper_commit(out, hashed, cache_dir, state_dir)

    assert str(objects["sub/f.txt"]) in str(raised.value)
    assert "a directory" in str(raised.value)
    assert not os.path.lexists(cache.tree_path(cache_dir, hashed["record"]["hash"]))
    assert _helper_states(objects.values()) == before


# --- Publishing a tree ----------------------------------------------------------------------


def test_row11_hardlink_first_publishes_no_tree(tmp_path: pathlib.Path) -> None:
    """The default order (``hardlink, symlink, copy``) publishes no tree: each file of the
    output becomes a hard link of its object."""
    cache_dir, state_dir = _helper_cache(tmp_path)
    out = _helper_output(tmp_path)
    hashed = cache.hash_directory(out, cache_dir=cache_dir, view=workspace.DISK, published=None)
    objects = _helper_objects(cache_dir, hashed)

    _helper_commit(out, hashed, cache_dir, state_dir, modes=None)

    assert not os.path.lexists(cache.tree_root(cache_dir))
    assert {relpath: _helper_inode(out / relpath) for relpath in objects} == {
        relpath: _helper_inode(cache_object) for relpath, cache_object in objects.items()
    }


def test_row12_copy_alone_publishes_no_tree(tmp_path: pathlib.Path) -> None:
    """``copy`` alone publishes no tree, and the output stays a directory."""
    cache_dir, state_dir = _helper_cache(tmp_path)
    out = _helper_output(tmp_path)
    hashed = cache.hash_directory(out, cache_dir=cache_dir, view=workspace.DISK, published=None)

    _helper_commit(out, hashed, cache_dir, state_dir, modes=[cache.CheckoutMode.COPY])

    assert not os.path.lexists(cache.tree_root(cache_dir))
    assert stat.S_ISDIR(os.lstat(out).st_mode)


def test_row13_an_empty_output_has_an_empty_0o555_tree(tmp_path: pathlib.Path) -> None:
    """An empty output's tree is an empty directory with mode 0o555."""
    cache_dir, state_dir = _helper_cache(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    hashed = cache.hash_directory(out, cache_dir=cache_dir, view=workspace.DISK, published=None)

    _helper_commit(out, hashed, cache_dir, state_dir)

    tree = cache.tree_path(cache_dir, hashed["record"]["hash"])
    assert out.resolve() == tree.resolve()
    assert os.listdir(tree) == []
    assert _helper_mode(tree) == 0o555


def test_row14_a_tree_holds_the_listings_empty_subdirectories(tmp_path: pathlib.Path) -> None:
    """A listing with nested empty subdirectories: the tree holds each of them."""
    cache_dir, state_dir = _helper_cache(tmp_path)
    out = tmp_path / "out"
    (out / "a" / "b" / "c").mkdir(parents=True)
    (out / "d").mkdir()
    (out / "f.txt").write_bytes(_DATA)
    hashed = cache.hash_directory(out, cache_dir=cache_dir, view=workspace.DISK, published=None)
    assert sorted(hashed["listing"]["empty_dirs"]) == ["a/b/c", "d"]

    _helper_commit(out, hashed, cache_dir, state_dir)

    tree = cache.tree_path(cache_dir, hashed["record"]["hash"])
    found = {
        str(path.relative_to(tree))
        for path in tree.rglob("*")
        if stat.S_ISDIR(os.lstat(path).st_mode)
    }
    assert found == {"a", "a/b", "a/b/c", "d"}


def test_row19_the_tree_root_is_0o555_after_a_publish_and_after_a_repair(
    tmp_path: pathlib.Path,
) -> None:
    """The tree root has mode 0o555 once a commit publishes it, and again once a later commit
    repairs it."""
    cache_dir, state_dir = _helper_cache(tmp_path)
    first = _helper_output(tmp_path, "first")
    hashed = cache.hash_directory(first, cache_dir=cache_dir, view=workspace.DISK, published=None)
    _helper_commit(first, hashed, cache_dir, state_dir)
    tree = cache.tree_path(cache_dir, hashed["record"]["hash"])
    assert _helper_mode(tree) == 0o555
    cache._tree_layout_marker(tree).unlink()
    _helper_remove_member(tree, "run.sh")
    second = _helper_output(tmp_path, "second")

    _helper_commit(
        second,
        cache.hash_directory(second, cache_dir=cache_dir, view=workspace.DISK, published=None),
        cache_dir,
        state_dir,
    )

    assert (tree / "run.sh").read_bytes() == _RUN
    assert cache._tree_layout_marker(tree).exists()
    assert _helper_mode(tree) == 0o555


def test_a_socket_in_a_symlink_output_fails_the_commit_and_stays(tmp_path: pathlib.Path) -> None:
    """A socket in a symlink-first output, which its listing leaves out, and no tree yet: the
    commit fails with ``exceptions.NotAFileError`` naming the socket, the socket stays, and no
    tree is published."""
    cache_dir, state_dir = _helper_cache(tmp_path)
    out = _helper_output(tmp_path)
    sock = out / "sock"
    helpers.occupy(sock, "socket")
    hashed = cache.hash_directory(out, cache_dir=cache_dir, view=workspace.DISK, published=None)
    assert sorted(_helper_objects(cache_dir, hashed)) == ["run.sh", "sub/f.txt"]

    with pytest.raises(exceptions.NotAFileError) as raised:
        _helper_commit(out, hashed, cache_dir, state_dir)

    assert str(raised.value) == f"Is a socket, not a regular file: {sock}"
    assert stat.S_ISSOCK(os.lstat(sock).st_mode), "the socket stays"
    assert not os.path.lexists(cache.tree_path(cache_dir, hashed["record"]["hash"]))


def test_a_fifo_in_an_output_whose_tree_exists_fails_the_commit_and_stays(
    tmp_path: pathlib.Path,
) -> None:
    """A FIFO in a symlink-first output whose tree an earlier commit of the same files
    published: the commit fails with ``exceptions.NotAFileError`` naming the FIFO, and the FIFO
    and the output stay."""
    cache_dir, state_dir = _helper_cache(tmp_path)
    first = _helper_output(tmp_path, "first")
    hashed = cache.hash_directory(first, cache_dir=cache_dir, view=workspace.DISK, published=None)
    _helper_commit(first, hashed, cache_dir, state_dir)
    second = _helper_output(tmp_path, "second")
    fifo = second / "pipe"
    helpers.occupy(fifo, "fifo")
    second_hashed = cache.hash_directory(
        second, cache_dir=cache_dir, view=workspace.DISK, published=None
    )
    assert second_hashed["record"] == hashed["record"], "the listing leaves the FIFO out"

    with pytest.raises(exceptions.NotAFileError) as raised:
        helpers.call_without_waiting(
            lambda: _helper_commit(second, second_hashed, cache_dir, state_dir),
            lambda: helpers.free_fifo(fifo),
            timeout=10,
        )

    assert str(raised.value) == f"Is a FIFO, not a regular file: {fifo}"
    assert stat.S_ISFIFO(os.lstat(fifo).st_mode), "the FIFO stays"
    assert stat.S_ISDIR(os.lstat(second).st_mode), "the output stays"


def test_publish_refuses_a_listing_path_that_leaves_the_tree(tmp_path: pathlib.Path) -> None:
    """A listing whose relpath ``../x`` leaves the tree, naming an object that is in the cache:
    ``exceptions.SecurityValidationError``, nothing is written beside the tree's name, and no
    tree is published."""
    cache_dir, state_dir = _helper_cache(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    (out / "a.txt").write_bytes(_DATA)
    hashed = cache.hash_directory(out, cache_dir=cache_dir, view=workspace.DISK, published=None)
    (entry,) = hashed["listing"]["files"]
    hashed["listing"]["files"].append(
        types.DirManifestEntry(relpath="../x", hash=entry["hash"], size=entry["size"], isexec=False)
    )
    tree = cache.tree_path(cache_dir, hashed["record"]["hash"])

    with pytest.raises(exceptions.SecurityValidationError):
        _helper_commit(out, hashed, cache_dir, state_dir)

    assert not os.path.lexists(tree.parent / "x")
    assert not os.path.lexists(tree)


def test_an_output_gone_before_its_tree_is_built_fails_the_commit(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The output is removed once its objects are stored and before its tree is built:
    ``FileNotFoundError`` leaves the commit, no tree is published, and no temporary entry is
    left beside its name."""
    cache_dir, state_dir = _helper_cache(tmp_path)
    out = _helper_output(tmp_path)
    hashed = cache.hash_directory(out, cache_dir=cache_dir, view=workspace.DISK, published=None)
    publish_tree = cache._publish_tree

    def _remove_output_then_publish(path: pathlib.Path, *args: Any, **kwargs: Any) -> None:
        shutil.rmtree(path)
        publish_tree(path, *args, **kwargs)

    monkeypatch.setattr(cache, "_publish_tree", _remove_output_then_publish)

    with pytest.raises(FileNotFoundError):
        _helper_commit(out, hashed, cache_dir, state_dir)

    tree = cache.tree_path(cache_dir, hashed["record"]["hash"])
    assert not os.path.lexists(tree)
    assert _helper_temps(tree.parent) == []


@pytest.mark.parametrize(
    "earlier_commits",
    [pytest.param(0, id="published_by_this_commit"), pytest.param(1, id="published_earlier")],
)
def test_an_output_gone_after_its_tree_exists_is_linked_to_the_tree(
    tmp_path: pathlib.Path, earlier_commits: int
) -> None:
    """The output is gone when the store runs, and its tree exists, published by this commit's
    publish or by an earlier commit of the same files: the commit links the tree at the
    output's path, with nothing there to check."""
    cache_dir, state_dir = _helper_cache(tmp_path)
    for i in range(earlier_commits):
        earlier = _helper_output(tmp_path, f"earlier{i}")
        _helper_commit(
            earlier,
            cache.hash_directory(earlier, cache_dir=cache_dir, view=workspace.DISK, published=None),
            cache_dir,
            state_dir,
        )
    out = _helper_output(tmp_path)
    hashed = cache.hash_directory(out, cache_dir=cache_dir, view=workspace.DISK, published=None)
    cache.publish_hashed_output(out, hashed, cache_dir, _SYMLINK, state_dir=state_dir)
    tree = cache.tree_path(cache_dir, hashed["record"]["hash"])
    assert stat.S_ISDIR(os.lstat(tree).st_mode)
    shutil.rmtree(out)

    checked = _helper_store(out, hashed, cache_dir, state_dir)

    assert checked == []
    assert out.is_symlink()
    assert out.resolve() == tree.resolve()


def _helper_put_file(path: pathlib.Path, elsewhere: pathlib.Path) -> None:
    """A regular file at ``path``, mode 0o600."""
    path.write_bytes(b"changed\n")
    path.chmod(0o600)


def _helper_put_fifo(path: pathlib.Path, elsewhere: pathlib.Path) -> None:
    helpers.occupy(path, "fifo")


def _helper_put_dir_symlink(path: pathlib.Path, elsewhere: pathlib.Path) -> None:
    """A symbolic link at ``path`` to the directory ``elsewhere``."""
    path.symlink_to(elsewhere, target_is_directory=True)


def _helper_put_dangling_symlink(path: pathlib.Path, elsewhere: pathlib.Path) -> None:
    helpers.occupy(path, "dangling_symlink")


@pytest.mark.parametrize(
    "put",
    [
        pytest.param(_helper_put_file, id="file"),
        pytest.param(_helper_put_fifo, id="fifo"),
        pytest.param(_helper_put_dir_symlink, id="dir_symlink"),
        pytest.param(_helper_put_dangling_symlink, id="dangling_symlink"),
    ],
)
def test_a_file_or_a_link_at_the_output_path_is_replaced_by_the_existing_tree(
    tmp_path: pathlib.Path, put: Callable[[pathlib.Path, pathlib.Path], None]
) -> None:
    """A regular file, a FIFO, or a symbolic link (to a directory that holds a FIFO, or to
    nothing) stands at the output's path when the store runs, and the output's tree exists:
    ``before_remove`` checks that entry, the entry is removed, and the commit links the tree
    there. The FIFO in the directory a link names stays."""
    cache_dir, state_dir = _helper_cache(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    pipe = elsewhere / "pipe"
    helpers.occupy(pipe, "fifo")
    out = _helper_output(tmp_path)
    hashed = cache.hash_directory(out, cache_dir=cache_dir, view=workspace.DISK, published=None)
    cache.publish_hashed_output(out, hashed, cache_dir, _SYMLINK, state_dir=state_dir)
    tree = cache.tree_path(cache_dir, hashed["record"]["hash"])
    shutil.rmtree(out)
    put(out, elsewhere)

    checked = helpers.call_without_waiting(
        lambda: _helper_store(out, hashed, cache_dir, state_dir),
        lambda: helpers.free_fifo(out),
        timeout=10,
    )

    assert checked == [out]
    assert out.is_symlink()
    assert out.resolve() == tree.resolve()
    assert stat.S_ISFIFO(os.lstat(pipe).st_mode), "the FIFO elsewhere stays"


# --- The modes of a tree's directories ------------------------------------------------------


def test_tree_directories_below_the_root_take_the_outputs_modes(tmp_path: pathlib.Path) -> None:
    """Output subdirectories at 0o700 and, inside it, 0o750: the tree's subdirectories have the
    same modes, and its root 0o555."""
    cache_dir, state_dir = _helper_cache(tmp_path)
    out = tmp_path / "out"
    (out / "a" / "b").mkdir(parents=True)
    (out / "a" / "b" / "f.txt").write_bytes(_DATA)
    (out / "a" / "b").chmod(0o750)
    (out / "a").chmod(0o700)
    hashed = cache.hash_directory(out, cache_dir=cache_dir, view=workspace.DISK, published=None)

    _helper_commit(out, hashed, cache_dir, state_dir)

    tree = cache.tree_path(cache_dir, hashed["record"]["hash"])
    assert {relpath: _helper_mode(tree / relpath) for relpath in ("", "a", "a/b")} == {
        "": 0o555,
        "a": 0o700,
        "a/b": 0o750,
    }


def test_a_tree_directory_the_output_no_longer_has_keeps_the_mkdir_mode(
    tmp_path: pathlib.Path,
) -> None:
    """An output subdirectory removed after the hash and before the publish, its member's
    object present: that tree directory has the mode ``mkdir`` gives, and each member is a
    link of its object."""
    cache_dir, state_dir = _helper_cache(tmp_path)
    out = _helper_output(tmp_path)
    (out / "sub").chmod(0o700)
    hashed = cache.hash_directory(out, cache_dir=cache_dir, view=workspace.DISK, published=None)
    objects = _helper_objects(cache_dir, hashed)
    _helper_store_objects(out, hashed, cache_dir, state_dir)
    shutil.rmtree(out / "sub")

    _helper_commit(out, hashed, cache_dir, state_dir)

    tree = cache.tree_path(cache_dir, hashed["record"]["hash"])
    assert _helper_mode(tree / "sub") == _helper_mkdir_mode(tmp_path)
    assert {relpath: _helper_inode(tree / relpath) for relpath in objects} == {
        relpath: _helper_inode(cache_object) for relpath, cache_object in objects.items()
    }


@pytest.mark.skipif(os.geteuid() == 0, reason="root searches a directory at mode 0o600")
def test_an_output_directory_that_cannot_be_read_fails_the_publish(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Once the walk has checked the output, its subdirectory ``a`` loses its search bit, so
    the mode of ``a/b`` cannot be read (``EACCES``); every object is in the cache, so the build
    reads nothing else of the output: ``PermissionError`` leaves the commit, no tree is
    published, and no temporary entry is left beside its name."""
    cache_dir, state_dir = _helper_cache(tmp_path)
    out = tmp_path / "out"
    (out / "a" / "b").mkdir(parents=True)
    (out / "a" / "b" / "f.txt").write_bytes(_DATA)
    hashed = cache.hash_directory(out, cache_dir=cache_dir, view=workspace.DISK, published=None)
    walk = cache._refuse_unstored_special_files

    def _walk_then_lock(path: pathlib.Path) -> None:
        walk(path)
        (out / "a").chmod(0o600)

    monkeypatch.setattr(cache, "_refuse_unstored_special_files", _walk_then_lock)

    with pytest.raises(PermissionError):
        _helper_commit(out, hashed, cache_dir, state_dir)

    tree = cache.tree_path(cache_dir, hashed["record"]["hash"])
    assert not os.path.lexists(tree)
    assert _helper_temps(tree.parent) == []


def test_directories_a_repair_makes_keep_the_mkdir_mode(tmp_path: pathlib.Path) -> None:
    """A commit's repair makes a missing empty directory and the missing parent of a missing
    member: each has the mode ``mkdir`` gives, and the root is 0o555 again."""
    cache_dir, state_dir = _helper_cache(tmp_path)
    outputs = [_helper_output(tmp_path, "first"), _helper_output(tmp_path, "second")]
    for output in outputs:
        (output / "empty").mkdir()
        (output / "empty").chmod(0o700)
        (output / "sub").chmod(0o700)
    first, second = outputs
    hashed = cache.hash_directory(first, cache_dir=cache_dir, view=workspace.DISK, published=None)
    _helper_commit(first, hashed, cache_dir, state_dir)
    tree = cache.tree_path(cache_dir, hashed["record"]["hash"])
    cache._tree_layout_marker(tree).unlink()
    with helpers.writable_directory(tree):
        shutil.rmtree(tree / "sub")
        (tree / "empty").rmdir()

    _helper_commit(
        second,
        cache.hash_directory(second, cache_dir=cache_dir, view=workspace.DISK, published=None),
        cache_dir,
        state_dir,
    )

    mkdir_mode = _helper_mkdir_mode(tmp_path)
    assert {relpath: _helper_mode(tree / relpath) for relpath in ("", "empty", "sub")} == {
        "": 0o555,
        "empty": mkdir_mode,
        "sub": mkdir_mode,
    }
    assert (tree / "sub" / "f.txt").read_bytes() == _DATA


@pytest.mark.parametrize(
    "put",
    [
        pytest.param(_helper_put_file, id="file"),
        pytest.param(_helper_put_dir_symlink, id="symlink"),
    ],
)
def test_a_tree_directory_where_the_output_holds_a_file_or_a_link_keeps_the_mkdir_mode(
    tmp_path: pathlib.Path, put: Callable[[pathlib.Path, pathlib.Path], None]
) -> None:
    """After the hash, the output's subdirectory ``sub`` becomes a regular file (mode 0o600),
    or a symbolic link to a directory of mode 0o710: that tree directory has the mode ``mkdir``
    gives, and its member is a link of its object."""
    cache_dir, state_dir = _helper_cache(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    elsewhere.chmod(0o710)
    out = _helper_output(tmp_path)
    (out / "sub").chmod(0o700)
    hashed = cache.hash_directory(out, cache_dir=cache_dir, view=workspace.DISK, published=None)
    objects = _helper_objects(cache_dir, hashed)
    _helper_store_objects(out, hashed, cache_dir, state_dir)
    shutil.rmtree(out / "sub")
    put(out / "sub", elsewhere)

    _helper_commit(out, hashed, cache_dir, state_dir)

    tree = cache.tree_path(cache_dir, hashed["record"]["hash"])
    assert _helper_mode(tree / "sub") == _helper_mkdir_mode(tmp_path)
    assert _helper_inode(tree / "sub" / "f.txt") == _helper_inode(objects["sub/f.txt"])


def test_tree_directories_below_an_output_path_that_became_a_file_keep_the_mkdir_mode(
    tmp_path: pathlib.Path,
) -> None:
    """After the hash, the output's directory ``a``, which holds the directory ``a/b``, becomes
    a regular file: the output has no directory at either relpath (reading ``a/b`` fails with
    ``ENOTDIR``), so both tree directories have the mode ``mkdir`` gives, and the member is a
    link of its object."""
    cache_dir, state_dir = _helper_cache(tmp_path)
    out = tmp_path / "out"
    (out / "a" / "b").mkdir(parents=True)
    (out / "a" / "b" / "f.txt").write_bytes(_DATA)
    (out / "a" / "b").chmod(0o750)
    (out / "a").chmod(0o700)
    hashed = cache.hash_directory(out, cache_dir=cache_dir, view=workspace.DISK, published=None)
    objects = _helper_objects(cache_dir, hashed)
    _helper_store_objects(out, hashed, cache_dir, state_dir)
    shutil.rmtree(out / "a")
    (out / "a").write_bytes(b"now a file\n")

    _helper_commit(out, hashed, cache_dir, state_dir)

    tree = cache.tree_path(cache_dir, hashed["record"]["hash"])
    mkdir_mode = _helper_mkdir_mode(tmp_path)
    assert {relpath: _helper_mode(tree / relpath) for relpath in ("a", "a/b")} == {
        "a": mkdir_mode,
        "a/b": mkdir_mode,
    }
    assert _helper_inode(tree / "a" / "b" / "f.txt") == _helper_inode(objects["a/b/f.txt"])


# --- Checking and repairing a tree ------------------------------------------------------------


def test_row15_a_marked_copied_tree_is_restored_whole_and_kept_by_a_commit(
    tmp_path: pathlib.Path,
) -> None:
    """A marked tree whose members are private copies (pivot 0.12.8's form): a restore links
    it whole, a commit keeps it, and each member stays the copy it was."""
    cache_dir, state_dir = _helper_cache(tmp_path)
    first = _helper_output(tmp_path, "first")
    hashed = cache.hash_directory(first, cache_dir=cache_dir, view=workspace.DISK, published=None)
    _helper_commit(first, hashed, cache_dir, state_dir)
    tree = cache.tree_path(cache_dir, hashed["record"]["hash"])
    helpers.copy_tree_members(tree, hashed)
    assert cache._tree_layout_marker(tree).read_bytes() == listing.encode(hashed["listing"])
    copies = {
        relpath: _helper_inode(tree / relpath) for relpath in _helper_objects(cache_dir, hashed)
    }
    restored = tmp_path / "restored"

    assert cache.restore_from_cache(
        restored, hashed["record"], cache_dir, checkout_modes=_SYMLINK, state_dir=state_dir
    )
    second = _helper_output(tmp_path, "second")
    _helper_commit(
        second,
        cache.hash_directory(second, cache_dir=cache_dir, view=workspace.DISK, published=None),
        cache_dir,
        state_dir,
    )

    assert restored.is_symlink()
    assert restored.resolve() == tree.resolve()
    assert second.resolve() == tree.resolve()
    assert {relpath: _helper_inode(tree / relpath) for relpath in copies} == copies
    assert {relpath: os.lstat(tree / relpath).st_nlink for relpath in copies} == dict.fromkeys(
        copies, 1
    )


def test_row16_a_commit_links_the_member_missing_from_a_copied_tree(
    tmp_path: pathlib.Path,
) -> None:
    """An unmarked tree of private copies with one member missing: the commit's repair makes
    that member a link of its object, and the others stay the copies they were."""
    cache_dir, state_dir = _helper_cache(tmp_path)
    first = _helper_output(tmp_path, "first")
    hashed = cache.hash_directory(first, cache_dir=cache_dir, view=workspace.DISK, published=None)
    _helper_commit(first, hashed, cache_dir, state_dir)
    tree = cache.tree_path(cache_dir, hashed["record"]["hash"])
    objects = _helper_objects(cache_dir, hashed)
    helpers.copy_tree_members(tree, hashed)
    cache._tree_layout_marker(tree).unlink()
    _helper_remove_member(tree, "sub/f.txt")
    copy = _helper_inode(tree / "run.sh")
    before = _helper_states(objects.values())
    second = _helper_output(tmp_path, "second")

    _helper_commit(
        second,
        cache.hash_directory(second, cache_dir=cache_dir, view=workspace.DISK, published=None),
        cache_dir,
        state_dir,
    )

    assert _helper_inode(tree / "sub" / "f.txt") == _helper_inode(objects["sub/f.txt"])
    assert _helper_inode(tree / "run.sh") == copy
    assert os.lstat(tree / "run.sh").st_nlink == 1
    assert cache._tree_layout_marker(tree).exists()
    assert _helper_states(objects.values()) == before


def test_row17_a_missing_member_with_no_object_fails_the_commit(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A member missing from an unmarked tree, and its object removed once
    ``cache.resolve_cache_object_path`` returns it, before the repair checks that it exists (a
    collection): the repair finds the object absent and changes nothing, the commit raises
    ``exceptions.CacheRestoreError``, and the tree stays unmarked."""
    cache_dir, state_dir = _helper_cache(tmp_path)
    first = _helper_output(tmp_path, "first")
    hashed = cache.hash_directory(first, cache_dir=cache_dir, view=workspace.DISK, published=None)
    _helper_commit(first, hashed, cache_dir, state_dir)
    tree = cache.tree_path(cache_dir, hashed["record"]["hash"])
    cache._tree_layout_marker(tree).unlink()
    _helper_remove_member(tree, "sub/f.txt")
    second = _helper_output(tmp_path, "second")
    second_hashed = cache.hash_directory(
        second, cache_dir=cache_dir, view=workspace.DISK, published=None
    )
    helpers.swap_cache_object_after_lookup(
        monkeypatch, _helper_objects(cache_dir, hashed)["sub/f.txt"], "nothing"
    )

    with pytest.raises(exceptions.CacheRestoreError):
        _helper_commit(second, second_hashed, cache_dir, state_dir)

    assert not cache._tree_layout_marker(tree).exists()


def test_row18_a_linked_member_whose_object_changed_mode_becomes_a_private_copy(
    tmp_path: pathlib.Path,
) -> None:
    """An unmarked tree whose member ``run.sh`` is a link of its object, and the object made
    0o444 outside Pivot: the commit's repair puts a 0o555 private copy in the member's place,
    and the object keeps the mode it was given."""
    cache_dir, state_dir = _helper_cache(tmp_path)
    first = _helper_output(tmp_path, "first")
    hashed = cache.hash_directory(first, cache_dir=cache_dir, view=workspace.DISK, published=None)
    _helper_commit(first, hashed, cache_dir, state_dir)
    tree = cache.tree_path(cache_dir, hashed["record"]["hash"])
    objects = _helper_objects(cache_dir, hashed)
    assert _helper_inode(tree / "run.sh") == _helper_inode(objects["run.sh"])
    objects["run.sh"].chmod(0o444)
    cache._tree_layout_marker(tree).unlink()
    before = _helper_states(objects.values())
    second = _helper_output(tmp_path, "second")

    _helper_commit(
        second,
        cache.hash_directory(second, cache_dir=cache_dir, view=workspace.DISK, published=None),
        cache_dir,
        state_dir,
    )

    _helper_assert_copy(tree / "run.sh", objects["run.sh"], executable=True, content=_RUN)
    assert _helper_states(objects.values()) == before


def test_an_object_whose_bytes_changed_outside_pivot_never_leaves_a_symlink_commit_stuck(
    tmp_path: pathlib.Path,
) -> None:
    """The object of ``sub/f.txt`` holds other bytes than its key says, changed outside Pivot
    (a hardlink checkout's file edited in place, which "Checkout Modes" says changes the cache),
    and a symlink-first commit then publishes an output whose ``sub/f.txt`` holds the listed
    bytes: the commit links the output to its tree, whose ``sub/f.txt`` is a private copy of the
    output's file with its listed mode, ``run.sh`` is still a link of its object, and the
    changed object keeps its bytes and its mode."""
    cache_dir, state_dir = _helper_cache(tmp_path)
    out = _helper_output(tmp_path)
    hashed = cache.hash_directory(out, cache_dir=cache_dir, view=workspace.DISK, published=None)
    objects = _helper_objects(cache_dir, hashed)
    changed = objects["sub/f.txt"]
    _helper_store_objects(out, hashed, cache_dir, state_dir)
    _helper_change_object(changed)

    _helper_commit(out, hashed, cache_dir, state_dir)

    tree = cache.tree_path(cache_dir, hashed["record"]["hash"])
    assert out.resolve() == tree.resolve()
    _helper_assert_copy(tree / "sub" / "f.txt", changed, executable=False, content=_DATA)
    assert _helper_inode(tree / "run.sh") == _helper_inode(objects["run.sh"])
    assert _helper_state(changed) == (stat.S_IFREG | 0o444, _CHANGED)


def test_row23_a_repair_over_an_object_whose_bytes_changed_fails_until_the_tree_is_removed(
    tmp_path: pathlib.Path,
) -> None:
    """An unmarked tree missing ``sub/f.txt``, whose object's bytes then changed outside Pivot:
    the commit's repair places the changed object, the tree's hash check fails, and the commit
    raises ``exceptions.CacheRestoreError`` saying to remove the tree, which stays unmarked,
    and leaves the output as the stage wrote it. The three commands the message gives, those of
    "Deleting a project" in ``docs/concepts/caching.md`` given the tree, then an ``rm -f`` of the
    tree's marker, each exit 0 and remove the tree, and the object keeps its bytes and its mode.
    The next commit then publishes the tree with ``sub/f.txt`` a private copy of the output's
    file, and the object still keeps its bytes and its mode."""
    cache_dir, state_dir = _helper_cache(tmp_path)
    first = _helper_output(tmp_path, "first")
    hashed = cache.hash_directory(first, cache_dir=cache_dir, view=workspace.DISK, published=None)
    _helper_commit(first, hashed, cache_dir, state_dir)
    tree = cache.tree_path(cache_dir, hashed["record"]["hash"])
    changed = _helper_objects(cache_dir, hashed)["sub/f.txt"]
    cache._tree_layout_marker(tree).unlink()
    _helper_remove_member(tree, "sub/f.txt")
    _helper_change_object(changed)
    second = _helper_output(tmp_path, "second")
    second_hashed = cache.hash_directory(
        second, cache_dir=cache_dir, view=workspace.DISK, published=None
    )
    written = _helper_written(second)

    with pytest.raises(exceptions.CacheRestoreError) as refused:
        _helper_commit(second, second_hashed, cache_dir, state_dir)

    message = str(refused.value)
    assert "remove the tree" in message
    assert str(tree) in message
    assert not cache._tree_layout_marker(tree).exists()
    assert _helper_written(second) == written, "a refusal leaves the output as the stage wrote it"

    helpers.run_refusal_commands(message, tree)

    assert _helper_state(changed) == (stat.S_IFREG | 0o444, _CHANGED)

    _helper_commit(second, second_hashed, cache_dir, state_dir)

    assert second.resolve() == tree.resolve()
    _helper_assert_copy(tree / "sub" / "f.txt", changed, executable=False, content=_DATA)
    assert _helper_state(changed) == (stat.S_IFREG | 0o444, _CHANGED)


def test_row25_a_tree_marked_for_another_listing_fails_the_commit_until_tree_and_marker_are_removed(
    tmp_path: pathlib.Path,
) -> None:
    """A marked tree whose marker then holds the bytes of another listing, as a listing whose
    hash is the same leaves it: the commit raises ``exceptions.CacheRestoreError``, and the three
    commands its message gives, those of "Deleting a project" in ``docs/concepts/caching.md``
    given the tree, then an ``rm -f`` of its marker, each exit 0 and remove the tree and its
    marker. The next commit then publishes the tree and marks it with its own listing's bytes,
    and the other listing does not trust it."""
    cache_dir, state_dir = _helper_cache(tmp_path)
    first = _helper_output(tmp_path, "first")
    hashed = cache.hash_directory(first, cache_dir=cache_dir, view=workspace.DISK, published=None)
    _helper_commit(first, hashed, cache_dir, state_dir)
    tree = cache.tree_path(cache_dir, hashed["record"]["hash"])
    other = helpers.mark_for_another_listing(tree)
    second = _helper_output(tmp_path, "second")
    second_hashed = cache.hash_directory(
        second, cache_dir=cache_dir, view=workspace.DISK, published=None
    )

    with pytest.raises(exceptions.CacheRestoreError) as refused:
        _helper_commit(second, second_hashed, cache_dir, state_dir)

    helpers.run_refusal_commands(str(refused.value), tree)

    _helper_commit(second, second_hashed, cache_dir, state_dir)

    assert second.resolve() == tree.resolve()
    assert cache._tree_marker_matches(tree, listing.encode(second_hashed["listing"]))
    assert not cache._ensure_tree_complete(tree, other, cache_dir, repair=False, prediction=None)


def test_a_copied_member_with_the_wrong_mode_and_no_object_becomes_a_private_copy(
    tmp_path: pathlib.Path,
) -> None:
    """In an unmarked tree of private copies, ``run.sh`` is 0o444 and its object is gone: the
    repair replaces it, never changing it in place, by a private copy of its own bytes with
    mode 0o555."""
    cache_dir, state_dir = _helper_cache(tmp_path)
    first = _helper_output(tmp_path, "first")
    hashed = cache.hash_directory(first, cache_dir=cache_dir, view=workspace.DISK, published=None)
    _helper_commit(first, hashed, cache_dir, state_dir)
    tree = cache.tree_path(cache_dir, hashed["record"]["hash"])
    helpers.copy_tree_members(tree, hashed)
    member = tree / "run.sh"
    member.chmod(0o444)
    cache._tree_layout_marker(tree).unlink()
    _helper_objects(cache_dir, hashed)["run.sh"].unlink()
    wrong = _helper_inode(member)

    assert cache._ensure_tree_complete(
        tree, hashed["listing"], cache_dir, repair=True, prediction=None
    )

    found = os.lstat(member)
    assert stat.S_ISREG(found.st_mode)
    assert (found.st_dev, found.st_ino) != wrong, "replaced, not changed in place"
    assert found.st_nlink == 1
    assert stat.S_IMODE(found.st_mode) == 0o555
    assert member.read_bytes() == _RUN


def test_a_link_error_in_a_repair_fails_the_commit_and_leaves_the_tree_unmarked(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In an unmarked tree of private copies, ``run.sh`` is 0o444 and its object holds the
    listed bit, and the link that would replace it fails with EIO: the error leaves the commit,
    the tree stays unmarked, each member holds all of its bytes, and no temporary entry is left
    in the tree."""
    cache_dir, state_dir = _helper_cache(tmp_path)
    first = _helper_output(tmp_path, "first")
    hashed = cache.hash_directory(first, cache_dir=cache_dir, view=workspace.DISK, published=None)
    _helper_commit(first, hashed, cache_dir, state_dir)
    tree = cache.tree_path(cache_dir, hashed["record"]["hash"])
    objects = _helper_objects(cache_dir, hashed)
    helpers.copy_tree_members(tree, hashed)
    (tree / "run.sh").chmod(0o444)
    cache._tree_layout_marker(tree).unlink()
    second = _helper_output(tmp_path, "second")
    second_hashed = cache.hash_directory(
        second, cache_dir=cache_dir, view=workspace.DISK, published=None
    )
    helpers.refuse_links_to(monkeypatch, objects["run.sh"], errno.EIO)

    with pytest.raises(OSError) as raised:
        _helper_commit(second, second_hashed, cache_dir, state_dir)

    assert raised.value.errno == errno.EIO
    assert not cache._tree_layout_marker(tree).exists()
    assert {relpath: (tree / relpath).read_bytes() for relpath in objects} == {
        "run.sh": _RUN,
        "sub/f.txt": _DATA,
    }
    assert _helper_tree_temps(tree) == []


def _helper_link_freely(monkeypatch: pytest.MonkeyPatch, cache_object: pathlib.Path) -> None:
    """Leave every link to ``cache_object`` to ``os.link``."""


def _helper_refuse_links_across_devices(
    monkeypatch: pytest.MonkeyPatch, cache_object: pathlib.Path
) -> None:
    helpers.refuse_links_to(monkeypatch, cache_object, errno.EXDEV)


@pytest.mark.parametrize(
    ("links", "linked"),
    [
        pytest.param(_helper_link_freely, True, id="linked"),
        pytest.param(_helper_refuse_links_across_devices, False, id="exdev"),
    ],
)
def test_a_repair_links_an_object_of_the_legacy_state_directory(
    set_project_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    links: Callable[[pytest.MonkeyPatch, pathlib.Path], None],
    linked: bool,
) -> None:
    """``core.state_dir`` names another directory than ``.pivot``, and a missing member's
    object is only in ``.pivot``'s cache: the repair makes the member a link of that object,
    or a copy of it where the link is refused with EXDEV."""
    root = set_project_root
    (root / ".pivot" / "config.yaml").write_text("core:\n  state_dir: altstate\n")
    state_dir = root / "altstate"
    cache_dir = (state_dir / "cache" / "files").resolve()
    first = _helper_output(root, "first")
    hashed = cache.hash_directory(first, cache_dir=cache_dir, view=workspace.DISK, published=None)
    _helper_commit(first, hashed, cache_dir, state_dir)
    tree = cache.tree_path(cache_dir, hashed["record"]["hash"])
    configured = _helper_objects(cache_dir, hashed)["sub/f.txt"]
    key = configured.parent.name + configured.name
    legacy = cache.get_cache_path(root / ".pivot" / "cache" / "files", key)
    legacy.parent.mkdir(parents=True)
    configured.rename(legacy)
    assert cache.resolve_cache_object_path(cache_dir, key) == legacy
    cache._tree_layout_marker(tree).unlink()
    _helper_remove_member(tree, "sub/f.txt")
    links(monkeypatch, legacy)

    assert cache._ensure_tree_complete(
        tree, hashed["listing"], cache_dir, repair=True, prediction=None
    )

    member = tree / "sub" / "f.txt"
    assert (_helper_inode(member) == _helper_inode(legacy)) is linked
    assert _helper_mode(member) == 0o444
    assert member.read_bytes() == _DATA


def test_a_marked_tree_shows_an_object_changed_outside_pivot(tmp_path: pathlib.Path) -> None:
    """A marked tree whose members are links of their objects, and ``run.sh``'s object made
    0o444 outside Pivot: a restore links the tree, which is not checked again, and ``run.sh``
    shows the object's new mode."""
    cache_dir, state_dir = _helper_cache(tmp_path)
    first = _helper_output(tmp_path, "first")
    hashed = cache.hash_directory(first, cache_dir=cache_dir, view=workspace.DISK, published=None)
    _helper_commit(first, hashed, cache_dir, state_dir)
    tree = cache.tree_path(cache_dir, hashed["record"]["hash"])
    _helper_objects(cache_dir, hashed)["run.sh"].chmod(0o444)
    restored = tmp_path / "restored"

    assert cache.restore_from_cache(
        restored, hashed["record"], cache_dir, checkout_modes=_SYMLINK, state_dir=state_dir
    )

    assert restored.resolve() == tree.resolve()
    assert _helper_mode(restored / "run.sh") == 0o444


def test_row24_a_marked_tree_shows_an_object_whose_bytes_changed_after_the_publish(
    tmp_path: pathlib.Path,
) -> None:
    """A marked tree whose member ``sub/f.txt`` is a link of its object, and the object's bytes
    then changed outside Pivot: a symlink restore links the tree, which is not checked again,
    and ``sub/f.txt`` reads the changed bytes, since the member is the object's file. A
    symlink-first commit of a second output holding the listed bytes then links that output to
    the tree, again with no check, so its ``sub/f.txt`` reads the changed bytes too; the changed
    object keeps its bytes and its mode, and the tree stays marked."""
    cache_dir, state_dir = _helper_cache(tmp_path)
    out = _helper_output(tmp_path)
    hashed = cache.hash_directory(out, cache_dir=cache_dir, view=workspace.DISK, published=None)
    _helper_commit(out, hashed, cache_dir, state_dir)
    tree = cache.tree_path(cache_dir, hashed["record"]["hash"])
    changed = _helper_objects(cache_dir, hashed)["sub/f.txt"]
    assert _helper_inode(tree / "sub" / "f.txt") == _helper_inode(changed)
    _helper_change_object(changed)
    out.unlink()

    assert cache.restore_from_cache(
        out, hashed["record"], cache_dir, checkout_modes=_SYMLINK, state_dir=state_dir
    )

    assert out.is_symlink()
    assert out.resolve() == tree.resolve()
    assert (out / "sub" / "f.txt").read_bytes() == _CHANGED

    second = _helper_output(tmp_path, "second")
    second_hashed = cache.hash_directory(
        second, cache_dir=cache_dir, view=workspace.DISK, published=None
    )
    assert second_hashed["record"]["hash"] == hashed["record"]["hash"]

    _helper_commit(second, second_hashed, cache_dir, state_dir)

    assert second.is_symlink()
    assert second.resolve() == tree.resolve()
    assert (second / "sub" / "f.txt").read_bytes() == _CHANGED
    assert _helper_state(changed) == (stat.S_IFREG | 0o444, _CHANGED)
    assert cache._tree_layout_marker(tree).exists()


# --- A prediction of a restore through an unmarked tree ----------------------------------------

_KILLED_TEMPORARY = ".pivot_tmp_killed0123"
_OLD_MARKER = ".layout-checked"


def _helper_unmark(
    tree: pathlib.Path, prefix_mode: int, tree_lock: Callable[[pathlib.Path], object]
) -> None:
    """Leave the whole tree ``tree`` as pivot 0.3.4's mark leaves it, with an empty
    ``.layout-checked`` marker and no ``.content-checked`` one, and with ``tree_lock`` applied to
    the path of the lock beside it, which is removed first. Its prefix directory then holds a
    killed pivot's temporary and the prefix lock, both untouched for two hours, so the lock
    records no sweep within the hour, and is this user's at ``prefix_mode``."""
    cache._tree_layout_marker(tree).unlink()
    tree.with_name(tree.name + _OLD_MARKER).write_text("")
    lock = tree.with_name(tree.name + ".lock")
    lock.unlink()
    tree_lock(lock)
    prefix = tree.parent
    (prefix / _KILLED_TEMPORARY).write_text("")
    swept = time.time() - 2 * 3600
    for path in (prefix / cache.PREFIX_LOCK, prefix / _KILLED_TEMPORARY):
        os.utime(path, (swept, swept))
    prefix.chmod(prefix_mode)


def _helper_unmarked_tree(
    root: pathlib.Path, prefix_mode: int, tree_lock: Callable[[pathlib.Path], object]
) -> tuple[pathlib.Path, types.DirHash, listing.DirListing, pathlib.Path]:
    """A directory committed under a symlink checkout into the cache whose object root is
    ``root/cache/files``, its output then deleted: the object root, the record, its listing and
    its whole tree, left as ``_helper_unmark`` leaves one."""
    cache_dir = root / "cache" / "files"
    source = root / "source"
    (source / "sub").mkdir(parents=True)
    (source / "a.txt").write_bytes(_DATA)
    (source / "sub" / "b.txt").write_bytes(_RUN)
    stored = cache.save_to_cache(source, cache_dir, checkout_mode=cache.CheckoutMode.SYMLINK)
    assert types.is_dir_hash(stored)
    members = cache.cached_listing(cache_dir, stored, published=None)
    assert members is not None
    tree = cache.tree_path(cache_dir, stored["hash"])
    assert source.resolve() == tree.resolve(), "a symlink commit links the whole tree"
    source.unlink()
    _helper_unmark(tree, prefix_mode, tree_lock)
    return cache_dir, stored, members, tree


def _helper_cache_entries(
    cache_root: pathlib.Path,
) -> dict[str, tuple[str, int, bytes | str | None]]:
    """Each entry under ``cache_root``, symlinks not followed, by relpath: its type and mode
    (``stat.filemode``), its mtime, and the bytes of a regular file this user can read or the
    text of a symlink."""
    entries = dict[str, tuple[str, int, bytes | str | None]]()
    for path in sorted(cache_root.rglob("*")):
        found = os.lstat(path)
        content: bytes | str | None = None
        if stat.S_ISREG(found.st_mode) and os.access(path, os.R_OK):
            content = path.read_bytes()
        elif stat.S_ISLNK(found.st_mode):
            content = os.readlink(path)
        entries[str(path.relative_to(cache_root))] = (
            stat.filemode(found.st_mode),
            found.st_mtime_ns,
            content,
        )
    return entries


def _helper_foresee_output(
    out: pathlib.Path,
    stored: types.DirHash,
    members: listing.DirListing,
    cache_dir: pathlib.Path,
    foreseen: cache.ForeseenRestores,
) -> object:
    """A stage output's restore at ``out``, as the walk of a prediction foresees it."""
    return cache.restore_problem(
        out,
        stored,
        cache_dir,
        foreseen,
        published=cache.Published(cache_dir),
        members=members,
        checkout_modes=_SYMLINK,
    )


def _helper_foresee_tracked(
    out: pathlib.Path,
    stored: types.DirHash,
    members: listing.DirListing,
    cache_dir: pathlib.Path,
    foreseen: cache.ForeseenRestores,
) -> object:
    """A missing tracked directory's restore at ``out``, as the dry run's plan foresees it."""
    return tracked_restore.foresee_restore(
        out,
        stored,
        members,
        cache_dir,
        _SYMLINK,
        foreseen=foreseen,
        published=cache.Published(cache_dir),
        project_root=out.parent,
    )


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes in a directory whatever its mode")
@pytest.mark.parametrize(
    ("prefix_mode", "foreseen_mark", "run_left"),
    [
        pytest.param(
            0o555, (False, True, False), (False, 0o755, True, False, False), id="prefix-0o555"
        ),
        pytest.param(
            0o755, (False, False, False), (False, 0o755, True, False, True), id="prefix-0o755"
        ),
    ],
)
@pytest.mark.parametrize(
    "foresee",
    [
        pytest.param(_helper_foresee_output, id="stage-output"),
        pytest.param(_helper_foresee_tracked, id="tracked"),
    ],
)
def test_a_prediction_of_a_restore_through_an_unmarked_tree_writes_nothing_in_the_cache(
    tmp_path: pathlib.Path,
    foresee: Callable[..., object],
    prefix_mode: int,
    foreseen_mark: tuple[bool, bool, bool],
    run_left: tuple[bool, int, bool, bool, bool],
) -> None:
    """A restore through an unmarked tree checks the tree, opens the lock beside it, which it
    makes where its directory lets it, and marks it; the marker's staging first sweeps the killed
    pivot's temporary, whose removal in a directory of mode 0o555 sets the directory's owner
    write bit, and the mark then removes the older pivot's marker. A prediction of that restore,
    a stage output's or a tracked directory's, leaves every entry of the cache as it was, mode
    and mtime included, and foresees the restore's outcome and what its mark leaves (the
    temporary gone, the write bit set where the sweep sets it, the older marker gone) in its
    view; the run then links the tree and leaves the cache so."""
    cache_dir, stored, members, tree = _helper_unmarked_tree(
        tmp_path, prefix_mode, functools.partial(helpers.occupy, kind="nothing")
    )
    prefix = tree.parent
    out = tmp_path / "data" / "out"
    foreseen = cache.ForeseenRestores({}, workspace.Foreseen.empty(), tmp_path / ".pivot")
    before = _helper_cache_entries(tmp_path / "cache")

    outcome = foresee(out, stored, members, cache_dir, foreseen)

    assert _helper_cache_entries(tmp_path / "cache") == before, "the prediction wrote the cache"
    assert isinstance(outcome, restore_record.Restored), outcome
    assert tuple(outcome.links()) == (("", tree.resolve()),)
    assert (
        foreseen.workspace.lexists(prefix / _KILLED_TEMPORARY),
        foreseen.workspace.bit_kept(prefix),
        foreseen.workspace.lexists(tree.with_name(tree.name + _OLD_MARKER)),
    ) == foreseen_mark
    assert cache.restore_from_cache(
        out,
        stored,
        cache_dir,
        checkout_modes=_SYMLINK,
        members=members,
        state_dir=tmp_path / ".pivot",
    )
    assert out.resolve() == tree.resolve()
    assert (
        os.path.lexists(prefix / _KILLED_TEMPORARY),
        _helper_mode(prefix),
        cache._tree_layout_marker(tree).exists(),
        os.path.lexists(tree.with_name(tree.name + _OLD_MARKER)),
        os.path.lexists(tree.with_name(tree.name + ".lock")),
    ) == run_left


def test_a_restore_through_an_unmarked_tree_whose_prefix_lock_the_sweep_removes_is_foreseen(
    tmp_path: pathlib.Path,
) -> None:
    """The prefix lock beside an unmarked whole tree links to .pivot_tmp_y, a pivot temporary
    there two hours old. The run's mark of the tree stages its marker: it opens the lock, sweeps
    the temporary away, sets the time through the descriptor it opened, and the restore links
    the tree. The prediction of the tracked directory's restore foresees that restore too."""
    cache_dir, stored, members, tree = _helper_unmarked_tree(
        tmp_path, 0o755, functools.partial(helpers.occupy, kind="nothing")
    )
    prefix = tree.parent
    held = prefix / ".pivot_tmp_y"
    held.write_text("lock\n")
    old = time.time() - 2 * 3600
    os.utime(held, (old, old))
    (prefix / cache.PREFIX_LOCK).unlink()
    (prefix / cache.PREFIX_LOCK).symlink_to(held.name)
    out = tmp_path / "data" / "out"
    foreseen = cache.ForeseenRestores({}, workspace.Foreseen.empty(), tmp_path / ".pivot")

    outcome = _helper_foresee_tracked(out, stored, members, cache_dir, foreseen)

    assert isinstance(outcome, restore_record.Restored), outcome
    assert foreseen.workspace.removed(held) is True
    assert cache.restore_from_cache(
        out,
        stored,
        cache_dir,
        checkout_modes=_SYMLINK,
        members=members,
        state_dir=tmp_path / ".pivot",
    )
    assert (out.resolve(), os.path.lexists(held)) == (tree.resolve(), False)


def _helper_unreadable_lock(lock: pathlib.Path) -> None:
    helpers.occupy(lock, "regular_file")
    lock.chmod(0)


def _helper_lock_error(kind: str, number: int, lock: pathlib.Path) -> tuple[str, int, str]:
    """What ``_helper_said`` gives for an ``OSError`` of class ``kind`` and number ``number``
    naming ``lock``."""
    return kind, number, str(lock)


def _helper_no_error(lock: pathlib.Path) -> None:
    del lock


# Each fault at the tree's lock, and what the restore meets there, given the lock's path
_TREE_LOCK_FAULTS: dict[str, tuple[Callable[[pathlib.Path], object], Callable[..., object]]] = {
    "a directory": (
        functools.partial(helpers.occupy, kind="directory"),
        functools.partial(_helper_lock_error, "IsADirectoryError", errno.EISDIR),
    ),
    "a socket": (
        functools.partial(helpers.occupy, kind="socket"),
        functools.partial(_helper_lock_error, "OSError", errno.ENXIO),
    ),
    "a symlink to nothing": (
        functools.partial(helpers.occupy, kind="dangling_symlink"),
        functools.partial(_helper_lock_error, "FileNotFoundError", errno.ENOENT),
    ),
    "a lock this user cannot read": (_helper_unreadable_lock, _helper_no_error),
}


def _helper_said(call: Callable[[], object]) -> tuple[str, int | None, str | None] | None:
    """What ``call`` gives: None for a restore that comes back (True, or the ``Restored`` its
    prediction gives), the class, number and path of an ``OSError`` it returns or raises."""
    try:
        given = call()
    except OSError as error:
        given = error
    if isinstance(given, OSError):
        return type(given).__name__, given.errno, given.filename
    assert given is True or isinstance(given, restore_record.Restored), given
    return None


@pytest.mark.skipif(os.geteuid() == 0, reason="root opens a mode-000 file")
@pytest.mark.parametrize("fault", list(_TREE_LOCK_FAULTS))
def test_a_prediction_meets_the_tree_lock_open_the_restore_meets(
    tmp_path: pathlib.Path, fault: str
) -> None:
    """The restore through an unmarked tree opens the lock beside the tree, as the cache's locks
    open (``cache._open_cache_lock``): a directory, a socket or a symlink to nothing there fails
    the restore, naming the lock; a lock this user cannot open goes unlocked, as this user cannot
    write the cache, and the restore links the tree. The prediction meets the same, writing
    nothing in the cache."""
    make, meets = _TREE_LOCK_FAULTS[fault]
    cache_dir, stored, members, tree = _helper_unmarked_tree(tmp_path, 0o755, make)
    lock = tree.with_name(tree.name + ".lock")
    out = tmp_path / "data" / "out"
    foreseen = cache.ForeseenRestores({}, workspace.Foreseen.empty(), tmp_path / ".pivot")
    before = _helper_cache_entries(tmp_path / "cache")

    predicted = _helper_said(
        lambda: _helper_foresee_output(out, stored, members, cache_dir, foreseen)
    )

    assert _helper_cache_entries(tmp_path / "cache") == before, "the prediction wrote the cache"
    met = _helper_said(
        lambda: cache.restore_from_cache(
            out,
            stored,
            cache_dir,
            checkout_modes=_SYMLINK,
            members=members,
            state_dir=tmp_path / ".pivot",
        )
    )
    assert [predicted, met] == [meets(lock)] * 2


# --- Deleting a project -----------------------------------------------------------------------


def _helper_project(project: pathlib.Path) -> pathlib.Path:
    """A project at ``project`` whose directory output ``out`` a symlink-first commit linked to
    its tree in the default cache, ``<project>/.pivot/cache``; return the tree."""
    project.mkdir()
    cache_dir, state_dir = _helper_cache(project)
    out = _helper_output(project)
    hashed = cache.hash_directory(out, cache_dir=cache_dir, view=workspace.DISK, published=None)
    _helper_commit(out, hashed, cache_dir, state_dir)
    tree = cache.tree_path(cache_dir, hashed["record"]["hash"])
    assert out.resolve() == tree.resolve()
    return tree


def _helper_object_modes(files: pathlib.Path) -> dict[str, int]:
    """The mode of each cache object under the object root ``files``, by key."""
    return {
        path.parent.name + path.name: _helper_mode(path)
        for path in files.glob("*/*")
        if cache.is_valid_hash(path.parent.name + path.name)
    }


@pytest.mark.skipif(os.geteuid() == 0, reason="root removes entries of a read-only directory")
def test_row20_rm_rf_of_a_project_with_a_symlink_checkout_exits_1(tmp_path: pathlib.Path) -> None:
    """``rm -rf`` of a project whose output is linked to a tree in its own cache exits 1,
    naming paths under ``trees/`` only, and leaves the tree, whose root is read-only."""
    project = tmp_path / "project"
    tree = _helper_project(project)
    trees = project / ".pivot" / "cache" / "trees"

    proc = subprocess.run(["rm", "-rf", str(project)], capture_output=True, text=True, check=False)

    assert proc.returncode == 1, proc.stderr
    named = proc.stderr.splitlines()
    assert named, "rm names what it could not remove"
    assert [line for line in named if f"{trees}{os.sep}" not in line] == [], proc.stderr
    assert stat.S_ISDIR(os.lstat(tree).st_mode), "the tree stays"


@pytest.mark.skipif(os.geteuid() == 0, reason="root removes entries of a read-only directory")
def test_row21_the_documented_commands_delete_the_project_and_keep_a_cp_al_copys_objects(
    tmp_path: pathlib.Path,
) -> None:
    """The commands ``docs/concepts/caching.md`` gives under "Deleting a project", with
    ``<project>`` replaced, each exit 0 and remove a project whose output is linked to a tree in
    its own cache; a ``cp -al`` copy of the project, which shares the objects' inodes, keeps
    each object's mode."""
    project = tmp_path / "project"
    commands = helpers.delete_commands(project)
    assert len(commands) == 2, commands
    _helper_project(project)
    copy = tmp_path / "copy"
    subprocess.run(["cp", "-al", str(project), str(copy)], check=True)
    modes = _helper_object_modes(project / ".pivot" / "cache" / "files")
    assert sorted(set(modes.values())) == [0o444, 0o555]

    helpers.run_commands(commands)

    assert not os.path.lexists(project)
    assert _helper_object_modes(copy / ".pivot" / "cache" / "files") == modes
