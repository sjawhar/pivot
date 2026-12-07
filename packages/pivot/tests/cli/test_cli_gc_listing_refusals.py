"""`pivot gc` refuses a collection over a directory's listing it cannot use, naming the record
and the reason, and gives the remedy for that kind of record and that cause.

The decision table of listing refusals (``test_gc_listing_refusal_by_kind_and_cause``) runs
each of its rows in process: a stage lock, a run-cache row, a `.pvt` or a workspace link names
a directory whose listing breaks one way, in the default layout and after `core.state_dir`
moved, and the first step of the remedy that runs in process is then taken.
"""

from __future__ import annotations

import contextlib
import errno
import os
import shutil
import stat
import subprocess
from typing import TYPE_CHECKING, NamedTuple

import pytest

import conftest
from pivot import cli, types
from pivot.cli import gc as gc_cli
from pivot.storage import cache, gc, listing, state, track
from tests import xxh64_forge
from tests.cli import gc_project

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable, Iterator

    import click.testing


@pytest.fixture
def workspace(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> gc_project.Workspace:
    """A project whose cache lives inside it, so no register is needed."""
    return gc_project.internal_workspace(tmp_path, monkeypatch)


# =============================================================================
# A refusal over a directory's listing: the remedy for its kind of record and cause
# =============================================================================

# The remedies for a cache copy whose bytes hash to another value than the directory hash: the
# only ones that tell the user to remove a listing
_OTHER_BYTES_REMEDIES = tuple(
    gc._listing_remedy(kind, gc._ListingCause.OTHER_BYTES) for kind in ("lock", "row", "pvt")
)
# Every remedy `gc._listing_remedy` can return, once each
_LISTING_REMEDIES = (
    gc.REMEDY_LOCK_LISTING,
    gc.REMEDY_ROW_LISTING,
    gc.REMEDY_PVT_LISTING,
    *_OTHER_BYTES_REMEDIES,
    gc.REMEDY_LOCK_MISMATCH,
    gc.REMEDY_ROW_MISMATCH,
    gc.REMEDY_PVT_MISMATCH,
    gc.REMEDY_PVT_COLLISION,
    gc.REMEDY_TREE_LINK,
    gc.REMEDY_TREE_LINK_MISMATCH,
)


def _helper_assert_listing_remedy(flat: str, remedy: str) -> None:
    """Assert that the listing refusal in ``flat`` (whitespace-collapsed output) names
    ``remedy`` and no other listing remedy; that it tells the user to remove the cache's copy
    exactly when ``remedy`` is one for a cache copy that holds other bytes, and to keep the
    listing exactly when it is a lock's or a run-cache row's remedy for a listing that does not
    fit its record; and that its instructions, from ``remedy``'s first words to the end, name
    no state database: the reason line above them may name a state database's path."""
    named = [r for r in _LISTING_REMEDIES if " ".join(r.split()) in flat]
    assert named == [remedy], "a listing refusal names the wrong remedy"
    assert ("remove that copy" in flat) == (remedy in _OTHER_BYTES_REMEDIES), (
        "a refusal tells the user to remove a copy that can be the directory's listing"
    )
    assert ("keep the listing" in flat) == (
        remedy in (gc.REMEDY_LOCK_MISMATCH, gc.REMEDY_ROW_MISMATCH)
    ), "a refusal says to keep a listing it does not hold to be the directory's"
    start = flat.index(" ".join(remedy.split()))
    assert "state.lmdb" not in flat[start:], "a refusal says to remove a database"


def _helper_keep_the_state_dir(space: gc_project.Workspace) -> None:
    """Leave the project's state in `.pivot`, the default layout."""


def _helper_move_the_state_dir(space: gc_project.Workspace) -> None:
    """Move `core.state_dir` to `state`, with the cache kept in `.pivot/cache`: `.pivot` then
    holds the old layout, which a collection still reads."""
    (space["state_dir"] / "config.yaml").write_text(
        "core:\n  state_dir: state\ncache:\n  dir: .pivot/cache\n"
    )
    (space["root"] / "state" / "stages").mkdir(parents=True)


def _helper_move_the_state_dir_past_an_older_lock(space: gc_project.Workspace) -> None:
    """Move `core.state_dir` as ``_helper_move_the_state_dir`` does, and write the stage's lock
    in `state/stages` too, naming a file: with no run recorded, that lock is the stage's current
    one, and a lock of the stage in `.pivot/stages` an older one."""
    _helper_move_the_state_dir(space)
    newer = space.copy()
    newer["stages_dir"] = space["root"] / "state" / "stages"
    gc_project.write_lock(
        newer, outs={None: types.FileHash(hash=gc_project.publish(space, "newer-lock"))}
    )


# The layouts a case runs in, by the name its test's id gives
_LAYOUTS: dict[str, Callable[[gc_project.Workspace], None]] = {
    "default": _helper_keep_the_state_dir,
    "moved": _helper_move_the_state_dir,
    "moved-older-lock": _helper_move_the_state_dir_past_an_older_lock,
}


class _Record(NamedTuple):
    """A record a test wrote that names a directory, as a listing refusal names it."""

    name: str
    """The record: a stage lock's or a `.pvt`'s path, a run-cache row's database and key, or a
    workspace link's path."""
    committed: pathlib.Path
    """Where the project commits the directory's listing for the record, whether or not it is
    there: beside the `.pvt`, else beside the stage's lock, where a collection reads it by its
    hash."""
    files: tuple[pathlib.Path, ...]
    """The record's own files in the workspace."""


# Writes a record that names ``tree``'s directory
type _WriteRecord = Callable[[gc_project.Workspace, listing.HashedDirectory], _Record]


def _helper_stage_listing(space: gc_project.Workspace) -> pathlib.Path:
    """Where a lock of the test's stage in `.pivot/stages` commits its directory's listing."""
    return listing.output_listing_path(
        space["stages_dir"], types.ArtifactIdentity(gc_project.STAGE, None)
    )


def _helper_write_lock(space: gc_project.Workspace, tree: listing.HashedDirectory) -> _Record:
    """Write a stage lock in `.pivot/stages` whose output is ``tree``'s directory, with its
    listing committed beside it."""
    gc_project.write_lock(
        space, outs={None: tree["record"]}, hashed_dirs={tree["record"]["hash"]: tree}
    )
    path = space["stages_dir"] / f"{gc_project.STAGE}.lock"
    return _Record(name=str(path), committed=_helper_stage_listing(space), files=(path,))


def _helper_write_row(space: gc_project.Workspace, tree: listing.HashedDirectory) -> _Record:
    """Write a run-cache row in `.pivot/state.lmdb` whose output is ``tree``'s directory."""
    gc_project.write_run_cache_row(space, tree["record"])
    with state.StateDB(space["state_dir"], readonly=True) as db:
        ((key, _),) = db.list_run_cache_rows()
    return _Record(
        name=f"{space['state_dir'] / 'state.lmdb'} {key}",
        committed=_helper_stage_listing(space),
        files=(),
    )


def _helper_write_pvt(space: gc_project.Workspace, tree: listing.HashedDirectory) -> _Record:
    """Write `data.pvt`, which records ``tree``'s directory as the tracked directory `data`,
    with its listing committed beside it; the directory is not in the workspace."""
    record = tree["record"]
    path = space["root"] / "data.pvt"
    track.write_pvt_file(
        path,
        track.PvtData(
            path="data", hash=record["hash"], size=record["size"], nfiles=record["nfiles"]
        ),
    )
    committed = listing.tracked_listing_path(path)
    committed.write_bytes(tree["data"])
    return _Record(name=str(path), committed=committed, files=(path,))


def _helper_write_pvt_beside_its_directory(
    space: gc_project.Workspace, tree: listing.HashedDirectory
) -> _Record:
    """``_helper_write_pvt``, with the tracked directory `data` in the workspace, each of its
    files a copy of its cache object."""
    for entry in tree["listing"]["files"]:
        member = space["root"] / "data" / entry["relpath"]
        member.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cache.get_cache_path(space["object_root"], entry["hash"]), member)
    return _helper_write_pvt(space, tree)


def _helper_write_link(space: gc_project.Workspace, tree: listing.HashedDirectory) -> _Record:
    """Link `data/demo/out` to ``tree``'s tree, as a whole-directory symlink checkout does."""
    path = gc_project.link_tree(space, tree)
    return _Record(name=str(path), committed=_helper_stage_listing(space), files=(path,))


# The bytes a test puts in a listing's place: no listing, and of another hash than any
# directory's
_OTHER_BYTES = b"other bytes\n"


def _helper_not_a_listing(value: str) -> bytes:
    """Bytes no listing decodes from: one line of four words, the last ``value``."""
    return f"not a listing {value}\n".encode()


def _helper_undecodable_bytes_of(tree: listing.HashedDirectory) -> bytes:
    """``_helper_not_a_listing`` bytes that hash to ``tree``'s directory (``xxh64_forge``)."""
    return _helper_not_a_listing(
        xxh64_forge.forge_value(_helper_not_a_listing, tree["record"]["hash"])
    )


def _helper_cache_copy(space: gc_project.Workspace, tree: listing.HashedDirectory) -> pathlib.Path:
    """The cache's listing object of ``tree``'s directory."""
    return cache.get_cache_path(space["object_root"], tree["record"]["hash"])


@contextlib.contextmanager
def _helper_writable_parent(path: pathlib.Path) -> Iterator[None]:
    """Make ``path``'s directory writable while the context lasts, then put its mode back: a
    cache prefix directory may be read-only."""
    mode = stat.S_IMODE(path.parent.stat().st_mode)
    path.parent.chmod(mode | stat.S_IWUSR)
    try:
        yield
    finally:
        path.parent.chmod(mode)


def _helper_put_in_the_cache(
    space: gc_project.Workspace, tree: listing.HashedDirectory, data: bytes
) -> None:
    """Replace the cache's listing object of ``tree``'s directory with ``data``, by a new file
    renamed over it, so no hard link to the object carries the change."""
    listing_object = _helper_cache_copy(space, tree)
    with _helper_writable_parent(listing_object):
        other = listing_object.with_name(f"{listing_object.name}.other")
        other.write_bytes(data)
        os.replace(other, listing_object)


def _helper_take_out_of_the_cache(
    space: gc_project.Workspace, tree: listing.HashedDirectory
) -> None:
    """Remove the cache's listing object of ``tree``'s directory."""
    listing_object = _helper_cache_copy(space, tree)
    with _helper_writable_parent(listing_object):
        listing_object.unlink()


def _helper_git(space: gc_project.Workspace, *args: str) -> None:
    """Run git in the project root, which waits for it."""
    subprocess.run(["git", *args], cwd=space["root"], check=True, capture_output=True)


def _helper_commit(space: gc_project.Workspace, *paths: pathlib.Path) -> None:
    """Commit ``paths`` to a git repository made at the project root."""
    conftest.init_git_repo(space["root"])
    _helper_git(space, "add", "--", *(str(path) for path in paths))
    _helper_git(space, "commit", "-q", "-m", "records")


def _helper_overcounted(tree: listing.HashedDirectory) -> listing.HashedDirectory:
    """``tree`` with one file more in its record than its listing holds."""
    return {**tree, "record": {**tree["record"], "nfiles": tree["record"]["nfiles"] + 1}}


# Writes a record with a ``_WriteRecord`` and breaks its directory's listing
type _BreakListing = Callable[
    [gc_project.Workspace, listing.HashedDirectory, _WriteRecord], _Record
]


def _helper_lock_out_the_cache_copy(
    space: gc_project.Workspace, tree: listing.HashedDirectory, write: _WriteRecord
) -> _Record:
    """Write the record, then make the cache's listing object unreadable (mode 0o000)."""
    written = write(space, tree)
    _helper_cache_copy(space, tree).chmod(0o000)
    return written


def _helper_lock_out_the_cache_prefix(
    space: gc_project.Workspace, tree: listing.HashedDirectory, write: _WriteRecord
) -> _Record:
    """Write the record, then make the cache prefix directory that holds the listing object
    one this user cannot search (mode 0o444), so no object in it can be looked up; it can still
    be listed, as a test counts the cache's keys."""
    written = write(space, tree)
    _helper_cache_copy(space, tree).parent.chmod(0o444)
    return written


def _helper_lock_out_the_committed_copy(
    space: gc_project.Workspace, tree: listing.HashedDirectory, write: _WriteRecord
) -> _Record:
    """Write the record and commit the listing where the project commits it for the record,
    then take the cache's copy out and make the committed one unreadable (mode 0o000)."""
    written = write(space, tree)
    listing.write(written.committed, tree["data"])
    _helper_take_out_of_the_cache(space, tree)
    written.committed.chmod(0o000)
    return written


def _helper_keep_a_copy_in_git(
    space: gc_project.Workspace, tree: listing.HashedDirectory, write: _WriteRecord
) -> _Record:
    """Write the record and commit the listing in git where the project commits it for the
    record, then remove it from the workspace and from the cache: only a git revision holds
    it."""
    written = write(space, tree)
    listing.write(written.committed, tree["data"])
    _helper_commit(space, written.committed)
    written.committed.unlink()
    _helper_take_out_of_the_cache(space, tree)
    return written


def _helper_lose_every_copy(
    space: gc_project.Workspace, tree: listing.HashedDirectory, write: _WriteRecord
) -> _Record:
    """Write the record, then remove each copy of the listing: no copy is left anywhere."""
    written = write(space, tree)
    written.committed.unlink(missing_ok=True)
    _helper_take_out_of_the_cache(space, tree)
    return written


def _helper_replace_the_cache_copy(
    space: gc_project.Workspace, tree: listing.HashedDirectory, write: _WriteRecord
) -> _Record:
    """Write the record, then put other bytes in the cache's listing object. The record comes
    first: a stage lock's write refuses a cache listing object that holds other bytes."""
    written = write(space, tree)
    _helper_put_in_the_cache(space, tree, _OTHER_BYTES)
    return written


def _helper_replace_the_only_copy(
    space: gc_project.Workspace, tree: listing.HashedDirectory, write: _WriteRecord
) -> _Record:
    """``_helper_replace_the_cache_copy``, with no committed copy left: the cache's copy is the
    only one."""
    written = _helper_replace_the_cache_copy(space, tree, write)
    written.committed.unlink(missing_ok=True)
    return written


def _helper_replace_the_committed_copy(
    space: gc_project.Workspace, tree: listing.HashedDirectory, write: _WriteRecord
) -> _Record:
    """Write the record, then put other bytes in its committed listing and take the cache's
    copy out: the one copy left does not hash to the directory."""
    written = write(space, tree)
    written.committed.write_bytes(_OTHER_BYTES)
    _helper_take_out_of_the_cache(space, tree)
    return written


def _helper_forge_the_committed_copy(
    space: gc_project.Workspace, tree: listing.HashedDirectory, write: _WriteRecord
) -> _Record:
    """Write the record, then put bytes that hash to the directory, and decode as no listing,
    in its committed listing: it and the cache's copy both hash to the directory and differ."""
    written = write(space, tree)
    written.committed.write_bytes(_helper_undecodable_bytes_of(tree))
    return written


def _helper_forge_the_listing(
    space: gc_project.Workspace, tree: listing.HashedDirectory, write: _WriteRecord
) -> _Record:
    """Write the record, then leave one copy of the listing, in the cache, holding bytes that
    hash to the directory and decode as no listing."""
    written = write(space, tree)
    written.committed.unlink(missing_ok=True)
    _helper_put_in_the_cache(space, tree, _helper_undecodable_bytes_of(tree))
    return written


def _helper_overcount(
    space: gc_project.Workspace, tree: listing.HashedDirectory, write: _WriteRecord
) -> _Record:
    """Write the record with one file more than the listing holds: the listing's bytes still
    hash to the directory, but its file count is not the record's."""
    return write(space, _helper_overcounted(tree))


def _helper_overcount_beside_other_committed_bytes(
    space: gc_project.Workspace, tree: listing.HashedDirectory, write: _WriteRecord
) -> _Record:
    """``_helper_overcount``, then put other bytes in the committed listing: the cache's copy,
    whose bytes hash to the directory, is the one read, and the stale committed file stays in
    the way of `pivot track --force`."""
    written = _helper_overcount(space, tree, write)
    written.committed.write_bytes(_OTHER_BYTES)
    return written


def _helper_overcount_after_a_revision(
    space: gc_project.Workspace, tree: listing.HashedDirectory, write: _WriteRecord
) -> _Record:
    """Write the record and commit its files in git, then write it again with one file more
    than the listing holds: a git revision holds the record that fits its listing."""
    written = write(space, tree)
    _helper_commit(space, *written.files)
    return write(space, _helper_overcounted(tree))


# The first step of a remedy that runs in process, taken on the record a case wrote
type _Step = Callable[
    [gc_project.Workspace, listing.HashedDirectory, _Record, click.testing.CliRunner], None
]


def _helper_give_access_back_to_the_cache_copy(
    space: gc_project.Workspace,
    tree: listing.HashedDirectory,
    written: _Record,
    runner: click.testing.CliRunner,
) -> None:
    """Give read access back to the cache's listing object."""
    _helper_cache_copy(space, tree).chmod(0o444)


def _helper_give_access_back_to_the_cache_prefix(
    space: gc_project.Workspace,
    tree: listing.HashedDirectory,
    written: _Record,
    runner: click.testing.CliRunner,
) -> None:
    """Give read and search access back to the cache prefix directory of the listing object."""
    _helper_cache_copy(space, tree).parent.chmod(0o755)


def _helper_give_access_back_to_the_committed_copy(
    space: gc_project.Workspace,
    tree: listing.HashedDirectory,
    written: _Record,
    runner: click.testing.CliRunner,
) -> None:
    """Give read access back to the committed listing, which the refusal names."""
    written.committed.chmod(0o444)


def _helper_check_out_the_listing(
    space: gc_project.Workspace,
    tree: listing.HashedDirectory,
    written: _Record,
    runner: click.testing.CliRunner,
) -> None:
    """`git checkout <revision> -- <file>` of the committed listing."""
    _helper_git(space, "checkout", "HEAD", "--", str(written.committed))


def _helper_check_out_the_record(
    space: gc_project.Workspace,
    tree: listing.HashedDirectory,
    written: _Record,
    runner: click.testing.CliRunner,
) -> None:
    """`git checkout <revision> -- <file>` of the record, from the revision that fits."""
    _helper_git(space, "checkout", "HEAD", "--", *(str(path) for path in written.files))


def _helper_restore_the_listing_from_a_backup(
    space: gc_project.Workspace,
    tree: listing.HashedDirectory,
    written: _Record,
    runner: click.testing.CliRunner,
) -> None:
    """Put the listing back in the cache from a backup."""
    listing.store_object(space["object_root"], tree["record"]["hash"], tree["data"])


def _helper_remove_the_cache_copy(
    space: gc_project.Workspace,
    tree: listing.HashedDirectory,
    written: _Record,
    runner: click.testing.CliRunner,
) -> None:
    """Remove the cache's copy of the listing, which the refusal names."""
    _helper_take_out_of_the_cache(space, tree)


def _helper_move_the_committed_copy_aside(
    space: gc_project.Workspace,
    tree: listing.HashedDirectory,
    written: _Record,
    runner: click.testing.CliRunner,
) -> None:
    """Rename the committed listing to an unused name in the same directory."""
    written.committed.rename(written.committed.with_name(f"{written.committed.name}.aside"))


def _helper_track_again(
    space: gc_project.Workspace,
    tree: listing.HashedDirectory,
    written: _Record,
    runner: click.testing.CliRunner,
) -> None:
    """`pivot track --force data`, which writes the `.pvt` and its listing again."""
    result = runner.invoke(cli.cli, ["track", "--force", "data"])
    assert result.exit_code == 0, result.output


def _helper_move_the_committed_copy_aside_and_track_again(
    space: gc_project.Workspace,
    tree: listing.HashedDirectory,
    written: _Record,
    runner: click.testing.CliRunner,
) -> None:
    """Rename what is at the committed listing's path aside, then track the directory again."""
    _helper_move_the_committed_copy_aside(space, tree, written, runner)
    _helper_track_again(space, tree, written, runner)


def _helper_remove_the_record(
    space: gc_project.Workspace,
    tree: listing.HashedDirectory,
    written: _Record,
    runner: click.testing.CliRunner,
) -> None:
    """The last way out for a lock, and the first step for a workspace link: remove it."""
    for path in written.files:
        path.unlink()


def _helper_remove_the_pvt_and_its_listing(
    space: gc_project.Workspace,
    tree: listing.HashedDirectory,
    written: _Record,
    runner: click.testing.CliRunner,
) -> None:
    """The last way out for a `.pvt`: remove it and the `.pvt.listing` beside it."""
    _helper_remove_the_record(space, tree, written, runner)
    written.committed.unlink(missing_ok=True)


def _helper_take_no_step(
    space: gc_project.Workspace,
    tree: listing.HashedDirectory,
    written: _Record,
    runner: click.testing.CliRunner,
) -> None:
    """No step of the row runs in process: each needs a newer pivot, or a pipeline run that
    replaces or drops the record."""


_U = gc._ListingCause.UNAVAILABLE
_OB = gc._ListingCause.OTHER_BYTES
_C = gc._ListingCause.COLLISION
_M = gc._ListingCause.MISMATCH

# The reasons a refusal gives, with the fields ``_RefusalCase.reason`` names
_UNREADABLE = (
    "{record} records the directory {hash}, whose listing cannot be read: {denied}: {cache}"
)
_MISSING = (
    "{record} records the directory {hash}, and no readable listing of it is in the cache "
    + "({cache}) or committed in this project; its files are unknown"
)
_COMMITTED_UNREADABLE = (
    f"{_MISSING}; these committed listing files of this project cannot be read: {{committed}}"
)
_OTHER_HASH = (
    "{record} records the directory {hash}: {cache}: its bytes hash to {other}, not to the "
    + "directory hash {hash}"
)
_UNUSABLE = (
    "{record} records the directory {hash}: the listing's bytes hash to that directory, but this "
    + "pivot cannot use it: "
)
_OVERCOUNT = (
    _UNUSABLE + "{cache}: lists 2 files of 18 bytes, but the record holds 3 files of 18 bytes"
)
_PVT_MISSING = (
    "{record} records the directory {hash}: No listing for directory {hash}: neither {committed} "
    + "nor the cache object {hash} exists"
)
_PVT_OVERCOUNT = (
    _UNUSABLE
    + "{committed}: lists 2 files of 18 bytes, but its lock or .pvt records 3 files of 18 bytes"
)


class _RefusalCase(NamedTuple):
    """A record whose directory's listing breaks one way, and the row of the decision table of
    listing refusals it is in each layout it runs in."""

    kind: gc._RecordKind
    name: str
    """How the listing breaks, as the test's id names it."""
    write: _WriteRecord
    break_listing: _BreakListing
    cause: gc._ListingCause
    """The cause the refusal gives, which chooses its remedy with ``kind``."""
    reason: str
    """What the refusal's reason says: ``{record}`` is ``_Record.name``, ``{hash}`` the
    directory's hash, ``{cache}`` the cache's listing object, ``{committed}``
    ``_Record.committed``, ``{denied}`` the text of EACCES and ``{other}`` the hash of
    ``_OTHER_BYTES``."""
    step: _Step
    after: gc._ListingCause | None
    """The cause of the refusal after ``step``, or None when the collection then exits 0."""
    rows: dict[str, str]
    """The row of the table in each layout the case runs in."""


_REFUSAL_CASES = (
    _RefusalCase(
        kind="lock",
        name="unreadable",
        write=_helper_write_lock,
        break_listing=_helper_lock_out_the_cache_copy,
        cause=_U,
        reason=_UNREADABLE,
        step=_helper_give_access_back_to_the_cache_copy,
        after=None,
        rows={"default": "L1", "moved": "L1"},
    ),
    _RefusalCase(
        kind="lock",
        name="committed-unreadable",
        write=_helper_write_lock,
        break_listing=_helper_lock_out_the_committed_copy,
        cause=_U,
        reason=_COMMITTED_UNREADABLE,
        step=_helper_give_access_back_to_the_committed_copy,
        after=None,
        rows={"default": "L1b", "moved": "L1b"},
    ),
    _RefusalCase(
        kind="lock",
        name="in-git",
        write=_helper_write_lock,
        break_listing=_helper_keep_a_copy_in_git,
        cause=_U,
        reason=_MISSING,
        step=_helper_check_out_the_listing,
        after=None,
        rows={"default": "L3", "moved": "L3"},
    ),
    _RefusalCase(
        kind="lock",
        name="missing",
        write=_helper_write_lock,
        break_listing=_helper_lose_every_copy,
        cause=_U,
        reason=_MISSING,
        step=_helper_remove_the_record,
        after=None,
        rows={"default": "L5", "moved": "L5", "moved-older-lock": "L6b"},
    ),
    _RefusalCase(
        kind="lock",
        name="other-bytes",
        write=_helper_write_lock,
        break_listing=_helper_replace_the_cache_copy,
        cause=_OB,
        reason=_OTHER_HASH,
        step=_helper_remove_the_cache_copy,
        after=None,
        rows={"default": "L9", "moved": "L9"},
    ),
    _RefusalCase(
        kind="lock",
        name="other-bytes-only-copy",
        write=_helper_write_lock,
        break_listing=_helper_replace_the_only_copy,
        cause=_OB,
        reason=_OTHER_HASH,
        step=_helper_remove_the_cache_copy,
        after=_U,
        rows={"default": "L10", "moved": "L10"},
    ),
    _RefusalCase(
        kind="lock",
        name="count",
        write=_helper_write_lock,
        break_listing=_helper_overcount_after_a_revision,
        cause=_M,
        reason=_OVERCOUNT,
        step=_helper_check_out_the_record,
        after=None,
        rows={"default": "L11", "moved": "L11c", "moved-older-lock": "L11b"},
    ),
    _RefusalCase(
        kind="lock",
        name="undecodable",
        write=_helper_write_lock,
        break_listing=_helper_forge_the_listing,
        cause=_M,
        reason=_UNUSABLE + "{cache}: line 1: bad hash 'not'",
        step=_helper_take_no_step,
        after=_M,
        rows={"default": "L12", "moved": "L12"},
    ),
    _RefusalCase(
        kind="row",
        name="unreadable",
        write=_helper_write_row,
        break_listing=_helper_lock_out_the_cache_copy,
        cause=_U,
        reason=_UNREADABLE,
        step=_helper_give_access_back_to_the_cache_copy,
        after=None,
        rows={"default": "R1", "moved": "R1"},
    ),
    _RefusalCase(
        kind="row",
        name="committed-unreadable",
        write=_helper_write_row,
        break_listing=_helper_lock_out_the_committed_copy,
        cause=_U,
        reason=_COMMITTED_UNREADABLE,
        step=_helper_give_access_back_to_the_committed_copy,
        after=None,
        rows={"default": "R1", "moved": "R1"},
    ),
    _RefusalCase(
        kind="row",
        name="in-git",
        write=_helper_write_row,
        break_listing=_helper_keep_a_copy_in_git,
        cause=_U,
        reason=_MISSING,
        step=_helper_check_out_the_listing,
        after=None,
        rows={"default": "R2", "moved": "R3"},
    ),
    _RefusalCase(
        kind="row",
        name="missing",
        write=_helper_write_row,
        break_listing=_helper_lose_every_copy,
        cause=_U,
        reason=_MISSING,
        step=_helper_restore_the_listing_from_a_backup,
        after=None,
        rows={"default": "R2", "moved": "R3"},
    ),
    _RefusalCase(
        kind="row",
        name="other-bytes",
        write=_helper_write_row,
        break_listing=_helper_replace_the_cache_copy,
        cause=_OB,
        reason=_OTHER_HASH,
        step=_helper_remove_the_cache_copy,
        after=_U,
        rows={"default": "R4", "moved": "R4"},
    ),
    _RefusalCase(
        kind="row",
        name="count",
        write=_helper_write_row,
        break_listing=_helper_overcount,
        cause=_M,
        reason=_OVERCOUNT,
        step=_helper_take_no_step,
        after=_M,
        rows={"default": "R5", "moved": "R6"},
    ),
    _RefusalCase(
        kind="row",
        name="undecodable",
        write=_helper_write_row,
        break_listing=_helper_forge_the_listing,
        cause=_M,
        reason=_UNUSABLE + "{cache}: line 1: bad hash 'not'",
        step=_helper_take_no_step,
        after=_M,
        rows={"default": "R5", "moved": "R6"},
    ),
    _RefusalCase(
        kind="pvt",
        name="unreadable",
        write=_helper_write_pvt,
        break_listing=_helper_lock_out_the_cache_copy,
        cause=_U,
        reason="{record} records the directory {hash}: {cache}: cannot be read ([Errno "
        + str(errno.EACCES)
        + "] {denied}: '{cache}')",
        step=_helper_give_access_back_to_the_cache_copy,
        after=None,
        rows={"default": "P1", "moved": "P1"},
    ),
    _RefusalCase(
        kind="pvt",
        name="prefix-unreadable",
        write=_helper_write_pvt,
        break_listing=_helper_lock_out_the_cache_prefix,
        cause=_U,
        reason=_UNREADABLE,
        step=_helper_give_access_back_to_the_cache_prefix,
        after=None,
        rows={"default": "P1", "moved": "P1"},
    ),
    _RefusalCase(
        kind="pvt",
        name="committed-unreadable",
        write=_helper_write_pvt,
        break_listing=_helper_lock_out_the_committed_copy,
        cause=_U,
        reason="{record} records the directory {hash}: {committed}: cannot be read ({denied})",
        step=_helper_give_access_back_to_the_committed_copy,
        after=None,
        rows={"default": "P1", "moved": "P1"},
    ),
    _RefusalCase(
        kind="pvt",
        name="in-git",
        write=_helper_write_pvt,
        break_listing=_helper_keep_a_copy_in_git,
        cause=_U,
        reason=_PVT_MISSING,
        step=_helper_check_out_the_listing,
        after=None,
        rows={"default": "P3", "moved": "P3"},
    ),
    _RefusalCase(
        kind="pvt",
        name="other-committed-bytes-beside-its-directory",
        write=_helper_write_pvt_beside_its_directory,
        break_listing=_helper_replace_the_committed_copy,
        cause=_U,
        reason="{record} records the directory {hash}: {committed}: its bytes hash to {other}, "
        + "not to the directory hash {hash} its lock or .pvt records",
        step=_helper_move_the_committed_copy_aside_and_track_again,
        after=None,
        rows={"default": "P4", "moved": "P4"},
    ),
    _RefusalCase(
        kind="pvt",
        name="missing",
        write=_helper_write_pvt,
        break_listing=_helper_lose_every_copy,
        cause=_U,
        reason=_PVT_MISSING,
        step=_helper_remove_the_pvt_and_its_listing,
        after=None,
        rows={"default": "P5", "moved": "P5"},
    ),
    _RefusalCase(
        kind="pvt",
        name="other-bytes",
        write=_helper_write_pvt,
        break_listing=_helper_replace_the_cache_copy,
        cause=_OB,
        reason=_OTHER_HASH + " its lock or .pvt records",
        step=_helper_remove_the_cache_copy,
        after=None,
        rows={"default": "P6", "moved": "P6"},
    ),
    _RefusalCase(
        kind="pvt",
        name="collision",
        write=_helper_write_pvt,
        break_listing=_helper_forge_the_committed_copy,
        cause=_C,
        reason="{record} records the directory {hash}: {committed}: its bytes differ from the "
        + "canonical cache listing {cache}, though both hash to directory {hash}; refuse an "
        + "XXH64 collision",
        step=_helper_move_the_committed_copy_aside,
        after=None,
        rows={"default": "P7", "moved": "P7"},
    ),
    _RefusalCase(
        kind="pvt",
        name="count-beside-its-directory",
        write=_helper_write_pvt_beside_its_directory,
        break_listing=_helper_overcount,
        cause=_M,
        reason=_PVT_OVERCOUNT,
        step=_helper_track_again,
        after=None,
        rows={"default": "P8", "moved": "P8"},
    ),
    _RefusalCase(
        kind="pvt",
        name="count-stale-committed",
        write=_helper_write_pvt_beside_its_directory,
        break_listing=_helper_overcount_beside_other_committed_bytes,
        cause=_M,
        reason=_UNUSABLE
        + "cache object {hash}: lists 2 files of 18 bytes, but its lock or .pvt records 3 files "
        + "of 18 bytes",
        step=_helper_move_the_committed_copy_aside_and_track_again,
        after=None,
        rows={"default": "P8b", "moved": "P8b"},
    ),
    _RefusalCase(
        kind="pvt",
        name="count",
        write=_helper_write_pvt,
        break_listing=_helper_overcount_after_a_revision,
        cause=_M,
        reason=_PVT_OVERCOUNT,
        step=_helper_check_out_the_record,
        after=None,
        rows={"default": "P9", "moved": "P9"},
    ),
    _RefusalCase(
        kind="pvt",
        name="undecodable",
        write=_helper_write_pvt,
        break_listing=_helper_forge_the_listing,
        cause=_M,
        reason=_UNUSABLE + "cache object {hash}: line 1: bad hash 'not'",
        step=_helper_take_no_step,
        after=_M,
        rows={"default": "P9", "moved": "P9"},
    ),
    _RefusalCase(
        kind="link",
        name="missing",
        write=_helper_write_link,
        break_listing=_helper_lose_every_copy,
        cause=_U,
        reason="the workspace link {record} names the directory tree {hash}, and no readable "
        + "listing of it is in the cache ({cache}) or committed in this project; its files are "
        + "unknown",
        step=_helper_remove_the_record,
        after=None,
        rows={"default": "T1", "moved": "T1"},
    ),
    _RefusalCase(
        kind="link",
        name="other-bytes",
        write=_helper_write_link,
        break_listing=_helper_replace_the_cache_copy,
        cause=_OB,
        reason="{cache}: its bytes hash to {other}, not to the directory hash {hash} of the tree "
        + "the workspace link {record} names",
        step=_helper_remove_the_record,
        after=None,
        rows={"default": "T1", "moved": "T1"},
    ),
    _RefusalCase(
        kind="link",
        name="undecodable",
        write=_helper_write_link,
        break_listing=_helper_forge_the_listing,
        cause=_M,
        reason="{cache}, the listing of the tree the workspace link {record} names: line 1: bad "
        + "hash 'not'",
        step=_helper_remove_the_record,
        after=None,
        rows={"default": "T2", "moved": "T2"},
    ),
)

# The steps of each remedy a refusal must keep, by its kind of record and cause. A remedy for an
# unavailable listing gives access back to the path the refusal names.
_ACCESS_BACK_PINNED = "give access back to the path named above"
_LOCK_STEPS_PINNED = (
    "When `pivot status` reads such a stage",
    "or the directory `.pivot/stages` when every lock there is older",
    "A lock in `.pivot/stages` can also be the current one",
    "`pivot status` then names no older lock for it. If no copy is left,",
    "If no copy is left and no pipeline declares the lock's stage",
    "A run-cache row of the same stage can still name that directory",
)
_ROW_STEPS_PINNED = (
    "No command removes one run-cache row yet",
    "It drops rows only in the state directory the run uses",
)
_PVT_STEPS_PINNED = (
    "`pivot pull --all` fetches the listing of every tracked directory",
    "to an unused name in the same directory",
    "with the directory present, `pivot track --force <path>` writes its current listing again",
    "If the directory is gone and no copy is left",
)
_TREE_LINK_PINNED = ("Remove the workspace link named above",)
_REMEDY_PINS: dict[tuple[str, gc._ListingCause], tuple[str, ...]] = {
    ("lock", _U): (_ACCESS_BACK_PINNED, *_LOCK_STEPS_PINNED),
    ("lock", _OB): _LOCK_STEPS_PINNED,
    ("lock", _M): (
        "Otherwise the lock is wrong: keep the listing",
        "reads a stage whose lock in `.pivot/stages` is older, it names that lock",
    ),
    ("row", _U): (_ACCESS_BACK_PINNED, *_ROW_STEPS_PINNED),
    ("row", _OB): _ROW_STEPS_PINNED,
    ("row", _M): ("Otherwise the row is wrong: keep the listing", *_ROW_STEPS_PINNED),
    ("pvt", _U): (_ACCESS_BACK_PINNED, *_PVT_STEPS_PINNED),
    ("pvt", _OB): _PVT_STEPS_PINNED,
    ("pvt", _C): (
        "an XXH64 collision, or a forged file",
        "Keep both until you know which one lists the directory's files",
    ),
    ("pvt", _M): (
        "Otherwise the `.pvt` is wrong",
        "`pivot track --force <path>` writes the `.pvt` and its listing again",
        "first rename that file to an unused name in the same directory",
    ),
    ("link", _U): (_ACCESS_BACK_PINNED, *_TREE_LINK_PINNED),
    ("link", _OB): _TREE_LINK_PINNED,
    ("link", _M): (
        "this pivot cannot decode it",
        "Otherwise remove the workspace link named above",
    ),
}

# Whether a lock of the test's stage is in `state/stages`, for each row whose meaning turns on
# it: the stage's lock in `.pivot/stages` is then an older one (L6b, L11b), else its current
# one (L11c)
_STATE_STAGES_LOCK = {"L6b": True, "L11b": True, "L11c": False}

_ROOT_READS_ANY_MODE = pytest.mark.skipif(
    os.geteuid() == 0, reason="root reads and searches whatever the mode"
)
_LOCKED_OUT = (
    _helper_lock_out_the_cache_copy,
    _helper_lock_out_the_cache_prefix,
    _helper_lock_out_the_committed_copy,
)
_REFUSAL_PARAMS = [
    pytest.param(
        case,
        layout,
        id=f"{row}-{case.kind}-{case.name}-{layout}",
        marks=[_ROOT_READS_ANY_MODE] if case.break_listing in _LOCKED_OUT else [],
    )
    for case in _REFUSAL_CASES
    for layout, row in case.rows.items()
]


def _helper_outcome(result: click.testing.Result) -> tuple[int, list[str]]:
    """A collection's exit code and each listing remedy its output names."""
    flat = " ".join(result.output.split())
    return result.exit_code, [r for r in _LISTING_REMEDIES if " ".join(r.split()) in flat]


def _helper_expected_outcome(
    kind: gc._RecordKind, after: gc._ListingCause | None
) -> tuple[int, list[str]]:
    """What ``_helper_outcome`` reads after a case's step: exit 0 and no remedy, or exit 1 and
    the remedy of a refusal of ``after``."""
    if after is None:
        return 0, []
    return 1, [gc._listing_remedy(kind, after)]


@pytest.mark.parametrize(("case", "layout"), _REFUSAL_PARAMS)
def test_gc_listing_refusal_by_kind_and_cause(
    workspace: gc_project.Workspace,
    runner: click.testing.CliRunner,
    case: _RefusalCase,
    layout: str,
) -> None:
    """Each row of the decision table of listing refusals that runs in process: a stage lock, a
    run-cache row, a `.pvt` or a workspace link names a directory whose listing a collection
    cannot use, in the default layout and after `core.state_dir` moved. The run refuses,
    removes nothing, names the record and says why, and gives the remedy
    ``gc._listing_remedy`` chooses for that kind of record and that cause. The first of its
    steps that runs in process then lets the next collection go on, or gives the refusal the
    row says it gives."""
    _LAYOUTS[layout](workspace)
    tree = gc_project.publish_tree(workspace, "listing")
    gc_project.publish(workspace, "unnamed")
    written = case.break_listing(workspace, tree, case.write)
    row = case.rows[layout]
    if row in _STATE_STAGES_LOCK:
        current = workspace["root"] / "state" / "stages" / f"{gc_project.STAGE}.lock"
        assert current.exists() is _STATE_STAGES_LOCK[row], f"{row} is not the layout it names"
    before = (gc_project.keys(workspace), gc_project.trees(workspace))

    result = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 1, result.output
    flat = " ".join(result.output.split())
    reason = case.reason.format(
        record=written.name,
        hash=tree["record"]["hash"],
        cache=_helper_cache_copy(workspace, tree),
        committed=written.committed,
        denied=os.strerror(errno.EACCES),
        other=listing.digest(_OTHER_BYTES),
    )
    assert reason in flat, result.output
    if case.reason == _COMMITTED_UNREADABLE:
        # Each committed listing that cannot be read is named once, though a stages
        # directory's listing is found by the walk of its state directory and of the project
        assert flat.count(str(written.committed)) == 1, result.output
    remedy = gc._listing_remedy(case.kind, case.cause)
    assert flat.endswith(f"{' '.join(remedy.split())} Nothing was removed."), result.output
    _helper_assert_listing_remedy(flat, remedy)
    assert " ".join(gc.REMEDY_ACCESS.split()) not in flat, "a readable project's remedy is named"
    for phrase in _REMEDY_PINS[(case.kind, case.cause)]:
        assert phrase in flat, result.output
    assert (gc_project.keys(workspace), gc_project.trees(workspace)) == before, "a refusal removed"

    case.step(workspace, tree, written, runner)
    again = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert _helper_outcome(again) == _helper_expected_outcome(case.kind, case.after), again.output


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a file at mode 0o000")
def test_gc_refuses_a_row_whose_listing_is_lost_after_the_prune_with_the_row_remedy(
    workspace: gc_project.Workspace,
    runner: click.testing.CliRunner,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A confirmed run re-reads the run-cache rows after its history prune
    (``gc.reread_run_cache``). A row the prune keeps, whose directory's listing became
    unreadable after the records were read, refuses there with the run-cache row's remedy, and
    nothing is removed."""
    tree = gc_project.publish_tree(workspace, "row-surviving-prune")
    gc_project.publish(workspace, "unnamed")
    (workspace["state_dir"] / "config.yaml").write_text("core:\n  run_history_retention: 1\n")
    gc_project.record_runs(workspace, gc_project.AGED_RUNS)
    gc_project.write_run_cache_row(workspace, tree["record"], "20260101_000006_0000000c")
    listing_path = cache.get_cache_path(workspace["object_root"], tree["record"]["hash"])
    mode = stat.S_IMODE(listing_path.stat().st_mode)
    before = (gc_project.keys(workspace), gc_project.trees(workspace))
    real_apply_prune = gc_cli._apply_prune
    pruned = list[int]()

    def prune_then_lose_the_listing(state_dir: pathlib.Path, retention: int) -> int:
        pruned.append(real_apply_prune(state_dir, retention))
        listing_path.chmod(0o000)
        return pruned[-1]

    monkeypatch.setattr(gc_cli, "_apply_prune", prune_then_lose_the_listing)
    try:
        result = gc_project.run(runner, "--yes", "--grace-hours", "0")
    finally:
        listing_path.chmod(mode)

    assert pruned == [2], "the real prune did not drop two runs before the listing was lost"
    assert result.exit_code == 1, result.output
    flat = " ".join(result.output.split())
    assert f"{os.strerror(errno.EACCES)}: {listing_path}" in flat, result.output
    _helper_assert_listing_remedy(flat, gc.REMEDY_ROW_LISTING)
    assert (gc_project.keys(workspace), gc_project.trees(workspace)) == before, "a refusal removed"


def test_gc_refuses_a_committed_listing_written_again_since_it_was_hashed_as_unavailable(
    workspace: gc_project.Workspace,
) -> None:
    """A collection hashes each committed listing once, the first time the cache lacks a
    listing a record or a workspace link names (``gc._Listings``), and reads its bytes again
    for each record. A run that writes the file again in between leaves bytes that no longer
    hash to the directory. They are a committed file's, not the cache's, so the refusal is
    ``UNAVAILABLE``, never the ``OTHER_BYTES`` whose remedy removes the cache's copy, and its
    reason is the hash refusal naming the file."""
    tree = gc_project.publish_tree(workspace, "listing")
    _helper_take_out_of_the_cache(workspace, tree)
    committed = _helper_stage_listing(workspace)
    listing.write(committed, tree["data"])
    lock_path = workspace["stages_dir"] / f"{gc_project.STAGE}.lock"
    link = workspace["root"] / "data" / "demo" / "out"
    listings = gc._Listings(workspace["object_root"])
    listings.add(committed)
    assert listings.members(tree["record"], lock_path) == tree["listing"]
    committed.write_bytes(_OTHER_BYTES)
    directory = tree["record"]["hash"]
    other = listing.digest(_OTHER_BYTES)

    with pytest.raises(gc._ListingRefusalError) as by_record:
        listings.members(tree["record"], lock_path)
    with pytest.raises(gc._ListingRefusalError) as by_link:
        listings.members_by_key(directory, link)

    assert by_record.value.cause is gc._ListingCause.UNAVAILABLE
    assert str(by_record.value) == (
        f"{lock_path} records the directory {directory}: {committed}: its bytes hash to {other}, "
        + f"not to the directory hash {directory}"
    )
    assert by_link.value.cause is gc._ListingCause.UNAVAILABLE
    assert str(by_link.value) == (
        f"{committed}: its bytes hash to {other}, not to the directory hash {directory} of the "
        + f"tree the workspace link {link} names"
    )
