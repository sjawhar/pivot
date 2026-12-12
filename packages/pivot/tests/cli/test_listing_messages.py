from __future__ import annotations

import errno
import json
import os
import shutil
import subprocess
from typing import TYPE_CHECKING, NamedTuple

import pytest
import xxhash
import yaml

from pivot import run_history, types
from pivot.storage import cache, state
from tests import helpers, xxh64_forge

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable

_TRACKED = "data/d"
_LISTING = "data/d.pvt.listing"
_ASIDE = "d-aside"
_NOT_A_LISTING = b"not a listing\n"
_NOT_A_LISTING_HASH = xxhash.xxh64(_NOT_A_LISTING).hexdigest()

# The words of each remedy step a test checks, spelled here and never read from a REMEDY
# constant, so the test fails where the printed remedy lacks the step.
_SHARED_STEP = "`git checkout <the revision its lock or .pvt came from> -- <file>`"
_REPRO_STEP = "`pivot repro --force <stage>`"
_RENAME_STEP = "to an unused name in the same directory"
_DIRECTORY_PRESENT = "with the directory present"
_TRACK_STEP = "`pivot track --force <path>`"
_LISTING_WRITTEN = "writes its listing again"
_REMOVE_CACHE_COPY = "Remove the cache's copy"
_KEEP_BOTH = "Keep both"
_UNTIL_KNOWN = "until you know which one lists the directory's files"
_MOVE_ASIDE = "move the other one aside"
_CACHE_COPY_OUT = "the cache's copy out of the cache"
_PULL_SENTENCE = "`pivot pull` fetches the cache's copy of a listing a remote holds. "

# The class remedy's steps, in the order it gives them: restore the committed listing; else
# rewrite a stage's; else rename what is at a tracked directory's listing path, then track it.
_RESTORE_STEPS = (
    _SHARED_STEP,
    _REPRO_STEP,
    _RENAME_STEP,
    _DIRECTORY_PRESENT,
    _TRACK_STEP,
    _LISTING_WRITTEN,
)
# The collision remedy's steps after `Keep both`, in its order: either copy may be moved aside.
_COLLISION_STEPS = (
    _UNTIL_KNOWN,
    _MOVE_ASIDE,
    f"the committed file {_RENAME_STEP}",
    _CACHE_COPY_OUT,
)
# The record mismatch remedy's steps, in the order it gives them: a newer pivot's listing first;
# else, the record being wrong, restore the lock or .pvt itself and check the directory out from
# it; else rewrite a stage's lock, or, with a tracked directory present, track it again.
_LISTING_IS_THE_DIRECTORYS = "The listing is the directory's"
_NEWER_PIVOT = "If a newer pivot wrote the listing"
_RECORD_WRONG = "the record is wrong"
_RECORD_STEP = "`git checkout <the revision the lock or .pvt came from> -- <the lock or .pvt>`"
_CHECKOUT_STEP = "`pivot checkout <path>`"
_LOCK_REWRITTEN = "rewrites a stage's lock"
_TRACKED_PRESENT = "with a tracked directory present"
_PVT_REWRITTEN = "rewrites its `.pvt`"
_RECORD_STEPS = (
    _NEWER_PIVOT,
    _RECORD_WRONG,
    _RECORD_STEP,
    _CHECKOUT_STEP,
    _REPRO_STEP,
    _LOCK_REWRITTEN,
    _TRACKED_PRESENT,
    _TRACK_STEP,
    _PVT_REWRITTEN,
)
# The words of the steps that put a listing right: after a record mismatch they leave the wrong
# record as it is.
_LISTING_STEPS = (_SHARED_STEP, _RENAME_STEP, _LISTING_WRITTEN, _REMOVE_CACHE_COPY)

_PIPELINE = """\
import pathlib
import tempfile
from typing import TypedDict

from pivot import Pipeline, stage


class Made(TypedDict):
    tree: pathlib.Path


@stage
def make(seed: str) -> Made:
    out = pathlib.Path(tempfile.mkdtemp()) / "tree"
    out.mkdir()
    (out / "b.txt").write_text(seed)
    return {"tree": out}


with Pipeline("p") as pipeline:
    make(pipeline.input("seed.txt"))
"""
_STAGE_LOCK = ".pivot/stages/p/make.lock"

# So wide a console prints each line a stage logs on one line.
_WIDE = {"COLUMNS": "1000"}


class _Project(NamedTuple):
    """A committed project that tracks ``data/d``, and the home its commands run with."""

    root: pathlib.Path
    home: pathlib.Path
    record: str
    """The directory hash ``data/d.pvt`` records."""
    cache_object: pathlib.Path
    """The cache's listing object at ``record``."""


def _cache_object(root: pathlib.Path, record: str) -> pathlib.Path:
    return cache.get_cache_path(root / ".pivot" / "cache" / "files", record)


def _project(tmp_path: pathlib.Path, files: dict[str, str], *commands: tuple[str, ...]) -> _Project:
    """A git project holding ``files``, with ``data/d/a.txt`` tracked by `pivot track data/d`,
    each of ``commands`` run, and everything committed."""
    root, home = helpers.git_project(tmp_path)
    root = root.resolve()
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    (root / _TRACKED).mkdir(parents=True)
    (root / _TRACKED / "a.txt").write_text("hello\n")
    helpers.ok(helpers.run_pivot(root, home, "track", _TRACKED))
    for args in commands:
        helpers.ok(helpers.run_pivot(root, home, *args))
    helpers.ok(helpers.run_cli(root, home, "git", "add", "-A"))
    helpers.ok(helpers.run_cli(root, home, "git", "commit", "-qm", "init"))
    record = str(yaml.safe_load((root / f"{_TRACKED}.pvt").read_text())["hash"])
    return _Project(root, home, record, _cache_object(root, record))


def _tracked_project(tmp_path: pathlib.Path) -> _Project:
    return _project(tmp_path, {})


def _pipeline_project(tmp_path: pathlib.Path) -> _Project:
    """``_tracked_project`` with ``_PIPELINE`` run once, its lock and listing committed."""
    files = {
        "pipeline.py": _PIPELINE,
        "data/raw/seed.txt": "seed\n",
        ".gitignore": "/data/p/\n__pycache__/\n",
    }
    return _project(tmp_path, files, ("repro",))


def _stage_output(project: _Project) -> tuple[types.DirHash, pathlib.Path]:
    """The directory record ``p/make``'s lock holds for its output, and the output's path."""
    (out,) = yaml.safe_load((project.root / _STAGE_LOCK).read_text())["records"]["outs"]
    record = types.DirHash(hash=str(out["listing"]), size=out["size"], nfiles=out["nfiles"])
    return record, project.root / str(out["path"])


def _pivot(project: _Project, *args: str) -> subprocess.CompletedProcess[str]:
    """Run the installed `pivot` in ``project``, on a console wide enough (``_WIDE``)."""
    return helpers.run_pivot(project.root, project.home, *args, extra_env=_WIDE)


def _run(project: _Project, *argv: str) -> subprocess.CompletedProcess[str]:
    """Run a step a remedy names (``rm``, ``mv``, ``git``, the installed `pivot`) in ``project``."""
    return helpers.run_cli(project.root, project.home, *argv, stdin=subprocess.DEVNULL)


def _restore_warnings(result: subprocess.CompletedProcess[str]) -> list[str]:
    """Each `Cannot restore` warning `pivot checkout` printed on stderr."""
    return helpers.restore_warnings(result.stderr)


def _failed_rows(result: subprocess.CompletedProcess[str]) -> list[str]:
    """``name: status: reason`` of each row `pivot verify --json` printed that did not pass."""
    return [
        f"{row['name']}: {row['status']}: {row['reason']}"
        for row in json.loads(result.stdout)["stages"]
        if row["status"] != "passed"
    ]


def _error_and_tip(result: subprocess.CompletedProcess[str]) -> list[str]:
    """Each ``Error:`` and ``Tip:`` line of stderr, a bare ``Tip:`` too: an error that reached
    the CLI, and its tip."""
    return [line for line in result.stderr.splitlines() if line.startswith(("Error:", "Tip:"))]


def _report(result: subprocess.CompletedProcess[str]) -> list[str]:
    """Each line of the stage report `pivot repro` printed on stdout, without its indent."""
    return [line.lstrip() for line in result.stdout.splitlines()]


def _settle_warnings(result: subprocess.CompletedProcess[str]) -> list[str]:
    """Each distinct line `pivot repro` printed on stderr, however often a decision repeats it.
    The coordinator decides and restores each stage (``executor.settle``), so a warning of a
    stage's decision or restore is printed there, beside the run's own lines, and not in the
    stage's report."""
    return list(dict.fromkeys(result.stderr.splitlines()))


def _remedy(messages: list[str], refusal: str) -> str:
    """The rest of the one message of ``messages`` that starts with ``refusal``: the remedy that
    follows the refusal."""
    bearing = [message for message in messages if message.startswith(refusal)]
    assert len(bearing) == 1, (refusal, messages)
    return bearing[0].removeprefix(refusal)


def _in_order_on_one_line(remedy: str, *steps: str) -> bool:
    """Whether ``remedy`` gives each of ``steps`` after the one before it, with no line break up
    to the last: a console line holds none, but a JSON reason can."""
    end = 0
    for step in steps:
        start = remedy.find(step, end)
        if start < 0:
            return False
        end = start + len(step)
    return "\n" not in remedy[:end]


def _restores_the_committed_listing(remedy: str) -> bool:
    """Whether ``remedy`` is the class remedy, ``CorruptListingError.REMEDY``: its steps, from
    the shared one to the listing written again, and no word of the cache copy's own remedy."""
    return (
        remedy.startswith(_SHARED_STEP)
        and _in_order_on_one_line(remedy, *_RESTORE_STEPS)
        and _REMOVE_CACHE_COPY not in remedy
    )


def _removes_the_cache_copy(remedy: str) -> bool:
    """Whether ``remedy`` is ``CachedListingHashError.REMEDY``: the removal of the cache's copy,
    then the class remedy's steps."""
    return remedy.startswith(_REMOVE_CACHE_COPY) and _in_order_on_one_line(remedy, *_RESTORE_STEPS)


def _keeps_both(remedy: str) -> bool:
    """Whether ``remedy`` is ``ListingCollisionError.REMEDY``: keep both copies until one is known
    to be the listing, then move the other aside, the committed file or the cache's copy."""
    return remedy.startswith(_KEEP_BOTH) and _in_order_on_one_line(remedy, *_COLLISION_STEPS)


def _restores_the_record(remedy: str) -> bool:
    """Whether ``remedy`` is ``ListingRecordMismatchError.REMEDY``: the listing is the
    directory's, so after a newer pivot's listing its steps restore or rewrite the record that
    names it, the lock or `.pvt`, and none of them puts the listing right."""
    return (
        remedy.startswith(_LISTING_IS_THE_DIRECTORYS)
        and _in_order_on_one_line(remedy, *_RECORD_STEPS)
        and not [words for words in _LISTING_STEPS if words in remedy]
    )


def _names(project: _Project, unreadable: pathlib.Path | None = None) -> dict[str, object]:
    """The names an expected line is formatted with."""
    return {
        "root": project.root,
        "record": project.record,
        "object": project.cache_object if unreadable is None else unreadable,
        "other": _NOT_A_LISTING_HASH,
        "denied": os.strerror(errno.EACCES),
        "outside": project.root.parent / "cache-copy.listing",
    }


def _move_data_aside(project: _Project) -> None:
    (project.root / _TRACKED).rename(project.root.parent / _ASIDE)


def _move_data_back(project: _Project) -> None:
    (project.root.parent / _ASIDE).rename(project.root / _TRACKED)


def _corrupt_listing(project: _Project) -> None:
    """``data/d.pvt.listing`` holds bytes that do not hash, and the cache has no copy."""
    project.cache_object.unlink()
    (project.root / _LISTING).chmod(0o644)
    (project.root / _LISTING).write_bytes(_NOT_A_LISTING)


def _overwrite_cache_copy(project: _Project, data: bytes) -> None:
    """The cache's listing object holds ``data``, read-only as `pivot` publishes it."""
    project.cache_object.chmod(0o644)
    project.cache_object.write_bytes(data)
    project.cache_object.chmod(0o444)


def _cache_copy_of_other_hash(project: _Project) -> None:
    _overwrite_cache_copy(project, _NOT_A_LISTING)


def _cache_copy_colliding(project: _Project) -> None:
    """Other listing bytes than the committed file's, at the same hash (``xxh64_forge``)."""
    _overwrite_cache_copy(project, xxh64_forge.forge_listing(project.record))


def _assert_data_restored(project: _Project) -> None:
    tracked = project.root / _TRACKED
    assert sorted(path.name for path in tracked.iterdir()) == ["a.txt"], "data/d was not restored"
    assert (tracked / "a.txt").read_text() == "hello\n"


def _assert_listing_cached(project: _Project) -> None:
    cached = project.cache_object.read_bytes()
    assert cached == (project.root / _LISTING).read_bytes(), "the cache's copy is not the listing"
    assert xxhash.xxh64(cached).hexdigest() == project.record


# =============================================================================
# No remedy after a cache object that cannot be read
# =============================================================================


class _Unreadable(NamedTuple):
    """A command run over a listing whose cache object cannot be read."""

    project: _Project
    unreadable: pathlib.Path
    args: tuple[str, ...]


def _unreadable_for_checkout(tmp_path: pathlib.Path) -> _Unreadable:
    """No listing file, the cache object at mode 000, data/d moved out of data/."""
    project = _tracked_project(tmp_path)
    (project.root / _LISTING).unlink()
    project.cache_object.chmod(0o000)
    _move_data_aside(project)
    return _Unreadable(project, project.cache_object, ("checkout",))


def _unreadable_tracked_for_verify(tmp_path: pathlib.Path) -> _Unreadable:
    """data/d's listing file in place, its cache object at mode 000."""
    project = _pipeline_project(tmp_path)
    project.cache_object.chmod(0o000)
    return _Unreadable(project, project.cache_object, ("verify", "--json"))


def _unreadable_stage_for_verify(tmp_path: pathlib.Path) -> _Unreadable:
    """p/make's output and listing file in place, its listing's cache object at mode 000."""
    project = _pipeline_project(tmp_path)
    unreadable = _cache_object(project.root, _stage_output(project)[0]["hash"])
    unreadable.chmod(0o000)
    return _Unreadable(project, unreadable, ("verify", "--json"))


def _unreadable_stage_for_repro(tmp_path: pathlib.Path) -> _Unreadable:
    """p/make's output removed, its lock and listing file in place, its listing's cache object
    at mode 000."""
    project = _pipeline_project(tmp_path)
    record, output = _stage_output(project)
    shutil.rmtree(output)
    unreadable = _cache_object(project.root, record["hash"])
    unreadable.chmod(0o000)
    return _Unreadable(project, unreadable, ("repro",))


def _unreadable_for_get_rev(tmp_path: pathlib.Path) -> _Unreadable:
    """data/d's listing file committed at HEAD, its cache object at mode 000."""
    project = _tracked_project(tmp_path)
    project.cache_object.chmod(0o000)
    got = str(tmp_path / "got")
    return _Unreadable(project, project.cache_object, ("get", "--rev", "HEAD", _TRACKED, "-o", got))


_UNREADABLE = "{object}: cannot be read ({denied})"

# Words of each listing remedy, and the tip that carries one to the CLI.
_REMEDY_WORDS = (
    _SHARED_STEP,
    _RENAME_STEP,
    _TRACK_STEP,
    _REMOVE_CACHE_COPY,
    _KEEP_BOTH,
    _PULL_SENTENCE,
)


def _unreadable_warnings_and_denials(result: subprocess.CompletedProcess[str]) -> list[str]:
    """Each ``_settle_warnings`` line that names an entry that cannot be read, then each
    ``Permission denied:`` line of ``_report``: the error of a stage an ``OSError`` ended, as the
    CLI describes one (``<strerror>: <path>``)."""
    denied = f"{os.strerror(errno.EACCES)}: "
    return [
        *(line for line in _settle_warnings(result) if ": cannot be read (" in line),
        *(line for line in _report(result) if line.startswith(denied)),
    ]


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a file at mode 0o000")
@pytest.mark.parametrize(
    ("setup", "read", "expected"),
    [
        pytest.param(
            _unreadable_for_checkout,
            _restore_warnings,
            (f"Cannot restore {{root}}/data/d: {_UNREADABLE}",),
            id="checkout",
        ),
        pytest.param(
            _unreadable_tracked_for_verify,
            _failed_rows,
            (f"data/d: failed: {_UNREADABLE}",),
            id="verify-tracked",
        ),
        pytest.param(
            _unreadable_stage_for_verify,
            _failed_rows,
            (f"p/make: failed: {_UNREADABLE}",),
            id="verify-stage",
        ),
        # Nothing is restored, so the stage runs; it then fails to publish its listing over the
        # object it cannot read (`listing.store_object` reads the object already there).
        pytest.param(
            _unreadable_stage_for_repro,
            _unreadable_warnings_and_denials,
            (_UNREADABLE, "{denied}: {object}"),
            id="repro",
        ),
        pytest.param(
            _unreadable_for_get_rev,
            _error_and_tip,
            (f"Error: {_UNREADABLE}",),
            id="get-rev",
        ),
    ],
)
def test_no_remedy_after_a_cache_object_that_cannot_be_read(
    tmp_path: pathlib.Path,
    setup: Callable[[pathlib.Path], _Unreadable],
    read: Callable[[subprocess.CompletedProcess[str]], list[str]],
    expected: tuple[str, ...],
) -> None:
    """A listing error whose cause is an ``OSError`` (here a cache object at mode 000) prints
    alone: the error names the reason, giving access back puts it right, and the listing
    remedy's steps would fail at `pivot track --force`. Each printer that gives the remedy after
    a listing error leaves it out of every line of stdout and stderr: `pivot checkout`'s
    warning, `pivot verify`'s reason for a tracked directory and for a stage, a stage run's
    restore warning, and the `Tip:` of an error that reaches the CLI (`pivot get --rev`), which
    prints no `Tip:` line at all."""
    unreadable = setup(tmp_path)

    result = _pivot(unreadable.project, *unreadable.args)

    names = _names(unreadable.project, unreadable.unreadable)
    assert result.returncode == 1, result.stdout + result.stderr
    assert read(result) == [line.format(**names) for line in expected], (
        result.stdout + result.stderr
    )
    for stream in (result.stdout, result.stderr):
        assert not [words for words in _REMEDY_WORDS if words in stream], stream


# =============================================================================
# The remedy still follows a listing refused for its bytes
# =============================================================================


def _corrupt_tracked_for_verify(tmp_path: pathlib.Path) -> tuple[_Project, tuple[str, ...]]:
    project = _pipeline_project(tmp_path)
    _corrupt_listing(project)
    return project, ("verify", "--json")


def _corrupt_for_get_rev(tmp_path: pathlib.Path) -> tuple[_Project, tuple[str, ...]]:
    """The corrupt listing committed at HEAD, with no cache object."""
    project = _tracked_project(tmp_path)
    _corrupt_listing(project)
    helpers.ok(_run(project, "git", "commit", "-qam", "corrupt listing"))
    return project, ("get", "--rev", "HEAD", _TRACKED, "-o", str(tmp_path / "got"))


@pytest.mark.parametrize(
    ("setup", "read", "errors", "refusal"),
    [
        pytest.param(
            _corrupt_tracked_for_verify,
            _failed_rows,
            (),
            "data/d: failed: {root}/data/d.pvt.listing: its bytes hash to {other}, not to the "
            + "directory hash {record} its lock or .pvt records. ",
            id="verify-tracked",
        ),
        pytest.param(
            _corrupt_for_get_rev,
            _error_and_tip,
            (
                "Error: data/d.pvt.listing at revision HEAD: its bytes hash to {other}, not to "
                + "the directory hash {record} its lock or .pvt records",
            ),
            f"Tip: {_PULL_SENTENCE}",
            id="get-rev",
        ),
    ],
)
def test_the_remedy_follows_a_corrupt_listing(
    tmp_path: pathlib.Path,
    setup: Callable[[pathlib.Path], tuple[_Project, tuple[str, ...]]],
    read: Callable[[subprocess.CompletedProcess[str]], list[str]],
    errors: tuple[str, ...],
    refusal: str,
) -> None:
    """A listing refused for its bytes, with no ``OSError`` behind it, still prints the class
    remedy after the refusal, every step of it on the one line or reason that starts with the
    refusal: `pivot verify`'s reason, or the `Tip:` after the error of `pivot get --rev`."""
    project, args = setup(tmp_path)

    result = _pivot(project, *args)

    names = _names(project)
    assert result.returncode == 1, result.stdout + result.stderr
    printed = read(result)
    assert all(error.format(**names) in printed for error in errors), printed
    remedy = _remedy(printed, refusal.format(**names))
    assert _restores_the_committed_listing(remedy), remedy


# =============================================================================
# Each listing remedy works as written
# =============================================================================


class _Remedy(NamedTuple):
    """A refusal over a bad cache copy of data/d's listing, and the steps its remedy gives."""

    breaks: tuple[Callable[[_Project], None], ...]
    command: tuple[str, ...]
    read: Callable[[subprocess.CompletedProcess[str]], list[str]]
    """The diagnostics the command printed: its restore warnings, or its error and tip."""
    refusal: str
    """The start of the one diagnostic ``read`` gives that bears the remedy, up to the remedy."""
    remedy: Callable[[str], bool]
    """Whether the remedy printed is the one the refusal takes."""
    steps: tuple[tuple[str, ...], ...]
    end_state: Callable[[_Project], None]
    errors: tuple[str, ...] = ()
    """Each error ``read`` gives beside the diagnostic that bears the remedy, as it prints."""


_HASH_REFUSAL = "{object}: its bytes hash to {other}, not to the directory hash {record}"


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            _Remedy(
                breaks=(_cache_copy_of_other_hash, _move_data_aside),
                command=("checkout",),
                read=_restore_warnings,
                refusal=(
                    f"Cannot restore {{root}}/data/d: {_HASH_REFUSAL} its lock or .pvt records. "
                ),
                remedy=_removes_the_cache_copy,
                steps=(
                    ("rm", "{object}"),
                    ("git", "checkout", "HEAD", "--", _LISTING),
                    (helpers.PIVOT, "checkout"),
                ),
                end_state=_assert_data_restored,
            ),
            id="cache-copy-other-hash",
        ),
        pytest.param(
            _Remedy(
                breaks=(_cache_copy_colliding, _move_data_aside),
                command=("checkout",),
                read=_restore_warnings,
                refusal=(
                    "Cannot restore {root}/data/d: {root}/data/d.pvt.listing: its bytes differ "
                    + "from the canonical cache listing {object}, though both hash to directory "
                    + "{record}; refuse an XXH64 collision. "
                ),
                remedy=_keeps_both,
                steps=(("mv", "{object}", "{outside}"), (helpers.PIVOT, "checkout")),
                end_state=_assert_data_restored,
            ),
            id="collision",
        ),
        pytest.param(
            _Remedy(
                breaks=(_cache_copy_of_other_hash,),
                command=("track", "--force", _TRACKED),
                read=_error_and_tip,
                errors=(
                    "Error: {object}: its bytes hash to {other}, not to directory hash {record}",
                ),
                refusal=f"Tip: {_PULL_SENTENCE}",
                remedy=_removes_the_cache_copy,
                steps=(
                    ("rm", "{object}"),
                    ("git", "checkout", "HEAD", "--", _LISTING),
                    (helpers.PIVOT, "track", "--force", _TRACKED),
                ),
                end_state=_assert_listing_cached,
            ),
            id="track-cache-copy-other-hash",
        ),
        pytest.param(
            _Remedy(
                breaks=(_cache_copy_colliding,),
                command=("track", "--force", _TRACKED),
                read=_error_and_tip,
                errors=(
                    "Error: {object}: its bytes differ from a listing that also hashes to "
                    + "directory {record}; refuse an XXH64 collision",
                ),
                refusal=f"Tip: {_PULL_SENTENCE}",
                remedy=_keeps_both,
                steps=(
                    ("mv", "{object}", "{outside}"),
                    (helpers.PIVOT, "track", "--force", _TRACKED),
                ),
                end_state=_assert_listing_cached,
            ),
            id="track-collision",
        ),
    ],
)
def test_each_listing_remedy_works_as_written(tmp_path: pathlib.Path, case: _Remedy) -> None:
    """A refusal over the cache's copy of a listing (bytes of another hash, or other bytes at
    the same hash) prints the remedy of its own kind, every step on the one line that bears it,
    and following that remedy as written puts the project right: the class remedy's rename and
    `pivot track --force` would meet the same cache copy again (`listing.store_object` refuses
    it)."""
    project = _tracked_project(tmp_path)
    for step in case.breaks:
        step(project)
    names = _names(project)

    refused = _pivot(project, *case.command)

    printed = case.read(refused)
    assert refused.returncode == 1, refused.stdout + refused.stderr
    assert all(error.format(**names) in printed for error in case.errors), printed
    remedy = _remedy(printed, case.refusal.format(**names))
    assert case.remedy(remedy), remedy
    for step in case.steps:
        done = _run(project, *(arg.format(**names) for arg in step))
        assert done.returncode == 0, (step, done.stdout + done.stderr)
    case.end_state(project)


# =============================================================================
# The corrupt listing remedy for a tracked directory (row 16)
# =============================================================================


def test_the_corrupt_listing_remedy_puts_a_tracked_directory_right_as_written(
    tmp_path: pathlib.Path,
) -> None:
    """`pivot checkout` prints the class remedy on its one warning line, the move of whatever is
    at the listing path to an unused name before `pivot track --force <path>` among its steps,
    and that branch, followed as written, writes the listing again: the project's status is
    then clean."""
    project = _tracked_project(tmp_path)
    _corrupt_listing(project)
    _move_data_aside(project)

    refused = _pivot(project, "checkout")
    _move_data_back(project)

    refusal = (
        "Cannot restore {root}/data/d: {root}/data/d.pvt.listing: its bytes hash to {other}, "
        + "not to the directory hash {record} its lock or .pvt records. "
    ).format(**_names(project))
    assert refused.returncode == 1, refused.stdout + refused.stderr
    remedy = _remedy(_restore_warnings(refused), refusal)
    assert _restores_the_committed_listing(remedy), remedy
    for step in (
        ("mv", _LISTING, f"{_LISTING}.old"),
        (helpers.PIVOT, "track", "--force", _TRACKED),
    ):
        done = _run(project, *step)
        assert done.returncode == 0, (step, done.stdout + done.stderr)
    listing_file = project.root / _LISTING
    assert listing_file.is_file() and not listing_file.is_symlink(), "no regular listing written"
    assert project.cache_object.is_file(), "the listing was not stored in the cache"
    status = _pivot(project, "status", "--json")
    assert status.returncode == 0, status.stdout + status.stderr
    assert json.loads(status.stdout) == {
        "stages": [],
        "tracked_files": [{"path": _TRACKED, "status": "clean", "size": 6}],
    }


def test_track_force_refuses_while_a_foreign_listing_is_in_the_way(tmp_path: pathlib.Path) -> None:
    """The old remedy's step alone, `pivot track --force <path>` with the corrupt listing still
    at its path, is refused: pivot never overwrites a file it did not write."""
    project = _tracked_project(tmp_path)
    _corrupt_listing(project)

    refused = _pivot(project, "track", "--force", _TRACKED)

    assert refused.returncode == 1, refused.stdout + refused.stderr
    assert _error_and_tip(refused) == [
        f"Error: Cannot track '{_TRACKED}': '{_LISTING}' is in the way, and it is not a listing "
        + "pivot wrote for it; move it aside (pivot never overwrites or removes a file it did "
        + "not write)"
    ], refused.stderr
    assert (project.root / _LISTING).read_bytes() == _NOT_A_LISTING


def test_the_move_step_clears_a_dangling_listing_link(tmp_path: pathlib.Path) -> None:
    """`pivot gc` names a dangling symlink at a tracked directory's listing path, and its
    target; moving the link to an unused name, then `pivot track --force <path>`, writes a
    regular listing in its place."""
    project = _tracked_project(tmp_path)
    project.cache_object.unlink()
    listing_file = project.root / _LISTING
    listing_file.unlink()
    target = project.root / "nowhere" / "gone.listing"
    listing_file.symlink_to(target)

    refused = _pivot(project, "gc", "--dry-run")

    root, record = project.root, project.record
    reason = (
        f"{root}/data/d.pvt records the directory {record}: No listing for directory {record}: "
        + f"{listing_file} is a symlink whose target {target} does not exist, and the cache "
        + f"object {record} does not exist"
    )
    named = [
        line for line in refused.stderr.splitlines() if line.lstrip().startswith(f"{root} (host ")
    ]
    assert refused.returncode == 1, refused.stdout + refused.stderr
    assert (
        f"Error: Refusing to collect {root}/.pivot/cache: it records 1 projects and 1 cannot be "
        + "read:"
    ) in refused.stderr.splitlines(), refused.stderr
    assert len(named) == 1 and named[0].endswith(f"): {reason}"), refused.stderr
    for step in (
        ("mv", _LISTING, f"{_LISTING}.old"),
        (helpers.PIVOT, "track", "--force", _TRACKED),
    ):
        done = _run(project, *step)
        assert done.returncode == 0, (step, done.stdout + done.stderr)
    assert listing_file.is_file() and not listing_file.is_symlink(), "no regular listing written"
    assert xxhash.xxh64(listing_file.read_bytes()).hexdigest() == record


# =============================================================================
# The record a refused listing names: a lock or `.pvt`, or a run-cache row
# =============================================================================

_STAGE_LISTING = ".pivot/stages/p/make=tree.listing"

# The words that name who records a directory, spelled here and never read from a constant of
# pivot's, so a test fails where a refusal names the other record
_LOCK_OR_PVT_RECORDS = "its lock or .pvt records"
_RUN_CACHE_ROW_RECORDS = "its run-cache row records"

_STORE_REFUSAL = "{object}: its bytes hash to {other}, not to directory hash {record}"


def _as_the_stage_output(project: _Project) -> _Project:
    """``project`` with ``record`` and ``cache_object`` naming p/make's output directory, as its
    lock records it, in place of data/d: so ``_names`` names that directory's listing and
    ``_cache_copy_of_other_hash`` overwrites its cache copy."""
    record = _stage_output(project)[0]["hash"]
    return project._replace(record=record, cache_object=_cache_object(project.root, record))


def _run_cache_row_key(db: state.StateDB) -> str:
    """The key (``stage:input_hash``) of the one run-cache row ``db`` holds, p/make's."""
    ((key, _),) = db.list_run_cache_rows()
    return key


def _rewrite_run_cache_row(project: _Project, record: types.DirHash) -> None:
    """File p/make's run-cache row again under its key, with ``record`` as its output's, as the
    coordinator files a row (``StateDB.apply_deferred_writes``)."""
    with state.StateDB(project.root / ".pivot") as db:
        stage_name, _, input_hash = _run_cache_row_key(db).rpartition(":")
        entry = db.lookup_run_cache(stage_name, input_hash)
        assert entry is not None, (stage_name, input_hash)
        (output,) = entry["output_hashes"]
        entry["output_hashes"] = [run_history.output_hash_to_entry(output["path"], record)]
        db.apply_deferred_writes(
            stage_name,
            types.DeferredWrites(run_cache_input_hash=input_hash, run_cache_entry=entry),
        )


def _remove_run_cache_row(project: _Project) -> None:
    """Remove p/make's run-cache row, as the coordinator removes a row a run cannot reuse
    (``run_cache_delete_input_hashes``)."""
    with state.StateDB(project.root / ".pivot") as db:
        stage_name, _, input_hash = _run_cache_row_key(db).rpartition(":")
        db.apply_deferred_writes(
            stage_name, types.DeferredWrites(run_cache_delete_input_hashes=[input_hash])
        )


def _rewrite_lock_record(project: _Project, record: types.DirHash) -> None:
    """Write p/make's lock again with ``record`` as its output's; the listing beside it stays."""
    lock_file = project.root / _STAGE_LOCK
    document = yaml.safe_load(lock_file.read_text())
    (out,) = document["records"]["outs"]
    out.update(listing=record["hash"], size=record["size"], nfiles=record["nfiles"])
    lock_file.write_text(yaml.safe_dump(document, sort_keys=False))


def _rewrite_pvt_record(project: _Project, record: types.DirHash) -> None:
    """Write data/d.pvt again with ``record`` as data/d's; the listing beside it stays."""
    pvt_file = project.root / f"{_TRACKED}.pvt"
    document = yaml.safe_load(pvt_file.read_text())
    document.update(hash=record["hash"], size=record["size"], nfiles=record["nfiles"])
    pvt_file.write_text(yaml.safe_dump(document, sort_keys=False))


def _without_the_lock(project: _Project) -> _Project:
    """``_as_the_stage_output`` of ``project``, with p/make's lock and the listing beside it
    removed: the stage's run-cache row is then the one record of its output directory."""
    stage = _as_the_stage_output(project)
    (project.root / _STAGE_LOCK).unlink()
    (project.root / _STAGE_LISTING).unlink()
    return stage


def _row_restore(tmp_path: pathlib.Path) -> _Project:
    """``_without_the_lock``, p/make's output removed too: `pivot repro` restores the output from
    the run-cache row, reading its listing from the cache (``store.cached_listing``)."""
    project = _pipeline_project(tmp_path)
    shutil.rmtree(_stage_output(project)[1])
    return _without_the_lock(project)


def _row_over_a_forged_object(tmp_path: pathlib.Path) -> _Project:
    """``_row_restore``, the cache copy of the row's listing holding bytes of another hash."""
    project = _row_restore(tmp_path)
    _cache_copy_of_other_hash(project)
    return project


def _row_that_overcounts(tmp_path: pathlib.Path) -> _Project:
    """``_row_restore``, the row recording one file more than its listing holds."""
    project = _row_restore(tmp_path)
    _rewrite_run_cache_row(project, types.DirHash(hash=project.record, size=5, nfiles=2))
    return project


def _row_of_another_size(tmp_path: pathlib.Path) -> _Project:
    """``_row_restore``, the row recording one byte more than its listing holds."""
    project = _row_restore(tmp_path)
    _rewrite_run_cache_row(project, types.DirHash(hash=project.record, size=6, nfiles=1))
    return project


def _lock_restore(tmp_path: pathlib.Path) -> _Project:
    """``_as_the_stage_output`` of the pipeline project, p/make's output and its run-cache row
    removed: `pivot repro` restores the output through its lock, the one record of it left,
    and the listing beside the lock."""
    project = _pipeline_project(tmp_path)
    shutil.rmtree(_stage_output(project)[1])
    _remove_run_cache_row(project)
    return _as_the_stage_output(project)


def _lock_over_a_forged_object(tmp_path: pathlib.Path) -> _Project:
    """``_lock_restore``, the cache copy of the lock's listing holding bytes of another hash."""
    project = _lock_restore(tmp_path)
    _cache_copy_of_other_hash(project)
    return project


def _lock_that_overcounts(tmp_path: pathlib.Path) -> _Project:
    """``_lock_restore``, the lock recording one file more than its listing holds."""
    project = _lock_restore(tmp_path)
    _rewrite_lock_record(project, types.DirHash(hash=project.record, size=5, nfiles=2))
    return project


def _lock_of_another_size(tmp_path: pathlib.Path) -> _Project:
    """``_lock_restore``, the lock recording one byte more than its listing holds."""
    project = _lock_restore(tmp_path)
    _rewrite_lock_record(project, types.DirHash(hash=project.record, size=6, nfiles=1))
    return project


def _pvt_over_a_forged_object(tmp_path: pathlib.Path) -> _Project:
    """data/d's listing file removed, its cache copy holding bytes of another hash, and data/d
    moved out of data/."""
    project = _tracked_project(tmp_path)
    (project.root / _LISTING).unlink()
    _cache_copy_of_other_hash(project)
    _move_data_aside(project)
    return project


def _pvt_that_overcounts(tmp_path: pathlib.Path) -> _Project:
    """data/d.pvt recording one file more than its listing holds, and data/d moved out of
    data/."""
    project = _tracked_project(tmp_path)
    _rewrite_pvt_record(project, types.DirHash(hash=project.record, size=6, nfiles=2))
    _move_data_aside(project)
    return project


def _pvt_of_another_size(tmp_path: pathlib.Path) -> _Project:
    """data/d.pvt recording one byte more than its listing holds, and data/d moved out of
    data/."""
    project = _tracked_project(tmp_path)
    _rewrite_pvt_record(project, types.DirHash(hash=project.record, size=7, nfiles=1))
    _move_data_aside(project)
    return project


def _assert_output_recommitted(project: _Project) -> None:
    """p/make ran: its output holds the one file it writes, and its lock records that output
    anew, one file of 5 bytes at the directory hash the listing beside the lock hashes to."""
    record, output = _stage_output(project)
    files = sorted(path.name for path in output.iterdir())
    assert files == ["b.txt"], f"p/make's output holds {files}"
    assert (output / "b.txt").read_text() == "seed\n"
    assert record == types.DirHash(hash=project.record, size=5, nfiles=1), record
    listing = (project.root / _STAGE_LISTING).read_bytes()
    assert xxhash.xxh64(listing).hexdigest() == project.record, "the lock's listing is another"


def _assert_forged_copy_kept(project: _Project) -> None:
    """The cache's copy still holds the bytes of another hash: no listing was published over it."""
    assert project.cache_object.read_bytes() == _NOT_A_LISTING, "the cache's copy was replaced"


def _assert_data_left_missing(project: _Project) -> None:
    """data/d, moved out of data/, is not restored from the listing refused for it."""
    assert not (project.root / _TRACKED).exists(), "data/d was restored from a refused listing"


class _Refused(NamedTuple):
    """A command over a directory whose listing does not fit its record, and what it prints."""

    setup: Callable[[pathlib.Path], _Project]
    args: tuple[str, ...]
    returncode: int
    read: Callable[[subprocess.CompletedProcess[str]], list[str]]
    """The diagnostics that hold the refusal: the warnings of a stage's settle, or `pivot
    checkout`'s."""
    refusal: str
    """The start of the one diagnostic ``read`` gives that bears the remedy, up to the remedy."""
    remedy: Callable[[str], bool]
    """Whether the remedy printed is the one the refusal takes."""
    end_state: Callable[[_Project], None]
    """What the command leaves on disk."""
    failures: tuple[str, ...] = ()
    """Each line the stage report (``_report``) holds for the stage's failure."""


def _assert_refused(tmp_path: pathlib.Path, case: _Refused) -> None:
    """Run ``case``'s command over its project, and hold what it prints to ``case``."""
    project = case.setup(tmp_path)

    result = _pivot(project, *case.args)

    names = _names(project)
    assert result.returncode == case.returncode, result.stdout + result.stderr
    remedy = _remedy(case.read(result), case.refusal.format(**names))
    assert case.remedy(remedy), remedy
    report = _report(result)
    assert all(line.format(**names) in report for line in case.failures), result.stdout
    case.end_state(project)


_HASH_BY_ROW = f"{_HASH_REFUSAL} {_RUN_CACHE_ROW_RECORDS}. "
_HASH_BY_LOCK = f"{_HASH_REFUSAL} {_LOCK_OR_PVT_RECORDS}. "


@pytest.mark.parametrize(
    "case",
    [
        # Nothing is restored, so the stage runs; it then fails to publish its listing over the
        # cache copy of another hash.
        pytest.param(
            _Refused(
                setup=_row_over_a_forged_object,
                args=("repro",),
                returncode=1,
                read=_settle_warnings,
                refusal=_HASH_BY_ROW,
                remedy=_removes_the_cache_copy,
                end_state=_assert_forged_copy_kept,
                failures=(_STORE_REFUSAL,),
            ),
            id="hash",
        ),
        pytest.param(
            _Refused(
                setup=_row_that_overcounts,
                args=("repro",),
                returncode=0,
                read=_settle_warnings,
                refusal=(
                    "cache object {record}: lists 1 files of 5 bytes, but "
                    + f"{_RUN_CACHE_ROW_RECORDS} 2 files of 5 bytes. "
                ),
                remedy=_restores_the_record,
                end_state=_assert_output_recommitted,
            ),
            id="nfiles",
        ),
        pytest.param(
            _Refused(
                setup=_row_of_another_size,
                args=("repro",),
                returncode=0,
                read=_settle_warnings,
                refusal=(
                    "cache object {record}: lists 1 files of 5 bytes, but "
                    + f"{_RUN_CACHE_ROW_RECORDS} 1 files of 6 bytes. "
                ),
                remedy=_restores_the_record,
                end_state=_assert_output_recommitted,
            ),
            id="size",
        ),
    ],
)
def test_a_run_cache_restore_names_the_run_cache_row(
    tmp_path: pathlib.Path, case: _Refused
) -> None:
    """A stage restored from its run-cache row (no lock left, its output removed) reads the
    row's listing from the cache; a refusal of that listing names the row as the record it was
    checked against, in place of a lock or `.pvt`, then the remedy its kind takes: the cache
    copy's own after bytes of another hash, the record's own after a file count or size the
    listing does not hold. The stage then runs: it fails to publish its listing over the cache
    copy of another hash, which stays, and after a count or size writes its output and a lock
    that records it."""
    _assert_refused(tmp_path, case)


@pytest.mark.parametrize(
    "case",
    [
        # In the hash case nothing is restored, so the stage runs; it then fails to publish its
        # listing over the cache copy of another hash.
        pytest.param(
            _Refused(
                setup=_lock_over_a_forged_object,
                args=("repro",),
                returncode=1,
                read=_settle_warnings,
                refusal=_HASH_BY_LOCK,
                remedy=_removes_the_cache_copy,
                end_state=_assert_forged_copy_kept,
                failures=(_STORE_REFUSAL,),
            ),
            id="lock-hash",
        ),
        pytest.param(
            _Refused(
                setup=_lock_that_overcounts,
                args=("repro",),
                returncode=0,
                read=_settle_warnings,
                refusal=(
                    f"{{root}}/{_STAGE_LISTING}: lists 1 files of 5 bytes, but "
                    + f"{_LOCK_OR_PVT_RECORDS} 2 files of 5 bytes. "
                ),
                remedy=_restores_the_record,
                end_state=_assert_output_recommitted,
            ),
            id="lock-nfiles",
        ),
        pytest.param(
            _Refused(
                setup=_lock_of_another_size,
                args=("repro",),
                returncode=0,
                read=_settle_warnings,
                refusal=(
                    f"{{root}}/{_STAGE_LISTING}: lists 1 files of 5 bytes, but "
                    + f"{_LOCK_OR_PVT_RECORDS} 1 files of 6 bytes. "
                ),
                remedy=_restores_the_record,
                end_state=_assert_output_recommitted,
            ),
            id="lock-size",
        ),
        pytest.param(
            _Refused(
                setup=_pvt_over_a_forged_object,
                args=("checkout",),
                returncode=1,
                read=_restore_warnings,
                refusal=f"Cannot restore {{root}}/data/d: {_HASH_BY_LOCK}",
                remedy=_removes_the_cache_copy,
                end_state=_assert_data_left_missing,
            ),
            id="pvt-hash",
        ),
        pytest.param(
            _Refused(
                setup=_pvt_that_overcounts,
                args=("checkout",),
                returncode=1,
                read=_restore_warnings,
                refusal=(
                    f"Cannot restore {{root}}/data/d: {{root}}/{_LISTING}: lists 1 files of 6 "
                    + f"bytes, but {_LOCK_OR_PVT_RECORDS} 2 files of 6 bytes. "
                ),
                remedy=_restores_the_record,
                end_state=_assert_data_left_missing,
            ),
            id="pvt-nfiles",
        ),
    ],
)
def test_a_lock_or_pvt_refusal_keeps_its_words(tmp_path: pathlib.Path, case: _Refused) -> None:
    """A refusal of a listing read through a stage lock (`pivot repro`, the lock and the listing
    beside it in place, the stage's output and run-cache row removed) or a `.pvt` (`pivot
    checkout`, data/d moved out) still names `its lock or .pvt records`, then the remedy its
    kind takes: the cache copy's own after bytes of another hash, the record's own after a file
    count or size the listing does not hold. A stage then runs as after a run-cache row's
    refusal; `pivot checkout` leaves data/d missing."""
    _assert_refused(tmp_path, case)


@pytest.mark.parametrize(
    ("setup", "reason"),
    [
        pytest.param(_row_over_a_forged_object, _HASH_REFUSAL, id="hash"),
        pytest.param(
            _row_that_overcounts,
            "the listing's bytes hash to that directory, but this pivot cannot use it: {object}: "
            + "lists 1 files of 5 bytes, but the record holds 2 files of 5 bytes",
            id="count",
        ),
    ],
)
def test_gc_keeps_its_own_words_for_a_run_cache_row(
    tmp_path: pathlib.Path, setup: Callable[[pathlib.Path], _Project], reason: str
) -> None:
    """`pivot gc` refuses a collection over a run-cache row, the one record of its directory,
    in its own words: bytes of another hash end the reason at the directory hash, naming no
    record after it, and a file count the listing does not hold is what `the record holds`."""
    project = setup(tmp_path)
    with state.StateDB(project.root / ".pivot", readonly=True) as db:
        key = _run_cache_row_key(db)

    refused = _pivot(project, "gc", "--dry-run")

    root = project.root
    row = f"{root}/.pivot/state.lmdb {key} records the directory {project.record}"
    named = [
        line for line in refused.stderr.splitlines() if line.lstrip().startswith(f"{root} (host ")
    ]
    assert refused.returncode == 1, refused.stdout + refused.stderr
    assert (
        f"Error: Refusing to collect {root}/.pivot/cache: it records 1 projects and 1 cannot be "
        + "read:"
    ) in refused.stderr.splitlines(), refused.stderr
    assert len(named) == 1, refused.stderr
    assert named[0].endswith(f"): {row}: {reason.format(**_names(project))}"), refused.stderr


def test_a_run_cache_commit_names_the_run_cache_row(tmp_path: pathlib.Path) -> None:
    """A stage whose output is on disk and matches its run-cache row restores nothing and reads
    no listing; the lock its settle then commits from the row reads the cache copy of the row's
    listing first (``StageLock.write``), and the stage's failure, the one line stderr holds for
    the refusal, names the run-cache row as the record that copy was checked against. No lock is
    written."""
    project = _without_the_lock(_pipeline_project(tmp_path))
    _cache_copy_of_other_hash(project)

    result = _pivot(project, "repro")

    names = _names(project)
    refusal = f"{_HASH_REFUSAL} {_RUN_CACHE_ROW_RECORDS}".format(**names)
    assert result.returncode == 1, result.stdout + result.stderr
    named = [line for line in _settle_warnings(result) if str(names["object"]) in line]
    assert named == [f"Stage p/make failed: {refusal}"], result.stderr
    assert not (project.root / _STAGE_LOCK).exists(), "a lock was written from the refused row"


# =============================================================================
# The record mismatch remedy for a tracked directory (rows P-record-nfiles, P-record-size)
# =============================================================================


@pytest.mark.parametrize(
    ("setup", "refusal"),
    [
        pytest.param(
            _pvt_that_overcounts,
            f"Cannot restore {{root}}/data/d: {{root}}/{_LISTING}: lists 1 files of 6 bytes, "
            + f"but {_LOCK_OR_PVT_RECORDS} 2 files of 6 bytes. ",
            id="P-record-nfiles",
        ),
        pytest.param(
            _pvt_of_another_size,
            f"Cannot restore {{root}}/data/d: {{root}}/{_LISTING}: lists 1 files of 6 bytes, "
            + f"but {_LOCK_OR_PVT_RECORDS} 1 files of 7 bytes. ",
            id="P-record-size",
        ),
    ],
)
def test_the_record_mismatch_remedy_restores_a_missing_tracked_directory(
    tmp_path: pathlib.Path, setup: Callable[[pathlib.Path], _Project], refusal: str
) -> None:
    """A tracked directory out of place, whose `.pvt` alone now records another file count or
    size than its committed listing and cache copy hold: `pivot checkout <path>` refuses the
    listing and prints the record's remedy, and its first branch, followed as written (the
    committed `.pvt` checked out of git, then `pivot checkout <path>`), restores the directory
    from that listing and cache copy, both left as they were; the project's status is then
    clean."""
    project = setup(tmp_path)
    listing = (project.root / _LISTING).read_bytes()
    cached = project.cache_object.read_bytes()

    refused = _pivot(project, "checkout", _TRACKED)

    assert refused.returncode == 1, refused.stdout + refused.stderr
    _assert_data_left_missing(project)
    remedy = _remedy(_restore_warnings(refused), refusal.format(**_names(project)))
    assert _restores_the_record(remedy), remedy
    for step in (
        ("git", "checkout", "HEAD", "--", f"{_TRACKED}.pvt"),
        (helpers.PIVOT, "checkout", _TRACKED),
    ):
        done = _run(project, *step)
        assert done.returncode == 0, (step, done.stdout + done.stderr)
    _assert_data_restored(project)
    status = _pivot(project, "status", "--json")
    assert status.returncode == 0, status.stdout + status.stderr
    assert json.loads(status.stdout)["tracked_files"] == [
        {"path": _TRACKED, "status": "clean", "size": 6}
    ]
    assert (project.root / _LISTING).read_bytes() == listing, "the listing file changed"
    assert project.cache_object.read_bytes() == cached, "the cache's copy changed"
    _assert_listing_cached(project)
