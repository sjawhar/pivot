"""What the installed `pivot` prints after a tracked directory's or a stage's listing is refused,
and whether the remedy it prints puts the project right when followed as written.

Each test drives the installed binary (``helpers.run_pivot``) in a committed `git init` project
that tracks ``data/d``; the listing's cache object is ``.pivot/cache/files/<h[:2]>/<h[2:]>``,
``<h>`` the ``hash:`` of ``data/d.pvt``.
"""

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

from tests import helpers, xxh64_forge

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable

_TRACKED = "data/d"
_LISTING = "data/d.pvt.listing"
# Where a test puts data/d while a command runs without it
_ASIDE = "d-aside"
# Bytes no listing decodes from, and the hash they give
_NOT_A_LISTING = b"not a listing\n"
_NOT_A_LISTING_HASH = xxhash.xxh64(_NOT_A_LISTING).hexdigest()

# The words of each remedy step a test checks, spelled here and never read from a REMEDY
# constant, so the test fails where the printed remedy lacks the step.
_SHARED_STEP = "`git checkout <the revision its lock or .pvt came from> -- <file>`"
_RENAME_STEP = "to an unused name in the same directory"
_TRACK_STEP = "`pivot track --force <path>`"
_REMOVE_CACHE_COPY = "Remove the cache's copy"
_KEEP_BOTH = "Keep both"
_PULL_SENTENCE = "`pivot pull` fetches the cache's copy of a listing a remote holds. "

# What `pivot checkout` prints on stdout after it leaves data/d missing
_MISSING_D = (
    "Missing 1 file(s) from:",
    "  d",
    "",
    "Run 'pivot pull' to fetch from remote storage.",
)

# A stage with a directory output, `p/make`'s `tree`, beside the tracked directory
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
    return root / ".pivot" / "cache" / "files" / record[:2] / record[2:]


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


def _stage_output(project: _Project) -> tuple[str, pathlib.Path]:
    """The directory hash ``p/make``'s lock records for its output, and the output's path."""
    (out,) = yaml.safe_load((project.root / _STAGE_LOCK).read_text())["records"]["outs"]
    return str(out["listing"]), project.root / str(out["path"])


def _pivot(project: _Project, *args: str) -> subprocess.CompletedProcess[str]:
    """Run the installed `pivot` in ``project``, on a console wide enough (``_WIDE``)."""
    return helpers.run_pivot(project.root, project.home, *args, extra_env=_WIDE)


def _run(project: _Project, *argv: str) -> subprocess.CompletedProcess[str]:
    """Run a step a remedy names (``rm``, ``mv``, ``git``, the installed `pivot`) in ``project``."""
    return helpers.run_cli(project.root, project.home, *argv, stdin=subprocess.DEVNULL)


def _printed_lines(result: subprocess.CompletedProcess[str]) -> list[str]:
    """Each line ``result`` printed, stdout's then stderr's, but the run summary, which holds
    the run's wall time."""
    return [
        *result.stdout.splitlines(),
        *(line for line in result.stderr.splitlines() if not line.startswith("Summary: ")),
    ]


def _verify_rows(result: subprocess.CompletedProcess[str]) -> list[str]:
    """``name: status: reason`` of each row `pivot verify --json` printed."""
    return [
        f"{row['name']}: {row['status']}: {row['reason']}"
        for row in json.loads(result.stdout)["stages"]
    ]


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
# No remedy after a cache object that cannot be read (Decision 10)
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
    unreadable = _cache_object(project.root, _stage_output(project)[0])
    unreadable.chmod(0o000)
    return _Unreadable(project, unreadable, ("verify", "--json"))


def _unreadable_stage_for_repro(tmp_path: pathlib.Path) -> _Unreadable:
    """p/make's output removed, its lock and listing file in place, its listing's cache object
    at mode 000."""
    project = _pipeline_project(tmp_path)
    record, output = _stage_output(project)
    shutil.rmtree(output)
    unreadable = _cache_object(project.root, record)
    unreadable.chmod(0o000)
    return _Unreadable(project, unreadable, ("repro",))


def _unreadable_for_get_rev(tmp_path: pathlib.Path) -> _Unreadable:
    """data/d's listing file committed at HEAD, its cache object at mode 000."""
    project = _tracked_project(tmp_path)
    project.cache_object.chmod(0o000)
    got = str(tmp_path / "got")
    return _Unreadable(project, project.cache_object, ("get", "--rev", "HEAD", _TRACKED, "-o", got))


_UNREADABLE = "{object}: cannot be read ({denied})"


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a file at mode 0o000")
@pytest.mark.parametrize(
    ("setup", "read", "expected"),
    [
        pytest.param(
            _unreadable_for_checkout,
            _printed_lines,
            (*_MISSING_D, f"Cannot restore {{root}}/data/d: {_UNREADABLE}"),
            id="checkout",
        ),
        pytest.param(
            _unreadable_tracked_for_verify,
            _verify_rows,
            ("p/make: passed: ", f"data/d: failed: {_UNREADABLE}"),
            id="verify-tracked",
        ),
        pytest.param(
            _unreadable_stage_for_verify,
            _verify_rows,
            (f"p/make: failed: {_UNREADABLE}",),
            id="verify-stage",
        ),
        # Nothing is restored, so the stage runs; it then fails to publish its listing over the
        # object it cannot read (`listing.store_object` reads the object already there). The
        # warning prints once on stderr and twice in the stage's log.
        pytest.param(
            _unreadable_stage_for_repro,
            _printed_lines,
            (
                "  [1/1] ✗ p/make FAILED",
                f"          WARNING: {_UNREADABLE}",
                f"          WARNING: {_UNREADABLE}",
                "          {denied}: {object}",
                "Discovered {root}/pipeline.py",
                _UNREADABLE,
                "",
                "Failed stages:",
                "  p/make",
            ),
            id="repro",
        ),
        pytest.param(
            _unreadable_for_get_rev,
            _printed_lines,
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
    a listing error leaves it out: `pivot checkout`'s warning, `pivot verify`'s reason for a
    tracked directory and for a stage, a stage run's restore warning, and the `Tip:` of an
    error that reaches the CLI (`pivot get --rev`)."""
    unreadable = setup(tmp_path)

    result = _pivot(unreadable.project, *unreadable.args)

    names = _names(unreadable.project, unreadable.unreadable)
    assert result.returncode == 1, result.stdout + result.stderr
    assert read(result) == [line.format(**names) for line in expected], (
        result.stdout + result.stderr
    )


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
    ("setup", "read", "refusal"),
    [
        pytest.param(
            _corrupt_tracked_for_verify,
            _verify_rows,
            (
                "p/make: passed: ",
                "data/d: failed: {root}/data/d.pvt.listing: its bytes hash to {other}, not to "
                + "the directory hash {record} its lock or .pvt records. ",
            ),
            id="verify-tracked",
        ),
        pytest.param(
            _corrupt_for_get_rev,
            _printed_lines,
            (
                "Error: data/d.pvt.listing at revision HEAD: its bytes hash to {other}, not to "
                + "the directory hash {record} its lock or .pvt records",
                "",
                f"Tip: {_PULL_SENTENCE}",
            ),
            id="get-rev",
        ),
    ],
)
def test_the_remedy_follows_a_corrupt_listing(
    tmp_path: pathlib.Path,
    setup: Callable[[pathlib.Path], tuple[_Project, tuple[str, ...]]],
    read: Callable[[subprocess.CompletedProcess[str]], list[str]],
    refusal: tuple[str, ...],
) -> None:
    """A listing refused for its bytes, with no ``OSError`` behind it, still prints the class
    remedy after the error, on one line: its step that restores the committed listing."""
    project, args = setup(tmp_path)

    result = _pivot(project, *args)

    printed = "\n".join(read(result))
    head = "\n".join(refusal).format(**_names(project))
    assert result.returncode == 1, result.stdout + result.stderr
    assert printed.startswith(head), printed
    remedy = printed.removeprefix(head)
    assert "\n" not in remedy and _SHARED_STEP in remedy, remedy


# =============================================================================
# Each listing remedy works as written (Decision 11)
# =============================================================================


class _Remedy(NamedTuple):
    """A refusal over a bad cache copy of data/d's listing, and the steps its remedy gives."""

    breaks: tuple[Callable[[_Project], None], ...]
    command: tuple[str, ...]
    refusal: tuple[str, ...]
    """The lines printed before the remedy, the last one up to where the remedy starts."""
    remedy: str
    """The words the remedy starts with."""
    steps: tuple[tuple[str, ...], ...]
    end_state: Callable[[_Project], None]


_HASH_REFUSAL = "{object}: its bytes hash to {other}, not to the directory hash {record}"
_TRACK_TIP = ("", f"Tip: {_PULL_SENTENCE}")


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            _Remedy(
                breaks=(_cache_copy_of_other_hash, _move_data_aside),
                command=("checkout",),
                refusal=(
                    *_MISSING_D,
                    f"Cannot restore {{root}}/data/d: {_HASH_REFUSAL} its lock or .pvt records. ",
                ),
                remedy=_REMOVE_CACHE_COPY,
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
                refusal=(
                    *_MISSING_D,
                    "Cannot restore {root}/data/d: {root}/data/d.pvt.listing: its bytes differ "
                    + "from the canonical cache listing {object}, though both hash to directory "
                    + "{record}; refuse an XXH64 collision. ",
                ),
                remedy=_KEEP_BOTH,
                steps=(("mv", "{object}", "{outside}"), (helpers.PIVOT, "checkout")),
                end_state=_assert_data_restored,
            ),
            id="collision",
        ),
        pytest.param(
            _Remedy(
                breaks=(_cache_copy_of_other_hash,),
                command=("track", "--force", _TRACKED),
                refusal=(
                    "Error: {object}: its bytes hash to {other}, not to directory hash {record}",
                    *_TRACK_TIP,
                ),
                remedy=_REMOVE_CACHE_COPY,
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
                refusal=(
                    "Error: {object}: its bytes differ from a listing that also hashes to "
                    + "directory {record}; refuse an XXH64 collision",
                    *_TRACK_TIP,
                ),
                remedy=_KEEP_BOTH,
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
    the same hash) prints the remedy of its own kind, and following that remedy as written puts
    the project right: the class remedy's rename and `pivot track --force` would meet the same
    cache copy again (`listing.store_object` refuses it)."""
    project = _tracked_project(tmp_path)
    for step in case.breaks:
        step(project)
    names = _names(project)

    refused = _pivot(project, *case.command)

    printed = "\n".join(_printed_lines(refused))
    head = "\n".join(case.refusal).format(**names)
    assert refused.returncode == 1, printed
    assert printed.startswith(head), printed
    remedy = printed.removeprefix(head)
    assert "\n" not in remedy and remedy.startswith(case.remedy), remedy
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
    """`pivot checkout` names the move of whatever is at the listing path to an unused name
    before `pivot track --force <path>`, and that branch, followed as written, writes the
    listing again: the project's status is then clean."""
    project = _tracked_project(tmp_path)
    _corrupt_listing(project)
    _move_data_aside(project)

    refused = _pivot(project, "checkout")
    _move_data_back(project)

    printed = "\n".join(_printed_lines(refused))
    head = "\n".join(
        (
            *_MISSING_D,
            "Cannot restore {root}/data/d: {root}/data/d.pvt.listing: its bytes hash to {other}, "
            + "not to the directory hash {record} its lock or .pvt records. ",
        )
    ).format(**_names(project))
    assert refused.returncode == 1, printed
    assert printed.startswith(head), printed
    remedy = printed.removeprefix(head)
    assert "\n" not in remedy, remedy
    assert -1 < remedy.find(_RENAME_STEP) < remedy.find(_TRACK_STEP), remedy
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

    assert (refused.returncode, refused.stdout, refused.stderr) == (
        1,
        "",
        f"Error: Cannot track '{_TRACKED}': '{_LISTING}' is in the way, and it is not a listing "
        + "pivot wrote for it; move it aside (pivot never overwrites or removes a file it did "
        + "not write)\n",
    )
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
    lines = refused.stderr.splitlines()
    named = [line for line in lines if line.startswith(f"  {root} (host ")]
    assert refused.returncode == 1, refused.stdout + refused.stderr
    assert lines[0] == (
        f"Error: Refusing to collect {root}/.pivot/cache: it records 1 projects and 1 cannot be "
        + "read:"
    ), refused.stderr
    assert len(named) == 1 and named[0].endswith(f"): {reason}"), refused.stderr
    for step in (
        ("mv", _LISTING, f"{_LISTING}.old"),
        (helpers.PIVOT, "track", "--force", _TRACKED),
    ):
        done = _run(project, *step)
        assert done.returncode == 0, (step, done.stdout + done.stderr)
    assert listing_file.is_file() and not listing_file.is_symlink(), "no regular listing written"
    assert xxhash.xxh64(listing_file.read_bytes()).hexdigest() == record
