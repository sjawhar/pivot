from __future__ import annotations

import pathlib
import shutil
import subprocess
from typing import Any, NamedTuple, cast

import pytest
import yaml

from pivot import types
from pivot.storage import cache, listing, track
from tests import helpers
from tests.cli import keep_going_agreement
from tests.cli import test_checkout_missing_predictions as checkout
from tests.storage import test_cache_tree_links as tree_links

# w/s's tree holds a .pvt member, so tracked-file discovery reads w/s's lock before any restore;
# hollow is emptied once w/s has run (``_helper_older_lock``)
_CODE = """\
import pathlib
from typing import Annotated, TypedDict

from pivot import Pipeline, directory, stage


class Made(TypedDict):
    tree: Annotated[dict[str, str], directory]
    hollow: Annotated[dict[str, str], directory]


@stage
def s() -> Made:
    return {"tree": {"m.pvt": "member\\n", "n.txt": "n\\n"}, "hollow": {"x.txt": "x\\n"}}


@stage
def c(flag: str) -> str:
    return "flag:" + flag


@stage
def d(folder: pathlib.Path) -> str:
    return ",".join(sorted(entry.name for entry in folder.iterdir()))


with Pipeline("w") as pipeline:
    s()
    c(pipeline.input("f.txt", t=str))
    d(pipeline.input("t", t=pathlib.Path))
"""

# An empty file and an empty directory's listing are the same empty bytes, so one object serves
# the tracked empty files and the listing of w/s's emptied hollow
_H0 = "ef46db3751d8e999"
_H0_OBJECT = str(cache.get_cache_path(pathlib.Path(".pivot/cache/files"), _H0))
_RUN = ("repro", "--jsonl")
_SURFACES = {
    "dry_run": checkout._Surface(("repro", "--dry-run", "--json"), _RUN),
    "explain": checkout._Surface(("repro", "--explain"), _RUN, text=True),
}
_CHECKOUT = "--checkout-missing"

# The surfaces (``_SURFACES``) each case of the tests below reads in the normal test job, by its
# node name; between them the parts read each one
_PARTS: dict[str, tuple[str, ...]] = {
    "test_tracked_restore_uses_the_empty_listing_an_older_lock_stores_during_discovery[file]": (
        "dry_run",
    ),
    "test_tracked_restore_uses_the_empty_listing_an_older_lock_stores_during_discovery"
    + "[directory-member]": ("explain",),
    "test_tracked_restore_uses_the_empty_listing_an_older_lock_stores_during_discovery"
    + "[read-ignore-file]": ("explain",),
    "test_tracked_restore_uses_the_empty_listing_an_older_lock_stores_during_discovery"
    + "[object-held]": ("dry_run",),
    "test_tracked_restore_refuses_where_discovery_reads_no_older_lock_before_it": ("dry_run",),
}

# The full grid: each of those cases, reading every surface
_FULL = list(_PARTS)

# The cases of the range PIVOT_DIFFERENTIAL_SEEDS names, which read every surface
_SEEDED = helpers.seeded_cases(_FULL, [])


def _surfaces(request: pytest.FixtureRequest) -> tuple[str, ...]:
    """The surfaces the case of ``request`` reads: every one (``_SURFACES``) where the range
    ``PIVOT_DIFFERENTIAL_SEEDS`` names takes it, else its part (``_PARTS``)."""
    case = request.node.name
    return tuple(_SURFACES) if case in _SEEDED else _PARTS[case]


class _Measured(NamedTuple):
    run_root: pathlib.Path
    run: subprocess.CompletedProcess[str]
    predictions: list[tuple[str, checkout._Surface, subprocess.CompletedProcess[str]]]


@pytest.fixture(scope="module")
def projects(tmp_path_factory: pytest.TempPathFactory) -> helpers.SharedProjects:
    return helpers.SharedProjects(tmp_path_factory, "published-tracked-restore-projects")


def _helper_older_lock(root: pathlib.Path) -> None:
    """Rewrite w/s's lock as an older pivot wrote it, each directory listed inline, with hollow
    listed empty and emptied on disk to match."""
    stages = root / ".pivot/stages"
    path = stages / "w/s.lock"
    data = cast("dict[str, Any]", yaml.safe_load(path.read_text()))
    data.update(data.pop("records"))
    data["schema_version"] = 2
    empty = listing.DirListing(files=[], empty_dirs=[])
    assert listing.digest(listing.encode(empty)) == _H0
    for entry in data["outs"]:
        members = (
            empty
            if pathlib.PurePosixPath(entry["path"]).name == "hollow"
            else listing.decode(
                cache.get_cache_path(root / ".pivot/cache/files", entry["listing"]).read_bytes()
            )
        )
        for key in ("listing", "nfiles", "size"):
            del entry[key]
        entry["hash"] = "0123456789abcdef"
        entry["manifest"] = [dict(member) for member in members["files"]]
        entry["empty_dirs"] = members["empty_dirs"]
        listing.output_listing_path(
            stages, types.ArtifactIdentity("w/s", entry.get("key"))
        ).unlink()
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    (root / "data/w/s/hollow/x.txt").unlink()


def _helper_seed(base: pathlib.Path) -> None:
    root, home = helpers.git_project(base)
    (root / "pipeline.py").write_text(_CODE)
    (root / "data/raw/t").mkdir(parents=True)
    for relpath, content in (
        ("data/raw/f.txt", b""),
        ("data/raw/t/a.txt", b"a\n"),
        ("data/raw/t/e.txt", b""),
        (".pivotignore", b""),
    ):
        (root / relpath).write_bytes(content)
    helpers.ok(
        helpers.run_pivot(root, home, "track", "data/raw/f.txt", "data/raw/t", ".pivotignore")
    )
    helpers.ok(helpers.run_pivot(root, home, "repro"))
    record = track.read_pvt_file(track.get_pvt_path(root / "data/raw/f.txt"))
    assert record is not None and record["hash"] == _H0, record
    _helper_older_lock(root)


def _helper_remove(path: pathlib.Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()


def _helper_measure(root: pathlib.Path, home: pathlib.Path, surfaces: tuple[str, ...]) -> _Measured:
    """Each prediction of ``surfaces`` with --checkout-missing in ``root``, which must leave its
    workspace and cache as they were, and the run they predict in a copy made before any of
    them."""
    run_root = root.parent / "run"
    helpers.copy_tree(root, run_root)
    entries = checkout._entries(root)
    cache_root = root / ".pivot/cache"
    cached = tree_links._helper_cache_entries(cache_root)
    predictions = list[tuple[str, checkout._Surface, subprocess.CompletedProcess[str]]]()
    for name in surfaces:
        surface = _SURFACES[name]
        predicted = helpers.run_pivot(
            root, home, *surface.prediction, _CHECKOUT, extra_env={"PYTHONDONTWRITEBYTECODE": "1"}
        )
        assert checkout._entries(root) == entries, name
        assert tree_links._helper_cache_entries(cache_root) == cached, name
        predictions.append((name, surface, predicted))
    return _Measured(run_root, helpers.run_pivot(run_root, home, *_RUN, _CHECKOUT), predictions)


def _helper_agree(measured: _Measured, root: pathlib.Path) -> None:
    for name, surface, predicted in measured.predictions:
        checkout._assert_agree(name, predicted, surface, measured.run, (root, measured.run_root))


# The paths removed before the run, and what the run restores
_REMOVED = [
    pytest.param(("data/raw/f.txt", _H0_OBJECT), {"data/raw/f.txt": b""}, id="file"),
    pytest.param(
        ("data/raw/t", _H0_OBJECT),
        {"data/raw/t/a.txt": b"a\n", "data/raw/t/e.txt": b""},
        id="directory-member",
    ),
    pytest.param((".pivotignore", _H0_OBJECT), {".pivotignore": b""}, id="read-ignore-file"),
    pytest.param(("data/raw/f.txt",), {"data/raw/f.txt": b""}, id="object-held"),
]


@pytest.mark.parametrize(("removed", "restored"), _REMOVED)
def test_tracked_restore_uses_the_empty_listing_an_older_lock_stores_during_discovery(
    tmp_path: pathlib.Path,
    projects: helpers.SharedProjects,
    removed: tuple[str, ...],
    restored: dict[str, bytes],
    request: pytest.FixtureRequest,
) -> None:
    """Tracked-file discovery reads w/s's older lock for its .pvt member and stores hollow's
    inline listing, the empty object, before the restore of the missing tracked path. The run
    restores that path from it, then skips every stage; each prediction the case reads
    (``_PARTS``) agrees, writing nothing. With the object already in the cache the restore needs
    no such store."""
    root, home = projects.git_project("published", _helper_seed, tmp_path / "subject")
    for relpath in removed:
        _helper_remove(root / relpath)

    measured = _helper_measure(root, home, _surfaces(request))

    helpers.ok(measured.run)
    assert {
        stage: event["outcome"]
        for stage, event in helpers.completed_stages(measured.run.stdout).items()
    } == {"w/s": "skip", "w/c": "skip", "w/d": "skip"}, measured.run.stdout
    assert {relpath: (measured.run_root / relpath).read_bytes() for relpath in restored} == restored
    assert (measured.run_root / _H0_OBJECT).read_bytes() == b""
    _helper_agree(measured, root)


def test_tracked_restore_refuses_where_discovery_reads_no_older_lock_before_it(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects, request: pytest.FixtureRequest
) -> None:
    """With w/s's .pvt member gone, tracked-file discovery reads no lock, so nothing stores the
    empty object before the restore of data/raw/f.txt: the run refuses before any stage and
    stores nothing, and each prediction the case reads (``_PARTS``) refuses alike."""
    root, home = projects.git_project("published", _helper_seed, tmp_path / "subject")
    for relpath in ("data/raw/f.txt", _H0_OBJECT, "data/w/s/tree/m.pvt"):
        _helper_remove(root / relpath)

    measured = _helper_measure(root, home, _surfaces(request))

    assert (measured.run.returncode, helpers.completed_stages(measured.run.stdout)) == (1, {})
    assert keep_going_agreement._error(measured.run.stderr, (measured.run_root,)) == (
        "Error: The following tracked files are missing:\n  - <root>/data/raw/f.txt\n\n"
        + "These files are not in local cache.\n\n"
        + "Tip: Run 'pivot pull' to fetch from remote storage"
    ), measured.run.stderr
    assert not (measured.run_root / "data/raw/f.txt").exists()
    assert not (measured.run_root / _H0_OBJECT).exists()
    _helper_agree(measured, root)


def test_published_tracked_restore_parts_cover_every_surface() -> None:
    """Each case of the tests above has a part (``_PARTS``) of the surfaces, never empty, and no
    part names another case; between them the parts read each surface. A range
    ``PIVOT_DIFFERENTIAL_SEEDS`` names is one of the full grid (``_FULL``)."""
    restored_test = (
        test_tracked_restore_uses_the_empty_listing_an_older_lock_stores_during_discovery
    ).__name__
    cases = {
        *(f"{restored_test}[{param.id}]" for param in _REMOVED),
        test_tracked_restore_refuses_where_discovery_reads_no_older_lock_before_it.__name__,
    }
    outside = helpers.seeded_range_outside(_FULL)

    assert set(_PARTS) == cases
    for case, part in _PARTS.items():
        assert part and set(part) <= set(_SURFACES), case
    assert {surface for part in _PARTS.values() for surface in part} == set(_SURFACES)
    assert outside is None, outside
