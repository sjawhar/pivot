"""A user's symlink whose target text ends in `/` (`data -> raw/`, as one made while raw was a
directory) to a tracked file the workspace lacks, its `.pvt` and its cache object kept. With
`--checkout-missing` the run's start restores raw as a file, so its check of the stages' inputs
finds no file at data (the kernel's lookup meets `ENOTDIR`): `pivot repro --all --keep-going`
leaves the stage that reads data out and runs the other. Each prediction of that run, `--dry-run`
and `--explain`, reads data through the start's record of that restore and decides alike, not
with the `EISDIR` an open that makes raw would meet."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import pytest

from tests import helpers
from tests.cli import test_checkout_missing_predictions as checkout_missing

if TYPE_CHECKING:
    import pathlib

_READER = "test/read"
_KEEP = "test/keep"


@pytest.fixture(scope="module")
def initialized(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """A directory holding an empty pivot project in a git repository and its home
    (``helpers.git_project``), made once; each test's projects are copies of it."""
    made = tmp_path_factory.mktemp("initialized")
    helpers.git_project(made)
    return made


def _slashed_link_to_a_missing_tracked_file(root: pathlib.Path, home: pathlib.Path) -> None:
    """data/raw/raw tracked, its object in the cache, then deleted; data/raw/data a symlink to
    ``raw/``."""
    raw = checkout_missing._write(root, "data/raw/raw", "r")
    checkout_missing._track(root, home, "data/raw/raw")
    raw.unlink()
    (root / "data/raw/data").symlink_to("raw/")


@pytest.mark.parametrize("surface_name", ["leave_out_dry_run", "leave_out_explain"])
def test_a_slashed_link_to_a_restored_file_leaves_its_reader_out_as_the_run_does(
    tmp_path: pathlib.Path, initialized: pathlib.Path, surface_name: str
) -> None:
    """test/read reads data/raw/data, test/keep reads nothing. The leave-out run with
    `--checkout-missing` restores data/raw/raw, leaves test/read out and runs test/keep. Its
    prediction ``surface_name``, on a copy of the project, leaves each entry of the workspace as
    it was and agrees with it (``checkout_missing._assert_agree``): no refusal, test/read left
    out, test/keep given the run's outcome."""
    tree = checkout_missing._Tree(
        'read(pipeline.input("data", t=str))',
        _slashed_link_to_a_missing_tracked_file,
        None,
        ("data/raw/raw",),
    )
    surface = checkout_missing._surfaces(_READER)[surface_name]
    (predicting, home), (root, run_home) = checkout_missing._projects(
        initialized, tmp_path, tree, 1
    )
    assert [os.readlink(made / "data/raw/data") for made in (predicting, root)] == ["raw/"] * 2
    before = checkout_missing._entries(predicting)

    predicted = helpers.run_pivot(predicting, home, *surface.prediction, "--checkout-missing")
    ran = helpers.run_pivot(root, run_home, *surface.run, "--checkout-missing")

    shown = f"{predicted.stdout}{predicted.stderr}\n--- the run\n{ran.stdout}{ran.stderr}"
    assert checkout_missing._entries(predicting) == before, shown
    checkout_missing._assert_agree(surface_name, predicted, surface, ran, (predicting, root))
    completed = helpers.completed_stages(ran.stdout)
    assert (sorted(completed), (root / "data/raw/raw").is_file()) == ([_KEEP], True), shown
