"""Each prediction of a run over a stage whose lock an older pivot wrote, with its directory output
listed inline and no listing file beside it: the run's read of that lock stores the listing in the
cache, where the mapped stage's expansion and its instances' dependencies find it; a prediction
writes nothing in the cache and finds it in its walk's model of the cache (``cache.Published``)."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import yaml

from pivot import types
from pivot.storage import cache, listing
from tests import helpers
from tests.cli import test_skip_decision_agreement as agreement
from tests.storage import test_cache_tree_links as tree_links

if TYPE_CHECKING:
    import pathlib

# p/pack is mapped over the files of p/plan's directory output
_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, loaders, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def pack(entry: dict[str, int]) -> str:
    return str(entry["value"] * 2)


with Pipeline("p") as pipeline:
    pack(pipeline.map(plan(pipeline.input("plan.yaml", t=dict[str, int]))))
"""

type _Decisions = dict[str, tuple[str, str | None]]
"""Each stage's outcome and run key, by stage."""


def _helper_as_an_older_pivot_wrote_it(
    lock_path: pathlib.Path, listing_path: pathlib.Path
) -> bytes:
    """Rewrite p/plan's lock as an older pivot writes it: schema 2, its entries at the top level,
    its directory output listing its files inline under that pivot's own hash (any valid one),
    and no listing file beside it. Return the listing's bytes, which this pivot derives from the
    inline list again."""
    data = yaml.safe_load(lock_path.read_text())
    data.update(data.pop("records", {}))
    data["schema_version"] = 2
    listed = listing_path.read_bytes()
    members = listing.decode(listed)
    (out,) = data["outs"]
    del out["listing"], out["nfiles"], out["size"]
    out["hash"] = "0123456789abcdef"
    out["manifest"] = [dict(file) for file in members["files"]]
    out["empty_dirs"] = members["empty_dirs"]
    lock_path.write_text(yaml.safe_dump(data, sort_keys=False))
    listing_path.unlink()
    return listed


def _helper_status(root: pathlib.Path, home: pathlib.Path) -> _Decisions:
    proc = helpers.run_pivot(root, home, "status", "--json")
    _ = helpers.ok(proc)
    return {
        row["name"]: (row["outcome"], row["run_key"]) for row in json.loads(proc.stdout)["stages"]
    }


def _helper_dry_run(root: pathlib.Path, home: pathlib.Path) -> _Decisions:
    proc = helpers.run_pivot(root, home, "repro", "--dry-run", "--json")
    _ = helpers.ok(proc)
    stages = json.loads(proc.stdout)["stages"]
    return {name: (row["outcome"], row["run_key"]) for name, row in stages.items()}


def _helper_api(root: pathlib.Path, home: pathlib.Path) -> _Decisions:
    del home
    return {row["stage"]: (row["outcome"], row["run_key"]) for row in agreement._api_rows(root)}


def _helper_ran(root: pathlib.Path, home: pathlib.Path) -> _Decisions:
    """`pivot repro --json` in project ``root``, which must exit 0: each stage it completes, by
    the outcome and run key its completion carries."""
    proc = helpers.run_pivot(root, home, "repro", "--json")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return {
        event["stage"]: (event["outcome"], event["run_key"])
        for event in helpers.jsonl_events(proc.stdout)
        if event["type"] == "stage_complete"
    }


def test_each_prediction_finds_an_older_locks_inline_listing_without_storing_it(
    tmp_path: pathlib.Path,
) -> None:
    """p/plan's lock is an older pivot's: its directory output is listed inline, no listing file
    stands beside it, and the cache lacks the listing object. After `pivot status --json`,
    `pivot repro --dry-run --json` and `pivot.api.stage_decisions` every entry of the cache is as
    it was (type, mode, mtime and bytes), and each gives every stage the outcome and run key of
    the run that follows: p/pack expands over p/plan's files and each instance is current, read
    from the listing the walk keeps where the run's read of p/plan's lock stores it. That run
    then holds the listing in the cache."""
    root, home = helpers.git_project(tmp_path)
    (root / "pipeline.py").write_text(_PIPELINE)
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "plan.yaml").write_text("a: 1\nb: 2\n")
    _ = helpers.ok(helpers.run_pivot(root, home, "repro"))
    stages_dir = root / ".pivot" / "stages"
    listed = _helper_as_an_older_pivot_wrote_it(
        stages_dir / "p" / "plan.lock",
        listing.output_listing_path(stages_dir, types.ArtifactIdentity("p/plan", None)),
    )
    cache_root = root / ".pivot" / "cache"
    listing_object = cache.get_cache_path(cache_root / "files", listing.digest(listed))
    listing_object.unlink()
    before = tree_links._helper_cache_entries(cache_root)

    predicted = dict[str, _Decisions]()
    for name, predict in (
        ("status", _helper_status),
        ("repro --dry-run", _helper_dry_run),
        ("stage_decisions", _helper_api),
    ):
        predicted[name] = predict(root, home)
        assert tree_links._helper_cache_entries(cache_root) == before, f"{name} wrote the cache"
    ran = _helper_ran(root, home)

    assert predicted == dict.fromkeys(predicted, ran)
    assert {stage: outcome for stage, (outcome, _) in ran.items()} == {
        "p/plan": "skip",
        "p/pack@a": "skip",
        "p/pack@b": "skip",
    }
    assert listing_object.read_bytes() == listed, "the run stored the inline listing"
