"""Each prediction of a run over a stage whose lock an older pivot wrote, with its directory output
listed inline and no listing file beside it: the run's read of that lock stores the listing in the
cache, where the mapped stage's expansion and its instances' dependencies find it; a prediction
writes nothing in the cache and finds it in its walk's model of the cache (``cache.Published``)."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest
import yaml

from pivot import cli, types
from pivot.storage import cache, listing
from tests import buckets, conftest, helpers
from tests.cli import test_skip_decision_agreement as agreement
from tests.storage import test_cache_tree_links as tree_links

if TYPE_CHECKING:
    import pathlib

    import click.testing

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


# p/mirror copies p/plan's directory output into its own, and p/pack is mapped over p/mirror's:
# the two directories list the same files, so one listing records both
_MIRRORED_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, loaders, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def mirror(
    files: dict[str, dict[str, int]],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return dict(files)


@stage
def pack(entry: dict[str, int]) -> str:
    return str(entry["value"] * 2)


with Pipeline("p") as pipeline:
    pack(pipeline.map(mirror(plan(pipeline.input("plan.yaml", t=dict[str, int])))))
"""


@pytest.fixture
def bucket(moto_services: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> buckets.S3Bucket:
    """A fresh bucket on the in-process moto server, as the remote ``s3://<bucket>/cache``."""
    return buckets.reached_s3_bucket(moto_services["s3"], monkeypatch)


def _helper_cli(
    runner: click.testing.CliRunner, listing_object: pathlib.Path, *argv: str
) -> click.testing.Result:
    """`pivot <argv>` in this process, in the project of the working directory, with the cache
    lacking ``listing_object``, as a fresh clone lacks it."""
    listing_object.unlink(missing_ok=True)
    return runner.invoke(cli.cli, list(argv))


def _helper_restored(result: click.testing.Result, output: pathlib.Path) -> tuple[int, bytes]:
    """The exit code of ``result``, a command that restores ``output``, and the bytes it left
    there (empty where it left none)."""
    return result.exit_code, output.read_bytes() if output.is_file() else b""


def test_each_command_that_expands_finds_the_listing_two_older_locks_hold(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, bucket: buckets.S3Bucket
) -> None:
    """p/plan's and p/mirror's locks are an older pivot's, each listing its directory inline, and
    both directories list the same files, so they record one listing L; no listing file stands
    beside them, the cache lacks L, and the remote holds nothing. The run reads p/plan's lock
    first, storing L in the cache, and p/mirror's finds it there: p/pack expands over a and b.
    `pivot list`, `pivot dag`, `pivot checkout` and `pivot pull p/pack` each walk the two locks in
    that order, keeping L where each lock read stores it, also p/mirror's, whose walk's model of
    the cache already held L, and expand p/pack as the run does: the list and the graph name its
    two instances, and the checkout and the pull restore p/pack@a's output, which was gone."""
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        (root / "pipeline.py").write_text(_MIRRORED_PIPELINE)
        (root / "data" / "raw").mkdir(parents=True)
        (root / "data" / "raw" / "plan.yaml").write_text("a: 1\nb: 2\n")
        (root / ".pivot" / "config.yaml").write_text(
            yaml.safe_dump({"remotes": {"origin": bucket.remote.url}})
        )
        assert runner.invoke(cli.cli, ["repro"]).exit_code == 0
        stages_dir = root / ".pivot" / "stages"
        (listed,) = {
            _helper_as_an_older_pivot_wrote_it(
                stages_dir / f"{stage}.lock",
                listing.output_listing_path(stages_dir, types.ArtifactIdentity(stage, None)),
            )
            for stage in ("p/plan", "p/mirror")
        }
        listing_object = cache.get_cache_path(
            root / ".pivot" / "cache" / "files", listing.digest(listed)
        )
        packed = root / "data" / "p" / "pack@a.txt"
        packed_bytes = packed.read_bytes()

        templates = json.loads(_helper_cli(runner, listing_object, "list", "--json").stdout)[
            "templates"
        ]
        graph = _helper_cli(runner, listing_object, "dag", "--stages").stdout
        packed.unlink()
        checked_out = _helper_restored(_helper_cli(runner, listing_object, "checkout"), packed)
        packed.unlink(missing_ok=True)
        pulled = _helper_restored(_helper_cli(runner, listing_object, "pull", "p/pack"), packed)
        ran = _helper_cli(runner, listing_object, "repro", "--jsonl")
        ran_graph = runner.invoke(cli.cli, ["dag", "--stages"]).stdout

    instances = sorted(name for name in helpers.completed_stages(ran.stdout) if "@" in name)
    assert instances == ["p/pack@a", "p/pack@b"], ran.output
    assert {
        "list": {template["name"]: template["instances"] for template in templates},
        "dag": graph,
        "checkout": checked_out,
        "pull": pulled,
    } == {
        "list": {"p/pack": instances},
        "dag": ran_graph,
        "checkout": (0, packed_bytes),
        "pull": (0, packed_bytes),
    }
