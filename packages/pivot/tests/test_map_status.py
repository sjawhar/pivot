"""What ``pivot status`` reports for a stage mapped over a directory output (``Pipeline.map``).

In a fresh process no template is expanded, so the lock, listing and restart-proof files of its
instances belong to no registered stage. They are not orphaned lock files: a run expands the
template again, and removes an instance whose key left the plan at expansion; ``pivot status``
lists such an instance as orphaned (``tests/cli/test_map_removal.py``). A lock that names no
mapped stage (one a pivot before ``instance_of`` wrote) or that cannot be read proves nothing
about its files while no plan is known for them, so status reports neither; only a lock that
names another stage is a removed stage's, whatever its name.

While a mapped stage waits on its producer, its existing instances hold the paths their
removal at its expansion deletes, those their ``nocommit:`` records record among them: a stage
that reads one waits on the mapped stage.
"""

import json
import os
import pathlib
from collections.abc import Callable
from typing import Annotated

import click.testing
import pytest
import xxhash

from conftest import isolated_pivot_dir
from pivot import api, cli, compose, discovery, expansion, loaders, status
from pivot.storage import lock
from pivot.types import ArtifactIdentity, LockData, identity_key
from tests import helpers
from tests.cli import map_removal_project


@compose.stage
def _helper_plan(
    raw: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], compose.directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in raw.items()}


@compose.stage
def _helper_cut(entry: dict[str, int]) -> dict[str, int]:
    return entry


def test_an_unexpanded_instances_files_are_not_orphans(set_project_root: pathlib.Path) -> None:
    root = set_project_root
    with compose.Pipeline("p", root=root) as pipeline:
        plan = _helper_plan(pipeline.input("plan.yaml", t=dict[str, int]))
        _helper_cut(pipeline.map(plan))
    stages_dir = root / ".pivot" / "stages"
    identity = ArtifactIdentity("p/_helper_cut@a", None)
    lock.StageLock("p/_helper_cut@a", stages_dir).write(
        LockData(
            code_manifest={"self:_helper_cut": "0123456789abcdef"},
            params={},
            dep_hashes={},
            output_hashes={identity: {"hash": "fedcba9876543210", "isexec": False}},
            output_paths={identity: "data/p/_helper_cut@a.yaml"},
            instance_of="p/_helper_cut",
        )
    )
    for name in ("_helper_cut@a=.listing", "_helper_cut@a.incremental", "_helper_cut@b.lock"):
        (stages_dir / "p" / name).write_text("")
    (stages_dir / "p" / "gone.lock").write_text("")
    other = ArtifactIdentity("p/_helper_cut@c", None)
    lock.StageLock("p/_helper_cut@c", stages_dir).write(
        LockData(
            code_manifest={"self:_helper_cut": "0123456789abcdef"},
            params={},
            dep_hashes={},
            output_hashes={other: {"hash": "fedcba9876543210", "isexec": False}},
            output_paths={other: "data/p/_helper_cut@c.yaml"},
            instance_of="p/_helper_other",
        )
    )
    all_stages = {name: pipeline.get_stage(name) for name in pipeline.list_stages()}

    orphaned = status.find_orphaned_lock_files(
        all_stages, pipeline, {}, expansion.empty_expansion(), lock.ForeseenStores.empty(None), None
    )

    assert orphaned == ["p/_helper_cut@c", "p/gone"], orphaned


def test_an_unexpanded_instances_unreadable_lock_is_no_orphan(
    set_project_root: pathlib.Path,
) -> None:
    """A lock that cannot be read proves no membership, so while its template is not expanded
    its files are not reported as a removed stage's, even when what it would say names another
    stage."""
    root = set_project_root
    with compose.Pipeline("p", root=root) as pipeline:
        plan = _helper_plan(pipeline.input("plan.yaml", t=dict[str, int]))
        _helper_cut(pipeline.map(plan))
    stages_dir = root / ".pivot" / "stages"
    identity = ArtifactIdentity("p/_helper_cut@d", None)
    stage_lock = lock.StageLock("p/_helper_cut@d", stages_dir)
    stage_lock.write(
        LockData(
            code_manifest={"self:_helper_cut": "0123456789abcdef"},
            params={},
            dep_hashes={},
            output_hashes={identity: {"hash": "fedcba9876543210", "isexec": False}},
            output_paths={identity: "data/p/_helper_cut@d.yaml"},
            instance_of="p/_helper_other",
        )
    )
    stage_lock.path.chmod(0)
    if os.access(stage_lock.path, os.R_OK):
        pytest.skip("this user reads a file whose mode allows no read (root)")
    all_stages = {name: pipeline.get_stage(name) for name in pipeline.list_stages()}

    try:
        orphaned = status.find_orphaned_lock_files(
            all_stages,
            pipeline,
            {},
            expansion.empty_expansion(),
            lock.ForeseenStores.empty(None),
            None,
        )
    finally:
        stage_lock.path.chmod(0o644)

    assert orphaned == [], orphaned


# p/cut is mapped over p/plan's files, writing a plot under plots/p, and p/use is mapped over
# p/names' files, each instance reading the path READ, which no stage writes. An instance joins
# the run's order behind every mapped stage, so p/use@k comes after p/cut
_WAITING = """\
import pathlib
from typing import Annotated

from pivot import Pipeline, directory, loaders, plot, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def names(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def cut(
    entry: dict[str, int],
) -> Annotated[dict[str, int], plot, loaders.YAML[dict[str, int]]()]:
    return {"cut": entry["value"] * 2}


@stage
def use(entry: dict[str, int], seen: pathlib.Path) -> dict[str, int]:
    return {"value": entry["value"], "seen": int(seen.exists())}


with Pipeline("p") as pipeline:
    cut(pipeline.map(plan(pipeline.input("plan.yaml", t=dict[str, int]))))
    use(
        pipeline.map(names(pipeline.input("names.yaml", t=dict[str, int]))),
        pipeline.input("seen", path="READ", t=pathlib.Path),
    )
"""


def _raw_input(root: pathlib.Path, name: str, keys: tuple[str, ...]) -> None:
    raw = root / "data" / "raw" / f"{name}.yaml"
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text("".join(f"{key}: 1\n" for key in keys))


def _cut_recorded(root: pathlib.Path, suffix: str) -> None:
    """p/cut@x's `nocommit:` record of its output, the bytes its lock records, at plots/p/cut@x
    with ``suffix``, naming p/cut as its mapped stage."""
    key = identity_key(ArtifactIdentity("p/cut@x", None))
    map_removal_project.rewrite_no_commit_record(
        root / ".pivot",
        "p/cut@x",
        {
            "output_hashes": {key: xxhash.xxh64(b"cut: 2\n").hexdigest()},
            "output_paths": {key: f"plots/p/cut@x{suffix}"},
            "instance_of": "p/cut",
        },
    )


def _helper_record_alone(root: pathlib.Path) -> None:
    """p/cut@x's lock deleted and its output kept in its `nocommit:` record alone, at the path
    the lock recorded, as a `--no-commit` run of a never committed instance leaves it."""
    _cut_recorded(root, ".yaml")
    (lock.get_stages_dir(root / ".pivot") / "p" / "cut@x.lock").unlink()


def _helper_record_after_the_lock(root: pathlib.Path) -> None:
    """p/cut@x's lock kept, recording plots/p/cut@x.yaml, and a later `nocommit:` record of the
    same output at plots/p/cut@x.json, written there, as a `--no-commit` run after p/cut wrote
    JSON leaves it."""
    _cut_recorded(root, ".json")
    (root / "plots" / "p" / "cut@x.json").write_text('{"cut": 2}\n')


@pytest.mark.parametrize(
    ("form", "read"),
    [
        pytest.param(_helper_record_alone, "plots/p/cut@x.yaml", id="record-alone"),
        pytest.param(
            _helper_record_after_the_lock, "plots/p/cut@x.json", id="record-after-the-lock"
        ),
    ],
)
def test_a_stage_reading_a_path_only_a_waiting_instances_record_holds_waits_on_its_mapped_stage(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    form: Callable[[pathlib.Path], None],
    read: str,
) -> None:
    """p/plan, p/names and p/cut are committed (`pivot commit`, which runs nothing), p/plan and
    p/cut over keys a, b and x, p/names over key k, and p/cut@x's `nocommit:` record holds
    ``read``, which no lock of it holds (``form``), and which p/use@k reads. p/plan's input then
    holds a and b alone, so p/plan runs and p/cut waits on it: its expansion removes p/cut@x,
    deleting ``read``. So `pivot.api.stage_decisions` and `pivot status` give p/use@k `waits` on
    p/cut, with no run key. Once p/cut has run, the path is gone, and the decision of p/use@k
    is the run's: `cannot_run`, as a run of p/use@k alone refuses before any stage."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        (root / "pipeline.py").write_text(_WAITING.replace("READ", read))
        for name, keys in (("plan", ("a", "b", "x")), ("names", ("k",))):
            _raw_input(root, name, keys)
            for key in keys:
                listed = root / "data" / "p" / name / f"{key}.yaml"
                listed.parent.mkdir(parents=True, exist_ok=True)
                listed.write_text("value: 1\n")
        plots = root / "plots" / "p"
        plots.mkdir(parents=True)
        for key in ("a", "b", "x"):
            (plots / f"cut@{key}.yaml").write_text("cut: 2\n")
        for target in ("p/plan", "p/names", "p/cut"):
            committed = runner.invoke(cli.cli, ["commit", target])
            assert committed.exit_code == 0, committed.output
        form(root)
        _raw_input(root, "plan", ("a", "b"))
        pipeline = discovery.discover_pipeline(project_root=root)
        assert pipeline is not None, "the project defines a pipeline"

        decided = {
            row["stage"]: (row["outcome"], row["run_key"] is None, row["waits_on"])
            for row in api.stage_decisions(pipeline)
        }
        shown = runner.invoke(cli.cli, ["status", "--json"])
        assert shown.exit_code == 0, shown.output
        (row,) = [row for row in json.loads(shown.stdout)["stages"] if row["name"] == "p/use@k"]
        ran = runner.invoke(cli.cli, ["repro", "p/cut"])
        assert ran.exit_code == 0, ran.output
        gone = not (root / read).exists()
        pipeline = discovery.discover_pipeline(project_root=root)
        assert pipeline is not None, "the project defines a pipeline"
        (after,) = [
            row for row in api.stage_decisions(pipeline, ["p/use@k"]) if row["stage"] == "p/use@k"
        ]
        refused = runner.invoke(cli.cli, ["repro", "p/use@k", "--json"])

    assert decided == {
        "p/plan": ("run", False, []),
        "p/names": ("skip", False, []),
        "p/cut": ("waits", True, ["p/plan"]),
        "p/use@k": ("waits", True, ["p/cut"]),
    }
    assert (row["outcome"], row["run_key"], row["upstream_stale"]) == ("waits", None, ["p/cut"])
    assert gone, "the expansion of p/cut removes p/cut@x"
    assert (after["outcome"], after["run_key"], after["waits_on"]) == ("cannot_run", None, [])
    assert refused.exit_code == 1, refused.output
    events = helpers.jsonl_events(refused.stdout)
    assert [event for event in events if event["type"] == "stage_start"] == [], events
