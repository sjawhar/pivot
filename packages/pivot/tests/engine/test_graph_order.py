from __future__ import annotations

import json
import shutil
import sys
from typing import TYPE_CHECKING, Any, cast

import anyio

from pivot.engine import engine, sinks, sources
from pivot.types import OnError
from tests import helpers
from tests.cli import test_orphan_removal_agreement as orphan_agreement
from tests.cli import test_skip_decision_agreement as agreement

if TYPE_CHECKING:
    import pathlib

    from pivot import api

# p/cut is mapped over p/plan's files, each instance writing data/p/cut@<key>.yaml. p/look,
# registered once those ran (``_LOOK``), reads p/cut@x's file as an input of its own, and p/one
# to p/four (``_BESIDE``) each read beside.txt alone. The stage DAG holds the stages in their
# registered order and the mapped stage p/cut after them.
_PIPELINE = """\
import pathlib
from typing import Annotated

from pivot import Pipeline, directory, loaders, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def cut(entry: dict[str, int]) -> dict[str, int]:
    return {"cut": entry["value"] * 2}


@stage
def look(seen: pathlib.Path) -> dict[str, int]:
    return {"seen": int(seen.exists())}


@stage
def one(text: pathlib.Path) -> dict[str, int]:
    return {"one": 1}


@stage
def two(text: pathlib.Path) -> dict[str, int]:
    return {"two": 2}


@stage
def three(text: pathlib.Path) -> dict[str, int]:
    return {"three": 3}


@stage
def four(text: pathlib.Path) -> dict[str, int]:
    return {"four": 4}


with Pipeline("p") as pipeline:
    planned = plan(pipeline.input("plan.yaml", t=dict[str, int]))
    cut(pipeline.map(planned))
"""

_LOOK = '    look(pipeline.input("seen", path="data/p/cut@x.yaml", t=pathlib.Path))\n'

_BESIDE = "".join(
    f'    {name}(pipeline.input("text", path="beside.txt", t=pathlib.Path))\n'
    for name in ("one", "two", "three", "four")
)

# Hash seeds under which a set of p/plan, p/look and p/cut, filled in the order either test's plan
# fills it, yields p/cut before p/look under one seed and after it under another
_SEEDS = ("0", "1", "4")

# Run under a set PYTHONHASHSEED in the project at the working directory: the RPC `explain` of
# p/look by a session across every pipeline that keeps going and has run nothing, as JSON
_EXPLAIN_LOOK = """\
import json
import pathlib

import anyio

from pivot import api, discovery
from pivot.engine import agent_rpc, engine
from pivot.types import OnError


async def _explain():
    root = pathlib.Path.cwd()
    with api.project_scope(root):
        pipeline = discovery.discover_pipeline(project_root=root)
        async with engine.Engine(
            pipeline=pipeline, all_pipelines=True, on_error=OnError.KEEP_GOING
        ) as session:
            handler = agent_rpc.AgentRpcHandler(engine=session)
            return await handler.handle_query("explain", {"stage": "p/look"})


print(json.dumps(anyio.run(_explain)))
"""


def _project(tmp_path: pathlib.Path) -> tuple[pathlib.Path, str]:
    """``_PIPELINE`` run over keys a and x, then p/plan run over key a alone, which expands
    nothing, so p/cut@x keeps its lock and its file; then p/look registered and run, reading that
    file; then p/one to p/four registered, none of them run. One worker (``core.max_workers``),
    so a run settles one stage at a time, in its order. The project, and the run key of p/look."""
    root, _ = helpers.git_project(tmp_path)
    (root / "pipeline.py").write_text(_PIPELINE)
    orphan_agreement._write_plan(root, {"a": 1, "x": 3})
    agreement._seed(root)
    orphan_agreement._write_plan(root, {"a": 1})
    agreement._seed(root, "p/plan")
    (root / "pipeline.py").write_text(_PIPELINE + _LOOK)
    look = agreement._seed(root, "p/look")["p/look"]
    (root / "pipeline.py").write_text(_PIPELINE + _LOOK + _BESIDE)
    helpers.ok(agreement._cli(root, "config", "set", "core.max_workers", "1"))
    assert (root / "data" / "p" / "cut@x.yaml").is_file()
    return root, look


async def _rerun(pipeline: api.PipelineLike) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """The stages a reload of a session across every pipeline that keeps going reruns
    (``Engine.rerun_stages``), and each stage's completion in a one-shot run of the request that
    reload makes of them (``Engine.session_request``). Outside a watch session that run's start
    is in leave-out mode, which rebuilds the stage DAG and orders it as the rerun's start does."""
    async with engine.Engine(
        pipeline=pipeline, all_pipelines=True, on_error=OnError.KEEP_GOING
    ) as session:
        collector = sinks.ResultCollectorSink()
        session.add_sink(collector)
        stages = session.rerun_stages().stages
        session.add_source(
            sources.OneShotSource.from_request(
                session.session_request(stages, force=False, reason="test")
            )
        )
        await session.run(exit_on_completion=True)
        results = cast("dict[str, dict[str, Any]]", cast("object", await collector.get_results()))
        return stages, results


def test_explain_in_a_session_predicts_its_reruns_order_under_any_hash_seed(
    tmp_path: pathlib.Path,
) -> None:
    """beside.txt is missing: a reload's rerun leaves out p/one to p/four and reruns p/plan,
    p/look and p/cut, in the order of the stage DAG rebuilt without the four, p/plan, p/look,
    p/cut. With one worker, p/look settles before p/cut expands and removes p/cut@x, so it skips.
    The RPC `explain` of p/look, by a session that has run nothing, in a process under each of
    three hash seeds, predicts that rerun on the whole stage DAG, where those three stages hold
    under half of it: it gives the rerun's outcome, run key and `waits_on`."""
    root, look = _project(tmp_path)
    answers = dict[str, dict[str, object]]()
    for seed in _SEEDS:
        proc = helpers.run_cli(
            root,
            root.parent / "home",
            sys.executable,
            "-c",
            _EXPLAIN_LOOK,
            extra_env={"PYTHONHASHSEED": seed},
        )
        helpers.ok(proc)
        answers[seed] = json.loads(proc.stdout)

    with agreement._loaded(root) as pipeline:
        rerun, ran = anyio.run(_rerun, pipeline)

    assert rerun == ["p/plan", "p/look", "p/cut"]
    assert (ran["p/look"]["outcome"], ran["p/look"]["run_key"]) == ("skip", look), ran
    assert not (root / "data" / "p" / "cut@x.yaml").exists(), "the rerun removed p/cut@x"
    for seed, answer in answers.items():
        assert (answer.get("outcome"), answer.get("run_key"), answer.get("waits_on")) == (
            "skip",
            look,
            [],
        ), (seed, answer)


def test_status_and_a_run_of_targets_take_one_order_under_any_hash_seed(
    tmp_path: pathlib.Path,
) -> None:
    """`pivot status p/cut p/look` and `pivot repro p/cut p/look`, where p/plan, p/cut and p/look
    hold under half of the stage DAG, each in a process under each of three hash seeds, each run
    on a copy of its own. Each run takes them in the stage DAG's own order, p/plan, p/look, p/cut,
    so with one worker p/look skips before p/cut expands and removes p/cut@x, and each status
    gives each stage that run's outcome, run key and stages waited on."""
    root, look = _project(tmp_path)
    (root / "beside.txt").write_text("beside\n")
    home = root.parent / "home"
    targets = ("p/cut", "p/look")
    shown = dict[str, dict[str, agreement.Seen]]()
    for seed in _SEEDS:
        proc = helpers.run_pivot(
            root, home, "status", *targets, "--json", extra_env={"PYTHONHASHSEED": seed}
        )
        helpers.ok(proc)
        shown[seed] = {
            row["name"]: agreement._seen(
                row, row["upstream_stale"] if row["status"] != "not_expanded" else None
            )
            for row in json.loads(proc.stdout)["stages"]
            if row["status"] != "orphaned"
        }
    ran = dict[str, dict[str, agreement.Seen]]()
    for seed in _SEEDS:
        copied = tmp_path / f"run-{seed}" / "project"
        shutil.copytree(root, copied, symlinks=True)
        proc = helpers.run_pivot(
            copied, home, "repro", *targets, "--json", extra_env={"PYTHONHASHSEED": seed}
        )
        done = agreement._Ran(proc)
        agreement._exits_as_it_fails(done)
        ran[seed] = done
        assert not (copied / "data" / "p" / "cut@x.yaml").exists(), "the run removed p/cut@x"

    reference = ran[_SEEDS[0]]
    assert reference["p/look"] == agreement.Seen("skip", look, []), reference
    assert ran == dict.fromkeys(_SEEDS, reference), ran
    assert shown == dict.fromkeys(_SEEDS, reference), (shown, reference)
