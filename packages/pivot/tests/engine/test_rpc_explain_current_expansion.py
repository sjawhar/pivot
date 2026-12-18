from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, cast

import anyio
import pytest

from pivot import api, compose, exceptions, loaders
from pivot.compose import Pipeline
from pivot.engine import sources
from pivot.engine.agent_rpc import AgentRpcHandler
from pivot.engine.engine import Engine
from pivot.types import StageExplanation
from tests import helpers

if TYPE_CHECKING:
    from pathlib import Path


@compose.stage
def _helper_plan(
    raw: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], compose.directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in raw.items()}


@compose.stage
def _helper_cut(entry: dict[str, int]) -> dict[str, int]:
    return entry


@compose.stage
def _helper_spaced_plan(
    raw: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], compose.directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name} x.yaml": {"value": value} for name, value in raw.items()}


_CUT = "p/_helper_cut"


def _helper_pipeline(root: Path) -> Pipeline:
    with Pipeline("p", root=root) as pipeline:
        _helper_cut(pipeline.map(_helper_plan(pipeline.input("plan.yaml", t=dict[str, int]))))
    return pipeline


def _helper_spaced_pipeline(root: Path) -> Pipeline:
    with Pipeline("p", root=root) as pipeline:
        _helper_cut(
            pipeline.map(_helper_spaced_plan(pipeline.input("plan.yaml", t=dict[str, int])))
        )
    return pipeline


async def _run(engine: Engine, stages: list[str] | None) -> None:
    engine.add_source(sources.OneShotSource(stages=stages, force=False, reason="test"))
    await engine.run(exit_on_completion=True)


def test_explain_decides_a_mapped_stage_from_its_current_listing_as_stage_decisions_does(
    set_project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The serving session's run expanded `p/_helper_cut` over the plan's files a and b. A run
    outside the session then made `p/_helper_plan` current over the files a and c, and ran
    `p/_helper_cut@a` alone. `explain` decides the mapped stage and its instances from that
    current listing, as `stage_decisions` does on the same state, not from the session's run
    (its registry's instances or the keys it read): the mapped stage by the instances a and c;
    `p/_helper_cut@c`, a key added since the session's run, as `stage_decisions` decides it;
    and `p/_helper_cut@b`, a key removed since, refused as `stage_decisions` refuses it."""
    root = set_project_root
    monkeypatch.chdir(root)
    (root / "data" / "raw").mkdir(parents=True)
    plan = root / "data" / "raw" / "plan.yaml"
    plan.write_text("a: 1\nb: 2\n")

    async def _explain() -> tuple[frozenset[str] | None, list[StageExplanation | ValueError]]:
        async with Engine(pipeline=_helper_pipeline(root)) as session:
            await _run(session, None)
            plan.write_text("a: 1\nc: 2\n")
            async with Engine(pipeline=_helper_pipeline(root)) as outside:
                await _run(outside, [f"{_CUT}@a"])
            handler = AgentRpcHandler(engine=session)
            answers = list[StageExplanation | ValueError]()
            for stage in (_CUT, f"{_CUT}@c", f"{_CUT}@b"):
                try:
                    answer = await handler.handle_query("explain", {"stage": stage})
                    answers.append(cast("StageExplanation", answer))
                except ValueError as exc:
                    answers.append(exc)
            return session.expansion_keys(_CUT), answers

    session_keys, (template, added, removed) = anyio.run(_explain)
    with api.project_scope(root):
        decided = {row["stage"]: row for row in api.stage_decisions(_helper_pipeline(root))}
        with pytest.raises(exceptions.StageNotFoundError) as refused:
            api.stage_decisions(_helper_pipeline(root), [f"{_CUT}@b"])

    assert session_keys == frozenset({"a", "b"}), "the session's run read the files a and b"
    instances = sorted(name for name in decided if name.startswith(f"{_CUT}@"))
    assert instances == [f"{_CUT}@a", f"{_CUT}@c"], decided
    running = [name for name in instances if decided[name]["outcome"] == "run"]
    assert running == [f"{_CUT}@c"], decided
    assert not isinstance(template, ValueError), template
    named = [name for name in (f"{_CUT}@a", f"{_CUT}@b", f"{_CUT}@c") if name in template["reason"]]
    assert (template["will_run"], named) == (True, running), template
    assert not isinstance(added, ValueError), added
    row = decided[f"{_CUT}@c"]
    assert "outcome" in added and "run_key" in added and "waits_on" in added, added
    assert (
        added["stage_name"],
        added["reason"],
        added["outcome"],
        added["run_key"],
        added["waits_on"],
    ) == (row["stage"], row["reason"], row["outcome"], row["run_key"], row["waits_on"]), added
    assert isinstance(removed, ValueError), removed
    assert str(removed) == refused.value.format_user_message()


def test_explain_of_a_mapped_stage_its_expansion_refuses_names_it_as_stage_decisions_does(
    set_project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The plan's files have keys with a space, which name no stage, so the session's run fails
    `p/_helper_cut` when it expands it. `explain` of that mapped stage gives what
    `stage_decisions` gives it on the same state: cannot_run, with no run key, nothing it waits
    on, and the refusal as its reason, word for word."""
    root = set_project_root
    monkeypatch.chdir(root)
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "plan.yaml").write_text("a: 1\n")

    async def _explain() -> StageExplanation:
        async with Engine(pipeline=_helper_spaced_pipeline(root)) as session:
            await _run(session, None)
            handler = AgentRpcHandler(engine=session)
            return cast("StageExplanation", await handler.handle_query("explain", {"stage": _CUT}))

    answer = anyio.run(_explain)
    with api.project_scope(root):
        row = {row["stage"]: row for row in api.stage_decisions(_helper_spaced_pipeline(root))}[
            _CUT
        ]

    assert row["outcome"] == "cannot_run", row
    assert "outcome" in answer and "run_key" in answer and "waits_on" in answer, answer
    assert (answer["reason"], answer["outcome"], answer["run_key"], answer["waits_on"]) == (
        row["reason"],
        row["outcome"],
        row["run_key"],
        row["waits_on"],
    ), answer


def _helper_fail_restore(root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Edit by hand the output of `p/_helper_cut@a`, whose lock matches, so a run restores it,
    and make its directory a read-only mount (``helpers.mount_read_only``), so that restore
    fails after its decision. The output's path, which the restore's error names."""
    with api.project_scope(root):
        expanded = _helper_pipeline(root)
        api.stage_decisions(expanded)
        output = helpers.get_output_path(f"{_CUT}@a", pipeline=expanded)
    output.unlink()  # the run's output can be a read-only link of its cache object
    output.write_text("edited by hand\n")
    helpers.mount_read_only(monkeypatch, output.parent)
    return output


def test_explain_of_a_mapped_stage_counts_an_instance_whose_restore_fails_as_one_that_runs(
    set_project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The session's run expanded `p/_helper_cut` over a and b. Then `p/_helper_cut@a` is
    decided ``restore`` and its restore fails (``_helper_fail_restore``), so the run fails it, as
    it fails a stage that cannot run. `explain` of the mapped stage counts it among the instances
    that would run, naming it with the error, where `p/_helper_cut@b` is current; `explain` of
    the instance says it will run, keeping its outcome and run key."""
    root = set_project_root
    monkeypatch.chdir(root)
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "plan.yaml").write_text("a: 1\nb: 2\n")

    async def _explain() -> tuple[Path, StageExplanation, StageExplanation]:
        async with Engine(pipeline=_helper_pipeline(root)) as session:
            await _run(session, None)
            output = _helper_fail_restore(root, monkeypatch)
            handler = AgentRpcHandler(engine=session)
            template = await handler.handle_query("explain", {"stage": _CUT})
            instance = await handler.handle_query("explain", {"stage": f"{_CUT}@a"})
            return output, cast("StageExplanation", template), cast("StageExplanation", instance)

    output, answer, instance = anyio.run(_explain)
    with api.project_scope(root):
        decided = {row["stage"]: row for row in api.stage_decisions(_helper_pipeline(root))}

    failed = decided[f"{_CUT}@a"]
    assert (failed["outcome"], decided[f"{_CUT}@b"]["outcome"]) == ("restore", "skip"), decided
    assert str(output) in failed["reason"], failed
    assert (answer["will_run"], answer["reason"]) == (
        True,
        f"Expanded into 2 stages; would run: {_CUT}@a ({failed['reason']})",
    ), answer
    assert "outcome" in instance and "run_key" in instance, instance
    assert (instance["will_run"], instance["outcome"], instance["run_key"]) == (
        True,
        "restore",
        failed["run_key"],
    ), instance
