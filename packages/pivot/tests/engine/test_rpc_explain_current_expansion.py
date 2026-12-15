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


_CUT = "p/_helper_cut"


def _helper_pipeline(root: Path) -> Pipeline:
    with Pipeline("p", root=root) as pipeline:
        _helper_cut(pipeline.map(_helper_plan(pipeline.input("plan.yaml", t=dict[str, int]))))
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
