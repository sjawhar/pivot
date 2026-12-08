from __future__ import annotations

# pyright: reportMissingImports=false
# pyright: reportUnknownVariableType=false
# pyright: reportUnknownParameterType=false
# pyright: reportUnknownArgumentType=false
# pyright: reportUnknownMemberType=false
# pyright: reportAny=false
from typing import TYPE_CHECKING, Literal

from pivot.types import ArtifactIdentity, CodeChange, DepChange, ParamChange, StageExplanation
from pivot_tui.client import (
    CommitResult,
    EngineStatus,
    EventBatch,
    PivotClient,
    PivotRpc,
    StageInfoResult,
    StagesResult,
    VersionedEvent,
)

if TYPE_CHECKING:
    from pathlib import Path


class MockClient:
    async def connect(self, socket_path: Path) -> None:
        _ = socket_path
        return None

    async def disconnect(self) -> None:
        return None

    def end_calls(self) -> None:
        return None

    async def run(self, stages: list[str] | None = None, *, force: bool = False) -> bool:
        _ = (stages, force)
        return True

    async def cancel(self) -> bool:
        return True

    async def commit(self) -> CommitResult:
        return CommitResult(committed=list[str](), failed=list[str]())

    async def status(self) -> EngineStatus:
        return EngineStatus(state="idle", running=list[str](), pending=list[str]())

    async def stages(self) -> StagesResult:
        return StagesResult(stages=list[str](), templates=dict[str, list[str]]())

    async def stage_info(self, stage: str) -> StageInfoResult:
        return StageInfoResult(
            name=stage, deps=list[ArtifactIdentity](), outs=list[ArtifactIdentity]()
        )

    async def explain(self, stage: str) -> StageExplanation:
        return StageExplanation(
            stage_name=stage,
            will_run=False,
            is_forced=False,
            reason="",
            code_changes=list[CodeChange](),
            param_changes=list[ParamChange](),
            dep_changes=list[DepChange](),
            upstream_stale=list[str](),
        )

    async def events_since(self, version: int) -> EventBatch:
        return EventBatch(version=version, events=list[VersionedEvent]())

    async def set_on_error(self, mode: Literal["fail", "keep_going"]) -> bool:
        _ = mode
        return True

    async def diff_output(
        self,
        path: str,
        old_hash: str | None,
        new_hash: str | None,
        *,
        max_rows: int = 50,
    ) -> dict[str, object]:
        _ = (path, old_hash, new_hash, max_rows)
        return dict[str, object]()


class MockRpc:
    """Implements only PivotRpc — no connect/disconnect."""

    async def run(self, stages: list[str] | None = None, *, force: bool = False) -> bool:
        _ = (stages, force)
        return True

    async def cancel(self) -> bool:
        return True

    async def commit(self) -> CommitResult:
        return CommitResult(committed=list[str](), failed=list[str]())

    async def status(self) -> EngineStatus:
        return EngineStatus(state="idle", running=list[str](), pending=list[str]())

    async def stages(self) -> StagesResult:
        return StagesResult(stages=list[str](), templates=dict[str, list[str]]())

    async def stage_info(self, stage: str) -> StageInfoResult:
        return StageInfoResult(
            name=stage, deps=list[ArtifactIdentity](), outs=list[ArtifactIdentity]()
        )

    async def explain(self, stage: str) -> StageExplanation:
        return StageExplanation(
            stage_name=stage,
            will_run=False,
            is_forced=False,
            reason="",
            code_changes=list[CodeChange](),
            param_changes=list[ParamChange](),
            dep_changes=list[DepChange](),
            upstream_stale=list[str](),
        )

    async def events_since(self, version: int) -> EventBatch:
        return EventBatch(version=version, events=list[VersionedEvent]())

    async def set_on_error(self, mode: Literal["fail", "keep_going"]) -> bool:
        _ = mode
        return True

    async def diff_output(
        self,
        path: str,
        old_hash: str | None,
        new_hash: str | None,
        *,
        max_rows: int = 50,
    ) -> dict[str, object]:
        _ = (path, old_hash, new_hash, max_rows)
        return dict[str, object]()


if TYPE_CHECKING:
    client: PivotClient = MockClient()
    rpc: PivotRpc = MockRpc()
    client_rpc: PivotRpc = client

    engine_status = EngineStatus(state="idle", running=["a"], pending=["b"])
    commit_result = CommitResult(committed=["a"], failed=["b"])
    stage_info = StageInfoResult(
        name="stage",
        deps=[ArtifactIdentity("dep", None)],
        outs=[ArtifactIdentity("out", None)],
    )
    versioned_event = VersionedEvent(version=1, event={"type": "log_line"})
    event_batch = EventBatch(version=1, events=[versioned_event])
    stages = StagesResult(stages=["demo/cut@a"], templates={"demo/cut": ["demo/cut@a"]})
    explanation = StageExplanation(
        stage_name="stage",
        will_run=True,
        is_forced=False,
        reason="reason",
        code_changes=list[CodeChange](),
        param_changes=list[ParamChange](),
        dep_changes=list[DepChange](),
        upstream_stale=list[str](),
    )
