"""The run's state directory, its database and the cache's state directory are made in the
writing branch of its start (``engine.start.plan``), after the checks that come before them: a run
its start refuses there makes none of them, as its prediction makes none."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from pivot import config, exceptions, project
from pivot import state_dir as state_dir_mod
from pivot.compose import Pipeline, stage
from pivot.engine import start
from pivot.engine.engine import Engine
from pivot.types import OnError

if TYPE_CHECKING:
    import pathlib


@stage
def _helper_read_cached(raw: str) -> str:
    return raw


def _helper_prediction_refusal(pipeline: Pipeline) -> str:
    """The error the start of a prediction of a run of every stage refuses with."""
    with (
        state_dir_mod.entry_invocation(pipeline.resolved_state_dirs),
        pytest.raises(exceptions.PipelineConfigError) as refused,
    ):
        start.plan(
            pipeline,
            None,
            single_stage=False,
            force=False,
            on_error=OnError.FAIL,
            all_pipelines=False,
            allow_uncached_incremental=False,
            checkout_missing=False,
            resource_capacity={},
            cpu_capacity=1,
            cache_dir=config.locate_cache_dir(),
            writes=False,
        )
    return str(refused.value)


@pytest.mark.anyio
async def test_a_run_its_start_refuses_before_the_state_directory_makes_none(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The project keeps its state in ``state`` (``core.state_dir``), which does not exist yet,
    and its cache in ``state/objects``, where the pipeline's input lies: the start's first check
    refuses the pipeline (a cache in the project hides that input). The run refuses with the
    error the start of its prediction gives, and, as that prediction, leaves no ``state``."""
    (tmp_path / ".pivot").mkdir()
    (tmp_path / ".git").mkdir()
    (tmp_path / ".pivot" / "config.yaml").write_text(
        "core:\n  state_dir: state\ncache:\n  dir: state/objects\n"
    )
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    monkeypatch.chdir(tmp_path)
    with Pipeline("hidden", root=tmp_path) as pipeline:
        _helper_read_cached(
            pipeline.input("state/objects/raw.txt", path="state/objects/raw.txt", t=str)
        )
    predicted = _helper_prediction_refusal(pipeline)
    assert not (tmp_path / "state").exists(), "the prediction made the state directory"

    async with Engine(pipeline=pipeline) as engine:
        with pytest.raises(exceptions.PipelineConfigError) as refused:
            await engine._orchestrate_execution(
                stages=None,
                force=False,
                single_stage=False,
                parallel=False,
                max_workers=1,
                resource_capacity={},
                no_commit=False,
                on_error=OnError.FAIL,
                cache_dir=None,
            )

    assert str(refused.value) == predicted
    assert not (tmp_path / "state").exists(), "the run made the state directory before its start"
