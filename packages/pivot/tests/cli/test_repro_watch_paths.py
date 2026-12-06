"""Watch-path wiring tests for ``pivot repro``."""

from __future__ import annotations

import pathlib

import pytest

from pivot.cli import helpers as cli_helpers
from pivot.cli import repro
from pivot.compose import Pipeline, stage
from pivot.engine import engine
from pivot.engine import sources as engine_sources
from pivot.types import OnError


@stage
def _helper_watch_output() -> dict[str, int]:
    return {"value": 1}


def test_watch_paths_include_project_root(mock_discovery: Pipeline) -> None:
    """Initial watch wiring covers pipeline.py and imported project modules."""
    with mock_discovery:
        _helper_watch_output()

    paths = repro._watch_paths_from_registry(cli_helpers.get_all_stages())

    assert paths == [mock_discovery.root]


@pytest.mark.parametrize("force", [False, True], ids=["unforced", "forced"])
def test_watch_sources_request_startup_run(force: bool) -> None:
    """Watch mode runs the pipeline once at startup, with the session's run options; skip
    detection keeps cached stages cached. The request leaves its error mode to the session
    (None), which the engine gives it when it takes the request."""
    eng = engine.Engine(resource_capacity={"gpu": 2}, no_commit=True, on_error=OnError.KEEP_GOING)

    repro._configure_watch_sources(
        eng, [pathlib.Path("/project")], 300, force=force, stages=["demo/clean"]
    )

    initial_runs = [s for s in eng.sources if isinstance(s, engine_sources.DeferredRequestSource)]
    assert len(initial_runs) == 1, "watch mode must request one startup run"
    request = initial_runs[0]._make_request()
    assert request["force"] is force
    assert request["stages"] == ["demo/clean"]
    assert (request["resource_capacity"], request["no_commit"], request["on_error"]) == (
        {"gpu": 2},
        True,
        None,
    ), "the startup run should take the session's run options and leave its mode to the session"
