"""A user's symlink whose target text ends in `/` (`data -> raw/`, as one made while raw was a
directory) to a tracked file the workspace lacks, its `.pvt` and its cache object kept. With
`--checkout-missing` the run's start restores raw as a file, and its check of the stages' inputs
finds no file at data, as the kernel's lookup meets `ENOTDIR` there: in leave-out mode (`pivot
repro --all --keep-going`) the run leaves the stage that reads data out and runs the other, and
`pivot repro` and `pivot run` of that stage refuse it before any stage. Each prediction of each of
those runs, its `--dry-run` and its `--explain`, and the RPC's explain inside a one-shot engine
run, decides as that run does."""

from __future__ import annotations

import functools
import os
from typing import TYPE_CHECKING, Any, cast

import anyio
import pytest

from pivot.engine import agent_rpc, engine, sinks, sources
from pivot.types import OnError
from tests import helpers
from tests.cli import test_checkout_missing_predictions as checkout_missing
from tests.cli import test_skip_decision_agreement as agreement

if TYPE_CHECKING:
    import pathlib

    from pivot import api
    from pivot.engine.types import StageCompleted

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


_TREE = checkout_missing._Tree(
    'read(pipeline.input("data", t=str))',
    _slashed_link_to_a_missing_tracked_file,
    None,
    ("data/raw/raw",),
)

# Each prediction of `_surfaces`, and `pivot run --explain` of the stage that reads data
_SURFACES = {
    **checkout_missing._surfaces(_READER),
    "run_explain": checkout_missing._Surface(
        ("run", _READER, "--explain"), ("run", _READER, "--json"), text=True
    ),
}


@pytest.mark.parametrize("surface_name", sorted(_SURFACES))
def test_a_slashed_link_to_a_restored_file_breaks_its_reader_as_the_run_finds_it(
    tmp_path: pathlib.Path, initialized: pathlib.Path, surface_name: str
) -> None:
    """test/read reads data/raw/data, test/keep reads nothing. The run with `--checkout-missing`
    restores data/raw/raw as a file; in leave-out mode it leaves test/read out and runs
    test/keep, and `pivot repro` and `pivot run test/read` with it refuse test/read before any
    stage. The prediction ``surface_name`` of its run, on a copy of the project, leaves each
    entry of the workspace as it was and agrees with that run (``checkout_missing._assert_agree``):
    the same refusal, or none, with the same `Skipping:` lines and test/keep's outcome."""
    surface = _SURFACES[surface_name]
    (predicting, home), (root, run_home) = checkout_missing._projects(
        initialized, tmp_path, _TREE, 1
    )
    assert [os.readlink(made / "data/raw/data") for made in (predicting, root)] == ["raw/"] * 2
    before = checkout_missing._entries(predicting)

    predicted = helpers.run_pivot(predicting, home, *surface.prediction, "--checkout-missing")
    ran = helpers.run_pivot(root, run_home, *surface.run, "--checkout-missing")

    shown = f"{predicted.stdout}{predicted.stderr}\n--- the run\n{ran.stdout}{ran.stderr}"
    assert checkout_missing._entries(predicting) == before, shown
    checkout_missing._assert_agree(surface_name, predicted, surface, ran, (predicting, root))
    leave_out = surface_name.startswith("leave_out")
    completed = sorted(helpers.completed_stages(ran.stdout))
    assert (ran.returncode, completed) == ((0, [_KEEP]) if leave_out else (1, [])), shown
    assert (root / "data/raw/raw").is_file(), shown


async def _explain_inside_run(
    pipeline: api.PipelineLike, stage: str
) -> tuple[dict[str, Any], dict[str, StageCompleted]]:
    """In one engine: a one-shot run of every stage in leave-out mode with `--checkout-missing`,
    and, once the engine took that run and before its start writes (it waits for each reader of
    the registry), the RPC's explain of ``stage``, which predicts that run through a view of its
    start's restores."""
    async with engine.Engine(pipeline=pipeline, all_pipelines=True) as eng:
        collector = sinks.ResultCollectorSink()
        eng.add_sink(collector)
        eng.add_source(
            sources.OneShotSource(
                stages=None,
                force=False,
                reason="test",
                on_error=OnError.KEEP_GOING,
                checkout_missing=True,
            )
        )
        handler = agent_rpc.AgentRpcHandler(engine=eng)
        explained: object = None
        async with anyio.create_task_group() as group, eng.reading_registry():
            group.start_soon(functools.partial(eng.run, exit_on_completion=True))
            with anyio.fail_after(120):
                while not eng.run_prediction().request["checkout_missing"]:
                    await anyio.sleep(0.005)
            explained = await handler.handle_query("explain", {"stage": stage})
        return cast("dict[str, Any]", cast("object", explained)), await collector.get_results()


def test_a_slashed_link_to_a_restored_file_is_explained_inside_a_one_shot_run_as_it_finds_it(
    tmp_path: pathlib.Path, initialized: pathlib.Path
) -> None:
    """Inside a one-shot engine's leave-out run with `--checkout-missing`, the RPC's explain of
    test/read, which reads data/raw/data, decides `cannot_run` for data's unreadable dependency
    (not a missing one), as the run's start finds no file at data once it restored data/raw/raw,
    and the run then leaves test/read out and runs test/keep."""
    (root, _home), *_ = checkout_missing._projects(initialized, tmp_path, _TREE, 0)
    assert os.readlink(root / "data/raw/data") == "raw/"

    with agreement._loaded(root) as pipeline:
        explained, results = anyio.run(_explain_inside_run, pipeline, _READER)

    assert explained.get("outcome") == "cannot_run", explained
    assert str(explained.get("reason")).startswith("Unreadable deps: "), explained
    assert sorted(results) == [_KEEP], results
    assert (root / "data/raw/raw").is_file()
