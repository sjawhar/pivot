"""Process pools a stage starts inside a Pivot worker.

A Pivot worker is a loky process, and CPython's process bootstrap makes ``"loky"`` the default
start method of multiprocessing in it. The children of a ``spawn`` or ``forkserver`` pool a stage
starts never import loky, yet each child's preparation calls ``set_start_method("loky",
force=True)`` and raises ``ValueError: cannot find context for 'loky'``. With ``"spawn"`` as the
worker's default start method, a stage's pool with a ``spawn``, ``forkserver``, ``fork`` or
default context runs its tasks, and so do a ``multiprocessing.Pool``, a pool a pool child starts,
joblib (which Pivot runs on threads inside a stage) and loky's reusable executor; a task the pool
cannot pickle fails the stage with CPython's refusal.

Each row of ``_PIPELINE`` (numbered in its comments and in the test ids) is one stage of pipeline
``pools``. Each test case runs one row's stage alone with the installed ``pivot``
(``helpers.run_pivot``) in a fresh git project (``helpers.git_project``), once with ``pivot
repro`` and once with ``pivot run``. Every stage returns ``str``, which Pivot writes as text to
``data/pools/<stage>.txt``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from tests import helpers

if TYPE_CHECKING:
    import pathlib

# A text constant, not helpers.create_pipeline_py: the pool tasks are module-level functions of
# pipeline.py beside the stages, so a pool pickles them by reference into its children, and the
# stages belong to pipeline `pools`. Every wait in a stage is bounded, so a broken pool fails the
# stage rather than hanging the test.
_PIPELINE = """\
import concurrent.futures
import multiprocessing
import os

import joblib
import loky

from pivot import Pipeline, stage


def square_and_method(x: int) -> tuple[int, str]:
    return x * x, multiprocessing.get_start_method()


def square_and_pid(x: int) -> tuple[int, int]:
    return x * x, os.getpid()


def _summary(results: list[tuple[int, str]]) -> str:
    squares = sum(square for square, _ in results)
    methods = ",".join(sorted({method for _, method in results}))
    return f"{squares} {methods}"


def nested_pool(n: int) -> str:
    with concurrent.futures.ProcessPoolExecutor(
        2, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        return _summary(list(pool.map(square_and_method, range(n), timeout=60)))


# Row 1
@stage
def spawn_pool() -> str:
    with concurrent.futures.ProcessPoolExecutor(
        2, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        return _summary(list(pool.map(square_and_method, range(4), timeout=60)))


# Row 2
@stage
def spawn_mp_pool() -> str:
    with multiprocessing.get_context("spawn").Pool(2) as pool:
        return _summary(pool.map_async(square_and_method, range(4)).get(timeout=60))


# Row 3
@stage
def forkserver_pool() -> str:
    with concurrent.futures.ProcessPoolExecutor(
        2, mp_context=multiprocessing.get_context("forkserver")
    ) as pool:
        return _summary(list(pool.map(square_and_method, range(4), timeout=60)))


# Row 4
@stage
def fork_pool() -> str:
    with concurrent.futures.ProcessPoolExecutor(
        2, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        return _summary(list(pool.map(square_and_method, range(4), timeout=60)))


# Row 5: the pool takes the worker's default start method
@stage
def default_pool() -> str:
    with concurrent.futures.ProcessPoolExecutor(2) as pool:
        return _summary(list(pool.map(square_and_method, range(4), timeout=60)))


# Row 6: a lambda is local to the stage, so the pool cannot pickle it
@stage
def default_lambda() -> str:
    with concurrent.futures.ProcessPoolExecutor(2) as pool:
        return str(pool.submit(lambda x: x * x, 2).result(timeout=60))


# Row 7
@stage
def start_method() -> str:
    return multiprocessing.get_start_method()


# Row 8: a child of the stage's pool starts a pool of its own
@stage
def nested_spawn() -> str:
    with concurrent.futures.ProcessPoolExecutor(
        2, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        return pool.submit(nested_pool, 4).result(timeout=120)


# Row 9: Pivot runs a stage's joblib on threads, so every task runs in the stage's process
@stage
def joblib_parallel() -> str:
    results = joblib.Parallel(n_jobs=2)(joblib.delayed(square_and_pid)(x) for x in range(4))
    squares = sum(square for square, _ in results)
    stage_pid = os.getpid()
    where = "same-process" if all(pid == stage_pid for _, pid in results) else "other-process"
    return f"{squares} {where}"


# Row 10
@stage
def loky_executor() -> str:
    executor = loky.get_reusable_executor(max_workers=2)
    try:
        return _summary(list(executor.map(square_and_method, range(4), timeout=60)))
    finally:
        executor.shutdown(wait=True)


# Row 11: starts no pool
@stage
def plain() -> str:
    return "1"


with Pipeline("pools") as pipeline:
    spawn_pool()
    spawn_mp_pool()
    forkserver_pool()
    fork_pool()
    default_pool()
    default_lambda()
    start_method()
    nested_spawn()
    joblib_parallel()
    loky_executor()
    plain()
"""

_COMMANDS = ("repro", "run")

# CPython 3.13's refusal to pickle a function local to another (the lambda of row 6), raised
# before the pickler looks up the function's module. The Job run confirms the text as printed.
_LAMBDA_REFUSAL = "Can't get local object 'default_lambda.<locals>.<lambda>'"


@pytest.mark.parametrize("command", _COMMANDS)
@pytest.mark.parametrize(
    ("stage", "expected"),
    [
        pytest.param("spawn_pool", "14 spawn", id="row1-spawn_pool"),
        pytest.param("spawn_mp_pool", "14 spawn", id="row2-spawn_mp_pool"),
        pytest.param("forkserver_pool", "14 forkserver", id="row3-forkserver_pool"),
        pytest.param("fork_pool", "14 fork", id="row4-fork_pool"),
        pytest.param("default_pool", "14 spawn", id="row5-default_pool"),
        pytest.param("start_method", "spawn", id="row7-start_method"),
        pytest.param("nested_spawn", "14 spawn", id="row8-nested_spawn"),
        pytest.param("joblib_parallel", "14 same-process", id="row9-joblib_parallel"),
        pytest.param("loky_executor", "14 loky", id="row10-loky_executor"),
        pytest.param("plain", "1", id="row11-plain"),
    ],
)
def test_stage_that_starts_a_process_pool_writes_what_its_tasks_returned(
    tmp_path: pathlib.Path, command: str, stage: str, expected: str
) -> None:
    """A stage run by itself in a Pivot worker, by `pivot repro` or `pivot run`, starts its
    process pool and gets its tasks' results: the command exits 0 and the stage's output holds
    exactly the sum of the tasks' squares and the start method their processes report, `spawn`
    wherever the pool takes the worker's default, the method of its own context otherwise and
    `loky` under loky's executor. joblib's tasks run in the stage's own process; a stage that
    starts no pool runs as before."""
    root, home = helpers.git_project(tmp_path)
    (root / "pipeline.py").write_text(_PIPELINE)

    out = helpers.ok(helpers.run_pivot(root, home, command, f"pools/{stage}"))

    assert (root / "data" / "pools" / f"{stage}.txt").read_text() == expected, out


@pytest.mark.parametrize(
    "command",
    [pytest.param(command, id=f"row6-default_lambda-{command}") for command in _COMMANDS],
)
def test_stage_that_submits_a_lambda_to_a_default_pool_fails_with_the_pickle_refusal(
    tmp_path: pathlib.Path, command: str
) -> None:
    """A stage that submits a lambda to a pool with the worker's default context fails with
    CPython's refusal to pickle the lambda, not with a pool whose children cannot start: `pivot
    repro` or `pivot run` of it exits 1, prints the refusal and writes no output."""
    root, home = helpers.git_project(tmp_path)
    (root / "pipeline.py").write_text(_PIPELINE)

    proc = helpers.run_pivot(root, home, command, "pools/default_lambda")

    out = proc.stdout + proc.stderr
    assert proc.returncode == 1, out
    # Without whitespace, so a line wrapped by the console still matches
    assert "".join(_LAMBDA_REFUSAL.split()) in "".join(out.split()), out
    assert not (root / "data" / "pools" / "default_lambda.txt").exists(), out
