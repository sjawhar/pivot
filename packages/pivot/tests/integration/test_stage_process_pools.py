from __future__ import annotations

import shutil
import subprocess
from typing import TYPE_CHECKING

import pytest

from tests import helpers

if TYPE_CHECKING:
    import pathlib

# A text constant, not helpers.create_pipeline_py: the stages share module-level tasks and
# dataclasses of pipeline.py, read a function of the project's helpers.py, and belong to pipeline
# `pools`. Both modules sit at the project root, so the worker holds each function and class of
# theirs that a stage reaches as a copy cloudpickle sent by value, and a pool sends such a copy by
# value into its children. Each wait for a process pool's task, and each wait of rows 19, 21, 24
# and 27 for their processes, has a timeout. Leaving a pool's `with` block, and row 10's
# `executor.shutdown(wait=True)`, wait without one: `helpers.run_cli` stops `pivot` after 300 s,
# so a hung pool fails the test rather than hanging it.
_PIPELINE = """\
import concurrent.futures
import dataclasses
import math
import multiprocessing
import multiprocessing.queues
import os
import pathlib
import sys
import tempfile
import types
import typing

import joblib
import loky

from pivot import Pipeline, stage

import helpers
from helpers import predict


def square_and_method(x: int) -> tuple[int, str]:
    return x * x, multiprocessing.get_start_method()


def square_and_pid(x: int) -> tuple[int, int]:
    return x * x, os.getpid()


def pipeline_imported(_: int) -> bool:
    return "pipeline" in sys.modules


@dataclasses.dataclass(frozen=True)
class Point:
    x: int
    y: int


def make_point(x: int) -> Point:
    return Point(x, x * x)


def _summary(results: list[tuple[int, str]]) -> str:
    squares = sum(square for square, _ in results)
    methods = ",".join(sorted({method for _, method in results}))
    return f"{squares} {methods}"


def nested_pool(n: int) -> str:
    with concurrent.futures.ProcessPoolExecutor(
        2, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        return _summary(list(pool.map(square_and_method, range(n), timeout=60)))


_SCALE = 0


def set_scale(value: int) -> None:
    global _SCALE
    _SCALE = value


def scaled(x: int) -> int:
    return _SCALE * x


_CALLS = 0


def count_call(_: int) -> int:
    global _CALLS
    _CALLS += 1
    return _CALLS


def put_module_name(queue: multiprocessing.queues.Queue[str], module: types.ModuleType) -> None:
    queue.put(module.__name__)


def append_line(handle: typing.TextIO) -> None:
    handle.write("child\\n")


def set_model(value: int) -> None:
    helpers.MODEL = value


def model_through_module(_: int) -> int:
    return helpers.MODEL


def type_name(variable: typing.TypeVar) -> str:
    return variable.__name__


def put_line(handle: typing.TextIO, queue: multiprocessing.queues.Queue[str]) -> None:
    queue.put(handle.readline())


def above_predict_first(x: int) -> bool:
    return predict(x) > helpers.THRESHOLD


def above_helpers_first(x: int) -> bool:
    return helpers.THRESHOLD < predict(x)


LIMIT = 10


@dataclasses.dataclass(frozen=True)
class Gauge:
    v: int

    def below(self) -> bool:
        return self.v < LIMIT


def make_gauge(x: int) -> Gauge:
    return Gauge(x)


def _readings(gauges: list[Gauge], built: Gauge) -> str:
    flags = ",".join("T" if gauge.below() else "F" for gauge in gauges)
    return f"{flags} {built.below()}"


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


# Row 6: the task is a lambda written in the stage, on a pool with the worker's default method
@stage
def default_lambda() -> str:
    with concurrent.futures.ProcessPoolExecutor(2) as pool:
        results = pool.map(
            lambda x: (x * x, multiprocessing.get_start_method()), range(4), timeout=60
        )
        return _summary(list(results))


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


# Row 12: a standard-library task goes by reference
@stage
def spawn_factorial() -> str:
    with concurrent.futures.ProcessPoolExecutor(
        2, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        return str(sum(pool.map(math.factorial, range(4), timeout=60)))


# Row 13: the pool's child runs the worker's copy of its task and never imports pipeline.py
@stage
def spawn_no_import() -> str:
    with concurrent.futures.ProcessPoolExecutor(
        2, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        results = list(pool.map(pipeline_imported, range(4), timeout=60))
    return ",".join(sorted({str(v) for v in results}))


# Row 14: a dataclass instance equals only an instance of the very same class, so each result
# equals the stage's Point only when the worker gets back the class it holds
@stage
def spawn_dataclass() -> str:
    with concurrent.futures.ProcessPoolExecutor(
        2, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        results = list(pool.map(make_point, range(4), timeout=60))
    equal = sum(result == Point(x, x * x) for x, result in zip(range(4), results, strict=True))
    return f"{equal} equal"


# Row 15: the task is a function of helpers.py, another module of the project
@stage
def spawn_helpers() -> str:
    with concurrent.futures.ProcessPoolExecutor(
        2, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        return _summary(list(pool.map(helpers.helper_square, range(4), timeout=60)))


# Row 16: the pool's initializer sets a module global that the tasks in its child read
@stage
def spawn_initializer() -> str:
    with concurrent.futures.ProcessPoolExecutor(
        2, mp_context=multiprocessing.get_context("spawn"), initializer=set_scale, initargs=(5,)
    ) as pool:
        results = list(pool.map(scaled, range(4), timeout=60))
    return ",".join(str(v) for v in results)


# Row 17: each task counts its call in a module global, which the pool's one child keeps
@stage
def spawn_counter() -> str:
    with concurrent.futures.ProcessPoolExecutor(
        1, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        results = list(pool.map(count_call, range(4), timeout=60))
    return ",".join(str(v) for v in results)


# Row 19: a process with the worker's default start method gets a module as an argument
@stage
def default_process() -> str:
    queue = multiprocessing.Queue()
    process = multiprocessing.Process(target=put_module_name, args=(queue, math))
    process.start()
    try:
        return queue.get(timeout=60)
    finally:
        process.join(timeout=60)


# Row 21: a process with the worker's default start method is refused an open text file whose mode
# holds `+`, with an error that names the file and says to pass its path, and the file is unchanged
@stage
def default_process_file() -> str:
    with tempfile.TemporaryDirectory() as directory:
        path = pathlib.Path(directory) / "f.txt"
        with open(path, "a+") as handle:
            handle.write("parent\\n")
            handle.flush()
            process = multiprocessing.Process(target=append_line, args=(handle,))
            try:
                process.start()
            except TypeError as error:
                message = str(error)
                names_file = str(path) in message
                says_pass_path = "Pass its path instead" in message
                outcome = f"refused names-file={names_file} says-pass-path={says_pass_path}"
            else:
                process.join(timeout=60)
                outcome = "started"
        content = path.read_text()
    return f"{outcome} | {content!r}"


# Row 22: the pool's initializer, a function of pipeline.py, sets an attribute of helpers.py
# through the module object, and the tasks in its child, a function of helpers.py, return it as
# their own module global: the same value only where the child loads that module object as the
# module whose dictionary the functions of helpers.py load into
@stage
def spawn_module_attribute() -> str:
    with concurrent.futures.ProcessPoolExecutor(
        2, mp_context=multiprocessing.get_context("spawn"), initializer=set_model, initargs=(5,)
    ) as pool:
        results = list(pool.map(helpers.read_model, range(4), timeout=60))
    return ",".join(str(v) for v in results)


# Row 23: a type variable the stage makes, which no module holds by its name, goes by value
@stage
def spawn_type_variable() -> str:
    variable = typing.TypeVar("Item")
    with concurrent.futures.ProcessPoolExecutor(
        2, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        return pool.submit(type_name, variable).result(timeout=60)


# Row 24: a process with the worker's default start method gets a text file open for reading as a
# copy of its text at the line the stage had read to
@stage
def default_process_read_file() -> str:
    with tempfile.TemporaryDirectory() as directory:
        path = pathlib.Path(directory) / "r.txt"
        path.write_text("first\\nsecond\\nthird\\n")
        with open(path, "r") as handle:
            handle.readline()
            queue = multiprocessing.Queue()
            process = multiprocessing.Process(target=put_line, args=(handle, queue))
            process.start()
            try:
                return queue.get(timeout=60)
            finally:
                process.join(timeout=60)


# Row 26: the stage sets an attribute of helpers.py through the module object, and each task
# compares what predict, a function of helpers.py, returns with it. cloudpickle sends a task's
# globals in the order its code names them, here predict before helpers.py's module, and in the
# child the first of them to load sets the value the other keeps: each result compares with the
# stage's value only where predict's globals in the worker are the dictionary of the job's copy
# of helpers.py, so predict carries the stage's value as the module does
@stage
def spawn_threshold_predict_first() -> str:
    helpers.THRESHOLD = 2
    with concurrent.futures.ProcessPoolExecutor(
        2, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        results = list(pool.map(above_predict_first, range(5), timeout=60))
    return ",".join(str(v) for v in results)


# Row 26 again, with a task whose code names helpers.py's module before predict
@stage
def spawn_threshold_helpers_first() -> str:
    helpers.THRESHOLD = 2
    with concurrent.futures.ProcessPoolExecutor(
        2, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        results = list(pool.map(above_helpers_first, range(5), timeout=60))
    return ",".join(str(v) for v in results)


# Row 27: a process with the worker's default start method runs a function nested in the stage,
# which goes by value, and that function puts a value on a default-context queue it captures: the
# queue's connections reach the process inside the function only where they go as the standard
# library sends a connection to a process it starts
@stage
def default_nested_target_queue() -> str:
    queue = multiprocessing.Queue()

    def put_value() -> None:
        queue.put("from-child")

    process = multiprocessing.Process(target=put_value)
    process.start()
    try:
        return queue.get(timeout=60)
    finally:
        process.join(timeout=60)


# Row 30: the stage sets a module global of pipeline.py, builds an instance of a pipeline.py
# dataclass whose method reads it, and runs a pool whose tasks return instances of that dataclass,
# whose methods come back from the child with each; then it sets the global again and runs a
# second pool. After each pool, the instances the pool returned and the one the stage built read
# the value the stage set last only where those methods load into the globals of the stage's own
# code of pipeline.py
@stage
def spawn_limit() -> str:
    global LIMIT
    LIMIT = 1
    built = Gauge(1)
    with concurrent.futures.ProcessPoolExecutor(
        2, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        first = _readings(list(pool.map(make_gauge, range(3), timeout=60)), built)
    LIMIT = 2
    with concurrent.futures.ProcessPoolExecutor(
        2, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        second = _readings(list(pool.map(make_gauge, range(3), timeout=60)), built)
    return f"{first} | {second}"


# Row 39: row 16 on a `fork` pool. Its child copies the initializer from the worker rather than
# loading it, so the global the initializer sets is the one the tasks in its child read only where
# they load into the job's namespace the child inherited
@stage
def fork_initializer() -> str:
    with concurrent.futures.ProcessPoolExecutor(
        2, mp_context=multiprocessing.get_context("fork"), initializer=set_scale, initargs=(5,)
    ) as pool:
        results = list(pool.map(scaled, range(4), timeout=60))
    return ",".join(str(v) for v in results)


# Row 39 again: the initializer sets an attribute of helpers.py through the module object, and
# each task, a function of pipeline.py, reads it through that same module object, the job's copy
# of helpers.py, which the child copied from the worker (`fork_module_write_function_read` below
# reads it through a function of helpers.py)
@stage
def fork_module_attribute() -> str:
    with concurrent.futures.ProcessPoolExecutor(
        2, mp_context=multiprocessing.get_context("fork"), initializer=set_model, initargs=(5,)
    ) as pool:
        results = list(pool.map(model_through_module, range(4), timeout=60))
    return ",".join(str(v) for v in results)


# Row 11 of the module-value rows (`test_stage_module_values.py`), which start a pool, so they run
# here: the initializer, a function of pipeline.py, sets an attribute of helpers.py through the
# module object, and each task is helpers.py's own function, sent itself, which reads it as its
# module global. A `fork` child copies the job's copy of helpers.py and its functions from the
# worker, so the tasks read the initializer's value only where those share one dictionary
@stage
def fork_module_write_function_read() -> str:
    with concurrent.futures.ProcessPoolExecutor(
        2, mp_context=multiprocessing.get_context("fork"), initializer=set_model, initargs=(5,)
    ) as pool:
        futures = [pool.submit(helpers.model) for _ in range(4)]
        return ",".join(str(future.result(timeout=60)) for future in futures)


# Row 11 again: the initializer is helpers.py's own function, which sets its module global, and
# each task, a function of pipeline.py, reads it through the module object
@stage
def fork_global_write_module_read() -> str:
    with concurrent.futures.ProcessPoolExecutor(
        2,
        mp_context=multiprocessing.get_context("fork"),
        initializer=helpers.set_model,
        initargs=(5,),
    ) as pool:
        futures = [pool.submit(model_through_module, x) for x in range(4)]
        return ",".join(str(future.result(timeout=60)) for future in futures)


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
    spawn_factorial()
    spawn_no_import()
    spawn_dataclass()
    spawn_helpers()
    spawn_initializer()
    spawn_counter()
    default_process()
    default_process_file()
    spawn_module_attribute()
    spawn_type_variable()
    default_process_read_file()
    spawn_threshold_predict_first()
    spawn_threshold_helpers_first()
    default_nested_target_queue()
    spawn_limit()
    fork_initializer()
    fork_module_attribute()
    fork_module_write_function_read()
    fork_global_write_module_read()
"""

# The project's own module helpers.py beside pipeline.py (rows 15, 22, 26 and 39, and the two
# `fork` rows of row 11), not this test package's `helpers`. Each row's cases write it, so every
# row loads the same project.
# predict names THRESHOLD, so cloudpickle sends THRESHOLD among predict's globals, but it returns
# x for every non-None THRESHOLD, so row 26's tasks compare x with the THRESHOLD helpers.py's
# module holds.
_HELPERS = """\
import multiprocessing

MODEL = 0
THRESHOLD = 10


def helper_square(x: int) -> tuple[int, str]:
    return x * x, multiprocessing.get_start_method()


def read_model(_: int) -> int:
    return MODEL


def model() -> int:
    return MODEL


def set_model(value: int) -> None:
    global MODEL
    MODEL = value


def predict(x: int) -> int:
    return x if THRESHOLD is not None else 0
"""


@pytest.mark.parametrize("command", ["repro", "run"])
@pytest.mark.parametrize(
    ("stage", "expected"),
    [
        pytest.param("spawn_pool", "14 spawn", id="row1-spawn_pool"),
        pytest.param("spawn_mp_pool", "14 spawn", id="row2-spawn_mp_pool"),
        pytest.param("forkserver_pool", "14 forkserver", id="row3-forkserver_pool"),
        pytest.param("fork_pool", "14 fork", id="row4-fork_pool"),
        pytest.param("default_pool", "14 spawn", id="row5-default_pool"),
        pytest.param("default_lambda", "14 spawn", id="row6-default_lambda"),
        pytest.param("start_method", "spawn", id="row7-start_method"),
        pytest.param("nested_spawn", "14 spawn", id="row8-nested_spawn"),
        pytest.param("joblib_parallel", "14 same-process", id="row9-joblib_parallel"),
        pytest.param("loky_executor", "14 loky", id="row10-loky_executor"),
        pytest.param("plain", "1", id="row11-plain"),
        pytest.param("spawn_factorial", "10", id="row12-spawn_factorial"),
        pytest.param("spawn_no_import", "False", id="row13-spawn_no_import"),
        pytest.param("spawn_dataclass", "4 equal", id="row14-spawn_dataclass"),
        pytest.param("spawn_helpers", "14 spawn", id="row15-spawn_helpers"),
        pytest.param("spawn_initializer", "0,5,10,15", id="row16-spawn_initializer"),
        pytest.param("spawn_counter", "1,2,3,4", id="row17-spawn_counter"),
        pytest.param("default_process", "math", id="row19-default_process"),
        pytest.param(
            "default_process_file",
            "refused names-file=True says-pass-path=True | 'parent\\n'",
            id="row21-default_process_file",
        ),
        pytest.param("spawn_module_attribute", "5,5,5,5", id="row22-spawn_module_attribute"),
        pytest.param("spawn_type_variable", "Item", id="row23-spawn_type_variable"),
        pytest.param("default_process_read_file", "second\n", id="row24-default_process_read_file"),
        pytest.param(
            "spawn_threshold_predict_first",
            "False,False,False,True,True",
            id="row26-spawn_threshold_predict_first",
        ),
        pytest.param(
            "spawn_threshold_helpers_first",
            "False,False,False,True,True",
            id="row26-spawn_threshold_helpers_first",
        ),
        pytest.param(
            "default_nested_target_queue",
            "from-child",
            id="row27-default_nested_target_queue",
        ),
        pytest.param("spawn_limit", "T,F,F False | T,T,F True", id="row30-spawn_limit"),
        pytest.param("fork_initializer", "0,5,10,15", id="row39-fork_initializer"),
        pytest.param("fork_module_attribute", "5,5,5,5", id="row39-fork_module_attribute"),
        pytest.param(
            "fork_module_write_function_read",
            "5,5,5,5",
            id="row11-fork_module_write_function_read",
        ),
        pytest.param(
            "fork_global_write_module_read",
            "5,5,5,5",
            id="row11-fork_global_write_module_read",
        ),
    ],
)
def test_stage_that_starts_a_process_pool_writes_what_its_tasks_returned(
    tmp_path: pathlib.Path, command: str, stage: str, expected: str
) -> None:
    """Each installed-CLI invocation writes the exact result of the selected pool scenario."""
    root, home = helpers.git_project(tmp_path)
    (root / "pipeline.py").write_text(_PIPELINE)
    (root / "helpers.py").write_text(_HELPERS)

    out = helpers.ok(helpers.run_pivot(root, home, command, f"pools/{stage}"))

    assert (root / "data" / "pools" / f"{stage}.txt").read_text() == expected, out


# Two runs of one stage, its variants, on one warm worker (`core.max_workers` 1). Each run sets a
# module global of pipeline.py from its params, then its pool returns instances of a pipeline.py
# dataclass whose method reads that global, and the stage reads the method on each instance and on
# one it builds itself after the pool. Each run's output holds what it holds when the run is the
# worker's first.
_WARM_PIPELINE = """\
import concurrent.futures
import dataclasses
import multiprocessing

from pivot import Pipeline, StageParams, stage

LIMIT = 10


@dataclasses.dataclass(frozen=True)
class Box:
    v: int

    def ok(self) -> bool:
        return self.v < LIMIT


def make_box(x: int) -> Box:
    return Box(x)


class LimitParams(StageParams):
    limit: int = 10


@stage
def warm(params: LimitParams) -> str:
    global LIMIT
    LIMIT = params.limit
    with concurrent.futures.ProcessPoolExecutor(
        2, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        boxes = list(pool.map(make_box, range(4), timeout=60))
    flags = ",".join("T" if box.ok() else "F" for box in boxes)
    return f"{flags} {Box(2).ok()}"


with Pipeline("warm") as pipeline:
    with pipeline.variant("two"):
        warm(params=LimitParams(limit=2))
    with pipeline.variant("three"):
        warm(params=LimitParams(limit=3))
"""


def test_a_stage_run_again_on_a_warm_worker_reads_the_module_values_it_set(
    tmp_path: pathlib.Path,
) -> None:
    """What one run of a stage sets in a module of pipeline.py never reaches the next run on the
    same warm worker. Two runs of one stage on one worker each set a module global of pipeline.py,
    `LIMIT`, before their pools return instances of a pipeline.py dataclass whose method reads it:
    each run's instances, and an instance it builds after the pool, read the value that run set, 2
    for variant `two` and 3 for variant `three`, as each does when it runs alone."""
    root, home = helpers.git_project(tmp_path)
    (root / ".pivot" / "config.yaml").write_text("core:\n  max_workers: 1\n")
    (root / "pipeline.py").write_text(_WARM_PIPELINE)

    out = helpers.ok(helpers.run_pivot(root, home, "repro"))

    outputs = {
        variant: (root / "data" / "warm" / f"warm@{variant}.txt").read_text()
        for variant in ("two", "three")
    }
    assert outputs == {"two": "T,T,F,F False", "three": "T,T,T,F True"}, out


# Two stages on one warm worker (`core.max_workers` 1). The first sets `EXTRA` and `Box.scale`
# in pipeline.py, submits a slow task, then calls shutdown(wait=False) and returns. The task
# waits for no other stage: it writes `@DONE@` before returning a function and a Box instance.
# Pivot must wait for that work before starting the next stage. At entry, the next stage checks
# the marker, its own namespace and Box.scale; its code names no EXTRA global.
_LATE_RESULT_PIPELINE = """\
import concurrent.futures
import dataclasses
import multiprocessing
import os
import pathlib
import time
import typing

from pivot import Pipeline, stage

EXTRA = "module"
DONE = "@DONE@"


@dataclasses.dataclass(frozen=True)
class Box:
    v: int
    scale: typing.ClassVar[int] = 1


def read_extra() -> str:
    return EXTRA


def late_result(x: int) -> tuple[typing.Callable[[], str], Box]:
    time.sleep(1.5)
    result = (read_extra, Box(x))
    pathlib.Path(DONE).write_text("done")
    return result


def _namespace() -> dict[str, object]:
    return _namespace.__globals__


@stage
def leaves_pool() -> str:
    global EXTRA
    EXTRA = "first stage"
    Box.scale = 5
    pool = concurrent.futures.ProcessPoolExecutor(
        1, mp_context=multiprocessing.get_context("spawn")
    )
    pool.submit(late_result, 50)
    pool.shutdown(wait=False)
    return "left"


@stage
def runs_next(previous: str) -> str:
    saw_done = os.path.exists(DONE)
    before = ("EXTRA" in _namespace(), Box.scale)
    return f"{saw_done} {before}"


with Pipeline("late") as pipeline:
    runs_next(leaves_pool())
"""


def test_a_result_of_a_pool_an_ended_stage_left_running_reaches_nothing_of_the_next_stage(
    tmp_path: pathlib.Path,
) -> None:
    """Row 35: Pivot waits for the pool's pending task before starting the next stage, even after
    shutdown(wait=False). Its result loads before that stage, whose namespace gains no EXTRA
    global and whose Box.scale keeps its own value."""
    root, home = helpers.git_project(tmp_path)
    (root / ".pivot" / "config.yaml").write_text("core:\n  max_workers: 1\n")
    pipeline = _LATE_RESULT_PIPELINE.replace("@DONE@", str(tmp_path / "done"))
    (root / "pipeline.py").write_text(pipeline)

    out = helpers.ok(helpers.run_pivot(root, home, "repro"))

    assert (tmp_path / "done").exists(), out
    output = (root / "data" / "late" / "runs_next.txt").read_text()
    assert output == "True (False, 1)", out


# A stage that reaches the functions and the class of the project's tools.py only through a
# module-level OrderedDict of pipeline.py, which Pivot fingerprints only with unsafe fingerprinting
# on. It sets tools.py's `LIMIT` through a function of tools.py, builds an instance of its class,
# runs a pool that returns instances of the class, sets `LIMIT` again, and reads the method of
# each instance, which reads `LIMIT`.
_REACHED_THROUGH_A_CONTAINER_PIPELINE = """\
import collections
import concurrent.futures
import multiprocessing

import tools
from pivot import Pipeline, stage

TOOLS = collections.OrderedDict(set_limit=tools.set_limit, make_box=tools.make_box, Box=tools.Box)


@stage
def through_container() -> str:
    TOOLS["set_limit"](1)
    built = TOOLS["Box"](2)
    with concurrent.futures.ProcessPoolExecutor(
        2, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        boxes = list(pool.map(TOOLS["make_box"], range(4), timeout=60))
    TOOLS["set_limit"](3)
    flags = ",".join("T" if box.ok() else "F" for box in boxes)
    return f"{flags} {built.ok()}"


with Pipeline("container") as pipeline:
    through_container()
"""

_TOOLS = """\
import dataclasses

LIMIT = 10


def set_limit(value: int) -> None:
    global LIMIT
    LIMIT = value


@dataclasses.dataclass(frozen=True)
class Box:
    v: int

    def ok(self) -> bool:
        return self.v < LIMIT


def make_box(x: int) -> Box:
    return Box(x)
"""


def test_a_stage_that_reaches_a_module_only_through_a_container_reads_its_own_module_values(
    tmp_path: pathlib.Path,
) -> None:
    """The job's own code of a module version is the namespace what a pool returns loads into,
    however the job's code holds that module's functions: here only through an OrderedDict. After
    the pool returns, the instances it returned and an instance the stage built read the `LIMIT`
    the stage set last, 3, as in a plain program."""
    root, home = helpers.git_project(tmp_path)
    (root / "pipeline.py").write_text(_REACHED_THROUGH_A_CONTAINER_PIPELINE)
    (root / "tools.py").write_text(_TOOLS)

    out = helpers.ok(
        helpers.run_pivot(root, home, "repro", extra_env={"PIVOT_UNSAFE_FINGERPRINTING": "1"})
    )

    output = (root / "data" / "container" / "through_container.txt").read_text()
    assert output == "T,T,T,F True", out


# Two stages on one warm worker (`core.max_workers` 1), each running joblib's `loky` backend, as
# `PIVOT_NESTED_PARALLELISM=processes` makes joblib inside a stage run. The first reports the
# processes of joblib's executor that the worker holds once its `Parallel` call is done; the
# second reports whether its tasks ran on them.
_JOBLIB_LOKY_PIPELINE = """\
import multiprocessing
import os

import joblib

from pivot import Pipeline, stage


def pid(_: int) -> int:
    return os.getpid()


@stage
def first() -> str:
    joblib.Parallel(n_jobs=2)(joblib.delayed(pid)(x) for x in range(8))
    return ",".join(str(child.pid) for child in multiprocessing.active_children())


@stage
def second(previous: str) -> str:
    pids = set(joblib.Parallel(n_jobs=2)(joblib.delayed(pid)(x) for x in range(8)))
    return str(bool(pids) and pids <= {int(p) for p in previous.split(",") if p})


with Pipeline("nested") as pipeline:
    second(first())
"""


def test_joblib_on_loky_inside_a_stage_keeps_its_workers_and_ends_with_its_stage(
    tmp_path: pathlib.Path,
) -> None:
    """Row 33's joblib preservation on the real surface: a stage that runs joblib's `loky`
    backend ends when its work is done, not when joblib's idle workers time out 300 s later, and
    the next stage on the same worker runs on the same joblib workers."""
    root, home = helpers.git_project(tmp_path)
    (root / ".pivot" / "config.yaml").write_text("core:\n  max_workers: 1\n")
    (root / "pipeline.py").write_text(_JOBLIB_LOKY_PIPELINE)

    out = helpers.ok(
        helpers.run_pivot(
            root, home, "repro", extra_env={"PIVOT_NESTED_PARALLELISM": "processes"}, timeout=150
        )
    )

    assert (root / "data" / "nested" / "second.txt").read_text() == "True", out


# A forked process first waits 300 ms here, before Python does anything in it, as on a loaded
# machine. The pool of the stage tells its workers to end within that wait.
_FORK_SLOWLY = r"""
#include <errno.h>
#include <pthread.h>
#include <stddef.h>
#include <time.h>

static void wait_300_ms(void) {
    struct timespec rest = {0, 300000000};
    while (nanosleep(&rest, &rest) == -1 && errno == EINTR) {
    }
}

int fork_slowly(void) { return pthread_atfork(NULL, NULL, wait_300_ms); }
"""

_POOL_ENDED_AT_ONCE_PIPELINE = """\
import ctypes
import multiprocessing
import signal

from pivot import Pipeline, stage


def blocked() -> list[int]:
    return sorted(signal.pthread_sigmask(signal.SIG_BLOCK, []))


@stage
def ends_pool_at_once() -> str:
    fork = multiprocessing.get_context("fork")
    assert ctypes.CDLL("./fork_slowly.so").fork_slowly() == 0
    with fork.Pool(2):
        pass
    with fork.Pool(1) as pool:
        in_child = pool.apply_async(blocked).get(timeout=60)
    return f"ended; blocked: {blocked()} in the stage, {in_child} in a forked process"


with Pipeline("told") as pipeline:
    ends_pool_at_once()
"""


def test_a_fork_pool_told_to_end_before_python_runs_in_its_processes_ends(
    tmp_path: pathlib.Path,
) -> None:
    """`Pool.terminate` sends each worker SIGTERM and waits for it without a timeout. A worker that
    gets the signal before Python has set itself up in the fork ends too, and no signal stays
    blocked in the stage or in what it forks."""
    compiler = shutil.which("cc")
    if compiler is None:
        pytest.skip("needs a C compiler")
    root, home = helpers.git_project(tmp_path)
    source = tmp_path / "fork_slowly.c"
    source.write_text(_FORK_SLOWLY)
    subprocess.run(
        [compiler, "-shared", "-fPIC", "-o", str(root / "fork_slowly.so"), str(source)], check=True
    )
    (root / "pipeline.py").write_text(_POOL_ENDED_AT_ONCE_PIPELINE)

    out = helpers.ok(
        helpers.run_pivot(
            root, home, "repro", extra_env={"PIVOT_UNSAFE_FINGERPRINTING": "1"}, timeout=60
        )
    )

    output = (root / "data" / "told" / "ends_pool_at_once.txt").read_text()
    assert output == "ended; blocked: [] in the stage, [] in a forked process", out
