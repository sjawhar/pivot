from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from tests import helpers

if TYPE_CHECKING:
    import pathlib
    import subprocess

pytestmark = [
    pytest.mark.parametrize("command", ["repro", "run"]),
    pytest.mark.parametrize("setting", [None, "processes"], ids=["default", "processes"]),
]

# Project source, not imported test functions: the installed CLI discovers these modules and
# sends their code by value.
_PROJECT_TASK = """\
def square_and_pid(x: int) -> tuple[int, int, int, str, str]:
    parent = multiprocessing.parent_process()
    return (
        x * x,
        os.getpid(),
        None if parent is None else parent.pid,
        type(multiprocessing.current_process()).__module__,
        multiprocessing.get_start_method(),
    )
"""
_HELPERS = (
    """\
import multiprocessing
import os

import numpy


"""
    + _PROJECT_TASK
    + """\


def held_add(x: int) -> tuple[int, int]:
    return x + 10, os.getpid()


def array_report(array: numpy.ndarray) -> dict[str, object]:
    return {
        "sum": int(array.sum()),
        "memmap": type(array) is numpy.memmap,
        "ndarray": type(array) is numpy.ndarray,
        "pid": os.getpid(),
    }
"""
)
_PIPELINE = """\
import dataclasses
import json
import math
import multiprocessing
import os
import pathlib
import tempfile
from collections.abc import Callable

import joblib
import numpy

from pivot import Pipeline, stage

from helpers import array_report, held_add


PROJECT_TASK


def fail_task(x: int) -> int:
    raise ValueError("joblib-task-failed")


OFFSET = 10


@dataclasses.dataclass(frozen=True)
class Reading:
    x: int
    square: int

    def shifted(self) -> int:
        return self.x + self.square + OFFSET


def current_offset() -> int:
    return OFFSET


def make_reading(x: int) -> tuple[Reading, Callable[[], int], int]:
    return Reading(x, x * x), current_offset, os.getpid()


@stage
def project_functions() -> str:
    results = joblib.Parallel(n_jobs=2, backend="multiprocessing", timeout=60)(
        joblib.delayed(square_and_pid)(x) for x in range(4)
    )
    squares = sum(square for square, *_ in results)
    stage_pid = os.getpid()
    where = "other-process" if all(row[1] != stage_pid for row in results) else "same-process"
    return json.dumps({
        "results": results,
        "stage_pid": stage_pid,
        "summary": f"{squares} {where}",
    })


@stage
def standard_library_tasks() -> str:
    results = joblib.Parallel(n_jobs=2, backend="multiprocessing", timeout=60)(
        joblib.delayed(math.factorial)(x) for x in range(4)
    )
    return json.dumps({"results": results, "sum": sum(results)})


@stage
def empty_work() -> str:
    results = joblib.Parallel(n_jobs=2, backend="multiprocessing", timeout=60)(
        joblib.delayed(square_and_pid)(x) for x in range(0)
    )
    return json.dumps(results)


@stage
def task_failure() -> str:
    results = joblib.Parallel(n_jobs=2, backend="multiprocessing", timeout=60)(
        joblib.delayed(fail_task)(x) for x in range(4)
    )
    return json.dumps(results)


@stage
def held_code() -> str:
    path = pathlib.Path("helpers.py")
    path.write_text(path.read_text().replace("x + 10", "x + 20"))
    results = joblib.Parallel(n_jobs=2, backend="multiprocessing", timeout=60)(
        joblib.delayed(held_add)(x) for x in range(4)
    )
    return json.dumps({"results": results, "stage_pid": os.getpid()})


@stage
def returned_objects() -> str:
    global OFFSET
    built = Reading(-1, 1)
    before = current_offset()
    results = joblib.Parallel(n_jobs=2, backend="multiprocessing", timeout=60)(
        joblib.delayed(make_reading)(x) for x in range(4)
    )
    OFFSET = 20
    return json.dumps({
        "before": before,
        "built": built.shifted(),
        "results": [
            {
                "same_class": type(instance) is Reading,
                "fields": dataclasses.asdict(instance),
                "method": instance.shifted(),
                "function": function(),
                "pid": pid,
            }
            for instance, function, pid in results
        ],
        "stage_pid": os.getpid(),
    })


@stage
def array_storage_failure() -> str:
    with tempfile.TemporaryDirectory() as directory:
        blocked = pathlib.Path(directory) / "not-a-directory"
        blocked.write_text("a regular file, not a memmap directory")
        array = numpy.arange(1024, dtype=numpy.int64)
        results = joblib.Parallel(
            n_jobs=2, backend="multiprocessing", timeout=60,
            max_nbytes=1024, temp_folder=str(blocked),
        )(joblib.delayed(array_report)(array) for _ in range(2))
    return json.dumps(results)


with Pipeline("pools") as pipeline:
    project_functions()
    standard_library_tasks()
    empty_work()
    task_failure()
    held_code()
    returned_objects()
    array_storage_failure()
"""
_ARRAY_PIPELINE = """\
import json
import os
import tempfile

import joblib
import numpy

from pivot import Pipeline, stage


from helpers import array_report


@stage
def arrays() -> str:
    arms = []
    with tempfile.TemporaryDirectory() as directory:
        for max_nbytes in (1024, None):
            array = ARRAY_EXPRESSION
            assert type(array) is numpy.ndarray
            results = joblib.Parallel(
                n_jobs=2, backend="multiprocessing", timeout=60,
                max_nbytes=max_nbytes, temp_folder=directory,
            )(joblib.delayed(array_report)(array) for _ in range(2))
            arms.append({"parent_ndarray": type(array) is numpy.ndarray, "results": results})
    return json.dumps({"arms": arms, "stage_pid": os.getpid()})


with Pipeline("pools") as pipeline:
    arrays()
"""
_CONSECUTIVE_PIPELINE = """\
import json
import os
import pathlib
import time

from pivot import Pipeline, stage


def rendezvous(x: int, directory: str) -> tuple[int, int, int]:
    root = pathlib.Path(directory)
    pending = root / f"{x}.pending"
    pending.write_text(str(os.getpid()))
    pending.replace(root / f"{x}.ready")
    peer = root / f"{x ^ 1}.ready"
    deadline = time.monotonic() + 30
    while not peer.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError("joblib tasks did not run concurrently")
        time.sleep(0.01)
    return x * x, os.getpid(), int(peer.read_text())


@stage
def first() -> str:
    import joblib

    pathlib.Path("first-tasks").mkdir()
    results = joblib.Parallel(
        n_jobs=2, backend="multiprocessing", timeout=60, batch_size=1,
    )(joblib.delayed(rendezvous)(x, "first-tasks") for x in range(4))
    return json.dumps({"results": results, "stage_pid": os.getpid()})


@stage
def second(first: str) -> str:
    import joblib

    previous = json.loads(first)
    pathlib.Path("second-tasks").mkdir()
    results = joblib.Parallel(
        n_jobs=2, backend="multiprocessing", timeout=60, batch_size=1,
    )(joblib.delayed(rendezvous)(x, "second-tasks") for x in range(4))
    return json.dumps({
        "results": results,
        "stage_pid": os.getpid(),
        "previous_values": [row[0] for row in previous["results"]],
    })


with Pipeline("pools") as pipeline:
    second(first())
"""


_REGISTERED_PIPELINE = """\
import functools
import io
import json
import os
import pathlib
from collections.abc import Callable

import joblib

from pivot import Pipeline, stage


OFFSET = 10


def forward(value: object) -> tuple:
    return str, ("FORWARD_REDUCER",)


def backward(value: object) -> tuple:
    return str, ("BACKWARD_REDUCER",)


def fail_reducer(value: object) -> tuple:
    raise ValueError("registered-reducer-failed")


def payload(family: str, path: str) -> object:
    if family == "memoryview":
        return memoryview(b"original")
    if family == "partial":
        return functools.partial(str, "original")
    if family == "update-file":
        return open(path, "r+")
    raise ValueError(f"Unknown payload family: {family}")


def capture(value: object) -> Callable:
    def read() -> tuple:
        return value, OFFSET
    return read


def direct(value: object) -> tuple:
    return value, os.getpid()


def captured(read: Callable) -> tuple:
    return read(), os.getpid()


def return_direct(family: str, path: str) -> tuple:
    return payload(family, path), os.getpid()


def return_captured(family: str, path: str) -> tuple:
    return capture(payload(family, path)), os.getpid()


@stage
def registered_reducers() -> str:
    global OFFSET
    path = pathlib.Path("update.txt")
    path.write_text("original")
    reducers = {memoryview: forward, functools.partial: forward, io.TextIOWrapper: forward}
    backward_reducers = {
        memoryview: backward, functools.partial: backward, io.TextIOWrapper: backward,
    }
    arm = "__ARM__"
    family = "__FAMILY__"
    value = payload(family, str(path))
    try:
        if arm == "forward-direct":
            task = joblib.delayed(direct)(value)
        elif arm == "forward-captured":
            task = joblib.delayed(captured)(capture(value))
        elif arm == "backward-direct":
            task = joblib.delayed(return_direct)(family, str(path))
        else:
            task = joblib.delayed(return_captured)(family, str(path))
        [(received, pid)] = joblib.Parallel(
            n_jobs=2, backend="multiprocessing", timeout=60,
            forward_reducers=reducers, backward_reducers=backward_reducers,
        )([task])
        OFFSET = 20
        if arm == "backward-captured":
            received = received()
        return json.dumps(
            {"received": received, "pid": pid, "stage_pid": os.getpid()}, default=repr,
        )
    finally:
        if family == "update-file":
            value.close()


@stage
def reducer_failure() -> str:
    results = joblib.Parallel(
        n_jobs=2, backend="multiprocessing", timeout=60,
        forward_reducers={memoryview: fail_reducer},
    )([joblib.delayed(bytes)(memoryview(b"original"))])
    return repr(results)


with Pipeline("pools") as pipeline:
    registered_reducers()
    reducer_failure()
"""


@pytest.fixture
def joblib_environment(
    tmp_path_factory: pytest.TempPathFactory, setting: str | None
) -> dict[str, str | None]:
    # A function-named tmp_path leaves too little of AF_UNIX's path limit for manager sockets.
    temporary = tmp_path_factory.mktemp("jl")
    return {"PIVOT_NESTED_PARALLELISM": setting, "TMPDIR": str(temporary)}


def _helper_project(
    tmp_path: pathlib.Path, source: str = _PIPELINE
) -> tuple[pathlib.Path, pathlib.Path]:
    root, home = helpers.git_project(tmp_path)
    (root / "pipeline.py").write_text(source.replace("PROJECT_TASK", _PROJECT_TASK))
    (root / "helpers.py").write_text(_HELPERS)
    return root, home


def _helper_output(root: pathlib.Path, stage: str) -> Any:
    return json.loads((root / "data" / "pools" / f"{stage}.txt").read_text())


def _helper_assert_stage_failure(
    proc: subprocess.CompletedProcess[str], root: pathlib.Path, stage: str, *messages: str
) -> None:
    """Check a stage's nonzero exit, diagnostics and absent output/success lock."""
    out = proc.stdout + proc.stderr
    assert proc.returncode != 0, out
    for message in messages:
        assert message in out, out
    assert not (root / "data" / "pools" / f"{stage}.txt").exists(), out
    assert not (root / ".pivot" / "stages" / "pools" / f"{stage}.lock").exists(), out


@pytest.mark.parametrize(
    "task_source",
    [
        pytest.param(_PROJECT_TASK, id="pipeline"),
        pytest.param("from helpers import square_and_pid", id="helper"),
    ],
)
def test_explicit_multiprocessing_runs_project_functions(
    tmp_path: pathlib.Path,
    command: str,
    joblib_environment: dict[str, str | None],
    task_source: str,
) -> None:
    root, home = _helper_project(tmp_path, _PIPELINE.replace("PROJECT_TASK", task_source))

    out = helpers.ok(
        helpers.run_pivot(
            root, home, command, "pools/project_functions", extra_env=joblib_environment
        )
    )

    observed = _helper_output(root, "project_functions")
    results = observed["results"]
    assert [row[0] for row in results] == [0, 1, 4, 9], out
    assert observed["summary"] == "14 other-process", out
    assert all(row[1] != observed["stage_pid"] for row in results), observed
    assert [row[2] for row in results] == [observed["stage_pid"]] * 4, observed
    assert [row[3] for row in results] == ["multiprocessing.context"] * 4, observed
    assert [row[4] for row in results] == ["spawn"] * 4, observed


def test_explicit_multiprocessing_runs_standard_library_tasks(
    tmp_path: pathlib.Path, command: str, joblib_environment: dict[str, str | None]
) -> None:
    root, home = _helper_project(tmp_path)

    out = helpers.ok(
        helpers.run_pivot(
            root, home, command, "pools/standard_library_tasks", extra_env=joblib_environment
        )
    )

    assert _helper_output(root, "standard_library_tasks") == {
        "results": [1, 1, 2, 6],
        "sum": 10,
    }, out


def test_explicit_multiprocessing_accepts_empty_work(
    tmp_path: pathlib.Path, command: str, joblib_environment: dict[str, str | None]
) -> None:
    root, home = _helper_project(tmp_path)

    out = helpers.ok(
        helpers.run_pivot(root, home, command, "pools/empty_work", extra_env=joblib_environment)
    )

    assert _helper_output(root, "empty_work") == [], out


def test_explicit_multiprocessing_reports_task_failure(
    tmp_path: pathlib.Path, command: str, joblib_environment: dict[str, str | None]
) -> None:
    root, home = _helper_project(tmp_path)

    proc = helpers.run_pivot(
        root, home, command, "pools/task_failure", extra_env=joblib_environment
    )

    _helper_assert_stage_failure(proc, root, "task_failure", "ValueError", "joblib-task-failed")


def test_explicit_multiprocessing_keeps_held_code_until_a_fresh_run(
    tmp_path: pathlib.Path, command: str, joblib_environment: dict[str, str | None]
) -> None:
    root, home = _helper_project(tmp_path)

    first_out = helpers.ok(
        helpers.run_pivot(root, home, command, "pools/held_code", extra_env=joblib_environment)
    )
    first = _helper_output(root, "held_code")
    assert [row[0] for row in first["results"]] == [10, 11, 12, 13], first_out
    assert all(row[1] != first["stage_pid"] for row in first["results"]), first
    assert "return x + 20, os.getpid()" in (root / "helpers.py").read_text()

    second_out = helpers.ok(
        helpers.run_pivot(root, home, command, "pools/held_code", extra_env=joblib_environment)
    )
    second = _helper_output(root, "held_code")
    assert [row[0] for row in second["results"]] == [20, 21, 22, 23], second_out
    assert all(row[1] != second["stage_pid"] for row in second["results"]), second
    assert second["stage_pid"] != first["stage_pid"], (first, second)


@pytest.mark.parametrize(
    ("expression", "expected_sum", "enabled_memmap"),
    [
        pytest.param("numpy.arange(1024, dtype=numpy.int64)", 523776, True, id="int64"),
        pytest.param("numpy.ones(1023, dtype=numpy.uint8)", 1023, False, id="below-threshold"),
        pytest.param("numpy.ones(1024, dtype=numpy.uint8)", 1024, False, id="at-threshold"),
        pytest.param("numpy.ones(1025, dtype=numpy.uint8)", 1025, True, id="above-threshold"),
        pytest.param("numpy.ones(0, dtype=numpy.uint8)", 0, False, id="empty"),
    ],
)
def test_explicit_multiprocessing_preserves_array_reducers(
    tmp_path: pathlib.Path,
    command: str,
    joblib_environment: dict[str, str | None],
    expression: str,
    expected_sum: int,
    enabled_memmap: bool,
) -> None:
    root, home = _helper_project(tmp_path, _ARRAY_PIPELINE.replace("ARRAY_EXPRESSION", expression))

    out = helpers.ok(
        helpers.run_pivot(root, home, command, "pools/arrays", extra_env=joblib_environment)
    )

    observed = _helper_output(root, "arrays")
    assert [arm["parent_ndarray"] for arm in observed["arms"]] == [True, True], out
    for arm, memmapped in zip(observed["arms"], [enabled_memmap, False], strict=True):
        assert [row["sum"] for row in arm["results"]] == [expected_sum] * 2, arm
        assert [row["memmap"] for row in arm["results"]] == [memmapped] * 2, arm
        assert [row["ndarray"] for row in arm["results"]] == [not memmapped] * 2, arm
        assert all(row["pid"] != observed["stage_pid"] for row in arm["results"]), observed


def test_explicit_multiprocessing_returns_project_objects_to_the_current_stage(
    tmp_path: pathlib.Path, command: str, joblib_environment: dict[str, str | None]
) -> None:
    root, home = _helper_project(tmp_path)

    out = helpers.ok(
        helpers.run_pivot(
            root, home, command, "pools/returned_objects", extra_env=joblib_environment
        )
    )

    observed = _helper_output(root, "returned_objects")
    assert observed["before"] == 10, out
    assert observed["built"] == 20, out
    assert len(observed["results"]) == 4, observed
    for x, row in enumerate(observed["results"]):
        assert row["same_class"] is True, row
        assert row["fields"] == {"x": x, "square": x * x}, row
        assert row["method"] == x + x * x + 20, row
        assert row["function"] == 20, row
        assert row["pid"] != observed["stage_pid"], observed


def test_explicit_multiprocessing_works_in_consecutive_stages(
    tmp_path: pathlib.Path, command: str, joblib_environment: dict[str, str | None]
) -> None:
    root, home = _helper_project(tmp_path, _CONSECUTIVE_PIPELINE)
    (root / ".pivot" / "config.yaml").write_text("core:\n  max_workers: 1\n")

    out = helpers.ok(
        helpers.run_pivot(
            root, home, command, "pools/first", "pools/second", extra_env=joblib_environment
        )
    )

    first = _helper_output(root, "first")
    second = _helper_output(root, "second")
    assert first["stage_pid"] == second["stage_pid"], (first, second, out)
    assert second["previous_values"] == [0, 1, 4, 9], second
    for stage, observed in (("first", first), ("second", second)):
        assert [row[0] for row in observed["results"]] == [0, 1, 4, 9], observed
        pids = [row[1] for row in observed["results"]]
        peers = [row[2] for row in observed["results"]]
        assert len(set(pids)) == 2, observed
        assert all(pid != observed["stage_pid"] for pid in pids), observed
        assert peers == [pids[1], pids[0], pids[3], pids[2]], observed
        assert all(pid != peer for pid, peer in zip(pids, peers, strict=True)), observed
        assert [
            int((root / f"{stage}-tasks" / f"{x}.ready").read_text()) for x in range(4)
        ] == pids, observed


def test_explicit_multiprocessing_reports_array_storage_failure(
    tmp_path: pathlib.Path, command: str, joblib_environment: dict[str, str | None]
) -> None:
    root, home = _helper_project(tmp_path)

    proc = helpers.run_pivot(
        root, home, command, "pools/array_storage_failure", extra_env=joblib_environment
    )

    _helper_assert_stage_failure(proc, root, "array_storage_failure", "Not a directory")


@pytest.mark.parametrize(
    ("arm", "expected"),
    [
        pytest.param("forward-direct", "FORWARD_REDUCER", id="forward-direct"),
        pytest.param("forward-captured", ["FORWARD_REDUCER", 10], id="forward-captured"),
        pytest.param("backward-direct", "BACKWARD_REDUCER", id="backward-direct"),
        pytest.param("backward-captured", ["BACKWARD_REDUCER", 20], id="backward-captured"),
    ],
)
@pytest.mark.parametrize("family", ["memoryview", "partial", "update-file"])
def test_explicit_multiprocessing_preserves_registered_reducers(
    tmp_path: pathlib.Path,
    command: str,
    joblib_environment: dict[str, str | None],
    arm: str,
    expected: object,
    family: str,
) -> None:
    source = _REGISTERED_PIPELINE.replace("__ARM__", arm).replace("__FAMILY__", family)
    root, home = _helper_project(tmp_path, source)

    out = helpers.ok(
        helpers.run_pivot(
            root, home, command, "pools/registered_reducers", extra_env=joblib_environment
        )
    )

    observed = _helper_output(root, "registered_reducers")
    assert observed["received"] == expected, (arm, family, observed, out)
    assert observed["pid"] != observed["stage_pid"], observed


def test_explicit_multiprocessing_reports_registered_reducer_failure(
    tmp_path: pathlib.Path, command: str, joblib_environment: dict[str, str | None]
) -> None:
    root, home = _helper_project(tmp_path, _REGISTERED_PIPELINE)

    proc = helpers.run_pivot(
        root, home, command, "pools/reducer_failure", extra_env=joblib_environment
    )

    _helper_assert_stage_failure(
        proc, root, "reducer_failure", "ValueError", "registered-reducer-failed"
    )
