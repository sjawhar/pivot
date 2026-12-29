"""The parts of a split run of this suite must all have collected the same tests.

Each ``pivot tests (n/N)`` job of ``.github/workflows/pr-and-main.yaml`` collects the whole suite and
runs the part of it pytest-split gives it. A list with one test more or less in one job moves the
tests after it, which then run in no part, or in two, with every job green. So each part records
the list it split (``--split-record``, in this suite's conftest), and ``scripts/check_split.py``
fails ``test (pivot)`` unless the records of all parts agree.
"""

from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Sequence

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
_CHECK = _REPO_ROOT / "scripts" / "check_split.py"
# A few quick tests of this suite, for the runs that write a record
_SPLIT = "packages/pivot/tests/test_names.py"
_ALSO = "packages/pivot/tests/test_types.py"

_XDIST = pytest.mark.parametrize(
    "processes", [["-p", "no:xdist"], ["-n", "2"]], ids=["one-process", "xdist"]
)


def _helper_run_part(
    parts: pathlib.Path, part: int, *arguments: str, files: Sequence[str] = (_SPLIT,)
) -> subprocess.CompletedProcess[str]:
    """Run part `part` of 2 of the tests of `files`, which records the list it split under
    `parts`, where the workflow downloads the record."""
    record = parts / f"split-pivot-{part}" / "split.json"
    record.parent.mkdir(parents=True)
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", *files, "--splits", "2"]
        + ["--group", str(part), "--splitting-algorithm", "least_duration"]
        + ["--basetemp", str(parts.parent / f"basetemp-{part}")]
        + ["--split-record", str(record), *arguments],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )


def _helper_write(parts: pathlib.Path, artifact: str, record: object) -> None:
    (parts / artifact).mkdir(parents=True)
    (parts / artifact / "split.json").write_text(json.dumps(record))


def _helper_records() -> dict[str, dict[str, object]]:
    """The record of each of ten parts that collected the same 27 tests, by its artifact."""
    return {
        f"split-pivot-{part}": {"part": part, "parts": 10, "tests": 27, "digest": "same"}
        for part in range(1, 11)
    }


def _helper_check(parts: pathlib.Path) -> tuple[int, str]:
    """The exit code of the check on the records under `parts`, and what it printed."""
    done = subprocess.run(
        [sys.executable, str(_CHECK), str(parts)], capture_output=True, text=True, check=False
    )
    assert done.stderr == "", done.stderr
    return done.returncode, done.stdout


@_XDIST
def test_each_part_records_the_whole_list_it_split(
    tmp_path: pathlib.Path, processes: list[str]
) -> None:
    """Both parts record one list, the whole of the file's tests, though each runs only half."""
    parts = tmp_path / "parts"
    runs = [_helper_run_part(parts, part, *processes) for part in (1, 2)]
    assert [run.returncode for run in runs] == [0, 0], [run.stdout[-3000:] for run in runs]

    records = [json.loads(path.read_text()) for path in sorted(parts.glob("*/split.json"))]
    passed = [int(re.findall(r"(\d+) passed", run.stdout)[-1]) for run in runs]
    assert [(record["part"], record["parts"]) for record in records] == [(1, 2), (2, 2)]
    assert records[0]["digest"] == records[1]["digest"], records
    assert records[0]["tests"] == records[1]["tests"] == sum(passed), (records, passed)
    assert min(passed) > 0, passed

    code, printed = _helper_check(parts)
    assert code == 0, printed


@_XDIST
def test_the_check_fails_where_one_part_split_another_list(
    tmp_path: pathlib.Path, processes: list[str]
) -> None:
    """Part 2 lacks one test before the split, and every test it ran passed."""
    parts = tmp_path / "parts"
    runs = [
        _helper_run_part(parts, 1, *processes),
        _helper_run_part(parts, 2, *processes, "--deselect", _first_test()),
    ]
    assert [run.returncode for run in runs] == [0, 0], [run.stdout[-3000:] for run in runs]

    code, printed = _helper_check(parts)
    assert code == 1, printed
    assert "part 2" in printed, printed


def test_the_check_fails_where_one_part_split_the_list_in_another_order(
    tmp_path: pathlib.Path,
) -> None:
    """pytest-split deals tests of one name out in the order of the list, so the order counts."""
    parts = tmp_path / "parts"
    runs = [
        _helper_run_part(parts, 1, "--collect-only", files=(_SPLIT, _ALSO)),
        _helper_run_part(parts, 2, "--collect-only", files=(_ALSO, _SPLIT)),
    ]
    assert [run.returncode for run in runs] == [0, 0], [run.stdout[-3000:] for run in runs]
    records = [json.loads(path.read_text()) for path in sorted(parts.glob("*/split.json"))]
    assert records[0]["tests"] == records[1]["tests"], records

    code, printed = _helper_check(parts)
    assert code == 1, printed
    assert "part 2" in printed, printed


def test_the_suite_collects_from_a_directory_above_it() -> None:
    """pytest then finds the suite's conftest too late to read an option it adds."""
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "packages", "--collect-only"]
        + ["-qq", "--ignore=packages/pivot-tui", "--ignore-glob=*/test_[!n]*.py"],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert done.returncode == 0, done.stdout[-3000:]
    assert _SPLIT in done.stdout, done.stdout[-3000:]


def _first_test() -> str:
    """The id of the first test of `_SPLIT`."""
    listed = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", _SPLIT, "--collect-only", "-qq"],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return next(line for line in listed.splitlines() if "::" in line)


def test_the_check_passes_where_every_part_split_the_same_list(tmp_path: pathlib.Path) -> None:
    for artifact, record in _helper_records().items():
        _helper_write(tmp_path, artifact, record)

    code, printed = _helper_check(tmp_path)

    assert (code, "::error::" in printed) == (0, False), printed
    assert "27 tests" in printed, printed


@pytest.mark.parametrize(
    ("artifact", "record", "message"),
    [
        pytest.param(
            "split-pivot-5",
            {"part": 5, "parts": 10, "tests": 27, "digest": "other"},
            "part 5 (27 tests, digest other) split another list of tests",
            id="another-list-of-the-same-length",
        ),
        pytest.param("split-pivot-5", None, "part 5 left no record", id="no-record"),
        pytest.param(
            "split-pivot-5",
            {"part": 4, "parts": 10, "tests": 27, "digest": "same"},
            "part 4 left a record too many",
            id="one-part-twice",
        ),
        pytest.param(
            "split-pivot-11",
            {"part": 11, "parts": 10, "tests": 27, "digest": "same"},
            "part 11 left a record too many",
            id="a-part-too-many",
        ),
        pytest.param(
            "split-pivot-5",
            {"part": 5, "parts": 10, "tests": 0, "digest": "none"},
            "part 5 collected no test",
            id="an-empty-list",
        ),
        pytest.param(
            "split-pivot-5",
            {"part": 5, "parts": 9, "tests": 27, "digest": "same"},
            "part 5 split its list into 9 parts, not 10",
            id="another-number-of-parts",
        ),
        pytest.param(
            "split-pivot-5", ["not", "a", "record"], "split-pivot-5/split.json", id="unreadable"
        ),
    ],
)
def test_the_check_names_the_part_whose_record_is_wrong(
    tmp_path: pathlib.Path, artifact: str, record: object, message: str
) -> None:
    records = {**_helper_records(), artifact: record}
    for name, content in records.items():
        if content is not None:
            _helper_write(tmp_path, name, content)

    code, printed = _helper_check(tmp_path)

    assert code == 1, printed
    assert message in printed, printed


def test_the_check_fails_where_every_part_collected_nothing(tmp_path: pathlib.Path) -> None:
    for artifact, record in _helper_records().items():
        _helper_write(tmp_path, artifact, {**record, "tests": 0})

    code, printed = _helper_check(tmp_path)

    assert code == 1, printed
    assert "part 10 collected no test" in printed, printed


def test_the_check_fails_where_no_part_left_a_record(tmp_path: pathlib.Path) -> None:
    code, printed = _helper_check(tmp_path)

    assert code == 1, printed
    assert "no part left a record" in printed, printed
