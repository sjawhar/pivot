from __future__ import annotations

import json
import math
import pathlib
from typing import TYPE_CHECKING

import pytest

import compare
import compare_test_helpers as helpers

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping


@pytest.mark.parametrize(
    ("head_wall", "head_cpu", "metric"),
    [
        # One patch set cut CPU at 1,000 stages while slowing wall time from 13.6 s to 24.3 s.
        pytest.param(1.8, 1.0, "wall_s", id="wall-slower-cpu-lower"),
        pytest.param(0.5, 2.5, "cpu_s", id="wall-faster-cpu-higher"),
    ],
)
def test_either_metric_over_threshold_is_a_regression(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    head_wall: float,
    head_cpu: float,
    metric: str,
) -> None:
    base = helpers.rows([1.0] * 48, [2.0] * 48)
    head = helpers.rows(helpers.vary(head_wall), helpers.vary(head_cpu))

    assert helpers.run_compare(tmp_path, base, head) == 1, "a regression must exit 1"
    regressions = [line for line in capsys.readouterr().out.splitlines() if "REGRESSION" in line]
    assert len(regressions) == 1, f"exactly one metric regressed: {regressions}"
    assert helpers.SCENARIO in regressions[0] and metric in regressions[0], regressions[0]


def test_each_scenario_is_held_to_its_own_threshold(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = helpers.rows([1.0] * 48, [2.0] * 48) + helpers.rows(
        [1.0] * 48, [2.0] * 48, scenario=helpers.WARM
    )
    # Both scenarios' wall time rises 20%; only the warm scenario's limit is below that.
    head = helpers.rows(helpers.vary(1.2), helpers.vary(2.0)) + helpers.rows(
        helpers.vary(1.2), helpers.vary(2.0), scenario=helpers.WARM
    )
    limits = {
        helpers.SCENARIO: {"wall_pct": 30, "cpu_pct": 5},
        helpers.WARM: {"wall_pct": 10, "cpu_pct": 5},
    }

    assert helpers.run_compare(tmp_path, base, head, limits=limits) == 1
    regressions = [line for line in capsys.readouterr().out.splitlines() if "REGRESSION" in line]
    assert len(regressions) == 1 and helpers.WARM in regressions[0], regressions


def test_each_metric_is_held_to_its_own_limit(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Both metrics rise 20%; only the CPU limit is below that. A verdict that read one metric's
    # limit for the other would report both metrics or neither.
    base = helpers.rows([1.0] * 48, [2.0] * 48)
    head = helpers.rows(helpers.vary(1.2), helpers.vary(2.4))
    limits = {helpers.SCENARIO: {"wall_pct": 30, "cpu_pct": 5}}

    assert helpers.run_compare(tmp_path, base, head, limits=limits) == 1
    regressions = [line for line in capsys.readouterr().out.splitlines() if "REGRESSION" in line]
    assert len(regressions) == 1 and f"{helpers.SCENARIO} cpu_s:" in regressions[0], regressions


@pytest.mark.parametrize(
    ("head_wall", "head_cpu"),
    [
        pytest.param(helpers.vary(1.05), helpers.vary(2.1), id="within-threshold"),
        pytest.param(helpers.vary(0.5), helpers.vary(1.0), id="faster"),
        pytest.param(helpers.vary(1.0)[:-1] + [9.0], helpers.vary(2.0), id="one-slow-rep"),
    ],
)
def test_head_within_its_limit_passes(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    head_wall: list[float],
    head_cpu: list[float],
) -> None:
    base = helpers.rows([1.0] * 48, [2.0] * 48)
    head = helpers.rows(head_wall, head_cpu)

    assert helpers.run_compare(tmp_path, base, head) == 0
    out, err = capsys.readouterr()
    normalized = " ".join(out.split())
    assert f"ok {helpers.SCENARIO} wall_s:" in normalized, out
    assert f"ok {helpers.SCENARIO} cpu_s:" in normalized, out
    assert len(out.splitlines()) == 2, out
    assert err == "", err


def test_unequal_rep_counts_cannot_be_compared(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = helpers.rows([1.0] * 6, [2.0] * 6)
    head = helpers.rows([1.0] * 5, [2.0] * 5)

    assert helpers.run_compare(tmp_path, base, head) == 2
    out, err = capsys.readouterr()
    assert out == "", out
    assert "rep counts" in err


def test_a_few_fast_head_reps_do_not_hide_a_regression(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Every rep is 10% slower except reps 0-3, which are extreme outliers on the fast side.
    head_wall = [w * (0.01 if rep < 4 else 1.10) for rep, w in enumerate(helpers.TWO_CLUSTER_BASE)]
    base = helpers.rows(helpers.TWO_CLUSTER_BASE, [2.0] * 48)
    head = helpers.rows(head_wall, helpers.vary(2.0))
    limits = {helpers.SCENARIO: {"wall_pct": 2, "cpu_pct": 2}}

    assert helpers.run_compare(tmp_path, base, head, limits=limits) == 1
    assert f"REGRESSION {helpers.SCENARIO} wall_s" in " ".join(capsys.readouterr().out.split())


def test_reps_pair_by_rep_number_not_by_file_order(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Shared drift must not hide the paired slowdown, even with reversed file order.
    base_wall = [1.0 + 0.1 * rep for rep in range(48)]
    base = helpers.rows(base_wall, [2.0] * 48)
    head = helpers.rows(
        [w * ratio for w, ratio in zip(base_wall, helpers.vary(1.15), strict=True)],
        helpers.vary(2.0),
    )[::-1]

    assert helpers.run_compare(tmp_path, base, head) == 1
    assert f"REGRESSION {helpers.SCENARIO} wall_s" in " ".join(capsys.readouterr().out.split())


def test_failed_run_cannot_be_compared(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = helpers.rows([1.0] * 6, [2.0] * 6)
    head = helpers.rows([1.0] * 6, [2.0] * 6, exit_codes=[0, 0, 1, 0, 0, 0])

    assert helpers.run_compare(tmp_path, base, head) == 2
    out, err = capsys.readouterr()
    assert out == "", out
    assert "exited with code 1" in err


def test_scenario_on_one_side_only_cannot_be_compared(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = helpers.rows([1.0] * 6, [2.0] * 6) + helpers.rows(
        [1.0] * 6, [2.0] * 6, scenario=helpers.WARM
    )
    head = helpers.rows([1.0] * 6, [2.0] * 6)

    assert helpers.run_compare(tmp_path, base, head) == 2
    out, err = capsys.readouterr()
    assert out == "", out
    assert helpers.WARM in err


def test_scenario_without_threshold_cannot_be_compared(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = helpers.rows([1.0] * 6, [2.0] * 6)
    head = helpers.rows([1.0] * 6, [2.0] * 6)

    assert helpers.run_compare(tmp_path, base, head, limits={}) == 2
    out, err = capsys.readouterr()
    assert out == "", out
    assert f"no threshold for {helpers.SCENARIO}" in err


def test_threshold_missing_one_metric_cannot_be_compared(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = helpers.rows([1.0] * 6, [2.0] * 6)
    head = helpers.rows([1.0] * 6, [2.0] * 6)

    assert (
        helpers.run_compare(tmp_path, base, head, limits={helpers.SCENARIO: {"wall_pct": 10}}) == 2
    )
    out, err = capsys.readouterr()
    assert out == "", out
    assert f"no threshold for {helpers.SCENARIO} cpu_pct" in err


def test_runs_on_different_core_counts_cannot_be_compared(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = helpers.rows([1.0] * 6, [2.0] * 6, cpu_count=4)
    head = helpers.rows([1.0] * 6, [2.0] * 6, cpu_count=2)

    assert helpers.run_compare(tmp_path, base, head) == 2
    out, err = capsys.readouterr()
    assert out == "", out
    assert "core counts" in err


@pytest.mark.parametrize(
    "extra",
    [
        pytest.param(("--derive-threshold",), id="derive-threshold"),
        pytest.param((), id="threshold-file"),
    ],
)
def test_non_string_scenario_cannot_be_compared(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], extra: tuple[str, ...]
) -> None:
    rows = [{**row, "scenario": 5} for row in helpers.rows([1.0] * 6, [2.0] * 6)]
    limits = {"5": {"wall_pct": 10, "cpu_pct": 10}}

    assert helpers.run_compare(tmp_path, rows, rows, *extra, limits=limits) == 2
    out, err = capsys.readouterr()
    assert out == "", out
    assert err.startswith("cannot compare: ") and "scenario must be a string" in err, err


def test_derived_threshold_is_three_times_each_scenarios_aa_spread_rounded_up(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    edit = "chain-10/pipeline/edit"
    base = (
        helpers.rows([1.0] * 6, [2.0] * 6)
        + helpers.rows([1.0] * 6, [2.0] * 6, scenario=helpers.WARM)
        + helpers.rows([1.0] * 6, [2.0] * 6, scenario=edit)
    )
    # Spreads: cold wall 2.4%, cold cpu 0.5%, warm wall 1.1%, warm cpu 3.1% (head faster),
    # edit none at all.
    head = (
        helpers.rows([1.024] * 6, [2.01] * 6)
        + helpers.rows([1.011] * 6, [1.938] * 6, scenario=helpers.WARM)
        + helpers.rows([1.0] * 6, [2.0] * 6, scenario=edit)
    )

    assert helpers.run_compare(tmp_path, base, head, "--derive-threshold") == 0
    assert json.loads(capsys.readouterr().out) == {
        helpers.SCENARIO: {"wall_pct": 8, "cpu_pct": 2},
        helpers.WARM: {"wall_pct": 4, "cpu_pct": 10},
        edit: {"wall_pct": 2, "cpu_pct": 2},
    }


# Two A/A runs against the same base: wall +0.4% and +1.8%, CPU -0.5% and +3%.
_AA_HEADS = [([1.004] * 6, [1.99] * 6), ([1.018] * 6, [2.06] * 6)]


def _helper_write_aa_runs(tmp_path: pathlib.Path) -> list[tuple[pathlib.Path, pathlib.Path]]:
    """Write each run of _AA_HEADS as a BASE HEAD pair of result files; return their paths."""
    pairs = list[tuple[pathlib.Path, pathlib.Path]]()
    for index, (wall, cpu) in enumerate(_AA_HEADS):
        base, head = tmp_path / f"{index}-base.jsonl", tmp_path / f"{index}-head.jsonl"
        base.write_text(helpers.ROWS)
        head.write_text(helpers.jsonl(helpers.rows(wall, cpu)))
        pairs.append((base, head))
    return pairs


def test_derived_threshold_uses_the_largest_spread_from_independent_aa_pairs(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = [str(path) for pair in _helper_write_aa_runs(tmp_path) for path in pair]

    assert compare.main([*argv, "--derive-threshold"]) == 0
    assert json.loads(capsys.readouterr().out) == {helpers.SCENARIO: {"wall_pct": 6, "cpu_pct": 9}}


def test_calibration_file_records_each_sample_and_rebuilds_the_same_thresholds(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["--write-calibration", str(tmp_path / "calibration.json")]
    for index, (base, head) in enumerate(_helper_write_aa_runs(tmp_path)):
        argv += ["--sample", str(index + 1), "100", "1", str(200 + index), str(base), str(head)]

    assert compare.main(argv) == 0
    samples = json.loads((tmp_path / "calibration.json").read_text())["samples"]
    assert [(s["sample"], s["run"], s["attempt"], s["job"]) for s in samples] == [
        (1, 100, 1, 200),
        (2, 100, 1, 201),
    ]
    assert (
        compare.main(["--derive-threshold", "--calibration", str(tmp_path / "calibration.json")])
        == 0
    )
    assert json.loads(capsys.readouterr().out) == {helpers.SCENARIO: {"wall_pct": 6, "cpu_pct": 9}}


def test_committed_calibration_rebuilds_the_committed_thresholds(
    capsys: pytest.CaptureFixture[str],
) -> None:
    calibration = helpers.BENCHMARKS / "calibration.json"

    assert compare.main(["--derive-threshold", "--calibration", str(calibration)]) == 0
    assert capsys.readouterr().out == (helpers.BENCHMARKS / "threshold.json").read_text(), (
        "threshold.json must be exactly what calibration.json derives"
    )


def _helper_remove(path: pathlib.Path) -> None:
    path.unlink()


def _helper_replace_with_a_directory(path: pathlib.Path) -> None:
    path.unlink()
    path.mkdir()


def _helper_cut_mid_row(path: pathlib.Path) -> None:
    path.write_text(path.read_text()[:-40])


@pytest.mark.parametrize(
    ("name", "damage", "message", "argv"),
    [
        pytest.param(
            "head.jsonl",
            _helper_remove,
            ": no such file",
            helpers.COMPARE_ARGV,
            id="missing-result-file",
        ),
        pytest.param(
            "threshold.json",
            _helper_remove,
            ": no such file",
            helpers.COMPARE_ARGV,
            id="missing-threshold-file",
        ),
        pytest.param(
            "head.jsonl",
            _helper_replace_with_a_directory,
            ": cannot read",
            helpers.COMPARE_ARGV,
            id="result-path-is-a-directory",
        ),
        pytest.param(
            "threshold.json",
            _helper_replace_with_a_directory,
            ": cannot read",
            helpers.COMPARE_ARGV,
            id="threshold-path-is-a-directory",
        ),
        # A writer killed mid-line leaves the last row truncated.
        pytest.param(
            "head.jsonl",
            _helper_cut_mid_row,
            ":6: not a result row",
            helpers.COMPARE_ARGV,
            id="truncated-result-file",
        ),
        pytest.param(
            "calibration.json",
            _helper_remove,
            ": no such file",
            helpers.DERIVE_ARGV,
            id="missing-calibration-file",
        ),
        pytest.param(
            "calibration.json",
            _helper_replace_with_a_directory,
            ": cannot read",
            helpers.DERIVE_ARGV,
            id="calibration-path-is-a-directory",
        ),
    ],
)
def test_file_that_cannot_be_read_is_named_in_one_line(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    name: str,
    damage: Callable[[pathlib.Path], None],
    message: str,
    argv: tuple[str, ...],
) -> None:
    helpers.write_files(tmp_path, {})
    damage(tmp_path / name)

    exit_code = helpers.run_main(tmp_path, argv)

    out, err = capsys.readouterr()
    assert exit_code == 2, f"{name} that cannot be read must exit 2, not {exit_code}: {err}"
    assert out == "", out
    assert err.startswith(f"cannot compare: {tmp_path / name}{message}"), err
    assert err.count("\n") == 1, err


def _helper_rows_edited(
    edit: Mapping[str, object], *, drop: tuple[str, ...] = (), reps: Collection[int] = (0,)
) -> str:
    """Six valid rows as JSONL, with `edit` applied to, and `drop` removed from, rows `reps`."""
    rows = helpers.rows([1.0] * 6, [2.0] * 6)
    for rep in reps:
        rows[rep] = {key: value for key, value in {**rows[rep], **edit}.items() if key not in drop}
    return helpers.jsonl(rows)


# An integer with more digits than Python reads (sys.get_int_max_str_digits() defaults to 4300),
# which json.dumps cannot write, and one too large for a float, which it can.
_LONG_INT = "1" + "0" * 5000
_BIG_INT = 10**400
_NESTED_ROW = "[" * 100_000 + "]" * 100_000 + "\n"


def _helper_first_row(field: str, value: object) -> str:
    """Six valid rows as JSONL, with row 0's `field` set to `value`."""
    return _helper_rows_edited({field: value})


def _helper_limits(wall_pct: object) -> str:
    """A threshold file whose wall_pct limit is `wall_pct`."""
    return json.dumps({helpers.SCENARIO: {"wall_pct": wall_pct, "cpu_pct": 10}})


def _helper_calibration(wall_pct: object) -> str:
    """A calibration file of one sample whose wall_pct change is `wall_pct`."""
    return json.dumps(
        {"samples": [{"changes": {helpers.SCENARIO: {"wall_pct": wall_pct, "cpu_pct": 1}}}]}
    )


@pytest.mark.parametrize(
    ("files", "argv"),
    [
        # Result rows: a field missing, of the wrong JSON type, or unparseable.
        pytest.param(
            {"head.jsonl": _helper_first_row("wall_s", None)}, helpers.COMPARE_ARGV, id="null-wall"
        ),
        pytest.param(
            {"head.jsonl": _helper_first_row("cpu_s", None)}, helpers.COMPARE_ARGV, id="null-cpu"
        ),
        pytest.param(
            {"head.jsonl": _helper_first_row("wall_s", -1.0)},
            helpers.COMPARE_ARGV,
            id="negative-wall",
        ),
        pytest.param(
            {"head.jsonl": _helper_first_row("cpu_s", -1.0)},
            helpers.COMPARE_ARGV,
            id="negative-cpu",
        ),
        pytest.param(
            {"head.jsonl": _helper_first_row("cpu_count", 8)},
            helpers.COMPARE_ARGV,
            id="mixed-core-counts-within-side",
        ),
        pytest.param(
            {"head.jsonl": _helper_rows_edited({}, drop=("cpu_s",))},
            helpers.COMPARE_ARGV,
            id="row-without-cpu_s",
        ),
        pytest.param(
            {"head.jsonl": _helper_rows_edited({}, drop=("cpu_count",))},
            helpers.COMPARE_ARGV,
            id="row-without-cpu_count",
        ),
        pytest.param(
            {"head.jsonl": _helper_rows_edited({"wall_s": "fast"})},
            helpers.COMPARE_ARGV,
            id="non-numeric-wall_s",
        ),
        pytest.param(
            {"head.jsonl": _helper_rows_edited({"exit_code": 1}, drop=("rep",))},
            helpers.COMPARE_ARGV,
            id="failed-row-without-rep",
        ),
        pytest.param(
            {"head.jsonl": _helper_rows_edited({"cpu_count": float("inf")})},
            helpers.COMPARE_ARGV,
            id="infinite-cpu_count",
        ),
        pytest.param(
            {"head.jsonl": helpers.ROWS + '{"scenario": "chain-10'},
            helpers.COMPARE_ARGV,
            id="truncated-result-line",
        ),
        # run.py writes rep, exit_code and cpu_count as integers and wall_s and cpu_s as
        # numbers. Reading them with int() and float() would truncate a fraction (rep 1.9 pairs
        # as rep 1, exit code 0.9 counts as success), read the strings "1" and "2.5" as numbers,
        # and read true and false as 1 and 0; each edit sits where that would make a valid file.
        pytest.param(
            {"head.jsonl": _helper_rows_edited({"rep": 1.9}, reps=(1,))},
            helpers.COMPARE_ARGV,
            id="fractional-rep",
        ),
        pytest.param(
            {"head.jsonl": _helper_rows_edited({"rep": "1"}, reps=(1,))},
            helpers.COMPARE_ARGV,
            id="string-rep",
        ),
        pytest.param(
            {"head.jsonl": _helper_rows_edited({"rep": True}, reps=(1,))},
            helpers.COMPARE_ARGV,
            id="boolean-rep",
        ),
        pytest.param(
            {"head.jsonl": _helper_rows_edited({"exit_code": 0.9})},
            helpers.COMPARE_ARGV,
            id="fractional-exit-code",
        ),
        pytest.param(
            {"head.jsonl": _helper_rows_edited({"exit_code": False})},
            helpers.COMPARE_ARGV,
            id="boolean-exit-code",
        ),
        pytest.param(
            {"head.jsonl": _helper_rows_edited({"cpu_count": 4.5}, reps=range(6))},
            helpers.COMPARE_ARGV,
            id="fractional-cpu-count",
        ),
        pytest.param(
            {"head.jsonl": _helper_rows_edited({"wall_s": "2.5"})},
            helpers.COMPARE_ARGV,
            id="string-wall",
        ),
        pytest.param(
            {"head.jsonl": _helper_rows_edited({"cpu_s": True})},
            helpers.COMPARE_ARGV,
            id="boolean-cpu",
        ),
        # A side's reps must be 0 to n-1, once each.
        pytest.param(
            {"head.jsonl": _helper_rows_edited({"rep": 4}, reps=(5,))},
            helpers.COMPARE_ARGV,
            id="duplicated-rep",
        ),
        pytest.param(
            {"head.jsonl": _helper_rows_edited({"rep": 6}, reps=(5,))},
            helpers.COMPARE_ARGV,
            id="missing-rep",
        ),
        pytest.param(
            {"head.jsonl": _helper_rows_edited({"rep": -1}, reps=(5,))},
            helpers.COMPARE_ARGV,
            id="out-of-range-rep",
        ),
        # Python's json module reads the bare tokens NaN and Infinity as floats, and a zero base
        # time leaves its per-rep ratio head/base undefined.
        pytest.param(
            {
                "head.jsonl": helpers.jsonl(
                    helpers.rows([math.nan, 1.0, math.nan, 1.0, math.nan, 1.0], [2.0] * 6)
                )
            },
            helpers.COMPARE_ARGV,
            id="nan-wall-in-head",
        ),
        pytest.param(
            {"head.jsonl": helpers.jsonl(helpers.rows([1.0] * 6, [math.inf] * 6))},
            helpers.COMPARE_ARGV,
            id="infinite-cpu-in-head",
        ),
        pytest.param(
            {
                "base.jsonl": helpers.jsonl(helpers.rows([1.0] * 6, [0.0] * 6)),
                "head.jsonl": helpers.jsonl(helpers.rows([1.0] * 6, [0.0] * 6)),
            },
            helpers.COMPARE_ARGV,
            id="zero-cpu-on-both-sides",
        ),
        pytest.param(
            {"head.jsonl": _helper_first_row("wall_s", _BIG_INT)},
            helpers.COMPARE_ARGV,
            id="timing-too-large-for-a-float",
        ),
        pytest.param(
            {"head.jsonl": _helper_first_row("cpu_s", _BIG_INT)},
            ("base.jsonl", "head.jsonl", "--derive-threshold"),
            id="timing-too-large-for-a-float-derive",
        ),
        # Each per-rep ratio 1e10 / 1e-310 overflows to infinity.
        pytest.param(
            {
                "base.jsonl": helpers.jsonl(helpers.rows([1e-310] * 6, [2.0] * 6)),
                "head.jsonl": helpers.jsonl(helpers.rows([1e10] * 6, [2.0] * 6)),
            },
            ("base.jsonl", "head.jsonl", "--derive-threshold"),
            id="median-per-rep-ratio-not-finite",
        ),
        pytest.param(
            {
                "base.jsonl": helpers.jsonl(helpers.rows([1e-310] * 6, [2.0] * 6)),
                "head.jsonl": helpers.jsonl(helpers.rows([1e10] * 6, [2.0] * 6)),
            },
            helpers.COMPARE_ARGV,
            id="median-per-rep-ratio-not-finite-compare",
        ),
        pytest.param(
            {
                "base.jsonl": helpers.jsonl(helpers.rows([1e-310] * 6, [2.0] * 6)),
                "head.jsonl": helpers.jsonl(helpers.rows([1e10] * 6, [2.0] * 6)),
            },
            ("--write-calibration", "calibration.json")
            + ("--sample", "1", "1", "1", "1", "base.jsonl", "head.jsonl"),
            id="median-per-rep-ratio-not-finite-write-calibration",
        ),
        pytest.param(
            {"head.jsonl": helpers.ROWS.encode() + b"\xff\n"},
            helpers.COMPARE_ARGV,
            id="result-file-not-utf8",
        ),
        pytest.param(
            {"head.jsonl": helpers.ROWS + _NESTED_ROW}, helpers.COMPARE_ARGV, id="deeply-nested-row"
        ),
        pytest.param(
            {
                "head.jsonl": helpers.jsonl(
                    helpers.rows([1.0] * 6, [2.0] * 6, scenario=f"{helpers.SCENARIO}\nwarm")
                )
            },
            helpers.COMPARE_ARGV,
            id="scenario-name-with-a-newline",
        ),
        # Threshold files. A NaN limit makes every comparison against it false, so the scenario
        # could never regress.
        pytest.param(
            {"threshold.json": _helper_limits(None)}, helpers.COMPARE_ARGV, id="null-limit"
        ),
        pytest.param(
            {"threshold.json": _helper_limits(True)}, helpers.COMPARE_ARGV, id="boolean-limit"
        ),
        pytest.param(
            {"threshold.json": _helper_limits(math.inf)}, helpers.COMPARE_ARGV, id="infinite-limit"
        ),
        pytest.param({"threshold.json": ""}, helpers.COMPARE_ARGV, id="empty-threshold-file"),
        pytest.param({"threshold.json": "[]"}, helpers.COMPARE_ARGV, id="threshold-file-a-list"),
        pytest.param(
            {"threshold.json": json.dumps({helpers.SCENARIO: 5})},
            helpers.COMPARE_ARGV,
            id="threshold-not-a-mapping",
        ),
        pytest.param(
            {"threshold.json": _helper_limits("ten")}, helpers.COMPARE_ARGV, id="non-numeric-limit"
        ),
        pytest.param(
            {
                "head.jsonl": helpers.jsonl(helpers.rows([2.0] * 6, [2.0] * 6)),
                "threshold.json": _helper_limits(math.nan),
            },
            helpers.COMPARE_ARGV,
            id="non-finite-limit",
        ),
        pytest.param(
            {"threshold.json": b'{"\xff": 1}'}, helpers.COMPARE_ARGV, id="threshold-file-not-utf8"
        ),
        pytest.param(
            {"threshold.json": _helper_limits(_BIG_INT)},
            helpers.COMPARE_ARGV,
            id="limit-too-large-for-a-float",
        ),
        pytest.param(
            # The one input json.dumps cannot write.
            {
                "threshold.json": _helper_limits(0).replace(
                    '"wall_pct": 0', f'"wall_pct": {_LONG_INT}'
                )
            },
            helpers.COMPARE_ARGV,
            id="limit-too-long-to-read",
        ),
        # Calibration files. A change must be a finite int or float, as a result row's timing is.
        pytest.param({"calibration.json": "{}"}, helpers.DERIVE_ARGV, id="no-samples"),
        # An empty or wrong-type `samples` derives no limits, so it is unreadable too.
        pytest.param(
            {"calibration.json": json.dumps({"samples": ""})},
            helpers.DERIVE_ARGV,
            id="samples-empty-string",
        ),
        pytest.param(
            {"calibration.json": json.dumps({"samples": {}})},
            helpers.DERIVE_ARGV,
            id="samples-empty-object",
        ),
        pytest.param(
            {"calibration.json": json.dumps({"samples": []})},
            helpers.DERIVE_ARGV,
            id="samples-empty-list",
        ),
        pytest.param(
            {"calibration.json": '{"samples": [{"sample": 1}]}'},
            helpers.DERIVE_ARGV,
            id="sample-without-changes",
        ),
        pytest.param(
            {"calibration.json": "not json"}, helpers.DERIVE_ARGV, id="calibration-not-json"
        ),
        pytest.param({"calibration.json": ""}, helpers.DERIVE_ARGV, id="calibration-file-empty"),
        pytest.param(
            {"calibration.json": b'{"\xff": 1}'},
            helpers.DERIVE_ARGV,
            id="calibration-file-not-utf8",
        ),
        pytest.param({"calibration.json": "[]"}, helpers.DERIVE_ARGV, id="calibration-file-a-list"),
        pytest.param(
            {
                "calibration.json": json.dumps(
                    {"samples": [{"changes": {helpers.SCENARIO: {"wall_pct": 0.1}}}]}
                )
            },
            helpers.DERIVE_ARGV,
            id="calibration-change-without-cpu_pct",
        ),
        pytest.param(
            {"calibration.json": json.dumps({"samples": [{"changes": [0.1, 0.2]}]})},
            helpers.DERIVE_ARGV,
            id="calibration-changes-not-a-mapping",
        ),
        pytest.param(
            {"calibration.json": _helper_calibration(math.nan)},
            helpers.DERIVE_ARGV,
            id="calibration-change-nan",
        ),
        pytest.param(
            {"calibration.json": _helper_calibration(math.inf)},
            helpers.DERIVE_ARGV,
            id="calibration-change-infinity",
        ),
        pytest.param(
            {"calibration.json": _helper_calibration("5")},
            helpers.DERIVE_ARGV,
            id="calibration-change-string",
        ),
        pytest.param(
            {"calibration.json": _helper_calibration(True)},
            helpers.DERIVE_ARGV,
            id="calibration-change-boolean",
        ),
        pytest.param(
            {"calibration.json": _helper_calibration(_BIG_INT)},
            helpers.DERIVE_ARGV,
            id="calibration-change-too-large-for-a-float",
        ),
        pytest.param(
            {"calibration.json": _helper_calibration(1e308)},
            helpers.DERIVE_ARGV,
            id="calibration-change-too-large-for-a-threshold",
        ),
    ],
)
def test_input_that_cannot_be_compared_exits_2_with_one_line(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    files: dict[str, str | bytes],
    argv: tuple[str, ...],
) -> None:
    helpers.write_files(tmp_path, files)

    exit_code = helpers.run_main(tmp_path, argv)

    out, err = capsys.readouterr()
    assert exit_code == 2, f"input that cannot be compared must exit 2, not {exit_code}: {err}"
    assert out == "", out
    assert err.startswith("cannot compare: ") and err.count("\n") == 1, err
    assert "fewer than the 48" not in err and "sign variance" not in err, (
        "existing file and data refusals must precede interval checks",
        err,
    )


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param(("missing-base.jsonl", "missing-head.jsonl"), id="missing-mode"),
        pytest.param(
            ("--derive-threshold", "--write-calibration", "output.json"), id="exclusive-modes"
        ),
        pytest.param(("missing-base.jsonl", "--derive-threshold"), id="odd-result-paths"),
        pytest.param(
            ("--write-calibration", "output.json", "missing-base.jsonl", "missing-head.jsonl"),
            id="write-with-result-paths",
        ),
    ],
)
def test_invalid_mode_arguments_refuse_before_writing(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], argv: tuple[str, ...]
) -> None:
    with pytest.raises(SystemExit) as refused:
        helpers.run_main(tmp_path, argv)

    assert refused.value.code == 2, refused.value
    out, err = capsys.readouterr()
    assert out == "", out
    assert err.startswith("usage: ") and "\n" in err and ": error: " in err, err
    assert "cannot compare:" not in err, "usage errors must precede file I/O"
    assert not (tmp_path / "output.json").exists(), "invalid arguments must write no calibration"
