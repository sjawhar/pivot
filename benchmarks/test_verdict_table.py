from __future__ import annotations

import functools
import gzip
import hashlib
import json
import pathlib
import statistics
from typing import TYPE_CHECKING, Literal, TypedDict

import pytest

import compare
import historical_interval

if TYPE_CHECKING:
    from collections.abc import Callable

_BENCHMARKS = pathlib.Path(__file__).parent
_FIXTURES = _BENCHMARKS / "fixtures"
_FIXTURES_README = _FIXTURES / "README.md"
_THRESHOLD = _BENCHMARKS / "threshold.json"

type _Metric = Literal["wall_s", "cpu_s"]
type _Side = Literal["base", "head"]

_METRICS: tuple[tuple[_Metric, Literal["wall_pct", "cpu_pct"]], ...] = (
    ("wall_s", "wall_pct"),
    ("cpu_s", "cpu_pct"),
)

_COLD = "multi/pipeline/cold"
_COLD_CPU = f"{_COLD} cpu_s"
# Run 40398791765, job bench (multi): both attempts measured the same two builds. Under the rule of
# e1d6d49, attempt 1 reported multi/pipeline/cold cpu_s and attempt 2 passed.
_ATTEMPT_1_JOB = 121839456956
_ATTEMPT_2_JOB = 121873437875
# The fixture that rows 5 to 7 scale: the multi job of run 39422515292 attempt 3, which was, of the
# multi A/A samples in calibration.json when it was chosen, the one whose median per-rep ratio of
# multi/pipeline/cold cpu_s is nearest to 1 (+0.075%, sample 3), so a scaled head moves that ratio
# by about the scale. The tests read it by its job id, whatever calibration.json holds.
_SCALED_JOB = 118715583214
# Pull request #617, job bench (multi) of run 47956556950 attempt 1: base 84372e2 against GitHub's
# merge fea87598. The gate of 84372e2 reported multi/task/touch wall_s and cpu_s as REGRESSION.
_RECORDED_JOB = 147107889680
# The cpu_pct of multi/pipeline/cold in `git show e1d6d49:benchmarks/threshold.json`.
_E1D6D49_COLD_CPU_PCT = 2
# L of the verdict table: the limit the committed threshold.json gives multi/pipeline/cold cpu_s.
_LIMIT_PCT: float = json.loads(_THRESHOLD.read_text())[_COLD]["cpu_pct"]


class _ResultRow(TypedDict):
    """The fields of a run.py result row that these tests read or edit."""

    scenario: str
    rep: int
    wall_s: float
    cpu_s: float


class _CalibrationEntry(TypedDict):
    """The fields of a calibration.json sample that these tests compare."""

    sample: int
    run: int
    attempt: int
    job: int
    changes: dict[str, dict[str, float]]


class _Inputs(TypedDict):
    """The files a row of the verdict table runs compare.py on."""

    base: pathlib.Path
    head: pathlib.Path
    threshold: pathlib.Path


class _Verdicts(TypedDict):
    """compare.py exits `exit_code` and prints one line per scenario and metric.

    The lines that `regressed` names read REGRESSION, those in `unresolved` read UNRESOLVED,
    and every other line reads ok; `shows` holds text to find by scenario and metric.
    """

    kind: Literal["verdicts"]
    exit_code: int
    regressed: tuple[str, ...]
    unresolved: tuple[str, ...]
    shows: dict[str, str]


class _Refusal(TypedDict):
    """compare.py refuses the input: exit 2, nothing on stdout, and one line on stderr.

    The line is `cannot compare: ` and then `message`, with `{base}` and `{head}` replaced by the
    paths of the result files.
    """

    kind: Literal["refusal"]
    message: str


class _RuleOfE1d6d49(TypedDict):
    """Both conditions of the rule of e1d6d49 hold for multi/pipeline/cold cpu_s.

    The head's median is above the base's by more than `limit_pct` percent, and the paired
    interval's low end is above 1.
    """

    kind: Literal["rule of e1d6d49"]
    limit_pct: float


class _HistoricalVerdicts(TypedDict):
    """The original 84372e2 rule's verdicts on the recorded pair."""

    kind: Literal["historical verdicts"]
    exit_code: int
    regressed: tuple[str, ...]


_CALIBRATION_PATH = _BENCHMARKS / "calibration.json"
_CALIBRATION: list[_CalibrationEntry] = json.loads(_CALIBRATION_PATH.read_text())["samples"]

# The (sample, job) of each entry of the committed calibration.json, in the file's order.
_CALIBRATION_JOBS = [
    (1, 118626773105),
    (1, 118626773149),
    (1, 118626773211),
    (1, 118626773233),
    (1, 118626773418),
    (1, 118626773625),
    (1, 118626773763),
    (1, 118626773777),
    (1, 118626774039),
    (1, 118626774095),
    (2, 118666011569),
    (2, 118666011691),
    (2, 118666011695),
    (2, 118666011936),
    (2, 118666012141),
    (2, 118666012279),
    (2, 118666012359),
    (2, 118666012363),
    (2, 118666012372),
    (2, 118666012457),
    (3, 118715582942),
    (3, 118715583096),
    (3, 118715583101),
    (3, 118715583157),
    (3, 118715583163),
    (3, 118715583213),
    (3, 118715583214),
    (3, 118715583272),
    (3, 118715583444),
    (3, 118715583564),
    (4, 118755767752),
    (4, 118755767787),
    (4, 118755767832),
    (4, 118755767877),
    (4, 118755767917),
    (4, 118755768027),
    (4, 118755768138),
    (5, 141651882512),
    (6, 141651909359),
    (7, 141651936659),
    (8, 141651962348),
    (5, 141651882842),
    (6, 141651909229),
    (7, 141651936877),
    (8, 141651962575),
    (9, 145697629203),
    (10, 145706663127),
    (11, 145725283268),
    (12, 145735526105),
]


def _helper_unpack(tmp_path: pathlib.Path, job: int) -> _Inputs:
    """Unpack a fixture job's result files under `tmp_path`, with the committed threshold.json."""
    directory = tmp_path / str(job)
    directory.mkdir()
    for side in ("base", "head"):
        packed = _FIXTURES / str(job) / f"{side}.jsonl.gz"
        (directory / f"{side}.jsonl").write_bytes(gzip.decompress(packed.read_bytes()))
    return _Inputs(
        base=directory / "base.jsonl", head=directory / "head.jsonl", threshold=_THRESHOLD
    )


def _helper_load_rows(path: pathlib.Path) -> list[_ResultRow]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def _helper_write_rows(path: pathlib.Path, rows: list[_ResultRow]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def _helper_read(path: pathlib.Path) -> dict[str, dict[_Metric, list[float]]]:
    """Scenario -> metric -> the values of a result file, in rep order."""
    values = dict[str, dict[_Metric, list[float]]]()
    for row in sorted(_helper_load_rows(path), key=lambda row: row["rep"]):
        by_metric = values.setdefault(row["scenario"], {metric: [] for metric, _ in _METRICS})
        for metric, _ in _METRICS:
            by_metric[metric].append(row[metric])
    return values


def _helper_project(entry: _CalibrationEntry) -> str:
    """The project an A/A sample measured: the first path part of each of its scenarios."""
    (project,) = {scenario.split("/")[0] for scenario in entry["changes"]}
    return project


def _helper_line_name(line: str) -> str:
    """The scenario and metric a printed line names, as `multi/pipeline/cold cpu_s`."""
    return line.split(":", 1)[0].split(maxsplit=1)[1]


def _helper_keep(_inputs: _Inputs) -> None:
    """Leave the files as the job wrote them."""


def _helper_scale_cold_cpu(factor: float, inputs: _Inputs) -> None:
    """Multiply each head rep's multi/pipeline/cold cpu_s by `factor`."""
    rows = _helper_load_rows(inputs["head"])
    for row in rows:
        if row["scenario"] == _COLD:
            row["cpu_s"] *= factor
    _helper_write_rows(inputs["head"], rows)


def _helper_localized_slowdown(metric: _Metric, inputs: _Inputs) -> None:
    """Slow one touch metric while both edit metrics improve on the same-build control."""
    rows = _helper_load_rows(inputs["head"])
    for row in rows:
        if row["scenario"] == "multi/task/touch":
            row[metric] *= 1.03
        elif row["scenario"] == "multi/task/edit":
            row["wall_s"] /= 1.03
            row["cpu_s"] /= 1.03
    _helper_write_rows(inputs["head"], rows)


def _helper_remove(side: _Side, inputs: _Inputs) -> None:
    inputs[side].unlink()


def _helper_replace_with_a_directory(side: _Side, inputs: _Inputs) -> None:
    inputs[side].unlink()
    inputs[side].mkdir()


def _helper_empty(sides: tuple[_Side, ...], inputs: _Inputs) -> None:
    for side in sides:
        inputs[side].write_bytes(b"")


def _helper_cut_head_mid_row(inputs: _Inputs) -> None:
    """Cut the head's last row, as a writer killed mid-line leaves it."""
    inputs["head"].write_text(inputs["head"].read_text()[:-40])


def _helper_drop_cold_from_head(inputs: _Inputs) -> None:
    rows = _helper_load_rows(inputs["head"])
    _helper_write_rows(inputs["head"], [row for row in rows if row["scenario"] != _COLD])


def _helper_renumber_last_cold_rep(rep: int, inputs: _Inputs) -> None:
    """Give the head's multi/pipeline/cold rep 47, its last of 48, the number `rep`."""
    rows = _helper_load_rows(inputs["head"])
    for row in rows:
        if row["scenario"] == _COLD and row["rep"] == 47:
            row["rep"] = rep
    _helper_write_rows(inputs["head"], rows)


def _helper_drop_cold_limit(inputs: _Inputs) -> None:
    """Point the row at a copy of threshold.json without multi/pipeline/cold."""
    limits = json.loads(_THRESHOLD.read_text())
    del limits[_COLD]
    inputs["threshold"] = inputs["head"].parent / "threshold.json"
    inputs["threshold"].write_text(json.dumps(limits))


_ALL_OK = _Verdicts(kind="verdicts", exit_code=0, regressed=(), unresolved=(), shows={})
_COLD_CPU_REGRESSED = _Verdicts(
    kind="verdicts", exit_code=1, regressed=(_COLD_CPU,), unresolved=(), shows={}
)


@pytest.mark.parametrize(
    ("job", "edit", "expected"),
    [
        pytest.param(
            _RECORDED_JOB,
            _helper_keep,
            _HistoricalVerdicts(
                kind="historical verdicts",
                exit_code=1,
                regressed=("multi/task/touch wall_s", "multi/task/touch cpu_s"),
            ),
            id="historical-recorded-multi",
        ),
        pytest.param(
            _RECORDED_JOB,
            _helper_keep,
            _Verdicts(
                kind="verdicts",
                exit_code=0,
                regressed=(),
                unresolved=("multi/task/touch wall_s", "multi/task/touch cpu_s"),
                shows={},
            ),
            id="dependent-recorded-multi",
        ),
        *(
            pytest.param(
                145706663127,
                functools.partial(_helper_localized_slowdown, metric),
                _Verdicts(
                    kind="verdicts",
                    exit_code=1,
                    regressed=(f"multi/task/touch {metric}",),
                    unresolved=(),
                    shows={},
                ),
                id=f"localized-{metric.removesuffix('_s')}-with-improvement",
            )
            for metric, _ in _METRICS
        ),
        pytest.param(
            _ATTEMPT_1_JOB,
            _helper_keep,
            _Verdicts(
                kind="verdicts",
                exit_code=0,
                regressed=(),
                unresolved=(),
                shows={_COLD_CPU: "median per-rep ratio +0.8%"},
            ),
            id="row-1",
        ),
        # Row 1's negative control. CI checks out no e1d6d49 to run, so the row checks that both
        # conditions of that rule hold on the files that row 1 passes.
        pytest.param(
            _ATTEMPT_1_JOB,
            _helper_keep,
            _RuleOfE1d6d49(kind="rule of e1d6d49", limit_pct=_E1D6D49_COLD_CPU_PCT),
            id="row-2",
        ),
        pytest.param(_ATTEMPT_2_JOB, _helper_keep, _ALL_OK, id="row-3"),
        *(
            pytest.param(
                entry["job"],
                _helper_keep,
                _ALL_OK,
                id=f"row-4-sample-{entry['sample']}-{_helper_project(entry)}",
            )
            for entry in _CALIBRATION
        ),
        pytest.param(
            _SCALED_JOB,
            functools.partial(_helper_scale_cold_cpu, 1 + (_LIMIT_PCT - 1) / 100),
            _ALL_OK,
            id="row-5",
        ),
        # The fixture's own median per-rep ratio is +0.075%, so a head scaled by 1 + L/100 has a
        # ratio above L: at L = 2 it is +2.08%, with the interval's low end at +1.34%: REGRESSION.
        pytest.param(
            _SCALED_JOB,
            functools.partial(_helper_scale_cold_cpu, 1 + _LIMIT_PCT / 100),
            _COLD_CPU_REGRESSED,
            id="row-6",
        ),
        pytest.param(
            _SCALED_JOB,
            functools.partial(_helper_scale_cold_cpu, 1 + (_LIMIT_PCT + 1) / 100),
            _COLD_CPU_REGRESSED,
            id="row-7",
        ),
        pytest.param(
            _ATTEMPT_1_JOB,
            functools.partial(_helper_remove, "head"),
            _Refusal(kind="refusal", message="{head}: no such file"),
            id="row-9-missing-head",
        ),
        pytest.param(
            _ATTEMPT_1_JOB,
            functools.partial(_helper_remove, "base"),
            _Refusal(kind="refusal", message="{base}: no such file"),
            id="row-9-missing-base",
        ),
        pytest.param(
            _ATTEMPT_1_JOB,
            functools.partial(_helper_replace_with_a_directory, "head"),
            _Refusal(kind="refusal", message="{head}: cannot read"),
            id="row-9-unreadable-head",
        ),
        pytest.param(
            _ATTEMPT_1_JOB,
            functools.partial(_helper_replace_with_a_directory, "base"),
            _Refusal(kind="refusal", message="{base}: cannot read"),
            id="row-9-unreadable-base",
        ),
        pytest.param(
            _ATTEMPT_1_JOB,
            functools.partial(_helper_empty, ("head",)),
            _Refusal(kind="refusal", message="scenarios on one side only"),
            id="row-9-empty-head",
        ),
        pytest.param(
            _ATTEMPT_1_JOB,
            functools.partial(_helper_empty, ("base",)),
            _Refusal(kind="refusal", message="scenarios on one side only"),
            id="row-9-empty-base",
        ),
        pytest.param(
            _ATTEMPT_1_JOB,
            functools.partial(_helper_empty, ("base", "head")),
            _Refusal(kind="refusal", message="results come from machines with core counts []"),
            id="row-9-empty-both",
        ),
        # 384 rows: 8 scenarios of 48 reps.
        pytest.param(
            _ATTEMPT_1_JOB,
            _helper_cut_head_mid_row,
            _Refusal(kind="refusal", message="{head}:384: not a result row"),
            id="row-9-truncated-head",
        ),
        pytest.param(
            _ATTEMPT_1_JOB,
            _helper_drop_cold_from_head,
            _Refusal(kind="refusal", message=f"scenarios on one side only: {_COLD}"),
            id="row-9-one-side-scenario",
        ),
        pytest.param(
            _ATTEMPT_1_JOB,
            functools.partial(_helper_renumber_last_cold_rep, 46),
            _Refusal(kind="refusal", message=f"{{head}}: {_COLD} reps must be 0 to 47 once each"),
            id="row-9-duplicated-rep",
        ),
        pytest.param(
            _ATTEMPT_1_JOB,
            functools.partial(_helper_renumber_last_cold_rep, 48),
            _Refusal(kind="refusal", message=f"{{head}}: {_COLD} reps must be 0 to 47 once each"),
            id="row-9-missing-rep",
        ),
        pytest.param(
            _ATTEMPT_1_JOB,
            _helper_drop_cold_limit,
            _Refusal(kind="refusal", message=f"no threshold for {_COLD}"),
            id="row-9-no-limit",
        ),
    ],
)
def test_verdict_table(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    job: int,
    edit: Callable[[_Inputs], None],
    expected: _Verdicts | _Refusal | _RuleOfE1d6d49 | _HistoricalVerdicts,
) -> None:
    inputs = _helper_unpack(tmp_path, job)
    edit(inputs)

    if expected["kind"] == "rule of e1d6d49":
        base = _helper_read(inputs["base"])[_COLD]["cpu_s"]
        head = _helper_read(inputs["head"])[_COLD]["cpu_s"]
        assert statistics.median(head) > statistics.median(base) * (
            1 + expected["limit_pct"] / 100
        ), "the head's median must be above the base's by more than the limit of e1d6d49"
        assert historical_interval.ratio_interval(base, head)[0] > 1, (
            "the historical paired interval must lie above 1"
        )
        return

    if expected["kind"] == "historical verdicts":
        base, head = _helper_read(inputs["base"]), _helper_read(inputs["head"])
        limits = json.loads(inputs["threshold"].read_text())
        verdicts = dict[str, str]()
        for scenario in sorted(base):
            for metric, key in _METRICS:
                base_values, head_values = base[scenario][metric], head[scenario][metric]
                low, _ = historical_interval.ratio_interval(base_values, head_values)
                regressed = (
                    compare.median_ratio(base_values, head_values) > 1 + limits[scenario][key] / 100
                    and low > 1
                )
                verdicts[f"{scenario} {metric}"] = "REGRESSION" if regressed else "ok"
        assert verdicts == dict.fromkeys(verdicts, "ok") | dict.fromkeys(
            expected["regressed"], "REGRESSION"
        ), verdicts
        assert int("REGRESSION" in verdicts.values()) == expected["exit_code"], verdicts
        return

    exit_code = compare.main(
        [str(inputs["base"]), str(inputs["head"]), "--threshold-file", str(inputs["threshold"])]
    )

    out, err = capsys.readouterr()
    if expected["kind"] == "refusal":
        message = expected["message"].format(base=inputs["base"], head=inputs["head"])
        assert exit_code == 2, f"input that cannot be compared must exit 2, not {exit_code}: {err}"
        assert out == "", out
        assert err.startswith(f"cannot compare: {message}"), err
        assert err.count("\n") == 1 and err.endswith("\n"), err
        return

    assert exit_code == expected["exit_code"], (
        f"compare.py must exit {expected['exit_code']}, not {exit_code}:\n{out}{err}"
    )
    lines = out.splitlines()
    assert len(lines) == 2 * len(_helper_read(inputs["base"])), (
        f"one line for each scenario and metric:\n{out}"
    )
    by_name = {_helper_line_name(line): line for line in lines}
    verdicts = {name: line.split()[0] for name, line in by_name.items()}
    assert verdicts == (
        dict.fromkeys(by_name, "ok")
        | dict.fromkeys(expected["regressed"], "REGRESSION")
        | dict.fromkeys(expected["unresolved"], "UNRESOLVED")
    ), out
    for name, text in expected["shows"].items():
        assert text in by_name[name], by_name[name]


def _helper_recorded(
    entry: _CalibrationEntry,
) -> tuple[int, int, int, int, dict[str, dict[str, float]]]:
    """What --write-calibration records for a sample; a committed entry may carry more keys."""
    return entry["sample"], entry["run"], entry["attempt"], entry["job"], entry["changes"]


def test_every_calibration_sample_is_rebuilt_from_its_fixture(tmp_path: pathlib.Path) -> None:
    assert [(entry["sample"], entry["job"]) for entry in _CALIBRATION] == _CALIBRATION_JOBS, (
        "calibration.json must hold exactly the A/A samples whose fixtures the repository keeps"
    )
    rebuilt_path = tmp_path / "calibration.json"
    argv = ["--write-calibration", str(rebuilt_path)]
    for entry in _CALIBRATION:
        inputs = _helper_unpack(tmp_path, entry["job"])
        argv += [
            "--sample",
            str(entry["sample"]),
            str(entry["run"]),
            str(entry["attempt"]),
            str(entry["job"]),
            str(inputs["base"]),
            str(inputs["head"]),
        ]

    assert compare.main(argv) == 0

    rebuilt: list[_CalibrationEntry] = json.loads(rebuilt_path.read_text())["samples"]
    assert len(rebuilt) == len(_CALIBRATION), f"{len(rebuilt)} samples rebuilt"
    differ = [
        (entry["sample"], entry["job"])
        for entry, again in zip(_CALIBRATION, rebuilt, strict=True)
        if _helper_recorded(again) != _helper_recorded(entry)
    ]
    assert not differ, f"(sample, job) entries that their fixtures do not rebuild: {differ}"


def _helper_readme_table() -> list[list[str]]:
    """The cells of each line of the fixture README's table, its header line first."""
    return [
        [cell.strip() for cell in line.removeprefix("|").removesuffix("|").split("|")]
        for line in _FIXTURES_README.read_text().splitlines()
        if line.startswith("|")
    ]


def test_fixture_inventory_matches_the_readme(tmp_path: pathlib.Path) -> None:
    header, separator, *rows = _helper_readme_table()
    assert header == [
        "Job",
        "Sample",
        "Run, attempt",
        "Project",
        "Source",
        "`base.jsonl` sha256",
        "`head.jsonl` sha256",
    ], f"the columns of the table in {_FIXTURES_README}: {header}"
    assert separator == ["---"] * len(header), f"the table's second line: {separator}"
    short = [cells for cells in rows if len(cells) != len(header)]
    assert not short, f"rows without one cell for each of the {len(header)} columns: {short}"

    jobs = [cells[0] for cells in rows]
    repeated = sorted({job for job in jobs if jobs.count(job) > 1})
    assert not repeated, f"jobs with more than one row in {_FIXTURES_README}: {repeated}"
    directories = {path.parent.name for path in _FIXTURES.glob("*/*.jsonl.gz")}
    unlisted = sorted(directories - set(jobs))
    assert not unlisted, f"fixture directories with no row in {_FIXTURES_README}: {unlisted}"
    missing = sorted(set(jobs) - directories)
    assert not missing, f"rows of {_FIXTURES_README} whose job has no fixture directory: {missing}"

    read_by_id = [_ATTEMPT_1_JOB, _ATTEMPT_2_JOB, _SCALED_JOB, _RECORDED_JOB]
    absent = [job for job in read_by_id if str(job) not in directories or str(job) not in jobs]
    assert not absent, (
        f"jobs that the tests read by their ids, with no fixture directory or no row: {absent}"
    )

    samples = {str(entry["job"]): str(entry["sample"]) for entry in _CALIBRATION}
    wanted = dict[str, list[str]]()
    for job in jobs:
        inputs = _helper_unpack(tmp_path, int(job))
        wanted[job] = [
            samples.get(job, "—"),
            f"`{hashlib.sha256(inputs['base'].read_bytes()).hexdigest()}`",
            f"`{hashlib.sha256(inputs['head'].read_bytes()).hexdigest()}`",
        ]
    shown = {cells[0]: [cells[1], cells[5], cells[6]] for cells in rows}
    differ = {job: (shown[job], wanted[job]) for job in jobs if shown[job] != wanted[job]}
    assert not differ, (
        "rows whose Sample and sha256 cells are not the job's sample in calibration.json (or —) "
        f"and the sha256 values of its uncompressed files, as (cells, wanted): {differ}"
    )


def test_gate_compares_the_statistic_calibration_records(tmp_path: pathlib.Path) -> None:
    inputs = _helper_unpack(tmp_path, _SCALED_JOB)
    _helper_scale_cold_cpu(1.03, inputs)
    recorded_path = tmp_path / "calibration.json"
    # Sample 0 marks this scaled, non-A/A pair; its source is run 39422515292 attempt 3.
    sample = ["0", "39422515292", "3", str(_SCALED_JOB), str(inputs["base"]), str(inputs["head"])]
    assert compare.main(["--write-calibration", str(recorded_path), "--sample", *sample]) == 0
    recorded: list[_CalibrationEntry] = json.loads(recorded_path.read_text())["samples"]
    limits = json.loads(_THRESHOLD.read_text())
    base, head = _helper_read(inputs["base"]), _helper_read(inputs["head"])

    tested = dict[str, dict[str, float]]()
    for scenario in base:
        tested[scenario] = {}
        for metric, key in _METRICS:
            verdict = compare.judge(
                base[scenario][metric], head[scenario][metric], limits[scenario][key]
            )
            tested[scenario][key] = (verdict["ratio"] - 1) * 100

    assert [tested] == [entry["changes"] for entry in recorded], (
        "the gate must test the statistic that calibration.json records for each limit"
    )

    # The scaled cold CPU interval lies above 1, so only the limit decides.
    change = recorded[0]["changes"][_COLD]["cpu_pct"]
    cold_base, cold_head = base[_COLD]["cpu_s"], head[_COLD]["cpu_s"]
    assert compare.judge(cold_base, cold_head, change - 1e-6)["outcome"] is (
        compare.Outcome.REGRESSION
    ), f"a limit just under the recorded change of {change}% must report a regression"
    assert compare.judge(cold_base, cold_head, change + 1e-6)["outcome"] is (compare.Outcome.OK), (
        f"a limit just over the recorded change of {change}% must pass"
    )
