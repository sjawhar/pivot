"""Compare benchmark result files from run.py, scenario by scenario, and derive thresholds.

Usage: compare.py BASE.jsonl HEAD.jsonl --threshold-file benchmarks/threshold.json
       compare.py A1_BASE.jsonl A1_HEAD.jsonl [A2_BASE.jsonl A2_HEAD.jsonl ...] --derive-threshold
       compare.py --write-calibration benchmarks/calibration.json
                  --sample SAMPLE RUN ATTEMPT JOB BASE.jsonl HEAD.jsonl [--sample ...]
       compare.py --derive-threshold --calibration benchmarks/calibration.json

The threshold file gives each scenario its own limits, {"<scenario>": {"wall_pct": N,
"cpu_pct": N}}, because scenarios differ in noise: a warm no-op and a cold build do not vary
alike.

The gate tests one statistic, the median per-rep ratio head[i] / base[i], pairing the reps of the
two sides by their `rep` number. run.py interleaves base and head within each rep, so a pair
shares the machine's state, and a change of speed during the job moves both sides of a pair. The
change between the two sides' medians does not pair the reps: in a job whose times fall in two
groups, each median can sit at the edge of a group, where a difference of two reps can move it by
2% or more.

Comparison mode needs result files measured with run.py --reps 48 or more. The minimum of 48
is an engineering floor (the count CI runs), not a measured sufficient count.

The model-dependent nominal 95% interval uses the ordered ratios r[t] = head[t] / base[t].
With n ratios and theta = median(r), the sign score a[t] is 1 below theta, 0.5 at theta
(including ties at odd n), and 0 above theta. Centre it as d[t] = a[t] - fsum(a) / n.
The first eight orthonormal DCT-II terms are
L[j] = sqrt(2/n) * fsum(d[t] * cos(pi*j*(t+0.5)/n) for t in range(n)), j = 1..8.
Set omega = fsum(L[j]**2 for j in 1..8) / 8, h = 2.6 * sqrt(n*omega), and the integer
k = floor((n+1)/2 - h). The endpoints are sorted(r)[k-1] and sorted(r)[n-k]: observed
ratios, without interpolation. Since fsum(d[t]**2) <= n/4 and the terms are orthonormal,
omega <= n/32, h <= 0.46*n, and k >= 2 for n >= 48. Endpoints stay inside the sample.
No random generator is used; the same ordered input gives the same interval.

The planned validation in benchmarks/interval_validation.py tests stationary Gaussian and
Student-t AR(1) sequences, lag-one correlation -0.45 to 0.7, ARMA(1,1), a two-state Markov
regime, and an alternating order effect of 0.01, at 48, 49 and 96 reps. Coverage is conditional
on these generators, not a universal 95% claim. Trends, one-off level shifts, regimes lasting
a large part of the job and quantized ties are limitations, not validated models. The interval
depends on rep order. No stationarity test is added, and no claim is made that a job meets the
model assumptions. Replaying a recorded alarm with this interval is a sensitivity result, not
proof that the alarm was false.

With --threshold-file, an estimated interval gives one of three outcomes for each metric:
REGRESSION when theta > 1 + L/100 and low > 1, UNRESOLVED when theta > 1 + L/100 and
low <= 1, and ok when theta <= 1 + L/100, where L is that scenario's wall_pct or cpu_pct.
Exit 1 means at least one REGRESSION. Otherwise exit 0 means this rule declared no regression,
not evidence of no cost; UNRESOLVED alone exits 0, opens no weekly issue and holds no release.
Each printed interval states that it is model-dependent and its assumptions are not verified.

Exit 2 means the files cannot be compared: a file is missing or cannot be read, is not UTF-8,
or cannot be parsed (JSON nested too deeply, or an integer too long to read, included); a field
is missing or has the wrong JSON type; a timing is not a positive finite number or is too large
for a float; a limit, the percent change of the median per-rep ratio from 1 or a threshold
derived from it is not finite; a command failed; a scenario is on one side only or lacks a
limit; rep counts differ; a side's reps are not 0 to n-1 once each; or core counts differ,
including empty inputs with no core count. Comparison mode also refuses, in this order:
fewer than 48 paired reps; a per-rep ratio not representable as a positive finite float;
or zero sign variance (all ratios equal their median, or omega == 0). The reason names the
first failing scenario in sorted order and metric (wall_s before cpu_s). All file, effect and
limit checks precede interval checks. Every metric is judged before any verdict prints, so
refusals leave stdout empty and print one stderr line. CLI usage errors retain argparse's
usage-plus-error output and exit 2.

An A/A run measures the same build on both sides. With --derive-threshold, it prints a threshold
file: for each scenario and metric, three times the largest absolute change of the median per-rep
ratio (its percent from 1) of any A/A run that measured it, rounded up to a whole percent and at
least 2, so each limit is a limit on the statistic the gate tests. The A/A runs are either
result-file pairs or samples from a calibration file. Its `samples` must be a non-empty list that
names at least one scenario; otherwise it derives no limits and exits 2.

--write-calibration records each A/A run's changes of the median per-rep ratio, with the GitHub
Actions run, attempt and job that produced it, so the thresholds can be rebuilt after the
artifacts expire. A sample may also carry other keys, such as `source`, which says where its
result files came from; only `changes` is read.
"""

from __future__ import annotations

import argparse
import enum
import json
import math
import pathlib
import statistics
import sys
from typing import Literal, TypedDict, TypeGuard, cast

type _Metric = Literal["wall_s", "cpu_s"]
type _LimitKey = Literal["wall_pct", "cpu_pct"]

_METRICS: tuple[tuple[_Metric, _LimitKey], ...] = (("wall_s", "wall_pct"), ("cpu_s", "cpu_pct"))
_FLOOR_PCT = 2
_MIN_REPS = 48
_INTERVAL_TERMS = 8
_INTERVAL_CRITICAL = 2.6

# scenario -> limit key ("wall_pct" or "cpu_pct") -> percent change of median per-rep ratio from 1
type _Changes = dict[str, dict[str, float]]


class _Row(TypedDict):
    """The fields of a run.py result row that compare.py reads."""

    wall_s: float
    cpu_s: float
    cpu_count: int
    rep: int


class _Sample(TypedDict):
    """One A/A run's entry in calibration.json: the job that measured it, and its changes.

    Its changes are changes of the median per-rep ratio, the statistic the gate tests.
    """

    sample: int
    run: int
    attempt: int
    job: int
    changes: _Changes


class Outcome(enum.StrEnum):
    """The result of applying the effect limit and the estimated interval."""

    OK = "ok"
    REGRESSION = "REGRESSION"
    UNRESOLVED = "UNRESOLVED"


class Verdict(TypedDict):
    """The gate's decision on one scenario's metric, and the numbers it rests on."""

    outcome: Outcome
    ratio: float  # the median per-rep ratio head[i] / base[i]
    low: float  # the model-dependent nominal 95% interval of that median
    high: float


class _CannotCompareError(Exception):
    pass


class IntervalNotEstimatedError(_CannotCompareError):
    """The ordered ratios cannot supply an interval estimate."""


def _read_text(path: pathlib.Path) -> str:
    try:
        return path.read_text()
    except FileNotFoundError:
        raise _CannotCompareError(f"{path}: no such file") from None
    except OSError as error:
        raise _CannotCompareError(f"{path}: cannot read ({error.strerror})") from None
    except UnicodeDecodeError as error:
        raise _CannotCompareError(f"{path}: not UTF-8 text ({error})") from None


def _read_json(path: pathlib.Path) -> object:
    text = _read_text(path)
    try:
        return json.loads(text)
    except RecursionError:
        raise _CannotCompareError(f"{path}: JSON nested too deeply to read") from None
    except ValueError as error:  # a JSONDecodeError, or an integer with too many digits to read
        raise _CannotCompareError(f"{path}: not valid JSON ({error})") from None


def _field_int(raw: dict[str, object], name: str) -> int:
    value = raw[name]
    if type(value) is not int:
        raise TypeError(f"{name} must be an integer, got {value!r}")
    return value


def _field_number(raw: dict[str, object], name: str) -> float:
    value = raw[name]
    if type(value) not in (int, float):
        raise TypeError(f"{name} must be a number, got {value!r}")
    return float(value)  # pyright: ignore[reportArgumentType] - int or float, checked above


def _field_str(raw: dict[str, object], name: str) -> str:
    value = raw[name]
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, got {value!r}")
    return value


def _is_finite_number(value: object) -> TypeGuard[int | float]:
    """Whether a JSON value is an int or float, not a bool, that is finite as a float."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:  # an integer too large for a float
        return False


def _json_object(value: object, what: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise TypeError(f"{what} must be a JSON object, got {value!r}")
    return cast("dict[str, object]", value)


def _load(path: pathlib.Path) -> dict[str, list[_Row]]:
    lines = _read_text(path).splitlines()
    by_scenario = dict[str, list[_Row]]()
    for number, line in enumerate(lines, start=1):
        try:
            raw = _json_object(json.loads(line), "a result row")
            scenario = _field_str(raw, "scenario")
            exit_code = _field_int(raw, "exit_code")
            rep = _field_int(raw, "rep")
            row = _Row(
                wall_s=_field_number(raw, "wall_s"),
                cpu_s=_field_number(raw, "cpu_s"),
                cpu_count=_field_int(raw, "cpu_count"),
                rep=rep,
            )
        except RecursionError:
            raise _CannotCompareError(f"{path}:{number}: JSON nested too deeply to read") from None
        except (json.JSONDecodeError, KeyError, TypeError, ValueError, OverflowError) as error:
            raise _CannotCompareError(f"{path}:{number}: not a result row ({error!r})") from None
        if exit_code != 0:
            raise _CannotCompareError(f"{path}: {scenario} rep {rep} exited with code {exit_code}")
        for metric, _ in _METRICS:
            if not (math.isfinite(row[metric]) and row[metric] > 0):
                raise _CannotCompareError(
                    f"{path}:{number}: {metric} must be a positive finite number, got {row[metric]!r}"
                )
        by_scenario.setdefault(scenario, []).append(row)
    return by_scenario


def _by_rep(path: pathlib.Path, scenario: str, rows: list[_Row]) -> list[_Row]:
    """Return the rows in rep order; reps must be exactly 0 .. n-1, each once."""
    ordered = sorted(rows, key=lambda row: row["rep"])
    reps = [row["rep"] for row in ordered]
    if reps != list(range(len(rows))):
        raise _CannotCompareError(
            f"{path}: {scenario} reps must be 0 to {len(rows) - 1} once each, got {reps}"
        )
    return ordered


def _paired(
    base_path: pathlib.Path, head_path: pathlib.Path
) -> dict[str, dict[_Metric, tuple[list[float], list[float]]]]:
    """Return scenario -> metric -> (base values, head values), paired by the `rep` field."""
    base = _load(base_path)
    head = _load(head_path)
    if one_side := sorted(set(base) ^ set(head)):
        raise _CannotCompareError(f"scenarios on one side only: {', '.join(one_side)}")
    cores = {row["cpu_count"] for rows in (*base.values(), *head.values()) for row in rows}
    if len(cores) != 1:
        raise _CannotCompareError(f"results come from machines with core counts {sorted(cores)}")
    if unequal := [s for s in sorted(base) if len(base[s]) != len(head[s])]:
        raise _CannotCompareError(f"base and head rep counts differ for {', '.join(unequal)}")
    paired = dict[str, dict[_Metric, tuple[list[float], list[float]]]]()
    for scenario in sorted(base):
        base_rows = _by_rep(base_path, scenario, base[scenario])
        head_rows = _by_rep(head_path, scenario, head[scenario])
        paired[scenario] = {
            metric: ([row[metric] for row in base_rows], [row[metric] for row in head_rows])
            for metric, _ in _METRICS
        }
    return paired


def _ratios(base: list[float], head: list[float]) -> list[float]:
    """The per-rep ratios head[i] / base[i] of two sides in rep order."""
    return [h / b for b, h in zip(base, head, strict=True)]


def median_ratio(base: list[float], head: list[float]) -> float:
    """The median per-rep ratio head[i] / base[i]: the one statistic of the gate."""
    return statistics.median(_ratios(base, head))


def ratio_interval(base: list[float], head: list[float]) -> tuple[float, float]:
    """Estimate the median ratio's model-dependent interval, or explain nonestimability."""
    n = len(base)
    if n < _MIN_REPS:
        raise IntervalNotEstimatedError(
            f"{n} paired reps, fewer than the {_MIN_REPS} the interval needs"
        )
    ratios = _ratios(base, head)
    for rep, ratio in enumerate(ratios):
        if not (math.isfinite(ratio) and ratio > 0):
            raise IntervalNotEstimatedError(
                f"rep {rep} ratio is not a positive finite number, "
                + "so the interval cannot be estimated"
            )
    theta = statistics.median(ratios)
    zero_variance = (
        f"the sign variance of the {n} paired ratios is zero, "
        + "so the interval cannot be estimated"
    )
    if all(ratio == theta for ratio in ratios):
        raise IntervalNotEstimatedError(zero_variance)
    scores = [1.0 if ratio < theta else 0.5 if ratio == theta else 0.0 for ratio in ratios]
    centre = math.fsum(scores) / n
    deviations = [score - centre for score in scores]
    scale = math.sqrt(2 / n)
    terms = (
        scale
        * math.fsum(
            deviation * math.cos(math.pi * j * (rep + 0.5) / n)
            for rep, deviation in enumerate(deviations)
        )
        for j in range(1, _INTERVAL_TERMS + 1)
    )
    omega = math.fsum(term**2 for term in terms) / _INTERVAL_TERMS
    if omega == 0:
        raise IntervalNotEstimatedError(zero_variance)
    h = _INTERVAL_CRITICAL * math.sqrt(n * omega)
    k = math.floor((n + 1) / 2 - h)
    ordered = sorted(ratios)
    return ordered[k - 1], ordered[n - k]


def judge(base: list[float], head: list[float], limit_pct: float) -> Verdict:
    """Apply the strict effect limit and interval lower bound to one scenario metric."""
    ratio = median_ratio(base, head)
    low, high = ratio_interval(base, head)
    outcome = Outcome.OK
    if ratio > 1 + limit_pct / 100:
        outcome = Outcome.REGRESSION if low > 1 else Outcome.UNRESOLVED
    return Verdict(outcome=outcome, ratio=ratio, low=low, high=high)


def _changes(paired: dict[str, dict[_Metric, tuple[list[float], list[float]]]]) -> _Changes:
    """Each scenario's change of the median per-rep ratio from 1, in percent.

    A change that is not finite cannot be compared.
    """
    changes = dict[str, dict[str, float]]()
    for scenario, by_metric in paired.items():
        changes[scenario] = {}
        for metric, key in _METRICS:
            base_values, head_values = by_metric[metric]
            ratio = median_ratio(base_values, head_values)
            change = (ratio - 1) * 100
            if not math.isfinite(change):
                raise _CannotCompareError(
                    f"{scenario} {metric}: the change of the median per-rep ratio {ratio!r} "
                    + "from 1 is not a finite percent"
                )
            changes[scenario][key] = change
    return changes


def _derive_threshold(samples: list[_Changes]) -> dict[str, dict[str, int]]:
    largest = dict[str, dict[str, float]]()
    for changes in samples:
        for scenario, by_key in changes.items():
            seen = largest.setdefault(scenario, {key: 0.0 for _, key in _METRICS})
            for _, key in _METRICS:
                seen[key] = max(seen[key], abs(by_key[key]))
    if not largest:
        raise _CannotCompareError("the A/A runs measured no scenario, so they derive no limits")
    thresholds = dict[str, dict[str, int]]()
    for scenario, by_key in sorted(largest.items()):
        thresholds[scenario] = {}
        for key, spread in by_key.items():
            limit = round(3 * spread, 6)
            if not math.isfinite(limit):
                raise _CannotCompareError(
                    f"{scenario} {key}: an A/A change of {spread!r}% is too large for a threshold"
                )
            thresholds[scenario][key] = max(_FLOOR_PCT, math.ceil(limit))
    return thresholds


def _calibration_change(by_key: dict[str, object], key: str) -> float:
    value = by_key[key]
    if not _is_finite_number(value):
        raise ValueError(f"{key} must be a finite number, got {value!r}")
    return float(value)


def _read_calibration(path: pathlib.Path) -> list[_Changes]:
    raw = _read_json(path)
    try:
        samples = _json_object(raw, "a calibration file")["samples"]
        # An empty list derives no limits, so it is as unreadable as a missing one.
        if not isinstance(samples, list) or not samples:
            raise TypeError(f"samples must be a non-empty list, got {samples!r}")
        return [
            {
                scenario: {
                    key: _calibration_change(_json_object(by_key, scenario), key)
                    for _, key in _METRICS
                }
                for scenario, by_key in _json_object(
                    _json_object(sample, "a sample")["changes"], "changes"
                ).items()
            }
            for sample in cast("list[object]", samples)
        ]
    except (KeyError, TypeError, ValueError) as error:
        raise _CannotCompareError(f"{path}: not a calibration file ({error!r})") from None


def _read_limits(path: pathlib.Path, scenarios: list[str]) -> dict[str, dict[str, float]]:
    raw = _read_json(path)
    if not isinstance(raw, dict):
        raise _CannotCompareError(f"{path}: not a threshold file")
    limits = dict[str, dict[str, float]]()
    missing = list[str]()
    for scenario in scenarios:
        by_key = raw.get(scenario)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType] - JSON object
        if not isinstance(by_key, dict):
            missing += [f"{scenario} {key}" for _, key in _METRICS]
            continue
        limits[scenario] = {}
        for _, key in _METRICS:
            value = by_key.get(key)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType] - JSON object
            if value is None:
                missing.append(f"{scenario} {key}")
            elif not _is_finite_number(value):  # pyright: ignore[reportUnknownArgumentType] - JSON object
                raise _CannotCompareError(
                    f"{path}: {scenario} {key} is not a finite number: {value!r}"
                )
            else:
                limits[scenario][key] = value
    if missing:
        raise _CannotCompareError(f"no threshold for {', '.join(missing)}")
    return limits


def _calibration_samples(parser: argparse.ArgumentParser, specs: list[list[str]]) -> list[_Sample]:
    samples = list[_Sample]()
    for sample, run, attempt, job, base, head in specs:
        try:
            sample_id, run_id, attempt_id, job_id = (int(v) for v in (sample, run, attempt, job))
        except ValueError:
            parser.error(
                f"--sample needs integer SAMPLE RUN ATTEMPT JOB, got {sample} {run} {attempt} {job}"
            )
        changes = _changes(_paired(pathlib.Path(base), pathlib.Path(head)))
        samples.append(
            _Sample(sample=sample_id, run=run_id, attempt=attempt_id, job=job_id, changes=changes)
        )
    return samples


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("result_files", nargs="*", type=pathlib.Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--threshold-file", type=pathlib.Path)
    mode.add_argument("--derive-threshold", action="store_true")
    mode.add_argument("--write-calibration", type=pathlib.Path)
    parser.add_argument("--calibration", type=pathlib.Path)
    parser.add_argument(
        "--sample",
        nargs=6,
        action="append",
        default=[],
        metavar=("SAMPLE", "RUN", "ATTEMPT", "JOB", "BASE", "HEAD"),
    )
    args = parser.parse_args(argv)
    result_files: list[pathlib.Path] = args.result_files
    calibration: pathlib.Path | None = args.calibration
    sample_specs: list[list[str]] = args.sample
    if args.write_calibration:
        if result_files or calibration or not sample_specs:
            parser.error("--write-calibration takes only --sample arguments")
    elif sample_specs:
        parser.error("--sample is only for --write-calibration")
    elif calibration:
        if not args.derive_threshold or result_files:
            parser.error("--calibration is only for --derive-threshold, without result files")
    elif len(result_files) < 2 or len(result_files) % 2:
        parser.error("result files must be BASE HEAD pairs")
    elif args.threshold_file and len(result_files) != 2:
        parser.error("--threshold-file accepts exactly one BASE HEAD pair")

    try:
        if args.write_calibration:
            samples = _calibration_samples(parser, sample_specs)
            text = json.dumps({"samples": samples}, indent=2, sort_keys=True) + "\n"
            args.write_calibration.write_text(text)
            return 0
        if args.derive_threshold:
            if calibration:
                samples = _read_calibration(calibration)
            else:
                samples = [
                    _changes(_paired(base, head))
                    for base, head in zip(result_files[::2], result_files[1::2], strict=True)
                ]
            print(json.dumps(_derive_threshold(samples), indent=2, sort_keys=True))
            return 0
        paired = _paired(result_files[0], result_files[1])
        # Refuses a median per-rep ratio whose percent change is not finite (exit 2) before any
        # line prints.
        _changes(paired)
        limits = _read_limits(args.threshold_file, list(paired))
        verdicts = dict[str, dict[_Metric, Verdict]]()
        for scenario, by_metric in paired.items():
            verdicts[scenario] = {}
            for metric, key in _METRICS:
                base_values, head_values = by_metric[metric]
                try:
                    verdicts[scenario][metric] = judge(
                        base_values, head_values, limits[scenario][key]
                    )
                except IntervalNotEstimatedError as error:
                    raise _CannotCompareError(f"{scenario} {metric}: {error}") from None
    except _CannotCompareError as error:
        # One line, whatever a path or a scenario name holds.
        print(f"cannot compare: {error}".replace("\n", "\\n"), file=sys.stderr)
        return 2

    regressed = False
    for scenario, by_metric in paired.items():
        for metric, key in _METRICS:
            base_values, head_values = by_metric[metric]
            base, head = statistics.median(base_values), statistics.median(head_values)
            limit = limits[scenario][key]
            verdict = verdicts[scenario][metric]
            change = (verdict["ratio"] - 1) * 100
            outcome = verdict["outcome"]
            if outcome is Outcome.REGRESSION:
                regressed = True
            print(
                f"{outcome:10} {scenario} {metric}: base {base:.3f} head {head:.3f} "
                + f"(median per-rep ratio {change:+.1f}%, limit +{limit}%; "
                + "model-dependent nominal 95% CI "
                + f"{(verdict['low'] - 1) * 100:+.1f}% to {(verdict['high'] - 1) * 100:+.1f}%; "
                + "model assumptions are not verified)"
            )
    return 1 if regressed else 0


if __name__ == "__main__":
    sys.exit(main())
