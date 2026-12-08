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
two sides by their `rep` number. run.py runs base and head one after the other within each rep.
The two runs of a pair are close in time but not simultaneous, so they can encounter different
machine states. A change of speed that lasts across both runs can affect both sides of a pair. The
change between the two sides' medians does not pair the reps: in a job whose times fall in two
groups, each median can sit at the edge of a group, where a difference of two reps can move it by
2% or more.

Comparison mode needs result files measured with run.py --reps 48 or more. The minimum of 48
is an engineering floor (the count CI runs), not a measured sufficient count.

The model-dependent nominal 95% interval is IS6 null-sign-score inversion. For ordered
ratios r[t] = head[t]/base[t], let n be their count and theta = statistics.median(r).
For j = 1..6, form C[j,t] = cos(pi*j*(t+0.5)/n), then explicitly centre each cosine row:
w[j,t] = C[j,t] - fsum(C[j,:])/n. Group equal ratios in increasing ratio order, keeping
rep indices increasing inside each group. At group i with value v[i], let
W[j,i] = fsum(w[j,t] for t in group i). Start projection prefixes B[j] = 0 and count A = 0.

At each observed knot v[i], use H[j] = fsum((B[j], 0.5*W[j,i])) and
a = A + 0.5*len(group i). Thus scores are 1 below the knot, 0.5 at it, and 0 above it.
Set D = (2/6)*fsum(H[j]*H[j] for j = 1..6) and T = abs(a-n/2)/sqrt(D).
For D == 0, T is zero when its numerator is zero, otherwise positive infinity.
Then update B[j] = fsum((B[j], W[j,i])) and A += len(group i). For the open gap to
the next knot, use the same statistic with B in place of H and A in place of a.
The projected variance omega(theta) is D/n at theta's knot, or at its containing gap
when theta is unobserved. Refuse when that variance is exactly zero, without a tolerance.

Inspect every knot and gap, including after rejections: the accepted set can be disconnected.
Accept T <= 3.50, including each accepted knot as a singleton and the closure
[v[i], v[i+1]] of each accepted gap. Also include the central observed interval
[sorted(r)[(n-1)//2], sorted(r)[n//2]]. Return the closed hull of all these sets.
Both endpoints are observed ratios; there is no interpolation or extrapolation. Their
one-based ranks lie in 1..n and can be asymmetric. There is no single symmetric rank k.
The prefix fsum order above fixes the floating-point arithmetic. No random generator is used.
The same ordered input gives the same interval, and changing rep order can change it.

The variance estimator adapts sections 2-4 of Yixiao Sun, "Heteroscedasticity and Autocorrelation
Robust F Test Using Orthonormal Series Variance Estimator", March 11, 2012,
https://econweb.ucsd.edu/~yisun/hotelling_2012.pdf. It draws especially on the null-score
construction in section 4, equation (3). The sign-score inversion and finite-sample
hull are adaptations, not a finite-sample theorem from that paper. The critical value 3.50
is development-calibrated, not a Student-t quantile.

The locked validation in benchmarks/interval_validation.py tests log-ratio sequences.
For its coverage claim, the Gaussian AR(1) cells use coefficients -0.45, 0, 0.3 and 0.7.
Each starts in its stationary distribution.
An AR(1) process with AR coefficient 0.5 is driven by Student-t innovations with
3 degrees of freedom. A Gaussian ARMA(1,1) process has AR coefficient 0.7 and MA coefficient
0.3. These two start at 0 and discard 200 steps before the kept reps. The validation also tests
a noisy two-state Markov regime, an alternating order effect of 0.01 and a three-state Markov
regime. The protocol's counts are 48, 49 and 96 reps. Any coverage claim is conditional on the
generators and counts that pass that validation, not universal 95% coverage. The sign-score
process needs a suitable weighted central limit approximation under short dependence; the
paper does not prove that approximation for these 48-rep binary sign processes. Trends,
one-off level shifts, regimes lasting a large part of the job, stronger order effects and
quantized ties are limitations. No stationarity test is added, and no claim is made that a
job meets the model assumptions. Recorded replays are sensitivity results, not proof that
an alarm was false.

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
or zero sign variance (all ratios equal their median, or omega(theta) == 0). The reason names the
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
import decimal
import enum
import functools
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
_INTERVAL_TERMS = 6
_INTERVAL_CRITICAL = 3.5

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


@functools.cache
def _interval_weights(n: int) -> tuple[tuple[float, ...], ...]:
    """Cache explicitly centred cosine weights by rep count, indexed by rep then term."""
    rows = list[list[float]]()
    for j in range(1, _INTERVAL_TERMS + 1):
        row = [math.cos(math.pi * j * (rep + 0.5) / n) for rep in range(n)]
        centre = math.fsum(row) / n
        rows.append([value - centre for value in row])
    return tuple(tuple(row[rep] for row in rows) for rep in range(n))


def _interval_statistic(projection: list[float], count: float, n: int) -> tuple[float, float]:
    """Return the null-sign-score statistic and its projected variance times n."""
    variance = (2 / _INTERVAL_TERMS) * math.fsum(value * value for value in projection)
    numerator = abs(count - n / 2)
    if variance == 0:
        return (0.0 if numerator == 0 else math.inf), variance
    return numerator / math.sqrt(variance), variance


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
    ordered_indices = sorted(range(n), key=ratios.__getitem__)
    ordered = [ratios[rep] for rep in ordered_indices]
    groups = list[list[int]]()
    for rep in ordered_indices:
        if groups and ratios[groups[-1][0]] == ratios[rep]:
            groups[-1].append(rep)
        else:
            groups.append([rep])
    weights = _interval_weights(n)
    prefix = [0.0] * _INTERVAL_TERMS
    count = 0.0
    median_variance = 0.0
    low, high = ordered[(n - 1) // 2], ordered[n // 2]
    for i, group in enumerate(groups):
        value = ratios[group[0]]
        total = (
            weights[group[0]]
            if len(group) == 1
            else tuple(math.fsum(weights[rep][j] for rep in group) for j in range(_INTERVAL_TERMS))
        )
        knot = [math.fsum((b, 0.5 * w)) for b, w in zip(prefix, total, strict=True)]
        statistic, variance = _interval_statistic(knot, count + 0.5 * len(group), n)
        if theta == value:
            median_variance = variance
        if statistic <= _INTERVAL_CRITICAL:
            low, high = min(low, value), max(high, value)
        prefix = [math.fsum((b, w)) for b, w in zip(prefix, total, strict=True)]
        count += len(group)
        if i + 1 < len(groups):
            next_value = ratios[groups[i + 1][0]]
            statistic, variance = _interval_statistic(prefix, count, n)
            if value < theta < next_value:
                median_variance = variance
            if statistic <= _INTERVAL_CRITICAL:
                low, high = min(low, value), max(high, next_value)
    if median_variance / n == 0:
        raise IntervalNotEstimatedError(zero_variance)
    return low, high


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


def _endpoint_text(ratio: float) -> str:
    """The percent change of an interval endpoint ratio from 1, as `main` prints it.

    The float percent of a finite ratio above about 1.8e306 overflows to infinity, so that
    percent is computed exactly in decimal instead.
    """
    change = (ratio - 1) * 100
    if math.isfinite(change):
        return f"{change:+.1f}"
    with decimal.localcontext(prec=decimal.MAX_PREC):
        return f"{(decimal.Decimal(ratio) - 1) * 100:+.1f}"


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
                + f"{_endpoint_text(verdict['low'])}% to {_endpoint_text(verdict['high'])}%; "
                + "model assumptions are not verified)"
            )
    return 1 if regressed else 0


if __name__ == "__main__":
    sys.exit(main())
