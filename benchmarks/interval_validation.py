from __future__ import annotations

import contextlib
import enum
import hashlib
import io
import json
import math
import pathlib
import platform
import random
import re
import sys
import tempfile
from typing import NotRequired, TypedDict, cast

import compare

_SERIES = 10_000
_DEVELOPMENT_SERIES = 10_000
_DEVELOPMENT_SOURCE = "interval_development.json"
_DEVELOPMENT_SHA256 = "d337d8255d39d204fa9721f706f11c9547df83cd3a961e08b5562bcb5f636c84"
_SELECTION_SHA256 = "94a1fba010d4f2f6b369a08bcd84fd15adef1733521519785d9a521e9bfaaedf"
_LIMIT_PCT = 2
_SHIFTS = (1.03, 1.08)


class _Generator(enum.StrEnum):
    G1 = "G1"
    G2 = "G2"
    G3 = "G3"
    G4 = "G4"
    G5 = "G5"
    G6 = "G6"
    G7 = "G7"
    G8 = "G8"
    G9 = "G9"


class _Metric(enum.StrEnum):
    WALL = "wall_s"
    CPU = "cpu_s"


class _Parameters(TypedDict):
    s: NotRequired[float]
    phi: NotRequired[float]
    order_effect: NotRequired[float]
    q: NotRequired[int]


class _Cell(TypedDict):
    generator: _Generator
    parameters: _Parameters
    n: int


type _Pair = tuple[list[float], list[float]]


class _Bound(TypedDict):
    minimum: float
    observed: float
    passed: bool


class _Coverage(TypedDict):
    denominator: int
    estimable_denominator: int
    covered: int
    coverage: float
    lower_end_exclusions: int
    upper_end_exclusions: int
    nonestimable: int
    nonestimable_reasons: dict[str, int]
    conditional_coverage: NotRequired[float | None]
    coverage_bound: _Bound | None
    estimability_passed: bool | None
    passed: bool


class _Power(TypedDict):
    multiplier: float
    limit_pct: int
    denominator: int
    detected: int
    power: float
    nonestimable: int
    nonestimable_reasons: dict[str, int]
    development_detections: int
    development_denominator: int
    development_p: float
    development_bound: _Bound
    absolute_floor: _Bound | None
    required_detections: int
    required_detections_passed: bool
    passed: bool


class _MetricResult(TypedDict):
    cell: int
    metric: _Metric
    generator: _Generator
    parameters: _Parameters
    n: int
    seed: int
    purpose: str
    coverage: _Coverage | None
    power: list[_Power]
    passed: bool


class _DevelopmentPower(TypedDict):
    candidate: str
    cell: int
    metric: str
    multiplier: float
    detected: int


class _Development(TypedDict):
    power: list[_DevelopmentPower]


class _PowerRequirement(TypedDict):
    cell: int
    metric: _Metric
    multiplier: float
    development_detections: int
    development_denominator: int
    development_p: float
    development_bound: float
    absolute_floor: float | None
    required_detections: int


type _PowerKey = tuple[int, _Metric, float]


class _Provenance(TypedDict):
    run_label: str
    script_sha256: str
    compare_sha256: str
    development_source: str
    development_source_sha256: str | None
    development_source_expected_sha256: str
    frozen_selection_sha256: str
    python_version: str


class _BoundaryResult(TypedDict):
    cell: int
    metric: _Metric
    n: int
    expected_reason: str
    observed_reason: str | None
    raised_interval_not_estimated: bool
    passed: bool


class _RunRow(TypedDict):
    scenario: str
    variant: str
    rep: int
    wall_s: float
    cpu_s: float
    exit_code: int
    cpu_count: int
    ran: int
    cached: int
    load1: float
    leftover_procs: int


class _CliMetricResult(TypedDict):
    metric: _Metric
    median_ratio: float
    expected_low_pct: str | None
    expected_high_pct: str | None
    printed_low_pct: str | None
    printed_high_pct: str | None
    qualification_present: bool
    assumptions_unverified_statement_present: bool
    expected_regression: bool | None
    interval_not_estimated_reason: str | None
    passed: bool


class _CliResult(TypedDict):
    cell: int
    exit_status: int
    expected_exit_status: int | None
    stdout: str
    stderr: str
    metrics: list[_CliMetricResult]
    passed: bool


def _cells() -> tuple[_Cell, ...]:
    return (
        _Cell(generator=_Generator.G1, parameters=_Parameters(phi=0.0, s=0.02), n=48),
        _Cell(generator=_Generator.G1, parameters=_Parameters(phi=0.3, s=0.02), n=48),
        _Cell(generator=_Generator.G2, parameters=_Parameters(s=0.02), n=48),
        _Cell(generator=_Generator.G1, parameters=_Parameters(phi=0.7, s=0.02), n=48),
        _Cell(
            generator=_Generator.G1,
            parameters=_Parameters(phi=0.7, s=0.02, order_effect=0.01),
            n=48,
        ),
        _Cell(generator=_Generator.G3, parameters=_Parameters(s=0.02), n=48),
        _Cell(generator=_Generator.G4, parameters=_Parameters(), n=48),
        _Cell(generator=_Generator.G1, parameters=_Parameters(phi=-0.45, s=0.02), n=48),
        _Cell(generator=_Generator.G1, parameters=_Parameters(phi=0.7, s=0.02), n=49),
        _Cell(generator=_Generator.G1, parameters=_Parameters(phi=0.7, s=0.02), n=96),
        _Cell(generator=_Generator.G1, parameters=_Parameters(phi=0.85, s=0.02), n=48),
        _Cell(generator=_Generator.G5, parameters=_Parameters(q=8), n=48),
        _Cell(generator=_Generator.G5, parameters=_Parameters(q=20), n=48),
        _Cell(generator=_Generator.G6, parameters=_Parameters(), n=48),
        _Cell(generator=_Generator.G7, parameters=_Parameters(), n=48),
        _Cell(generator=_Generator.G8, parameters=_Parameters(phi=0.3, s=0.02), n=48),
        _Cell(
            generator=_Generator.G1,
            parameters=_Parameters(phi=0.7, s=0.02, order_effect=0.02),
            n=48,
        ),
        _Cell(generator=_Generator.G1, parameters=_Parameters(phi=0.0, s=0.01), n=48),
        _Cell(generator=_Generator.G1, parameters=_Parameters(phi=0.0, s=0.03), n=48),
        _Cell(generator=_Generator.G1, parameters=_Parameters(phi=0.0, s=0.05), n=48),
        _Cell(generator=_Generator.G1, parameters=_Parameters(phi=0.7, s=0.01), n=48),
        _Cell(generator=_Generator.G1, parameters=_Parameters(phi=0.7, s=0.03), n=48),
        _Cell(generator=_Generator.G1, parameters=_Parameters(phi=0.7, s=0.05), n=48),
        _Cell(generator=_Generator.G9, parameters=_Parameters(), n=48),
    )


def _g1(rng: random.Random, n: int, s: float, phi: float) -> list[float]:
    x = [rng.gauss(0, s)]
    scale = s * math.sqrt(1 - phi**2)
    for _ in range(1, n):
        e = rng.gauss(0, scale)
        x.append(phi * x[-1] + e)
    return x


def _g2(rng: random.Random, n: int, s: float) -> list[float]:
    x = list[float]()
    y = 0.0
    for step in range(200 + n):
        z = rng.gauss(0, 1)
        v = rng.gammavariate(1.5, 2)
        e = z / math.sqrt(v / 3) / math.sqrt(3)
        y = 0.5 * y + s * math.sqrt(1 - 0.5**2) * e
        if step >= 200:
            x.append(y)
    return x


def _g3(rng: random.Random, n: int, s: float) -> list[float]:
    x = list[float]()
    y = 0.0
    e_prev = 0.0
    scale = math.sqrt((1 + 0.3**2 + 2 * 0.7 * 0.3) / (1 - 0.7**2))
    for step in range(200 + n):
        e = rng.gauss(0, 1)
        y = 0.7 * y + e + 0.3 * e_prev
        e_prev = e
        if step >= 200:
            x.append(s * y / scale)
    return x


def _g4(rng: random.Random, n: int) -> list[float]:
    states = [0.03 * rng.choice((-1, 1))]
    for _ in range(1, n):
        u = rng.random()
        states.append(-states[-1] if u >= 0.85 else states[-1])
    noises = [rng.gauss(0, 0.02) for _ in range(n)]
    return [state + noise for state, noise in zip(states, noises, strict=True)]


def _g5(rng: random.Random, n: int, q: int) -> list[float]:
    phase = rng.randrange(q)
    levels = [0.03 * rng.choice((-1, 1)) for _ in range(math.ceil((n + phase) / q))]
    noises = [rng.gauss(0, 0.02) for _ in range(n)]
    return [levels[(t + phase) // q] + noises[t] for t in range(n)]


def _g6(rng: random.Random, n: int) -> list[float]:
    v = rng.choice((-1, 1))
    noises = [rng.gauss(0, 0.02) for _ in range(n)]
    return [v * 0.0015 * (t - (n - 1) / 2) + noises[t] for t in range(n)]


def _g7(rng: random.Random, n: int) -> list[float]:
    v = rng.choice((-1, 1))
    noises = [rng.gauss(0, 0.02) for _ in range(n)]
    return [v * (-0.03 if t < n // 2 else 0.03) + noises[t] for t in range(n)]


def _g8(rng: random.Random, n: int) -> _Pair:
    b = [0.8 * math.exp(rng.gauss(0, 0.02)) for _ in range(n)]
    x = _g1(rng, n, 0.02, 0.3)
    base = [round(value, 2) for value in b]
    head = [round(value * math.exp(log_ratio), 2) for value, log_ratio in zip(b, x, strict=True)]
    return base, head


def _g9(rng: random.Random, n: int) -> list[float]:
    levels = (-0.035, 0.0, 0.035)
    states = [rng.randrange(3)]
    for _ in range(1, n):
        state = states[-1]
        u = rng.random()
        if u >= 0.85:
            other_states = tuple(index for index in range(3) if index != state)
            state = rng.choice(other_states)
        states.append(state)
    noises = [rng.gauss(0, 0.02) for _ in range(n)]
    return [levels[state] + noise for state, noise in zip(states, noises, strict=True)]


def _generate(cell: _Cell, rng: random.Random) -> _Pair:
    n = cell["n"]
    parameters = cell["parameters"]
    match cell["generator"]:
        case _Generator.G1:
            assert "s" in parameters and "phi" in parameters
            x = _g1(rng, n, parameters["s"], parameters["phi"])
            if "order_effect" in parameters:
                a = parameters["order_effect"]
                x = [value + a if t % 2 == 0 else value - a for t, value in enumerate(x)]
        case _Generator.G2:
            assert "s" in parameters
            x = _g2(rng, n, parameters["s"])
        case _Generator.G3:
            assert "s" in parameters
            x = _g3(rng, n, parameters["s"])
        case _Generator.G4:
            x = _g4(rng, n)
        case _Generator.G5:
            assert "q" in parameters
            x = _g5(rng, n, parameters["q"])
        case _Generator.G6:
            x = _g6(rng, n)
        case _Generator.G7:
            x = _g7(rng, n)
        case _Generator.G8:
            return _g8(rng, n)
        case _Generator.G9:
            x = _g9(rng, n)
    return [1.0] * n, [math.exp(value) for value in x]


def _coverage(
    cell: _Cell,
    rng: random.Random,
    *,
    claimed: bool,
) -> tuple[_Coverage, _Pair]:
    covered = 0
    lower_end_exclusions = 0
    upper_end_exclusions = 0
    nonestimable = 0
    reasons = dict[str, int]()
    first: _Pair | None = None
    for series in range(_SERIES):
        base, head = _generate(cell, rng)
        if series == 0:
            first = base, head
        try:
            low, high = compare.ratio_interval(base, head)
        except compare.IntervalNotEstimatedError as error:
            nonestimable += 1
            reason = str(error)
            reasons[reason] = reasons[reason] + 1 if reason in reasons else 1
            continue
        covered += int(low <= 1 <= high)
        lower_end_exclusions += int(low > 1)
        upper_end_exclusions += int(high < 1)
    estimable = _SERIES - nonestimable
    rate = covered / _SERIES
    result = _Coverage(
        denominator=_SERIES,
        estimable_denominator=estimable,
        covered=covered,
        coverage=rate,
        lower_end_exclusions=lower_end_exclusions,
        upper_end_exclusions=upper_end_exclusions,
        nonestimable=nonestimable,
        nonestimable_reasons=reasons,
        coverage_bound=(
            _Bound(minimum=0.944, observed=rate, passed=covered >= 9_440) if claimed else None
        ),
        estimability_passed=nonestimable == 0 if claimed else None,
        passed=not claimed or (covered >= 9_440 and nonestimable == 0),
    )
    if not claimed:
        result["conditional_coverage"] = covered / estimable if estimable else None
    assert first is not None
    return result, first


def _development_counts(development: _Development) -> dict[_PowerKey, int]:
    counts = dict[_PowerKey, int]()
    for row in development["power"]:
        if row["candidate"] == "IS6":
            key = row["cell"], _Metric(row["metric"]), row["multiplier"]
            counts[key] = row["detected"]
    return counts


def _power_requirements(counts: dict[_PowerKey, int]) -> dict[_PowerKey, _PowerRequirement]:
    requirements = dict[_PowerKey, _PowerRequirement]()
    for number in range(18, 24):
        for metric in _Metric:
            for multiplier in _SHIFTS:
                key = number, metric, multiplier
                h_dev = counts[key]
                p = (h_dev + 0.5) / (_DEVELOPMENT_SERIES + 1)
                minimum = max(
                    0.0,
                    p - 3 * math.sqrt(p * (1 - p) * (1 / _DEVELOPMENT_SERIES + 1 / _SERIES)),
                )
                floor = None
                if number in (18, 19) and multiplier == 1.03:
                    floor = 0.90
                if number == 23 and multiplier == 1.08:
                    floor = 0.85
                required = math.ceil(_SERIES * max(minimum, floor if floor is not None else 0.0))
                requirements[key] = _PowerRequirement(
                    cell=number,
                    metric=metric,
                    multiplier=multiplier,
                    development_detections=h_dev,
                    development_denominator=_DEVELOPMENT_SERIES,
                    development_p=p,
                    development_bound=minimum,
                    absolute_floor=floor,
                    required_detections=required,
                )
    return requirements


def _power(
    number: int,
    cell: _Cell,
    metric: _Metric,
    rng: random.Random,
    requirements: dict[_PowerKey, _PowerRequirement],
) -> list[_Power]:
    detections = [0, 0]
    nonestimable = [0, 0]
    reasons = [dict[str, int](), dict[str, int]()]
    for _ in range(_SERIES):
        base, residual_head = _generate(cell, rng)
        for index, multiplier in enumerate(_SHIFTS):
            head = [value * multiplier for value in residual_head]
            try:
                verdict = compare.judge(base, head, _LIMIT_PCT)
            except compare.IntervalNotEstimatedError as error:
                nonestimable[index] += 1
                reason = str(error)
                counts = reasons[index]
                counts[reason] = counts[reason] + 1 if reason in counts else 1
                continue
            detections[index] += int(verdict["outcome"] == compare.Outcome.REGRESSION)
    results = list[_Power]()
    for index, multiplier in enumerate(_SHIFTS):
        requirement = requirements[number, metric, multiplier]
        rate = detections[index] / _SERIES
        minimum = requirement["development_bound"]
        development_bound = _Bound(minimum=minimum, observed=rate, passed=rate >= minimum)
        floor = None
        floor_minimum = requirement["absolute_floor"]
        if floor_minimum is not None:
            floor = _Bound(minimum=floor_minimum, observed=rate, passed=rate >= floor_minimum)
        required_passed = detections[index] >= requirement["required_detections"]
        results.append(
            _Power(
                multiplier=multiplier,
                limit_pct=_LIMIT_PCT,
                denominator=_SERIES,
                detected=detections[index],
                power=rate,
                nonestimable=nonestimable[index],
                nonestimable_reasons=reasons[index],
                development_detections=requirement["development_detections"],
                development_denominator=requirement["development_denominator"],
                development_p=requirement["development_p"],
                development_bound=development_bound,
                absolute_floor=floor,
                required_detections=requirement["required_detections"],
                required_detections_passed=required_passed,
                passed=(
                    required_passed
                    and development_bound["passed"]
                    and (floor is None or floor["passed"])
                ),
            )
        )
    return results


def _boundary(number: int, metric: _Metric, pair: _Pair) -> _BoundaryResult:
    base, head = pair
    expected = "47 paired reps, fewer than the 48 the interval needs"
    reason = None
    raised = False
    try:
        compare.ratio_interval(base[:47], head[:47])
    except compare.IntervalNotEstimatedError as error:
        raised = True
        reason = str(error)
    return _BoundaryResult(
        cell=number,
        metric=metric,
        n=47,
        expected_reason=expected,
        observed_reason=reason,
        raised_interval_not_estimated=raised,
        passed=raised and reason == expected,
    )


def _write_rows(
    path: pathlib.Path, scenario: str, variant: str, wall: list[float], cpu: list[float]
) -> None:
    with path.open("w") as stream:
        for rep, (wall_s, cpu_s) in enumerate(zip(wall, cpu, strict=True)):
            row = _RunRow(
                scenario=scenario,
                variant=variant,
                rep=rep,
                wall_s=wall_s,
                cpu_s=cpu_s,
                exit_code=0,
                cpu_count=4,
                ran=10,
                cached=0,
                load1=0.5,
                leftover_procs=0,
            )
            stream.write(json.dumps(row) + "\n")


def _cli_metric(
    scenario: str,
    metric: _Metric,
    pair: _Pair,
    lines: list[str],
) -> _CliMetricResult:
    base, head = pair
    ratio = compare.median_ratio(base, head)
    expected_low = None
    expected_high = None
    reason = None
    expected_regression = None
    try:
        verdict = compare.judge(base, head, _LIMIT_PCT)
        expected_low = f"{(verdict['low'] - 1) * 100:+.1f}"
        expected_high = f"{(verdict['high'] - 1) * 100:+.1f}"
        expected_regression = verdict["outcome"] == compare.Outcome.REGRESSION
    except compare.IntervalNotEstimatedError as error:
        reason = str(error)
    matching = [line for line in lines if f" {scenario} {metric}: " in line]
    printed_low = None
    printed_high = None
    qualified = False
    assumptions_unverified = False
    if len(matching) == 1:
        line = matching[0]
        qualified = "model-dependent nominal 95% CI" in line
        assumptions_unverified = "model assumptions are not verified" in line
        match = re.search(r"model-dependent nominal 95% CI ([+-]\d+\.\d)% to ([+-]\d+\.\d)%", line)
        if match is not None:
            printed_low, printed_high = match.groups()
    return _CliMetricResult(
        metric=metric,
        median_ratio=ratio,
        expected_low_pct=expected_low,
        expected_high_pct=expected_high,
        printed_low_pct=printed_low,
        printed_high_pct=printed_high,
        qualification_present=qualified,
        assumptions_unverified_statement_present=assumptions_unverified,
        expected_regression=expected_regression,
        interval_not_estimated_reason=reason,
        passed=(
            reason is None
            and qualified
            and assumptions_unverified
            and printed_low == expected_low
            and printed_high == expected_high
        ),
    )


def _cli(number: int, first: dict[_Metric, _Pair]) -> _CliResult:
    scenario = f"validation/cell-{number}"
    stdout = io.StringIO()
    stderr = io.StringIO()
    with tempfile.TemporaryDirectory(prefix="interval-validation-") as tmp:
        directory = pathlib.Path(tmp)
        base_path = directory / "base.jsonl"
        head_path = directory / "head.jsonl"
        threshold_path = directory / "threshold.json"
        _write_rows(
            base_path,
            scenario,
            "base",
            first[_Metric.WALL][0],
            first[_Metric.CPU][0],
        )
        _write_rows(
            head_path,
            scenario,
            "head",
            first[_Metric.WALL][1],
            first[_Metric.CPU][1],
        )
        threshold_path.write_text(json.dumps({scenario: {"wall_pct": 2, "cpu_pct": 2}}))
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            status = compare.main(
                [
                    str(base_path),
                    str(head_path),
                    "--threshold-file",
                    str(threshold_path),
                ]
            )
    lines = stdout.getvalue().splitlines()
    metrics = [_cli_metric(scenario, metric, first[metric], lines) for metric in _Metric]
    expected_status = None
    if all(result["expected_regression"] is not None for result in metrics):
        expected_status = int(any(result["expected_regression"] for result in metrics))
    return _CliResult(
        cell=number,
        exit_status=status,
        expected_exit_status=expected_status,
        stdout=stdout.getvalue(),
        stderr=stderr.getvalue(),
        metrics=metrics,
        passed=(
            status == expected_status
            and len(lines) == 2
            and all(result["passed"] for result in metrics)
        ),
    )


def main() -> int:
    script_path = pathlib.Path(__file__)
    provenance = _Provenance(
        run_label="M2 confirmatory experiment, seeds 630001-630048",
        script_sha256=hashlib.sha256(script_path.read_bytes()).hexdigest(),
        compare_sha256=hashlib.sha256(pathlib.Path(compare.__file__).read_bytes()).hexdigest(),
        development_source=_DEVELOPMENT_SOURCE,
        development_source_sha256=None,
        development_source_expected_sha256=_DEVELOPMENT_SHA256,
        frozen_selection_sha256=_SELECTION_SHA256,
        python_version=platform.python_version(),
    )
    try:
        data = script_path.with_name(_DEVELOPMENT_SOURCE).read_bytes()
        development_sha256 = hashlib.sha256(data).hexdigest()
        provenance["development_source_sha256"] = development_sha256
        if development_sha256 != _DEVELOPMENT_SHA256:
            raise ValueError(
                f"{_DEVELOPMENT_SOURCE}: expected sha256 {_DEVELOPMENT_SHA256}, "
                + f"got {development_sha256}"
            )
        development = cast("_Development", json.loads(data))
        requirements = _power_requirements(_development_counts(development))
    except (OSError, ValueError) as error:
        print(json.dumps({**provenance, "error": str(error), "passed": False}, indent=2))
        return 1
    results = list[_MetricResult]()
    boundaries = list[_BoundaryResult]()
    cli = list[_CliResult]()
    for number, cell in enumerate(_cells(), start=1):
        first = dict[_Metric, _Pair]()
        for m, metric in enumerate(_Metric, start=1):
            seed = 630000 + 2 * (number - 1) + m
            rng = random.Random(seed)
            coverage = None
            power = list[_Power]()
            if number <= 17 or number == 24:
                claimed = number <= 10 or number == 24
                coverage, pair = _coverage(cell, rng, claimed=claimed)
                purpose = "claimed_coverage" if claimed else "report_only"
                passed = coverage["passed"]
                if claimed:
                    first[metric] = pair
                    if cell["n"] == 48:
                        boundaries.append(_boundary(number, metric, pair))
            else:
                purpose = "power"
                power = _power(number, cell, metric, rng, requirements)
                passed = all(result["passed"] for result in power)
            results.append(
                _MetricResult(
                    cell=number,
                    metric=metric,
                    generator=cell["generator"],
                    parameters=cell["parameters"],
                    n=cell["n"],
                    seed=seed,
                    purpose=purpose,
                    coverage=coverage,
                    power=power,
                    passed=passed,
                )
            )
        if number <= 10 or number == 24:
            cli.append(_cli(number, first))
    passed = (
        all(result["passed"] for result in results)
        and all(result["passed"] for result in boundaries)
        and all(result["passed"] for result in cli)
    )
    print(
        json.dumps(
            {
                **provenance,
                "series_per_cell_metric": _SERIES,
                "development_series_per_cell": _DEVELOPMENT_SERIES,
                "power_requirements": list(requirements.values()),
                "coverage_interval_attempts": 18 * 2 * _SERIES,
                "power_judgements": 6 * 2 * len(_SHIFTS) * _SERIES,
                "simulation_interval_attempts": (18 + 6 * len(_SHIFTS)) * 2 * _SERIES,
                "cli_and_reference_interval_attempts": 11 * 4,
                "full_interval_attempts": (18 + 6 * len(_SHIFTS)) * 2 * _SERIES + 11 * 4,
                "short_refusal_calls": len(boundaries),
                "cells": results,
                "boundaries": boundaries,
                "cli": cli,
                "passed": passed,
            },
            indent=2,
            allow_nan=False,
        )
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
