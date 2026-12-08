from __future__ import annotations

import decimal
import json
import math
import statistics
from typing import TYPE_CHECKING

import pytest

import compare
import compare_test_helpers as helpers
import historical_interval

if TYPE_CHECKING:
    import pathlib


def test_head_exactly_at_its_limit_is_not_a_regression(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The rule is strictly above the limit, so only the strict `>` decides this case.
    limit = 25
    base_wall = [1.0] * 48
    head_wall = helpers.vary(1.25)
    assert compare.median_ratio(base_wall, head_wall) == 1 + limit / 100, (
        "the construction needs a median per-rep ratio exactly at the limit"
    )
    assert compare.ratio_interval(base_wall, head_wall)[0] > 1, (
        "the construction needs an interval entirely above 1"
    )
    base = helpers.rows(base_wall, [2.0] * 48)
    head = helpers.rows(head_wall, helpers.vary(2.0))
    limits = {helpers.SCENARIO: {"wall_pct": limit, "cpu_pct": limit}}

    exit_code = helpers.run_compare(tmp_path, base, head, limits=limits)

    out = capsys.readouterr().out
    assert exit_code == 0, f"a median per-rep ratio exactly at its limit is not above it:\n{out}"
    assert "REGRESSION" not in out, out


def test_median_over_limit_inside_the_noise_is_not_a_regression(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = helpers.rows([1.0] * 48, [2.0] * 48)
    # The +20% median is past the 10% limit, but the interval includes no change.
    head = helpers.rows([0.7, 0.8, 0.9, 1.5, 1.6, 1.7] * 8, helpers.vary(2.0))

    assert helpers.run_compare(tmp_path, base, head) == 0, "noise alone must not fail the job"
    out = capsys.readouterr().out
    normalized = " ".join(out.split())
    assert f"UNRESOLVED {helpers.SCENARIO} wall_s:" in normalized, out
    assert f"ok {helpers.SCENARIO} cpu_s:" in normalized, out
    assert len(out.splitlines()) == 2, out


@pytest.mark.parametrize(
    ("metric", "head_wall", "head_cpu"),
    [
        pytest.param("wall_s", [1.0] * 24 + [1.5] * 24, helpers.vary(2.0), id="wall"),
        pytest.param("cpu_s", helpers.vary(1.0), [2.0] * 24 + [3.0] * 24, id="cpu"),
    ],
)
def test_interval_with_lower_bound_at_one_is_not_a_regression(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    metric: str,
    head_wall: list[float],
    head_cpu: list[float],
) -> None:
    # The metric's median per-rep ratio is 1.25 (+25%) against a 10% limit, but half the reps did
    # not change at all, so the interval's lower bound is exactly 1, which is not entirely above 1.
    base_values = {"wall_s": [1.0] * 48, "cpu_s": [2.0] * 48}
    head_values = {"wall_s": head_wall, "cpu_s": head_cpu}
    assert compare.ratio_interval(base_values[metric], head_values[metric])[0] == 1.0, (
        "the construction needs a 1"
    )
    base = helpers.rows(base_values["wall_s"], base_values["cpu_s"])
    head = helpers.rows(head_wall, head_cpu)

    exit_code = helpers.run_compare(tmp_path, base, head)

    out, err = capsys.readouterr()
    assert exit_code == 0, f"an interval that reaches 1 is not entirely above 1:\n{out}"
    expected_verdicts = {"wall_s": "ok", "cpu_s": "ok"} | {metric: "UNRESOLVED"}
    normalized = " ".join(out.split())
    for name, verdict in expected_verdicts.items():
        assert f"{verdict} {helpers.SCENARIO} {name}:" in normalized, out
    assert len(out.splitlines()) == 2, out
    assert err == "", err


@pytest.mark.parametrize(
    ("ratios", "expected_exit"),
    [
        # Median per-rep ratio 1.01 (+1%), under the limit; head median 5.0 against base median
        # 3.0 (+67%).
        pytest.param([5.0, 2.5, 1.01, 1.01, 1.01], 0, id="ratio-under-limit"),
        # Median per-rep ratio 1.2 (+20%), over the limit; head median 3.06 against base median
        # 3.0 (+2%).
        pytest.param([2.0, 1.3, 1.02, 1.2, 1.01], 1, id="ratio-over-limit"),
    ],
)
def test_minimum_effect_is_the_median_per_rep_ratio(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    ratios: list[float],
    expected_exit: int,
) -> None:
    # The limit applies to the median per-rep ratio head[i] / base[i], the statistic the
    # interval is taken over and threshold.json is calibrated on, not to the change between the
    # two medians. Every ratio here is above 1, so only the limit decides.
    base_wall = [1.0, 2.0, 3.0, 4.0, 5.0] * 12
    head_wall = [round(b * r, 6) for b, r in zip(base_wall, ratios * 12, strict=True)]
    assert compare.median_ratio(base_wall, head_wall) == statistics.median(ratios), (
        "repeating each pair must preserve its median per-rep ratio"
    )
    assert (compare.median_ratio(base_wall, head_wall) > 1.1) != (
        statistics.median(head_wall) / statistics.median(base_wall) > 1.1
    ), "the two statistics must disagree about the limit"
    base = helpers.rows(base_wall, [2.0] * 60)
    head = helpers.rows(head_wall, helpers.vary(2.0, 60))

    exit_code = helpers.run_compare(tmp_path, base, head)

    out = capsys.readouterr().out
    assert exit_code == expected_exit, (
        "the limit applies to the median per-rep ratio, not to the change between the medians:\n"
        + out
    )


@pytest.mark.parametrize(
    "n",
    [pytest.param(n, id=str(n)) for n in (1, 2, 6, 47)],
)
def test_short_sequences_refuse_interval_estimation(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], n: int
) -> None:
    base = helpers.rows([1.0] * n, [2.0] * n)
    head = helpers.rows(helpers.vary(1.0, n), helpers.vary(2.0, n))

    exit_code = helpers.run_compare(tmp_path, base, head)

    out, err = capsys.readouterr()
    reason = f"{n} paired reps, fewer than the 48 the interval needs"
    assert exit_code == 2, (exit_code, out, err)
    assert out == "", out
    assert err == f"cannot compare: {helpers.SCENARIO} wall_s: {reason}\n", err
    with pytest.raises(compare.IntervalNotEstimatedError, match=reason):
        compare.ratio_interval([1.0] * n, helpers.vary(1.0, n))


@pytest.mark.parametrize(
    "n",
    [pytest.param(n, id=str(n)) for n in (48, 49, 96)],
)
def test_supported_sequences_estimate_an_interval(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], n: int
) -> None:
    base = helpers.rows([1.0] * n, [2.0] * n)
    head = helpers.rows(helpers.vary(1.0, n), helpers.vary(2.0, n))

    exit_code = helpers.run_compare(tmp_path, base, head)

    out, err = capsys.readouterr()
    assert exit_code == 0, (exit_code, out, err)
    normalized = " ".join(out.split())
    assert f"ok {helpers.SCENARIO} wall_s:" in normalized, out
    assert f"ok {helpers.SCENARIO} cpu_s:" in normalized, out
    assert len(out.splitlines()) == 2, out
    assert err == "", err
    low, high = compare.ratio_interval([1.0] * n, helpers.vary(1.0, n))
    assert low < 1 < high, (low, high)


@pytest.mark.parametrize(
    ("head", "median", "ties"),
    [
        pytest.param(
            [
                1.4100000000000001,
                1.26,
                1.28,
                1.08,
                1.25,
                1.38,
                1.32,
                1.12,
                1.34,
                1.04,
                1.0,
                1.18,
                1.45,
                1.02,
                1.1,
                1.24,
                1.43,
                1.46,
                1.21,
                1.3599999999999999,
                1.31,
                1.47,
                1.1400000000000001,
                1.42,
                1.07,
                1.3,
                1.37,
                1.09,
                1.44,
                1.06,
                1.05,
                1.27,
                1.13,
                1.16,
                1.17,
                1.35,
                1.01,
                1.03,
                1.19,
                1.11,
                1.33,
                1.4,
                1.3900000000000001,
                1.23,
                1.15,
                1.22,
                1.29,
                1.48,
                1.2,
            ],
            1.24,
            1,
            id="distinct",
        ),
        pytest.param(
            [
                4.0,
                1.0,
                2.0,
                0.25,
                1.0,
                4.0,
                2.0,
                0.25,
                2.0,
                0.125,
                0.125,
                0.5,
                8.0,
                0.125,
                0.25,
                1.0,
                8.0,
                8.0,
                1.0,
                4.0,
                2.0,
                8.0,
                0.5,
                8.0,
                0.25,
                2.0,
                4.0,
                0.25,
                8.0,
                0.125,
                0.125,
                1.0,
                0.25,
                0.5,
                0.5,
                4.0,
                0.125,
                0.125,
                0.5,
                0.25,
                2.0,
                4.0,
                4.0,
                1.0,
                0.5,
                1.0,
                2.0,
                8.0,
                0.5,
            ],
            1.0,
            7,
            id="seven-median-ties",
        ),
    ],
)
def test_swapped_sides_give_the_reciprocal_interval(
    head: list[float], median: float, ties: int
) -> None:
    # The fixed distinct/tied controls preserve every observed value and its rep order.
    base = [1.0] * 49
    assert len(head) == 49, "keep the odd-count middle observation"
    assert statistics.median(head) == median, "preserve the observed median"
    assert head.count(median) == ties, "preserve every observation tied at the median"

    low, high = compare.ratio_interval(base, head)
    swapped_low, swapped_high = compare.ratio_interval(head, base)

    assert math.isclose(swapped_low, 1 / high, rel_tol=1e-12), (
        "swapping sides must reciprocate the upper endpoint",
        low,
        high,
        swapped_low,
    )
    assert math.isclose(swapped_high, 1 / low, rel_tol=1e-12), (
        "swapping sides must reciprocate the lower endpoint",
        low,
        high,
        swapped_high,
    )


def test_short_scenario_refuses_before_any_verdict(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = helpers.rows([1.0] * 48, [2.0] * 48) + helpers.rows(
        [1.0] * 6, [2.0] * 6, scenario=helpers.WARM
    )
    head = helpers.rows(helpers.vary(1.2), helpers.vary(2.0)) + helpers.rows(
        helpers.vary(1.0, 6), helpers.vary(2.0, 6), scenario=helpers.WARM
    )
    limits = {
        scenario: {"wall_pct": 10, "cpu_pct": 10} for scenario in (helpers.SCENARIO, helpers.WARM)
    }

    assert helpers.run_compare(tmp_path, base, head, limits=limits) == 2
    out, err = capsys.readouterr()
    assert out == "", out
    assert err == (
        f"cannot compare: {helpers.WARM} wall_s: 6 paired reps, "
        "fewer than the 48 the interval needs\n"
    ), err


@pytest.mark.parametrize(
    "metric", [pytest.param("wall_s", id="wall"), pytest.param("cpu_s", id="cpu")]
)
def test_ratios_that_do_not_vary_cannot_be_compared(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], metric: str
) -> None:
    base = helpers.rows([1.0] * 48, [2.0] * 48)
    head = helpers.rows(helpers.vary(1.0), helpers.vary(2.0))
    for row in head:
        row[metric] = 1.25

    assert helpers.run_compare(tmp_path, base, head) == 2
    out, err = capsys.readouterr()
    assert out == "", out
    reason = (
        "the sign variance of the 48 paired ratios is zero, so the interval cannot be estimated"
    )
    assert err == f"cannot compare: {helpers.SCENARIO} {metric}: {reason}\n", err
    with pytest.raises(compare.IntervalNotEstimatedError, match=reason):
        compare.ratio_interval([1.0] * 48, [1.25] * 48)


def test_interval_stays_inside_the_sample() -> None:
    ratios = [1 + 0.001 * rep for rep in range(48)]

    low, high = compare.ratio_interval([1.0] * 48, ratios)

    assert low in ratios and high in ratios, (low, high)
    assert low <= statistics.median(ratios) <= high, (low, high)


def test_interval_widens_when_equal_ratios_come_in_runs() -> None:
    ratios = [1 + 0.001 * rep for rep in range(48)]
    alternating = [ratio for pair in zip(ratios[:24], ratios[24:], strict=True) for ratio in pair]
    assert sorted(alternating) == ratios, "only rep order may change"

    low_runs, high_runs = compare.ratio_interval([1.0] * 48, ratios)
    low_alternating, high_alternating = compare.ratio_interval([1.0] * 48, alternating)

    assert high_runs - low_runs > high_alternating - low_alternating, (
        (low_runs, high_runs),
        (low_alternating, high_alternating),
    )


def test_interval_is_reproducible() -> None:
    head = [
        round(w * (1.05 + 0.07 * math.sin(3.7 * rep)), 4)
        for rep, w in enumerate(helpers.TWO_CLUSTER_BASE)
    ]

    assert compare.ratio_interval(helpers.TWO_CLUSTER_BASE, head) == compare.ratio_interval(
        helpers.TWO_CLUSTER_BASE, head
    ), "identical ordered input must give identical intervals"


def test_endpoint_text_stays_finite_where_the_float_percent_overflows() -> None:
    boundary = 1.7976931348623156e306
    above = math.nextafter(boundary, math.inf)
    assert math.isfinite((boundary - 1) * 100), "the boundary's float percent is finite"
    assert math.isinf((above - 1) * 100), "the next float's float percent overflows"

    endpoint_text = compare._endpoint_text  # pyright: ignore[reportPrivateUsage] - unit under test

    assert endpoint_text(boundary) == f"{(boundary - 1) * 100:+.1f}"
    value = decimal.Decimal(endpoint_text(above))
    assert value.is_finite(), value
    # float(value) itself would overflow, so compare the ratio minus 1 instead of the percent.
    assert math.isclose(float(value / 100), above - 1, rel_tol=1e-12), value


@pytest.mark.parametrize(
    "metric", [pytest.param("wall_s", id="wall"), pytest.param("cpu_s", id="cpu")]
)
def test_trend_entirely_above_one_is_a_regression(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], metric: str
) -> None:
    base = helpers.rows([1.0] * 48, [1.0] * 48)
    head = helpers.rows(helpers.vary(1.0), helpers.vary(1.0))
    for rep, row in enumerate(head):
        row[metric] = 1.03 + 0.03 * rep / 47
    limits = {helpers.SCENARIO: {"wall_pct": 2, "cpu_pct": 2}}

    assert helpers.run_compare(tmp_path, base, head, limits=limits) == 1
    out, err = capsys.readouterr()
    expected_verdicts = {"wall_s": "ok", "cpu_s": "ok"} | {metric: "REGRESSION"}
    normalized = " ".join(out.split())
    for name, verdict in expected_verdicts.items():
        assert f"{verdict} {helpers.SCENARIO} {name}:" in normalized, out
    assert len(out.splitlines()) == 2, out
    assert err == "", err


@pytest.mark.parametrize(
    "metric", [pytest.param("wall_s", id="wall"), pytest.param("cpu_s", id="cpu")]
)
@pytest.mark.parametrize(
    ("effect", "expected", "exit_code"),
    [
        pytest.param(24, "ok", 0, id="limit-minus-one"),
        pytest.param(25, "ok", 0, id="at-limit"),
        pytest.param(26, "REGRESSION", 1, id="limit-plus-one"),
    ],
)
def test_limit_boundaries_for_each_metric(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    metric: str,
    effect: int,
    expected: str,
    exit_code: int,
) -> None:
    ratios = helpers.vary(1 + effect / 100)
    assert statistics.median(ratios) == 1 + effect / 100, "the effect must be exact"
    base = helpers.rows([1.0] * 48, [1.0] * 48)
    head = helpers.rows(helpers.vary(1.0), helpers.vary(1.0))
    for row, ratio in zip(head, ratios, strict=True):
        row[metric] = ratio
    limits = {helpers.SCENARIO: {"wall_pct": 25, "cpu_pct": 25}}

    assert helpers.run_compare(tmp_path, base, head, limits=limits) == exit_code
    out, err = capsys.readouterr()
    expected_verdicts = {"wall_s": "ok", "cpu_s": "ok"} | {metric: expected}
    normalized = " ".join(out.split())
    for name, verdict in expected_verdicts.items():
        assert f"{verdict} {helpers.SCENARIO} {name}:" in normalized, out
    assert len(out.splitlines()) == 2, out
    assert err == "", err


# Frozen ordered 48-rep log-ratio control.
_DEPENDENCE_LOG_RATIOS = [
    -0.035607,
    0.019217,
    0.011451,
    -0.015040,
    -0.055354,
    -0.060526,
    -0.061852,
    0.021458,
    0.010786,
    0.020742,
    0.021246,
    0.025561,
    0.020213,
    0.038836,
    0.077998,
    0.065706,
    0.016740,
    0.043306,
    0.098566,
    0.075012,
    0.049579,
    0.028750,
    0.032444,
    0.018895,
    0.033396,
    0.015485,
    -0.021391,
    0.029149,
    0.009676,
    0.022791,
    0.026966,
    -0.065056,
    -0.055765,
    -0.027620,
    -0.027965,
    -0.066849,
    -0.095713,
    -0.057309,
    0.017399,
    0.006671,
    0.028577,
    0.050050,
    0.026628,
    0.082761,
    0.096401,
    0.115981,
    0.047612,
    0.052046,
]


@pytest.mark.parametrize(
    "metric", [pytest.param("wall_s", id="wall"), pytest.param("cpu_s", id="cpu")]
)
@pytest.mark.parametrize(
    ("factor", "expected", "exit_code"),
    [
        pytest.param(1.0, "UNRESOLVED", 0, id="dependent-null"),
        pytest.param(1.08, "REGRESSION", 1, id="dependent-positive"),
    ],
)
def test_dependence_controls(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    metric: str,
    factor: float,
    expected: str,
    exit_code: int,
) -> None:
    ratios = [math.exp(value) for value in _DEPENDENCE_LOG_RATIOS]
    old_low, _ = historical_interval.ratio_interval([1.0] * 48, ratios)
    assert 1.015 < old_low < 1.016, old_low
    assert compare.median_ratio([1.0] * 48, ratios) > 1.02, "the old rule declares regression"
    base = helpers.rows([1.0] * 48, [1.0] * 48)
    head = helpers.rows(helpers.vary(1.0), helpers.vary(1.0))
    for row, ratio in zip(head, ratios, strict=True):
        row[metric] = ratio * factor
    limits = {helpers.SCENARIO: {"wall_pct": 2, "cpu_pct": 2}}

    assert helpers.run_compare(tmp_path, base, head, limits=limits) == exit_code
    out, err = capsys.readouterr()
    expected_verdicts = {"wall_s": "ok", "cpu_s": "ok"} | {metric: expected}
    normalized = " ".join(out.split())
    for name, verdict in expected_verdicts.items():
        assert f"{verdict} {helpers.SCENARIO} {name}:" in normalized, out
    assert len(out.splitlines()) == 2, out
    assert err == "", err


def test_regression_beside_an_unresolved_line_exits_1(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = helpers.rows([1.0] * 48, [2.0] * 48) + helpers.rows(
        [1.0] * 48, [2.0] * 48, scenario=helpers.WARM
    )
    head = helpers.rows(helpers.vary(1.2), helpers.vary(2.0)) + helpers.rows(
        [0.7, 0.8, 0.9, 1.5, 1.6, 1.7] * 8, helpers.vary(2.0), scenario=helpers.WARM
    )
    limits = {
        scenario: {"wall_pct": 10, "cpu_pct": 10} for scenario in (helpers.SCENARIO, helpers.WARM)
    }

    assert helpers.run_compare(tmp_path, base, head, limits=limits) == 1
    out, err = capsys.readouterr()
    normalized = " ".join(out.split())
    assert f"REGRESSION {helpers.SCENARIO} wall_s:" in normalized, out
    assert f"ok {helpers.SCENARIO} cpu_s:" in normalized, out
    assert f"UNRESOLVED {helpers.WARM} wall_s:" in normalized, out
    assert f"ok {helpers.WARM} cpu_s:" in normalized, out
    assert len(out.splitlines()) == 4, out
    assert err == "", err


@pytest.mark.parametrize(
    "metric", [pytest.param("wall_s", id="wall"), pytest.param("cpu_s", id="cpu")]
)
@pytest.mark.parametrize(
    ("base_value", "head_value"),
    [
        pytest.param(1e-310, 1e10, id="overflow"),
        pytest.param(1e10, 1e-320, id="underflow"),
    ],
)
def test_unrepresentable_pair_ratio_refuses_before_verdicts(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    metric: str,
    base_value: float,
    head_value: float,
) -> None:
    base = helpers.rows([1.0] * 48, [1.0] * 48)
    head = helpers.rows(helpers.vary(1.0), helpers.vary(1.0))
    base[17][metric], head[17][metric] = base_value, head_value

    assert helpers.run_compare(tmp_path, base, head) == 2
    out, err = capsys.readouterr()
    assert out == "", out
    assert err == (
        f"cannot compare: {helpers.SCENARIO} {metric}: rep 17 ratio is not a "
        "positive finite number, "
        "so the interval cannot be estimated\n"
    ), err
    assert helpers.run_main(tmp_path, ("base.jsonl", "head.jsonl", "--derive-threshold")) == 0
    derived = json.loads(capsys.readouterr().out)
    argv = (
        "--write-calibration",
        "calibration.json",
        "--sample",
        "1",
        "1",
        "1",
        "1",
        "base.jsonl",
        "head.jsonl",
    )
    assert helpers.run_main(tmp_path, argv) == 0
    assert capsys.readouterr() == ("", ""), "writing calibration must not estimate an interval"
    assert helpers.run_main(tmp_path, helpers.DERIVE_ARGV) == 0
    assert json.loads(capsys.readouterr().out) == derived, "both derivation paths must agree"


def test_markov_regime_is_unresolved_but_large_slowdown_is_regression() -> None:
    control: dict[str, list[float]] = json.loads(
        (helpers.BENCHMARKS / "regime_control.json").read_text()
    )
    base, head = control["base"], control["head"]

    original = compare.judge(base, head, 2)
    assert original["outcome"] is compare.Outcome.UNRESOLVED, original

    slowed = compare.judge(base, [value * 1.08 for value in head], 2)
    assert slowed["outcome"] is compare.Outcome.REGRESSION, slowed
