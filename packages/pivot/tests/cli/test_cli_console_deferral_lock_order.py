from __future__ import annotations

import json
import pathlib
import subprocess
import sys
from typing import TYPE_CHECKING, cast

import pytest

if TYPE_CHECKING:
    from tests.cli import console_deferral_lock_order_cases as cases


BACKSTOP = 150


def _helper_run_case(case: str, mode: str) -> cases.Verdict:
    script = pathlib.Path(__file__).with_name("console_deferral_lock_order_cases.py")
    try:
        child = subprocess.run(
            [sys.executable, str(script), case, mode],
            capture_output=True,
            text=True,
            timeout=BACKSTOP,
        )
    except subprocess.TimeoutExpired as error:
        pytest.fail(
            f"the child printed no verdict before the {BACKSTOP}s backstop: "
            + f"stdout={error.stdout!r}, stderr={error.stderr!r}"
        )
    assert child.returncode == 0, (
        f"child exited {child.returncode}: stdout={child.stdout!r}, stderr={child.stderr!r}"
    )
    lines = child.stdout.splitlines()
    assert lines, f"child printed no JSON verdict: stderr={child.stderr!r}"
    try:
        verdict = cast("cases.Verdict", json.loads(lines[-1]))
    except json.JSONDecodeError as error:
        pytest.fail(f"invalid child verdict: {error}; stdout={child.stdout!r}")
    assert verdict["case"] == case and verdict["mode"] == mode, verdict
    return verdict


def _helper_assert_case(verdict: cases.Verdict, expected_stderr: list[str]) -> None:
    trace = verdict["trace"]
    assert verdict["errors"] == [], f"child errors: {verdict['errors']!r}; trace={trace!r}"
    workers = [name for name in verdict["returned"] if name != "release"]
    stuck = [name for name in reversed(workers) if not verdict["returned"][name]]
    assert not stuck, f"{' and '.join(stuck)} stuck: {trace!r}"
    assert verdict["returned"]["release"], f"release stuck: {trace!r}"
    expected = {"stderr": expected_stderr, "stdout": ["row.outer:outer\n"]}
    for stream, texts in expected.items():
        writes = verdict["writes"][stream]
        assert all(printing is not False for _, printing in writes), (
            f"{stream} wrote between takeover and release: {writes!r}; trace={trace!r}"
        )
        printed = "".join(text for text, _ in writes).splitlines(keepends=True)
        assert sorted(printed) == sorted(texts), (
            f"{stream} lost, duplicated or changed a record: {printed!r}; trace={trace!r}"
        )
    assert verdict["restored"] == {"A": True, "B": True}, (
        f"row 7: handler handles or filters were not restored: {verdict['restored']!r}"
    )


@pytest.mark.parametrize(
    "mode", [pytest.param("plain", id="plain"), pytest.param("hooks", id="hooks")]
)
def test_takeover_returns_while_a_handler_emit_logs_to_an_earlier_handler(mode: str) -> None:
    """Rows 1 and 7: takeover must not invert B.emit's B-to-A handler lock order."""
    verdict = _helper_run_case("row1", mode)
    _helper_assert_case(verdict, ["row.outer:outer\n", "row.side:inner\n"])


@pytest.mark.parametrize(
    "mode", [pytest.param("plain", id="plain"), pytest.param("hooks", id="hooks")]
)
def test_takeover_returns_while_a_handler_emit_logs_to_a_later_handler(mode: str) -> None:
    """Rows 2 and 7: the opposite root order also completes without a write during holding."""
    verdict = _helper_run_case("row2", mode)
    _helper_assert_case(verdict, ["row.outer:outer\n", "row.side:inner\n"])


@pytest.mark.parametrize(
    "mode", [pytest.param("plain", id="plain"), pytest.param("hooks", id="hooks")]
)
def test_two_threads_logging_into_each_others_handlers_both_return(mode: str) -> None:
    """Rows 6 and 7: independent handlers must not gain one shared deferral lock."""
    verdict = _helper_run_case("row6", mode)
    _helper_assert_case(verdict, ["row.outer:outer\n", "row.side:inner\n", "row.side:second\n"])
