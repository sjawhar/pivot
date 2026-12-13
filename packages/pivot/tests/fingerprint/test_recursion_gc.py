from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from tests import recursion_gc_cases as cases
from tests import recursion_gc_support as support

if TYPE_CHECKING:
    import pathlib

    from pytest_mock import MockerFixture


@pytest.fixture(autouse=True)
def hypothesis_gc_timing() -> None:
    support.initialize_hypothesis_gc_timing()


@pytest.mark.parametrize("place", cases.FINGERPRINT_PLACES)
def test_row2_armed_automatic_gc_matches_row1_and_completes_finalizers(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture, place: cases.Place
) -> None:
    cases.assert_row2(tmp_path, caplog, place)


@pytest.mark.parametrize("place", cases.FINGERPRINT_PLACES)
def test_row3_caller_disabled_gc_stays_disabled_with_same_thresholds(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture, place: cases.Place
) -> None:
    cases.assert_row3(tmp_path, caplog, place)


@pytest.mark.parametrize("place", cases.FINGERPRINT_PLACES)
@pytest.mark.parametrize(
    "enabled", [pytest.param(True, id="enabled-before"), pytest.param(False, id="disabled-before")]
)
def test_row5_non_recursion_error_preserves_outcome_and_restores_gc(
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
    mocker: MockerFixture,
    place: cases.Place,
    enabled: bool,
) -> None:
    cases.assert_row5(tmp_path, caplog, mocker, place, enabled)


@pytest.mark.parametrize("place", cases.FINGERPRINT_PLACES)
def test_row6_concurrent_threads_preserve_outcome_and_gc_state(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture, place: cases.Place
) -> None:
    cases.assert_row6(tmp_path, caplog, place)
