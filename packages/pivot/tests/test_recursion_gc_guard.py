from __future__ import annotations

import functools
import sys
from typing import TYPE_CHECKING, Any

import click.testing
import pytest

from pivot import cli
from tests import recursion_gc_cases as cases
from tests import recursion_gc_support as support
from tests.cli import test_config_mapping_keys as mapping_keys

if TYPE_CHECKING:
    import pathlib

    from pytest_mock import MockerFixture


@pytest.fixture(autouse=True)
def hypothesis_gc_timing() -> None:
    support.initialize_hypothesis_gc_timing()


@pytest.mark.parametrize("place", cases.GENERIC_PLACES)
def test_row2_armed_automatic_gc_matches_row1_and_completes_finalizers(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture, place: cases.Place
) -> None:
    cases.assert_row2(tmp_path, caplog, place)


@pytest.mark.parametrize("place", cases.GENERIC_PLACES)
def test_row3_caller_disabled_gc_stays_disabled_with_same_thresholds(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture, place: cases.Place
) -> None:
    cases.assert_row3(tmp_path, caplog, place)


@pytest.mark.parametrize("place", cases.GENERIC_PLACES)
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


@pytest.mark.parametrize("place", cases.GENERIC_PLACES)
def test_row6_concurrent_threads_preserve_outcome_and_gc_state(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture, place: cases.Place
) -> None:
    cases.assert_row6(tmp_path, caplog, place)


def _helper_cli_call(args: tuple[str, ...]) -> object:
    result = click.testing.CliRunner().invoke(cli.cli, list(args))
    assert result.exception is None or isinstance(result.exception, SystemExit), (
        f"CLI escaped its refusal: {result.exception!r}"
    )
    return result.exit_code, result.stdout, result.stderr


@pytest.mark.parametrize(
    ("files", "args"),
    [
        pytest.param(
            {"local": mapping_keys._row1(1000)}, ("config", "list", "--local"), id="local"
        ),
        pytest.param(mapping_keys._row14("g", 1000), ("config", "list"), id="merged"),
    ],
)
def test_row2_cli_config_list_local_and_merged_match_row1(
    set_project_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    files: dict[str, str],
    args: tuple[str, ...],
) -> None:
    home = set_project_root / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(set_project_root)
    paths = mapping_keys._helper_write_files(set_project_root, files)
    before = {scope: path.read_bytes() for scope, path in paths.items() if scope in files}
    call = functools.partial(_helper_cli_call, args)
    clean = support._helper_run(call, armed=False)
    armed = support._helper_run(call, armed=True)
    after = {scope: path.read_bytes() for scope, path in paths.items() if scope in files}
    assert after == before, "Config listing changed the config files"
    support._helper_assert_row2(clean, armed)


def _helper_record_unraisable(records: list[tuple[type[BaseException], str]], event: Any) -> None:
    records.append((event.exc_type, str(event.exc_value)))


def test_row7_always_failing_finalizer_is_not_silenced(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    records = list[tuple[type[BaseException], str]]()
    monkeypatch.setattr(
        sys, "unraisablehook", functools.partial(_helper_record_unraisable, records)
    )
    observation = support._helper_run(
        cases._helper_prepare_p04(tmp_path / "unused"), armed=True, failing_finalizer=True
    )
    assert records == [(RuntimeError, "row 7 finalizer always fails")], (
        f"The always-failing finalizer's unraisable report was silenced: {records}"
    )
    assert observation["hook_unchanged"], "Walk replaced the recording unraisable hook"
    assert observation["stderr_unchanged"], "Walk replaced sys.stderr"
