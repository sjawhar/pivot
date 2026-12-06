"""The arguments the command line builds ``pivot_tui.run.PivotApp`` with.

pivot-tui as it was before the TUI sent ``cancel`` itself must keep working under this pivot, so
each ``PivotApp(`` call passes only arguments that its ``PivotApp.__init__`` accepts, written out
here, and no longer passes ``cancel_event``, which nothing reads.
"""

from __future__ import annotations

import contextlib
import pathlib
import subprocess
import sys
import time

import pytest

from tests import helpers
from tests.cli import tui_stub_runner

_RUNNER = pathlib.Path(tui_stub_runner.__file__)

# PivotApp.__init__ of pivot-tui before this change: (self, stage_names=None, tui_log=None, *,
# cancel_event=None, watch_mode=False, no_commit=False, serve=False, socket_path=None,
# client=None)
_POSITIONAL_PARAMETERS = ("stage_names", "tui_log")
_PARAMETERS = frozenset(
    {
        "stage_names",
        "tui_log",
        "cancel_event",
        "watch_mode",
        "no_commit",
        "serve",
        "socket_path",
        "client",
    }
)

_REPORT_S = 120.0  # bounds the wait for the stub app's run() to end
_EXIT_S = 60.0  # bounds the wait for the command to end once the stub app returned

# MARKERS is a str: Pivot fingerprints a stage's module-level values, and it refuses a Path
_PIPELINE = """\
import pathlib

from pivot import Pipeline, stage

MARKERS = {markers!r}


@stage
def mark() -> str:
    (pathlib.Path(MARKERS) / "mark.ran").write_text("ran")
    return "mark"


with Pipeline("t") as pipeline:
    mark()
"""


@pytest.mark.parametrize(
    "command",
    [
        pytest.param(["run", "--tui", "mark"], id="run"),
        pytest.param(["repro", "--tui"], id="repro"),
        pytest.param(["repro", "--watch", "--tui"], id="repro-watch"),
    ],
)
def test_cli_passes_pivot_app_only_arguments_pivot_tui_0_12_8_accepts(
    tmp_path: pathlib.Path, command: list[str]
) -> None:
    """Each command that builds the TUI (`pivot run --tui`, the one-shot `pivot repro --tui`
    and `pivot repro --watch --tui`), with a real engine and worker, passes PivotApp only
    arguments that pivot-tui's PivotApp accepted before this change, and not ``cancel_event``.
    The stub app in PivotApp's place records the arguments, waits until the stage `mark` has
    run, and returns."""
    root, home = helpers.git_project(tmp_path)
    markers = tmp_path / "markers"
    markers.mkdir()
    (root / "pipeline.py").write_text(_PIPELINE.format(markers=str(markers)))
    config = tmp_path / "stub.json"
    report_path = tmp_path / "report.json"
    tui_stub_runner.write_config(
        config, tui_stub_runner.Stub(wait_for="mark.ran"), markers=markers, report=report_path
    )
    output = tmp_path / "output"
    with output.open("wb") as output_file:
        proc = subprocess.Popen(
            [sys.executable, str(_RUNNER), str(config), *command],
            cwd=root,
            env=helpers.cli_env(home),
            stdin=subprocess.DEVNULL,
            stdout=output_file,
            stderr=subprocess.STDOUT,
        )
    try:
        deadline = time.monotonic() + _REPORT_S
        while not report_path.exists() and proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        # Let the command end on its own, so its worker is not cut off mid-stage
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=_EXIT_S)
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)

    log = output.read_text(errors="replace")
    assert report_path.exists(), f"the stub app's run() never ended:\n{log}"
    report = tui_stub_runner.read_report(report_path)
    assert report["positional"] <= len(_POSITIONAL_PARAMETERS), report
    passed = [*_POSITIONAL_PARAMETERS[: report["positional"]], *report["keywords"]]
    assert sorted(set(passed) - _PARAMETERS) == [], f"PivotApp got {passed}"
    assert "cancel_event" not in passed, f"PivotApp got {passed}"
