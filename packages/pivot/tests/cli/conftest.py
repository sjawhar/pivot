"""Fixtures the terminal-output tests share: a Probe of the installed ``pivot``, and the Click
releases its completion and error output are checked under."""

from __future__ import annotations

import importlib.metadata
import os
import shutil
import subprocess
from typing import TYPE_CHECKING

import pytest

from tests import helpers
from tests.cli import terminal_cases as cases
from tests.cli import terminal_probe

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable


def _terminal_probe(work: pathlib.Path) -> terminal_probe.Probe:
    return terminal_probe.Probe(
        helpers.PIVOT,
        work / "probe",
        work / "evidence.json",
        env=helpers.cli_env(work / "home"),
    )


@pytest.fixture
def make_terminal_probe() -> Callable[[pathlib.Path], terminal_probe.Probe]:
    """Make a Probe of the installed ``pivot`` working under a directory, for a test that needs
    more than one."""
    return _terminal_probe


@pytest.fixture
def terminal_probe_driver(tmp_path: pathlib.Path) -> terminal_probe.Probe:
    """A Probe of the installed ``pivot`` working under ``tmp_path``."""
    return _terminal_probe(tmp_path)


@pytest.fixture(scope="session", params=cases.CLICK_VERSIONS, ids=("click831", "click851"))
def completion_click_path(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> tuple[str, str]:
    """A Click release and the directory to put first on ``PYTHONPATH`` to run it ("" for the
    installed one)."""
    version = str(request.param)
    if importlib.metadata.version("click") == version:
        return version, ""
    uv = os.environ.get("PIVOT_TEST_UV") or shutil.which("uv")
    if not uv:
        if os.environ.get("CI"):
            uv = helpers.uv_executable()
        else:
            pytest.skip(f"click=={version} requires uv on PATH or PIVOT_TEST_UV")
    target = tmp_path_factory.mktemp("completion-click-" + version)
    result = subprocess.run(
        [
            uv,
            "pip",
            "install",
            "--target",
            str(target),
            "--no-deps",
            "click==" + version,
        ],
        env=helpers.clean_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return version, str(target)
