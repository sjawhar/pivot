"""pivot-tui's test process reads none of the shell's Pivot settings.

pivot's ``tests/test_shell_isolation.py`` runs this test in a child pytest from a configured
shell, as CI runs this suite (``packages/pivot-tui`` its rootdir), and checks the report it writes.
"""

from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import subprocess
from typing import TYPE_CHECKING

import pytest

from pivot import cli, config_files, metrics
from pivot.config import io as config_io

if TYPE_CHECKING:
    import click.testing

# pivot's tests/shell_isolation.py, loaded by path so the test reads the same constants whether or
# not this suite's conftest loaded that file and ran its isolate_from_shell; this suite keeps
# pivot's tests directory off sys.path. This copy, under a name of its own, stays out of
# sys.modules, so no other module gets it by import. Importing the file changes nothing, and the
# test reads only its constants.
_spec = importlib.util.spec_from_file_location(
    "pivot_tui_test_shell_isolation_constants",
    pathlib.Path(__file__).resolve().parents[2] / "pivot" / "tests" / "shell_isolation.py",
)
assert _spec is not None and _spec.loader is not None
_shell_isolation = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_shell_isolation)


@pytest.fixture(scope="module")
def module_max_workers_source(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Where ``core.max_workers`` comes from when a module-scoped fixture reads it, in a project
    of its own: pytest sets this up before any function-scoped fixture of the test."""
    root = tmp_path_factory.mktemp("module-project")
    (root / ".pivot").mkdir()
    with config_io.project_bound(root):
        return config_io.get_config_value("core.max_workers")[1].value


@pytest.fixture(scope="module")
def module_home() -> str:
    """The ``HOME`` a module-scoped fixture sees: the session's, not a test's."""
    return os.environ["HOME"]


def test_a_pivot_command_in_the_test_process_reads_no_shell_setting(
    request: pytest.FixtureRequest,
    runner: click.testing.CliRunner,
    pipeline_dir: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    module_max_workers_source: str,
    module_home: str,
) -> None:
    """``pivot checkout`` runs in this process and registers its project in the cache it links
    from (``config.register_cache_use``); this process holds none of the shell's Pivot settings.
    Pivot's configuration is read after ``monkeypatch.undo()``, which tests call between Pivot
    runs, and in a module-scoped fixture: both read a ``HOME`` of the suite's, not the shell's,
    and the test's ``HOME`` outlasts the undo.

    With ``SHELL_ISOLATION_REPORT`` set (pivot's outer test sets it) it first writes what it saw
    there as JSON, with the rootdir pytest chose and the value of each ``POINTED_BACK`` variable.
    """
    result = runner.invoke(cli.cli, ["checkout"])
    monkeypatch.undo()
    with config_io.project_bound(pipeline_dir):
        max_workers_source = config_io.get_config_value("core.max_workers")[1].value
    maintenance = subprocess.run(
        ["git", "config", "--get", "maintenance.auto"],
        cwd=pipeline_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    observed = {
        "pivot_variables": {
            key: value for key, value in os.environ.items() if key.startswith("PIVOT")
        },
        "virtual_env": os.environ.get("VIRTUAL_ENV"),
        "metrics_start": metrics.start(),
        "module_max_workers_source": module_max_workers_source,
        "max_workers_source": max_workers_source,
        "global_config_exists": config_files.get_global_config_path().exists(),
        "home_of_its_own": os.environ["HOME"] != module_home,
        "maintenance_auto": maintenance.stdout,
    }
    report = os.environ.get("SHELL_ISOLATION_REPORT")
    if report:
        pathlib.Path(report).write_text(
            json.dumps(
                {
                    **observed,
                    "rootdir": str(request.config.rootpath),
                    "pointed_back": {
                        variable: os.environ.get(variable)
                        for variable, _, _ in _shell_isolation.POINTED_BACK
                    },
                }
            )
        )

    assert result.exit_code == 0, f"{result.output}{result.exception!r}"
    assert observed == {
        "pivot_variables": {
            key: os.environ[key]
            for key in _shell_isolation.SHELL_VARIABLES_KEPT
            if key in os.environ
        },
        "virtual_env": None,
        "metrics_start": 0.0,
        "module_max_workers_source": "default",
        "max_workers_source": "default",
        "global_config_exists": False,
        "home_of_its_own": True,
        "maintenance_auto": "false\n",
    }
