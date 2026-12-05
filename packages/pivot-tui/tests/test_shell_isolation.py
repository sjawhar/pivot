"""pivot-tui's test process reads none of the shell's Pivot settings.

pivot's ``tests/test_conftest.py`` runs this test in a child pytest from a configured shell, as CI
runs this suite (``packages/pivot-tui`` its rootdir), and checks the report it writes.
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
from typing import TYPE_CHECKING

from pivot import cli, config_files, metrics
from pivot.config import io as config_io

if TYPE_CHECKING:
    import click.testing

# pivot-tui's conftest loads pivot's tests/shell_isolation.py under this name before any test
# module is imported.
_shell_isolation = sys.modules["pivot_tests_shell_isolation"]


def test_a_pivot_command_in_the_test_process_reads_no_shell_setting(
    runner: click.testing.CliRunner, pipeline_dir: pathlib.Path
) -> None:
    """``pivot checkout`` runs in this process and registers its project in the cache it links
    from (``config.register_cache_use``); this process holds none of the shell's Pivot settings.

    With ``SHELL_ISOLATION_REPORT`` set (pivot's outer test sets it) it first writes what it saw
    there as JSON.
    """
    result = runner.invoke(cli.cli, ["checkout"])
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
        "max_workers_source": config_io.get_config_value("core.max_workers")[1].value,
        "global_config_exists": config_files.get_global_config_path().exists(),
        "maintenance_auto": maintenance.stdout,
    }
    report = os.environ.get("SHELL_ISOLATION_REPORT")
    if report:
        pathlib.Path(report).write_text(json.dumps(observed))

    assert result.exit_code == 0, f"{result.output}{result.exception!r}"
    assert observed == {
        "pivot_variables": {
            key: os.environ[key]
            for key in _shell_isolation.SHELL_VARIABLES_KEPT
            if key in os.environ
        },
        "virtual_env": None,
        "metrics_start": 0.0,
        "max_workers_source": "default",
        "global_config_exists": False,
        "maintenance_auto": "false\n",
    }
