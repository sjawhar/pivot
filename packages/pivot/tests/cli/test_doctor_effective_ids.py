from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING

from pivot.cli import cli
from tests import helpers

if TYPE_CHECKING:
    import pathlib

    import click.testing
    import pytest


def test_doctor_asks_the_effective_user_whether_it_can_write_the_cache(
    runner: click.testing.CliRunner,
    set_project_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In a process whose real user may write in the cache directory and whose effective user
    may not, the cache's writes, which take the effective user's access, would fail: `pivot
    doctor` reports the cache directory unwritable, an error."""
    cache_dir = set_project_root / ".pivot" / "cache"
    cache_dir.mkdir(parents=True)
    helpers.access_as_a_setuid_process(monkeypatch, cache_dir, os.W_OK, effective_may=False)

    result = runner.invoke(cli, ["doctor", "--json"])

    events = [json.loads(line) for line in result.output.splitlines() if line]
    (check,) = [
        event for event in events if event["type"] == "check" and event["name"] == "cache_directory"
    ]
    assert (check["status"], check["details"]) == (
        "error",
        {"exists": True, "writable": False},
    ), check
    assert result.exit_code == 1, result.output
