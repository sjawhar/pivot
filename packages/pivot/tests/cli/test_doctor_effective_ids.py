from __future__ import annotations

import functools
import json
import os
from typing import TYPE_CHECKING

from pivot.cli import cli

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable

    import click.testing
    import pytest


def _helper_access_of_a_setuid_process(
    refused: pathlib.Path,
    access: Callable[..., bool],
    path: str | os.PathLike[str],
    mode: int,
    *,
    dir_fd: int | None = None,
    effective_ids: bool = False,
    follow_symlinks: bool = True,
) -> bool:
    """``os.access`` in a setuid program whose real user may write in the directory ``refused``
    and whose effective user, the one its writes take, may not; every other answer is the
    disk's. Only root can give a test process two such users."""
    if os.path.realpath(path) == os.path.realpath(refused) and mode & os.W_OK:
        return not effective_ids
    return access(
        path, mode, dir_fd=dir_fd, effective_ids=effective_ids, follow_symlinks=follow_symlinks
    )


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
    monkeypatch.setattr(
        os, "access", functools.partial(_helper_access_of_a_setuid_process, cache_dir, os.access)
    )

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
