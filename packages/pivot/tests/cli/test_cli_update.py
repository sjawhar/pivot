from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from pivot import cli
from pivot.storage import track
from tests.cli import terminal_cases

if TYPE_CHECKING:
    import pathlib

    from click.testing import CliRunner


# =============================================================================
# Invalid explicit targets
# =============================================================================


@pytest.mark.parametrize(
    ("name", "visible"),
    [
        pytest.param("local.csv", "local.csv", id="plain"),
        pytest.param(
            terminal_cases.HOSTILE_NAME, terminal_cases.VISIBLE_NAME, id="terminal-controls"
        ),
        pytest.param(terminal_cases.FRAGMENT, terminal_cases.VISIBLE_FRAGMENT, id="line-breaks"),
    ],
)
def test_cli_update_rejects_non_import_without_changing_files(
    runner: CliRunner,
    pipeline_dir: pathlib.Path,
    name: str,
    visible: str,
) -> None:
    data_path = pipeline_dir / name
    data_path.write_bytes(b"local content")
    pvt_path = track.get_pvt_path(data_path)
    track.write_pvt_file(
        pvt_path, track.PvtData(path=name, hash="cafebabe", size=len(b"local content"))
    )
    before = pvt_path.read_bytes()

    result = runner.invoke(cli.cli, ["update", name])

    assert result.exit_code == 1, result.output
    assert str(pipeline_dir / (visible + ".pvt")) in result.stderr
    assert "Not an import" in result.stderr
    assert result.stdout == ""
    assert "\x1b" not in result.stderr
    assert "\u202e" not in result.stderr
    assert data_path.read_bytes() == b"local content"
    assert pvt_path.read_bytes() == before


# =============================================================================
# No imports found
# =============================================================================


def test_cli_update_no_imports_found(
    runner: CliRunner,
    pipeline_dir: pathlib.Path,
) -> None:
    """Implicit discovery with only ordinary tracked files succeeds without changing them."""
    data_path = pipeline_dir / "local.csv"
    data_path.write_bytes(b"local content")
    pvt_path = track.get_pvt_path(data_path)
    track.write_pvt_file(
        pvt_path, track.PvtData(path=data_path.name, hash="cafebabe", size=len(b"local content"))
    )
    before = pvt_path.read_bytes()

    result = runner.invoke(cli.cli, ["update"])

    assert result.exit_code == 0, result.output
    assert "No imports found to update." in result.stdout
    assert result.stderr == ""
    assert data_path.read_bytes() == b"local content"
    assert pvt_path.read_bytes() == before
