"""``excused`` in the settings: what each line of it must say, and how the commands write it."""

from __future__ import annotations

import pathlib
from typing import TYPE_CHECKING, Any

import pytest
import yaml

from pivot import cli, config, exceptions
from tests import conftest

if TYPE_CHECKING:
    import click.testing

_WHY = "only names the build"
_NO_REASON = "the reason is missing: say why a change of it starts no stage"
_NO_NAME = (
    "names neither a variable nor an absolute path; name a file of the project in .pivotignore"
)


def _helper_refusal(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, name: str, why: object
) -> tuple[str, str]:
    """What is said of the line ``name: why``: by ``pivot config set``, where a command line can
    give it, and by a command that reads it. ``{root}`` in ``name`` is the project."""
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        name = name.format(root=root)
        file = root / ".pivot" / "config.yaml"
        told = ""
        if isinstance(why, str):
            done = runner.invoke(cli.cli, ["config", "set", f"excused.{name}", why])
            assert done.exit_code == 1, "it wrote a line that every command refuses"
            assert not file.exists() or not yaml.safe_load(file.read_text())
            told = done.stderr.removeprefix(f"Error: 'excused.{name}': ").rstrip("\n")
        file.write_text(yaml.safe_dump({"excused": {"OTHER": _WHY, name: why}}))
        with pytest.raises(exceptions.ConfigValidationError) as raised:
            config.get_excused()
        begin = f"Invalid config excused.{name} in {file}: {why!r}; "
        read = str(raised.value)
        assert read.startswith(begin), read
        return told.replace(str(root), "{root}"), read.removeprefix(begin).replace(
            str(root), "{root}"
        )


@pytest.mark.parametrize("why", ["", "  ", "\n"], ids=["empty", "blank", "a-line-break"])
@pytest.mark.parametrize("name", ["BUILD_ID", "/etc/some.conf"], ids=["a-variable", "a-file"])
def test_excuse_needs_a_reason(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, name: str, why: str
) -> None:
    assert _helper_refusal(runner, tmp_path, name, why) == (_NO_REASON, _NO_REASON)


def test_excuse_with_nothing_behind_its_name_needs_a_reason(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """``BUILD_ID:`` alone is the likely way to forget it."""
    assert _helper_refusal(runner, tmp_path, "BUILD_ID", None)[1] == _NO_REASON


@pytest.mark.parametrize(
    ("name", "rule"),
    [
        pytest.param(
            "{root}/table.yaml",
            "{root}/table.yaml lies in the project: name it in .pivotignore instead",
            id="in-the-project",
        ),
        pytest.param(
            "{root}",
            "{root} lies in the project: name it in .pivotignore instead",
            id="the-project",
        ),
        pytest.param("table.yaml", f"'table.yaml' {_NO_NAME}", id="a-relative-file"),
        pytest.param("../table", f"'../table' {_NO_NAME}", id="a-relative-path"),
        pytest.param("BUILD_ID=1", f"'BUILD_ID=1' {_NO_NAME}", id="a-variable-and-its-value"),
        pytest.param(
            "{root}/../table.yaml",
            "pivot names this path another way: write {above}/table.yaml",
            id="by-way-of-the-project",
        ),
        pytest.param(
            "/etc/app/",
            "pivot names this path another way: write /etc/app",
            id="a-slash-at-the-end",
        ),
    ],
)
def test_excuse_names_a_variable_or_a_path_outside_the_project(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, name: str, rule: str
) -> None:
    told = _helper_refusal(runner, tmp_path, name, _WHY)
    assert told[0] == told[1]
    assert told[0] == rule.replace("{above}", str(tmp_path))


@pytest.mark.parametrize(
    "name", ["BUILD_ID", "/etc/some.conf.d/a.b"], ids=["a-variable", "a-path-with-periods"]
)
def test_excuse_is_set_shown_and_removed_by_its_whole_name(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, name: str
) -> None:
    key = f"excused.{name}"
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        file = root / ".pivot" / "config.yaml"
        told = [
            runner.invoke(cli.cli, ["config", *args], catch_exceptions=False).output
            for args in (["set", key, _WHY], ["get", key], ["get", "--local", key], ["list"])
        ]
        assert told[:3] == [
            f"Set {key} = {_WHY} in local config\n",
            f"{key} = {_WHY} (local)\n",
            f"{key} = {_WHY} (local)\n",
        ]
        assert f"{key} = {_WHY} (local)\n" in told[3]
        assert yaml.safe_load(file.read_text()) == {"excused": {name: _WHY}}
        assert config.get_excused() == {name: _WHY}

        runner.invoke(cli.cli, ["config", "unset", key], catch_exceptions=False)
        assert config.get_excused() == {}


def test_excuse_that_is_refused_can_be_removed(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        written: dict[str, Any] = {"excused": {"table.yaml": _WHY}}
        (root / ".pivot" / "config.yaml").write_text(yaml.safe_dump(written))
        done = runner.invoke(cli.cli, ["config", "unset", "excused.table.yaml"])
        assert done.output == "Removed excused.table.yaml from local config\n"
        assert config.get_excused() == {}


def test_excuses_of_both_config_files_count(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """As remotes do: each line of its own, and the project's where both have one name."""
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        ours = pathlib.Path.home() / ".config" / "pivot" / "config.yaml"
        ours.parent.mkdir(parents=True, exist_ok=True)
        ours.write_text(yaml.safe_dump({"excused": {"HOST": "of each machine", "BUILD_ID": "no"}}))
        (root / ".pivot" / "config.yaml").write_text(
            yaml.safe_dump({"excused": {"BUILD_ID": _WHY}})
        )
        assert config.get_excused() == {"HOST": "of each machine", "BUILD_ID": _WHY}
