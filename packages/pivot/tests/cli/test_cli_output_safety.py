"""CLI output never leaks a URL credential, a raw control character or a bare ``Infinity``.

Each test drives a real command through ``cli.cli``, or the writer behind one (the JSONL sink,
the agent RPC, the console report), with a value that an attacker controls: a credential in a
repository or remote URL or in a reason or error text, an ESC byte in a ``.pvt`` revision, and a
non-finite ``StageParams`` float.
"""

from __future__ import annotations

import ast
import contextlib
import functools
import io
import json
import logging
import math
import pathlib
import re
import subprocess
import sys
import time
from typing import TYPE_CHECKING, Annotated, NamedTuple, cast
from unittest.mock import AsyncMock, MagicMock, patch

import anyio
import click.testing
import hypothesis
import pytest
import rich.console
import yaml
from hypothesis import strategies as st

from conftest import init_git_repo, isolated_pivot_dir
from pivot import (
    cli,
    compose,
    config,
    display,
    exceptions,
    hooks,
    import_artifact,
    loaders,
    project,
    run_history,
    skip,
)
from pivot import status as status_mod
from pivot.cli import _run_common, console
from pivot.cli import status as status_cli
from pivot.engine import agent_rpc, sinks
from pivot.engine import types as engine_types
from pivot.executor import commit as commit_mod
from pivot.remote import config as remote_config
from pivot.remote import sync as transfer
from pivot.storage import state, track
from pivot.types import StageExplanation, StageStatus
from tests import helpers

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterator, Mapping

    from pytest_mock import MockerFixture

_SECRET = "SECRETTOKEN123"
_CREDENTIAL_URL = f"https://user:{_SECRET}@host.example/repo.git"
_REDACTED_URL = "https://***@host.example/repo.git"
_ESC_REV = "main\x1b[31m"
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")

_PARAMS_PIPELINE = """\
from __future__ import annotations

from pivot.compose import Pipeline, stage
from pivot.stage_def import StageParams


class TrainParams(StageParams):
    threshold: float = THRESHOLD


@stage
def train(input_file: str, params: TrainParams) -> str:
    return f"{input_file.strip()}:{params.threshold}"


with Pipeline("demo") as pipeline:
    train(pipeline.input("input.txt"), params=TrainParams())
"""


def _refuse(name: str) -> object:
    raise ValueError(f"non-standard JSON constant {name}")


def _strict_loads(text: str) -> object:
    """Parse as an RFC 8259 parser does: a bare Infinity, -Infinity or NaN is refused."""
    return json.loads(text, parse_constant=_refuse)


def _write_import_pvt(root: pathlib.Path, repo: str, rev: str) -> None:
    """Write ``total.txt`` and the ``.pvt`` of an import of it from ``repo`` at ``rev``."""
    data_path = root / "total.txt"
    data_path.write_text("v1\n")
    track.write_pvt_file(
        track.get_pvt_path(data_path),
        track.PvtData(
            path="total.txt",
            hash="0123456789abcdef",
            size=3,
            source=track.ImportSource(
                repo=repo,
                rev=rev,
                rev_lock="abc123def4567890abc123def4567890abc123de",
                stage="smoke/total",
                path="smoke/total",
                remote="s3://bucket/cache",
            ),
        ),
    )


def _fail_import_check(mocker: MockerFixture, repo: str, rev: str) -> None:
    """Make the import update check fail the way an unreachable repository does."""
    mocker.patch.object(
        import_artifact,
        "check_for_update",
        new=AsyncMock(
            side_effect=Exception(f"Cannot resolve ref '{rev}' from {repo}"),
        ),
    )


def _write_remote_config(root: pathlib.Path, url: str) -> None:
    (root / ".pivot").mkdir(exist_ok=True)
    (root / ".pivot" / "config.yaml").write_text(
        yaml.safe_dump({"remotes": {"origin": url}, "default_remote": "origin"})
    )


# A cache directory whose name holds ESC: the config model accepts it, and every command reads it
_ESC_CACHE_DIR = "ca\x1b[31mche"


def _write_cache_dir_config(root: pathlib.Path, cache_dir: str) -> None:
    (root / ".pivot").mkdir(exist_ok=True)
    (root / ".pivot" / "config.yaml").write_text(yaml.safe_dump({"cache": {"dir": cache_dir}}))


# =============================================================================
# URL credentials
# =============================================================================


@pytest.mark.parametrize("output_json", [False, True], ids=["text", "json"])
def test_status_check_imports_hides_the_credential_of_an_import_url(
    runner: click.testing.CliRunner,
    mock_discovery: object,
    mocker: MockerFixture,
    output_json: bool,
) -> None:
    """The credential of a `.pvt` repository URL reaches neither stream, in either format."""
    root = project.get_project_root()
    _write_import_pvt(root, _CREDENTIAL_URL, "main")
    _fail_import_check(mocker, _CREDENTIAL_URL, "main")

    argv = ["status", "--check-imports", *(["--json"] if output_json else [])]
    result = runner.invoke(cli.cli, argv)

    assert result.exit_code == 0, result.output
    assert _SECRET not in result.stdout, result.stdout
    assert _SECRET not in result.stderr, result.stderr
    assert _REDACTED_URL in result.stdout + result.stderr, result.stdout + result.stderr


def test_status_check_imports_warning_hides_the_credential(
    runner: click.testing.CliRunner,
    mock_discovery: object,
    mocker: MockerFixture,
) -> None:
    """The warning on stderr names the import and its redacted URL."""
    root = project.get_project_root()
    _write_import_pvt(root, _CREDENTIAL_URL, "main")
    _fail_import_check(mocker, _CREDENTIAL_URL, "main")

    result = runner.invoke(cli.cli, ["status", "--check-imports", "--json"])

    assert result.exit_code == 0, result.output
    assert "Failed to check import total.txt" in result.stderr, result.stderr
    assert _REDACTED_URL in result.stderr, result.stderr


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param(["remote", "list"], id="remote-list"),
        pytest.param(["config", "list"], id="config-list-text"),
        pytest.param(["config", "list", "--json"], id="config-list-json"),
    ],
)
def test_a_credentialed_remote_url_is_refused_without_its_credential(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, argv: list[str]
) -> None:
    """A remote URL takes no user-info, so a command that reads the merged config refuses a
    credentialed one, naming it with its credential hidden, in either format."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        _write_remote_config(cwd, f"s3://key:{_SECRET}@hidden-bucket/hidden-prefix")

        result = runner.invoke(cli.cli, argv)

    assert result.exit_code == 1, result.output
    assert _SECRET not in result.output, result.output
    assert "s3://***" in result.output, result.output
    assert "hidden-bucket" not in result.output, result.output


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param(["config", "get", "remotes.origin"], id="get-text"),
        pytest.param(["config", "get", "remotes.origin", "--json"], id="get-json"),
    ],
)
def test_config_get_hides_the_credential_of_a_remote_url(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, argv: list[str]
) -> None:
    """Raw inspection exits 0 while showing a refused remote URL by its scheme alone."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        _write_remote_config(cwd, f"s3://key:{_SECRET}@hidden-bucket/hidden-prefix")

        result = runner.invoke(cli.cli, argv)

    assert result.exit_code == 0, result.output
    assert _SECRET not in result.output, result.output
    assert "s3://***" in result.stdout, result.stdout
    assert "hidden-bucket" not in result.stdout, result.stdout


@pytest.mark.parametrize(
    "url",
    [
        pytest.param(f"ftp://key:{_SECRET}@bucket/prefix", id="bad-scheme"),
        pytest.param(f"s3://key:{_SECRET}@bucket/prefix", id="user-info"),
    ],
)
def test_config_set_refuses_an_invalid_url_without_echoing_its_credential(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, url: str
) -> None:
    """The error of a refused remote URL hides the credential it carries, and nothing is
    stored."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        config_file = cwd / ".pivot" / "config.yaml"
        result = runner.invoke(cli.cli, ["config", "set", "remotes.origin", url])
        stored = config_file.read_text() if config_file.exists() else ""

    assert result.exit_code != 0
    assert _SECRET not in result.output, result.output
    assert _SECRET not in stored, stored


def test_get_remote_status_hides_the_credential_of_the_remote_url(
    set_project_root: pathlib.Path, mocker: MockerFixture
) -> None:
    """The remote URL that status reports is redacted at its source."""
    url = f"s3://key:{_SECRET}@bucket/prefix"
    remote = mocker.MagicMock()
    remote.url = url
    remote.list_hashes = mocker.AsyncMock(return_value=set[str]())
    mocker.patch.object(remote_config, "list_remotes", return_value={"origin": url})
    mocker.patch.object(transfer, "create_remote_from_name", return_value=(remote, "origin"))
    mocker.patch.object(remote_config, "get_remote_url", return_value=url)

    result = status_mod.get_remote_status(
        None, set_project_root / ".pivot" / "cache", mocker.Mock(return_value=0)
    )

    assert result["url"] == "s3://***@bucket/prefix"


def test_doctor_refuses_a_credentialed_remote_url_without_its_credential(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """`pivot doctor --remote` refuses a credentialed remote URL, in text and in its JSONL
    stream, with the credential hidden."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        _write_remote_config(cwd, f"s3://key:{_SECRET}@hidden-bucket/hidden-prefix")

        text = runner.invoke(cli.cli, ["doctor", "--remote"])
        jsonl = runner.invoke(cli.cli, ["doctor", "--remote", "--json"])

    for result in (text, jsonl):
        assert result.exit_code == 1, result.output
        assert _SECRET not in result.output, result.output
        assert "s3://***" in result.output, result.output
        assert "hidden-bucket" not in result.output, result.output


# =============================================================================
# Control characters
# =============================================================================


def test_status_check_imports_escapes_control_characters_in_text_and_the_warning(
    runner: click.testing.CliRunner,
    mock_discovery: object,
    mocker: MockerFixture,
) -> None:
    """An ESC byte in a `.pvt` revision reaches the terminal as visible text, not as an escape."""
    root = project.get_project_root()
    _write_import_pvt(root, "https://host.example/repo.git", _ESC_REV)
    _fail_import_check(mocker, "https://host.example/repo.git", _ESC_REV)

    result = runner.invoke(cli.cli, ["status", "--check-imports"])

    assert result.exit_code == 0, result.output
    assert _CONTROL.search(result.stdout) is None, repr(result.stdout)
    assert _CONTROL.search(result.stderr) is None, repr(result.stderr)
    assert "main\\x1b[31m" in result.stdout, result.stdout
    assert "main\\x1b[31m" in result.stderr, result.stderr


def test_status_check_imports_keeps_one_import_on_one_line(
    runner: click.testing.CliRunner,
    mock_discovery: object,
    mocker: MockerFixture,
) -> None:
    """A newline inside a `.pvt` value cannot forge a second line of the Imports section."""
    root = project.get_project_root()
    _write_import_pvt(root, "https://host.example/repo.git", "main\n  \u2713 fake.txt: up to date")
    _fail_import_check(
        mocker, "https://host.example/repo.git", "main\n  \u2713 fake.txt: up to date"
    )

    result = runner.invoke(cli.cli, ["status", "--check-imports"])

    assert result.exit_code == 0, result.output
    forged = [line for line in result.stdout.splitlines() if line.startswith("  \u2713 fake.txt")]
    assert forged == [], result.stdout
    assert "\\x0a" in result.stdout, result.stdout


def test_status_text_escapes_a_control_character_in_a_tracked_file_path(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """A tracked path read from a `.pvt` file is escaped in the Tracked Files section."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        data_path = cwd / "data.txt"
        data_path.write_text("x\n")
        track.write_pvt_file(
            track.get_pvt_path(data_path),
            track.PvtData(path="da\x1bta.txt", hash="0123456789abcdef", size=2),
        )

        result = runner.invoke(cli.cli, ["status", "--tracked-only", "--verbose"])

    assert result.exit_code in (0, 1), result.output
    assert _CONTROL.search(result.stdout) is None, repr(result.stdout)
    assert "da\\x1bta.txt" in result.stdout, result.stdout


def test_remote_list_escapes_a_control_character_in_a_remote_name(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """A remote name with a control character is not a valid name, so `remote list` fails as
    `config list` does; the error shows the refused name as `***`, never raw or escaped."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / ".pivot" / "config.yaml").write_text(
            yaml.safe_dump({"remotes": {"ori\x1b[31mgin": "s3://bucket/prefix"}})
        )

        result = runner.invoke(cli.cli, ["remote", "list"])

    assert result.exit_code == 1, result.output
    assert _CONTROL.search(result.output) is None, repr(result.output)
    assert "remotes.***" in result.output, result.output
    assert "Invalid remote name '***'" in result.output, result.output
    assert "31mgin" not in result.output, result.output


def test_config_list_escapes_a_control_character_in_a_config_value(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """A config value is escaped before `pivot config list` prints it."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        _write_cache_dir_config(cwd, _ESC_CACHE_DIR)

        result = runner.invoke(cli.cli, ["config", "list"])

    assert result.exit_code == 0, result.output
    assert _CONTROL.search(result.stdout) is None, repr(result.stdout)
    assert "cache.dir = ca\\x1b[31mche (local)" in result.stdout.splitlines(), result.stdout


def test_a_log_line_cannot_carry_a_control_character_to_the_terminal(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The CLI's log handler escapes every record, whichever module logged it: the warning that
    names a cache directory with no ignore file holds the ESC of that directory's name, and the
    terminal gets it escaped."""
    # The CLI's logging setup takes every handler off the root logger, caplog's among them
    monkeypatch.setattr(logging.getLogger("pivot"), "handlers", [caplog.handler])
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        _write_cache_dir_config(cwd, _ESC_CACHE_DIR)
        (cwd / _ESC_CACHE_DIR).mkdir()
        (cwd / "data.txt").write_text("data\n")

        result = runner.invoke(cli.cli, ["--verbose", "track", "data.txt"])

    held = [record.getMessage() for record in caplog.records if "\x1b" in record.getMessage()]
    assert held != [], "No record held the control character, so the handler escaped nothing"
    assert _CONTROL.search(result.stderr) is None, repr(result.stderr)
    assert "ca\\x1b[31mche has no .gitignore" in result.stderr, result.stderr


def test_an_error_message_cannot_carry_a_control_character_to_the_terminal(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """A refused command's message is escaped, wherever the value in it came from."""
    with isolated_pivot_dir(runner, tmp_path):
        result = runner.invoke(cli.cli, ["config", "get", "re\x1b[31mmotes.origin"])

    assert result.exit_code != 0
    assert _CONTROL.search(result.output) is None, repr(result.output)
    assert "re\\x1b[31mmotes.origin" in result.output, result.output


# =============================================================================
# Non-finite floats in --json
# =============================================================================


def _prepare_non_finite_params(
    runner: click.testing.CliRunner, cwd: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Record a run whose float parameter is ``inf``, commit it, then set finite values.

    The commit gives ``status --explain``, ``params diff`` and ``metrics diff`` a non-finite
    old value to report.
    """
    init_git_repo(cwd, monkeypatch)
    (cwd / "data" / "raw").mkdir(parents=True)
    (cwd / "data" / "raw" / "input.txt").write_text("hello\n")
    (cwd / "pipeline.py").write_text(_PARAMS_PIPELINE.replace("THRESHOLD", 'float("inf")'))
    (cwd / "metrics.json").write_text('{"loss": Infinity}')

    repro = runner.invoke(cli.cli, ["repro"])
    assert repro.exit_code == 0, repro.output

    subprocess.run(["git", "add", "-A"], cwd=cwd, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "run"], cwd=cwd, check=True, capture_output=True)

    (cwd / "pipeline.py").write_text(_PARAMS_PIPELINE.replace("THRESHOLD", "0.5"))
    (cwd / "metrics.json").write_text('{"loss": 1.0}')


@pytest.fixture(scope="module")
def projects(tmp_path_factory: pytest.TempPathFactory) -> helpers.SharedProjects:
    return helpers.SharedProjects(tmp_path_factory, "cli-output-safety-projects")


def _non_finite_project(directory: pathlib.Path) -> None:
    """``_prepare_non_finite_params``'s project in ``directory``, made as ``isolated_pivot_dir``
    makes a project: with ``directory`` the working directory and the project root found there."""
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.chdir(directory)
            (directory / ".pivot").mkdir()
            (directory / ".git").mkdir()
            project._project_root_cache = None
            _prepare_non_finite_params(click.testing.CliRunner(), directory, patch)
    finally:
        project._project_root_cache = None


@contextlib.contextmanager
def _non_finite_params(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, projects: helpers.SharedProjects
) -> Iterator[pathlib.Path]:
    """``isolated_pivot_dir`` holding a copy of ``_non_finite_project``'s project, built once a
    session."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        for made in (".pivot", ".git"):
            (cwd / made).rmdir()
        projects.copy("non-finite-params", _non_finite_project, cwd)
        yield cwd


@pytest.mark.parametrize(
    ("argv", "exit_code"),
    [
        pytest.param(["status", "--json"], 0, id="status"),
        pytest.param(["status", "--explain", "--json"], 0, id="status-explain"),
        pytest.param(["params", "show", "--json"], 0, id="params-show"),
        pytest.param(["params", "diff", "--json"], 0, id="params-diff"),
        pytest.param(["metrics", "show", "metrics.json", "--json"], 0, id="metrics-show"),
        pytest.param(["metrics", "diff", "metrics.json", "--json"], 0, id="metrics-diff"),
        # `plots diff` is left out: it writes only paths, hashes and change types, so no float
        # reaches it, and its encoder is the shared `show/common.format_json`.
        pytest.param(["repro", "--dry-run", "--json"], 0, id="repro-dry-run"),
        # The stage's code changed after the recorded run, so verify reports it and exits 1.
        pytest.param(["verify", "--json"], 1, id="verify"),
        pytest.param(["list", "--json"], 0, id="list"),
        pytest.param(["history", "--json"], 0, id="history"),
        pytest.param(["show", "--json"], 0, id="history-show"),
        pytest.param(["config", "list", "--json"], 0, id="config-list"),
        pytest.param(["config", "get", "core.max_workers", "--json"], 0, id="config-get"),
        # Nothing matches, so check-ignore exits 1; its document is still one strict JSON text.
        pytest.param(["check-ignore", ".pivot/cache", "--json"], 1, id="check-ignore"),
    ],
)
def test_json_output_with_a_non_finite_param_parses_strictly(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    projects: helpers.SharedProjects,
    argv: list[str],
    exit_code: int,
) -> None:
    """Every `--json` command writes one document a strict RFC 8259 parser accepts."""
    with _non_finite_params(runner, tmp_path, projects):
        result = runner.invoke(cli.cli, argv)

    assert result.exit_code == exit_code, result.output
    assert _strict_loads(result.stdout) is not None, result.stdout


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param(["status", "--explain", "--json"], id="status-explain"),
        pytest.param(["params", "diff", "--json"], id="params-diff"),
        pytest.param(["metrics", "diff", "metrics.json", "--json"], id="metrics-diff"),
    ],
)
def test_json_output_names_the_non_finite_value_as_a_string(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    projects: helpers.SharedProjects,
    argv: list[str],
) -> None:
    """The recorded ``inf`` reads as the quoted name Python used to write bare."""
    with _non_finite_params(runner, tmp_path, projects):
        result = runner.invoke(cli.cli, argv)

    assert result.exit_code == 0, result.output
    assert '"Infinity"' in result.stdout, result.stdout


def test_status_explain_json_names_the_non_finite_old_value(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, projects: helpers.SharedProjects
) -> None:
    """`status --explain --json` reports the recorded ``inf`` as the string ``"Infinity"``."""
    with _non_finite_params(runner, tmp_path, projects):
        result = runner.invoke(cli.cli, ["status", "--explain", "--json"])

    assert result.exit_code == 0, result.output
    document = _strict_loads(result.stdout)
    assert isinstance(document, dict)
    changes = [change for stage in document["stages"] for change in stage["param_changes"]]
    assert [(c["key"], c["old_value"], c["new_value"]) for c in changes] == [
        ("threshold", "Infinity", 0.5)
    ], result.stdout


def test_params_show_json_writes_a_non_finite_default_as_a_string(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """A stage whose parameter is ``-inf`` in the workspace reads back as ``"-Infinity"``."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "data" / "raw").mkdir(parents=True)
        (cwd / "data" / "raw" / "input.txt").write_text("hello\n")
        (cwd / "pipeline.py").write_text(_PARAMS_PIPELINE.replace("THRESHOLD", 'float("-inf")'))

        result = runner.invoke(cli.cli, ["params", "show", "--json"])

    assert result.exit_code == 0, result.output
    assert _strict_loads(result.stdout) == {"demo/train": {"threshold": "-Infinity"}}


def test_metrics_json_writes_a_non_finite_metric_as_a_string(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """A metric file holding ``Infinity`` is reported in a form a strict parser accepts."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "data" / "raw").mkdir(parents=True)
        (cwd / "data" / "raw" / "input.txt").write_text("hello\n")
        (cwd / "pipeline.py").write_text(_PARAMS_PIPELINE.replace("THRESHOLD", "0.5"))
        (cwd / "metrics.json").write_text('{"loss": Infinity}')

        result = runner.invoke(cli.cli, ["metrics", "show", "metrics.json", "--json"])

    assert result.exit_code == 0, result.output
    assert _strict_loads(result.stdout) == {"metrics.json": {"loss": "Infinity"}}


def test_doctor_jsonl_parses_strictly(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """Every line of the JSONL stream is one strict JSON document."""
    with isolated_pivot_dir(runner, tmp_path):
        result = runner.invoke(cli.cli, ["doctor", "--json"])

    assert [_strict_loads(line) for line in result.stdout.splitlines()] != []


# =============================================================================
# One encoder behind every JSON writer
# =============================================================================


_OUTPUT_MODULES = ("cli", "show", "engine/agent_rpc.py")


def _json_dumps_calls(path: pathlib.Path) -> list[str]:
    """Every ``json.dumps``/``json.dump`` call in ``path``, as ``file:line``."""
    tree = ast.parse(path.read_text())
    found = list[str]()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if (
            isinstance(func, ast.Attribute)
            and func.attr in {"dumps", "dump"}
            and isinstance(func.value, ast.Name)
            and func.value.id == "json"
        ):
            found.append(f"{path}:{node.lineno}")
    return found


def test_no_output_module_calls_json_dumps_directly() -> None:
    """Every writer goes through ``display.to_json``, which has ``allow_nan=False`` behind it.

    A direct ``json.dumps`` would write a bare ``Infinity`` again, which a strict RFC 8259
    parser refuses.
    """
    source_root = pathlib.Path(__file__).resolve().parents[2] / "src" / "pivot"
    offenders = list[str]()
    for name in _OUTPUT_MODULES:
        target = source_root / name
        files = sorted(target.rglob("*.py")) if target.is_dir() else [target]
        for path in files:
            offenders.extend(_json_dumps_calls(path))

    assert offenders == [], f"use display.to_json instead: {offenders}"


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param(["repro", "--jsonl"], id="repro"),
        pytest.param(["run", "demo/train", "--jsonl"], id="run"),
    ],
)
def test_jsonl_stream_parses_strictly(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
) -> None:
    """Every line of a JSONL stream is one document a strict parser accepts."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        _prepare_non_finite_params(runner, cwd, monkeypatch)

        result = runner.invoke(cli.cli, argv)

    assert result.exit_code == 0, result.output
    lines = [_strict_loads(line) for line in result.stdout.splitlines() if line.strip()]
    assert lines != [], result.stdout


def test_agent_rpc_encodes_a_non_finite_param_as_a_string() -> None:
    """The RPC the TUI reads carries a non-finite parameter as a string, not bare."""
    message = {"jsonrpc": "2.0", "id": 1, "result": {"param_changes": [{"old_value": math.inf}]}}

    line = agent_rpc._encode_wire(message)

    assert _strict_loads(line.decode()) == {
        "jsonrpc": "2.0",
        "id": 1,
        "result": {"param_changes": [{"old_value": "Infinity"}]},
    }


# =============================================================================
# The boundaries change nothing else
# =============================================================================


def test_a_multi_line_pivot_error_keeps_its_line_breaks(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """A pivot error whose own layout is several lines prints exactly those lines."""
    with isolated_pivot_dir(runner, tmp_path):
        result = runner.invoke(cli.cli, ["list"])

    assert result.exit_code != 0
    assert "Error: No pipeline definition found.\n" in result.output, repr(result.output)
    assert "\nThis command requires a pipeline to be defined in one of:\n" in result.output, repr(
        result.output
    )
    assert "\n  - pipeline.py" in result.output, repr(result.output)


def test_the_log_formatter_keeps_a_record_byte_for_byte(caplog: pytest.LogCaptureFixture) -> None:
    """A composed record with no outside control character and no credential formats as the plain
    formatter does.

    The traceback of an ``exc_info`` record keeps its line breaks too.
    """
    try:
        raise ValueError("a plain failure")
    except ValueError:
        record = logging.LogRecord(
            "pivot.test",
            logging.ERROR,
            __file__,
            1,
            display.compose("something failed:\n  on two lines"),
            None,
            sys.exc_info(),
        )
    safe = cli._SafeFormatter("%(message)s")
    plain = logging.Formatter("%(message)s")

    assert safe.format(record) == plain.format(record)
    assert "Traceback (most recent call last):" in safe.format(record)
    assert "ValueError: a plain failure" in safe.format(record)


def test_the_log_formatter_hides_a_credential_and_escapes_a_control_character() -> None:
    """The same formatter still rewrites the two things it exists for."""
    record = logging.LogRecord(
        "pivot.test",
        logging.WARNING,
        __file__,
        1,
        "cloning %s at %s",
        (_CREDENTIAL_URL, _ESC_REV),
        None,
    )

    formatted = cli._SafeFormatter("%(message)s").format(record)

    assert formatted == f"cloning {_REDACTED_URL} at main\\x1b[31m"


# =============================================================================
# URL credentials in reasons and error texts
# =============================================================================


class _Row(NamedTuple):
    """A reason or error text a writer is given, what every JSON writer prints for it (its URL
    user-info hidden, every other byte kept), and the substrings no writer may print anywhere."""

    text: str
    expected: str
    secrets: tuple[str, ...]


class _Absent(NamedTuple):
    """No reason or error text at all where a writer takes one (``error: null``)."""

    text: None = None
    expected: None = None
    secrets: tuple[str, ...] = ()


# A password with a carriage return in it: escaping or redacting must not leave part of it shown
_CR_SECRET = "se\rcret"

# A run of scheme characters as long as a large message, alone and before a URL: a search that
# tries a scheme at each letter of the run takes time in the square of the run's length
_LONG_RUN = "a" * 200_000
_LONG_ROWS = [
    pytest.param(_Row(_LONG_RUN, _LONG_RUN, ()), id="long-scheme-run"),
    pytest.param(
        _Row(f"{_LONG_RUN} https://u:p@h/x", f"{_LONG_RUN} https://***@h/x", ("u:p@",)),
        id="long-scheme-run-before-url",
    ),
]

_ROWS = [
    pytest.param(
        _Row(
            "cannot reach s3://key:secret@bucket/p",
            "cannot reach s3://***@bucket/p",
            ("key:secret",),
        ),
        id="user-and-password",
    ),
    pytest.param(
        _Row(
            "clone https://tok@host/r.git failed",
            "clone https://***@host/r.git failed",
            ("tok@",),
        ),
        id="user-only",
    ),
    pytest.param(_Row("https://:tok@host/r", "https://***@host/r", (":tok@",)), id="password-only"),
    pytest.param(_Row("https://@host/r", "https://***@host/r", ()), id="empty-user-info"),
    pytest.param(
        _Row(
            "a https://u:p@h1/x b s3://k:s@h2/y",
            "a https://***@h1/x b s3://***@h2/y",
            ("u:p@", "k:s@"),
        ),
        id="two-urls",
    ),
    pytest.param(
        _Row(
            "  raise RuntimeError('s3://k:s@h/p')\nRuntimeError: s3://k:s@h/p",
            "  raise RuntimeError('s3://***@h/p')\nRuntimeError: s3://***@h/p",
            ("k:s@",),
        ),
        id="source-line-and-last-line",
    ),
    pytest.param(
        _Row(f"https://user:{_CR_SECRET}@host/x", "https://***@host/x", ("cret", "user:")),
        id="control-character-in-credential",
    ),
    pytest.param(
        _Row("https://host/p?token=abc", "https://host/p?token=abc", ()), id="token-in-query"
    ),
    pytest.param(_Row("s3://bucket/p", "s3://bucket/p", ()), id="s3-url-without-user-info"),
    pytest.param(
        _Row("https://host/r.git", "https://host/r.git", ()), id="https-url-without-user-info"
    ),
    pytest.param(
        _Row("RuntimeError: plain failure", "RuntimeError: plain failure", ()), id="no-url"
    ),
    pytest.param(_Row("git@github.com:org/r.git", "git@github.com:org/r.git", ()), id="scp-like"),
    pytest.param(_Row("mail a@b.example", "mail a@b.example", ()), id="mail-address"),
    pytest.param(_Row("https://host/a@b", "https://host/a@b", ()), id="at-in-path"),
    pytest.param(
        _Row("s3://key:secret@", "s3://***@", ("key:secret",)), id="no-host-after-user-info"
    ),
    pytest.param(_Row("://user:pw@host", "://user:pw@host", ()), id="no-scheme"),
    pytest.param(_Row("s3://key:se cret@b", "s3://key:se cret@b", ()), id="space-in-password"),
    # The authority keeps a line feed, as it keeps a carriage return, so a token read from a file
    # with its line feed stays hidden; a writer that escapes the line feed first hides the same
    pytest.param(
        _Row(
            "cannot reach https://api.example.com\nuser@corp denied",
            "cannot reach https://***@corp denied",
            (),
        ),
        id="url-at-line-end-then-at",
    ),
    pytest.param(_Row("", "", ()), id="empty"),
    *_LONG_ROWS,
]


def _one_line(text: str) -> str:
    """``text`` as a writer that escapes every control character, line breaks too, prints it."""
    return text.replace("\r", "\\x0d").replace("\n", "\\x0a")


def _explanation_error(message: str) -> str:
    """The reason status gives a stage whose explanation raised ``RuntimeError(message)``."""
    return f"Unexpected RuntimeError: {message}" if message else "Unexpected RuntimeError"


def _traceback_tail(message: str) -> str:
    """The last line of the traceback of ``RuntimeError(message)``, from the line break before it."""
    return f"\nRuntimeError: {message}\n" if message else "\nRuntimeError\n"


# The frame of the stage function in the traceback a failed stage reports, then its source line:
# the stage raises its message as a literal, so the message is in the source line too.
_STAGE_FRAME = re.compile(r'^  File "[^"\n]*pipeline\.py", line \d+, in leak$', re.MULTILINE)


def _source_line(message: str) -> str:
    """The source line of the stage that raises ``RuntimeError(message)``, with its line breaks."""
    return f"\n    raise RuntimeError({message!r})\n"


_LEAK_PIPELINE = """\
from __future__ import annotations

from pivot.compose import Pipeline, stage


@stage
def leak() -> str:
    BODY


with Pipeline("demo") as pipeline:
    leak()
"""

_RUN_ID = "20260101_120000_leak0001"


def _jsonl_leak_reasons(stdout: str) -> list[object]:
    """The ``reason`` of each ``stage_complete`` event of demo/leak in a JSONL stream."""
    records = [
        cast("dict[str, object]", _strict_loads(line)) for line in stdout.split("\n") if line
    ]
    return _reasons([r for r in records if r["type"] == "stage_complete"], "stage", "demo/leak")


def _reasons(records: object, name_key: str, name: str) -> list[object]:
    """The ``reason`` of each parsed JSON record in ``records`` whose ``name_key`` is ``name``."""
    return [
        record["reason"]
        for record in cast("list[dict[str, object]]", records)
        if record.get(name_key) == name
    ]


def _dig(document: object, *path: str | int) -> object:
    """The value at ``path`` in a parsed JSON ``document``."""
    for key in path:
        document = cast("Mapping[object, object]", document)[key]
    return document


class _Env(NamedTuple):
    """The fixtures a writer's driver may read. Each is set up at a driver's first read of it, so
    a test sets up only the fixtures its drivers read."""

    request: pytest.FixtureRequest

    @property
    def runner(self) -> click.testing.CliRunner:
        return cast("click.testing.CliRunner", self.request.getfixturevalue("runner"))

    @property
    def tmp_path(self) -> pathlib.Path:
        return cast("pathlib.Path", self.request.getfixturevalue("tmp_path"))

    @property
    def mocker(self) -> MockerFixture:
        return cast("MockerFixture", self.request.getfixturevalue("mocker"))


class _Shown(NamedTuple):
    """What one writer printed for one text, and what it was given, once it wrote."""

    printed: list[object]  # the parsed values that carry the text
    inputs: list[object]  # what it was given and must leave unchanged: a stored run, events
    stream: str  # the text output a line is looked for in
    output: str  # everything the writer wrote, where no secret may appear


class _Wanted(NamedTuple):
    """What a writer prints when it shows a reason as some text, and what it was given."""

    printed: list[object]
    inputs: list[object]
    lines: list[str]


class _Writer[T](NamedTuple):
    """A writer of reason or error text: ``drive(text, env)`` hands it ``text``, a ``T``, and
    returns what it printed; ``wanted(shown, text)`` is what it prints for ``text`` when it shows
    it as ``shown``."""

    drive: Callable[[T, _Env], _Shown]
    wanted: Callable[[T, T], _Wanted]


def _assert_hidden(shown: _Shown, wanted: _Wanted, secrets: tuple[str, ...]) -> None:
    """The writer printed ``wanted``, left what it was given as it was, and printed no secret."""
    assert shown.printed == wanted.printed, f"printed other values: {shown.output}"
    assert shown.inputs == wanted.inputs, "changed what it was given"
    for line in wanted.lines:
        assert line in shown.stream, shown.stream
    for secret in secrets:
        assert secret not in shown.output, shown.output


def _invoke(env: _Env, argv: list[str], exit_code: int) -> click.testing.Result:
    result = env.runner.invoke(cli.cli, argv)
    assert result.exit_code == exit_code, (result.output, result.exception)
    assert result.exception is None or isinstance(result.exception, SystemExit), result.exception
    return result


def _stdout_of(result: click.testing.Result) -> str:
    return result.stdout


def _stderr_of(result: click.testing.Result) -> str:
    return result.stderr


# --- A target the before_run hook refuses ------------------------------------


def _helper_refuse_leak(reason: str, _request: hooks.RunRequest) -> hooks.RunPlan:
    """A ``before_run`` plan that runs nothing and refuses demo/leak for ``reason``."""
    return hooks.RunPlan(targets=[], refused={"demo/leak": reason})


def _drive_refusal(argv: list[str], text: str, env: _Env) -> _Shown:
    """Run ``argv``, a JSONL run, under a hook that refuses demo/leak with ``text``; no stage runs."""
    with isolated_pivot_dir(env.runner, env.tmp_path) as cwd:
        (cwd / "pipeline.py").write_text(_LEAK_PIPELINE.replace("BODY", 'return "ok"'))
        with hooks.installed(hooks.Hooks(before_run=functools.partial(_helper_refuse_leak, text))):
            result = _invoke(env, argv, 1)
    return _Shown(
        printed=[_jsonl_leak_reasons(result.stdout)],
        inputs=[],
        stream=result.stderr,
        output=result.output,
    )


def _want_refusal(shown: str, text: str) -> _Wanted:
    line = f"demo/leak: refused: {_one_line(shown)}\n"
    return _Wanted(printed=[[shown]], inputs=[], lines=[line])


# --- The JSONL stream of a reload ----------------------------------------------


def _helper_reload_event(error: str | None) -> engine_types.PipelineReloaded:
    return engine_types.PipelineReloaded(
        type="pipeline_reloaded",
        seq=4,
        run_id="run-1",
        stages=["demo/leak"],
        stages_added=[],
        stages_removed=[],
        stages_modified=["demo/leak"],
        error=error,
    )


def _drive_jsonl_reload(text: str | None, _env: _Env) -> _Shown:
    """Hand ``JsonlSink`` a reload whose error is ``text``: the records it writes."""
    event = _helper_reload_event(text)
    records = list[dict[str, object]]()
    anyio.run(_run_common.JsonlSink(callback=records.append).handle, event)
    return _Shown(printed=[records], inputs=[event], stream="", output=repr(records))


def _want_jsonl_reload(shown: str | None, text: str | None) -> _Wanted:
    return _Wanted(
        printed=[[dict(_helper_reload_event(shown))]],
        inputs=[_helper_reload_event(text)],
        lines=[],
    )


# --- The agent RPC ---------------------------------------------------------------


@compose.stage
def _helper_plan(
    raw: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], compose.directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in raw.items()}


@compose.stage
def _helper_cut(entry: dict[str, int]) -> dict[str, int]:
    return entry


def _helper_mapped_pipeline(root: pathlib.Path) -> compose.Pipeline:
    """A pipeline whose stage p/_helper_cut is mapped over p/_helper_plan's directory output."""
    with compose.Pipeline("p", root=root) as pipeline:
        plan = _helper_plan(pipeline.input("plan.yaml", t=dict[str, int]))
        _helper_cut(pipeline.map(plan))
    return pipeline


@contextlib.asynccontextmanager
async def _helper_reading_registry() -> AsyncIterator[None]:
    yield


def _helper_rpc_engine(root: pathlib.Path) -> MagicMock:
    """An engine ready to run the mapped pipeline, whose mapped stage is not expanded and whose
    latest run failed nothing."""
    engine = MagicMock()
    engine._pipeline = _helper_mapped_pipeline(root)
    engine.is_starting = False
    engine.is_reloading = False
    engine.pipeline_error = None
    engine.wait_for_fingerprints = AsyncMock()
    engine.reading_registry = _helper_reading_registry
    engine.expansion_keys = MagicMock(return_value=None)
    engine.expansion_failure = MagicMock(return_value=None)
    return engine


def _helper_explanation(stage: str, reason: str) -> StageExplanation:
    return StageExplanation(
        stage_name=stage,
        will_run=True,
        is_forced=False,
        reason=reason,
        code_changes=[],
        param_changes=[],
        dep_changes=[],
        upstream_stale=[],
        outcome="run",
        run_key=None,
        waits_on=[],
    )


async def _helper_reply(
    handler: agent_rpc.AgentRpcHandler, request: dict[str, object], socket_path: pathlib.Path
) -> str:
    source = agent_rpc.AgentRpcSource(socket_path=socket_path, handler=handler)
    send, receive = anyio.create_memory_object_stream[engine_types.InputEvent](1)
    with send, receive:
        response = await source._handle_request(request, send)
    return agent_rpc._encode_wire(response).decode()


def _drive_rpc(handler: agent_rpc.AgentRpcHandler, request: dict[str, object], env: _Env) -> _Shown:
    """Hand ``request`` to ``handler`` as the socket does; its reply as a client decodes it."""
    wire = anyio.run(_helper_reply, handler, request, env.tmp_path / "agent.sock")
    return _Shown(printed=[_strict_loads(wire)], inputs=[], stream="", output=wire)


def _helper_error_reply(code: int, message: str) -> dict[str, object]:
    return {"jsonrpc": "2.0", "error": {"code": code, "message": message}, "id": 1}


def _helper_rpc_events(text: str) -> list[engine_types.OutputEvent]:
    """An event of each kind that carries a reason or an error text, each holding ``text`` in
    every such field, and a stage's own output line that is ``text``."""
    return [
        engine_types.StageCompleted(
            type="stage_completed",
            stage="demo/leak",
            status=StageStatus.FAILED,
            reason=text,
            display_reason=text,
            duration_ms=12.5,
            index=1,
            total=1,
            input_hash=None,
        ),
        _helper_reload_event(text),
        engine_types.EngineDiagnostic(type="engine_diagnostic", message=text, detail=text),
        engine_types.SinkStateChanged(
            type="sink_state_changed",
            sink_id="console",
            state=engine_types.SinkState.DISABLED,
            reason=text,
            failure_count=3,
            backoff_s=None,
        ),
        engine_types.StageStarted(
            type="stage_started",
            stage="demo/leak",
            index=1,
            total=1,
            explanation=_helper_explanation("demo/leak", text),
        ),
        engine_types.LogLine(type="log_line", stage="demo/leak", line=text, is_stderr=True),
    ]


def _helper_rpc_wire(shown: str, line: str) -> list[dict[str, object]]:
    """``_helper_rpc_events`` as a client reads them, each reason or error shown as ``shown``,
    the output line as ``line``."""
    return [
        {
            "type": "stage_completed",
            "stage": "demo/leak",
            "status": "failed",
            "reason": shown,
            "display_reason": shown,
            "duration_ms": 12.5,
            "index": 1,
            "total": 1,
            "input_hash": None,
        },
        dict(_helper_reload_event(shown)),
        {"type": "engine_diagnostic", "message": shown, "detail": shown},
        {
            "type": "sink_state_changed",
            "sink_id": "console",
            "state": "disabled",
            "reason": shown,
            "failure_count": 3,
            "backoff_s": None,
        },
        {
            "type": "stage_started",
            "stage": "demo/leak",
            "index": 1,
            "total": 1,
            "explanation": dict(_helper_explanation("demo/leak", shown)),
        },
        {"type": "log_line", "stage": "demo/leak", "line": line, "is_stderr": True},
    ]


def _helper_absent_rpc_events() -> list[engine_types.OutputEvent]:
    """Events whose optional reason, error and explanation are absent or None."""
    return [
        engine_types.StageCompleted(
            type="stage_completed",
            stage="demo/leak",
            status=StageStatus.FAILED,
            reason="RuntimeError: plain failure",
            duration_ms=12.5,
            index=1,
            total=1,
            input_hash=None,
        ),
        _helper_reload_event(None),
        engine_types.StageStarted(
            type="stage_started", stage="demo/leak", index=1, total=1, explanation=None
        ),
        engine_types.StageStarted(type="stage_started", stage="demo/leak", index=1, total=1),
    ]


def _helper_absent_rpc_wire() -> list[dict[str, object]]:
    return [
        {
            "type": "stage_completed",
            "stage": "demo/leak",
            "status": "failed",
            "reason": "RuntimeError: plain failure",
            "duration_ms": 12.5,
            "index": 1,
            "total": 1,
            "input_hash": None,
        },
        dict(_helper_reload_event(None)),
        {
            "type": "stage_started",
            "stage": "demo/leak",
            "index": 1,
            "total": 1,
            "explanation": None,
        },
        {"type": "stage_started", "stage": "demo/leak", "index": 1, "total": 1},
    ]


def _helper_events_reply(wire: list[dict[str, object]]) -> list[dict[str, object]]:
    """The events, each with its version, that a client polling from version 0 gets of a buffer
    that holds ``wire``'s events."""
    return [{"version": version, "event": event} for version, event in enumerate(wire, start=1)]


def _drive_rpc_events(text: str | None, env: _Env) -> _Shown:
    """Buffer an event of each kind that holds ``text`` (with no text, events that leave out each
    optional reason, error and explanation) and read them back as a client polls: from version 0,
    then from the version of the last event each reply held, until a reply holds none (a reply
    holds at most 1 MiB, so long texts come in more than one). Each reply must move the version
    forward, so a reply that repeats events fails instead of polling forever. A stage's own
    output line is sent as the stage printed it, as on the console, so no secret is looked for
    in it."""
    events = _helper_absent_rpc_events() if text is None else _helper_rpc_events(text)
    buffer = agent_rpc.EventBuffer()
    for event in events:
        buffer.handle_sync(event)
    handler = agent_rpc.AgentRpcHandler(engine=MagicMock(), event_buffer=buffer)
    polled = list[dict[str, object]]()
    version = 0
    while True:
        request: dict[str, object] = {
            "jsonrpc": "2.0",
            "method": "events_since",
            "params": {"version": version},
            "id": 1,
        }
        reply = _drive_rpc(handler, request, env)
        batch = cast("list[dict[str, object]]", _dig(reply.printed[0], "result", "events"))
        if not batch:
            break
        last = batch[-1]["version"]
        assert isinstance(last, int) and last > version, (
            f"the reply from version {version} ends at version {last!r}, not after it"
        )
        polled.extend(batch)
        version = last
    reasons = [
        item for item in polled if cast("dict[str, object]", item["event"])["type"] != "log_line"
    ]
    return _Shown(printed=[polled], inputs=[events], stream="", output=repr(reasons))


def _want_rpc_events(shown: str | None, text: str | None) -> _Wanted:
    if shown is None or text is None:
        wire, events = _helper_absent_rpc_wire(), _helper_absent_rpc_events()
    else:
        wire, events = _helper_rpc_wire(shown, text), _helper_rpc_events(text)
    return _Wanted(printed=[_helper_events_reply(wire)], inputs=[events], lines=[])


# The events a client polls, of a text or of no text at all (``_Absent``)
_RPC_EVENTS: _Writer[str | None] = _Writer(_drive_rpc_events, _want_rpc_events)


def _drive_rpc_pipeline_invalid(text: str, env: _Env) -> _Shown:
    """A ``run`` request while the pipeline is invalid for ``text``."""
    engine = _helper_rpc_engine(env.tmp_path)
    engine.pipeline_error = text
    request: dict[str, object] = {"jsonrpc": "2.0", "method": "run", "id": 1}
    return _drive_rpc(agent_rpc.AgentRpcHandler(engine=engine), request, env)


def _want_rpc_pipeline_invalid(shown: str, text: str) -> _Wanted:
    reply = _helper_error_reply(-32003, f"Pipeline invalid - waiting for fix: {shown}")
    return _Wanted(printed=[reply], inputs=[], lines=[])


def _drive_rpc_pivot_error(text: str, env: _Env) -> _Shown:
    """A ``commit`` request whose commit fails with a Pivot error of ``text``."""
    env.mocker.patch.object(
        commit_mod, "commit_stages", autospec=True, side_effect=exceptions.PivotError(text)
    )
    request: dict[str, object] = {"jsonrpc": "2.0", "method": "commit", "id": 1}
    return _drive_rpc(
        agent_rpc.AgentRpcHandler(engine=_helper_rpc_engine(env.tmp_path)), request, env
    )


def _want_rpc_pivot_error(shown: str, text: str) -> _Wanted:
    return _Wanted(printed=[_helper_error_reply(-32603, shown)], inputs=[], lines=[])


def _drive_rpc_unknown_stage(text: str, env: _Env) -> _Shown:
    """An ``explain`` request for a stage named ``text``, which the pipeline does not hold."""
    request: dict[str, object] = {
        "jsonrpc": "2.0",
        "method": "explain",
        "params": {"stage": text},
        "id": 1,
    }
    return _drive_rpc(
        agent_rpc.AgentRpcHandler(engine=_helper_rpc_engine(env.tmp_path)), request, env
    )


def _want_rpc_unknown_stage(shown: str, text: str) -> _Wanted:
    reply = _helper_error_reply(-32602, f"Invalid params: Unknown stage: {shown}")
    return _Wanted(printed=[reply], inputs=[], lines=[])


def _drive_rpc_explain(text: str, env: _Env) -> _Shown:
    """An ``explain`` request for p/_helper_plan, whose explanation's reason, as the RPC's walk
    decides it (``status.walk_decisions``), is ``text``."""
    request: dict[str, object] = {
        "jsonrpc": "2.0",
        "method": "explain",
        "params": {"stage": "p/_helper_plan"},
        "id": 1,
    }
    walked = status_mod.no_walk()._replace(
        explanations={"p/_helper_plan": _helper_explanation("p/_helper_plan", text)}
    )
    with patch.object(
        status_mod, "walk_decisions", autospec=True, return_value=(MagicMock(), walked)
    ):
        return _drive_rpc(
            agent_rpc.AgentRpcHandler(engine=_helper_rpc_engine(env.tmp_path)), request, env
        )


def _want_rpc_explain(shown: str, text: str) -> _Wanted:
    reply = {"jsonrpc": "2.0", "result": _helper_explanation("p/_helper_plan", shown), "id": 1}
    return _Wanted(printed=[reply], inputs=[], lines=[])


# --- A run record ------------------------------------------------------------------


def _helper_run_manifest(reason: str) -> run_history.RunManifest:
    """A run whose one stage, demo/leak, failed for ``reason``, the reason stored as given."""
    return run_history.RunManifest(
        run_id=_RUN_ID,
        started_at="2026-01-01T12:00:00+00:00",
        ended_at="2026-01-01T12:00:02+00:00",
        targeted_stages=["demo/leak"],
        execution_order=["demo/leak"],
        stages={
            "demo/leak": run_history.StageRunRecord(
                input_hash=None, status=StageStatus.FAILED, reason=reason, duration_ms=1500
            )
        },
    )


def _drive_run_record(
    argv: list[str], text: str, env: _Env
) -> tuple[click.testing.Result, run_history.RunManifest | None]:
    """Store a run whose stage failed for ``text``, run ``argv``, then read the stored run again."""
    with isolated_pivot_dir(env.runner, env.tmp_path):
        with state.StateDB(config.locate_state_dir()) as db:
            db.write_run(_helper_run_manifest(text))
        result = _invoke(env, argv, 0)
        with state.StateDB(config.locate_state_dir()) as db:
            stored = db.read_run(_RUN_ID)
    return result, stored


def _drive_history_json(text: str, env: _Env) -> _Shown:
    result, stored = _drive_run_record(["history", "--json"], text, env)
    reason = _dig(_strict_loads(result.stdout), 0, "stages", "demo/leak", "reason")
    return _Shown(printed=[reason], inputs=[stored], stream=result.stdout, output=result.output)


def _drive_show_json(text: str, env: _Env) -> _Shown:
    result, stored = _drive_run_record(["show", "--json"], text, env)
    reason = _dig(_strict_loads(result.stdout), "stages", "demo/leak", "reason")
    return _Shown(printed=[reason], inputs=[stored], stream=result.stdout, output=result.output)


def _want_record_json(shown: str, text: str) -> _Wanted:
    return _Wanted(printed=[shown], inputs=[_helper_run_manifest(text)], lines=[])


def _drive_show_text(text: str, env: _Env) -> _Shown:
    result, stored = _drive_run_record(["show"], text, env)
    return _Shown(printed=[], inputs=[stored], stream=result.stdout, output=result.output)


def _want_show_text(shown: str, text: str) -> _Wanted:
    line = f"  \u2717 {'demo/leak':<24} {'failed':<8} {'1.5s':>8}  {_one_line(shown)}\n"
    return _Wanted(printed=[], inputs=[_helper_run_manifest(text)], lines=[line])


# --- A stage's explanation -------------------------------------------------------


def _fail_explanations(mocker: MockerFixture, text: str) -> None:
    """Make explaining any stage raise ``RuntimeError(text)``."""
    mocker.patch.object(skip, "decide", autospec=True, side_effect=RuntimeError(text))


def _drive_explained(argv: list[str], exit_code: int, text: str, env: _Env) -> click.testing.Result:
    """Run ``argv`` in a project whose one stage, demo/leak, cannot be explained: explaining it
    raises ``RuntimeError(text)``. No stage runs."""
    _fail_explanations(env.mocker, text)
    with isolated_pivot_dir(env.runner, env.tmp_path) as cwd:
        (cwd / "pipeline.py").write_text(_LEAK_PIPELINE.replace("BODY", 'return "ok"'))
        return _invoke(env, argv, exit_code)


def _drive_explained_stages(argv: list[str], exit_code: int, text: str, env: _Env) -> _Shown:
    """The reason of demo/leak in the ``stages`` list of the JSON document ``argv`` prints."""
    result = _drive_explained(argv, exit_code, text, env)
    stages = _dig(_strict_loads(result.stdout), "stages")
    return _Shown(
        printed=[_reasons(stages, "name", "demo/leak")],
        inputs=[],
        stream=result.stdout,
        output=result.output,
    )


def _want_explained_stages(shown: str, text: str) -> _Wanted:
    return _Wanted(printed=[[_explanation_error(shown)]], inputs=[], lines=[])


def _drive_dry_run_json(text: str, env: _Env) -> _Shown:
    result = _drive_explained(["repro", "--dry-run", "--json"], 0, text, env)
    reason = _dig(_strict_loads(result.stdout), "stages", "demo/leak", "reason")
    return _Shown(printed=[reason], inputs=[], stream=result.stdout, output=result.output)


def _want_dry_run_json(shown: str, text: str) -> _Wanted:
    return _Wanted(printed=[_explanation_error(shown)], inputs=[], lines=[])


def _drive_explained_text(
    argv: list[str],
    exit_code: int,
    stream_of: Callable[[click.testing.Result], str],
    text: str,
    env: _Env,
) -> _Shown:
    result = _drive_explained(argv, exit_code, text, env)
    return _Shown(printed=[], inputs=[], stream=stream_of(result), output=result.output)


def _want_status_text(shown: str, text: str) -> _Wanted:
    line = f"  \u26a0 {'demo/leak':<20} {_one_line(_explanation_error(shown))}\n"
    return _Wanted(printed=[], inputs=[], lines=[line])


def _want_explain_text(shown: str, text: str) -> _Wanted:
    line = f"  Reason: {_one_line(_explanation_error(shown))}\n"
    return _Wanted(printed=[], inputs=[], lines=[line])


def _want_dry_run_text(shown: str, text: str) -> _Wanted:
    line = f"  demo/leak: would fail ({_one_line(_explanation_error(shown))})\n"
    return _Wanted(printed=[], inputs=[], lines=[line])


def _want_verify_text(shown: str, text: str) -> _Wanted:
    line = f"      {_one_line(_explanation_error(shown))}\n"
    return _Wanted(printed=[], inputs=[], lines=[line])


def _drive_explain_row(text: str, _env: _Env) -> _Shown:
    """The ``--explain`` row of a mapped stage not yet expanded, whose reason is ``text``."""
    stream = io.StringIO()
    console.Console(stream=stream, color=False).explain_row(
        console.ExplainRow(status_cli.NOT_EXPANDED_ROW, "demo/cut", text)
    )
    return _Shown(printed=[], inputs=[], stream=stream.getvalue(), output=stream.getvalue())


def _want_explain_row(shown: str, text: str) -> _Wanted:
    return _Wanted(printed=[], inputs=[], lines=[f"  Reason: {_one_line(shown)}\n"])


# --- A mapped stage not yet expanded ---------------------------------------------


# demo/cut is mapped over the files of demo/plan's directory output; its instances take
# parameters, so `pivot params` names it while it is not expanded
_MAPPED_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, StageParams, directory, loaders, stage


class CutParams(StageParams):
    factor: int = 2


@stage
def plan(
    raw: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in raw.items()}


@stage
def cut(entry: dict[str, int], params: CutParams) -> dict[str, int]:
    return {"cut": entry["value"] * params.factor}


with Pipeline("demo") as pipeline:
    cut(pipeline.map(plan(pipeline.input("plan.yaml", t=dict[str, int]))), params=CutParams())
"""


def _not_expanded_reason(message: str) -> str:
    """What demo/cut waits for while explaining demo/plan raises ``RuntimeError(message)``."""
    return f"waits for 'demo/plan': {_explanation_error(message)}"


def _not_expanded_row(message: str) -> str:
    """The reason of demo/cut's row among the stages of a status or a dry run."""
    return f"Not yet expanded: {_not_expanded_reason(message)}"


def _drive_mapped(argv: list[str], text: str, env: _Env) -> click.testing.Result:
    """Run ``argv`` in a project of ``_MAPPED_PIPELINE`` whose producer, demo/plan, cannot be
    explained: explaining it raises ``RuntimeError(text)``, so demo/cut is not expanded and
    waits for it. No stage runs."""
    _fail_explanations(env.mocker, text)
    with isolated_pivot_dir(env.runner, env.tmp_path) as cwd:
        (cwd / "pipeline.py").write_text(_MAPPED_PIPELINE)
        (cwd / "data" / "raw").mkdir(parents=True)
        (cwd / "data" / "raw" / "plan.yaml").write_text("a: 1\n")
        return _invoke(env, argv, 0)


def _drive_not_expanded_rows(text: str, env: _Env) -> _Shown:
    """Each stage ``status --explain --json`` lists as not expanded, with its reason."""
    result = _drive_mapped(["status", "--explain", "--json"], text, env)
    stages = cast("list[dict[str, object]]", _dig(_strict_loads(result.stdout), "stages"))
    rows = {row["name"]: row["reason"] for row in stages if row["status"] == "not_expanded"}
    return _Shown(printed=[rows], inputs=[], stream=result.stdout, output=result.output)


def _want_not_expanded_rows(shown: str, text: str) -> _Wanted:
    return _Wanted(printed=[{"demo/cut": _not_expanded_row(shown)}], inputs=[], lines=[])


def _drive_row_dry_run_json(text: str, env: _Env) -> _Shown:
    result = _drive_mapped(["repro", "--dry-run", "--json"], text, env)
    reason = _dig(_strict_loads(result.stdout), "stages", "demo/cut", "reason")
    return _Shown(printed=[reason], inputs=[], stream=result.stdout, output=result.output)


def _want_row_dry_run_json(shown: str, text: str) -> _Wanted:
    return _Wanted(printed=[_not_expanded_row(shown)], inputs=[], lines=[])


def _drive_list_json(text: str, env: _Env) -> _Shown:
    result = _drive_mapped(["list", "--json"], text, env)
    templates = _dig(_strict_loads(result.stdout), "templates")
    return _Shown(
        printed=[_reasons(templates, "name", "demo/cut")],
        inputs=[],
        stream=result.stdout,
        output=result.output,
    )


def _want_list_json(shown: str, text: str) -> _Wanted:
    return _Wanted(printed=[[_not_expanded_reason(shown)]], inputs=[], lines=[])


def _drive_mapped_text(
    argv: list[str], stream_of: Callable[[click.testing.Result], str], text: str, env: _Env
) -> _Shown:
    result = _drive_mapped(argv, text, env)
    return _Shown(printed=[], inputs=[], stream=stream_of(result), output=result.output)


def _want_row_dry_run_text(shown: str, text: str) -> _Wanted:
    """demo/cut's line: the run fails demo/plan, whose explanation raises, and so blocks
    demo/cut (``cli.status.BLOCKED_ROW``)."""
    line = f"  demo/cut: would be blocked ({_one_line(_not_expanded_row(shown))})\n"
    return _Wanted(printed=[], inputs=[], lines=[line])


def _want_not_expanded_note(shown: str, text: str) -> _Wanted:
    """demo/cut and what it waits for, as `pivot list` and `pivot params` name the mapped stages
    not yet expanded."""
    note = f"  demo/cut\n    {_one_line(_not_expanded_reason(shown))}\n"
    return _Wanted(printed=[], inputs=[], lines=[note])


_WRITERS = {
    "refusal-repro": _Writer(
        functools.partial(_drive_refusal, ["repro", "--jsonl"]), _want_refusal
    ),
    "refusal-run": _Writer(
        functools.partial(_drive_refusal, ["run", "demo/leak", "--jsonl"]), _want_refusal
    ),
    "jsonl-reload": _Writer(_drive_jsonl_reload, _want_jsonl_reload),
    "rpc-events": _RPC_EVENTS,
    "rpc-pipeline-invalid": _Writer(_drive_rpc_pipeline_invalid, _want_rpc_pipeline_invalid),
    "rpc-pivot-error": _Writer(_drive_rpc_pivot_error, _want_rpc_pivot_error),
    "rpc-value-error": _Writer(_drive_rpc_unknown_stage, _want_rpc_unknown_stage),
    "rpc-explain-reason": _Writer(_drive_rpc_explain, _want_rpc_explain),
    "history-json": _Writer(_drive_history_json, _want_record_json),
    "show-json": _Writer(_drive_show_json, _want_record_json),
    "show-text": _Writer(_drive_show_text, _want_show_text),
    "status-json": _Writer(
        functools.partial(_drive_explained_stages, ["status", "--json"], 0),
        _want_explained_stages,
    ),
    "status-text": _Writer(
        functools.partial(_drive_explained_text, ["status"], 0, _stdout_of), _want_status_text
    ),
    "status-explain-json": _Writer(
        functools.partial(_drive_explained_stages, ["status", "--explain", "--json"], 0),
        _want_explained_stages,
    ),
    "status-explain-text": _Writer(
        functools.partial(_drive_explained_text, ["status", "--explain"], 0, _stderr_of),
        _want_explain_text,
    ),
    "dry-run-json": _Writer(_drive_dry_run_json, _want_dry_run_json),
    "dry-run-text": _Writer(
        functools.partial(_drive_explained_text, ["repro", "--dry-run"], 0, _stdout_of),
        _want_dry_run_text,
    ),
    # A stale stage fails verification, so verify exits 1
    "verify-json": _Writer(
        functools.partial(_drive_explained_stages, ["verify", "--json"], 1),
        _want_explained_stages,
    ),
    "verify-text": _Writer(
        functools.partial(_drive_explained_text, ["verify"], 1, _stdout_of), _want_verify_text
    ),
    "explain-row": _Writer(_drive_explain_row, _want_explain_row),
    "row-status-explain-json": _Writer(_drive_not_expanded_rows, _want_not_expanded_rows),
    "row-dry-run-json": _Writer(_drive_row_dry_run_json, _want_row_dry_run_json),
    "row-dry-run-text": _Writer(
        functools.partial(_drive_mapped_text, ["repro", "--dry-run"], _stdout_of),
        _want_row_dry_run_text,
    ),
    "list-json": _Writer(_drive_list_json, _want_list_json),
    "list-text": _Writer(
        functools.partial(_drive_mapped_text, ["list"], _stdout_of), _want_not_expanded_note
    ),
    "params-show-text": _Writer(
        functools.partial(_drive_mapped_text, ["params", "show"], _stdout_of),
        _want_not_expanded_note,
    ),
    # Beside `--json`, `pivot params` writes its note on stderr
    "params-show-json-note": _Writer(
        functools.partial(_drive_mapped_text, ["params", "show", "--json"], _stderr_of),
        _want_not_expanded_note,
    ),
    "params-diff-text": _Writer(
        functools.partial(_drive_mapped_text, ["params", "diff"], _stdout_of),
        _want_not_expanded_note,
    ),
    "params-diff-json-note": _Writer(
        functools.partial(_drive_mapped_text, ["params", "diff", "--json"], _stderr_of),
        _want_not_expanded_note,
    ),
}


def _writer_params(*names: str) -> list[object]:
    return [pytest.param(_WRITERS[name], id=name) for name in names]


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param(["repro", "--keep-going", "--jsonl"], id="repro"),
        pytest.param(["run", "demo/leak", "--jsonl"], id="run"),
    ],
)
@pytest.mark.parametrize("row", _ROWS)
def test_jsonl_stage_reason_hides_url_credentials(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    row: _Row,
    argv: list[str],
) -> None:
    """The traceback of a stage that failed reads, in the JSONL stream, with each URL user-info
    hidden in the stage's source line and in its error; the stage's frame is kept as it is."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        init_git_repo(cwd, monkeypatch)
        (cwd / "pipeline.py").write_text(
            _LEAK_PIPELINE.replace("BODY", f"raise RuntimeError({row.text!r})")
        )

        result = runner.invoke(cli.cli, argv)

    assert result.exit_code == 1, result.output
    reasons = _jsonl_leak_reasons(result.stdout)
    assert len(reasons) == 1, result.stdout
    reason = reasons[0]
    assert isinstance(reason, str), result.stdout
    assert reason.endswith(_traceback_tail(row.expected)), reason
    assert _STAGE_FRAME.search(reason) is not None, reason
    assert _source_line(row.expected) in reason, reason
    for secret in row.secrets:
        assert secret not in result.output, result.output


@pytest.mark.parametrize("writer", _writer_params("refusal-repro", "refusal-run"))
@pytest.mark.parametrize("row", _ROWS)
def test_hook_refusal_hides_url_credentials(
    request: pytest.FixtureRequest, row: _Row, writer: _Writer[str]
) -> None:
    """The reason a ``before_run`` hook refuses a target for reads, in the JSONL stream and on
    stderr, with each URL user-info hidden."""
    shown = writer.drive(row.text, _Env(request))

    _assert_hidden(shown, writer.wanted(row.expected, row.text), row.secrets)


@pytest.mark.parametrize("row", [*_ROWS, pytest.param(_Absent(), id="absent")])
def test_jsonl_reload_error_hides_url_credentials(
    request: pytest.FixtureRequest, row: _Row | _Absent
) -> None:
    """A reload's error reads, in the JSONL stream, with each URL user-info hidden; every other
    field, a null error and the event the sink was given stay as they are."""
    shown = _drive_jsonl_reload(row.text, _Env(request))

    _assert_hidden(shown, _want_jsonl_reload(row.expected, row.text), row.secrets)


@pytest.mark.parametrize("row", [*_ROWS, pytest.param(_Absent(), id="absent")])
def test_rpc_events_hide_url_credentials(
    request: pytest.FixtureRequest, row: _Row | _Absent
) -> None:
    """Every reason and error text of an event a client polls reads with each URL user-info
    hidden; a stage's own output line, every other field, an absent or null value and the events
    the buffer was given stay as they are."""
    shown = _RPC_EVENTS.drive(row.text, _Env(request))

    _assert_hidden(shown, _RPC_EVENTS.wanted(row.expected, row.text), row.secrets)


@pytest.mark.parametrize(
    "writer", _writer_params("rpc-pipeline-invalid", "rpc-pivot-error", "rpc-value-error")
)
@pytest.mark.parametrize("row", _ROWS)
def test_rpc_error_reply_hides_url_credentials(
    request: pytest.FixtureRequest, row: _Row, writer: _Writer[str]
) -> None:
    """The message of an RPC error reply reads with each URL user-info hidden."""
    shown = writer.drive(row.text, _Env(request))

    _assert_hidden(shown, writer.wanted(row.expected, row.text), row.secrets)


@pytest.mark.parametrize("writer", _writer_params("rpc-explain-reason"))
@pytest.mark.parametrize("row", _ROWS)
def test_rpc_explain_reason_hides_url_credentials(
    request: pytest.FixtureRequest, row: _Row, writer: _Writer[str]
) -> None:
    """An RPC explanation reads with each URL user-info in its reason hidden."""
    shown = writer.drive(row.text, _Env(request))

    _assert_hidden(shown, writer.wanted(row.expected, row.text), row.secrets)


@pytest.mark.parametrize("writer", _writer_params("history-json", "show-json", "show-text"))
@pytest.mark.parametrize("row", _ROWS)
def test_run_record_reason_hides_url_credentials(
    request: pytest.FixtureRequest, row: _Row, writer: _Writer[str]
) -> None:
    """A stored run's stage reason reads, in `history` and `show`, with each URL user-info
    hidden; the stored run keeps the reason as it was written."""
    shown = writer.drive(row.text, _Env(request))

    _assert_hidden(shown, writer.wanted(row.expected, row.text), row.secrets)


@pytest.mark.parametrize(
    "writer",
    _writer_params(
        "status-json",
        "status-text",
        "status-explain-json",
        "status-explain-text",
        "dry-run-json",
        "dry-run-text",
        "verify-json",
        "verify-text",
        "explain-row",
        "row-status-explain-json",
        "row-dry-run-json",
        "row-dry-run-text",
    ),
)
@pytest.mark.parametrize("row", _ROWS)
def test_explanation_reason_hides_url_credentials(
    request: pytest.FixtureRequest, row: _Row, writer: _Writer[str]
) -> None:
    """The reason a stage's explanation gives reads, in every view of it, with each URL user-info
    hidden: a mapped stage not yet expanded gives its producer's in its own."""
    shown = writer.drive(row.text, _Env(request))

    _assert_hidden(shown, writer.wanted(row.expected, row.text), row.secrets)


@pytest.mark.parametrize(
    "writer",
    _writer_params(
        "list-json",
        "list-text",
        "params-show-text",
        "params-show-json-note",
        "params-diff-text",
        "params-diff-json-note",
    ),
)
@pytest.mark.parametrize("row", _ROWS)
def test_not_expanded_reason_hides_url_credentials(
    request: pytest.FixtureRequest, row: _Row, writer: _Writer[str]
) -> None:
    """What a mapped stage not yet expanded waits for reads, in `pivot list` and in the note of
    `pivot params`, with each URL user-info hidden."""
    shown = writer.drive(row.text, _Env(request))

    _assert_hidden(shown, writer.wanted(row.expected, row.text), row.secrets)


@pytest.mark.parametrize("row", _ROWS)
async def test_console_reason_still_hides_url_credentials(row: _Row) -> None:
    """The console report of a failed stage prints its reason with each URL user-info hidden."""
    output = io.StringIO()
    sink = sinks.StaticConsoleSink(
        console=rich.console.Console(file=output, width=1000, color_system=None)
    )

    await sink.handle(
        engine_types.StageCompleted(
            type="stage_completed",
            stage="demo/leak",
            status=StageStatus.FAILED,
            reason=row.text,
            duration_ms=12.5,
            index=1,
            total=1,
            input_hash=None,
        )
    )
    await sink.close()

    printed = output.getvalue()
    for line in row.expected.split("\n"):
        assert f"{line}\n" in printed, printed
    for secret in row.secrets:
        assert secret not in printed, printed


# =============================================================================
# The redaction pattern
# =============================================================================


# The reference: the helper's pattern without its lookbehind and leading-digits group, which
# exist only for speed and must change no match, so the helper hides exactly what this hides
_REFERENCE_URL_USER_INFO = re.compile(r"([A-Za-z][A-Za-z0-9+.\-]*://)[^/ ]*@")

# The reference takes time in the square of a run of scheme characters, so a long text is
# compared on its last characters: they keep its URL and a run long enough to matter
_COMPARED_LENGTH = 1_000

# Runs of the characters that start, continue or end a scheme, or end an authority, and now and
# then any character at all
_AFFIX = st.lists(
    st.text(alphabet="aZ1+.-:/@?# \r\ns3", min_size=1, max_size=4) | st.characters(), max_size=5
).map("".join)


@pytest.mark.parametrize("row", _ROWS)
@hypothesis.settings(max_examples=100, deadline=None, derandomize=True, database=None)
@hypothesis.given(prefix=_AFFIX, suffix=_AFFIX)
@hypothesis.example(prefix="", suffix="")
def test_redaction_matches_the_reference_pattern(row: _Row, prefix: str, suffix: str) -> None:
    """Whatever text comes before and after a row's text, the helper hides exactly what the
    reference pattern hides, and keeps every other character."""
    text = prefix + row.text[-_COMPARED_LENGTH:] + suffix

    redacted = display.redact_url_credentials(text)
    assert redacted == _REFERENCE_URL_USER_INFO.sub(r"\1***@", text), text


# Beside the long rows, runs that mix letters with digits, "+", "." and "-": a lookbehind that
# left any of them out would still try a scheme at each letter of such a run, in time quadratic
# in the run's length
@pytest.mark.parametrize(
    "row",
    [
        *_LONG_ROWS,
        pytest.param(_Row("a1" * 100_000, "a1" * 100_000, ()), id="mixed-letter-digit-run"),
        pytest.param(_Row("a+" * 100_000, "a+" * 100_000, ()), id="mixed-letter-plus-run"),
        pytest.param(
            _Row("a1a+a.a-" * 25_000, "a1a+a.a-" * 25_000, ()), id="mixed-scheme-character-run"
        ),
    ],
)
def test_redaction_time_is_linear(row: _Row) -> None:
    """A run of 200,000 scheme characters is redacted in under a second: the time grows with the
    run's length, not with its square."""
    with helpers.collector_paused():
        start = time.perf_counter()
        redacted = display.redact_url_credentials(row.text)
        elapsed = time.perf_counter() - start

    assert elapsed < 1.0, f"took {elapsed:.1f} s"
    assert redacted == row.expected
