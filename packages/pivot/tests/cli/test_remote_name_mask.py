from __future__ import annotations

import json
import subprocess
import uuid
from typing import TYPE_CHECKING

import boto3
import pytest
import yaml

import conftest
from pivot import cli, config_files
from tests import helpers

if TYPE_CHECKING:
    import pathlib

    import click.testing
    from pytest_mock import MockerFixture

_ORIGIN_CONFIG = "remotes:\n  origin: s3://good/x\n"
_PASSWORD_SPACE = "s3://u:SEC RET@bucket/x"
_PASSWORD_SLASH = "s3://AKID:wJalr/K7MDENG@bucket/x"
# Why a remote whose name could hold a password is refused, the name shown as ***
_MASKED_NOT_FOUND = "Remote '***' not found"
_NOT_FOUND = f"Error: {_MASKED_NOT_FOUND}"

_UNKNOWN_REMOTE_PATHS = [
    pytest.param(("push", "--dry-run", "--remote"), id="push"),
    pytest.param(("pull", "--remote"), id="pull"),
    pytest.param(("fetch", "--remote"), id="fetch"),
    pytest.param(("get", "--rev", "HEAD", "x", "--remote"), id="get"),
]

_RAW_DEFAULT_REMOTES = [
    pytest.param(f'default_remote: ["{_PASSWORD_SPACE}"]\n', "a list", ("SEC", "RET"), id="list"),
    pytest.param(
        f'default_remote: {{"{_PASSWORD_SPACE}": "{_PASSWORD_SLASH}"}}\n',
        "a mapping",
        ("SEC", "RET", "wJalr", "K7MDENG"),
        id="mapping",
    ),
]


def _helper_config_path(root: pathlib.Path, scope: str) -> pathlib.Path:
    """The config file of ``scope``: the project's, or the global one under this test's HOME."""
    return {
        "local": root / ".pivot" / "config.yaml",
        "global": config_files.get_global_config_path(),
    }[scope]


def _helper_commit_all(root: pathlib.Path) -> None:
    """Commit everything under ``root``, so `get --rev HEAD` reaches a real revision."""
    for args in (("add", "."), ("commit", "-m", "init")):
        subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


# -----------------------------------------------------------------------------
# A remote name that can hold a password shows as ***
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("path", _UNKNOWN_REMOTE_PATHS)
@pytest.mark.parametrize(
    ("name", "hidden"),
    [
        pytest.param(_PASSWORD_SPACE, ("SEC", "RET"), id="password-space"),
        pytest.param(_PASSWORD_SLASH, ("wJalr", "K7MDENG"), id="password-slash"),
    ],
)
def test_a_url_given_as_remote_is_refused_without_showing_its_password(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    path: tuple[str, ...],
    name: str,
    hidden: tuple[str, ...],
) -> None:
    """A URL given to `--remote` of push, pull, fetch and get is not found, and the error shows it
    as ***."""
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        (root / ".pivot" / "config.yaml").write_text(_ORIGIN_CONFIG)

        result = runner.invoke(cli.cli, [*path, name])

    assert result.exit_code == 1, result.output
    assert _NOT_FOUND in result.output.splitlines(), result.output
    assert [part for part in hidden if part in result.output] == [], result.output


@pytest.mark.parametrize(
    ("args", "line"),
    [
        pytest.param(("push", "--dry-run"), _NOT_FOUND, id="push"),
        pytest.param(("pull",), _NOT_FOUND, id="pull"),
        pytest.param(("fetch",), _NOT_FOUND, id="fetch"),
        pytest.param(
            ("status", "--remote"), "Error: Remote error: Remote '***' not found", id="status"
        ),
        pytest.param(
            ("status", "--remote", "--json"),
            "Error: Remote error: Remote '***' not found",
            id="status-json",
        ),
    ],
)
def test_a_url_default_remote_is_refused_without_showing_its_password(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, args: tuple[str, ...], line: str
) -> None:
    """A URL set as `default_remote` is not found when a command uses it, and the error shows it
    as ***."""
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        (root / ".pivot" / "config.yaml").write_text(
            f'{_ORIGIN_CONFIG}default_remote: "{_PASSWORD_SPACE}"\n'
        )

        result = runner.invoke(cli.cli, list(args))

    assert result.exit_code == 1, result.output
    assert line in result.output.splitlines(), result.output
    assert [part for part in ("SEC", "RET") if part in result.output] == [], result.output


@pytest.mark.parametrize(
    "options",
    [pytest.param((), id="ordinary-push"), pytest.param(("--remote-run-cache",), id="row-push")],
)
@pytest.mark.parametrize(
    ("name", "hidden"),
    [
        pytest.param("a:b", ("a:b",), id="colon"),
        pytest.param("me@host", ("me@host",), id="at"),
        pytest.param("x/y", ("x/y",), id="slash"),
        pytest.param("bad\x1bname", ("\x1b", "bad\\x1bname", "name'"), id="escape"),
    ],
)
def test_push_refuses_an_unsafe_remote_name_as_masked(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    name: str,
    hidden: tuple[str, ...],
    options: tuple[str, ...],
) -> None:
    """A name holding `:`, `@`, `/` or a control character shows as ***, neither as written nor
    escaped: `pivot push`, and `pivot push --remote-run-cache` through the remote it resolves
    for its rows, refuse it as a remote not found, before any request."""
    client = mocker.patch("aioboto3.Session.client", autospec=True)
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        (root / ".pivot" / "config.yaml").write_text(_ORIGIN_CONFIG)

        result = runner.invoke(cli.cli, ["push", "--dry-run", *options, "--remote", name])

    assert result.exit_code == 1, result.output
    assert _MASKED_NOT_FOUND in result.stderr, result.stderr
    assert [part for part in hidden if part in result.output] == [], result.output
    client.assert_not_called()


@pytest.mark.parametrize("character", helpers.LAYOUT_CONTROLS)
def test_push_refuses_a_remote_name_holding_a_layout_control_as_masked(
    tmp_path: pathlib.Path, character: str
) -> None:
    """The installed `pivot` refuses a `--remote` name holding a character that reorders or
    breaks a line, as one holding a C0 or C1 control: the name shows as ***, and neither its text
    nor the character reaches the terminal."""
    root, home = helpers.git_project(tmp_path)
    (root / ".pivot" / "config.yaml").write_text(_ORIGIN_CONFIG)

    proc = helpers.run_pivot(root, home, "push", "--dry-run", "--remote", f"badSEC{character}name")

    output = proc.stdout + proc.stderr
    assert proc.returncode == 1, output
    assert _NOT_FOUND in output.splitlines(), output
    assert [part for part in ("SEC", character) if part in output] == [], output


@pytest.mark.parametrize(
    ("flags", "scope", "other_rows", "other_json"),
    [
        pytest.param(
            (),
            "local",
            "remotes.origin = s3://good/x (local)\n",
            {"remotes": {"origin": "s3://good/x"}},
            id="local",
        ),
        pytest.param(("--global",), "global", "", {}, id="global"),
    ],
)
@pytest.mark.parametrize(
    ("value", "shown", "hidden"),
    [
        pytest.param(_PASSWORD_SPACE, "***", ("SEC", "RET"), id="url"),
        pytest.param("origin", "origin", (), id="existing-remote"),
    ],
)
def test_config_shows_a_default_remote_through_the_name_mask_and_stores_it_as_written(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    flags: tuple[str, ...],
    scope: str,
    other_rows: str,
    other_json: dict[str, object],
    value: str,
    shown: str,
    hidden: tuple[str, ...],
) -> None:
    """`config set`, `config get` and `config list`, as text and JSON, in the project config and
    in the global config, show a URL `default_remote` as *** and the name of an existing remote
    as written, and the config file keeps the value as written."""
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        (root / ".pivot" / "config.yaml").write_text(_ORIGIN_CONFIG)

        set_text = runner.invoke(cli.cli, ["config", "set", *flags, "default_remote", value])
        get_text = runner.invoke(cli.cli, ["config", "get", *flags, "default_remote"])
        get_json = runner.invoke(cli.cli, ["config", "get", *flags, "--json", "default_remote"])
        list_text = runner.invoke(cli.cli, ["config", "list"])
        list_json = runner.invoke(cli.cli, ["config", "list", "--json"])
        scoped_text = runner.invoke(cli.cli, ["config", "list", f"--{scope}"])
        scoped_list_json = runner.invoke(cli.cli, ["config", "list", f"--{scope}", "--json"])
        stored = yaml.safe_load(_helper_config_path(root, scope).read_text())

    results = [set_text, get_text, get_json, list_text, list_json, scoped_text, scoped_list_json]
    outputs = [result.output for result in results]
    assert [result.exit_code for result in results] == [0] * len(results), outputs
    assert set_text.output == f"Set default_remote = {shown} in {scope} config\n", set_text.output
    assert get_text.output == f"default_remote = {shown} ({scope})\n", get_text.output
    assert json.loads(get_json.output) == {
        "key": "default_remote",
        "value": shown,
        "source": scope,
    }, get_json.output
    assert f"default_remote = {shown} ({scope})" in list_text.output.splitlines(), list_text.output
    assert json.loads(list_json.output)["default_remote"] == shown, list_json.output
    assert scoped_text.output == f"default_remote = {shown} ({scope})\n{other_rows}", (
        scoped_text.output
    )
    assert json.loads(scoped_list_json.output) == {**other_json, "default_remote": shown}, (
        scoped_list_json.output
    )
    printed = "".join(outputs)
    assert [part for part in hidden if part in printed] == [], printed
    assert stored["default_remote"] == value, "The config file keeps the value as written"


# -----------------------------------------------------------------------------
# A default_remote that is not text shows by its kind
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "args",
    [
        pytest.param(("status",), id="status"),
        pytest.param(("config", "list"), id="config-list"),
        pytest.param(("config", "list", "--json"), id="config-list-json"),
    ],
)
@pytest.mark.parametrize(("raw", "kind", "hidden"), _RAW_DEFAULT_REMOTES)
def test_merged_config_refuses_a_default_remote_that_is_not_text_naming_its_kind(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    args: tuple[str, ...],
    raw: str,
    kind: str,
    hidden: tuple[str, ...],
) -> None:
    """The merged config refuses a `default_remote` list or mapping, and the refusal names its
    kind in place of the value."""
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        project_path = root / ".pivot" / "config.yaml"
        project_path.write_text(_ORIGIN_CONFIG + raw)

        result = runner.invoke(cli.cli, list(args))

    refusal = (
        f"Error: Invalid config default_remote in {project_path}: {kind}; "
        + "expected Input should be a valid string"
    )
    assert result.exit_code == 1, result.output
    assert refusal in result.output.splitlines(), result.output
    assert [part for part in hidden if part in result.output] == [], result.output


# -----------------------------------------------------------------------------
# Other names show as written, and an existing remote runs as before
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        pytest.param("nosuch", id="plain"),
        pytest.param("my.remote", id="dotted"),
        pytest.param("", id="empty"),
    ],
)
def test_push_refuses_a_safe_unknown_remote_name_as_written(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, name: str
) -> None:
    """A name that cannot hold a password shows as written."""
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        (root / ".pivot" / "config.yaml").write_text(_ORIGIN_CONFIG)

        result = runner.invoke(cli.cli, ["push", "--dry-run", "--remote", name])

    assert result.exit_code == 1, result.output
    assert f"Error: Remote '{name}' not found" in result.output.splitlines(), result.output


_PULL_WITHOUT_PIPELINE = (
    "Error: No pipeline found. Use --all to pull from all pipelines, or specify file targets."
)
_FETCHED_NOTHING = "Fetched from 'origin': 0 transferred, 0 skipped, 0 failed"
_DEFAULT_ORIGIN = "default_remote: origin\n"


@pytest.mark.parametrize(
    ("text", "args", "exit_code", "line"),
    [
        pytest.param(
            "", ("push", "--dry-run", "--remote", "origin"), 0, "No files to push", id="push-remote"
        ),
        pytest.param(
            "", ("pull", "--remote", "origin"), 2, _PULL_WITHOUT_PIPELINE, id="pull-remote"
        ),
        pytest.param("", ("fetch", "--remote", "origin"), 0, _FETCHED_NOTHING, id="fetch-remote"),
        pytest.param(
            "",
            ("get", "--rev", "HEAD", "x", "--remote", "origin"),
            1,
            "Error: Target 'x' not found at revision 'HEAD' "
            + "(not a stage name, tracked file, or git-tracked file)",
            id="get-remote",
        ),
        pytest.param(
            _DEFAULT_ORIGIN, ("push", "--dry-run"), 0, "No files to push", id="push-default"
        ),
        pytest.param(_DEFAULT_ORIGIN, ("pull",), 2, _PULL_WITHOUT_PIPELINE, id="pull-default"),
        pytest.param(_DEFAULT_ORIGIN, ("fetch",), 0, _FETCHED_NOTHING, id="fetch-default"),
    ],
)
def test_an_existing_remote_name_runs_as_before(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    text: str,
    args: tuple[str, ...],
    exit_code: int,
    line: str,
) -> None:
    """`origin`, a remote that exists, given to `--remote` or set as `default_remote`, is found:
    push, pull, fetch and get go on to their own result and exit status, in a git repository with
    one commit."""
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        conftest.init_git_repo(root, monkeypatch)
        (root / ".pivot" / "config.yaml").write_text(_ORIGIN_CONFIG + text)
        _helper_commit_all(root)

        result = runner.invoke(cli.cli, list(args))

    assert result.exit_code == exit_code, result.output
    assert line in result.output.splitlines(), result.output


def test_status_remote_reports_an_existing_default_remote_as_before(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, moto_patch_session: None
) -> None:
    """`status --remote` and its JSON report `origin`, set as `default_remote`, as the remote they
    compare with, by its name and its URL."""
    bucket = f"pivot-mask-{uuid.uuid4().hex[:8]}"
    boto3.Session(region_name="us-east-1").client("s3").create_bucket(Bucket=bucket)  # pyright: ignore[reportAttributeAccessIssue] - boto3 ships no stubs
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        (root / ".pivot" / "config.yaml").write_text(
            f"remotes:\n  origin: s3://{bucket}/x\n{_DEFAULT_ORIGIN}"
        )

        text = runner.invoke(cli.cli, ["status", "--remote"])
        as_json = runner.invoke(cli.cli, ["status", "--remote", "--json"])

    expected = [
        f"Remote Status (origin \u2192 s3://{bucket}/x)",
        "  \u2191 0 to push",
        "  \u2193 0 to pull",
    ]
    assert text.exit_code == 0, text.output
    assert [line for line in expected if line not in text.output.splitlines()] == [], text.output
    assert as_json.exit_code == 0, as_json.output
    assert json.loads(as_json.output)["remote"] == {
        "name": "origin",
        "url": f"s3://{bucket}/x",
        "push_count": 0,
        "pull_count": 0,
    }, as_json.output
