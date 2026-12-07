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

if TYPE_CHECKING:
    import pathlib

    import click.testing

_ORIGIN_CONFIG = "remotes:\n  origin: s3://good/x\n"
_PASSWORD_SPACE = "s3://u:SEC RET@bucket/x"
_PASSWORD_SLASH = "s3://AKID:wJalr/K7MDENG@bucket/x"
_NOT_FOUND = "Error: Remote '***' not found"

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


def _helper_write_config(root: pathlib.Path, scope: str, text: str) -> None:
    """Write ``_ORIGIN_CONFIG`` to the project file, then add ``text`` to the ``scope`` file."""
    (root / ".pivot" / "config.yaml").write_text(_ORIGIN_CONFIG)
    path = _helper_config_path(root, scope)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as file:
        file.write(text)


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
        pytest.param(_PASSWORD_SPACE, ("SEC", "RET"), id="row1-password-space"),
        pytest.param(_PASSWORD_SLASH, ("wJalr", "K7MDENG"), id="row2-password-slash"),
    ],
)
def test_a_url_given_as_remote_is_refused_without_showing_its_password(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    path: tuple[str, ...],
    name: str,
    hidden: tuple[str, ...],
) -> None:
    """Rows 1 and 2 of the BET-2462 Design table: a URL given to `--remote` of push, pull, fetch
    and get is not found, and the error shows it as ***."""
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
    """Row 3 of the BET-2462 Design table: a URL set as `default_remote` is not found when a
    command uses it, and the error shows it as ***."""
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _helper_write_config(root, "local", f'default_remote: "{_PASSWORD_SPACE}"\n')

        result = runner.invoke(cli.cli, list(args))

    assert result.exit_code == 1, result.output
    assert line in result.output.splitlines(), result.output
    assert [part for part in ("SEC", "RET") if part in result.output] == [], result.output


@pytest.mark.parametrize(
    ("name", "hidden"),
    [
        pytest.param("a:b", ("a:b",), id="row4-colon"),
        pytest.param("me@host", ("me@host",), id="row4-at"),
        pytest.param("x/y", ("x/y",), id="row4-slash"),
        pytest.param("bad\x1bname", ("\x1b", "bad\\x1bname", "name'"), id="row5-escape"),
    ],
)
def test_push_refuses_an_unsafe_remote_name_as_masked(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, name: str, hidden: tuple[str, ...]
) -> None:
    """Rows 4 and 5 of the BET-2462 Design table: a name holding `:`, `@`, `/` or a control
    character shows as ***, neither as written nor escaped."""
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        (root / ".pivot" / "config.yaml").write_text(_ORIGIN_CONFIG)

        result = runner.invoke(cli.cli, ["push", "--dry-run", "--remote", name])

    assert result.exit_code == 1, result.output
    assert _NOT_FOUND in result.output.splitlines(), result.output
    assert [part for part in hidden if part in result.output] == [], result.output


@pytest.mark.parametrize(
    ("flags", "scope", "scoped_rows", "scoped_json"),
    [
        pytest.param(
            (),
            "local",
            "default_remote = *** (local)\nremotes.origin = s3://good/x (local)\n",
            {"remotes": {"origin": "s3://good/x"}, "default_remote": "***"},
            id="row6-local",
        ),
        pytest.param(
            ("--global",),
            "global",
            "default_remote = *** (global)\n",
            {"default_remote": "***"},
            id="row7-global",
        ),
    ],
)
def test_config_shows_a_url_default_remote_as_masked_and_stores_it_as_written(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    flags: tuple[str, ...],
    scope: str,
    scoped_rows: str,
    scoped_json: dict[str, object],
) -> None:
    """Rows 6 (project config) and 7 (global config) of the BET-2462 Design table: `config set`,
    `config get` and `config list`, as text and JSON, show a URL `default_remote` as ***, and
    the config file keeps the value as written."""
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        (root / ".pivot" / "config.yaml").write_text(_ORIGIN_CONFIG)

        set_text = runner.invoke(
            cli.cli, ["config", "set", *flags, "default_remote", _PASSWORD_SPACE]
        )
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
    assert set_text.output == f"Set default_remote = *** in {scope} config\n", set_text.output
    assert get_text.output == f"default_remote = *** ({scope})\n", get_text.output
    assert json.loads(get_json.output) == {
        "key": "default_remote",
        "value": "***",
        "source": scope,
    }, get_json.output
    assert f"default_remote = *** ({scope})" in list_text.output.splitlines(), list_text.output
    assert json.loads(list_json.output)["default_remote"] == "***", list_json.output
    assert scoped_text.output == scoped_rows, scoped_text.output
    assert json.loads(scoped_list_json.output) == scoped_json, scoped_list_json.output
    shown = "".join(outputs)
    assert [part for part in ("SEC", "RET") if part in shown] == [], shown
    assert stored["default_remote"] == _PASSWORD_SPACE, "The config file keeps the value as written"


# -----------------------------------------------------------------------------
# A default_remote that is not text shows by its kind
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("scope", "args", "expected"),
    [
        pytest.param(
            "local",
            ("config", "get", "default_remote"),
            "default_remote = {kind} (local)\n",
            id="local-get",
        ),
        pytest.param(
            "local",
            ("config", "get", "--local", "default_remote"),
            "default_remote = {kind} (local)\n",
            id="local-get-local",
        ),
        pytest.param(
            "local",
            ("config", "list", "--local"),
            "default_remote = {kind} (local)\nremotes.origin = s3://good/x (local)\n",
            id="local-list-local",
        ),
        pytest.param(
            "global",
            ("config", "get", "default_remote"),
            "default_remote = {kind} (global)\n",
            id="global-get",
        ),
        pytest.param(
            "global",
            ("config", "get", "--global", "default_remote"),
            "default_remote = {kind} (global)\n",
            id="global-get-global",
        ),
        pytest.param(
            "global",
            ("config", "list", "--global"),
            "default_remote = {kind} (global)\n",
            id="global-list-global",
        ),
    ],
)
@pytest.mark.parametrize(("raw", "kind", "hidden"), _RAW_DEFAULT_REMOTES)
def test_config_text_shows_a_default_remote_that_is_not_text_by_its_kind(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    scope: str,
    args: tuple[str, ...],
    expected: str,
    raw: str,
    kind: str,
    hidden: tuple[str, ...],
) -> None:
    """Rows 8 (a list) and 9 (a mapping) of the BET-2462 Design table, text output: a
    `default_remote` list or mapping shows as one `default_remote` row naming its kind, in the
    project config and in the global config."""
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _helper_write_config(root, scope, raw)

        result = runner.invoke(cli.cli, list(args))

    assert result.exit_code == 0, result.output
    assert result.output == expected.format(kind=kind), result.output
    assert [part for part in hidden if part in result.output] == [], result.output


@pytest.mark.parametrize(
    ("scope", "args", "field", "rest"),
    [
        pytest.param(
            "local",
            ("config", "get", "--local", "--json", "default_remote"),
            "value",
            {"key": "default_remote", "source": "local"},
            id="local-get-local",
        ),
        pytest.param(
            "local",
            ("config", "list", "--local", "--json"),
            "default_remote",
            {"remotes": {"origin": "s3://good/x"}},
            id="local-list-local",
        ),
        pytest.param(
            "global",
            ("config", "get", "--global", "--json", "default_remote"),
            "value",
            {"key": "default_remote", "source": "global"},
            id="global-get-global",
        ),
        pytest.param(
            "global",
            ("config", "list", "--global", "--json"),
            "default_remote",
            {},
            id="global-list-global",
        ),
    ],
)
@pytest.mark.parametrize(("raw", "kind", "hidden"), _RAW_DEFAULT_REMOTES)
def test_config_json_shows_a_default_remote_that_is_not_text_by_its_kind(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    scope: str,
    args: tuple[str, ...],
    field: str,
    rest: dict[str, object],
    raw: str,
    kind: str,
    hidden: tuple[str, ...],
) -> None:
    """Rows 8 (a list) and 9 (a mapping) of the BET-2462 Design table, JSON output: a
    `default_remote` list or mapping is one text value naming its kind."""
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _helper_write_config(root, scope, raw)

        result = runner.invoke(cli.cli, list(args))

    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == {**rest, field: kind}, result.output
    assert [part for part in hidden if part in result.output] == [], result.output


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
    """Row 10 of the BET-2462 Design table: the merged config refuses a `default_remote` list or
    mapping, and the refusal names its kind in place of the value."""
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _helper_write_config(root, "local", raw)
        project_path = root / ".pivot" / "config.yaml"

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
    """Row 16 of the BET-2462 Design table: a name that cannot hold a password shows as
    written."""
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
    ("scope", "text", "args", "exit_code", "lines"),
    [
        pytest.param(
            "local",
            "",
            ("push", "--dry-run", "--remote", "origin"),
            0,
            ("No files to push",),
            id="push-remote",
        ),
        pytest.param(
            "local",
            "",
            ("pull", "--remote", "origin"),
            2,
            (_PULL_WITHOUT_PIPELINE,),
            id="pull-remote",
        ),
        pytest.param(
            "local", "", ("fetch", "--remote", "origin"), 0, (_FETCHED_NOTHING,), id="fetch-remote"
        ),
        pytest.param(
            "local",
            "",
            ("get", "--rev", "HEAD", "x", "--remote", "origin"),
            1,
            (
                "Error: Target 'x' not found at revision 'HEAD' "
                + "(not a stage name, tracked file, or git-tracked file)",
            ),
            id="get-remote",
        ),
        pytest.param(
            "local",
            _DEFAULT_ORIGIN,
            ("push", "--dry-run"),
            0,
            ("No files to push",),
            id="push-default",
        ),
        pytest.param(
            "local", _DEFAULT_ORIGIN, ("pull",), 2, (_PULL_WITHOUT_PIPELINE,), id="pull-default"
        ),
        pytest.param(
            "local", _DEFAULT_ORIGIN, ("fetch",), 0, (_FETCHED_NOTHING,), id="fetch-default"
        ),
        pytest.param(
            "local",
            "",
            ("config", "set", "default_remote", "origin"),
            0,
            ("Set default_remote = origin in local config",),
            id="local-config-set",
        ),
        pytest.param(
            "local",
            _DEFAULT_ORIGIN,
            ("config", "get", "default_remote"),
            0,
            ("default_remote = origin (local)",),
            id="local-config-get",
        ),
        pytest.param(
            "local",
            _DEFAULT_ORIGIN,
            ("config", "get", "--json", "default_remote"),
            0,
            ('{"key": "default_remote", "value": "origin", "source": "local"}',),
            id="local-config-get-json",
        ),
        pytest.param(
            "local",
            _DEFAULT_ORIGIN,
            ("config", "list"),
            0,
            ("default_remote = origin (local)",),
            id="local-config-list",
        ),
        pytest.param(
            "local",
            _DEFAULT_ORIGIN,
            ("config", "list", "--json"),
            0,
            ('  "default_remote": "origin",',),
            id="local-config-list-json",
        ),
        pytest.param(
            "local",
            _DEFAULT_ORIGIN,
            ("config", "list", "--local"),
            0,
            ("default_remote = origin (local)", "remotes.origin = s3://good/x (local)"),
            id="local-config-list-local",
        ),
        pytest.param(
            "local",
            _DEFAULT_ORIGIN,
            ("config", "list", "--local", "--json"),
            0,
            ('  "default_remote": "origin"',),
            id="local-config-list-local-json",
        ),
        pytest.param(
            "global",
            "",
            ("config", "set", "--global", "default_remote", "origin"),
            0,
            ("Set default_remote = origin in global config",),
            id="global-config-set",
        ),
        pytest.param(
            "global",
            _DEFAULT_ORIGIN,
            ("config", "get", "--global", "default_remote"),
            0,
            ("default_remote = origin (global)",),
            id="global-config-get",
        ),
        pytest.param(
            "global",
            _DEFAULT_ORIGIN,
            ("config", "get", "--global", "--json", "default_remote"),
            0,
            ('{"key": "default_remote", "value": "origin", "source": "global"}',),
            id="global-config-get-json",
        ),
        pytest.param(
            "global",
            _DEFAULT_ORIGIN,
            ("config", "list"),
            0,
            ("default_remote = origin (global)",),
            id="global-config-list",
        ),
        pytest.param(
            "global",
            _DEFAULT_ORIGIN,
            ("config", "list", "--json"),
            0,
            ('  "default_remote": "origin",',),
            id="global-config-list-json",
        ),
        pytest.param(
            "global",
            _DEFAULT_ORIGIN,
            ("config", "list", "--global"),
            0,
            ("default_remote = origin (global)",),
            id="global-config-list-global",
        ),
        pytest.param(
            "global",
            _DEFAULT_ORIGIN,
            ("config", "list", "--global", "--json"),
            0,
            ('  "default_remote": "origin"',),
            id="global-config-list-global-json",
        ),
    ],
)
def test_an_existing_remote_name_runs_as_before(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    scope: str,
    text: str,
    args: tuple[str, ...],
    exit_code: int,
    lines: tuple[str, ...],
) -> None:
    """Row 17 of the BET-2462 Design table: `origin`, a remote that exists, given to `--remote`
    or set as `default_remote` in either config, gives the output and exit status it gave at
    526f784, in a git repository with one commit."""
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        conftest.init_git_repo(root, monkeypatch)
        _helper_write_config(root, scope, text)
        _helper_commit_all(root)

        result = runner.invoke(cli.cli, list(args))

    assert result.exit_code == exit_code, result.output
    assert [line for line in lines if line not in result.output.splitlines()] == [], result.output


def test_status_remote_reports_an_existing_default_remote_as_before(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, moto_patch_session: None
) -> None:
    """Row 17 of the BET-2462 Design table, `status --remote` and its JSON: `origin` set as
    `default_remote` is the remote status reports, as at 526f784."""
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
