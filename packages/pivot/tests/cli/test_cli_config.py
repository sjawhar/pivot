import json
import os
import pathlib
import stat

import click.testing
import pytest

from conftest import isolated_pivot_dir
from pivot import cli
from pivot import state_dir as state_dir_mod
from tests import helpers

_RAW_READ_SCOPES = [
    pytest.param("local", (), "local", id="local-effective"),
    pytest.param("local", ("--local",), "local", id="local-explicit"),
    pytest.param("global", (), "global", id="global-effective"),
    pytest.param("global", ("--global",), "global", id="global-explicit"),
]

_RAW_REMOTE_VALUES = [
    pytest.param(
        b"remotes:\n  origin: 's3://u:SEC RET@bucket/x'\n",
        "origin",
        "s3://***",
        ("SEC", "RET", "bucket/x"),
        id="password-space",
    ),
    pytest.param(
        b"remotes:\n  origin: 'gs://u:SEC RET@bucket/x'\n",
        "origin",
        "gs://***",
        ("SEC", "RET", "bucket/x"),
        id="gs-password-space",
    ),
    pytest.param(
        b"remotes:\n  origin: 's3://AKID:wJalr/K7MDENG@bucket/x'\n",
        "origin",
        "s3://***",
        ("AKID", "wJalr", "K7MDENG", "bucket/x"),
        id="password-slash",
    ),
    pytest.param(
        b"remotes:\n  origin: 's3:///u:SEC@bucket/x'\n",
        "origin",
        "s3://***",
        ("SEC", "bucket/x"),
        id="empty-bucket",
    ),
    pytest.param(
        b"remotes:\n  origin: 'ftp://u:SEC RET@host/x'\n",
        "origin",
        "ftp://***",
        ("SEC", "RET", "host/x"),
        id="unsupported-scheme",
    ),
    pytest.param(
        b"remotes:\n  origin: ' s3://u:SEC RET@bucket/x'\n",
        "origin",
        "***",
        ("SEC", "RET", "bucket/x"),
        id="leading-whitespace",
    ),
    pytest.param(
        b"remotes:\n  origin: s3://good/x\n",
        "origin",
        "s3://good/x",
        (),
        id="valid-s3",
    ),
    pytest.param(
        b"remotes:\n  origin: gs://good/x\n",
        "origin",
        "gs://good/x",
        (),
        id="valid-gs",
    ),
    pytest.param(
        b"remotes:\n  origin: s3://arn:aws:s3:us-west-2:123456789012:accesspoint:myap/prefix\n",
        "origin",
        "s3://arn:aws:s3:us-west-2:123456789012:accesspoint:myap/prefix",
        (),
        id="valid-accesspoint",
    ),
    pytest.param(
        b"remotes:\n  origin: "
        + b"s3://arn:aws:s3-object-lambda:us-west-2:123456789012:accesspoint:myap/prefix\n",
        "origin",
        "s3://arn:aws:s3-object-lambda:us-west-2:123456789012:accesspoint:myap/prefix",
        (),
        id="valid-object-lambda",
    ),
    pytest.param(
        b"remotes:\n  origin: s3://arn:aws:s3::123456789012:accesspoint:myap.mrap/prefix\n",
        "origin",
        "s3://arn:aws:s3::123456789012:accesspoint:myap.mrap/prefix",
        (),
        id="valid-multi-region",
    ),
    pytest.param(
        b"remotes:\n  origin: "
        + b"s3://arn:aws:s3-outposts:us-west-2:123456789012:outpost:op-01ac5d28a6a232904"
        + b":accesspoint:myap/prefix\n",
        "origin",
        "s3://arn:aws:s3-outposts:us-west-2:123456789012:outpost:op-01ac5d28a6a232904"
        + ":accesspoint:myap/prefix",
        (),
        id="valid-outposts",
    ),
    pytest.param(
        b"remotes:\n  origin: !!binary czM6Ly91OlNFQyBSRVRAYnVja2V0L3g=\n",
        "origin",
        "b's3://***'",
        ("SEC", "RET", "bucket/x"),
        id="binary-credentials",
    ),
    pytest.param(
        b"remotes:\n  origin: !custom 's3://u:SEC RET@bucket/x'\n",
        "origin",
        "s3://***",
        ("SEC", "RET", "bucket/x"),
        id="tagged-scalar-credentials",
    ),
    pytest.param(
        b"remotes:\n  origin: !!binary czM6Ly9nb29kL3g=\n",
        "origin",
        "b's3://good/x'",
        (),
        id="valid-binary",
    ),
    pytest.param(
        b"remotes:\n  origin: !custom s3://good/x\n",
        "origin",
        "s3://good/x",
        (),
        id="valid-tagged-scalar",
    ),
    pytest.param(
        b"remotes:\n  origin: ['s3://u:SEC RET@bucket/x']\n",
        "origin",
        "a list",
        ("SEC", "RET", "bucket/x"),
        id="entry-list",
    ),
    pytest.param(
        b"remotes:\n  origin: {u: 's3://u:SEC RET@bucket/x'}\n",
        "origin",
        "a mapping",
        ("SEC", "RET", "bucket/x"),
        id="entry-mapping",
    ),
    pytest.param(
        b"remotes:\n  origin: !custom ['s3://u:SEC RET@bucket/x']\n",
        "origin",
        "a list",
        ("SEC", "RET", "bucket/x"),
        id="entry-tagged-list",
    ),
    pytest.param(
        b"remotes:\n  origin: !custom {u: 's3://u:SEC RET@bucket/x'}\n",
        "origin",
        "a mapping",
        ("SEC", "RET", "bucket/x"),
        id="entry-tagged-mapping",
    ),
]

_RAW_REMOTE_NAMES = [
    pytest.param(
        b"remotes:\n  's3://u:SEC RET@bucket/x': s3://good/x\n",
        "***",
        "s3://good/x",
        ("SEC", "RET", "bucket/x"),
        id="name-url-password-space",
    ),
    pytest.param(
        b"remotes:\n  'SEC@RET': s3://good/x\n",
        "***",
        "s3://good/x",
        ("SEC", "RET"),
        id="name-at",
    ),
    pytest.param(
        b"remotes:\n  'SEC:RET': s3://good/x\n",
        "***",
        "s3://good/x",
        ("SEC", "RET"),
        id="name-colon",
    ),
    pytest.param(
        b"remotes:\n  'SEC/RET': s3://good/x\n",
        "***",
        "s3://good/x",
        ("SEC", "RET"),
        id="name-slash",
    ),
    pytest.param(
        b'remotes:\n  "SEC\\tRET": s3://good/x\n',
        "***",
        "s3://good/x",
        ("SEC", "RET"),
        id="name-c0-tab",
    ),
    pytest.param(
        b'remotes:\n  "SEC\\x7fRET": s3://good/x\n',
        "***",
        "s3://good/x",
        ("SEC", "RET"),
        id="name-del",
    ),
    pytest.param(
        b'remotes:\n  "SEC\\x9bRET": s3://good/x\n',
        "***",
        "s3://good/x",
        ("SEC", "RET"),
        id="name-c1",
    ),
    pytest.param(
        b"remotes:\n  's3://u:SEC RET@bucket.example/x': s3://good/x\n",
        "***",
        "s3://good/x",
        ("SEC", "RET", "bucket.example/x"),
        id="name-url-periods",
    ),
    pytest.param(
        b"remotes:\n  'my.remote!': s3://good/x\n",
        "my.remote!",
        "s3://good/x",
        (),
        id="name-harmless-period",
    ),
]


def _helper_raw_config_project(
    tmp_path: pathlib.Path, raw_config: bytes, scope: str
) -> tuple[pathlib.Path, pathlib.Path, dict[pathlib.Path, bytes]]:
    root, home = helpers.git_project(tmp_path)
    paths = {
        "local": root / ".pivot" / "config.yaml",
        "global": home / ".config" / "pivot" / "config.yaml",
    }
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"{}\n")
    paths[scope].write_bytes(raw_config)
    before = {path: path.read_bytes() for path in paths.values()}
    return root, home, before


# --- config list tests ---


def test_config_list_shows_defaults(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    with isolated_pivot_dir(runner, tmp_path):
        result = runner.invoke(cli.cli, ["config", "list"])

        assert result.exit_code == 0
        assert "cache.dir" in result.output
        assert "core.max_workers" in result.output


def test_config_list_shows_local_override(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    with isolated_pivot_dir(runner, tmp_path):
        pathlib.Path(".pivot/config.yaml").write_text("cache:\n  dir: /custom\n")

        result = runner.invoke(cli.cli, ["config", "list"])

        assert result.exit_code == 0
        assert "/custom" in result.output
        assert "local" in result.output


def test_config_list_json_output(runner: click.testing.CliRunner, tmp_path: pathlib.Path) -> None:
    with isolated_pivot_dir(runner, tmp_path):
        result = runner.invoke(cli.cli, ["config", "list", "--json"])

        assert result.exit_code == 0
        data = json.loads(result.output)
        assert "cache" in data
        assert "core" in data


def test_config_list_local_only(runner: click.testing.CliRunner, tmp_path: pathlib.Path) -> None:
    with isolated_pivot_dir(runner, tmp_path):
        pathlib.Path(".pivot/config.yaml").write_text("cache:\n  dir: /local\n")

        result = runner.invoke(cli.cli, ["config", "list", "--local"])

        assert result.exit_code == 0
        assert "/local" in result.output


# --- config get tests ---


def test_config_get_returns_value(runner: click.testing.CliRunner, tmp_path: pathlib.Path) -> None:
    with isolated_pivot_dir(runner, tmp_path):
        pathlib.Path(".pivot/config.yaml").write_text("cache:\n  dir: /custom\n")

        result = runner.invoke(cli.cli, ["config", "get", "cache.dir"])

        assert result.exit_code == 0
        assert "/custom" in result.output


def test_config_get_returns_default(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    with isolated_pivot_dir(runner, tmp_path):
        result = runner.invoke(cli.cli, ["config", "get", "core.max_workers"])

        assert result.exit_code == 0
        assert "-2" in result.output
        assert "default" in result.output


def test_config_get_json_output(runner: click.testing.CliRunner, tmp_path: pathlib.Path) -> None:
    with isolated_pivot_dir(runner, tmp_path):
        result = runner.invoke(cli.cli, ["config", "get", "cache.dir", "--json"])

        assert result.exit_code == 0
        data = json.loads(result.output)
        assert "key" in data
        assert "value" in data
        assert "source" in data


def test_config_get_reports_the_pivot_052_cache_default(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """In the default layout, an unset cache.dir prints 0.5.2's exact bytes."""
    with isolated_pivot_dir(runner, tmp_path):
        text = runner.invoke(cli.cli, ["config", "get", "cache.dir"])
        as_json = runner.invoke(cli.cli, ["config", "get", "cache.dir", "--json"])
        listed = runner.invoke(cli.cli, ["config", "list"])
        listed_json = runner.invoke(cli.cli, ["config", "list", "--json"])

    assert text.exit_code == 0, text.output
    assert text.output == "cache.dir = .pivot/cache (default)\n"
    assert as_json.exit_code == 0, as_json.output
    assert as_json.output == '{"key": "cache.dir", "value": ".pivot/cache", "source": "default"}\n'
    assert "cache.dir = .pivot/cache (default)\n" in listed.output
    assert json.loads(listed_json.output)["cache"]["dir"] == ".pivot/cache"


def test_config_get_reports_the_configured_state_cache_default(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """With core.state_dir set, the reported cache default is the real `<state dir>/cache`."""
    with isolated_pivot_dir(runner, tmp_path):
        pathlib.Path(".pivot/config.yaml").write_text("core:\n  state_dir: altstate\n")
        text = runner.invoke(cli.cli, ["config", "get", "cache.dir"])
        as_json = runner.invoke(cli.cli, ["config", "get", "cache.dir", "--json"])
        listed_json = runner.invoke(cli.cli, ["config", "list", "--json"])

    assert text.exit_code == 0, text.output
    assert text.output == "cache.dir = altstate/cache (default)\n"
    data = json.loads(as_json.output)
    assert data["value"] == "altstate/cache"
    assert data["source"] == "default"
    assert json.loads(listed_json.output)["cache"]["dir"] == "altstate/cache"


@pytest.mark.parametrize(("scope", "options", "source"), _RAW_READ_SCOPES)
@pytest.mark.parametrize(("raw_config", "name", "shown", "hidden"), _RAW_REMOTE_VALUES)
def test_raw_config_get_masks_refused_remote_urls(
    tmp_path: pathlib.Path,
    scope: str,
    options: tuple[str, ...],
    source: str,
    raw_config: bytes,
    name: str,
    shown: str,
    hidden: tuple[str, ...],
) -> None:
    """Raw inspection masks URLs and containers and writes scalar text identically as JSON."""
    root, home, before = _helper_raw_config_project(tmp_path, raw_config, scope)
    key = f"remotes.{name}"

    text = helpers.run_pivot(root, home, "config", "get", *options, key)
    as_json = helpers.run_pivot(root, home, "config", "get", *options, "--json", key)

    assert text.returncode == 0, text.stdout + text.stderr
    assert text.stdout == f"{key} = {shown} ({source})\n", text.stdout
    assert as_json.returncode == 0, as_json.stdout + as_json.stderr
    assert json.loads(as_json.stdout) == {
        "key": key,
        "value": shown,
        "source": source,
    }, as_json.stdout
    output = text.stdout + text.stderr + as_json.stdout + as_json.stderr
    assert [part for part in hidden if part in output] == [], output
    assert "Unexpected" not in output, output
    assert {path: path.read_bytes() for path in before} == before, "Inspection rewrote config"


@pytest.mark.parametrize(
    ("scope", "options", "source"),
    [
        pytest.param("local", ("--local",), "local", id="local"),
        pytest.param("global", ("--global",), "global", id="global"),
    ],
)
@pytest.mark.parametrize(
    ("raw_config", "name", "shown", "hidden"), [*_RAW_REMOTE_VALUES, *_RAW_REMOTE_NAMES]
)
def test_raw_config_list_masks_remote_names_and_urls(
    tmp_path: pathlib.Path,
    scope: str,
    options: tuple[str, ...],
    source: str,
    raw_config: bytes,
    name: str,
    shown: str,
    hidden: tuple[str, ...],
) -> None:
    """Raw listings share name and URL masking without refusing readable files."""
    root, home, before = _helper_raw_config_project(tmp_path, raw_config, scope)

    text = helpers.run_pivot(root, home, "config", "list", *options)
    as_json = helpers.run_pivot(root, home, "config", "list", *options, "--json")

    assert text.returncode == 0, text.stdout + text.stderr
    assert text.stdout.startswith(f"remotes.{name} = {shown} ("), text.stdout
    assert as_json.returncode == 0, as_json.stdout + as_json.stderr
    assert json.loads(as_json.stdout) == {"remotes": {name: shown}}, as_json.stdout
    output = text.stdout + text.stderr + as_json.stdout + as_json.stderr
    assert [part for part in hidden if part in output] == [], output
    assert "Unexpected" not in output, output
    assert {path: path.read_bytes() for path in before} == before, "Inspection rewrote config"


@pytest.mark.parametrize(
    ("scope", "options", "source"),
    [
        pytest.param("local", ("--local",), "local", id="local"),
        pytest.param("global", ("--global",), "global", id="global"),
    ],
)
def test_raw_config_list_shows_a_remote_list_field_by_its_kind(
    tmp_path: pathlib.Path, scope: str, options: tuple[str, ...], source: str
) -> None:
    """A whole remotes list shows by kind without reading URLs from its items."""
    root, home, before = _helper_raw_config_project(
        tmp_path, b"remotes: ['s3://u:SEC RET@bucket/x']\n", scope
    )

    text = helpers.run_pivot(root, home, "config", "list", *options)
    as_json = helpers.run_pivot(root, home, "config", "list", *options, "--json")

    assert text.returncode == 0, text.stdout + text.stderr
    assert text.stdout == f"remotes = a list ({source})\n", text.stdout
    assert as_json.returncode == 0, as_json.stdout + as_json.stderr
    assert json.loads(as_json.stdout) == {"remotes": "a list"}, as_json.stdout
    output = text.stdout + text.stderr + as_json.stdout + as_json.stderr
    assert [part for part in ("SEC", "RET", "bucket/x") if part in output] == [], output
    assert "Unexpected" not in output, output
    assert {path: path.read_bytes() for path in before} == before, "Inspection rewrote config"


@pytest.mark.parametrize(
    ("scope", "options"),
    [
        pytest.param("local", ("--local",), id="local"),
        pytest.param("global", ("--global",), id="global"),
    ],
)
@pytest.mark.parametrize(
    ("raw_config", "listed", "row_start"),
    [
        pytest.param(
            b"remotes:\n  7: s3://good/x\n",
            {"remotes": {"7": "s3://good/x"}},
            "remotes.7 = s3://good/x (",
            id="integer-name",
        ),
        pytest.param(
            b"remotes:\n  true: s3://good/x\n",
            {"remotes": {"true": "s3://good/x"}},
            "remotes.True = s3://good/x (",
            id="boolean-name",
        ),
    ],
)
def test_raw_config_list_shows_non_string_remote_names(
    tmp_path: pathlib.Path,
    scope: str,
    options: tuple[str, ...],
    raw_config: bytes,
    listed: dict[str, dict[str, str]],
    row_start: str,
) -> None:
    """Raw listings show integer and boolean YAML remote names: the text form renders the key as
    text, as other rows render their key segments, and JSON keeps it as JSON writes it."""
    root, home, before = _helper_raw_config_project(tmp_path, raw_config, scope)

    text = helpers.run_pivot(root, home, "config", "list", *options)
    as_json = helpers.run_pivot(root, home, "config", "list", *options, "--json")

    assert text.returncode == 0, text.stdout + text.stderr
    assert text.stdout.startswith(row_start), text.stdout
    assert as_json.returncode == 0, as_json.stdout + as_json.stderr
    assert json.loads(as_json.stdout) == listed, as_json.stdout
    output = text.stdout + text.stderr + as_json.stdout + as_json.stderr
    assert "Unexpected" not in output, output
    assert {path: path.read_bytes() for path in before} == before, "Inspection rewrote config"


@pytest.mark.parametrize(
    ("scope", "options", "source"),
    [
        pytest.param("local", (), "unknown", id="local-effective"),
        pytest.param("local", ("--local",), "local", id="local-explicit"),
        pytest.param("global", (), "unknown", id="global-effective"),
        pytest.param("global", ("--global",), "global", id="global-explicit"),
    ],
)
@pytest.mark.parametrize(
    "raw_config",
    [
        pytest.param(b"remotes:\n  's3://u:SEC RET@bucket/x': s3://good/x\n", id="unsafe-name"),
        pytest.param(b"remotes: ['s3://u:SEC RET@bucket/x']\n", id="remotes-list"),
    ],
)
def test_raw_config_get_keeps_an_absent_remote_absent(
    tmp_path: pathlib.Path,
    scope: str,
    options: tuple[str, ...],
    source: str,
    raw_config: bytes,
) -> None:
    """An unsafe name or a remotes list keeps an absent origin value absent."""
    root, home, before = _helper_raw_config_project(tmp_path, raw_config, scope)

    text = helpers.run_pivot(root, home, "config", "get", *options, "remotes.origin")
    as_json = helpers.run_pivot(root, home, "config", "get", *options, "--json", "remotes.origin")

    assert text.returncode == 0, text.stdout + text.stderr
    assert text.stdout == f"remotes.origin = (not set) ({source})\n", text.stdout
    assert as_json.returncode == 0, as_json.stdout + as_json.stderr
    assert json.loads(as_json.stdout) == {
        "key": "remotes.origin",
        "value": None,
        "source": source,
    }, as_json.stdout
    output = text.stdout + text.stderr + as_json.stdout + as_json.stderr
    assert [part for part in ("SEC", "RET") if part in output] == [], output
    assert "Unexpected" not in output, output
    assert {path: path.read_bytes() for path in before} == before, "Inspection rewrote config"


@pytest.mark.parametrize(("scope", "options", "source"), _RAW_READ_SCOPES)
def test_raw_config_inspection_preserves_other_stored_values(
    tmp_path: pathlib.Path, scope: str, options: tuple[str, ...], source: str
) -> None:
    """Only remote entries use refusal masking; other fields keep free-text URL redaction."""
    root, home, before = _helper_raw_config_project(
        tmp_path, b"default_remote: 'https://someuser@host/x'\n", scope
    )

    text = helpers.run_pivot(root, home, "config", "get", *options, "default_remote")
    as_json = helpers.run_pivot(root, home, "config", "get", *options, "--json", "default_remote")
    listed = helpers.run_pivot(root, home, "config", "list", f"--{scope}")
    listed_json = helpers.run_pivot(root, home, "config", "list", f"--{scope}", "--json")

    assert text.returncode == 0, text.stdout + text.stderr
    assert text.stdout == f"default_remote = https://***@host/x ({source})\n", text.stdout
    assert as_json.returncode == 0, as_json.stdout + as_json.stderr
    assert json.loads(as_json.stdout) == {
        "key": "default_remote",
        "value": "https://***@host/x",
        "source": source,
    }, as_json.stdout
    assert listed.returncode == 0, listed.stdout + listed.stderr
    assert listed.stdout == f"default_remote = https://***@host/x ({scope})\n", listed.stdout
    assert listed_json.returncode == 0, listed_json.stdout + listed_json.stderr
    assert json.loads(listed_json.stdout) == {"default_remote": "https://***@host/x"}
    output = (
        text.stdout
        + text.stderr
        + as_json.stdout
        + as_json.stderr
        + listed.stdout
        + listed.stderr
        + listed_json.stdout
        + listed_json.stderr
    )
    assert "someuser" not in output, output
    assert {path: path.read_bytes() for path in before} == before, "Inspection rewrote config"


def test_config_get_unknown_key_errors(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    with isolated_pivot_dir(runner, tmp_path):
        result = runner.invoke(cli.cli, ["config", "get", "unknown.key"])

        assert result.exit_code != 0
        assert "unknown" in result.output.lower()


# --- config set tests ---


def test_config_set_creates_value(runner: click.testing.CliRunner, tmp_path: pathlib.Path) -> None:
    with isolated_pivot_dir(runner, tmp_path):
        result = runner.invoke(cli.cli, ["config", "set", "cache.dir", "/custom"])

        assert result.exit_code == 0
        assert "cache.dir" in result.output

        config_file = pathlib.Path(".pivot/config.yaml")
        assert config_file.exists()
        assert "/custom" in config_file.read_text()


def test_config_set_rejects_an_empty_state_dir_without_writing(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """An empty core.state_dir is invalid before config persistence."""
    with isolated_pivot_dir(runner, tmp_path):
        config_file = pathlib.Path(".pivot/config.yaml")
        config_file.write_text("core:\n  max_workers: 2\n")
        before = config_file.read_text()

        result = runner.invoke(cli.cli, ["config", "set", "core.state_dir", ""])

        assert result.exit_code != 0
        assert "must be a path" in result.output
        assert config_file.read_text() == before


def test_config_set_validates_value(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    with isolated_pivot_dir(runner, tmp_path):
        result = runner.invoke(cli.cli, ["config", "set", "core.max_workers", "not-a-number"])

        assert result.exit_code != 0
        assert "integer" in result.output.lower() or "invalid" in result.output.lower()


def test_config_set_coerces_string_to_int(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    with isolated_pivot_dir(runner, tmp_path):
        result = runner.invoke(cli.cli, ["config", "set", "core.max_workers", "4"])

        assert result.exit_code == 0

        config_file = pathlib.Path(".pivot/config.yaml")
        content = config_file.read_text()
        assert "max_workers: 4" in content


def test_config_set_global_flag(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    global_config = tmp_path / ".config" / "pivot" / "config.yaml"

    from pivot import config_files

    monkeypatch.setattr(config_files, "get_global_config_path", lambda: global_config)

    with isolated_pivot_dir(runner, tmp_path):
        result = runner.invoke(cli.cli, ["config", "set", "--global", "display.precision", "3"])

        assert result.exit_code == 0
        assert global_config.exists()


def test_config_set_global_rejects_project_state_dir(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """core.state_dir is local because it identifies one project's own state."""
    global_config = tmp_path / ".config" / "pivot" / "config.yaml"

    from pivot import config_files

    monkeypatch.setattr(config_files, "get_global_config_path", lambda: global_config)

    with isolated_pivot_dir(runner, tmp_path):
        result = runner.invoke(cli.cli, ["config", "set", "--global", "core.state_dir", "shared"])

    assert result.exit_code != 0
    assert "is ignored; set it in" in result.output
    assert not global_config.exists()


def test_config_set_state_dir_updates_the_current_process(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """The state resolver drops its old value after config set."""
    with isolated_pivot_dir(runner, tmp_path):
        root = pathlib.Path.cwd()
        assert state_dir_mod.get_state_dir() == root / ".pivot"

        result = runner.invoke(cli.cli, ["config", "set", "core.state_dir", "alternate-state"])

        assert result.exit_code == 0, result.output
        assert state_dir_mod.get_state_dir() == root / "alternate-state"
        assert sorted(path.name for path in (root / ".pivot").iterdir()) == [
            "config.yaml",
            "config.yaml.lock",
        ]


@pytest.mark.parametrize(
    "target_kind",
    [
        pytest.param("file", id="existing-file"),
        pytest.param("dangling-symlink", id="dangling-symlink"),
        pytest.param("file-parent", id="file-parent"),
    ],
)
def test_config_set_refuses_unusable_state_dir_without_writing(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, target_kind: str
) -> None:
    """State-dir validation happens before the config writer changes the marker file."""
    with isolated_pivot_dir(runner, tmp_path):
        root = pathlib.Path.cwd()
        config_path = root / ".pivot" / "config.yaml"
        config_path.write_text("core:\n  max_workers: 2\n")
        before = config_path.read_text()
        if target_kind == "file":
            (root / "state").write_text("not a directory")
            value = "state"
        elif target_kind == "dangling-symlink":
            (root / "state").symlink_to(root / "missing")
            value = "state"
        else:
            (root / "parent").write_text("not a directory")
            value = "parent/state"

        result = runner.invoke(cli.cli, ["config", "set", "core.state_dir", value])

        assert result.exit_code != 0
        assert config_path.read_text() == before


def test_config_set_checkout_mode_comma_separated(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    with isolated_pivot_dir(runner, tmp_path):
        result = runner.invoke(cli.cli, ["config", "set", "cache.checkout_mode", "symlink,copy"])

        assert result.exit_code == 0

        config_file = pathlib.Path(".pivot/config.yaml")
        content = config_file.read_text()
        assert "symlink" in content
        assert "copy" in content


def test_config_set_remote(runner: click.testing.CliRunner, tmp_path: pathlib.Path) -> None:
    with isolated_pivot_dir(runner, tmp_path):
        result = runner.invoke(cli.cli, ["config", "set", "remotes.origin", "s3://my-bucket/cache"])

        assert result.exit_code == 0

        config_file = pathlib.Path(".pivot/config.yaml")
        content = config_file.read_text()
        assert "origin" in content
        assert "s3://my-bucket/cache" in content


def test_config_set_gs_remote(runner: click.testing.CliRunner, tmp_path: pathlib.Path) -> None:
    with isolated_pivot_dir(runner, tmp_path):
        result = runner.invoke(cli.cli, ["config", "set", "remotes.gcs", "gs://my-bucket/cache"])

        assert result.exit_code == 0, result.output
        assert "gs://my-bucket/cache" in pathlib.Path(".pivot/config.yaml").read_text()


def test_config_set_invalid_remote_url(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    with isolated_pivot_dir(runner, tmp_path):
        result = runner.invoke(cli.cli, ["config", "set", "remotes.origin", "not-an-s3-url"])

        assert result.exit_code != 0
        assert "s3://" in result.output.lower()


# --- config unset tests ---


def test_config_unset_removes_value(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    with isolated_pivot_dir(runner, tmp_path):
        pathlib.Path(".pivot/config.yaml").write_text("cache:\n  dir: /custom\n")

        result = runner.invoke(cli.cli, ["config", "unset", "cache.dir"])

        assert result.exit_code == 0
        assert "removed" in result.output.lower() or "unset" in result.output.lower()

        config_file = pathlib.Path(".pivot/config.yaml")
        content = config_file.read_text()
        assert "/custom" not in content


def test_config_unset_missing_key(runner: click.testing.CliRunner, tmp_path: pathlib.Path) -> None:
    with isolated_pivot_dir(runner, tmp_path):
        result = runner.invoke(cli.cli, ["config", "unset", "cache.dir"])

        assert result.exit_code == 0
        assert "not found" in result.output.lower() or "not set" in result.output.lower()


def test_config_unset_global_flag(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    global_config = tmp_path / ".config" / "pivot" / "config.yaml"
    global_config.parent.mkdir(parents=True)
    global_config.write_text("display:\n  precision: 3\n")

    from pivot import config_files

    monkeypatch.setattr(config_files, "get_global_config_path", lambda: global_config)

    with isolated_pivot_dir(runner, tmp_path):
        result = runner.invoke(cli.cli, ["config", "unset", "--global", "display.precision"])

        assert result.exit_code == 0

        content = global_config.read_text()
        assert "precision" not in content


@pytest.mark.parametrize(
    "args",
    [
        pytest.param(("set", "remotes.origin", "s3://b/p"), id="set"),
        pytest.param(("unset", "remotes.origin"), id="unset"),
    ],
)
def test_config_edit_refuses_a_config_that_is_not_a_mapping(
    tmp_path: pathlib.Path, args: tuple[str, ...]
) -> None:
    """`config set` and `config unset` on a file whose top level is a list fail with one error
    that names the file, and leave the file as it is."""
    root, home = helpers.git_project(tmp_path)
    config_path = root / ".pivot" / "config.yaml"
    config_path.write_text("- ab\n")

    result = helpers.run_pivot(root, home, "config", *args)

    assert result.returncode == 1, result.stdout + result.stderr
    errors = [line for line in result.stderr.splitlines() if line.startswith("Error:")]
    assert len(errors) == 1, result.stderr
    assert str(config_path) in errors[0], result.stderr
    assert "not a mapping" in errors[0], result.stderr
    assert config_path.read_text() == "- ab\n"


def test_config_set_keeps_a_file_of_only_comments(tmp_path: pathlib.Path) -> None:
    """`config set` on a project file that holds only a comment keeps the comment."""
    root, home = helpers.git_project(tmp_path)
    config_path = root / ".pivot" / "config.yaml"
    config_path.write_text("# keep me\n")

    helpers.ok(helpers.run_pivot(root, home, "config", "set", "remotes.origin", "s3://b/p"))

    assert config_path.read_text() == "# keep me\nremotes:\n  origin: s3://b/p\n"


@pytest.mark.parametrize(
    "mode", [pytest.param(0o644, id="mode-644"), pytest.param(0o604, id="mode-604")]
)
def test_config_set_keeps_the_mode_of_the_project_file(tmp_path: pathlib.Path, mode: int) -> None:
    """`config set` leaves the project file's mode as it was, one no common umask gives a new
    file (0o604) included."""
    root, home = helpers.git_project(tmp_path)
    config_path = root / ".pivot" / "config.yaml"
    config_path.write_text("core:\n  max_workers: 4\n")
    config_path.chmod(mode)

    helpers.ok(helpers.run_pivot(root, home, "config", "set", "remotes.origin", "s3://b/p"))

    assert stat.S_IMODE(config_path.stat().st_mode) == mode


def test_config_set_global_writes_through_a_linked_global_file(tmp_path: pathlib.Path) -> None:
    """`config set --global` on a global file that is a link edits the file it names and
    leaves the link in place."""
    root, home = helpers.git_project(tmp_path)
    target = tmp_path / "elsewhere" / "global.yaml"
    target.parent.mkdir()
    target.write_text("# mine\ncore:\n  max_workers: 2\n")
    global_link = home / ".config" / "pivot" / "config.yaml"
    global_link.parent.mkdir(parents=True)
    global_link.symlink_to(target)

    helpers.ok(helpers.run_pivot(root, home, "config", "set", "--global", "remotes.g", "s3://g/p"))

    assert global_link.is_symlink(), "the global file is no longer a link"
    assert os.readlink(global_link) == str(target)
    assert target.read_text() == "# mine\ncore:\n  max_workers: 2\nremotes:\n  g: s3://g/p\n"


# --- config help tests ---


def test_config_help_shows_subcommands(runner: click.testing.CliRunner) -> None:
    result = runner.invoke(cli.cli, ["config", "--help"])

    assert result.exit_code == 0
    assert "list" in result.output
    assert "get" in result.output
    assert "set" in result.output
    assert "unset" in result.output


def test_config_set_help_shows_options(runner: click.testing.CliRunner) -> None:
    result = runner.invoke(cli.cli, ["config", "set", "--help"])

    assert result.exit_code == 0
    assert "--global" in result.output


def test_config_list_help_shows_options(runner: click.testing.CliRunner) -> None:
    result = runner.invoke(cli.cli, ["config", "list", "--help"])

    assert result.exit_code == 0
    assert "--json" in result.output
    assert "--local" in result.output or "--global" in result.output


# --- config get --global/--local tests ---


def test_config_get_global_flag(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """config get --global reads from global config only."""
    # Set up global config path before entering isolated filesystem
    global_dir = tmp_path / "global"
    global_dir.mkdir()
    global_config = global_dir / "config.yaml"
    global_config.write_text("display:\n  precision: 7\n")

    from pivot import config_files

    monkeypatch.setattr(config_files, "get_global_config_path", lambda: global_config)

    with isolated_pivot_dir(runner, tmp_path):
        # Set local value (different from global)
        local_config = pathlib.Path(".pivot/config.yaml")
        local_config.write_text("display:\n  precision: 3\n")

        result = runner.invoke(cli.cli, ["config", "get", "--global", "display.precision"])

        assert result.exit_code == 0
        assert "7" in result.output  # Global value, not local


def test_config_get_local_flag(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
) -> None:
    """config get --local reads from local config only."""
    with isolated_pivot_dir(runner, tmp_path):
        # Set local value
        local_config = pathlib.Path(".pivot/config.yaml")
        local_config.write_text("display:\n  precision: 3\n")

        result = runner.invoke(cli.cli, ["config", "get", "--local", "display.precision"])

        assert result.exit_code == 0
        assert "3" in result.output  # Local value


def test_config_get_global_local_mutually_exclusive(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
) -> None:
    """config get --global --local should error."""
    with isolated_pivot_dir(runner, tmp_path):
        result = runner.invoke(
            cli.cli, ["config", "get", "--global", "--local", "display.precision"]
        )

        assert result.exit_code != 0
        assert "Cannot use both" in result.output


def test_config_get_help_shows_scope_options(runner: click.testing.CliRunner) -> None:
    """config get --help should show --global and --local options."""
    result = runner.invoke(cli.cli, ["config", "get", "--help"])

    assert result.exit_code == 0
    assert "--global" in result.output
    assert "--local" in result.output
