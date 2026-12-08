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


@pytest.mark.parametrize(
    ("before", "args", "after", "output", "listed"),
    [
        pytest.param(
            "!!str core:\n  run_history_retention: 5\n",
            ("set", "core.max_workers", "2"),
            "core:\n  run_history_retention: 5\n  max_workers: 2\n",
            "Set core.max_workers = 2 in local config\n",
            "core.max_workers = 2 (local)\ncore.run_history_retention = 5 (local)\n",
            id="set-under-a-str-tagged-key",
        ),
        pytest.param(
            "!!str remotes:\n  origin: s3://good/y\n",
            ("set", "remotes.backup", "s3://good/z"),
            "remotes:\n  origin: s3://good/y\n  backup: s3://good/z\n",
            "Set remotes.backup = s3://good/z in local config\n",
            "remotes.origin = s3://good/y (local)\nremotes.backup = s3://good/z (local)\n",
            id="set-remote-under-a-str-tagged-remotes-key",
        ),
        pytest.param(
            "!!str remotes:\n  origin: s3://good/y\n  backup: s3://good/z\n",
            ("unset", "remotes.origin"),
            "remotes:\n  backup: s3://good/z\n",
            "Removed remotes.origin from local config\n",
            "remotes.backup = s3://good/z (local)\n",
            id="unset-under-a-str-tagged-key",
        ),
        pytest.param(
            "!!str remotes:\n  origin: s3://good/y\ncache:\n  dir: x\n",
            ("unset", "cache.dir"),
            "remotes:\n  origin: s3://good/y\n",
            "Removed cache.dir from local config\n",
            "remotes.origin = s3://good/y (local)\n",
            id="unset-beside-a-str-tagged-key",
        ),
    ],
)
def test_config_edit_writes_a_str_tagged_key_as_its_text(
    tmp_path: pathlib.Path, before: str, args: tuple[str, ...], after: str, output: str, listed: str
) -> None:
    """`config set` and `config unset` read a key tagged `!!str` as its text: the edit finds the
    key and says what it did, and the file it writes holds that key with no tag and every other
    entry, which `config list --local` then lists."""
    root, home = helpers.git_project(tmp_path)
    config_path = root / ".pivot" / "config.yaml"
    config_path.write_text(before)

    edit = helpers.run_pivot(root, home, "config", *args)
    listing = helpers.run_pivot(root, home, "config", "list", "--local")

    assert edit.returncode == 0, edit.stdout + edit.stderr
    assert edit.stdout == output, edit.stdout
    assert config_path.read_text() == after
    assert listing.returncode == 0, listing.stdout + listing.stderr
    assert listing.stdout == listed, listing.stdout


# --- config set and unset write only text that reads back as the edited file ---

# `config set` and `config unset` on each config file: its scope, as `config list` and the
# message name it, and the option that edits it
_EDITED_FILES = [
    pytest.param("local", (), id="project-file"),
    pytest.param("global", ("--global",), id="global-file"),
]

# A flow mapping whose key is an alias of another's key: ruamel writes the alias with no space
# before its colon (`{*k: 2}`), which YAML reads as an alias named `k:`, which no anchor defines
_ALIAS_KEY = b"foo: {&k a: 1}\nbar: {*k : 2}\n"


@pytest.mark.parametrize(("scope", "scope_args"), _EDITED_FILES)
@pytest.mark.parametrize(
    ("before", "edit", "listed"),
    [
        pytest.param(
            _ALIAS_KEY,
            ("set", "cache.dir", "y"),
            "bar.a = 2 ({scope})\nfoo.a = 1 ({scope})\n",
            id="set-beside-an-alias-key",
        ),
        pytest.param(
            _ALIAS_KEY + b"cache: {dir: x}\n",
            ("unset", "cache.dir"),
            "bar.a = 2 ({scope})\ncache.dir = x ({scope})\nfoo.a = 1 ({scope})\n",
            id="unset-beside-an-alias-key",
        ),
        pytest.param(
            b"foo: !!pairs [{a: 1}]\n",
            ("set", "cache.dir", "y"),
            "foo = ('a', 1) ({scope})\n",
            id="set-beside-pairs-written-as-lists",
        ),
        pytest.param(
            b"d: &d {dir: x, checkout_mode: [copy]}\ncache:\n  <<: *d\n",
            ("unset", "cache.dir"),
            "cache.checkout_mode = copy ({scope})\ncache.dir = x ({scope})\n"
            + "d.checkout_mode = copy ({scope})\nd.dir = x ({scope})\n",
            id="unset-an-inherited-key-beside-another",
        ),
        pytest.param(
            b"d: &d {dir: x}\ncache: {<<: *d, checkout_mode: [copy]}\n",
            ("unset", "cache.dir"),
            "cache.checkout_mode = copy ({scope})\ncache.dir = x ({scope})\nd.dir = x ({scope})\n",
            id="unset-an-inherited-key-beside-an-own-key",
        ),
        pytest.param(
            b"d: &d {dir: x}\ncache: &c {<<: *d, checkout_mode: [copy]}\nother: *c\n",
            ("unset", "cache.dir"),
            "cache.checkout_mode = copy ({scope})\ncache.dir = x ({scope})\nd.dir = x ({scope})\n"
            + "other.checkout_mode = copy ({scope})\nother.dir = x ({scope})\n",
            id="unset-an-inherited-key-beside-an-own-key-of-a-shared-mapping",
        ),
    ],
)
def test_config_edit_refuses_text_that_reads_back_as_another_file(
    tmp_path: pathlib.Path,
    scope: str,
    scope_args: tuple[str, ...],
    before: bytes,
    edit: tuple[str, ...],
    listed: str,
) -> None:
    """An edit whose text the reader refuses or reads as other data exits 1 with one error
    naming the file and leaves it byte for byte as it was. This includes undefined aliases,
    pairs written as lists, and an inherited key an unset cannot remove without changing the
    merge; the scoped listing reads the project or global file as before."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: before})
    path = paths[scope]

    proc = helpers.run_pivot(root, home, "config", *edit, *scope_args)
    listing = helpers.run_pivot(root, home, "config", "list", f"--{scope}")

    refusal = f"Error: Cannot write {path} without changing what it means; the file is unchanged\n"
    assert (proc.returncode, proc.stdout, proc.stderr) == (1, "", refusal)
    assert path.read_bytes() == before, "The refused edit changed the file"
    assert (listing.returncode, listing.stdout, listing.stderr) == (
        0,
        listed.format(scope=scope),
        "",
    )


@pytest.mark.parametrize(("scope", "scope_args"), _EDITED_FILES)
@pytest.mark.parametrize(
    ("before", "edit", "output", "after", "listed"),
    [
        pytest.param(
            b"# note\nresources: {gpu: 2}  # two\n",
            ("set", "cache.dir", "y"),
            "Set cache.dir = y in {scope} config\n",
            b"# note\nresources: {gpu: 2}  # two\ncache:\n  dir: y\n",
            "cache.dir = y ({scope})\nresources.gpu = 2 ({scope})\n",
            id="set-keeps-comments",
        ),
        pytest.param(
            b"resources: { gpu : 2 }  # keep\n",
            ("set", "cache.dir", "y"),
            "Set cache.dir = y in {scope} config\n",
            b"resources: {gpu: 2}     # keep\ncache:\n  dir: y\n",
            "cache.dir = y ({scope})\nresources.gpu = 2 ({scope})\n",
            id="set-respaces-a-flow-mapping",
        ),
        pytest.param(
            b"foo: !custom x\n",
            ("set", "cache.dir", "y"),
            "Set cache.dir = y in {scope} config\n",
            b"foo: !custom x\ncache:\n  dir: y\n",
            "cache.dir = y ({scope})\nfoo = x ({scope})\n",
            id="set-keeps-a-tagged-scalar",
        ),
        pytest.param(
            b"a: &x 1\nb: *x\n",
            ("set", "cache.dir", "y"),
            "Set cache.dir = y in {scope} config\n",
            b"a: &x 1\nb: *x\ncache:\n  dir: y\n",
            "a = 1 ({scope})\nb = 1 ({scope})\ncache.dir = y ({scope})\n",
            id="set-keeps-an-anchor-and-its-alias",
        ),
        pytest.param(
            b"cache: {dir: x}\n",
            ("set", "cache.checkout_mode", "copy"),
            "Set cache.checkout_mode = copy in {scope} config\n",
            b"cache: {dir: x, checkout_mode: [copy]}\n",
            "cache.checkout_mode = copy ({scope})\ncache.dir = x ({scope})\n",
            id="set-a-list",
        ),
        pytest.param(
            b"foo: []\n",
            ("set", "cache.dir", "y"),
            "Set cache.dir = y in {scope} config\n",
            b"foo: []\ncache:\n  dir: y\n",
            "cache.dir = y ({scope})\nfoo =  ({scope})\n",
            id="set-beside-an-empty-list",
        ),
        pytest.param(
            b"foo: []\ncache: {dir: x}\n",
            ("unset", "cache.dir"),
            "Removed cache.dir from {scope} config\n",
            b"foo: []\n",
            "foo =  ({scope})\n",
            id="unset-beside-an-empty-list",
        ),
        pytest.param(
            b"defaults: &d {foo: 1}\n<<: *d\n",
            ("set", "cache.dir", "y"),
            "Set cache.dir = y in {scope} config\n",
            b"defaults: &d {foo: 1}\n<<: *d\ncache:\n  dir: y\n",
            "cache.dir = y ({scope})\ndefaults.foo = 1 ({scope})\nfoo = 1 ({scope})\n",
            id="set-beside-a-merge-key",
        ),
        pytest.param(
            _ALIAS_KEY,
            ("unset", "cache.dir"),
            "Key cache.dir not set in {scope} config\n",
            _ALIAS_KEY,
            "bar.a = 2 ({scope})\nfoo.a = 1 ({scope})\n",
            id="unset-that-removes-nothing-beside-an-alias-key",
        ),
        pytest.param(
            b"d: &d {dir: x, checkout_mode: [copy]}\ncache:\n  <<: *d\n  dir: z\n",
            ("unset", "cache.dir"),
            "Removed cache.dir from {scope} config\n",
            b"d: &d {dir: x, checkout_mode: [copy]}\ncache:\n  <<: *d\n",
            "cache.checkout_mode = copy ({scope})\ncache.dir = x ({scope})\n"
            + "d.checkout_mode = copy ({scope})\nd.dir = x ({scope})\n",
            id="unset-an-own-key-over-a-merge-key",
        ),
        pytest.param(
            b"base: &b {default_remote: origin}\n<<: *b\ndefault_remote: other\n",
            ("unset", "default_remote"),
            "Removed default_remote from {scope} config\n",
            b"base: &b {default_remote: origin}\n<<: *b\n",
            "base.default_remote = origin ({scope})\ndefault_remote = origin ({scope})\n",
            id="unset-an-own-key-over-a-top-level-merge-key",
        ),
        pytest.param(
            b"a: &a {dir: x}\nb: &b {dir: y, checkout_mode: [copy]}\n"
            + b"cache:\n  <<: [*a, *b]\n  dir: z\n",
            ("unset", "cache.dir"),
            "Removed cache.dir from {scope} config\n",
            b"a: &a {dir: x}\nb: &b {dir: y, checkout_mode: [copy]}\ncache:\n  <<: [*a, *b]\n",
            "a.dir = x ({scope})\nb.checkout_mode = copy ({scope})\nb.dir = y ({scope})\n"
            + "cache.checkout_mode = copy ({scope})\ncache.dir = x ({scope})\n",
            id="unset-an-own-key-over-two-merge-sources",
        ),
        pytest.param(
            b"cache: &c {dir: x, checkout_mode: [copy]}\nother: {<<: *c}\n",
            ("set", "cache.dir", "y"),
            "Set cache.dir = y in {scope} config\n",
            b"cache: &c {dir: y, checkout_mode: [copy]}\nother: {<<: *c}\n",
            "cache.checkout_mode = copy ({scope})\ncache.dir = y ({scope})\n"
            + "other.checkout_mode = copy ({scope})\nother.dir = y ({scope})\n",
            id="set-a-key-of-a-mapping-another-merges",
        ),
        pytest.param(
            b"cache: &c {checkout_mode: [copy]}\nother: {<<: *c}\n",
            ("set", "cache.dir", "y"),
            "Set cache.dir = y in {scope} config\n",
            b"cache: &c {checkout_mode: [copy], dir: y}\nother: {<<: *c}\n",
            "cache.checkout_mode = copy ({scope})\ncache.dir = y ({scope})\n"
            + "other.checkout_mode = copy ({scope})\nother.dir = y ({scope})\n",
            id="set-a-new-key-of-a-mapping-another-merges",
        ),
        pytest.param(
            b"cache: &c {dir: x, checkout_mode: [copy]}\nother: {<<: *c}\n",
            ("unset", "cache.dir"),
            "Removed cache.dir from {scope} config\n",
            b"cache: &c {checkout_mode: [copy]}\nother: {<<: *c}\n",
            "cache.checkout_mode = copy ({scope})\nother.checkout_mode = copy ({scope})\n",
            id="unset-a-key-of-a-mapping-another-merges",
        ),
        pytest.param(
            b"d: &d {dir: x}\ncache:\n  <<: *d\n",
            ("unset", "cache.dir"),
            "Removed cache.dir from {scope} config\n",
            b"d: {dir: x}\n",
            "d.dir = x ({scope})\n",
            id="unset-the-only-key-a-mapping-inherits",
        ),
        pytest.param(
            b"d: &d {checkout_mode: [copy], dir: x}\ncache:\n  dir: z\n  <<: *d\n",
            ("unset", "cache.dir"),
            "Removed cache.dir from {scope} config\n",
            b"d: &d {checkout_mode: [copy], dir: x}\ncache:\n  <<: *d\n",
            "cache.checkout_mode = copy ({scope})\ncache.dir = x ({scope})\n"
            + "d.checkout_mode = copy ({scope})\nd.dir = x ({scope})\n",
            id="unset-an-own-key-written-before-its-merge-key",
        ),
        pytest.param(
            b"b: &b {dir: x}\nd: &d {<<: *b, checkout_mode: [copy]}\ncache: {<<: *d, dir: z}\n",
            ("unset", "cache.dir"),
            "Removed cache.dir from {scope} config\n",
            b"b: &b {dir: x}\nd: &d {<<: *b, checkout_mode: [copy]}\ncache: {<<: *d}\n",
            "b.dir = x ({scope})\ncache.checkout_mode = copy ({scope})\n"
            + "cache.dir = x ({scope})\nd.checkout_mode = copy ({scope})\nd.dir = x ({scope})\n",
            id="unset-an-own-key-over-a-merge-of-a-merge",
        ),
        pytest.param(
            b"base: &b\n  cache: {dir: x}\n<<: *b\n",
            ("unset", "cache.dir"),
            "Removed cache.dir from {scope} config\n",
            b"base: &b\n  cache: {}\n<<: *b\n",
            "No configuration set\n",
            id="unset-the-last-key-of-a-mapping-a-merge-key-gives",
        ),
        pytest.param(
            b"base: &b\n  remotes: {origin: s3://good/x}\n<<: *b\n",
            ("unset", "remotes.origin"),
            "Removed remotes.origin from {scope} config\n",
            b"base: &b\n  remotes: {}\n<<: *b\n",
            "base.remotes = {{}} ({scope})\n",
            id="unset-the-last-remote-of-remotes-a-merge-key-gives",
        ),
        pytest.param(
            b"d: &d {dir: x}\ncache: &c {<<: *d, dir: z}\nother: *c\n",
            ("unset", "cache.dir"),
            "Removed cache.dir from {scope} config\n",
            b"d: &d {dir: x}\ncache: &c {<<: *d}\nother: *c\n",
            "cache.dir = x ({scope})\nd.dir = x ({scope})\nother.dir = x ({scope})\n",
            id="unset-an-own-key-of-a-shared-mapping-over-its-merge-key",
        ),
        pytest.param(
            b"d: &d {dir: x}\ncache: &c {<<: *d}\nother: *c\n",
            ("unset", "cache.dir"),
            "Removed cache.dir from {scope} config\n",
            b"d: {dir: x}\nother: {}\n",
            "d.dir = x ({scope})\n",
            id="unset-the-only-key-a-shared-mapping-inherits",
        ),
        pytest.param(
            b"d: &d {dir: x}\ncache: &c {<<: *d}\nother: [*c]\n",
            ("unset", "cache.dir"),
            "Removed cache.dir from {scope} config\n",
            b"d: {dir: x}\nother: [{}]\n",
            "d.dir = x ({scope})\nother = {{}} ({scope})\n",
            id="unset-the-only-key-a-mapping-a-list-shares-inherits",
        ),
    ],
)
def test_config_edit_writes_text_that_reads_back_as_the_edited_file(
    tmp_path: pathlib.Path,
    scope: str,
    scope_args: tuple[str, ...],
    before: bytes,
    edit: tuple[str, ...],
    output: str,
    after: bytes,
    listed: str,
) -> None:
    """An edit writes text that reads back as the edited file, keeping comments, tags, aliases
    and lists. Removing an own key reveals an inherited value in the reader's order, and
    mappings that merge an edited source get its edited entries. An unset that removes nothing
    writes nothing, though the file could not be written back as it means."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: before})
    path = paths[scope]

    proc = helpers.run_pivot(root, home, "config", *edit, *scope_args)
    listing = helpers.run_pivot(root, home, "config", "list", f"--{scope}")

    assert (proc.returncode, proc.stdout, proc.stderr) == (0, output.format(scope=scope), "")
    assert path.read_bytes() == after
    assert (listing.returncode, listing.stdout, listing.stderr) == (
        0,
        listed.format(scope=scope),
        "",
    )


@pytest.mark.parametrize(("scope", "scope_args"), _EDITED_FILES)
def test_config_set_warns_once_for_an_anchor_given_twice(
    tmp_path: pathlib.Path, scope: str, scope_args: tuple[str, ...]
) -> None:
    """`config set` on a file that gives one anchor twice warns once, as its read of the file
    does: reading the text it writes back gives no second warning."""
    before = b"a: &plain 1\nb: &plain 2\n"
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: before})

    proc = helpers.run_pivot(root, home, "config", "set", "cache.dir", "y", *scope_args)

    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stderr.count("found duplicate anchor 'plain'") == 1, proc.stderr
    assert paths[scope].read_bytes() == before + b"cache:\n  dir: y\n"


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
