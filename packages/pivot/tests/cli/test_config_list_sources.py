from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from tests import helpers

if TYPE_CHECKING:
    import pathlib


_URL_KEY_RESOURCES = b"resources:\n  'https://someuser@h': 1\n"


@pytest.mark.parametrize(
    ("scope", "raw_config", "listed"),
    [
        pytest.param(
            "local",
            b"remotes:\n  origin: s3://good/y\n",
            "remotes.origin = s3://good/y (local)\n",
            id="remote-origin",
        ),
        pytest.param(
            "local",
            b"remotes:\n  'my.remote!': s3://good/x\n",
            "remotes.my.remote! = s3://good/x (local)\n",
            id="remote-name-with-a-period",
        ),
        pytest.param(
            "global",
            b"remotes:\n  g.r: s3://good/z\n",
            "remotes.g.r = s3://good/z (global)\n",
            id="global-remote-name-with-a-period",
        ),
        pytest.param(
            "local",
            b"remotes:\n  'bad:name': s3://good/x\n",
            "remotes.***:1 = s3://good/x (local)\n",
            id="masked-remote-name",
        ),
        pytest.param(
            "local",
            b"remotes:\n  2020-01-01: s3://good/w\n",
            "remotes.2020-01-01 = s3://good/w (local)\n",
            id="date-remote-name",
        ),
        pytest.param(
            "local",
            b"remotes:\n  5: s3://good/v\n",
            "remotes.5 = s3://good/v (local)\n",
            id="integer-remote-name",
        ),
        pytest.param(
            "local",
            b"remotes:\n  true: s3://good/u\n",
            "remotes.True = s3://good/u (local)\n",
            id="boolean-remote-name",
        ),
        pytest.param(
            "local",
            b"resources:\n  a.b: 1\n",
            "resources.a.b = 1 (local)\n",
            id="resource-name-with-a-period",
        ),
        pytest.param(
            "local",
            b"resources:\n  5: 1\n",
            "resources.5 = 1 (local)\n",
            id="integer-resource-name",
        ),
        pytest.param(
            "local",
            b"resources:\n  true: 1\n",
            "resources.True = 1 (local)\n",
            id="boolean-resource-name",
        ),
        pytest.param(
            "local",
            b"resources:\n  2026-01-01: 1\n",
            "resources.2026-01-01 = 1 (local)\n",
            id="date-resource-name",
        ),
        pytest.param(
            "local", b"foo:\n  a.b: x\n", "foo.a.b = x (local)\n", id="unknown-key-with-a-period"
        ),
        pytest.param("local", b"foo:\n  5: x\n", "foo.5 = x (local)\n", id="unknown-integer-key"),
        pytest.param(
            "local", b"foo:\n  true: x\n", "foo.True = x (local)\n", id="unknown-boolean-key"
        ),
        pytest.param(
            "local", b"2026-01-01: x\n", "2026-01-01 = x (local)\n", id="top-level-date-key"
        ),
    ],
)
def test_scoped_config_list_labels_every_row_with_the_file_it_reads(
    tmp_path: pathlib.Path, scope: str, raw_config: bytes, listed: str
) -> None:
    """A scoped listing labels every row with the one file it reads: the key's text, however
    YAML read it, never decides the label."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: raw_config})

    text = helpers.run_pivot(root, home, "config", "list", f"--{scope}")

    assert text.returncode == 0, text.stdout + text.stderr
    assert text.stdout == listed, text.stdout
    assert "Unexpected" not in text.stdout + text.stderr, text.stdout + text.stderr
    assert paths[scope].read_bytes() == raw_config, "Inspection rewrote config"


@pytest.mark.parametrize(
    "options", [pytest.param((), id="text"), pytest.param(("--json",), id="json")]
)
@pytest.mark.parametrize(
    ("scope", "raw_config", "key"),
    [
        pytest.param(
            "local",
            b"remotes:\n  'my.remote!': s3://good/x\n",
            "remotes.my.remote!",
            id="project-remote-name-with-a-period",
        ),
        pytest.param(
            "global",
            b"remotes:\n  g.r: s3://good/z\n",
            "remotes.g.r",
            id="global-remote-name-with-a-period",
        ),
    ],
)
def test_merged_config_list_refuses_a_remote_name_the_model_refuses(
    tmp_path: pathlib.Path, scope: str, raw_config: bytes, key: str, options: tuple[str, ...]
) -> None:
    """The merged listing passes the config model, which refuses a remote name holding a period:
    it exits 1 and names the remote's key and the file that holds it."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: raw_config})

    refused = helpers.run_pivot(root, home, "config", "list", *options)

    assert refused.returncode == 1, refused.stdout + refused.stderr
    assert f"Invalid config {key} in {paths[scope]}: " in refused.stderr, refused.stderr
    assert "Unexpected" not in refused.stdout + refused.stderr, refused.stdout + refused.stderr
    assert paths[scope].read_bytes() == raw_config, "Inspection rewrote config"


@pytest.mark.parametrize(
    ("files", "prefix", "rows"),
    [
        pytest.param(
            {
                "local": b"remotes:\n  origin: s3://good/y\n",
                "global": b"remotes:\n  backup: s3://good/z\n",
            },
            "remotes.",
            ["remotes.backup = s3://good/z (global)", "remotes.origin = s3://good/y (local)"],
            id="remote-in-each-file",
        ),
        pytest.param(
            {"local": b"resources:\n  a.b: 1\n", "global": b"resources:\n  g.h: 2\n"},
            "resources.",
            ["resources.a.b = 1 (local)", "resources.g.h = 2 (global)"],
            id="resource-name-with-a-period-in-each-file",
        ),
        pytest.param(
            {"local": b"resources:\n  GPU: 2\n", "global": b"resources:\n  ' Disk ': 1\n"},
            "resources.",
            ["resources.disk = 1 (global)", "resources.gpu = 2 (local)"],
            id="resource-name-the-model-changes",
        ),
        pytest.param(
            {"global": b"resources:\n  gpu: 1\n", "local": b"resources:\n  gpu: 2\n"},
            "resources.",
            ["resources.gpu = 2 (local)"],
            id="resource-in-both-files",
        ),
    ],
)
def test_merged_config_list_labels_each_row_with_the_file_in_effect(
    tmp_path: pathlib.Path, files: dict[str, bytes], prefix: str, rows: list[str]
) -> None:
    """The merged listing labels a remote with the file that holds its whole name, the project
    file first, and a resource with the file that holds a key naming it after the model's
    resource-name rule (`strip()`, then `casefold()`), the project file first."""
    root, home, paths = helpers.git_project_with_config(tmp_path, files)

    text = helpers.run_pivot(root, home, "config", "list")

    assert text.returncode == 0, text.stdout + text.stderr
    shown = sorted(line for line in text.stdout.splitlines() if line.startswith(prefix))
    assert shown == rows, text.stdout
    assert "Unexpected" not in text.stdout + text.stderr, text.stdout + text.stderr
    assert {scope: paths[scope].read_bytes() for scope in files} == files, (
        "Inspection rewrote config"
    )


def test_merged_config_list_labels_rows_of_plain_keys(tmp_path: pathlib.Path) -> None:
    """A project resource is `(local)`, a global `cache.dir` `(global)`, a global
    `core.state_dir` `(global, ignored)` with its own value, and every row neither file sets
    `(default)`."""
    state_dir = tmp_path / "sd"
    cache_dir = tmp_path / "gc"
    files = {
        "local": b"resources:\n  c: 3\n",
        "global": f"core:\n  state_dir: {state_dir}\ncache:\n  dir: {cache_dir}\n".encode(),
    }
    root, home, paths = helpers.git_project_with_config(tmp_path, files)

    text = helpers.run_pivot(root, home, "config", "list")

    assert text.returncode == 0, text.stdout + text.stderr
    set_rows = [
        f"cache.dir = {cache_dir} (global)",
        f"core.state_dir = {state_dir} (global, ignored)",
        "resources.c = 3 (local)",
    ]
    lines = text.stdout.splitlines()
    assert [line for line in lines if line in set_rows] == set_rows, text.stdout
    defaults = [line for line in lines if line not in set_rows]
    assert defaults, text.stdout
    assert [line for line in defaults if not line.endswith(" (default)")] == [], text.stdout
    assert "Unexpected" not in text.stdout + text.stderr, text.stdout + text.stderr
    assert {scope: paths[scope].read_bytes() for scope in files} == files, (
        "Inspection rewrote config"
    )


def test_merged_config_reads_the_project_file_before_the_global_file(
    tmp_path: pathlib.Path,
) -> None:
    """Where both files set a remote, a resource and `cache.dir`, the merged listing and
    `config get --json cache.dir` show the project file's value with `(local)`."""
    files = {
        "local": b"remotes:\n  origin: s3://good/local\n"
        + b"resources:\n  a.b: 1\n"
        + b"cache:\n  dir: local-cache\n",
        "global": b"remotes:\n  origin: s3://good/global\n"
        + b"resources:\n  a.b: 2\n"
        + b"cache:\n  dir: global-cache\n",
    }
    root, home, paths = helpers.git_project_with_config(tmp_path, files)

    text = helpers.run_pivot(root, home, "config", "list")
    as_json = helpers.run_pivot(root, home, "config", "get", "--json", "cache.dir")

    assert text.returncode == 0, text.stdout + text.stderr
    shown = [
        line
        for line in text.stdout.splitlines()
        if line.startswith(("remotes.", "resources.", "cache.dir "))
    ]
    assert shown == [
        "cache.dir = local-cache (local)",
        "remotes.origin = s3://good/local (local)",
        "resources.a.b = 1 (local)",
    ], text.stdout
    assert as_json.returncode == 0, as_json.stdout + as_json.stderr
    assert json.loads(as_json.stdout) == {
        "key": "cache.dir",
        "value": "local-cache",
        "source": "local",
    }, as_json.stdout
    output = text.stdout + text.stderr + as_json.stdout + as_json.stderr
    assert "Unexpected" not in output, output
    assert {scope: paths[scope].read_bytes() for scope in files} == files, (
        "Inspection rewrote config"
    )


@pytest.mark.parametrize(
    ("scope", "raw_config", "listed"),
    [
        pytest.param(
            "local",
            _URL_KEY_RESOURCES,
            "resources.https://***@h = 1 (local)\n",
            id="project-resource-name",
        ),
        pytest.param(
            "global",
            _URL_KEY_RESOURCES,
            "resources.https://***@h = 1 (global)\n",
            id="global-resource-name",
        ),
        pytest.param(
            "local",
            b"foo:\n  'https://someuser@h': x\n",
            "foo.https://***@h = x (local)\n",
            id="unknown-key",
        ),
        pytest.param(
            "local",
            b"foo:\n  'https://someuser@h': 1\n  'https://otheruser@h': 2\n",
            "foo.https://***@h = 2 (local)\nfoo.https://***@h = 1 (local)\n",
            id="two-keys-hidden-to-one-text",
        ),
        pytest.param(
            "local",
            b"'https://someuser@h': 1\nresources:\n  a: [{'https://someuser@h': 2}]\n",
            "https://***@h = 1 (local)\nresources.a = {'https://***@h': 2} (local)\n",
            id="top-level-key-and-key-in-a-list-value",
        ),
        pytest.param(
            "local",
            b"cache:\n  dir: 'https://someuser@h/c'\nremotes:\n  'bad@name': s3://good/x\n",
            "cache.dir = https://***@h/c (local)\nremotes.***:1 = s3://good/x (local)\n",
            id="url-value-and-masked-remote-name",
        ),
    ],
)
def test_scoped_config_list_hides_url_user_info_in_a_key(
    tmp_path: pathlib.Path, scope: str, raw_config: bytes, listed: str
) -> None:
    """A scoped listing shows `***` in place of the user-info of a URL a key holds, as it does in
    a value, keeps the `***:<n>` form of a masked remote name, and labels each row with the file
    it reads."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: raw_config})

    text = helpers.run_pivot(root, home, "config", "list", f"--{scope}")

    assert text.returncode == 0, text.stdout + text.stderr
    assert text.stdout == listed, text.stdout
    output = text.stdout + text.stderr
    assert "Unexpected" not in output, output
    assert [user for user in ("someuser", "otheruser") if user in output] == [], output
    assert paths[scope].read_bytes() == raw_config, "Inspection rewrote config"


def test_merged_config_list_hides_url_user_info_in_a_resource_name(
    tmp_path: pathlib.Path,
) -> None:
    """The merged listing shows `***` in place of the user-info of a URL a resource name holds,
    and labels the row with the file that holds the name as written."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {"local": _URL_KEY_RESOURCES})

    text = helpers.run_pivot(root, home, "config", "list")

    assert text.returncode == 0, text.stdout + text.stderr
    shown = [line for line in text.stdout.splitlines() if line.startswith("resources.")]
    assert shown == ["resources.https://***@h = 1 (local)"], text.stdout
    output = text.stdout + text.stderr
    assert "Unexpected" not in output, output
    assert "someuser" not in output, output
    assert paths["local"].read_bytes() == _URL_KEY_RESOURCES, "Inspection rewrote config"
