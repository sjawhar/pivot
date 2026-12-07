from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from tests import helpers

if TYPE_CHECKING:
    import pathlib


@pytest.mark.parametrize(
    ("scope", "raw_config", "listed"),
    [
        pytest.param(
            "local",
            b"remotes:\n  origin: s3://good/y\n",
            "remotes.origin = s3://good/y (local)\n",
            id="row-1-origin",
        ),
        pytest.param(
            "local",
            b"remotes:\n  'my.remote!': s3://good/x\n",
            "remotes.my.remote! = s3://good/x (local)\n",
            id="row-2-period-name",
        ),
        pytest.param(
            "global",
            b"remotes:\n  g.r: s3://good/z\n",
            "remotes.g.r = s3://good/z (global)\n",
            id="row-3-global-period-name",
        ),
        pytest.param(
            "local",
            b"remotes:\n  'a@b': s3://good/x\n",
            "remotes.***:1 = s3://good/x (local)\n",
            id="row-6-masked-name",
        ),
        pytest.param(
            "local",
            b"remotes:\n  2020-01-01: s3://good/w\n",
            "remotes.2020-01-01 = s3://good/w (local)\n",
            id="row-7-date-name",
        ),
        pytest.param(
            "local",
            b"remotes:\n  5: s3://good/v\n",
            "remotes.5 = s3://good/v (local)\n",
            id="row-7-integer-name",
        ),
        pytest.param(
            "local",
            b"remotes:\n  true: s3://good/u\n",
            "remotes.True = s3://good/u (local)\n",
            id="row-7-boolean-name",
        ),
        pytest.param(
            "local", b"extra:\n  2: x\n", "extra.2 = x (local)\n", id="row-7a-integer-key"
        ),
        pytest.param(
            "local", b"extra:\n  a.b: y\n", "extra.a.b = y (local)\n", id="row-7a-period-key"
        ),
        pytest.param(
            "local", b"2026-01-01: x\n", "2026-01-01 = x (local)\n", id="row-7a-top-level-date-key"
        ),
        pytest.param(
            "local",
            b"resources:\n  2026-01-01: 1\n",
            "resources.2026-01-01 = 1 (local)\n",
            id="row-7a-date-resource-key",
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
            id="row-4-project-period-name",
        ),
        pytest.param(
            "global",
            b"remotes:\n  g.r: s3://good/z\n",
            "remotes.g.r",
            id="row-4-global-period-name",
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
            id="row-5-remote-in-each-file",
        ),
        pytest.param(
            {"local": b"resources:\n  GPU: 2\n"},
            "resources.",
            ["resources.gpu = 2 (local)"],
            id="row-7b-uppercase-resource",
        ),
        pytest.param(
            {"local": b"resources:\n  a.b: 1\n"},
            "resources.",
            ["resources.a.b = 1 (local)"],
            id="row-7c-period-resource",
        ),
        pytest.param(
            {"global": b"resources:\n  Disk: 3\n", "local": b"resources:\n  gpu: 2\n"},
            "resources.",
            ["resources.disk = 3 (global)", "resources.gpu = 2 (local)"],
            id="row-7d-resource-in-each-file",
        ),
        pytest.param(
            {"global": b"resources:\n  gpu: 1\n", "local": b"resources:\n  gpu: 2\n"},
            "resources.",
            ["resources.gpu = 2 (local)"],
            id="row-7d-resource-in-both-files",
        ),
    ],
)
def test_merged_config_list_labels_each_row_with_the_file_in_effect(
    tmp_path: pathlib.Path, files: dict[str, bytes], prefix: str, rows: list[str]
) -> None:
    """The merged listing labels a remote with the file that holds its whole name, the project
    file first, and a resource with the file that holds a key naming it after `strip()` and
    `casefold()`, the project file first."""
    root, home, paths = helpers.git_project_with_config(tmp_path, files)

    text = helpers.run_pivot(root, home, "config", "list")

    assert text.returncode == 0, text.stdout + text.stderr
    shown = sorted(line for line in text.stdout.splitlines() if line.startswith(prefix))
    assert shown == rows, text.stdout
    assert "Unexpected" not in text.stdout + text.stderr, text.stdout + text.stderr
    assert {scope: paths[scope].read_bytes() for scope in files} == files, (
        "Inspection rewrote config"
    )
