from __future__ import annotations

import json
import time
from typing import TYPE_CHECKING

import pytest

from tests import helpers
from tests.cli import config_file_cases

if TYPE_CHECKING:
    import pathlib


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
            "local",
            b"resources: {!!binary IEdQVSA=: 1}\n",
            "resources.b' GPU ' = 1 (local)\n",
            id="binary-resource-name",
        ),
        pytest.param(
            "global",
            b"remotes: {!!binary b3JpZ2lu: s3://good/x}\n",
            "remotes.b'origin' = s3://good/x (global)\n",
            id="global-binary-remote-name",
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
        pytest.param(
            {"local": b"cache:\n  !!str dir: my-cache\n"},
            "cache.dir ",
            ["cache.dir = my-cache (local)"],
            id="str-tagged-key",
        ),
        pytest.param(
            {"local": b"!custom resources:\n  gpu: 2\n", "global": b"resources:\n  gpu: 1\n"},
            "resources.",
            ["resources.gpu = 1 (global)"],
            id="tagged-key-kept-apart-from-its-text",
        ),
        pytest.param(
            {"local": b"!!str default_remote: origin\n"},
            "default_remote ",
            ["default_remote = origin (local)"],
            id="str-tagged-default-remote-key",
        ),
        pytest.param(
            {"global": b"!!str default_remote: origin\n"},
            "default_remote ",
            ["default_remote = origin (global)"],
            id="str-tagged-default-remote-key-in-the-global-file",
        ),
        pytest.param(
            {"local": b"resources: {!!binary IEdQVSA=: 1}\n"},
            "resources.",
            ["resources.gpu = 1 (local)"],
            id="binary-resource-name-in-the-project-file",
        ),
        pytest.param(
            {"global": b"resources: {!!binary IEdQVSA=: 1}\n"},
            "resources.",
            ["resources.gpu = 1 (global)"],
            id="binary-resource-name-in-the-global-file",
        ),
        pytest.param(
            {
                "local": b"remotes: {!!binary b3JpZ2lu: s3://good/x}\n",
                "global": b"remotes: {origin: s3://good/g}\n",
            },
            "remotes.",
            ["remotes.origin = s3://good/x (local)"],
            id="binary-remote-name-in-the-project-file",
        ),
        pytest.param(
            {"global": b"remotes: {!!binary b3JpZ2lu: s3://good/x}\n"},
            "remotes.",
            ["remotes.origin = s3://good/x (global)"],
            id="binary-remote-name-in-the-global-file",
        ),
        pytest.param(
            {
                "local": b"remotes: {!!binary b3JpZ2lu: s3://good/local}\n",
                "global": b"remotes: {!!binary b3JpZ2lu: s3://good/g-bytes, origin: s3://good/g}\n",
            },
            "remotes.",
            ["remotes.origin = s3://good/g (global)"],
            id="global-text-remote-after-a-project-binary-override",
        ),
        pytest.param(
            {
                "local": b"remotes: {origin: s3://good/local}\n",
                "global": b"remotes: {origin: s3://good/g, !!binary b3JpZ2lu: s3://good/g-bytes}\n",
            },
            "remotes.",
            ["remotes.origin = s3://good/g-bytes (global)"],
            id="global-binary-remote-after-a-project-text-override",
        ),
        pytest.param(
            {
                "local": b"remotes: {!!binary b3JpZ2lu: s3://good/local}\n",
                "global": b"remotes: {origin: s3://good/g, !!binary b3JpZ2lu: s3://good/g-bytes}\n",
            },
            "remotes.",
            ["remotes.origin = s3://good/local (local)"],
            id="project-binary-remote-after-the-global-text-name",
        ),
        pytest.param(
            {
                "local": b"remotes: {origin: s3://good/local}\n",
                "global": b"remotes: {!!binary b3JpZ2lu: s3://good/g-bytes, origin: s3://good/g}\n",
            },
            "remotes.",
            ["remotes.origin = s3://good/local (local)"],
            id="project-text-remote-after-the-global-binary-name",
        ),
        pytest.param(
            {
                "local": b"resources: {!!binary IEdQVSA=: 1}\n",
                "global": b"resources: {!!binary IEdQVSA=: 2, ' GPU ': 3}\n",
            },
            "resources.",
            ["resources.gpu = 3 (global)"],
            id="global-text-resource-after-a-project-binary-override",
        ),
        pytest.param(
            {
                "local": b"resources: {gpu: 1}\n",
                "global": b"resources: {gpu: 2, !!binary Z3B1: 3}\n",
            },
            "resources.",
            ["resources.gpu = 3 (global)"],
            id="global-binary-resource-after-a-project-text-override",
        ),
        pytest.param(
            {
                "local": b"resources: {!!binary Z3B1: 1}\n",
                "global": b"resources: {gpu: 2, !!binary Z3B1: 3}\n",
            },
            "resources.",
            ["resources.gpu = 1 (local)"],
            id="project-binary-resource-after-the-global-text-name",
        ),
        pytest.param(
            {
                "local": b"resources: {gpu: 1}\n",
                "global": b"resources: {!!binary Z3B1: 2, gpu: 3}\n",
            },
            "resources.",
            ["resources.gpu = 1 (local)"],
            id="project-text-resource-after-the-global-binary-name",
        ),
    ],
)
def test_merged_config_list_labels_each_row_with_the_file_in_effect(
    tmp_path: pathlib.Path, files: dict[str, bytes], prefix: str, rows: list[str]
) -> None:
    """The merged listing labels a remote with the file that holds its whole name, the project
    file first, and a resource with the file that holds a key naming it after the model's
    resource-name rule (`strip()`, then `casefold()`), the project file first. A key tagged
    `!!str` is read as its text; a key under another tag (`!custom resources`) is a key of its
    own, which neither the model nor a row's label reads as its text. A `!!binary` resource or
    remote name, bytes, names the entry the model reads it as, its text (` GPU ` as resource
    `gpu`), so its row is labeled with its file too. Where keys of one name stand in both files,
    the label names the file of the entry the model keeps: the merge puts each key where the
    global file first holds it, else after those, the project file's value replacing the global
    file's under one key, and the last entry of a name stands, so a global key after the key the
    project file overrides wins."""
    root, home, paths = helpers.git_project_with_config(tmp_path, files)

    text = helpers.run_pivot(root, home, "config", "list")

    assert text.returncode == 0, text.stdout + text.stderr
    shown = sorted(line for line in text.stdout.splitlines() if line.startswith(prefix))
    assert shown == rows, text.stdout
    assert "Unexpected" not in text.stdout + text.stderr, text.stdout + text.stderr
    assert {scope: paths[scope].read_bytes() for scope in files} == files, (
        "Inspection rewrote config"
    )


@pytest.mark.parametrize("scope", ["local", "global"])
def test_config_get_matches_a_binary_remote_name_as_the_file_writes_it(
    tmp_path: pathlib.Path, scope: str
) -> None:
    """`config get remotes.origin` matches a remote name as the file writes it: a `!!binary`
    name is bytes, not the text `origin`, so a file that holds only that name leaves the key not
    set, though the merged listing labels the remote the model reads from it with its file."""
    raw_config = b"remotes: {!!binary b3JpZ2lu: s3://good/x}\n"
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: raw_config})

    got = helpers.run_pivot(root, home, "config", "get", "remotes.origin")

    assert (got.returncode, got.stdout, got.stderr) == (
        0,
        "remotes.origin = (not set) (unknown)\n",
        "",
    ), got.stdout + got.stderr
    assert paths[scope].read_bytes() == raw_config, "Inspection rewrote config"


# How many resources the file of `test_merged_config_list_labels_many_resources_within_30_seconds`
# holds
_MANY_RESOURCES = 1_500


@pytest.mark.parametrize("scope", ["local", "global"])
def test_merged_config_list_labels_many_resources_within_30_seconds(
    tmp_path: pathlib.Path, scope: str
) -> None:
    """With 1,500 resources in one config file, the merged listing shows each one's value labeled
    with that file within 30 seconds: it reads each file once for its model and every row's
    label, not once per row."""
    raw_config = (
        "resources:\n" + "".join(f"  r{index}: {index + 1}\n" for index in range(_MANY_RESOURCES))
    ).encode()
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: raw_config})

    start = time.monotonic()
    text = helpers.run_pivot(root, home, "config", "list")
    took = time.monotonic() - start

    assert (text.returncode, text.stderr) == (0, ""), (text.returncode, text.stderr[-300:])
    shown = sorted(line for line in text.stdout.splitlines() if line.startswith("resources."))
    rows = sorted(f"resources.r{index} = {index + 1} ({scope})" for index in range(_MANY_RESOURCES))
    assert shown == rows, text.stdout[-2000:]
    assert took < 30, f"config list took {took:.1f} s"
    assert paths[scope].read_bytes() == raw_config, "Inspection rewrote config"


# The warning a config command prints inside a project whose merged configuration holds a global
# `core.state_dir`
_GLOBAL_STATE_DIR_IGNORED = "core.state_dir in <global file> is ignored; set it in <project file>\n"
_GLOBAL_CORE_WITH_SHARED_MAPPING = b"core: {state_dir: /globalstate, a: &m {x: 1}, b: *m}\n"
_GLOBAL_CORE_WITH_SHARED_EMPTY_DAG = (
    config_file_cases.mappings_doubled(40)
    .replace("foo:\n", "core:\n", 1)
    .replace("{v: 1}", "{}", 1)
    + "  state_dir: *m39\n"
).encode()


@pytest.mark.parametrize(
    ("raw_config", "got", "listed", "warning"),
    [
        pytest.param(
            b"core: {max_workers: 2}\n!custom core: {state_dir: /tmp/x}\n",
            "core.state_dir = /tmp/x (global, ignored)\n",
            "core.max_workers = 2 (global)\ncore.state_dir = /tmp/x (global, ignored)\n",
            "",
            id="tagged-twin-holding-state-dir",
        ),
        pytest.param(
            b"!custom core: {state_dir: /tmp/t}\ncore: {state_dir: /tmp/p}\n",
            "core.state_dir = /tmp/p (global, ignored)\n",
            "core.state_dir = /tmp/t (global, ignored)\n"
            + "core.state_dir = /tmp/p (global, ignored)\n",
            _GLOBAL_STATE_DIR_IGNORED,
            id="both-twins-holding-state-dir",
        ),
        pytest.param(
            b"core: {state_dir: a, !custom state_dir: b}\n",
            "core.state_dir = a (global, ignored)\n",
            "core.state_dir = a (global, ignored)\ncore.state_dir = b (global, ignored)\n",
            _GLOBAL_STATE_DIR_IGNORED,
            id="state-dir-key-and-its-tagged-twin",
        ),
        pytest.param(
            b"core: {!custom state_dir: /x}\n",
            "core.state_dir = /x (global, ignored)\n",
            "core.state_dir = /x (global, ignored)\n",
            "",
            id="tagged-state-dir-key",
        ),
    ],
)
def test_global_state_dir_is_ignored_inside_a_project_whatever_its_key_s_tag(
    tmp_path: pathlib.Path, raw_config: bytes, got: str, listed: str, warning: str
) -> None:
    """Inside a project, `config get --global core.state_dir` and `config list --global` label
    each value whose key path's text is `core.state_dir` `(global, ignored)`, under a key with a
    tag YAML does not define (`!custom core`) too; `config get` takes the text key first. The
    warning that the value is ignored prints only where the merged configuration holds it,
    under keys with no such tag."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {"global": raw_config})
    warned = warning.replace("<global file>", str(paths["global"])).replace(
        "<project file>", str(paths["local"])
    )

    get = helpers.run_pivot(root, home, "config", "get", "--global", "core.state_dir")
    listing = helpers.run_pivot(root, home, "config", "list", "--global")

    for proc, shown in ((get, got), (listing, listed)):
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert proc.stdout == shown, proc.stdout
        assert proc.stderr == warned, proc.stderr
    assert paths["global"].read_bytes() == raw_config, "Inspection rewrote config"


@pytest.mark.parametrize(
    ("raw_config", "options", "expected"),
    [
        pytest.param(
            _GLOBAL_CORE_WITH_SHARED_MAPPING,
            (),
            (0, "core = a mapping (global)\n", _GLOBAL_STATE_DIR_IGNORED),
            id="plain-with-warning",
        ),
        pytest.param(
            _GLOBAL_CORE_WITH_SHARED_MAPPING,
            ("--json",),
            (0, json.dumps({"core": "a mapping"}, indent=2) + "\n", ""),
            id="json-without-warning",
        ),
        pytest.param(
            _GLOBAL_CORE_WITH_SHARED_MAPPING
            + config_file_cases.mappings_chained("m", 1000)
            .replace("manchors:\n", "default_remote:\n", 1)
            .encode(),
            (),
            (
                1,
                "",
                "Error: Invalid YAML in <global file>: cannot build the value at line 1002\n",
            ),
            id="later-refusal-without-warning",
        ),
        pytest.param(
            b"core: {state_dir: {}, max_workers: 2}\n",
            (),
            (0, "core.max_workers = 2 (global)\n", ""),
            id="empty-map-plain",
        ),
        pytest.param(
            b"core: {state_dir: {}, max_workers: 2}\n",
            ("--json",),
            (0, json.dumps({"core": {"state_dir": {}, "max_workers": 2}}, indent=2) + "\n", ""),
            id="empty-map-json",
        ),
        pytest.param(
            b"core: {state_dir: {leaf: {}}, max_workers: 2}\n",
            (),
            (0, "core.max_workers = 2 (global)\n", ""),
            id="nested-empty-map-plain",
        ),
        pytest.param(
            b"core: {state_dir: {leaf: {}}, max_workers: 2}\n",
            ("--json",),
            (
                0,
                json.dumps({"core": {"state_dir": {"leaf": {}}, "max_workers": 2}}, indent=2)
                + "\n",
                "",
            ),
            id="nested-empty-map-json",
        ),
        pytest.param(
            b"core: {state_dir: {leaf: {}}, a: &m {x: 1}, b: *m}\n",
            (),
            (0, "core = a mapping (global)\n", ""),
            id="nested-empty-map-abbreviated-core-plain",
        ),
        pytest.param(
            b"core: {state_dir: {leaf: {}}, a: &m {x: 1}, b: *m}\n",
            ("--json",),
            (0, json.dumps({"core": "a mapping"}, indent=2) + "\n", ""),
            id="nested-empty-map-abbreviated-core-json",
        ),
        pytest.param(
            b"core: {state_dir: {}, a: &m {x: 1}, b: *m}\n",
            (),
            (0, "core = a mapping (global)\n", ""),
            id="empty-map-abbreviated-core-plain",
        ),
        pytest.param(
            b"core: {state_dir: {}, a: &m {x: 1}, b: *m}\n",
            ("--json",),
            (0, json.dumps({"core": "a mapping"}, indent=2) + "\n", ""),
            id="empty-map-abbreviated-core-json",
        ),
        pytest.param(
            b"core: {state_dir: {leaf: null}, max_workers: 2}\n",
            (),
            (
                0,
                "core.max_workers = 2 (global)\ncore.state_dir.leaf = (not set) (global, ignored)\n",
                _GLOBAL_STATE_DIR_IGNORED,
            ),
            id="null-leaf-plain",
        ),
        pytest.param(
            b"core: {state_dir: {leaf: null}, max_workers: 2}\n",
            ("--json",),
            (
                0,
                json.dumps({"core": {"state_dir": {"leaf": None}, "max_workers": 2}}, indent=2)
                + "\n",
                "",
            ),
            id="null-leaf-json",
        ),
        pytest.param(
            b"core: {state_dir: [], max_workers: 2}\n",
            (),
            (
                0,
                "core.max_workers = 2 (global)\ncore.state_dir =  (global, ignored)\n",
                _GLOBAL_STATE_DIR_IGNORED,
            ),
            id="empty-list-leaf-plain",
        ),
        pytest.param(
            b"core: {state_dir: [], max_workers: 2}\n",
            ("--json",),
            (0, json.dumps({"core": {"state_dir": [], "max_workers": 2}}, indent=2) + "\n", ""),
            id="empty-list-leaf-json",
        ),
        pytest.param(
            b"core: {max_workers: 2}\n",
            (),
            (0, "core.max_workers = 2 (global)\n", ""),
            id="absent-state-dir-plain",
        ),
        pytest.param(
            b"core: {max_workers: 2}\n",
            ("--json",),
            (0, json.dumps({"core": {"max_workers": 2}}, indent=2) + "\n", ""),
            id="absent-state-dir-json",
        ),
        pytest.param(
            b"core: {state_dir: {remotes: {}}, max_workers: 2}\n",
            (),
            (
                0,
                "core.max_workers = 2 (global)\ncore.state_dir.remotes = {} (global, ignored)\n",
                _GLOBAL_STATE_DIR_IGNORED,
            ),
            id="opaque-empty-remotes-leaf-plain",
        ),
        pytest.param(
            b"core: {state_dir: {remotes: {}}, max_workers: 2}\n",
            ("--json",),
            (
                0,
                json.dumps({"core": {"state_dir": {"remotes": {}}, "max_workers": 2}}, indent=2)
                + "\n",
                "",
            ),
            id="opaque-empty-remotes-leaf-json",
        ),
        pytest.param(
            _GLOBAL_CORE_WITH_SHARED_EMPTY_DAG,
            (),
            (0, "core = a mapping (global)\n", ""),
            id="shared-empty-dag-plain",
        ),
        pytest.param(
            _GLOBAL_CORE_WITH_SHARED_EMPTY_DAG,
            ("--json",),
            (0, json.dumps({"core": "a mapping"}, indent=2) + "\n", ""),
            id="shared-empty-dag-json",
        ),
        pytest.param(
            _GLOBAL_CORE_WITH_SHARED_MAPPING + config_file_cases.SINGLE_LISTS_IN_PAIRS,
            (),
            (
                1,
                "",
                "Error: Invalid YAML in <global file>: cannot build the value at line 1002\n",
            ),
            id="hidden-core-value-refusal-plain",
        ),
        pytest.param(
            b"core: {state_dir: /globalstate}\n" + config_file_cases.SINGLE_LISTS_IN_PAIRS,
            (),
            (
                1,
                "",
                _GLOBAL_STATE_DIR_IGNORED
                + "Error: Invalid YAML in <global file>: cannot build the value at line 1002\n",
            ),
            id="visible-core-value-refusal-plain",
        ),
        pytest.param(
            _GLOBAL_CORE_WITH_SHARED_MAPPING + config_file_cases.SINGLE_LISTS_IN_PAIRS,
            ("--json",),
            (
                1,
                "",
                "Error: Invalid YAML in <global file>: cannot build the value at line 1004\n",
            ),
            id="hidden-core-value-refusal-json",
        ),
        pytest.param(
            b"core: {state_dir: /globalstate}\n" + config_file_cases.SINGLE_LISTS_IN_PAIRS,
            ("--json",),
            (
                1,
                "",
                "Error: Invalid YAML in <global file>: cannot build the value at line 1004\n",
            ),
            id="visible-core-value-refusal-json",
        ),
    ],
)
def test_global_listing_keeps_ignored_state_dir_warning(
    tmp_path: pathlib.Path,
    raw_config: bytes,
    options: tuple[str, ...],
    expected: tuple[int, str, str],
) -> None:
    """Recovered hidden-row warnings need successful formatting; visible rows warn before it."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {"global": raw_config})
    code, stdout, stderr = expected
    warned = stderr.replace("<global file>", str(paths["global"])).replace(
        "<project file>", str(paths["local"])
    )

    listing = helpers.run_pivot(root, home, "config", "list", "--global", *options, timeout=30)

    assert paths["global"].read_bytes() == raw_config, "Inspection rewrote config"
    assert (listing.returncode, listing.stdout, listing.stderr) == (code, stdout, warned)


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
