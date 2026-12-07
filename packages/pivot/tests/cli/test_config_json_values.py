from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from tests import helpers

if TYPE_CHECKING:
    import pathlib


_TIMESTAMPS = b"remotes:\n  a: 2026-01-01T00:00:00Z\nfoo: 2026-01-01T00:00:00Z\n"
_URL_KEY_RESOURCES = b"resources:\n  'https://someuser@h': 1\n"
_URL_KEYS_AT_TOP_AND_IN_A_LIST = (
    b"'https://someuser@h': 1\nresources:\n  a: [{'https://someuser@h': 2}]\n"
)


@pytest.mark.parametrize(
    ("scope", "raw_config", "rows", "listed"),
    [
        pytest.param(
            "local",
            b"remotes:\n  a: 2026-01-01\n",
            "remotes.a = 2026-01-01 (local)\n",
            {"remotes": {"a": "2026-01-01"}},
            id="date-remote-url",
        ),
        pytest.param(
            "local",
            _TIMESTAMPS,
            "foo = 2026-01-01T00:00:00+00:00 (local)\n"
            + "remotes.a = 2026-01-01T00:00:00+00:00 (local)\n",
            {"remotes": {"a": "2026-01-01T00:00:00+00:00"}, "foo": "2026-01-01T00:00:00+00:00"},
            id="timestamps",
        ),
        pytest.param(
            "local",
            b"foo: !!set {a: null, b: null}\n",
            "foo = set(odict_keys(['a', 'b'])) (local)\n",
            {"foo": "set(odict_keys(['a', 'b']))"},
            id="set",
        ),
        pytest.param(
            "global",
            b"cache:\n  dir: 2026-01-01\n",
            "cache.dir = 2026-01-01 (global)\n",
            {"cache": {"dir": "2026-01-01"}},
            id="global-date",
        ),
    ],
)
def test_scoped_config_list_json_writes_a_value_json_cannot_hold_as_its_plain_text(
    tmp_path: pathlib.Path, scope: str, raw_config: bytes, rows: str, listed: dict[str, object]
) -> None:
    """A scoped JSON listing writes a date, a timestamp or a set as the text its plain row shows
    for that value, and exits 0."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: raw_config})

    text = helpers.run_pivot(root, home, "config", "list", f"--{scope}")
    as_json = helpers.run_pivot(root, home, "config", "list", f"--{scope}", "--json")

    assert text.returncode == 0, text.stdout + text.stderr
    assert text.stdout == rows, text.stdout
    assert as_json.returncode == 0, as_json.stdout + as_json.stderr
    assert json.loads(as_json.stdout) == listed, as_json.stdout
    output = text.stdout + text.stderr + as_json.stdout + as_json.stderr
    assert "Unexpected" not in output, output
    assert paths[scope].read_bytes() == raw_config, "Inspection rewrote config"


@pytest.mark.parametrize(
    ("scope", "raw_config", "options", "key", "shown", "source"),
    [
        pytest.param(
            "local",
            b"remotes:\n  a: 2026-01-01\n",
            (),
            "remotes.a",
            "2026-01-01",
            "local",
            id="date-remote-url-effective",
        ),
        pytest.param(
            "local",
            b"remotes:\n  a: 2026-01-01\n",
            ("--local",),
            "remotes.a",
            "2026-01-01",
            "local",
            id="date-remote-url-local",
        ),
        pytest.param(
            "local",
            _TIMESTAMPS,
            (),
            "remotes.a",
            "2026-01-01T00:00:00+00:00",
            "local",
            id="timestamp-remote-url",
        ),
        pytest.param(
            "local",
            b"cache:\n  dir: 2026-01-01T00:00:00Z\n",
            (),
            "cache.dir",
            "2026-01-01T00:00:00+00:00",
            "local",
            id="timestamp-cache-dir",
        ),
        pytest.param(
            "global",
            b"cache:\n  dir: 2026-01-01\n",
            ("--global",),
            "cache.dir",
            "2026-01-01",
            "global",
            id="global-date-cache-dir",
        ),
    ],
)
def test_config_get_json_writes_a_value_json_cannot_hold_as_its_plain_text(
    tmp_path: pathlib.Path,
    scope: str,
    raw_config: bytes,
    options: tuple[str, ...],
    key: str,
    shown: str,
    source: str,
) -> None:
    """`config get --json` writes a date or a timestamp as the text plain `config get` shows for
    it, and exits 0."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: raw_config})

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
    assert "Unexpected" not in output, output
    assert paths[scope].read_bytes() == raw_config, "Inspection rewrote config"


def test_merged_config_list_json_refuses_a_value_the_model_refuses(tmp_path: pathlib.Path) -> None:
    """The merged JSON listing passes the config model, which refuses a date for `cache.dir`: it
    exits 1 and names the key and the global file that holds it."""
    raw_config = b"cache:\n  dir: 2026-01-01\n"
    root, home, paths = helpers.git_project_with_config(tmp_path, {"global": raw_config})

    refused = helpers.run_pivot(root, home, "config", "list", "--json")

    assert refused.returncode == 1, refused.stdout + refused.stderr
    assert f"Invalid config cache.dir in {paths['global']}: " in refused.stderr, refused.stderr
    assert "Unexpected" not in refused.stdout + refused.stderr, refused.stdout + refused.stderr
    assert paths["global"].read_bytes() == raw_config, "Inspection rewrote config"


@pytest.mark.parametrize(
    ("files", "listed"),
    [
        pytest.param(
            {
                "local": b"foo: .nan\n"
                + b"bar: .inf\n"
                + b"baz: !!binary aGVsbG8=\n"
                + b"qux: !custom hi\n"
                + b"remotes: !!set {a: null}\n"
            },
            {"foo": "NaN", "bar": "Infinity", "baz": "b'hello'", "qux": "hi", "remotes": "a set"},
            id="non-finite-bytes-tagged-set",
        ),
        pytest.param(
            {
                "local": b"foo: text\n"
                + b"n: 5\n"
                + b"b: true\n"
                + b"l: [1, a]\n"
                + b"m: {x: 1}\n"
                + b"z: null\n"
                + b"e: {}\n"
                + b"f: []\n"
            },
            {
                "foo": "text",
                "n": 5,
                "b": True,
                "l": [1, "a"],
                "m": {"x": 1},
                "z": None,
                "e": {},
                "f": [],
            },
            id="json-values",
        ),
        pytest.param(
            {"local": b"resources:\n  2026-01-01: 1\n"},
            {"resources": {"2026-01-01": 1}},
            id="date-resource-name",
        ),
        pytest.param(
            {"local": b"resources:\n  a: [2026-01-01, {2026-01-02: 1}]\n"},
            {"resources": {"a": ["2026-01-01", {"2026-01-02": 1}]}},
            id="date-and-date-key-in-a-list",
        ),
        pytest.param({"local": b"2026-01-01: x\n"}, {"2026-01-01": "x"}, id="top-level-date-key"),
        pytest.param(
            {"local": b"foo:\n  ? [a, b]\n  : 1\n"},
            {"foo": {"('a', 'b')": 1}},
            id="complex-key",
        ),
        pytest.param({}, {}, id="no-project-file"),
        pytest.param({"local": b""}, {}, id="empty-project-file"),
    ],
)
def test_local_config_list_json_writes_every_value_and_key_of_the_project_file(
    tmp_path: pathlib.Path, files: dict[str, bytes], listed: dict[str, object]
) -> None:
    """`config list --local --json` keeps text, numbers, booleans, null, lists and mappings as
    JSON, writes any other value as its plain text, and writes a key that is not text as the
    plain form's text of that key object."""
    root, home, paths = helpers.git_project_with_config(tmp_path, files)

    as_json = helpers.run_pivot(root, home, "config", "list", "--local", "--json")

    assert as_json.returncode == 0, as_json.stdout + as_json.stderr
    assert json.loads(as_json.stdout) == listed, as_json.stdout
    assert "Unexpected" not in as_json.stdout + as_json.stderr, as_json.stdout + as_json.stderr
    assert {scope: paths[scope].read_bytes() for scope in files} == files, (
        "Inspection rewrote config"
    )


@pytest.mark.parametrize(
    ("raw_config", "value", "hidden"),
    [
        pytest.param(
            b"resources:\n  2026-01-01: 1\n",
            {"2026-01-01": 1},
            (),
            id="date-resource-name",
        ),
        pytest.param(
            b"resources:\n  a: [2026-01-01, {2026-01-02: 1}]\n",
            {"a": ["2026-01-01", {"2026-01-02": 1}]},
            (),
            id="date-and-date-key-in-a-list",
        ),
        pytest.param(
            _URL_KEY_RESOURCES,
            {"https://***": 1},
            ("someuser",),
            id="url-resource-name",
        ),
        pytest.param(
            _URL_KEYS_AT_TOP_AND_IN_A_LIST,
            {"a": [{"https://***": 2}]},
            ("someuser",),
            id="url-key-in-a-list",
        ),
    ],
)
def test_config_get_json_writes_every_value_and_key_inside_a_value(
    tmp_path: pathlib.Path, raw_config: bytes, value: dict[str, object], hidden: tuple[str, ...]
) -> None:
    """`config get --json` writes a key YAML reads as a date, and a date inside a list, as their
    text, and a key that holds `://` as its text up to the first `://`, then `***`, through every
    mapping and list of the value, and exits 0."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {"local": raw_config})

    as_json = helpers.run_pivot(root, home, "config", "get", "--json", "resources")

    assert as_json.returncode == 0, as_json.stdout + as_json.stderr
    assert json.loads(as_json.stdout) == {
        "key": "resources",
        "value": value,
        "source": "local",
    }, as_json.stdout
    output = as_json.stdout + as_json.stderr
    assert "Unexpected" not in output, output
    assert [part for part in hidden if part in output] == [], output
    assert paths["local"].read_bytes() == raw_config, "Inspection rewrote config"


@pytest.mark.parametrize(
    ("raw_config", "pairs"),
    [
        pytest.param(
            b"2026-01-01: 1\n'2026-01-01': 2\n",
            [("2026-01-01:1", 1), ("2026-01-01", 2)],
            id="top-level-date-and-text",
        ),
        pytest.param(
            b"5: 1\n'5': 2\n",
            [("5:1", 1), ("5", 2)],
            id="top-level-integer-and-text",
        ),
        pytest.param(
            b"resources:\n  2026-01-01: 1\n  '2026-01-01': 2\n",
            [("resources", [("2026-01-01:1", 1), ("2026-01-01", 2)])],
            id="date-and-text",
        ),
        pytest.param(
            b"resources:\n  2026-01-01: 1\n  '2026-01-01': 2\n  '2026-01-01:1': 3\n",
            [("resources", [("2026-01-01:2", 1), ("2026-01-01", 2), ("2026-01-01:1", 3)])],
            id="date-text-and-numbered-text",
        ),
        pytest.param(
            b"foo:\n  5: 1\n  !t 5: 2\n  !u 5: 3\n",
            [("foo", [("5", 1), ("5:1", 2), ("5:2", 3)])],
            id="keys-not-text-sharing-one-text",
        ),
        pytest.param(
            b"resources:\n  5: 1\n  '5': 2\n",
            [("resources", [("5:1", 1), ("5", 2)])],
            id="integer-and-text",
        ),
        pytest.param(
            b"resources:\n  true: 1\n  'true': 2\n",
            [("resources", [("true:1", 1), ("true", 2)])],
            id="boolean-and-text",
        ),
        pytest.param(
            b"resources:\n  null: 1\n  'null': 2\n",
            [("resources", [("null:1", 1), ("null", 2)])],
            id="null-and-text",
        ),
        pytest.param(
            b"remotes:\n  '5': s3://good/a\n  5: s3://good/b\n",
            [("remotes", [("5", "s3://good/a"), ("***:2", "s3://good/b")])],
            id="remote-text-and-integer",
        ),
        pytest.param(
            b"remotes:\n  7: s3://a/x\n  '7': s3://b/x\n",
            [("remotes", [("7", "s3://a/x"), ("***:2", "s3://b/x")])],
            id="remote-integer-and-text",
        ),
        pytest.param(
            b"remotes:\n  'my.remote!': s3://good/x\n  'bad:name': s3://good/y\n",
            [("remotes", [("my.remote!", "s3://good/x"), ("***:2", "s3://good/y")])],
            id="remote-names-the-model-refuses",
        ),
    ],
)
def test_local_config_list_json_gives_every_mapping_key_a_text_of_its_own(
    tmp_path: pathlib.Path, raw_config: bytes, pairs: list[tuple[str, object]]
) -> None:
    """A key that is not text, whose text a text key of the same mapping or a key already written
    holds, is written as that text followed by `:<n>`, the smallest whole number from 1 that
    gives a key no other holds; the keys of `remotes` keep their position-numbered `***:<n>`
    form. Every entry stays, in file order."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {"local": raw_config})

    as_json = helpers.run_pivot(root, home, "config", "list", "--local", "--json")

    assert as_json.returncode == 0, as_json.stdout + as_json.stderr
    assert json.loads(as_json.stdout, object_pairs_hook=list) == pairs, as_json.stdout
    assert "Unexpected" not in as_json.stdout + as_json.stderr, as_json.stdout + as_json.stderr
    assert paths["local"].read_bytes() == raw_config, "Inspection rewrote config"


@pytest.mark.parametrize(
    ("scope", "raw_config", "rows", "pairs", "hidden"),
    [
        pytest.param(
            "local",
            b"foo:\n  's3://u:SEC RET@b/x': 1\n  's3://AKID:wJalr/K7MDENG@bucket/x': 2\n",
            "foo.s3://*** = 1 (local)\nfoo.s3://*** = 2 (local)\n",
            [("foo", [("s3://***", 1), ("s3://***:1", 2)])],
            ("SEC", "RET", "wJalr", "K7MDENG", "b/x", "bucket/x"),
            id="two-credential-keys-shown-as-one-text",
        ),
        pytest.param(
            "local",
            b"foo:\n  'https://someuser@h':\n    bar: 3\n",
            "foo.https://***.bar = 3 (local)\n",
            [("foo", [("https://***", [("bar", 3)])])],
            ("someuser",),
            id="user-only-key-above-a-mapping",
        ),
        pytest.param(
            "local",
            b"foo:\n  'https://h/x': 1\n  'https://h/y': 2\n",
            "foo.https://*** = 1 (local)\nfoo.https://*** = 2 (local)\n",
            [("foo", [("https://***", 1), ("https://***:1", 2)])],
            ("h/x", "h/y"),
            id="keys-without-user-info-shown-as-one-text",
        ),
        pytest.param(
            "local",
            b"foo:\n  'https://h/x': 1\n  'https://***': 2\n",
            "foo.https://*** = 1 (local)\nfoo.https://*** = 2 (local)\n",
            [("foo", [("https://***:1", 1), ("https://***", 2)])],
            ("h/x",),
            id="shown-text-a-later-key-holds-as-written",
        ),
        pytest.param(
            "local",
            _URL_KEYS_AT_TOP_AND_IN_A_LIST,
            "https://*** = 1 (local)\nresources.a = {'https://***@h': 2} (local)\n",
            [("https://***", 1), ("resources", [("a", [[("https://***", 2)]])])],
            ("someuser",),
            id="top-level-key-and-key-in-a-list-value",
        ),
        pytest.param(
            "local",
            b"core:\n  default_remote:\n    's3://u:SEC RET@b/x': 1\n",
            "core.default_remote.s3://*** = 1 (local)\n",
            [("core", [("default_remote", [("s3://***", 1)])])],
            ("SEC", "RET", "b/x"),
            id="key-under-a-known-key",
        ),
        pytest.param(
            "local",
            b"resources:\n  's3://bucket/x': 1\n",
            "resources.s3://*** = 1 (local)\n",
            [("resources", [("s3://***", 1)])],
            ("bucket/x",),
            id="resource-name-holding-a-url-without-user-info",
        ),
        pytest.param(
            "global",
            _URL_KEY_RESOURCES,
            "resources.https://*** = 1 (global)\n",
            [("resources", [("https://***", 1)])],
            ("someuser",),
            id="global-resource-name",
        ),
        pytest.param(
            "local",
            b"cache:\n  dir: 'https://someuser@h/c'\nremotes:\n  'bad@name': s3://good/x\n",
            "cache.dir = https://***@h/c (local)\nremotes.***:1 = s3://good/x (local)\n",
            [("cache", [("dir", "https://***@h/c")]), ("remotes", [("***:1", "s3://good/x")])],
            ("someuser", "bad@name"),
            id="url-value-and-masked-remote-name",
        ),
    ],
)
def test_scoped_config_list_shows_a_key_up_to_its_first_scheme_separator(
    tmp_path: pathlib.Path,
    scope: str,
    raw_config: bytes,
    rows: str,
    pairs: list[tuple[str, object]],
    hidden: tuple[str, ...],
) -> None:
    """A scoped listing shows a key that holds `://` as its text up to the first `://`, then
    `***`, in each key of a row's key path and in each `--json` key at any depth. Rows sort by
    the text they show, so rows that show one text keep their file order. A `--json` key the rule
    changes gets `:<n>` when a key written as it is or a key already written holds its text. A
    value keeps its own mask and a remote name its `***:<n>` form."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: raw_config})

    text = helpers.run_pivot(root, home, "config", "list", f"--{scope}")
    as_json = helpers.run_pivot(root, home, "config", "list", f"--{scope}", "--json")

    assert text.returncode == 0, text.stdout + text.stderr
    assert text.stdout == rows, text.stdout
    assert as_json.returncode == 0, as_json.stdout + as_json.stderr
    assert json.loads(as_json.stdout, object_pairs_hook=list) == pairs, as_json.stdout
    output = text.stdout + text.stderr + as_json.stdout + as_json.stderr
    assert "Unexpected" not in output, output
    assert [part for part in hidden if part in output] == [], output
    assert paths[scope].read_bytes() == raw_config, "Inspection rewrote config"


def test_merged_config_list_shows_a_resource_name_up_to_its_first_scheme_separator(
    tmp_path: pathlib.Path,
) -> None:
    """The merged listing and its `--json` show a project resource name that holds `://` as its
    text up to the first `://`, then `***`, and the row is labeled with the project file."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {"local": _URL_KEY_RESOURCES})

    text = helpers.run_pivot(root, home, "config", "list")
    as_json = helpers.run_pivot(root, home, "config", "list", "--json")

    assert text.returncode == 0, text.stdout + text.stderr
    shown = [line for line in text.stdout.splitlines() if line.startswith("resources.")]
    assert shown == ["resources.https://*** = 1 (local)"], text.stdout
    assert as_json.returncode == 0, as_json.stdout + as_json.stderr
    assert json.loads(as_json.stdout)["resources"] == {"https://***": 1}, as_json.stdout
    output = text.stdout + text.stderr + as_json.stdout + as_json.stderr
    assert "Unexpected" not in output, output
    assert "someuser" not in output, output
    assert paths["local"].read_bytes() == _URL_KEY_RESOURCES, "Inspection rewrote config"
