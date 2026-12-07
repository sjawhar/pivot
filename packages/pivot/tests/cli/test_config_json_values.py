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
# A set and a mapping inside a value, each holding a key under a tag YAML does not define, which
# ruamel reads as a `TaggedScalar`, and the same under the text tag `!!str`
_TAGGED_KEYS_INSIDE_A_VALUE = (
    b"resources: {inner: [!!set {!custom 's3://u:SEC RET@b/x': null}],"
    + b" b: [{!custom 's3://u:SEC RET@b/y': 1}]}\n"
)
_STR_TAGGED_KEYS_INSIDE_A_VALUE = (
    b"resources: {inner: [!!set {!!str 's3://u:SEC RET@b/x': null}],"
    + b" b: [{!!str 's3://u:SEC RET@b/y': 1}]}\n"
)
_TAGGED_REMOTES_KEY = b"!custom remotes: {'u:pw@h': s3://good/x}\n"
_STR_TAGGED_REMOTES_KEY = b"!!str remotes: {'u:pw@h': s3://good/x}\n"
_TAGGED_DEFAULT_REMOTE_KEY = b"!custom default_remote: origin\n"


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
    ("scope", "raw_config", "options", "key", "shown", "value", "source", "hidden"),
    [
        pytest.param(
            "local",
            b"remotes:\n  a: 2026-01-01\n",
            (),
            "remotes.a",
            "2026-01-01",
            "2026-01-01",
            "local",
            (),
            id="date-remote-url-effective",
        ),
        pytest.param(
            "local",
            b"remotes:\n  a: 2026-01-01\n",
            ("--local",),
            "remotes.a",
            "2026-01-01",
            "2026-01-01",
            "local",
            (),
            id="date-remote-url-local",
        ),
        pytest.param(
            "local",
            _TIMESTAMPS,
            (),
            "remotes.a",
            "2026-01-01T00:00:00+00:00",
            "2026-01-01T00:00:00+00:00",
            "local",
            (),
            id="timestamp-remote-url",
        ),
        pytest.param(
            "local",
            b"cache:\n  dir: 2026-01-01T00:00:00Z\n",
            (),
            "cache.dir",
            "2026-01-01T00:00:00+00:00",
            "2026-01-01T00:00:00+00:00",
            "local",
            (),
            id="timestamp-cache-dir",
        ),
        pytest.param(
            "global",
            b"cache:\n  dir: 2026-01-01\n",
            ("--global",),
            "cache.dir",
            "2026-01-01",
            "2026-01-01",
            "global",
            (),
            id="global-date-cache-dir",
        ),
        pytest.param(
            "local",
            b"cache:\n  dir: .nan\n",
            (),
            "cache.dir",
            "nan",
            "NaN",
            "local",
            (),
            id="nan-cache-dir",
        ),
        pytest.param(
            "local",
            b"cache:\n  dir: .inf\n",
            (),
            "cache.dir",
            "inf",
            "Infinity",
            "local",
            (),
            id="infinite-cache-dir",
        ),
        pytest.param(
            "local",
            b"cache:\n  dir: true\n",
            (),
            "cache.dir",
            "True",
            True,
            "local",
            (),
            id="boolean-cache-dir",
        ),
        pytest.param(
            "local",
            b"resources: {}\n",
            (),
            "resources",
            "{}",
            {},
            "local",
            (),
            id="empty-mapping",
        ),
        pytest.param(
            "local",
            b"cache:\n  checkout_mode: []\n",
            (),
            "cache.checkout_mode",
            "",
            [],
            "local",
            (),
            id="empty-list",
        ),
        pytest.param(
            "local",
            b"cache:\n  !!str dir: my-cache\n",
            (),
            "cache.dir",
            "my-cache",
            "my-cache",
            "local",
            (),
            id="str-tagged-key",
        ),
        pytest.param(
            "local",
            b"resources:\n  2026-01-01: 1\n",
            (),
            "resources",
            "{datetime.date(2026, 1, 1): 1}",
            {"2026-01-01": 1},
            "local",
            (),
            id="date-resource-name",
        ),
        pytest.param(
            "local",
            b"resources:\n  a: [2026-01-01, {2026-01-02: 1}]\n",
            (),
            "resources",
            "{'a': [datetime.date(2026, 1, 1), {datetime.date(2026, 1, 2): 1}]}",
            {"a": ["2026-01-01", {"2026-01-02": 1}]},
            "local",
            (),
            id="date-and-date-key-in-a-list",
        ),
        pytest.param(
            "local",
            _URL_KEY_RESOURCES,
            (),
            "resources",
            "{'https://***': 1}",
            {"https://***": 1},
            "local",
            ("someuser",),
            id="url-resource-name",
        ),
        pytest.param(
            "local",
            b"resources:\n  's3://u:SEC RET@b/x': 1\n",
            (),
            "resources",
            "{'s3://***': 1}",
            {"s3://***": 1},
            "local",
            ("SEC", "RET", "b/x"),
            id="resource-name-holding-a-password-with-a-space",
        ),
        pytest.param(
            "local",
            _URL_KEYS_AT_TOP_AND_IN_A_LIST,
            (),
            "resources",
            "{'a': [{'https://***': 2}]}",
            {"a": [{"https://***": 2}]},
            "local",
            ("someuser",),
            id="url-key-in-a-list",
        ),
        pytest.param(
            "local",
            b"resources:\n  b: [{'s3://u:SEC RET@b/x': 'https://someuser@h/p'}]\n",
            (),
            "resources",
            "{'b': [{'s3://***': 'https://***@h/p'}]}",
            {"b": [{"s3://***": "https://***@h/p"}]},
            "local",
            ("SEC", "RET", "b/x", "someuser"),
            id="url-value-under-a-key-in-a-list",
        ),
        pytest.param(
            "local",
            b"resources: {a: {inner:"
            + b" [!!set {'s3://u:SEC RET@b/x': null, 's3://u:sec ret@b/y': null}]}}\n",
            (),
            "resources",
            "{'a': {'inner': [{'s3://***', 's3://***'}]}}",
            {"a": {"inner": ["{'s3://***', 's3://***'}"]}},
            "local",
            ("SEC", "RET", "sec ret", "b/x", "b/y"),
            id="set-in-a-list-in-a-mapping",
        ),
        pytest.param(
            "local",
            _TAGGED_KEYS_INSIDE_A_VALUE,
            (),
            "resources",
            "{'inner': [{'s3://***'}], 'b': [{'s3://***': 1}]}",
            {"inner": ["{'s3://***'}"], "b": [{"s3://***": 1}]},
            "local",
            ("SEC", "RET", "b/x", "b/y", "TaggedScalar"),
            id="tagged-set-member-and-tagged-key",
        ),
        pytest.param(
            "local",
            _STR_TAGGED_KEYS_INSIDE_A_VALUE,
            (),
            "resources",
            "{'inner': [{'s3://***'}], 'b': [{'s3://***': 1}]}",
            {"inner": ["{'s3://***'}"], "b": [{"s3://***": 1}]},
            "local",
            ("SEC", "RET", "b/x", "b/y", "TaggedScalar"),
            id="str-tagged-set-member-and-str-tagged-key",
        ),
        pytest.param(
            "local",
            _TAGGED_DEFAULT_REMOTE_KEY,
            ("--local",),
            "default_remote",
            "origin",
            "origin",
            "local",
            (),
            id="tagged-key-in-the-project-file",
        ),
        pytest.param(
            "local",
            b"!custom default_remote: tagged\ndefault_remote: plain\n",
            ("--local",),
            "default_remote",
            "plain",
            "plain",
            "local",
            (),
            id="text-key-before-its-tagged-twin",
        ),
        pytest.param(
            "local",
            b"remotes:\n  !custom origin: s3://good/y\n",
            ("--local",),
            "remotes.origin",
            "s3://good/y",
            "s3://good/y",
            "local",
            (),
            id="tagged-remote-name-in-the-project-file",
        ),
        pytest.param(
            "global",
            _TAGGED_DEFAULT_REMOTE_KEY,
            ("--global",),
            "default_remote",
            "origin",
            "origin",
            "global",
            (),
            id="tagged-key-in-the-global-file",
        ),
        pytest.param(
            "local",
            _TAGGED_DEFAULT_REMOTE_KEY,
            (),
            "default_remote",
            "",
            "",
            "default",
            (),
            id="merged-read-keeps-a-tagged-key-apart",
        ),
    ],
)
def test_config_get_writes_every_value_and_key_inside_a_value_in_both_forms(
    tmp_path: pathlib.Path,
    scope: str,
    raw_config: bytes,
    options: tuple[str, ...],
    key: str,
    shown: str,
    value: object,
    source: str,
    hidden: tuple[str, ...],
) -> None:
    """Plain `config get` and `config get --json` write a value JSON cannot hold as it is (a
    date, a timestamp, a set) as the text the plain form shows, a non-finite float as `"NaN"` or
    `"Infinity"`, and every other value as JSON. A key YAML reads as a date, and a date inside a
    list, show as their text, and each key and set member that holds `://` as its text up to the
    first `://`, then `***`, through every mapping, list and set of the value, a tagged key or
    member (`!custom a`) as its text first. A set shows as `{<member>, …}`, which `--json` writes
    as text. `--local` and `--global` match each part of the key by a key's text, so a tagged
    key is found; the merged read without a scope keeps a tagged key apart from its text. Both
    exit 0."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: raw_config})

    text = helpers.run_pivot(root, home, "config", "get", *options, key)
    as_json = helpers.run_pivot(root, home, "config", "get", *options, "--json", key)

    assert text.returncode == 0, text.stdout + text.stderr
    assert text.stdout == f"{key} = {shown} ({source})\n", text.stdout
    assert as_json.returncode == 0, as_json.stdout + as_json.stderr
    assert json.loads(as_json.stdout) == {
        "key": key,
        "value": value,
        "source": source,
    }, as_json.stdout
    output = text.stdout + text.stderr + as_json.stdout + as_json.stderr
    assert "Unexpected" not in output, output
    assert [part for part in hidden if part in output] == [], output
    assert paths[scope].read_bytes() == raw_config, "Inspection rewrote config"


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
            [("foo", [("5:1", 1), ("5", 2), ("5:2", 3)])],
            id="key-not-text-and-tagged-keys-sharing-one-text",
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
    form. A tagged key (`!t 5`) is read as its text, a text key, unless a text key of its
    mapping holds that text already. Every entry stays, in file order."""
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
            b"remotes:\n  a: 2026-01-01\n",
            "remotes.a = 2026-01-01 (local)\n",
            [("remotes", [("a", "2026-01-01")])],
            (),
            id="date-remote-url",
        ),
        pytest.param(
            "local",
            _TIMESTAMPS,
            "foo = 2026-01-01T00:00:00+00:00 (local)\n"
            + "remotes.a = 2026-01-01T00:00:00+00:00 (local)\n",
            [
                ("remotes", [("a", "2026-01-01T00:00:00+00:00")]),
                ("foo", "2026-01-01T00:00:00+00:00"),
            ],
            (),
            id="timestamps",
        ),
        pytest.param(
            "local",
            b"cache:\n  dir: 2026-01-01T00:00:00Z\n",
            "cache.dir = 2026-01-01T00:00:00+00:00 (local)\n",
            [("cache", [("dir", "2026-01-01T00:00:00+00:00")])],
            (),
            id="timestamp-cache-dir",
        ),
        pytest.param(
            "local",
            b"foo: !!set {a: null, b: null}\n",
            "foo = {'a', 'b'} (local)\n",
            [("foo", "{'a', 'b'}")],
            (),
            id="set",
        ),
        pytest.param(
            "local",
            b"foo: !!set {}\n",
            "foo = set() (local)\n",
            [("foo", "set()")],
            (),
            id="empty-set",
        ),
        pytest.param(
            "global",
            b"cache:\n  dir: 2026-01-01\n",
            "cache.dir = 2026-01-01 (global)\n",
            [("cache", [("dir", "2026-01-01")])],
            (),
            id="global-date",
        ),
        pytest.param(
            "global",
            b"foo: .nan\nbar: .inf\n",
            "bar = inf (global)\nfoo = nan (global)\n",
            [("foo", "NaN"), ("bar", "Infinity")],
            (),
            id="global-non-finite-floats",
        ),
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
            "https://*** = 1 (local)\nresources.a = {'https://***': 2} (local)\n",
            [("https://***", 1), ("resources", [("a", [[("https://***", 2)]])])],
            ("someuser",),
            id="top-level-key-and-key-in-a-list-value",
        ),
        pytest.param(
            "local",
            b"resources:\n  a: [{'s3://u:SEC RET@b/x': 2}]\n",
            "resources.a = {'s3://***': 2} (local)\n",
            [("resources", [("a", [[("s3://***", 2)]])])],
            ("SEC", "RET", "b/x"),
            id="key-in-a-mapping-in-a-list-value",
        ),
        pytest.param(
            "local",
            b"resources:\n  a: [{'s3://u:SEC RET@b/x': 2, 's3://u:sec ret@b/y': 3}]\n",
            "resources.a = {'s3://***': 2, 's3://***': 3} (local)\n",
            [("resources", [("a", [[("s3://***", 2), ("s3://***:1", 3)]])])],
            ("SEC", "RET", "sec ret", "b/x", "b/y"),
            id="keys-shown-as-one-text-in-a-mapping-in-a-list-value",
        ),
        pytest.param(
            "local",
            b"resources:\n  a: [{x: 2}, [1, b]]\n",
            "resources.a = {'x': 2}, [1, 'b'] (local)\n",
            [("resources", [("a", [[("x", 2)], [1, "b"]])])],
            (),
            id="mapping-and-list-in-a-list-value",
        ),
        pytest.param(
            "local",
            b"resources:\n  b: [{'s3://u:SEC RET@b/x': 'https://someuser@h/p'}]\n",
            "resources.b = {'s3://***': 'https://***@h/p'} (local)\n",
            [("resources", [("b", [[("s3://***", "https://***@h/p")]])])],
            ("SEC", "RET", "b/x", "someuser"),
            id="url-value-under-a-key-in-a-list-value",
        ),
        pytest.param(
            "local",
            b"foo: !!set {'s3://u:SEC RET@b/x': null, 's3://u:sec ret@b/y': null}\n",
            "foo = {'s3://***', 's3://***'} (local)\n",
            [("foo", "{'s3://***', 's3://***'}")],
            ("SEC", "RET", "sec ret", "b/x", "b/y"),
            id="set-members-shown-as-one-text",
        ),
        pytest.param(
            "local",
            b"resources:\n  a:\n"
            + b"    inner: [!!set {'s3://u:SEC RET@b/x': null, 's3://u:sec ret@b/y': null}]\n",
            "resources.a.inner = {'s3://***', 's3://***'} (local)\n",
            [("resources", [("a", [("inner", ["{'s3://***', 's3://***'}"])])])],
            ("SEC", "RET", "sec ret", "b/x", "b/y"),
            id="set-members-shown-as-one-text-in-a-list-value",
        ),
        pytest.param(
            "local",
            b"foo: !!set {5: null, true: null, null: null, 2026-01-01: null,"
            + b" 's3://u:SEC RET@b/x': null}\n",
            "foo = {5, True, None, datetime.date(2026, 1, 1), 's3://***'} (local)\n",
            [("foo", "{5, True, None, datetime.date(2026, 1, 1), 's3://***'}")],
            ("SEC", "RET", "b/x"),
            id="set-members-not-text",
        ),
        pytest.param(
            "local",
            b"resources:\n  a: [!!set {a: null}, {k: !!set {b: null}}]\n",
            "resources.a = {'a'}, {'k': {'b'}} (local)\n",
            [("resources", [("a", ["{'a'}", [("k", "{'b'}")]])])],
            ("odict_keys",),
            id="sets-in-a-list-and-in-a-mapping",
        ),
        pytest.param(
            "local",
            _TAGGED_KEYS_INSIDE_A_VALUE,
            "resources.b = {'s3://***': 1} (local)\nresources.inner = {'s3://***'} (local)\n",
            [("resources", [("inner", ["{'s3://***'}"]), ("b", [[("s3://***", 1)]])])],
            ("SEC", "RET", "b/x", "b/y", "TaggedScalar"),
            id="tagged-set-member-and-tagged-key-in-a-value",
        ),
        pytest.param(
            "local",
            _STR_TAGGED_KEYS_INSIDE_A_VALUE,
            "resources.b = {'s3://***': 1} (local)\nresources.inner = {'s3://***'} (local)\n",
            [("resources", [("inner", ["{'s3://***'}"]), ("b", [[("s3://***", 1)]])])],
            ("SEC", "RET", "b/x", "b/y", "TaggedScalar"),
            id="str-tagged-set-member-and-str-tagged-key-in-a-value",
        ),
        pytest.param(
            "local",
            _TAGGED_REMOTES_KEY,
            "remotes.***:1 = s3://good/x (local)\n",
            [("remotes", [("***:1", "s3://good/x")])],
            ("pw@h",),
            id="tagged-remotes-key",
        ),
        pytest.param(
            "global",
            _TAGGED_REMOTES_KEY,
            "remotes.***:1 = s3://good/x (global)\n",
            [("remotes", [("***:1", "s3://good/x")])],
            ("pw@h",),
            id="tagged-remotes-key-in-the-global-file",
        ),
        pytest.param(
            "local",
            _STR_TAGGED_REMOTES_KEY,
            "remotes.***:1 = s3://good/x (local)\n",
            [("remotes", [("***:1", "s3://good/x")])],
            ("pw@h",),
            id="str-tagged-remotes-key",
        ),
        pytest.param(
            "global",
            _STR_TAGGED_REMOTES_KEY,
            "remotes.***:1 = s3://good/x (global)\n",
            [("remotes", [("***:1", "s3://good/x")])],
            ("pw@h",),
            id="str-tagged-remotes-key-in-the-global-file",
        ),
        pytest.param(
            "local",
            b"remotes: {origin: s3://good/y}\n!custom remotes: {'u:pw@h': s3://good/x}\n",
            "remotes.origin = s3://good/y (local)\nremotes.***:1 = s3://good/x (local)\n",
            [
                ("remotes", [("origin", "s3://good/y")]),
                ("remotes:1", [("***:1", "s3://good/x")]),
            ],
            ("pw@h",),
            id="remotes-key-beside-its-tagged-text",
        ),
        pytest.param(
            "local",
            b"remotes: {origin: s3://good/x}\n"
            + b"!custom remotes: {'u:pw@h': 's3://u:sec ret@b/x'}\n",
            "remotes.origin = s3://good/x (local)\nremotes.***:1 = s3://*** (local)\n",
            [
                ("remotes", [("origin", "s3://good/x")]),
                ("remotes:1", [("***:1", "s3://***")]),
            ],
            ("pw@h", "sec ret", "b/x"),
            id="remote-url-under-a-tagged-remotes-key-beside-its-text",
        ),
        pytest.param(
            "local",
            b"foo: {a: 1, !custom a: 2}\n",
            "foo.a = 1 (local)\nfoo.a = 2 (local)\n",
            [("foo", [("a", 1), ("a:1", 2)])],
            (),
            id="tagged-key-beside-its-text",
        ),
        pytest.param(
            "local",
            b"a: 1\n!custom a: 2\n",
            "a = 1 (local)\na = 2 (local)\n",
            [("a", 1), ("a:1", 2)],
            (),
            id="top-level-tagged-key-beside-its-text",
        ),
        pytest.param(
            "local",
            b"'s3://***:1': 1\n!custom 's3://u:SEC RET@b/x': 2\n",
            "s3://*** = 1 (local)\ns3://*** = 2 (local)\n",
            [("s3://***", 1), ("s3://***:1", 2)],
            ("SEC", "RET", "b/x"),
            id="top-level-tagged-key-beside-a-key-holding-its-shown-text",
        ),
        pytest.param(
            "local",
            _TAGGED_DEFAULT_REMOTE_KEY,
            "default_remote = origin (local)\n",
            [("default_remote", "origin")],
            (),
            id="tagged-default-remote-key",
        ),
        pytest.param(
            "local",
            b"!custom foo: 1\n",
            "foo = 1 (local)\n",
            [("foo", 1)],
            (),
            id="top-level-tagged-key",
        ),
        pytest.param(
            "local",
            b"!!str foo: 1\n",
            "foo = 1 (local)\n",
            [("foo", 1)],
            (),
            id="top-level-str-tagged-key",
        ),
        pytest.param(
            "local",
            b"foo: {!custom b: 1}\n",
            "foo.b = 1 (local)\n",
            [("foo", [("b", 1)])],
            (),
            id="tagged-key-one-level-down",
        ),
        pytest.param(
            "local",
            b"foo: {!custom bar: 1, !custom remotes: {'u:pw@h': 'https://someuser@h/x'}}\n",
            "foo.bar = 1 (local)\nfoo.remotes = {'u:pw@h': 'https://***@h/x'} (local)\n",
            [("foo", [("bar", 1), ("remotes", [("u:pw@h", "https://***@h/x")])])],
            ("someuser",),
            id="tagged-remotes-key-one-level-down",
        ),
        pytest.param(
            "local",
            b"foo: {!!str bar: 1, !!str remotes: {'u:pw@h': 'https://someuser@h/x'}}\n",
            "foo.bar = 1 (local)\nfoo.remotes = {'u:pw@h': 'https://***@h/x'} (local)\n",
            [("foo", [("bar", 1), ("remotes", [("u:pw@h", "https://***@h/x")])])],
            ("someuser",),
            id="str-tagged-remotes-key-one-level-down",
        ),
        pytest.param(
            "global",
            b"core: {!custom state_dir: /x}\n",
            "core.state_dir = /x (global, ignored)\n",
            [("core", [("state_dir", "/x")])],
            (),
            id="tagged-state-dir-key-in-the-global-file",
        ),
        pytest.param(
            "local",
            b"!!str default_remote: 'https://someuser@host/x'\n",
            "default_remote = https://***@host/x (local)\n",
            [("default_remote", "https://***@host/x")],
            ("someuser",),
            id="url-value-under-a-str-tagged-key",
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
def test_scoped_config_list_shows_each_key_by_the_key_rule_in_both_forms(
    tmp_path: pathlib.Path,
    scope: str,
    raw_config: bytes,
    rows: str,
    pairs: list[tuple[str, object]],
    hidden: tuple[str, ...],
) -> None:
    """A scoped listing shows a key that holds `://` as its text up to the first `://`, then
    `***`: in each key of a row's key path, in each `--json` key at any depth, and in each
    mapping key and set member inside a row's value, which shows a set as `{<member>, …}` in
    file order and keeps every member. `--json` writes a value JSON cannot hold as it is (a
    date, a timestamp, a set) as the text its plain row shows, and a non-finite float as `"NaN"`
    or `"Infinity"`. Every key under a tag (`!custom a`), at any depth, is read as its text, so
    a tagged `remotes` is masked as `remotes` is and a tagged `core.state_dir` of the global file
    is ignored as that key is; a tagged key whose text its mapping already holds stays an entry
    of its own, shown as that text. Rows sort by the text they show, so rows that show one text
    keep their file order. A `--json` key the rule changes, or a tagged key whose text its
    mapping already holds, gets `:<n>` when a key written as it is or a key already written
    holds its text. A value keeps its own mask and a remote name its `***:<n>` form."""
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


@pytest.mark.parametrize(
    ("raw_config", "row", "resources", "hidden"),
    [
        pytest.param(
            _URL_KEY_RESOURCES,
            "resources.https://*** = 1 (local)",
            {"https://***": 1},
            ("someuser",),
            id="user-only-resource-name",
        ),
        pytest.param(
            b"resources:\n  's3://u:SEC RET@b/x': 2\n",
            "resources.s3://*** = 2 (local)",
            {"s3://***": 2},
            ("SEC", "RET", "sec ret", "b/x"),
            id="resource-name-holding-a-password-with-a-space",
        ),
    ],
)
def test_merged_config_list_shows_a_resource_name_up_to_its_first_scheme_separator(
    tmp_path: pathlib.Path,
    raw_config: bytes,
    row: str,
    resources: dict[str, object],
    hidden: tuple[str, ...],
) -> None:
    """The merged listing and its `--json` show a project resource name that holds `://` as its
    text up to the first `://`, then `***`, after the model's resource-name rule, and the row is
    labeled with the project file."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {"local": raw_config})

    text = helpers.run_pivot(root, home, "config", "list")
    as_json = helpers.run_pivot(root, home, "config", "list", "--json")

    assert text.returncode == 0, text.stdout + text.stderr
    shown = [line for line in text.stdout.splitlines() if line.startswith("resources.")]
    assert shown == [row], text.stdout
    assert as_json.returncode == 0, as_json.stdout + as_json.stderr
    assert json.loads(as_json.stdout)["resources"] == resources, as_json.stdout
    output = text.stdout + text.stderr + as_json.stdout + as_json.stderr
    assert "Unexpected" not in output, output
    assert [part for part in hidden if part in output] == [], output
    assert paths["local"].read_bytes() == raw_config, "Inspection rewrote config"
