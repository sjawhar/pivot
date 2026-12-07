from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from tests import helpers
from tests.cli import config_file_cases

if TYPE_CHECKING:
    import pathlib


_TAGGED_REMOTES_KEY = b"!custom remotes: {'u:pw@h': s3://good/x}\n"
_STR_TAGGED_REMOTES_KEY = b"!!str remotes: {'u:pw@h': s3://good/x}\n"
# A remote URL holding a password, under `remotes` tagged `!!str` and under a lone `!custom remotes`
_STR_TAGGED_REMOTES_URL = b"!!str remotes: {origin: 's3://u:SEC RET@b/x'}\n"
_TAGGED_REMOTES_URL = b"!custom remotes: {origin: 's3://u:SEC RET@b/x'}\n"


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
            config_file_cases.TIMESTAMPS,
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
            config_file_cases.URL_KEYS_AT_TOP_AND_IN_A_LIST,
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
            b"foo:\n  ? [a, b, c]\n  : 1\n  ? [d]\n  : 2\n",
            "foo.('a', 'b', 'c') = 1 (local)\nfoo.('d',) = 2 (local)\n",
            [("foo", [("('a', 'b', 'c')", 1), ("('d',)", 2)])],
            (),
            id="list-keys-of-three-items-and-of-one",
        ),
        pytest.param(
            "local",
            b"foo: !!pairs [{'s3://u:SEC RET@b/x': 1}, {a: {'s3://u:sec ret@b/y': 2}}]\n",
            "foo = ('s3://***', 1), ('a', {'s3://***': 2}) (local)\n",
            [("foo", [["s3://***", 1], ["a", [("s3://***", 2)]]])],
            ("SEC", "RET", "sec ret", "b/x", "b/y"),
            id="pairs-keys-by-the-key-rule",
        ),
        pytest.param(
            "local",
            b"foo: !!pairs [{!!str a: 1}, {a: 2}]\n",
            "foo = ('a', 1), ('a', 2) (local)\n",
            [("foo", [["a", 1], ["a", 2]])],
            ("TaggedScalar",),
            id="str-tagged-pair-key-and-the-pair-that-repeats-it",
        ),
        pytest.param(
            "local",
            b"foo: !!pairs\n- 5: 1\n- true: 2\n- null: 3\n- 2026-01-01: 4\n- ? {k: v}\n  : 5\n"
            + b"- !custom t: 6\n",
            "foo = (5, 1), (True, 2), (None, 3), (datetime.date(2026, 1, 1), 4), ({'k': 'v'}, 5),"
            + " ('t', 6) (local)\n",
            [
                (
                    "foo",
                    [
                        ["5", 1],
                        ["true", 2],
                        ["null", 3],
                        ["2026-01-01", 4],
                        ["{'k': 'v'}", 5],
                        ["t", 6],
                    ],
                )
            ],
            ("TaggedScalar",),
            id="pairs-keys-not-text",
        ),
        pytest.param(
            "local",
            b"foo: !!pairs\n- ? [a, b]\n  : 1\n",
            "foo = (['a', 'b'], 1) (local)\n",
            [("foo", [["a, b", 1]])],
            (),
            id="pairs-key-that-is-a-list-as-the-plain-form-shows-that-list-as-a-value",
        ),
        pytest.param(
            "local",
            b"foo: !!pairs [{'s3://u:SEC RET@b/x': 1}, {'s3://***': 2},"
            + b" {5: 3}, {'5': 4}, {5: 5}]\n",
            "foo = ('s3://***', 1), ('s3://***', 2), (5, 3), ('5', 4), (5, 5) (local)\n",
            [("foo", [["s3://***", 1], ["s3://***", 2], ["5", 3], ["5", 4], ["5", 5]])],
            ("SEC", "RET", "b/x"),
            id="pairs-keys-shown-as-one-text-each-kept-without-a-number",
        ),
        pytest.param(
            "local",
            b"foo: !!pairs [{a: [1, {b: null}, true]},"
            + b" {c: [!!pairs [{'s3://u:SEC RET@b/x': 2026-01-01}]]}]\n",
            "foo = ('a', [1, {'b': None}, True]),"
            + " ('c', [[('s3://***', datetime.date(2026, 1, 1))]]) (local)\n",
            [
                (
                    "foo",
                    [["a", [1, [("b", None)], True]], ["c", [[["s3://***", "2026-01-01"]]]]],
                )
            ],
            ("SEC", "RET", "b/x"),
            id="pairs-values-at-any-depth-and-pairs-in-a-list-in-a-pair",
        ),
        pytest.param(
            "local",
            config_file_cases.TAGGED_KEYS_INSIDE_A_VALUE,
            "resources.b = {'s3://***': 1} (local)\nresources.inner = {'s3://***'} (local)\n",
            [("resources", [("inner", ["{'s3://***'}"]), ("b", [[("s3://***", 1)]])])],
            ("SEC", "RET", "b/x", "b/y", "TaggedScalar"),
            id="tagged-set-member-and-tagged-key-in-a-value",
        ),
        pytest.param(
            "local",
            config_file_cases.STR_TAGGED_KEYS_INSIDE_A_VALUE,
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
            _STR_TAGGED_REMOTES_URL,
            "remotes.origin = s3://*** (local)\n",
            [("remotes", [("origin", "s3://***")])],
            ("SEC", "RET", "b/x"),
            id="url-holding-a-password-under-a-str-tagged-remotes-key",
        ),
        pytest.param(
            "global",
            _STR_TAGGED_REMOTES_URL,
            "remotes.origin = s3://*** (global)\n",
            [("remotes", [("origin", "s3://***")])],
            ("SEC", "RET", "b/x"),
            id="url-holding-a-password-under-a-str-tagged-remotes-key-in-the-global-file",
        ),
        pytest.param(
            "local",
            _TAGGED_REMOTES_URL,
            "remotes.origin = s3://*** (local)\n",
            [("remotes", [("origin", "s3://***")])],
            ("SEC", "RET", "b/x"),
            id="url-holding-a-password-under-a-tagged-remotes-key",
        ),
        pytest.param(
            "global",
            _TAGGED_REMOTES_URL,
            "remotes.origin = s3://*** (global)\n",
            [("remotes", [("origin", "s3://***")])],
            ("SEC", "RET", "b/x"),
            id="url-holding-a-password-under-a-tagged-remotes-key-in-the-global-file",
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
            b"resources: {!custom a: 2, a: 1}\n",
            "resources.a = 2 (local)\nresources.a = 1 (local)\n",
            [("resources", [("a:1", 2), ("a", 1)])],
            (),
            id="tagged-key-before-its-text",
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
            config_file_cases.TAGGED_DEFAULT_REMOTE_KEY,
            "default_remote = origin (local)\n",
            [("default_remote", "origin")],
            (),
            id="tagged-default-remote-key",
        ),
        pytest.param(
            "local",
            b"default_remote: origin\n!custom default_remote: 'u:pw@h'\n",
            "default_remote = origin (local)\ndefault_remote = *** (local)\n",
            [("default_remote", "origin"), ("default_remote:1", "***")],
            ("pw@h",),
            id="tagged-default-remote-key-beside-its-text",
        ),
        pytest.param(
            "global",
            b"default_remote: origin\n!custom default_remote: [s3://good/x]\n",
            "default_remote = origin (global)\ndefault_remote = a list (global)\n",
            [("default_remote", "origin"), ("default_remote:1", "a list")],
            ("good",),
            id="tagged-default-remote-key-beside-its-text-in-the-global-file",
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
            "default_remote = *** (local)\n",
            [("default_remote", "***")],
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
            "local",
            b"resources:\n  's3://u:SEC RET@b/x': 1\n",
            "resources.s3://*** = 1 (local)\n",
            [("resources", [("s3://***", 1)])],
            ("SEC", "RET", "b/x"),
            id="resource-name-holding-a-password",
        ),
        pytest.param(
            "global",
            config_file_cases.URL_KEY_RESOURCES,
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
        pytest.param(
            "local",
            config_file_cases.SHARED_MAPPING,
            "d.a = 1 (local)\nx.a = 1 (local)\ny.a = 1 (local)\n",
            [("d", [("a", 1)]), ("x", [("a", 1)]), ("y", [("a", 1)])],
            (),
            id="mapping-two-keys-share",
        ),
        pytest.param(
            "global",
            config_file_cases.SHARED_MAPPING,
            "d.a = 1 (global)\nx.a = 1 (global)\ny.a = 1 (global)\n",
            [("d", [("a", 1)]), ("x", [("a", 1)]), ("y", [("a", 1)])],
            (),
            id="mapping-two-keys-share-in-the-global-file",
        ),
        pytest.param(
            "local",
            b"core: {max_workers: 2}\n!custom core: {state_dir: /tmp/x}\n",
            "core.max_workers = 2 (local)\ncore.state_dir = /tmp/x (local)\n",
            [("core", [("max_workers", 2)]), ("core:1", [("state_dir", "/tmp/x")])],
            (),
            id="tagged-twin-holding-the-rest-of-a-key",
        ),
        pytest.param(
            "local",
            b"!custom core: {state_dir: /tmp/t}\ncore: {state_dir: /tmp/p}\n",
            "core.state_dir = /tmp/t (local)\ncore.state_dir = /tmp/p (local)\n",
            [("core:1", [("state_dir", "/tmp/t")]), ("core", [("state_dir", "/tmp/p")])],
            (),
            id="both-twins-holding-the-rest-of-a-key",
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
    mapping key, set member and pair key inside a row's value, which shows a set as
    `{<member>, …}` in file order, keeping every member, and a `!!pairs` pair as
    `(<key>, <value>)`, a pair key tagged `!!str` as its text, every pair kept where pairs repeat
    a key. `--json` writes a value JSON cannot hold as it is (a date, a timestamp, a set) as the
    text its plain row shows, a non-finite float as `"NaN"` or `"Infinity"`, and each pair as a
    two-item array: its key's text as a mapping key's before `:<n>` (`5` as `"5"`, `true` as
    `"true"`), never numbered, so pairs that repeat a key or show one key text all stay, and its
    value as any value, at any depth. Every key under a tag (`!custom a`), at any depth, is read
    as its text, so a tagged `remotes` is masked as `remotes` is and a tagged `core.state_dir` of
    the global file is ignored as that key is; a tagged key whose text its mapping already holds,
    before or after it, stays an entry of its own, shown as that text. Rows sort by the text they
    show, so rows that show one text keep their file order. A `--json` key the rule changes, or a
    tagged key whose text its mapping already holds, gets `:<n>` when a key written as it is or
    a key already written holds its text. A value keeps its own mask and a remote name its
    `***:<n>` form. A mapping that two keys share by an alias lists under each of them. A key
    written as a list shows as its items inside `(…)`, one item with a comma after it."""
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


@pytest.mark.parametrize("scope", ["local", "global"])
@pytest.mark.parametrize(
    ("raw_config", "row", "resources", "hidden"),
    [
        pytest.param(
            config_file_cases.URL_KEY_RESOURCES,
            "resources.https://*** = 1",
            {"https://***": 1},
            ("someuser",),
            id="user-only-resource-name",
        ),
        pytest.param(
            b"resources:\n  's3://u:SEC RET@b/x': 2\n",
            "resources.s3://*** = 2",
            {"s3://***": 2},
            ("SEC", "RET", "sec ret", "b/x"),
            id="resource-name-holding-a-password-with-a-space",
        ),
    ],
)
def test_merged_config_list_shows_a_resource_name_up_to_its_first_scheme_separator(
    tmp_path: pathlib.Path,
    scope: str,
    raw_config: bytes,
    row: str,
    resources: dict[str, object],
    hidden: tuple[str, ...],
) -> None:
    """The merged listing and its `--json` show a resource name that holds `://`, in the project
    file or the global file, as its text up to the first `://`, then `***`, after the model's
    resource-name rule, and the row is labeled with that file."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: raw_config})

    text = helpers.run_pivot(root, home, "config", "list")
    as_json = helpers.run_pivot(root, home, "config", "list", "--json")

    assert text.returncode == 0, text.stdout + text.stderr
    shown = [line for line in text.stdout.splitlines() if line.startswith("resources.")]
    assert shown == [f"{row} ({scope})"], text.stdout
    assert as_json.returncode == 0, as_json.stdout + as_json.stderr
    assert json.loads(as_json.stdout)["resources"] == resources, as_json.stdout
    output = text.stdout + text.stderr + as_json.stdout + as_json.stderr
    assert "Unexpected" not in output, output
    assert [part for part in hidden if part in output] == [], output
    assert paths[scope].read_bytes() == raw_config, "Inspection rewrote config"
