from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from tests import helpers

if TYPE_CHECKING:
    import pathlib


_TAGGED_DEFAULT_REMOTE_KEY = b"!custom default_remote: origin\n"
_REMOTES_BESIDE_ITS_TAGGED_TWIN = b"remotes: {a: s3://good/a}\n!custom remotes: {b: s3://good/b}\n"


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
            b"remotes:\n  a: 2026-01-01T00:00:00Z\nfoo: 2026-01-01T00:00:00Z\n",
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
            b"resources:\n  'https://someuser@h': 1\n",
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
            b"'https://someuser@h': 1\nresources:\n  a: [{'https://someuser@h': 2}]\n",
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
            # A set and a mapping inside a value, each holding a key under a tag YAML does not
            # define, which ruamel reads as a `TaggedScalar`
            b"resources: {inner: [!!set {!custom 's3://u:SEC RET@b/x': null}],"
            + b" b: [{!custom 's3://u:SEC RET@b/y': 1}]}\n",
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
            b"resources: {inner: [!!set {!!str 's3://u:SEC RET@b/x': null}],"
            + b" b: [{!!str 's3://u:SEC RET@b/y': 1}]}\n",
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
            b"core: {max_workers: 2}\n!custom core: {state_dir: /tmp/x}\n",
            ("--local",),
            "core.state_dir",
            "/tmp/x",
            "/tmp/x",
            "local",
            (),
            id="tagged-twin-holding-the-rest-of-the-key",
        ),
        pytest.param(
            "local",
            b"!custom core: {state_dir: /tmp/t}\ncore: {state_dir: /tmp/p}\n",
            ("--local",),
            "core.state_dir",
            "/tmp/p",
            "/tmp/p",
            "local",
            (),
            id="text-key-first-where-both-twins-hold-the-rest-of-the-key",
        ),
        pytest.param(
            "local",
            b"core: {state_dir: null}\n!custom core: {state_dir: /tmp/x}\n",
            ("--local",),
            "core.state_dir",
            "(not set)",
            None,
            "local",
            (),
            id="null-under-the-text-key-is-found",
        ),
        pytest.param(
            "local",
            _REMOTES_BESIDE_ITS_TAGGED_TWIN,
            ("--local",),
            "remotes.b",
            "s3://good/b",
            "s3://good/b",
            "local",
            (),
            id="remote-under-the-tagged-twin-of-remotes",
        ),
        pytest.param(
            "global",
            _REMOTES_BESIDE_ITS_TAGGED_TWIN,
            ("--global",),
            "remotes.b",
            "s3://good/b",
            "s3://good/b",
            "global",
            (),
            id="remote-under-the-tagged-twin-of-remotes-in-the-global-file",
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
    as text. `--local` and `--global` try, for each part of the key, the text key of that text
    first, then each tagged key whose text it is, in file order, and take the first that leads
    to the rest of the key (a null value is found); the merged read without a scope keeps a
    tagged key apart from its text. Both exit 0."""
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


# The keys of a project file of 101 lines that nests block mappings 100 levels deep under `cache`,
# one more indent each line, its last line `v: 1`
_KEYS_100_LEVELS_DEEP = ("cache", *(f"k{level}" for level in range(1, 100)), "v")
_NESTED_100_LEVELS_DEEP = (
    "".join(f"{'  ' * depth}{key}:\n" for depth, key in enumerate(_KEYS_100_LEVELS_DEEP[:-1]))
    + f"{'  ' * 100}v: 1\n"
).encode()


def test_scoped_reads_read_a_file_nested_100_levels_deep(tmp_path: pathlib.Path) -> None:
    """A project file that nests block mappings 100 levels deep reads as any other: `config list
    --local` shows the one row of its deepest key, and `config get --local --json` of a key it
    does not hold writes null, exit 0 each."""
    root, home, paths = helpers.git_project_with_config(
        tmp_path, {"local": _NESTED_100_LEVELS_DEEP}
    )

    listing = helpers.run_pivot(root, home, "config", "list", "--local")
    as_json = helpers.run_pivot(root, home, "config", "get", "--local", "--json", "cache.dir")

    assert listing.returncode == 0, listing.stdout + listing.stderr
    assert listing.stdout == f"{'.'.join(_KEYS_100_LEVELS_DEEP)} = 1 (local)\n", listing.stdout
    assert as_json.returncode == 0, as_json.stdout + as_json.stderr
    assert json.loads(as_json.stdout) == {
        "key": "cache.dir",
        "value": None,
        "source": "local",
    }, as_json.stdout
    output = listing.stdout + listing.stderr + as_json.stdout + as_json.stderr
    assert "Unexpected" not in output, output
    assert paths["local"].read_bytes() == _NESTED_100_LEVELS_DEEP, "Inspection rewrote config"
