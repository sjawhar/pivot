from __future__ import annotations

import json
import time
from typing import TYPE_CHECKING, cast

import pytest

from tests import helpers
from tests.cli import config_file_cases

if TYPE_CHECKING:
    import pathlib

# Files of a key held twice that the table of the scoped reads and the test of every reader share:
# a remote name that holds a password, a second merge key, two keys on one line, and a key that
# is an alias of a key of its mapping, shown at the line of its anchor
_MASKED_REMOTE_NAME_TWICE = b"remotes:\n  'u:pw@h': s3://good/x\n  'u:pw@h': s3://good/y\n"
_MERGE_KEY_TWICE = b"defaults: &d {a: 1}\nfoo:\n  b: 0\n  <<: *d\n  <<: *d\n"
_KEY_TWICE_ON_ONE_LINE = b"resources: {x: 1, x: 2}\n"
_ALIAS_KEY_OF_A_KEY_OF_ITS_MAPPING = b"foo:\n  &key a: 1\n  ? *key\n  : 2\n"


def _helper_config_readers(scope: str, key: str = "core.state_dir") -> dict[str, tuple[str, ...]]:
    """Each command that reads the config file of ``scope``, by name: the scoped listing and
    `config get` of ``key`` with that scope, plain and `--json`, then the readers of the merged
    configuration."""
    flag = f"--{scope}"
    return {
        "scoped-config-list": ("config", "list", flag),
        "scoped-config-list-json": ("config", "list", flag, "--json"),
        "scoped-config-get": ("config", "get", flag, key),
        "scoped-config-get-json": ("config", "get", flag, "--json", key),
        "merged-config-get": ("config", "get", key),
        "merged-config-get-json": ("config", "get", "--json", key),
        "merged-config-list": ("config", "list"),
        "merged-config-list-json": ("config", "list", "--json"),
        "status": ("status",),
    }


@pytest.mark.parametrize("reader", ["scoped-config-list", "scoped-config-list-json", "status"])
@pytest.mark.parametrize(
    ("scope", "raw_config", "words", "hidden"),
    [
        pytest.param(
            "local",
            config_file_cases.KEY_TWICE_IN_A_NESTED_MAPPING,
            'duplicate key "a" at lines 3 and 4',
            (),
            id="nested-key",
        ),
        pytest.param(
            "local",
            b"remotes:\n  origin: s3://u:sec ret@b/x\n  origin: s3://good/y\n",
            'duplicate key "origin" at lines 2 and 3',
            ("sec", "ret", "b/x", "good/y"),
            id="remote-name",
        ),
        pytest.param(
            "local",
            _MASKED_REMOTE_NAME_TWICE,
            'duplicate key "***" at lines 2 and 3',
            ("pw",),
            id="masked-remote-name",
        ),
        pytest.param(
            "local",
            b"!custom remotes:\n  'u:pw@h': s3://a\n  'u:pw@h': s3://b\n",
            'duplicate key "***" at lines 2 and 3',
            ("pw",),
            id="masked-remote-name-under-a-tagged-remotes-key",
        ),
        pytest.param(
            "local",
            b"!!foo remotes:\n  'user:hunter2@h': s3://good/x\n  'user:hunter2@h': s3://good/y\n",
            'duplicate key "***" at lines 2 and 3',
            ("hunter2",),
            id="masked-remote-name-under-a-remotes-key-under-an-undefined-yaml-tag",
        ),
        pytest.param(
            "local",
            b"<<: &m {'u:pw@h': s3://a/x, 'u:pw@h': s3://b/y}\n!!value remotes: *m\n",
            'duplicate key "***" at line 1',
            ("pw",),
            id="masked-remote-name-in-a-mapping-a-value-tagged-remotes-key-shares",
        ),
        pytest.param(
            "local",
            config_file_cases.REMOTE_NAME_TWICE_THROUGH_A_MERGE,
            'duplicate key "***" at line 1',
            ("pw",),
            id="masked-remote-name-under-remotes-a-merge-key-gives-the-top-level",
        ),
        pytest.param(
            "global",
            config_file_cases.REMOTE_NAME_TWICE_THROUGH_A_MERGE,
            'duplicate key "***" at line 1',
            ("pw",),
            id="masked-remote-name-under-remotes-a-merge-key-gives-the-top-level-in-the-global-file",
        ),
        pytest.param(
            "local",
            b"<<: [{a: 1}, {<<: {remotes: {'u:pw@h': s3://good/x, 'u:pw@h': s3://good/y}}}]\n",
            'duplicate key "***" at line 1',
            ("pw",),
            id="masked-remote-name-under-remotes-a-merged-mapping-of-a-merge-list-merges",
        ),
        pytest.param(
            "local",
            config_file_cases.REMOTE_NAME_TWICE_IN_AN_ORDERED_MAP,
            'duplicate key "***" at line 2',
            ("pw",),
            id="masked-remote-name-under-remotes-of-an-ordered-map",
        ),
        pytest.param(
            "global",
            config_file_cases.REMOTE_NAME_TWICE_IN_AN_ORDERED_MAP,
            'duplicate key "***" at line 2',
            ("pw",),
            id="masked-remote-name-under-remotes-of-an-ordered-map-in-the-global-file",
        ),
        pytest.param(
            "local",
            config_file_cases.REMOTE_NAME_TWICE_MERGED_INTO_REMOTES,
            'duplicate key "***" at line 1',
            ("pw",),
            id="masked-remote-name-in-a-mapping-a-merge-key-inside-remotes-gives-it",
        ),
        pytest.param(
            "global",
            config_file_cases.REMOTE_NAME_TWICE_MERGED_INTO_REMOTES,
            'duplicate key "***" at line 1',
            ("pw",),
            id="masked-remote-name-in-a-mapping-a-merge-key-inside-remotes-gives-it-in-the-global-file",
        ),
        pytest.param(
            "local",
            config_file_cases.REMOTE_NAME_TWICE_MERGED_INTO_REMOTES_BY_AN_ALIAS,
            'duplicate key "***" at line 1',
            ("pw",),
            id="masked-remote-name-in-a-mapping-a-merge-key-inside-remotes-names-by-an-alias",
        ),
        pytest.param(
            "global",
            config_file_cases.REMOTE_NAME_TWICE_MERGED_INTO_REMOTES_BY_AN_ALIAS,
            'duplicate key "***" at line 1',
            ("pw",),
            id="masked-remote-name-in-a-mapping-a-merge-key-inside-remotes-names-by-an-alias-in-the-global-file",
        ),
        pytest.param(
            "local",
            b"foo:\n  's3://u:SEC RET@b/x': 1\n  's3://u:SEC RET@b/x': 2\n",
            'duplicate key "s3://***" at lines 2 and 3',
            ("SEC", "RET", "b/x"),
            id="key-holding-a-url",
        ),
        pytest.param(
            "local", b"a: 1\na: 2\n", 'duplicate key "a" at lines 1 and 2', (), id="top-level-key"
        ),
        pytest.param(
            "local",
            b"foo: [\n",
            "while parsing a flow node\nexpected the node content, but found '<stream end>'\n"
            + '  in "<file>", line 2, column 1',
            (),
            id="other-yaml-error-keeps-the-parser-s-words",
        ),
        pytest.param(
            "local",
            b"foo: *plain\n",
            "found undefined alias 'plain'\n" + '  in "<file>", line 1, column 6',
            (),
            id="undefined-alias-keeps-the-composer-s-words",
        ),
        pytest.param(
            "local",
            b"foo: *s3://u:wJalr/K7MDENG@bucket/x\n",
            "found undefined alias 's3://***'\n" + '  in "<file>", line 1, column 6',
            ("wJalr", "K7MDENG", "bucket/x"),
            id="undefined-alias-holding-a-url-by-the-key-rule",
        ),
        pytest.param(
            "global",
            b"foo: *s3://u:wJalr/K7MDENG@bucket/x\n",
            "found undefined alias 's3://***'\n" + '  in "<file>", line 1, column 6',
            ("wJalr", "K7MDENG", "bucket/x"),
            id="undefined-alias-holding-a-url-by-the-key-rule-in-the-global-file",
        ),
        pytest.param(
            "local",
            b"foo: *s3://someuser@bucket/x\n",
            "found undefined alias 's3://***'\n" + '  in "<file>", line 1, column 6',
            ("someuser", "bucket/x"),
            id="undefined-alias-holding-user-info-by-the-key-rule",
        ),
        pytest.param(
            "local",
            b"foo: *a'b\n",
            'found undefined alias "a\'b"\n' + '  in "<file>", line 1, column 6',
            (),
            id="undefined-alias-holding-a-quote-quoted-as-python-quotes-it",
        ),
        pytest.param(
            "local",
            _MERGE_KEY_TWICE,
            'duplicate key "<<" at lines 4 and 5',
            (),
            id="merge-key",
        ),
        pytest.param(
            "local",
            b"d: &d {a: 1}\nresources:\n  <<: []\n  <<: *d\n",
            'duplicate key "<<" at lines 3 and 4',
            (),
            id="merge-key-after-an-empty-merge",
        ),
        pytest.param(
            "local",
            _KEY_TWICE_ON_ONE_LINE,
            'duplicate key "x" at line 1',
            (),
            id="both-keys-on-one-line",
        ),
        pytest.param(
            "local",
            _ALIAS_KEY_OF_A_KEY_OF_ITS_MAPPING,
            'duplicate key "a" at line 2',
            (),
            id="alias-key-at-the-line-of-its-anchor",
        ),
        pytest.param(
            "local", b"5: 1\n5: 2\n", 'duplicate key "5" at lines 1 and 2', (), id="integer-key"
        ),
        pytest.param(
            "local",
            b"true: 1\ntrue: 2\n",
            'duplicate key "True" at lines 1 and 2',
            (),
            id="boolean-key",
        ),
        pytest.param(
            "global",
            b"cache:\n  dir: 'https://u:sec ret@h/a'\n  dir: /x\n",
            'duplicate key "dir" at lines 2 and 3',
            ("sec", "ret", "h/a"),
            id="global-file",
        ),
        pytest.param(
            "local",
            b"foo:\n  a: 1\n  !!str a: 2\n",
            'duplicate key "a" at lines 2 and 3',
            (),
            id="key-and-its-str-tagged-text",
        ),
        pytest.param(
            "local",
            b"foo:\n  !!str a: 1\n  !!str a: 2\n",
            'duplicate key "a" at lines 2 and 3',
            (),
            id="two-str-tagged-keys",
        ),
        pytest.param(
            "local",
            b"remotes: {origin: s3://good/y}\n!!str remotes: {backup: s3://good/z}\n",
            'duplicate key "remotes" at lines 1 and 2',
            (),
            id="top-level-key-and-its-str-tagged-text",
        ),
        pytest.param(
            "local",
            b"foo: !!set\n  ? a\n  ? !!str a\n",
            'duplicate key "a" at lines 2 and 3',
            (),
            id="set-member-and-its-str-tagged-text",
        ),
        pytest.param(
            "local",
            b"foo: !!set\n  ? !!str a\n  ? !!str a\n",
            'duplicate key "a" at lines 2 and 3',
            (),
            id="two-str-tagged-set-members",
        ),
        pytest.param(
            "local",
            b"resources:\n  x:\n  - !!set\n    ? a\n    ? !!str a\n",
            'duplicate key "a" at lines 4 and 5',
            (),
            id="set-member-and-its-str-tagged-text-inside-a-value",
        ),
        pytest.param(
            "local",
            b"resources:\n  x:\n  - !!set\n    ? !!str a\n    ? !!str a\n",
            'duplicate key "a" at lines 4 and 5',
            (),
            id="str-tagged-set-members-inside-a-value",
        ),
        pytest.param(
            "local",
            b"{a: 's3://u:sec ret@b/x', a: 2}: x\n",
            'duplicate key "a" at line 1',
            ("sec", "ret", "b/x"),
            id="flow-mapping-key-at-the-top-level",
        ),
        pytest.param(
            "local",
            b"foo:\n  {a: 1, a: 2}: x\n",
            'duplicate key "a" at line 2',
            (),
            id="flow-mapping-key-in-a-mapping",
        ),
        pytest.param(
            "local",
            b"foo: [ {a: 1, a: 2}: x ]\n",
            'duplicate key "a" at line 1',
            (),
            id="flow-mapping-key-in-a-list",
        ),
        pytest.param(
            "local",
            b"foo:\n  =: 1\n  =: 2\n",
            'duplicate key "=" at lines 2 and 3',
            (),
            id="value-key",
        ),
        pytest.param(
            "local",
            b"foo:\n  !!value a: 1\n  a: 2\n",
            'duplicate key "a" at lines 2 and 3',
            (),
            id="value-tagged-key-and-its-text",
        ),
        pytest.param(
            "local",
            b"x: &r {a: 1, a: 2}\n!!int abc: *r\n",
            'duplicate key "a" at line 1',
            ("abc",),
            id="key-twice-in-a-value-a-key-that-cannot-be-built-names",
        ),
        pytest.param(
            "local",
            b"x: &r {a: 1, a: 2}\n!!int 's3://u:SEC RET@b/x': *r\n",
            'duplicate key "a" at line 1',
            ("SEC", "RET", "b/x"),
            id="key-twice-in-a-value-a-key-holding-a-password-names",
        ),
        pytest.param(
            "local",
            config_file_cases.INT_TAGGED_TEXT_HOLDING_A_PASSWORD,
            "cannot build the value at line 1",
            ("SEC", "RET", "b/x", "int()"),
            id="int-tagged-text-holding-a-password",
        ),
        pytest.param(
            "global",
            config_file_cases.INT_TAGGED_TEXT_HOLDING_A_PASSWORD,
            "cannot build the value at line 1",
            ("SEC", "RET", "b/x", "int()"),
            id="int-tagged-text-holding-a-password-in-the-global-file",
        ),
        pytest.param(
            "local",
            b"foo: !!float 'nope'\n",
            "cannot build the value at line 1",
            ("nope", "IndexError"),
            id="float-tagged-text",
        ),
        pytest.param(
            "local",
            b"foo: !!bool 'nope'\n",
            "cannot build the value at line 1",
            ("nope", "KeyError"),
            id="bool-tagged-text",
        ),
        pytest.param(
            "local",
            b"foo: !!bool 's3://u:SEC RET@b/x'\n",
            "cannot build the value at line 1",
            ("SEC", "RET", "b/x", "KeyError"),
            id="bool-tagged-text-holding-a-password",
        ),
        pytest.param(
            "global",
            b"foo: !!bool 's3://u:SEC RET@b/x'\n",
            "cannot build the value at line 1",
            ("SEC", "RET", "b/x", "KeyError"),
            id="bool-tagged-text-holding-a-password-in-the-global-file",
        ),
        pytest.param(
            "local",
            b"foo: !!timestamp 's3://u:SEC RET@b/x'\n",
            "cannot build the value at line 1",
            ("SEC", "RET", "b/x", "timestamp"),
            id="timestamp-tagged-text-holding-a-password",
        ),
        pytest.param(
            "global",
            b"foo: !!timestamp 's3://u:SEC RET@b/x'\n",
            "cannot build the value at line 1",
            ("SEC", "RET", "b/x", "timestamp"),
            id="timestamp-tagged-text-holding-a-password-in-the-global-file",
        ),
        pytest.param(
            "local",
            b"!!timestamp 's3://u:SEC RET@b/x': 1\n",
            "cannot build the value at line 1",
            ("SEC", "RET", "b/x", "timestamp"),
            id="timestamp-tagged-key-holding-a-password",
        ),
        pytest.param(
            "global",
            b"!!timestamp 's3://u:SEC RET@b/x': 1\n",
            "cannot build the value at line 1",
            ("SEC", "RET", "b/x", "timestamp"),
            id="timestamp-tagged-key-holding-a-password-in-the-global-file",
        ),
        pytest.param(
            "local",
            b"foo: !!int []\n",
            "cannot build the value at line 1",
            ("scalar",),
            id="int-tagged-list",
        ),
        pytest.param(
            "global",
            b"foo: !!int []\n",
            "cannot build the value at line 1",
            ("scalar",),
            id="int-tagged-list-in-the-global-file",
        ),
        pytest.param(
            "local",
            b"foo: !!omap [{a: 1}, {a: 2}]\n",
            "cannot build the value at line 1",
            ("AssertionError",),
            id="ordered-map-holding-a-key-twice",
        ),
        pytest.param(
            "local",
            b"? [{a: 1}]\n: x\n",
            "cannot build the value at line 1",
            ("unhashable",),
            id="key-that-cannot-be-hashed",
        ),
        pytest.param(
            "local",
            b"!!int abc: 1\n",
            "cannot build the value at line 1",
            ("abc",),
            id="key-that-cannot-be-built",
        ),
        pytest.param(
            "local",
            b"a:\n  b:\n    c: !!int nope\n",
            "cannot build the value at line 3",
            ("nope",),
            id="value-that-cannot-be-built-two-levels-down",
        ),
        pytest.param(
            "local",
            b"foo: !custom {'s3://u:SEC RET@b/x': 1, 's3://u:SEC RET@b/x': 2}\n",
            'duplicate key "s3://***" at line 1',
            ("SEC", "RET", "b/x", "!custom"),
            id="key-twice-in-a-tagged-mapping",
        ),
        pytest.param(
            "local",
            config_file_cases.LIST_KEY_OF_A_LONG_TEXT_TWICE,
            "duplicate key (a list) at lines 3 and 5",
            (config_file_cases.LONG_TEXT_PART,),
            id="list-key-of-a-long-text-twice",
        ),
        pytest.param(
            "local",
            config_file_cases.MAPPING_KEY_OF_A_LONG_TEXT_TWICE,
            "duplicate key (a mapping) at lines 3 and 5",
            (config_file_cases.LONG_TEXT_PART,),
            id="mapping-key-of-a-long-text-twice",
        ),
        pytest.param(
            "local",
            b"foo:\n  ? {a: 1}\n  : 1\n  ? {a: 1}\n  : 2\n",
            "duplicate key (a mapping) at lines 2 and 4",
            ("ordereddict", "{'a'"),
            id="mapping-key-twice",
        ),
        pytest.param(
            "local",
            b"foo: !custom\n  a: 1\n  b: !!int nope\n",
            "cannot build the value at line 3",
            ("nope", "!custom"),
            id="value-that-cannot-be-built-in-a-tagged-mapping",
        ),
        pytest.param(
            "local",
            b"foo: !custom\n  - 1\n  - !!int nope\n",
            "cannot build the value at line 3",
            ("nope", "!custom"),
            id="value-that-cannot-be-built-in-a-tagged-list",
        ),
    ],
)
def test_a_duplicate_key_or_a_value_that_cannot_be_built_fails_each_read_naming_its_lines(
    tmp_path: pathlib.Path,
    reader: str,
    scope: str,
    raw_config: bytes,
    words: str,
    hidden: tuple[str, ...],
) -> None:
    """A config file that holds a key twice in one mapping or set fails a scoped `config list`,
    plain and `--json`, and `status`, which reads the merged configuration first, with the one
    line `Invalid YAML in <file>: duplicate key "<key>" at lines <a> and <b>`: the lines of the
    first entry and of the duplicate, from 1 (`at line <a>` when both are on one line, an alias
    key at its anchor), the key as a row shows it (a remote name, under a `remotes` key matched
    by its text, a key tagged `!!str` or under a tag the loader has no constructor for, such as
    `!custom`, `!!foo` or `!!value`, of the top level, of a mapping a merge key gives it, or of
    a top level that is an ordered map, by the remote name rule, any other key by the config key
    rule), and no value, at any depth, in a mapping that is itself a key included; a key that is
    a list or a mapping shows by its kind alone, `(a list)` or `(a mapping)`, unquoted, so the
    output stays short whatever the key holds. A key tagged `!!str`, and a key YAML reads as `=`
    or tagged `!!value`, is the same key as its text, and a second merge key is a duplicate
    whatever the first one merges. A value or key YAML cannot
    build, whatever the failure (a text its tag does not fit, a list under a scalar's tag, an
    ordered map that holds a key twice, a key that cannot be hashed), fails the same reads with
    `cannot build the value at line <n>`, the line of that node, and neither the value nor the
    failure's text; inside a mapping or list under a tag the loader has no constructor for, a
    key held twice and a value that cannot be built keep these words. A scanner, parser or
    composer error keeps its words, but the name of an undefined alias shows by the config key
    rule, quoted as Python quotes text."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: raw_config})
    path = paths[scope]

    proc = helpers.run_pivot(root, home, *_helper_config_readers(scope)[reader])

    output = proc.stdout + proc.stderr
    assert proc.returncode == 1, output[:1_000]
    assert len(output) < 1_000, output[:1_000]
    assert proc.stdout == "", proc.stdout
    expected = f"Error: Invalid YAML in {path}: {words.replace('<file>', str(path))}\n"
    assert proc.stderr == expected, proc.stderr
    assert [part for part in hidden if part in output] == [], output
    assert path.read_bytes() == raw_config, "The read rewrote config"


@pytest.mark.parametrize(
    ("scope", "raw_config", "words", "hidden"),
    [
        pytest.param(
            "local",
            b"resources:\n  's3://u:SEC RET@b/x': 1\n  's3://u:SEC RET@b/x': 2\n",
            'duplicate key "s3://***" at lines 2 and 3',
            ("SEC", "RET", "b/x"),
            id="resource-name-holding-a-password",
        ),
        pytest.param(
            "local",
            b"remotes:\n  origin: 's3://u:SEC RET@b/x'\n  origin: s3://good/y\n",
            'duplicate key "origin" at lines 2 and 3',
            ("SEC", "RET", "b/x", "good/y"),
            id="remote-name-whose-first-url-holds-a-password",
        ),
        pytest.param(
            "local",
            config_file_cases.KEY_TWICE_IN_A_NESTED_MAPPING,
            'duplicate key "a" at lines 3 and 4',
            (),
            id="nested-key",
        ),
        pytest.param(
            "local",
            _MASKED_REMOTE_NAME_TWICE,
            'duplicate key "***" at lines 2 and 3',
            ("pw",),
            id="masked-remote-name",
        ),
        pytest.param(
            "local", _MERGE_KEY_TWICE, 'duplicate key "<<" at lines 4 and 5', (), id="merge-key"
        ),
        pytest.param(
            "local",
            _KEY_TWICE_ON_ONE_LINE,
            'duplicate key "x" at line 1',
            (),
            id="both-keys-on-one-line",
        ),
        pytest.param(
            "local",
            _ALIAS_KEY_OF_A_KEY_OF_ITS_MAPPING,
            'duplicate key "a" at line 2',
            (),
            id="alias-key-at-the-line-of-its-anchor",
        ),
        pytest.param(
            "local",
            config_file_cases.INT_TAGGED_TEXT_HOLDING_A_PASSWORD,
            "cannot build the value at line 1",
            ("SEC", "RET", "b/x", "int()"),
            id="int-tagged-text-holding-a-password",
        ),
        pytest.param(
            "global",
            config_file_cases.INT_TAGGED_TEXT_HOLDING_A_PASSWORD,
            "cannot build the value at line 1",
            ("SEC", "RET", "b/x", "int()"),
            id="int-tagged-text-holding-a-password-in-the-global-file",
        ),
        pytest.param(
            "local",
            b"a: 1\nb:\n  c: !!int 'x'\n",
            "cannot build the value at line 3",
            ("int()",),
            id="int-tagged-text-below-the-top-level",
        ),
    ],
)
def test_every_config_reader_refuses_a_duplicate_key_or_a_value_that_cannot_be_built(
    tmp_path: pathlib.Path, scope: str, raw_config: bytes, words: str, hidden: tuple[str, ...]
) -> None:
    """A config file that holds a key twice in one mapping, or a value YAML cannot build, fails
    every command that reads it with the one line a scoped `config list` gives, `Invalid YAML in
    <file>: duplicate key "<key>" at lines <a> and <b>` or `cannot build the value at line <n>`,
    exit 1, nothing on stdout and no value in any stream: the scoped listing and `config get`
    with its scope, plain and `--json`, and each read of the merged configuration (`config get`
    and `config list` without a scope, plain and `--json`, and `status`)."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: raw_config})
    path = paths[scope]
    refusal = f"Error: Invalid YAML in {path}: {words}\n"

    procs = {
        reader: helpers.run_pivot(root, home, *command, timeout=None)
        for reader, command in _helper_config_readers(scope).items()
    }

    got = {reader: (proc.returncode, proc.stdout, proc.stderr) for reader, proc in procs.items()}
    assert got == dict.fromkeys(procs, (1, "", refusal)), got
    output = "".join(proc.stdout + proc.stderr for proc in procs.values())
    assert [part for part in hidden if part in output] == [], output
    assert path.read_bytes() == raw_config, "The read rewrote config"


_URL_ANCHOR_TWICE = b"a: &s3://u:wJalr/K7MDENG@bucket/x 1\nb: &s3://u:wJalr/K7MDENG@bucket/x 2\n"
_URL_ANCHOR_THREE_TIMES = _URL_ANCHOR_TWICE + b"c: &s3://u:wJalr/K7MDENG@bucket/x 3\n"
_PLAIN_ANCHOR_TWICE = b"a: &plain 1\nb: &plain 2\n"
# The same values under anchors of their own
_DISTINCT_ANCHORS = b"a: &first 1\nb: &second 2\n"
_THREE_DISTINCT_ANCHORS = _DISTINCT_ANCHORS + b"c: &third 3\n"
_URL_ANCHOR_HIDDEN = ("wJalr", "K7MDENG", "bucket/x")


def _helper_anchor_warning(shown: str, path: pathlib.Path, first: int, second: int) -> str:
    """The words of the warning for the anchor whose quoted name is ``shown`` that the file at
    ``path`` gives again at line ``second`` after line ``first``, after the line Python adds
    before them."""
    return (
        f"found duplicate anchor {shown}\n"
        + f'first occurrence   in "{path}", line {first}, column 4\n'
        + f'second occurrence   in "{path}", line {second}, column 4\n'
    )


@pytest.mark.parametrize("reader", ["scoped-config-list", "merged-config-list", "status"])
@pytest.mark.parametrize("scope", ["local", "global"])
@pytest.mark.parametrize(
    ("raw_config", "shown", "hidden"),
    [
        pytest.param(
            _URL_ANCHOR_TWICE, "'s3://***'", _URL_ANCHOR_HIDDEN, id="anchor-holding-a-url"
        ),
        pytest.param(_PLAIN_ANCHOR_TWICE, "'plain'", (), id="plain-anchor"),
    ],
)
def test_an_anchor_given_twice_warns_once_naming_it_by_the_key_rule(
    tmp_path: pathlib.Path,
    reader: str,
    scope: str,
    raw_config: bytes,
    shown: str,
    hidden: tuple[str, ...],
) -> None:
    """A config file that gives one anchor twice reads as the same file with two anchors, exit 0,
    in a scoped `config list`, the merged one and `status`, which warn once in ruamel's words
    with the lines of both anchors, the anchor's name shown by the config key rule."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: raw_config})
    path = paths[scope]
    command = _helper_config_readers(scope)[reader]

    warned = helpers.run_pivot(root, home, *command)
    assert path.read_bytes() == raw_config, "The read rewrote config"
    path.write_bytes(_DISTINCT_ANCHORS)
    unwarned = helpers.run_pivot(root, home, *command)

    assert warned.returncode == 0, warned.stdout + warned.stderr
    assert unwarned.returncode == 0, unwarned.stdout + unwarned.stderr
    assert warned.stdout == unwarned.stdout, warned.stdout
    assert unwarned.stderr == "", unwarned.stderr
    assert _helper_anchor_warning(shown, path, 1, 2) in warned.stderr, warned.stderr
    assert warned.stderr.count("found duplicate anchor") == 1, warned.stderr
    output = warned.stdout + warned.stderr
    assert [part for part in hidden if part in output] == [], output


@pytest.mark.parametrize(
    ("reader", "files", "distinct", "shown", "repeats", "hidden"),
    [
        pytest.param(
            "status",
            {"local": _PLAIN_ANCHOR_TWICE, "global": _PLAIN_ANCHOR_TWICE},
            {"local": _DISTINCT_ANCHORS, "global": _DISTINCT_ANCHORS},
            "'plain'",
            [("global", 1, 2), ("local", 1, 2)],
            (),
            id="status-anchor-twice-in-each-file",
        ),
        pytest.param(
            "status",
            {"local": b"a: &plain 1\nb: &plain 2\nc: &plain 3\n"},
            {"local": _THREE_DISTINCT_ANCHORS},
            "'plain'",
            [("local", 1, 2), ("local", 2, 3)],
            (),
            id="status-anchor-three-times-in-one-file",
        ),
        pytest.param(
            "status",
            {"local": _URL_ANCHOR_TWICE, "global": _URL_ANCHOR_TWICE},
            {"local": _DISTINCT_ANCHORS, "global": _DISTINCT_ANCHORS},
            "'s3://***'",
            [("global", 1, 2), ("local", 1, 2)],
            _URL_ANCHOR_HIDDEN,
            id="status-anchor-holding-a-url-twice-in-each-file",
        ),
        pytest.param(
            "scoped-config-list",
            {"local": _URL_ANCHOR_THREE_TIMES},
            {"local": _THREE_DISTINCT_ANCHORS},
            "'s3://***'",
            [("local", 1, 2), ("local", 2, 3)],
            _URL_ANCHOR_HIDDEN,
            id="scoped-config-list-anchor-holding-a-url-three-times-in-one-file",
        ),
        pytest.param(
            "scoped-config-list",
            {"local": b"a: &a'b 1\nb: &a'b 2\n"},
            {"local": _DISTINCT_ANCHORS},
            '"a\'b"',
            [("local", 1, 2)],
            (),
            id="scoped-config-list-anchor-holding-a-quote-quoted-as-python-quotes-it",
        ),
    ],
)
def test_each_repeat_of_an_anchor_warns_once(
    tmp_path: pathlib.Path,
    reader: str,
    files: dict[str, bytes],
    distinct: dict[str, bytes],
    shown: str,
    repeats: list[tuple[str, int, int]],
    hidden: tuple[str, ...],
) -> None:
    """A read gives each warning for an anchor given again once, though `status` reads each
    config file more than once: one for each file that repeats it, and one for each repeat
    after the first, which names the anchor's line before it, the anchor's name shown by the
    config key rule and quoted as Python quotes text. Its stdout is that of the same files with
    an anchor of their own for each value, exit 0. The scoped listing reads the project file."""
    root, home, paths = helpers.git_project_with_config(tmp_path, files)
    command = _helper_config_readers("local")[reader]

    warned = helpers.run_pivot(root, home, *command)
    assert {scope: paths[scope].read_bytes() for scope in files} == files, "The read rewrote config"
    for scope, raw_config in distinct.items():
        paths[scope].write_bytes(raw_config)
    unwarned = helpers.run_pivot(root, home, *command)

    assert warned.returncode == 0, warned.stdout + warned.stderr
    assert unwarned.returncode == 0, unwarned.stdout + unwarned.stderr
    assert warned.stdout == unwarned.stdout, warned.stdout
    assert unwarned.stderr == "", unwarned.stderr
    assert warned.stderr.count("found duplicate anchor") == len(repeats), warned.stderr
    for scope, first, second in repeats:
        warning = _helper_anchor_warning(shown, paths[scope], first, second)
        assert warned.stderr.count(warning) == 1, warned.stderr
    output = warned.stdout + warned.stderr
    assert [part for part in hidden if part in output] == [], output


@pytest.mark.parametrize("scope", ["local", "global"])
@pytest.mark.parametrize(
    ("raw_config", "key"),
    [
        pytest.param(b"&r\ncore: *r\n", "core.state_dir", id="top-level-mapping-under-a-key"),
        pytest.param(b"&r\nremotes: *r\n", "core.state_dir", id="top-level-mapping-as-remotes"),
        pytest.param(b"&r\nresources: *r\n", "resources", id="top-level-mapping-as-resources"),
        pytest.param(b"a: &x\n  b: *x\n", "core.state_dir", id="nested-mapping"),
        pytest.param(b"&r\nfoo: [*r]\n", "core.state_dir", id="top-level-mapping-in-a-list"),
        pytest.param(b"a: &x [1, *x]\n", "core.state_dir", id="nested-list"),
        pytest.param(b"a: 1\na: 2\nb: &x [*x]\n", "core.state_dir", id="after-a-key-held-twice"),
        pytest.param(
            b"c: !!int nope\nb: &x [*x]\nfoo: [\n",
            "core.state_dir",
            id="after-a-value-that-cannot-be-built-before-a-syntax-error",
        ),
    ],
)
def test_every_config_reader_refuses_a_mapping_or_list_that_holds_itself(
    tmp_path: pathlib.Path, scope: str, raw_config: bytes, key: str
) -> None:
    """A config file in which a mapping or list holds itself through an alias, directly or
    through other mappings and lists, at any depth, fails every command that reads it in one
    line naming the file, in the same words for a list, exit 1: the scoped listing and
    `config get` with its scope, plain and `--json`, and each read of the merged configuration
    (`config get` and `config list` without a scope, plain and `--json`, and `status`). A read
    meets every alias before it builds a value, so this refusal comes before a key held twice
    or a value that cannot be built, wherever they stand, and before a syntax error after the
    alias."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: raw_config})
    path = paths[scope]
    refusal = f"Error: Invalid config in {path}: a mapping holds itself\n"

    procs = {
        reader: helpers.run_pivot(root, home, *command)
        for reader, command in _helper_config_readers(scope, key).items()
    }

    got = {reader: (proc.returncode, proc.stdout, proc.stderr) for reader, proc in procs.items()}
    assert got == dict.fromkeys(procs, (1, "", refusal)), got
    assert path.read_bytes() == raw_config, "Inspection rewrote config"


@pytest.mark.parametrize("scope", ["local", "global"])
def test_every_config_reader_reads_a_mapping_two_keys_share(
    tmp_path: pathlib.Path, scope: str
) -> None:
    """A mapping that two keys hold by an alias holds no key that leads back to it: every
    command that reads the file reads it, exit 0, with nothing on stderr."""
    root, home, paths = helpers.git_project_with_config(
        tmp_path, {scope: config_file_cases.SHARED_MAPPING}
    )

    procs = {
        reader: helpers.run_pivot(root, home, *command)
        for reader, command in _helper_config_readers(scope).items()
    }

    got = {reader: (proc.returncode, proc.stderr) for reader, proc in procs.items()}
    assert got == dict.fromkeys(procs, (0, "")), got
    assert paths[scope].read_bytes() == config_file_cases.SHARED_MAPPING, (
        "Inspection rewrote config"
    )


def _helper_nested_list(levels: int) -> str:
    """A list nested ``levels`` deep around `1`, as `repr()` and JSON write it."""
    return "[" * levels + "1" + "]" * levels


def _helper_assert_nested_list(value: object, levels: int) -> None:
    """Assert that ``value`` is ``levels`` lists, each holding the next, around the integer 1."""
    current = value
    for level in range(levels):
        assert isinstance(current, list), f"Level {level} is not a list"
        items = cast("list[object]", current)
        assert len(items) == 1, f"Level {level} does not hold one item"
        current = items[0]
    assert current == 1, "The innermost value is not 1"


# A chain of 1,000 lists under `x`, the last, `a999`, on line 1001, and a chain of 800, the last,
# `a799`, on line 801; then the last list as the value of the resource `a`, on the next line
_RESOURCE_CHAINED_1000_LEVELS_DEEP = (
    config_file_cases.lists_chained(1000) + "resources: {a: *a999}\n"
).encode()
_RESOURCE_CHAINED_800_LEVELS_DEEP = (
    config_file_cases.lists_chained(800) + "resources: {a: *a799}\n"
).encode()


@pytest.mark.parametrize("scope", ["local", "global"])
def test_every_config_reader_refuses_lists_aliases_chain_1000_levels_deep_at_a_value_s_line(
    tmp_path: pathlib.Path, scope: str
) -> None:
    """A config file whose `x` holds lists that aliases chain 1,000 levels deep, the last also
    the value of the resource `a`, deeper than a walk of a value can go on Python's stack, fails
    every command that reads it in the words of a value YAML cannot build, `Invalid YAML in
    <file>: cannot build the value at line <n>`, exit 1, nothing on stdout, never `Unexpected`:
    `<n>` is the line where the value whose walk failed starts. `config get` of `resources`
    walks the mapping of `resources` (line 1002); the merged reads refuse the list at
    `resources.a` by the model, whose words show it (the list `a999`, line 1001); the scoped
    listing walks each top-level entry, in key order for its rows (`resources.a` first, line
    1001) and in file order for `--json` (`x` first, its mapping on line 2)."""
    root, home, paths = helpers.git_project_with_config(
        tmp_path, {scope: _RESOURCE_CHAINED_1000_LEVELS_DEEP}
    )
    path = paths[scope]
    lines = {
        "scoped-config-list": 1001,
        "scoped-config-list-json": 2,
        "scoped-config-get": 1002,
        "scoped-config-get-json": 1002,
        "merged-config-get": 1002,
        "merged-config-get-json": 1002,
        "merged-config-list": 1001,
        "merged-config-list-json": 1001,
        "status": 1001,
    }

    procs = {
        reader: helpers.run_pivot(root, home, *command, timeout=None)
        for reader, command in _helper_config_readers(scope, "resources").items()
    }

    got = {reader: (proc.returncode, proc.stdout, proc.stderr) for reader, proc in procs.items()}
    assert got == {
        reader: (1, "", f"Error: Invalid YAML in {path}: cannot build the value at line {line}\n")
        for reader, line in lines.items()
    }, {reader: (proc.returncode, proc.stderr[-300:]) for reader, proc in procs.items()}
    assert path.read_bytes() == _RESOURCE_CHAINED_1000_LEVELS_DEEP, "The read rewrote config"


@pytest.mark.parametrize("scope", ["local", "global"])
def test_config_readers_answer_for_lists_aliases_chain_800_levels_deep(
    tmp_path: pathlib.Path, scope: str
) -> None:
    """A config file whose `x` holds lists that aliases chain 800 levels deep, the last also the
    value of the resource `a`, reads in full: the scoped listings write each list, `config get`
    of `resources`, scoped and merged, plain and `--json`, writes its whole value, and the
    merged reads refuse the list at `resources.a` by the model with the list in their words,
    exit 1. Both files and every reader are checked."""
    root, home, paths = helpers.git_project_with_config(
        tmp_path, {scope: _RESOURCE_CHAINED_800_LEVELS_DEEP}
    )
    path = paths[scope]
    rows = {f"x.a{level}": _helper_nested_list(level) for level in range(800)}
    rows["resources.a"] = _helper_nested_list(799)
    listing = "".join(f"{key} = {rows[key]} ({scope})\n" for key in sorted(rows))
    resources = f"resources = {{'a': {_helper_nested_list(800)}}} ({scope})\n"
    resources_json = (
        f'{{"key": "resources", "value": {{"a": {_helper_nested_list(800)}}}, '
        + f'"source": "{scope}"}}\n'
    )
    refusal = (
        f"Error: Invalid config resources.a in {path}: {_helper_nested_list(800)}; "
        + "expected Input should be a valid integer\n"
    )
    answers = {
        "scoped-config-list": (0, listing, ""),
        "scoped-config-get": (0, resources, ""),
        "scoped-config-get-json": (0, resources_json, ""),
        "merged-config-get": (0, resources, ""),
        "merged-config-get-json": (0, resources_json, ""),
        "merged-config-list": (1, "", refusal),
        "merged-config-list-json": (1, "", refusal),
        "status": (1, "", refusal),
    }
    readers = _helper_config_readers(scope, "resources")

    procs = {
        reader: helpers.run_pivot(root, home, *readers[reader], timeout=None) for reader in answers
    }

    got = {reader: (proc.returncode, proc.stdout, proc.stderr) for reader, proc in procs.items()}
    assert got == answers, {reader: proc.stderr[-300:] for reader, proc in procs.items()}
    as_json = helpers.run_pivot(root, home, *readers["scoped-config-list-json"], timeout=None)
    assert as_json.returncode == 0, as_json.stderr
    assert as_json.stderr == "", as_json.stderr
    listed = cast("dict[str, dict[str, object]]", json.loads(as_json.stdout))
    assert list(listed) == ["x", "resources"], "The top-level keys changed"
    assert list(listed["x"]) == [f"a{level}" for level in range(800)], "A chain entry changed"
    for level in range(800):
        _helper_assert_nested_list(listed["x"][f"a{level}"], level + 1)
    assert list(listed["resources"]) == ["a"], "The resource key changed"
    _helper_assert_nested_list(listed["resources"]["a"], 800)
    assert path.read_bytes() == _RESOURCE_CHAINED_800_LEVELS_DEEP, "The read rewrote config"


# A list of 40 lists, each holding the one before it twice through aliases: about 750 bytes that
# hold no mapping or list that holds itself, and 2^40 paths through the aliases
_DOUBLING_CHAIN = (
    "[&a0 [x, x], "
    + ", ".join(f"&a{level} [*a{level - 1}, *a{level - 1}]" for level in range(1, 40))
    + "]"
)
_DOUBLING_CHAIN_UNDER_FOO = f"cache: {{dir: /tmp/c}}\nfoo: {_DOUBLING_CHAIN}\n".encode()
_DOUBLING_CHAIN_UNDER_REMOTES = (
    f"cache: {{dir: /tmp/c}}\nremotes: {{origin: {_DOUBLING_CHAIN}}}\n".encode()
)


@pytest.mark.parametrize(
    ("raw_config", "command", "answer"),
    [
        pytest.param(
            _DOUBLING_CHAIN_UNDER_FOO,
            ("status",),
            (
                0,
                "Pipeline Status\n  No stages registered\n\nTracked Files\n  No tracked files\n",
                "",
            ),
            id="unknown-key-status",
        ),
        pytest.param(
            _DOUBLING_CHAIN_UNDER_FOO,
            ("config", "get", "--local", "cache.dir"),
            (0, "cache.dir = /tmp/c (local)\n", ""),
            id="unknown-key-scoped-config-get",
        ),
        pytest.param(
            _DOUBLING_CHAIN_UNDER_REMOTES,
            ("status",),
            (
                1,
                "",
                "Error: Invalid config remotes.origin in {file}: a list; "
                + "expected Input should be a valid string\n",
            ),
            id="remote-status",
        ),
        pytest.param(
            _DOUBLING_CHAIN_UNDER_REMOTES,
            ("config", "get", "--local", "remotes.origin"),
            (0, "remotes.origin = a list (local)\n", ""),
            id="remote-scoped-config-get",
        ),
        pytest.param(
            _DOUBLING_CHAIN_UNDER_REMOTES,
            ("config", "list", "--local", "--json"),
            (
                0,
                '{\n  "cache": {\n    "dir": "/tmp/c"\n  },\n'
                + '  "remotes": {\n    "origin": "a list"\n  }\n}\n',
                "",
            ),
            id="remote-scoped-config-list-json",
        ),
    ],
)
def test_a_file_whose_aliases_double_at_each_level_reads_within_30_seconds(
    tmp_path: pathlib.Path,
    raw_config: bytes,
    command: tuple[str, ...],
    answer: tuple[int, str, str],
) -> None:
    """A project file of 40 lists, each holding the one before it twice through aliases, holds
    no mapping or list that holds itself: a read visits each node once, not each of its 2^40
    paths, so each command gives its answer, a refusal of the list under `remotes` included,
    within 30 seconds."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {"local": raw_config})
    returncode, stdout, stderr = answer

    start = time.monotonic()
    proc = helpers.run_pivot(root, home, *command)
    took = time.monotonic() - start

    got = (proc.returncode, proc.stdout, proc.stderr)
    assert got == (returncode, stdout, stderr.format(file=paths["local"])), got
    assert took < 30, f"{command} took {took:.1f} s"
    assert paths["local"].read_bytes() == raw_config, "The read rewrote config"


_DOUBLING_CHAIN_AT_CACHE_DIR = f"cache: {{dir: {_DOUBLING_CHAIN}}}\n".encode()
_DOUBLING_CHAIN_AT_A_RESOURCE = f"resources: {{a: {_DOUBLING_CHAIN}}}\n".encode()


@pytest.mark.parametrize("scope", ["local", "global"])
@pytest.mark.parametrize(
    ("command", "prefix"),
    [
        pytest.param(("config", "list"), "", id="merged-config-list"),
        pytest.param(("config", "list", "--json"), "", id="merged-config-list-json"),
        pytest.param(("status",), "Discovered {pipeline}\n", id="status"),
        pytest.param(("remote", "list"), "", id="remote-list"),
        pytest.param(("push", "--dry-run"), "Discovered {pipeline}\n", id="push-dry-run"),
        pytest.param(("doctor",), "", id="doctor"),
        pytest.param(("doctor", "--remote"), "", id="doctor-remote"),
    ],
)
@pytest.mark.parametrize(
    ("raw_config", "clause"),
    [
        pytest.param(
            _DOUBLING_CHAIN_AT_CACHE_DIR,
            "Invalid config cache.dir in {file}: a list; expected Input should be a valid string",
            id="cache-dir",
        ),
        pytest.param(
            _DOUBLING_CHAIN_AT_A_RESOURCE,
            "Invalid config resources.a in {file}: a list; "
            + "expected Input should be a valid integer",
            id="resource",
        ),
    ],
)
def test_merged_reads_refuse_a_value_whose_aliases_double_by_its_kind_within_30_seconds(
    tmp_path: pathlib.Path,
    scope: str,
    command: tuple[str, ...],
    prefix: str,
    raw_config: bytes,
    clause: str,
) -> None:
    """A value the model refuses that holds 40 lists, each holding the one before it twice
    through aliases, 2^40 lists as its text would write them, shows in the refusal of each
    command that reads the merged configuration by its kind alone, as a value that holds one
    list or mapping twice does, in the project file and in the global file: exit 1, one Error
    line, within 30 seconds."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: raw_config})
    (root / "pipeline.py").write_text(helpers.one_stage_pipeline_code("test", "process"))
    path = paths[scope]

    start = time.monotonic()
    proc = helpers.run_pivot(root, home, *command, timeout=None)
    took = time.monotonic() - start

    got = (proc.returncode, proc.stdout, proc.stderr)
    expected = prefix.format(pipeline=root / "pipeline.py") + f"Error: {clause.format(file=path)}\n"
    assert got == (1, "", expected), got
    assert took < 30, f"{command} took {took:.1f} s"
    assert path.read_bytes() == raw_config, "The read rewrote config"
