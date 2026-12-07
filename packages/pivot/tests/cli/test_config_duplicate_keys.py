from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from tests import helpers

if TYPE_CHECKING:
    import pathlib


@pytest.mark.parametrize(
    "commands",
    [
        pytest.param(
            {"local": ("config", "list", "--local"), "global": ("config", "list", "--global")},
            id="scoped-config-list",
        ),
        pytest.param(
            {
                "local": ("config", "list", "--local", "--json"),
                "global": ("config", "list", "--global", "--json"),
            },
            id="scoped-config-list-json",
        ),
        pytest.param({"local": ("status",), "global": ("status",)}, id="status"),
    ],
)
@pytest.mark.parametrize(
    ("scope", "raw_config", "words", "hidden"),
    [
        pytest.param(
            "local",
            b"foo:\n  b: 2\n  a: 1\n  a: 3\n",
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
            b"remotes:\n  'u:pw@h': s3://good/x\n  'u:pw@h': s3://good/y\n",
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
            b"defaults: &d {a: 1}\nfoo:\n  b: 0\n  <<: *d\n  <<: *d\n",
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
            b"resources: {x: 1, x: 2}\n",
            'duplicate key "x" at line 1',
            (),
            id="both-keys-on-one-line",
        ),
        pytest.param(
            "local",
            b"foo:\n  &key a: 1\n  ? *key\n  : 2\n",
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
            b"foo: !!int 's3://u:SEC RET@b/x'\n",
            "cannot build the value at line 1",
            ("SEC", "RET", "b/x", "int()"),
            id="int-tagged-text-holding-a-password",
        ),
        pytest.param(
            "global",
            b"foo: !!int 's3://u:SEC RET@b/x'\n",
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
            "local",
            b"foo: !!timestamp 's3://u:SEC RET@b/x'\n",
            "cannot build the value at line 1",
            ("SEC", "RET", "b/x", "timestamp"),
            id="timestamp-tagged-text-holding-a-password",
        ),
        pytest.param(
            "local",
            b"!!timestamp 's3://u:SEC RET@b/x': 1\n",
            "cannot build the value at line 1",
            ("SEC", "RET", "b/x", "timestamp"),
            id="timestamp-tagged-key-holding-a-password",
        ),
        pytest.param(
            "local",
            b"foo: !!int []\n",
            "cannot build the value at line 1",
            ("scalar",),
            id="int-tagged-list",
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
    ],
)
def test_a_duplicate_key_or_a_value_that_cannot_be_built_fails_each_read_naming_its_lines(
    tmp_path: pathlib.Path,
    commands: dict[str, tuple[str, ...]],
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
    by its text, by the remote name rule, any other key by the config key rule), and no value,
    at any depth, in a mapping that is itself a key included. A key tagged `!!str`, and a key
    YAML reads as `=` or tagged `!!value`, is the same key as its text, and a second merge key
    is a duplicate whatever the first one merges. A value or key YAML cannot build, whatever the
    failure (a text its tag does not fit, a list under a scalar's tag, an ordered map that holds
    a key twice, a key that cannot be hashed), fails the same reads with `cannot build the value
    at line <n>`, the line of that node, and neither the value nor the failure's text. A
    scanner, parser or composer error keeps its words, but the name of an undefined alias shows
    by the config key rule."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: raw_config})
    path = paths[scope]

    proc = helpers.run_pivot(root, home, *commands[scope])

    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert proc.stdout == "", proc.stdout
    expected = f"Error: Invalid YAML in {path}: {words.replace('<file>', str(path))}\n"
    assert proc.stderr == expected, proc.stderr
    output = proc.stdout + proc.stderr
    assert [part for part in hidden if part in output] == [], output
    assert path.read_bytes() == raw_config, "The read rewrote config"


_URL_ANCHOR_TWICE = b"a: &s3://u:wJalr/K7MDENG@bucket/x 1\nb: &s3://u:wJalr/K7MDENG@bucket/x 2\n"
_PLAIN_ANCHOR_TWICE = b"a: &plain 1\nb: &plain 2\n"
# The same values under two anchors of their own
_DISTINCT_ANCHORS = b"a: &first 1\nb: &second 2\n"


def _helper_anchor_warning(name: str, path: pathlib.Path, first: int, second: int) -> str:
    """The words of the warning for the anchor ``name`` that the file at ``path`` gives again at
    line ``second`` after line ``first``, after the line Python adds before them."""
    return (
        f"found duplicate anchor '{name}'\n"
        + f'first occurrence   in "{path}", line {first}, column 4\n'
        + f'second occurrence   in "{path}", line {second}, column 4\n'
    )


@pytest.mark.parametrize(
    "commands",
    [
        pytest.param(
            {"local": ("config", "list", "--local"), "global": ("config", "list", "--global")},
            id="scoped-config-list",
        ),
        pytest.param(
            {"local": ("config", "list"), "global": ("config", "list")}, id="merged-config-list"
        ),
        pytest.param({"local": ("status",), "global": ("status",)}, id="status"),
    ],
)
@pytest.mark.parametrize(
    ("scope", "raw_config", "name", "hidden"),
    [
        pytest.param(
            "local",
            _URL_ANCHOR_TWICE,
            "s3://***",
            ("wJalr", "K7MDENG", "bucket/x"),
            id="anchor-holding-a-url",
        ),
        pytest.param(
            "global",
            _URL_ANCHOR_TWICE,
            "s3://***",
            ("wJalr", "K7MDENG", "bucket/x"),
            id="anchor-holding-a-url-in-the-global-file",
        ),
        pytest.param("local", _PLAIN_ANCHOR_TWICE, "plain", (), id="plain-anchor"),
        pytest.param(
            "global", _PLAIN_ANCHOR_TWICE, "plain", (), id="plain-anchor-in-the-global-file"
        ),
    ],
)
def test_an_anchor_given_twice_warns_once_naming_it_by_the_key_rule(
    tmp_path: pathlib.Path,
    commands: dict[str, tuple[str, ...]],
    scope: str,
    raw_config: bytes,
    name: str,
    hidden: tuple[str, ...],
) -> None:
    """A config file that gives one anchor twice reads as the same file with two anchors, exit 0,
    in a scoped `config list`, the merged one and `status`, which warn once in ruamel's words
    with the lines of both anchors, the anchor's name shown by the config key rule."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: raw_config})
    path = paths[scope]

    warned = helpers.run_pivot(root, home, *commands[scope])
    assert path.read_bytes() == raw_config, "The read rewrote config"
    path.write_bytes(_DISTINCT_ANCHORS)
    unwarned = helpers.run_pivot(root, home, *commands[scope])

    assert warned.returncode == 0, warned.stdout + warned.stderr
    assert unwarned.returncode == 0, unwarned.stdout + unwarned.stderr
    assert warned.stdout == unwarned.stdout, warned.stdout
    assert unwarned.stderr == "", unwarned.stderr
    assert _helper_anchor_warning(name, path, 1, 2) in warned.stderr, warned.stderr
    assert warned.stderr.count("found duplicate anchor") == 1, warned.stderr
    output = warned.stdout + warned.stderr
    assert [part for part in hidden if part in output] == [], output


@pytest.mark.parametrize(
    ("files", "repeats"),
    [
        pytest.param(
            {"local": _PLAIN_ANCHOR_TWICE, "global": _PLAIN_ANCHOR_TWICE},
            [("global", 1, 2), ("local", 1, 2)],
            id="anchor-twice-in-each-file",
        ),
        pytest.param(
            {"local": b"a: &plain 1\nb: &plain 2\nc: &plain 3\n"},
            [("local", 1, 2), ("local", 2, 3)],
            id="anchor-three-times-in-one-file",
        ),
    ],
)
def test_status_gives_each_duplicate_anchor_warning_once(
    tmp_path: pathlib.Path, files: dict[str, bytes], repeats: list[tuple[str, int, int]]
) -> None:
    """`status` reads each config file more than once, and gives each warning for an anchor
    given again once: one for each file that repeats it, and one for each repeat after the
    first, which names the anchor's line before it."""
    root, home, paths = helpers.git_project_with_config(tmp_path, files)

    proc = helpers.run_pivot(root, home, "status")

    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stderr.count("found duplicate anchor 'plain'\n") == len(repeats), proc.stderr
    for scope, first, second in repeats:
        warning = _helper_anchor_warning("plain", paths[scope], first, second)
        assert proc.stderr.count(warning) == 1, proc.stderr
    assert {scope: paths[scope].read_bytes() for scope in files} == files, "The read rewrote config"
