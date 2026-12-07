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
            b"defaults: &d {a: 1}\nfoo:\n  b: 0\n  <<: *d\n  <<: *d\n",
            'duplicate key "<<" at lines 4 and 5',
            (),
            id="merge-key",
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
    ],
)
def test_a_duplicate_key_fails_each_read_naming_the_key_and_its_lines(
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
    YAML reads as `=` or tagged `!!value`, is the same key as its text. Any other YAML error
    keeps the parser's words."""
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
