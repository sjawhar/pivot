from __future__ import annotations

from typing import TYPE_CHECKING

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
            id=(
                "masked-remote-name-under-remotes-a-merge-key-gives-the-top-level-"
                "in-the-global-file"
            ),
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
            id=(
                "masked-remote-name-in-a-mapping-a-merge-key-inside-remotes-gives-it-"
                "in-the-global-file"
            ),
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
            id=(
                "masked-remote-name-in-a-mapping-a-merge-key-inside-remotes-names-by-an-alias-"
                "in-the-global-file"
            ),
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
            "while parsing a flow node\\x0aexpected the node content, but found '<stream end>'\\x0a"
            + '  in "<file>", line 2, column 1',
            (),
            id="other-yaml-error-keeps-the-parser-s-words",
        ),
        pytest.param(
            "local",
            b"foo: *plain\n",
            "found undefined alias 'plain'\\x0a" + '  in "<file>", line 1, column 6',
            (),
            id="undefined-alias-keeps-the-composer-s-words",
        ),
        pytest.param(
            "local",
            b"foo: *s3://u:wJalr/K7MDENG@bucket/x\n",
            "found undefined alias 's3://***'\\x0a" + '  in "<file>", line 1, column 6',
            ("wJalr", "K7MDENG", "bucket/x"),
            id="undefined-alias-holding-a-url-by-the-key-rule",
        ),
        pytest.param(
            "global",
            b"foo: *s3://u:wJalr/K7MDENG@bucket/x\n",
            "found undefined alias 's3://***'\\x0a" + '  in "<file>", line 1, column 6',
            ("wJalr", "K7MDENG", "bucket/x"),
            id="undefined-alias-holding-a-url-by-the-key-rule-in-the-global-file",
        ),
        pytest.param(
            "local",
            b"foo: *s3://someuser@bucket/x\n",
            "found undefined alias 's3://***'\\x0a" + '  in "<file>", line 1, column 6',
            ("someuser", "bucket/x"),
            id="undefined-alias-holding-user-info-by-the-key-rule",
        ),
        pytest.param(
            "local",
            b"foo: *a'b\n",
            'found undefined alias "a\'b"\\x0a' + '  in "<file>", line 1, column 6',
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
            "local",
            b"true: 1\n&a true: 2\n",
            'duplicate key "True" at lines 1 and 2',
            (),
            id="anchored-true-key-after-a-plain-one",
        ),
        pytest.param(
            "global",
            b"true: 1\n&a true: 2\n",
            'duplicate key "True" at lines 1 and 2',
            (),
            id="anchored-true-key-after-a-plain-one-in-the-global-file",
        ),
        pytest.param(
            "local",
            b"false: 1\n&a false: 2\n",
            'duplicate key "False" at lines 1 and 2',
            (),
            id="anchored-false-key-after-a-plain-one",
        ),
        pytest.param(
            "global",
            b"false: 1\n&a false: 2\n",
            'duplicate key "False" at lines 1 and 2',
            (),
            id="anchored-false-key-after-a-plain-one-in-the-global-file",
        ),
        pytest.param(
            "local",
            b"remotes:\n  true: s3://good/x\n  &a true: s3://good/y\n",
            'duplicate key "True" at lines 2 and 3',
            ("good/x", "good/y"),
            id="anchored-true-remote-name-after-a-plain-one",
        ),
        pytest.param(
            "global",
            b"remotes:\n  true: s3://good/x\n  &a true: s3://good/y\n",
            'duplicate key "True" at lines 2 and 3',
            ("good/x", "good/y"),
            id="anchored-true-remote-name-after-a-plain-one-in-the-global-file",
        ),
        pytest.param(
            "local",
            b"remotes:\n  false: s3://good/x\n  &a false: s3://good/y\n",
            'duplicate key "False" at lines 2 and 3',
            ("good/x", "good/y"),
            id="anchored-false-remote-name-after-a-plain-one",
        ),
        pytest.param(
            "global",
            b"remotes:\n  false: s3://good/x\n  &a false: s3://good/y\n",
            'duplicate key "False" at lines 2 and 3',
            ("good/x", "good/y"),
            id="anchored-false-remote-name-after-a-plain-one-in-the-global-file",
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
            'duplicate key "a" at line 1',
            ("AssertionError",),
            id="ordered-map-holding-a-key-twice",
        ),
        pytest.param(
            "local",
            b"foo: !!omap\n- a: 1\n- !!str a: 2\n",
            'duplicate key "a" at lines 2 and 3',
            ("TaggedScalar",),
            id="ordered-map-key-and-its-str-tagged-text",
        ),
        pytest.param(
            "local",
            b"foo: !!omap\n- !!str a: 1\n- !!str a: 2\n",
            'duplicate key "a" at lines 2 and 3',
            ("TaggedScalar",),
            id="two-str-tagged-ordered-map-keys",
        ),
        pytest.param(
            "local",
            b"!!omap\n- remotes: {origin: s3://good/y}\n- !!str remotes: {backup: s3://good/z}\n",
            'duplicate key "remotes" at lines 2 and 3',
            ("good/y", "good/z"),
            id="remotes-and-its-str-tagged-text-of-a-top-level-ordered-map",
        ),
        pytest.param(
            "local",
            b"remotes: !!omap [{'u:pw@h': s3://good/x}, {'u:pw@h': s3://good/y}]\n",
            'duplicate key "***" at line 1',
            ("pw",),
            id="masked-remote-name-in-an-ordered-map-under-remotes",
        ),
        pytest.param(
            "local",
            b"!!omap\n- remotes: !!omap [{'u:pw@h': s3://good/x}, {'u:pw@h': s3://good/y}]\n",
            'duplicate key "***" at line 2',
            ("pw",),
            id="masked-remote-name-in-an-ordered-map-under-remotes-of-an-ordered-map",
        ),
        pytest.param(
            "local",
            config_file_cases.REMOTE_NAME_TWICE_IN_AN_ORDERED_MAP_MERGED_INTO_REMOTES,
            'duplicate key "***" at line 1',
            ("pw",),
            id="masked-remote-name-in-an-ordered-map-a-merge-key-inside-remotes-names",
        ),
        pytest.param(
            "global",
            config_file_cases.REMOTE_NAME_TWICE_IN_AN_ORDERED_MAP_MERGED_INTO_REMOTES,
            'duplicate key "***" at line 1',
            ("pw",),
            id=(
                "masked-remote-name-in-an-ordered-map-a-merge-key-inside-remotes-names-"
                "in-the-global-file"
            ),
        ),
        pytest.param(
            "local",
            b"!custom remotes: {<<: !!omap [{'u:pw@h': s3://a}, {'u:pw@h': s3://b}]}\n",
            'duplicate key "***" at line 1',
            ("pw", "!custom"),
            id="masked-remote-name-in-an-ordered-map-a-merge-key-inside-a-tagged-remotes-key-names",
        ),
        pytest.param(
            "local",
            config_file_cases.REMOTE_NAME_TWICE_IN_A_LIST_OF_A_MERGE_LIST_INSIDE_REMOTES,
            'duplicate key "***" at line 1',
            ("pw",),
            id="masked-remote-name-in-a-mapping-a-list-of-a-merge-list-inside-remotes-holds",
        ),
        pytest.param(
            "local",
            config_file_cases.REMOTE_NAME_TWICE_IN_AN_ORDERED_MAP_IN_A_LIST_OF_A_MERGE_LIST,
            'duplicate key "***" at line 1',
            ("pw",),
            id="masked-remote-name-in-an-ordered-map-a-list-of-a-merge-list-inside-remotes-holds",
        ),
        pytest.param(
            "local",
            config_file_cases.REMOTE_NAME_TWICE_IN_A_LIST_OF_THE_TOP_LEVEL_S_MERGE_LIST,
            'duplicate key "***" at line 1',
            ("pw",),
            id=(
                "masked-remote-name-under-remotes-of-a-mapping-"
                "a-list-of-the-top-level-s-merge-list-holds"
            ),
        ),
        pytest.param(
            "global",
            config_file_cases.REMOTE_NAME_TWICE_IN_A_LIST_OF_THE_TOP_LEVEL_S_MERGE_LIST,
            'duplicate key "***" at line 1',
            ("pw",),
            id=(
                "masked-remote-name-under-remotes-of-a-mapping-"
                "a-list-of-the-top-level-s-merge-list-holds-in-the-global-file"
            ),
        ),
        pytest.param(
            "local",
            config_file_cases.REMOTE_NAME_TWICE_IN_AN_ORDERED_MAP_IN_A_LIST_OF_THE_TOP_MERGE_LIST,
            'duplicate key "***" at line 1',
            ("pw",),
            id=(
                "masked-remote-name-under-remotes-of-an-ordered-map-"
                "a-list-of-the-top-level-s-merge-list-holds"
            ),
        ),
        pytest.param(
            "global",
            config_file_cases.REMOTE_NAME_TWICE_IN_AN_ORDERED_MAP_IN_A_LIST_OF_THE_TOP_MERGE_LIST,
            'duplicate key "***" at line 1',
            ("pw",),
            id=(
                "masked-remote-name-under-remotes-of-an-ordered-map-"
                "a-list-of-the-top-level-s-merge-list-holds-in-the-global-file"
            ),
        ),
        pytest.param(
            "local",
            config_file_cases.REMOTE_NAME_TWICE_MERGED_INTO_AN_ORDERED_MAP_AT_REMOTES,
            'duplicate key "***" at line 1',
            ("pw",),
            id="masked-remote-name-in-a-mapping-an-entry-of-an-ordered-map-at-remotes-merges",
        ),
        pytest.param(
            "global",
            config_file_cases.REMOTE_NAME_TWICE_MERGED_INTO_AN_ORDERED_MAP_AT_REMOTES,
            'duplicate key "***" at line 1',
            ("pw",),
            id=(
                "masked-remote-name-in-a-mapping-an-entry-of-an-ordered-map-at-remotes-merges-"
                "in-the-global-file"
            ),
        ),
        pytest.param(
            "local",
            config_file_cases.REMOTE_NAME_TWICE_IN_A_LIST_OF_A_LIST_AT_REMOTES,
            'duplicate key "***" at line 1',
            ("pw",),
            id="masked-remote-name-in-a-mapping-a-list-of-a-list-at-remotes-holds",
        ),
        pytest.param(
            "global",
            config_file_cases.REMOTE_NAME_TWICE_IN_A_LIST_OF_A_LIST_AT_REMOTES,
            'duplicate key "***" at line 1',
            ("pw",),
            id=(
                "masked-remote-name-in-a-mapping-a-list-of-a-list-at-remotes-holds-"
                "in-the-global-file"
            ),
        ),
        pytest.param(
            "local",
            b"foo: !!omap [{a: 1, b: 2}]\n",
            "cannot build the value at line 1",
            ("single mapping item", "2 items"),
            id="ordered-map-entry-holding-two-pairs",
        ),
        pytest.param(
            "local",
            b"foo:\n  ? !!omap [{a: 1}]\n  : 1\n  ? !!omap [{a: 1}]\n  : 2\n",
            "duplicate key (a list) at lines 2 and 4",
            ("(a mapping)", "ordereddict", "{'a'"),
            id="ordered-map-key-twice-by-its-node-kind",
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
    """A config file that holds a key twice in one mapping, set or ordered map (`!!omap`) fails a
    scoped `config list`, plain and `--json`, and `status`, which reads the merged configuration
    first, with the one line `Invalid YAML in <file>: duplicate key "<key>" at lines <a> and
    <b>`: the lines of the first entry and of the duplicate, from 1 (`at line <a>` when both are
    on one line, an alias key at its anchor), the key as a row shows it (a remote name, under a
    `remotes` key matched by its text, a key tagged `!!str` or under a tag the loader has no
    constructor for, such as `!custom`, `!!foo` or `!!value`, of the top level, of a mapping a
    merge key gives it or a list of its merge list holds at any depth, or of a top level that is
    an ordered map, in a mapping or an ordered map
    under it, that a merge key inside it names or that a list of such a merge list holds at any
    depth, by the remote name rule, any other key by the config key rule), and no value, at any
    depth, in a mapping that is itself a key included; a
    key written as a list or a mapping, an ordered map included, shows by its YAML kind alone,
    `(a list)` or `(a mapping)`, unquoted, so the output stays short whatever the key holds. A
    key tagged `!!str`, and a key YAML reads as `=` or tagged `!!value`, is the same key as its
    text, and a second merge key is a duplicate whatever the first one merges. A value or key
    YAML cannot build, whatever the failure (a text its tag does not fit, a list under a scalar's
    tag, an ordered-map entry that holds two pairs, a key that cannot be hashed), fails the same
    reads with `cannot build the value at line <n>`, the line of that node, and neither the value
    nor the failure's text; inside a mapping or list under a tag the loader has no constructor
    for, a key held twice and a value that cannot be built keep these words. A scanner, parser or
    composer error keeps its words, but the name of an undefined alias shows by the config key
    rule, quoted as Python quotes text."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: raw_config})
    path = paths[scope]

    proc = helpers.run_pivot(root, home, *config_file_cases.config_readers(scope)[reader])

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
            "local",
            config_file_cases.REMOTE_NAME_TWICE_IN_AN_ORDERED_MAP_MERGED_INTO_REMOTES,
            'duplicate key "***" at line 1',
            ("pw",),
            id="masked-remote-name-in-an-ordered-map-a-merge-key-inside-remotes-names",
        ),
        pytest.param(
            "local",
            b"foo: !!omap\n- a: 1\n- !!str a: 2\n",
            'duplicate key "a" at lines 2 and 3',
            ("TaggedScalar",),
            id="ordered-map-key-and-its-str-tagged-text",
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
    """A config file that holds a key twice in one mapping or ordered map, or a value YAML cannot
    build, fails every command that reads it with the one line a scoped `config list` gives,
    `Invalid YAML in <file>: duplicate key "<key>" at lines <a> and <b>` or `cannot build the
    value at line <n>`, exit 1, nothing on stdout and no value in any stream: the scoped listing
    and `config get` with its scope, plain and `--json`, and each read of the merged
    configuration (`config get` and `config list` without a scope, plain and `--json`, and
    `status`)."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: raw_config})
    path = paths[scope]
    refusal = f"Error: Invalid YAML in {path}: {words}\n"

    procs = {
        reader: helpers.run_pivot(root, home, *command)
        for reader, command in config_file_cases.config_readers(scope).items()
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
    """The CLI warning line for the anchor whose quoted name is ``shown`` that the file at
    ``path`` gives again at line ``second`` after line ``first``, with payload newlines escaped
    and the line's own final newline real."""
    return (
        f"\\x0afound duplicate anchor {shown}\\x0a"
        + f'first occurrence   in "{path}", line {first}, column 4\\x0a'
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
    command = config_file_cases.config_readers(scope)[reader]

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
    command = config_file_cases.config_readers("local")[reader]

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
        for reader, command in config_file_cases.config_readers(scope, key).items()
    }

    got = {reader: (proc.returncode, proc.stdout, proc.stderr) for reader, proc in procs.items()}
    assert got == dict.fromkeys(procs, (1, "", refusal)), got
    assert path.read_bytes() == raw_config, "Inspection rewrote config"


@pytest.mark.parametrize("scope", ["local", "global"])
@pytest.mark.parametrize(
    ("raw_config", "exit_status", "words"),
    [
        pytest.param("a: *{name}\n", 1, "found undefined alias", id="undefined-alias"),
        pytest.param(
            "x: &{name} 1\ny: &{name} 2\n", 0, "found duplicate anchor", id="duplicate-anchor"
        ),
    ],
)
@pytest.mark.parametrize(
    ("name", "shown", "absent"),
    [
        pytest.param(name, shown, absent, id=case)
        for case, name, shown, absent in config_file_cases.ANCHOR_NAMES_SHOWN
    ],
)
def test_an_anchor_name_shows_escaped_once_in_every_reader(
    tmp_path: pathlib.Path,
    scope: str,
    raw_config: str,
    exit_status: int,
    words: str,
    name: str,
    shown: str,
    absent: tuple[str, ...],
) -> None:
    r"""An undefined alias (exit 1) and an anchor given twice (exit 0, one warning) show the
    anchor's name once in a scoped `config list`, the merged one and `status`, in either config
    file, by the config key rule with a control character escaped once: U+202E as `'a\u202eb'`,
    the literal text `\u202e` as `'a\\u202eb'`, and neither shows the other's text or a raw
    control character; a plain name and a quote show as Python quotes them, and a URL up to
    `://`, its password, host and path hidden."""
    text = raw_config.format(name=name).encode()
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: text})

    commands = config_file_cases.config_readers(scope)
    for reader in ("scoped-config-list", "merged-config-list", "status"):
        proc = helpers.run_pivot(root, home, *commands[reader])

        output = proc.stdout + proc.stderr
        assert proc.returncode == exit_status, f"{reader}: {output}"
        assert proc.stderr.count(f"{words} {shown}") == 1, f"{reader}: {proc.stderr}"
        assert [part for part in absent if part in output] == [], f"{reader}: {output}"
        assert paths[scope].read_bytes() == text, f"{reader}: the read rewrote config"
