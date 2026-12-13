"""Shared config fixtures and related variants used by config command tests."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from tests import helpers

if TYPE_CHECKING:
    import pathlib
    import subprocess


def timed_read(
    root: pathlib.Path, home: pathlib.Path, command: tuple[str, ...]
) -> subprocess.CompletedProcess[str]:
    """A CLI read with a hard deadline as well as the spec's ten-second pass limit."""
    start = time.monotonic()
    proc = helpers.run_pivot(root, home, *command, timeout=30)
    took = time.monotonic() - start
    assert took < 10, f"{command} took {took:.1f} s"
    return proc


def config_readers(scope: str, key: str = "core.state_dir") -> dict[str, tuple[str, ...]]:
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


def lists_chained(levels: int) -> str:
    """``levels`` lists under `x`, each holding the one before it by an alias: `a0` holds `1` on
    line 2, and `a<n>` starts on line `n + 2`, so the last list nests ``levels`` deep."""
    return "x:\n  a0: &a0 [1]\n" + "".join(
        f"  a{level}: &a{level} [*a{level - 1}]\n" for level in range(1, levels)
    )


def mappings_chained(prefix: str, levels: int) -> str:
    """``levels`` mappings under `<prefix>anchors`, each holding the one before it at `k` by an
    alias: `<prefix>0` holds `v: 1` on line 2, and `<prefix><n>` starts on line `n + 2`; then the
    last as the value of `target`, on the next line, so `target` nests ``levels`` deep."""
    return (
        f"{prefix}anchors:\n  {prefix}0: &{prefix}0 {{v: 1}}\n"
        + "".join(
            f"  {prefix}{level}: &{prefix}{level} {{k: *{prefix}{level - 1}}}\n"
            for level in range(1, levels)
        )
        + f"target: *{prefix}{levels - 1}\n"
    )


def mappings_doubled(levels: int) -> str:
    """``levels`` mappings under `foo`, a key the model ignores: `m0` holds `v: 1`, and each
    `m<n>` after it holds `m<n - 1>` by aliases at `x` and at `y`, so the file grows by one line
    a level and `m<n>` holds 2^n paths to `m0`."""
    return "foo:\n  m0: &m0 {v: 1}\n" + "".join(
        f"  m{level}: &m{level} {{x: *m{level - 1}, y: *m{level - 1}}}\n"
        for level in range(1, levels)
    )


def chain_in_pairs(prefix: str, first: str, held: str, levels: int) -> str:
    """``levels`` values, each the value of a pair of `p: !!pairs` (line 1): `<prefix>0` holds
    ``first`` on line 2, and `<prefix><n>` on line `n + 2` holds ``held`` with each `<previous>`
    an alias of the value before it. The scoped read keeps a pair's value as the file read it, so
    only an alias outside `p` makes that read walk the chain."""
    return f"p: !!pairs\n  - {prefix}0: &{prefix}0 {first}\n" + "".join(
        f"  - {prefix}{level}: &{prefix}{level} "
        + held.replace("<previous>", f"*{prefix}{level - 1}")
        + "\n"
        for level in range(1, levels)
    )


SINGLE_LISTS_IN_PAIRS = (
    chain_in_pairs("a", "[1]", "[<previous>]", 1000) + "cache:\n  dir: *a999\n"
).encode()


TIMESTAMPS = b"remotes:\n  a: 2026-01-01T00:00:00Z\nfoo: 2026-01-01T00:00:00Z\n"
URL_KEY_RESOURCES = b"resources:\n  'https://someuser@h': 1\n"
URL_KEYS_AT_TOP_AND_IN_A_LIST = (
    b"'https://someuser@h': 1\nresources:\n  a: [{'https://someuser@h': 2}]\n"
)
# A set and a mapping inside a value, each holding a key under a tag YAML does not define, which
# ruamel reads as a `TaggedScalar`, and the same under the text tag `!!str`
TAGGED_KEYS_INSIDE_A_VALUE = (
    b"resources: {inner: [!!set {!custom 's3://u:SEC RET@b/x': null}],"
    + b" b: [{!custom 's3://u:SEC RET@b/y': 1}]}\n"
)
STR_TAGGED_KEYS_INSIDE_A_VALUE = (
    b"resources: {inner: [!!set {!!str 's3://u:SEC RET@b/x': null}],"
    + b" b: [{!!str 's3://u:SEC RET@b/y': 1}]}\n"
)
TAGGED_DEFAULT_REMOTE_KEY = b"!custom default_remote: origin\n"
# One mapping that two keys hold by an alias: shared, it holds no key that leads back to it
SHARED_MAPPING = b"d: &d {a: 1}\nx: *d\ny: *d\n"
# A key held twice by a mapping below the top level, at lines 3 and 4
KEY_TWICE_IN_A_NESTED_MAPPING = b"foo:\n  b: 2\n  a: 1\n  a: 3\n"
# A text holding a password under the tag `!!int`, which YAML cannot build as a number
INT_TAGGED_TEXT_HOLDING_A_PASSWORD = b"foo: !!int 's3://u:SEC RET@b/x'\n"
# A remote name that holds a password, twice under the `remotes` the top level gets through a
# merge key, under the `remotes` of a top level that is an ordered map, in a mapping a merge key
# inside `remotes` gives it, in that mapping under a key of its own that the merge key names by an
# alias, in an ordered map a merge key inside `remotes` gives it, and in a mapping and in an
# ordered map inside a list that such a merge key's list holds, which ruamel builds before it
# refuses to merge a list; then under the `remotes` of a mapping and of an ordered map inside a
# list that the top level's merge list holds; then in a mapping that an entry of an ordered map
# that is `remotes` merges, and in a mapping inside a list inside a list that is `remotes`
REMOTE_NAME_TWICE_THROUGH_A_MERGE = (
    b"<<: {remotes: {'u:pw@h': s3://good/x, 'u:pw@h': s3://good/y}}\n"
)
REMOTE_NAME_TWICE_IN_AN_ORDERED_MAP = (
    b"--- !!omap\n- remotes: {'u:pw@h': s3://good/x, 'u:pw@h': s3://good/y}\n"
)
REMOTE_NAME_TWICE_MERGED_INTO_REMOTES = (
    b"remotes: {<<: {'u:pw@h': s3://good/x, 'u:pw@h': s3://good/y}}\n"
)
REMOTE_NAME_TWICE_MERGED_INTO_REMOTES_BY_AN_ALIAS = (
    b"m: &m {'u:pw@h': s3://good/x, 'u:pw@h': s3://good/y}\nremotes: {<<: *m}\n"
)
REMOTE_NAME_TWICE_IN_AN_ORDERED_MAP_MERGED_INTO_REMOTES = (
    b"remotes: {<<: !!omap [{'u:pw@h': s3://good/x}, {'u:pw@h': s3://good/y}]}\n"
)
REMOTE_NAME_TWICE_IN_A_LIST_OF_A_MERGE_LIST_INSIDE_REMOTES = (
    b"remotes: {<<: [[{'u:pw@h': s3://good/x, 'u:pw@h': s3://good/y}]]}\n"
)
REMOTE_NAME_TWICE_IN_AN_ORDERED_MAP_IN_A_LIST_OF_A_MERGE_LIST = (
    b"remotes: {<<: [[!!omap [{'u:pw@h': s3://good/x}, {'u:pw@h': s3://good/y}]]]}\n"
)
REMOTE_NAME_TWICE_IN_A_LIST_OF_THE_TOP_LEVEL_S_MERGE_LIST = (
    b"<<: [[{remotes: {'u:pw@h': s3://good/x, 'u:pw@h': s3://good/y}}]]\n"
)
REMOTE_NAME_TWICE_IN_AN_ORDERED_MAP_IN_A_LIST_OF_THE_TOP_MERGE_LIST = (
    b"<<: [[!!omap [{remotes: {'u:pw@h': s3://good/x, 'u:pw@h': s3://good/y}}]]]\n"
)
REMOTE_NAME_TWICE_MERGED_INTO_AN_ORDERED_MAP_AT_REMOTES = (
    b"remotes: !!omap [{<<: {'u:pw@h': s3://good/x, 'u:pw@h': s3://good/y}}]\n"
)
REMOTE_NAME_TWICE_IN_A_LIST_OF_A_LIST_AT_REMOTES = (
    b"remotes: [[{'u:pw@h': s3://good/x, 'u:pw@h': s3://good/y}]]\n"
)
# A text of 10,000 characters under the anchor `s`, then under `foo` a key that is a list of 50
# aliases of that text, at line 3 and again at line 5: built whole, the key holds 500,000
# characters, so a message that writes it is 50 times the file's size
_LONG_TEXT = "x" * 10_000
_LIST_OF_ALIASES = "[" + ", ".join(["*s"] * 50) + "]"
LIST_KEY_OF_A_LONG_TEXT_TWICE = (
    f"s: &s {_LONG_TEXT}\nfoo:\n  ? {_LIST_OF_ALIASES}\n  : 1\n  ? {_LIST_OF_ALIASES}\n  : 2\n"
).encode()
# The same file with a key that is a mapping holding one alias of the text
MAPPING_KEY_OF_A_LONG_TEXT_TWICE = (
    f"s: &s {_LONG_TEXT}\nfoo:\n  ? {{a: *s}}\n  : 1\n  ? {{a: *s}}\n  : 2\n"
).encode()
# A part of the text, which no message of these files shows
LONG_TEXT_PART = _LONG_TEXT[:100]


def _doubling_chain(levels: int) -> str:
    """A list of ``levels`` lists, each holding the one before it twice through aliases: no mapping
    or list that holds itself, and 2^``levels`` paths through the aliases."""
    return (
        "[&a0 [x, x], "
        + ", ".join(f"&a{level} [*a{level - 1}, *a{level - 1}]" for level in range(1, levels))
        + "]"
    )


# The chain of 40 lists, about 750 bytes, under a key the model ignores, under a remote, at
# `cache.dir`, at a resource and as a checkout mode; the chain of 20 lists at `cache.dir`; and
# the chain of 20 lists in a pair of pairs under `foo`
_DOUBLING_CHAIN = _doubling_chain(40)
DOUBLING_CHAIN_UNDER_FOO = f"cache: {{dir: /tmp/c}}\nfoo: {_DOUBLING_CHAIN}\n".encode()
DOUBLING_CHAIN_UNDER_REMOTES = (
    f"cache: {{dir: /tmp/c}}\nremotes: {{origin: {_DOUBLING_CHAIN}}}\n".encode()
)
DOUBLING_CHAIN_AT_CACHE_DIR = f"cache: {{dir: {_DOUBLING_CHAIN}}}\n".encode()
DOUBLING_CHAIN_AT_A_RESOURCE = f"resources: {{a: {_DOUBLING_CHAIN}}}\n".encode()
DOUBLING_CHAIN_AT_A_CHECKOUT_MODE_ITEM = f"cache: {{checkout_mode: [{_DOUBLING_CHAIN}]}}\n".encode()
DOUBLING_CHAIN_OF_20_LEVELS_AT_CACHE_DIR = f"cache: {{dir: {_doubling_chain(20)}}}\n".encode()
DOUBLING_CHAIN_OF_20_LEVELS_IN_PAIRS = f"foo: !!pairs [{{a: {_doubling_chain(20)}}}]\n".encode()

# Anchor names, by case: each name, the text the undefined-alias error and the duplicate-anchor
# warning show for it (by the config key rule, a control character escaped once, quoted as
# Python quotes text), and the texts no output may hold. U+202E shows `'a\u202eb'`, neither raw
# nor with its backslash escaped again; the literal text `\u202e` shows its backslash escaped,
# `'a\\u202eb'`, never U+202E's text; a plain name and a quote show as Python quotes them; and a
# URL shows up to `://`, its password, host and path hidden.
ANCHOR_NAMES_SHOWN = (
    ("control-character", "a\u202eb", "'a\\u202eb'", ("\u202e", "'a\\\\u202eb'")),
    ("literal-backslash-text", "a\\u202eb", "'a\\\\u202eb'", ("\u202e", "'a\\u202eb'")),
    ("plain", "plain", "'plain'", ()),
    ("quote", "a'b", '"a\'b"', ()),
    ("url", "s3://u:wJalr/K7MDENG@bucket/x", "'s3://***'", ("wJalr", "K7MDENG", "bucket/x")),
)
