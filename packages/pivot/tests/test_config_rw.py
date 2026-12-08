import collections.abc
import copy
import os
import pathlib
import stat
import traceback
import tracemalloc
from typing import Any

import pytest
import ruamel.yaml.comments
import ruamel.yaml.error

from pivot import config_files, exceptions, project
from pivot.config import io, models
from tests import helpers
from tests.cli import config_file_cases

# --- parse_dotted_key tests ---


def test_parse_dotted_key_simple() -> None:
    assert config_files.parse_dotted_key("cache.dir") == ["cache", "dir"]


def test_parse_dotted_key_nested() -> None:
    assert config_files.parse_dotted_key("cache.checkout_mode") == ["cache", "checkout_mode"]


def test_parse_dotted_key_top_level() -> None:
    assert config_files.parse_dotted_key("default_remote") == ["default_remote"]


def test_parse_dotted_key_remotes() -> None:
    assert config_files.parse_dotted_key("remotes.origin") == ["remotes", "origin"]


# --- parse_yaml tests ---


@pytest.mark.parametrize(
    ("raw_config", "words"),
    [
        pytest.param(
            config_file_cases.KEY_TWICE_IN_A_NESTED_MAPPING,
            'duplicate key "a" at lines 3 and 4',
            id="duplicate-key",
        ),
        pytest.param(
            config_file_cases.INT_TAGGED_TEXT_HOLDING_A_PASSWORD,
            "cannot build the value at line 1",
            id="value-that-cannot-be-built",
        ),
        pytest.param(
            config_file_cases.REMOTE_NAME_TWICE_THROUGH_A_MERGE,
            'duplicate key "***" at line 1',
            id="remote-name-twice-under-remotes-a-merge-key-gives-the-top-level",
        ),
        pytest.param(
            config_file_cases.REMOTE_NAME_TWICE_IN_AN_ORDERED_MAP,
            'duplicate key "***" at line 2',
            id="remote-name-twice-under-remotes-of-an-ordered-map",
        ),
        pytest.param(
            config_file_cases.REMOTE_NAME_TWICE_MERGED_INTO_REMOTES,
            'duplicate key "***" at line 1',
            id="remote-name-twice-in-a-mapping-a-merge-key-inside-remotes-gives-it",
        ),
        pytest.param(
            config_file_cases.REMOTE_NAME_TWICE_MERGED_INTO_REMOTES_BY_AN_ALIAS,
            'duplicate key "***" at line 1',
            id="remote-name-twice-in-a-mapping-a-merge-key-inside-remotes-names-by-an-alias",
        ),
        pytest.param(
            config_file_cases.REMOTE_NAME_TWICE_IN_AN_ORDERED_MAP_MERGED_INTO_REMOTES,
            'duplicate key "***" at line 1',
            id="remote-name-twice-in-an-ordered-map-a-merge-key-inside-remotes-gives-it",
        ),
        pytest.param(
            b"remotes: {<<: [{a: s3://good/z},"
            + b" !!omap [{'u:pw@h': s3://good/x}, {'u:pw@h': s3://good/y}]]}\n",
            'duplicate key "***" at line 1',
            id="remote-name-twice-in-an-ordered-map-a-merge-list-inside-remotes-holds",
        ),
        pytest.param(
            config_file_cases.REMOTE_NAME_TWICE_IN_A_LIST_OF_A_MERGE_LIST_INSIDE_REMOTES,
            'duplicate key "***" at line 1',
            id="remote-name-twice-in-a-mapping-a-list-of-a-merge-list-inside-remotes-holds",
        ),
        pytest.param(
            config_file_cases.REMOTE_NAME_TWICE_IN_AN_ORDERED_MAP_IN_A_LIST_OF_A_MERGE_LIST,
            'duplicate key "***" at line 1',
            id="remote-name-twice-in-an-ordered-map-a-list-of-a-merge-list-inside-remotes-holds",
        ),
        pytest.param(
            config_file_cases.REMOTE_NAME_TWICE_IN_A_LIST_OF_THE_TOP_LEVEL_S_MERGE_LIST,
            'duplicate key "***" at line 1',
            id="remote-name-twice-under-remotes-of-a-mapping-a-list-of-the-top-level-s-merge-list-holds",
        ),
        pytest.param(
            config_file_cases.REMOTE_NAME_TWICE_IN_AN_ORDERED_MAP_IN_A_LIST_OF_THE_TOP_LEVEL_S_MERGE_LIST,
            'duplicate key "***" at line 1',
            id="remote-name-twice-under-remotes-of-an-ordered-map-a-list-of-the-top-level-s-merge-list-holds",
        ),
        pytest.param(
            b"<<: [[{x: {remotes: {'a:b': 1, 'a:b': 2}}}]]\n",
            'duplicate key "a:b" at line 1',
            id="key-twice-under-remotes-below-a-top-level-key-by-the-key-rule",
        ),
        pytest.param(
            config_file_cases.REMOTE_NAME_TWICE_MERGED_INTO_AN_ORDERED_MAP_AT_REMOTES,
            'duplicate key "***" at line 1',
            id="remote-name-twice-in-a-mapping-an-entry-of-an-ordered-map-at-remotes-merges",
        ),
        pytest.param(
            config_file_cases.REMOTE_NAME_TWICE_IN_A_LIST_OF_A_LIST_AT_REMOTES,
            'duplicate key "***" at line 1',
            id="remote-name-twice-in-a-mapping-a-list-of-a-list-at-remotes-holds",
        ),
        pytest.param(
            b"remotes: [{x: {'a:b': 1, 'a:b': 2}}]\n",
            'duplicate key "a:b" at line 1',
            id="key-twice-under-a-key-of-a-mapping-a-list-at-remotes-holds-by-the-key-rule",
        ),
        pytest.param(
            b"foo: !!omap\n- a: 's3://u:SEC RET@b/x'\n- a: !!int 's3://u:SEC RET@b/y'\n",
            'duplicate key "a" at lines 2 and 3',
            id="ordered-map-key-twice-refused-before-its-second-value-is-built",
        ),
        pytest.param(
            b"foo: !!omap\n- a: !!int 's3://u:SEC RET@b/x'\n- a: 1\n",
            "cannot build the value at line 2",
            id="ordered-map-value-that-cannot-be-built-refused-before-a-later-key-twice",
        ),
        pytest.param(
            b"foo: !!omap\n- a: 1\n- !!str a: 2\n- [x]\n",
            'duplicate key "a" at lines 2 and 3',
            id="ordered-map-key-twice-refused-before-a-later-entry-that-is-not-a-mapping",
        ),
        pytest.param(
            b"foo: !!omap\n- a: 1\n- [x]\n- b: !!int 's3://u:SEC RET@b/y'\n",
            "cannot build the value at line 1",
            id="ordered-map-entry-not-a-mapping-refused-before-a-later-value-that-cannot-be-built",
        ),
    ],
)
def test_parse_yaml_refuses_bytes_in_words_whose_error_chain_shows_no_value(
    raw_config: bytes, words: str
) -> None:
    """Bytes, as `parse_config_yaml` passes them for `pivot import`, holding a key twice (a
    remote name of the top level's `remotes` masked, also where a merge key, a list of its merge
    list at any depth or an ordered map gives it, and in a mapping or an ordered map a merge key
    inside it gives it or its merge list holds, at any depth of lists, but a key of a `remotes`
    below a top-level key by the key rule) or a value YAML cannot build: the error gives the
    words alone, and its cause is an error holding those words, so the chain a traceback prints
    shows no value, and no text of the failure that showed it. An ordered map refuses its entries
    in their order, each key held twice before its value is built, and an entry that is not a
    one-entry mapping before any later entry is built."""
    with pytest.raises(exceptions.ConfigError) as exc_info:
        config_files.parse_yaml(raw_config, "remote config", as_dict=False)

    assert str(exc_info.value) == f"Invalid YAML in remote config: {words}"
    assert str(exc_info.value.__cause__) == words, exc_info.value.__cause__
    printed = "".join(traceback.format_exception(exc_info.value))
    hidden = ("SEC RET", "pw@h", "original value", "int()")
    assert [part for part in hidden if part in printed] == [], printed


# An alias that names no anchor, by a name holding a password
_UNDEFINED_URL_ALIAS = "foo: *s3://u:wJalr/K7MDENG@bucket/x\n"


@pytest.mark.parametrize(
    ("stream", "words"),
    [
        pytest.param(
            _UNDEFINED_URL_ALIAS.encode(),
            "found undefined alias 's3://***'\n" + '  in "<file>", line 1, column 6',
            id="undefined-alias-in-bytes",
        ),
        pytest.param(
            _UNDEFINED_URL_ALIAS,
            "found undefined alias 's3://***'\n" + '  in "<file>", line 1, column 6',
            id="undefined-alias-in-text",
        ),
        pytest.param(
            b"foo: [1, 2\n",
            'while parsing a flow sequence\n  in "<file>", line 1, column 6\n'
            + "expected ',' or ']', but got '<stream end>'\n"
            + '  in "<file>", line 2, column 1',
            id="parser-error-in-bytes",
        ),
    ],
)
def test_parse_yaml_marks_an_error_in_bytes_or_text_by_line_and_column_alone(
    stream: bytes | str, words: str
) -> None:
    """Bytes, as `parse_config_yaml` passes them for `pivot import`, and text are read as a file
    is: an error keeps the parser's or composer's words, each mark naming a line and column and
    showing no line of the stream, so an undefined alias shows by the config key rule alone,
    with no part of the name that rule hides."""
    with pytest.raises(exceptions.ConfigError) as exc_info:
        config_files.parse_yaml(stream, "remote config", as_dict=False)

    assert str(exc_info.value) == f"Invalid YAML in remote config: {words}"
    printed = "".join(traceback.format_exception(exc_info.value))
    assert [part for part in ("wJalr", "K7MDENG", "foo: ") if part in printed] == [], printed


def test_parse_yaml_warns_of_an_anchor_given_twice_in_bytes_by_line_and_column_alone() -> None:
    """An anchor that bytes give twice warns once, its name by the config key rule and each
    occurrence by its line and column, showing no line of the stream."""
    with pytest.warns(ruamel.yaml.error.ReusedAnchorWarning) as caught:
        data = config_files.parse_yaml(
            b"a: &s3://u:wJalr/K7MDENG@bucket/x 1\nb: &s3://u:wJalr/K7MDENG@bucket/x 2\n",
            "remote config",
            as_dict=True,
        )

    assert data == {"a": 1, "b": 2}
    assert [str(warning.message) for warning in caught] == [
        "\nfound duplicate anchor 's3://***'\n"
        + 'first occurrence   in "<file>", line 1, column 4\n'
        + 'second occurrence   in "<file>", line 2, column 4'
    ]


def test_parse_yaml_reads_a_str_tagged_key_as_its_text_at_every_depth() -> None:
    """A key tagged `!!str` is read as its text, a `str`: at the top level, in a nested mapping,
    in a mapping inside a list and as a set member. A value tagged `!!str` and a key under a tag
    YAML does not define keep their tag."""
    data = config_files.parse_yaml(
        b"!!str a:\n"
        + b"  !!str b: {!!str c: 1}\n"
        + b"  l: [{!!str d: 2}]\n"
        + b"  s: !!set {!!str e: null}\n"
        + b"  v: !!str x\n"
        + b"  !custom t: 3\n",
        "test",
        as_dict=True,
    )

    nested = data["a"]
    assert [type(key) for key in data] == [str], data
    assert [type(key) for key in nested["b"]] == [str], nested
    assert [type(key) for key in nested["l"][0]] == [str], nested
    assert [type(key) for key in nested["s"]] == [str], nested
    assert list(nested)[:4] == ["b", "l", "s", "v"], nested
    assert [type(key) for key in list(nested)[:4]] == [str, str, str, str], nested
    assert isinstance(list(nested)[4], ruamel.yaml.comments.TaggedScalar), nested
    assert isinstance(nested["v"], ruamel.yaml.comments.TaggedScalar), nested


def test_parse_yaml_reads_a_str_tagged_ordered_map_key_as_its_text_at_every_depth() -> None:
    """A key tagged `!!str` of an ordered map (`!!omap`) is read as its text, a `str`: at the top
    level and in an ordered map inside it, each entry in its place. A key with no tag reads as
    before; a value tagged `!!str`, a key under a tag YAML does not define and a `!!str` scalar
    that an alias names as a key and that is also a value keep their tag where they are values or
    tagged keys."""
    data = config_files.parse_yaml(
        b"!!omap\n"
        + b"- !!str a: 1\n"
        + b"- b: !!omap [{c: 2}, {!!str d: 3}, {e: !!str x}]\n"
        + b"- v: &k !!str k\n"
        + b"- *k : 4\n"
        + b"- !custom t: 5\n",
        "test",
        as_dict=False,
    )

    keys = list(data)
    assert keys[:4] == ["a", "b", "v", "k"], data
    assert [type(key) for key in keys[:4]] == [str, str, str, str], data
    assert isinstance(keys[4], ruamel.yaml.comments.TaggedScalar), data
    assert [(type(key), key) for key in data["b"]] == [(str, "c"), (str, "d"), (str, "e")], data
    assert [data["a"], data["b"]["c"], data["b"]["d"], data["k"]] == [1, 2, 3, 4], data
    assert isinstance(data["b"]["e"], ruamel.yaml.comments.TaggedScalar), data
    assert isinstance(data["v"], ruamel.yaml.comments.TaggedScalar), data


def test_parse_yaml_reads_a_str_tagged_pair_key_as_its_text_and_keeps_each_repeated_pair() -> None:
    """A key tagged `!!str` of pairs (`!!pairs`) is read as its text, a `str`, and pairs keep a
    key they repeat, with or without the tag, each pair in its place; a value tagged `!!str` and a
    key under a tag YAML does not define keep their tag."""
    data = config_files.parse_yaml(
        b"p: !!pairs [{!!str a: 1}, {a: 2}, {!!str a: 3}, {b: !!str x}, {!custom c: 4}]\n",
        "test",
        as_dict=True,
    )

    pairs = data["p"]
    assert [(type(key), key, value) for key, value in pairs[:3]] == [
        (str, "a", 1),
        (str, "a", 2),
        (str, "a", 3),
    ], pairs
    assert pairs[3][0] == "b", pairs
    assert isinstance(pairs[3][1], ruamel.yaml.comments.TaggedScalar), pairs
    assert isinstance(pairs[4][0], ruamel.yaml.comments.TaggedScalar), pairs
    assert len(pairs) == 5, pairs


# --- get_nested / set_nested / unset_nested tests ---


def test_get_nested_returns_value() -> None:
    data = {"cache": {"dir": "/tmp/cache"}}
    result = config_files.get_nested(data, ["cache", "dir"])
    assert result == "/tmp/cache"


def test_get_nested_returns_sentinel_for_missing_key() -> None:
    data = {"cache": {"dir": "/tmp/cache"}}
    result = config_files.get_nested(data, ["cache", "nonexistent"])
    assert result is config_files.NOT_FOUND


def test_get_nested_returns_sentinel_for_missing_parent() -> None:
    data = {"cache": {"dir": "/tmp/cache"}}
    result = config_files.get_nested(data, ["nonexistent", "key"])
    assert result is config_files.NOT_FOUND


def test_get_nested_top_level() -> None:
    data = {"default_remote": "origin"}
    result = config_files.get_nested(data, ["default_remote"])
    assert result == "origin"


def test_set_nested_creates_value() -> None:
    data: dict[str, object] = {}
    io.set_nested(data, ["cache", "dir"], "/tmp/cache")
    assert data == {"cache": {"dir": "/tmp/cache"}}


def test_set_nested_creates_intermediate_dicts() -> None:
    data: dict[str, object] = {}
    io.set_nested(data, ["a", "b", "c"], "value")
    assert data == {"a": {"b": {"c": "value"}}}


def test_set_nested_overwrites_existing() -> None:
    data: dict[str, Any] = {"cache": {"dir": "/old"}}
    io.set_nested(data, ["cache", "dir"], "/new")
    assert data["cache"]["dir"] == "/new"


def test_set_nested_top_level() -> None:
    data: dict[str, object] = {}
    io.set_nested(data, ["default_remote"], "origin")
    assert data == {"default_remote": "origin"}


def test_unset_nested_removes_key() -> None:
    data: dict[str, object] = {"cache": {"dir": "/tmp", "mode": "hardlink"}}
    removed = io.unset_nested(data, ["cache", "dir"])
    assert removed is True
    assert data == {"cache": {"mode": "hardlink"}}


def test_unset_nested_removes_empty_parents() -> None:
    data: dict[str, object] = {"cache": {"dir": "/tmp"}}
    removed = io.unset_nested(data, ["cache", "dir"])
    assert removed is True
    assert data == {}


def test_unset_nested_returns_false_for_missing() -> None:
    data: dict[str, object] = {"cache": {"dir": "/tmp"}}
    removed = io.unset_nested(data, ["cache", "nonexistent"])
    assert removed is False


def test_unset_nested_top_level() -> None:
    data: dict[str, object] = {"default_remote": "origin", "other": "value"}
    removed = io.unset_nested(data, ["default_remote"])
    assert removed is True
    assert data == {"other": "value"}


def _helper_edited_config(text: str) -> dict[str, Any]:
    """``text`` as an edit reads a config file: ruamel's mappings, each merge key kept."""
    return config_files.require_mapping(
        config_files.parse_yaml(text, "test", as_dict=False), "test"
    )


@pytest.mark.parametrize(
    "keys",
    [
        pytest.param([], id="empty"),
        pytest.param(["remotes", "backup"], id="absent"),
        pytest.param(["default_remote", "x"], id="below-a-value"),
    ],
)
def test_unset_nested_whose_first_path_is_absent_removes_no_further_path(keys: list[str]) -> None:
    """An empty or absent first key path returns False and removes nothing, not even a further
    path that ``data`` holds."""
    data: dict[str, object] = {"remotes": {"origin": "s3://b/p"}, "default_remote": "origin"}

    removed = io.unset_nested(data, keys, ["remotes", "origin"], ["default_remote"])

    assert removed is False
    assert data == {"remotes": {"origin": "s3://b/p"}, "default_remote": "origin"}


def test_unset_nested_skips_each_further_path_that_is_empty_or_absent() -> None:
    """A further key path that is empty, or that ``data`` does not hold, removes nothing; the
    first path is removed as it is alone."""
    data: dict[str, object] = {"cache": {"dir": "/tmp", "mode": "hardlink"}, "other": "value"}

    removed = io.unset_nested(data, ["cache", "dir"], [], ["missing"], ["other", "x"])

    assert removed is True
    assert data == {"cache": {"mode": "hardlink"}, "other": "value"}


def test_unset_nested_removes_independent_paths_and_keeps_the_rest() -> None:
    """Further key paths that ``data`` holds are removed with the first, each with every parent
    it leaves empty; every other entry stays."""
    data: dict[str, object] = {
        "cache": {"dir": "/tmp", "mode": "hardlink"},
        "remotes": {"origin": "s3://b/p"},
        "default_remote": "origin",
        "other": "value",
    }

    removed = io.unset_nested(data, ["remotes", "origin"], ["default_remote"], ["cache", "dir"])

    assert removed is True
    assert data == {"cache": {"mode": "hardlink"}, "other": "value"}


@pytest.mark.parametrize(
    ("text", "paths", "expected"),
    [
        pytest.param(
            "base: &b {default_remote: backup}\n<<: *b\ndefault_remote: origin\n",
            [["default_remote"], ["default_remote"]],
            {"base": {"default_remote": "backup"}, "default_remote": "backup"},
            id="path-given-twice-removes-the-own-key-once",
        ),
        pytest.param(
            "x: &m {k: 1, j: 2}\ny: *m\n",
            [["x", "k"], ["y", "k"]],
            {"x": {"j": 2}, "y": {"j": 2}},
            id="paths-through-two-aliases-remove-the-key-once",
        ),
        pytest.param(
            "base: &b {origin: s3://good/x, backup: s3://good/y}\nremotes: {<<: *b}\n"
            + "default_remote: origin\n",
            [["remotes", "origin"], ["default_remote"]],
            {
                "base": {"origin": "s3://good/x", "backup": "s3://good/y"},
                "remotes": {"backup": "s3://good/y"},
            },
            id="inherited-key-stays-removed-beside-an-own-key-of-another-mapping",
        ),
        pytest.param(
            "base: &b {default_remote: origin}\n<<: *b\nremotes: {origin: s3://good/x}\n",
            [["remotes", "origin"], ["default_remote"]],
            {"base": {"default_remote": "origin"}},
            id="inherited-key-stays-removed-beside-the-emptied-mapping-it-holds",
        ),
        pytest.param(
            "remotes: {origin: s3://good/x, backup: s3://good/y}\nother: value\n",
            [["remotes", "origin"], ["remotes"]],
            {"other": "value"},
            id="path-to-a-mapping-another-path-passes-removes-it-whole",
        ),
    ],
)
def test_unset_nested_removes_every_path_once_before_forming_the_merges(
    text: str, paths: list[list[str]], expected: dict[str, object]
) -> None:
    """Every key path is removed before the mappings that merge others are formed, once: a path
    given twice, or through two aliases of one mapping, removes its key once, so an own key goes
    and the value its merge key gives takes its place, and a path to a mapping that another path
    passes removes it whole. A key a mapping only inherits stays removed beside another path's
    removal, of a key of another mapping or of the emptied mapping the same mapping holds."""
    data = _helper_edited_config(text)

    removed = io.unset_nested(data, *paths)

    assert removed is True
    assert data == expected


# --- load_config_file tests ---


def test_load_config_file_missing_returns_empty(tmp_path: pathlib.Path) -> None:
    result = io.load_config_file(tmp_path / "nonexistent.yaml")
    assert result == {}


def test_load_config_file_parses_yaml(tmp_path: pathlib.Path) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text("cache:\n  dir: /tmp/cache\n")

    result = io.load_config_file(config_file)

    assert result == {"cache": {"dir": "/tmp/cache"}}


def test_load_config_file_empty_returns_empty(tmp_path: pathlib.Path) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text("")

    result = io.load_config_file(config_file)

    assert result == {}


# --- edit_config tests (replaces save_config_file tests) ---


def test_edit_config_creates_file(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    (tmp_path / ".pivot").mkdir()

    with io.edit_config(models.ConfigScope.LOCAL) as data:
        data["cache"] = {"dir": "/tmp"}

    config_file = tmp_path / ".pivot" / "config.yaml"
    assert config_file.exists()
    content = config_file.read_text()
    assert "cache:" in content
    assert "dir:" in content


def test_edit_config_creates_parent_dirs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    monkeypatch.setattr(
        io, "get_local_config_path", lambda: tmp_path / "nested" / "dir" / "config.yaml"
    )

    with io.edit_config(models.ConfigScope.LOCAL) as data:
        data["key"] = "value"

    config_file = tmp_path / "nested" / "dir" / "config.yaml"
    assert config_file.exists()


def test_edit_config_preserves_comments(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    (tmp_path / ".pivot").mkdir()

    config_file = tmp_path / ".pivot" / "config.yaml"
    config_file.write_text("# Important comment\ncache:\n  dir: /old\n")

    with io.edit_config(models.ConfigScope.LOCAL) as data:
        data["cache"]["dir"] = "/new"

    content = config_file.read_text()
    assert "# Important comment" in content
    assert "/new" in content


@pytest.mark.parametrize("scope", [models.ConfigScope.LOCAL, models.ConfigScope.GLOBAL])
@pytest.mark.parametrize(
    ("edit", "arguments"),
    [
        pytest.param(io.set_config_value, ("cache.dir", "/new"), id="set"),
        pytest.param(io.unset_config_value, ("cache.dir",), id="unset"),
    ],
)
def test_config_edit_refuses_pairs_with_doubling_aliases_in_bounded_memory(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    scope: models.ConfigScope,
    edit: collections.abc.Callable[..., object],
    arguments: tuple[str, ...],
) -> None:
    """`config set` and `config unset` refuse a 20-level doubling graph in pairs, peaking below
    4 MiB, and leave the file unchanged."""
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    monkeypatch.setattr(config_files, "get_global_config_path", lambda: tmp_path / "global.yaml")
    (tmp_path / ".pivot").mkdir()
    config_file = io.get_config_path(scope)
    before = config_file_cases.DOUBLING_CHAIN_OF_20_LEVELS_IN_PAIRS + b"cache: {dir: /old}\n"
    config_file.write_bytes(before)

    tracemalloc.start()
    try:
        with pytest.raises(exceptions.ConfigError) as exc_info:
            edit(*arguments, scope=scope)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert config_file.read_bytes() == before, "The refused edit changed the file"
    assert str(exc_info.value) == (
        f"Cannot write {config_file} without changing what it means; the file is unchanged"
    )
    assert peak < 4 * 1024 * 1024, f"Refusing a 20-level pairs graph peaked at {peak:,} bytes"


# --- get_merged_config tests ---


def test_get_merged_config_returns_defaults_when_no_files(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    (tmp_path / ".pivot").mkdir()
    monkeypatch.setattr(config_files, "get_global_config_path", lambda: tmp_path / "global.yaml")

    result = io.get_merged_config()

    assert result.cache.dir == ".pivot/cache"
    assert result.core.max_workers == -2


def test_get_merged_config_local_overrides_global(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    (tmp_path / ".pivot").mkdir()

    global_file = tmp_path / "global.yaml"
    global_file.write_text("core:\n  max_workers: 4\n")
    monkeypatch.setattr(config_files, "get_global_config_path", lambda: global_file)

    local_file = tmp_path / ".pivot" / "config.yaml"
    local_file.write_text("core:\n  max_workers: 8\n")

    result = io.get_merged_config()

    assert result.core.max_workers == 8


def test_get_merged_config_global_overrides_defaults(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    (tmp_path / ".pivot").mkdir()

    global_file = tmp_path / "global.yaml"
    global_file.write_text("display:\n  precision: 3\n")
    monkeypatch.setattr(config_files, "get_global_config_path", lambda: global_file)

    result = io.get_merged_config()

    assert result.display.precision == 3


def test_get_merged_config_merges_sections(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    (tmp_path / ".pivot").mkdir()

    global_file = tmp_path / "global.yaml"
    global_file.write_text("cache:\n  dir: /global/cache\n")
    monkeypatch.setattr(config_files, "get_global_config_path", lambda: global_file)

    local_file = tmp_path / ".pivot" / "config.yaml"
    local_file.write_text("core:\n  max_workers: 4\n")

    result = io.get_merged_config()

    assert result.cache.dir == "/global/cache"
    assert result.core.max_workers == 4


# --- get_config_value tests ---


def test_get_config_value_returns_local_value(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    (tmp_path / ".pivot").mkdir()
    monkeypatch.setattr(config_files, "get_global_config_path", lambda: tmp_path / "global.yaml")

    local_file = tmp_path / ".pivot" / "config.yaml"
    local_file.write_text("cache:\n  dir: /local/cache\n")

    value, source = io.get_config_value("cache.dir")

    assert value == "/local/cache"
    assert source == models.ConfigSource.LOCAL


def test_get_config_value_returns_global_value(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    (tmp_path / ".pivot").mkdir()

    global_file = tmp_path / "global.yaml"
    global_file.write_text("display:\n  precision: 3\n")
    monkeypatch.setattr(config_files, "get_global_config_path", lambda: global_file)

    value, source = io.get_config_value("display.precision")

    assert value == 3
    assert source == models.ConfigSource.GLOBAL


def test_get_config_value_returns_default_value(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    (tmp_path / ".pivot").mkdir()
    monkeypatch.setattr(config_files, "get_global_config_path", lambda: tmp_path / "global.yaml")

    value, source = io.get_config_value("core.max_workers")

    assert value == -2
    assert source == models.ConfigSource.DEFAULT


def test_get_config_value_returns_none_for_unknown(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    (tmp_path / ".pivot").mkdir()
    monkeypatch.setattr(config_files, "get_global_config_path", lambda: tmp_path / "global.yaml")

    value, source = io.get_config_value("unknown.key")

    assert value is None
    assert source == models.ConfigSource.UNKNOWN


# --- set_config_value tests ---


def test_set_config_value_creates_local_file(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    (tmp_path / ".pivot").mkdir()
    monkeypatch.setattr(config_files, "get_global_config_path", lambda: tmp_path / "global.yaml")

    io.set_config_value("cache.dir", "/custom/cache", scope=models.ConfigScope.LOCAL)

    local_file = tmp_path / ".pivot" / "config.yaml"
    assert local_file.exists()
    content = local_file.read_text()
    assert "/custom/cache" in content


def test_set_config_value_creates_global_file(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    (tmp_path / ".pivot").mkdir()

    global_file = tmp_path / ".config" / "pivot" / "config.yaml"
    monkeypatch.setattr(config_files, "get_global_config_path", lambda: global_file)

    io.set_config_value("display.precision", 3, scope=models.ConfigScope.GLOBAL)

    assert global_file.exists()


def test_set_config_value_updates_existing(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    (tmp_path / ".pivot").mkdir()
    monkeypatch.setattr(config_files, "get_global_config_path", lambda: tmp_path / "global.yaml")

    local_file = tmp_path / ".pivot" / "config.yaml"
    local_file.write_text("cache:\n  dir: /old\n")

    io.set_config_value("cache.dir", "/new", scope=models.ConfigScope.LOCAL)

    content = local_file.read_text()
    assert "/new" in content
    assert "/old" not in content


def test_set_config_value_sets_remotes(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    (tmp_path / ".pivot").mkdir()
    monkeypatch.setattr(config_files, "get_global_config_path", lambda: tmp_path / "global.yaml")

    io.set_config_value("remotes.origin", "s3://my-bucket/cache", scope=models.ConfigScope.LOCAL)

    local_file = tmp_path / ".pivot" / "config.yaml"
    content = local_file.read_text()
    assert "origin" in content
    assert "s3://my-bucket/cache" in content


def test_a_save_never_makes_a_private_config_readable_through_its_new_file(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The new file a save renames over a 0o600 config is created at 0o600, not at 0o666 under
    the umask, so no other user can open it while the save writes it."""
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    (tmp_path / ".pivot").mkdir()
    local_file = tmp_path / ".pivot" / "config.yaml"
    local_file.write_text("cache:\n  dir: /old\n")
    local_file.chmod(0o600)
    created_modes = list[int]()
    real_fchmod = os.fchmod

    def recording_fchmod(fd: int, mode: int) -> None:
        created_modes.append(stat.S_IMODE(os.fstat(fd).st_mode))
        real_fchmod(fd, mode)

    monkeypatch.setattr(os, "fchmod", recording_fchmod)
    with helpers.umask(0o022):
        io.set_config_value("cache.dir", "/new", scope=models.ConfigScope.LOCAL)

    assert created_modes == [0o600]
    assert stat.S_IMODE(local_file.stat().st_mode) == 0o600


# --- unset_config_value tests ---


def test_unset_config_value_removes_key(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    (tmp_path / ".pivot").mkdir()
    monkeypatch.setattr(config_files, "get_global_config_path", lambda: tmp_path / "global.yaml")

    local_file = tmp_path / ".pivot" / "config.yaml"
    local_file.write_text("cache:\n  dir: /custom\n")

    removed, notices = io.unset_config_value("cache.dir", scope=models.ConfigScope.LOCAL)

    assert removed is True
    assert notices == []
    content = local_file.read_text()
    assert "/custom" not in content


def test_unset_config_value_returns_false_for_missing(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    (tmp_path / ".pivot").mkdir()
    monkeypatch.setattr(config_files, "get_global_config_path", lambda: tmp_path / "global.yaml")

    removed, notices = io.unset_config_value("cache.dir", scope=models.ConfigScope.LOCAL)

    assert removed is False
    assert notices == []


def test_unset_config_value_cleans_empty_sections(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    (tmp_path / ".pivot").mkdir()
    monkeypatch.setattr(config_files, "get_global_config_path", lambda: tmp_path / "global.yaml")

    local_file = tmp_path / ".pivot" / "config.yaml"
    local_file.write_text("cache:\n  dir: /custom\nother: value\n")

    io.unset_config_value("cache.dir", scope=models.ConfigScope.LOCAL)

    content = local_file.read_text()
    assert "cache:" not in content
    assert "other: value" in content


# --- deep_merge tests ---


def test_deep_merge_combines_dicts() -> None:
    base = {"a": 1, "b": {"c": 2}}
    override = {"b": {"d": 3}, "e": 4}

    result = io.deep_merge(base, override)

    assert result == {"a": 1, "b": {"c": 2, "d": 3}, "e": 4}


def test_deep_merge_override_wins() -> None:
    base = {"a": 1}
    override = {"a": 2}

    result = io.deep_merge(base, override)

    assert result == {"a": 2}


def test_deep_merge_changes_neither_input_and_shares_every_value_it_does_not_merge() -> None:
    """`deep_merge` changes neither input: it builds a new dict for each mapping both sides
    hold, at every level, and shares every other value as it is, not a copy: a list (one side
    or both), a scalar, and a mapping only one side holds."""
    base: dict[str, Any] = {
        "a": {"b": {"c": 1, "l": [1, [2]]}, "only_base": {"k": 1}},
        "l": [3],
        "s": "x",
    }
    override: dict[str, Any] = {
        "a": {"b": {"d": 2, "l": [4]}, "only_override": {"k": 2}},
        "l": [5, {"m": 6}],
        "t": "y",
    }
    base_before = copy.deepcopy(base)
    override_before = copy.deepcopy(override)

    result = io.deep_merge(base, override)

    assert base == base_before, base
    assert override == override_before, override
    assert result == {
        "a": {
            "b": {"c": 1, "l": [4], "d": 2},
            "only_base": {"k": 1},
            "only_override": {"k": 2},
        },
        "l": [5, {"m": 6}],
        "s": "x",
        "t": "y",
    }, result
    assert result is not base and result is not override, result
    assert result["a"] is not base["a"] and result["a"] is not override["a"], result
    assert result["a"]["b"] is not base["a"]["b"], result
    assert result["a"]["b"] is not override["a"]["b"], result
    assert result["l"] is override["l"], result
    assert result["a"]["b"]["l"] is override["a"]["b"]["l"], result
    assert result["a"]["only_base"] is base["a"]["only_base"], result
    assert result["a"]["only_override"] is override["a"]["only_override"], result


def test_deep_merge_refuses_mappings_both_sides_chain_1000_levels_deep_at_the_override_s_line(
    tmp_path: pathlib.Path,
) -> None:
    """Mappings both sides hold at `target`, which aliases chain 1,000 levels deep, pass Python's
    recursion limit as `deep_merge` merges them: given the file `override` was read from, it
    refuses them in the words of a value YAML cannot build, naming that file and the line where
    `override`'s `target` starts (`l999`, line 1001)."""
    source = tmp_path / "config.yaml"
    chains = {prefix: config_file_cases.mappings_chained(prefix, 1000) for prefix in ("g", "l")}
    base = config_files.parse_yaml(chains["g"], "base", as_dict=True)
    override = config_files.parse_yaml(chains["l"], source, as_dict=True)

    with pytest.raises(exceptions.ConfigError) as exc_info:
        io.deep_merge(base, override, source=source)

    assert str(exc_info.value) == f"Invalid YAML in {source}: cannot build the value at line 1001"


def test_deep_merge_merges_mappings_both_sides_chain_100_levels_deep_into_new_dicts(
    tmp_path: pathlib.Path,
) -> None:
    """Control: mappings both sides hold at `target`, which aliases chain 100 levels deep, merge
    within Python's recursion limit, given the file `override` was read from: a new dict at each
    level, each holding `k` but the last, which holds `v: 1`, and neither input changes."""
    chains = {prefix: config_file_cases.mappings_chained(prefix, 100) for prefix in ("g", "l")}
    base = config_files.parse_yaml(chains["g"], "base", as_dict=True)
    override = config_files.parse_yaml(chains["l"], "override", as_dict=True)
    base_before = copy.deepcopy(base)
    override_before = copy.deepcopy(override)

    result = io.deep_merge(base, override, source=tmp_path / "config.yaml")

    assert base == base_before, "deep_merge changed base"
    assert override == override_before, "deep_merge changed override"
    merged, base_level, override_level = result["target"], base["target"], override["target"]
    for level in range(99, 0, -1):
        assert merged is not base_level, f"Level {level} is base's"
        assert merged is not override_level, f"Level {level} is override's"
        assert list(merged) == ["k"], f"Level {level} holds {list(merged)}"
        merged, base_level, override_level = merged["k"], base_level["k"], override_level["k"]
    assert merged is not base_level, "The last level is base's"
    assert merged is not override_level, "The last level is override's"
    assert merged == {"v": 1}, merged


def test_deep_merge_without_a_source_lets_a_recursion_overflow_go_on() -> None:
    """Mappings both sides hold at `target`, which aliases chain 1,000 levels deep, merged with
    no file to name, pass Python's recursion limit as a `RecursionError`, which `deep_merge`
    lets go on."""
    chains = {prefix: config_file_cases.mappings_chained(prefix, 1000) for prefix in ("g", "l")}
    base = config_files.parse_yaml(chains["g"], "base", as_dict=True)
    override = config_files.parse_yaml(chains["l"], "override", as_dict=True)

    with pytest.raises(RecursionError):
        io.deep_merge(base, override)


def test_deep_merge_merges_each_pair_of_mappings_once_into_one_new_dict() -> None:
    """Both sides hold under `foo` mappings whose aliases double at each level
    (`config_file_cases.mappings_doubled`), so one pair of mappings stands under `foo` and at
    `x` and `y` of the next level's pair: `deep_merge` merges each pair once, into one new dict
    that each place of the pair holds, neither side's, and neither input changes."""
    raw_config = config_file_cases.mappings_doubled(3)
    base = config_files.parse_yaml(raw_config, "base", as_dict=True)
    override = config_files.parse_yaml(raw_config, "override", as_dict=True)
    base_before = copy.deepcopy(base)
    override_before = copy.deepcopy(override)

    merged = io.deep_merge(base, override)["foo"]

    assert base == base_before, "deep_merge changed base"
    assert override == override_before, "deep_merge changed override"
    for name in ("m0", "m1", "m2"):
        assert merged[name] is not base["foo"][name], f"`{name}` is base's"
        assert merged[name] is not override["foo"][name], f"`{name}` is override's"
    assert merged["m0"] == {"v": 1}, merged["m0"]
    for name, below in (("m1", "m0"), ("m2", "m1")):
        assert merged[name]["x"] is merged[below], f"`{name}.x` merged `{below}` again"
        assert merged[name]["y"] is merged[below], f"`{name}.y` merged `{below}` again"


@pytest.mark.parametrize(
    ("base_value", "override_value", "expected"),
    [
        pytest.param({}, {}, {}, id="both-empty"),
        pytest.param({}, {"o": 2}, {"o": 2}, id="empty-base"),
        pytest.param({"b": 1}, {}, {"b": 1}, id="empty-override"),
        pytest.param(
            {"v": 1, "b": 1}, {"v": 2, "o": 2}, {"v": 2, "b": 1, "o": 2}, id="both-nonempty"
        ),
    ],
)
def test_deep_merge_reuses_the_dict_it_merged_a_pair_into_an_empty_one_too(
    base_value: dict[str, int], override_value: dict[str, int], expected: dict[str, int]
) -> None:
    """One pair of mappings both sides hold at `x` and at `y` is merged once, into one new dict
    both keys hold, override's values winning, also when that dict is empty."""
    base = {"x": base_value, "y": base_value}
    override = {"x": override_value, "y": override_value}

    result = io.deep_merge(base, override)

    assert result == {"x": expected, "y": expected}, result
    assert result["x"] is result["y"], "The pair was merged twice"
    assert result["x"] is not base_value, "The merged dict is base's"
    assert result["x"] is not override_value, "The merged dict is override's"


def test_deep_merge_merges_each_distinct_pair_into_a_dict_of_its_own() -> None:
    """Pairs of mappings both sides hold that differ in a side, in order, or in an object of
    equal value are each merged into a new dict of their own, the pair's override winning, while
    a pair given again reuses its dict: `a` then `b` twice, `a` then a mapping equal to `b`, `b`
    then `a`, and `c` then `b`."""
    a = {"v": 1, "a": 1}
    b = {"v": 2, "b": 2}
    b_equal = {"v": 2, "b": 2}
    c = {"v": 3}
    base = {"ab": a, "ab_again": a, "ab_equal": a, "ba": b, "cb": c}
    override = {"ab": b, "ab_again": b, "ab_equal": b_equal, "ba": a, "cb": b}

    result = io.deep_merge(base, override)

    assert result == {
        "ab": {"v": 2, "a": 1, "b": 2},
        "ab_again": {"v": 2, "a": 1, "b": 2},
        "ab_equal": {"v": 2, "a": 1, "b": 2},
        "ba": {"v": 1, "b": 2, "a": 1},
        "cb": {"v": 2, "b": 2},
    }, result
    assert result["ab_again"] is result["ab"], "The pair `a`, `b` was merged twice"
    distinct = [result[key] for key in ("ab", "ab_equal", "ba", "cb")]
    assert len({id(merged) for merged in distinct}) == len(distinct), "Two pairs share a dict"
    inputs = (a, b, b_equal, c)
    assert not any(merged is value for merged in distinct for value in inputs), "An input's dict"
    assert inputs == ({"v": 1, "a": 1}, {"v": 2, "b": 2}, {"v": 2, "b": 2}, {"v": 3}), inputs


def test_deep_merge_merges_a_pair_anew_in_each_call() -> None:
    """A pair of mappings both sides hold, which one call of `deep_merge` merges once, is merged
    anew by the next call with the same inputs: no call reuses a dict an earlier call made."""
    a = {"v": 1}
    b = {"v": 2}
    base = {"x": a, "y": a}
    override = {"x": b, "y": b}

    first = io.deep_merge(base, override)
    second = io.deep_merge(base, override)

    assert second == first == {"x": {"v": 2}, "y": {"v": 2}}, second
    assert second["x"] is second["y"], "The second call merged the pair twice"
    assert second["x"] is not first["x"], "The second call reused the first call's dict"
