from typing import Any

import pytest

from pivot import config_files
from pivot.config import io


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
