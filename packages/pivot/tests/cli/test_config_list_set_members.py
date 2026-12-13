from __future__ import annotations

from typing import TYPE_CHECKING, NoReturn

import pytest
import ruamel.yaml.comments

from pivot import config_files, exceptions
from pivot.config import io as config_io
from pivot.remote import config as remote_config
from tests import helpers

if TYPE_CHECKING:
    import pathlib


def _helper_members(path: pathlib.Path) -> list[object]:
    document = config_files.parse_yaml(path.read_bytes(), "src", as_dict=False)
    assert isinstance(document["k"], ruamel.yaml.comments.CommentedSet), "k is no longer a set"
    return list(document["k"])


class _Unwritable(str):
    pass


def _helper_represent_unwritable(representer: object, data: object) -> NoReturn:
    raise AttributeError(f"cannot write {data}")


@pytest.mark.parametrize(
    ("before", "members"),
    [
        pytest.param(b"k: !!set\n  ? [a, b]\n", [("a", "b")], id="block-set"),
        pytest.param(b"k: !!set\n  ? []\n", [()], id="empty-list-member"),
        pytest.param(b"k: !!set {? [a, b]}\n", [("a", "b")], id="flow-set"),
    ],
)
def test_config_set_preserves_list_set_members(
    tmp_path: pathlib.Path, before: bytes, members: list[tuple[str, ...]]
) -> None:
    root, home, paths = helpers.git_project_with_config(tmp_path, {"local": before})
    path = paths["local"]

    result = helpers.run_pivot(root, home, "config", "set", "cache.dir", "y")

    assert (result.returncode, result.stdout, result.stderr) == (
        0,
        "Set cache.dir = y in local config\n",
        "",
    ), "Setting cache.dir failed beside a set with a list member"
    result = helpers.run_pivot(root, home, "config", "get", "cache.dir")
    assert (result.returncode, result.stdout, result.stderr) == (
        0,
        "cache.dir = y (local)\n",
        "",
    ), "The written cache.dir did not read back from local config"
    assert _helper_members(path) == members, "Setting cache.dir changed the set's list member"


def test_config_unset_preserves_list_set_members(tmp_path: pathlib.Path) -> None:
    before = b"k: !!set\n  ? [a, b]\ncache: {dir: x}\n"
    root, home, paths = helpers.git_project_with_config(tmp_path, {"local": before})
    path = paths["local"]

    result = helpers.run_pivot(root, home, "config", "unset", "cache.dir")

    assert (result.returncode, result.stdout, result.stderr) == (
        0,
        "Removed cache.dir from local config\n",
        "",
    ), "Unsetting cache.dir failed beside a set with a list member"
    document = config_files.parse_yaml(path.read_bytes(), "src", as_dict=False)
    assert "cache" not in document, "Unsetting cache.dir left an empty cache mapping"
    assert _helper_members(path) == [("a", "b")], "Unsetting cache.dir changed the set's member"


def test_add_remote_preserves_list_set_members(tmp_path: pathlib.Path) -> None:
    before = b"k: !!set\n  ? [a, b]\n"
    root, home, paths = helpers.git_project_with_config(tmp_path, {"local": before})
    path = paths["local"]

    with config_io.project_bound(root):
        remote_config.add_remote("r", "s3://b/p")

    document = config_files.parse_yaml(path.read_bytes(), "src", as_dict=False)
    assert document["remotes"] == {"r": "s3://b/p"}, "The remote was not added to local config"
    assert _helper_members(path) == [("a", "b")], "Adding a remote changed the set's list member"


def test_config_refuses_mapping_set_member_without_changing_file(tmp_path: pathlib.Path) -> None:
    before = b"k: !!set\n  ? {a: 1}\n"
    root, home, paths = helpers.git_project_with_config(tmp_path, {"local": before})
    path = paths["local"]
    refusal = f"Error: Invalid YAML in {path}: cannot build the value at line 1\n"

    result = helpers.run_pivot(root, home, "config", "set", "cache.dir", "y")

    assert (result.returncode, result.stdout, result.stderr) == (
        1,
        "",
        refusal,
    ), "Setting cache.dir did not refuse the set's unbuildable mapping member"
    assert path.read_bytes() == before, "The refused set command changed the file"
    result = helpers.run_pivot(root, home, "config", "get", "cache.dir")
    assert (result.returncode, result.stdout, result.stderr) == (
        1,
        "",
        refusal,
    ), "Reading cache.dir did not refuse the set's unbuildable mapping member"
    assert path.read_bytes() == before, "The refused get command changed the file"


@pytest.mark.parametrize(
    ("before", "after"),
    [
        pytest.param(
            b"k: !!set\n  ? a\n  ? b\n",
            b"k: !!set\n  ? a\n  ? b\ncache:\n  dir: y\n",
            id="scalar-block-set",
        ),
        pytest.param(
            b"k: !!set {a, b}\n",
            b"k: !!set {a, b}\ncache:\n  dir: y\n",
            id="scalar-flow-set",
        ),
        pytest.param(
            b"# top\nk: !!set  # tag comment\n  ? a  # first\n  # between\n  ? b\n# end\n",
            b"# top\nk: !!set\n          # tag comment\n  ? a  # first\n"
            + b"  # between\n  ? b\n# end\ncache:\n  dir: y\n",
            id="commented-set",
        ),
        pytest.param(
            b"k: &s !!set {a, b}\nj: *s\n",
            b"k: &s !!set {a, b}\nj: *s\ncache:\n  dir: y\n",
            id="anchored-set",
        ),
        pytest.param(
            b"r:\n  x:\n  - !!set {a}\n",
            b"r:\n  x:\n  - !!set {a}\ncache:\n  dir: y\n",
            id="set-in-a-list",
        ),
        pytest.param(b"k: v\n", b"k: v\ncache:\n  dir: y\n", id="no-set"),
    ],
)
def test_config_set_keeps_existing_written_text(
    tmp_path: pathlib.Path, before: bytes, after: bytes
) -> None:
    root, home, paths = helpers.git_project_with_config(tmp_path, {"local": before})
    path = paths["local"]

    result = helpers.run_pivot(root, home, "config", "set", "cache.dir", "y")

    assert (result.returncode, result.stdout, result.stderr) == (
        0,
        "Set cache.dir = y in local config\n",
        "",
    ), "Setting cache.dir failed for a previously writable document"
    assert path.read_bytes() == after, "Setting cache.dir changed the existing serialization"
    result = helpers.run_pivot(root, home, "config", "get", "cache.dir")
    assert (result.returncode, result.stdout, result.stderr) == (
        0,
        "cache.dir = y (local)\n",
        "",
    ), "The written cache.dir did not read back from local config"


def test_config_refuses_representer_attribute_error_without_leaking_file(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = b"token: SEC RET\n"
    root, home, paths = helpers.git_project_with_config(tmp_path, {"local": before})
    path = paths["local"]
    monkeypatch.setitem(
        config_io._ConfigRepresenter.yaml_representers, _Unwritable, _helper_represent_unwritable
    )

    with (
        config_io.project_bound(root),
        pytest.raises(exceptions.ConfigError) as caught,
        config_io.edit_config() as data,
    ):
        data["token"] = _Unwritable(data["token"])

    assert str(caught.value) == (
        f"Cannot write {path} without changing what it means; the file is unchanged"
    ), "The write failure did not give the documented refusal"
    assert caught.value.__cause__ is None and caught.value.__context__ is None, (
        "The refusal retained an exception chain that can expose the file's text"
    )
    assert "SEC RET" not in str(caught.value), "The refusal exposed the file's secret"
    assert path.read_bytes() == before, "The refused representer failure changed the file"
