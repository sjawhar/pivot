"""Config edits must not rewrite an empty YAML pairs value as an ordinary list."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from tests import helpers

if TYPE_CHECKING:
    import pathlib


@pytest.mark.parametrize("scope", ["local", "global"])
@pytest.mark.parametrize(
    ("before", "edit"),
    [
        pytest.param(
            b"foo: !!pairs []\n",
            ("set", "cache.dir", "y"),
            id="set-beside-empty-pairs",
        ),
        pytest.param(
            b"foo: !!pairs []\ncache: {dir: x}\n",
            ("unset", "cache.dir"),
            id="unset-beside-empty-pairs",
        ),
    ],
)
def test_config_edit_refuses_to_change_empty_pairs_to_a_list(
    tmp_path: pathlib.Path, scope: str, before: bytes, edit: tuple[str, ...]
) -> None:
    """An empty pairs value keeps its YAML kind, even though it has no pair items."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: before})
    path = paths[scope]
    options = ("--global",) if scope == "global" else ()

    result = helpers.run_pivot(root, home, "config", *edit, *options)

    refusal = f"Error: Cannot write {path} without changing what it means; the file is unchanged\n"
    assert path.read_bytes() == before, "The edit changed an empty pairs value into a list"
    assert (result.returncode, result.stdout, result.stderr) == (1, "", refusal)
