"""A refused config value that is a tagged scalar, or a list or mapping that holds one, fails each
command that reads the merged config with one `Error` line that shows the value by its kind alone,
never its text or its tag. A refused list that repeats only a scalar shows the scalar at each
alias. Each test names the case it checks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from tests import helpers

if TYPE_CHECKING:
    import pathlib

# The merged readers of rows 53h to 53j
_STATUS_AND_MERGED_LIST = [
    pytest.param(("status",), id="status"),
    pytest.param(("config", "list"), id="merged-config-list"),
]

# Parts of the tagged values of rows 53h and 53i that no output may show: a password holding a
# space, a tag that is a URL holding a password, and a password under an explicit `!!str`
_TAGGED_VALUE_PARTS = ("SEC RET", "wJalr", "K7MDENG", "t/ok")
_TEXT_RULE = "expected Input should be a valid string"


@pytest.mark.parametrize("args", _STATUS_AND_MERGED_LIST)
@pytest.mark.parametrize("scope", ["local", "global"])
@pytest.mark.parametrize(
    ("raw_config", "clause"),
    [
        pytest.param(
            b"cache: {dir: !custom 's3://u:SEC RET@b/x'}\n",
            f"Invalid config cache.dir in {{file}}: a tagged value; {_TEXT_RULE}",
            id="tagged-scalar",
        ),
        pytest.param(
            b"cache: {dir: !<s3://u:wJalr/K7MDENG@bucket/x> 1}\n",
            f"Invalid config cache.dir in {{file}}: a tagged value; {_TEXT_RULE}",
            id="scalar-under-a-url-tag",
        ),
        pytest.param(
            b"core: {max_workers: !!str 's3://u:t/ok@b/x'}\n",
            "Invalid config core.max_workers in {file}: a tagged value; "
            + "expected Input should be a valid integer",
            id="str-tagged-scalar",
        ),
        pytest.param(
            b"cache: {dir: [!custom 's3://u:SEC RET@b/x']}\n",
            f"Invalid config cache.dir in {{file}}: a list; {_TEXT_RULE}",
            id="list-holding-a-tagged-scalar",
        ),
        pytest.param(
            b"cache: {dir: {nested: !<s3://u:wJalr/K7MDENG@bucket/x> 1}}\n",
            f"Invalid config cache.dir in {{file}}: a mapping; {_TEXT_RULE}",
            id="mapping-holding-a-tagged-scalar",
        ),
    ],
)
def test_a_refused_tagged_value_shows_by_its_kind(
    tmp_path: pathlib.Path, args: tuple[str, ...], scope: str, raw_config: bytes, clause: str
) -> None:
    """Rows 53h and 53i: a refused value that is a tagged scalar, one under an explicit `!!str`
    or under a tag that is itself a URL included, shows as `a tagged value`, and a refused list
    or mapping that holds one shows as `a list` or `a mapping`: no text and no tag of it shows,
    in `status` and the merged `config list`, for the project file and the global file alike."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: raw_config})
    path = paths[scope]

    proc = helpers.run_pivot(root, home, *args)

    output = proc.stdout + proc.stderr
    refusal = f"Error: {clause.format(file=path)}\n"
    assert (proc.returncode, proc.stdout, proc.stderr) == (1, "", refusal), output
    assert [part for part in _TAGGED_VALUE_PARTS if part in output] == [], output
    assert path.read_bytes() == raw_config, "The read rewrote config"


# Row 53j: a refused list of a 1,000-character text and 99 aliases of it, a 1,416-byte file
_LONG_TEXT = "x" * 1000
_LIST_REPEATING_ONE_TEXT = ("cache: {dir: [&x " + _LONG_TEXT + ", *x" * 99 + "]}\n").encode()


@pytest.mark.parametrize("args", _STATUS_AND_MERGED_LIST)
@pytest.mark.parametrize("scope", ["local", "global"])
def test_a_refused_list_that_repeats_only_a_scalar_shows_the_scalar_at_each_alias(
    tmp_path: pathlib.Path, args: tuple[str, ...], scope: str
) -> None:
    """Row 53j: a refused list that repeats only a scalar, through aliases, keeps the form it
    has with no tag: the scalar in full at each alias, 100 times, not the list's kind."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: _LIST_REPEATING_ONE_TEXT})
    path = paths[scope]

    proc = helpers.run_pivot(root, home, *args)

    output = proc.stdout + proc.stderr
    shown = "[" + ", ".join([repr(_LONG_TEXT)] * 100) + "]"
    refusal = f"Error: Invalid config cache.dir in {path}: {shown}; {_TEXT_RULE}\n"
    assert (proc.returncode, proc.stdout, proc.stderr) == (1, "", refusal), output
    assert proc.stderr.count(_LONG_TEXT) == 100, len(proc.stderr)
