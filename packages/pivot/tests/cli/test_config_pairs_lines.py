from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from pivot import config_files
from tests import helpers
from tests.cli import config_file_cases

if TYPE_CHECKING:
    import pathlib


def _helper_pair_entries() -> str:
    """A thousand one-pair entries whose list values form a chain through anchors."""
    return "  - k0: &a0 [1]\n" + "".join(
        f"  - k{level}: &a{level} [*a{level - 1}]\n" for level in range(1, 1000)
    )


_NESTED_PAIRS = ("z: 1\na:\n  b: !!pairs\n" + _helper_pair_entries()).encode()
_PAIRS_AFTER_ANOTHER_VALUE = ("z: 1\na:\n  c: 1\n  b: !!pairs\n" + _helper_pair_entries()).encode()
_SEPARATE_TAG_PAIRS = ("z: 1\np:\n  !!pairs\n" + _helper_pair_entries()).encode()
_CACHE_DIR_PAIRS = ("cache:\n  dir: !!pairs\n" + _helper_pair_entries()).encode()
_ALIASED_CACHE_DIR_PAIRS = (
    "z: 1\nx: &p !!pairs\n" + _helper_pair_entries() + "cache:\n  dir: *p\n"
).encode()


@pytest.mark.parametrize("scope", ["local", "global"])
@pytest.mark.parametrize(
    ("raw_config", "lines"),
    [
        pytest.param(
            _NESTED_PAIRS,
            {"scoped-config-list": 3, "scoped-config-list-json": 3},
            id="row1-nested-pairs",
        ),
        pytest.param(
            _PAIRS_AFTER_ANOTHER_VALUE,
            {"scoped-config-list-json": 3},
            id="row2-json-keeps-top-level-value-line",
        ),
        pytest.param(
            _SEPARATE_TAG_PAIRS,
            {"scoped-config-list": 3, "scoped-config-list-json": 3},
            id="row3-tag-not-key-or-first-entry",
        ),
    ],
)
def test_scoped_list_refuses_deep_pairs_at_the_value_line(
    tmp_path: pathlib.Path, scope: str, raw_config: bytes, lines: dict[str, int]
) -> None:
    """Pairs start at their tag; JSON still names the containing top-level value's line."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: raw_config})
    path = paths[scope]
    readers = config_file_cases.config_readers(scope)

    procs = {
        reader: helpers.run_pivot(root, home, *readers[reader], timeout=30) for reader in lines
    }

    assert path.read_bytes() == raw_config, "The read rewrote config"
    got = {reader: (proc.returncode, proc.stdout, proc.stderr) for reader, proc in procs.items()}
    assert got == {
        reader: (1, "", f"Error: Invalid YAML in {path}: cannot build the value at line {line}\n")
        for reader, line in lines.items()
    }


@pytest.mark.parametrize(
    ("raw_config", "readers"),
    [
        pytest.param(
            _CACHE_DIR_PAIRS,
            (
                "scoped-config-get",
                "scoped-config-get-json",
                "merged-config-get",
                "merged-config-get-json",
            ),
            id="row4-cache-dir-pairs",
        ),
        pytest.param(
            _ALIASED_CACHE_DIR_PAIRS,
            ("scoped-config-get", "scoped-config-get-json"),
            id="row4a-anchor-not-alias-line",
        ),
    ],
)
def test_config_get_refuses_deep_pairs_at_the_tag_or_anchor_line(
    tmp_path: pathlib.Path, raw_config: bytes, readers: tuple[str, ...]
) -> None:
    """A get names the pairs node's line, including when cache.dir is only its alias."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {"local": raw_config})
    path = paths["local"]
    commands = config_file_cases.config_readers("local", "cache.dir")

    procs = {
        reader: helpers.run_pivot(root, home, *commands[reader], timeout=30) for reader in readers
    }

    assert path.read_bytes() == raw_config, "The read rewrote config"
    got = {reader: (proc.returncode, proc.stdout, proc.stderr) for reader, proc in procs.items()}
    refusal = f"Error: Invalid YAML in {path}: cannot build the value at line 2\n"
    assert got == dict.fromkeys(readers, (1, "", refusal))


# Keeping the chain outside the pairs leaves just one path through the refused value. Putting
# all the anchors inside the pairs would instead trigger the repeated-container presentation.
_RESOURCE_PAIRS = (
    "chain:\n- &a0 [1]\n"
    + "".join(f"- &a{level} [*a{level - 1}]\n" for level in range(1, 1000))
    + "resources:\n  a: !!pairs\n  - k: *a999\n"
).encode()


@pytest.mark.parametrize("scope", ["local", "global"])
def test_merged_reads_refuse_resource_pairs_at_their_tag_line(
    tmp_path: pathlib.Path, scope: str
) -> None:
    """Row 5: validation's too-deep refusal names the resource's pairs, not its nested list."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: _RESOURCE_PAIRS})
    pipeline = root / "pipeline.py"
    pipeline.write_text(helpers.one_stage_pipeline_code("test", "process"))
    path = paths[scope]
    readers = config_file_cases.config_readers(scope)
    prefixes = {
        "merged-config-list": "",
        "merged-config-list-json": "",
        "status": f"Discovered {pipeline}\n",
    }

    procs = {
        reader: helpers.run_pivot(root, home, *readers[reader], timeout=30) for reader in prefixes
    }

    assert path.read_bytes() == _RESOURCE_PAIRS, "The read rewrote config"
    got = {reader: (proc.returncode, proc.stdout, proc.stderr) for reader, proc in procs.items()}
    refusal = f"Error: Invalid YAML in {path}: cannot build the value at line 1003\n"
    assert got == {reader: (1, "", prefix + refusal) for reader, prefix in prefixes.items()}


_GLOBAL_STATE_DIR_PAIRS = ("core:\n  state_dir: !!pairs\n" + _helper_pair_entries()).encode()


def test_ignored_global_state_dir_pairs_keep_their_line_and_warning(tmp_path: pathlib.Path) -> None:
    """Row 6: displaying ignored global pairs keeps the warning and names the tag line."""
    root, home, paths = helpers.git_project_with_config(
        tmp_path, {"global": _GLOBAL_STATE_DIR_PAIRS}
    )
    path = paths["global"]
    readers = config_file_cases.config_readers("global")
    selected = ("merged-config-list", "merged-config-get", "merged-config-get-json")

    procs = {
        reader: helpers.run_pivot(root, home, *readers[reader], timeout=30) for reader in selected
    }

    assert path.read_bytes() == _GLOBAL_STATE_DIR_PAIRS, "The read rewrote config"
    got = {reader: (proc.returncode, proc.stdout, proc.stderr) for reader, proc in procs.items()}
    warning = f"core.state_dir in {path} is ignored; set it in {paths['local']}\n"
    refusal = f"Error: Invalid YAML in {path}: cannot build the value at line 2\n"
    assert got == dict.fromkeys(selected, (1, "", warning + refusal))


@pytest.mark.parametrize(
    ("scope", "raw_config", "lines"),
    [
        *(
            pytest.param(
                scope,
                _NESTED_PAIRS.replace(b" !!pairs", b"", 1),
                {"scoped-config-list": 4, "scoped-config-list-json": 3},
                id=f"row7-row1-ordinary-list-{scope}",
            )
            for scope in ("local", "global")
        ),
        *(
            pytest.param(
                scope,
                _SEPARATE_TAG_PAIRS.replace(b"!!pairs", b"", 1),
                {"scoped-config-list": 4, "scoped-config-list-json": 4},
                id=f"row7-row3-ordinary-list-{scope}",
            )
            for scope in ("local", "global")
        ),
        pytest.param(
            "local",
            _CACHE_DIR_PAIRS.replace(b" !!pairs", b"", 1),
            {
                "scoped-config-get": 3,
                "scoped-config-get-json": 3,
                "merged-config-get": 3,
                "merged-config-get-json": 3,
            },
            id="row7-row4-ordinary-list-local",
        ),
    ],
)
def test_ordinary_lists_keep_their_first_entry_line(
    tmp_path: pathlib.Path, scope: str, raw_config: bytes, lines: dict[str, int]
) -> None:
    """Removing the pairs tag keeps an ordinary list's first dash, not its key, as its line."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: raw_config})
    path = paths[scope]
    readers = config_file_cases.config_readers(scope, "cache.dir")

    procs = {
        reader: helpers.run_pivot(root, home, *readers[reader], timeout=30) for reader in lines
    }

    assert path.read_bytes() == raw_config, "The read rewrote config"
    got = {reader: (proc.returncode, proc.stdout, proc.stderr) for reader, proc in procs.items()}
    assert got == {
        reader: (1, "", f"Error: Invalid YAML in {path}: cannot build the value at line {line}\n")
        for reader, line in lines.items()
    }


# Captured from unchanged source at 0edf9c16: these are the CLI's full shallow-pairs outputs,
# not renderings computed from the parsed value or the intended line-recording implementation.
@pytest.mark.parametrize(("scope", "edit_options"), [("local", ()), ("global", ("--global",))])
@pytest.mark.parametrize(
    ("raw_config", "key", "listed", "listed_json"),
    [
        pytest.param(
            b"foo: !!pairs\n- a: 1\n- a: 2\ncache:\n  dir: x\n",
            "foo",
            "cache.dir = x ({scope})\nfoo = ('a', 1), ('a', 2) ({scope})\n",
            '{\n  "foo": [\n    [\n      "a",\n      1\n    ],\n'
            + '    [\n      "a",\n      2\n    ]\n  ],\n  "cache": {\n    "dir": "x"\n  }\n}\n',
            id="row8-repeated-foo-pairs",
        ),
        pytest.param(
            b"remotes: !!pairs\n- origin: s3://b/x\n- origin: s3://b/y\ncache:\n  dir: x\n",
            "remotes",
            "cache.dir = x ({scope})\nremotes = a list ({scope})\n",
            '{\n  "remotes": "a list",\n  "cache": {\n    "dir": "x"\n  }\n}\n',
            id="row8-repeated-remotes-pairs",
        ),
    ],
)
def test_shallow_repeated_pairs_keep_base_output_and_refuse_edits_without_changing_bytes(
    tmp_path: pathlib.Path,
    scope: str,
    edit_options: tuple[str, ...],
    raw_config: bytes,
    key: str,
    listed: str,
    listed_json: str,
) -> None:
    """Pair order, duplicate keys, presentation and set/unset refusals stay as at the base."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: raw_config})
    path = paths[scope]
    readers = config_file_cases.config_readers(scope, key)
    commands = {
        reader: readers[reader]
        for reader in (
            "scoped-config-list",
            "scoped-config-list-json",
            "scoped-config-get",
            "scoped-config-get-json",
            "merged-config-get",
            "merged-config-get-json",
        )
    }
    commands["set"] = ("config", "set", "core.max_workers", "2", *edit_options)
    commands["unset"] = ("config", "unset", "cache.dir", *edit_options)
    got = dict[str, tuple[int, str, str]]()

    for reader, command in commands.items():
        proc = helpers.run_pivot(root, home, *command, timeout=30)
        got[reader] = (proc.returncode, proc.stdout, proc.stderr)
        assert path.read_bytes() == raw_config, f"{reader} changed the pairs file"

    refusal = f"Error: Cannot write {path} without changing what it means; the file is unchanged\n"
    get_refusal = f"Error: Unknown config key: '{key}'\n"
    assert got == {
        "scoped-config-list": (0, listed.format(scope=scope), ""),
        "scoped-config-list-json": (0, listed_json, ""),
        "scoped-config-get": (1, "", get_refusal),
        "scoped-config-get-json": (1, "", get_refusal),
        "merged-config-get": (1, "", get_refusal),
        "merged-config-get-json": (1, "", get_refusal),
        "set": (1, "", refusal),
        "unset": (1, "", refusal),
    }


def test_pairs_aliases_share_the_anchor_line_without_changing_pair_equality() -> None:
    """Pairs at different source lines still compare as ordered lists with duplicate keys."""
    data = config_files.parse_yaml(
        b"z: 1\np: &p !!pairs\n- a: 1\n- a: 2\nalias: *p\nq:\n  !!pairs\n  - a: 1\n  - a: 2\n",
        "pairs.yaml",
        as_dict=True,
    )

    assert isinstance(data["p"], config_files.Pairs)
    assert data["p"] is data["alias"], "The alias did not keep the pairs object"
    assert data["p"] == data["q"] == [("a", 1), ("a", 2)]
    assert tuple(config_files.value_line(data[key]) for key in ("p", "alias", "q")) == (2, 2, 7)
