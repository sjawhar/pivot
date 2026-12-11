from __future__ import annotations

import json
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


def _helper_assert_refusals(
    tmp_path: pathlib.Path, scope: str, raw_config: bytes, lines: dict[str, int]
) -> None:
    """Each reader in ``lines`` refuses the file at its line, and none rewrites the file."""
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


def _helper_assert_kind_outputs(
    tmp_path: pathlib.Path, scope: str, raw_config: bytes, outputs: dict[str, str]
) -> None:
    """Each reader shows the exact kind output with its scope, without rewriting the file."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: raw_config})
    path = paths[scope]
    readers = config_file_cases.config_readers(scope, "cache.dir")

    procs = {
        reader: helpers.run_pivot(root, home, *readers[reader], timeout=30) for reader in outputs
    }

    assert path.read_bytes() == raw_config, "The read rewrote config"
    got = {reader: (proc.returncode, proc.stdout, proc.stderr) for reader, proc in procs.items()}
    assert got == {
        reader: (0, output.replace("{scope}", scope), "") for reader, output in outputs.items()
    }


@pytest.mark.parametrize("scope", ["local", "global"])
@pytest.mark.parametrize(
    ("raw_config", "outputs"),
    [
        pytest.param(
            _NESTED_PAIRS,
            {
                "scoped-config-list": "a.b = a list ({scope})\nz = 1 ({scope})\n",
                "scoped-config-list-json": json.dumps({"z": 1, "a": {"b": "a list"}}, indent=2)
                + "\n",
            },
            id="row1-nested-pairs",
        ),
        pytest.param(
            _PAIRS_AFTER_ANOTHER_VALUE,
            {
                "scoped-config-list-json": json.dumps(
                    {"z": 1, "a": {"c": 1, "b": "a list"}}, indent=2
                )
                + "\n",
            },
            id="row2-json-pairs-after-another-value",
        ),
        pytest.param(
            _SEPARATE_TAG_PAIRS,
            {
                "scoped-config-list": "p = a list ({scope})\nz = 1 ({scope})\n",
                "scoped-config-list-json": json.dumps({"z": 1, "p": "a list"}, indent=2) + "\n",
            },
            id="row3-separate-tag-pairs",
        ),
    ],
)
def test_scoped_list_shows_deep_doubled_pairs_by_kind(
    tmp_path: pathlib.Path, scope: str, raw_config: bytes, outputs: dict[str, str]
) -> None:
    """Scoped listings show the doubled pairs by kind, including under nested keys."""
    _helper_assert_kind_outputs(tmp_path, scope, raw_config, outputs)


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
            id="row4a-aliased-cache-dir-pairs",
        ),
    ],
)
def test_config_get_shows_deep_doubled_pairs_by_kind(
    tmp_path: pathlib.Path, raw_config: bytes, readers: tuple[str, ...]
) -> None:
    """Scoped and merged gets show doubled pairs by kind, through their alias too."""
    shown = "cache.dir = a list (local)\n"
    shown_json = json.dumps({"key": "cache.dir", "value": "a list", "source": "local"}) + "\n"
    outputs: dict[str, str] = {
        "scoped-config-get": shown,
        "merged-config-get": shown,
        "scoped-config-get-json": shown_json,
        "merged-config-get-json": shown_json,
    }
    _helper_assert_kind_outputs(
        tmp_path, "local", raw_config, {reader: outputs[reader] for reader in readers}
    )


# Keeping the chain outside the pairs leaves just one path through the refused value. Putting
# all the anchors inside the pairs would instead trigger the repeated-container presentation.
_RESOURCE_PAIRS = (
    "chain:\n- &a0 [1]\n"
    + "".join(f"- &a{level} [*a{level - 1}]\n" for level in range(1, 1000))
    + "resources:\n  a: !!pairs\n  - k: *a999\n"
).encode()


# The same anchor chain, but p is top-level so both formats must use the pairs' own line.
_SCOPED_CHAIN = _RESOURCE_PAIRS.partition(b"resources:\n")[0]
_SCOPED_NON_DOUBLED_PAIRS = _SCOPED_CHAIN + b"p: !!pairs\n- k: *a999\n"


@pytest.mark.parametrize("scope", ["local", "global"])
def test_scoped_list_refuses_non_doubled_pairs_at_line_1002(
    tmp_path: pathlib.Path, scope: str
) -> None:
    """Only the last alias is inside p, so its non-doubled value still refuses at its tag."""
    _helper_assert_refusals(
        tmp_path,
        scope,
        _SCOPED_NON_DOUBLED_PAIRS,
        {"scoped-config-list": 1002, "scoped-config-list-json": 1002},
    )


@pytest.mark.parametrize("scope", ["local", "global"])
def test_scoped_list_shows_the_same_chain_without_pairs_by_kind(
    tmp_path: pathlib.Path, scope: str
) -> None:
    """Without p, the same chain lists by kind rather than refusing before the pairs."""
    _helper_assert_kind_outputs(
        tmp_path,
        scope,
        _SCOPED_CHAIN,
        {
            "scoped-config-list": "chain = a list ({scope})\n",
            "scoped-config-list-json": json.dumps({"chain": "a list"}, indent=2) + "\n",
        },
    )


@pytest.mark.parametrize("scope", ["local", "global"])
def test_merged_reads_refuse_resource_pairs_at_their_tag_line(
    tmp_path: pathlib.Path, scope: str
) -> None:
    """Validation's too-deep refusal names the resource's pairs, not its nested list."""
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


def test_ignored_global_state_dir_pairs_show_by_kind_with_their_warning(
    tmp_path: pathlib.Path,
) -> None:
    """Ignored global pairs show by kind with the warning, source and invalid-state label."""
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
    listed = procs["merged-config-list"]
    assert (listed.returncode, listed.stderr) == (0, warning)
    assert [line for line in listed.stdout.splitlines() if line.startswith("core.state_dir")] == [
        "core.state_dir = a list (global, ignored) invalid: core.state_dir must be a path"
    ]
    shown = "core.state_dir = a list (global, ignored)\n"
    shown_json = (
        json.dumps({"key": "core.state_dir", "value": "a list", "source": "global, ignored"}) + "\n"
    )
    assert got["merged-config-get"] == (0, shown, warning)
    assert got["merged-config-get-json"] == (0, shown_json, warning)


@pytest.mark.parametrize(
    ("scope", "raw_config", "outputs"),
    [
        *(
            pytest.param(
                scope,
                _NESTED_PAIRS.replace(b" !!pairs", b"", 1),
                {
                    "scoped-config-list": "a.b = a list ({scope})\nz = 1 ({scope})\n",
                    "scoped-config-list-json": json.dumps({"z": 1, "a": {"b": "a list"}}, indent=2)
                    + "\n",
                },
                id=f"row7-row1-ordinary-list-{scope}",
            )
            for scope in ("local", "global")
        ),
        *(
            pytest.param(
                scope,
                _SEPARATE_TAG_PAIRS.replace(b"!!pairs", b"", 1),
                {
                    "scoped-config-list": "p = a list ({scope})\nz = 1 ({scope})\n",
                    "scoped-config-list-json": json.dumps({"z": 1, "p": "a list"}, indent=2) + "\n",
                },
                id=f"row7-row3-ordinary-list-{scope}",
            )
            for scope in ("local", "global")
        ),
        pytest.param(
            "local",
            _CACHE_DIR_PAIRS.replace(b" !!pairs", b"", 1),
            {
                "scoped-config-get": "cache.dir = a list (local)\n",
                "scoped-config-get-json": json.dumps(
                    {"key": "cache.dir", "value": "a list", "source": "local"}
                )
                + "\n",
                "merged-config-get": "cache.dir = a list (local)\n",
                "merged-config-get-json": json.dumps(
                    {"key": "cache.dir", "value": "a list", "source": "local"}
                )
                + "\n",
            },
            id="row7-row4-ordinary-list-local",
        ),
    ],
)
def test_ordinary_doubled_lists_show_by_kind_without_the_pairs_tag(
    tmp_path: pathlib.Path, scope: str, raw_config: bytes, outputs: dict[str, str]
) -> None:
    """Removing the pairs tag still leaves doubled values, which show by kind."""
    _helper_assert_kind_outputs(tmp_path, scope, raw_config, outputs)


# Literal outputs, so the expected text does not come from the code under test.
@pytest.mark.parametrize(("scope", "edit_options"), [("local", ()), ("global", ("--global",))])
@pytest.mark.parametrize(
    ("raw_config", "listed", "listed_json"),
    [
        pytest.param(
            b"foo: !!pairs\n- a: 1\n- a: 2\ncache:\n  dir: x\n",
            "cache.dir = x ({scope})\nfoo = ('a', 1), ('a', 2) ({scope})\n",
            '{\n  "foo": [\n    [\n      "a",\n      1\n    ],\n'
            + '    [\n      "a",\n      2\n    ]\n  ],\n  "cache": {\n    "dir": "x"\n  }\n}\n',
            id="row8-repeated-foo-pairs",
        ),
        pytest.param(
            b"remotes: !!pairs\n- origin: s3://b/x\n- origin: s3://b/y\ncache:\n  dir: x\n",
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
    listed: str,
    listed_json: str,
) -> None:
    """Shallow pairs keep order, repeated keys and display; set and unset refuse, file unchanged."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: raw_config})
    path = paths[scope]
    readers = config_file_cases.config_readers(scope, "cache.dir")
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
    shown = f"cache.dir = x ({scope})\n"
    shown_json = f'{{"key": "cache.dir", "value": "x", "source": "{scope}"}}\n'
    assert got == {
        "scoped-config-list": (0, listed.format(scope=scope), ""),
        "scoped-config-list-json": (0, listed_json, ""),
        "scoped-config-get": (0, shown, ""),
        "scoped-config-get-json": (0, shown_json, ""),
        "merged-config-get": (0, shown, ""),
        "merged-config-get-json": (0, shown_json, ""),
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


@pytest.mark.parametrize(
    ("raw_config", "line"),
    [
        pytest.param(b"z: 1\np: !!pairs\n  &p\n  - a: 1\nalias: *p\n", 3, id="tag-then-anchor"),
        pytest.param(b"z: 1\np: &p\n  !!pairs\n  - a: 1\nalias: *p\n", 2, id="anchor-then-tag"),
    ],
)
def test_pairs_tag_and_anchor_on_separate_lines_start_at_the_anchor(
    raw_config: bytes, line: int
) -> None:
    """Pairs and their alias start at the anchor's line, before or after a separate tag."""
    data = config_files.parse_yaml(raw_config, "pairs.yaml", as_dict=True)

    assert isinstance(data["p"], config_files.Pairs)
    assert data["p"] is data["alias"], "The alias did not keep the pairs object"
    assert data["p"] == [("a", 1)]
    assert tuple(config_files.value_line(data[key]) for key in ("p", "alias")) == (line, line)
