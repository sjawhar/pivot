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


def _helper_assert_commands(
    tmp_path: pathlib.Path,
    scope: str,
    raw_config: bytes,
    expected: dict[str, tuple[int, str, str]],
) -> None:
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: raw_config})
    path = paths[scope]
    readers = config_file_cases.config_readers(scope, "cache.dir")

    procs = {
        reader: helpers.run_pivot(root, home, *readers[reader], timeout=30) for reader in expected
    }

    assert path.read_bytes() == raw_config, "The read rewrote config"
    got = {reader: (proc.returncode, proc.stdout, proc.stderr) for reader, proc in procs.items()}
    assert got == {
        reader: (
            returncode,
            stdout.replace("{scope}", scope).replace("{path}", str(path)),
            stderr.replace("{scope}", scope).replace("{path}", str(path)),
        )
        for reader, (returncode, stdout, stderr) in expected.items()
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
    _helper_assert_commands(
        tmp_path, scope, raw_config, {reader: (0, output, "") for reader, output in outputs.items()}
    )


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
    _helper_assert_commands(
        tmp_path, "local", raw_config, {reader: (0, outputs[reader], "") for reader in readers}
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
    refusal = "Error: Invalid YAML in {path}: cannot build the value at line 1002\n"
    _helper_assert_commands(
        tmp_path,
        scope,
        _SCOPED_NON_DOUBLED_PAIRS,
        {
            "scoped-config-list": (1, "", refusal),
            "scoped-config-list-json": (1, "", refusal),
        },
    )


@pytest.mark.parametrize("scope", ["local", "global"])
def test_scoped_list_shows_the_same_chain_without_pairs_by_kind(
    tmp_path: pathlib.Path, scope: str
) -> None:
    """Without p, the same chain lists by kind rather than refusing before the pairs."""
    _helper_assert_commands(
        tmp_path,
        scope,
        _SCOPED_CHAIN,
        {
            "scoped-config-list": (0, "chain = a list ({scope})\n", ""),
            "scoped-config-list-json": (0, json.dumps({"chain": "a list"}, indent=2) + "\n", ""),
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
    _helper_assert_commands(
        tmp_path, scope, raw_config, {reader: (0, output, "") for reader, output in outputs.items()}
    )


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
        "scoped-config-list": (0, listed.replace("{scope}", scope), ""),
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


@pytest.mark.parametrize("scope", ["local", "global"])
@pytest.mark.parametrize(
    ("command", "stdout"),
    [
        pytest.param(
            ("config", "list"),
            "cache.dir = a list (<scope>)\n",
            id="list-plain",
        ),
        pytest.param(
            ("config", "list", "--json"),
            '{\n  "cache": {\n    "dir": "a list"\n  }\n}\n',
            id="list-json",
        ),
        pytest.param(
            ("config", "get", "cache.dir"),
            "cache.dir = a list (<scope>)\n",
            id="get-plain",
        ),
        pytest.param(
            ("config", "get", "--json", "cache.dir"),
            '{"key": "cache.dir", "value": "a list", "source": "<scope>"}\n',
            id="get-json",
        ),
    ],
)
def test_scoped_reads_judge_mixed_pair_repetition_on_the_original_graph(
    tmp_path: pathlib.Path, scope: str, command: tuple[str, ...], stdout: str
) -> None:
    """A list shared directly and through a pair still repeats inside one displayed value."""
    raw_config = b"cache:\n  dir: [&a [x], !!pairs [{k: *a}]]\n"
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: raw_config})

    proc = config_file_cases.timed_read(root, home, (*command, f"--{scope}"))

    assert (proc.returncode, proc.stdout, proc.stderr) == (0, stdout.replace("<scope>", scope), "")
    assert paths[scope].read_bytes() == raw_config, "The read rewrote config"


@pytest.mark.parametrize("scope", ["local", "global"])
@pytest.mark.parametrize(
    "command",
    [
        pytest.param(
            ("config", "get", "<scope>", "--json", "resources"),
            id="scoped",
        ),
        pytest.param(("config", "get", "--json", "resources"), id="merged"),
    ],
)
def test_pair_values_keep_non_doubled_tagged_key_collision_precedence(
    tmp_path: pathlib.Path, scope: str, command: tuple[str, ...]
) -> None:
    """Pair values keep their tagged keys, so the date retains the unsuffixed JSON key."""
    raw_config = b"resources: !!pairs [{k: {2026-01-01: first, !custom 2026-01-01: second}}]\n"
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: raw_config})
    scoped_command = tuple(part.replace("<scope>", f"--{scope}") for part in command)

    proc = config_file_cases.timed_read(root, home, scoped_command)

    assert (proc.returncode, proc.stdout, proc.stderr) == (
        0,
        '{"key": "resources", "value": [["k", {"2026-01-01": "first", '
        + f'"2026-01-01:1": "second"}}]], "source": "{scope}"}}\n',
        "",
    )
    assert paths[scope].read_bytes() == raw_config, "The read rewrote config"


@pytest.mark.parametrize("scope", ["local", "global"])
def test_scoped_pair_alias_preceding_its_direct_use_still_repeats(
    tmp_path: pathlib.Path, scope: str
) -> None:
    """A list first held by a pair, then directly, still repeats inside one displayed value."""
    raw_config = b"cache:\n  dir: [!!pairs [{k: &a [x]}], *a]\n"
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: raw_config})

    proc = config_file_cases.timed_read(
        root, home, ("config", "get", f"--{scope}", "--json", "cache.dir")
    )

    assert (proc.returncode, proc.stdout, proc.stderr) == (
        0,
        f'{{"key": "cache.dir", "value": "a list", "source": "{scope}"}}\n',
        "",
    )
    assert paths[scope].read_bytes() == raw_config, "The read rewrote config"


@pytest.mark.parametrize("scope", ["local", "global"])
def test_pair_key_collision_precedence_ignores_aliases_in_other_entries(
    tmp_path: pathlib.Path, scope: str
) -> None:
    """A pair value another entry also holds keeps its tagged key, so the date keeps the bare
    JSON key, and that other entry does not make the requested value repeat."""
    raw_config = (
        b"ordinary: &m {2026-01-01: first, !custom 2026-01-01: second}\n"
        + b"resources: !!pairs [{k: *m}]\n"
    )
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: raw_config})

    proc = config_file_cases.timed_read(
        root, home, ("config", "get", f"--{scope}", "--json", "resources")
    )

    assert (proc.returncode, proc.stdout, proc.stderr) == (
        0,
        '{"key": "resources", "value": [["k", {"2026-01-01": "first", '
        + f'"2026-01-01:1": "second"}}]], "source": "{scope}"}}\n',
        "",
    )
    assert paths[scope].read_bytes() == raw_config, "The read rewrote config"


def _helper_chain_in_pairs(prefix: str, first: str, held: str, levels: int) -> str:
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


# Lists, then mappings, 1,000 deep that only pairs of `p` define, each holding the one before it
# twice, the last at `cache.dir` (`a999` on line 1001, `cache:` on 1002, `dir` on 1003) or at
# `resources`; then the lists again, each holding the one before it once, the last at `cache.dir`
_DOUBLED_LISTS_IN_PAIRS = (
    _helper_chain_in_pairs("a", "[1]", "[<previous>, <previous>]", 1000) + "cache:\n  dir: *a999\n"
).encode()
_DOUBLED_MAPPINGS_IN_PAIRS = (
    _helper_chain_in_pairs("m", "{v: 1}", "{a: <previous>, b: <previous>}", 1000)
    + "resources: *m999\n"
).encode()
_SINGLE_LISTS_IN_PAIRS = (
    _helper_chain_in_pairs("a", "[1]", "[<previous>]", 1000) + "cache:\n  dir: *a999\n"
).encode()


@pytest.mark.parametrize("scope", ["local", "global"])
@pytest.mark.parametrize(
    ("raw_config", "command", "stdout"),
    [
        pytest.param(
            _DOUBLED_LISTS_IN_PAIRS,
            ("config", "get", "<scope>", "cache.dir"),
            "cache.dir = a list (<label>)\n",
            id="lists-get-plain",
        ),
        pytest.param(
            _DOUBLED_LISTS_IN_PAIRS,
            ("config", "get", "<scope>", "--json", "cache.dir"),
            '{"key": "cache.dir", "value": "a list", "source": "<label>"}\n',
            id="lists-get-json",
        ),
        pytest.param(
            _DOUBLED_LISTS_IN_PAIRS,
            ("config", "list", "<scope>"),
            "cache.dir = a list (<label>)\np = a list (<label>)\n",
            id="lists-list-plain",
        ),
        pytest.param(
            _DOUBLED_LISTS_IN_PAIRS,
            ("config", "list", "<scope>", "--json"),
            json.dumps({"p": "a list", "cache": {"dir": "a list"}}, indent=2) + "\n",
            id="lists-list-json",
        ),
        pytest.param(
            _DOUBLED_MAPPINGS_IN_PAIRS,
            ("config", "get", "<scope>", "resources"),
            "resources = a mapping (<label>)\n",
            id="mappings-get-plain",
        ),
        pytest.param(
            _DOUBLED_MAPPINGS_IN_PAIRS,
            ("config", "get", "<scope>", "--json", "resources"),
            '{"key": "resources", "value": "a mapping", "source": "<label>"}\n',
            id="mappings-get-json",
        ),
        pytest.param(
            _DOUBLED_MAPPINGS_IN_PAIRS,
            ("config", "list", "<scope>"),
            "p = a list (<label>)\nresources = a mapping (<label>)\n",
            id="mappings-list-plain",
        ),
        pytest.param(
            _DOUBLED_MAPPINGS_IN_PAIRS,
            ("config", "list", "<scope>", "--json"),
            json.dumps({"p": "a list", "resources": "a mapping"}, indent=2) + "\n",
            id="mappings-list-json",
        ),
    ],
)
def test_scoped_reads_show_a_doubled_chain_only_pairs_define_by_kind_at_any_depth(
    tmp_path: pathlib.Path, scope: str, raw_config: bytes, command: tuple[str, ...], stdout: str
) -> None:
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: raw_config})
    scoped_command = tuple(part.replace("<scope>", f"--{scope}") for part in command)

    proc = config_file_cases.timed_read(root, home, scoped_command)

    assert (proc.returncode, proc.stdout, proc.stderr) == (0, stdout.replace("<label>", scope), "")
    assert paths[scope].read_bytes() == raw_config, "The read rewrote config"


@pytest.mark.parametrize("scope", ["local", "global"])
@pytest.mark.parametrize(
    ("command", "line"),
    [
        pytest.param(("config", "get", "<scope>", "cache.dir"), 1001, id="get-plain"),
        pytest.param(("config", "get", "<scope>", "--json", "cache.dir"), 1001, id="get-json"),
        pytest.param(("config", "list", "<scope>"), 1001, id="list-plain"),
        pytest.param(("config", "list", "<scope>", "--json"), 1003, id="list-json"),
    ],
)
def test_scoped_reads_refuse_a_deep_chain_only_pairs_define_that_holds_nothing_twice(
    tmp_path: pathlib.Path, scope: str, command: tuple[str, ...], line: int
) -> None:
    """Control: the read walks the lists that each hold the one before it once, but `cache.dir`
    holds no list twice, so showing it walks 1,000 levels and is refused, never as `Unexpected`,
    at the line where the walked value starts: the list `a999` (line 1001) for `config get` and
    the plain row, the mapping of `cache` (line 1003) for the JSON listing's entry."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: _SINGLE_LISTS_IN_PAIRS})
    scoped_command = tuple(part.replace("<scope>", f"--{scope}") for part in command)

    proc = config_file_cases.timed_read(root, home, scoped_command)

    assert (proc.returncode, proc.stdout, proc.stderr) == (
        1,
        "",
        f"Error: Invalid YAML in {paths[scope]}: cannot build the value at line {line}\n",
    )
    assert paths[scope].read_bytes() == _SINGLE_LISTS_IN_PAIRS, "The read rewrote config"


@pytest.mark.parametrize("scope", ["local", "global"])
@pytest.mark.parametrize(
    "levels",
    [pytest.param(800, id="depth-800"), pytest.param(1000, id="depth-1000")],
)
@pytest.mark.parametrize(
    ("format_args", "stdout"),
    [
        pytest.param(
            (),
            "cache.dir = /tmp/ordinary-cache (<scope>)\n",
            id="plain",
        ),
        pytest.param(
            ("--json",),
            '{"key": "cache.dir", "value": "/tmp/ordinary-cache", "source": "<scope>"}\n',
            id="json",
        ),
    ],
)
def test_scoped_get_of_ordinary_value_ignores_unrelated_deep_chain(
    tmp_path: pathlib.Path, scope: str, levels: int, format_args: tuple[str, ...], stdout: str
) -> None:
    raw_config = (
        _helper_chain_in_pairs("a", "[1]", "[<previous>]", levels)
        + f"unrelated: *a{levels - 1}\n"
        + "cache: {dir: /tmp/ordinary-cache}\n"
    ).encode()
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: raw_config})

    proc = config_file_cases.timed_read(
        root, home, ("config", "get", f"--{scope}", *format_args, "cache.dir")
    )

    assert (proc.returncode, proc.stdout, proc.stderr) == (0, stdout.replace("<scope>", scope), "")
    assert paths[scope].read_bytes() == raw_config, "The read rewrote config"


@pytest.mark.parametrize("scope", ["local", "global"])
@pytest.mark.parametrize(
    "format_args",
    [pytest.param((), id="plain"), pytest.param(("--json",), id="json")],
)
def test_scoped_listings_still_refuse_an_unrelated_deep_chain(
    tmp_path: pathlib.Path, scope: str, format_args: tuple[str, ...]
) -> None:
    raw_config = (
        _helper_chain_in_pairs("a", "[1]", "[<previous>]", 1000)
        + "unrelated: *a999\n"
        + "cache: {dir: /tmp/ordinary-cache}\n"
    ).encode()
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: raw_config})

    proc = config_file_cases.timed_read(root, home, ("config", "list", f"--{scope}", *format_args))

    assert (proc.returncode, proc.stdout, proc.stderr) == (
        1,
        "",
        f"Error: Invalid YAML in {paths[scope]}: cannot build the value at line 1001\n",
    )
    assert paths[scope].read_bytes() == raw_config, "The read rewrote config"
