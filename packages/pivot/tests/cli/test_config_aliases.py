from __future__ import annotations

import json
import time
from typing import TYPE_CHECKING, cast

import pytest

from tests import helpers
from tests.cli import config_file_cases

if TYPE_CHECKING:
    import pathlib


@pytest.mark.parametrize("scope", ["local", "global"])
def test_every_config_reader_reads_a_mapping_two_keys_share(
    tmp_path: pathlib.Path, scope: str
) -> None:
    """A mapping that two keys hold by an alias holds no key that leads back to it: every
    command that reads the file reads it, exit 0, with nothing on stderr."""
    root, home, paths = helpers.git_project_with_config(
        tmp_path, {scope: config_file_cases.SHARED_MAPPING}
    )

    procs = {
        reader: helpers.run_pivot(root, home, *command)
        for reader, command in config_file_cases.config_readers(scope).items()
    }

    got = {reader: (proc.returncode, proc.stderr) for reader, proc in procs.items()}
    assert got == dict.fromkeys(procs, (0, "")), got
    assert paths[scope].read_bytes() == config_file_cases.SHARED_MAPPING, (
        "Inspection rewrote config"
    )


def _helper_nested_list(levels: int) -> str:
    """A list nested ``levels`` deep around `1`, as `repr()` and JSON write it."""
    return "[" * levels + "1" + "]" * levels


def _helper_assert_nested_list(value: object, levels: int) -> None:
    """Assert that ``value`` is ``levels`` lists, each holding the next, around the integer 1."""
    current = value
    for level in range(levels):
        assert isinstance(current, list), f"Level {level} is not a list"
        items = cast("list[object]", current)
        assert len(items) == 1, f"Level {level} does not hold one item"
        current = items[0]
    assert current == 1, "The innermost value is not 1"


# A chain of 1,000 lists under `x`, the last, `a999`, on line 1001, and a chain of 800, the last,
# `a799`, on line 801; then the last list as the value of the resource `a`, on the next line
_RESOURCE_CHAINED_1000_LEVELS_DEEP = (
    config_file_cases.lists_chained(1000) + "resources: {a: *a999}\n"
).encode()
_RESOURCE_CHAINED_800_LEVELS_DEEP = (
    config_file_cases.lists_chained(800) + "resources: {a: *a799}\n"
).encode()


@pytest.mark.parametrize("scope", ["local", "global"])
def test_every_config_reader_refuses_lists_aliases_chain_1000_levels_deep_at_a_value_s_line(
    tmp_path: pathlib.Path, scope: str
) -> None:
    """A config file whose `x` holds lists that aliases chain 1,000 levels deep, the last also
    the value of the resource `a`, deeper than a walk of a value can go on Python's stack, fails
    every command that reads it in the words of a value YAML cannot build, `Invalid YAML in
    <file>: cannot build the value at line <n>`, exit 1, nothing on stdout, never `Unexpected`:
    `<n>` is the line where the value whose walk failed starts. `config get` of `resources`
    walks the mapping of `resources` (line 1002); the merged reads refuse the list at
    `resources.a` by the model, whose words show it (the list `a999`, line 1001); the scoped
    listing walks each top-level entry, in key order for its rows (`resources.a` first, line
    1001) and in file order for `--json` (`x` first, its mapping on line 2)."""
    root, home, paths = helpers.git_project_with_config(
        tmp_path, {scope: _RESOURCE_CHAINED_1000_LEVELS_DEEP}
    )
    path = paths[scope]
    lines = {
        "scoped-config-list": 1001,
        "scoped-config-list-json": 2,
        "scoped-config-get": 1002,
        "scoped-config-get-json": 1002,
        "merged-config-get": 1002,
        "merged-config-get-json": 1002,
        "merged-config-list": 1001,
        "merged-config-list-json": 1001,
        "status": 1001,
    }

    procs = {
        reader: helpers.run_pivot(root, home, *command, timeout=None)
        for reader, command in config_file_cases.config_readers(scope, "resources").items()
    }

    got = {reader: (proc.returncode, proc.stdout, proc.stderr) for reader, proc in procs.items()}
    assert got == {
        reader: (1, "", f"Error: Invalid YAML in {path}: cannot build the value at line {line}\n")
        for reader, line in lines.items()
    }, {reader: (proc.returncode, proc.stderr[-300:]) for reader, proc in procs.items()}
    assert path.read_bytes() == _RESOURCE_CHAINED_1000_LEVELS_DEEP, "The read rewrote config"


@pytest.mark.parametrize("scope", ["local", "global"])
def test_config_readers_answer_for_lists_aliases_chain_800_levels_deep(
    tmp_path: pathlib.Path, scope: str
) -> None:
    """A config file whose `x` holds lists that aliases chain 800 levels deep, the last also the
    value of the resource `a`, reads in full: the scoped listings write each list, `config get`
    of `resources`, scoped and merged, plain and `--json`, writes its whole value, and the
    merged reads refuse the list at `resources.a` by the model with the list in their words,
    exit 1. Both files and every reader are checked."""
    root, home, paths = helpers.git_project_with_config(
        tmp_path, {scope: _RESOURCE_CHAINED_800_LEVELS_DEEP}
    )
    path = paths[scope]
    rows = {f"x.a{level}": _helper_nested_list(level) for level in range(800)}
    rows["resources.a"] = _helper_nested_list(799)
    listing = "".join(f"{key} = {rows[key]} ({scope})\n" for key in sorted(rows))
    resources = f"resources = {{'a': {_helper_nested_list(800)}}} ({scope})\n"
    resources_json = (
        f'{{"key": "resources", "value": {{"a": {_helper_nested_list(800)}}}, '
        + f'"source": "{scope}"}}\n'
    )
    refusal = (
        f"Error: Invalid config resources.a in {path}: {_helper_nested_list(800)}; "
        + "expected Input should be a valid integer\n"
    )
    answers = {
        "scoped-config-list": (0, listing, ""),
        "scoped-config-get": (0, resources, ""),
        "scoped-config-get-json": (0, resources_json, ""),
        "merged-config-get": (0, resources, ""),
        "merged-config-get-json": (0, resources_json, ""),
        "merged-config-list": (1, "", refusal),
        "merged-config-list-json": (1, "", refusal),
        "status": (1, "", refusal),
    }
    readers = config_file_cases.config_readers(scope, "resources")

    procs = {
        reader: helpers.run_pivot(root, home, *readers[reader], timeout=None) for reader in answers
    }

    got = {reader: (proc.returncode, proc.stdout, proc.stderr) for reader, proc in procs.items()}
    assert got == answers, {reader: proc.stderr[-300:] for reader, proc in procs.items()}
    as_json = helpers.run_pivot(root, home, *readers["scoped-config-list-json"], timeout=None)
    assert as_json.returncode == 0, as_json.stderr
    assert as_json.stderr == "", as_json.stderr
    listed = cast("dict[str, dict[str, object]]", json.loads(as_json.stdout))
    assert list(listed) == ["x", "resources"], "The top-level keys changed"
    assert list(listed["x"]) == [f"a{level}" for level in range(800)], "A chain entry changed"
    for level in range(800):
        _helper_assert_nested_list(listed["x"][f"a{level}"], level + 1)
    assert list(listed["resources"]) == ["a"], "The resource key changed"
    _helper_assert_nested_list(listed["resources"]["a"], 800)
    assert path.read_bytes() == _RESOURCE_CHAINED_800_LEVELS_DEEP, "The read rewrote config"


@pytest.mark.parametrize(
    ("raw_config", "command", "answer"),
    [
        pytest.param(
            config_file_cases.DOUBLING_CHAIN_UNDER_FOO,
            ("status",),
            (
                0,
                "Pipeline Status\n  No stages registered\n\nTracked Files\n  No tracked files\n",
                "",
            ),
            id="unknown-key-status",
        ),
        pytest.param(
            config_file_cases.DOUBLING_CHAIN_UNDER_FOO,
            ("config", "get", "--local", "cache.dir"),
            (0, "cache.dir = /tmp/c (local)\n", ""),
            id="unknown-key-scoped-config-get",
        ),
        pytest.param(
            config_file_cases.DOUBLING_CHAIN_UNDER_REMOTES,
            ("status",),
            (
                1,
                "",
                "Error: Invalid config remotes.origin in {file}: a list; "
                + "expected Input should be a valid string\n",
            ),
            id="remote-status",
        ),
        pytest.param(
            config_file_cases.DOUBLING_CHAIN_UNDER_REMOTES,
            ("config", "get", "--local", "remotes.origin"),
            (0, "remotes.origin = a list (local)\n", ""),
            id="remote-scoped-config-get",
        ),
        pytest.param(
            config_file_cases.DOUBLING_CHAIN_UNDER_REMOTES,
            ("config", "list", "--local", "--json"),
            (
                0,
                '{\n  "cache": {\n    "dir": "/tmp/c"\n  },\n'
                + '  "remotes": {\n    "origin": "a list"\n  }\n}\n',
                "",
            ),
            id="remote-scoped-config-list-json",
        ),
    ],
)
def test_a_file_whose_aliases_double_at_each_level_reads_within_30_seconds(
    tmp_path: pathlib.Path,
    raw_config: bytes,
    command: tuple[str, ...],
    answer: tuple[int, str, str],
) -> None:
    """A project file of 40 lists, each holding the one before it twice through aliases, holds
    no mapping or list that holds itself: a read visits each node once, not each of its 2^40
    paths, so each command gives its answer, a refusal of the list under `remotes` included,
    within 30 seconds."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {"local": raw_config})
    returncode, stdout, stderr = answer

    start = time.monotonic()
    proc = helpers.run_pivot(root, home, *command)
    took = time.monotonic() - start

    got = (proc.returncode, proc.stdout, proc.stderr)
    assert got == (returncode, stdout, stderr.format(file=paths["local"])), got
    assert took < 30, f"{command} took {took:.1f} s"
    assert paths["local"].read_bytes() == raw_config, "The read rewrote config"


@pytest.mark.parametrize("scope", ["local", "global"])
@pytest.mark.parametrize(
    ("command", "prefix"),
    [
        pytest.param(("config", "list"), "", id="merged-config-list"),
        pytest.param(("config", "list", "--json"), "", id="merged-config-list-json"),
        pytest.param(("status",), "Discovered {pipeline}\n", id="status"),
        pytest.param(("remote", "list"), "", id="remote-list"),
        pytest.param(("push", "--dry-run"), "Discovered {pipeline}\n", id="push-dry-run"),
        pytest.param(("doctor",), "", id="doctor"),
        pytest.param(("doctor", "--remote"), "", id="doctor-remote"),
    ],
)
@pytest.mark.parametrize(
    ("raw_config", "clause"),
    [
        pytest.param(
            config_file_cases.DOUBLING_CHAIN_AT_CACHE_DIR,
            "Invalid config cache.dir in {file}: a list; expected Input should be a valid string",
            id="cache-dir",
        ),
        pytest.param(
            config_file_cases.DOUBLING_CHAIN_AT_A_RESOURCE,
            "Invalid config resources.a in {file}: a list; "
            + "expected Input should be a valid integer",
            id="resource",
        ),
    ],
)
def test_merged_reads_refuse_a_value_whose_aliases_double_by_its_kind_within_30_seconds(
    tmp_path: pathlib.Path,
    scope: str,
    command: tuple[str, ...],
    prefix: str,
    raw_config: bytes,
    clause: str,
) -> None:
    """A value the model refuses that holds 40 lists, each holding the one before it twice
    through aliases, 2^40 lists as its text would write them, shows in the refusal of each
    command that reads the merged configuration by its kind alone, as a value that holds one
    list or mapping twice does, in the project file and in the global file: exit 1, one Error
    line, within 30 seconds."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: raw_config})
    (root / "pipeline.py").write_text(helpers.one_stage_pipeline_code("test", "process"))
    path = paths[scope]

    start = time.monotonic()
    proc = helpers.run_pivot(root, home, *command, timeout=None)
    took = time.monotonic() - start

    got = (proc.returncode, proc.stdout, proc.stderr)
    expected = prefix.format(pipeline=root / "pipeline.py") + f"Error: {clause.format(file=path)}\n"
    assert got == (1, "", expected), got
    assert took < 30, f"{command} took {took:.1f} s"
    assert path.read_bytes() == raw_config, "The read rewrote config"
