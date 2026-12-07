from __future__ import annotations

import json
import platform
import re
from typing import TYPE_CHECKING

import pytest

from tests import helpers
from tests.cli import config_file_cases

if TYPE_CHECKING:
    import pathlib


_REMOTES_BESIDE_ITS_TAGGED_TWIN = b"remotes: {a: s3://good/a}\n!custom remotes: {b: s3://good/b}\n"


@pytest.mark.parametrize(
    ("scope", "raw_config", "options", "key", "shown", "value", "source", "hidden"),
    [
        pytest.param(
            "local",
            b"remotes:\n  a: 2026-01-01\n",
            (),
            "remotes.a",
            "2026-01-01",
            "2026-01-01",
            "local",
            (),
            id="date-remote-url-effective",
        ),
        pytest.param(
            "local",
            b"remotes:\n  a: 2026-01-01\n",
            ("--local",),
            "remotes.a",
            "2026-01-01",
            "2026-01-01",
            "local",
            (),
            id="date-remote-url-local",
        ),
        pytest.param(
            "local",
            config_file_cases.TIMESTAMPS,
            (),
            "remotes.a",
            "2026-01-01T00:00:00+00:00",
            "2026-01-01T00:00:00+00:00",
            "local",
            (),
            id="timestamp-remote-url",
        ),
        pytest.param(
            "local",
            b"cache:\n  dir: 2026-01-01T00:00:00Z\n",
            (),
            "cache.dir",
            "2026-01-01T00:00:00+00:00",
            "2026-01-01T00:00:00+00:00",
            "local",
            (),
            id="timestamp-cache-dir",
        ),
        pytest.param(
            "global",
            b"cache:\n  dir: 2026-01-01\n",
            ("--global",),
            "cache.dir",
            "2026-01-01",
            "2026-01-01",
            "global",
            (),
            id="global-date-cache-dir",
        ),
        pytest.param(
            "local",
            b"cache:\n  dir: .nan\n",
            (),
            "cache.dir",
            "nan",
            "NaN",
            "local",
            (),
            id="nan-cache-dir",
        ),
        pytest.param(
            "local",
            b"cache:\n  dir: .inf\n",
            (),
            "cache.dir",
            "inf",
            "Infinity",
            "local",
            (),
            id="infinite-cache-dir",
        ),
        pytest.param(
            "local",
            b"cache:\n  dir: true\n",
            (),
            "cache.dir",
            "True",
            True,
            "local",
            (),
            id="boolean-cache-dir",
        ),
        pytest.param(
            "local",
            b"resources: {}\n",
            (),
            "resources",
            "{}",
            {},
            "local",
            (),
            id="empty-mapping",
        ),
        pytest.param(
            "local",
            b"cache:\n  checkout_mode: []\n",
            (),
            "cache.checkout_mode",
            "",
            [],
            "local",
            (),
            id="empty-list",
        ),
        pytest.param(
            "local",
            b"cache:\n  !!str dir: my-cache\n",
            (),
            "cache.dir",
            "my-cache",
            "my-cache",
            "local",
            (),
            id="str-tagged-key",
        ),
        pytest.param(
            "local",
            b"resources:\n  2026-01-01: 1\n",
            (),
            "resources",
            "{datetime.date(2026, 1, 1): 1}",
            {"2026-01-01": 1},
            "local",
            (),
            id="date-resource-name",
        ),
        pytest.param(
            "local",
            b"resources:\n  a: [2026-01-01, {2026-01-02: 1}]\n",
            (),
            "resources",
            "{'a': [datetime.date(2026, 1, 1), {datetime.date(2026, 1, 2): 1}]}",
            {"a": ["2026-01-01", {"2026-01-02": 1}]},
            "local",
            (),
            id="date-and-date-key-in-a-list",
        ),
        pytest.param(
            "local",
            config_file_cases.URL_KEY_RESOURCES,
            (),
            "resources",
            "{'https://***': 1}",
            {"https://***": 1},
            "local",
            ("someuser",),
            id="url-resource-name",
        ),
        pytest.param(
            "local",
            b"resources:\n  's3://u:SEC RET@b/x': 1\n",
            (),
            "resources",
            "{'s3://***': 1}",
            {"s3://***": 1},
            "local",
            ("SEC", "RET", "b/x"),
            id="resource-name-holding-a-password-with-a-space",
        ),
        pytest.param(
            "local",
            config_file_cases.URL_KEYS_AT_TOP_AND_IN_A_LIST,
            (),
            "resources",
            "{'a': [{'https://***': 2}]}",
            {"a": [{"https://***": 2}]},
            "local",
            ("someuser",),
            id="url-key-in-a-list",
        ),
        pytest.param(
            "local",
            b"resources:\n  b: [{'s3://u:SEC RET@b/x': 'https://someuser@h/p'}]\n",
            (),
            "resources",
            "{'b': [{'s3://***': 'https://***@h/p'}]}",
            {"b": [{"s3://***": "https://***@h/p"}]},
            "local",
            ("SEC", "RET", "b/x", "someuser"),
            id="url-value-under-a-key-in-a-list",
        ),
        pytest.param(
            "local",
            b"resources: {a: {inner:"
            + b" [!!set {'s3://u:SEC RET@b/x': null, 's3://u:sec ret@b/y': null}]}}\n",
            (),
            "resources",
            "{'a': {'inner': [{'s3://***', 's3://***'}]}}",
            {"a": {"inner": ["{'s3://***', 's3://***'}"]}},
            "local",
            ("SEC", "RET", "sec ret", "b/x", "b/y"),
            id="set-in-a-list-in-a-mapping",
        ),
        pytest.param(
            "local",
            b"resources: !!pairs [{'s3://u:SEC RET@b/x': 1}]\n",
            (),
            "resources",
            "('s3://***', 1)",
            ["('s3://***', 1)"],
            "local",
            ("SEC", "RET", "b/x"),
            id="pairs",
        ),
        pytest.param(
            "local",
            b"resources: {a: !!pairs [{'s3://u:SEC RET@b/x': 1}]}\n",
            (),
            "resources",
            "{'a': [('s3://***', 1)]}",
            {"a": ["('s3://***', 1)"]},
            "local",
            ("SEC", "RET", "b/x"),
            id="pairs-in-a-mapping",
        ),
        pytest.param(
            "local",
            config_file_cases.TAGGED_KEYS_INSIDE_A_VALUE,
            (),
            "resources",
            "{'inner': [{'s3://***'}], 'b': [{'s3://***': 1}]}",
            {"inner": ["{'s3://***'}"], "b": [{"s3://***": 1}]},
            "local",
            ("SEC", "RET", "b/x", "b/y", "TaggedScalar"),
            id="tagged-set-member-and-tagged-key",
        ),
        pytest.param(
            "local",
            config_file_cases.STR_TAGGED_KEYS_INSIDE_A_VALUE,
            (),
            "resources",
            "{'inner': [{'s3://***'}], 'b': [{'s3://***': 1}]}",
            {"inner": ["{'s3://***'}"], "b": [{"s3://***": 1}]},
            "local",
            ("SEC", "RET", "b/x", "b/y", "TaggedScalar"),
            id="str-tagged-set-member-and-str-tagged-key",
        ),
        pytest.param(
            "local",
            config_file_cases.TAGGED_DEFAULT_REMOTE_KEY,
            ("--local",),
            "default_remote",
            "origin",
            "origin",
            "local",
            (),
            id="tagged-key-in-the-project-file",
        ),
        pytest.param(
            "local",
            b"!custom default_remote: tagged\ndefault_remote: plain\n",
            ("--local",),
            "default_remote",
            "plain",
            "plain",
            "local",
            (),
            id="text-key-before-its-tagged-twin",
        ),
        pytest.param(
            "local",
            b"core: {max_workers: 2}\n!custom core: {state_dir: /tmp/x}\n",
            ("--local",),
            "core.state_dir",
            "/tmp/x",
            "/tmp/x",
            "local",
            (),
            id="tagged-twin-holding-the-rest-of-the-key",
        ),
        pytest.param(
            "local",
            b"!custom core: {state_dir: /tmp/t}\ncore: {state_dir: /tmp/p}\n",
            ("--local",),
            "core.state_dir",
            "/tmp/p",
            "/tmp/p",
            "local",
            (),
            id="text-key-first-where-both-twins-hold-the-rest-of-the-key",
        ),
        pytest.param(
            "local",
            b"core: {state_dir: null}\n!custom core: {state_dir: /tmp/x}\n",
            ("--local",),
            "core.state_dir",
            "(not set)",
            None,
            "local",
            (),
            id="null-under-the-text-key-is-found",
        ),
        pytest.param(
            "local",
            _REMOTES_BESIDE_ITS_TAGGED_TWIN,
            ("--local",),
            "remotes.b",
            "s3://good/b",
            "s3://good/b",
            "local",
            (),
            id="remote-under-the-tagged-twin-of-remotes",
        ),
        pytest.param(
            "global",
            _REMOTES_BESIDE_ITS_TAGGED_TWIN,
            ("--global",),
            "remotes.b",
            "s3://good/b",
            "s3://good/b",
            "global",
            (),
            id="remote-under-the-tagged-twin-of-remotes-in-the-global-file",
        ),
        pytest.param(
            "local",
            b"remotes:\n  !custom origin: s3://good/y\n",
            ("--local",),
            "remotes.origin",
            "s3://good/y",
            "s3://good/y",
            "local",
            (),
            id="tagged-remote-name-in-the-project-file",
        ),
        pytest.param(
            "global",
            config_file_cases.TAGGED_DEFAULT_REMOTE_KEY,
            ("--global",),
            "default_remote",
            "origin",
            "origin",
            "global",
            (),
            id="tagged-key-in-the-global-file",
        ),
        pytest.param(
            "local",
            config_file_cases.TAGGED_DEFAULT_REMOTE_KEY,
            (),
            "default_remote",
            "",
            "",
            "default",
            (),
            id="merged-read-keeps-a-tagged-key-apart",
        ),
    ],
)
def test_config_get_writes_every_value_and_key_inside_a_value_in_both_forms(
    tmp_path: pathlib.Path,
    scope: str,
    raw_config: bytes,
    options: tuple[str, ...],
    key: str,
    shown: str,
    value: object,
    source: str,
    hidden: tuple[str, ...],
) -> None:
    """Plain `config get` and `config get --json` write a value JSON cannot hold as it is (a
    date, a timestamp, a set) as the text the plain form shows, a non-finite float as `"NaN"` or
    `"Infinity"`, and every other value as JSON. A key YAML reads as a date, and a date inside a
    list, show as their text, and each key and set member that holds `://` as its text up to the
    first `://`, then `***`, through every mapping, list and set of the value, a tagged key or
    member (`!custom a`) as its text first. A set shows as `{<member>, …}`, and a `!!pairs` pair
    as `(<key>, <value>)`, which `--json` writes as text. `--local` and `--global` try, for each
    part of the key, the text key of that text first, then each tagged key whose text it is, in
    file order, and take the first that leads to the rest of the key (a null value is found);
    the merged read without a scope keeps a tagged key apart from its text. Both exit 0."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: raw_config})

    text = helpers.run_pivot(root, home, "config", "get", *options, key)
    as_json = helpers.run_pivot(root, home, "config", "get", *options, "--json", key)

    assert text.returncode == 0, text.stdout + text.stderr
    assert text.stdout == f"{key} = {shown} ({source})\n", text.stdout
    assert as_json.returncode == 0, as_json.stdout + as_json.stderr
    assert json.loads(as_json.stdout) == {
        "key": key,
        "value": value,
        "source": source,
    }, as_json.stdout
    output = text.stdout + text.stderr + as_json.stdout + as_json.stderr
    assert "Unexpected" not in output, output
    assert [part for part in hidden if part in output] == [], output
    assert paths[scope].read_bytes() == raw_config, "Inspection rewrote config"


def _helper_nested_keys(levels: int) -> tuple[str, ...]:
    """The keys of a project file that nests block mappings ``levels`` deep under `cache`, one
    key a line: `cache`, `k1` and on, then `v`."""
    return ("cache", *(f"k{level}" for level in range(1, levels)), "v")


def _helper_nested_block_mappings(levels: int) -> bytes:
    """A project file of ``levels`` + 1 lines that nests block mappings ``levels`` deep under
    `cache`, one more indent each line, its last line `v: 1`."""
    keys = _helper_nested_keys(levels)
    return (
        "".join(f"{'  ' * depth}{key}:\n" for depth, key in enumerate(keys[:-1]))
        + f"{'  ' * levels}v: 1\n"
    ).encode()


_KEYS_100_LEVELS_DEEP = _helper_nested_keys(100)
_NESTED_100_LEVELS_DEEP = _helper_nested_block_mappings(100)
_NESTED_400_LEVELS_DEEP = _helper_nested_block_mappings(400)


def test_scoped_reads_read_a_file_nested_100_levels_deep(tmp_path: pathlib.Path) -> None:
    """A project file that nests block mappings 100 levels deep reads as any other: `config list
    --local` shows the one row of its deepest key, and `config get --local --json` of a key it
    does not hold writes null, exit 0 each."""
    root, home, paths = helpers.git_project_with_config(
        tmp_path, {"local": _NESTED_100_LEVELS_DEEP}
    )

    listing = helpers.run_pivot(root, home, "config", "list", "--local")
    as_json = helpers.run_pivot(root, home, "config", "get", "--local", "--json", "cache.dir")

    assert listing.returncode == 0, listing.stdout + listing.stderr
    assert listing.stdout == f"{'.'.join(_KEYS_100_LEVELS_DEEP)} = 1 (local)\n", listing.stdout
    assert as_json.returncode == 0, as_json.stdout + as_json.stderr
    assert json.loads(as_json.stdout) == {
        "key": "cache.dir",
        "value": None,
        "source": "local",
    }, as_json.stdout
    output = listing.stdout + listing.stderr + as_json.stdout + as_json.stderr
    assert "Unexpected" not in output, output
    assert paths["local"].read_bytes() == _NESTED_100_LEVELS_DEEP, "Inspection rewrote config"


def test_merged_reads_read_a_file_nested_100_levels_deep(tmp_path: pathlib.Path) -> None:
    """A project file that nests block mappings 100 levels deep under `cache` reads in the merged
    configuration too: `status` runs, and `config get cache.dir`, which the file does not set,
    gives the default, exit 0 each."""
    root, home, paths = helpers.git_project_with_config(
        tmp_path, {"local": _NESTED_100_LEVELS_DEEP}
    )

    status = helpers.run_pivot(root, home, "status")
    cache_dir = helpers.run_pivot(root, home, "config", "get", "cache.dir")

    assert status.returncode == 0, status.stdout + status.stderr
    assert status.stderr == "", status.stderr
    assert cache_dir.returncode == 0, cache_dir.stdout + cache_dir.stderr
    assert cache_dir.stdout == "cache.dir = .pivot/cache (default)\n", cache_dir.stdout
    assert cache_dir.stderr == "", cache_dir.stderr
    output = status.stdout + status.stderr + cache_dir.stdout + cache_dir.stderr
    assert "Unexpected" not in output, output
    assert paths["local"].read_bytes() == _NESTED_100_LEVELS_DEEP, "Inspection rewrote config"


@pytest.mark.parametrize(
    "command",
    [
        pytest.param(("config", "list", "--local"), id="scoped-config-list"),
        pytest.param(("status",), id="status"),
    ],
)
def test_reads_refuse_a_file_nested_400_levels_deep_naming_the_line_where_the_read_stopped(
    tmp_path: pathlib.Path, command: tuple[str, ...]
) -> None:
    """A project file that nests block mappings 400 levels deep, deeper than the parser's stack
    can read, fails `config list --local` and `status` with one error, `cannot build the value at
    line <n>`, the line where the read stopped, a line of the file below its first, never
    `Unexpected`, exit 1 each. The line is the one each command's stack reaches, so a frame more
    or less on a command's path moves it: the test pins its range alone."""
    root, home, paths = helpers.git_project_with_config(
        tmp_path, {"local": _NESTED_400_LEVELS_DEEP}
    )

    proc = helpers.run_pivot(root, home, *command)

    output = proc.stdout + proc.stderr
    assert proc.returncode == 1, output
    assert proc.stdout == "", output
    errors = [found for found in proc.stderr.splitlines() if found.startswith("Error")]
    assert len(errors) == 1, output
    refusal = re.fullmatch(
        re.escape(f"Error: Invalid YAML in {paths['local']}: ")
        + r"cannot build the value at line (\d+)",
        errors[0],
    )
    assert refusal is not None, output
    assert 2 <= int(refusal[1]) <= 401, output
    assert "Unexpected" not in output, output
    assert paths["local"].read_bytes() == _NESTED_400_LEVELS_DEEP, "The read rewrote config"


# The chain of 600 lists, whose last, `a599`, starts on line 601, under `foo`, a key the config
# model does not know, and as the URL of the remote `origin`, which the model takes as text alone
_LISTS_CHAINED_600_LEVELS_DEEP = (config_file_cases.lists_chained(600) + "foo: *a599\n").encode()
_REMOTE_CHAINED_600_LEVELS_DEEP = (
    config_file_cases.lists_chained(600) + "remotes: {origin: *a599}\n"
).encode()


def _helper_chain_project(
    tmp_path: pathlib.Path, scope: str, raw_config: bytes = _LISTS_CHAINED_600_LEVELS_DEEP
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    """A `helpers.git_project_with_config` whose config file of ``scope`` holds ``raw_config``,
    with a pipeline of one stage, `test/process`, which `list` and `push` load before they read
    the merged configuration: its root, its home and that file's path."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: raw_config})
    (root / "pipeline.py").write_text(helpers.one_stage_pipeline_code("test", "process"))
    return root, home, paths[scope]


@pytest.mark.parametrize("scope", ["local", "global"])
def test_scoped_listing_shows_lists_aliases_chain_600_levels_deep(
    tmp_path: pathlib.Path, scope: str
) -> None:
    """`config list --local` and `--global` show lists that aliases nest 600 levels deep, exit 0:
    the row of `foo` shows the 599 lists inside its own around the `1`."""
    root, home, path = _helper_chain_project(tmp_path, scope)

    listing = helpers.run_pivot(root, home, "config", "list", f"--{scope}", timeout=None)

    output = listing.stdout + listing.stderr
    assert listing.returncode == 0, output[-2000:]
    assert f"foo = {'[' * 599}1{']' * 599} ({scope})" in listing.stdout.splitlines(), output[-2000:]
    assert "Unexpected" not in output, output[-2000:]
    assert path.read_bytes() == _LISTS_CHAINED_600_LEVELS_DEEP, "The read rewrote config"


@pytest.mark.parametrize("scope", ["local", "global"])
def test_scoped_json_listing_writes_lists_aliases_chain_600_levels_deep(
    tmp_path: pathlib.Path, scope: str
) -> None:
    """`config list --local --json` and `--global --json` write lists that aliases nest 600
    levels deep, exit 0: `x` first, from `a0`, then `foo`, each list at its full size."""
    root, home, path = _helper_chain_project(tmp_path, scope)

    listing = helpers.run_pivot(root, home, "config", "list", f"--{scope}", "--json", timeout=None)

    shown = listing.stdout[:2000] + listing.stderr[-2000:]
    assert listing.returncode == 0, shown
    assert listing.stderr == "", shown
    assert listing.stdout.startswith('{\n  "x": {\n    "a0": [\n      1\n    ],\n'), shown
    assert '\n  },\n  "foo": [\n' in listing.stdout, shown
    assert listing.stdout.endswith("\n  ]\n}\n"), listing.stdout[-2000:]
    assert path.read_bytes() == _LISTS_CHAINED_600_LEVELS_DEEP, "The read rewrote config"


def _helper_merged_readers() -> dict[str, tuple[str, ...]]:
    """The commands that read the merged configuration before they answer, by name."""
    return {
        "status": ("status",),
        "merged-config-list": ("config", "list"),
        "merged-config-list-json": ("config", "list", "--json"),
        "remote-list": ("remote", "list"),
        "push-dry-run": ("push", "--dry-run"),
        "doctor": ("doctor",),
        "doctor-remote": ("doctor", "--remote"),
    }


_DEFAULT_CONFIG_ROWS = """\
cache.checkout_mode = hardlink, symlink, copy (default)
cache.dir = .pivot/cache (default)
core.max_workers = -2 (default)
core.run_history_retention = 100 (default)
core.state_dir = .pivot (default)
core.unsafe_fingerprinting = False (default)
default_remote =  (default)
diff.max_rows = 10000 (default)
display.precision = 5 (default)
remote.connect_timeout = 30 (default)
remote.jobs = 20 (default)
remote.retries = 10 (default)
watch.debounce = 300 (default)
"""
_DEFAULT_CONFIG_JSON = """\
{
  "cache": {
    "dir": ".pivot/cache",
    "checkout_mode": [
      "hardlink",
      "symlink",
      "copy"
    ]
  },
  "core": {
    "max_workers": -2,
    "state_dir": ".pivot",
    "run_history_retention": 100,
    "unsafe_fingerprinting": false
  },
  "remote": {
    "jobs": 20,
    "retries": 10,
    "connect_timeout": 30
  },
  "watch": {
    "debounce": 300
  },
  "display": {
    "precision": 5
  },
  "diff": {
    "max_rows": 10000
  },
  "resources": {},
  "default_remote": "",
  "remotes": {}
}
"""
_DOCTOR_ANSWER = """\
Pivot Environment Check

  Python version................ <python> [OK]
  Project root.................. <root> [OK]
  Pipeline config............... pipeline.py [OK]
  Cache directory............... .pivot/cache (writable) [OK]
  Git repository................ <branch> branch, uncommitted changes [OK]
<remote>
All checks passed.
"""


@pytest.mark.parametrize("scope", ["local", "global"])
@pytest.mark.parametrize(
    ("reader", "returncode", "stdout", "stderr"),
    [
        pytest.param(
            "status",
            0,
            "Pipeline Status\n  1 stages: 0 cached, 1 stale\n\n"
            + "  ⚠ test/process         No previous run\n\n"
            + "Tracked Files\n  No tracked files\n\n"
            + "Suggestions\n  Run `pivot repro` to execute 1 stale stage\n",
            "Discovered <pipeline>\n",
            id="status",
        ),
        pytest.param("merged-config-list", 0, _DEFAULT_CONFIG_ROWS, "", id="merged-config-list"),
        pytest.param(
            "merged-config-list-json", 0, _DEFAULT_CONFIG_JSON, "", id="merged-config-list-json"
        ),
        pytest.param(
            "remote-list",
            0,
            "No remotes configured.\nUse 'pivot config set remotes.<name> <url>' to add one.\n",
            "",
            id="remote-list",
        ),
        pytest.param(
            "push-dry-run",
            1,
            "",
            "Discovered <pipeline>\n"
            + "Error: No remotes configured. Use 'pivot config set remotes.<name> <url>' to add one.\n"
            + "\nTip: Run 'pivot remote list' to see available remotes\n",
            id="push-dry-run",
        ),
        pytest.param("doctor", 0, _DOCTOR_ANSWER.replace("<remote>", ""), "", id="doctor"),
        pytest.param(
            "doctor-remote",
            0,
            _DOCTOR_ANSWER.replace(
                "<remote>", "  Remote........................ none configured [OK]\n"
            ),
            "",
            id="doctor-remote",
        ),
    ],
)
def test_merged_reads_answer_for_lists_aliases_chain_600_levels_deep_at_keys_the_model_ignores(
    tmp_path: pathlib.Path, scope: str, reader: str, returncode: int, stdout: str, stderr: str
) -> None:
    """Each merged reader ignores the unknown keys `x` and `foo`, even when their values are
    lists that aliases nest 600 levels deep, in the project file and in the global file.
    `status` shows the stale stage, the merged listings show defaults, `remote list` shows no
    remotes, and both forms of `doctor` pass, exit 0. `push --dry-run` refuses to run with no
    remote, exit 1. Each stream is pinned, never `Unexpected`."""
    root, home, path = _helper_chain_project(tmp_path, scope)
    branch = (root / ".git" / "HEAD").read_text().removeprefix("ref: refs/heads/").strip()
    expected_stdout = (
        stdout.replace("<root>", str(root))
        .replace("<python>", platform.python_version())
        .replace("<branch>", branch)
    )
    expected_stderr = stderr.replace("<pipeline>", str(root / "pipeline.py"))

    proc = helpers.run_pivot(root, home, *_helper_merged_readers()[reader], timeout=None)

    got = (proc.returncode, proc.stdout, proc.stderr)
    assert got == (returncode, expected_stdout, expected_stderr), got
    assert "Unexpected" not in proc.stdout + proc.stderr, got
    assert path.read_bytes() == _LISTS_CHAINED_600_LEVELS_DEEP, "The read rewrote config"


@pytest.mark.parametrize("scope", ["local", "global"])
@pytest.mark.parametrize(
    ("reader", "stderr"),
    [
        pytest.param("status", "Discovered {pipeline}\n{refusal}", id="status"),
        pytest.param("merged-config-list", "{refusal}", id="merged-config-list"),
        pytest.param("merged-config-list-json", "{refusal}", id="merged-config-list-json"),
        pytest.param("remote-list", "{refusal}", id="remote-list"),
        pytest.param("push-dry-run", "Discovered {pipeline}\n{refusal}", id="push-dry-run"),
        pytest.param("doctor", "{refusal}", id="doctor"),
        pytest.param("doctor-remote", "{refusal}", id="doctor-remote"),
    ],
)
def test_merged_reads_refuse_a_remote_url_of_lists_aliases_chain_600_levels_deep_by_its_kind(
    tmp_path: pathlib.Path, scope: str, reader: str, stderr: str
) -> None:
    """Each command that reads the merged configuration refuses a remote URL that is lists
    aliases nest 600 levels deep, in the project file and in the global file, as the model
    refuses any list there: exit 1, nothing on stdout, and one error naming the remote, the file
    and the value by its kind, never `Unexpected`."""
    root, home, path = _helper_chain_project(tmp_path, scope, _REMOTE_CHAINED_600_LEVELS_DEEP)
    refusal = (
        f"Error: Invalid config remotes.origin in {path}: a list; "
        + "expected Input should be a valid string\n"
    )

    proc = helpers.run_pivot(root, home, *_helper_merged_readers()[reader], timeout=None)

    expected = stderr.format(pipeline=root / "pipeline.py", refusal=refusal)
    assert (proc.returncode, proc.stdout, proc.stderr) == (1, "", expected), proc.stderr[-2000:]
    assert path.read_bytes() == _REMOTE_CHAINED_600_LEVELS_DEEP, "The read rewrote config"


def _helper_chain_readers(scope: str) -> dict[str, tuple[str, ...]]:
    """The commands that need no merged configuration, by name, the scoped ones with the scope
    ``scope``."""
    return {
        "list": ("list",),
        "merged-config-get": ("config", "get", "foo"),
        "merged-config-get-cache-dir": ("config", "get", "cache.dir"),
        "scoped-config-get": ("config", "get", f"--{scope}", "foo"),
        "scoped-config-get-json": ("config", "get", f"--{scope}", "--json", "foo"),
    }


@pytest.mark.parametrize("scope", ["local", "global"])
@pytest.mark.parametrize(
    ("reader", "returncode", "stdout", "stderr"),
    [
        pytest.param(
            "list",
            0,
            "Registered stages (1):\n  test/process\n",
            "Discovered {pipeline}\n",
            id="list",
        ),
        pytest.param(
            "merged-config-get", 1, "", "Error: Unknown config key: 'foo'\n", id="merged-config-get"
        ),
        pytest.param(
            "merged-config-get-cache-dir",
            0,
            "cache.dir = .pivot/cache (default)\n",
            "",
            id="merged-config-get-cache-dir",
        ),
        pytest.param(
            "scoped-config-get", 1, "", "Error: Unknown config key: 'foo'\n", id="scoped-config-get"
        ),
        pytest.param(
            "scoped-config-get-json",
            1,
            "",
            "Error: Unknown config key: 'foo'\n",
            id="scoped-config-get-json",
        ),
    ],
)
def test_commands_that_need_no_merged_configuration_read_lists_aliases_chain_600_levels_deep(
    tmp_path: pathlib.Path, scope: str, reader: str, returncode: int, stdout: str, stderr: str
) -> None:
    """The commands that need no merged configuration answer for a config file whose `foo` holds
    lists that aliases nest 600 levels deep as for any other file, in the project file and in the
    global file: `list`, which needs no cache (a config that names none refuses no path), lists
    the stages, `config get` of `cache.dir`, which reads each file alone, gives the default, and
    `config get` of `foo`, with or without a scope, refuses a key it does not know."""
    root, home, path = _helper_chain_project(tmp_path, scope)

    proc = helpers.run_pivot(root, home, *_helper_chain_readers(scope)[reader], timeout=None)

    got = (proc.returncode, proc.stdout, proc.stderr)
    assert got == (returncode, stdout, stderr.format(pipeline=root / "pipeline.py")), got
    assert path.read_bytes() == _LISTS_CHAINED_600_LEVELS_DEEP, "The read rewrote config"
