from __future__ import annotations

import json
import time
from typing import TYPE_CHECKING, cast

import pytest
import ruamel.yaml.comments

from pivot import config_files
from tests import helpers
from tests.cli import config_file_cases

if TYPE_CHECKING:
    import pathlib
    import subprocess


# The first two immutable keys do not share a container: ruamel copies the outer mapping
# at each use as a key. From k2 on, those copies share the keys inside k1.
_KEY0 = "ordereddict({'flag': True})"
_Z_KEY0 = f"ordereddict({{'z': 0, {_KEY0}: 1}})"
_KEY1 = f"ordereddict({{{_KEY0}: 1, {_Z_KEY0}: 2}})"
_Z_KEY1 = f"ordereddict({{'z': 0, {_KEY1}: 1}})"


def _helper_doubling_keys(prefix: str, levels: int) -> str:
    """The spec's mapping-key chain, with distinct anchor names for separate chains."""
    return f"{prefix}0: &{prefix}0 {{flag: true}}\n" + "".join(
        f"{prefix}{level}: &{prefix}{level} "
        + f"{{? *{prefix}{level - 1} : 1, ? {{z: 0, ? *{prefix}{level - 1} : 1}} : 2}}\n"
        for level in range(1, levels + 1)
    )


def _helper_key_rows(levels: int) -> list[tuple[str, str]]:
    """The unchanged small keys and the abbreviated doubled keys of the spec's chain."""
    return [
        ("k0.flag", "True"),
        (f"k1.{_KEY0}", "1"),
        (f"k1.{_Z_KEY0}", "2"),
        (f"k2.{_KEY1}", "1"),
        (f"k2.{_Z_KEY1}", "2"),
        *[
            (f"k{level}.(a mapping)", str(value))
            for level in range(3, levels + 1)
            for value in (1, 2)
        ],
    ]


def _helper_key_document(levels: int) -> dict[str, object]:
    """Each doubled key keeps a separate JSON entry, without changing either small key."""
    return {
        "k0": {"flag": True},
        "k1": {_KEY0: 1, _Z_KEY0: 2},
        "k2": {_KEY1: 1, _Z_KEY1: 2},
        **{f"k{level}": {"(a mapping)": 1, "(a mapping):1": 2} for level in range(3, levels + 1)},
    }


def _helper_plain_rows(rows: list[tuple[str, str]], scope: str = "<scope>") -> str:
    """Rows sorted by their shown key, retaining file order when two keys show one text."""
    return "".join(
        f"{key} = {value} ({scope})\n" for key, value in sorted(rows, key=lambda row: row[0])
    )


def _helper_timed_read(
    root: pathlib.Path, home: pathlib.Path, command: tuple[str, ...]
) -> subprocess.CompletedProcess[str]:
    """A CLI read with a hard deadline as well as the spec's ten-second pass limit."""
    start = time.monotonic()
    proc = helpers.run_pivot(root, home, *command, timeout=30)
    took = time.monotonic() - start
    assert took < 10, f"{command} took {took:.1f} s"
    return proc


_KEYS_14 = (_helper_doubling_keys("k", 14) + "resources: {? *k14 : 7, ? *k13 : 8}\n").encode()
_KEY_ROWS_14 = _helper_key_rows(14) + [
    ("resources.(a mapping)", "7"),
    ("resources.(a mapping)", "8"),
]
_KEY_DOCUMENT_14 = _helper_key_document(14) | {"resources": {"(a mapping)": 7, "(a mapping):1": 8}}


@pytest.mark.parametrize("scope", ["local", "global"])
@pytest.mark.parametrize(
    ("command", "stdout"),
    [
        pytest.param(("config", "list"), _helper_plain_rows(_KEY_ROWS_14), id="list-plain"),
        pytest.param(
            ("config", "list", "--json"),
            json.dumps(_KEY_DOCUMENT_14, indent=2) + "\n",
            id="list-json",
        ),
        pytest.param(
            ("config", "get", "resources"),
            "resources = {(a mapping): 7, (a mapping): 8} (<scope>)\n",
            id="get-plain",
        ),
        pytest.param(
            ("config", "get", "--json", "resources"),
            '{"key": "resources", "value": {"(a mapping)": 7, "(a mapping):1": 8}, '
            + '"source": "<scope>"}\n',
            id="get-json",
        ),
    ],
)
def test_scoped_reads_show_doubled_keys_in_place_without_losing_collisions(
    tmp_path: pathlib.Path, scope: str, command: tuple[str, ...], stdout: str
) -> None:
    """Row 1: only doubled keys abbreviate, not the resource mapping that holds them."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: _KEYS_14})

    proc = _helper_timed_read(root, home, (*command, f"--{scope}"))

    assert len(proc.stdout.encode()) + len(proc.stderr.encode()) < 10_000
    assert (proc.returncode, proc.stdout, proc.stderr) == (
        0,
        stdout.replace("<scope>", scope),
        "",
    )
    assert paths[scope].read_bytes() == _KEYS_14, "The read rewrote config"


_KEYS_30 = (_helper_doubling_keys("k", 30) + "resources: {? *k30 : 1}\n").encode()
_RESOURCE_KEY_REFUSAL = (
    "Error: Invalid config resources in <file>: (a mapping); "
    + "expected Input should be a valid string\n"
)


@pytest.mark.parametrize(
    ("files", "scope", "command", "returncode", "stdout", "stderr"),
    [
        pytest.param(
            {"global": _KEYS_30, "local": _KEYS_30},
            "local",
            command,
            returncode,
            stdout,
            stderr,
            id=case_id,
        )
        for case_id, command, returncode, stdout, stderr in [
            ("list-plain", ("config", "list"), 1, "", _RESOURCE_KEY_REFUSAL),
            ("list-json", ("config", "list", "--json"), 1, "", _RESOURCE_KEY_REFUSAL),
            (
                "get-cache-plain",
                ("config", "get", "cache.dir"),
                0,
                "cache.dir = .pivot/cache (default)\n",
                "",
            ),
            (
                "get-cache-json",
                ("config", "get", "--json", "cache.dir"),
                0,
                '{"key": "cache.dir", "value": ".pivot/cache", "source": "default"}\n',
                "",
            ),
            (
                "get-resources-plain",
                ("config", "get", "resources"),
                0,
                "resources = {(a mapping): 1} (local)\n",
                "",
            ),
            (
                "get-resources-json",
                ("config", "get", "--json", "resources"),
                0,
                '{"key": "resources", "value": {"(a mapping)": 1}, "source": "local"}\n',
                "",
            ),
            ("status", ("status",), 1, "", _RESOURCE_KEY_REFUSAL),
        ]
    ]
    + [
        pytest.param(
            {scope: _KEYS_14},
            scope,
            command,
            returncode,
            stdout,
            stderr,
            id=f"keys14-{scope}-{case_id}",
        )
        for scope in ("local", "global")
        for case_id, command, returncode, stdout, stderr in [
            (
                "merged-list-plain",
                ("config", "list"),
                1,
                "",
                _RESOURCE_KEY_REFUSAL.rstrip("\n")
                + ". "
                + _RESOURCE_KEY_REFUSAL.removeprefix("Error: "),
            ),
            (
                "merged-list-json",
                ("config", "list", "--json"),
                1,
                "",
                _RESOURCE_KEY_REFUSAL.rstrip("\n")
                + ". "
                + _RESOURCE_KEY_REFUSAL.removeprefix("Error: "),
            ),
            (
                "merged-get-plain",
                ("config", "get", "resources"),
                0,
                f"resources = {{(a mapping): 7, (a mapping): 8}} ({scope})\n",
                "",
            ),
            (
                "merged-get-json",
                ("config", "get", "--json", "resources"),
                0,
                '{"key": "resources", "value": {"(a mapping)": 7, "(a mapping):1": 8}, '
                + f'"source": "{scope}"}}\n',
                "",
            ),
            (
                "status",
                ("status",),
                1,
                "",
                _RESOURCE_KEY_REFUSAL.rstrip("\n")
                + ". "
                + _RESOURCE_KEY_REFUSAL.removeprefix("Error: "),
            ),
        ]
    ]
    + [
        pytest.param(
            {scope: config_file_cases.DOUBLING_CHAIN_AT_CACHE_DIR},
            scope,
            command,
            returncode,
            stdout,
            stderr,
            id=f"cache-dir-{scope}-{case_id}",
        )
        for scope in ("local", "global")
        for case_id, command, returncode, stdout, stderr in [
            (
                "scoped-list-plain",
                ("config", "list", f"--{scope}"),
                0,
                f"cache.dir = a list ({scope})\n",
                "",
            ),
            (
                "scoped-list-json",
                ("config", "list", f"--{scope}", "--json"),
                0,
                '{\n  "cache": {\n    "dir": "a list"\n  }\n}\n',
                "",
            ),
            (
                "merged-list-plain",
                ("config", "list"),
                1,
                "",
                "Error: Invalid config cache.dir in <file>: a list; "
                + "expected Input should be a valid string\n",
            ),
            (
                "merged-list-json",
                ("config", "list", "--json"),
                1,
                "",
                "Error: Invalid config cache.dir in <file>: a list; "
                + "expected Input should be a valid string\n",
            ),
            (
                "status",
                ("status",),
                1,
                "",
                "Error: Invalid config cache.dir in <file>: a list; "
                + "expected Input should be a valid string\n",
            ),
        ]
    ],
)
def test_merged_reads_compare_separate_doubled_keys_and_refuse_by_kind_within_ten_seconds(
    tmp_path: pathlib.Path,
    files: dict[str, bytes],
    scope: str,
    command: tuple[str, ...],
    returncode: int,
    stdout: str,
    stderr: str,
) -> None:
    """Merged and scoped inventory: every doubled key or value stays bounded in either file."""
    root, home, paths = helpers.git_project_with_config(tmp_path, files)

    proc = _helper_timed_read(root, home, command)

    assert (proc.returncode, proc.stdout, proc.stderr) == (
        returncode,
        stdout,
        stderr.replace("<file>", str(paths[scope])),
    )
    assert {scope: paths[scope].read_bytes() for scope in files} == files, "The read rewrote config"


_SEPARATE_CHAINS_30 = _helper_doubling_keys("a", 30) + _helper_doubling_keys("b", 30)
_DUPLICATE_KEYS_30 = (
    _SEPARATE_CHAINS_30 + "foo:\n  ? *a30\n  : first\n  ? *b30\n  : second\n"
).encode()
# An alias key's line is its anchor's, not the line where the alias is used.
_DUPLICATE_WORDS = "duplicate key (a mapping) at lines 31 and 62\n"


@pytest.mark.parametrize("scope", ["local", "global"])
@pytest.mark.parametrize(
    "command",
    [
        pytest.param(("config", "list"), id="plain"),
        pytest.param(("config", "list", "--json"), id="json"),
    ],
)
def test_equal_doubled_keys_from_separate_chains_are_still_duplicates_within_ten_seconds(
    tmp_path: pathlib.Path, scope: str, command: tuple[str, ...]
) -> None:
    """Row 3: bounded comparison cannot turn two equal, separately built keys into two entries."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: _DUPLICATE_KEYS_30})

    proc = _helper_timed_read(root, home, (*command, f"--{scope}"))

    assert (proc.returncode, proc.stdout, proc.stderr) == (
        1,
        "",
        f"Error: Invalid YAML in {paths[scope]}: {_DUPLICATE_WORDS}",
    )
    assert paths[scope].read_bytes() == _DUPLICATE_KEYS_30, "The read rewrote config"


def test_import_refuses_equal_doubled_keys_from_separate_chains_within_ten_seconds(
    tmp_path: pathlib.Path,
) -> None:
    """Row 3: import also refuses duplicates while reading the source repository's config."""
    root, home = helpers.git_project(tmp_path)
    source_parent = tmp_path / "source"
    source_parent.mkdir()
    source, source_home, paths = helpers.git_project_with_config(
        source_parent, {"local": _DUPLICATE_KEYS_30}
    )
    for command in (
        ("git", "config", "uploadArchive.allowUnreachable", "true"),
        ("git", "add", "-f", ".pivot/config.yaml"),
        ("git", "commit", "-q", "-m", "source"),
    ):
        helpers.ok(helpers.run_cli(source, source_home, *command, timeout=30))

    proc = _helper_timed_read(root, home, ("import", str(source), "some/path", "--rev", "HEAD"))

    assert (proc.returncode, proc.stdout, proc.stderr) == (
        1,
        "",
        f"Error: Invalid YAML in remote config: {_DUPLICATE_WORDS}",
    )
    assert paths["local"].read_bytes() == _DUPLICATE_KEYS_30, "Import rewrote source config"
    assert not (root / "some" / "path.pvt").exists(), "A refused import wrote an artifact"


# -1 and -2 have the same Python hash. The keys' long equal part precedes the differing
# scalar, so both the duplicate check and ruamel's actual insertion must compare that part.
_UNEQUAL_COLLIDING_KEYS_30 = (
    _SEPARATE_CHAINS_30
    + "resources:\n  ? {? *a30 : 1, last: -1}\n  : 7\n"
    + "  ? {? *b30 : 1, last: -2}\n  : 8\n"
).encode()


@pytest.mark.parametrize("scope", ["local", "global"])
def test_unequal_same_hash_doubled_keys_both_insert_within_ten_seconds(
    tmp_path: pathlib.Path, scope: str
) -> None:
    """Row 3's insertion edge: unequal colliding keys survive both comparisons in file order."""
    root, home, paths = helpers.git_project_with_config(
        tmp_path, {scope: _UNEQUAL_COLLIDING_KEYS_30}
    )

    proc = _helper_timed_read(root, home, ("config", "get", f"--{scope}", "--json", "resources"))

    assert (proc.returncode, proc.stdout, proc.stderr) == (
        0,
        '{"key": "resources", "value": {"(a mapping)": 7, "(a mapping):1": 8}, '
        + f'"source": "{scope}"}}\n',
        "",
    )
    assert paths[scope].read_bytes() == _UNEQUAL_COLLIDING_KEYS_30, "The read rewrote config"


def _helper_full_keys_sharing_one_mapping(levels: int, uses: int) -> bytes:
    """``uses`` mappings in a list under `resources`, each keyed by a copy of `key`: ruamel copies
    the outer mapping at each use as a key, so no key holds a list or mapping twice and each
    shows in full, but every copy holds the one key chain `t<levels>`, which the list then
    holds ``uses`` times."""
    chain = "t0: &t0 {flag: true}\n" + "".join(
        f"t{level}: &t{level} {{? *t{level - 1} : 1}}\n" for level in range(1, levels + 1)
    )
    return (
        chain
        + f"key: &key {{? *t{levels} : 1}}\n"
        + "resources: ["
        + ", ".join(["{? *key : 1}"] * uses)
        + "]\n"
    ).encode()


_FULL_KEYS_SHARING_ONE_MAPPING = _helper_full_keys_sharing_one_mapping(20, 50)


@pytest.mark.parametrize("scope", ["local", "global"])
@pytest.mark.parametrize(
    "command",
    [
        pytest.param(("config", "list"), id="list-plain"),
        pytest.param(("config", "list", "--json"), id="list-json"),
        pytest.param(("status",), id="status"),
    ],
)
def test_merged_refusal_shows_a_value_whose_full_keys_share_a_mapping_by_kind(
    tmp_path: pathlib.Path, scope: str, command: tuple[str, ...]
) -> None:
    """A refused value holds a mapping more than once through keys that show in full, not in
    key form: the refusal shows it as `a list`, as at the base, not each key's whole text."""
    root, home, paths = helpers.git_project_with_config(
        tmp_path, {scope: _FULL_KEYS_SHARING_ONE_MAPPING}
    )

    proc = _helper_timed_read(root, home, command)

    assert (proc.returncode, proc.stdout, proc.stderr) == (
        1,
        "",
        f"Error: Invalid config resources in {paths[scope]}: a list; "
        + "expected Input should be a valid dictionary\n",
    )
    assert paths[scope].read_bytes() == _FULL_KEYS_SHARING_ONE_MAPPING, "The read rewrote config"


@pytest.mark.parametrize("scope", ["local", "global"])
@pytest.mark.parametrize(
    ("command", "stdout"),
    [
        pytest.param(
            ("config", "get", "<scope>", "resources"),
            "resources = a list (<label>)\n",
            id="scoped-get-plain",
        ),
        pytest.param(
            ("config", "get", "<scope>", "--json", "resources"),
            '{"key": "resources", "value": "a list", "source": "<label>"}\n',
            id="scoped-get-json",
        ),
        pytest.param(
            ("config", "get", "resources"),
            "resources = a list (<label>)\n",
            id="merged-get-plain",
        ),
        pytest.param(
            ("config", "get", "--json", "resources"),
            '{"key": "resources", "value": "a list", "source": "<label>"}\n',
            id="merged-get-json",
        ),
    ],
)
def test_get_shows_a_value_whose_full_keys_share_a_mapping_by_kind(
    tmp_path: pathlib.Path, scope: str, command: tuple[str, ...], stdout: str
) -> None:
    """`config get` judges the whole value with every key that shows in full, so a mapping its
    full keys share makes it show as `a list`, not each key's whole text."""
    root, home, paths = helpers.git_project_with_config(
        tmp_path, {scope: _FULL_KEYS_SHARING_ONE_MAPPING}
    )
    scoped_command = tuple(part.replace("<scope>", f"--{scope}") for part in command)

    proc = _helper_timed_read(root, home, scoped_command)

    assert (proc.returncode, proc.stdout, proc.stderr) == (0, stdout.replace("<label>", scope), "")
    assert paths[scope].read_bytes() == _FULL_KEYS_SHARING_ONE_MAPPING, "The read rewrote config"


@pytest.mark.parametrize("scope", ["local", "global"])
@pytest.mark.parametrize("output_json", [False, True], ids=["plain", "json"])
def test_scoped_listing_shows_a_value_whose_full_keys_share_a_mapping_by_kind(
    tmp_path: pathlib.Path, scope: str, output_json: bool
) -> None:
    """A listing row or JSON entry of that value shows it as `a list`; the rows of the key
    chain itself, whose keys share nothing, keep their full keys."""
    root, home, paths = helpers.git_project_with_config(
        tmp_path, {scope: _FULL_KEYS_SHARING_ONE_MAPPING}
    )

    proc = _helper_timed_read(
        root, home, ("config", "list", f"--{scope}", *(("--json",) if output_json else ()))
    )

    assert (proc.returncode, proc.stderr) == (0, "")
    if output_json:
        document = cast("dict[str, object]", json.loads(proc.stdout))
        assert document["resources"] == "a list"
        assert document["t1"] == {"ordereddict({'flag': True})": 1}
    else:
        assert f"resources = a list ({scope})\n" in proc.stdout
        assert f"t1.ordereddict({{'flag': True}}) = 1 ({scope})\n" in proc.stdout
    assert paths[scope].read_bytes() == _FULL_KEYS_SHARING_ONE_MAPPING, "The read rewrote config"


_DOUBLED_MAPPING_VALUE_40 = config_file_cases.mappings_doubled(40).encode()


@pytest.mark.parametrize("scope", ["local", "global"])
@pytest.mark.parametrize(
    ("raw_config", "format_args", "stdout"),
    [
        pytest.param(
            config_file_cases.DOUBLING_CHAIN_UNDER_FOO,
            (),
            "cache.dir = /tmp/c (<scope>)\nfoo = a list (<scope>)\n",
            id="row4-list-plain",
        ),
        pytest.param(
            config_file_cases.DOUBLING_CHAIN_UNDER_FOO,
            ("--json",),
            '{\n  "cache": {\n    "dir": "/tmp/c"\n  },\n  "foo": "a list"\n}\n',
            id="row4-list-json",
        ),
        pytest.param(
            _DOUBLED_MAPPING_VALUE_40,
            (),
            "foo = a mapping (<scope>)\n",
            id="row4b-mapping-plain",
        ),
        pytest.param(
            _DOUBLED_MAPPING_VALUE_40,
            ("--json",),
            '{\n  "foo": "a mapping"\n}\n',
            id="row4b-mapping-json",
        ),
    ],
)
def test_scoped_listing_shows_doubled_values_by_kind_within_ten_seconds(
    tmp_path: pathlib.Path,
    scope: str,
    raw_config: bytes,
    format_args: tuple[str, ...],
    stdout: str,
) -> None:
    """Rows 4 and 4b: the whole doubled value abbreviates before flattening or JSON encoding."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: raw_config})

    proc = _helper_timed_read(root, home, ("config", "list", f"--{scope}", *format_args))

    assert (proc.returncode, proc.stdout, proc.stderr) == (0, stdout.replace("<scope>", scope), "")
    assert paths[scope].read_bytes() == raw_config, "The read rewrote config"


@pytest.mark.parametrize("scope", ["local", "global"])
@pytest.mark.parametrize(
    ("command", "stdout"),
    [
        pytest.param(
            ("config", "get", "<scope>", "cache.dir"),
            "cache.dir = a list (<scope>)\n",
            id="scoped-plain",
        ),
        pytest.param(
            ("config", "get", "<scope>", "--json", "cache.dir"),
            '{"key": "cache.dir", "value": "a list", "source": "<scope>"}\n',
            id="scoped-json",
        ),
        pytest.param(
            ("config", "get", "cache.dir"),
            "cache.dir = a list (<scope>)\n",
            id="merged-plain",
        ),
        pytest.param(
            ("config", "get", "--json", "cache.dir"),
            '{"key": "cache.dir", "value": "a list", "source": "<scope>"}\n',
            id="merged-json",
        ),
    ],
)
def test_get_shows_a_doubled_cache_dir_by_kind_within_ten_seconds(
    tmp_path: pathlib.Path, scope: str, command: tuple[str, ...], stdout: str
) -> None:
    """Row 4c and merged get: both value renderers abbreviate the stored doubled list."""
    raw_config = config_file_cases.DOUBLING_CHAIN_AT_CACHE_DIR
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: raw_config})
    scoped_command = tuple(part.replace("<scope>", f"--{scope}") for part in command)

    proc = _helper_timed_read(root, home, scoped_command)

    assert (proc.returncode, proc.stdout, proc.stderr) == (0, stdout.replace("<scope>", scope), "")
    assert paths[scope].read_bytes() == raw_config, "The read rewrote config"


_REMOTE_KEY_30 = (
    _helper_doubling_keys("k", 30)
    + "remotes:\n  origin: s3://good/origin\n  ? *k30\n  : s3://good/doubled\n"
).encode()
# Remote rows retain their entry order, rather than sorting the masked name before origin.
_REMOTE_PLAIN_30 = _helper_plain_rows(_helper_key_rows(30)) + (
    "remotes.origin = s3://good/origin (<scope>)\n"
    + "remotes.***:2 = s3://good/doubled (<scope>)\n"
)
_REMOTE_DOCUMENT_30 = _helper_key_document(30) | {
    "remotes": {"origin": "s3://good/origin", "***:2": "s3://good/doubled"}
}


@pytest.mark.parametrize("scope", ["local", "global"])
@pytest.mark.parametrize(
    ("format_args", "stdout"),
    [
        pytest.param((), _REMOTE_PLAIN_30, id="plain"),
        pytest.param(("--json",), json.dumps(_REMOTE_DOCUMENT_30, indent=2) + "\n", id="json"),
    ],
)
def test_scoped_listing_masks_a_doubled_remote_key_without_expanding_it(
    tmp_path: pathlib.Path, scope: str, format_args: tuple[str, ...], stdout: str
) -> None:
    """Row 5: a remote key keeps its position-numbered mask, not the ordinary key placeholder."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: _REMOTE_KEY_30})

    proc = _helper_timed_read(root, home, ("config", "list", f"--{scope}", *format_args))

    assert (proc.returncode, proc.stdout, proc.stderr) == (0, stdout.replace("<scope>", scope), "")
    assert paths[scope].read_bytes() == _REMOTE_KEY_30, "The read rewrote config"


@pytest.mark.parametrize("scope", ["local", "global"])
def test_remote_list_keeps_the_base_refusal_type_for_a_doubled_remote_key(
    tmp_path: pathlib.Path, scope: str
) -> None:
    """Row 5: the model still refuses the real CommentedKeyMap, without rendering its contents."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: _REMOTE_KEY_30})

    proc = _helper_timed_read(root, home, ("remote", "list"))

    assert (proc.returncode, proc.stdout, proc.stderr) == (
        1,
        "",
        f"Error: Invalid config remotes in {paths[scope]}: a value of type CommentedKeyMap; "
        + "expected Input should be a valid string\n",
    )
    assert paths[scope].read_bytes() == _REMOTE_KEY_30, "The read rewrote config"


def _helper_parsed_key(entries: str) -> ruamel.yaml.comments.CommentedKeyMap:
    """A real immutable key holding a small doubled chain and the supplied outer entries."""
    document = config_files.parse_yaml(
        _helper_doubling_keys("k", 3) + f"key: {{? {{{entries}}} : 1}}\n", "src", as_dict=False
    )
    return cast("ruamel.yaml.comments.CommentedKeyMap", next(iter(document["key"])))


@pytest.mark.parametrize(
    ("left_entries", "right_entries", "equal", "same_hash"),
    [
        pytest.param("? *k3 : 1, last: -1", "? *k3 : 1, last: -1", True, True, id="equal"),
        pytest.param(
            "? *k3 : 1, last: -1", "? *k3 : 1, last: -2", False, True, id="hash-collision"
        ),
        pytest.param("? *k3 : 1, last: -1", "last: -1, ? *k3 : 1", True, False, id="entry-order"),
    ],
)
def test_parsed_doubled_keys_preserve_ruamel_equality_and_hash_behavior(
    left_entries: str, right_entries: str, equal: bool, same_hash: bool
) -> None:
    """Small equality controls use actual keys, including ruamel's order-dependent hash."""
    left = _helper_parsed_key(left_entries)
    right = _helper_parsed_key(right_entries)
    native_left = ruamel.yaml.comments.CommentedKeyMap(left)
    native_right = ruamel.yaml.comments.CommentedKeyMap(right)

    assert left is not right
    assert (native_left == native_right) is equal
    assert (left == right) is equal
    assert (right == left) is equal
    assert (left != right) is not equal
    assert (left == native_right) is equal
    assert (native_left == right) is equal
    assert (hash(left) == hash(right)) is same_hash
    assert hash(left) == hash(native_left)
    assert hash(right) == hash(native_right)


def test_doubled_keys_with_reordered_entries_keep_both_insertion_positions() -> None:
    """Order changes ruamel's hash, so equal mappings written in two orders stay two keys."""
    document = config_files.parse_yaml(
        _helper_doubling_keys("k", 3)
        + "keys:\n  ? {? *k3 : 1, last: -1}\n  : first\n"
        + "  ? {last: -1, ? *k3 : 1}\n  : second\n",
        "src",
        as_dict=False,
    )
    keys = list(document["keys"])

    assert len(keys) == 2
    assert list(document["keys"].values()) == ["first", "second"]
    assert list(keys[0].values()) == [1, -1]
    assert list(keys[1].values()) == [-1, 1]


@pytest.mark.parametrize("scope", ["local", "global"])
@pytest.mark.parametrize(
    ("raw_config", "rows", "document", "resource_text", "cache_text", "refusal"),
    [
        pytest.param(
            b"resources:\n  ? [a, b]\n  : 1\ncache: {dir: /tmp/c}\n",
            "cache.dir = /tmp/c (<scope>)\nresources.('a', 'b') = 1 (<scope>)\n",
            {"resources": {"('a', 'b')": 1}, "cache": {"dir": "/tmp/c"}},
            "{('a', 'b'): 1}",
            "/tmp/c",
            "Error: Invalid config resources in <file>: ('a', 'b'); "
            + "expected Input should be a valid string\n",
            id="ordinary-list-key",
        ),
        pytest.param(
            b"cache: {dir: [one, two]}\nresources: {cpu: 2}\n",
            "cache.dir = one, two (<scope>)\nresources.cpu = 2 (<scope>)\n",
            {"cache": {"dir": ["one", "two"]}, "resources": {"cpu": 2}},
            "{'cpu': 2}",
            "one, two",
            "Error: Invalid config cache.dir in <file>: ['one', 'two']; "
            + "expected Input should be a valid string\n",
            id="scalar-keys",
        ),
    ],
)
def test_small_non_doubled_controls_keep_existing_command_bytes(
    tmp_path: pathlib.Path,
    scope: str,
    raw_config: bytes,
    rows: str,
    document: dict[str, object],
    resource_text: str,
    cache_text: str,
    refusal: str,
) -> None:
    """Row 6: ordinary keys and values retain their text in every Design-table command."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: raw_config})
    resource_json = json.dumps(
        {"key": "resources", "value": document["resources"], "source": scope}
    )
    cache = cast("dict[str, object]", document["cache"])
    cache_json = json.dumps({"key": "cache.dir", "value": cache["dir"], "source": scope})
    expected = {
        ("config", "list", f"--{scope}"): (0, rows.replace("<scope>", scope), ""),
        ("config", "list", f"--{scope}", "--json"): (0, json.dumps(document, indent=2) + "\n", ""),
        ("config", "get", f"--{scope}", "resources"): (
            0,
            f"resources = {resource_text} ({scope})\n",
            "",
        ),
        ("config", "get", f"--{scope}", "--json", "resources"): (0, resource_json + "\n", ""),
        ("config", "get", "resources"): (0, f"resources = {resource_text} ({scope})\n", ""),
        ("config", "get", "--json", "resources"): (0, resource_json + "\n", ""),
        ("config", "get", f"--{scope}", "cache.dir"): (
            0,
            f"cache.dir = {cache_text} ({scope})\n",
            "",
        ),
        ("config", "get", f"--{scope}", "--json", "cache.dir"): (0, cache_json + "\n", ""),
        ("config", "get", "cache.dir"): (0, f"cache.dir = {cache_text} ({scope})\n", ""),
        ("config", "get", "--json", "cache.dir"): (0, cache_json + "\n", ""),
        ("config", "list"): (1, "", refusal.replace("<file>", str(paths[scope]))),
        ("config", "list", "--json"): (1, "", refusal.replace("<file>", str(paths[scope]))),
        ("status",): (1, "", refusal.replace("<file>", str(paths[scope]))),
        ("remote", "list"): (1, "", refusal.replace("<file>", str(paths[scope]))),
    }

    for command, outcome in expected.items():
        proc = helpers.run_pivot(root, home, *command, timeout=30)
        assert (proc.returncode, proc.stdout, proc.stderr) == outcome, command

    assert paths[scope].read_bytes() == raw_config, "The reads rewrote config"


@pytest.mark.parametrize("scope", ["local", "global"])
@pytest.mark.parametrize(
    ("format_args", "stdout"),
    [
        pytest.param(
            (),
            "foo.left.remotes = {'v': 1} (<scope>)\n" + "foo.right.remotes = {'v': 1} (<scope>)\n",
            id="plain",
        ),
        pytest.param(
            ("--json",),
            json.dumps(
                {"foo": {"left": {"remotes": {"v": 1}}, "right": {"remotes": {"v": 1}}}},
                indent=2,
            )
            + "\n",
            id="json",
        ),
    ],
)
def test_listings_keep_shared_nested_remotes_as_separate_leaves(
    tmp_path: pathlib.Path, scope: str, format_args: tuple[str, ...], stdout: str
) -> None:
    """A nested remotes mapping is a displayed leaf, not a repeated branch to flatten."""
    raw_config = b"foo: {left: {remotes: &m {v: 1}}, right: {remotes: *m}}\n"
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: raw_config})

    proc = _helper_timed_read(root, home, ("config", "list", f"--{scope}", *format_args))

    assert (proc.returncode, proc.stdout, proc.stderr) == (0, stdout.replace("<scope>", scope), "")
    assert paths[scope].read_bytes() == raw_config, "The read rewrote config"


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

    proc = _helper_timed_read(root, home, (*command, f"--{scope}"))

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

    proc = _helper_timed_read(root, home, scoped_command)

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

    proc = _helper_timed_read(root, home, ("config", "get", f"--{scope}", "--json", "cache.dir"))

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

    proc = _helper_timed_read(root, home, ("config", "get", f"--{scope}", "--json", "resources"))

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
    """Decision 5 at any depth: the scoped read first meets the chain through the alias outside
    `p` and walks its 1,000 levels without passing Python's recursion limit, so each displayed
    value that holds a list or mapping twice, `p` included, shows by its kind, never its text or
    `cannot build the value`."""
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: raw_config})
    scoped_command = tuple(part.replace("<scope>", f"--{scope}") for part in command)

    proc = _helper_timed_read(root, home, scoped_command)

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

    proc = _helper_timed_read(root, home, scoped_command)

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
    """Row 8: an unrelated chain cannot reject a showable getter, at 1,000 or 800 levels."""
    raw_config = (
        _helper_chain_in_pairs("a", "[1]", "[<previous>]", levels)
        + f"unrelated: *a{levels - 1}\n"
        + "cache: {dir: /tmp/ordinary-cache}\n"
    ).encode()
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: raw_config})

    proc = _helper_timed_read(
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
    """Row 8 control: listing still renders the unrelated non-doubled chain and refuses it."""
    raw_config = (
        _helper_chain_in_pairs("a", "[1]", "[<previous>]", 1000)
        + "unrelated: *a999\n"
        + "cache: {dir: /tmp/ordinary-cache}\n"
    ).encode()
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: raw_config})

    proc = _helper_timed_read(root, home, ("config", "list", f"--{scope}", *format_args))

    assert (proc.returncode, proc.stdout, proc.stderr) == (
        1,
        "",
        f"Error: Invalid YAML in {paths[scope]}: cannot build the value at line 1001\n",
    )
    assert paths[scope].read_bytes() == raw_config, "The read rewrote config"
