import pathlib

import pytest

from pivot import config_files
from tests import helpers

_SCOPES = [
    pytest.param("local", (), id="local"),
    pytest.param("global", ("--global",), id="global"),
]
_EDITS = [
    pytest.param(
        b"",
        ("set", "cache.dir", "y"),
        "Set cache.dir = y in {scope} config\n",
        {"cache": {"dir": "y"}},
        id="set",
    ),
    pytest.param(
        b"cache: {dir: x}\n",
        ("unset", "cache.dir"),
        "Removed cache.dir from {scope} config\n",
        {},
        id="unset",
    ),
]

# Captured at 0edf9c16 with the installed CLI through helpers.run_pivot:
# pivot config set cache.dir y [--global]; pivot config unset cache.dir [--global].
_CACHE_BYTES = {"set": b"cache:\n  dir: y\n", "unset": b""}
_SHORT_KEY_BYTES = (
    b"k:\n  {field_000: 0, field_001: 1, field_002: 2, field_003: 3, field_004: 4}: kept\n"
)


@pytest.mark.parametrize(
    "key_text",
    [
        pytest.param(
            "{" + ", ".join(f"key{index}: value{index}" for index in range(10)) + "}",
            id="mapping",
        ),
        pytest.param(
            "[" + ", ".join(f"item_{index:03}" for index in range(30)) + "]",
            id="list",
        ),
    ],
)
def test_config_set_preserves_a_long_flow_key_with_an_end_comment(
    tmp_path: pathlib.Path, key_text: str
) -> None:
    before = f"k:\n  ? {key_text} # key comment\n  : kept\n".encode()
    root, home, paths = helpers.git_project_with_config(tmp_path, {"local": before})
    path = paths["local"]

    proc = helpers.run_pivot(root, home, "config", "set", "cache.dir", "y")

    assert (proc.returncode, proc.stdout, proc.stderr) == (
        0,
        "Set cache.dir = y in local config\n",
        "",
    )
    document = config_files.parse_yaml(path.read_bytes(), path, as_dict=True)
    assert document.pop("cache") == {"dir": "y"}
    assert document == config_files.parse_yaml(before, "before", as_dict=True)


@pytest.mark.parametrize(("scope", "scope_args"), _SCOPES)
@pytest.mark.parametrize(("before_cache", "edit", "output", "expected_cache"), _EDITS)
@pytest.mark.parametrize(
    "item_count",
    [
        pytest.param(10, id="mapping-key-140-chars"),
        pytest.param(75, id="mapping-key-1115-chars-over-scanner-limit"),
    ],
)
def test_config_edit_preserves_a_long_flow_mapping_key(
    tmp_path: pathlib.Path,
    scope: str,
    scope_args: tuple[str, ...],
    before_cache: bytes,
    edit: tuple[str, ...],
    output: str,
    expected_cache: dict[str, object],
    item_count: int,
) -> None:
    key_text = ", ".join(f"field_{index:03}: {index}" for index in range(item_count))
    # Explicit keys let the input parse even beyond the scanner's implicit-key limit of 1024.
    before = f"k:\n  ? {{{key_text}}}\n  : kept\n".encode() + before_cache
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: before})
    path = paths[scope]

    proc = helpers.run_pivot(root, home, "config", *edit, *scope_args)

    assert (proc.returncode, proc.stdout, proc.stderr) == (0, output.format(scope=scope), "")
    document = config_files.parse_yaml(path.read_bytes(), path, as_dict=True)
    entries = document.pop("k")
    assert len(entries) == 1
    ((key, value),) = entries.items()
    assert list(key.items()) == [(f"field_{index:03}", index) for index in range(item_count)]
    assert value == "kept"
    assert document == expected_cache


@pytest.mark.parametrize(("scope", "scope_args"), _SCOPES)
@pytest.mark.parametrize(("before_cache", "edit", "output", "expected_cache"), _EDITS)
@pytest.mark.parametrize(
    "item_count",
    [
        pytest.param(30, id="list-key-300-chars"),
        pytest.param(110, id="list-key-1100-chars-over-scanner-limit"),
    ],
)
def test_config_edit_preserves_a_long_flow_list_key(
    tmp_path: pathlib.Path,
    scope: str,
    scope_args: tuple[str, ...],
    before_cache: bytes,
    edit: tuple[str, ...],
    output: str,
    expected_cache: dict[str, object],
    item_count: int,
) -> None:
    key_text = ", ".join(f"item_{index:03}" for index in range(item_count))
    before = f"k:\n  ? [{key_text}]\n  : kept\n".encode() + before_cache
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: before})
    path = paths[scope]

    proc = helpers.run_pivot(root, home, "config", *edit, *scope_args)

    assert (proc.returncode, proc.stdout, proc.stderr) == (0, output.format(scope=scope), "")
    document = config_files.parse_yaml(path.read_bytes(), path, as_dict=True)
    entries = document.pop("k")
    assert len(entries) == 1
    ((key, value),) = entries.items()
    assert list(key) == [f"item_{index:03}" for index in range(item_count)]
    assert value == "kept"
    assert document == expected_cache


@pytest.mark.parametrize(("scope", "scope_args"), _SCOPES)
@pytest.mark.parametrize(("before_cache", "edit", "output", "expected_cache"), _EDITS)
def test_config_edit_keeps_the_base_bytes_of_a_short_flow_key(
    tmp_path: pathlib.Path,
    scope: str,
    scope_args: tuple[str, ...],
    before_cache: bytes,
    edit: tuple[str, ...],
    output: str,
    expected_cache: dict[str, object],
) -> None:
    key_text = ", ".join(f"field_{index:03}: {index}" for index in range(5))
    before = f"k:\n  ? {{{key_text}}}\n  : kept\n".encode() + before_cache
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: before})
    path = paths[scope]

    proc = helpers.run_pivot(root, home, "config", *edit, *scope_args)

    assert (proc.returncode, proc.stdout, proc.stderr) == (0, output.format(scope=scope), "")
    written = path.read_bytes()
    assert written == _SHORT_KEY_BYTES + _CACHE_BYTES[edit[0]]
    document = config_files.parse_yaml(written, path, as_dict=True)
    entries = document.pop("k")
    assert len(entries) == 1
    ((key, value),) = entries.items()
    assert list(key.items()) == [(f"field_{index:03}", index) for index in range(5)]
    assert value == "kept"
    assert document == expected_cache


# Keep the captured wrapping, including spaces before newlines, rather than widening all YAML.
@pytest.mark.parametrize(("scope", "scope_args"), _SCOPES)
@pytest.mark.parametrize(("before_cache", "edit", "output", "expected_cache"), _EDITS)
@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        pytest.param(
            b"# keep\nresources:\n  gpu: 2\n",
            b"# keep\nresources:\n  gpu: 2\n",
            {"resources": {"gpu": 2}},
            id="no-flow-key",
        ),
        pytest.param(
            b"note: one two three four five six seven eight nine ten eleven twelve thirteen "
            + b"fourteen fifteen sixteen seventeen eighteen nineteen twenty\n",
            b"note: one two three four five six seven eight nine ten eleven twelve thirteen \n"
            + b"  fourteen fifteen sixteen seventeen eighteen nineteen twenty\n",
            {
                "note": "one two three four five six seven eight nine ten eleven twelve thirteen "
                + "fourteen fifteen sixteen seventeen eighteen nineteen twenty"
            },
            id="long-plain-scalar",
        ),
        pytest.param(
            (
                "remotes:\n  origin: s3://bucket/" + "very-long-path-segment/" * 8 + "data\n"
            ).encode(),
            b"remotes:\n  origin: \n"
            + b"    s3://bucket/very-long-path-segment/very-long-path-segment/"
            + b"very-long-path-segment/very-long-path-segment/very-long-path-segment/"
            + b"very-long-path-segment/very-long-path-segment/very-long-path-segment/data\n",
            {"remotes": {"origin": "s3://bucket/" + "very-long-path-segment/" * 8 + "data"}},
            id="long-remote-url",
        ),
        pytest.param(
            ("items: [" + ", ".join(f"item_{index:03}" for index in range(30)) + "]\n").encode(),
            b"items: [item_000, item_001, item_002, item_003, item_004, item_005, item_006, \n"
            + b"    item_007, item_008, item_009, item_010, item_011, item_012, item_013, \n"
            + b"    item_014, item_015, item_016, item_017, item_018, item_019, item_020, \n"
            + b"    item_021, item_022, item_023, item_024, item_025, item_026, item_027, \n"
            + b"    item_028, item_029]\n",
            {"items": [f"item_{index:03}" for index in range(30)]},
            id="long-flow-list-value",
        ),
        pytest.param(
            (
                "items: {" + ", ".join(f"field_{index:03}: {index}" for index in range(10)) + "}\n"
            ).encode(),
            b"items: {field_000: 0, field_001: 1, field_002: 2, field_003: 3, field_004: 4, \n"
            + b"    field_005: 5, field_006: 6, field_007: 7, field_008: 8, field_009: 9}\n",
            {"items": {f"field_{index:03}": index for index in range(10)}},
            id="long-flow-mapping-value",
        ),
    ],
)
def test_config_edit_keeps_the_base_bytes_without_a_long_flow_key(
    tmp_path: pathlib.Path,
    scope: str,
    scope_args: tuple[str, ...],
    before_cache: bytes,
    edit: tuple[str, ...],
    output: str,
    expected_cache: dict[str, object],
    before: bytes,
    after: bytes,
    expected: dict[str, object],
) -> None:
    root, home, paths = helpers.git_project_with_config(tmp_path, {scope: before + before_cache})
    path = paths[scope]

    proc = helpers.run_pivot(root, home, "config", *edit, *scope_args)

    assert (proc.returncode, proc.stdout, proc.stderr) == (0, output.format(scope=scope), "")
    written = path.read_bytes()
    assert written == after + _CACHE_BYTES[edit[0]]
    document = config_files.parse_yaml(written, path, as_dict=True)
    assert document == expected | expected_cache
