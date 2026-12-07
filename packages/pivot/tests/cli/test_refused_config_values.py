"""A config value Pivot's config model refuses, or a config file that is not UTF-8, fails each
command that reads the merged config with one `Error` line naming the file, never with pydantic's
text or `Unexpected <exception>`. A refused value's line names its key, the file in effect for it
(the project file when that file sets the key, else the global file), the value and the model's
rule, one clause per refused value, never a remote URL's credentials: a refused remote value that
is neither text nor bytes shows by its kind alone. `config get`, `config set` and `config unset`,
which work on one value of one file, keep working on a refused value. Pivot reads and writes a
config file as UTF-8 whatever the locale's codec. Each test names the case it checks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from pivot import config
from tests import helpers

if TYPE_CHECKING:
    import pathlib
    import subprocess

_PIPELINE = """\
from pivot import Pipeline, stage


@stage
def process(value: str) -> str:
    return value.upper()


with Pipeline("test") as pipeline:
    process(pipeline.input("input.txt", t=str))
"""

# A config file holding a byte that is not UTF-8: a Latin-1 `é` in a comment
_NOT_UTF8 = b"core:\n  max_workers: 2\n# caf\xe9\n"

# A config file the model refuses, and its clause for the file `{file}` that holds it
_REFUSED_WORKERS = b"core:\n  max_workers: x\n"
_WORKERS_CLAUSE = (
    "Invalid config core.max_workers in {file}: 'x'; "
    + "expected Input should be a valid integer, unable to parse string as an integer"
)

# A key holding a URL whose password holds a space, where the URL user-info rule
# (`display.redact_url_credentials`) ends the URL and hides nothing, and the parts of it no output
# may show
_URL_KEY = "foo.s3://u:SEC RET@b/x"
_URL_KEY_PARTS = ("SEC", "RET", "b/x")

_NO_REMOTES = "No remotes configured.\nUse 'pivot config set remotes.<name> <url>' to add one.\n"

# Text no failing command prints: the CLI's words for an exception it does not handle, and
# pydantic's own wording of a refused value, the prefix it puts before a validator's message among
# them
_LEAKS = (
    "Unexpected",
    "validation error for",
    "[type=",
    "errors.pydantic.dev",
    "Value error,",
    "Traceback",
)

# Commands that read the merged config before they do anything else
_MERGED_READERS = [
    pytest.param(("config", "list"), id="config-list"),
    pytest.param(("status",), id="status"),
    pytest.param(("push",), id="push"),
    pytest.param(("remote", "list"), id="remote-list"),
]


def _helper_project_file(root: pathlib.Path) -> pathlib.Path:
    return root / ".pivot" / "config.yaml"


def _helper_global_file(home: pathlib.Path) -> pathlib.Path:
    return home / ".config" / "pivot" / "config.yaml"


def _helper_project(
    tmp_path: pathlib.Path, project_config: bytes, global_config: bytes | None = None
) -> tuple[pathlib.Path, pathlib.Path]:
    """A `helpers.git_project` under `tmp_path` (root `tmp_path/project`, home `tmp_path/home`)
    with `_PIPELINE` and its input `data/raw/input.txt`, its project file holding
    `project_config` and, when given, its global file holding `global_config`."""
    root, home = helpers.git_project(tmp_path)
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "input.txt").write_text("input\n")
    (root / "pipeline.py").write_text(_PIPELINE)
    _helper_project_file(root).write_bytes(project_config)
    if global_config is not None:
        global_file = _helper_global_file(home)
        global_file.parent.mkdir(parents=True, exist_ok=True)
        global_file.write_bytes(global_config)
    return root, home


def _helper_fails_with(proc: subprocess.CompletedProcess[str], line: str) -> None:
    """`proc` exited 1, `line` is its one stderr line starting `Error`, and its output holds none
    of `_LEAKS`."""
    output = proc.stdout + proc.stderr
    assert proc.returncode == 1, output
    errors = [found for found in proc.stderr.splitlines() if found.startswith("Error")]
    assert errors == [line], output
    assert [leak for leak in _LEAKS if leak in output] == [], output


def _helper_unknown_state_dir_warning(root: pathlib.Path) -> str:
    """The warning a command that needs no state directory prints for `root`'s project file
    holding `_NOT_UTF8`, with the codec's own message for those bytes."""
    try:
        _NOT_UTF8.decode("utf-8")
    except UnicodeDecodeError as error:
        return (
            f"{_helper_project_file(root)} is not valid UTF-8: {error}. "
            + "The state directory is unknown; Pivot uses the default .pivot."
        )
    raise AssertionError("the bytes of _NOT_UTF8 decode as UTF-8")


@pytest.mark.parametrize("args", _MERGED_READERS)
def test_a_refused_project_value_fails_naming_the_project_file(
    tmp_path: pathlib.Path, args: tuple[str, ...]
) -> None:
    """A value the project file sets and the model refuses fails the command in one line
    naming its key, the project file, the value and the model's rule."""
    root, home = _helper_project(tmp_path, _REFUSED_WORKERS)

    proc = helpers.run_pivot(root, home, *args)

    _helper_fails_with(proc, "Error: " + _WORKERS_CLAUSE.format(file=_helper_project_file(root)))


@pytest.mark.parametrize("args", _MERGED_READERS)
def test_a_refused_global_value_fails_naming_the_global_file(
    tmp_path: pathlib.Path, args: tuple[str, ...]
) -> None:
    """A refused value only the global file sets is named in the global file."""
    root, home = _helper_project(tmp_path, b"core:\n  run_history_retention: 5\n", _REFUSED_WORKERS)

    proc = helpers.run_pivot(root, home, *args)

    _helper_fails_with(proc, "Error: " + _WORKERS_CLAUSE.format(file=_helper_global_file(home)))


def test_a_refused_value_both_files_set_is_named_in_the_project_file(
    tmp_path: pathlib.Path,
) -> None:
    """When both files set the refused key, the project file's value is the one in effect,
    so the line names the project file and never the global one."""
    root, home = _helper_project(tmp_path, _REFUSED_WORKERS, _REFUSED_WORKERS)

    proc = helpers.run_pivot(root, home, "status")

    _helper_fails_with(proc, "Error: " + _WORKERS_CLAUSE.format(file=_helper_project_file(root)))
    assert str(_helper_global_file(home)) not in proc.stderr, proc.stderr


def test_a_refused_global_mapping_key_is_named_in_the_global_file(
    tmp_path: pathlib.Path,
) -> None:
    """A global integer mapping key is named in the global file, not its project's mapping."""
    root, home = _helper_project(
        tmp_path, b"remotes:\n  origin: s3://b/p\n", b"remotes:\n  1: s3://b/p\n"
    )

    proc = helpers.run_pivot(root, home, "status")

    _helper_fails_with(
        proc,
        f"Error: Invalid config remotes in {_helper_global_file(home)}: an integer; "
        + "expected Input should be a valid string",
    )


@pytest.mark.parametrize(
    ("project_config", "shown"),
    [
        pytest.param(b"remotes:\n  2024-01-01: s3://b/p\n", "a value of type date", id="date"),
        pytest.param(b"remotes:\n  ~: s3://b/p\n", "null", id="null"),
    ],
)
def test_a_refused_mapping_key_neither_string_nor_integer_is_named_in_its_file(
    tmp_path: pathlib.Path, project_config: bytes, shown: str
) -> None:
    """A project mapping key YAML reads as neither a string nor an integer is named in the
    project file by its mapping's key, as an integer key is, and, as a refused value under
    `remotes`, shows by its kind; no global file exists."""
    root, home = _helper_project(tmp_path, project_config)

    proc = helpers.run_pivot(root, home, "status")

    _helper_fails_with(
        proc,
        f"Error: Invalid config remotes in {_helper_project_file(root)}: {shown}; "
        + "expected Input should be a valid string",
    )


def test_a_refused_nan_key_is_named_in_the_project_file(tmp_path: pathlib.Path) -> None:
    """A project resource key YAML reads as NaN, which equals no value, itself included, is
    named in the project file that holds it, not taken for a key no file holds and named in the
    global file; no global file exists."""
    root, home = _helper_project(tmp_path, b"resources:\n  .nan: 1\n")

    proc = helpers.run_pivot(root, home, "status")

    _helper_fails_with(
        proc,
        f"Error: Invalid config resources in {_helper_project_file(root)}: nan; "
        + "expected Input should be a valid string",
    )


@pytest.mark.parametrize(
    ("project_config", "global_config", "clause"),
    [
        pytest.param(
            b'remotes:\n  "[key]": s3://b/p\n',
            None,
            "Invalid config remotes.[key] in {project_file}: 's3://***'; "
            + "Invalid remote name '[key]': must be alphanumeric, hyphens, or underscores",
            id="remote",
        ),
        pytest.param(
            b'resources:\n  "[key]": 0\n',
            None,
            "Invalid config resources.[key] in {project_file}: 0; "
            + "expected Input should be greater than 0",
            id="resource",
        ),
        pytest.param(
            b"remotes:\n  origin: s3://b/p\n",
            b'remotes:\n  "[key]": s3://b/p\n',
            "Invalid config remotes.[key] in {global_file}: 's3://***'; "
            + "Invalid remote name '[key]': must be alphanumeric, hyphens, or underscores",
            id="global-remote",
        ),
    ],
)
def test_a_refused_value_at_a_key_named_like_pydantic_s_key_marker_is_named_by_its_key(
    tmp_path: pathlib.Path, project_config: bytes, global_config: bytes | None, clause: str
) -> None:
    """A remote or a resource literally named `[key]`, the part pydantic's location gives a
    refused mapping key, is a refused value, not a refused key: it is named by its own key in
    the file that holds it, the project file when no global file exists, the global file when
    only the global file holds it."""
    root, home = _helper_project(tmp_path, project_config, global_config)

    proc = helpers.run_pivot(root, home, "status")

    _helper_fails_with(
        proc,
        "Error: "
        + clause.format(
            project_file=_helper_project_file(root), global_file=_helper_global_file(home)
        ),
    )


@pytest.mark.parametrize(
    ("project_config", "global_config", "clause"),
    [
        pytest.param(
            b'resources:\n  "None": 1\n',
            b"resources:\n  ~: 0\n",
            "Invalid config resources in {global_file}: None; "
            + "expected Input should be a valid string. "
            + "Invalid config resources in {global_file}: 0; "
            + "expected Input should be greater than 0",
            id="global-null-key-beside-project-string-key-None",
        ),
        pytest.param(
            b"resources:\n  1: 2\n",
            b'resources:\n  "1": 0\n',
            "Invalid config resources.1 in {global_file}: 0; "
            + "expected Input should be greater than 0. "
            + "Invalid config resources in {project_file}: 1; "
            + "expected Input should be a valid string",
            id="global-string-key-1-beside-project-integer-key-1",
        ),
        pytest.param(
            b'remotes:\n  "None": s3://b/p\n',
            b"remotes:\n  ~: s3://b/p\n",
            "Invalid config remotes in {global_file}: null; "
            + "expected Input should be a valid string",
            id="global-null-remote-key-beside-project-string-key-None",
        ),
    ],
)
def test_a_refused_value_is_named_in_the_file_that_holds_its_own_key(
    tmp_path: pathlib.Path, project_config: bytes, global_config: bytes, clause: str
) -> None:
    """A refused value is named in the file that holds its own key, never in a file that holds
    a key of another type pydantic's location writes the same way: the value 0 at the global
    null key is the global file's, though the project file holds the string key `"None"`, the
    value 0 at the global string key `"1"` is the global file's, though the project file holds
    the integer key 1, and a global null remote key, which the model refuses itself, is the
    global file's, though the project file holds the string key `"None"`. The clauses follow
    the merged mapping's order, the global file's keys first."""
    root, home = _helper_project(tmp_path, project_config, global_config)

    proc = helpers.run_pivot(root, home, "status")

    _helper_fails_with(
        proc,
        "Error: "
        + clause.format(
            project_file=_helper_project_file(root), global_file=_helper_global_file(home)
        ),
    )


def test_a_refused_key_whose_value_is_a_mapping_is_named_in_its_file(
    tmp_path: pathlib.Path,
) -> None:
    """A refused project mapping key whose value is itself a mapping is named in the project
    file, which holds the key, and its value, which the model refuses too, has its own clause
    there; no global file exists."""
    root, home = _helper_project(tmp_path, b"resources:\n  1:\n    x: 1\n")
    project_file = _helper_project_file(root)

    proc = helpers.run_pivot(root, home, "status")

    _helper_fails_with(
        proc,
        f"Error: Invalid config resources in {project_file}: 1; "
        + "expected Input should be a valid string. "
        + f"Invalid config resources in {project_file}: "
        + "{'x': 1}; expected Input should be a valid integer",
    )


@pytest.mark.parametrize(
    ("project_config", "clause"),
    [
        pytest.param(
            b"remotes:\n  origin: 5\n",
            "Invalid config remotes.origin in {file}: an integer; "
            + "expected Input should be a valid string",
            id="remote-url-not-a-string",
        ),
        pytest.param(
            b"cache:\n  checkout_mode: [bogus]\n",
            "Invalid config cache.checkout_mode in {file}: 'bogus'; "
            + "expected Input should be 'hardlink', 'symlink' or 'copy'",
            id="list-item-named-by-its-list",
        ),
        pytest.param(
            b"core: 5\n",
            "Invalid config core in {file}: 5; "
            + "expected Input should be a valid dictionary or instance of CoreConfig",
            id="section-not-a-mapping",
        ),
        pytest.param(
            b"core:\n  max_workers: 0\n",
            "Invalid config core.max_workers in {file}: 0; max_workers cannot be 0",
            id="validator-message-alone",
        ),
        pytest.param(
            b"resources:\n  gpu: 1\n  GPU: 2\n",
            "Invalid config resources in {file}: {{'gpu': 1, 'GPU': 2}}; "
            + "resource 'GPU' is declared more than once",
            id="validator-rule-over-several-entries",
        ),
        pytest.param(
            b"cache: {dir: !!pairs [{a: &x [1]}, {b: *x}]}\n",
            "Invalid config cache.dir in {file}: a list; expected Input should be a valid string",
            id="value-holding-one-list-twice-by-its-kind",
        ),
        pytest.param(
            b"cache: {dir: [&x sharedscalarname, *x]}\n",
            "Invalid config cache.dir in {file}: ['sharedscalarname', 'sharedscalarname']; "
            + "expected Input should be a valid string",
            id="value-holding-one-text-twice-as-written",
        ),
    ],
)
def test_a_refused_value_is_named_by_its_key_value_and_rule(
    tmp_path: pathlib.Path, project_config: bytes, clause: str
) -> None:
    """The key is the value's path up to its first list index (a list item is named by its
    list's key), the value is the one refused, and the rule is pydantic's message after
    `expected`, or a message one of Pivot's own validators raises alone, without pydantic's
    `Value error, `. A value that holds one list or mapping more than once, through aliases, at
    any depth (in a `!!pairs` pair too), shows by its kind alone; one that holds one text twice
    shows whole."""
    root, home = _helper_project(tmp_path, project_config)

    proc = helpers.run_pivot(root, home, "status")

    _helper_fails_with(proc, "Error: " + clause.format(file=_helper_project_file(root)))


_STATE_DIR_READERS = [
    pytest.param(("config", "list"), id="config-list"),
    pytest.param(("remote", "list"), id="remote-list"),
    pytest.param(("status",), id="status"),
    pytest.param(("doctor",), id="doctor"),
]


@pytest.mark.parametrize("args", _STATE_DIR_READERS)
@pytest.mark.parametrize(
    ("value", "shown"),
    [
        pytest.param("5", "5", id="integer"),
        pytest.param("True", "True", id="boolean"),
        pytest.param("0x10", "16", id="hex"),
    ],
)
def test_a_state_dir_that_is_not_a_string_reads_the_same_in_every_command(
    tmp_path: pathlib.Path, args: tuple[str, ...], value: str, shown: str
) -> None:
    """A `core.state_dir` that is not a string is refused in the one shared line, naming the key,
    the project file, the value and the rule, by `config list` and `remote list` as by `status`
    and `doctor`."""
    root, home = _helper_project(tmp_path, f"core:\n  state_dir: {value}\n".encode())

    proc = helpers.run_pivot(root, home, *args)

    _helper_fails_with(
        proc,
        f"Error: Invalid config core.state_dir in {_helper_project_file(root)}: {shown}; "
        + "expected Input should be a valid string",
    )


@pytest.mark.parametrize(
    "args",
    [
        pytest.param(("status",), id="status"),
        pytest.param(("push",), id="push"),
        pytest.param(("checkout",), id="checkout"),
        pytest.param(("gc", "--dry-run"), id="gc-dry-run"),
        pytest.param(("doctor",), id="doctor"),
        pytest.param(("config", "list"), id="config-list"),
    ],
)
def test_a_cache_dir_holding_a_nul_byte_is_refused_naming_its_file(
    tmp_path: pathlib.Path, args: tuple[str, ...]
) -> None:
    """A `cache.dir` that holds a NUL byte names no path any command can use, so the model
    refuses it: one line naming `cache.dir`, the project file and the rule."""
    root, home = _helper_project(tmp_path, b'cache:\n  dir: "a\\0b"\n')

    proc = helpers.run_pivot(root, home, *args)

    _helper_fails_with(
        proc,
        f"Error: Invalid config cache.dir in {_helper_project_file(root)}: 'a\\x00b'; "
        + "a path holds no NUL byte",
    )


def test_each_refused_value_has_its_own_clause_in_the_model_s_order(
    tmp_path: pathlib.Path,
) -> None:
    """Two refused values give two clauses, in the model's field order, joined by `. `."""
    root, home = _helper_project(tmp_path, b"core:\n  max_workers: x\n  run_history_retention: 0\n")
    project_file = _helper_project_file(root)

    proc = helpers.run_pivot(root, home, "status")

    _helper_fails_with(
        proc,
        "Error: "
        + _WORKERS_CLAUSE.format(file=project_file)
        + f". Invalid config core.run_history_retention in {project_file}: 0; "
        + "expected Input should be greater than 0",
    )


def test_a_refused_value_whose_key_holds_a_newline_stays_on_one_line(
    tmp_path: pathlib.Path,
) -> None:
    """A refused remote name holding a newline is masked in both the dotted key and the rule."""
    root, home = _helper_project(tmp_path, b'remotes:\n  "bad\\nname": s3://b/p\n')
    project_file = _helper_project_file(root)

    proc = helpers.run_pivot(root, home, "status")

    _helper_fails_with(
        proc,
        f"Error: Invalid config remotes.*** in {project_file}: 's3://***'; "
        + "Invalid remote name '***': must be alphanumeric, hyphens, or underscores",
    )


@pytest.mark.parametrize("args", _MERGED_READERS)
def test_a_refused_value_whose_key_holds_a_url_names_the_key_up_to_its_first_scheme_separator(
    tmp_path: pathlib.Path, args: tuple[str, ...]
) -> None:
    """Each command that reads the merged configuration names a refused resource whose name holds
    `://` by its text up to the first `://`, then `***`: no part of the URL after it shows, a
    password holding a space included."""
    root, home = _helper_project(tmp_path, b"resources:\n  's3://u:SEC RET@b/x': notint\n")

    proc = helpers.run_pivot(root, home, *args)

    _helper_fails_with(
        proc,
        f"Error: Invalid config resources.s3://*** in {_helper_project_file(root)}: 'notint'; "
        + "expected Input should be a valid integer, unable to parse string as an integer",
    )
    output = proc.stdout + proc.stderr
    assert [part for part in _URL_KEY_PARTS if part in output] == [], output


@pytest.mark.parametrize("args", _MERGED_READERS)
def test_a_refused_mapping_shows_each_key_up_to_its_first_scheme_separator(
    tmp_path: pathlib.Path, args: tuple[str, ...]
) -> None:
    """A refused resource mapping, two names the model's resource-name rule makes equal, shows
    each of its keys that holds `://` by its text up to the first `://`, then `***`, keeping
    every entry, and so does the rule that names a resource declared twice, in each command
    that reads the merged configuration."""
    root, home = _helper_project(
        tmp_path, b"resources:\n  's3://u:SEC RET@b/x': 1\n  's3://u:sec ret@b/x': 2\n"
    )

    proc = helpers.run_pivot(root, home, *args)

    _helper_fails_with(
        proc,
        f"Error: Invalid config resources in {_helper_project_file(root)}: "
        + "{'s3://***': 1, 's3://***': 2}; resource 's3://***' is declared more than once",
    )
    output = proc.stdout + proc.stderr
    assert [part for part in (*_URL_KEY_PARTS, "sec ret") if part in output] == [], output


def test_a_refused_set_shows_each_member_up_to_its_first_scheme_separator(
    tmp_path: pathlib.Path,
) -> None:
    """A refused YAML `!!set` shows as `{<member>, …}`, each member that holds `://` by its text
    up to the first `://`, then `***`. (A refused `default_remote` shows by its kind alone.)"""
    root, home = _helper_project(tmp_path, b"cache:\n  dir: !!set {'s3://u:SEC RET@b/x': null}\n")

    proc = helpers.run_pivot(root, home, "config", "list")

    _helper_fails_with(
        proc,
        f"Error: Invalid config cache.dir in {_helper_project_file(root)}: "
        + "{'s3://***'}; expected Input should be a valid string",
    )
    output = proc.stdout + proc.stderr
    assert [part for part in _URL_KEY_PARTS if part in output] == [], output


# Resource names the model refuses as keys, as they are not text, each holding a URL whose
# password holds a space: a name under a tag YAML does not define, and a complex key, a list or
# a mapping, which ruamel reads as a tuple and as a mapping
_TAGGED_URL_RESOURCE_NAME = b"resources:\n  !custom 's3://u:SEC RET@b/x': 1\n"
_LIST_URL_RESOURCE_NAME = b"resources:\n  ? ['a', 's3://u:SEC RET@b/x']\n  : 1\n"
_MAPPING_URL_RESOURCE_NAME = b"resources:\n  ? {'s3://u:SEC RET@b/x': 1}\n  : 1\n"
_NOT_A_RESOURCE = b"core:\n  max_workers: 2\n"
_NAME_RULE = "expected Input should be a valid string"


@pytest.mark.parametrize("args", _MERGED_READERS)
@pytest.mark.parametrize(
    ("project_config", "global_config", "clause"),
    [
        pytest.param(
            _TAGGED_URL_RESOURCE_NAME,
            None,
            f"Invalid config resources in {{project_file}}: 's3://***'; {_NAME_RULE}",
            id="tagged-name",
        ),
        pytest.param(
            _NOT_A_RESOURCE,
            _TAGGED_URL_RESOURCE_NAME,
            f"Invalid config resources in {{global_file}}: 's3://***'; {_NAME_RULE}",
            id="tagged-name-in-the-global-file",
        ),
        pytest.param(
            _LIST_URL_RESOURCE_NAME,
            None,
            f"Invalid config resources in {{project_file}}: ('a', 's3://***; {_NAME_RULE}",
            id="list-name",
        ),
        pytest.param(
            _NOT_A_RESOURCE,
            _LIST_URL_RESOURCE_NAME,
            f"Invalid config resources in {{global_file}}: ('a', 's3://***; {_NAME_RULE}",
            id="list-name-in-the-global-file",
        ),
        pytest.param(
            _MAPPING_URL_RESOURCE_NAME,
            None,
            "Invalid config resources in {project_file}: "
            + f"ordereddict({{{{'s3://***; {_NAME_RULE}",
            id="mapping-name",
        ),
    ],
)
def test_a_refused_resource_name_that_is_not_text_shows_by_the_key_rule(
    tmp_path: pathlib.Path,
    args: tuple[str, ...],
    project_config: bytes,
    global_config: bytes | None,
    clause: str,
) -> None:
    """The model refuses a resource name that is not text as a key, and each command that reads
    the merged configuration shows that key as the value refused by the config key rule, a
    tagged name as its text first: no part of a URL after its first `://` shows, whichever file
    holds it."""
    root, home = _helper_project(tmp_path, project_config, global_config)

    proc = helpers.run_pivot(root, home, *args)

    _helper_fails_with(
        proc,
        "Error: "
        + clause.format(
            project_file=_helper_project_file(root), global_file=_helper_global_file(home)
        ),
    )
    output = proc.stdout + proc.stderr
    assert [part for part in _URL_KEY_PARTS if part in output] == [], output


@pytest.mark.parametrize("args", _MERGED_READERS)
def test_a_refused_pairs_value_shows_each_pair_s_key_by_the_key_rule(
    tmp_path: pathlib.Path, args: tuple[str, ...]
) -> None:
    """A refused YAML `!!pairs`, which ruamel reads as a list of (key, value) pairs, shows each
    pair as `(<key>, <value>)`, its key by the config key rule, in each command that reads the
    merged configuration."""
    root, home = _helper_project(tmp_path, b"resources: !!pairs [{'s3://u:SEC RET@b/x': 1}]\n")

    proc = helpers.run_pivot(root, home, *args)

    _helper_fails_with(
        proc,
        f"Error: Invalid config resources in {_helper_project_file(root)}: "
        + "[('s3://***', 1)]; expected Input should be a valid dictionary",
    )
    output = proc.stdout + proc.stderr
    assert [part for part in _URL_KEY_PARTS if part in output] == [], output


# The merged readers of rows 53h to 53j
_STATUS_AND_MERGED_LIST = [
    pytest.param(("status",), id="status"),
    pytest.param(("config", "list"), id="merged-config-list"),
]


def _helper_project_holding(
    tmp_path: pathlib.Path, scope: str, raw_config: bytes
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    """`_helper_project` with ``raw_config`` in the file of ``scope`` (``"local"`` or
    ``"global"``), the project file empty when the global file holds it; its root, its home and
    the path of the file that holds ``raw_config``."""
    files = {"local": b"", scope: raw_config}
    root, home = _helper_project(tmp_path, files["local"], files.get("global"))
    paths = {"local": _helper_project_file(root), "global": _helper_global_file(home)}
    return root, home, paths[scope]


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
    root, home, path = _helper_project_holding(tmp_path, scope, raw_config)

    proc = helpers.run_pivot(root, home, *args)

    _helper_fails_with(proc, "Error: " + clause.format(file=path))
    output = proc.stdout + proc.stderr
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
    root, home, path = _helper_project_holding(tmp_path, scope, _LIST_REPEATING_ONE_TEXT)

    proc = helpers.run_pivot(root, home, *args)

    shown = "[" + ", ".join([repr(_LONG_TEXT)] * 100) + "]"
    _helper_fails_with(proc, f"Error: Invalid config cache.dir in {path}: {shown}; {_TEXT_RULE}")
    assert proc.stderr.count(_LONG_TEXT) == 100, len(proc.stderr)


@pytest.mark.parametrize(
    "args",
    [
        pytest.param(("get", _URL_KEY), id="get"),
        pytest.param(("set", _URL_KEY, "v"), id="set"),
        pytest.param(("unset", _URL_KEY), id="unset"),
    ],
)
def test_an_unknown_key_that_holds_a_url_is_named_up_to_its_first_scheme_separator(
    tmp_path: pathlib.Path, args: tuple[str, ...]
) -> None:
    """`config get`, `config set` and `config unset` refuse a key they do not know, naming it by
    its text up to the first `://`, then `***`, and change neither file."""
    project_config = b"core:\n  max_workers: 2\n"
    global_config = b"core:\n  max_workers: 3\n"
    root, home = _helper_project(tmp_path, project_config, global_config)

    proc = helpers.run_pivot(root, home, "config", *args)

    _helper_fails_with(proc, "Error: Unknown config key: 'foo.s3://***'")
    output = proc.stdout + proc.stderr
    assert [part for part in _URL_KEY_PARTS if part in output] == [], output
    assert _helper_project_file(root).read_bytes() == project_config, "Refusal wrote config"
    assert _helper_global_file(home).read_bytes() == global_config, "Refusal wrote config"


def test_a_value_the_model_takes_leaves_each_command_as_it_was(
    tmp_path: pathlib.Path,
) -> None:
    """Control: with a value the model takes, `config list` shows it, `status` and
    `remote list` run, `push` refuses for want of a remote, and `doctor` passes."""
    root, home = _helper_project(tmp_path, b"core:\n  max_workers: 2\n")

    listing = helpers.ok(helpers.run_pivot(root, home, "config", "list"))
    helpers.ok(helpers.run_pivot(root, home, "status"))
    remotes = helpers.run_pivot(root, home, "remote", "list")
    push = helpers.run_pivot(root, home, "push")
    doctor = helpers.ok(helpers.run_pivot(root, home, "doctor"))

    assert "core.max_workers = 2 (local)" in listing.splitlines(), listing
    helpers.ok(remotes)
    assert remotes.stdout == _NO_REMOTES, remotes.stdout
    _helper_fails_with(
        push,
        "Error: No remotes configured. Use 'pivot config set remotes.<name> <url>' to add one.",
    )
    assert "All checks passed." in doctor, doctor


def test_repro_runs_with_a_value_the_model_takes(tmp_path: pathlib.Path) -> None:
    """Control: `repro` runs the stage and exits 0. It starts and stops worker processes."""
    root, home = _helper_project(tmp_path, b"core:\n  max_workers: 2\n")

    helpers.ok(helpers.run_pivot(root, home, "repro"))

    assert (root / ".pivot" / "stages" / "test" / "process.lock").is_file(), "test/process ran"


def test_doctor_names_a_refused_value_in_the_shared_words(tmp_path: pathlib.Path) -> None:
    """`doctor` fails with the same line as every other command, naming the file."""
    root, home = _helper_project(tmp_path, _REFUSED_WORKERS)

    proc = helpers.run_pivot(root, home, "doctor")

    _helper_fails_with(proc, "Error: " + _WORKERS_CLAUSE.format(file=_helper_project_file(root)))


def test_a_run_stops_at_a_refused_value_before_any_stage(tmp_path: pathlib.Path) -> None:
    """`pivot repro` fails with the refused max_workers line and runs no stage: `test/process`
    has no lock and wrote no output."""
    root, home = _helper_project(tmp_path, _REFUSED_WORKERS)

    proc = helpers.run_pivot(root, home, "repro")

    _helper_fails_with(proc, "Error: " + _WORKERS_CLAUSE.format(file=_helper_project_file(root)))
    assert not (root / ".pivot" / "stages" / "test" / "process.lock").exists(), "test/process ran"
    written = sorted(path for path in (root / "data").rglob("*") if path.is_file())
    assert written == [root / "data" / "raw" / "input.txt"], written


def test_config_get_set_and_unset_still_edit_a_refused_value(
    tmp_path: pathlib.Path,
) -> None:
    """Control: the commands that read or write one value of one file show, replace and
    remove a value the model refuses."""
    root, home = _helper_project(tmp_path, _REFUSED_WORKERS)
    project_file = _helper_project_file(root)

    shown = helpers.run_pivot(root, home, "config", "get", "core.max_workers")
    helpers.ok(shown)
    assert shown.stdout == "core.max_workers = x (local)\n", shown.stdout

    replaced = helpers.ok(helpers.run_pivot(root, home, "config", "set", "core.max_workers", "3"))
    assert "Set core.max_workers = 3 in local config" in replaced, replaced
    assert config.load_config_file(project_file) == {"core": {"max_workers": 3}}, (
        project_file.read_text()
    )

    removed = helpers.ok(helpers.run_pivot(root, home, "config", "unset", "core.max_workers"))
    assert "Removed core.max_workers from local config" in removed, removed
    assert "max_workers" not in project_file.read_text(), project_file.read_text()


@pytest.mark.parametrize(
    ("args", "line"),
    [
        pytest.param(
            ("core.max_workers", "0"),
            "Error: 'core.max_workers': max_workers cannot be 0",
            id="validator-message",
        ),
        pytest.param(
            ("cache.checkout_mode", "bogus"),
            "Error: 'cache.checkout_mode': Input should be 'hardlink', 'symlink' or 'copy'",
            id="list-item",
        ),
        pytest.param(
            ("core.max_workers", "x"),
            "Error: 'core.max_workers': "
            + "Input should be a valid integer, unable to parse string as an integer",
            id="not-an-integer",
        ),
    ],
)
def test_config_set_refuses_a_value_the_model_refuses_in_pivot_s_words(
    tmp_path: pathlib.Path, args: tuple[str, str], line: str
) -> None:
    """`config set` with a value the model refuses exits 1 with one line naming the key and the
    model's message, without pydantic's `Value error, `, and leaves the file as it was."""
    config_bytes = b"core:\n  max_workers: 2\n"
    root, home = _helper_project(tmp_path, config_bytes)

    proc = helpers.run_pivot(root, home, "config", "set", *args)

    _helper_fails_with(proc, line)
    assert _helper_project_file(root).read_bytes() == config_bytes, "config set wrote the file"


@pytest.mark.parametrize(
    "args",
    [
        pytest.param(("config", "list"), id="config-list"),
        pytest.param(("remote", "list"), id="remote-list"),
        pytest.param(("status",), id="status"),
        pytest.param(("doctor",), id="doctor"),
        pytest.param(("config", "get", "core.max_workers"), id="config-get"),
        pytest.param(("config", "set", "core.max_workers", "2"), id="config-set"),
        pytest.param(("config", "set", "core.state_dir", "y"), id="config-set-state-dir"),
        pytest.param(("config", "unset", "core.state_dir"), id="config-unset-state-dir"),
        pytest.param(("config", "get", "core.state_dir"), id="config-get-state-dir"),
    ],
)
def test_a_project_file_that_is_not_utf8_is_named_and_left_as_it_was(
    tmp_path: pathlib.Path, args: tuple[str, ...]
) -> None:
    """A project file holding a byte that is not UTF-8 fails each command that reads it in
    one line naming the file, and no command rewrites it."""
    root, home = _helper_project(tmp_path, _NOT_UTF8)
    project_file = _helper_project_file(root)

    proc = helpers.run_pivot(root, home, *args)

    _helper_fails_with(proc, f"Error: {project_file} is not valid UTF-8")
    assert project_file.read_bytes() == _NOT_UTF8, "the command rewrote the project file"
    assert not (root / "y").exists(), "the command made the directory y"


@pytest.mark.parametrize(
    "args",
    [pytest.param(("config", "list"), id="config-list"), pytest.param(("status",), id="status")],
)
def test_a_global_file_that_is_not_utf8_is_named(
    tmp_path: pathlib.Path, args: tuple[str, ...]
) -> None:
    """A global file holding a byte that is not UTF-8 is named in the one line."""
    root, home = _helper_project(tmp_path, b"core:\n  run_history_retention: 5\n", _NOT_UTF8)

    proc = helpers.run_pivot(root, home, *args)

    _helper_fails_with(proc, f"Error: {_helper_global_file(home)} is not valid UTF-8")


def test_a_global_state_dir_set_refuses_a_project_file_that_is_not_utf8(
    tmp_path: pathlib.Path,
) -> None:
    """`config set --global core.state_dir` reads the project file to tell whether it
    shadows the global value; a project file that is not UTF-8 fails it in one line naming that
    file, and the global file is not created."""
    root, home = _helper_project(tmp_path, _NOT_UTF8)

    proc = helpers.run_pivot(root, home, "config", "set", "--global", "core.state_dir", "y")

    _helper_fails_with(proc, f"Error: {_helper_project_file(root)} is not valid UTF-8")
    assert not _helper_global_file(home).exists(), "the global file was written"


@pytest.mark.parametrize(
    "args", [pytest.param(("list",), id="list"), pytest.param(("dag",), id="dag")]
)
def test_list_and_dag_warn_once_about_a_project_file_that_is_not_utf8(
    tmp_path: pathlib.Path, args: tuple[str, ...]
) -> None:
    """Control: `list` and `dag` need no state directory; they exit 0 and print the state
    directory's warning once, in its own words, with the codec's message for the file's bytes."""
    root, home = _helper_project(tmp_path, _NOT_UTF8)

    proc = helpers.run_pivot(root, home, *args)

    helpers.ok(proc)
    warning = _helper_unknown_state_dir_warning(root)
    assert proc.stderr.splitlines().count(warning) == 1, proc.stderr


def test_status_warns_then_fails_naming_a_project_file_that_is_not_utf8(
    tmp_path: pathlib.Path,
) -> None:
    """`status` prints the state directory's warning, then fails in the one line naming
    the project file."""
    root, home = _helper_project(tmp_path, _NOT_UTF8)
    error = f"Error: {_helper_project_file(root)} is not valid UTF-8"

    proc = helpers.run_pivot(root, home, "status")

    _helper_fails_with(proc, error)
    lines = proc.stderr.splitlines()
    warning = _helper_unknown_state_dir_warning(root)
    assert lines.count(warning) == 1, proc.stderr
    assert lines.index(warning) < lines.index(error), proc.stderr


# A locale whose codec is ASCII: Python's UTF-8 mode is off (PYTHONUTF8=0) and LC_ALL stops the
# coercion of the C locale, so a file opened with the locale's codec is decoded as ASCII
_ASCII_LOCALE: dict[str, str | None] = {
    "LC_ALL": "C",
    "LANG": "C",
    "LC_CTYPE": None,
    "PYTHONUTF8": "0",
}

# A project file whose bytes are valid UTF-8 and not ASCII: a UTF-8 `é` in a comment
_UTF8_NOT_ASCII = "core:\n  max_workers: 2\n# café\n".encode()


@pytest.mark.parametrize(
    ("args", "line"),
    [
        pytest.param(
            ("config", "get", "core.max_workers"), "core.max_workers = 2 (local)", id="get"
        ),
        pytest.param(("config", "list"), "core.max_workers = 2 (local)", id="list"),
        pytest.param(("remote", "list"), "No remotes configured.", id="remote-list"),
    ],
)
def test_a_utf8_config_file_is_read_whatever_the_locale_s_codec(
    tmp_path: pathlib.Path, args: tuple[str, ...], line: str
) -> None:
    """A config file is read as UTF-8 whatever the locale: under a locale whose codec is ASCII,
    a project file whose bytes are valid UTF-8 is read, never refused as not valid UTF-8."""
    root, home = _helper_project(tmp_path, _UTF8_NOT_ASCII)

    proc = helpers.run_pivot(root, home, *args, extra_env=_ASCII_LOCALE)

    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert line in proc.stdout.splitlines(), proc.stdout + proc.stderr


def test_a_utf8_config_file_is_written_as_utf8_whatever_the_locale_s_codec(
    tmp_path: pathlib.Path,
) -> None:
    """`config set` under a locale whose codec is ASCII reads a project file whose bytes are
    valid UTF-8 and writes it back as UTF-8, its comment's `é` kept."""
    root, home = _helper_project(tmp_path, _UTF8_NOT_ASCII)
    project_file = _helper_project_file(root)

    proc = helpers.run_pivot(
        root, home, "config", "set", "core.max_workers", "3", extra_env=_ASCII_LOCALE
    )

    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert project_file.read_bytes() == "core:\n  max_workers: 3\n# café\n".encode(), (
        "config set must preserve the UTF-8 bytes and comment"
    )
