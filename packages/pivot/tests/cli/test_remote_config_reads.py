"""`pivot remote list`, `pivot config list` and the remote lookup behind push and pull agree on
every way the global and the project config files can set remotes.

Each row writes the global file (`~/.config/pivot/config.yaml`) and the project file
(`.pivot/config.yaml`) of a fresh project, runs both commands as installed, and calls the lookup
(`remote_config.get_remote_url`) in this process with the same home and project. The remotes are
the merged ones: global names first, then project names, a project URL or default over a global
one. Names and values read as YAML 1.2, as `pivot config set` writes them, so `on` and `no` are
names. A file that cannot be read, parsed or validated fails all three, both commands with the
same error.
"""

from __future__ import annotations

import contextlib
import os
import re
from typing import TYPE_CHECKING

import pytest

from pivot import exceptions, project
from pivot.remote import config as remote_config
from tests import helpers

if TYPE_CHECKING:
    import pathlib

# Where each file is written, relative to tmp_path: the global file under the home the commands
# run with, and the project file.
_GLOBAL = "home/.config/pivot/config.yaml"
_PROJECT = "project/.pivot/config.yaml"

_NORMAL = "remotes:\n  origin: s3://b/p\ndefault_remote: origin\n"

_NO_REMOTES = "No remotes configured.\nUse 'pivot config set remotes.<name> <url>' to add one.\n"

# A `config list` row of one remote: name, URL and source label.
_REMOTE_ROW = re.compile(r"^remotes\.(\S+) = (\S+) \((.+)\)$", re.MULTILINE)
# The `config list` row of the default remote: an empty value means no default.
_DEFAULT_ROW = re.compile(r"^default_remote = (.*) \((.+)\)$", re.MULTILINE)


def _helper_project(
    tmp_path: pathlib.Path, files: dict[str, str]
) -> tuple[pathlib.Path, pathlib.Path]:
    """A `helpers.git_project` under `tmp_path` (the project at `tmp_path/project`, its home at
    `tmp_path/home`), with `files` (paths relative to `tmp_path`) written with their text."""
    root, home = helpers.git_project(tmp_path)
    for relative, text in files.items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root, home


def _helper_error_lines(stderr: str) -> list[str]:
    return [line for line in stderr.splitlines() if line.startswith("Error:")]


@pytest.mark.parametrize(
    ("files", "setup", "remote_list", "listed", "default", "url", "lookup"),
    [
        pytest.param(
            {_PROJECT: _NORMAL},
            (),
            "  origin: s3://b/p (default)\n",
            {"origin": ("s3://b/p", "local")},
            "origin",
            "s3://b/p",
            contextlib.nullcontext(),
            id="normal",
        ),
        pytest.param(
            {_GLOBAL: "remotes:\n  origin: s3://g/p\n"},
            (),
            "  origin: s3://g/p\n",
            {"origin": ("s3://g/p", "global")},
            None,
            "s3://g/p",
            contextlib.nullcontext(),
            id="global-only",
        ),
        pytest.param(
            {_GLOBAL: "remotes:\n  origin: s3://g/p\n", _PROJECT: "remotes:\n  origin: s3://b/p\n"},
            (),
            "  origin: s3://b/p\n",
            {"origin": ("s3://b/p", "local")},
            None,
            "s3://b/p",
            contextlib.nullcontext(),
            id="same-name-in-both",
        ),
        pytest.param(
            {_GLOBAL: "remotes:\n  shared: s3://g/p\n", _PROJECT: "remotes:\n  origin: s3://b/p\n"},
            (),
            "  shared: s3://g/p\n  origin: s3://b/p\n",
            {"shared": ("s3://g/p", "global"), "origin": ("s3://b/p", "local")},
            None,
            None,
            pytest.raises(
                exceptions.RemoteNotFoundError,
                match=r"^No default remote set and multiple remotes configured",
            ),
            id="one-in-each-no-default",
        ),
        pytest.param(
            {
                _GLOBAL: "default_remote: shared\n",
                _PROJECT: "remotes:\n  origin: s3://b/p\n  shared: s3://s/p\ndefault_remote: origin\n",
            },
            (),
            "  origin: s3://b/p (default)\n  shared: s3://s/p\n",
            {"origin": ("s3://b/p", "local"), "shared": ("s3://s/p", "local")},
            "origin",
            "s3://b/p",
            contextlib.nullcontext(),
            id="defaults-in-both",
        ),
        pytest.param(
            {},
            (("config", "set", "remotes.on", "s3://b/p"),),
            "  on: s3://b/p\n",
            {"on": ("s3://b/p", "local")},
            None,
            "s3://b/p",
            contextlib.nullcontext(),
            id="yaml-1-1-name",
        ),
        pytest.param(
            {_PROJECT: "remotes:\n  no: s3://b/p\ndefault_remote: no\n"},
            (),
            "  no: s3://b/p (default)\n",
            {"no": ("s3://b/p", "local")},
            "no",
            "s3://b/p",
            contextlib.nullcontext(),
            id="yaml-1-1-default",
        ),
        pytest.param(
            {},
            (),
            _NO_REMOTES,
            {},
            None,
            None,
            pytest.raises(exceptions.RemoteNotFoundError, match=r"^No remotes configured\."),
            id="absent",
        ),
        pytest.param(
            {_PROJECT: ""},
            (),
            _NO_REMOTES,
            {},
            None,
            None,
            pytest.raises(exceptions.RemoteNotFoundError, match=r"^No remotes configured\."),
            id="empty",
        ),
        pytest.param(
            {_PROJECT: "!!str remotes:\n  origin: s3://good/y\n"},
            (),
            "  origin: s3://good/y\n",
            {"origin": ("s3://good/y", "local")},
            None,
            "s3://good/y",
            contextlib.nullcontext(),
            id="str-tagged-remotes-key",
        ),
        pytest.param(
            {_GLOBAL: "!!str remotes:\n  origin: s3://good/y\n"},
            (),
            "  origin: s3://good/y\n",
            {"origin": ("s3://good/y", "global")},
            None,
            "s3://good/y",
            contextlib.nullcontext(),
            id="str-tagged-remotes-key-in-the-global-file",
        ),
        pytest.param(
            {_PROJECT: "remotes:\n  !!str origin: s3://good/y\n"},
            (),
            "  origin: s3://good/y\n",
            {"origin": ("s3://good/y", "local")},
            None,
            "s3://good/y",
            contextlib.nullcontext(),
            id="str-tagged-remote-name",
        ),
    ],
)
def test_remote_list_and_config_list_show_the_same_remotes(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    files: dict[str, str],
    setup: tuple[tuple[str, ...], ...],
    remote_list: str,
    listed: dict[str, tuple[str, str]],
    default: str | None,
    url: str | None,
    lookup: contextlib.AbstractContextManager[object],
) -> None:
    """`remote list` prints the remotes and default `config list` shows, and the lookup push and
    pull use resolves the same remote, or refuses as the row says."""
    root, home = _helper_project(tmp_path, files)
    for args in setup:
        helpers.ok(helpers.run_pivot(root, home, *args))

    remote_listing = helpers.run_pivot(root, home, "remote", "list")
    config_listing = helpers.run_pivot(root, home, "config", "list")

    assert remote_listing.returncode == 0, remote_listing.stdout + remote_listing.stderr
    assert remote_listing.stdout == remote_list
    assert config_listing.returncode == 0, config_listing.stdout + config_listing.stderr
    shown = {row[1]: (row[2], row[3]) for row in _REMOTE_ROW.finditer(config_listing.stdout)}
    assert shown == listed, config_listing.stdout
    shown_default = [row[1] or None for row in _DEFAULT_ROW.finditer(config_listing.stdout)]
    assert shown_default == [default], config_listing.stdout

    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(project, "_project_root_cache", root)
    # A row whose lookup refuses raises before the comparison.
    with lookup:
        assert remote_config.get_remote_url() == url


@pytest.mark.parametrize(
    ("files", "mode", "stderr_pattern", "error_type", "lookup_pattern"),
    [
        pytest.param(
            {_PROJECT: "remotes: [\n"},
            0o644,
            r"\AError: Invalid YAML in {project_file}:",
            exceptions.ConfigError,
            r"^Invalid YAML in {project_file}",
            id="invalid-yaml",
        ),
        pytest.param(
            {_PROJECT: _NORMAL},
            0o000,
            r"\AError: Permission denied reading {project_file}$",
            exceptions.ConfigError,
            r"^Permission denied reading {project_file}$",
            id="unreadable",
            marks=pytest.mark.skipif(
                os.geteuid() == 0, reason="root reads a file whatever its mode"
            ),
        ),
        pytest.param(
            {_PROJECT: "remotes: {bad name: s3://b/p}\n"},
            0o644,
            r"\AError: Invalid config remotes\.bad name in {project_file}: 's3://\*\*\*'; "
            + r"Invalid remote name 'bad name': must be alphanumeric, hyphens, or underscores$",
            exceptions.ConfigValidationError,
            r"^Invalid config remotes\.bad name in {project_file}: 's3://\*\*\*'; "
            + r"Invalid remote name 'bad name': must be alphanumeric, hyphens, or underscores$",
            id="invalid-name",
        ),
        pytest.param(
            {_PROJECT: "remotes: [s3://b/p]\n"},
            0o644,
            r"\AError: Invalid config remotes in {project_file}: a list; "
            + r"expected Input should be a valid dictionary$",
            exceptions.ConfigValidationError,
            r"^Invalid config remotes in {project_file}: a list; "
            + r"expected Input should be a valid dictionary$",
            id="remotes-not-a-mapping",
        ),
        pytest.param(
            {
                _PROJECT: "core:\n  max_workers: x\n"
                + "remotes:\n  origin: s3://b/p\ndefault_remote: origin\n"
            },
            0o644,
            r"\AError: Invalid config core\.max_workers in {project_file}: 'x'; "
            + r"expected Input should be a valid integer, unable to parse string as an integer$",
            exceptions.ConfigValidationError,
            r"^Invalid config core\.max_workers in {project_file}: 'x'; "
            + r"expected Input should be a valid integer, unable to parse string as an integer$",
            id="another-key-invalid",
        ),
        pytest.param(
            {_PROJECT: "- ab\n"},
            0o644,
            r"^Error: Invalid config in {project_file}: .*not a mapping",
            exceptions.ConfigError,
            r"^Invalid config in {project_file}: .*not a mapping",
            id="project-top-level-a-list",
        ),
        pytest.param(
            {_PROJECT: "just text\n"},
            0o644,
            r"^Error: Invalid config in {project_file}: .*not a mapping",
            exceptions.ConfigError,
            r"^Invalid config in {project_file}: .*not a mapping",
            id="project-top-level-a-scalar",
        ),
        pytest.param(
            {_GLOBAL: "- ab\n", _PROJECT: _NORMAL},
            0o644,
            r"^Error: Invalid config in {global_file}: .*not a mapping",
            exceptions.ConfigError,
            r"^Invalid config in {global_file}: .*not a mapping",
            id="global-top-level-a-list",
        ),
        pytest.param(
            {_PROJECT: "core:\n  state_dir: 5\n"},
            0o644,
            r"\AError: Invalid config core\.state_dir in {project_file}: 5; "
            + r"expected Input should be a valid string$",
            exceptions.ConfigValidationError,
            r"^Invalid config core\.state_dir in {project_file}: 5; "
            + r"expected Input should be a valid string$",
            id="non-string-state-dir-integer",
        ),
        pytest.param(
            {_PROJECT: "core:\n  state_dir: True\n"},
            0o644,
            r"\AError: Invalid config core\.state_dir in {project_file}: True; "
            + r"expected Input should be a valid string$",
            exceptions.ConfigValidationError,
            r"^Invalid config core\.state_dir in {project_file}: True; "
            + r"expected Input should be a valid string$",
            id="non-string-state-dir-boolean",
        ),
        pytest.param(
            {_PROJECT: "core:\n  state_dir: 0x10\n"},
            0o644,
            r"\AError: Invalid config core\.state_dir in {project_file}: 16; "
            + r"expected Input should be a valid string$",
            exceptions.ConfigValidationError,
            r"^Invalid config core\.state_dir in {project_file}: 16; "
            + r"expected Input should be a valid string$",
            id="non-string-state-dir-hex",
        ),
    ],
)
def test_remote_list_and_config_list_fail_with_the_same_error(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    files: dict[str, str],
    mode: int,
    stderr_pattern: str,
    error_type: type[Exception],
    lookup_pattern: str,
) -> None:
    """A config file that cannot be read, parsed or validated fails `remote list` and
    `config list` with the same error through the same handler, and fails the lookup."""
    root, home = _helper_project(tmp_path, files)
    config_path = root / ".pivot" / "config.yaml"
    config_path.chmod(mode)
    escaped = {
        "project_file": re.escape(str(config_path)),
        "global_file": re.escape(str(tmp_path / _GLOBAL)),
    }

    remote_listing = helpers.run_pivot(root, home, "remote", "list")
    config_listing = helpers.run_pivot(root, home, "config", "list")

    assert remote_listing.returncode == 1, remote_listing.stdout + remote_listing.stderr
    assert config_listing.returncode == 1, config_listing.stdout + config_listing.stderr
    assert remote_listing.stdout == ""
    assert config_listing.stdout == ""
    assert len(_helper_error_lines(remote_listing.stderr)) == 1, remote_listing.stderr
    assert len(_helper_error_lines(config_listing.stderr)) == 1, config_listing.stderr
    assert re.search(stderr_pattern.format(**escaped), config_listing.stderr, re.MULTILINE), (
        config_listing.stderr
    )
    assert remote_listing.stderr == config_listing.stderr

    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(project, "_project_root_cache", root)
    with pytest.raises(error_type, match=lookup_pattern.format(**escaped)):
        remote_config.get_remote_url()


# Where each scope's file is written, relative to tmp_path
_SCOPE_FILES = {"local": _PROJECT, "global": _GLOBAL}


@pytest.mark.parametrize(
    "command",
    [
        pytest.param(("config", "list", "--{scope}"), id="scoped-config-list"),
        pytest.param(("status",), id="status"),
    ],
)
@pytest.mark.parametrize(
    ("scope", "text", "words", "hidden"),
    [
        pytest.param(
            "local",
            "foo:\n  b: 2\n  a: 1\n  a: 3\n",
            'duplicate key "a" at lines 3 and 4',
            (),
            id="nested-key",
        ),
        pytest.param(
            "local",
            "remotes:\n  origin: s3://u:sec ret@b/x\n  origin: s3://good/y\n",
            'duplicate key "origin" at lines 2 and 3',
            ("sec", "ret", "b/x", "good/y"),
            id="remote-name",
        ),
        pytest.param(
            "local",
            "remotes:\n  'u:pw@h': s3://good/x\n  'u:pw@h': s3://good/y\n",
            'duplicate key "***" at lines 2 and 3',
            ("pw",),
            id="masked-remote-name",
        ),
        pytest.param(
            "local",
            "foo:\n  's3://u:SEC RET@b/x': 1\n  's3://u:SEC RET@b/x': 2\n",
            'duplicate key "s3://***" at lines 2 and 3',
            ("SEC", "RET", "b/x"),
            id="key-holding-a-url",
        ),
        pytest.param(
            "local", "a: 1\na: 2\n", 'duplicate key "a" at lines 1 and 2', (), id="top-level-key"
        ),
        pytest.param(
            "local",
            "foo: [\n",
            "while parsing a flow node\nexpected the node content, but found '<stream end>'\n"
            + '  in "{file}", line 2, column 1',
            (),
            id="other-yaml-error-keeps-the-parser-s-words",
        ),
        pytest.param(
            "local",
            "defaults: &d {a: 1}\nfoo:\n  b: 0\n  <<: *d\n  <<: *d\n",
            'duplicate key "<<" at lines 4 and 5',
            (),
            id="merge-key",
        ),
        pytest.param(
            "local",
            "resources: {x: 1, x: 2}\n",
            'duplicate key "x" at line 1',
            (),
            id="both-keys-on-one-line",
        ),
        pytest.param(
            "local",
            "foo:\n  &key a: 1\n  ? *key\n  : 2\n",
            'duplicate key "a" at line 2',
            (),
            id="alias-key-at-the-line-of-its-anchor",
        ),
        pytest.param(
            "local", "5: 1\n5: 2\n", 'duplicate key "5" at lines 1 and 2', (), id="integer-key"
        ),
        pytest.param(
            "global",
            "cache:\n  dir: 'https://u:sec ret@h/a'\n  dir: /x\n",
            'duplicate key "dir" at lines 2 and 3',
            ("sec", "ret", "h/a"),
            id="global-file",
        ),
        pytest.param(
            "local",
            "foo:\n  a: 1\n  !!str a: 2\n",
            'duplicate key "a" at lines 2 and 3',
            (),
            id="key-and-its-str-tagged-text",
        ),
        pytest.param(
            "local",
            "remotes: {origin: s3://good/y}\n!!str remotes: {backup: s3://good/z}\n",
            'duplicate key "remotes" at lines 1 and 2',
            (),
            id="top-level-key-and-its-str-tagged-text",
        ),
        pytest.param(
            "local",
            "foo: !!set\n  ? a\n  ? !!str a\n",
            'duplicate key "a" at lines 2 and 3',
            (),
            id="set-member-and-its-str-tagged-text",
        ),
        pytest.param(
            "local",
            "resources:\n  x:\n  - !!set\n    ? !!str a\n    ? !!str a\n",
            'duplicate key "a" at lines 4 and 5',
            (),
            id="str-tagged-set-members-inside-a-value",
        ),
    ],
)
def test_a_duplicate_key_fails_each_read_naming_the_key_and_its_lines(
    tmp_path: pathlib.Path,
    command: tuple[str, ...],
    scope: str,
    text: str,
    words: str,
    hidden: tuple[str, ...],
) -> None:
    """A config file that holds a key twice in one mapping or set fails a scoped `config list`,
    and `status`, which reads the merged configuration first, with the one line `Invalid YAML in
    <file>: duplicate key "<key>" at lines <a> and <b>`: the lines of the first entry and of the
    duplicate, from 1 (`at line <a>` when both are on one line, an alias key at its anchor), the
    key as a row shows it (a remote name by the remote name rule, any other key by the config key
    rule), and no value. A key tagged `!!str` is the same key as its text. Any other YAML error
    keeps the parser's words."""
    root, home = _helper_project(tmp_path, {_SCOPE_FILES[scope]: text})
    path = tmp_path / _SCOPE_FILES[scope]

    proc = helpers.run_pivot(root, home, *(part.format(scope=scope) for part in command))

    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert proc.stdout == "", proc.stdout
    assert proc.stderr == f"Error: Invalid YAML in {path}: {words.format(file=path)}\n", proc.stderr
    output = proc.stdout + proc.stderr
    assert [part for part in hidden if part in output] == [], output
    assert path.read_text() == text, "The read rewrote config"
