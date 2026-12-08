"""`pivot remote list`, `pivot config list` and the remote lookup behind push and pull agree on
every way the global and the project config files can set remotes.

Each row writes the global file (`~/.config/pivot/config.yaml`) and the project file
(`.pivot/config.yaml`) of a fresh project, runs both commands as installed, and calls the lookup
(`remote_config.get_remote_url`) in this process with the same home and project; a row of the
remotes the files set also runs `pivot push --dry-run`, which reaches the remote the lookup
resolves. The remotes are the merged ones: global names first, then project names, a project URL
or default over a global one. Names and values read as YAML 1.2, as `pivot config set` writes
them, so `on` and `no` are names. A file that cannot be read, parsed or validated fails all
three, both commands with the same error.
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
from tests.cli import config_file_cases

if TYPE_CHECKING:
    import pathlib

# Where each file is written, relative to tmp_path: the global file under the home the commands
# run with, and the project file.
_GLOBAL = "home/.config/pivot/config.yaml"
_PROJECT = "project/.pivot/config.yaml"

_NORMAL = "remotes:\n  origin: s3://b/p\ndefault_remote: origin\n"
# A remote name that holds a password, twice in an ordered map a merge key inside `remotes` names
_REMOTE_NAME_TWICE_IN_A_MERGED_ORDERED_MAP = (
    config_file_cases.REMOTE_NAME_TWICE_IN_AN_ORDERED_MAP_MERGED_INTO_REMOTES.decode()
)

_NO_REMOTES = "No remotes configured.\nUse 'pivot config set remotes.<name> <url>' to add one.\n"

# A `config list` row of one remote: name, URL and source label.
_REMOTE_ROW = re.compile(r"^remotes\.(\S+) = (\S+) \((.+)\)$", re.MULTILINE)
# The `config list` row of the default remote: its value and source label.
_DEFAULT_ROW = re.compile(r"^default_remote = (.*) \((.+)\)$", re.MULTILINE)
# That row where no file names a default remote.
_NO_DEFAULT = ("", "default")

# What `push --dry-run` gives where it reaches the remote, which holds nothing to push, and where
# the lookup refuses: its exit code and one line of its output.
_PUSHED = (0, "No files to push")
_PUSH_WITH_NO_DEFAULT = (
    1,
    "Error: No default remote set and multiple remotes configured. Pass --remote <name> to push,"
    + " pull, fetch or get, or run 'pivot config set default_remote <name>' to set a default.",
)
_PUSH_WITH_NO_REMOTES = (
    1,
    "Error: No remotes configured. Use 'pivot config set remotes.<name> <url>' to add one.",
)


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
    ("files", "setup", "remote_list", "listed", "default", "url", "lookup", "pushed"),
    [
        pytest.param(
            {_PROJECT: _NORMAL},
            (),
            "  origin: s3://b/p (default)\n",
            {"origin": ("s3://b/p", "local")},
            ("origin", "local"),
            "s3://b/p",
            contextlib.nullcontext(),
            _PUSHED,
            id="normal",
        ),
        pytest.param(
            {_GLOBAL: "remotes:\n  origin: s3://g/p\n"},
            (),
            "  origin: s3://g/p\n",
            {"origin": ("s3://g/p", "global")},
            _NO_DEFAULT,
            "s3://g/p",
            contextlib.nullcontext(),
            _PUSHED,
            id="global-only",
        ),
        pytest.param(
            {_GLOBAL: "remotes:\n  origin: s3://g/p\n", _PROJECT: "remotes:\n  origin: s3://b/p\n"},
            (),
            "  origin: s3://b/p\n",
            {"origin": ("s3://b/p", "local")},
            _NO_DEFAULT,
            "s3://b/p",
            contextlib.nullcontext(),
            _PUSHED,
            id="same-name-in-both",
        ),
        pytest.param(
            {_GLOBAL: "remotes:\n  shared: s3://g/p\n", _PROJECT: "remotes:\n  origin: s3://b/p\n"},
            (),
            "  shared: s3://g/p\n  origin: s3://b/p\n",
            {"shared": ("s3://g/p", "global"), "origin": ("s3://b/p", "local")},
            _NO_DEFAULT,
            None,
            pytest.raises(
                exceptions.RemoteNotFoundError,
                match=r"^No default remote set and multiple remotes configured",
            ),
            _PUSH_WITH_NO_DEFAULT,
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
            ("origin", "local"),
            "s3://b/p",
            contextlib.nullcontext(),
            _PUSHED,
            id="defaults-in-both",
        ),
        pytest.param(
            {},
            (("config", "set", "remotes.on", "s3://b/p"),),
            "  on: s3://b/p\n",
            {"on": ("s3://b/p", "local")},
            _NO_DEFAULT,
            "s3://b/p",
            contextlib.nullcontext(),
            _PUSHED,
            id="yaml-1-1-name",
        ),
        pytest.param(
            {_PROJECT: "remotes:\n  no: s3://b/p\ndefault_remote: no\n"},
            (),
            "  no: s3://b/p (default)\n",
            {"no": ("s3://b/p", "local")},
            ("no", "local"),
            "s3://b/p",
            contextlib.nullcontext(),
            _PUSHED,
            id="yaml-1-1-default",
        ),
        pytest.param(
            {},
            (),
            _NO_REMOTES,
            {},
            _NO_DEFAULT,
            None,
            pytest.raises(exceptions.RemoteNotFoundError, match=r"^No remotes configured\."),
            _PUSH_WITH_NO_REMOTES,
            id="absent",
        ),
        pytest.param(
            {_PROJECT: ""},
            (),
            _NO_REMOTES,
            {},
            _NO_DEFAULT,
            None,
            pytest.raises(exceptions.RemoteNotFoundError, match=r"^No remotes configured\."),
            _PUSH_WITH_NO_REMOTES,
            id="empty",
        ),
        pytest.param(
            {_PROJECT: "!!str remotes:\n  origin: s3://good/y\n"},
            (),
            "  origin: s3://good/y\n",
            {"origin": ("s3://good/y", "local")},
            _NO_DEFAULT,
            "s3://good/y",
            contextlib.nullcontext(),
            _PUSHED,
            id="str-tagged-remotes-key",
        ),
        pytest.param(
            {_GLOBAL: "!!str remotes:\n  origin: s3://good/y\n"},
            (),
            "  origin: s3://good/y\n",
            {"origin": ("s3://good/y", "global")},
            _NO_DEFAULT,
            "s3://good/y",
            contextlib.nullcontext(),
            _PUSHED,
            id="str-tagged-remotes-key-in-the-global-file",
        ),
        pytest.param(
            {_PROJECT: "remotes:\n  !!str origin: s3://good/y\n"},
            (),
            "  origin: s3://good/y\n",
            {"origin": ("s3://good/y", "local")},
            _NO_DEFAULT,
            "s3://good/y",
            contextlib.nullcontext(),
            _PUSHED,
            id="str-tagged-remote-name",
        ),
        pytest.param(
            {_PROJECT: "!custom remotes:\n  origin: s3://good/y\n"},
            (),
            _NO_REMOTES,
            {},
            _NO_DEFAULT,
            None,
            pytest.raises(exceptions.RemoteNotFoundError, match=r"^No remotes configured\."),
            _PUSH_WITH_NO_REMOTES,
            id="tagged-remotes-key",
        ),
        pytest.param(
            {_GLOBAL: "!custom remotes:\n  origin: s3://good/y\n"},
            (),
            _NO_REMOTES,
            {},
            _NO_DEFAULT,
            None,
            pytest.raises(exceptions.RemoteNotFoundError, match=r"^No remotes configured\."),
            _PUSH_WITH_NO_REMOTES,
            id="tagged-remotes-key-in-the-global-file",
        ),
        pytest.param(
            {
                _PROJECT: "remotes:\n  origin: s3://good/y\n  backup: s3://good/z\n"
                + "!!str default_remote: origin\n"
            },
            (),
            "  origin: s3://good/y (default)\n  backup: s3://good/z\n",
            {"origin": ("s3://good/y", "local"), "backup": ("s3://good/z", "local")},
            ("origin", "local"),
            "s3://good/y",
            contextlib.nullcontext(),
            _PUSHED,
            id="str-tagged-default-remote-key",
        ),
        pytest.param(
            {
                _GLOBAL: "remotes:\n  origin: s3://good/y\n  backup: s3://good/z\n"
                + "!!str default_remote: origin\n"
            },
            (),
            "  origin: s3://good/y (default)\n  backup: s3://good/z\n",
            {"origin": ("s3://good/y", "global"), "backup": ("s3://good/z", "global")},
            ("origin", "global"),
            "s3://good/y",
            contextlib.nullcontext(),
            _PUSHED,
            id="str-tagged-default-remote-key-in-the-global-file",
        ),
        pytest.param(
            {_PROJECT: "!!omap\n- !!str remotes: {origin: s3://good/y}\n"},
            (),
            "  origin: s3://good/y\n",
            {"origin": ("s3://good/y", "local")},
            _NO_DEFAULT,
            "s3://good/y",
            contextlib.nullcontext(),
            _PUSHED,
            id="str-tagged-remotes-key-of-a-top-level-ordered-map",
        ),
        pytest.param(
            {_GLOBAL: "!!omap\n- !!str remotes: {origin: s3://good/y}\n"},
            (),
            "  origin: s3://good/y\n",
            {"origin": ("s3://good/y", "global")},
            _NO_DEFAULT,
            "s3://good/y",
            contextlib.nullcontext(),
            _PUSHED,
            id="str-tagged-remotes-key-of-a-top-level-ordered-map-in-the-global-file",
        ),
        pytest.param(
            {
                _PROJECT: "!!omap\n"
                + "- remotes: !!omap [{!!str origin: s3://good/y}, {backup: s3://good/z}]\n"
                + "- !!str default_remote: origin\n"
            },
            (),
            "  origin: s3://good/y (default)\n  backup: s3://good/z\n",
            {"origin": ("s3://good/y", "local"), "backup": ("s3://good/z", "local")},
            ("origin", "local"),
            "s3://good/y",
            contextlib.nullcontext(),
            _PUSHED,
            id="str-tagged-remote-name-and-default-remote-key-of-ordered-maps",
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
    default: tuple[str, str],
    url: str | None,
    lookup: contextlib.AbstractContextManager[object],
    pushed: tuple[int, str],
) -> None:
    """`remote list` prints the remotes and default `config list` shows, with the file each
    comes from, the lookup push and pull use resolves the same remote, or refuses as the row
    says, and `push --dry-run` reaches that remote, or refuses in the lookup's words."""
    root, home = _helper_project(tmp_path, files)
    for args in setup:
        helpers.ok(helpers.run_pivot(root, home, *args))

    remote_listing = helpers.run_pivot(root, home, "remote", "list")
    config_listing = helpers.run_pivot(root, home, "config", "list")
    push = helpers.run_pivot(root, home, "push", "--dry-run")

    assert remote_listing.returncode == 0, remote_listing.stdout + remote_listing.stderr
    assert remote_listing.stdout == remote_list
    assert config_listing.returncode == 0, config_listing.stdout + config_listing.stderr
    shown = {row[1]: (row[2], row[3]) for row in _REMOTE_ROW.finditer(config_listing.stdout)}
    assert shown == listed, config_listing.stdout
    shown_default = [(row[1], row[2]) for row in _DEFAULT_ROW.finditer(config_listing.stdout)]
    assert shown_default == [default], config_listing.stdout
    code, line = pushed
    assert push.returncode == code, push.stdout + push.stderr
    assert line in (push.stdout + push.stderr).splitlines(), push.stdout + push.stderr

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
        pytest.param(
            {
                _PROJECT: "!!omap\n- remotes: {origin: s3://good/y}\n"
                + "- !!str remotes: {backup: s3://good/z}\n"
            },
            0o644,
            r'\AError: Invalid YAML in {project_file}: duplicate key "remotes" at lines 2 and 3$',
            exceptions.ConfigError,
            r'^Invalid YAML in {project_file}: duplicate key "remotes" at lines 2 and 3$',
            id="remotes-and-its-str-tagged-text-of-a-top-level-ordered-map",
        ),
        pytest.param(
            {_PROJECT: _REMOTE_NAME_TWICE_IN_A_MERGED_ORDERED_MAP},
            0o644,
            r'\AError: Invalid YAML in {project_file}: duplicate key "\*\*\*" at line 1$',
            exceptions.ConfigError,
            r'^Invalid YAML in {project_file}: duplicate key "\*\*\*" at line 1$',
            id="remote-name-twice-in-an-ordered-map-merged-into-remotes",
        ),
        pytest.param(
            {
                _GLOBAL: _REMOTE_NAME_TWICE_IN_A_MERGED_ORDERED_MAP,
                _PROJECT: _NORMAL,
            },
            0o644,
            r'\AError: Invalid YAML in {global_file}: duplicate key "\*\*\*" at line 1$',
            exceptions.ConfigError,
            r'^Invalid YAML in {global_file}: duplicate key "\*\*\*" at line 1$',
            id="remote-name-twice-in-an-ordered-map-merged-into-remotes-in-the-global-file",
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
