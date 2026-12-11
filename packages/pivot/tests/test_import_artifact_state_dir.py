"""`pivot import` reads a source's locks where the source's Pivot wrote them."""

from __future__ import annotations

import logging
import re
import subprocess
from typing import TYPE_CHECKING

import pytest
import yaml

import conftest
from pivot import import_artifact
from pivot.remote import github
from tests import helpers
from tests.cli import config_file_cases

if TYPE_CHECKING:
    import pathlib

    from pytest_mock import MockerFixture

# Imports retain Pivot 0.5.2 source layouts with a configured state directory.

_HASH = "0123456789abcdef"


_LOCK = {
    "code_manifest": {},
    "params": {},
    "deps": [],
    "outs": [{"key": None, "tag": "data", "hash": _HASH, "size": 5}],
}


def _git_ok(repo: pathlib.Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True)


def _source(tmp_path: pathlib.Path, state_dir: str) -> pathlib.Path:
    source = tmp_path / "source"
    source.mkdir()
    conftest.init_git_repo(source)
    _git_ok(source, "config", "uploadArchive.allowUnreachable", "true")
    _git_ok(source, "checkout", "-b", "main")
    (source / ".pivot" / "stages" / "smoke").mkdir(parents=True)
    (source / ".pivot" / "stages" / "smoke" / "total.lock").write_text(yaml.safe_dump(_LOCK))
    (source / ".pivot" / "config.yaml").write_text(
        "remotes:\n  origin: s3://source-cache\ncore:\n  state_dir: " + state_dir + "\n"
    )
    _git_ok(source, "add", ".")
    _git_ok(source, "commit", "-m", "source")
    return source


async def test_resolve_remote_path_uses_legacy_locks_when_configured_dir_is_absent(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    source = _source(tmp_path, "altstate")

    with caplog.at_level(logging.WARNING):
        resolved = await import_artifact.resolve_remote_path(
            str(source), "smoke/total", "main", None
        )

    assert resolved["hash"] == _HASH
    assert "Ignoring core.state_dir" in caplog.text
    assert "altstate/stages" in caplog.text


async def test_resolve_remote_path_uses_legacy_locks_when_state_dir_parent_is_a_symlink(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    source = _source(tmp_path, "lnk/sub")
    (source / "real").mkdir()
    (source / "real" / ".keep").write_text("")
    (source / "lnk").symlink_to("real")
    _git_ok(source, "add", ".")
    _git_ok(source, "commit", "-m", "symlinked state directory")

    with caplog.at_level(logging.WARNING):
        resolved = await import_artifact.resolve_remote_path(
            str(source), "smoke/total", "main", None
        )

    assert resolved["hash"] == _HASH
    assert "Ignoring core.state_dir" in caplog.text
    assert "lnk/sub/stages" in caplog.text


async def test_resolve_github_source_uses_legacy_locks_when_state_dir_is_unlistable(
    mocker: MockerFixture, caplog: pytest.LogCaptureFixture
) -> None:
    config = b"remotes:\n  origin: s3://source-cache\ncore:\n  state_dir: link/stages\n"
    listings = {
        ".pivot/stages": [github.DirectoryEntry(name="smoke", type="dir")],
        ".pivot/stages/smoke": [github.DirectoryEntry(name="total.lock", type="file")],
    }

    async def list_directory(
        owner: str,
        repo: str,
        path: str,
        ref: str,
        token: str | None = None,
        *,
        session: object = None,
    ) -> list[github.DirectoryEntry] | None:
        return listings.get(path)

    async def read_file(
        owner: str,
        repo: str,
        path: str,
        ref: str,
        token: str | None = None,
        *,
        session: object = None,
    ) -> bytes | None:
        if path == ".pivot/config.yaml":
            return config
        if path == ".pivot/stages/smoke/total.lock":
            return yaml.safe_dump(_LOCK).encode()
        return None

    mocker.patch.object(github, "resolve_ref", autospec=True, return_value="f" * 40)
    mocker.patch.object(github, "list_directory", autospec=True, side_effect=list_directory)
    mocker.patch.object(github, "read_file", autospec=True, side_effect=read_file)

    with caplog.at_level(logging.WARNING):
        resolved = await import_artifact.resolve_remote_path(
            "https://github.com/org/source", "smoke/total", "main", None
        )

    assert resolved["hash"] == _HASH
    assert "Ignoring core.state_dir" in caplog.text
    assert "link/stages/stages" in caplog.text


# `pivot import` reads a source's locks where Pivot 0.5.2 read them.
#
# `pivot import --no-download` from a local git source whose `.pivot/config.yaml` has a problem,
# or that 0.5.2 configured with a valid `core.state_dir` while its locks stayed in `.pivot/stages`.
# Pivot 0.5.2 read every one of these sources' locks from `.pivot/stages` at the revision and
# exited 0. The head does the same and prints one warning naming the source, except for the
# control, which has no state-directory problem and prints none.
#
# No decoy and no source worktree file is read: every decoy lock, and the source worktree's own
# lock after the commit, records `_DECOY_HASH`, so a read of any of them puts that hash in the
# `.pvt` file.

_DECOY_HASH = "fedcba9876543210"


_DECOY_LOCK = {**_LOCK, "outs": [{"key": None, "tag": "data", "hash": _DECOY_HASH, "size": 5}]}


_REMOTES = "remotes:\n  origin: s3://source-cache\n"


_WARNING = "Ignoring core.state_dir"


# name -> (config text, symlink to create in the source or None).
# {E} is the decoy directory beside the source.
_CASES: dict[str, tuple[str, tuple[str, str] | None]] = {
    "non-string": ("core:\n  state_dir: 5\n" + _REMOTES, None),
    "empty": ("core:\n  state_dir: ''\n" + _REMOTES, None),
    "absolute": ("core:\n  state_dir: {E}\n" + _REMOTES, None),
    "escaping": ("core:\n  state_dir: ../elsewhere\n" + _REMOTES, None),
    "symlink-out": ("core:\n  state_dir: st-link\n" + _REMOTES, ("st-link", "../elsewhere")),
    "control-none": ("core:\n  max_workers: 1\n" + _REMOTES, None),
    "valid-052-layout": ("core:\n  state_dir: altstate\n" + _REMOTES, None),
    "symlink-parent": ("core:\n  state_dir: lnk/sub\n" + _REMOTES, ("lnk", "real")),
}

# Sources whose config the YAML 1.2 config parser refuses (a duplicate key), which 0.5.2's
# PyYAML read with the last duplicate winning: name -> config text. {E} as in `_CASES`.
_REFUSED_CASES: dict[str, str] = {
    "dup-key": "core:\n  max_workers: 1\n  max_workers: 2\n" + _REMOTES,
    "dup-state-dir": "core:\n  state_dir: {E}\n  state_dir: elsewhere\n" + _REMOTES,
}


def _git_in(cwd: pathlib.Path, home: pathlib.Path, *args: str) -> None:
    result = helpers.run_cli(cwd, home, "git", *args)
    assert result.returncode == 0, (args, result.stderr)


def _helper_import(
    tmp_path: pathlib.Path, text: str, link: tuple[str, str] | None = None
) -> tuple[subprocess.CompletedProcess[str], pathlib.Path]:
    """Commit a local git source whose `.pivot/config.yaml` is ``text``, with the symlink
    ``link`` (name, target) when given and a decoy lock in ``real/sub``; then run `pivot import
    --no-download` of its test/writes_state into a fresh consumer project. Returns the import's
    result and the consumer's path."""
    home = tmp_path / "home"
    home.mkdir()
    source = tmp_path / "source"
    source.mkdir()
    decoy = tmp_path / "elsewhere"
    (decoy / "stages" / "test").mkdir(parents=True)
    (decoy / "stages" / "test" / "writes_state.lock").write_text(yaml.safe_dump(_DECOY_LOCK))
    _git_in(source, home, "init", "-q", "-b", "main")
    _git_in(source, home, "config", "user.email", "t@example.com")
    _git_in(source, home, "config", "user.name", "t")
    _git_in(source, home, "config", "uploadArchive.allowUnreachable", "true")
    source_lock = source / ".pivot" / "stages" / "test" / "writes_state.lock"
    source_lock.parent.mkdir(parents=True)
    source_lock.write_text(yaml.safe_dump(_LOCK))
    (source / ".pivot" / "config.yaml").write_text(text.replace("{E}", str(decoy)))
    if link is not None:
        (source / link[0]).symlink_to(link[1])
    # The real directory of `symlink-parent`'s configured `lnk/sub`, with a lock that 0.5.2 never
    # reads. No other case's state directory resolves there.
    real_lock = source / "real" / "sub" / "stages" / "test" / "writes_state.lock"
    real_lock.parent.mkdir(parents=True)
    real_lock.write_text(yaml.safe_dump(_DECOY_LOCK))
    _git_in(source, home, "add", "-A")
    _git_in(source, home, "commit", "-qm", "source")
    # Import reads the revision, never the source worktree.
    source_lock.write_text(yaml.safe_dump(_DECOY_LOCK))
    consumer = tmp_path / "consumer"
    consumer.mkdir()
    _git_in(consumer, home, "init", "-q", "-b", "main")
    assert helpers.run_pivot(consumer, home, "init").returncode == 0

    result = helpers.run_pivot(
        consumer,
        home,
        "import",
        str(source),
        "test/writes_state",
        "--out",
        "got.txt",
        "--no-download",
    )
    return result, consumer


@pytest.mark.parametrize("case", list(_CASES))
def test_import_reads_the_052_lock_location(tmp_path: pathlib.Path, case: str) -> None:
    text, link = _CASES[case]
    result, consumer = _helper_import(tmp_path, text, link)

    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "Traceback" not in output, output
    pvt = (consumer / "got.txt.pvt").read_text()
    assert _HASH in pvt, pvt
    assert _DECOY_HASH not in pvt, pvt
    expected_warnings = 0 if case == "control-none" else 1
    assert result.stderr.count(_WARNING) == expected_warnings, result.stderr


@pytest.mark.parametrize("case", list(_REFUSED_CASES))
def test_import_refuses_a_source_config_with_a_duplicate_key(
    tmp_path: pathlib.Path, case: str
) -> None:
    """A source config the YAML 1.2 config parser refuses fails the import with one error naming
    the remote config, and reads no lock (neither the source's nor the decoy's)."""
    result, consumer = _helper_import(tmp_path, _REFUSED_CASES[case])

    output = result.stdout + result.stderr
    assert result.returncode == 1, output
    errors = [line for line in result.stderr.splitlines() if line.startswith("Error:")]
    assert len(errors) == 1, result.stderr
    assert "Invalid YAML in remote config: " in errors[0], result.stderr
    assert not (consumer / "got.txt.pvt").exists()
    assert "Traceback" not in output, output
    assert result.stderr.count(_WARNING) == 0, result.stderr


@pytest.mark.parametrize(
    ("text", "stderr"),
    [
        pytest.param(
            "foo: *s3://u:wJalr/K7MDENG@bucket/x\n",
            re.escape(
                "Error: Invalid YAML in remote config: found undefined alias 's3://***'\\x0a"
                + '  in "<file>", line 1, column 6\n'
            ),
            id="undefined-alias-named-by-the-key-rule",
        ),
        pytest.param(
            "a: &s3://u:wJalr/K7MDENG@bucket/x 1\nb: &s3://u:wJalr/K7MDENG@bucket/x 2\n",
            # Python's framing newlines stay real. The warning payload's newlines are escaped.
            r"\S+: ReusedAnchorWarning: "
            + re.escape(
                "\\x0afound duplicate anchor 's3://***'\\x0a"
                + 'first occurrence   in "<file>", line 1, column 4\\x0a'
                + 'second occurrence   in "<file>", line 2, column 4\n'
            )
            + r"  \S.*\n"
            + re.escape("Error: Remote config has no remotes\n"),
            id="anchor-given-twice-named-by-the-key-rule",
        ),
        pytest.param(
            "foo: [1, 2\n",
            re.escape(
                "Error: Invalid YAML in remote config: while parsing a flow sequence\\x0a"
                + '  in "<file>", line 1, column 6\\x0a'
                + "expected ',' or ']', but got '<stream end>'\\x0a"
                + '  in "<file>", line 2, column 1\n'
            ),
            id="parser-error",
        ),
        pytest.param(
            config_file_cases.LIST_KEY_OF_A_LONG_TEXT_TWICE.decode(),
            re.escape(
                "Error: Invalid YAML in remote config: duplicate key (a list) at lines 3 and 5\n"
            ),
            id="list-key-twice-named-by-its-kind",
        ),
    ],
)
def test_import_marks_a_source_config_error_by_line_and_column_alone(
    tmp_path: pathlib.Path, text: str, stderr: str
) -> None:
    """`pivot import` reads the source config as a config file is read: an undefined alias, an
    anchor given twice and a parser error name each line and column they mark and show no line
    of the config, so an alias's or anchor's name shows by the config key rule alone, and a key
    that is a list, held twice, shows by its kind and its lines alone. Payload newlines are
    escaped. Warning framing and the final error newline stay real. The import fails, exit 1,
    with nothing on stdout, and reads no lock."""
    result, consumer = _helper_import(tmp_path, text)

    assert result.returncode == 1, result.stdout + result.stderr
    assert result.stdout == "", result.stdout
    assert re.fullmatch(stderr, result.stderr), result.stderr
    assert "wJalr" not in result.stdout + result.stderr, result.stdout + result.stderr
    assert not (consumer / "got.txt.pvt").exists()
