from __future__ import annotations

import json
import os
import pathlib
import shutil
import stat
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

from pivot import cli, config_files, metrics
from pivot.config import io as config_io
from tests import conftest, shell_isolation

if TYPE_CHECKING:
    from collections.abc import Mapping

    import click.testing

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
_INNER_TEST = "test_a_pivot_command_in_the_test_process_reads_no_shell_setting"
_MAINTENANCE_OFF = {
    "GIT_CONFIG_COUNT": "1",
    "GIT_CONFIG_KEY_0": "maintenance.auto",
    "GIT_CONFIG_VALUE_0": "false",
}


def test_restore_owner_access_makes_locked_directories_deletable_and_changes_nothing_else(
    tmp_path: pathlib.Path,
) -> None:
    """A read-only cache tree that holds only a subdirectory, and a directory a test made
    unreadable, can be deleted afterwards; a read-only directory a symlink reaches outside the
    root and a file hardlinked from outside keep their modes."""
    root = tmp_path / "root"
    outside = tmp_path / "outside"
    locked = outside / "locked"
    locked.mkdir(parents=True)
    locked.chmod(0o555)
    shared = outside / "object"
    shared.write_text("cached\n")
    shared.chmod(0o444)
    tree = root / "cache" / "ab" / "tree"
    (tree / "sub").mkdir(parents=True)
    os.link(shared, tree / "sub" / "object")
    tree.chmod(0o555)
    unreadable = root / "unreadable"
    (unreadable / "deep").mkdir(parents=True)
    unreadable.chmod(0)
    (root / "link").symlink_to(outside, target_is_directory=True)

    conftest.restore_owner_access(root)

    shutil.rmtree(root)
    assert stat.S_IMODE(locked.stat().st_mode) == 0o555, "Should not follow a symlink out"
    assert stat.S_IMODE(shared.stat().st_mode) == 0o444, "Should not chmod a file"


# =============================================================================
# shell_isolation.isolate_from_shell
# =============================================================================


def test_isolate_from_shell_removes_shell_settings_but_the_suite_inputs() -> None:
    environ = {
        "PIVOT_CACHE_DIR": "/shell/cache",
        "PIVOT_METRICS": "1",
        "PIVOT_UNSAFE_FINGERPRINTING": "1",
        "PIVOTX": "prefix only",
        "VIRTUAL_ENV": "/shell/venv",
        "VIRTUAL_ENV_PROMPT": "venv",
        "AWS_PROFILE": "dev",
        "AWS_DEFAULT_PROFILE": "dev",
        "AWS_DEFAULT_REGION": "us-east-1",
        "PIVOT_TEST_UV": "/shell/bin/uv",
        "PIVOT_DIFFERENTIAL_SEEDS": "0:500",
        "PIVOT_IGNORE_GIT_CASES": "100000",
        "HOME": "/home/developer",
        "PATH": "/usr/bin",
    }

    shell_isolation.isolate_from_shell(environ)

    assert environ == {
        "VIRTUAL_ENV_PROMPT": "venv",
        "AWS_DEFAULT_REGION": "us-east-1",
        "PIVOT_TEST_UV": "/shell/bin/uv",
        "PIVOT_DIFFERENTIAL_SEEDS": "0:500",
        "PIVOT_IGNORE_GIT_CASES": "100000",
        "HOME": "/home/developer",
        "PATH": "/usr/bin",
        **_MAINTENANCE_OFF,
    }


@pytest.mark.parametrize(
    ("shell", "isolated"),
    [
        pytest.param(dict[str, str](), _MAINTENANCE_OFF, id="count-absent"),
        pytest.param({"GIT_CONFIG_COUNT": ""}, _MAINTENANCE_OFF, id="count-empty"),
        pytest.param({"GIT_CONFIG_COUNT": "0"}, _MAINTENANCE_OFF, id="count-zero"),
        pytest.param(
            {
                "GIT_CONFIG_COUNT": "2",
                "GIT_CONFIG_KEY_0": "maintenance.auto",
                "GIT_CONFIG_VALUE_0": "true",
                "GIT_CONFIG_KEY_1": "core.hooksPath",
                "GIT_CONFIG_VALUE_1": "/dev/null",
            },
            {
                "GIT_CONFIG_COUNT": "3",
                "GIT_CONFIG_KEY_0": "maintenance.auto",
                "GIT_CONFIG_VALUE_0": "true",
                "GIT_CONFIG_KEY_1": "core.hooksPath",
                "GIT_CONFIG_VALUE_1": "/dev/null",
                "GIT_CONFIG_KEY_2": "maintenance.auto",
                "GIT_CONFIG_VALUE_2": "false",
            },
            id="shell-entries-kept-before-ours",
        ),
        pytest.param(
            {
                "GIT_CONFIG_COUNT": "2",
                "GIT_CONFIG_KEY_0": "maintenance.auto",
                "GIT_CONFIG_VALUE_0": "false",
                "GIT_CONFIG_KEY_1": "maintenance.auto",
                "GIT_CONFIG_VALUE_1": "true",
            },
            {
                "GIT_CONFIG_COUNT": "3",
                "GIT_CONFIG_KEY_0": "maintenance.auto",
                "GIT_CONFIG_VALUE_0": "false",
                "GIT_CONFIG_KEY_1": "maintenance.auto",
                "GIT_CONFIG_VALUE_1": "true",
                "GIT_CONFIG_KEY_2": "maintenance.auto",
                "GIT_CONFIG_VALUE_2": "false",
            },
            id="off-not-last-is-added-again",
        ),
        pytest.param(
            {
                "GIT_CONFIG_COUNT": "2",
                "GIT_CONFIG_KEY_0": "core.hooksPath",
                "GIT_CONFIG_VALUE_0": "/dev/null",
                "GIT_CONFIG_KEY_1": "maintenance.auto",
                "GIT_CONFIG_VALUE_1": "false",
            },
            {
                "GIT_CONFIG_COUNT": "2",
                "GIT_CONFIG_KEY_0": "core.hooksPath",
                "GIT_CONFIG_VALUE_0": "/dev/null",
                "GIT_CONFIG_KEY_1": "maintenance.auto",
                "GIT_CONFIG_VALUE_1": "false",
            },
            id="off-already-last-is-not-added-twice",
        ),
    ],
)
def test_isolate_from_shell_puts_maintenance_off_after_the_shells_git_config_entries(
    shell: dict[str, str], isolated: dict[str, str]
) -> None:
    environ = dict(shell)

    shell_isolation.isolate_from_shell(environ)

    assert environ == isolated


@pytest.mark.parametrize("count", ["x", "-1", "1.5", " 1", "١"])
def test_isolate_from_shell_refuses_a_git_config_count_that_is_not_ascii_digits(
    count: str,
) -> None:
    """Fails closed: git would read some of these values (``" 1"`` as 1), and guessing where its
    entries end could put ours before one of the shell's."""
    environ = {"GIT_CONFIG_COUNT": count, "PIVOT_METRICS": "1"}

    with pytest.raises(ValueError) as raised:
        shell_isolation.isolate_from_shell(environ)

    assert str(raised.value) == (
        f"GIT_CONFIG_COUNT is {count!r}, not a number of git config entries"
    )
    assert environ == {"GIT_CONFIG_COUNT": count, "PIVOT_METRICS": "1"}, "Should change nothing"


def test_isolating_this_process_environment_again_changes_nothing() -> None:
    """The conftest isolated this process at import; a second run, as a child pytest started with
    this environment makes, adds no git entry and removes nothing."""
    environ = dict(os.environ)

    shell_isolation.isolate_from_shell(environ)

    assert environ == dict(os.environ)


# =============================================================================
# The suite in a configured shell
# =============================================================================


def _isolated_observation(environ: Mapping[str, str]) -> dict[str, object]:
    """What the inner test sees in a process started with ``environ`` once the conftest has
    isolated it: of ``environ``'s ``PIVOT*`` variables only the suite's own inputs, no
    ``VIRTUAL_ENV``, metrics off, no global config, and git's background maintenance off."""
    return {
        "pivot_variables": {
            key: environ[key] for key in shell_isolation.SHELL_VARIABLES_KEPT if key in environ
        },
        "virtual_env": None,
        "metrics_start": 0.0,
        "max_workers_source": "default",
        "global_config_exists": False,
        "maintenance_auto": "false\n",
    }


def test_a_pivot_command_in_the_test_process_reads_no_shell_setting(
    runner: click.testing.CliRunner, pipeline_dir: pathlib.Path
) -> None:
    """``pivot checkout`` runs in this process and registers its project in the cache it links
    from (``config.register_cache_use``); this process holds none of the shell's Pivot settings.

    With ``SHELL_ISOLATION_REPORT`` set (the outer test below sets it) it first writes what it
    saw there as JSON.
    """
    result = runner.invoke(cli.cli, ["checkout"])
    maintenance = subprocess.run(
        ["git", "config", "--get", "maintenance.auto"],
        cwd=pipeline_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    observed = {
        "pivot_variables": {
            key: value for key, value in os.environ.items() if key.startswith("PIVOT")
        },
        "virtual_env": os.environ.get("VIRTUAL_ENV"),
        "metrics_start": metrics.start(),
        "max_workers_source": config_io.get_config_value("core.max_workers")[1].value,
        "global_config_exists": config_files.get_global_config_path().exists(),
        "maintenance_auto": maintenance.stdout,
    }
    report = os.environ.get("SHELL_ISOLATION_REPORT")
    if report:
        pathlib.Path(report).write_text(json.dumps(observed))

    assert result.exit_code == 0, f"{result.output}{result.exception!r}"
    assert observed == _isolated_observation(os.environ)


@pytest.mark.parametrize(
    ("node_id", "rootdir"),
    [
        pytest.param(
            f"packages/pivot/tests/test_conftest.py::{_INNER_TEST}", _REPO_ROOT, id="pivot"
        ),
        pytest.param(
            f"packages/pivot-tui/tests/test_shell_isolation.py::{_INNER_TEST}",
            _REPO_ROOT / "packages" / "pivot-tui",
            id="pivot-tui",
        ),
    ],
)
def test_a_suite_started_from_a_configured_shell_reads_and_writes_none_of_its_settings(
    tmp_path: pathlib.Path, node_id: str, rootdir: pathlib.Path
) -> None:
    """Each suite's inner test, run as CI runs that suite (pivot-tui from its own rootdir), from a
    shell with a Pivot cache, a global Pivot config, Pivot variables, a virtualenv and git's
    background maintenance on: the inner test sees only the suite's own input
    ``PIVOT_TEST_UV``, and nothing is written into the shell's cache or ``~/.config/pivot/``."""
    cache = tmp_path / "shell-cache"
    cache.mkdir()
    venv = tmp_path / "shell-venv"
    venv.mkdir()
    home = tmp_path / "shell-home"
    global_config = home / ".config" / "pivot" / "config.yaml"
    global_config.parent.mkdir(parents=True)
    global_config.write_text("core:\n  max_workers: 1\n")
    report = tmp_path / "report.json"
    env = dict(os.environ)
    env.setdefault("PIVOT_TEST_UV", "/pivot-test-shell/bin/uv")
    env.update(
        PIVOT_CACHE_DIR=str(cache),
        PIVOT_UNSAFE_FINGERPRINTING="1",
        PIVOT_METRICS="1",
        VIRTUAL_ENV=str(venv),
        HOME=str(home),
        SHELL_ISOLATION_REPORT=str(report),
    )
    count = int(env.get("GIT_CONFIG_COUNT") or "0")
    env.update(
        {
            "GIT_CONFIG_COUNT": str(count + 1),
            f"GIT_CONFIG_KEY_{count}": "maintenance.auto",
            f"GIT_CONFIG_VALUE_{count}": "true",
        }
    )

    child = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            node_id,
            "-p",
            "no:cacheprovider",
            "-q",
            f"--basetemp={tmp_path / 'basetemp'}",
        ],
        cwd=_REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )

    assert child.returncode == 0, child.stdout + child.stderr
    assert f"rootdir: {rootdir}\n" in child.stdout, child.stdout
    assert json.loads(report.read_text()) == _isolated_observation(env)
    assert sorted(cache.iterdir()) == [], "Should write nothing into the shell's cache"
    assert sorted(global_config.parent.iterdir()) == [global_config]
    assert global_config.read_text() == "core:\n  max_workers: 1\n"


# =============================================================================
# What a test sets
# =============================================================================


@pytest.fixture
def own_settings(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[pathlib.Path, pathlib.Path]:
    """A ``PIVOT_CACHE_DIR`` and a ``HOME`` this fixture sets, after the autouse fixtures."""
    cache = tmp_path / "own-cache"
    cache.mkdir()
    home = tmp_path / "own-home"
    home.mkdir()
    monkeypatch.setenv("PIVOT_CACHE_DIR", str(cache))
    monkeypatch.setenv("HOME", str(home))
    return cache, home


def test_settings_a_fixture_makes_are_the_ones_its_test_sees(
    own_settings: tuple[pathlib.Path, pathlib.Path], tmp_path: pathlib.Path
) -> None:
    cache, home = own_settings
    root = tmp_path / "project"
    (root / ".pivot").mkdir(parents=True)

    assert config_io.locate_cache_dir(root) == cache.resolve()
    assert config_files.get_global_config_path() == home / ".config" / "pivot" / "config.yaml"


def test_a_commit_starts_no_background_maintenance(
    git_repo: conftest.GitRepo,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """git 2.47 and later start ``git maintenance run --auto --detach`` after a commit unless
    ``maintenance.auto`` is false; its lock in ``.git/objects`` races a copy of the repository."""
    repo, commit = git_repo
    events = tmp_path_factory.mktemp("git-trace") / "events.jsonl"
    monkeypatch.setenv("GIT_TRACE2_EVENT", str(events))
    (repo / "data.txt").write_text("data\n")

    commit("add data")

    setting = subprocess.run(
        ["git", "config", "--get", "maintenance.auto"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    trace = [json.loads(line) for line in events.read_text().splitlines()]
    started = [event["argv"] for event in trace if event["event"] == "child_start"]
    assert [argv for argv in started if "maintenance" in argv] == []
    assert (setting.returncode, setting.stdout) == (0, "false\n"), setting.stderr
