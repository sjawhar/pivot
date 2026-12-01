"""The options and config keys of the remote run cache, per command: the rows of Table F of
BET-1792's plan.

One resolver holds each decision: ``cli_helpers.remote_run_cache_ref(flag)`` for
``--remote-run-cache/--no-remote-run-cache`` (`pivot repro`, `status`, `push` and `pull`), and
``cli_helpers.push_ref(flag)`` for ``--push/--no-push`` (`pivot repro`). Each takes the flag (None
when the command was given neither form), else its config key (``remote.run_cache``,
``remote.push_on_repro``), and opens the default remote (``sync.create_remote_from_name(None)``)
once. A remote it cannot open is refused, exit 1, naming what asked for it and the setting to fix.

A command's row runs the command in this process (``CliRunner``) on the chain project of
``test_shared_run_cache`` with a spy on its resolver: the command must give the resolver the value
of its own option, once, and get that row's decision. The command needs the remote the resolver
returns to read or send a row at all, so the rows of Tables A to D, which give the flag, show the
decision is the one it acts on. The resolver's own rows call it in this process; its refusals,
and F9's, run in a process of their own, where the backend's library is missing as it is for a
user without it (A23's way: a package first on ``PYTHONPATH`` that raises the
``ModuleNotFoundError`` of a package that is not installed). The remote is a fresh bucket on the
in-process moto server (``moto_services``).

The last two tests hold the architect's ruling that replaced rows B39-B44: `pivot repro --watch`,
`--serve` and `--tui` take neither option (refused, exit 2), with --dry-run or --explain too, and
neither config key turns one on there (``cli_helpers.repro_remote_refs`` gives no remote and says
so once).
"""

from __future__ import annotations

import json
import os
import sys
from typing import TYPE_CHECKING, Any, NamedTuple
from unittest import mock

import pytest
import yaml

from pivot import cli
from pivot.cli import helpers as cli_helpers
from pivot.remote import run_cache, sync
from tests import conftest, helpers
from tests.cli import test_shared_run_cache as shared
from tests.remote import test_remote_run_cache as restores

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Sequence

    import click.testing
    from pytest_mock import MockerFixture

# The name of the one remote of each project here
_REMOTE = restores._REMOTE
# A remote URL that nothing reads (opening an S3 remote makes no request), as configured, and as
# its backend normalizes it (``RemoteStorage.url``), the URL a ``RemoteRef`` holds
_UNREAD_URL = "s3://resolver-bucket/cache/"
_UNREAD_NORMALIZED = "s3://resolver-bucket/cache"
# The commands that take --remote-run-cache
_COMMANDS = [pytest.param(name, id=name) for name in ("repro", "status", "push", "pull")]
# Each remote a command cannot open: the remotes configured, the backend libraries missing, and
# the message `remote_config.get_remote_url` or the backend gives
_UNUSABLE = [
    pytest.param(
        {},
        (),
        "No remotes configured. Use 'pivot config set remotes.<name> <url>' to add one.",
        id="none",
    ),
    pytest.param(
        {"origin": "s3://origin-bucket/cache", "backup": "s3://backup-bucket/cache"},
        (),
        "No default remote set and multiple remotes configured. Pass --remote <name> to "
        + "push, pull, fetch or get, or run 'pivot config set default_remote <name>' to set "
        + "a default.",
        id="several",
    ),
    pytest.param(
        {"origin": "s3://origin-bucket/cache"},
        ("aioboto3",),
        "aioboto3 is required for S3 remote storage. Install with: pip install pivot[s3]",
        id="no-extra",
    ),
]
# What asks for the remote, and how a refusal names it: each resolver, given its flag or left to
# its config key (the config the project holds), and the refusal's text before the cause
_ASKERS = [
    pytest.param(
        "remote_run_cache_ref",
        True,
        {},
        "--remote-run-cache needs a usable remote",
        id="remote-run-cache-flag",
    ),
    pytest.param(
        "remote_run_cache_ref",
        None,
        {"remote": {"run_cache": True}},
        "remote.run_cache is true and needs a usable remote (turn it off with "
        + "--no-remote-run-cache or 'pivot config set remote.run_cache false')",
        id="remote-run-cache-key",
    ),
    pytest.param("push_ref", True, {}, "--push needs a usable remote", id="push-flag"),
    pytest.param(
        "push_ref",
        None,
        {"remote": {"push_on_repro": True}},
        "remote.push_on_repro is true and needs a usable remote (turn it off with --no-push "
        + "or 'pivot config set remote.push_on_repro false')",
        id="push-key",
    ),
]
# A process that runs a resolver as a command would, and prints what it returned
_PROBE = """\
import click

from pivot.cli import helpers


@click.command()
def probe() -> None:
    click.echo(repr(helpers.{resolver}({flag!r})))


probe()
"""


# =============================================================================
# The project, the remote and the decision
# =============================================================================


@pytest.fixture
def bucket(moto_services: dict[str, str]) -> shared._Bucket:
    """A fresh bucket on the in-process moto server, as the remote ``s3://<bucket>/cache``."""
    return shared._s3_bucket(moto_services["s3"])


def _env(tmp_path: pathlib.Path, bucket: shared._Bucket) -> dict[str, str]:
    """The environment a command here runs in: ``bucket``'s, and a home of its own, so no global
    config applies."""
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    return {**bucket.remote.env, "HOME": str(home)}


def _expected(url: str, on: bool) -> run_cache.RemoteRef | None:
    """A row's decision: the project's one remote, at ``url``, when it is on."""
    return run_cache.RemoteRef(_REMOTE, url) if on else None


def _asked(command: str, flag: bool | None) -> Any:
    """How `pivot <command>` asks ``remote_run_cache_ref``: with its flag, and, for `push` and
    `pull`, whose `-r NAME` names the remote their rows go to or come from, that name (None:
    the default remote)."""
    return mock.call(flag, remote_name=None) if command in ("push", "pull") else mock.call(flag)


def _ok(result: click.testing.Result) -> click.testing.Result:
    assert result.exit_code == 0, result.output
    return result


def _chain_project(
    runner: click.testing.CliRunner,
    root: pathlib.Path,
    log: pathlib.Path,
    bucket: shared._Bucket,
    settings: Sequence[tuple[str, str]],
) -> None:
    """Make ``root`` the chain project whose one remote is ``bucket``
    (``restores._chain_project``), then `pivot config set` each key of ``settings``."""
    restores._chain_project(root, log, bucket.remote.url)
    for key, value in settings:
        _ok(runner.invoke(cli.cli, ["config", "set", key, value]))


class _Decided(NamedTuple):
    """A command run with a spy on its resolver."""

    result: click.testing.Result
    calls: list[Any]  # each call the command made of the resolver
    returned: list[Any]  # what each call returned


def _decide(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    bucket: shared._Bucket,
    resolver: str,
    argv: Sequence[str],
    settings: Sequence[tuple[str, str]] = (),
) -> _Decided:
    """`pivot <argv>` in the chain project (``_chain_project`` with ``settings``), with a spy on
    ``cli_helpers.<resolver>``."""
    env = _env(tmp_path, bucket)
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _chain_project(runner, root, tmp_path / "stage-runs.log", bucket, settings)
        spy = mocker.spy(cli_helpers, resolver)
        result = runner.invoke(cli.cli, list(argv), env=env)
    return _Decided(result, spy.call_args_list, spy.spy_return_list)


def _search_path(tmp_path: pathlib.Path, shadowed: tuple[str, ...]) -> str:
    """A ``PYTHONPATH`` whose first directory holds, for each package of ``shadowed``, one that
    raises the ``ModuleNotFoundError`` Python raises for a package that is not installed, then
    this process's ``PYTHONPATH``."""
    shadow = tmp_path / "shadow"
    shadow.mkdir()
    for module in shadowed:
        (shadow / module).mkdir()
        (shadow / module / "__init__.py").write_text(
            f"raise ModuleNotFoundError(\"No module named '{module}'\", name={module!r})\n"
        )
    inherited = filter(None, os.environ.get("PYTHONPATH", "").split(os.pathsep))
    return os.pathsep.join([str(shadow), *inherited])


# =============================================================================
# F1-F4: --remote-run-cache and remote.run_cache, per command
# =============================================================================


@pytest.mark.parametrize("command", _COMMANDS)
def test_options_off_by_default(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    bucket: shared._Bucket,
    command: str,
) -> None:
    """F1: `pivot <command>` given neither --remote-run-cache nor --no-remote-run-cache, with no
    `remote.run_cache` set, asks the resolver once with no flag, and the option is off."""
    decided = _decide(runner, tmp_path, mocker, bucket, "remote_run_cache_ref", [command])

    _ok(decided.result)
    assert (decided.calls, decided.returned) == ([_asked(command, None)], [None])


@pytest.mark.parametrize("command", _COMMANDS)
def test_config_key_turns_the_option_on(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    bucket: shared._Bucket,
    command: str,
) -> None:
    """F2: `pivot <command>` with no flag and `remote.run_cache: true` asks the resolver once
    with no flag, and the option is on: the default remote."""
    decided = _decide(
        runner,
        tmp_path,
        mocker,
        bucket,
        "remote_run_cache_ref",
        [command],
        [("remote.run_cache", "true")],
    )

    _ok(decided.result)
    assert (decided.calls, decided.returned) == (
        [_asked(command, None)],
        [_expected(bucket.remote.url, True)],
    )


@pytest.mark.parametrize("command", _COMMANDS)
def test_no_flag_wins_over_the_key(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    bucket: shared._Bucket,
    command: str,
) -> None:
    """F3: `pivot <command> --no-remote-run-cache` with `remote.run_cache: true` asks the
    resolver once with the flag off, and the option is off."""
    decided = _decide(
        runner,
        tmp_path,
        mocker,
        bucket,
        "remote_run_cache_ref",
        [command, "--no-remote-run-cache"],
        [("remote.run_cache", "true")],
    )

    _ok(decided.result)
    assert (decided.calls, decided.returned) == ([_asked(command, False)], [None])


@pytest.mark.parametrize("command", _COMMANDS)
def test_flag_wins_over_the_key(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    bucket: shared._Bucket,
    command: str,
) -> None:
    """F4: `pivot <command> --remote-run-cache` with `remote.run_cache: false` asks the resolver
    once with the flag on, and the option is on: the default remote."""
    decided = _decide(
        runner,
        tmp_path,
        mocker,
        bucket,
        "remote_run_cache_ref",
        [command, "--remote-run-cache"],
        [("remote.run_cache", "false")],
    )

    _ok(decided.result)
    assert (decided.calls, decided.returned) == (
        [_asked(command, True)],
        [_expected(bucket.remote.url, True)],
    )


# =============================================================================
# F6: --push and remote.push_on_repro on pivot repro (F5's rows are in test_config_schema)
# =============================================================================


@pytest.mark.parametrize(
    ("argv", "settings", "flag", "on"),
    [
        pytest.param((), (), None, False, id="off-by-default"),
        pytest.param((), (("remote.push_on_repro", "true"),), None, True, id="key-turns-it-on"),
        pytest.param(
            ("--no-push",), (("remote.push_on_repro", "true"),), False, False, id="no-flag-wins"
        ),
        pytest.param(("--push",), (("remote.push_on_repro", "false"),), True, True, id="flag-wins"),
    ],
)
def test_push_on_repro_key(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    bucket: shared._Bucket,
    argv: tuple[str, ...],
    settings: tuple[tuple[str, str], ...],
    flag: bool | None,
    on: bool,
) -> None:
    """F6: rows F1-F4 for `pivot repro --push/--no-push` and `remote.push_on_repro`: the command
    asks ``push_ref`` once with its flag, and gets the row's decision."""
    decided = _decide(runner, tmp_path, mocker, bucket, "push_ref", ["repro", *argv], settings)

    _ok(decided.result)
    assert (decided.calls, decided.returned) == (
        [mocker.call(flag)],
        [_expected(bucket.remote.url, on)],
    )


# =============================================================================
# F7: pivot status -r with and without --remote-run-cache
# =============================================================================


def test_status_remote_counts_and_remote_run_cache_combine(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    bucket: shared._Bucket,
) -> None:
    """F7: after a run of the chain, `pivot status -r --json` gives the remote's sync counts (its
    three outputs to push, nothing to pull) and no ``source``; with --remote-run-cache as well
    it gives the same counts, and each stage, whose lock matches, is ``cached`` with
    ``source: local`` (design 10) beside the rest of its row."""
    env = _env(tmp_path, bucket)
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _chain_project(runner, root, tmp_path / "stage-runs.log", bucket, ())
        _ok(runner.invoke(cli.cli, ["repro"], env=env))
        spy = mocker.spy(cli_helpers, "remote_run_cache_ref")
        counted = _ok(runner.invoke(cli.cli, ["status", "-r", "--json"], env=env))
        combined = _ok(
            runner.invoke(cli.cli, ["status", "-r", "--remote-run-cache", "--json"], env=env)
        )

    plain = json.loads(counted.stdout)
    both = json.loads(combined.stdout)
    assert plain["remote"] == {
        "name": _REMOTE,
        "url": bucket.remote.url,
        "push_count": 3,
        "pull_count": 0,
    }
    assert [(row["name"], row["status"]) for row in plain["stages"]] == [
        (stage, "cached") for stage in shared._CHAIN
    ]
    assert both["remote"] == plain["remote"]
    assert both["stages"] == [{**row, "source": "local"} for row in plain["stages"]]
    assert (spy.call_args_list, spy.spy_return_list) == (
        [mocker.call(None), mocker.call(True)],
        [None, _expected(bucket.remote.url, True)],
    )


# =============================================================================
# F8: the keys are known to `pivot config get` and to shell completion
# =============================================================================


def test_new_remote_keys_are_known(runner: click.testing.CliRunner, tmp_path: pathlib.Path) -> None:
    """F8: `pivot config get` reads each new key at its default, and the shell completion of
    `pivot config get remote.` (zsh, which shows each key's description) lists both new keys
    with their descriptions after the transfer keys."""
    home = tmp_path / "home"
    home.mkdir()
    with conftest.isolated_pivot_dir(runner, tmp_path):
        got = {
            key: runner.invoke(cli.cli, ["config", "get", key], env={"HOME": str(home)})
            for key in ("remote.run_cache", "remote.push_on_repro")
        }
        completed = runner.invoke(
            cli.cli,
            [],
            prog_name="pivot",
            env={
                "HOME": str(home),
                "_PIVOT_COMPLETE": "zsh_complete",
                "COMP_WORDS": "pivot config get remote.",
                "COMP_CWORD": "3",
            },
        )

    assert {key: (result.exit_code, result.stdout) for key, result in got.items()} == {
        "remote.run_cache": (0, "remote.run_cache = False (default)\n"),
        "remote.push_on_repro": (0, "remote.push_on_repro = False (default)\n"),
    }
    _ok(completed)
    lines = completed.stdout.splitlines()
    assert [tuple(lines[at : at + 3]) for at in range(0, len(lines), 3)] == [
        ("plain", "remote.jobs", "Concurrent transfer jobs"),
        ("plain", "remote.retries", "Retry attempts"),
        ("plain", "remote.connect_timeout", "Connection timeout (seconds)"),
        (
            "plain",
            "remote.run_cache",
            "Read run-cache rows from the default remote (pivot repro, status, pull) and send "
            + "them (pivot push)",
        ),
        (
            "plain",
            "remote.push_on_repro",
            "pivot repro pushes each stage's objects and run-cache row to the default remote "
            + "as it finishes",
        ),
    ]


# =============================================================================
# F9: pivot repro --push (or remote.push_on_repro) with no usable remote
# =============================================================================


@pytest.mark.parametrize(("remotes", "shadowed", "message"), _UNUSABLE)
@pytest.mark.parametrize(
    ("argv", "settings", "refusal"),
    [
        pytest.param(("--push",), (), "--push needs a usable remote", id="flag"),
        pytest.param(
            (),
            (("remote.push_on_repro", "true"),),
            "remote.push_on_repro is true and needs a usable remote (turn it off with --no-push "
            + "or 'pivot config set remote.push_on_repro false')",
            id="key",
        ),
    ],
)
def test_push_with_no_usable_remote_is_refused(
    tmp_path: pathlib.Path,
    argv: tuple[str, ...],
    settings: tuple[tuple[str, str], ...],
    refusal: str,
    remotes: dict[str, str],
    shadowed: tuple[str, ...],
    message: str,
) -> None:
    """F9: `pivot repro --push`, or `pivot repro` with `remote.push_on_repro: true`, with no
    remote configured, with several and no `default_remote`, or without the backend's extra
    installed, is refused before any stage runs, exit 1, naming what asked for the remote and
    the setting to fix, as A23 refuses --remote-run-cache."""
    log = tmp_path / "stage-runs.log"
    root, home = shared._project(
        tmp_path, None, shared._pipeline(log), {"data/raw/in.txt": "hello\n"}
    )
    for key, value in (*((f"remotes.{name}", url) for name, url in remotes.items()), *settings):
        helpers.ok(helpers.run_pivot(root, home, "config", "set", key, value))

    refused = helpers.run_pivot(
        root, home, "repro", *argv, extra_env={"PYTHONPATH": _search_path(tmp_path, shadowed)}
    )

    out = refused.stdout + refused.stderr
    assert refused.returncode == 1, out
    assert f"Error: {refusal}: {message}" in refused.stderr.splitlines(), out
    assert shared._ran(log) == [], "refused before any stage"
    assert not (root / ".pivot" / "stages" / "p").exists(), "no stage wrote a lock"


# =============================================================================
# The resolvers themselves
# =============================================================================


@pytest.mark.parametrize(
    ("resolver", "key"),
    [
        pytest.param("remote_run_cache_ref", "remote.run_cache", id="remote-run-cache"),
        pytest.param("push_ref", "remote.push_on_repro", id="push"),
    ],
)
@pytest.mark.parametrize(
    ("flag", "configured", "on"),
    [
        pytest.param(None, (), False, id="no-flag-key-unset"),
        pytest.param(None, ("false",), False, id="no-flag-key-false"),
        pytest.param(None, ("true",), True, id="no-flag-key-true"),
        pytest.param(False, ("true",), False, id="negated-flag-key-true"),
        pytest.param(False, (), False, id="negated-flag-key-unset"),
        pytest.param(True, ("false",), True, id="flag-key-false"),
        pytest.param(True, (), True, id="flag-key-unset"),
    ],
)
def test_a_resolver_takes_the_flag_else_its_key(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
    flag: bool | None,
    configured: tuple[str, ...],
    on: bool,
    resolver: str,
    key: str,
) -> None:
    """Each resolver decides by its flag, else by its config key (set by `pivot config set`,
    or unset), and opens the default remote once when the decision is on, never when it is
    off. An `on` decision names the remote and its URL as the backend normalizes it (the
    configured URL ends with a slash, the ``RemoteRef``'s does not). A home of its own keeps
    the developer's global config out."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        (root / ".pivot" / "config.yaml").write_text(
            yaml.safe_dump({"remotes": {_REMOTE: _UNREAD_URL}})
        )
        for value in configured:
            _ok(runner.invoke(cli.cli, ["config", "set", key, value]))
        opened = mocker.spy(sync, "create_remote_from_name")
        decided = getattr(cli_helpers, resolver)(flag)

    assert (decided, opened.call_args_list) == (
        _expected(_UNREAD_NORMALIZED, on),
        [mocker.call(None)] * on,
    )


@pytest.mark.parametrize(("remotes", "shadowed", "message"), _UNUSABLE)
@pytest.mark.parametrize(("resolver", "flag", "settings", "refusal"), _ASKERS)
def test_a_resolver_refuses_a_remote_it_cannot_open(
    tmp_path: pathlib.Path,
    resolver: str,
    flag: bool | None,
    settings: dict[str, object],
    refusal: str,
    remotes: dict[str, str],
    shadowed: tuple[str, ...],
    message: str,
) -> None:
    """A23 and F9 at the resolver: run as a command runs it, in a process whose project has no
    remote, several and no `default_remote`, or no backend library, each resolver asked by its
    flag or by its key is refused, exit 1, with one line naming what asked for the remote and
    the setting to fix, then the cause."""
    root = tmp_path / "project"
    (root / ".pivot").mkdir(parents=True)
    (root / ".pivot" / "config.yaml").write_text(yaml.safe_dump({"remotes": remotes, **settings}))
    home = tmp_path / "home"
    home.mkdir()

    probed = helpers.run_cli(
        root,
        home,
        sys.executable,
        "-c",
        _PROBE.format(resolver=resolver, flag=flag),
        extra_env={"PYTHONPATH": _search_path(tmp_path, shadowed)},
    )

    assert (probed.returncode, probed.stdout, probed.stderr) == (
        1,
        "",
        f"Error: {refusal}: {message}\n",
    )


# =============================================================================
# --watch, --serve and --tui take neither option, and no config key turns one on there
# =============================================================================

# The refusal of either option in those modes, and the note when a config key would turn one on
_IN_A_SESSION = (
    "--push and --remote-run-cache do not work with --watch, --serve or --tui: Pivot gives those "
    + 'modes bug fixes only (docs/design/decisions.md, "Consumers and deletion")'
)
_KEYS_IN_A_SESSION = (
    "remote.run_cache and remote.push_on_repro do not apply with --watch, --serve or --tui: this "
    + "session reads and pushes no run-cache row."
)


@pytest.mark.parametrize("option", ["--push", "--remote-run-cache"])
@pytest.mark.parametrize(
    "shown",
    [
        pytest.param((), id="run"),
        pytest.param(("--dry-run",), id="dry-run"),
        pytest.param(("--explain",), id="explain"),
    ],
)
@pytest.mark.parametrize(
    "mode",
    [
        pytest.param(("--watch",), id="watch"),
        pytest.param(("--watch", "--serve"), id="serve"),
        pytest.param(("--tui",), id="tui"),
    ],
)
def test_repro_refuses_remote_options_in_watch_serve_and_tui(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    bucket: shared._Bucket,
    mode: tuple[str, ...],
    shown: tuple[str, ...],
    option: str,
) -> None:
    """`pivot repro --watch`, `--watch --serve` or `--tui` given --push or --remote-run-cache,
    alone or with --dry-run or --explain, is refused before anything runs, exit 2, as a usage
    error with the refusal text: no stage runs and no remote is opened, so nothing reaches it."""
    log = tmp_path / "stage-runs.log"
    env = _env(tmp_path, bucket)
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _chain_project(runner, root, log, bucket, ())
        opened = mocker.spy(sync, "create_remote_from_name")
        result = runner.invoke(cli.cli, ["repro", *mode, *shown, option], env=env)

    assert result.exit_code == 2, result.output
    assert result.stderr.splitlines()[-1] == f"Error: {_IN_A_SESSION}"
    assert shared._ran(log) == []
    assert opened.call_args_list == []
    assert shared._bucket_keys(bucket, "") == []


@pytest.mark.parametrize("key", ["remote.run_cache", "remote.push_on_repro"])
@pytest.mark.parametrize(
    ("dry_run", "explain"),
    [
        pytest.param(False, False, id="run"),
        pytest.param(True, False, id="dry-run"),
        pytest.param(False, True, id="explain"),
    ],
)
@pytest.mark.parametrize(
    ("watch", "serve", "tui"),
    [
        pytest.param(True, False, False, id="watch"),
        pytest.param(True, True, False, id="serve"),
        pytest.param(False, False, True, id="tui"),
    ],
)
def test_config_keys_do_not_apply_in_watch_serve_and_tui(  # noqa: PLR0913 - one per mode flag
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
    capsys: pytest.CaptureFixture[str],
    key: str,
    watch: bool,
    serve: bool,
    tui: bool,
    dry_run: bool,
    explain: bool,
) -> None:
    """With `remote.run_cache` or `remote.push_on_repro` true and neither option given, the
    resolution of `pivot repro --watch`, `--watch --serve` or `--tui`, alone or with --dry-run or
    --explain, gives the session no remote to read rows from or push to, opens none, and says so
    once on stderr."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        (root / ".pivot" / "config.yaml").write_text(
            yaml.safe_dump({"remotes": {_REMOTE: _UNREAD_URL}})
        )
        _ok(runner.invoke(cli.cli, ["config", "set", key, "true"]))
        opened = mocker.spy(sync, "create_remote_from_name")
        capsys.readouterr()
        resolved = cli_helpers.repro_remote_refs(
            None, None, watch=watch, serve=serve, tui=tui, dry_run=dry_run, explain=explain
        )
        printed = capsys.readouterr()

    assert (resolved, opened.call_args_list) == ((None, None), [])
    assert (printed.out, printed.err) == ("", f"{_KEYS_IN_A_SESSION}\n")
