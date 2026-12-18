"""The options and config keys of the remote run cache, per command: the rows of Table F.

One resolver holds each decision: ``cli_helpers.remote_run_cache_ref(flag)`` for
``--remote-run-cache/--no-remote-run-cache`` (`pivot repro`, `status`, `push` and `pull`), and
``cli_helpers.push_ref(flag)`` for ``--push/--no-push`` (`pivot repro`). Each takes the flag (None
when the command was given neither form), else its config key (``remote.run_cache``,
``remote.push_on_repro``), and opens the remote (``sync.create_remote_from_name``) once: the
default remote, or for `pivot push` and `pivot pull` the one `-r NAME` names, whether the flag or
the key turned rows on. A remote it cannot open is refused, exit 1, naming what asked for it and
the setting to fix.

A command's row runs the command in this process (``CliRunner``) on the chain project of
``test_shared_run_cache`` and checks what it did with the remote's run-cache rows: each stage
`pivot repro` restored from the remote's row, each `pivot status` gave ``source: remote``, each
whose row `pivot pull` filed, and each whose row `pivot push` (or `pivot repro` pushing) left on
the remote. Where the command reads rows, another clone first ran the chain, and the remote was
given each stage's objects and row through the backend, so no decision under test sets the
remote up. The resolver's own rows call it in this process; its refusals, and F9's, run in a
process of their own, where the backend's library is missing as it is for a user without it
(A23's way: a package first on ``PYTHONPATH`` that raises the ``ModuleNotFoundError`` of a
package that is not installed). The remote is a fresh bucket on the in-process moto server
(``moto_services``).

The last two tests: `pivot repro --watch`,
`--serve` and `--tui` take neither option (refused, exit 2), with --dry-run or --explain too, and
neither config key turns one on there (``cli_helpers.repro_remote_refs`` gives no remote and says
so once).
"""

from __future__ import annotations

import json
import os
import sys
from typing import TYPE_CHECKING

import pytest
import yaml

from pivot import cli
from pivot.cli import helpers as cli_helpers
from pivot.engine import agent_rpc
from pivot.remote import run_cache, storage, sync
from tests import conftest, helpers
from tests.cli import test_shared_run_cache as shared
from tests.remote import test_remote_run_cache as restores

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable, Sequence

    import click.testing
    from pytest_mock import MockerFixture

# The name of the one remote of each project here
_REMOTE = restores._REMOTE
# A remote URL that nothing reads (opening an S3 remote makes no request), as configured, and as
# its backend normalizes it (``RemoteStorage.url``), the URL a ``RemoteRef`` holds
_UNREAD_URL = "s3://resolver-bucket/cache/"
_UNREAD_NORMALIZED = "s3://resolver-bucket/cache"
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
def bucket(moto_services: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> helpers.S3Bucket:
    """A fresh bucket on the in-process moto server, as the remote ``s3://<bucket>/cache``; this
    process's environment reaches it, as a backend opened here (``_push_the_chain``) needs."""
    made = helpers.s3_bucket(moto_services["s3"])
    for name, value in made.remote.env.items():
        monkeypatch.setenv(name, value)
    return made


def _env(tmp_path: pathlib.Path, bucket: helpers.S3Bucket) -> dict[str, str]:
    """The environment a command here runs in: ``bucket``'s, and a home of its own, so no global
    config applies."""
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    return {**bucket.remote.env, "HOME": str(home)}


def _expected(url: str, on: bool) -> run_cache.RemoteRef | None:
    """A row's decision: the project's one remote, at ``url``, when it is on."""
    return run_cache.RemoteRef(_REMOTE, url) if on else None


def _ok(result: click.testing.Result) -> click.testing.Result:
    assert result.exit_code == 0, result.output
    return result


def _configure(runner: click.testing.CliRunner, settings: Sequence[tuple[str, str]]) -> None:
    """`pivot config set` each key of ``settings`` in the project of the working directory."""
    for key, value in settings:
        _ok(runner.invoke(cli.cli, ["config", "set", key, value]))


def _chain_project(
    runner: click.testing.CliRunner,
    root: pathlib.Path,
    log: pathlib.Path,
    bucket: helpers.S3Bucket,
    settings: Sequence[tuple[str, str]],
) -> None:
    """Make ``root`` the chain project whose one remote is ``bucket``
    (``restores._chain_project``), then `pivot config set` each key of ``settings``."""
    restores._chain_project(root, log, bucket.remote.url)
    _configure(runner, settings)


# The command that sets a clone up by running the chain: both options off by their flags, so it
# reads and sends no row whatever the config keys say and however a resolver reads them
_SETUP_RUN = ("repro", "--no-remote-run-cache", "--no-push")


def _push_the_chain(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, bucket: helpers.S3Bucket
) -> None:
    """Another clone of the chain project runs it (``_SETUP_RUN``), and the remote is given what a
    push of that run sends, through the backend (``restores._push_chain_stage``): each stage's
    objects, then its row at the run key the run reported for it. Every clone here logs to one
    stage log, so each clone's pipeline, and each stage's run key, is the same."""
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _chain_project(runner, root, tmp_path / "stage-runs.log", bucket, ())
        ran = _ok(runner.invoke(cli.cli, [*_SETUP_RUN, "--jsonl"], env=_env(tmp_path, bucket)))
    run_keys = helpers.run_keys(ran.stdout)
    remote = storage.S3Remote(bucket.remote.url)
    clone = restores._Clone(root, root / ".pivot" / "cache")
    for stage in shared._CHAIN:
        restores._push_chain_stage(remote, clone, stage, run_keys[stage])


def _rows_on_remote(bucket: helpers.S3Bucket) -> list[str]:
    """The stage of each run-cache row the remote holds (under ``<prefix>ac/``), sorted."""
    head = f"{shared._PREFIX}ac/"
    return sorted(
        name.removeprefix(head).rsplit("/", 1)[0] for name in shared._bucket_keys(bucket, head)
    )


# What a command did with the remote's run-cache rows: given the command's options and the config
# keys its project sets, each stage whose row it read or sent, sorted
type _RowsUsed = Callable[
    [
        click.testing.CliRunner,
        pathlib.Path,
        helpers.S3Bucket,
        Sequence[str],
        Sequence[tuple[str, str]],
    ],
    list[str],
]


def _restored_by_repro(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: helpers.S3Bucket,
    options: Sequence[str],
    settings: Sequence[tuple[str, str]],
) -> list[str]:
    """`pivot repro --jsonl <options>` in a clone with no lock, cache or state, once another clone
    pushed the chain (``_push_the_chain``): each stage it restored from the remote's row rather
    than ran."""
    _push_the_chain(runner, tmp_path, bucket)
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _chain_project(runner, root, tmp_path / "stage-runs.log", bucket, settings)
        result = _ok(
            runner.invoke(cli.cli, ["repro", "--jsonl", *options], env=_env(tmp_path, bucket))
        )
    return sorted(
        stage
        for stage, outcome in shared._outcomes(result.stdout).items()
        if outcome == shared._REMOTE_HIT
    )


def _sourced_by_status(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: helpers.S3Bucket,
    options: Sequence[str],
    settings: Sequence[tuple[str, str]],
) -> list[str]:
    """`pivot status --json <options>` in a clone with no lock, cache or state, once another clone
    pushed the chain (``_push_the_chain``): each stage it gives ``source: remote``, the stage
    the remote's row resolves."""
    _push_the_chain(runner, tmp_path, bucket)
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _chain_project(runner, root, tmp_path / "stage-runs.log", bucket, settings)
        result = _ok(
            runner.invoke(cli.cli, ["status", "--json", *options], env=_env(tmp_path, bucket))
        )
    return sorted(
        row["name"] for row in json.loads(result.stdout)["stages"] if row.get("source") == "remote"
    )


def _sent_by_push(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: helpers.S3Bucket,
    options: Sequence[str],
    settings: Sequence[tuple[str, str]],
) -> list[str]:
    """`pivot push <options>` in a clone that ran the chain (``_SETUP_RUN``), its project then
    given ``settings``: each stage whose row is on the remote after it."""
    env = _env(tmp_path, bucket)
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _chain_project(runner, root, tmp_path / "stage-runs.log", bucket, ())
        _ok(runner.invoke(cli.cli, list(_SETUP_RUN), env=env))
        _configure(runner, settings)
        _ok(runner.invoke(cli.cli, ["push", *options], env=env))
    return _rows_on_remote(bucket)


def _filed_by_pull(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: helpers.S3Bucket,
    options: Sequence[str],
    settings: Sequence[tuple[str, str]],
) -> list[str]:
    """`pivot pull <options>` in a clone with no lock, cache or state, once another clone pushed
    the chain (``_push_the_chain``): each stage whose row it filed in the clone's local run
    cache (at ``<stage>:<16-hex key>``)."""
    _push_the_chain(runner, tmp_path, bucket)
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _chain_project(runner, root, tmp_path / "stage-runs.log", bucket, settings)
        _ok(runner.invoke(cli.cli, ["pull", *options], env=_env(tmp_path, bucket)))
        filed = shared._filed_rows(root)
    return sorted(key.rsplit(":", 1)[0] for key in filed)


def _sent_by_repro(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: helpers.S3Bucket,
    options: Sequence[str],
    settings: Sequence[tuple[str, str]],
) -> list[str]:
    """`pivot repro <options>` in a clone with no lock, cache or state: each stage whose row is
    on the remote after it."""
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _chain_project(runner, root, tmp_path / "stage-runs.log", bucket, settings)
        _ok(runner.invoke(cli.cli, ["repro", *options], env=_env(tmp_path, bucket)))
    return _rows_on_remote(bucket)


# Each command that takes --remote-run-cache, by what it does with the remote's rows
_COMMANDS = [
    pytest.param(_restored_by_repro, id="repro"),
    pytest.param(_sourced_by_status, id="status"),
    pytest.param(_sent_by_push, id="push"),
    pytest.param(_filed_by_pull, id="pull"),
]
# What a command that reads or sends every stage's row used: each stage of the chain, sorted
_EVERY_STAGE = sorted(shared._CHAIN)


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


@pytest.mark.parametrize("rows_used", _COMMANDS)
def test_options_off_by_default(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: helpers.S3Bucket,
    rows_used: _RowsUsed,
) -> None:
    """F1: `pivot <command>` given neither --remote-run-cache nor --no-remote-run-cache, with no
    `remote.run_cache` set, reads no row from the remote and sends none: `pivot repro` runs each
    stage, `status` gives no stage ``source: remote``, `push` leaves no row on the remote and
    `pull` files none."""
    assert rows_used(runner, tmp_path, bucket, (), ()) == []


@pytest.mark.parametrize("rows_used", _COMMANDS)
def test_config_key_turns_the_option_on(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: helpers.S3Bucket,
    rows_used: _RowsUsed,
) -> None:
    """F2: `pivot <command>` with no flag and `remote.run_cache: true` reads or sends each
    stage's row on the default remote: `pivot repro` restores each stage from the remote's row,
    `status` gives each ``source: remote``, `push` leaves each row on the remote and `pull` files
    each."""
    used = rows_used(runner, tmp_path, bucket, (), [("remote.run_cache", "true")])

    assert used == _EVERY_STAGE


@pytest.mark.parametrize("rows_used", _COMMANDS)
def test_no_flag_wins_over_the_key(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: helpers.S3Bucket,
    rows_used: _RowsUsed,
) -> None:
    """F3: `pivot <command> --no-remote-run-cache` with `remote.run_cache: true` reads no row
    from the remote and sends none, as F1."""
    used = rows_used(
        runner, tmp_path, bucket, ["--no-remote-run-cache"], [("remote.run_cache", "true")]
    )

    assert used == []


@pytest.mark.parametrize("rows_used", _COMMANDS)
def test_flag_wins_over_the_key(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: helpers.S3Bucket,
    rows_used: _RowsUsed,
) -> None:
    """F4: `pivot <command> --remote-run-cache` with `remote.run_cache: false` reads or sends
    each stage's row on the default remote, as F2."""
    used = rows_used(
        runner, tmp_path, bucket, ["--remote-run-cache"], [("remote.run_cache", "false")]
    )

    assert used == _EVERY_STAGE


# =============================================================================
# F6: --push and remote.push_on_repro on pivot repro (F5's rows are in test_config_schema)
# =============================================================================


@pytest.mark.parametrize(
    ("options", "settings", "pushed"),
    [
        pytest.param((), (), [], id="off-by-default"),
        pytest.param((), (("remote.push_on_repro", "true"),), _EVERY_STAGE, id="key-turns-it-on"),
        pytest.param(("--no-push",), (("remote.push_on_repro", "true"),), [], id="no-flag-wins"),
        pytest.param(
            ("--push",), (("remote.push_on_repro", "false"),), _EVERY_STAGE, id="flag-wins"
        ),
    ],
)
def test_push_on_repro_key(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: helpers.S3Bucket,
    options: tuple[str, ...],
    settings: tuple[tuple[str, str], ...],
    pushed: list[str],
) -> None:
    """F6: rows F1-F4 for `pivot repro --push/--no-push` and `remote.push_on_repro`: a run of the
    chain in a clone with no lock, cache or state leaves each stage's row on the remote when the
    row's flag or key turns the push on, and no row when it is off."""
    assert _sent_by_repro(runner, tmp_path, bucket, options, settings) == pushed


# =============================================================================
# F7: pivot status -r with and without --remote-run-cache
# =============================================================================


def test_status_remote_counts_and_remote_run_cache_combine(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: helpers.S3Bucket,
) -> None:
    """F7: after a run of the chain, `pivot status -r --json` gives the remote's sync counts (its
    three outputs to push, nothing to pull) and no ``source``; with --remote-run-cache as well
    it gives the same counts, and each stage, whose lock matches, is ``cached`` with
    ``source: local`` (design 10) beside the rest of its row."""
    env = _env(tmp_path, bucket)
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _chain_project(runner, root, tmp_path / "stage-runs.log", bucket, ())
        _ok(runner.invoke(cli.cli, ["repro"], env=env))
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
            "Read run-cache rows (pivot repro, status, pull) and send them (pivot push) through "
            + "the command's remote: the -r remote of push and pull, else the default remote.",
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


@pytest.mark.parametrize(
    "options",
    [
        pytest.param(("--push",), id="push"),
        pytest.param(("--remote-run-cache",), id="read"),
        pytest.param(("--push", "--no-remote-run-cache"), id="push-no-read"),
        pytest.param(("--no-push", "--remote-run-cache"), id="no-push-read"),
    ],
)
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
    bucket: helpers.S3Bucket,
    mode: tuple[str, ...],
    shown: tuple[str, ...],
    options: tuple[str, ...],
) -> None:
    """`pivot repro --watch`, `--watch --serve` or `--tui` given --push or --remote-run-cache,
    alone or with --dry-run or --explain, is refused before anything runs, exit 2.
    No stage runs and no remote or server is opened."""
    log = tmp_path / "stage-runs.log"
    env = _env(tmp_path, bucket)
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _chain_project(runner, root, log, bucket, ())
        opened = mocker.spy(sync, "create_remote_from_name")
        claimed = mocker.spy(agent_rpc, "claim_socket")
        result = runner.invoke(cli.cli, ["repro", *mode, *shown, *options], env=env)

    assert result.exit_code == 2, result.output
    for name in ("--push", "--remote-run-cache", "--watch", "--serve", "--tui"):
        assert name in result.stderr, result.stderr
    assert not list(root.rglob("*.sock")), "refusal must not start a server"
    assert shared._ran(log) == []
    assert opened.call_args_list == []
    claimed.assert_not_called()
    assert shared._bucket_keys(bucket, "") == []


@pytest.mark.parametrize(
    ("settings", "remote_run_cache", "push", "notice"),
    [
        pytest.param(("remote.run_cache",), None, None, True, id="read-key"),
        pytest.param(("remote.push_on_repro",), None, None, True, id="push-key"),
        pytest.param(
            ("remote.run_cache", "remote.push_on_repro"), None, None, True, id="both-keys"
        ),
        pytest.param(("remote.run_cache",), False, None, False, id="no-read-overrides-key"),
        pytest.param(("remote.push_on_repro",), None, False, False, id="no-push-overrides-key"),
        pytest.param(
            ("remote.run_cache", "remote.push_on_repro"),
            False,
            False,
            False,
            id="both-negatives-override-keys",
        ),
        pytest.param(
            ("remote.run_cache", "remote.push_on_repro"),
            False,
            None,
            True,
            id="no-read-leaves-push-note",
        ),
        pytest.param(
            ("remote.run_cache", "remote.push_on_repro"),
            None,
            False,
            True,
            id="no-push-leaves-read-note",
        ),
    ],
)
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
    settings: tuple[str, ...],
    remote_run_cache: bool | None,
    push: bool | None,
    notice: bool,
    watch: bool,
    serve: bool,
    tui: bool,
    dry_run: bool,
    explain: bool,
) -> None:
    """Sessions take no remote; enabled keys give one notice unless explicit negatives override them."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        (root / ".pivot" / "config.yaml").write_text(
            yaml.safe_dump({"remotes": {_REMOTE: _UNREAD_URL}})
        )
        for key in settings:
            _ok(runner.invoke(cli.cli, ["config", "set", key, "true"]))
        opened = mocker.spy(sync, "create_remote_from_name")
        capsys.readouterr()
        resolved = cli_helpers.repro_remote_refs(
            remote_run_cache,
            push,
            watch=watch,
            serve=serve,
            tui=tui,
            dry_run=dry_run,
            explain=explain,
        )
        printed = capsys.readouterr()

    assert (resolved, opened.call_args_list) == ((None, None), [])
    assert printed.out == ""
    notices = printed.err.splitlines()
    assert len(notices) == int(notice), printed.err
    for line in notices:
        assert "remote.run_cache" in line and "remote.push_on_repro" in line, line
