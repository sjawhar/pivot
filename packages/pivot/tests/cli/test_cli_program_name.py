from __future__ import annotations

import importlib.metadata
import json
import os
import shlex
from typing import TYPE_CHECKING

import pytest
from packaging import requirements

from tests.cli import terminal_cases as cases
from tests.cli import terminal_probe

if TYPE_CHECKING:
    from collections.abc import Mapping

_RAW_NAME = "\npivot\r\t\x1b[31m\u202e"
_VISIBLE_NAME = r"\x0apivot\x0d\x09\x1b[31m\u202e"


def _click_floor() -> str:
    """The lowest Click release that pivot's published requirement on Click accepts."""
    clicks = [
        requirement
        for requirement in map(requirements.Requirement, importlib.metadata.requires("pivot") or [])
        if requirement.name == "click"
    ]
    assert len(clicks) == 1, clicks
    (specifier,) = clicks[0].specifier
    assert specifier.operator == ">=", clicks
    return specifier.version


# The lowest Click release pivot accepts and the installed one, which CI installs from the lock,
# so a script is checked at both ends of the range users get; one release when they coincide.
_SUPPORTED_CLICK = tuple(dict.fromkeys((_click_floor(), importlib.metadata.version("click"))))

# A child that writes Click's own completion script for the program name and shell in its argv,
# with a NUL where Click puts the variable that carries a request. NUL can be neither an
# environment variable's name nor part of one, so it marks that place and nothing else.
_CLICK_SCRIPT_SOURCE = (
    "import sys\nimport click.shell_completion\nfrom pivot import cli\n"
    + "name, shell = sys.argv[1:]\n"
    + "cls = click.shell_completion.get_completion_class(shell)\n"
    + "sys.stdout.buffer.write(cls(cli.cli, {}, name, '\\0').source().encode())\n"
)

# The candidates for a stage argument of _TWO_STAGES, in the order pivot answers them: each
# qualified name, then each bare name, which the pipeline's single prefix allows.
_STAGES = ("p/train", "p/evaluate", "train", "evaluate")
_TWO_STAGES = (
    "import pivot\n"
    "@pivot.stage\ndef train() -> str:\n    return 'model'\n"
    "@pivot.stage\ndef evaluate() -> str:\n    return 'score'\n"
    "with pivot.Pipeline('p') as pipeline:\n    train()\n    evaluate()\n"
)


def _click_script(
    probe: terminal_probe.Probe, name: str, shell: str, env: Mapping[str, str]
) -> bytes:
    """Click's own completion script for the command ``name`` in ``shell``, with one NUL where
    Click puts the variable that carries a request."""
    result = probe.run(
        probe.work,
        "-c",
        _CLICK_SCRIPT_SOURCE,
        name,
        shell,
        executable=probe.python,
        extra_env=env,
    )
    assert result.status == 0, result
    assert result.stderr == b"", result
    assert result.stdout.count(b"\0") == 1, result
    return result.stdout


def _completion_script(
    probe: terminal_probe.Probe, executable: str, name: str, shell: str, env: Mapping[str, str]
) -> tuple[bytes, str]:
    """The script ``executable completion shell`` writes, and the variable its requests set.

    The script must be Click's own script for the command ``name``, and whatever stands where
    Click puts the variable is the variable its requests set.
    """
    result = probe.run(probe.work, "completion", shell, executable=executable, extra_env=env)
    assert result == terminal_probe.Capture(0, result.stdout, b""), result
    script = result.stdout
    before, after = _click_script(probe, name, shell, env).split(b"\0")
    assert script.startswith(before), (script, before)
    assert script.endswith(after), (script, after)
    assert len(script) > len(before) + len(after), (script, before, after)
    return script, os.fsdecode(script[len(before) : len(script) - len(after)])


@pytest.mark.parametrize("terminal", (False, True), ids=("pipe", "pty"))
@pytest.mark.parametrize(
    ("arguments", "status"),
    [
        pytest.param((), 2, id="implicit-root-help"),
        pytest.param(("--help",), 0, id="root-help"),
        pytest.param(("config",), 2, id="implicit-subcommand-help"),
        pytest.param(("config", "--help"), 0, id="subcommand-help"),
        pytest.param(("config", "get", "--help"), 0, id="nested-help"),
    ],
)
def test_program_name_help_matches_literal_visible_name(
    terminal_probe_driver: terminal_probe.Probe,
    completion_click_path: tuple[str, str],
    terminal: bool,
    arguments: tuple[str, ...],
    status: int,
) -> None:
    probe = terminal_probe_driver
    _version, path = completion_click_path
    executable = probe.work / _RAW_NAME
    executable.symlink_to(probe.pivot)
    visible = probe.work / _VISIBLE_NAME
    visible.symlink_to(probe.pivot)
    env = {"PYTHONPATH": path} if path else None

    expected = probe.run(
        probe.work, *arguments, executable=str(visible), terminal=terminal, extra_env=env
    )
    actual = probe.run(
        probe.work, *arguments, executable=str(executable), terminal=terminal, extra_env=env
    )

    assert expected.status == status, expected
    assert actual == expected, actual


@pytest.mark.parametrize("terminal", (False, True), ids=("pipe", "pty"))
@pytest.mark.parametrize(
    ("commands", "usage"),
    [
        pytest.param((), "[OPTIONS] COMMAND [ARGS]...", id="root"),
        pytest.param(("config",), "[OPTIONS] COMMAND [ARGS]...", id="subcommand"),
        pytest.param(("config", "get"), "[OPTIONS] KEY", id="nested"),
    ],
)
def test_program_name_usage_errors_escape_try_hint(
    terminal_probe_driver: terminal_probe.Probe,
    completion_click_path: tuple[str, str],
    terminal: bool,
    commands: tuple[str, ...],
    usage: str,
) -> None:
    probe = terminal_probe_driver
    _version, path = completion_click_path
    executable = probe.work / _RAW_NAME
    executable.symlink_to(probe.pivot)
    visible = probe.work / _VISIBLE_NAME
    visible.symlink_to(probe.pivot)
    env = {"PYTHONPATH": path} if path else None
    baseline = probe.run(
        probe.work, *commands, "--bad", executable=str(visible), terminal=terminal, extra_env=env
    )

    result = probe.run(
        probe.work, *commands, "--bad", executable=str(executable), terminal=terminal, extra_env=env
    )

    command_path = " ".join((_VISIBLE_NAME, *commands))
    expected_prefix = (
        f"Usage: {command_path} {usage}\n" + f"Try '{command_path} --help' for help.\n\n"
    ).encode()
    assert result.status == baseline.status == 2
    assert result == baseline, result
    assert result.stderr.startswith(expected_prefix), result


def test_plain_program_name_help_matches_click(
    terminal_probe_driver: terminal_probe.Probe, completion_click_path: tuple[str, str]
) -> None:
    probe = terminal_probe_driver
    _version, path = completion_click_path
    script = probe.work / "plain_help.py"
    script.write_text(
        "import click\nfrom pivot import cli\n"
        + "command = cli.cli\nactual_parent = expected_parent = None\n"
        + "for name in ('pivot', 'config', 'get'):\n"
        + "    actual = command.make_context(name, [], parent=actual_parent,\n"
        + "                                  resilient_parsing=True, terminal_width=72)\n"
        + "    expected = click.Context(command, info_name=name, parent=expected_parent,\n"
        + "                             resilient_parsing=True, terminal_width=72)\n"
        + "    assert actual.get_usage() == expected.get_usage()\n"
        + "    assert actual.get_help() == expected.get_help()\n"
        + "    actual_parent, expected_parent = actual, expected\n"
        + "    if name == 'pivot':\n"
        + "        command = command.get_command(actual, 'config')\n"
        + "    elif name == 'config':\n"
        + "        command = command.get_command(actual, 'get')\n"
        + "print('plain help unchanged')\n"
    )

    result = probe.run(
        probe.work,
        str(script),
        executable=probe.python,
        extra_env={"PYTHONPATH": path} if path else None,
    )

    assert result == terminal_probe.Capture(0, b"plain help unchanged\n", b""), result


def test_program_name_display_preserves_context_and_argv(
    terminal_probe_driver: terminal_probe.Probe, completion_click_path: tuple[str, str]
) -> None:
    probe = terminal_probe_driver
    _version, path = completion_click_path
    script = probe.work / "raw_context.py"
    script.write_text(
        f"#!{probe.python}\n"
        + "import json, sys\nimport click\nfrom pivot import cli\n"
        + terminal_probe.PROBE_GROUP
        + "class IdentityGroup(ProbeGroup):\n"
        + "    def list_commands(self, ctx):\n"
        + "        return list(self.commands)\n"
        + "@click.command('invoked')\n@click.pass_context\n"
        + "def invoked(ctx):\n"
        + "    return [ctx.info_name, ctx.find_root().info_name, ctx.command_path]\n"
        + "@click.command('inspect')\n@click.argument('value')\n@click.pass_context\n"
        + "def inspect_name(ctx, value):\n"
        + "    root = ctx.find_root()\n"
        + "    root.get_help()\n    root.get_usage()\n    ctx.get_help()\n    ctx.get_usage()\n"
        + "    click.echo(json.dumps({'root': root.info_name, 'command': ctx.info_name,\n"
        + "                           'info': root.to_info_dict()['info_name'],\n"
        + "                           'argv': sys.argv, 'value': value,\n"
        + "                           'invoked': root.invoke(invoked)}))\n"
        + "group = IdentityGroup(name='pivot')\ngroup.add_command(inspect_name)\ngroup.main()\n"
    )
    script.chmod(0o755)
    executable = probe.work / _RAW_NAME
    executable.symlink_to(script)
    value = "argument\n\r\t\x1b[31m\u202e"

    result = probe.run(
        probe.work,
        "inspect",
        value,
        executable=str(executable),
        extra_env={"PYTHONPATH": path} if path else None,
    )

    assert result.status == 0, result
    assert result.stderr == b"", result
    assert json.loads(result.stdout) == {
        "root": _RAW_NAME,
        "command": "inspect",
        "info": _RAW_NAME,
        "argv": [str(executable), "inspect", value],
        "value": value,
        "invoked": ["invoked", _RAW_NAME, _VISIBLE_NAME + " invoked"],
    }


@pytest.mark.parametrize("shell", cases.SHELLS)
def test_program_name_completion_source_preserves_identity(
    terminal_probe_driver: terminal_probe.Probe,
    completion_click_path: tuple[str, str],
    shell: str,
) -> None:
    probe = terminal_probe_driver
    _version, path = completion_click_path
    executable = probe.work / _RAW_NAME
    executable.symlink_to(probe.pivot)
    env = {"PYTHONPATH": path} if path else {}
    script, variable = _completion_script(probe, str(executable), _RAW_NAME, shell, env)
    assert _RAW_NAME.encode() in script, script

    direct = probe.run(
        probe.work, executable=str(executable), extra_env=env | {variable: f"{shell}_source"}
    )

    assert direct == terminal_probe.Capture(0, script, b""), direct


@pytest.mark.parametrize("shell", cases.SHELLS)
def test_program_name_completion_callbacks_keep_raw_context(
    terminal_probe_driver: terminal_probe.Probe,
    completion_click_path: tuple[str, str],
    shell: str,
) -> None:
    probe = terminal_probe_driver
    _version, path = completion_click_path
    name = "pivot\r\x1b[31m\u202e"
    script = probe.work / "raw_completion.py"
    script.write_text(
        f"#!{probe.python}\n"
        + "import click\nimport click.shell_completion\nfrom pivot import cli\n"
        + terminal_probe.PROBE_GROUP
        + "def candidates(ctx, param, incomplete):\n"
        + "    return [click.shell_completion.CompletionItem(ctx.find_root().info_name,\n"
        + "                                                   type='file', help='literal help')]\n"
        + "@click.command('inspect')\n@click.argument('value', shell_complete=candidates)\n"
        + "def inspect_name(value):\n    raise AssertionError('completion invoked command')\n"
        + "group = ProbeGroup(name='pivot')\ngroup.add_command(inspect_name)\ngroup.main()\n"
    )
    script.chmod(0o755)
    executable = probe.work / name
    executable.symlink_to(script)
    click_env = {"PYTHONPATH": path} if path else {}
    _script, variable = _completion_script(probe, str(executable), name, shell, click_env)
    env = click_env | {
        variable: f"{shell}_complete",
        "COMP_WORDS": shlex.join((name, "inspect") if shell == "fish" else (name, "inspect", "")),
        "COMP_CWORD": "" if shell == "fish" else "2",
    }

    result = probe.run(probe.work, executable=str(executable), extra_env=env)

    expected = terminal_probe.protocol_bytes(shell, (name,), "file", "literal help")
    assert result == terminal_probe.Capture(0, expected, b""), result


@pytest.mark.parametrize("completion_click_path", _SUPPORTED_CLICK, indirect=True)
@pytest.mark.parametrize("shell", cases.SHELLS)
def test_plain_pivot_completion_source_is_clicks_script_for_pivot(
    terminal_probe_driver: terminal_probe.Probe,
    completion_click_path: tuple[str, str],
    shell: str,
) -> None:
    """The installed ``pivot completion`` writes Click's own script for ``pivot``, carrying
    ``_PIVOT_COMPLETE``, the variable plain pivot's script has always set, so scripts users
    already sourced keep working."""
    probe = terminal_probe_driver
    _version, path = completion_click_path
    env = {"PYTHONPATH": path} if path else {}

    result = probe.run(probe.work, "completion", shell, extra_env=env)

    expected = _click_script(probe, "pivot", shell, env).replace(b"\0", b"_PIVOT_COMPLETE")
    assert result == terminal_probe.Capture(0, expected, b""), result


@pytest.mark.parametrize("completion_click_path", _SUPPORTED_CLICK, indirect=True)
@pytest.mark.parametrize("shell", cases.SHELLS)
@pytest.mark.parametrize(
    ("invocation", "name"),
    [
        # The installed console script, found by name on PATH.
        pytest.param("pivot", "pivot", id="installed"),
        pytest.param("pivot-dev", "pivot-dev", id="hyphen"),
        pytest.param("pivot.dev", "pivot.dev", id="one-period"),
        pytest.param("pivot.dev.2", "pivot.dev.2", id="two-periods"),
        pytest.param("{links}/pivot.dev", "pivot.dev", id="absolute-path"),
    ],
)
def test_completion_script_of_each_executable_name_answers_its_requests(
    terminal_probe_driver: terminal_probe.Probe,
    completion_click_path: tuple[str, str],
    shell: str,
    invocation: str,
    name: str,
) -> None:
    """Under each name pivot is run by, ``completion`` writes Click's script for that name, and
    a request through the variable that script sets gets the pipeline's stage names."""
    probe = terminal_probe_driver
    _version, path = completion_click_path
    links = probe.work / "links"
    links.mkdir()
    for link in ("pivot-dev", "pivot.dev", "pivot.dev.2"):
        (links / link).symlink_to(probe.pivot)
    executable = invocation.format(links=links)
    env = {
        "PATH": os.pathsep.join((str(links), os.path.dirname(probe.pivot), probe.env["PATH"])),
    } | ({"PYTHONPATH": path} if path else {})
    root = probe.project("stages")
    (root / "pipeline.py").write_text(_TWO_STAGES)
    _script, variable = _completion_script(probe, executable, name, shell, env)

    reply = terminal_probe.completion_capture(
        probe, root, shell, ("repro",), "", env, executable=executable, variable=variable
    )

    expected = terminal_probe.protocol_bytes(shell, _STAGES)
    assert reply == terminal_probe.Capture(0, expected, b""), reply
