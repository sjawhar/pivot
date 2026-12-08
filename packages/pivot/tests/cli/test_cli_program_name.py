from __future__ import annotations

import json
import shlex

import pytest

from tests.cli import terminal_cases as cases
from tests.cli import terminal_probe

_RAW_NAME = "\npivot\r\t\x1b[31m\u202e"
_VISIBLE_NAME = r"\x0apivot\x0d\x09\x1b[31m\u202e"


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
        probe.work,
        *commands,
        "--bad",
        executable=str(executable),
        terminal=terminal,
        extra_env={"PYTHONPATH": path} if path else None,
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
    baseline = probe.run(
        probe.work,
        "-c",
        "import sys\nimport click.shell_completion\nfrom pivot import cli\n"
        + "name, shell = sys.argv[1:]\n"
        + "complete_var = '_' + name.upper().replace('-', '_') + '_COMPLETE'\n"
        + "cls = click.shell_completion.get_completion_class(shell)\n"
        + "sys.stdout.buffer.write(cls(cli.cli, {}, name, complete_var).source().encode())\n",
        _RAW_NAME,
        shell,
        executable=probe.python,
        extra_env=env,
    )
    assert baseline.status == 0, baseline
    assert baseline.stderr == b"", baseline
    assert baseline.stdout.count(_RAW_NAME.encode()) > 0, baseline

    direct = probe.run(
        probe.work,
        executable=str(executable),
        extra_env=env | {f"_{_RAW_NAME.upper()}_COMPLETE": f"{shell}_source"},
    )
    command = probe.run(probe.work, "completion", shell, executable=str(executable), extra_env=env)

    assert direct == baseline, direct
    assert command == baseline, command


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
    env = {
        f"_{name.upper()}_COMPLETE": f"{shell}_complete",
        "COMP_WORDS": shlex.join((name, "inspect") if shell == "fish" else (name, "inspect", "")),
        "COMP_CWORD": "" if shell == "fish" else "2",
    }
    if path:
        env["PYTHONPATH"] = path

    result = probe.run(probe.work, executable=str(executable), extra_env=env)

    expected = terminal_probe.protocol_bytes(shell, (name,), "file", "literal help")
    assert result == terminal_probe.Capture(0, expected, b""), result
