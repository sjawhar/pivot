from typing import override

import click

from pivot import cli


class ProbeGroup(cli.PivotGroup):
    """An in-process group that also finds a command a test adds with ``add_command``, which
    ``PivotGroup``, loading only its own commands, does not. A child script defines the same
    class from ``terminal_probe.PROBE_GROUP``."""

    @override
    def get_command(self, ctx: click.Context, cmd_name: str) -> click.Command | None:
        return self.commands.get(cmd_name) or super().get_command(ctx, cmd_name)
