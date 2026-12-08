from __future__ import annotations

import textwrap
from typing import TYPE_CHECKING, override

from pivot import cli
from tests.cli import terminal_cases as cases

if TYPE_CHECKING:
    import pathlib

    import click

    from tests.cli import terminal_probe

# Child source naming the hostile fragment (RAW) and the text a terminal shows for it (VISIBLE).
FIELD_SOURCE = f"RAW = {cases.FRAGMENT!r}\nVISIBLE = {cases.VISIBLE_FRAGMENT!r}\n"
# The one stage, p/produce, that each diagnostic probe's pipeline.py registers after its source.
_PIPELINE_SOURCE = (
    "\nimport pivot\n"
    "@pivot.stage\ndef produce() -> str:\n    return 'value'\n"
    "with pivot.Pipeline('p') as pipeline:\n    produce()\n"
)


class ProbeGroup(cli.PivotGroup):
    """An in-process group that also finds a command a test adds with ``add_command``, which
    ``PivotGroup``, loading only its own commands, does not. A child script defines the same
    class from ``terminal_probe.PROBE_GROUP``."""

    @override
    def get_command(self, ctx: click.Context, cmd_name: str) -> click.Command | None:
        return self.commands.get(cmd_name) or super().get_command(ctx, cmd_name)


def pipeline_project(probe: terminal_probe.Probe, name: str, source: str) -> pathlib.Path:
    """A new probe project whose ``pipeline.py`` runs ``FIELD_SOURCE``, then ``source``
    (dedented), then registers ``p/produce``."""
    root = probe.project(name)
    (root / "pipeline.py").write_text(FIELD_SOURCE + textwrap.dedent(source) + _PIPELINE_SOURCE)
    return root
