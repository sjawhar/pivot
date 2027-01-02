import collections
import os
import sys
from collections.abc import Iterable, Mapping, Sequence
from typing import NamedTuple, TextIO

import click

from pivot import display, exceptions, gc_guard, types
from pivot.types import ArtifactIdentity, StageExplanation, identity_key

# ANSI color codes
_COLORS = {
    "reset": "\033[0m",
    "bold": "\033[1m",
    "dim": "\033[2m",
    "green": "\033[32m",
    "yellow": "\033[33m",
    "red": "\033[31m",
    "cyan": "\033[36m",
}


def _supports_color(stream: TextIO) -> bool:
    """Check if terminal supports color output."""
    if not hasattr(stream, "isatty"):
        return False
    if not stream.isatty():
        return False
    # Check for NO_COLOR environment variable
    return not os.environ.get("NO_COLOR")


def _format_change_value(value: object, *, key: object, stage_name: str) -> str:
    """Format one change value for terminal display, refusing values too deep for ``str()``."""
    try:
        with gc_guard.pause_gc():
            text = str(value)
    except RecursionError:
        raise exceptions.PivotError(
            f"Parameter '{key}' of stage '{stage_name}' is nested too deep to display"
        ) from None
    return display.escape_control(text)


class ExplainRowKind(NamedTuple):
    """How ``Console.explain_row`` shows a row that is no stage's explanation: its status label
    and color, the words ``Console.explain_summary`` counts such rows with, and the label of a
    row of this kind whose outcome is ``waits``, where that differs from its label."""

    label: str
    color: str
    counted: str
    waits_label: str | None = None


class ExplainRow(NamedTuple):
    """A row ``--explain`` shows that is no stage's explanation: a mapped stage
    (``Pipeline.map``) or an instance of one, with its kind and its reason, and, for a mapped
    stage the dry run shows, the outcome ``stage_decisions`` names it and the stages it waits on
    (``cli.status.explain_rows``)."""

    kind: ExplainRowKind
    name: str
    reason: str
    outcome: types.DecisionOutcome | None = None
    waits_on: tuple[str, ...] = ()


# So many reasons are named once for all stages
_REASONS_SHOWN = 5


def not_known_lines(unknown: Iterable[Sequence[str]], kept: str) -> list[str]:
    """Lines that say for how many stages it is not known whether something else they used
    changed, and each reason once with the number of its stages, the most common ones first.
    ``unknown`` has the reasons of each such stage (``StageExplanation``), and ``kept`` the word
    for these stages. None where there is no such stage."""
    stages = list(unknown)
    if not stages:
        return []
    counts = collections.Counter(reason for reasons in stages for reason in dict.fromkeys(reasons))
    of, they = ("stage", "it") if len(stages) == 1 else ("stages", "they")
    lines = [
        f"  For {len(stages)} {kept} {of} it is not known whether something else {they} used changed:"
    ]
    lines += [
        f"    {count}: {display.safe_line(reason)}"
        for reason, count in counts.most_common(_REASONS_SHOWN)
    ]
    if len(counts) > _REASONS_SHOWN:
        rest = len(counts) - _REASONS_SHOWN
        lines.append(f"    {rest} more reasons: `pivot status --explain` has those of each stage")
    return lines


class Console:
    """Plain-text CLI output for run summaries and stage explanations, with optional color."""

    stream: TextIO
    use_color: bool

    def __init__(self, stream: TextIO | None = None, color: bool | None = None) -> None:
        """Initialize console.

        Args:
            stream: Output stream (default: sys.stderr)
            color: Force color on/off (default: auto-detect)
        """
        self.stream = stream or sys.stderr
        self.use_color = color if color is not None else _supports_color(self.stream)

    def _color(self, text: str, *codes: str) -> str:
        """Apply color codes to text."""
        if not self.use_color:
            return text
        prefix = "".join(_COLORS.get(c, "") for c in codes)
        return f"{prefix}{text}{_COLORS['reset']}"

    def _echo(self, message: str) -> None:
        """Output message to the console stream."""
        click.echo(message, file=self.stream, color=self.use_color)

    def summary(
        self,
        ran: int,
        cached: int,
        blocked: int,
        cancelled: int,
        failed: int,
        total_duration: float,
    ) -> None:
        """Print execution summary."""
        self._echo("")  # blank line

        ran_text = self._color(str(ran), "green") if ran > 0 else str(ran)
        cached_text = self._color(str(cached), "yellow") if cached > 0 else str(cached)
        blocked_text = self._color(str(blocked), "red") if blocked > 0 else str(blocked)
        cancelled_text = self._color(str(cancelled), "yellow") if cancelled > 0 else str(cancelled)
        failed_text = self._color(str(failed), "red", "bold") if failed > 0 else str(failed)

        parts = [f"{ran_text} ran", f"{cached_text} cached", f"{blocked_text} blocked"]
        if cancelled > 0:
            parts.append(f"{cancelled_text} cancelled")
        parts.append(f"{failed_text} failed")
        summary = "Summary: " + ", ".join(parts)
        duration = self._color(f"[{total_duration:.2f}s total]", "dim")

        self._echo(f"{summary} {duration}")

    def failed_stages(self, failed_names: list[str]) -> None:
        """Print list of failed stage names after summary."""
        if not failed_names:
            return
        header = self._color("Failed stages:", "red", "bold")
        self._echo(header)
        for name in failed_names:
            self._echo(f"  {self._color(display.escape_control(name), 'red')}")

    def _print_changes(
        self,
        header: str,
        changes: Sequence[Mapping[str, object]],
        key_field: str,
        old_field: str,
        new_field: str,
        *,
        stage_name: str,
        same_values: str | None = None,
    ) -> None:
        """Print a list of changes with consistent formatting. ``same_values`` is printed, with
        the value, in place of the two values of a modified change whose values are equal."""
        if not changes:
            return

        self._echo(f"\n  {self._color(header, 'cyan')}")

        for change in changes:
            key = change[key_field]
            if isinstance(key, ArtifactIdentity):
                key = identity_key(key)
            change_type = change["change_type"]
            old_val = change[old_field]
            new_val = change[new_field]

            self._echo(f"    {display.escape_control(str(key))}")

            if change_type == "modified" and same_values is not None and old_val == new_val:
                same = _format_change_value(new_val, key=key, stage_name=stage_name)
                self._echo(f"      {self._color(same_values, 'yellow')} {same}")
            elif change_type == "modified":
                old_text = (
                    _format_change_value(old_val, key=key, stage_name=stage_name)
                    if old_val is not None
                    else "N/A"
                )
                new_text = (
                    _format_change_value(new_val, key=key, stage_name=stage_name)
                    if new_val is not None
                    else "N/A"
                )
                self._echo(f"      Old: {self._color(old_text, 'red')}")
                self._echo(f"      New: {self._color(new_text, 'green')}")
            elif change_type == "added":
                added = _format_change_value(new_val, key=key, stage_name=stage_name)
                self._echo(f"      {self._color('(added)', 'green')} {added}")
            else:
                removed = _format_change_value(old_val, key=key, stage_name=stage_name)
                self._echo(f"      {self._color('(removed)', 'red')} {removed}")

    def explain_stage(self, explanation: StageExplanation) -> None:
        """Print the decision's outcome, run key, reason and input differences."""
        name = explanation["stage_name"]
        will_run = explanation["will_run"]
        is_forced = explanation["is_forced"]
        reason = explanation["reason"]

        self._echo(f"\nStage: {self._color(display.escape_control(name), 'bold')}")

        outcome = explanation["outcome"] if "outcome" in explanation else None
        if outcome == "cannot_run":
            status_label = "WILL FAIL"
        elif outcome == "waits":
            status_label = "WAITS"
        elif outcome == "restore":
            status_label = "RESTORE"
        elif outcome == "run_cache":
            tier = "remote" if types.is_remote_hit(explanation) else "local"
            status_label = f"RESTORE ({tier} run cache)"
        elif will_run:
            status_label = "WILL RUN (forced)" if is_forced else "WILL RUN"
        else:
            status_label = "SKIP"
        status_text = self._color(status_label, "green" if will_run else "yellow", "bold")
        self._echo(f"  Status: {status_text}")
        if "run_key" in explanation and explanation["run_key"] is not None:
            self._echo(f"  Run key: {display.escape_control(explanation['run_key'])}")

        if reason:
            self._echo(f"  Reason: {display.terminal_message(reason)}")
        if "excused" in explanation:
            for line in display.noted_lines([explanation["excused"]]):
                self._echo(line)
        if "uncounted" in explanation:
            at_import = "Used at import, and a change of it does not run the stage:"
            for line in display.noted_lines([explanation["uncounted"]], heading=at_import):
                self._echo(line)

        self._print_changes(
            "Code Changes:",
            explanation["code_changes"],
            "key",
            "old_hash",
            "new_hash",
            stage_name=name,
        )
        self._print_changes(
            "Param Changes:",
            explanation["param_changes"],
            "key",
            "old_value",
            "new_value",
            stage_name=name,
        )
        # A file dependency whose bytes are the same and whose executable bit changed is modified
        # with two equal hashes (``lock_record.changes``), as the RPC's ``DepChange`` keeps them
        self._print_changes(
            "Dependency Changes:",
            explanation["dep_changes"],
            "identity",
            "old_hash",
            "new_hash",
            same_values="(executable bit changed)",
            stage_name=name,
        )

    def explain_row(self, row: ExplainRow) -> None:
        """Print ``row``: its name, its status label in its kind's color, and its reason. The
        label is its kind's ``waits_label`` where it has one and the row's outcome is ``waits``,
        else its kind's ``label``."""
        self._echo(f"\nStage: {self._color(display.escape_control(row.name), 'bold')}")
        label = row.kind.label
        if row.outcome == "waits" and row.kind.waits_label is not None:
            label = row.kind.waits_label
        self._echo(f"  Status: {self._color(label, row.kind.color)}")
        self._echo(f"  Reason: {display.terminal_message(row.reason)}")

    def explain_summary(
        self, will_run: int, unchanged: int, unknown: int, counts: Mapping[ExplainRowKind, int]
    ) -> None:
        """Print summary after explain output: the stages that will run, those unchanged, those of
        which that is not known, where there are any, then the count of the rows of each kind of
        ``counts``, in its order."""
        self._echo("")
        run_text = self._color(str(will_run), "green") if will_run > 0 else str(will_run)
        unchanged_text = self._color(str(unchanged), "yellow") if unchanged > 0 else str(unchanged)
        summary = f"Summary: {run_text} will run, {unchanged_text} unchanged"
        if unknown > 0:
            summary += f", {self._color(str(unknown), 'yellow')} not known"
        for kind, count in counts.items():
            summary += f", {self._color(str(count), kind.color)} {kind.counted}"
        self._echo(summary)
