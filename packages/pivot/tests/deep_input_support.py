from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import click.testing

# The generic reports that a refusal of input nested too deep replaces: the CLI's report of an
# exception Pivot did not expect, the JSON-RPC server's, Python's stack error, pydantic's depth
# error and a traceback.
GENERIC_REPORTS = (
    "Unexpected",
    "Internal error",
    "maximum recursion depth exceeded",
    "Maximum serialization depth exceeded",
    "Circular reference detected (depth exceeded)",
    "Traceback",
)


def assert_no_generic_report(text: str) -> None:
    """Assert ``text`` holds none of the generic reports a deep-input refusal replaces."""
    for report in GENERIC_REPORTS:
        assert report not in text, f"Refusal carries the generic report {report!r}: {text!r}"


def assert_cli_refusal(result: click.testing.Result, refusal: str) -> None:
    """Assert a command under the CLI's error wrapper refused input nested too deep with exit 1,
    nothing on stdout and ``Error: <refusal>`` as its one stderr line. Run the command with
    ``--quiet`` where it discovers a pipeline, so no INFO line comes before the refusal."""
    assert "nested too deep" in refusal, f"Expected refusal must say nested too deep: {refusal!r}"
    assert_no_generic_report(refusal)
    assert result.exit_code == 1, f"Refusal must exit 1, got {result.exit_code}: {result.stderr!r}"
    assert result.stdout == "", f"Refusal must write nothing on stdout: {result.stdout!r}"
    assert result.stderr == f"Error: {refusal}\n", (
        f"Refusal must be one Error line: {result.stderr!r}"
    )
