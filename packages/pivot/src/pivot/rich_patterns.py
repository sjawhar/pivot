r"""Linear forms of two patterns Rich searches every text it prints with, put in Rich's place.

rich 14.2.0 searches with two module patterns whose time grows with the square of a long run:

- ``rich.markup.RE_TAGS`` finds each markup tag with the run of backslashes that escapes it.
  ``rich.markup.render`` parses markup strings with it (``Text.from_markup``).
- ``rich.text._re_whitespace`` (``\s+$``) finds the whitespace that ends a line.
  ``Text.rstrip_end`` searches with it, and ``Text.wrap`` calls that on every line it does not
  fold: every line of the TUI's log and every console line printed with ``soft_wrap=True``.

A search tries a match at every character of a run of backslashes that no tag follows, or of
whitespace that does not end the line, and each try reads to the run's end before it fails, so
the time grows with the square of the run's length: with rich 14.2.0's patterns, 20,000
backslashes take about 1.3 s to parse and 20,000 spaces before an ``x`` about 1.6 s to search.
A match that starts inside a run also matches from the run's first character, which the search
reaches first, so every match starts where its run starts. Each linear form adds a look-behind
that tries a run only at its start, and finds the same matches.

Rich reads both names at call time, so importing this module puts the linear forms in place for
the console sinks and the TUI's log alike. ``display.rich_text`` imports it to build literal
``Text``; ``display.escape_markup`` imports it to escape markup for older pivot-tui releases.
A pattern is replaced only while Rich holds it under rich 14.2.0's name and it equals that pattern,
its flags included: a Rich release that changed, renamed or dropped one keeps what it has, and
this module still imports.
"""

from __future__ import annotations

import re

import rich.markup
import rich.text

# rich 14.2.0's patterns, compiled as its source compiles them: a compiled pattern equals one of
# these exactly when its text and its flags are the same
RICH_TAGS = re.compile(r"((\\*)\[([a-z#/@][^[]*?)])", re.VERBOSE)
RICH_TRAILING_WHITESPACE = re.compile(r"\s+$")

LINEAR_TAGS = re.compile(r"((?<!\\)(\\*)\[([a-z#/@][^[]*?)])", re.VERBOSE)
LINEAR_TRAILING_WHITESPACE = re.compile(r"(?<!\s)\s+$")

if getattr(rich.markup, "RE_TAGS", None) == RICH_TAGS:
    rich.markup.RE_TAGS = LINEAR_TAGS

if getattr(rich.text, "_re_whitespace", None) == RICH_TRAILING_WHITESPACE:
    rich.text._re_whitespace = LINEAR_TRAILING_WHITESPACE  # pyright: ignore[reportPrivateUsage] - Rich has no public name for its line-end pattern


def escape(markup: str) -> str:
    """``markup`` escaped for Rich's markup parse, as ``rich.markup.escape`` escapes it.

    While Rich's tag pattern is ``LINEAR_TAGS``, the escape searches with it, in time linear in
    the text's length. Its text is that of ``rich.markup.escape`` as rich 13.5.0 to 15.0.0 hold
    it; pivot requires rich 13.5.0 or later, whose escape adds a backslash after a single trailing
    backslash. When Rich's tag pattern is not rich 14.2.0's, so this module left it in place, the
    escape is Rich's own: ``rich.markup.escape`` of that release.
    """
    # Read with getattr, as the replacement above reads it: a Rich that renamed or dropped
    # ``RE_TAGS`` gets its own escape too, not an AttributeError.
    if getattr(rich.markup, "RE_TAGS", None) is not LINEAR_TAGS:
        return rich.markup.escape(markup)
    # Each backslash before a tag doubled, then one more that escapes the tag.
    escaped = LINEAR_TAGS.sub(r"\2\2\\[\3]", markup)
    if escaped.endswith("\\") and not escaped.endswith("\\\\"):
        return escaped + "\\"
    return escaped


def literal_text(text: str, style: str = "") -> rich.text.Text:
    """Build literal Rich text with this module's linear patterns installed."""
    return rich.text.Text(text, style=style)
