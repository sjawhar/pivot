r"""Linear forms of two patterns Rich searches every text it prints with, put in Rich's place.

rich 14.2.0 searches with two module patterns whose time grows with the square of a long run:

- ``rich.markup.RE_TAGS`` finds each markup tag with the run of backslashes that escapes it.
  ``rich.markup.render`` parses every markup string with it: each console print and each line
  the TUI's log writes (``Text.from_markup``).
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
the console sinks and the TUI's log alike; ``display.escape_markup``, which every stage text
passes before Pivot hands it to Rich, imports it. A pattern is replaced only while it is rich
14.2.0's: a Rich release that changed one keeps its own.
"""

from __future__ import annotations

import re

import rich.markup
import rich.text

# rich 14.2.0's patterns, and the flags its source compiles them with
RICH_TAGS = r"((\\*)\[([a-z#/@][^[]*?)])"
RICH_TAGS_FLAGS = re.compile(RICH_TAGS, re.VERBOSE).flags
RICH_TRAILING_WHITESPACE = r"\s+$"
RICH_TRAILING_WHITESPACE_FLAGS = re.compile(RICH_TRAILING_WHITESPACE).flags

LINEAR_TAGS = re.compile(r"((?<!\\)(\\*)\[([a-z#/@][^[]*?)])", re.VERBOSE)
LINEAR_TRAILING_WHITESPACE = re.compile(r"(?<!\s)\s+$")

if rich.markup.RE_TAGS.pattern == RICH_TAGS and rich.markup.RE_TAGS.flags == RICH_TAGS_FLAGS:
    rich.markup.RE_TAGS = LINEAR_TAGS

_rich_whitespace = rich.text._re_whitespace  # pyright: ignore[reportPrivateUsage] - Rich has no public name for its line-end pattern
if (
    _rich_whitespace.pattern == RICH_TRAILING_WHITESPACE
    and _rich_whitespace.flags == RICH_TRAILING_WHITESPACE_FLAGS
):
    rich.text._re_whitespace = LINEAR_TRAILING_WHITESPACE  # pyright: ignore[reportPrivateUsage] - Rich has no public name for its line-end pattern
