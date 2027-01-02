"""What this package hears that an earlier build of it did not, for the engine: it starts a unit once
more whose record is from a build without it."""

from __future__ import annotations

from typing import Literal, TypedDict

EVERY_RECORD: Literal["every record"] = "every record"


class Ability(TypedDict):
    name: str
    """It stays the same for good, and a record has the names of what its build could do."""
    lacks: str
    """What a record without it can have missed, for the user."""
    concerns: tuple[str, ...] | Literal["every record"]
    """The words of `_ways` of which a stage has one that this can have missed something of. A stage
    that is `unknown` counts as one, without that word here."""


# An earlier build could miss a file that C code read or looked for, what a module read as it was
# imported, and what a program read after its stage. Its record doesn't say so in each case, so this
# concerns each record.
#
# Nor did one know what came with newer C libraries: `pidfd_spawn` and `pidfd_spawnp` (2.39), which
# start a program, `openat2` (2.43), and how `fts` says that it may not go into a directory (2.44).
# Programs and the C code of a stage call them, and no word says which C library there was.
#
# One that looked whether something is there, by way of a link, noted the link and not what it leads to.
ABILITIES: tuple[Ability, ...] = (
    {
        "name": "hears-c-code-and-imports",
        "lacks": "an earlier version did not hear each file that a stage uses",
        "concerns": EVERY_RECORD,
    },
    {
        "name": "hears-c-library-2.44",
        "lacks": "an earlier version missed files that a stage uses, with a C library from 2.39 on",
        "concerns": EVERY_RECORD,
    },
    {
        "name": "looks-behind-links",
        "lacks": "an earlier version did not note what a link leads to, where a stage only looked for it",
        "concerns": EVERY_RECORD,
    },
)
