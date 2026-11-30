#!/usr/bin/env python3
"""Decide whether the Release workflow releases the commit whose ``Tests`` run passed.

The Release job runs this at a checkout of that commit, before semantic-release tags it. It
fetches ``main`` and the tags from ``origin``, writes ``release=true`` or ``release=false`` to
``$GITHUB_OUTPUT`` and exits 0. A ``false`` comes with a notice that names the reason:

- A ``v*`` tag already contains the commit. ``Tests`` runs finish out of order, and a re-run of
  an old one starts a Release too; semantic-release would tag the commit with a version below
  the release that contains it.
- ``.github/known-regressions`` holds releases: main's copy records a regression, or the
  commit's copy differs from main's. A commit tested before a line was added, or before one was
  removed, waits; the release of the commit that clears the hold contains it.

## Usage

    python scripts/release_gate.py <commit>
"""

from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys

_HEAD = "refs/remotes/origin/main"
_REGRESSIONS = ".github/known-regressions"


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, stdout=subprocess.PIPE, text=True).stdout


def _recorded(regressions: str) -> list[str]:
    """The regressions a ``.github/known-regressions`` text records: its lines that are neither
    blank nor ``#`` comments, as the known-regressions job of the Tests workflow reads them."""
    return [
        line
        for line in regressions.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def reason_not_to_release(commit: str) -> str | None:
    """Why ``commit`` must not release now, or None when it may."""
    _git("fetch", "--quiet", "--tags", "origin", f"+refs/heads/main:{_HEAD}")
    tags = _git("tag", "--contains", commit, "--list", "v*", "--sort=v:refname").split()
    if tags:
        return f"{commit} is already released: {tags[0]} contains it"
    head = _git("show", f"{_HEAD}:{_REGRESSIONS}")
    if _recorded(head):
        return (
            f"main's {_REGRESSIONS} records a regression, so nothing releases; the release of "
            f"the commit that deletes the line contains {commit}"
        )
    if _git("show", f"{commit}:{_REGRESSIONS}") != head:
        return (
            f"{commit} was tested with a {_REGRESSIONS} that differs from main's; the release "
            "of a commit tested with main's copy contains it"
        )
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("commit", help="the commit whose Tests run passed")
    args = parser.parse_args(argv)

    reason = reason_not_to_release(args.commit)
    print(f"{args.commit} releases" if reason is None else f"::notice::{reason}")
    if output := os.environ.get("GITHUB_OUTPUT"):
        with pathlib.Path(output).open("a", encoding="utf-8") as file:
            file.write(f"release={'true' if reason is None else 'false'}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
