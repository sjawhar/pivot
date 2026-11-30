#!/usr/bin/env python3
"""Decide whether the Release workflow releases the commit whose ``Tests`` run passed.

The Release job runs the copy of this script in its workflow's own commit, at a checkout of the
tested commit, before semantic-release tags it. It fetches ``main`` and the tags from ``origin``,
writes ``release=true`` or ``release=false`` to ``$GITHUB_OUTPUT`` and exits 0. A ``false``
comes with a notice that names the reason:

- A ``v*`` tag already contains the commit. ``Tests`` runs finish out of order, and a re-run of
  an old one starts a Release too; semantic-release would tag the commit with a version below
  the release that contains it.
- ``.github/known-regressions`` holds releases: main has no copy, main's copy records a
  regression, or main changed the file after the commit. A commit tested before a line was
  added, or before one was removed, waits, even when the removal restored its copy byte for
  byte: it does not contain the fix.
- Main changed ``.github/workflows`` after the commit. GitHub refuses a ``GITHUB_TOKEN`` push of
  a tag whose commit carries workflow files that no branch carries.

A held commit is in the release of the first commit tested after the change that held it.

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
_WORKFLOWS = ".github/workflows"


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


def _changes_after(commit: str, path: str) -> list[str]:
    """The commits of main after ``commit`` that change ``path``, newest first."""
    return _git("log", "--format=%h", f"{commit}..{_HEAD}", "--", path).split()


def reason_not_to_release(commit: str) -> str | None:
    """Why ``commit`` must not release now, or None when it may."""
    _git("fetch", "--quiet", "--tags", "origin", f"+refs/heads/main:{_HEAD}")
    tags = _git("tag", "--contains", commit, "--list", "v*", "--sort=v:refname").split()
    if tags:
        return f"{commit} is already released: {tags[0]} contains it"
    if not _git("ls-tree", "--name-only", _HEAD, "--", _REGRESSIONS).strip():
        return (
            f"main has no {_REGRESSIONS}, so whether main records a regression is unknown; "
            "nothing releases until main has the file"
        )
    if _recorded(_git("show", f"{_HEAD}:{_REGRESSIONS}")):
        return (
            f"main's {_REGRESSIONS} records a regression, so nothing releases; the release of "
            f"the commit that deletes the line contains {commit}"
        )
    if changes := _changes_after(commit, _REGRESSIONS):
        return (
            f"{commit} was tested before main changed {_REGRESSIONS} in {changes[0]}; the "
            "release of a commit tested after that change contains it"
        )
    if changes := _changes_after(commit, _WORKFLOWS):
        return (
            f"{commit} was tested before main changed {_WORKFLOWS} in {changes[0]}, and GitHub "
            "refuses a GITHUB_TOKEN tag push for a commit whose workflow files no branch "
            "carries; the release of a commit tested after that change contains it"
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
