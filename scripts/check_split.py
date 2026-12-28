#!/usr/bin/env python3
"""Check that the parts of a split test run all split the same list of tests.

Each ``pivot tests (n/N)`` job of the ``Tests`` workflow collects the whole suite, and pytest-split
gives it one part of the list. Together the parts hold each test once only where every job
collected the same list: one test more or less in one job moves the tests after it, which then run
in no part, or in two, while every job is green. So each job records the list it split
(``--split-record``, in ``packages/pivot/tests/conftest.py``): its part, the number of parts, the
number of tests, and a digest of their ids in order.

This prints an error that names the part, and exits 1, unless there is one record of each part 1
to N, none of an empty list, and all of one digest.

## Usage

    python scripts/check_split.py <directory that holds a directory for each record>
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys
from typing import NamedTuple


class _Record(NamedTuple):
    part: int
    parts: int
    tests: int
    digest: str


def _read(path: pathlib.Path) -> _Record | None:
    """The record at ``path``, or None where the file holds none."""
    try:
        return _Record(**json.loads(path.read_text(encoding="utf-8")))
    except (ValueError, TypeError):
        return None


def _named(records: list[_Record]) -> str:
    """The parts of ``records`` with the list they split, all the same one."""
    numbers = sorted({record.part for record in records})
    word = "part" if len(numbers) == 1 else "parts"
    tests, digest = records[0].tests, records[0].digest
    return f"{word} {', '.join(map(str, numbers))} ({tests:,} tests, digest {digest[:12]})"


def problems(records: list[_Record]) -> list[str]:
    """Why the parts of ``records`` may not hold each test once, or nothing where they do."""
    parts = max(record.parts for record in records)
    found = [
        f"part {record.part} split its list into {record.parts} parts, not {parts}"
        for record in records
        if record.parts != parts
    ]
    found += [f"part {record.part} collected no test" for record in records if not record.tests]
    left = collections.Counter(record.part for record in records)
    for part in range(1, parts + 1):
        if left[part] == 0:
            found.append(f"part {part} left no record of the list it split")
        elif left[part] > 1:
            found.append(f"part {part} left {left[part]} records")
    found += [
        f"part {part} is not one of parts 1 to {parts}" for part in left if not 1 <= part <= parts
    ]
    by_list = collections.defaultdict[str, list[_Record]](list)
    for record in records:
        by_list[record.digest].append(record)
    most, *others = sorted(by_list.values(), key=len, reverse=True)
    found += [
        f"{_named(other)} split another list of tests than {_named(most)}, so a test may have run"
        + " in no part or in two"
        for other in others
    ]
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("directory", type=pathlib.Path, help="holds <a directory>/split.json")
    args = parser.parse_args(argv)

    found = list[str]()
    records = list[_Record]()
    for path in sorted(args.directory.glob("*/split.json")):
        record = _read(path)
        if record is None:
            found.append(f"{path} holds no record of a split")
        else:
            records.append(record)
    found += problems(records) if records else ["no part left a record of the list it split"]
    for problem in found:
        print(f"::error::{problem}")
    if found:
        return 1
    print(f"Every part split the same list: {_named(records)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
