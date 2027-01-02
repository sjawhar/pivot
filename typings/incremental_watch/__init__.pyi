# What Pivot uses of packages/incremental-python/incremental_watch. The type check runs without
# that package installed (the job `typecheck`), so it reads this.
from collections.abc import Iterable
from contextlib import AbstractContextManager
from typing import TypedDict

__file__: str

class Record(TypedDict):
    files: list[str]
    links: list[str]
    itself: list[str]
    dirs: list[str]
    made_in: dict[str, list[str]]
    others_in: dict[str, list[str]]
    missed: list[str]
    unheard: list[str]
    earlier: list[str]
    earlier_variables: list[str]
    earlier_unseen: list[str]
    unreached: dict[str, list[str]]
    unreached_variables: dict[str, list[str]]
    missed_lines: list[str]
    of_project: list[str]
    named: list[str]
    began: int
    as_of: dict[str, int]
    got: dict[str, str | None]
    own_changed: list[str]
    found_in: dict[str, str | None]
    ways: str

def install(own: Iterable[str], keep: str | None = None, library: str | None = None) -> None: ...
def write_library(library: bytes, directory: str) -> str: ...
def before_stages(root: str, scratch: str) -> None: ...
def begin(
    root: str,
    scratch: str,
    files: Iterable[str] = (),
    dirs: Iterable[str] = (),
    aside: Iterable[str] = (),
) -> None: ...
def quiet() -> AbstractContextManager[None]: ...
def finish_stage(outs: Iterable[str] = ()) -> Record: ...
