"""The record of a stage in words for the user."""

from __future__ import annotations

import os
from typing import Any

from incremental_watch._places import COMPILED
from incremental_watch._stage import Record

NOT_WATCHED_YET = (
    "this stage was not watched yet: what it uses and does not declare is known after its next run"
)
OF_PROGRAMS = (
    "it started {}; a variable that one of these takes, and that neither its command nor a file of "
    "the project that it read asks for by its name, is not compared"
)


_EARLIER = "a stage before it in the same process used this, and a module can have kept it"
UNREACHED = (
    "only the import of {} used this, and the stage's own code gets at nothing there; what the "
    "import set elsewhere by it, such as a random seed, nobody knows: {}"
)


def explain(record: Record | None) -> list[str]:
    """What a stage used and does not declare, one line for each, with what declares it. None is
    the record of a stage that ran before stages were watched. A record that the host kept in
    another form, or that an older version made, says what it has."""
    if record is None:
        return [NOT_WATCHED_YET]
    record = _in_full(record)
    earlier, unreached = set(record["earlier"]), dict(record["unreached"])
    unreached_variables = dict(record["unreached_variables"])
    lines = list[str]()
    for path in record["files"]:
        if path not in {*record["hollow"], *unreached}:  # nobody declares what is not there
            lines.append(_find(path, "it read", f"pipeline.input({path!r})", earlier))
    for path in record["left"]:
        lines.append(f"{path}: it read and changed this file; another change of it runs the stage")
    for path in [path for path in record["dirs"] if path not in unreached]:
        lines.append(_find(path, "it listed", f"pipeline.input({path!r})", earlier))
    for path in record["others_in"]:
        lines.append(
            f"{path}: it made and listed this directory; another name in it runs the stage"
        )
    for path in _without_forms([path for path in record["links"] if path not in unreached]):
        lines.append(_find(path, "it looked whether this is there", None, earlier))
    for name in [name for name in record["of_project"] if name not in unreached_variables]:
        is_earlier = name in record["earlier_variables"]
        how = _EARLIER if is_earlier else "it asked for its value"
        lines.append(f"the variable {name}: {how}; make it a parameter")
    if names := [name for name in record["named"] if name not in record["of_project"]]:
        lines.append(f"the variables {', '.join(names)}: a command or script that ran names them")
    for name in record["earlier_searched"]:
        lines.append(f"where the program {name} is: {_EARLIER}")
    by_modules = dict[tuple[str, ...], list[str]]()
    for what, modules in [*unreached_variables.items(), *unreached.items()]:
        by_modules.setdefault(tuple(modules), []).append(what)
    for modules, used in by_modules.items():
        lines.append(UNREACHED.format(", ".join(modules), ", ".join(_without_forms(used))))
    lines += [*record["missed"], *record["unheard"]]
    if names := sorted({os.path.basename(path) for path in record["programs"]}):
        lines.append(OF_PROGRAMS.format(", ".join(names)))
    return lines


def _without_forms(links: list[str]) -> list[str]:
    """A module that is not there was looked for as `x`, `x.py`, `x.so` and more. Two say it."""
    forms = {f"{path}{form}" for path in links for form in (*COMPILED, ".pyc")}
    return [path for path in links if path not in forms]


def _in_full(record: Record) -> Record:
    full: Any = {key: [] for key in Record.__annotations__} | dict(record)
    return full


def _find(path: str, how: str, declares: str | None, earlier: set[str]) -> str:
    if path in earlier:
        how = _EARLIER
    is_outside = path.startswith("/")
    if declares is None or is_outside:
        return f"{path}: {how}"
    return f"{path}: {how}; {declares} declares it"
