"""Where a module comes from, as a Pivot worker imports it by name.

A leaf: it imports nothing from pivot and only modules a loky worker has loaded before its
`sys.path` is set, so `loaded_source` can load it by its file in a new interpreter started as a
worker starts (`report_worker_origins`) without changing what that interpreter's startup left.

An origin is a tuple: `("file", <resolved path>)`, `("namespace", <resolved directories>...)`,
`("built-in",)`, `("frozen",)`, `("no file",)`, `("unknown", <why>)` where a finder or the
import of the module's package raised, `("unmodelled", <why>)` where an interpreter Pivot starts
ran a module whose loader reads what Pivot cannot measure, or `("unanswered", <why>)` where that
interpreter's import of the module's package gave no answer (`report_worker_origins`).
"""

from __future__ import annotations

import ast
import contextlib
import errno
import importlib.machinery
import io
import os
import select
import signal
import site
import sys
import time
import types
from typing import TYPE_CHECKING, NamedTuple, cast

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence
    from typing import Any

    from pivot import restored_load, restored_records

    type PathFinder = Callable[[str, list[str]], importlib.machinery.ModuleSpec | None]
    type MetaFinder = Callable[
        [object, str, list[str] | None], importlib.machinery.ModuleSpec | None
    ]
    # The directories a package found with a spec is searched in for its submodules.
    type PackagePath = Callable[[str, importlib.machinery.ModuleSpec], Sequence[str] | None]

type Origin = tuple[str, ...]

NO_FILE: Origin = ("no file",)

# The first input field of an interpreter that imports every package in itself
# (`report_worker_origins`).
HERE = "here"
# How long each package's import may run in a process of its own (`deadline_fields`).
GROUP_S = 30.0

_BUILTIN_OR_FROZEN = ("built-in", "frozen")
# How long before Pivot ends the confirming interpreter its report is due: time to write it.
_REPORT_MARGIN_S = 10.0
# The most a read of a pipe takes at once: what a pipe holds by default.
_CHUNK = 65536
# How often a package's import process is checked for its end where its report pipe stays open
# (a process that import forked holds it).
_EXIT_POLL_S = 0.05


def of_module(
    module: types.ModuleType, *, realpath: Callable[[str], str] = os.path.realpath
) -> Origin:
    """The loaded module's file or namespace directories, resolved where the caller reads."""
    file = file_of_module(module)
    if file is not None:
        return ("file", realpath(file))
    spec = held_attribute(module, "__spec__")
    if isinstance(spec, importlib.machinery.ModuleSpec) and (
        (origin := _built_in_or_frozen(spec)) is not None
    ):
        return origin
    path = held_attribute(module, "__path__")
    if path is not None:
        return _namespace(cast("Iterable[str]", path), realpath)
    return NO_FILE


def file_of_module(module: types.ModuleType) -> str | None:
    """The file a loaded module comes from as its import located it, not resolved: its spec's
    location, else its `__file__`; None for a built-in or frozen module and for one with neither.
    `of_module` resolves it into a `("file", ...)` origin."""
    spec = held_attribute(module, "__spec__")
    if isinstance(spec, importlib.machinery.ModuleSpec):
        if _built_in_or_frozen(spec) is not None:
            return None
        if (file := file_of_spec(spec)) is not None:
            return file
    filename = held_attribute(module, "__file__")
    return filename if isinstance(filename, str) else None


def held_attribute(module: types.ModuleType, name: str) -> object:
    """The attribute `name` of the module, None where it has none. A module `LazyLoader`
    deferred is read through the module's class, so its body does not run where Pivot reads it;
    any other module as a read in its program would be, whose `__getattr__` can serve it."""
    util = sys.modules.get("importlib.util")
    if util is not None and type(module) is vars(util).get("_LazyModule"):
        try:
            return object.__getattribute__(module, name)
        except AttributeError:
            return None
    return getattr(module, name, None)


def of_spec(
    spec: importlib.machinery.ModuleSpec, *, realpath: Callable[[str], str] = os.path.realpath
) -> Origin:
    """The origin of a module an import would load from `spec`, each path resolved by
    `realpath` (where a caller reads the workspace)."""
    file = file_of_spec(spec)
    if file is not None:
        return ("file", realpath(file))
    if (origin := _built_in_or_frozen(spec)) is not None:
        return origin
    if spec.submodule_search_locations is not None:
        return _namespace(spec.submodule_search_locations, realpath)
    return NO_FILE


def file_of_spec(spec: importlib.machinery.ModuleSpec) -> str | None:
    """The file an import would load a module from with `spec`, as the finder located it, not
    resolved: its origin when it has a location; else None. `of_spec` resolves it into a
    `("file", ...)` origin."""
    return spec.origin if spec.has_location and isinstance(spec.origin, str) else None


def _built_in_or_frozen(spec: importlib.machinery.ModuleSpec) -> Origin | None:
    """The origin of a built-in or frozen module's `spec`, one with no location whose origin is
    `built-in` or `frozen`: `("built-in",)` or `("frozen",)`; None for any other spec."""
    if not spec.has_location and spec.origin in _BUILTIN_OR_FROZEN:
        return (spec.origin,)
    return None


def describe(origin: Origin) -> str:
    """An origin in an error message."""
    match origin:
        case ("file", path):
            return path
        case ("namespace", *directories):
            return f"a namespace package in {', '.join(directories) or 'no directory'}"
        case ("built-in",):
            return "a built-in module"
        case ("frozen",):
            return "a frozen module"
        case ("unknown", why):
            return f"unknown (a finder raised {why})"
        case _:
            return "a module with no file"


def ask_finder(
    finder: object, fullname: str, search: list[str] | None
) -> importlib.machinery.ModuleSpec | None:
    """What `finder`, a finder of `sys.meta_path`, answers for `fullname`, searching a package's
    directories `search`, as an import asks it (`find_spec`); None for a finder with none."""
    find = getattr(finder, "find_spec", None)
    if find is None:
        return None
    return cast("importlib.machinery.ModuleSpec | None", find(fullname, search))


def recomputed(spec: importlib.machinery.ModuleSpec) -> bool:
    """Whether `spec`'s search locations are the import system's own `_NamespacePath`, which a
    namespace package's spec from `PathFinder` holds: reading it computes the portions again
    once `importlib.invalidate_caches` ran or the parent's search path changed, and looks the
    parent up in `sys.modules`. Typed as a list, and every other spec holds one (or a tuple, or
    None)."""
    return not isinstance(cast("object", spec.submodule_search_locations), list | tuple | None)


def spec_path(name: str, spec: importlib.machinery.ModuleSpec) -> Sequence[str] | None:
    """The directories package `name`, found with `spec`, holds before its `__init__` runs: its
    spec's, which is all a lookup that imports nothing knows of it. An `__init__` can add others
    (`pkgutil.extend_path`), which a worker's import of the package searches too."""
    del name
    return spec.submodule_search_locations


def listed_path(module: object) -> list[str] | None:
    """A package's stored list of search locations, never a lazily recomputed namespace path."""
    path: object = getattr(module, "__path__", None)
    if isinstance(path, list | tuple):
        return list(cast("list[str] | tuple[str, ...]", path))
    return None


def loaded_path(name: str, spec: importlib.machinery.ModuleSpec) -> Sequence[str] | None:
    """The `__path__` of package `name`, found with `spec`, where this process imported that
    package from the same file as a worker imports it, its `__init__` run (`report_worker_origins`):
    a list that `__init__` left, which can hold directories its spec does not; else the spec's
    directories (`spec_path`)."""
    module = sys.modules.get(name)
    loaded = listed_path(module)
    if (
        isinstance(module, types.ModuleType)
        and loaded is not None
        and (file := file_of_spec(spec)) is not None
        and file_of_module(module) == file
    ):
        return loaded
    return spec_path(name, spec)


def find_spec(
    name: str,
    path: Sequence[str],
    *,
    path_finder: PathFinder,
    ask: MetaFinder = ask_finder,
    package_path: PackagePath = spec_path,
    seen: Callable[[tuple[object, ...]], None] | None = None,
) -> importlib.machinery.ModuleSpec | None:
    """The spec an import of `name` finds, with `path` as `sys.path`, without importing it:
    built-in and frozen modules first (no file shadows them), then each finder of
    `sys.meta_path` in order, the filesystem finder asked as `path_finder` (the shared overlay's
    `restored_load.Overlay.path_spec`) searching `path`, each other finder as `ask`
    (`ask_finder`, or one that reads the workspace where a caller does). A submodule is searched
    in its package's `__path__` as `package_path` gives it: the spec's directories
    (`spec_path`), where nothing imported the package as a worker does, else the path that
    import left (`loaded_path`). `seen` is given `sys.meta_path` each time a step reads it
    (`find_one`)."""
    search: Sequence[str] | None = None
    spec: importlib.machinery.ModuleSpec | None = None
    parts = name.split(".")
    for index in range(len(parts)):
        package = ".".join(parts[: index + 1])
        spec = find_one(package, search, path, path_finder, ask, seen=seen)
        if spec is None:
            return None
        search = package_path(package, spec)
        if search is None and index + 1 < len(parts):
            return None
    return spec


def find_one(
    fullname: str,
    search: Sequence[str] | None,
    path: Sequence[str],
    path_finder: PathFinder,
    ask: MetaFinder,
    *,
    seen: Callable[[tuple[object, ...]], None] | None = None,
) -> importlib.machinery.ModuleSpec | None:
    """The spec of `fullname` one step of `find_spec` finds, searching `search` (a package's
    directories) or, for a top-level name, `path`: a built-in or frozen module first, then each
    finder of `sys.meta_path` in order, the filesystem finder asked as `path_finder`, each other
    as `ask`. `seen` is given the finders as the step reads them."""
    if search is None:
        if fullname in sys.builtin_module_names:
            return importlib.machinery.BuiltinImporter.find_spec(fullname)
        frozen = importlib.machinery.FrozenImporter.find_spec(fullname)
        if frozen is not None:
            return frozen
    finders = tuple(sys.meta_path)
    if seen is not None:
        seen(finders)
    for finder in finders:
        if isinstance(finder, type) and issubclass(
            finder, (importlib.machinery.BuiltinImporter, importlib.machinery.FrozenImporter)
        ):
            continue
        # Discovery's recorder only asks the finders after it (`discovery._RecordingFinder`).
        if type(finder).__module__ == "pivot.discovery":
            continue
        if finder is importlib.machinery.PathFinder:
            spec = path_finder(fullname, list(path if search is None else search))
        else:
            spec = ask(finder, fullname, None if search is None else list(search))
        if spec is not None:
            return spec
    return None


def _namespace(
    directories: Iterable[str], realpath: Callable[[str], str] = os.path.realpath
) -> Origin:
    return ("namespace", *sorted(realpath(directory) for directory in directories))


def deadline_fields(timeout_s: float) -> list[str]:
    """The input fields that bound the confirming interpreter's imports, which Pivot ends
    `timeout_s` after it starts it: the time its report is due (`time.monotonic`, which every
    process of this system reads alike), `_REPORT_MARGIN_S` before that end, however long its
    startup took; then how long each package's import may run (`GROUP_S`)."""
    return [repr(time.monotonic() + timeout_s - _REPORT_MARGIN_S), repr(GROUP_S)]


def environment_fields(environ: Mapping[str, str]) -> list[str]:
    """The input fields of `environ`, the environment Pivot starts the confirming interpreter
    in, which that interpreter starts each new interpreter in (`report_worker_origins`): their
    count, then each as `name=value`."""
    return [str(len(environ)), *(f"{name}={value}" for name, value in environ.items())]


def report_worker_origins(
    report_fd: int,
    restored: types.ModuleType,
    records: types.ModuleType,
    walk: types.ModuleType,
    archive: types.ModuleType,
    worker_imports: Sequence[str] = (),
) -> None:
    """Write to file descriptor `report_fd` the origin of each module named on stdin, in an
    interpreter started as a Pivot worker starts, once given the worker's `sys.path` (also on
    stdin) as loky's `prepare()` gives it: the loaded module's origin when startup already
    imported it (by `site`, a `sitecustomize` or a `.pth` import line, or loky's own imports), read
    without running a deferred module's body, else the origin of the spec an import would find
    (`find_spec`), or None when nothing would; and whether startup imported it, which no file the
    worker's `sys.path` reaches can then shadow. The module itself is not imported, but the
    package holding it is, as a worker's import of the module imports it first, and each module
    whose load `LazyLoader` deferred is then run (`restored_load.Overlay.run_deferred`): its
    `__init__` can extend its `__path__` (`pkgutil.extend_path`), and the module is searched in
    the path it left (`loaded_path`).

    Each package is imported from the state startup left, in a process of its own (`_apart`), so
    one package's import does not change another's answer. A package whose import, or the run of
    a module it or startup deferred, raises an `Exception` or `SystemExit` gives the names below
    it `("unknown", <why>)`, as a worker's import of them fails. Where no time is left for its
    import, its process cannot start, or it gives no report by its deadline (`GROUP_S`, cut to
    what is left before the report is due), its names are `("unanswered", <why>)`, for Pivot to
    place by its own lookup. Each process, a forked copy or a new interpreter, asks Pivot for an
    object's bytes through this interpreter (`restored_records.Relay`), which reads each answer
    as it comes: a process that ends mid-ask leaves the later ones' asks working, and an answer
    slow to come holds up no deadline.

    The paths the run's writes before the stage change, which this interpreter cannot see on
    the disk, are read by its imports as those writes leave them (`restored_load.Overlay`,
    through `restored`, over the records of `records`, with the walk of `walk` and the archive
    reader of `archive`, each loaded by its file), every file loader's read of such a path
    included (`pkgutil.get_data` too, and a read of a member of an archive those writes change,
    `importlib.resources` too, from the archive's bytes they leave). Any other file the code it
    runs reads itself, outside the import system (an `__init__` that opens a data file), is read
    as the disk stands before those writes: the accepted file-read case
    (`docs/concepts/caching.md`). A name has the origin `("unmodelled", <why>)` where a module
    is looked up or loaded through a loader the overlay cannot measure
    (`restored_load.Overlay.unmodelled`) while its package is answered: by that package's
    import, or by a module `LazyLoader` deferred, startup's included, which its answer runs. The
    same overlay serves the hidden-dependency probe. The report has its own descriptor because
    startup code may write to stdout.

    An interpreter started without site's startup (`-S`), as Pivot starts this one, runs it
    here through the overlay (`_site_through`): a module startup imports (a `.pth` import line,
    `sitecustomize`, `usercustomize`) is found, and each site directory listed and each `.pth`
    file read, as the run's earlier writes leave the disk, in the run and every prediction
    alike. Then it imports `worker_imports`, as a worker's start does before `prepare()`.

    Input: NUL-separated fields, encoded with `os.fsencode`: the number of names, the names,
    the bounds of the imports (`deadline_fields`), the environment this interpreter started in
    (`environment_fields`), the changed entries (`restored_records.fields`), then the worker's
    search-path entries. An interpreter that imports every package itself, as a new one this
    one starts does, is given `HERE` first and no bounds.
    Output: `repr` of origins, actual observed answers keyed by operation and path (the bytes a
    read of the disk gave by their hash, `restored_load.read_answer`, which the parent checks
    against its own read), any operations whose answer changed during the imports, and the
    platform limits the imports met (`restored_load.PLATFORM_LIMITS`). Empty-overlay disk imports
    are observed too, so a cached confirmation is checked against the exact facts its
    interpreter read.
    """
    given = _Given.read(records, walk)
    facts = _Facts(restored)
    changed = restored.Overlay(given.changes, walk, archive, observe=facts.observe)
    if sys.flags.no_site:
        _site_through(changed)
    for name in worker_imports:
        importlib.import_module(name)
    sys.path = given.path
    started = dict(sys.modules)
    results = dict[str, tuple[Origin | None, bool]]()
    packages = dict[str, list[str]]()
    changed.install(importlib.machinery.PathFinder)
    relay = None if given.ends is None else given.changes.relay()
    try:
        for name in given.names:
            module = started.get(name)
            if isinstance(module, types.ModuleType):
                results[name] = (of_module(module, realpath=changed.realpath), True)
            else:
                packages.setdefault(name.rpartition(".")[0], []).append(name)
        for package, group in packages.items():
            if given.ends is None:
                results.update(_answered(changed, given.path, package, group))
                continue
            answer, why = _apart(given, records, facts, changed, package, group, report_fd, relay)
            if answer is None:
                results.update(dict.fromkeys(group, (("unanswered", why), False)))
            else:
                results.update(facts.merge(answer))
    finally:
        changed.close()
    with os.fdopen(report_fd, "w", encoding="utf-8") as written:
        written.write(repr(facts.report(results)))


def _site_through(changed: restored_load.Overlay) -> None:
    """Run site's startup (`site.main()`), which this interpreter, started with `-S`, skipped,
    through the overlay `changed`, installed for it: startup's imports go through its lookup,
    and `site`'s own listing of each site directory and read of each `.pth` file, which bypass
    the import system, through its reads."""
    held = {name: getattr(site, name) for name in ("os", "io")}
    writes_bytecode = sys.dont_write_bytecode
    changed.install(importlib.machinery.PathFinder)
    for name, through in (("os", _SiteOs(changed)), ("io", _SiteIo(changed))):
        setattr(site, name, through)
    # Bytecode startup's imports cached would change the directories the later lookups list,
    # so the facts this interpreter reports would conflict and no confirmation would be kept.
    sys.dont_write_bytecode = True
    # A normal start runs site's startup before it puts the program's directory first on
    # `sys.path`, so site, which makes each entry it holds absolute, leaves that one as given.
    first = [] if sys.flags.safe_path else sys.path[:1]
    del sys.path[: len(first)]
    try:
        site.main()
    finally:
        sys.path[:0] = first
        sys.dont_write_bytecode = writes_bytecode
        for name, value in held.items():
            setattr(site, name, value)
        # The overlay patches the editable finders startup's `.pth` lines add only as it is
        # installed, so it is installed again for the packages' imports.
        changed.close()


class _SitePath:
    """`os.path` as `site` reads it while its startup runs through the overlay
    (`_site_through`): whether a path stands, as the overlay `changed` finds it."""

    def __init__(self, changed: restored_load.Overlay) -> None:
        self._changed: restored_load.Overlay = changed

    def __getattr__(self, name: str) -> object:
        return getattr(os.path, name)

    def exists(self, path: str) -> bool:
        return self._changed.exists(os.fspath(path))

    def isdir(self, path: str) -> bool:
        return self._changed.is_dir(os.fspath(path))

    def isfile(self, path: str) -> bool:
        return self._changed.is_file(os.fspath(path))


class _SiteOs:
    """`os` as `site` reads it while its startup runs through the overlay (`_site_through`):
    each directory listed, and each `.pth` file found, as the overlay `changed` finds it."""

    def __init__(self, changed: restored_load.Overlay) -> None:
        self._changed: restored_load.Overlay = changed
        self.path: _SitePath = _SitePath(changed)

    def __getattr__(self, name: str) -> object:
        return getattr(os, name)

    def listdir(self, path: str) -> list[str]:
        return self._changed.listdir(os.fspath(path))

    def lstat(self, path: str) -> os.stat_result:
        # `site` asks only whether a `.pth` file stands and whether it is marked hidden, a mark
        # no Linux file carries.
        if not self._changed.exists(os.fspath(path)):
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), path)
        return os.stat_result((0,) * 10)


class _SiteIo:
    """`io` as `site` reads it while its startup runs through the overlay (`_site_through`):
    each `.pth` file's bytes as the overlay `changed` reads them."""

    def __init__(self, changed: restored_load.Overlay) -> None:
        self._changed: restored_load.Overlay = changed

    def __getattr__(self, name: str) -> object:
        return getattr(io, name)

    def open_code(self, path: str) -> io.BytesIO:
        return io.BytesIO(self._changed.read_bytes(os.fspath(path)))


class _Given(NamedTuple):
    """The input of `report_worker_origins`: the names; the time its report is due and how long
    each package's import may run (`deadline_fields`), None and 0 where it imports every package
    itself (`HERE`); its environment and the changed entries, each as the fields given
    (`environment_fields`, `restored_records.fields`), and those entries read
    (`restored_records.RecordsBackend`); and the worker's search-path entries."""

    names: list[str]
    ends: float | None
    group_s: float
    environment: list[str]
    records: list[str]
    changes: restored_records.RecordsBackend
    path: list[str]

    @classmethod
    def read(cls, records: types.ModuleType, walk: types.ModuleType) -> _Given:
        fields = os.fsdecode(sys.stdin.buffer.read()).split("\0")
        here = fields[0] == HERE
        if here:
            del fields[0]
        count = int(fields[0])
        at = count + 1
        ends: float | None = None
        group_s = 0.0
        if not here:
            ends, group_s = float(fields[at]), float(fields[at + 1])
            at += 2
        settings = at + 1 + int(fields[at])
        section = iter(fields[settings:])
        changes = records.RecordsBackend.read(section, walk)
        path = list(section)
        return cls(
            fields[1 : count + 1],
            ends,
            group_s,
            fields[at:settings],
            fields[settings : len(fields) - len(path)],
            changes,
            path,
        )

    def environ(self) -> dict[str, str]:
        return dict(entry.split("=", 1) for entry in self.environment[1:])


class _Facts:
    """The facts an interpreter's imports read, as it reports them (`report_worker_origins`):
    each answer by operation and path, the operations whose answer changed, and the platform
    limits met."""

    def __init__(self, restored: types.ModuleType) -> None:
        self.observed: dict[tuple[str, str], object] = {}
        self.conflicts: set[tuple[str, str]] = set()
        self.limits: list[str] = restored.PLATFORM_LIMITS
        self._answer: Callable[[bytes], object] = restored.read_answer

    def observe(self, op: str, found: str, answer: object) -> None:
        self._keep((op, found), self._answer(answer) if isinstance(answer, bytes) else answer)

    def _keep(self, key: tuple[str, str], answer: object) -> None:
        if key not in self.observed:
            self.observed[key] = answer
        elif self.observed[key] != answer:
            self.conflicts.add(key)

    def clear(self) -> None:
        """Forget every fact, so a forked copy reports only what its own package's import reads."""
        self.observed.clear()
        self.conflicts.clear()
        self.limits.clear()

    def report(self, origins: dict[str, tuple[Origin | None, bool]]) -> dict[str, object]:
        return {
            "origins": origins,
            "observed": tuple(
                (op, found, answer) for (op, found), answer in sorted(self.observed.items())
            ),
            "conflicts": tuple(sorted(self.conflicts)),
            "platform_limits": list(self.limits),
        }

    def merge(self, answer: dict[str, Any]) -> dict[str, tuple[Origin | None, bool]]:
        """Take in the facts of `answer`, the report of a process that imported one package;
        its origins."""
        for op, found, seen in answer["observed"]:
            self._keep((op, found), seen)
        self.conflicts.update(answer["conflicts"])
        self.limits.extend(answer["platform_limits"])
        return answer["origins"]


def _origins_of(
    changed: restored_load.Overlay, path: list[str], package: str, group: list[str]
) -> dict[str, tuple[Origin | None, bool]]:
    """The origins of `group`'s names, whose package `package` (none for top-level names) is
    imported through the installed overlay `changed`, with the worker's `sys.path` `path`."""
    start = len(changed.unmodelled)
    failed: Origin | None = None
    raised = dict[str, BaseException]()
    if package:
        try:
            importlib.import_module(package)
        except (Exception, SystemExit) as exc:  # noqa: BLE001 - reported as a worker's import fails
            failed = _unknown(exc)
        raised = changed.run_deferred()
    notes = [why for _held_name, why in changed.unmodelled[start:]]
    found = dict[str, tuple[Origin | None, bool]]()
    for name in group:
        parts = name.split(".")
        above = (".".join(parts[:end]) for end in range(1, len(parts)))
        origin = failed or next((_unknown(raised[at]) for at in above if at in raised), None)
        if origin is None:
            try:
                spec = find_spec(
                    name, path, path_finder=changed.path_spec, package_path=loaded_path
                )
            except Exception as exc:  # noqa: BLE001 - a finder's error is reported
                origin = _unknown(exc)
            else:
                origin = None if spec is None else of_spec(spec, realpath=changed.realpath)
        found[name] = (("unmodelled", min(notes)) if notes else origin, False)
    return found


def _answered(
    changed: restored_load.Overlay, path: list[str], package: str, group: list[str]
) -> dict[str, tuple[Origin | None, bool]]:
    """`_origins_of`, each name `("unknown", <why>)` where its lookups raise past it."""
    try:
        return _origins_of(changed, path, package, group)
    except (Exception, SystemExit) as exc:  # noqa: BLE001 - reported as a worker's import fails
        return dict.fromkeys(group, (_unknown(exc), False))


def _copied(
    facts: _Facts, changed: restored_load.Overlay, path: list[str], package: str, group: list[str]
) -> str:
    """The report of `group` a forked copy of this interpreter writes, of only what its own
    package's import reads."""
    facts.clear()
    return repr(facts.report(_answered(changed, path, package, group)))


def _apart(
    given: _Given,
    records: types.ModuleType,
    facts: _Facts,
    changed: restored_load.Overlay,
    package: str,
    group: list[str],
    report_fd: int,
    relay: restored_records.Relay | None,
) -> tuple[dict[str, Any] | None, str]:
    """The report of `group`'s names, of `package`, from its import in a process of its own, a
    forked copy of this interpreter or, where another thread may run here, a new interpreter
    started as this one was (`_spawned`), which asks for an object's bytes through `relay`
    (`restored_records.Relay`, None where Pivot answers no ask); None, with why, where no time
    was left, the process could not start, or it gave no report by its deadline (`_Awaited`)."""
    now = time.monotonic()
    until = min(cast("float", given.ends), now + given.group_s)
    if until <= now:
        return None, "Pivot had no time left to import this package"
    deadline = _Deadline(until, until - now)
    if _threads() == 1:
        return _forked(
            deadline, given.changes, relay, _copied, facts, changed, given.path, package, group
        )
    # A fork copies a lock another thread holds as held, which its copy never frees; where the
    # threads cannot be counted, a native thread may hold one.
    return _spawned(report_fd, given, records, group, deadline, relay)


class _Deadline(NamedTuple):
    """When a package's import is ended (`time.monotonic`), and the time that leaves it."""

    until: float
    allowed: float


def _unknown(error: BaseException) -> Origin:
    return ("unknown", f"{type(error).__name__}: {error}")


def _threads() -> int | None:
    """The threads this process runs, as the kernel lists them, as CPython's own warning on a
    fork counts them; None where it lists none this process can read."""
    try:
        return len(os.listdir("/proc/self/task"))
    except OSError:
        return None


def _pipes(count: int) -> list[tuple[int, int]]:
    """`count` new pipes, each a read end and a write end; none left open where one fails."""
    made = list[tuple[int, int]]()
    try:
        for _ in range(count):
            made.append(os.pipe())
    except BaseException:
        for pair in made:
            os.close(pair[0])
            os.close(pair[1])
        raise
    return made


class _AskPipes:
    """The pipes a process this interpreter starts asks it for an object's bytes on: each ask is
    passed on to Pivot through `relay` (`restored_records.Relay`), and each answer written to the
    process as the relay reads it, while the process waits (`_awaited`)."""

    def __init__(
        self, backend: restored_records.RecordsBackend, relay: restored_records.Relay
    ) -> None:
        self.backend: restored_records.RecordsBackend = backend
        self.relay: restored_records.Relay = relay
        (asks, asks_child), (answers_child, answers) = _pipes(2)
        self._asks: int = asks
        self._answers: int = answers
        self.child: tuple[int, int] = (asks_child, answers_child)
        self._open: list[int] = [asks, answers, asks_child, answers_child]
        self._poller: select.poll = select.poll()
        self._lines: bytearray = bytearray()
        # The process's answers, as the relay reads them, still to write to it.
        self._into: bytearray = bytearray()
        self._reading: bool = False
        self._writing: bool = False

    def in_copy(self) -> None:
        """In a forked copy: ask through the copy's ends from now on."""
        os.close(self._asks)
        os.close(self._answers)
        self.backend.ask_through(self.child)

    def started(self, poller: select.poll) -> None:
        """Once the process started: its ends closed here, and the asks it makes polled by
        `poller`."""
        for fd in self.child:
            self._close(fd)
        os.set_blocking(self._answers, False)
        self._poller = poller
        poller.register(self._asks, select.POLLIN)

    def step(self) -> None:
        """Before each poll: the first ask waiting passed on where it can be now, the relay's pipe
        polled while an answer is read, and the process's answers pipe while bytes wait for it."""
        self.relay.pass_on()
        if self.relay.busy != self._reading:
            self._reading = self.relay.busy
            self._watch(self.relay.answers, select.POLLIN, watched=self._reading)
        if bool(self._into) != self._writing:
            self._writing = bool(self._into)
            self._watch(self._answers, select.POLLOUT, watched=self._writing)

    def take(self, fd: int) -> None:
        """Handle `fd`, which poll found ready, where it is one of these pipes."""
        if fd == self._asks:
            chunk = os.read(fd, _CHUNK)
            if not chunk:
                self._poller.unregister(fd)
            self._lines += chunk
            while (end := self._lines.find(b"\n")) >= 0:
                self.relay.ask(bytes(self._lines[:end]), self._into)
                del self._lines[: end + 1]
        elif fd == self.relay.answers:
            self.relay.read()
        elif fd == self._answers:
            try:
                del self._into[: os.write(fd, self._into)]
            except BlockingIOError:
                pass
            except BrokenPipeError:
                # It ended, or stopped reading: what it reported tells.
                self.relay.leave(self._into)
                self._into.clear()

    def close(self) -> None:
        """Give the process no more answers, and close each of these pipes' ends still open."""
        self.relay.leave(self._into)
        for fd in list(self._open):
            self._close(fd)

    def _watch(self, fd: int, event: int, *, watched: bool) -> None:
        if watched:
            self._poller.register(fd, event)
        else:
            self._poller.unregister(fd)

    def _close(self, fd: int) -> None:
        self._open.remove(fd)
        os.close(fd)


class _Group:
    """The process group a process this interpreter started leads, owned by a block: once the
    block ends, whatever ends it, the group is killed, so no process its import started in that
    group outlives the wait for its report (one it put in a session of its own does), and the
    process is waited for (`status`)."""

    def __init__(self, pid: int) -> None:
        self.pid: int = pid
        self.status: int = 0

    def __enter__(self) -> _Group:
        return self

    def __exit__(self, *_exc: object) -> None:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(self.pid, signal.SIGKILL)
        self.status = os.waitpid(self.pid, 0)[1]


def _spawned(
    report_fd: int,
    given: _Given,
    records: types.ModuleType,
    group: list[str],
    deadline: _Deadline,
    relay: restored_records.Relay | None,
) -> tuple[dict[str, Any] | None, str]:
    """The report of `group`'s names from a new interpreter, started as this one was
    (`sys.orig_argv`) in the environment this one started in and in its own process group, its
    descriptor `report_fd` a pipe of this one, once given on its standard input the input of an
    interpreter that imports every package itself (`HERE`), its standard output discarded and
    its errors written where this one's go (`_awaited`)."""
    pipes = None
    try:
        pipes = None if relay is None else _AskPipes(given.changes, relay)
        (reports, report), (inputs, writes) = _pipes(2)
    except OSError as exc:
        if pipes is not None:
            pipes.close()
        return None, f"Pivot could not start a new interpreter ({type(exc).__name__}: {exc})"
    ask = None if pipes is None else pipes.child
    asked = [HERE, str(len(group)), *group, *given.environment, *records.asking(given.records, ask)]
    command = [*sys.orig_argv[: len(sys.orig_argv) - len(sys.argv) + 1], *sys.argv[1:]]
    for fd in ask or ():
        os.set_inheritable(fd, True)
    try:
        pid = os.posix_spawn(
            sys.executable,
            command,
            given.environ(),
            file_actions=[
                (os.POSIX_SPAWN_DUP2, inputs, 0),
                (os.POSIX_SPAWN_OPEN, 1, os.devnull, os.O_WRONLY, 0),
                (os.POSIX_SPAWN_DUP2, report, report_fd),
            ],
            setpgroup=0,
        )
    except (OSError, ValueError) as exc:
        for fd in (reports, report, inputs, writes):
            os.close(fd)
        if pipes is not None:
            pipes.close()
        return None, f"Pivot could not start a new interpreter ({type(exc).__name__}: {exc})"
    with _Group(pid) as started:
        os.close(inputs)
        os.close(report)
        awaited = _awaited(
            pid, reports, deadline, writes, os.fsencode("\0".join([*asked, *given.path])), pipes
        )
    return awaited.report(started.status, "new interpreter")


def _forked[**P](
    deadline: _Deadline,
    backend: restored_records.RecordsBackend,
    relay: restored_records.Relay | None,
    work: Callable[P, str],
    *args: P.args,
    **kwargs: P.kwargs,
) -> tuple[dict[str, Any] | None, str]:
    """The report whose text `work(*args, **kwargs)` gives in a forked copy of this process, in
    its own process group, so nothing it imports or changes reaches this one (`_awaited`); it
    asks for an object's bytes through `relay` where that is not None, on pipes of its own. The
    copy ends with `os._exit`: neither this process's exit handlers nor the frames of its caller
    run there, and a thread its work left ends with it."""
    _flush()
    pipes = None
    try:
        pipes = None if relay is None else _AskPipes(backend, relay)
        read, write = os.pipe()
    except OSError as exc:
        if pipes is not None:
            pipes.close()
        return None, f"Pivot could not fork this interpreter ({type(exc).__name__}: {exc})"
    try:
        pid = os.fork()
    except OSError as exc:
        os.close(read)
        os.close(write)
        if pipes is not None:
            pipes.close()
        return None, f"Pivot could not fork this interpreter ({type(exc).__name__}: {exc})"
    if pid == 0:
        code = 1
        try:
            os.setpgid(0, 0)
            os.close(read)
            if pipes is not None:
                pipes.in_copy()
            with os.fdopen(write, "w", encoding="utf-8") as given:
                given.write(work(*args, **kwargs))
            code = 0
        except BaseException as error:  # noqa: BLE001 - the copy ends here whatever ended its work
            sys.excepthook(type(error), error, error.__traceback__)
        finally:
            try:
                _flush()
            finally:
                os._exit(code)
    with _Group(pid) as started:
        os.close(write)
        # Also made here, so the group stands before this process can kill it.
        with contextlib.suppress(OSError):
            os.setpgid(pid, pid)
        awaited = _awaited(pid, read, deadline, pipes=pipes)
    return awaited.report(started.status, "forked copy")


def _flush() -> None:
    """Write out the buffers of this process's standard streams, so a fork copies none; a stream
    that cannot be flushed (one startup code closed) is left as it is."""
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(Exception):
            stream.flush()


class _Awaited(NamedTuple):
    """What the wait for a process's report took (`_awaited`): the text the process wrote,
    whether the process ended, and the time its import was left (`_Deadline`)."""

    text: bytes
    ended: bool
    allowed: float

    def report(self, status: int, kind: str) -> tuple[dict[str, Any] | None, str]:
        """The `repr` of a report's dict read; None, with why, where no whole report came.
        `status` is the process's wait status, `kind` names it."""
        try:
            answer: object = ast.literal_eval(self.text.decode())
        except (ValueError, SyntaxError, UnicodeDecodeError, MemoryError, RecursionError):
            answer = None
        if isinstance(answer, dict):
            return cast("dict[str, Any]", answer), ""
        if not self.ended:
            return None, f"Pivot ended this package's import, unfinished after {self.allowed:.1f} s"
        code = os.waitstatus_to_exitcode(status)
        ending = f"exit {code}" if code >= 0 else f"signal {-code}"
        return None, f"the {kind} that imported this package ended with no report ({ending})"


def _awaited(
    pid: int,
    report: int,
    deadline: _Deadline,
    given: int | None = None,
    asked: bytes = b"",
    pipes: _AskPipes | None = None,
) -> _Awaited:
    """What the process `pid` writes to the pipe `report`, given `asked` on the pipe `given` as
    it reads it and its asks for an object's bytes answered through `pipes`: whole once the pipe
    ends or the process ended (a process it forked can hold the pipe open), else what came by
    `deadline`. Pivot's answers are read as they come, so no answer holds the wait past it; one
    still coming when it ends is read and dropped while a later wait runs. Each of these pipes is
    closed by the end."""
    chunks = list[bytes]()
    left = bytearray(asked)
    ended = False
    try:
        poller = select.poll()
        poller.register(report, select.POLLIN)
        if given is not None:
            os.set_blocking(given, False)
            poller.register(given, select.POLLOUT)
        if pipes is not None:
            pipes.started(poller)
        while not ended and (wait := deadline.until - time.monotonic()) > 0:
            if pipes is not None:
                pipes.step()
            for fd, _event in poller.poll(min(wait, _EXIT_POLL_S) * 1000):
                if fd == report:
                    chunk = os.read(report, _CHUNK)
                    chunks.append(chunk)
                    ended = not chunk
                elif fd == given:
                    try:
                        del left[: os.write(fd, left)]
                    except BlockingIOError:
                        continue
                    except BrokenPipeError:
                        # It ended, or stopped reading: what it reported tells.
                        left.clear()
                    if not left:
                        poller.unregister(fd)
                        os.close(fd)
                        given = None
                elif pipes is not None:
                    pipes.take(fd)
            if not ended and os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT):
                ended = True
                chunks.extend(_drained(report))
    finally:
        os.close(report)
        if given is not None:
            os.close(given)
        if pipes is not None:
            pipes.close()
    return _Awaited(b"".join(chunks), ended, deadline.allowed)


def _drained(fd: int) -> list[bytes]:
    """What the pipe `fd` holds now, read without waiting for more."""
    os.set_blocking(fd, False)
    chunks = list[bytes]()
    with contextlib.suppress(BlockingIOError):
        while chunk := os.read(fd, _CHUNK):
            chunks.append(chunk)
    return chunks
