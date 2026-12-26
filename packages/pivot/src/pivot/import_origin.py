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

import importlib.machinery
import os
import sys
import time
import types
from typing import TYPE_CHECKING, NamedTuple, TypedDict, cast

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Mapping, Sequence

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
    any other module as a read in its program would be, whose `__getattr__` can serve it, and
    as the module holds it where that read raises another error than `RecursionError`, which
    is raised: it bounds Pivot's reading, not the module's answer (`depth_bound`, which reads
    again at a fixed depth)."""
    util = sys.modules.get("importlib.util")
    if util is None or type(module) is not vars(util).get("_LazyModule"):
        try:
            return getattr(module, name, None)
        except RecursionError:
            raise
        except Exception:  # noqa: BLE001 - a module's own attribute read is code Pivot does not judge
            pass
    try:
        return object.__getattribute__(module, name)
    except AttributeError:
        return None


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


def report_due(timeout_s: float) -> float:
    """The time (`time.monotonic`, which every process of this system reads alike) by which a
    child Pivot ends `timeout_s` after it starts it, the confirming interpreter or a probe child
    of the pool's check, must give its report: `_REPORT_MARGIN_S` before that end, however long
    its startup took. Its own asks for an object's bytes wait no later
    (`restored_records.RecordsBackend.bound_asks`)."""
    return time.monotonic() + timeout_s - _REPORT_MARGIN_S


def deadline_fields(timeout_s: float) -> list[str]:
    """The input fields that bound the confirming interpreter's imports, which Pivot ends
    `timeout_s` after it starts it: the time its report is due (`report_due`), then how long each
    package's import may run (`GROUP_S`)."""
    return [repr(report_due(timeout_s)), repr(GROUP_S)]


def environment_fields(environ: Mapping[str, str]) -> list[str]:
    """The input fields of `environ`, a worker's environment, which Pivot starts the confirming
    interpreter in, and that interpreter each new interpreter (`report_worker_origins`), both
    without `PYTHONPATH` (`started_environment`): their count, then each as `name=value`."""
    return [str(len(environ)), *(f"{name}={value}" for name, value in environ.items())]


def started_environment(environ: Mapping[str, str]) -> dict[str, str]:
    """`environ` without `PYTHONPATH`, as Pivot starts each child interpreter in it, so that the
    interpreter's own start, which runs before any of Pivot's code, reads no directory it names
    (a restored `encodings` there would stop it); the child's program puts it back
    (`pythonpath_fields`, `restored_load.pythonpath_back`)."""
    return {name: value for name, value in environ.items() if name != "PYTHONPATH"}


def pythonpath_fields(environ: Mapping[str, str]) -> list[str]:
    """The input fields of `environ`'s `PYTHONPATH`, for a child started without it
    (`started_environment`), which shares this process's working directory: none where it is
    unset, else its value, then the search path entries it adds (none for an empty value), each
    as CPython's own start makes it (`_start_entry`)."""
    value = environ.get("PYTHONPATH")
    if value is None:
        return []
    if not value:
        return [value]
    return [value, *(_start_entry(entry) for entry in value.split(":"))]


def _start_entry(entry: str) -> str:
    """The search path entry CPython's start makes of the `PYTHONPATH` entry `entry`: normalized
    first, then made absolute by joining it to the working directory, so a leading `..` stays."""
    normal = os.path.normpath(entry)
    if os.path.isabs(normal):
        return normal
    cwd = os.path.abspath(os.curdir)
    return cwd if normal == os.curdir else f"{cwd}/{normal}"


def report_worker_origins(
    report_fd: int,
    restored: types.ModuleType,
    records: types.ModuleType,
    walk: types.ModuleType,
    archive: types.ModuleType,
    processes: types.ModuleType,
    worker_imports: Sequence[str] = (),
    first: Sequence[str] = (),
    start_held: Collection[str] = (),
) -> None:
    """Write to file descriptor `report_fd` the origin of each module named on stdin, in an
    interpreter started as a Pivot worker starts, once given the worker's `sys.path` (also on
    stdin) as loky's `prepare()` gives it: the loaded module's origin when its start already
    imported it (site's startup: `site`, a `sitecustomize` or a `.pth` import line; or loky's own
    start imports), read without running a deferred module's body, else the origin of the spec
    an import would find (`find_spec`), or None when nothing would; and whether site's startup
    imported it. No file the worker's `sys.path` reaches can shadow a module its start imported.
    The module itself is not imported, but the package holding it is, as a worker's import of
    the module imports it first, and each module whose load `LazyLoader` deferred is then run
    (`restored_load.Overlay.run_deferred`): its `__init__` can extend its `__path__`
    (`pkgutil.extend_path`), and the module is searched in the path it left (`loaded_path`).

    Each package is imported from the state startup left, in a process of its own (`_apart`,
    through `processes`, `origin_processes` loaded by its file), so one package's import does not
    change another's answer. A package whose import, or the run of a module it or startup
    deferred, raises an `Exception` or `SystemExit` gives the names below it
    `("unknown", <why>)`, as a worker's import of them fails. Where no time is left for its
    import, its process cannot start, or it gives no report by its deadline (`GROUP_S`, cut to
    what is left before the report is due), its names are `("unanswered", <why>)`, for Pivot to
    place by its own lookup. Each process, a forked copy or a new interpreter, asks Pivot for an
    object's bytes through this interpreter (`restored_records.Relay`), on pipes Pivot gives for
    those asks alone, and the relay reads each answer as it comes: an answer slow to come holds
    up no deadline of those processes, and the ask of a process that ends first is ended, so no
    later process's ask waits for its answer. This interpreter's own asks, its startup's among
    them, go on pipes of their own, and Pivot writes each answer apart
    (`object_answers.ObjectBytes`): an own ask waits for its own answer, and for an earlier own
    ask's, until this interpreter's report is due at the latest (`report_due`), then fails, as
    does every later own ask (`restored_records.RecordsBackend.bound_asks`), but never for a
    relayed ask's answer, even one nothing reads after the last package, nor holds a relayed ask
    up. Its report names the first own read that got no answer (past its bound, or cut short by
    an exception, a program's signal handler's among them), once each own ask still out, on any
    thread, ended or was due, or else the first such read a package's process named, whose own
    asks are bounded by the same time and waited for alike before it reports
    (`restored_records.RecordsBackend.failed_read`, `_Facts.merge`), and Pivot takes no answer of
    it, whatever its code did with the error (`view_finder.named_failure`).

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
    import, or by a module `LazyLoader` deferred, startup's included, which its answer runs. A
    note made while site's startup runs, or later on a thread other than the one that ran
    startup whose stack shows code only of modules whose code is startup's, counts for no name
    (`restored_load.Overlay.of_startup`); one made on the thread that ran startup, where this
    interpreter imports what it measures, always counts. The same overlay serves the
    hidden-dependency probe. The report has its own descriptor because startup code may write to
    stdout.

    An interpreter started without site's startup (`-S`), as Pivot starts this one and the
    hidden-dependency probe's children, runs it here through the overlay
    (`restored_load.run_site`): a module startup imports (a `.pth` import line, `sitecustomize`,
    `usercustomize`) is found, and each site directory listed and each `.pth` file read, as the
    run's earlier writes leave the disk, in the run and every prediction alike. Then it imports
    `worker_imports` through the overlay, as a worker's start does before `prepare()`, with
    `first`, the search path entry the program took off before it loaded its helpers, back in
    front, and the entries `PYTHONPATH` adds, which Pivot started it without, on from before
    startup (`restored_load.pythonpath_back`). `start_held` is what the program's
    `restored_load.start_imports` gave, the modules it held once it imported `io`, `os` and
    `site`, before it loaded its helpers. A name startup imported is marked so only where site's
    startup imported it.

    Input: NUL-separated fields, encoded with `os.fsencode`: the number of names, the names,
    the bounds of the imports (`deadline_fields`), the worker's environment, which this
    interpreter started in without `PYTHONPATH` (`environment_fields`), the changed entries
    (`restored_records.fields`), then the worker's search-path entries. An interpreter that
    imports every package itself, as a new one this one starts does, is given `HERE` first and
    no bounds of its imports; a new one this one starts reads in its ask field the time its own
    asks' answers are due, this interpreter's report's (`restored_records.asking`).
    Output: `repr` of origins, actual observed answers keyed by operation and path (the bytes a
    read of the disk gave by their hash, `restored_load.read_answer`, which the parent checks
    against its own read), any operations whose answer changed during the imports, the platform
    limits the imports met (`restored_load.PLATFORM_LIMITS`), and the first read with no answer:
    this interpreter's own first (every own ask still out waited for before reporting,
    `restored_records.RecordsBackend.failed_read`), else the first a package's process named.
    Empty-overlay disk imports are observed too, so a cached confirmation is checked against the
    exact facts its interpreter read.
    """
    given = _Given.read(records, walk)
    added = restored.pythonpath_back(pythonpath_fields(given.environ()))
    if given.bounds is not None:
        given.changes.bound_asks(given.bounds.ends)
    facts = _Facts(restored)
    changed = restored.Overlay(given.changes, walk, archive, observe=facts.observe)
    site_imported = frozenset[str]()
    # Read before `run_site` rebinds `sys.flags` to a worker's, whose `no_site` is 0.
    if sys.flags.no_site:
        # Bytecode the imports cached would change the directories later lookups list, so the
        # facts this interpreter reports would conflict and no confirmation would be kept; writes
        # stay off for the whole confirmation, as a startup that turns them off itself expects.
        # The pool's probes report no facts and cache bytecode as the run's children do, so
        # this stays out of the start the two share (`restored_load.run_site`).
        sys.dont_write_bytecode = True
        site_imported = restored.run_site(
            changed,
            importlib.machinery.PathFinder,
            first,
            added,
            worker_imports,
            start_held=frozenset(start_held),
        )
    else:
        restored.start_path_back(first, added)
        for name in worker_imports:
            importlib.import_module(name)
    sys.path = given.path
    started = dict(sys.modules)
    results = dict[str, tuple[Origin | None, bool]]()
    packages = dict[str, list[str]]()
    changed.install(importlib.machinery.PathFinder)
    bounds = given.bounds
    relay = None if bounds is None else given.changes.relay()
    try:
        for name in given.names:
            module = started.get(name)
            if isinstance(module, types.ModuleType):
                origin = of_module(module, realpath=changed.realpath)
                results[name] = (origin, name in site_imported)
            else:
                packages.setdefault(name.rpartition(".")[0], []).append(name)
        if bounds is None:
            for package, group in packages.items():
                results.update(_answered(changed, given.path, package, group))
        else:
            for package, group in packages.items():
                answer, why = _apart(
                    given,
                    bounds,
                    relay,
                    facts,
                    changed,
                    report_fd,
                    records,
                    processes,
                    package,
                    group,
                )
                results.update(
                    dict.fromkeys(group, (("unanswered", why), False))
                    if answer is None
                    else facts.merge(answer)
                )
    finally:
        changed.close()
    own = given.changes.failed_read()
    with os.fdopen(report_fd, "w", encoding="utf-8") as written:
        written.write(repr(facts.report(results, own)))


class _Bounds(NamedTuple):
    """The bounds of the imports (`deadline_fields`): the time the report is due, and how long
    each package's import may run."""

    ends: float
    group_s: float


class _Given(NamedTuple):
    """The input of `report_worker_origins`: the names; the bounds of the imports, None where it
    imports every package itself (`HERE`); its environment and the changed entries, each as the
    fields given (`environment_fields`, `restored_records.fields`), and those entries read
    (`restored_records.RecordsBackend`); and the worker's search-path entries."""

    names: list[str]
    bounds: _Bounds | None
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
        bounds = None
        if not here:
            bounds = _Bounds(float(fields[at]), float(fields[at + 1]))
            at += 2
        settings = at + 1 + int(fields[at])
        section = iter(fields[settings:])
        changes = records.RecordsBackend.read(section, walk)
        path = list(section)
        return cls(
            fields[1 : count + 1],
            bounds,
            fields[at:settings],
            fields[settings : len(fields) - len(path)],
            changes,
            path,
        )

    def environ(self) -> dict[str, str]:
        return dict(entry.split("=", 1) for entry in self.environment[1:])


class Report(TypedDict):
    """An interpreter's report (`_Facts.report`): the origins of its names, its facts, the
    operations whose answer changed, the platform limits met and the first read with no answer,
    its own first, else a package's process's (`restored_records.UNANSWERED_READ`); also as a
    process that imported one package wrote it, read back (`origin_processes`)."""

    origins: dict[str, tuple[Origin | None, bool]]
    observed: tuple[tuple[str, str, object], ...]
    conflicts: tuple[tuple[str, str], ...]
    platform_limits: list[str]
    slow_read: str | None


class _Facts:
    """The facts an interpreter's imports read, as it reports them (`report_worker_origins`):
    each answer by operation and path, the operations whose answer changed, the platform limits
    met, and the first read with no answer a package's process named (`merge`)."""

    def __init__(self, restored: types.ModuleType) -> None:
        self.observed: dict[tuple[str, str], object] = {}
        self.conflicts: set[tuple[str, str]] = set()
        self.limits: list[str] = restored.PLATFORM_LIMITS
        self.slow_read: str | None = None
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
        self.slow_read = None

    def report(self, origins: dict[str, tuple[Origin | None, bool]], own: str | None) -> Report:
        """The report of `origins` and these facts, whose read with no answer is `own`, this
        process's own (`restored_records.RecordsBackend.failed_read`), else the first a package's
        process named (`merge`)."""
        return Report(
            origins=origins,
            observed=tuple(
                (op, found, answer) for (op, found), answer in sorted(self.observed.items())
            ),
            conflicts=tuple(sorted(self.conflicts)),
            platform_limits=list(self.limits),
            slow_read=self.slow_read if own is None else own,
        )

    def merge(self, answer: Report) -> dict[str, tuple[Origin | None, bool]]:
        """Take in the facts of `answer`, the report of a process that imported one package, and
        its read with no answer where none is kept yet; its origins."""
        for op, found, seen in answer["observed"]:
            self._keep((op, found), seen)
        self.conflicts.update(answer["conflicts"])
        self.limits.extend(answer["platform_limits"])
        if self.slow_read is None:
            self.slow_read = answer["slow_read"]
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
    facts: _Facts,
    asking: restored_records.RecordsBackend,
    changed: restored_load.Overlay,
    path: list[str],
    package: str,
    group: list[str],
) -> str:
    """The report of `group` a forked copy of this interpreter writes, of only what its own
    package's import reads, the first of its own reads through `asking` that got no answer
    among them, once each of its own asks still out ended or was due, bounded as this
    interpreter's are (`restored_records.RecordsBackend.ask_through`)."""
    facts.clear()
    origins = _answered(changed, path, package, group)
    return repr(facts.report(origins, asking.failed_read()))


def _apart(
    given: _Given,
    bounds: _Bounds,
    relay: restored_records.Relay | None,
    facts: _Facts,
    changed: restored_load.Overlay,
    report_fd: int,
    records: types.ModuleType,
    processes: types.ModuleType,
    package: str,
    group: list[str],
) -> tuple[Report | None, str]:
    """The report of `group`'s names, of `package`, from its import within `bounds` in a process
    of its own (`processes`, `origin_processes`): a forked copy of this interpreter, which
    imports through `changed` and reports only the facts its own import adds to `facts`, or,
    where another thread may run here, a new interpreter started as this one was, given the
    input of one that imports every package itself (`HERE`), which writes its report on its
    descriptor `report_fd`. Either asks for an object's bytes through `relay`
    (`restored_records.Relay`, None where Pivot answers no ask), each answer due when this
    interpreter's report is (`bounds.ends`), and waits for each of its own asks still out before
    it reports, as this interpreter does. None, with why, where no time was left, the process
    could not start, or it gave no report by its deadline."""
    now = time.monotonic()
    until = min(bounds.ends, now + bounds.group_s)
    if until <= now:
        return None, "Pivot had no time left to import this package"
    deadline = processes.Deadline(until, until - now)
    if processes.threads() == 1:
        return processes.forked(
            deadline,
            given.changes,
            relay,
            _copied,
            facts,
            given.changes,
            changed,
            given.path,
            package,
            group,
        )

    def handed(ask: tuple[int, int] | None) -> bytes:
        fields = [HERE, str(len(group)), *group, *given.environment]
        section = records.asking(given.records, ask, bounds.ends)
        return os.fsencode("\0".join([*fields, *section, *given.path]))

    # A fork copies a lock another thread holds as held, which its copy never frees; where the
    # threads cannot be counted, a native thread may hold one.
    environ = started_environment(given.environ())
    return processes.spawned(deadline, given.changes, relay, report_fd, environ, handed)


def _unknown(error: BaseException) -> Origin:
    return ("unknown", f"{type(error).__name__}: {error}")
