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
import importlib.machinery
import os
import select
import signal
import sys
import time
import types
from typing import TYPE_CHECKING, NamedTuple, cast

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence
    from typing import Any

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
    spec = _held(module, "__spec__")
    if isinstance(spec, importlib.machinery.ModuleSpec) and (
        (origin := _built_in_or_frozen(spec)) is not None
    ):
        return origin
    path = _held(module, "__path__")
    if path is not None:
        return _namespace(cast("Iterable[str]", path), realpath)
    return NO_FILE


def file_of_module(module: types.ModuleType) -> str | None:
    """The file a loaded module comes from as its import located it, not resolved: its spec's
    location, else its `__file__`; None for a built-in or frozen module and for one with neither.
    `of_module` resolves it into a `("file", ...)` origin."""
    spec = _held(module, "__spec__")
    if isinstance(spec, importlib.machinery.ModuleSpec):
        if _built_in_or_frozen(spec) is not None:
            return None
        if (file := file_of_spec(spec)) is not None:
            return file
    filename = _held(module, "__file__")
    return filename if isinstance(filename, str) else None


def _held(module: types.ModuleType, name: str) -> object:
    """The attribute `name` the module holds, None where it holds none, read without running the
    body of a module `LazyLoader` deferred, as a read through the module's class does."""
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
    it `("unknown", <why>)`, as a worker's import of them fails. Where its process gives no report
    by its deadline (`GROUP_S`, cut to what is left before the report is due), its names are
    `("unanswered", <why>)`, for Pivot to place by its own lookup.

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
    sys.path = given.path
    started = dict(sys.modules)
    facts = _Facts(restored)
    changed = restored.Overlay(given.changes, walk, archive, observe=facts.observe)
    results = dict[str, tuple[Origin | None, bool]]()
    packages = dict[str, list[str]]()
    for name in given.names:
        module = started.get(name)
        if isinstance(module, types.ModuleType):
            results[name] = (of_module(module), True)
        else:
            packages.setdefault(name.rpartition(".")[0], []).append(name)
    changed.install(importlib.machinery.PathFinder)
    try:
        for package, group in packages.items():
            if given.ends is None:
                results.update(_answered(changed, given.path, package, group))
                continue
            answer, why = _apart(given, records, facts, changed, package, group, report_fd)
            if answer is None:
                results.update(dict.fromkeys(group, (("unanswered", why), False)))
            else:
                results.update(facts.merge(answer))
    finally:
        changed.close()
    with os.fdopen(report_fd, "w", encoding="utf-8") as written:
        written.write(repr(facts.report(results)))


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
    changes: Any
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
    changed: Any, path: list[str], package: str, group: list[str]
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
        raised = cast("dict[str, BaseException]", changed.run_deferred())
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
    changed: Any, path: list[str], package: str, group: list[str]
) -> dict[str, tuple[Origin | None, bool]]:
    """`_origins_of`, each name `("unknown", <why>)` where its lookups raise past it."""
    try:
        return _origins_of(changed, path, package, group)
    except (Exception, SystemExit) as exc:  # noqa: BLE001 - reported as a worker's import fails
        return dict.fromkeys(group, (_unknown(exc), False))


def _copied(facts: _Facts, changed: Any, path: list[str], package: str, group: list[str]) -> str:
    """The report of `group` a forked copy of this interpreter writes, of only what its own
    package's import reads."""
    facts.clear()
    return repr(facts.report(_answered(changed, path, package, group)))


def _apart(
    given: _Given,
    records: types.ModuleType,
    facts: _Facts,
    changed: Any,
    package: str,
    group: list[str],
    report_fd: int,
) -> tuple[dict[str, Any] | None, str]:
    """The report of `group`'s names, of `package`, from its import in a process of its own, a
    forked copy of this interpreter or, where another thread may run here, a new interpreter
    started as this one was (`_spawned`), which asks for an object's bytes through this one
    (`_Relay`); None, with why, where none came by its deadline (`_awaited`)."""
    until = min(cast("float", given.ends), time.monotonic() + given.group_s)
    if until <= time.monotonic():
        return None, "Pivot had no time left to import this package"
    relay = _Relay(given.changes) if given.changes.asks else None
    if _threads() == 1:
        return _forked(until, relay, _copied, facts, changed, given.path, package, group)
    # A fork copies a lock another thread holds as held, which its copy never frees; where the
    # threads cannot be counted, a native thread may hold one.
    ask = None if relay is None else relay.child
    asked = [HERE, str(len(group)), *group, *given.environment, *records.asking(given.records, ask)]
    return _spawned(
        report_fd, os.fsencode("\0".join([*asked, *given.path])), given.environ(), until, relay
    )


def _unknown(error: BaseException) -> Origin:
    return ("unknown", f"{type(error).__name__}: {error}")


def _threads() -> int | None:
    """The threads this process runs, as the kernel lists them, as CPython's own warning on a
    fork counts them; None where it lists none this process can read."""
    try:
        return len(os.listdir("/proc/self/task"))
    except OSError:
        return None


class _Relay:
    """The pipes a process this interpreter starts asks it for an object's bytes on: this
    interpreter passes each ask on to Pivot and reads each whole answer
    (`restored_records.RecordsBackend.relay`), so Pivot's pipes stay in step whatever becomes of
    that process."""

    def __init__(self, backend: Any) -> None:
        self.backend: Any = backend
        asks_read, asks_write = os.pipe()
        answers_read, answers_write = os.pipe()
        self._asks: int = asks_read
        self._answers: int = answers_write
        self.child: tuple[int, int] = (asks_write, answers_read)

    def in_copy(self) -> None:
        """In a forked copy: ask through the copy's ends from now on."""
        os.close(self._asks)
        os.close(self._answers)
        self.backend.ask_through(self.child)

    def served(self) -> tuple[int, int, Callable[[bytes], bytes]]:
        """Once the process started: its ends closed here; this interpreter's ends and how it
        answers an ask."""
        os.close(self.child[0])
        os.close(self.child[1])
        return self._asks, self._answers, self.backend.relay

    def close(self) -> None:
        for fd in (self._asks, self._answers, *self.child):
            os.close(fd)


def _spawned(
    report_fd: int,
    asked: bytes,
    environ: Mapping[str, str],
    until: float,
    relay: _Relay | None,
) -> tuple[dict[str, Any] | None, str]:
    """The report of a new interpreter, started as this one was (`sys.orig_argv`) in `environ`
    and its own process group, its descriptor `report_fd` a pipe of this one, once given `asked`
    on its standard input, its standard output discarded and its errors written where this
    one's go (`_awaited`)."""
    reports, report = os.pipe()
    inputs, given = os.pipe()
    command = [*sys.orig_argv[: len(sys.orig_argv) - len(sys.argv) + 1], *sys.argv[1:]]
    if relay is not None:
        for fd in relay.child:
            os.set_inheritable(fd, True)
    try:
        pid = os.posix_spawn(
            sys.executable,
            command,
            environ,
            file_actions=[
                (os.POSIX_SPAWN_DUP2, inputs, 0),
                (os.POSIX_SPAWN_OPEN, 1, os.devnull, os.O_WRONLY, 0),
                (os.POSIX_SPAWN_DUP2, report, report_fd),
            ],
            setpgroup=0,
        )
    except (OSError, ValueError) as exc:
        os.close(reports)
        os.close(given)
        if relay is not None:
            relay.close()
        return None, f"Pivot could not start a new interpreter ({type(exc).__name__}: {exc})"
    finally:
        os.close(inputs)
        os.close(report)
    served = None if relay is None else relay.served()
    return _awaited(pid, reports, until, "new interpreter", given, asked, served)


def _forked[**P](
    until: float,
    relay: _Relay | None,
    work: Callable[P, str],
    *args: P.args,
    **kwargs: P.kwargs,
) -> tuple[dict[str, Any] | None, str]:
    """The report whose text `work(*args, **kwargs)` gives in a forked copy of this process, in
    its own process group, so nothing it imports or changes reaches this one (`_awaited`). The
    copy ends with `os._exit`: neither this process's exit handlers nor the frames of its caller
    run there, and a thread its work left ends with it."""
    _flush()
    read, write = os.pipe()
    try:
        pid = os.fork()
    except OSError as exc:
        os.close(read)
        os.close(write)
        if relay is not None:
            relay.close()
        return None, f"Pivot could not fork this interpreter ({type(exc).__name__}: {exc})"
    if pid == 0:
        code = 1
        try:
            os.setpgid(0, 0)
            os.close(read)
            if relay is not None:
                relay.in_copy()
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
    os.close(write)
    # Also made here, so the group stands before this process can kill it.
    with contextlib.suppress(OSError):
        os.setpgid(pid, pid)
    return _awaited(
        pid, read, until, "forked copy", relay=None if relay is None else relay.served()
    )


def _flush() -> None:
    """Write out the buffers of this process's standard streams, so a fork copies none; a stream
    that cannot be flushed (one startup code closed) is left as it is."""
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(Exception):
            stream.flush()


def _awaited(
    pid: int,
    report: int,
    until: float,
    kind: str,
    given: int | None = None,
    asked: bytes = b"",
    relay: tuple[int, int, Callable[[bytes], bytes]] | None = None,
) -> tuple[dict[str, Any] | None, str]:
    """The report that the process `pid`, its process group's leader, writes to the pipe
    `report`, given `asked` on the pipe `given` as it reads it and its asks for an object's
    bytes answered on `relay` (the pipe it asks on, the one it reads answers from, and how an
    ask is answered): the `repr` of a report's dict, whole once the pipe ends or the process
    ended (a process it forked can hold the pipe open), or by the time `until`
    (`time.monotonic`). Then its group is killed, so no process its import started in that group
    outlives its answer or its deadline (one it put in a session of its own does), and it is
    waited for. None, with why, where no whole report came; `kind` names the process."""
    allowed = until - time.monotonic()
    chunks = list[bytes]()
    pending = dict[int, bytearray]()
    poller = select.poll()
    poller.register(report, select.POLLIN)
    if given is not None:
        pending[given] = bytearray(asked)
        os.set_blocking(given, False)
        poller.register(given, select.POLLOUT)
    asks = answers = None
    ask: Callable[[bytes], bytes] | None = None
    lines = bytearray()
    if relay is not None:
        asks, answers, ask = relay
        os.set_blocking(answers, False)
        poller.register(asks, select.POLLIN)
    ended = False
    try:
        while not ended and (wait := until - time.monotonic()) > 0:
            for fd, _event in poller.poll(min(wait, _EXIT_POLL_S) * 1000):
                if fd == report:
                    chunk = os.read(report, _CHUNK)
                    chunks.append(chunk)
                    ended = not chunk
                elif fd == asks:
                    chunk = os.read(fd, _CHUNK)
                    if not chunk:
                        poller.unregister(fd)
                    lines += chunk
                    while (
                        answers is not None and ask is not None and (end := lines.find(b"\n")) >= 0
                    ):
                        if answers not in pending:
                            pending[answers] = bytearray()
                            poller.register(answers, select.POLLOUT)
                        pending[answers] += ask(bytes(lines[:end]))
                        del lines[: end + 1]
                else:
                    left = pending[fd]
                    try:
                        del left[: os.write(fd, left)]
                    except BlockingIOError:
                        continue
                    except BrokenPipeError:
                        # It ended, or stopped reading: what it reported tells.
                        left.clear()
                    if not left:
                        del pending[fd]
                        poller.unregister(fd)
                        if given is not None and fd == given:
                            os.close(given)
                            given = None
            if not ended and os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT):
                ended = True
                chunks.extend(_drained(report))
    finally:
        for fd in (report, given, asks, answers):
            if fd is not None:
                os.close(fd)
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(pid, signal.SIGKILL)
        status = os.waitpid(pid, 0)[1]
    try:
        answer: object = ast.literal_eval(b"".join(chunks).decode())
    except (ValueError, SyntaxError, UnicodeDecodeError, MemoryError, RecursionError):
        answer = None
    if isinstance(answer, dict):
        return cast("dict[str, Any]", answer), ""
    if not ended:
        return None, f"Pivot ended this package's import, unfinished after {allowed:.0f} s"
    code = os.waitstatus_to_exitcode(status)
    ending = f"exit {code}" if code >= 0 else f"signal {-code}"
    return None, f"the {kind} that imported this package ended with no report ({ending})"


def _drained(fd: int) -> list[bytes]:
    """What the pipe `fd` holds now, read without waiting for more."""
    os.set_blocking(fd, False)
    chunks = list[bytes]()
    with contextlib.suppress(BlockingIOError):
        while chunk := os.read(fd, _CHUNK):
            chunks.append(chunk)
    return chunks
