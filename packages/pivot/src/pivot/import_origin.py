"""Where a module comes from, as a Pivot worker imports it by name.

A leaf: it imports nothing from pivot and only modules a loky worker has loaded before its
`sys.path` is set, so `loaded_source` can load it by its file in a new interpreter started as a
worker starts (`report_worker_origins`) without changing what that interpreter's startup left.

An origin is a tuple: `("file", <resolved path>)`, `("namespace", <resolved directories>...)`,
`("built-in",)`, `("frozen",)`, `("no file",)`, `("unknown", <why>)` when a finder raised, or
`("unmodelled", <why>)` where an interpreter Pivot starts ran a module whose loader reads what
Pivot cannot measure (`report_worker_origins`).
"""

from __future__ import annotations

import importlib.machinery
import marshal
import os
import sys
import types
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence
    from typing import Any

    # What a forked copy answers for one package's names (`report_worker_origins`): their
    # origins, the facts and conflicting facts its imports read, and the platform limits met.
    type Apart = tuple[
        dict[str, tuple[Origin | None, bool]],
        tuple[tuple[tuple[str, str], object], ...],
        tuple[tuple[str, str], ...],
        tuple[str, ...],
    ]

    type PathFinder = Callable[[str, list[str]], importlib.machinery.ModuleSpec | None]
    type MetaFinder = Callable[
        [object, str, list[str] | None], importlib.machinery.ModuleSpec | None
    ]
    # The directories a package found with a spec is searched in for its submodules.
    type PackagePath = Callable[[str, importlib.machinery.ModuleSpec], Sequence[str] | None]

type Origin = tuple[str, ...]

NO_FILE: Origin = ("no file",)

_BUILTIN_OR_FROZEN = ("built-in", "frozen")


def of_module(
    module: types.ModuleType, *, realpath: Callable[[str], str] = os.path.realpath
) -> Origin:
    """The loaded module's file or namespace directories, resolved where the caller reads."""
    file = file_of_module(module)
    if file is not None:
        return ("file", realpath(file))
    spec = getattr(module, "__spec__", None)
    if isinstance(spec, importlib.machinery.ModuleSpec) and (
        (origin := _built_in_or_frozen(spec)) is not None
    ):
        return origin
    path = getattr(module, "__path__", None)
    if path is not None:
        return _namespace(path, realpath)
    return NO_FILE


def file_of_module(module: types.ModuleType) -> str | None:
    """The file a loaded module comes from as its import located it, not resolved: its spec's
    location, else its `__file__`; None for a built-in or frozen module and for one with neither.
    `of_module` resolves it into a `("file", ...)` origin."""
    spec = getattr(module, "__spec__", None)
    if isinstance(spec, importlib.machinery.ModuleSpec):
        if _built_in_or_frozen(spec) is not None:
            return None
        if (file := file_of_spec(spec)) is not None:
            return file
    filename = getattr(module, "__file__", None)
    return filename if isinstance(filename, str) else None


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
    imported it (by `site`, a `sitecustomize` or a `.pth` import line, or loky's own imports), else
    the origin of the spec an import would find (`find_spec`), or None when nothing would; and
    whether startup imported it, which no file the worker's `sys.path` reaches can then shadow.
    The module itself is not imported, but the package holding it is, as a worker's import of
    the module imports it first, and each module whose load `LazyLoader` deferred is then run
    (`restored_load.Overlay.run_deferred`): its `__init__` can extend its `__path__`
    (`pkgutil.extend_path`), and the module is searched in the path it left (`loaded_path`).
    Each package is imported from the state startup left, so no name's answer depends on the
    other names asked: in a forked copy of this interpreter for every package but the last, or,
    where another thread runs here, in a new interpreter started as this one was.
    The paths the run's writes before the stage change, which this interpreter cannot see on
    the disk, are read by its imports as those writes leave them (`restored_load.Overlay`,
    through `restored`, over the records of `records`, with the walk of `walk` and the archive
    reader of `archive`, each loaded by its file), every file loader's read of such a path
    included (`pkgutil.get_data` too, and a read of a member of an archive those writes change,
    `importlib.resources` too, from the archive's bytes they leave). Any other file the code it
    runs reads itself, outside the import system (an `__init__` that opens a data file), is read
    as the disk stands before those writes: the accepted file-read case
    (`docs/concepts/caching.md`). A name whose package's import looks up or loads a module
    through a loader the overlay cannot measure (`restored_load.Overlay.unmodelled`) has the
    origin `("unmodelled", <why>)`. The same overlay serves the hidden-dependency probe. An
    error an import raises is reported as a finder's is. The report has its own descriptor
    because startup code may write to stdout.

    Input: NUL-separated fields, encoded with `os.fsencode`: the number of names, the names,
    the changed entries (`restored_records.fields`), then the worker's search-path entries.
    Output: `repr` of origins, actual observed answers keyed by operation and path (the bytes a
    read of the disk gave by their hash, `restored_load.read_answer`, which the parent checks
    against its own read), any operations whose answer changed during the imports, and the
    platform limits the imports met (`restored_load.PLATFORM_LIMITS`). Empty-overlay disk imports
    are observed too, so a cached confirmation is checked against the exact facts its
    interpreter read.
    """
    fields = os.fsdecode(sys.stdin.buffer.read()).split("\0")
    count = int(fields[0])
    names = fields[1 : count + 1]
    section = iter(fields[count + 1 :])
    changes = records.RecordsBackend.read(section, walk)
    path = list(section)
    given = fields[count + 1 : len(fields) - len(path)]
    sys.path = path
    started = dict(sys.modules)
    observed = dict[tuple[str, str], object]()
    conflicts = set[tuple[str, str]]()

    def keep(key: tuple[str, str], answer: object) -> None:
        if key not in observed:
            observed[key] = answer
        elif observed[key] != answer:
            conflicts.add(key)

    def observe(op: str, found: str, answer: object) -> None:
        keep((op, found), restored.read_answer(answer) if isinstance(answer, bytes) else answer)

    changed = restored.Overlay(changes, walk, archive, observe=observe)

    def origins_of(package: str, group: list[str]) -> dict[str, tuple[Origin | None, bool]]:
        start = len(changed.unmodelled)
        failed: Origin | None = None
        if package:
            try:
                importlib.import_module(package)
            except Exception as exc:  # noqa: BLE001 - an import's error is reported, not raised
                failed = ("unknown", f"{type(exc).__name__}: {exc}")
            changed.run_deferred()
        notes = [why for _held, why in changed.unmodelled[start:]]
        found = dict[str, tuple[Origin | None, bool]]()
        for name in group:
            origin = failed
            if failed is None:
                try:
                    spec = find_spec(
                        name, path, path_finder=changed.path_spec, package_path=loaded_path
                    )
                except Exception as exc:  # noqa: BLE001 - a finder's error is reported
                    origin = ("unknown", f"{type(exc).__name__}: {exc}")
                else:
                    origin = None if spec is None else of_spec(spec, realpath=changed.realpath)
            found[name] = (("unmodelled", min(notes)) if notes else origin, False)
        return found

    def origins_apart(package: str, group: list[str]) -> Apart:
        limits = len(restored.PLATFORM_LIMITS)
        return (
            origins_of(package, group),
            tuple(observed.items()),
            tuple(conflicts),
            tuple(restored.PLATFORM_LIMITS[limits:]),
        )

    results = dict[str, tuple[Origin | None, bool]]()
    packages = dict[str, list[str]]()
    for name in names:
        module = started.get(name)
        if isinstance(module, types.ModuleType):
            results[name] = (of_module(module), True)
        else:
            packages.setdefault(name.rpartition(".")[0], []).append(name)
    top = packages.pop("", [])
    groups = list(packages.items())
    reported = list[str]()
    changed.install(importlib.machinery.PathFinder)
    try:
        for package, group in groups[:-1]:
            if _threads() > 1:
                # A fork copies a lock another thread holds as held, which its copy never frees.
                asked = os.fsencode("\0".join([str(len(group)), *group, *given, *path]))
                reported.append(_new_interpreter_report(report_fd, asked))
                continue
            found, seen, met, limits = cast("Apart", _forked(origins_apart, package, group))
            results.update(found)
            for key, seen_answer in seen:
                keep(key, seen_answer)
            conflicts.update(met)
            restored.PLATFORM_LIMITS.extend(limits)
        results.update(origins_of("", top))
        for package, group in groups[-1:]:
            results.update(origins_of(package, group))
    finally:
        changed.close()
    if reported:
        # Imported once every name is answered, so no import the names ran found it loaded.
        import ast

        for text in reported:
            values = cast("dict[str, Any]", ast.literal_eval(text))
            results.update(values["origins"])
            for op, found, seen_answer in values["observed"]:
                keep((op, found), seen_answer)
            conflicts.update(values["conflicts"])
            restored.PLATFORM_LIMITS.extend(values["platform_limits"])
    with os.fdopen(report_fd, "w", encoding="utf-8") as report:
        report.write(
            repr(
                {
                    "origins": results,
                    "observed": tuple(
                        (op, found, answer) for (op, found), answer in sorted(observed.items())
                    ),
                    "conflicts": tuple(sorted(conflicts)),
                    "platform_limits": list(restored.PLATFORM_LIMITS),
                }
            )
        )


def _threads() -> int:
    """The threads this process runs: as the kernel lists them where it does, as CPython's own
    warning on a fork counts them, else its Python threads."""
    try:
        return len(os.listdir("/proc/self/task"))
    except OSError:
        return len(sys._current_frames())  # pyright: ignore[reportPrivateUsage] - each thread's frame, with no import of threading


def _new_interpreter_report(report_fd: int, asked: bytes) -> str:
    """The report a new interpreter, started as this one was (`sys.orig_argv`) but writing to a
    pipe of this one in place of `report_fd`, writes once asked `asked` on its standard input,
    its standard output discarded and its errors written where this one's go. Where it fails,
    this process exits as it did."""
    reports, report = os.pipe()
    inputs, given = os.pipe()
    os.set_inheritable(report, True)
    start = len(sys.orig_argv) - len(sys.argv) + 1
    command = [*sys.orig_argv[:start], *sys.argv[1:]]
    command[start - 1 + sys.argv.index(str(report_fd))] = str(report)
    try:
        pid = os.posix_spawn(
            sys.executable,
            command,
            os.environ,
            file_actions=[
                (os.POSIX_SPAWN_DUP2, inputs, 0),
                (os.POSIX_SPAWN_OPEN, 1, os.devnull, os.O_WRONLY, 0),
            ],
        )
    finally:
        os.close(inputs)
        os.close(report)
    with os.fdopen(given, "wb") as stdin:
        stdin.write(asked)
    with os.fdopen(reports, "rb") as read:
        text = read.read().decode()
    code = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
    if code > 0:
        raise SystemExit(code)
    if code < 0:
        raise SystemExit(f"Pivot's new interpreter ended by signal {-code}")
    return text


def _forked[**P](work: Callable[P, object], *args: P.args, **kwargs: P.kwargs) -> object:
    """What `work(*args, **kwargs)` returns in a forked copy of this process, so nothing it
    imports or changes reaches this one, given back marshalled through a pipe. Where `work`
    raises, the copy prints the error and this process exits as the copy did."""
    sys.stdout.flush()
    sys.stderr.flush()
    read, write = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(read)
        code = 0
        try:
            with os.fdopen(write, "wb") as given:
                result = work(*args, **kwargs)
                given.write(marshal.dumps(result))  # pyright: ignore[reportArgumentType] - a report holds only the literals marshal writes
        except BaseException as error:  # noqa: BLE001 - the copy ends here whatever ended its work
            sys.excepthook(type(error), error, error.__traceback__)
            code = 1
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            # Neither this process's exit handlers nor the frames of its caller run in the copy.
            os._exit(code)
    os.close(write)
    with os.fdopen(read, "rb") as given:
        data = given.read()
    code = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
    if code > 0:
        raise SystemExit(code)
    if code < 0:
        raise SystemExit(f"Pivot's copy of this interpreter ended by signal {-code}")
    return marshal.loads(data)
