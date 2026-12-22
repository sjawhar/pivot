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

import ast
import contextlib
import importlib.machinery
import os
import select
import signal
import sys
import time
import types
from typing import TYPE_CHECKING, cast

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

_BUILTIN_OR_FROZEN = ("built-in", "frozen")
# How long one package's import may run apart, and all of them together: the confirming
# interpreter writes its report before Pivot ends it (`view_finder.CHILD_TIMEOUT_S`, 120 s),
# with time left for the other packages after one whose import hangs.
_GROUP_S = 30.0
_REPORT_S = 100.0
# The most a read of a pipe takes at once: what a pipe holds by default.
_CHUNK = 65536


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
    imported it (by `site`, a `sitecustomize` or a `.pth` import line, or loky's own imports), else
    the origin of the spec an import would find (`find_spec`), or None when nothing would; and
    whether startup imported it, which no file the worker's `sys.path` reaches can then shadow.
    The module itself is not imported, but the package holding it is, as a worker's import of
    the module imports it first, and each module whose load `LazyLoader` deferred is then run
    (`restored_load.Overlay.run_deferred`): its `__init__` can extend its `__path__`
    (`pkgutil.extend_path`), and the module is searched in the path it left (`loaded_path`).
    Each package is imported apart, from the state startup left: in a forked copy of this
    interpreter, or, where another thread may run here, in a new interpreter started as this
    one was, in the environment this one started in. A package whose import raises anything,
    `SystemExit` included, gives its names `("unknown", <why>)`, as one whose process ends with
    no report or runs past its deadline (`_GROUP_S`) does: that process's group is killed, so
    nothing its import started outlives its answer, and the other packages are answered as
    without it, unless its deadline and theirs together pass this interpreter's (`_REPORT_S`).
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
    import, or by a module `LazyLoader` deferred, startup's included, which its answer runs.
    A name below a module whose deferred run raised has the origin `("unknown", <why>)`, as
    where its package's import raised. The same overlay serves the hidden-dependency probe. An
    error a finder raises is reported as an import's is. The report has its own descriptor
    because startup code may write to stdout.

    Input: NUL-separated fields, encoded with `os.fsencode`: the number of names, the names,
    the environment this interpreter started in (`environment_fields`), the changed entries
    (`restored_records.fields`), then the worker's search-path entries; all after the field
    `HERE` where every package is imported in this interpreter, as in a new interpreter this
    one starts.
    Output: `repr` of origins, actual observed answers keyed by operation and path (the bytes a
    read of the disk gave by their hash, `restored_load.read_answer`, which the parent checks
    against its own read), any operations whose answer changed during the imports, the platform
    limits the imports met (`restored_load.PLATFORM_LIMITS`), and the names whose package's
    import gave no report or did not run, whose answers no observed answer vouches for.
    Empty-overlay disk imports are observed too, so a cached confirmation is checked against the
    exact facts its interpreter read.
    """
    fields = os.fsdecode(sys.stdin.buffer.read()).split("\0")
    here = fields[0] == HERE
    if here:
        del fields[0]
    count = int(fields[0])
    names = fields[1 : count + 1]
    settings = count + 2 + int(fields[count + 1])
    environ = dict(entry.split("=", 1) for entry in fields[count + 2 : settings])
    section = iter(fields[settings:])
    changes = records.RecordsBackend.read(section, walk)
    path = list(section)
    given = fields[settings : len(fields) - len(path)]
    sys.path = path
    started = dict(sys.modules)
    observed = dict[tuple[str, str], object]()
    conflicts = set[tuple[str, str]]()
    unanswered = set[str]()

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
        raised = dict[str, Exception]()
        if package:
            try:
                importlib.import_module(package)
            except BaseException as exc:  # noqa: BLE001 - reported: it ends only this group
                failed = _unknown(exc)
            raised = cast("dict[str, Exception]", changed.run_deferred())
        notes = [why for _held, why in changed.unmodelled[start:]]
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

    def answered(package: str, group: list[str]) -> dict[str, tuple[Origin | None, bool]]:
        try:
            return origins_of(package, group)
        except BaseException as exc:  # noqa: BLE001 - reported: it ends only this group
            return dict.fromkeys(group, (_unknown(exc), False))

    def report(origins: dict[str, tuple[Origin | None, bool]]) -> dict[str, object]:
        return {
            "origins": origins,
            "observed": tuple(
                (op, found, answer) for (op, found), answer in sorted(observed.items())
            ),
            "conflicts": tuple(sorted(conflicts)),
            "platform_limits": list(restored.PLATFORM_LIMITS),
            "unanswered": tuple(sorted(unanswered)),
        }

    def merge(answer: dict[str, Any]) -> None:
        results.update(answer["origins"])
        for op, found, seen_answer in answer["observed"]:
            keep((op, found), seen_answer)
        conflicts.update(answer["conflicts"])
        restored.PLATFORM_LIMITS.extend(answer["platform_limits"])
        unanswered.update(answer["unanswered"])

    def apart(package: str, group: list[str]) -> str:
        # A copy reports only what its own group reads.
        observed.clear()
        conflicts.clear()
        restored.PLATFORM_LIMITS.clear()
        unanswered.clear()
        return repr(report(answered(package, group)))

    results = dict[str, tuple[Origin | None, bool]]()
    packages = dict[str, list[str]]()
    for name in names:
        module = started.get(name)
        if isinstance(module, types.ModuleType):
            results[name] = (of_module(module), True)
        else:
            packages.setdefault(name.rpartition(".")[0], []).append(name)
    changed.install(importlib.machinery.PathFinder)
    try:
        ends = time.monotonic() + _REPORT_S
        for package, group in packages.items():
            if here:
                results.update(answered(package, group))
                continue
            until = min(ends, time.monotonic() + _GROUP_S)
            if until <= time.monotonic():
                why = "Pivot had no time left to import this package"
                results.update(dict.fromkeys(group, (("unknown", why), False)))
                unanswered.update(group)
                continue
            if _threads() != 1:
                # A fork copies a lock another thread holds as held, which its copy never frees;
                # where the threads cannot be counted, a native thread may hold one.
                asked = [HERE, str(len(group)), *group, *fields[count + 1 : settings]]
                answer, why = _spawned(
                    os.fsencode("\0".join([*asked, *given, *path])), environ, until
                )
            else:
                answer, why = _forked(until, apart, package, group)
            if answer is None:
                results.update(dict.fromkeys(group, (("unknown", why), False)))
                unanswered.update(group)
                # A process that ended or was killed while it asked for an object's bytes can
                # leave the asks out of step.
                changes.stop_asking()
                given = records.unasked(given)
            else:
                merge(answer)
    finally:
        changed.close()
    with os.fdopen(report_fd, "w", encoding="utf-8") as written:
        written.write(repr(report(results)))


def _unknown(error: BaseException) -> Origin:
    return ("unknown", f"{type(error).__name__}: {error}")


def _threads() -> int | None:
    """The threads this process runs, as the kernel lists them, as CPython's own warning on a
    fork counts them; None where it lists none this process can read."""
    try:
        return len(os.listdir("/proc/self/task"))
    except OSError:
        return None


def _spawned(
    asked: bytes, environ: Mapping[str, str], until: float
) -> tuple[dict[str, Any] | None, str]:
    """The report of a new interpreter, started as this one was (`sys.orig_argv`) in `environ`
    and its own process group, but writing to a pipe of this one in place of its report's
    descriptor, once given `asked` on its standard input, its standard output discarded and its
    errors written where this one's go (`_awaited`)."""
    reports, report = os.pipe()
    inputs, given = os.pipe()
    os.set_inheritable(report, True)
    start = len(sys.orig_argv) - len(sys.argv) + 1
    command = [*sys.orig_argv[:start], *sys.argv[1:]]
    # The report's descriptor is the program's `sys.argv[2]` (`loaded_source._CONFIRM_PROGRAM`).
    command[start + 1] = str(report)
    try:
        pid = os.posix_spawn(
            sys.executable,
            command,
            environ,
            file_actions=[
                (os.POSIX_SPAWN_DUP2, inputs, 0),
                (os.POSIX_SPAWN_OPEN, 1, os.devnull, os.O_WRONLY, 0),
            ],
            setpgroup=0,
        )
    except OSError as exc:
        os.close(reports)
        os.close(given)
        return None, f"Pivot could not start a new interpreter ({type(exc).__name__}: {exc})"
    finally:
        os.close(inputs)
        os.close(report)
    return _awaited(pid, reports, until, "new interpreter", given, asked)


def _forked[**P](
    until: float, work: Callable[P, str], *args: P.args, **kwargs: P.kwargs
) -> tuple[dict[str, Any] | None, str]:
    """The report whose text `work(*args, **kwargs)` gives in a forked copy of this process, in
    its own process group, so nothing it imports or changes reaches this one (`_awaited`). The
    copy ends with `os._exit`: neither this process's exit handlers nor the frames of its caller
    run there, and a thread its work left ends with it."""
    _flush()
    read, write = os.pipe()
    pid = os.fork()
    if pid == 0:
        code = 1
        try:
            os.setpgid(0, 0)
            os.close(read)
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
    return _awaited(pid, read, until, "copy")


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
) -> tuple[dict[str, Any] | None, str]:
    """The report that the process `pid`, its process group's leader, writes to the pipe
    `report`, given `asked` on the pipe `given` as it reads it: the `repr` of a report's dict,
    read until the pipe ends or the time `until` (`time.monotonic`). Then its group is killed,
    so nothing a package's import started there outlives its answer or its deadline, and the
    process is waited for. None, with why, where no whole report came by then; `kind` names the
    process."""
    allowed = until - time.monotonic()
    chunks = list[bytes]()
    left = memoryview(asked)
    poller = select.poll()
    poller.register(report, select.POLLIN)
    if given is not None:
        os.set_blocking(given, False)
        poller.register(given, select.POLLOUT)
    ended = False
    try:
        while not ended and (wait := until - time.monotonic()) > 0:
            for fd, _event in poller.poll(wait * 1000):
                if fd == report:
                    chunk = os.read(report, _CHUNK)
                    chunks.append(chunk)
                    ended = not chunk
                    continue
                try:
                    left = left[os.write(fd, left) :]
                except BlockingIOError:
                    continue
                except BrokenPipeError:
                    # It closed its input or ended: what it reported tells.
                    left = left[:0]
                if not left:
                    poller.unregister(fd)
                    os.close(fd)
                    given = None
    finally:
        os.close(report)
        if given is not None:
            os.close(given)
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(pid, signal.SIGKILL)
        status = os.waitpid(pid, 0)[1]
    if not ended:
        return None, f"Pivot ended this package's import, unfinished after {allowed:.0f} s"
    try:
        answer: object = ast.literal_eval(b"".join(chunks).decode())
    except (ValueError, SyntaxError, UnicodeDecodeError, MemoryError, RecursionError):
        answer = None
    if isinstance(answer, dict):
        return cast("dict[str, Any]", answer), ""
    code = os.waitstatus_to_exitcode(status)
    ending = f"exit {code}" if code >= 0 else f"signal {-code}"
    return None, f"Pivot's {kind} of this interpreter gave no report ({ending})"
