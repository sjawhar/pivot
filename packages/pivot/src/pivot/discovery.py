from __future__ import annotations

import _imp
import contextlib
import dataclasses
import functools
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import itertools
import logging
import os
import pathlib
import py_compile
import site
import sys
import sysconfig
import types as _stdlib_types
import zipimport
from typing import TYPE_CHECKING, Final, NamedTuple, cast, override

import cloudpickle

from pivot import config, exceptions, fingerprint, hooks, loaded_source, metrics, project, types
from pivot import state_dir as state_dir_mod
from pivot.registry import PipelineLike, RegistryStageInfo
from pivot.storage import ownership
from pivot.storage import store as store_mod

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence
    from importlib.abc import PathEntryFinder

logger = logging.getLogger(__name__)

PIPELINE_PY_NAME: Final = "pipeline.py"


class DiscoveryError(Exception):
    """Error during pipeline discovery."""


class NotPivotPipelineError(DiscoveryError):
    """A pipeline.py whose ``pipeline`` variable is not a Pivot pipeline: it declares nothing."""


# Import machinery is process-global. This session record is the narrow ownership boundary:
# a new public discovery/load restores only modules and sys.path entries that the prior session
# displaced or inserted, while the active pipeline stays importable for fingerprinting/workers.
# The session's import hooks (its path hook and the module recorder) are installed only while a
# discovery imports: a discovery that returns, or fails, leaves CPython's import machinery as it
# found it.
_MISSING_MODULE = object()

# A cached bytecode file's flags word (PEP 552): bit 0 marks it hash-based, bit 1 has every
# import check that hash against the source.
_CHECKED_HASH_PYC_FLAGS: Final = 0b11


def _is_checked_hash_pyc(path: str) -> bool:
    """Whether ``path`` holds bytecode for this Python that every import checks by source hash."""
    try:
        with open(path, "rb") as cached:
            header = cached.read(8)
    except OSError:
        return False
    return (
        header[:4] == importlib.util.MAGIC_NUMBER
        and int.from_bytes(header[4:8], "little") == _CHECKED_HASH_PYC_FLAGS
    )


class _ProjectSourceLoader(importlib.machinery.SourceFileLoader):
    """Load a user-code file from bytecode checked against its source's content, not its mtime.

    CPython's default bytecode cache is checked only by the source's size and whole-second mtime,
    so an edit that keeps the size, made in the second the previous version was written and
    cached, imports the previous version's code. A checked-hash cache (PEP 552) is checked by the
    source's content on every import, by this process and by any other that imports the file.
    Other bytecode for the file is replaced with one before the import, or removed when Python
    is told not to write bytecode (``sys.dont_write_bytecode``), so no other process reads it.

    The file is compiled from source when the cache cannot be written (a read-only
    ``__pycache__``), when the source does not compile (which reports its syntax error), under
    ``sys.dont_write_bytecode``, and when Python is told never to check hash-based bytecode
    (``--check-hash-based-pycs never``). Its bytecode is replaced in that last case too: pivot's
    workers do not inherit the flag, and they read it.

    A library's file (``fingerprint.is_library_file``: its resolved path is a library's, pivot's
    own packages included, as a library package symlinked into the project root; or a file linked
    into ``site-packages`` that no editable distribution's RECORD lists, as uv's symlink link mode
    links each file into its cache, or a file whose chain of links reaches such a file) loads as
    CPython loads it, and its bytecode is left alone.

    Every other file's code comes from source bytes this loader read, and it records those bytes
    (``loaded_source.record``): a stage's fingerprint describes that code, which a worker receives
    by value, even when the file is edited after the import.
    """

    # The bytes the last ``get_data`` call read from this loader's source file.
    _source_read: bytes | None = None

    @override
    def get_data(self, path: str) -> bytes:
        data = super().get_data(path)
        if path == self.path:
            self._source_read = data
        return data

    @property
    def recorded_source(self) -> bytes | None:
        """The bytes this loader compiled or validated the checked-hash bytecode against."""
        return self._source_read

    @override
    def get_code(self, fullname: str) -> _stdlib_types.CodeType | None:
        source = self.get_filename(fullname)
        if fingerprint.is_library_file(source):
            return super().get_code(fullname)
        self._source_read = None
        code = self._user_code(fullname, source)
        data = self._source_read
        if data is None:
            # The import accepted bytecode without reading the source: another process replaced
            # the checked cache with one no import checks. Compile the source this loader reads.
            data = self.get_data(source)
            code = self.source_to_code(data, source)
        loaded_source.record(source, fullname, data)
        return code

    def _user_code(self, fullname: str, source: str) -> _stdlib_types.CodeType | None:
        """Compile ``source``, or load bytecode checked against the source bytes it reads."""
        cached = importlib.util.cache_from_source(source)
        if not _is_checked_hash_pyc(cached):
            if sys.dont_write_bytecode:
                with contextlib.suppress(OSError):
                    os.unlink(cached)
                return self.source_to_code(self.get_data(source), source)
            try:
                py_compile.compile(
                    source,
                    cfile=cached,
                    doraise=True,
                    invalidation_mode=py_compile.PycInvalidationMode.CHECKED_HASH,
                )
            except (py_compile.PyCompileError, OSError):
                return self.source_to_code(self.get_data(source), source)
        if _imp.check_hash_based_pycs == "never":
            return self.source_to_code(self.get_data(source), source)
        return super().get_code(fullname)


class _RecordingLoader(importlib.abc.Loader):
    """Wrap a non-Pivot loader so Pivot records the source of the code it runs, or records the
    module unreadable where it cannot show which code that is (`exec_module`)."""

    _loader: importlib.abc.Loader

    def __init__(self, loader: importlib.abc.Loader) -> None:
        self._loader = loader

    @override
    def create_module(
        self, spec: importlib.machinery.ModuleSpec
    ) -> _stdlib_types.ModuleType | None:
        create = getattr(self._loader, "create_module", None)
        return None if create is None else create(spec)

    @override
    def exec_module(self, module: _stdlib_types.ModuleType) -> None:
        spec = getattr(module, "__spec__", None)
        origin = getattr(spec, "origin", None)
        # Pivot trusts a module's recorded source only where the code that runs is the code it
        # read, and records every other loader's module unreadable, so a loader no one listed is
        # safe by default. For CPython's exact SourceFileLoader and a zip archive's `.py` member,
        # Pivot runs the source itself. SourceFileLoader may run a timestamp-valid old pyc, so the
        # checked-hash loader Pivot uses for every other user `.py` takes its place and records
        # the bytes it executes.
        if type(self._loader) is importlib.machinery.SourceFileLoader and isinstance(origin, str):
            loader = _ProjectSourceLoader(module.__name__, origin)
            loader.exec_module(module)
            loaded_source.record_loaded_module(module, loader.recorded_source)
            return
        data, reason = self._zip_source(origin)
        if data is not None and isinstance(origin, str):
            # A zip importer's `exec_module` searches the archive again, whatever the spec's
            # origin says (a finder may build the spec itself), and runs a matching `.pyc` member
            # before the `.py` one. Pivot compiles the member's bytes it read, as zipimport
            # compiles a source member (line endings normalized), and runs them: the bytes it
            # records are the code that runs, and no rewrite of the archive falls between the two.
            source = data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
            exec(compile(source, origin, "exec", dont_inherit=True), vars(module))
            loaded_source.record_loaded_module(module, data)
            return
        marker = loaded_source.record_marker(module.__name__)
        self._loader.exec_module(module)
        # A loader that wraps Pivot's own, as dd-trace-py's ModuleWatchdog wraps the loader it
        # finds on `sys.meta_path` (which holds Pivot's recorder), ran it inside: the record that
        # recorder made during this execution stands. It is readable where Pivot's loader compiled
        # the source, and unreadable, naming the real loader, where the recorder judged one it does
        # not trust. A record from before (an earlier import, under `importlib.reload`) does not
        # stand, nor the one a worker's import hook makes while the module's body imports a
        # submodule.
        if not loaded_source.recorded_since(module.__name__, marker):
            loaded_source.record_loaded_module(module, None, reason)

    def _zip_source(self, origin: object) -> tuple[bytes | None, str | None]:
        """The `.py` member a zip importer's module comes from, which Pivot compiles and runs
        itself, or None and why Pivot cannot trust the code this loader runs.

        A zip importer's own finder names the member it will run: a `.pyc` origin means it found
        a timestamp `.pyc` whose header matches the `.py` member's zip time (to within 1 s) and
        size, or a hash-based one it does not check or whose hash matches, and it runs that
        bytecode, which Pivot cannot show is the source's code. Any other loader may run cached
        bytecode, or text other than the source it gives, which Pivot cannot see: a
        `SourceFileLoader` subclass, a proxy around CPython's loader, or a loader that caches its
        own bytecode.
        """
        # Typed as `object`: typeshed's zipimporter is no `importlib.abc.Loader`.
        loader = cast("object", self._loader)
        if type(loader) is zipimport.zipimporter and isinstance(origin, str):
            if not origin.endswith(".py"):
                return None, (
                    f"its zip importer ran the bytecode member {origin} instead of compiling the "
                    + ".py source pivot reads, and pivot cannot show that bytecode is that "
                    + "source's code. Fix: remove the .pyc member from the archive, or accept "
                    + "the reruns"
                )
            try:
                return loader.get_data(origin), None
            except (ImportError, OSError):
                return None, f"its zip importer could not read {origin}"
        return None, (
            f"its loader, {type(loader).__module__}.{type(loader).__qualname__}, is not one "
            + "pivot can show runs the source it reads (pivot trusts only CPython's source file "
            + "loader and a zip archive's .py member, whose source it runs itself, and its own "
            + "loader inside another; any other loader may run cached bytecode, or text other "
            + "than its source). Fix: import the module without that loader, or accept the reruns"
        )

    def __getattr__(self, name: str) -> object:
        try:
            loader = object.__getattribute__(self, "_loader")
        except AttributeError as exc:
            raise AttributeError(name) from exc
        return getattr(loader, name)


class _RecordingFinder(importlib.abc.MetaPathFinder):
    """A meta-path front wrapper that replaces a found loader with `_RecordingLoader`."""

    @override
    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None = None,
        target: _stdlib_types.ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        for finder in tuple(sys.meta_path):
            if finder is self:
                continue
            find_spec = getattr(finder, "find_spec", None)
            if find_spec is None:
                continue
            spec = find_spec(fullname, path, target)
            if spec is not None:
                _record_spec_loader(spec)
                return spec
        return None


_recording_finder = _RecordingFinder()
_original_spec_from_file_location = importlib.util.spec_from_file_location
_wrapped_spec_from_file_location: object | None = None


def _should_record_origin(origin: str) -> bool:
    """Whether the recording finder should wrap this origin's loader: unless the origin is a
    library's file (``fingerprint.is_library_file``)."""
    try:
        return not fingerprint.is_library_file(origin)
    except OSError:
        return True


def _record_spec_loader(spec: importlib.machinery.ModuleSpec | None) -> None:
    """Replace a user-code spec's loader with ``_RecordingLoader``, so Pivot records the source
    the module is compiled from. Both seams the recorder installs decide here:
    ``_RecordingFinder.find_spec`` and the wrapped ``importlib.util.spec_from_file_location``.

    A loader without ``exec_module`` (PEP 302's ``load_module`` only, which CPython 3.13 still
    imports with an ``ImportWarning``) is left as it is: wrapped, the import would call the
    wrapper's ``exec_module`` and fail. Its module is judged as one no recorder saw compile.
    """
    if (
        spec is not None
        and spec.loader is not None
        and hasattr(spec.loader, "exec_module")
        and isinstance(spec.origin, str)
        and _should_record_origin(spec.origin)
        and not isinstance(spec.loader, (_ProjectSourceLoader, _RecordingLoader))
    ):
        spec.loader = _RecordingLoader(spec.loader)


def _install_module_recorder() -> None:
    """Install the module recorder: while a discovery imports, or for a worker's life."""
    global _wrapped_spec_from_file_location
    if _recording_finder in sys.meta_path:
        return

    def spec_from_file_location(
        name: str,
        location: str | os.PathLike[str] | None = None,
        *,
        loader: importlib.abc.Loader | None = None,
        submodule_search_locations: list[str] | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        spec = _original_spec_from_file_location(
            name,
            location,
            loader=loader,
            submodule_search_locations=submodule_search_locations,
        )
        _record_spec_loader(spec)
        return spec

    _wrapped_spec_from_file_location = spec_from_file_location
    sys.meta_path.insert(0, _recording_finder)
    importlib.util.spec_from_file_location = spec_from_file_location


def _uninstall_module_recorder() -> None:
    """Remove the module recorder when a discovery returns."""
    if _recording_finder in sys.meta_path:
        sys.meta_path.remove(_recording_finder)
    if importlib.util.spec_from_file_location is _wrapped_spec_from_file_location:
        importlib.util.spec_from_file_location = _original_spec_from_file_location


_project_finder_for = importlib.machinery.FileFinder.path_hook(
    (importlib.machinery.ExtensionFileLoader, importlib.machinery.EXTENSION_SUFFIXES),
    (_ProjectSourceLoader, importlib.machinery.SOURCE_SUFFIXES),
    (importlib.machinery.SourcelessFileLoader, importlib.machinery.BYTECODE_SUFFIXES),
)


def _holds_user_code(path: str, root: pathlib.Path) -> bool:
    """Whether import path entry ``path`` is a directory of code fingerprinting treats as the
    user's, imported through ``_ProjectSourceLoader``.

    That is every directory but a library's (``fingerprint.is_library_path``, which counts the
    stdlib even when the interpreter lives under the root), minus, under the project root, the
    library and tooling directories discovery skips. A stage's module outside the root, as a
    package installed from a source checkout, is user code. A directory is judged resolved, not
    by ``fingerprint.is_library_file``'s rule for a linked file: uv's symlink link mode links each
    installed file and keeps ``site-packages`` and the directories in it real.
    """
    try:
        resolved = pathlib.Path(path or ".").resolve()
    except OSError:
        return False
    if fingerprint.is_library_path(resolved):
        return False
    if not resolved.is_relative_to(root):
        return True
    return _SCAN_EXCLUDE_DIRS.isdisjoint(resolved.relative_to(root).parts)


def _project_path_hook(root: pathlib.Path) -> Callable[[str], PathEntryFinder]:
    """A ``sys.path_hooks`` entry that imports user code with ``_ProjectSourceLoader`` and
    declines every other path entry."""

    def hook(path: str) -> PathEntryFinder:
        if not _holds_user_code(path, root):
            raise ImportError(f"{path} holds no user code")
        return _project_finder_for(path)

    return hook


def _forget_user_code_finders(root: pathlib.Path) -> None:
    """Drop the import finders cached for user-code directories, so the next import from one
    asks ``sys.path_hooks`` again."""
    for entry in list(sys.path_importer_cache):
        if _holds_user_code(entry, root):
            del sys.path_importer_cache[entry]


def _install_path_hook(root: pathlib.Path) -> Callable[[str], PathEntryFinder]:
    """Import user code through ``_ProjectSourceLoader`` from now on; return the hook."""
    _install_module_recorder()
    path_hook = _project_path_hook(root)
    sys.path_hooks.insert(0, path_hook)
    _forget_user_code_finders(root)
    importlib.invalidate_caches()
    return path_hook


@dataclasses.dataclass
class _ImportSession:
    root: pathlib.Path
    path_entry: str
    caller_path_entries: list[tuple[int, str]]
    preexisting_root_modules: dict[str, _stdlib_types.ModuleType]
    path_hook: Callable[[str], PathEntryFinder]
    # Whether each module file lies under root; every scan of sys.modules shares one resolve.
    file_under_root: dict[str, bool] = dataclasses.field(default_factory=dict)
    owned_modules: dict[str, _stdlib_types.ModuleType] = dataclasses.field(default_factory=dict)
    displaced_modules: dict[str, object] = dataclasses.field(default_factory=dict)
    preexisting_pickle_by_value_modules: set[str] = dataclasses.field(default_factory=set)
    pickle_by_value_modules: dict[str, _stdlib_types.ModuleType] = dataclasses.field(
        default_factory=dict
    )
    selected_from: pathlib.Path | None = None


_import_session: _ImportSession | None = None


def _remove_import_hooks(session: _ImportSession) -> None:
    """Give imports CPython's machinery back: drop the session's path hook, the finders it cached
    and the module recorder. The session's modules, sys.path entry and records stay."""
    if session.path_hook in sys.path_hooks:
        sys.path_hooks.remove(session.path_hook)
    _forget_user_code_finders(session.root)
    importlib.invalidate_caches()
    _uninstall_module_recorder()


def _end_import_session(session: _ImportSession) -> None:
    """Remove session-owned imports and restore modules/sys.path displaced for it."""
    for module_name, module in session.owned_modules.items():
        if sys.modules.get(module_name) is module:
            sys.modules.pop(module_name, None)
    for module_name, module in session.pickle_by_value_modules.items():
        if module_name in session.preexisting_pickle_by_value_modules:
            continue
        with contextlib.suppress(ValueError):
            cloudpickle.unregister_pickle_by_value(module)
    for module_name, previous in session.displaced_modules.items():
        if isinstance(previous, _stdlib_types.ModuleType):
            sys.modules[module_name] = previous
        else:
            sys.modules.pop(module_name, None)
    if session.path_entry in sys.path:
        sys.path.remove(session.path_entry)
    for index, entry in session.caller_path_entries:
        sys.path.insert(min(index, len(sys.path)), entry)
    _remove_import_hooks(session)
    loaded_source.prune()


def _close_import_session(session: _ImportSession) -> None:
    """End ``session``, and forget it when it is the current one."""
    global _import_session
    _end_import_session(session)
    if _import_session is session:
        _import_session = None


def _start_import_session(
    root: pathlib.Path, *, selected_from: pathlib.Path | None = None
) -> _ImportSession:
    """Start a fresh root import session, restoring the previous session first."""
    global _import_session
    if _import_session is not None:
        _end_import_session(_import_session)
    root = root.resolve()
    file_under_root = dict[str, bool]()
    # A snapshot: another thread can import while this one starts a session (a watch reload runs
    # discovery on a worker thread while the event loop, the TUI and the RPC server run).
    held = list(sys.modules.items())
    loaded_source.note_held_modules(held)
    preexisting_root_modules = {
        module_name: module
        for module_name, module in held
        if _module_is_under_root(module, root, file_under_root)
    }
    root_str = str(root)
    caller_path_entries = [
        (index, entry) for index, entry in enumerate(sys.path) if entry == root_str
    ]
    for index, _entry in reversed(caller_path_entries):
        del sys.path[index]
    sys.path.insert(0, root_str)
    _import_session = _ImportSession(
        root,
        root_str,
        caller_path_entries,
        preexisting_root_modules,
        # User code imports through _ProjectSourceLoader while the discovery imports.
        _install_path_hook(root),
        file_under_root,
        preexisting_pickle_by_value_modules=cloudpickle.list_registry_pickle_by_value(),
        selected_from=selected_from,
    )
    return _import_session


def import_session_root() -> pathlib.Path | None:
    """The project root of the import session the last discovery started, if it lasts."""
    return None if _import_session is None else _import_session.root


def has_explicit_project_selection(root: pathlib.Path, cwd: pathlib.Path) -> bool:
    """Whether the live import session explicitly selected root from this cwd."""
    session = _import_session
    return session is not None and session.root == root and session.selected_from == cwd


# Modules Pivot imports in a worker only when it first uses them, so the coordinator may not hold
# them yet, or may hold the project's own module of that name: pandas and numpy at a loader's
# first read of them (`loaders._ImportedAtFirstRead`), matplotlib when `loaders.MatplotlibFigure`
# saves a figure, numpy before each stage (`worker._set_deterministic_seeds`) and joblib around
# each stage (`worker._execute_with_joblib_protection`).
_FIRST_USE_MODULES: Final = frozenset({"pandas", "numpy", "joblib", "matplotlib"})

# Python never imports the main module by name, so no project file replaces it in a worker.
_MAIN_MODULE_NAMES: Final = frozenset({"__main__", "__mp_main__"})


class _HiddenDependency(NamedTuple):
    """A top-level file or folder of a project (``entry``, a folder written ``name/``) that a
    worker would import in place of module ``module``, which Pivot's workers import from
    ``location`` (a file, or a namespace package's directory)."""

    entry: str
    module: str
    location: str


@functools.cache
def _site_dirs() -> tuple[str, ...]:
    """This interpreter's site-packages directories, the user's included."""
    return (*site.getsitepackages(), site.getusersitepackages())


@functools.cache
def _library_dirs() -> tuple[pathlib.Path, ...]:
    """The directories that hold libraries, resolved: the standard library's and the
    site-packages directories (``_site_dirs``)."""
    paths = sysconfig.get_paths()
    names = (paths["stdlib"], paths["platstdlib"], *_site_dirs())
    return tuple(dict.fromkeys(pathlib.Path(name).resolve() for name in names))


def refuse_hidden_dependencies(root: pathlib.Path) -> None:
    """Refuse project root ``root`` when a top-level file or folder in it would replace a module
    Pivot's workers import: raise ``exceptions.HiddenDependencyError``, which names each one.

    Discovery puts the project root first on the import path, and a worker starts with the
    coordinator's import path (loky), then imports ``pivot.executor.core`` and what it needs.
    So a root ``yaml/`` or ``random.py`` would replace PyYAML or the standard library's
    ``random`` in the worker, which then fails at start with an error that does not name the
    file. The coordinator imported those modules before discovery, so it never sees the
    project's.

    A top-level name ``N`` of the root is a candidate when the default path finder would import
    it from there: a file named ``N`` plus an import suffix (``importlib.machinery.all_suffixes``:
    source, bytecode or extension module), or a folder ``N`` holding a file ``__init__`` plus
    such a suffix, symbolic links followed. A folder without one is only a namespace portion,
    which Python passes over for the installed module, and nothing below the top level is a
    candidate.

    A candidate is refused when ``N`` names a module Pivot uses:

    - a module this process holds under ``N`` from a library directory (``_library_dirs``: the
      standard library's or a site-packages directory, one in the project's own ``.venv``
      included), except a built-in or frozen one, whose finders run before the path finder (a
      root ``time.py`` replaces nothing), and the main module, never imported by name;
    - ``pivot`` itself, wherever it is installed;
    - a module Pivot imports only at first use (``_FIRST_USE_MODULES``) that a site-packages
      directory holds, whatever this process holds under that name.

    An ``OSError`` from listing the root propagates: Pivot starts no worker it could not check.
    """
    hidden = _hidden_dependencies(root, sys.modules, _library_dirs(), _site_dirs())
    if hidden:
        raise exceptions.HiddenDependencyError(_hidden_dependency_message(root, hidden))


def _hidden_dependencies(
    root: pathlib.Path,
    held: Mapping[str, object],
    library_dirs: Sequence[pathlib.Path],
    site_dirs: Sequence[str],
) -> list[_HiddenDependency]:
    """The top-level files and folders of ``root`` that ``refuse_hidden_dependencies`` refuses,
    by entry name, for a process that holds the modules ``held`` and has the resolved library
    directories ``library_dirs`` and the site-packages directories ``site_dirs``."""
    suffixes = importlib.machinery.all_suffixes()
    with os.scandir(root) as listing:
        entries = sorted(listing, key=lambda entry: entry.name)
    hidden = list[_HiddenDependency]()
    for entry in entries:
        module, is_file = _top_level_module_name(entry.name, suffixes)
        if not module or "." in module:
            continue
        location = _used_module_location(module, held, library_dirs, site_dirs)
        if location is None or not _is_importable(entry.path, is_file, suffixes):
            continue
        shown = entry.name if is_file else f"{entry.name}/"
        hidden.append(_HiddenDependency(shown, module, location))
    return hidden


def _top_level_module_name(name: str, suffixes: Sequence[str]) -> tuple[str, bool]:
    """The module name the path finder would import root entry ``name`` as, and whether as a
    module file: ``name`` without the import suffix it ends with, else ``name`` itself, as a
    package folder. Of two suffixes that end one name (``.so`` and
    ``.cpython-313-x86_64-linux-gnu.so``), only the longer leaves a name without a dot."""
    for suffix in suffixes:
        module = name.removesuffix(suffix)
        if module != name and module and "." not in module:
            return module, True
    return name, False


def _is_importable(path: str, is_file: bool, suffixes: Sequence[str]) -> bool:
    """Whether the path finder imports root entry ``path`` as a module (``is_file``) or as a
    regular package; stat follows symbolic links, and an entry it cannot stat is neither."""
    if is_file:
        return os.path.isfile(path)
    return any(os.path.isfile(os.path.join(path, f"__init__{suffix}")) for suffix in suffixes)


def _used_module_location(
    name: str,
    held: Mapping[str, object],
    library_dirs: Sequence[pathlib.Path],
    site_dirs: Sequence[str],
) -> str | None:
    """The file, or namespace directory, of the module Pivot's workers import as top-level
    module ``name``, or None when they import none by that name (``refuse_hidden_dependencies``).
    """
    if name in _MAIN_MODULE_NAMES:
        return None
    module = held.get(name)
    if name == "pivot":
        return cast("str | None", getattr(module, "__file__", None))
    location = None if module is None else _library_location(module, library_dirs)
    if location is not None or name not in _FIRST_USE_MODULES:
        return location
    # Not `importlib.util.find_spec`: it searches the import path, where the root comes first.
    spec = importlib.machinery.PathFinder.find_spec(name, site_dirs)
    if spec is None:
        return None
    return spec.origin or next(iter(spec.submodule_search_locations or ()), None)


def _library_location(module: object, library_dirs: Sequence[pathlib.Path]) -> str | None:
    """Where held module ``module`` lies in a library directory: its file, or the first
    directory of a namespace package's path that does. None for a built-in or frozen module,
    for one outside every library directory, and for one with neither a file nor a path
    (Cython's ``cython_runtime``). A directory is judged resolved, a file by its directory: uv's
    symlink link mode links each installed file into its cache."""
    loader = getattr(getattr(module, "__spec__", None), "loader", None)
    if loader in (importlib.machinery.BuiltinImporter, importlib.machinery.FrozenImporter):
        return None
    file = getattr(module, "__file__", None)
    if isinstance(file, str):
        places = [(file, pathlib.Path(file).parent)]
    else:
        path = cast("Iterable[object] | None", getattr(module, "__path__", None))
        if path is None:
            return None
        places = [(entry, pathlib.Path(entry)) for entry in path if isinstance(entry, str)]
    for shown, directory in places:
        resolved = directory.resolve()
        if any(resolved.is_relative_to(library) for library in library_dirs):
            return shown
    return None


def _hidden_dependency_message(root: pathlib.Path, hidden: Sequence[_HiddenDependency]) -> str:
    """The text of ``exceptions.HiddenDependencyError`` for ``hidden``, found in ``root``."""
    replaced = "; ".join(
        f"{item.entry} would replace module '{item.module}' ({item.location})" for item in hidden
    )
    return (
        f"The project at {root} has files or folders at its top level named like modules "
        + f"Pivot's workers import: {replaced}. Pivot's workers start with the project root "
        + "first on their import path, so they would import the project's file or folder in "
        + "place of each of these modules. Rename each of these files or folders."
    )


def install_user_code_loader(root: str) -> None:
    """Import user code through ``_ProjectSourceLoader`` in this process from now on, and record
    the source of every user module another loader loads (the module recorder), as a discovery
    for ``root`` does while it imports: the initializer of each worker (``executor.core``), for
    the worker's life.

    A worker imports user code by name: a stage's module that discovery could not send by
    value (one outside the root, or under it in a ``src`` layout) and any module a stage body
    imports.
    """
    _install_path_hook(pathlib.Path(root))


def _displace_module(module_name: str, session: _ImportSession) -> None:
    """Save one host module before session code claims its name."""
    if module_name in session.displaced_modules:
        return
    session.displaced_modules[module_name] = sys.modules.get(module_name, _MISSING_MODULE)
    sys.modules.pop(module_name, None)


def _module_is_under_root(
    module: _stdlib_types.ModuleType, root: pathlib.Path, file_under_root: dict[str, bool]
) -> bool:
    """Whether a regular or namespace project module is loaded from this project root.

    Libraries are never project modules, even from a virtualenv inside the root: a session
    removes the modules it owns, and some extensions (numpy's) cannot be imported twice.
    ``file_under_root`` memoizes the verdict per module file for this root.
    """
    if not fingerprint.is_user_code(module):
        return False
    module_file = getattr(module, "__file__", None)
    if isinstance(module_file, str):
        if (verdict := file_under_root.get(module_file)) is None:
            try:
                verdict = pathlib.Path(module_file).resolve().is_relative_to(root)
            except (OSError, ValueError):
                verdict = False
            file_under_root[module_file] = verdict
        return verdict
    module_paths = getattr(module, "__path__", ())
    try:
        return any(pathlib.Path(path).resolve().is_relative_to(root) for path in module_paths)
    except (OSError, TypeError, ValueError):
        return False


def _module_name_matches_root_path(
    module_name: str,
    module: _stdlib_types.ModuleType,
    root: pathlib.Path,
) -> bool:
    """Return whether a module's dotted name maps directly to a path below root."""
    parts = module_name.split(".")
    module_file = getattr(module, "__file__", None)
    if isinstance(module_file, str):
        resolved = pathlib.Path(module_file).resolve()
        return resolved in {
            root.joinpath(*parts).with_suffix(".py"),
            root.joinpath(*parts, "__init__.py"),
        }
    module_paths = getattr(module, "__path__", ())
    return any(pathlib.Path(path).resolve() == root.joinpath(*parts) for path in module_paths)


def _track_root_modules(session: _ImportSession) -> None:
    """Track all current user imports under root so the next session can remove them."""
    for module_name, module in list(sys.modules.items()):
        if not _module_is_under_root(module, session.root, session.file_under_root):
            continue
        if session.preexisting_root_modules.get(module_name) is not module:
            session.owned_modules[module_name] = module
        if (
            _module_name_matches_root_path(module_name, module, session.root)
            and module_name not in session.preexisting_pickle_by_value_modules
            and module_name not in session.pickle_by_value_modules
        ):
            cloudpickle.register_pickle_by_value(module)
            session.pickle_by_value_modules[module_name] = module


def _module_name_for_path(path: pathlib.Path, root: pathlib.Path) -> str:
    """Return the stable dotted module name for a pipeline.py path below root."""
    try:
        relative_path = path.resolve().relative_to(root)
    except ValueError as exc:
        raise DiscoveryError(f"Pipeline {path} is outside import root {root}") from exc
    return ".".join(relative_path.with_suffix("").parts)


def _ensure_parent_modules(module_name: str, session: _ImportSession) -> None:
    """Make root-relative parents available, displacing unrelated same-named packages."""
    parts = module_name.split(".")
    for index in range(1, len(parts)):
        parent_name = ".".join(parts[:index])
        parent_dir = session.root.joinpath(*parts[:index])
        existing = sys.modules.get(parent_name)
        if isinstance(existing, _stdlib_types.ModuleType) and _module_is_under_root(
            existing, session.root, session.file_under_root
        ):
            continue
        if existing is not None:
            _displace_module(parent_name, session)
        init_file = parent_dir / "__init__.py"
        if init_file.is_file():
            parent = importlib.import_module(parent_name)
        else:
            parent = _stdlib_types.ModuleType(parent_name)
            parent.__path__ = [str(parent_dir)]  # type: ignore[attr-defined] - package marker
            parent.__package__ = parent_name
            spec = importlib.machinery.ModuleSpec(parent_name, loader=None, is_package=True)
            spec.submodule_search_locations = [str(parent_dir)]
            parent.__spec__ = spec
            sys.modules[parent_name] = parent
        session.owned_modules[parent_name] = parent


def _rollback_import_attempt(
    session: _ImportSession,
    owned_before: set[str],
    displaced_before: set[str],
    pickle_by_value_before: set[str],
) -> None:
    """Undo root modules and collisions created by one failed pipeline import."""
    _track_root_modules(session)
    for module_name in set(session.pickle_by_value_modules) - pickle_by_value_before:
        module = session.pickle_by_value_modules.pop(module_name)
        if module_name not in session.preexisting_pickle_by_value_modules:
            with contextlib.suppress(ValueError):
                cloudpickle.unregister_pickle_by_value(module)
    for module_name in set(session.owned_modules) - owned_before:
        module = session.owned_modules.pop(module_name)
        if sys.modules.get(module_name) is module:
            sys.modules.pop(module_name, None)
    for module_name in set(session.displaced_modules) - displaced_before:
        previous = session.displaced_modules.pop(module_name)
        if isinstance(previous, _stdlib_types.ModuleType):
            sys.modules[module_name] = previous
        else:
            sys.modules.pop(module_name, None)


def _require_project_state(pipeline: PipelineLike, project_root: pathlib.Path) -> None:
    """Refuse a pipeline whose stages keep state outside the project configuration, or whose
    workspace paths lie inside a cache in the project.

    Inputs and outputs resolve against the project root, but ``root=`` moves a stage's lock
    files and half its StateDB, so a ``root=`` other than the project root splits one stage's
    state across two directories. Stages from another pipeline carry that pipeline's root.
    While the project config cannot be read or its state directory cannot be used, stages keep
    0.5.2's ``.pivot`` (``state_dir.state_dir_or_default``), and that is what is checked.
    """
    advice = (
        "but a pipeline always uses the project's .pivot and data/ (with state in its configured "
        + f"directory; {project_root}); remove root="
    )
    if pipeline.root.resolve() != project_root:
        raise exceptions.PipelineConfigError(
            f"Pipeline '{pipeline.name}' sets root={pipeline.root}, {advice}"
        )
    expected_state_dir = state_dir_mod.state_dir_or_default(project_root).resolve()
    for stage_name in pipeline.list_stages():
        state_dir = pipeline.get_stage(stage_name)["state_dir"]
        if state_dir is not None and state_dir.resolve() != expected_state_dir:
            raise exceptions.PipelineConfigError(
                f"Stage '{stage_name}' comes from a pipeline that sets root={state_dir.parent}, "
                + advice
            )
    refuse_cache_overlaps(pipeline, project_root)


def refuse_cache_overlaps(pipeline: PipelineLike, project_root: pathlib.Path) -> None:
    """Refuse a pipeline whose workspace paths a cache in the project would hide
    (``config.refuse_workspace_paths_in_cache``): each stage output and pipeline input, and for
    each mapped stage, whose instances exist only once a run expands it, where every instance
    output is placed with its key left open (``store.instance_placement``).

    Raises:
        exceptions.PipelineConfigError: As the other refusals of a pipeline do, naming the cache
            and each path it overlaps.
    """
    workspace = store_mod.WorkspaceStore(
        project_root=project_root,
        pipeline_name=pipeline.name,
        input_bindings=pipeline.input_bindings,
    )
    # Lazy: a cache that keeps no ignore file of its own (the default) reads none of them.
    outputs = (
        (f"the output of stage '{stage_name}'", workspace.resolve_display_path(out))
        for stage_name in pipeline.list_stages()
        for out in pipeline.get_stage(stage_name)["outs"]
    )
    inputs = (
        (f"the pipeline input '{name}'", pathlib.Path(path))
        for name, path in pipeline.input_bindings.items()
    )
    instances = (
        (
            f"the outputs of the instances of mapped stage '{name}'",
            store_mod.instance_placement(name, out),
        )
        for name in pipeline.list_templates()
        for out in pipeline.get_template(name)["info"]["outs"]
    )
    try:
        config.refuse_workspace_paths_in_cache(
            itertools.chain(outputs, inputs), project_root, instances=instances
        )
    except exceptions.ConfigError as exc:
        raise exceptions.PipelineConfigError(str(exc)) from exc


def require_project_roots(pipeline: PipelineLike, project_root: pathlib.Path) -> None:
    """Refuse a pipeline given to the library, or one it includes, whose ``root=`` is not the
    project root: its stages' locks would sit in that root's state directory, where no
    collection of this project reads them. Discovery refuses the same pipeline as it loads
    (``_require_project_state``). The roots are the ones the pipeline recorded when it loaded
    (``resolved_state_dirs``); ``require_current_state_dirs`` checks their directories.
    """
    for root in (pipeline.root, *pipeline.resolved_state_dirs):
        if root.resolve() != project_root:
            raise exceptions.PipelineConfigError(
                f"Pipeline '{pipeline.name}' or a pipeline it includes sets root={root}, but a "
                + f"pipeline always uses the project's .pivot and data/ ({project_root}); "
                + "remove root="
            )


# What a library caller does when ``require_current_state_dirs`` refuses its pipeline.
_RELOAD_THE_PIPELINE = (
    "Load the pipeline again (discover_pipeline(), or import pipeline.py again) and run that"
)


def require_current_state_dirs(pipeline: PipelineLike, remedy: str = _RELOAD_THE_PIPELINE) -> None:
    """Refuse a pipeline whose state directory, as it recorded it when it loaded
    (``resolved_state_dirs``), is not the one its project's ``core.state_dir`` names now.

    Its stages' locks would go on to the directory it loaded with, while `pivot gc` reads the
    project's current one (and its ``.pivot``), so those locks would name objects no collection
    keeps. That happens after an edit of ``core.state_dir``, of a symbolic link it names, or of
    whether the path it names can be used. The refusal ends with ``remedy``: a library caller
    loads the pipeline again; a watch session reloads it (``Engine``).
    """
    for root, recorded in pipeline.resolved_state_dirs.items():
        loaded_with = state_dir_mod.resolved_state_dir(root, recorded)
        current = state_dir_mod.resolved_state_dir(root, state_dir_mod.current_resolution(root))
        if loaded_with != current:
            raise exceptions.PipelineConfigError(
                f"Pipeline '{pipeline.name}' was loaded when the project at {root} kept its state "
                + f"in {loaded_with}, and its core.state_dir now names {current}: its runs would "
                + f"record their stages where no `pivot gc` reads them. {remedy}"
            )


def require_current_source_files(
    pipeline: PipelineLike, remedy: str = _RELOAD_THE_PIPELINE
) -> None:
    """Do not certify old loaded code with source records from a later import session."""
    from pivot.compose import Pipeline

    if isinstance(pipeline, Pipeline) and (
        changed := loaded_source.changed_files(pipeline.source_files)
    ):
        raise exceptions.PipelineConfigError(
            f"Pipeline '{pipeline.name}' holds code from an older load of {', '.join(changed)}. "
            + f"Running it would record a fingerprint of different code. {remedy}"
        )


def find_config_in_dir(directory: pathlib.Path) -> pathlib.Path | None:
    """Find the pipeline config file in a directory.

    Returns the path to pipeline.py if found.
    Returns None if not found.
    """
    pipeline_path = directory / PIPELINE_PY_NAME
    if pipeline_path.is_file():
        return pipeline_path
    return None


def discover_pipeline(
    project_root: pathlib.Path | None = None,
    *,
    all_pipelines: bool = False,
    strict_all: bool = False,
    on_load_failure: Callable[[], None] | None = None,
) -> PipelineLike | None:
    """Discover and return Pipeline from pipeline.py.

    Looks for pipeline config in this order:
    1. Current working directory (if within project root)
    2. Project root

    In each location, checks for:
    - pipeline.py - looks for `pipeline` variable (Pipeline instance)

    When all_pipelines=True, discovers ALL pipeline config files in the project,
    loads each, and merges them into a single Pipeline via include(). The combined
    pipeline contains stages from all discovered pipelines, each retaining its
    original state_dir.

    Args:
        project_root: Override project root (default: auto-detect)
        all_pipelines: If True, discover and combine all pipelines in project.
        strict_all: If True, fail instead of skipping an un-loadable pipeline when discovering
            all pipelines.
        on_load_failure: Called for each failed load skipped during non-strict all discovery.

    Returns:
        Pipeline instance, or None if nothing found

    Raises:
        DiscoveryError: If discovery fails, or if both config types exist

    One state-directory record covers the whole discovery (``state_dir.entry_invocation``):
    the exclusion of the state directory, the pipeline's load, the cache entries the import
    produces and the check of its stages all read one resolution of ``core.state_dir``.
    """
    with state_dir_mod.entry_invocation(), hooks.around_load():
        return _discover_pipeline(
            project_root,
            all_pipelines=all_pipelines,
            strict_all=strict_all,
            on_load_failure=on_load_failure,
        )


def _discover_pipeline(
    project_root: pathlib.Path | None,
    *,
    all_pipelines: bool,
    strict_all: bool,
    on_load_failure: Callable[[], None] | None,
) -> PipelineLike | None:
    _t = metrics.start()
    session: _ImportSession | None = None
    loaded = False
    try:
        try:
            root = (project_root or project.get_project_root()).resolve()
            cwd = pathlib.Path.cwd().resolve()
        except OSError as e:
            raise DiscoveryError(f"Failed to resolve paths: {e}") from e
        selected_from = (
            cwd if project_root is not None or has_explicit_project_selection(root, cwd) else None
        )
        session = _start_import_session(root, selected_from=selected_from)

        if all_pipelines:
            result = _discover_all_pipelines(
                root, session, strict=strict_all, on_load_failure=on_load_failure
            )
            if result is not None:
                _require_project_state(result, root)
            loaded = result is not None
            return result
        # Check cwd first if it's within project root but not the root itself
        config_path: pathlib.Path | None = None
        if cwd != root and cwd.is_relative_to(root):
            config_path = find_config_in_dir(cwd)

        # Fall back to project root
        if config_path is None:
            config_path = find_config_in_dir(root)

        if config_path is None:
            return None

        logger.info(f"Discovered {config_path}")

        _t_module = metrics.start()
        try:
            result = _load_pipeline_from_module(config_path, session)
        except SystemExit as e:
            raise DiscoveryError(f"Pipeline {config_path} called sys.exit({e.code})") from e
        except DiscoveryError:
            raise
        except Exception as e:
            raise DiscoveryError(f"Failed to load {config_path}: {e}") from e
        finally:
            metrics.end("discovery.load_module", _t_module)
            fingerprint.flush_ast_hash_cache()
            fingerprint.flush_manifest_cache()
        if result is not None:
            _require_project_state(result, root)
        loaded = result is not None
        return result
    finally:
        if session is not None:
            if loaded:
                _remove_import_hooks(session)
            else:
                _close_import_session(session)
        metrics.end("discovery.total", _t)


def _load_pipeline_from_module(
    path: pathlib.Path, session: _ImportSession | None = None
) -> PipelineLike | None:
    """Load one pipeline.py into an active session under its stable dotted module name."""
    owns_session = session is None
    if session is None:
        session = _start_import_session(path.parent, selected_from=pathlib.Path.cwd().resolve())
    resolved_path = path.resolve()
    module_name = _module_name_for_path(resolved_path, session.root)
    module = sys.modules.get(module_name)
    if isinstance(module, _stdlib_types.ModuleType):
        module_file = getattr(module, "__file__", None)
        if isinstance(module_file, str) and pathlib.Path(module_file).resolve() == resolved_path:
            module_dict = vars(module)
        else:
            _displace_module(module_name, session)
            module = None
    else:
        module = None

    owned_before = set(session.owned_modules)
    displaced_before = set(session.displaced_modules)
    pickle_by_value_before = set(session.pickle_by_value_modules)
    try:
        if module is None:
            _ensure_parent_modules(module_name, session)
            spec = importlib.util.spec_from_file_location(
                module_name,
                resolved_path,
                loader=_ProjectSourceLoader(module_name, str(resolved_path)),
            )
            if spec is None or spec.loader is None:
                raise DiscoveryError(f"Unable to create import spec for {path}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            session.owned_modules[module_name] = module
            spec.loader.exec_module(module)
        _track_root_modules(session)
        loaded_source.record_user_modules()
        loaded_source.record_unseen_modules()
        module_dict = vars(module)

        pipeline_obj = module_dict.get("pipeline")
        if pipeline_obj is not None:
            if not isinstance(pipeline_obj, PipelineLike):
                from typing import get_protocol_members

                required = sorted(get_protocol_members(PipelineLike))
                missing = [attr for attr in required if not hasattr(pipeline_obj, attr)]
                if missing:
                    raise NotPivotPipelineError(
                        f"{path} defines 'pipeline' but it's missing required methods: {missing}"
                    )
                raise NotPivotPipelineError(
                    f"{path} defines 'pipeline' but it doesn't satisfy the Pipeline interface "
                    + f"(got {type(pipeline_obj).__name__})"
                )
            from pivot.compose import Pipeline

            if isinstance(pipeline_obj, Pipeline):
                pipeline_obj.remember_source_files(
                    loaded_source.snapshot_files(session.owned_modules)
                )
            return pipeline_obj

        for name, value in module_dict.items():
            if isinstance(value, type):
                continue
            if isinstance(value, PipelineLike):
                raise DiscoveryError(
                    f"{path} does not define a 'pipeline' variable. Found Pipeline instance named '{name}' - rename it to 'pipeline'."
                )
        return None
    except BaseException:
        _rollback_import_attempt(
            session,
            owned_before,
            displaced_before,
            pickle_by_value_before,
        )
        if owns_session:
            _close_import_session(session)
        raise
    finally:
        if owns_session:
            _remove_import_hooks(session)


def _discover_all_pipelines(
    root: pathlib.Path,
    session: _ImportSession,
    *,
    strict: bool = False,
    on_load_failure: Callable[[], None] | None = None,
) -> PipelineLike | None:
    from pivot.compose import Pipeline

    config_paths = glob_all_pipelines(root)
    if not config_paths:
        return None

    pipelines = list[PipelineLike]()
    first_by_name = dict[str, tuple[pathlib.Path, PipelineLike]]()
    for path in config_paths:
        try:
            pipeline = _load_pipeline_from_module(path, session)
        except SystemExit as e:
            if strict:
                raise DiscoveryError(f"Pipeline {path} called sys.exit({e.code})") from e
            logger.warning(f"--all: pipeline {path} called sys.exit({e.code}), skipping")
            if on_load_failure is not None:
                on_load_failure()
            continue
        except NotPivotPipelineError as e:
            # A module named pipeline.py whose `pipeline` is not a Pivot pipeline declares no
            # stage and no output, so even strict discovery (track, import) skips it
            _log_skipped_module(strict, f"--all: {path} declares no Pivot pipeline, skipping ({e})")
            continue
        except Exception as e:
            if strict:
                raise DiscoveryError(f"Failed to load pipeline from {path}: {e}") from e
            logger.warning(f"--all: failed to load pipeline from {path}, skipping ({e})")
            if on_load_failure is not None:
                on_load_failure()
            continue
        if pipeline is None:
            _log_skipped_module(strict, f"--all: {path} declares no Pivot pipeline, skipping")
            continue
        # A pipeline name names its configured state directory's stages/<name>/ and
        # data/<name>/, so two files declaring one name would silently share stages, locks and
        # outputs. A file that exports a pipeline object another file already gave (a re-export)
        # declares nothing.
        first_path, first_pipeline = first_by_name.setdefault(pipeline.name, (path, pipeline))
        if first_path != path:
            if first_pipeline is not pipeline:
                raise DiscoveryError(
                    f"Pipeline name '{pipeline.name}' is declared by both "
                    + f"{first_path.relative_to(root)} and {path.relative_to(root)}. "
                    + "Pipeline names must be unique within a project; rename one of them."
                )
            logger.debug(
                f"--all: {path.relative_to(root)} exports the same pipeline object "
                + f"'{pipeline.name}' as {first_path.relative_to(root)}; skipping"
            )
            continue
        pipelines.append(pipeline)
        logger.info(f"  {pipeline.name}: {path} ({len(pipeline.list_stages())} stages)")

    if not pipelines:
        return None

    combined = Pipeline("all", root=root)
    for pipeline in pipelines:
        combined.include(pipeline)

    if logger.isEnabledFor(logging.DEBUG):
        local_outputs = set[str]()
        all_deps = set[str]()
        for stage_name in combined.list_stages():
            info = combined.get_stage(stage_name)
            local_outputs.update(types.identity_key(out.identity) for out in info["outs"])
            all_deps.update(
                types.identity_key(types.source_identity(dep)) for dep in info["deps"].values()
            )
        unresolved = all_deps - local_outputs
        if unresolved:
            sample = ", ".join(sorted(unresolved)[:5])
            suffix = f"... ({len(unresolved)} total)" if len(unresolved) > 5 else ""
            logger.debug(
                f"--all: dependency path(s) not produced by any discovered pipeline: {sample}{suffix}"
            )

    logger.debug(
        f"Discovered {len(pipelines)} pipelines with {len(combined.list_stages())} total stages"
    )
    return combined


# Directories excluded from all-pipelines scan
_SCAN_EXCLUDE_DIRS = frozenset(
    {
        ".pivot",
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        "node_modules",
        ".tox",
        ".nox",
        ".mypy_cache",
        ".ruff_cache",
        "site-packages",
        "dist-packages",
        ".eggs",
    }
)


def glob_all_pipelines(project_root: pathlib.Path) -> list[pathlib.Path]:
    """Find all pipeline config files in the project.

    Scans project_root recursively for pipeline.py files,
    skipping common non-project directories (.venv, __pycache__, etc.).

    Args:
        project_root: Project root directory to scan.

    Returns:
        List of paths to pipeline config files.
    """
    resolved_project_root = project_root.resolve()
    state_dir = state_dir_mod.state_dir_or_default(project_root)
    # A state directory at or above the root would exclude the whole project.
    excluded_state_dir: pathlib.Path | None = None
    if not resolved_project_root.is_relative_to(state_dir.resolve()):
        excluded_state_dir = state_dir.resolve()

    # Collect all candidate paths grouped by directory
    by_dir = dict[pathlib.Path, list[pathlib.Path]]()
    for path in project_root.rglob(PIPELINE_PY_NAME):
        # Only check path components relative to project_root to avoid
        # false exclusions when project_root itself is inside a directory
        # named "venv", "__pycache__", etc.
        try:
            rel_parts = path.relative_to(project_root).parts
        except ValueError:
            continue
        if any(part in _SCAN_EXCLUDE_DIRS for part in rel_parts):
            continue
        if excluded_state_dir is not None and path.resolve().is_relative_to(excluded_state_dir):
            continue
        by_dir.setdefault(path.parent, list[pathlib.Path]()).append(path)

    # Validate and select canonical config per directory, sorted for deterministic
    # load and include order.
    results = list[pathlib.Path]()
    for directory in sorted(by_dir):
        results.append(by_dir[directory][0])

    return results


def _log_skipped_module(strict: bool, message: str) -> None:
    """Log a pipeline.py that declares no Pivot pipeline: a warning for ``--all``, quiet for the
    strict discovery ``track`` and ``import`` run, where such a module is no problem."""
    if strict:
        logger.debug(message)
    else:
        logger.warning(message)


class DeclaredOutputs(NamedTuple):
    """Every pipeline's outputs (``declared_outputs``) and the stages that declare them."""

    outputs: dict[str, ownership.DeclaredOutput]
    stages: dict[str, RegistryStageInfo]


def declared_outputs(project_root: pathlib.Path) -> DeclaredOutputs:
    """Map every output declared by every pipeline in the project to where it resolves and the
    stage that writes it, beside every pipeline's stages.

    Pipelines are discovered as ``--all`` discovers them, so an output of a pipeline the command
    did not load still counts: ``track`` and ``import`` refuse a path overlapping any of them. A
    ``pipeline.py`` that fails to load fails this call; one that loads but defines no Pivot
    pipeline declares nothing. Keys are the normalized workspace paths; resolved paths catch a
    path that reaches an output through a symlink.

    Raises:
        exceptions.ValidationError: Naming every output path that cannot be resolved, or the
            reason discovery failed.
    """
    try:
        pipeline = discover_pipeline(project_root=project_root, all_pipelines=True, strict_all=True)
    except DiscoveryError as exc:
        raise exceptions.ValidationError(str(exc)) from exc
    if pipeline is None:
        return DeclaredOutputs({}, {})

    workspace = store_mod.WorkspaceStore(
        project_root=project_root,
        pipeline_name=pipeline.name,
        input_bindings=pipeline.input_bindings,
    )
    stage_by_path = {
        str(workspace.resolve_display_path(out)): stage_name
        for stage_name in pipeline.list_stages()
        for out in pipeline.get_stage(stage_name)["outs"]
    }
    resolved = dict[str, ownership.DeclaredOutput]()
    errors = list[str]()
    for path in sorted(stage_by_path):
        try:
            resolved[path] = ownership.DeclaredOutput(
                resolved=project.resolve_path_for_comparison(path, "stage output"),
                stage=stage_by_path[path],
            )
        except (PermissionError, RuntimeError, OSError) as exc:
            errors.append(f"  - {path}: {exc}")
    if errors:
        raise exceptions.ValidationError(
            "Cannot resolve stage outputs (fix these first):\n" + "\n".join(errors)
        )
    stages = {stage_name: pipeline.get_stage(stage_name) for stage_name in pipeline.list_stages()}
    return DeclaredOutputs(resolved, stages)


def load_pipeline_from_path(
    path: pathlib.Path, *, beside_discovered: bool = False, strict: bool = False
) -> PipelineLike | None:
    """Load a Pipeline from a pipeline.py file.

    The load starts a fresh direct-load session, which ends the session the last discovery
    left: that session's modules leave ``sys.modules``, so an object a stage of its pipeline
    sends by reference (an ``lru_cache`` function) can no longer be pickled for a worker.

    ``beside_discovered`` loads into that session instead, when the session is for the same
    import root, so one command can run the stages of both pipelines (``pivot repro
    <dir>/pipeline.py``). A file the session already imported is not imported again: its
    pipeline is the one the session built. Another file imports beside it and shares its
    modules. A load that fails, in its import or in ``_require_project_state``, leaves the
    session's modules as they were.

    ``strict`` raises what the load raised, a ``sys.exit()`` in the file included, as a
    ``DiscoveryError``, instead of logging it and returning None, so a caller that names the
    file (a CLI target, a watch reload) can report why it failed and keep running.
    """
    if path.name != PIPELINE_PY_NAME:
        logger.debug(f"Unknown pipeline file type: {path}")
        return None

    resolved_path = path.resolve()
    try:
        project_root = project.get_project_root().resolve()
    except Exception:
        project_root = resolved_path.parent
    import_root = (
        project_root if resolved_path.is_relative_to(project_root) else resolved_path.parent
    )
    session = _import_session
    if beside_discovered and session is not None and session.root == import_root:
        joined = True
        session.path_hook = _install_path_hook(import_root)
    else:
        joined = False
        session = _start_import_session(import_root, selected_from=pathlib.Path.cwd().resolve())
    owned_before = set(session.owned_modules)
    displaced_before = set(session.displaced_modules)
    pickle_by_value_before = set(session.pickle_by_value_modules)
    loaded = False
    try:
        try:
            pipeline = _load_pipeline_from_module(resolved_path, session)
        except DiscoveryError as e:
            if strict:
                raise
            logger.warning(f"Pipeline discovery issue in {path}: {e}")
            pipeline = None
        except SystemExit as e:
            if strict:
                raise DiscoveryError(f"Pipeline {path} called sys.exit({e.code})") from e
            raise
        except Exception as e:
            if strict:
                raise DiscoveryError(f"Failed to load {path}: {e}") from e
            logger.debug(f"Failed to load pipeline from {path}: {e}")
            pipeline = None
        if pipeline is not None:
            try:
                _require_project_state(pipeline, project_root)
            except BaseException:
                if joined:
                    _rollback_import_attempt(
                        session, owned_before, displaced_before, pickle_by_value_before
                    )
                raise
        loaded = pipeline is not None
        return pipeline
    finally:
        if loaded or joined:
            _remove_import_hooks(session)
        else:
            _close_import_session(session)
        fingerprint.flush_ast_hash_cache()
        fingerprint.flush_manifest_cache()
