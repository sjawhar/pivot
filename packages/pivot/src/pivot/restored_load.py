"""Import lookup after the run's earlier writes, shared by the parent's prediction and children.

`Overlay` reads a `Backend`: the parent's view (`view_finder.ViewBackend`) or the entries the
run's writes leave (`restored_records.RecordsBackend`). Untouched archives keep zipimport's
finder and loader. An archive the writes change loads from their bytes (`restored_archive`).
File loaders read changed paths through the backend. Loaders from a `FileFinder` table whose
reads cannot be measured are noted (`Overlay.unmodelled`), at lookup or after a watched load.

The admission probe and worker-origin confirmation load this file before measuring imports.
It therefore imports only built-in `errno` and already-held `sys`; its realpath walk and archive
reader are supplied separately. Keeping the lookup and its installed import hooks together
avoids another bootstrap file and argv entry in `view_finder.overlay_child`. Each parent lookup
through a finder Pivot makes of an archive runs in a scope of its own, which `archive_scope` sets
on `restored_archive.LOOKUP`: the children never load that module, and an overlay takes it as its
`lookups`."""

import errno
import sys

# Read as a static condition by the type checkers.
TYPE_CHECKING = False
if TYPE_CHECKING:
    import importlib.abc
    import importlib.machinery
    import types
    from collections.abc import Callable, Mapping, Sequence
    from typing import Any, Literal, Protocol

    from pivot import path_walk
    from pivot.restored_archive import Members, Read

    type Loaders = tuple[tuple[str, Callable[[str, str], importlib.abc.Loader]], ...]

    class Walk(Protocol):
        """The realpath walk with the path helpers and file type bits it shares (`path_walk`)."""

        @property
        def S_IFMT(self) -> int: ...  # noqa: N802 - `stat`'s names
        @property
        def S_IFDIR(self) -> int: ...  # noqa: N802
        @property
        def S_IFREG(self) -> int: ...  # noqa: N802
        @property
        def S_IFLNK(self) -> int: ...  # noqa: N802
        def resolve_path(
            self,
            path: str,
            whole: bool,
            entry: Callable[[str], tuple[int | None, bool, bool]],
            link: Callable[[str], str],
            searchable: Callable[[str], tuple[bool, bool]],
            walked: Callable[[str], None] | None = None,
        ) -> path_walk.PathResolution: ...
        def parent(self, path: str) -> str: ...
        def join(self, directory: str, name: str) -> str: ...

    class Backend(Protocol):
        """The component facts and bytes the lookup reads: each path's entry as `lstat` gives
        it, with whether it is removed and whether the writes decided it; its flags
        (`st_flags`, macOS and BSD) as `lstat` gives them; a symlink's target; search
        permission; a directory's names; the digest of the object a restore leaves at a file
        (None for a file it leaves to the disk); a file's bytes; an archive's answer of its
        bytes (the bytes, or their digest), its reads, its size and its directory as `table`
        reads it, once first asked; the private copy a restored extension module is created
        from (None where none is made); and, for a child's loaders, a file's stats a cached
        bytecode file is checked against and an extension module created from its file."""

        def entry(self, path: str) -> tuple[int | None, bool, bool]: ...
        def flags(self, path: str) -> int: ...
        def link(self, path: str) -> str: ...
        def searchable(self, path: str) -> tuple[bool, bool]: ...
        def listdir(self, path: str) -> list[str]: ...
        def digest(self, path: str) -> str | None: ...
        def read_bytes(self, path: str) -> bytes: ...
        def archive(
            self, path: str, table: Callable[[Read, int], Members | None]
        ) -> tuple[object, Read, int, Callable[[], Members | None]]: ...
        def extension(self, path: str) -> str | None: ...
        def path_stats(self, path: str) -> dict[str, float]: ...
        def create_dynamic(self, spec: importlib.machinery.ModuleSpec) -> types.ModuleType: ...

    class Archives(Protocol):
        """zipimport's reads of an archive (`restored_archive`): its directory, a module's spec
        from it, each reading only what it needs, zipimport's member reader served from the
        bytes of the archives the run's writes change, whether the program replaced zipimport
        code on the data path, which then reads each archive as the disk stood before the run,
        and whether a lookup through zipimport's own finder runs only Python's own code."""

        def table(self, read: Read, size: int) -> Members | None: ...
        def spec_from_table(
            self,
            read: Read,
            size: int,
            members: Members,
            archive: str,
            inside: str,
            name: str,
            *,
            restored: Callable[[str], tuple[Read, int] | None] | None,
        ) -> importlib.machinery.ModuleSpec | None: ...
        def loader_from_table(
            self,
            read: Read,
            size: int,
            members: Members,
            archive: str,
            inside: str,
            *,
            restored: Callable[[str], tuple[Read, int] | None] | None,
        ) -> Any: ...
        def serve_data(
            self, restored: Callable[[str], tuple[Read, int] | None]
        ) -> Callable[[], None] | None: ...
        def data_path_replaced(self) -> bool: ...
        def runs_own_code(self) -> bool: ...

    class Lookups(Protocol):
        """The parent's lookups of archives through a finder Pivot makes (`archive_scope`), each
        with a directory cache of its own (`restored_archive.LOOKUP`): one started on this
        thread, and this thread's ended. A lookup through zipimport's own finder gets none
        (`Overlay._archive`)."""

        def enter(self) -> None: ...
        def leave(self) -> None: ...

    # How a lookup asks a search path entry's finder (`Overlay._route`): zipimport's own finder
    # of an archive the writes leave untouched; a finder asked as it is; the archive the writes
    # leave, read through the backend, by its reads, size, directory, the path zipimport names
    # and the path inside it; or a directory the backend shows, with its loader table, and the
    # finder held or a hook made for it, else the filesystem hook that makes one.
    type Route = (
        tuple[Literal["native", "as is"], Any]
        | tuple[Literal["archive"], Read, int, Members, str, str]
        | tuple[Literal["directory"], str, Loaders, Any, Any]
    )


PLATFORM_LIMIT_PREFIX = "Pivot prediction platform limit:"
# Each platform limit this interpreter met (a child's), named in its report.
PLATFORM_LIMITS = list[str]()

# The import system's own modules, which every interpreter holds from its start.
_bootstrap = sys.modules["_frozen_importlib"]
_external = sys.modules["_frozen_importlib_external"]
_imp = sys.modules["_imp"]
_zipimport = sys.modules["zipimport"]
# Every interpreter holds `_thread` from its start: the import system's bootstrap loads it.
_thread = sys.modules["_thread"]
# The code every hook `FileFinder.path_hook` makes runs, whatever its loader table.
_PATH_HOOK_CODE = _external.FileFinder.path_hook().__code__
# The loaders' reads of a module's own source and bytecode, which `get_data` serves an import.
_SOURCE_GET_CODE = _external.SourceLoader.get_code.__code__
_IMPORT_LOADS = (_SOURCE_GET_CODE, _external.SourcelessFileLoader.get_code.__code__)
# The `get_code` of each of the import system's own file loaders: those of a source or bytecode
# file read through `get_data`, an extension module's makes none (`create_module` creates it).
_OWN_GET_CODE: tuple[object, ...] = (
    _external.SourceLoader.__dict__["get_code"],
    _external.SourcelessFileLoader.__dict__["get_code"],
    _external.ExtensionFileLoader.__dict__["get_code"],
)
# A class's MRO and namespace read through `type`'s own descriptors, so no metaclass code runs.
_class_mro = vars(type)["__mro__"].__get__
_class_namespace = vars(type)["__dict__"].__get__
_class_qualname = vars(type)["__qualname__"].__get__
_MISSING = object()
# The standard library's own pkgutil; a program's module of that name shadows it for the run too.
_STDLIB: object = vars(sys).get("_stdlib_dir")
_STDLIB_PKGUTIL = _external._path_join(_STDLIB, "pkgutil.py") if isinstance(_STDLIB, str) else None


def editable_mapping(finder: object) -> dict[str, str] | None:
    """The string mapping of setuptools' generated editable finder; None for any other finder."""
    if not isinstance(finder, type) or finder.__name__ != "_EditableFinder":
        return None
    name = finder.__module__
    module = sys.modules.get(name)
    if module is None or not (name.startswith("__editable___") and name.endswith("_finder")):
        return None
    mapping = vars(module).get("MAPPING")
    if type(mapping) is not dict:
        return None
    # Unknown item types until the check below; `typing.cast` would import a module.
    table: dict[object, object] = mapping  # pyright: ignore[reportUnknownVariableType]
    if not all(type(key) is str and type(value) is str for key, value in table.items()):
        return None
    return table  # pyright: ignore[reportReturnType] - every key and value was checked above


def _hook_cells(hook: "Any") -> "dict[str, Any]":
    """What the closure of `hook`, one `FileFinder.path_hook` made, holds, by name."""
    return {
        name: cell.cell_contents
        for name, cell in zip(_PATH_HOOK_CODE.co_freevars, hook.__closure__, strict=True)
    }


def path_hook_loaders(hook: object) -> "Loaders | None":
    """The suffixes and loaders a filesystem finder `hook` makes tries, in its order, where `hook`
    is one `FileFinder.path_hook` made for Python's own `FileFinder` (or a subclass that keeps
    its `find_spec`); None for any other hook, which is asked as it is."""
    if getattr(hook, "__code__", None) is not _PATH_HOOK_CODE:
        return None
    cells = _hook_cells(hook)
    if getattr(cells["cls"], "find_spec", None) is not _external.FileFinder.find_spec:
        return None
    return tuple(
        (suffix, loader) for loader, suffixes in cells["loader_details"] for suffix in suffixes
    )


def path_hook_finder(hook: object, path: str) -> object:
    """The finder the filesystem hook `hook` (`path_hook_loaders`) makes for the directory
    `path`, made as the hook makes it once its check that the disk holds that directory passes,
    so also for a directory only the run's writes make."""
    cells = _hook_cells(hook)
    return cells["cls"](path, *cells["loader_details"])


def filesystem_loaders(finder: object) -> "Loaders | None":
    """The suffixes and loaders Python's own `FileFinder` `finder` tries, in its order; None for
    any other finder, a subclass with its own `find_spec` included, which is asked as it is."""
    if getattr(type(finder), "find_spec", None) is not _external.FileFinder.find_spec:
        return None
    held: Any = vars(finder).get("_loaders")
    return None if held is None else tuple(held)


def is_zipimporter(finder: object) -> bool:
    """Whether `finder` looks a module up as zipimport's own finder does."""
    return getattr(type(finder), "find_spec", None) is _zipimport.zipimporter.find_spec


def hooks_make_archive_finder(finder: "Any", entry: str) -> bool:
    """Whether zipimport's finder `finder`, held for search path entry `entry`, is the one
    zipimport's path hook makes for it: of the archive and the path inside it `entry` names."""
    return (
        type(finder) is _zipimport.zipimporter
        and _zipimport.zipimporter in sys.path_hooks
        and _external._path_join(finder.archive, finder.prefix) == entry.rstrip("/")
    )


def read_answer(data: bytes) -> "tuple[str, str]":
    """The answer a child reports for `data`, bytes a read of the disk gave it: their hash, by
    the hash every interpreter holds from its start (`_imp.source_hash`), which the parent checks
    against the bytes it reads there again, so the report carries no file's bytes."""
    return "read", _imp.source_hash(_external._RAW_MAGIC_NUMBER, data).hex()


def _open_error(code: int, path: str) -> OSError:
    """The error an open of `path` raises for the errno `code`, naming `path`."""
    return OSError(code, _external._os.strerror(code), path)


def _finder_key(entry: str) -> str | None:
    """The key `PathFinder` caches the finder of search path entry `entry` under in
    `sys.path_importer_cache`: the working directory for `''`; None where it cannot read that,
    as it then caches nothing."""
    if entry:
        return entry
    try:
        return _external._os.getcwd()
    except FileNotFoundError:
        return None


def _same_directory(cached: object, members: "Members") -> bool:
    """Whether `cached`, the directory zipimport's cache holds for an archive, has the entries
    `members` reads of its bytes, but for the path each entry starts with, which names the archive
    as it was read."""
    if type(cached) is not dict:
        return False
    # Unknown item types until the checks below; `typing.cast` would import a module.
    held: dict[object, object] = cached  # pyright: ignore[reportUnknownVariableType]
    if held.keys() != members.keys():
        return False
    for name, read in members.items():
        entry = held[name]
        if not isinstance(entry, tuple) or entry[1:] != read[1:]:
            return False
    return True


def _with_suffix(path: str, suffix: str) -> str:
    """`pathlib.Path(path).with_suffix(suffix)`, as a string."""
    head, slash, name = path.rpartition("/")
    dot = name.rfind(".")
    stem = name[:dot] if 0 < dot < len(name) - 1 else name
    return head + slash + stem + suffix


def _error(error: BaseException) -> "tuple[str, str, int | None]":
    """The answer of a read that raised `error`."""
    return "error", type(error).__name__, getattr(error, "errno", None)


class _Asked:
    """The answers of the facts of one kind an ask records (`Overlay.fact`)."""

    def __init__(self, op: str) -> None:
        self.op: str = op
        self.answers: list[object] = []

    def __call__(self, op: str, _path: str, answer: object) -> None:
        if op == self.op:
            self.answers.append(answer)


def _lazy_module() -> "type | None":
    """The class of a module `importlib.util.LazyLoader` leaves for its first read to run, where
    `importlib.util`, which alone makes one, is loaded."""
    util = sys.modules.get("importlib.util")
    return None if util is None else vars(util).get("_LazyModule")


def _ran(module: object, lazy: "type | None") -> bool:
    """Whether the body of `module`, which `LazyLoader` deferred, ran: it is no longer deferred,
    or it started and raised, which CPython's `_LazyModule` marks in its spec's loader state and
    keeps the module deferred, half run."""
    if lazy is None or type(module) is not lazy:
        return True
    state = object.__getattribute__(module, "__spec__").loader_state
    return bool(state.get("is_loading"))


class _Watched:
    """A load the overlay judges by its reads (`Overlay._watch`): the loader its spec holds, the
    one whose `get_code` makes the module's code (the loader `LazyLoader` wraps, else the same),
    the module's name and file, and the note made where that load reads no bytes of the file
    through the patched `get_data`. A slotted class, not a NamedTuple: this module imports only
    `errno` and `sys`."""

    __slots__: "tuple[str, ...]" = ("loader", "inner", "name", "file", "why")

    def __init__(self, loader: object, inner: object, name: str, file: str, why: str) -> None:
        self.loader: object = loader
        self.inner: object = inner
        self.name: str = name
        self.file: str = file
        self.why: str = why


class Overlay:
    """Filesystem and editable lookup shared by the parent's view and both children.

    `backend` supplies entries and bytes; `walk` resolves paths; `archive` reads ZIP bytes.
    `observe` receives lookup facts. `importer` gives each entry's held finder, defaulting to
    `PathFinder._path_importer_cache`. `asked` receives finders, hooks and loaders consulted as
    they stand, outside recorded facts. `lookups`, given in the parent alone, runs each lookup of
    an archive the writes restore in a scope of its own (`archive_scope`). Once installed,
    `unmodelled` holds notes about loaders from `FileFinder` tables: class-read notes at lookup,
    own-`get_code` notes after loads that read no bytes of the module's file through the patched
    `get_data` (a load `LazyLoader` defers, once `run_deferred` ran it), except a note startup's
    code makes (`of_startup`). `noted` receives each reason `unmodelled` keeps."""

    def __init__(
        self,
        backend: "Backend",
        walk: "Walk",
        archive: "Archives",
        *,
        observe: "Callable[[str, str, object], None] | None" = None,
        importer: "Callable[[str], Any] | None" = None,
        asked: "Callable[[str, object, str, object], None] | None" = None,
        noted: "Callable[[str], None] | None" = None,
        lookups: "Lookups | None" = None,
    ) -> None:
        self.backend: Backend = backend
        self.observe: Callable[[str, str, object], None] | None = observe
        self._walk: Walk = walk
        self._archives: Archives = archive
        self._importer: Callable[[str], Any] = (
            _external.PathFinder._path_importer_cache if importer is None else importer
        )
        self._asked: Callable[[str, object, str, object], None] | None = asked
        self._lookups: Lookups | None = lookups
        self._tool: int | None = None
        self._started: Callable[..., None] | None = None
        self._local: list[tuple[Any, int]] = []
        self._loading: tuple[Callable[..., Any], Callable[..., Any]] | None = None
        self._patches: list[tuple[Any, str, Any]] = []
        self.unmodelled: list[tuple[str, str]] = []
        self.noted: Callable[[str], None] | None = noted
        # Owned by `run_startup`: whether site's startup runs now, the modules whose code is
        # startup's once it ended (None before it ran), and the thread that ran it (`of_startup`).
        self._starting: bool = False
        self._startup_held: frozenset[str] | None = None
        self._program_thread: int | None = None
        # The namespaces of the import system's code and of Pivot's own lookup, which a note's
        # stack runs whoever made it; held in no `sys.modules` where a child loads them by file.
        self._lookup_code: frozenset[int] = frozenset(
            id(space)
            for space in (vars(_bootstrap), vars(_external), globals(), vars(walk), vars(archive))
        )
        # The overlay's own `get_data` and `path_stats` while installed, and what each loader
        # class's reads give, by class (`_class_reads`).
        self._reads: tuple[object, object] | None = None
        self._bypassed: dict[type, tuple[str | None, bool]] = {}
        # A watched load must read its own module file, not merely another path with its loader:
        # each by the id of the loader its spec holds, and each read by the id of that loader and
        # of the loader it wraps, which makes the read where `LazyLoader` defers the load.
        self._watched: dict[int, _Watched] = {}
        self._reading: dict[int, tuple[str, list[bool]]] = {}
        self._deferred: list[tuple[_Watched, list[bool], object]] = []
        self._archive_data: dict[str, tuple[Read, int, Callable[[], Members | None]]] = {}
        # While installed: what sets zipimport's own member reader back (`serve_data`).
        self._unserve: Callable[[], None] | None = None
        # From the first install on: each key of `sys.path_importer_cache` whose `None` the
        # child's own import system cached (`_programs_none`), and the `_NamespacePath._epoch`
        # they were noted at (`_own`).
        self._own_nones: set[str] | None = None
        self._own_epoch: int = 0

    def __bool__(self) -> bool:
        return bool(self.backend) or self.observe is not None

    def _seen(self, op: str, path: str, answer: object) -> None:
        if self.observe is not None:
            self.observe(op, path, answer)

    def _as_it_is(self, consult: str, held: object, name: str, search: object = None) -> None:
        """Tell `asked` that the lookup of `name` asks or makes `held` (`consult`: a finder, a
        hook or a loader) as it is, searching `search`, outside the facts it records."""
        if self._asked is not None:
            self._asked(consult, held, name, search)

    def _absolute(self, path: str) -> str:
        """`path` against the working directory, as an import names a relative search path
        entry."""
        return path if path.startswith("/") else self._walk.join(_external._os.getcwd(), path)

    def _read(self, op: str, path: str, read: "Callable[[str], Any]") -> "Any":
        try:
            answer = read(path)
        except OSError as error:
            self._seen(op, path, _error(error))
            raise
        self._seen(op, path, tuple(sorted(answer)) if op == "listing" else answer)
        return answer

    def _entry(self, path: str) -> "tuple[int | None, bool, bool]":
        try:
            answer = self.backend.entry(path)
        except OSError as error:
            self._seen("entry", path, _error(error))
            raise
        self._seen("entry", path, answer[0])
        return answer

    def _link(self, path: str) -> str:
        return self._read("link", path, self.backend.link)

    def _searchable(self, path: str) -> "tuple[bool, bool]":
        try:
            answer = self.backend.searchable(path)
        except OSError as error:
            self._seen("search", path, _error(error))
            raise
        self._seen("search", path, answer[0])
        return answer

    def fact(self, op: str, key: str) -> object:
        """What the import fact `op` of `key` answers now: the step of a lookup that records it,
        made again through the same backend, and the answer it records; an error the step meets
        before it records one is the answer."""
        asked = _Asked(op)
        again = Overlay(
            self.backend, self._walk, self._archives, observe=asked, importer=self._importer
        )
        try:
            again._ask(op, key)
        except OSError as error:
            if not asked.answers:
                return _error(error)
        return asked.answers[-1]

    def _ask(self, op: str, key: str) -> None:
        match op:
            case "entry":
                self._entry(key)
            case "link":
                self._link(key)
            case "search":
                self._searchable(key)
            case "listing":
                self._read("listing", key, self.backend.listdir)
            case "bytes":
                self.read_bytes(key)
            case "flags":
                self._read("flags", key, self.backend.flags)
            case _:
                raise ValueError("not an import fact: " + op)

    def resolution(self, path: str, whole: bool = False) -> "path_walk.PathResolution":
        return self._walk.resolve_path(path, whole, self._entry, self._link, self._searchable)

    def realpath(self, path: str) -> str:
        return self.resolution(path, True).path

    def _status(self, path: str) -> "tuple[int, str]":
        mode, found = self._stood(path)
        return mode, found.path

    def _stood(self, path: str) -> "tuple[int, path_walk.PathResolution]":
        """The mode of the entry that stands at `path` and the resolution that reaches it;
        raises the error a read of `path` meets where none stands (`_status`)."""
        found = self.resolution(path)
        if not found.reached:
            raise OSError(found.looked or errno.ENOENT, "Import path cannot be read", path)
        mode = self._entry(found.path)[0]
        if mode is None:
            raise FileNotFoundError(errno.ENOENT, "No such file or directory", path)
        return mode, found

    def is_file(self, path: str) -> bool:
        try:
            return self._status(path)[0] & self._walk.S_IFMT == self._walk.S_IFREG
        except (OSError, ValueError):
            return False

    def is_dir(self, path: str) -> bool:
        try:
            return self._status(path)[0] & self._walk.S_IFMT == self._walk.S_IFDIR
        except (OSError, ValueError):
            return False

    def exists(self, path: str) -> bool:
        try:
            self._status(path)
        except OSError as error:
            if error.errno not in (errno.ENOENT, errno.ENOTDIR, errno.EBADF, errno.ELOOP):
                raise
            return False
        except ValueError:
            return False
        return True

    def _digest(self, path: str) -> str | None:
        """The digest of the object a restore leaves at the file `path`, reached, recorded as the
        answer of its bytes; None for a file it leaves to the disk, whose bytes are read."""
        digest = self.backend.digest(path)
        if digest is not None:
            self._seen("bytes", path, digest)
        return digest

    def _bytes(self, path: str) -> bytes:
        """The bytes of the file at `path`, reached, with their answer recorded (`_digest`)."""
        if self._digest(path) is None:
            return self._read("bytes", path, self.backend.read_bytes)
        return self.backend.read_bytes(path)

    def read_bytes(self, path: str) -> bytes:
        _mode, reached = self._status(path)
        return self._bytes(reached)

    def entry_flags(self, path: str) -> "tuple[int | None, int | None]":
        """The mode of the entry `path`, reached, as `_entry` records it, None where nothing
        stands there; and its flags (`st_flags`, which `site` reads to skip a hidden `.pth`
        file), as the run's writes leave them (`Backend.flags`), recorded too, where this
        platform's stat results carry them, else None."""
        mode = self._entry(path)[0]
        if mode is None or not hasattr(_external._os.stat_result, "st_flags"):
            return mode, None
        return mode, self._read("flags", path, self.backend.flags)

    def listdir(self, path: str) -> list[str]:
        mode, reached = self._status(path)
        if mode & self._walk.S_IFMT != self._walk.S_IFDIR:
            raise NotADirectoryError(errno.ENOTDIR, "Not a directory", path)
        return self._read("listing", reached, self.backend.listdir)

    def located(
        self, name: str, file: str, loader: "Any", package: str | None
    ) -> "importlib.machinery.ModuleSpec":
        """The spec `FileFinder` gives module `name` it finds at `file` with the loader class
        `loader` of its table (`package`: the directory of the package whose `__init__` it is).
        Where the run's earlier writes restore that file, the restored object's digest is the
        answer of its bytes, which a child's loader reads as those writes leave them
        (`install`), where the loader reads through Python's own file loaders
        (`_check_loader`)."""
        _mode, reached = self._status(file)
        self._digest(reached)
        self._as_it_is("loader", loader, name)
        made: object = loader(name, file)
        if self._reads is not None:
            self._check_loader(name, file, made)
        return _external.spec_from_file_location(
            name,
            file,
            loader=made,
            submodule_search_locations=None if package is None else [package],
        )

    def _check_loader(self, name: str, file: str, made: object) -> None:
        """Check a loader from a `FileFinder` table. Class overrides of `get_data` or
        `path_stats` are noted at lookup, even if they call `super()`. An own `get_code` is
        judged by whether its load reads this module's file, or the bytecode Python's source
        loader cached of it, through the patched `get_data` (`_data`).

        Python's `LazyLoader` is unwrapped: the class of the loader it wraps is read, and the load
        it defers is judged once it ran (`run_deferred`). Other wrappers keep their own class."""
        wrapper = made
        util = sys.modules.get("importlib.util")
        lazy = None if util is None else vars(util).get("LazyLoader")
        while lazy is not None and type(made) is lazy:
            made = vars(made)["loader"]
        loader = type(made)
        if loader not in self._bypassed:
            self._bypassed[loader] = self._class_reads(loader)
        read, watched = self._bypassed[loader]
        if read is None and not watched:
            return
        qualname = _class_qualname(loader)
        owner = _class_namespace(loader).get("__module__")
        named = f"module '{name}' loads through " + (
            f"{owner}.{qualname}" if isinstance(owner, str) else qualname
        )
        if read is not None:
            self._note(
                name,
                f"{named}, whose {read} is not the one of Python's own file loaders, so Pivot "
                + "cannot measure what this loader reads (Pivot reads get_data and path_stats "
                + "from the loader's class, not its calls: an override that calls super() counts "
                + "too)",
            )
            return
        self._watch(
            _Watched(
                wrapper,
                made,
                name,
                file,
                f"{named}, whose get_code made the module's code without reading the module's "
                + "file through Python's own file loaders, so Pivot cannot measure what this "
                + "loader reads",
            )
        )

    def _note(self, name: str, why: str) -> None:
        self._seen("unmodelled", "loader", True)
        if self.of_startup():
            return
        self.unmodelled.append((name, why))
        if self.noted is not None:
            self.noted(why)

    def of_startup(self) -> bool:
        """Whether the code that runs now is startup's (`run_startup`): site's startup itself,
        while it runs; after it, code on a thread other than the one that ran startup (where
        Pivot's program imports what it measures, so a note made there always counts) whose
        stack, outside the import system's code and Pivot's lookup (`__main__` included: a finder
        Pivot's program adds runs on every thread's lookups), shows code of modules whose code is
        startup's (`run_startup`) and of no other: a thread startup started, running startup's
        code alone. A thread whose stack shows no such frame, as where only C code runs, is no
        thread of startup's, and its note counts, as does that of a task of a package's on a
        thread startup started, which runs code of the package's. A child Pivot starts takes the
        imports of startup's code as they are, as the start it models does, so a note their loads
        make is no note of the imports it measures, whenever it is made."""
        if self._starting:
            return True
        held = self._startup_held
        if held is None or _thread.get_ident() == self._program_thread:
            return False
        shown = False
        frame = sys._getframe(1)  # pyright: ignore[reportPrivateUsage]
        while frame is not None:
            if id(frame.f_globals) not in self._lookup_code:
                name = frame.f_globals.get("__name__")
                if name != "__main__":
                    if name not in held:
                        return False
                    shown = True
            frame = frame.f_back
        return shown

    def run_startup(
        self, main: "Callable[[], object]", start_held: frozenset[str]
    ) -> frozenset[str]:
        """Run site's startup `main` as startup's code (`of_startup`); the modules it first
        loaded. Once it ended, the modules whose code is startup's are those, with `start_held`,
        the modules this interpreter held once it imported `io`, `os` and `site`
        (`start_imports`), before its program imported anything else, as a normal start does: so
        both children Pivot starts judge a stack by one set, whatever their programs imported
        before startup. One gap stays: a module the confirming interpreter's program loaded
        before startup that startup imports too is startup's in a probe child, whose program
        loads none, but not in that interpreter, which so counts a note the probe child drops: it
        refuses more, never less."""
        self._program_thread = _thread.get_ident()
        before = frozenset(sys.modules)
        self._starting = True
        try:
            main()
        finally:
            self._starting = False
            loaded = frozenset(sys.modules) - before
            self._startup_held = start_held | loaded
        return loaded

    def patch_lookups(self) -> "Callable[[], None]":
        """Have each lookup of `sys.meta_path` that goes through the import system's
        `_find_spec`, or through the copy of it `importlib.util` holds (held now, or imported
        while this lasts), patch each setuptools editable finder first (`patch_finders`), until
        the call this gives undoes it, which its caller makes on every exit."""
        find_spec: Callable[..., object] = _bootstrap._find_spec
        patching = [True]

        # Each lookup of `sys.meta_path` goes through `_find_spec`: the import system's own, which
        # `__import__` and `importlib.import_module` call (so `importlib.resources.files` and an
        # entry point's `load` too), and `importlib.util.find_spec`'s copy of it. Only
        # `__import__` raises an audit event before it asks the finders, so a hook on that event
        # would miss the others.
        def finding(name: str, path: object, target: object = None) -> object:
            if patching:
                self.patch_finders()
            return find_spec(name, path, target)

        for module in (_bootstrap, sys.modules.get("importlib.util")):
            if module is not None:
                vars(module)["_find_spec"] = finding

        def undo() -> None:
            patching.clear()
            for module in (_bootstrap, sys.modules.get("importlib.util")):
                if module is not None and vars(module).get("_find_spec") is finding:
                    vars(module)["_find_spec"] = find_spec

        return undo

    def _class_reads(self, loader: type) -> "tuple[str | None, bool]":
        """The first of `get_data` and `path_stats` that the class `loader` resolves to another
        function than the installed overlay's `get_data` (`FileLoader`'s) or its `path_stats`
        (`SourceFileLoader`'s) or none, None where it resolves both so; and whether it resolves
        `get_code` to another than one of Python's own file loaders, whose loads are watched."""
        assert self._reads is not None
        read_data, stats = self._reads
        found = {"get_data": _MISSING, "path_stats": _MISSING, "get_code": _MISSING}
        for owner in _class_mro(loader):
            namespace = _class_namespace(owner)
            for read, value in found.items():
                if value is _MISSING:
                    found[read] = namespace.get(read, _MISSING)
        watched = not any(found["get_code"] is own for own in _OWN_GET_CODE)
        if found["get_data"] is not read_data:
            return "get_data", watched
        if found["path_stats"] is not stats and found["path_stats"] is not _MISSING:
            return "path_stats", watched
        return None, watched

    def _watch(self, watched: _Watched) -> None:
        """Note `watched`'s module after its load reads no bytes of the module's file through the
        patched `get_data`, whatever the load returns or raises; a load `LazyLoader` defers, once
        it ran (`run_deferred`)."""
        if not self._watched:
            held: Callable[[Any], Any] = vars(_bootstrap)["_load_unlocked"]
            overlay = self

            def load_unlocked(spec: "Any") -> "Any":
                watched = overlay._watched.get(id(spec.loader))
                if watched is None or watched.loader is not spec.loader:
                    return held(spec)
                read = [False]
                for key in (id(watched.loader), id(watched.inner)):
                    overlay._reading[key] = (watched.file, read)
                module: object = None
                try:
                    module = held(spec)
                    return module
                finally:
                    if not read[0] and type(module) is _lazy_module():
                        overlay._deferred.append((watched, read, module))
                    else:
                        overlay._judge(watched, read)

            self._patches.append((_bootstrap, "_load_unlocked", held))
            vars(_bootstrap)["_load_unlocked"] = load_unlocked
        self._watched[id(watched.loader)] = watched

    def _judge(self, watched: _Watched, read: list[bool]) -> None:
        """End the watch of `watched`'s load, its loaders' reads no longer its own, and note its
        module where `read` says the load read no bytes of the module's file."""
        self._reading.pop(id(watched.loader), None)
        self._reading.pop(id(watched.inner), None)
        if not read[0]:
            self._note(watched.name, watched.why)

    def run_deferred(self) -> "dict[str, BaseException]":
        """Run each module `LazyLoader` deferred that no read ran yet, and each one those runs
        import, while the overlay is installed, so its body's imports and reads are the
        installed overlay's; then note each watched load whose module ran, here or before, that
        read no bytes of its module's file through the patched `get_data` (`_watch`). A deferred
        load whose module did not run, as where the program dropped it from `sys.modules`
        unread, ran no code, so it is judged only once a later call finds it ran. Returns the
        modules whose run here raised an `Exception` or `SystemExit`, by their names in
        `sys.modules`, each with its error: a worker's first read of such a module raises it, and
        the error ends no more than what is read below that module."""
        lazy = _lazy_module()
        raised: dict[str, BaseException] = {}
        ran = set[int]()
        while lazy is not None:
            waiting = [
                (name, module)
                for name, module in list(sys.modules.items())
                if type(module) is lazy and id(module) not in ran
            ]
            if not waiting:
                break
            for name, module in waiting:
                ran.add(id(module))
                try:
                    # Any attribute's read runs the body; `__dict__` is never missing after it.
                    vars(module)
                except (Exception, SystemExit) as error:  # noqa: BLE001 - see the docstring
                    raised[name] = error
        deferred, self._deferred = self._deferred, []
        for watched, read, module in deferred:
            if _ran(module, lazy):
                self._judge(watched, read)
            else:
                self._deferred.append((watched, read, module))
        return raised

    def _archive(self, entry: str, name: str) -> "Route | None":
        """How a lookup of `name` asks the finder zipimport's path hook makes for search path
        entry `entry`, as the run's earlier writes leave it; None where the hook refuses the
        entry. The hook takes the first path at or above `entry` that stands, where that is a file
        whose directory zipimport reads. The lookup asks the finder zipimport's own hook makes
        where the writes leave that file untouched, zipimport's cache in this process holds its
        directory as the file stands or not at all (`_cached_as_it_stands`), so that finder reads
        what a new worker's reads, and, in the parent, no code of the program's can run in the
        lookup (`Archives.runs_own_code`), so nothing the program does through that finder, which
        reads zipimport's process-wide cache, reaches another lookup: a child's lookups share that
        cache as the run's imports do. Otherwise it reads the archive through the backend, in a
        lookup of its own (`_archive_spec`): its reads, size and directory (`_archive_reads`), its
        path as `entry` spells it (relative for a relative entry, as zipimport's `archive` names
        it) and the path below it `entry` names."""
        candidate = self._absolute(entry)
        spelled = entry
        inside: list[str] = []
        while True:
            try:
                mode, found = self._stood(candidate)
                break
            except (OSError, ValueError):
                parent = self._walk.parent(candidate)
                if parent == candidate:
                    return None
                inside.append(candidate.rpartition("/")[2])
                candidate = parent
                spelled = spelled.rpartition("/")[0]
        if mode & self._walk.S_IFMT != self._walk.S_IFREG:
            return None
        own = self._archives.runs_own_code()
        if (
            self._untouched(found)
            and (own or self._lookups is None)
            and self._cached_as_it_stands(spelled, mode, found.path)
        ):
            if not own:
                self._as_it_is("zipimporter", _zipimport.zipimporter, name)
            self._note_bytes(found.path)
            try:
                made: Any = _zipimport.zipimporter(entry)
            except ImportError:
                return None
            return ("native", made)
        taken = self._zip_table(mode, found.path)
        if taken is None:
            return None
        read, size, members = taken
        return ("archive", read, size, members, spelled, "/".join(reversed(inside)))

    def _cached_as_it_stands(self, archive: str, mode: int, path: str) -> bool:
        """Whether zipimport's directory cache in this process holds, under the archive path
        `archive` its finder keys it by, no directory, or the directory the backend reads of the
        archive at `path` (`_zip_table`). A directory the program's own imports cached before the
        archive changed on disk, outside any run, holds entries of bytes the archive no longer
        holds, which no new worker reads; the lookup then reads the archive through the
        backend."""
        cached = vars(_zipimport)["_zip_directory_cache"].get(archive)
        if cached is None:
            return True
        taken = self._zip_table(mode, path)
        return taken is not None and _same_directory(cached, taken[2])

    def _zip_table(self, mode: int, path: str) -> "tuple[Read, int, Members] | None":
        """The reads, the size and the directory of the archive at `path`, reached, whose mode is
        `mode` (`_archive_reads`); None where that is no file, or one whose directory zipimport
        cannot read."""
        if mode & self._walk.S_IFMT != self._walk.S_IFREG:
            return None
        try:
            read, size, directory = self._archive_reads(path)
            members = directory()
        except OSError:
            return None
        if members is None:
            return None
        return read, size, members

    def _archive_reads(self, path: str) -> "tuple[Read, int, Callable[[], Members | None]]":
        """The reads of the archive at `path`, reached, its size and its directory, read once
        first asked, each taken once for the lookups this overlay makes (`Backend.archive`), with
        the answer of its bytes recorded as `_bytes` records it."""
        held = self._archive_data.get(path)
        if held is not None:
            return held
        digest = self._digest(path)
        try:
            answer, read, size, directory = self.backend.archive(path, self._archives.table)
        except OSError as error:
            if digest is None:
                self._seen("bytes", path, _error(error))
            raise
        if digest is None:
            self._seen("bytes", path, answer)
        held = self._archive_data[path] = (read, size, directory)
        return held

    def _untouched(self, found: "path_walk.PathResolution") -> bool:
        """Whether the archive the resolution `found` reaches stands and the run's writes leave
        it as it is: zipimport's own finder, loader and readers then read it from the disk."""
        return found.reached and not found.touched and self.backend.digest(found.path) is None

    def _note_bytes(self, path: str) -> None:
        """Record the answer of the bytes of the archive at `path`, reached, which the run's
        writes leave untouched (`_untouched`), where this lookup's facts are observed
        (`_archive_reads`): zipimport's own finder reads its directory, so this lookup reads none.
        An archive no read can take (a directory) is noted by its error, and zipimport's finder
        then finds nothing in it."""
        if self.observe is not None:
            try:  # noqa: SIM105 - this module imports no contextlib (see its docstring)
                self._archive_reads(path)
            except OSError:
                pass

    def _archive_bytes(self, archive: str) -> "tuple[Read, int] | None":
        """What zipimport's member reader or directory reader opens at `archive`, as zipimport
        spells its path, while a child serves them (`restored_archive.serve_data`): the reads and
        size of the bytes the run's writes leave there (`_archive_reads`); None, with nothing
        read, where those writes leave the archive untouched, or leave no regular file but one
        zipimport's own reader opens on the disk. Raises the `OSError` an open of the path meets
        once those writes ran."""
        found = self.resolution(self._absolute(archive))
        if self._untouched(found):
            return None
        if not found.reached:
            raise _open_error(found.looked or errno.ENOENT, archive)
        mode = self._entry(found.path)[0]
        if mode is None:
            raise _open_error(errno.ENOENT, archive)
        kind = mode & self._walk.S_IFMT
        if kind == self._walk.S_IFDIR:
            raise _open_error(errno.EISDIR, archive)
        if kind != self._walk.S_IFREG:
            return None
        read, size, _directory = self._archive_reads(found.path)
        return read, size

    def entry_spec(
        self, entry: str, name: str, finder: "Any", target: object = None
    ) -> "importlib.machinery.ModuleSpec | None":
        """The spec the entry `entry`'s finder `finder` gives `name`, asked as `_route` says."""
        match self._route(entry, finder, name):
            case ("native", finder):
                return finder.find_spec(name, target)
            case ("as is", finder):
                return finder.find_spec(name, target)
            case ("archive", read, size, members, archive, inside):
                return self._archive_spec(read, size, members, archive, inside, name)
            case ("directory", directory, loaders, _, _):
                return self._directory_spec(directory, name, loaders)
            case None:
                return None

    def _route(self, entry: str, finder: "Any", name: str) -> "Route | None":
        """How a lookup of `name` asks the finder `finder` held for search path entry `entry`
        (None where none is), as the run's earlier writes leave the entry, for `entry_spec` and
        `get_importer` alike, so that `pkgutil`'s importer of an entry follows what a lookup
        through it reads:

        - zipimport's own finder and loader for an archive that stands and the writes leave
          untouched, held, asked as it stands, or made by zipimport's own hook where that hook's
          finder reads what a new worker's reads and the program's code cannot reach it
          (`_archive`), which package readers identify by class, and for any archive where the
          program replaced zipimport code on the data path (`Archives.data_path_replaced`), which
          then reads the archive from the disk as it stood before the run (the accepted
          file-read case);
        - for an archive the writes change or one that no longer stands, a held zipimport finder
          no path hook makes for `entry` reads the archive that stands at its path once the run
          drops its directory (`importlib.invalidate_caches`), read through the backend, and
          finds nothing where none does, as zipimport finds nothing in an archive whose
          directory it cannot read;
        - Python's filesystem finder of a directory the backend shows reads it through the
          backend, and any other held finder is asked as it is;
        - otherwise, the finder a new worker's path hooks make: the first hook in
          `sys.path_hooks` that takes the entry, as the import system asks them: zipimport's
          where a file stands at or above it (`_archive`), made by zipimport's own hook or read
          through the backend; Python's filesystem hook's where it is a directory, read through
          the backend; and any other asked as it is, zipimport's too where the program replaced
          zipimport code on the data path."""
        if is_zipimporter(finder):
            archive = self._absolute(finder.archive)
            found = self.resolution(archive)
            if self._untouched(found):
                self._as_it_is("zipimporter", finder, name)
                self._note_bytes(found.path)
                return ("native", finder)
            if self._archives.data_path_replaced():
                self._as_it_is("zipimporter", finder, name)
                return ("as is", finder)
            if not hooks_make_archive_finder(finder, entry):
                held = self._held_archive_table(archive)
                if held is None:
                    return None
                read, size, members = held
                return ("archive", read, size, members, finder.archive, finder.prefix.rstrip("/"))
        elif finder is not None:
            loaders = filesystem_loaders(finder)
            if loaders is None:
                self._as_it_is("path entry finder", finder, name)
                return ("as is", finder)
            if self.is_dir(finder.path):
                return ("directory", finder.path, loaders, finder, None)
        directory = self._absolute(entry)
        for hook in tuple(sys.path_hooks):
            if hook is _zipimport.zipimporter and not self._archives.data_path_replaced():
                taken = self._archive(entry, name)
                if taken is None:
                    continue
                return taken
            loaders = path_hook_loaders(hook)
            if loaders is not None:
                if not self.is_dir(directory):
                    continue
                return ("directory", directory, loaders, None, hook)
            self._as_it_is("path hook", hook, name)
            try:
                made: Any = hook(entry)
            except ImportError:
                continue
            loaders = filesystem_loaders(made)
            if is_zipimporter(made) or loaders is None:
                self._as_it_is("path entry finder", made, name)
                return ("as is", made)
            # A filesystem finder of a path that is no directory finds nothing, as
            # `_directory_spec` answers for it.
            return ("directory", made.path, loaders, made, None)
        return None

    def _archive_spec(
        self, read: "Read", size: int, members: "Members", archive: str, inside: str, name: str
    ) -> "importlib.machinery.ModuleSpec | None":
        """`Archives.spec_from_table` of the archive `archive` names, the bytes the run's writes
        leave at another path read as `_archive_bytes` gives them. A parent's lookup runs in a
        scope of its own (`lookups`), whose directory cache zipimport's code reads, so nothing
        of Pivot's process changes for it; every change of state it makes is inside the `try`,
        so an interrupt anywhere before the program's code runs leaves none."""
        lookups = self._lookups
        try:
            if lookups is not None:
                lookups.enter()
            return self._archives.spec_from_table(
                read, size, members, archive, inside, name, restored=self._archive_bytes
            )
        finally:
            if lookups is not None:
                lookups.leave()

    def _held_archive_table(self, archive: str) -> "tuple[Read, int, Members] | None":
        """The reads, size and directory of the archive that stands at `archive` once the run's
        writes ran, read through the backend (`_zip_table`); None where none does."""
        try:
            mode, reached = self._status(archive)
        except (OSError, ValueError):
            return None
        return self._zip_table(mode, reached)

    def get_importer(self, path_item: object) -> object:
        """`pkgutil.get_importer(path_item)` in a child whose overlay is installed
        (`_patch_pkgutil`), as the run's earlier writes leave the entry, asked as a lookup asks
        it (`_route`): for an archive the writes change, this module's loader of the restored
        table (`Archives.loader_from_table`); for a directory the backend shows that no held
        finder serves, the finder Python's filesystem hook makes for it (`path_hook_finder`), a
        directory only the writes make included; where they leave neither, what another hook
        makes of the entry, else None. The finder asked is the one `sys.path_importer_cache`
        holds for the entry. A `None` the program cached there is given, as `pkgutil` gives it
        (`_programs_none`). A `None` the child's own import system cached there is not taken for
        the entry's importer: that system caches one for a directory only the writes make, where
        the run's makes a finder, so the importer given is the one the run's makes. The importer
        given is cached as `pkgutil` caches it, where nothing is cached for the entry, so a value
        cached there stays."""
        entry = _external._os.fspath(path_item)
        if isinstance(entry, bytes):
            entry = entry.decode(sys.getfilesystemencoding(), sys.getfilesystemencodeerrors())
        if self._programs_none(entry):
            return None
        importer: Any
        match self._route(entry, sys.path_importer_cache.get(entry), entry):
            case ("native" | "as is", importer):
                pass
            case ("archive", read, size, members, archive, inside):
                importer = self._archives.loader_from_table(
                    read, size, members, archive, inside, restored=self._archive_bytes
                )
            case ("directory", _, _, held, hook):
                importer = held if hook is None else path_hook_finder(hook, entry)
            case None:
                return None
        sys.path_importer_cache.setdefault(entry, importer)
        return importer

    def _finder(self, entry: str) -> "tuple[Any, bool]":
        """The finder `importer` gives for search path entry `entry`, and whether it gives none
        because the program cached `None` for the entry (`_programs_none`), both under the key
        `PathFinder` caches it by (`_finder_key`), worked out once: a `None` the importer caches
        where the cache held nothing under that key is noted as the child's own."""
        own = self._own()
        if own is None:
            return self._importer(entry), False
        key = _finder_key(entry)
        held = key in sys.path_importer_cache
        finder = self._importer(entry)
        if finder is None and not held and key is not None:
            own.add(key)
        return finder, finder is None and self._programs_none(key)

    def _own(self) -> "set[str] | None":
        """The keys of `sys.path_importer_cache` whose `None` the child's own import system
        cached (`_programs_none`), None before the first install. `PathFinder.invalidate_caches`
        drops every `None` there, and counts each of its calls in `_NamespacePath._epoch`: once
        it ran, the keys noted before are forgotten, so a `None` cached after it is the program's
        unless the child's own lookups cache it."""
        own = self._own_nones
        epoch = _external._NamespacePath._epoch
        if own is not None and epoch != self._own_epoch:
            own.clear()
            self._own_epoch = epoch
        return own

    def _programs_none(self, key: str | None) -> bool:
        """Whether `sys.path_importer_cache` holds, under `key`, a `None` the program cached in
        a child whose overlay is installed: the run's `PathFinder` and `pkgutil` take it as no
        finder, so the child's lookups and `pkgutil` do too. `key` is a search path entry as
        its reader keys it: `PathFinder` by the working directory for `''` (`_finder_key`), and
        `pkgutil` as it is spelled. A `None` the child's own import system cached, held at the
        overlay's first install or cached by its lookups (`_finder`) since the last
        `PathFinder.invalidate_caches` (`_own`), is not the program's: that system caches one
        for a directory only the run's writes make, where the run's makes a finder, so a lookup
        asks the finder the run's path hooks make. The limit: a `None` the program caches under a
        key where the child's own import system cached one that no `PathFinder.invalidate_caches`
        dropped since, the program caching over it or having dropped it from the cache by hand,
        counts as the child's own, since nothing tells them apart. In Pivot's own process, which
        installs no overlay, no `None` is the program's."""
        own = self._own()
        return (
            own is not None
            and key is not None
            and key not in own
            and sys.path_importer_cache.get(key, _MISSING) is None
        )

    def _directory_spec(
        self, directory: str, name: str, loaders: "Loaders"
    ) -> "importlib.machinery.ModuleSpec | None":
        """`FileFinder.find_spec` of `name` in `directory`, with its loader table `loaders`."""
        join = self._walk.join
        try:
            names = set(self.listdir(directory))
        except (FileNotFoundError, PermissionError, NotADirectoryError):
            names = set[str]()
        tail = name.rpartition(".")[2]
        base = join(directory, tail)
        if tail in names:
            for suffix, loader in loaders:
                init = join(base, "__init__" + suffix)
                if self.is_file(init):
                    return self.located(name, init, loader, base)
        for suffix, loader in loaders:
            if tail + suffix in names and self.is_file(base + suffix):
                return self.located(name, base + suffix, loader, None)
        if tail not in names or not self.is_dir(base):
            return None
        portion = _bootstrap.ModuleSpec(name, None, is_package=True)
        portion.submodule_search_locations = [base]
        return portion

    def path_spec(
        self, name: str, path: "Sequence[object] | None" = None
    ) -> "importlib.machinery.ModuleSpec | None":
        """`PathFinder.find_spec(name, path)` (None: `sys.path`), each entry's finder asked
        through `entry_spec`, without making a lazy namespace path; an entry whose `None` the
        program cached is skipped, as `PathFinder` skips it (`_programs_none`)."""
        portions = list[str]()
        for entry in sys.path if path is None else path:
            if not isinstance(entry, str):
                continue
            finder, programs_none = self._finder(entry)
            if programs_none:
                continue
            found = self.entry_spec(entry, name, finder)
            if found is None:
                continue
            if found.loader is not None:
                return found
            if found.submodule_search_locations is None:
                raise ImportError("spec missing loader")
            portions.extend(found.submodule_search_locations)
        if not portions:
            return None
        namespace = _bootstrap.ModuleSpec(name, None, is_package=True)
        namespace.submodule_search_locations = portions
        return namespace

    def editable_paths(self, candidate: str) -> "tuple[str, ...]":
        return (
            self._walk.join(candidate, "__init__.py"),
            *(
                _with_suffix(candidate, suffix)
                for suffix in (
                    *_external.SOURCE_SUFFIXES,
                    *_external.BYTECODE_SUFFIXES,
                    *_external.EXTENSION_SUFFIXES,
                )
            ),
        )

    def editable_spec(
        self, mapping: "Mapping[str, str]", fullname: str
    ) -> "importlib.machinery.ModuleSpec | None":
        """What setuptools' editable finder of table `mapping` answers for `fullname`: the first
        of its candidate files that stands, with the loader `spec_from_file_location` gives it,
        as that finder makes it; a submodule of a mapped package searched in its directory."""
        if fullname in mapping:
            candidate = mapping[fullname]
            if not candidate.startswith("/"):
                # Taken against the working directory, which no fact of the lookup records.
                self._as_it_is("editable table", candidate, fullname)
            for file in self.editable_paths(candidate):
                if self.exists(file):
                    self._digest(self._status(file)[1])
                    return _external.spec_from_file_location(fullname, file)
            return None
        parent = fullname.rpartition(".")[0]
        return self.path_spec(fullname, [mapping[parent]]) if parent in mapping else None

    def finder_spec(
        self, finder: "Any", name: str, search: "Sequence[str] | None" = None
    ) -> "importlib.machinery.ModuleSpec | None":
        mapping = editable_mapping(finder)
        if mapping is not None:
            return self.editable_spec(mapping, name)
        self._as_it_is("meta-path finder", finder, name, search)
        return finder.find_spec(name, search)

    def extend_path(self, path: object, name: str) -> object:
        if not isinstance(path, list):
            return path
        extended: list[object] = list(path)  # pyright: ignore[reportUnknownArgumentType] - pkgutil accepts arbitrary lists
        parent, _dot, final = name.rpartition(".")
        search: Sequence[object]
        if parent:
            try:
                search = sys.modules[parent].__path__
            except (KeyError, AttributeError):
                return extended
        else:
            search = sys.path
        for entry in search:
            if not isinstance(entry, str):  # pyright: ignore[reportUnnecessaryIsInstance] - sys.path may contain non-strings
                continue
            finder, _ = self._finder(entry)
            portions = ()
            if finder is not None and not hasattr(finder, "find_spec"):
                if hasattr(finder, "find_loader"):
                    portions = finder.find_loader(final)[1]
            elif not self._programs_none(entry):
                found = self.entry_spec(entry, final, finder)
                portions = () if found is None else found.submodule_search_locations or ()
            for portion in portions:
                if portion not in extended:
                    extended.append(portion)
            file = _external._path_join(entry, name + ".pkg")
            if not self.is_file(file):
                continue
            try:
                io = sys.modules["_io"]
                text = io.TextIOWrapper(io.BytesIO(self.read_bytes(file))).read()
            except OSError as error:
                sys.stderr.write(f"Can't open {file}: {error}\n")
                continue
            for line in text.split("\n"):
                if line and not line.startswith("#"):
                    extended.append(line)
        return extended

    def _changed(self, path: object) -> bool:
        """Whether the run's earlier writes decide an entry on the way to the file `path` (a
        restore, a removal, a link a restore makes), which a loader then reads through the
        backend. Asked of every file a loader reads, so it records no fact: the lookup that found
        the file records its own."""
        if not self.backend:
            return False
        try:
            text = _external._os.fspath(path)
        except TypeError:
            return False
        if not isinstance(text, str):
            return False
        backend = self.backend
        try:
            found = self._walk.resolve_path(
                text, False, backend.entry, backend.link, backend.searchable
            )
        except ValueError:
            return False
        return found.touched

    def _data(
        self, held: "Callable[..., bytes]", loader: object, path: object, frame: "Any"
    ) -> bytes:
        """Serve changed files through the backend. Record import-system reads and a watched
        loader's reads of its own module file (`_own_read`), from any calling frame. Other reads
        of unchanged files, such as a module's resource reads, remain that program's own reads."""
        try:
            spelled = _external._os.fspath(path)
        except TypeError:
            spelled = None
        text = spelled if isinstance(spelled, str) else None
        own_file = False
        reading = self._reading.get(id(loader)) if self._reading else None
        if reading is not None and text is not None:
            own_file = self._own_read(text, frame, reading[0])
            if own_file:
                reading[1][0] = True
        if text is not None and self._changed(text):
            return self.read_bytes(text)
        if (
            self.observe is None
            or text is None
            or (frame.f_code not in _IMPORT_LOADS and not own_file)
        ):
            return held(loader, path)
        key = self._absolute(text)
        try:
            data = held(loader, path)
        except OSError as error:
            self._seen("bytes", key, _error(error))
            raise
        self._seen("bytes", key, data)
        return data

    def _own_read(self, text: str, frame: "Any", file: str) -> bool:
        """Whether a read of `text` that `frame` asks of the patched `get_data` reads the module
        file `file` of a watched load: that file, whatever path form named it; or the bytecode
        Python's `SourceLoader.get_code` reads for that file, named by that frame's own
        `source_path` (a loader may cache its bytecode elsewhere than `cache_from_source` says)."""
        source = self._absolute(file)
        if self._absolute(text) == source:
            return True
        if frame.f_code is not _SOURCE_GET_CODE:
            return False
        given = frame.f_locals.get("source_path")
        return isinstance(given, str) and self._absolute(given) == source

    def _extension(self, spec: "importlib.machinery.ModuleSpec") -> "types.ModuleType":
        """The extension module `spec` names at a file the run's earlier writes change, created
        as the run creates it once they ran: from the private copy of the object a restore leaves
        there (`Backend.extension`), or, where they leave a link to a file that stands, from that
        file; its module's file is `spec.origin` all the same."""
        origin = str(spec.origin)
        _mode, reached = self._status(origin)
        if self._digest(reached) is None:
            location, private = reached, False
        else:
            location, private = self.backend.extension(reached), True
            if location is None:
                raise ImportError(
                    "Pivot could not read " + origin + " as the run's writes leave it",
                    name=spec.name,
                )
        made = _bootstrap.ModuleSpec(spec.name, spec.loader, origin=location)
        try:
            module = self.backend.create_dynamic(made)
        except ImportError as error:
            if not private or not _extension_location_error(error):
                raise
            limit = (
                PLATFORM_LIMIT_PREFIX
                + " this platform forbids executing a restored extension module from its "
                + "anonymous memory file or private temporary copy; the run loads it from the "
                + "workspace instead."
            )
            first = not PLATFORM_LIMITS
            # Recorded before the line is written, so the report names the limit even where the
            # program's standard error refuses the write (a closed descriptor).
            PLATFORM_LIMITS.append(limit)
            if first:
                try:  # noqa: SIM105 - this module imports no contextlib (see its docstring)
                    sys.stderr.write(limit + "\n")
                except OSError:
                    pass
            raise
        # A single-phase extension's creation names the copy as its file, which an import keeps.
        module.__file__ = origin
        module.__spec__ = spec
        return module

    def install(
        self,
        path_finder: "Any",
        tool: int | None = None,
        started: "Callable[..., None] | None" = None,
    ) -> None:
        """Install lookup and file-read hooks, undone by `close`.

        `FileFinder` tables and setuptools' editable finders look through the backend.
        Changed files bypass bytecode; changed extensions load from the backend's copy.
        Untouched archives keep zipimport's finder and loader; changed archives are read
        through the backend (`_route`), and zipimport's own member reader, wherever the
        program's code calls it with an entry of a changed archive's table, reads that archive's
        restored bytes (`_archive_bytes`). Loaders from `FileFinder` tables are checked at lookup
        or after a watched load. An entry whose `None` the program cached in
        `sys.path_importer_cache` gives no finder, as in the run (`_programs_none`); each `None`
        held at the first install is the child's own."""
        overlay = self
        if self._own_nones is None:
            self._own_nones = {
                entry for entry, held in sys.path_importer_cache.items() if held is None
            }
            self._own_epoch = _external._NamespacePath._epoch
        file_loader: Any = _external.FileLoader
        source_loader: Any = _external.SourceFileLoader
        extension_loader: Any = _external.ExtensionFileLoader
        get_data: Callable[[object, object], bytes] = file_loader.__dict__["get_data"]

        def entry_finder(entry: str) -> object:
            finder, programs_none = overlay._finder(entry)
            if programs_none:
                return None
            if finder is None or is_zipimporter(finder) or filesystem_loaders(finder) is not None:
                return _EntryFinder(overlay, entry, finder)
            return finder

        def read_data(loader: object, path: object) -> bytes:
            return overlay._data(get_data, loader, path, sys._getframe(1))  # pyright: ignore[reportPrivateUsage] - the calling frame decides what the read is

        def stats(loader: object, path: object) -> object:
            del loader
            if overlay._changed(path):
                raise OSError(
                    errno.ESTALE, "the run's writes change this file: no bytecode is cached", path
                )
            return overlay.backend.path_stats(_external._os.fspath(path))

        def created(loader: object, spec: "importlib.machinery.ModuleSpec") -> object:
            del loader
            if overlay._changed(spec.origin):
                return overlay._extension(spec)
            return overlay.backend.create_dynamic(spec)

        try:
            self._patches.append(
                (path_finder, "_path_importer_cache", vars(path_finder)["_path_importer_cache"])  # pyright: ignore[reportUnknownArgumentType]
            )
            path_finder._path_importer_cache = staticmethod(entry_finder)
            self.patch_finders()
            patched: tuple[tuple[Any, str, object], ...] = (
                (file_loader, "get_data", read_data),
                (source_loader, "path_stats", stats),
                (extension_loader, "create_module", created),
            )
            for owner, name, replacement in patched:
                held: object = owner.__dict__[name]
                self._patches.append((owner, name, held))
                setattr(owner, name, replacement)
            self._reads = (read_data, stats)
            self._unserve = self._archives.serve_data(self._archive_bytes)
            self._install_observer(tool, started)
        except BaseException:
            # This module imports only `sys` and `errno` (see its docstring), so no contextlib.
            try:  # noqa: SIM105
                self.close()
            except BaseException:
                pass
            raise

    def patch_finders(self) -> None:
        """Have each setuptools editable finder `sys.meta_path` holds look through the backend,
        one installed since this overlay was (by a `.pth` line, for one) included, undone by
        `close`."""
        for finder in sys.meta_path:
            mapping = editable_mapping(finder)
            if mapping is None:
                continue
            held = vars(finder).get("find_spec")
            if held is None or isinstance(getattr(held, "__func__", None), _EditableFind):
                continue
            self._patches.append((finder, "find_spec", held))
            finder.find_spec = staticmethod(_EditableFind(self, mapping))

    def _patch_pkgutil(self) -> None:
        held = sys.modules.get("pkgutil")
        if held is None:
            return
        if self._loading is not None:
            self._restore_loading()
        # A program's own module of that name is imported as the run imports it.
        if getattr(held, "__file__", None) != _STDLIB_PKGUTIL:
            return
        if vars(held).get("extend_path") != self.extend_path:
            self._patches.append((held, "extend_path", vars(held)["extend_path"]))
            vars(held)["extend_path"] = self.extend_path
        if vars(held).get("get_importer") != self.get_importer:
            self._patches.append((held, "get_importer", vars(held)["get_importer"]))
            vars(held)["get_importer"] = self.get_importer

    def _restore_loading(self) -> None:
        # Only our own wrapper is put back: code that replaced it since keeps its replacement.
        original, wrapper = self._loading or (None, None)
        self._loading = None
        if vars(_bootstrap).get("_find_and_load_unlocked") is wrapper:
            vars(_bootstrap)["_find_and_load_unlocked"] = original

    def _add_local(self, code: "Any", event: int) -> None:
        monitoring = sys.monitoring
        assert self._tool is not None
        held = monitoring.get_local_events(self._tool, code)
        monitoring.set_local_events(self._tool, code, held | event)
        self._local.append((code, event))

    def _install_observer(self, tool: int | None, started: "Callable[..., None] | None") -> None:
        self._patch_pkgutil()
        if tool is None:
            # With no monitoring tool given, the overlay takes none, so a prediction holds no
            # more than its run; until pkgutil loads, its import alone is wrapped to patch its
            # path extension.
            if "pkgutil" in sys.modules:
                return
            find_and_load = _bootstrap._find_and_load_unlocked

            def loaded(name: str, import_: "Any") -> "Any":
                module = find_and_load(name, import_)
                if name == "pkgutil":
                    self._patch_pkgutil()
                return module

            self._loading = (find_and_load, loaded)
            vars(_bootstrap)["_find_and_load_unlocked"] = loaded
            return
        monitoring = sys.monitoring
        self._tool = tool
        self._started = started
        monitoring.register_callback(tool, monitoring.events.PY_RETURN, self._dispatch)
        if started is not None:
            monitoring.register_callback(tool, monitoring.events.PY_START, self._dispatch)
        if "pkgutil" not in sys.modules:
            self._add_local(
                _bootstrap._find_and_load_unlocked.__code__, monitoring.events.PY_RETURN
            )

    def _dispatch(self, code: "Any", offset: int, *value: object) -> None:
        frame = sys._getframe(1)  # pyright: ignore[reportPrivateUsage] - monitoring callback's executing frame
        if value:
            if frame.f_locals.get("name") == "pkgutil":
                self._patch_pkgutil()
        elif self._started is not None:
            self._started(code, offset, frame)

    def close(self) -> None:
        tool, self._tool = self._tool, None
        try:
            if tool is not None:
                monitoring = sys.monitoring
                try:
                    for code, event in reversed(self._local):
                        held = monitoring.get_local_events(tool, code)
                        monitoring.set_local_events(tool, code, held & ~event)
                    monitoring.register_callback(tool, monitoring.events.PY_RETURN, None)
                    if self._started is not None:
                        monitoring.register_callback(tool, monitoring.events.PY_START, None)
                finally:
                    self._started = None
                    self._local.clear()
        finally:
            if self._loading is not None:
                self._restore_loading()
            for owner, name, previous in reversed(self._patches):
                setattr(owner, name, previous)
            self._patches.clear()
            unserve, self._unserve = self._unserve, None
            if unserve is not None:
                unserve()
            self._reads = None
            self._bypassed.clear()
            self._watched.clear()
            self._reading.clear()
            # A deferred load left here had not run at the last `run_deferred`: what a later
            # read of its module runs is outside the imports this overlay judges.
            self._deferred.clear()
            self._archive_data.clear()


class _EntryFinder:
    def __init__(self, overlay: Overlay, entry: str, finder: "Any") -> None:
        self.overlay: Overlay = overlay
        self.entry: str = entry
        self.finder: Any = finder

    def find_spec(
        self, fullname: str, target: object = None
    ) -> "importlib.machinery.ModuleSpec | None":
        return self.overlay.entry_spec(self.entry, fullname, self.finder, target)

    def invalidate_caches(self) -> None:
        invalidate = getattr(self.finder, "invalidate_caches", None)
        if invalidate is not None:
            invalidate()


class _EditableFind:
    def __init__(self, overlay: Overlay, mapping: "Mapping[str, str]") -> None:
        self.overlay: Overlay = overlay
        self.mapping: Mapping[str, str] = mapping

    def __call__(
        self, fullname: str, path: object = None, target: object = None
    ) -> "importlib.machinery.ModuleSpec | None":
        return self.overlay.editable_spec(self.mapping, fullname)


def start_path_off() -> "list[str]":
    """Take the program's own search path entry (none in safe-path mode) off `sys.path`, as a
    child Pivot starts with `-S` does before it imports anything but `sys` and this file, so that
    no file of Pivot's working directory under `-c` replaces a module it or `run_site` imports
    (`os` and `site` among them, where frozen modules are off). The entry, which `run_site` puts
    back (`start_path_back` where no startup runs)."""
    first = [] if sys.flags.safe_path else sys.path[:1]
    del sys.path[: len(first)]
    return first


def start_imports() -> frozenset[str]:
    """Import `io`, `os` and `site`, as a normal start does before anything else, and give the
    modules this interpreter holds then (`Overlay.run_startup`). Each child Pivot starts that
    runs site's startup calls it before any import of its own loads a module from a file."""
    for name in ("io", "os", "site"):
        __import__(name)
    return frozenset(sys.modules)


def pythonpath_back(fields: "Sequence[str]") -> "list[str]":
    """Put `PYTHONPATH` back in the environment of this child, which Pivot starts without it so
    that the interpreter's own start reads no directory it names, from its input fields
    (`import_origin.pythonpath_fields`: none where a worker has none, else its value, then the
    entries it adds to the search path). Those entries, none where the environment is ignored,
    which `run_site` puts on that path before startup (`start_path_back` where no startup runs),
    as a worker's start has them."""
    if not fields:
        return []
    value, *entries = fields
    encoded = value.encode(sys.getfilesystemencoding(), "surrogateescape")
    _external._os.environ[b"PYTHONPATH"] = encoded
    _external._os.putenv(b"PYTHONPATH", encoded)
    held_os = sys.modules.get("os")
    if held_os is not None:
        held_os.environ["PYTHONPATH"] = value
    return [] if sys.flags.ignore_environment else entries


def start_path_back(first: "Sequence[str]", added: "Sequence[str]") -> None:
    """Put the program's own entry and the entries `PYTHONPATH` adds (`start_path_off`,
    `pythonpath_back`) in front of `sys.path`, in their order, where no startup runs."""
    sys.path[:0] = [*first, *added]


def run_site(
    overlay: Overlay,
    path_finder: "Any",
    first: "Sequence[str]",
    added: "Sequence[str]",
    imports: "Sequence[str]" = (),
    *,
    start_held: frozenset[str],
) -> frozenset[str]:
    """Run site's startup (`site.main()`), which an interpreter Pivot starts with `-S` skipped,
    then import `imports`, through `overlay`, installed for them with `path_finder`: their
    imports go through its lookup, each editable finder startup or those imports install is
    patched before each lookup of `sys.meta_path` they make (`Overlay.patch_lookups`), and
    `site`'s own checks of each path, listing of each site directory, `os.lstat` and read of
    each `.pth` file, and `venv`'s read of the venv's `pyvenv.cfg` with the builtin `open`, which
    bypass the import system, go through its reads, each recorded where it records facts. A
    `.pth` line runs with `site`'s `exec` and `open` the builtins, but the `os`, `io` and `venv`
    of `site`'s namespace are Pivot's while startup runs, which a line that uses them without
    importing them meets. A loader note startup's code makes is startup's
    (`Overlay.of_startup`), and `start_held`, what `start_imports` gave the caller, is the rest
    of the modules whose code is startup's (`Overlay.run_startup`). The modules site's startup
    imported.

    `first` is the entry `start_path_off` took off, and `added` the entries `PYTHONPATH` adds
    (`pythonpath_back`). A normal start has the entries of its environment on its path as its
    startup runs, so `added` goes on before startup; it runs startup before it puts its own entry
    first, so site, which makes each entry it holds absolute, leaves that one as given: `first` is
    put back once startup ran, before `imports`.

    Before startup runs, `sys.flags` is rebound to a worker's (`_flags_of_a_worker`)."""
    import io
    import os
    import site

    _flags_of_a_worker()
    namespace = site.__dict__
    held = {name: namespace.get(name, _MISSING) for name in ("os", "io", "venv", "open")}
    venv: Callable[..., object] = namespace["venv"]
    site_io = _SiteIo(overlay, io)

    def put_back(name: str) -> None:
        value = held[name]
        if value is _MISSING:
            namespace.pop(name, None)
        else:
            namespace[name] = value

    def read_config(path: str, *, encoding: str | None = None) -> object:
        # `venv`'s read of `pyvenv.cfg` comes before it runs any `.pth` line (its
        # `addsitepackages`), each of which finds the builtin `open` again.
        put_back("open")
        return io.TextIOWrapper(io.BytesIO(overlay.read_bytes(path)), encoding=encoding)

    def venv_through(*args: object, **kwargs: object) -> object:
        namespace["open"] = read_config
        try:
            return venv(*args, **kwargs)
        finally:
            put_back("open")

    overlay.install(path_finder)
    try:
        through = {"os": _SiteOs(overlay, os), "io": site_io, "venv": venv_through}
        namespace.update(through)
        sys.path[:0] = added
        undo = overlay.patch_lookups()
        try:
            try:
                imported = overlay.run_startup(site.main, start_held)
            finally:
                sys.path[:0] = first
                for name in held:
                    put_back(name)
            for name in imports:
                __import__(name)
        finally:
            undo()
    finally:
        # The caller installs the overlay again for its own imports, from what startup left.
        overlay.close()
    return imported


def _flags_of_a_worker() -> None:
    """Rebind `sys.flags` to this interpreter's own flags but with `no_site` 0, of the same type
    (its `__replace__`): `run_site` runs only where the child Pivot's `-S` start models starts
    without `-S` (a child whose launcher gives it `-S` runs no startup here). So `.pth` lines,
    `sitecustomize`, `usercustomize` and the code the child runs after them read a worker's
    flags, and so do `subprocess` and `multiprocessing` for each Python child they start
    (`_args_from_interpreter_flags`). C code that reads the interpreter's own configuration
    still sees `-S`. `site` reads `no_site` only as it is imported, which is before this."""
    sys.flags = sys.flags.__replace__(no_site=0)


class _SitePath:
    """`os.path` as `site` reads it while its startup runs through the overlay (`run_site`):
    whether a path stands, as the overlay finds it, False where it cannot be reached, as
    `os.path`'s checks give."""

    def __init__(self, overlay: Overlay, os_module: "types.ModuleType") -> None:
        self._overlay: Overlay = overlay
        self._os: types.ModuleType = os_module

    def __getattr__(self, name: str) -> object:
        return getattr(self._os.path, name)

    def exists(self, path: str) -> bool:
        try:
            return self._overlay.exists(self._os.fspath(path))
        except (OSError, ValueError):
            return False

    def isdir(self, path: str) -> bool:
        return self._overlay.is_dir(self._os.fspath(path))

    def isfile(self, path: str) -> bool:
        return self._overlay.is_file(self._os.fspath(path))


class _SiteOs:
    """`os` as `site` reads it while its startup runs through the overlay (`run_site`): each
    directory listed, and each `.pth` file's entry and flags (`Overlay.entry_flags`), as the
    overlay finds them, in a stat result `site` can read on every platform."""

    def __init__(self, overlay: Overlay, os_module: "types.ModuleType") -> None:
        self._overlay: Overlay = overlay
        self._os: types.ModuleType = os_module
        self.path: _SitePath = _SitePath(overlay, os_module)

    def __getattr__(self, name: str) -> object:
        return getattr(self._os, name)

    def listdir(self, path: str) -> list[str]:
        return self._overlay.listdir(self._os.fspath(path))

    def lstat(self, path: str) -> object:
        os = self._os
        text: str = os.fspath(path)
        parent = self._overlay.resolution(os.path.dirname(text))
        if not parent.reached:
            looked = parent.looked or errno.ENOENT
            raise OSError(looked, os.strerror(looked), text)
        mode, flags = self._overlay.entry_flags(os.path.join(parent.path, os.path.basename(text)))
        if mode is None:
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), text)
        # A field a ten-item result leaves out reads None, which `site` cannot test for a
        # flag; the ones it reads are given where this platform's results carry them.
        given = {
            name: 0 for name in ("st_flags", "st_file_attributes") if hasattr(os.stat_result, name)
        }
        if flags is not None:
            given["st_flags"] = flags
        return os.stat_result((mode, 0, 0, 1, 0, 0, 0, 0, 0, 0), given)


class _SiteIo:
    """`io` as `site` reads it while its startup runs through the overlay (`run_site`): each
    `.pth` file's bytes as the overlay reads them."""

    def __init__(self, overlay: Overlay, io_module: "types.ModuleType") -> None:
        self._overlay: Overlay = overlay
        self._io: types.ModuleType = io_module

    def __getattr__(self, name: str) -> object:
        return getattr(self._io, name)

    def open_code(self, path: str) -> object:
        return self._io.BytesIO(self._overlay.read_bytes(path))


def _extension_location_error(error: ImportError) -> bool:
    """Whether the dynamic loader names an executable mapping refused at the scratch path."""
    message = str(error)
    return any(
        phrase in message
        for phrase in ("failed to map segment", "Operation not permitted", "Permission denied")
    )
