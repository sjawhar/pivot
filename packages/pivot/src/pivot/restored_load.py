"""The import lookup of Pivot's predictions: what a new worker's imports find once the run's earlier
writes ran (`Overlay`), read through a `Backend`: in the parent, a prediction's view of those
writes (`view_finder.ViewBackend`); in a child, the records the parent gives it of each path they
change (`restored_records.RecordsBackend`). In a child each finder keeps its own spec and loader,
and every file loader reads a file the writes change as they leave it (`Overlay.install`).
Pivot's hidden-dependency probe (`executor.admission`) and the interpreter that confirms a
worker's imports (`import_origin.report_worker_origins`) both run it.

A child loads this module from its file, or runs its source, before it imports filesystem
modules, so the module imports only the built-in `errno` and the already-held `sys`: the load
adds no filesystem module the child measures. The realpath walk (`path_walk`) and zipimport's
reader (`restored_archive`), loaded the same way, it is given."""

import errno
import sys

# Read as a static condition by the type checkers; at run time this module imports only `errno`
# and `sys`.
TYPE_CHECKING = False
if TYPE_CHECKING:
    import importlib.abc
    import importlib.machinery
    import types
    from collections.abc import Callable, Mapping, Sequence
    from typing import Any, Protocol

    from pivot import path_walk, restored_archive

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
        it, with whether it is removed and whether the writes decided it; a symlink's target;
        search permission; a directory's names; the digest of the object a restore leaves at
        a file (None for a file it leaves to the disk); a file's bytes; and the private copy a
        restored extension module is created from (None where none is made)."""

        def entry(self, path: str) -> tuple[int | None, bool, bool]: ...
        def link(self, path: str) -> str: ...
        def searchable(self, path: str) -> tuple[bool, bool]: ...
        def listdir(self, path: str) -> list[str]: ...
        def digest(self, path: str) -> str | None: ...
        def read_bytes(self, path: str) -> bytes: ...
        def extension(self, path: str) -> str | None: ...

    class Archives(Protocol):
        """zipimport's reads of an archive's bytes (`restored_archive`)."""

        def spec(
            self, data: bytes, archive: str, inside: str, name: str
        ) -> importlib.machinery.ModuleSpec | None: ...
        def directory(
            self, data: bytes, archive: str
        ) -> tuple[tuple[str, restored_archive.TocEntry], ...]: ...
        def member(self, data: bytes, toc_entry: restored_archive.TocEntry) -> bytes: ...


PLATFORM_LIMIT_PREFIX = "Pivot prediction platform limit:"
# Each platform limit this interpreter met (a child's), named in its report.
PLATFORM_LIMITS = list[str]()

# The import system's own modules, which every interpreter holds from its start.
_bootstrap = sys.modules["_frozen_importlib"]
_external = sys.modules["_frozen_importlib_external"]
_imp = sys.modules["_imp"]
_zipimport = sys.modules["zipimport"]
# The code every hook `FileFinder.path_hook` makes runs, whatever its loader table.
_PATH_HOOK_CODE = _external.FileFinder.path_hook().__code__
# The loaders' reads of a module's own source and bytecode, which `get_data` serves an import.
_IMPORT_LOADS = (
    _external.SourceLoader.get_code.__code__,
    _external.SourcelessFileLoader.get_code.__code__,
)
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


def path_hook_loaders(hook: object) -> "Loaders | None":
    """The suffixes and loaders a filesystem finder `hook` makes tries, in its order, where `hook`
    is one `FileFinder.path_hook` made for Python's own `FileFinder` (or a subclass that keeps
    its `find_spec`); None for any other hook, which is asked as it is."""
    held: Any = hook
    if getattr(held, "__code__", None) is not _PATH_HOOK_CODE:
        return None
    cells = dict(zip(_PATH_HOOK_CODE.co_freevars, held.__closure__, strict=True))
    if getattr(cells["cls"].cell_contents, "find_spec", None) is not _external.FileFinder.find_spec:
        return None
    return tuple(
        (suffix, loader)
        for loader, suffixes in cells["loader_details"].cell_contents
        for suffix in suffixes
    )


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


def read_answer(data: bytes) -> "tuple[str, str]":
    """The answer a child reports for `data`, bytes a read of the disk gave it: their hash, by
    the hash every interpreter holds from its start (`_imp.source_hash`), which the parent checks
    against the bytes it reads there again, so the report carries no file's bytes."""
    return "read", _imp.source_hash(_external._RAW_MAGIC_NUMBER, data).hex()


def _with_suffix(path: str, suffix: str) -> str:
    """`pathlib.Path(path).with_suffix(suffix)`, as a string."""
    head, slash, name = path.rpartition("/")
    dot = name.rfind(".")
    stem = name[:dot] if 0 < dot < len(name) - 1 else name
    return head + slash + stem + suffix


def _error(error: BaseException) -> "tuple[str, str, int | None]":
    """The answer of a read that raised `error`."""
    return "error", type(error).__name__, getattr(error, "errno", None)


def _table(files: "Mapping[str, Sequence[object]]") -> "tuple[tuple[str, tuple[object, ...]], ...]":
    """zipimport's table of an archive's members, each entry without the path it joins to the
    archive's name, which only that name decides."""
    return tuple(sorted((name, tuple(entry)[1:]) for name, entry in files.items()))


class _Asked:
    """The answers of the facts of one kind an ask records (`Overlay.fact`)."""

    def __init__(self, op: str) -> None:
        self.op: str = op
        self.answers: list[object] = []

    def __call__(self, op: str, _path: str, answer: object) -> None:
        if op == self.op:
            self.answers.append(answer)


class Overlay:
    """The one filesystem and editable lookup path of a parent's view and both children. The
    backend supplies component facts and bytes, `walk` walks a path as `os.path.realpath` does
    (`path_walk`), `archive` reads zip archives as zipimport does (`restored_archive`); `observe`
    receives each fact the lookup reads. `importer` gives the finder of a search path entry; the
    interpreter's own (`PathFinder._path_importer_cache`) where none is given, as a child's
    imports ask it. `asked` is told each finder, path hook and loader the lookup asks or makes
    as it is, whose reads it does not record (`_as_it_is`)."""

    def __init__(
        self,
        backend: "Backend",
        walk: "Walk",
        archive: "Archives",
        *,
        observe: "Callable[[str, str, object], None] | None" = None,
        importer: "Callable[[str], Any] | None" = None,
        asked: "Callable[[str, object, str, object], None] | None" = None,
    ) -> None:
        self.backend: Backend = backend
        self.observe: Callable[[str, str, object], None] | None = observe
        self._walk: Walk = walk
        self._archives: Archives = archive
        self._importer: Callable[[str], Any] = (
            _external.PathFinder._path_importer_cache if importer is None else importer
        )
        self._asked: Callable[[str, object, str, object], None] | None = asked
        self._tool: int | None = None
        self._owns_tool: bool = False
        self._started: Callable[..., None] | None = None
        self._local: list[tuple[Any, int]] = []
        self._loading: tuple[Callable[..., Any], Callable[..., Any]] | None = None
        self._patches: list[tuple[Any, str, Any]] = []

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

    def _member_key(self, archive: str, toc_entry: "Sequence[object]") -> str:
        """The key of zipimport's read of a member at table entry `toc_entry` of `archive`: the
        archive's absolute path, then the entry's numbers, without the path it joins to the
        archive's name."""
        return ":".join((self._absolute(str(archive)), *(str(number) for number in toc_entry[1:])))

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
            case "archive-directory":
                self._archive_directory(key)
            case "archive-member":
                self._archive_member(key)
            case _:
                raise ValueError("not an import fact: " + op)

    def resolution(self, path: str, whole: bool = False) -> "path_walk.PathResolution":
        return self._walk.resolve_path(path, whole, self._entry, self._link, self._searchable)

    def realpath(self, path: str) -> str:
        return self.resolution(path, True).path

    def _status(self, path: str) -> "tuple[int, str]":
        found = self.resolution(path)
        if not found.reached:
            raise OSError(found.looked or errno.ENOENT, "Import path cannot be read", path)
        mode = self._entry(found.path)[0]
        if mode is None:
            raise FileNotFoundError(errno.ENOENT, "No such file or directory", path)
        return mode, found.path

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
        (`install`)."""
        _mode, reached = self._status(file)
        self._digest(reached)
        self._as_it_is("loader", loader, name)
        return _external.spec_from_file_location(
            name,
            file,
            loader=loader(name, file),
            submodule_search_locations=None if package is None else [package],
        )

    def _archive(self, entry: str, name: str) -> "importlib.machinery.ModuleSpec | None":
        candidate = self._absolute(entry)
        inside: list[str] = []
        while True:
            if self.is_file(candidate):
                try:
                    data = self.read_bytes(candidate)
                except OSError:
                    return None
                return self._archives.spec(data, candidate, "/".join(reversed(inside)), name)
            parent = self._walk.parent(candidate)
            if parent == candidate:
                return None
            inside.append(candidate.rpartition("/")[2])
            candidate = parent

    def _archive_directory(self, archive: str) -> None:
        """Read the table zipimport lists of the archive at the absolute path `archive`, as it
        lists none of one it cannot open, recording it."""
        try:
            data = self.read_bytes(archive)
        except OSError:
            table: object = ()
        else:
            table = _table(dict(self._archives.directory(data, archive)))
        self._seen("archive-directory", archive, table)

    def _archive_member(self, key: str) -> None:
        """Read the member bytes zipimport reads at `key` (`_member_key`), recording them."""
        archive, *numbers = key.rsplit(":", 7)
        compress, data_size, size, offset, time, date, crc = (int(number) for number in numbers)
        try:
            answer: object = self._archives.member(
                self.read_bytes(archive),
                (archive, compress, data_size, size, offset, time, date, crc),
            )
        except Exception as error:  # noqa: BLE001 - zipimport's own failure is the answer
            answer = _error(error)
        self._seen("archive-member", key, answer)

    def entry_spec(
        self, entry: str, name: str, finder: "Any", target: object = None
    ) -> "importlib.machinery.ModuleSpec | None":
        """What the finder `finder` of search path entry `entry` answers for module `name` once
        the run's earlier writes ran: Python's own filesystem finder and zipimport's read
        through the backend, every other finder asked as it is; for an entry no hook takes on the
        disk (`finder` None), the finder the run's new worker makes (`_hooked_spec`)."""
        if finder is None:
            return self._hooked_spec(entry, name, target)
        if is_zipimporter(finder):
            # Whether the writes touch the archive, and the members `find_spec` reads, are no fact
            # this lookup records.
            self._as_it_is("zipimporter", finder, name)
            archive = self._absolute(finder.archive)
            found = self.resolution(archive)
            if not found.reached or found.touched or self.backend.digest(found.path) is not None:
                return self._hooked_spec(entry, name, target)
            if self.observe is not None:
                try:
                    files = finder._get_files()
                except Exception as error:
                    self._seen("archive-directory", archive, _error(error))
                    raise
                self._seen("archive-directory", archive, _table(files))
            return finder.find_spec(name, target)
        loaders = filesystem_loaders(finder)
        if loaders is None:
            self._as_it_is("path entry finder", finder, name)
            return finder.find_spec(name, target)
        if not self.is_dir(finder.path):
            return self._archive(entry, name)
        return self._directory_spec(finder.path, name, loaders)

    def _hooked_spec(
        self, entry: str, name: str, target: object
    ) -> "importlib.machinery.ModuleSpec | None":
        """What the finder a new worker's path hooks make for `entry`, as the run's earlier writes
        leave it, answers: zipimport's for a file at or above it, read through the backend;
        else the first hook in `sys.path_hooks` that takes it, `FileFinder.path_hook`'s with its
        own loader table through the backend, any other asked as it is."""
        directory = self._absolute(entry)
        if not self.is_dir(directory):
            return self._archive(entry, name)
        for hook in tuple(sys.path_hooks):
            loaders = path_hook_loaders(hook)
            if loaders is not None:
                return self._directory_spec(directory, name, loaders)
            if hook is _zipimport.zipimporter:
                continue
            self._as_it_is("path hook", hook, name)
            try:
                finder: Any = hook(entry)
            except ImportError:
                continue
            if is_zipimporter(finder) or filesystem_loaders(finder) is None:
                self._as_it_is("path entry finder", finder, name)
                return finder.find_spec(name, target)
            return self.entry_spec(entry, name, finder, target)
        return None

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
        through `entry_spec`, without making a lazy namespace path."""
        portions = list[str]()
        for entry in sys.path if path is None else path:
            if not isinstance(entry, str):
                continue
            found = self.entry_spec(entry, name, self._importer(entry))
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
            finder = self._importer(entry)
            portions = ()
            if finder is not None and not hasattr(finder, "find_spec"):
                if hasattr(finder, "find_loader"):
                    portions = finder.find_loader(final)[1]
            else:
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
        self, held: "Callable[..., bytes]", loader: object, path: object, caller: object
    ) -> bytes:
        """`FileLoader.get_data` (`held`) of `loader`, for every file loader of a child: a file
        the run's earlier writes change, as they leave it (`_changed`), read through the backend
        with its facts recorded; any other as the disk stands, its bytes recorded where an
        import's own load of a module's source or bytecode (`caller`) reads them. A read a
        module's code makes through it (`pkgutil.get_data`) of a file the writes leave alone is
        that code's, like every other file read of it, and no import fact."""
        if self._changed(path):
            return self.read_bytes(_external._os.fspath(path))
        if self.observe is None or caller not in _IMPORT_LOADS or not isinstance(path, str):
            return held(loader, path)
        key = self._absolute(path)
        try:
            data = held(loader, path)
        except OSError as error:
            self._seen("bytes", key, _error(error))
            raise
        self._seen("bytes", key, data)
        return data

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
            module = _imp.create_dynamic(made)
        except ImportError as error:
            if not private or not _extension_location_error(error):
                raise
            limit = (
                PLATFORM_LIMIT_PREFIX
                + " this platform forbids executing a restored extension module from its "
                + "anonymous memory file or private temporary copy; the run loads it from the "
                + "workspace instead."
            )
            if not PLATFORM_LIMITS:
                sys.stderr.write(limit + "\n")
            PLATFORM_LIMITS.append(limit)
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
        """Make this interpreter's imports read through the overlay: `path_finder` asks each
        search path entry's finder through it (`entry_spec`), setuptools' editable finders look
        their tables up through it (`editable_spec`), and every file loader reads a file the run's
        earlier writes change as they leave it (`_data`), takes no cached bytecode of it, and
        creates an extension module there from the object they leave (`_extension`); each finder
        keeps its own spec and loader. Undone by `close`."""
        overlay = self
        importer = self._importer
        file_loader: Any = _external.FileLoader
        source_loader: Any = _external.SourceFileLoader
        extension_loader: Any = _external.ExtensionFileLoader
        get_data: Callable[[object, object], bytes] = file_loader.__dict__["get_data"]
        path_stats: Callable[[object, object], object] = source_loader.__dict__["path_stats"]
        create_module: Callable[[object, object], object] = extension_loader.__dict__[
            "create_module"
        ]

        def entry_finder(entry: str) -> object:
            finder = importer(entry)
            if finder is None or is_zipimporter(finder) or filesystem_loaders(finder) is not None:
                return _EntryFinder(overlay, entry, finder)
            return finder

        def read_data(loader: object, path: object) -> bytes:
            return overlay._data(get_data, loader, path, sys._getframe(1).f_code)  # pyright: ignore[reportPrivateUsage] - the caller's code decides what the read is

        def stats(loader: object, path: object) -> object:
            if overlay._changed(path):
                raise OSError(
                    errno.ESTALE, "the run's writes change this file: no bytecode is cached", path
                )
            return path_stats(loader, path)

        def created(loader: object, spec: "importlib.machinery.ModuleSpec") -> object:
            if overlay._changed(spec.origin):
                return overlay._extension(spec)
            return create_module(loader, spec)

        try:
            self._patches.append(
                (path_finder, "_path_importer_cache", vars(path_finder)["_path_importer_cache"])  # pyright: ignore[reportUnknownArgumentType]
            )
            path_finder._path_importer_cache = staticmethod(entry_finder)
            for finder in sys.meta_path:
                mapping = editable_mapping(finder)
                if mapping is not None:
                    self._patches.append((finder, "find_spec", vars(finder)["find_spec"]))
                    finder.find_spec = staticmethod(_EditableFind(self, mapping))
            patched: tuple[tuple[Any, str, object], ...] = (
                (file_loader, "get_data", read_data),
                (source_loader, "path_stats", stats),
                (extension_loader, "create_module", created),
            )
            for owner, name, replacement in patched:
                held: object = owner.__dict__[name]
                self._patches.append((owner, name, held))
                setattr(owner, name, replacement)
            self._install_observer(tool, started)
        except BaseException:
            # This module imports only `sys` and `errno` (see its docstring), so no contextlib.
            try:  # noqa: SIM105
                self.close()
            except BaseException:
                pass
            raise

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
        if self.observe is None and tool is None:
            # Observing nothing takes no monitoring tool, so a prediction holds no more than its
            # run; until pkgutil loads, its import alone is wrapped to patch its path extension.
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
        if tool is None:
            tool = next((i for i in range(6) if monitoring.get_tool(i) is None), None)
            if tool is None:
                raise RuntimeError("every sys.monitoring tool id is in use")
            monitoring.use_tool_id(tool, "pivot import reads")
            self._owns_tool = True
        self._tool = tool
        self._started = started
        monitoring.register_callback(tool, monitoring.events.PY_RETURN, self._dispatch)
        if started is not None:
            monitoring.register_callback(tool, monitoring.events.PY_START, self._dispatch)
        if "pkgutil" not in sys.modules:
            self._add_local(
                _bootstrap._find_and_load_unlocked.__code__, monitoring.events.PY_RETURN
            )
        if self.observe is not None:
            monitoring.register_callback(tool, monitoring.events.PY_UNWIND, self._unwound)
            monitoring.set_events(tool, monitoring.get_events(tool) | monitoring.events.PY_UNWIND)
            for code in (_zipimport.zipimporter._get_files.__code__, _zipimport._get_data.__code__):
                self._add_local(code, monitoring.events.PY_RETURN)

    def _dispatch(self, code: "Any", offset: int, *value: object) -> None:
        frame = sys._getframe(1)  # pyright: ignore[reportPrivateUsage] - monitoring callback's executing frame
        if value:
            self._returned(code, frame, value[0])
        elif self._started is not None:
            self._started(code, offset, frame)

    def _returned(self, code: "Any", frame: "Any", value: object) -> None:
        if code is _zipimport.zipimporter._get_files.__code__:
            files: Any = value
            self._seen(
                "archive-directory", self._absolute(frame.f_locals["self"].archive), _table(files)
            )
        elif code is _zipimport._get_data.__code__:
            locals_ = frame.f_locals
            self._seen(
                "archive-member", self._member_key(locals_["archive"], locals_["toc_entry"]), value
            )
        elif frame.f_locals.get("name") == "pkgutil":
            self._patch_pkgutil()

    def _unwound(self, code: "Any", _offset: int, error: BaseException) -> None:
        frame = sys._getframe(1)  # pyright: ignore[reportPrivateUsage] - monitoring callback's executing frame
        if code is _zipimport._get_data.__code__:
            locals_ = frame.f_locals
            self._seen(
                "archive-member",
                self._member_key(locals_["archive"], locals_["toc_entry"]),
                _error(error),
            )
        elif code is _zipimport.zipimporter._get_files.__code__:
            self._seen(
                "archive-directory",
                self._absolute(frame.f_locals["self"].archive),
                _error(error),
            )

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
                    if self.observe is not None:
                        unwinding = monitoring.events.PY_UNWIND
                        monitoring.set_events(tool, monitoring.get_events(tool) & ~unwinding)
                        monitoring.register_callback(tool, unwinding, None)
                finally:
                    if self._owns_tool:
                        monitoring.free_tool_id(tool)
                    self._owns_tool = False
                    self._started = None
                    self._local.clear()
        finally:
            if self._loading is not None:
                self._restore_loading()
            for owner, name, previous in reversed(self._patches):
                setattr(owner, name, previous)
            self._patches.clear()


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


def named_limit(envelope: "Mapping[str, object] | None", stderr: bytes) -> str | None:
    """The platform limit a child met: the first its report `envelope` names
    (`PLATFORM_LIMITS`), else the first line of its `stderr` that names one, else None."""
    limits = None if envelope is None else envelope.get("platform_limits")
    if isinstance(limits, list | tuple):
        first = next(iter(limits), None)  # pyright: ignore[reportUnknownArgumentType, reportUnknownVariableType] - a child's report
        if isinstance(first, str):
            return first
    for line in stderr.decode(errors="replace").splitlines():
        if line.startswith(PLATFORM_LIMIT_PREFIX):
            return line
    return None


def _extension_location_error(error: ImportError) -> bool:
    """Whether the dynamic loader names an executable mapping refused at the scratch path."""
    message = str(error)
    return any(
        phrase in message
        for phrase in ("failed to map segment", "Operation not permitted", "Permission denied")
    )
