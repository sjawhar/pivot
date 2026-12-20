"""What a child interpreter's imports find once the run's earlier writes ran, which the child
cannot see on the disk: the parent records each path those writes change in one stdin section
(`fields`, `read_fields`), and the child's import lookups read the workspace through those
records (`Overlay`), each module the writes leave running from its payload (`spec`, `Loader`).
Pivot's hidden-dependency probe (`executor.admission`) and the interpreter that confirms a
worker's imports (`import_origin.report_worker_origins`) both run it.

A child loads this module from its file, or runs its source, before it imports filesystem
modules, so the module imports only the built-in `errno` and the already-held `sys`: the load
adds no filesystem module the child measures.

A record, by the path where its entry stands (its directory resolved as the run's writes leave
it, then its name): "b" and a restored file's bytes in hex, a source file's or a bytecode file's,
by its suffix; "e" and the path an extension module the run restores is loaded from, which the
parent makes and removes once the child ended; "" for a file whose bytes the parent could not
read, whose load fails; "d" for a restored directory, below which only the paths with records
of their own stand; "r" for a removal, below which likewise."""

import errno
import sys

# Read as a static condition by the type checkers; this module imports nothing at run time.
TYPE_CHECKING = False
if TYPE_CHECKING:
    import importlib.abc
    import importlib.machinery
    import types
    from collections.abc import Callable, Iterator, Mapping, Sequence
    from typing import Any

REMOVED = "r"
DIRECTORY = "d"
_BYTES = "b"
_EXTENSION = "e"

# The import system's own modules, which every interpreter holds from its start.
_bootstrap = sys.modules["_frozen_importlib"]
_external = sys.modules["_frozen_importlib_external"]
_imp = sys.modules["_imp"]
_INIT_FILES = frozenset(
    "__init__" + suffix
    for suffix in (
        *_external.SOURCE_SUFFIXES,
        *_external.BYTECODE_SUFFIXES,
        *_external.EXTENSION_SUFFIXES,
    )
)
# Linux's MAXSYMLINKS, as `storage.workspace` resolves a path.
_MAX_LINKS = 40
_S_IFMT = 0o170000
_S_IFDIR = 0o040000
_S_IFREG = 0o100000
_S_IFLNK = 0o120000


def payload(data: bytes | None) -> str:
    """The payload of a file holding `data`; `""`, whose load fails, where `data` is None."""
    return "" if data is None else _BYTES + data.hex()


def extension_payload(copy: str) -> str:
    """The payload of an extension module run from its private copy at `copy`."""
    return _EXTENSION + copy


def fields(payloads: "Mapping[str, str]") -> list[str]:
    """The stdin section of `payloads`, by file: their count, then each file and its payload, in
    sorted file order."""
    section = [str(len(payloads))]
    for file in sorted(payloads):
        section.extend((file, payloads[file]))
    return section


def read_fields(section: "Iterator[str]") -> dict[str, str]:
    """The payloads, by file, of the section of `fields` that `section` yields next, each of its
    fields consumed."""
    return {next(section): next(section) for _ in range(int(next(section)))}


def tried_paths[L](
    name: str,
    directory: str,
    loaders: "Sequence[tuple[str, L]]",
    join: "Callable[[str, str], str]" = _external._path_join,
) -> tuple[str, ...]:
    """The package directory, its initializers and the module files a filesystem finder tries."""
    base = join(directory, name.rpartition(".")[2])
    return (
        base,
        *(join(base, "__init__" + suffix) for suffix, _loader in loaders),
        *(base + suffix for suffix, _loader in loaders),
    )


def directory_spec[L](
    name: str,
    directory: str,
    loaders: "Sequence[tuple[str, L]]",
    is_dir: "Callable[[str], bool]",
    is_file: "Callable[[str], bool]",
    located: "Callable[[str, str, L, str | None], importlib.machinery.ModuleSpec | None]",
    join: "Callable[[str, str], str]" = _external._path_join,
    names: "set[str] | None" = None,
) -> "importlib.machinery.ModuleSpec | None":
    """A filesystem finder's lookup, using its suffix order, existence tests and spec maker."""
    tried = tried_paths(name, directory, loaders, join)
    base = tried[0]
    tail = name.rpartition(".")[2]
    package = names is None or tail in names
    if package:
        for index, (_suffix, loader) in enumerate(loaders, 1):
            init = tried[index]
            if is_file(init):
                return located(name, init, loader, base)
    for index, (suffix, loader) in enumerate(loaders, 1 + len(loaders)):
        file = tried[index]
        if (names is None or tail + suffix in names) and is_file(file):
            return located(name, file, loader, None)
    if not package or not is_dir(base):
        return None
    portion = _bootstrap.ModuleSpec(name, None, is_package=True)
    portion.submodule_search_locations = [base]
    return portion


def path_spec(
    name: str,
    path: "Sequence[object]",
    find: "Callable[[str, str], importlib.machinery.ModuleSpec | None]",
) -> "importlib.machinery.ModuleSpec | None":
    """Join entry answers as PathFinder does, without constructing a lazy namespace path."""
    portions = list[str]()
    for entry in path:
        if not isinstance(entry, str):
            continue
        found = find(entry, name)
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


def default_loaders() -> "tuple[tuple[str, Callable[[str, str], importlib.abc.Loader]], ...]":
    """The suffixes Python's default filesystem finder tries, each with its loader, in its order:
    extension modules, then source, then bytecode, read now as its path hook reads them."""
    return tuple(
        (suffix, loader)
        for loader, suffixes in _external._get_supported_file_loaders()
        for suffix in suffixes
    )


def filesystem_loaders(
    finder: "Any",
) -> "tuple[tuple[str, Callable[[str, str], importlib.abc.Loader]], ...] | None":
    """The suffixes and loaders Python's own `FileFinder` tries, in its order: its `_loaders`,
    else the defaults, which also stand for an entry no hook takes (`finder` None). None for any
    other finder, a subclass with its own `find_spec` included, which is asked as it is."""
    if finder is None:
        return default_loaders()
    finder_type: type = type(finder)  # pyright: ignore[reportUnknownVariableType] - a path hook can return any object
    if getattr(finder_type, "find_spec", None) is not _external.FileFinder.find_spec:
        return None
    namespace: dict[str, Any] = vars(finder)  # pyright: ignore[reportUnknownVariableType] - a finder is checked by its type above
    held: Any = namespace.get("_loaders")  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]
    return default_loaders() if held is None else tuple(held)  # pyright: ignore[reportUnknownArgumentType]


def _parent(path: str) -> str:
    """The directory of the absolute path `path`; `/` for `/` itself."""
    return path[: path.rfind("/")] or "/"


def _join(directory: str, name: str) -> str:
    return directory + name if directory.endswith("/") else directory + "/" + name


def _with_suffix(path: str, suffix: str) -> str:
    """`pathlib.Path(path).with_suffix(suffix)`, as a string."""
    head, slash, name = path.rpartition("/")
    dot = name.rfind(".")
    stem = name[:dot] if 0 < dot < len(name) - 1 else name
    return head + slash + stem + suffix


class PathResolution:
    """The resolved path and separate errors of a lookup and an open that makes its entry."""

    __slots__: tuple[str, ...] = ("path", "removed", "reached", "made", "touched", "looked")

    path: str
    removed: bool
    reached: bool
    made: int | None
    touched: bool
    looked: int | None

    def __init__(
        self,
        path: str,
        removed: bool,
        reached: bool,
        made: int | None,
        touched: bool,
        looked: int | None,
    ) -> None:
        self.path = path
        self.removed = removed
        self.reached = reached
        self.made = made
        self.touched = touched
        self.looked = looked


class _PathLink:
    """A link below its target's parts on the stack, with the preceding link count."""

    __slots__: tuple[str, ...] = ("path", "links")

    path: str
    links: int

    def __init__(self, path: str, links: int) -> None:
        self.path = path
        self.links = links


def resolve_path(
    path: str,
    whole: bool,
    entry: "Callable[[str], tuple[int | None, bool, bool]]",
    link: "Callable[[str], str]",
    searchable: "Callable[[str], tuple[bool, bool]]",
    walked: "Callable[[str], None] | None" = None,
) -> PathResolution:
    """Python 3.13's realpath walk, with each component and search permission read by the caller."""
    current = "/" if path.startswith("/") else _external._os.getcwd()
    rest = list[str | _PathLink](reversed(path.split("/")))
    parts = len(rest)
    names = parts - rest.count("")
    seen = dict[str, str | None]()
    inside = dict[str, int]()
    links = 0
    looked: int | None = None
    removed = False
    made: int | None = None
    touched = False
    while parts and (whole or looked is None or made is None):
        part = rest.pop()
        if isinstance(part, _PathLink):
            seen[part.path] = current
            inside[part.path] = links - part.links
            continue
        parts -= 1
        if not part:
            continue
        names -= 1
        last = not names
        if part in (".", ".."):
            can_search, projected = searchable(current)
            touched = touched or projected
            if not (looked and made) and not can_search:
                looked, made = looked or errno.EACCES, made or errno.EACCES
            elif last:
                made = made or errno.EISDIR
            if part == "..":
                current = _parent(current)
            continue
        candidate = _join(current, part)
        gone = False
        try:
            mode, gone, projected = entry(candidate)
            touched = touched or projected
        except FileNotFoundError:
            mode = None
        except OSError as error:
            looked, made = looked or error.errno, made or error.errno
            current = candidate
            continue
        # A trailing slash writes the last name as a directory, which O_CREAT refuses.
        as_dir = last and parts > 0
        if as_dir:
            made = made or errno.EISDIR
        if walked is not None and mode is not None:
            walked(candidate)
        if mode is None:
            if looked is None:
                looked, removed = errno.ENOENT, gone
            if not last:
                made = made or errno.ENOENT
            current = candidate
        elif mode & _S_IFMT != _S_IFLNK:
            if mode & _S_IFMT != _S_IFDIR:
                if not last or as_dir:
                    looked = looked or errno.ENOTDIR
                if not last:
                    made = made or errno.ENOTDIR
            current = candidate
        elif candidate in seen:
            # realpath reuses a completed link; inside its own resolution the kernel loops.
            resolved = seen[candidate]
            if resolved is None:
                looked, made = looked or errno.ELOOP, made or errno.ELOOP
                current = candidate
            else:
                links += inside[candidate]
                if links > _MAX_LINKS:
                    looked, made = looked or errno.ELOOP, made or errno.ELOOP
                current = resolved
        else:
            links += 1
            if links > _MAX_LINKS:
                looked, made = looked or errno.ELOOP, made or errno.ELOOP
            try:
                target = link(candidate)
            except OSError as error:
                looked, made = looked or error.errno, made or error.errno
                current = candidate
                continue
            if target.startswith("/"):
                current = "/"
            seen[candidate] = None
            rest.append(_PathLink(candidate, links - 1))
            body = target.split("/")
            rest.extend(reversed(body))
            parts += len(body)
            names += len(body) - body.count("")
    return PathResolution(current, removed, looked is None, made, touched, looked)


def record(mode: int, payload: str = "", link: str = "", alias: bool = False) -> str:
    """One final entry's mode, load payload, symlink target and cache-target projection mark."""
    return f"m{mode:x}:{int(alias)}:{link.encode('utf-8', 'surrogateescape').hex()}:{payload}"


def _record(value: str) -> "tuple[int, str, str, bool]":
    if value.startswith("m"):
        mode, alias, link, payload = value[1:].split(":", 3)
        return (
            int(mode, 16),
            payload,
            bytes.fromhex(link).decode("utf-8", "surrogateescape"),
            alias == "1",
        )
    if value == REMOVED:
        return 0, "", "", False
    if value == DIRECTORY:
        return _S_IFDIR | 0o755, "", "", False
    return _S_IFREG | 0o444, value, "", False


class RecordsBackend:
    """A child's final-entry record over the disk, with no cached path resolutions."""

    def __init__(self, records: "Mapping[str, str]") -> None:
        self.records: dict[str, tuple[int, str, str, bool]] = {
            path: _record(value) for path, value in records.items()
        }
        self.below: set[str] = set()
        for path, (mode, _payload, _link, _alias) in self.records.items():
            if not mode:
                continue
            while path != "/":
                path = _parent(path)
                self.below.add(path)

    def __bool__(self) -> bool:
        return bool(self.records)

    def _projection(self, path: str) -> "tuple[int, str, str] | None":
        at = path
        while at not in self.records and at != "/":
            at = _parent(at)
        found = self.records.get(at)
        if found is not None:
            mode, payload, link, alias = found
            if alias:
                try:
                    _external._os.lstat(path)
                except (FileNotFoundError, NotADirectoryError):
                    pass
                except OSError:
                    return None
                else:
                    return None
            if at == path:
                if not mode and path in self.below:
                    return _S_IFDIR | 0o755, "", ""
                return mode, payload, link
            return (_S_IFDIR | 0o755, "", "") if path in self.below else (0, "", "")
        if path in self.below:
            try:
                _external._os.lstat(path)
            except (FileNotFoundError, NotADirectoryError):
                return _S_IFDIR | 0o755, "", ""
        return None

    def entry(self, path: str) -> "tuple[int | None, bool, bool]":
        projected = self._projection(path)
        if projected is not None:
            return projected[0] or None, not projected[0], True
        try:
            return _external._os.lstat(path).st_mode, False, False
        except FileNotFoundError:
            return None, False, False

    def link(self, path: str) -> str:
        projected = self._projection(path)
        if projected is not None and projected[0] & _S_IFMT == _S_IFLNK:
            return projected[2]
        return _external._os.readlink(path)

    def searchable(self, path: str) -> "tuple[bool, bool]":
        projected = self._projection(path)
        if projected is not None:
            return bool(projected[0] & 0o100), True
        return _external._os.access(path, 1, effective_ids=True), False

    def listdir(self, path: str) -> list[str]:
        projected = self._projection(path)
        if projected is not None:
            if projected[0] & _S_IFMT != _S_IFDIR:
                raise NotADirectoryError(errno.ENOTDIR, "Not a directory", path)
            names: list[str] = []
        else:
            names = _external._os.listdir(path)
        prefix = path.rstrip("/") + "/"
        for key, (mode, _payload, _link, _alias) in self.records.items():
            if not key.startswith(prefix):
                continue
            name = key[len(prefix) :].split("/", 1)[0]
            if mode and name not in names:
                names.append(name)
            elif not mode and key == prefix + name and name in names:
                names.remove(name)
        return names

    def payload(self, path: str) -> str | None:
        projected = self._projection(path)
        return None if projected is None else projected[1]

    def read_bytes(self, path: str) -> bytes:
        payload = self.payload(path)
        if payload is None:
            with open(path, "rb") as opened:
                return opened.read()
        if payload.startswith(_BYTES):
            return bytes.fromhex(payload[1:])
        raise OSError(errno.EIO, "Pivot could not read the restored file", path)


class Overlay:
    """The one filesystem and editable lookup path used by a parent view and both children.
    The backend supplies component facts and bytes; `observe` receives each fact actually read.
    `importer` gives the finder of a search path entry; the interpreter's own
    (`PathFinder._path_importer_cache`) where none is given, as a child's imports ask it."""

    def __init__(
        self,
        backend: "Any",
        observe: "Callable[[str, str, object], None] | None" = None,
        archive_spec: "Callable[[bytes, str, str, str], importlib.machinery.ModuleSpec | None] | None" = None,
        importer: "Callable[[str], Any] | None" = None,
    ) -> None:
        self.backend: Any = backend
        self.observe: Callable[[str, str, object], None] | None = observe
        self.archive_spec: (
            Callable[[bytes, str, str, str], importlib.machinery.ModuleSpec | None] | None
        ) = archive_spec
        self._importer: Callable[[str], Any] = (
            _external.PathFinder._path_importer_cache if importer is None else importer
        )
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

    def _read(self, op: str, path: str, read: "Callable[[str], Any]") -> "Any":
        try:
            answer = read(path)
        except OSError as error:
            self._seen(op, path, ("error", type(error).__name__, error.errno))
            raise
        self._seen(op, path, tuple(sorted(answer)) if op == "listing" else answer)
        return answer

    def _entry(self, path: str) -> "tuple[int | None, bool, bool]":
        try:
            answer = self.backend.entry(path)
        except OSError as error:
            self._seen("entry", path, ("error", type(error).__name__, error.errno))
            raise
        self._seen("entry", path, answer[0])
        return answer

    def _link(self, path: str) -> str:
        return self._read("link", path, self.backend.link)

    def _searchable(self, path: str) -> "tuple[bool, bool]":
        try:
            answer = self.backend.searchable(path)
        except OSError as error:
            self._seen("search", path, ("error", type(error).__name__, error.errno))
            raise
        self._seen("search", path, answer[0])
        return answer

    def resolution(self, path: str, whole: bool = False) -> PathResolution:
        return resolve_path(path, whole, self._entry, self._link, self._searchable)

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
            return self._status(path)[0] & _S_IFMT == _S_IFREG
        except (OSError, ValueError):
            return False

    def is_dir(self, path: str) -> bool:
        try:
            return self._status(path)[0] & _S_IFMT == _S_IFDIR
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

    def read_bytes(self, path: str) -> bytes:
        _mode, reached = self._status(path)
        return self._read("bytes", reached, self.backend.read_bytes)

    def listdir(self, path: str) -> list[str]:
        mode, reached = self._status(path)
        if mode & _S_IFMT != _S_IFDIR:
            raise NotADirectoryError(errno.ENOTDIR, "Not a directory", path)
        return self._read("listing", reached, self.backend.listdir)

    def located(
        self, name: str, file: str, loader: "Any", package: str | None
    ) -> "importlib.machinery.ModuleSpec | None":
        _mode, reached = self._status(file)
        payload = self.backend.payload(reached)
        if payload is None:
            found = _external.spec_from_file_location(
                name,
                file,
                loader=loader(name, file),
                submodule_search_locations=None if package is None else [package],
            )
        else:
            found = spec(name, file, payload)
            self._seen(
                "bytes",
                reached,
                bytes.fromhex(payload[1:])
                if payload.startswith(_BYTES)
                else ("error", "OSError", errno.EIO),
            )
        if found is not None and package is not None:
            found.submodule_search_locations = [package]
        return found

    def _archive(self, entry: str, name: str) -> "importlib.machinery.ModuleSpec | None":
        if self.archive_spec is None:
            return None
        candidate = entry if entry.startswith("/") else _join(_external._os.getcwd(), entry)
        inside: list[str] = []
        while True:
            if self.is_file(candidate):
                try:
                    data = self.read_bytes(candidate)
                except OSError:
                    return None
                return self.archive_spec(data, candidate, "/".join(reversed(inside)), name)
            parent = _parent(candidate)
            if parent == candidate:
                return None
            inside.append(candidate.rpartition("/")[2])
            candidate = parent

    def _archive_directory(self, finder: "Any", files: "Any") -> None:
        if self.observe is None:
            return
        archive = finder.archive
        absolute = archive if archive.startswith("/") else _join(_external._os.getcwd(), archive)
        self._seen(
            "archive-directory",
            repr((absolute, archive)),
            tuple(sorted((name, tuple(toc)) for name, toc in files.items())),
        )

    def entry_spec(
        self, entry: str, name: str, finder: "Any", target: object = None
    ) -> "importlib.machinery.ModuleSpec | None":
        loaders = filesystem_loaders(finder)
        if loaders is None:
            held = sys.modules.get("zipimport")
            if (
                held is not None
                and getattr(type(finder), "find_spec", None) is held.zipimporter.find_spec  # pyright: ignore[reportUnknownArgumentType] - the path hook's finder is arbitrary
            ):
                archive = finder.archive
                absolute = (
                    archive if archive.startswith("/") else _join(_external._os.getcwd(), archive)
                )
                found = self.resolution(absolute)
                if found.reached and not found.touched and self.backend.payload(found.path) is None:
                    if self.observe is not None and self._tool is None:
                        try:
                            files = finder._get_files()
                        except Exception as error:
                            self._seen(
                                "archive-directory",
                                repr((absolute, archive)),
                                ("error", type(error).__name__, getattr(error, "errno", None)),
                            )
                            raise
                        self._archive_directory(finder, files)
                    return finder.find_spec(name, target)
                return self._changed_entry(entry, name)
            return finder.find_spec(name, target)
        directory = (
            (entry if entry.startswith("/") else _join(_external._os.getcwd(), entry))
            if finder is None
            else finder.path
        )
        if not self.is_dir(directory):
            return self._archive(entry, name)
        return self._directory_spec(directory, name, loaders)

    def _changed_entry(self, entry: str, name: str) -> "importlib.machinery.ModuleSpec | None":
        # A new worker's path hooks take the entry as the writes leave it: a directory they leave
        # in place of an archive is searched by the default filesystem finder.
        directory = entry if entry.startswith("/") else _join(_external._os.getcwd(), entry)
        if self.is_dir(directory):
            return self._directory_spec(directory, name, default_loaders())
        return self._archive(entry, name)

    def _directory_spec(
        self, directory: str, name: str, loaders: "Any"
    ) -> "importlib.machinery.ModuleSpec | None":
        try:
            names = set(self.listdir(directory))
        except (FileNotFoundError, PermissionError, NotADirectoryError):
            names = set[str]()
        return directory_spec(
            name, directory, loaders, self.is_dir, self.is_file, self.located, _join, names
        )

    def path_spec(
        self, name: str, path: "Sequence[object] | None" = None
    ) -> "importlib.machinery.ModuleSpec | None":
        return path_spec(
            name,
            sys.path if path is None else path,
            lambda entry, wanted: self.entry_spec(entry, wanted, self._importer(entry)),
        )

    def editable_paths(self, candidate: str) -> "tuple[str, ...]":
        return (
            _join(candidate, "__init__.py"),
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
        if fullname in mapping:
            for file in self.editable_paths(mapping[fullname]):
                if self.exists(file):
                    _mode, reached = self._status(file)
                    payload = self.backend.payload(reached)
                    if payload is not None:
                        self._seen(
                            "bytes",
                            reached,
                            bytes.fromhex(payload[1:])
                            if payload.startswith(_BYTES)
                            else ("error", "OSError", errno.EIO),
                        )
                    return (
                        _external.spec_from_file_location(fullname, file)
                        if payload is None
                        else spec(fullname, file, payload)
                    )
            return None
        parent = fullname.rpartition(".")[0]
        return self.path_spec(fullname, [mapping[parent]]) if parent in mapping else None

    def finder_spec(
        self, finder: "Any", name: str, search: "Sequence[str] | None" = None
    ) -> "importlib.machinery.ModuleSpec | None":
        mapping = editable_mapping(finder)
        if mapping is not None:
            return self.editable_spec(mapping, name)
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
            if finder is not None or self.is_dir(entry or "."):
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

    def install(
        self,
        path_finder: "Any",
        tool: int | None = None,
        started: "Callable[..., None] | None" = None,
    ) -> None:
        overlay = self
        importer = self._importer

        def entry_finder(entry: str) -> object:
            finder = importer(entry)
            held = sys.modules.get("zipimport")
            archive = (
                held is not None
                and getattr(type(finder), "find_spec", None) is held.zipimporter.find_spec  # pyright: ignore[reportUnknownArgumentType] - the path hook's finder is arbitrary
            )
            return (
                _EntryFinder(overlay, entry, finder)
                if filesystem_loaders(finder) is not None or archive
                else finder
            )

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
        if held is not None and vars(held).get("extend_path") != self.extend_path:
            self._patches.append((held, "extend_path", vars(held)["extend_path"]))
            vars(held)["extend_path"] = self.extend_path
        if held is not None and self._loading is not None:
            self._restore_loading()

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
            self._add_local(_external.FileLoader.get_data.__code__, monitoring.events.PY_RETURN)
            held = sys.modules.get("zipimport")
            if held is not None:
                for code in (held.zipimporter._get_files.__code__, held._get_data.__code__):
                    self._add_local(code, monitoring.events.PY_RETURN)

    def _dispatch(self, code: "Any", offset: int, *value: object) -> None:
        frame = sys._getframe(1)  # pyright: ignore[reportPrivateUsage] - monitoring callback's executing frame
        if value:
            self._returned(code, frame, value[0])
        elif self._started is not None:
            self._started(code, offset, frame)

    def _returned(self, code: "Any", frame: "Any", value: object) -> None:
        if code is _external.FileLoader.get_data.__code__:
            path = frame.f_locals.get("path")
            if isinstance(path, str):
                self._seen(
                    "bytes",
                    path if path.startswith("/") else _join(_external._os.getcwd(), path),
                    value,
                )
            return
        held = sys.modules.get("zipimport")
        if held is not None:
            if code is held.zipimporter._get_files.__code__:
                self._archive_directory(frame.f_locals["self"], value)
                return
            if code is held._get_data.__code__:
                self._archive_member(frame.f_locals, value)
                return
        if frame.f_locals.get("name") == "pkgutil":
            self._patch_pkgutil()

    def _archive_member(self, frame: "Mapping[str, Any]", answer: object) -> None:
        if self.observe is None:
            return
        archive, toc = frame["archive"], frame["toc_entry"]
        absolute = archive if archive.startswith("/") else _join(_external._os.getcwd(), archive)
        self._seen("archive-member", repr((absolute, tuple(toc))), answer)

    def _unwound(self, code: "Any", _offset: int, error: BaseException) -> None:
        if self.observe is None:
            return
        frame = sys._getframe(1)  # pyright: ignore[reportPrivateUsage] - monitoring callback's executing frame
        held = sys.modules.get("zipimport")
        if held is not None:
            answer = ("error", type(error).__name__, getattr(error, "errno", None))
            if code is held._get_data.__code__:
                self._archive_member(frame.f_locals, answer)
                return
            if code is held.zipimporter._get_files.__code__:
                archive = frame.f_locals["self"].archive
                absolute = (
                    archive if archive.startswith("/") else _join(_external._os.getcwd(), archive)
                )
                self._seen("archive-directory", repr((absolute, archive)), answer)
                return
        if code is not _external.FileLoader.get_data.__code__:
            return
        path = frame.f_locals.get("path")
        if isinstance(path, str) and isinstance(error, OSError):
            self._seen(
                "bytes",
                path if path.startswith("/") else _join(_external._os.getcwd(), path),
                ("error", type(error).__name__, error.errno),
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


def spec(name: str, origin: str, payload: str) -> "importlib.machinery.ModuleSpec":
    """The spec of a present file, run from its payload; an initializer searches its directory."""
    found = _bootstrap.ModuleSpec(name, Loader(name, origin, payload), origin=origin)
    found.has_location = True
    directory, tail = _external._path_split(origin)
    if tail in _INIT_FILES:
        found.submodule_search_locations = [directory]
    return found


def _extension_location_error(error: ImportError) -> bool:
    """Whether the dynamic loader names an executable mapping refused at the scratch path."""
    message = str(error)
    return any(
        phrase in message
        for phrase in ("failed to map segment", "Operation not permitted", "Permission denied")
    )


_extension_limit_named = False


class Loader:
    """Runs module `name` from the payload of its file `origin`, under that path as the run's
    import names it: a source file's bytes compiled, or a bytecode file's header checked and its
    code unmarshalled as Python's sourceless loader does both; an extension module created from
    its private copy, its module's file being `origin` all the same. A file whose bytes the
    parent could not read fails the load. It writes no bytecode."""

    name: str
    origin: str
    payload: str

    def __init__(self, name: str, origin: str, payload: str) -> None:
        self.name = name
        self.origin = origin
        self.payload = payload

    def get_source(self, fullname: str) -> str | None:
        """The restored source for import-time inspection, decoded as Python's source loader."""
        if fullname != self.name:
            raise ImportError("loader for " + self.name + " cannot handle " + fullname)
        if not self.origin.endswith(tuple(_external.SOURCE_SUFFIXES)):
            return None
        if not self.payload.startswith(_BYTES):
            raise ImportError(
                "Pivot could not read " + self.origin + " as the run's writes leave it",
                name=self.name,
            )
        return _external.decode_source(bytes.fromhex(self.payload[1:]))

    def create_module(self, spec: "importlib.machinery.ModuleSpec") -> "types.ModuleType | None":
        if not self.payload.startswith(_EXTENSION):
            return None
        copy = _bootstrap.ModuleSpec(spec.name, self, origin=self.payload[1:])
        try:
            module = _imp.create_dynamic(copy)
        except ImportError as error:
            if not _extension_location_error(error):
                raise
            global _extension_limit_named
            if not _extension_limit_named:
                sys.stderr.write(
                    "Pivot prediction platform limit: this platform forbids executing a restored "
                    + "extension module from its anonymous memory file or private temporary copy; "
                    + "the run loads it from the workspace instead.\n"
                )
                _extension_limit_named = True
            raise
        # A single-phase extension's creation names the copy as its file, which an import keeps.
        module.__file__ = self.origin
        module.__spec__ = spec
        return module

    def exec_module(self, module: "types.ModuleType") -> None:
        kind, held = self.payload[:1], self.payload[1:]
        if kind == _EXTENSION:
            _imp.exec_dynamic(module)
            return
        if kind != _BYTES:
            raise ImportError(
                "Pivot could not read " + self.origin + " as the run's writes leave it",
                name=self.name,
            )
        data = bytes.fromhex(held)
        if self.origin.endswith(tuple(_external.BYTECODE_SUFFIXES)):
            details = {"name": self.name, "path": self.origin}
            _external._classify_pyc(data, self.name, details)
            code = _external._compile_bytecode(
                memoryview(data)[16:], name=self.name, bytecode_path=self.origin
            )
        else:
            code = compile(data, self.origin, "exec", dont_inherit=True)
        exec(code, vars(module))
