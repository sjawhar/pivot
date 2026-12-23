import sys

# Children load this helper before measuring imports; importing typing would change that snapshot.
TYPE_CHECKING = False
if TYPE_CHECKING:
    import importlib.machinery
    import importlib.resources.abc
    import types
    import zipfile
    from collections.abc import Callable, Iterator
    from typing import Any

    # The bytes of a file by offset and size, fewer at its end, as its reads give them.
    type Read = Callable[[int, int], bytes]
    # zipimport's directory of an archive: each member's entry, by member name (`table`).
    type Members = _Members

_external = sys.modules["_frozen_importlib_external"]
# Python's path hooks install zipimport at interpreter start, before any child measures imports.
_zipimport = sys.modules["zipimport"]
_ZIPIMPORTER = _zipimport.zipimporter
_IO = sys.modules["_io"]
# Held where zipimport's value was already replaced as this module was imported: equal to none
_REPLACED = object()


def _own(value: object, name: str) -> "Any":
    """`value` where it is zipimport's own function `name` (its qualified name), else
    `_REPLACED`."""
    if getattr(value, "__globals__", None) is vars(_zipimport) and (
        getattr(value, "__qualname__", None) == name
    ):
        return value
    return _REPLACED


# zipimport's own value of each name the model reads, as zipimport defined it when this module
# was imported: a name of the module, or `zipimporter.<method>` for its finder and loader's
_OWN: "dict[str, Any]" = {
    "_io": _IO,
    "_get_data": _own(vars(_zipimport)["_get_data"], "_get_data"),
    "_read_directory": _own(vars(_zipimport)["_read_directory"], "_read_directory"),
    **{
        f"zipimporter.{name}": _own(getattr(_ZIPIMPORTER, name), f"zipimporter.{name}")
        for name in (
            "__init__",
            "_get_files",
            "get_code",
            "get_data",
            "get_filename",
            "get_resource_reader",
            "get_source",
            "invalidate_caches",
            "load_module",
        )
    },
}
_GET_DATA_CODE = getattr(_OWN["_get_data"], "__code__", None)
# The member readers `serve_data` installed and has not taken back: each stands for zipimport's
_SERVED: "list[Callable[[str, tuple[object, ...]], bytes]]" = []


def _holds_own(name: str) -> bool:
    """Whether zipimport holds its own value of `name` (`_OWN`)."""
    owner, _, attribute = name.rpartition(".")
    value = getattr(_ZIPIMPORTER, attribute) if owner else vars(_zipimport).get(attribute)
    return value is _OWN[name]


def serve_data(restored: "Callable[[str], tuple[Read, int] | None]") -> "Callable[[], None] | None":
    """Set zipimport's member reader `_get_data`, where it is zipimport's own, to one reading the
    bytes `restored` gives for an archive the run's writes change (`_served_reader`), so that
    zipimport's code, called by the program as it is, reads such an archive from its restored
    bytes; give the function that sets zipimport's own back where the name still holds that
    reader. None where the program replaced zipimport's reader: that replacement runs as it is,
    reading what it reads (the accepted file-read case)."""
    if not _holds_own("_get_data"):
        return None
    names = vars(_zipimport)
    reader = _served_reader(restored)
    _SERVED.append(reader)
    names["_get_data"] = reader

    def unserve() -> None:
        _SERVED.remove(reader)
        if names.get("_get_data") is reader:
            names["_get_data"] = _OWN["_get_data"]

    return unserve


def _served_reader(
    restored: "Callable[[str], tuple[Read, int] | None]",
) -> "Callable[[str, tuple[object, ...]], bytes]":
    """zipimport's member reader while a child's overlay is installed (`serve_data`): a function
    named as zipimport's own, as a worker's is, which reads an entry of the file table of an
    archive the run's writes change (`_Entry`) with zipimport's own reader over the bytes those
    writes leave at the path as zipimport spells it (`restored`, which raises the error an open
    of that path meets once they ran; `_Namespace`), and an entry of a table read off the disk,
    by zipimport's code or a program's own reader, with zipimport's own reader as it is, which
    reads the disk with it. A relative path is read against the working directory of each read,
    as zipimport's open of it is."""
    own = _OWN["_get_data"]
    held = dict[tuple[str, str], "Callable[[str, tuple[object, ...]], bytes]"]()

    def _get_data(archive: str, toc_entry: "tuple[object, ...]") -> bytes:
        if not isinstance(toc_entry, _Entry):
            return own(archive, toc_entry)
        key = (archive, "" if archive.startswith("/") else _external._os.getcwd())
        reader = held.get(key)
        if reader is None:
            found = restored(archive)
            if found is None:
                reader = own
            else:
                read, size = found
                reader = _Namespace(archive, read, size).own(own)
            held[key] = reader
        return reader(archive, toc_entry)

    _get_data.__module__ = own.__module__
    _get_data.__qualname__ = own.__qualname__
    _get_data.__doc__ = own.__doc__
    return _get_data


def spec(
    data: bytes, archive: str, inside: str, name: str
) -> "importlib.machinery.ModuleSpec | None":
    """Find and select zipimport's code in `data`, without executing it or writing an archive."""
    read = reads_of(data)
    members = table(read, len(data))
    if members is None:
        return None
    return spec_from_table(read, len(data), members, archive, inside, name)


_FUNCTION: "type[types.FunctionType]" = spec.__class__


def reads_of(data: bytes) -> "Read":
    """The reads of an archive whose bytes are `data`."""

    def read(offset: int, size: int) -> bytes:
        return data[offset : offset + size]

    return read


def table(read: "Read", size: int) -> "Members | None":
    """zipimport's directory of an archive of `size` bytes that `read` reads, by member name, as
    zipimport's own `_read_directory` reads it from those bytes (`_Namespace`); None where
    zipimport refuses the archive. Only its end and its directory are read. Where the program
    replaced that reader before this module was imported, no code of zipimport's own is left
    to read it, so the directory is empty."""
    if _OWN["_read_directory"] is _REPLACED:
        return _Members()
    namespace = _Namespace("", read, size)
    namespace.hold()
    try:
        return _Members(namespace.own(_OWN["_read_directory"])(""))
    except _zipimport.ZipImportError:
        return None


def spec_from_table(
    read: "Read", size: int, members: "Members", archive: str, inside: str, name: str
) -> "importlib.machinery.ModuleSpec | None":
    """`spec` of an archive of `size` bytes that `read` reads, whose directory is `members`
    (`table`): the answer of zipimport's finder of the archive at `archive` and the path
    `inside` it, a program's replacement of its `find_spec` included, asked of this archive's
    `Loader`, which reads only the members a module's code is selected from."""
    loader = members.loaders.get((archive, inside))
    if loader is None:
        loader = Loader(read, size, members, archive, inside)
        members.loaders[archive, inside] = loader
    return loader.find_spec(name)


def finder_reader_replaced() -> bool:
    """Whether the program replaced a reader of an archive that the run's path hook calls as it
    makes zipimport's finder (`_io`, `_read_directory`, `zipimporter.__init__`): that finder is
    then made and asked as it is, its directory read by the program's code from the disk as it
    stands (the accepted file-read case)."""
    return not all(map(_holds_own, ("_io", "_read_directory", "zipimporter.__init__")))


def _member_reader_reads_disk() -> bool:
    """Whether the member reader zipimport's code calls reads the disk itself: the program
    replaced zipimport's `_io`, or its `_get_data` with a reader other than the one `serve_data`
    installed."""
    reader = vars(_zipimport).get("_get_data")
    return not _holds_own("_io") or not (
        _holds_own("_get_data") or any(reader is served for served in _SERVED)
    )


def _disk_files(archive: str) -> "dict[str, tuple[object, ...]]":
    """zipimport's own file table of the archive at `archive` as the disk stands
    (`zipimporter._get_files`): the directory zipimport holds for that path, else the one it
    reads there, else none."""
    return _OWN["zipimporter._get_files"](_Archive(archive))


class _Archive:
    """An archive's path, as zipimport's own `_get_files` reads it off its finder."""

    __slots__: "tuple[str, ...]" = ("archive",)

    def __init__(self, archive: str) -> None:
        self.archive: str = archive


class _Members(dict[str, "tuple[object, ...]"]):
    """zipimport's directory of an archive (`table`), and the loader of each finder made for it,
    by its archive's path and the path inside it (`spec_from_table`): zipimport keeps one finder
    for each search path entry, which loads each module found through it."""

    __slots__: "tuple[str, ...]" = ("loaders",)

    def __init__(self, files: "dict[str, tuple[object, ...]] | None" = None) -> None:
        super().__init__(files or {})
        self.loaders: dict[tuple[str, str], Loader] = {}


class Loader(_ZIPIMPORTER):
    """zipimport's finder and loader of an archive the run's writes restore, read from the
    restored bytes as `read` reads them, without opening the disk.

    A zipimporter, so the import system, code that tests a module's loader for one, and a
    program's replacement of zipimport's functions or methods ask it what they ask zipimport's
    own: its file table (`_get_files`) from those bytes, and everything else through zipimport's
    own code or the program's replacement (`_through`). A program's own reader of the archive
    runs as it is, reading what it reads (the accepted file-read case). `prefix` follows
    zipimport's convention. `archive` names the archive as the finder whose lookup this loader
    stands for names it: as the search path entry spells it for the finder zipimport's path hook
    makes, and as held for a held finder's."""

    archive: str
    prefix: str
    _read: "Read"
    _size: int
    _members: "Members"
    _toc: "dict[str, tuple[object, ...]] | None"
    _space: "_Namespace | None"
    _resources: "zipfile.ZipFile | None"

    def __init__(  # pyright: ignore[reportMissingSuperCall] - zipimporter's own reads the archive on the disk, which may not hold it yet
        self, read: "Read", size: int, members: "Members", archive: str, inside: str
    ) -> None:
        self.archive = archive
        self.prefix = inside + "/" if inside else ""
        self._read = read
        self._size = size
        self._members = members
        self._toc = None
        self._space = None
        self._resources = None

    def get_code(self, fullname: str) -> "types.CodeType":
        return self._through("get_code", fullname)

    def get_filename(self, fullname: str) -> str:
        return self._through("get_filename", fullname)

    def get_source(self, fullname: str) -> str | None:
        return self._through("get_source", fullname)

    def get_data(self, pathname: str) -> bytes:
        return self._through("get_data", pathname)

    def load_module(self, fullname: str) -> "types.ModuleType":
        return self._through("load_module", fullname)

    def invalidate_caches(self) -> None:
        """zipimport's own drops its directory of the archive's path, which no read of this
        loader uses: it reads the bytes the run's writes leave there, so zipimport's directory
        stays as it stands. A program's replacement runs as the run's zipimport runs it."""
        if not _holds_own("zipimporter.invalidate_caches"):
            self._through("invalidate_caches")

    def _get_files(self) -> "dict[str, tuple[object, ...]]":
        """zipimport's file table of this archive (`zipimporter._get_files`), from its bytes; the
        table a program's replacement gives, run as it is; or, where zipimport's member reader
        reads the disk itself (the accepted file-read case), the disk's own table, so that reader
        never meets this table's offsets in the file that stood before the run."""
        if not _holds_own("zipimporter._get_files"):
            return self._through("_get_files")
        if _member_reader_reads_disk():
            return _disk_files(self.archive)
        if self._toc is None:
            toc = dict[str, tuple[object, ...]]()
            for name, entry in self._members.items():
                held = _Entry((_external._path_join(self.archive, name), *entry[1:]))
                held.member = name
                toc[name] = held
            self._toc = toc
        return self._toc

    def get_resource_reader(self, fullname: str) -> "importlib.resources.abc.TraversableResources":
        """zipimport's resource reader (`zipimporter.get_resource_reader`), its files read from
        the archive's bytes as this loader reads them, or a program's replacement, run as it
        is."""
        if not _holds_own("zipimporter.get_resource_reader"):
            return self._through("get_resource_reader", fullname)
        # Imported where zipimport imports its reader, so the child imports what the run imports.
        import io
        import zipfile
        from importlib import readers

        # ZipReader accepts the same prefix/package interface; a held ZipFile supplies its bytes.
        reader = readers.ZipReader(self, fullname)
        held = self._resources
        if held is None:
            held = self._resources = zipfile.ZipFile(io.BytesIO(self._read(0, self._size)))
            held.filename = self.archive
        reader.archive = held  # pyright: ignore[reportAttributeAccessIssue] - zipfile.Path accepts ZipFile as well as a path
        return reader

    def _through(self, method: str, *arguments: str) -> "Any":
        """zipimporter's `method`, as the run's zipimport calls it on this loader: a program's
        replacement as it is, else zipimport's own code, the functions it calls looked up in this
        archive's namespace (`_Namespace`)."""
        name = f"zipimporter.{method}"
        if not _holds_own(name):
            return getattr(_ZIPIMPORTER, method)(self, *arguments)
        if self._space is None:
            self._space = _Namespace(self.archive, self._read, self._size)
        return self._space.own(_OWN[name])(self, *arguments)


class _Namespace(dict[str, object]):
    """zipimport's namespace as zipimport's own code reads it for one archive the run's writes
    restore: each name as zipimport holds it now, so a program's replacement runs where
    zipimport's code calls it, a program's own reader of the archive included, except that
    zipimport's own functions are copies over this namespace, so the functions they call are
    looked up here too, zipimport's own `_io` opens that archive's restored bytes
    (`_RestoredIo`), and zipimport's own member reader reads those bytes only for an entry of
    their table (`read_member`). Its warnings are zipimport's: they share zipimport's registry,
    so a warning shown once is shown once whichever archive's code issues it."""

    __slots__: "tuple[str, ...]" = ("_copies", "_io")

    def __init__(self, archive: str, read: "Read", size: int) -> None:
        names = vars(_zipimport)
        # Python reads these past any lookup of this class: a function's builtins as it is
        # made, the module a warning filter matches, and the registry of the warnings shown.
        super().__init__(
            __builtins__=names["__builtins__"],
            __name__=names["__name__"],
            __warningregistry__=names.setdefault("__warningregistry__", {}),
        )
        self._io: _RestoredIo = _RestoredIo(archive, read, size)
        self._copies: dict[object, types.FunctionType] = {}

    def __missing__(self, name: str) -> object:
        names = vars(_zipimport)
        if name not in names:
            return vars(sys.modules["builtins"])[name]
        value = names[name]
        if name == "_io":
            return self._io if _holds_own("_io") else value
        if name == "_get_data" and _holds_own("_get_data"):
            return self.read_member
        if getattr(value, "__globals__", None) is names:
            return self.own(value)
        return value

    def read_member(self, archive: str, toc_entry: "tuple[object, ...]") -> bytes:
        """zipimport's own member reader as the code run over this namespace calls it: over the
        restored bytes for an entry of their table (`_Entry`), and for an entry of a table read
        off the disk (by a program's own `_get_files`), as it is, reading the disk with it."""
        if isinstance(toc_entry, _Entry):
            return self.own(_OWN["_get_data"])(archive, toc_entry)
        return _OWN["_get_data"](archive, toc_entry)

    def own(self, function: "Any") -> "types.FunctionType":
        """`function`, of zipimport's own code, with the functions it calls looked up in this
        namespace."""
        held = self._copies.get(function)
        if held is None:
            held = self._copies[function] = _FUNCTION(
                function.__code__,
                self,
                function.__name__,
                function.__defaults__,
                function.__closure__,
            )
        return held

    def hold(self) -> None:
        """Hold each name as `__missing__` gives it now, so that the code run over this
        namespace reads it with no call of this class: for a read that calls only zipimport's
        own code and the replacements the program made before it (`table`)."""
        self.update(
            (name, value)
            for name, value in vars(sys.modules["builtins"]).items()
            if not name.startswith("__")
        )
        for name in vars(_zipimport):
            if name not in ("__builtins__", "__name__"):
                self[name] = self.__missing__(name)


class _RestoredIo:
    """zipimport's `_io` for one archive the run's writes restore: `open_code` of that archive's
    path opens its restored bytes (`_RestoredFile`), and of any other path opens the disk, as
    zipimport's own `_io` does."""

    __slots__: "tuple[str, ...]" = ("_archive", "_read", "_size")

    def __init__(self, archive: str, read: "Read", size: int) -> None:
        self._archive: str = archive
        self._read: Read = read
        self._size: int = size

    def open_code(self, path: str) -> object:
        if path == self._archive:
            return _RestoredFile(self._read, self._size)
        return _IO.open_code(path)

    def __getattr__(self, name: str) -> object:
        return getattr(_IO, name)


class _RestoredFile:
    """The restored bytes of an archive as zipimport reads its file: positioned reads, with a
    file's error for a position before its start."""

    __slots__: "tuple[str, ...]" = ("_at", "_read", "_size")

    def __init__(self, read: "Read", size: int) -> None:
        self._read: Read = read
        self._size: int = size
        self._at: int = 0

    def __enter__(self) -> "_RestoredFile":
        return self

    def __exit__(self, *raised: object) -> None:
        return None

    def close(self) -> None:
        return None

    def tell(self) -> int:
        return self._at

    def seek(self, offset: int, whence: int = 0) -> int:
        at = offset + (0, self._at, self._size)[whence]
        if at < 0:
            raise OSError(22, "Invalid argument")
        self._at = at
        return at

    def read(self, size: int = -1) -> bytes:
        if size < 0:
            size = max(self._size - self._at, 0)
        data = self._read(self._at, size)
        self._at += len(data)
        return data


class _Entry(tuple[object, ...]):
    """A member's entry in the file table of an archive the run's writes restore
    (`Loader._get_files`), for the member `member`, which the served reader (`_served_reader`)
    reads from the bytes those writes leave. zipimport's own `_get_data`, where it opens the
    archive's path on the disk itself (as program code that held it from before the overlay was
    installed calls it, or over a program's own `_io`), reads it as the disk stands before the
    run (the accepted file-read case), so it unpacks the disk table's entry for that member: the
    restored table's offsets never meet the file that stood. A member that file lacks raises
    the `KeyError` its lookup in that table raises."""

    member: str

    def __iter__(self) -> "Iterator[object]":  # pyright: ignore[reportImplicitOverride] - this module imports only sys, so no typing.override
        frame = sys._getframe(1)  # pyright: ignore[reportPrivateUsage] - the reading frame decides whether the read opens the disk
        if frame.f_code is _GET_DATA_CODE and not isinstance(frame.f_globals["_io"], _RestoredIo):
            return iter(_disk_files(frame.f_locals["archive"])[self.member])
        return super().__iter__()
