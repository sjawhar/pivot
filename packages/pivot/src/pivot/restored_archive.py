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
    # The reads and size of the bytes the run's writes leave at an archive's path as zipimport
    # spells it, None where they leave it untouched or leave no regular file, raising the error
    # an open of that path meets once they ran (`serve_data`).
    type Restored = Callable[[str], tuple[Read, int] | None]
    type MemberRead = Callable[[str, tuple[object, ...]], bytes]
    type DirectoryRead = Callable[[str], dict[str, tuple[object, ...]]]

_external = sys.modules["_frozen_importlib_external"]
# Python's path hooks install zipimport at interpreter start, before any child measures imports.
_zipimport = sys.modules["zipimport"]
_ZIPIMPORTER = _zipimport.zipimporter
_IO = sys.modules["_io"]
_OPEN_CODE = _IO.open_code
# Every interpreter holds `_thread` from its start: the import system's bootstrap loads it.
_thread = sys.modules["_thread"]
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
# was imported: each function of the module by its name, `_io`, and `zipimporter.<method>` for
# each method of its finder and loader the model reads
_OWN: "dict[str, Any]" = {
    **{
        name: _own(value, name)
        for name, value in vars(_zipimport).items()
        if isinstance(value, type(_own)) or name in ("_get_data", "_read_directory")
    },
    "_io": _IO,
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
# What each child's overlay installed (`serve_data`) and has not taken back: zipimport's member
# reader and directory reader as it serves them, each standing for zipimport's own
_SERVED: "list[tuple[MemberRead, DirectoryRead | None]]" = []
# Taken while a parent's lookup puts zipimport's cache for lookups in or takes it back
# (`_enter_lookup`); and each thread's own view of that cache while a lookup runs on it
# (`_ThreadView`, as `view`).
_LOOKUPS = _thread.allocate_lock()
_LOCAL = _thread._local()
# zipimport's names on the data path: each whose own code, called through a reference the program
# captured, opens the archive's file, itself or through zipimport's own `_get_data`,
# `_read_directory` or `_io`, or whose replacement can hand Pivot a table or bytes not read from
# the restored archive. Pivot cannot tell a replacement of such a name that hands each read on to
# zipimport's own from one that opens the file itself, so where the program replaced any, the
# importer reads the archive as the disk stood before the run, its table and bytes alike
# (`data_path_replaced`), and never pairs the restored table with the disk's bytes. Off the data
# path are `_unpack_uint16`, `_unpack_uint32`, `_unpack_uint64`, `_get_decompress_func`,
# `_compile_source`, `_normalize_line_endings`, `_get_mtime_and_size_of_source`, `find_spec`,
# `is_package` and `exec_module` (Python's `_LoaderBasics.exec_module`), and every name not
# listed: zipimport's own code for each opens no file and hands Pivot no table or bytes, so a
# replacement of one keeps the run's answer wherever it leaves the archive's reads to zipimport's
# code. A replacement off the path that opens the file itself, at offsets it was handed, reads the
# disk with the restored table (the accepted file-read case).
_DATA_PATH = (
    "_io",  # opens the archive's file
    "_read_directory",  # opens it to read its table
    "_get_data",  # opens it to read a member's bytes
    "_get_module_code",  # reads a module's member through `_get_data`
    "_unmarshal_code",  # reads a bytecode member's source through `_get_pyc_source`
    "_get_pyc_source",  # reads a source member through `_get_data`
    "zipimporter.__init__",  # reads the table through `_read_directory`
    "zipimporter._get_files",  # hands out the table
    "zipimporter.get_data",  # reads a member through `_get_data`
    "zipimporter.get_code",  # reads a module's code through `_get_module_code`
    "zipimporter.get_source",  # reads a source member through `_get_data`
    "zipimporter.get_filename",  # reads a module's code through `_get_module_code`
    "zipimporter.load_module",  # reads a module's code through `_get_module_code`
    "zipimporter.get_resource_reader",  # hands out a reader that opens the archive's file
)


# Where zipimport holds each name of `_OWN`: its finder class, by the attribute lookup a call
# makes (True), or its module; the name there; and zipimport's own value
_HOLDERS = {
    name: (bool(owner), attribute, own)
    for name, own in _OWN.items()
    for owner, _, attribute in (name.rpartition("."),)
}


def _holds_own(name: str) -> bool:
    """Whether zipimport holds its own value of `name` (`_OWN`); never for a name it defined
    none of, or whose value was already replaced as this module was imported."""
    held = _HOLDERS.get(name)
    if held is None:
        return False
    on_finder, attribute, own = held
    value = getattr(_ZIPIMPORTER, attribute, None) if on_finder else vars(_zipimport).get(attribute)
    return value is own


def serve_data(restored: "Restored") -> "Callable[[], None] | None":
    """Set zipimport's member reader `_get_data`, where it is zipimport's own, to one reading the
    bytes `restored` gives for an archive the run's writes touch (`_served_reader`), and its
    directory reader `_read_directory`, where that is zipimport's own, to one reading such an
    archive's directory from those bytes (`_served_directory`), so that zipimport's code, called
    by the program as it is, reads such an archive from its restored bytes, and zipimport's
    directory cache holds the directory the run's holds: one it held already for such an archive,
    read off the disk before this overlay was installed, is read again from those bytes, and one
    of an archive the writes remove is dropped. Give the function that sets zipimport's own back
    where each name still holds the served reader. None where the program replaced zipimport's
    member reader: that replacement runs as it is, reading what it reads (the accepted file-read
    case)."""
    if not _holds_own("_get_data"):
        return None
    names = vars(_zipimport)
    reader = _served_reader(restored)
    directory = _served_directory(restored) if _holds_own("_read_directory") else None
    served = (reader, directory)
    _SERVED.append(served)
    names["_get_data"] = reader
    if directory is not None:
        names["_read_directory"] = directory
        cache = names["_zip_directory_cache"]
        for archive in list(cache):
            try:
                if restored(archive) is not None:
                    cache[archive] = directory(archive)
            except (OSError, _zipimport.ZipImportError):
                del cache[archive]

    def unserve() -> None:
        _SERVED.remove(served)
        if names.get("_get_data") is reader:
            names["_get_data"] = _OWN["_get_data"]
        if directory is not None and names.get("_read_directory") is directory:
            names["_read_directory"] = _OWN["_read_directory"]

    return unserve


def _served_reader(restored: "Restored") -> "MemberRead":
    """zipimport's member reader while a child's overlay is installed (`serve_data`): a function
    named as zipimport's own, as a worker's is, which reads an entry of the directory of an
    archive the run's writes touch, `_Entry` or one the program put in zipimport's directory
    cache for that path (`_placed`), with zipimport's own reader over the bytes those writes leave
    at the path as zipimport spells it (`restored`; `_Namespace`), as the run's zipimport reads
    that file at the entry's offsets, unless the program replaced zipimport code on the data path
    (`data_path_replaced`); and any other entry, a table's read off the disk by a program's own
    reader included, with zipimport's own reader as it is, which reads the disk with it. A
    relative path is read against the working directory of each read, as zipimport's open of it
    is."""
    own = _OWN["_get_data"]
    held = dict[tuple[str, str], "MemberRead"]()

    def _get_data(archive: str, toc_entry: "tuple[object, ...]") -> bytes:
        if (isinstance(toc_entry, _Entry) or _placed(archive, toc_entry)) and not (
            data_path_replaced()
        ):
            key = (archive, "" if archive.startswith("/") else _external._os.getcwd())
            reader = held.get(key)
            if reader is None:
                found = restored(archive)
                reader = own if found is None else _Namespace(archive, *found).own(own)
                held[key] = reader
            return reader(archive, toc_entry)
        return own(archive, toc_entry)

    _get_data.__module__ = own.__module__
    _get_data.__qualname__ = own.__qualname__
    _get_data.__doc__ = own.__doc__
    return _get_data


def _served_directory(restored: "Restored") -> "DirectoryRead":
    """zipimport's directory reader while a child's overlay is installed (`serve_data`): a
    function named as zipimport's own, which reads the directory of an archive the run's writes
    touch with zipimport's own reader over the bytes they leave at the path as zipimport spells
    it (`restored`), each entry an `_Entry` the served member reader reads from those bytes, so
    zipimport's directory cache holds the directory the run's holds, and a program's read or
    edit of it is followed. Any other archive, and every archive once the program replaced
    zipimport code on the data path (`data_path_replaced`), it reads with zipimport's own reader
    as it is, which reads the disk."""
    own = _OWN["_read_directory"]

    def _read_directory(archive: str) -> "dict[str, tuple[object, ...]]":
        if data_path_replaced():
            return own(archive)
        try:
            found = restored(archive)
        except OSError:
            raise _zipimport.ZipImportError(
                f"can't open Zip file: {archive!r}", path=archive
            ) from None
        if found is None:
            return own(archive)
        return _Table(archive, _Namespace(archive, *found).own(own)(archive))

    _read_directory.__module__ = own.__module__
    _read_directory.__qualname__ = own.__qualname__
    _read_directory.__doc__ = own.__doc__
    return _read_directory


def _placed(archive: str, toc_entry: object) -> bool:
    """Whether `toc_entry` is an entry of the directory zipimport's cache holds for `archive`,
    which the program may have put there, made, copied or changed: the run's zipimport reads
    such an entry from the file at that path, at the offsets it holds."""
    held: dict[str, object] | None = vars(_zipimport)["_zip_directory_cache"].get(archive)
    return isinstance(held, dict) and any(entry is toc_entry for entry in held.values())


def spec(
    data: bytes, archive: str, inside: str, name: str
) -> "importlib.machinery.ModuleSpec | None":
    """Find and select zipimport's code in `data`, without executing it or writing an archive."""
    read = reads_of(data)
    members = table(read, len(data))
    if members is None:
        return None
    return spec_from_table(read, len(data), members, archive, inside, name, restored=None)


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
    read: "Read",
    size: int,
    members: "Members",
    archive: str,
    inside: str,
    name: str,
    *,
    restored: "Restored | None",
) -> "importlib.machinery.ModuleSpec | None":
    """`spec` of an archive of `size` bytes that `read` reads, whose directory is `members`
    (`table`): the answer of zipimport's finder of the archive at `archive` and the path
    `inside` it, a program's replacement of its `find_spec` included, asked of this archive's
    `Loader`, which reads only the members a module's code is selected from. `restored` resolves
    another path where program code rebinds the loader's archive, None for standalone bytes.

    In a parent, which serves nothing, zipimport's cache reads, on this thread alone, as this
    thread's view of it (`_ThreadView`), which holds for `archive` the table the program's earlier
    edits in this prediction left (`members.effective`), else the restored one, so a program's
    edit of that cache during the lookup is followed as the run's zipimport follows it; the edit
    is kept for the next lookup of the archive. Every other thread reads and edits the cache that
    stood, which zipimport holds again once no lookup runs on any thread (`_enter_lookup`)."""
    loader = loader_from_table(read, size, members, archive, inside, restored=restored)
    if _SERVED or _predicting(archive) or data_path_replaced():
        return loader.find_spec(name)
    held = members.effective.get(archive)
    files = loader._get_files() if held is None else held  # pyright: ignore[reportPrivateUsage] - the table zipimport's finder reads
    cache, view = _enter_lookup()
    before = view.state(archive)
    view[archive] = files
    view.archives.add(archive)
    try:
        return loader.find_spec(name)
    finally:
        view.archives.discard(archive)
        if archive in view:
            members.effective[archive] = view[archive]
        else:
            members.effective.pop(archive, None)
        view.put_back(archive, before)
        _exit_lookup(cache, view)


def _enter_lookup() -> "tuple[_LookupCache, _ThreadView]":
    """Count a parent's lookup in on this thread: zipimport's cache becomes the one for lookups
    (`_LookupCache`) where it is another, and this thread has its view of the cache that stood
    (`_ThreadView`) until its last lookup ends (`_exit_lookup`)."""
    names = vars(_zipimport)
    with _LOOKUPS:
        cache = names["_zip_directory_cache"]
        if not isinstance(cache, _LookupCache):
            cache = names["_zip_directory_cache"] = _LookupCache(cache)
        cache.active += 1
    view = _view()
    if view is None:
        view = _LOCAL.view = _ThreadView(cache.original)
    view.depth += 1
    return cache, view


def _exit_lookup(cache: "_LookupCache", view: "_ThreadView") -> None:
    """Count a parent's lookup out (`_enter_lookup`): this thread's view ends with its last
    lookup, and as the last lookup on any thread ends, zipimport holds the cache that stood
    again, unless the program put another cache in place of the one for lookups."""
    view.depth -= 1
    if not view.depth:
        del _LOCAL.view
    names = vars(_zipimport)
    with _LOOKUPS:
        cache.active -= 1
        if not cache.active and names.get("_zip_directory_cache") is cache:
            names["_zip_directory_cache"] = cache.original


def _view() -> "_ThreadView | None":
    """This thread's view of zipimport's cache while a parent's lookup runs on it, else None."""
    return getattr(_LOCAL, "view", None)


def _predicting(archive: str | None = None) -> bool:
    """Whether a parent's lookup of `archive`, or of any archive for None, runs on this thread
    (`spec_from_table`)."""
    view = _view()
    return view is not None and (archive is None or archive in view.archives)


def loader_from_table(
    read: "Read",
    size: int,
    members: "Members",
    archive: str,
    inside: str,
    *,
    restored: "Restored | None",
) -> "Loader":
    """The loader of zipimport's finder of the archive at `archive` and the path `inside` it
    (`spec_from_table`), what `pkgutil.get_importer` gives for that entry. Where zipimport's cache
    is the modeled one, a child's (`serve_data`) or this thread's view while a parent's lookup
    runs on it (`_ThreadView`), the loader's table is put there where it holds none, as
    zipimport's finder puts the one it reads: `pkgutil` lists an archive's modules from that
    cache."""
    loader = members.loaders.get((archive, inside))
    if loader is None:
        loader = Loader(read, size, members, archive, inside, restored=restored)
        members.loaders[archive, inside] = loader
    if _SERVED or _predicting():
        cache = vars(_zipimport)["_zip_directory_cache"]
        if archive not in cache:
            cache[archive] = loader._get_files()  # pyright: ignore[reportPrivateUsage] - the table zipimport's finder reads
    return loader


def data_path_replaced() -> bool:
    """Whether the program replaced zipimport code on the data path (`_DATA_PATH`): the importer
    then reads an archive the run's writes change as the disk stood before the run, its table
    and bytes alike, through zipimport as it is (the accepted file-read case), even where the
    replacement hands its reads on to zipimport's own, which Pivot cannot tell from code that
    opens the file itself. A replacement of the C `_io` module's `open_code` is such a replacement
    too. The member and directory readers `serve_data` installed stand for zipimport's own.
    Where the program replaced one, each directory the served directory reader put in zipimport's
    cache gives way to the disk's, so zipimport as it is reads the disk's table with the disk's
    bytes."""
    names = vars(_zipimport)
    open_replaced = _IO.open_code is not _OPEN_CODE
    for name in _DATA_PATH:
        if open_replaced or (
            not _holds_own(name)
            and not any(
                names.get(name) is served[index]
                for served in _SERVED
                for index in (
                    (0,) if name == "_get_data" else (1,) if name == "_read_directory" else ()
                )
            )
        ):
            cache = names["_zip_directory_cache"]
            for archive, files in list(cache.items()):
                if isinstance(files, _Table):
                    try:
                        cache[archive] = _OWN["_read_directory"](archive)
                    except _zipimport.ZipImportError:
                        del cache[archive]
            return True
    return False


def _disk_files(archive: str) -> "dict[str, tuple[object, ...]]":
    """zipimport's own file table of the archive at `archive` as the disk stands
    (`zipimporter._get_files`): the directory zipimport holds for that path, else the one it
    reads there, else none. Where zipimport's cache holds the restored directory of a child
    (`_Table`), or would read it there through the served directory reader, the one zipimport's
    own reader reads off the disk."""
    held = vars(_zipimport)["_zip_directory_cache"].get(archive)
    if isinstance(held, _Table) or (held is None and _SERVED):
        try:
            return _OWN["_read_directory"](archive)
        except _zipimport.ZipImportError:
            return {}
    return _OWN["zipimporter._get_files"](_Archive(archive))


class _Archive:
    """An archive's path, as zipimport's own `_get_files` reads it off its finder."""

    __slots__: "tuple[str, ...]" = ("archive",)

    def __init__(self, archive: str) -> None:
        self.archive: str = archive


class _Members(dict[str, "tuple[object, ...]"]):
    """zipimport's directory of an archive (`table`), the loader of each finder made for it, by
    its archive's path and the path inside it (`spec_from_table`): zipimport keeps one finder for
    each search path entry, which loads each module found through it; and the table a parent's
    lookups leave in zipimport's cache for each archive path (`effective`)."""

    __slots__: "tuple[str, ...]" = ("loaders", "effective")

    def __init__(self, files: "dict[str, tuple[object, ...]] | None" = None) -> None:
        super().__init__(files or {})
        self.loaders: dict[tuple[str, str], Loader] = {}
        self.effective: dict[str, dict[str, tuple[object, ...]]] = {}


class _Table(dict[str, "tuple[object, ...]"]):
    """zipimport's directory of an archive the run's writes touch, as the served directory reader
    reads it from the bytes those writes leave (`_served_directory`) or a loader from its own
    bytes (`Loader._get_files`): each member's entry an `_Entry` of that archive."""

    __slots__: "tuple[str, ...]" = ()

    def __init__(self, archive: str, files: "dict[str, tuple[object, ...]]") -> None:
        super().__init__()
        for name, entry in files.items():
            held = _Entry(entry)
            held.archive = archive
            held.member = name
            self[name] = held


class _ThreadView:
    """zipimport's directory cache as the parent's lookups on one thread read and edit it
    (`spec_from_table`): the cache that stood as the first began (`original`), under the entries
    they set or read (`entries`) and the ones they removed (`removed`). An entry of the cache that
    stood is copied as they first read it, so no edit of theirs reaches it. `archives` are the
    archives whose lookup runs on the thread, `depth` its lookups."""

    __slots__: "tuple[str, ...]" = ("archives", "depth", "entries", "original", "removed")

    def __init__(self, original: "Any") -> None:
        self.original: Any = original
        self.entries: dict[str, Any] = {}
        self.removed: set[str] = set()
        self.archives: set[str] = set()
        self.depth: int = 0

    def state(self, key: str) -> "tuple[bool, object, bool]":
        """What the view holds for `key`, to be put back (`put_back`)."""
        return key in self.entries, self.entries.get(key), key in self.removed

    def put_back(self, key: str, state: "tuple[bool, object, bool]") -> None:
        """Hold for `key` what the view held when `state` was taken (`state`)."""
        held, value, removed = state
        self.entries.pop(key, None)
        self.removed.discard(key)
        if held:
            self.entries[key] = value
        if removed:
            self.removed.add(key)

    def _names(self) -> list[str]:
        # A list taken at once, as another thread may add to the cache that stood meanwhile.
        return [
            key
            for key in list(self.original)
            if key not in self.removed and key not in self.entries
        ] + list(self.entries)

    def __contains__(self, key: object) -> bool:
        return key in self.entries or (key not in self.removed and key in self.original)

    def __getitem__(self, key: str) -> "Any":
        if key in self.entries:
            return self.entries[key]
        if key in self.removed:
            raise KeyError(key)
        held: object = self.original[key]
        kind = type(held)
        if kind is dict or kind is _Table:
            copied: Any = _Table.__new__(_Table) if kind is _Table else dict[str, object]()
            copied.update(held)
            held = copied
        self.entries[key] = held
        return held

    def __setitem__(self, key: str, value: object) -> None:
        self.entries[key] = value
        self.removed.discard(key)

    def __delitem__(self, key: str) -> None:
        if key not in self:
            raise KeyError(key)
        self.entries.pop(key, None)
        self.removed.add(key)

    def __iter__(self) -> "Iterator[str]":
        return iter(self._names())

    def __reversed__(self) -> "Iterator[str]":
        return reversed(self._names())

    def __len__(self) -> int:
        return len(self._names())

    def __eq__(self, other: object) -> bool:  # pyright: ignore[reportImplicitOverride] - this module imports only sys, so no typing.override
        return dict(self.items()) == other

    def __ne__(self, other: object) -> bool:  # pyright: ignore[reportImplicitOverride] - this module imports only sys, so no typing.override
        return dict(self.items()) != other

    def __repr__(self) -> str:  # pyright: ignore[reportImplicitOverride] - this module imports only sys, so no typing.override
        return repr(dict(self.items()))

    def __or__(self, other: "Any") -> "Any":
        return dict(self.items()) | other

    def get(self, key: str, default: object = None) -> "Any":
        return self[key] if key in self else default

    def pop(self, key: str, *default: object) -> "Any":
        if key not in self:
            if default:
                return default[0]
            raise KeyError(key)
        value = self[key]
        del self[key]
        return value

    def popitem(self) -> "tuple[str, Any]":
        names = self._names()
        if not names:
            raise KeyError("popitem(): dictionary is empty")
        return names[-1], self.pop(names[-1])

    def setdefault(self, key: str, default: object = None) -> "Any":
        if key not in self:
            self[key] = default
        return self[key]

    def update(self, *arguments: "Any", **keywords: object) -> None:
        for key, value in dict(*arguments, **keywords).items():
            self[key] = value

    def clear(self) -> None:
        self.removed.update(list(self.original))
        self.entries.clear()

    def keys(self) -> "Any":
        return dict.fromkeys(self._names()).keys()

    def items(self) -> "Any":
        return {key: self[key] for key in self._names()}.items()

    def values(self) -> "Any":
        return {key: self[key] for key in self._names()}.values()

    def copy(self) -> "dict[str, Any]":
        return dict(self.items())


class _LookupCache(dict[str, object]):
    """zipimport's directory cache while a parent's lookup runs on any thread (`_enter_lookup`):
    a thread whose lookup runs reads and edits its own view of the cache that stood
    (`_ThreadView`), and every other thread that cache itself (`original`), as with no lookup
    running. Its own items stay empty; `active` counts the lookups."""

    __slots__: "tuple[str, ...]" = ("active", "original")

    def __init__(self, original: "Any") -> None:
        super().__init__()
        self.original: Any = original
        self.active: int = 0

    def _held(self) -> "Any":
        view = _view()
        return self.original if view is None else view

    def __contains__(self, key: object) -> bool:  # pyright: ignore[reportImplicitOverride] - this module imports only sys, so no typing.override
        return key in self._held()

    def __getitem__(self, key: str) -> "Any":  # pyright: ignore[reportImplicitOverride] - this module imports only sys, so no typing.override
        return self._held()[key]

    def __setitem__(self, key: str, value: object) -> None:  # pyright: ignore[reportImplicitOverride] - this module imports only sys, so no typing.override
        self._held()[key] = value

    def __delitem__(self, key: str) -> None:  # pyright: ignore[reportImplicitOverride] - this module imports only sys, so no typing.override
        del self._held()[key]

    def __iter__(self) -> "Iterator[str]":  # pyright: ignore[reportImplicitOverride] - this module imports only sys, so no typing.override
        return iter(self._held())

    def __reversed__(self) -> "Iterator[str]":  # pyright: ignore[reportImplicitOverride] - this module imports only sys, so no typing.override
        return reversed(self._held())

    def __len__(self) -> int:  # pyright: ignore[reportImplicitOverride] - this module imports only sys, so no typing.override
        return len(self._held())

    def __eq__(self, other: object) -> bool:  # pyright: ignore[reportImplicitOverride] - this module imports only sys, so no typing.override
        return self._held() == other

    def __ne__(self, other: object) -> bool:  # pyright: ignore[reportImplicitOverride] - this module imports only sys, so no typing.override
        return self._held() != other

    def __repr__(self) -> str:  # pyright: ignore[reportImplicitOverride] - this module imports only sys, so no typing.override
        return repr(self._held())

    def __or__(self, other: "Any") -> "Any":  # pyright: ignore[reportImplicitOverride] - this module imports only sys, so no typing.override
        return self._held() | other

    def __ior__(self, other: "Any") -> "Any":  # pyright: ignore[reportImplicitOverride] - this module imports only sys, so no typing.override
        self._held().update(other)
        return self

    def get(self, key: str, default: object = None) -> "Any":  # pyright: ignore[reportImplicitOverride] - this module imports only sys, so no typing.override
        return self._held().get(key, default)

    def pop(self, key: str, *default: object) -> "Any":  # pyright: ignore[reportImplicitOverride] - this module imports only sys, so no typing.override
        return self._held().pop(key, *default)

    def popitem(self) -> "tuple[str, Any]":  # pyright: ignore[reportImplicitOverride] - this module imports only sys, so no typing.override
        return self._held().popitem()

    def setdefault(self, key: str, default: object = None) -> "Any":  # pyright: ignore[reportImplicitOverride] - this module imports only sys, so no typing.override
        return self._held().setdefault(key, default)

    def update(self, *arguments: "Any", **keywords: object) -> None:  # pyright: ignore[reportImplicitOverride] - this module imports only sys, so no typing.override
        self._held().update(*arguments, **keywords)

    def clear(self) -> None:  # pyright: ignore[reportImplicitOverride] - this module imports only sys, so no typing.override
        self._held().clear()

    def keys(self) -> "Any":  # pyright: ignore[reportImplicitOverride] - this module imports only sys, so no typing.override
        return self._held().keys()

    def items(self) -> "Any":  # pyright: ignore[reportImplicitOverride] - this module imports only sys, so no typing.override
        return self._held().items()

    def values(self) -> "Any":  # pyright: ignore[reportImplicitOverride] - this module imports only sys, so no typing.override
        return self._held().values()

    def copy(self) -> "dict[str, Any]":  # pyright: ignore[reportImplicitOverride] - this module imports only sys, so no typing.override
        return dict(self._held().items())


class Loader(_ZIPIMPORTER):
    """zipimport's finder and loader of an archive the run's writes restore, read from the
    restored bytes as `read` reads them, or, where the program replaced zipimport code on the data
    path (`data_path_replaced`), from the archive on the disk as it stood before the run, its
    table and bytes alike.

    A zipimporter, so the import system, code that tests a module's loader for one, and a
    program's replacement of zipimport's functions or methods ask it what they ask zipimport's
    own: its file table (`_get_files`) and resource reader of the archive `archive` names, and
    everything else through zipimport's own code or the program's replacement (`_through`), over
    a namespace of the archive the loader was made for. A program's own reader of the archive
    runs as it is, reading what it reads (the accepted file-read case). `prefix` follows
    zipimport's convention. `archive` names the archive as the finder whose lookup this loader
    stands for names it: as the search path entry spells it for the finder zipimport's path hook
    makes, and as held for a held finder's; a program may rebind it, as it may a zipimporter's."""

    archive: str
    prefix: str
    _made_for: str
    _restored: "Restored | None"
    _read: "Read"
    _size: int
    _members: "Members"
    _toc: "_Table | None"
    _space: "_Namespace | None"
    _resources: "zipfile.ZipFile | None"

    def __init__(  # pyright: ignore[reportMissingSuperCall] - zipimporter's own reads the archive on the disk, which may not hold it yet
        self,
        read: "Read",
        size: int,
        members: "Members",
        archive: str,
        inside: str,
        *,
        restored: "Restored | None",
    ) -> None:
        self.archive = archive
        self.prefix = inside + "/" if inside else ""
        self._made_for = archive
        self._restored = restored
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
        """zipimport's own drops its directory of the archive's path: in a child, whose
        directories are the run's (`serve_data`), as the run's does; in Pivot's own process, whose
        directories are the disk's, which no read of this loader uses, they stay as they stand. A
        program's replacement runs as the run's zipimport runs it."""
        if _SERVED or not _holds_own("zipimporter.invalidate_caches"):
            self._through("invalidate_caches")

    def _get_files(self) -> "dict[str, tuple[object, ...]]":
        """zipimport's file table of the archive `archive` names (`zipimporter._get_files`): the
        table a program's replacement gives, run as it is; where the program replaced other
        zipimport code on the data path (`data_path_replaced`, the accepted file-read case), the
        disk's own, so that no read pairs the restored table with the bytes that stood before the
        run; while a parent's lookup of `archive` runs (`spec_from_table`), and in a child, the
        directory zipimport's cache holds for that path, as zipimport's own reads it, which holds
        the restored table there, a copy in a parent and in a child read by the served directory
        reader from the restored bytes of an archive the run's writes touch (`serve_data`), so a
        program's edit of that cache is followed; in Pivot's own process otherwise, whose cache
        holds the disk's directories, the restored bytes' own table while `archive` names the
        archive this loader was made for; for another path, the directory of the bytes `restored`
        supplies there, else zipimport's own of that archive."""
        # Asked first, so that a replacement of `_get_files` reads the disk's directories.
        replaced = data_path_replaced()
        if not _holds_own("zipimporter._get_files"):
            return self._through("_get_files")
        if replaced:
            return _disk_files(self.archive)
        if _predicting(self.archive):
            if self._space is None:
                self._space = _Namespace(
                    self._made_for, self._read, self._size, restored=self._restored
                )
            return self._space.own(_OWN["zipimporter._get_files"])(self)
        if _SERVED:
            return _OWN["zipimporter._get_files"](self)
        if self.archive != self._made_for:
            found = None if self._restored is None else self._restored(self.archive)
            if found is None:
                return _OWN["zipimporter._get_files"](self)
            return _Table(
                self.archive,
                _Namespace(self.archive, *found).own(_OWN["_read_directory"])(self.archive),
            )
        if self._toc is None:
            self._toc = _Table(
                self._made_for,
                {
                    name: (_external._path_join(self._made_for, name), *entry[1:])
                    for name, entry in self._members.items()
                },
            )
        return self._toc

    def get_resource_reader(self, fullname: str) -> "importlib.resources.abc.TraversableResources":
        """zipimport's resource reader (`zipimporter.get_resource_reader`) of the archive
        `archive` names, its files read from the restored bytes of the archive this loader was
        made for, or those `restored` supplies at another path; a program's replacement, run as
        it is; or zipimport's own, which reads the archive on the disk, for any other archive and
        where the program replaced other zipimport code on the data path (`data_path_replaced`),
        as it stood before the run."""
        if not _holds_own("zipimporter.get_resource_reader"):
            return self._through("get_resource_reader", fullname)
        if data_path_replaced():
            return _OWN["zipimporter.get_resource_reader"](self, fullname)
        # Imported where zipimport imports its reader, so the child imports what the run imports.
        import io
        import zipfile
        from importlib import readers

        if self.archive == self._made_for:
            held = self._resources
            if held is None:
                held = self._resources = zipfile.ZipFile(io.BytesIO(self._read(0, self._size)))
                held.filename = self.archive
        else:
            try:
                found = None if self._restored is None else self._restored(self.archive)
            except OSError:
                found = None
            if found is None:
                return _OWN["zipimporter.get_resource_reader"](self, fullname)
            read, size = found
            held = zipfile.ZipFile(io.BytesIO(read(0, size)))
            held.filename = self.archive
        # ZipReader accepts the same prefix/package interface; a held ZipFile supplies its bytes.
        reader = readers.ZipReader(self, fullname)
        reader.archive = held  # pyright: ignore[reportAttributeAccessIssue] - zipfile.Path accepts ZipFile as well as a path
        return reader

    def _through(self, method: str, *arguments: str) -> "Any":
        """zipimporter's `method`, as the run's zipimport calls it on this loader: a program's
        replacement as it is, else zipimport's own code, the functions it calls looked up in the
        namespace of the archive this loader was made for (`_Namespace`)."""
        name = f"zipimporter.{method}"
        if not _holds_own(name):
            return getattr(_ZIPIMPORTER, method)(self, *arguments)
        if self._space is None:
            self._space = _Namespace(
                self._made_for, self._read, self._size, restored=self._restored
            )
        return self._space.own(_OWN[name])(self, *arguments)


class _Namespace(dict[str, object]):
    """zipimport's namespace as zipimport's own code reads it for one archive the run's writes
    restore: each name as zipimport holds it now, so a program's replacement runs where
    zipimport's code calls it, a program's own reader of the archive included, except that
    zipimport's own functions are copies over this namespace, so the functions they call are
    looked up here too, zipimport's own `_io` opens that archive's restored bytes
    (`_RestoredIo`), and zipimport's own member reader reads those bytes only for an entry of
    their table (`read_member`). As zipimport's code looks `_warnings` up to warn, zipimport's
    registry, made there where it holds none, is put here, where Python's `warn` reads it for a
    warning named at a frame of that code or of a module `load_module` runs from it, so a warning
    shown once is shown once whichever archive's code issues it."""

    __slots__: "tuple[str, ...]" = ("_copies", "_io")

    def __init__(
        self, archive: str, read: "Read", size: int, *, restored: "Restored | None" = None
    ) -> None:
        names = vars(_zipimport)
        # Python reads these past any lookup of this class: a function's builtins as it is
        # made, and the module a warning names.
        super().__init__(__builtins__=names["__builtins__"], __name__=names["__name__"])
        self._io: _RestoredIo = _RestoredIo(archive, read, size, restored=restored)
        self._copies: dict[object, types.FunctionType] = {}

    def __missing__(self, name: str) -> object:
        names = vars(_zipimport)
        if name not in names:
            return vars(sys.modules["builtins"])[name]
        value = names[name]
        if name == "_io":
            return self._io if _holds_own("_io") else value
        if name == "_warnings":
            self["__warningregistry__"] = names.setdefault("__warningregistry__", {})
            return value
        if name == "_get_data" and _holds_own("_get_data"):
            return self.read_member
        if getattr(value, "__globals__", None) is names and _holds_own(name):
            return self.own(value)
        return value

    def read_member(self, archive: str, toc_entry: "tuple[object, ...]") -> bytes:
        """zipimport's own member reader as the code run over this namespace calls it: over the
        restored bytes for an entry of their table (`_Entry`), and for an entry of a table read
        off the disk (by a program's own `_get_files`), as it is, reading the disk with it."""
        if isinstance(toc_entry, _Entry) or (
            _predicting(archive) and _placed(archive, toc_entry) and not data_path_replaced()
        ):
            return self.own(_OWN["_get_data"])(archive, toc_entry)
        return _OWN["_get_data"](archive, toc_entry)

    def own(self, function: "Any") -> "types.FunctionType":
        """`function`, of zipimport's own code, with the functions it calls looked up in this
        namespace, made again where the program changed its code or defaults in place since."""
        held = self._copies.get(function)
        if (
            held is None
            or held.__code__ is not function.__code__
            or held.__defaults__ is not function.__defaults__
        ):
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
        own code and the replacements the program made before it (`table`), which issues no
        warning, so `_warnings` is held as zipimport holds it and zipimport gets no registry."""
        self.update(
            (name, value)
            for name, value in vars(sys.modules["builtins"]).items()
            if not name.startswith("__")
        )
        names = vars(_zipimport)
        for name in names:
            if name == "_warnings":
                self[name] = names[name]
            elif name not in ("__builtins__", "__name__"):
                self[name] = self.__missing__(name)


class _RestoredIo:
    """zipimport's `_io` for one archive the run's writes restore: `open_code` of that archive's
    path, spelled as the loader it serves was made with it, opens its restored bytes
    (`_RestoredFile`). Another path, where program code rebound the loader's archive or changed
    zipimport code in place, opens the restored bytes `restored` supplies there, else the disk,
    as zipimport's own `_io` does."""

    __slots__: "tuple[str, ...]" = ("_archive", "_read", "_size", "_restored")

    def __init__(
        self, archive: str, read: "Read", size: int, *, restored: "Restored | None"
    ) -> None:
        self._archive: str = archive
        self._read: Read = read
        self._size: int = size
        self._restored: Restored | None = restored

    def serves(self, path: str) -> bool:
        """Whether `open_code` of `path` opens restored bytes this `_io` serves."""
        return path == self._archive or (
            self._restored is not None and self._restored(path) is not None
        )

    def open_code(self, path: str) -> "Any":
        if path == self._archive:
            return _RestoredFile(self._read, self._size)
        if self._restored is not None:
            found = self._restored(path)
            if found is not None:
                return _RestoredFile(*found)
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
    """A member's entry in the file table of the archive at `archive` the run's writes restore
    (`Loader._get_files`, `_served_directory`), for the member `member`, which the served reader
    (`_served_reader`) reads from the bytes those writes leave. zipimport's own `_get_data`
    unpacks it as it stands, with the offsets it holds, as the run's zipimport reads whatever file
    it opens at them, except where it opens that same archive on the disk itself (as program code
    calls it in Pivot's own process, which serves no reader, or over a program's own `_io`): there
    it reads the disk's own entry for the member, as a start before the run reads it (the
    accepted file-read case), so the restored table's offsets never meet the bytes that stood
    before the run. Where no file stands, that read meets the error of its open, as zipimport's
    own read does; where the disk's table lacks the member, the `KeyError` its lookup raises.

    Each unpacking reads its caller's frame, an accepted cost: zipimport's `_get_data` is given
    an entry and no table, so only the entry, as it is unpacked, can tell a read of the restored
    bytes from one of the disk, and the cost falls only on member reads of a restored archive."""

    archive: str
    member: str

    def __iter__(self) -> "Iterator[object]":  # pyright: ignore[reportImplicitOverride] - this module imports only sys, so no typing.override
        frame = sys._getframe(1)  # pyright: ignore[reportPrivateUsage] - the reading frame decides which file the read opens
        if frame.f_code is not _GET_DATA_CODE:
            return super().__iter__()
        archive = frame.f_locals["archive"]
        opener = frame.f_globals["_io"]
        if archive != self.archive or (isinstance(opener, _RestoredIo) and opener.serves(archive)):
            return super().__iter__()
        files = _disk_files(archive)
        if self.member not in files:
            frame.f_globals["_io"].open_code(archive).close()
        return iter(files[self.member])
