# pyright: reportImplicitOverride=false
# This module imports only `sys`, so its dict subclasses cannot mark their overrides with
# `typing.override`.
import sys

# Children load this helper before measuring imports; importing typing would change that snapshot.
TYPE_CHECKING = False
if TYPE_CHECKING:
    import importlib.machinery
    import importlib.resources.abc
    import types
    import zipfile
    from collections.abc import Callable, Iterator, Mapping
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
_bootstrap = sys.modules["_frozen_importlib"]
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
# reader and directory reader as it serves them, by zipimport's name, each standing for
# zipimport's own
_SERVED: "list[dict[str, Callable[..., Any]]]" = []
# The directory cache of this thread's parent lookup, as `cache`, which `archive_scope` sets while
# the lookup runs
LOOKUP = _thread._local()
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
# code. `zipimporter.invalidate_caches` is one of them: zipimport's own drops the entry of the
# directory cache the model reads (`Loader.invalidate_caches`). In Pivot's own process, program
# code that runs inside a lookup and edits zipimport's directory cache or asks `pkgutil` acts on
# the process as it stands, which the lookup does not follow (the case of a finder that is not
# Python's own). A replacement off the path that opens the file itself, at offsets it was handed,
# reads the disk with the restored table (the accepted file-read case).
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
# Where zipimport holds each name of `_DATA_PATH` (`_HOLDERS`), read on every access to a table
# (`_Table.face`); a name zipimport does not define counts as replaced, as `_holds_own` counts it
_DATA_PATH_HELD = tuple(_HOLDERS.get(name, (False, name, _REPLACED)) for name in _DATA_PATH)
# The namespaces of zipimport and of the import system's bootstrap, whose functions are Python's
_PYTHONS = (vars(_zipimport), vars(_bootstrap), vars(_external))
# The classes of zipimport's finder, its own and the one it inherits from
_FINDER_CLASSES: "tuple[type, ...]" = _ZIPIMPORTER.__mro__[:-1]


def _as_defined(value: object) -> object:
    """`value`, unless it is a function whose globals are none of `_PYTHONS`: one the program
    made and put in their place, `_REPLACED`."""
    defined_in = getattr(value, "__globals__", None)
    if isinstance(value, type(_own)) and not any(defined_in is held for held in _PYTHONS):
        return _REPLACED
    return value


# The code a lookup through zipimport's own finder runs (`runs_own_code`), as Python defined it
# when this module was imported: each function, class and module of `_PYTHONS`, and each
# attribute of zipimport's finder classes, by the namespace holding it and its name
_LOOKUP_CODE: "tuple[tuple[Mapping[str, Any], str, object], ...]" = (
    *(
        (space, name, _as_defined(value))
        for space in _PYTHONS
        for name, value in space.items()
        if isinstance(value, (type(_own), type, type(sys)))
    ),
    *(
        (vars(held), name, _as_defined(value))
        for held in _FINDER_CLASSES
        for name, value in vars(held).items()
    ),
)
# The attribute names of zipimport's finder classes: one the program adds overrides an inherited
# one, or the import system's `getattr` of a name the class held none of
_FINDER_NAMES: "tuple[tuple[Mapping[str, Any], frozenset[str]], ...]" = tuple(
    (vars(held), frozenset(vars(held))) for held in _FINDER_CLASSES
)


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
    directory cache holds the run's directory of it (`_Table`, which shows the disk's while the
    program's replacement of zipimport code on the data path stands): one it held already for
    such an archive, read off the disk before this overlay was installed, is read again from
    those bytes, and one of an archive the writes remove is dropped. Give the function that sets
    zipimport's own back where each name still holds the served reader. None where the program
    replaced zipimport's member reader: that replacement runs as it is, reading what it reads
    (the accepted file-read case)."""
    if not _holds_own("_get_data"):
        return None
    names = vars(_zipimport)
    served: dict[str, Callable[..., Any]] = {"_get_data": _served_reader(restored)}
    if _holds_own("_read_directory"):
        served["_read_directory"] = _served_directory(restored)
    _SERVED.append(served)
    names.update(served)
    directory = served.get("_read_directory")
    if directory is not None:
        cache = names["_zip_directory_cache"]
        for archive in list(cache):
            try:
                if restored(archive) is not None:
                    cache[archive] = directory(archive)
            except (OSError, _zipimport.ZipImportError):
                del cache[archive]

    def unserve() -> None:
        _SERVED.remove(served)
        for name, reader in served.items():
            if names.get(name) is reader:
                names[name] = _OWN[name]

    return unserve


def _named_as_own(function: "Callable[..., Any]", own: "Callable[..., Any]") -> None:
    """Name `function` as zipimport's own function `own`, as a worker's is named."""
    function.__module__ = own.__module__
    function.__qualname__ = own.__qualname__
    function.__doc__ = own.__doc__


def _served_reader(restored: "Restored") -> "MemberRead":
    """zipimport's member reader while a child's overlay is installed (`serve_data`): a function
    named as zipimport's own, which reads an entry over the bytes the run's writes leave at the
    archive's path as zipimport spells it (`restored`; `_Namespace`) where `_reads_restored` says
    so, and any other entry with zipimport's own reader as it is, which reads the disk. A
    relative path is read against the working directory of each read, as zipimport's open of it
    is."""
    own = _OWN["_get_data"]
    held = dict[tuple[str, str], "MemberRead"]()

    def _get_data(archive: str, toc_entry: "tuple[object, ...]") -> bytes:
        key = (archive, "" if archive.startswith("/") else _external._os.getcwd())
        reader = held.get(key)
        if reader is None:
            try:
                found = restored(archive)
            except OSError:
                # The open's error is the read's only where the read is of the writes' bytes.
                if _reads_restored(archive, toc_entry):
                    raise
                return own(archive, toc_entry)
            reader = held[key] = own if found is None else _Namespace(archive, *found).own(own)
        if reader is own or not _reads_restored(archive, toc_entry):
            return own(archive, toc_entry)
        return reader(archive, toc_entry)

    _named_as_own(_get_data, own)
    return _get_data


def _served_directory(restored: "Restored") -> "DirectoryRead":
    """zipimport's directory reader as Pivot serves it, named as zipimport's own: while a child's
    overlay is installed (`serve_data`), and over the namespace of an archive the run's writes
    restore (`_Namespace`), where `restored` is that namespace's `_io`. It reads the directory of
    an archive whose bytes `restored` gives, those the run's writes leave at the path as
    zipimport spells it, as a `_Table` of those bytes (`_restored_directory`), so the cache
    zipimport's code reads holds the directory the run's holds and a program's read or edit of it
    is followed; while the program's replacement of zipimport code on the data path stands, the
    disk's side of that table is read at once, and an archive the writes remove is read on the
    disk, each as zipimport's own reads it. Any other archive it reads with zipimport's own
    reader as it is, which reads the disk."""
    own = _OWN["_read_directory"]

    def _read_directory(archive: str) -> "dict[str, tuple[object, ...]]":
        try:
            found = restored(archive)
        except OSError:
            if data_path_replaced():
                return own(archive)
            raise _zipimport.ZipImportError(
                f"can't open Zip file: {archive!r}", path=archive
            ) from None
        if found is None:
            return own(archive)
        made = _restored_directory(archive, found)
        if data_path_replaced():
            made.disk(raising=True)
        return made

    _named_as_own(_read_directory, own)
    return _read_directory


def _restored_directory(archive: str, found: "tuple[Read, int]") -> "_Table":
    """The directory of the archive at `archive` whose reads and size are `found`, read by
    zipimport's own reader from those bytes (`_Namespace.read_restored`)."""
    return _Table(archive, _Namespace(archive, *found).read_restored(archive))


def _lookup_cache() -> "dict[str, Any] | None":
    """The directory cache of this thread's parent lookup (`archive_scope`), else None."""
    return getattr(LOOKUP, "cache", None)


def _cache() -> "Any":
    """The directory cache zipimport's code reads on this thread: the parent lookup's own, else
    zipimport's."""
    held = _lookup_cache()
    return vars(_zipimport)["_zip_directory_cache"] if held is None else held


def _modeled() -> "Any":
    """The directory cache whose tables the model gives on this thread: the parent lookup's own,
    or zipimport's in a child that serves its readers; None in Pivot's own process outside a
    lookup, whose cache holds the disk's directories."""
    held = _lookup_cache()
    if held is not None:
        return held
    return vars(_zipimport)["_zip_directory_cache"] if _SERVED else None


def _reads_restored(archive: str, toc_entry: object) -> bool:
    """Whether zipimport's member reader reads `toc_entry` of `archive` from the bytes the run's
    writes leave there: never while the program's replacement of zipimport code on the data path
    stands (`data_path_replaced`), which reads the disk, its table and bytes alike; otherwise for
    an entry of their table (`_Entry`), and for an entry of the table the modeled cache holds for
    that path (`_modeled`), which the program may have put there, made, copied or changed: the
    run's zipimport reads such an entry from the file at that path, at the offsets it holds. Any
    other entry, a table's read off the disk by a program's own reader included, is the disk's."""
    if data_path_replaced():
        return False
    if isinstance(toc_entry, _Entry):
        return True
    modeled = _modeled()
    if modeled is None:
        return False
    held: object = modeled.get(archive)
    return isinstance(held, dict) and any(
        entry is toc_entry
        # The program may put any object there
        for entry in held.values()  # pyright: ignore[reportUnknownVariableType]
    )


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
    zipimport's own `_read_directory` reads it from those bytes (`_Namespace.read_restored`);
    None where zipimport refuses the archive. Only its end and its directory are read. Where the
    program replaced that reader before this module was imported, no code of zipimport's own is
    left to read it, so the directory is empty."""
    if _OWN["_read_directory"] is _REPLACED:
        return _Members()
    namespace = _Namespace("", read, size)
    namespace.hold()
    try:
        return _Members(namespace.read_restored(""))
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

    While a parent's lookup runs on this thread (`archive_scope`), the finder the program is
    handed is a loader made for this lookup, so nothing the program does to it, a rebinding of
    its `archive` or `prefix` included, reaches a later lookup, as no stage's run asks a finder
    another stage's program changed. zipimport's code over that loader reads the lookup's own
    directory cache (`_cache`), which holds a copy of the table of the archive's restored bytes
    made for this lookup: program code inside the lookup, whatever name of the import system
    reaches it, may edit that table through the loader as the run's program edits the cache its
    zipimport reads, and no edit reaches the table `members` keeps, which the lookup's loader
    reads outside any lookup, or another lookup."""
    cache = _lookup_cache()
    if cache is None:
        return _loader(read, size, members, archive, inside, restored=restored).find_spec(name)
    made = members.tables.get(archive)
    if made is None:
        made = members.tables[archive] = _restored_table(archive, members)
    loader = Loader(read, size, members, archive, inside, restored=restored, table=made)
    cache[archive] = made.copied()
    return loader.find_spec(name)


def _loader(
    read: "Read",
    size: int,
    members: "Members",
    archive: str,
    inside: str,
    *,
    restored: "Restored | None",
) -> "Loader":
    """The loader of zipimport's finder of the archive at `archive` and the path `inside` it:
    zipimport keeps one finder for each search path entry, which loads each module found
    through it."""
    loader = members.loaders.get((archive, inside))
    if loader is None:
        loader = members.loaders[archive, inside] = Loader(
            read, size, members, archive, inside, restored=restored
        )
    return loader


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
    (`_loader`), what `pkgutil.get_importer` gives for that entry in a child. Where the model
    gives zipimport's cache (`_modeled`), the loader's table is read there, so that zipimport's
    own miss path puts it in that cache as zipimport's finder puts the one it reads: `pkgutil`
    lists an archive's modules from that cache."""
    loader = _loader(read, size, members, archive, inside, restored=restored)
    if _modeled() is not None:
        loader._get_files()  # pyright: ignore[reportPrivateUsage] - the finder's own table
    return loader


def runs_own_code() -> bool:
    """Whether a lookup through zipimport's own finder runs only code Python defines, so that no
    code of the program's runs inside it to edit zipimport's directory cache, or anything else
    another lookup reads: zipimport's namespace and the import system's bootstrap modules hold
    each function, class and module, and zipimport's finder classes each attribute, that they
    held as this module was imported (`_LOOKUP_CODE`), none of them a function the program had
    already put there, and the classes hold no attribute added since; zipimport's `_io` opens with
    Python's `open_code`; and its directory cache is a plain dict. Code of the program's that runs
    where a builtin it replaced is called, or where an import inside zipimport's code asks the
    finders, is outside this check."""
    if _IO.open_code is not _OPEN_CODE:
        return False
    for space, name, held in _LOOKUP_CODE:
        if held is _REPLACED or space.get(name) is not held:
            return False
    if any(space.keys() ^ names for space, names in _FINDER_NAMES):
        return False
    return type(vars(_zipimport)["_zip_directory_cache"]) is dict


def data_path_replaced() -> bool:
    """Whether the program replaced zipimport code on the data path (`_DATA_PATH`): the importer
    then reads an archive the run's writes change as the disk stood before the run, its table
    and bytes alike, through zipimport as it is (the accepted file-read case), even where the
    replacement hands its reads on to zipimport's own, which Pivot cannot tell from code that
    opens the file itself. A replacement of the C `_io` module's `open_code` is such a replacement
    too. The member and directory readers `serve_data` installed stand for zipimport's own."""
    if _IO.open_code is not _OPEN_CODE:
        return True
    names = vars(_zipimport)
    for on_finder, attribute, own in _DATA_PATH_HELD:
        held = getattr(_ZIPIMPORTER, attribute, None) if on_finder else names.get(attribute)
        if held is not own and (
            held is None or not any(served.get(attribute) is held for served in _SERVED)
        ):
            return True
    return False


def _disk_files(archive: str) -> "dict[str, tuple[object, ...]]":
    """zipimport's own file table of the archive at `archive` as the disk stands: the disk's
    directory of the table the modeled cache holds for that path (`_Table`); where that cache
    holds none, the one zipimport's own reader reads there, kept nowhere, else none; and in
    Pivot's own process outside a lookup, the directory zipimport holds for that path, else the
    one it reads there (`zipimporter._get_files`)."""
    modeled = _modeled()
    held: object = None if modeled is None else modeled.get(archive)
    if isinstance(held, _Table):
        return held.disk()
    if modeled is not None and held is None:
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
    """zipimport's directory of an archive (`table`); the loader of each finder a child makes for
    it, by its archive's path and the path inside it (`_loader`); and the table of its restored
    bytes that each parent lookup copies, by its archive's path (`spec_from_table`)."""

    __slots__: "tuple[str, ...]" = ("loaders", "tables")

    def __init__(self, files: "dict[str, tuple[object, ...]] | None" = None) -> None:
        super().__init__(files or {})
        self.loaders: dict[tuple[str, str], Loader] = {}
        self.tables: dict[str, _Table] = {}


def _restored_table(archive: str, members: "Members") -> "_Table":
    """The table of the restored bytes of the archive at `archive`, whose directory is `members`
    (`table`): each entry names its member under that path."""
    return _Table(
        archive,
        {
            name: (_external._path_join(archive, name), *entry[1:])
            for name, entry in members.items()
        },
    )


class _Table(dict[str, "tuple[object, ...]"]):
    """zipimport's directory of an archive the run's writes touch, as the served directory reader
    reads it from the bytes those writes leave (`_served_directory`) or a loader from its own
    bytes (`Loader._get_files`): each member's entry an `_Entry` of that archive (`restored`),
    read from those bytes with Pivot's own `_io` of them, whatever `_io` zipimport holds
    (`_Namespace.read_restored`). While the program's replacement of zipimport code on the data
    path stands (`data_path_replaced`), each read and edit of it is of the disk's directory of
    that path, read by zipimport's own reader as it is (`disk`), and once the replacement is gone,
    of the restored entries again, as they were: a reader is handed the disk's entries while it
    reads the disk's bytes, and never one file's table with the other's bytes. Its own items stay
    empty, as zipimport's code and a program read it through its methods."""

    __slots__: "tuple[str, ...]" = ("_archive", "_disk", "_restored")

    def __init__(self, archive: str, files: "dict[str, tuple[object, ...]]") -> None:
        super().__init__()
        self._archive: str = archive
        self._restored: dict[str, tuple[object, ...]] = {}
        self._disk: dict[str, tuple[object, ...]] | None = None
        for name, entry in files.items():
            held = _Entry(entry)
            held.archive = archive
            held.member = name
            self._restored[name] = held

    def disk(self, *, raising: bool = False) -> "dict[str, tuple[object, ...]]":
        """The disk's directory of the archive's path, read by zipimport's own reader when first
        asked: none where that reader cannot read it, or its error where `raising`."""
        disk = self._disk
        if disk is None:
            try:
                disk = _OWN["_read_directory"](self._archive)
            except _zipimport.ZipImportError:
                if raising:
                    raise
                disk = {}
            self._disk = disk
        return disk

    def face(self) -> "dict[str, tuple[object, ...]]":
        """The entries a reader reads now: the disk's while the program's replacement of
        zipimport code on the data path stands, else the restored ones."""
        return self.disk() if data_path_replaced() else self._restored

    def copied(self) -> "_Table":
        """This table with restored entries of its own, so no edit of either reaches the other."""
        made = _Table.__new__(_Table)
        made._archive = self._archive
        made._restored = dict(self._restored)
        made._disk = None
        return made

    def __contains__(self, key: object) -> bool:
        return key in self.face()

    def __getitem__(self, key: str) -> "Any":
        return self.face()[key]

    def __setitem__(self, key: str, value: "Any") -> None:
        self.face()[key] = value

    def __delitem__(self, key: str) -> None:
        del self.face()[key]

    def __iter__(self) -> "Iterator[str]":
        return iter(self.face())

    def __reversed__(self) -> "Iterator[str]":
        return reversed(self.face())

    def __len__(self) -> int:
        return len(self.face())

    def __eq__(self, other: object) -> bool:
        return self.face() == other

    def __ne__(self, other: object) -> bool:
        return self.face() != other

    def __repr__(self) -> str:
        return repr(self.face())

    def __or__(self, other: "Any") -> "Any":
        return self.face() | other

    def __ior__(self, other: "Any") -> "Any":
        self.face().update(other)
        return self

    def get(self, key: str, default: object = None) -> "Any":
        return self.face().get(key, default)

    def pop(self, key: str, *default: object) -> "Any":
        return self.face().pop(key, *default)

    def popitem(self) -> "tuple[str, Any]":
        return self.face().popitem()

    def setdefault(self, key: str, default: "Any" = None) -> "Any":
        return self.face().setdefault(key, default)

    def update(self, *arguments: "Any", **keywords: "Any") -> None:
        self.face().update(*arguments, **keywords)

    def clear(self) -> None:
        self.face().clear()

    def keys(self) -> "Any":
        return self.face().keys()

    def items(self) -> "Any":
        return self.face().items()

    def values(self) -> "Any":
        return self.face().values()

    def copy(self) -> "dict[str, Any]":
        return dict(self.face())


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
    makes, and as held for a held finder's; a program may rebind it, as it may a zipimporter's.
    `table`, where given, is its table of the restored bytes, which another loader of that
    archive made (`spec_from_table`)."""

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
        table: "_Table | None" = None,
    ) -> None:
        self.archive = archive
        self.prefix = inside + "/" if inside else ""
        self._made_for = archive
        self._restored = restored
        self._read = read
        self._size = size
        self._members = members
        self._toc = table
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
        """zipimport's own drops the directory of the archive's path from zipimport's cache where
        the model gives that cache (`_modeled`): a child's, as the run's does, or a parent
        lookup's own. In Pivot's own process outside a lookup the loader reads its own table, and
        nothing of Pivot's stands in zipimport's cache to drop. A program's replacement runs as
        the run's zipimport runs it."""
        if _modeled() is not None or not _holds_own("zipimporter.invalidate_caches"):
            self._through("invalidate_caches")

    def _get_files(self) -> "dict[str, tuple[object, ...]]":
        """zipimport's file table of the archive `archive` names (`zipimporter._get_files`), read
        as the run's zipimport reads it: a program's replacement runs as it is, and zipimport's
        own reads the cache the model gives (`_modeled`), so the program's edits of that cache
        are followed, reading a directory that cache lacks as the served reader does
        (`_served_directory`). In Pivot's own process outside a lookup nothing of Pivot's stands
        in zipimport's cache: the loader reads its own table of the archive it was made for; of
        an archive the program rebound it to, the table of the bytes the run's writes leave
        there, none where an open of that path fails once they ran, and where they leave it
        untouched, zipimport's own, which takes the directory zipimport's cache holds for that
        path, else reads the disk. A table of restored bytes, however it was read, gives the
        entries a reader reads at this call (`_Table.face`), so no reader is handed the restored
        table while it reads the disk's bytes."""
        if not _holds_own("zipimporter._get_files"):
            return self._through("_get_files")
        if _modeled() is not None:
            files = self._namespace().own(_OWN["zipimporter._get_files"])(self)
        elif self.archive != self._made_for:
            try:
                found = self._other()
            except OSError:
                # zipimport's own finds no directory at a path it cannot open.
                return {}
            if found is None:
                return _OWN["zipimporter._get_files"](self)
            files = _restored_directory(self.archive, found)
        else:
            files = self._made_table()
        return files.face() if isinstance(files, _Table) else files

    def _made_table(self) -> "_Table":
        """The table of the restored bytes of the archive this loader was made for, given it or
        made once first asked (`_restored_table`)."""
        if self._toc is None:
            self._toc = _restored_table(self._made_for, self._members)
        return self._toc

    def _other(self) -> "tuple[Read, int] | None":
        """The reads and size of the bytes the run's writes leave at the path `archive` names,
        once a program rebound it from the archive this loader was made for (`restored`); None
        where they leave that path untouched. Raises the error an open of the path meets once
        they ran, where they remove it: each reader then reads it as zipimport reads a path it
        cannot open."""
        return None if self._restored is None else self._restored(self.archive)

    def _namespace(self) -> "_Namespace":
        """zipimport's namespace of the archive this loader was made for (`_Namespace`)."""
        if self._space is None:
            self._space = _Namespace(
                self._made_for, self._read, self._size, restored=self._restored
            )
        return self._space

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
                found = self._other()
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
        return self._namespace().own(_OWN[name])(self, *arguments)


class _Namespace(dict[str, object]):
    """zipimport's namespace as zipimport's own code reads it for one archive the run's writes
    restore: each name as zipimport holds it now, so a program's replacement runs where
    zipimport's code calls it, a program's own reader of the archive included, except that
    zipimport's own functions are copies over this namespace, so the functions they call are
    looked up here too, zipimport's own `_io` opens that archive's restored bytes
    (`_RestoredIo`), zipimport's own directory reader is the one Pivot serves a child, over this
    `_io` (`_served_directory`), zipimport's own member reader reads those bytes only where
    `_reads_restored` says so (`read_member`), and the directory cache is the one zipimport's code
    reads on the calling thread (`_cache`), asked at each read so no namespace keeps a parent
    lookup's cache past it. As zipimport's code looks `_warnings` up to warn, zipimport's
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
        if name == "_zip_directory_cache":
            return _cache()
        if name == "_warnings":
            self["__warningregistry__"] = names.setdefault("__warningregistry__", {})
            return value
        if name == "_get_data" and _holds_own("_get_data"):
            return self.read_member
        if name == "_read_directory" and _holds_own("_read_directory"):
            return _served_directory(self._io.found)
        if getattr(value, "__globals__", None) is names and _holds_own(name):
            return self.own(value)
        return value

    def read_member(self, archive: str, toc_entry: "tuple[object, ...]") -> bytes:
        """zipimport's own member reader as the code run over this namespace calls it: over the
        restored bytes where `_reads_restored` says so, else as it is, reading the disk."""
        if _reads_restored(archive, toc_entry):
            return self.own(_OWN["_get_data"])(archive, toc_entry)
        return _OWN["_get_data"](archive, toc_entry)

    def read_restored(self, archive: str) -> "dict[str, tuple[object, ...]]":
        """The directory zipimport's own reader reads of the restored bytes this namespace's `_io`
        opens at `archive`, read through that `_io` whatever `_io` zipimport holds: the reader
        that tells restored bytes from the disk's reads the restored ones, so a table it gives is
        of those bytes, even while a program's `_io` stands."""
        self["_io"] = self._io
        return self.own(_OWN["_read_directory"])(archive)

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
            elif name not in ("__builtins__", "__name__", "_zip_directory_cache"):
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

    def found(self, path: str) -> "tuple[Read, int] | None":
        """The reads and size of the restored bytes `open_code` of `path` opens; None where it
        opens the disk. Raises the error `restored` raises for `path`."""
        if path == self._archive:
            return self._read, self._size
        return None if self._restored is None else self._restored(path)

    def serves(self, path: str) -> bool:
        """Whether `open_code` of `path` opens restored bytes this `_io` serves."""
        return self.found(path) is not None

    def open_code(self, path: str) -> "Any":
        found = self.found(path)
        return _IO.open_code(path) if found is None else _RestoredFile(*found)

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

    def __iter__(self) -> "Iterator[object]":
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
