import sys

# Children load this helper before measuring imports; importing typing would change that snapshot.
TYPE_CHECKING = False
if TYPE_CHECKING:
    import importlib.machinery
    import importlib.resources.abc
    import types
    import zipfile
    from collections.abc import Callable

    # The bytes of a file by offset and size, fewer at its end, as its reads give them.
    type Read = Callable[[int, int], bytes]
    # zipimport's directory of an archive: each member's fields, by member name (`table`).
    type Members = dict[str, _ArchiveMember]

_bootstrap = sys.modules["_frozen_importlib"]
_external = sys.modules["_frozen_importlib_external"]
_imp = sys.modules["_imp"]
_marshal = sys.modules["marshal"]
# Python's path hooks install zipimport at interpreter start, before any child measures imports.
_zipimport = sys.modules["zipimport"]
_CODE_TYPE = type(compile("", "<code type>", "exec"))
_MODULE_TYPE = type(_zipimport)
_ArchiveMember = dict[str, int]

# This order also decides whether a found name is a package, even if a later member supplies code.
_ARCHIVE_FORMS = (
    ("/__init__.pyc", True, True),
    ("/__init__.py", False, True),
    (".pyc", True, False),
    (".py", False, False),
)
_UNKNOWN_ORIGIN = "<unknown>"
# zipimport searches the longest comment, the end record, and zip64's end record and locator.
_ARCHIVE_TAIL = 0xFFFF + 22 + 56 + 20
_IN_ZIP64_EXTRA = 0xFFFFFFFF


def spec(
    data: bytes, archive: str, inside: str, name: str
) -> "importlib.machinery.ModuleSpec | None":
    """Find and select zipimport's code in `data`, without executing it or writing an archive."""
    read = reads_of(data)
    members = table(read, len(data))
    if members is None:
        return None
    return spec_from_table(read, len(data), members, archive, inside, name, noted=None)


def reads_of(data: bytes) -> "Read":
    """The reads of an archive whose bytes are `data`."""

    def read(offset: int, size: int) -> bytes:
        return data[offset : offset + size]

    return read


def table(read: "Read", size: int) -> "Members | None":
    """zipimport's directory of an archive of `size` bytes that `read` reads, by member name;
    None where zipimport refuses the archive. Only its end and its directory are read."""
    try:
        return _archive_members(read, size)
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
    noted: "Callable[[str, str], None] | None",
) -> "importlib.machinery.ModuleSpec | None":
    """`spec` of an archive of `size` bytes that `read` reads, whose directory is `members`
    (`table`): only the members its code is selected from are read. `noted` receives each load
    its loader cannot model, by module name and why (`Loader.load_module`)."""
    tail = name.rpartition(".")[2]
    module = f"{inside}/{tail}" if inside else tail
    package = _module_info(members, module)
    if package is None:
        if f"{module}/" not in members:
            return None
        portion = _bootstrap.ModuleSpec(name, None, is_package=True)
        portion.submodule_search_locations = [f"{archive}/{module}"]
        return portion
    loader = Loader(read, size, members, archive, module, name, noted=noted)
    found = _bootstrap.ModuleSpec(name, loader, origin=loader.origin, is_package=package)
    found.has_location = True
    if package:
        found.submodule_search_locations = [_external._path_split(loader.origin)[0]]
    return found


def _module_info(members: "Members", module: str) -> bool | None:
    """Whether zipimport finds `module` (a path below the archive, no suffix) a package, by the
    first of its forms the archive holds (`zipimport._get_module_info`); None for none."""
    return next(
        (package for suffix, _code, package in _ARCHIVE_FORMS if module + suffix in members),
        None,
    )


class Loader(_zipimport.zipimporter):
    """Load selected code and resources from an archive's bytes as `read` reads them, without
    reopening the disk.

    A zipimporter, so code that tests a module's loader for one reads its file table and data
    (`_get_files`, `get_data`) from those bytes, and asks it for any module of the archive as it
    would ask zipimport's (`find_spec`, `get_code`, the deprecated `load_module`). `prefix`
    follows zipimport's convention. `archive` names the archive as the finder whose lookup this
    loader stands for names it: absolute for the one a path hook makes, a relative search entry
    taken against the working directory, and as held for a held finder's."""

    name: str
    origin: str
    selected: "tuple[types.CodeType, str, bool] | None"
    read: "Read"
    size: int
    members: "Members"
    archive: str
    prefix: str
    error: ImportError | None
    _table: dict[str, tuple[str | int, ...]] | None
    _resources: "zipfile.ZipFile | None"
    noted: "Callable[[str, str], None] | None"

    def __init__(  # pyright: ignore[reportMissingSuperCall] - zipimporter's own reads the archive on the disk, which may not hold it yet
        self,
        read: "Read",
        size: int,
        members: "Members",
        archive: str,
        module: str,
        name: str,
        *,
        noted: "Callable[[str, str], None] | None",
    ) -> None:
        self.name = name
        self.read = read
        self.size = size
        self.members = members
        self.archive = archive
        inside = module.rpartition("/")[0]
        self.prefix = inside + "/" if inside else ""
        self.error = None
        self._table = None
        self._resources = None
        self.noted = noted
        try:
            self.selected = _module_code(read, members, module, name, archive)
        except ImportError as error:
            # spec_from_file_location suppresses only ImportError from zipimport.get_filename.
            self.selected = None
            self.error = error
        self.origin = _UNKNOWN_ORIGIN if self.selected is None else self.selected[1]

    def create_module(self, _spec: "importlib.machinery.ModuleSpec") -> "types.ModuleType | None":
        return None

    def get_filename(self, fullname: str) -> str:
        return self._code(fullname)[1]

    def is_package(self, fullname: str) -> bool:
        package = _module_info(self.members, self._module(fullname))
        if package is None:
            raise _zipimport.ZipImportError(f"can't find module {fullname!r}", name=fullname)
        return package

    def get_code(self, fullname: str) -> "types.CodeType":
        return self._code(fullname)[0]

    def get_source(self, fullname: str) -> str | None:
        """Offer the .py sibling zipimport offers, even when execution selected bytecode."""
        suffix = "/__init__.py" if self.is_package(fullname) else ".py"
        member = self.members.get(self._module(fullname) + suffix)
        return None if member is None else _member_bytes(self.read, member).decode()

    def get_data(self, pathname: str) -> bytes:
        """The bytes zipimport's `get_data` reads for `pathname`, a member's path below the
        archive's or relative to it, with its error for a member the archive lacks."""
        key = pathname.removeprefix(self.archive + "/")
        member = self.members.get(key)
        if member is None:
            raise OSError(0, "", key)
        return _member_bytes(self.read, member)

    def _get_files(self) -> dict[str, tuple[str | int, ...]]:
        """zipimport's file table of this archive (`zipimporter._get_files`), from its bytes."""
        if self._table is None:
            self._table = {
                name: (_external._path_join(self.archive, name), *member.values())
                for name, member in self.members.items()
            }
        return self._table

    def invalidate_caches(self) -> None:
        """Nothing to read again, and zipimport's process-wide directory of the archive's path
        stays as it stands, where zipimport's own loader drops it
        (`zipimporter.invalidate_caches`): no prediction reader can use that directory either
        way, since this loader reads the bytes the run's writes leave at that path."""

    def load_module(self, fullname: str) -> "types.ModuleType":
        """zipimport's deprecated `load_module` (`zipimporter.load_module`), the code it runs
        selected from these bytes. zipimport's own `load_module` gives its warning, asked of an
        archive with no member (`_NoMembers`). Where the program replaced zipimport's
        `load_module` or its module lookup (`_get_module_code`), whose code the run's zipimport
        then runs, or where zipimport asks that archive for anything but its file table, raises
        `ZipImportError` without looking the module up in it, or returns, its load differs from
        the one modelled here: the load is noted unmodelled (`noted`), which in the admission
        probe's interpreter refuses the stage even where user code catches the `ZipImportError`
        raised before any code of it runs."""
        replaced = next(
            (
                name
                for name, held in (
                    ("zipimporter.load_module", _zipimport.zipimporter.load_module),
                    ("_get_module_code", vars(_zipimport)["_get_module_code"]),
                )
                if getattr(held, "__globals__", None) is not vars(_zipimport)
            ),
            None,
        )
        if replaced is not None:
            differs = f"runs the program's own {replaced}"
        else:
            stand_in = _NoMembers(self.archive, self.prefix)
            try:
                _zipimport.zipimporter.load_module(stand_in, fullname)
            except _zipimport.ZipImportError:
                looked = stand_in.asked
                differs = None if looked else "ends without looking the module up in its table"
            except _UnmodelledAskError as unmodelled:
                differs = f"asks its loader for {unmodelled.args[0]!r}"
            else:
                differs = "loads the module without finding it in its loader's file table"
        if differs is not None:
            why = (
                f"module '{fullname}' loads through zipimport's deprecated load_module, and this "
                + f"Python's zipimport {differs}, unlike the zipimport Pivot models, so Pivot "
                + "cannot load it from the bytes the run's writes restore as the run loads it"
            )
            if self.noted is not None:
                self.noted(fullname, why)
            raise _zipimport.ZipImportError(why, name=fullname)
        code, origin, package = self._code(fullname)
        module = sys.modules.get(fullname)
        if module is None or not isinstance(module, _MODULE_TYPE):
            module = _MODULE_TYPE(fullname)
            sys.modules[fullname] = module
        module.__loader__ = self
        try:
            if package:
                module.__path__ = [_external._path_join(self.archive, self._module(fullname))]
            if not hasattr(module, "__builtins__"):
                module.__builtins__ = vars(_zipimport)["__builtins__"]  # pyright: ignore[reportAttributeAccessIssue] - zipimport sets it as an attribute, so a module's own setattr runs
            _external._fix_up_module(vars(module), fullname, origin)
            exec(code, vars(module))
        except BaseException:
            del sys.modules[fullname]
            raise
        try:
            module = sys.modules[fullname]
        except KeyError:
            raise ImportError(f"Loaded module {fullname!r} not found in sys.modules") from None
        _bootstrap._verbose_message("import {} # loaded from Zip {}", fullname, origin)
        return module

    def get_resource_reader(self, fullname: str) -> "importlib.resources.abc.TraversableResources":
        """zipimport's resource reader (`zipimporter.get_resource_reader`), its files read from
        the archive's bytes as this loader reads them."""
        # Imported where zipimport imports its reader, so the child imports what the run imports.
        import io
        import zipfile
        from importlib import readers

        # ZipReader accepts the same prefix/package interface; a held ZipFile supplies its bytes.
        reader = readers.ZipReader(self, fullname)
        held = self._resources
        if held is None:
            held = self._resources = zipfile.ZipFile(io.BytesIO(self.read(0, self.size)))
            held.filename = self.archive
        reader.archive = held  # pyright: ignore[reportAttributeAccessIssue] - zipfile.Path accepts ZipFile as well as a path
        return reader

    def exec_module(self, module: "types.ModuleType") -> None:
        exec(self.get_code(module.__name__), vars(module))

    def _module(self, fullname: str) -> str:
        """The path below the archive, with no suffix, zipimport looks `fullname` up at."""
        return self.prefix + fullname.rpartition(".")[2]

    def _code(self, fullname: str) -> "tuple[types.CodeType, str, bool]":
        """zipimport's selection of `fullname`'s code (`zipimport._get_module_code`): the code,
        its origin, and whether the member it came from is a package's."""
        if fullname != self.name:
            return _module_code(
                self.read, self.members, self._module(fullname), fullname, self.archive
            )
        if self.error is not None:
            raise self.error
        assert self.selected is not None
        return self.selected


class _NoMembers:
    """An archive with no member, for zipimport's own `load_module`, which gives its deprecation
    warning from its own code (so a warning filter meets it as it meets zipimport's), then looks
    the module up in its empty file table (`asked`), so it reads no file and raises
    `ZipImportError`. Anything else zipimport asks of it raises `_UnmodelledAskError`."""

    __slots__: "tuple[str, ...]" = ("archive", "asked", "prefix")

    def __init__(self, archive: str, prefix: str) -> None:
        self.archive: str = archive
        self.prefix: str = prefix
        self.asked: bool = False

    def _get_files(self) -> dict[str, tuple[str | int, ...]]:
        self.asked = True
        return {}

    def __getattr__(self, name: str) -> object:
        raise _UnmodelledAskError(name)


class _UnmodelledAskError(BaseException):
    """zipimport asked `_NoMembers` for `args[0]`, which it does not model. Not an `Exception`,
    so no handler of zipimport's takes it for a failed lookup and reads the disk instead."""


def _archive_members(read: "Read", length: int) -> "Members":
    """Read zipimport's directory, including its count, offset, filename and zip64 rules."""
    start = max(length - _ARCHIVE_TAIL, 0)
    tail = read(start, length - start)
    end = tail.rfind(b"PK\x05\x06")
    end64 = tail.rfind(b"PK\x06\x06")
    if end64 >= 0 and end64 + 56 + 20 == end:
        entries = _external._unpack_uint64(tail[end64 + 24 : end64 + 32])
        size = _external._unpack_uint64(tail[end64 + 40 : end64 + 48])
        position = _external._unpack_uint64(tail[end64 + 48 : end64 + 56])
        directory_end = start + end64
    elif end >= 0 and len(tail) - end >= 22:
        entries = _external._unpack_uint16(tail[end + 8 : end + 10])
        size = _external._unpack_uint32(tail[end + 12 : end + 16])
        position = _external._unpack_uint32(tail[end + 16 : end + 20])
        directory_end = start + end
    else:
        raise _zipimport.ZipImportError("not a Zip file")
    at = directory_end - size
    shift = at - position
    if at < 0 or directory_end < position or shift < 0:
        raise _zipimport.ZipImportError("bad central directory size or offset")
    # The directory and all after it, read once and searched as zipimport searches the file.
    data = read(at, length - at)
    at = 0
    members: Members = {}
    count = 0
    while True:
        entry = data[at : at + 46]
        if len(entry) < 4:
            raise EOFError("EOF read where not expected")
        if entry[:4] != b"PK\x01\x02":
            if count != entries:
                raise _zipimport.ZipImportError(f"mismatched num_entries: {count} not {entries}")
            return members
        if len(entry) != 46:
            raise EOFError("EOF read where not expected")
        flags = _external._unpack_uint16(entry[8:10])
        compress = _external._unpack_uint16(entry[10:12])
        dos_time = _external._unpack_uint16(entry[12:14])
        dos_date = _external._unpack_uint16(entry[14:16])
        crc = _external._unpack_uint32(entry[16:20])
        data_size = _external._unpack_uint32(entry[20:24])
        file_size = _external._unpack_uint32(entry[24:28])
        name_size = _external._unpack_uint16(entry[28:30])
        extra_size = _external._unpack_uint16(entry[30:32])
        comment_size = _external._unpack_uint16(entry[32:34])
        offset = _external._unpack_uint32(entry[42:46])
        name_end = at + 46 + name_size
        raw_name = data[at + 46 : name_end]
        at = name_end + extra_size + comment_size
        extra = data[name_end:at]
        if len(raw_name) != name_size or len(extra) != extra_size + comment_size:
            raise _zipimport.ZipImportError("can't read Zip file")
        if flags & 0x800:
            name = raw_name.decode()
        else:
            try:
                name = raw_name.decode("ascii")
            except UnicodeDecodeError:
                name = raw_name.decode("latin1").translate(vars(_zipimport)["cp437_table"])
        if _IN_ZIP64_EXTRA in (file_size, data_size, offset):
            file_size, data_size, offset = _zip64_sizes(extra, file_size, data_size, offset)
        if offset > position:
            raise _zipimport.ZipImportError("bad local header offset")
        members[name] = _ArchiveMember(
            compress=compress,
            data_size=data_size,
            file_size=file_size,
            offset=offset + shift,
            time=dos_time,
            date=dos_date,
            crc=crc,
        )
        count += 1


def _zip64_sizes(extra: bytes, file_size: int, data_size: int, offset: int) -> tuple[int, int, int]:
    """Take deferred sizes/offset from zipimport's first zip64 extra, counted to its buffer end."""
    while extra:
        if len(extra) < 4:
            raise _zipimport.ZipImportError("can't read header extra")
        tag = _external._unpack_uint16(extra[:2])
        size = _external._unpack_uint16(extra[2:4])
        if len(extra) < 4 + size:
            raise _zipimport.ZipImportError("can't read header extra")
        if tag == 1:
            count, left = divmod(len(extra) - 4, 8)
            if left or count > 3:
                raise _zipimport.ZipImportError("can't read header extra")
            import struct

            values = list(struct.unpack_from(f"<{count}Q", extra, 4))
            if file_size == _IN_ZIP64_EXTRA:
                file_size = values.pop(0)
            if data_size == _IN_ZIP64_EXTRA:
                data_size = values.pop(0)
            if offset == _IN_ZIP64_EXTRA:
                offset = values.pop(0)
            break
        extra = extra[4 + size :]
    return file_size, data_size, offset


def _member_bytes(read: "Read", member: _ArchiveMember) -> bytes:
    """Read the local header and exact data, without CRC checks; inflate any nonzero method."""
    offset = member["offset"]
    header = read(offset, 30)
    if len(header) != 30:
        raise EOFError("EOF read where not expected")
    if header[:4] != b"PK\x03\x04":
        raise _zipimport.ZipImportError("bad local file header")
    name_size = _external._unpack_uint16(header[26:28])
    extra_size = _external._unpack_uint16(header[28:30])
    start = offset + 30 + name_size + extra_size
    raw = read(start, member["data_size"])
    if len(raw) != member["data_size"]:
        raise OSError("zipimport: can't read data")
    if member["compress"] == 0:
        return raw
    try:
        decompress = vars(_zipimport)["_get_decompress_func"]()
    except Exception:
        raise _zipimport.ZipImportError("can't decompress data; zlib not available") from None
    return decompress(raw, -15)


def _module_code(
    read: "Read", members: "Members", module: str, name: str, archive: str
) -> "tuple[types.CodeType, str, bool]":
    """Select zipimport's first acceptable source/bytecode and retain the code for execution,
    with its origin and whether the member it came from is a package's."""
    import_error: ImportError | None = None
    for suffix, bytecode, package in _ARCHIVE_FORMS:
        member = members.get(module + suffix)
        if member is None:
            continue
        origin = f"{archive}/{module}{suffix}"
        content = _member_bytes(read, member)
        if not bytecode:
            code = compile(
                content.replace(b"\r\n", b"\n").replace(b"\r", b"\n"),
                origin,
                "exec",
                dont_inherit=True,
            )
            return code, origin, package
        try:
            code = _bytecode_code(content, name, origin, read, members.get(module + suffix[:-1]))
        except ImportError as error:
            import_error = error
            continue
        if code is not None:
            return code, origin, package
    if import_error is not None:
        raise _zipimport.ZipImportError(
            f"module load failed: {import_error}", name=name
        ) from import_error
    raise _zipimport.ZipImportError(f"can't find module {name!r}", name=name)


def _bytecode_code(
    code: bytes, name: str, origin: str, read: "Read", source: _ArchiveMember | None
) -> "types.CodeType | None":
    """Apply zipimport's bytecode header/source checks, then return its unmarshalled code."""
    details = {"name": name, "path": origin}
    flags = _external._classify_pyc(code, name, details)
    if flags & 0b1:
        check = _imp.check_hash_based_pycs
        if source is not None and check != "never" and (flags & 0b10 or check == "always"):
            source_bytes = _member_bytes(read, source)
            source_hash = _imp.source_hash(_external._RAW_MAGIC_NUMBER, source_bytes)
            _external._validate_hash_pyc(code, source_hash, name, details)
    elif source is not None:
        date, dos_time = source["date"], source["time"]
        mtime = vars(_zipimport)["time"].mktime(
            (
                (date >> 9) + 1980,
                (date >> 5) & 0xF,
                date & 0x1F,
                dos_time >> 11,
                (dos_time >> 5) & 0x3F,
                (dos_time & 0x1F) * 2,
                -1,
                -1,
                -1,
            )
        )
        if (
            abs(int.from_bytes(code[8:12], "little") - mtime) > 1
            or int.from_bytes(code[12:16], "little") != source["file_size"]
        ):
            return None
    compiled = _marshal.loads(code[16:])
    if not isinstance(compiled, _CODE_TYPE):
        raise TypeError(f"compiled module {origin!r} is not a code object")
    return compiled
