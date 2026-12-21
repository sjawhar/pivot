import sys

# Children load this helper before measuring imports; importing typing would change that snapshot.
TYPE_CHECKING = False
if TYPE_CHECKING:
    import importlib.machinery
    import importlib.resources.abc
    import types
    import zipfile

_bootstrap = sys.modules["_frozen_importlib"]
_external = sys.modules["_frozen_importlib_external"]
_imp = sys.modules["_imp"]
_marshal = sys.modules["marshal"]
# Python's path hooks install zipimport at interpreter start, before any child measures imports.
_zipimport = sys.modules["zipimport"]
_CODE_TYPE = type(compile("", "<code type>", "exec"))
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
    members = table(data)
    return None if members is None else spec_from_table(data, members, archive, inside, name)


def table(data: bytes) -> "dict[str, _ArchiveMember] | None":
    """zipimport's directory of an archive holding `data`, by member name; None where zipimport
    refuses the archive."""
    try:
        return _archive_members(data)
    except _zipimport.ZipImportError:
        return None


def spec_from_table(
    data: bytes, members: "dict[str, _ArchiveMember]", archive: str, inside: str, name: str
) -> "importlib.machinery.ModuleSpec | None":
    """`spec` of an archive holding `data`, whose directory is `members` (`table`)."""
    tail = name.rpartition(".")[2]
    module = f"{inside}/{tail}" if inside else tail
    package = next(
        (package for suffix, _code, package in _ARCHIVE_FORMS if module + suffix in members),
        None,
    )
    if package is None:
        if f"{module}/" not in members:
            return None
        portion = _bootstrap.ModuleSpec(name, None, is_package=True)
        portion.submodule_search_locations = [f"{archive}/{module}"]
        return portion
    loader = Loader(data, members, archive, module, name, package)
    found = _bootstrap.ModuleSpec(name, loader, origin=loader.origin, is_package=package)
    found.has_location = True
    if package:
        found.submodule_search_locations = [_external._path_split(loader.origin)[0]]
    return found


class Loader:
    """Load selected code and resources from held archive bytes, without reopening the disk.

    `prefix` follows zipimport's convention. The overlay supplies an absolute `archive` path,
    including when the search entry that led to it was relative."""

    name: str
    origin: str
    package: bool
    code: "types.CodeType | None"
    data: bytes
    members: dict[str, _ArchiveMember]
    archive: str
    prefix: str
    source: _ArchiveMember | None
    error: ImportError | None
    _resources: "zipfile.ZipFile | None"

    def __init__(
        self,
        data: bytes,
        members: dict[str, _ArchiveMember],
        archive: str,
        module: str,
        name: str,
        package: bool,
    ) -> None:
        self.name = name
        self.package = package
        self.data = data
        self.members = members
        self.archive = archive
        inside = module.rpartition("/")[0]
        self.prefix = inside + "/" if inside else ""
        self.source = members.get(module + ("/__init__.py" if package else ".py"))
        self.error = None
        self._resources = None
        try:
            self.code, self.origin = _module_code(data, members, module, name, archive)
        except ImportError as error:
            # spec_from_file_location suppresses only ImportError from zipimport.get_filename.
            self.code, self.origin = None, _UNKNOWN_ORIGIN
            self.error = error

    def create_module(self, _spec: "importlib.machinery.ModuleSpec") -> "types.ModuleType | None":
        return None

    def get_filename(self, fullname: str) -> str:
        self.get_code(fullname)
        return self.origin

    def is_package(self, fullname: str) -> bool:
        self._check_name(fullname)
        return self.package

    def get_code(self, fullname: str) -> "types.CodeType":
        self._check_name(fullname)
        if self.error is not None:
            raise self.error
        assert self.code is not None
        return self.code

    def get_source(self, fullname: str) -> str | None:
        """Offer the .py sibling zipimport offers, even when execution selected bytecode."""
        self._check_name(fullname)
        return None if self.source is None else _member_bytes(self.data, self.source).decode()

    def get_data(self, pathname: str) -> bytes:
        """The bytes zipimport's `get_data` reads for `pathname`, a member's path below the
        archive's or relative to it, with its error for a member the archive lacks."""
        key = pathname.removeprefix(self.archive + "/")
        member = self.members.get(key)
        if member is None:
            raise OSError(0, "", key)
        return _member_bytes(self.data, member)

    def get_resource_reader(self, fullname: str) -> "importlib.resources.abc.TraversableResources":
        """zipimport's resource reader (`zipimporter.get_resource_reader`), its files read from
        the archive's bytes this loader holds."""
        # Imported where zipimport imports its reader, so the child imports what the run imports.
        import io
        import zipfile
        from importlib import readers

        # ZipReader accepts the same prefix/package interface; a held ZipFile supplies its bytes.
        reader = readers.ZipReader(self, fullname)  # pyright: ignore[reportArgumentType] - ZipReader also accepts this loader's archive/prefix interface
        held = self._resources
        if held is None:
            held = self._resources = zipfile.ZipFile(io.BytesIO(self.data))
            held.filename = self.archive
        reader.archive = held  # pyright: ignore[reportAttributeAccessIssue] - zipfile.Path accepts ZipFile as well as a path
        return reader

    def exec_module(self, module: "types.ModuleType") -> None:
        exec(self.get_code(module.__name__), vars(module))

    def _check_name(self, fullname: str) -> None:
        if fullname != self.name:
            raise ImportError("loader for " + self.name + " cannot handle " + fullname)


def _archive_members(data: bytes) -> dict[str, _ArchiveMember]:
    """Read zipimport's directory, including its count, offset, filename and zip64 rules."""
    start = max(len(data) - _ARCHIVE_TAIL, 0)
    tail = data[start:]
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
    members = dict[str, _ArchiveMember]()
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


def _member_bytes(data: bytes, member: _ArchiveMember) -> bytes:
    """Read the local header and exact data, without CRC checks; inflate any nonzero method."""
    offset = member["offset"]
    header = data[offset : offset + 30]
    if len(header) != 30:
        raise EOFError("EOF read where not expected")
    if header[:4] != b"PK\x03\x04":
        raise _zipimport.ZipImportError("bad local file header")
    name_size = _external._unpack_uint16(header[26:28])
    extra_size = _external._unpack_uint16(header[28:30])
    start = offset + 30 + name_size + extra_size
    raw = data[start : start + member["data_size"]]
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
    data: bytes, members: dict[str, _ArchiveMember], module: str, name: str, archive: str
) -> "tuple[types.CodeType, str]":
    """Select zipimport's first acceptable source/bytecode and retain the code for execution."""
    import_error: ImportError | None = None
    for suffix, bytecode, _package in _ARCHIVE_FORMS:
        member = members.get(module + suffix)
        if member is None:
            continue
        origin = f"{archive}/{module}{suffix}"
        content = _member_bytes(data, member)
        if not bytecode:
            code = compile(
                content.replace(b"\r\n", b"\n").replace(b"\r", b"\n"),
                origin,
                "exec",
                dont_inherit=True,
            )
            return code, origin
        try:
            code = _bytecode_code(content, name, origin, data, members.get(module + suffix[:-1]))
        except ImportError as error:
            import_error = error
            continue
        if code is not None:
            return code, origin
    if import_error is not None:
        raise _zipimport.ZipImportError(
            f"module load failed: {import_error}", name=name
        ) from import_error
    raise _zipimport.ZipImportError(f"can't find module {name!r}", name=name)


def _bytecode_code(
    code: bytes, name: str, origin: str, data: bytes, source: _ArchiveMember | None
) -> "types.CodeType | None":
    """Apply zipimport's bytecode header/source checks, then return its unmarshalled code."""
    details = {"name": name, "path": origin}
    flags = _external._classify_pyc(code, name, details)
    if flags & 0b1:
        check = _imp.check_hash_based_pycs
        if source is not None and check != "never" and (flags & 0b10 or check == "always"):
            source_bytes = _member_bytes(data, source)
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
