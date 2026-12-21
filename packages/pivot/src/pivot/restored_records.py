import errno
import sys

# A child interpreter loads this module from its file before it imports filesystem modules, so it
# imports only the built-in `errno` and the already-held `sys`; importing typing would change
# what the child measures. Read as a static condition by the type checkers.
TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

_os = sys.modules["_frozen_importlib_external"]._os
_S_IFMT = 0o170000
_S_IFDIR = 0o040000
_S_IFREG = 0o100000
_S_IFLNK = 0o120000
_BYTES = "b"
_FILE = "f"
_EXTENSION = "e"
_DIGEST = "h"
_PAYLOADS = (_BYTES, _FILE, _EXTENSION, _DIGEST)


def record(mode: int, payload: str = "", link: str = "", alias: bool = False) -> str:
    """The record of the entry the run's earlier writes leave at a path: its mode (0 for one they
    remove, below which only the paths with records of their own stand), for a file its payload,
    for a symlink its target, and whether it is a projection of a symlink's target in the cache,
    which the disk's own entry there replaces."""
    return f"m{mode:x}:{int(alias)}:{link.encode('utf-8', 'surrogateescape').hex()}:{payload}"


def bytes_payload(digest: str, data: bytes) -> str:
    """The payload of a restored file of object `digest`, carrying its bytes `data`."""
    return f"{_BYTES}{digest}:{data.hex()}"


def file_payload(digest: str, location: str) -> str:
    """The payload of a restored file of object `digest`, whose bytes are read when an import
    reads them, from the cache's file of that object at `location`."""
    return f"{_FILE}{digest}:{location}"


def extension_payload(digest: str, copy: str) -> str:
    """The payload of a restored extension module of object `digest`, which a child creates from
    its private copy at `copy`; the parent makes the copy and removes it once the child ended."""
    return f"{_EXTENSION}{digest}:{copy}"


def digest_payload(digest: str) -> str:
    """The payload of a restored file of object `digest` whose bytes no child can read: those the
    import system never reads, of an object only a download publishes, or of one the parent could
    not read, whose load fails."""
    return f"{_DIGEST}{digest}:"


def confirmation_key(value: str) -> str:
    """`record`'s `value` as a kept confirmation is keyed by it: a carried file's bytes
    (`bytes_payload`) left out, since its object's digest fixes them; every other field kept."""
    fields = value.split(":", 4)
    if len(fields) == 5 and fields[3].startswith(_BYTES):
        return ":".join(fields[:4])
    return value


def fields(records: "Mapping[str, str]") -> list[str]:
    """The stdin section of `records`, by path: their count, then each path and its record, in
    sorted path order."""
    section = [str(len(records))]
    for path in sorted(records):
        section.extend((path, records[path]))
    return section


def read_fields(section: "Iterator[str]") -> dict[str, str]:
    """The records, by path, of the section of `fields` that `section` yields next, each of its
    fields consumed."""
    return {next(section): next(section) for _ in range(int(next(section)))}


def _parse(value: str) -> "tuple[int, str, str, bool]":
    """The mode, payload, symlink target and projection mark of `record`'s `value`."""
    if not value.startswith("m"):
        raise ValueError("not an entry record: " + value[:40])
    mode_text, alias, link, payload = value[1:].split(":", 3)
    mode = int(mode_text, 16)
    if mode & _S_IFMT == _S_IFREG and payload[:1] not in _PAYLOADS:
        raise ValueError("a file's record holds no payload: " + value[:40])
    return mode, payload, bytes.fromhex(link).decode("utf-8", "surrogateescape"), alias == "1"


def _parent(path: str) -> str:
    """The directory of the absolute path `path`; `/` for `/` itself."""
    return path[: path.rfind("/")] or "/"


class RecordsBackend:
    """A child's records of the entries the run's earlier writes leave, over the disk, with no
    cached path resolutions: `restored_load.Backend` in a child."""

    def __init__(self, records: "Mapping[str, str]") -> None:
        self.records: dict[str, tuple[int, str, str, bool]] = {
            path: _parse(value) for path, value in records.items()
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
                    _os.lstat(path)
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
            # A restore makes the directories on its way where the disk's lookup meets nothing,
            # an error included, as the parent's view reads them (`os.path.lexists`).
            try:
                _os.lstat(path)
            except OSError:
                return _S_IFDIR | 0o755, "", ""
        return None

    def _payload(self, path: str) -> str | None:
        """The payload of the file the records leave at `path`; None for any other entry, and
        for a path they leave to the disk."""
        projected = self._projection(path)
        if projected is None or projected[0] & _S_IFMT != _S_IFREG:
            return None
        return projected[1]

    def entry(self, path: str) -> "tuple[int | None, bool, bool]":
        projected = self._projection(path)
        if projected is not None:
            return projected[0] or None, not projected[0], True
        try:
            return _os.lstat(path).st_mode, False, False
        except FileNotFoundError:
            return None, False, False

    def link(self, path: str) -> str:
        projected = self._projection(path)
        if projected is not None and projected[0] & _S_IFMT == _S_IFLNK:
            return projected[2]
        return _os.readlink(path)

    def searchable(self, path: str) -> "tuple[bool, bool]":
        projected = self._projection(path)
        if projected is not None:
            return bool(projected[0] & 0o100), True
        return _os.access(path, 1, effective_ids=True), False

    def listdir(self, path: str) -> list[str]:
        projected = self._projection(path)
        if projected is not None:
            if projected[0] & _S_IFMT != _S_IFDIR:
                raise NotADirectoryError(errno.ENOTDIR, "Not a directory", path)
            names: list[str] = []
        else:
            names = _os.listdir(path)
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

    def digest(self, path: str) -> str | None:
        payload = self._payload(path)
        return None if payload is None else payload[1:].partition(":")[0]

    def read_bytes(self, path: str) -> bytes:
        projected = self._projection(path)
        if projected is None:
            with open(path, "rb") as opened:
                return opened.read()
        mode, payload, _link = projected
        if mode & _S_IFMT == _S_IFDIR:
            raise IsADirectoryError(errno.EISDIR, "Is a directory", path)
        kind, held = payload[:1], payload[1:].partition(":")[2]
        if kind == _BYTES:
            return bytes.fromhex(held)
        if kind in (_FILE, _EXTENSION):
            with open(held, "rb") as opened:
                return opened.read()
        raise OSError(errno.EIO, "Pivot could not read the restored file", path)

    def extension(self, path: str) -> str | None:
        payload = self._payload(path)
        if payload is None or not payload.startswith(_EXTENSION):
            return None
        return payload[1:].partition(":")[2]
