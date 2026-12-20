"""A module's load, in a child interpreter, from the file a restore of the run's earlier writes
leaves, which the child cannot read on the disk: the parent gives each such file's payload in
one stdin section (`fields`, `read_fields`), and the child runs the module from it (`spec`,
`Loader`). Pivot's hidden-dependency probe (`executor.admission`) and the interpreter that
confirms a worker's imports (`import_origin.report_worker_origins`) both run it.

A child loads this module from its file, or runs its source, before it imports anything, so the
module imports only `sys`, which every interpreter holds from its start: the load adds no module
the child measures.

A payload: "b" and the file's bytes in hex, a source file's or a bytecode file's, by its suffix;
"e" and the path of a private copy of an extension module, which the parent makes and removes
once the child ended; "r" for no file there; "" for a file whose bytes the parent could not read,
whose load fails."""

import sys

# Read as a static condition by the type checkers; this module imports nothing at run time.
TYPE_CHECKING = False
if TYPE_CHECKING:
    import importlib.machinery
    import types
    from collections.abc import Iterator, Mapping

REMOVED = "r"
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


def spec(name: str, origin: str, payload: str) -> "importlib.machinery.ModuleSpec | None":
    """The spec of module `name` at its file `origin`, run from that file's `payload` (`Loader`);
    None where the payload names no file there. A package, `origin` an `__init__` file, searches
    `origin`'s directory."""
    if payload == REMOVED:
        return None
    found = _bootstrap.ModuleSpec(name, Loader(name, origin, payload), origin=origin)
    found.has_location = True
    directory, tail = _external._path_split(origin)
    if tail in _INIT_FILES:
        found.submodule_search_locations = [directory]
    return found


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

    def create_module(self, spec: "importlib.machinery.ModuleSpec") -> "types.ModuleType | None":
        if not self.payload.startswith(_EXTENSION):
            return None
        copy = _bootstrap.ModuleSpec(spec.name, self, origin=self.payload[1:])
        module = _imp.create_dynamic(copy)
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
