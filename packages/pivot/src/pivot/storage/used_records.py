# What the runs that made a result used without declaring it, kept in the cache beside the objects
# of that result, so that it goes where the result goes: to each checkout that shares the cache, and
# with ``pivot push`` and ``pivot pull`` to another machine (``remote/used.py``).
#
# Each record (``types.UndeclaredUse``) is a file of its own, ``used/ab/<rest of the result's
# key>/<digest>.json`` beside the object store, named by a digest of all that it says. So nobody ever
# changes one, and writers need no lock. A result can have been made more than once, each time with
# another content of something undeclared, and it holds where one of its records does
# (``undeclared.Asker.change``).

from __future__ import annotations

import contextlib
import datetime
import errno
import functools
import hashlib
import json
import os
import pathlib
import typing
from typing import TYPE_CHECKING, Final

from pivot import types
from pivot.storage import cache
from pivot.types import UndeclaredUse

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Mapping

    from pivot.types import LockData

USED_DIR: Final = "used"
# Another form of a record needs another version: one that is not read counts as no record
_VERSION: Final = 1
# So many records of one result are kept, the newest
KEPT: Final = 5
# Each look at them that fails means that another writer removed one meanwhile
_LOOKS: Final = 20
NOBODY_WATCHED: Final = "nobody watched the run that made this result, or its record is not here"


def result_key(input_hash: str, output_hashes: Mapping[str, str]) -> str:
    """The key of one result of a stage: its run cache key and the hash of each output, by
    identity key. A record made for one result says nothing about another."""
    outputs = sorted(output_hashes.items())
    return hashlib.sha256(json.dumps([input_hash, outputs]).encode()).hexdigest()


def lock_key(input_hash: str, lock_data: LockData) -> str:
    """``result_key`` of the result ``lock_data`` records."""
    outputs = lock_data["output_hashes"]
    return result_key(
        input_hash, {types.identity_key(out): info["hash"] for out, info in outputs.items()}
    )


def _root(object_root: pathlib.Path) -> pathlib.Path:
    """The folder of all records: beside the object store itself where ``files`` is a link."""
    return pathlib.Path(os.path.realpath(object_root)).parent / USED_DIR


def _folder(object_root: pathlib.Path, result: str) -> pathlib.Path:
    return _root(object_root) / result[:2] / result[2:]


def _name(use: UndeclaredUse) -> str:
    """The file name of ``use``."""
    return hashlib.sha256(to_bytes([use])).hexdigest()[:32] + ".json"


def read(object_root: pathlib.Path, result: str) -> list[UndeclaredUse]:
    """The records of ``result``, newest first. An ``OSError`` says that one is there that cannot
    be read."""
    return newest(_files(_folder(object_root, result), result).values())


def _files(folder: pathlib.Path, result: str) -> dict[str, UndeclaredUse]:
    """The record in each file of ``folder``, the folder of ``result``."""
    for _ in range(_LOOKS):
        try:
            names = [name for name in os.listdir(folder) if name.endswith(".json")]
        except FileNotFoundError:
            return {}
        found = dict[str, UndeclaredUse]()
        try:
            for name in names:
                for use in from_bytes((folder / name).read_bytes(), result):
                    found[name] = use
        except FileNotFoundError:
            # It went for a newer one that this list lacks: the others alone could say less
            continue
        return found
    raise OSError(errno.EBUSY, "its records change too often to be read", os.fspath(folder))


def newest(uses: Iterable[UndeclaredUse]) -> list[UndeclaredUse]:
    """``uses`` of one result, newest first: of those that differ in their time alone the newest,
    and ``KEPT`` in all."""
    found = list[UndeclaredUse]()
    for use in sorted(uses, key=lambda use: use["made"], reverse=True):
        if all({**use, "made": other["made"]} != other for other in found):
            found.append(use)
    return found[:KEPT]


def keep(object_root: pathlib.Path, use: UndeclaredUse) -> None:
    """Keep ``use``, the record of a result that was made just now."""
    use["made"] = datetime.datetime.now(datetime.UTC).isoformat(timespec="microseconds")
    add(object_root, [use])


def add(object_root: pathlib.Path, uses: Collection[UndeclaredUse]) -> None:
    """Keep ``uses``, records of one result, with those that it has."""
    if not uses:
        return
    result = next(iter(uses))["result"]
    folder = _folder(object_root, result)
    there = read(object_root, result)
    for use in newest([*there, *uses]):
        if use not in there:
            write = functools.partial(_write, to_bytes([use]))
            cache.atomic_write_file(folder / _name(use), write, mode=0o644)
    files = _files(folder, result)
    # Of these files alone: another writer's newer record can have come since
    for name in files.keys() - {_name(use) for use in newest(files.values())}:
        (folder / name).unlink(missing_ok=True)


def _write(body: bytes, fd: int) -> None:
    with os.fdopen(fd, "wb") as file:
        file.write(body)


def collect(object_root: pathlib.Path, named: Collection[str], cutoff: float) -> int:
    """Remove the records from before ``cutoff`` of each result of which ``named``, the objects
    that a record of Pivot names, lacks an output. Returns how many."""
    removed = 0
    for path in _root(object_root).glob("??/*/*.json"):
        with contextlib.suppress(OSError):
            if path.stat().st_ctime > cutoff:
                continue
            uses = from_bytes(path.read_bytes(), path.parent.parent.name + path.parent.name)
            if uses and all(output in named for output in uses[0]["outputs"]):
                continue
            path.unlink()
            removed += 1
            path.parent.rmdir()  # its other records keep it
    return removed


# --------------------------------------------------------------------------------------------------
# The form, in a file and on a remote
# --------------------------------------------------------------------------------------------------


def to_bytes(uses: list[UndeclaredUse]) -> bytes:
    document = {"version": _VERSION, "uses": uses}
    return json.dumps(document, sort_keys=True, separators=(",", ":")).encode()


def from_bytes(body: bytes, result: str) -> list[UndeclaredUse]:
    """The records of ``result`` in ``body``: none where it is of another version, or not one. A
    malformed record is dropped and hides no other."""
    try:
        document: object = json.loads(body)
    except (ValueError, RecursionError):  # no JSON, no UTF-8, or a number of too many digits
        return []
    if not _is_dict(document) or document.get("version") != _VERSION:
        return []
    uses = document.get("uses")
    if not _is_list_of(uses, object):
        return []
    return [use for use in uses if _is_use(use) and use["result"] == result]


def _is_dict(value: object) -> typing.TypeGuard[dict[str, object]]:
    return isinstance(value, dict)


def _is_list_of[T](value: object, kind: type[T]) -> typing.TypeGuard[list[T]]:
    return isinstance(value, list) and all(
        isinstance(item, kind) for item in typing.cast("list[object]", value)
    )


def _is_find(value: object) -> bool:
    if not _is_dict(value) or not _is_list_of(value.get("unreached", []), str):
        return False
    if value.keys() - {"unreached"} != {"question", "answer", "carried"}:
        return False
    question, answer = value["question"], value["answer"]
    if not _is_dict(question) or len(question) != 1:
        return False
    ((kind, of),) = question.items()
    if kind in ("dir_without", "others_in"):
        is_asked = (
            _is_list_of(of, object)
            and len(of) == 2
            and isinstance(of[0], str)
            and _is_list_of(of[1], str)
        )
    else:
        is_asked = kind in ("file", "link", "dir", "variable") and isinstance(of, str)
    is_answer = answer is None or isinstance(answer, str | bool)
    return is_asked and is_answer and isinstance(value["carried"], bool)


def _is_use(value: object) -> typing.TypeGuard[UndeclaredUse]:
    return (
        _is_dict(value)
        and value.keys() == {"result", "outputs", "made", "finds", "unheard"}
        and isinstance(value["result"], str)
        and isinstance(value["made"], str)
        and _is_list_of(value["outputs"], str)
        and _is_list_of(value["unheard"], str)
        and _is_list_of(value["finds"], object)
        and all(_is_find(find) for find in value["finds"])
    )
