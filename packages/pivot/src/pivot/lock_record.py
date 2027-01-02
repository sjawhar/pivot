"""A stage's lock as the engine compares it: questions with the answers that the result's run had,
beside the answers of now. The engine (``incremental-python``) says whether all of them are answered
the same, and which are not. Nothing here compares; ``skip.check_stage`` words what it says.
"""

from __future__ import annotations

import functools
import json
import logging
import threading
from typing import TYPE_CHECKING, Any, Final, NamedTuple

import xxhash

from pivot import gc_guard, types
from pivot.types import ChangeType, CodeChange, DepChange, ParamChange

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

    from pivot.types import ArtifactIdentity, HashInfo, LockData

_logger = logging.getLogger(__name__)

_UNASKED: Final = (
    "core.watch_undeclared is on, and pivot cannot tell whether something a stage used without "
    "declaring it has changed: %s. It decides as it does with the setting off."
)

type _Answer = str | bool | None
# What is asked (its kind and its name), the run's answer and the one of now: a text, False where
# one side does not have it, None where nobody can tell, which is never the same
type _Row = tuple[str, str, _Answer, _Answer]

_EVERYTHING = "everything"
_OUTPUT_PATHS, _SOURCE, _READS, _BITS = "output paths", "source", "reads", "executable bits"


def has_engine() -> bool:
    """Whether the engine is installed. ``pivot commit`` decides without it, as with the setting
    off; the commands that need it say so (``undeclared.require_package``)."""
    try:
        import incremental_python  # noqa: F401  # pyright: ignore[reportUnusedImport] - availability check
    except ModuleNotFoundError:
        return False
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as error:  # noqa: BLE001 - a build for another machine, or a panic as it loads
        warn_unasked(_fault(error))
        return False
    return True


class EngineError(Exception):
    """The engine raised an error, or what it said is no answer."""


def _fault(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}"


_WARNS = threading.Lock()


def warn_unasked(why: str) -> None:
    """Say once why the engine cannot be asked: each stage would say it again, and several are
    decided at once."""
    with _WARNS:
        _warn_once(why)


@functools.cache
def _warn_once(why: str) -> None:
    _logger.warning(_UNASKED, why)


class Changes(NamedTuple):
    """What a stage's lock does not answer as it is now."""

    holds: bool  # nothing changed
    code: list[CodeChange]
    params: list[ParamChange]
    inputs: list[DepChange]
    output_paths: bool


def changes(  # noqa: PLR0913 - what a stage is made of
    lock_data: LockData,
    fingerprint: Mapping[str, str],
    params: Mapping[str, Any],
    inputs: Mapping[ArtifactIdentity, HashInfo],
    output_paths: Iterable[ArtifactIdentity],
    *,
    source_trusted: bool,
    reads_available: bool,
    bits_recorded: bool,
) -> Changes:
    """What changed between the run that wrote ``lock_data`` and now, as the engine says it. Each
    kind is in the order of its names. It is asked about everything at once first, and about each
    part only where that is not the same: in most stages nothing changed, and they have many parts.
    Raises ``EngineError``.

    ``source_trusted`` is False where the code now cannot be told (``skip.rerun_mark_reason``),
    ``reads_available`` where an object the run read by hash is gone, and ``bits_recorded`` where
    the lock says nothing of a file's executable bit."""
    then_inputs = lock_data["dep_hashes"]
    by_key = {types.identity_key(one): one for one in (*then_inputs, *inputs)}
    inputs_then = {types.identity_key(one): info for one, info in then_inputs.items()}
    inputs_now = {types.identity_key(one): info for one, info in inputs.items()}
    paths_then, paths_now = _names(lock_data["output_hashes"]), _names(output_paths)
    flags: list[_Row] = [
        (_SOURCE, "", "known", "known" if source_trusted else None),
        (_READS, "", "available", "available" if reads_available else False),
        (_BITS, "", "known" if bits_recorded else None, "known"),
    ]
    with gc_guard.pause_gc():  # a recorded param can be nested deeply
        then = _digest([lock_data["code_manifest"], lock_data["params"], inputs_then, paths_then])
        now = _digest([fingerprint, params, inputs_now, paths_now])
        if not _told([(_EVERYTHING, "", then, now), *flags]):
            return Changes(holds=True, code=[], params=[], inputs=[], output_paths=False)
        changed = _told(
            [
                *_rows(
                    "code", lock_data["code_manifest"], fingerprint, lambda value, _other: value
                ),
                *_rows("param", lock_data["params"], params, lambda value, _other: _text(value)),
                *_rows("input", inputs_then, inputs_now, _input),
                (_OUTPUT_PATHS, "", paths_then, paths_now),
                *flags,
            ]
        )
    return Changes(
        holds=not changed,
        code=[
            CodeChange(
                key=name,
                old_hash=lock_data["code_manifest"].get(name),
                new_hash=fingerprint.get(name),
                change_type=how,
            )
            for kind, name, how in changed
            if kind == "code"
        ],
        params=[
            ParamChange(
                key=name,
                old_value=lock_data["params"].get(name),
                new_value=params.get(name),
                change_type=how,
            )
            for kind, name, how in changed
            if kind == "param"
        ],
        inputs=[
            DepChange(
                identity=by_key[name],
                old_hash=_hash_of(then_inputs, by_key[name]),
                new_hash=_hash_of(inputs, by_key[name]),
                change_type=how,
            )
            for kind, name, how in changed
            if kind == "input"
        ],
        output_paths=any(kind == _OUTPUT_PATHS for kind, _, _ in changed),
    )


def _told(rows: list[_Row]) -> list[tuple[str, str, ChangeType]]:
    """The kind and the name of each question that the engine finds answered otherwise than by the
    result's run, and how."""
    import incremental_python

    held = json.dumps([{"asked": [({"own": row[:2]}, row[2]) for row in rows]}])
    today = json.dumps([({"own": row[:2]}, row[3]) for row in rows])
    try:
        told = json.loads(incremental_python.holds_now(".", held, today))
        if "use" in told:
            return []
        return [(*question["own"], _how(then, now)) for question, then, now in told["changed"]]
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as error:  # a panic of Rust code is no `Exception`
        raise EngineError(_fault(error)) from error


def _rows[T](
    kind: str, then: Mapping[str, T], now: Mapping[str, T], answer: Callable[[T, T], _Answer]
) -> Iterable[_Row]:
    """A row for each name that either side has. ``answer`` gets the value and the other side's;
    of a name that one side alone has, that it is there says enough."""
    for name in sorted(then.keys() | now.keys()):
        if name in then and name in now:
            old, new = then[name], now[name]
            yield kind, name, answer(old, new), answer(new, old)
        else:
            yield (
                kind,
                name,
                "there" if name in then else False,
                "there" if name in now else False,
            )


def _text(value: object) -> str | None:
    """A param's canonical JSON text. Both sides are JSON-mode dumps with set members already sorted
    (``parameters.get_effective_params``). Python equality alone would call a NaN param changed on
    every run, because nan != nan. None where the value is nested deeper than CPython's JSON goes:
    current params are capped at depth 254 by Pydantic, so such a recorded one is another."""
    try:
        return json.dumps(value, sort_keys=True)
    except RecursionError:
        return None


def _digest(everything: list[object]) -> str | None:
    """One for all that a stage is made of, None where ``_text`` is, and where JSON does not know
    a value: whether that is compared at all, the rows say."""
    try:
        text = _text(everything)
    except TypeError:
        return None
    return None if text is None else xxhash.xxh3_128_hexdigest(text.encode())


def _input(info: HashInfo, other: HashInfo) -> str:
    """An input's answer: a directory's whole record, and a file's hash with its executable bit,
    which is left out where ``other``, the other side's record, or this one does not know it
    (``types.bits_agree``)."""
    if "nfiles" in info:
        return json.dumps(info, sort_keys=True)
    if info["isexec"] is None or ("nfiles" not in other and other["isexec"] is None):
        return info["hash"]
    return f"{info['hash']} {'executable' if info['isexec'] else 'plain'}"


def _names(identities: Iterable[ArtifactIdentity]) -> str:
    return json.dumps(sorted(types.identity_key(one) for one in identities))


def _how(then: _Answer, now: _Answer) -> ChangeType:
    if then is False:
        return ChangeType.ADDED
    return ChangeType.REMOVED if now is False else ChangeType.MODIFIED


def _hash_of(hashes: Mapping[ArtifactIdentity, HashInfo], one: ArtifactIdentity) -> str | None:
    return hashes[one]["hash"] if one in hashes else None
