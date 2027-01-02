"""What a result was made of as the engine compares it: questions with the answers that the result's
run had, beside the answers of now. The engine (``incremental-python``) says whether all of them are
answered the same, and which are not. Nothing here compares, and nothing else in Pivot decides
whether a result still holds; ``skip.check_stage`` words what it says.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, NamedTuple

import xxhash

from pivot import gc_guard, types
from pivot.types import ChangeType, CodeChange, DepChange, ParamChange

try:
    import incremental_python
except ImportError as error:
    raise ImportError(
        "pivot decides with the package incremental-python whether a stage's result still holds, "
        + f"and cannot load it: {error}. It comes with pivot: install it again "
        + "(`uv pip install --reinstall-package incremental-python pivot`)."
    ) from error

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from pivot.types import ArtifactIdentity, HashAndBit, HashInfo, LockData

type _Answer = str | bool | None
# What is asked (its kind and its name), the run's answer and the one of now: a text, False where
# one side does not have it, None where nobody can tell, which is never the same
type _Row = tuple[str, str, _Answer, _Answer]

_EVERYTHING = "everything"
_OUTPUT_PATHS, _SOURCE, _READS, _BITS = "output paths", "source", "reads", "executable bits"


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
    """What changed between the run that wrote ``lock_data`` and now. Each kind is in the order of
    its names. The engine is asked about everything at once first, and about each part only where
    that is not the same: in most stages nothing changed, and they have many parts.

    ``source_trusted`` is False where the code now cannot be told (``skip.rerun_mark_reason``),
    ``reads_available`` where an object the run read by hash is gone, and ``bits_recorded`` where
    the lock says nothing of a file's executable bit."""
    then_paths, now_paths = _names(lock_data["output_hashes"]), _names(output_paths)
    flags: list[_Row] = [
        (_SOURCE, "", "known", "known" if source_trusted else None),
        (_READS, "", "available", "available" if reads_available else False),
        (_BITS, "", "known" if bits_recorded else None, "known"),
    ]
    with gc_guard.pause_gc():  # a recorded param can be nested deeply
        then = _digest(
            lock_data["code_manifest"],
            lock_data["params"],
            _by_key(lock_data["dep_hashes"]),
            then_paths,
        )
        now = _digest(fingerprint, params, _by_key(inputs), now_paths)
    if not _told([(_EVERYTHING, "", then, now), *flags]):
        return Changes(holds=True, code=[], params=[], inputs=[], output_paths=False)
    told = _told(
        _code_rows(lock_data["code_manifest"], fingerprint),
        _param_rows(lock_data["params"], params),
        _input_rows(lock_data["dep_hashes"], inputs),
        [(_OUTPUT_PATHS, "", then_paths, now_paths), *flags],
    )
    return Changes(
        holds=not told,
        code=_code_changes(told, lock_data["code_manifest"], fingerprint),
        params=_param_changes(told, lock_data["params"], params),
        inputs=_input_changes(told, lock_data["dep_hashes"], inputs),
        output_paths=any(kind == _OUTPUT_PATHS for kind, _, _ in told),
    )


def code_changes(then: Mapping[str, str], now: Mapping[str, str]) -> list[CodeChange]:
    """What changed between two code manifests."""
    return _code_changes(_told(_code_rows(then, now)), then, now)


def param_changes(then: Mapping[str, Any], now: Mapping[str, Any]) -> list[ParamChange]:
    """What changed between two stages' params."""
    return _param_changes(_told(_param_rows(then, now)), then, now)


def input_changes(
    then: Mapping[ArtifactIdentity, HashInfo], now: Mapping[ArtifactIdentity, HashInfo]
) -> list[DepChange]:
    """What changed between the records of a stage's inputs, or of its outputs. An executable bit
    that one side does not know is no change (``types.bits_agree``)."""
    return _input_changes(_told(_input_rows(then, now)), then, now)


def other_files(
    then: Mapping[str, HashAndBit], now: Mapping[str, HashAndBit], *, bits_known: bool = True
) -> list[str]:
    """The name of each file whose hash or executable bit is another one, or that only one side has.
    A bit that one side does not know is another one than any that is known, unless ``bits_known``
    is False (``types.bits_agree``)."""

    def answer(one: HashAndBit, other: HashAndBit) -> str:
        unknown = one[1] is None or other[1] is None
        return one[0] if unknown and not bits_known else f"{one[0]} {one[1]}"

    return [name for _, name, _ in _told(_rows("file", then, now, answer))]


type _Told = Sequence[tuple[str, str, ChangeType]]  # the kind, the name, how it changed


def _told(*rows: Iterable[_Row]) -> _Told:
    """Each question that the engine finds answered otherwise than by the result's run. It gets them
    by their number, since a name can hold bytes that are no text (``os.fsdecode``)."""
    with gc_guard.pause_gc():  # a recorded param can be nested deeply
        asked = [row for some in rows for row in some]
        questions = [{"own": ("row", str(number))} for number in range(len(asked))]
        held = [{"asked": [(one, row[2]) for one, row in zip(questions, asked, strict=True)]}]
        today = [(one, row[3]) for one, row in zip(questions, asked, strict=True)]
        told = json.loads(incremental_python.holds_now(".", json.dumps(held), json.dumps(today)))
    if "use" in told:
        return []
    if "changed" not in told:
        raise RuntimeError(f"incremental-python does not say whether a result holds: {told}")
    changed = [asked[int(question["own"][1])] for question, _, _ in told["changed"]]
    return [(kind, name, _how(then, now)) for kind, name, then, now in changed]


def _code_rows(then: Mapping[str, str], now: Mapping[str, str]) -> Iterable[_Row]:
    return _rows("code", then, now, lambda value, _other: _text(value))


def _code_changes(told: _Told, then: Mapping[str, str], now: Mapping[str, str]) -> list[CodeChange]:
    return [
        CodeChange(key=name, old_hash=then.get(name), new_hash=now.get(name), change_type=how)
        for kind, name, how in told
        if kind == "code"
    ]


def _param_rows(then: Mapping[str, Any], now: Mapping[str, Any]) -> Iterable[_Row]:
    return _rows("param", then, now, lambda value, _other: _text(value))


def _param_changes(
    told: _Told, then: Mapping[str, Any], now: Mapping[str, Any]
) -> list[ParamChange]:
    return [
        ParamChange(key=name, old_value=then.get(name), new_value=now.get(name), change_type=how)
        for kind, name, how in told
        if kind == "param"
    ]


def _input_rows(
    then: Mapping[ArtifactIdentity, HashInfo], now: Mapping[ArtifactIdentity, HashInfo]
) -> Iterable[_Row]:
    return _rows("input", _by_key(then), _by_key(now), _input)


def _input_changes(
    told: _Told,
    then: Mapping[ArtifactIdentity, HashInfo],
    now: Mapping[ArtifactIdentity, HashInfo],
) -> list[DepChange]:
    by_key = {types.identity_key(one): one for one in (*then, *now)}
    return [
        DepChange(
            identity=by_key[name],
            old_hash=_hash_of(then, by_key[name]),
            new_hash=_hash_of(now, by_key[name]),
            change_type=how,
        )
        for kind, name, how in told
        if kind == "input"
    ]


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


def _digest(code: Mapping[str, str], *rest: object) -> str | None:
    """One for all that a stage is made of. None where ``_text`` is, where JSON does not know a value
    (whether that is compared at all, the rows say), and where a name or a value of ``code`` holds
    the separator, so that two could look the same. ``code`` has most of the entries, and to join
    them takes half the time that JSON does."""
    try:
        names, text = sorted(code), _text(rest)
    except TypeError:
        return None
    entries = "\0".join([*names, *map(code.__getitem__, names), ""])
    if text is None or entries.count("\0") != 2 * len(names):
        return None
    return xxhash.xxh3_128_hexdigest(f"{entries}{text}".encode(errors="surrogatepass"))


def _by_key(hashes: Mapping[ArtifactIdentity, HashInfo]) -> dict[str, HashInfo]:
    return {types.identity_key(one): info for one, info in hashes.items()}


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
