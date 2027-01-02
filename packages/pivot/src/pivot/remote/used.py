# What the runs that made a result used without declaring it (``types.UndeclaredUse``), on a remote
# beside the run-cache rows: one object for each result, at ``<prefix>ac/<stage name>/<result
# key>.json``, with the newest records of that result. A push adds the records of the cache to those
# that are there (``push``), and who gets the result from the remote gets them with it (``fetch``),
# with ``core.watch_undeclared`` on. A result's key (``used_records.result_key``) is no run key, so no
# read of a row finds one.

from __future__ import annotations

import asyncio
import functools
from typing import TYPE_CHECKING, Final, NamedTuple

from pivot import exceptions, registry, run_history, skip, types
from pivot.remote import keys
from pivot.storage import lock, used_records

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Awaitable, Callable, Iterable, Mapping

    from pivot.registry import RegistryStageInfo
    from pivot.remote import protocol

# Each failed attempt means that another writer's succeeded
_WRITE_ATTEMPTS: Final = 10


class Recorded(NamedTuple):
    """The result that a stage's lock records."""

    stage_name: str
    result: str  # ``used_records.result_key``


def recorded(
    stage_names: Iterable[str],
    all_stages: Mapping[str, RegistryStageInfo],
    state_dir: pathlib.Path,
    object_root: pathlib.Path,
) -> list[Recorded]:
    """The result that the lock of each of ``stage_names`` records: none of a stage without a lock,
    with one that cannot be read, or with one that lacks the hash of a dependency, which cannot be
    up to date."""
    found = list[Recorded]()
    for name in stage_names:
        info = all_stages[name]
        stages_dir = lock.get_stages_dir(registry.get_stage_state_dir(info, state_dir))
        try:
            lock_data = lock.StageLock(name, stages_dir).read(cache_dir=object_root, foresee=None)
        except OSError:
            continue
        if lock_data is None:
            continue
        deps = list(info["deps"].values())
        if any(ref.identity not in lock_data["dep_hashes"] for ref in deps):
            continue
        found.append(Recorded(name, result_of(lock_data, deps, info["outs"])))
    return found


def result_of(
    lock_data: types.LockData, deps: list[types.ArtifactRef], outs: list[types.ArtifactRef]
) -> str:
    """The key of the result that ``lock_data`` records, of a stage that declares ``deps``, the
    hash of each of which it has, and ``outs``."""
    run_key = run_history.stage_run_key(
        skip.strip_rerun_marks(lock_data["code_manifest"]),
        lock_data["params"],
        deps,
        lock_data["dep_hashes"],
        outs,
    )
    return used_records.lock_key(run_history.local_run_cache_key(run_key), lock_data)


async def fetch(
    remote: protocol.RowSource, stage_name: str, result: str
) -> list[types.UndeclaredUse]:
    """The records of ``result`` on ``remote``. A failed request raises ``RemoteError``."""
    body = await remote.get_run_cache_body(stage_name, result)
    return [] if body is None else used_records.from_bytes(body, result)


async def push(
    remote: protocol.RemoteStorage, stage_name: str, uses: list[types.UndeclaredUse]
) -> None:
    """Add ``uses``, records of one result, to those on ``remote``. A failed request raises
    ``RemoteError``, as does an object that another writer replaces before each attempt, and a
    record that no reader would take (``_body``)."""
    if not uses:
        return
    result = uses[0]["result"]
    for _ in range(_WRITE_ATTEMPTS):
        there = await remote.get_run_cache_entry(stage_name, result)
        if there is None:
            body = _body(uses)
            if await remote.put_run_cache_entry(stage_name, result, body):
                return
            continue
        known = used_records.from_bytes(there.body, result)
        body = _body([*known, *uses])
        if body == there.body or await remote.replace_run_cache_entry(
            stage_name, result, body, there.version
        ):
            return
    raise exceptions.RemoteError(
        f"another writer replaced it before each of {_WRITE_ATTEMPTS} attempts to write it"
    )


def _body(uses: list[types.UndeclaredUse]) -> bytes:
    """The object with the newest of ``uses``, without the oldest ones that would make it larger
    than a read of it takes (``keys.MAX_ROW_BYTES``)."""
    newest = used_records.newest(uses)
    while len(body := used_records.to_bytes(newest)) > keys.MAX_ROW_BYTES:
        if len(newest) == 1:
            raise exceptions.RemoteError(
                f"its record has {len(body)} bytes, and a remote's may have {keys.MAX_ROW_BYTES}"
            )
        newest.pop()
    return body


async def push_all(
    remote: protocol.RemoteStorage, results: list[Recorded], object_root: pathlib.Path, jobs: int
) -> list[str]:
    """Push the records that the cache has of each of ``results``, ``jobs`` at once. Returns why
    each that failed did."""
    push_one = functools.partial(push_kept, remote, object_root=object_root)
    return await _each(remote, results, push_one, jobs, "push")


async def push_kept(
    remote: protocol.RemoteStorage, stage_name: str, result: str, object_root: pathlib.Path
) -> None:
    """``push`` the records that the cache has of ``result``. An ``OSError`` says that one of them
    cannot be read."""
    uses = await asyncio.to_thread(used_records.read, object_root, result)
    await push(remote, stage_name, uses)


async def pull_all(
    remote: protocol.RemoteStorage, results: list[Recorded], object_root: pathlib.Path, jobs: int
) -> list[str]:
    """Bring the records that ``remote`` has of each of ``results`` into the cache, ``jobs`` at
    once. Returns why each that failed did."""
    pull_one = functools.partial(_pull, remote, object_root=object_root)
    return await _each(remote, results, pull_one, jobs, "fetch")


async def _pull(
    remote: protocol.RemoteStorage, stage_name: str, result: str, object_root: pathlib.Path
) -> None:
    uses = await fetch(remote, stage_name, result)
    await asyncio.to_thread(used_records.add, object_root, uses)


async def _each(
    remote: protocol.RemoteStorage,
    results: list[Recorded],
    work: Callable[[str, str], Awaitable[None]],
    jobs: int,
    verb: str,
) -> list[str]:
    """Do ``work``, which is to ``verb`` a result's records, for each of ``results``, all through
    one client of ``remote``."""
    limiter = asyncio.Semaphore(jobs)
    async with remote.one_client():
        failures = await asyncio.gather(*(_failure(limiter, work, verb, one) for one in results))
    return [failure for failure in failures if failure is not None]


async def _failure(
    limiter: asyncio.Semaphore,
    work: Callable[[str, str], Awaitable[None]],
    verb: str,
    one: Recorded,
) -> str | None:
    """Why ``work`` failed for ``one``; None where it did not."""
    async with limiter:
        try:
            await work(one.stage_name, one.result)
        except (exceptions.RemoteError, OSError) as error:
            why = exceptions.describe_error(error)
            return f"Cannot {verb} what the run of {one.stage_name} used: {why}"
    return None
