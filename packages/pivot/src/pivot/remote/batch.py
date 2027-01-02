"""Batch orchestration shared by every remote backend.

A backend supplies its client context and its per-object operations; these functions own the
rules that must not differ between backends: which existence strategy a batch uses, which keys
are cache objects, and that a failed transfer is a ``TransferResult`` rather than an exception.

It also holds the question every push and every row read asks of a remote, which of a set of
objects it lacks (``unavailable``, and ``absent`` for a push: the plain object transfer and a
run-cache row push alike), and the one a prediction's row read adds: which of the others a
download cannot read now.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
from collections import defaultdict
from typing import TYPE_CHECKING, NamedTuple

from pivot import exceptions, metrics
from pivot.remote import keys
from pivot.types import TransferResult

if TYPE_CHECKING:
    from collections.abc import (
        AsyncGenerator,
        AsyncIterator,
        Awaitable,
        Callable,
        Collection,
        Mapping,
        Sequence,
    )
    from contextlib import AbstractAsyncContextManager
    from pathlib import Path

    from pivot.remote import protocol

DEFAULT_CONCURRENCY = 20
# Threshold for listing by 2-char prefix instead of one existence request per hash in
# bulk_exists. Per-hash requests are O(n) but lower latency; listing is O(prefixes) requests
# (at most 256 for 2-char hex), each returning up to 1000 keys. At 50 hashes, listing wins
# unless the hashes are spread across 50+ prefixes (unlikely).
BULK_EXISTS_LIST_THRESHOLD = 50


class OneClient[C]:
    """The one client of every request in a block (``RemoteStorage.one_client``), which ``new``
    opens with the first of them. A backend's single requests open a client each, which for many of
    them costs more than the requests."""

    def __init__(self, new: Callable[[], AbstractAsyncContextManager[C]]) -> None:
        self._new: Callable[[], AbstractAsyncContextManager[C]] = new
        self._opening: asyncio.Lock = asyncio.Lock()
        self._opened: contextlib.AsyncExitStack[bool | None] = contextlib.AsyncExitStack()
        self._client: C | None = None

    async def get(self) -> C:
        """The client. Where it cannot open, the next request tries again."""
        async with self._opening:
            if self._client is None:
                self._client = await self._opened.enter_async_context(self._new())
            return self._client

    async def close(self) -> None:
        await self._opened.aclose()


class Unreadable(NamedTuple):
    """A cache object the remote holds whose bytes a download cannot read now, and why."""

    why: str


type Held = bool | Unreadable
"""What the remote says of one cache object asked whether a download can read it
(``bulk_readable``): True for one it holds and serves, False for one it lacks, ``Unreadable`` for
one it holds and serves no download of now."""


class Unavailable(NamedTuple):
    """The objects of a batch a download cannot take from the remote now (``unavailable``): each
    the remote lacks, and each it holds whose bytes a download cannot read now, with why, both in
    the batch's order."""

    absent: list[str]
    unreadable: dict[str, str]


async def cache_hashes(names: AsyncGenerator[str], prefix: str) -> AsyncGenerator[str]:
    """The cache hashes among object ``names`` under the remote's ``prefix``; others are skipped."""
    async with contextlib.aclosing(names):
        async for name in names:
            hash_ = keys.key_to_hash(prefix, name)
            if hash_ is not None:
                yield hash_


async def collect_hashes(hashes: AsyncIterator[str], metric: str) -> set[str]:
    """Every hash ``hashes`` yields, timed as ``metric``."""
    _t = metrics.start()
    collected = set[str]()
    async for hash_ in hashes:
        collected.add(hash_)
    metrics.end(metric, _t)
    return collected


async def unavailable(
    remote: protocol.RowSource, hashes: list[str], jobs: int, *, readable: bool = False
) -> Unavailable | exceptions.RemoteError:
    """Which of ``hashes`` the remote itself says it lacks, ``jobs`` requests at once (the
    ``remote:`` index is never read), or the error of the request. With ``readable`` it is asked
    whether a download can read each (``bulk_readable``) and also names each it holds that a
    download cannot read now; without, whether it holds each (``bulk_exists``), and names none."""
    if not hashes:
        return Unavailable([], {})
    try:
        held: Mapping[str, Held] = (
            await remote.bulk_readable(hashes, concurrency=jobs)
            if readable
            else await remote.bulk_exists(hashes, concurrency=jobs)
        )
    except exceptions.RemoteError as e:
        return e
    found = Unavailable([], {})
    for content_hash in hashes:
        # A hash the answer leaves out counts as absent
        answer = held.get(content_hash, False)
        if isinstance(answer, Unreadable):
            found.unreadable[content_hash] = answer.why
        elif not answer:
            found.absent.append(content_hash)
    return found


async def absent(
    remote: protocol.RemoteStorage, hashes: list[str], jobs: int
) -> list[str] | exceptions.RemoteError:
    """Which of ``hashes`` the remote itself says it lacks (``unavailable``, ``jobs`` requests at
    once; the ``remote:`` index is never read), or the error of the request: an object it holds
    counts whether or not a download can read it now."""
    found = await unavailable(remote, hashes, jobs)
    return found if isinstance(found, exceptions.RemoteError) else found.absent


async def _batch[C, T](
    hashes: Collection[str],
    empty: T,
    *,
    open_client: Callable[[], AbstractAsyncContextManager[C]],
    run: Callable[[C], Awaitable[T]],
    metric: str,
) -> T:
    """What ``run`` gives on one client of ``open_client`` for a batch of the objects ``hashes``,
    timed as ``metric``; ``empty`` for no hashes, with no client opened.

    Raises:
        RemoteError: A hash is not a valid cache hash (before any client is opened).
        Exception: Whatever ``open_client`` raises, unchanged, before any request.
    """
    _t = metrics.start()
    try:
        if not hashes:
            return empty
        for h in hashes:
            keys.validate_hash(h)
        # One client for every request in the batch reuses its connection pool
        async with open_client() as client:
            return await run(client)
    finally:
        metrics.end(metric, _t)


async def _each[C, I, T](
    client: C, items: Sequence[I], concurrency: int, one: Callable[[C, I], Awaitable[T]]
) -> list[T | Exception]:
    """What ``one`` gives for each of ``items`` on ``client``, at most ``concurrency`` at once,
    in their order: its value, or the exception it raised, so one item's failure never stops the
    others."""
    semaphore = asyncio.Semaphore(concurrency)

    async def run(item: I) -> T | Exception:
        async with semaphore:
            try:
                return await one(client, item)
            except Exception as e:
                return e

    return await asyncio.gather(*[run(item) for item in items])


def _failed_request(
    error: Exception, label: str, operation: str
) -> exceptions.RemoteConnectionError:
    """The error of one request about the remote's objects that raised ``error``: a
    ``RemoteConnectionError`` whose message starts with ``label`` (the backend's name) and
    ``operation``, caused by ``error``; a ``RemoteUnreachableError`` where ``error`` is one, so
    the caller stops asking a remote no connection could be made to (``run_cache.unreachable``)."""
    unreachable = isinstance(error, exceptions.RemoteUnreachableError)
    kind = exceptions.RemoteUnreachableError if unreachable else exceptions.RemoteConnectionError
    failed = kind(f"{label} {operation} failed: {error}")
    failed.__cause__ = error
    return failed


def _answer[T](result: T | Exception, label: str, operation: str) -> T:
    """``result``, one request's answer to a question about the remote's objects; a request that
    raised raises ``_failed_request``'s error, whatever it raised."""
    if isinstance(result, Exception):
        raise _failed_request(result, label, operation)
    return result


def _failed(hash_: str, error: Exception) -> TransferResult:
    """The result of a request for the object ``hash_`` that raised ``error``, a transfer's, a
    read's or a size read's: a ``RemoteUnreachableError`` (no connection to the remote could be
    made) keeps its message and sets ``connection_failed``; any other error is worded by
    ``exceptions.describe_error``."""
    if isinstance(error, exceptions.RemoteUnreachableError):
        return TransferResult(hash=hash_, success=False, error=str(error), connection_failed=True)
    return TransferResult(hash=hash_, success=False, error=exceptions.describe_error(error))


def _settled[T](
    hashes: Sequence[str], done: Sequence[T | Exception]
) -> tuple[list[TransferResult], dict[str, T]]:
    """What one request for each object of ``hashes`` gave, ``done`` holding its value or what it
    raised, in their order: each request's result, a failed one as ``_failed`` reports it, so one
    object's failure never hides another's answer; and each value given, by hash."""
    results = list[TransferResult]()
    given = dict[str, T]()
    for hash_, result in zip(hashes, done, strict=True):
        if isinstance(result, Exception):
            results.append(_failed(hash_, result))
        else:
            results.append(TransferResult(hash=hash_, success=True))
            given[hash_] = result
    return results, given


async def bulk_exists[C](
    hashes: list[str],
    concurrency: int,
    *,
    open_client: Callable[[], AbstractAsyncContextManager[C]],
    exists_one: Callable[[C, str], Awaitable[bool]],
    list_names: Callable[[C, str], AsyncGenerator[str]],
    prefix: str,
    label: str,
    metric: str,
) -> dict[str, bool]:
    """Check which ``hashes`` exist on a remote whose cache objects live under ``prefix``, on one
    client (``_batch``).

    Below BULK_EXISTS_LIST_THRESHOLD hashes, asks ``exists_one`` for each in parallel; from the
    threshold up, lists each 2-char key prefix with ``list_names`` instead. A failed request
    raises ``RemoteConnectionError`` naming ``label`` (``_answer``), whatever it raised.
    """
    return await _bulk(
        hashes,
        concurrency,
        False,
        open_client=open_client,
        one=exists_one,
        listed=lambda client, key_prefix: _present(list_names(client, key_prefix)),
        listed_one=exists_one,
        prefix=prefix,
        label=label,
        metric=metric,
    )


async def bulk_readable[C](
    hashes: list[str],
    concurrency: int,
    *,
    open_client: Callable[[], AbstractAsyncContextManager[C]],
    readable_one: Callable[[C, str], Awaitable[Held]],
    list_readable: Callable[[C, str], AsyncGenerator[tuple[str, Held | None]]],
    prefix: str,
    label: str,
    metric: str,
) -> dict[str, Held]:
    """S3's ``bulk_readable`` (``storage.S3Remote``): ``bulk_exists``'s check, by the same
    strategy and failing as it fails, where each answer also says whether a download can read the
    object (``Held``): ``readable_one`` answers for one hash, ``list_readable`` for each key under
    a key prefix, None for an object only ``readable_one`` can answer for, which is then asked of
    it. That question is the prediction's alone: ``bulk_exists``' listing counts every key it
    holds, and a run downloads each object on its own, so one such object's failed answer is that
    object's (``_listed_readable``). A backend whose every stored object a download reads answers
    ``bulk_exists``'s answer."""
    return await _bulk(
        hashes,
        concurrency,
        False,
        open_client=open_client,
        one=readable_one,
        listed=list_readable,
        listed_one=functools.partial(_listed_readable, readable_one),
        prefix=prefix,
        label=label,
        metric=metric,
    )


async def _listed_readable[C](
    readable_one: Callable[[C, str], Awaitable[Held]], client: C, hash_: str
) -> Held:
    """``readable_one``'s answer for the object ``hash_``, which a listing holds; a failure other
    than an unreachable remote is that object's: a download cannot read it now, with the failure
    as why, as the run's download of it fails alone."""
    try:
        return await readable_one(client, hash_)
    except exceptions.RemoteUnreachableError:
        raise
    except exceptions.RemoteError as error:
        return Unreadable(exceptions.describe_error(error))


async def _present(names: AsyncGenerator[str]) -> AsyncGenerator[tuple[str, bool]]:
    """Each of the object ``names`` a listing gives, as one the remote holds and serves
    (``Held``); closing this closes that listing."""
    async with contextlib.aclosing(names):
        async for name in names:
            yield name, True


async def _bulk[C, A](
    hashes: list[str],
    concurrency: int,
    missing: A,
    *,
    open_client: Callable[[], AbstractAsyncContextManager[C]],
    one: Callable[[C, str], Awaitable[A]],
    listed: Callable[[C, str], AsyncGenerator[tuple[str, A | None]]],
    listed_one: Callable[[C, str], Awaitable[A]],
    prefix: str,
    label: str,
    metric: str,
) -> dict[str, A]:
    """The answer for each of ``hashes`` on a remote whose cache objects live under ``prefix``,
    on one client (``_batch``): below BULK_EXISTS_LIST_THRESHOLD hashes, ``one``'s for each,
    asked in parallel; from the threshold up, ``listed``'s for its key, each 2-char key prefix
    listed once (``_exists_via_list``), ``missing`` for a key no listing holds, and
    ``listed_one``'s for a listed key whose listed answer is None."""

    async def run(client: C) -> dict[str, A]:
        if len(hashes) >= BULK_EXISTS_LIST_THRESHOLD:
            return await _exists_via_list(
                client, hashes, concurrency, listed, listed_one, missing, prefix, label
            )
        found = await _each(client, hashes, concurrency, one)
        return {
            hash_: _answer(result, label, "bulk_exists")
            for hash_, result in zip(hashes, found, strict=True)
        }

    return await _batch(hashes, dict[str, A](), open_client=open_client, run=run, metric=metric)


async def _exists_via_list[C, A](
    client: C,
    hashes: list[str],
    concurrency: int,
    listed: Callable[[C, str], AsyncGenerator[tuple[str, A | None]]],
    listed_one: Callable[[C, str], Awaitable[A]],
    missing: A,
    prefix: str,
    label: str,
) -> dict[str, A]:
    """List each 2-char key prefix once: P requests for N hashes spread over P prefixes. Each
    hash gets ``listed``'s answer for its key, ``missing`` where no listing holds the key, and
    ``listed_one``'s where the listing holds it and answers None, asked once the listings are
    read, in ``hashes``' order; a request that raises fails the batch, as below the threshold."""
    by_prefix = defaultdict[str, set[str]](set)
    for h in hashes:
        by_prefix[h[:2]].add(h)

    async def list_prefix(client: C, item: tuple[str, set[str]]) -> dict[str, A | None]:
        hash_prefix, wanted = item
        found = dict[str, A | None]()
        objects = listed(client, f"{prefix}files/{hash_prefix}/")
        async with contextlib.aclosing(objects):
            async for name, answer in objects:
                hash_ = keys.key_to_hash(prefix, name)
                if hash_ is not None and hash_ in wanted:
                    found[hash_] = answer
                    if len(found) == len(wanted):  # Everything wanted is listed: stop listing
                        break
        return {h: found.get(h, missing) for h in wanted}

    listed_answers = dict[str, A | None]()
    for result in await _each(client, list(by_prefix.items()), concurrency, list_prefix):
        listed_answers.update(_answer(result, label, "bulk_exists LIST"))
    output = {h: answer for h, answer in listed_answers.items() if answer is not None}
    unanswered = [h for h in dict.fromkeys(hashes) if listed_answers[h] is None]
    asked = await _each(client, unanswered, concurrency, listed_one)
    for hash_, result in zip(unanswered, asked, strict=True):
        output[hash_] = _answer(result, label, "bulk_exists")
    return output


async def object_sizes[C](
    hashes: list[str],
    concurrency: int,
    *,
    open_client: Callable[[], AbstractAsyncContextManager[C]],
    size_one: Callable[[C, str], Awaitable[int | None]],
    metric: str,
) -> tuple[list[TransferResult], dict[str, int | None]]:
    """The size in bytes of each object of ``hashes`` on a remote, asked of ``size_one`` for each
    in parallel, ``concurrency`` at once, on one client (``_batch``, which raises a failure met
    before any request): each request's result, a failed one as a failed transfer's
    (``_settled``), so one object's failure leaves the others' sizes; and, by hash, the size of
    each object whose request succeeded, None for one the remote lacks."""

    async def run(client: C) -> tuple[list[TransferResult], dict[str, int | None]]:
        sizes = await _each(client, hashes, concurrency, size_one)
        return _settled(hashes, sizes)

    return await _batch(
        hashes,
        (list[TransferResult](), dict[str, int | None]()),
        open_client=open_client,
        run=run,
        metric=metric,
    )


async def transfer_batch[C, S: Path | bytes](
    items: list[tuple[str, S]],
    concurrency: int,
    callback: Callable[[int, int, str], None] | None,
    *,
    open_client: Callable[[], AbstractAsyncContextManager[C]],
    transfer_one: Callable[[C, str, S], Awaitable[None]],
    metric: str,
) -> list[TransferResult]:
    """Run ``transfer_one`` for every ``(hash, source)`` in parallel on one client (``_batch``):
    ``source`` is a local file's path, or an upload's bytes held in memory.

    A transfer that raises becomes its ``_failed`` result, so one failed file never stops the
    rest. ``callback(completed, total, name)`` runs after each success, with the transfer's
    name (``keys.transfer_name``).
    """
    completed = 0

    async def transfer(client: C, item: tuple[str, S]) -> None:
        nonlocal completed
        hash_, source = item
        await transfer_one(client, hash_, source)
        completed += 1
        if callback:
            callback(completed, len(items), keys.transfer_name(hash_, source))

    async def run(client: C) -> list[TransferResult]:
        done = await _each(client, items, concurrency, transfer)
        return [
            _failed(hash_, result)
            if isinstance(result, Exception)
            else TransferResult(hash=hash_, success=True)
            for (hash_, _), result in zip(items, done, strict=True)
        ]

    return await _batch(
        [hash_ for hash_, _ in items],
        list[TransferResult](),
        open_client=open_client,
        run=run,
        metric=metric,
    )


async def read_batch[C, T](
    readings: Mapping[str, keys.Reading[T]],
    concurrency: int,
    *,
    open_client: Callable[[], AbstractAsyncContextManager[C]],
    read_one: Callable[[C, str, keys.Reading[T]], Awaitable[T]],
    metric: str,
) -> tuple[list[TransferResult], dict[str, T]]:
    """Run ``read_one`` for every object of ``readings`` in parallel on one client (``_batch``),
    each object's bytes read into memory and given to its reading: each read's result, a failed
    one as ``transfer_batch`` reports it, and what each read that succeeded gave, by hash
    (``_settled``)."""
    hashes = list(readings)

    async def run(client: C) -> tuple[list[TransferResult], dict[str, T]]:
        done = await _each(
            client, hashes, concurrency, lambda c, hash_: read_one(c, hash_, readings[hash_])
        )
        return _settled(hashes, done)

    return await _batch(
        hashes,
        (list[TransferResult](), dict[str, T]()),
        open_client=open_client,
        run=run,
        metric=metric,
    )
