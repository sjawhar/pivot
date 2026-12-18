"""Batch orchestration shared by every remote backend.

A backend supplies its client context and its per-object operations; these functions own the
rules that must not differ between backends: which existence strategy a batch uses, which keys
are cache objects, and that a failed transfer is a ``TransferResult`` rather than an exception.

It also holds the one question every push asks of a remote, which of a set of objects it lacks
(``absent``), for the plain object transfer and for a run-cache row push alike.
"""

from __future__ import annotations

import asyncio
import contextlib
import pathlib
from collections import defaultdict
from typing import TYPE_CHECKING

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

    from pivot.remote import protocol

DEFAULT_CONCURRENCY = 20
# Threshold for listing by 2-char prefix instead of one existence request per hash in
# bulk_exists. Per-hash requests are O(n) but lower latency; listing is O(prefixes) requests
# (at most 256 for 2-char hex), each returning up to 1000 keys. At 50 hashes, listing wins
# unless the hashes are spread across 50+ prefixes (unlikely).
BULK_EXISTS_LIST_THRESHOLD = 50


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


async def absent(
    remote: protocol.RemoteStorage, hashes: list[str], jobs: int
) -> list[str] | exceptions.RemoteError:
    """Which of ``hashes`` the remote itself says it lacks (``bulk_exists``, ``jobs`` requests
    at once; the ``remote:`` index is never read), or the error of the request."""
    if not hashes:
        return []
    try:
        held = await remote.bulk_exists(hashes, concurrency=jobs)
    except exceptions.RemoteError as e:
        return e
    # A hash the answer leaves out counts as absent
    return [content_hash for content_hash in hashes if not held.get(content_hash, False)]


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


def _answer[T](result: T | Exception, label: str, operation: str, *, as_is: bool) -> T:
    """``result``, one request's answer to a question about the remote's objects. A request
    that raised raises ``RemoteConnectionError``, its message starting with ``label`` (the
    backend's name) and ``operation``; with ``as_is``, one that raised a ``RemoteError`` raises
    it as it is, since its kind (``RemoteUnreachableError``, ``RemoteAccessDeniedError``) is what
    a caller acts on."""
    if as_is and isinstance(result, exceptions.RemoteError):
        raise result
    if isinstance(result, Exception):
        raise exceptions.RemoteConnectionError(f"{label} {operation} failed: {result}") from result
    return result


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

    async def run(client: C) -> dict[str, bool]:
        if len(hashes) >= BULK_EXISTS_LIST_THRESHOLD:
            return await _exists_via_list(client, hashes, concurrency, list_names, prefix, label)
        found = await _each(client, hashes, concurrency, exists_one)
        return {
            hash_: _answer(result, label, "bulk_exists", as_is=False)
            for hash_, result in zip(hashes, found, strict=True)
        }

    return await _batch(hashes, dict[str, bool](), open_client=open_client, run=run, metric=metric)


async def _exists_via_list[C](
    client: C,
    hashes: list[str],
    concurrency: int,
    list_names: Callable[[C, str], AsyncGenerator[str]],
    prefix: str,
    label: str,
) -> dict[str, bool]:
    """List each 2-char key prefix once: P requests for N hashes spread over P prefixes."""
    by_prefix = defaultdict[str, set[str]](set)
    for h in hashes:
        by_prefix[h[:2]].add(h)

    async def list_prefix(client: C, item: tuple[str, set[str]]) -> dict[str, bool]:
        hash_prefix, wanted = item
        found = set[str]()
        names = list_names(client, f"{prefix}files/{hash_prefix}/")
        async with contextlib.aclosing(cache_hashes(names, prefix)) as listed:
            async for hash_ in listed:
                if hash_ in wanted:
                    found.add(hash_)
                    if found == wanted:  # Everything wanted is present: stop listing
                        break
        return {h: h in found for h in wanted}

    output = dict[str, bool]()
    for result in await _each(client, list(by_prefix.items()), concurrency, list_prefix):
        output.update(_answer(result, label, "bulk_exists LIST", as_is=False))
    return output


async def object_sizes[C](
    hashes: list[str],
    concurrency: int,
    *,
    open_client: Callable[[], AbstractAsyncContextManager[C]],
    size_one: Callable[[C, str], Awaitable[int | None]],
    label: str,
    metric: str,
) -> dict[str, int | None]:
    """The size in bytes of each object of ``hashes`` on a remote, None for one it lacks: asks
    ``size_one`` for each in parallel, ``concurrency`` at once, on one client (``_batch``). A
    failed request raises as ``_answer`` says, a ``RemoteError`` as it is."""

    async def run(client: C) -> dict[str, int | None]:
        sizes = await _each(client, hashes, concurrency, size_one)
        return {
            hash_: _answer(result, label, "object_sizes", as_is=True)
            for hash_, result in zip(hashes, sizes, strict=True)
        }

    return await _batch(
        hashes, dict[str, int | None](), open_client=open_client, run=run, metric=metric
    )


def _failed(hash_: str, error: Exception) -> TransferResult:
    """The result of a transfer of ``hash_`` that raised ``error``: a ``RemoteUnreachableError``
    (no connection to the remote could be made) keeps its message and sets ``connection_failed``;
    any other error is worded by ``exceptions.describe_error``."""
    if isinstance(error, exceptions.RemoteUnreachableError):
        return TransferResult(hash=hash_, success=False, error=str(error), connection_failed=True)
    return TransferResult(hash=hash_, success=False, error=exceptions.describe_error(error))


async def transfer_batch[C, S](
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
    rest. ``callback(completed, total, name)`` runs after each success, ``name`` the file's
    name, or the hash of bytes.
    """
    completed = 0

    async def transfer(client: C, item: tuple[str, S]) -> None:
        nonlocal completed
        hash_, source = item
        await transfer_one(client, hash_, source)
        completed += 1
        if callback:
            callback(
                completed, len(items), source.name if isinstance(source, pathlib.Path) else hash_
            )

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
    one as ``transfer_batch`` reports it (``_failed``), and what each read that succeeded gave,
    by hash."""
    hashes = list(readings)

    async def run(client: C) -> tuple[list[TransferResult], dict[str, T]]:
        done = await _each(
            client, hashes, concurrency, lambda c, hash_: read_one(c, hash_, readings[hash_])
        )
        results = list[TransferResult]()
        read = dict[str, T]()
        for hash_, result in zip(hashes, done, strict=True):
            if isinstance(result, Exception):
                results.append(_failed(hash_, result))
            else:
                results.append(TransferResult(hash=hash_, success=True))
                read[hash_] = result
        return results, read

    return await _batch(
        hashes,
        (list[TransferResult](), dict[str, T]()),
        open_client=open_client,
        run=run,
        metric=metric,
    )
