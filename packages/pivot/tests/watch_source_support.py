from __future__ import annotations

import asyncio
import collections.abc
import dataclasses
import threading
from typing import TYPE_CHECKING, final, override

import anyio
import anyio.to_thread
import watchfiles

from pivot.engine import sources, types

if TYPE_CHECKING:
    import pathlib

    from anyio.streams.memory import MemoryObjectReceiveStream, MemoryObjectSendStream


@dataclasses.dataclass
class WatchCall:
    paths: tuple[pathlib.Path, ...]
    stop_event: threading.Event
    entered: threading.Event = dataclasses.field(default_factory=threading.Event)
    stop_observed: threading.Event = dataclasses.field(default_factory=threading.Event)
    release: threading.Event = dataclasses.field(default_factory=threading.Event)
    closed: threading.Event = dataclasses.field(default_factory=threading.Event)


@final
class WatchScript:
    batch: bool
    error: BaseException | None
    open_error: bool
    calls: list[WatchCall]
    released: threading.Event
    entered: threading.Event
    generators: list[collections.abc.AsyncGenerator[set[tuple[watchfiles.Change, str]]]]
    changed: threading.Condition

    def __init__(
        self, *, batch: bool = False, error: BaseException | None = None, open_error: bool = False
    ) -> None:
        self.batch = batch
        self.error = error
        self.open_error = open_error
        self.calls = list[WatchCall]()
        self.released = threading.Event()
        self.entered = threading.Event()
        # Kept referenced, so only an explicit close, never the async-generator finalizer, can
        # close a scripted watch.
        self.generators = list[collections.abc.AsyncGenerator[set[tuple[watchfiles.Change, str]]]]()
        self.changed = threading.Condition()

    def awatch(
        self, *paths: pathlib.Path, debounce: int, stop_event: threading.Event
    ) -> collections.abc.AsyncGenerator[set[tuple[watchfiles.Change, str]]]:
        _ = debounce
        call = WatchCall(paths, stop_event)
        if self.released.is_set():
            call.release.set()
            call.stop_event.set()
        with self.changed:
            self.calls.append(call)
            self.changed.notify_all()
        generator = self._watch(call)
        self.generators.append(generator)
        return generator

    async def _watch(
        self, call: WatchCall
    ) -> collections.abc.AsyncGenerator[set[tuple[watchfiles.Change, str]]]:
        call.entered.set()
        self.entered.set()
        try:
            if self.open_error:
                assert self.error is not None
                raise self.error
            if self.batch:
                yield {(watchfiles.Change.modified, "/project/input.txt")}
            await anyio.to_thread.run_sync(call.stop_event.wait)
            call.stop_observed.set()
            with anyio.CancelScope(shield=True):
                await anyio.to_thread.run_sync(call.release.wait)
            if self.error is not None:
                raise self.error
        finally:
            call.closed.set()

    def wait_for_call(self, index: int = 0) -> WatchCall:
        with self.changed:
            assert self.changed.wait_for(lambda: len(self.calls) > index, timeout=5), (
                f"watcher {index} did not start; got {len(self.calls)} calls"
            )
            call = self.calls[index]
        assert call.entered.wait(5), "the scripted watcher was never entered"
        return call

    def release_all(self) -> None:
        self.released.set()
        with self.changed:
            calls = tuple(self.calls)
        for call in calls:
            call.release.set()
            call.stop_event.set()


@final
class RecordedSource(sources.FilesystemSource):
    """Observe the real public cleanup call without replacing its synchronization."""

    stop_entered: threading.Event
    stop_returned: threading.Event

    def __init__(self, *, watch_paths: list[pathlib.Path]) -> None:
        super().__init__(watch_paths=watch_paths)
        self.stop_entered = threading.Event()
        self.stop_returned = threading.Event()

    @override
    def stop_and_wait(self) -> None:
        self.stop_entered.set()
        super().stop_and_wait()
        self.stop_returned.set()


@final
class SourceRun:
    """Keep the source's loop alive after run returns, as a live engine can do."""

    source: sources.FilesystemSource
    send: MemoryObjectSendStream[types.InputEvent]
    receive: MemoryObjectReceiveStream[types.InputEvent]
    ready: threading.Event
    done: threading.Event
    finish: threading.Event
    error: BaseException | None
    cancelled: bool
    loop: asyncio.AbstractEventLoop | None
    scope: anyio.CancelScope | None
    thread: threading.Thread

    def __init__(self, source: sources.FilesystemSource, *, capacity: int = 10) -> None:
        self.source = source
        self.send, self.receive = anyio.create_memory_object_stream[types.InputEvent](capacity)
        self.ready = threading.Event()
        self.done = threading.Event()
        self.finish = threading.Event()
        self.error = None
        self.cancelled = False
        self.loop = None
        self.scope = None
        self.thread = threading.Thread(target=self._thread_main, daemon=True)

    def start(self) -> None:
        self.thread.start()
        assert self.ready.wait(5), "the source loop never became ready"

    def _thread_main(self) -> None:
        anyio.run(self._main)

    async def _main(self) -> None:
        self.loop = asyncio.get_running_loop()
        async with anyio.create_task_group() as group:
            group.start_soon(self._run_source)
            await anyio.wait_all_tasks_blocked()
            self.ready.set()
            await anyio.to_thread.run_sync(self.finish.wait)
            group.cancel_scope.cancel()

    async def _run_source(self) -> None:
        try:
            with anyio.CancelScope() as scope:
                self.scope = scope
                await self.source.run(self.send)
            self.cancelled = scope.cancelled_caught
        except BaseException as error:
            self.error = error
        finally:
            self.done.set()

    def cancel(self) -> None:
        assert self.loop is not None and self.scope is not None
        self.loop.call_soon_threadsafe(self.scope.cancel)

    def close(self, script: WatchScript) -> None:
        # Release every test barrier before joining, including on a red assertion.
        script.release_all()
        if self.thread.ident is not None:
            if self.loop is not None and self.scope is not None:
                self.cancel()
            self.finish.set()
            self.thread.join(timeout=5)
            assert not self.thread.is_alive(), "the test's source thread did not finish"
        self.send.close()
        self.receive.close()


@final
class StopCall:
    source: sources.FilesystemSource
    started: threading.Event
    returned: threading.Event
    error: BaseException | None
    thread: threading.Thread

    def __init__(self, source: sources.FilesystemSource) -> None:
        self.source = source
        self.started = threading.Event()
        self.returned = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self.thread.start()
        assert self.started.wait(5), "the source's owning stop thread never started"

    def _run(self) -> None:
        self.started.set()
        try:
            self.source.stop_and_wait()
        except BaseException as error:
            self.error = error
        finally:
            self.returned.set()

    def result(self) -> None:
        assert self.returned.wait(5), "stop_and_wait did not finish"
        self.thread.join(timeout=5)
        assert not self.thread.is_alive(), "the test's stop thread did not finish"
        assert self.error is None, repr(self.error)


def leaf_errors(error: BaseException | None) -> list[BaseException]:
    if error is None:
        return []
    if isinstance(error, BaseExceptionGroup):
        return [leaf for child in error.exceptions for leaf in leaf_errors(child)]
    return [error]
