"""Tests for event sources."""

from __future__ import annotations

import functools
import queue
from pathlib import Path
from typing import TYPE_CHECKING

import anyio
import pytest
import watchfiles

from pivot.engine import engine, sources, types
from pivot.types import OnError
from tests import helpers, watch_source_support

if TYPE_CHECKING:
    import threading
    from collections.abc import AsyncGenerator, Callable

# =============================================================================
# OneShotSource
# =============================================================================


async def test_async_oneshot_source_emits_run_requested() -> None:
    """OneShotSource emits a single RunRequested event."""
    from pivot.engine.sources import OneShotSource
    from pivot.engine.types import InputEvent

    events_received = list[InputEvent]()
    send, recv = anyio.create_memory_object_stream[InputEvent](10)

    source = OneShotSource(
        stages=["train", "evaluate"],
        force=True,
        reason="cli",
    )

    async with anyio.create_task_group() as tg:
        tg.start_soon(source.run, send)

        # Receive the event
        event = await recv.receive()
        events_received.append(event)

        # Source should exit after one event
        tg.cancel_scope.cancel()

    assert len(events_received) == 1
    assert events_received[0]["type"] == "run_requested"
    assert events_received[0]["stages"] == ["train", "evaluate"]
    assert events_received[0]["force"] is True


def test_async_oneshot_source_conforms_to_protocol() -> None:
    """OneShotSource conforms to EventSource protocol."""
    source = sources.OneShotSource(stages=None, force=False, reason="test")
    # Protocol conformance: has async run(send)
    _source: types.EventSource = source
    assert _source is source


async def _helper_emitted(source: sources.OneShotSource) -> types.InputEvent:
    """The one event ``source`` sends."""
    send, receive = anyio.create_memory_object_stream[types.InputEvent](1)
    with send, receive:
        await source.run(send)
        return receive.receive_nowait()


async def test_one_shot_source_request_carries_no_id_and_no_reply() -> None:
    """A one-shot run (``pivot run``, a watch session's startup run) carries no run id and no
    reply stream, whether built from its options or copied from the session's request
    (``Engine.session_request``): the engine makes its id when it starts the run. The session's
    request leaves its error mode to the session (None), which the engine gives it when it takes
    the request; the one built from its options carries its own."""
    request = types.RunRequested(
        type="run_requested",
        stages=["train"],
        force=False,
        reason="cli",
        single_stage=False,
        parallel=True,
        max_workers=None,
        resource_capacity={},
        no_commit=False,
        on_error=OnError.FAIL,
        cache_dir=None,
        allow_uncached_incremental=False,
        checkout_missing=False,
        remote_run_cache=None,
        push=None,
        run_id=None,
        reply=None,
    )
    session = engine.Engine()

    copied = await _helper_emitted(
        sources.OneShotSource.from_request(
            session.session_request(["train"], force=False, reason="cli")
        )
    )
    built = await _helper_emitted(
        sources.OneShotSource(stages=["train"], force=False, reason="cli")
    )

    session_built = request.copy()
    session_built["on_error"] = None
    assert copied == session_built, (
        "from_request sends the session's request as it is, with no run id, no reply and its"
        + " error mode left to the session"
    )
    assert built == request, "the source sends its options with no run id and no reply"


# =============================================================================
# FilesystemSource
# =============================================================================


async def test_async_filesystem_source_instantiation() -> None:
    """FilesystemSource can be instantiated with watch paths."""
    from pivot.engine.sources import FilesystemSource

    source = FilesystemSource(watch_paths=[Path("/tmp/test")])
    assert hasattr(source, "run")
    assert source.watch_paths == [Path("/tmp/test")]


async def test_async_filesystem_source_set_watch_paths() -> None:
    """FilesystemSource.set_watch_paths() updates watched paths."""
    from pivot.engine.sources import FilesystemSource

    source = FilesystemSource(watch_paths=[Path("/tmp/a")])
    new_paths = [Path("/tmp/b"), Path("/tmp/c")]
    source.set_watch_paths(new_paths)
    assert source.watch_paths == new_paths


async def test_async_filesystem_source_emits_code_changed_for_py_files(
    tmp_path: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """FilesystemSource emits code_or_config_changed for .py files."""
    from pivot.engine.sources import FilesystemSource
    from pivot.engine.types import InputEvent

    watch_file = tmp_path / "module.py"
    watch_file.write_text("# initial")

    events_received = list[InputEvent]()
    send, recv = anyio.create_memory_object_stream[InputEvent](10)

    async def collect_events() -> None:
        async for event in recv:
            events_received.append(event)
            return  # Exit after first event

    async with anyio.create_task_group() as tg:
        source = FilesystemSource(watch_paths=[tmp_path], debounce_ms=100)
        tg.start_soon(source.run, send)
        tg.start_soon(collect_events)

        # Wait for watcher to start
        await anyio.sleep(0.2)

        # Modify Python file, staged outside the watched tmp_path
        helpers.publish_file(watch_file, "# modified", staging=tmp_path_factory.mktemp("staging"))

        # Wait for event
        await anyio.sleep(0.3)

        tg.cancel_scope.cancel()

    # Should have received code_or_config_changed event
    code_events = [e for e in events_received if e["type"] == "code_or_config_changed"]
    assert len(code_events) >= 1, "Should emit code_or_config_changed for .py files"


async def test_async_filesystem_source_stops_promptly_when_cancelled(tmp_path: Path) -> None:
    """Cancelling FilesystemSource.run returns at once, not when watchfiles' 5 s wait times out."""
    import time

    from pivot.engine.sources import FilesystemSource
    from pivot.engine.types import InputEvent

    send, _recv = anyio.create_memory_object_stream[InputEvent](10)
    source = FilesystemSource(watch_paths=[tmp_path], debounce_ms=100)
    start = 0.0
    async with anyio.create_task_group() as tg:
        tg.start_soon(source.run, send)
        await anyio.sleep(0.3)
        start = time.monotonic()
        tg.cancel_scope.cancel()
    assert time.monotonic() - start < 1.0, "the watcher stops when its source is cancelled"


async def test_async_filesystem_source_set_watch_paths_signals_stop_event() -> None:
    """FilesystemSource.set_watch_paths() signals stop event when running."""
    from pivot.engine.sources import FilesystemSource

    source = FilesystemSource(watch_paths=[Path("/tmp/a")])

    # Simulate running state
    source._running = True
    source._stop_event = anyio.Event()

    # set_watch_paths should signal the stop event
    source.set_watch_paths([Path("/tmp/b")])

    assert source._stop_event.is_set(), "stop_event should be set when paths change while running"
    assert source.watch_paths == [Path("/tmp/b")]


async def test_async_filesystem_source_set_watch_paths_no_op_when_not_running() -> None:
    """FilesystemSource.set_watch_paths() doesn't signal stop event when not running."""
    from pivot.engine.sources import FilesystemSource

    source = FilesystemSource(watch_paths=[Path("/tmp/a")])

    # Not running, so stop_event should not be set
    assert source._running is False
    source.set_watch_paths([Path("/tmp/b")])

    # Should just update paths without any stop event issues
    assert source.watch_paths == [Path("/tmp/b")]


async def test_async_filesystem_source_restarts_after_set_watch_paths(tmp_path: Path) -> None:
    """FilesystemSource restarts and watches new paths after set_watch_paths() called."""
    from pivot.engine.sources import FilesystemSource
    from pivot.engine.types import InputEvent

    # Create initial and new directories
    initial_dir = tmp_path / "initial"
    initial_dir.mkdir()
    new_dir = tmp_path / "new"
    new_dir.mkdir()

    events_received = list[InputEvent]()
    send, recv = anyio.create_memory_object_stream[InputEvent](10)

    async def collect_events() -> None:
        async for event in recv:
            events_received.append(event)

    source = FilesystemSource(watch_paths=[initial_dir], debounce_ms=100)

    async with anyio.create_task_group() as tg:
        tg.start_soon(source.run, send)
        tg.start_soon(collect_events)

        # Wait for watcher to start on initial paths
        await anyio.sleep(0.2)

        # Change watch paths to new directory
        source.set_watch_paths([new_dir])

        # Give watcher time to restart with new paths
        await anyio.sleep(0.3)

        # Verify the paths were updated
        assert source.watch_paths == [new_dir], "Watch paths should be updated"

        # Create file in new directory
        new_file = new_dir / "test.txt"
        helpers.publish_file(new_file, "test content", staging=tmp_path)

        # Wait for event
        with anyio.move_on_after(1.0):
            while not events_received:
                await anyio.sleep(0.1)

        tg.cancel_scope.cancel()

    # Should have received an event for the new file
    assert len(events_received) >= 1, "Should receive event for file in new watch path"
    data_events = [e for e in events_received if e["type"] == "data_artifact_changed"]
    assert len(data_events) >= 1, "Should emit data_artifact_changed for .txt file"


def test_is_code_or_config_ignores_pivot_yaml() -> None:
    assert sources._is_code_or_config("pipeline.py") is True
    assert sources._is_code_or_config("pivot.yaml") is False
    assert sources._is_code_or_config("pivot.yml") is False


async def _helper_one_batch(
    *_paths: object, debounce: int, stop_event: threading.Event
) -> AsyncGenerator[set[tuple[watchfiles.Change, str]]]:
    """Stands in for ``watchfiles.awatch``: one batch with a code and a data file, then waits."""
    yield {
        (watchfiles.Change.modified, "/project/pipeline.py"),
        (watchfiles.Change.modified, "/project/data/input.csv"),
    }
    await anyio.to_thread.run_sync(stop_event.wait)


async def test_filesystem_source_sends_one_event_for_a_mixed_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A batch with a code file and a data file becomes one CodeOrConfigChanged carrying the
    data file, and no DataArtifactChanged."""
    monkeypatch.setattr(watchfiles, "awatch", _helper_one_batch)
    send, recv = anyio.create_memory_object_stream[types.InputEvent](10)
    source = sources.FilesystemSource(watch_paths=[Path("/project")], debounce_ms=50)

    async with anyio.create_task_group() as tg:
        tg.start_soon(source.run, send)
        with anyio.fail_after(5):
            event = await recv.receive()
        await anyio.wait_all_tasks_blocked()
        assert event == types.CodeOrConfigChanged(
            type="code_or_config_changed",
            paths=["/project/pipeline.py"],
            data_paths=["/project/data/input.csv"],
        )
        with pytest.raises(anyio.WouldBlock):
            recv.receive_nowait()
        tg.cancel_scope.cancel()


def test_filesystem_source_stopped_before_run_cannot_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = watch_source_support.WatchScript()
    monkeypatch.setattr(watchfiles, "awatch", script.awatch)
    source = sources.FilesystemSource(watch_paths=[Path("/project")])
    source.stop_and_wait()
    run = watch_source_support.SourceRun(source)
    try:
        run.start()
        assert run.done.wait(5), "a source stopped before run did not finish"
        assert run.error is None, repr(run.error)
        assert script.calls == [], "terminal stop admitted a late watcher"
        with pytest.raises(anyio.WouldBlock):
            run.receive.receive_nowait()
    finally:
        run.close(script)


def test_filesystem_source_stop_waits_for_active_watch_to_return(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = watch_source_support.WatchScript()
    monkeypatch.setattr(watchfiles, "awatch", script.awatch)
    source = sources.FilesystemSource(watch_paths=[Path("/project")])
    run = watch_source_support.SourceRun(source)
    stop = watch_source_support.StopCall(source)
    try:
        run.start()
        call = script.wait_for_call()
        stop.start()
        assert call.stop_observed.wait(5), "terminal stop did not signal the active watcher"
        assert not stop.returned.wait(0.1), "stop returned before the watch operation returned"
        assert not call.closed.is_set(), "the release barrier did not hold the watcher"
        call.release.set()
        stop.result()
        assert call.closed.is_set(), "stop returned before the native context closed"
        assert run.done.wait(5), "the source did not finish"
        assert run.error is None, repr(run.error)
    finally:
        run.close(script)
        if stop.thread.ident is not None:
            stop.result()


@pytest.mark.parametrize("restart_first", [True, False], ids=["restart-first", "stop-first"])
def test_filesystem_source_terminal_stop_wins_over_path_restart(
    monkeypatch: pytest.MonkeyPatch, restart_first: bool
) -> None:
    script = watch_source_support.WatchScript()
    monkeypatch.setattr(watchfiles, "awatch", script.awatch)
    source = sources.FilesystemSource(watch_paths=[Path("/project/old")])
    run = watch_source_support.SourceRun(source)
    stop = watch_source_support.StopCall(source)
    try:
        run.start()
        call = script.wait_for_call()
        requests = queue.Queue[None]()
        monkeypatch.setattr(
            call.stop_event,
            "set",
            functools.partial(_helper_record_native_stop, call.stop_event.set, requests),
        )
        _helper_race_restart_and_stop(source, stop, call, requests, restart_first=restart_first)
        assert not stop.returned.wait(0.1), "stop returned while the old watch was still held"
        call.release.set()
        stop.result()
        assert run.done.wait(5), "the stopped source did not finish"
        assert run.error is None, repr(run.error)
        assert [opened.paths for opened in script.calls] == [(Path("/project/old"),)], (
            "a path restart reopened the watcher after terminal stop"
        )
        assert call.closed.is_set()
    finally:
        run.close(script)
        if stop.thread.ident is not None:
            stop.result()


def _helper_race_restart_and_stop(
    source: sources.FilesystemSource,
    stop: watch_source_support.StopCall,
    call: watch_source_support.WatchCall,
    requests: queue.Queue[None],
    *,
    restart_first: bool,
) -> None:
    if restart_first:
        source.set_watch_paths([Path("/project/new")])
        requests.get(timeout=5)
        assert call.stop_observed.wait(5), "reconfiguration never stopped the old watch"
        stop.start()
        requests.get(timeout=5)
    else:
        stop.start()
        requests.get(timeout=5)
        assert call.stop_observed.wait(5), "terminal stop never reached the old watch"
        source.set_watch_paths([Path("/project/new")])


def _helper_record_native_stop(original: Callable[[], None], requests: queue.Queue[None]) -> None:
    original()
    requests.put(None)


def test_filesystem_source_stop_with_no_watch_paths_finishes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = watch_source_support.WatchScript()
    monkeypatch.setattr(watchfiles, "awatch", script.awatch)
    source = sources.FilesystemSource(watch_paths=[])
    run = watch_source_support.SourceRun(source)
    stop = watch_source_support.StopCall(source)
    try:
        run.start()
        stop.start()
        stop.result()
        assert run.done.wait(5), "terminal stop did not end the empty-path idle loop"
        assert run.error is None, repr(run.error)
        assert script.calls == [], "empty watch paths opened a native watcher"
    finally:
        run.close(script)
        if stop.thread.ident is not None:
            stop.result()


def test_filesystem_source_stop_while_delivering_a_batch_closes_the_watch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = watch_source_support.WatchScript(batch=True)
    monkeypatch.setattr(watchfiles, "awatch", script.awatch)
    source = sources.FilesystemSource(watch_paths=[Path("/project")])
    # No receiver: the first batch blocks inside send.send, outside awatch.__anext__.
    run = watch_source_support.SourceRun(source, capacity=0)
    stop = watch_source_support.StopCall(source)
    try:
        run.start()
        call = script.wait_for_call()
        assert run.receive.statistics().tasks_waiting_send == 1, (
            "the source did not reach the blocked batch delivery"
        )
        assert len(script.generators) == 1, "the test must retain the open generator"
        run.cancel()
        stop.start()
        stop.result()
        assert call.closed.is_set(), "completion was published with awatch still open"
        assert run.done.wait(5), "cancelled batch delivery did not finish"
        assert run.error is None, repr(run.error)
    finally:
        run.close(script)
        if stop.thread.ident is not None:
            stop.result()


@pytest.mark.parametrize("outcome", ["cancel", "open-error", "watch-error"])
def test_filesystem_source_stop_after_run_end_preserves_its_outcome(
    monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    error = RuntimeError("external watcher failed")
    script = _helper_watch_outcome(outcome, error)
    monkeypatch.setattr(watchfiles, "awatch", script.awatch)
    source = sources.FilesystemSource(watch_paths=[Path("/project")])
    run = watch_source_support.SourceRun(source)
    stop = watch_source_support.StopCall(source)
    try:
        run.start()
        call = script.wait_for_call()
        _helper_end_watch(run, call, outcome=outcome)
        assert run.done.wait(5), "the source did not publish completion after its outcome"
        observed = watch_source_support.leaf_errors(run.error)
        assert observed == _helper_expected_watch_errors(outcome, error), repr(run.error)
        assert run.cancelled is (outcome == "cancel"), "the source changed its cancellation outcome"
        stop.start()
        stop.result()
        assert call.closed.is_set(), "the failed or cancelled watch remained open"
    finally:
        run.close(script)
        if stop.thread.ident is not None:
            stop.result()


def _helper_watch_outcome(outcome: str, error: RuntimeError) -> watch_source_support.WatchScript:
    match outcome:
        case "cancel":
            return watch_source_support.WatchScript()
        case "open-error":
            return watch_source_support.WatchScript(error=error, open_error=True)
        case "watch-error":
            return watch_source_support.WatchScript(error=error)
        case _:
            raise AssertionError(outcome)


def _helper_end_watch(
    run: watch_source_support.SourceRun,
    call: watch_source_support.WatchCall,
    *,
    outcome: str,
) -> None:
    match outcome:
        case "cancel":
            run.cancel()
            assert call.stop_observed.wait(5), "cancellation did not stop the native watch"
            call.release.set()
        case "watch-error":
            call.stop_event.set()
            call.release.set()
        case "open-error":
            pass
        case _:
            raise AssertionError(outcome)


def _helper_expected_watch_errors(outcome: str, error: RuntimeError) -> list[BaseException]:
    return [] if outcome == "cancel" else [error]


@pytest.mark.parametrize("concurrent", [False, True], ids=["sequential", "concurrent"])
def test_filesystem_source_repeated_stop_is_terminal(
    monkeypatch: pytest.MonkeyPatch, concurrent: bool
) -> None:
    script = watch_source_support.WatchScript()
    monkeypatch.setattr(watchfiles, "awatch", script.awatch)
    source = sources.FilesystemSource(watch_paths=[Path("/project")])
    run = watch_source_support.SourceRun(source)
    stops = [watch_source_support.StopCall(source) for _ in range(3)]
    later = watch_source_support.SourceRun(source)
    try:
        run.start()
        call = script.wait_for_call()
        _helper_repeated_stop(stops, call, concurrent=concurrent)
        assert call.closed.is_set()
        assert run.done.wait(5)
        assert run.error is None, repr(run.error)
        source.set_watch_paths([Path("/project/later")])
        later.start()
        assert later.done.wait(5), "run after repeated stop admitted a late watcher"
        assert later.error is None, repr(later.error)
        assert len(script.calls) == 1, "repeated stop or reconfiguration reopened the watcher"
        with pytest.raises(anyio.WouldBlock):
            later.receive.receive_nowait()
    finally:
        run.close(script)
        later.close(script)
        for stop in stops:
            if stop.thread.ident is not None:
                stop.result()


def _helper_repeated_stop(
    stops: list[watch_source_support.StopCall],
    call: watch_source_support.WatchCall,
    *,
    concurrent: bool,
) -> None:
    if concurrent:
        for stop in stops:
            stop.start()
        assert call.stop_observed.wait(5), "concurrent stops never reached the watcher"
        assert not any(stop.returned.is_set() for stop in stops)
        call.release.set()
        for stop in stops:
            stop.result()
    else:
        stops[0].start()
        assert call.stop_observed.wait(5), "the first stop never reached the watcher"
        call.release.set()
        stops[0].result()
        for stop in stops[1:]:
            stop.start()
            stop.result()
