"""Tests for event sources."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import anyio
import pytest
import watchfiles

from pivot.engine import engine, sources, types
from pivot.types import OnError
from tests import helpers

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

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
    *_paths: object, debounce: int, stop_event: anyio.Event
) -> AsyncGenerator[set[tuple[watchfiles.Change, str]]]:
    """Stands in for ``watchfiles.awatch``: one batch with a code and a data file, then waits."""
    yield {
        (watchfiles.Change.modified, "/project/pipeline.py"),
        (watchfiles.Change.modified, "/project/data/input.csv"),
    }
    await stop_event.wait()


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
