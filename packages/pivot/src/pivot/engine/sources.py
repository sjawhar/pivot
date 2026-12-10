from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import anyio
import watchfiles

from pivot.engine.types import CodeOrConfigChanged, DataArtifactChanged, RunRequested
from pivot.types import OnError

if TYPE_CHECKING:
    from pathlib import Path

    from anyio.streams.memory import MemoryObjectSendStream

    from pivot.engine.types import InputEvent
    from pivot.remote.run_cache import RemoteRef

__all__ = ["FilesystemSource", "OneShotSource"]

_logger = logging.getLogger(__name__)

# watchfiles default debounce delay
_DEFAULT_DEBOUNCE_MS = 1600

# File patterns that trigger code reload (same as watch/engine.py)
_CODE_FILE_SUFFIXES = (".py",)
_CONFIG_FILE_NAMES = (
    "pipeline.py",
    "params.yaml",
    "params.yml",
    ".pivotignore",
)
# The project's configuration: a reload reads it again, `core.state_dir` included, so a session's
# runs record their locks where `pivot gc` reads them (L3w).
_PROJECT_CONFIG_SUFFIX = "/.pivot/config.yaml"


def _is_code_or_config(path: str) -> bool:
    """Check if a path is a code or config file."""
    # Use string operations to avoid Path object overhead
    if path.endswith(_CODE_FILE_SUFFIXES) or path.endswith(_PROJECT_CONFIG_SUFFIX):
        return True
    # Extract filename from path (everything after last /)
    slash_idx = path.rfind("/")
    name = path[slash_idx + 1 :] if slash_idx >= 0 else path
    return name in _CONFIG_FILE_NAMES


async def _set_when_cancelled(stop_event: anyio.Event) -> None:
    """Set ``stop_event`` once this task is cancelled.

    watchfiles waits for changes in a shielded worker thread that checks only its stop event, so
    cancelling ``awatch`` alone takes effect at the thread's next 5 s timeout. Setting the event
    stops the thread within one poll step.
    """
    try:
        await anyio.sleep_forever()
    finally:
        stop_event.set()


class OneShotSource:
    """Async source that emits a single RunRequested event then exits.

    Used for 'pivot run' without --watch in the async engine. Emits the
    run request when run() is called, then returns.
    """

    _event: RunRequested

    def __init__(
        self,
        *,
        stages: list[str] | None,
        force: bool,
        reason: str,
        single_stage: bool = False,
        parallel: bool = True,
        max_workers: int | None = None,
        resource_capacity: dict[str, int] | None = None,
        no_commit: bool = False,
        on_error: OnError | None = OnError.FAIL,
        cache_dir: Path | None = None,
        allow_uncached_incremental: bool = False,
        checkout_missing: bool = False,
        remote_run_cache: RemoteRef | None = None,
        push: RemoteRef | None = None,
    ) -> None:
        """Initialize with run parameters.

        Args:
            stages: Stage names to run (None = all stages).
            force: If True, ignore cache and re-run.
            reason: Description of why this run was requested.
            single_stage: If True, run only the specified stages.
            parallel: If True, run stages in parallel.
            max_workers: Maximum worker processes.
            resource_capacity: CLI resource capacity overrides.
            no_commit: If True, don't update lockfiles.
            on_error: Error handling mode. None leaves the mode to the session, which the
                engine gives the request when it takes it.
            cache_dir: Directory for lock files.
            allow_uncached_incremental: Allow incremental outputs without cache.
            checkout_missing: Checkout missing dependency files from cache.
            remote_run_cache: The remote whose run-cache rows the run reads (None: none).
            push: The remote the run pushes each stage it finishes to (None: none).
        """
        self._event = RunRequested(
            type="run_requested",
            stages=stages,
            force=force,
            reason=reason,
            single_stage=single_stage,
            parallel=parallel,
            max_workers=max_workers,
            resource_capacity=dict(resource_capacity or {}),
            no_commit=no_commit,
            on_error=on_error,
            cache_dir=cache_dir,
            allow_uncached_incremental=allow_uncached_incremental,
            checkout_missing=checkout_missing,
            remote_run_cache=remote_run_cache,
            push=push,
            run_id=None,
            reply=None,
        )

    @classmethod
    def from_request(cls, request: RunRequested) -> OneShotSource:
        """A source that emits ``request`` as it is, such as a watch session's startup run
        built with the session's run options (``Engine.session_request``)."""
        return cls(
            stages=request["stages"],
            force=request["force"],
            reason=request["reason"],
            single_stage=request["single_stage"],
            parallel=request["parallel"],
            max_workers=request["max_workers"],
            resource_capacity=request["resource_capacity"],
            no_commit=request["no_commit"],
            on_error=request["on_error"],
            cache_dir=request["cache_dir"],
            allow_uncached_incremental=request["allow_uncached_incremental"],
            checkout_missing=request["checkout_missing"],
            remote_run_cache=request["remote_run_cache"],
            push=request["push"],
        )

    async def run(self, send: MemoryObjectSendStream[InputEvent]) -> None:
        """Emit single event then exit."""
        await send.send(self._event)


class FilesystemSource:
    """Async source that watches filesystem for changes using watchfiles.awatch()."""

    _watch_paths: list[Path]
    _debounce_ms: int | None
    _stop_event: anyio.Event | None
    _running: bool

    def __init__(
        self,
        *,
        watch_paths: list[Path],
        debounce_ms: int | None = None,
    ) -> None:
        """Initialize with paths to watch.

        Args:
            watch_paths: Directories/files to watch for changes.
            debounce_ms: Debounce delay in milliseconds. None uses watchfiles default (1600ms).
        """
        self._watch_paths = list(watch_paths)
        self._debounce_ms = debounce_ms
        self._stop_event = None
        self._running = False

    @property
    def watch_paths(self) -> list[Path]:
        """Current watch paths."""
        return list(self._watch_paths)

    def set_watch_paths(self, paths: list[Path]) -> None:
        """Update watched paths.

        If run() is currently active, this will restart the watcher with the new paths.
        """
        self._watch_paths = list(paths)
        # Signal current watcher to stop so it restarts with new paths
        if self._running and self._stop_event is not None:
            self._stop_event.set()

    async def run(self, send: MemoryObjectSendStream[InputEvent]) -> None:
        """Watch filesystem and emit change events.

        Restarts automatically if set_watch_paths() is called while running.
        """
        self._running = True
        try:
            while True:
                if not self._watch_paths:
                    # No paths to watch, wait for paths to be set
                    await anyio.sleep(1.0)
                    continue

                # Create fresh stop event for this watch iteration
                stop_event = anyio.Event()
                self._stop_event = stop_event
                debounce = (
                    self._debounce_ms if self._debounce_ms is not None else _DEFAULT_DEBOUNCE_MS
                )

                async with anyio.create_task_group() as tg:
                    tg.start_soon(_set_when_cancelled, stop_event)
                    async for changes in watchfiles.awatch(
                        *self._watch_paths,
                        debounce=debounce,
                        stop_event=stop_event,
                    ):
                        code_paths = list[str]()
                        data_paths = list[str]()

                        for _change_type, path_str in changes:
                            if _is_code_or_config(path_str):
                                code_paths.append(path_str)
                            else:
                                data_paths.append(path_str)

                        if code_paths:
                            # One event for the batch: its data files changed before the reload
                            # this starts, so the engine must not treat them as a later edit
                            await send.send(
                                CodeOrConfigChanged(
                                    type="code_or_config_changed",
                                    paths=code_paths,
                                    data_paths=data_paths,
                                )
                            )
                        elif data_paths:
                            await send.send(
                                DataArtifactChanged(type="data_artifact_changed", paths=data_paths)
                            )
                    tg.cancel_scope.cancel()

                # awatch() exited - either stop_event was set or paths changed
                # Loop continues to restart with current paths
        finally:
            self._running = False
