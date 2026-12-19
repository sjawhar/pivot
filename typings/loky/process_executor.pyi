"""Type stubs for loky.process_executor internals."""

from collections.abc import Callable
from concurrent.futures.process import BrokenProcessPool as _BrokenProcessPool
from typing import Any

class BrokenProcessPool(_BrokenProcessPool): ...

class TerminatedWorkerError(BrokenProcessPool):
    """A worker process of the executor exited while the executor ran."""

class _CallItem:
    """The feeder's queued call, with the submitted callable itself in ``fn``."""

    work_id: int
    fn: Callable[..., Any]
    args: tuple[Any, ...]
    kwargs: dict[str, Any]

    def __init__(
        self,
        work_id: int,
        fn: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> None: ...
    def __call__(self) -> Any: ...

def _python_exit() -> None:
    """Atexit handler that waits for worker threads to finish."""
    ...
