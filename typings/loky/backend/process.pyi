"""Type stubs for loky's process class."""

from collections.abc import Callable, Iterable, Mapping
from multiprocessing.process import BaseProcess
from typing import Any

class LokyProcess(BaseProcess):
    # The variables a launch adds to os.environ for this process.
    env: Mapping[str, str]
    def __init__(
        self,
        group: None = None,
        target: Callable[..., object] | None = None,
        name: str | None = None,
        args: Iterable[Any] = (),
        kwargs: Mapping[str, Any] = {},
        daemon: bool | None = None,
        init_main_module: bool = False,
        env: Mapping[str, str] | None = None,
    ) -> None: ...
    # Starts the process; returns the loky Popen object that started it.
    @staticmethod
    def _Popen(process_obj: BaseProcess) -> object: ...  # noqa: N802 - matches loky API
