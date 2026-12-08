"""Type stubs for loky's process class."""

from collections.abc import Callable, Iterable, Mapping
from multiprocessing.process import BaseProcess
from typing import Any

class LokyProcess(BaseProcess):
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
