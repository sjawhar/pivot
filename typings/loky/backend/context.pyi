"""Type stubs for loky's multiprocessing context."""

from multiprocessing.context import BaseContext
from typing import ClassVar

from loky.backend.process import LokyProcess

class LokyContext(BaseContext):
    Process: ClassVar[type[LokyProcess]]
