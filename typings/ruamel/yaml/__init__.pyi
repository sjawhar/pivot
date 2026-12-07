from typing import IO, Any, Literal

from ruamel.yaml.constructor import RoundTripConstructor
from ruamel.yaml.error import YAMLError as YAMLError
from ruamel.yaml.nodes import Node

class YAML:
    default_flow_style: bool | None
    Constructor: type[RoundTripConstructor]

    def __init__(self, *, typ: Literal["rt", "safe", "unsafe", "base"] | None = None) -> None: ...
    @property
    def constructor(self) -> RoundTripConstructor: ...
    def load(self, stream: IO[str] | str) -> Any: ...
    def compose(self, stream: IO[str] | str | bytes) -> Node | None: ...
    def dump(
        self, data: Any, stream: IO[str] | None = None, *, transform: Any = None
    ) -> str | None: ...
