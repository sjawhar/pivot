from typing import IO, Any, Literal

from ruamel.yaml.constructor import RoundTripConstructor
from ruamel.yaml.error import YAMLError as YAMLError

class YAML:
    default_flow_style: bool | None
    Constructor: type[RoundTripConstructor]

    def __init__(self, *, typ: Literal["rt", "safe", "unsafe", "base"] | None = None) -> None: ...
    def load(self, stream: IO[str] | str | bytes) -> Any: ...
    def dump(
        self, data: Any, stream: IO[str] | None = None, *, transform: Any = None
    ) -> str | None: ...
