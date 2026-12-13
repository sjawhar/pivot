from typing import IO, Any, Literal

from ruamel.yaml.composer import Composer as _Composer
from ruamel.yaml.constructor import RoundTripConstructor
from ruamel.yaml.emitter import RoundTripEmitter
from ruamel.yaml.error import YAMLError as YAMLError
from ruamel.yaml.representer import RoundTripRepresenter

class YAML:
    default_flow_style: bool | None
    Composer: type[_Composer]
    Constructor: type[RoundTripConstructor]
    Emitter: type[RoundTripEmitter]
    Representer: type[RoundTripRepresenter]

    def __init__(self, *, typ: Literal["rt", "safe", "unsafe", "base"] | None = None) -> None: ...
    def load(self, stream: IO[str] | IO[bytes] | str | bytes) -> Any: ...
    def dump(
        self, data: Any, stream: IO[str] | None = None, *, transform: Any = None
    ) -> str | None: ...
