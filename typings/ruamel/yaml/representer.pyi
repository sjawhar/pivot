from collections.abc import Callable
from typing import Any, ClassVar

from ruamel.yaml.nodes import Node, SequenceNode

class RoundTripRepresenter:
    yaml_representers: ClassVar[dict[Any, Callable[[Any, Any], Node]]]
    @classmethod
    def add_representer(
        cls, data_type: type[Any] | None, representer: Callable[[Any, Any], Node]
    ) -> None: ...
    def represent_list(self, data: Any) -> SequenceNode: ...
