from collections.abc import Callable
from typing import Any

from ruamel.yaml.nodes import Node, SequenceNode

class RoundTripRepresenter:
    @classmethod
    def add_representer(
        cls, data_type: type[Any] | None, representer: Callable[[Any, Any], Node]
    ) -> None: ...
    def represent_list(self, data: Any) -> SequenceNode: ...
