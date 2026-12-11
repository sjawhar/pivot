from collections.abc import Callable
from typing import Any, ClassVar

from ruamel.yaml.nodes import MappingNode, Node, SequenceNode

class RoundTripRepresenter:
    yaml_representers: ClassVar[dict[Any, Callable[[Any, Any], Node]]]
    alias_key: int | None
    represented_objects: dict[Any, Any]
    @classmethod
    def add_representer(
        cls, data_type: type[Any] | None, representer: Callable[[Any, Any], Node]
    ) -> None: ...
    def represent_list(self, data: Any) -> SequenceNode: ...
    def represent_set(self, setting: Any) -> MappingNode: ...
    def represent_key(self, data: Any) -> Any: ...
    def represent_data(self, data: Any) -> Any: ...
