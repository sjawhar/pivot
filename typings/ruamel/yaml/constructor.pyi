from typing import Any

from ruamel.yaml.error import MarkedYAMLError, StreamMark
from ruamel.yaml.nodes import MappingNode, Node

class RoundTripConstructor:
    def construct_object(self, node: Node, deep: bool = False) -> Any: ...
    def construct_mapping(self, node: MappingNode, maptyp: Any, deep: bool = False) -> Any: ...
    def construct_setting(self, node: MappingNode, typ: Any, deep: bool = False) -> Any: ...

class DuplicateKeyError(MarkedYAMLError):
    # Every place ruamel raises it gives both marks
    context_mark: StreamMark
    problem_mark: StreamMark
