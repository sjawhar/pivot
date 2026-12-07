from typing import Any

from ruamel.yaml.error import MarkedYAMLError
from ruamel.yaml.nodes import Node

class ComposerError(MarkedYAMLError): ...

class Composer:
    parser: Any
    anchors: dict[Any, Node]
    warn_double_anchors: bool
    def __init__(self, loader: Any = None) -> None: ...
    def compose_document(self) -> Any: ...
    def compose_node(self, parent: Any, index: Any) -> Any: ...
