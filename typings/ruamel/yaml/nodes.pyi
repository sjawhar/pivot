from typing import Any

from ruamel.yaml.error import StreamMark

class Node:
    ctag: Any
    start_mark: StreamMark
    end_mark: StreamMark | None
    comment: Any
    @property
    def tag(self) -> str | None: ...

class ScalarNode(Node):
    value: str
    style: str | None
    def __init__(
        self,
        tag: Any,
        value: Any,
        start_mark: Any = None,
        end_mark: Any = None,
        style: Any = None,
        comment: Any = None,
        anchor: Any = None,
    ) -> None: ...

class CollectionNode(Node):
    def __init__(
        self,
        tag: Any,
        value: Any,
        start_mark: Any = None,
        end_mark: Any = None,
        flow_style: Any = None,
        comment: Any = None,
        anchor: Any = None,
    ) -> None: ...

class MappingNode(CollectionNode):
    value: list[tuple[Node, Node]]

class SequenceNode(CollectionNode):
    value: list[Node]
