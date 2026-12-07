from collections.abc import Iterator
from typing import Any

merge_attrib: str

class LineCol:
    line: int | None

class CommentedBase:
    @property
    def lc(self) -> LineCol: ...

class CommentedMap(dict[Any, Any], CommentedBase):
    def non_merged_items(self) -> Iterator[tuple[Any, Any]]: ...

class CommentedOrderedMap(CommentedMap): ...

class TaggedScalar(CommentedBase):
    value: Any
    def __init__(self, value: Any = None, style: Any = None, tag: Any = None) -> None: ...
