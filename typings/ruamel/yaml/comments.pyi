import collections
from collections.abc import Iterator, Sequence
from typing import Any

merge_attrib: str

class LineCol:
    line: int | None

class CommentedBase:
    @property
    def lc(self) -> LineCol: ...

class CommentedMap(collections.OrderedDict[Any, Any], CommentedBase):
    _ref: list[CommentedMap]
    @property
    def merge(self) -> Sequence[CommentedMap]: ...
    def non_merged_items(self) -> Iterator[tuple[Any, Any]]: ...

class CommentedOrderedMap(CommentedMap): ...

class TaggedScalar(CommentedBase):
    value: Any
