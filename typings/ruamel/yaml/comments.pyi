import collections
from collections.abc import Iterator, Mapping
from typing import Any, override

merge_attrib: str

class LineCol:
    line: int | None

class CommentedBase:
    @property
    def lc(self) -> LineCol: ...

class CommentedMap(collections.OrderedDict[Any, Any], CommentedBase):
    def non_merged_items(self) -> Iterator[tuple[Any, Any]]: ...

class CommentedOrderedMap(CommentedMap): ...
class CommentedKeySeq(tuple[Any, ...], CommentedBase): ...

class CommentedKeyMap(CommentedBase, Mapping[Any, Any]):
    def __init__(self, *args: Any, **kw: Any) -> None: ...
    @override
    def __getitem__(self, key: Any, /) -> Any: ...
    @override
    def __iter__(self) -> Iterator[Any]: ...
    @override
    def __len__(self) -> int: ...
    @override
    def __hash__(self) -> int: ...

class TaggedScalar(CommentedBase):
    value: Any
