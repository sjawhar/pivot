class LineCol:
    line: int | None

class CommentedBase:
    @property
    def lc(self) -> LineCol: ...

class TaggedScalar(CommentedBase): ...
