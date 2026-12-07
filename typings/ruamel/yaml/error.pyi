from typing import Any

class StreamMark:
    line: int

class YAMLError(Exception): ...

class MarkedYAMLError(YAMLError):
    def __init__(
        self,
        context: Any = None,
        context_mark: Any = None,
        problem: Any = None,
        problem_mark: Any = None,
        note: Any = None,
        warn: Any = None,
    ) -> None: ...

class YAMLWarning(Warning): ...
class ReusedAnchorWarning(YAMLWarning): ...
