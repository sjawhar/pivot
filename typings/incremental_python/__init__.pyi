from collections.abc import Sequence

def answers_now(root: str, questions: Sequence[object], *, key: bytes | None = None) -> str: ...
def holds_now(
    root: str,
    held: str,
    today: str,
    *,
    key: bytes | None = None,
    plain: list[str] = ...,
) -> str: ...
def watch_library() -> bytes | None: ...
