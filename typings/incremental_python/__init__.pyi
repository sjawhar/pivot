# What Pivot uses of the module that packages/incremental-python builds (src/lib.rs there). The
# type check runs without that build (the job `typecheck`), so it reads this.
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
