"""Type stubs for loky's POSIX fork and exec."""

from collections.abc import Iterable, Mapping, Sequence

def fork_exec(
    cmd: Sequence[str], keep_fds: Iterable[int], env: Mapping[str, str] | None = None
) -> int:
    """Start ``cmd`` with ``os.environ`` updated by ``env`` and every fd above 2 closed but
    ``keep_fds``; return its pid."""
    ...
