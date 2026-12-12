"""Type stubs for loky's POSIX process launcher."""

from loky.backend.process import LokyProcess

class Popen:
    # The fds the child keeps; reducers add theirs through duplicate_for_child while pickling.
    _fds: list[int]
    # The read end of a pipe whose write end only the child holds.
    sentinel: int
    pid: int
    # Flushes stdout and stderr, then starts the child with _launch.
    def __init__(self, process_obj: LokyProcess) -> None: ...
    # Adds fd to _fds, marks it inheritable and returns it.
    def duplicate_for_child(self, fd: int) -> int: ...
    # Pickles the child's bootstrap, starts the child, sends it the bootstrap and sets sentinel
    # and pid.
    def _launch(self, process_obj: LokyProcess) -> None: ...
