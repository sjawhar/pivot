"""Type stubs for loky's spawn helpers."""

from typing import Any

def get_preparation_data(name: str, init_main_module: bool = True) -> dict[str, Any]:
    """What a child needs before it unpickles its process object, with ``sys_path`` and both
    resource trackers' fds (``tracker_fd``, ``mp_tracker_fd``); starts a tracker that is not
    running."""
    ...
