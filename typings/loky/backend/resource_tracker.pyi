"""Type stubs for loky's resource tracker."""

class ResourceTracker:
    # Starts the tracker if it is not running; returns the write end of its pipe.
    def getfd(self) -> int: ...

_resource_tracker: ResourceTracker

def ensure_running() -> None: ...
