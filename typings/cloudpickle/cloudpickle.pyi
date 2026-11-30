"""cloudpickle's own module; Pivot reads only its class tracker (``executor.core``)."""

from collections.abc import Mapping

_DYNAMIC_CLASS_TRACKER_BY_ID: Mapping[str, type]
