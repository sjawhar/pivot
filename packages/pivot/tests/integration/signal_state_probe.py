from __future__ import annotations

import pathlib
import signal


def handler_names() -> dict[str, str]:
    return {
        name: getattr(handler, "__name__", None) or str(handler)
        for name, handler in (
            ("SIGINT", signal.getsignal(signal.SIGINT)),
            ("SIGTERM", signal.getsignal(signal.SIGTERM)),
        )
    }


def kernel() -> dict[str, str]:
    """Return SIGINT/SIGTERM's blocked state for the current thread and process-wide ignored
    and caught state (SigBlk, SigIgn and SigCgt in /proc/thread-self/status)."""
    masks = {
        key: int(value, 16)
        for key, _, value in (
            line.partition(":")
            for line in pathlib.Path("/proc/thread-self/status").read_text().splitlines()
        )
        if key in ("SigBlk", "SigIgn", "SigCgt")
    }
    return {
        f"{name}:{key}": "yes" if masks[key] & (1 << (signum - 1)) else "no"
        for name, signum in (("SIGINT", signal.SIGINT), ("SIGTERM", signal.SIGTERM))
        for key in ("SigBlk", "SigIgn", "SigCgt")
    }


def state() -> dict[str, object]:
    """Return the application's signal state. Call on the main thread for the wakeup fd."""
    wakeup_fd = signal.set_wakeup_fd(-1)
    signal.set_wakeup_fd(wakeup_fd)
    return {"handlers": handler_names(), "kernel": kernel(), "wakeup_fd": wakeup_fd}
