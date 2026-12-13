import gc
import os
import threading

# Automatic GC in a deep walk can leave finalizers without enough stack to finish.
# Its enabled flag is interpreter-wide across threads, so a ContextVar cannot keep one thread's
# exit from re-enabling GC during another's walk. A module lock and shared count must own it.
# CPython cannot report an external gc.disable() during a pause; the last exit undoes that call
# if GC was enabled before the first pause.
# Earlier-registered fork callbacks run while _before_fork holds this lock and may pause GC
# on the forking thread, so that thread must be able to re-enter.
_lock = threading.RLock()
_depth = 0
_was_enabled = False
_thread_depths = dict[int, int]()


class _PauseGc:
    # Reuse one stateless object without keeping a Python frame on the stack during the walk.
    __slots__: tuple[str, ...] = ()

    def __enter__(self) -> None:
        global _depth, _was_enabled
        ident = threading.get_ident()
        with _lock:
            depth = _depth
            was_enabled = _was_enabled
            held = _thread_depths.get(ident, 0)
            enabled = depth == 0 and gc.isenabled()
            try:
                if depth == 0:
                    if enabled:
                        gc.disable()
                    _was_enabled = enabled
                _depth = depth + 1
                _thread_depths[ident] = held + 1
            except BaseException:
                # Failed entry gets no __exit__; registration may already have taken effect.
                if held:
                    _thread_depths[ident] = held
                else:
                    _thread_depths.pop(ident, None)
                _depth = depth
                _was_enabled = was_enabled
                # Restore bookkeeping before automatic GC can run finalizers again.
                if enabled:
                    gc.enable()
                raise

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: object,
    ) -> None:
        global _depth, _was_enabled
        ident = threading.get_ident()
        with _lock:
            held = _thread_depths[ident] - 1
            if held:
                _thread_depths[ident] = held
            else:
                del _thread_depths[ident]
            _depth -= 1
            if _depth == 0 and _was_enabled:
                _was_enabled = False
                gc.enable()


_PAUSE_GC = _PauseGc()


def pause_gc() -> _PauseGc:
    """Hold off automatic garbage collection in every thread until the last pause ends."""
    return _PAUSE_GC


def _before_fork() -> None:
    # The child must not copy a count another thread is halfway through changing.
    _lock.acquire()


def _after_fork_parent() -> None:
    _lock.release()


def _after_fork_child() -> None:
    # Only the forking thread lives on in the child, so only its pauses still hold the collector
    # off; with none, the collector returns to the state the outermost pause found.
    global _lock, _depth, _was_enabled, _thread_depths
    _lock = threading.RLock()
    ident = threading.get_ident()
    surviving = _thread_depths.get(ident, 0)
    _thread_depths = {ident: surviving} if surviving else dict[int, int]()
    _depth = surviving
    if _depth == 0 and _was_enabled:
        _was_enabled = False
        gc.enable()


os.register_at_fork(
    before=_before_fork, after_in_parent=_after_fork_parent, after_in_child=_after_fork_child
)
