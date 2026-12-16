"""A computation whose parts Python's recursion limit bounds, made so that every caller meets each
bound at the same place: first at the caller's depth, and again at a fixed depth when it reached a
bound (`first_at_caller_depth`)."""

import contextvars
import sys
import threading
from collections.abc import Callable

# Whether the computation running is a first attempt at its caller's depth.
_at_caller_depth = contextvars.ContextVar("depth_bound_at_caller_depth", default=False)


class _BoundReached(BaseException):
    """Ends a first attempt at the caller's depth in which a recursion bound was reached. A
    BaseException, so no handler of the computation that catches Exception keeps it."""


def reached() -> None:
    """Report, where a ``RecursionError`` is caught, that it bounded a part of the computation.
    In a first attempt at the caller's depth this ends the attempt, which is made again at a fixed
    depth (`first_at_caller_depth`); anywhere else the caller handles the bound as it does."""
    if _at_caller_depth.get():
        raise _BoundReached


def reached_if(error: BaseException) -> None:
    """`reached`, where a handler that catches more than ``RecursionError`` caught one."""
    if isinstance(error, RecursionError):
        reached()


def first_at_caller_depth[T](compute: Callable[[], T]) -> T:
    """``compute()`` at the caller's depth, or, where it reached a recursion bound (`reached`, or
    a ``RecursionError`` it let through), again at a fixed depth (`at_fixed_depth`). No caller's
    stack is shallower than a fixed-depth thread's, so a computation that reached no bound at its
    caller's depth reaches none there and gives the same answer: every caller accepts the same
    inputs and makes each refusal only at the fixed depth. The first attempt ends where it reached
    the bound, so it keeps no result it had not finished."""
    token = _at_caller_depth.set(True)
    try:
        return compute()
    except (_BoundReached, RecursionError):
        pass
    finally:
        _at_caller_depth.reset(token)
    return at_fixed_depth(compute)


def at_fixed_depth[T](compute: Callable[[], T]) -> T:
    """``compute()``, run on a thread started for it, in the caller's context and under the
    caller's trace and profile functions, so the stack below it holds the same frames whatever
    thread and call chain asked. A trace or profile function the thread's start set
    (``threading.settrace``, as coverage does) stays. The result or error is the caller's."""
    context = contextvars.copy_context()
    trace = sys.gettrace()
    profile = sys.getprofile()
    result = list[T]()
    error = list[BaseException]()

    def run() -> None:
        if trace is not None and sys.gettrace() is None:
            sys.settrace(trace)
        if profile is not None and sys.getprofile() is None:
            sys.setprofile(profile)
        try:
            result.append(context.run(compute))
        except BaseException as raised:  # noqa: BLE001 - raised again on the caller's thread
            error.append(raised)

    thread = threading.Thread(target=run, name="pivot fixed-depth compute", daemon=True)
    thread.start()
    thread.join()
    if error:
        raise error[0]
    return result[0]
