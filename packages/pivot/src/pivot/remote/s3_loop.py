"""The process's one event loop of S3 requests, on a daemon thread of its own, that every
`storage.S3Remote` call opening a client runs on (`run_on_s3_loop`), whichever thread or loop asks
for it; the lock each remote opens its clients under there (`client_lock`); and the relay of the
MFA prompts their credentials ask for to the thread that asked for the request
(`asked_on_the_asking_thread`). It knows nothing of S3 objects."""

from __future__ import annotations

import asyncio
import atexit
import concurrent.futures
import contextlib
import contextvars
import functools
import getpass
import os
import threading
import weakref
from typing import TYPE_CHECKING

from pivot import exceptions

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine

    from aiobotocore.session import AioSession

# How long the end of the process waits for its S3 requests to stop (`_S3Loop.close`).
_S3_LOOP_CLOSE_S = 2.0


class _S3Loop:
    """Run this process's S3 requests on one event loop, whichever thread asks for them.

    Each remote opens clients under one lock (`client_lock`), and its refreshable credentials
    use locks on this loop too. Network waits let other requests run. An MFA prompt blocks this
    loop until the asking thread supplies the code (`_Asking`). Once the process ends, the loop
    accepts no more requests."""

    def __init__(self) -> None:
        self.pid: int = os.getpid()
        self.loop: asyncio.AbstractEventLoop = asyncio.new_event_loop()
        self._lock: threading.Lock = threading.Lock()
        self._ended: bool = False
        # Read and written only on the loop's thread
        self._client_locks: weakref.WeakKeyDictionary[object, asyncio.Lock] = (
            weakref.WeakKeyDictionary()
        )
        self._thread: threading.Thread = threading.Thread(
            target=self._serve, name="pivot-s3", daemon=True
        )
        try:
            self._thread.start()
        except BaseException:
            self.loop.close()
            raise

    def run[T](self, work: Coroutine[object, object, T]) -> _Request[T]:
        """`work`, run as a task on the loop; a `RemoteError`, with `work` closed, once it
        ended."""
        with self._lock:
            if self._ended:
                work.close()
                raise exceptions.RemoteError("Pivot's S3 requests have ended: the process ends")
            return _Request(self.loop, work)

    def client_lock(self, owner: object) -> asyncio.Lock:
        """The lock `owner` opens its clients under on this loop, made at its first client."""
        held = self._client_locks.get(owner)
        if held is None:
            held = self._client_locks[owner] = asyncio.Lock()
        return held

    def _serve(self) -> None:
        """Run the loop until it is stopped (`close`); then, on this same thread, cancel each
        request still running, close its asynchronous generators and close it: a request that
        held the loop past the wait of `close` is cancelled once it lets go, and no task is left
        pending in a loop that ended."""
        self.loop.run_forever()
        running = asyncio.all_tasks(self.loop)
        for task in running:
            task.cancel()
        if running:
            self.loop.run_until_complete(asyncio.gather(*running, return_exceptions=True))
        self.loop.run_until_complete(self.loop.shutdown_asyncgens())
        self.loop.close()

    def close(self) -> None:
        """Take no request more, and stop the loop, whose thread cancels each request still
        running and closes the loop (`_serve`), waiting for that at most `_S3_LOOP_CLOSE_S`: a
        request that holds the loop, which no cancel reaches, holds up no end of the process."""
        if self.pid != os.getpid():
            return
        with self._lock:
            if self._ended:
                return
            self._ended = True
        self.loop.call_soon_threadsafe(self.loop.stop)
        self._thread.join(_S3_LOOP_CLOSE_S)


class _Request[T]:
    """An S3 request's task on the loop of S3 requests (`_S3Loop.run`), asked for from another
    thread: its outcome, set once the task ended, and its cancel, after which that outcome still
    comes only once the task ended, so the caller can wait for what the request does as it is
    cancelled (`run_on_s3_loop`)."""

    def __init__(self, loop: asyncio.AbstractEventLoop, work: Coroutine[object, object, T]) -> None:
        self.outcome: concurrent.futures.Future[T] = concurrent.futures.Future()
        self._loop: asyncio.AbstractEventLoop = loop
        self._task: asyncio.Task[T] | None = None
        loop.call_soon_threadsafe(self._start, work)

    def _start(self, work: Coroutine[object, object, T]) -> None:
        self._task = self._loop.create_task(work)
        self._task.add_done_callback(self._ended)

    def _ended(self, task: asyncio.Task[T]) -> None:
        if task.cancelled():
            self.outcome.cancel()
        elif (error := task.exception()) is not None:
            self.outcome.set_exception(error)
        else:
            self.outcome.set_result(task.result())

    def cancel(self) -> None:
        """Cancel the task, from any thread; a loop that already closed cancelled it as it
        ended (`_S3Loop._serve`)."""
        with contextlib.suppress(RuntimeError):
            self._loop.call_soon_threadsafe(self._cancel)

    def _cancel(self) -> None:
        if self._task is not None:
            self._task.cancel()


_s3_loop: _S3Loop | None = None
_s3_loop_lock = threading.Lock()


def _s3_loop_here() -> _S3Loop:
    """This process's loop of S3 requests (`_S3Loop`), made at its first request, and stopped as
    the process ends; a `RemoteError` where its thread cannot start, as a remote that cannot be
    reached is one, and a later request tries again."""
    global _s3_loop
    with _s3_loop_lock:
        if _s3_loop is None:
            try:
                _s3_loop = _S3Loop()
            except RuntimeError as error:
                raise exceptions.RemoteError(
                    f"Pivot could not start the thread of its S3 requests: {error}"
                ) from error
            atexit.register(_s3_loop.close)
        return _s3_loop


def _forget_s3_loop() -> None:
    """In a forked child: no loop of S3 requests yet, as the thread that ran the parent's is not
    in the fork, and its lock free, whichever thread of the parent held it; the child's loop
    makes each remote's client lock anew, as one of the parent's may be held by a task the child
    lacks."""
    global _s3_loop, _s3_loop_lock
    _s3_loop = None
    _s3_loop_lock = threading.Lock()


os.register_at_fork(after_in_child=_forget_s3_loop)


def client_lock(owner: object) -> asyncio.Lock:
    """The lock `owner`, an `S3Remote`, opens its clients under on this process's S3 loop.

    aiobotocore caches credentials only after their resolution returns. Concurrent first opens
    can run a `credential_process` repeatedly or fail an assume-role resolution with
    `InfiniteLoopConfigError`; serial opens avoid both. Raise `RuntimeError` on any other loop."""
    running = asyncio.get_running_loop()
    here = _s3_loop
    if here is None or running is not here.loop:
        raise RuntimeError("An S3 client opened off the loop of S3 requests (_s3_client_method)")
    return here.client_lock(owner)


class _NotShownError(EOFError):
    """An MFA prompt that never showed: the asker gave the request up, or its loop ended, first."""


class _Asking:
    """The loop that asked for an S3 request the loop of S3 requests runs, which asks the MFA
    code the request's credentials need on its own thread (`_prompted`), where a prompt on the
    daemon thread of the loop of S3 requests would get no Ctrl-C and be left reading with echo
    off as the process ends. Ctrl-C reaches only the main thread: there, `getpass` restores the
    terminal's echo as the interrupt ends the prompt, though under `asyncio.run` only the second
    Ctrl-C does, the first cancelling the main task while `getpass`'s read goes on. A prompt on
    any other thread (a worker's, a pool's, a daemon's) gets no Ctrl-C; on one the process does
    not wait for at its end, echo stays off if it ends at the prompt, else it comes back once
    the user presses Enter. The loop of S3 requests, and so every S3 request of the process,
    waits for the code; once the asking loop gave the request up before the prompt showed, no
    code is waited for. So a program whose asking thread blocks on a second S3 request while
    its first request's MFA prompt waits to run on that thread hangs every S3 request of the
    process: no Pivot caller blocks a loop's thread on an S3 request while that loop has one of
    its own outstanding."""

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop: asyncio.AbstractEventLoop = loop
        self._lock: threading.Lock = threading.Lock()
        self._answers: list[concurrent.futures.Future[str]] = []
        self._ended: bool = False

    def ask(self, prompt: str) -> str:
        """The code `prompt` asks for, asked on the asking loop's thread (`_prompt_for`);
        `_NotShownError` where the prompt never showed there."""
        answer = concurrent.futures.Future[str]()
        with self._lock:
            if self._ended:
                raise _NotShownError("the S3 request that needs an MFA code was given up")
            self._answers.append(answer)
        try:
            self.loop.call_soon_threadsafe(_prompt_for, answer, prompt)
        except RuntimeError as error:
            raise _NotShownError("the loop that asked for the S3 request has ended") from error
        try:
            return answer.result()
        except concurrent.futures.CancelledError as error:
            raise _NotShownError("the S3 request that needs an MFA code was given up") from error

    def end(self, _request: object) -> None:
        """The asking loop has the request's outcome, or gave it up: no code is waited for, but
        one a prompt already shows."""
        with self._lock:
            self._ended = True
            answers = list(self._answers)
        for answer in answers:
            answer.cancel()


_asking: contextvars.ContextVar[_Asking | None] = contextvars.ContextVar(
    "pivot_s3_asking", default=None
)


def _prompt_for(answer: concurrent.futures.Future[str], prompt: str) -> None:
    """On the asking loop's thread: give `answer` the code `getpass` reads for `prompt`, which
    the asker can no longer give up once it shows; where the prompt fails, fail `answer` with
    why, and let an interrupt go on there."""
    if not answer.set_running_or_notify_cancel():
        return
    try:
        code = getpass.getpass(prompt)
    except (KeyboardInterrupt, SystemExit):
        answer.set_exception(EOFError("the MFA prompt ended with no code"))
        raise
    except BaseException as error:  # noqa: BLE001 - only interrupts escape the callback
        answer.set_exception(error)
        return
    answer.set_result(code)


def _prompted(renewed: Callable[[], None], prompt: str) -> str:
    """The MFA code an assume-role profile's credentials need, botocore's prompter for each
    remote's session (`asked_on_the_asking_thread`): asked on the thread of the loop that asked
    for the S3 request (`_Asking`), here where none did. botocore allows one prompt for each
    resolution of a session's credentials, even one that never showed, so where the prompt never
    showed `renewed` gives the remote a new session first."""
    asking = _asking.get()
    if asking is None:
        return getpass.getpass(prompt)
    try:
        return asking.ask(prompt)
    except _NotShownError:
        renewed()
        raise


def asked_on_the_asking_thread(session: AioSession, renewed: Callable[[], None]) -> None:
    """Have `session` ask the MFA code of an assume-role profile through `_prompted`, with
    `renewed` replacing the remote's session where a prompt never showed. botocore takes a
    prompter only as it makes the provider, which aiobotocore makes with none, so the provider's
    own is replaced before the session first resolves credentials. A botocore whose provider
    keeps it under another name raises `RuntimeError`: setting the old name would change
    nothing, and every prompt would go back to the daemon thread of the loop of S3 requests."""
    resolver = session.get_component("credential_provider")
    assume_role = resolver.get_provider("assume-role")
    if "_prompter" not in vars(assume_role):
        raise RuntimeError(
            "botocore's assume-role provider keeps no `_prompter` here, so Pivot cannot ask an "
            + "MFA code on the thread that asked for the S3 request"
        )
    assume_role._prompter = functools.partial(_prompted, renewed)


async def run_on_s3_loop[T](make: Callable[[], Coroutine[object, object, T]]) -> T:
    """What the coroutine `make` makes gives, made only once this process's loop of S3 requests
    stands (`_s3_loop_here`) and run on it, whichever loop awaits it, which asks any MFA code the
    request needs (`_Asking`); a `RemoteError` where the loop of S3 requests cannot start or
    ended. A caller cancelled while it waits cancels the request, and its cancellation goes on
    only once the request ended: a download's staged file is removed, and no progress callback
    or result of the request comes, after it."""
    s3_loop = _s3_loop_here()
    caller = asyncio.get_running_loop()
    if caller is s3_loop.loop:
        return await make()
    asking = _Asking(caller)
    token = _asking.set(asking)
    try:
        request = s3_loop.run(make())
    finally:
        _asking.reset(token)
    request.outcome.add_done_callback(asking.end)
    outcome = asyncio.wrap_future(request.outcome)
    try:
        return await asyncio.shield(outcome)
    except asyncio.CancelledError:
        asking.end(None)
        request.cancel()
        while not outcome.done():
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.wait([outcome])
        raise
