"""The process's one event loop of S3 requests, on a daemon thread of its own, that every
`storage.S3Remote` call opening a client runs on (`run_on_s3_loop`), whichever thread or loop asks
for it; the lock each remote opens its clients under there (`client_lock`); and the hand-off of the
MFA prompts their credentials ask for to where Pivot shows them (`prompts`), never that daemon
thread. It knows nothing of S3 objects."""

from __future__ import annotations

import asyncio
import atexit
import concurrent.futures
import contextlib
import contextvars
import getpass
import logging
import os
import threading
import weakref
from typing import TYPE_CHECKING

from pivot import exceptions
from pivot.remote import prompts

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine

    from aiobotocore.session import AioSession

# How long the end of the process waits for its S3 requests to stop (`_S3Loop.close`).
_S3_LOOP_CLOSE_S = 2.0

# The error of a request asked for, or still running, once the loop of S3 requests ended
_ENDED = "Pivot's S3 requests have ended: the process ends"


class _S3Loop:
    """Run this process's S3 requests on one event loop, whichever thread asks for them.

    Each remote opens clients under one lock (`client_lock`), and its refreshable credentials
    use locks on this loop too. Network waits let other requests run. An MFA prompt blocks this
    loop until the thread that shows it supplies the code, or the request is given up
    (`prompts.Asker`). Once the process ends, the loop accepts no more requests."""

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
                raise exceptions.RemoteError(_ENDED)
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
        pending in a loop that ended. A request cancelled here fails its caller with a
        `RemoteError` (`_Request`)."""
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
    cancelled (`run_on_s3_loop`). A request the loop's end cancelled, which its caller did not
    give up, fails with a `RemoteError`, as one asked for once the loop ended does: the caller
    was not cancelled, so a `CancelledError` would read as its own cancellation."""

    def __init__(self, loop: asyncio.AbstractEventLoop, work: Coroutine[object, object, T]) -> None:
        self.outcome: concurrent.futures.Future[T] = concurrent.futures.Future()
        self._loop: asyncio.AbstractEventLoop = loop
        self._task: asyncio.Task[T] | None = None
        self._given_up: bool = False
        loop.call_soon_threadsafe(self._start, work)

    def _start(self, work: Coroutine[object, object, T]) -> None:
        self._task = self._loop.create_task(work)
        self._task.add_done_callback(self._ended)

    def _ended(self, task: asyncio.Task[T]) -> None:
        if task.cancelled():
            if self._given_up:
                self.outcome.cancel()
            else:
                self.outcome.set_exception(exceptions.RemoteError(_ENDED))
        elif (error := task.exception()) is not None:
            self.outcome.set_exception(error)
        else:
            self.outcome.set_result(task.result())

    def cancel(self) -> None:
        """Cancel the task, from any thread; a loop that already closed cancelled it as it
        ended (`_S3Loop._serve`)."""
        self._given_up = True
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


def _kept(record: logging.LogRecord) -> bool:
    """Whether aiobotocore's credentials log keeps `record`: all but one whose error is a prompt
    an interrupt or a stop ended (`prompts.StoppedError`), which is the program stopping the
    request, not a failure of its credentials."""
    return not (record.exc_info and isinstance(record.exc_info[1], prompts.StoppedError))


logging.getLogger("aiobotocore.credentials").addFilter(_kept)

_asking: contextvars.ContextVar[prompts.Asker | None] = contextvars.ContextVar(
    "pivot_s3_asking", default=None
)


def _prompted(prompt: str) -> str:
    """The MFA code an assume-role profile's credentials need, on the loop of S3 requests, asked
    through the request's asker (`prompts.Asker`), here where none did. That loop, and so every
    S3 request of the process, waits while it is asked."""
    asking = _asking.get()
    return getpass.getpass(prompt) if asking is None else asking.ask(prompt)


def asks_mfa(session: AioSession) -> bool:
    """Whether resolving the credentials of the profile `session` uses asks an MFA code: that
    profile, or a role profile it assumes its role from, assumes a role with an MFA device. It
    reads the profile's configuration alone and builds none of botocore's credential providers;
    a profile missing from the configuration asks none here (AWS_PROFILE naming one fails as
    `aioboto3.Session` wraps the session, `storage.S3Remote._new_session`)."""
    profiles = session.full_config.get("profiles", {})
    name: str | None = session.get_config_variable("profile") or "default"
    seen = set[str]()
    while name is not None and name not in seen:
        profile = profiles.get(name, {})
        if "role_arn" not in profile:
            return False
        if "mfa_serial" in profile:
            return True
        seen.add(name)
        name = profile.get("source_profile")
    return False


def prompt_through_pivot(session: AioSession, asks: bool) -> None:
    """Have `session` ask the MFA code of an assume-role profile through `_prompted`, shown where
    Pivot shows a request's prompts (`prompts`); `asks` is whether its profile asks one
    (`asks_mfa`). botocore takes a prompter only as it makes the provider, which aiobotocore
    makes with none, so the provider's own is replaced before the session first resolves
    credentials, as a client of it opens on the loop of S3 requests: botocore builds its
    providers, and logs as it does, in the context of the request, where a run's row read keeps
    its libraries' records (`library_logs`), not as a command opens its remote. A botocore whose
    provider keeps the prompter under another name raises `RuntimeError` where the profile asks
    an MFA code: setting the old name would change nothing, and every prompt would show on the
    daemon thread of the loop of S3 requests, which no Ctrl-C reaches."""
    resolver = session.get_component("credential_provider")
    assume_role = resolver.get_provider("assume-role")
    if "_prompter" not in vars(assume_role):
        if asks:
            raise RuntimeError(
                "botocore's assume-role provider keeps no `_prompter` here, so Pivot cannot show "
                + "its MFA prompt where Ctrl-C reaches it"
            )
        return
    assume_role._prompter = _prompted


async def run_on_s3_loop[T](make: Callable[[], Coroutine[object, object, T]]) -> T:
    """What the coroutine `make` makes gives, made only once this process's loop of S3 requests
    stands (`_s3_loop_here`) and run on it, whichever loop awaits it, which asks any MFA code the
    request needs through its asker (`prompts.Asker`): shown where this context names
    (`prompts.where_shown`), else on this loop's thread; a `RemoteError` where the loop of S3
    requests cannot start or ended. A caller cancelled while it waits cancels the request, and
    its cancellation goes on only once the request ended: a download's staged file is removed,
    and no progress callback or result of the request comes, after it."""
    s3_loop = _s3_loop_here()
    caller = asyncio.get_running_loop()
    if caller is s3_loop.loop:
        return await make()

    def on_this_loop(answer: concurrent.futures.Future[str], prompt: str) -> None:
        caller.call_soon_threadsafe(prompts.prompt_for, answer, prompt)

    asking = prompts.Asker(prompts.where_shown() or on_this_loop)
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
        asking.end()
        request.cancel()
        while not outcome.done():
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.wait([outcome])
        if not outcome.cancelled():
            _ = outcome.exception()
        raise
