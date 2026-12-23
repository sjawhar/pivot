"""The process's one event loop of S3 requests, on a daemon thread of its own, that every
`storage.S3Remote` call opening a client runs on (`run_on_s3_loop`), whichever thread or loop asks
for it; the lock each remote opens its clients under there (`client_lock`); and the relay of the
MFA prompts their credentials ask for to a thread that takes Ctrl-C where one waits for the
request: the thread that asked for it, the thread that waits for that one (`asked_while_waiting`),
or the main thread's loop (`prompts_on_the_main_loop`). It knows nothing of S3 objects."""

from __future__ import annotations

import asyncio
import atexit
import concurrent.futures
import contextlib
import contextvars
import getpass
import os
import queue
import signal
import threading
import weakref
from typing import TYPE_CHECKING

from pivot import exceptions

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine, Iterator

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


type _Show = Callable[[concurrent.futures.Future[str], str], object]
"""Shows the prompt for an answer on the thread that takes it (`_prompt_for`), from any thread;
`RuntimeError` where that thread takes prompts no more."""


class _Asking:
    """The asker of an S3 request the loop of S3 requests runs, which asks the MFA code the
    request's credentials need on a thread that can take Ctrl-C (`_prompted`): a prompt on the
    daemon thread of the loop of S3 requests would get no Ctrl-C and be left reading with echo
    off as the process ends. It shows on the thread of the loop that asked, or on the thread
    that waits for that loop's thread (`asked_while_waiting`), or on the main thread's loop
    (`prompts_on_the_main_loop`). Ctrl-C reaches only the main thread: there, `getpass` restores
    the terminal's echo as the interrupt ends the prompt, though under `asyncio.run` only the
    second Ctrl-C does, the first cancelling the main task while `getpass`'s read goes on. A
    prompt on any other thread gets no Ctrl-C; on one the process does not wait for at its end,
    echo stays off if it ends at the prompt, else it comes back once the user presses Enter. The
    loop of S3 requests, and so every S3 request of the process, waits for the code; once the
    asker gave the request up before the prompt showed, or an interrupt ended the prompt before
    it gave its code, no code is waited for. So a program whose asking thread blocks on a second
    S3 request while its first request's MFA prompt waits to run on that thread hangs every S3
    request of the process: no Pivot caller blocks a loop's thread on an S3 request while that
    loop has one of its own outstanding."""

    def __init__(self, show: _Show) -> None:
        self._show: _Show = show
        self._lock: threading.Lock = threading.Lock()
        self._answers: list[concurrent.futures.Future[str]] = []
        self._ended: bool = False

    def ask(self, prompt: str) -> str:
        """The code `prompt` asks for, asked on the thread that shows the prompt
        (`_prompt_for`); `_NotShownError` where the prompt never showed there."""
        answer = concurrent.futures.Future[str]()
        with self._lock:
            if self._ended:
                raise _NotShownError("the S3 request that needs an MFA code was given up")
            self._answers.append(answer)
        try:
            self._show(answer, prompt)
        except RuntimeError as error:
            raise _NotShownError("the thread that shows the prompt takes it no more") from error
        try:
            return answer.result()
        except concurrent.futures.CancelledError as error:
            raise _NotShownError("the S3 request that needs an MFA code was given up") from error

    def end(self, _request: object) -> None:
        """The asker has the request's outcome, or gave it up: no code is waited for but one a
        prompt is showing. It runs on the thread that shows the prompts, or once the request
        ended, which a prompt still showing keeps from happening; so an answer still running
        there belongs to a prompt an interrupt ended before it gave its code, and nothing else
        would ever end it."""
        with self._lock:
            self._ended = True
            answers = list(self._answers)
        for answer in answers:
            if not answer.cancel() and not answer.done():
                answer.set_exception(EOFError("the MFA prompt ended with no code"))


_asking: contextvars.ContextVar[_Asking | None] = contextvars.ContextVar(
    "pivot_s3_asking", default=None
)

# Where the prompts of S3 requests made in this context show, where not on the thread of the
# loop that asked for them (`run_on_s3_loop`)
_shown_by: contextvars.ContextVar[_Show | None] = contextvars.ContextVar(
    "pivot_s3_prompts_shown_by", default=None
)


def _prompt_for(answer: concurrent.futures.Future[str], prompt: str) -> None:
    """On the thread that shows the prompt: give `answer` the code `getpass` reads for `prompt`,
    which the asker can no longer give up once it shows; where the prompt fails, fail `answer`
    with why, and let an interrupt go on there. An interrupt after the prompt returned leaves
    `answer` to the end of what showed it: the asker's (`_Asking.end`), the waiting thread's
    (`_Waiter.end`) or the main loop's prompt (`_prompt_taking_the_interrupt`)."""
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


def _prompt_taking_the_interrupt(answer: concurrent.futures.Future[str], prompt: str) -> None:
    """On the main thread: `_prompt_for`, where the first Ctrl-C ends the read with the
    terminal's echo restored and then reaches the handler the program had installed, as a
    Ctrl-C at no prompt would. That handler may only note the interrupt for the loop this runs
    on (asyncio's runner cancels its main task), which a prompt blocking that loop would keep
    reading through. An answer the interrupt left running, landing after `getpass` returned,
    fails here: its asker waits on another thread, whose end this interrupt never reaches. A
    disposition the program does not handle in Python is left as it is."""
    handler = signal.getsignal(signal.SIGINT)
    if not callable(handler):
        _prompt_for(answer, prompt)
        return
    signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        _prompt_for(answer, prompt)
    except KeyboardInterrupt:
        interrupted = True
        if not answer.done():
            answer.set_exception(EOFError("the MFA prompt ended with no code"))
    else:
        interrupted = False
    finally:
        signal.signal(signal.SIGINT, handler)
    if interrupted:
        handler(signal.SIGINT, None)


@contextlib.contextmanager
def prompts_on_the_main_loop() -> Iterator[None]:
    """In this block, on the main thread's running loop: the MFA prompts of S3 requests made in
    its context, from threads it hands work to included, show on that loop
    (`_prompt_taking_the_interrupt`), where the first Ctrl-C ends them. Off the main thread it
    changes nothing."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    loop = asyncio.get_running_loop()

    def show(answer: concurrent.futures.Future[str], prompt: str) -> None:
        loop.call_soon_threadsafe(_prompt_taking_the_interrupt, answer, prompt)

    token = _shown_by.set(show)
    try:
        yield
    finally:
        _shown_by.reset(token)


class _Waiter:
    """A thread that waits for work it handed to a thread of its own (`asked_while_waiting`):
    the MFA prompts of that work's S3 requests show on it while it waits (`wait`), under its own
    handling of Ctrl-C, as they would had the work run there."""

    def __init__(self) -> None:
        self._lock: threading.Lock = threading.Lock()
        self._asked: queue.SimpleQueue[tuple[concurrent.futures.Future[str], str] | None] = (
            queue.SimpleQueue()
        )
        self._answers: list[concurrent.futures.Future[str]] = []
        self._ended: bool = False

    def _show(self, answer: concurrent.futures.Future[str], prompt: str) -> None:
        with self._lock:
            if self._ended:
                raise RuntimeError("the thread that waited for the S3 request waits no more")
            self._answers.append(answer)
            self._asked.put((answer, prompt))

    def run[T](self, work: Callable[[], T]) -> T:
        """What `work` gives, run on the thread it was handed to, its S3 requests' prompts shown
        on this waiter."""
        token = _shown_by.set(self._show)
        try:
            return work()
        finally:
            _shown_by.reset(token)

    def wait[T](self, done: concurrent.futures.Future[T]) -> T:
        """What `done` gives, showing each prompt asked meanwhile on this thread."""
        done.add_done_callback(lambda _done: self._asked.put(None))
        while (asked := self._asked.get()) is not None:
            _prompt_for(*asked)
        return done.result()

    def end(self) -> None:
        """Show no more prompts: one waiting fails as given up, and one an interrupt ended
        before it gave its code fails as ended (`_Asking.end`)."""
        with self._lock:
            self._ended = True
            answers = list(self._answers)
        for answer in answers:
            if not answer.cancel() and not answer.done():
                answer.set_exception(EOFError("the MFA prompt ended with no code"))


@contextlib.contextmanager
def asked_while_waiting() -> Iterator[_Waiter]:
    """A waiter for work this thread hands to a thread of its own (`_Waiter`): run the work
    with `run`, wait for it with `wait`. As the block ends, however it ends, the waiter shows
    no more prompts, so the work's S3 requests wait for none this thread no longer reads."""
    waiter = _Waiter()
    try:
        yield waiter
    finally:
        waiter.end()


def _prompted(prompt: str) -> str:
    """The MFA code an assume-role profile's credentials need, asked through the request's
    asker (`_Asking`), here where none did."""
    asking = _asking.get()
    return getpass.getpass(prompt) if asking is None else asking.ask(prompt)


def _asks_mfa(session: AioSession) -> bool:
    """Whether resolving the credentials of the profile `session` uses asks an MFA code: that
    profile, or a role profile it assumes its role from, assumes a role with an MFA device."""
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


def asked_on_the_asking_thread(session: AioSession) -> bool:
    """Have `session` ask the MFA code of an assume-role profile through `_prompted`, and give
    whether its profile asks one (`_asks_mfa`). botocore takes a prompter only as it makes the
    provider, which aiobotocore makes with none, so the provider's own is replaced before the
    session first resolves credentials. A botocore whose provider keeps it under another name
    raises `RuntimeError` where the profile asks an MFA code: setting the old name would change
    nothing, and every prompt would go back to the daemon thread of the loop of S3 requests."""
    asks = _asks_mfa(session)
    resolver = session.get_component("credential_provider")
    assume_role = resolver.get_provider("assume-role")
    if "_prompter" not in vars(assume_role):
        if asks:
            raise RuntimeError(
                "botocore's assume-role provider keeps no `_prompter` here, so Pivot cannot ask "
                + "an MFA code on the thread that asked for the S3 request"
            )
        return False
    assume_role._prompter = _prompted
    return asks


async def run_on_s3_loop[T](make: Callable[[], Coroutine[object, object, T]]) -> T:
    """What the coroutine `make` makes gives, made only once this process's loop of S3 requests
    stands (`_s3_loop_here`) and run on it, whichever loop awaits it, which asks any MFA code the
    request needs (`_Asking`): on the thread this context names (`_shown_by`), else this loop's;
    a `RemoteError` where the loop of S3 requests cannot start or ended. A caller cancelled while
    it waits cancels the request, and its cancellation goes on only once the request ended: a
    download's staged file is removed, and no progress callback or result of the request comes,
    after it."""
    s3_loop = _s3_loop_here()
    caller = asyncio.get_running_loop()
    if caller is s3_loop.loop:
        return await make()

    def on_this_loop(answer: concurrent.futures.Future[str], prompt: str) -> None:
        caller.call_soon_threadsafe(_prompt_for, answer, prompt)

    asking = _Asking(_shown_by.get() or on_this_loop)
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
        if not outcome.cancelled():
            _ = outcome.exception()
        raise
