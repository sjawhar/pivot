"""The process's one loop of S3 requests (`s3_loop`): a forked child's own loop, the end of the
process, a request with no loop to run on, and the hand-off of each request's MFA prompt to where
Pivot shows it (`prompts`), never the loop's own thread, the remote's session renewed where a
prompt left it without credentials, so a later request prompts again as a run's new remote does.
A pseudo-terminal stands for `/dev/tty` (`pseudo_terminal.Terminal`)."""

from __future__ import annotations

import _thread
import asyncio
import contextlib
import errno
import functools
import gc
import getpass
import inspect
import logging
import os
import signal
import sys
import threading
import time
import warnings
from typing import TYPE_CHECKING, Any, override

import aiobotocore.credentials
import aiobotocore.session
import anyio
import anyio.to_thread
import botocore.credentials
import botocore.exceptions
import pytest
from moto.sts import exceptions as sts_exceptions
from moto.sts import responses as sts_responses

from pivot import exceptions, reads
from pivot.executor import worker
from pivot.remote import keys, prompts, run_cache, s3_loop, storage
from tests.remote import moto_remote, pseudo_terminal

if TYPE_CHECKING:
    import pathlib
    import types
    from collections.abc import Callable, Coroutine, Iterator, Mapping

    from _typeshed import TraceFunction

# The MFA codes moto's STS refuses, or answers only once the test lets it (`_helper_sts`).
_REFUSED_CODE, _HELD_CODE = "000000", "222222"

# How long a row lets the S3 side wait for an MFA answer an interrupt should have settled
# (`pseudo_terminal.answers_bounded`), far past the second such a row takes
_ANSWER_BOUND_S = pseudo_terminal.ANSWER_BOUND_S
_UNSETTLED = (
    "an interrupt left the S3 request's MFA answer unsettled, so the request waited for it "
    + "until the row's bound"
)

# A role profile that assumes its role from `pivot-mfa`, whose role asks an MFA code.
_CHAINED_ROLE = """\
[profile pivot-chained]
role_arn = arn:aws:iam::123456789012:role/chained
source_profile = pivot-mfa
"""


def _helper_sts(monkeypatch: pytest.MonkeyPatch) -> threading.Event:
    """Have moto's STS refuse an assume-role call that gives the MFA code `_REFUSED_CODE`, as STS
    refuses a wrong code, and answer one that gives `_HELD_CODE` only once the event returned is
    set (or after 15 s); any other code it takes at once."""
    held = threading.Event()
    answered = sts_responses.TokenResponse.assume_role

    def assume_role(response: sts_responses.TokenResponse) -> object:
        code = response._get_param("TokenCode")
        if code == _REFUSED_CODE:
            raise sts_exceptions.STSClientError(
                "AccessDenied",
                "MultiFactorAuthentication failed with invalid MFA one time pass code.",
            )
        if code == _HELD_CODE:
            held.wait(15)
        return answered(response)

    monkeypatch.setattr(sts_responses.TokenResponse, "assume_role", assume_role)
    return held


def _helper_later_request(remote: storage.S3Remote) -> str:
    """Whether `remote` holds an object, asked on a thread named `later` that gets 15 s: `"ran"`
    where the request ran, its error where it failed."""
    outcome = list[str]()

    def later() -> None:
        try:
            asyncio.run(remote.exists("1" * 16))
        except exceptions.RemoteError as error:
            outcome.append(str(error))
        else:
            outcome.append("ran")

    thread = threading.Thread(target=later, name="later", daemon=True)
    thread.start()
    thread.join(15)
    return outcome[0] if outcome else "still running after 15 s"


# `getpass.getpass` as the standard library has it, before any row replaces it
_GETPASS = getpass.getpass


def _helper_prompter_at(
    terminal: pseudo_terminal.Terminal, asked_on: list[str], presses: int
) -> Callable[[str], str]:
    """The real `getpass.getpass` at `terminal`, recording each thread it is asked on, whose
    prompt the terminal's user answers (`pseudo_terminal.Terminal.user_at`): the first with
    `presses` Ctrl-Cs, each later one with a code."""

    def prompter(prompt: str) -> str:
        asked_on.append(threading.current_thread().name)
        terminal.user_at(prompt, presses if len(asked_on) == 1 else 0)
        return _GETPASS(prompt)

    return prompter


def _helper_users_at(
    terminal: pseudo_terminal.Terminal, presses: list[int], after: list[threading.Event]
) -> threading.Thread:
    """A thread, started, that once each of `after` is set (each gets 10 s) and 0.2 s more has a
    user at `terminal` answer the MFA prompts that show there in turn
    (`pseudo_terminal.Terminal.user_at`), one for each of `presses`: the first with `presses[0]`
    Ctrl-Cs, the next with `presses[1]`, and so on."""

    def users() -> None:
        for event in after:
            event.wait(10)
        time.sleep(0.2)
        for count in presses:
            terminal.user_at(moto_remote.MFA_PROMPT, count)

    launcher = threading.Thread(target=users, daemon=True)
    launcher.start()
    return launcher


def test_a_forked_child_opens_its_client_while_the_parent_holds_that_remotes_client_lock(
    moto_services: Mapping[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A parent request holds its remote's client lock while resolving credentials. A child
    forked then opens its own client of that remote before the parent lets its lock go."""
    parent_pid = os.getpid()
    opening, release = threading.Event(), threading.Event()
    remote = moto_remote.s3(moto_services, monkeypatch)

    async def credentials(_session: aiobotocore.session.AioSession) -> object:
        if os.getpid() == parent_pid:
            opening.set()
            while not release.is_set():
                await asyncio.sleep(0.01)
        return aiobotocore.credentials.AioCredentials("a", "b")

    monkeypatch.setattr(aiobotocore.session.AioSession, "get_credentials", credentials)
    errors = list[BaseException]()

    def request() -> None:
        try:
            asyncio.run(remote.exists("0" * 16))
        except BaseException as error:
            errors.append(error)

    parent = threading.Thread(target=request, daemon=True)
    parent.start()
    try:
        assert opening.wait(10)
        pid = os.fork()
        if pid == 0:
            code = 1
            try:
                signal.alarm(10)
                code = int(asyncio.run(remote.exists("1" * 16)))
            finally:
                os._exit(code)
        _, status = os.waitpid(pid, 0)
        child_exit = os.waitstatus_to_exitcode(status)
    finally:
        release.set()
        parent.join(10)

    assert child_exit == 0, "the child waited for the parent's client lock"
    assert not parent.is_alive()
    assert errors == []


@pytest.mark.parametrize("blocks", [False, True], ids=["awaits", "blocks-its-loop"])
def test_the_end_of_the_process_waits_for_no_stuck_s3_request(blocks: bool) -> None:
    """A loop of S3 requests (`s3_loop._S3Loop`) runs a request that never ends: one that awaits,
    which its cancel ends, or one that blocks the loop for 4 s, which no cancel reaches. Its
    close, as the process ends, returns within 3 s either way: the first request ended, the
    second still running. Once the second lets go of the loop, it is cancelled too and the loop
    closed, so no request is left pending in a loop that ended; each fails its caller with the
    `RemoteError` of S3 requests that ended, not a cancellation it never asked for."""
    stuck = asyncio.Event()
    running = threading.Event()

    async def read_forever() -> None:
        running.set()
        if blocks:
            time.sleep(4)
        await stuck.wait()

    requests = s3_loop._S3Loop()
    reading = requests.run(read_forever())
    assert running.wait(5)
    started = time.monotonic()
    requests.close()
    elapsed = time.monotonic() - started
    left = reading.outcome.done()
    closing = time.monotonic() + 10
    while not requests.loop.is_closed() and time.monotonic() < closing:
        time.sleep(0.05)

    assert elapsed < 3, elapsed
    assert left is not blocks
    assert requests.loop.is_closed(), "a request was left pending in the ended loop of S3 requests"
    assert str(reading.outcome.exception(0)) == "Pivot's S3 requests have ended: the process ends"


@pytest.mark.filterwarnings("error::pytest.PytestUnraisableExceptionWarning")
@pytest.mark.parametrize(
    ("ending", "failure"),
    [
        pytest.param(
            "thread-refused",
            "Pivot could not start the thread of its S3 requests: can't start new thread",
            id="thread-refused",
        ),
        pytest.param(
            "after-the-process-ended",
            "Pivot's S3 requests have ended: the process ends",
            id="after-the-process-ended",
        ),
    ],
)
def test_an_s3_request_with_no_loop_to_run_on_is_a_remote_error_and_leaves_no_descriptor_open(
    moto_services: Mapping[str, str], monkeypatch: pytest.MonkeyPatch, ending: str, failure: str
) -> None:
    """The system refuses the thread of the process's loop of S3 requests, or that loop ended as
    the process ends, which closed it: an object read fails with a `RemoteError` that says which,
    as a remote that cannot be reached does, which its callers handle (`status._object_bytes`,
    `run_cache`), not with the thread's own `RuntimeError`; no descriptor of a loop that could
    not start stays open, and no request's coroutine is left unawaited. A later read tries again
    where the thread was refused, and runs once the system gives it one; one after the end of the
    process fails as the first did."""
    remote = moto_remote.s3(
        moto_services, monkeypatch, lambda: aiobotocore.credentials.AioCredentials("a", "b")
    )
    ended = None
    if ending == "after-the-process-ended":
        ended = s3_loop._S3Loop()
        ended.close()
    monkeypatch.setattr(s3_loop, "_s3_loop", ended)
    opened = sorted(os.listdir("/proc/self/fd"))

    def refusing(_thread: threading.Thread) -> None:
        raise RuntimeError("can't start new thread")

    def later() -> str:
        try:
            asyncio.run(remote.read_batch({"1" * 16: keys.BytesReading()}))
        except exceptions.RemoteError as error:
            return str(error)
        return "ran"

    with warnings.catch_warnings(record=True) as emitted:
        warnings.simplefilter("always", RuntimeWarning)
        with monkeypatch.context() as refused:
            if ending == "thread-refused":
                refused.setattr(threading.Thread, "start", refusing)
            try:
                asyncio.run(remote.read_batch({"0" * 16: keys.BytesReading()}))
            except Exception as error:  # noqa: BLE001 - the error is the answer compared
                failed = (isinstance(error, exceptions.RemoteError), str(error))
            else:
                failed = (False, "ran")
            left_open = sorted(os.listdir("/proc/self/fd"))
        next_request = later()
        gc.collect()

    assert left_open == opened
    assert ended is None or ended.loop.is_closed()
    assert failed == (True, failure)
    assert next_request == ("ran" if ended is None else failure)
    assert [
        str(warning.message) for warning in emitted if "was never awaited" in str(warning.message)
    ] == []


@pytest.mark.usefixtures("terminal")
@pytest.mark.parametrize("ending", ["answered", "at-end-of-input", "os-error", "refused-by-sts"])
def test_an_mfa_code_is_asked_on_the_thread_that_asked_for_the_s3_request(
    tmp_path: pathlib.Path,
    moto_services: Mapping[str, str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    ending: str,
) -> None:
    """An assume-role profile asks an MFA code on the thread that requested S3. The answered case
    gives a code STS takes; the EOF case uses real `getpass` with no controlling terminal and
    stdin at EOF; another prompt raises `OSError`; another gives a code STS refuses. Each failure
    fails the request with its error, with no asyncio callback error logged beside it, and
    leaves the remote a new session, so a later request of it shows a prompt and runs; the
    answered request's session keeps its credentials, which the later request uses unasked. Each
    request gets 15 s. Where Pivot's prompter is not the one asked, botocore's own `getpass`
    reads at the pseudo-terminal (fixture `terminal`), never at the process's `/dev/tty`."""
    moto_remote.use_profile(tmp_path, monkeypatch, moto_remote.MFA_PROFILES, "pivot-mfa")
    _helper_sts(monkeypatch)
    asked_on = list[str]()
    prompt = getpass.getpass

    def prompter(text: str) -> str:
        asking = threading.current_thread().name
        asked_on.append(asking)
        if asking == "later" or ending == "answered":
            return "123456"
        if ending == "os-error":
            raise OSError(errno.EIO, "MFA input failed")
        return _REFUSED_CODE if ending == "refused-by-sts" else prompt(text)

    monkeypatch.setattr(getpass, "getpass", prompter)
    if ending == "at-end-of-input":
        pseudo_terminal.without_terminal(monkeypatch)
    remote = moto_remote.s3(moto_services, monkeypatch)
    ended = list[str]()

    def asks() -> None:
        asyncio.run(moto_remote.calls(lambda: remote.object_sizes(["0" * 16])))
        ended.append(threading.current_thread().name)

    expected_warning = (
        pytest.warns(getpass.GetPassWarning)
        if ending == "at-end-of-input"
        else contextlib.nullcontext()
    )
    with expected_warning:
        asker = threading.Thread(target=asks, name="asker", daemon=True)
        asker.start()
        asker.join(15)
    later = _helper_later_request(remote)
    failed_with = [
        type(record.exc_info[1])
        for record in caplog.records
        if record.name == "aiobotocore.credentials" and record.exc_info is not None
    ]

    assert (ended, later) == (["asker"], "ran")
    assert asked_on == (["asker"] if ending == "answered" else ["asker", "later"])
    assert (
        failed_with
        == {
            "answered": [],
            "at-end-of-input": [EOFError],
            "os-error": [OSError],
            "refused-by-sts": [botocore.exceptions.ClientError],
        }[ending]
    )
    assert [record.getMessage() for record in caplog.records if record.name == "asyncio"] == []


def test_a_failed_session_renewal_leaves_the_request_the_failure_of_its_own_prompt(
    tmp_path: pathlib.Path, moto_services: Mapping[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A remote's first MFA prompt reaches the end of its input, so the remote renews its
    session, and that renewal fails too (here the profile it reads is gone): the request fails
    for its prompt, `EOFError`, named by its type as its text is empty, with the renewal's error
    as that failure's context, not in its place."""
    moto_remote.use_profile(tmp_path, monkeypatch, moto_remote.MFA_PROFILES, "pivot-mfa")
    monkeypatch.setattr(getpass, "getpass", _helper_at_end_of_input)
    remote = moto_remote.s3(moto_services, monkeypatch)
    renewal = botocore.exceptions.ProfileNotFound(profile="pivot-mfa")

    def gone(_session: aiobotocore.session.AioSession) -> bool:
        raise renewal

    monkeypatch.setattr(s3_loop, "asks_mfa", gone)

    with pytest.raises(exceptions.RemoteConnectionError) as failed:
        asyncio.run(remote.exists("0" * 16))

    assert str(failed.value) == f"Cannot set up S3 access for {remote.url}: EOFError"
    assert isinstance(failed.value.__cause__, EOFError)
    assert failed.value.__cause__.__context__ is renewal


def test_ctrl_c_at_an_mfa_prompt_under_asyncio_run_on_the_main_thread(
    tmp_path: pathlib.Path,
    moto_services: Mapping[str, str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    terminal: pseudo_terminal.Terminal,
) -> None:
    """A command asks for an S3 request under `asyncio.run` on the main thread, and the
    request's credentials need an MFA code, asked on the main thread by `getpass` at a
    terminal (`pseudo_terminal.Terminal`). Ctrl-C comes twice at the prompt: the first cancels
    the main task while the read goes on, echo still off; the second raises `KeyboardInterrupt`
    in the read, where `getpass` restores the terminal's echo, then out of `asyncio.run` once
    the request, its prompt failed as interrupted, ended, with no failed refresh of its
    credentials logged. The prompt gave no code, so a later request of the remote, asked on
    another thread, shows a prompt there and runs within 15 s. An interrupt that left the answer
    unsettled fails the row past `_ANSWER_BOUND_S` (`pseudo_terminal.answers_bounded`), not by
    hanging."""
    moto_remote.use_profile(tmp_path, monkeypatch, moto_remote.MFA_PROFILES, "pivot-mfa")
    caplog.set_level(logging.WARNING, logger="aiobotocore.credentials")
    asked_on = list[str]()
    monkeypatch.setattr(getpass, "getpass", _helper_prompter_at(terminal, asked_on, 2))
    remote = moto_remote.s3(moto_services, monkeypatch)
    seen = list[str]()

    async def command() -> None:
        try:
            await remote.object_sizes(["0" * 16])
        except asyncio.CancelledError:
            seen.append("cancelled")
            raise

    started = pseudo_terminal.answers_bounded(monkeypatch)
    ended = list[str]()
    try:
        asyncio.run(command())
    except KeyboardInterrupt:
        ended.append("KeyboardInterrupt")
    except Exception as error:
        ended.append(repr(error))
    elapsed = time.monotonic() - started
    later = _helper_later_request(remote)
    failed_with = [
        record.exc_info[0]
        for record in caplog.records
        if record.name == "aiobotocore.credentials" and record.exc_info is not None
    ]

    assert ended == ["KeyboardInterrupt"], "the command did not end at the second Ctrl-C"
    assert elapsed < _ANSWER_BOUND_S, _UNSETTLED
    assert (terminal.at_ctrl_c(), seen) == (["echo off", "echo off", "echo on"], ["cancelled"])
    assert failed_with == [], "an interrupted MFA prompt was logged as a failed refresh"
    assert (asked_on, later) == (["MainThread", "later"], "ran")


def test_ctrl_c_at_an_mfa_prompt_on_a_loop_no_runner_cancels_leaves_no_s3_request_waiting(
    tmp_path: pathlib.Path,
    moto_services: Mapping[str, str],
    monkeypatch: pytest.MonkeyPatch,
    terminal: pseudo_terminal.Terminal,
) -> None:
    """A program runs its own loop on the main thread (`loop.run_until_complete`, not
    `asyncio.run`), whose S3 request asks an MFA code there. Ctrl-C at the prompt raises
    KeyboardInterrupt out of the loop, echo restored, and leaves the request's task pending: no
    runner cancels it, so only the prompt's own failure of the answer (`prompts.prompt_for`)
    ends the request. The loop of S3 requests goes on, so a later request of the remote, asked
    on another thread, shows a prompt and runs within `_ANSWER_BOUND_S`."""
    moto_remote.use_profile(tmp_path, monkeypatch, moto_remote.MFA_PROFILES, "pivot-mfa")
    asked_on = list[str]()
    monkeypatch.setattr(getpass, "getpass", _helper_prompter_at(terminal, asked_on, 1))
    remote = moto_remote.s3(moto_services, monkeypatch)
    loop = asyncio.new_event_loop()
    request = loop.create_task(remote.object_sizes(["0" * 16]))
    started = pseudo_terminal.answers_bounded(monkeypatch)
    try:
        with pytest.raises(KeyboardInterrupt):
            loop.run_until_complete(request)
        later = _helper_later_request(remote)
        elapsed = time.monotonic() - started
    finally:
        request.cancel()
        with contextlib.suppress(asyncio.CancelledError, exceptions.RemoteError):
            loop.run_until_complete(request)
        loop.close()

    assert elapsed < _ANSWER_BOUND_S, _UNSETTLED
    assert (terminal.at_ctrl_c(), asked_on, later) == (
        ["echo off", "echo on"],
        ["MainThread", "later"],
        "ran",
    )


def test_an_mfa_prompt_given_up_before_it_showed_leaves_a_later_request_its_prompt(
    tmp_path: pathlib.Path, moto_services: Mapping[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A program asks for an S3 request, whose credentials need an MFA code, on an event loop it
    then closes, giving the request up before the prompt can show on that loop's thread: the
    request waits for its remote's client lock, held here, until the loop closed. botocore allows
    one prompt for each resolution of a session's credentials, even one that never showed: the
    remote opens its later clients on a new session, so a later request of it, asked on another
    thread once the first one's refresh failed, gets its prompt there and runs. Each wait is at
    most 15 s."""
    moto_remote.use_profile(tmp_path, monkeypatch, moto_remote.MFA_PROFILES, "pivot-mfa")
    asked_on = list[str]()

    def prompter(_prompt: str) -> str:
        asked_on.append(threading.current_thread().name)
        return "123456"

    refused = threading.Event()

    class RefreshRefused(logging.Handler):
        @override
        def emit(self, record: logging.LogRecord) -> None:
            if record.getMessage().startswith("Refreshing temporary credentials failed"):
                refused.set()

    monkeypatch.setattr(getpass, "getpass", prompter)
    remote = moto_remote.s3(moto_services, monkeypatch)
    holding, released = threading.Event(), threading.Event()

    async def hold() -> None:
        async with s3_loop.client_lock(remote):
            holding.set()
            while not released.is_set():
                await asyncio.sleep(0.01)

    def gives_up() -> None:
        loop = asyncio.new_event_loop()
        loop.create_task(remote.object_sizes(["0" * 16]))
        loop.run_until_complete(asyncio.sleep(0))
        loop.close()

    credentials_log = logging.getLogger("aiobotocore.credentials")
    handler = RefreshRefused()
    credentials_log.addHandler(handler)
    holder = threading.Thread(
        target=lambda: asyncio.run(s3_loop.run_on_s3_loop(hold)), name="holder", daemon=True
    )
    try:
        holder.start()
        assert holding.wait(15)
        first = threading.Thread(target=gives_up, name="gives-up", daemon=True)
        first.start()
        first.join(15)
        released.set()
        holder.join(15)
        assert refused.wait(15)
        later = _helper_later_request(remote)
    finally:
        released.set()
        credentials_log.removeHandler(handler)
    # The task given up is destroyed pending, which asyncio logs: here, in this row's log
    gc.collect()

    assert (asked_on, later) == (["later"], "ran")


@pytest.mark.parametrize("prompt_state", ["queued", "showing"])
def test_a_cancelled_mfa_ask_settles_its_pending_answer_before_a_later_request(
    tmp_path: pathlib.Path,
    moto_services: Mapping[str, str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    prompt_state: str,
) -> None:
    """Cancellation drops a queued prompt but cannot interrupt getpass already showing on the
    asking thread; the code that prompt gives goes to STS, which here answers only once the
    caller ended, so the request is cancelled before any credentials came. Either way the caller
    ends cancelled, its request tasks end, and the remote is left a new session, so a later
    request shows a prompt and runs."""
    moto_remote.use_profile(tmp_path, monkeypatch, moto_remote.MFA_PROFILES, "pivot-mfa")
    sts_held = _helper_sts(monkeypatch)
    remote = moto_remote.s3(moto_services, monkeypatch)
    queued, showing, release, allow_prompt = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )
    asked_on = list[str]()
    outcomes = list[str]()
    pending = list[int]()
    controls = list[tuple[asyncio.AbstractEventLoop, asyncio.Task[object]]]()
    failed = list[BaseException]()

    def prompter(_prompt: str) -> str:
        asked_on.append(threading.current_thread().name)
        if threading.current_thread().name != "mfa-caller":
            return "123456"
        showing.set()
        release.wait(10)
        return _HELD_CODE

    monkeypatch.setattr(getpass, "getpass", prompter)
    if prompt_state == "queued":
        release.set()

    async def command() -> None:
        loop = asyncio.get_running_loop()
        request = asyncio.create_task(remote.object_sizes(["0" * 16]))
        controls.append((loop, request))
        if prompt_state == "queued":
            schedule = loop.call_soon_threadsafe

            def flagged(callback: Callable[..., object], *args: object, **kwargs: Any) -> object:
                if not queued.is_set():
                    queued.set()
                    allow_prompt.wait(10)
                return schedule(callback, *args, **kwargs)

            monkeypatch.setattr(loop, "call_soon_threadsafe", flagged)
            await asyncio.sleep(0)
            assert queued.wait(10)
            request.cancel()
            await asyncio.sleep(0)
            allow_prompt.set()
        try:
            await request
        except asyncio.CancelledError:
            outcomes.append("cancelled")
        pending.append(len(asyncio.all_tasks() - {asyncio.current_task()}))

    def caller() -> None:
        try:
            asyncio.run(command())
        except BaseException as error:
            failed.append(error)

    calling = threading.Thread(target=caller, name="mfa-caller", daemon=True)
    calling.start()
    try:
        if prompt_state == "showing":
            assert showing.wait(10)
            loop, request = controls[0]
            loop.call_soon_threadsafe(request.cancel)
            release.set()
        calling.join(10)
    finally:
        allow_prompt.set()
        release.set()
        calling.join(10)
        sts_held.set()
    later = _helper_later_request(remote)
    gc.collect()

    assert (calling.is_alive(), failed, outcomes, pending) == (False, [], ["cancelled"], [0])
    assert later == "ran"
    assert asked_on == (["later"] if prompt_state == "queued" else ["mfa-caller", "later"])
    assert [record.getMessage() for record in caplog.records if record.name == "asyncio"] == []


def _helper_interrupted_as_it_returns(asked_on: list[str], on: str) -> Callable[[str], str]:
    """A stand-in for `getpass.getpass` that records each thread it is asked on and gives a code;
    on the thread named `on`, a Ctrl-C lands as it returns, before the code reached the request:
    raised at the next line of its caller, as a signal raises between two lines, which reaches
    that caller only while its thread traces (`_helper_tracing`)."""

    def interrupted(frame: types.FrameType, event: str, _arg: object) -> object:
        if event == "line":
            frame.f_trace = None
            raise KeyboardInterrupt
        return interrupted

    def prompter(_prompt: str) -> str:
        asked_on.append(threading.current_thread().name)
        prompting = inspect.currentframe()
        if threading.current_thread().name == on and prompting is not None:
            caller = prompting.f_back
            assert caller is not None
            caller.f_trace = interrupted
        return "123456"

    return prompter


@contextlib.contextmanager
def _helper_tracing() -> Iterator[None]:
    """Trace this thread in this block, so a frame's own trace function gets its line events."""

    def untraced(_frame: types.FrameType, _event: str, _arg: object) -> None:
        return None

    previous = sys.gettrace()
    sys.settrace(untraced)
    try:
        yield
    finally:
        sys.settrace(previous)


def _helper_trace_target() -> str:
    return "traced"


def _helper_trace_interrupted() -> str:
    prompter = _helper_interrupted_as_it_returns([], threading.current_thread().name)
    code = prompter("MFA code: ")
    return code


@pytest.mark.parametrize(
    ("work", "ending"),
    [
        pytest.param(_helper_trace_target, contextlib.nullcontext(), id="normal"),
        pytest.param(
            _helper_trace_interrupted, pytest.raises(KeyboardInterrupt), id="trace-raises"
        ),
    ],
)
def test_tracing_helper_restores_recording_of_later_calls(
    work: Callable[[], str], ending: contextlib.AbstractContextManager[object]
) -> None:
    recorded = list[str]()

    def recording(frame: types.FrameType, event: str, _arg: object) -> TraceFunction | None:
        if frame.f_code is _helper_trace_target.__code__:
            recorded.append(event)
            return recording
        return None

    previous = sys.gettrace()
    sys.settrace(recording)
    try:
        with ending, _helper_tracing():
            work()
        recorded.clear()
        assert _helper_trace_target() == "traced"
    finally:
        sys.settrace(previous)

    assert recorded == ["call", "line", "return"]


def _helper_pool_threads_left() -> list[str]:
    """The name of each `ThreadPoolExecutor` thread still alive."""
    return [thread.name for thread in threading.enumerate() if "ThreadPool" in thread.name]


def _helper_run_cancelled(
    work: Coroutine[object, object, object], _left: list[Callable[[], None]]
) -> None:
    """Run `work` under `asyncio.run`, which cancels what is left of it as it ends."""
    asyncio.run(work)


def _helper_run_uncancelled(
    work: Coroutine[object, object, object], left: list[Callable[[], None]]
) -> None:
    """Run `work` on a loop of its own that nothing cancels, as a program's own
    `run_until_complete` runs it; what is left of it ends only once the row calls `left`."""
    loop = asyncio.new_event_loop()
    task = loop.create_task(work)

    def end() -> None:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError, exceptions.RemoteError):
            loop.run_until_complete(task)
        loop.close()

    left.append(end)
    loop.run_until_complete(task)


@pytest.mark.parametrize(
    "run",
    [
        pytest.param(_helper_run_cancelled, id="asyncio-run"),
        pytest.param(_helper_run_uncancelled, id="loop-nothing-cancels"),
    ],
)
def test_an_interrupt_as_an_mfa_prompt_returns_its_code_leaves_no_s3_request_waiting(
    tmp_path: pathlib.Path,
    moto_services: Mapping[str, str],
    monkeypatch: pytest.MonkeyPatch,
    run: Callable[[Coroutine[object, object, object], list[Callable[[], None]]], None],
) -> None:
    """A second Ctrl-C can land as the user presses Enter: after the prompt returned its code,
    before the code reached the S3 request (`_helper_interrupted_as_it_returns`), on the asking
    thread, whose loop ends with the interrupt: under `asyncio.run`, which cancels the asking
    task as it closes, or on a loop the program runs itself, which nothing cancels. The
    request's wait for the code ends either way, so the asking thread and the loop of S3
    requests both go on; no code reached the request, so a later request of the remote shows a
    prompt and runs, all within `_ANSWER_BOUND_S`. The loop of S3 requests is this row's own, as
    one left waiting would hang every later request."""
    moto_remote.use_profile(tmp_path, monkeypatch, moto_remote.MFA_PROFILES, "pivot-mfa")
    requests = s3_loop._S3Loop()
    monkeypatch.setattr(s3_loop, "_s3_loop", requests)
    asked_on = list[str]()
    monkeypatch.setattr(getpass, "getpass", _helper_interrupted_as_it_returns(asked_on, "asker"))
    remote = moto_remote.s3(moto_services, monkeypatch)
    raised = list[str]()
    left: list[Callable[[], None]] = []

    def asks() -> None:
        with _helper_tracing():
            try:
                run(remote.object_sizes(["0" * 16]), left)
            except BaseException as error:
                raised.append(type(error).__name__)

    asker = threading.Thread(target=asks, name="asker", daemon=True)
    started = pseudo_terminal.answers_bounded(monkeypatch)
    try:
        asker.start()
        asker.join(_ANSWER_BOUND_S)
        later = _helper_later_request(remote)
        elapsed = time.monotonic() - started
    finally:
        for end in left:
            end()
        requests.close()

    assert elapsed < _ANSWER_BOUND_S, _UNSETTLED
    assert (asker.is_alive(), raised) == (False, ["KeyboardInterrupt"])
    assert (asked_on, later) == (["asker", "later"], "ran")


def _helper_opened_and_asked(
    moto_services: Mapping[str, str], monkeypatch: pytest.MonkeyPatch
) -> str:
    """Why an S3 remote refused to open; else `"ran"` where a request of it ran, or what that
    request raised, by type and text."""
    try:
        remote = moto_remote.s3(moto_services, monkeypatch)
    except exceptions.RemoteConnectionError as error:
        return str(error)
    try:
        asyncio.run(remote.exists("0" * 16))
    except Exception as error:  # noqa: BLE001 - the row fails naming what the request raised
        return f"the request raised {type(error).__name__}: {error}"
    return "ran"


# What a request of a remote whose profile asks an MFA code raises where botocore's assume-role
# provider keeps its prompter under another name (`_helper_opened_and_asked`)
_NO_PROMPTER = (
    "the request raised RemoteConnectionError: Cannot set up S3 access for "
    + "s3://vr-relay-bucket/prefix: botocore's assume-role provider keeps no `_prompter` here, "
    + "so Pivot cannot show its MFA prompt where Ctrl-C reaches it"
)


@pytest.mark.parametrize(
    ("profile", "outcome"),
    [
        pytest.param("pivot-mfa", _NO_PROMPTER, id="mfa-role"),
        pytest.param("pivot-chained", _NO_PROMPTER, id="role-over-an-mfa-role"),
        pytest.param("pivot-source", "ran", id="keys"),
    ],
)
def test_a_botocore_whose_assume_role_provider_keeps_no_prompter_refuses_a_remote_that_asks_mfa(
    tmp_path: pathlib.Path,
    moto_services: Mapping[str, str],
    monkeypatch: pytest.MonkeyPatch,
    profile: str,
    outcome: str,
) -> None:
    """Pivot replaces the MFA prompter botocore's assume-role provider keeps as `_prompter`. A
    botocore that keeps it under another name (here `_mfa_prompter`) opens the remote but fails
    each request of it, naming why, as the request opens its client, where the remote's profile
    asks an MFA code (its role's, or that of the role it assumes its own from): setting the old
    name would change nothing, and every MFA prompt would go back to the daemon thread of the
    loop of S3 requests. A request of a remote whose profile asks none runs."""
    moto_remote.use_profile(
        tmp_path, monkeypatch, moto_remote.MFA_PROFILES + _CHAINED_ROLE, profile
    )
    made = botocore.credentials.AssumeRoleProvider.__init__

    def renamed(
        provider: botocore.credentials.AssumeRoleProvider, *args: Any, **kwargs: Any
    ) -> None:  # noqa: ANN401 - forwards botocore's own arguments
        made(provider, *args, **kwargs)
        attributes = vars(provider)
        attributes["_mfa_prompter"] = attributes.pop("_prompter")

    monkeypatch.setattr(botocore.credentials.AssumeRoleProvider, "__init__", renamed)

    assert _helper_opened_and_asked(moto_services, monkeypatch) == outcome


@pytest.mark.parametrize("ending", ["given-up-before-prompt", "sts-refused-code"])
def test_a_queued_client_uses_a_new_session_after_the_first_mfa_resolution_failed(
    tmp_path: pathlib.Path,
    moto_services: Mapping[str, str],
    monkeypatch: pytest.MonkeyPatch,
    ending: str,
) -> None:
    """Two callers ask for clients before the first one's initial credentials arrive. The first
    MFA attempt fails (its asking loop closed before the prompt, or STS refused its code), so
    the queued caller must open its client on the renewed session, prompt on its own thread and
    run. The first refresh is held before its prompt until the second caller asks for the lock;
    the second refresh starts only after the first failed, so no scheduling order can make the
    second caller supply the first one's code."""
    moto_remote.use_profile(tmp_path, monkeypatch, moto_remote.MFA_PROFILES, "pivot-mfa")
    _helper_sts(monkeypatch)
    remote = moto_remote.s3(moto_services, monkeypatch)
    entered, queued, closed, release, first_failed = (threading.Event() for _ in range(5))
    frozen = aiobotocore.credentials.AioDeferredRefreshableCredentials.get_frozen_credentials
    client_lock = s3_loop.client_lock
    openings = list[object]()
    prompts = list[str]()
    results = dict[str, str]()
    first_refresh = True

    def opening(owner: object) -> asyncio.Lock:
        openings.append(owner)
        if len(openings) >= 2:
            queued.set()
        return client_lock(owner)

    async def held(
        credentials: aiobotocore.credentials.AioDeferredRefreshableCredentials,
    ) -> object:
        nonlocal first_refresh
        first = first_refresh
        first_refresh = False
        if first:
            entered.set()
            gate = release
        else:
            gate = first_failed
        while not gate.is_set():
            await asyncio.sleep(0.01)
        try:
            return await frozen(credentials)
        finally:
            if first:
                first_failed.set()

    def prompter(_prompt: str) -> str:
        name = threading.current_thread().name
        prompts.append(name)
        return _REFUSED_CODE if name == "first" else "123456"

    monkeypatch.setattr(s3_loop, "client_lock", opening)
    monkeypatch.setattr(
        aiobotocore.credentials.AioDeferredRefreshableCredentials, "get_frozen_credentials", held
    )
    monkeypatch.setattr(getpass, "getpass", prompter)

    def request(name: str) -> None:
        try:
            asyncio.run(remote.exists(("0" if name == "first" else "1") * 16))
        except exceptions.RemoteError as error:
            results[name] = str(error)
        else:
            results[name] = "ran"

    def abandoned() -> None:
        loop = asyncio.new_event_loop()
        loop.create_task(remote.exists("0" * 16))
        loop.run_until_complete(asyncio.sleep(0))
        loop.close()
        closed.set()

    first = threading.Thread(
        target=abandoned if ending == "given-up-before-prompt" else lambda: request("first"),
        name="first",
        daemon=True,
    )
    second = threading.Thread(target=lambda: request("second"), name="second", daemon=True)
    try:
        first.start()
        if ending == "given-up-before-prompt":
            assert closed.wait(10)
        assert entered.wait(10)
        second.start()
        assert queued.wait(10)
    finally:
        release.set()
    first.join(15)
    second.join(15)
    gc.collect()

    assert (first.is_alive(), second.is_alive(), results.get("second")) == (False, False, "ran")
    assert prompts == (["second"] if ending == "given-up-before-prompt" else ["first", "second"])
    if ending == "sts-refused-code":
        assert "invalid MFA one time pass code" in results["first"]


@pytest.mark.parametrize("ending", ["code-entered", "two-ctrl-c"])
def test_a_read_under_a_running_loop_shows_its_mfa_prompt_on_the_thread_that_called(
    tmp_path: pathlib.Path,
    moto_services: Mapping[str, str],
    monkeypatch: pytest.MonkeyPatch,
    terminal: pseudo_terminal.Terminal,
    ending: str,
) -> None:
    """`reads.run_async` called synchronously from a coroutine under `asyncio.run` on the main
    thread, as `pivot.api.stage_decisions` is called in a notebook: the read runs on a thread of
    its own, but its MFA prompt shows on the main thread while `run_async` waits. With a code,
    the read runs. Of two Ctrl-Cs at the prompt, the first cancels the main task while the read
    goes on and the second ends it, echo restored, out of `asyncio.run`, with no thread left on
    the prompt and no pool thread left running; a later request of the remote asks again. An
    answer left unsettled fails the row past `_ANSWER_BOUND_S`, not by hanging."""
    moto_remote.use_profile(tmp_path, monkeypatch, moto_remote.MFA_PROFILES, "pivot-mfa")
    asked_on = list[str]()
    monkeypatch.setattr(
        getpass,
        "getpass",
        _helper_prompter_at(terminal, asked_on, 2 if ending == "two-ctrl-c" else 0),
    )
    remote = moto_remote.s3(moto_services, monkeypatch)
    held = list[bool]()

    async def calls_the_api() -> None:
        held.append(reads.run_async(lambda: remote.exists("0" * 16)))
        await asyncio.sleep(0)

    started = pseudo_terminal.answers_bounded(monkeypatch)
    if ending == "code-entered":
        asyncio.run(calls_the_api())
    else:
        with pytest.raises(KeyboardInterrupt):
            asyncio.run(calls_the_api())
    elapsed = time.monotonic() - started
    left = _helper_pool_threads_left()
    later = _helper_later_request(remote)

    assert elapsed < _ANSWER_BOUND_S, _UNSETTLED
    assert (asked_on[:1], left) == (["MainThread"], [])
    if ending == "code-entered":
        assert (held, asked_on, terminal.at_ctrl_c(), later) == ([False], ["MainThread"], [], "ran")
    else:
        assert (held, terminal.at_ctrl_c()) == ([], ["echo off", "echo off", "echo on"])
        assert (asked_on, later) == (["MainThread", "later"], "ran")


def test_a_request_the_api_forms_work_makes_after_its_waiters_second_ctrl_c_logs_nothing(
    tmp_path: pathlib.Path,
    moto_services: Mapping[str, str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    terminal: pseudo_terminal.Terminal,
) -> None:
    """`reads.run_async` called from a coroutine under `asyncio.run` on the main thread, its work
    making two requests one after the other, each on a remote of its own that asks an MFA code.
    Two Ctrl-Cs at the first prompt end the call, echo restored: the first request fails as
    stopped, and the second, made once the waiting thread shows no more prompts, fails as given
    up; nothing is logged at WARNING or above for either, and no pool thread is left. Each wait
    for an answer is bounded (`pseudo_terminal.answers_bounded`)."""
    moto_remote.use_profile(tmp_path, monkeypatch, moto_remote.MFA_PROFILES, "pivot-mfa")
    caplog.set_level(logging.WARNING)
    asked_on = list[str]()
    monkeypatch.setattr(getpass, "getpass", _helper_prompter_at(terminal, asked_on, 2))
    remotes = [moto_remote.s3(moto_services, monkeypatch) for _ in range(2)]
    failed = list[str]()

    async def two_requests() -> None:
        for remote in remotes:
            try:
                await remote.exists("0" * 16)
            except exceptions.RemoteError as error:
                failed.append(str(error))

    async def calls_the_api() -> None:
        reads.run_async(two_requests)
        await asyncio.sleep(0)

    started = pseudo_terminal.answers_bounded(monkeypatch)
    with pytest.raises(KeyboardInterrupt):
        asyncio.run(calls_the_api())
    elapsed = time.monotonic() - started

    assert elapsed < _ANSWER_BOUND_S, _UNSETTLED
    assert (asked_on, terminal.at_ctrl_c(), _helper_pool_threads_left()) == (
        ["MainThread"],
        ["echo off", "echo off", "echo on"],
        [],
    )
    assert [error.rsplit(": ", 1)[-1] for error in failed] == [
        "the credential prompt ended with no answer",
        "the request that a credential prompt asks for was given up",
    ]
    assert _helper_logged(caplog) == []


def test_a_stage_helpers_read_under_asyncio_run_ends_its_mfa_prompt_at_the_workers_ctrl_c(
    tmp_path: pathlib.Path,
    moto_services: Mapping[str, str],
    monkeypatch: pytest.MonkeyPatch,
    terminal: pseudo_terminal.Terminal,
) -> None:
    """A stage's helper under `asyncio.run` in a worker reads by hash (`reads.run_async` from a
    running loop): its MFA prompt shows on the stage's thread, where the worker's SIGINT handler
    (`worker._interrupt_stage`) raises the stop at the first Ctrl-C, ending the prompt with echo
    restored. An answer left unsettled fails the row past `_ANSWER_BOUND_S`, not by hanging."""
    moto_remote.use_profile(tmp_path, monkeypatch, moto_remote.MFA_PROFILES, "pivot-mfa")
    asked_on = list[str]()
    monkeypatch.setattr(getpass, "getpass", _helper_prompter_at(terminal, asked_on, 1))
    monkeypatch.setattr(worker._stop, "stage_running", True)
    monkeypatch.setattr(worker._stop, "interrupted", False)
    monkeypatch.setattr(worker._stop, "stop_requested", False)
    remote = moto_remote.s3(moto_services, monkeypatch)

    async def stage_helper() -> None:
        reads.run_async(lambda: remote.exists("0" * 16))

    handler = signal.signal(signal.SIGINT, worker._interrupt_stage)
    started = pseudo_terminal.answers_bounded(monkeypatch)
    try:
        with pytest.raises(worker.WorkerTerminated):
            asyncio.run(stage_helper())
    finally:
        signal.signal(signal.SIGINT, handler)
    elapsed = time.monotonic() - started
    left = _helper_pool_threads_left()

    assert elapsed < _ANSWER_BOUND_S, _UNSETTLED
    assert (asked_on, terminal.at_ctrl_c(), left) == (["MainThread"], ["echo off", "echo on"], [])


@pytest.mark.parametrize("ending", ["code-entered", "one-ctrl-c", "two-ctrl-c"])
def test_a_runs_settle_thread_reads_its_mfa_prompt_on_a_prompt_thread_of_its_own(
    tmp_path: pathlib.Path,
    moto_services: Mapping[str, str],
    monkeypatch: pytest.MonkeyPatch,
    terminal: pseudo_terminal.Terminal,
    ending: str,
) -> None:
    """A run's settle thread whose row read asks an MFA code: here `reads.run_async` on an
    `anyio.to_thread` thread under `anyio.run`, inside `prompts.on_the_main_loop`. The prompt
    reads at the terminal on a prompt thread of its own, and the SIGINT handler the program had
    is back once it ends. With a code, the read runs and the run's stop stays clear. The first
    Ctrl-C at the main thread ends the prompt, echo off while it read and on after, sets the
    run's stop and reaches asyncio's runner as a first Ctrl-C at no prompt does: the main task
    is cancelled, the read fails as having no code, and `anyio.run` raises KeyboardInterrupt. A
    second Ctrl-C during the unwinding ends it the same way. The settle thread, which
    `anyio.run` stops waiting for once its task is cancelled, ends within `_ANSWER_BOUND_S`: an
    answer left unsettled would keep it, and so the process's exit, waiting. A later request of
    the remote, on a thread of its own, asks with `getpass` there where the Ctrl-C left the
    remote no credentials."""
    moto_remote.use_profile(tmp_path, monkeypatch, moto_remote.MFA_PROFILES, "pivot-mfa")
    terminal.user_at(moto_remote.MFA_PROMPT, 0 if ending == "code-entered" else 1)
    remote = moto_remote.s3(moto_services, monkeypatch)
    settled = list[str]()
    stop = threading.Event()
    handlers = list[object]()
    ended = threading.Event()

    def settle() -> None:
        try:
            reads.run_async(lambda: remote.exists("0" * 16))
        except exceptions.RemoteError as error:
            settled.append(str(error))
        else:
            settled.append("ran")
        finally:
            ended.set()

    async def run() -> None:
        try:
            with prompts.on_the_main_loop(stop):
                await anyio.to_thread.run_sync(settle)
        finally:
            handlers.append(signal.getsignal(signal.SIGINT))
            if ending == "two-ctrl-c":
                _thread.interrupt_main()
                time.sleep(1)

    started = pseudo_terminal.answers_bounded(monkeypatch)
    if ending == "code-entered":
        anyio.run(run)
    else:
        with pytest.raises(KeyboardInterrupt):
            anyio.run(run)
    ended.wait(2 * _ANSWER_BOUND_S)
    elapsed = time.monotonic() - started
    if ending != "code-entered":
        terminal.user_at(moto_remote.MFA_PROMPT, 0)
    later = _helper_later_request(remote)

    assert elapsed < _ANSWER_BOUND_S, _UNSETTLED
    assert terminal.opened_on[:1] == ["pivot-credential-prompt"]
    assert [isinstance(handler, functools.partial) for handler in handlers] == [True]
    if ending == "code-entered":
        assert (settled, terminal.opened_on, terminal.at_ctrl_c(), later, stop.is_set()) == (
            ["ran"],
            ["pivot-credential-prompt"],
            [],
            "ran",
            False,
        )
    else:
        assert (terminal.at_ctrl_c(), terminal.opened_on, later, stop.is_set()) == (
            ["echo off", "echo on"],
            ["pivot-credential-prompt", "later"],
            "ran",
            True,
        )
        assert "the credential prompt ended with no answer" in settled[0]


def test_two_settles_that_need_one_remotes_mfa_code_share_one_prompt(
    tmp_path: pathlib.Path,
    moto_services: Mapping[str, str],
    monkeypatch: pytest.MonkeyPatch,
    terminal: pseudo_terminal.Terminal,
) -> None:
    """Two threads of a run read through one remote at once under its prompts
    (`prompts.on_the_main_loop`), and both reads need that remote's MFA code; a run's
    settles each read on a remote of their own, which
    `test_two_settles_on_remotes_of_their_own_ask_their_mfa_codes_in_turn`
    covers. One prompt shows at the terminal, its code typed only once both reads were asked;
    the code lets both reads finish. A prompt that never settles fails the row past
    `_ANSWER_BOUND_S`, not by hanging."""
    moto_remote.use_profile(tmp_path, monkeypatch, moto_remote.MFA_PROFILES, "pivot-mfa")
    reading = [threading.Event(), threading.Event()]
    users = _helper_users_at(terminal, [0], reading)
    remote = moto_remote.s3(moto_services, monkeypatch)
    settled = dict[str, str]()

    def settle(index: int) -> None:
        digest = str(index) * 16
        reading[index].set()
        try:
            reads.run_async(lambda: remote.exists(digest))
        except exceptions.RemoteError as error:
            settled[digest] = str(error)
        else:
            settled[digest] = "ran"

    async def run() -> None:
        with prompts.on_the_main_loop(threading.Event()):
            async with anyio.create_task_group() as settles:
                for index in (0, 1):
                    settles.start_soon(anyio.to_thread.run_sync, settle, index)

    started = pseudo_terminal.answers_bounded(monkeypatch)
    anyio.run(run)
    elapsed = time.monotonic() - started
    users.join(15)

    assert elapsed < _ANSWER_BOUND_S, _UNSETTLED
    assert (terminal.opened_on, terminal.at_ctrl_c(), settled) == (
        ["pivot-credential-prompt"],
        [],
        {"0" * 16: "ran", "1" * 16: "ran"},
    )


def _helper_row_read(
    remote: storage.S3Remote, objects: pathlib.Path, stop: threading.Event, ended: threading.Event
) -> str:
    """A run's settle read of a row on `remote` under the run's stop, as `settle._RemoteRows`
    makes it on the settle's thread (`reads.run_async`): the kind of miss it gives (`no_row`
    where its request ran), or `"RunStopped"` where the stop ended it. `ended` is set as the
    read's coroutine ends, on the thread whose loop ran it."""

    async def fetch() -> tuple[run_cache.RowHit | run_cache.RowMiss, list[str]]:
        try:
            return await run_cache.fetch_row(remote, "train", "0" * 64, [], objects, stop=stop)
        finally:
            ended.set()

    try:
        found, _ = reads.run_async(fetch)
    except exceptions.RunStopped:
        return "RunStopped"
    return found.kind if isinstance(found, run_cache.RowMiss) else "hit"


def _helper_loop_errors(errors: list[str]) -> None:
    """Have the running loop hand what its callbacks raise to `errors`, not to its log."""

    def handled(_loop: asyncio.AbstractEventLoop, context: dict[str, Any]) -> None:
        errors.append(f"{context['message']}: {context.get('exception')!r}")

    asyncio.get_running_loop().set_exception_handler(handled)


def _helper_logged(caplog: pytest.LogCaptureFixture) -> list[str]:
    """Each record at WARNING or above of aiobotocore, Pivot or asyncio, by logger and message."""
    return [
        f"{record.name}: {record.getMessage()}"
        for record in caplog.records
        if record.levelno >= logging.WARNING
        and record.name.partition(".")[0] in {"aiobotocore", "pivot", "asyncio"}
    ]


@pytest.mark.parametrize("ending", ["code-entered", "one-ctrl-c"])
def test_two_settles_on_remotes_of_their_own_ask_their_mfa_codes_in_turn(
    tmp_path: pathlib.Path,
    moto_services: Mapping[str, str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    terminal: pseudo_terminal.Terminal,
    ending: str,
) -> None:
    """Two stages settle at once on a run's threads, each reading its row on a remote of its
    own, as a run opens one for each row read (`settle._RemoteRows`), so each read asks its own
    MFA code at the terminal (`prompts.on_the_main_loop`), the second's request waiting on the
    loop of S3 requests while the first's prompt shows. With a code at each prompt, both prompts
    show in turn and both reads end with what the remote holds. One Ctrl-C at the first prompt,
    pressed once both reads were asked, ends the run as one at no prompt does: echo off while
    the prompt read and on after, the program's handler back and taking the Ctrl-C
    (`anyio.run` raises KeyboardInterrupt), the run's stop set, no second prompt shown, both
    reads ended by the stop (`exceptions.RunStopped`, so no settle reports a miss), nothing
    logged at WARNING or above and nothing handed to the loop's exception handler. Each wait
    for an answer is bounded (`pseudo_terminal.answers_bounded`)."""
    moto_remote.use_profile(tmp_path, monkeypatch, moto_remote.MFA_PROFILES, "pivot-mfa")
    caplog.set_level(logging.WARNING)
    # A read looks at the run's stop each second here, so the loop of S3 requests reaches the
    # second request's prompt before that read sees the stop, as it mostly does within 0.1 s
    monkeypatch.setattr(run_cache, "_STOP_POLL_SECONDS", 1.0)
    reading = [threading.Event(), threading.Event()]
    users = _helper_users_at(terminal, [0, 0] if ending == "code-entered" else [1], reading)
    remotes = [moto_remote.s3(moto_services, monkeypatch) for _ in reading]
    stop = threading.Event()
    settled = dict[int, str]()
    done = [threading.Event(), threading.Event()]
    handlers, errors = list[object](), list[str]()

    def settle(index: int) -> None:
        reading[index].set()
        try:
            settled[index] = _helper_row_read(
                remotes[index], tmp_path / "objects", stop, threading.Event()
            )
        finally:
            done[index].set()

    async def stops_once_cancelled() -> None:
        try:
            await anyio.sleep_forever()
        finally:
            stop.set()

    async def run() -> None:
        _helper_loop_errors(errors)
        try:
            with prompts.on_the_main_loop(stop):
                async with anyio.create_task_group() as running:
                    running.start_soon(stops_once_cancelled)
                    async with anyio.create_task_group() as settles:
                        for index in (0, 1):
                            settles.start_soon(anyio.to_thread.run_sync, settle, index)
                    running.cancel_scope.cancel()
        finally:
            handlers.append(signal.getsignal(signal.SIGINT))

    original = signal.getsignal(signal.SIGINT)
    started = pseudo_terminal.answers_bounded(monkeypatch)
    if ending == "code-entered":
        anyio.run(run)
    else:
        with pytest.raises(KeyboardInterrupt):
            anyio.run(run)
    for ended in done:
        ended.wait(2 * _ANSWER_BOUND_S)
    elapsed = time.monotonic() - started
    users.join(15)

    assert elapsed < _ANSWER_BOUND_S, _UNSETTLED
    if ending == "code-entered":
        assert (terminal.opened_on, terminal.at_ctrl_c()) == (
            ["pivot-credential-prompt"] * 2,
            [],
        )
        assert settled == {0: "no_row", 1: "no_row"}
    else:
        assert terminal.opened_on == ["pivot-credential-prompt"], (
            "a prompt showed after the Ctrl-C that stopped the run"
        )
        assert (terminal.at_ctrl_c(), settled, stop.is_set()) == (
            ["echo off", "echo on"],
            {0: "RunStopped", 1: "RunStopped"},
            True,
        )
    assert (errors, _helper_logged(caplog)) == ([], [])
    assert [isinstance(handler, functools.partial) for handler in handlers] == [True]
    assert signal.getsignal(signal.SIGINT) is original


def test_a_settles_mfa_prompt_queued_on_the_main_loop_as_the_runs_stop_is_set_never_shows(
    tmp_path: pathlib.Path,
    moto_services: Mapping[str, str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    terminal: pseudo_terminal.Terminal,
) -> None:
    """A settle's MFA prompt waits on the run's loop to be taken for the terminal while that
    loop is busy, and the run's stop is set meanwhile, as when the run ends on an error: the
    prompt never shows (nothing opens the terminal), the read ends stopped
    (`exceptions.RunStopped`), and nothing is logged at WARNING or above or handed to the loop's
    exception handler. Each wait for an answer is bounded (`pseudo_terminal.answers_bounded`)."""
    moto_remote.use_profile(tmp_path, monkeypatch, moto_remote.MFA_PROFILES, "pivot-mfa")
    caplog.set_level(logging.WARNING)
    remote = moto_remote.s3(moto_services, monkeypatch)
    stop, reading, asking, queued, done = (threading.Event() for _ in range(5))
    settled, errors = list[str](), list[str]()

    def settle() -> None:
        reading.set()
        try:
            assert asking.wait(10)
            settled.append(_helper_row_read(remote, tmp_path / "objects", stop, threading.Event()))
        finally:
            done.set()

    async def run() -> None:
        _helper_loop_errors(errors)
        loop = asyncio.get_running_loop()
        schedule = loop.call_soon_threadsafe

        def flagged(callback: Callable[..., object], *args: object, **kwargs: Any) -> object:
            handle = schedule(callback, *args, **kwargs)
            if getattr(callback, "__qualname__", None) == "_Terminal.ask":
                queued.set()
            return handle

        monkeypatch.setattr(loop, "call_soon_threadsafe", flagged)
        with prompts.on_the_main_loop(stop):
            async with anyio.create_task_group() as settles:
                settles.start_soon(anyio.to_thread.run_sync, settle)
                while not reading.is_set():
                    await anyio.sleep(0.01)
                # The loop is held from the read's start until the stop is set, so the prompt it
                # queues meanwhile runs only after
                asking.set()
                assert queued.wait(10)
                stop.set()

    started = pseudo_terminal.answers_bounded(monkeypatch)
    anyio.run(run)
    done.wait(2 * _ANSWER_BOUND_S)
    elapsed = time.monotonic() - started

    assert elapsed < _ANSWER_BOUND_S, _UNSETTLED
    assert terminal.opened_on == [], "a prompt queued before the run's stop showed after it"
    assert (settled, errors, _helper_logged(caplog)) == (["RunStopped"], [], [])


@pytest.mark.parametrize(
    ("route", "shown_on"),
    [
        pytest.param("main-loop", "pivot-credential-prompt", id="main-loop"),
        pytest.param("waiting-thread", "MainThread", id="waiting-thread"),
    ],
)
def test_a_row_read_stopped_while_its_mfa_prompt_shows_drops_the_code_that_prompt_gives(
    tmp_path: pathlib.Path,
    moto_services: Mapping[str, str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    route: str,
    shown_on: str,
) -> None:
    """A row read's stop is set while its MFA prompt shows on another thread than the one whose
    loop asked for it: a run's prompt thread (`prompts.on_the_main_loop`), where with no
    terminal `getpass` reads it and nothing wakes it, or the thread that waits for the work
    `reads.run_async` hands to a thread of its own. The read gives its request up from its own
    loop and ends stopped (`exceptions.RunStopped`) while the prompt still reads; the code the
    prompt then gives is dropped, with nothing raised where it shows, nothing logged at WARNING
    or above and nothing handed to a loop's exception handler, and a later request of the
    remote shows a prompt and runs. Each wait for an answer is bounded
    (`pseudo_terminal.answers_bounded`)."""
    moto_remote.use_profile(tmp_path, monkeypatch, moto_remote.MFA_PROFILES, "pivot-mfa")
    pseudo_terminal.without_terminal(monkeypatch)
    caplog.set_level(logging.WARNING)
    stop, ended, done = threading.Event(), threading.Event(), threading.Event()
    asked_on, settled, errors = list[str](), list[str](), list[str]()

    def prompter(_prompt: str) -> str:
        asked_on.append(threading.current_thread().name)
        if len(asked_on) == 1:
            stop.set()
            assert ended.wait(10)
        return "123456"

    monkeypatch.setattr(getpass, "getpass", prompter)
    remote = moto_remote.s3(moto_services, monkeypatch)

    def read() -> None:
        try:
            settled.append(_helper_row_read(remote, tmp_path / "objects", stop, ended))
        finally:
            done.set()

    async def waits() -> None:
        _helper_loop_errors(errors)
        read()

    async def settles() -> None:
        _helper_loop_errors(errors)
        with prompts.on_the_main_loop(stop):
            await anyio.to_thread.run_sync(read)

    started = pseudo_terminal.answers_bounded(monkeypatch)
    if route == "waiting-thread":
        asyncio.run(waits())
    else:
        anyio.run(settles)
    done.wait(2 * _ANSWER_BOUND_S)
    elapsed = time.monotonic() - started
    later = _helper_later_request(remote)

    assert elapsed < _ANSWER_BOUND_S, _UNSETTLED
    assert (settled, errors, _helper_logged(caplog)) == (["RunStopped"], [], [])
    assert (asked_on, later) == ([shown_on, "later"], "ran")


def _helper_at_end_of_input(_prompt: str) -> str:
    """A prompt that reaches the end of its input, as `getpass` does with no terminal and stdin
    at EOF."""
    raise EOFError


def _helper_refused_code(_prompt: str) -> str:
    """A prompt that gives a code STS refuses (`_helper_sts`)."""
    return _REFUSED_CODE


@pytest.mark.parametrize(
    ("prompter", "failed_with"),
    [
        pytest.param(_helper_at_end_of_input, EOFError, id="at-end-of-input"),
        pytest.param(_helper_refused_code, botocore.exceptions.ClientError, id="refused-by-sts"),
    ],
)
def test_a_settles_mfa_prompt_that_fails_on_its_own_is_logged_as_a_failed_refresh(
    tmp_path: pathlib.Path,
    moto_services: Mapping[str, str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    prompter: Callable[[str], str],
    failed_with: type[BaseException],
) -> None:
    """A settle's MFA prompt (`prompts.on_the_main_loop`), read here with no terminal through
    `getpass`, that fails on its own (it reaches the end of its input, or gives a code STS
    refuses) is no interrupt and no stop: aiobotocore's warning of the failed refresh is logged
    with its error, the read ends with the miss the failure makes, and the run's stop stays
    clear."""
    moto_remote.use_profile(tmp_path, monkeypatch, moto_remote.MFA_PROFILES, "pivot-mfa")
    pseudo_terminal.without_terminal(monkeypatch)
    _helper_sts(monkeypatch)
    caplog.set_level(logging.WARNING, logger="aiobotocore.credentials")
    monkeypatch.setattr(getpass, "getpass", prompter)
    remote = moto_remote.s3(moto_services, monkeypatch)
    stop = threading.Event()
    settled = list[str]()

    def settle() -> None:
        settled.append(_helper_row_read(remote, tmp_path / "objects", stop, threading.Event()))

    async def run() -> None:
        with prompts.on_the_main_loop(stop):
            await anyio.to_thread.run_sync(settle)

    started = pseudo_terminal.answers_bounded(monkeypatch)
    anyio.run(run)
    elapsed = time.monotonic() - started
    logged = [
        record.exc_info[0]
        for record in caplog.records
        if record.name == "aiobotocore.credentials" and record.exc_info is not None
    ]

    assert elapsed < _ANSWER_BOUND_S, _UNSETTLED
    assert (logged, settled, stop.is_set()) == ([failed_with], ["error"], False)


def test_an_interrupt_as_a_main_thread_prompt_returns_its_code_leaves_no_s3_request_waiting(
    tmp_path: pathlib.Path, moto_services: Mapping[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Ctrl-C landing as the user presses Enter, after the prompt returned its code and before
    the code reached the S3 request (`_helper_interrupted_as_it_returns`), on a prompt the main
    thread shows for a request another thread waits on: the thread `reads.run_async` waits for
    under `asyncio.run`. The interrupt ends the call, and the thread that read ends within
    `_ANSWER_BOUND_S`; a later request of the remote shows a prompt and runs. A run's settle
    prompt reads on a prompt thread of its own, which no interrupt reaches, so it has no such
    case (`tests/remote/test_prompts.py` holds its Ctrl-C)."""
    moto_remote.use_profile(tmp_path, monkeypatch, moto_remote.MFA_PROFILES, "pivot-mfa")
    asked_on = list[str]()
    ended = threading.Event()
    monkeypatch.setattr(
        getpass, "getpass", _helper_interrupted_as_it_returns(asked_on, "MainThread")
    )
    remote = moto_remote.s3(moto_services, monkeypatch)

    async def waits() -> None:
        try:
            reads.run_async(lambda: remote.exists("0" * 16))
        finally:
            ended.set()

    started = pseudo_terminal.answers_bounded(monkeypatch)
    with _helper_tracing(), pytest.raises(KeyboardInterrupt):
        asyncio.run(waits())
    ended.wait(2 * _ANSWER_BOUND_S)
    elapsed = time.monotonic() - started
    left = _helper_pool_threads_left()
    later = _helper_later_request(remote)

    assert elapsed < _ANSWER_BOUND_S, _UNSETTLED
    assert (asked_on, left, later) == (["MainThread", "later"], [], "ran")
