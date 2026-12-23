"""The process's one loop of S3 requests (`s3_loop`): a forked child's own loop, the end of the
process, a request with no loop to run on, and the relay of each request's MFA prompt to the
thread that asked for it, the remote's session renewed where a prompt left it without
credentials, so a later request prompts again as a run's new remote does."""

from __future__ import annotations

import _thread
import asyncio
import concurrent.futures
import contextlib
import errno
import functools
import gc
import getpass
import inspect
import io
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
from pivot.remote import keys, s3_loop, storage
from tests.remote import test_s3_object_reads as object_reads

if TYPE_CHECKING:
    import pathlib
    import types
    from collections.abc import Callable, Mapping

# The MFA codes moto's STS refuses, or answers only once the test lets it (`_helper_sts`).
_REFUSED_CODE, _HELD_CODE = "000000", "222222"

# How long a row lets the S3 side wait for an MFA answer an interrupt should have settled
# (`_helper_answers_bounded`), far past the second such a row takes
_ANSWER_BOUND_S = 10.0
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


def _helper_answers_bounded(monkeypatch: pytest.MonkeyPatch) -> float:
    """Bound each wait for a future's result that names no timeout, the S3 side's wait for an
    MFA answer among them (`s3_loop._Asking.ask`), to `_ANSWER_BOUND_S`, and return when the
    bound starts: a row whose interrupt leaves the answer unsettled ends past the bound, its
    request failed, instead of waiting for the answer for ever and keeping the process from
    exiting."""
    result = concurrent.futures.Future.result

    def bounded(self: concurrent.futures.Future[object], timeout: float | None = None) -> object:
        return result(self, _ANSWER_BOUND_S if timeout is None else timeout)

    monkeypatch.setattr(concurrent.futures.Future, "result", bounded)
    return time.monotonic()


def test_a_forked_child_opens_its_client_while_the_parent_holds_that_remotes_client_lock(
    moto_services: Mapping[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A parent request holds its remote's client lock while resolving credentials. A child
    forked then opens its own client of that remote before the parent lets its lock go."""
    parent_pid = os.getpid()
    opening, release = threading.Event(), threading.Event()
    remote = object_reads._helper_s3(moto_services, monkeypatch)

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
    close, as the process ends, returns within 3 s either way: the first request cancelled, the
    second still running. Once the second lets go of the loop, it is cancelled too and the loop
    closed, so no request is left pending in a loop that ended."""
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
    left = (reading.outcome.cancelled(), reading.outcome.done())
    closing = time.monotonic() + 10
    while not requests.loop.is_closed() and time.monotonic() < closing:
        time.sleep(0.05)

    assert elapsed < 3, elapsed
    assert left == ((False, False) if blocks else (True, True))
    assert (reading.outcome.cancelled(), requests.loop.is_closed()) == (True, True), (
        "a request was left pending in the ended loop of S3 requests"
    )


@pytest.mark.filterwarnings("error::pytest.PytestUnraisableExceptionWarning")
@pytest.mark.parametrize("ending", ["thread-refused", "after-the-process-ended"])
def test_an_s3_request_with_no_loop_to_run_on_is_a_remote_error_and_leaves_no_descriptor_open(
    moto_services: Mapping[str, str], monkeypatch: pytest.MonkeyPatch, ending: str
) -> None:
    """The system refuses the thread of the process's loop of S3 requests, or that loop ended as
    the process ends, which closed it: an object read fails with a `RemoteError`, as a remote
    that cannot be reached does, which its callers handle (`status._object_bytes`, `run_cache`),
    no descriptor of a loop that could not start stays open, and no request's coroutine is left
    unawaited. A later read tries again where the thread was refused, and runs once the system
    gives it one; one after the end of the process fails as the first did."""
    remote = object_reads._helper_s3(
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
            with pytest.raises(exceptions.RemoteError) as failed:
                asyncio.run(remote.read_batch({"0" * 16: keys.BytesReading()}))
            left_open = sorted(os.listdir("/proc/self/fd"))
        failed_message = str(failed.value)
        del failed
        next_request = later()
        gc.collect()

    assert left_open == opened
    assert ended is None or ended.loop.is_closed()
    assert "S3 requests" in failed_message
    assert next_request == ("ran" if ended is None else failed_message)
    assert [
        str(warning.message) for warning in emitted if "was never awaited" in str(warning.message)
    ] == []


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
    request gets 15 s."""
    object_reads._helper_profile(tmp_path, monkeypatch, object_reads._MFA_PROFILES, "pivot-mfa")
    _helper_sts(monkeypatch)
    asked_on = list[str]()
    prompt = getpass.getpass
    opened = os.open

    def without_tty(
        path: str | bytes | os.PathLike[str], flags: int, *args: Any, **kwargs: Any
    ) -> int:
        if path == "/dev/tty":
            raise OSError(errno.ENXIO, "No controlling terminal")
        return opened(path, flags, *args, **kwargs)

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
        monkeypatch.setattr(os, "open", without_tty)
        monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    remote = object_reads._helper_s3(moto_services, monkeypatch)
    ended = list[str]()

    def asks() -> None:
        asyncio.run(object_reads._helper_calls(lambda: remote.object_sizes(["0" * 16])))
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


def test_ctrl_c_at_an_mfa_prompt_under_asyncio_run_on_the_main_thread(
    tmp_path: pathlib.Path,
    moto_services: Mapping[str, str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A command asks for an S3 request under `asyncio.run` on the main thread, and the
    request's credentials need an MFA code, asked on the main thread (`getpass.getpass`, here a
    stand-in whose read, as `getpass`'s, goes on after a signal whose handler returns). Ctrl-C
    comes twice at the prompt (`_thread.interrupt_main`): the first cancels the main task while
    the read goes on; the second raises `KeyboardInterrupt` in the read, where `getpass`
    restores the terminal's echo, then out of `asyncio.run` once the request, its prompt failed
    with `EOFError`, ended. The prompt gave no code, so a later request of the remote, asked on
    another thread, shows a prompt there and runs within 15 s. An interrupt that left the answer
    unsettled fails the row past `_ANSWER_BOUND_S` (`_helper_answers_bounded`), not by hanging."""
    object_reads._helper_profile(tmp_path, monkeypatch, object_reads._MFA_PROFILES, "pivot-mfa")
    caplog.set_level(logging.WARNING, logger="aiobotocore.credentials")
    reads = list[str]()
    asked_on = list[str]()

    def prompter(_prompt: str) -> str:
        if threading.current_thread() is not threading.main_thread():
            asked_on.append(threading.current_thread().name)
            return "123456"
        try:
            while True:
                reads.append("read")
                if len(reads) <= 2:
                    _thread.interrupt_main()
                time.sleep(0.1)
        finally:
            reads.append("echo restored")

    monkeypatch.setattr(getpass, "getpass", prompter)
    remote = object_reads._helper_s3(moto_services, monkeypatch)
    seen = list[str]()

    async def command() -> None:
        try:
            await remote.object_sizes(["0" * 16])
        except asyncio.CancelledError:
            seen.append("cancelled")
            raise

    started = _helper_answers_bounded(monkeypatch)
    with pytest.raises(KeyboardInterrupt):
        asyncio.run(command())
    elapsed = time.monotonic() - started
    later = _helper_later_request(remote)
    failed_with = [
        record.exc_info[0]
        for record in caplog.records
        if record.name == "aiobotocore.credentials" and record.exc_info is not None
    ]

    assert elapsed < _ANSWER_BOUND_S, _UNSETTLED
    assert (reads, seen) == (["read", "read", "echo restored"], ["cancelled"])
    assert failed_with[:1] == [EOFError]
    assert (asked_on, later) == (["later"], "ran")


def test_ctrl_c_at_an_mfa_prompt_on_a_loop_no_runner_cancels_leaves_no_s3_request_waiting(
    tmp_path: pathlib.Path, moto_services: Mapping[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A program runs its own loop on the main thread (`loop.run_until_complete`, not
    `asyncio.run`), whose S3 request asks an MFA code there. Ctrl-C at the prompt raises
    KeyboardInterrupt out of the loop, echo restored, and leaves the request's task pending: no
    runner cancels it, so only the prompt's own failure of the answer (`s3_loop._prompt_for`)
    ends the request. The loop of S3 requests goes on, so a later request of the remote, asked
    on another thread, shows a prompt and runs within `_ANSWER_BOUND_S`."""
    object_reads._helper_profile(tmp_path, monkeypatch, object_reads._MFA_PROFILES, "pivot-mfa")
    asked_on, read = list[str](), list[str]()
    monkeypatch.setattr(getpass, "getpass", _helper_main_thread_prompter(asked_on, read, 1))
    remote = object_reads._helper_s3(moto_services, monkeypatch)
    loop = asyncio.new_event_loop()
    request = loop.create_task(remote.object_sizes(["0" * 16]))
    started = _helper_answers_bounded(monkeypatch)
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
    assert (asked_on, read, later) == (["MainThread", "later"], ["read", "echo restored"], "ran")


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
    object_reads._helper_profile(tmp_path, monkeypatch, object_reads._MFA_PROFILES, "pivot-mfa")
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
    remote = object_reads._helper_s3(moto_services, monkeypatch)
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
    object_reads._helper_profile(tmp_path, monkeypatch, object_reads._MFA_PROFILES, "pivot-mfa")
    sts_held = _helper_sts(monkeypatch)
    remote = object_reads._helper_s3(moto_services, monkeypatch)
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


def test_an_interrupt_as_an_mfa_prompt_returns_its_code_leaves_no_s3_request_waiting(
    tmp_path: pathlib.Path, moto_services: Mapping[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second Ctrl-C can land as the user presses Enter: after the prompt returned its code,
    before the code reached the S3 request (here raised at the next line of the prompt's caller
    on the asking thread, as a signal raises between two lines). The asking loop ends, and
    `asyncio.run` cancels the asking task as it closes, which ends the request's wait for the
    code, so the asking thread and the loop of S3 requests both go on, each within 10 s; no code
    reached the request, so a later request of the remote shows a prompt and runs. The loop of
    S3 requests is this row's own, as one left waiting would hang every later request."""
    object_reads._helper_profile(tmp_path, monkeypatch, object_reads._MFA_PROFILES, "pivot-mfa")
    requests = s3_loop._S3Loop()
    monkeypatch.setattr(s3_loop, "_s3_loop", requests)
    asked_on = list[str]()

    def interrupted(frame: types.FrameType, event: str, _arg: object) -> object:
        if event == "line":
            frame.f_trace = None
            raise KeyboardInterrupt
        return interrupted

    def prompter(_prompt: str) -> str:
        asked_on.append(threading.current_thread().name)
        prompting = inspect.currentframe()
        if threading.current_thread().name == "asker" and prompting is not None:
            caller = prompting.f_back
            assert caller is not None
            caller.f_trace = interrupted
        return "123456"

    monkeypatch.setattr(getpass, "getpass", prompter)
    remote = object_reads._helper_s3(moto_services, monkeypatch)
    raised = list[str]()

    def untraced(_frame: types.FrameType, _event: str, _arg: object) -> None:
        return None

    def asks() -> None:
        # Line events reach a frame's own trace function only while the thread traces
        sys.settrace(untraced)
        try:
            asyncio.run(remote.object_sizes(["0" * 16]))
        except BaseException as error:
            raised.append(type(error).__name__)
        finally:
            sys.settrace(None)

    asker = threading.Thread(target=asks, name="asker", daemon=True)
    try:
        asker.start()
        asker.join(10)
        later = _helper_later_request(remote)
    finally:
        requests.close()

    assert (asker.is_alive(), raised) == (False, ["KeyboardInterrupt"])
    assert (asked_on, later) == (["asker", "later"], "ran")


@pytest.mark.parametrize(
    "profile",
    ["pivot-mfa", "pivot-chained", "pivot-source"],
    ids=["mfa-role", "role-over-an-mfa-role", "keys"],
)
def test_a_botocore_whose_assume_role_provider_keeps_no_prompter_refuses_a_remote_that_asks_mfa(
    tmp_path: pathlib.Path,
    moto_services: Mapping[str, str],
    monkeypatch: pytest.MonkeyPatch,
    profile: str,
) -> None:
    """Pivot replaces the MFA prompter botocore's assume-role provider keeps as `_prompter`. A
    botocore that keeps it under another name (here `_mfa_prompter`) refuses at once, naming why,
    a remote whose profile asks an MFA code (its role's, or that of the role it assumes its own
    from), where setting the old name would change nothing and every MFA prompt would go back
    to the daemon thread of the loop of S3 requests; a remote whose profile asks none runs."""
    object_reads._helper_profile(
        tmp_path, monkeypatch, object_reads._MFA_PROFILES + _CHAINED_ROLE, profile
    )
    made = botocore.credentials.AssumeRoleProvider.__init__

    def renamed(
        provider: botocore.credentials.AssumeRoleProvider, *args: Any, **kwargs: Any
    ) -> None:  # noqa: ANN401 - forwards botocore's own arguments
        made(provider, *args, **kwargs)
        attributes = vars(provider)
        attributes["_mfa_prompter"] = attributes.pop("_prompter")

    monkeypatch.setattr(botocore.credentials.AssumeRoleProvider, "__init__", renamed)

    try:
        remote = object_reads._helper_s3(moto_services, monkeypatch)
    except exceptions.RemoteConnectionError as error:
        outcome = str(error)
    else:
        asyncio.run(remote.exists("0" * 16))
        outcome = "ran"

    if profile == "pivot-source":
        assert outcome == "ran"
    else:
        assert "keeps no `_prompter`" in outcome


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
    object_reads._helper_profile(tmp_path, monkeypatch, object_reads._MFA_PROFILES, "pivot-mfa")
    _helper_sts(monkeypatch)
    remote = object_reads._helper_s3(moto_services, monkeypatch)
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


def _helper_main_thread_prompter(
    asked_on: list[str], read: list[str], interrupts: int
) -> Callable[[str], str]:
    """A stand-in for `getpass.getpass` that records each thread it is asked on. Off the main
    thread, or on it with no `interrupts`, it gives a code at once. On the main thread it reads
    as `getpass` does after a signal whose handler returns, sending itself `interrupts` Ctrl-Cs
    (`_thread.interrupt_main`) one read apart, and records where `getpass` restores echo; a
    read no Ctrl-C ended gives a code after 3 s, so a row that fails does not hang."""

    def prompter(_prompt: str) -> str:
        asked_on.append(threading.current_thread().name)
        if threading.current_thread() is not threading.main_thread() or not interrupts:
            return "123456"
        try:
            while len(read) < 30:
                read.append("read")
                if len(read) <= interrupts:
                    _thread.interrupt_main()
                time.sleep(0.1)
        finally:
            read.append("echo restored")
        return "123456"

    return prompter


@pytest.mark.parametrize("ending", ["code-entered", "two-ctrl-c"])
def test_a_read_under_a_running_loop_shows_its_mfa_prompt_on_the_thread_that_called(
    tmp_path: pathlib.Path,
    moto_services: Mapping[str, str],
    monkeypatch: pytest.MonkeyPatch,
    ending: str,
) -> None:
    """`reads.run_async` called synchronously from a coroutine under `asyncio.run` on the main
    thread, as `pivot.api.stage_decisions` is called in a notebook: the read runs on a thread of
    its own, but its MFA prompt shows on the main thread while `run_async` waits. With a code,
    the read runs. Of two Ctrl-Cs at the prompt, the first cancels the main task while the read
    goes on and the second ends it, echo restored, out of `asyncio.run`, with no thread left on
    the prompt and no pool thread left running; a later request of the remote asks again. An
    answer left unsettled fails the row past `_ANSWER_BOUND_S`, not by hanging."""
    object_reads._helper_profile(tmp_path, monkeypatch, object_reads._MFA_PROFILES, "pivot-mfa")
    asked_on, read = list[str](), list[str]()
    monkeypatch.setattr(
        getpass,
        "getpass",
        _helper_main_thread_prompter(asked_on, read, 2 if ending == "two-ctrl-c" else 0),
    )
    remote = object_reads._helper_s3(moto_services, monkeypatch)
    held = list[bool]()

    async def calls_the_api() -> None:
        held.append(reads.run_async(lambda: remote.exists("0" * 16)))
        await asyncio.sleep(0)

    started = _helper_answers_bounded(monkeypatch)
    if ending == "code-entered":
        asyncio.run(calls_the_api())
    else:
        with pytest.raises(KeyboardInterrupt):
            asyncio.run(calls_the_api())
    elapsed = time.monotonic() - started
    left = [thread.name for thread in threading.enumerate() if "ThreadPool" in thread.name]
    later = _helper_later_request(remote)

    assert elapsed < _ANSWER_BOUND_S, _UNSETTLED
    assert (asked_on[:1], left) == (["MainThread"], [])
    if ending == "code-entered":
        assert (held, asked_on, later) == ([False], ["MainThread"], "ran")
    else:
        assert (held, read) == ([], ["read", "read", "echo restored"])
        assert (asked_on, later) == (["MainThread", "later"], "ran")


def test_a_stage_helpers_read_under_asyncio_run_ends_its_mfa_prompt_at_the_workers_ctrl_c(
    tmp_path: pathlib.Path, moto_services: Mapping[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stage's helper under `asyncio.run` in a worker reads by hash (`reads.run_async` from a
    running loop): its MFA prompt shows on the stage's thread, where the worker's SIGINT handler
    (`worker._interrupt_stage`) raises the stop at the first Ctrl-C, ending the prompt with echo
    restored. On main the prompt ran on the pool's thread, which no Ctrl-C reaches, and the stop
    waited for that thread until Enter. An answer left unsettled fails the row past
    `_ANSWER_BOUND_S`, not by hanging."""
    object_reads._helper_profile(tmp_path, monkeypatch, object_reads._MFA_PROFILES, "pivot-mfa")
    asked_on, read = list[str](), list[str]()
    monkeypatch.setattr(getpass, "getpass", _helper_main_thread_prompter(asked_on, read, 1))
    monkeypatch.setattr(worker._stop, "stage_running", True)
    monkeypatch.setattr(worker._stop, "interrupted", False)
    monkeypatch.setattr(worker._stop, "stop_requested", False)
    remote = object_reads._helper_s3(moto_services, monkeypatch)

    async def stage_helper() -> None:
        reads.run_async(lambda: remote.exists("0" * 16))

    handler = signal.signal(signal.SIGINT, worker._interrupt_stage)
    started = _helper_answers_bounded(monkeypatch)
    try:
        with pytest.raises(worker.WorkerTerminated):
            asyncio.run(stage_helper())
    finally:
        signal.signal(signal.SIGINT, handler)
    elapsed = time.monotonic() - started
    left = [thread.name for thread in threading.enumerate() if "ThreadPool" in thread.name]

    assert elapsed < _ANSWER_BOUND_S, _UNSETTLED
    assert (asked_on, read, left) == (["MainThread"], ["read", "echo restored"], [])


@pytest.mark.parametrize("ending", ["code-entered", "one-ctrl-c", "two-ctrl-c"])
def test_a_runs_settle_thread_shows_its_mfa_prompt_on_the_main_loop(
    tmp_path: pathlib.Path,
    moto_services: Mapping[str, str],
    monkeypatch: pytest.MonkeyPatch,
    ending: str,
) -> None:
    """A run settles a stage on a thread of its own whose row read asks an MFA code: here
    `reads.run_async` on an `anyio.to_thread` thread under `anyio.run`, as
    `Engine._settle_and_dispatch` settles inside `s3_loop.prompts_on_the_main_loop`. The prompt
    shows on the main thread's loop, and the SIGINT handler the program had is back once it
    ends. With a code, the read runs. The first Ctrl-C ends the prompt, echo restored, and
    reaches asyncio's runner as a first Ctrl-C at no prompt does: the main task is cancelled,
    the read fails as having no code, and `anyio.run` raises KeyboardInterrupt, as `pivot
    repro` ended on main once its worker's prompt took the Ctrl-C. A second Ctrl-C during the
    unwinding ends it the same way. The settle thread, which `anyio.run` stops waiting for once
    its task is cancelled, ends within `_ANSWER_BOUND_S`: an answer left unsettled would keep
    it, and so the process's exit, waiting."""
    object_reads._helper_profile(tmp_path, monkeypatch, object_reads._MFA_PROFILES, "pivot-mfa")
    asked_on, read = list[str](), list[str]()
    monkeypatch.setattr(
        getpass,
        "getpass",
        _helper_main_thread_prompter(asked_on, read, 0 if ending == "code-entered" else 1),
    )
    remote = object_reads._helper_s3(moto_services, monkeypatch)
    settled = list[str]()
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
            with s3_loop.prompts_on_the_main_loop():
                await anyio.to_thread.run_sync(settle)
        finally:
            handlers.append(signal.getsignal(signal.SIGINT))
            if ending == "two-ctrl-c":
                _thread.interrupt_main()
                time.sleep(1)

    started = _helper_answers_bounded(monkeypatch)
    if ending == "code-entered":
        anyio.run(run)
    else:
        with pytest.raises(KeyboardInterrupt):
            anyio.run(run)
    ended.wait(2 * _ANSWER_BOUND_S)
    elapsed = time.monotonic() - started
    later = _helper_later_request(remote)

    assert elapsed < _ANSWER_BOUND_S, _UNSETTLED
    assert asked_on[:1] == ["MainThread"]
    assert [isinstance(handler, functools.partial) for handler in handlers] == [True]
    if ending == "code-entered":
        assert (settled, asked_on, read, later) == (["ran"], ["MainThread"], [], "ran")
    else:
        assert (read, asked_on, later) == (
            ["read", "echo restored"],
            ["MainThread", "later"],
            "ran",
        )
        assert "the MFA prompt ended with no code" in settled[0]


def test_two_settles_that_need_one_remotes_mfa_code_share_one_prompt_on_the_main_loop(
    tmp_path: pathlib.Path, moto_services: Mapping[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two stages settle at once on the run's threads, and both rows' reads need the same
    remote's MFA code. The main loop, free while it waits on both threads, shows one prompt
    (`s3_loop.prompts_on_the_main_loop`), answered only once both reads were asked; the code
    lets both reads finish. A prompt that never settles fails the row past `_ANSWER_BOUND_S`,
    not by hanging."""
    object_reads._helper_profile(tmp_path, monkeypatch, object_reads._MFA_PROFILES, "pivot-mfa")
    asked_on = list[str]()
    reading = [threading.Event(), threading.Event()]

    def prompter(_prompt: str) -> str:
        asked_on.append(threading.current_thread().name)
        assert all(started.wait(10) for started in reading)
        time.sleep(0.2)
        return "123456"

    monkeypatch.setattr(getpass, "getpass", prompter)
    remote = object_reads._helper_s3(moto_services, monkeypatch)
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
        with s3_loop.prompts_on_the_main_loop():
            async with anyio.create_task_group() as settles:
                for index in (0, 1):
                    settles.start_soon(anyio.to_thread.run_sync, settle, index)

    started = _helper_answers_bounded(monkeypatch)
    anyio.run(run)
    elapsed = time.monotonic() - started

    assert elapsed < _ANSWER_BOUND_S, _UNSETTLED
    assert (asked_on, settled) == (["MainThread"], {"0" * 16: "ran", "1" * 16: "ran"})


@pytest.mark.parametrize("route", ["waiting-thread", "main-loop"])
def test_an_interrupt_as_a_main_thread_prompt_returns_its_code_leaves_no_s3_request_waiting(
    tmp_path: pathlib.Path,
    moto_services: Mapping[str, str],
    monkeypatch: pytest.MonkeyPatch,
    route: str,
) -> None:
    """A Ctrl-C landing as the user presses Enter, after the prompt returned its code and before
    the code reached the S3 request (raised at the next line of the prompt's caller, as in
    `test_an_interrupt_as_an_mfa_prompt_returns_its_code_leaves_no_s3_request_waiting`), on a
    prompt the main thread shows for a request another thread waits on: the thread
    `reads.run_async` waits for under `asyncio.run`, or a run's settle thread whose prompts show
    on the main loop (`s3_loop.prompts_on_the_main_loop`). The interrupt ends the run, and the
    thread that read ends within `_ANSWER_BOUND_S`, its request failed as having no code (a
    settle thread `anyio.run` stops waiting for once its task is cancelled, which an answer left
    unsettled would keep, and so the process's exit, waiting); a later request of the remote
    shows a prompt and runs."""
    object_reads._helper_profile(tmp_path, monkeypatch, object_reads._MFA_PROFILES, "pivot-mfa")
    asked_on, failed = list[str](), list[str]()
    ended = threading.Event()

    def interrupted(frame: types.FrameType, event: str, _arg: object) -> object:
        if event == "line":
            frame.f_trace = None
            raise KeyboardInterrupt
        return interrupted

    def prompter(_prompt: str) -> str:
        asked_on.append(threading.current_thread().name)
        prompting = inspect.currentframe()
        if threading.current_thread() is threading.main_thread() and prompting is not None:
            caller = prompting.f_back
            assert caller is not None
            caller.f_trace = interrupted
        return "123456"

    monkeypatch.setattr(getpass, "getpass", prompter)
    remote = object_reads._helper_s3(moto_services, monkeypatch)

    def read() -> None:
        try:
            reads.run_async(lambda: remote.exists("0" * 16))
        except exceptions.RemoteError as error:
            failed.append(str(error))
        finally:
            ended.set()

    async def waits() -> None:
        read()

    async def settles() -> None:
        with s3_loop.prompts_on_the_main_loop():
            await anyio.to_thread.run_sync(read)

    def untraced(_frame: types.FrameType, _event: str, _arg: object) -> None:
        return None

    started = _helper_answers_bounded(monkeypatch)
    # Line events reach a frame's own trace function only while the thread traces
    sys.settrace(untraced)
    try:
        with pytest.raises(KeyboardInterrupt):
            if route == "waiting-thread":
                asyncio.run(waits())
            else:
                anyio.run(settles)
    finally:
        sys.settrace(None)
    ended.wait(2 * _ANSWER_BOUND_S)
    elapsed = time.monotonic() - started
    left = [thread.name for thread in threading.enumerate() if "ThreadPool" in thread.name]
    later = _helper_later_request(remote)

    assert elapsed < _ANSWER_BOUND_S, _UNSETTLED
    assert (asked_on, left, later) == (["MainThread", "later"], [], "ran")
    if route == "main-loop":
        assert len(failed) == 1
        assert "the MFA prompt ended with no code" in failed[0]
