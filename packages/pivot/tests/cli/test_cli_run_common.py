"""Tests for shared run/repro CLI helpers."""

from __future__ import annotations

import asyncio
import concurrent.futures
import dataclasses
import functools
import logging
import pathlib
import signal
import sys
import threading
import time
from typing import TYPE_CHECKING, final, override

import anyio
import anyio.to_thread
import click
import click.testing
import networkx as nx
import pytest
import watchfiles

if TYPE_CHECKING:
    import contextlib
    from collections.abc import Callable

    from anyio.streams.memory import MemoryObjectReceiveStream, MemoryObjectSendStream
    from pytest_mock import MockerFixture

import pivot_tui.event_poller
import pivot_tui.rpc_client_impl
import pivot_tui.run
from conftest import isolated_pivot_dir
from pivot import cli, compose, exceptions
from pivot.cli import _run_common
from pivot.engine import engine as engine_mod
from pivot.engine import sources
from pivot.engine import types as engine_types
from pivot.executor import core as executor_core
from pivot_tui.testing import fake_server, socket_waits
from tests import watch_source_support
from tests.cli import console_deferral_lock_order_cases as cases

# =============================================================================
# Module-level stage functions (required for pickling)
# =============================================================================


@compose.stage
def _helper_stage_a() -> str:
    return "a"


class _FakeApp:
    posted: list[object]
    event_poller: object | None
    ran: bool
    return_code: int | None
    run_return_code: int

    def __init__(self, *, run_return_code: int = 0) -> None:
        self.posted = list[object]()
        self.event_poller = None
        self.ran = False
        self.return_code = None
        self.run_return_code = run_return_code

    def post_message(self, message: object) -> bool:
        self.posted.append(message)
        return True

    def set_event_poller(self, poller: object) -> None:
        self.event_poller = poller

    def run(self) -> None:
        self.ran = True
        self.return_code = self.run_return_code


class _FakeRpcPivotClient:
    instances: list[_FakeRpcPivotClient] = []
    failures_before_success: int = 0

    connect_attempts: int

    def __init__(self) -> None:
        self.connect_attempts = 0
        type(self).instances.append(self)

    async def connect(self, _socket_path: pathlib.Path) -> None:
        self.connect_attempts += 1
        if self.connect_attempts <= self.failures_before_success:
            raise OSError("connect failed")

    async def disconnect(self) -> None:
        return None

    def end_calls(self) -> None:
        return None


class _FakeEventPoller:
    oneshot: bool
    ran: bool

    def __init__(self, _client: object, _post_fn: object, *, oneshot: bool) -> None:
        self.oneshot = oneshot
        self.ran = False

    async def run(self) -> None:
        self.ran = True

    def stop(self) -> None:
        return None


class _DoneFuture(concurrent.futures.Future[str]):
    set_result_called: bool
    set_exception_called: bool

    def __init__(self) -> None:
        super().__init__()
        self.set_result_called = False
        self.set_exception_called = False

    @override
    def done(self) -> bool:
        return True

    @override
    def set_result(self, result: str) -> None:
        _ = result
        self.set_result_called = True

    @override
    def set_exception(self, exception: BaseException | None) -> None:
        _ = exception
        self.set_exception_called = True


class _ReentrantConsoleHandler(logging.StreamHandler[cases.RecordingStream]):
    @override
    def emit(self, record: logging.LogRecord) -> None:
        if record.name == "row.outer":
            logging.getLogger("row.side").warning("inner")
        super().emit(record)


# =============================================================================
# defer_console_logging Tests
# =============================================================================


@pytest.mark.parametrize("stream_name", ["stderr", "stdout"])
def test_defer_console_logging_prints_warnings_once_the_tui_exits(
    capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture, stream_name: str
) -> None:
    """A console handler prints nothing while the TUI runs, then the held warnings and errors,
    in order; the lower levels it drops."""
    caplog.set_level(logging.INFO, logger="pivot.engine")
    root = logging.getLogger()
    handler = logging.StreamHandler(getattr(sys, stream_name))
    root.addHandler(handler)
    logger = logging.getLogger("pivot.engine")
    try:
        with _run_common.defer_console_logging():
            logger.warning("tracked file changed")
            logger.info("progress")
            logger.error("stage failed")
            during = capsys.readouterr()
        after = capsys.readouterr()
        logger.warning("after the TUI")
        later = capsys.readouterr()
    finally:
        root.removeHandler(handler)

    assert during.out + during.err == "", "nothing should reach the terminal while the TUI runs"
    printed = getattr(after, stream_name[3:])
    assert printed == "tracked file changed\nstage failed\n", printed
    assert getattr(later, stream_name[3:]) == "after the TUI\n", "the handler should print again"


def test_defer_console_logging_drops_the_tuis_own_records(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Records the TUI logs about itself describe a display that has closed, so they are
    dropped, not printed after it exits."""
    root = logging.getLogger()
    handler = logging.StreamHandler(sys.stderr)
    root.addHandler(handler)
    try:
        with _run_common.defer_console_logging():
            logging.getLogger("pivot_tui.run").error("Failed to connect to engine socket")
            logging.getLogger("pivot.executor.core").warning("tracked file changed")
        after = capsys.readouterr()
    finally:
        root.removeHandler(handler)

    assert after.err == "tracked file changed\n", after.err


def test_defer_console_logging_prints_a_repeated_warning_once(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A watch session checks the tracked files on every run; its warning prints once."""
    root = logging.getLogger()
    handler = logging.StreamHandler(sys.stderr)
    root.addHandler(handler)
    logger = logging.getLogger("pivot.executor.core")
    try:
        with _run_common.defer_console_logging():
            for _ in range(3):
                logger.warning("tracked file changed")
                logger.warning("other file changed")
        after = capsys.readouterr()
    finally:
        root.removeHandler(handler)

    assert after.err == "tracked file changed\nother file changed\n", after.err


def test_defer_console_logging_holds_a_malformed_record_without_raising(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A warning whose arguments do not fit its format string raises nothing on the thread that
    logs it; the handler reports it once the TUI exits, as it would have at once."""
    root = logging.getLogger()
    handler = logging.StreamHandler(sys.stderr)
    # Only this handler: pytest's own capture handler raises on a malformed record.
    monkeypatch.setattr(root, "handlers", [handler])
    monkeypatch.setattr(logging, "raiseExceptions", True)
    logger = logging.getLogger("pivot.engine")
    with _run_common.defer_console_logging():
        logger.warning("needs %d", "text")
        logger.warning("tracked file changed")
    after = capsys.readouterr()

    assert "--- Logging error ---" in after.err, after.err
    assert after.err.endswith("tracked file changed\n"), after.err


def test_defer_console_logging_prints_a_warning_logged_on_another_thread(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The engine logs on its own thread while the TUI runs on the main thread."""
    root = logging.getLogger()
    handler = logging.StreamHandler(sys.stderr)
    root.addHandler(handler)
    engine_thread = threading.Thread(
        target=logging.getLogger("pivot.executor.core").warning, args=("tracked file changed",)
    )
    try:
        with _run_common.defer_console_logging():
            engine_thread.start()
            engine_thread.join()
            during = capsys.readouterr()
        after = capsys.readouterr()
    finally:
        root.removeHandler(handler)

    assert during.err == "", during.err
    assert after.err == "tracked file changed\n", after.err


def test_defer_console_logging_leaves_file_handlers_alone(tmp_path: pathlib.Path) -> None:
    """A handler that writes to a file keeps writing while the TUI runs."""
    root = logging.getLogger()
    log_file = tmp_path / "test.log"
    handler = logging.FileHandler(log_file)
    root.addHandler(handler)
    try:
        with _run_common.defer_console_logging():
            logging.getLogger("pivot.engine").warning("tracked file changed")
            during = log_file.read_text()
    finally:
        root.removeHandler(handler)
        handler.close()

    assert during == "tracked file changed\n", during


def test_defer_console_logging_prints_held_warnings_when_the_tui_raises(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A TUI that ends on an exception still gets its held warnings printed."""
    root = logging.getLogger()
    handler = logging.StreamHandler(sys.stderr)
    root.addHandler(handler)
    try:
        with pytest.raises(ValueError), _run_common.defer_console_logging():
            logging.getLogger("pivot.engine").warning("tracked file changed")
            raise ValueError("test")
        after = capsys.readouterr()
    finally:
        root.removeHandler(handler)

    assert after.err == "tracked file changed\n", after.err


@pytest.mark.parametrize(
    "root_order",
    [
        pytest.param((0, 1), id="A-then-B"),
        pytest.param((1, 0), id="B-then-A"),
    ],
)
@pytest.mark.parametrize(
    ("hold_now", "expected_before_release"),
    [
        pytest.param(
            False,
            (["row.outer:outer\n", "row.side:inner\n"], ["row.outer:outer\n"]),
            id="no-takeover",
        ),
        pytest.param(True, (list[str](), list[str]()), id="takeover-already-returned"),
    ],
)
def test_defer_console_logging_preserves_reentrant_emit_without_a_racing_takeover(
    monkeypatch: pytest.MonkeyPatch,
    root_order: tuple[int, int],
    hold_now: bool,
    expected_before_release: tuple[list[str], list[str]],
) -> None:
    """Rows 3 and 7: nested logging prints now or at release, with both handlers restored."""
    stderr = cases.RecordingStream()
    stdout = cases.RecordingStream()
    monkeypatch.setattr(sys, "stderr", stderr)
    monkeypatch.setattr(sys, "stdout", stdout)
    handler_a = logging.StreamHandler(stderr)
    handler_b = _ReentrantConsoleHandler(stdout)
    handlers = [handler_a, handler_b]
    for handler in handlers:
        handler.setFormatter(logging.Formatter("%(name)s:%(message)s"))
        handler.addFilter(logging.Filter())
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [handlers[index] for index in root_order])
    monkeypatch.setattr(root, "level", logging.WARNING)
    outer = logging.getLogger("row.outer")
    monkeypatch.setattr(outer, "handlers", [])
    monkeypatch.setattr(outer, "propagate", True)
    monkeypatch.setattr(outer, "level", logging.WARNING)
    side = logging.getLogger("row.side")
    monkeypatch.setattr(side, "handlers", [handler_a])
    monkeypatch.setattr(side, "propagate", False)
    monkeypatch.setattr(side, "level", logging.WARNING)
    before_handles = [handler.handle for handler in handlers]
    before_filters = [list(handler.filters) for handler in handlers]

    with _run_common.defer_console_logging(hold_now=hold_now):
        stderr.watch_deferral(handler_a, list(before_filters[0]))
        stdout.watch_deferral(handler_b, list(before_filters[1]))
        outer.warning("outer")
        before_release = (
            sorted("".join(text for text, _ in stderr.writes).splitlines(keepends=True)),
            sorted("".join(text for text, _ in stdout.writes).splitlines(keepends=True)),
        )
        assert before_release == expected_before_release, (
            f"records should print immediately only without takeover: {before_release!r}"
        )
        assert all(printing is True for _, printing in stderr.writes + stdout.writes), (
            f"pre-release writes must be outside holding: {stderr.writes!r}, {stdout.writes!r}"
        )

    assert sorted("".join(text for text, _ in stderr.writes).splitlines(keepends=True)) == [
        "row.outer:outer\n",
        "row.side:inner\n",
    ], f"stderr should print outer and inner exactly once: {stderr.writes!r}"
    assert "".join(text for text, _ in stdout.writes) == "row.outer:outer\n", (
        f"stdout should print outer exactly once: {stdout.writes!r}"
    )
    assert all(printing is True for _, printing in stderr.writes + stdout.writes), (
        f"no record may print while holding: stderr={stderr.writes!r}, stdout={stdout.writes!r}"
    )
    for index, handler in enumerate(handlers):
        assert handler.handle == before_handles[index], f"row 7: handler {index} handle changed"
        assert handler.filters == before_filters[index], f"row 7: handler {index} filters changed"


@pytest.mark.parametrize("position", [pytest.param(0, id="first"), pytest.param(1, id="second")])
def test_defer_console_logging_takes_over_a_handler_lock_whose_acquire_takes_no_argument(
    monkeypatch: pytest.MonkeyPatch, position: int
) -> None:
    """Rows 8a and 7: takeover returns and restores both handlers when a handler's lock offers
    only a with statement and a no-argument acquire, wherever that handler is listed."""
    stderr = cases.RecordingStream()
    stdout = cases.RecordingStream()
    monkeypatch.setattr(sys, "stderr", stderr)
    monkeypatch.setattr(sys, "stdout", stdout)
    streams = [stderr, stdout]
    handlers = [logging.StreamHandler(stream) for stream in streams]
    for handler in handlers:
        handler.addFilter(logging.Filter())
    monkeypatch.setattr(handlers[position], "lock", cases.ContextManagerOnlyLock(threading.RLock()))
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", handlers)
    monkeypatch.setattr(root, "level", logging.WARNING)
    logger = logging.getLogger("row.no_argument_lock")
    monkeypatch.setattr(logger, "handlers", [])
    monkeypatch.setattr(logger, "propagate", True)
    monkeypatch.setattr(logger, "level", logging.WARNING)
    before_handles = [handler.handle for handler in handlers]
    before_filters = [list(handler.filters) for handler in handlers]

    with _run_common.defer_console_logging(hold_now=False) as console:
        for stream, handler, filters in zip(streams, handlers, before_filters, strict=True):
            stream.watch_deferral(handler, list(filters))
        logger.warning("before takeover")
        console.start_holding()
        logger.warning("during the TUI")
        for stream in streams:
            assert stream.writes == [("before takeover\n", True)], (
                f"only the warning logged before takeover should print now: {stream.writes!r}"
            )

    for stream in streams:
        assert stream.writes == [("before takeover\n", True), ("during the TUI\n", True)], (
            f"the held warning should print once at release: {stream.writes!r}"
        )
    for index, handler in enumerate(handlers):
        assert handler.handle == before_handles[index], f"row 7: handler {index} handle changed"
        assert handler.filters == before_filters[index], f"row 7: handler {index} filters changed"


def test_defer_console_logging_does_not_repeat_a_warning_printed_before_takeover(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rows 4 and 7: CLI hooks remember a pre-takeover warning and restore the handler."""
    stderr = cases.RecordingStream()
    monkeypatch.setattr(sys, "stderr", stderr)
    root = logging.getLogger()
    logger = logging.getLogger("row.warning")
    monkeypatch.setattr(logger, "handlers", [])
    monkeypatch.setattr(logger, "propagate", True)
    monkeypatch.setattr(logger, "level", logging.WARNING)
    with cli._plain_logs():
        handler = logging.StreamHandler(stderr)
        handler.addFilter(logging.Filter())
        monkeypatch.setattr(root, "handlers", [handler])
        monkeypatch.setattr(root, "level", logging.WARNING)
        before_handle = handler.handle
        before_filters = list(handler.filters)
        with _run_common.defer_console_logging(hold_now=False) as console:
            stderr.watch_deferral(handler, list(before_filters))
            logger.warning("tracked file changed")
            assert "".join(text for text, _ in stderr.writes) == "tracked file changed\n", (
                f"the first warning should print before takeover: {stderr.writes!r}"
            )
            before_takeover = stderr.writes.copy()
            console.start_holding()
            logger.warning("tracked file changed")
            assert stderr.writes == before_takeover, "the warning must not print during the TUI"
        assert stderr.writes == before_takeover, (
            f"the pre-takeover warning must not replay at release: {stderr.writes!r}"
        )
        assert handler.handle == before_handle, "row 7: the handler's handle was not restored"
        assert handler.filters == before_filters, "row 7: the handler's filters were not restored"


@pytest.mark.parametrize(
    ("current_condition", "expected"),
    [
        pytest.param(None, "", id="condition-cleared"),
        pytest.param("boom", "pipeline broke\n", id="condition-still-holds"),
    ],
)
def test_defer_console_logging_replays_a_warning_only_if_its_engine_condition_still_holds(
    monkeypatch: pytest.MonkeyPatch, current_condition: str | None, expected: str
) -> None:
    """Rows 5 and 7: release drops stale engine diagnostics and restores the handler."""
    stderr = cases.RecordingStream()
    monkeypatch.setattr(sys, "stderr", stderr)
    root = logging.getLogger()
    handler = logging.StreamHandler(stderr)
    handler.addFilter(logging.Filter())
    monkeypatch.setattr(root, "handlers", [handler])
    monkeypatch.setattr(root, "level", logging.WARNING)
    logger = logging.getLogger("pivot.console_deferral_condition")
    monkeypatch.setattr(logger, "handlers", [])
    monkeypatch.setattr(logger, "propagate", True)
    monkeypatch.setattr(logger, "level", logging.WARNING)
    conditions: dict[str, str | None] = {"pipeline_error": "boom"}
    before_handle = handler.handle
    before_filters = list(handler.filters)
    with _run_common.defer_console_logging(conditions.copy):
        stderr.watch_deferral(handler, list(before_filters))
        logger.warning("pipeline broke", extra={"pivot_condition": ("pipeline_error", "boom")})
        assert stderr.writes == [], f"the warning must be held during the TUI: {stderr.writes!r}"
        conditions["pipeline_error"] = current_condition
    assert "".join(text for text, _ in stderr.writes) == expected, (
        f"release must use the current engine condition: {stderr.writes!r}"
    )
    assert all(printing is True for _, printing in stderr.writes), (
        f"no record may print while holding: {stderr.writes!r}"
    )
    assert handler.handle == before_handle, "row 7: the handler's handle was not restored"
    assert handler.filters == before_filters, "row 7: the handler's filters were not restored"


# =============================================================================
# deferral key Tests
# =============================================================================
def test_defer_console_logging_never_reuses_a_bad_record_key(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A malformed record held after the TUI starts cannot collide with an earlier dead record."""
    root = logging.getLogger()
    handler = logging.StreamHandler(sys.stderr)
    monkeypatch.setattr(root, "handlers", [handler])
    monkeypatch.setattr(logging, "raiseExceptions", True)
    logger = logging.getLogger("pivot.engine")
    with _run_common.defer_console_logging(hold_now=False) as console_logging:
        for _ in range(20):
            logger.warning("needs %d", "text")
        console_logging.start_holding()
        for _ in range(20):
            logger.warning("needs %d", "different text")
    after = capsys.readouterr()

    assert after.err.count("--- Logging error ---") == 40, after.err


def test_defer_console_logging_ignores_a_third_party_condition(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A third-party logger can use an unhashable extra named pivot_condition without changing
    Pivot's deferral or raising in the thread that logged it."""
    root = logging.getLogger()
    handler = logging.StreamHandler(sys.stderr)
    root.addHandler(handler)
    try:
        with _run_common.defer_console_logging():
            logging.getLogger("third_party").warning("x", extra={"pivot_condition": []})
        after = capsys.readouterr()
    finally:
        root.removeHandler(handler)

    assert after.err == "x\n", after.err


# =============================================================================
# compute_dag_levels Tests
# =============================================================================


def test_compute_dag_levels_empty_graph() -> None:
    """compute_dag_levels returns empty dict for empty graph."""
    graph: nx.DiGraph[str] = nx.DiGraph()
    levels = _run_common.compute_dag_levels(graph)
    assert levels == {}


def test_compute_dag_levels_single_node() -> None:
    """compute_dag_levels assigns level 0 to single node."""
    graph: nx.DiGraph[str] = nx.DiGraph()
    graph.add_node("a")
    levels = _run_common.compute_dag_levels(graph)
    assert levels == {"a": 0}


def test_compute_dag_levels_linear_chain() -> None:
    """compute_dag_levels assigns increasing levels for linear chain."""
    # a -> b -> c (c depends on b, b depends on a)
    graph: nx.DiGraph[str] = nx.DiGraph()
    graph.add_edge("c", "b")  # c depends on b
    graph.add_edge("b", "a")  # b depends on a
    levels = _run_common.compute_dag_levels(graph)
    assert levels["a"] == 0
    assert levels["b"] == 1
    assert levels["c"] == 2


def test_compute_dag_levels_parallel_nodes() -> None:
    """compute_dag_levels assigns same level to parallel nodes."""
    # a (level 0), b (level 0), c depends on both (level 1)
    graph: nx.DiGraph[str] = nx.DiGraph()
    graph.add_edge("c", "a")
    graph.add_edge("c", "b")
    levels = _run_common.compute_dag_levels(graph)
    assert levels["a"] == 0
    assert levels["b"] == 0
    assert levels["c"] == 1


def test_compute_dag_levels_diamond_graph() -> None:
    """compute_dag_levels handles diamond dependency pattern."""
    #     a (0)
    #    / \
    #   b   c  (both level 1)
    #    \ /
    #     d (2)
    graph: nx.DiGraph[str] = nx.DiGraph()
    graph.add_edge("b", "a")
    graph.add_edge("c", "a")
    graph.add_edge("d", "b")
    graph.add_edge("d", "c")
    levels = _run_common.compute_dag_levels(graph)
    assert levels["a"] == 0
    assert levels["b"] == 1
    assert levels["c"] == 1
    assert levels["d"] == 2


# =============================================================================
# sort_for_display Tests
# =============================================================================


def test_sort_for_display_preserves_dag_order() -> None:
    """sort_for_display respects DAG structure."""
    graph: nx.DiGraph[str] = nx.DiGraph()
    graph.add_edge("b", "a")  # b depends on a
    execution_order = ["a", "b"]
    result = _run_common.sort_for_display(execution_order, graph)
    assert result.index("a") < result.index("b")


def test_sort_for_display_groups_matrix_variants() -> None:
    """sort_for_display groups matrix variants together."""
    graph: nx.DiGraph[str] = nx.DiGraph()
    graph.add_node("train@small")
    graph.add_node("train@medium")
    graph.add_node("train@large")
    execution_order = ["train@large", "train@small", "train@medium"]
    result = _run_common.sort_for_display(execution_order, graph)
    # All variants should be grouped, sorted alphabetically
    assert result == ["train@large", "train@medium", "train@small"]


def test_sort_for_display_groups_variants_at_earliest_level() -> None:
    """sort_for_display groups variants at their earliest member's level."""
    # preprocess -> train@small (level 1)
    # preprocess -> train@large (level 1)
    # both train variants depend on preprocess
    graph: nx.DiGraph[str] = nx.DiGraph()
    graph.add_edge("train@small", "preprocess")
    graph.add_edge("train@large", "preprocess")
    execution_order = ["preprocess", "train@small", "train@large"]
    result = _run_common.sort_for_display(execution_order, graph)
    # preprocess first, then train variants grouped
    assert result[0] == "preprocess"
    assert set(result[1:]) == {"train@small", "train@large"}


def test_sort_for_display_handles_non_variant_stages() -> None:
    """sort_for_display handles stages without @ in name."""
    graph: nx.DiGraph[str] = nx.DiGraph()
    graph.add_edge("b", "a")
    graph.add_edge("c", "b")
    execution_order = ["a", "b", "c"]
    result = _run_common.sort_for_display(execution_order, graph)
    assert result == ["a", "b", "c"]


# =============================================================================
# ensure_stages_registered Tests
# =============================================================================


def test_ensure_stages_registered_does_nothing_when_stages_exist(
    mock_discovery: compose.Pipeline,
) -> None:
    """ensure_stages_registered is a no-op when stages already registered."""
    with mock_discovery:
        _helper_stage_a()

    _run_common.ensure_stages_registered()  # Should not raise

    assert mock_discovery.list_stages() == ["test/_helper_stage_a"], (
        "Pipeline in context should be left untouched"
    )


def test_ensure_stages_registered_raises_on_discovery_error(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """ensure_stages_registered raises ClickException on discovery error."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        # pipeline.py that raises while loading
        (cwd / "pipeline.py").write_text("raise RuntimeError('broken pipeline')\n")

        with pytest.raises(click.ClickException, match="broken pipeline"):
            _run_common.ensure_stages_registered()


# =============================================================================
# validate_tui_log Tests
# =============================================================================


def test_validate_tui_log_returns_none_for_none() -> None:
    """validate_tui_log returns None when tui_log is None."""
    result = _run_common.validate_tui_log(None, as_json=False, tui_flag=True)
    assert result is None


def test_validate_tui_log_raises_for_jsonl(tmp_path: pathlib.Path) -> None:
    """validate_tui_log raises when used with --jsonl."""
    tui_log = tmp_path / "test.jsonl"
    with pytest.raises(click.ClickException, match="cannot be used with --jsonl"):
        _run_common.validate_tui_log(tui_log, as_json=True, tui_flag=True)


def test_validate_tui_log_raises_without_tui_flag(tmp_path: pathlib.Path) -> None:
    """validate_tui_log raises when --tui flag is not set."""
    tui_log = tmp_path / "test.jsonl"
    with pytest.raises(click.ClickException, match="--tui-log requires --tui"):
        _run_common.validate_tui_log(tui_log, as_json=False, tui_flag=False)


def test_validate_tui_log_raises_for_dry_run(tmp_path: pathlib.Path) -> None:
    """validate_tui_log raises when used with --dry-run."""
    tui_log = tmp_path / "test.jsonl"
    with pytest.raises(click.ClickException, match="cannot be used with --dry-run"):
        _run_common.validate_tui_log(tui_log, as_json=False, tui_flag=True, dry_run=True)


def test_validate_tui_log_resolves_path(tmp_path: pathlib.Path) -> None:
    """validate_tui_log resolves and returns the path."""
    tui_log = tmp_path / "test.jsonl"
    result = _run_common.validate_tui_log(tui_log, as_json=False, tui_flag=True)
    assert result is not None
    assert result.is_absolute()
    assert result.exists()


def test_validate_tui_log_creates_parent_dirs(tmp_path: pathlib.Path) -> None:
    """validate_tui_log creates parent directories."""
    tui_log = tmp_path / "subdir" / "nested" / "test.jsonl"
    result = _run_common.validate_tui_log(tui_log, as_json=False, tui_flag=True)
    assert result is not None
    assert result.parent.exists()


def test_validate_tui_log_raises_on_unwritable_path(
    tmp_path: pathlib.Path, mocker: MockerFixture
) -> None:
    """validate_tui_log raises ClickException when path is unwritable."""
    tui_log = tmp_path / "test.jsonl"
    mocker.patch.object(
        pathlib.Path, "touch", autospec=True, side_effect=OSError("Permission denied")
    )

    with pytest.raises(click.ClickException) as exc_info:
        _run_common.validate_tui_log(tui_log, as_json=False, tui_flag=True)

    assert "Cannot write to" in str(exc_info.value)
    assert "Permission denied" in str(exc_info.value)


# =============================================================================
# validate_show_output Tests
# =============================================================================


def test_validate_show_output_raises_for_tui() -> None:
    """validate_show_output raises when used with --tui."""
    with pytest.raises(
        click.ClickException, match="--show-output and --tui are mutually exclusive"
    ):
        _run_common.validate_show_output(
            show_output=True, tui_flag=True, as_json=False, quiet=False
        )


def test_validate_show_output_raises_for_json() -> None:
    """validate_show_output raises when used with --jsonl."""
    with pytest.raises(
        click.ClickException, match="--show-output and --jsonl/--json are mutually exclusive"
    ):
        _run_common.validate_show_output(
            show_output=True, tui_flag=False, as_json=True, quiet=False
        )


def test_validate_show_output_succeeds_when_valid() -> None:
    """validate_show_output returns None when all flags are compatible."""
    _run_common.validate_show_output(show_output=True, tui_flag=False, as_json=False, quiet=False)
    # Should not raise


def test_validate_show_output_succeeds_when_disabled() -> None:
    """validate_show_output returns None when show_output=False regardless of other flags."""
    _run_common.validate_show_output(show_output=False, tui_flag=True, as_json=True, quiet=True)
    # Should not raise


# =============================================================================
# TypedDict Types Tests
# =============================================================================


def test_dry_run_json_stage_output_has_required_fields() -> None:
    """DryRunJsonStageOutput has required fields."""
    output = _run_common.DryRunJsonStageOutput(would_run=True, reason="code changed")
    assert output["would_run"] is True
    assert output["reason"] == "code changed"


def test_dry_run_json_output_has_required_fields() -> None:
    """DryRunJsonOutput has required fields."""
    stage_output = _run_common.DryRunJsonStageOutput(would_run=True, reason="forced")
    output = _run_common.DryRunJsonOutput(stages={"train": stage_output})
    assert "train" in output["stages"]
    assert output["stages"]["train"]["would_run"] is True


# =============================================================================
# configure_result_collector Tests
# =============================================================================


def test_configure_result_collector_adds_sink(mocker: MockerFixture) -> None:
    """configure_result_collector adds ResultCollectorSink to engine."""
    from pivot.engine import engine

    mock_engine = mocker.MagicMock(spec=engine.Engine)
    result_sink = _run_common.configure_result_collector(mock_engine)

    mock_engine.add_sink.assert_called_once()
    # Check that the sink added is the one returned
    call_args = mock_engine.add_sink.call_args
    assert call_args[0][0] is result_sink


# =============================================================================
# configure_output_sink Tests
# =============================================================================


def test_configure_output_sink_json_mode(mocker: MockerFixture) -> None:
    """configure_output_sink adds JsonlSink when as_json=True."""
    from pivot.engine import engine

    mock_engine = mocker.MagicMock(spec=engine.Engine)
    callback = mocker.MagicMock()

    _run_common.configure_output_sink(
        mock_engine,
        quiet=False,
        as_json=True,
        use_console=True,
        jsonl_callback=callback,
    )

    mock_engine.add_sink.assert_called_once()
    added_sink = mock_engine.add_sink.call_args[0][0]
    assert isinstance(added_sink, _run_common.JsonlSink)


def test_configure_output_sink_quiet_mode(mocker: MockerFixture) -> None:
    """configure_output_sink adds no sinks when quiet=True and not JSON."""
    from pivot.engine import engine

    mock_engine = mocker.MagicMock(spec=engine.Engine)

    _run_common.configure_output_sink(
        mock_engine,
        quiet=True,
        as_json=False,
        use_console=True,
        jsonl_callback=None,
    )

    mock_engine.add_sink.assert_not_called()


def test_configure_output_sink_picks_live_for_terminal(mocker: MockerFixture) -> None:
    """configure_output_sink adds LiveConsoleSink for terminal consoles."""
    from pivot.engine import engine, sinks

    mock_engine = mocker.MagicMock(spec=engine.Engine)
    mocker.patch(
        "rich.console.Console.is_terminal",
        new_callable=mocker.PropertyMock,
        return_value=True,
    )

    _run_common.configure_output_sink(
        mock_engine,
        quiet=False,
        as_json=False,
        use_console=True,
        jsonl_callback=None,
    )

    mock_engine.add_sink.assert_called_once()
    added_sink = mock_engine.add_sink.call_args[0][0]
    assert isinstance(added_sink, sinks.LiveConsoleSink), "Should add LiveConsoleSink"


def test_configure_output_sink_picks_static_for_non_terminal(mocker: MockerFixture) -> None:
    """configure_output_sink adds StaticConsoleSink for non-terminal consoles."""
    from pivot.engine import engine, sinks

    mock_engine = mocker.MagicMock(spec=engine.Engine)
    mocker.patch(
        "rich.console.Console.is_terminal",
        new_callable=mocker.PropertyMock,
        return_value=False,
    )

    _run_common.configure_output_sink(
        mock_engine,
        quiet=False,
        as_json=False,
        use_console=True,
        jsonl_callback=None,
    )

    mock_engine.add_sink.assert_called_once()
    added_sink = mock_engine.add_sink.call_args[0][0]
    assert isinstance(added_sink, sinks.StaticConsoleSink), "Should add StaticConsoleSink"


def test_configure_output_sink_json_overrides_quiet(mocker: MockerFixture) -> None:
    """configure_output_sink adds JsonlSink even when quiet=True if as_json=True."""
    from pivot.engine import engine

    mock_engine = mocker.MagicMock(spec=engine.Engine)
    callback = mocker.MagicMock()

    _run_common.configure_output_sink(
        mock_engine,
        quiet=True,
        as_json=True,
        use_console=False,
        jsonl_callback=callback,
    )

    mock_engine.add_sink.assert_called_once()
    added_sink = mock_engine.add_sink.call_args[0][0]
    assert isinstance(added_sink, _run_common.JsonlSink)


# =============================================================================
# convert_results Tests
# =============================================================================


def test_convert_results_converts_ran_status() -> None:
    """convert_results converts StageCompleted events to ExecutionSummary."""
    from pivot.engine.types import StageCompleted
    from pivot.types import StageStatus

    stage_results: dict[str, StageCompleted] = {
        "train": StageCompleted(
            type="stage_completed",
            seq=0,
            stage="train",
            status=StageStatus.RAN,
            reason="inputs changed",
            duration_ms=1234.5,
            index=0,
            total=1,
            input_hash="abc123",
        )
    }

    summaries = _run_common.convert_results(stage_results)

    assert "train" in summaries
    assert summaries["train"]["status"] == StageStatus.RAN
    assert summaries["train"]["reason"] == "inputs changed"
    assert summaries["train"]["input_hash"] == "abc123"


def test_convert_results_handles_multiple_stages() -> None:
    """convert_results handles multiple stages with different statuses."""
    from pivot.engine.types import StageCompleted
    from pivot.types import StageStatus

    stage_results: dict[str, StageCompleted] = {
        "train": StageCompleted(
            type="stage_completed",
            seq=0,
            stage="train",
            status=StageStatus.RAN,
            reason="code changed",
            duration_ms=100.0,
            index=0,
            total=2,
            input_hash=None,
        ),
        "evaluate": StageCompleted(
            type="stage_completed",
            seq=1,
            stage="evaluate",
            status=StageStatus.CACHED,
            reason="unchanged",
            duration_ms=0.0,
            index=1,
            total=2,
            input_hash=None,
        ),
    }

    summaries = _run_common.convert_results(stage_results)

    assert len(summaries) == 2
    assert summaries["train"]["status"] == StageStatus.RAN
    assert summaries["evaluate"]["status"] == StageStatus.CACHED


def test_convert_results_empty_dict() -> None:
    """convert_results handles empty stage results."""
    summaries = _run_common.convert_results({})
    assert summaries == {}


# =============================================================================
# validate_display_mode Tests
# =============================================================================


def test_validate_display_mode_raises_for_tui_and_json() -> None:
    """validate_display_mode raises when --tui and --jsonl both set."""
    with pytest.raises(click.ClickException, match="--tui and --jsonl are mutually exclusive"):
        _run_common.validate_display_mode(tui_flag=True, as_json=True)


def test_validate_display_mode_accepts_tui_only() -> None:
    """validate_display_mode accepts --tui alone."""
    _run_common.validate_display_mode(tui_flag=True, as_json=False)
    # Should not raise


def test_validate_display_mode_accepts_json_only() -> None:
    """validate_display_mode accepts --jsonl alone."""
    _run_common.validate_display_mode(tui_flag=False, as_json=True)
    # Should not raise


def test_validate_display_mode_accepts_neither() -> None:
    """validate_display_mode accepts neither flag."""
    _run_common.validate_display_mode(tui_flag=False, as_json=False)
    # Should not raise


# =============================================================================
# resolve_on_error Tests
# =============================================================================


def test_resolve_on_error_default_is_fail() -> None:
    """resolve_on_error returns FAIL when neither flag is set."""
    from pivot.types import OnError

    result = _run_common.resolve_on_error(fail_fast=False, keep_going=False)
    assert result == OnError.FAIL


def test_resolve_on_error_fail_fast_returns_fail() -> None:
    """resolve_on_error returns FAIL when --fail-fast is set."""
    from pivot.types import OnError

    result = _run_common.resolve_on_error(fail_fast=True, keep_going=False)
    assert result == OnError.FAIL


def test_resolve_on_error_keep_going_returns_keep_going() -> None:
    """resolve_on_error returns KEEP_GOING when --keep-going is set."""
    from pivot.types import OnError

    result = _run_common.resolve_on_error(fail_fast=False, keep_going=True)
    assert result == OnError.KEEP_GOING


def test_resolve_on_error_both_flags_raises() -> None:
    """resolve_on_error raises when both flags are set."""
    with pytest.raises(click.ClickException, match="mutually exclusive"):
        _run_common.resolve_on_error(fail_fast=True, keep_going=True)


@pytest.mark.parametrize("command", ["repro", "run"])
@pytest.mark.parametrize(
    ("values", "message"),
    [
        pytest.param(["gpu"], "must use NAME=POSITIVE_INTEGER", id="missing-capacity"),
        pytest.param(["gpu=0"], "capacity must be a positive integer", id="zero"),
        pytest.param(["gpu=1", "GPU=2"], "'gpu' was supplied more than once", id="repeated"),
    ],
)
def test_resources_option_refuses_bad_capacity(
    runner: click.testing.CliRunner, command: str, values: list[str], message: str
) -> None:
    """repro and run share one --resources option with the same parsing."""
    args = [command]
    for value in values:
        args += ["--resources", value]

    result = runner.invoke(cli.cli, args)

    assert result.exit_code == 2, result.output
    assert "--resources" in result.output, result.output
    assert message in result.output, result.output


@pytest.mark.parametrize("command", ["repro", "run"])
def test_resources_option_documented_on_run_commands(
    runner: click.testing.CliRunner, command: str
) -> None:
    result = runner.invoke(cli.cli, [command, "--help"])

    assert result.exit_code == 0, result.output
    assert "--resources NAME=CAPACITY" in result.output, result.output
    assert "Set a scheduler resource" in result.output, result.output


def test_run_tui_with_engine_retries_poller_connect(
    mocker: MockerFixture, tmp_path: pathlib.Path
) -> None:
    """run_tui_with_engine retries poller connect after failures."""
    app = _FakeApp()
    socket_path = tmp_path / "pivot.sock"
    result_future: concurrent.futures.Future[str] = concurrent.futures.Future()

    _FakeRpcPivotClient.instances = []
    _FakeRpcPivotClient.failures_before_success = 2

    # The poller stops retrying once the engine finishes or the TUI exits, so keep both
    # running until the poller has connected.
    async def _engine_fn(socket_ready: threading.Event) -> str:
        import anyio

        socket_ready.set()
        with anyio.fail_after(10):
            while app.event_poller is None:
                await anyio.sleep(0.01)
        return "ok"

    def _run_until_connected() -> None:
        import time

        app.ran = True
        deadline = time.monotonic() + 10
        while app.event_poller is None and time.monotonic() < deadline:
            time.sleep(0.01)
        app.return_code = 0

    app.run = _run_until_connected
    mocker.patch.object(_run_common, "_POLLER_CONNECT_RETRY_S", 0.01)
    mocker.patch.object(pivot_tui.rpc_client_impl, "RpcPivotClient", _FakeRpcPivotClient)
    mocker.patch.object(pivot_tui.event_poller, "EventPoller", _FakeEventPoller)

    _run_common.run_tui_with_engine(
        app,
        _engine_fn,
        socket_path,
        result_future=result_future,
    )

    assert app.ran is True
    assert _FakeRpcPivotClient.instances, "Expected poller client to be created"
    poller_client = _FakeRpcPivotClient.instances[0]
    assert poller_client.connect_attempts == 3, "Should retry poller connect"
    assert result_future.result(timeout=1) == "ok"


def test_run_tui_with_engine_skips_setting_done_future(tmp_path: pathlib.Path) -> None:
    """run_tui_with_engine does not set result on completed futures."""
    app = _FakeApp()
    socket_path = tmp_path / "pivot.sock"
    result_future = _DoneFuture()

    async def _engine_fn(socket_ready: threading.Event) -> str:
        socket_ready.set()
        return "ok"

    _FakeRpcPivotClient.instances = []
    _FakeRpcPivotClient.failures_before_success = 0

    async def _fake_sleep(_duration: float) -> None:
        return None

    with (
        pytest.MonkeyPatch.context() as monkeypatch,
    ):
        monkeypatch.setattr("pivot.cli._run_common.anyio.sleep", _fake_sleep, raising=True)
        monkeypatch.setattr(pivot_tui.rpc_client_impl, "RpcPivotClient", _FakeRpcPivotClient)
        monkeypatch.setattr(pivot_tui.event_poller, "EventPoller", _FakeEventPoller)

        _run_common.run_tui_with_engine(
            app,
            _engine_fn,
            socket_path,
            result_future=result_future,
        )

    assert result_future.set_result_called is False
    assert result_future.set_exception_called is False


def test_run_tui_with_engine_exits_nonzero_when_app_crashes(
    mocker: MockerFixture, tmp_path: pathlib.Path
) -> None:
    """A TUI that exits with a non-zero return code (unhandled exception) fails the command."""
    app = _FakeApp(run_return_code=1)

    async def _engine_fn(socket_ready: threading.Event) -> None:
        socket_ready.set()

    _FakeRpcPivotClient.instances = []
    _FakeRpcPivotClient.failures_before_success = 0
    mocker.patch.object(pivot_tui.rpc_client_impl, "RpcPivotClient", _FakeRpcPivotClient)
    mocker.patch.object(pivot_tui.event_poller, "EventPoller", _FakeEventPoller)

    with pytest.raises(SystemExit) as exc_info:
        _run_common.run_tui_with_engine(
            app,
            _engine_fn,
            tmp_path / "pivot.sock",
            oneshot=False,
            suppress_keyboard_interrupt=True,
        )

    assert exc_info.value.code == 1


def test_run_tui_with_engine_watch_engine_crash_exits_tui_and_fails(
    mocker: MockerFixture, tmp_path: pathlib.Path
) -> None:
    """A watch-mode engine that crashes ends the TUI and fails the command with its error."""
    import time

    import pivot_tui.run as tui_run

    app = _FakeApp()

    def _run_until_shutdown() -> None:
        app.ran = True
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if any(isinstance(m, tui_run.TuiShutdown) for m in app.posted):
                break
            time.sleep(0.01)
        app.return_code = 1

    app.run = _run_until_shutdown

    async def _engine_fn(socket_ready: threading.Event) -> None:
        socket_ready.set()
        raise RuntimeError("engine crashed")

    mocker.patch.object(pivot_tui.rpc_client_impl, "RpcPivotClient", _FakeRpcPivotClient)
    mocker.patch.object(pivot_tui.event_poller, "EventPoller", _FakeEventPoller)

    with pytest.raises(RuntimeError, match="engine crashed"):
        _run_common.run_tui_with_engine(
            app,
            _engine_fn,
            tmp_path / "pivot.sock",
            oneshot=False,
            suppress_keyboard_interrupt=True,
        )

    shutdowns = [m for m in app.posted if isinstance(m, tui_run.TuiShutdown)]
    assert len(shutdowns) == 1
    assert shutdowns[0].error is not None
    assert "engine crashed" in shutdowns[0].error


def test_run_tui_with_engine_watch_quit_while_engine_runs_succeeds(
    mocker: MockerFixture, tmp_path: pathlib.Path
) -> None:
    """Quitting the watch TUI while the engine is still running returns normally (exit 0)."""
    import threading

    import anyio

    app = _FakeApp()
    release_engine = threading.Event()
    engine_threads_before = set(threading.enumerate())

    async def _engine_fn(socket_ready: threading.Event) -> None:
        socket_ready.set()
        while not release_engine.is_set():
            await anyio.sleep(0.01)

    mocker.patch.object(pivot_tui.rpc_client_impl, "RpcPivotClient", _FakeRpcPivotClient)
    mocker.patch.object(pivot_tui.event_poller, "EventPoller", _FakeEventPoller)

    try:
        _run_common.run_tui_with_engine(
            app,
            _engine_fn,
            tmp_path / "pivot.sock",
            oneshot=False,
            suppress_keyboard_interrupt=True,
        )
    finally:
        release_engine.set()
        for thread in set(threading.enumerate()) - engine_threads_before:
            thread.join(timeout=5)

    assert app.ran is True


def test_run_tui_with_engine_prints_a_warning_once_when_logged_before_and_during_the_tui(
    mocker: MockerFixture, tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A watch session checks the tracked files on every run. When the engine's first check
    logs its warning before the main thread starts the TUI, and a later run logs the same
    warning while the TUI runs, the user sees it once. It runs under Pivot's logging hooks,
    which the CLI installs before any command runs."""
    import anyio

    app = _FakeApp()
    tui_running = threading.Event()
    logged_during_tui = threading.Event()
    logger = logging.getLogger("pivot.executor.core")
    warning = "Tracked file 'x.txt' has changed since tracking."

    async def _engine_fn(socket_ready: threading.Event) -> str:
        logger.warning(warning)  # the startup run's check, before the TUI starts
        socket_ready.set()
        with anyio.fail_after(10):
            while not tui_running.is_set():
                await anyio.sleep(0.01)
        logger.warning(warning)  # a later run's check, while the TUI runs
        logged_during_tui.set()
        return "ok"

    def _run_until_logged() -> None:
        app.ran = True
        tui_running.set()
        assert logged_during_tui.wait(10), "the engine never logged while the TUI ran"
        app.return_code = 0

    app.run = _run_until_logged
    _FakeRpcPivotClient.instances = []
    _FakeRpcPivotClient.failures_before_success = 0
    mocker.patch.object(pivot_tui.rpc_client_impl, "RpcPivotClient", _FakeRpcPivotClient)
    mocker.patch.object(pivot_tui.event_poller, "EventPoller", _FakeEventPoller)
    root = logging.getLogger()
    handler = logging.StreamHandler(sys.stderr)
    root.addHandler(handler)
    result_future: concurrent.futures.Future[str] = concurrent.futures.Future()
    try:
        with cli._plain_logs():
            _run_common.run_tui_with_engine(
                app, _engine_fn, tmp_path / "pivot.sock", result_future=result_future
            )
    finally:
        root.removeHandler(handler)

    printed = capsys.readouterr().err
    assert printed.count(warning) == 1, printed
    assert result_future.result(timeout=1) == "ok"


def test_run_tui_with_engine_stops_poller_when_engine_finishes_before_connect(
    mocker: MockerFixture, tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A one-shot engine that finishes before the poller connects ends the poller thread.

    The engine removes its socket on exit, so a poller still retrying connect must stop
    when the engine (and TUI) finish, not keep retrying after the command returns.
    """
    import threading
    import time

    app = _FakeApp()
    result_future: concurrent.futures.Future[str] = concurrent.futures.Future()

    async def _engine_fn(socket_ready: threading.Event) -> str:
        socket_ready.set()
        return "ok"

    class _SlowFirstConnectClient:
        connect_calls: int = 0

        async def connect(self, _socket_path: pathlib.Path) -> None:
            type(self).connect_calls += 1
            if type(self).connect_calls == 1:
                time.sleep(3.0)
            raise OSError("socket removed: engine already finished")

        async def disconnect(self) -> None:
            return None

        def end_calls(self) -> None:
            return None

    mocker.patch.object(pivot_tui.rpc_client_impl, "RpcPivotClient", _SlowFirstConnectClient)
    mocker.patch.object(pivot_tui.event_poller, "EventPoller", _FakeEventPoller)
    threads_before = set(threading.enumerate())

    with caplog.at_level(logging.DEBUG, logger="pivot.cli._run_common"):
        _run_common.run_tui_with_engine(
            app,
            _engine_fn,
            tmp_path / "pivot.sock",
            result_future=result_future,
        )

    new_threads = [t for t in threading.enumerate() if t not in threads_before and t.is_alive()]
    assert new_threads == [], f"poller thread still alive after return: {new_threads}"
    assert [r for r in caplog.records if r.levelno >= logging.ERROR] == []
    assert result_future.result(timeout=1) == "ok"


@pytest.mark.parametrize(
    "checks_before_tui",
    [
        pytest.param(False, id="every-check-while-the-tui-runs"),
        pytest.param(True, id="startup-check-before-the-tui-holds-output"),
    ],
)
def test_run_tui_with_engine_watch_prints_a_repeated_warning_once(
    mocker: MockerFixture,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    checks_before_tui: bool,
) -> None:
    """A watch session checks the tracked files on every run. Its warning reaches the terminal
    once, whether the startup run's check comes before the TUI holds console output or after.
    It runs under Pivot's logging hooks, which the CLI installs before any command runs."""
    import time

    import anyio

    import pivot_tui.run as tui_run

    root = logging.getLogger()
    handler = logging.StreamHandler(sys.stderr)
    root.addHandler(handler)
    logger = logging.getLogger("pivot.executor.core")
    app = _FakeApp()
    tui_running = threading.Event()

    async def _engine_fn(socket_ready: threading.Event) -> None:
        if checks_before_tui:
            logger.warning("tracked file changed")  # the startup run's check
        socket_ready.set()
        while not tui_running.is_set():
            await anyio.sleep(0.01)
        if not checks_before_tui:
            logger.warning("tracked file changed")  # the startup run's check
        logger.warning("tracked file changed")  # a later run's check

    def _run_until_shutdown() -> None:
        app.ran = True
        tui_running.set()
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if any(isinstance(m, tui_run.TuiShutdown) for m in app.posted):
                break
            time.sleep(0.01)
        app.return_code = 0

    app.run = _run_until_shutdown
    mocker.patch.object(pivot_tui.rpc_client_impl, "RpcPivotClient", _FakeRpcPivotClient)
    mocker.patch.object(pivot_tui.event_poller, "EventPoller", _FakeEventPoller)
    try:
        with cli._plain_logs():
            _run_common.run_tui_with_engine(
                app,
                _engine_fn,
                tmp_path / "pivot.sock",
                oneshot=False,
                suppress_keyboard_interrupt=True,
            )
    finally:
        root.removeHandler(handler)

    printed = capsys.readouterr().err
    assert printed.count("tracked file changed") == 1, printed


def test_defer_console_logging_prints_each_distinct_failure(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A stage that fails twice in a watch session with different errors gets both printed."""
    root = logging.getLogger()
    handler = logging.StreamHandler(sys.stderr)
    root.addHandler(handler)
    logger = logging.getLogger("pivot.engine.engine")
    try:
        with _run_common.defer_console_logging():
            for error in (ValueError("first failure"), KeyError("second failure")):
                # As the engine logs a stage whose worker raised
                logger.error("Stage %s failed: %s", "demo/train", exceptions.describe_error(error))
        after = capsys.readouterr()
    finally:
        root.removeHandler(handler)

    assert "first failure" in after.err, after.err
    assert "second failure" in after.err, after.err


def test_defer_console_logging_holds_a_record_whose_argument_repr_raises(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An argument whose repr raises makes the logging call raise nothing, as without the TUI;
    the record prints once the TUI exits."""

    class _NoRepr:
        @override
        def __str__(self) -> str:
            return "value"

        @override
        def __repr__(self) -> str:
            raise RuntimeError("no repr")

    root = logging.getLogger()
    handler = logging.StreamHandler(sys.stderr)
    root.addHandler(handler)
    try:
        with _run_common.defer_console_logging():
            logging.getLogger("pivot.engine").warning("got %s", _NoRepr())
        after = capsys.readouterr()
    finally:
        root.removeHandler(handler)

    assert after.err == "got value\n", after.err


@pytest.mark.parametrize(
    ("error_at_exit", "printed"),
    [
        pytest.param(None, [], id="fixed-before-exit"),
        pytest.param("boom", ["Pipeline invalid - waiting for fix"], id="still-invalid-at-exit"),
        pytest.param("other", [], id="replaced-by-another-error"),
    ],
)
def test_run_tui_with_engine_prints_a_pipeline_error_only_while_the_tui_shows_it(
    mocker: MockerFixture,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    error_at_exit: str | None,
    printed: list[str],
) -> None:
    """A watch session whose pipeline broke and was fixed while the TUI ran prints no stale
    "Pipeline invalid" after exit; one the engine still reports when the TUI exits prints."""
    import anyio

    app = _FakeApp()
    tui_running = threading.Event()
    logged = threading.Event()
    logger = logging.getLogger(engine_mod.__name__)

    async def _engine_fn(socket_ready: threading.Event) -> None:
        socket_ready.set()
        with anyio.fail_after(10):
            while not tui_running.is_set():
                await anyio.sleep(0.01)
        logger.error(
            "Pipeline invalid - waiting for fix",
            extra={"pivot_condition": (engine_mod.PIPELINE_ERROR_CONDITION, "boom")},
        )
        logged.set()

    def _run_until_logged() -> None:
        app.ran = True
        tui_running.set()
        assert logged.wait(10), "the engine never logged while the TUI ran"
        app.return_code = 0

    app.run = _run_until_logged
    _FakeRpcPivotClient.instances = []
    _FakeRpcPivotClient.failures_before_success = 0
    mocker.patch.object(pivot_tui.rpc_client_impl, "RpcPivotClient", _FakeRpcPivotClient)
    mocker.patch.object(pivot_tui.event_poller, "EventPoller", _FakeEventPoller)
    root = logging.getLogger()
    handler = logging.StreamHandler(sys.stderr)
    root.addHandler(handler)
    try:
        _run_common.run_tui_with_engine(
            app,
            _engine_fn,
            tmp_path / "pivot.sock",
            conditions=lambda: {engine_mod.PIPELINE_ERROR_CONDITION: error_at_exit},
            oneshot=False,
            suppress_keyboard_interrupt=True,
        )
    finally:
        root.removeHandler(handler)

    assert capsys.readouterr().err.splitlines() == printed


def test_run_tui_with_engine_prints_the_pipeline_error_the_tui_shows_after_a_second_break(
    mocker: MockerFixture, tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A watch session whose pipeline broke one way and then another while the TUI ran, and
    is still broken the second way when the TUI exits, prints that error's lines once, as
    plain `pivot repro --watch` prints them for the second break."""
    import anyio

    app = _FakeApp()
    tui_running = threading.Event()
    logged = threading.Event()
    logger = logging.getLogger(engine_mod.__name__)
    error = "invalid syntax (pipeline.py, line 33)"

    def _log_break(message: str) -> None:
        condition = {"pivot_condition": (engine_mod.PIPELINE_ERROR_CONDITION, message)}
        logger.warning(f"Pipeline invalid: {message}", extra=condition)
        logger.error("Pipeline invalid - waiting for fix", extra=condition)

    async def _engine_fn(socket_ready: threading.Event) -> None:
        socket_ready.set()
        with anyio.fail_after(10):
            while not tui_running.is_set():
                await anyio.sleep(0.01)
        _log_break("invalid syntax (pipeline.py, line 29)")
        _log_break(error)
        logged.set()

    def _run_until_logged() -> None:
        app.ran = True
        tui_running.set()
        assert logged.wait(10), "the engine never logged while the TUI ran"
        app.return_code = 0

    app.run = _run_until_logged
    _FakeRpcPivotClient.instances = []
    _FakeRpcPivotClient.failures_before_success = 0
    mocker.patch.object(pivot_tui.rpc_client_impl, "RpcPivotClient", _FakeRpcPivotClient)
    mocker.patch.object(pivot_tui.event_poller, "EventPoller", _FakeEventPoller)
    root = logging.getLogger()
    handler = logging.StreamHandler(sys.stderr)
    root.addHandler(handler)
    try:
        _run_common.run_tui_with_engine(
            app,
            _engine_fn,
            tmp_path / "pivot.sock",
            conditions=lambda: {engine_mod.PIPELINE_ERROR_CONDITION: error},
            oneshot=False,
            suppress_keyboard_interrupt=True,
        )
    finally:
        root.removeHandler(handler)

    assert capsys.readouterr().err.splitlines() == [
        f"Pipeline invalid: {error}",
        "Pipeline invalid - waiting for fix",
    ]


@pytest.mark.parametrize(
    "again_while_the_tui_runs",
    [
        pytest.param(False, id="logged-once"),
        pytest.param(True, id="logged-again-while-the-tui-runs"),
    ],
)
def test_run_tui_with_engine_prints_a_warning_the_engine_was_writing_as_the_tui_started(
    mocker: MockerFixture,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    again_while_the_tui_runs: bool,
) -> None:
    """The engine thread's warning passes the console handler's filters just before the TUI
    starts, and the handler writes it only after the TUI took over stderr (a descheduled thread
    on a busy machine). The user sees the warning once after the TUI exits, as for a warning
    logged while the TUI runs, and also when a watch session's later run logs it again. It runs
    under Pivot's logging hooks, which the CLI installs before any command runs."""
    import io

    app = _FakeApp()
    in_emit = threading.Event()
    tui_owns_stderr = threading.Event()
    logged = threading.Event()
    warning = "Tracked file 'x.txt' has changed since tracking."

    class _EngineWritesLate(logging.StreamHandler):  # pyright: ignore[reportMissingTypeArgument]
        """Writes to whatever sys.stderr is when it writes, as the CLI's console handler does."""

        @property
        @override
        def stream(self) -> object:
            return sys.stderr

        @stream.setter
        def stream(self, _value: object) -> None:
            pass

        @override
        def emit(self, record: logging.LogRecord) -> None:
            if threading.current_thread() is not threading.main_thread():
                in_emit.set()
                # Descheduled between the filters and the write: the TUI may start meanwhile.
                tui_owns_stderr.wait(2)
            super().emit(record)

    async def _engine_fn(socket_ready: threading.Event) -> str:
        socket_ready.set()
        engine_logger = logging.getLogger("pivot.executor.core")
        engine_logger.warning(warning)
        if again_while_the_tui_runs:
            engine_logger.warning(warning)  # a later watch run's check, while the TUI runs
        logged.set()
        return "ok"

    def _run_as_textual() -> None:
        # Textual sends sys.stderr to its own capture while the app runs, and drops what the
        # app does not route to a widget.
        app.ran = True
        terminal, sys.stderr = sys.stderr, io.StringIO()
        try:
            tui_owns_stderr.set()
            assert logged.wait(10), "the engine never logged"
        finally:
            sys.stderr = terminal
        app.return_code = 0

    app.run = _run_as_textual
    real_start = threading.Thread.start

    def _start_tui_once_the_engine_is_writing(thread: threading.Thread) -> None:
        # The main thread starts the event poller just before it starts the TUI.
        if thread.name == _run_common.POLLER_THREAD_NAME:
            assert in_emit.wait(10), "the engine never wrote its warning"
        real_start(thread)

    mocker.patch.object(threading.Thread, "start", _start_tui_once_the_engine_is_writing)
    _FakeRpcPivotClient.instances = []
    _FakeRpcPivotClient.failures_before_success = 0
    mocker.patch.object(pivot_tui.rpc_client_impl, "RpcPivotClient", _FakeRpcPivotClient)
    mocker.patch.object(pivot_tui.event_poller, "EventPoller", _FakeEventPoller)
    root = logging.getLogger()
    handler = _EngineWritesLate()
    root.addHandler(handler)
    result_future: concurrent.futures.Future[str] = concurrent.futures.Future()
    try:
        with cli._plain_logs():
            _run_common.run_tui_with_engine(
                app, _engine_fn, tmp_path / "pivot.sock", result_future=result_future
            )
    finally:
        root.removeHandler(handler)

    assert capsys.readouterr().err.count(warning) == 1
    assert result_future.result(timeout=1) == "ok"


@dataclasses.dataclass
class _RealPollerRun:
    path: pathlib.Path
    held: threading.Event = dataclasses.field(default_factory=threading.Event)
    disconnected: threading.Event = dataclasses.field(default_factory=threading.Event)
    waits: socket_waits.SocketWaits | None = None
    stopped: float = 0.0
    ended: float = 0.0
    failures: list[str] = dataclasses.field(default_factory=list)

    async def engine_fn(self, ready: threading.Event) -> str:
        with anyio.fail_after(10):
            async with fake_server.FakeRpcServer() as server:
                watchdog = asyncio.get_running_loop().call_later(8, self.rescue, server)
                try:
                    server.hold_reply("events_since")
                    await server.start(self.path)
                    ready.set()
                    await server.wait_for_request("events_since")
                    self.held.set()
                    while not self.disconnected.is_set():
                        await anyio.sleep(0.001)
                finally:
                    await server.stop()
                    watchdog.cancel()
        return "finished"

    def rescue(self, server: fake_server.FakeRpcServer) -> None:
        self.failures.append("watchdog rescued the held poller's sockets")
        server.close_connections()
        if server._wake is not None:
            server._wake.set()
        self.disconnected.set()


@final
class _RecordedPollerClient(pivot_tui.rpc_client_impl.RpcPivotClient):
    def __init__(self, state: _RealPollerRun) -> None:
        super().__init__()
        self.state = state
        self.recording: contextlib.AbstractContextManager[socket_waits.SocketWaits] | None = None

    @override
    async def connect(self, socket_path: pathlib.Path) -> None:
        if self.recording is None:
            self.recording = socket_waits.record_socket_waits()
            self.state.waits = self.recording.__enter__()
        await super().connect(socket_path)

    @override
    async def disconnect(self) -> None:
        try:
            await super().disconnect()
        finally:
            self.state.ended = time.monotonic()
            if self.recording is not None:
                self.recording.__exit__(None, None, None)
                self.recording = None
            self.state.disconnected.set()


@final
class _HeldPollerApp(_FakeApp):
    def __init__(self, state: _RealPollerRun) -> None:
        super().__init__()
        self.state = state
        self.after_stop = list[object]()

    @override
    def run(self) -> None:
        self.ran = True
        assert self.state.held.wait(8), "the real poller never reached its held events_since"
        self.return_code = 0

    @override
    def post_message(self, message: object) -> bool:
        if self.state.stopped and isinstance(message, pivot_tui.run.TuiUpdate):
            self.after_stop.append(message)
        return super().post_message(message)


def _helper_record_poller_stop(
    poller: pivot_tui.event_poller.EventPoller,
    state: _RealPollerRun,
    original: Callable[[pivot_tui.event_poller.EventPoller], None],
) -> None:
    state.stopped = time.monotonic()
    original(poller)


def test_run_tui_with_engine_stops_its_poller_without_a_cancelled_wait(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
) -> None:
    state = _RealPollerRun(tmp_path / "real.sock")
    app = _HeldPollerApp(state)
    result: concurrent.futures.Future[str] = concurrent.futures.Future()
    mocker.patch.object(executor_core, "start_resource_trackers", autospec=True)
    monkeypatch.setattr(
        pivot_tui.rpc_client_impl, "RpcPivotClient", functools.partial(_RecordedPollerClient, state)
    )
    original = pivot_tui.event_poller.EventPoller.stop
    monkeypatch.setattr(
        pivot_tui.event_poller.EventPoller,
        "stop",
        functools.partialmethod(_helper_record_poller_stop, state, original),
    )
    _run_common.run_tui_with_engine(app, state.engine_fn, state.path, result_future=result)
    assert result.result(timeout=1) == "finished", "the command did not return the engine result"
    assert state.stopped and time.monotonic() - state.stopped < 2, (
        "the poller thread outlasted stop by 2 s"
    )
    assert not app.after_stop, "the poller posted TuiUpdate after stop returned"
    assert not state.failures, state.failures
    assert state.waits is not None, "the detector was not installed on the poller's own loop"
    state.waits.assert_clean()


@final
class _WatchBarrierApp(_FakeApp):
    entries: list[threading.Event]
    error: BaseException | None
    returning: threading.Event
    engine_error_posted: threading.Event
    engine_error: str | None

    def __init__(
        self, entries: list[threading.Event], *, error: BaseException | None = None
    ) -> None:
        super().__init__()
        self.entries = entries
        self.error = error
        self.returning = threading.Event()
        self.engine_error_posted = threading.Event()
        self.engine_error = None

    @override
    def run(self) -> None:
        for entered in self.entries:
            assert entered.wait(5), "the app's engine or watcher never reached its entry barrier"
        self.ran = True
        self.return_code = 0
        self.returning.set()
        if self.error is not None:
            raise self.error

    @override
    def post_message(self, message: object) -> bool:
        if isinstance(message, pivot_tui.run.TuiShutdown) and message.error is not None:
            self.engine_error = message.error
            self.engine_error_posted.set()
        return super().post_message(message)


@final
class _WatchEngine:
    source: watch_source_support.RecordedSource
    script: watch_source_support.WatchScript
    send: MemoryObjectSendStream[engine_types.InputEvent]
    receive: MemoryObjectReceiveStream[engine_types.InputEvent]
    worker_entered: threading.Event
    worker_release: threading.Event
    worker_returned: threading.Event
    cancellation_seen: threading.Event
    ended: threading.Event
    loop: asyncio.AbstractEventLoop | None
    scope: anyio.CancelScope | None
    thread: threading.Thread | None

    def __init__(self, root: pathlib.Path, script: watch_source_support.WatchScript) -> None:
        self.source = watch_source_support.RecordedSource(watch_paths=[root])
        self.script = script
        self.send, self.receive = anyio.create_memory_object_stream[engine_types.InputEvent](10)
        self.worker_entered = threading.Event()
        self.worker_release = threading.Event()
        self.worker_returned = threading.Event()
        self.cancellation_seen = threading.Event()
        self.ended = threading.Event()
        self.loop = None
        self.scope = None
        self.thread = None

    def _held_worker(self) -> None:
        self.worker_entered.set()
        self.worker_release.wait()
        self.worker_returned.set()

    async def _unrelated_work(self) -> None:
        await anyio.to_thread.run_sync(self._held_worker)

    async def engine_fn(self, ready: threading.Event) -> None:
        self.thread = threading.current_thread()
        self.loop = asyncio.get_running_loop()
        try:
            with anyio.CancelScope() as scope:
                self.scope = scope
                async with anyio.create_task_group() as group:
                    group.start_soon(self.source.run, self.send)
                    group.start_soon(self._unrelated_work)
                    ready.set()
                    try:
                        await anyio.sleep_forever()
                    finally:
                        self.cancellation_seen.set()
        finally:
            self.ended.set()

    async def startup_fn(self, ready: threading.Event) -> None:
        self.thread = threading.current_thread()
        self.loop = asyncio.get_running_loop()
        try:
            with anyio.CancelScope() as scope:
                self.scope = scope
                ready.set()
                await anyio.to_thread.run_sync(self._held_worker)
                await self.source.run(self.send)
        finally:
            self.ended.set()

    async def teardown_fn(self, ready: threading.Event) -> None:
        self.thread = threading.current_thread()
        self.loop = asyncio.get_running_loop()
        try:
            with anyio.CancelScope() as scope:
                self.scope = scope
                ready.set()
                try:
                    await anyio.sleep_forever()
                finally:
                    self.cancellation_seen.set()
                    raise RuntimeError("cancellation teardown failed")
        finally:
            self.ended.set()

    def close(self) -> None:
        self.script.release_all()
        self.worker_release.set()
        if not self.ended.is_set() and self.loop is not None and self.scope is not None:
            self.loop.call_soon_threadsafe(self.scope.cancel)
        if self.thread is not None:
            self.thread.join(timeout=5)
            assert not self.thread.is_alive(), "the test's engine thread did not finish"
        self.send.close()
        self.receive.close()


def _helper_watch_cleanup_controller(
    watched: _WatchEngine,
    returned: threading.Event,
    result: concurrent.futures.Future[None],
    interrupt: bool,
) -> None:
    try:
        call = watched.script.wait_for_call()
        assert watched.cancellation_seen.wait(5), "watch quit never requested engine cancellation"
        assert call.stop_observed.wait(5), "watch quit did not signal its watcher"
        assert watched.source.stop_entered.wait(5), "the CLI never entered its watcher cleanup"
        assert not watched.source.stop_returned.wait(0.1), (
            "the watcher wait returned before the native-return barrier was released"
        )
        assert not returned.is_set(), "the command returned before the native watcher"
        assert not call.closed.is_set(), "the native-return barrier did not hold"
        if interrupt:
            main_thread = threading.main_thread().ident
            assert main_thread is not None
            signal.pthread_kill(main_thread, signal.SIGINT)
            assert not returned.wait(0.1), "a further interrupt skipped the pending watcher wait"
        call.release.set()
        assert returned.wait(5), "watch quit joined unrelated shielded work"
        assert not watched.worker_returned.is_set(), "the unrelated operation was not held"
    except BaseException as error:
        result.set_exception(error)
    else:
        result.set_result(None)
    finally:
        watched.script.release_all()
        watched.worker_release.set()


def _helper_watch_cleanup_case(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
    *,
    app_error: BaseException | None = None,
    interrupt: bool = False,
) -> tuple[_WatchEngine, _WatchBarrierApp, BaseException | None]:
    script = watch_source_support.WatchScript()
    monkeypatch.setattr(watchfiles, "awatch", script.awatch)
    watched = _WatchEngine(tmp_path, script)
    # The app observes watcher entry directly, not a fabricated engine status.
    app = _WatchBarrierApp([script.entered, watched.worker_entered], error=app_error)
    returned = threading.Event()
    result: concurrent.futures.Future[None] = concurrent.futures.Future()
    controller = threading.Thread(
        target=_helper_watch_cleanup_controller,
        args=(watched, returned, result, interrupt),
        daemon=True,
    )
    mocker.patch.object(pivot_tui.rpc_client_impl, "RpcPivotClient", _FakeRpcPivotClient)
    mocker.patch.object(pivot_tui.event_poller, "EventPoller", _FakeEventPoller)
    caught: BaseException | None = None
    controller.start()
    try:
        _run_common.run_tui_with_engine(
            app,
            watched.engine_fn,
            tmp_path / "pivot.sock",
            oneshot=False,
            watch_source=watched.source,
        )
    except BaseException as error:
        caught = error
    finally:
        returned.set()
        controller.join(timeout=10)
        watched.close()
    assert not controller.is_alive(), "the test's watcher controller did not finish"
    result.result(timeout=1)
    assert script.calls[0].closed.is_set(), "the command returned with its watcher open"
    watched.source.stop_and_wait()
    assert app.ran
    return watched, app, caught


def test_watch_tui_quit_waits_for_its_watcher_not_unrelated_engine_work(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture
) -> None:
    watched, _, error = _helper_watch_cleanup_case(tmp_path, monkeypatch, mocker)
    assert error is None, repr(error)
    assert watched.cancellation_seen.is_set(), "the watch engine was not cancelled"


@pytest.mark.parametrize(
    "error_type", [RuntimeError, KeyboardInterrupt], ids=["error", "interrupt"]
)
def test_watch_tui_failure_finishes_watcher_cleanup_before_raising(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
    error_type: type[BaseException],
) -> None:
    original = error_type("the app failed")
    watched, _, error = _helper_watch_cleanup_case(
        tmp_path, monkeypatch, mocker, app_error=original
    )
    assert error is original, "watch cleanup replaced or suppressed the app's original exception"
    assert watched.cancellation_seen.is_set()


def test_watch_tui_interrupt_during_cleanup_still_waits_for_watcher(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture
) -> None:
    original = KeyboardInterrupt("first quit")
    _, _, error = _helper_watch_cleanup_case(
        tmp_path, monkeypatch, mocker, app_error=original, interrupt=True
    )
    assert error is original, "a further interrupt replaced the original quit"


def _helper_startup_quit_controller(
    app: _WatchBarrierApp,
    watched: _WatchEngine,
    returned: threading.Event,
    result: concurrent.futures.Future[None],
) -> None:
    try:
        assert app.returning.wait(5), "the app did not quit during startup"
        assert returned.wait(5), "watch quit joined the shielded startup operation"
        assert not watched.worker_returned.is_set(), "startup was not held through command return"
    except BaseException as error:
        result.set_exception(error)
    else:
        result.set_result(None)
    finally:
        watched.worker_release.set()


def test_watch_tui_quit_before_source_start_prevents_late_watcher_start(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture
) -> None:
    script = watch_source_support.WatchScript()
    monkeypatch.setattr(watchfiles, "awatch", script.awatch)
    watched = _WatchEngine(tmp_path, script)
    app = _WatchBarrierApp([watched.worker_entered])
    returned = threading.Event()
    result: concurrent.futures.Future[None] = concurrent.futures.Future()
    controller = threading.Thread(
        target=_helper_startup_quit_controller,
        args=(app, watched, returned, result),
        daemon=True,
    )
    later = watch_source_support.SourceRun(watched.source)
    mocker.patch.object(pivot_tui.rpc_client_impl, "RpcPivotClient", _FakeRpcPivotClient)
    mocker.patch.object(pivot_tui.event_poller, "EventPoller", _FakeEventPoller)
    controller.start()
    try:
        _run_common.run_tui_with_engine(
            app,
            watched.startup_fn,
            tmp_path / "pivot.sock",
            oneshot=False,
            watch_source=watched.source,
        )
        returned.set()
        controller.join(timeout=10)
        result.result(timeout=1)
        assert watched.ended.wait(5), "released startup work did not finish"
        later.start()
        assert later.done.wait(5), "quit left source admission open for a delayed run"
        assert later.error is None, repr(later.error)
        assert script.calls == [], "the source opened a watcher after startup quit"
    finally:
        returned.set()
        watched.close()
        later.close(script)
        controller.join(timeout=10)


async def _helper_already_ended_engine(ready: threading.Event) -> str:
    ready.set()
    return "already ended"


def test_watch_tui_quit_after_source_end_returns_normally(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture
) -> None:
    script = watch_source_support.WatchScript()
    monkeypatch.setattr(watchfiles, "awatch", script.awatch)
    source = sources.FilesystemSource(watch_paths=[tmp_path])
    run = watch_source_support.SourceRun(source)
    stop = watch_source_support.StopCall(source)
    mocker.patch.object(pivot_tui.rpc_client_impl, "RpcPivotClient", _FakeRpcPivotClient)
    mocker.patch.object(pivot_tui.event_poller, "EventPoller", _FakeEventPoller)
    try:
        run.start()
        call = script.wait_for_call()
        stop.start()
        assert call.stop_observed.wait(5)
        call.release.set()
        stop.result()
        assert run.done.wait(5)
        app = _FakeApp()
        _run_common.run_tui_with_engine(
            app,
            _helper_already_ended_engine,
            tmp_path / "pivot.sock",
            oneshot=False,
            watch_source=source,
        )
        source.stop_and_wait()
        assert app.return_code == 0
        assert len(script.calls) == 1, "cleanup of an ended source reopened its watcher"
        assert call.closed.is_set()
    finally:
        run.close(script)
        if stop.thread.ident is not None:
            stop.result()


def _helper_teardown_error_controller(
    app: _WatchBarrierApp,
    script: watch_source_support.WatchScript,
    cancelled: threading.Event,
    result: concurrent.futures.Future[None],
) -> None:
    try:
        call = script.wait_for_call()
        assert cancelled.wait(5), "watch quit did not cancel engine_fn"
        # TuiShutdown is posted after _run_engine_fn has recorded the teardown exception.
        assert app.engine_error_posted.wait(5), "the engine never recorded its teardown error"
        assert call.stop_observed.wait(5), "cleanup never reached the independent watcher"
        assert not call.closed.is_set(), "the watcher completion barrier was not held"
    except BaseException as error:
        result.set_exception(error)
    else:
        result.set_result(None)
    finally:
        script.release_all()


def test_watch_tui_quit_ignores_an_error_from_its_own_cancellation_teardown(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture
) -> None:
    script = watch_source_support.WatchScript()
    monkeypatch.setattr(watchfiles, "awatch", script.awatch)
    watched = _WatchEngine(tmp_path, script)
    run = watch_source_support.SourceRun(watched.source)
    app = _WatchBarrierApp([run.ready])
    result: concurrent.futures.Future[None] = concurrent.futures.Future()
    controller = threading.Thread(
        target=_helper_teardown_error_controller,
        args=(app, script, watched.cancellation_seen, result),
        daemon=True,
    )
    mocker.patch.object(pivot_tui.rpc_client_impl, "RpcPivotClient", _FakeRpcPivotClient)
    mocker.patch.object(pivot_tui.event_poller, "EventPoller", _FakeEventPoller)
    try:
        run.start()
        controller.start()
        _run_common.run_tui_with_engine(
            app,
            watched.teardown_fn,
            tmp_path / "pivot.sock",
            oneshot=False,
            watch_source=watched.source,
        )
        assert app.engine_error == "RuntimeError: cancellation teardown failed"
        assert script.calls[0].closed.is_set(), "quit returned before watcher cleanup"
        controller.join(timeout=10)
        result.result(timeout=1)
    finally:
        script.release_all()
        run.close(script)
        watched.close()
        if controller.ident is not None:
            controller.join(timeout=10)
