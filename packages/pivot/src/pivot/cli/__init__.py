from __future__ import annotations

import contextlib
import contextvars
import functools
import importlib
import inspect
import linecache
import logging
import os
import sys
import traceback
import warnings
from typing import IO, TYPE_CHECKING, Any, NamedTuple, TextIO, TypedDict, cast, override

import click

from pivot import display
from pivot.cli import _terminal_values

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable, MutableMapping
    from types import FrameType, TracebackType

# Command categories for organized help output
COMMAND_CATEGORIES = {
    "Pipeline": ["run", "repro", "status", "verify", "commit"],
    "Sync": ["checkout", "fetch", "get", "import", "pull", "push", "remote", "track", "update"],
    "Inspection": ["dag", "diff", "history", "list", "metrics", "params", "plots", "show"],
    "Other": [
        "init",
        "config",
        "completion",
        "check-ignore",
        "doctor",
        "fingerprint",
        "gc",
        "forget-cache",
    ],
}

# Lazy command registry: command_name -> (module_path, attr_name, help_text)
_LAZY_COMMANDS: dict[str, tuple[str, str, str]] = {
    "init": ("pivot.cli.init", "init", "Initialize a new Pivot project."),
    "run": ("pivot.cli.run", "run", "Execute pipeline stages."),
    "repro": ("pivot.cli.repro", "repro", "Reproduce pipeline with full DAG resolution."),
    "dag": ("pivot.cli.dag", "dag_cmd", "Visualize pipeline DAG."),
    "list": ("pivot.cli.list_cmd", "list_cmd", "List registered stages."),
    "import": (
        "pivot.cli.import_cmd",
        "import_cmd",
        "Import artifact from a remote Pivot repo.",
    ),
    "track": ("pivot.cli.track", "track", "Track files/directories for caching."),
    "status": ("pivot.cli.status", "status", "Show pipeline, tracked files, and remote status."),
    "verify": (
        "pivot.cli.verify",
        "verify",
        "Verify pipeline was reproduced and outputs are available.",
    ),
    "checkout": (
        "pivot.cli.checkout",
        "checkout",
        "Restore tracked files and stage outputs from cache.",
    ),
    "metrics": ("pivot.cli.metrics", "metrics", "Display and compare metrics."),
    "plots": ("pivot.cli.plots", "plots", "Display and compare plots."),
    "params": ("pivot.cli.params", "params", "Display and compare parameters."),
    "remote": ("pivot.cli.remote", "remote", "Manage remote storage for cache synchronization."),
    "push": ("pivot.cli.remote", "push", "Push cached outputs to remote storage."),
    "fetch": ("pivot.cli.remote", "fetch", "Fetch cached outputs from remote to local cache."),
    "pull": ("pivot.cli.remote", "pull", "Pull and restore outputs from remote storage."),
    "diff": ("pivot.cli.data", "diff", "Compare data files against git HEAD."),
    "get": ("pivot.cli.data", "get", "Retrieve files from a specific git revision."),
    "completion": ("pivot.cli.completion", "completion_cmd", "Generate shell completion script."),
    "config": ("pivot.cli.config", "config_cmd", "View and modify Pivot configuration."),
    "history": ("pivot.cli.history", "history", "List recent pipeline runs."),
    "show": ("pivot.cli.history", "show_cmd", "Show details of a specific run."),
    "commit": ("pivot.cli.commit", "commit_command", "Commit current workspace state for stages."),
    "check-ignore": (
        "pivot.cli.check_ignore",
        "check_ignore",
        "Check if paths are ignored by .pivotignore.",
    ),
    "doctor": ("pivot.cli.doctor", "doctor", "Check environment and configuration for issues."),
    "gc": ("pivot.cli.gc", "gc_cmd", "Remove cache objects no record names."),
    "forget-cache": (
        "pivot.cli.forget_cache",
        "forget_cache",
        "Remove a cache from the caches this view of the project lists.",
    ),
    "fingerprint": (
        "pivot.cli.fingerprint",
        "fingerprint",
        "Manage function fingerprinting cache.",
    ),
    "update": (
        "pivot.cli.update",
        "update",
        "Update imported artifacts from source repos.",
    ),
}


_standalone_invocation = contextvars.ContextVar("standalone_invocation", default=False)
# Set by the console entry point for its own ``PivotGroup.main`` call, which takes it: a call
# nested inside that one finds it unset and restores what it found, as an embedder's call does.
_console_call = contextvars.ContextVar("console_call", default=False)
# The handler whose ``StreamHandler.emit`` hook runs in this context, with the text its
# ``Handler.format`` hook last returned in that call. The emit hook leaves alone only that same
# string, returned unchanged, so no text is treated twice and no text added after the hook goes
# untreated. A ``format`` call outside that emission records nothing.
_formatted_text: contextvars.ContextVar[tuple[logging.Handler, str | None] | None] = (
    contextvars.ContextVar("formatted_text", default=None)
)
# The call of a subclass's own ``emit`` that a collector stands in for (``_emit_collected``).
_collected_emission: contextvars.ContextVar[_CollectedEmission | None] = contextvars.ContextVar(
    "collected_emission", default=None
)


def is_standalone_invocation() -> bool:
    """Return whether the current command runs under the console-script entry point, which owns
    the process."""
    return _standalone_invocation.get()


class CliContext(TypedDict):
    """Context object for CLI commands."""

    verbose: bool
    quiet: bool


class _ShownError(click.ClickException):
    """A Click error as the plain CLI shows it: its message, with Click's late fields filled in,
    passed through ``display.terminal_message``, and its exit code. ``error`` is the error
    raised; it is not changed."""

    error: click.ClickException

    def __init__(self, error: click.ClickException) -> None:
        super().__init__(error.message)
        self.error = error
        # Click reads the exit code from the error it shows, and types it as a class variable
        vars(self)["exit_code"] = error.exit_code

    @override
    def format_message(self) -> str:
        return display.terminal_message(self.error.format_message())


class _ShownUsageError(click.UsageError):
    """A usage error as the plain CLI shows it: Click's usage and help hint, then its message,
    late fields filled in, passed through ``display.terminal_message``, and its exit code.
    ``error`` is the error raised; it is not changed."""

    error: click.UsageError

    def __init__(self, error: click.UsageError) -> None:
        super().__init__(error.message, error.ctx)
        self.error = error
        vars(self)["exit_code"] = error.exit_code

    @override
    def format_message(self) -> str:
        if isinstance(self.error, click.MissingParameter):
            return display.terminal_message(_missing_parameter_message(self.error))
        return display.terminal_message(self.error.format_message())

    @override
    def show(self, file: IO[Any] | None = None) -> None:
        # An error that prints in its own way (Click's NoArgsIsHelpError prints the help) does so
        if type(self.error).show is not click.UsageError.show:
            self.error.show(file)
            return
        super().show(file)


def _missing_parameter_message(error: click.MissingParameter) -> str:
    """Click's message for a missing parameter, with the list its type adds at the end (a
    ``Choice``'s ``Choose from:``, then each choice on a line of its own after a tab) laid out
    as Click lays it out. The text between that list's line breaks and tabs, and the rest of
    the message (the parameter's hint, the error's own message), are outside text."""
    message = error.format_message()
    param = error.param
    listed = None if param is None else param.type.get_missing_message(param=param, ctx=error.ctx)
    if not listed or not message.endswith(listed):
        return message
    return display.compose(
        "{head}{listed}",
        head=message.removesuffix(listed),
        listed=display.join("\n\t", listed.split("\n\t")),
    )


def _shown(error: click.ClickException) -> click.ClickException:
    """``error`` as the plain CLI shows it, with its exit code; an error already shown that way
    as it is."""
    if isinstance(error, (_ShownError, _ShownUsageError)):
        return error
    return _ShownUsageError(error) if isinstance(error, click.UsageError) else _ShownError(error)


def _format_warning(
    message: Warning | str,
    category: type[Warning],
    filename: str,
    lineno: int,
    line: str | None = None,
) -> str:
    """``warnings.formatwarning`` for the plain CLI: Python's layout (``<file>:<line>:
    <category>: <message>``, then the source line indented), with the file name, the category's
    name, the message and the source line each escaped as outside text. The source line is read
    by the raw file name, as Python reads it."""
    if line is None:
        line = linecache.getline(filename, lineno)
    shown_message = display.terminal_message(display.text_of(message))
    shown = (
        f"{display.escape_control(filename)}:{lineno}: "
        + f"{display.escape_control(category.__name__)}: {shown_message}\n"
    )
    if line:
        shown += f"  {display.escape_control(line.strip())}\n"
    return shown


@contextlib.contextmanager
def _plain_warnings() -> Generator[None]:
    """Show Python warnings with ``_format_warning`` for one invocation, then put back the
    formatter it found, unless something else replaced it meanwhile. A nested invocation finds
    ``_format_warning`` and puts it back, so the outer one keeps it."""
    previous = warnings.formatwarning
    warnings.formatwarning = _format_warning
    try:
        yield
    finally:
        if warnings.formatwarning is _format_warning:
            warnings.formatwarning = previous


def _loggers() -> list[logging.Logger]:
    """The root logger and every logger created so far."""
    root = logging.getLogger()
    return [root] + [
        item for item in list(root.manager.loggerDict.values()) if isinstance(item, logging.Logger)
    ]


def _collection_for(handler: logging.Handler) -> _CollectedEmission | None:
    """The active collection for this handler, if any."""
    active = _collected_emission.get()
    return active if active is not None and active.handler is handler else None


def _process_stream(handler: logging.Handler) -> TextIO | None:
    """The stream of a ``StreamHandler`` when it is the process's stdout or stderr, read once at
    this call; None for any other handler or stream. While a collector stands in for the stream
    of a subclass's own ``emit``, the stream that call read at its start."""
    if not isinstance(handler, logging.StreamHandler):
        return None
    stream_handler = cast("logging.StreamHandler[TextIO]", handler)
    active = _collection_for(stream_handler)
    stream = active.stream if active is not None else stream_handler.stream
    return (
        stream
        if stream is sys.stderr
        or stream is sys.stdout
        or stream is sys.__stderr__
        or stream is sys.__stdout__
        else None
    )


def _handler_text(
    handler: logging.Handler, record: logging.LogRecord, text: str | None = None
) -> str:
    """The text ``handler`` writes for ``record``, decided at this call in spec Decision 6's order:
    a stream other than the process's stdout or stderr keeps logging's own behaviour; a native
    formatter's line is the native path's; a custom formatter's text is escaped whole on a
    terminal and kept as written elsewhere. ``text`` is a subclass's own ``format`` result,
    unless it returned ``logging.Handler.format``'s text unchanged, and takes the custom rule.
    Inside a collected call of a subclass's own ``emit``, the text stays as the formatter wrote
    it: the collector escapes the whole call once."""
    stream = _process_stream(handler)
    collected = _collection_for(handler) is not None
    if text is None:
        # logging's own Handler.format: the handler's formatter, else logging's default one
        formatter = handler.formatter or cast(
            "logging.Formatter", vars(logging)["_defaultFormatter"]
        )
        if (
            stream is not None
            and not collected
            and _terminal_values.is_native_formatter(formatter, _SafeFormatter)
        ):
            # _SafeFormatter's own format is the native path; logging's would write the record
            return (
                formatter.format(record)
                if type(formatter) is _SafeFormatter
                else _terminal_values.native_line(formatter, record)
            )
        text = formatter.format(record)
    if stream is None or collected or not _terminal_values.is_terminal(stream):
        return text
    return display.escape_control(text)


def _format_record(self: logging.Handler, record: logging.LogRecord) -> str:
    """Record the treated text, inside this handler's own ``_emit_record`` call only, so
    ``emit`` can recognize an unchanged passthrough."""
    result = _handler_text(self, record)
    current = _formatted_text.get()
    if current is not None and current[0] is self:
        _formatted_text.set((self, result))
    return result


def _emit_record(self: logging.StreamHandler[TextIO], record: logging.LogRecord) -> None:
    """``logging.StreamHandler.emit``: one write of the text and the terminator, then a flush;
    a RecursionError goes on and any other error goes to ``handleError``. A subclass's own
    ``format`` result takes the custom formatter's rule unless it returns the base hook's text
    unchanged; the terminator is the handler's own and is never escaped."""
    token = _formatted_text.set((self, None))
    try:
        text = self.format(record)
        recorded = _formatted_text.get()
        if not (recorded is not None and recorded[0] is self and recorded[1] is text):
            text = _handler_text(self, record, text)
        stream = self.stream
        stream.write(text + self.terminator)
        self.flush()
    except RecursionError:  # StreamHandler.emit lets it propagate (issue 36272)
        raise
    except Exception:  # what StreamHandler.emit reports
        self.handleError(record)
    finally:
        _formatted_text.reset(token)


class _StreamCollector:
    """Stands in for the terminal stream of a subclass's own ``emit`` for one call: it keeps the
    text ``write`` and ``writelines`` receive, and forwards every other attribute to the stream.
    ``finish`` writes the call's text to the stream once, escaped, then flushes it; an empty
    collection writes and flushes nothing."""

    _stream: TextIO
    _parts: list[str]

    def __init__(self, stream: TextIO) -> None:
        self._stream = stream
        self._parts = list[str]()

    def write(self, text: object) -> int:
        # A text stream refuses any other type inside emit, where the subclass can see it
        if not isinstance(text, str):
            raise TypeError(f"write() argument must be str, not {type(text).__name__}")
        self._parts.append(text)
        return len(text)

    def writelines(self, lines: Iterable[object]) -> None:
        for text in lines:
            self.write(text)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)

    def finish(self) -> None:
        """Write everything collected through ``display.escape_control``, keeping one final line
        feed raw, and flush the stream. With nothing collected, write and flush nothing. An error
        from the write or the flush goes to the caller."""
        if not self._parts:
            return
        text = "".join(self._parts)
        body = text.removesuffix("\n")
        self._stream.write(display.escape_control(body) + text[len(body) :])
        self._stream.flush()


class _CollectedEmission(NamedTuple):
    handler: logging.Handler
    stream: TextIO  # the stream the call read at its start, which the hooks decide by
    collector: _StreamCollector


def _runs_own_emit(handler: logging.Handler) -> bool:
    """Whether dispatching to ``handler``, a ``StreamHandler``, runs an ``emit`` of its own
    rather than ``StreamHandler.emit`` (Pivot's hook, when it is installed)."""
    # The class dict, read at each call, holds the emit installed or restored at that time.
    return "emit" in vars(handler) or type(handler).emit is not vars(logging.StreamHandler)["emit"]


def _collector_stream(handler: logging.StreamHandler[TextIO]) -> TextIO | _StreamCollector:
    """``stream`` of the class ``_emit_collected`` gives a handler whose stream is not shadowed
    by ``__dict__``: the collector inside that call, and the handler class's own stream in any
    other thread."""
    active = _collection_for(handler)
    if active is not None:
        return active.collector
    return cast("logging.StreamHandler[TextIO]", super(type(handler), handler)).stream


@contextlib.contextmanager
def _swap_handler_class(handler: logging.StreamHandler[TextIO]) -> Generator[None]:
    """Override a stream descriptor without changing the handler's instance attributes."""
    original_class = type(handler)
    handler.__class__ = type(
        original_class.__name__,
        (original_class,),
        {
            "__slots__": (),
            "__qualname__": original_class.__qualname__,
            "__module__": original_class.__module__,
            "stream": property(_collector_stream),
        },
    )
    try:
        yield
    finally:
        handler.__class__ = original_class


@contextlib.contextmanager
def _swap_stream_attribute(
    handler: logging.StreamHandler[TextIO], collector: _StreamCollector
) -> Generator[None]:
    """Restore the original stream attribute unless the subclass replaced it during emit."""
    fields = vars(handler)
    had_stream = "stream" in fields
    previous_stream = fields.get("stream")
    fields["stream"] = collector
    try:
        yield
    finally:
        if fields.get("stream") is collector:
            if had_stream:
                fields["stream"] = previous_stream
            else:
                del fields["stream"]


def _emit_collected(
    handler: logging.StreamHandler[TextIO], record: logging.LogRecord, stream: TextIO
) -> None:
    """Run the subclass's own ``emit`` with a collector in place of its terminal ``stream``, then
    write what the call wrote to the stream once, escaped, and flush it (spec Decision 6, "A
    subclass's own emit"); an empty collection writes and flushes nothing. A failed final write
    or flush goes to the handler's ``handleError``, except that a ``RecursionError`` from it
    propagates, even when ``emit`` raised. An error from ``emit`` goes on after that write; when
    the write or flush also failed with another ``Exception``, ``emit``'s error is the one that
    propagates, and any ``Exception`` from ``handleError`` is suppressed. The handler's
    ``stream``, the contents of its ``__dict__`` and its class are as they were after the call."""
    collector = _StreamCollector(stream)
    token = _collected_emission.set(_CollectedEmission(handler, stream, collector))
    descriptor = inspect.getattr_static(type(handler), "stream", None)
    swap = (
        _swap_handler_class(handler)
        if inspect.isdatadescriptor(descriptor)
        else _swap_stream_attribute(handler, collector)
    )
    emit_failed = False
    try:
        with swap:
            try:
                handler.emit(record)
            except BaseException:
                emit_failed = True
                raise
    finally:
        _collected_emission.reset(token)
        try:
            collector.finish()
        except RecursionError:
            raise
        except Exception:
            if emit_failed:
                # Preserve the exception already raised by emit, even if its error hook fails.
                with contextlib.suppress(Exception):
                    handler.handleError(record)
            else:
                handler.handleError(record)


def _handle_record(self: logging.Handler, record: logging.LogRecord) -> bool | logging.LogRecord:
    """``logging.Handler.handle``: filter the record, then emit it under the handler's lock. A
    ``StreamHandler`` subclass whose own ``emit`` runs, on a terminal stream read at the start
    of the call, writes into a collector (``_emit_collected``); every other emission is as
    natively."""
    accepted = self.filter(record)
    if isinstance(accepted, logging.LogRecord):
        record = accepted
    if accepted:
        self.acquire()
        try:
            stream = _process_stream(self)
            if stream is not None and _runs_own_emit(self) and _terminal_values.is_terminal(stream):
                _emit_collected(cast("logging.StreamHandler[TextIO]", self), record, stream)
            else:
                self.emit(record)
        finally:
            self.release()
    return accepted


def _handle_logging_error(self: logging.Handler, record: logging.LogRecord) -> None:
    """Python's default error path, with safe stderr diagnostics and the record left unchanged."""
    _ = self  # Preserve handleError(self=..., record=...) keyword calls.
    # Like Python's handleError, this is called while handling the emit failure.
    _report_logging_error(record, cast("BaseException", sys.exception()))


def _report_logging_error(record: logging.LogRecord, error: BaseException) -> None:
    """Write Python's default logging error report, escaping its outside text before layout.

    The report always goes to ``sys.stderr``, including a handler on another stream. The
    error uses ``_terminal_values.shown_traceback``, the call stack uses ``shown_frame``,
    and the message and arguments are escaped without modifying the record. Respect
    ``logging.raiseExceptions``, RecursionError from the message's repr, and OSError from stderr.
    """
    stderr = sys.stderr
    if not (logging.raiseExceptions and stderr):
        return
    trace = error.__traceback__
    # Skip Pivot's logging hooks and native path as well as logging's frames, so the call stack
    # starts at the caller's logging call.
    frame = None if trace is None else trace.tb_frame
    package = os.path.dirname(logging.__file__)
    while frame is not None and (
        os.path.dirname(frame.f_code.co_filename) == package
        or frame.f_code
        in (
            _handle_record.__code__,
            _emit_record.__code__,
            _format_record.__code__,
            _handler_text.__code__,
            _emit_collected.__code__,
            _SafeFormatter.format.__code__,
        )
        or frame.f_code.co_filename == _terminal_values.__file__
    ):
        frame = frame.f_back
    if frame is None:
        origin = display.compose(
            "Logged from file {filename}, line {lineno}\n",
            filename=record.filename,
            lineno=record.lineno,
        )
    else:
        stack = traceback.StackSummary.from_list(
            [_terminal_values.shown_frame(item) for item in traceback.extract_stack(frame)]
        )
        # Outside fields were escaped before Python supplied these layout separators.
        origin = display.join("\n", "".join(stack.format()).split("\n"))
    try:
        report = display.compose(
            "--- Logging error ---\n{trace}\nCall stack:\n{origin}",
            trace=_terminal_values.shown_traceback(error, trace),
            origin=origin,
        )
        stderr.write(display.terminal_message(report))
        try:
            details = display.compose(
                "Message: {message}\nArguments: {arguments}\n",
                message=repr(record.msg),
                arguments=str(record.args),
            )
            stderr.write(display.terminal_message(details))
        except RecursionError:  # Python's report lets it propagate
            raise
        except Exception:  # Python's own words for a message or arguments it cannot show
            details = display.compose(
                "Unable to print the message and arguments - possible formatting error.\n"
                + "Use the traceback above to help find the error.\n"
            )
            stderr.write(display.terminal_message(details))
    except OSError:  # Python's report gives up on a stream it cannot write
        pass


def _find_caller(
    self: logging.Logger, stack_info: bool = False, stacklevel: int = 1
) -> tuple[str, int, str, str | None]:
    """Select Python's native caller and capture stack fields before formatting loses them."""
    _ = self  # Keep the native findCaller(self=...) keyword signature.
    # Typeshed omits None, but native findCaller handles an unavailable current frame.
    frame = cast("FrameType | None", logging.currentframe())
    if frame is None:
        return "(unknown file)", 0, "(unknown function)", None
    is_internal = cast("Callable[[FrameType], bool]", vars(logging)["_is_internal_frame"])
    # This replaces findCaller rather than wrapping it, so stacklevel counts the same frames.
    while stacklevel > 0:
        parent = frame.f_back
        if parent is None:
            break
        frame = parent
        if not is_internal(frame):
            stacklevel -= 1
    code = frame.f_code
    stack_text = None
    if stack_info:
        stack = traceback.extract_stack(frame)
        outside = list[str]()
        for item in stack:
            outside.extend((str(item.filename), str(item.name)))
            lines = cast("str | None", getattr(item, "_original_lines"))  # noqa: B009 - Python 3.13's property is absent from typeshed
            if lines is not None:
                outside.extend(lines.split("\n"))
        fields = tuple(outside)
        stack_text = _terminal_values.NativeStack(
            display.rewrite_messages(functools.partial(_format_stack, stack, fields), *fields)
        )
    return code.co_filename, frame.f_lineno, code.co_name, stack_text


def _format_stack(stack: traceback.StackSummary, outside: tuple[str, ...], *fields: str) -> str:
    """Lay out the same native stack using either its raw fields or their terminal views."""
    if fields != outside:
        replacements = dict(zip(outside, fields, strict=True))
        stack = traceback.StackSummary.from_list(
            [
                _terminal_values.shown_frame(frame, rewrite=replacements.__getitem__)
                for frame in stack
            ]
        )
    # Native findCaller writes this header, calls print_stack, then removes one final LF.
    return ("Stack (most recent call last):\n" + "".join(stack.format())).removesuffix("\n")


_LOG_HOOKS: tuple[tuple[type[object], str, object], ...] = (
    (logging.Handler, "handle", _handle_record),
    (logging.Handler, "format", _format_record),
    (logging.StreamHandler, "emit", _emit_record),
    (logging.Logger, "findCaller", _find_caller),
    (logging.Handler, "handleError", _handle_logging_error),
)


def _install_log_hooks() -> None:
    """Install output-boundary hooks, preserving host callers and error hooks."""
    for owner, name, hook in _LOG_HOOKS:
        if getattr(vars(owner)[name], "__globals__", None) is vars(logging):
            setattr(owner, name, hook)


@contextlib.contextmanager
def _plain_logs() -> Generator[None]:
    """Protect handlers on the process's stdout or stderr and restore an embedder's logging state.

    The ``Handler.handle``, ``Handler.format`` and ``StreamHandler.emit`` hooks treat a
    record's text at the output boundary for those streams, including ``lastResort`` and
    handlers added during the invocation; other transports keep logging's own behaviour.
    Native findCaller captures stack provenance before flattening. Python's default error
    reports escape outside text on stderr; custom error handlers keep their behavior. Only
    newly attached handlers are closed. Each hook found replaced by other code stays, and a
    nested invocation restores the outer one's hooks, handler lists and levels.
    """
    loggers = _loggers()
    previous_handlers = {logger: (logger.handlers, logger.handlers.copy()) for logger in loggers}
    previous_levels = {logger: logger.level for logger in loggers}
    # Python 3.13 registers unattached handlers here too; the runtime probe confirms that shape.
    references = cast(
        "list[Callable[[], logging.Handler | None]]",
        vars(logging)["_handlerList"],
    )
    held = {
        id(handler): handler
        for reference in references.copy()
        if (handler := reference()) is not None
    }
    previous_hooks = list[object]()
    for owner, name, _hook in _LOG_HOOKS:
        previous_hooks.append(vars(owner)[name])
    _install_log_hooks()
    try:
        yield
    finally:
        for (owner, name, hook), previous in zip(_LOG_HOOKS, previous_hooks, strict=True):
            if vars(owner)[name] is hook:
                setattr(owner, name, previous)
        added = dict[int, logging.Handler]()
        for logger in _loggers():
            added.update(
                (id(handler), handler) for handler in logger.handlers if id(handler) not in held
            )
            if logger in previous_handlers:
                original, contents = previous_handlers[logger]
                original[:] = contents
                logger.handlers = original
            else:
                logger.handlers.clear()
            level = previous_levels.get(logger, logging.NOTSET)
            if logger.level != level:
                logger.setLevel(level)
        for handler in added.values():
            handler.close()


class _DisplayContext(click.Context):
    """Keep invocation identity raw; escape the root name in Click's display-only command path."""

    @property
    @override
    def command_path(self) -> str:
        if self.parent is not None:
            return super().command_path
        # Escape before Click's lstrip so a leading control character remains visible.
        return display.escape_control(self.info_name or "").lstrip()


class PivotGroup(click.Group):
    """Custom Group with lazy command loading and categorized help.

    It is the plain CLI's terminal boundary: a Click error raised while parsing the command line
    or running a command is shown through ``display.terminal_message`` (``_ShownError``), and a
    Python warning a command emits through ``_format_warning``. A shell's completion request is
    answered with each candidate's exact bytes, leaving out a candidate the shell's script cannot
    read as one (``_main_shell_completion``).
    """

    context_class: type[click.Context] = _DisplayContext

    @override
    def main(self, *args: Any, **kwargs: Any) -> Any:
        """Protect one embedded invocation and keep Click's non-standalone exception semantics.

        The console entry point's own call leaves the process's protection installed. Every
        other call restores what it found, one nested inside the console's command included.
        """
        with contextlib.ExitStack() as stack:
            if _console_call.get():
                _console_call.set(False)
            else:
                stack.enter_context(_plain_warnings())
                stack.enter_context(_plain_logs())
            try:
                return super().main(*args, **kwargs)
            except (_ShownError, _ShownUsageError) as shown:
                error = shown.error
                original_context = error.__context__
            # Not inside the handler, where Python would make the wrapper the error's context,
            # and with no ``from``, which would set its cause and suppress its context.
            try:
                raise error
            finally:
                # Re-raising under an embedder's active handler would replace this context.
                error.__context__ = original_context

    @override
    def _main_shell_completion(
        self,
        ctx_args: MutableMapping[str, Any],
        prog_name: str,
        complete_var: str | None = None,
    ) -> None:
        """Answer a shell's completion request as Click does, then exit; with no request, return.

        A candidate is argument data the shell inserts, not a line of display: one the shell's
        script cannot read as one candidate is left out (``completion.allow_completion_value``),
        custom and built-in completions alike, and every other is written as its exact UTF-8
        bytes, since Click 8.3's text writer strips ANSI sequences from text sent to a pipe.
        Diagnostic protection belongs to ``main`` for embedders and to ``_console_main`` for
        the console process. Completion keeps the same handlers, thresholds and filters as
        an ordinary command.
        """
        if complete_var is None:
            complete_name = prog_name.replace("-", "_").replace(".", "_")
            complete_var = f"_{complete_name}_COMPLETE".upper()
        request = os.environ.get(complete_var)
        if not request:
            return

        from click import shell_completion

        from pivot.cli import completion

        shell, _, instruction = request.partition("_")
        comp_cls = shell_completion.get_completion_class(shell)
        if comp_cls is None:
            sys.exit(1)
        comp = comp_cls(self, ctx_args, prog_name, complete_var)
        if instruction == "source":
            click.echo(comp.source().encode(), nl=False)
            sys.exit(0)
        if instruction != "complete":
            sys.exit(1)
        with completion.completing_for(shell):
            args, incomplete = comp.get_completion_args()
            out = [
                comp.format_completion(item)
                for item in comp.get_completions(args, incomplete)
                if completion.allow_completion_value(str(item.value), shell)
            ]
        click.echo("\n".join(out).encode())
        sys.exit(0)

    @override
    def list_commands(self, ctx: click.Context) -> list[str]:
        """Return all available command names."""
        return sorted(_LAZY_COMMANDS.keys())

    @override
    def get_command(self, ctx: click.Context, cmd_name: str) -> click.Command | None:
        """Lazily load and return a command by name."""
        if cmd_name not in _LAZY_COMMANDS:
            return None

        module_path, attr_name, _help = _LAZY_COMMANDS[cmd_name]
        module = importlib.import_module(module_path)
        return getattr(module, attr_name)

    @override
    def make_context(
        self,
        info_name: str | None,
        args: list[str],
        parent: click.Context | None = None,
        **extra: Any,
    ) -> click.Context:
        """Parse the command line; an error in it is shown with its outside text escaped."""
        try:
            return super().make_context(info_name, args, parent, **extra)
        except click.ClickException as error:
            raise _shown(error) from error

    @override
    def invoke(self, ctx: click.Context) -> object:
        """Run the command and show a Click error with its outside text escaped."""
        try:
            return super().invoke(ctx)
        except click.ClickException as error:
            raise _shown(error) from error

    @override
    def format_commands(self, ctx: click.Context, formatter: click.HelpFormatter) -> None:
        """Format commands grouped by category using cached help strings."""
        # Build reverse lookup: command name -> category
        cmd_to_category: dict[str, str] = {}
        for category, cmd_names in COMMAND_CATEGORIES.items():
            for cmd_name in cmd_names:
                cmd_to_category[cmd_name] = category

        # Group commands by category
        categorized: dict[str, list[tuple[str, str]]] = {cat: [] for cat in COMMAND_CATEGORIES}
        uncategorized: list[tuple[str, str]] = []

        for name in self.list_commands(ctx):
            if name not in _LAZY_COMMANDS:
                continue
            _module, _attr, help_text = _LAZY_COMMANDS[name]
            category = cmd_to_category.get(name)
            if category:
                categorized[category].append((name, help_text))
            else:
                uncategorized.append((name, help_text))

        # Output each category
        for category, cmds in categorized.items():
            if cmds:
                with formatter.section(f"{category} Commands"):
                    formatter.write_dl(cmds)

        if uncategorized:
            with formatter.section("Other Commands"):
                formatter.write_dl(uncategorized)


class _StderrHandler(logging.StreamHandler[TextIO]):
    """Log handler that writes to whatever ``sys.stderr`` is when a record is emitted.

    ``logging.basicConfig`` binds the stderr object present at startup, so records bypass a
    redirect installed later; rich's live console swaps ``sys.stderr`` to print stderr writes
    above its pinned area.
    """

    def __init__(self) -> None:
        logging.Handler.__init__(self)

    @property
    @override
    def stream(self) -> TextIO:  # pyright: ignore[reportIncompatibleVariableOverride] - read-only view of the current sys.stderr
        return sys.stderr


class _SafeFormatter(logging.Formatter):
    """Pivot's own formatter: the native path's line (``_terminal_values.native_line``), inside
    and outside a handler, with URL credentials hidden in the whole line. It changes no
    attribute of the record."""

    @override
    def format(self, record: logging.LogRecord) -> str:
        return display.redact_url_credentials(_terminal_values.native_line(self, record))

    @override
    def formatException(
        self,
        ei: tuple[type[BaseException], BaseException, TracebackType | None]
        | tuple[None, None, None],
    ) -> str:
        return _terminal_values.shown_traceback(ei[1], ei[2])


def _setup_logging(verbose: bool, quiet: bool) -> None:
    """Configure logging for CLI output."""
    if quiet:
        level = logging.WARNING
    elif verbose:
        level = logging.DEBUG
    else:
        level = logging.INFO
    handler = _StderrHandler()
    handler.setFormatter(_SafeFormatter("%(message)s"))
    # The invocation detaches an embedder's handlers without closing resources it still owns.
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)
    # watchfiles logs every batch of changes it sees, so a log of the session's own output kept
    # inside the watched project would log its own writes without end
    logging.getLogger("watchfiles").setLevel(logging.WARNING)


@click.group(cls=PivotGroup)
@click.option("--verbose", "-v", is_flag=True, help="Show detailed output")
@click.option("--quiet", "-q", is_flag=True, help="Suppress non-essential output")
@click.pass_context
def cli(ctx: click.Context, verbose: bool, quiet: bool) -> None:
    """Fast pipeline execution with per-stage caching.

    Pivot accelerates ML pipelines with automatic change detection,
    parallel execution, and smart caching.
    """
    if verbose and quiet:
        raise click.UsageError("--verbose and --quiet are mutually exclusive")
    ctx.obj = CliContext(verbose=verbose, quiet=quiet)
    _setup_logging(verbose, quiet)
    # One invocation reads the config once: its state-directory record and the merged config
    # both start afresh, so an embedder's next invocation sees edits made in between. Like the
    # CLI's other warnings about project files, the state-directory warnings give way to
    # --quiet, and each invocation reports each problem once. Close callbacks run last first,
    # so the fingerprint caches are written before the record ends. Each pending entry names
    # the state directory that produced it, so a later flush, at process exit, writes there too.
    if not ctx.resilient_parsing:
        from pivot import state_dir as state_dir_mod
        from pivot.config import io as config_io

        token = state_dir_mod.begin_invocation(report=not quiet)
        ctx.call_on_close(lambda: state_dir_mod.end_invocation(token))
        ctx.call_on_close(_flush_fingerprint_caches)
        config_io.clear_config_cache()


def _flush_fingerprint_caches() -> None:
    """Write this invocation's pending fingerprint-cache entries to its state directory.

    A command that never fingerprinted never imported the module, and has nothing pending.
    """
    if "pivot.fingerprint" in sys.modules:
        from pivot import fingerprint

        fingerprint.flush_and_close()


def main() -> None:
    """Public CLI entry point for embedders. Serve mode changes no signal state here: the
    caller's handlers decide what SIGTERM and Ctrl-C do, and the caller owns shutdown."""
    cli()


def _console_main() -> None:
    """Own the console process's diagnostics and serve-mode signals through process shutdown."""
    token = _standalone_invocation.set(True)
    console = _console_call.set(True)
    warnings.formatwarning = _format_warning
    _install_log_hooks()
    try:
        cli()
    finally:
        _console_call.reset(console)
        _standalone_invocation.reset(token)


if __name__ == "__main__":
    # Run as a script, this file is a second copy of the module. Serve reads the flag of the
    # package, pivot.cli, so the script runs that copy's console entry point.
    import pivot.cli

    pivot.cli._console_main()  # pyright: ignore[reportPrivateUsage] - the same module, imported as the package
