from __future__ import annotations

import contextlib
import contextvars
import copy
import functools
import importlib
import linecache
import logging
import os
import sys
import traceback
import types
import warnings
from typing import IO, TYPE_CHECKING, Any, Self, TextIO, TypedDict, cast, override

import click

from pivot import display
from pivot.cli import _terminal_values

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Mapping, MutableMapping
    from types import FrameType, TracebackType

    from _typeshed import SupportsWrite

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
# The emitted copy's identity prevents a second projection and finds the raw record for
# default error reports. Neither record nor a transport's wire payload carries provenance.
_terminal_emission: contextvars.ContextVar[tuple[logging.LogRecord, logging.LogRecord] | None] = (
    contextvars.ContextVar("terminal_emission", default=None)
)
_terminal_snapshot = contextvars.ContextVar("terminal_snapshot", default=False)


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


def _is_terminal_stream(handler: logging.Handler) -> bool:
    if not isinstance(handler, logging.StreamHandler):
        return False
    stream = cast("logging.StreamHandler[SupportsWrite[str]]", handler).stream
    return (
        stream is sys.stderr
        or stream is sys.stdout
        or stream is sys.__stderr__
        or stream is sys.__stdout__
    )


def _handle_terminal_record(
    self: logging.Handler, record: logging.LogRecord
) -> bool | logging.LogRecord:
    """Filter the original, then project and emit a copy only for terminal streams."""
    # An emission inside a terminal formatter must not sanitize a nonterminal snapshot.
    snapshot_token = _terminal_snapshot.set(False)
    try:
        accepted = self.filter(record)
        if not accepted:
            return accepted
        if isinstance(accepted, logging.LogRecord):
            record = accepted
        original = record
        self.acquire()
        try:
            if _is_terminal_stream(self):
                _terminal_snapshot.set(True)
                try:
                    record = _terminal_record(record)
                except RecursionError:
                    raise
                except Exception:  # what StreamHandler.emit reports
                    self.handleError(record)
                    return accepted
            if record is original:
                self.emit(record)
            else:
                token = _terminal_emission.set((record, original))
                try:
                    self.emit(record)
                finally:
                    _terminal_emission.reset(token)
        finally:
            self.release()
        return accepted
    finally:
        _terminal_snapshot.reset(snapshot_token)


def _handle_logging_error(self: logging.Handler, record: logging.LogRecord) -> None:
    """Python's default error path, with safe stderr diagnostics and the record left unchanged."""
    _ = self  # Preserve handleError(self=..., record=...) keyword calls.
    active = _terminal_emission.get()
    if active is not None and record is active[0]:
        record = active[1]
    # Like Python's handleError, this is called while handling the emit/preparation failure.
    _report_logging_error(record, cast("BaseException", sys.exception()))


def _report_logging_error(record: logging.LogRecord, error: BaseException) -> None:
    """Write Python's default logging error report, escaping its outside text before layout.

    The report always goes to ``sys.stderr``, including a nonterminal handler's report. The
    error uses ``_shown_traceback``, the call stack uses ``_terminal_values.shown_frame``,
    and the message and arguments are escaped without modifying the record. Respect
    ``logging.raiseExceptions``, RecursionError from the message's repr, and OSError from stderr.
    """
    stderr = sys.stderr
    if not (logging.raiseExceptions and stderr):
        return
    trace = error.__traceback__
    # Skip the record-dispatch adapter as well as logging's frames to find the caller for
    # preparation failures and failures caught inside StreamHandler.emit.
    frame = None if trace is None else trace.tb_frame
    package = os.path.dirname(logging.__file__)
    while frame is not None and (
        os.path.dirname(frame.f_code.co_filename) == package
        or frame.f_code is _handle_terminal_record.__code__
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
            trace=_shown_traceback(error, trace),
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


class _NativeStack(str):
    """The ``stack_info`` text ``_find_caller`` captures: the string is Python's own text, which
    every raw reader sees, and ``composed`` holds its terminal view for ``_terminal_record``.
    A pickle (``SocketHandler``'s wire record) holds a plain ``str``, so a receiver reads it
    without Pivot; a deep copy of a record keeps the view."""

    composed: str

    def __new__(cls, composed: str) -> Self:
        stack = super().__new__(cls, composed)
        stack.composed = composed
        return stack

    @override
    def __reduce__(self) -> tuple[type[str], tuple[str]]:
        return (str, (str(self),))

    def __deepcopy__(self, _memo: dict[int, object]) -> Self:
        return self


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
        stack_text = _NativeStack(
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


def _run_dict_get_message(record: logging.LogRecord, getter: Callable[[], str]) -> str:
    """Expose raw character arguments only while the getter computes its escaped message."""
    if not (_terminal_snapshot.get() and isinstance(record.msg, dict)):
        return getter()
    unwrapped = _terminal_values.unwrap_char_args(record.args)
    if unwrapped is None:
        return display.terminal_message(getter())
    saved = record.args
    record.args = unwrapped
    try:
        return display.terminal_message(getter())
    finally:
        record.args = saved


def _wrap_get_message(previous: Callable[..., str]) -> Callable[..., str]:
    @functools.wraps(previous)
    def get_message(self: logging.LogRecord) -> str:
        return _run_dict_get_message(self, functools.partial(previous, self))

    return get_message


class _DictGetterMixin(logging.LogRecord):
    __slots__: tuple[()] = ()

    @override
    def getMessage(self) -> str:
        return _run_dict_get_message(self, super().getMessage)


def _dict_getter_class(record_type: type[logging.LogRecord]) -> type[logging.LogRecord]:
    if record_type is logging.LogRecord:
        return _DictGetterMixin
    if issubclass(record_type, _DictGetterMixin):
        return record_type
    return cast(
        "type[logging.LogRecord]",
        type(record_type.__name__, (_DictGetterMixin, record_type), {"__slots__": ()}),
    )


def _wrap_format_message(previous: Callable[..., str]) -> Callable[..., str]:
    @functools.wraps(previous)
    def format_message(self: logging.Formatter, record: logging.LogRecord) -> str:
        if _terminal_snapshot.get() and isinstance(record.msg, dict):
            record.message = display.terminal_message(record.message)
        return previous(self, record)

    return format_message


def _wrap_traceback_init(previous: Callable[..., None]) -> Callable[..., None]:
    # The closure retains a host's initializer across nested invocations and other threads.
    @functools.wraps(previous)
    def initialize(
        self: traceback.TracebackException,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        exc_traceback: TracebackType | None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        enabled = _terminal_snapshot.get()
        token = _terminal_snapshot.set(False)
        try:
            previous(self, exc_type, exc_value, exc_traceback, *args, **kwargs)
        finally:
            _terminal_snapshot.reset(token)
        if enabled:
            _terminal_values.escape_traceback(self, exc_value)

    return initialize


def _install_log_hooks() -> None:
    """Install terminal dispatch and snapshot hooks, preserving host callers and error hooks."""
    # Typeshed says bool; Python 3.13 also returns the filter's LogRecord.
    logging.Handler.handle = _handle_terminal_record  # pyright: ignore[reportAttributeAccessIssue]
    # A custom finder owns caller selection and supplies opaque stack text.
    if getattr(logging.Logger.findCaller, "__globals__", None) is vars(logging):
        logging.Logger.findCaller = _find_caller
    # Subclass overrides remain in control, including any delegation to the base method.
    if getattr(logging.Handler.handleError, "__globals__", None) is vars(logging):
        logging.Handler.handleError = _handle_logging_error
    get_message = logging.LogRecord.getMessage
    if getattr(get_message, "__globals__", None) is not globals():
        logging.LogRecord.getMessage = _wrap_get_message(get_message)
    format_message = logging.Formatter.formatMessage
    if getattr(format_message, "__globals__", None) is not globals():
        logging.Formatter.formatMessage = _wrap_format_message(format_message)
    initializer = traceback.TracebackException.__init__
    if getattr(initializer, "__globals__", None) is not globals():
        traceback.TracebackException.__init__ = _wrap_traceback_init(initializer)
    _terminal_values.install_rich_traceback_hooks(_terminal_snapshot)


@contextlib.contextmanager
def _plain_logs() -> Generator[None]:
    """Protect terminal handlers in every thread and restore an embedder's logging state.

    Handler dispatch prepares a copy after filters accept the original, before the handler's
    own formatter runs. This includes subclasses, lastResort and handlers added during the
    invocation. Native findCaller captures stack provenance before flattening. Other transports
    keep the original. Python's default error reports escape outside text on stderr; explicit
    custom error handlers keep their behavior. Only newly attached handlers are closed. A nested
    invocation restores the outer one's hooks, handler lists and levels.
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
    previous_handle = logging.Handler.handle
    previous_caller = logging.Logger.findCaller
    previous_error = logging.Handler.handleError
    previous_get_message = logging.LogRecord.getMessage
    previous_format_message = logging.Formatter.formatMessage
    previous_snapshot = traceback.TracebackException.__init__
    previous_rich = _terminal_values.snapshot_rich_traceback_state()
    _install_log_hooks()
    installed_get_message = logging.LogRecord.getMessage
    installed_format_message = logging.Formatter.formatMessage
    installed_snapshot = traceback.TracebackException.__init__
    snapshot_token = _terminal_snapshot.set(False)
    try:
        yield
    finally:
        _terminal_snapshot.reset(snapshot_token)
        if logging.Handler.handle is _handle_terminal_record:
            logging.Handler.handle = previous_handle
        if logging.Logger.findCaller is _find_caller:
            logging.Logger.findCaller = previous_caller
        if logging.Handler.handleError is _handle_logging_error:
            logging.Handler.handleError = previous_error
        if logging.LogRecord.getMessage is installed_get_message:
            logging.LogRecord.getMessage = previous_get_message
        if logging.Formatter.formatMessage is installed_format_message:
            logging.Formatter.formatMessage = previous_format_message
        if traceback.TracebackException.__init__ is installed_snapshot:
            traceback.TracebackException.__init__ = previous_snapshot
        _terminal_values.restore_rich_traceback_state(previous_rich)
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


def _terminal_record(record: logging.LogRecord) -> logging.LogRecord:
    """Copy a record with safe display values, structured messages and Python's traceback layout."""
    emission = _terminal_emission.get()
    if emission is not None and record is emission[0]:
        return record
    shown = copy.copy(record)
    if shown is record or type(shown) is not type(record) or shown.__dict__ is record.__dict__:
        raise ValueError("LogRecord copy must be independent and preserve its type")
    active = set[int]()
    for name, value in record.__dict__.items():
        if name not in ("msg", "args", "exc_info", "exc_text", "stack_info"):
            shown.__dict__[name] = _terminal_values.prepare_value(value, active)
    # Descriptors, rather than attribute names, retain shadowed and name-mangled slots.
    for owner in type(record).__mro__:
        for descriptor in vars(owner).values():
            if not isinstance(descriptor, types.MemberDescriptorType):
                continue
            try:
                value = descriptor.__get__(record, type(record))
            except AttributeError:  # an uninitialized slot has no state to copy
                continue
            descriptor.__set__(shown, _terminal_values.prepare_value(value, active))
    message_value: object = record.msg
    if isinstance(record.msg, dict):
        shown.msg = _terminal_values.prepare_value(message_value, active)
        shown.args = cast(
            "tuple[object, ...] | Mapping[str, object]",
            _terminal_values.prepare_value(record.args, active, char_arg=True),
        )
        if (
            type(record).getMessage is not logging.LogRecord.getMessage
            or getattr(logging.LogRecord.getMessage, "__globals__", None) is not globals()
        ):
            shown.__class__ = _dict_getter_class(type(record))
    else:
        message = display.text_of(message_value)
        if record.args:
            message = display.percent_message(message, record.args)
        shown.msg = display.terminal_message(message)
        shown.args = ()
    if record.exc_info:
        # Native and foreign structured formatters need the actual exception metadata.
        shown.exc_info = record.exc_info
        shown.exc_text = None
    elif record.exc_text:
        shown.exc_text = display.terminal_message(record.exc_text)
    stack = record.stack_info
    if stack:
        shown.stack_info = display.terminal_message(
            stack.composed if isinstance(stack, _NativeStack) else stack
        )
    return shown


class _SafeFormatter(logging.Formatter):
    """Formats a record as its message (and traceback), safe to print: control characters
    escaped, URL credentials hidden.

    A native getter consumes the prepared copy's current fields. Non-dictionary messages use
    ``display.percent_message`` to retain composed layout. Live exceptions use
    ``_shown_traceback``, including when this formatter is called outside a CLI invocation.
    Native stacks retain captured layout; opaque cached traceback or stack text is escaped
    whole. The original record remains unchanged for other handlers.
    """

    @override
    def format(self, record: logging.LogRecord) -> str:
        token = _terminal_snapshot.set(True)
        try:
            return display.redact_url_credentials(super().format(_terminal_record(record)))
        finally:
            _terminal_snapshot.reset(token)

    @override
    def formatException(
        self,
        ei: tuple[type[BaseException], BaseException, TracebackType | None]
        | tuple[None, None, None],
    ) -> str:
        return _shown_traceback(ei[1], ei[2])


def _shown_traceback(error: BaseException | None, trace: TracebackType | None) -> str:
    """The traceback ``logging.Formatter.formatException`` prints for ``error``, with each outside
    text escaped before Python lays it out: each exception's message and notes, its type's name,
    each frame's file name, function name and source lines, and a SyntaxError's file, text and
    message, through the causes, contexts and groups. A composed message keeps its own line
    breaks. Text with no control character prints as Python prints it.

    It escapes a snapshot (``traceback.TracebackException``), never the exception. The fields it
    replaces are Python 3.13's: ``_str`` holds the message ``format`` prints, and a frame's
    source lines are read (``_original_lines``) by the raw file name before the frame is rebuilt
    with the escaped name and the escaped lines.
    """
    if error is None:
        return "NoneType: None"
    # This renderer also works outside installed hooks. Escape the captured tree exactly once.
    token = _terminal_snapshot.set(False)
    try:
        snapshot = traceback.TracebackException(type(error), error, trace, compact=True)
    finally:
        _terminal_snapshot.reset(token)
    _terminal_values.escape_traceback(snapshot, error)
    text = "".join(snapshot.format())
    # Outside fields were escaped before Python supplied these layout separators.
    return display.join("\n", text.removesuffix("\n").split("\n"))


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
