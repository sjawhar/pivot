from __future__ import annotations

import builtins
import collections.abc
import contextlib
import contextvars
import copy
import importlib
import linecache
import logging
import os
import sys
import traceback
import warnings
from typing import IO, TYPE_CHECKING, Any, TextIO, TypedDict, cast, override

import click

from pivot import display

if TYPE_CHECKING:
    from collections.abc import Generator
    from types import TracebackType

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
    "list": ("pivot.cli.list", "list_cmd", "List registered stages."),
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


def is_standalone_invocation() -> bool:
    """Return whether the console-script entry point invoked the current command."""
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


# The formatter of the completion request running in this context (``_plain_logs``); another
# thread, or the code around the request, sees None.
_completion_log_formatter = contextvars.ContextVar[logging.Formatter | None](
    "completion_log_formatter", default=None
)


def _loggers() -> list[logging.Logger]:
    """The root logger and every logger created so far."""
    root = logging.getLogger()
    return [root] + [
        item
        for item in builtins.list(root.manager.loggerDict.values())
        if isinstance(item, logging.Logger)
    ]


def _format_stream_record(self: logging.Handler, record: logging.LogRecord) -> str:
    """``logging.StreamHandler.format`` while a completion request runs (``_plain_logs``), with
    ``logging.Handler.format``'s signature.

    In the request's own context, a handler writing to ``sys.stderr`` or ``sys.stdout``, or to
    the original of either, formats the record with the request's ``_SafeFormatter``. Every
    other record is formatted as it is without the request: by the next ``format`` in the
    handler's class order, with the handler's own formatter.
    """
    handler = cast("logging.StreamHandler[Any]", self)
    formatter = _completion_log_formatter.get()
    if formatter is not None and handler.stream in (
        sys.stderr,
        sys.stdout,
        sys.__stderr__,
        sys.__stdout__,
    ):
        return formatter.format(record)
    return super(logging.StreamHandler, handler).format(record)


@contextlib.contextmanager
def _plain_logs() -> Generator[None]:
    """Format a completion request's terminal log records safely, then put back each logger's
    handler-list identity, contents and level, on every exit.

    A stream handler writing to the terminal's standard streams formats the request's records
    with ``_SafeFormatter`` (``_format_stream_record``): an existing one, ``logging.lastResort``
    and one the request configures, such as ``logging.warning``'s implicit ``basicConfig``.
    Every other handler (a file, a queue, a socket), a handler class with its own ``format``,
    and other threads keep their own formatting. Thresholds, filters and records are unchanged.
    Only handlers created during the request are closed after detachment. A nested request
    leaves the hook to the outer one.
    """
    loggers = _loggers()
    previous_handlers = {logger: (logger.handlers, logger.handlers.copy()) for logger in loggers}
    previous_levels = {logger: logger.level for logger in loggers}
    # Python 3.13 registers unattached handlers here too; the runtime probe confirms that shape.
    references = cast(
        "list[collections.abc.Callable[[], logging.Handler | None]]",
        vars(logging)["_handlerList"],
    )
    held = {
        id(handler): handler
        for reference in references.copy()
        if (handler := reference()) is not None
    }
    installs_hook = "format" not in vars(logging.StreamHandler)
    if installs_hook:
        logging.StreamHandler.format = _format_stream_record
    token = _completion_log_formatter.set(_SafeFormatter("%(message)s"))
    try:
        yield
    finally:
        _completion_log_formatter.reset(token)
        if installs_hook and vars(logging.StreamHandler).get("format") is _format_stream_record:
            del logging.StreamHandler.format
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
        """Keep Click's non-standalone exception semantics for embedders."""
        try:
            return super().main(*args, **kwargs)
        except (_ShownError, _ShownUsageError) as shown:
            raise shown.error from None

    @override
    def _main_shell_completion(
        self,
        ctx_args: collections.abc.MutableMapping[str, Any],
        prog_name: str,
        complete_var: str | None = None,
    ) -> None:
        """Answer a shell's completion request as Click does, then exit; with no request, return.

        A candidate is argument data the shell inserts, not a line of display: one the shell's
        script cannot read as one candidate is left out (``completion.allow_completion_value``),
        custom and built-in completions alike, and every other is written as its exact UTF-8
        bytes, since Click 8.3's text writer strips ANSI sequences from text sent to a pipe.
        Warnings, and logs the terminal's standard streams show, use the plain CLI's formatters
        for the whole request, a log handler the request configures included (``_plain_logs``);
        every other log handler keeps its own formatting. Afterwards the prior formatting,
        handlers and levels are back, and no diagnostic its levels or filters suppress was shown.
        """
        if complete_var is None:
            complete_name = prog_name.replace("-", "_").replace(".", "_")
            complete_var = f"_{complete_name}_COMPLETE".upper()
        request = os.environ.get(complete_var)
        if not request:
            return

        with _plain_warnings(), _plain_logs():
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
        """Run the command; an error it raises is printed with control characters escaped and
        URL credentials hidden, wherever its message came from, and so is a Python warning."""
        with _plain_warnings():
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
    """Formats a record as its message (and traceback), safe to print: control characters
    escaped, URL credentials hidden.

    The message is ``display.percent_message`` of the record's ``msg`` and ``args``: a composed
    message keeps its own line breaks, and every other text, a library's whole message included,
    is escaped. A traceback is formatted from the exception (``_shown_traceback``), never from a
    cached ``exc_text``; an ``exc_text`` or ``stack_info`` with no exception is escaped whole.
    The record is shared with every other handler, so the formatter changes none of it: it
    formats a copy.
    """

    @override
    def format(self, record: logging.LogRecord) -> str:
        shown = copy.copy(record)
        message = display.text_of(record.msg)
        if record.args:
            message = display.percent_message(message, record.args)
        shown.msg = display.terminal_message(message)
        shown.args = ()
        shown.exc_info = None
        if record.exc_info:
            shown.exc_text = _shown_traceback(record.exc_info[1], record.exc_info[2])
        elif record.exc_text:
            shown.exc_text = display.escape_control(record.exc_text)
        if record.stack_info:
            shown.stack_info = display.escape_control(record.stack_info)
        return display.redact_url_credentials(super().format(shown))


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
    snapshot = traceback.TracebackException(type(error), error, trace, compact=True)
    pending: list[tuple[traceback.TracebackException, BaseException | None]] = [(snapshot, error)]
    while pending:
        node, exc = pending.pop()
        _escape_snapshot(node, exc)
        if node.__cause__ is not None and exc is not None:
            pending.append((node.__cause__, exc.__cause__))
        if node.__context__ is not None and exc is not None:
            pending.append((node.__context__, exc.__context__))
        if node.exceptions and isinstance(exc, BaseExceptionGroup):
            pending.extend(zip(node.exceptions, exc.exceptions, strict=False))
    text = "".join(snapshot.format())
    return text.removesuffix("\n")


def _escape_snapshot(node: traceback.TracebackException, error: BaseException | None) -> None:
    """Escape the outside text of one exception's snapshot in place (``_shown_traceback``)."""
    fields = vars(node)
    printed = str(node)
    message = _composed_text(error)
    if message is not None and printed.startswith(message):
        # The message, and any suggestion Python added after it ("Did you mean ...")
        printed = display.terminal_message(message) + display.escape_control(
            printed[len(message) :]
        )
    else:
        printed = display.escape_control(printed)
    fields["_str"] = printed
    fields["__notes__"] = _shown_notes(fields["__notes__"])
    for name in ("exc_type_qualname", "exc_type_module"):
        value: object = fields[name]
        if isinstance(value, str):
            fields[name] = display.escape_control(value)
    if isinstance(error, SyntaxError):
        for name in ("filename", "msg"):
            value = fields[name]
            if isinstance(value, str):
                fields[name] = display.escape_control(value)
        source_text: object = fields["text"]
        if isinstance(source_text, str):
            source = source_text.rstrip("\n")
            fields["text"] = display.escape_control(source) + source_text[len(source) :]
    node.stack = traceback.StackSummary.from_list([_shown_frame(frame) for frame in node.stack])


def _composed_text(error: BaseException | None) -> str | None:
    """``display.text_of(error)``; None for no exception, or one whose ``str()`` fails (Python
    prints its own placeholder for it)."""
    if error is None:
        return None
    try:
        return display.text_of(error)
    except Exception:  # an exception's own __str__ may raise anything
        return None


def _shown_notes(notes: object) -> object:
    """An exception's ``__notes__``, each note escaped as outside text (a composed note keeps its
    line breaks). Python prints a ``__notes__`` that is not a sequence by its repr, as one note."""
    if notes is None:
        return None
    if isinstance(notes, collections.abc.Sequence) and not isinstance(notes, (str, bytes)):
        items = builtins.list[object](notes)
    else:
        items = [_repr_or_self(notes)]
    return [_shown_note(note) for note in items]


def _repr_or_self(value: object) -> object:
    try:
        return repr(value)
    except Exception:  # Python prints its own placeholder for a repr that raises
        return value


def _shown_note(note: object) -> object:
    if isinstance(note, str):
        return display.terminal_message(note)
    try:
        return display.escape_control(str(note))
    except Exception:  # Python prints its own placeholder for a note whose str() raises
        return note


def _shown_frame(frame: traceback.FrameSummary) -> traceback.FrameSummary:
    """``frame`` with its file name, function name and each source line escaped."""
    lines = cast("str | None", getattr(frame, "_original_lines"))  # noqa: B009 - Python 3.13's property is absent from typeshed
    shown_lines = (
        None if lines is None else "\n".join(map(display.escape_control, lines.split("\n")))
    )
    return traceback.FrameSummary(
        display.escape_control(frame.filename),
        frame.lineno,
        display.escape_control(frame.name),
        lookup_line=False,
        line=shown_lines,
        end_lineno=frame.end_lineno,
        colno=frame.colno,
        end_colno=frame.end_colno,
    )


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
    logging.basicConfig(level=level, handlers=[handler], force=True)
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
    """Run the `pivot` command, which owns its process: serve mode takes over SIGTERM and Ctrl-C
    and keeps them ignored through process shutdown."""
    token = _standalone_invocation.set(True)
    try:
        cli()
    finally:
        _standalone_invocation.reset(token)


if __name__ == "__main__":
    # Run as a script, this file is a second copy of the module. Serve reads the flag of the
    # package, pivot.cli, so the script runs that copy's console entry point.
    import pivot.cli

    pivot.cli._console_main()  # pyright: ignore[reportPrivateUsage] - the same module, imported as the package
