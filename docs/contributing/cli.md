# CLI Development

Guidelines for developing Pivot CLI commands.

## Quick Checklist

Before submitting a PR with a new CLI command:

- [ ] File created at `packages/pivot/src/pivot/cli/<command>.py`
- [ ] Uses `@cli_decorators.pivot_command()` decorator
- [ ] Registered in `_LAZY_COMMANDS` (and `COMMAND_CATEGORIES`) in `packages/pivot/src/pivot/cli/__init__.py`
- [ ] Has shell completion for stage arguments
- [ ] Validates inputs using Click types
- [ ] Shows explicit message for empty states
- [ ] Integration test at `packages/pivot/tests/cli/test_<command>.py`
- [ ] Tests cover success path, error paths, and output formats

## The `pivot_command` Decorator

**All new CLI commands MUST use `@cli_decorators.pivot_command()` instead of `@click.command()`.**

This decorator provides:

1. **Auto-discovery** - Discovers `pipeline.py` and stores the Pipeline in the Click context before the command runs
2. **Error handling** - Converts `PivotError` exceptions to user-friendly `ClickException` messages with their suggestion. Any other exception becomes one line from `exceptions.describe_error`, never a Python repr: an `OSError` as `<strerror>: <path>` (`<strerror>: <path> -> <path2>` for two paths, `<strerror>` for none), anything else as `Unexpected <type>: <message>`; `pivot --verbose` logs its traceback. Let an unexpected exception reach this handler rather than printing `str(e)` or `repr(e)` yourself; `ctx.exit(code)` passes through with its exit code.

`allow_all=True` adds a `--all` flag that discovers every pipeline in the project.
Set `fail_on_partial_discovery=True` for commands that must exit 1 after
processing the valid pipelines if initial `--all` discovery skips a failed load.
`list`, `status`, `run`, and `repro` use this option.

Set `refuse_unusable_state_dir=True` on a command that runs the pipeline or predicts or decides
its run: before discovery it refuses where the run refuses on its state directory
(`state_dir.start_refusal`), with the run's one error line. `repro`, `run`, `status`, `verify` and
`commit` set it.
Give such a command `check_usage`, a function that raises its usage errors (`click.UsageError`)
from its options alone: the decorator calls it before that refusal and discovery, so a usage error
exits 2 first. `repro` and `run` set it.

```python
from pivot.cli import decorators as cli_decorators
from pivot.cli import helpers as cli_helpers

# Standard command - auto-discovers stages before running
@cli_decorators.pivot_command()
def list_cmd() -> None:
    """List registered stages."""
    # Pipeline is guaranteed to be in context here
    stages = cli_helpers.list_stages()
    ...

# Command that doesn't need the pipeline
@cli_decorators.pivot_command(auto_discover=False)
def init() -> None:
    """Initialize new project."""
    # No discovery needed - creating new project
    ...
```

### When to Use `auto_discover=False`

Set `auto_discover=False` only for commands that don't read stage metadata, or that must keep working when `pipeline.py` is broken and discover the pipeline themselves when they need it. The pipeline is the canonical source of stage metadata: a command that inspects outputs, tags or deps uses auto-discovery.

| Command | auto_discover | Reason |
|---------|---------------|--------|
| run, repro, commit, verify | True (default), allow_all=True | Need the pipeline to find stages |
| list, dag, status | True (default), allow_all=True | Need the pipeline; `status` skips its stages section when there is none |
| checkout | True (default), allow_all=True | Needs the pipeline; handles a missing one |
| push, pull, fetch | True (default), allow_all=True | Need the pipeline for output cache filtering |
| track | False | Discovers every pipeline itself (`discovery.declared_outputs`) and refuses a path that overlaps any of their outputs, or a `.pvt` sidecar that the lock of a removed stage records as that stage's file |
| get | False | Restores files and `.pvt` targets from git; discovers the pipeline itself for stage targets, so a broken `pipeline.py` stops only stage targets |
| gc | False | Reads locks, `.pvt` files, run-cache rows and links on disk, so a broken `pipeline.py` never stops a user from freeing disk |
| import, update | False | Work from git revisions, lock files and `.pvt` files |
| history, show | False | Read run history only |
| init, doctor, check-ignore, forget-cache | False | No stage data needed |

### Group Subcommands

Commands under a `@click.group()` (like `pivot metrics show`) can't use `pivot_command`. Use `@with_error_handling` and call `ensure_stages_registered()` explicitly:

```python
from pivot.cli._run_common import ensure_stages_registered

@metrics.command("show")
@cli_decorators.with_error_handling
def metrics_show() -> None:
    ensure_stages_registered()  # Manual discovery for group subcommands
    ...
```

## Adding a New Command

### 1. Create the Command File

```python
# src/pivot/cli/mycommand.py
import click

from pivot.cli import decorators as cli_decorators


@cli_decorators.pivot_command()
@click.argument("stages", nargs=-1)
@click.option("--verbose", "-v", is_flag=True, help="Show detailed output")
@click.option("--json", "output_json", is_flag=True, help="Output as JSON")
def mycommand(stages: tuple[str, ...], verbose: bool, output_json: bool) -> None:
    """One-line description of what this command does."""
    from pivot.cli import helpers as cli_helpers

    all_stages = cli_helpers.list_stages()

    if not all_stages:
        click.echo("No stages registered.")
        return

    if stages:
        all_stages = [s for s in all_stages if s in stages]

    if output_json:
        import json
        result = {"stages": all_stages}
        click.echo(json.dumps(result, indent=2))
    else:
        for stage in all_stages:
            click.echo(stage)
```

### 2. Register the Command

Commands load lazily: `pivot --help` imports no command module, and `pivot <command> --help` imports only that command's. Add an entry to `_LAZY_COMMANDS` (command name, module, attribute, one-line help) and put the name in a `COMMAND_CATEGORIES` section:

```python
# packages/pivot/src/pivot/cli/__init__.py
_LAZY_COMMANDS: dict[str, tuple[str, str, str]] = {
    ...
    "mycommand": ("pivot.cli.mycommand", "mycommand", "One-line description."),
}
```

Import pandas, numpy, loky, the engine or the executor worker inside the command function, not at module top; `packages/pivot/tests/cli/test_cli_performance.py` fails a command whose `--help` loads them, except the commands listed in its `_HEAVY_HELP_COMMANDS`.

### 3. Add Shell Completion

```python
from pivot.cli import completion

@cli_decorators.pivot_command()
@click.argument("stages", nargs=-1, shell_complete=completion.complete_stages)
def mycommand(stages: tuple[str, ...]) -> None:
    ...
```

Available completers:

- `completion.complete_stages` - Stage names
- `completion.complete_targets` - Files and stage names

### 4. Write Integration Tests

Tests run the command through Click's `CliRunner` against a temporary project with a real `pipeline.py`. Use the `pipeline_dir` fixture from `tests/conftest.py`: it creates `.pivot/`, changes into the directory, and resets the cached project root (`project._project_root_cache` survives between tests in one process). Shown here for `pivot list`; substitute your command:

```python
# packages/pivot/tests/cli/test_cli_mycommand.py
import pathlib

from click.testing import CliRunner

from pivot.cli import cli

PIPELINE = """
import pandas as pd

from pivot import Pipeline, stage


@stage
def process(data: pd.DataFrame) -> pd.DataFrame:
    return data


with Pipeline("demo") as pipeline:
    process(pipeline.input("data.csv"))
"""


def test_mycommand_no_pipeline(pipeline_dir: pathlib.Path) -> None:
    """Without pipeline.py the command explains what is missing."""
    result = CliRunner().invoke(cli, ["list"])

    assert "pipeline.py" in result.output


def test_mycommand_with_stages(pipeline_dir: pathlib.Path) -> None:
    """With a pipeline the command lists its stages."""
    (pipeline_dir / "pipeline.py").write_text(PIPELINE)
    (pipeline_dir / "data" / "raw").mkdir(parents=True)
    (pipeline_dir / "data" / "raw" / "data.csv").write_text("a,b\n1,2\n")

    result = CliRunner().invoke(cli, ["list"])

    assert result.exit_code == 0
    assert "demo/process" in result.output
```

## Input Validation

**Validate inputs as early as possible** - Use Click's built-in validation.

### Numeric Options

Always use `click.IntRange` or `click.FloatRange`:

```python
# Good - validates at argument parsing time
@click.option("--precision", type=click.IntRange(min=0), default=5)
@click.option("--jobs", type=click.IntRange(min=1), default=20)
@click.option("--debounce", type=click.IntRange(min=0), default=300)

# Bad - allows invalid values through
@click.option("--precision", type=int, default=5)  # Allows negative!
```

### Path Options

Use `click.Path` with appropriate parameters:

```python
@click.option("--output", type=click.Path(path_type=pathlib.Path))
@click.option("--config", type=click.Path(exists=True, dir_okay=False))
```

### Choice Options

Use `click.Choice` for limited valid values:

```python
@click.option("--format", type=click.Choice(["json", "yaml", "csv"]))
```

### Mutually Exclusive Options

```python
@click.option("--verbose", is_flag=True)
@click.option("--quiet", is_flag=True)
def cmd(verbose: bool, quiet: bool) -> None:
    if verbose and quiet:
        raise click.UsageError("--verbose and --quiet are mutually exclusive")
```

## Output Conventions

### Explicit Output

Always show messages for empty states:

```python
# Good
if not stages:
    click.echo("No stages registered.")
    return

# Bad - silent empty output
for stage in stages:
    click.echo(stage.name)
```

### Diagnostic Messages

Build messages with Pivot-authored line breaks using `display.compose` and `display.join`.
Use `display.text_of(error)` when nesting an exception's message, so its authored layout survives
inside the outer message. An f-string or `str()` drops that layout information.

At the plain CLI boundary, show the result with `display.terminal_message`. This keeps Pivot's
line breaks but escapes every control character in outside fields, including a filename's
newline. Use `display.safe_line` only for a value that must fit on one line, not a composed
diagnostic reason. Keep the original reason for JSON, JSONL, RPC, history and worker results;
terminal formatting must not replace the stored text.

During a CLI invocation, Pivot escapes log output where a handler writes it, not in the
record. The rule applies to a `logging.StreamHandler` whose stream, read at that call, is the
same object as `sys.stdout`, `sys.stderr`, `sys.__stdout__` or `sys.__stderr__`. It includes
pipeline handlers, subclasses and `logging.lastResort`. A file, queue, socket or in-memory
handler on any other stream keeps logging's own behavior. Handlers and formatters receive the
original record, with its own class and typed values; Pivot does not copy it or replace its
values.

A native formatter is an exact `logging.Formatter` or Pivot's `_SafeFormatter`, with an exact
`PercentStyle`, `StrFormatStyle` or `StringTemplateStyle`. Its formatting methods and its
style's formatting methods must still be logging's own definitions, with no instance-method
replacement; `_SafeFormatter` supplies its own `format` and `formatException`. Every other
formatter, including a subclass of either formatter class, is custom. `lastResort` uses the
same classification, including when it has no formatter and uses logging's default.

For a native formatter, on a terminal, a pipe or a redirected file, Pivot builds the line
without adding or changing record attributes (`message`, `asctime` and `exc_text` included).
The message is made once per call, even if the format does not place it. For a record that
keeps logging's own `getMessage`, a composed message or a composed `%s` argument keeps its
authored line breaks and escapes its outside fields; other messages are outside text as a
whole. An overridden `getMessage()`'s result, from an instance override or a record factory's
subclass, is escaped whole, even when it is composed. Only fields the format places are read
and converted. Pivot's computed message and time take precedence, then the record's fields,
then the formatter's defaults.

The format string and formatted time keep their own tabs, line breaks and colours. A plain
message placeholder places the message's terminal view. Other message placeholders apply
their conversion and full spec to the raw message, then escape the result. For other text
fields, precision cuts the raw converted text, then `display.safe_line` escapes it, then width,
fill and alignment pad that escaped text. Numeric and custom `__format__` conversions run
once with their full spec, then their result is escaped. A brace spec with nested fields is
built and applied natively, then the whole result is escaped, including any fill from a
record field. A conversion that raises reaches logging's error report.

A live `exc_info` is rendered from the exception, not a cached `exc_text`: Python's traceback
layout stays, while messages, notes, type names, frame fields and syntax-error fields are
escaped through causes, contexts and groups. An `exc_text` placeholder still reads the
record's own value. Without `exc_info`, non-empty `exc_text` is escaped whole. Native
`stack_info=True` keeps Python's captured layout; other stack text is escaped whole. A line
feed is added before a traceback or stack only if the line does not already end with one.
`_SafeFormatter` also hides URL credentials across the completed line.

For a custom formatter on a terminal, `display.escape_control` escapes the whole text it
returns, including its own colours, tabs and line breaks, even a final line break. The
handler's `terminator` remains as written. On a pipe or a redirected file, the formatter's
text prints unchanged. In both cases the formatter reads the record's own typed values, and
URL credentials stay as it wrote them. This rule also covers a custom formatter that reads or
appends a traceback itself. A handler's own `format` is treated as custom output unless it
returns the exact string produced by `logging.Handler.format` in the same emission unchanged;
no passthrough text is treated twice.

The terminal test asks the stream's `isatty()` at each call. A stream with no `isatty`, or
whose `isatty` raises, is not a terminal; Pivot never asks the file descriptor instead. For an
already-imported Rich `FileProxy`, Pivot asks its `rich_proxied_file` instead, repeatedly
through nested proxies, without importing Rich at CLI startup.

For a handler subclass whose own `emit` or own `handle` writes to its `stream`, Pivot collects
that call's `write`, `writelines` and `super().emit` output on a terminal. An own `emit` is an
`emit` set on the instance or a class's `emit` other than `StreamHandler.emit`. An own `handle`
is a `handle` other than logging's `Handler.handle` and Pivot's hook, installed or not. An
instance `handle` that is a method bound to the handler counts as that method's function; any
other instance `handle` but the TUI's console deferral wrapper below, a `functools.partial`
included, is an own `handle`, and so is a class's `handle` that is a callable object and no
function. A method or function counts by its actual type, so an object proxy of one, which
forwards `__class__`, is an own `handle`. Collection is set up once per call through four
routes: `logging.Logger.callHandlers`, Pivot's `logging.Handler.handle` hook,
`logging.handlers.QueueListener.handle` and `logging.handlers.MemoryHandler.flush`.
Any other handler on these routes, an object with only `level` and `handle` included, gets its
record as logging gives it. For a subclass with its own `handle`, with or without an `emit` of
its own, collection lasts for the whole `handle` call, including writes before and after
`emit`. When a collecting call logs to another handler whose call logs back to the first
handler, that record's writes join the first call's collection. Inside a collecting call, the
formatter's text is left unchanged.
When `emit`, or an own `handle`, returns or raises, the collected text is escaped once through
`display.escape_control`, keeping only one final line feed raw, then written and flushed to
the original stream. When nothing was collected, nothing is written or flushed. A failed
final write or flush goes to the handler's `handleError`, except that a `RecursionError`
from it propagates, even when the call raised. An error from `emit` or `handle` then
propagates; when the final write or flush also failed with another `Exception`, the call's
error is the one that propagates, and any `Exception` from `handleError` is suppressed.

Pivot takes a handler's lock only where logging does: inside `logging.Handler.handle`, around
`emit`. It holds no lock of the handler's across a subclass's own `handle`, so an own `handle`
can hand its record to another thread that logs through the same handler and wait for it, and an
own `emit` under `Handler.handle` can wait for another thread that logs through the same
handler. A route call reads the handler's stream, through a `stream` property where it has one,
and asks `isatty` with no lock; on a stream that is not a terminal it runs the `handle`
unchanged, as plain logging does. On a terminal, Pivot puts the collector in place, and later
puts the stand-in back, under a lock of its own held only for that bookkeeping. Once the call has
returned or raised, the final collected write and its flush run through an ordered queue owned by
one thread at a time, never under the handler's lock unless logging already holds it, as it does
for an own `emit` under `Handler.handle`. Calls of one handler can therefore overlap, and other
threads can log through it while a call collects: each write goes to the collection of the call
whose context made it, and a write from outside every collecting call goes to the real stream
unchanged. A context copied during the call into another thread joins the call once Pivot's
`Handler.handle` hook runs there; until then its text is formatted as any other thread's, the
native `emit` escaping its fields. The call's end waits for no joined writer: the last joined
writer to leave writes what it collected after the end, escaped, through the same queue. While
the call is still open, that context's writes go into the call's collection; a route call made
there runs inside the call only once it has joined, and otherwise opens a collecting call of its
own. Once the call has ended, that context's writes queue behind the call's final write without
waiting, and an active copied-context producer takes over draining so the ending thread is not
stalled by a continuous producer. The TUI's console deferral, below, takes the handler's lock
only around logging's own `handle`.

If draining meets an interrupt such as `KeyboardInterrupt` or `SystemExit`, it finishes or hands
over the queued writes before propagating that same interrupt object. Ordinary write failures
displaced by the interrupt are reported on stderr, including failures during a resumed drain.
An ordinary error in that report, such as writing to a closed stderr, cannot replace the pending
interrupt. This includes an error from the report's check that stderr is there. Pivot tells an
interrupt by its actual type, as an `except` clause does, not by a `__class__` that reads
otherwise. Without a pending interrupt, the report follows logging's own: an error from its
check that stderr is there propagates, and only an `OSError` from its writes is ignored.

A call's error also takes precedence over `handleError` when the call's write is left queued
behind another call's writes and written later. This happens when a copied-context call takes its
turn on the queue, or when the last joined writer leaves an ended call. If that write fails, the
handler's `handleError` gets the call's record. The error that the call itself raised still
propagates, and any `Exception` from `handleError` is suppressed. A direct write to the stream
from a copied context has no record. If that write raises and its turn's queued write then fails,
the queued failure is reported on stderr as a failed write, and the write's own error
propagates. A failure of that report cannot replace the write's own error. Without an error of
its own, the queued write's error propagates. Pivot reads only the error that the call or write
raised, never an exception that its caller was already handling.

A stream instance attribute is swapped for a collector while the handler's collecting calls run
and until their queued writes are idle. Overlapping calls share that stand-in, and once the last
call has ended and its queue is idle the handler's own stream is restored unless the subclass set
a stream of its own (a `setStream` from another thread can be undone, as the cases outside this
output rule below say); setting a collector counts as Pivot's change. A collector that the
handler keeps stays bound to the stream it stood for. Later writes collect into a collecting call
of the same handler on that same stream; otherwise each write passes
unchanged to the bound stream, even after `setStream` changes the handler's stream, and also when
made after the call from a context copied during it.

The TUI's console deferral wraps a root handler's `handle`. Its wrapper alone starts no
collection: Pivot classifies the `handle` that the wrapper saved, so a plain handler beneath it
keeps the native path, and an own `handle` beneath it, class-defined or bound on the instance,
is still collected. No other wrapper is read through: an unrelated `functools.partial` on the
instance, one of an object proxy of the deferral's own method included, is the handler's own
`handle`.

Around logging's own `handle`, the wrapper takes the handler's lock, then its own, and its release
takes the two in that same order. Around an own `handle` it takes neither: the call is counted
while it runs, and the deferral's lock guards only its own bookkeeping, which reads a record's
key before taking that lock, since the key runs the record's own code. A warning is marked
printed where it is written: Pivot's `Handler.handle` hook, `_own_emit.handle_record`, opens a
slot for its call before the filters run, the deferral's filter notes there the key of the record
it passed, and once `emit` has written the record the deferral marks that key printed. So a
filter or formatter that changes the record after the deferral's filter cannot change what is
marked, and a handling whose deferral filter did not pass the record marks nothing. Inside a
collecting call on a terminal, the mark waits for the call's final write. A write accepted before
takeover that ends after it is still marked. Nothing is marked when `emit` raises, when
formatting or writing fails where Pivot makes the write (in its `StreamHandler.emit` hook or a
collecting call's final write; a flush that fails after the write still marks), once the deferral
is released, or while an equal record is held for release. Only a written warning is marked, so a
warning equal to one marked printed has already printed and is not printed again. An own `emit`
that returns is taken as written, also when it wrote nothing, or wrote to its stream directly and
handled that write's failure itself, as logging's `Handler.handle` reports it handled. Without
Pivot's logging hooks, which every CLI invocation installs, nothing is marked. Two repeats remain.
Two calls in flight at once, before either writes, can each print an equal warning, as two
threads logging through a plain handler can, since logging runs its filters before it takes the
handler's lock. A warning that an own `handle` writes without `Handler.handle`, to its stream or
through a direct `emit`, is not marked printed. At TUI exit, the release of an own `handle` marks
the deferral released and takes the held records under the deferral's lock alone, then prints
each, collected as a route's call of its `handle` would be, with no lock held; each prints once.
The first replay error stops all remaining held-record replay and propagates unchanged. Even
then, every attached handler loses the temporary filter, write listener and wrapper registration
and gets its saved `handle` back, so new records pass normally after release.

Before Textual takes the terminal, `start_holding()` takes every attached handler's deferral
lock at once, never waiting on one while it holds another, so a passing native write and its
flush, which run under their handler's deferral lock, finish first. It takes no handler lock, so
a handler's lock needs only the `with` statement that logging uses. A whole-handle collecting
call or a wrapped own `handle` holds no lock across its call, so takeover then marks the TUI
started, under the same lock that every such call takes to start, and notes the calls of its
handlers already running; it lets every lock go and waits for those calls alone to end. A call
that starts later sees the TUI started, and its filter holds its record, so later logging can
neither delay takeover nor wait on it. A collected write and its flush therefore finish before
takeover too, since the count of the collecting call lasts until that write and flush end.

For a `stream` data descriptor, such as a property or slot, Pivot creates no handler class.
It installs a call-scoped data-descriptor wrapper on the defining class through
`type.__setattr__`, bypassing a metaclass's attribute hooks. If the defining class is
immutable but the handler's own class is mutable, the wrapper instead shadows the inherited
descriptor on the handler's class. Pivot reads both classes' immutable-type flags before
installation. The wrapper returns the collector only for an instance in a collecting call,
also after the subclass sets another stream through the property during that call; that
stream is the property's value once the call ends. Other gets, sets and deletes go to the
original descriptor. Its setter receives the real stream, not a collector. A module lock
protects installation and a count of calls using the wrapper. When the last call ends, Pivot
restores an original entry through `type.__setattr__` or removes an inherited descriptor's
shadow through `type.__delattr__`. The class's `__dict__` then has the same keys and value
identities as before. The handler's class never changes, and the handler's own attribute
changes stay.

On a pipe or a redirected file, no collector is used: each write appears at once, and
`logging.Handler.format` follows the native or custom rule above. Collection has costs on a
terminal: even a native formatter's own tabs and colour codes show escaped; output appears
when `emit`, or an own `handle`, returns; and a tab in a terminator written by `super().emit`
is escaped too. URL credentials stay as the formatter wrote them in that subclass's
collected terminal output, while the native path hides them on a pipe. While any collecting
call of the class's instances runs, `vars(cls)` and `inspect.getattr_static` show the wrapper
of its `stream` property, also on a subclass that inherits the property.

Four cases are outside this output rule: a write to another stream object, such as a direct
write to `sys.__stderr__`; a direct call of a subclass's own `handle` by other code outside the
four routes, whose base `handle` then emits as it does for a handler without an own `handle`; a
write that a subclass's own `handle` makes to its stream after another thread replaced that
stream during the call, with `setStream` or by assignment (as when `setStream(other)` and then
`setStream(original)` put the real stream back in place of Pivot's stand-in), so the rest of the
call's writes reach the terminal as written, since only keeping the handler's stream wrapped
could reach them; in any collecting call, an own `emit`'s included, a `setStream` that another
thread makes while Pivot puts its stand-in in place of a stream attribute, or puts the stream
back, can also be undone, so the handler stays on its earlier stream after the call, because
Pivot reads and writes that attribute without the handler's lock (do not swap a handler's stream
from another thread while that handler logs under Pivot); and a call whose stream descriptor's
defining class and handler class are both immutable. That last call runs unchanged. An immutable
handler class with a stream instance attribute is still collected.
One more cost is a stall that plain logging does not have. It needs a collecting call on a
terminal and three threads: the call writes to the handler's stream; a thread started in a
context copied during the call logs through the same handler and then waits in the stream's
`flush()` until another thread writes to that stream; and a third thread writes straight to the
handler's stream. Pivot queues the third thread's text behind the second thread's to keep the
writes in order, so that `flush()` waits until it gives up, and waits for ever if it never does.
The `flush()` of a terminal, a file or a pipe never waits on another writer, and on a file or a
pipe Pivot collects nothing, so the case cannot arise there. A run that bounded that wait at
0.5 s saw it run out and all three lines then print in order, where plain logging's `flush()`
saw the third thread's write; the wait for ever is read from the code, not run.
Pivot makes no claim to cover `rich.logging.RichHandler`: it is not a `StreamHandler` and writes
through its own Rich console. Test its actual output before claiming support.

The console entry point keeps the log and warning hooks installed through process exit,
including late non-daemon threads and completion requests. An embedded invocation restores
the hooks, handler lists and levels it found.

### JSON Output

JSON output must include all requested keys (empty arrays, not omitted):

```python
# Good
result = {"stages": [], "errors": []}

# Bad - omits empty keys
result = {}
if stages:
    result["stages"] = stages
```

### Multiple Output Formats

Support multiple output formats when useful:

```python
@click.option("--format", type=click.Choice(["text", "json", "md"]), default="text")
def mycommand(format: str) -> None:
    match format:
        case "json":
            click.echo(json.dumps(data, indent=2))
        case "md":
            click.echo(format_markdown(data))
        case "text":
            click.echo(format_text(data))
```

### Progress Indicators

For long-running operations:

```python
import click

with click.progressbar(items, label="Processing") as bar:
    for item in bar:
        process(item)
```

## See Also

- [Getting Started](setup.md) - Development environment
- [Code Style](style.md) - Coding conventions
- [Testing Guide](testing.md) - Writing tests
