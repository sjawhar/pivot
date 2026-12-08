import collections.abc
import functools
import pathlib
import pickle
from typing import NoReturn, override

import click
import click.testing
import pytest

from pivot import cli, exceptions
from pivot.cli import errors as cli_errors

# =============================================================================
# handle_pivot_error Tests
# =============================================================================


def test_handle_pivot_error_formats_message() -> None:
    """handle_pivot_error creates ClickException with formatted message."""
    error = exceptions.StageNotFoundError(["foo"])

    result = cli_errors.handle_pivot_error(error)

    assert isinstance(result, click.ClickException)
    assert "Unknown stage(s): foo" in result.format_message()


def test_handle_pivot_error_includes_suggestion() -> None:
    """handle_pivot_error includes suggestion in message."""
    error = exceptions.StageNotFoundError(["foo"])

    result = cli_errors.handle_pivot_error(error)

    assert "Tip:" in result.format_message()
    assert "pivot list" in result.format_message()


def test_handle_pivot_error_without_suggestion() -> None:
    """handle_pivot_error works for errors without suggestions."""
    error = exceptions.ValidationError("Some validation error")

    result = cli_errors.handle_pivot_error(error)

    assert isinstance(result, click.ClickException)
    assert "Some validation error" in result.format_message()
    assert "Tip:" not in result.format_message()


# =============================================================================
# Exception Suggestion Tests
# =============================================================================


def test_stage_not_found_error_suggestion() -> None:
    """StageNotFoundError provides suggestion."""
    error = exceptions.StageNotFoundError(["unknown"])
    suggestion = error.get_suggestion()
    assert suggestion is not None
    assert "pivot list" in suggestion


def test_dependency_not_found_error_suggestion() -> None:
    """DependencyNotFoundError provides suggestion."""
    error = exceptions.DependencyNotFoundError(stage="test", dep="missing.csv")
    suggestion = error.get_suggestion()
    assert suggestion is not None
    assert "file exists" in suggestion or "produced by another stage" in suggestion


@pytest.mark.parametrize(
    ("exception_class", "message", "expected_substrings"),
    [
        pytest.param(
            exceptions.CyclicGraphError,
            "Cycle detected",
            ["dependencies", "circular"],
            id="cyclic_graph",
        ),
        pytest.param(
            exceptions.CacheMissError,
            "Not in cache",
            ["pivot pull", "re-run"],
            id="cache_miss",
        ),
        pytest.param(
            exceptions.TrackedFileMissingError,
            "File missing",
            ["pivot checkout"],
            id="tracked_file_missing",
        ),
        pytest.param(
            exceptions.RemoteNotConfiguredError,
            "No remote",
            ["pivot config set remotes."],
            id="remote_not_configured",
        ),
        pytest.param(
            exceptions.RemoteNotFoundError,
            "Unknown remote",
            ["pivot remote list"],
            id="remote_not_found",
        ),
    ],
)
def test_exception_suggestion(
    exception_class: type[exceptions.PivotError],
    message: str,
    expected_substrings: list[str],
) -> None:
    """Exception types provide appropriate suggestions."""
    error = exception_class(message)
    suggestion = error.get_suggestion()
    assert suggestion is not None
    for expected in expected_substrings:
        assert expected in suggestion, f"Expected '{expected}' in suggestion '{suggestion}'"


def test_base_pivot_error_no_suggestion() -> None:
    """Base PivotError returns None for suggestion."""
    error = exceptions.PivotError("Base error")

    assert error.get_suggestion() is None


def test_validation_error_no_suggestion() -> None:
    """ValidationError inherits None suggestion from base."""
    error = exceptions.ValidationError("Validation failed")

    assert error.get_suggestion() is None


# =============================================================================
# format_user_message Tests
# =============================================================================


def test_format_user_message_returns_str() -> None:
    """format_user_message returns string representation of error."""
    error = exceptions.StageNotFoundError(["foo", "bar"])

    assert "Unknown stage(s): foo, bar" in error.format_user_message()


def test_format_user_message_base_error() -> None:
    """Base error format_user_message returns str(self)."""
    error = exceptions.PivotError("Test error message")

    assert error.format_user_message() == "Test error message"


# =============================================================================
# Fuzzy Matching Tests
# =============================================================================


def test_stage_not_found_fuzzy_suggestion_single_typo() -> None:
    """StageNotFoundError suggests similar stage name for typo."""
    error = exceptions.StageNotFoundError(
        ["preproces"], available_stages=["preprocess", "train", "evaluate"]
    )

    message = error.format_user_message()

    assert "Did you mean" in message
    assert "preprocess" in message


def test_stage_not_found_fuzzy_suggestion_multiple_unknowns() -> None:
    """StageNotFoundError suggests for multiple unknown stages."""
    error = exceptions.StageNotFoundError(
        ["preproces", "trian"],
        available_stages=["preprocess", "train", "evaluate"],
    )

    message = error.format_user_message()

    assert "Did you mean" in message
    assert "preprocess" in message
    assert "train" in message


@pytest.mark.parametrize(
    ("unknown_stages", "available_stages", "expected_message"),
    [
        pytest.param(
            ["xyz"],
            ["preprocess", "train", "evaluate"],
            "Unknown stage(s): xyz",
            id="no_similar_match",
        ),
        pytest.param(
            ["preproces"],
            None,
            "Unknown stage(s): preproces",
            id="no_available_stages",
        ),
    ],
)
def test_stage_not_found_no_fuzzy_suggestion(
    unknown_stages: list[str],
    available_stages: list[str] | None,
    expected_message: str,
) -> None:
    """StageNotFoundError omits 'Did you mean' when no similar stage or no available stages."""
    error = exceptions.StageNotFoundError(unknown_stages, available_stages=available_stages)

    message = error.format_user_message()

    assert "Did you mean" not in message
    assert expected_message in message


def test_stage_not_found_truncation_message() -> None:
    """StageNotFoundError indicates when suggestions are truncated."""
    error = exceptions.StageNotFoundError(
        ["preproces", "trian", "evaluat", "infer"],
        available_stages=["preprocess", "train", "evaluate", "inference"],
    )

    message = error.format_user_message()

    assert "showing first 3" in message
    assert "4 unknown stages" in message


def test_stage_not_found_no_truncation_message_for_three_or_fewer() -> None:
    """StageNotFoundError omits truncation message when 3 or fewer unknown stages."""
    error = exceptions.StageNotFoundError(
        ["preproces", "trian", "evaluat"],
        available_stages=["preprocess", "train", "evaluate"],
    )

    message = error.format_user_message()

    assert "Did you mean" in message
    assert "showing first" not in message


def test_dependency_not_found_fuzzy_suggestion() -> None:
    """DependencyNotFoundError suggests similar output path."""
    error = exceptions.DependencyNotFoundError(
        stage="train",
        dep="data/input.scv",
        available_outputs=["data/input.csv", "data/output.csv"],
    )

    message = error.format_user_message()

    assert "Did you mean" in message
    assert "data/input.csv" in message


def test_dependency_not_found_no_suggestion_short_dep() -> None:
    """DependencyNotFoundError skips suggestion for very short paths."""
    error = exceptions.DependencyNotFoundError(
        stage="train",
        dep="ab",
        available_outputs=["abc", "def"],
    )

    message = error.format_user_message()

    assert "Did you mean" not in message


@pytest.mark.parametrize(
    "original",
    [
        pytest.param(
            exceptions.StageNotFoundError(["preproces"], available_stages=["preprocess", "train"]),
            id="stage_not_found",
        ),
        pytest.param(
            exceptions.DependencyNotFoundError(
                stage="train", dep="data/input.scv", available_outputs=["data/input.csv"]
            ),
            id="dependency_not_found",
        ),
    ],
)
def test_fuzzy_error_pickling(original: exceptions.PivotError) -> None:
    """Fuzzy matching errors can be pickled and unpickled with suggestions intact."""
    unpickled = pickle.loads(pickle.dumps(original))

    assert str(unpickled) == str(original)
    assert "Did you mean" in unpickled.format_user_message()


def test_targets_left_out_error_survives_pickling() -> None:
    """TargetsLeftOutError keeps one line per target, with its cause's message, through
    pickling, and names no unknown stage."""
    original = exceptions.TargetsLeftOutError(
        {
            "broken/after": exceptions.DependencyNotFoundError(
                stage="broken/read_0",
                dep="missing.txt",
                input_path=pathlib.Path("/project/data/raw/missing.txt"),
                input_path_display="data/raw/missing.txt",
            ),
            "m/cut@a": exceptions.DependencyNotFoundError(stage="m/cut", dep="p/plan"),
        }
    )

    restored = pickle.loads(pickle.dumps(original))

    assert type(restored) is exceptions.TargetsLeftOutError
    assert str(restored) == (
        "The run left out 2 targets for a missing input:\n"
        + "  - broken/after: Stage 'broken/read_0' depends on input 'missing.txt' "
        + "(path data/raw/missing.txt), which does not exist\n"
        + "  - m/cut@a: Stage 'm/cut' depends on 'p/plan' which is not produced by any stage "
        + "and does not exist on disk"
    )
    assert "Unknown stage" not in cli_errors.format_pivot_error(restored)
    assert restored.get_suggestion() == original.get_suggestion()


# =============================================================================
# Click errors through PivotGroup.main
# =============================================================================

# Builds a group that calls the given function while Click parses its command line or runs its
# command, with the arguments that reach that point
type _Route = collections.abc.Callable[
    [type[click.Group], collections.abc.Callable[[], NoReturn]], tuple[click.Group, list[str]]
]


class _ProbeGroup(cli.PivotGroup):
    """A test-local group that also finds the commands a test adds with ``add_command``."""

    @override
    def get_command(self, ctx: click.Context, cmd_name: str) -> click.Command | None:
        return click.Group.get_command(self, ctx, cmd_name)


def _helper_refuse_option(
    refuse: collections.abc.Callable[[], NoReturn],
    _ctx: click.Context,
    _param: click.Parameter,
    _value: object,
) -> NoReturn:
    """An option callback: Click calls it while it parses the group's own options."""
    refuse()


def _helper_refusing_while_parsing(
    group_type: type[click.Group],
    refuse: collections.abc.Callable[[], NoReturn],
) -> tuple[click.Group, list[str]]:
    """A group whose own option calls ``refuse`` while ``make_context`` parses the command line."""
    option = click.Option(
        ["--refuse"],
        is_flag=True,
        expose_value=False,
        callback=functools.partial(_helper_refuse_option, refuse),
    )
    return group_type(name="pivot", params=[option]), ["--refuse"]


def _helper_refusing_in_its_command(
    group_type: type[click.Group],
    refuse: collections.abc.Callable[[], NoReturn],
) -> tuple[click.Group, list[str]]:
    """A group whose command ``refuse`` calls ``refuse`` when ``invoke`` runs it."""
    group = group_type(name="pivot")
    group.add_command(click.Command("refuse", callback=refuse))
    return group, ["refuse"]


def _helper_raise_from_linked(error: click.ClickException, linked: OSError) -> NoReturn:
    """Raise ``error`` from ``linked`` while handling it: ``linked`` is its cause and its
    suppressed context."""
    try:
        raise linked
    except OSError:
        raise error from linked


def _helper_raise_while_handling(error: click.ClickException, linked: OSError) -> NoReturn:
    """Raise ``error`` while handling ``linked``: ``linked`` is its context, not suppressed."""
    try:
        raise linked
    except OSError:
        raise error  # noqa: B904 - the implicit context is the chain under test


def _helper_raise_from_none(error: click.ClickException, linked: OSError) -> NoReturn:
    """Raise ``error`` from None while handling ``linked``: ``linked`` is its suppressed context."""
    try:
        raise linked
    except OSError:
        raise error from None


def _helper_raise_alone(error: click.ClickException, _linked: OSError) -> NoReturn:
    """Raise ``error`` with nothing being handled: it has no cause and no context."""
    raise error


def _helper_return(value: object) -> object:
    """A command callback that returns ``value``."""
    return value


_ROUTES = (
    pytest.param(_helper_refusing_while_parsing, id="parsing"),
    pytest.param(_helper_refusing_in_its_command, id="invocation"),
)
_CLICK_ERRORS = (
    pytest.param(click.ClickException, 1, id="ordinary"),
    pytest.param(click.UsageError, 2, id="usage"),
)
_ERROR_CHAINS = (
    pytest.param(_helper_raise_from_linked, (True, True, True), id="explicit-cause"),
    pytest.param(_helper_raise_while_handling, (False, True, False), id="implicit-context"),
    pytest.param(_helper_raise_from_none, (False, True, True), id="suppressed-context"),
    pytest.param(_helper_raise_alone, (False, False, False), id="no-chain"),
)


@pytest.mark.parametrize("route", _ROUTES)
@pytest.mark.parametrize(("error_type", "exit_code"), _CLICK_ERRORS)
@pytest.mark.parametrize(("raise_error", "chain"), _ERROR_CHAINS)
def test_embedded_click_error_keeps_its_own_chain(
    route: _Route,
    error_type: type[click.ClickException],
    exit_code: int,
    raise_error: collections.abc.Callable[[click.ClickException, OSError], NoReturn],
    chain: tuple[bool, bool, bool],
) -> None:
    """Without standalone mode, ``PivotGroup.main`` raises the Click error that parsing or the
    command raised as Click does: the same object, with its own cause, context and suppression
    (``chain``: the cause is ``linked``, the context is ``linked``, the context is suppressed),
    arguments, notes and exit code, and no other exception anywhere in its chain."""
    linked = OSError("linked")
    error = error_type("refused")
    error.add_note("kept note")
    group, args = route(_ProbeGroup, functools.partial(raise_error, error, linked))

    with pytest.raises(error_type) as raised:
        group.main(args=args, prog_name="pivot", standalone_mode=False)

    emerged = raised.value
    links = (emerged.__cause__, emerged.__context__)
    seen = (links[0] is linked, links[1] is linked, emerged.__suppress_context__)
    assert emerged is error, f"{type(emerged).__name__} escaped in place of the error raised"
    assert seen == chain, f"links {links!r}, suppressed {emerged.__suppress_context__}"
    assert set(links) <= {linked, None}, f"a link other than the command's own: {links!r}"
    assert (linked.__cause__, linked.__context__) == (None, None), "linked gained a link"
    assert emerged.args == ("refused",), emerged.args
    assert emerged.__notes__ == ["kept note"], emerged.__notes__
    assert emerged.exit_code == exit_code, emerged.exit_code


@pytest.mark.parametrize("route", _ROUTES)
@pytest.mark.parametrize(("error_type", "exit_code"), _CLICK_ERRORS)
@pytest.mark.parametrize(("raise_error", "chain"), _ERROR_CHAINS)
def test_embedded_click_error_keeps_its_chain_in_active_except(
    route: _Route,
    error_type: type[click.ClickException],
    exit_code: int,
    raise_error: collections.abc.Callable[[click.ClickException, OSError], NoReturn],
    chain: tuple[bool, bool, bool],
) -> None:
    """An embedder's active exception must not replace the chain plain Click propagates."""
    embedder = RuntimeError("embedder")
    linked = OSError("linked")
    reference = error_type("refused")
    reference.add_note("kept note")
    error = error_type("refused")
    error.add_note("kept note")
    plain_group, plain_args = route(click.Group, functools.partial(raise_error, reference, linked))
    group, args = route(_ProbeGroup, functools.partial(raise_error, error, linked))

    try:
        raise embedder
    except RuntimeError:
        with pytest.raises(error_type) as plain_raised:
            plain_group.main(args=plain_args, prog_name="pivot", standalone_mode=False)
        reference_cause = plain_raised.value.__cause__
        reference_context = plain_raised.value.__context__
        reference_suppressed = plain_raised.value.__suppress_context__
        linked_context = linked.__context__
        embedder_context = embedder.__context__

        with pytest.raises(error_type) as raised:
            group.main(args=args, prog_name="pivot", standalone_mode=False)

    emerged = raised.value
    links = (emerged.__cause__, emerged.__context__)
    seen = (links[0] is linked, links[1] is linked, emerged.__suppress_context__)
    assert plain_raised.value is reference, "plain Click must propagate the reference error"
    assert emerged is error, f"{type(emerged).__name__} escaped in place of the error raised"
    assert emerged.__cause__ is reference_cause, "the error's cause differs from plain Click"
    assert emerged.__context__ is reference_context, "the error's context differs from plain Click"
    assert emerged.__suppress_context__ is reference_suppressed, "context suppression changed"
    assert reference_context is not None, "the active embedder must be represented in the chain"
    assert seen == chain, f"links {links!r}, suppressed {emerged.__suppress_context__}"
    assert set(links) <= {linked, embedder, None}, f"an unexpected chain link: {links!r}"
    assert linked.__cause__ is None, "linked gained a cause"
    assert linked.__context__ is linked_context, "linked's context changed"
    assert embedder.__cause__ is None, "the embedder gained a cause"
    assert embedder.__context__ is embedder_context, "the embedder's context changed"
    assert emerged.args == reference.args == ("refused",), emerged.args
    assert emerged.__notes__ == reference.__notes__ == ["kept note"], emerged.__notes__
    assert emerged.exit_code == reference.exit_code == exit_code, emerged.exit_code


@pytest.mark.parametrize("route", _ROUTES)
@pytest.mark.parametrize(("error_type", "exit_code"), _CLICK_ERRORS)
def test_standalone_click_error_is_shown_escaped(
    runner: click.testing.CliRunner,
    route: _Route,
    error_type: type[click.ClickException],
    exit_code: int,
) -> None:
    """In standalone mode a chained Click error from parsing or the command is still shown with
    its outside text escaped, and exits with its own code."""
    error = error_type("refused \x1b[31m")
    group, args = route(
        _ProbeGroup, functools.partial(_helper_raise_from_linked, error, OSError("linked"))
    )

    result = runner.invoke(group, args)

    assert result.exit_code == exit_code, result.output
    assert result.stderr.endswith("Error: refused \\x1b[31m\n"), repr(result.stderr)


def test_embedded_group_returns_its_commands_value() -> None:
    """Without standalone mode, ``PivotGroup.main`` returns what the command returned."""
    answer = object()
    group = _ProbeGroup(name="pivot")
    group.add_command(click.Command("answer", callback=functools.partial(_helper_return, answer)))

    assert group.main(args=["answer"], prog_name="pivot", standalone_mode=False) is answer
