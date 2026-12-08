"""Unit tests for pivot.display: URL redaction, control escaping, strict JSON."""

from __future__ import annotations

import json
import math
import pathlib
import pickle
import sys
from typing import TYPE_CHECKING, override

import cloudpickle
import pytest

from pivot import display
from tests import helpers

if TYPE_CHECKING:
    from pytest_mock import MockerFixture

# =============================================================================
# redact_url_credentials
# =============================================================================


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param(
            "https://user:token@host/repo.git",
            "https://***@host/repo.git",
            id="user-and-password",
        ),
        pytest.param("https://token@host/repo.git", "https://***@host/repo.git", id="user-only"),
        pytest.param(
            "https://:token@host/repo.git", "https://***@host/repo.git", id="password-only"
        ),
        pytest.param("https://@host/repo.git", "https://***@host/repo.git", id="empty-user-info"),
        pytest.param("s3://key:secret@bucket/prefix", "s3://***@bucket/prefix", id="s3-remote-url"),
        pytest.param(
            "https://user:token@[2001:db8::1]:8443/repo.git",
            "https://***@[2001:db8::1]:8443/repo.git",
            id="ipv6-host-with-port",
        ),
        pytest.param(
            "https://[2001:db8::1]:8443/repo.git",
            "https://[2001:db8::1]:8443/repo.git",
            id="ipv6-host-without-user-info",
        ),
        pytest.param(
            "Cannot resolve ref 'main' from https://user:token@host/r.git",
            "Cannot resolve ref 'main' from https://***@host/r.git",
            id="url-inside-a-message",
        ),
        pytest.param(
            "https://user:token@a/x and https://other:pw@b/y",
            "https://***@a/x and https://***@b/y",
            id="two-urls-in-one-message",
        ),
        pytest.param(
            "ssh://git@github.com/org/repo.git",
            "ssh://***@github.com/org/repo.git",
            id="ssh-url-user-info",
        ),
        # The passwords hold "not-a-secret", which the push's public leak check takes as a
        # placeholder; the "?" or "#" after it is inside the password all the same
        pytest.param(
            "s3://user:not-a-secret?x@bucket/x",
            "s3://***@bucket/x",
            id="question-mark-in-password",
        ),
        pytest.param(
            "s3://user:not-a-secret#x@bucket/x", "s3://***@bucket/x", id="hash-in-password"
        ),
        pytest.param(
            "https://host?x=a@b", "https://***@b", id="at-in-query-before-any-slash-hidden"
        ),
    ],
)
def test_redact_url_credentials_replaces_user_info(text: str, expected: str) -> None:
    """Every user-info form becomes ``***``, and the rest of the URL is untouched."""
    assert display.redact_url_credentials(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("https://host/repo.git", id="no-user-info"),
        pytest.param("https://host/path/with@at/file", id="at-in-path"),
        pytest.param("https://host/a@b/c", id="at-in-first-path-segment"),
        pytest.param("https://host:8443/a@b", id="at-in-path-with-port"),
        pytest.param("https://host/repo.git?who=a@b", id="at-in-query"),
        pytest.param("https://host/repo.git#a@b", id="at-in-fragment"),
        pytest.param("git@github.com:org/repo.git", id="scp-like-ssh"),
        pytest.param("mail to a@b.example about https://host/x", id="bare-at-after-url"),
        pytest.param("s3://bucket/prefix", id="plain-s3"),
        pytest.param("", id="empty"),
    ],
)
def test_redact_url_credentials_leaves_other_text_byte_for_byte(text: str) -> None:
    """A URL with no user-info, and text that only looks like one, comes back unchanged.

    An scp-like ``git@host:repo`` is not a URL: it has no password field, and its user is the
    SSH login, so it is left as typed.
    """
    assert display.redact_url_credentials(text) == text


def test_redact_url_credentials_keeps_a_credential_whole_across_a_carriage_return() -> None:
    """A control character does not end the authority, so no part of the secret survives."""
    redacted = display.redact_url_credentials("https://user:se\rcret@host/x")
    assert "cret" not in redacted, redacted
    assert redacted == "https://***@host/x"


# =============================================================================
# redact_remote_url
# =============================================================================


@pytest.mark.parametrize(
    ("url", "shown"),
    [
        pytest.param("s3://bucket/prefix", "s3://***", id="plain-bucket"),
        pytest.param(
            "s3://arn:aws:s3:us-west-2:123456789012:accesspoint:myap/x",
            "s3://***",
            id="accesspoint-arn",
        ),
        pytest.param("s3://u:SEC RET@bucket/x", "s3://***", id="user-info"),
        pytest.param("s3:///u:SEC RET@bucket/x", "s3://***", id="empty-bucket"),
        pytest.param("ftp://u:SEC RET@host/x", "ftp://***", id="other-scheme"),
    ],
)
def test_redact_remote_url_shows_only_a_scheme(url: str, shown: str) -> None:
    """Whatever follows the scheme, no text of it shows: the helper does not decide acceptance."""
    assert display.redact_remote_url(url) == shown, "A refused URL must show its scheme alone"


@pytest.mark.parametrize(
    "url",
    [
        pytest.param(" s3://u:SEC RET@bucket/x", id="leading-space"),
        pytest.param("\ts3://u:SEC RET@bucket/x", id="leading-tab"),
        pytest.param("u:SEC RET@bucket/x", id="no-scheme-separator"),
        pytest.param("s3:/u:SEC RET@bucket/x", id="one-slash-after-scheme"),
        pytest.param("u:not-a-secret@bucket/s3://x", id="at-before-separator"),
        pytest.param("not-a-remote", id="no-scheme"),
        pytest.param("", id="empty"),
    ],
)
def test_redact_remote_url_shows_nothing_without_a_scheme(url: str) -> None:
    """Text whose part before its first ``://`` is not a scheme, or that has no ``://``, shows
    as ``***``."""
    assert display.redact_remote_url(url) == "***", "Text with no scheme must show nothing"


# =============================================================================
# escape_control
# =============================================================================


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("main\x1b[31m", "main\\x1b[31m", id="esc"),
        pytest.param("a\tb", "a\\x09b", id="tab"),
        pytest.param("a\nb", "a\\x0ab", id="newline"),
        pytest.param("a\rb", "a\\x0db", id="carriage-return"),
        pytest.param("a\x00b", "a\\x00b", id="nul"),
        pytest.param("a\x7fb", "a\\x7fb", id="del"),
        pytest.param("a\x9bb", "a\\x9bb", id="c1-csi"),
        pytest.param("plain text", "plain text", id="plain"),
        pytest.param("héllo ✓", "héllo ✓", id="non-ascii-kept"),
    ],
)
def test_escape_control_writes_each_control_visibly(text: str, expected: str) -> None:
    assert display.escape_control(text) == expected


def test_escape_control_keep_newlines_keeps_only_newlines() -> None:
    """A whole message keeps its own line breaks; every other control is still escaped."""
    assert display.escape_control("a\nb\tc\x1bd", keep_newlines=True) == "a\nb\\x09c\\x1bd"


# The code points Pivot treats as control characters: Unicode category Cc (the C0 controls, DEL
# and the C1 controls), and the 11 that reorder or break a line (`helpers.LAYOUT_CONTROLS`)
_CONTROL_CODE_POINTS = frozenset(
    {
        *range(0x20),
        *range(0x7F, 0xA0),
        *range(0x202A, 0x202F),
        *range(0x2066, 0x206A),
        0x2028,
        0x2029,
    }
)


def test_escape_control_output_holds_no_control_character() -> None:
    every_control = "".join(chr(code) for code in sorted(_CONTROL_CODE_POINTS))
    escaped = display.escape_control(every_control)
    assert [char for char in escaped if ord(char) in _CONTROL_CODE_POINTS] == [], escaped


def test_the_control_set_is_c0_del_c1_and_the_eleven_layout_characters() -> None:
    """Over every code point, the set the control pattern takes is exactly the 65 of category Cc
    and the 11 that reorder or break a line: no mark, joiner or soft hyphen."""
    taken = {
        code
        for code in range(sys.maxunicode + 1)
        if display.CONTROL_CHARACTER.fullmatch(chr(code)) is not None
    }
    assert len(_CONTROL_CODE_POINTS) == 76
    assert taken == _CONTROL_CODE_POINTS, [
        f"U+{code:04X}" for code in sorted(taken ^ _CONTROL_CODE_POINTS)
    ]


@pytest.mark.parametrize("keep_newlines", [False, True], ids=["one-line", "keep-newlines"])
@pytest.mark.parametrize("character", helpers.LAYOUT_CONTROLS)
def test_escape_control_writes_each_layout_control_as_a_unicode_escape(
    character: str, keep_newlines: bool
) -> None:
    r"""A character that reorders or breaks a line is written as a backslash, `u` and four
    lower-case hex digits (`\u202e`), also where newlines are kept."""
    escaped = display.escape_control(f"a{character}b", keep_newlines=keep_newlines)
    assert escaped == f"a\\u{ord(character):04x}b", escaped


@pytest.mark.parametrize("character", helpers.LAYOUT_CONTROLS)
def test_each_reader_of_the_control_set_treats_a_layout_control_as_a_control(
    character: str,
) -> None:
    """A log line, a renderable and a remote name never carry a character that reorders or breaks
    a line: the first two escape it, and a name holding it shows as ***."""
    text = f"a{character}b"
    assert character not in display.safe_message(text), display.safe_message(text)
    assert character not in display.escape_markup(text), display.escape_markup(text)
    assert display.redact_remote_name(text) == "***"


@pytest.mark.parametrize("keep_newlines", [False, True], ids=["one-line", "keep-newlines"])
@pytest.mark.parametrize(
    "text",
    [
        pytest.param("a\u200eb", id="left-to-right-mark"),
        pytest.param("a\u200fb", id="right-to-left-mark"),
        pytest.param("a\u061cb", id="arabic-letter-mark"),
        pytest.param("a\u200db", id="zero-width-joiner"),
        pytest.param("a\u00adb", id="soft-hyphen"),
        pytest.param("שלום", id="hebrew-text"),
    ],
)
def test_escape_control_keeps_marks_joiners_soft_hyphens_and_rtl_text(
    text: str, keep_newlines: bool
) -> None:
    """The format characters ordinary text holds, and right-to-left text, stay as written, and a
    remote name holding them shows as written."""
    assert display.escape_control(text, keep_newlines=keep_newlines) == text
    assert display.redact_remote_name(text) == text


def test_safe_message_escapes_then_redacts() -> None:
    """Opaque LF is outside text; only a composed template supplies authored layout."""
    message = "Failed:\n  https://user:token@host/x\ttail\x1b[31m"
    assert display.safe_message(message) == "Failed:\\x0a  https://***@host/x\\x09tail\\x1b[31m"
    composed = display.compose("Failed:\n  {url}", url="https://user:token@host/x\ttail\x1b[31m")
    assert composed == message
    assert display.safe_message(composed) == "Failed:\n  https://***@host/x\\x09tail\\x1b[31m"


def test_composed_message_nested_join_keeps_only_authored_layout() -> None:
    child = display.compose("Child:\n  {path}", path="a\nb\rc\td\x1b\u202e")
    message = display.compose(
        "Errors:\n{children}\nEnd", children=display.join("\n", ["", child, "other\nfield", ""])
    )
    assert str(message) == "Errors:\n\nChild:\n  a\nb\rc\td\x1b\u202e\nother\nfield\n\nEnd"
    assert display.safe_message(message) == (
        "Errors:\n\nChild:\n  a\\x0ab\\x0dc\\x09d\\x1b\\u202e\nother\\x0afield\n\nEnd"
    )
    assert display.join("\n", []) == ""
    assert display.safe_message(display.join("\n", [])) == ""


class _Converted:
    @override
    def __str__(self) -> str:
        return "a\nb"

    @override
    def __repr__(self) -> str:
        return "<a\nb>"


class _FailedConversion:
    @override
    def __str__(self) -> str:
        raise ValueError("conversion failed")


def test_composed_message_converts_before_escaping_and_preserves_raw_format() -> None:
    message = display.compose(
        "{value!s}|{value!r}|{path!r}|{path!a}|{path:>5.2}|{number:08.2f}|\\x0a|{{literal}}",
        value=_Converted(),
        path="a\nbé",
        number=2.5,
    )
    assert str(message) == "a\nb|<a\nb>|'a\\nbé'|'a\\nb\\xe9'|   a\n|00002.50|\\x0a|{literal}"
    assert display.safe_message(message) == (
        "a\\x0ab|<a\\x0ab>|'a\\nbé'|'a\\nb\\xe9'|   a\\x0a|00002.50|\\x0a|{literal}"
    )


def test_composed_message_nested_string_and_repr_conversions() -> None:
    child = display.compose("Child:\n{x}", x="a\nb")
    message = display.compose("{child}|{child!s}|{child!r}", child=child)
    assert str(message) == "Child:\na\nb|Child:\na\nb|'Child:\\na\\nb'"
    assert display.safe_message(message) == ("Child:\na\\x0ab|Child:\na\\x0ab|'Child:\\na\\nb'")


def test_composed_message_none_missing_and_failed_conversion() -> None:
    assert display.compose("{value}", value=None) == "None"
    assert display.safe_message(display.compose("{value:04d}", value=7)) == "0007"
    with pytest.raises(KeyError, match="missing"):
        display.compose("{missing}")
    with pytest.raises(ValueError, match="^conversion failed$"):
        display.compose("{value!s}", value=_FailedConversion())
    with pytest.raises(ValueError, match="Unknown format code"):
        display.compose("{value:d}", value="not a number")


@pytest.mark.parametrize("serializer", [pickle, cloudpickle], ids=["pickle", "cloudpickle"])
def test_composed_message_pickle_json_and_identity_keep_raw_values(serializer: object) -> None:
    child = display.compose("Child:\n{x}", x="a\nb")
    message = display.compose("Message:\n{child}", child=child)
    raw = "Message:\nChild:\na\nb"
    terminal = "Message:\nChild:\na\\x0ab"
    restored = (
        pickle.loads(pickle.dumps(message))
        if serializer is pickle
        else pickle.loads(cloudpickle.dumps(message))
    )
    assert restored == raw
    assert str(restored) == raw
    assert hash(restored) == hash(raw)
    assert display.safe_message(restored) == terminal
    assert display.safe_message(message) == terminal
    assert display.safe_message(display.safe_message(message)) == terminal
    data = {message: [message, child, "a\nb", r"a\x0ab"]}
    assert display.to_json(data) == json.dumps(data)
    assert json.loads(display.to_json(data)) == {raw: [raw, "Child:\na\nb", "a\nb", r"a\x0ab"]}
    assert "a\nb" != r"a\x0ab"


def test_escape_markup_escapes_controls_and_markup() -> None:
    assert display.escape_markup("a\x1b[1m[bold]") == "a\\x1b[1m\\[bold]"


# =============================================================================
# to_json
# =============================================================================


def _refuse(name: str) -> object:
    raise ValueError(f"non-standard JSON constant {name}")


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param(math.inf, '"Infinity"', id="inf"),
        pytest.param(-math.inf, '"-Infinity"', id="-inf"),
        pytest.param(math.nan, '"NaN"', id="nan"),
        pytest.param(0.5, "0.5", id="finite-float"),
        pytest.param(3, "3", id="int"),
        pytest.param(True, "true", id="bool-is-not-a-float"),
    ],
)
def test_to_json_writes_non_finite_floats_as_strings(value: object, expected: str) -> None:
    assert display.to_json(value) == expected


def test_to_json_converts_non_finite_floats_anywhere_in_the_document() -> None:
    document = display.to_json(
        {"stages": [{"param_changes": [{"old_value": math.inf, "new_value": math.nan}]}]}
    )
    assert json.loads(document, parse_constant=_refuse) == {
        "stages": [{"param_changes": [{"old_value": "Infinity", "new_value": "NaN"}]}]
    }


def test_to_json_converts_a_non_finite_float_key() -> None:
    assert display.to_json({math.inf: 1}) == '{"Infinity": 1}'


def test_to_json_converts_what_default_returns() -> None:
    assert display.to_json(pathlib.Path("x"), default=lambda _o: math.inf) == '"Infinity"'


def test_to_json_refuses_a_non_finite_float_that_reaches_json_dumps(
    mocker: MockerFixture,
) -> None:
    """``allow_nan=False`` is the backstop behind the conversion, so a future change that
    stops converting a value fails loudly instead of writing a bare ``Infinity``."""

    def identity(value: object) -> object:
        return value

    mocker.patch.object(display, "_finite", identity)

    with pytest.raises(ValueError, match="Out of range float values are not JSON compliant"):
        display.to_json({"v": math.inf})


def test_to_json_indent_matches_json_dumps() -> None:
    assert display.to_json({"a": [1, 2]}, indent=2) == json.dumps({"a": [1, 2]}, indent=2)
