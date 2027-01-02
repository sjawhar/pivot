"""Unit tests for pivot.display: URL redaction, control escaping, Rich text, strict JSON."""

from __future__ import annotations

import dataclasses
import json
import math
import pathlib
import pickle
import subprocess
import sys
import time
from typing import TYPE_CHECKING, cast, override

import cloudpickle
import hypothesis
import pytest
import rich.text
from hypothesis import strategies as st

from pivot import config_files, display, exceptions
from tests import deep_input_support, helpers, recursion_gc_support, rich_text_rows

if TYPE_CHECKING:
    from collections.abc import Callable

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
# redact_config_key
# =============================================================================


@pytest.mark.parametrize(
    ("key", "shown"),
    [
        pytest.param("https://someuser@h", "https://***", id="user-only"),
        pytest.param("s3://u:SEC RET@b/x", "s3://***", id="password-holding-a-space"),
        pytest.param("s3://AKID:wJalr/K7MDENG@bucket/x", "s3://***", id="password-holding-a-slash"),
        pytest.param("foo.s3://u:SEC RET@b/x", "foo.s3://***", id="dotted-key"),
        pytest.param("https://h/x", "https://***", id="no-user-info"),
        pytest.param("a.b://c.d://e", "a.b://***", id="first-separator"),
        pytest.param("://x", "://***", id="nothing-before-the-separator"),
    ],
)
def test_redact_config_key_shows_the_text_up_to_the_first_scheme_separator(
    key: str, shown: str
) -> None:
    """A key that holds ``://`` shows its text up to the first ``://``, then ``***``: nothing
    after it shows, whatever it holds."""
    assert display.redact_config_key(key) == shown


@pytest.mark.parametrize(
    "key",
    [
        pytest.param("resources.gpu", id="dotted-key"),
        pytest.param("git@github.com:org/repo", id="scp-like"),
        pytest.param("s3:/b/x", id="one-slash-after-scheme"),
        pytest.param("", id="empty"),
    ],
)
def test_redact_config_key_leaves_a_key_without_a_scheme_separator(key: str) -> None:
    """A key that holds no ``://`` keeps its text."""
    assert display.redact_config_key(key) == key


# =============================================================================
# config_value_repr
# =============================================================================


def _helper_load(text: str) -> object:
    """``text`` as Pivot reads a config file (``config_files.parse_yaml``): YAML 1.2, round trip,
    a key tagged ``!!str`` as its text, a key under any other tag as a ``TaggedScalar``."""
    return config_files.parse_yaml(text, "test", as_dict=False)


def _helper_only_key(text: str) -> object:
    """The one key of the mapping ``text`` as ``_helper_load`` reads it."""
    (key,) = cast("dict[object, object]", _helper_load(text))
    return key


@pytest.mark.parametrize(
    ("text", "shown"),
    [
        pytest.param(
            "{'s3://u:SEC RET@b/x': 1, 's3://u:sec ret@b/y': 2}",
            "{'s3://***': 1, 's3://***': 2}",
            id="keys-that-show-one-text-both-stay",
        ),
        pytest.param(
            "{a: [{'https://someuser@h': {'s3://u:SEC RET@b/x': x}}]}",
            "{'a': [{'https://***': {'s3://***': 'x'}}]}",
            id="key-at-any-depth",
        ),
        pytest.param(
            "!!set {b: null, a: null, 's3://u:SEC RET@b/x': null, 's3://u:sec ret@b/y': null}",
            "{'b', 'a', 's3://***', 's3://***'}",
            id="set-members-in-file-order",
        ),
        pytest.param("!!set {}", "set()", id="empty-set"),
        pytest.param(
            "!!set {5: null, true: null, null: null, 2026-01-01: null}",
            "{5, True, None, datetime.date(2026, 1, 1)}",
            id="set-members-not-text",
        ),
        pytest.param(
            "{!custom 's3://u:SEC RET@b/x': [!!set {!custom a: null}]}",
            "{'s3://***': [{'a'}]}",
            id="tagged-key-and-tagged-member-as-text",
        ),
        pytest.param(
            "{2026-01-01: 1, ? [a, b] : 2}",
            "{datetime.date(2026, 1, 1): 1, ('a', 'b'): 2}",
            id="keys-not-text",
        ),
        pytest.param(
            "!!pairs [{'s3://u:SEC RET@b/x': 1}, {a: {'s3://u:sec ret@b/y': 2}}]",
            "[('s3://***', 1), ('a', {'s3://***': 2})]",
            id="pair-keys",
        ),
        pytest.param(
            "{a: 'https://someuser@h/p'}",
            "{'a': 'https://someuser@h/p'}",
            id="value-left-to-the-value-rule",
        ),
    ],
)
def test_config_value_repr_shows_each_key_and_set_member_by_the_key_rule(
    text: str, shown: str
) -> None:
    """A value's ``repr()``, each mapping key, set member and pair key at any depth through
    ``redact_config_key`` (a tagged one as its text first), every entry kept in file order; a
    set as ``{<member>, …}``, an empty set as ``set()``, a pair as ``(<key>, <value>)``."""
    assert display.config_value_repr(_helper_load(text)) == shown


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(_helper_load("{x: 2}"), id="mapping"),
        pytest.param(_helper_load("[1, b]"), id="list"),
        pytest.param(
            _helper_load("{a: [{x: 2}, [1, b]], c: {d: null, e: 2026-01-01}}"), id="nested"
        ),
        pytest.param(_helper_load("[{2026-01-01: 1.5}, q, {}, []]"), id="date-key-and-empties"),
        pytest.param({"a": [1, "b"], "c": {"d": None}}, id="plain-dict"),
        pytest.param([{"x": 2}, [1, "b"]], id="plain-list"),
    ],
)
def test_config_value_repr_of_a_value_without_a_scheme_separator_is_its_str(
    value: object,
) -> None:
    """A mapping or list that holds no ``://`` and no set shows as ``str()`` shows it."""
    assert display.config_value_repr(value) == str(value)


@pytest.mark.parametrize(
    ("text", "shown"),
    [
        pytest.param("&a false", "False", id="false-scalar"),
        pytest.param("&a true", "True", id="true-scalar"),
        pytest.param("[&a false, *a, true, 0, 1]", "[False, False, True, 0, 1]", id="list"),
        pytest.param("{&a true: &b false}", "{True: False}", id="mapping"),
        pytest.param("!!set {&a true: null, false: null}", "{True, False}", id="set"),
        pytest.param(
            "!!pairs [{&a true: &b false}, {k: *a}]",
            "[(True, False), ('k', True)]",
            id="pairs",
        ),
        pytest.param("!!omap [{&a true: 1}]", "{True: 1}", id="ordered-map"),
        pytest.param("[{&a false: *a}]", "[{False: False}]", id="mapping-inside-list"),
    ],
)
def test_config_value_repr_displays_anchored_booleans_as_booleans(text: str, shown: str) -> None:
    assert display.config_value_repr(_helper_load(text)) == shown


@pytest.mark.parametrize(
    ("text", "shown", "stored"),
    [
        pytest.param("&a false", "False", "0", id="anchored-false"),
        pytest.param("&a true", "True", "1", id="anchored-true"),
        pytest.param("false", "False", "False", id="plain-false"),
        pytest.param("true", "True", "True", id="plain-true"),
        pytest.param("0", "0", "0", id="integer-zero"),
        pytest.param("1", "1", "1", id="integer-one"),
    ],
)
def test_config_key_repr_shows_boolean_meaning_without_changing_the_scalar(
    text: str, shown: str, stored: str
) -> None:
    value = _helper_load(text)

    assert display.config_key_repr(value) == shown
    assert str(value) == stored


_SEQUENCE_KEY_KIND = "a value of type CommentedKeySeq"
_MAPPING_KEY_KIND = "a value of type CommentedKeyMap"


@pytest.mark.parametrize(
    ("text", "shown", "stored", "kind"),
    [
        pytest.param(
            "{? [&a true, x] : 1}", "(True, 'x')", "(1, 'x')", _SEQUENCE_KEY_KIND, id="seq-true"
        ),
        pytest.param(
            "{? [&a false, 0] : 1}",
            "(False, 0)",
            "(0, 0)",
            _SEQUENCE_KEY_KIND,
            id="seq-false-beside-an-integer",
        ),
        pytest.param(
            "{? [true, x] : 1}", "(True, 'x')", "(True, 'x')", _SEQUENCE_KEY_KIND, id="seq-plain"
        ),
        pytest.param("{? [1, 0] : 1}", "(1, 0)", "(1, 0)", _SEQUENCE_KEY_KIND, id="seq-integers"),
        pytest.param(
            "{? {k: &a true} : 1}",
            "ordereddict({'k': True})",
            "ordereddict({'k': 1})",
            _MAPPING_KEY_KIND,
            id="map-true-value",
        ),
        pytest.param(
            "{? {&a false: 0} : 1}",
            "ordereddict({False: 0})",
            "ordereddict({0: 0})",
            _MAPPING_KEY_KIND,
            id="map-false-key-beside-an-integer",
        ),
        pytest.param(
            "{? {true: x} : 1}",
            "ordereddict({True: 'x'})",
            "ordereddict({True: 'x'})",
            _MAPPING_KEY_KIND,
            id="map-plain",
        ),
        pytest.param(
            "{? {1: 0} : 1}",
            "ordereddict({1: 0})",
            "ordereddict({1: 0})",
            _MAPPING_KEY_KIND,
            id="map-integers",
        ),
        pytest.param(
            "{? {? [&a true] : 1} : 2}",
            "ordereddict({(True,): 1})",
            "ordereddict({(1,): 1})",
            _MAPPING_KEY_KIND,
            id="seq-in-map",
        ),
        pytest.param(
            "{? {? [&a false, 0] : 1} : 2}",
            "ordereddict({(False, 0): 1})",
            "ordereddict({(0, 0): 1})",
            _MAPPING_KEY_KIND,
            id="seq-in-map-false-beside-an-integer",
        ),
        pytest.param(
            "{? {? {k: &a true} : 1} : 2}",
            "ordereddict({ordereddict({'k': True}): 1})",
            "ordereddict({ordereddict({'k': 1}): 1})",
            _MAPPING_KEY_KIND,
            id="map-in-map",
        ),
        pytest.param(
            "{? {? {? [&a true] : 1} : 2} : 3}",
            "ordereddict({ordereddict({(True,): 1}): 2})",
            "ordereddict({ordereddict({(1,): 1}): 2})",
            _MAPPING_KEY_KIND,
            id="seq-in-map-in-map",
        ),
    ],
)
def test_config_key_repr_shows_boolean_members_of_a_complex_key_without_changing_the_key(
    text: str, shown: str, stored: str, kind: str
) -> None:
    """A key written as a sequence or a mapping shows each anchored boolean in it, at any depth
    of the keys it holds, as the unanchored key shows it, while the stored key keeps its scalars,
    and its kind is described as before."""
    key = _helper_only_key(text)

    assert display.config_key_repr(key) == shown
    assert str(key) == stored
    assert display.remote_value_kind(key) == kind


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        pytest.param("&a false", "a boolean", id="anchored-false"),
        pytest.param("&a true", "a boolean", id="anchored-true"),
        pytest.param("false", "a boolean", id="plain-false"),
        pytest.param("true", "a boolean", id="plain-true"),
        pytest.param("0", "an integer", id="integer-zero"),
        pytest.param("1", "an integer", id="integer-one"),
    ],
)
def test_remote_value_kind_describes_anchored_booleans_as_booleans(text: str, kind: str) -> None:
    assert display.remote_value_kind(_helper_load(text)) == kind


# =============================================================================
# holds_a_tagged_value
# =============================================================================


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("!custom 's3://u:SEC RET@b/x'", id="tagged-scalar"),
        pytest.param("!!str x", id="str-tagged-scalar"),
        pytest.param("!<s3://u:wJalr/K7MDENG@bucket/x> 1", id="scalar-under-a-url-tag"),
        pytest.param("[a, [b, {c: !custom x}]]", id="value-at-any-depth"),
        pytest.param("{a: {!custom k: 1}}", id="key-of-a-nested-mapping"),
        pytest.param("[!!set {!custom m: null}]", id="set-member"),
        pytest.param("!!pairs [{a: !custom x}]", id="pair-value"),
        pytest.param("!!pairs [{!custom k: 1}]", id="pair-key"),
        pytest.param("{? [a, !custom x] : 1}", id="item-of-a-key-written-as-a-list"),
    ],
)
def test_holds_a_tagged_value_finds_a_tagged_scalar_wherever_it_stands(text: str) -> None:
    """A tagged scalar, one tagged ``!!str`` or under a tag that is a URL included, and a value
    that holds one as a key or a value of a mapping, a list item, a set member, a pair's key or
    value, or an item of a key written as a list, at any depth."""
    assert display.holds_a_tagged_value(_helper_load(text)), text


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("{!!str a: [1, b, {c: 2026-01-01}]}", id="str-tagged-key-read-as-text"),
        pytest.param("!!pairs [{a: [x]}]", id="pairs"),
        pytest.param("!!set {a: null}", id="set"),
        pytest.param("[&x shared, *x]", id="repeated-scalar"),
        pytest.param("x", id="text"),
    ],
)
def test_holds_a_tagged_value_is_false_for_a_value_without_one(text: str) -> None:
    """A value with no tagged scalar in it, a key tagged ``!!str`` (which reads as text)
    included."""
    assert not display.holds_a_tagged_value(_helper_load(text)), text


def _helper_lists_doubled(levels: int, leaf: str) -> str:
    """``levels`` lists, each holding the one before it twice through aliases, the first holding
    ``leaf``: written whole, the last holds ``leaf`` 2^(levels - 1) times."""
    return f"a0: &a0 [{leaf}]\n" + "".join(
        f"a{level}: &a{level} [*a{level - 1}, *a{level - 1}]\n" for level in range(1, levels)
    )


@pytest.mark.parametrize(
    ("leaf", "holds"),
    [pytest.param("!custom x", True, id="tagged-leaf"), pytest.param("x", False, id="plain-leaf")],
)
def test_holds_a_tagged_value_reads_each_list_aliases_share_once(leaf: str, holds: bool) -> None:
    """Lists whose aliases double at each of 40 levels are read once each, so the walk answers at
    once though their text would write the first list 2^39 times."""
    assert display.holds_a_tagged_value(_helper_load(_helper_lists_doubled(40, leaf))) is holds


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


@pytest.mark.parametrize("character", helpers.LAYOUT_CONTROLS)
def test_escape_control_writes_each_layout_control_as_a_unicode_escape(character: str) -> None:
    r"""A character that reorders or breaks a line is written as a backslash, `u` and four
    lower-case hex digits (`\u202e`), also in a composed message that keeps its own newlines."""
    expected = f"a\\u{ord(character):04x}b"
    escaped = display.escape_control(f"a{character}b")
    assert escaped == expected, escaped
    shown = display.terminal_message(display.compose("{value}\n", value=f"a{character}b"))
    assert shown == expected + "\n", shown


@pytest.mark.parametrize("character", helpers.LAYOUT_CONTROLS)
def test_each_reader_of_the_control_set_treats_a_layout_control_as_a_control(
    character: str,
) -> None:
    """A log line, a one-line value, a pivot-tui message, a renderable and a remote name never
    carry a character that reorders or breaks a line: the first four escape it, and a name
    holding it shows as ***."""
    text = f"a{character}b"
    assert character not in display.terminal_message(text), display.terminal_message(text)
    assert character not in display.safe_line(text), display.safe_line(text)
    assert character not in display.safe_message(text), display.safe_message(text)
    assert character not in display.escape_markup(text), display.escape_markup(text)
    assert display.redact_remote_name(text) == "***"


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
def test_escape_control_keeps_marks_joiners_soft_hyphens_and_rtl_text(text: str) -> None:
    """The format characters ordinary text holds, and right-to-left text, stay as written, also
    in a composed message that keeps its own newlines, and a remote name holding them shows as
    written."""
    assert display.escape_control(text) == text
    assert display.terminal_message(display.compose("{value}\n", value=text)) == text + "\n"
    assert display.redact_remote_name(text) == text


def test_terminal_message_escapes_then_redacts() -> None:
    """Opaque LF is outside text; only a composed template supplies authored layout."""
    message = "Failed:\n  https://user:token@host/x\ttail\x1b[31m"
    assert display.terminal_message(message) == (
        "Failed:\\x0a  https://***@host/x\\x09tail\\x1b[31m"
    )
    composed = display.compose("Failed:\n  {url}", url="https://user:token@host/x\ttail\x1b[31m")
    assert composed == message
    assert display.terminal_message(composed) == "Failed:\n  https://***@host/x\\x09tail\\x1b[31m"


def test_safe_message_keeps_newlines_for_pivot_tui() -> None:
    """pivot-tui (``run.py``'s invalid-pipeline banner) and its older releases show a plain
    message through ``safe_message``: each newline stays a line break, every other control
    character is escaped and URL credentials are hidden."""
    text = "a\nb\x1b[31m\thttps://u:p@h/x"
    assert display.safe_message(text) == "a\nb\\x1b[31m\\x09https://***@h/x"
    assert display.safe_message(display.compose("{value}", value=text)) == display.safe_message(
        text
    )


def test_safe_line_escapes_every_line_break_then_redacts() -> None:
    """A value shown on one line of Pivot's own stays on it, a composed message's line breaks
    included."""
    url = "https://user:token@host/x\ttail\x1b[31m"
    expected = "Failed:\\x0a  https://***@host/x\\x09tail\\x1b[31m"
    assert display.safe_line("Failed:\n  " + url) == expected
    assert display.safe_line(display.compose("Failed:\n  {url}", url=url)) == expected


def test_composed_message_nested_join_keeps_only_authored_layout() -> None:
    child = display.compose("Child:\n  {path}", path="a\nb\rc\td\x1b\u202e")
    message = display.compose(
        "Errors:\n{children}\nEnd", children=display.join("\n", ["", child, "other\nfield", ""])
    )
    assert str(message) == "Errors:\n\nChild:\n  a\nb\rc\td\x1b\u202e\nother\nfield\n\nEnd"
    assert display.terminal_message(message) == (
        "Errors:\n\nChild:\n  a\\x0ab\\x0dc\\x09d\\x1b\\u202e\nother\\x0afield\n\nEnd"
    )
    assert display.join("\n", []) == ""
    assert display.terminal_message(display.join("\n", [])) == ""


def test_composed_message_converts_before_escaping_and_preserves_raw_format() -> None:
    message = display.compose(
        "{value!s}|{value!r}|{path!r}|{path!a}|{path:>5.2}|{number:08.2f}|\\x0a|{{literal}}",
        value=helpers.MultilineText(),
        path="a\nbé",
        number=2.5,
    )
    assert str(message) == "a\nb|<a\nb>|'a\\nbé'|'a\\nb\\xe9'|   a\n|00002.50|\\x0a|{literal}"
    assert display.terminal_message(message) == (
        "a\\x0ab|<a\\x0ab>|'a\\nbé'|'a\\nb\\xe9'|   a\\x0a|00002.50|\\x0a|{literal}"
    )


def test_composed_message_nested_string_and_repr_conversions() -> None:
    child = display.compose("Child:\n{x}", x="a\nb")
    message = display.compose("{child}|{child!s}|{child!r}", child=child)
    assert str(message) == "Child:\na\nb|Child:\na\nb|'Child:\\na\\nb'"
    assert display.terminal_message(message) == ("Child:\na\\x0ab|Child:\na\\x0ab|'Child:\\na\\nb'")


def test_composed_message_none_missing_and_failed_conversion() -> None:
    assert display.compose("{value}", value=None) == "None"
    assert display.terminal_message(display.compose("{value:04d}", value=7)) == "0007"
    with pytest.raises(KeyError, match="missing"):
        display.compose("{missing}")
    with pytest.raises(ValueError, match="^conversion failed$"):
        display.compose("{value!s}", value=helpers.FailedConversion())
    with pytest.raises(ValueError, match="Unknown format code"):
        display.compose("{value:d}", value="not a number")


@pytest.mark.parametrize("dumps", [pickle.dumps, cloudpickle.dumps], ids=["pickle", "cloudpickle"])
def test_composed_message_pickle_json_and_identity_keep_raw_values(
    dumps: Callable[[object], bytes],
) -> None:
    child = display.compose("Child:\n{x}", x="a\nb")
    message = display.compose("Message:\n{child}", child=child)
    raw = "Message:\nChild:\na\nb"
    terminal = "Message:\nChild:\na\\x0ab"
    restored = pickle.loads(dumps(message))
    assert restored == raw
    assert str(restored) == raw
    assert hash(restored) == hash(raw)
    assert display.terminal_message(restored) == terminal
    assert display.terminal_message(message) == terminal
    assert display.terminal_message(display.terminal_message(message)) == terminal
    data = {message: [message, child, "a\nb", r"a\x0ab"]}
    assert display.to_json(data) == json.dumps(data)
    assert json.loads(display.to_json(data)) == {raw: [raw, "Child:\na\nb", "a\nb", r"a\x0ab"]}
    assert "a\nb" != r"a\x0ab"


class _CustomStr(str):
    @override
    def __str__(self) -> str:
        return "overridden\nvalue"


def test_text_of_runs_str_override_on_non_message_str_subclass() -> None:
    custom = _CustomStr("stored")
    assert display.text_of(custom) == "overridden\nvalue"
    assert display.text_of(RuntimeError(custom)) == "overridden\nvalue"
    composed = display.compose("Head:\n{x}", x="a\nb")
    assert display.terminal_message(display.text_of(composed)) == "Head:\na\\x0ab"
    assert display.terminal_message(display.text_of(RuntimeError(composed))) == "Head:\na\\x0ab"


@pytest.mark.parametrize(
    ("spec", "value", "expected"),
    [
        pytest.param("%.f", 2.4, "2", id="precision-without-digits"),
        pytest.param("%.2f", 2.5, "2.50", id="precision"),
        pytest.param("%5.f|", 2.4, "    2|", id="width-and-precision-without-digits"),
    ],
)
def test_percent_message_reads_every_precision_of_a_composed_template(
    spec: str, value: float, expected: str
) -> None:
    """A composed template's conversions are read as ``%`` reads them, a precision with no
    digits (``%.f``) included, so its terminal view shows what its text shows."""
    template = display.compose("a {name}\n{spec}", name="P\x1b", spec=spec)
    message = display.percent_message(template, (value,))
    assert str(message) == "a P\x1b\n" + expected
    assert display.terminal_message(message) == "a P\\x1b\n" + expected


def test_escape_markup_escapes_controls_and_markup() -> None:
    assert display.escape_markup("a\x1b[1m[bold]") == "a\\x1b[1m\\[bold]"


# =============================================================================
# rich_text
# =============================================================================

_SETTINGS = hypothesis.settings(max_examples=500, deadline=None, derandomize=True, database=None)
_SECONDS = 1.0


@dataclasses.dataclass(frozen=True)
class _Place:
    """A place a text stands in a line Pivot builds with ``Text.assemble``, and what the console
    prints there.

    ``before`` and ``after`` are Pivot's own parts around the text, ``style`` is the style
    ``rich_text`` gives the text and ``line_style`` the style of the whole line. The console
    prints the runs of ``printed_before``, then the text in the SGR parameters
    ``printed_style``, then the runs of ``printed_after``.
    """

    before: tuple[tuple[str, str], ...]
    style: str
    after: tuple[tuple[str, str], ...]
    line_style: str
    printed_before: tuple[tuple[str, str], ...]
    printed_style: str
    printed_after: tuple[tuple[str, str], ...]


_PLACES = {
    # Nothing after the text, as an engine diagnostic's message stands
    "end": _Place(
        before=(("⚠ Engine diagnostic:", "yellow bold"), (" ", "")),
        style="",
        after=(),
        line_style="",
        printed_before=(("⚠ Engine diagnostic:", "1;33"), (" ", "")),
        printed_style="",
        printed_after=(),
    ),
    # The text's style closes right after it, as a streamed output line's does
    "close": _Place(
        before=(("[demo/s1] ", "dim"),),
        style="dim",
        after=((" ok", ""),),
        line_style="",
        printed_before=(("[demo/s1] ", "2"),),
        printed_style="2",
        printed_after=((" ok", ""),),
    ),
    # A styled text starts right after it, as a search match does
    "open": _Place(
        before=(("before ", ""),),
        style="",
        after=(("def", "bold yellow"),),
        line_style="",
        printed_before=(("before ", ""),),
        printed_style="",
        printed_after=(("def", "1;33"),),
    ),
    # The text is inside the line's style, with Pivot's words on both sides
    "inside": _Place(
        before=(("before ", ""),),
        style="bold",
        after=((" after", ""),),
        line_style="yellow",
        printed_before=(("before ", "33"),),
        printed_style="1;33",
        printed_after=((" after", "33"),),
    ),
}


def _helper_line(text: rich.text.Text, place: _Place) -> rich.text.Text:
    """``text`` at ``place`` in a line of Pivot's."""
    return rich.text.Text.assemble(*place.before, text, *place.after, style=place.line_style)


def _helper_expected(shown: str, place: _Place) -> list[tuple[str, str]]:
    """The runs the console must print for a text that shows as ``shown`` at ``place``."""
    return rich_text_rows.merged(
        [*place.printed_before, (shown, place.printed_style), *place.printed_after]
    )


@pytest.mark.parametrize(
    ("text", "shown", "place"),
    [
        pytest.param(row.text, row.shown, _PLACES[place], id=f"{row.row}-{place}")
        for row in rich_text_rows.ROWS
        for place in row.places
    ],
)
def test_rich_text_prints_each_row_as_given(text: str, shown: str, place: _Place) -> None:
    """Each character of the text prints, none added or dropped and none read as a tag or an
    emoji code, in the text's style, and Pivot's own parts after it print in theirs."""
    printed = rich_text_rows.printed(_helper_line(display.rich_text(text, place.style), place))

    assert rich_text_rows.runs(printed) == _helper_expected(shown, place), (
        "the text and the styles after it, as the console printed them"
    )


@_SETTINGS
@hypothesis.given(text=st.text(st.characters(exclude_characters="\\[:")))
def test_rich_text_prints_as_the_escaped_markup_on_every_other_text(text: str) -> None:
    """A text with no backslash, no ``[`` and no ``:`` holds no escape, no tag and no emoji code,
    and prints as its escaped markup line prints: the same characters in the same styles."""
    markup = rich_text_rows.printed(f"[dim red]{display.escape_markup(text)}[/dim red]")

    assert rich_text_rows.runs(
        rich_text_rows.printed(display.rich_text(text, "dim red"))
    ) == rich_text_rows.runs(markup), f"{text!r} prints otherwise than its escaped markup line"


def test_rich_text_prints_200000_backslashes_in_under_a_second() -> None:
    """The run before a closing style: a run Rich's own markup parse reads in time in its
    square."""
    place = _PLACES["close"]

    with helpers.collector_paused():
        start = time.perf_counter()
        printed = rich_text_rows.printed(
            _helper_line(display.rich_text(rich_text_rows.BACKSLASHES, place.style), place)
        )
        seconds = time.perf_counter() - start

    assert seconds < _SECONDS, f"printing took {seconds:.2f} s"
    assert rich_text_rows.runs(printed) == _helper_expected(rich_text_rows.BACKSLASHES, place), (
        "the backslashes print whole, and the style after them applies"
    )


def test_rich_text_puts_the_linear_patterns_in_rich() -> None:
    """A fresh interpreter that calls only ``display.rich_text`` searches with the linear forms of
    Rich's tag and line-end patterns (``pivot.rich_patterns``).

    The probe reads Rich's two patterns right after the call, before it imports ``rich_patterns``
    itself, so its own import cannot put them in place.
    """
    probe = (
        "import rich.markup, rich.text; from pivot import display; "
        "display.rich_text('x', 'dim'); "
        "tags, whitespace = rich.markup.RE_TAGS, rich.text._re_whitespace; "
        "from pivot import rich_patterns; "
        "print(tags is rich_patterns.LINEAR_TAGS, "
        "whitespace is rich_patterns.LINEAR_TRAILING_WHITESPACE)"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe], stdout=subprocess.PIPE, text=True, check=True, timeout=60
    )
    assert result.stdout.split() == ["True", "True"], (
        f"the tag pattern, then the line-end pattern, is the linear form: {result.stdout!r}"
    )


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


def _helper_deep_json_value(depth: int) -> object:
    value: object = 1
    for _ in range(depth):
        value = [value]
    return value


def test_to_json_with_source_refuses_deep_value_by_name() -> None:
    with pytest.raises(exceptions.PivotError) as refused:
        display.to_json(_helper_deep_json_value(1000), source="Metric file m.yaml")
    assert str(refused.value) == "Metric file m.yaml is nested too deep to encode as JSON"
    deep_input_support.assert_no_generic_report(str(refused.value))


def test_to_json_without_source_keeps_recursion_error() -> None:
    with pytest.raises(RecursionError):
        display.to_json(_helper_deep_json_value(1000))


def test_to_json_keeps_stack_safe_deep_value() -> None:
    depth = sys.getrecursionlimit() - recursion_gc_support._helper_stack_depth() - 40
    value = _helper_deep_json_value(depth)
    assert display.to_json(value) == "[" * depth + "1" + "]" * depth


# =============================================================================
# noted_lines
# =============================================================================


def test_noted_lines_names_each_line_once_with_the_number_of_its_stages() -> None:
    build, log = "BUILD_ID changed; excused", "/etc/log changed; excused: \x1b[2J\nas asked"
    assert display.noted_lines([]) == []
    assert display.noted_lines([[], []]) == []
    assert display.noted_lines([[log, build], [], [build, build]]) == [
        "  /etc/log changed; excused: \\x1b[2J\\x0aas asked",
        f"  {build} (2 stages)",
    ]


def test_noted_lines_puts_them_below_a_heading_where_there_are_any() -> None:
    assert display.noted_lines([["a", "b"]], heading="Left out:") == [
        "  Left out:",
        "    a",
        "    b",
    ]
    assert display.noted_lines([[]], heading="Left out:") == []
