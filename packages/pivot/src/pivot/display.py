"""Make values safe to show: hide URL credentials, escape control characters, write strict JSON.

Every URL Pivot prints goes through ``redact_url_credentials``, and a remote URL it refuses
through ``redact_remote_url``; every value read from a file
(``.pvt``, lock, config, remote listing) that text output prints goes through
``escape_control``, or ``escape_markup`` where Rich or Textual renders it; every log line and
error message the CLI prints goes through ``safe_message``; every ``--json`` document, JSONL
line and agent RPC message is encoded by ``to_json``.
"""

from __future__ import annotations

import json
import math
import re
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Callable

# A scheme and "://", then the authority up to its last "@": the user-info. The authority ends
# at the first "/" or space, so an "@" in a path, or further along a message, is not user-info.
# A "?" or "#" does not end it, as git reads a URL ("@ past the first slash does not count",
# git's transport.c, transport_anonymize_url): a password holding a raw "?" or "#" is hidden
# whole, and an "@" in a query or fragment before any "/" hides the text up to it, more than
# needed but never less. Every other character, a control character included, stays inside the
# authority, so a carriage return in a credential cannot end it early and leave the rest of the
# secret shown. Text without URL user-info comes back unchanged.
#
# A scheme is a letter, then letters, digits, "+", "." and "-": without the lookbehind, a search
# tries a scheme at each letter of a run of those characters, and each try reads to the end of
# the run, so the time grows with the square of the run's length. "://" can stand only at the
# end of a run, so the run's first letter is the only start that can match. The lookbehind
# tries a scheme only where a run starts, and the first group keeps the run's leading digits,
# "+", "." and "-", which cannot start a scheme.
_URL_USER_INFO = re.compile(r"(?<![A-Za-z0-9+.\-])([0-9+.\-]*)([A-Za-z][A-Za-z0-9+.\-]*://)[^/ ]*@")

# Unicode category Cc is exactly these code points: C0 controls, DEL and C1 controls.
CONTROL_CHARACTER = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_CONTROL_CHARACTER_BUT_NEWLINE = re.compile(r"[\x00-\x09\x0b-\x1f\x7f-\x9f]")

_SCHEME = re.compile(r"[A-Za-z][A-Za-z0-9+.\-]*")

# S3 accepts the colon resource separator in these access point ARN shapes. Keep this check
# structural: botocore owns the remaining ARN validation.
# https://docs.aws.amazon.com/IAM/latest/UserGuide/reference-arns.html#arns-syntax
_S3_ACCESS_POINT_ARN = re.compile(
    r"arn:aws(?:-[a-z]+)*:s3(?:-object-lambda|-outposts)?:[a-z0-9-]*:[0-9]{12}:"
    + r"(?:outpost:[a-z0-9-]+:)?accesspoint:[a-z0-9.-]+"
)


def redact_url_credentials(text: str) -> str:
    """Replace the user-info of every URL in ``text`` with ``***``.

    ``https://user:token@host/repo`` becomes ``https://***@host/repo``, and so do the user-only
    and password-only forms. ``text`` may be one URL or a message that holds URLs. An scp-like
    ``git@host:repo`` is not a URL and is left as is: it has no password field, and its user is
    the SSH login, not a secret.
    """
    return _URL_USER_INFO.sub(r"\1\2***@", text)


def remote_bucket_holds_user_info(scheme: str, bucket: str) -> bool:
    """Identify raw bucket markers whose remote URL must not be shown past its scheme."""
    is_s3_access_point = scheme == "s3" and _S3_ACCESS_POINT_ARN.fullmatch(bucket) is not None
    return "@" in bucket or (":" in bucket and not is_s3_access_point)


def redact_remote_url(url: str) -> str:
    """Show a refused remote URL without any text after its scheme when it may hold user-info.

    The raw bucket part ends at the first ``/`` after ``://``. An ``@`` or ``:`` in it masks
    the whole suffix as ``<scheme>://***``. Only an S3 access point ARN, for ``s3://`` alone,
    exempts a colon. Never retain a bucket or prefix: either can hold part of a password.

    A malformed scheme, including one with leading whitespace, also masks the whole suffix, and
    the text before ``://`` stays as written unless it holds an ``@``. Text with an ``@`` before
    ``://``, or with an ``@`` and no ``://``, shows as ``***``: no part of it is known to be free
    of a password. Other text with no ``://`` comes back unchanged. This is an output helper, not
    validation: refusal must use the raw bucket markers, even for an already-masked input.
    """
    head, separator, tail = url.partition("://")
    if "@" in head:
        return "***"
    if not separator:
        return url
    if _SCHEME.fullmatch(head) and not remote_bucket_holds_user_info(head, tail.partition("/")[0]):
        return url
    return f"{head}://***"


def escape_control(text: str, *, keep_newlines: bool = False) -> str:
    r"""Write each control character in ``text`` as visible ``\xNN`` text.

    Covers every C0 control (tab and newline included, so one value stays on one line), DEL and
    every C1 control, so a value read from a file cannot move the cursor or restyle the terminal.
    ``keep_newlines`` keeps each newline, for a whole message whose own line breaks are its
    layout; every other control is still escaped.
    """
    pattern = _CONTROL_CHARACTER_BUT_NEWLINE if keep_newlines else CONTROL_CHARACTER
    return pattern.sub(lambda match: f"\\x{ord(match.group()):02x}", text)


def safe_message(text: str) -> str:
    """``text``, a whole log line or error message, made safe to print to a terminal.

    Escapes every control character except the message's newlines, then hides URL credentials.
    """
    return redact_url_credentials(escape_control(text, keep_newlines=True))


def escape_markup(text: str) -> str:
    """``text`` ready for a Rich or Textual renderable: controls escaped, then markup escaped.

    Rich strips only five C0 codes (BEL, BS, VT, FF, CR) from a renderable, so ESC, DEL and
    the C1 controls would otherwise reach the terminal; Rich's markup escape covers only
    markup. One value stays on one line, as in plain text output.

    The markup escape is ``rich_patterns.escape``. Importing ``rich_patterns`` first puts its
    linear patterns in Rich's place (see that module). It imports Rich, so it is imported here
    and not with this module: ``path_policy`` and every worker import this module, and need no
    Rich.
    """
    from pivot import rich_patterns

    return rich_patterns.escape(escape_control(text))


def to_json(
    value: object,
    *,
    indent: int | None = None,
    default: Callable[[object], object] | None = None,
    sort_keys: bool = False,
) -> str:
    """Encode ``value`` as one RFC 8259 JSON text.

    A non-finite float is written as the string ``"Infinity"``, ``"-Infinity"`` or ``"NaN"``:
    the names Python's ``json`` writes bare, quoted so that strict parsers (jq, Go,
    ``JSON.parse``) accept the text. ``default`` converts other objects as ``json.dumps`` does,
    and its results get the same treatment. ``sort_keys`` orders each object's keys, for a text
    two equal values must share. ``allow_nan=False`` refuses any non-finite float that gets
    past the conversion.
    """
    finite_default = None if default is None else _finite_default(default)
    return json.dumps(
        _finite(value),
        indent=indent,
        default=finite_default,
        sort_keys=sort_keys,
        allow_nan=False,
    )


def _finite_default(default: Callable[[object], object]) -> Callable[[object], object]:
    return lambda obj: _finite(default(obj))


def _finite(value: object) -> object:
    """``value`` with each non-finite float, as a value or a key, replaced by its name."""
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        if math.isnan(value):
            return "NaN"
        return "Infinity" if value > 0 else "-Infinity"
    if isinstance(value, dict):
        mapping = cast("dict[object, object]", value)
        return {
            (_finite(key) if isinstance(key, float) else key): _finite(item)
            for key, item in mapping.items()
        }
    if isinstance(value, (list, tuple)):
        items = cast("list[object] | tuple[object, ...]", value)
        return [_finite(item) for item in items]
    return value
