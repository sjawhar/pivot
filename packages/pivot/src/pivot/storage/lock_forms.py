"""A lock file as JSON, kept in the state database so that a command that finds the same bytes again
reads no YAML: reading it as YAML takes many times longer, and a run in which nothing changed
reads every lock.

The lock file stays the one record. A form is taken only for exactly the bytes it was made from,
decoded as they were then, and a form of another version or a damaged one reads as none, so no
answer depends on one being there. ``lock`` reads and keeps them.
"""

from __future__ import annotations

import hashlib
import json

from pivot import gc_guard

# Changes with what a form holds, or with how Pivot reads YAML.
_VERSION = b"1"
_DIGEST = 16  # bytes of each digest


def form(data: bytes, encoding: str, document: object) -> bytes | None:
    """The form of a lock file whose bytes ``data``, decoded as ``encoding``, read as
    ``document``; None where JSON does not give the same document back, as for a date."""
    try:
        with gc_guard.pause_gc():
            text = json.dumps(document, separators=(",", ":")).encode()
            if json.loads(text) != document:
                return None
    except (TypeError, ValueError, RecursionError):
        return None
    return _VERSION + _source(data, encoding) + _digest(text) + text


def document(kept: bytes, data: bytes, encoding: str) -> object | None:
    """The document of the form ``kept``, or None where it is not one of ``data`` decoded as
    ``encoding``, of this version and whole."""
    head = _VERSION + _source(data, encoding)
    text = kept[len(head) + _DIGEST :]
    if kept[: len(head) + _DIGEST] != head + _digest(text):
        return None
    try:
        with gc_guard.pause_gc():
            return json.loads(text)
    except RecursionError:
        return None


def _source(data: bytes, encoding: str) -> bytes:
    return _digest(encoding.lower().encode() + b"\0" + data)


def _digest(data: bytes) -> bytes:
    return hashlib.blake2b(data, digest_size=_DIGEST).digest()
