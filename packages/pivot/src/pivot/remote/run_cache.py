"""Run-cache rows on a remote: the rows a remote holds beside its cache objects, one per stage and
64-hex run key, at ``keys.run_cache_key``.

This module holds ``RemoteRef``, the remote a command reads run-cache rows from or sends them to.
"""

from __future__ import annotations

from typing import NamedTuple


class RemoteRef(NamedTuple):
    """The remote whose run-cache rows a command reads or sends: its configured name, and its URL
    as its backend normalizes it (``RemoteStorage.url``). ``protocol.open_remote(url)`` opens it
    again, in any process: a tuple of two strings pickles."""

    name: str
    url: str
