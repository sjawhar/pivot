"""Whether the settle running in this context runs on the event loop's thread, where nothing may
wait (``executor.settle.settle_stage`` with ``inline``), and the check each step that would wait,
or do work that grows with a file's size, makes before it starts (``refuse_wait``).

A step deep in the settle (an artifact lock, a hash, a recompute of a fingerprint) sits below the
settle, which imports it, so the settle names itself here for its own context: a step of an inline
settle refuses (``MustWait``) and the settle starts again on a worker thread; a step of any other
caller goes on as before."""

from __future__ import annotations

import contextvars
import os
import stat
from typing import NoReturn, final


class MustWait(Exception):  # noqa: N818 - a signal to settle elsewhere, not an error
    """An inline settle reached a step that would wait, or do work that grows with a file's
    size, which the message names: it let every artifact lock it held go, having written no
    record, and its caller settles the stage again from the start on a worker thread."""


@final
class Inline:
    """One inline settle (``enter``): the first step it refused, and whether it began writing
    its records, after which nothing refuses."""

    __slots__ = ("refused", "writing")

    def __init__(self) -> None:
        self.refused: str | None = None
        self.writing: bool = False

    def refuse(self, step: str) -> NoReturn:
        """End the settle before ``step``, which names what would wait."""
        if self.refused is None:
            self.refused = step
        raise MustWait(step)

    def check(self) -> None:
        """Refuse again, before the settle writes a record or returns, a step that refused and
        whose caller caught the refusal and went on, so no outcome rests on that step."""
        if self.refused is not None and not self.writing:
            raise MustWait(self.refused)


_settle: contextvars.ContextVar[Inline | None] = contextvars.ContextVar(
    "inline_settle", default=None
)


def enter(inline: Inline) -> contextvars.Token[Inline | None]:
    """Make ``inline`` refuse each step of this context that would wait, until ``leave``."""
    return _settle.set(inline)


def leave(token: contextvars.Token[Inline | None]) -> None:
    """Undo the ``enter`` that gave ``token``."""
    _settle.reset(token)


def refuse_wait(step: str, *subjects: object) -> None:
    """Before ``step`` (with each of ``subjects`` in its ``{}``, formatted only to refuse), which
    would wait or do work that grows with a file's size: end the settle this context runs inline
    (``Inline.refuse``); nothing anywhere else."""
    inline = _settle.get()
    if inline is not None:
        inline.refuse(step.format(*subjects))


def read_bytes(path: str | os.PathLike[str]) -> bytes:
    """``open(path, "rb").read()``, whose errors it raises. In an inline settle, an entry that
    is not a regular file, whose open or read can wait for ever (a FIFO for a writer, a device),
    is refused first (``refuse_wait``): the open takes ``O_NONBLOCK``, which a FIFO's open does
    not wait under, and the open entry is checked before any read; an open that would wait for a
    lease to break is refused too."""
    inline = _settle.get()
    if inline is None:
        with open(path, "rb") as file:
            return file.read()
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOCTTY | os.O_NONBLOCK | os.O_CLOEXEC)
    except BlockingIOError:
        inline.refuse(f"an open of {os.fspath(path)}, which waits for a lease to break")
    with open(descriptor, "rb") as file:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            inline.refuse(f"a read of {os.fspath(path)}, which is not a regular file")
        os.set_blocking(descriptor, True)
        return file.read()
