"""The hooks an embedder gives one run of Pivot's command line (``pivot.api.main``).

They live in a ``ContextVar``, set for the command and reset after it, so a load or a run outside
that command sees none. Pivot's engine thread copies the context (``cli._run_common``), so a load
it makes in watch mode sees the command's hooks.
"""

from __future__ import annotations

import contextlib
import contextvars
from typing import TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from pivot.registry import PipelineLike


class RunRequest(TypedDict):
    """A run a ``repro`` or ``run`` command is about to start."""

    targets: list[str] | None  # the stages it names; None for the whole pipeline
    force: bool
    single_stage: bool  # True for ``pivot run``, which runs only the named stages


class RunPlan(TypedDict):
    """What to run of a ``RunRequest``: ``targets``, and each target ``refused``, with why, which
    Pivot prints on stderr and reports failed (the command exits 1) and does not run. ``targets``
    None runs the whole pipeline (``repro`` only); an empty list runs nothing."""

    targets: list[str] | None
    refused: dict[str, str]


class Hooks(TypedDict, total=False):
    """Code an embedder runs inside Pivot's command line.

    ``around_load`` returns a context manager each pipeline load runs inside. ``after_load`` is
    called with each pipeline a command loads, before the command reads any input of it.
    ``before_run`` is called before each ``repro`` or ``run`` starts its run, and decides what of
    it runs.
    """

    around_load: Callable[[], contextlib.AbstractContextManager[object]]
    after_load: Callable[[PipelineLike], None]
    before_run: Callable[[RunRequest], RunPlan]


_current = contextvars.ContextVar[Hooks | None]("pivot_hooks", default=None)


@contextlib.contextmanager
def installed(hooks: Hooks) -> Iterator[None]:
    """Set ``hooks`` for the block; a name no hook has is a ``TypeError``, so a misspelled hook
    is not silently left out."""
    if unknown := sorted(set(hooks) - Hooks.__optional_keys__):
        raise TypeError(
            f"No such Pivot hook: {unknown}; hooks are {sorted(Hooks.__optional_keys__)}"
        )
    token = _current.set(hooks)
    try:
        yield
    finally:
        _current.reset(token)


def current() -> Hooks:
    """The hooks set for this command, or none."""
    return _current.get() or Hooks()


def around_load() -> contextlib.AbstractContextManager[object]:
    """The context a pipeline load runs inside: the ``around_load`` hook's, else none."""
    hooks = current()
    return hooks["around_load"]() if "around_load" in hooks else contextlib.nullcontext()


def after_load(pipeline: PipelineLike) -> None:
    """Hand ``pipeline``, which a command just loaded, to the ``after_load`` hook."""
    hooks = current()
    if "after_load" in hooks:
        hooks["after_load"](pipeline)
