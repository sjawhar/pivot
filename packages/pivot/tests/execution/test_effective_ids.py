"""A stage's prediction and its run in a process whose real and effective ids differ, which this
user cannot make: ``os.access`` without ``effective_ids`` refuses the artifact lock files, as in a
lock directory of mode 0700 that the effective user owns, while the opens, which use the
effective ids, succeed. The run's settle opens those lock files; the prediction reads their
access as those opens meet it."""

from __future__ import annotations

import functools
import os
from typing import TYPE_CHECKING, Any

from pivot import api, compose, executor
from pivot.types import StageStatus

if TYPE_CHECKING:
    from collections.abc import Callable

    import pytest

_STAGE = "test/_helper_shout"


@compose.stage
def _helper_shout(raw: str) -> str:
    return raw.upper()


def _helper_access_of_effective_ids(
    real: Callable[..., bool], lock_dir: str, path: Any, mode: int, *args: Any, **kwargs: Any
) -> bool:
    """``real``'s ``os.access``, refusing a read with the real ids (no ``effective_ids``) of
    ``lock_dir`` or of a path in it."""
    if not kwargs.get("effective_ids", False) and not isinstance(path, int):
        found = os.path.realpath(path)
        if found == lock_dir or found.startswith(lock_dir + os.sep):
            return False
    return real(path, mode, *args, **kwargs)


def test_a_stage_is_predicted_as_its_run_settles_it_where_only_the_effective_ids_open_its_locks(
    mock_discovery: compose.Pipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stage ran once, which left its artifact lock files, and its input changed since. With
    those lock files open to the effective ids alone, the prediction names the stage ``run``
    with the run key that the run, whose settle takes the artifact locks, runs it with."""
    raw = mock_discovery.root / "data" / "raw" / "raw.txt"
    raw.parent.mkdir(parents=True)
    raw.write_text("first")
    with mock_discovery:
        _helper_shout(mock_discovery.input("raw.txt", t=str))
    first = executor.run(pipeline=mock_discovery)
    assert first[_STAGE]["status"] == StageStatus.RAN, first
    raw.write_text("second")
    lock_dir = os.path.realpath(mock_discovery.root / ".pivot" / "locks")
    assert os.listdir(lock_dir), "the first run left its artifact lock files"
    refusing: Callable[..., bool] = functools.partial(
        _helper_access_of_effective_ids, os.access, lock_dir
    )
    monkeypatch.setattr(os, "access", refusing)

    (decided,) = api.stage_decisions(mock_discovery)
    ran = executor.run(pipeline=mock_discovery)

    assert (decided["stage"], decided["outcome"]) == (_STAGE, "run"), decided
    summary = ran[_STAGE]
    assert summary["status"] == StageStatus.RAN, summary
    assert "outcome" in summary and "run_key" in summary, summary
    assert (summary["outcome"], summary["run_key"]) == ("run", decided["run_key"]), (
        decided,
        summary,
    )
