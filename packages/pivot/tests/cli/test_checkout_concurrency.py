from __future__ import annotations

import asyncio
import concurrent.futures
import functools
import multiprocessing
import os
import pathlib
from typing import TYPE_CHECKING

import pytest

from pivot import project
from pivot.cli import _checkout_restore
from pivot.storage import cache, listing, ownership, workspace
from pivot.types import FileHash, HashInfo, is_dir_hash

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from threading import Barrier

    from pivot.storage import state

_N_FILES = 6
_N_DIRS = 2
_FILE_LINES = 20_000


def _helper_file_content(i: int) -> str:
    return f"file {i}\n" * _FILE_LINES


def _helper_expected(output_hash: HashInfo, cache_dir: pathlib.Path) -> _checkout_restore.Expected:
    """What checkout expects at an output, reading a directory's listing from the cache."""
    if not is_dir_hash(output_hash):
        return _checkout_restore.Expected(output_hash)
    return _checkout_restore.Expected(
        output_hash,
        functools.partial(
            listing.read, None, output_hash, cache_dir, view=workspace.DISK, published=None
        ),
    )


def _helper_cache_outputs(root: pathlib.Path) -> dict[str, HashInfo]:
    """Cache file and directory outputs that share one parent, then remove them."""
    cache_dir = root / "cache"
    parent = root / "data" / "shared"
    parent.mkdir(parents=True)
    hashes = dict[str, HashInfo]()
    for i in range(_N_FILES):
        path = parent / f"file{i}.txt"
        path.write_text(_helper_file_content(i))
        hashes[str(path)] = cache.save_to_cache(
            path, cache_dir, checkout_mode=cache.CheckoutMode.COPY
        )
    for i in range(_N_DIRS):
        path = parent / f"dir{i}"
        path.mkdir()
        for j in range(10):
            (path / f"f{j}.txt").write_text(f"dir {i} file {j}\n")
        hashes[str(path)] = cache.save_to_cache(
            path, cache_dir, checkout_mode=cache.CheckoutMode.COPY
        )
    for path in hashes:
        cache.remove_output(pathlib.Path(path))
    return hashes


def _helper_own_restore(
    path: pathlib.Path, output_hash: HashInfo, cache_dir: pathlib.Path
) -> ownership.ForcedRestore:
    """What checkout replaces restoring a tracked path to its own place (``_restore_targets``),
    reading the cache at ``cache_dir`` (the object root) as it stands."""
    return ownership.ForcedRestore(
        replacement=ownership.tracked_restore(path),
        restored=output_hash,
        claims=None,
        published=cache.Published(cache_dir),
        view=workspace.DISK,
    )


def _helper_checkout_all_at_barrier(
    root: pathlib.Path,
    hashes: dict[str, HashInfo],
    cache_dir: pathlib.Path,
    state_dir: pathlib.Path,
    checkout_modes: list[cache.CheckoutMode],
    behavior: _checkout_restore.CheckoutBehavior,
    barrier: Barrier,
) -> list[str]:
    """Check out every output from 8 threads, like one `pivot checkout` process."""
    project._project_root_cache = root
    barrier.wait()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures = [
            pool.submit(
                _checkout_restore._restore_path_sync,
                pathlib.Path(path),
                _helper_expected(output_hash, cache_dir),
                cache_dir,
                checkout_modes,
                behavior,
                state_dir,
                target=_helper_own_restore(pathlib.Path(path), output_hash, cache_dir),
            )
            for path, output_hash in hashes.items()
        ]
    failures = list[str]()
    for future in futures:
        exc = future.exception()
        if exc is not None:
            failures.append(f"{type(exc).__name__}: {exc}")
        elif future.result().result == "missing":
            failures.append(f"missing: {future.result().name}")
    return failures


def _helper_checkout_crash_after_backup_rename(
    path: pathlib.Path,
    output_hash: HashInfo,
    cache_dir: pathlib.Path,
    state_dir: pathlib.Path,
) -> None:
    """Simulate a restore killed immediately after its directory backup rename."""
    original_rename = pathlib.Path.rename

    def _rename_and_crash(source: pathlib.Path, target: pathlib.Path) -> pathlib.Path:
        result = original_rename(source, target)
        if source == path and target.name.startswith(cache._BACKUP_TEMP_PREFIX):
            os._exit(73)
        return result

    pathlib.Path.rename = _rename_and_crash  # pyright: ignore[reportAttributeAccessIssue]
    _ = cache.restore_from_cache(
        path,
        output_hash,
        cache_dir,
        checkout_modes=[cache.CheckoutMode.COPY],
        state_dir=state_dir,
    )


def test_checkout_recovers_fresh_crash_orphans_under_outer_lock(tmp_path: pathlib.Path) -> None:
    """A retry of checkout removes a killed checkout's fresh target-tagged artifacts (#228)."""
    target = tmp_path / "data" / "out"
    target.mkdir(parents=True)
    (target / "result.txt").write_text("cached content")
    cache_dir = tmp_path / "cache"
    state_dir = tmp_path / ".pivot"
    output_hash = cache.save_to_cache(target, cache_dir, checkout_mode=cache.CheckoutMode.COPY)
    (target / "result.txt").write_text("old workspace content")

    ctx = multiprocessing.get_context("spawn")
    process = ctx.Process(
        target=_helper_checkout_crash_after_backup_rename,
        args=(target, output_hash, cache_dir, state_dir),
    )
    process.start()
    process.join(timeout=60)

    assert process.exitcode == 73
    assert not target.exists()

    outcome = _checkout_restore._restore_path_sync(
        target,
        _helper_expected(output_hash, cache_dir),
        cache_dir,
        [cache.CheckoutMode.COPY],
        _checkout_restore.CheckoutBehavior.SKIP_EXISTING,
        state_dir,
        target=_helper_own_restore(target, output_hash, cache_dir),
    )
    assert (outcome.result, outcome.name) == ("restored", "out")
    assert (target / "result.txt").read_text() == "cached content"
    assert not [p.name for p in target.parent.iterdir() if p.name.startswith(".pivot_")]


def _helper_checkout_file_crash_before_replace(
    root: pathlib.Path,
    path: pathlib.Path,
    output_hash: HashInfo,
    cache_dir: pathlib.Path,
    state_dir: pathlib.Path,
) -> None:
    """Simulate a file checkout killed after it staged its temp file, before the rename."""
    project._project_root_cache = root

    def _replace_and_crash(self: pathlib.Path, target: pathlib.Path) -> pathlib.Path:
        os._exit(73)

    pathlib.Path.replace = _replace_and_crash  # pyright: ignore[reportAttributeAccessIssue]
    _ = _checkout_restore._restore_path_sync(
        path,
        _helper_expected(output_hash, cache_dir),
        cache_dir,
        [cache.CheckoutMode.COPY],
        _checkout_restore.CheckoutBehavior.FORCE,
        state_dir,
        target=_helper_own_restore(path, output_hash, cache_dir),
    )


def test_file_checkout_removes_staging_file_left_by_killed_checkout(
    tmp_path: pathlib.Path,
) -> None:
    """A retry of a killed file checkout removes the temp file it staged (#228)."""
    data = tmp_path / "data"
    data.mkdir()
    target = data / "out.txt"
    target.write_text("cached content\n")
    cache_dir = tmp_path / "cache"
    state_dir = tmp_path / ".pivot"
    output_hash = cache.save_to_cache(target, cache_dir, checkout_mode=cache.CheckoutMode.COPY)

    process = multiprocessing.get_context("spawn").Process(
        target=_helper_checkout_file_crash_before_replace,
        args=(tmp_path, target, output_hash, cache_dir, state_dir),
    )
    process.start()
    process.join(timeout=60)

    assert process.exitcode == 73
    assert [p.name for p in data.iterdir() if p.name.startswith(".pivot_")], "nothing staged"

    outcome = _checkout_restore._restore_path_sync(
        target,
        _helper_expected(output_hash, cache_dir),
        cache_dir,
        [cache.CheckoutMode.COPY],
        _checkout_restore.CheckoutBehavior.FORCE,
        state_dir,
        target=_helper_own_restore(target, output_hash, cache_dir),
    )
    assert (outcome.result, outcome.name) == ("restored", "out.txt")

    assert sorted(p.name for p in data.iterdir()) == ["out.txt"]
    assert target.read_text() == "cached content\n"


def test_file_checkout_computes_restore_token_once(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A checkout reuses the token from its held restore lock."""
    target = tmp_path / "data" / "out.txt"
    target.parent.mkdir(parents=True)
    target.write_text("cached content\n")
    cache_dir = tmp_path / "cache"
    state_dir = tmp_path / ".pivot"
    output_hash = cache.save_to_cache(target, cache_dir, checkout_mode=cache.CheckoutMode.COPY)
    calls = list[pathlib.Path]()
    original_token = cache._restore_target_token

    def _counted_token(path: pathlib.Path) -> str:
        calls.append(path)
        return original_token(path)

    monkeypatch.setattr(cache, "_restore_target_token", _counted_token)

    outcome = _checkout_restore._restore_path_sync(
        target,
        _helper_expected(output_hash, cache_dir),
        cache_dir,
        [cache.CheckoutMode.COPY],
        _checkout_restore.CheckoutBehavior.FORCE,
        state_dir,
        target=_helper_own_restore(target, output_hash, cache_dir),
    )
    assert (outcome.result, outcome.name) == ("restored", "out.txt")
    assert calls == [target]


@pytest.mark.parametrize(
    "behavior",
    [_checkout_restore.CheckoutBehavior.ERROR, _checkout_restore.CheckoutBehavior.FORCE],
)
@pytest.mark.parametrize(
    "checkout_modes",
    [
        pytest.param([cache.CheckoutMode.COPY], id="copy"),
        pytest.param(cache.DEFAULT_CHECKOUT_MODE_ORDER, id="default-order"),
    ],
)
def test_concurrent_checkouts_of_same_outputs(
    tmp_path: pathlib.Path,
    checkout_modes: list[cache.CheckoutMode],
    behavior: _checkout_restore.CheckoutBehavior,
) -> None:
    """Concurrent checkout processes of the same project all succeed (#461).

    No process may observe another's half-restored output, and --force may not
    delete an output another process is restoring.
    """
    hashes = _helper_cache_outputs(tmp_path)
    cache_dir = tmp_path / "cache"
    state_dir = tmp_path / ".pivot"
    parent = tmp_path / "data" / "shared"
    n_procs = 4
    ctx = multiprocessing.get_context("spawn")
    failures = list[str]()
    with ctx.Manager() as manager, ctx.Pool(n_procs) as pool:
        barrier = manager.Barrier(n_procs, timeout=60)
        for _ in range(5):
            results = pool.starmap(
                _helper_checkout_all_at_barrier,
                [(tmp_path, hashes, cache_dir, state_dir, checkout_modes, behavior, barrier)]
                * n_procs,
            )
            failures.extend(f for result in results for f in result)
            for i in range(_N_FILES):
                assert (parent / f"file{i}.txt").read_text() == _helper_file_content(i)
            for i in range(_N_DIRS):
                for j in range(10):
                    assert (parent / f"dir{i}" / f"f{j}.txt").read_text() == f"dir {i} file {j}\n"
            assert not [p.name for p in parent.iterdir() if p.name.startswith(".pivot_")]
            for path in hashes:
                cache.remove_output(pathlib.Path(path))

    assert failures == []


async def _helper_gated_checkout(
    log: list[tuple[str, str]],
    started: Mapping[str, asyncio.Event],
    gates: Mapping[str, asyncio.Event],
    files: Mapping[str, _checkout_restore.Expected],
    cache_dir: pathlib.Path,
    checkout_modes: list[cache.CheckoutMode],
    behavior: _checkout_restore.CheckoutBehavior,
    callback: Callable[[int, int, str], None] | None = None,
    state_dir: pathlib.Path | None = None,
    hash_state_dirs: Mapping[str, pathlib.Path] | None = None,
    *,
    targets: Mapping[str, ownership.ForcedRestore],
    batch: state.FileHashBatch | None = None,
) -> list[_checkout_restore.RestoreOutcome]:
    """``_checkout_restore._checkout_files_async`` for a group of one target, named by its key:
    it logs the group's start, sets the target's ``started`` event, waits for its ``gates``
    event, then logs the group's end."""
    (name,) = files
    log.append(("start", name))
    started[name].set()
    await gates[name].wait()
    log.append(("end", name))
    return [_checkout_restore.RestoreOutcome("restored", name, restored_files=1)]


async def _helper_until(
    event: asyncio.Event, restoring: asyncio.Task[list[_checkout_restore.RestoreOutcome]]
) -> None:
    """Wait until ``event`` is set or ``restoring`` has ended, so a restore that raises before a
    group starts fails the test with its error instead of leaving it waiting."""
    waiting = asyncio.create_task(event.wait())
    await asyncio.wait([waiting, restoring], return_when=asyncio.FIRST_COMPLETED)
    waiting.cancel()


@pytest.mark.parametrize(
    ("in_order", "expected"),
    [
        pytest.param(
            True,
            [("start", "tracked"), ("end", "tracked"), ("start", "outputs"), ("end", "outputs")],
            id="in-order",
        ),
        pytest.param(
            False,
            [("start", "tracked"), ("start", "outputs"), ("end", "tracked"), ("end", "outputs")],
            id="at-once",
        ),
    ],
)
async def test_restore_groups_runs_the_groups_in_turn_only_when_asked(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    in_order: bool,
    expected: list[tuple[str, str]],
) -> None:
    """With ``in_order`` the second group's checkout starts only after the first group's ends;
    without it both start before either ends. Each group's checkout waits on a gate the test
    opens once that group has started, the first group's first, so neither order can leave the
    test waiting. Either way the outcomes come back in group order."""
    log = list[tuple[str, str]]()
    names = ["tracked", "outputs"]
    started = {name: asyncio.Event() for name in names}
    gates = {name: asyncio.Event() for name in names}
    monkeypatch.setattr(
        _checkout_restore,
        "_checkout_files_async",
        functools.partial(_helper_gated_checkout, log, started, gates),
    )
    groups = [
        _checkout_restore.RestoreGroup(
            {name: _checkout_restore.Expected(FileHash(hash="0" * 16, isexec=False))}, {}, None
        )
        for name in names
    ]
    restoring = asyncio.create_task(
        _checkout_restore.restore_groups(
            groups,
            {},
            tmp_path / "cache",
            [cache.CheckoutMode.COPY],
            _checkout_restore.CheckoutBehavior.ERROR,
            callback=None,
            state_dir=None,
            batch=None,
            in_order=in_order,
        )
    )

    await _helper_until(started["tracked"], restoring)
    gates["tracked"].set()
    await _helper_until(started["outputs"], restoring)
    gates["outputs"].set()
    outcomes = await restoring

    assert log == expected
    assert [outcome.name for outcome in outcomes] == names, "outcomes come back in group order"
