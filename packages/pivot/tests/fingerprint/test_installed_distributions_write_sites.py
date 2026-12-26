"""A run write made at its real write site, at or below the project root, reaches the
installed-distribution reads it changes: the next read of the run gives what a fresh read after
`reset` gives, and so does a prediction of the same write, asked after the first read kept the
disk's answers. The write sites: a tracked restore (`tracked_restore.restore_tracked`), a declared
output restored as a run cache hit restores it (`stage_files.restore_outputs_to_hashes`), and a
directory output removed by renaming it aside (`cache.remove_output_checked`); each below a path
entry or a link target that is missing, at the target under the root of a link outside it, or in
the entry itself. The agreement of a prediction's restores and removals with the disk is in
`test_installed_distributions_view.py`, and how long the answers are kept in
`test_installed_distributions_memo.py`. Every test lays out its distributions by hand and starts
no process."""

import functools
import os
import pathlib
import sys
from collections.abc import Callable

import pytest
from tests import dist_reads, helpers

from pivot import config, fingerprint, installed_distributions, types
from pivot.executor import tracked_restore
from pivot.storage import cache, disk, listing, lock, stage_files, store, track, workspace

# No key, and the key of the local install `foo` (`dist_reads.local`).
_NO_KEY = installed_distributions.DistributionKeys({}, [])
_FOO_KEY = installed_distributions.DistributionKeys(
    {"dist:foo": dist_reads.key({"foo.py": b"VALUE = 1\n"})}, []
)


# What `_helper_saved` keeps of each path it saves to the cache: its record, a directory's
# listing, and a file's size.
type _Saved = dict[str, tuple[types.HashInfo, listing.DirListing | None, int]]


def _helper_saved(scratch: pathlib.Path, names: list[str], cache_dir: pathlib.Path) -> _Saved:
    """Each of `names`, a path in `scratch`, saved to the cache as a copy, by its name."""
    hashed = dict[str, listing.HashedDirectory]()
    saved: _Saved = {}
    for name in names:
        size = (scratch / name).stat().st_size
        record = cache.save_to_cache(
            scratch / name, cache_dir, checkout_mode=config.CheckoutMode.COPY, hashed_dirs=hashed
        )
        members = hashed[record["hash"]]["listing"] if record["hash"] in hashed else None
        saved[name] = (record, members, size)
    return saved


def _helper_tracked(name: str, record: types.HashInfo, size: int) -> track.PvtData:
    """The `.pvt` record of the tracked path `name`, saved as `record`."""
    if "nfiles" in record:
        return {
            "path": name,
            "hash": record["hash"],
            "size": record["size"],
            "nfiles": record["nfiles"],
        }
    return {"path": name, "hash": record["hash"], "size": size, "isexec": bool(record["isexec"])}


def _helper_foresee_tracked(
    root: pathlib.Path, under: pathlib.Path, saved: _Saved
) -> lock.ForeseenStores:
    """A prediction's stores holding the restore of each tracked path of `saved` in `under`, as
    the run's plan foresees it (`tracked_restore.check_tracked`), with the checkout modes the
    project's configuration orders."""
    state_dir = root / ".pivot"
    stores = lock.ForeseenStores(
        cache.Published(state_dir / "cache" / "files"), workspace.Foreseen.empty()
    )
    foreseen = cache.ForeseenRestores({}, stores.view, state_dir)
    for name, (record, _members, size) in saved.items():
        check = tracked_restore.check_tracked(
            under / name,
            _helper_tracked(name, record, size),
            state_dir / "cache",
            config.get_checkout_mode_order(),
            foreseen=foreseen,
            published=stores.published,
            project_root=root,
            tolerate_failed=False,
        )
        assert check.outcome is tracked_restore.Outcome.RESTORED, check
    return stores


def _helper_restore_tracked(root: pathlib.Path, under: pathlib.Path, saved: _Saved) -> None:
    """The run's restore of each tracked path of `saved` in `under`
    (`tracked_restore.restore_tracked`, which notes each path it restores)."""
    state_dir = root / ".pivot"
    for name, (record, _members, size) in saved.items():
        outcome = tracked_restore.restore_tracked(
            under / name,
            _helper_tracked(name, record, size),
            state_dir / "cache" / "files",
            root,
            state_dir,
            [],
            tolerate_missing=False,
        )
        assert outcome is tracked_restore.Outcome.RESTORED, outcome


def _helper_editable_site(site: pathlib.Path, checkout: pathlib.Path) -> pathlib.Path:
    """Install `editable` 0.1 into `site` with its module `editable.py` a link to the file
    `checkout` (made here), as flit's `install --symlink` links it, and an editable install's
    `direct_url.json`. Returns the module's path in `site`."""
    metadata = dist_reads.local(site, "editable")
    (metadata / "direct_url.json").write_bytes(dist_reads.EDITABLE_URL)
    checkout.parent.mkdir(parents=True, exist_ok=True)
    (site / "editable.py").rename(checkout)
    (site / "editable.py").symlink_to(checkout)
    return site / "editable.py"


def _helper_foresee_removal(
    stores: lock.ForeseenStores,
    path: pathlib.Path,
    before_remove: Callable[[pathlib.Path], None],
    state_dir: pathlib.Path,
) -> OSError | None:
    """The prediction of `cache.remove_output_checked(path, before_remove, state_dir)`
    (`cache.remove_output_problem`), each entry it deletes joining the prediction's view, as
    `store.WorkspaceStore.remove_outputs_problem` joins them."""
    removed = list[pathlib.Path]()
    try:
        return cache.remove_output_problem(
            path,
            before_remove,
            cache.ForeseenRestores({}, stores.view, state_dir),
            removed,
            state_dir=state_dir,
        )
    finally:
        stores.view.remove(removed)


def _helper_through_one_write(
    answer: Callable[..., object],
    foresee: Callable[[], lock.ForeseenStores],
    write: Callable[[], object],
) -> list[object]:
    """What `answer(foresee=...)` gives through one write at its real site: on the disk before
    it, which keeps the disk's answers; through a prediction of it (`foresee()`, made after that
    first answer); on the disk once the run made it (`write()`); and in a fresh read after
    `reset`."""
    before = answer(foresee=None)
    predicted = answer(foresee=foresee())
    write()
    ran = answer(foresee=None)
    installed_distributions.reset()
    return [before, predicted, ran, answer(foresee=None)]


def _helper_library_files(*files: str, foresee: lock.ForeseenStores | None) -> list[bool]:
    """`fingerprint.is_library_file` of each of `files`, through `foresee` in a stage's scope."""
    if foresee is None:
        return [fingerprint.is_library_file(file) for file in files]
    with fingerprint.stage_fingerprint_scope("p/predicted", foresee):
        return [fingerprint.is_library_file(file) for file in files]


def test_a_tracked_restore_below_a_missing_path_entry_keys_alike_in_the_run_and_a_prediction(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`vendor/site`, the worker path's entry under the root, is missing at the first read, so
    the scan finds no install there. The run's restores of the tracked `foo-0.1.dist-info` and
    `foo.py` below it (`tracked_restore.restore_tracked`, which notes each path it restores, not
    the directories it makes above it) key `foo` at the next read; so does a prediction of the
    same restores (`tracked_restore.check_tracked`) asked after that first read kept the disk's
    answers, and so does a fresh read after `reset`."""
    root = dist_reads.project_at(tmp_path, monkeypatch)
    site = root / "vendor" / "site"
    scratch = tmp_path / "scratch"
    dist_reads.local(scratch, "foo")
    saved = _helper_saved(
        scratch, ["foo-0.1.dist-info", "foo.py"], root / ".pivot" / "cache" / "files"
    )
    keys = functools.partial(
        installed_distributions.distribution_keys,
        {"foo": dist_reads.module(site / "foo.py")},
        [str(site)],
        (),
    )

    assert _helper_through_one_write(
        keys,
        functools.partial(_helper_foresee_tracked, root, site, saved),
        functools.partial(_helper_restore_tracked, root, site, saved),
    ) == [_NO_KEY, _FOO_KEY, _FOO_KEY, _FOO_KEY]


def test_a_declared_output_restored_below_a_missing_path_entry_keys_alike_in_the_run_and_a_prediction(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`data/vendor`, the worker path's entry, is missing at the first read. The stage `vendor`'s
    declared directory output `data/vendor/foo-0.1.dist-info`, restored from the cache as a run
    cache hit restores it (`stage_files.restore_outputs_to_hashes`, which notes the output's own
    path, not the directories the restore makes above it), keys `foo`, whose RECORD lists a
    `foo.py` nothing restores, at the next read; so does the same call's prediction, asked after
    the first read kept the disk's answers, and so does a fresh read after `reset`."""
    root = dist_reads.project_at(tmp_path, monkeypatch)
    state_dir = root / ".pivot"
    cache_dir = state_dir / "cache" / "files"
    site = root / "data" / "vendor"
    scratch = tmp_path / "scratch"
    dist_reads.local(scratch, "foo")
    record, _members, _size = _helper_saved(scratch, ["foo-0.1.dist-info"], cache_dir)[
        "foo-0.1.dist-info"
    ]
    ref = helpers.artifact_ref("vendor", "foo-0.1.dist-info", tag=types.ArtifactTag.DIRECTORY)
    outputs = store.WorkspaceStore(
        root, "p", {}, cache_dir=cache_dir, checkout_modes=[config.CheckoutMode.COPY]
    )
    assert outputs.resolve_display_path(ref) == site / "foo-0.1.dist-info"
    restore = functools.partial(
        stage_files.restore_outputs_to_hashes,
        outputs,
        [ref],
        {ref.identity: record},
        None,
        state_dir=state_dir,
    )
    keys = functools.partial(
        installed_distributions.distribution_keys,
        {"foo": dist_reads.module(site / "foo.py")},
        [str(site)],
        (),
    )
    stores = lock.ForeseenStores(cache.Published(cache_dir), workspace.Foreseen.empty())
    restored = list[bool]()

    def foresee() -> lock.ForeseenStores:
        restore(
            restore=False,
            published=stores.published,
            through=cache.ForeseenRestores({}, stores.view, state_dir),
        )
        return stores

    seen = _helper_through_one_write(
        keys,
        foresee,
        lambda: restored.append(restore(published=cache.Published(cache_dir), through=disk.DISK)),
    )

    keyed = installed_distributions.DistributionKeys(
        {"dist:foo": dist_reads.key({"foo.py": None})}, []
    )
    assert restored == [True], "the cache must restore the output"
    assert seen == [_NO_KEY, keyed, keyed, keyed]


def test_a_directory_removed_by_renaming_it_aside_drops_the_key_in_the_run_and_a_prediction(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`data/vendor`, the worker path's entry, holds the install `foo` as a copy or hard-link
    checkout leaves a stage's directory output. Its removal renames it aside and clears it
    there (`cache.remove_output_checked`), noted under its own path: the next read in the run
    gives no key, as does the removal's prediction (`_helper_foresee_removal`), asked after the
    first read kept the disk's answers, and a fresh read after `reset`."""
    root = dist_reads.project_at(tmp_path, monkeypatch)
    state_dir = root / ".pivot"
    state_dir.mkdir()
    site = root / "data" / "vendor"
    dist_reads.local(site, "foo")
    keys = functools.partial(
        installed_distributions.distribution_keys,
        {"foo": dist_reads.module(site / "foo.py")},
        [str(site)],
        (),
    )
    stores, _objects = dist_reads.stores(tmp_path)
    checked = list[pathlib.Path]()
    problems = list[OSError | None]()

    def foresee() -> lock.ForeseenStores:
        problems.append(_helper_foresee_removal(stores, site, checked.append, state_dir))
        return stores

    seen = _helper_through_one_write(
        keys,
        foresee,
        functools.partial(cache.remove_output_checked, site, checked.append, state_dir),
    )

    assert problems == [None], problems
    assert len(checked) == 2 and checked[1] != site, "the run must remove it under another name"
    assert not site.exists()
    assert seen == [_FOO_KEY, _NO_KEY, _NO_KEY, _NO_KEY]


def test_a_tracked_restore_at_an_outside_link_s_target_keys_alike_in_the_run_and_a_prediction(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`site-packages/foo-0.1.dist-info`, outside the root, is a link to
    `meta/foo-0.1.dist-info` under it, which lacks its `direct_url.json`, so `foo` reads as an
    index install, with no key. The run's restore of that tracked file at the link's target
    under the root (`tracked_restore.restore_tracked`) makes it a local install, keyed at the
    next read, though no path outside the root changed; so does the restore's prediction, asked
    after the first read kept the disk's answers, and so does a fresh read after `reset`."""
    root = dist_reads.project_at(tmp_path, monkeypatch)
    site = tmp_path / "outside" / "site-packages"
    metadata = dist_reads.local(site, "foo")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    (metadata / "direct_url.json").rename(scratch / "direct_url.json")
    saved = _helper_saved(scratch, ["direct_url.json"], root / ".pivot" / "cache" / "files")
    target = root / "meta" / metadata.name
    target.parent.mkdir()
    metadata.rename(target)
    metadata.symlink_to(target, target_is_directory=True)
    keys = functools.partial(
        installed_distributions.distribution_keys,
        {"foo": dist_reads.module(site / "foo.py")},
        [str(site)],
        (),
    )

    assert _helper_through_one_write(
        keys,
        functools.partial(_helper_foresee_tracked, root, target, saved),
        functools.partial(_helper_restore_tracked, root, target, saved),
    ) == [_NO_KEY, _FOO_KEY, _FOO_KEY, _FOO_KEY]


def test_a_restore_at_an_outside_direct_url_link_s_target_keys_alike_in_the_run_and_a_prediction(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`site-packages/foo-0.1.dist-info`, outside the root, is a directory there, but its
    `direct_url.json` is a link to `meta/direct_url.json` under the root, which is missing, so
    `foo` reads as an index install, with no key. The run's restore of that tracked file at the
    link's target (`tracked_restore.restore_tracked`) makes it a local install, keyed at the next
    read, though no path outside the root changed: on the disk the read of the file resolves the
    link its own name is, so it lies under the root. So does the restore's prediction, asked
    after the first read kept the disk's answers, and so does a fresh read after `reset`."""
    root = dist_reads.project_at(tmp_path, monkeypatch)
    site = tmp_path / "outside" / "site-packages"
    metadata = dist_reads.local(site, "foo")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    (metadata / "direct_url.json").rename(scratch / "direct_url.json")
    saved = _helper_saved(scratch, ["direct_url.json"], root / ".pivot" / "cache" / "files")
    (metadata / "direct_url.json").symlink_to(root / "meta" / "direct_url.json")
    keys = functools.partial(
        installed_distributions.distribution_keys,
        {"foo": dist_reads.module(site / "foo.py")},
        [str(site)],
        (),
    )

    assert _helper_through_one_write(
        keys,
        functools.partial(_helper_foresee_tracked, root, root / "meta", saved),
        functools.partial(_helper_restore_tracked, root, root / "meta", saved),
    ) == [_NO_KEY, _FOO_KEY, _FOO_KEY, _FOO_KEY]


def test_a_tracked_restore_below_a_missing_link_target_keys_alike_in_the_run_and_a_prediction(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`site-packages/foo-0.1.dist-info`, outside the root, is a link to
    `meta/foo-0.1.dist-info` under it, which is missing, so the scan finds no directory there
    and no install. The run's restores of the tracked files of that directory
    (`tracked_restore.restore_tracked`, which notes each file, not the directories it makes
    above them) leave the listing of `site-packages` as it was, yet key `foo` at the next read;
    so does the restores' prediction, asked after the first read kept the disk's answers, and so
    does a fresh read after `reset`."""
    root = dist_reads.project_at(tmp_path, monkeypatch)
    site = tmp_path / "outside" / "site-packages"
    metadata = dist_reads.local(site, "foo")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    metadata.rename(scratch / metadata.name)
    names = sorted(f"{metadata.name}/{file.name}" for file in (scratch / metadata.name).iterdir())
    saved = _helper_saved(scratch, names, root / ".pivot" / "cache" / "files")
    metadata.symlink_to(root / "meta" / metadata.name, target_is_directory=True)
    keys = functools.partial(
        installed_distributions.distribution_keys,
        {"foo": dist_reads.module(site / "foo.py")},
        [str(site)],
        (),
    )

    assert _helper_through_one_write(
        keys,
        functools.partial(_helper_foresee_tracked, root, root / "meta", saved),
        functools.partial(_helper_restore_tracked, root, root / "meta", saved),
    ) == [_NO_KEY, _FOO_KEY, _FOO_KEY, _FOO_KEY]


def test_a_tracked_restore_at_an_outside_link_s_target_reclassifies_in_the_run_and_a_prediction(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`site-packages/editable.py`, outside the root, links to a checkout's file, and the
    install's `.dist-info`, a link to `meta/editable-0.1.dist-info` under the root, lacks its
    `direct_url.json`, so the install is no editable one and the file is library code. The run's
    restore of that tracked file at the link's target, an editable install's, makes the file
    user code at the next `is_library_file`, though the file's own path and every path outside
    the root are as they were: its answer read under the root, judged where the link leads, so
    it is no process-wide one. So does the restore's prediction, asked after the first answer,
    and a fresh answer after `reset`."""
    root = dist_reads.project_at(tmp_path, monkeypatch)
    site = tmp_path / "outside" / "site-packages"
    file = str(_helper_editable_site(site, tmp_path / "checkout" / "editable.py"))
    metadata = site / "editable-0.1.dist-info"
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    (metadata / "direct_url.json").rename(scratch / "direct_url.json")
    saved = _helper_saved(scratch, ["direct_url.json"], root / ".pivot" / "cache" / "files")
    target = root / "meta" / metadata.name
    target.parent.mkdir()
    metadata.rename(target)
    metadata.symlink_to(target, target_is_directory=True)
    monkeypatch.setattr(sys, "path", [str(site)])

    assert _helper_through_one_write(
        functools.partial(_helper_library_files, file),
        functools.partial(_helper_foresee_tracked, root, target, saved),
        functools.partial(_helper_restore_tracked, root, target, saved),
    ) == [[True], [False], [False], [False]]


def test_a_tracked_restore_below_a_missing_path_entry_reclassifies_in_the_run_and_a_prediction(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`vendor/site-packages`, the first worker path entry, under the root, is missing, so the
    file `editable.py` in it is library code by its path alone; the editable check of
    `other.py`, in a second entry outside the root and linked to a checkout's file, has scanned
    the path with the first entry missing. With symlink checkouts, the run's restores of the
    tracked files of an editable install below that entry, each a link into the cache once
    restored (`tracked_restore.restore_tracked`, which notes each path it restores, not the
    directories it makes above it), make `editable.py` user code at the next `is_library_file`:
    it resolves into the cache, and the editable install's RECORD in its site directory, which
    the scan now finds, lists it. So does the restores' prediction, asked after those first
    answers, and a fresh answer after `reset`; `other.py` stays library code."""
    root = dist_reads.project_at(tmp_path, monkeypatch)
    (root / ".pivot").mkdir()
    (root / ".pivot" / "config.yaml").write_text("cache:\n  checkout_mode: [symlink]\n")
    site = root / "vendor" / "site-packages"
    outside = tmp_path / "outside" / "site-packages"
    outside.mkdir(parents=True)
    other = outside / "other.py"
    (tmp_path / "checkout").mkdir()
    (tmp_path / "checkout" / "other.py").write_text("VALUE = 1\n")
    other.symlink_to(tmp_path / "checkout" / "other.py")
    scratch = tmp_path / "scratch"
    metadata = dist_reads.local(scratch, "editable")
    (metadata / "direct_url.json").write_bytes(dist_reads.EDITABLE_URL)
    names = [
        "editable.py",
        *(f"{metadata.name}/{name}" for name in ("METADATA", "RECORD", "direct_url.json")),
    ]
    saved = _helper_saved(scratch, names, root / ".pivot" / "cache" / "files")
    file = str(site / "editable.py")
    monkeypatch.setattr(sys, "path", [str(site), str(outside)])

    seen = _helper_through_one_write(
        functools.partial(_helper_library_files, str(other), file),
        functools.partial(_helper_foresee_tracked, root, site, saved),
        functools.partial(_helper_restore_tracked, root, site, saved),
    )

    assert os.path.islink(file), "a symlink checkout must restore the file as a link"
    assert seen == [[True, True], [True, False], [True, False], [True, False]]


def test_a_directory_removed_by_renaming_it_aside_reclassifies_in_the_run_and_a_prediction(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`data/vendor/site-packages`, the worker path's entry, holds an editable install whose
    RECORD lists `editable.py`, a link to a checkout's file: user code. The removal of
    `data/vendor`, which renames it aside and clears it there (`cache.remove_output_checked`),
    noted under its own path, makes the file library code at the next `is_library_file`, by its
    path alone; so does the removal's prediction (`_helper_foresee_removal`), asked after the
    first answer, and a fresh answer after `reset`."""
    root = dist_reads.project_at(tmp_path, monkeypatch)
    state_dir = root / ".pivot"
    state_dir.mkdir()
    output = root / "data" / "vendor"
    site = output / "site-packages"
    file = str(_helper_editable_site(site, root / "checkout" / "editable.py"))
    monkeypatch.setattr(sys, "path", [str(site)])
    stores, _objects = dist_reads.stores(tmp_path)
    problems = list[OSError | None]()

    def foresee() -> lock.ForeseenStores:
        problems.append(_helper_foresee_removal(stores, output, lambda _path: None, state_dir))
        return stores

    seen = _helper_through_one_write(
        functools.partial(_helper_library_files, file),
        foresee,
        functools.partial(cache.remove_output_checked, output, lambda _path: None, state_dir),
    )

    assert problems == [None], problems
    assert not output.exists()
    assert seen == [[False], [True], [True], [True]]
