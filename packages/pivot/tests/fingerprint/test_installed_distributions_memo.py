"""How long installed-distribution reads keep their answers (`installed_distribution_io.Stores`),
and what reading costs: a read at or below the project root is read again only once a run write
reaches a path it read; a read wholly outside the root is kept for the process until `reset`; a
read of the files outlives a change of the worker path, and an answer that depends on that path
does not. The agreement of a prediction with the run is in `test_installed_distributions_view.py`.
Every test lays out its distributions by hand and starts no process."""

import functools
import gc
import os
import pathlib
import sys
import types
import weakref
from collections.abc import Callable

import pytest
from tests import dist_reads, installed_dists

from pivot import api, fingerprint, installed_distribution_io, installed_distributions, project
from pivot.storage import cache, lock, run_writes, workspace

# How many linked library modules the lstat-count test classifies.
_MODULES = 40


def _helper_counted_lstats(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The path of each `os.lstat` this process makes from now on, in order."""
    counted = list[str]()
    real = os.lstat

    def counting(path: str | os.PathLike[str], *, dir_fd: int | None = None) -> os.stat_result:
        counted.append(os.fspath(path))
        return real(path, dir_fd=dir_fd)

    monkeypatch.setattr(os, "lstat", counting)
    return counted


def _helper_counting(
    counted: list[str], name: str, real: Callable[..., object], *args: object, **kwargs: object
) -> object:
    named = args[1] if name == "read_bytes" else args[0] if args else ""
    counted.append(f"{name} {named}")
    return real(*args, **kwargs)


def _helper_counted_reads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Each read of a path this process makes from now on, in order, as `<call> <path>`: the
    status, listing, link and open calls of `os`, and each file's bytes read through a view
    (`workspace.read_bytes`)."""
    counted = list[str]()
    for name in ("lstat", "stat", "scandir", "readlink", "open"):
        real = getattr(os, name)
        monkeypatch.setattr(os, name, functools.partial(_helper_counting, counted, name, real))
    monkeypatch.setattr(
        workspace,
        "read_bytes",
        functools.partial(_helper_counting, counted, "read_bytes", workspace.read_bytes),
    )
    return counted


def _helper_counted_project_lookups(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Each `.pivot` directory this process looks for from now on (`Path.is_dir`), in order."""
    counted = list[str]()
    real = pathlib.Path.is_dir

    def counting(path: pathlib.Path, *, follow_symlinks: bool = True) -> bool:
        if path.name == ".pivot":
            counted.append(str(path))
        return real(path, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(pathlib.Path, "is_dir", counting)
    return counted


def _helper_asked_of_the_venv(
    site: pathlib.Path,
) -> tuple[installed_distributions.DistributionKeys, bool, bool]:
    """What the run asks of the venv whose site directory is `site`, on the worker's path with
    pivot's own directories, as `fingerprint` asks: the keys of a stage that reaches `local`,
    whether an editable install's RECORD lists `linked.py`, and whether that file is library
    code."""
    pivot_dirs = fingerprint._pivot_dir_names()
    return (
        installed_distributions.distribution_keys(
            {"local": dist_reads.module(site / "local.py")}, [str(site)], pivot_dirs, foresee=None
        ),
        dist_reads.editable_lists(str(site / "linked.py"), [str(site)], pivot_dirs, foresee=None),
        fingerprint.is_library_file(str(site / "linked.py")),
    )


def test_disk_reads_at_the_root_are_read_again_after_a_run_write(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On the disk, a root install's key, through `distribution_keys` and the public
    `api.distribution_key_values`, takes the bytes a run write leaves in the same process."""
    root = dist_reads.project_at(tmp_path, monkeypatch) / "site-packages"
    dist_reads.local(root, "local")
    monkeypatch.setattr(sys, "path", [str(root)])
    keys = functools.partial(
        installed_distributions.distribution_keys,
        {"local": dist_reads.module(root / "local.py")},
        [str(root)],
        (),
        foresee=None,
    )

    before = (keys(), api.distribution_key_values("local"))
    (root / "local.py").write_bytes(b"VALUE = 2\n")
    run_writes.disk_written([root / "local.py"])
    after = (keys(), api.distribution_key_values("local"))

    first = dist_reads.key({"local.py": b"VALUE = 1\n"})
    second = dist_reads.key({"local.py": b"VALUE = 2\n"})
    assert [before, after] == [
        (installed_distributions.DistributionKeys({"dist:local": first}, []), [first]),
        (installed_distributions.DistributionKeys({"dist:local": second}, []), [second]),
    ]


def test_reads_outside_the_root_keep_their_process_wide_reuse(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An install outside the root is read once per process: a later prediction state and a run
    write keep the key of the first read until `reset`, which reads it again."""
    root = dist_reads.project_at(tmp_path, monkeypatch)
    site = tmp_path / "site-packages"
    dist_reads.local(site, "outside")
    stores, objects = dist_reads.stores(tmp_path)
    keys = functools.partial(
        installed_distributions.distribution_keys,
        {"outside": dist_reads.module(site / "outside.py")},
        [str(root), str(site)],
        (),
        foresee=stores,
    )

    before = keys()
    (site / "outside.py").write_bytes(b"VALUE = 2\n")
    dist_reads.restore(stores, objects, root / "unrelated.txt", b"changed\n")
    run_writes.disk_written([root / "unrelated.txt"])
    after = keys()
    installed_distributions.reset()
    after_reset = keys()

    first = installed_distributions.DistributionKeys(
        {"dist:outside": dist_reads.key({"outside.py": b"VALUE = 1\n"})}, []
    )
    second = installed_distributions.DistributionKeys(
        {"dist:outside": dist_reads.key({"outside.py": b"VALUE = 2\n"})}, []
    )
    assert [before, after, after_reset] == [first, first, second]


def test_classifying_linked_library_modules_costs_one_walk_per_link_and_no_metadata_walk(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`_MODULES` installs outside the project root, each module file a link into a cache as uv's
    symlink link mode leaves it, are each classified on the disk with one resolution of the
    link's directory and one of its target's directory, and the metadata the editable check scans
    is read with no resolution of its own: a walk of every path a component at a time through
    another reader, or a resolution of each metadata file, costs several times as many lstats."""
    dist_reads.project_at(tmp_path, monkeypatch)
    site = tmp_path.resolve() / "venv" / "site-packages"
    cache_dir = tmp_path.resolve() / "cache"
    names = [f"countlib{index}" for index in range(_MODULES)]
    for name in names:
        installed_dists.index_install_by_hand(
            site, name, {f"{name}.py": "VALUE = 1\n"}, cache=cache_dir
        )
    monkeypatch.setattr(sys, "path", [str(site)])
    lstats = _helper_counted_lstats(monkeypatch)
    found = [fingerprint.is_library_file(str(site / f"{name}.py")) for name in names]

    per_module = (len(site.parts) - 1) + (len((cache_dir / names[0]).parts) - 1)
    assert found == [True] * _MODULES, found
    assert len(lstats) <= _MODULES * (per_module + 2) + 2 * len(site.parts), len(lstats)


def test_an_unrelated_write_reads_nothing_again_with_the_venv_inside_the_root(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the venv inside the project root, as uv makes `.venv`, a stage's keys, the editable
    check of a linked module and that module's classification read the venv once: after a write
    of the run outside it (a stage's output), asked again, they read nothing and answer alike."""
    root = dist_reads.project_at(tmp_path, monkeypatch)
    site = dist_reads.venv_site(root)
    dist_reads.local(site, "local")
    for name in ("first", "second", "third"):
        installed_dists.index_install_by_hand(site, name, {f"{name}.py": "VALUE = 1\n"}, cache=None)
    (root / "checkout.py").write_text("VALUE = 1\n")
    (site / "linked.py").symlink_to(root / "checkout.py")
    output = root / "data" / "out.txt"
    output.parent.mkdir()
    monkeypatch.setattr(sys, "path", [str(site)])

    before = _helper_asked_of_the_venv(site)
    output.write_text("out\n")
    run_writes.disk_written([output])
    reads = _helper_counted_reads(monkeypatch)
    after = _helper_asked_of_the_venv(site)

    keyed = installed_distributions.DistributionKeys(
        {"dist:local": dist_reads.key({"local.py": b"VALUE = 1\n"})}, []
    )
    assert before == (keyed, False, True), before
    assert reads == [], reads
    assert after == before


def test_an_answer_older_than_the_log_of_the_run_s_writes_is_read_again(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An answer read in the venv inside the root is kept across a write of the run that reaches
    none of its paths. Past the most batches the log of the run's writes keeps, it can no longer
    be checked against them, so the next call reads it again: here the module's bytes changed
    with no note, then a stage wrote its output outside the venv once more than the log keeps."""
    root = dist_reads.project_at(tmp_path, monkeypatch)
    site = dist_reads.venv_site(root)
    dist_reads.local(site, "local")
    output = root / "data" / "out.txt"
    output.parent.mkdir()
    output.write_text("out\n")
    keys = functools.partial(
        installed_distributions.distribution_keys,
        {"local": dist_reads.module(site / "local.py")},
        [str(site)],
        (),
        foresee=None,
    )

    before = keys()
    (site / "local.py").write_bytes(b"VALUE = 2\n")
    run_writes.disk_written([output])
    within = keys()
    for _ in range(run_writes._LOG_BATCHES + 1):
        run_writes.disk_written([output])
    past = keys()

    first, second = (
        installed_distributions.DistributionKeys(
            {"dist:local": dist_reads.key({"local.py": data})}, []
        )
        for data in (b"VALUE = 1\n", b"VALUE = 2\n")
    )
    assert [before, within, past] == [first, first, second]


def test_an_answer_older_than_the_paths_the_log_keeps_is_read_again(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The log of the run's writes keeps at most `_LOG_PATHS` paths: an answer read in the venv
    inside the root is kept across a batch of that many paths outside the venv, which the log
    holds whole, and read again after a batch of one path more, which the log drops with every
    batch before it: here the module's bytes changed with no note before both batches."""
    root = dist_reads.project_at(tmp_path, monkeypatch)
    site = dist_reads.venv_site(root)
    dist_reads.local(site, "local")
    output = root / "data" / "out.txt"
    output.parent.mkdir()
    output.write_text("out\n")
    keys = functools.partial(
        installed_distributions.distribution_keys,
        {"local": dist_reads.module(site / "local.py")},
        [str(site)],
        (),
        foresee=None,
    )

    before = keys()
    (site / "local.py").write_bytes(b"VALUE = 2\n")
    run_writes.disk_written([output] * run_writes._LOG_PATHS)
    within = keys()
    run_writes.disk_written([output] * (run_writes._LOG_PATHS + 1))
    past = keys()

    first, second = (
        installed_distributions.DistributionKeys(
            {"dist:local": dist_reads.key({"local.py": data})}, []
        )
        for data in (b"VALUE = 1\n", b"VALUE = 2\n")
    )
    assert [before, within, past] == [first, first, second]


def test_a_run_write_with_no_paths_reads_every_root_answer_again(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A batch of the run's writes noted without its paths (`run_writes.disk_written()`) may
    have written anywhere, so the next call reads an answer kept in the venv inside the root
    again, where a batch that names a path elsewhere keeps it: here the module's bytes changed
    with no note before both batches."""
    root = dist_reads.project_at(tmp_path, monkeypatch)
    site = dist_reads.venv_site(root)
    dist_reads.local(site, "local")
    output = root / "data" / "out.txt"
    output.parent.mkdir()
    output.write_text("out\n")
    keys = functools.partial(
        installed_distributions.distribution_keys,
        {"local": dist_reads.module(site / "local.py")},
        [str(site)],
        (),
        foresee=None,
    )

    before = keys()
    (site / "local.py").write_bytes(b"VALUE = 2\n")
    run_writes.disk_written([output])
    named = keys()
    run_writes.disk_written()
    unnamed = keys()

    first, second = (
        installed_distributions.DistributionKeys(
            {"dist:local": dist_reads.key({"local.py": data})}, []
        )
        for data in (b"VALUE = 1\n", b"VALUE = 2\n")
    )
    assert [before, named, unnamed] == [first, first, second]


def test_a_run_write_in_a_linked_metadata_directory_reads_the_install_form_again(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A root install whose `.dist-info` directory is a link to a directory elsewhere under the
    root: its `direct_url.json` is read where the link leads, so a run write there, noted at its
    real path, makes the install editable at the next call, with no key, as a fresh read does."""
    root = dist_reads.project_at(tmp_path, monkeypatch)
    site = root / "site-packages"
    metadata = dist_reads.local(site, "local")
    real = root / "meta" / metadata.name
    real.parent.mkdir()
    metadata.rename(real)
    metadata.symlink_to(real, target_is_directory=True)
    keys = functools.partial(
        installed_distributions.distribution_keys,
        {"local": dist_reads.module(site / "local.py")},
        [str(site)],
        (),
        foresee=None,
    )

    before = keys()
    (real / "direct_url.json").write_bytes(dist_reads.EDITABLE_URL)
    run_writes.disk_written([real / "direct_url.json"])
    after = keys()
    installed_distributions.reset()
    fresh = keys()

    keyed = installed_distributions.DistributionKeys(
        {"dist:local": dist_reads.key({"local.py": b"VALUE = 1\n"})}, []
    )
    unkeyed = installed_distributions.DistributionKeys({}, [])
    assert [before, after, fresh] == [keyed, unkeyed, unkeyed]


def test_a_run_write_at_the_target_of_a_linked_metadata_file_reads_the_install_form_again(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A root install whose `direct_url.json` is a link to a file elsewhere under the root: the
    file is read where the link leads, so a run write at that target, noted at its own path,
    makes the install editable at the next call, with no key, as a fresh read does."""
    root = dist_reads.project_at(tmp_path, monkeypatch)
    site = root / "site-packages"
    linked = dist_reads.local(site, "local") / "direct_url.json"
    target = root / "meta" / "direct_url.json"
    target.parent.mkdir()
    linked.rename(target)
    linked.symlink_to(target)
    keys = functools.partial(
        installed_distributions.distribution_keys,
        {"local": dist_reads.module(site / "local.py")},
        [str(site)],
        (),
        foresee=None,
    )

    before = keys()
    target.write_bytes(dist_reads.EDITABLE_URL)
    run_writes.disk_written([target])
    after = keys()
    installed_distributions.reset()
    fresh = keys()

    keyed = installed_distributions.DistributionKeys(
        {"dist:local": dist_reads.key({"local.py": b"VALUE = 1\n"})}, []
    )
    unkeyed = installed_distributions.DistributionKeys({}, [])
    assert [before, after, fresh] == [keyed, unkeyed, unkeyed]


def test_file_reads_outlive_a_change_of_the_worker_path(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A read of the files answers by them alone, so a call on another worker path (discovery
    puts the project root first on `sys.path`, a worker does not) reads no file again, of the
    venv inside the root or of an install outside it, and gives the same keys; `reset` reads
    them again."""
    root = dist_reads.project_at(tmp_path, monkeypatch)
    site = dist_reads.venv_site(root)
    dist_reads.local(site, "local")
    outside = tmp_path / "outside" / "site-packages"
    outside.mkdir(parents=True)
    dist_reads.local(outside, "other")
    modules = {
        "local": dist_reads.module(site / "local.py"),
        "other": dist_reads.module(outside / "other.py"),
    }

    first = installed_distributions.distribution_keys(
        modules, [str(site), str(outside)], (), foresee=None
    )
    counted = _helper_counted_reads(monkeypatch)
    second = installed_distributions.distribution_keys(
        modules, [str(root), str(site), str(outside)], (), foresee=None
    )
    kept = list(counted)
    installed_distributions.reset()
    third = installed_distributions.distribution_keys(
        modules, [str(root), str(site), str(outside)], (), foresee=None
    )

    expected = installed_distributions.DistributionKeys(
        {
            "dist:local": dist_reads.key({"local.py": b"VALUE = 1\n"}),
            "dist:other": dist_reads.key({"other.py": b"VALUE = 1\n"}),
        },
        [],
    )
    assert [first, second, third] == [expected, expected, expected]
    assert [read for read in kept if str(site) in read or str(outside) in read] == []
    again = counted[len(kept) :]
    assert any(str(site) in read for read in again), again
    assert any(str(outside) in read for read in again), again


def test_another_worker_path_inside_the_root_finds_its_own_installs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What a worker path holds is worked out again for another path, though the reads at or
    below the root are kept: `alpha`, keyed on a path that holds its site directory, gives no key
    on one that holds only another site directory under the root."""
    root = dist_reads.project_at(tmp_path, monkeypatch)
    first_site, second_site = root / "first" / "site-packages", root / "second" / "site-packages"
    for site, name in ((first_site, "alpha"), (second_site, "beta")):
        site.mkdir(parents=True)
        dist_reads.local(site, name)
    keys = functools.partial(
        installed_distributions.distribution_keys,
        {"alpha": dist_reads.module(first_site / "alpha.py")},
        pivot_dirs=(),
        foresee=None,
    )

    both = keys([str(first_site), str(second_site)])
    second_only = keys([str(second_site)])

    assert [both, second_only] == [
        installed_distributions.DistributionKeys(
            {"dist:alpha": dist_reads.key({"alpha.py": b"VALUE = 1\n"})}, []
        ),
        installed_distributions.DistributionKeys({}, []),
    ]


def test_a_file_outside_the_root_is_judged_again_on_another_worker_path_from_its_directories_kept(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`site-packages/flitlib.py`, outside the root, links to a checkout's file, as flit's
    `install --symlink` links it, with an editable install's RECORD that lists it. On a worker
    path that holds that `site-packages`, the RECORD makes it user code; on one that does not,
    it is library code. Its answer reads nothing at or below the root, and is kept for the
    process, but for one worker path: asked again on the other path, it is worked out again,
    its chain of links read again as part of it (one `lstat` of the file, one of its link's
    target) from the real path of each directory kept from the first path, which no worker path
    changes."""
    dist_reads.project_at(tmp_path, monkeypatch)
    site = tmp_path / "outside" / "site-packages"
    site.mkdir(parents=True)
    metadata = dist_reads.local(site, "flitlib")
    (metadata / "direct_url.json").write_bytes(dist_reads.EDITABLE_URL)
    checkout = tmp_path / "checkout" / "flitlib.py"
    checkout.parent.mkdir()
    (site / "flitlib.py").rename(checkout)
    (site / "flitlib.py").symlink_to(checkout)
    file = str(site / "flitlib.py")

    monkeypatch.setattr(sys, "path", [str(site)])
    held = [fingerprint.is_library_file(file), fingerprint.is_library_file(file)]
    monkeypatch.setattr(sys, "path", [str(tmp_path / "other")])
    lstats = _helper_counted_lstats(monkeypatch)
    other = fingerprint.is_library_file(file)

    assert [*held, other] == [False, False, True]
    assert [path for path in lstats if path.endswith("flitlib.py")] == [
        os.path.join(os.path.realpath(site), "flitlib.py"),
        os.path.join(os.path.realpath(checkout.parent), "flitlib.py"),
    ]


def test_a_relative_worker_path_entry_follows_the_working_directory(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A relative entry of the worker path names a directory under the working directory, as a
    new worker inherits it, so the same path in another working directory holds other installs:
    `alpha`, keyed from the directory whose `site-packages` holds it, gives no key from one whose
    `site-packages` holds only `beta`."""
    dist_reads.project_at(tmp_path, monkeypatch)
    first, second = tmp_path / "first", tmp_path / "second"
    for directory, name in ((first, "alpha"), (second, "beta")):
        (directory / "site-packages").mkdir(parents=True)
        dist_reads.local(directory / "site-packages", name)
    keys = functools.partial(
        installed_distributions.distribution_keys,
        {"alpha": dist_reads.module(first / "site-packages" / "alpha.py")},
        ["site-packages"],
        (),
        foresee=None,
    )

    monkeypatch.chdir(first)
    from_first = keys()
    monkeypatch.chdir(second)
    from_second = keys()

    assert [from_first, from_second] == [
        installed_distributions.DistributionKeys(
            {"dist:alpha": dist_reads.key({"alpha.py": b"VALUE = 1\n"})}, []
        ),
        installed_distributions.DistributionKeys({}, []),
    ]


def test_a_scan_of_the_venv_inside_the_root_resolves_no_metadata_directory_it_lists(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A venv inside the root holds hundreds of `.dist-info` directories, as uv's `.venv` does:
    each its listing gives as a directory is no link, so none takes an `lstat`, and a file read
    in one takes the one `lstat` that tells whether it is a link: of the 20 index installs, each
    `direct_url.json` and METADATA once."""
    root = dist_reads.project_at(tmp_path, monkeypatch)
    site = dist_reads.venv_site(root)
    for index in range(20):
        installed_dists.index_install_by_hand(
            site, f"idx{index}", {f"idx{index}.py": "VALUE = 1\n"}, cache=None
        )
    dist_reads.local(site, "local")
    lstats = _helper_counted_lstats(monkeypatch)

    found = installed_distributions.distribution_keys(
        {"local": dist_reads.module(site / "local.py")}, [str(site)], (), foresee=None
    )

    assert found == installed_distributions.DistributionKeys(
        {"dist:local": dist_reads.key({"local.py": b"VALUE = 1\n"})}, []
    )
    files = sorted(
        str(site / f"idx{index}-0.1.dist-info" / name)
        for index in range(20)
        for name in ("METADATA", "direct_url.json")
    )
    assert [path for path in lstats if path.endswith(".dist-info")] == []
    assert sorted(path for path in lstats if "/idx" in path) == files


def test_with_no_project_the_root_is_looked_for_once_per_working_directory(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no `.pivot` above the working directory, a library caller's reads of the installed
    distributions look for a project once: the next call looks in no directory again."""
    work = tmp_path.resolve() / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    project.forget_root()
    site = tmp_path / "site-packages"
    dist_reads.local(site, "local")
    keys = functools.partial(
        installed_distributions.distribution_keys,
        {"local": dist_reads.module(site / "local.py")},
        [str(site)],
        (),
        foresee=None,
    )

    first = keys()
    looked = _helper_counted_project_lookups(monkeypatch)
    second = keys()

    assert not any((parent / ".pivot").exists() for parent in (work, *work.parents)), (
        "no directory above the working directory may hold a project"
    )
    assert first == second, [first, second]
    assert looked == [], looked


def test_one_prediction_state_scans_the_path_once_for_the_editable_check_and_the_origins(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In one prediction state, `needs_origins` with the project's keyed names, after the editable
    check (`installed_distributions.editable_record_lists`), reads nothing that check read: one
    scan of the path serves both."""
    root = dist_reads.project_at(tmp_path, monkeypatch)
    site = root / "site-packages"
    (dist_reads.local(site, "editable") / "direct_url.json").write_bytes(dist_reads.EDITABLE_URL)
    dist_reads.local(site, "local")
    stores, _objects = dist_reads.stores(tmp_path)

    counted = _helper_counted_reads(monkeypatch)
    listed = dist_reads.editable_lists(str(site / "editable.py"), [str(site)], (), foresee=stores)
    checked = len(counted)
    origins = installed_distributions.needs_origins(
        [str(site)], (), foresee=stores, keyed_index_distributions=frozenset({"other"})
    )
    again = sorted(set(counted[checked:]) & set(counted[:checked]))

    assert (listed, origins) == (True, True)
    assert checked > 0, "the editable check must read the path"
    assert again == [], again


def test_an_unreadable_metadata_file_keeps_no_prediction_alive(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `direct_url.json` outside the root that cannot be read (a directory) refuses its install
    with the error's own words; the error the process keeps for that read holds none of the
    read's frames, so the prediction's stores that read it are freed once dropped."""
    dist_reads.project_at(tmp_path, monkeypatch)
    site = tmp_path / "site-packages"
    metadata = dist_reads.local(site, "local")
    (metadata / "direct_url.json").unlink()
    (metadata / "direct_url.json").mkdir()
    reader = functools.partial(dict[str, bytes].get, dict[str, bytes]())
    stores = lock.ForeseenStores(
        cache.Published(tmp_path / "objects", read_object=reader), workspace.Foreseen.empty()
    )

    found = installed_distributions.distribution_keys(
        {"local": dist_reads.module(site / "local.py")}, [str(site)], (), foresee=stores
    )
    held = weakref.ref(reader)
    del stores, reader
    gc.collect()

    assert found.keys == {}, found
    assert len(found.refusals) == 1, found
    assert "its direct_url.json cannot be read ([Errno 21]" in found.refusals[0], found
    assert held() is None, "a kept read error must not hold the prediction's stores"


def test_distribution_key_values_reads_no_project(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`api.distribution_key_values`, which reads no project by its contract, leaves the
    process's project root unread, also run inside a project."""
    work = tmp_path.resolve() / "project"
    (work / ".pivot").mkdir(parents=True)
    monkeypatch.chdir(work)
    project.forget_root()
    site = tmp_path / "site-packages"
    dist_reads.local(site, "local")
    monkeypatch.setattr(sys, "path", [str(site)])

    found = api.distribution_key_values("local")

    assert found == [dist_reads.key({"local.py": b"VALUE = 1\n"})], found
    assert project._project_root_cache is None


def _helper_held_bytes(held: object) -> int:
    """The bytes of each object `held` reaches, each once, but classes, modules and functions,
    which no kept answer holds of its own."""
    shared = (type, types.ModuleType, types.FunctionType, types.BuiltinFunctionType)
    seen = set[int]()
    pending = [held]
    total = 0
    while pending:
        item = pending.pop()
        if id(item) in seen or isinstance(item, shared):
            continue
        seen.add(id(item))
        total += sys.getsizeof(item)
        pending.extend(gc.get_referents(item))
    return total


def _helper_kept_bytes(base: pathlib.Path, monkeypatch: pytest.MonkeyPatch, depth: int) -> int:
    """The bytes the process's answers hold once a stage that reaches a module `depth`
    directories deep in a root install is keyed, a run write elsewhere under the root reaches
    none of them, and the stage is keyed again."""
    base.mkdir()
    root = dist_reads.project_at(base, monkeypatch)
    site = root / "site-packages"
    relative = "deep/" + "d/" * depth + "m.py"
    installed_dists.index_install_by_hand(site, "deep", {relative: "VALUE = 1\n"}, cache=None)
    (site / "deep-0.1.dist-info" / "direct_url.json").write_bytes(installed_dists.UV_DIRECTORY_URL)
    output = root / "out.txt"
    output.write_text("out\n")
    keys = functools.partial(
        installed_distributions.distribution_keys,
        {"deep": dist_reads.module(site / relative)},
        [str(site)],
        (),
        foresee=None,
    )

    installed_distributions.reset()
    first = keys()
    run_writes.disk_written([output])
    again = keys()

    keyed = installed_distributions.DistributionKeys(
        {"dist:deep": dist_reads.key({relative: b"VALUE = 1\n"})}, []
    )
    assert [first, again] == [keyed, keyed]
    return _helper_held_bytes(installed_distributions._STORES)


def test_the_answers_kept_for_a_deep_path_grow_linearly_with_its_depth(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The answers kept for a stage that reaches a module deep in a root install, checked again
    after a run write elsewhere, hold bytes that grow linearly with the module's depth: an
    answer keeps the path it asked and its directory, and nothing keeps each directory between
    the path and the root, so each level added past 250 costs at most what one past 125 costs
    (with each directory between kept, the bytes grow with the square of the depth)."""
    sizes = [
        _helper_kept_bytes(tmp_path / f"depth{depth}", monkeypatch, depth)
        for depth in (125, 250, 500)
    ]

    assert (sizes[2] - sizes[1]) / 250 <= 1.25 * (sizes[1] - sizes[0]) / 125, sizes


def test_a_kept_classification_records_its_answer_alone_in_each_attempt(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`is_library_file` of a project file linked to a module of the venv inside the root reads
    the link and the venv under the root, and records only its answer in the stage's attempt
    (`fingerprint.located`), never the paths it read: an attempt that takes the answer kept from
    an earlier one, after a run write elsewhere, records that one read alone too, and is
    current, though the reads behind a kept answer are older than the attempt's own."""
    root = dist_reads.project_at(tmp_path, monkeypatch)
    site = dist_reads.venv_site(root)
    dist_reads.local(site, "local")
    (root / "linked.py").symlink_to(site / "local.py")
    monkeypatch.setattr(sys, "path", [str(site)])
    file = str(root / "linked.py")
    output = root / "data" / "out.txt"
    output.parent.mkdir()
    output.write_text("out\n")
    classify = functools.partial(fingerprint.is_library_file, file)

    first, first_evidence = fingerprint.until_current(classify)
    run_writes.disk_written([output])
    kept, kept_evidence = fingerprint.until_current(classify)

    assert [first, kept] == [True, True]
    assert [first_evidence.located, kept_evidence.located] == [{("library-file", file): True}] * 2


def test_an_answer_that_caught_an_inner_error_is_read_again_once_a_write_reaches_its_reads(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An answer (`Reads.held`) that caught the error an inner answer raised keeps the paths the
    inner one read: the inner answer reads `flag.txt` under the root and raises on its bytes, so
    the outer one answers "refused"; once a run write reaches `flag.txt`, the outer answer is
    read again and takes the inner one's new answer, as a listing that fails inside the scan of
    a path entry is."""
    root = dist_reads.project_at(tmp_path, monkeypatch)
    flag = root / "flag.txt"
    flag.write_bytes(b"refuse")
    reads = installed_distribution_io.Stores().reads((), frozenset(), root, None)
    lifetime = installed_distribution_io.Lifetime.FILES

    def inner() -> bytes:
        data = reads.read(str(flag))
        if not isinstance(data, bytes) or data == b"refuse":
            raise ValueError(data)
        return data

    def outer() -> bytes | str:
        try:
            return reads.held(("inner",), inner, lifetime)
        except ValueError:
            return "refused"

    first = reads.held(("outer",), outer, lifetime)
    flag.write_bytes(b"accept")
    run_writes.disk_written([flag])
    second = reads.held(("outer",), outer, lifetime)

    assert [first, second] == ["refused", b"accept"]


def test_a_computation_under_way_when_the_scope_changes_takes_no_answer_of_the_other_scope(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An answer on worker path `/a` is computed outside the store's lock (`Reads.held`); while it
    runs, an answer on worker path `/b` changes the store's scope and keeps `/b`'s answers of the
    keys `/a` then asks, each depending on the scope: one that reads nothing under the root (the
    process's), one that reads `flag.txt` there (the disk's), and the key of the computation
    itself. Each answer `/a` gets is its own, worked out on `/a`."""
    root = dist_reads.project_at(tmp_path, monkeypatch)
    flag = root / "flag.txt"
    flag.write_bytes(b"flag")
    stores = installed_distribution_io.Stores()
    lifetime = installed_distribution_io.Lifetime.SCOPE
    on_b = list[object]()

    def answers(reads: installed_distribution_io.Reads, name: str) -> list[object]:
        return [
            reads.held(("outside",), lambda: name, lifetime),
            reads.held(("inside",), lambda: (name, reads.read(str(flag))), lifetime),
        ]

    def on_a() -> list[object]:
        reads_b = stores.reads(("/b",), frozenset(), root, None)
        on_b.extend([*answers(reads_b, "b"), reads_b.held(("own",), lambda: "b", lifetime)])
        return answers(reads_a, "a")

    reads_a = stores.reads(("/a",), frozenset(), root, None)
    own = reads_a.held(("own",), on_a, lifetime)

    assert on_b == ["b", ("b", b"flag"), "b"]
    assert own == ["a", ("a", b"flag")]


def test_a_computation_under_way_when_the_root_changes_takes_no_answer_kept_for_the_new_root(
    tmp_path: pathlib.Path,
) -> None:
    """A prediction under the root `one` restores `one/flag`, to which `two/link`, under the root
    `two`, is a link. While its read of `two/link` is under way (`Reads.held`), the store changes
    to the root `two` and keeps the disk's read of `two/link`, which records `two/link` and no
    path under `one`, so no write of the prediction reaches it. The prediction's own read then
    gives the bytes it restores, not the disk's."""
    one, two = tmp_path.resolve() / "one", tmp_path.resolve() / "two"
    one.mkdir()
    two.mkdir()
    flag = one / "flag"
    flag.write_bytes(b"disk")
    link = two / "link"
    link.symlink_to(flag)
    stores = installed_distribution_io.Stores()
    foresee, objects = dist_reads.stores(tmp_path)
    dist_reads.restore(foresee, objects, flag, b"restored")
    on_two = list[object]()

    def on_one() -> object:
        on_two.append(stores.reads((), frozenset(), two, None).read(str(link)))
        return reads_one.read(str(link))

    reads_one = stores.reads((), frozenset(), one, foresee)
    found = reads_one.held(("outer",), on_one, installed_distribution_io.Lifetime.FILES)

    assert [on_two, found] == [[b"disk"], b"restored"]


def test_a_scope_change_during_distribution_keys_gives_neither_path_the_other_s_answers(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`distribution_keys` on worker path A (`site-packages` under the root, holding `alpha`) is
    in its scan of the path when a call on worker path B (`site-packages` outside the root,
    holding `beta`) changes the store's scope and keeps B's scan, index and keys, as another
    thread's fingerprint does while a watch session's reload takes the root off `sys.path`. A's
    call goes on with its own answers: its scan once worked out, the index it builds from that
    scan, and its later reads of each install's RECORD and files. It gives A's key, the call on
    B gave B's, and a fresh call on each path gives the same."""
    root = dist_reads.project_at(tmp_path, monkeypatch)
    site_a = root / "site-packages"
    dist_reads.local(site_a, "alpha")
    site_b = tmp_path / "outside" / "site-packages"
    dist_reads.local(site_b, "beta")
    keys_a = functools.partial(
        installed_distributions.distribution_keys,
        {"alpha": dist_reads.module(site_a / "alpha.py")},
        [str(site_a)],
        (),
        foresee=None,
    )
    keys_b = functools.partial(
        installed_distributions.distribution_keys,
        {"beta": dist_reads.module(site_b / "beta.py")},
        [str(site_b)],
        (),
        foresee=None,
    )
    inside = list[installed_distributions.DistributionKeys]()
    real = installed_distributions._scan_entry

    def scanning(entry: str, *, reads: installed_distribution_io.Reads) -> object:
        if entry == str(site_a) and not inside:
            inside.append(keys_b())
        return real(entry, reads=reads)

    monkeypatch.setattr(installed_distributions, "_scan_entry", scanning)
    during = keys_a()
    after = [keys_a(), keys_b()]

    expected_a = installed_distributions.DistributionKeys(
        {"dist:alpha": dist_reads.key({"alpha.py": b"VALUE = 1\n"})}, []
    )
    expected_b = installed_distributions.DistributionKeys(
        {"dist:beta": dist_reads.key({"beta.py": b"VALUE = 1\n"})}, []
    )
    assert [during, *inside, *after] == [expected_a, expected_b, expected_a, expected_b]


def test_a_change_of_sys_path_while_the_worker_scope_is_worked_out_keeps_the_scope_of_its_copy(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`sys.path` gains an entry while the worker's scope is worked out from it (another thread's
    import puts a directory on it, here while pivot's directories are read): the scope is that of
    the copy of `sys.path` it was worked out from, kept for that copy alone, so the next ask, with
    `sys.path` unchanged since, gives the scope that holds the entry."""
    first, added = str(tmp_path / "first"), str(tmp_path / "added")
    monkeypatch.setattr(sys, "path", [first])
    installed_distributions.reset()
    real = fingerprint._pivot_dir_names

    def adding() -> list[str]:
        if added not in sys.path:
            sys.path.append(added)
        return real()

    monkeypatch.setattr(fingerprint, "_pivot_dir_names", adding)
    during = fingerprint._library_scope()
    after = fingerprint._library_scope()

    assert [during.path, after.path] == [(first,), (first, added)]


def test_reset_forgets_the_worker_scope_kept_for_sys_path(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The worker scope kept for `sys.path` (`installed_distributions.sys_path_scope`) keeps
    pivot's directories as they were when it was worked out, since only a test changes them,
    until `installed_distributions.reset` forgets it: the next ask takes them again."""
    added = tmp_path / "pivot"
    monkeypatch.setattr(sys, "path", [str(tmp_path / "first")])
    installed_distributions.reset()
    first = fingerprint._library_scope()
    monkeypatch.setattr(
        fingerprint, "_PIVOT_PACKAGE_DIRS", (*fingerprint._PIVOT_PACKAGE_DIRS, added)
    )
    kept = fingerprint._library_scope()
    installed_distributions.reset()
    again = fingerprint._library_scope()

    assert [str(added) in scope.pivot_dirs for scope in (first, kept, again)] == [
        False,
        False,
        True,
    ]


def test_a_file_is_judged_again_after_each_change_of_sys_path_in_place(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`site-packages/flitlib.py`, outside the root, links to a checkout's file, with an editable
    install's RECORD that lists it (flit's `install --symlink`): library code on a worker path
    without that `site-packages`, user code on one with it. `sys.path`, the same list throughout,
    gains that entry and loses it again in place; each change gives the other answer."""
    dist_reads.project_at(tmp_path, monkeypatch)
    site = tmp_path / "outside" / "site-packages"
    metadata = dist_reads.local(site, "flitlib")
    (metadata / "direct_url.json").write_bytes(dist_reads.EDITABLE_URL)
    checkout = tmp_path / "checkout" / "flitlib.py"
    checkout.parent.mkdir()
    (site / "flitlib.py").rename(checkout)
    (site / "flitlib.py").symlink_to(checkout)
    file = str(site / "flitlib.py")
    path = [str(tmp_path / "other")]
    monkeypatch.setattr(sys, "path", path)

    found = [fingerprint.is_library_file(file)]
    path.append(str(site))
    found.append(fingerprint.is_library_file(file))
    path.remove(str(site))
    found.append(fingerprint.is_library_file(file))

    assert found == [True, False, True]
