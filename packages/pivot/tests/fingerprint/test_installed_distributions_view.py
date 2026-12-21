"""Installed-distribution reads at or below the project root follow the stage's workspace state:
a prediction's restores and removals (`workspace.Foreseen`, with the bytes `cache.Published`
gives), or the disk at the run's current write generation. Reads wholly outside the root keep
their process-wide reuse. Every test lays out its distributions by hand and starts no process."""

import functools
import json
import os
import pathlib
import shutil
import sys

import pytest
import xxhash
from tests import installed_dists

from pivot import api, config, fingerprint, installed_distributions, project, types
from pivot.storage import cache, listing, lock, restore_record, run_writes, workspace

# Version names created out of name order, so whatever order a filesystem lists them in, two of
# them are listed out of name order: creation order, reverse creation order and hash order alike.
_VERSIONS = ("5", "2", "8", "1", "9", "3", "7", "4", "6")
_EDITABLE_URL = b'{"url":"file:///checkout","dir_info":{"editable":true}}'


def _helper_project(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """A project root at the resolved `tmp_path/project`, which `project.get_project_root` gives."""
    root = tmp_path.resolve() / "project"
    root.mkdir()
    monkeypatch.setattr(project, "_project_root_cache", root)
    return root


def _helper_stores(root: pathlib.Path) -> tuple[lock.ForeseenStores, dict[str, bytes]]:
    """Prediction stores before any write, and the objects a download of the run publishes."""
    objects = dict[str, bytes]()
    published = cache.Published(root / "objects", read_object=objects.get)
    return lock.ForeseenStores(published, workspace.Foreseen.empty()), objects


def _helper_restore(
    stores: lock.ForeseenStores, objects: dict[str, bytes], path: pathlib.Path, data: bytes
) -> None:
    """Record a restore of a file holding `data` at `path`, its object published by a download."""
    digest = xxhash.xxh64(data).hexdigest()
    objects[digest] = data
    stores.published.add_row([digest], {})
    stores.view.restore(
        path,
        restore_record.Restored(types.FileHash(hash=digest, isexec=False), None, size=len(data)),
    )


def _helper_key(files: dict[str, bytes]) -> str:
    """The value of the `dist:` key of one reached install whose hashed files hold `files`."""
    entries = [[name, xxhash.xxh64(data).hexdigest()] for name, data in sorted(files.items())]
    digest = xxhash.xxh64(json.dumps(entries, separators=(",", ":")).encode()).hexdigest()
    return xxhash.xxh64(json.dumps([digest], separators=(",", ":")).encode()).hexdigest()


def _helper_module(path: pathlib.Path) -> installed_distributions.ReachedModule:
    return installed_distributions.ReachedModule(("file", str(path)), (str(path),))


def _helper_metadata(name: str, *requirements: str) -> bytes:
    """A METADATA file of distribution `name` 0.1 that requires each of `requirements`."""
    lines = ["Metadata-Version: 2.4", f"Name: {name}", "Version: 0.1"]
    lines.extend(f"Requires-Dist: {requirement}" for requirement in requirements)
    return "".join(f"{line}\n" for line in lines).encode()


def _helper_local(site: pathlib.Path, name: str) -> pathlib.Path:
    """Install `name` 0.1, one module `<name>.py` holding `VALUE = 1`, into `site` as from a local
    directory. Returns its `.dist-info` directory."""
    installed_dists.index_install_by_hand(site, name, {f"{name}.py": "VALUE = 1\n"}, cache=None)
    metadata = site / f"{name}-0.1.dist-info"
    (metadata / "direct_url.json").write_bytes(installed_dists.UV_DIRECTORY_URL)
    return metadata


def _helper_unsorted_pair(root: pathlib.Path) -> tuple[str, str]:
    """Two `duplicate-<version>.dist-info` directories in `root` that `os.scandir` lists out of
    name order, the one listed first first; every other one made is removed."""
    for version in _VERSIONS:
        (root / f"duplicate-{version}.dist-info").mkdir()
    with os.scandir(root) as entries:
        listed = [entry.name for entry in entries if entry.name.startswith("duplicate-")]
    pairs = [(a, b) for index, a in enumerate(listed) for b in listed[index + 1 :] if a > b]
    assert pairs, f"the filesystem must list some pair out of name order: {listed}"
    first, second = pairs[0]
    for name in listed:
        if name not in (first, second):
            (root / name).rmdir()
    return first, second


@pytest.mark.parametrize("entry", ["", ".", "absolute", "alias"])
def test_project_root_metadata_restored_then_removed_changes_distribution_keys(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, entry: str
) -> None:
    """Metadata a restore leaves at the project root keys the project's module, through each
    spelling of the root on the path (empty, `.`, absolute, a link to it); a later removal takes
    the key away. The prediction writes nothing."""
    root = _helper_project(tmp_path, monkeypatch)
    monkeypatch.chdir(root)
    alias = tmp_path / "linked-root"
    alias.symlink_to(root, target_is_directory=True)
    spelled = {"": "", ".": ".", "absolute": str(root), "alias": str(alias)}
    stores, objects = _helper_stores(tmp_path)
    (root / "local.py").write_bytes(b"VALUE = 1\n")
    modules = {"local": _helper_module(root / "local.py")}
    path = [spelled[entry]]
    metadata = root / "local-0.1.dist-info"

    before = installed_distributions.distribution_keys(modules, path, (), foresee=stores)
    _helper_restore(stores, objects, metadata / "direct_url.json", installed_dists.UV_DIRECTORY_URL)
    _helper_restore(stores, objects, metadata / "METADATA", _helper_metadata("local"))
    _helper_restore(stores, objects, metadata / "RECORD", b"local.py,,\n")
    restored = installed_distributions.distribution_keys(modules, path, (), foresee=stores)
    stores.view.remove([metadata])
    removed = installed_distributions.distribution_keys(modules, path, (), foresee=stores)

    empty = installed_distributions.DistributionKeys({}, [])
    keyed = installed_distributions.DistributionKeys(
        {"dist:local": _helper_key({"local.py": b"VALUE = 1\n"})}, []
    )
    assert [before, restored, removed] == [empty, keyed, empty]
    assert not metadata.exists(), "a prediction must not write the metadata it restores"


def test_restored_project_root_egg_info_keeps_the_closure_and_refuses_nothing(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`wrapper`, outside the root, requires `mid`, whose `mid.egg-info` a restore leaves at the
    project root with no RECORD, requiring `dep`: the stage gets `dep`'s key through it and no
    refusal, as for a project's own metadata; its removal leaves `wrapper`'s key alone."""
    root = _helper_project(tmp_path, monkeypatch)
    site = tmp_path / "site-packages"
    wrapper = _helper_local(site, "wrapper")
    _helper_local(site, "dep")
    (wrapper / "METADATA").write_bytes(_helper_metadata("wrapper", "mid"))
    stores, objects = _helper_stores(tmp_path)
    egg = root / "mid.egg-info"
    _helper_restore(stores, objects, egg / "PKG-INFO", _helper_metadata("mid"))
    _helper_restore(stores, objects, egg / "requires.txt", b"dep>=0.1\n")
    modules = {"wrapper": _helper_module(site / "wrapper.py")}
    path = [str(root), str(site)]

    restored = installed_distributions.distribution_keys(modules, path, (), foresee=stores)
    stores.view.remove([egg])
    removed = installed_distributions.distribution_keys(modules, path, (), foresee=stores)

    wrapper_key = _helper_key({"wrapper.py": b"VALUE = 1\n"})
    dep_key = _helper_key({"dep.py": b"VALUE = 1\n"})
    assert [restored, removed] == [
        installed_distributions.DistributionKeys(
            {"dist:dep": dep_key, "dist:wrapper": wrapper_key}, []
        ),
        installed_distributions.DistributionKeys({"dist:wrapper": wrapper_key}, []),
    ]


def test_held_prediction_reads_changed_content_record_requirements_and_install_form(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Within one held prediction, each restore at the root changes what the next call reads:
    the module's bytes, its RECORD, its METADATA's requirement, and a `direct_url.json` that is no
    JSON object, which refuses the install and gives it no key."""
    root = _helper_project(tmp_path, monkeypatch)
    metadata = _helper_local(root, "local")
    site = tmp_path / "site-packages"
    _helper_local(site, "dep")
    stores, objects = _helper_stores(tmp_path)
    keys = functools.partial(
        installed_distributions.distribution_keys,
        {"local": _helper_module(root / "local.py")},
        [str(root), str(site)],
        (),
        foresee=stores,
    )

    initial = keys()
    _helper_restore(stores, objects, root / "local.py", b"VALUE = 2\n")
    content = keys()
    (root / "extra.py").write_bytes(b"EXTRA = 3\n")
    _helper_restore(stores, objects, metadata / "RECORD", b"local.py,,\nextra.py,,\n")
    record = keys()
    _helper_restore(stores, objects, metadata / "METADATA", _helper_metadata("local", "dep"))
    requirements = keys()
    _helper_restore(stores, objects, metadata / "direct_url.json", b"[]")
    invalid = keys()

    record_key = _helper_key({"extra.py": b"EXTRA = 3\n", "local.py": b"VALUE = 2\n"})
    dep_key = _helper_key({"dep.py": b"VALUE = 1\n"})
    assert [initial, content, record, requirements] == [
        installed_distributions.DistributionKeys(
            {"dist:local": _helper_key({"local.py": b"VALUE = 1\n"})}, []
        ),
        installed_distributions.DistributionKeys(
            {"dist:local": _helper_key({"local.py": b"VALUE = 2\n"})}, []
        ),
        installed_distributions.DistributionKeys({"dist:local": record_key}, []),
        installed_distributions.DistributionKeys(
            {"dist:dep": dep_key, "dist:local": record_key}, []
        ),
    ]
    assert invalid.keys == {"dist:dep": dep_key}, "a refused install must get no key"
    assert len(invalid.refusals) == 1, invalid.refusals
    assert "its direct_url.json is not a JSON object" in invalid.refusals[0], invalid.refusals


def test_restored_metadata_whose_bytes_no_store_gives_is_refused_until_published(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `direct_url.json` a restore leaves at the root, whose object neither the cache nor a
    download gives, cannot be read: the install is refused, not taken as one with no
    `direct_url.json`. Once a download publishes the object, the same view reads its bytes."""
    root = _helper_project(tmp_path, monkeypatch)
    metadata = _helper_local(root, "local")
    stores, objects = _helper_stores(tmp_path)
    data = b"[]"
    digest = xxhash.xxh64(data).hexdigest()
    stores.view.restore(
        metadata / "direct_url.json",
        restore_record.Restored(types.FileHash(hash=digest, isexec=False), None, size=len(data)),
    )
    keys = functools.partial(
        installed_distributions.distribution_keys,
        {"local": _helper_module(root / "local.py")},
        [str(root)],
        (),
        foresee=stores,
    )

    missing = keys()
    objects[digest] = data
    stores.published.add_row([digest], {})
    published = keys()

    assert [missing.keys, published.keys] == [{}, {}]
    assert [len(missing.refusals), len(published.refusals)] == [1, 1], [missing, published]
    assert "its direct_url.json cannot be read" in missing.refusals[0], missing.refusals
    assert "its direct_url.json is not a JSON object" in published.refusals[0], published.refusals


def test_a_record_path_resolves_through_a_link_the_prediction_restores(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`local.py`, which the root install's RECORD lists, is a link to `old.py` on the disk; a
    restore makes it a link to `new.py`, which another restore leaves. The reached `new.py` is
    owned only once the link is restored, and its key hashes the restored bytes."""
    root = _helper_project(tmp_path, monkeypatch)
    _helper_local(root, "local")
    (root / "local.py").unlink()
    (root / "old.py").write_bytes(b"OLD = 1\n")
    (root / "local.py").symlink_to("old.py")
    stores, objects = _helper_stores(tmp_path)
    keys = functools.partial(
        installed_distributions.distribution_keys,
        {"local": _helper_module(root / "new.py")},
        [str(root)],
        (),
        foresee=stores,
    )

    before = keys()
    _helper_restore(stores, objects, root / "new.py", b"NEW = 2\n")
    stores.view.restore(
        root / "local.py",
        restore_record.Restored(
            types.FileHash(hash=xxhash.xxh64(b"NEW = 2\n").hexdigest(), isexec=False),
            None,
            size=8,
            checkouts={"": restore_record.Checkout(config.CheckoutMode.SYMLINK, root / "new.py")},
        ),
    )
    after = keys()

    assert [before, after] == [
        installed_distributions.DistributionKeys({}, []),
        installed_distributions.DistributionKeys(
            {"dist:local": _helper_key({"local.py": b"NEW = 2\n"})}, []
        ),
    ]


def test_a_reached_package_walk_lists_the_files_the_prediction_leaves(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The root install `local` has lost its RECORD; the reached namespace package `package` at
    the root is empty on the disk. A file a restore leaves in it is refused as one no RECORD
    lists; its later removal refuses nothing."""
    root = _helper_project(tmp_path, monkeypatch)
    (_helper_local(root, "local") / "RECORD").unlink()
    package = root / "package"
    package.mkdir()
    stores, objects = _helper_stores(tmp_path)
    keys = functools.partial(
        installed_distributions.distribution_keys,
        {"package": installed_distributions.ReachedModule(("namespace", str(package)), ())},
        [str(root)],
        (),
        foresee=stores,
    )

    before = keys()
    _helper_restore(stores, objects, package / "restored.py", b"VALUE = 2\n")
    restored = keys()
    stores.view.remove([package / "restored.py"])
    removed = keys()

    empty = installed_distributions.DistributionKeys({}, [])
    refusal = installed_dists.unlisted_refusal(
        "package",
        str(package / "restored.py"),
        str(root),
        "local",
        installed_distributions.InstallForm.LOCAL_DIRECTORY,
    )
    assert [before, restored, removed] == [
        empty,
        installed_distributions.DistributionKeys({}, [refusal]),
        empty,
    ]


def test_a_metadata_file_a_restore_makes_a_directory_is_refused_as_unreadable(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A restore leaves a directory where the root install's `direct_url.json` stood: reading it
    fails as the disk's read of a directory does, so the install is refused, with no key."""
    root = _helper_project(tmp_path, monkeypatch)
    metadata = _helper_local(root, "local")
    stores, _objects = _helper_stores(tmp_path)
    stores.view.restore(
        metadata / "direct_url.json",
        restore_record.Restored(
            types.DirHash(hash="fedcba9876543210", size=0, nfiles=0),
            listing.DirListing(files=[], empty_dirs=[]),
        ),
    )

    found = installed_distributions.distribution_keys(
        {"local": _helper_module(root / "local.py")}, [str(root)], (), foresee=stores
    )

    assert found.keys == {}, found
    assert len(found.refusals) == 1, found
    assert "its direct_url.json cannot be read ([Errno 21]" in found.refusals[0], found


def test_duplicate_metadata_precedence_matches_the_disk_after_a_restore_and_a_removal(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two installs of `duplicate` at the root, listed out of name order; `wrapper` requires it
    and reaches the one listed first. A restore of the other's RECORD keeps that precedence, and
    a removal of the first hands it to the other, through the prediction as on the disk after the
    same writes."""
    root = _helper_project(tmp_path, monkeypatch)
    wrapper = _helper_local(root, "wrapper")
    (wrapper / "METADATA").write_bytes(_helper_metadata("wrapper", "duplicate"))
    first, second = _helper_unsorted_pair(root)
    for name, module in ((first, "first"), (second, "second")):
        (root / name / "direct_url.json").write_bytes(installed_dists.UV_DIRECTORY_URL)
        (root / name / "METADATA").write_bytes(_helper_metadata("duplicate"))
        (root / name / "RECORD").write_text(f"{module}.py,,\n")
        (root / f"{module}.py").write_text(f"{module.upper()} = 1\n")
    (root / "third.py").write_bytes(b"THIRD = 3\n")
    stores, objects = _helper_stores(tmp_path)
    keys = functools.partial(
        installed_distributions.distribution_keys,
        {"wrapper": _helper_module(root / "wrapper.py")},
        [str(root)],
        (),
    )

    _helper_restore(stores, objects, root / second / "RECORD", b"third.py,,\n")
    foreseen_restore = keys(foresee=stores)
    (root / second / "RECORD").write_bytes(b"third.py,,\n")
    run_writes.disk_written()
    disk_restore = keys(foresee=None)
    stores.view.remove([root / first])
    foreseen_removal = keys(foresee=stores)
    shutil.rmtree(root / first)
    run_writes.disk_written()
    disk_removal = keys(foresee=None)

    wrapper_key = _helper_key({"wrapper.py": b"VALUE = 1\n"})
    kept = installed_distributions.DistributionKeys(
        {"dist:duplicate": _helper_key({"first.py": b"FIRST = 1\n"}), "dist:wrapper": wrapper_key},
        [],
    )
    handed = installed_distributions.DistributionKeys(
        {"dist:duplicate": _helper_key({"third.py": b"THIRD = 3\n"}), "dist:wrapper": wrapper_key},
        [],
    )
    assert [foreseen_restore, disk_restore] == [kept, kept]
    assert [foreseen_removal, disk_removal] == [handed, handed]


def test_disk_reads_at_the_root_are_read_again_after_a_run_write(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On the disk, a root install's key, through `distribution_keys` and the public
    `api.distribution_key_values`, takes the bytes a run write leaves in the same process."""
    root = _helper_project(tmp_path, monkeypatch) / "site-packages"
    _helper_local(root, "local")
    monkeypatch.setattr(sys, "path", [str(root)])
    keys = functools.partial(
        installed_distributions.distribution_keys,
        {"local": _helper_module(root / "local.py")},
        [str(root)],
        (),
        foresee=None,
    )

    before = (keys(), api.distribution_key_values("local"))
    (root / "local.py").write_bytes(b"VALUE = 2\n")
    run_writes.disk_written()
    after = (keys(), api.distribution_key_values("local"))

    first = _helper_key({"local.py": b"VALUE = 1\n"})
    second = _helper_key({"local.py": b"VALUE = 2\n"})
    assert [before, after] == [
        (installed_distributions.DistributionKeys({"dist:local": first}, []), [first]),
        (installed_distributions.DistributionKeys({"dist:local": second}, []), [second]),
    ]


def test_reads_outside_the_root_keep_their_process_wide_reuse(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An install outside the root is read once per process: a later prediction state and a run
    write keep the key of the first read, as before `reset`; `reset` reads it again."""
    root = _helper_project(tmp_path, monkeypatch)
    site = tmp_path / "site-packages"
    _helper_local(site, "outside")
    stores, objects = _helper_stores(tmp_path)
    keys = functools.partial(
        installed_distributions.distribution_keys,
        {"outside": _helper_module(site / "outside.py")},
        [str(root), str(site)],
        (),
        foresee=stores,
    )

    before = keys()
    (site / "outside.py").write_bytes(b"VALUE = 2\n")
    _helper_restore(stores, objects, root / "unrelated.txt", b"changed\n")
    run_writes.disk_written()
    after = keys()
    installed_distributions.reset()
    after_reset = keys()

    first = installed_distributions.DistributionKeys(
        {"dist:outside": _helper_key({"outside.py": b"VALUE = 1\n"})}, []
    )
    second = installed_distributions.DistributionKeys(
        {"dist:outside": _helper_key({"outside.py": b"VALUE = 2\n"})}, []
    )
    assert [before, after, after_reset] == [first, first, second]


def test_listed_by_editable_follows_the_held_prediction(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The root's editable install lists `editable.py` in its RECORD on the disk; a restored
    RECORD that no longer lists it, then a removal of the metadata, each change the answer."""
    root = _helper_project(tmp_path, monkeypatch)
    metadata = _helper_local(root, "editable")
    (metadata / "direct_url.json").write_bytes(_EDITABLE_URL)
    stores, objects = _helper_stores(tmp_path)
    listed = functools.partial(
        installed_distributions.listed_by_editable,
        str(root / "editable.py"),
        [str(root)],
        (),
        foresee=stores,
    )

    before = listed()
    _helper_restore(stores, objects, metadata / "RECORD", b"another.py,,\n")
    changed = listed()
    stores.view.remove([metadata])
    removed = listed()

    assert [before, changed, removed] == [True, False, False]


def test_warm_library_classification_follows_editable_metadata_and_disk_writes(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`site-packages/editable.py`, under the root, links to the checkout's `checkout.py`; its
    install becomes editable through a prediction's restore, then on the disk, and its metadata
    is removed the same two ways. `is_library_file` of the same file name, asked again in one
    process, gives each state's answer: library code unless an editable RECORD lists the file."""
    root = _helper_project(tmp_path, monkeypatch)
    site = root / "site-packages"
    metadata = _helper_local(site, "editable")
    (root / "checkout.py").write_text("VALUE = 1\n")
    (site / "editable.py").unlink()
    (site / "editable.py").symlink_to(root / "checkout.py")
    monkeypatch.setattr(sys, "path", [str(site)])
    stores, objects = _helper_stores(tmp_path)
    file = str(site / "editable.py")

    with fingerprint.stage_fingerprint_scope("p/first", stores):
        initial = fingerprint.is_library_file(file)
    _helper_restore(stores, objects, metadata / "direct_url.json", _EDITABLE_URL)
    with fingerprint.stage_fingerprint_scope("p/second", stores):
        editable = fingerprint.is_library_file(file)
    (metadata / "direct_url.json").write_bytes(_EDITABLE_URL)
    run_writes.disk_written()
    disk_editable = fingerprint.is_library_file(file)
    stores.view.remove([metadata])
    with fingerprint.stage_fingerprint_scope("p/third", stores):
        removed = fingerprint.is_library_file(file)
    shutil.rmtree(metadata)
    run_writes.disk_written()
    disk_removed = fingerprint.is_library_file(file)

    assert [initial, editable, disk_editable, removed, disk_removed] == [
        True,
        False,
        False,
        True,
        True,
    ]
