"""A prediction's installed-distribution reads at or below the project root agree with the run's:
through a prediction's restores and removals (`workspace.Foreseen`, with the bytes
`cache.Published` gives) they answer as the disk does once the run has made the same writes,
noted as the run notes them. A run write made at its real write site is in
`test_installed_distributions_write_sites.py`, and how long the answers are kept in
`test_installed_distributions_memo.py`. Every test lays out its distributions by hand and starts
no process."""

import functools
import pathlib
import shutil
import sys

import pytest
import xxhash
from tests import dist_reads, installed_dists

from pivot import config, fingerprint, installed_distributions, types
from pivot.storage import (
    cache,
    listing,
    lock,
    removal,
    restore_record,
    run_writes,
    workspace,
)

# The versions of two installs of one name, made out of name order.
_FIRST_VERSION = "5"
_SECOND_VERSION = "2"


def _helper_metadata(name: str, *requirements: str) -> bytes:
    """A METADATA file of distribution `name` 0.1 that requires each of `requirements`."""
    lines = ["Metadata-Version: 2.4", f"Name: {name}", "Version: 0.1"]
    lines.extend(f"Requires-Dist: {requirement}" for requirement in requirements)
    return "".join(f"{line}\n" for line in lines).encode()


@pytest.mark.parametrize("entry", ["", ".", "absolute", "alias"])
def test_project_root_metadata_restored_then_removed_changes_distribution_keys(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, entry: str
) -> None:
    """Metadata a restore leaves at the project root keys the project's module, through each
    spelling of the root on the path (empty, `.`, absolute, a link to it); a later removal takes
    the key away. The prediction writes nothing."""
    root = dist_reads.project_at(tmp_path, monkeypatch)
    monkeypatch.chdir(root)
    alias = tmp_path / "linked-root"
    alias.symlink_to(root, target_is_directory=True)
    spelled = {"": "", ".": ".", "absolute": str(root), "alias": str(alias)}
    stores, objects = dist_reads.stores(tmp_path)
    (root / "local.py").write_bytes(b"VALUE = 1\n")
    modules = {"local": dist_reads.module(root / "local.py")}
    path = [spelled[entry]]
    metadata = root / "local-0.1.dist-info"

    before = installed_distributions.distribution_keys(modules, path, (), foresee=stores)
    dist_reads.restore(
        stores, objects, metadata / "direct_url.json", installed_dists.UV_DIRECTORY_URL
    )
    dist_reads.restore(stores, objects, metadata / "METADATA", _helper_metadata("local"))
    dist_reads.restore(stores, objects, metadata / "RECORD", b"local.py,,\n")
    restored = installed_distributions.distribution_keys(modules, path, (), foresee=stores)
    stores.view.remove([metadata])
    removed = installed_distributions.distribution_keys(modules, path, (), foresee=stores)

    empty = installed_distributions.DistributionKeys({}, [])
    keyed = installed_distributions.DistributionKeys(
        {"dist:local": dist_reads.key({"local.py": b"VALUE = 1\n"})}, []
    )
    assert [before, restored, removed] == [empty, keyed, empty]
    assert not metadata.exists(), "a prediction must not write the metadata it restores"


def test_restored_project_root_egg_info_keeps_the_closure_and_refuses_nothing(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`wrapper`, outside the root, requires `mid`, whose `mid.egg-info` a restore leaves at the
    project root with no RECORD, requiring `dep`: the stage gets `dep`'s key through it and no
    refusal, as for a project's own metadata; its removal leaves `wrapper`'s key alone."""
    root = dist_reads.project_at(tmp_path, monkeypatch)
    site = tmp_path / "site-packages"
    wrapper = dist_reads.local(site, "wrapper")
    dist_reads.local(site, "dep")
    (wrapper / "METADATA").write_bytes(_helper_metadata("wrapper", "mid"))
    stores, objects = dist_reads.stores(tmp_path)
    egg = root / "mid.egg-info"
    dist_reads.restore(stores, objects, egg / "PKG-INFO", _helper_metadata("mid"))
    dist_reads.restore(stores, objects, egg / "requires.txt", b"dep>=0.1\n")
    modules = {"wrapper": dist_reads.module(site / "wrapper.py")}
    path = [str(root), str(site)]

    restored = installed_distributions.distribution_keys(modules, path, (), foresee=stores)
    stores.view.remove([egg])
    removed = installed_distributions.distribution_keys(modules, path, (), foresee=stores)

    wrapper_key = dist_reads.key({"wrapper.py": b"VALUE = 1\n"})
    dep_key = dist_reads.key({"dep.py": b"VALUE = 1\n"})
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
    root = dist_reads.project_at(tmp_path, monkeypatch)
    metadata = dist_reads.local(root, "local")
    site = tmp_path / "site-packages"
    dist_reads.local(site, "dep")
    stores, objects = dist_reads.stores(tmp_path)
    keys = functools.partial(
        installed_distributions.distribution_keys,
        {"local": dist_reads.module(root / "local.py")},
        [str(root), str(site)],
        (),
        foresee=stores,
    )

    initial = keys()
    dist_reads.restore(stores, objects, root / "local.py", b"VALUE = 2\n")
    content = keys()
    (root / "extra.py").write_bytes(b"EXTRA = 3\n")
    dist_reads.restore(stores, objects, metadata / "RECORD", b"local.py,,\nextra.py,,\n")
    record = keys()
    dist_reads.restore(stores, objects, metadata / "METADATA", _helper_metadata("local", "dep"))
    requirements = keys()
    dist_reads.restore(stores, objects, metadata / "direct_url.json", b"[]")
    invalid = keys()

    record_key = dist_reads.key({"extra.py": b"EXTRA = 3\n", "local.py": b"VALUE = 2\n"})
    dep_key = dist_reads.key({"dep.py": b"VALUE = 1\n"})
    assert [initial, content, record, requirements] == [
        installed_distributions.DistributionKeys(
            {"dist:local": dist_reads.key({"local.py": b"VALUE = 1\n"})}, []
        ),
        installed_distributions.DistributionKeys(
            {"dist:local": dist_reads.key({"local.py": b"VALUE = 2\n"})}, []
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
    root = dist_reads.project_at(tmp_path, monkeypatch)
    metadata = dist_reads.local(root, "local")
    stores, objects = dist_reads.stores(tmp_path)
    data = b"[]"
    digest = xxhash.xxh64(data).hexdigest()
    stores.view.restore(
        metadata / "direct_url.json",
        restore_record.Restored(types.FileHash(hash=digest, isexec=False), None, size=len(data)),
    )
    keys = functools.partial(
        installed_distributions.distribution_keys,
        {"local": dist_reads.module(root / "local.py")},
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
    root = dist_reads.project_at(tmp_path, monkeypatch)
    dist_reads.local(root, "local")
    (root / "local.py").unlink()
    (root / "old.py").write_bytes(b"OLD = 1\n")
    (root / "local.py").symlink_to("old.py")
    stores, objects = dist_reads.stores(tmp_path)
    keys = functools.partial(
        installed_distributions.distribution_keys,
        {"local": dist_reads.module(root / "new.py")},
        [str(root)],
        (),
        foresee=stores,
    )

    before = keys()
    dist_reads.restore(stores, objects, root / "new.py", b"NEW = 2\n")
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
            {"dist:local": dist_reads.key({"local.py": b"NEW = 2\n"})}, []
        ),
    ]


def test_a_reached_package_walk_lists_the_files_the_prediction_leaves(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The root install `local` has lost its RECORD; the reached namespace package `package` at
    the root is empty on the disk. A file a restore leaves in it is refused as one no RECORD
    lists; its later removal refuses nothing."""
    root = dist_reads.project_at(tmp_path, monkeypatch)
    (dist_reads.local(root, "local") / "RECORD").unlink()
    package = root / "package"
    package.mkdir()
    stores, objects = dist_reads.stores(tmp_path)
    keys = functools.partial(
        installed_distributions.distribution_keys,
        {"package": installed_distributions.ReachedModule(("namespace", str(package)), ())},
        [str(root)],
        (),
        foresee=stores,
    )

    before = keys()
    dist_reads.restore(stores, objects, package / "restored.py", b"VALUE = 2\n")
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
    root = dist_reads.project_at(tmp_path, monkeypatch)
    metadata = dist_reads.local(root, "local")
    stores, _objects = dist_reads.stores(tmp_path)
    stores.view.restore(
        metadata / "direct_url.json",
        restore_record.Restored(
            types.DirHash(hash="fedcba9876543210", size=0, nfiles=0),
            listing.DirListing(files=[], empty_dirs=[]),
        ),
    )

    found = installed_distributions.distribution_keys(
        {"local": dist_reads.module(root / "local.py")}, [str(root)], (), foresee=stores
    )

    assert found.keys == {}, found
    assert len(found.refusals) == 1, found
    assert "its direct_url.json cannot be read ([Errno 21]" in found.refusals[0], found


@pytest.mark.parametrize("reached", ["wrapper", "first"], ids=["through-a-requirement", "directly"])
def test_a_second_install_of_one_name_gives_one_key_in_the_run_and_a_prediction(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, reached: str
) -> None:
    """The stage reaches `duplicate`, installed once at the root, through `wrapper`, which
    requires it, or directly through its module `first`: its key covers that install alone, in
    the run and a prediction. The run's writes add a second `.dist-info` of `duplicate` beside
    it, made out of name order, which a filesystem may list before or after the first, whose
    RECORD lists another file: the key then covers both, in the run and in the prediction that
    restores the same files, and a change to a file of either install changes it in both."""
    root = dist_reads.project_at(tmp_path, monkeypatch)
    wrapper = dist_reads.local(root, "wrapper")
    (wrapper / "METADATA").write_bytes(_helper_metadata("wrapper", "duplicate"))
    first = root / f"duplicate-{_FIRST_VERSION}.dist-info"
    first.mkdir()
    (first / "direct_url.json").write_bytes(installed_dists.UV_DIRECTORY_URL)
    (first / "METADATA").write_bytes(_helper_metadata("duplicate"))
    (first / "RECORD").write_bytes(b"first.py,,\n")
    (root / "first.py").write_bytes(b"FIRST = 1\n")
    second = root / f"duplicate-{_SECOND_VERSION}.dist-info"
    added = {
        second / "direct_url.json": installed_dists.UV_DIRECTORY_URL,
        second / "METADATA": _helper_metadata("duplicate"),
        second / "RECORD": b"second.py,,\n",
        root / "second.py": b"SECOND = 1\n",
    }
    changes = {root / "first.py": b"FIRST = 2\n", root / "second.py": b"SECOND = 2\n"}
    stores, objects = dist_reads.stores(tmp_path)
    keys = functools.partial(
        installed_distributions.distribution_keys,
        {reached: dist_reads.module(root / f"{reached}.py")},
        [str(root)],
        (),
    )

    found = [(keys(foresee=None), keys(foresee=stores))]
    for path, data in added.items():
        dist_reads.restore(stores, objects, path, data)
    second.mkdir()
    for path, data in added.items():
        path.write_bytes(data)
    run_writes.disk_written([second, root / "second.py"])
    found.append((keys(foresee=None), keys(foresee=stores)))
    for path, data in changes.items():
        dist_reads.restore(stores, objects, path, data)
        path.write_bytes(data)
        run_writes.disk_written([path])
        found.append((keys(foresee=None), keys(foresee=stores)))

    wrapper_keys = {"dist:wrapper": dist_reads.key({"wrapper.py": b"VALUE = 1\n"})}
    expected = [
        installed_distributions.DistributionKeys(
            {
                "dist:duplicate": dist_reads.key(*installs),
                **(wrapper_keys if reached == "wrapper" else {}),
            },
            [],
        )
        for installs in (
            [{"first.py": b"FIRST = 1\n"}],
            [{"first.py": b"FIRST = 1\n"}, {"second.py": b"SECOND = 1\n"}],
            [{"first.py": b"FIRST = 2\n"}, {"second.py": b"SECOND = 1\n"}],
            [{"first.py": b"FIRST = 2\n"}, {"second.py": b"SECOND = 2\n"}],
        )
    ]
    assert found == [(value, value) for value in expected]


def test_the_editable_check_follows_the_held_prediction(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The root's editable install lists `editable.py` in its RECORD on the disk; a restored
    RECORD that no longer lists it, then a removal of the metadata, each change the answer of
    the editable check (`installed_distributions.editable_record_lists`)."""
    root = dist_reads.project_at(tmp_path, monkeypatch)
    metadata = dist_reads.local(root, "editable")
    (metadata / "direct_url.json").write_bytes(dist_reads.EDITABLE_URL)
    stores, objects = dist_reads.stores(tmp_path)
    listed = functools.partial(
        dist_reads.editable_lists, str(root / "editable.py"), [str(root)], (), foresee=stores
    )

    before = listed()
    dist_reads.restore(stores, objects, metadata / "RECORD", b"another.py,,\n")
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
    root = dist_reads.project_at(tmp_path, monkeypatch)
    site = root / "site-packages"
    metadata = dist_reads.local(site, "editable")
    (root / "checkout.py").write_text("VALUE = 1\n")
    (site / "editable.py").unlink()
    (site / "editable.py").symlink_to(root / "checkout.py")
    monkeypatch.setattr(sys, "path", [str(site)])
    stores, objects = dist_reads.stores(tmp_path)
    file = str(site / "editable.py")

    with fingerprint.stage_fingerprint_scope("p/first", stores):
        initial = fingerprint.is_library_file(file)
    dist_reads.restore(stores, objects, metadata / "direct_url.json", dist_reads.EDITABLE_URL)
    with fingerprint.stage_fingerprint_scope("p/second", stores):
        editable = fingerprint.is_library_file(file)
    (metadata / "direct_url.json").write_bytes(dist_reads.EDITABLE_URL)
    run_writes.disk_written([metadata / "direct_url.json"])
    disk_editable = fingerprint.is_library_file(file)
    stores.view.remove([metadata])
    with fingerprint.stage_fingerprint_scope("p/third", stores):
        removed = fingerprint.is_library_file(file)
    shutil.rmtree(metadata)
    run_writes.disk_written([metadata])
    disk_removed = fingerprint.is_library_file(file)

    assert [initial, editable, disk_editable, removed, disk_removed] == [
        True,
        False,
        False,
        True,
        True,
    ]


def test_a_restore_and_a_removal_inside_the_venv_change_the_key_in_the_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the venv inside the project root, a restore of an installed module from the cache,
    then its removal, each noted as the run notes its writes, change the key the next call in
    the same process gives, as the same restore and removal do in a prediction."""
    root = dist_reads.project_at(tmp_path, monkeypatch)
    site = dist_reads.venv_site(root)
    dist_reads.local(site, "local")
    module = site / "local.py"
    cache_dir = tmp_path / "cache" / "files"
    scratch = tmp_path / "scratch.py"
    scratch.write_bytes(b"VALUE = 2\n")
    record = cache.save_to_cache(scratch, cache_dir, checkout_mode=config.CheckoutMode.COPY)
    stores, objects = dist_reads.stores(tmp_path)
    keys = functools.partial(
        installed_distributions.distribution_keys,
        {"local": dist_reads.module(module)},
        [str(site)],
        (),
    )

    found = [keys(foresee=None)]
    dist_reads.restore(stores, objects, module, b"VALUE = 2\n")
    foreseen = [keys(foresee=stores)]
    stores.view.remove([module])
    foreseen.append(keys(foresee=stores))
    with run_writes.noting([module]):
        restored = cache.restore_from_cache(
            module,
            record,
            cache_dir,
            checkout_modes=[config.CheckoutMode.COPY],
            state_dir=root / ".pivot",
        )
    found.append(keys(foresee=None))
    removal.unlink(module)
    found.append(keys(foresee=None))

    expected = [
        installed_distributions.DistributionKeys(
            {"dist:local": dist_reads.key({"local.py": data})}, []
        )
        for data in (b"VALUE = 1\n", b"VALUE = 2\n", None)
    ]
    assert restored, "the cache must restore the module"
    assert found == expected
    assert foreseen == expected[1:]


def test_a_parent_name_after_a_link_is_judged_where_the_kernel_opens_the_file(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`project/link/../m.py`, with `link` a link to `site-packages/lib/inner`, opens
    `site-packages/lib/m.py`, a library file, where dropping `link/..` first names the project's
    own `m.py`: the link is followed before the `..`, as the kernel follows it."""
    root = dist_reads.project_at(tmp_path, monkeypatch)
    site = tmp_path.resolve() / "site-packages"
    (site / "lib" / "inner").mkdir(parents=True)
    (site / "lib" / "m.py").write_text("VALUE = 1\n")
    (root / "m.py").write_text("VALUE = 2\n")
    (root / "link").symlink_to(site / "lib" / "inner", target_is_directory=True)
    monkeypatch.setattr(sys, "path", [str(site)])
    spelled = f"{root}/link/../m.py"

    found = [
        fingerprint.is_library_file(spelled),
        fingerprint._places(spelled)[0],
        fingerprint.is_library_file(str(root / "m.py")),
    ]

    assert found == [True, str(site / "lib" / "m.py"), False]


@pytest.mark.parametrize(
    "mode",
    [config.CheckoutMode.SYMLINK, config.CheckoutMode.HARDLINK, config.CheckoutMode.COPY],
    ids=["symlink", "hardlink", "copy"],
)
def test_a_distribution_restored_in_each_checkout_mode_keys_alike_in_the_run_and_a_prediction(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mode: config.CheckoutMode
) -> None:
    """A local install's `.dist-info` directory and module, restored from the cache with one
    checkout mode into the venv inside the root, give one key: a prediction's, through the
    restores it foresees, and the run's, after the restores it makes and notes, each of the
    module as that state resolves its file (`fingerprint.reached_module_of`)."""
    root = dist_reads.project_at(tmp_path, monkeypatch)
    site = dist_reads.venv_site(root)
    state_dir = root / ".pivot"
    state_dir.mkdir()
    cache_dir = tmp_path / "cache" / "files"
    scratch = tmp_path / "scratch"
    dist_reads.local(scratch, "local")
    hashed = dict[str, listing.HashedDirectory]()
    records = {
        name: cache.save_to_cache(
            scratch / name, cache_dir, checkout_mode=config.CheckoutMode.COPY, hashed_dirs=hashed
        )
        for name in ("local-0.1.dist-info", "local.py")
    }
    restores = [
        (
            site / name,
            record,
            hashed[record["hash"]]["listing"] if record["hash"] in hashed else None,
        )
        for name, record in records.items()
    ]
    stores = lock.ForeseenStores(cache.Published(cache_dir), workspace.Foreseen.empty())
    module = site / "local.py"

    for target, record, members in restores:
        foreseen = cache.restore_problem(
            target,
            record,
            cache_dir,
            cache.ForeseenRestores({}, stores.view, state_dir),
            published=stores.published,
            members=members,
            checkout_modes=[mode],
        )
        assert isinstance(foreseen, restore_record.Restored), foreseen
        stores.view.restore(target, foreseen)
    with fingerprint.stage_fingerprint_scope("p/predicted", stores):
        reached = fingerprint.reached_module_of(
            ("file", stores.view.realpath(str(module))), str(module)
        )
    predicted = installed_distributions.distribution_keys(
        {"local": reached}, [str(site)], (), foresee=stores
    )
    for target, record, members in restores:
        with run_writes.noting([target]):
            assert cache.restore_from_cache(
                target,
                record,
                cache_dir,
                checkout_modes=[mode],
                state_dir=state_dir,
                members=members,
            )
    ran = installed_distributions.distribution_keys(
        {"local": installed_dists.module_loaded_from(module)}, [str(site)], (), foresee=None
    )

    keyed = installed_distributions.DistributionKeys(
        {"dist:local": dist_reads.key({"local.py": b"VALUE = 1\n"})}, []
    )
    assert [predicted, ran] == [keyed, keyed]
