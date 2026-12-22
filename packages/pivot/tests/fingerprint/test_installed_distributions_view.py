"""Installed-distribution reads at or below the project root follow the stage's workspace state:
a prediction's restores and removals (`workspace.Foreseen`, with the bytes `cache.Published`
gives), or the disk as the run's writes leave it, each answer read again only once a write
reaches a path it read. Reads wholly outside the root keep their process-wide reuse. Every test
lays out its distributions by hand and starts no process."""

import functools
import gc
import json
import os
import pathlib
import shutil
import sys
import weakref
from collections.abc import Callable, Mapping

import pytest
import xxhash
from tests import installed_dists

from pivot import api, config, fingerprint, installed_distributions, project, types
from pivot.storage import cache, listing, lock, removal, restore_record, run_writes, workspace

# The versions of two installs of one name, made out of name order.
_FIRST_VERSION = "5"
_SECOND_VERSION = "2"
_EDITABLE_URL = b'{"url":"file:///checkout","dir_info":{"editable":true}}'
# How many linked library modules the lstat-count test classifies.
_MODULES = 40


def _helper_project(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """A project root at the resolved `tmp_path/project`, which `project.get_project_root` gives."""
    root = tmp_path.resolve() / "project"
    root.mkdir()
    monkeypatch.setattr(project, "_project_root_cache", root)
    return root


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


def _helper_venv_site(root: pathlib.Path) -> pathlib.Path:
    """The site directory of a venv in `root`, as uv makes `.venv` in a project root."""
    site = root / ".venv" / "lib" / "python3.13" / "site-packages"
    site.mkdir(parents=True)
    return site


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


def _helper_key(*installs: Mapping[str, bytes | None]) -> str:
    """The value of a `dist:` key whose reached installs' hashed files hold `installs`, each by
    its name in the hash, None for a file that is missing."""
    digests = list[str]()
    for files in installs:
        entries = [
            [name, None if data is None else xxhash.xxh64(data).hexdigest()]
            for name, data in sorted(files.items())
        ]
        digests.append(
            xxhash.xxh64(json.dumps(entries, separators=(",", ":")).encode()).hexdigest()
        )
    return xxhash.xxh64(json.dumps(sorted(digests), separators=(",", ":")).encode()).hexdigest()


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
            {"local": _helper_module(site / "local.py")}, [str(site)], pivot_dirs, foresee=None
        ),
        installed_distributions.listed_by_editable(
            str(site / "linked.py"), [str(site)], pivot_dirs, foresee=None
        ),
        fingerprint.is_library_file(str(site / "linked.py")),
    )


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


def test_a_second_install_of_one_name_gives_one_key_in_the_run_and_a_prediction(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`wrapper` requires `duplicate`, installed once at the root: its key covers that install
    alone, in the run and a prediction. The run's writes add a second `.dist-info` of
    `duplicate` beside it, made out of name order, which a filesystem may list before or after
    the first: the key then covers both, in the run and in the prediction that restores the same
    files, and a change to a file of either install changes it in both."""
    root = _helper_project(tmp_path, monkeypatch)
    wrapper = _helper_local(root, "wrapper")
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
    stores, objects = _helper_stores(tmp_path)
    keys = functools.partial(
        installed_distributions.distribution_keys,
        {"wrapper": _helper_module(root / "wrapper.py")},
        [str(root)],
        (),
    )

    found = [(keys(foresee=None), keys(foresee=stores))]
    for path, data in added.items():
        _helper_restore(stores, objects, path, data)
    second.mkdir()
    for path, data in added.items():
        path.write_bytes(data)
    run_writes.disk_written([second, root / "second.py"])
    found.append((keys(foresee=None), keys(foresee=stores)))
    for path, data in changes.items():
        _helper_restore(stores, objects, path, data)
        path.write_bytes(data)
        run_writes.disk_written([path])
        found.append((keys(foresee=None), keys(foresee=stores)))

    wrapper_key = _helper_key({"wrapper.py": b"VALUE = 1\n"})
    expected = [
        installed_distributions.DistributionKeys(
            {"dist:duplicate": _helper_key(*installs), "dist:wrapper": wrapper_key}, []
        )
        for installs in (
            [{"first.py": b"FIRST = 1\n"}],
            [{"first.py": b"FIRST = 1\n"}, {"second.py": b"SECOND = 1\n"}],
            [{"first.py": b"FIRST = 2\n"}, {"second.py": b"SECOND = 1\n"}],
            [{"first.py": b"FIRST = 2\n"}, {"second.py": b"SECOND = 2\n"}],
        )
    ]
    assert found == [(value, value) for value in expected]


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
    run_writes.disk_written([root / "local.py"])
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
    run_writes.disk_written([root / "unrelated.txt"])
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


def test_classifying_linked_library_modules_costs_one_walk_per_link_and_no_metadata_walk(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`_MODULES` installs outside the project root, each module file a link into a cache as uv's
    symlink link mode leaves it, are each classified on the disk with one resolution of the
    link's directory and one of its target's directory, and the metadata the editable check scans
    is read with no resolution of its own: a walk of every path a component at a time through
    another reader, or a resolution of each metadata file, costs several times as many lstats."""
    _helper_project(tmp_path, monkeypatch)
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
    root = _helper_project(tmp_path, monkeypatch)
    site = _helper_venv_site(root)
    _helper_local(site, "local")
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
        {"dist:local": _helper_key({"local.py": b"VALUE = 1\n"})}, []
    )
    assert before == (keyed, False, True), before
    assert reads == [], reads
    assert after == before


def test_a_restore_and_a_removal_inside_the_venv_change_the_key_in_the_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the venv inside the project root, a restore of an installed module from the cache,
    then its removal, each noted as the run notes its writes, change the key the next call in
    the same process gives, as the same restore and removal do in a prediction."""
    root = _helper_project(tmp_path, monkeypatch)
    site = _helper_venv_site(root)
    _helper_local(site, "local")
    module = site / "local.py"
    cache_dir = tmp_path / "cache" / "files"
    scratch = tmp_path / "scratch.py"
    scratch.write_bytes(b"VALUE = 2\n")
    record = cache.save_to_cache(scratch, cache_dir, checkout_mode=config.CheckoutMode.COPY)
    stores, objects = _helper_stores(tmp_path)
    keys = functools.partial(
        installed_distributions.distribution_keys,
        {"local": _helper_module(module)},
        [str(site)],
        (),
    )

    found = [keys(foresee=None)]
    _helper_restore(stores, objects, module, b"VALUE = 2\n")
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
            {"dist:local": _helper_key({"local.py": data})}, []
        )
        for data in (b"VALUE = 1\n", b"VALUE = 2\n", None)
    ]
    assert restored, "the cache must restore the module"
    assert found == expected
    assert foreseen == expected[1:]


def test_an_answer_older_than_the_log_of_the_run_s_writes_is_read_again(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An answer read in the venv inside the root is kept across a write of the run that reaches
    none of its paths. Past the most batches the log of the run's writes keeps, it can no longer
    be checked against them, so the next call reads it again: here the module's bytes changed
    with no note, then a stage wrote its output outside the venv once more than the log keeps."""
    root = _helper_project(tmp_path, monkeypatch)
    site = _helper_venv_site(root)
    _helper_local(site, "local")
    output = root / "data" / "out.txt"
    output.parent.mkdir()
    output.write_text("out\n")
    keys = functools.partial(
        installed_distributions.distribution_keys,
        {"local": _helper_module(site / "local.py")},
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
            {"dist:local": _helper_key({"local.py": data})}, []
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
    root = _helper_project(tmp_path, monkeypatch)
    site = _helper_venv_site(root)
    _helper_local(site, "local")
    output = root / "data" / "out.txt"
    output.parent.mkdir()
    output.write_text("out\n")
    keys = functools.partial(
        installed_distributions.distribution_keys,
        {"local": _helper_module(site / "local.py")},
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
            {"dist:local": _helper_key({"local.py": data})}, []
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
    root = _helper_project(tmp_path, monkeypatch)
    site = root / "site-packages"
    metadata = _helper_local(site, "local")
    real = root / "meta" / metadata.name
    real.parent.mkdir()
    metadata.rename(real)
    metadata.symlink_to(real, target_is_directory=True)
    keys = functools.partial(
        installed_distributions.distribution_keys,
        {"local": _helper_module(site / "local.py")},
        [str(site)],
        (),
        foresee=None,
    )

    before = keys()
    (real / "direct_url.json").write_bytes(_EDITABLE_URL)
    run_writes.disk_written([real / "direct_url.json"])
    after = keys()
    installed_distributions.reset()
    fresh = keys()

    keyed = installed_distributions.DistributionKeys(
        {"dist:local": _helper_key({"local.py": b"VALUE = 1\n"})}, []
    )
    unkeyed = installed_distributions.DistributionKeys({}, [])
    assert [before, after, fresh] == [keyed, unkeyed, unkeyed]


def test_a_run_write_at_the_target_of_a_linked_metadata_file_reads_the_install_form_again(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A root install whose `direct_url.json` is a link to a file elsewhere under the root: the
    file is read where the link leads, so a run write at that target, noted at its own path,
    makes the install editable at the next call, with no key, as a fresh read does."""
    root = _helper_project(tmp_path, monkeypatch)
    site = root / "site-packages"
    linked = _helper_local(site, "local") / "direct_url.json"
    target = root / "meta" / "direct_url.json"
    target.parent.mkdir()
    linked.rename(target)
    linked.symlink_to(target)
    keys = functools.partial(
        installed_distributions.distribution_keys,
        {"local": _helper_module(site / "local.py")},
        [str(site)],
        (),
        foresee=None,
    )

    before = keys()
    target.write_bytes(_EDITABLE_URL)
    run_writes.disk_written([target])
    after = keys()
    installed_distributions.reset()
    fresh = keys()

    keyed = installed_distributions.DistributionKeys(
        {"dist:local": _helper_key({"local.py": b"VALUE = 1\n"})}, []
    )
    unkeyed = installed_distributions.DistributionKeys({}, [])
    assert [before, after, fresh] == [keyed, unkeyed, unkeyed]


def test_root_reads_outlive_a_change_of_the_worker_path(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A read at or below the root answers by the disk alone, so a call on another worker path
    (discovery puts the project root first on `sys.path`, a worker does not) reads no file of the
    venv inside the root again, and gives the same keys; an install outside the root is read
    again, once for each path, as before."""
    root = _helper_project(tmp_path, monkeypatch)
    site = _helper_venv_site(root)
    _helper_local(site, "local")
    outside = tmp_path / "outside" / "site-packages"
    outside.mkdir(parents=True)
    _helper_local(outside, "other")
    modules = {
        "local": _helper_module(site / "local.py"),
        "other": _helper_module(outside / "other.py"),
    }

    first = installed_distributions.distribution_keys(
        modules, [str(site), str(outside)], (), foresee=None
    )
    counted = _helper_counted_reads(monkeypatch)
    second = installed_distributions.distribution_keys(
        modules, [str(root), str(site), str(outside)], (), foresee=None
    )

    expected = installed_distributions.DistributionKeys(
        {
            "dist:local": _helper_key({"local.py": b"VALUE = 1\n"}),
            "dist:other": _helper_key({"other.py": b"VALUE = 1\n"}),
        },
        [],
    )
    assert [first, second] == [expected, expected]
    assert [read for read in counted if str(site) in read] == []
    assert any(str(outside) in read for read in counted), counted


def test_another_worker_path_inside_the_root_finds_its_own_installs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What a worker path holds is worked out again for another path, though the reads at or
    below the root are kept: `alpha`, keyed on a path that holds its site directory, gives no key
    on one that holds only another site directory under the root."""
    root = _helper_project(tmp_path, monkeypatch)
    first_site, second_site = root / "first" / "site-packages", root / "second" / "site-packages"
    for site, name in ((first_site, "alpha"), (second_site, "beta")):
        site.mkdir(parents=True)
        _helper_local(site, name)
    keys = functools.partial(
        installed_distributions.distribution_keys,
        {"alpha": _helper_module(first_site / "alpha.py")},
        pivot_dirs=(),
        foresee=None,
    )

    both = keys([str(first_site), str(second_site)])
    second_only = keys([str(second_site)])

    assert [both, second_only] == [
        installed_distributions.DistributionKeys(
            {"dist:alpha": _helper_key({"alpha.py": b"VALUE = 1\n"})}, []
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
    root = _helper_project(tmp_path, monkeypatch)
    site = _helper_venv_site(root)
    for index in range(20):
        installed_dists.index_install_by_hand(
            site, f"idx{index}", {f"idx{index}.py": "VALUE = 1\n"}, cache=None
        )
    _helper_local(site, "local")
    lstats = _helper_counted_lstats(monkeypatch)

    found = installed_distributions.distribution_keys(
        {"local": _helper_module(site / "local.py")}, [str(site)], (), foresee=None
    )

    assert found == installed_distributions.DistributionKeys(
        {"dist:local": _helper_key({"local.py": b"VALUE = 1\n"})}, []
    )
    files = sorted(
        str(site / f"idx{index}-0.1.dist-info" / name)
        for index in range(20)
        for name in ("METADATA", "direct_url.json")
    )
    assert [path for path in lstats if path.endswith(".dist-info")] == []
    assert sorted(path for path in lstats if "/idx" in path) == files


def test_a_parent_name_after_a_link_is_judged_where_the_kernel_opens_the_file(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`project/link/../m.py`, with `link` a link to `site-packages/lib/inner`, opens
    `site-packages/lib/m.py`, a library file, where dropping `link/..` first names the project's
    own `m.py`: the link is followed before the `..`, as the kernel follows it."""
    root = _helper_project(tmp_path, monkeypatch)
    site = tmp_path.resolve() / "site-packages"
    (site / "lib" / "inner").mkdir(parents=True)
    (site / "lib" / "m.py").write_text("VALUE = 1\n")
    (root / "m.py").write_text("VALUE = 2\n")
    (root / "link").symlink_to(site / "lib" / "inner", target_is_directory=True)
    monkeypatch.setattr(sys, "path", [str(site)])
    spelled = f"{root}/link/../m.py"

    found = [
        fingerprint.is_library_file(spelled),
        fingerprint.judged_file(spelled),
        fingerprint.is_library_file(str(root / "m.py")),
    ]

    assert found == [True, str(site / "lib" / "m.py"), False]


def test_with_no_project_the_root_is_looked_for_once_per_working_directory(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no `.pivot` above the working directory, a library caller's reads of the installed
    distributions look for a project once: the next call looks in no directory again."""
    work = tmp_path.resolve() / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setattr(project, "_project_root_cache", None)
    site = tmp_path / "site-packages"
    _helper_local(site, "local")
    keys = functools.partial(
        installed_distributions.distribution_keys,
        {"local": _helper_module(site / "local.py")},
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
    """In one prediction state, `needs_origins` with the project's keyed names, after
    `listed_by_editable`, reads nothing that check read: one scan of the path serves both."""
    root = _helper_project(tmp_path, monkeypatch)
    site = root / "site-packages"
    (_helper_local(site, "editable") / "direct_url.json").write_bytes(_EDITABLE_URL)
    _helper_local(site, "local")
    stores, _objects = _helper_stores(tmp_path)

    counted = _helper_counted_reads(monkeypatch)
    listed = installed_distributions.listed_by_editable(
        str(site / "editable.py"), [str(site)], (), foresee=stores
    )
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
    _helper_project(tmp_path, monkeypatch)
    site = tmp_path / "site-packages"
    metadata = _helper_local(site, "local")
    (metadata / "direct_url.json").unlink()
    (metadata / "direct_url.json").mkdir()
    reader = functools.partial(dict[str, bytes].get, dict[str, bytes]())
    stores = lock.ForeseenStores(
        cache.Published(tmp_path / "objects", read_object=reader), workspace.Foreseen.empty()
    )

    found = installed_distributions.distribution_keys(
        {"local": _helper_module(site / "local.py")}, [str(site)], (), foresee=stores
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
    monkeypatch.setattr(project, "_project_root_cache", None)
    site = tmp_path / "site-packages"
    _helper_local(site, "local")
    monkeypatch.setattr(sys, "path", [str(site)])

    found = api.distribution_key_values("local")

    assert found == [_helper_key({"local.py": b"VALUE = 1\n"})], found
    assert project._project_root_cache is None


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
    root = _helper_project(tmp_path, monkeypatch)
    site = _helper_venv_site(root)
    state_dir = root / ".pivot"
    state_dir.mkdir()
    cache_dir = tmp_path / "cache" / "files"
    scratch = tmp_path / "scratch"
    _helper_local(scratch, "local")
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
        {"dist:local": _helper_key({"local.py": b"VALUE = 1\n"})}, []
    )
    assert [predicted, ran] == [keyed, keyed]
