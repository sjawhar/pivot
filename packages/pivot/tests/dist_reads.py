"""What the in-process tests of installed-distribution reads share: the agreement of a prediction
with the run (`fingerprint/test_installed_distributions_view.py`) and the lifetime of the answers
kept (`fingerprint/test_installed_distributions_memo.py`). A project root, the site directory of a
venv under it, a prediction's stores and the restores it records, a local install laid out by
hand, what `distribution_keys` takes of a module's file, the value of the `dist:` key such
installs give, and the editable check of a linked file on a given worker path. Each test starts
no process."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import xxhash

from pivot import installed_distributions, project, types
from pivot.storage import cache, lock, restore_record, workspace
from tests import installed_dists

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Collection, Mapping, Sequence

    import pytest

# A `direct_url.json` of an editable install.
EDITABLE_URL = b'{"url":"file:///checkout","dir_info":{"editable":true}}'


def project_at(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """A project root at the resolved `tmp_path/project`, which `project.get_project_root` gives."""
    root = tmp_path.resolve() / "project"
    root.mkdir()
    monkeypatch.setattr(project, "_project_root_cache", root)
    return root


def editable_lists(
    file: str,
    path: Sequence[str],
    pivot_dirs: Collection[str],
    *,
    foresee: lock.ForeseenStores | None,
) -> bool:
    """Whether an editable install's RECORD in the site directory of `file` lists it, with `path`
    as the worker path and `pivot_dirs` as pivot's directories, through `foresee`
    (`installed_distributions.editable_record_lists`)."""
    reads = installed_distributions.workspace_reads(
        installed_distributions.scope(path, pivot_dirs), foresee=foresee
    )
    return installed_distributions.editable_record_lists(file, reads=reads)


def venv_site(root: pathlib.Path) -> pathlib.Path:
    """The site directory of a venv in `root`, as uv makes `.venv` in a project root."""
    site = root / ".venv" / "lib" / "python3.13" / "site-packages"
    site.mkdir(parents=True)
    return site


def stores(root: pathlib.Path) -> tuple[lock.ForeseenStores, dict[str, bytes]]:
    """Prediction stores before any write, and the objects a download of the run publishes."""
    objects = dict[str, bytes]()
    published = cache.Published(root / "objects", read_object=objects.get)
    return lock.ForeseenStores(published, workspace.Foreseen.empty()), objects


def restore(
    foresee: lock.ForeseenStores, objects: dict[str, bytes], path: pathlib.Path, data: bytes
) -> None:
    """Record a restore of a file holding `data` at `path`, its object published by a download."""
    digest = xxhash.xxh64(data).hexdigest()
    objects[digest] = data
    foresee.published.add_row([digest], {})
    foresee.view.restore(
        path,
        restore_record.Restored(types.FileHash(hash=digest, isexec=False), None, size=len(data)),
    )


def key(*installs: Mapping[str, bytes | None]) -> str:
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


def module(path: pathlib.Path) -> installed_distributions.ReachedModule:
    """What `distribution_keys` takes of a module loaded from the file `path`, a path with no
    link: its origin, and the one place it lies in."""
    return installed_distributions.ReachedModule(("file", str(path)), (str(path),))


def local(site: pathlib.Path, name: str) -> pathlib.Path:
    """Install `name` 0.1, one module `<name>.py` holding `VALUE = 1`, into `site` as from a local
    directory. Returns its `.dist-info` directory."""
    installed_dists.index_install_by_hand(site, name, {f"{name}.py": "VALUE = 1\n"}, cache=None)
    metadata = site / f"{name}-0.1.dist-info"
    (metadata / "direct_url.json").write_bytes(installed_dists.UV_DIRECTORY_URL)
    return metadata
