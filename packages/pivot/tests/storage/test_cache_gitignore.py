"""A cache directory Pivot creates inside the project holds its own ignore file, whichever writer
creates it, and Pivot never writes that file into a directory it did not create.

The rule: the effective cache root gets `<cache>/.gitignore`, holding
`# Pivot cache; never commit it\\n*\\n`, when it lies below the project root and is not the state
directory's own `cache` directory, which the state directory's ignore file covers. Every creator
of the cache root writes it, in the call that creates the root (`config.make_dirs`). A cache that
exists without it gets a warning from `config.get_cache_dir`, which writes nothing.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

import pytest
import yaml

from pivot import config, project
from pivot import state_dir as state_dir_mod
from pivot.storage import listing, lock, naming, workspace
from pivot.types import DirManifestEntry

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable

_CACHE_GITIGNORE = b"# Pivot cache; never commit it\n*\n"
_NO_FILE_WARNING = "has no .gitignore"

_MEMBERS = listing.DirListing(
    files=[DirManifestEntry(relpath="a.txt", hash="0123456789abcdef", size=3, isexec=False)],
    empty_dirs=[],
)


def _helper_project(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, cache_value: str
) -> tuple[pathlib.Path, pathlib.Path]:
    """A project with `core.state_dir: state` and `cache.dir: cache_value`, and no cache yet:
    its root and its cache."""
    root = tmp_path / "project"
    (root / ".pivot").mkdir(parents=True)
    (root / ".pivot" / "config.yaml").write_text(
        yaml.safe_dump({"core": {"state_dir": "state"}, "cache": {"dir": cache_value}})
    )
    monkeypatch.setattr(project, "_project_root_cache", None)
    monkeypatch.chdir(root)
    cache = root / cache_value
    assert not os.path.lexists(cache), "precondition: no cache yet"
    return root, cache


def _helper_store_listing(root: pathlib.Path, cache: pathlib.Path) -> None:
    data = listing.encode(_MEMBERS)
    listing.store_object(cache / "files", listing.digest(data), data)


def _helper_take_naming_lock(root: pathlib.Path, cache: pathlib.Path) -> None:
    with naming.naming_unit(cache, project=(root, root / "state")):
        pass


def _helper_read_older_lock(root: pathlib.Path, cache: pathlib.Path) -> None:
    """Read a lock an older pivot wrote, which stores the listing it holds inline in the cache."""
    stage_lock = lock.StageLock("p/stage", root / "state" / "stages")
    stage_lock.path.parent.mkdir(parents=True)
    older_directory = {
        "key": None,
        "hash": "aaaaaaaaaaaaaaaa",
        "manifest": [dict(file) for file in _MEMBERS["files"]],
        "empty_dirs": [],
    }
    stage_lock.path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 2,
                "code_manifest": {"self:stage": "h"},
                "params": {},
                "deps": [{"producer": "p/a", "key": None, "hash": "0123456789abcdef"}],
                "outs": [older_directory],
            }
        )
    )
    assert stage_lock.read(cache_dir=cache / "files", view=workspace.DISK, foresee=None) is not None


def _helper_warnings_of_get_cache_dir(caplog: pytest.LogCaptureFixture) -> list[str]:
    """Call `config.get_cache_dir` twice in one command's record; the no-file warnings it gave."""
    token = state_dir_mod.begin_invocation(report=True)
    try:
        with caplog.at_level(logging.WARNING):
            config.get_cache_dir()
            config.get_cache_dir()
    finally:
        state_dir_mod.end_invocation(token)
    return [r.getMessage() for r in caplog.records if _NO_FILE_WARNING in r.getMessage()]


_CREATORS = [
    pytest.param(_helper_store_listing, id="store-object"),
    pytest.param(_helper_take_naming_lock, id="naming-unit"),
    pytest.param(_helper_read_older_lock, id="older-lock-read"),
]


@pytest.mark.parametrize("create", _CREATORS)
def test_a_creator_gives_a_new_cache_in_the_project_its_ignore_file(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    create: Callable[[pathlib.Path, pathlib.Path], None],
) -> None:
    root, cache = _helper_project(tmp_path, monkeypatch, "state/objects")

    create(root, cache)

    assert (cache / ".gitignore").read_bytes() == _CACHE_GITIGNORE


@pytest.mark.parametrize(
    "create",
    [
        pytest.param(_helper_store_listing, id="store-object"),
        pytest.param(_helper_take_naming_lock, id="naming-unit"),
    ],
)
def test_a_creator_creates_the_state_directory_the_cache_lies_in_with_its_template(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    create: Callable[[pathlib.Path, pathlib.Path], None],
) -> None:
    """`state/` is missing too, so creating the cache root creates it, with its own ignore file
    first. (An older lock's read needs the state directory before it reads, so it is left out.)"""
    root, cache = _helper_project(tmp_path, monkeypatch, "state/objects")
    assert not os.path.lexists(root / "state"), "precondition: no state directory yet"

    create(root, cache)

    assert (root / "state" / ".gitignore").is_file()


@pytest.mark.parametrize("create", _CREATORS)
def test_a_creator_writes_no_ignore_file_into_a_cache_outside_the_project(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    create: Callable[[pathlib.Path, pathlib.Path], None],
) -> None:
    root, cache = _helper_project(tmp_path, monkeypatch, str(tmp_path / "outside"))

    create(root, cache)

    assert cache.is_dir(), "precondition: the call created the cache"
    assert not os.path.lexists(cache / ".gitignore")


@pytest.mark.parametrize("create", _CREATORS)
def test_a_creator_writes_no_ignore_file_into_a_cache_that_exists(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    create: Callable[[pathlib.Path, pathlib.Path], None],
) -> None:
    """A directory Pivot did not create may hold the user's files; the file would hide them."""
    root, cache = _helper_project(tmp_path, monkeypatch, "work")
    (cache / "projects").mkdir(parents=True)
    (cache / "projects" / "plan.md").write_text("the user's plan\n")

    create(root, cache)

    assert set(os.listdir(cache)) - {"projects"}, "precondition: the call wrote into the cache"
    assert not os.path.lexists(cache / ".gitignore")


def test_make_dirs_gives_the_file_only_to_the_cache_root_it_creates(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Creating a shard below a missing cache creates the root first, with its file; a shard
    below the root that then exists creates nothing more."""
    _, cache = _helper_project(tmp_path, monkeypatch, "objects")

    config.make_dirs(cache / "files" / "ab")
    (cache / ".gitignore").unlink()
    config.make_dirs(cache / "files" / "cd")

    assert (cache / "files" / "cd").is_dir()
    assert not os.path.lexists(cache / ".gitignore")


def test_get_cache_dir_creates_no_cache(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Only a writer that stores into the cache creates it, so `pivot gc` still finds a cache that
    never stored anything missing."""
    _, cache = _helper_project(tmp_path, monkeypatch, "objects")

    assert _helper_warnings_of_get_cache_dir(caplog) == []

    assert not os.path.lexists(cache)


@pytest.mark.parametrize("cache_value", ["objects", ".pivot/objects", "state/objects"])
def test_get_cache_dir_warns_once_about_a_cache_without_its_file_and_writes_nothing(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    cache_value: str,
) -> None:
    _, cache = _helper_project(tmp_path, monkeypatch, cache_value)
    (cache / "files").mkdir(parents=True)

    warnings = _helper_warnings_of_get_cache_dir(caplog)

    assert not os.path.lexists(cache / ".gitignore")
    assert len(warnings) == 1, warnings
    assert str(cache) in warnings[0], warnings[0]
    assert f"echo '*' > {cache / '.gitignore'}" in warnings[0], warnings[0]
    assert "unless another ignore file covers them" in warnings[0], warnings[0]


def test_get_cache_dir_keeps_an_ignore_file_the_user_wrote(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _, cache = _helper_project(tmp_path, monkeypatch, "objects")
    cache.mkdir()
    (cache / ".gitignore").write_bytes(b"files/\n")

    assert _helper_warnings_of_get_cache_dir(caplog) == []

    assert (cache / ".gitignore").read_bytes() == b"files/\n"


@pytest.mark.parametrize(
    "cache_value",
    [
        pytest.param("state/cache", id="the-state-directory-cache"),
        pytest.param("{tmp}/outside", id="outside-the-project"),
    ],
)
def test_get_cache_dir_gives_no_warning_for_a_cache_that_gets_no_file(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    cache_value: str,
) -> None:
    _, cache = _helper_project(tmp_path, monkeypatch, cache_value.format(tmp=tmp_path))
    (cache / "files").mkdir(parents=True)

    assert _helper_warnings_of_get_cache_dir(caplog) == []

    assert not os.path.lexists(cache / ".gitignore")


def test_the_project_root_as_cache_gets_no_file_and_no_warning(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """With the state directory outside the project, `cache.dir: .` makes the project root the
    cache. A `*` file there would hide the whole project from git, so the root is never asked
    for one."""
    root = tmp_path / "project"
    (root / ".pivot").mkdir(parents=True)
    (root / ".pivot" / "config.yaml").write_text(
        yaml.safe_dump({"core": {"state_dir": str(tmp_path / "state")}, "cache": {"dir": "."}})
    )
    monkeypatch.setattr(project, "_project_root_cache", None)
    monkeypatch.chdir(root)

    assert _helper_warnings_of_get_cache_dir(caplog) == []

    assert config.get_cache_dir() == root
    assert not os.path.lexists(root / ".gitignore")


def test_a_linked_state_directory_keeps_its_cache_the_state_cache(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """`.pivot` a symbolic link to a directory in the project: its `cache` is still the state
    directory's own, which the state template beside it covers."""
    root = tmp_path / "project"
    (root / "pivot-state" / "cache" / "files").mkdir(parents=True)
    (root / ".pivot").symlink_to("pivot-state", target_is_directory=True)
    monkeypatch.setattr(project, "_project_root_cache", None)
    monkeypatch.chdir(root)

    assert _helper_warnings_of_get_cache_dir(caplog) == []

    assert config.get_cache_dir() == root / "pivot-state" / "cache"
    assert not os.path.lexists(root / "pivot-state" / "cache" / ".gitignore")


def test_a_linked_state_cache_is_a_cache_of_its_own(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`.pivot/cache` a symbolic link to a directory elsewhere in the project: the state
    template's `/cache/` does not cover the target, so Pivot gives the target its own file when
    it creates it."""
    root = tmp_path / "project"
    (root / ".pivot").mkdir(parents=True)
    (root / ".pivot" / "cache").symlink_to("../store", target_is_directory=True)
    monkeypatch.setattr(project, "_project_root_cache", None)
    monkeypatch.chdir(root)

    _helper_store_listing(root, root / ".pivot" / "cache")

    assert (root / "store" / ".gitignore").read_bytes() == _CACHE_GITIGNORE


@pytest.mark.parametrize(
    "global_config",
    [
        pytest.param("core: [unclosed\n", id="unreadable"),
        pytest.param("core:\n  max_workers: abc\n", id="refused-value"),
    ],
)
def test_make_dirs_keeps_the_state_template_when_the_config_names_no_cache(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, global_config: str
) -> None:
    """A global config that cannot be read, or holds a value Pivot refuses, leaves the cache
    unknown; a directory inside the missing configured state directory still gets that
    directory's template first, as the local `core.state_dir` alone decides."""
    home = tmp_path / "home"
    (home / ".config" / "pivot").mkdir(parents=True)
    (home / ".config" / "pivot" / "config.yaml").write_text(global_config)
    monkeypatch.setenv("HOME", str(home))
    root, _ = _helper_project(tmp_path, monkeypatch, "state/objects")

    config.make_dirs(root / "state" / "plots")

    assert (root / "state" / ".gitignore").is_file()


def test_make_dirs_creates_the_directory_when_the_cache_path_holds_a_nul_byte(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "project"
    (root / ".pivot").mkdir(parents=True)
    (root / ".pivot" / "config.yaml").write_text(yaml.safe_dump({"cache": {"dir": "a\0b"}}))
    monkeypatch.setattr(project, "_project_root_cache", None)
    monkeypatch.chdir(root)

    config.make_dirs(root / ".pivot" / "stages")

    assert (root / ".pivot" / "stages").is_dir()


def test_a_cache_root_this_process_cannot_create_leaves_the_error_to_the_writer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Writing the file is best effort; the writer's own `mkdir` reports why the cache cannot be
    made."""
    if os.geteuid() == 0:
        pytest.skip("root ignores directory permission bits")
    root, cache = _helper_project(tmp_path, monkeypatch, "locked/objects")
    (root / "locked").mkdir()
    (root / "locked").chmod(0o555)

    with pytest.raises(PermissionError):
        config.make_dirs(cache / "files")

    assert not os.path.lexists(cache)
