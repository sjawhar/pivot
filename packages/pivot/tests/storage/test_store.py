# pyright: reportMissingImports=false, reportUnknownVariableType=false, reportUnknownMemberType=false, reportAttributeAccessIssue=false, reportMissingTypeArgument=false, reportAny=false, reportExplicitAny=false, reportUnknownParameterType=false, reportUnknownArgumentType=false, reportUntypedFunctionDecorator=false, reportUnusedParameter=false, reportUnusedCallResult=false
from __future__ import annotations

import errno
import logging
import multiprocessing
import os
import pathlib
import pickle
import stat
import time
from typing import TYPE_CHECKING, cast

import pytest

from pivot import config, exceptions, loaders, types
from pivot.storage import cache, naming, ownership, store, track, workspace
from tests import helpers

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

    from pivot.storage import listing


def _helper_ref(
    producer: str,
    key: str | None,
    tag: types.ArtifactTag,
    fmt: loaders.Writer[object] | loaders.Reader[object] | loaders.Loader[object, object],
) -> types.ArtifactRef:
    return types.ArtifactRef(
        identity=types.ArtifactIdentity(producer=producer, key=key),
        format=fmt,
        python_type=pathlib.Path,
        tag=tag,
    )


def test_workspace_store_round_trip(tmp_path: pathlib.Path) -> None:
    workspace_store = store.WorkspaceStore(
        project_root=tmp_path, pipeline_name="pipe", input_bindings={}
    )
    ref = _helper_ref("stage", None, types.ArtifactTag.DATA, loaders.Text())
    output_path = workspace_store.prepare_output(ref)
    output_path.write_text("hello workspace")

    helpers.commit_output(workspace_store, ref, output_path)
    checkout_path = workspace_store.checkout(ref)

    assert checkout_path.read_text() == "hello workspace"
    assert workspace_store.exists(ref) is True


def test_workspace_store_prepare_output_commit_pattern(tmp_path: pathlib.Path) -> None:
    workspace_store = store.WorkspaceStore(
        project_root=tmp_path, pipeline_name="pipe", input_bindings={}
    )
    ref = _helper_ref("stage", "out", types.ArtifactTag.DATA, loaders.Text())
    output_path = workspace_store.prepare_output(ref)
    output_path.write_text("content")

    output_hash = helpers.commit_output(workspace_store, ref, output_path)
    assert len(output_hash["hash"]) == 16
    assert workspace_store.checkout(ref).read_text() == "content"


def test_workspace_store_commit_and_restore(tmp_path: pathlib.Path) -> None:
    cache_dir = tmp_path / "cache" / "files"
    workspace_store = store.WorkspaceStore(
        project_root=tmp_path,
        pipeline_name="pipe",
        input_bindings={},
        cache_dir=cache_dir,
    )
    ref = _helper_ref("stage", None, types.ArtifactTag.DATA, loaders.Text())
    output_path = workspace_store.prepare_output(ref)
    output_path.write_text("hello cache")

    output_hash = helpers.commit_output(workspace_store, ref, output_path)

    output_path.unlink()
    assert not output_path.exists()

    restored = workspace_store.restore_from_cache(
        ref, output_hash, published=cache.Published(workspace_store.cache_dir)
    )
    assert restored is True
    assert output_path.read_text() == "hello cache"


def _helper_row_downloaded(published: cache.Published, hashed: listing.HashedDirectory) -> None:
    """The run's read of a remote row downloads the directory's listing and its objects."""
    published.add_row(
        [entry["hash"] for entry in hashed["listing"]["files"]],
        {hashed["record"]["hash"]: hashed["listing"]},
    )


def _helper_nothing_downloaded(published: cache.Published, hashed: listing.HashedDirectory) -> None:
    del published, hashed


@pytest.mark.parametrize(
    ("download", "held"),
    [
        pytest.param(_helper_row_downloaded, True, id="a-download-publishes-listing-and-objects"),
        pytest.param(_helper_nothing_downloaded, False, id="nothing-is-downloaded"),
    ],
)
def test_cache_contains_a_directory_whose_listing_only_a_download_publishes(
    tmp_path: pathlib.Path,
    download: Callable[[cache.Published, listing.HashedDirectory], None],
    held: bool,
) -> None:
    """The cache holds neither a directory's listing nor its objects; the run's read of a
    remote row downloads both before the restore, so a prediction's model of those downloads
    finds the directory restorable from the cache, as the run's restore finds it. With nothing
    downloaded, it is not."""
    source = tmp_path / "source"
    (source / "sub").mkdir(parents=True)
    (source / "a.txt").write_text("a")
    (source / "sub" / "b.txt").write_text("b")
    hashed = cache.hash_directory(source, view=workspace.DISK, published=None)
    cache_dir = tmp_path / "cache" / "files"
    cache_dir.mkdir(parents=True)
    workspace_store = store.WorkspaceStore(
        project_root=tmp_path, pipeline_name="pipe", input_bindings={}, cache_dir=cache_dir
    )
    published = cache.Published(cache_dir)
    download(published, hashed)
    ref = _helper_ref("stage", None, types.ArtifactTag.DATA, loaders.Text())

    assert workspace_store.cache_contains(ref, hashed["record"], None, published) is held


def test_workspace_store_keeps_a_tracked_file_that_lands_during_restore_staging(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run-cache restore refuses a user file and sidecar that land while its directory
    replacement is staged."""
    workspace_store = store.WorkspaceStore(
        project_root=tmp_path,
        pipeline_name="pipe",
        input_bindings={},
        cache_dir=tmp_path / "cache" / "files",
        checkout_modes=[config.CheckoutMode.COPY],
    )
    ref = _helper_ref("stage", None, types.ArtifactTag.DIRECTORY, loaders.PathOnly())
    output_path = workspace_store.prepare_output(ref)
    (output_path / "cached.txt").write_text("cached")
    output_hash = helpers.commit_output(workspace_store, ref, output_path)
    cache.remove_output(output_path)

    original_checkout = cache._checkout_with_fallback
    landed = False

    def stage_then_copy_user_file(
        path: pathlib.Path,
        cache_path: pathlib.Path,
        checkout_modes: list[cache.CheckoutMode],
        *,
        executable: bool,
        staging_path: pathlib.Path | None = None,
        keep_existing_copy: bool = False,
        display_path: pathlib.Path | None = None,
        before_swap: Callable[[pathlib.Path], None] | None = None,
        cache_root: cache.CacheRoot | None = None,
    ) -> os.stat_result:
        nonlocal landed
        staged = original_checkout(
            path,
            cache_path,
            checkout_modes,
            executable=executable,
            staging_path=staging_path,
            keep_existing_copy=keep_existing_copy,
            display_path=display_path,
            before_swap=before_swap,
            cache_root=cache_root,
        )
        if not landed:
            output_path.mkdir()
            user_file = output_path / "user.txt"
            user_file.write_text("user bytes")
            track.write_pvt_file(
                track.get_pvt_path(user_file),
                track.PvtData(path="user.txt", hash="0123456789abcdef", size=10),
            )
            landed = True
        return staged

    monkeypatch.setattr(cache, "_checkout_with_fallback", stage_then_copy_user_file)

    with pytest.raises(exceptions.OutputOwnershipError, match="user.txt.pvt"):
        workspace_store.restore_from_cache(
            ref, output_hash, published=cache.Published(workspace_store.cache_dir)
        )

    assert landed
    assert (output_path / "user.txt").read_text() == "user bytes"
    assert track.get_pvt_path(output_path / "user.txt").is_file()


def test_workspace_store_names_a_late_tracked_file_before_the_stage_writer_runs(
    tmp_path: pathlib.Path,
) -> None:
    """The check after preparing a forced run's output uses the forced-restore refusal, naming
    the copied sidecar and target instead of letting the stage writer report a directory error."""
    workspace_store = store.WorkspaceStore(
        project_root=tmp_path,
        pipeline_name="pipe",
        input_bindings={},
        cache_dir=tmp_path / "cache" / "files",
    )
    ref = _helper_ref("stage", None, types.ArtifactTag.DIRECTORY, loaders.PathOnly())
    output_path = workspace_store.prepare_output(ref)
    user_file = output_path / "user.txt"
    user_file.write_text("user bytes")
    track.write_pvt_file(
        track.get_pvt_path(user_file),
        track.PvtData(path="user.txt", hash="0123456789abcdef", size=10),
    )

    with pytest.raises(exceptions.OutputOwnershipError) as error:
        workspace_store.refuse_output_replacement_at_write(ref)

    message = str(error.value)
    assert "user.txt.pvt" in message
    assert "data/stage" in message


def _copy_user_file(user_file: pathlib.Path) -> None:
    """Copy a user's tracked file and its sidecar to ``user_file``, as a user would by hand."""
    user_file.write_text("user bytes")
    track.write_pvt_file(
        track.get_pvt_path(user_file),
        track.PvtData(path=user_file.name, hash="0123456789abcdef", size=10),
    )


def _copy_user_file_after_the_first_check(
    monkeypatch: pytest.MonkeyPatch, workspace_store: store.WorkspaceStore, user_file: pathlib.Path
) -> None:
    """Copy a user's tracked file and sidecar to ``user_file`` right after prepare_output's first
    ownership check returns, before the old output is removed."""
    first_check = workspace_store.refuse_output_replacements

    def check_then_copy_user_file(
        refs: Iterable[types.ArtifactRef],
        claims: ownership.StageClaims | None = None,
        returned: Mapping[types.ArtifactRef, ownership.StageMembers] | None = None,
    ) -> None:
        first_check(refs, claims, returned)
        _copy_user_file(user_file)

    monkeypatch.setattr(workspace_store, "refuse_output_replacements", check_then_copy_user_file)


def _helper_backups(directory: pathlib.Path) -> list[pathlib.Path]:
    return sorted(directory.glob(f"{cache._BACKUP_TEMP_PREFIX}*"))


def _helper_stage_files(output_path: pathlib.Path) -> None:
    for index in range(3):
        (output_path / f"f{index}.txt").write_text(f"stage {index}")


def test_workspace_store_keeps_a_tracked_file_copied_in_after_the_prepare_check(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A user file and sidecar copied into a directory output after prepare_output's first check,
    before the old output is removed, are found once the output is renamed aside: the store
    refuses naming them and the output, and puts them back with the output, never deleted."""
    workspace_store = store.WorkspaceStore(
        project_root=tmp_path,
        pipeline_name="pipe",
        input_bindings={},
        cache_dir=tmp_path / "cache" / "files",
    )
    ref = _helper_ref("stage", None, types.ArtifactTag.DIRECTORY, loaders.PathOnly())
    output_path = workspace_store.prepare_output(ref)
    _helper_stage_files(output_path)
    user_file = output_path / "user.txt"
    _copy_user_file_after_the_first_check(monkeypatch, workspace_store, user_file)

    refusal: exceptions.OutputOwnershipError | None = None
    try:
        workspace_store.prepare_output(ref)
    except exceptions.OutputOwnershipError as error:
        refusal = error

    left = sorted(path.name for path in output_path.iterdir()) if output_path.is_dir() else []
    assert user_file.is_file(), f"the user file was deleted; the output holds {left}"
    assert track.get_pvt_path(user_file).is_file(), f"the sidecar was deleted; output: {left}"
    assert user_file.read_text() == "user bytes"
    assert refusal is not None
    message = str(refusal)
    assert "user.txt.pvt" in message
    assert "data/stage" in message
    assert left == ["f0.txt", "f1.txt", "f2.txt", "user.txt", "user.txt.pvt"]
    assert _helper_backups(output_path.parent) == []


def test_workspace_store_keeps_a_tracked_file_moved_over_a_file_output_after_the_check(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file output is checked again in place, just before it is unlinked: a user's tracked file
    written over it, with its sidecar beside it, after prepare_output's first check is found
    there, refused, and kept at the output's path."""
    workspace_store = store.WorkspaceStore(tmp_path, "pipe", {})
    ref = _helper_ref("stage", None, types.ArtifactTag.DATA, loaders.Text())
    output_path = workspace_store.prepare_output(ref)
    output_path.write_text("stage")
    _copy_user_file_after_the_first_check(monkeypatch, workspace_store, output_path)

    with pytest.raises(exceptions.OutputOwnershipError, match=r"data/stage\.txt\.pvt"):
        workspace_store.prepare_output(ref)

    assert output_path.read_text() == "user bytes"
    assert track.get_pvt_path(output_path).is_file()
    assert sorted(path.name for path in output_path.parent.iterdir()) == [
        "stage.txt",
        "stage.txt.pvt",
    ]


def _record_renames(monkeypatch: pytest.MonkeyPatch) -> list[tuple[pathlib.Path, pathlib.Path]]:
    """Record every ``pathlib.Path.rename`` from now on, and let each one go ahead."""
    original_rename = pathlib.Path.rename
    renames = list[tuple[pathlib.Path, pathlib.Path]]()

    def rename(source: pathlib.Path, target: pathlib.Path) -> pathlib.Path:
        renames.append((source, pathlib.Path(target)))
        return original_rename(source, target)

    monkeypatch.setattr(pathlib.Path, "rename", rename)
    return renames


def test_prepare_output_unlinks_a_file_output_without_renaming_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file output is checked in place and unlinked, never renamed aside: on overlayfs,
    renaming a file on the lower layer first copies all of it into the writable layer. Under the
    restore lock no backup is made either."""
    workspace_store = store.WorkspaceStore(tmp_path, "pipe", {})
    ref = _helper_ref("stage", None, types.ArtifactTag.DATA, loaders.Text())
    output_path = workspace_store.prepare_output(ref)
    output_path.write_text("stage")
    renames = _record_renames(monkeypatch)

    assert workspace_store.prepare_output(ref, state_dir=tmp_path / ".pivot") == output_path

    assert renames == []
    assert not output_path.exists()
    assert _helper_backups(output_path.parent) == []


def test_prepare_output_never_removes_a_directory_that_takes_a_file_outputs_path(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A directory a user puts at a file output's path right after its in-place check is not
    removed: the unlink fails on it, the stage write fails, and the directory keeps its files."""
    workspace_store = store.WorkspaceStore(tmp_path, "pipe", {})
    ref = _helper_ref("stage", None, types.ArtifactTag.DATA, loaders.Text())
    output_path = workspace_store.prepare_output(ref)
    output_path.write_text("stage")
    original_check = ownership.swap_refusal

    def check_then_replace_with_a_directory(
        project_root: pathlib.Path, target: ownership.ForcedRestore, entry: pathlib.Path
    ) -> exceptions.OutputOwnershipError | None:
        refusal = original_check(project_root, target, entry)
        output_path.unlink()
        output_path.mkdir()
        _copy_user_file(output_path / "user.txt")
        return refusal

    monkeypatch.setattr(ownership, "swap_refusal", check_then_replace_with_a_directory)

    with pytest.raises(IsADirectoryError):
        workspace_store.prepare_output(ref)

    assert sorted(path.name for path in output_path.iterdir()) == ["user.txt", "user.txt.pvt"]


def test_workspace_store_puts_the_output_back_when_its_removal_fails(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When removing the renamed-aside output fails with no user file in it (here a file added to
    it through an open handle after its check), the output goes back to its path and the
    removal's own error propagates."""
    workspace_store = store.WorkspaceStore(
        project_root=tmp_path, pipeline_name="pipe", input_bindings={}
    )
    ref = _helper_ref("stage", None, types.ArtifactTag.DIRECTORY, loaders.PathOnly())
    output_path = workspace_store.prepare_output(ref)
    (output_path / "f0.txt").write_text("stage")
    original_unlink = os.unlink
    landed = list[pathlib.Path]()

    def unlink_after_a_stray_file_lands(
        path: str | bytes | os.PathLike[str] | os.PathLike[bytes], *, dir_fd: int | None = None
    ) -> None:
        if not landed:
            # shutil.rmtree has listed the backup: a file added to it now fails its rmdir
            (backup,) = _helper_backups(output_path.parent)
            landed.append(backup)
            (backup / "stray.txt").write_text("stray")
        original_unlink(path, dir_fd=dir_fd)

    monkeypatch.setattr(os, "unlink", unlink_after_a_stray_file_lands)

    with pytest.raises(OSError, match="Directory not empty") as error:
        workspace_store.prepare_output(ref)

    assert len(landed) == 1
    # The restore token's backup name: the next directory restore of the path checks a killed
    # run's backup before removing it (cache._cleanup_fresh_restore_orphans)
    assert landed[0].name.startswith(
        f"{cache._BACKUP_TEMP_PREFIX}{cache._restore_target_token(output_path)}."
    )
    assert error.value.errno == errno.ENOTEMPTY
    assert (output_path / "stray.txt").read_text() == "stray"
    assert _helper_backups(output_path.parent) == []


def test_prepare_output_clears_a_directory_output_in_a_read_only_parent(
    tmp_path: pathlib.Path,
) -> None:
    """Renaming the old output aside makes a read-only parent writable, as removing it did."""
    workspace_store = store.WorkspaceStore(tmp_path, "pipe", {})
    ref = _helper_ref("stage", None, types.ArtifactTag.DIRECTORY, loaders.PathOnly())
    output_path = workspace_store.prepare_output(ref)
    (output_path / "old.txt").write_text("old")
    parent_mode = output_path.parent.stat().st_mode
    os.chmod(output_path.parent, stat.S_IRUSR | stat.S_IXUSR)
    try:
        result = workspace_store.prepare_output(ref)
    finally:
        os.chmod(output_path.parent, parent_mode)

    assert result == output_path
    assert list(output_path.iterdir()) == []


def _rename_failing_aside(monkeypatch: pytest.MonkeyPatch, error_number: int) -> list[pathlib.Path]:
    """Make every rename to a backup name fail with ``error_number``, as overlayfs with
    redirect_dir off fails a directory on its lower layer with EXDEV; return the entries refused."""
    original_rename = pathlib.Path.rename
    refused = list[pathlib.Path]()

    def rename(source: pathlib.Path, target: pathlib.Path) -> pathlib.Path:
        if pathlib.Path(target).name.startswith(cache._BACKUP_TEMP_PREFIX):
            refused.append(source)
            raise OSError(error_number, os.strerror(error_number), str(source), str(target))
        return original_rename(source, target)

    monkeypatch.setattr(pathlib.Path, "rename", rename)
    return refused


@pytest.mark.parametrize("error_number", [errno.EXDEV, errno.ENOTSUP], ids=["EXDEV", "ENOTSUP"])
def test_prepare_output_clears_an_output_it_cannot_rename_aside(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, error_number: int
) -> None:
    """Where the filesystem cannot rename the old output aside, prepare_output checks it in place
    and removes it, rather than fail every stage with an existing directory output."""
    workspace_store = store.WorkspaceStore(tmp_path, "pipe", {})
    ref = _helper_ref("stage", None, types.ArtifactTag.DIRECTORY, loaders.PathOnly())
    output_path = workspace_store.prepare_output(ref)
    _helper_stage_files(output_path)
    refused = _rename_failing_aside(monkeypatch, error_number)

    assert workspace_store.prepare_output(ref) == output_path

    assert refused == [output_path]
    assert list(output_path.iterdir()) == []
    assert _helper_backups(output_path.parent) == []


def test_prepare_output_refuses_a_tracked_file_in_an_output_it_cannot_rename_aside(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The check made in place of the rename still finds a user file and sidecar copied into the
    output after the first check, refuses naming them, and removes nothing."""
    workspace_store = store.WorkspaceStore(tmp_path, "pipe", {})
    ref = _helper_ref("stage", None, types.ArtifactTag.DIRECTORY, loaders.PathOnly())
    output_path = workspace_store.prepare_output(ref)
    _helper_stage_files(output_path)
    _copy_user_file_after_the_first_check(monkeypatch, workspace_store, output_path / "user.txt")
    refused = _rename_failing_aside(monkeypatch, errno.EXDEV)

    with pytest.raises(exceptions.OutputOwnershipError, match=r"user\.txt\.pvt"):
        workspace_store.prepare_output(ref)

    assert refused == [output_path]
    assert sorted(path.name for path in output_path.iterdir()) == [
        "f0.txt",
        "f1.txt",
        "f2.txt",
        "user.txt",
        "user.txt.pvt",
    ]


def test_prepare_output_fails_on_any_other_rename_error_and_keeps_the_output(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only a filesystem that cannot rename the entry gets the in-place removal: any other rename
    error (EBUSY: the output is a mount point) fails before anything is removed."""
    workspace_store = store.WorkspaceStore(tmp_path, "pipe", {})
    ref = _helper_ref("stage", None, types.ArtifactTag.DIRECTORY, loaders.PathOnly())
    output_path = workspace_store.prepare_output(ref)
    _helper_stage_files(output_path)
    _ = _rename_failing_aside(monkeypatch, errno.EBUSY)

    with pytest.raises(OSError) as error:
        workspace_store.prepare_output(ref)

    assert error.value.errno == errno.EBUSY
    assert sorted(path.name for path in output_path.iterdir()) == ["f0.txt", "f1.txt", "f2.txt"]


def _helper_cached_directory_output(
    workspace_store: store.WorkspaceStore, ref: types.ArtifactRef
) -> tuple[pathlib.Path, types.HashInfo]:
    """A committed directory output whose workspace copy then changed: a restore replaces it."""
    output_path = workspace_store.prepare_output(ref)
    (output_path / "cached.txt").write_text("cached")
    output_hash = helpers.commit_output(workspace_store, ref, output_path)
    (output_path / "cached.txt").write_text("changed")
    (output_path / "extra.txt").write_text("extra")
    return output_path, output_hash


def test_workspace_store_restores_over_a_directory_it_cannot_rename_aside(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A restore's swap over a directory the filesystem cannot rename aside (a forced checkout on
    overlayfs) checks it in place, removes it, and puts the restored directory there."""
    workspace_store = store.WorkspaceStore(
        tmp_path,
        "pipe",
        {},
        cache_dir=tmp_path / "cache" / "files",
        checkout_modes=[config.CheckoutMode.COPY],
    )
    ref = _helper_ref("stage", None, types.ArtifactTag.DIRECTORY, loaders.PathOnly())
    output_path, output_hash = _helper_cached_directory_output(workspace_store, ref)
    refused = _rename_failing_aside(monkeypatch, errno.EXDEV)

    assert (
        workspace_store.restore_from_cache(
            ref, output_hash, published=cache.Published(workspace_store.cache_dir)
        )
        is True
    )

    assert refused == [output_path]
    assert sorted(path.name for path in output_path.iterdir()) == ["cached.txt"]
    assert (output_path / "cached.txt").read_text() == "cached"
    assert _helper_backups(output_path.parent) == []


def test_workspace_store_restore_refuses_a_tracked_file_in_a_directory_it_cannot_rename_aside(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The swap's check made in place of the rename finds a user file and sidecar copied into
    the output while its replacement was built, refuses naming them, and removes nothing."""
    workspace_store = store.WorkspaceStore(
        tmp_path,
        "pipe",
        {},
        cache_dir=tmp_path / "cache" / "files",
        checkout_modes=[config.CheckoutMode.COPY],
    )
    ref = _helper_ref("stage", None, types.ArtifactTag.DIRECTORY, loaders.PathOnly())
    output_path, output_hash = _helper_cached_directory_output(workspace_store, ref)
    original_checkout = cache._checkout_with_fallback

    def stage_then_copy_user_file(
        path: pathlib.Path,
        cache_path: pathlib.Path,
        checkout_modes: list[cache.CheckoutMode],
        *,
        executable: bool,
        staging_path: pathlib.Path | None = None,
        keep_existing_copy: bool = False,
        display_path: pathlib.Path | None = None,
        before_swap: Callable[[pathlib.Path], None] | None = None,
        cache_root: cache.CacheRoot | None = None,
    ) -> os.stat_result:
        staged = original_checkout(
            path,
            cache_path,
            checkout_modes,
            executable=executable,
            staging_path=staging_path,
            keep_existing_copy=keep_existing_copy,
            display_path=display_path,
            before_swap=before_swap,
            cache_root=cache_root,
        )
        if not (output_path / "user.txt").exists():
            _copy_user_file(output_path / "user.txt")
        return staged

    monkeypatch.setattr(cache, "_checkout_with_fallback", stage_then_copy_user_file)
    refused = _rename_failing_aside(monkeypatch, errno.EXDEV)

    with pytest.raises(exceptions.OutputOwnershipError, match=r"user\.txt\.pvt"):
        workspace_store.restore_from_cache(
            ref, output_hash, published=cache.Published(workspace_store.cache_dir)
        )

    assert refused == [output_path]
    assert sorted(path.name for path in output_path.iterdir()) == [
        "cached.txt",
        "extra.txt",
        "user.txt",
        "user.txt.pvt",
    ]
    assert (output_path / "user.txt").read_text() == "user bytes"


_DIRECTORY_REF = _helper_ref("stage", None, types.ArtifactTag.DIRECTORY, loaders.PathOnly())


def _helper_prepare_output_killed_after_its_rename(
    project_root: pathlib.Path, state_dir: pathlib.Path
) -> None:
    """Run in a child process: a stage write killed the moment it renamed the old output aside."""
    original_rename = pathlib.Path.rename

    def rename_and_die(source: pathlib.Path, target: pathlib.Path) -> pathlib.Path:
        result = original_rename(source, target)
        if pathlib.Path(target).name.startswith(cache._BACKUP_TEMP_PREFIX):
            os._exit(73)
        return result

    pathlib.Path.rename = rename_and_die
    workspace_store = store.WorkspaceStore(project_root, "pipe", {})
    workspace_store.prepare_output(_DIRECTORY_REF, state_dir=state_dir)


def _helper_killed_stage_write(
    project_root: pathlib.Path, state_dir: pathlib.Path
) -> tuple[pathlib.Path, pathlib.Path]:
    """Write an old directory output, then kill a stage write of it right after it renamed the
    output aside; return the output's path and the backup the killed write left."""
    output_path = store.WorkspaceStore(project_root, "pipe", {}).prepare_output(
        _DIRECTORY_REF, state_dir=state_dir
    )
    (output_path / "old.txt").write_text("old")
    process = multiprocessing.get_context("spawn").Process(
        target=_helper_prepare_output_killed_after_its_rename, args=(project_root, state_dir)
    )
    process.start()
    process.join(timeout=60)
    assert process.exitcode == 73
    assert not output_path.exists()
    (backup,) = _helper_backups(output_path.parent)
    token = cache._restore_target_token(output_path)
    assert backup.name == f"{cache._BACKUP_TEMP_PREFIX}{token}.old"
    return output_path, backup


def test_prepare_output_removes_the_backup_a_killed_stage_write_left(
    tmp_path: pathlib.Path,
) -> None:
    """A stage write killed between renaming its old directory output aside and removing it
    leaves the output beside its path. The next stage write of that path, under its restore lock,
    checks that backup, finds no user file, and removes it, even though nothing is at the path."""
    state_dir = tmp_path / ".pivot"
    output_path, _ = _helper_killed_stage_write(tmp_path, state_dir)
    workspace_store = store.WorkspaceStore(tmp_path, "pipe", {})

    assert workspace_store.prepare_output(_DIRECTORY_REF, state_dir=state_dir) == output_path

    assert _helper_backups(output_path.parent) == []


def test_prepare_output_keeps_a_killed_stage_writes_backup_that_holds_a_user_file(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A user's tracked file in that backup (copied into the output just before the killed write
    renamed it aside) keeps the backup, with a warning naming the sidecar; the stage write still
    clears its path, through another backup it removes."""
    state_dir = tmp_path / ".pivot"
    output_path, backup = _helper_killed_stage_write(tmp_path, state_dir)
    _copy_user_file(backup / "user.txt")
    output_path.mkdir()
    (output_path / "new.txt").write_text("a later run's file")
    workspace_store = store.WorkspaceStore(tmp_path, "pipe", {})

    with caplog.at_level(logging.WARNING, logger="pivot.storage.cache"):
        assert workspace_store.prepare_output(_DIRECTORY_REF, state_dir=state_dir) == output_path

    assert list(output_path.iterdir()) == []
    assert _helper_backups(output_path.parent) == [backup]
    assert sorted(path.name for path in backup.iterdir()) == ["old.txt", "user.txt", "user.txt.pvt"]
    assert "Keeping interrupted restore backup" in caplog.text
    assert "user.txt.pvt" in caplog.text


def test_workspace_store_restore_records_pvt_members_before_writing_them(
    tmp_path: pathlib.Path,
) -> None:
    """A restore of a hash no lock records (a run-cache restore) records each `*.pvt` member it
    writes, with the content it will hold, after the ownership check and before it writes
    anything."""
    workspace_store = store.WorkspaceStore(
        project_root=tmp_path,
        pipeline_name="pipe",
        input_bindings={},
        cache_dir=tmp_path / "cache" / "files",
    )
    ref = _helper_ref("stage", None, types.ArtifactTag.DIRECTORY, loaders.Text())
    output_path = workspace_store.prepare_output(ref)
    notes = output_path / "notes.pvt"
    notes.write_text("stage notes")
    (output_path / "value.txt").write_text("v")
    output_hash = helpers.commit_output(
        workspace_store, ref, output_path, written={ownership.normalized(notes): frozenset[str]()}
    )
    cache.remove_output(output_path)
    recorded = list[dict[pathlib.Path, str]]()

    def record(members: Mapping[pathlib.Path, str]) -> None:
        assert not output_path.exists()
        recorded.append(dict(members))

    claims = ownership.StageClaims(
        locked={},
        no_commit={},
        recorder=record,
        cache_dir=None,
        published=cache.Published(None),
        view=workspace.DISK,
    )
    assert (
        workspace_store.restore_from_cache(
            ref, output_hash, claims=claims, published=cache.Published(workspace_store.cache_dir)
        )
        is True
    )

    assert recorded == [{ownership.normalized(notes): cache.hash_file(notes)[0]}]
    assert notes.read_text() == "stage notes"


def test_workspace_store_pickle_round_trip(tmp_path: pathlib.Path) -> None:
    workspace_store = store.WorkspaceStore(
        project_root=tmp_path, pipeline_name="pipe", input_bindings={}
    )
    ref = _helper_ref("stage", None, types.ArtifactTag.DATA, loaders.Text())
    output_path = workspace_store.prepare_output(ref)
    output_path.write_text("pickle workspace")
    helpers.commit_output(workspace_store, ref, output_path)

    restored = pickle.loads(pickle.dumps(workspace_store))
    assert restored.checkout(ref).read_text() == "pickle workspace"


@pytest.mark.parametrize(
    ("tag", "key", "expected"),
    [
        pytest.param(
            types.ArtifactTag.DATA,
            None,
            "data/stage.txt",
            id="data-single",
        ),
        pytest.param(
            types.ArtifactTag.DATA,
            "out",
            "data/stage/out.txt",
            id="data-multi",
        ),
        pytest.param(
            types.ArtifactTag.METRIC,
            "score",
            "metrics/stage/score.json",
            id="metric",
        ),
        pytest.param(
            types.ArtifactTag.PLOT,
            "loss",
            "plots/stage/loss.png",
            id="plot",
        ),
        pytest.param(
            types.ArtifactTag.DIRECTORY,
            "dir",
            "data/stage/dir",
            id="directory",
        ),
    ],
)
def test_workspace_store_path_resolution(
    tmp_path: pathlib.Path,
    tag: types.ArtifactTag,
    key: str | None,
    expected: str,
) -> None:
    fmt: loaders.Writer[object] | loaders.Reader[object] | loaders.Loader[object, object]
    if tag == types.ArtifactTag.METRIC:
        fmt = cast("loaders.Writer[object]", loaders.JSON[dict[str, object]]())
    elif tag == types.ArtifactTag.PLOT:
        fmt = cast("loaders.Writer[object]", loaders.MatplotlibFigure())
    elif tag == types.ArtifactTag.DIRECTORY:
        fmt = cast("loaders.Reader[object]", loaders.PathOnly())
    else:
        fmt = cast("loaders.Writer[object]", loaders.Text())

    workspace_store = store.WorkspaceStore(
        project_root=tmp_path, pipeline_name="pipe", input_bindings={}
    )
    ref = _helper_ref("stage", key, tag, fmt)

    resolved = workspace_store.prepare_output(ref)
    assert resolved == tmp_path / expected


def test_workspace_store_input_bindings(tmp_path: pathlib.Path) -> None:
    workspace_store = store.WorkspaceStore(
        project_root=tmp_path,
        pipeline_name="pipe",
        input_bindings={"custom": "data/external/custom.csv"},
    )
    custom_ref = _helper_ref("custom", None, types.ArtifactTag.INPUT, loaders.Text())
    default_ref = _helper_ref("rawdata", None, types.ArtifactTag.INPUT, loaders.Text())

    assert workspace_store.checkout(custom_ref) == tmp_path / "data/external/custom.csv"
    assert workspace_store.checkout(default_ref) == tmp_path / "data/raw/rawdata"


def test_workspace_store_collision_detection(tmp_path: pathlib.Path) -> None:
    workspace_store = store.WorkspaceStore(
        project_root=tmp_path,
        pipeline_name="pipe",
        input_bindings={"foo": "data/raw/bar"},
    )
    foo_ref = _helper_ref("foo", None, types.ArtifactTag.INPUT, loaders.Text())
    bar_ref = _helper_ref("bar", None, types.ArtifactTag.INPUT, loaders.Text())

    _ = workspace_store.checkout(foo_ref)
    with pytest.raises(ValueError, match="Collision"):
        _ = workspace_store.checkout(bar_ref)


def test_workspace_store_resolves_external_input(tmp_path: pathlib.Path) -> None:
    (tmp_path / "data" / "external").mkdir(parents=True)
    (tmp_path / "data" / "external" / "ext.jsonl").write_text("[]")

    workspace_store = store.WorkspaceStore(
        project_root=tmp_path,
        pipeline_name="test",
        input_bindings={"ext.jsonl": "data/external/ext.jsonl"},
    )
    ref = types.ArtifactRef(
        identity=types.ArtifactIdentity("ext.jsonl", None),
        format=loaders.DataFrameJSONL(),
        python_type=list,
        tag=types.ArtifactTag.INPUT,
    )

    assert workspace_store.exists(ref)


def test_store_spec_round_trip(tmp_path: pathlib.Path) -> None:
    spec: store.StoreSpec = {
        "cache_dir": str(tmp_path / "cache"),
        "project_root": str(tmp_path),
        "pipeline_name": "pipe",
        "input_bindings": {"raw": "data/raw/raw"},
        "checkout_modes": [config.CheckoutMode.COPY],
    }

    round_trip = pickle.loads(pickle.dumps(spec))
    rebuilt = store.store_from_spec(round_trip)
    assert isinstance(rebuilt, store.WorkspaceStore)


def test_prepare_output_unlinks_readonly_cas_hardlink(tmp_path: pathlib.Path) -> None:
    ws = store.WorkspaceStore(tmp_path, "pipe", {})
    ref = _helper_ref("pipe/stage", None, types.ArtifactTag.DATA, loaders.YAML())

    output_path = ws._resolve_output_path(ref)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("old cached data")
    os.chmod(output_path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    assert not os.access(output_path, os.W_OK)

    result = ws.prepare_output(ref)
    assert result == output_path
    assert not output_path.exists(), "prepare_output should unlink read-only file"


def test_workspace_store_refuses_an_output_resolving_outside_project(
    tmp_path: pathlib.Path,
) -> None:
    workspace_store = store.WorkspaceStore(tmp_path, "pipe", {})
    sentinel = tmp_path.parent / f"{tmp_path.name}-sentinel.txt"
    sentinel.write_text("PRESERVE")
    ref = _helper_ref(
        "pipe/stage",
        str(sentinel),
        types.ArtifactTag.DATA,
        loaders.Text(),
    )

    with pytest.raises(ValueError, match="outside project root"):
        workspace_store.prepare_output(ref)

    assert sentinel.read_text() == "PRESERVE"


def test_resolve_output_path_uses_prefixed_producer(tmp_path: pathlib.Path) -> None:
    ws = store.WorkspaceStore(tmp_path, "ignored", {})
    ref = types.ArtifactRef(
        identity=types.ArtifactIdentity(producer="horizon/train", key="output"),
        format=loaders.CSV(),
        python_type=pathlib.Path,
        tag=types.ArtifactTag.DATA,
    )
    path = ws._resolve_output_path(ref)
    assert path == tmp_path / "data" / "horizon" / "train" / "output.csv"
    assert "ignored" not in str(path)  # pipeline_name should not appear


def test_output_identities_by_path_maps_display_paths_to_identities(
    tmp_path: pathlib.Path,
) -> None:
    ws = store.WorkspaceStore(tmp_path, "pipe", {})
    single = _helper_ref("smoke/total", None, types.ArtifactTag.DATA, loaders.YAML())
    keyed = _helper_ref("smoke/train", "model", types.ArtifactTag.DATA, loaders.CSV())
    metric = _helper_ref("smoke/train", "score", types.ArtifactTag.METRIC, loaders.JSON())

    mapping = ws.output_identities_by_path([single, keyed, metric])

    assert mapping == {
        "data/smoke/total.yaml": single.identity,
        "data/smoke/train/model.csv": keyed.identity,
        "metrics/smoke/train/score.json": metric.identity,
    }


@pytest.mark.parametrize("mode", list(config.CheckoutMode))
def test_workspace_store_refuses_replacing_tracked_file_inside_directory_output(
    tmp_path: pathlib.Path, mode: config.CheckoutMode
) -> None:
    """Writing, restoring or committing a directory output leaves a tracked child and its
    sidecar where they are, in every checkout mode."""
    output_ref = _helper_ref(
        "b/tree",
        None,
        types.ArtifactTag.DIRECTORY,
        cast("loaders.Reader[object]", loaders.PathOnly()),
    )
    workspace_store = store.WorkspaceStore(
        project_root=tmp_path,
        pipeline_name="b",
        input_bindings={},
        cache_dir=tmp_path / "cache" / "files",
        checkout_modes=[mode],
    )
    output_path = workspace_store.prepare_output(output_ref)
    (output_path / "generated.txt").write_text("generated")
    output_hash = helpers.commit_output(workspace_store, output_ref, output_path)
    cache.remove_output(output_path)
    tracked_path = output_path / "saved.txt"
    tracked_path.parent.mkdir(parents=True)
    tracked_path.write_text("user input")
    sidecar_path = track.get_pvt_path(tracked_path)
    track.write_pvt_file(
        sidecar_path,
        track.PvtData(path="saved.txt", hash="abc1230000000000", size=10),
    )

    with pytest.raises(exceptions.PivotError, match="user-owned"):
        workspace_store.restore_from_cache(
            output_ref, output_hash, published=cache.Published(workspace_store.cache_dir)
        )

    assert tracked_path.read_text() == "user input"
    assert sidecar_path.exists()

    with pytest.raises(exceptions.PivotError, match="user-owned"):
        workspace_store.prepare_output(output_ref)

    assert tracked_path.read_text() == "user input"
    assert sidecar_path.exists()

    # `pivot commit` of an output that holds a tracked file links it into the cache: refused
    with pytest.raises(exceptions.PivotError, match="user-owned"):
        helpers.commit_output(workspace_store, output_ref, output_path)

    assert not output_path.is_symlink()
    assert tracked_path.read_text() == "user input"
    assert sidecar_path.exists()


def test_metadata_layout_controls_are_built_once_for_the_same_layout(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reads = list[pathlib.Path]()
    read_controls = naming.control_paths

    def counted(cache_root: pathlib.Path, layout: naming.StoreLayout) -> tuple[pathlib.Path, ...]:
        reads.append(cache_root)
        return read_controls(cache_root, layout)

    monkeypatch.setattr(naming, "control_paths", counted)
    replacement = ownership.stage_output(tmp_path / "out", "p/out")

    assert ownership.control_path_refusal(tmp_path, [replacement], workspace.DISK) is None
    assert ownership.control_path_refusal(tmp_path, [replacement], workspace.DISK) is None

    assert len(reads) == 1, "the same metadata layout was resolved again"


@pytest.mark.parametrize("user_file_lands", [False, True])
def test_preflighted_stage_swap_reuses_metadata_but_rechecks_user_files(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, user_file_lands: bool
) -> None:
    output = tmp_path / "out"
    output.mkdir()
    target = ownership.ForcedRestore(
        replacement=ownership.stage_output(output, "p/out"),
        restored=None,
        claims=None,
        published=cache.Published(tmp_path / ".pivot" / "cache" / "files"),
        view=workspace.DISK,
    )
    assert ownership.forced_restore_refusal(tmp_path, [target]) is None
    if user_file_lands:
        _copy_user_file(output / "user.txt")

    def resolve_again(*args: object, **kwargs: object) -> None:
        raise AssertionError("stage swap resolved metadata again after its preflight")

    monkeypatch.setattr(ownership, "control_path_refusal", resolve_again)

    refusal = ownership.swap_refusal(tmp_path, target, output)

    if user_file_lands:
        assert refusal is not None
        assert "user.txt.pvt" in str(refusal)
        assert (output / "user.txt").read_text() == "user bytes"
    else:
        assert refusal is None


def test_prepare_output_checks_metadata_before_creating_its_parent(
    tmp_path: pathlib.Path,
) -> None:
    metadata = tmp_path / ".git"
    metadata.mkdir()
    (tmp_path / "data").symlink_to(metadata, target_is_directory=True)
    workspace = store.WorkspaceStore(tmp_path, "pipe", {})
    ref = _helper_ref("nested/stage", None, types.ArtifactTag.DATA, loaders.Text())

    with pytest.raises(exceptions.OutputOwnershipError, match="control path"):
        workspace.prepare_output(ref)

    assert list(metadata.iterdir()) == []


@pytest.mark.skipif(os.geteuid() == 0, reason="root searches any directory")
@pytest.mark.parametrize(
    ("other", "first"),
    [
        ("unlistable-directory", "tree"),
        ("lock-directory", "tree"),
        ("unwritable-directory", "other"),
    ],
)
def test_a_stage_restore_meets_the_tree_lookup_where_its_prediction_meets_it(
    tmp_path: pathlib.Path, other: str, first: str
) -> None:
    """A stage's restore of a directory under a symlink checkout makes its checks before it
    writes (the output's directory written and searched), then looks the cache's whole tree up
    before it lists that directory or takes its lock (``cache._restore_directory_from_cache``).
    Where the lookup fails (the tree's prefix directory this user cannot search) beside one other
    fault, the restore meets the first of the two in that order, and so does its prediction, the
    same checks with a prediction's ``foreseen``."""
    cache_dir = tmp_path / "cache" / "files"
    modes = [config.CheckoutMode.SYMLINK, config.CheckoutMode.COPY]
    workspace_store = store.WorkspaceStore(
        tmp_path, "pipe", {}, cache_dir=cache_dir, checkout_modes=modes
    )
    ref = _helper_ref("stage", None, types.ArtifactTag.DIRECTORY, loaders.PathOnly())
    source = tmp_path / "source"
    source.mkdir()
    (source / "a.txt").write_text("a")
    output_hash = cache.save_to_cache(source, cache_dir, checkout_modes=modes)
    prefix = cache.tree_path(cache_dir, output_hash["hash"]).parent
    assert prefix.is_dir(), "the symlink checkout published the tree"
    data = tmp_path / "data"
    data.mkdir()
    state_dir = tmp_path / ".pivot"
    state_dir.mkdir()
    if other == "lock-directory":
        (state_dir / "locks").write_text("a file where the restore makes its locks directory")
    mode = {"unlistable-directory": 0o333, "unwritable-directory": 0o555}.get(other)

    if mode is not None:
        data.chmod(mode)
    prefix.chmod(0)
    try:
        with pytest.raises(OSError) as foreseen:
            workspace_store.restore_problem(
                ref,
                output_hash,
                foreseen=cache.ForeseenRestores({}, workspace.Foreseen.empty(), state_dir),
                published=cache.Published(workspace_store.cache_dir),
            )
        with pytest.raises(OSError) as met:
            workspace_store.restore_from_cache(
                ref,
                output_hash,
                state_dir=state_dir,
                published=cache.Published(workspace_store.cache_dir),
            )
    finally:
        prefix.chmod(0o755)
        data.chmod(0o755)

    assert (type(foreseen.value), str(foreseen.value)) == (type(met.value), str(met.value))
    assert pathlib.Path(str(met.value.filename)).is_relative_to(prefix) == (first == "tree")


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes in any directory")
def test_a_stage_restore_into_a_directory_it_cannot_write_names_that_directory(
    tmp_path: pathlib.Path,
) -> None:
    """A stage output is gone and its directory is read-only: the restore's checks before it
    writes refuse with EACCES naming the directory, not the output it would make there, which
    does not exist, and the prediction refuses in the same words."""
    workspace_store = store.WorkspaceStore(
        tmp_path, "pipe", {}, cache_dir=tmp_path / "cache" / "files"
    )
    ref = _helper_ref("stage", None, types.ArtifactTag.DATA, loaders.Text())
    output_path = workspace_store.prepare_output(ref)
    output_path.write_text("cached")
    output_hash = helpers.commit_output(workspace_store, ref, output_path)
    output_path.unlink()
    data = tmp_path / "data"

    data.chmod(0o555)
    try:
        with pytest.raises(PermissionError) as foreseen:
            workspace_store.restore_problem(
                ref,
                output_hash,
                foreseen=cache.ForeseenRestores(
                    {}, workspace.Foreseen.empty(), tmp_path / ".pivot"
                ),
                published=cache.Published(workspace_store.cache_dir),
            )
        with pytest.raises(PermissionError) as met:
            workspace_store.restore_from_cache(
                ref, output_hash, published=cache.Published(workspace_store.cache_dir)
            )
    finally:
        data.chmod(0o755)

    expected = (f"this user cannot write in {data}", errno.EACCES, str(data))
    assert [
        (str(error.value), error.value.errno, error.value.filename) for error in (foreseen, met)
    ] == [expected, expected]
    assert not output_path.exists()


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes in any directory")
def test_a_stage_directory_restore_writes_where_its_stale_temporaries_removal_made_it_writable(
    tmp_path: pathlib.Path,
) -> None:
    """A stage's directory output is gone; its directory is this user's, read-only, and holds a
    restore temporary older than an hour, an empty directory. The restore removes that temporary
    first, which sets the directory's owner write bit, then stages the output there and restores
    it. Its checks before it writes read that chmod (``cache.restore_preflight_problem``), and so
    does the prediction, so neither refuses."""
    cache_dir = tmp_path / "cache" / "files"
    modes = [config.CheckoutMode.COPY]
    workspace_store = store.WorkspaceStore(
        tmp_path, "pipe", {}, cache_dir=cache_dir, checkout_modes=modes
    )
    ref = _helper_ref("stage", None, types.ArtifactTag.DIRECTORY, loaders.PathOnly())
    source = tmp_path / "source"
    source.mkdir()
    (source / "a.txt").write_text("a")
    output_hash = cache.save_to_cache(source, cache_dir, checkout_modes=modes)
    data = tmp_path / "data"
    data.mkdir()
    stale = data / ".pivot_restore_stale"
    stale.mkdir()
    old = time.time() - 2 * 3600
    os.utime(stale, (old, old))
    state_dir = tmp_path / ".pivot"
    published = cache.Published(workspace_store.cache_dir)

    data.chmod(0o555)
    try:
        workspace_store.restore_problem(
            ref,
            output_hash,
            foreseen=cache.ForeseenRestores({}, workspace.Foreseen.empty(), state_dir),
            published=published,
        )
        restored = workspace_store.restore_from_cache(
            ref, output_hash, state_dir=state_dir, published=published
        )
    finally:
        data.chmod(0o755)

    assert restored is True
    assert not stale.exists()
    assert (tmp_path / store.relative_output_path(ref) / "a.txt").read_text() == "a"


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes in any directory")
def test_a_directory_restore_whose_tree_lookup_fails_leaves_no_write_bit_for_a_later_restore(
    tmp_path: pathlib.Path,
) -> None:
    """As above, but the cache's whole-tree lookup of the directory fails (its prefix directory
    this user cannot search), which the restore meets before it removes the stale temporary: the
    directory keeps its mode, so a later restore of another stage's file output there cannot write
    in it. A prediction of both restores, sharing one ``foreseen``, fails each as the run does: the
    stale removal's chmod its checks before the call read is recorded only where the call makes
    it (``cache.restore_problem``'s ``stale_cleanup``)."""
    cache_dir = tmp_path / "cache" / "files"
    modes = [config.CheckoutMode.SYMLINK, config.CheckoutMode.COPY]
    workspace_store = store.WorkspaceStore(
        tmp_path, "pipe", {}, cache_dir=cache_dir, checkout_modes=modes
    )
    directory_ref = _helper_ref("stage", None, types.ArtifactTag.DIRECTORY, loaders.PathOnly())
    file_ref = _helper_ref("other", None, types.ArtifactTag.DATA, loaders.Text())
    source = tmp_path / "source"
    source.mkdir()
    (source / "a.txt").write_text("a")
    directory_hash = cache.save_to_cache(source, cache_dir, checkout_modes=modes)
    (tmp_path / "other.txt").write_text("other")
    file_hash = cache.save_to_cache(tmp_path / "other.txt", cache_dir, checkout_modes=modes)
    prefix = cache.tree_path(cache_dir, directory_hash["hash"]).parent
    assert prefix.is_dir(), "the symlink checkout published the tree"
    data = tmp_path / "data"
    data.mkdir()
    stale = data / ".pivot_restore_stale"
    stale.mkdir()
    old = time.time() - 2 * 3600
    os.utime(stale, (old, old))
    state_dir = tmp_path / ".pivot"
    published = cache.Published(workspace_store.cache_dir)
    foreseen = cache.ForeseenRestores({}, workspace.Foreseen.empty(), state_dir)
    restores = [(directory_ref, directory_hash), (file_ref, file_hash)]
    predicted = list[pytest.ExceptionInfo[OSError]]()
    met = list[pytest.ExceptionInfo[OSError]]()

    data.chmod(0o555)
    prefix.chmod(0)
    try:
        for ref, output_hash in restores:
            with pytest.raises(OSError) as error:
                workspace_store.restore_problem(
                    ref, output_hash, foreseen=foreseen, published=published
                )
            predicted.append(error)
        for ref, output_hash in restores:
            with pytest.raises(OSError) as error:
                workspace_store.restore_from_cache(
                    ref, output_hash, state_dir=state_dir, published=published
                )
            met.append(error)
        mode = stat.S_IMODE(data.stat().st_mode)
    finally:
        prefix.chmod(0o755)
        data.chmod(0o755)

    assert mode == 0o555
    assert [(type(error.value), str(error.value)) for error in predicted] == [
        (type(error.value), str(error.value)) for error in met
    ]
    assert pathlib.Path(str(met[0].value.filename)).is_relative_to(prefix)
    assert met[1].value.filename == str(data)


def _helper_lock_refusal(
    error: OSError | None, root: pathlib.Path
) -> tuple[str, int | None, str] | None:
    """What a refusal at a restore lock says: its class, its number and the directory holding the
    lock file it names, relative to ``root``; None for no refusal."""
    if error is None:
        return None
    return type(error).__name__, error.errno, os.path.relpath(os.path.dirname(error.filename), root)


def _helper_removal_met(
    workspace_store: store.WorkspaceStore,
    output: pathlib.Path,
    claims: ownership.StageClaims,
    state_dir: pathlib.Path,
) -> OSError | None:
    """The error the run's removal of instance ``look@x``'s ``output`` raises
    (``WorkspaceStore.remove_outputs``), or None where it removes it."""
    try:
        workspace_store.remove_outputs("look@x", [output], claims, state_dir=state_dir)
    except OSError as error:
        return error
    return None


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes in any directory")
@pytest.mark.usefixtures("set_project_root")
@pytest.mark.parametrize(
    ("unwritable", "said", "left"),
    [
        pytest.param(
            "included/.pivot/locks",
            ("PermissionError", errno.EACCES, "included/.pivot/locks"),
            True,
            id="stage-lock-directory-unwritable",
        ),
        pytest.param(".pivot/locks", None, False, id="project-lock-directory-unwritable"),
    ],
)
def test_an_instance_removal_is_foreseen_under_the_restore_lock_its_stage_s_state_directory_holds(
    tmp_path: pathlib.Path,
    unwritable: str,
    said: tuple[str, int, str] | None,
    left: bool,
) -> None:
    """Instance look@x keeps its state in a state directory of its own (``included/.pivot``, a
    mapped stage of an included pipeline with its own root), not the project's (``.pivot``). The
    run's removal of its output takes the output's restore lock in the stage's directory
    (``WorkspaceStore.remove_outputs``), and so does the prediction
    (``WorkspaceStore.remove_outputs_problem``, given that directory): where only the stage's
    lock directory refuses the lock, both refuse and the output stays; where only the project's
    does, both remove the output, and the prediction's view reads it gone."""
    cache_dir = tmp_path / "cache" / "files"
    workspace_store = store.WorkspaceStore(tmp_path, "pipe", {}, cache_dir=cache_dir)
    output = tmp_path / "data" / "look@x.txt"
    output.parent.mkdir()
    output.write_text("x")
    project_state_dir = tmp_path / ".pivot"
    stage_state_dir = tmp_path / "included" / ".pivot"
    for state_dir in (project_state_dir, stage_state_dir):
        (state_dir / "locks").mkdir(parents=True)
    claims = ownership.StageClaims(
        locked={},
        no_commit={},
        recorder=None,
        cache_dir=cache_dir,
        published=cache.Published(cache_dir),
        view=workspace.DISK,
    )
    foreseen = cache.ForeseenRestores({}, workspace.Foreseen.empty(), project_state_dir)

    (tmp_path / unwritable).chmod(0o555)
    predicted = workspace_store.remove_outputs_problem(
        "look@x", [output], claims, foreseen=foreseen, state_dir=stage_state_dir
    )
    seen = foreseen.workspace.lexists(output)
    met = _helper_removal_met(workspace_store, output, claims, stage_state_dir)

    assert str(predicted) == str(met)
    assert _helper_lock_refusal(predicted, tmp_path) == said
    assert (seen, output.exists()) == (left, left)


@pytest.mark.usefixtures("set_project_root")
def test_a_restore_below_a_removed_link_into_the_state_directory_meets_no_control_path(
    tmp_path: pathlib.Path,
) -> None:
    """The directory holding a stage's file output is a symlink into `.pivot/stages`, a control
    path, as an old instance's output committed in symlink mode links into the cache, and the
    run removes that link before the stage restores. The run's restore then makes the directory
    afresh and meets no control path; the prediction, whose view records the link removed,
    foresees the restore as the run makes it, where the disk read refuses it as a control path."""
    (tmp_path / ".pivot" / "stages").mkdir(parents=True)
    workspace_store = helpers.workspace_store(tmp_path, {})
    assert workspace_store.cache_dir is not None
    ref = helpers.artifact_ref(helpers.WORKER_STAGE)
    output = workspace_store.resolve_display_path(ref)
    source = tmp_path / "source.txt"
    source.write_text("restored\n")
    output_hash = cache.save_to_cache(source, workspace_store.cache_dir)
    link = output.parent
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(tmp_path / ".pivot" / "stages", target_is_directory=True)
    published = cache.Published(workspace_store.cache_dir)
    view = workspace.Foreseen.empty()
    view.remove([link])

    with pytest.raises(exceptions.OutputOwnershipError):
        workspace_store.restore_problem(
            ref,
            output_hash,
            foreseen=cache.ForeseenRestores({}, workspace.Foreseen.empty(), tmp_path / ".pivot"),
            published=published,
        )
    workspace_store.restore_problem(
        ref,
        output_hash,
        foreseen=cache.ForeseenRestores({}, view, tmp_path / ".pivot"),
        published=published,
    )
    link.unlink()
    workspace_store.restore_problem(
        ref,
        output_hash,
        foreseen=cache.ForeseenRestores({}, workspace.Foreseen.empty(), tmp_path / ".pivot"),
        published=published,
    )
    assert workspace_store.restore_from_cache(ref, output_hash, published=published) is True
    assert output.read_text() == "restored\n"


def test_metadata_controls_use_the_layout_captured_for_the_cache_key(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = tmp_path / "first" / "files"
    second = tmp_path / "second" / "files"
    first.mkdir(parents=True)
    second.mkdir(parents=True)
    root = tmp_path / "cache"
    root.mkdir()
    files = root / "files"
    files.symlink_to(first, target_is_directory=True)
    layout = naming.store_layout(root)
    files.unlink()
    files.symlink_to(second, target_is_directory=True)

    def resolve_again(*args: object, **kwargs: object) -> None:
        raise AssertionError("the captured store layout was resolved a second time")

    monkeypatch.setattr(naming, "store_layout", resolve_again)

    controls = naming.control_paths(root, layout)

    assert first.parent / "projects" in controls
    assert second.parent / "projects" not in controls


def test_metadata_overlap_does_not_enumerate_target_path_parents(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "data" / "ordinary.txt"
    replacement = ownership.stage_output(path, "p/out")
    original = pathlib.Path.is_relative_to

    def reject_target_parent_walk(current: pathlib.Path, other: pathlib.Path) -> bool:
        if current == path or other == path:
            raise AssertionError("metadata containment allocated the target's ancestor Paths")
        return original(current, other)

    monkeypatch.setattr(pathlib.Path, "is_relative_to", reject_target_parent_walk)

    assert ownership.control_path_refusal(tmp_path, [replacement], workspace.DISK) is None


@pytest.mark.parametrize(
    ("relative", "refused"),
    [
        (".git", True),
        (".git/HEAD", True),
        (".git-copy", False),
        (".pivot", True),
        (".pivot-copy", False),
        ("ordinary", False),
        (".", True),
    ],
)
def test_metadata_string_boundaries_preserve_components(
    tmp_path: pathlib.Path, relative: str, refused: bool
) -> None:
    replacement = ownership.stage_output(tmp_path / relative, "p/out")

    refusal = ownership.control_path_refusal(tmp_path, [replacement], workspace.DISK)

    assert (refusal is not None) == refused
