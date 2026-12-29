"""A commit stores each file of an output under the hash of the bytes it stores. It reads the file
twice, to hash it and to copy it into the cache, and whatever still writes to the output as the
stage ends can write between the two."""

from __future__ import annotations

import mmap
import os
import stat
import sys
from typing import TYPE_CHECKING

import pytest

from pivot import exceptions, loaders, types
from pivot.storage import cache, mounts, regular_file, store
from tests import helpers

if TYPE_CHECKING:
    import io
    import pathlib

    from pytest_mock import MockerFixture

_MODES = [
    pytest.param(cache.CheckoutMode.HARDLINK, id="hardlink"),
    pytest.param(cache.CheckoutMode.SYMLINK, id="symlink"),
    pytest.param(cache.CheckoutMode.COPY, id="copy"),
]


def _helper_store(root: pathlib.Path, mode: cache.CheckoutMode) -> store.WorkspaceStore:
    return store.WorkspaceStore(
        project_root=root,
        pipeline_name="pipe",
        input_bindings={},
        cache_dir=root / ".pivot" / "cache" / "files",
        checkout_modes=[mode],
    )


def _helper_ref(producer: str) -> types.ArtifactRef:
    return types.ArtifactRef(
        identity=types.ArtifactIdentity(producer=producer, key=None),
        format=loaders.Text(),
        python_type=str,
        tag=types.ArtifactTag.DATA,
    )


def _helper_write(output: pathlib.Path, names: list[str], text: str) -> None:
    """Write ``text`` in place at ``output``, or at each of ``names`` in the directory there."""
    for path in [output / name for name in names] or [output]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def _helper_objects(workspace: store.WorkspaceStore) -> dict[str, str]:
    """Each file object of the cache: the hash it is stored under, to the hash of its bytes."""
    assert workspace.cache_dir is not None
    return {
        path.parent.name + path.name: cache.hash_file(path)[0]
        for path in workspace.cache_dir.glob("[0-9a-f][0-9a-f]/*")
        if stat.S_ISREG(path.lstat().st_mode) and len(path.name) == 14
    }


def _helper_write_before_copy(
    monkeypatch: pytest.MonkeyPatch, output: pathlib.Path, names: list[str], text: str
) -> None:
    """Write ``text`` to the output once, just before the commit copies its first file."""
    copy = regular_file.copy_open_file
    pending = [text]

    def write_then_copy(
        source: io.FileIO, src: str | os.PathLike[str], dst: str | os.PathLike[str]
    ) -> None:
        if pending:
            _helper_write(output, names, pending.pop())
        copy(source, src, dst)

    monkeypatch.setattr(regular_file, "copy_open_file", write_then_copy)


@pytest.mark.parametrize(
    "names", [pytest.param([], id="file"), pytest.param(["a.txt", "sub/b.txt"], id="directory")]
)
@pytest.mark.parametrize("mode", _MODES)
def test_an_output_written_between_its_hash_and_its_copy_is_not_stored(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: cache.CheckoutMode,
    names: list[str],
) -> None:
    """The copy would keep other bytes than the hash names, for every project that shares the
    cache: the commit refuses. Once nothing writes any more, the next commit stores the output."""
    workspace = _helper_store(tmp_path, mode)
    ref = _helper_ref("stage")
    output = workspace.prepare_output(ref)
    _helper_write(output, names, "made\n")
    _helper_write_before_copy(monkeypatch, output, names, "late\n")

    with pytest.raises(exceptions.CacheError, match="changed after pivot hashed it"):
        workspace.prepare_commit(ref, output)
    refused = _helper_objects(workspace)
    helpers.commit_output(workspace, ref, output)

    assert refused == {}
    objects = _helper_objects(workspace)
    assert objects == {key: key for key in objects} and objects
    for path in [output / name for name in names] or [output]:
        assert path.read_text() == "late\n"


@pytest.mark.parametrize("mode", _MODES)
def test_a_commit_hashes_an_undisturbed_output_once(
    tmp_path: pathlib.Path, mocker: MockerFixture, mode: cache.CheckoutMode
) -> None:
    """The stat of a file shows that nothing wrote to it since its hash, so its copy is stored
    without being read."""
    workspace = _helper_store(tmp_path, mode)
    ref = _helper_ref("stage")
    output = workspace.prepare_output(ref)
    output.write_text("made\n")
    reads = mocker.spy(cache, "_hash_contents")

    record = helpers.commit_output(workspace, ref, output)

    assert [call.args[0] for call in reads.call_args_list] == [output]
    assert _helper_objects(workspace) == {record["hash"]: record["hash"]}
    assert output.read_text() == "made\n"


def test_an_output_written_within_the_clock_step_of_its_hash_is_not_stored(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Files are stamped with a clock that moves in steps of some milliseconds, so a write just
    after the hash can leave the times the stage's last write gave the file."""
    workspace = _helper_store(tmp_path, cache.CheckoutMode.HARDLINK)
    stored = list[int]()
    for number in range(100):
        ref = _helper_ref(f"stage_{number}")
        output = workspace.prepare_output(ref)
        output.write_text(f"made {number:03}\n")
        with monkeypatch.context() as patch:
            _helper_write_before_copy(patch, output, [], f"late {number:03}\n")
            try:
                workspace.prepare_commit(ref, output)
            except exceptions.CacheError:
                continue
        stored.append(number)

    assert stored == []
    assert _helper_objects(workspace) == {}


@pytest.mark.skipif(sys.platform != "linux", reason="only Linux tells of a writer")
def test_an_output_written_through_a_mapping_after_its_hash_is_not_stored(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A process a stage left behind still has its output mapped (``numpy.memmap``): the kernel
    moves no file time for its second write to a page."""
    workspace = _helper_store(tmp_path, cache.CheckoutMode.HARDLINK)
    ref = _helper_ref("stage")
    output = workspace.prepare_output(ref)
    output.write_text("first\n")
    with output.open("r+b") as file:
        mapped = mmap.mmap(file.fileno(), 0)
    mapped[:6] = b"made!\n"
    copy = regular_file.copy_open_file

    def write_then_copy(
        source: io.FileIO, src: str | os.PathLike[str], dst: str | os.PathLike[str]
    ) -> None:
        mapped[:6] = b"late!\n"
        copy(source, src, dst)

    monkeypatch.setattr(regular_file, "copy_open_file", write_then_copy)

    with pytest.raises(exceptions.CacheError, match="changed after pivot hashed it"):
        workspace.prepare_commit(ref, output)

    assert _helper_objects(workspace) == {}
    mapped.close()


def test_an_output_with_two_links_edited_and_set_back_after_its_hash_is_not_stored(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A remembered hash of a read-only file with two links ignores its change time. The store
    does not."""
    workspace = _helper_store(tmp_path, cache.CheckoutMode.HARDLINK)
    ref = _helper_ref("stage")
    output = workspace.prepare_output(ref)
    output.write_text("made\n")
    output.chmod(0o444)
    os.link(output, tmp_path / "second")
    copy = regular_file.copy_open_file

    def edit_then_copy(
        source: io.FileIO, src: str | os.PathLike[str], dst: str | os.PathLike[str]
    ) -> None:
        before = output.stat()
        output.chmod(0o644)
        output.write_text("late\n")
        output.chmod(0o444)
        os.utime(output, ns=(before.st_atime_ns, before.st_mtime_ns))
        copy(source, src, dst)

    monkeypatch.setattr(regular_file, "copy_open_file", edit_then_copy)

    with pytest.raises(exceptions.CacheError, match="changed after pivot hashed it"):
        workspace.prepare_commit(ref, output)

    assert _helper_objects(workspace) == {}


def test_an_output_whose_link_named_another_file_for_its_copy_is_not_stored(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The output is a link that something points elsewhere while the commit copies it, and back
    after: the file it named was never written to, but the copy holds the other one's bytes."""
    workspace = _helper_store(tmp_path, cache.CheckoutMode.COPY)
    output, other = tmp_path / "output.txt", tmp_path / "other.txt"
    (tmp_path / "made.txt").write_text("made\n")
    other.write_text("else\n")
    output.symlink_to(tmp_path / "made.txt")
    opened = regular_file.open_regular_file
    read = [output, other]

    def open_next(path: str | os.PathLike[str]) -> int:
        return opened(read.pop(0) if os.fspath(path) == os.fspath(output) else path)

    monkeypatch.setattr(regular_file, "open_regular_file", open_next)

    with pytest.raises(exceptions.CacheError, match="changed after pivot hashed it"):
        workspace.prepare_commit(_helper_ref("stage"), output)

    assert read == [], "the output was opened twice, to hash it and to copy it"
    assert _helper_objects(workspace) == {}


@pytest.mark.parametrize("tmpfs", [False, True], ids=["not-local", "tmpfs"])
def test_where_no_writer_can_be_told_the_copy_is_hashed(
    tmp_path: pathlib.Path, mocker: MockerFixture, tmpfs: bool
) -> None:
    """On a network file system, say, another machine may write to the output, and on tmpfs a
    write through ``mmap`` can move no time."""
    workspace = _helper_store(tmp_path, cache.CheckoutMode.HARDLINK)
    ref = _helper_ref("stage")
    output = workspace.prepare_output(ref)
    output.write_text("made\n")
    devices = frozenset({output.stat().st_dev})
    nothing = frozenset[int]()
    table = mounts.Mounts(
        allowed=devices if tmpfs else nothing,
        refused=nothing if tmpfs else devices,
        tmpfs=devices if tmpfs else nothing,
        points=(),
    )
    mocker.patch.object(mounts, "read_mounts", autospec=True, return_value=table)
    reads = mocker.spy(cache, "_hash_contents")

    record = helpers.commit_output(workspace, ref, output)

    assert [call.args[0] == output for call in reads.call_args_list] == [True, False]
    assert _helper_objects(workspace) == {record["hash"]: record["hash"]}


def test_a_copy_is_hashed_where_its_file_shows_the_write_only_once_the_writer_is_gone(
    tmp_path: pathlib.Path, mocker: MockerFixture
) -> None:
    """ZFS, for one, takes the bytes of a punched hole out of a file before it moves the file's
    times, so the times count only once nobody has the file open."""
    workspace = _helper_store(tmp_path, cache.CheckoutMode.HARDLINK)
    ref = _helper_ref("stage")
    output = workspace.prepare_output(ref)
    output.write_text("made\n")
    asked = list[int]()

    def gone_once_the_copy_is_made(descriptor: int, path: object) -> bool:
        del path
        asked.append(descriptor)
        if len(asked) == 2:
            os.utime(output)
        return False

    mocker.patch.object(cache, "_has_writer", autospec=True, side_effect=gone_once_the_copy_is_made)
    mocker.patch.object(mounts, "device_allowed", autospec=True, return_value=True)
    reads = mocker.spy(cache, "_hash_contents")

    record = helpers.commit_output(workspace, ref, output)

    assert [call.args[0] == output for call in reads.call_args_list] == [True, False]
    assert _helper_objects(workspace) == {record["hash"]: record["hash"]}
