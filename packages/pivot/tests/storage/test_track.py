import logging
import os
import pathlib
import sys
from collections.abc import Callable

import pytest
import xxhash
import yaml

from pivot import exceptions, types
from pivot.storage import cache, listing, restore_record, track, workspace
from tests import deep_input_support, helpers, recursion_gc_cases, recursion_gc_support

_A = xxhash.xxh64(b"a").hexdigest()
_RUN = xxhash.xxh64(b"#!/bin/sh\n").hexdigest()
# A directory holding a.txt, an executable bin/run.sh and an empty directory: its listing file,
# its members, and the record its .pvt holds (the listing's hash, total size and file count).
_LISTING = f"{_A} 1 - a.txt\n{_RUN} 10 x bin/run.sh\n- - - empty/\n".encode()
_DIR_HASH = xxhash.xxh64(_LISTING).hexdigest()
_MEMBERS = listing.DirListing(
    files=[
        types.DirManifestEntry(relpath="a.txt", hash=_A, size=1, isexec=False),
        types.DirManifestEntry(relpath="bin/run.sh", hash=_RUN, size=10, isexec=True),
    ],
    empty_dirs=["empty"],
)
_RECORD = track.PvtData(path="images", hash=_DIR_HASH, size=11, nfiles=2)
# The same directory's .pvt as pivot 0.5.9 wrote it: its files inline, its hash over their JSON.
_OLD_PVT = f"""\
path: images
hash: 9f3a1c2b4d5e6f70
size: 11
num_files: 2
manifest:
- relpath: a.txt
  hash: {_A}
  size: 1
  isexec: false
- relpath: bin/run.sh
  hash: {_RUN}
  size: 10
  isexec: true
empty_dirs:
- empty
"""

# write_pvt_file / read_pvt_file


def test_write_read_pvt_file_roundtrip(tmp_path: pathlib.Path) -> None:
    """PvtData can be written and read back identically."""
    pvt_path = tmp_path / "data.csv.pvt"
    data: track.PvtData = {
        "path": "data.csv",
        "hash": "abc123def456",
        "size": 1024,
    }

    track.write_pvt_file(pvt_path, data)
    result = track.read_pvt_file(pvt_path)

    assert result == data


def test_write_pvt_file_creates_parent_directories(tmp_path: pathlib.Path) -> None:
    """write_pvt_file creates parent directories if needed."""
    pvt_path = tmp_path / "nested" / "deep" / "data.csv.pvt"
    data: track.PvtData = {"path": "data.csv", "hash": "abc123", "size": 100}

    track.write_pvt_file(pvt_path, data)

    assert pvt_path.exists()
    assert track.read_pvt_file(pvt_path) == data


def test_write_pvt_file_atomic_no_partial_on_error(tmp_path: pathlib.Path) -> None:
    """Write failure does not leave partial .pvt file."""
    pvt_path = tmp_path / "atomic.pvt"
    # Write initial valid data
    track.write_pvt_file(pvt_path, {"path": "x", "hash": "y", "size": 1})

    # Verify no .tmp files remain
    tmp_files = list(tmp_path.rglob("*.tmp"))
    assert len(tmp_files) == 0, f"Temporary files remain: {tmp_files}"


def test_directory_pvt_file_holds_only_its_listing_record(tmp_path: pathlib.Path) -> None:
    """A directory .pvt records the directory as a lock does: its listing's hash, total size and
    file count. Its files are in the listing file beside it, not in the .pvt."""
    pvt_path = tmp_path / "images.pvt"

    track.write_pvt_file(pvt_path, _RECORD)

    assert yaml.safe_load(pvt_path.read_text()) == {
        "path": "images",
        "hash": _DIR_HASH,
        "size": 11,
        "nfiles": 2,
    }
    assert track.read_pvt_file(pvt_path) == _RECORD


# read_pvt_file error handling


def test_read_pvt_file_missing_returns_none(tmp_path: pathlib.Path) -> None:
    """Reading non-existent .pvt file returns None."""
    pvt_path = tmp_path / "nonexistent.pvt"

    result = track.read_pvt_file(pvt_path)

    assert result is None


def test_read_pvt_file_invalid_yaml_returns_none(tmp_path: pathlib.Path) -> None:
    """Invalid YAML syntax returns None."""
    pvt_path = tmp_path / "invalid.pvt"
    pvt_path.write_text("path: [unclosed bracket\n")

    result = track.read_pvt_file(pvt_path)

    assert result is None


def test_read_pvt_file_non_dict_returns_none(tmp_path: pathlib.Path) -> None:
    """Non-dict YAML (list, string) returns None."""
    pvt_path = tmp_path / "list.pvt"
    pvt_path.write_text("- item1\n- item2\n")

    result = track.read_pvt_file(pvt_path)

    assert result is None


def test_read_pvt_file_binary_garbage_returns_none(tmp_path: pathlib.Path) -> None:
    """Binary garbage returns None."""
    pvt_path = tmp_path / "binary.pvt"
    pvt_path.write_bytes(b"\xff\xfe\x00\x01\x80\x81")

    result = track.read_pvt_file(pvt_path)

    assert result is None


def test_read_pvt_file_empty_returns_none(tmp_path: pathlib.Path) -> None:
    """Empty file returns None."""
    pvt_path = tmp_path / "empty.pvt"
    pvt_path.write_text("")

    result = track.read_pvt_file(pvt_path)

    assert result is None


def test_read_pvt_file_missing_required_fields_returns_none(
    tmp_path: pathlib.Path,
) -> None:
    """Missing required fields (path, hash, size) returns None."""
    pvt_path = tmp_path / "incomplete.pvt"
    pvt_path.write_text("path: data.csv\n")  # Missing hash and size

    result = track.read_pvt_file(pvt_path)

    assert result is None


@pytest.mark.parametrize("nfiles", ["two", "true"])
def test_read_pvt_file_refuses_a_file_count_that_is_not_an_integer(
    tmp_path: pathlib.Path, nfiles: str
) -> None:
    pvt_path = tmp_path / "images.pvt"
    pvt_path.write_text(f"path: images\nhash: {_DIR_HASH}\nsize: 11\nnfiles: {nfiles}\n")

    assert track.read_pvt_file(pvt_path) is None


def _helper_pvt(**fields: object) -> dict[str, object]:
    """A valid file .pvt's fields, with ``fields`` replacing or adding to them."""
    return {"path": "data.csv", "hash": "0123456789abcdef", "size": 1, **fields}


_ENTRY = {"relpath": "a.txt", "hash": "0123456789abcdef", "size": 1, "isexec": False}


@pytest.mark.parametrize(
    ("data", "error"),
    [
        pytest.param(_helper_pvt(path=1), "field 'path' is not a string", id="int-path"),
        pytest.param(
            _helper_pvt(hash=1234567890123456), "field 'hash' is not a string", id="int-hash"
        ),
        pytest.param(
            _helper_pvt(manifest={"a.txt": "0123456789abcdef"}),
            "field 'manifest' is not a list",
            id="manifest-mapping",
        ),
        pytest.param(
            _helper_pvt(manifest=["a.txt"]),
            "field 'manifest[0]' is not a mapping",
            id="manifest-entry-string",
        ),
        pytest.param(
            _helper_pvt(manifest=[{k: v for k, v in _ENTRY.items() if k != "hash"}]),
            "field 'manifest[0].hash' is missing",
            id="manifest-entry-without-hash",
        ),
        pytest.param(
            _helper_pvt(manifest=[_ENTRY, {k: v for k, v in _ENTRY.items() if k != "isexec"}]),
            "field 'manifest[1].isexec' is missing",
            id="manifest-entry-without-isexec",
        ),
        pytest.param(
            _helper_pvt(manifest=[{**_ENTRY, "relpath": 7}]),
            "field 'manifest[0].relpath' is not a string",
            id="manifest-entry-int-relpath",
        ),
        pytest.param(
            _helper_pvt(manifest=[_ENTRY, {**_ENTRY, "relpath": "a\0b"}]),
            "field 'manifest[1].relpath' holds a NUL byte",
            id="manifest-entry-nul-relpath",
        ),
        pytest.param(
            _helper_pvt(manifest=[_ENTRY], empty_dirs=["e", "f\0"]),
            "field 'empty_dirs[1]' holds a NUL byte",
            id="nul-empty-dir",
        ),
    ],
)
def test_pvt_field_error_names_a_field_a_restore_cannot_use(
    data: dict[str, object], error: str
) -> None:
    """A .pvt that has every field but holds one a restore builds a path or cache key from with
    the wrong type or a NUL byte, or a manifest entry without a field a restore reads, is named
    by field. (``is_pvt_data`` no longer accepts an inline manifest, so parse_pvt runs this on a
    document with a .pvt's required keys rather than one ``is_pvt_data`` accepts.)"""
    assert track.pvt_field_error(data) == error


def test_pvt_field_error_skips_what_no_restore_needs() -> None:
    """A tracked directory's .pvt passes, and what no restore needs is not checked: the .pvt's
    size and num_files, a manifest entry's size (present or not) and the types of its size and
    isexec, and a NUL byte in path, which no restore builds a path from."""
    source = dict.fromkeys(("repo", "rev", "rev_lock", "stage", "path", "remote"), "x")
    tracked = _helper_pvt(num_files=1, manifest=[_ENTRY], empty_dirs=["empty"], source=source)
    no_size = {k: v for k, v in _ENTRY.items() if k != "size"}
    loose = _helper_pvt(
        path="a\0b",
        size="1",
        num_files="2",
        manifest=[{**_ENTRY, "size": "1", "isexec": "false"}, no_size],
    )

    assert track.pvt_field_error(tracked) is None
    assert track.pvt_field_error(loose) is None


@pytest.mark.parametrize(
    "isexec",
    [
        pytest.param("true", id="string"),
        pytest.param(1, id="one"),
        pytest.param(0, id="zero"),
        pytest.param(None, id="null"),
        pytest.param([True], id="list"),
    ],
)
def test_is_pvt_data_refuses_a_non_boolean_isexec(tmp_path: pathlib.Path, isexec: object) -> None:
    """A file .pvt whose executable bit is not a boolean is not read: ``is_pvt_data`` refuses
    it, and ``read_pvt_file`` reads the file holding it as no .pvt."""
    data = _helper_pvt(isexec=isexec)
    pvt_path = tmp_path / "data.csv.pvt"
    pvt_path.write_text(yaml.safe_dump(data))

    assert track.is_pvt_data(data) is False
    assert track.read_pvt_file(pvt_path) is None


# get_pvt_path


def test_get_pvt_path_for_file() -> None:
    """File path gets .pvt suffix appended."""
    data_path = pathlib.Path("data/train.csv")

    pvt_path = track.get_pvt_path(data_path)

    assert pvt_path == pathlib.Path("data/train.csv.pvt")


def test_get_pvt_path_for_directory() -> None:
    """Directory path gets .pvt suffix (no trailing slash)."""
    data_path = pathlib.Path("data/images")

    pvt_path = track.get_pvt_path(data_path)

    assert pvt_path == pathlib.Path("data/images.pvt")


def test_get_pvt_path_for_directory_with_trailing_slash() -> None:
    """Directory with trailing slash handled correctly."""
    # pathlib normalizes this, but test explicitly
    data_path = pathlib.Path("data/images/")

    pvt_path = track.get_pvt_path(data_path)

    assert pvt_path == pathlib.Path("data/images.pvt")


def test_get_pvt_path_preserves_parent_directories() -> None:
    """Parent directories preserved in .pvt path."""
    data_path = pathlib.Path("project/data/nested/file.csv")

    pvt_path = track.get_pvt_path(data_path)

    assert pvt_path == pathlib.Path("project/data/nested/file.csv.pvt")


# get_data_path


def test_get_data_path_from_file_pvt() -> None:
    """Get data path from file.csv.pvt."""
    pvt_path = pathlib.Path("data/train.csv.pvt")

    data_path = track.get_data_path(pvt_path)

    assert data_path == pathlib.Path("data/train.csv")


def test_get_data_path_from_directory_pvt() -> None:
    """Get data path from directory.pvt."""
    pvt_path = pathlib.Path("data/images.pvt")

    data_path = track.get_data_path(pvt_path)

    assert data_path == pathlib.Path("data/images")


def test_get_data_path_invalid_suffix_raises() -> None:
    """Non-.pvt file raises ValueError."""
    not_pvt = pathlib.Path("data/file.txt")

    with pytest.raises(ValueError, match=r"\.pvt"):
        track.get_data_path(not_pvt)


# present_kind, occupant


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("regular_file", "file"),
        ("directory", "directory"),
        ("symlink_to_file", "file"),
        ("symlink_to_directory", "directory"),
        ("dangling_symlink", None),
        ("symlink_loop", None),
        ("socket", None),
        ("fifo", None),
        ("symlink_to_fifo", None),
        ("nothing", None),
    ],
)
def test_present_kind_counts_only_a_regular_file_or_a_directory_as_present(
    tmp_path: pathlib.Path, kind: str, expected: str | None
) -> None:
    """The one rule for whether a tracked path is present: a regular file or a directory,
    symlinks followed, and nothing else. A symlink to nothing or to itself, a socket, a FIFO, a
    symlink to one or no entry at all is missing. It never opens the path: on a FIFO, whose
    open for reading waits for a writer, it returns at once."""
    path = tmp_path / "tracked"
    helpers.occupy(path, kind)

    found = helpers.call_without_waiting(
        lambda: track.present_kind(path, view=workspace.DISK),
        lambda: helpers.free_fifo(path),
        timeout=10,
    )

    assert found == expected


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("regular_file", None),
        ("directory", None),
        ("symlink_to_file", None),
        ("symlink_to_directory", None),
        ("dangling_symlink", None),
        ("symlink_loop", None),
        ("nothing", None),
        ("socket", "a socket"),
        ("fifo", "a FIFO"),
        ("symlink_to_fifo", "a symlink to a FIFO"),
    ],
)
def test_occupant_names_an_entry_at_a_tracked_path_that_is_neither_file_nor_directory(
    tmp_path: pathlib.Path, kind: str, expected: str | None
) -> None:
    """What stands at a tracked path that ``present_kind`` counts missing, and that a restore
    does not replace, named for its warning: a socket, a FIFO, or a symlink to one. Nothing, a
    symlink to nothing or to itself, a regular file and a directory, symlinks followed, are
    None. It never opens the path: on a FIFO it returns at once."""
    path = tmp_path / "tracked"
    helpers.occupy(path, kind)

    found = helpers.call_without_waiting(
        lambda: track.occupant(path, view=workspace.DISK),
        lambda: helpers.free_fifo(path),
        timeout=10,
    )

    assert found == expected


@pytest.mark.skipif(os.geteuid() == 0, reason="root searches a directory whatever its mode")
def test_present_kind_and_occupant_raise_a_stat_error_other_than_no_such_file(
    tmp_path: pathlib.Path,
) -> None:
    """A tracked path whose ``stat`` fails for another reason than "no such file" is neither
    present nor missing: below a directory this user cannot search, ``PermissionError`` is
    raised, as ``Path.is_file()`` raises it on Python 3.13, so the pre-flight stops there
    rather than count the file missing and leave its readers out. ``occupant`` raises it too,
    and the restore then warns that it fails (``tracked_restore._occupied``)."""
    locked = tmp_path / "locked"
    locked.mkdir()
    (locked / "data.csv").write_text("data")

    locked.chmod(0)
    try:
        with pytest.raises(PermissionError):
            track.present_kind(locked / "data.csv", view=workspace.DISK)
        with pytest.raises(PermissionError):
            track.occupant(locked / "data.csv", view=workspace.DISK)
    finally:
        locked.chmod(0o755)


# discover_pvt_files


def test_discover_pvt_files_finds_files(tmp_path: pathlib.Path) -> None:
    """Discovers .pvt files in directory tree."""
    # Create structure:
    # tmp_path/
    #   data.csv.pvt
    #   subdir/
    #     model.pkl.pvt
    track.write_pvt_file(
        tmp_path / "data.csv.pvt",
        {"path": "data.csv", "hash": "hash1", "size": 100},
    )
    (tmp_path / "subdir").mkdir()
    track.write_pvt_file(
        tmp_path / "subdir" / "model.pkl.pvt",
        {"path": "model.pkl", "hash": "hash2", "size": 200},
    )

    result = track.discover_pvt_files(tmp_path, view=workspace.DISK, published=None)

    assert len(result) == 2
    # Keys should be absolute paths to data files
    data_csv_path = str(tmp_path / "data.csv")
    model_pkl_path = str(tmp_path / "subdir" / "model.pkl")
    assert data_csv_path in result
    assert model_pkl_path in result
    assert result[data_csv_path]["hash"] == "hash1"
    assert result[model_pkl_path]["hash"] == "hash2"


def test_discover_pvt_files_empty_directory(tmp_path: pathlib.Path) -> None:
    """Empty directory returns empty dict."""
    result = track.discover_pvt_files(tmp_path, view=workspace.DISK, published=None)

    assert result == {}


def test_discover_pvt_files_refuses_invalid(tmp_path: pathlib.Path) -> None:
    """Discovery collects unreadable metadata for command-specific refusal after ownership."""
    # Valid file
    track.write_pvt_file(
        tmp_path / "valid.csv.pvt",
        {"path": "valid.csv", "hash": "hash1", "size": 100},
    )
    # Invalid file
    (tmp_path / "invalid.csv.pvt").write_text("not: valid: yaml: [")

    unreadable = list[tuple[pathlib.Path, str]]()
    tracked = track.discover_pvt_files(
        tmp_path, unreadable=unreadable, view=workspace.DISK, published=None
    )
    assert len(tracked) == 1
    assert str(tmp_path / "valid.csv") in tracked
    with pytest.raises(exceptions.ValidationError, match=r"invalid\.csv\.pvt"):
        track.refuse_unreadable_pvt_files(
            unreadable,
            tracked,
            tmp_path / "cache",
            view=workspace.DISK,
            published=cache.Published(tmp_path / "cache"),
        )


def _helper_disk() -> workspace.Disk:
    """The run's view."""
    return workspace.DISK


def _helper_prediction_before_any_write() -> workspace.Foreseen:
    """A prediction's view before the run writes anything."""
    return workspace.Foreseen.empty()


@pytest.mark.skipif(os.geteuid() == 0, reason="root searches a directory whatever its mode")
@pytest.mark.parametrize(
    "made_view",
    [
        pytest.param(_helper_disk, id="the-run"),
        pytest.param(_helper_prediction_before_any_write, id="a-prediction"),
    ],
)
def test_discovery_raises_the_stat_error_of_a_sidecar_behind_an_unsearchable_directory(
    tmp_path: pathlib.Path, made_view: Callable[[], workspace.Disk | workspace.Foreseen]
) -> None:
    """``a.csv.pvt`` is a symlink to ``locked/b.pvt``, and ``locked`` cannot be searched, so its
    ``stat`` fails with ``EACCES``, not "no such file". Discovery raises that error, as
    ``Path.is_file`` on Python 3.13 does, so the run's start and each prediction of it refuse,
    naming the sidecar, rather than leave the tracked file out without a word."""
    locked = tmp_path / "locked"
    locked.mkdir()
    track.write_pvt_file(
        locked / "b.pvt", track.PvtData(path="a.csv", hash="0123456789abcdef", size=1)
    )
    (tmp_path / "a.csv.pvt").symlink_to(locked / "b.pvt")
    locked.chmod(0)
    try:
        with pytest.raises(PermissionError) as raised:
            track.discover_pvt_files(tmp_path, view=made_view(), published=None)
    finally:
        locked.chmod(0o755)

    assert raised.value.filename == str(tmp_path / "a.csv.pvt"), raised.value


def test_discover_pvt_files_finds_a_directory_by_its_listing_record(
    tmp_path: pathlib.Path,
) -> None:
    """The listing file beside a directory's .pvt is not itself discovered as a .pvt."""
    track.write_pvt_file(tmp_path / "images.pvt", _RECORD)
    (tmp_path / "images.pvt.listing").write_bytes(_LISTING)

    result = track.discover_pvt_files(tmp_path, view=workspace.DISK, published=None)

    assert result == {str(tmp_path / "images"): _RECORD}


def test_discover_pvt_files_reads_an_old_directory_pvt_with_one_warning_and_keeps_it(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """An old directory .pvt is discovered as its listing's record, not skipped as invalid, and
    the file is left as it was."""
    pvt_path = tmp_path / "images.pvt"
    pvt_path.write_text(_OLD_PVT)

    with caplog.at_level(logging.WARNING, logger="pivot.storage.track"):
        result = track.discover_pvt_files(tmp_path, view=workspace.DISK, published=None)

    assert result == {str(tmp_path / "images"): _RECORD}
    warnings = [record.getMessage() for record in caplog.records]
    assert len(warnings) == 1, warnings
    assert pvt_path.name in warnings[0] and "pivot track --force" in warnings[0], warnings
    assert pvt_path.read_text() == _OLD_PVT, "an old .pvt is never rewritten"
    assert [path.name for path in tmp_path.iterdir()] == ["images.pvt"]


def test_discover_pvt_files_keeps_a_backslash_in_the_data_path(tmp_path: pathlib.Path) -> None:
    """A backslash in a directory or file name stays in the key: it is never a separator."""
    (tmp_path / "dir\\with\\backslash").mkdir()
    track.write_pvt_file(
        tmp_path / "dir\\with\\backslash" / "f.csv.pvt",
        track.PvtData(path="f.csv", hash="hash1", size=1),
    )
    track.write_pvt_file(
        tmp_path / "a\\b.csv.pvt", track.PvtData(path="a\\b.csv", hash="hash2", size=1)
    )

    result = track.discover_pvt_files(tmp_path, view=workspace.DISK, published=None)

    assert sorted(result) == sorted(
        [str(tmp_path / "dir\\with\\backslash" / "f.csv"), str(tmp_path / "a\\b.csv")]
    )


def test_discover_pvt_files_never_reads_a_backslash_as_a_step_out_of_the_root(
    tmp_path: pathlib.Path,
) -> None:
    """``..\\..\\escaped.csv`` is one name beside its sidecar, not two steps up."""
    (tmp_path / "sub").mkdir()
    track.write_pvt_file(
        tmp_path / "sub" / "x.pvt",
        track.PvtData(path="..\\..\\escaped.csv", hash="hash1", size=1),
    )

    result = track.discover_pvt_files(tmp_path, view=workspace.DISK, published=None)

    assert list(result) == [str(tmp_path / "sub" / "..\\..\\escaped.csv")]


# Validation


def test_write_pvt_file_rejects_path_traversal(tmp_path: pathlib.Path) -> None:
    """Path with .. is rejected."""
    pvt_path = tmp_path / "data.pvt"
    data: track.PvtData = {
        "path": "../../../etc/passwd",
        "hash": "evil",
        "size": 666,
    }

    with pytest.raises(exceptions.SecurityValidationError, match=r"path traversal|\.\."):
        track.write_pvt_file(pvt_path, data)


# pvt_to_hash_info


@pytest.mark.parametrize(
    ("pvt_data", "expected"),
    [
        pytest.param(
            track.PvtData(path="data.csv", hash="abc123", size=3),
            {"hash": "abc123", "isexec": False},
            id="file",
        ),
        pytest.param(_RECORD, {"hash": _DIR_HASH, "size": 11, "nfiles": 2}, id="directory"),
    ],
)
def test_pvt_to_hash_info_records_a_file_by_hash_and_a_directory_by_its_listing_record(
    pvt_data: track.PvtData, expected: dict[str, object]
) -> None:
    assert track.pvt_to_hash_info(pvt_data) == expected


# tracked_members


def test_tracked_members_are_read_from_the_listing_file_beside_the_pvt(
    tmp_path: pathlib.Path,
) -> None:
    track.write_pvt_file(tmp_path / "images.pvt", _RECORD)
    (tmp_path / "images.pvt.listing").write_bytes(_LISTING)

    assert (
        track.tracked_members(
            tmp_path / "images",
            _RECORD,
            cache_dir=None,
            published=cache.Published(None),
            view=workspace.DISK,
        )
        == _MEMBERS
    )


def test_tracked_members_fall_back_to_the_cache_object_at_the_directory_hash(
    tmp_path: pathlib.Path,
) -> None:
    """Without the .pvt.listing file, the listing is the cache object `pivot track` stored at
    the directory's hash."""
    cache_dir = tmp_path / "cache"
    cache_object = cache_dir / _DIR_HASH[:2] / _DIR_HASH[2:]
    cache_object.parent.mkdir(parents=True)
    cache_object.write_bytes(_LISTING)
    track.write_pvt_file(tmp_path / "images.pvt", _RECORD)

    assert (
        track.tracked_members(
            tmp_path / "images",
            _RECORD,
            cache_dir,
            published=cache.Published(cache_dir),
            view=workspace.DISK,
        )
        == _MEMBERS
    )


def test_tracked_members_refuse_a_listing_file_that_does_not_hash_to_the_pvt(
    tmp_path: pathlib.Path,
) -> None:
    """A hand-edited listing file is refused, naming it, rather than trusted."""
    track.write_pvt_file(tmp_path / "images.pvt", _RECORD)
    (tmp_path / "images.pvt.listing").write_bytes(_LISTING.replace(b"a.txt", b"b.txt"))

    with pytest.raises(exceptions.CorruptListingError, match=r"images\.pvt\.listing"):
        track.tracked_members(
            tmp_path / "images",
            _RECORD,
            cache_dir=None,
            published=cache.Published(None),
            view=workspace.DISK,
        )


def test_tracked_members_read_the_pvt_a_restore_of_the_run_writes(tmp_path: pathlib.Path) -> None:
    """The run's earlier writes restore ``images.pvt`` as an older pivot's, its files inline, in
    place of this format's .pvt on disk, which no listing file or cache object backs. The listing
    is the one the restored .pvt holds, read from its object through the view, as the run reads
    the file the restore leaves."""
    track.write_pvt_file(tmp_path / "images.pvt", _RECORD)
    data = _OLD_PVT.encode()
    key = xxhash.xxh64(data).hexdigest()
    cache_dir = tmp_path / "cache"
    cache_object = cache_dir / key[:2] / key[2:]
    cache_object.parent.mkdir(parents=True)
    cache_object.write_bytes(data)
    view = workspace.Foreseen.empty()
    view.restore(
        tmp_path / "images.pvt",
        restore_record.Restored(types.FileHash(hash=key, isexec=False), None),
    )

    members = track.tracked_members(
        tmp_path / "images",
        _RECORD,
        cache_dir=None,
        published=cache.Published(cache_dir),
        view=view,
    )

    assert members == _MEMBERS


# Discovery through a prediction's view


def test_discover_pvt_files_finds_a_pvt_inside_a_directory_the_run_restores(
    tmp_path: pathlib.Path,
) -> None:
    """The run's earlier writes restore ``d``, whose listing holds ``c.csv.pvt``; nothing stands
    at ``d`` on disk. Discovery through the view lists ``d`` as the writes leave it and reads the
    sidecar from its object, as the run's discovery once the restore ran finds it."""
    data = b"path: c.csv\nhash: '0123456789abcdef'\nsize: 1\n"
    key = xxhash.xxh64(data).hexdigest()
    cache_dir = tmp_path / "cache"
    cache_object = cache_dir / key[:2] / key[2:]
    cache_object.parent.mkdir(parents=True)
    cache_object.write_bytes(data)
    root = tmp_path / "project"
    root.mkdir()
    members = listing.DirListing(
        files=[types.DirManifestEntry(relpath="c.csv.pvt", hash=key, size=len(data), isexec=False)],
        empty_dirs=[],
    )
    view = workspace.Foreseen.empty()
    view.restore(
        root / "d",
        restore_record.Restored(types.DirHash(hash="1" * 16, size=len(data), nfiles=1), members),
    )

    found = track.discover_pvt_files(root, view=view, published=cache.Published(cache_dir))

    assert found == {
        str(root / "d" / "c.csv"): track.PvtData(path="c.csv", hash="0123456789abcdef", size=1)
    }


def test_data_path_for_reads_the_sidecar_beside_a_pvt_through_the_view(
    tmp_path: pathlib.Path,
) -> None:
    """``x.pvt`` has its own sidecar ``x.pvt.pvt`` on disk, which the run's earlier writes
    remove: on the disk ``x.pvt`` is data, through the view it is the sidecar of ``x``."""
    (tmp_path / "x.pvt").write_text("data\n")
    (tmp_path / "x.pvt.pvt").write_text("path: x.pvt\nhash: '0123456789abcdef'\nsize: 5\n")
    view = workspace.Foreseen.empty()
    view.remove([tmp_path / "x.pvt.pvt"])

    on_disk = track.data_path_for(tmp_path / "x.pvt", view=workspace.DISK)
    through = track.data_path_for(tmp_path / "x.pvt", view=view)

    assert (on_disk, through) == (tmp_path / "x.pvt", tmp_path / "x")


def test_an_occupant_the_run_removes_first_is_none_through_the_view(tmp_path: pathlib.Path) -> None:
    """A FIFO stands at a tracked path: on the disk it is the occupant a restore does not
    replace; through the view of a removal of it that runs first, nothing occupies the path."""
    fifo = tmp_path / "data.csv"
    os.mkfifo(fifo)
    view = workspace.Foreseen.empty()
    view.remove([fifo])

    assert (track.occupant(fifo, view=workspace.DISK), track.occupant(fifo, view=view)) == (
        "a FIFO",
        None,
    )


# Directory .pvt files an older pivot wrote, with the directory's files inline


def test_read_pvt_file_reads_an_old_directory_pvt_as_its_listing_record_warning_once(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """It reads as the record of the listing its inline files make; one warning names the .pvt
    and how to convert it. The .pvt is never rewritten and no listing file is written beside it."""
    pvt_path = tmp_path / "images.pvt"
    pvt_path.write_text(_OLD_PVT)

    with caplog.at_level(logging.WARNING, logger="pivot.storage.track"):
        first = track.read_pvt_file(pvt_path)
        second = track.read_pvt_file(pvt_path)

    assert first == second == _RECORD
    warnings = [record.getMessage() for record in caplog.records]
    assert len(warnings) == 1, warnings
    assert pvt_path.name in warnings[0] and "pivot track --force" in warnings[0], warnings
    assert pvt_path.read_text() == _OLD_PVT, "an old .pvt is never rewritten"
    assert [path.name for path in tmp_path.iterdir()] == ["images.pvt"]


def _helper_touch(path: pathlib.Path, seconds: int) -> None:
    """Give ``path`` the mtime ``seconds``, as an edit of it does."""
    os.utime(path, ns=(seconds * 1_000_000_000, seconds * 1_000_000_000))


def _helper_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage() for record in caplog.records if record.name == "pivot.storage.track"
    ]


@pytest.mark.parametrize(
    ("beside", "named"),
    [
        pytest.param({}, ("images.pvt",), id="old-format"),
        pytest.param(
            {"images.pvt.listing": _LISTING},
            ("images.pvt", "images.pvt.listing"),
            id="stale-listing-beside-it",
        ),
    ],
)
def test_an_old_directory_pvt_is_named_once_until_it_changes_on_disk(
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
    beside: dict[str, bytes],
    named: tuple[str, ...],
) -> None:
    """Reads of an older pivot's directory .pvt, alone or with a listing this pivot wrote before
    beside it, name it once while it is unchanged on disk, and again once it changes, as a
    long-lived process reads it."""
    pvt_path = tmp_path / "images.pvt"
    pvt_path.write_text(_OLD_PVT)
    for name, data in beside.items():
        (tmp_path / name).write_bytes(data)
    _helper_touch(pvt_path, 1)

    with caplog.at_level(logging.WARNING, logger="pivot.storage.track"):
        for _ in range(2):
            track.read_pvt_file(pvt_path)
        once = _helper_warnings(caplog)
        _helper_touch(pvt_path, 2)
        for _ in range(2):
            track.read_pvt_file(pvt_path)

    assert len(once) == 1, once
    warnings = _helper_warnings(caplog)
    assert len(warnings) == 2, warnings
    assert all(name in warning for name in named for warning in warnings), warnings


def test_an_old_directory_pvt_names_its_stale_listing_again_once_it_comes_back(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """An older pivot's directory .pvt with a listing this pivot wrote beside it is named with
    the `git rm` that removes the listing; once the listing is gone a read names the older
    format alone, and when the listing comes back (checked out again) the next read gives the
    `git rm` advice again, though the .pvt never changed. A read of the .pvt rewritten in this
    pivot's format and then put back, at the same modification time, names it again too."""
    pvt_path = tmp_path / "images.pvt"
    pvt_path.write_text(_OLD_PVT)
    stale = tmp_path / "images.pvt.listing"
    _helper_touch(pvt_path, 1)

    with caplog.at_level(logging.WARNING, logger="pivot.storage.track"):
        for beside in (True, True, False, True):
            if beside:
                stale.write_bytes(_LISTING)
            else:
                stale.unlink()
            track.read_pvt_file(pvt_path)
        stale.unlink()
        track.write_pvt_file(pvt_path, _RECORD)
        track.read_pvt_file(pvt_path)
        pvt_path.write_text(_OLD_PVT)
        _helper_touch(pvt_path, 1)
        track.read_pvt_file(pvt_path)

    warnings = _helper_warnings(caplog)
    assert ["images.pvt.listing" in warning for warning in warnings] == [True, False, True, False]
    assert len(set(warnings)) == 2, warnings


def test_discover_pvt_files_names_a_skipped_pvt_once_until_it_changes_on_disk(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A .pvt discovery leaves out is named once across two discoveries, as a pull and the
    checkout it runs discover, and again once it changes on disk."""
    pvt_path = tmp_path / "broken.csv.pvt"
    pvt_path.write_text("path: [unclosed\n")
    _helper_touch(pvt_path, 1)

    with caplog.at_level(logging.WARNING, logger="pivot.storage.track"):
        for _ in range(2):
            assert track.discover_pvt_files(tmp_path, view=workspace.DISK, published=None) == {}
        once = _helper_warnings(caplog)
        _helper_touch(pvt_path, 2)
        for _ in range(2):
            track.discover_pvt_files(tmp_path, view=workspace.DISK, published=None)

    assert len(once) == 1, once
    warnings = _helper_warnings(caplog)
    assert len(warnings) == 2, warnings
    assert all(str(pvt_path) in warning for warning in warnings), warnings


def test_discover_pvt_files_names_a_skip_again_once_a_read_found_it_gone(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A .pvt left out because its path leads out of the project through a symbolic link, then
    read with the link moved inside (which draws another warning), is named again when the link
    is moved back out, though the .pvt never changed: the read in between showed that problem
    gone. Read again with nothing changed, it is not named."""
    root = tmp_path / "project"
    (root / "inside").mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    link = root / "link"
    pvt_path = root / "x.csv.pvt"
    track.write_pvt_file(pvt_path, track.PvtData(path="link/x.csv", hash="0" * 16, size=1))
    _helper_touch(pvt_path, 1)

    with caplog.at_level(logging.WARNING, logger="pivot.storage.track"):
        for target in (outside, outside, root / "inside", outside, outside):
            link.unlink(missing_ok=True)
            link.symlink_to(target, target_is_directory=True)
            assert track.discover_pvt_files(root, view=workspace.DISK, published=None) == (
                {str(link / "x.csv"): track.read_pvt_file(pvt_path)} if target != outside else {}
            )

    warnings = _helper_warnings(caplog)
    assert ["outside the project root" in warning for warning in warnings] == [True, False, True]
    assert "is not the .pvt's own name" in warnings[1]


def test_tracked_members_of_an_old_directory_pvt_are_the_files_it_lists(
    tmp_path: pathlib.Path,
) -> None:
    """With no listing file and no cache, the old .pvt's inline files are the members."""
    pvt_path = tmp_path / "images.pvt"
    pvt_path.write_text(_OLD_PVT)
    pvt_data = track.read_pvt_file(pvt_path)
    assert pvt_data is not None

    assert (
        track.tracked_members(
            tmp_path / "images",
            pvt_data,
            cache_dir=None,
            published=cache.Published(None),
            view=workspace.DISK,
        )
        == _MEMBERS
    )
    assert pvt_path.read_text() == _OLD_PVT, "an old .pvt is never rewritten"


_OLD_ENTRY = f"\n- relpath: a.txt\n  hash: {_A}\n  size: 1\n  isexec: false"


@pytest.mark.parametrize(
    "manifest",
    [
        pytest.param(_OLD_ENTRY.replace("a.txt", "../outside.txt"), id="traversal"),
        pytest.param(_OLD_ENTRY.replace(_A, "not-a-hash"), id="bad-hash"),
        pytest.param(_OLD_ENTRY * 2, id="duplicate-path"),
    ],
)
def test_read_pvt_file_refuses_an_old_directory_pvt_whose_files_are_unsafe_or_malformed(
    tmp_path: pathlib.Path, manifest: str
) -> None:
    pvt_path = tmp_path / "images.pvt"
    pvt_path.write_text(
        f"path: images\nhash: 9f3a1c2b4d5e6f70\nsize: 1\nnum_files: 1\nmanifest:{manifest}\n"
    )

    assert track.read_pvt_file(pvt_path) is None


# restore_target: a .pvt restores its file only inside the project


def test_restore_target_takes_the_name_pivot_track_writes(tmp_path: pathlib.Path) -> None:
    """The sidecar's own name is the file beside it, with nothing to say about it."""
    (tmp_path / "sub").mkdir()

    target = track.restore_target(
        tmp_path / "sub" / "data.csv.pvt", "data.csv", tmp_path, view=workspace.DISK
    )

    assert target == track.RestoreTarget(tmp_path / "sub" / "data.csv", None)


@pytest.mark.parametrize("value", ["", ".", "./"])
def test_restore_target_skips_a_pvt_whose_path_names_no_file(
    tmp_path: pathlib.Path, value: str
) -> None:
    """Such a value names the directory holding the .pvt, which a restore would replace."""
    (tmp_path / "sub").mkdir()

    target = track.restore_target(
        tmp_path / "sub" / "dot.pvt", value, tmp_path, view=workspace.DISK
    )

    assert target.path is None
    assert target.warning == (
        f"Skipping sub/dot.pvt: its path {value!r} names no file; set path: to the name of the "
        "file or directory beside the .pvt."
    )


def test_restore_target_skips_a_sidecar_literally_named_pvt(tmp_path: pathlib.Path) -> None:
    """A file named '.pvt' has own name ''; clause b must run before clause a, or '' matches
    clause a and the .pvt restores its own directory, which checkout --force then replaces."""
    (tmp_path / "sub").mkdir()

    target = track.restore_target(tmp_path / "sub" / ".pvt", "", tmp_path, view=workspace.DISK)

    assert target.path is None, target
    assert "names no file" in (target.warning or ""), target


def test_restore_target_skips_a_pvt_whose_file_lies_outside_the_project(
    tmp_path: pathlib.Path,
) -> None:
    """The file's directory is resolved: a symlink out of the project takes the file with it."""
    root = tmp_path / "project"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "link").symlink_to(outside, target_is_directory=True)

    target = track.restore_target(root / "x.pvt", "link/x.csv", root, view=workspace.DISK)

    assert target.path is None
    assert target.warning == (
        f"Skipping x.pvt: its path 'link/x.csv' resolves to '{outside / 'x.csv'}', outside the "
        f"project root '{root}'. A .pvt restores its file only inside the project; move it "
        "beside its data and set path: to the data's name."
    )


def test_restore_target_skips_a_pvt_whose_path_cannot_be_resolved(tmp_path: pathlib.Path) -> None:
    """Where a path leads is unknown when it cannot be resolved, so it is not restored."""
    target = track.restore_target(tmp_path / "x.pvt", "sub\0/x.csv", tmp_path, view=workspace.DISK)

    assert target.path is None
    assert "outside the project root" in (target.warning or "")


def test_restore_target_takes_a_file_under_a_symlink_inside_the_project(
    tmp_path: pathlib.Path,
) -> None:
    """An in-project symlink keeps working, and the reader is told the names disagree."""
    (tmp_path / "data_real").mkdir()
    (tmp_path / "dlink").symlink_to("data_real", target_is_directory=True)

    target = track.restore_target(tmp_path / "y.pvt", "dlink/y.csv", tmp_path, view=workspace.DISK)

    assert target.path == tmp_path / "dlink" / "y.csv"
    assert target.warning == (
        "y.pvt: its path 'dlink/y.csv' is not the .pvt's own name 'y'. 'pivot checkout' with no "
        "target, 'pivot pull' and 'pivot repro --checkout-missing' restore 'dlink/y.csv'; "
        "'pivot checkout y.pvt', 'pivot get', 'pivot update' and 'pivot push' use the file named "
        "'y' beside the .pvt. Set path: to that name, the form 'pivot track' writes."
    )


def test_discover_pvt_files_leaves_out_a_pvt_that_leads_out_of_the_project(
    tmp_path: pathlib.Path,
) -> None:
    """Every command reads the discovery, so one skip keeps all of them inside the project."""
    root = tmp_path / "project"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "link").symlink_to(outside, target_is_directory=True)
    (root / "x.pvt").write_text("path: link/x.csv\nhash: hash1\nsize: 5\n")
    (root / "dot.pvt").write_text("path: .\nhash: hash2\nsize: 5\n")
    track.write_pvt_file(root / "kept.csv.pvt", track.PvtData(path="kept.csv", hash="h", size=1))

    result = track.discover_pvt_files(root, view=workspace.DISK, published=None)

    assert list(result) == [str(root / "kept.csv")]


@pytest.mark.parametrize("reader", ["load", "refuse"])
def test_load_pvt_and_refuse_unreadable_deep_yaml_under_safeloader(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, reader: str
) -> None:
    monkeypatch.setattr(track, "_Loader", yaml.SafeLoader)
    path = tmp_path / "bad.txt.pvt"
    content = recursion_gc_cases._helper_storage_yaml(550).encode()
    path.write_bytes(content)
    if reader == "load":
        assert track._load_pvt(path, workspace.DISK, None) == "YAML is nested too deep"
    else:
        with pytest.raises(exceptions.ValidationError) as error:
            track.refuse_unreadable_pvt_files(
                [(path, "YAML is nested too deep")],
                {},
                tmp_path,
                view=workspace.DISK,
                published=cache.Published(tmp_path),
            )
        assert str(error.value) == (
            f"Cannot read .pvt file {path}: YAML is nested too deep; restore the sidecar from "
            + f"version control or run `pivot track --force {path.with_suffix('')}` to repair it"
        )
        deep_input_support.assert_no_generic_report(str(error.value))
    assert path.read_bytes() == content


def test_load_pvt_stack_allowed_yaml_keeps_foreign_format(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(track, "_Loader", yaml.SafeLoader)
    depth = (sys.getrecursionlimit() - recursion_gc_support._helper_stack_depth() - 40) // 2
    path = tmp_path / "bad.txt.pvt"
    path.write_text(recursion_gc_cases._helper_storage_yaml(depth))
    assert track._load_pvt(path, workspace.DISK, None) is None
    track.refuse_unreadable_pvt_files(
        [(path, "foreign format")],
        {},
        tmp_path,
        view=workspace.DISK,
        published=cache.Published(tmp_path),
    )
