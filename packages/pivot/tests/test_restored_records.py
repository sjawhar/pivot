"""The pipes a child Pivot starts asks the parent for an object's bytes on (`restored_records`):
the parent's serve of each ask (`serve`, through `view_finder.asked`), and the reads of either
end (`_Reader`)."""

import os
import pathlib

import pytest
import xxhash

from pivot import path_walk, restored_records, view_finder
from pivot.storage import cache


def _helper_objects(root: pathlib.Path, objects: dict[str, bytes]) -> view_finder.ObjectBytes:
    """The bytes of each object of `objects`, by key, which only a download of the run publishes
    into the cache under `root`."""
    published = cache.Published(root / "cache", read_object=objects.get)
    published.add_row(list(objects), {})
    return view_finder.ObjectBytes(published, frozenset(objects))


def test_an_ask_that_is_no_text_is_answered_as_failed_and_the_next_ask_served(
    tmp_path: pathlib.Path,
) -> None:
    """A child's end of the ask pipe carries a line that is no UTF-8 text (a process the child
    left wrote it): it names no object, so it is answered as failed, and the child's next ask gets
    its object's bytes."""
    data = b"VALUE = 1\n"
    key = xxhash.xxh64(data).hexdigest()
    placed = tmp_path / "proj" / "gen_mod.py"
    records = {str(placed): restored_records.record(0o100444, restored_records.digest_payload(key))}

    with view_finder.asked(_helper_objects(tmp_path, {key: data})) as ask:
        assert ask is not None
        os.write(ask[0], b"\xff\xfe\n")
        answer = os.read(ask[1], 2)
        read = restored_records.RecordsBackend(records, path_walk, ask).read_bytes(str(placed))

    assert answer == b"-\n"
    assert read == data


class _CountedReads:
    """`os`, for `restored_records`, each `read` of it counted."""

    def __init__(self) -> None:
        self.reads: int = 0

    def __getattr__(self, name: str) -> object:
        return getattr(os, name)

    def read(self, fd: int, size: int) -> bytes:
        self.reads += 1
        return os.read(fd, size)


def test_a_reader_takes_what_the_pipe_holds_and_keeps_the_rest_for_its_next_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A parent's answer arrives on the pipe whole: a size line, its bytes, then the next answer's
    line. The line takes one read, and the bytes and the next line come from what that read
    took, in their order."""
    counted = _CountedReads()
    monkeypatch.setattr(restored_records, "_os", counted)
    held, written = os.pipe()
    try:
        os.write(written, b"10\n0123456789-\n")
        reader = restored_records._Reader(held)
        read = (reader.line(), reader.exactly(10), reader.line())
    finally:
        os.close(held)
        os.close(written)

    assert read == (b"10", b"0123456789", b"-")
    assert counted.reads == 1


def test_a_reader_whose_pipe_ends_mid_answer_fails() -> None:
    """The parent's end closes after 3 of the 10 bytes its answer names: the read fails as a read
    of a file that cannot be read does, and a line cut short is no line."""
    held, written = os.pipe()
    try:
        os.write(written, b"10\nabc")
        os.close(written)
        reader = restored_records._Reader(held)
        size = reader.line()
        with pytest.raises(OSError, match="ended early"):
            reader.exactly(10)
    finally:
        os.close(held)
    cut, cut_written = os.pipe()
    try:
        os.write(cut_written, b"abc")
        os.close(cut_written)
        line = restored_records._Reader(cut).line()
    finally:
        os.close(cut)

    assert size == b"10"
    assert line is None
