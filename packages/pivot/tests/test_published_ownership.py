from __future__ import annotations

import functools
import json
import os
import shutil
from typing import TYPE_CHECKING, Literal

import pytest
import xxhash
import yaml

from pivot import exceptions, types
from pivot.storage import cache, listing, ownership, state, workspace
from tests import buckets, helpers
from tests import test_status_run_cache_walk as walk
from tests.cli import test_shared_run_cache as shared

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable

    import click.testing

bucket = walk.bucket

type _Evidence = Literal["lock-listing", "current-content", "no-commit-link"]
_EVIDENCE: tuple[_Evidence, ...] = ("lock-listing", "current-content", "no-commit-link")

# The predictions (``walk._PREDICTIONS``) each case of the tests that compare them with the run
# reads in the normal test job, by its node name; between them the parts read each one
_PARTS: dict[str, tuple[str, ...]] = {
    "test_downloaded_ownership_evidence_matches_repro[lock-listing]": ("status",),
    "test_downloaded_ownership_evidence_matches_repro[current-content]": ("dry_run",),
    "test_downloaded_ownership_evidence_matches_repro[no-commit-link]": ("leave_out",),
    "test_downloaded_ownership_evidence_does_not_claim_an_unlisted_user_sidecar": ("api",),
    "test_a_sidecar_linked_to_an_object_an_earlier_row_downloads_is_read_as_repro_reads_it"
    + "[names-the-output]": ("dry_run",),
    "test_a_sidecar_linked_to_an_object_an_earlier_row_downloads_is_read_as_repro_reads_it"
    + "[names-another-path]": ("status",),
    "test_a_sidecar_linked_to_an_object_an_earlier_row_downloads_is_read_as_repro_reads_it"
    + "[not-a-pvt]": ("leave_out",),
}

# The full grid: each of those cases, reading every prediction
_FULL = list(_PARTS)

# The cases of the range PIVOT_DIFFERENTIAL_SEEDS names, which read every prediction
_SEEDED = helpers.seeded_cases(_FULL, [])


def _surfaces(request: pytest.FixtureRequest) -> tuple[str, ...]:
    """The predictions the case of ``request`` reads: every one (``walk._PREDICTIONS``) where the
    range ``PIVOT_DIFFERENTIAL_SEEDS`` names takes it, else its part (``_PARTS``)."""
    case = request.node.name
    return walk._PREDICTIONS if case in _SEEDED else _PARTS[case]


_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def a(tree: dict[str, str]) -> Annotated[dict[str, str], directory]:
    return tree


@stage
def b(tree: dict[str, str]) -> Annotated[dict[str, str], directory]:
    return tree


with Pipeline("p") as pipeline:
    a(pipeline.input("a.yaml", t=dict[str, str]))
    b(pipeline.input("b.yaml", t=dict[str, str]))
"""


def _helper_tree(value: str) -> dict[str, str]:
    data = value.encode()
    return {
        "value.txt": value,
        "value.txt.pvt": (
            f"path: value.txt\nhash: {xxhash.xxh64(data).hexdigest()}\nsize: {len(data)}\n"
        ),
    }


def _helper_pending_ownership(
    runner: click.testing.CliRunner, root: pathlib.Path, evidence: _Evidence
) -> pathlib.Path:
    old = _helper_tree("old\n")
    raw = root / "data" / "raw" / "b.yaml"
    walk._invoke(runner, "repro", "p/b", "--push")
    output = root / "data" / "p" / "b"
    sidecar = output / "value.txt.pvt"
    sidecar_hash = cache.hash_file(sidecar)[0]
    ((_, old_record),) = shared._lock_data(root, "p/b")["output_hashes"].items()
    walk._invoke(runner, "repro", "p/a", "--push")
    locked_tree = {
        "lock-listing": old,
        "current-content": _helper_tree("middle\n"),
        "no-commit-link": {"value.txt": "middle\n"},
    }[evidence]
    raw.write_text(yaml.safe_dump(locked_tree))
    walk._invoke(runner, "repro", "p/b", "--push")
    lock_path = shared._stage_lock_path(root, "p/b")
    locked_bytes = lock_path.read_bytes()
    raw.write_text(yaml.safe_dump({"value.txt": "new\n"}))
    walk._invoke(runner, "repro", "p/b", "--push")
    shutil.rmtree(output)
    output.mkdir()
    for name, text in old.items():
        (output / name).write_text(text)
    lock_path.write_bytes(locked_bytes)
    objects = root / ".pivot" / "cache" / "files"
    cache.get_cache_path(objects, sidecar_hash).unlink()
    if evidence == "lock-listing":
        (root / ".pivot" / "stages" / "p" / "b=.listing").unlink()
        cache.get_cache_path(objects, old_record["hash"]).unlink()
    shared._stage_lock_path(root, "p/a").unlink()
    shutil.rmtree(root / "data" / "p" / "a")
    shutil.rmtree(root / ".pivot" / "state.lmdb")
    if evidence == "no-commit-link":
        sidecar.unlink()
        sidecar.symlink_to(cache.get_cache_path(objects, sidecar_hash))
        with state.StateDB(root / ".pivot") as state_db:
            state_db.add_no_commit_pvt_members("p/b", {"data/p/b/value.txt.pvt": sidecar_hash})
        assert sidecar.is_symlink() and not sidecar.exists()
    else:
        with state.open_readonly(root / ".pivot", create=False) as state_db:
            assert state_db is None or state_db.get_no_commit_record("p/b") is None
    assert not cache.get_cache_path(objects, sidecar_hash).exists()
    return output


@pytest.mark.parametrize("evidence", _EVIDENCE)
def test_downloaded_ownership_evidence_matches_repro(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: buckets.S3Bucket,
    evidence: _Evidence,
    request: pytest.FixtureRequest,
) -> None:
    """An earlier row downloads the ownership evidence a later directory restore reads. Each
    prediction the case reads (``_PARTS``) agrees with the run."""
    old = yaml.safe_dump(_helper_tree("old\n"))
    with walk._clone(
        runner,
        tmp_path,
        bucket.remote.url,
        _PIPELINE,
        {"data/raw/a.yaml": old, "data/raw/b.yaml": old},
    ) as root:
        walk._helper_config(root, bucket.remote.url, cache={"checkout_mode": ["copy"]})
        output = _helper_pending_ownership(runner, root, evidence)
        dry_run = walk._invoke(runner, "repro", "--dry-run", "--json", "--remote-run-cache")
        foreseen = json.loads(dry_run.stdout)["stages"]["p/b"]
        assert "value.txt" not in foreseen["reason"], foreseen
        predicted, ran = walk._helper_every_outcome(runner, root, surfaces=_surfaces(request))

        assert {stage: outcome for stage, (outcome, _) in ran.items()} == {
            "p/a": "run_cache",
            "p/b": "run_cache",
        }
        walk._helper_assert_every_agrees(predicted, ran)
        assert (output / "value.txt").read_text() == "new\n"
        assert not (output / "value.txt.pvt").exists()


def test_downloaded_ownership_evidence_does_not_claim_an_unlisted_user_sidecar(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: buckets.S3Bucket,
    request: pytest.FixtureRequest,
) -> None:
    """A user's tracked file and its sidecar sit in p/b's output, recorded by no lock, row or
    record of p/b. The decision still takes p/b's remote row, and the restore refuses at its
    ownership check, a failure of the step that keeps the decided outcome (``run_cache``) on
    each prediction the case reads (``_PARTS``); the user's files and the old output stay. A
    prediction that claimed the user's sidecar from what an earlier row downloads would foresee
    the restore instead, as the dry run's reason for p/b shows."""
    old = yaml.safe_dump(_helper_tree("old\n"))
    with walk._clone(
        runner,
        tmp_path,
        bucket.remote.url,
        _PIPELINE,
        {"data/raw/a.yaml": old, "data/raw/b.yaml": old},
    ) as root:
        walk._helper_config(root, bucket.remote.url, cache={"checkout_mode": ["copy"]})
        output = _helper_pending_ownership(runner, root, "current-content")
        user = _helper_tree("user\n")
        (output / "user.txt").write_text(user["value.txt"])
        user_sidecar = user["value.txt.pvt"].replace("path: value.txt", "path: user.txt")
        (output / "user.txt.pvt").write_text(user_sidecar)
        dry_run = walk._invoke(runner, "repro", "--dry-run", "--json", "--remote-run-cache")
        foreseen = json.loads(dry_run.stdout)["stages"]["p/b"]
        predicted, ran = walk._helper_every_outcome(runner, root, surfaces=_surfaces(request))

        assert ran["p/a"][0] == "run_cache"
        assert ran["p/b"][0] == "run_cache"
        walk._helper_assert_every_agrees(predicted, ran)
        assert "data/p/b/user.txt" in foreseen["reason"], foreseen
        assert (output / "value.txt").read_text() == "old\n"
        assert (output / "user.txt").read_text() == "user\n"
        assert (output / "user.txt.pvt").read_text() == user_sidecar


# p/a writes its input's text as a file; p/b writes a directory, as _PIPELINE's p/b does.
_LINKED_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def a(text: str) -> str:
    return text


@stage
def b(tree: dict[str, str]) -> Annotated[dict[str, str], directory]:
    return tree


with Pipeline("p") as pipeline:
    a(pipeline.input("a.txt", t=str))
    b(pipeline.input("b.yaml", t=dict[str, str]))
"""

# The bytes of an object a sidecar links to, and whether reading them as that sidecar refuses
# replacing the output named ``b`` beside it.
_LINKED_OBJECTS = [
    pytest.param("path: b\nhash: 0123456789abcdef\nsize: 1\n", True, id="names-the-output"),
    pytest.param(
        "path: other.txt\nhash: 0123456789abcdef\nsize: 1\n", False, id="names-another-path"
    ),
    pytest.param("plain text\n", True, id="not-a-pvt"),
]


def _helper_linked_sidecar(runner: click.testing.CliRunner, root: pathlib.Path) -> pathlib.Path:
    """Run and push both stages with their rows, then leave only p/a's remote row to restore
    p/a, whose read downloads p/a's object K, and p/b's output missing with its sidecar
    `data/p/b.pvt` a symlink to K's path in the cache, dangling until that download. Returns
    p/b's output."""
    walk._invoke(runner, "repro", "--push")
    a_lock = shared._lock_data(root, "p/a")
    ((identity, record),) = a_lock["output_hashes"].items()
    assert "output_paths" in a_lock
    objects = root / ".pivot" / "cache" / "files"
    (root / a_lock["output_paths"][identity]).unlink()
    shared._stage_lock_path(root, "p/a").unlink()
    cache.get_cache_path(objects, record["hash"]).unlink()
    shutil.rmtree(root / ".pivot" / "state.lmdb")
    output = root / "data" / "p" / "b"
    shutil.rmtree(output)
    sidecar = output.with_name("b.pvt")
    sidecar.symlink_to(cache.get_cache_path(objects, record["hash"]))
    assert sidecar.is_symlink() and not sidecar.exists()
    return output


@pytest.mark.parametrize(("text", "refused"), _LINKED_OBJECTS)
def test_a_sidecar_linked_to_an_object_an_earlier_row_downloads_is_read_as_repro_reads_it(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: buckets.S3Bucket,
    text: str,
    refused: bool,
    request: pytest.FixtureRequest,
) -> None:
    """p/b's output is missing and its sidecar is a symlink to p/a's object K, which only p/a's
    remote row brings. The run downloads K with that row, then reads the sidecar through the link
    before it restores p/b: K's bytes as a .pvt naming p/b's output, or bytes that are no .pvt,
    refuse the restore, and a .pvt naming another path lets it through. Each prediction the case
    reads (``_PARTS``) reads K's bytes from the remote and agrees in each outcome, the dry run in
    its reason for p/b too, and the run leaves the output as foreseen."""
    files = {"data/raw/a.txt": text, "data/raw/b.yaml": yaml.safe_dump({"value.txt": "v\n"})}
    with walk._clone(runner, tmp_path, bucket.remote.url, _LINKED_PIPELINE, files) as root:
        walk._helper_config(root, bucket.remote.url, cache={"checkout_mode": ["copy"]})
        output = _helper_linked_sidecar(runner, root)
        dry_run = walk._invoke(runner, "repro", "--dry-run", "--json", "--remote-run-cache")
        foreseen = json.loads(dry_run.stdout)["stages"]["p/b"]
        predicted, ran = walk._helper_every_outcome(runner, root, surfaces=_surfaces(request))

        walk._helper_assert_every_agrees(predicted, ran)
        assert ("data/p/b.pvt" in foreseen["reason"]) is refused, foreseen
        assert output.exists() is not refused


def test_published_ownership_parts_cover_every_prediction() -> None:
    """Each case of the tests above has a part (``_PARTS``) of the predictions, never empty, and
    no part names another case; between them the parts read each prediction. A range
    ``PIVOT_DIFFERENTIAL_SEEDS`` names is one of the full grid (``_FULL``)."""
    evidence_test = test_downloaded_ownership_evidence_matches_repro.__name__
    linked_test = (
        test_a_sidecar_linked_to_an_object_an_earlier_row_downloads_is_read_as_repro_reads_it
    ).__name__
    cases = {
        *(f"{evidence_test}[{evidence}]" for evidence in _EVIDENCE),
        test_downloaded_ownership_evidence_does_not_claim_an_unlisted_user_sidecar.__name__,
        *(f"{linked_test}[{param.id}]" for param in _LINKED_OBJECTS),
    }
    outside = helpers.seeded_range_outside(_FULL)

    assert set(_PARTS) == cases
    for case, part in _PARTS.items():
        assert part and set(part) <= set(walk._PREDICTIONS), case
    assert {surface for part in _PARTS.values() for surface in part} == set(walk._PREDICTIONS)
    assert outside is None, outside


@pytest.mark.parametrize("recorded", [None, "abcdef0000000001"], ids=["absent", "mismatched"])
@pytest.mark.usefixtures("set_project_root")
def test_a_downloaded_object_does_not_supply_a_missing_no_commit_claim(
    tmp_path: pathlib.Path, recorded: str | None
) -> None:
    objects = tmp_path / ".pivot" / "cache" / "files"
    content = "abcdef0000000002"
    published = cache.Published(objects)
    published.add_row({content}, {})
    output = tmp_path / "out"
    output.mkdir()
    sidecar = output / "value.txt.pvt"
    sidecar.symlink_to(cache.get_cache_path(objects, content))
    (output / "value.txt").write_text("old\n")
    record = (
        None
        if recorded is None
        else types.NoCommitRecord(pvt_members={"out/value.txt.pvt": recorded})
    )
    claims = ownership.stage_claims(
        tmp_path, {}, record, cache_dir=objects, published=published, view=workspace.DISK
    )

    target = ownership.ForcedRestore(
        replacement=ownership.stage_output(output, "p/b"),
        restored=None,
        claims=lambda: claims,
        published=published,
        view=workspace.DISK,
    )
    assert claims["no_commit"] == {}
    refusal = ownership.forced_restore_refusal(tmp_path, [target])
    assert refusal is not None
    assert "value.txt.pvt" in str(refusal)
    assert sidecar.is_symlink()


@pytest.mark.parametrize("source", ["locked", "restored"])
@pytest.mark.usefixtures("set_project_root")
def test_ownership_cache_fallback_reads_a_downloaded_listing(
    tmp_path: pathlib.Path, source: str
) -> None:
    members = listing.DirListing(
        files=[
            types.DirManifestEntry(
                relpath="value.txt.pvt", hash="abcdef0000000002", size=7, isexec=False
            )
        ],
        empty_dirs=[],
    )
    record = listing.record_of(members, listing.encode(members))
    objects = tmp_path / ".pivot" / "cache" / "files"
    published = cache.Published(objects)
    published.add_row(set[str](), {record["hash"]: members})
    output = tmp_path / "out"
    sources: dict[str, tuple[dict[pathlib.Path, types.HashInfo], types.HashInfo | None]] = {
        "locked": ({output: record}, None),
        "restored": ({}, record),
    }
    locked, restored = sources[source]
    claims = ownership.stage_claims(
        tmp_path, locked, None, cache_dir=objects, published=published, view=workspace.DISK
    )

    assert ownership.stage_members(output, claims, restored=restored) == {
        output / "value.txt.pvt": frozenset(["abcdef0000000002"])
    }


@pytest.mark.parametrize("field", ["nfiles", "size"])
@pytest.mark.usefixtures("set_project_root")
def test_downloaded_ownership_listing_checks_the_record_that_reads_it(
    tmp_path: pathlib.Path, field: Literal["nfiles", "size"]
) -> None:
    members = listing.DirListing(
        files=[
            types.DirManifestEntry(
                relpath="value.txt.pvt", hash="abcdef0000000002", size=7, isexec=False
            )
        ],
        empty_dirs=[],
    )
    record = listing.record_of(members, listing.encode(members))
    record[field] += 1
    objects = tmp_path / ".pivot" / "cache" / "files"
    published = cache.Published(objects)
    published.add_row(set[str](), {record["hash"]: members})
    output = tmp_path / "out"
    claims = ownership.stage_claims(
        tmp_path,
        {output: record},
        None,
        cache_dir=objects,
        published=published,
        view=workspace.DISK,
    )

    assert ownership.stage_members(output, claims) == {}


@pytest.mark.usefixtures("set_project_root")
def test_committed_ownership_listing_precedes_a_downloaded_snapshot(tmp_path: pathlib.Path) -> None:
    members = listing.DirListing(
        files=[
            types.DirManifestEntry(
                relpath="value.txt.pvt", hash="abcdef0000000002", size=7, isexec=False
            )
        ],
        empty_dirs=[],
    )
    data = listing.encode(members)
    record = listing.record_of(members, data)
    committed = tmp_path / "out.listing"
    committed.write_bytes(data)
    objects = tmp_path / ".pivot" / "cache" / "files"
    published = cache.Published(objects)
    published.add_row(set[str](), {record["hash"]: listing.DirListing(files=[], empty_dirs=[])})
    output = tmp_path / "out"
    claims = ownership.stage_claims(
        tmp_path,
        {output: record},
        None,
        cache_dir=objects,
        listing_readers={
            output: functools.partial(
                listing.read, committed, record, objects, view=workspace.DISK, published=None
            )
        },
        published=published,
        view=workspace.DISK,
    )

    assert ownership.stage_members(output, claims) == {
        output / "value.txt.pvt": frozenset(["abcdef0000000002"])
    }


# =============================================================================
# A .pvt that is a symlink to an object only an earlier row's read downloads
# =============================================================================

_LINKED_TRACKER = "path: data.txt\nhash: 0123456789abcdef\nsize: 1\n"


def _helper_linked(
    objects: pathlib.Path, link: pathlib.Path, text: str
) -> tuple[cache.Published, bytes]:
    """Make ``link`` a symlink to the cache path of the object holding ``text``, which the cache
    lacks and an earlier row's read downloads. Returns a prediction's view of that download,
    which reads the object's bytes from the remote (``read_object``), and those bytes."""
    data = text.encode()
    key = xxhash.xxh64(data).hexdigest()
    link.symlink_to(cache.get_cache_path(objects, key))
    published = cache.Published(objects, read_object={key: data}.get)
    published.add_row({key}, {})
    return published, data


def _helper_download(objects: pathlib.Path, data: bytes) -> None:
    """Put ``data`` in the cache at ``objects`` as the run's download of its object does."""
    held = cache.get_cache_path(objects, xxhash.xxh64(data).hexdigest())
    held.parent.mkdir(parents=True, exist_ok=True)
    held.write_bytes(data)


@pytest.mark.parametrize(("text", "refused"), _LINKED_OBJECTS)
@pytest.mark.usefixtures("set_project_root")
def test_a_linked_sidecar_is_read_from_the_bytes_the_download_brings(
    tmp_path: pathlib.Path, text: str, refused: bool
) -> None:
    """An output's sidecar is a symlink to an object only an earlier row's read downloads. A
    prediction reads that object's bytes from the remote and finds what the run finds once the
    download put the object in the cache: an overlap where they name the output or are no .pvt,
    none where they name another path."""
    objects = tmp_path / ".pivot" / "cache" / "files"
    output = tmp_path / "b"
    published, data = _helper_linked(objects, tmp_path / "b.pvt", text)
    replacements = [ownership.stage_output(output, "p/b")]

    foreseen = ownership.find_output_overlaps(
        tmp_path, replacements, published=published, view=workspace.DISK
    )
    _helper_download(objects, data)
    ran = ownership.find_output_overlaps(
        tmp_path, replacements, published=cache.Published(objects), view=workspace.DISK
    )

    assert foreseen == ran
    assert bool(ran) is refused


@pytest.mark.usefixtures("set_project_root")
def test_a_linked_pvt_in_an_output_is_refused_in_the_runs_words(tmp_path: pathlib.Path) -> None:
    """A ``*.pvt`` in an output, no member of it, is a symlink to an object only an earlier row's
    read downloads. A prediction reads that object's bytes from the remote and refuses replacing
    the output in the words of the run, which reads the object once the download put it in the
    cache: naming the path the bytes track."""
    objects = tmp_path / ".pivot" / "cache" / "files"
    output = tmp_path / "out"
    output.mkdir()
    published, data = _helper_linked(objects, output / "x.pvt", _LINKED_TRACKER)
    replacements = [ownership.stage_output(output, "p/b")]

    foreseen = ownership.find_output_overlaps(
        tmp_path, replacements, lambda _path: {}, published=published, view=workspace.DISK
    )
    _helper_download(objects, data)
    ran = ownership.find_output_overlaps(
        tmp_path,
        replacements,
        lambda _path: {},
        published=cache.Published(objects),
        view=workspace.DISK,
    )

    words = [str(ownership.ownership_error(tmp_path, overlaps)) for overlaps in (foreseen, ran)]
    assert words[0] == words[1]
    assert "tracked path 'out/data.txt' (sidecar 'out/x.pvt')" in words[1], words


@pytest.mark.usefixtures("set_project_root")
def test_a_linked_pvt_member_of_an_output_is_the_stages_as_the_run_reads_it(
    tmp_path: pathlib.Path,
) -> None:
    """A ``*.pvt`` in an output that the stage recorded with an object's content is a symlink to
    that object, which only an earlier row's read downloads. A prediction reads the link as that
    object (``cache.Published.link_key``) and counts the file the stage's, as the run does once
    the download put the object in the cache."""
    objects = tmp_path / ".pivot" / "cache" / "files"
    output = tmp_path / "out"
    output.mkdir()
    sidecar = output / "x.pvt"
    published, data = _helper_linked(objects, sidecar, _LINKED_TRACKER)
    members = {sidecar: frozenset([xxhash.xxh64(data).hexdigest()])}
    replacements = [ownership.stage_output(output, "p/b")]

    foreseen = ownership.find_output_overlaps(
        tmp_path, replacements, lambda _path: members, published=published, view=workspace.DISK
    )
    _helper_download(objects, data)
    ran = ownership.find_output_overlaps(
        tmp_path,
        replacements,
        lambda _path: members,
        published=cache.Published(objects),
        view=workspace.DISK,
    )

    assert foreseen == ran == []


@pytest.mark.usefixtures("set_project_root")
def test_a_sidecar_linked_through_a_removed_directory_reads_nothing_though_a_download_holds_it(
    tmp_path: pathlib.Path,
) -> None:
    """Output ``data/s``'s sidecar ``data/s.pvt`` links to ``data/N/sub@x/meta.pvt``, itself a
    link to an object that an earlier row's read downloads, which tracks another path; the run
    removes ``data/N/sub@x`` before the restore. Read on the disk now, the sidecar reaches that
    object's bytes and tracks the other path, so it blocks nothing; once the run removed the
    directory, it dangles, reads nothing and blocks the restore. The prediction, whose view
    records the removal, reads nothing either, though the download brings the object."""
    objects = tmp_path / ".pivot" / "cache" / "files"
    gone = tmp_path / "data" / "N" / "sub@x"
    gone.mkdir(parents=True)
    published, _ = _helper_linked(objects, gone / "meta.pvt", _LINKED_TRACKER)
    sidecar = tmp_path / "data" / "s.pvt"
    sidecar.symlink_to("N/sub@x/meta.pvt")
    replacements = [ownership.stage_output(tmp_path / "data" / "s", "p/s")]
    view = workspace.Foreseen.empty()
    view.remove([gone])

    before = ownership.find_output_overlaps(
        tmp_path, replacements, published=published, view=workspace.DISK
    )
    foreseen = ownership.find_output_overlaps(
        tmp_path, replacements, published=published, view=view
    )
    shutil.rmtree(gone)
    ran = ownership.find_output_overlaps(
        tmp_path, replacements, published=published, view=workspace.DISK
    )

    assert before == []
    assert [ownership.overlap_path(overlap) for overlap in foreseen] == [sidecar]
    assert [ownership.overlap_path(overlap) for overlap in ran] == [sidecar]


def _helper_swap_target(
    root: pathlib.Path, objects: pathlib.Path, output: pathlib.Path, view: cache.Published
) -> ownership.ForcedRestore:
    """The restore of p/b's ``output``, which reads its ``.pvt`` files in ``view``, with stage
    claims that record nothing in the cache at ``objects``."""
    claims = ownership.stage_claims(
        root, {}, None, cache_dir=objects, published=view, view=workspace.DISK
    )
    return ownership.ForcedRestore(
        replacement=ownership.stage_output(output, "p/b"),
        restored=None,
        claims=lambda: claims,
        published=view,
        view=workspace.DISK,
    )


@pytest.mark.usefixtures("set_project_root")
def test_a_swap_reads_a_linked_sidecar_in_its_targets_view(tmp_path: pathlib.Path) -> None:
    """The check a restore's swap makes (``ownership.swap_refusal``) reads an output's sidecar
    that is a symlink to an object only an earlier row's read downloads in the view its target
    gives (``ForcedRestore.published``): a prediction's reads the object's bytes from the remote,
    and a .pvt naming another path blocks nothing, as in the run once the download put the object
    in the cache."""
    objects = tmp_path / ".pivot" / "cache" / "files"
    output = tmp_path / "b"
    output.mkdir()
    published, data = _helper_linked(
        objects, tmp_path / "b.pvt", "path: other.txt\nhash: 0123456789abcdef\nsize: 1\n"
    )

    foreseen = ownership.swap_refusal(
        tmp_path, _helper_swap_target(tmp_path, objects, output, published), output
    )
    _helper_download(objects, data)
    ran = ownership.swap_refusal(
        tmp_path, _helper_swap_target(tmp_path, objects, output, cache.Published(objects)), output
    )

    assert foreseen is None
    assert ran is None


# A restore's check of ``target`` at the entry it removes: its refusal, or None.
type _Check = Callable[
    [pathlib.Path, ownership.ForcedRestore, pathlib.Path], exceptions.OutputOwnershipError | None
]


def _helper_initial_check(
    root: pathlib.Path, target: ownership.ForcedRestore, entry: pathlib.Path
) -> exceptions.OutputOwnershipError | None:
    """The check a restore makes of ``target`` before it writes anything
    (``ownership.forced_restore_refusal``), which reads the entry at its path."""
    del entry
    return ownership.forced_restore_refusal(root, [target])


def _helper_swap_check(
    root: pathlib.Path, target: ownership.ForcedRestore, entry: pathlib.Path
) -> exceptions.OutputOwnershipError | None:
    """The check of the entry at ``entry`` that the swap of ``target`` removes
    (``ownership.swap_refusal``)."""
    return ownership.swap_refusal(root, target, entry)


def _helper_unreadable_claims(root: pathlib.Path) -> Callable[[], ownership.StageClaims]:
    """Stage p/s's claims reader as `pivot checkout` and a revision restore give it
    (``ownership.read_stage_claims``), whose ``nocommit:`` record lists a ``.pvt`` under its
    output data/other that this user cannot read, so reading the claims raises."""
    state_dir = root / ".pivot"
    state_dir.mkdir(exist_ok=True)
    member = root / "data" / "other" / "x.pvt"
    member.parent.mkdir(parents=True)
    member.write_text("path: x\n")
    with state.StateDB(state_dir) as state_db:
        state_db.add_no_commit_pvt_members("p/s", {"data/other/x.pvt": "0123456789abcdef"})
    member.chmod(0)
    return functools.cache(
        functools.partial(
            ownership.read_stage_claims,
            root,
            "p/s",
            state_dir,
            {},
            cache_dir=state_dir / "cache" / "files",
        )
    )


def _helper_run_side_target(root: pathlib.Path, output: pathlib.Path) -> ownership.ForcedRestore:
    """The restore of p/s's ``output`` as `pivot checkout` and a revision restore build it: the
    stage's claims reader (``_helper_unreadable_claims``), and the cache as it stands."""
    claims = _helper_unreadable_claims(root)
    with pytest.raises(PermissionError):
        claims()
    return ownership.ForcedRestore(
        replacement=ownership.stage_output(output, "p/s"),
        restored=None,
        claims=claims,
        published=cache.Published(root / ".pivot" / "cache" / "files"),
        view=workspace.DISK,
    )


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a file whatever its mode")
@pytest.mark.parametrize(
    "check",
    [
        pytest.param(_helper_initial_check, id="initial"),
        pytest.param(_helper_swap_check, id="swap"),
    ],
)
@pytest.mark.usefixtures("set_project_root")
def test_a_restore_where_no_pvt_stands_reads_no_claims(
    tmp_path: pathlib.Path, check: _Check
) -> None:
    """Reading stage p/s's claims raises (``_helper_unreadable_claims``). A restore of its output
    data/out, where no ``*.pvt`` stands, never reads those claims (``ForcedRestore.claims``), so
    its checks pass, as on main."""
    output = tmp_path / "data" / "out"
    output.mkdir(parents=True)
    (output / "value.txt").write_text("v\n")
    target = _helper_run_side_target(tmp_path, output)

    assert check(tmp_path, target, output) is None


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a file whatever its mode")
@pytest.mark.parametrize(
    "check",
    [
        pytest.param(_helper_initial_check, id="initial"),
        pytest.param(_helper_swap_check, id="swap"),
    ],
)
@pytest.mark.usefixtures("set_project_root")
def test_a_dangling_sidecar_beside_a_restored_output_is_refused_without_reading_claims(
    tmp_path: pathlib.Path, check: _Check
) -> None:
    """Reading stage p/s's claims raises (``_helper_unreadable_claims``), and data/out.pvt beside
    its output data/out is a user's symlink whose target is gone. A restore of data/out reads
    that sidecar in its target's view of the cache (``ForcedRestore.published``), never through
    the claims, so each check refuses the restore naming data/out.pvt, as on main."""
    output = tmp_path / "data" / "out"
    output.mkdir(parents=True)
    (output / "value.txt").write_text("v\n")
    output.with_name("out.pvt").symlink_to(tmp_path / "data" / "gone.csv")
    target = _helper_run_side_target(tmp_path, output)

    refusal = check(tmp_path, target, output)

    assert refusal is not None
    assert "'data/out.pvt'" in str(refusal), refusal
