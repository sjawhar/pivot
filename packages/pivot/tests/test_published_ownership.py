from __future__ import annotations

import functools
import json
import shutil
from typing import TYPE_CHECKING, Literal

import pytest
import xxhash
import yaml

from pivot import types
from pivot.storage import cache, listing, ownership, state
from tests import helpers
from tests import test_status_run_cache_walk as walk
from tests.cli import test_shared_run_cache as shared

if TYPE_CHECKING:
    import pathlib

    import click.testing

bucket = walk.bucket

type _Evidence = Literal["lock-listing", "current-content", "no-commit-link"]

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


@pytest.mark.parametrize("evidence", ["lock-listing", "current-content", "no-commit-link"])
def test_downloaded_ownership_evidence_matches_repro(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: helpers.S3Bucket,
    evidence: _Evidence,
) -> None:
    """An earlier row downloads the ownership evidence a later directory restore reads."""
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
        predicted, ran = walk._helper_every_outcome(runner, root)

        assert {stage: outcome for stage, (outcome, _) in ran.items()} == {
            "p/a": "run_cache",
            "p/b": "run_cache",
        }
        walk._helper_assert_every_agrees(predicted, ran)
        assert (output / "value.txt").read_text() == "new\n"
        assert not (output / "value.txt.pvt").exists()


def test_downloaded_ownership_evidence_does_not_claim_an_unlisted_user_sidecar(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, bucket: helpers.S3Bucket
) -> None:
    """A user's tracked file and its sidecar sit in p/b's output, recorded by no lock, row or
    record of p/b. The decision still takes p/b's remote row, and the restore refuses at its
    ownership check, a failure of the step that keeps the decided outcome (``run_cache``) on
    every surface; the user's files and the old output stay. A prediction that claimed the
    user's sidecar from what an earlier row downloads would foresee the restore instead."""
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
        predicted, ran = walk._helper_every_outcome(runner, root)

        assert ran["p/a"][0] == "run_cache"
        assert ran["p/b"][0] == "run_cache"
        walk._helper_assert_every_agrees(predicted, ran)
        assert "data/p/b/user.txt" in foreseen["reason"], foreseen
        assert (output / "value.txt").read_text() == "old\n"
        assert (output / "user.txt").read_text() == "user\n"
        assert (output / "user.txt.pvt").read_text() == user_sidecar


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
    claims = ownership.stage_claims(tmp_path, {}, record, cache_dir=objects, published=published)

    target = ownership.ForcedRestore(
        replacement=ownership.stage_output(output, "p/b"), restored=None, claims=lambda: claims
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
    claims = ownership.stage_claims(tmp_path, locked, None, cache_dir=objects, published=published)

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
        tmp_path, {output: record}, None, cache_dir=objects, published=published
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
        listing_readers={output: functools.partial(listing.read, committed, record, objects)},
        published=published,
    )

    assert ownership.stage_members(output, claims) == {
        output / "value.txt.pvt": frozenset(["abcdef0000000002"])
    }
