"""Membership in map records: variants, restores, and upgrades."""

from __future__ import annotations

import hashlib
import os
import pathlib
import shutil
from typing import TYPE_CHECKING

import pytest
import yaml

from pivot import cli, discovery
from pivot.engine import worker_pool
from pivot.storage import cache, lock, state
from pivot.storage import store as store_mod
from pivot.types import FileHash, LockData
from tests import deep_input_support, helpers
from tests.cli import map_removal_project
from tests.conftest import isolated_pivot_dir

if TYPE_CHECKING:
    from collections.abc import Mapping

    from click.testing import CliRunner
    from pytest_mock import MockerFixture


def _kept_bytes(root: pathlib.Path, instances: tuple[str, ...]) -> dict[str, bytes]:
    """Every file ``instances`` keep, beside their locks and in their outputs, with its bytes."""
    found = dict[str, bytes]()
    for instance in instances:
        for top in (root / ".pivot" / "stages", root / "data"):
            for match in top.glob(f"{instance}*"):
                files = [match] if match.is_file() else list(match.rglob("*"))
                found.update(
                    (str(path.relative_to(root)), path.read_bytes())
                    for path in files
                    if path.is_file()
                )
    assert found, instances
    return found


def _strip_instance_of(root: pathlib.Path) -> dict[pathlib.Path, bytes]:
    """Remove `instance_of` from every lock, leaving the lock a pivot that does not record it
    writes (`main` before this field); return each lock's bytes after."""
    stripped = dict[pathlib.Path, bytes]()
    for path in sorted((root / ".pivot" / "stages").rglob("*.lock")):
        written = path.read_text()
        lines = written.splitlines(keepends=True)
        path.write_text("".join(line for line in lines if not line.startswith("instance_of:")))
        stripped[path] = path.read_bytes()
        assert b"instance_of" not in stripped[path], path
        assert yaml.safe_load(stripped[path]) == {
            key: value for key, value in yaml.safe_load(written).items() if key != "instance_of"
        }, path
    assert stripped, "the project wrote locks"
    return stripped


def _run_cache_rows(root: pathlib.Path) -> list[tuple[str, bytes]]:
    with state.StateDB(root / ".pivot", readonly=True) as state_db:
        return state_db.list_run_cache_rows()


@pytest.mark.parametrize(
    ("calls", "leftover", "report"),
    [
        pytest.param(
            'with pipeline.variant("b"):\n        pack(entries)',
            "p/pack@b",
            "1 orphaned lock or listing file from renamed/removed stages. "
            + "Old outputs may still exist on disk.",
            id="variant",
        ),
        pytest.param(
            "pack(entries)\n    pack(entries)",
            "p/pack@1",
            "2 orphaned lock or listing files from renamed/removed stages. "
            + "Old outputs may still exist on disk.",
            id="second-call",
        ),
    ],
)
def test_a_removed_stage_named_like_an_instance_keeps_its_lock_and_outputs(
    tmp_path: pathlib.Path, calls: str, leftover: str, report: str
) -> None:
    """One edit removes stage ``leftover`` (variant `p/pack@b`, or `p/pack@1`, pack's second
    call) and maps `p/pack` over a plan that never held its key. ``leftover`` was never an
    instance of `p/pack`: as any removed stage, it keeps its lock and outputs and `pivot status`
    reports its lock as a removed stage's. An instance whose key leaves the plan later goes."""
    root, home = map_removal_project.project(
        tmp_path,
        map_removal_project.LEFTOVER_PIPELINE.replace("CALLS", calls),
        plan={"a": 1, "c": 3},
    )
    kept = [root / ".pivot" / "stages" / f"{leftover}.lock", root / "data" / f"{leftover}.yaml"]
    before = {path: path.read_bytes() for path in kept}
    (root / "pipeline.py").write_text(
        map_removal_project.LEFTOVER_PIPELINE.replace("CALLS", "pack(pipeline.map(planned))")
    )

    edited = map_removal_project.status_document(root, home)
    ran = map_removal_project.ok(helpers.run_pivot(root, home, "repro"))
    after = map_removal_project.status_document(root, home)

    assert f"removed {leftover}" not in ran, ran
    assert {path: path.read_bytes() for path in kept if path.is_file()} == before
    for document in (edited, after):
        assert leftover not in {row["name"] for row in document["stages"]}, document
        assert report in document["suggestions"], document

    map_removal_project.write_plan(root, {"a": 1})
    dropped = map_removal_project.ok(helpers.run_pivot(root, home, "repro"))

    assert "p/pack: expanded into 1 stage; removed p/pack@c, whose key left the plan" in dropped
    assert not (root / ".pivot" / "stages" / "p" / "pack@c.lock").exists()
    assert not (root / "data" / "p" / "pack@c.yaml").exists()
    assert {path: path.read_bytes() for path in kept if path.is_file()} == before


def test_a_lock_without_instance_of_whose_key_left_is_kept_and_reported(
    tmp_path: pathlib.Path,
) -> None:
    """A lock written before locks recorded `instance_of` names no mapped stage. Once its key
    has left the plan, nothing proves it an instance: it stays, with its outputs, and `pivot
    status` reports it as a removed stage's file (p/cut@b's lock, p/pack@b's lock and
    listing)."""
    root, home = map_removal_project.project(tmp_path)
    _strip_instance_of(root)
    before = _kept_bytes(root, map_removal_project.DROPPED)
    map_removal_project.write_plan(root, {"a": 1, "c": 3})

    ran = map_removal_project.ok(helpers.run_pivot(root, home, "repro"))
    document = map_removal_project.status_document(root, home)

    assert "removed" not in ran, ran
    assert _kept_bytes(root, map_removal_project.DROPPED) == before
    assert {row["name"]: row["status"] for row in document["stages"]} == dict.fromkeys(
        ["p/plan", *map_removal_project.KEPT], "cached"
    ), document
    assert map_removal_project.removed_stage_report(3) in document.get("suggestions", []), document


def test_count_locks_without_instance_of_stay_beside_the_unmapped_count(
    tmp_path: pathlib.Path,
) -> None:
    """The 0.11.3 silent-map shape: `p/count@a`, `@b` and `@c` hold `count: 1` and locks that
    name no mapped stage. Once `p/count` reads the whole directory, the run writes `count: 3`
    beside them and removes none, and `pivot status` reports their locks as removed stages'."""
    root, home = map_removal_project.project(tmp_path, map_removal_project.MAPPED)
    _strip_instance_of(root)
    (root / "pipeline.py").write_text(map_removal_project.unmap_count())

    ran = map_removal_project.ok(helpers.run_pivot(root, home, "repro"))
    text = map_removal_project.ok(helpers.run_pivot(root, home, "status", "--stages-only"))

    assert map_removal_project.removals(ran) == [], ran
    for instance in map_removal_project.OLD_COUNTS:
        map_removal_project.assert_old_count_kept(root, instance)
    assert yaml.safe_load((root / "data" / "p" / "count.yaml").read_text()) == {"count": 3}
    assert "3 orphaned lock or listing files from renamed/removed stages" in text, text
    assert "orphaned instance" not in text, text


_VARIANTS = """\
from typing import Annotated

from pivot import Pipeline, directory, loaders, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def count(entry: dict[str, int]) -> dict[str, int]:
    return {"count": len(entry)}


with Pipeline("p") as pipeline:
    entries = pipeline.input("plan.yaml", t=dict[str, int])
    planned = plan(entries)
    CALLS
"""


@pytest.mark.parametrize(
    ("calls", "kept"),
    [
        pytest.param("count(pipeline.map(planned))", ("p/count@b",), id="mapped"),
        pytest.param("count(entries)", map_removal_project.OLD_COUNTS, id="unmapped"),
    ],
)
def test_variants_named_after_a_directorys_files_keep_their_outputs(
    tmp_path: pathlib.Path, calls: str, kept: tuple[str, ...]
) -> None:
    """A loop of variants named after the plan's files (`p/count@a`, `@b`, `@c`) is replaced by
    a stage of that name, mapped over a plan without `b`, or unmapped. No variant's lock names a
    mapped stage, so each variant no instance takes the place of keeps its lock and output, and
    `pivot status` reports its lock as a removed stage's."""
    loop = 'for key in ("a", "b", "c"):\n        with pipeline.variant(key):\n            '
    root, home = map_removal_project.project(
        tmp_path, _VARIANTS.replace("CALLS", f"{loop}count(entries)")
    )
    before = _kept_bytes(root, kept)
    (root / "pipeline.py").write_text(_VARIANTS.replace("CALLS", calls))
    map_removal_project.write_plan(root, {"a": 1, "c": 3})

    ran = map_removal_project.ok(helpers.run_pivot(root, home, "repro"))
    document = map_removal_project.status_document(root, home)

    assert "removed p/count@" not in ran, ran
    assert _kept_bytes(root, kept) == before
    assert set(kept).isdisjoint(row["name"] for row in document["stages"]), document
    assert map_removal_project.removed_stage_report(len(kept)) in document.get("suggestions", []), (
        document
    )


_CHAIN = """\
from typing import Annotated

from pivot import Pipeline, directory, loaders, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def pack(entry: dict[str, int]) -> dict[str, int]:
    return {"packed": entry["value"]}


@stage
def tally(packed: dict[str, int]) -> dict[str, int]:
    return {"tally": packed["packed"] + 1}


with Pipeline("p") as pipeline:
    planned = plan(pipeline.input("plan.yaml", t=dict[str, int]))
    tally(pack(pipeline.map(planned)))
"""


def _upgraded(
    tmp_path: pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path, dict[pathlib.Path, bytes]]:
    """A project `main` built: `p/pack` mapped over keys a and c, `p/tally` over its instances,
    every lock without `instance_of` (``_strip_instance_of``, whose bytes it returns)."""
    root, home = map_removal_project.project(tmp_path, _CHAIN, plan={"a": 1, "c": 3})
    return root, home, _strip_instance_of(root)


def test_a_planned_instance_whose_lock_lacks_instance_of_gets_it_and_still_skips(
    tmp_path: pathlib.Path,
) -> None:
    """The first run after the upgrade, with no edit, skips every stage and adds
    `instance_of: <mapped stage>` to each instance's lock, and nothing else: no other byte of a
    lock, no generation (`p/tally@a` still skips on it) and no run-cache row. A key that leaves
    the plan afterwards goes, as for any lock with the field."""
    root, home, stripped = _upgraded(tmp_path)
    rows = _run_cache_rows(root)

    completed = map_removal_project.completed(
        map_removal_project.events(helpers.run_pivot(root, home, "repro", "--json"))
    )

    assert {stage: status for stage, (status, _) in completed.items()} == dict.fromkeys(
        ["p/plan", "p/pack@a", "p/pack@c", "p/tally@a", "p/tally@c"], "cached"
    ), completed
    assert completed["p/tally@a"] == ("cached", "unchanged (generation)"), completed
    for path, before in stripped.items():
        name = path.relative_to(root / ".pivot" / "stages").as_posix().removesuffix(".lock")
        template, at, _ = name.rpartition("@")
        field = f"instance_of: {template}\n" if at else ""
        assert field in path.read_text(), path
        assert path.read_text().replace(field, "", 1).encode() == before, path
    assert _run_cache_rows(root) == rows

    map_removal_project.write_plan(root, {"a": 1})
    dropped = map_removal_project.ok(helpers.run_pivot(root, home, "repro"))

    assert "p/pack: expanded into 1 stage; removed p/pack@c, whose key left the plan" in dropped
    assert map_removal_project.instance_files(root, "p/pack@c") == []


def test_a_skipped_variant_keeps_a_deep_old_instance_lock_and_warns(
    runner: CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
) -> None:
    mocker.patch.object(
        worker_pool.WorkerPool,
        "start",
        autospec=True,
        side_effect=AssertionError("a cached variant must not start workers"),
    )
    with isolated_pivot_dir(runner, tmp_path) as root:
        config_path = root / ".pivot" / "config.yaml"
        config_path.write_text("core:\n  state_dir: .state\n")
        pipeline_path = root / "pipeline.py"
        pipeline_path.write_text(
            "from pivot import compose\n\n"
            + "@compose.stage\n"
            + "def s() -> str:\n"
            + "    raise AssertionError('cached stage must not run')\n\n"
            + "with compose.Pipeline('p') as pipeline:\n"
            + "    with pipeline.variant('a'):\n"
            + "        s()\n"
        )
        pipeline = discovery.discover_pipeline()
        assert pipeline is not None
        out = pipeline.get_stage("p/s@a")["outs"][0]
        store = store_mod.WorkspaceStore(
            project_root=root, pipeline_name=pipeline.name, input_bindings=pipeline.input_bindings
        )
        output_path = store.resolve_display_path(out)
        output_path.parent.mkdir(parents=True)
        output_path.write_text("preserved\n")
        output_hash, _ = cache.hash_file(output_path, None)
        stage_lock = lock.StageLock("p/s@a", root / ".state" / "stages")
        stage_lock.write(
            LockData(
                code_manifest=pipeline.ensure_fingerprint("p/s@a"),
                params={},
                dep_hashes={},
                output_hashes={out.identity: FileHash(hash=output_hash, isexec=False)},
            )
        )
        old_lock = root / ".pivot" / "stages" / "p" / "s@a.lock"
        old_lock.parent.mkdir(parents=True)
        current = stage_lock.path.read_text()
        assert "params: {}\n" in current
        # A current lock cannot hold these params: Pydantic caps them at depth 254. The old
        # layout's lock is independent of the variant's skip comparison and still needs clearing.
        old_lock.write_text(
            current.replace("params: {}\n", "params:\n  x: " + "[" * 350 + "0" + "]" * 350 + "\n")
            + "instance_of: p/s\n"
        )
        protected = (old_lock, stage_lock.path, output_path, pipeline_path, config_path)
        before = {path: path.read_bytes() for path in protected}

        result = runner.invoke(cli.cli, ["repro"])

        assert result.exit_code == 0, result.output
        assert "0 ran, 1 cached" in result.output, result.output
        warning = (
            f"Could not record in {old_lock} that 'p/s@a' is an instance of no mapped stage: "
            + "YAML is nested too deep"
        )
        assert warning in result.stderr.splitlines(), result.stderr
        deep_input_support.assert_no_generic_report(result.output)
        assert {path: path.read_bytes() for path in protected} == before
        assert output_path.read_text() == "preserved\n"


def test_a_no_commit_run_of_an_upgraded_project_changes_no_lock(tmp_path: pathlib.Path) -> None:
    """A `--no-commit` run writes no lock, so it adds no `instance_of` to one either."""
    root, home, stripped = _upgraded(tmp_path)
    digests = {path: hashlib.sha256(data).hexdigest() for path, data in stripped.items()}

    completed = map_removal_project.completed(
        map_removal_project.events(helpers.run_pivot(root, home, "repro", "--no-commit", "--json"))
    )

    assert completed["p/pack@a"][0] == "cached", completed
    assert {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in stripped} == digests


def test_commit_and_a_run_cache_restore_write_instance_of(tmp_path: pathlib.Path) -> None:
    """`pivot commit` of what a `--no-commit` run wrote, and a run-cache restore, each write an
    instance's lock, which names its mapped stage, so the run after `p/pack` is no longer mapped
    removes those instances too."""
    root, home = map_removal_project.project(tmp_path, map_removal_project.MAPPED)
    locks = {
        name: root / ".pivot" / "stages" / f"{name}.lock" for name in map_removal_project.PACKS
    }
    for instance in ("p/pack@a", "p/pack@c"):
        locks[instance].unlink()
        shutil.rmtree(map_removal_project.outputs(root, instance))

    map_removal_project.ok(helpers.run_pivot(root, home, "repro", "--no-commit", "p/pack@a"))
    with state.StateDB(root / ".pivot", readonly=True) as state_db:
        record = state_db.get_no_commit_record("p/pack@a")
    map_removal_project.ok(helpers.run_pivot(root, home, "commit", "p/pack@a"))
    restored = map_removal_project.completed(
        map_removal_project.events(helpers.run_pivot(root, home, "repro", "--json", "p/pack@c"))
    )

    assert record is not None and "instance_of" in record, record
    assert record["instance_of"] == "p/pack", record
    assert restored["p/pack@c"] == ("cached", "unchanged (run cache)"), restored
    for instance in ("p/pack@a", "p/pack@c"):
        assert "instance_of: p/pack\n" in locks[instance].read_text(), instance

    (root / "pipeline.py").write_text(map_removal_project.unmap_pack())
    ran = map_removal_project.ok(helpers.run_pivot(root, home, "repro"))

    assert map_removal_project.removals(ran) == [
        "p/pack: no longer mapped; removed p/pack@a, p/pack@b, p/pack@c"
    ], ran


def test_gc_reads_a_lock_that_records_instance_of(tmp_path: pathlib.Path) -> None:
    root, home = map_removal_project.project(tmp_path, map_removal_project.MAPPED)
    lock_path = root / ".pivot" / "stages" / "p" / "count@a.lock"
    assert "instance_of: p/count\n" in lock_path.read_text()

    collected = helpers.run_pivot(root, home, "gc", "--dry-run")

    assert collected.returncode == 0, collected.stdout + collected.stderr


@pytest.mark.skipif(not os.environ.get("CI"), reason="installs pivot 0.11.4 from PyPI; runs in CI")
def test_pivot_0_11_4_gc_refuses_a_lock_that_records_instance_of(tmp_path: pathlib.Path) -> None:
    """The stated cost of the field: a pivot that does not know `instance_of` refuses such a
    lock in `pivot gc`, so every machine of a project upgrades together."""
    released = helpers.venv_pivot(tmp_path / "venv", "pivot==0.11.4")
    root, home = map_removal_project.project(tmp_path, map_removal_project.MAPPED)

    refused = helpers.run_cli(root, home, released, "gc", "--dry-run")

    out = refused.stdout + refused.stderr
    assert refused.returncode != 0, out
    assert "instance_of" in out, out


def test_a_variant_whose_no_commit_record_replaced_an_instances_keeps_its_outputs(
    tmp_path: pathlib.Path,
) -> None:
    """`p/pack@b` ran under `--no-commit` as an instance of the mapped `p/pack`, so its
    `nocommit:` record names `p/pack`. Then `p/pack` is unmapped and a variant `p/pack@b` runs
    under `--no-commit`: its record replaces the run's keys, `instance_of` among them. Once the
    variant is deleted, its outputs are a removed stage's: the next run keeps them, and removes
    the old instances `p/pack@a` and `@c`, whose records still name `p/pack`."""
    root, home = map_removal_project.project(tmp_path, map_removal_project.MAPPED, no_commit=True)
    (root / "pipeline.py").write_text(
        map_removal_project.unmap_pack().replace(
            "    pack(planned)\n",
            '    pack(planned)\n    with pipeline.variant("b"):\n        pack(planned)\n',
        )
    )
    map_removal_project.ok(helpers.run_pivot(root, home, "repro", "--no-commit", "p/pack@b"))
    with state.StateDB(root / ".pivot", readonly=True) as state_db:
        record = state_db.get_no_commit_record("p/pack@b")
    before = _kept_bytes(root, ("p/pack@b",))
    (root / "pipeline.py").write_text(map_removal_project.unmap_pack())

    ran = map_removal_project.ok(helpers.run_pivot(root, home, "repro"))

    assert record is not None and "instance_of" not in record, record
    assert sorted(before) == [f"data/p/pack@b/{key}.yaml" for key in "abc"], before
    assert map_removal_project.removals(ran) == [
        "p/pack: no longer mapped; removed p/pack@a, p/pack@c"
    ], ran
    assert _kept_bytes(root, ("p/pack@b",)) == before


def test_a_variant_record_that_disagrees_with_an_instances_lock_keeps_its_files(
    tmp_path: pathlib.Path,
) -> None:
    """A variant's uncommitted run names no mapped stage, its predecessor's lock names `p/pack`:
    they disagree, so nothing proves these files an instance's."""
    root, home = map_removal_project.project(tmp_path, map_removal_project.MAPPED)
    lock_path = root / ".pivot" / "stages" / "p" / "pack@b.lock"
    old_lock = lock_path.read_bytes()
    (root / "pipeline.py").write_text(
        map_removal_project.unmap_pack().replace(
            "    pack(planned)\n",
            '    pack(planned)\n    with pipeline.variant("b"):\n        pack(planned)\n',
        )
    )
    map_removal_project.ok(helpers.run_pivot(root, home, "repro", "--no-commit", "p/pack@b"))
    with state.StateDB(root / ".pivot", readonly=True) as state_db:
        record = state_db.get_no_commit_record("p/pack@b")
    assert record is not None and "instance_of" not in record, record
    assert lock_path.read_bytes() == old_lock
    before = _kept_bytes(root, ("p/pack@b",))
    (root / "pipeline.py").write_text(map_removal_project.unmap_pack())

    ran = map_removal_project.ok(helpers.run_pivot(root, home, "repro"))

    assert map_removal_project.removals(ran) == [
        "p/pack: no longer mapped; removed p/pack@a, p/pack@c"
    ], ran
    assert _kept_bytes(root, ("p/pack@b",)) == before
    with state.StateDB(root / ".pivot", readonly=True) as state_db:
        assert state_db.get_no_commit_record("p/pack@b") == record
    assert any(
        "renamed/removed stages" in item
        for item in map_removal_project.status_document(root, home)["suggestions"]
    )


@pytest.mark.parametrize("command", ["repro", "commit"])
def test_committing_a_replacement_variant_clears_its_predecessors_membership(
    tmp_path: pathlib.Path, command: str
) -> None:
    """Both commit paths replace the instance's lock and clear the newer run's record."""
    root, home = map_removal_project.project(tmp_path, map_removal_project.MAPPED)
    (root / "pipeline.py").write_text(
        map_removal_project.unmap_pack().replace(
            "    pack(planned)\n",
            '    pack(planned)\n    with pipeline.variant("b"):\n        pack(planned)\n',
        )
    )
    map_removal_project.ok(helpers.run_pivot(root, home, "repro", "--no-commit", "p/pack@b"))
    map_removal_project.ok(helpers.run_pivot(root, home, command, "p/pack@b"))
    with state.StateDB(root / ".pivot", readonly=True) as state_db:
        assert state_db.get_no_commit_record("p/pack@b") is None
    lock_path = root / ".pivot" / "stages" / "p" / "pack@b.lock"
    assert "instance_of" not in lock_path.read_text()
    before = _kept_bytes(root, ("p/pack@b",))
    (root / "pipeline.py").write_text(map_removal_project.unmap_pack())

    ran = map_removal_project.ok(helpers.run_pivot(root, home, "repro"))

    assert map_removal_project.removals(ran) == [
        "p/pack: no longer mapped; removed p/pack@a, p/pack@c"
    ], ran
    assert _kept_bytes(root, ("p/pack@b",)) == before


@pytest.mark.parametrize(
    ("plan", "skip"),
    [
        pytest.param({"a": 1, "b": 2, "c": 3}, "unchanged (generation)", id="generation"),
        pytest.param({"a": 5, "b": 2, "c": 3}, "unchanged", id="lock-comparison"),
    ],
)
def test_a_deleted_variant_that_skipped_on_an_instances_lock_keeps_its_files(
    tmp_path: pathlib.Path, plan: Mapping[str, int], skip: str
) -> None:
    """`pack` was mapped over keys a, b and c. A loop of variants reading the same files then
    replaced the map (the shape the docs teach before `pipeline.map`), and each variant skipped
    on the lock its instance left. Once variant `p/pack@b` is deleted and `pack` is mapped again
    over a plan without b, `p/pack@b` is a deleted variant: its lock and output stay and `pivot
    status` reports them. The lock it skipped on must not keep naming `p/pack`."""
    mapped = map_removal_project.ONE_FILE_OR_ALL.replace("CALLS", "pack(pipeline.map(planned))")
    root, home = map_removal_project.project(tmp_path, mapped)
    (root / "pipeline.py").write_text(
        map_removal_project.ONE_FILE_OR_ALL.replace("CALLS", map_removal_project.VARIANT_LOOP)
    )
    map_removal_project.write_plan(root, plan)
    variants = map_removal_project.completed(
        map_removal_project.events(helpers.run_pivot(root, home, "repro", "--json"))
    )
    assert variants["p/pack@b"] == ("cached", skip), variants
    kept = [root / ".pivot" / "stages" / "p" / "pack@b.lock", root / "data" / "p" / "pack@b.yaml"]
    before = {path: path.read_bytes() for path in kept}
    (root / "pipeline.py").write_text(mapped)
    map_removal_project.write_plan(root, {key: value for key, value in plan.items() if key != "b"})

    ran = map_removal_project.ok(helpers.run_pivot(root, home, "repro"))
    after = map_removal_project.status_document(root, home)

    assert "removed p/pack@b" not in ran, ran
    assert {path: path.read_bytes() for path in kept if path.is_file()} == before
    assert map_removal_project.removed_stage_report(1) in after.get("suggestions", []), after


def test_a_deleted_variant_beside_the_unmapped_stage_that_skipped_on_an_instances_lock(
    tmp_path: pathlib.Path,
) -> None:
    """`pack` was mapped over keys a, b and c; then `pack` reads the whole directory under the
    same name, beside a variant `p/pack@b` reading key b's file, which skips on the lock instance
    `p/pack@b` left. Once the variant is deleted, its files are a deleted variant's: the next run
    keeps them and `pivot status` reports them."""
    root, home = map_removal_project.project(
        tmp_path,
        map_removal_project.ONE_FILE_OR_ALL.replace("CALLS", "pack(pipeline.map(planned))"),
    )
    beside = 'pack(planned)\n    with pipeline.variant("b"):\n        pack(planned["b.yaml"])'
    (root / "pipeline.py").write_text(map_removal_project.ONE_FILE_OR_ALL.replace("CALLS", beside))
    variant = map_removal_project.completed(
        map_removal_project.events(helpers.run_pivot(root, home, "repro", "--json"))
    )
    assert variant["p/pack@b"] == ("cached", "unchanged (generation)"), variant
    kept = [root / ".pivot" / "stages" / "p" / "pack@b.lock", root / "data" / "p" / "pack@b.yaml"]
    before = {path: path.read_bytes() for path in kept}
    (root / "pipeline.py").write_text(
        map_removal_project.ONE_FILE_OR_ALL.replace("CALLS", "pack(planned)")
    )

    ran = map_removal_project.ok(helpers.run_pivot(root, home, "repro"))
    after = map_removal_project.status_document(root, home)

    assert map_removal_project.removals(ran) == [], ran
    assert {path: path.read_bytes() for path in kept if path.is_file()} == before
    assert map_removal_project.removed_stage_report(1) in after.get("suggestions", []), after


def test_status_of_an_upgraded_project_with_a_stale_producer_reports_no_removed_stage(
    tmp_path: pathlib.Path,
) -> None:
    """A project a pivot before `instance_of` built (``_strip_instance_of``), whose producer is
    stale after an input edit: the mapped stages do not expand in `pivot status`, so no plan is
    known for their instances, exactly as for locks that name the mapped stage. Status must not
    report the live instances' locks and listings as files of renamed or removed stages (main
    reports none); the run that expands the mapped stage decides which stay."""
    root, home = map_removal_project.project(tmp_path, map_removal_project.MAPPED)
    _strip_instance_of(root)
    map_removal_project.write_plan(root, {"a": 5, "b": 2, "c": 3})

    document = map_removal_project.status_document(root, home)

    assert {row["name"]: row["status"] for row in document["stages"]}["p/plan"] == "stale"
    assert not any("renamed/removed" in line for line in document.get("suggestions", [])), document


_OFFSET_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, StageParams, directory, loaders, stage


class PackParams(StageParams):
    offset: int = 0


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def pack(entry: dict[str, int], params: PackParams) -> dict[str, int]:
    return {"packed": 10 * len(entry) + params.offset}


with Pipeline("p") as pipeline:
    entries = pipeline.input("plan.yaml", t=dict[str, int])
    planned = plan(entries)
    CALLS
"""
"""`pack` over one key's file or over the whole directory, with an ``offset`` only the variant
below gives it, so that variant's output is in no cache object."""


_MAPPED_PACK = "pack(pipeline.map(planned), params=PackParams())"


_UNMAPPED_PACK = "pack(planned, params=PackParams())"


_VARIANT_BESIDE = (
    _UNMAPPED_PACK
    + '\n    with pipeline.variant("b"):\n'
    + '        pack(planned["b.yaml"], params=PackParams(offset=100))'
)
"""`p/pack` reading the whole directory, beside a variant `p/pack@b` reading key b's file: the
name an instance of the mapped `p/pack` left behind, which only an unmapped `p/pack` allows."""


def _cached_bytes(root: pathlib.Path) -> set[bytes]:
    """The content of every object in the project's cache: what a removal could be undone
    from."""
    return {
        path.read_bytes()
        for path in (root / ".pivot" / "cache" / "files").rglob("*")
        if path.is_file()
    }


@pytest.mark.parametrize(
    ("after", "plan", "removals"),
    [
        pytest.param(
            _UNMAPPED_PACK,
            None,
            ["p/pack: no longer mapped; removed p/pack@a, p/pack@c"],
            id="unmapped",
        ),
        pytest.param(_MAPPED_PACK, {"a": 1, "c": 3}, [], id="dropped-key"),
    ],
)
def test_a_deleted_variants_no_commit_outputs_are_kept_beside_an_instances_lock(
    tmp_path: pathlib.Path, after: str, plan: Mapping[str, int] | None, removals: list[str]
) -> None:
    """A variant `p/pack@b` ran under `--no-commit` where an instance of the mapped `p/pack`
    had run and committed a lock. The lock still names `p/pack`, the variant's record names no
    mapped stage, and a `--no-commit` run caches nothing, so its outputs are the only copy.
    Once the variant is deleted, neither the stage that is no longer mapped nor the mapped
    stage whose plan has lost key b may take them for an instance's."""
    root, home = map_removal_project.project(
        tmp_path, _OFFSET_PIPELINE.replace("CALLS", _MAPPED_PACK)
    )
    lock_path = root / ".pivot" / "stages" / "p" / "pack@b.lock"
    (root / "pipeline.py").write_text(_OFFSET_PIPELINE.replace("CALLS", _VARIANT_BESIDE))
    map_removal_project.ok(helpers.run_pivot(root, home, "repro", "--no-commit", "p/pack@b"))
    with state.StateDB(root / ".pivot", readonly=True) as state_db:
        record = state_db.get_no_commit_record("p/pack@b")
    assert record is not None and "instance_of" not in record, record
    assert "instance_of: p/pack\n" in lock_path.read_text()
    before = _kept_bytes(root, ("p/pack@b",))
    outputs = {path: data for path, data in before.items() if path.startswith("data/")}
    assert yaml.safe_load(outputs["data/p/pack@b.yaml"]) == {"packed": 110}, outputs
    assert set(outputs.values()).isdisjoint(_cached_bytes(root)), "the cache could restore them"
    (root / "pipeline.py").write_text(_OFFSET_PIPELINE.replace("CALLS", after))
    if plan is not None:
        map_removal_project.write_plan(root, plan)

    ran = map_removal_project.ok(helpers.run_pivot(root, home, "repro"))

    assert map_removal_project.removals(ran) == removals, ran
    assert _kept_bytes(root, ("p/pack@b",)) == before


@pytest.mark.parametrize(
    ("calls", "plan", "report"),
    [
        pytest.param("pack(pipeline.map(planned))", {"a": 1, "c": 3}, 1, id="dropped-key"),
        pytest.param("pack(planned)", {"a": 1, "b": 2, "c": 3}, 3, id="unmapped"),
    ],
)
def test_a_deleted_variant_that_skipped_beside_an_instances_record_keeps_its_files(
    tmp_path: pathlib.Path, calls: str, plan: Mapping[str, int], report: int
) -> None:
    """Instance `p/pack@b` ran once under `--no-commit` after its lock was committed, so its
    `nocommit:` record names `p/pack`. A loop of variants reading the same files then replaced
    the map, and variant `p/pack@b` skipped on the instance's lock in a committed run: that
    skip clears `instance_of` from the record as well as from the lock, so lock and record agree
    again. Once the variant is deleted, its files stay, whether `p/pack` is mapped again over a
    plan without b or reads the whole directory."""
    mapped = map_removal_project.ONE_FILE_OR_ALL.replace("CALLS", "pack(pipeline.map(planned))")
    root, home = map_removal_project.project(tmp_path, mapped)
    lock_path = root / ".pivot" / "stages" / "p" / "pack@b.lock"
    map_removal_project.write_plan(root, {"a": 1, "b": 7, "c": 3})
    map_removal_project.ok(helpers.run_pivot(root, home, "repro", "--no-commit"))
    assert map_removal_project.record_instance_of(root, "p/pack@b") == "p/pack"
    map_removal_project.write_plan(root, {"a": 1, "b": 2, "c": 3})
    (root / "pipeline.py").write_text(
        map_removal_project.ONE_FILE_OR_ALL.replace("CALLS", map_removal_project.VARIANT_LOOP)
    )
    variants = map_removal_project.completed(
        map_removal_project.events(helpers.run_pivot(root, home, "repro", "--json"))
    )
    assert variants["p/pack@b"] == ("cached", "unchanged (generation)"), variants
    assert "instance_of" not in lock_path.read_text()
    assert map_removal_project.record_instance_of(root, "p/pack@b") is None
    kept = [lock_path, root / "data" / "p" / "pack@b.yaml"]
    before = {path: path.read_bytes() for path in kept}
    (root / "pipeline.py").write_text(map_removal_project.ONE_FILE_OR_ALL.replace("CALLS", calls))
    map_removal_project.write_plan(root, plan)

    ran = map_removal_project.ok(helpers.run_pivot(root, home, "repro"))
    after = map_removal_project.status_document(root, home)

    assert "removed p/pack@b" not in ran, ran
    assert {path: path.read_bytes() for path in kept if path.is_file()} == before
    assert map_removal_project.removed_stage_report(report) in after.get("suggestions", []), after


def test_an_instance_that_skipped_beside_a_variants_record_goes_once_its_key_leaves(
    tmp_path: pathlib.Path,
) -> None:
    """A variant `p/pack@b` beside the unmapped `p/pack` ran under `--no-commit` where instance
    `p/pack@b`'s committed lock was left, so its record names no mapped stage. Once `p/pack` is
    mapped again, instance `p/pack@b` skips on its lock in a committed run, restoring its output:
    that skip must make the record name `p/pack`, or the record keeps the instance from ever
    going. When key b leaves the plan, the next run removes it, and `pivot status` reports no
    file of a removed stage."""
    mapped = map_removal_project.ONE_FILE_OR_ALL.replace("CALLS", "pack(pipeline.map(planned))")
    root, home = map_removal_project.project(tmp_path, mapped)
    beside = 'pack(planned)\n    with pipeline.variant("b"):\n        pack(entries)'
    (root / "pipeline.py").write_text(map_removal_project.ONE_FILE_OR_ALL.replace("CALLS", beside))
    map_removal_project.ok(helpers.run_pivot(root, home, "repro", "--no-commit", "p/pack@b"))
    assert map_removal_project.record_instance_of(root, "p/pack@b") is None
    (root / "pipeline.py").write_text(mapped)
    instances = map_removal_project.completed(
        map_removal_project.events(helpers.run_pivot(root, home, "repro", "--json"))
    )
    assert instances["p/pack@b"][0] == "cached", instances
    assert map_removal_project.record_instance_of(root, "p/pack@b") == "p/pack"
    map_removal_project.write_plan(root, {"a": 1, "c": 3})

    ran = map_removal_project.ok(helpers.run_pivot(root, home, "repro"))
    after = map_removal_project.status_document(root, home)

    assert "p/pack: expanded into 2 stages; removed p/pack@b, whose key left the plan" in ran, ran
    assert not (root / ".pivot" / "stages" / "p" / "pack@b.lock").exists()
    assert not (root / "data" / "p" / "pack@b.yaml").exists()
    assert map_removal_project.record_instance_of(root, "p/pack@b") == "no record"
    assert not any("renamed/removed" in line for line in after.get("suggestions", [])), after


@pytest.mark.parametrize(
    ("replacement", "after", "plan"),
    [
        pytest.param(
            'pack(planned)\n    with pipeline.variant("b"):\n        pack(planned["b.yaml"])',
            "pack(planned)",
            None,
            id="unmapped",
        ),
        pytest.param(
            map_removal_project.VARIANT_LOOP,
            "pack(pipeline.map(planned))",
            {"a": 1, "c": 3},
            id="dropped-key",
        ),
    ],
)
def test_a_deleted_variant_that_skipped_after_an_instances_no_commit_run_keeps_its_files(
    tmp_path: pathlib.Path, replacement: str, after: str, plan: Mapping[str, int] | None
) -> None:
    """Instance `p/pack@b` ran under `--no-commit`, so it has a record. A variant `p/pack@b`
    then skipped in a committed run on the instance's lock, which cleared the lock's field. Once
    the variant is deleted, its files stay and `pivot status` reports them, whatever the skip
    left in the record: the lock names no mapped stage, so lock and record cannot all agree."""
    root, home = map_removal_project.project(
        tmp_path,
        map_removal_project.ONE_FILE_OR_ALL.replace("CALLS", "pack(pipeline.map(planned))"),
    )
    map_removal_project.ok(
        helpers.run_pivot(root, home, "repro", "--no-commit", "--force", "p/pack@b")
    )
    (root / "pipeline.py").write_text(
        map_removal_project.ONE_FILE_OR_ALL.replace("CALLS", replacement)
    )
    variants = map_removal_project.completed(
        map_removal_project.events(helpers.run_pivot(root, home, "repro", "--json"))
    )
    assert variants["p/pack@b"][0] == "cached", variants
    assert map_removal_project.record_instance_of(root, "p/pack@b") != "no record"
    kept = [root / ".pivot" / "stages" / "p" / "pack@b.lock", root / "data" / "p" / "pack@b.yaml"]
    assert "instance_of" not in kept[0].read_text()
    before = {path: path.read_bytes() for path in kept}
    (root / "pipeline.py").write_text(map_removal_project.ONE_FILE_OR_ALL.replace("CALLS", after))
    if plan is not None:
        map_removal_project.write_plan(root, plan)

    ran = map_removal_project.ok(helpers.run_pivot(root, home, "repro"))

    assert "removed p/pack@b" not in ran, ran
    assert {path: path.read_bytes() for path in kept if path.is_file()} == before
    assert map_removal_project.removed_stage_report(1) in map_removal_project.status_document(
        root, home
    ).get("suggestions", [])


def test_commands_that_commit_nothing_leave_a_disagreeing_membership_alone(
    tmp_path: pathlib.Path,
) -> None:
    """Variant `p/pack@b` is registered beside the unmapped `p/pack`, so it is no instance, but
    its lock and its `nocommit:` record still name `p/pack`. `pivot status`, `pivot verify`,
    `pivot repro --explain`, `pivot repro --dry-run` and `pivot repro --no-commit` commit
    nothing, so each leaves the lock's bytes and the record's as they were. The control: the
    committed run that follows skips the variant and clears `instance_of` from both."""
    mapped = map_removal_project.ONE_FILE_OR_ALL.replace("CALLS", "pack(pipeline.map(planned))")
    root, home = map_removal_project.project(tmp_path, mapped)
    beside = 'pack(planned)\n    with pipeline.variant("b"):\n        pack(planned["b.yaml"])'
    (root / "pipeline.py").write_text(map_removal_project.ONE_FILE_OR_ALL.replace("CALLS", beside))
    map_removal_project.rewrite_no_commit_record(
        root / ".pivot", "p/pack@b", {"instance_of": "p/pack"}
    )
    lock_path = root / ".pivot" / "stages" / "p" / "pack@b.lock"
    assert "instance_of: p/pack\n" in lock_path.read_text()

    def recorded() -> tuple[bytes, bytes | None]:
        with state.StateDB(root / ".pivot", readonly=True) as state_db:
            return lock_path.read_bytes(), state_db.get_raw(b"nocommit:p/pack@b")

    before = recorded()
    for command in (
        ("status",),
        ("verify",),
        ("repro", "--explain"),
        ("repro", "--dry-run"),
        ("repro", "--no-commit", "p/pack@b"),
    ):
        helpers.run_pivot(root, home, *command)
        assert recorded() == before, command

    map_removal_project.ok(helpers.run_pivot(root, home, "repro", "p/pack@b"))

    assert "instance_of" not in lock_path.read_text()
    assert map_removal_project.record_instance_of(root, "p/pack@b") in (None, "no record")
