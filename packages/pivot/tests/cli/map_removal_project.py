"""Shared real-project fixtures and CLI helpers for map removal tests."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import yaml

from pivot.storage import cache, state
from tests import helpers

if TYPE_CHECKING:
    import pathlib
    import subprocess
    from collections.abc import Callable, Mapping


PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, loaders, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    if any(value < 0 for value in entries.values()):
        raise ValueError("a negative entry")
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def cut(entry: dict[str, int]) -> dict[str, int]:
    return {"cut": entry["value"] * 2}


@stage
def pack(
    cut: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {"cut.yaml": cut, "doubled.yaml": {"value": cut["cut"] * 2}}


with Pipeline("p") as pipeline:
    planned = plan(pipeline.input("plan.yaml", t=dict[str, int]))
    pack(cut(pipeline.map(planned)))
"""


DROPPED = ("p/cut@b", "p/pack@b")


KEPT = ("p/cut@a", "p/cut@c", "p/pack@a", "p/pack@c")


def ok(proc: subprocess.CompletedProcess[str]) -> str:
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0, out
    return out


def stdout(proc: subprocess.CompletedProcess[str]) -> str:
    ok(proc)
    return proc.stdout


def write_plan(root: pathlib.Path, plan: Mapping[str, int]) -> None:
    (root / "data" / "raw").mkdir(parents=True, exist_ok=True)
    (root / "data" / "raw" / "plan.yaml").write_text(yaml.safe_dump(dict(plan)))


def move_state_dir(root: pathlib.Path, home: pathlib.Path) -> None:
    """Set `core.state_dir` to `.state`: the state moves there, while every lock stays in
    `.pivot/stages` until a run writes the stage's next lock in `.state/stages`."""
    ok(helpers.run_pivot(root, home, "config", "set", "core.state_dir", ".state"))


def project(
    tmp_path: pathlib.Path,
    pipeline: str = PIPELINE,
    *,
    no_commit: bool = False,
    plan: Mapping[str, int] | None = None,
) -> tuple[pathlib.Path, pathlib.Path]:
    """A git project holding ``pipeline``, by default a mapped one, run once over keys a, b and c
    (``plan``: over its keys; ``no_commit``: with ``--no-commit``)."""
    home = tmp_path / "home"
    home.mkdir()
    root = tmp_path / "project"
    root.mkdir()
    for args in (
        ("git", "init", "-q"),
        ("git", "config", "user.email", "t@example.com"),
        ("git", "config", "user.name", "t"),
    ):
        ok(helpers.run_cli(root, home, *args))
    ok(helpers.run_pivot(root, home, "init"))
    (root / "pipeline.py").write_text(pipeline)
    write_plan(root, {"a": 1, "b": 2, "c": 3} if plan is None else plan)
    ok(helpers.run_pivot(root, home, "repro", *(["--no-commit"] if no_commit else [])))
    return root, home


def snapshot(root: pathlib.Path) -> dict[str, bytes]:
    """Every file of the outputs, the locks and listings, and the cache, with its bytes."""
    return {
        str(path.relative_to(root)): path.read_bytes()
        for top in ("data", ".pivot/stages", ".pivot/cache/files")
        for path in (root / top).rglob("*")
        if path.is_file()
    }


def files_under(directory: pathlib.Path) -> dict[str, bytes]:
    """Each file under ``directory`` with its bytes, by its path there; none when it is absent."""
    return {
        path.relative_to(directory).as_posix(): path.read_bytes()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def dropped_by_the_producer_alone(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """The project after key b left the plan in a run of the producer alone: `pivot repro p/plan`
    expands nothing, so it removes nothing, and `p/plan` is current with a listing without b."""
    root, home = project(tmp_path)
    write_plan(root, {"a": 1, "c": 3})
    ok(helpers.run_pivot(root, home, "repro", "p/plan"))
    return root, home


def instance_files(root: pathlib.Path, instance: str) -> list[str]:
    """The instance's files beside its lock, relative to the stages directory."""
    stages = root / ".pivot" / "stages"
    return sorted(str(path.relative_to(stages)) for path in stages.glob(f"{instance}[.=]*"))


def outputs(root: pathlib.Path, instance: str) -> pathlib.Path:
    """The instance's output in the workspace: `p/cut`'s a file, `p/pack`'s a directory."""
    name = instance.removeprefix("p/")
    return root / "data" / "p" / (f"{name}.yaml" if name.startswith("cut@") else name)


def output_objects(root: pathlib.Path, instance: str) -> set[str]:
    """Every cache object the instance's outputs need: each hash its lock records for them (a
    file's, a directory's listing) and each file its outputs hold now."""
    document = yaml.safe_load((root / ".pivot" / "stages" / f"{instance}.lock").read_text())
    records = document["records"] if "records" in document else document
    objects = set[str]()
    for entry in records["outs"]:
        objects.update(entry[key] for key in ("hash", "listing") if key in entry)
    output = outputs(root, instance)
    files = [output] if output.is_file() else [path for path in output.rglob("*") if path.is_file()]
    objects.update(cache.hash_file(path, None)[0] for path in files)
    return objects


def status_document(root: pathlib.Path, home: pathlib.Path, *targets: str) -> dict[str, Any]:
    ran = helpers.run_pivot(root, home, "status", "--stages-only", "--json", *targets)
    return json.loads(stdout(ran))


def status_rows(root: pathlib.Path, home: pathlib.Path) -> dict[str, str]:
    return {row["name"]: row["status"] for row in status_document(root, home)["stages"]}


def assert_kept_whole(root: pathlib.Path, instance: str) -> None:
    assert (root / ".pivot" / "stages" / f"{instance}.lock").is_file(), instance
    assert outputs(root, instance).exists(), instance
    if instance.startswith("p/pack@"):
        assert f"{instance}=.listing" in instance_files(root, instance), instance


def rewrite_no_commit_record(
    state_dir: pathlib.Path, instance: str, update: Mapping[str, object]
) -> None:
    with state.StateDB(state_dir) as state_db:
        record = dict(state_db.get_no_commit_record(instance) or {})
        record.update(update)
        state_db.apply_deferred_writes(
            instance,
            [],
            {"no_commit_record": record},  # pyright: ignore[reportArgumentType] - test fixture
        )


MAPPED = """\
from typing import Annotated

from pivot import Pipeline, directory, loaders, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def count(entry: dict[str, int]) -> dict[str, int]:
    return {"count": 1}


@stage
def pack(
    entry: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {"entry.yaml": entry}


with Pipeline("p") as pipeline:
    planned = plan(pipeline.input("plan.yaml", t=dict[str, int]))
    count(pipeline.map(planned))
    pack(pipeline.map(planned))
"""


OLD_COUNTS = ("p/count@a", "p/count@b", "p/count@c")


PACKS = ("p/pack@a", "p/pack@b", "p/pack@c")


def unmap_count() -> str:
    """`_MAPPED` with `p/count` reading the whole directory under the same name."""
    return MAPPED.replace(
        'def count(entry: dict[str, int]) -> dict[str, int]:\n    return {"count": 1}',
        "def count(files: dict[str, dict[str, int]]) -> dict[str, int]:\n"
        + '    return {"count": len(files)}',
    ).replace("    count(pipeline.map(planned))\n", "    count(planned)\n")


def unmap_pack() -> str:
    """`_MAPPED` with `p/pack` copying the whole directory under the same name."""
    return (
        MAPPED.replace(
            "def pack(\n    entry: dict[str, int],\n",
            "def pack(\n    files: dict[str, dict[str, int]],\n",
        )
        .replace(
            '    return {"entry.yaml": entry}',
            "    return files",
        )
        .replace("    pack(pipeline.map(planned))\n", "    pack(planned)\n")
    )


def count_output(root: pathlib.Path, instance: str) -> pathlib.Path:
    return root / "data" / f"{instance}.yaml"


def assert_old_count_kept(root: pathlib.Path, instance: str) -> None:
    assert (root / ".pivot" / "stages" / f"{instance}.lock").is_file(), instance
    assert yaml.safe_load(count_output(root, instance).read_text()) == {"count": 1}, instance


def json_events(stdout: str) -> list[dict[str, Any]]:
    """Each JSON line of a `--json` run's output."""
    return [json.loads(line) for line in stdout.splitlines() if line.startswith("{")]


def events(proc: subprocess.CompletedProcess[str]) -> list[dict[str, object]]:
    return json_events(stdout(proc))


def removals(out: str) -> list[str]:
    """Each line of a run's output that names instances the run removed."""
    return [line for line in out.splitlines() if "; removed " in line]


def removed_stage_report(count: int) -> str:
    """`pivot status`'s suggestion for ``count`` lock and listing files of removed stages."""
    files = "file" if count == 1 else "files"
    return (
        f"{count} orphaned lock or listing {files} from renamed/removed stages. "
        + "Old outputs may still exist on disk."
    )


def completed(events: list[dict[str, object]]) -> dict[object, tuple[object, object]]:
    """Each stage a `--json` run completed, with its status and reason."""
    return {
        event["stage"]: (event["status"], event["reason"])
        for event in events
        if event["type"] == "stage_complete"
    }


LEFTOVER_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, loaders, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def pack(entry: dict[str, int]) -> dict[str, int]:
    return {"packed": sum(entry.values())}


with Pipeline("p") as pipeline:
    entries = pipeline.input("plan.yaml", t=dict[str, int])
    planned = plan(entries)
    CALLS
"""


ONE_FILE_OR_ALL = LEFTOVER_PIPELINE.replace(
    'return {"packed": sum(entry.values())}', 'return {"n": len(entry)}'
)
"""`pack` takes one key's file (an instance, or a variant reading that file) or the whole
directory (unmapped), and writes how many entries it got."""


ONE_FILE_MAPPED = ONE_FILE_OR_ALL.replace("CALLS", "pack(pipeline.map(planned))")
"""`p/pack` mapped over `p/plan`'s directory: one instance per key of the plan."""


VARIANT_LOOP = (
    'for key in ("a", "b", "c"):\n'
    + "        with pipeline.variant(key):\n"
    + '            pack(planned[f"{key}.yaml"])'
)


def record_instance_of(root: pathlib.Path, stage: str) -> object:
    """What the stage's `nocommit:` record names in `instance_of`: None without the field,
    ``"no record"`` without a record."""
    with state.StateDB(root / ".pivot", readonly=True) as state_db:
        record = state_db.get_no_commit_record(stage)
    if record is None:
        return "no record"
    return record["instance_of"] if "instance_of" in record else None


STALE_LISTING = "its bytes hash to"
"""What a reader writes after a committed listing's path when that listing's bytes do not hash to
the directory hash its lock records (`<path>: its bytes hash to <h>, not to the directory hash
<h> its lock or .pvt records`): the warning when it then uses the cache's copy of the listing,
the error when the cache holds none."""


def run_while_state_dir_unwritable(root: pathlib.Path, run: Callable[[], object]) -> None:
    """Make `.state/locks`, then call ``run`` while `.state` itself cannot be written (the mode of
    `.state` alone set to 0o555), so a run falls back to `.pivot`; `.state` is set back to 0o755
    after, whether or not ``run`` raised."""
    state_dir = root / ".state"
    (state_dir / "locks").mkdir(exist_ok=True)
    state_dir.chmod(0o555)
    try:
        run()
    finally:
        state_dir.chmod(0o755)


def fallen_back_project(
    tmp_path: pathlib.Path, pipeline: str = ONE_FILE_MAPPED
) -> tuple[pathlib.Path, pathlib.Path]:
    """``pipeline``, by default `p/pack` mapped over `p/plan`'s directory, run once under `.pivot`
    over keys a, b and c (``project``); then `core.state_dir` set to `.state` and a run over keys
    a (now 10), b and c, which writes `p/plan`'s lock and listing over a, b and c in
    `.state/stages`; then a run over keys a and c while `.state` itself cannot be written (its
    `locks` directory made first, the mode of `.state` alone set to 0o555), so the run falls back
    to `.pivot`; then `.state` writable again (0o755).

    `p/plan`'s current lock is then its lock in `.pivot/stages`, over keys a and c, the one the
    run records name as written last; `.state/stages` keeps the older lock and listing over keys
    a, b and c. Root ignores directory permission bits, so a test that builds this skips as
    root."""
    root, home = project(tmp_path, pipeline)
    move_state_dir(root, home)
    write_plan(root, {"a": 10, "b": 2, "c": 3})
    ok(helpers.run_pivot(root, home, "repro"))
    write_plan(root, {"a": 10, "c": 3})
    run_while_state_dir_unwritable(root, lambda: ok(helpers.run_pivot(root, home, "repro")))
    return root, home


def recorded_listing(lock_file: pathlib.Path) -> str:
    """The hash of the listing ``lock_file``, a lock of `p/plan` or of another stage whose first
    output is a directory, records for that directory."""
    document = yaml.safe_load(lock_file.read_text())
    return document["records"]["outs"][0]["listing"]


def drop_cached(root: pathlib.Path, hashes: set[str]) -> None:
    """Delete the objects at ``hashes`` from the cache of each state directory, `.pivot` and
    `.state`."""
    for object_hash in hashes:
        for state_dir in (".pivot", ".state"):
            cache_files = root / state_dir / "cache" / "files"
            (cache_files / object_hash[:2] / object_hash[2:]).unlink(missing_ok=True)


def drop_cached_listing(root: pathlib.Path, stage: str = "p/plan") -> str:
    """Delete from the cache of each state directory, `.pivot` and `.state`, the object of the
    listing that ``stage``'s lock in `.pivot/stages` records for its directory output (in
    ``fallen_back_project``'s state, `p/plan`'s current lock), and return that listing's hash.
    A reader then finds that listing only in the file committed beside the lock: no copy in the
    cache makes up for a read of another stages directory's listing. The objects of the
    directory's files stay in the cache."""
    listing_hash = recorded_listing(root / ".pivot" / "stages" / f"{stage}.lock")
    drop_cached(root, {listing_hash})
    return listing_hash
