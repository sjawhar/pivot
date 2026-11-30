"""What pivot v0.11.3 wrote reads the same at the head (R4 of BET-1792: "Locks, local run keys and
local run-cache rows keep their format, so a project's committed locks read the same after the
upgrade").

The fixture ``tests/fixtures/v0_11_3_project`` is what v0.11.3 (commit fdafb05c) wrote for a
two-stage project: stage fmt/plan writes the directory data/fmt/plan, so its listing is committed
beside its lock, and stage fmt/count reads it and writes the file data/fmt/count.txt. It was
made with this tree's own ``pivot`` at fdafb05c (``git diff --stat fdafb05c --
packages/pivot/src`` printed nothing) on 2026-11-30, in a ``mktemp -d`` directory ``$S`` under
``$TMPDIR``, with ``P`` and ``PY`` this checkout's ``.venv/bin/pivot`` and ``.venv/bin/python``
and ``F`` the fixture directory. First ``$S/project/pipeline.py`` was written with the bytes of
``$F/pipeline.py``; then::

    mkdir "$S/home" && cd "$S/project" && git init -q && git config user.email t@example.com \\
      && git config user.name t && HOME="$S/home" "$P" init \\
      && printf '/data/\\n__pycache__/\\n' > .gitignore && HOME="$S/home" "$P" repro --jsonl
    mkdir -p "$F/stages" "$F/cache/files/4a" "$F/cache/files/60" "$F/cache/files/af" \\
      "$F/cache/files/fb" && cp pipeline.py "$F/pipeline.py" \\
      && cp -r .pivot/stages/fmt "$F/stages/fmt" \\
      && for o in 4a/42136d787f2300 60/21b5621680598b af/c37974405adf22 fb/bde8981eccc855; do
           cp ".pivot/cache/files/$o" "$F/cache/files/$o"; done && chmod -R u+w "$F"
    "$PY" -c "
    import json, pathlib
    from pivot.storage import state
    with state.StateDB(pathlib.Path('.pivot'), readonly=True) as db:
        rows = {key: body.decode() for key, body in db.list_run_cache_rows()}
    pathlib.Path('$F/run_cache_rows.json').write_text(json.dumps(rows, indent=2, sort_keys=True) + '\\n')
    "

The run printed ``"status": "ran"`` for both stages. ``run_cache_rows.json`` holds each local
run-cache row as v0.11.3 filed it in its StateDB: its key (``<stage>:<16-hex input hash>``, under
LMDB's ``runcache:`` prefix) and its bytes. The four cache objects are the ones those rows and
locks name. ``pipeline.py`` is the project's own file, byte for byte; its stages raise when
``FIXTURE_STAGES_MUST_NOT_RUN`` is set, whose value no fingerprint holds.
"""

from __future__ import annotations

import json
import pathlib
import shutil

from pivot import run_history, types
from pivot.storage import listing, lock, state
from tests import helpers

_FIXTURE = pathlib.Path(__file__).parent.parent / "fixtures" / "v0_11_3_project"
_PLAN = types.ArtifactIdentity("fmt/plan", None)
_COUNT = types.ArtifactIdentity("fmt/count", None)
_PLAN_RECORD = types.DirHash(hash="4a42136d787f2300", nfiles=2, size=4)

# Each fixture lock as v0.11.3 reads it: `lock.StageLock(<stage>, <fixture>/stages).read()`,
# printed with pprint at fdafb05c (the command is test_a_v0_11_3_lock_reads_the_same's).
_V0_11_3_LOCKS: dict[str, types.LockData] = {
    "fmt/plan": types.LockData(
        code_manifest={
            "out:fmt/plan:loader:pivot.loaders.Text:empty": "f346543fc28fb29c",
            "out:fmt/plan:loader:pivot.loaders.Text:load": "69b78870ffe7932d",
            "out:fmt/plan:loader:pivot.loaders.Text:save": "952962a56fe6457b",
            "out:fmt/plan:tag": "directory",
            "self:plan": "90eccea7d9b4d550",
        },
        params={},
        dep_hashes={},
        output_hashes={_PLAN: _PLAN_RECORD},
        output_paths={_PLAN: "data/fmt/plan"},
    ),
    "fmt/count": types.LockData(
        code_manifest={
            "dep:plan:loader:pivot.loaders.Text:empty": "f346543fc28fb29c",
            "dep:plan:loader:pivot.loaders.Text:load": "69b78870ffe7932d",
            "dep:plan:loader:pivot.loaders.Text:save": "952962a56fe6457b",
            "out:fmt/count:loader:pivot.loaders.Text:empty": "f346543fc28fb29c",
            "out:fmt/count:loader:pivot.loaders.Text:load": "69b78870ffe7932d",
            "out:fmt/count:loader:pivot.loaders.Text:save": "952962a56fe6457b",
            "out:fmt/count:tag": "data",
            "self:count": "dd73b0985ee49559",
            "wire:plan": "fmt/plan",
        },
        params={},
        dep_hashes={_PLAN: _PLAN_RECORD},
        output_hashes={_COUNT: types.FileHash(hash="6021b5621680598b")},
        output_paths={_COUNT: "data/fmt/count.txt"},
    ),
}

# fmt/plan's committed listing (stages/fmt/plan=.listing) as v0.11.3 reads it
_V0_11_3_PLAN_LISTING = listing.DirListing(
    files=[
        types.DirManifestEntry(relpath="a.txt", hash="fbbde8981eccc855", size=2, isexec=False),
        types.DirManifestEntry(relpath="b.txt", hash="afc37974405adf22", size=2, isexec=False),
    ],
    empty_dirs=[],
)

# The workspace v0.11.3's run left: each output file and its bytes
_V0_11_3_OUTPUTS = {
    "data/fmt/plan/a.txt": b"a\n",
    "data/fmt/plan/b.txt": b"b\n",
    "data/fmt/count.txt": b"2",
}


def _helper_v0_11_3_project(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """The fixture's project rebuilt at the head, as it was made: a git repository that `pivot
    init` set up, the fixture's pipeline.py and .gitignore, and the fixture's cache objects in
    the project's cache. No lock, no StateDB row, no output. Returns the root and the home its
    commands run with (``helpers.run_pivot``)."""
    root, home = helpers.git_project(tmp_path)
    shutil.copyfile(_FIXTURE / "pipeline.py", root / "pipeline.py")
    (root / ".gitignore").write_text("/data/\n__pycache__/\n")
    shutil.copytree(_FIXTURE / "cache" / "files", root / ".pivot" / "cache" / "files")
    return root, home


def _helper_outputs(root: pathlib.Path) -> dict[str, bytes]:
    """Each output file in the workspace and its bytes."""
    return {name: (root / name).read_bytes() for name in _V0_11_3_OUTPUTS if (root / name).exists()}


def test_a_v0_11_3_lock_reads_the_same(tmp_path: pathlib.Path) -> None:
    """The locks and the listing v0.11.3 committed read at the head as at v0.11.3, and `pivot
    checkout` then `pivot status` call both stages cached.

    The expected LockData and listing were printed at fdafb05c with::

        uv run python -c "
        import pathlib, pprint
        from pivot.storage import listing, lock
        from pivot import types
        stages = pathlib.Path('packages/pivot/tests/fixtures/v0_11_3_project/stages')
        for name in ('fmt/plan', 'fmt/count'):
            data = lock.StageLock(name, stages).read()
            pprint.pprint(data, width=100)
        sl = lock.StageLock('fmt/plan', stages)
        data = sl.read()
        ident = types.ArtifactIdentity('fmt/plan', None)
        print(sl.output_listing_path(ident))
        pprint.pprint(listing.read(sl.output_listing_path(ident), data['output_hashes'][ident], None), width=100)
        "

    and the fixture was made as the module docstring says. The expected status rows are what
    ``pivot status --json`` printed in the fixture's project right after its run at fdafb05c.
    """
    root, home = _helper_v0_11_3_project(tmp_path)
    stages_dir = lock.get_stages_dir(root / ".pivot")
    shutil.copytree(_FIXTURE / "stages" / "fmt", stages_dir / "fmt")

    read = {name: lock.StageLock(name, stages_dir).read() for name in _V0_11_3_LOCKS}
    plan_lock = lock.StageLock("fmt/plan", stages_dir)
    members = listing.read(plan_lock.output_listing_path(_PLAN), _PLAN_RECORD, None)

    assert read == _V0_11_3_LOCKS
    assert members == _V0_11_3_PLAN_LISTING

    helpers.ok(helpers.run_pivot(root, home, "checkout"))
    status = helpers.run_pivot(root, home, "status", "--json")

    assert _helper_outputs(root) == _V0_11_3_OUTPUTS
    assert status.returncode == 0, status.stdout + status.stderr
    assert json.loads(status.stdout)["stages"] == [
        {"name": "fmt/plan", "status": "cached", "reason": "", "upstream_stale": []},
        {"name": "fmt/count", "status": "cached", "reason": "", "upstream_stale": []},
    ]


def test_a_v0_11_3_run_cache_row_restores(tmp_path: pathlib.Path) -> None:
    """Each local run-cache row v0.11.3 filed, filed in a fresh StateDB under the key v0.11.3
    used, through the writer pivot uses (``StateDB.apply_deferred_writes``), restores its stage
    at the head with no lock and no run: `pivot repro` reports each stage ``unchanged (run
    cache)``, writes v0.11.3's outputs, and the stage functions, which raise when
    ``FIXTURE_STAGES_MUST_NOT_RUN`` is set, never run. A run key computed differently at the
    head would miss the row, and the stage would run and fail.

    The fixture was made as the module docstring says; ``run_cache_rows.json`` holds the rows.
    """
    root, home = _helper_v0_11_3_project(tmp_path)
    rows: dict[str, str] = json.loads((_FIXTURE / "run_cache_rows.json").read_text())

    with state.StateDB(root / ".pivot") as state_db:
        for key, body in rows.items():
            stage_name, input_hash = key.rsplit(":", 1)
            state_db.apply_deferred_writes(
                stage_name,
                [],
                types.DeferredWrites(
                    run_cache_input_hash=input_hash,
                    run_cache_entry=run_history.deserialize_run_cache_entry(body.encode()),
                ),
            )
        filed = {key: body.decode() for key, body in state_db.list_run_cache_rows()}

    assert filed == rows, "the writer files v0.11.3's bytes under v0.11.3's key"
    assert not list(lock.get_stages_dir(root / ".pivot").rglob("*.lock"))

    proc = helpers.run_pivot(
        root, home, "repro", "--jsonl", extra_env={"FIXTURE_STAGES_MUST_NOT_RUN": "1"}
    )

    assert proc.returncode == 0, proc.stdout + proc.stderr
    completed = helpers.completed_stages(proc.stdout)
    assert {stage: (event["status"], event["reason"]) for stage, event in completed.items()} == {
        "fmt/plan": ("cached", "unchanged (run cache)"),
        "fmt/count": ("cached", "unchanged (run cache)"),
    }
    assert _helper_outputs(root) == _V0_11_3_OUTPUTS
