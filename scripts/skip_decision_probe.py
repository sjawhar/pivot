from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
import tempfile
import time
from typing import Any

spec = importlib.util.spec_from_file_location("agreement_driver", sys.argv[1])
assert spec is not None and spec.loader is not None
d = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = d
spec.loader.exec_module(d)


def chain(row: Any) -> None:
    root = row.project("chain")
    row.seed(root)
    original = row.api("original", root)
    original_keys = {name: seen.run_key for name, seen in original.rows.items()}
    d.params(root, {"test/a": {"value": "b"}})
    row.seed(root)
    d.params(root, {"test/a": {"value": "a"}})
    predicted, actual = d.normal(row, root)
    d.expect(
        row,
        predicted,
        dict.fromkeys(("test/a", "test/b", "test/c"), "run_cache"),
        ran=actual,
        exact=True,
    )
    row.check(
        {name: seen.run_key for name, seen in actual.rows.items()} == original_keys,
        "a,b,a changed a run key",
    )
    row.check((root / "data/test/c.txt").read_text() == "A!", "chain did not restore final bytes")


def directory_member(row: Any) -> None:
    root = d.base_seeded(row)
    member = root / "data/c/produce/parts/part2.txt"
    before = member.read_bytes()
    d.hand_edit(member, "edited directory member")
    predicted, actual = d.normal(row, root)
    d.expect(
        row,
        predicted,
        {**dict.fromkeys(d.BASE_STAGES, "skip"), d.PRODUCE: "restore"},
        ran=actual,
        exact=True,
    )
    row.check(member.read_bytes() == before, "directory member was not restored")


def missing_cache_current_disk(row: Any) -> None:
    root = d.base_seeded(row)
    output = root / d.PRODUCE_FILE
    original = output.read_bytes()
    record = row.tool(root, "lock", stage=d.PRODUCE)["outputs"]["file"]
    d.cache_object(root, record["hash"]).unlink()
    predicted, actual = d.normal(row, root)
    d.expect(row, predicted, dict.fromkeys(d.BASE_STAGES, "skip"), ran=actual, exact=True)
    row.check(output.read_bytes() == original, "cache loss changed the current workspace output")


HELD = """import importlib, json, os, pathlib, sys
root, module_root, module_name, damage = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3], sys.argv[4]
os.chdir(root)
sys.path[:0] = [str(module_root), str(root)]
# Ordinary user import precedes discovery, with no fixture-installed import hook.
importlib.import_module(module_name)
from pivot import api, discovery, exceptions
changed = module_root / (module_name + ".py")
with api.project_scope(root):
    pipeline = discovery.discover_pipeline(project_root=root)
    assert pipeline is not None
    first = api.stage_decisions(pipeline)
    assert [(r["stage"], r["outcome"]) for r in first] == [("held/value", "skip")], first
    assert first == api.stage_decisions(pipeline), "unchanged repeated prediction differs"
    if damage == "edit":
        changed.write_text(changed.read_text().replace("return 'old'", "return 'new body'"))
    elif damage == "removed":
        changed.unlink()
    elif damage == "unreadable":
        changed.chmod(0)
    elif damage == "fifo":
        changed.unlink()
        os.mkfifo(changed)
    else:
        raise AssertionError(damage)
    try:
        api.stage_decisions(pipeline)
    except exceptions.PipelineConfigError as error:
        message = str(error)
        assert str(changed) in message, message
        assert "load the pipeline again" in message.lower(), message
        print(json.dumps({"first": first, "damage": damage, "file": str(changed), "exception": type(error).__name__, "message": message}))
    else:
        raise AssertionError("changed loaded source returned decisions")
"""


def held(row: Any, source: str, damage: str) -> None:
    root = row.project("value")
    module_root = root if source == "local_stage" else row.dir / "external"
    module_root.mkdir(exist_ok=True)
    name = "held_" + source
    body = (
        "def helper() -> str:\n    return 'old'\n"
        if source == "external_helper"
        else "from pivot import stage\n\n@stage\ndef value() -> str:\n    return 'old'\n"
    )
    (module_root / (name + ".py")).write_text(body)
    stage = (
        f"import {name}\nfrom pivot import stage\n\n@stage\ndef value() -> str:\n    return {name}.helper()\n"
        if source == "external_helper"
        else f"from {name} import value\n"
    )
    # The uninstrumented consumer must import files older than its process-start trust margin.
    time.sleep(3)
    (root / "pipeline.py").write_text(
        "from pivot import Pipeline\n"
        + stage
        + '\nwith Pipeline("held") as pipeline:\n    value()\n'
    )
    row.env["PYTHONPATH"] = str(module_root)
    row.seed(root)
    result = row.command(
        "held_source", root, [sys.executable, "-c", HELD, str(root), str(module_root), name, damage]
    )
    row.check(result.code == 0, result.stdout + result.stderr)
    if damage == "edit":
        fresh = d.parse(row.pivot("fresh_status", root, "status", "--json"), "status")
        row.record(fresh)
        seen = fresh.rows.get("held/value")
        row.check(
            fresh.code == 0
            and seen is not None
            and seen.outcome == "run"
            and seen.raw["status"] == "stale"
            and "Code changed" in seen.reason,
            "new process did not detect edited source: " + fresh.stdout + fresh.stderr,
        )


out = pathlib.Path(sys.argv[2]).resolve()
out.mkdir(parents=True)
work = pathlib.Path(tempfile.mkdtemp(prefix="installed-probe-"))
cases = [
    d.Case(
        "attack-chain",
        "",
        "three-stage params a,b,a",
        "chain",
        "",
        "a,b,a",
        "all restore original run keys",
        False,
        chain,
    ),
    d.Case(
        "attack-directory",
        "",
        "edited directory member",
        "base",
        "",
        "replace part2",
        "restore original bytes",
        False,
        directory_member,
    ),
    d.Case(
        "attack-cache-current",
        "",
        "cache object absent while workspace output matches",
        "base",
        "",
        "unlink cached file object only",
        "matching workspace stays skip",
        False,
        missing_cache_current_disk,
    ),
]
for source in ("local_stage", "external_stage", "external_helper"):
    for damage in ("edit", "removed", "unreadable", "fifo"):
        cases.append(
            d.Case(
                "attack-source",
                source + "-" + damage,
                "held source refusal",
                "value",
                "",
                "preimport; seed; hold; damage",
                "PipelineConfigError names source and reload remedy",
                False,
                lambda row, source=source, damage=damage: held(row, source, damage),
            )
        )
harness = d.Harness(out, work, 1200, cases)
try:
    for case in cases:
        d.run_case(harness, case)
finally:
    harness.close()
    harness.write()
failed = [record for record in harness.records.values() if record["verdict"] != "pass"]
print(json.dumps({"cases": len(cases), "completed": len(harness.records), "failed": failed}))
sys.exit(bool(failed) or len(harness.records) != len(cases))
