"""What a command costs before it does its work: the modules it imports and the files it reads.

Commands load lazily (``pivot.cli._LAZY_COMMANDS``), so help imports only the module that
defines the command, and a command on a pipeline that reads and writes no table imports neither
pandas nor numpy. Each import case runs the installed ``pivot`` script in a fresh interpreter
under ``-X importtime``, which lists every module the process imports, so the check does not
depend on the machine's load. The mount-table case counts the process's opens of
``/proc/self/mountinfo`` with an audit hook, so it counts what the kernel was asked for, not
calls of one function.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys

import pytest

from pivot.cli import _LAZY_COMMANDS
from tests import helpers

_PIVOT_BIN = pathlib.Path(sys.executable).parent / "pivot"

# The engine, the executor's worker and the data libraries they bring in.
_HEAVY_MODULES = frozenset(
    {"pandas", "numpy", "loky", "pivot.engine.engine", "pivot.executor.worker"}
)

# Commands whose modules import heavy modules at their top level, so their --help does too.
_HEAVY_HELP_COMMANDS = frozenset(
    {"commit", "dag", "metrics", "params", "plots", "repro", "run", "status", "verify"}
)


def _helper_imported_modules(stderr: str) -> set[str]:
    """The modules a process run under ``-X importtime`` imported, read from its ``stderr``."""
    imported = {
        line.rsplit("|", 1)[1].strip()
        for line in stderr.splitlines()
        if line.startswith("import time:") and not line.endswith("imported package")
    }
    assert "pivot.cli" in imported, f"-X importtime listed no pivot import:\n{stderr}"
    return imported


def _helper_help_imports(*args: str) -> set[str]:
    """Run ``pivot <args> --help`` in a fresh interpreter; return the modules it imported."""
    proc = subprocess.run(
        [sys.executable, "-X", "importtime", str(_PIVOT_BIN), *args, "--help"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"pivot {' '.join(args)} --help failed:\n{proc.stderr}"
    assert "Usage:" in proc.stdout, proc.stdout
    return _helper_imported_modules(proc.stderr)


def test_main_help_imports_no_heavy_module() -> None:
    heavy = sorted(_helper_help_imports() & _HEAVY_MODULES)
    assert not heavy, f"pivot --help imports {heavy}"


@pytest.mark.parametrize("command", sorted(_LAZY_COMMANDS.keys() - _HEAVY_HELP_COMMANDS))
def test_command_help_imports_no_heavy_module(command: str) -> None:
    heavy = sorted(_helper_help_imports(command) & _HEAVY_MODULES)
    assert not heavy, f"pivot {command} --help imports {heavy}"


@pytest.mark.parametrize("command", sorted(_HEAVY_HELP_COMMANDS))
def test_heavy_help_command_still_imports_a_heavy_module(command: str) -> None:
    """Fails once a listed command's --help stops importing heavy modules, so the command
    leaves _HEAVY_HELP_COMMANDS and the check above covers it."""
    assert command in _LAZY_COMMANDS, f"{command} is not a pivot command"
    assert _helper_help_imports(command) & _HEAVY_MODULES, (
        f"pivot {command} --help no longer imports {sorted(_HEAVY_MODULES)}; "
        + "remove it from _HEAVY_HELP_COMMANDS"
    )


def _helper_chain_project(
    tmp_path: pathlib.Path, stages: int, header: str = ""
) -> tuple[pathlib.Path, pathlib.Path]:
    """A project whose pipeline is a chain of ``stages`` stages that read and write YAML, after
    a `pivot repro` that ran them all, and its home. ``header`` is placed at the top of
    `pipeline.py`."""
    root, home = helpers.git_project(tmp_path)
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "source.yaml").write_text("n: 0\n")
    lines = [header, "from pivot import Pipeline, stage", "", ""]
    for index in range(stages):
        lines += [
            "@stage",
            f"def step{index}(value: dict) -> dict:",
            '    return {"n": value["n"] + 1}',
            "",
            "",
        ]
    lines += ['with Pipeline("chain") as pipeline:', '    value = pipeline.input("source.yaml")']
    lines += [f"    value = step{index}(value)" for index in range(stages)]
    (root / "pipeline.py").write_text("\n".join(lines) + "\n")
    helpers.ok(helpers.run_pivot(root, home, "repro"))
    return root, home


@pytest.mark.parametrize("command", ["repro", "status"])
@pytest.mark.parametrize(
    ("header", "imports_pandas"),
    [
        pytest.param("", False, id="no-table"),
        pytest.param("import pandas  # noqa: F401\n", True, id="pipeline-imports-pandas"),
    ],
)
def test_a_command_imports_pandas_only_for_a_pipeline_that_does(
    tmp_path: pathlib.Path, command: str, header: str, *, imports_pandas: bool
) -> None:
    """A cached `pivot repro` and a `pivot status` of a pipeline that reads and writes no table
    import neither pandas nor numpy in the CLI process: importing numpy starts one OpenBLAS
    thread per core, several CPU-seconds on a 288-core host. The pipeline that imports pandas
    itself is the control: the same reading of `-X importtime` finds pandas there."""
    root, home = _helper_chain_project(tmp_path, 2, header)

    proc = helpers.run_cli(root, home, sys.executable, "-X", "importtime", helpers.PIVOT, command)

    out = helpers.ok(proc)
    if command == "repro":
        assert "2 cached" in proc.stdout, out
    imported = _helper_imported_modules(proc.stderr)
    assert ("pandas" in imported) is imports_pandas, sorted(imported & {"pandas", "numpy"})
    assert ("numpy" in imported) is imports_pandas, sorted(imported & {"pandas", "numpy"})


# The body after `helpers.COUNT_MOUNTINFO_OPENS`: run the command, then report the count.
_REPORT_MOUNTINFO_OPENS = """\
from pivot import cli
from pivot.storage import mounts

first = mounts.mount_generation()
sys.argv = ["pivot", *sys.argv[1:]]
try:
    cli.main()
finally:
    last = mounts.mount_generation()
    changes = "unwatched" if first is None or last is None else last - first
    print(f"mountinfo opens: {len(opens)}; mount table changes: {changes}", file=sys.stderr)
"""


def test_status_reads_the_mount_table_once_per_mount_change(tmp_path: pathlib.Path) -> None:
    """`pivot status` explains each stage with its own read-only state database, and each looks
    up its outputs' hashes by file identity, which asks the mount table which filesystems keep
    identities unique. The table is read once for the process, and again only after a mount or
    an unmount in its namespace (the process's watch counts those), not once per stage."""
    stages = 20
    root, home = _helper_chain_project(tmp_path, stages)

    script = helpers.COUNT_MOUNTINFO_OPENS + _REPORT_MOUNTINFO_OPENS
    proc = helpers.run_cli(root, home, sys.executable, "-c", script, "status")

    helpers.ok(proc)
    counted = re.search(r"mountinfo opens: (\d+); mount table changes: (\w+)", proc.stderr)
    assert counted is not None, proc.stderr
    if counted[2] == "unwatched":
        pytest.skip("this platform has no pollable procfs mount table")
    opens, changes = int(counted[1]), int(counted[2])
    if changes >= stages // 2:
        # With fewer changes than half the stages, a read per stage (the old cost) still fails.
        pytest.skip(f"the mount table changed {changes} times during one status: too often to tell")
    assert 1 <= opens <= 1 + changes, proc.stderr
