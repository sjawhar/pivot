"""``scripts/private_uses.py`` lists a repository's uses of Pivot's private names.

Code outside Pivot is to use ``pivot.api`` and the names ``pivot`` exports. The scan is the
check that it does: it must find each form a private use takes (an import, a read through an
alias, a ``getattr``-style call, an assignment or ``setattr`` on a pivot module, a module handed
to a function that patches it, a program held in a string), skip test files, and say UNKNOWN
rather than pass when it read no file that imports pivot.
"""

from __future__ import annotations

import pathlib
import subprocess
import sys
import textwrap

import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
_SCRIPT = _REPO_ROOT / "scripts" / "private_uses.py"

_RUN = """\
import importlib
import pivot
import pivot.cli.repro
from pivot import discovery, fingerprint as fp
from pivot.executor import worker as w
from pivot.registry import _compute_fingerprint
from pivot.cli import _run_common


def go(info):
    w._run_cache_output_hash(info)
    _compute_fingerprint("s", info)
    pivot.cli.repro._run_pipeline = go
    setattr(discovery, "discover_pipeline", go)
    getattr(fp, "_admit")
    dist = importlib.import_module("pivot.installed_distributions")
    dist._hidden()
    return pivot.__version__, fp.get_stage_fingerprint, discovery.discover_pipeline, _run_common
"""

_WATCH = """\
from pivot import fingerprint, registry


def watch(module):
    original = fingerprint._admit
    fingerprint._admit = original
    fingerprint.get_stage_fingerprint_cached = None
    return registry._compute_fingerprint(module, "_admit")
"""

_FRESH = """\
from pivot import fingerprint
fingerprint.get_stage_fingerprint_cached = None
text = fingerprint._form
"""

# A parameter annotated with a pivot class holds an instance of it.
_HANDLE = """\
from pivot.compose import ArtifactHandle


def add(task: ArtifactHandle, other: "ArtifactHandle | None") -> object:
    return task._pipeline, other._pipeline
"""

# A pivot module handed to a function of the same file, which patches its parameter, and a
# private name that reaches it from a loop over literals.
_WRAP = """\
from pivot.cli import decorators as cli_decorators
from pivot.cli import run as run_cli


def wrap(module, name):
    start = getattr(module, name, None)
    setattr(module, name, start)


def install(decorators):
    decorators.store_pipeline_in_context = print


def main():
    for name, _ in (("_run_with_tui", 1), ("_run_plain_mode", 2)):
        wrap(run_cli, name)
    install(cli_decorators)
"""

# A program the file runs elsewhere (a subprocess, a pod), held in a string literal.
_PROBE = '''\
PROBE = """
import json
from pivot.fingerprint import _is_user_module_name
print(json.dumps(_is_user_module_name("x")))
"""
'''

# The same program, written indented inside a function, as a file that runs it elsewhere
# writes it.
_INDENTED_PROBE = '''\
def run():
    program = """
    import json
    from pivot.registry import _compute_fingerprint
    print(json.dumps(bool(_compute_fingerprint)))
    """
    return program
'''


def _template(imports: str, body: str, argv: str) -> str:
    """A file holding a program in a string, as a file that fills in `ARGV` and runs the
    program elsewhere writes it: `argv` is `@ARGV@` (a template placeholder) or `[]` (the
    parsable control)."""
    return f'TEMPLATE = """\nimport importlib\n{imports}\n\nARGV = {argv}\n{body}\n"""\n'


# An alias of a pivot module, a module imported by name and used at once, and a NamedTuple's
# public `_asdict`/`_replace`, which are no private names.
_ALIAS = """\
import importlib
from pivot import api, fingerprint

fp = fingerprint
fp._admit
importlib.import_module("pivot.cli._run_common").helper()


def total(found: api.ComputedFingerprint):
    return found._asdict(), found._replace(unsafe=True)
"""

_PRIVATE_IN_TESTS = "from pivot.registry import _compute_fingerprint\n"

_PUBLIC_ONLY = """\
import other
from pivot import stage
from pivot.storage import cache

other._private()
cache.save_to_cache
"""


def _repository(root: pathlib.Path, files: dict[str, str]) -> pathlib.Path:
    root.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text), encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    return root


def _scan(root: pathlib.Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(_SCRIPT), str(root)], capture_output=True, text=True, check=False
    )


def _lists(stdout: str) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]]]:
    """The two lists the scan prints, each row as (path:line, kind, name)."""
    sections = stdout.split("\n\n")
    walk = next(s for s in sections if s.startswith("Uses that watch the fingerprint walk:"))
    other = next(s for s in sections if s.startswith("Other private uses:"))

    def rows(section: str) -> list[tuple[str, str, str]]:
        found = list[tuple[str, str, str]]()
        for line in section.splitlines()[1:]:
            where, kind, name = line.split()
            found.append((where, kind, name))
        return found

    return rows(walk), rows(other)


def test_each_form_of_private_use_is_listed_and_test_files_are_not(
    tmp_path: pathlib.Path,
) -> None:
    root = _repository(
        tmp_path / "consumer",
        {
            "app/run.py": _RUN,
            "app/watch.py": _WATCH,
            "app/fresh.py": _FRESH,
            "app/handle.py": _HANDLE,
            "app/alias.py": _ALIAS,
            "app/wrap.py": _WRAP,
            "app/probe.py": _PROBE,
            "app/indented.py": _INDENTED_PROBE,
            "app/clean.py": _PUBLIC_ONLY,
            "app/tests/test_run.py": _PRIVATE_IN_TESTS,
            "app/test_watch.py": _PRIVATE_IN_TESTS,
            "app/conftest.py": _PRIVATE_IN_TESTS,
        },
    )

    result = _scan(root)

    assert result.returncode == 1, result.stdout + result.stderr
    assert "Scanned 9 tracked Python files outside tests; 9 import pivot." in result.stdout
    walk, other = _lists(result.stdout)
    # Only a file that patches the walk's private functions watches it, and only its uses of
    # them; a public assignment there, and a private read in any other file, are other uses.
    assert walk == [
        ("app/watch.py:5", "read", "pivot.fingerprint._admit"),
        ("app/watch.py:6", "assign", "pivot.fingerprint._admit"),
    ]
    assert other == [
        ("app/alias.py:5", "read", "pivot.fingerprint._admit"),
        ("app/alias.py:6", "import", "pivot.cli._run_common"),
        ("app/fresh.py:2", "assign", "pivot.fingerprint.get_stage_fingerprint_cached"),
        ("app/fresh.py:3", "read", "pivot.fingerprint._form"),
        ("app/handle.py:5", "read", "pivot.compose.ArtifactHandle._pipeline"),
        ("app/indented.py:4", "import", "pivot.registry._compute_fingerprint"),
        ("app/indented.py:5", "read", "pivot.registry._compute_fingerprint"),
        ("app/probe.py:3", "import", "pivot.fingerprint._is_user_module_name"),
        ("app/probe.py:4", "read", "pivot.fingerprint._is_user_module_name"),
        ("app/run.py:6", "import", "pivot.registry._compute_fingerprint"),
        ("app/run.py:7", "import", "pivot.cli._run_common"),
        ("app/run.py:11", "read", "pivot.executor.worker._run_cache_output_hash"),
        ("app/run.py:12", "read", "pivot.registry._compute_fingerprint"),
        ("app/run.py:13", "assign", "pivot.cli.repro._run_pipeline"),
        ("app/run.py:14", "assign", "pivot.discovery.discover_pipeline"),
        ("app/run.py:15", "read", "pivot.fingerprint._admit"),
        ("app/run.py:17", "read", "pivot.installed_distributions._hidden"),
        ("app/run.py:18", "read", "pivot.cli._run_common"),
        ("app/watch.py:7", "assign", "pivot.fingerprint.get_stage_fingerprint_cached"),
        ("app/watch.py:8", "read", "pivot.registry._compute_fingerprint"),
        ("app/wrap.py:6", "read", "pivot.cli.run._run_plain_mode"),
        ("app/wrap.py:6", "read", "pivot.cli.run._run_with_tui"),
        ("app/wrap.py:7", "assign", "pivot.cli.run._run_plain_mode"),
        ("app/wrap.py:7", "assign", "pivot.cli.run._run_with_tui"),
        ("app/wrap.py:11", "assign", "pivot.cli.decorators.store_pipeline_in_context"),
        ("app/wrap.py:16", "read", "pivot.cli.run._run_plain_mode"),
        ("app/wrap.py:16", "read", "pivot.cli.run._run_with_tui"),
    ]


def test_a_repository_with_only_public_uses_passes(tmp_path: pathlib.Path) -> None:
    root = _repository(
        tmp_path / "consumer",
        {"app/clean.py": _PUBLIC_ONLY, "app/tests/test_run.py": _PRIVATE_IN_TESTS},
    )

    result = _scan(root)

    assert result.returncode == 0, result.stdout + result.stderr
    assert _lists(result.stdout) == ([], [])
    assert "Other private uses: 0 in 0 files" in result.stdout


def test_a_scan_that_read_no_pivot_import_is_unknown_not_clean(tmp_path: pathlib.Path) -> None:
    """An empty list from a scan that read nothing is not a pass: it must say so and fail."""
    root = _repository(
        tmp_path / "consumer",
        {"app/other.py": "import os\n", "app/tests/test_run.py": _PRIVATE_IN_TESTS},
    )

    result = _scan(root)

    assert result.returncode == 2, result.stdout + result.stderr
    assert "UNKNOWN" in result.stdout
    assert "Other private uses" not in result.stdout


def test_a_scan_that_cannot_read_the_repository_is_unknown_not_clean(
    tmp_path: pathlib.Path,
) -> None:
    """A directory git does not track and a tracked file gone from disk leave lists that
    cannot be trusted: UNKNOWN and exit 2, never exit 1 ("uses found") or 0."""
    plain = tmp_path / "plain"
    plain.mkdir()
    root = _repository(
        tmp_path / "consumer", {"app/clean.py": _PUBLIC_ONLY, "app/gone.py": "import pivot\n"}
    )
    (root / "app" / "gone.py").unlink()

    not_a_repository = _scan(plain)
    gone = _scan(root)

    assert not_a_repository.returncode == 2, not_a_repository.stdout + not_a_repository.stderr
    assert "UNKNOWN: cannot list" in not_a_repository.stdout
    assert gone.returncode == 2, gone.stdout + gone.stderr
    assert "UNKNOWN: these files could not be read or parsed" in gone.stdout
    assert "app/gone.py" in gone.stdout


# A module docstring with an indented example that imports pivot, and prose with `_` words.
_DOCSTRING_EXAMPLE = '''\
"""Helpers for the build.

Example::

    from pivot import stage

    @stage
    def make() -> str: ...

The _cache is cleared on reload, and my_value stays.
"""
from pivot import stage
'''


@pytest.mark.parametrize(
    ("imports", "body", "found"),
    [
        pytest.param(
            "from pivot import fingerprint",
            "print(fingerprint._admit)",
            {("read", "pivot.fingerprint._admit")},
            id="private-read",
        ),
        pytest.param(
            "from pivot import fingerprint",
            "fingerprint._active_source_map.get()",
            {("read", "pivot.fingerprint._active_source_map")},
            id="private-mid-chain",
        ),
        pytest.param(
            "from pivot import cli",
            "cli._run_common.planned_run(1)",
            {("read", "pivot.cli._run_common")},
            id="private-module-mid-chain",
        ),
        pytest.param(
            "from pivot.fingerprint import (\n    _admit,\n)",
            "_admit(1)",
            {("import", "pivot.fingerprint._admit"), ("read", "pivot.fingerprint._admit")},
            id="parenthesized-import",
        ),
        pytest.param(
            "from pivot import fingerprint",
            'getattr(fingerprint, "_admit")(1)',
            {("read", "pivot.fingerprint._admit")},
            id="getattr-string",
        ),
        pytest.param(
            "from pivot import discovery",
            "del discovery.discover_pipeline",
            {("assign", "pivot.discovery.discover_pipeline")},
            id="del",
        ),
        pytest.param(
            "from pivot import fingerprint",
            "fingerprint.LIMIT += 1",
            {("assign", "pivot.fingerprint.LIMIT")},
            id="augmented-assignment",
        ),
        pytest.param(
            "from pivot import fingerprint",
            "fingerprint.get_stage_fingerprint_cached = None",
            {("assign", "pivot.fingerprint.get_stage_fingerprint_cached")},
            id="public-assign",
        ),
        pytest.param(
            "from pivot import fingerprint",
            'setattr(fingerprint, "get_stage_fingerprint", 1)',
            {("assign", "pivot.fingerprint.get_stage_fingerprint")},
            id="setattr",
        ),
        pytest.param(
            "from pivot import api",
            "hooks: api.Hooks = api.Hooks()",
            set[tuple[str, str]](),
            id="annotated-public",
        ),
        pytest.param(
            "from pivot import api", "api.main()", set[tuple[str, str]](), id="public-call"
        ),
    ],
)
def test_a_program_with_a_template_placeholder_is_listed_as_its_parsable_control(
    tmp_path: pathlib.Path, imports: str, body: str, found: set[tuple[str, str]]
) -> None:
    """A program held in a string with a placeholder (`ARGV = @ARGV@`) is read with the
    placeholder taken for a name, so its uses are listed at the same lines as those of the
    same program with `ARGV = []`, and its exit status is the control's."""
    held = _repository(
        tmp_path / "held",
        {"app/tmpl.py": _template(imports, body, "@ARGV@"), "app/clean.py": _PUBLIC_ONLY},
    )
    control = _repository(
        tmp_path / "control",
        {"app/tmpl.py": _template(imports, body, "[]"), "app/clean.py": _PUBLIC_ONLY},
    )

    held_result, control_result = _scan(held), _scan(control)

    assert control_result.returncode == (1 if found else 0), control_result.stdout
    assert held_result.returncode == control_result.returncode, held_result.stdout
    assert _lists(held_result.stdout) == _lists(control_result.stdout), held_result.stdout
    assert {(kind, name) for _, kind, name in _lists(held_result.stdout)[1]} == found


def test_a_program_in_a_string_that_cannot_be_parsed_is_unknown_not_clean(
    tmp_path: pathlib.Path,
) -> None:
    """A string program that imports pivot and does not parse even with its placeholders read
    as names (a `%(argv)s` template here) cannot be read, so the scan says UNKNOWN. Its control,
    the same program with an `@ARGV@` placeholder, parses and lists its use."""
    unreadable = _repository(
        tmp_path / "unreadable",
        {
            "app/tmpl.py": _template(
                "from pivot import fingerprint", "print(fingerprint._admit)", "%(argv)s"
            ),
            "app/clean.py": _PUBLIC_ONLY,
        },
    )
    readable = _repository(
        tmp_path / "readable",
        {
            "app/tmpl.py": _template(
                "from pivot import fingerprint", "print(fingerprint._admit)", "@ARGV@"
            ),
            "app/clean.py": _PUBLIC_ONLY,
        },
    )

    unreadable_result, readable_result = _scan(unreadable), _scan(readable)

    assert unreadable_result.returncode == 2, unreadable_result.stdout + unreadable_result.stderr
    assert "app/tmpl.py: line 1: a string that imports pivot" in unreadable_result.stdout
    assert readable_result.returncode == 1, readable_result.stdout + readable_result.stderr


def test_a_docstring_with_an_indented_pivot_example_is_no_program(tmp_path: pathlib.Path) -> None:
    """Prose whose `from pivot import` line is an indented example does not parse, and is no
    program, so it is passed over: the scan is clean, not UNKNOWN."""
    root = _repository(tmp_path / "consumer", {"app/doc.py": _DOCSTRING_EXAMPLE})

    result = _scan(root)

    assert result.returncode == 0, result.stdout + result.stderr
    assert _lists(result.stdout) == ([], [])
