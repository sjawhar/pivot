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


# Programs that import pivot only inside a block, as the deep re-check probed them; `{argv}`
# is a placeholder or `[]`, the parsable control.
_BLOCK_PROGRAMS = {
    "function": (
        "import importlib\n\nARGV = {argv}\n\n\n"
        "def main():\n    from pivot import fingerprint\n    print(fingerprint._admit)\n"
    ),
    "try": (
        "import importlib\n\nARGV = {argv}\n\n"
        "try:\n    from pivot import fingerprint\nexcept ImportError:\n    fingerprint = None\n"
        "print(fingerprint._admit)\n"
    ),
    "main-guard": (
        "import importlib\n\nARGV = {argv}\n\n"
        'if __name__ == "__main__":\n    from pivot import fingerprint\n'
        "    print(fingerprint._admit)\n"
    ),
}

# Programs that import pivot in the other forms the AST analysis resolves: in an `import` list,
# after a `;`, and by `importlib.import_module`.
_IMPORT_FORM_PROGRAMS = {
    "import-list": (
        "import importlib\nimport os, pivot.fingerprint\n\nARGV = {argv}\n"
        "print(pivot.fingerprint._admit)\n"
    ),
    "semicolon": (
        "import importlib\nimport os; from pivot import fingerprint\n\nARGV = {argv}\n"
        "print(fingerprint._admit)\n"
    ),
    "import-module": (
        'import importlib\nfingerprint = importlib.import_module("pivot.fingerprint")\n\n'
        "ARGV = {argv}\nprint(fingerprint._admit)\n"
    ),
}


def _held(program: str, argv: str) -> str:
    """A file holding `program`, with `argv` in place of `{argv}`, in a string."""
    return f'TEMPLATE = """\n{program.replace("{argv}", argv)}"""\n'


@pytest.mark.parametrize("block", sorted(_BLOCK_PROGRAMS))
@pytest.mark.parametrize("placeholder", ["@ARGV@", "%(argv)s", "${argv}", "$argv"])
def test_a_placeholder_of_each_shape_is_read_as_a_name(
    tmp_path: pathlib.Path, block: str, placeholder: str
) -> None:
    """A program with a placeholder of each shape the scan reads lists the same uses, at the
    same lines, as its parsable control, wherever it imports pivot."""
    program = _BLOCK_PROGRAMS[block]
    held = _repository(
        tmp_path / "held",
        {"app/tmpl.py": _held(program, placeholder), "app/clean.py": _PUBLIC_ONLY},
    )
    control = _repository(
        tmp_path / "control", {"app/tmpl.py": _held(program, "[]"), "app/clean.py": _PUBLIC_ONLY}
    )

    held_result, control_result = _scan(held), _scan(control)

    assert control_result.returncode == 1, control_result.stdout
    assert held_result.returncode == 1, held_result.stdout + held_result.stderr
    assert _lists(held_result.stdout) == _lists(control_result.stdout), held_result.stdout
    assert {(kind, name) for _, kind, name in _lists(held_result.stdout)[1]} == {
        ("read", "pivot.fingerprint._admit")
    }


@pytest.mark.parametrize("form", sorted({**_BLOCK_PROGRAMS, **_IMPORT_FORM_PROGRAMS}))
def test_a_program_that_does_not_parse_is_unknown_wherever_it_imports_pivot(
    tmp_path: pathlib.Path, form: str
) -> None:
    """A program that imports pivot inside a block, in an `import` list, after a `;` or by
    `import_module`, held with a placeholder the scan does not read (`<ARGV>`), cannot be
    parsed, so the scan says UNKNOWN. Its control lists the use."""
    program = {**_BLOCK_PROGRAMS, **_IMPORT_FORM_PROGRAMS}[form]
    unreadable = _repository(
        tmp_path / "unreadable",
        {"app/tmpl.py": _held(program, "<ARGV>"), "app/clean.py": _PUBLIC_ONLY},
    )
    control = _repository(
        tmp_path / "control", {"app/tmpl.py": _held(program, "[]"), "app/clean.py": _PUBLIC_ONLY}
    )

    unreadable_result, control_result = _scan(unreadable), _scan(control)

    assert unreadable_result.returncode == 2, unreadable_result.stdout + unreadable_result.stderr
    assert "app/tmpl.py: line 1: a string that imports pivot" in unreadable_result.stdout
    assert control_result.returncode == 1, control_result.stdout


def test_two_placeholders_are_two_names(tmp_path: pathlib.Path) -> None:
    """`@MOD@ = api` and `@OTHER@._helper` name two variables, so no private use is read
    through `api`: the held program lists what its control with two names does, nothing."""
    held = _repository(
        tmp_path / "held",
        {
            "app/tmpl.py": _template(
                "from pivot import api", "@MOD@ = api\nvalue = @OTHER@._helper", "[]"
            ),
            "app/clean.py": _PUBLIC_ONLY,
        },
    )
    control = _repository(
        tmp_path / "control",
        {
            "app/tmpl.py": _template(
                "from pivot import api", "mod = api\nvalue = other._helper", "[]"
            ),
            "app/clean.py": _PUBLIC_ONLY,
        },
    )

    held_result, control_result = _scan(held), _scan(control)

    assert control_result.returncode == 0, control_result.stdout
    assert held_result.returncode == 0, held_result.stdout + held_result.stderr
    assert _lists(held_result.stdout) == _lists(control_result.stdout) == ([], [])


@pytest.mark.parametrize(
    ("files", "unknown", "named"),
    [
        pytest.param(
            {"app/deep.py": "x = " + "+".join(["1"] * 200_000) + "\n"},
            True,
            "app/deep.py:",
            id="file-parser-recursion",
        ),
        pytest.param({"app/deep.py": "x = 1 + 1\n"}, False, "", id="file-control"),
        pytest.param(
            {"app/tmpl.py": _template("from pivot import api", "x = " + "-" * 200_000 + "1", "[]")},
            True,
            "app/tmpl.py: line 1: a string that imports pivot",
            id="string-parser-overflow",
        ),
        pytest.param(
            {"app/tmpl.py": _template("from pivot import api", "x = -1", "[]")},
            False,
            "",
            id="string-control",
        ),
        pytest.param(
            {
                "app/union.py": "from pivot import api\n\nx: "
                + " | ".join(["api.Hooks"] * 1_500)
                + " = None\n"
            },
            True,
            "app/union.py: the scan's analysis: RecursionError",
            id="analysis-recursion",
        ),
        pytest.param(
            {"app/union.py": "from pivot import api\n\nx: api.Hooks | api.Hooks = None\n"},
            False,
            "",
            id="analysis-control",
        ),
    ],
)
def test_text_too_deep_to_read_is_unknown_not_a_crash(
    tmp_path: pathlib.Path, files: dict[str, str], unknown: bool, named: str
) -> None:
    """A file or a string program nested too deep for `ast.parse` (RecursionError or
    MemoryError), or for the scan's own analysis (a 1,500-name `|` annotation), cannot be read:
    the scan says UNKNOWN (exit 2) and names it, not a traceback (exit 1). Each control, the
    same shape kept short, scans clean."""
    root = _repository(tmp_path / "consumer", {**files, "app/clean.py": _PUBLIC_ONLY})

    result = _scan(root)

    assert result.returncode == (2 if unknown else 0), result.stdout + result.stderr
    assert named in result.stdout, result.stdout
    assert "Traceback" not in result.stderr, result.stderr


# Programs held in other ways than one literal, each beside its control: the same program in one
# literal at the same lines. An f-string split at an interpolation; a `+` chain of literals on
# one line; an f-string plus a literal, as a pod probe is built; a chain with a name in it; and a
# docstring that a file runs as a program.
_F_STRING_HELD = '''\
setup = "x = 1"
PROGRAM = f"""
import sys
from pivot import fingerprint

{setup}
fingerprint._admit(1)
"""
'''

_F_STRING_CONTROL = _F_STRING_HELD.replace('f"""', '"""').replace("{setup}", "setup")

_PLUS_CHAIN_HELD = r"""PROGRAM = "from pivot import fingerprint\n" + "fingerprint._admit(1)\n"
"""

_PLUS_CHAIN_CONTROL = r"""PROGRAM = "from pivot import fingerprint\nfingerprint._admit(1)\n"
"""

_POD_PROBE_HELD = r'''started = "s"
PROBE = f"print({started!r}, flush=True)\n" + """
import json
from pivot.fingerprint import _is_user_module_name
print(_is_user_module_name("x"))
"""
'''

_POD_PROBE_CONTROL = '''\
started = "s"
PROBE = """print(started, flush=True)
import json
from pivot.fingerprint import _is_user_module_name
print(_is_user_module_name("x"))
"""
'''

_NAME_CHAIN_HELD = '''\
header = "#"
PROBE = header + """
from pivot import fingerprint
fingerprint._admit(1)
"""
'''

_NAME_CHAIN_CONTROL = _NAME_CHAIN_HELD.replace("header + ", "")

_DOCSTRING_PROGRAM_HELD = '''\
import subprocess
import sys


def payload():
    """
    from pivot import fingerprint
    fingerprint._admit(1)
    """


subprocess.run([sys.executable, "-c", payload.__doc__])
'''

_DOCSTRING_PROGRAM_CONTROL = '''\
import subprocess
import sys


def payload():
    PAYLOAD = """
    from pivot import fingerprint
    fingerprint._admit(1)
    """
    return PAYLOAD

subprocess.run([sys.executable, "-c", payload()])
'''

_ADMIT = {("read", "pivot.fingerprint._admit")}

_JOINED_PROGRAMS = [
    pytest.param(_F_STRING_HELD, _F_STRING_CONTROL, _ADMIT, id="f-string"),
    pytest.param(_PLUS_CHAIN_HELD, _PLUS_CHAIN_CONTROL, _ADMIT, id="plus-chain"),
    pytest.param(
        _POD_PROBE_HELD,
        _POD_PROBE_CONTROL,
        {
            ("import", "pivot.fingerprint._is_user_module_name"),
            ("read", "pivot.fingerprint._is_user_module_name"),
        },
        id="f-string-plus-literal",
    ),
    pytest.param(_NAME_CHAIN_HELD, _NAME_CHAIN_CONTROL, _ADMIT, id="plus-chain-with-a-name"),
    pytest.param(
        _DOCSTRING_PROGRAM_HELD, _DOCSTRING_PROGRAM_CONTROL, _ADMIT, id="docstring-run-as-a-program"
    ),
]


@pytest.mark.parametrize(("held_text", "control_text", "found"), _JOINED_PROGRAMS)
def test_a_program_held_in_parts_lists_what_its_one_literal_control_lists(
    tmp_path: pathlib.Path, held_text: str, control_text: str, found: set[tuple[str, str]]
) -> None:
    """A program built from an f-string, a `+` chain, or held in a docstring is read as one
    text: it lists the same uses, at the same lines, as the same program in one literal."""
    held = _repository(tmp_path / "held", {"app/tmpl.py": held_text, "app/clean.py": _PUBLIC_ONLY})
    control = _repository(
        tmp_path / "control", {"app/tmpl.py": control_text, "app/clean.py": _PUBLIC_ONLY}
    )

    held_result, control_result = _scan(held), _scan(control)

    assert control_result.returncode == 1, control_result.stdout + control_result.stderr
    assert held_result.returncode == 1, held_result.stdout + held_result.stderr
    assert _lists(held_result.stdout) == _lists(control_result.stdout), held_result.stdout
    assert {(kind, name) for _, kind, name in _lists(held_result.stdout)[1]} == found


# Docstrings with examples in prose: the AST marks them, and one that does not parse is no
# program and never UNKNOWN.
_FIRST_COLUMN_MODULE_DOCSTRING = '''\
"""Embed Pivot.

from pivot import api
api.main()

```python
from pivot import fingerprint
fingerprint._admit
```
"""
from pivot import stage
'''

_FIRST_COLUMN_MEMBER_DOCSTRINGS = '''\
from pivot import stage


class Runner:
    """Run it so:

from pivot import api
api.main()
"""

    def run(self):
        """Or so:

from pivot import api
api.main()
"""
'''


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(_DOCSTRING_EXAMPLE, id="module-indented-example"),
        pytest.param(_FIRST_COLUMN_MODULE_DOCSTRING, id="module-first-column-example"),
        pytest.param(_FIRST_COLUMN_MEMBER_DOCSTRINGS, id="class-and-function-first-column"),
    ],
)
def test_a_docstring_that_does_not_parse_is_never_unknown(
    tmp_path: pathlib.Path, text: str
) -> None:
    """A docstring that holds a pivot import in prose, indented or at the first column, does
    not parse, and is no program: the scan is clean, not UNKNOWN."""
    root = _repository(tmp_path / "consumer", {"app/doc.py": text})

    result = _scan(root)

    assert result.returncode == 0, result.stdout + result.stderr
    assert _lists(result.stdout) == ([], [])


def test_prose_with_a_pivot_import_outside_a_docstring_is_unknown(tmp_path: pathlib.Path) -> None:
    """A help text that is no docstring and holds a pivot import does not parse; the scan cannot
    tell it from a program it cannot read, so it says UNKNOWN, as its docstring states."""
    help_text = 'HELP = """Embed Pivot:\n\nfrom pivot import api\napi.main()\n"""\n'
    root = _repository(
        tmp_path / "consumer", {"app/help.py": help_text, "app/clean.py": _PUBLIC_ONLY}
    )

    result = _scan(root)

    assert result.returncode == 2, result.stdout + result.stderr
    assert "app/help.py: line 1: a string that imports pivot" in result.stdout
